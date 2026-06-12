#!/venv/main/bin/python3.12
import json, logging, os, sys
from datetime import datetime

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)

DATA_DIR   = os.path.join(_ROOT, "data", "processed")
OUT_DIR    = os.path.join(_ROOT, "adapters", "qwen_sft")
LOG_DIR    = os.path.join(_ROOT, "logs")
TRAIN_PATH = os.path.join(DATA_DIR, "train_60.jsonl")
VAL_PATH   = os.path.join(DATA_DIR, "val_20.jsonl")
BASE_MODEL = "Qwen/Qwen2.5-7B-Instruct"
LOG_FILE   = os.path.join(LOG_DIR, f"sft_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(LOG_FILE)],
)
log = logging.getLogger(__name__)

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig

log.info(f"Base model : {BASE_MODEL}")
log.info(f"Train      : {TRAIN_PATH}")
log.info(f"Val        : {VAL_PATH}")
log.info(f"Output     : {OUT_DIR}")
log.info(f"GPU        : {torch.cuda.get_device_name(0)}  "
         f"({torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB)")

SYSTEM_PROMPT = (
    "I will provide you with a dialogue. Please determine if it contains elements "
    "of mental manipulation. Just answer with 'Yes' or 'No', and don't add anything else."
)

log.info("Loading tokenizer ...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

def format_row(row):
    label = "Yes" if row["manipulative"] == 1 else "No"
    messages = [
        {"role": "system",    "content": SYSTEM_PROMPT},
        {"role": "user",      "content": f"Dialogue: {row['dialogue']}\nAnswer:"},
        {"role": "assistant", "content": label},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False,
                                         add_generation_prompt=False)

def load_and_format(path):
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f]
    return Dataset.from_dict({"text": [format_row(r) for r in rows]})

log.info("Formatting datasets ...")
train_dataset = load_and_format(TRAIN_PATH)
val_dataset   = load_and_format(VAL_PATH)
log.info(f"  Train : {len(train_dataset)} examples")
log.info(f"  Val   : {len(val_dataset)} examples")

log.info("Loading model in 4-bit NF4 ...")
bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)
model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL, quantization_config=bnb, device_map="auto",
    trust_remote_code=True, dtype=torch.bfloat16,
)
model = prepare_model_for_kbit_training(model)
log.info(f"  VRAM: {torch.cuda.memory_allocated()/1e9:.1f} GB / "
         f"{torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")

lora_config = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

sft_config = SFTConfig(
    output_dir=OUT_DIR,
    num_train_epochs=3,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    gradient_accumulation_steps=2,
    learning_rate=2e-4,
    bf16=True,
    max_length=512,
    logging_steps=20,
    eval_strategy="epoch",
    save_strategy="epoch",
    save_total_limit=3,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
    report_to="none",
    optim="paged_adamw_8bit",
    warmup_ratio=0.05,
    lr_scheduler_type="cosine",
    dataset_text_field="text",
)

log.info("Initialising SFTTrainer ...")
trainer = SFTTrainer(
    model=model,
    args=sft_config,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    processing_class=tokenizer,
)

log.info("=" * 60)
log.info("Starting SFT  (Qwen2.5-7B  |  60/20/20  |  3 epochs)")
log.info("=" * 60)
trainer.train()

log.info("Saving best checkpoint (lowest val eval_loss) ...")
trainer.save_model(OUT_DIR)
tokenizer.save_pretrained(OUT_DIR)
log.info(f"Adapter saved to {OUT_DIR}")
log.info("Next: run code/run_dpo.py")
