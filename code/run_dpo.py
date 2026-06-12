#!/venv/main/bin/python3.12
import json, logging, os, sys
from datetime import datetime

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)

DATA_DIR    = os.path.join(_ROOT, "data", "processed")
SFT_DIR     = os.path.join(_ROOT, "adapters", "qwen_sft")
OUT_DIR     = os.path.join(_ROOT, "adapters", "qwen_dpo")
LOG_DIR     = os.path.join(_ROOT, "logs")
TRAIN_PATH  = os.path.join(DATA_DIR, "train_60.jsonl")
VAL_PATH    = os.path.join(DATA_DIR, "val_20.jsonl")
BASE_MODEL  = "Qwen/Qwen2.5-7B-Instruct"
LOG_FILE    = os.path.join(LOG_DIR, f"dpo_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")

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
from peft import PeftModel, prepare_model_for_kbit_training
from trl import DPOTrainer, DPOConfig

log.info(f"Base model  : {BASE_MODEL}")
log.info(f"SFT adapter : {SFT_DIR}")
log.info(f"Train       : {TRAIN_PATH}")
log.info(f"Val         : {VAL_PATH}")
log.info(f"Output      : {OUT_DIR}")
log.info(f"GPU         : {torch.cuda.get_device_name(0)}  "
         f"({torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB)")

SYSTEM_PROMPT = (
    "I will provide you with a dialogue. Please determine if it contains elements "
    "of mental manipulation. Just answer with 'Yes' or 'No', and don't add anything else."
)

log.info("Loading tokenizer from SFT adapter ...")
tokenizer = AutoTokenizer.from_pretrained(SFT_DIR, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "left"

def build_dpo_dataset(path):
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f]
    records = []
    for r in rows:
        manip = r["manipulative"]
        prompt_msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": f"Dialogue: {r['dialogue']}\nAnswer:"},
        ]
        chosen_label   = "Yes" if manip == 1 else "No"
        rejected_label = "No"  if manip == 1 else "Yes"
        records.append({
            "prompt":   prompt_msgs,
            "chosen":   [{"role": "assistant", "content": chosen_label}],
            "rejected": [{"role": "assistant", "content": rejected_label}],
        })
    return Dataset.from_list(records)

log.info("Building DPO preference datasets ...")
train_dataset = build_dpo_dataset(TRAIN_PATH)
val_dataset   = build_dpo_dataset(VAL_PATH)
log.info(f"  Train : {len(train_dataset)} pairs")
log.info(f"  Val   : {len(val_dataset)} pairs")

log.info("Loading base model in 4-bit NF4 ...")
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

log.info(f"Loading SFT adapter from {SFT_DIR} ...")
model = PeftModel.from_pretrained(model, SFT_DIR, is_trainable=True)
log.info("SFT adapter loaded and set to trainable.")
log.info(f"  VRAM: {torch.cuda.memory_allocated()/1e9:.1f} GB / "
         f"{torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")

dpo_config = DPOConfig(
    output_dir=OUT_DIR,
    num_train_epochs=1,
    per_device_train_batch_size=2,
    per_device_eval_batch_size=2,
    gradient_accumulation_steps=4,
    learning_rate=1e-5,
    beta=0.1,
    bf16=True,
    max_length=512,
    logging_steps=10,
    eval_strategy="epoch",
    save_strategy="epoch",
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
    report_to="none",
    remove_unused_columns=False,
    optim="paged_adamw_8bit",
    warmup_ratio=0.05,
    lr_scheduler_type="cosine",
)

log.info("Initialising DPOTrainer ...")
trainer = DPOTrainer(
    model=model,
    args=dpo_config,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    processing_class=tokenizer,
)

log.info("=" * 60)
log.info("Starting DPO  (Qwen2.5-7B + SFT adapter  |  1 epoch)")
log.info("=" * 60)
trainer.train()

log.info("Saving best DPO adapter ...")
trainer.save_model(OUT_DIR)
tokenizer.save_pretrained(OUT_DIR)
log.info(f"Adapter saved to {OUT_DIR}")
log.info("Next: run code/mega_eval.py")
