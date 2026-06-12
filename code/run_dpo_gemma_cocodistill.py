import os
import json
import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel, prepare_model_for_kbit_training
from trl import DPOTrainer, DPOConfig

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)

BASE_MODEL   = "google/gemma-2-9b-it"
SFT_ADAPTER  = os.path.join(_ROOT, "adapters", "gemma_sft")
DATA_DIR     = os.path.join(_ROOT, "data", "raw")
DATASET_PATH = os.path.join(_ROOT, "data", "raw", "MentalManip_con.json")
VAL_PATH     = os.path.join(_ROOT, "data", "processed", "val_20.jsonl")
OUTPUT_DIR   = os.path.join(_ROOT, "adapters", "gemma_dpo_cocodistill")

SYSTEM_PROMPT = (
    "I will provide you with a dialogue. Please determine if it contains elements "
    "of mental manipulation. Just answer with 'Yes' or 'No', and don't add anything else."
)


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


print("Loading data...")
with open(DATASET_PATH) as f:
    dialogue_data = json.load(f)
id_to_dialogue = {str(item["id"]): item["dialogue"] for item in dialogue_data}

correct_data = {
    str(item["id"]): item["response"]
    for item in load_jsonl(os.path.join(DATA_DIR, "MentalManip_con_correct_data.json"))
}
incorrect_data = {
    str(item["id"]): item["response"]
    for item in load_jsonl(os.path.join(DATA_DIR, "MentalManip_con_incorrect_data.json"))
}

val_ids = set(str(json.loads(l)["id"]) for l in open(VAL_PATH) if l.strip())

all_ids = set(correct_data.keys()) & set(incorrect_data.keys())
val_pref_ids = all_ids & val_ids
train_pref_ids = all_ids - val_ids


def build_samples(ids):
    samples = []
    for id_ in ids:
        if id_ not in id_to_dialogue:
            continue
        # Gemma has no system role — merge into user turn
        user_content = f"[SYSTEM INSTRUCTION] {SYSTEM_PROMPT}\n\n{id_to_dialogue[id_]}"
        samples.append({
            "prompt": [{"role": "user", "content": user_content}],
            "chosen": [{"role": "assistant", "content": correct_data[id_]}],
            "rejected": [{"role": "assistant", "content": incorrect_data[id_]}],
        })
    return samples


train_dataset = Dataset.from_list(build_samples(train_pref_ids))
val_dataset = Dataset.from_list(build_samples(val_pref_ids))
print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}")

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
tokenizer.padding_side = "right"
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

print("Loading model (4-bit NF4)...")
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    quantization_config=bnb_config,
    device_map="auto",
    dtype=torch.bfloat16,
)
model = prepare_model_for_kbit_training(model)
model = PeftModel.from_pretrained(model, SFT_ADAPTER, is_trainable=True)
print("SFT adapter loaded and set trainable.")

os.makedirs(OUTPUT_DIR, exist_ok=True)

dpo_config = DPOConfig(
    output_dir=OUTPUT_DIR,
    num_train_epochs=1,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    learning_rate=1e-5,
    lr_scheduler_type="cosine",
    beta=0.1,
    bf16=True,
    logging_steps=10,
    save_strategy="epoch",
    eval_strategy="epoch",
    precompute_ref_log_probs=True,
    precompute_ref_batch_size=1,
    per_device_eval_batch_size=1,
    remove_unused_columns=False,
    max_length=768,
    report_to="none",
)

trainer = DPOTrainer(
    model=model,
    ref_model=None,
    args=dpo_config,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    processing_class=tokenizer,
)

print("Starting Gemma CoCoDistill DPO training...")
trainer.train()
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"Done! Model saved to {OUTPUT_DIR}")
