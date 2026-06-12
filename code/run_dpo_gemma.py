import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

#!/usr/bin/env python3
"""Gemma-2-9B-IT DPO on top of SFT adapter.
Data schema: {"dialogue": str, "manipulative": 0|1, ...}
"""

import json, sys, logging
import torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel, prepare_model_for_kbit_training
from trl import DPOTrainer, DPOConfig

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
    force=True,
)
logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "I will provide you with a dialogue. Please determine if it contains "
    "elements of mental manipulation. Just answer with 'Yes' or 'No', "
    "and don't add anything else."
)
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)

BASE_MODEL  = "google/gemma-2-9b-it"
SFT_ADAPTER = os.path.join(_ROOT, "adapters", "gemma_sft")
TRAIN_PATH  = os.path.join(_ROOT, "data", "processed", "train_60.jsonl")
VAL_PATH    = os.path.join(_ROOT, "data", "processed", "val_20.jsonl")
OUTPUT_DIR  = os.path.join(_ROOT, "adapters", "gemma_dpo")


def load_jsonl(path):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def make_dpo_pair(example):
    dialogue  = example.get("dialogue", "")
    label_int = example.get("manipulative", -1)
    if label_int == 1:
        chosen, rejected = "Yes", "No"
    elif label_int == 0:
        chosen, rejected = "No", "Yes"
    else:
        return None
    merged_user = f"[SYSTEM INSTRUCTION] {SYSTEM_PROMPT}\n\n{dialogue}"
    return {
        "prompt":   [{"role": "user",      "content": merged_user}],
        "chosen":   [{"role": "assistant", "content": chosen}],
        "rejected": [{"role": "assistant", "content": rejected}],
    }


def build_dataset(rows):
    pairs = []
    for ex in rows:
        p = make_dpo_pair(ex)
        if p is not None:
            pairs.append(p)
    logger.info("  Valid pairs: %d / %d", len(pairs), len(rows))
    if not pairs:
        raise ValueError("No valid DPO pairs built — check data schema!")
    return Dataset.from_dict({
        "prompt":   [p["prompt"]   for p in pairs],
        "chosen":   [p["chosen"]   for p in pairs],
        "rejected": [p["rejected"] for p in pairs],
    })


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    logger.info("Loading tokenizer …")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    logger.info("Building preference datasets …")
    train_ds = build_dataset(load_jsonl(TRAIN_PATH))
    val_ds   = build_dataset(load_jsonl(VAL_PATH))
    logger.info("Train pairs: %d  Val pairs: %d", len(train_ds), len(val_ds))

    logger.info("Loading Gemma-2-9B-IT base in 4-bit NF4 …")
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_cfg,
        device_map="auto",
        dtype=torch.bfloat16,
        attn_implementation="eager",
    )
    base = prepare_model_for_kbit_training(base)

    logger.info("Loading SFT adapter (is_trainable=True) …")
    model = PeftModel.from_pretrained(base, SFT_ADAPTER, is_trainable=True)
    model.print_trainable_parameters()

    dpo_cfg = DPOConfig(
        output_dir=OUTPUT_DIR,
        num_train_epochs=1,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=1e-5,
        bf16=True,
        beta=0.1,
        warmup_ratio=0.05,
        lr_scheduler_type="cosine",
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        logging_steps=10,
        report_to="none",
        precompute_ref_log_probs=True,
        max_length=256,
    )

    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=dpo_cfg,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
    )

    logger.info("Starting DPO training …")
    trainer.train()

    logger.info("Saving DPO adapter …")
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    logger.info("DPO adapter saved to %s", OUTPUT_DIR)


if __name__ == "__main__":
    main()
