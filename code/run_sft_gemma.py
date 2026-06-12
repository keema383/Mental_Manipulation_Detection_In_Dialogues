#!/usr/bin/env python3
"""Gemma-2-9B-IT QLoRA SFT for manipulation detection.
Data schema: {"dialogue": str, "manipulative": 0|1, ...}
"""

import json, os, sys, logging
import torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig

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

BASE_MODEL = "google/gemma-2-9b-it"
TRAIN_PATH = os.path.join(_ROOT, "data", "processed", "train_60.jsonl")
VAL_PATH   = os.path.join(_ROOT, "data", "processed", "val_20.jsonl")
OUTPUT_DIR = os.path.join(_ROOT, "adapters", "gemma_sft")


def load_jsonl(path):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def format_for_sft(example, tokenizer):
    dialogue  = example.get("dialogue", "")
    label_int = example.get("manipulative", -1)
    label     = "Yes" if label_int == 1 else "No"
    merged_user = f"[SYSTEM INSTRUCTION] {SYSTEM_PROMPT}\n\n{dialogue}"
    chat = [
        {"role": "user",      "content": merged_user},
        {"role": "assistant", "content": label},
    ]
    return tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=False)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    logger.info("Loading tokenizer …")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    logger.info("Loading and formatting data …")
    train_data = load_jsonl(TRAIN_PATH)
    val_data   = load_jsonl(VAL_PATH)
    logger.info("Train: %d  Val: %d", len(train_data), len(val_data))
    logger.info("Sample label check — first 3: %s",
                [("Yes" if r.get("manipulative")==1 else "No") for r in train_data[:3]])

    train_texts = [format_for_sft(ex, tokenizer) for ex in train_data]
    val_texts   = [format_for_sft(ex, tokenizer) for ex in val_data]
    logger.info("Sample formatted (truncated):\n%s", train_texts[0][:300])

    train_ds = Dataset.from_dict({"text": train_texts})
    val_ds   = Dataset.from_dict({"text": val_texts})

    logger.info("Loading Gemma-2-9B-IT in 4-bit NF4 …")
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_cfg,
        device_map="auto",
        dtype=torch.bfloat16,
        attn_implementation="eager",
    )
    model = prepare_model_for_kbit_training(model)

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj","k_proj","v_proj","o_proj",
                        "gate_proj","up_proj","down_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    sft_cfg = SFTConfig(
        output_dir=OUTPUT_DIR,
        num_train_epochs=3,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        bf16=True,
        max_length=512,
        warmup_ratio=0.05,
        lr_scheduler_type="cosine",
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=3,
        logging_steps=10,
        report_to="none",
        dataset_text_field="text",
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_cfg,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
    )

    logger.info("Starting SFT training …")
    trainer.train()

    logger.info("Saving best model …")
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    logger.info("Adapter saved to %s", OUTPUT_DIR)


if __name__ == "__main__":
    main()
