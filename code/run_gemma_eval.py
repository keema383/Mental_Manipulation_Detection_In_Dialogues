#!/usr/bin/env python3
"""Evaluate Gemma-2-9B-IT zero-shot / SFT / DPO on test_20.jsonl.
Data schema: {"dialogue": str, "manipulative": 0|1, ...}
"""

import json, os, sys, logging
import torch
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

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
DPO_ADAPTER = os.path.join(_ROOT, "adapters", "gemma_dpo")
TEST_PATH   = os.path.join(_ROOT, "data", "processed", "test_20.jsonl")
OUTPUT_PATH = os.path.join(_ROOT, "results", "gemma_eval_results.json")


def load_jsonl(path):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def build_prompt(example, tokenizer):
    dialogue = example.get("dialogue", "")
    merged_user = f"[SYSTEM INSTRUCTION] {SYSTEM_PROMPT}\n\n{dialogue}"
    chat = [{"role": "user", "content": merged_user}]
    return tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)


def get_label(example):
    return "Yes" if example.get("manipulative", -1) == 1 else "No"


def load_bnb_base():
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
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


def predict_all(model, tokenizer, examples):
    model.eval()
    preds = []
    for i, ex in enumerate(examples):
        prompt = build_prompt(ex, tokenizer)
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=5,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        new_tokens = out[0][inputs["input_ids"].shape[1]:]
        response   = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        pred = "Yes" if response.lower().startswith("y") else "No"
        preds.append(pred)
        if (i + 1) % 50 == 0 or (i + 1) == len(examples):
            logger.info("  [%d/%d] raw=%r  pred=%r", i + 1, len(examples), response[:20], pred)
    return preds


def compute_metrics(labels, preds):
    lmap  = {"Yes": 1, "No": 0}
    y_true = [lmap[l] for l in labels]
    y_pred = [lmap[p] for p in preds]
    return {
        "accuracy":  round(accuracy_score (y_true, y_pred),                   4),
        "precision": round(precision_score(y_true, y_pred, zero_division=0),  4),
        "recall":    round(recall_score   (y_true, y_pred, zero_division=0),  4),
        "f1":        round(f1_score       (y_true, y_pred, zero_division=0),  4),
        "macro_f1":  round(f1_score       (y_true, y_pred, average="macro",
                                           zero_division=0),                   4),
    }


def main():
    logger.info("Loading test data (first and only use) …")
    test_data = load_jsonl(TEST_PATH)
    labels    = [get_label(ex) for ex in test_data]
    logger.info("Test examples: %d  (Yes=%d  No=%d)",
                len(test_data), labels.count("Yes"), labels.count("No"))

    results = {}

    # ── 1. Zero-shot ──────────────────────────────────────────────────────────
    logger.info("=== [1/3] Zero-shot: google/gemma-2-9b-it ===")
    model, tokenizer = load_bnb_base()
    preds = predict_all(model, tokenizer, test_data)
    results["zero_shot"] = compute_metrics(labels, preds)
    logger.info("Zero-shot: %s", results["zero_shot"])
    del model; torch.cuda.empty_cache()

    # ── 2. SFT adapter ────────────────────────────────────────────────────────
    logger.info("=== [2/3] SFT adapter ===")
    base, tokenizer = load_bnb_base()
    model = PeftModel.from_pretrained(base, SFT_ADAPTER)
    preds = predict_all(model, tokenizer, test_data)
    results["sft"] = compute_metrics(labels, preds)
    logger.info("SFT: %s", results["sft"])
    del model, base; torch.cuda.empty_cache()

    # ── 3. DPO adapter (fresh base + DPO adapter only, no nesting) ────────────
    logger.info("=== [3/3] DPO adapter (fresh load) ===")
    base, tokenizer = load_bnb_base()
    model = PeftModel.from_pretrained(base, DPO_ADAPTER)
    preds = predict_all(model, tokenizer, test_data)
    results["dpo"] = compute_metrics(labels, preds)
    logger.info("DPO: %s", results["dpo"])
    del model, base; torch.cuda.empty_cache()

    # ── Save ──────────────────────────────────────────────────────────────────
    logger.info("=== Final Results ===\n%s", json.dumps(results, indent=2))
    with open(OUTPUT_PATH, "w") as f:
        json.dump(results, f, indent=2)
    logger.info("Saved to %s", OUTPUT_PATH)


if __name__ == "__main__":
    main()
