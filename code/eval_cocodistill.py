import json
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

SYSTEM_PROMPT = (
    "I will provide you with a dialogue. Please determine if it contains elements "
    "of mental manipulation. Just answer with 'Yes' or 'No', and don't add anything else."
)

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)

TEST_PATH    = os.path.join(_ROOT, "data", "processed", "test_20.jsonl")
RESULTS_PATH = os.path.join(_ROOT, "results", "cocodistill_results.json")

MODELS = {
    "qwen_cocodistill_dpo": {
        "base": "Qwen/Qwen2.5-7B-Instruct",
        "adapter": os.path.join(_ROOT, "adapters", "qwen_dpo_cocodistill"),
        "gemma": False,
    },
    "gemma_cocodistill_dpo": {
        "base": "google/gemma-2-9b-it",
        "adapter": os.path.join(_ROOT, "adapters", "gemma_dpo_cocodistill"),
        "gemma": True,
    },
}


def load_test_data():
    with open(TEST_PATH) as f:
        return [json.loads(l) for l in f if l.strip()]


def build_prompt(dialogue, is_gemma, tokenizer):
    if is_gemma:
        user_content = f"[SYSTEM INSTRUCTION] {SYSTEM_PROMPT}\n\n{dialogue}"
        messages = [{"role": "user", "content": user_content}]
    else:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": dialogue},
        ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


def parse_response(text):
    text = text.strip().lower()
    if text.startswith("yes"):
        return 1
    if text.startswith("no"):
        return 0
    if "yes" in text:
        return 1
    return 0


def evaluate_model(name, config, test_data):
    print(f"\nEvaluating: {name}")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(config["base"], trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        config["base"],
        quantization_config=bnb_config,
        device_map="auto",
        dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(model, config["adapter"])
    model.eval()
    print(f"  Model loaded from {config['adapter']}")

    preds, labels = [], []
    for i, sample in enumerate(test_data):
        if i % 100 == 0:
            print(f"  {i}/{len(test_data)}...")

        prompt_text = build_prompt(sample["dialogue"], config["gemma"], tokenizer)
        inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=10,
                do_sample=False,
                temperature=1.0,
                pad_token_id=tokenizer.eos_token_id,
            )

        new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
        response = tokenizer.decode(new_tokens, skip_special_tokens=True)
        preds.append(parse_response(response))
        labels.append(int(sample["manipulative"]))

    acc = accuracy_score(labels, preds)
    prec, rec, f1, _ = precision_recall_fscore_support(
        labels, preds, average="binary", zero_division=0
    )
    _, _, macro_f1, _ = precision_recall_fscore_support(
        labels, preds, average="macro", zero_division=0
    )

    result = {
        "accuracy": round(float(acc), 4),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "f1": round(float(f1), 4),
        "macro_f1": round(float(macro_f1), 4),
        "n_samples": len(test_data),
    }
    print(f"  {result}")

    del model
    torch.cuda.empty_cache()
    return result


def main():
    test_data = load_test_data()
    print(f"Test samples: {len(test_data)}")

    all_results = {}
    for name, config in MODELS.items():
        adapter_path = config["adapter"]
        if not os.path.isdir(adapter_path):
            print(f"SKIP {name}: adapter not found at {adapter_path}")
            continue
        all_results[name] = evaluate_model(name, config, test_data)

    print("\n" + "=" * 70)
    print(f"{'Model':<35} {'Acc':>6} {'Prec':>6} {'Rec':>6} {'F1':>6} {'MacF1':>7}")
    print("-" * 70)
    for name, m in all_results.items():
        print(
            f"{name:<35} {m['accuracy']:>6.4f} {m['precision']:>6.4f} "
            f"{m['recall']:>6.4f} {m['f1']:>6.4f} {m['macro_f1']:>7.4f}"
        )

    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    with open(RESULTS_PATH, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
