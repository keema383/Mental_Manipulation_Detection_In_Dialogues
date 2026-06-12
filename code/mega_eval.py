#!/venv/main/bin/python3.12
"""
Final Evaluation — Master Table. FIRST AND ONLY USE of test_20.jsonl.

Evaluates 4 checkpoints:
  1. Qwen2.5-7B-Instruct  zero-shot  (no adapter)
  2. Qwen2.5-7B-Instruct  3-shot     (no adapter)
  3. Qwen2.5-7B-Instruct  SFT        (05_sft/qwen_sft/)
  4. Qwen2.5-7B-Instruct  DPO        (06_dpo/qwen_dpo/)
"""
import gc, json, logging, os, re, sys
from datetime import datetime
import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)

DATA_DIR   = os.path.join(_ROOT, "data", "processed")
SFT_DIR    = os.path.join(_ROOT, "adapters", "qwen_sft")
DPO_DIR    = os.path.join(_ROOT, "adapters", "qwen_dpo")
OUT_DIR    = os.path.join(_ROOT, "results")
TRAIN_PATH = os.path.join(DATA_DIR, "train_60.jsonl")
TEST_PATH  = os.path.join(DATA_DIR, "test_20.jsonl")
BASE_MODEL = "Qwen/Qwen2.5-7B-Instruct"
LOG_FILE   = os.path.join(OUT_DIR, f"master_table_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")

os.makedirs(OUT_DIR, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(LOG_FILE)],
)
log = logging.getLogger(__name__)

log.info("=" * 70)
log.info("  FINAL EVALUATION — test_20.jsonl (FIRST USE)")
log.info("=" * 70)

SYSTEM_PROMPT = (
    "I will provide you with a dialogue. Please determine if it contains elements "
    "of mental manipulation. Just answer with 'Yes' or 'No', and don't add anything else."
)
GEN_KWARGS = dict(max_new_tokens=8, do_sample=False)

def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f]

train_data = load_jsonl(TRAIN_PATH)
test_data  = load_jsonl(TEST_PATH)
log.info(f"Test set: {len(test_data)} rows")

def build_few_shot_block(train_rows, seed=42):
    rng       = np.random.default_rng(seed)
    manip     = [r for r in train_rows if r["manipulative"] == 1]
    non_manip = [r for r in train_rows if r["manipulative"] == 0]
    with_tech    = [r for r in manip if r.get("technique", "")]
    without_tech = [r for r in manip if not r.get("technique", "")]
    ex1 = with_tech[int(rng.integers(len(with_tech)))]
    ex2 = (without_tech[int(rng.integers(len(without_tech)))]
           if without_tech else manip[int(rng.integers(len(manip)))])
    ex3 = non_manip[int(rng.integers(len(non_manip)))]
    return (
        f"Example 1 (manipulative):\nDialogue: {ex1['dialogue']}\nAnswer: Yes\n\n"
        f"Example 2 (manipulative):\nDialogue: {ex2['dialogue']}\nAnswer: Yes\n\n"
        f"Example 3 (non-manipulative):\nDialogue: {ex3['dialogue']}\nAnswer: No\n\n"
    )

few_shot_block = build_few_shot_block(train_data)

def load_base_model():
    log.info(f"Loading base model: {BASE_MODEL}")
    bnb = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
    )
    mdl = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, quantization_config=bnb, device_map="auto",
        trust_remote_code=True, dtype=torch.bfloat16,
    )
    mdl.eval()
    tok = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    log.info(f"  VRAM: {torch.cuda.memory_allocated()/1e9:.1f} GB")
    return mdl, tok

def build_messages(dialogue, mode):
    if mode == "zero-shot":
        user_content = f"Dialogue: {dialogue}\nAnswer:"
    else:
        user_content = (
            f"Here are 3 examples:\n\n{few_shot_block}"
            f"Now classify this one:\nDialogue: {dialogue}\nAnswer:"
        )
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": user_content}]

def infer(model, tokenizer, messages):
    enc = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
    )
    if not isinstance(enc, torch.Tensor):
        enc = enc["input_ids"]
    enc = enc.to(model.device)
    with torch.no_grad():
        out = model.generate(enc, **GEN_KWARGS)
    return tokenizer.decode(out[0][enc.shape[-1]:], skip_special_tokens=True).strip()

def parse_answer(resp):
    lo = resp.lower().strip()
    if re.match(r"^yes", lo): return 1
    if re.match(r"^no",  lo): return 0
    if "yes" in lo[:20]:      return 1
    if "no"  in lo[:20]:      return 0
    return -1

def evaluate(model, tokenizer, test_rows, mode, label):
    gt, pred = [], []
    unparsed = 0
    for i, row in enumerate(test_rows):
        msgs = build_messages(row["dialogue"], mode)
        resp = infer(model, tokenizer, msgs)
        p    = parse_answer(resp)
        if p == -1:
            unparsed += 1
            p = 0
        gt.append(row["manipulative"])
        pred.append(p)
        if (i + 1) % 100 == 0:
            log.info(f"    [{label}] {i+1}/{len(test_rows)} ...")
        sys.stdout.flush()
    acc  = accuracy_score(gt, pred)
    prec = precision_score(gt, pred, zero_division=0)
    rec  = recall_score(gt, pred, zero_division=0)
    f1   = f1_score(gt, pred, zero_division=0)
    maf1 = f1_score(gt, pred, average="macro", zero_division=0)
    log.info(f"  [{label}]  Acc={acc:.4f}  P={prec:.4f}  R={rec:.4f}  "
             f"F1={f1:.4f}  MacroF1={maf1:.4f}  Unparsed={unparsed}")
    return {
        "accuracy": round(acc, 4), "precision": round(prec, 4),
        "recall":   round(rec, 4), "f1":        round(f1,   4),
        "macro_f1": round(maf1,4), "unparsed":  unparsed,
        "n_samples": len(test_rows),
    }

results = {}
model, tokenizer = load_base_model()

log.info("\n--- [1/4] Zero-Shot Baseline ---")
results["qwen_zero_shot"] = evaluate(model, tokenizer, test_data, "zero-shot", "ZeroShot")
results["qwen_zero_shot"]["checkpoint"] = "Qwen2.5-7B-Instruct (no adapter)"

log.info("\n--- [2/4] 3-Shot Baseline ---")
results["qwen_3_shot"] = evaluate(model, tokenizer, test_data, "3-shot", "3-Shot")
results["qwen_3_shot"]["checkpoint"] = "Qwen2.5-7B-Instruct (no adapter)"

log.info("\n--- [3/4] SFT Model ---")
model_sft = PeftModel.from_pretrained(model, SFT_DIR)
model_sft.eval()
results["qwen_sft"] = evaluate(model_sft, tokenizer, test_data, "zero-shot", "SFT")
results["qwen_sft"]["checkpoint"] = SFT_DIR
base_model_ref = model_sft.base_model
del model_sft
gc.collect()
torch.cuda.empty_cache()

log.info("\n--- [4/4] DPO Model ---")
model_dpo = PeftModel.from_pretrained(base_model_ref, DPO_DIR)
model_dpo.eval()
results["qwen_dpo"] = evaluate(model_dpo, tokenizer, test_data, "zero-shot", "DPO")
results["qwen_dpo"]["checkpoint"] = DPO_DIR
del model_dpo
gc.collect()
torch.cuda.empty_cache()

with open(f"{OUT_DIR}/master_table.json", "w") as f:
    json.dump(results, f, indent=2)

ROWS = [
    ("qwen_zero_shot", "Qwen2.5-7B-Instruct", "Zero-Shot"),
    ("qwen_3_shot",    "Qwen2.5-7B-Instruct", "3-Shot"),
    ("qwen_sft",       "Qwen2.5-7B-Instruct", "SFT"),
    ("qwen_dpo",       "Qwen2.5-7B-Instruct", "DPO"),
]
SEP = "+" + "-"*24 + "+" + "-"*11 + "+" + "-"*8 + "+" + "-"*8 + "+" + "-"*8 + "+" + "-"*8 + "+" + "-"*10 + "+"
HDR = ("| {:<22} | {:>9} | {:>6} | {:>6} | {:>6} | {:>6} | {:>8} |"
       .format("Model", "Mode", "Acc", "Prec", "Rec", "F1", "Macro-F1"))

log.info("\n\n" + "="*80)
log.info("  FINAL MASTER TABLE — test_20.jsonl  n=583")
log.info("="*80)
log.info(SEP); log.info(HDR); log.info(SEP)
for key, model_name, mode in ROWS:
    r = results.get(key, {})
    log.info(f"| {model_name:<22} | {mode:>9} | {r.get('accuracy',0):>6.4f} | {r.get('precision',0):>6.4f} | {r.get('recall',0):>6.4f} | {r.get('f1',0):>6.4f} | {r.get('macro_f1',0):>6.4f} |")
