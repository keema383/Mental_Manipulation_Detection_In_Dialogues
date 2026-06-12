#!/venv/main/bin/python3.12
import gc, json, logging, os, re, sys
from datetime import datetime
import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)

DATA_DIR   = os.path.join(_ROOT, "data", "processed")
OUT_DIR    = os.path.join(_ROOT, "results")
TRAIN_PATH = os.path.join(DATA_DIR, "train_60.jsonl")
TEST_PATH  = os.path.join(DATA_DIR, "test_20.jsonl")
LOG_FILE   = os.path.join(OUT_DIR, "baseline_run.log")

os.makedirs(OUT_DIR, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(LOG_FILE)],
)
log = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "I will provide you with a dialogue. Please determine if it contains elements "
    "of mental manipulation. Just answer with 'Yes' or 'No', and don't add anything else."
)

GEN_KWARGS = dict(max_new_tokens=8, do_sample=False)

MODELS = [
    {"key": "llama3",   "model_id": "meta-llama/Llama-3.1-8B-Instruct",
     "short": "Llama-3.1-8B",   "gemma": False},
    {"key": "qwen",     "model_id": "Qwen/Qwen2.5-7B-Instruct",
     "short": "Qwen2.5-7B",     "gemma": False},
    {"key": "deepseek", "model_id": "deepseek-ai/deepseek-llm-7b-chat",
     "short": "DeepSeek-7B",    "gemma": False,
     "note": "DeepSeek-V2.5 is 236B MoE; deepseek-llm-7b-chat substituted"},
    {"key": "gemma2",   "model_id": "google/gemma-2-9b-it",
     "short": "Gemma-2-9B",     "gemma": True},
]

def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f]

log.info("Loading data ...")
train_data = load_jsonl(TRAIN_PATH)
test_data  = load_jsonl(TEST_PATH)
log.info(f"  Train : {len(train_data)} rows")
log.info(f"  Test  : {len(test_data)} rows  (zero-touch)")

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
log.info("  3-shot examples built (seed=42).")

def load_model(model_id):
    log.info(f"  Loading tokenizer: {model_id}")
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    log.info("  Loading model in 4-bit NF4 ...")
    mdl = AutoModelForCausalLM.from_pretrained(
        model_id, quantization_config=bnb, device_map="auto",
        trust_remote_code=True, dtype=torch.bfloat16,
    )
    mdl.eval()
    log.info(f"  VRAM: {torch.cuda.memory_allocated()/1e9:.1f} GB / "
             f"{torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
    return mdl, tok

def unload(model):
    del model
    gc.collect()
    torch.cuda.empty_cache()
    log.info("  Model unloaded.")

def build_messages(dialogue, mode, is_gemma):
    if mode == "zero-shot":
        user_content = f"Dialogue: {dialogue}\nAnswer:"
    else:
        user_content = (
            f"Here are 3 examples:\n\n{few_shot_block}"
            f"Now classify this one:\nDialogue: {dialogue}\nAnswer:"
        )
    if is_gemma:
        return [{"role": "user", "content": f"{SYSTEM_PROMPT}\n\n{user_content}"}]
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

def evaluate(model, tokenizer, test_rows, mode, short, is_gemma):
    gt, pred = [], []
    unparsed = 0
    for i, row in enumerate(test_rows):
        msgs = build_messages(row["dialogue"], mode, is_gemma)
        resp = infer(model, tokenizer, msgs)
        p    = parse_answer(resp)
        if p == -1:
            unparsed += 1
            p = 0
        gt.append(row["manipulative"])
        pred.append(p)
        if (i + 1) % 100 == 0:
            log.info(f"    [{short} | {mode}] {i+1}/{len(test_rows)} ...")
        sys.stdout.flush()
    acc  = accuracy_score(gt, pred)
    prec = precision_score(gt, pred, zero_division=0)
    rec  = recall_score(gt, pred, zero_division=0)
    f1   = f1_score(gt, pred, zero_division=0)
    maf1 = f1_score(gt, pred, average="macro", zero_division=0)
    log.info(f"  [{short} | {mode}]  Acc={acc:.4f}  P={prec:.4f}  R={rec:.4f}  "
             f"F1={f1:.4f}  MacroF1={maf1:.4f}  Unparsed={unparsed}")
    return {
        "accuracy": round(acc, 4), "precision": round(prec, 4),
        "recall":   round(rec, 4), "f1":        round(f1,   4),
        "macro_f1": round(maf1,4), "unparsed":  unparsed,
        "n_samples": len(test_rows),
    }

tournament = {}
for cfg in MODELS:
    key, mid, short, is_gemma = cfg["key"], cfg["model_id"], cfg["short"], cfg["gemma"]
    log.info(f"\n{'='*70}")
    log.info(f"  MODEL: {short}  ({mid})")
    if "note" in cfg:
        log.info(f"  NOTE : {cfg['note']}")
    log.info(f"{'='*70}")
    try:
        model, tokenizer = load_model(mid)
        for mode in ("zero-shot", "3-shot"):
            log.info(f"  Running {mode} ({len(test_data)} samples) ...")
            r = evaluate(model, tokenizer, test_data, mode, short, is_gemma)
            r["model_id"]    = mid
            r["model_short"] = short
            tag = f"{key}_{mode.replace('-','_')}"
            tournament[tag] = r
    except Exception as e:
        log.error(f"  FAILED: {e}")
        for mode in ("zero-shot", "3-shot"):
            tag = f"{key}_{mode.replace('-','_')}"
            tournament[tag] = {"error": str(e), "model_id": mid, "model_short": short}
    finally:
        try:
            unload(model)
        except Exception:
            pass

with open(f"{OUT_DIR}/tournament_summary.json", "w") as f:
    json.dump(tournament, f, indent=2)

log.info("\n\n" + "="*70)
log.info("  BASELINE TOURNAMENT COMPLETE")
log.info(f"  Results -> {OUT_DIR}/tournament_summary.json")
log.info("="*70)
