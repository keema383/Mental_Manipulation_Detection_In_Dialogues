import json, csv, os
from pathlib import Path

ROOT       = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
tournament = json.loads((ROOT / "results" / "tournament_summary.json").read_text())
master     = json.loads((ROOT / "results" / "master_table.json").read_text())

def pct(v): return f"{v*100:.2f}%"

def md_table(headers, rows):
    widths = [max(len(str(h)), max((len(str(r[i])) for r in rows), default=0))
              for i, h in enumerate(headers)]
    def line(cells):
        return "| " + " | ".join(str(c).ljust(w) for c, w in zip(cells, widths)) + " |"
    sep = "|" + "|".join("-" * (w + 2) for w in widths) + "|"
    return "\n".join([line(headers), sep] + [line(r) for r in rows])

def bar(f1, width=38):
    filled = round(f1 * width)
    return "[" + "#" * filled + "." * (width - filled) + "] " + f"{f1*100:.1f}%"

# ── Section 1: Baseline tournament ────────────────────────────────────────────
MODELS = [
    ("Llama-3.1-8B", "llama3"),
    ("Qwen2.5-7B",   "qwen"),
    ("DeepSeek-7B",  "deepseek"),
    ("Gemma-2-9B",   "gemma2"),
]
SHOTS = [("Zero-shot", "zero_shot"), ("3-shot", "3_shot")]

bl_rows = []
for mname, mkey in MODELS:
    for sname, skey in SHOTS:
        d = tournament[f"{mkey}_{skey}"]
        bl_rows.append((mname, sname,
                        pct(d["accuracy"]), pct(d["precision"]),
                        pct(d["recall"]),   pct(d["f1"]), pct(d["macro_f1"])))
sec1 = md_table(["Model", "Mode", "Accuracy", "Precision", "Recall", "F1", "Macro-F1"], bl_rows)

# ── Section 2: Qwen progression ───────────────────────────────────────────────
QWEN_STAGES = [
    ("Zero-shot", "qwen_zero_shot", master),
    ("3-shot",    "qwen_3_shot",    master),
    ("SFT",       "qwen_sft",       master),
    ("DPO",       "qwen_dpo",       master),
]
qwen_rows = []
for sname, key, src in QWEN_STAGES:
    d = src[key]
    qwen_rows.append((sname, pct(d["accuracy"]), pct(d["precision"]),
                      pct(d["recall"]), pct(d["f1"]), pct(d["macro_f1"])))
sec2 = md_table(["Stage", "Accuracy", "Precision", "Recall", "F1", "Macro-F1"], qwen_rows)

# ── Section 3: Gemma progression ──────────────────────────────────────────────
GEMMA_STAGES = [
    ("Zero-shot", "gemma_zero_shot", master),
    ("3-shot",    "gemma_3_shot",    master),
    ("SFT",       "gemma_sft",       master),
    ("DPO",       "gemma_dpo",       master),
]
gemma_rows = []
for sname, key, src in GEMMA_STAGES:
    d = src[key]
    gemma_rows.append((sname, pct(d["accuracy"]), pct(d["precision"]),
                       pct(d["recall"]), pct(d["f1"]), pct(d["macro_f1"])))
sec3 = md_table(["Stage", "Accuracy", "Precision", "Recall", "F1", "Macro-F1"], gemma_rows)

# ── Section 4: Final comparison ────────────────────────────────────────────────
def best_of(mkey, src=tournament):
    cands = {k: v for k, v in src.items() if k.startswith(mkey)}
    return max(cands.values(), key=lambda d: d["f1"])

FINAL = [
    ("Llama-3.1-8B (best bl.)",  best_of("llama3")),
    ("Qwen2.5-7B (best bl.)",    best_of("qwen")),
    ("DeepSeek-7B (best bl.)",   best_of("deepseek")),
    ("Gemma-2-9B (best bl.)",    best_of("gemma2")),
    ("Qwen2.5-7B + SFT",         master["qwen_sft"]),
    ("Qwen2.5-7B + DPO",         master["qwen_dpo"]),
    ("Gemma-2-9B + SFT",         master["gemma_sft"]),
    ("Gemma-2-9B + DPO",         master["gemma_dpo"]),
]
fin_rows = [(label, pct(d["accuracy"]), pct(d["precision"]),
             pct(d["recall"]), pct(d["f1"]), pct(d["macro_f1"])) for label, d in FINAL]
sec4 = md_table(["Model / Variant", "Accuracy", "Precision", "Recall", "F1", "Macro-F1"], fin_rows)

# ── Section 5: Key findings ────────────────────────────────────────────────────
qdpo = master["qwen_dpo"];  qzs = master["qwen_zero_shot"];  qsft = master["qwen_sft"]
gdpo = master["gemma_dpo"]; gzs = master["gemma_zero_shot"]; gsft = master["gemma_sft"]
g2   = best_of("gemma2")

def pp(a, b, m): return (a[m] - b[m]) * 100

rows_delta = [
    ("Qwen DPO vs Zero-shot (full journey)",     pp(qdpo, qzs,  "accuracy"), pp(qdpo, qzs,  "f1"), pp(qdpo, qzs,  "macro_f1")),
    ("Qwen SFT vs Zero-shot",                    pp(qsft, qzs,  "accuracy"), pp(qsft, qzs,  "f1"), pp(qsft, qzs,  "macro_f1")),
    ("Qwen DPO vs SFT",                          pp(qdpo, qsft, "accuracy"), pp(qdpo, qsft, "f1"), pp(qdpo, qsft, "macro_f1")),
    ("Gemma DPO vs Zero-shot (full journey)",    pp(gdpo, gzs,  "accuracy"), pp(gdpo, gzs,  "f1"), pp(gdpo, gzs,  "macro_f1")),
    ("Gemma DPO vs SFT",                         pp(gdpo, gsft, "accuracy"), pp(gdpo, gsft, "f1"), pp(gdpo, gsft, "macro_f1")),
    ("Qwen DPO vs best baseline (Gemma-2 3-sh)", pp(qdpo, g2,   "accuracy"), pp(qdpo, g2,   "f1"), pp(qdpo, g2,   "macro_f1")),
    ("Qwen DPO vs Gemma DPO",                    pp(qdpo, gdpo, "accuracy"), pp(qdpo, gdpo, "f1"), pp(qdpo, gdpo, "macro_f1")),
]
delta_table = md_table(
    ["Comparison", "Delta Accuracy", "Delta F1", "Delta Macro-F1"],
    [(r[0], f"{r[1]:+.2f} pp", f"{r[2]:+.2f} pp", f"{r[3]:+.2f} pp") for r in rows_delta])

qsft_recall      = qsft["recall"] * 100
qsft_mf1_val     = qsft["macro_f1"] * 100
qd_vs_qs_mf1     = pp(qdpo, qsft, "macro_f1")
gd_vs_gs_mf1     = pp(gdpo, gsft, "macro_f1")
ds3_f1_val       = tournament["deepseek_3_shot"]["f1"] * 100
ds0_f1_val       = tournament["deepseek_zero_shot"]["f1"] * 100
qd_vs_g2_f1      = pp(qdpo, g2,   "f1")
qd_vs_gd_f1      = pp(qdpo, gdpo, "f1")
qd_vs_gd_mf1     = pp(qdpo, gdpo, "macro_f1")

bullets = [
    f"- Qwen SFT boosts recall to {qsft_recall:.1f}% but Macro-F1 *drops* to {qsft_mf1_val:.2f}% (majority-class over-prediction).",
    f"- Qwen DPO recovers class balance: Macro-F1 rises {qd_vs_qs_mf1:+.2f} pp over SFT.",
    f"- Gemma DPO similarly improves Macro-F1 {gd_vs_gs_mf1:+.2f} pp over its SFT.",
    f"- DeepSeek 3-shot *regresses* vs zero-shot (F1 {ds3_f1_val:.2f}% vs {ds0_f1_val:.2f}%) -- unique among all models.",
    f"- Qwen-DPO beats the strongest no-training baseline (Gemma-2 3-shot) by {qd_vs_g2_f1:+.2f} pp F1.",
    f"- Qwen-DPO beats Gemma-DPO by {qd_vs_gd_f1:+.2f} pp F1 and {qd_vs_gd_mf1:+.2f} pp Macro-F1.",
]
sec5 = delta_table + "\n\n**Notable observations:**\n" + "\n".join(bullets)

# ── Section 6: ASCII bar chart ─────────────────────────────────────────────────
CHART = [
    ("Llama   ZS",   tournament["llama3_zero_shot"]["f1"]),
    ("Llama   3S",   tournament["llama3_3_shot"]["f1"]),
    ("DeepSeek ZS",  tournament["deepseek_zero_shot"]["f1"]),
    ("DeepSeek 3S",  tournament["deepseek_3_shot"]["f1"]),
    ("Gemma   ZS",   master["gemma_zero_shot"]["f1"]),
    ("Gemma   3S",   master["gemma_3_shot"]["f1"]),
    ("Qwen    ZS",   master["qwen_zero_shot"]["f1"]),
    ("Qwen    3S",   master["qwen_3_shot"]["f1"]),
    ("Qwen    SFT",  master["qwen_sft"]["f1"]),
    ("Qwen    DPO",  master["qwen_dpo"]["f1"]),
    ("Gemma   SFT",  master["gemma_sft"]["f1"]),
    ("Gemma   DPO",  master["gemma_dpo"]["f1"]),
]
lw = max(len(l) for l, _ in CHART)
chart_lines = ["F1 Score  (bar width proportional to score, max = 1.00)", ""]
for label, f1v in CHART:
    chart_lines.append(f"  {label.ljust(lw)}  {bar(f1v)}")

# ── Assemble markdown ──────────────────────────────────────────────────────────
sections = [
    "# Research Results Report", "",
    "> Auto-generated by `generate_report.py`  ",
    "> Sources: `tournament_summary.json` + `master_table.json`",
    "", "---", "",
    "## 1. Baseline Tournament", "", sec1, "", "---", "",
    "## 2. Qwen2.5-7B Training Progression", "", sec2, "", "---", "",
    "## 3. Gemma-2-9B Training Progression", "", sec3, "", "---", "",
    "## 4. Final Model Comparison", "", sec4, "", "---", "",
    "## 5. Key Findings", "", sec5, "", "---", "",
    "## 6. F1 Score Bar Chart", "", "```",
] + chart_lines + ["```", ""]

(ROOT / "results" / "RESULTS_REPORT.md").write_text("\n".join(sections))
print("RESULTS_REPORT.md written.")

# ── CSV ────────────────────────────────────────────────────────────────────────
csv_rows = [["section", "model", "mode", "accuracy", "precision",
             "recall", "f1", "macro_f1", "unparsed", "n_samples"]]
for mname, mkey in MODELS:
    for sname, skey in SHOTS:
        d = tournament[f"{mkey}_{skey}"]
        csv_rows.append(["baseline", mname, sname,
                         round(d["accuracy"], 4), round(d["precision"], 4),
                         round(d["recall"], 4), round(d["f1"], 4),
                         round(d["macro_f1"], 4), d["unparsed"], d["n_samples"]])
for sname, key, src in QWEN_STAGES:
    d = src[key]
    csv_rows.append(["qwen_progression", "Qwen2.5-7B", sname,
                     round(d["accuracy"], 4), round(d["precision"], 4),
                     round(d["recall"], 4), round(d["f1"], 4),
                     round(d["macro_f1"], 4), d["unparsed"], d["n_samples"]])
for sname, key, src in GEMMA_STAGES:
    d = src[key]
    csv_rows.append(["gemma_progression", "Gemma-2-9B", sname,
                     round(d["accuracy"], 4), round(d["precision"], 4),
                     round(d["recall"], 4), round(d["f1"], 4),
                     round(d["macro_f1"], 4), d["unparsed"], d["n_samples"]])
for label, d in FINAL:
    csv_rows.append(["final_comparison", label, "best",
                     round(d["accuracy"], 4), round(d["precision"], 4),
                     round(d["recall"], 4), round(d["f1"], 4),
                     round(d["macro_f1"], 4), d.get("unparsed", 0), d.get("n_samples", 583)])
with open(ROOT / "results" / "RESULTS_REPORT.csv", "w", newline="") as f:
    csv.writer(f).writerows(csv_rows)
print("RESULTS_REPORT.csv written.")
