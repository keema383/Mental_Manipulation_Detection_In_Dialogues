# Mental Manipulation Detection in Conversational Dialogue via Large Language Models

**Author:** Kima Badalyan  
**Supervisor:** Aram Butavyan  
**Institution:** American University of Armenia, College of Science and Engineering  

---

## Project Objective

This project investigates mental manipulation detection in dialogue using large language models.
We evaluate four modern open-source models under zero-shot and three-shot prompting, apply
QLoRA Supervised Fine-Tuning (SFT) and Direct Preference Optimization (DPO) to address
majority-class bias, and compare label-flip DPO preference pairs against reasoning-enriched
CoCoDistill pairs.

**Best result:** Qwen2.5-7B+DPO — F1=0.848, Macro-F1=0.694  
**Dataset:** MentalManip (consensus-labeled variant, 2,915 dialogues)  
**GPU used for training:** NVIDIA RTX 5090 (32GB VRAM)

---

## One-Command Reproduction

To reproduce all main results from the paper with a single command:

```bash
python code/reproduce_all.py
```

This runs the full pipeline: baseline prompting → SFT → DPO → CoCoDistill DPO → evaluation → figures → report.

To skip training and reproduce figures and tables from pre-saved results (no GPU required):

```bash
python code/reproduce_all.py --eval_only
```

**Expected outputs:**
- `results/master_table.json` — all evaluation results
- `results/cocodistill_results.json` — CoCoDistill experiment results
- `results/RESULTS_REPORT.csv` — full results table
- `paper/figures/` — all 5 figures

**Expected runtime:**
- `--eval_only`: under 30 minutes on any machine
- Full pipeline: approximately 6–10 hours on an NVIDIA GPU with 24GB+ VRAM

> **Note on GPU requirement:** `mega_eval.py` and `eval_cocodistill.py` require a CUDA-capable GPU
> to load the 7B/9B models for inference. Pre-computed results are already committed to `results/`
> so graders can run `--eval_only` to regenerate all figures and reports from saved outputs without
> needing a GPU. Full training and evaluation from scratch requires an NVIDIA GPU with at least 24GB VRAM.

---

## Required Software and Libraries

**Python:** 3.10+  
**CUDA:** 12.x (required for training and full evaluation only)

Install all dependencies:

```bash
pip install -r requirements.txt
```

> **Note:** `flash-attn` is optional and requires CUDA. If needed, install manually:
> ```bash
> pip install flash-attn --no-build-isolation
> ```

---

## Project Structure

```
capstone_project/
├── paper/                        IEEE conference paper
│   ├── main.tex
│   ├── IEEEtran.cls
│   ├── figures/                  All 5 paper figures
│   └── Capstone_Final_Paper.pdf
│
├── code/                         All training and evaluation scripts
│   ├── reproduce_all.py          One-command reproduction entry point
│   ├── run_baselines.py
│   ├── run_sft.py
│   ├── run_sft_gemma.py
│   ├── run_dpo.py
│   ├── run_dpo_gemma.py
│   ├── run_dpo_qwen_cocodistill.py
│   ├── run_dpo_gemma_cocodistill.py
│   ├── run_gemma_eval.py
│   ├── eval_cocodistill.py
│   ├── mega_eval.py
│   ├── generate_figures.py
│   └── generate_report.py
│
├── data/
│   ├── raw/                      Original dataset files
│   │   ├── mentalmanip_con.csv
│   │   ├── MentalManip_con_correct_data.json
│   │   └── MentalManip_con_incorrect_data.json
│   ├── processed/                Train/val/test splits
│   │   ├── train_60.jsonl
│   │   ├── val_20.jsonl
│   │   └── test_20.jsonl
│   └── DATA.md
│
├── adapters/                     Saved LoRA adapter weights (pre-trained)
│   ├── qwen_sft/
│   ├── gemma_sft/
│   ├── qwen_dpo/
│   ├── gemma_dpo/
│   ├── qwen_dpo_cocodistill/
│   └── gemma_dpo_cocodistill/
│
├── results/                      Pre-computed evaluation outputs
│   ├── master_table.json
│   ├── cocodistill_results.json
│   ├── tournament_summary.json
│   ├── gemma_eval_results.json
│   ├── RESULTS_REPORT.md
│   └── RESULTS_REPORT.csv
│
├── logs/                         Training logs
│   ├── qwen_cocodistill.log
│   └── gemma_cocodistill.log
│
├── extras/                       Poster and submission files
│   ├── Final_Poster.pdf
│   ├── Conference_Paper_Submission.pdf
│   └── Conference_Submission_Email.pdf
│
├── README.md
└── requirements.txt
```

---

## Step-by-Step Reproduction

If you prefer to run each step individually:

### 1. Baseline Prompting Tournament
```bash
python code/run_baselines.py
```
Evaluates all 4 models (Llama-3.1-8B, Qwen2.5-7B, Gemma-2-9B, DeepSeek-7B) under zero-shot
and three-shot conditions. Results saved to `results/tournament_summary.json`.

### 2. Supervised Fine-Tuning (SFT)
```bash
python code/run_sft.py
python code/run_sft_gemma.py
```
Trains QLoRA adapters for Qwen2.5-7B and Gemma-2-9B. Adapters saved to `adapters/qwen_sft/`
and `adapters/gemma_sft/`.

### 3. DPO — Label-Flip Pairs
```bash
python code/run_dpo.py
python code/run_dpo_gemma.py
```
Trains DPO on top of SFT adapters using label-flip preference pairs. Adapters saved to
`adapters/qwen_dpo/` and `adapters/gemma_dpo/`.

### 4. DPO — CoCoDistill Pairs
```bash
python code/run_dpo_qwen_cocodistill.py
python code/run_dpo_gemma_cocodistill.py
```
Trains DPO using reasoning-enriched CoCoDistill preference pairs. Adapters saved to
`adapters/qwen_dpo_cocodistill/` and `adapters/gemma_dpo_cocodistill/`.

### 5. Evaluation
```bash
python code/mega_eval.py
python code/run_gemma_eval.py
python code/eval_cocodistill.py
```
Evaluates all adapters on the held-out test set. Results saved to `results/`.

### 6. Generate Figures and Report
```bash
python code/generate_figures.py
python code/generate_report.py
```
Generates all 5 paper figures to `paper/figures/` and the results report to `results/`.

---

## How Figures and Tables Were Generated

All figures are generated by `code/generate_figures.py` from results stored in `results/`.

| Figure | File | Paper reference |
|--------|------|----------------|
| Hyperparameter configuration | `fig1_hyperparameter_table.png` | Fig. 1 |
| Baseline F1 and Macro-F1 by model | `fig2_baseline_tournament.png` | Fig. 2 |
| F1 and Macro-F1 across training stages | `fig3_training_progression.png` | Fig. 3 |
| Precision-recall tradeoff | `fig4_precision_recall_tradeoff.png` | Fig. 4 |
| Best baselines vs fine-tuned models | `fig5_final_comparison.png` | Fig. 5 |

All tables in the paper are derived from:

| File | Contents |
|------|----------|
| `results/master_table.json` | All prompting and fine-tuning evaluation results |
| `results/cocodistill_results.json` | CoCoDistill DPO experiment results |
| `results/tournament_summary.json` | Baseline prompting tournament summary |

---

## Key Results

| Model | Stage | F1 | Macro-F1 |
|-------|-------|----|----------|
| Gemma-2-9B | 3-shot (best baseline) | 0.836 | 0.608 |
| Qwen2.5-7B | SFT | 0.837 | 0.544 |
| Qwen2.5-7B | DPO (ours) | **0.848** | **0.694** |
| Gemma-2-9B | DPO (ours) | 0.828 | 0.678 |
| Qwen2.5-7B | CoCoDistill DPO | 0.836 | 0.567 |
| Gemma-2-9B | CoCoDistill DPO | 0.836 | 0.557 |

---

## Citation

```
Badalyan, K., & Butavyan, A. (2025). Mental Manipulation Detection
in Conversational Dialogue via Large Language Models.
American University of Armenia, Capstone Project.
```
