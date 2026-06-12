"""
Publication-quality figure generation for research package.
Generates 5 figures to final_delivery/figures/.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

# ---------------------------------------------------------------------------
# Global style
# ---------------------------------------------------------------------------
sns.set_style("whitegrid")
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})

C_BLUE      = "#2196F3"
C_BLUE_LT   = "#90CAF9"
C_ORANGE    = "#FF6F00"
C_ORANGE_LT = "#FFCC80"
C_GREEN     = "#2E7D32"
C_GREEN_LT  = "#A5D6A7"
C_RED       = "#C62828"
C_GRAY      = "#757575"

BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGURES_DIR = os.path.join(BASE_DIR, "paper", "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Figure 1 — Baseline Tournament (grouped bar, 12x6)
# ---------------------------------------------------------------------------
def fig1_baseline_tournament():
    models = ["Llama-3.1\n(8B)", "Qwen2.5\n(7B)", "DeepSeek\n(7B)", "Gemma-2\n(9B)"]
    f1_zero   = [0.8171, 0.7023, 0.6481, 0.8208]
    f1_three  = [0.8148, 0.7760, 0.4936, 0.8364]
    mac_zero  = [0.4140, 0.6029, 0.5032, 0.4321]
    mac_three = [0.5115, 0.6441, 0.4553, 0.6075]

    x = np.arange(len(models))
    w = 0.18
    offsets = [-1.5*w, -0.5*w, 0.5*w, 1.5*w]

    fig, ax = plt.subplots(figsize=(14, 6))

    bars_data = [
        (f1_zero,   C_BLUE,      "F1 Zero-shot"),
        (f1_three,  C_BLUE_LT,   "F1 3-shot"),
        (mac_zero,  C_ORANGE,    "Macro-F1 Zero-shot"),
        (mac_three, C_ORANGE_LT, "Macro-F1 3-shot"),
    ]

    for (vals, color, label), offset in zip(bars_data, offsets):
        bars = ax.bar(x + offset, vals, width=w, color=color, label=label,
                      edgecolor="white", linewidth=0.5)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.012,
                    f"{val:.2f}",
                    ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    ax.axhline(y=0.80, color="#757575", linestyle="--", linewidth=1, alpha=0.7)

    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Score")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_title("Baseline Tournament: F1 and Macro-F1 by Model and Prompt Mode")
    ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", borderaxespad=0, frameon=False)
    fig.tight_layout(rect=[0, 0, 0.82, 1])
    path = os.path.join(FIGURES_DIR, "fig2_baseline_tournament.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ---------------------------------------------------------------------------
# Figure 2 — Training Progression (line chart, 10x6)
# ---------------------------------------------------------------------------
def fig2_training_progression():
    stages = ["Zero-shot", "3-shot", "SFT", "DPO"]
    x = np.arange(len(stages))

    qwen_f1  = [0.7023, 0.7760, 0.8372, 0.8483]
    qwen_mac = [0.6029, 0.6441, 0.5436, 0.6941]
    gem_f1   = [0.8208, 0.8364, 0.8100, 0.8281]
    gem_mac  = [0.4321, 0.6075, 0.5570, 0.6777]

    fig, ax = plt.subplots(figsize=(10, 6))

    # DPO shaded region
    ax.axvspan(2.5, 3.5, color="#E8F5E9", alpha=0.3, zorder=0)

    # Fine-tuning vertical separator
    ax.axvline(1.5, color=C_GRAY, linestyle="--", linewidth=1.2, zorder=1)
    ax.text(1.54, 0.91, "Fine-tuning begins", rotation=90, va="top",
            fontsize=9, color=C_GRAY)

    lines_cfg = [
        (qwen_f1,  C_BLUE,   "solid",  "o", 2.5, "Qwen F1"),
        (qwen_mac, C_BLUE,   "dashed", "s", 2.0, "Qwen Macro-F1"),
        (gem_f1,   C_ORANGE, "solid",  "o", 2.5, "Gemma F1"),
        (gem_mac,  C_ORANGE, "dashed", "s", 2.0, "Gemma Macro-F1"),
    ]

    # Per-point label offsets in data units: (dx, dy), order: Zero-shot, 3-shot, SFT, DPO
    point_offsets = {
        "Qwen F1":        [(-0.15, +0.02), (-0.15, +0.02), (-0.15, +0.02), (+0.05, +0.02)],
        "Qwen Macro-F1":  [(-0.15, -0.03), (+0.05, +0.02), (+0.05, -0.03), (+0.05, -0.03)],
        "Gemma F1":       [(+0.05, +0.02), (+0.05, +0.02), (+0.05, +0.02), (-0.15, +0.02)],
        "Gemma Macro-F1": [(+0.05, -0.03), (-0.15, -0.03), (-0.15, -0.03), (-0.15, -0.03)],
    }

    for vals, color, ls, marker, lw, label in lines_cfg:
        ax.plot(x, vals, color=color, linestyle=ls, marker=marker,
                linewidth=lw, markersize=7, label=label, zorder=3)
        for xi, yi, (dx, dy) in zip(x, vals, point_offsets[label]):
            ax.annotate(f"{yi:.4f}", xy=(xi, yi), xycoords="data",
                        xytext=(xi + dx, yi + dy), textcoords="data",
                        fontsize=8, color=color)

    ax.set_xlim(-0.4, 3.6)
    ax.set_ylim(0.35, 0.95)
    ax.set_xticks(x)
    ax.set_xticklabels(stages)
    ax.set_ylabel("Score")
    ax.set_title("Training Progression: F1 and Macro-F1 across Stages")
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    path = os.path.join(FIGURES_DIR, "fig3_training_progression.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ---------------------------------------------------------------------------
# Figure 3 — Final Model Comparison (grouped bar, 12x6)
# ---------------------------------------------------------------------------
def fig3_final_comparison():
    labels = [
        "Llama-3.1\n(best bl.)", "DeepSeek\n(best bl.)",
        "Gemma-2\n(best bl.)",   "Qwen\n(best bl.)",
        "Qwen2.5\n+DPO",         "Gemma-2\n+DPO",
    ]
    f1_vals  = [0.8171, 0.6481, 0.8364, 0.7760, 0.8483, 0.8281]
    mac_vals = [0.5115, 0.5032, 0.6075, 0.6441, 0.6941, 0.6777]

    f1_colors  = [C_BLUE_LT, C_BLUE_LT, C_BLUE_LT, C_BLUE_LT, "#1565C0", "#43A047"]
    mac_colors = [C_ORANGE_LT, C_ORANGE_LT, C_ORANGE_LT, C_ORANGE_LT, "#E65100", "#FDD835"]

    x = np.arange(len(labels))
    w = 0.32

    fig, ax = plt.subplots(figsize=(14, 6))

    bars_f1  = ax.bar(x - w/2, f1_vals,  width=w, color=f1_colors,
                      edgecolor="white", linewidth=0.5)
    bars_mac = ax.bar(x + w/2, mac_vals, width=w, color=mac_colors,
                      edgecolor="white", linewidth=0.5)

    for bar, val in zip(bars_f1, f1_vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.012,
                f"{val:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    for bar, val in zip(bars_mac, mac_vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.012,
                f"{val:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.axvline(3.5, color=C_GRAY, linestyle="--", linewidth=1.3, zorder=0)

    # "★ Best" label above Qwen+DPO F1 bar (index 4)
    bar_top_x = bars_f1[4].get_x() + bars_f1[4].get_width() / 2
    bar_top_y = bars_f1[4].get_height()
    ax.text(bar_top_x, bar_top_y + 0.04, "★ Best",
            ha="center", va="bottom", fontsize=9, color="#1565C0", fontweight="bold")

    legend_handles = [
        mpatches.Patch(color=C_BLUE_LT,   label="Baseline F1"),
        mpatches.Patch(color=C_ORANGE_LT, label="Baseline Macro-F1"),
        mpatches.Patch(color="#1565C0",   label="Qwen+DPO F1"),
        mpatches.Patch(color="#E65100",   label="Qwen+DPO Macro-F1"),
        mpatches.Patch(color="#43A047",   label="Gemma+DPO F1"),
        mpatches.Patch(color="#FDD835",   label="Gemma+DPO Macro-F1"),
    ]
    ax.legend(handles=legend_handles, bbox_to_anchor=(1.01, 1), loc="upper left",
              borderaxespad=0, frameon=False, fontsize=9)

    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Score")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title("Final Model Comparison: Best Prompting Baselines vs Fine-tuned Models")
    fig.tight_layout()
    path = os.path.join(FIGURES_DIR, "fig5_final_comparison.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ---------------------------------------------------------------------------
# Figure 4 — Precision-Recall Tradeoff (scatter + arrows, 10x6)
# ---------------------------------------------------------------------------
def fig4_precision_recall_tradeoff():
    stages = ["Zero-shot", "3-shot", "SFT", "DPO"]

    qwen_p = [0.7853, 0.7828, 0.7225, 0.7848]
    qwen_r = [0.6352, 0.7692, 0.9950, 0.9231]
    gem_p  = [0.6960, 0.7423, 0.7232, 0.7832]
    gem_r  = [1.0000, 0.9578, 0.9206, 0.8784]

    fig, ax = plt.subplots(figsize=(11, 7))

    # F1 iso-contour lines — labels at right edge (x=1.03) using data coords
    r_range = np.linspace(0.50, 1.05, 500)
    for f1_val, f1_label in [(0.70, "F1=0.70"), (0.80, "F1=0.80"), (0.85, "F1=0.85")]:
        denom = 2 * r_range - f1_val
        with np.errstate(divide="ignore", invalid="ignore"):
            p_curve = np.where(denom > 0, f1_val * r_range / denom, np.nan)
        mask = np.isfinite(p_curve) & (p_curve > 0) & (p_curve <= 1)
        ax.plot(r_range[mask], p_curve[mask],
                color="#BDBDBD", linestyle="--", linewidth=0.8, zorder=0)
        # Label at right edge x=1.03, y = value of contour at that recall
        denom_edge = 2 * 1.03 - f1_val
        if denom_edge > 0:
            p_edge = f1_val * 1.03 / denom_edge
            if 0.65 <= p_edge <= 0.85:
                ax.text(1.03, p_edge, f1_label, fontsize=7.5, color="#9E9E9E",
                        va="center", clip_on=False)

    # Per-point offset points: (dx_pts, dy_pts), order: Zero-shot, 3-shot, SFT, DPO
    qwen_offsets = [(-45, +12), (-45, +12), (+8, -18), (+8, +8)]
    gem_offsets  = [(+8, -18),  (-55, +12), (-55, -18), (-55, +12)]

    for (prec, rec, color, label_prefix, pt_offsets) in [
        (qwen_p, qwen_r, C_BLUE,   "Qwen",  qwen_offsets),
        (gem_p,  gem_r,  C_ORANGE, "Gemma", gem_offsets),
    ]:
        for i in range(len(stages) - 1):
            ax.annotate(
                "",
                xy=(rec[i+1], prec[i+1]),
                xytext=(rec[i], prec[i]),
                arrowprops=dict(
                    arrowstyle="->",
                    color=color,
                    lw=1,
                    alpha=0.6,
                    mutation_scale=12,
                ),
                zorder=2,
            )
        ax.scatter(rec, prec, color=color, s=65, zorder=4, label=label_prefix)
        f1_vals = [2*p*r/(p+r) for p, r in zip(prec, rec)]
        for r, p, stage, f1, (opx, opy) in zip(rec, prec, stages, f1_vals, pt_offsets):
            ax.annotate(f"{stage}\n(F1={f1:.3f})",
                        xy=(r, p), xycoords="data",
                        xytext=(opx, opy), textcoords="offset points",
                        fontsize=8, color=color)

    ax.set_xlim(0.50, 1.05)
    ax.set_ylim(0.65, 0.85)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Tradeoff Across Training Stages")
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout()
    path = os.path.join(FIGURES_DIR, "fig4_precision_recall_tradeoff.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ---------------------------------------------------------------------------
# Figure 5 — Hyperparameter Table (12x5)
# ---------------------------------------------------------------------------
def fig5_hyperparameter_table():
    col_labels = ["Parameter", "Qwen SFT", "Gemma SFT", "Qwen DPO", "Gemma DPO"]
    rows = [
        ["Base Model",        "Qwen2.5-7B",     "Gemma-2-9B",     "Qwen2.5-7B+SFT", "Gemma-2-9B+SFT"],
        ["Quantization",      "4-bit NF4",      "4-bit NF4",      "4-bit NF4",      "4-bit NF4"     ],
        ["LoRA rank (r)",     "16",             "16",             "—",         "—"        ],
        ["LoRA alpha",        "32",             "32",             "—",         "—"        ],
        ["Learning rate",     "2e-4",           "2e-4",           "1e-5",           "1e-5"          ],
        ["Epochs",            "3",              "3",              "1",              "1"             ],
        ["Batch size (eff.)", "8",              "8",              "8",              "8"             ],
        ["Max length",        "512",            "512",            "256",            "256"           ],
        ["Beta (β)",     "—",         "—",         "0.1",            "0.1"           ],
        ["Scheduler",         "Cosine",         "Cosine",         "Cosine",         "Cosine"        ],
    ]

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.axis("off")

    table = ax.table(
        cellText=rows,
        colLabels=col_labels,
        cellLoc="center",
        loc="center",
        bbox=[0, 0, 1, 1],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)

    n_cols = len(col_labels)
    n_rows = len(rows)

    # Header
    for col in range(n_cols):
        cell = table[0, col]
        cell.set_facecolor("#1565C0")
        cell.set_text_props(color="white", fontweight="bold")
        cell.set_edgecolor("white")

    # Alternating rows
    for row in range(1, n_rows + 1):
        bg = "white" if row % 2 == 1 else "#F5F5F5"
        for col in range(n_cols):
            cell = table[row, col]
            cell.set_facecolor(bg)
            cell.set_edgecolor("#E0E0E0")
            if col == 0:
                cell.set_text_props(fontweight="bold")

    ax.set_title("Experimental Configuration", fontsize=14, fontweight="bold", pad=12)
    fig.tight_layout()
    path = os.path.join(FIGURES_DIR, "fig1_hyperparameter_table.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print(f"Output directory: {FIGURES_DIR}\n")
    fig1_baseline_tournament()
    fig2_training_progression()
    fig3_final_comparison()
    fig4_precision_recall_tradeoff()
    fig5_hyperparameter_table()
    print("\nAll 5 figures generated successfully.")
