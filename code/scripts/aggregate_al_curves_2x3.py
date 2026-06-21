"""aggregate_al_curves_2x3.py - Combine AL curves for 3 seeds into a
single 2x3 panel figure (row1=val_accuracy, row2=val_macro_f1).

Released alongside the paper "Uncertainty Decomposition via Cyclical SG-MCMC and Soft-label Learning for Subjective NLP" (arXiv:2605.24773).

This 2x3 panel replaces three separate ``al_curves_seed{42,43,44}.png``
files (each 1x2) that were previously tiled horizontally in main.tex,
producing a larger and more legible figure.

Reads existing CSV files:
  outputs/analysis_20260426/al_curves_seed{42,43,44}.csv

Emits:
  paper/MCMC_based_*/figures/al_curves_2x3.png

Each PNG is intentionally large (figsize tuned for paper width) so
panel content is legible at the printed scale.
"""
from __future__ import annotations

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams.update({
    "font.size": 14,
    "axes.titlesize": 16,
    "axes.labelsize": 14,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 12,
    "figure.titlesize": 16,
})

_THIS_FILE = Path(__file__).resolve()
_PROJECT_ROOT = _THIS_FILE.parents[2]
_ANALYSIS_DIR = _PROJECT_ROOT / "outputs" / "analysis_20260426"
_FIG_DIR = (
    _PROJECT_ROOT
    / "paper"
    / "MCMC_based_Uncertainty_Decomposition_for_Soft_label_Emotion_Classification (1)"
    / "figures"
)

SEEDS = (42, 43, 44)
# while the CSV column ``acquisition`` keeps lowercase identifiers for
# row matching. ACQ_LABEL provides the display string per identifier.
ACQS = ("bald", "entropy", "random")
ACQ_LABEL = {
    "bald": "BALD",
    "entropy": "entropy",
    "random": "random",
}
# Colorblind-safe palette aligned with other figures.
COLOR = {
    "bald": "#0072B2",     # blue
    "entropy": "#D55E00",  # vermillion
    "random": "#009E73",   # bluish green
}


def _load_seed(seed: int) -> pd.DataFrame:
    csv = _ANALYSIS_DIR / f"al_curves_seed{seed}.csv"
    if not csv.exists():
        print(f"[error] missing {csv}", file=sys.stderr)
        sys.exit(1)
    return pd.read_csv(csv)


def main() -> int:
    _FIG_DIR.mkdir(parents=True, exist_ok=True)

    # 2 rows (accuracy / macro-F1) x 3 cols (seeds 42/43/44).
    # figsize wide enough that each panel is visibly larger than the
    # previous 1x2-per-seed layout at column width.
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True)

    for col, seed in enumerate(SEEDS):
        df = _load_seed(seed)
        # Row 0: validation accuracy
        ax_acc = axes[0, col]
        # Row 1: validation macro-F1
        ax_f1 = axes[1, col]
        for acq in ACQS:
            sub = df[df["acquisition"] == acq].sort_values("iteration")
            if sub.empty:
                continue
            color = COLOR.get(acq, "grey")
            ax_acc.plot(
                sub["labelled_size"], sub["val_accuracy"],
                marker="o", markersize=7, linewidth=2.0,
                color=color, label=ACQ_LABEL.get(acq, acq),
            )
            ax_f1.plot(
                sub["labelled_size"], sub["val_macro_f1"],
                marker="o", markersize=7, linewidth=2.0,
                color=color, label=ACQ_LABEL.get(acq, acq),
            )
        # Column heading via top-row title (seed identifier).
        ax_acc.set_title(f"seed {seed}")
        ax_f1.set_xlabel("Labelled set size")
        ax_acc.grid(True, alpha=0.3)
        ax_f1.grid(True, alpha=0.3)
        # Only attach y-labels on the leftmost column to keep clean.
        if col == 0:
            ax_acc.set_ylabel("Validation accuracy")
            ax_f1.set_ylabel("Validation macro-F1")
        # Single legend on top-left panel only (avoid clutter).
        if col == 0:
            ax_acc.legend(loc="lower right")
            ax_f1.legend(loc="center right")

    fig.tight_layout()
    out = _FIG_DIR / "al_curves_2x3.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
