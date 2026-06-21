"""aggregate_active_learning.py - Aggregate per-acquisition AL learning
curves into a CSV + line plot for the  appendix.

Released alongside the paper "Uncertainty Decomposition via Cyclical SG-MCMC and Soft-label Learning for Subjective NLP" (arXiv:2605.24773).

Reads outputs/c4_<acq>_seed42_real/al_history.json for acq in
  {bald, entropy, random}
and emits:
  outputs/analysis_20260426/al_curves_seed42.csv
  outputs/analysis_20260426/al_curves_seed42.md
  outputs/analysis_20260426/al_curves_seed42.png  (matplotlib)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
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


ACQS = ["bald", "entropy", "random"]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Aggregate AL curves across acquisitions."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed of the AL run set to aggregate (default 42).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_PROJECT_ROOT / "outputs" / "analysis_20260426",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for acq in ACQS:
        hist_path = (
            _PROJECT_ROOT / "outputs" / f"c4_{acq}_seed{args.seed}_real"
            / "al_history.json"
        )
        if not hist_path.exists():
            print(f"[warn] missing {hist_path}; skip")
            continue
        payload = json.loads(hist_path.read_text(encoding="utf-8"))
        for entry in payload.get("history", []):
            rows.append({
                "acquisition": acq,
                "seed": args.seed,
                "iteration": int(entry.get("iteration", -1)),
                "labelled_size": int(entry.get("labelled_size", -1)),
                "val_accuracy": float(entry.get("val_accuracy", float("nan"))),
                "val_macro_f1": float(entry.get("val_macro_f1", float("nan"))),
            })

    if not rows:
        print("No AL history found; aborting aggregation")
        return 1

    df = pd.DataFrame(rows)
    csv_path = args.output_dir / f"al_curves_seed{args.seed}.csv"
    df.to_csv(csv_path, index=False)

    # Plot. v4.5.1: figsize 10x4 -> 12x5 to accommodate enlarged fonts;
    # marker size + linewidth bumped for legibility at paper print size.
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for acq in ACQS:
        sub = df[df["acquisition"] == acq].sort_values("iteration")
        if sub.empty:
            continue
        axes[0].plot(sub["labelled_size"], sub["val_accuracy"],
                     marker="o", markersize=8, linewidth=2.0, label=acq)
        axes[1].plot(sub["labelled_size"], sub["val_macro_f1"],
                     marker="o", markersize=8, linewidth=2.0, label=acq)
    axes[0].set_xlabel("Labelled set size")
    axes[0].set_ylabel("Validation accuracy")
    # In-image subplot title intentionally omitted
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[1].set_xlabel("Labelled set size")
    axes[1].set_ylabel("Validation macro-F1")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    fig.tight_layout()
    png_path = args.output_dir / f"al_curves_seed{args.seed}.png"
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    md_lines = [f"# Active Learning curves, seed {args.seed}",
                "",
                f"Source: `{csv_path.relative_to(_PROJECT_ROOT)}`  (figure: `{png_path.relative_to(_PROJECT_ROOT)}`)",
                "",
                "Final-iteration metrics per acquisition:",
                ""]
    final = (df.sort_values("iteration").groupby("acquisition").tail(1)
               [["acquisition", "iteration", "labelled_size",
                 "val_accuracy", "val_macro_f1"]])
    md_lines.append(final.to_markdown(index=False, floatfmt=".4f"))
    md_lines.append("")
    md_path = args.output_dir / f"al_curves_seed{args.seed}.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"Wrote {csv_path}")
    print(f"Wrote {md_path}")
    print(f"Wrote {png_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
