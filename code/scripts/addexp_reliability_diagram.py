"""addexp_reliability_diagram.py - Additional experiment (2)

Purpose
-------
Render reliability diagrams for proposed_tuned vs B0/B1/B2 baselines on
GoEmotions valid split, for both label modes (hard / soft) and the
canonical seed (42). The diagram visualises the calibration story behind
the §6.2 Brier/ECE numbers: proposed deliberately spreads probability
mass to capture uncertainty, so its reliability curve sits *above* the
identity line at low-confidence bins (under-confident, well-calibrated
relative to true accuracy) compared to baselines.

Inputs (file system one-source-of-truth)
----------------------------------------
- ``server_backup_20260426/data_outputs/<run>/predictions_valid/predictions.npz``
  with keys ``mean_p`` (N, 28), ``hard`` (N,).

Outputs
-------
- ``outputs/addexp_20260426/reliability/<run>_reliability.pdf``
  one figure per run (proposed and three baselines x two label modes).
- ``outputs/addexp_20260426/reliability/reliability_summary.json``
  per-run ECE/MCE/Brier summary computed in this script (re-derived from
  the same predictions for cross-check).

Design notes
------------
- No GPU required. All numpy + matplotlib.
- 15 uniform-width confidence bins in [0, 1].
- Per-bin accuracy is plotted as a bar; expected-confidence is the bin
  midpoint (or the bin's mean predicted prob when ``use_bin_mean=True``).
- ECE is the sample-size-weighted mean absolute deviation between
  per-bin accuracy and per-bin mean predicted confidence.
- Brier uses the multi-class definition consistent with
  ``python.eval.metrics.brier_multiclass`` (mean over samples of the
  squared L2 distance between the probability vector and the one-hot
  target).

CLI
---
    python -m python.scripts.addexp_reliability_diagram

Released alongside the paper "Uncertainty Decomposition via Cyclical SG-MCMC and Soft-label Learning for Subjective NLP" (arXiv:2605.24773).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import numpy as np

# Headless matplotlib (CI / server-friendly).
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (after backend choice)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SERVER_BACKUP = PROJECT_ROOT / "server_backup_20260426" / "data_outputs"
OUT_DIR = PROJECT_ROOT / "outputs" / "addexp_20260426" / "reliability"

NUM_BINS_DEFAULT = 15
NUM_CLASSES = 28
SEED_CANONICAL = 42

# Run identifiers in server_backup. We focus on seed42 for the diagram
# itself (one-figure-per-method); ECE/Brier numbers use 3-seed mean in
# §6.2 and are computed by aggregate scripts elsewhere.
RUNS_HARD = {
    "B0":               "B0_hard_seed42",
    "B1":               "B1_hard_seed42",
    "B2":               "B2_hard_seed42",
    "proposed_tuned":   "proposed_tuned_hard_seed42",
}
RUNS_SOFT = {
    "B0":               "B0_soft_seed42",
    "B1":               "B1_soft_seed42",
    "B2":               "B2_soft_seed42",
    "proposed_tuned":   "proposed_tuned_soft_seed42",
}


def _load_predictions(run_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load mean_p (N, 28) and hard (N,) from a run directory."""
    path = run_dir / "predictions_valid" / "predictions.npz"
    if not path.is_file():
        raise FileNotFoundError(path)
    data = np.load(path)
    mean_p = np.asarray(data["mean_p"], dtype=np.float64)
    hard = np.asarray(data["hard"], dtype=np.int64)
    if mean_p.ndim != 2 or mean_p.shape[1] != NUM_CLASSES:
        raise ValueError(
            f"mean_p shape {mean_p.shape} != (N, {NUM_CLASSES}) at {path}"
        )
    if hard.shape != (mean_p.shape[0],):
        raise ValueError(
            f"hard shape {hard.shape} != ({mean_p.shape[0]},) at {path}"
        )
    return mean_p, hard


def _bin_assignments(confidences: np.ndarray, num_bins: int) -> np.ndarray:
    """Return per-sample bin index (0..num_bins-1) for confidence in [0, 1]."""
    edges = np.linspace(0.0, 1.0, num_bins + 1)
    # ``np.digitize`` returns 1..num_bins for in-range, num_bins+1 for >=1.0.
    idx = np.digitize(confidences, edges[1:-1], right=False)
    return np.clip(idx, 0, num_bins - 1)


def _ece_and_curve(
    mean_p: np.ndarray,
    hard: np.ndarray,
    num_bins: int = NUM_BINS_DEFAULT,
) -> dict:
    """Compute ECE/MCE/Brier and per-bin reliability curve for one run.

    Brier is the multi-class definition: mean over samples of
    ``sum_c (p_c - y_c)^2`` where y is one-hot from ``hard``.
    """
    confidences = mean_p.max(axis=1)
    predictions = mean_p.argmax(axis=1)
    correct = (predictions == hard).astype(np.float64)

    bins = _bin_assignments(confidences, num_bins)
    bin_acc = np.zeros(num_bins, dtype=np.float64)
    bin_conf = np.zeros(num_bins, dtype=np.float64)
    bin_count = np.zeros(num_bins, dtype=np.int64)
    for b in range(num_bins):
        mask = bins == b
        bin_count[b] = int(mask.sum())
        if bin_count[b] > 0:
            bin_acc[b] = float(correct[mask].mean())
            bin_conf[b] = float(confidences[mask].mean())

    n = float(hard.shape[0])
    weights = bin_count.astype(np.float64) / max(n, 1.0)
    gaps = np.abs(bin_acc - bin_conf)
    ece = float((weights * gaps).sum())
    mce = float(gaps.max() if (bin_count > 0).any() else 0.0)

    one_hot = np.zeros_like(mean_p)
    one_hot[np.arange(hard.shape[0]), hard] = 1.0
    brier = float(((mean_p - one_hot) ** 2).sum(axis=1).mean())

    edges = np.linspace(0.0, 1.0, num_bins + 1)
    midpoints = 0.5 * (edges[:-1] + edges[1:])

    return {
        "num_bins": num_bins,
        "n_samples": int(n),
        "ece": ece,
        "mce": mce,
        "brier": brier,
        "bin_midpoints": midpoints.tolist(),
        "bin_acc": bin_acc.tolist(),
        "bin_conf": bin_conf.tolist(),
        "bin_count": bin_count.tolist(),
    }


def _plot_reliability(curve: dict, title: str, out_path: Path) -> None:
    """Render one reliability diagram and write it to ``out_path``."""
    midpoints = np.asarray(curve["bin_midpoints"])
    bin_acc = np.asarray(curve["bin_acc"])
    bin_count = np.asarray(curve["bin_count"], dtype=np.float64)
    width = 1.0 / curve["num_bins"]

    # Opacity scales with population (capped at 1.0).
    if bin_count.sum() > 0:
        weights = bin_count / bin_count.sum()
        alphas = np.clip(0.20 + 4.0 * weights, 0.20, 1.0)
    else:
        alphas = np.full_like(bin_count, 0.5)

    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    for x, h, a in zip(midpoints, bin_acc, alphas):
        ax.bar(
            x - width / 2,
            h,
            width=width,
            align="edge",
            color="#3a78c1",
            edgecolor="black",
            linewidth=0.5,
            alpha=float(a),
        )
    ax.plot([0, 1], [0, 1], color="#444444", linestyle="--", linewidth=1.0,
            label="perfect calibration")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("predicted confidence")
    ax.set_ylabel("empirical accuracy")
    ax.set_title(title)
    ax.legend(
        title=(
            f"ECE={curve['ece']:.3f}  MCE={curve['mce']:.3f}\n"
            f"Brier={curve['brier']:.3f}  N={curve['n_samples']}"
        ),
        loc="upper left",
    )
    ax.grid(alpha=0.2)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def _process_set(
    runs: dict[str, str],
    label_mode: str,
    num_bins: int,
) -> dict[str, dict]:
    """Process all runs for one label mode; return summary dict."""
    summary: dict[str, dict] = {}
    for method, run_id in runs.items():
        run_dir = SERVER_BACKUP / run_id
        try:
            mean_p, hard = _load_predictions(run_dir)
        except FileNotFoundError:
            print(f"[skip] missing predictions for {run_id}")
            continue
        curve = _ece_and_curve(mean_p, hard, num_bins=num_bins)
        title = f"{method} ({label_mode}, seed={SEED_CANONICAL})"
        out_pdf = OUT_DIR / f"{run_id}_reliability.pdf"
        _plot_reliability(curve, title, out_pdf)
        summary[run_id] = {
            "method": method,
            "label_mode": label_mode,
            "seed": SEED_CANONICAL,
            "ece": curve["ece"],
            "mce": curve["mce"],
            "brier": curve["brier"],
            "n_samples": curve["n_samples"],
            "figure": str(out_pdf.relative_to(PROJECT_ROOT)),
        }
        print(
            f"[ok] {run_id}: ECE={curve['ece']:.4f} "
            f"MCE={curve['mce']:.4f} Brier={curve['brier']:.4f}"
        )
    return summary


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-bins", type=int, default=NUM_BINS_DEFAULT)
    args = parser.parse_args(list(argv) if argv is not None else None)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary: dict[str, dict] = {}
    summary.update(_process_set(RUNS_HARD, "hard", args.num_bins))
    summary.update(_process_set(RUNS_SOFT, "soft", args.num_bins))

    out_json = OUT_DIR / "reliability_summary.json"
    with out_json.open("w") as fp:
        json.dump(summary, fp, indent=2, sort_keys=True)
    print(f"[done] wrote {out_json} ({len(summary)} runs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
