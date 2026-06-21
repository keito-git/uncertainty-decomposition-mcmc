"""addexp_per_emotion_uncertainty.py - Additional experiment (3)

Purpose
-------
For each of GoEmotions 28 emotion labels, compute the mean total /
aleatoric / epistemic entropy of the proposed_tuned model on samples
whose hard label equals that emotion. Output:

- A 28 x 4 CSV / JSON with (count, total, aleatoric, epistemic).
- A heatmap PDF showing per-emotion uncertainty profile.

This isolates which emotion categories drive the high-entropy story
(e.g. "neutral" / "approval" / "realization" - boundary categories).

Inputs
------
- ``server_backup_20260426/data_outputs/proposed_tuned_<label>_seed<seed>/predictions_valid/predictions.npz``
  with keys ``mean_p`` (N, 28), ``total_entropy`` (N,), ``aleatoric``
  (N,), ``epistemic`` (N,), ``hard`` (N,).

Aggregation
-----------
- 3 seeds (42/43/44) per label mode are averaged at the per-emotion
  bucket level (i.e. seed-mean of bucket-mean).
- Hard label and soft label are reported separately.

Outputs
-------
- ``outputs/addexp_20260426/per_emotion_uncertainty/per_emotion_<label>.csv``
- ``outputs/addexp_20260426/per_emotion_uncertainty/per_emotion_summary.json``
- ``outputs/addexp_20260426/per_emotion_uncertainty/per_emotion_<label>.pdf``
  heatmap (rows = emotion, columns = total/ale/epi).

Released alongside the paper "Uncertainty Decomposition via Cyclical SG-MCMC and Soft-label Learning for Subjective NLP" (arXiv:2605.24773).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Iterable

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({
    "font.size": 14,
    "axes.titlesize": 16,
    "axes.labelsize": 14,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 12,
    "figure.titlesize": 16,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

from python.data.build_goemotions import GOEMOTIONS_LABELS_28

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SERVER_BACKUP = PROJECT_ROOT / "server_backup_20260426" / "data_outputs"
OUT_DIR = PROJECT_ROOT / "outputs" / "addexp_20260426" / "per_emotion_uncertainty"

SEEDS = (42, 43, 44)
NUM_CLASSES = 28


def _run_dir(label_mode: str, seed: int) -> Path:
    return SERVER_BACKUP / f"proposed_tuned_{label_mode}_seed{seed}"


def _load_run(label_mode: str, seed: int) -> dict[str, np.ndarray]:
    pred = _run_dir(label_mode, seed) / "predictions_valid" / "predictions.npz"
    if not pred.is_file():
        raise FileNotFoundError(pred)
    data = np.load(pred)
    return {
        "mean_p":        np.asarray(data["mean_p"], dtype=np.float64),
        "total_entropy": np.asarray(data["total_entropy"], dtype=np.float64),
        "aleatoric":     np.asarray(data["aleatoric"], dtype=np.float64),
        "epistemic":     np.asarray(data["epistemic"], dtype=np.float64),
        "hard":          np.asarray(data["hard"], dtype=np.int64),
    }


def _per_emotion_stats(run: dict[str, np.ndarray]) -> np.ndarray:
    """Return shape (28, 4): count, total, aleatoric, epistemic per class."""
    out = np.zeros((NUM_CLASSES, 4), dtype=np.float64)
    hard = run["hard"]
    for c in range(NUM_CLASSES):
        mask = hard == c
        n = int(mask.sum())
        out[c, 0] = n
        if n > 0:
            out[c, 1] = float(run["total_entropy"][mask].mean())
            out[c, 2] = float(run["aleatoric"][mask].mean())
            out[c, 3] = float(run["epistemic"][mask].mean())
    return out


def _aggregate_seeds(label_mode: str) -> tuple[np.ndarray, list[int]]:
    """Return (mean_stats (28, 4), seeds_used)."""
    stats = []
    seeds_used = []
    for seed in SEEDS:
        try:
            run = _load_run(label_mode, seed)
        except FileNotFoundError:
            print(f"[skip] no run for {label_mode} seed{seed}")
            continue
        stats.append(_per_emotion_stats(run))
        seeds_used.append(seed)
    if not stats:
        raise RuntimeError(f"no runs found for label_mode={label_mode}")
    stacked = np.stack(stats, axis=0)
    # count: take seed-mean (rounded for reporting). entropy components:
    # take per-emotion seed-mean of mean entropy.
    return stacked.mean(axis=0), seeds_used


def _write_csv(stats: np.ndarray, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(
            [
                "emotion",
                "n_samples_mean",
                "total_entropy_mean",
                "aleatoric_mean",
                "epistemic_mean",
                "epistemic_share",
            ]
        )
        for idx, label in enumerate(GOEMOTIONS_LABELS_28):
            n = stats[idx, 0]
            tot = stats[idx, 1]
            ale = stats[idx, 2]
            epi = stats[idx, 3]
            share = epi / tot if tot > 1e-12 else 0.0
            writer.writerow(
                [
                    label,
                    f"{n:.1f}",
                    f"{tot:.6f}",
                    f"{ale:.6f}",
                    f"{epi:.6f}",
                    f"{share:.6f}",
                ]
            )


def _plot_heatmap(stats: np.ndarray, label_mode: str, out_path: Path) -> None:
    cols = ["total", "aleatoric", "epistemic"]
    matrix = stats[:, 1:4]
    # Rank emotions by total entropy descending so the figure tells the
    # story without needing the reader to scan.
    order = np.argsort(-matrix[:, 0])
    ordered = matrix[order]
    labels_ordered = [GOEMOTIONS_LABELS_28[i] for i in order]

    # v4.5.1: figsize and font sizes enlarged. y-tick fontsize 8 -> 12.
    # Height bumped from (4.4, max(6.0, 0.22*N)) to (5.6, max(8.0, 0.32*N))
    # so that 28 emotion rows + larger fonts remain readable.
    fig_h = max(8.0, NUM_CLASSES * 0.32)
    fig, ax = plt.subplots(figsize=(5.6, fig_h))
    im = ax.imshow(
        ordered,
        aspect="auto",
        cmap="viridis",
    )
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, fontsize=13)
    ax.set_yticks(range(NUM_CLASSES))
    ax.set_yticklabels(labels_ordered, fontsize=12)
    # In-image title intentionally omitted
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("mean entropy (nats)", fontsize=13)
    cbar.ax.tick_params(labelsize=11)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(list(argv) if argv is not None else None)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary: dict[str, dict] = {}
    for label_mode in ("hard", "soft"):
        stats, seeds = _aggregate_seeds(label_mode)
        csv_out = OUT_DIR / f"per_emotion_{label_mode}.csv"
        pdf_out = OUT_DIR / f"per_emotion_{label_mode}.pdf"
        _write_csv(stats, csv_out)
        _plot_heatmap(stats, label_mode, pdf_out)

        # Build top-3 / bottom-3 summary for the §6 narrative.
        order = np.argsort(-stats[:, 1])
        top3 = [
            {
                "emotion": GOEMOTIONS_LABELS_28[i],
                "total": float(stats[i, 1]),
                "epistemic_share": float(
                    stats[i, 3] / stats[i, 1] if stats[i, 1] > 1e-12 else 0.0
                ),
            }
            for i in order[:3]
        ]
        bottom3 = [
            {
                "emotion": GOEMOTIONS_LABELS_28[i],
                "total": float(stats[i, 1]),
                "epistemic_share": float(
                    stats[i, 3] / stats[i, 1] if stats[i, 1] > 1e-12 else 0.0
                ),
            }
            for i in order[-3:][::-1]
        ]
        summary[label_mode] = {
            "seeds_used": seeds,
            "top3_high_entropy": top3,
            "bottom3_low_entropy": bottom3,
            "csv": str(csv_out.relative_to(PROJECT_ROOT)),
            "figure": str(pdf_out.relative_to(PROJECT_ROOT)),
        }
        print(f"[ok] {label_mode}: top3 high-entropy = "
              f"{[t['emotion'] for t in top3]}; bottom3 low-entropy = "
              f"{[b['emotion'] for b in bottom3]}")

    out_json = OUT_DIR / "per_emotion_summary.json"
    with out_json.open("w") as fp:
        json.dump(summary, fp, indent=2, sort_keys=True)
    print(f"[done] wrote {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
