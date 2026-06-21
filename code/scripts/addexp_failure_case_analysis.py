"""addexp_failure_case_analysis.py - Additional experiment (4)

Purpose
-------
Per-sample failure case analysis: identify the GoEmotions valid samples
where ``proposed_tuned`` (hard, seed42) is **wrong** while a strong
baseline (B2, hard, seed42) is **right**, and vice versa. Report:

- Sample-level CSV with text id / hard label / proposed pred /
  baseline pred / proposed total entropy / baseline confidence.
- Aggregate stats: how many ``proposed-wrong, baseline-right`` vs
  ``proposed-right, baseline-wrong`` pairs.
- Top-K examples on each side, sorted by proposed total entropy
  (intuition: high-entropy errors are the ones the proposed method
  flagged as uncertain - those are the "good failures").

Inputs
------
- ``server_backup_20260426/data_outputs/proposed_tuned_hard_seed42/predictions_valid/predictions.npz``
- ``server_backup_20260426/data_outputs/B2_hard_seed42/predictions_valid/predictions.npz``
- ``data/processed/P1-1/goemotions_validation_hard.parquet`` (text + id).

Outputs
-------
- ``outputs/addexp_20260426/failure_cases/failure_pairs.csv``
- ``outputs/addexp_20260426/failure_cases/failure_summary.json``
- ``outputs/addexp_20260426/failure_cases/topk_proposed_wrong_high_entropy.csv``
  (the most useful examples for §6 honest-failure narrative).

Released alongside the paper "Uncertainty Decomposition via Cyclical SG-MCMC and Soft-label Learning for Subjective NLP" (arXiv:2605.24773).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Iterable

import numpy as np

from python.data.build_goemotions import GOEMOTIONS_LABELS_28

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SERVER_BACKUP = PROJECT_ROOT / "server_backup_20260426" / "data_outputs"
OUT_DIR = PROJECT_ROOT / "outputs" / "addexp_20260426" / "failure_cases"

SEED = 42
TOPK = 30


def _load(method_run: str) -> dict[str, np.ndarray]:
    pred = SERVER_BACKUP / method_run / "predictions_valid" / "predictions.npz"
    if not pred.is_file():
        raise FileNotFoundError(pred)
    data = np.load(pred)
    return {
        "mean_p":        np.asarray(data["mean_p"], dtype=np.float64),
        "total_entropy": np.asarray(data["total_entropy"], dtype=np.float64),
        "hard":          np.asarray(data["hard"], dtype=np.int64),
    }


def _load_text() -> tuple[np.ndarray, np.ndarray]:
    """Return (ids, texts) aligned to the valid split.

    We try parquet first, then fall back to None (the analysis still
    runs at index level if the text source is unavailable).
    """
    parquet = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / "P1-1"
        / "goemotions_validation_hard.parquet"
    )
    if not parquet.is_file():
        return np.array([]), np.array([])
    try:
        import pandas as pd  # type: ignore
    except Exception:
        return np.array([]), np.array([])
    df = pd.read_parquet(parquet)
    text_col = "text" if "text" in df.columns else None
    id_col = (
        "id" if "id" in df.columns
        else ("example_id" if "example_id" in df.columns else None)
    )
    texts = df[text_col].to_numpy() if text_col is not None else np.array([])
    ids = (
        df[id_col].to_numpy() if id_col is not None
        else np.arange(len(df))
    )
    return ids, texts


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topk", type=int, default=TOPK)
    args = parser.parse_args(list(argv) if argv is not None else None)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    proposed_run = f"proposed_tuned_hard_seed{SEED}"
    baseline_run = f"B2_hard_seed{SEED}"
    proposed = _load(proposed_run)
    baseline = _load(baseline_run)
    if proposed["hard"].shape != baseline["hard"].shape:
        raise RuntimeError(
            "proposed and baseline hard labels disagree in shape; "
            f"{proposed['hard'].shape} vs {baseline['hard'].shape}"
        )
    if not np.array_equal(proposed["hard"], baseline["hard"]):
        raise RuntimeError(
            "proposed and baseline hard labels disagree (split mismatch?)"
        )

    n = proposed["hard"].shape[0]
    proposed_pred = proposed["mean_p"].argmax(axis=1)
    baseline_pred = baseline["mean_p"].argmax(axis=1)
    truth = proposed["hard"]

    proposed_correct = proposed_pred == truth
    baseline_correct = baseline_pred == truth

    # Disagreement quadrants.
    p_wrong_b_right = (~proposed_correct) & baseline_correct
    p_right_b_wrong = proposed_correct & (~baseline_correct)
    both_correct = proposed_correct & baseline_correct
    both_wrong = (~proposed_correct) & (~baseline_correct)

    summary = {
        "n_samples": int(n),
        "both_correct": int(both_correct.sum()),
        "both_wrong": int(both_wrong.sum()),
        "proposed_wrong_baseline_right": int(p_wrong_b_right.sum()),
        "proposed_right_baseline_wrong": int(p_right_b_wrong.sum()),
        "proposed_accuracy": float(proposed_correct.mean()),
        "baseline_accuracy": float(baseline_correct.mean()),
        "agreement_rate": float((proposed_pred == baseline_pred).mean()),
    }

    # Per-quadrant mean total entropy for a calibration sanity check.
    summary["entropy_quadrant_means"] = {
        "both_correct":             float(proposed["total_entropy"][both_correct].mean())
                                    if both_correct.any() else 0.0,
        "both_wrong":               float(proposed["total_entropy"][both_wrong].mean())
                                    if both_wrong.any() else 0.0,
        "proposed_wrong_b_right":   float(proposed["total_entropy"][p_wrong_b_right].mean())
                                    if p_wrong_b_right.any() else 0.0,
        "proposed_right_b_wrong":   float(proposed["total_entropy"][p_right_b_wrong].mean())
                                    if p_right_b_wrong.any() else 0.0,
    }

    ids, texts = _load_text()
    has_text = len(texts) == n

    # Pair-level CSV (every disagreement, both directions).
    pairs_csv = OUT_DIR / "failure_pairs.csv"
    with pairs_csv.open("w", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(
            [
                "idx",
                "id",
                "true_label",
                "proposed_pred",
                "baseline_pred",
                "proposed_total_entropy",
                "proposed_max_p",
                "baseline_max_p",
                "quadrant",
                "text",
            ]
        )
        disagree = p_wrong_b_right | p_right_b_wrong
        # Stable order: by descending proposed entropy among disagreements.
        order = np.argsort(-proposed["total_entropy"][disagree])
        disagree_idx = np.where(disagree)[0][order]
        for idx in disagree_idx:
            quadrant = (
                "proposed_wrong_baseline_right" if p_wrong_b_right[idx]
                else "proposed_right_baseline_wrong"
            )
            writer.writerow(
                [
                    int(idx),
                    str(ids[idx]) if len(ids) == n else "",
                    GOEMOTIONS_LABELS_28[int(truth[idx])],
                    GOEMOTIONS_LABELS_28[int(proposed_pred[idx])],
                    GOEMOTIONS_LABELS_28[int(baseline_pred[idx])],
                    f"{float(proposed['total_entropy'][idx]):.6f}",
                    f"{float(proposed['mean_p'][idx].max()):.6f}",
                    f"{float(baseline['mean_p'][idx].max()):.6f}",
                    quadrant,
                    str(texts[idx]) if has_text else "",
                ]
            )

    # Top-K proposed_wrong_baseline_right with highest proposed entropy.
    topk_csv = OUT_DIR / "topk_proposed_wrong_high_entropy.csv"
    if p_wrong_b_right.any():
        idxs = np.where(p_wrong_b_right)[0]
        sub_entropy = proposed["total_entropy"][idxs]
        order_top = np.argsort(-sub_entropy)[: args.topk]
        topk_idx = idxs[order_top]
        with topk_csv.open("w", newline="") as fp:
            writer = csv.writer(fp)
            writer.writerow(
                [
                    "rank",
                    "idx",
                    "true_label",
                    "proposed_pred",
                    "baseline_pred",
                    "proposed_total_entropy",
                    "proposed_max_p",
                    "text",
                ]
            )
            for rank, idx in enumerate(topk_idx, 1):
                writer.writerow(
                    [
                        rank,
                        int(idx),
                        GOEMOTIONS_LABELS_28[int(truth[idx])],
                        GOEMOTIONS_LABELS_28[int(proposed_pred[idx])],
                        GOEMOTIONS_LABELS_28[int(baseline_pred[idx])],
                        f"{float(proposed['total_entropy'][idx]):.6f}",
                        f"{float(proposed['mean_p'][idx].max()):.6f}",
                        str(texts[idx]) if has_text else "",
                    ]
                )

    summary_path = OUT_DIR / "failure_summary.json"
    with summary_path.open("w") as fp:
        json.dump(summary, fp, indent=2, sort_keys=True)
    print(f"[ok] summary -> {summary_path}")
    print(f"[ok] pairs   -> {pairs_csv}")
    print(f"[ok] topk    -> {topk_csv}")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
