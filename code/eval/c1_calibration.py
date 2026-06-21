"""
c1_calibration.py - C1 calibration analysis (ECE / MCE / Brier / reliability).

Released alongside the paper "Uncertainty Decomposition via Cyclical SG-MCMC and Soft-label Learning for Subjective NLP" (arXiv:2605.24773).

Purpose
-------
Evaluation module C1 covers the calibration axis of the uncertainty
study. It goes beyond the scalar ECE already reported by
``python.eval.metrics`` by adding:
- ``maximum_calibration_error`` (MCE) -- the worst per-bin gap between
  empirical accuracy and mean confidence.
- ``brier_score`` shortcut delegating to ``metrics.brier_multiclass``
  for a single import surface in downstream analysis notebooks.
- ``reliability_diagram`` -- per-bin empirical accuracy & confidence
  arrays that a plotting helper can turn into a calibration plot.
- ``calibration_report`` -- single-call wrapper emitting all metrics
  plus the per-bin bundle, ready to dump to JSON.

Inputs
------
``probs`` and ``targets_hard`` use the conventions from
``python.eval.metrics``: 2D simplex array + 1D int class indices.
All functions are numpy-first and side-effect-free; they never touch
the filesystem. A CLI wrapper below reads one ``predictions.npz``
(fields ``probs``, ``labels``) and writes
``<output>/c1_calibration.json``.

CLI
---
    python -m python.eval.c1_calibration \
        --predictions outputs/B0_hard_v0/predictions.npz \
        --output outputs/B0_hard_v0/c1_calibration.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np

# ---------------------------------------------------------------------------
# Project root resolution so we can reuse metrics helpers.
# ---------------------------------------------------------------------------

_THIS_FILE = Path(__file__).resolve()
_PROJECT_ROOT = _THIS_FILE.parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# pylint: disable=wrong-import-position
from python.eval.metrics import (  # noqa: E402
    _as_2d_probs,
    _as_hard_targets,
    brier_multiclass,
    expected_calibration_error,
)


# ---------------------------------------------------------------------------
# Core metrics
# ---------------------------------------------------------------------------


def maximum_calibration_error(
    probs: np.ndarray,
    targets_hard: np.ndarray,
    *,
    num_bins: int = 15,
    min_bin_count: int = 1,
) -> float:
    """Maximum Calibration Error (MCE).

    Definition (Naeini et al. 2015): the maximum over bins of the
    absolute gap between empirical accuracy and mean confidence.

    Bins are uniform in confidence space, matching ``expected_calibration_error``
    above. Bins with fewer than ``min_bin_count`` samples are skipped so
    that single-sample outliers cannot spuriously dominate MCE.
    """
    if num_bins < 2:
        raise ValueError(f"num_bins must be >=2, got {num_bins}")
    if min_bin_count < 1:
        raise ValueError(f"min_bin_count must be >=1, got {min_bin_count}")
    probs = _as_2d_probs(probs, "probs")
    y = _as_hard_targets(targets_hard, num_classes=probs.shape[1])
    if probs.shape[0] != y.shape[0]:
        raise ValueError(
            f"MCE: batch mismatch probs {probs.shape[0]} vs targets {y.shape[0]}"
        )
    confidences = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    correct = (preds == y).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, num_bins + 1)
    worst_gap = 0.0
    for i in range(num_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == num_bins - 1:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences >= lo) & (confidences < hi)
        count = int(mask.sum())
        if count < min_bin_count:
            continue
        acc_bin = float(correct[mask].mean())
        conf_bin = float(confidences[mask].mean())
        gap = abs(acc_bin - conf_bin)
        if gap > worst_gap:
            worst_gap = gap
    return float(worst_gap)


def reliability_diagram(
    probs: np.ndarray,
    targets_hard: np.ndarray,
    *,
    num_bins: int = 15,
) -> dict[str, np.ndarray]:
    """Per-bin arrays for plotting a reliability diagram.

    Returns a dict with (num_bins,) arrays:
    - ``bin_lower``, ``bin_upper``: confidence bin edges.
    - ``bin_count``:                integer count per bin.
    - ``bin_confidence``:           mean confidence per bin (NaN if empty).
    - ``bin_accuracy``:             empirical accuracy per bin (NaN if empty).
    """
    if num_bins < 2:
        raise ValueError(f"num_bins must be >=2, got {num_bins}")
    p = _as_2d_probs(probs, "probs")
    y = _as_hard_targets(targets_hard, num_classes=p.shape[1])
    confidences = p.max(axis=1)
    preds = p.argmax(axis=1)
    correct = (preds == y).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, num_bins + 1)
    bin_count = np.zeros(num_bins, dtype=np.int64)
    bin_conf = np.full(num_bins, np.nan, dtype=np.float64)
    bin_acc = np.full(num_bins, np.nan, dtype=np.float64)
    for i in range(num_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == num_bins - 1:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences >= lo) & (confidences < hi)
        c = int(mask.sum())
        bin_count[i] = c
        if c > 0:
            bin_conf[i] = float(confidences[mask].mean())
            bin_acc[i] = float(correct[mask].mean())
    return {
        "bin_lower": bin_edges[:-1],
        "bin_upper": bin_edges[1:],
        "bin_count": bin_count,
        "bin_confidence": bin_conf,
        "bin_accuracy": bin_acc,
    }


def calibration_report(
    probs: np.ndarray,
    targets_hard: np.ndarray,
    *,
    num_bins: int = 15,
    min_bin_count: int = 1,
) -> dict[str, object]:
    """One-shot bundle of C1 metrics.

    JSON-serialisable: numpy arrays inside ``reliability`` are converted
    to plain lists before returning.
    """
    ece = expected_calibration_error(probs, targets_hard, num_bins=num_bins)
    mce = maximum_calibration_error(
        probs, targets_hard, num_bins=num_bins, min_bin_count=min_bin_count
    )
    brier = brier_multiclass(probs, targets_hard)
    rel = reliability_diagram(probs, targets_hard, num_bins=num_bins)
    return {
        "ece": float(ece),
        "mce": float(mce),
        "brier": float(brier),
        "num_bins": int(num_bins),
        "reliability": {
            "bin_lower": rel["bin_lower"].tolist(),
            "bin_upper": rel["bin_upper"].tolist(),
            "bin_count": rel["bin_count"].tolist(),
            "bin_confidence": [
                None if np.isnan(v) else float(v) for v in rel["bin_confidence"]
            ],
            "bin_accuracy": [
                None if np.isnan(v) else float(v) for v in rel["bin_accuracy"]
            ],
        },
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _cli(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="C1 calibration report.")
    parser.add_argument(
        "--predictions",
        type=Path,
        required=True,
        help="Path to an .npz file with 'probs' (N,C float) and 'labels' (N int).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Path to write the JSON report.",
    )
    parser.add_argument("--num-bins", type=int, default=15)
    args = parser.parse_args(argv)

    payload = np.load(args.predictions)
    if "probs" not in payload.files or "labels" not in payload.files:
        raise ValueError(
            f"predictions npz must contain fields 'probs' and 'labels', "
            f"got {payload.files!r}"
        )
    probs = payload["probs"].astype(np.float64)
    labels = payload["labels"].astype(np.int64)
    report = calibration_report(probs, labels, num_bins=args.num_bins)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
