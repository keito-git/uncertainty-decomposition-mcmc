"""c5_selective_prediction.py - C5 selective prediction analysis.

Released alongside the paper "Uncertainty Decomposition via Cyclical SG-MCMC and Soft-label Learning for Subjective NLP" (arXiv:2605.24773).

Purpose
-------
Evaluation module C5 produces the selective-prediction side of the
extended study. Given per-sample uncertainty scores and hard targets,
it reports:

- Risk-Coverage curve (coverage vs. error rate on retained sample)
- AURC  (area under Risk-Coverage, lower is better)
- AUROC for misclassification detection (score=uncertainty, label=is_wrong)
- AUPR  for misclassification detection
- AUSE  (area under selective-error curve; integrand is difference
  between actual Risk-Coverage and oracle Risk-Coverage)
- Coverage@RiskTarget (e.g. coverage achievable at 10% error rate)

All functions are numpy-first and side-effect-free. No sklearn
dependency is required for the core arithmetic, but if sklearn is
installed we reuse it for AUROC/AUPR. A light-weight trapezoid
fallback is provided so the module is importable in CPU-only
environments without sklearn.

Inputs
------
``probs``          -- (N, C) mean predictive distribution.
``targets_hard``   -- (N,) int class indices.
``uncertainty``    -- (N,) nonnegative uncertainty score; higher
                      means *more uncertain* (reject first).
                      Typical choices: predictive entropy (total)
                      from C3, epistemic uncertainty from C3,
                      or 1 - max_prob.

CLI
---
    python -m python.eval.c5_selective_prediction \
        --predictions outputs/proposed_hard_v0/predictions.npz \
        --uncertainty outputs/proposed_hard_v0/c3_uncertainty.json \
        --uncertainty-key epistemic \
        --output       outputs/proposed_hard_v0/c5_selective.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np

_THIS_FILE = Path(__file__).resolve()
_PROJECT_ROOT = _THIS_FILE.parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# pylint: disable=wrong-import-position
from python.eval.metrics import _as_2d_probs  # noqa: E402


# ---------------------------------------------------------------------------
# Core computations
# ---------------------------------------------------------------------------


def _validate_inputs(
    probs: np.ndarray,
    targets_hard: np.ndarray,
    uncertainty: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    probs = _as_2d_probs(probs)
    targets_hard = np.asarray(targets_hard, dtype=np.int64).reshape(-1)
    uncertainty = np.asarray(uncertainty, dtype=np.float64).reshape(-1)
    n = probs.shape[0]
    if targets_hard.shape[0] != n:
        raise ValueError(
            f"targets_hard length {targets_hard.shape[0]} != probs rows {n}"
        )
    if uncertainty.shape[0] != n:
        raise ValueError(
            f"uncertainty length {uncertainty.shape[0]} != probs rows {n}"
        )
    if np.any(uncertainty < 0):
        # Clip slight negatives from float error but flag genuinely
        # negative inputs.
        if np.any(uncertainty < -1e-6):
            raise ValueError(
                "uncertainty must be >= 0; reject-first-highest convention"
            )
        uncertainty = np.clip(uncertainty, 0.0, None)
    return probs, targets_hard, uncertainty


def risk_coverage_curve(
    probs: np.ndarray,
    targets_hard: np.ndarray,
    uncertainty: np.ndarray,
) -> dict[str, np.ndarray]:
    """Risk-Coverage curve: error rate after rejecting the top-u samples.

    Returns a dict with three (N,) arrays:
      - ``coverage``: fraction of samples retained, strictly positive,
        monotone decreasing.
      - ``risk``: error rate on retained samples, in [0, 1].
      - ``order``: permutation sorting samples from *least* uncertain
        to *most* uncertain (so that cumulative means = risk as we
        expand coverage from 0 to 1).
    """
    probs, targets_hard, uncertainty = _validate_inputs(
        probs, targets_hard, uncertainty
    )
    n = probs.shape[0]
    preds = np.argmax(probs, axis=1)
    is_wrong = (preds != targets_hard).astype(np.float64)

    # Sort by ascending uncertainty so we add "most confident first".
    order = np.argsort(uncertainty, kind="stable")
    wrong_sorted = is_wrong[order]
    # Cumulative errors / counts as we increase coverage one-by-one.
    cum_wrong = np.cumsum(wrong_sorted)
    counts = np.arange(1, n + 1, dtype=np.float64)
    risk = cum_wrong / counts
    coverage = counts / n
    return {
        "coverage": coverage,
        "risk": risk,
        "order": order.astype(np.int64),
        "is_wrong": is_wrong,
    }


def aurc(coverage: np.ndarray, risk: np.ndarray) -> float:
    """Area Under Risk-Coverage curve (trapezoidal).

    Lower AURC = better selective predictor.
    """
    if coverage.shape != risk.shape or coverage.ndim != 1:
        raise ValueError("coverage and risk must be 1D arrays of equal length")
    # Assumed monotone increasing coverage.
    return float(np.trapz(risk, coverage))


def _oracle_risk_coverage(is_wrong: np.ndarray) -> np.ndarray:
    """Oracle: reject all wrongly-classified samples first.

    Returns the oracle risk at every coverage level (1..N)/N.
    """
    n = is_wrong.shape[0]
    total_wrong = int(is_wrong.sum())
    # Oracle order: correct (0) first, wrong (1) last.
    oracle_order = np.argsort(is_wrong, kind="stable")
    oracle_wrong_sorted = is_wrong[oracle_order]
    cum_wrong = np.cumsum(oracle_wrong_sorted)
    counts = np.arange(1, n + 1, dtype=np.float64)
    return cum_wrong / counts


def ause(
    coverage: np.ndarray, risk: np.ndarray, is_wrong: np.ndarray
) -> float:
    """Area under Selective Error (difference from oracle).

    AUSE = AURC(method) - AURC(oracle).
    Lower = closer to oracle, better.
    """
    oracle_risk = _oracle_risk_coverage(is_wrong)
    return aurc(coverage, risk) - aurc(coverage, oracle_risk)


def coverage_at_risk(
    coverage: np.ndarray, risk: np.ndarray, risk_target: float
) -> float:
    """Maximum coverage achievable while keeping risk <= target."""
    mask = risk <= risk_target
    if not np.any(mask):
        return 0.0
    return float(np.max(coverage[mask]))


def _trapz_auc(x: np.ndarray, y: np.ndarray) -> float:
    order = np.argsort(x, kind="stable")
    return float(np.trapz(y[order], x[order]))


def _roc_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """AUROC via rank-based formula, no sklearn dependency."""
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    n = scores.shape[0]
    n_pos = int(labels.sum())
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    # Rank (average ranks for ties).
    order = np.argsort(scores, kind="stable")
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.arange(1, n + 1, dtype=np.float64)
    # Average ranks within score ties to preserve correctness.
    sorted_scores = scores[order]
    # Identify tie groups.
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        if j - i > 1:
            avg = (ranks[order[i]] + ranks[order[j - 1]]) / 2.0
            for k in range(i, j):
                ranks[order[k]] = avg
        i = j
    pos_rank_sum = float(ranks[labels == 1].sum())
    auroc = (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return auroc


def _pr_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Average precision via simple precision-recall integration.

    Scores higher = more positive. Labels in {0, 1}.
    """
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    n_pos = int(labels.sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-scores, kind="stable")
    labels_sorted = labels[order]
    tp = np.cumsum(labels_sorted)
    fp = np.cumsum(1 - labels_sorted)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / n_pos
    # AP = sum((R_k - R_{k-1}) * P_k)
    delta_recall = np.diff(recall, prepend=0.0)
    ap = float(np.sum(delta_recall * precision))
    return ap


# ---------------------------------------------------------------------------
# Top-level report
# ---------------------------------------------------------------------------


def selective_prediction_report(
    probs: np.ndarray,
    targets_hard: np.ndarray,
    uncertainty: np.ndarray,
    *,
    risk_targets: tuple[float, ...] = (0.05, 0.1, 0.2),
    coverages_of_interest: tuple[float, ...] = (0.5, 0.7, 0.9),
) -> dict[str, object]:
    """Single-call helper producing a JSON-serialisable report."""
    rc = risk_coverage_curve(probs, targets_hard, uncertainty)
    coverage = rc["coverage"]
    risk = rc["risk"]
    is_wrong = rc["is_wrong"]
    order = rc["order"]

    aurc_val = aurc(coverage, risk)
    ause_val = ause(coverage, risk, is_wrong)

    # Misclassification detection: uncertainty should rank wrongly-
    # classified samples higher.
    auroc = _roc_auc(uncertainty, is_wrong.astype(np.int64))
    aupr = _pr_auc(uncertainty, is_wrong.astype(np.int64))

    cov_at = {
        f"coverage_at_risk_{t:.2f}": coverage_at_risk(coverage, risk, t)
        for t in risk_targets
    }
    risk_at = {}
    for c in coverages_of_interest:
        # Risk at coverage c = risk at index ceil(c*N)-1 (1-indexed).
        n = coverage.shape[0]
        idx = int(np.ceil(c * n)) - 1
        idx = max(0, min(n - 1, idx))
        risk_at[f"risk_at_coverage_{c:.2f}"] = float(risk[idx])

    # Also thin the curve to a fixed grid for plotting (e.g. 101 pts).
    grid = np.linspace(1.0 / coverage.shape[0], 1.0, 101)
    risk_on_grid = np.interp(grid, coverage, risk)

    return {
        "n_samples": int(coverage.shape[0]),
        "n_errors": int(is_wrong.sum()),
        "base_error_rate": float(is_wrong.mean()),
        "aurc": aurc_val,
        "ause": ause_val,
        "auroc_misclassification": auroc,
        "aupr_misclassification": aupr,
        "coverage_at_risk": cov_at,
        "risk_at_coverage": risk_at,
        "risk_coverage_curve": {
            "coverage_grid": grid.tolist(),
            "risk_on_grid": risk_on_grid.tolist(),
        },
        # Don't dump full per-sample order to JSON by default; caller
        # may request it separately via `risk_coverage_curve()`.
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _load_uncertainty(path: Path, key: str) -> np.ndarray:
    if path.suffix == ".npz":
        return np.load(path)[key]
    if path.suffix == ".json":
        obj = json.loads(path.read_text())
        if key not in obj:
            raise KeyError(
                f"key {key!r} not in {path}; available: {list(obj.keys())}"
            )
        arr = obj[key]
        return np.asarray(arr, dtype=np.float64)
    raise ValueError(f"unsupported uncertainty file extension: {path.suffix}")


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="C5 selective prediction report.")
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument(
        "--uncertainty",
        type=Path,
        required=True,
        help=(
            "Path to uncertainty source. "
            ".npz with key <uncertainty-key> or "
            ".json mapping <uncertainty-key> -> list."
        ),
    )
    ap.add_argument(
        "--uncertainty-key",
        type=str,
        default="epistemic",
        help="Field name to pull from --uncertainty.",
    )
    ap.add_argument("--output", type=Path, required=True)
    return ap.parse_args()


def main() -> int:
    args = _parse_args()
    preds = np.load(args.predictions)
    # Accept both legacy ('probs', 'labels') and dump_predictions.py ('mean_p', 'hard').
    if "probs" in preds.files:
        probs = preds["probs"]
    elif "mean_p" in preds.files:
        probs = preds["mean_p"]
    else:
        raise KeyError(
            f"predictions npz missing 'probs'/'mean_p'; have {preds.files!r}"
        )
    if "labels" in preds.files:
        labels = preds["labels"]
    elif "hard" in preds.files:
        labels = preds["hard"]
    else:
        raise KeyError(
            f"predictions npz missing 'labels'/'hard'; have {preds.files!r}"
        )
    unc = _load_uncertainty(args.uncertainty, args.uncertainty_key)
    report = selective_prediction_report(probs, labels, unc)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(
        f"[c5_selective_prediction] AURC={report['aurc']:.4f}, "
        f"AUROC={report['auroc_misclassification']:.4f}, "
        f"-> {args.output}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
