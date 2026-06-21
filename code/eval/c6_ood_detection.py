"""c6_ood_detection.py - C6 OOD detection via epistemic uncertainty.

Released alongside the paper "Uncertainty Decomposition via Cyclical SG-MCMC and Soft-label Learning for Subjective NLP" (arXiv:2605.24773).

Purpose
-------
Evaluation module C6 covers the OOD-detection axis of the extended
study (methodology_design_v3 §6.4 / experiment_plan_v3 §Scenario 6).

Given two pools of samples -- in-distribution (ID) and out-of-
distribution (OOD) -- and a per-sample uncertainty score for each
(typically the epistemic component from C3 or total predictive
entropy), compute:

- AUROC for ID vs OOD separation (score=uncertainty, label=is_ood)
- AUPR  for the same binary task
- FPR@95TPR: false-positive rate on ID when the OOD recall (TPR)
  is at least 0.95
- detection_accuracy_at_threshold: oracle-thresholded accuracy at
  the Youden-J-optimal cutoff, for reference only.

All functions are numpy-first and side-effect-free; no sklearn
dependency is required, matching ``c5_selective_prediction``.

OOD scenarios (per experiment_plan_v3 §Scenario 6)
--------------------------------------------------
- Near OOD   : GoEmotions (ID) vs SemEval-2018 (OOD; Twitter domain)
- Medium OOD : GoEmotions (ID) vs SST-5 (OOD; movie review)
- Far OOD    : GoEmotions (ID) vs shuffled-token GoEmotions

This module is data-loader-agnostic: callers pass in uncertainty
arrays already computed by C3 on each pool. A helper for the "shuffled
text" pool is provided because that OOD pool is synthesizable from
ID samples without requiring a new dataset download.

CLI
---
    python -m python.eval.c6_ood_detection \
        --id-uncertainty  outputs/proposed_hard_v0/c3_uncertainty.json \
        --ood-uncertainty outputs/proposed_hard_v0_ood_semeval/c3_uncertainty.json \
        --uncertainty-key epistemic \
        --ood-name semeval2018 \
        --output outputs/proposed_hard_v0/c6_ood_semeval.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np

_THIS_FILE = Path(__file__).resolve()
_PROJECT_ROOT = _THIS_FILE.parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# pylint: disable=wrong-import-position
from python.eval.c5_selective_prediction import (  # noqa: E402
    _pr_auc,
    _roc_auc,
)


# ---------------------------------------------------------------------------
# Core computations
# ---------------------------------------------------------------------------


def _validate_pools(
    id_unc: np.ndarray, ood_unc: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    id_unc = np.asarray(id_unc, dtype=np.float64).reshape(-1)
    ood_unc = np.asarray(ood_unc, dtype=np.float64).reshape(-1)
    if id_unc.size == 0 or ood_unc.size == 0:
        raise ValueError("both ID and OOD uncertainty pools must be nonempty")
    if np.any(id_unc < -1e-6) or np.any(ood_unc < -1e-6):
        raise ValueError(
            "uncertainty must be >= 0; higher = more OOD convention."
        )
    id_unc = np.clip(id_unc, 0.0, None)
    ood_unc = np.clip(ood_unc, 0.0, None)
    return id_unc, ood_unc


def ood_auroc(id_unc: np.ndarray, ood_unc: np.ndarray) -> float:
    id_unc, ood_unc = _validate_pools(id_unc, ood_unc)
    scores = np.concatenate([id_unc, ood_unc])
    labels = np.concatenate(
        [np.zeros(id_unc.size, dtype=np.int64), np.ones(ood_unc.size, dtype=np.int64)]
    )
    return _roc_auc(scores, labels)


def ood_aupr(id_unc: np.ndarray, ood_unc: np.ndarray) -> float:
    id_unc, ood_unc = _validate_pools(id_unc, ood_unc)
    scores = np.concatenate([id_unc, ood_unc])
    labels = np.concatenate(
        [np.zeros(id_unc.size, dtype=np.int64), np.ones(ood_unc.size, dtype=np.int64)]
    )
    return _pr_auc(scores, labels)


def fpr_at_tpr(
    id_unc: np.ndarray, ood_unc: np.ndarray, tpr_target: float = 0.95
) -> float:
    """FPR on ID samples at the threshold achieving recall >= tpr_target on OOD.

    Lower = better OOD detector.
    """
    id_unc, ood_unc = _validate_pools(id_unc, ood_unc)
    # OOD scores sorted ascending; pick threshold = quantile such that
    # fraction of OOD with score >= threshold is at least tpr_target.
    ood_sorted = np.sort(ood_unc)
    n_ood = ood_sorted.size
    # threshold = (1 - tpr_target) quantile of ood scores
    k = int(np.ceil((1.0 - tpr_target) * n_ood))
    k = max(0, min(n_ood - 1, k))
    threshold = ood_sorted[k]
    # Fraction of ID samples mislabelled as OOD (score >= threshold).
    fpr = float(np.mean(id_unc >= threshold))
    return fpr


def detection_accuracy_at_best_threshold(
    id_unc: np.ndarray, ood_unc: np.ndarray
) -> dict[str, float]:
    """Oracle-best threshold (Youden-J); reported as a reference upper bound."""
    id_unc, ood_unc = _validate_pools(id_unc, ood_unc)
    scores = np.concatenate([id_unc, ood_unc])
    labels = np.concatenate(
        [np.zeros(id_unc.size, dtype=np.int64), np.ones(ood_unc.size, dtype=np.int64)]
    )
    order = np.argsort(scores)
    scores_s = scores[order]
    labels_s = labels[order]
    n = scores.size
    n_pos = int(labels.sum())
    n_neg = n - n_pos
    # For each threshold (between consecutive unique scores), compute
    # TPR - FPR (Youden J).
    # Cumulative counts from the top (high-score side => predicted OOD).
    labels_rev = labels_s[::-1]
    cum_tp = np.cumsum(labels_rev)
    cum_fp = np.cumsum(1 - labels_rev)
    tpr = cum_tp / max(n_pos, 1)
    fpr = cum_fp / max(n_neg, 1)
    j = tpr - fpr
    best_idx = int(np.argmax(j))
    # corresponding threshold is scores_s[n - 1 - best_idx]
    thr = float(scores_s[n - 1 - best_idx])
    best_tpr = float(tpr[best_idx])
    best_fpr = float(fpr[best_idx])
    # accuracy at threshold = (TP + TN)/(P+N)
    tp = cum_tp[best_idx]
    fp = cum_fp[best_idx]
    tn = n_neg - fp
    fn = n_pos - tp
    acc = float((tp + tn) / n)
    return {
        "threshold": thr,
        "accuracy": acc,
        "tpr": best_tpr,
        "fpr": best_fpr,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def ood_detection_report(
    id_unc: np.ndarray,
    ood_unc: np.ndarray,
    *,
    ood_name: str,
    uncertainty_key: str,
    tpr_targets: Sequence[float] = (0.95, 0.90),
) -> dict[str, object]:
    auroc = ood_auroc(id_unc, ood_unc)
    aupr = ood_aupr(id_unc, ood_unc)
    fpr_at_targets = {
        f"fpr_at_tpr_{t:.2f}": fpr_at_tpr(id_unc, ood_unc, t)
        for t in tpr_targets
    }
    det = detection_accuracy_at_best_threshold(id_unc, ood_unc)
    return {
        "ood_name": ood_name,
        "uncertainty_key": uncertainty_key,
        "n_id": int(np.asarray(id_unc).size),
        "n_ood": int(np.asarray(ood_unc).size),
        "id_mean": float(np.mean(id_unc)),
        "ood_mean": float(np.mean(ood_unc)),
        "id_median": float(np.median(id_unc)),
        "ood_median": float(np.median(ood_unc)),
        "auroc": auroc,
        "aupr": aupr,
        "fpr_at_tpr": fpr_at_targets,
        "best_threshold": det,
    }


# ---------------------------------------------------------------------------
# Synthetic OOD helpers (far-OOD only, no new dataset required)
# ---------------------------------------------------------------------------


def shuffle_tokens_in_place(
    tokens: Sequence[str],
    rng: np.random.Generator,
) -> list[str]:
    """Return a token-shuffled copy of a list of tokens (far-OOD synth).

    Used by callers to turn GoEmotions text into a synthetic far-OOD
    pool (meaningless token order). The caller owns tokenisation (we
    stay numpy-only here) and only needs a deterministic shuffler.
    """
    arr = list(tokens)
    rng.shuffle(arr)
    return arr


def _load_uncertainty_pool(path: Path, key: str) -> np.ndarray:
    if path.suffix == ".npz":
        return np.load(path)[key].astype(np.float64)
    if path.suffix == ".json":
        obj = json.loads(path.read_text())
        if key not in obj:
            raise KeyError(
                f"key {key!r} not in {path}; available: {list(obj.keys())}"
            )
        return np.asarray(obj[key], dtype=np.float64)
    raise ValueError(f"unsupported uncertainty file extension: {path.suffix}")


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="C6 OOD detection report.")
    ap.add_argument(
        "--id-uncertainty", type=Path, required=True,
        help="Path to ID-pool uncertainty (.npz or .json).",
    )
    ap.add_argument(
        "--ood-uncertainty", type=Path, required=True,
        help="Path to OOD-pool uncertainty (.npz or .json).",
    )
    ap.add_argument(
        "--uncertainty-key", type=str, default="epistemic",
        help="Field name to pull from the uncertainty files.",
    )
    ap.add_argument("--ood-name", type=str, required=True)
    ap.add_argument("--output", type=Path, required=True)
    return ap.parse_args()


def main() -> int:
    args = _parse_args()
    id_unc = _load_uncertainty_pool(args.id_uncertainty, args.uncertainty_key)
    ood_unc = _load_uncertainty_pool(args.ood_uncertainty, args.uncertainty_key)
    report = ood_detection_report(
        id_unc,
        ood_unc,
        ood_name=args.ood_name,
        uncertainty_key=args.uncertainty_key,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(
        f"[c6_ood_detection] {args.ood_name}: AUROC={report['auroc']:.4f}, "
        f"AUPR={report['aupr']:.4f}, "
        f"FPR@95TPR={report['fpr_at_tpr']['fpr_at_tpr_0.95']:.4f}"
        f" -> {args.output}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
