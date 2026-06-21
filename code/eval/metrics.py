"""
metrics.py - Evaluation metrics for B0 baseline and MCMC experiments.

Released alongside the paper "Uncertainty Decomposition via Cyclical SG-MCMC and Soft-label Learning for Subjective NLP" (arXiv:2605.24773).

Provides
--------
- ``accuracy``           top-1 accuracy.
- ``macro_f1``           macro F1 across all classes.
- ``expected_calibration_error`` (ECE) with uniform-width bins.
- ``brier_multiclass``   multi-class Brier score (mean squared error
                         between probability vector and one-hot / soft
                         target).
- ``jensen_shannon_divergence`` (JSD) between two probability vectors /
                         two batches of probability vectors.
- ``nll_multiclass``     negative log-likelihood of p under a target
                         (hard or soft).

All functions are numpy-first so they can be called from training
loops and notebooks alike. Inputs are validated (shape, dtype, finite,
rows-sum-to-1 where applicable) and failures raise ``ValueError``.

Convention
----------
- ``probs`` : array of shape ``(N, C)`` with rows in the simplex (sum ~ 1).
- ``logits``: array of shape ``(N, C)`` (not normalised).
- ``targets_hard``: int array of shape ``(N,)`` in ``[0, C)``.
- ``targets_soft``: array of shape ``(N, C)`` with rows in the simplex.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

# Tolerance for "probabilities sum to 1" checks. Lenient enough to accept
# float32 rounding from the build pipeline but tight enough to catch real
# normalisation bugs.
_SIMPLEX_TOL: float = 1e-3


# ---------------------------------------------------------------------------
# Input validation helpers
# ---------------------------------------------------------------------------


def _as_2d_probs(probs: np.ndarray, name: str = "probs") -> np.ndarray:
    """Validate and return a 2D float64 copy of ``probs``."""
    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2D (N,C), got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{name} is empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    if (arr < -1e-8).any() or (arr > 1 + 1e-6).any():
        raise ValueError(f"{name} entries must be in [0, 1]")
    row_sums = arr.sum(axis=1)
    if not np.allclose(row_sums, 1.0, atol=_SIMPLEX_TOL):
        worst = int(np.argmax(np.abs(row_sums - 1.0)))
        raise ValueError(
            f"{name} rows must sum to 1 (tol={_SIMPLEX_TOL}); worst row "
            f"idx={worst} sum={row_sums[worst]:.6f}"
        )
    return arr


def _as_hard_targets(y: np.ndarray, num_classes: int) -> np.ndarray:
    y = np.asarray(y, dtype=np.int64)
    if y.ndim != 1:
        raise ValueError(f"targets_hard must be 1D, got shape {y.shape}")
    if y.size == 0:
        raise ValueError("targets_hard is empty")
    if y.min() < 0 or y.max() >= num_classes:
        raise ValueError(
            f"targets_hard values must be in [0,{num_classes - 1}], "
            f"got min={y.min()} max={y.max()}"
        )
    return y


# ---------------------------------------------------------------------------
# Core metrics
# ---------------------------------------------------------------------------


def accuracy(probs_or_pred: np.ndarray, targets_hard: np.ndarray) -> float:
    """Top-1 accuracy.

    ``probs_or_pred`` may be either a 1D int array of predicted classes
    (already argmaxed) or a 2D probability array.
    """
    arr = np.asarray(probs_or_pred)
    if arr.ndim == 2:
        preds = arr.argmax(axis=1)
    elif arr.ndim == 1:
        preds = arr.astype(np.int64)
    else:
        raise ValueError(
            f"accuracy: expected 1D preds or 2D probs, got shape {arr.shape}"
        )
    y = np.asarray(targets_hard, dtype=np.int64)
    if preds.shape != y.shape:
        raise ValueError(
            f"accuracy: shape mismatch preds {preds.shape} vs targets {y.shape}"
        )
    return float((preds == y).mean())


def macro_f1(
    probs_or_pred: np.ndarray,
    targets_hard: np.ndarray,
    num_classes: int,
) -> float:
    """Macro-averaged F1 across all classes.

    Classes absent from both ``targets`` and ``preds`` get F1=0 and still
    count toward the denominator; this matches sklearn's default.
    """
    arr = np.asarray(probs_or_pred)
    if arr.ndim == 2:
        preds = arr.argmax(axis=1)
    elif arr.ndim == 1:
        preds = arr.astype(np.int64)
    else:
        raise ValueError(
            f"macro_f1: expected 1D preds or 2D probs, got shape {arr.shape}"
        )
    y = _as_hard_targets(targets_hard, num_classes)
    if preds.shape != y.shape:
        raise ValueError(
            f"macro_f1: shape mismatch preds {preds.shape} vs targets {y.shape}"
        )
    f1s = []
    for c in range(num_classes):
        tp = int(((preds == c) & (y == c)).sum())
        fp = int(((preds == c) & (y != c)).sum())
        fn = int(((preds != c) & (y == c)).sum())
        if tp == 0 and fp == 0 and fn == 0:
            f1s.append(0.0)
            continue
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        if precision + recall == 0.0:
            f1s.append(0.0)
        else:
            f1s.append(2 * precision * recall / (precision + recall))
    return float(np.mean(f1s))


def expected_calibration_error(
    probs: np.ndarray,
    targets_hard: np.ndarray,
    *,
    num_bins: int = 15,
) -> float:
    """Expected Calibration Error (ECE) with uniform-width bins.

    Standard formulation (Guo et al. 2017): bin by top-1 confidence,
    weigh each bin's |acc - conf| gap by bin mass.
    """
    if num_bins < 2:
        raise ValueError(f"num_bins must be >=2, got {num_bins}")
    probs = _as_2d_probs(probs, "probs")
    y = _as_hard_targets(targets_hard, num_classes=probs.shape[1])
    if probs.shape[0] != y.shape[0]:
        raise ValueError(
            f"ECE: batch size mismatch probs {probs.shape[0]} vs targets {y.shape[0]}"
        )

    confidences = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    correct = (preds == y).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, num_bins + 1)
    ece = 0.0
    N = float(probs.shape[0])
    for i in range(num_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == num_bins - 1:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences >= lo) & (confidences < hi)
        count = int(mask.sum())
        if count == 0:
            continue
        acc_bin = float(correct[mask].mean())
        conf_bin = float(confidences[mask].mean())
        ece += (count / N) * abs(acc_bin - conf_bin)
    return float(ece)


def brier_multiclass(
    probs: np.ndarray,
    targets: np.ndarray,
) -> float:
    """Multi-class Brier score.

    ``targets`` can be:
    - a 1D int array of class indices (one-hot expanded internally), or
    - a 2D probability array (e.g. soft labels).
    Result = mean over N of sum_c (p_c - t_c)^2.
    """
    p = _as_2d_probs(probs, "probs")
    t = np.asarray(targets)
    if t.ndim == 1:
        y = _as_hard_targets(t, num_classes=p.shape[1])
        t2 = np.zeros_like(p)
        t2[np.arange(p.shape[0]), y] = 1.0
    elif t.ndim == 2:
        t2 = _as_2d_probs(t, "targets")
        if t2.shape != p.shape:
            raise ValueError(
                f"Brier: shape mismatch probs {p.shape} vs targets {t2.shape}"
            )
    else:
        raise ValueError(f"Brier: targets must be 1D or 2D, got {t.shape}")
    return float(((p - t2) ** 2).sum(axis=1).mean())


def jensen_shannon_divergence(
    p: np.ndarray,
    q: np.ndarray,
    *,
    base: float = 2.0,
    eps: float = 1e-12,
) -> float:
    """Mean JSD(p || q) over a batch of probability vectors.

    Parameters
    ----------
    p, q:
        Either 1D (single pair) or 2D (batched pair, same shape) simplex
        arrays. Rows must sum to 1 when 2D.
    base:
        Log base. JSD in ``base=2`` is bounded in ``[0, 1]``.
    eps:
        Numerical stability floor before taking the log.
    """
    if base <= 1.0:
        raise ValueError("base must be > 1")
    P = np.asarray(p, dtype=np.float64)
    Q = np.asarray(q, dtype=np.float64)
    if P.shape != Q.shape:
        raise ValueError(f"JSD: shape mismatch p {P.shape} vs q {Q.shape}")
    if P.ndim == 1:
        P = P[None, :]
        Q = Q[None, :]
    P = _as_2d_probs(P, "p")
    Q = _as_2d_probs(Q, "q")

    M = 0.5 * (P + Q)
    log_factor = 1.0 / np.log(base)

    def _kl(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        a_ = np.clip(a, eps, 1.0)
        b_ = np.clip(b, eps, 1.0)
        return (a_ * (np.log(a_) - np.log(b_))).sum(axis=1) * log_factor

    jsd = 0.5 * (_kl(P, M) + _kl(Q, M))
    # Clip tiny negatives from float error.
    jsd = np.maximum(jsd, 0.0)
    return float(jsd.mean())


def nll_multiclass(
    probs: np.ndarray,
    targets: np.ndarray,
    *,
    eps: float = 1e-12,
) -> float:
    """Mean negative log-likelihood of ``probs`` given ``targets``.

    Supports both hard (1D int) and soft (2D simplex) targets. The soft
    variant is the cross-entropy ``H(q, p) = -sum_c q_c log p_c``.
    """
    p = _as_2d_probs(probs, "probs")
    t = np.asarray(targets)
    if t.ndim == 1:
        y = _as_hard_targets(t, num_classes=p.shape[1])
        picked = np.clip(p[np.arange(p.shape[0]), y], eps, 1.0)
        return float(-np.log(picked).mean())
    elif t.ndim == 2:
        t2 = _as_2d_probs(t, "targets")
        if t2.shape != p.shape:
            raise ValueError(
                f"NLL: shape mismatch probs {p.shape} vs targets {t2.shape}"
            )
        p_ = np.clip(p, eps, 1.0)
        return float((-t2 * np.log(p_)).sum(axis=1).mean())
    else:
        raise ValueError(f"NLL: targets must be 1D or 2D, got {t.shape}")


def compute_all_metrics(
    probs: np.ndarray,
    targets_hard: np.ndarray,
    *,
    num_classes: int,
    targets_soft: Optional[np.ndarray] = None,
    ece_bins: int = 15,
) -> dict[str, float]:
    """One-stop metric bundle used by the training loop.

    The soft block (``jsd_vs_soft``, ``brier_vs_soft``, ``nll_vs_soft``)
    is only populated when ``targets_soft`` is provided.
    """
    out: dict[str, float] = {
        "accuracy": accuracy(probs, targets_hard),
        "macro_f1": macro_f1(probs, targets_hard, num_classes=num_classes),
        "ece": expected_calibration_error(probs, targets_hard, num_bins=ece_bins),
        "brier_vs_hard": brier_multiclass(probs, targets_hard),
        "nll_vs_hard": nll_multiclass(probs, targets_hard),
    }
    if targets_soft is not None:
        out["jsd_vs_soft"] = jensen_shannon_divergence(probs, targets_soft)
        out["brier_vs_soft"] = brier_multiclass(probs, targets_soft)
        out["nll_vs_soft"] = nll_multiclass(probs, targets_soft)
    return out
