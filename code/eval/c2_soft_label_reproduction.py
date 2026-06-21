"""
c2_soft_label_reproduction.py - C2 soft-label reproduction metrics.

Released alongside the paper "Uncertainty Decomposition via Cyclical SG-MCMC and Soft-label Learning for Subjective NLP" (arXiv:2605.24773).

Purpose
-------
Evaluation module C2 asks: does the predictive posterior reproduce the
annotator distribution? We measure this via three divergences /
distances between the model's predictive distribution ``p`` and the
empirical annotator distribution ``q`` (from GoEmotions' soft labels):
- Jensen-Shannon divergence (``jsd``)   -- symmetric, bounded in [0, 1]
                                            when computed in base 2.
- Kullback-Leibler divergence (``kl``)  -- KL(q || p). We use q as the
                                            reference so 0 mass in q
                                            does not divide by 0 and
                                            the 'forward' direction
                                            aligns with the training loss.
- Total variation distance (``tv``)     -- 0.5 * sum |p - q|. Bounded
                                            in [0, 1].

All three are computed per-sample and averaged; functions also return
per-sample arrays so downstream analysis can slice by category.

The primary entry point, :func:`soft_label_report`, bundles mean, std
and per-sample arrays into a JSON-serialisable dict.

CLI
---
    python -m python.eval.c2_soft_label_reproduction \
        --predictions outputs/B1_soft_v0/predictions.npz \
        --targets     data/processed/P1-1/goemotions_test_soft.parquet \
        --output      outputs/B1_soft_v0/c2_soft_reproduction.json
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
# Core divergences
# ---------------------------------------------------------------------------


def jsd_per_sample(
    p: np.ndarray,
    q: np.ndarray,
    *,
    base: float = 2.0,
    eps: float = 1e-12,
) -> np.ndarray:
    """Per-sample Jensen-Shannon divergence.

    Returns a 1D array of length N. JSD is the mean of the two KLs
    against the average distribution M = (p + q) / 2.
    """
    if base <= 1.0:
        raise ValueError(f"base must be > 1, got {base}")
    P = _as_2d_probs(p, "p")
    Q = _as_2d_probs(q, "q")
    if P.shape != Q.shape:
        raise ValueError(f"JSD: shape mismatch p {P.shape} vs q {Q.shape}")
    M = 0.5 * (P + Q)
    log_factor = 1.0 / np.log(base)

    def _kl(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        ac = np.clip(a, eps, 1.0)
        bc = np.clip(b, eps, 1.0)
        return (ac * (np.log(ac) - np.log(bc))).sum(axis=1) * log_factor

    jsd = 0.5 * (_kl(P, M) + _kl(Q, M))
    return np.maximum(jsd, 0.0)


def kl_per_sample(
    p: np.ndarray,
    q: np.ndarray,
    *,
    eps: float = 1e-12,
    direction: str = "q_to_p",
) -> np.ndarray:
    """Per-sample KL divergence.

    ``direction``:
    - ``"q_to_p"`` (default): KL(q || p) = sum q * (log q - log p). This
      is the direction that matches the soft-label CE training loss
      (cross-entropy H(q, p) minus constant H(q)).
    - ``"p_to_q"``: KL(p || q).
    """
    P = _as_2d_probs(p, "p")
    Q = _as_2d_probs(q, "q")
    if P.shape != Q.shape:
        raise ValueError(f"KL: shape mismatch p {P.shape} vs q {Q.shape}")
    Pc = np.clip(P, eps, 1.0)
    Qc = np.clip(Q, eps, 1.0)
    if direction == "q_to_p":
        return (Qc * (np.log(Qc) - np.log(Pc))).sum(axis=1)
    elif direction == "p_to_q":
        return (Pc * (np.log(Pc) - np.log(Qc))).sum(axis=1)
    else:
        raise ValueError(f"unknown direction {direction!r}")


def tv_per_sample(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Per-sample Total Variation distance TV(p, q) = 0.5 * sum |p - q|."""
    P = _as_2d_probs(p, "p")
    Q = _as_2d_probs(q, "q")
    if P.shape != Q.shape:
        raise ValueError(f"TV: shape mismatch p {P.shape} vs q {Q.shape}")
    return 0.5 * np.sum(np.abs(P - Q), axis=1)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def soft_label_report(
    probs: np.ndarray,
    soft_targets: np.ndarray,
    *,
    include_per_sample: bool = False,
) -> dict[str, object]:
    """Bundle JSD / KL / TV means and std into a JSON-safe dict.

    When ``include_per_sample`` is True, also include the per-sample
    arrays as plain Python lists (this can be large; default False).
    """
    jsd = jsd_per_sample(probs, soft_targets)
    kl = kl_per_sample(probs, soft_targets, direction="q_to_p")
    tv = tv_per_sample(probs, soft_targets)
    out: dict[str, object] = {
        "n_samples": int(jsd.shape[0]),
        "jsd_mean": float(jsd.mean()),
        "jsd_std": float(jsd.std(ddof=1)) if jsd.size > 1 else 0.0,
        "kl_q_to_p_mean": float(kl.mean()),
        "kl_q_to_p_std": float(kl.std(ddof=1)) if kl.size > 1 else 0.0,
        "tv_mean": float(tv.mean()),
        "tv_std": float(tv.std(ddof=1)) if tv.size > 1 else 0.0,
    }
    if include_per_sample:
        out["jsd_per_sample"] = jsd.tolist()
        out["kl_per_sample"] = kl.tolist()
        out["tv_per_sample"] = tv.tolist()
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _load_soft_targets(path: Path) -> np.ndarray:
    """Load soft targets from parquet with a ``soft_label`` list column."""
    import pandas as pd

    df = pd.read_parquet(path)
    if "soft_label" not in df.columns:
        raise ValueError(
            f"parquet at {path} has no 'soft_label' column; cannot build "
            f"soft targets for C2."
        )
    soft = np.stack(
        [np.asarray(r, dtype=np.float64) for r in df["soft_label"].to_numpy()],
        axis=0,
    )
    return soft


def _cli(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="C2 soft-label reproduction report.")
    parser.add_argument(
        "--predictions", type=Path, required=True,
        help="Path to .npz with 'probs' field (N, C).",
    )
    parser.add_argument(
        "--targets", type=Path, required=True,
        help="Parquet path with a 'soft_label' column (aligned to predictions).",
    )
    parser.add_argument(
        "--output", type=Path, required=True,
        help="Path to write the JSON report.",
    )
    parser.add_argument(
        "--include-per-sample", action="store_true",
        help="Include per-sample arrays in the JSON (large).",
    )
    args = parser.parse_args(argv)

    pred = np.load(args.predictions)
    # Accept either 'probs' (legacy) or 'mean_p' (dump_predictions.py).
    if "probs" in pred.files:
        probs = pred["probs"].astype(np.float64)
    elif "mean_p" in pred.files:
        probs = pred["mean_p"].astype(np.float64)
    else:
        raise ValueError(
            f"predictions npz must contain 'probs' or 'mean_p', got {pred.files!r}"
        )
    soft = _load_soft_targets(args.targets)
    if probs.shape != soft.shape:
        raise ValueError(
            f"Shape mismatch: probs {probs.shape} vs soft {soft.shape}"
        )
    report = soft_label_report(
        probs, soft, include_per_sample=args.include_per_sample
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
