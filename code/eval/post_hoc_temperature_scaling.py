"""post_hoc_temperature_scaling.py - Post-hoc temperature scaling on
member-level probability dumps, for both single-member (B0/B1/B2) and
multi-member MCMC (proposed_tuned) outputs.

Released alongside the paper "Uncertainty Decomposition via Cyclical SG-MCMC and Soft-label Learning for Subjective NLP" (arXiv:2605.24773).

Why
---
Per ``internal decision note`` the
proposed_tuned model exhibits worse Brier_multi / ECE than baselines
because the high-entropy posterior intentionally widens the predictive
distribution. Post-hoc temperature scaling (Guo et al. 2017) is the
canonical, near-zero-cost remedy: a single scalar ``T`` re-shapes the
softmax output without altering the argmax, JSD, AURC, or any rank-based
uncertainty quantity. ``T`` is fit by minimising NLL on ``valid`` and
applied to ``test``.

Method
------
For each member ``m`` with softmax-after probabilities ``p_m`` we recover
a (shift-invariant) logit ``z_m = log p_m`` and rescale it as
``z_m / T``. The MCMC posterior mean under T-scaling is

        p_bar(T) = mean_m softmax(log p_m / T)

This is the correct extension of T-scaling to the deep-ensemble /
MCMC family because each ensemble member is itself a probabilistic
classifier; collapsing to ``softmax(log mean_m p_m / T)`` would discard
the per-member calibration story.

For deterministic baselines (``M = 1``) the formula degenerates to the
standard ``softmax(z / T)``.

Inputs
------
- A ``predictions.npz`` for ``valid`` (with ``hard`` targets) used to fit T.
- A ``predictions.npz`` for ``test``  (with ``hard`` targets) used to score
  Brier_multi / ECE / NLL after applying the fitted T.
- A ``member_probs.npz`` for ``valid`` and ``test`` carrying the per-member
  ``probs`` array of shape ``(M, N, C)``.

Outputs (under ``--output-dir``):
- ``temperature_fit.json``: fitted T, val NLL_before, val NLL_after,
  optimisation log, sha256 of all input files.
- ``test_metrics_post_hoc_T.json``: Brier_multi / ECE / NLL on test
  before and after T-scaling, plus T value used.
- ``mean_probs_test_T.npz``: post-T-scaled mean probabilities on test
  (saved for reliability-diagram and downstream re-aggregation).

Notes
-----
- T is optimised via ``scipy.optimize.minimize_scalar`` on
  ``log T`` so the search is unconstrained while T remains positive.
- The optimisation is deterministic given the inputs.
- All NPZ inputs are read with ``allow_pickle=False``; we never write
  back to source directories.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np

# Project-root bootstrapping mirrors other eval modules.
_THIS_FILE = Path(__file__).resolve()
_PROJECT_ROOT = _THIS_FILE.parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# pylint: disable=wrong-import-position
from python.eval.metrics import (  # noqa: E402
    brier_multiclass,
    expected_calibration_error,
)


# ---------------------------------------------------------------------------
# Numerical helpers
# ---------------------------------------------------------------------------


def _softmax(z: np.ndarray) -> np.ndarray:
    """Stable softmax along the last axis."""
    z = z - np.max(z, axis=-1, keepdims=True)
    ez = np.exp(z)
    return ez / np.clip(ez.sum(axis=-1, keepdims=True), 1e-300, None)


def _scaled_mean_probs(member_probs: np.ndarray, T: float) -> np.ndarray:
    """Apply T-scaling to each member then average over the M axis.

    Parameters
    ----------
    member_probs : (M, N, C) float
        Per-member softmax probabilities.
    T : float
        Temperature; T > 0.

    Returns
    -------
    mean_p : (N, C) float64
        Posterior mean predictive under T-scaling.
    """
    if T <= 0:
        raise ValueError(f"T must be > 0, got {T}")
    if member_probs.ndim != 3:
        raise ValueError(f"expected (M, N, C), got {member_probs.shape}")
    # Recover (shift-invariant) logits as log probability.
    eps = 1e-12
    logits = np.log(np.clip(member_probs.astype(np.float64), eps, 1.0))
    scaled = logits / float(T)
    member_p_T = _softmax(scaled)
    mean_p = member_p_T.mean(axis=0)
    # Renormalise to remove tiny float drift.
    mean_p = mean_p / np.clip(mean_p.sum(axis=1, keepdims=True), 1e-12, None)
    return mean_p


def _nll(mean_p: np.ndarray, hard: np.ndarray) -> float:
    """Mean negative log-likelihood for hard labels."""
    if mean_p.shape[0] != hard.shape[0]:
        raise ValueError(
            f"NLL: shape mismatch mean_p {mean_p.shape} vs hard {hard.shape}"
        )
    eps = 1e-12
    p_true = np.clip(mean_p[np.arange(mean_p.shape[0]), hard], eps, 1.0)
    return float(-np.log(p_true).mean())


def _sha256_of_file(path: Path, *, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blob in iter(lambda: fh.read(chunk), b""):
            h.update(blob)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Optimisation
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class FitResult:
    T_optimal: float
    nll_before: float
    nll_after: float
    n_function_evals: int
    optimiser_message: str
    optimiser_status: int


def fit_temperature(
    member_probs_valid: np.ndarray,
    hard_valid: np.ndarray,
    *,
    log_T_bracket: tuple[float, float] = (math.log(0.1), math.log(10.0)),
) -> FitResult:
    """Fit a single scalar temperature T by minimising NLL on validation.

    The optimiser searches ``log T`` so T stays strictly positive.
    """
    from scipy.optimize import minimize_scalar  # local import: optional dep

    nll_before = _nll(
        _scaled_mean_probs(member_probs_valid, 1.0), hard_valid
    )

    counter = {"n": 0}

    def _obj(log_T: float) -> float:
        counter["n"] += 1
        T = math.exp(log_T)
        mean_p = _scaled_mean_probs(member_probs_valid, T)
        return _nll(mean_p, hard_valid)

    res = minimize_scalar(
        _obj,
        method="bounded",
        bounds=log_T_bracket,
        options={"xatol": 1e-5, "maxiter": 200},
    )

    T_opt = float(math.exp(float(res.x)))
    nll_after = _nll(
        _scaled_mean_probs(member_probs_valid, T_opt), hard_valid
    )
    return FitResult(
        T_optimal=T_opt,
        nll_before=nll_before,
        nll_after=nll_after,
        n_function_evals=counter["n"],
        optimiser_message=str(res.message),
        optimiser_status=int(getattr(res, "status", 0)),
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _load_predictions(path: Path) -> dict[str, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(f"predictions npz not found: {path}")
    with np.load(path, allow_pickle=False) as npz:
        out: dict[str, np.ndarray] = {}
        for k in npz.files:
            out[k] = npz[k]
    return out


def _load_member_probs(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"member_probs npz not found: {path}")
    with np.load(path, allow_pickle=False) as npz:
        if "probs" not in npz.files:
            raise KeyError(f"member_probs npz missing 'probs': {path}")
        return npz["probs"].astype(np.float64)


def run_one(
    *,
    valid_member: Path,
    valid_pred: Path,
    test_member: Path,
    test_pred: Path,
    output_dir: Path,
    method_name: str,
    label_mode: str,
    seed: int,
    num_bins: int = 15,
) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    valid_mp = _load_member_probs(valid_member)
    valid_p = _load_predictions(valid_pred)
    test_mp = _load_member_probs(test_member)
    test_p = _load_predictions(test_pred)

    if "hard" not in valid_p or "hard" not in test_p:
        raise KeyError("predictions npz must have 'hard' targets for NLL/ECE.")
    hard_valid = valid_p["hard"].astype(np.int64)
    hard_test = test_p["hard"].astype(np.int64)

    # Sanity check: M, N, C consistent for each split.
    if valid_mp.shape[1] != hard_valid.shape[0]:
        raise ValueError(
            f"valid N mismatch: member_probs N={valid_mp.shape[1]} "
            f"vs hard N={hard_valid.shape[0]}"
        )
    if test_mp.shape[1] != hard_test.shape[0]:
        raise ValueError(
            f"test N mismatch: member_probs N={test_mp.shape[1]} "
            f"vs hard N={hard_test.shape[0]}"
        )
    if valid_mp.shape[2] != test_mp.shape[2]:
        raise ValueError(
            f"C mismatch valid C={valid_mp.shape[2]} vs test C={test_mp.shape[2]}"
        )

    # Fit T on validation.
    fit = fit_temperature(valid_mp, hard_valid)

    # Test-time evaluation: pre / post.
    mean_p_test_pre = _scaled_mean_probs(test_mp, 1.0)
    mean_p_test_post = _scaled_mean_probs(test_mp, fit.T_optimal)

    brier_pre = brier_multiclass(mean_p_test_pre, hard_test)
    brier_post = brier_multiclass(mean_p_test_post, hard_test)
    ece_pre = expected_calibration_error(
        mean_p_test_pre, hard_test, num_bins=num_bins
    )
    ece_post = expected_calibration_error(
        mean_p_test_post, hard_test, num_bins=num_bins
    )
    nll_pre = _nll(mean_p_test_pre, hard_test)
    nll_post = _nll(mean_p_test_post, hard_test)

    # Sanity check: argmax preserved (T-scaling is order-preserving).
    pre_argmax = mean_p_test_pre.argmax(axis=1)
    post_argmax = mean_p_test_post.argmax(axis=1)
    argmax_changed = int((pre_argmax != post_argmax).sum())

    elapsed = time.time() - t0

    # Persist artefacts.
    sha = {
        "valid_member_probs_sha256": _sha256_of_file(valid_member),
        "valid_predictions_sha256": _sha256_of_file(valid_pred),
        "test_member_probs_sha256": _sha256_of_file(test_member),
        "test_predictions_sha256": _sha256_of_file(test_pred),
    }

    summary = {
        "method": method_name,
        "label_mode": label_mode,
        "seed": int(seed),
        "T_optimal": float(fit.T_optimal),
        "valid": {
            "nll_before": float(fit.nll_before),
            "nll_after": float(fit.nll_after),
            "n_function_evals": int(fit.n_function_evals),
            "optimiser_message": fit.optimiser_message,
            "optimiser_status": fit.optimiser_status,
        },
        "test": {
            "brier_multi_before": float(brier_pre),
            "brier_multi_after": float(brier_post),
            "ece_before": float(ece_pre),
            "ece_after": float(ece_post),
            "nll_before": float(nll_pre),
            "nll_after": float(nll_post),
            "argmax_changed_count": int(argmax_changed),
            "argmax_changed_fraction": float(
                argmax_changed / hard_test.shape[0]
            ),
            "num_bins": int(num_bins),
        },
        "shapes": {
            "valid_M": int(valid_mp.shape[0]),
            "valid_N": int(valid_mp.shape[1]),
            "valid_C": int(valid_mp.shape[2]),
            "test_M": int(test_mp.shape[0]),
            "test_N": int(test_mp.shape[1]),
            "test_C": int(test_mp.shape[2]),
        },
        "inputs": {
            "valid_member_probs": str(valid_member),
            "valid_predictions": str(valid_pred),
            "test_member_probs": str(test_member),
            "test_predictions": str(test_pred),
        },
        "sha256": sha,
        "elapsed_seconds": float(elapsed),
    }

    with open(output_dir / "temperature_fit.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    np.savez_compressed(
        output_dir / "mean_probs_test_T.npz",
        mean_p_pre=mean_p_test_pre.astype(np.float32),
        mean_p_post=mean_p_test_post.astype(np.float32),
        hard=hard_test.astype(np.int64),
        T_optimal=np.array([fit.T_optimal], dtype=np.float64),
        method=np.array([method_name]),
        label_mode=np.array([label_mode]),
        seed=np.array([seed], dtype=np.int64),
    )

    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fit & apply post-hoc temperature scaling on a single run."
    )
    parser.add_argument("--valid-member-probs", type=Path, required=True)
    parser.add_argument("--valid-predictions", type=Path, required=True)
    parser.add_argument("--test-member-probs", type=Path, required=True)
    parser.add_argument("--test-predictions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--method", type=str, required=True,
                        help="Method label (B0|B1|B2|proposed_tuned).")
    parser.add_argument("--label-mode", type=str, required=True,
                        choices=["hard", "soft"])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--num-bins", type=int, default=15)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    summary = run_one(
        valid_member=args.valid_member_probs.resolve(),
        valid_pred=args.valid_predictions.resolve(),
        test_member=args.test_member_probs.resolve(),
        test_pred=args.test_predictions.resolve(),
        output_dir=args.output_dir.resolve(),
        method_name=args.method,
        label_mode=args.label_mode,
        seed=args.seed,
        num_bins=args.num_bins,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
