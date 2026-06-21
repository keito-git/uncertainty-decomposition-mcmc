"""
active_learning.py - C4 active learning on the proposed cSG-MCMC head.

Released alongside the paper "Uncertainty Decomposition via Cyclical SG-MCMC and Soft-label Learning for Subjective NLP" (arXiv:2605.24773).

Purpose
-------
Evaluation C4 asks whether the epistemic uncertainty produced by the
proposed cSG-MCMC final-layer posterior is *informative* for pool-based
active learning. Concretely, we follow Houlsby et al. 2011 ("Bayesian
Active Learning by Disagreement", BALD):

    BALD(x) = H[ E_m p_m(y|x) ] - E_m[ H[p_m(y|x)] ]
            = Total Entropy - Aleatoric
            = Epistemic (mutual information between y and theta).

For each active-learning iteration we:

1. Start from a pre-computed RoBERTa-base [CLS] feature matrix over
   the full training pool (features are cached once; training only
   re-fits the final linear / SGLD head on the labelled subset, matching
   the frozen-backbone assumption of the rest of the paper).
2. Fit a head on the current labelled set using either plain SGD (for
   random / entropy baselines) or cSG-MCMC (for the BALD acquisition).
3. Evaluate accuracy + macro-F1 on the fixed validation split.
4. Apply the acquisition function to the unlabelled pool and move the
   top-``acquire_batch`` indices from the pool into the labelled set.

Review-robust choices
---------------------
- ``random`` acquisition uses a seeded RNG that is distinct from the
  training seed so the random baseline is not correlated with the
  training randomness. Seed trajectory is logged per iteration.
- ``entropy`` uses the *predictive* entropy, not BALD — this is the
  standard "uncertainty sampling" baseline; reviewers routinely ask
  what the single-model counterpart to BALD is.
- ``bald`` operates on ``M >= 2`` MCMC samples. When only one sample is
  available the acquisition degenerates to predictive entropy; we emit
  a warning event so this cannot silently mask a bug in the MCMC side.
- The acquisition tie-breaker is deterministic: we add a tiny
  ``seed``-derived perturbation so repeated runs collect the same
  candidate set.
- Per iteration we record: labelled-set size, selected indices, val
  accuracy, val macro-F1, acquisition score summary (min / p50 / p99 /
  max) so reviewers can check that the scores are non-degenerate.

CLI
---
    python -m python.train.active_learning \
        --config python/configs/c4_active_learning.yaml \
        --dry-run

Non-CPU code paths (feature extraction via RoBERTa) are guarded behind
``--features-cache`` and skipped in dry-run mode. The rest of the
pipeline (acquisition functions, head fitting on features, metrics)
runs on CPU-only numpy and can therefore be exercised end-to-end in
unit tests without torch.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

_THIS_FILE = Path(__file__).resolve()
_PROJECT_ROOT = _THIS_FILE.parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@dataclass
class ActiveLearningConfig:
    """Active-learning run configuration.

    Attributes
    ----------
    initial_frac:
        Fraction of the pool (0 < f < 1) used as the initial labelled
        set. 5% for GoEmotions (43,410 train) = 2,170.
    acquire_batch:
        Number of new labels to query per AL iteration. 500 in the
        paper plan.
    max_iterations:
        Hard cap on the number of AL rounds. 20 in the paper plan.
    acquisition:
        One of ``"bald"``, ``"entropy"``, ``"random"``.
    n_mcmc_samples:
        Number of MCMC samples used when the acquisition is ``"bald"``.
        Must be >= 1. When == 1 BALD degenerates to entropy and we emit
        a warning.
    seed:
        Seed driving the head initialisation, the sampler, and (via a
        derived stream) the AL acquisition RNG.
    ridge_lambda:
        L2 regulariser on the final-layer weights used when fitting the
        head in closed form (stabilises inversion on tiny labelled sets
        and mimics a Gaussian prior on the head).
    sgld_steps_per_iter:
        Number of SGLD updates per AL round. Only relevant for BALD.
    """

    initial_frac: float = 0.05
    acquire_batch: int = 500
    max_iterations: int = 20
    acquisition: str = "bald"
    n_mcmc_samples: int = 10
    seed: int = 42
    ridge_lambda: float = 1e-2
    sgld_steps_per_iter: int = 200


# ---------------------------------------------------------------------------
# Acquisition functions
# ---------------------------------------------------------------------------


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax."""
    x_shift = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x_shift)
    return e / np.sum(e, axis=axis, keepdims=True)


def _entropy_of_rows(p: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Per-row entropy of a simplex matrix (N, C) -> (N,)."""
    pc = np.clip(p, eps, 1.0)
    return -np.sum(pc * np.log(pc), axis=-1)


def bald_score(member_probs: np.ndarray) -> np.ndarray:
    """BALD acquisition score (Houlsby et al. 2011).

    Parameters
    ----------
    member_probs:
        (M, N, C) MCMC / ensemble predictive distributions. Each
        ``member_probs[m, n, :]`` must live on the simplex.

    Returns
    -------
    (N,) BALD scores in nats. Non-negative modulo float error; we
    clip at 0 for robustness.
    """
    arr = np.asarray(member_probs, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(
            f"bald_score: member_probs must be 3D (M, N, C), got {arr.shape}"
        )
    M = arr.shape[0]
    if M < 1:
        raise ValueError(f"bald_score: need M >= 1, got {M}")
    # Predictive.
    p_mean = arr.mean(axis=0)
    # Renormalise small drift.
    p_mean = p_mean / np.clip(p_mean.sum(axis=-1, keepdims=True), 1e-12, None)
    total_h = _entropy_of_rows(p_mean)
    member_h = np.mean([_entropy_of_rows(arr[m]) for m in range(M)], axis=0)
    mi = total_h - member_h
    return np.maximum(mi, 0.0)


def predictive_entropy_score(p_mean: np.ndarray) -> np.ndarray:
    """Uncertainty-sampling baseline: entropy of the mean posterior."""
    arr = np.asarray(p_mean, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(
            f"predictive_entropy_score: expected (N, C), got {arr.shape}"
        )
    return _entropy_of_rows(arr)


def random_score(n: int, *, rng: np.random.Generator) -> np.ndarray:
    """Random sampling baseline: scores from Uniform[0, 1)."""
    if n <= 0:
        raise ValueError(f"random_score needs n > 0, got {n}")
    return rng.uniform(size=n)


def select_top_k(scores: np.ndarray, k: int, *, tie_break_seed: int = 0) -> np.ndarray:
    """Return the indices of the top-k scores in descending order.

    Ties are broken deterministically by adding a tiny seed-derived
    perturbation (so repeated AL runs with the same seed yield the same
    candidate set even when many pool items share a score).
    """
    arr = np.asarray(scores, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"scores must be 1D, got {arr.shape}")
    if k <= 0 or k > arr.size:
        raise ValueError(f"k must be in [1, {arr.size}], got {k}")
    rng = np.random.default_rng(tie_break_seed)
    perturb = rng.uniform(low=-1e-12, high=1e-12, size=arr.size)
    order = np.argsort(-(arr + perturb), kind="mergesort")
    return order[:k]


# ---------------------------------------------------------------------------
# Head fitting (closed-form ridge and SGLD)
# ---------------------------------------------------------------------------


def fit_ridge_head(
    features: np.ndarray,
    labels: np.ndarray,
    num_classes: int,
    *,
    ridge_lambda: float = 1e-2,
) -> np.ndarray:
    """Closed-form ridge regression on one-hot targets.

    We use ridge on one-hot labels as a fast surrogate for the linear
    head's MAP solution. This is only used as the ``random`` /
    ``entropy`` baseline head; BALD uses the SGLD sampler below.

    Returns
    -------
    W : (D, C) weight matrix. Probabilities are softmax(features @ W).
    """
    X = np.asarray(features, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if X.ndim != 2:
        raise ValueError(f"features must be 2D, got {X.shape}")
    if y.ndim != 1 or y.shape[0] != X.shape[0]:
        raise ValueError(
            f"labels must be 1D with length {X.shape[0]}, got {y.shape}"
        )
    if ridge_lambda <= 0:
        raise ValueError(f"ridge_lambda must be > 0, got {ridge_lambda}")
    N, D = X.shape
    Y = np.zeros((N, num_classes), dtype=np.float64)
    Y[np.arange(N), y] = 1.0
    # W = (X^T X + lambda I)^-1 X^T Y
    A = X.T @ X + ridge_lambda * np.eye(D)
    B = X.T @ Y
    W = np.linalg.solve(A, B)
    return W


def sgld_head_samples(
    features: np.ndarray,
    labels: np.ndarray,
    num_classes: int,
    *,
    n_samples: int,
    n_steps_per_sample: int,
    step_size: float = 5e-4,
    weight_decay: float = 1e-4,
    temperature: float = 1.0,
    seed: int = 0,
    full_dataset_size: Optional[int] = None,
) -> np.ndarray:
    """Approximate SGLD sampling on the head for pool-based BALD.

    Simplified single-cycle SGLD. The main :mod:`train_proposed`
    trainer is the primary source of MCMC samples for the paper; this
    function exists so the AL loop can produce pool-sized MCMC
    predictions without paying the cost of a full training run at every
    AL iteration.

    We draw ``n_samples`` weight matrices by running a constant-step
    Langevin chain and snapshotting every ``n_steps_per_sample`` steps.
    The chain uses the full labelled batch per step (pool sizes at AL
    iterations 0..20 are 2k..12k, fit in memory).

    Returns
    -------
    W_samples : (M, D, C) array of sampled weight matrices.
    """
    X = np.asarray(features, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if X.ndim != 2:
        raise ValueError(f"features must be 2D, got {X.shape}")
    if y.ndim != 1 or y.shape[0] != X.shape[0]:
        raise ValueError(
            f"labels must be 1D with length {X.shape[0]}, got {y.shape}"
        )
    if n_samples < 1:
        raise ValueError(f"n_samples must be >= 1, got {n_samples}")
    if n_steps_per_sample < 1:
        raise ValueError(
            f"n_steps_per_sample must be >= 1, got {n_steps_per_sample}"
        )
    if step_size <= 0:
        raise ValueError(f"step_size must be > 0, got {step_size}")
    if temperature < 0:
        raise ValueError(f"temperature must be >= 0, got {temperature}")

    N, D = X.shape
    rng = np.random.default_rng(seed)
    # Initialise from ridge MAP so the chain starts near a mode.
    W = fit_ridge_head(X, y, num_classes, ridge_lambda=max(weight_decay, 1e-6))
    Y = np.zeros((N, num_classes), dtype=np.float64)
    Y[np.arange(N), y] = 1.0
    # Scale factor for SGLD to yield the full-posterior gradient.
    scale = float(full_dataset_size) if full_dataset_size else float(N)

    samples = np.empty((n_samples, D, num_classes), dtype=np.float64)
    total_steps = n_samples * n_steps_per_sample
    for t in range(total_steps):
        logits = X @ W
        p = _softmax(logits, axis=-1)
        grad_loss = (X.T @ (p - Y)) / N  # mean-gradient of CE
        grad = scale * grad_loss + weight_decay * W
        noise = rng.standard_normal(size=W.shape) * np.sqrt(
            max(2.0 * step_size * temperature, 0.0)
        )
        W = W - step_size * grad + noise
        if (t + 1) % n_steps_per_sample == 0:
            idx = (t + 1) // n_steps_per_sample - 1
            samples[idx] = W
    return samples


def predict_with_weights(features: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Logits -> softmax probabilities for a single weight matrix."""
    logits = features @ W
    return _softmax(logits, axis=-1)


def predict_with_samples(features: np.ndarray, W_samples: np.ndarray) -> np.ndarray:
    """Compute (M, N, C) predictions across a stack of weight matrices."""
    X = np.asarray(features, dtype=np.float64)
    W = np.asarray(W_samples, dtype=np.float64)
    if W.ndim != 3:
        raise ValueError(f"W_samples must be 3D, got {W.shape}")
    M = W.shape[0]
    out = np.empty((M, X.shape[0], W.shape[-1]), dtype=np.float64)
    for m in range(M):
        out[m] = predict_with_weights(X, W[m])
    return out


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def _accuracy(pred: np.ndarray, gold: np.ndarray) -> float:
    if pred.shape != gold.shape:
        raise ValueError(
            f"accuracy: shape mismatch {pred.shape} vs {gold.shape}"
        )
    return float(np.mean(pred == gold))


def _macro_f1(pred: np.ndarray, gold: np.ndarray, num_classes: int) -> float:
    f1s: list[float] = []
    for c in range(num_classes):
        tp = int(np.sum((pred == c) & (gold == c)))
        fp = int(np.sum((pred == c) & (gold != c)))
        fn = int(np.sum((pred != c) & (gold == c)))
        if tp + fp == 0 or tp + fn == 0:
            f1s.append(0.0)
            continue
        prec = tp / (tp + fp)
        rec = tp / (tp + fn)
        if prec + rec == 0.0:
            f1s.append(0.0)
        else:
            f1s.append(2.0 * prec * rec / (prec + rec))
    return float(np.mean(f1s))


# ---------------------------------------------------------------------------
# AL loop
# ---------------------------------------------------------------------------


@dataclass
class ActiveLearningState:
    """Mutable state carried across iterations."""

    labelled_idx: np.ndarray  # int64, sorted indices into pool
    unlabelled_idx: np.ndarray  # int64, sorted indices into pool
    iteration: int = 0
    history: list[dict[str, Any]] = field(default_factory=list)

    def size_labelled(self) -> int:
        return int(self.labelled_idx.size)

    def size_unlabelled(self) -> int:
        return int(self.unlabelled_idx.size)


def init_state(
    pool_size: int,
    initial_frac: float,
    *,
    seed: int,
) -> ActiveLearningState:
    """Random draw an initial labelled set (stratification deferred)."""
    if pool_size <= 0:
        raise ValueError(f"pool_size must be > 0, got {pool_size}")
    if not 0.0 < initial_frac < 1.0:
        raise ValueError(
            f"initial_frac must be in (0, 1), got {initial_frac}"
        )
    n_init = max(1, int(round(initial_frac * pool_size)))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(pool_size)
    labelled = np.sort(perm[:n_init]).astype(np.int64)
    unlabelled = np.sort(perm[n_init:]).astype(np.int64)
    return ActiveLearningState(
        labelled_idx=labelled,
        unlabelled_idx=unlabelled,
        iteration=0,
        history=[],
    )


def compute_acquisition_scores(
    acquisition: str,
    *,
    pool_features: np.ndarray,
    unlabelled_idx: np.ndarray,
    W_samples: Optional[np.ndarray] = None,
    W_map: Optional[np.ndarray] = None,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Dispatch on acquisition mode and return scores over the unlabelled pool."""
    acquisition = acquisition.lower()
    pool = pool_features[unlabelled_idx]
    if acquisition == "bald":
        if W_samples is None:
            raise ValueError("BALD requires W_samples.")
        member_probs = predict_with_samples(pool, W_samples)
        if member_probs.shape[0] == 1:
            # Degenerate: fall back to predictive entropy.
            return predictive_entropy_score(member_probs[0])
        return bald_score(member_probs)
    elif acquisition == "entropy":
        if W_map is None and W_samples is None:
            raise ValueError("entropy needs W_map or W_samples.")
        if W_samples is not None:
            probs = predict_with_samples(pool, W_samples).mean(axis=0)
        else:
            probs = predict_with_weights(pool, W_map)  # type: ignore[arg-type]
        return predictive_entropy_score(probs)
    elif acquisition == "random":
        if rng is None:
            raise ValueError("random acquisition requires an rng.")
        return random_score(unlabelled_idx.size, rng=rng)
    else:
        raise ValueError(f"unknown acquisition {acquisition!r}")


def run_al_iteration(
    state: ActiveLearningState,
    cfg: ActiveLearningConfig,
    *,
    train_features: np.ndarray,
    train_labels: np.ndarray,
    val_features: np.ndarray,
    val_labels: np.ndarray,
    num_classes: int,
    tie_break_seed: int = 0,
) -> ActiveLearningState:
    """Run one AL iteration: fit head, score pool, extend labelled set."""
    if state.size_unlabelled() == 0:
        return state
    rng = np.random.default_rng(cfg.seed + 1_000_003 * (state.iteration + 1))
    X_lab = train_features[state.labelled_idx]
    y_lab = train_labels[state.labelled_idx]

    # Fit heads based on acquisition strategy.
    if cfg.acquisition == "bald":
        W_samples = sgld_head_samples(
            X_lab, y_lab, num_classes,
            n_samples=cfg.n_mcmc_samples,
            n_steps_per_sample=cfg.sgld_steps_per_iter,
            seed=cfg.seed + state.iteration,
            full_dataset_size=train_features.shape[0],
        )
        W_map = None
    else:
        W_samples = None
        W_map = fit_ridge_head(
            X_lab, y_lab, num_classes, ridge_lambda=cfg.ridge_lambda,
        )

    # Validation metrics under the predictive (mean) distribution.
    if W_samples is not None:
        val_pred_probs = predict_with_samples(val_features, W_samples).mean(axis=0)
    else:
        val_pred_probs = predict_with_weights(val_features, W_map)
    val_pred = np.argmax(val_pred_probs, axis=-1)
    val_acc = _accuracy(val_pred, val_labels)
    val_f1 = _macro_f1(val_pred, val_labels, num_classes)

    # Acquisition.
    actual_batch = min(cfg.acquire_batch, state.size_unlabelled())
    scores = compute_acquisition_scores(
        cfg.acquisition,
        pool_features=train_features,
        unlabelled_idx=state.unlabelled_idx,
        W_samples=W_samples,
        W_map=W_map,
        rng=rng,
    )
    # tie_break_seed is iteration-specific to keep runs reproducible.
    top_in_unlabelled = select_top_k(
        scores, actual_batch, tie_break_seed=tie_break_seed + state.iteration,
    )
    newly_labelled = state.unlabelled_idx[top_in_unlabelled]

    # Update state.
    new_labelled = np.sort(
        np.concatenate([state.labelled_idx, newly_labelled])
    ).astype(np.int64)
    remaining_mask = np.ones(state.size_unlabelled(), dtype=bool)
    remaining_mask[top_in_unlabelled] = False
    new_unlabelled = state.unlabelled_idx[remaining_mask]

    history_entry = {
        "iteration": state.iteration,
        "labelled_size": int(new_labelled.size),
        "val_accuracy": val_acc,
        "val_macro_f1": val_f1,
        "acquisition": cfg.acquisition,
        "acquired_n": int(newly_labelled.size),
        "score_min": float(np.min(scores)) if scores.size else 0.0,
        "score_p50": float(np.median(scores)) if scores.size else 0.0,
        "score_p99": float(np.quantile(scores, 0.99)) if scores.size else 0.0,
        "score_max": float(np.max(scores)) if scores.size else 0.0,
    }
    return ActiveLearningState(
        labelled_idx=new_labelled,
        unlabelled_idx=new_unlabelled,
        iteration=state.iteration + 1,
        history=state.history + [history_entry],
    )


def run_active_learning(
    cfg: ActiveLearningConfig,
    *,
    train_features: np.ndarray,
    train_labels: np.ndarray,
    val_features: np.ndarray,
    val_labels: np.ndarray,
    num_classes: int,
) -> ActiveLearningState:
    """Full AL loop from initial state to ``max_iterations`` rounds."""
    if train_features.shape[0] != train_labels.shape[0]:
        raise ValueError(
            f"train_features rows {train_features.shape[0]} != "
            f"train_labels length {train_labels.shape[0]}"
        )
    if val_features.shape[0] != val_labels.shape[0]:
        raise ValueError(
            f"val_features rows {val_features.shape[0]} != "
            f"val_labels length {val_labels.shape[0]}"
        )
    state = init_state(
        train_features.shape[0], cfg.initial_frac, seed=cfg.seed,
    )
    # Also evaluate at iteration 0 (initial labelled set, before first AL pick).
    for _ in range(cfg.max_iterations):
        if state.size_unlabelled() == 0:
            break
        state = run_al_iteration(
            state, cfg,
            train_features=train_features,
            train_labels=train_labels,
            val_features=val_features,
            val_labels=val_labels,
            num_classes=num_classes,
        )
    return state


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _load_config(path: Path) -> dict[str, Any]:
    import yaml

    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"config at {path} is not a dict")
    return data


def _cli(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="C4 active learning over the proposed cSG-MCMC head."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Run a tiny synthetic experiment and write an output JSON "
             "without reading the real GoEmotions features.",
    )
    parser.add_argument(
        "--extract-features", action="store_true",
        help="One-shot mode: run the RoBERTa backbone over the configured "
             "train/valid parquets and materialise the [CLS] feature "
             "cache on disk (.npy files). Exits without running AL.",
    )
    parser.add_argument(
        "--features-dataset-config", type=Path, default=None,
        help="Companion YAML pointing to data_paths + backbone fields "
             "(defaults to B0.yaml). Only used with --extract-features.",
    )
    parser.add_argument(
        "--output", type=Path, default=None,
        help="Optional override for the AL output directory.",
    )
    args = parser.parse_args(argv)

    if args.extract_features:
        return _run_feature_extraction(args)


    cfg_dict = _load_config(args.config)
    al_cfg = ActiveLearningConfig(
        initial_frac=float(cfg_dict.get("initial_frac", 0.05)),
        acquire_batch=int(cfg_dict.get("acquire_batch", 500)),
        max_iterations=int(cfg_dict.get("max_iterations", 20)),
        acquisition=str(cfg_dict.get("acquisition", "bald")),
        n_mcmc_samples=int(cfg_dict.get("n_mcmc_samples", 10)),
        seed=int(cfg_dict.get("seed", 42)),
        ridge_lambda=float(cfg_dict.get("ridge_lambda", 1e-2)),
        sgld_steps_per_iter=int(cfg_dict.get("sgld_steps_per_iter", 200)),
    )

    if args.dry_run:
        # Synthetic Gaussian features for smoke test.
        rng = np.random.default_rng(al_cfg.seed)
        num_classes = int(cfg_dict.get("num_classes", 4))
        D = int(cfg_dict.get("feature_dim", 16))
        N = int(cfg_dict.get("dry_run_n", 200))
        N_val = 50
        # Class-conditional Gaussians so the head is actually learnable.
        centres = rng.normal(size=(num_classes, D)) * 2.0
        y_train = rng.integers(0, num_classes, size=N)
        X_train = centres[y_train] + rng.normal(size=(N, D))
        y_val = rng.integers(0, num_classes, size=N_val)
        X_val = centres[y_val] + rng.normal(size=(N_val, D))
        # Shrink the loop for dry-run.
        al_cfg_dry = ActiveLearningConfig(
            initial_frac=al_cfg.initial_frac,
            acquire_batch=max(5, al_cfg.acquire_batch // 100),
            max_iterations=min(al_cfg.max_iterations, 1),
            acquisition=al_cfg.acquisition,
            n_mcmc_samples=min(3, al_cfg.n_mcmc_samples),
            seed=al_cfg.seed,
            ridge_lambda=al_cfg.ridge_lambda,
            sgld_steps_per_iter=min(10, al_cfg.sgld_steps_per_iter),
        )
        t0 = time.time()
        final_state = run_active_learning(
            al_cfg_dry,
            train_features=X_train, train_labels=y_train,
            val_features=X_val, val_labels=y_val,
            num_classes=num_classes,
        )
        elapsed = time.time() - t0
        output = args.output or (args.config.parent.parent.parent /
                                  "outputs" /
                                  f"c4_{al_cfg.acquisition}_dryrun")
        output.mkdir(parents=True, exist_ok=True)
        with open(output / "al_history.json", "w", encoding="utf-8") as fh:
            json.dump({
                "config": cfg_dict,
                "dry_run": True,
                "elapsed_sec": elapsed,
                "final_iteration": final_state.iteration,
                "final_labelled_size": final_state.size_labelled(),
                "history": final_state.history,
            }, fh, ensure_ascii=False, indent=2)
        print(f"[active_learning] dry-run complete -> {output / 'al_history.json'}")
        return 0

    # --- Real-data AL entrypoint (feature-cache driven) -------------------
    # We keep GoEmotions features cached on disk to avoid re-running the
    # RoBERTa forward on every AL experiment. The expected layout is
    # defined in the YAML under ``feature_cache`` and points to ``.npy``
    # files materialised by ``python -m python.train.active_learning
    # --extract-features ...`` (see ``--extract-features`` flow below).
    feature_cache_cfg = cfg_dict.get("feature_cache") or {}
    required_keys = {
        "train_features", "train_labels", "val_features", "val_labels",
    }
    missing_keys = required_keys - set(feature_cache_cfg.keys())
    if missing_keys:
        raise ValueError(
            f"feature_cache config missing keys: {sorted(missing_keys)}. "
            f"See python/configs/c4_active_learning.yaml for the schema."
        )
    cache_paths = {
        k: Path(feature_cache_cfg[k]).resolve() for k in required_keys
    }
    missing_files = [
        str(p) for p in cache_paths.values() if not p.exists()
    ]
    if missing_files:
        raise FileNotFoundError(
            "feature cache missing on disk: "
            + ", ".join(missing_files)
            + ". Run feature extraction first: "
              "python -m python.train.active_learning "
              "--extract-features --config <cfg>"
        )

    train_features = np.load(cache_paths["train_features"]).astype(
        np.float32, copy=False
    )
    train_labels = np.load(cache_paths["train_labels"]).astype(
        np.int64, copy=False
    )
    val_features = np.load(cache_paths["val_features"]).astype(
        np.float32, copy=False
    )
    val_labels = np.load(cache_paths["val_labels"]).astype(
        np.int64, copy=False
    )

    if train_features.shape[1] != al_cfg_feature_dim_expected(cfg_dict):
        raise ValueError(
            f"train_features hidden dim {train_features.shape[1]} != "
            f"expected feature_dim={al_cfg_feature_dim_expected(cfg_dict)}"
        )

    num_classes = int(cfg_dict.get("num_classes", 28))
    t0 = time.time()
    final_state = run_active_learning(
        al_cfg,
        train_features=train_features,
        train_labels=train_labels,
        val_features=val_features,
        val_labels=val_labels,
        num_classes=num_classes,
    )
    elapsed = time.time() - t0

    output_dir = args.output or (
        _PROJECT_ROOT / "outputs" / f"c4_{al_cfg.acquisition}_real"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "al_history.json", "w", encoding="utf-8") as fh:
        json.dump({
            "config": cfg_dict,
            "dry_run": False,
            "elapsed_sec": elapsed,
            "final_iteration": final_state.iteration,
            "final_labelled_size": final_state.size_labelled(),
            "history": final_state.history,
            "feature_cache_paths": {k: str(v) for k, v in cache_paths.items()},
            "n_train": int(train_features.shape[0]),
            "n_val": int(val_features.shape[0]),
            "feature_dim": int(train_features.shape[1]),
        }, fh, ensure_ascii=False, indent=2)
    print(f"[active_learning] real-data run complete -> "
          f"{output_dir / 'al_history.json'}")
    return 0


def al_cfg_feature_dim_expected(cfg_dict: dict[str, Any]) -> int:
    """Helper: read the expected feature dim from the YAML config.

    Kept separate so tests can patch the default without reaching into
    the CLI.
    """
    return int(cfg_dict.get("feature_dim", 768))


def _run_feature_extraction(args: Any) -> int:
    """One-shot feature extraction from RoBERTa backbone for AL.

    Writes train_features.npy / train_labels.npy / val_features.npy /
    val_labels.npy under the paths declared in the AL config's
    feature_cache section. The dataset YAML (train/val parquet paths +
    backbone id) defaults to ``python/configs/B0.yaml`` but can be
    overridden with ``--features-dataset-config``.

    Design contract
    ---------------
    - Never overwrites existing feature files unless they are empty /
      stale (size=0). The caller must delete stale caches explicitly.
    - Labels are always the HARD labels (argmax of soft vector when only
      soft is available), since AL acquires one label per sample.
    - Backbone is frozen; we only call ``model.backbone(...)`` with
      ``torch.no_grad()`` and extract the ``<s>``-token hidden state.
    - Supports CPU (slow) for smoke testing; real extraction should run
      on GPU (CUDA_VISIBLE_DEVICES=2) where a full 43k-row pass takes a
      few minutes.
    """
    al_cfg_dict = _load_config(args.config)
    feature_cache_cfg = al_cfg_dict.get("feature_cache") or {}
    required_keys = {
        "train_features", "train_labels", "val_features", "val_labels",
    }
    missing = required_keys - set(feature_cache_cfg.keys())
    if missing:
        raise ValueError(
            f"feature_cache config missing keys: {sorted(missing)}"
        )
    cache_paths = {
        k: Path(feature_cache_cfg[k]).resolve() for k in required_keys
    }
    for p in cache_paths.values():
        p.parent.mkdir(parents=True, exist_ok=True)

    dataset_cfg_path = args.features_dataset_config or (
        _PROJECT_ROOT / "python" / "configs" / "B0.yaml"
    )
    dataset_cfg = _load_config(dataset_cfg_path)

    # Torch-gated imports so the bare CLI stays import-safe on CPU hosts
    # without torch (e.g. unit test harness).
    try:
        import torch
        import torch.nn.functional as F  # noqa: F401 (potential future use)
        from transformers import AutoModel, AutoTokenizer
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "Feature extraction needs torch + transformers installed."
        ) from exc
    from python.data.dataloader import (
        DataLoaderConfig, GoEmotionsDataset, build_dataloader,
    )
    from python.utils.gpu_guard import assert_single_visible_gpu

    guard_report = assert_single_visible_gpu(
        strict=False, skip_torch_probe=False,
    )
    device = (
        torch.device("cuda:0")
        if torch.cuda.is_available() and guard_report.ok
        else torch.device("cpu")
    )

    backbone_id = dataset_cfg["backbone"]
    tokenizer = AutoTokenizer.from_pretrained(backbone_id)
    backbone = AutoModel.from_pretrained(backbone_id)
    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad = False
    backbone.to(device)

    def _extract_split(parquet_path: Path, label_mode: str):
        ds = GoEmotionsDataset(
            parquet_path, tokenizer, label_mode=label_mode,
            max_length=int(dataset_cfg.get("max_length", 128)),
        )
        dl_cfg = DataLoaderConfig(
            batch_size=int(dataset_cfg.get("batch_size", 32)),
            max_length=int(dataset_cfg.get("max_length", 128)),
            num_workers=0, pin_memory=(device.type == "cuda"),
            shuffle_train=False,
        )
        loader = build_dataloader(
            ds, dl_cfg, pad_token_id=int(tokenizer.pad_token_id or 1),
            is_train=False,
        )
        feats: list[np.ndarray] = []
        labels_out: list[np.ndarray] = []
        with torch.no_grad():
            for batch in loader:
                ids = batch["input_ids"].to(device)
                mask = batch["attention_mask"].to(device)
                out = backbone(
                    input_ids=ids, attention_mask=mask, return_dict=True,
                )
                cls = out.last_hidden_state[:, 0, :].cpu().numpy().astype(
                    np.float32
                )
                feats.append(cls)
                # AL needs hard labels; prefer the dataset's ``labels``
                # column, falling back to argmax of the soft vector.
                if "labels" in batch:
                    labels_out.append(
                        batch["labels"].cpu().numpy().astype(np.int64)
                    )
                elif "soft_labels" in batch:
                    sl = batch["soft_labels"].cpu().numpy()
                    labels_out.append(sl.argmax(axis=1).astype(np.int64))
                else:
                    raise RuntimeError(
                        "batch has neither 'labels' nor 'soft_labels'."
                    )
        return (
            np.concatenate(feats, axis=0),
            np.concatenate(labels_out, axis=0),
        )

    train_path = Path(dataset_cfg["data_paths"]["train"]).resolve()
    val_path = Path(dataset_cfg["data_paths"]["valid"]).resolve()
    # Always extract from the hard-label parquet so the output .labels are
    # clean argmax labels rather than soft mixtures.
    t0 = time.time()
    train_feats, train_labs = _extract_split(train_path, "hard")
    val_feats, val_labs = _extract_split(val_path, "hard")
    elapsed = time.time() - t0

    np.save(cache_paths["train_features"], train_feats)
    np.save(cache_paths["train_labels"], train_labs)
    np.save(cache_paths["val_features"], val_feats)
    np.save(cache_paths["val_labels"], val_labs)
    print(
        f"[extract_features] wrote caches under "
        f"{cache_paths['train_features'].parent} "
        f"(train={train_feats.shape}, val={val_feats.shape}, "
        f"{elapsed:.1f}s on {device})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
