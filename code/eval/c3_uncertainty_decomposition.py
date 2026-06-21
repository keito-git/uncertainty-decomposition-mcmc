"""
c3_uncertainty_decomposition.py - C3 uncertainty decomposition analysis.

Released alongside the paper "Uncertainty Decomposition via Cyclical SG-MCMC and Soft-label Learning for Subjective NLP" (arXiv:2605.24773).

Purpose
-------
Evaluation module C3 performs the aleatoric / epistemic decomposition
of predictive uncertainty and relates it to GoEmotions' per-category
annotator ambiguity.

Given per-sample member predictive distributions ``member_probs`` of
shape ``(M, N, C)`` (where M is the ensemble / MCMC sample count), we
compute:

- Total predictive entropy   H[mean_p]                            (N,)
- Aleatoric (data uncertainty) E_m[H[p_m]]                         (N,)
- Epistemic (model uncertainty) I = H[mean_p] - E_m[H[p_m]]        (N,)

the acceptance heuristic is ``rho > 0.3`` between the
per-sample epistemic component and a proxy for annotator ambiguity.
When the target column is the soft label ``q`` we use its entropy
``H[q]`` as the ambiguity proxy; when the dataset exposes a direct
ambiguity score we accept that as well.

CLI
---
    python -m python.eval.c3_uncertainty_decomposition \
        --member-probs outputs/proposed_hard_v0/member_probs.npz \
        --soft-targets data/processed/P1-1/goemotions_test_soft.parquet \
        --output       outputs/proposed_hard_v0/c3_uncertainty.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

_THIS_FILE = Path(__file__).resolve()
_PROJECT_ROOT = _THIS_FILE.parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# pylint: disable=wrong-import-position
from python.eval.metrics import _as_2d_probs  # noqa: E402
from python.data.build_goemotions import GOEMOTIONS_LABELS_28  # noqa: E402


# ---------------------------------------------------------------------------
# Entropy helpers
# ---------------------------------------------------------------------------


def _entropy(p: np.ndarray, *, eps: float = 1e-12) -> np.ndarray:
    """Per-row entropy of a simplex array."""
    pc = np.clip(p, eps, 1.0)
    return -np.sum(pc * np.log(pc), axis=1)


def decompose_uncertainty(
    member_probs: np.ndarray,
) -> dict[str, np.ndarray]:
    """Split predictive entropy into aleatoric and epistemic parts.

    Parameters
    ----------
    member_probs:
        ``(M, N, C)`` float array. Each ``member_probs[m, n, :]`` must
        be a row in the simplex.

    Returns
    -------
    dict with three (N,) arrays: ``total``, ``aleatoric``,
    ``epistemic``. Epistemic is clipped at 0 to absorb float error.
    """
    arr = np.asarray(member_probs, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(
            f"member_probs must be 3D (M, N, C), got shape {arr.shape}"
        )
    M, N, C = arr.shape
    if M < 1:
        raise ValueError(f"need at least 1 sample, got M={M}")
    # Validate each slice is a simplex (delegate to _as_2d_probs).
    for m in range(M):
        _as_2d_probs(arr[m], f"member_probs[{m}]")
    mean_p = arr.mean(axis=0)
    # Renormalise tiny float drift.
    mean_p = mean_p / mean_p.sum(axis=1, keepdims=True)
    total = _entropy(mean_p)
    member_ents = np.stack([_entropy(arr[m]) for m in range(M)], axis=0)
    aleatoric = member_ents.mean(axis=0)
    epistemic = np.maximum(total - aleatoric, 0.0)
    return {
        "total": total,
        "aleatoric": aleatoric,
        "epistemic": epistemic,
    }


# ---------------------------------------------------------------------------
# Correlation helpers
# ---------------------------------------------------------------------------


def spearman_rho(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman rank correlation.

    Implementation: rank x and y (average-ranks for ties), then compute
    the Pearson correlation of the ranks. Returns 0.0 when either
    vector is constant (zero denominator).
    """
    xr = _rankdata(x)
    yr = _rankdata(y)
    xm = xr - xr.mean()
    ym = yr - yr.mean()
    denom = math.sqrt(float((xm ** 2).sum()) * float((ym ** 2).sum()))
    if denom == 0.0:
        return 0.0
    return float((xm * ym).sum() / denom)


def _rankdata(x: np.ndarray) -> np.ndarray:
    """Average-rank utility (scipy.stats.rankdata equivalent)."""
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and x[order[j + 1]] == x[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        ranks[order[i:j + 1]] = avg
        i = j + 1
    return ranks


def pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    """Pearson r with safe zero-variance handling."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    xm = x - x.mean()
    ym = y - y.mean()
    denom = math.sqrt(float((xm ** 2).sum()) * float((ym ** 2).sum()))
    if denom == 0.0:
        return 0.0
    return float((xm * ym).sum() / denom)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def uncertainty_report(
    member_probs: np.ndarray,
    *,
    ambiguity: Optional[np.ndarray] = None,
    soft_targets: Optional[np.ndarray] = None,
    per_sample: bool = False,
    rho_threshold: float = 0.3,
) -> dict[str, object]:
    """One-stop C3 bundle.

    Ambiguity proxy choice:
    - If ``ambiguity`` is given, use it directly.
    - Else if ``soft_targets`` is given, use H[q] as the ambiguity
      proxy (standard operational definition on GoEmotions).
    - Else, skip correlation and report ``None``.
    """
    parts = decompose_uncertainty(member_probs)
    if ambiguity is None and soft_targets is not None:
        ambiguity = _entropy(_as_2d_probs(soft_targets, "soft_targets"))

    out: dict[str, object] = {
        "n_samples": int(parts["total"].shape[0]),
        "n_members": int(np.asarray(member_probs).shape[0]),
        "total_mean": float(parts["total"].mean()),
        "aleatoric_mean": float(parts["aleatoric"].mean()),
        "epistemic_mean": float(parts["epistemic"].mean()),
    }

    if ambiguity is not None:
        amb = np.asarray(ambiguity, dtype=np.float64)
        if amb.shape != parts["total"].shape:
            raise ValueError(
                f"ambiguity shape {amb.shape} does not match total shape "
                f"{parts['total'].shape}"
            )
        rho_total = spearman_rho(parts["total"], amb)
        rho_alea = spearman_rho(parts["aleatoric"], amb)
        rho_epis = spearman_rho(parts["epistemic"], amb)
        r_total = pearson_r(parts["total"], amb)
        r_alea = pearson_r(parts["aleatoric"], amb)
        r_epis = pearson_r(parts["epistemic"], amb)
        out["correlation"] = {
            "spearman_total": rho_total,
            "spearman_aleatoric": rho_alea,
            "spearman_epistemic": rho_epis,
            "pearson_total": r_total,
            "pearson_aleatoric": r_alea,
            "pearson_epistemic": r_epis,
            "threshold": rho_threshold,
            "passes_fallback": bool(abs(rho_alea) > rho_threshold),
        }

    if per_sample:
        out["per_sample"] = {
            "total": parts["total"].tolist(),
            "aleatoric": parts["aleatoric"].tolist(),
            "epistemic": parts["epistemic"].tolist(),
        }

    return out


# ---------------------------------------------------------------------------
# Per-category aggregation (the C3-S1 primary indicator)
# ---------------------------------------------------------------------------


def per_category_uncertainty(
    parts: dict[str, np.ndarray],
    category_ids: np.ndarray,
    *,
    num_categories: int,
) -> dict[str, np.ndarray]:
    """Mean total / aleatoric / epistemic per target category.

    Parameters
    ----------
    parts:
        Output of :func:`decompose_uncertainty` (dict with ``total``,
        ``aleatoric``, ``epistemic`` 1D arrays of length N).
    category_ids:
        ``(N,)`` int array mapping each sample to one of the ``K`` target
        categories. For GoEmotions we pass the hard label (argmax of the
        soft label) so each sample is grouped under its modal category.
    num_categories:
        Total number of categories ``K``. Categories absent from
        ``category_ids`` receive NaN.

    Returns
    -------
    Dict with four ``(K,)`` arrays: ``total``, ``aleatoric``,
    ``epistemic``, ``count`` (integer). Means of empty categories are NaN
    so downstream correlation code can filter them explicitly.
    """
    ids = np.asarray(category_ids, dtype=np.int64)
    if ids.ndim != 1:
        raise ValueError(
            f"category_ids must be 1D, got shape {ids.shape}"
        )
    if num_categories < 1:
        raise ValueError(f"num_categories must be >=1, got {num_categories}")
    if ids.size != parts["total"].shape[0]:
        raise ValueError(
            f"category_ids length {ids.size} does not match per-sample "
            f"array length {parts['total'].shape[0]}"
        )
    if ids.size > 0 and (ids.min() < 0 or ids.max() >= num_categories):
        raise ValueError(
            f"category_ids values must be in [0,{num_categories - 1}], "
            f"got min={ids.min()} max={ids.max()}"
        )

    K = int(num_categories)
    totals = np.full(K, np.nan, dtype=np.float64)
    aleatorics = np.full(K, np.nan, dtype=np.float64)
    epistemics = np.full(K, np.nan, dtype=np.float64)
    counts = np.zeros(K, dtype=np.int64)
    for k in range(K):
        mask = ids == k
        n = int(mask.sum())
        counts[k] = n
        if n == 0:
            continue
        totals[k] = float(parts["total"][mask].mean())
        aleatorics[k] = float(parts["aleatoric"][mask].mean())
        epistemics[k] = float(parts["epistemic"][mask].mean())
    return {
        "total": totals,
        "aleatoric": aleatorics,
        "epistemic": epistemics,
        "count": counts,
    }


def category_rho_report(
    member_probs: np.ndarray,
    category_ids: np.ndarray,
    disagreement: np.ndarray,
    *,
    category_names: Optional[Sequence[str]] = None,
    rho_threshold: float = 0.3,
    min_count: int = 1,
) -> dict[str, object]:
    """Category-level correlation between per-category aleatoric and
    annotator disagreement.

    Implements the C3-S1 primary indicator: for each of the K (=28 for
    GoEmotions) categories we compute the mean per-sample uncertainty
    components and correlate the resulting K-vector against the external
    annotator-disagreement rate.

    Categories with fewer than ``min_count`` samples are dropped before
    ranking. When ``min_count`` filters out every category the report
    records the fact but still returns ``rho=0.0`` so downstream code
    does not crash.

    Parameters
    ----------
    member_probs:
        ``(M, N, C)`` MCMC / ensemble predictive distributions.
    category_ids:
        ``(N,)`` int array mapping each sample to a category.
    disagreement:
        ``(K,)`` float array of annotator-disagreement rates, ordered
        identically to the category indices.
    category_names:
        Optional ``(K,)`` list of human-readable labels for logging.
    rho_threshold:
         acceptance threshold. Default 0.3 (fallback level).
    min_count:
        Categories with fewer than this many samples are dropped from
        the correlation. Default 1 (include everything observed).
    """
    parts = decompose_uncertainty(member_probs)
    K = int(np.asarray(disagreement).shape[0])
    per_cat = per_category_uncertainty(
        parts, category_ids, num_categories=K,
    )
    dis = np.asarray(disagreement, dtype=np.float64)
    if dis.ndim != 1 or dis.shape[0] != K:
        raise ValueError(
            f"disagreement must be 1D of length K; got shape "
            f"{np.asarray(disagreement).shape}"
        )
    if category_names is not None and len(category_names) != K:
        raise ValueError(
            f"category_names length {len(category_names)} differs from K={K}"
        )

    keep = (per_cat["count"] >= min_count) & np.isfinite(per_cat["aleatoric"])
    kept = int(keep.sum())
    out: dict[str, object] = {
        "num_categories": K,
        "num_categories_used": kept,
        "min_count": min_count,
        "rho_threshold": rho_threshold,
        "per_category": {
            "count": per_cat["count"].tolist(),
            "total_mean": per_cat["total"].tolist(),
            "aleatoric_mean": per_cat["aleatoric"].tolist(),
            "epistemic_mean": per_cat["epistemic"].tolist(),
            "disagreement": dis.tolist(),
        },
    }
    if category_names is not None:
        out["per_category"]["name"] = list(category_names)

    if kept < 2:
        # Cannot rank with fewer than 2 observations.
        out["correlation"] = {
            "spearman_aleatoric": 0.0,
            "spearman_epistemic": 0.0,
            "spearman_total": 0.0,
            "pearson_aleatoric": 0.0,
            "pearson_epistemic": 0.0,
            "pearson_total": 0.0,
            "passes_fallback": False,
            "note": "insufficient categories after filtering",
        }
        return out

    alea_k = per_cat["aleatoric"][keep]
    epis_k = per_cat["epistemic"][keep]
    tot_k = per_cat["total"][keep]
    dis_k = dis[keep]
    rho_alea = spearman_rho(alea_k, dis_k)
    rho_epis = spearman_rho(epis_k, dis_k)
    rho_tot = spearman_rho(tot_k, dis_k)
    r_alea = pearson_r(alea_k, dis_k)
    r_epis = pearson_r(epis_k, dis_k)
    r_tot = pearson_r(tot_k, dis_k)
    out["correlation"] = {
        "spearman_aleatoric": rho_alea,
        "spearman_epistemic": rho_epis,
        "spearman_total": rho_tot,
        "pearson_aleatoric": r_alea,
        "pearson_epistemic": r_epis,
        "pearson_total": r_tot,
        "passes_fallback": bool(abs(rho_alea) > rho_threshold),
    }
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _load_soft_targets(path: Path) -> np.ndarray:
    import pandas as pd

    df = pd.read_parquet(path)
    if "soft_label" not in df.columns:
        raise ValueError(
            f"parquet at {path} has no 'soft_label' column; cannot build "
            f"ambiguity proxy for C3."
        )
    soft = np.stack(
        [np.asarray(r, dtype=np.float64) for r in df["soft_label"].to_numpy()],
        axis=0,
    )
    return soft


def _load_hard_targets(path: Path) -> np.ndarray:
    """Load the hard-label column from a parquet (either ``hard_label`` or
    derive ``argmax(soft_label)`` when only the soft version is present).
    """
    import pandas as pd

    df = pd.read_parquet(path)
    if "hard_label" in df.columns:
        return np.asarray(df["hard_label"].to_numpy(), dtype=np.int64)
    if "label" in df.columns:
        return np.asarray(df["label"].to_numpy(), dtype=np.int64)
    if "soft_label" in df.columns:
        soft = np.stack(
            [np.asarray(r, dtype=np.float64) for r in df["soft_label"].to_numpy()],
            axis=0,
        )
        return soft.argmax(axis=1).astype(np.int64)
    raise ValueError(
        f"parquet at {path} has neither 'hard_label', 'label', nor "
        f"'soft_label'; cannot derive category ids for C3."
    )


def _load_disagreement_csv(
    path: Path,
    *,
    label_order: Sequence[str] = GOEMOTIONS_LABELS_28,
    value_column: str = "disagreement_rate",
    name_column: str = "emotion",
) -> np.ndarray:
    """Load per-category disagreement rates aligned to ``label_order``.

    The CSV is expected to contain one row per emotion and columns
    ``emotion`` and ``disagreement_rate`` (as produced by
    ``python/analyze_goemotions_annotations.py``). We reorder rows to
    match the official 28-label order. Missing rows raise ValueError.
    """
    import pandas as pd

    df = pd.read_csv(path)
    missing_cols = [c for c in (name_column, value_column) if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"disagreement CSV at {path} missing required column(s): "
            f"{missing_cols}; got {list(df.columns)}"
        )
    rate_by_name = {str(r[name_column]).strip(): float(r[value_column])
                    for _, r in df.iterrows()}
    missing = [n for n in label_order if n not in rate_by_name]
    if missing:
        raise ValueError(
            f"disagreement CSV missing rows for categories: {missing}"
        )
    return np.asarray(
        [rate_by_name[name] for name in label_order], dtype=np.float64
    )


def _cli(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="C3 uncertainty decomposition.")
    parser.add_argument(
        "--member-probs", type=Path, required=True,
        help="Path to .npz with 'member_probs' field of shape (M, N, C).",
    )
    parser.add_argument(
        "--soft-targets", type=Path, default=None,
        help="Optional parquet with 'soft_label' column for H[q] ambiguity.",
    )
    parser.add_argument(
        "--ambiguity", type=Path, default=None,
        help="Optional .npy 1D array of ambiguity scores (overrides H[q]).",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Path to write JSON report.",
    )
    parser.add_argument(
        "--rho-threshold", type=float, default=0.3,
        help="Fallback acceptance threshold for |rho| (Author default 0.3).",
    )
    parser.add_argument(
        "--include-per-sample", action="store_true",
        help="Include per-sample decomposition arrays in the JSON.",
    )
    parser.add_argument(
        "--hard-targets", type=Path, default=None,
        help="Optional parquet with 'hard_label' / 'label' / 'soft_label' "
             "to compute per-category (28-vector) aleatoric-disagreement "
             "correlation. Pairs with --disagreement-csv.",
    )
    parser.add_argument(
        "--disagreement-csv", type=Path, default=None,
        help="CSV with 'emotion' and 'disagreement_rate' columns "
             "(per_emotion_disagreement.csv).",
    )
    parser.add_argument(
        "--min-category-count", type=int, default=1,
        help="Drop categories with fewer samples from the per-category rho.",
    )
    args = parser.parse_args(argv)

    payload = np.load(args.member_probs, allow_pickle=False)
    # Accept either 'member_probs' (legacy) or 'probs' (dump_predictions.py).
    if "member_probs" in payload.files:
        member_probs = payload["member_probs"].astype(np.float64)
    elif "probs" in payload.files:
        member_probs = payload["probs"].astype(np.float64)
    else:
        raise ValueError(
            f"member-probs npz must contain 'member_probs' or 'probs', got "
            f"{payload.files!r}"
        )

    ambiguity: Optional[np.ndarray] = None
    if args.ambiguity is not None:
        ambiguity = np.load(args.ambiguity).astype(np.float64)
    soft: Optional[np.ndarray] = None
    if args.soft_targets is not None:
        soft = _load_soft_targets(args.soft_targets)

    report = uncertainty_report(
        member_probs,
        ambiguity=ambiguity,
        soft_targets=soft,
        per_sample=args.include_per_sample,
        rho_threshold=args.rho_threshold,
    )

    # Optional per-category (C3-S1 primary) extension.
    if args.hard_targets is not None and args.disagreement_csv is not None:
        hard = _load_hard_targets(args.hard_targets)
        dis = _load_disagreement_csv(args.disagreement_csv)
        cat_report = category_rho_report(
            member_probs,
            hard,
            dis,
            category_names=GOEMOTIONS_LABELS_28,
            rho_threshold=args.rho_threshold,
            min_count=args.min_category_count,
        )
        report["per_category"] = cat_report
    elif bool(args.hard_targets) ^ bool(args.disagreement_csv):
        raise ValueError(
            "Pass both --hard-targets and --disagreement-csv together, "
            "or neither; mixing them is unsafe."
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
