"""
c2_5ann_robustness.py - C2 re-evaluation on the 5-annotator subset.

Released alongside the paper "Uncertainty Decomposition via Cyclical SG-MCMC and Soft-label Learning for Subjective NLP" (arXiv:2605.24773).

Purpose
-------
``methodology_design_v3`` §4.3 requires that the C2 soft-label
reproduction result is also reported on the **A = 5 annotator** subset
(the canonical 3-annotator split is the headline). With A = 5, the
empirical distribution has 5 possible mass values per label
(``{0, 0.2, 0.4, 0.6, 0.8, 1.0}``) instead of 3, so the distance from
the model's predictive distribution to the annotator distribution is a
genuinely different probe of label-distribution reproduction.

This module does not re-train; it simply re-evaluates an existing model's
predictions (stored as ``probs`` in an ``.npz``) against the 5-annotator
soft labels. The result is a JSON-serialisable bundle containing:

- JSD, KL(q||p), TV means and stds on the 5-annotator subset.
- Per-agreement-class breakdown (the ``agreement_class`` column of the
  parquet gives "unanimous" / "majority" / "split" etc.; we report
  means per class so reviewers can see whether the model is better in
  the high-agreement regime).
- A paired bootstrap CI on the 5-annotator - 3-annotator JSD difference
  IF the caller supplies the matching 3-annotator JSON report.

Alignment
---------
The predictions npz must expose an ``ids`` array (strings) that
aligns the prediction rows to GoEmotions example IDs. We align by
intersection of IDs: any prediction ID that also appears in the
5-annotator parquet contributes to the report. Missing predictions
(e.g. if the model was trained on a different split) raise a loud
error rather than silently averaging over a subset that the caller
did not expect.

CLI
---
    python -m python.eval.c2_5ann_robustness \
        --predictions outputs/B1_soft_v0/predictions.npz \
        --subset      data/processed/P1-1/goemotions_5ann_subset.parquet \
        --output      outputs/B1_soft_v0/c2_5ann_robustness.json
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

from python.eval.c2_soft_label_reproduction import (  # noqa: E402
    jsd_per_sample,
    kl_per_sample,
    soft_label_report,
    tv_per_sample,
)
from python.eval.stats_utils import (  # noqa: E402
    bootstrap_ci,
    paired_bootstrap_diff_ci,
)


# ---------------------------------------------------------------------------
# Alignment helpers
# ---------------------------------------------------------------------------


def align_predictions_to_subset(
    pred_ids: np.ndarray,
    pred_probs: np.ndarray,
    subset_ids: list[str],
    subset_soft: np.ndarray,
    *,
    require_full_coverage: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Align predictions to the 5-annotator subset.

    Parameters
    ----------
    pred_ids:
        1D array of prediction IDs (strings).
    pred_probs:
        (N_pred, C) probability matrix.
    subset_ids:
        List of IDs in the 5-annotator subset parquet.
    subset_soft:
        (N_subset, C) soft-label matrix aligned to ``subset_ids``.
    require_full_coverage:
        If True, every subset id must be present in pred_ids. We use
        False by default because the test split we predict on is a
        proper subset of GoEmotions, so not every 5-ann row is
        necessarily in the test split.

    Returns
    -------
    (aligned_probs, aligned_soft, aligned_ids)
    """
    pred_ids_arr = np.asarray(pred_ids).astype(str)
    subset_ids_arr = np.asarray(subset_ids).astype(str)

    # Index pred IDs to their row.
    pred_index = {pid: i for i, pid in enumerate(pred_ids_arr.tolist())}
    subset_index = {sid: i for i, sid in enumerate(subset_ids_arr.tolist())}

    common = [sid for sid in subset_ids_arr.tolist() if sid in pred_index]
    if require_full_coverage and len(common) != len(subset_ids_arr):
        missing = len(subset_ids_arr) - len(common)
        raise ValueError(
            f"align_predictions_to_subset: {missing} subset IDs are missing "
            f"from predictions."
        )
    if len(common) == 0:
        raise ValueError(
            "align_predictions_to_subset: no overlap between predictions "
            "and 5-annotator subset IDs. Did you predict on the right split?"
        )

    # Gather rows in the order of the common IDs (= subset order preserved).
    p_rows = np.stack([pred_probs[pred_index[sid]] for sid in common], axis=0)
    q_rows = np.stack([subset_soft[subset_index[sid]] for sid in common], axis=0)
    return p_rows, q_rows, common


# ---------------------------------------------------------------------------
# Report builder
# ---------------------------------------------------------------------------


def build_5ann_robustness_report(
    probs: np.ndarray,
    soft_targets: np.ndarray,
    *,
    ids: Optional[list[str]] = None,
    agreement_class: Optional[list[str]] = None,
    baseline_jsd_per_sample: Optional[np.ndarray] = None,
    baseline_ids: Optional[list[str]] = None,
    rng_seed: int = 20260424,
) -> dict[str, object]:
    """Build a 5-annotator robustness JSON bundle.

    Parameters
    ----------
    probs, soft_targets:
        (N, C) predictive and target distributions, aligned.
    ids:
        Optional per-row GoEmotions example IDs.
    agreement_class:
        Optional per-row agreement class (e.g. "unanimous" / "majority"
        / "split"). When provided we add per-class mean JSD / KL / TV.
    baseline_jsd_per_sample:
        Optional per-sample JSD from the 3-annotator evaluation, used
        for a paired diff CI when ``baseline_ids`` matches.
    baseline_ids:
        Optional per-row IDs corresponding to ``baseline_jsd_per_sample``;
        required when computing a paired diff.
    rng_seed:
        Seed for the bootstrap sampler.
    """
    rng = np.random.default_rng(rng_seed)
    # Core JSD / KL / TV.
    base_report = soft_label_report(probs, soft_targets, include_per_sample=False)
    jsd = jsd_per_sample(probs, soft_targets)
    kl = kl_per_sample(probs, soft_targets, direction="q_to_p")
    tv = tv_per_sample(probs, soft_targets)

    # Bootstrap CIs on mean JSD / KL / TV.
    jsd_ci = bootstrap_ci(jsd, n_resamples=1000, rng=rng)
    kl_ci = bootstrap_ci(kl, n_resamples=1000, rng=rng)
    tv_ci = bootstrap_ci(tv, n_resamples=1000, rng=rng)
    base_report["jsd_ci95"] = [jsd_ci.lower, jsd_ci.upper]
    base_report["kl_q_to_p_ci95"] = [kl_ci.lower, kl_ci.upper]
    base_report["tv_ci95"] = [tv_ci.lower, tv_ci.upper]
    base_report["annotator_budget"] = 5

    # Per-agreement-class breakdown.
    if agreement_class is not None:
        if len(agreement_class) != jsd.shape[0]:
            raise ValueError(
                f"agreement_class length {len(agreement_class)} does not "
                f"match N={jsd.shape[0]}"
            )
        classes = sorted(set(agreement_class))
        per_class: dict[str, dict[str, float]] = {}
        for cls in classes:
            mask = np.asarray([c == cls for c in agreement_class])
            if not mask.any():
                continue
            per_class[cls] = {
                "n": int(mask.sum()),
                "jsd_mean": float(jsd[mask].mean()),
                "kl_q_to_p_mean": float(kl[mask].mean()),
                "tv_mean": float(tv[mask].mean()),
            }
        base_report["per_agreement_class"] = per_class

    # Paired diff vs 3-annotator baseline.
    if baseline_jsd_per_sample is not None and baseline_ids is not None:
        if ids is None:
            raise ValueError(
                "baseline diff requires aligned ``ids`` on the 5-ann side."
            )
        common = set(ids).intersection(set(baseline_ids))
        if not common:
            base_report["vs_3ann_paired_diff"] = {
                "note": "no overlap between 5-ann and 3-ann IDs; diff not computed.",
            }
        else:
            five_index = {i: k for k, i in enumerate(ids)}
            three_index = {i: k for k, i in enumerate(baseline_ids)}
            ordered = [i for i in ids if i in common]
            jsd_5 = np.array([jsd[five_index[i]] for i in ordered])
            jsd_3 = np.array(
                [baseline_jsd_per_sample[three_index[i]] for i in ordered]
            )
            diff_ci = paired_bootstrap_diff_ci(
                jsd_5, jsd_3, n_resamples=1000, rng=rng,
            )
            base_report["vs_3ann_paired_diff"] = {
                "metric": "jsd",
                "mean_5ann_minus_3ann": diff_ci.point_estimate,
                "ci95": [diff_ci.lower, diff_ci.upper],
                "n_aligned": int(jsd_5.size),
            }
    return base_report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _load_subset(parquet_path: Path) -> dict[str, object]:
    """Load the 5-annotator subset parquet into numpy arrays."""
    import pandas as pd

    df = pd.read_parquet(parquet_path)
    required = {"id", "soft_label", "agreement_class"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"5ann parquet {parquet_path} is missing columns: {missing}"
        )
    ids = df["id"].astype(str).tolist()
    soft = np.stack(
        [np.asarray(x, dtype=np.float64) for x in df["soft_label"].to_numpy()],
        axis=0,
    )
    agreement = df["agreement_class"].astype(str).tolist()
    return {"ids": ids, "soft": soft, "agreement_class": agreement}


def _cli(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="C2 re-evaluation on the 5-annotator subset."
    )
    parser.add_argument("--predictions", type=Path, required=True,
                         help="Path to .npz with 'probs' and 'ids' fields.")
    parser.add_argument("--subset", type=Path, required=True,
                         help="Path to goemotions_5ann_subset.parquet.")
    parser.add_argument("--output", type=Path, required=True,
                         help="Path to write the JSON report.")
    parser.add_argument(
        "--baseline-jsd", type=Path, default=None,
        help="Optional .npz with 'jsd' and 'ids' arrays from the 3-ann eval; "
             "used for a paired diff CI.",
    )
    args = parser.parse_args(argv)

    pred = np.load(args.predictions, allow_pickle=True)
    if "probs" not in pred.files:
        raise ValueError(
            f"predictions npz must contain 'probs'; got {pred.files!r}"
        )
    if "ids" not in pred.files:
        raise ValueError(
            f"predictions npz must contain 'ids' for 5-ann alignment; "
            f"got {pred.files!r}"
        )
    probs = pred["probs"].astype(np.float64)
    pred_ids = pred["ids"].astype(str)

    subset = _load_subset(args.subset)
    aligned_probs, aligned_soft, aligned_ids = align_predictions_to_subset(
        pred_ids, probs, subset["ids"], subset["soft"],  # type: ignore[arg-type]
    )
    # Align agreement class to the aligned rows.
    subset_agreement_index = dict(zip(subset["ids"], subset["agreement_class"]))  # type: ignore[arg-type]
    agreement_class = [subset_agreement_index[i] for i in aligned_ids]

    baseline_jsd_per_sample = None
    baseline_ids = None
    if args.baseline_jsd is not None:
        base = np.load(args.baseline_jsd, allow_pickle=True)
        if "jsd" not in base.files or "ids" not in base.files:
            raise ValueError(
                f"--baseline-jsd npz must contain 'jsd' and 'ids'; got {base.files!r}"
            )
        baseline_jsd_per_sample = base["jsd"].astype(np.float64)
        baseline_ids = base["ids"].astype(str).tolist()

    report = build_5ann_robustness_report(
        aligned_probs, aligned_soft,
        ids=aligned_ids,
        agreement_class=agreement_class,
        baseline_jsd_per_sample=baseline_jsd_per_sample,
        baseline_ids=baseline_ids,
    )
    report["n_aligned"] = len(aligned_ids)
    report["subset_path"] = str(args.subset)
    report["predictions_path"] = str(args.predictions)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
