"""aggregate_ablation_hyperparam.py - Aggregate per-run uncertainty + JSD
metrics into a single table for the  hyperparameter sensitivity
appendix.

Released alongside the paper "Uncertainty Decomposition via Cyclical SG-MCMC and Soft-label Learning for Subjective NLP" (arXiv:2605.24773).

Inputs (per run):
  outputs/ablation/proposed_tuned_<axis>_<seed>/predictions_valid/uncertainty.json
  outputs/ablation/proposed_tuned_<axis>_<seed>/predictions_valid/predictions.npz
  outputs/ablation/proposed_tuned_<axis>_<seed>/predictions_valid/member_probs.npz

For each run we compute:
  - mean_total      : E_n H[p_bar(y|x_n)]  (nats)
  - mean_aleatoric  : E_n E_m H[p_m(y|x_n)] (nats)
  - mean_epistemic  : mean_total - mean_aleatoric  (nats; = MI)
  - epi_share       : mean_epistemic / mean_total
  - jsd_to_soft     : E_n JSD(p_bar(y|x_n) || p_human_soft(y|x_n))  (bits)
  - acc, macro_f1   : sanity checks
  - ece, brier      : if dataset is hard-labelled, otherwise NaN

Outputs:
  outputs/analysis_20260426/hyperparam_sensitivity_results.csv
  outputs/analysis_20260426/hyperparam_sensitivity_summary.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd

_THIS_FILE = Path(__file__).resolve()
_PROJECT_ROOT = _THIS_FILE.parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


def _entropy(p: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Per-row entropy of a simplex matrix (..., C) -> (...,)."""
    pc = np.clip(p, eps, 1.0)
    return -np.sum(pc * np.log(pc), axis=-1)


def _jsd_pair(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Per-row Jensen-Shannon divergence between two simplex matrices, in
    *bits*."""
    pc = np.clip(p, eps, 1.0)
    qc = np.clip(q, eps, 1.0)
    m = 0.5 * (pc + qc)
    kl_pm = np.sum(pc * (np.log(pc) - np.log(m)), axis=-1)
    kl_qm = np.sum(qc * (np.log(qc) - np.log(m)), axis=-1)
    return 0.5 * (kl_pm + kl_qm) / np.log(2.0)


def _ece(p_bar: np.ndarray, y_hard: np.ndarray, n_bins: int = 15) -> float:
    """Expected Calibration Error (Naeini et al. 2015) over the predicted
    label confidence."""
    confidences = p_bar.max(axis=-1)
    predictions = p_bar.argmax(axis=-1)
    correct = (predictions == y_hard).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(y_hard))
    for i in range(n_bins):
        mask = (confidences > edges[i]) & (confidences <= edges[i + 1])
        if mask.sum() == 0:
            continue
        bin_acc = correct[mask].mean()
        bin_conf = confidences[mask].mean()
        ece += (mask.sum() / n) * abs(bin_acc - bin_conf)
    return float(ece)


def _brier_multiclass(p_bar: np.ndarray, y_hard: np.ndarray) -> float:
    """Brier score for hard labels: mean over n of sum_c (p_bar[n,c] -
    onehot(y_hard[n])[c])^2."""
    n, c = p_bar.shape
    onehot = np.zeros_like(p_bar)
    onehot[np.arange(n), y_hard] = 1.0
    return float(np.mean(np.sum((p_bar - onehot) ** 2, axis=-1)))


def _macro_f1(y_pred: np.ndarray, y_hard: np.ndarray, num_classes: int) -> float:
    f1s = []
    for c in range(num_classes):
        tp = int(((y_pred == c) & (y_hard == c)).sum())
        fp = int(((y_pred == c) & (y_hard != c)).sum())
        fn = int(((y_pred != c) & (y_hard == c)).sum())
        denom = (2 * tp + fp + fn)
        if denom == 0:
            continue
        f1s.append(2 * tp / denom)
    return float(np.mean(f1s)) if f1s else float("nan")


def _process_run(
    run_dir: Path,
    axis: str,
    value: Any,
    seed: int,
    pred_dir_name: str = "predictions_valid",
) -> dict[str, Any]:
    pred_dir = run_dir / pred_dir_name
    if not pred_dir.exists():
        return {"axis": axis, "value": value, "seed": seed, "status": "MISSING_pred_dir"}
    member_npz = pred_dir / "member_probs.npz"
    pred_npz = pred_dir / "predictions.npz"
    unc_json = pred_dir / "uncertainty.json"
    if not (member_npz.exists() and pred_npz.exists()):
        return {"axis": axis, "value": value, "seed": seed, "status": "MISSING_npz"}

    member_probs = np.load(member_npz)["probs"]  # (M, N, C)
    pred_data = np.load(pred_npz)
    p_bar = member_probs.mean(axis=0)
    p_bar = p_bar / np.clip(p_bar.sum(axis=-1, keepdims=True), 1e-12, None)
    y_hard = pred_data["hard"] if "hard" in pred_data.files else None
    y_soft = pred_data["soft"] if "soft" in pred_data.files else None

    total = float(np.mean(_entropy(p_bar)))
    member_h = np.mean([_entropy(member_probs[m]) for m in range(member_probs.shape[0])], axis=0)
    aleatoric = float(np.mean(member_h))
    epistemic = total - aleatoric
    epi_share = epistemic / total if total > 1e-9 else float("nan")

    record = {
        "axis": axis,
        "value": value,
        "seed": seed,
        "M": int(member_probs.shape[0]),
        "N": int(member_probs.shape[1]),
        "mean_total_nats": total,
        "mean_aleatoric_nats": aleatoric,
        "mean_epistemic_nats": epistemic,
        "epi_share": epi_share,
    }

    if y_soft is not None:
        jsd_to_soft = float(np.mean(_jsd_pair(p_bar, y_soft)))
        record["jsd_to_soft_bits"] = jsd_to_soft
    if y_hard is not None:
        y_pred = p_bar.argmax(axis=-1)
        record["accuracy"] = float((y_pred == y_hard).mean())
        record["macro_f1"] = _macro_f1(y_pred, y_hard, p_bar.shape[1])
        record["ece"] = _ece(p_bar, y_hard)
        record["brier_multiclass"] = _brier_multiclass(p_bar, y_hard)
    record["status"] = "OK"
    return record


# Map of run_name fragment to (axis, value, seed)
RUN_DEFINITIONS = [
    ("canonical_seed42",   ("canonical", "alpha=1e-4 / cycles=8 / samples=5 / burn=2", 42)),
    ("canonical_seed43",   ("canonical", "alpha=1e-4 / cycles=8 / samples=5 / burn=2", 43)),
    ("canonical_seed44",   ("canonical", "alpha=1e-4 / cycles=8 / samples=5 / burn=2", 44)),
    ("alpha_5e-4_seed42",  ("alpha_0", 5e-4, 42)),
    ("alpha_5e-4_seed43",  ("alpha_0", 5e-4, 43)),
    ("alpha_5e-4_seed44",  ("alpha_0", 5e-4, 44)),
    ("alpha_1e-3_seed42",  ("alpha_0", 1e-3, 42)),
    ("alpha_1e-3_seed43",  ("alpha_0", 1e-3, 43)),
    ("alpha_1e-3_seed44",  ("alpha_0", 1e-3, 44)),
    ("cycles_4_seed42",    ("num_cycles", 4, 42)),
    ("cycles_4_seed43",    ("num_cycles", 4, 43)),
    ("cycles_4_seed44",    ("num_cycles", 4, 44)),
    ("cycles_12_seed42",   ("num_cycles", 12, 42)),
    ("cycles_12_seed43",   ("num_cycles", 12, 43)),
    ("cycles_12_seed44",   ("num_cycles", 12, 44)),
    ("samples_3_seed42",   ("samples_per_cycle", 3, 42)),
    ("samples_3_seed43",   ("samples_per_cycle", 3, 43)),
    ("samples_3_seed44",   ("samples_per_cycle", 3, 44)),
    ("samples_10_seed42",  ("samples_per_cycle", 10, 42)),
    ("samples_10_seed43",  ("samples_per_cycle", 10, 43)),
    ("samples_10_seed44",  ("samples_per_cycle", 10, 44)),
    ("samples_20_seed42",  ("samples_per_cycle", 20, 42)),
    ("samples_20_seed43",  ("samples_per_cycle", 20, 43)),
    ("samples_20_seed44",  ("samples_per_cycle", 20, 44)),
    ("burn_1_seed42",      ("burn_in_cycles", 1, 42)),
    ("burn_1_seed43",      ("burn_in_cycles", 1, 43)),
    ("burn_1_seed44",      ("burn_in_cycles", 1, 44)),
    ("burn_3_seed42",      ("burn_in_cycles", 3, 42)),
    ("burn_3_seed43",      ("burn_in_cycles", 3, 43)),
    ("burn_3_seed44",      ("burn_in_cycles", 3, 44)),
]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Aggregate hyperparameter sensitivity ablation results."
    )
    parser.add_argument(
        "--ablation-root",
        type=Path,
        default=_PROJECT_ROOT / "outputs" / "ablation",
        help="Root directory containing the proposed_tuned_<frag> subdirs.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_PROJECT_ROOT / "outputs" / "analysis_20260426",
        help="Where to write the aggregated CSV / Markdown summary.",
    )
    parser.add_argument(
        "--pred-dir-name",
        type=str,
        default="predictions_valid",
        help=(
            "Subdir name under each run dir that contains uncertainty.json /"
            " predictions.npz / member_probs.npz. Use 'predictions_valid_LAST'"
            " for  (A) last_mcmc.pt re-dump aggregation."
        ),
    )
    parser.add_argument(
        "--csv-name",
        type=str,
        default="hyperparam_sensitivity_results.csv",
        help=(
            "Output CSV file name. Use 'hyperparam_sensitivity_results_v2.csv'"
            " for  (A) v2-final aggregation to avoid overwriting v1."
        ),
    )
    parser.add_argument(
        "--md-name",
        type=str,
        default="hyperparam_sensitivity_summary.md",
        help="Output Markdown summary file name (matches --csv-name family).",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for frag, (axis, value, seed) in RUN_DEFINITIONS:
        run_dir = args.ablation_root / f"proposed_tuned_{frag}"
        rec = _process_run(run_dir, axis, value, seed, pred_dir_name=args.pred_dir_name)
        rec["run_dir"] = str(run_dir.relative_to(_PROJECT_ROOT))
        rows.append(rec)

    df = pd.DataFrame(rows)
    csv_path = args.output_dir / args.csv_name
    df.to_csv(csv_path, index=False)
    print(f"Wrote {csv_path}")

    # Per-axis summary across seeds.
    # Use resolve() defensively so relative output-dirs (e.g. "outputs/...") still
    # produce a clean relative path against _PROJECT_ROOT.
    try:
        src_rel = csv_path.resolve().relative_to(_PROJECT_ROOT)
    except ValueError:
        src_rel = csv_path
    md_lines = ["# Hyperparameter sensitivity summary",
                "",
                f"Source: `{src_rel}`",
                "",
                "Numbers are mean +/- std across the 3 seeds {42, 43, 44}.",
                "All entropies in nats; JSD in bits.",
                ""]
    candidate_metrics = ["jsd_to_soft_bits", "ece", "brier_multiclass",
                         "mean_epistemic_nats", "epi_share", "accuracy",
                         "macro_f1", "mean_total_nats", "mean_aleatoric_nats"]
    available_metrics = [c for c in candidate_metrics if c in df.columns]
    for axis_name in df["axis"].unique():
        sub = df[df["axis"] == axis_name].copy()
        md_lines.append(f"## Axis: {axis_name}")
        md_lines.append("")
        agg = (sub.groupby("value")
                  [available_metrics]
                  .agg(["mean", "std"]))
        md_lines.append(agg.to_markdown(floatfmt=".4f"))
        md_lines.append("")
    md_path = args.output_dir / args.md_name
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"Wrote {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
