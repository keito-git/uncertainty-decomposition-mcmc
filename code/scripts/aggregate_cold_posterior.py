"""aggregate_cold_posterior.py - Aggregate per-run uncertainty + JSD
metrics for the  cold posterior temperature sweep.

Released alongside the paper "Uncertainty Decomposition via Cyclical SG-MCMC and Soft-label Learning for Subjective NLP" (arXiv:2605.24773).

Reuses the same per-run processor as aggregate_ablation_hyperparam.py
but indexes runs by temperature in {0.5, 1.0 [canonical], 1.5}.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

_THIS_FILE = Path(__file__).resolve()
_PROJECT_ROOT = _THIS_FILE.parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from python.scripts.aggregate_ablation_hyperparam import _process_run  # noqa: E402


RUN_DEFINITIONS = [
    ("canonical_seed42", ("temperature", 1.0, 42)),
    ("canonical_seed43", ("temperature", 1.0, 43)),
    ("canonical_seed44", ("temperature", 1.0, 44)),
    ("temp_T05_seed42",  ("temperature", 0.5, 42)),
    ("temp_T05_seed43",  ("temperature", 0.5, 43)),
    ("temp_T05_seed44",  ("temperature", 0.5, 44)),
    ("temp_T15_seed42",  ("temperature", 1.5, 42)),
    ("temp_T15_seed43",  ("temperature", 1.5, 43)),
    ("temp_T15_seed44",  ("temperature", 1.5, 44)),
]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Aggregate cold-posterior temperature sweep results."
    )
    parser.add_argument(
        "--ablation-root",
        type=Path,
        default=_PROJECT_ROOT / "outputs" / "ablation",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_PROJECT_ROOT / "outputs" / "analysis_20260426",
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
        default="cold_posterior_results.csv",
        help=(
            "Output CSV file name. Use 'cold_posterior_results_v2.csv' for"
            "  (A) v2-final aggregation to avoid overwriting v1."
        ),
    )
    parser.add_argument(
        "--md-name",
        type=str,
        default="cold_posterior_summary.md",
        help="Output Markdown summary file name (matches --csv-name family).",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for frag, (axis, value, seed) in RUN_DEFINITIONS:
        run_dir = args.ablation_root / f"proposed_tuned_{frag}"
        rec = _process_run(run_dir, axis, value, seed, pred_dir_name=args.pred_dir_name)
        rec["run_dir"] = str(run_dir.relative_to(_PROJECT_ROOT))
        rows.append(rec)

    df = pd.DataFrame(rows)
    csv_path = args.output_dir / args.csv_name
    df.to_csv(csv_path, index=False)

    try:
        src_rel = csv_path.resolve().relative_to(_PROJECT_ROOT)
    except ValueError:
        src_rel = csv_path
    md_lines = ["# Cold posterior temperature sweep summary",
                "",
                f"Source: `{src_rel}`",
                "",
                "Numbers are mean +/- std across the 3 seeds {42, 43, 44}.",
                ""]
    candidate_metrics = ["jsd_to_soft_bits", "ece", "brier_multiclass",
                         "mean_epistemic_nats", "epi_share", "accuracy",
                         "macro_f1", "mean_total_nats", "mean_aleatoric_nats"]
    available_metrics = [c for c in candidate_metrics if c in df.columns]
    agg = (df.groupby("value")
              [available_metrics]
              .agg(["mean", "std"]))
    md_lines.append(agg.to_markdown(floatfmt=".4f"))
    md_lines.append("")
    md_path = args.output_dir / args.md_name
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"Wrote {csv_path}")
    print(f"Wrote {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
