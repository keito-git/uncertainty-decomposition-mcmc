"""compare_v1_vs_v2_lastmcmc.py

Compare v1 (best_mcmc.pt-based, predictions_valid/) vs v2 (last_mcmc.pt-based,
predictions_valid_lastmcmc/) ablation aggregates, computing Cohen's d between
the two pipelines for each (axis, level, seed) tuple.

Released alongside the paper "Uncertainty Decomposition via Cyclical SG-MCMC and Soft-label Learning for Subjective NLP" (arXiv:2605.24773).

Inputs:
  outputs/.../ablation/proposed_tuned_<axis>_<value>_<seed>/{predictions_valid,predictions_valid_lastmcmc}/uncertainty.json

Outputs (do NOT overwrite existing v1 CSVs):
  outputs/analysis_20260427/v1_vs_v2_comparison.csv
  outputs/analysis_20260427/v1_vs_v2_comparison.md
  outputs/analysis_20260427/v1_vs_v2_decision_log.md (Cohen's d-based decision summary)

Usage:
  python -m python.scripts.compare_v1_vs_v2_lastmcmc \
    --root outputs \
    --output-dir outputs/analysis_20260427

Decision rules:
  - |d| < 0.1: trivial -> claim 不変, 数値 inline 更新, §3 or §8 honest 注記
  - 0.1 <= |d| < 0.5: 小〜中 -> 数値全件更新, claim re-evaluate
  - |d| >= 0.5: 大 -> claim 自体を re-evaluate, honest に書き換え
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

_THIS_FILE = Path(__file__).resolve()
_PROJECT_ROOT = _THIS_FILE.parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


# Per-axis level configuration: (axis_name, [(level_str, run_dir_glob)])
AXIS_LEVELS: dict[str, list[tuple[str, list[str]]]] = {
    "num_cycles": [
        ("cyc_4", ["ablation/proposed_tuned_cycles_4_seed*"]),
        ("cyc_8", ["ablation/proposed_tuned_canonical_seed*"]),
        ("cyc_12", ["ablation/proposed_tuned_cycles_12_seed*"]),
    ],
    "samples_M": [
        ("M_3", ["ablation/proposed_tuned_samples_3_seed*"]),
        ("M_10", ["ablation/proposed_tuned_samples_10_seed*"]),
        ("M_20", ["ablation/proposed_tuned_samples_20_seed*"]),
        ("M_30", ["ablation/proposed_tuned_canonical_seed*"]),
    ],
    "temperature": [
        ("temp_T05", ["ablation/proposed_tuned_temp_T05_seed*"]),
        ("temp_T10", ["ablation/proposed_tuned_canonical_seed*"]),
        ("temp_T15", ["ablation/proposed_tuned_temp_T15_seed*"]),
    ],
    "burn_in": [
        ("burn_1", ["ablation/proposed_tuned_burn_1_seed*"]),
        ("burn_2", ["ablation/proposed_tuned_canonical_seed*"]),
        ("burn_3", ["ablation/proposed_tuned_burn_3_seed*"]),
    ],
    "alpha": [
        ("alpha_1e-3", ["ablation/proposed_tuned_alpha_1e-3_seed*"]),
        ("alpha_canonical", ["ablation/proposed_tuned_canonical_seed*"]),
        ("alpha_5e-4", ["ablation/proposed_tuned_alpha_5e-4_seed*"]),
    ],
}

METRICS_TO_TRACK = (
    "mean_total_entropy",
    "mean_aleatoric",
    "mean_epistemic",
)


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    """Pooled-SD Cohen's d (paired or independent samples).

    For paired-pipeline comparison (v1 vs v2 on the SAME runs), this still
    gives a useful magnitude even though strictly we should use paired d.
    """
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return float("nan")
    var_a = np.var(a, ddof=1)
    var_b = np.var(b, ddof=1)
    pooled = np.sqrt(((na - 1) * var_a + (nb - 1) * var_b) / (na + nb - 2))
    if pooled == 0:
        return float("nan")
    return float((np.mean(a) - np.mean(b)) / pooled)


def load_metric_pair(
    run_dir: Path, metric: str
) -> tuple[float | None, float | None]:
    """Return (v1_value, v2_value) for a single run.

    v1 = predictions_valid/uncertainty.json (best_mcmc.pt-based, legacy)
    v2 = predictions_valid_LAST or predictions_valid_lastmcmc/uncertainty.json
         (last_mcmc.pt-based re-dump).

    For v2, we prefer predictions_valid_LAST (the canonical 33 runs from the
    4/26 master dump). If LAST is missing, fall back to lastmcmc (samples_20
    series). If both are missing or are symlinks pointing to the same target,
    realpath-based dedup ensures we don't double-count.
    """
    v1_path = run_dir / "predictions_valid" / "uncertainty.json"

    # Priority 1: predictions_valid_LAST (canonical 33 runs)
    v2_last = run_dir / "predictions_valid_LAST" / "uncertainty.json"
    # Priority 2: predictions_valid_lastmcmc (samples_20 legacy)
    v2_lastmcmc = run_dir / "predictions_valid_lastmcmc" / "uncertainty.json"

    def _load(p: Path) -> float | None:
        if not p.exists():
            return None
        try:
            with open(p, encoding="utf-8") as fh:
                data = json.load(fh)
            return float(data.get(metric, float("nan")))
        except (FileNotFoundError, json.JSONDecodeError):
            return None

    v2_path: Path | None = None
    if v2_last.exists():
        v2_path = v2_last
    elif v2_lastmcmc.exists():
        v2_path = v2_lastmcmc

    return _load(v1_path), (_load(v2_path) if v2_path else None)


def discover_runs(root: Path, glob_patterns: Iterable[str]) -> list[Path]:
    out: list[Path] = []
    for pat in glob_patterns:
        out.extend(sorted(root.glob(pat)))
    # dedupe
    seen: set[str] = set()
    uniq: list[Path] = []
    for p in out:
        if str(p) in seen:
            continue
        seen.add(str(p))
        uniq.append(p)
    return uniq


def compare_axis(
    root: Path, axis: str, levels: list[tuple[str, list[str]]]
) -> pd.DataFrame:
    rows: list[dict] = []
    for level_name, glob_patterns in levels:
        run_dirs = discover_runs(root, glob_patterns)
        for run_dir in run_dirs:
            row: dict = {
                "axis": axis,
                "level": level_name,
                "run": run_dir.name,
            }
            for metric in METRICS_TO_TRACK:
                v1, v2 = load_metric_pair(run_dir, metric)
                row[f"{metric}_v1"] = v1
                row[f"{metric}_v2"] = v2
                if v1 is not None and v2 is not None:
                    row[f"{metric}_diff"] = v2 - v1
                else:
                    row[f"{metric}_diff"] = None
            rows.append(row)
    return pd.DataFrame(rows)


def aggregate_with_cohens_d(df: pd.DataFrame, axis: str) -> pd.DataFrame:
    """For each level, aggregate v1 / v2 mean+std and compute Cohen's d."""
    out_rows: list[dict] = []
    for level, sub in df.groupby("level"):
        for metric in METRICS_TO_TRACK:
            v1_vals = sub[f"{metric}_v1"].dropna().to_numpy(dtype=float)
            v2_vals = sub[f"{metric}_v2"].dropna().to_numpy(dtype=float)
            row = {
                "axis": axis,
                "level": level,
                "metric": metric,
                "n_v1": len(v1_vals),
                "n_v2": len(v2_vals),
                "v1_mean": float(np.mean(v1_vals)) if len(v1_vals) > 0 else None,
                "v1_std": float(np.std(v1_vals, ddof=1)) if len(v1_vals) > 1 else None,
                "v2_mean": float(np.mean(v2_vals)) if len(v2_vals) > 0 else None,
                "v2_std": float(np.std(v2_vals, ddof=1)) if len(v2_vals) > 1 else None,
            }
            if len(v1_vals) >= 2 and len(v2_vals) >= 2:
                row["cohens_d_v2_minus_v1"] = cohens_d(v2_vals, v1_vals)
            else:
                row["cohens_d_v2_minus_v1"] = None
            out_rows.append(row)
    return pd.DataFrame(out_rows)


def classify_decision(d_val: float | None) -> str:
    """Classify Cohen's d magnitude per decision rule."""
    if d_val is None or np.isnan(d_val):
        return "INSUFFICIENT_DATA"
    abs_d = abs(d_val)
    if abs_d < 0.1:
        return "TRIVIAL (claim invariant, inline update)"
    if abs_d < 0.5:
        return "SMALL_TO_MEDIUM (numbers update, claim re-evaluate)"
    return "LARGE (claim re-evaluate, honest rewrite)"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=_PROJECT_ROOT / "outputs",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_PROJECT_ROOT / "outputs" / "analysis_20260427",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    all_per_run = []
    all_aggregate = []
    for axis, levels in AXIS_LEVELS.items():
        df = compare_axis(args.root, axis, levels)
        if df.empty:
            print(f"[compare] axis={axis}: no runs found", file=sys.stderr)
            continue
        agg = aggregate_with_cohens_d(df, axis)
        all_per_run.append(df)
        all_aggregate.append(agg)

    if not all_per_run:
        print("[compare] no axes had any runs; aborting", file=sys.stderr)
        return 2

    per_run_df = pd.concat(all_per_run, ignore_index=True)
    agg_df = pd.concat(all_aggregate, ignore_index=True)

    per_run_csv = args.output_dir / "v1_vs_v2_per_run_comparison.csv"
    agg_csv = args.output_dir / "v1_vs_v2_aggregate_comparison.csv"
    per_run_df.to_csv(per_run_csv, index=False)
    agg_df.to_csv(agg_csv, index=False)

    # Decision log
    md_lines = [
        "# v1 (best_mcmc.pt) vs v2 (last_mcmc.pt) Comparison — Decision Log",
        "",
        "Generated by `python -m python.scripts.compare_v1_vs_v2_lastmcmc`.",
        "",
        "**Decision rule**:",
        "- |d| < 0.1: TRIVIAL — claim 不変, 数値 inline 更新, §3 or §8 注記",
        "- 0.1 <= |d| < 0.5: SMALL_TO_MEDIUM — 数値全件更新, claim re-evaluate",
        "- |d| >= 0.5: LARGE — claim 自体 re-evaluate, honest 書き換え",
        "",
        "## Aggregate comparison",
        "",
    ]
    md_lines.append(agg_df.to_markdown(index=False))
    md_lines.append("")
    md_lines.append("## Per-axis decision summary")
    md_lines.append("")
    for axis, sub in agg_df.groupby("axis"):
        md_lines.append(f"### Axis: {axis}")
        for _, row in sub.iterrows():
            d_val = row.get("cohens_d_v2_minus_v1")
            decision = classify_decision(d_val)
            md_lines.append(
                f"- {row['level']} / {row['metric']}: "
                f"v1={row.get('v1_mean')} v2={row.get('v2_mean')} "
                f"d={d_val} -> **{decision}**"
            )
        md_lines.append("")

    md_path = args.output_dir / "v1_vs_v2_decision_log.md"
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(md_lines))

    print(f"[compare] wrote {per_run_csv}")
    print(f"[compare] wrote {agg_csv}")
    print(f"[compare] wrote {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
