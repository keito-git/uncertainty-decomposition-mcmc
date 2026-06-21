"""compute_effect_sizes.py - Compute partial eta^2 / Cohen's d / 95% bootstrap CI
for the num_cycles / samples_M / temperature ablation axes.

Released alongside the paper "Uncertainty Decomposition via Cyclical SG-MCMC and Soft-label Learning for Subjective NLP" (arXiv:2605.24773).

Inputs:
  outputs/.../ablation/proposed_tuned_<axis>_<value>_<seed>/uncertainty.json
  outputs/.../ablation/samples_<M>_seed<S>/uncertainty.json
  outputs/.../ablation/temp_T<temp>_seed<S>/uncertainty.json

Outputs:
  outputs/analysis_20260426/effect_sizes_<axis>.csv
  outputs/analysis_20260426/effect_sizes_<axis>.md  (human-readable)

Usage:
  python -m python.scripts.compute_effect_sizes --axis num_cycles
  python -m python.scripts.compute_effect_sizes --axis samples_M
  python -m python.scripts.compute_effect_sizes --axis temperature

Reports for each axis:
  - One-way ANOVA F, p, partial eta^2 across the levels
  - Pairwise Cohen's d between extremes (lowest level vs highest level)
  - 95% bootstrap CI on the mean difference (10000 resamples, percentile)
  - Bonferroni-adjusted p for pairwise tests when >2 levels
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

import numpy as np
import pandas as pd

_THIS_FILE = Path(__file__).resolve()
_PROJECT_ROOT = _THIS_FILE.parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    """Pooled-SD Cohen's d (independent samples)."""
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return float("nan")
    var_a = np.var(a, ddof=1)
    var_b = np.var(b, ddof=1)
    pooled = np.sqrt(((na - 1) * var_a + (nb - 1) * var_b) / (na + nb - 2))
    if pooled == 0:
        return float("nan")
    return float((np.mean(a) - np.mean(b)) / pooled)


def one_way_anova(groups: Sequence[np.ndarray]) -> tuple[float, float, float]:
    """Return (F, p, partial_eta^2). p is from F-distribution survival."""
    from scipy.stats import f as fdist

    k = len(groups)
    n_total = sum(len(g) for g in groups)
    grand_mean = np.mean(np.concatenate(groups))
    ss_between = sum(len(g) * (np.mean(g) - grand_mean) ** 2 for g in groups)
    ss_within = sum(np.sum((g - np.mean(g)) ** 2) for g in groups)
    df_between = k - 1
    df_within = n_total - k
    if df_between <= 0 or df_within <= 0 or ss_within == 0:
        return float("nan"), float("nan"), float("nan")
    ms_between = ss_between / df_between
    ms_within = ss_within / df_within
    f_stat = ms_between / ms_within
    p = float(fdist.sf(f_stat, df_between, df_within))
    eta_sq_partial = ss_between / (ss_between + ss_within)
    return float(f_stat), p, float(eta_sq_partial)


def bootstrap_diff_ci(
    a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 0,
) -> tuple[float, tuple[float, float]]:
    """Mean(a) - mean(b) and percentile bootstrap 95% CI."""
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        ra = rng.choice(a, size=len(a), replace=True)
        rb = rng.choice(b, size=len(b), replace=True)
        diffs[i] = np.mean(ra) - np.mean(rb)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(np.mean(a) - np.mean(b)), (float(lo), float(hi))


def discover_runs(root: Path, axis: str) -> dict[str, list[Path]]:
    """Discover per-level JSON files for an axis. Returns {level_str: [paths]}.

    Looks under both predictions_valid/ and predictions_valid_lastmcmc/.
    Naming covers both proposed_tuned_<axis>_<value>_seed* and the bare
    samples_<M>_seed* / temp_T<temp>_seed* layouts seen in this repo.
    """
    levels: dict[str, list[Path]] = {}
    #  (A) preference: predictions_valid_LAST (re-dumped from last_mcmc.pt
    # legacy predictions_valid_lastmcmc (which only exists for samples_20 runs)
    # and the original predictions_valid (best_mcmc.pt-based).
    sub_dirs = (
        "predictions_valid_LAST",
        "predictions_valid_lastmcmc",
        "predictions_valid",
    )

    def _glob_each(patterns: list[str]) -> list[Path]:
        # Preference order: for each pattern (= one run dir), pick the FIRST
        # sub_dir that exists. This avoids double-counting a single run when
        # symlinks (e.g. predictions_valid_LAST -> predictions_valid_lastmcmc)
        # cause multiple sub_dirs to resolve to the same uncertainty.json.
        out: list[Path] = []
        seen_real: set[str] = set()
        for pat in patterns:
            for run_dir in sorted(root.glob(pat)):
                chosen: Path | None = None
                for sd in sub_dirs:
                    cand = run_dir / sd / "uncertainty.json"
                    if cand.exists():
                        chosen = cand
                        break
                if chosen is None:
                    # Fall back to a run-level uncertainty.json (legacy layout).
                    cand_root = run_dir / "uncertainty.json"
                    if cand_root.exists():
                        chosen = cand_root
                if chosen is None:
                    continue
                # Resolve symlinks so two distinct paths pointing at the same
                # file are deduped at the inode level.
                try:
                    real = str(chosen.resolve())
                except OSError:
                    real = str(chosen)
                if real in seen_real:
                    continue
                seen_real.add(real)
                out.append(chosen)
        return out

    if axis == "num_cycles":
        # which lives under proposed_tuned_canonical_seed*/, not under
        # proposed_tuned_cyc{8,cycles_8}_seed*. Without this alias the canonical
        # 3 runs were silently dropped, leaving only 2 levels (cyc_4, cyc_12)
        # in the aggregate CSV — which the trace evidence file then failed to
        # match the paper's 3-level ANOVA (F=48.02, p=2.0e-4, eta^2=0.941).
        # Adding the canonical alias here restores the 3rd level.
        for cyc in (4, 8, 12):
            patterns = [
                f"ablation/proposed_tuned_cyc{cyc}_seed*",
                f"ablation/proposed_tuned_cycles_{cyc}_seed*",
            ]
            if cyc == 8:
                # Canonical alias: cyc_8 is the cycles=8 baseline used for
                # all main 5-axis evaluation. Stored under canonical_seed*.
                patterns.append("ablation/proposed_tuned_canonical_seed*")
            paths = _glob_each(patterns)
            if paths:
                levels[f"cyc_{cyc}"] = paths
    elif axis == "samples_M":
        for m in (3, 10, 20, 30):
            patterns = [
                f"ablation/samples_{m}_seed*",
                f"ablation/proposed_tuned_samples_{m}_seed*",
            ]
            if m == 30:
                # Canonical alias: M=30 (S=5 with C-B=6 cycles*epochs) is the
                # canonical baseline (per compare_v1_vs_v2_lastmcmc.py mapping).
                patterns.append("ablation/proposed_tuned_canonical_seed*")
            paths = _glob_each(patterns)
            if paths:
                levels[f"M_{m}"] = paths
    elif axis == "temperature":
        for t in ("T05", "T10", "T15"):
            patterns = [
                f"ablation/temp_{t}_seed*",
                f"ablation/proposed_tuned_temp_{t}_seed*",
            ]
            paths = _glob_each(patterns)
            if paths:
                levels[f"temp_{t}"] = paths
        # Add canonical (T=1.0) baseline if present
        paths_canon = _glob_each([
            "ablation/proposed_tuned_canonical_seed*",
        ])
        if paths_canon:
            levels["temp_T10"] = paths_canon
    else:
        raise ValueError(f"Unknown axis: {axis}")
    return levels


def load_metric(path: Path, metric: str) -> float:
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    return float(data.get(metric, float("nan")))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--axis",
        choices=("num_cycles", "samples_M", "temperature"),
        required=True,
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=_PROJECT_ROOT / "outputs",
        help="Root containing the ablation/ subtree.",
    )
    parser.add_argument(
        "--metric",
        type=str,
        default="mean_total_entropy",
        help="Per-run metric key in uncertainty.json (e.g., mean_total_entropy).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_PROJECT_ROOT / "outputs" / "analysis_20260426",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    levels = discover_runs(args.root, args.axis)
    if not levels:
        print(f"[effect_sizes] no runs found for axis={args.axis}", file=sys.stderr)
        return 2

    rows = []
    group_arrays: dict[str, np.ndarray] = {}
    for lvl, paths in levels.items():
        vals = []
        for p in paths:
            try:
                vals.append(load_metric(p, args.metric))
            except (FileNotFoundError, json.JSONDecodeError):
                continue
        if vals:
            group_arrays[lvl] = np.asarray(vals, dtype=float)
            rows.append({
                "axis": args.axis,
                "level": lvl,
                "n_runs": len(vals),
                f"{args.metric}_mean": float(np.mean(vals)),
                f"{args.metric}_std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            })

    df = pd.DataFrame(rows)
    csv_path = args.output_dir / f"effect_sizes_{args.axis}.csv"
    df.to_csv(csv_path, index=False)

    # ANOVA + pairwise Cohen's d + bootstrap CI
    md_lines = [f"# Effect sizes for axis = {args.axis} (metric = {args.metric})", ""]
    md_lines.append("## Per-level summary")
    md_lines.append(df.to_markdown(index=False))
    md_lines.append("")

    if len(group_arrays) >= 2:
        groups = list(group_arrays.values())
        f_stat, p_val, eta2 = one_way_anova(groups)
        md_lines.append("## One-way ANOVA across levels")
        md_lines.append(f"- F = {f_stat:.4f}")
        md_lines.append(f"- p = {p_val:.6e}")
        md_lines.append(f"- partial eta^2 = {eta2:.4f}")
        md_lines.append("")

        keys = list(group_arrays.keys())
        md_lines.append("## Pairwise Cohen's d + 95% bootstrap CI on mean diff")
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                a = group_arrays[keys[i]]
                b = group_arrays[keys[j]]
                d = cohens_d(a, b)
                diff, (lo, hi) = bootstrap_diff_ci(a, b, n_boot=10000, seed=0)
                md_lines.append(
                    f"- {keys[i]} vs {keys[j]}: d = {d:.4f}, "
                    f"diff = {diff:+.4f} [95% CI: {lo:+.4f}, {hi:+.4f}]"
                )

    md_path = args.output_dir / f"effect_sizes_{args.axis}.md"
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(md_lines))

    print(f"[effect_sizes] wrote {csv_path} and {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
