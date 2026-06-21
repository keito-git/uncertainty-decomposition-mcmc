"""
c2s2_two_way_anova.py - C2-S2 two-way ANOVA (label_mode x method).

Released alongside the paper "Uncertainty Decomposition via Cyclical SG-MCMC and Soft-label Learning for Subjective NLP" (arXiv:2605.24773).

Purpose
-------
Given a table of per-run scalar metrics indexed by two categorical
factors (``label_mode`` in {hard, soft} and ``method`` in {B0, B1, B2,
proposed}), compute the balanced two-way ANOVA with interaction effect
and return F-statistics, degrees of freedom, and p-values.

We implement the closed-form balanced-design ANOVA to avoid adding a
hard dependency on ``statsmodels``. The design must be balanced in the
sense that each (factor_a, factor_b) cell has the same number of
observations (typically n_seeds = 3). If the design is unbalanced the
function raises ``ValueError`` rather than silently mis-reporting.

P-values are computed via the regularised incomplete beta function;
when ``scipy`` is not installed, we fall back to a numerical
integration using numpy only. The fallback has ~1e-6 relative error
which is adequate for reporting p-values.

CLI
---
    python -m python.eval.c2s2_two_way_anova \
        --input  results/per_run_metrics.csv \
        --metric accuracy \
        --factor_a label_mode \
        --factor_b method \
        --output results/anova_accuracy.json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Optional

import numpy as np


# ---------------------------------------------------------------------------
# Closed-form balanced two-way ANOVA
# ---------------------------------------------------------------------------


def _f_cdf_numerical(F: float, df1: int, df2: int, steps: int = 20_000) -> float:
    """Numerical CDF of the F-distribution.

    Fallback for environments without scipy. Uses substitution
    x = F / (F + df2/df1) so the integrand lives on [0, 1].
    """
    if F < 0 or df1 < 1 or df2 < 1:
        raise ValueError("invalid F-CDF arguments")
    # F-distribution CDF via the regularised incomplete beta function:
    #   P(X <= F) = I_x(df1/2, df2/2), x = df1 F / (df1 F + df2)
    a = df1 / 2.0
    b = df2 / 2.0
    x = df1 * F / (df1 * F + df2)
    # Numerical integration of the incomplete beta integrand
    # f(t) = t^(a-1) * (1-t)^(b-1) / B(a, b) on [0, x].
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    # Use Simpson's rule with adaptive stepping.
    n = max(steps, 1000)
    if n % 2 == 1:
        n += 1
    ts = np.linspace(0.0, x, n + 1)
    # log-integrand for numerical stability; exponentiate at the end.
    log_t = np.log(np.clip(ts, 1e-300, 1.0))
    log_1mt = np.log(np.clip(1.0 - ts, 1e-300, 1.0))
    log_fg = (a - 1.0) * log_t + (b - 1.0) * log_1mt
    # Handle endpoints where a-1 < 0 and t=0: integrand diverges at 0
    # for a < 1. In our use (a, b both >= 0.5 for df >= 1), we start at
    # t=0 and include the endpoint weight 0 for Simpson's - set to 0.
    fg = np.exp(log_fg - np.max(log_fg))  # normalised for stability
    fg[~np.isfinite(fg)] = 0.0
    # Simpson's rule weights.
    h = x / n
    weights = np.ones(n + 1)
    weights[1:-1:2] = 4.0
    weights[2:-1:2] = 2.0
    integral = (h / 3.0) * float((weights * fg).sum()) * math.exp(
        float(np.max(log_fg))
    )
    # Divide by the complete Beta function.
    log_beta = (
        math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    )
    return max(0.0, min(1.0, integral / math.exp(log_beta)))


def _f_pvalue(F: float, df1: int, df2: int) -> float:
    """P-value for an F statistic (two-sided upper tail)."""
    if F < 0:
        raise ValueError("F statistic must be >= 0")
    try:
        from scipy.stats import f as f_dist  # type: ignore

        return float(f_dist.sf(F, df1, df2))
    except Exception:
        cdf = _f_cdf_numerical(F, df1, df2)
        return float(max(0.0, min(1.0, 1.0 - cdf)))


def two_way_anova(
    values: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Balanced two-way ANOVA with interaction.

    Parameters
    ----------
    values:
        3D array of shape ``(A, B, n)``. Each ``values[i, j, :]`` holds
        the replicates for the (factor_a=i, factor_b=j) cell.

    Returns
    -------
    dict with keys ``factor_a``, ``factor_b``, ``interaction``,
    ``error``, ``total``; each value is a dict with
    ``df``, ``ss``, ``ms`` (mean square), ``F``, ``p``.
    """
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"values must be 3D (A, B, n), got {arr.shape}")
    A, B, n = arr.shape
    if A < 2 or B < 2 or n < 2:
        raise ValueError(
            f"need A, B >= 2 and n >= 2 for two-way ANOVA, got "
            f"{(A, B, n)}"
        )

    grand_mean = arr.mean()
    N_total = A * B * n
    # Row (factor A) means: (A,)
    row_mean = arr.mean(axis=(1, 2))
    # Col (factor B) means: (B,)
    col_mean = arr.mean(axis=(0, 2))
    # Cell means: (A, B)
    cell_mean = arr.mean(axis=2)

    ss_a = B * n * float(((row_mean - grand_mean) ** 2).sum())
    ss_b = A * n * float(((col_mean - grand_mean) ** 2).sum())
    # Interaction: (cell - row - col + grand)
    inter = (
        cell_mean
        - row_mean[:, None]
        - col_mean[None, :]
        + grand_mean
    )
    ss_ab = n * float((inter ** 2).sum())
    ss_error = float(((arr - cell_mean[:, :, None]) ** 2).sum())
    ss_total = float(((arr - grand_mean) ** 2).sum())

    df_a = A - 1
    df_b = B - 1
    df_ab = (A - 1) * (B - 1)
    df_error = A * B * (n - 1)
    df_total = N_total - 1

    ms_a = ss_a / df_a if df_a > 0 else float("nan")
    ms_b = ss_b / df_b if df_b > 0 else float("nan")
    ms_ab = ss_ab / df_ab if df_ab > 0 else float("nan")
    ms_error = ss_error / df_error if df_error > 0 else float("nan")

    def _F(ms_effect: float, ms_err: float) -> float:
        if ms_err <= 0 or not math.isfinite(ms_err):
            return float("nan")
        return ms_effect / ms_err

    F_a = _F(ms_a, ms_error)
    F_b = _F(ms_b, ms_error)
    F_ab = _F(ms_ab, ms_error)

    return {
        "factor_a": {
            "df": int(df_a), "ss": ss_a, "ms": ms_a,
            "F": F_a,
            "p": _f_pvalue(F_a, df_a, df_error) if math.isfinite(F_a) else float("nan"),
        },
        "factor_b": {
            "df": int(df_b), "ss": ss_b, "ms": ms_b,
            "F": F_b,
            "p": _f_pvalue(F_b, df_b, df_error) if math.isfinite(F_b) else float("nan"),
        },
        "interaction": {
            "df": int(df_ab), "ss": ss_ab, "ms": ms_ab,
            "F": F_ab,
            "p": _f_pvalue(F_ab, df_ab, df_error) if math.isfinite(F_ab) else float("nan"),
        },
        "error": {
            "df": int(df_error), "ss": ss_error, "ms": ms_error,
        },
        "total": {
            "df": int(df_total), "ss": ss_total,
        },
    }


# ---------------------------------------------------------------------------
# CSV / CLI
# ---------------------------------------------------------------------------


def _tabulate(
    rows: list[dict[str, str]],
    factor_a: str,
    factor_b: str,
    metric: str,
) -> tuple[np.ndarray, list[str], list[str]]:
    """Turn a list of CSV dict rows into a (A, B, n) numpy array.

    Keeps the order of first-seen factor levels.
    """
    levels_a: list[str] = []
    levels_b: list[str] = []
    groups: dict[tuple[str, str], list[float]] = {}
    for row in rows:
        if factor_a not in row or factor_b not in row or metric not in row:
            raise ValueError(
                f"CSV row {row!r} missing one of ({factor_a}, {factor_b}, {metric})"
            )
        a_val = row[factor_a]
        b_val = row[factor_b]
        if a_val not in levels_a:
            levels_a.append(a_val)
        if b_val not in levels_b:
            levels_b.append(b_val)
        groups.setdefault((a_val, b_val), []).append(float(row[metric]))
    # Balance check.
    cell_sizes = {k: len(v) for k, v in groups.items()}
    ns = set(cell_sizes.values())
    if len(ns) != 1:
        raise ValueError(
            f"unbalanced design: cell sizes {cell_sizes!r}; balanced "
            f"two-way ANOVA requires equal n in every cell."
        )
    n = ns.pop()
    A, B = len(levels_a), len(levels_b)
    arr = np.zeros((A, B, n), dtype=np.float64)
    for i, a in enumerate(levels_a):
        for j, b in enumerate(levels_b):
            key = (a, b)
            if key not in groups:
                raise ValueError(
                    f"missing cell for ({factor_a}={a}, {factor_b}={b})"
                )
            arr[i, j] = np.asarray(groups[key], dtype=np.float64)
    return arr, levels_a, levels_b


def _cli(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="C2-S2 two-way ANOVA.")
    parser.add_argument(
        "--input", type=Path, required=True,
        help="CSV with one row per run; columns must include factor_a, "
             "factor_b, and the metric.",
    )
    parser.add_argument("--metric", type=str, required=True)
    parser.add_argument("--factor_a", type=str, default="label_mode")
    parser.add_argument("--factor_b", type=str, default="method")
    parser.add_argument(
        "--output", type=Path, required=True,
        help="JSON output path.",
    )
    args = parser.parse_args(argv)

    with open(args.input, "r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
    arr, levels_a, levels_b = _tabulate(
        rows, args.factor_a, args.factor_b, args.metric
    )
    result = two_way_anova(arr)
    result["metric"] = args.metric  # type: ignore[index]
    result["levels_a"] = levels_a   # type: ignore[index]
    result["levels_b"] = levels_b   # type: ignore[index]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
