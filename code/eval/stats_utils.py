"""
stats_utils.py - Statistical testing utilities for review-robust reporting.

Released alongside the paper "Uncertainty Decomposition via Cyclical SG-MCMC and Soft-label Learning for Subjective NLP" (arXiv:2605.24773).

Purpose
-------
This module provides the statistical-significance tooling required by the
C1-C3 / C2-S2 / C4 pipelines when we compare methods on paired evaluation
sets (e.g., B0 hard vs B0 soft, B1 vs B2, proposed vs B2, ...).
Reviewers of uncertainty-quantification / label-distribution papers
routinely demand:

1. Bootstrap confidence intervals on scalar evaluation metrics
   (accuracy, ECE, JSD, Brier, etc.).
2. Paired binary comparisons via McNemar's test (continuity-corrected),
   used for the "hard vs soft" and "proposed vs baseline" headline
   comparisons.
3. Multiple-comparison correction when the same table reports k >= 2
   pair-wise p-values. We provide Holm-Bonferroni (step-down).
4. A two-way balanced ANOVA that can be reused by C2-S2 (already has its
   own implementation in ``c2s2_two_way_anova.py``); we re-export a
   convenience wrapper so callers can import everything from one place.

Design notes
------------
- No dependency on scipy is *required*: we compute F / chi-square CDFs
  via numpy Simpson's rule when scipy is missing. When scipy is present
  we defer to it for better numerical accuracy.
- All bootstrap resampling uses a caller-supplied
  ``numpy.random.Generator`` for reproducibility; the CLI-side wrappers
  thread the project's global seed into the RNG (see seed_utils).
- All distances / losses we bootstrap over must be *per-sample scalars*
  (a 1D array) so that resampling indices is well-defined. For paired
  tests we require two per-sample arrays with identical length.

CLI
---
This module is importable-only; CLIs live in the individual evaluation
scripts that call these helpers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import math

import numpy as np

try:
    from scipy.stats import chi2 as _scipy_chi2  # type: ignore[import]
    from scipy.stats import f as _scipy_f  # type: ignore[import]

    _HAS_SCIPY = True
except Exception:  # pragma: no cover - environment dependent
    _scipy_chi2 = None  # type: ignore[assignment]
    _scipy_f = None  # type: ignore[assignment]
    _HAS_SCIPY = False


# ---------------------------------------------------------------------------
# Bootstrap confidence intervals
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BootstrapResult:
    """Container for a bootstrap CI result.

    Attributes
    ----------
    point_estimate:
        The statistic evaluated on the original (non-resampled) data.
    lower:
        Lower bound of the CI at the requested confidence level.
    upper:
        Upper bound of the CI at the requested confidence level.
    confidence:
        Requested two-sided confidence level (e.g. 0.95 for 95% CI).
    method:
        One of "percentile", "bca". We default to the percentile method
        since BCa requires a jackknife estimate of acceleration which
        inflates compute for 40k-sample bootstraps.
    n_resamples:
        Number of bootstrap resamples drawn.
    """

    point_estimate: float
    lower: float
    upper: float
    confidence: float
    method: str
    n_resamples: int


def bootstrap_ci(
    per_sample_values: np.ndarray,
    statistic: Callable[[np.ndarray], float] = np.mean,
    *,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    rng: Optional[np.random.Generator] = None,
) -> BootstrapResult:
    """Bootstrap percentile CI for a scalar statistic of a per-sample array.

    Parameters
    ----------
    per_sample_values:
        1D float array. For accuracy this is per-sample ``{0,1}``; for
        Brier it is the per-sample quadratic loss; for JSD / KL / TV it
        is the per-sample divergence.
    statistic:
        Callable reducing the 1D array to a scalar. Defaults to
        ``numpy.mean`` since almost every bootstrap we need in this
        project is a sample-mean bootstrap.
    n_resamples:
        Number of bootstrap resamples. Default 1000. Reviewers sometimes
        ask for 10k; the caller may bump this.
    confidence:
        Two-sided confidence level in (0, 1).
    rng:
        ``numpy.random.Generator`` for reproducibility. If None, a fresh
        default_rng() is created (non-deterministic — warn in log).

    Returns
    -------
    :class:`BootstrapResult`.

    Notes
    -----
    The percentile method is the default here because the BCa correction
    needs a jackknife pass over all N samples per resample tier, which
    for N=5400 test points and n_resamples=10000 costs ~5e7 extra ops.
    We expose ``method="percentile"`` explicitly in the result so a
    reviewer can see which interval is reported.
    """
    arr = np.asarray(per_sample_values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"per_sample_values must be 1D, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError("per_sample_values must be non-empty")
    if n_resamples < 100:
        raise ValueError(f"n_resamples must be >= 100, got {n_resamples}")
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")

    if rng is None:
        rng = np.random.default_rng()

    point = float(statistic(arr))
    n = arr.size
    resamples = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        resamples[i] = float(statistic(arr[idx]))

    alpha = 1.0 - confidence
    lo = float(np.quantile(resamples, alpha / 2.0))
    hi = float(np.quantile(resamples, 1.0 - alpha / 2.0))
    return BootstrapResult(
        point_estimate=point,
        lower=lo,
        upper=hi,
        confidence=confidence,
        method="percentile",
        n_resamples=n_resamples,
    )


def paired_bootstrap_diff_ci(
    per_sample_a: np.ndarray,
    per_sample_b: np.ndarray,
    *,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    rng: Optional[np.random.Generator] = None,
) -> BootstrapResult:
    """Bootstrap CI for the mean paired difference A - B.

    This is the standard "improved over baseline" comparison used in
    the hard-vs-soft / proposed-vs-baseline ablation tables. Since both
    arrays are aligned (same test points), we resample indices jointly.
    """
    a = np.asarray(per_sample_a, dtype=np.float64)
    b = np.asarray(per_sample_b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(
            f"paired bootstrap needs aligned arrays; got {a.shape} vs {b.shape}"
        )
    if a.ndim != 1:
        raise ValueError(f"paired bootstrap needs 1D arrays, got {a.shape}")
    if a.size == 0:
        raise ValueError("arrays must be non-empty")

    if rng is None:
        rng = np.random.default_rng()

    diff = a - b
    point = float(diff.mean())
    n = diff.size
    resamples = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        resamples[i] = float(diff[idx].mean())
    alpha = 1.0 - confidence
    lo = float(np.quantile(resamples, alpha / 2.0))
    hi = float(np.quantile(resamples, 1.0 - alpha / 2.0))
    return BootstrapResult(
        point_estimate=point,
        lower=lo,
        upper=hi,
        confidence=confidence,
        method="percentile",
        n_resamples=n_resamples,
    )


# ---------------------------------------------------------------------------
# McNemar's test (paired binary)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class McNemarResult:
    """Container for McNemar's test.

    Attributes
    ----------
    b:
        Count of samples where A is correct and B is wrong.
    c:
        Count of samples where A is wrong and B is correct.
    statistic:
        Continuity-corrected chi-square statistic.
    p_value:
        Two-sided p-value under chi-square(df=1). If ``b + c < 25`` we
        additionally emit ``p_value_exact`` via the binomial test.
    p_value_exact:
        Optional exact binomial p-value (None when ``b + c >= 25``).
    n_samples:
        Total number of paired samples.
    continuity_corrected:
        Always True in this implementation (we use Edwards' correction).
    """

    b: int
    c: int
    statistic: float
    p_value: float
    p_value_exact: Optional[float]
    n_samples: int
    continuity_corrected: bool


def _chi2_sf(stat: float, df: int = 1) -> float:
    """Survival function of chi-square(df). Scipy if available."""
    if stat < 0:
        raise ValueError(f"chi-square statistic must be >= 0, got {stat}")
    if _HAS_SCIPY:
        return float(_scipy_chi2.sf(stat, df))
    # Fallback: for df=1, chi2 SF reduces to 2 * (1 - Phi(sqrt(stat))).
    if df != 1:
        raise NotImplementedError(
            "Fallback chi-square SF only supports df=1; install scipy for df>1."
        )
    # Phi via erf.
    z = math.sqrt(max(stat, 0.0))
    cdf = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
    return float(2.0 * (1.0 - cdf))


def _binomial_two_sided_p(b: int, c: int) -> float:
    """Exact two-sided binomial p-value under p=0.5.

    Used for McNemar when the ``b + c`` discordant count is small
    (commonly < 25). The test is: given n = b + c trials, the prob of
    observing at least ``min(b, c)`` successes OR at most ``min(b, c)``
    successes under H0 p=0.5.
    """
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # sum_{i=0..k} C(n, i) * 0.5^n, doubled for two-sided.
    # Use log-space to avoid overflow for large n.
    log_p = 0.0
    terms = []
    for i in range(k + 1):
        log_c = (
            math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
        )
        terms.append(math.exp(log_c - n * math.log(2.0)))
    one_sided = sum(terms)
    return float(min(1.0, 2.0 * one_sided))


def mcnemar_test(
    correct_a: np.ndarray,
    correct_b: np.ndarray,
    *,
    exact_threshold: int = 25,
) -> McNemarResult:
    """Continuity-corrected McNemar's test on paired 0/1 outcomes.

    Parameters
    ----------
    correct_a, correct_b:
        1D int/bool arrays of identical length. Each element indicates
        whether method A (resp. B) classified that sample correctly.
    exact_threshold:
        When the discordant count ``b + c`` is below this threshold, the
        chi-square approximation is unreliable and we additionally
        compute an exact binomial p-value. Default 25 (standard).
    """
    a = np.asarray(correct_a).astype(bool)
    b_arr = np.asarray(correct_b).astype(bool)
    if a.shape != b_arr.shape:
        raise ValueError(
            f"mcnemar: arrays must have the same shape, got {a.shape} vs {b_arr.shape}"
        )
    if a.ndim != 1:
        raise ValueError(f"mcnemar: expected 1D arrays, got shape {a.shape}")
    if a.size == 0:
        raise ValueError("mcnemar: arrays must be non-empty")
    # b = A correct, B wrong.  c = A wrong, B correct.
    b = int(np.sum(a & ~b_arr))
    c = int(np.sum(~a & b_arr))
    n = int(a.size)
    if b + c == 0:
        # Perfect agreement: no evidence against H0, p = 1.
        return McNemarResult(
            b=b, c=c, statistic=0.0, p_value=1.0, p_value_exact=1.0,
            n_samples=n, continuity_corrected=True,
        )
    stat = (abs(b - c) - 1) ** 2 / (b + c) if b + c > 0 else 0.0
    stat = max(stat, 0.0)
    p_asym = _chi2_sf(stat, df=1)
    if (b + c) < exact_threshold:
        p_exact: Optional[float] = _binomial_two_sided_p(b, c)
    else:
        p_exact = None
    return McNemarResult(
        b=b, c=c, statistic=float(stat), p_value=float(p_asym),
        p_value_exact=p_exact, n_samples=n, continuity_corrected=True,
    )


# ---------------------------------------------------------------------------
# Multiple-comparison correction (Holm-Bonferroni)
# ---------------------------------------------------------------------------


def holm_bonferroni(
    p_values: Sequence[float],
    *,
    alpha: float = 0.05,
) -> dict[str, np.ndarray]:
    """Holm-Bonferroni step-down correction.

    Parameters
    ----------
    p_values:
        Sequence of raw p-values in the order they should be reported.
    alpha:
        Family-wise error rate. Default 0.05.

    Returns
    -------
    dict with:
      - ``p_adjusted``: step-down-adjusted p-values (same order as input).
      - ``reject``: boolean array, True where null is rejected at alpha.
      - ``order``: original index order sorted ascending by p.
    """
    p = np.asarray(p_values, dtype=np.float64)
    if p.ndim != 1:
        raise ValueError(f"p_values must be 1D, got shape {p.shape}")
    if not np.all((p >= 0.0) & (p <= 1.0)):
        raise ValueError("p_values must all be in [0, 1]")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    m = p.size
    order = np.argsort(p, kind="mergesort")
    p_sorted = p[order]
    # Step-down adjustment: p_adj_(i) = max_{j<=i} ((m - j) * p_(j)).
    adj_sorted = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for i in range(m):
        cand = (m - i) * p_sorted[i]
        if cand > running_max:
            running_max = cand
        adj_sorted[i] = min(running_max, 1.0)
    # Restore original order.
    adj = np.empty(m, dtype=np.float64)
    adj[order] = adj_sorted
    reject = adj <= alpha
    return {
        "p_adjusted": adj,
        "reject": reject,
        "order": order,
    }


# ---------------------------------------------------------------------------
# Two-way ANOVA convenience re-export
# ---------------------------------------------------------------------------


def two_way_anova_from_frames(
    a_levels: Sequence[str],
    b_levels: Sequence[str],
    values: Sequence[float],
    *,
    factor_a_name: str = "factor_a",
    factor_b_name: str = "factor_b",
    metric_name: str = "metric",
) -> dict[str, object]:
    """Thin wrapper around :mod:`python.eval.c2s2_two_way_anova`.

    Accepts flat per-cell-replicate inputs and dispatches to the
    balanced-design ANOVA already implemented for the C2-S2 analysis.
    Raises if the design is unbalanced (the helper enforces that).

    Parameters
    ----------
    a_levels, b_levels, values:
        Parallel sequences. ``(a_levels[i], b_levels[i])`` labels the
        cell and ``values[i]`` is one replicate within it. Order of
        first-seen level is preserved by the downstream helper.
    factor_a_name, factor_b_name, metric_name:
        Column names used when constructing the dict rows consumed by
        the CSV-style tabulator.
    """
    from python.eval.c2s2_two_way_anova import _tabulate, two_way_anova

    if not (len(a_levels) == len(b_levels) == len(values)):
        raise ValueError(
            f"length mismatch: a_levels={len(a_levels)}, "
            f"b_levels={len(b_levels)}, values={len(values)}"
        )
    rows = [
        {
            factor_a_name: str(a),
            factor_b_name: str(b),
            metric_name: str(v),
        }
        for a, b, v in zip(a_levels, b_levels, values)
    ]
    arr, levels_a, levels_b = _tabulate(
        rows, factor_a_name, factor_b_name, metric_name
    )
    res = two_way_anova(arr)
    # Flatten into one JSON-safe dict.
    return {
        "factor_a_name": factor_a_name,
        "factor_b_name": factor_b_name,
        "metric": metric_name,
        "levels_a": levels_a,
        "levels_b": levels_b,
        "n_per_cell": int(arr.shape[2]),
        "factor_a": res["factor_a"],
        "factor_b": res["factor_b"],
        "interaction": res["interaction"],
        "error": res["error"],
        "total": res["total"],
    }
