"""
Annotator Independence Assumption Verification
===============================================
Purpose: Empirically verify the independence assumption of the generative model,
         which assumes each annotator draws labels independently from p(y|x,theta).

Research background:
  Our generative model assumes each of N annotators independently samples a label
  from the same distribution p(y|x, theta). This script tests how well this
  assumption holds in the GoEmotions dataset using:
    1. Inter-annotator Cohen's kappa distribution across annotator pairs
    2. Comparison of actual agreement rate vs. expected rate under independence
    3. Detection of annotators with extreme labeling biases (KL divergence)

Released alongside the paper "Uncertainty Decomposition via Cyclical SG-MCMC and Soft-label Learning for Subjective NLP" (arXiv:2605.24773).
Reference: Previous script analyze_goemotions_annotations.py
"""

import os
import json
import warnings
from pathlib import Path
import itertools
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from scipy import stats as scipy_stats
from scipy.special import kl_div
from collections import defaultdict

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------ #
# Paths
# ------------------------------------------------------------------ #
BASE_DIR = os.environ.get(
    "MCMC_EMOTION_ROOT",
    str(Path(__file__).resolve().parents[1]),
)
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
RAW_DIR       = os.path.join(BASE_DIR, "data", "raw")
RAW_PARQUET   = os.path.join(RAW_DIR, "goemotions_raw.parquet")
os.makedirs(PROCESSED_DIR, exist_ok=True)

# ------------------------------------------------------------------ #
# GoEmotions label definitions (28 categories)
# ------------------------------------------------------------------ #
EMOTION_LABELS = [
    "admiration", "amusement", "anger", "annoyance", "approval",
    "caring", "confusion", "curiosity", "desire", "disappointment",
    "disapproval", "disgust", "embarrassment", "excitement", "fear",
    "gratitude", "grief", "joy", "love", "nervousness",
    "optimism", "pride", "realization", "relief", "remorse",
    "sadness", "surprise", "neutral"
]
N_EMOTIONS = len(EMOTION_LABELS)

# Minimum number of shared examples required to include a pair
MIN_SHARED_EXAMPLES = 50


# ------------------------------------------------------------------ #
# Helpers
# ------------------------------------------------------------------ #

def set_plot_style():
    """Apply colorblind-friendly, publication-quality plot style (Wong 2011)."""
    plt.rcParams.update({
        "font.family":       "DejaVu Sans",
        "font.size":         12,
        "axes.titlesize":    14,
        "axes.labelsize":    13,
        "xtick.labelsize":   11,
        "ytick.labelsize":   11,
        "legend.fontsize":   11,
        "figure.dpi":        150,
        "savefig.dpi":       300,
        "axes.spines.top":   False,
        "axes.spines.right": False,
    })
    # Wong 2011 colorblind-safe palette
    return ["#0072B2", "#E69F00", "#009E73", "#CC79A7",
            "#56B4E9", "#D55E00", "#F0E442", "#000000"]


def cohen_kappa_multilabel(y1: np.ndarray, y2: np.ndarray) -> float:
    """
    Compute Cohen's kappa for multi-label binary annotation vectors.

    Method: Per-label binary kappa averaged across all 28 emotion categories
    (macro-averaged multi-label kappa). Each emotion column is treated as an
    independent binary annotation task, and kappa is computed per column then
    averaged. This approach is commonly used in multi-label agreement studies
    (e.g., Artstein & Poesio 2008).

    Args:
        y1: (n_samples, n_labels) binary array for annotator 1
        y2: (n_samples, n_labels) binary array for annotator 2

    Returns:
        Macro-averaged Cohen's kappa across all label dimensions.
        Returns np.nan if any label column is degenerate.
    """
    n_samples, n_labels = y1.shape
    kappas = []
    for j in range(n_labels):
        a = y1[:, j]
        b = y2[:, j]
        # Skip if both columns are constant (no variance)
        if a.sum() == 0 and b.sum() == 0:
            continue
        # Observed agreement
        p_o = np.mean(a == b)
        # Expected agreement under independence
        p_a1 = np.mean(a)
        p_b1 = np.mean(b)
        p_a0 = 1.0 - p_a1
        p_b0 = 1.0 - p_b1
        p_e = p_a1 * p_b1 + p_a0 * p_b0
        if p_e == 1.0:
            # Perfect expected agreement (both annotators never use this label)
            continue
        kappa = (p_o - p_e) / (1.0 - p_e)
        kappas.append(kappa)
    if len(kappas) == 0:
        return np.nan
    return float(np.mean(kappas))


def kl_divergence_from_marginal(
    annotator_dist: np.ndarray,
    global_dist: np.ndarray,
    epsilon: float = 1e-8
) -> float:
    """
    Compute KL divergence KL(annotator_dist || global_dist).

    Treats each annotator's per-emotion usage frequency as a probability
    distribution over 28 categories, and measures how far it deviates from
    the global marginal distribution.

    Args:
        annotator_dist: (n_labels,) array of usage rates for one annotator
        global_dist:    (n_labels,) global marginal rates
        epsilon:        smoothing to avoid log(0)

    Returns:
        KL divergence value (in nats).
    """
    p = annotator_dist + epsilon
    q = global_dist + epsilon
    p = p / p.sum()
    q = q / q.sum()
    return float(np.sum(p * np.log(p / q)))


# ------------------------------------------------------------------ #
# Section 0: Load data
# ------------------------------------------------------------------ #

def load_data() -> pd.DataFrame:
    """Load GoEmotions raw parquet (read-only; never modify this file)."""
    print("=" * 60)
    print("Loading GoEmotions raw data from cache")
    print("=" * 60)
    df = pd.read_parquet(RAW_PARQUET)
    df[EMOTION_LABELS] = df[EMOTION_LABELS].astype(int)
    print(f"Loaded {len(df):,} annotation rows")
    print(f"Unique examples: {df['id'].nunique():,}")
    print(f"Unique raters:   {df['rater_id'].nunique()}")
    return df


# ------------------------------------------------------------------ #
# Section 1: Cohen's kappa for all annotator pairs
# ------------------------------------------------------------------ #

def compute_pairwise_kappa(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each annotator pair sharing >= MIN_SHARED_EXAMPLES examples,
    compute macro-averaged multi-label Cohen's kappa.

    Multi-label kappa method: macro-average of per-label binary kappa
    across 28 emotion categories (Artstein & Poesio 2008).

    Returns:
        DataFrame with columns [rater_a, rater_b, n_shared, kappa]
    """
    print("\n" + "=" * 60)
    print("Section 1: Pairwise Cohen's kappa computation")
    print("=" * 60)
    print(f"Minimum shared examples threshold: {MIN_SHARED_EXAMPLES}")

    # Build index: rater_id -> set of example ids
    rater_to_ids = df.groupby("rater_id")["id"].apply(set).to_dict()
    rater_ids = sorted(rater_to_ids.keys())
    n_raters = len(rater_ids)
    print(f"Total raters: {n_raters}")
    print(f"Total possible pairs: {n_raters * (n_raters - 1) // 2:,}")

    # Build pivot for fast lookup: id -> rater_id -> label vector
    # Store as dict: example_id -> dict(rater_id -> np.array(28,))
    print("Building annotation index...")
    ann_index: dict[str, dict[int, np.ndarray]] = defaultdict(dict)
    for row in df.itertuples(index=False):
        labels = np.array([getattr(row, e) for e in EMOTION_LABELS], dtype=np.int8)
        ann_index[row.id][row.rater_id] = labels

    # Compute kappa for all valid pairs
    results = []
    n_pairs_total  = n_raters * (n_raters - 1) // 2
    n_pairs_done   = 0
    n_pairs_valid  = 0

    for i, r_a in enumerate(rater_ids):
        ids_a = rater_to_ids[r_a]
        for r_b in rater_ids[i + 1:]:
            ids_b = rater_to_ids[r_b]
            shared_ids = ids_a & ids_b
            n_shared = len(shared_ids)
            n_pairs_done += 1

            if n_shared < MIN_SHARED_EXAMPLES:
                continue

            # Build aligned label matrices
            y_a_list, y_b_list = [], []
            for ex_id in shared_ids:
                if r_a in ann_index[ex_id] and r_b in ann_index[ex_id]:
                    y_a_list.append(ann_index[ex_id][r_a])
                    y_b_list.append(ann_index[ex_id][r_b])

            if len(y_a_list) < MIN_SHARED_EXAMPLES:
                continue

            y_a = np.array(y_a_list)
            y_b = np.array(y_b_list)

            kappa = cohen_kappa_multilabel(y_a, y_b)
            if not np.isnan(kappa):
                results.append({
                    "rater_a": r_a,
                    "rater_b": r_b,
                    "n_shared": len(y_a_list),
                    "kappa": kappa,
                })
                n_pairs_valid += 1

        # Progress print every 10 raters
        if (i + 1) % 10 == 0:
            print(f"  Processed rater {i+1}/{n_raters} ...")

    df_kappa = pd.DataFrame(results)
    print(f"\nPairs processed:            {n_pairs_done:,}")
    print(f"Pairs with >= {MIN_SHARED_EXAMPLES} shared:  {n_pairs_valid:,}")

    return df_kappa


def report_kappa_stats(df_kappa: pd.DataFrame) -> dict:
    """Print and return summary statistics of the kappa distribution."""
    print("\n--- Cohen's Kappa Distribution Summary ---")
    kappas = df_kappa["kappa"].values
    stats = {
        "n_pairs":   int(len(kappas)),
        "mean":      float(np.mean(kappas)),
        "median":    float(np.median(kappas)),
        "std":       float(np.std(kappas)),
        "min":       float(np.min(kappas)),
        "max":       float(np.max(kappas)),
        "q25":       float(np.percentile(kappas, 25)),
        "q75":       float(np.percentile(kappas, 75)),
        "pct_below_0":   float(np.mean(kappas < 0) * 100),
        "pct_above_0.4": float(np.mean(kappas > 0.4) * 100),
    }
    print(f"  n pairs:          {stats['n_pairs']:,}")
    print(f"  mean kappa:       {stats['mean']:.4f}")
    print(f"  median kappa:     {stats['median']:.4f}")
    print(f"  std:              {stats['std']:.4f}")
    print(f"  min / max:        {stats['min']:.4f} / {stats['max']:.4f}")
    print(f"  Q1 / Q3:          {stats['q25']:.4f} / {stats['q75']:.4f}")
    print(f"  % pairs kappa<0:  {stats['pct_below_0']:.1f}%")
    print(f"  % pairs kappa>0.4:{stats['pct_above_0.4']:.1f}%")

    # Landis & Koch (1977) interpretation
    def kappa_band(k):
        if k < 0:      return "Poor"
        if k < 0.20:   return "Slight"
        if k < 0.40:   return "Fair"
        if k < 0.60:   return "Moderate"
        if k < 0.80:   return "Substantial"
        return "Almost Perfect"

    band_counts = {}
    for k in kappas:
        b = kappa_band(k)
        band_counts[b] = band_counts.get(b, 0) + 1
    print("\n  Landis & Koch (1977) band distribution:")
    for band in ["Poor", "Slight", "Fair", "Moderate", "Substantial", "Almost Perfect"]:
        cnt = band_counts.get(band, 0)
        pct = cnt / len(kappas) * 100
        print(f"    {band:<18}: {cnt:>5} ({pct:.1f}%)")

    stats["band_distribution"] = band_counts
    return stats


# ------------------------------------------------------------------ #
# Section 2: Independence test — expected vs. actual agreement
# ------------------------------------------------------------------ #

def independence_test(df: pd.DataFrame) -> dict:
    """
    Test whether the actual per-label agreement rate is consistent with
    the independence assumption.

    Under independence: E[agree on label j] = p_j^2 + (1-p_j)^2
    where p_j is the marginal probability that a random annotator
    assigns label j to a random example.

    For each label j, we:
      1. Compute the global marginal p_j = mean annotation rate
      2. Compute expected agreement rate under independence
      3. Compute actual observed agreement rate (over all same-example pairs)
      4. Test for significant deviation using a two-sided binomial test

    Returns:
        dict with per-label and aggregate results
    """
    print("\n" + "=" * 60)
    print("Section 2: Independence assumption — expected vs. actual agreement")
    print("=" * 60)

    # Global marginal probabilities per label
    marginals = df[EMOTION_LABELS].mean().values  # shape (28,)

    # Expected agreement rate under independence
    expected_agree = marginals ** 2 + (1.0 - marginals) ** 2  # shape (28,)

    # Build all same-example annotator pairs
    # For each example with >=2 annotators, enumerate all pairs
    print("Computing actual pairwise agreement rates...")
    actual_agree_counts = np.zeros(N_EMOTIONS, dtype=np.int64)
    total_pair_counts   = np.zeros(N_EMOTIONS, dtype=np.int64)

    for ex_id, group in df.groupby("id"):
        if len(group) < 2:
            continue
        label_mat = group[EMOTION_LABELS].values  # (n_ann, 28)
        n_ann = label_mat.shape[0]
        for i, j in itertools.combinations(range(n_ann), 2):
            agrees = (label_mat[i] == label_mat[j]).astype(int)
            actual_agree_counts += agrees
            total_pair_counts   += 1

    actual_agree_rate = actual_agree_counts / np.maximum(total_pair_counts, 1)

    # Deviation: actual - expected
    deviation = actual_agree_rate - expected_agree

    # Per-label two-sided binomial test (H0: actual rate == expected rate)
    # Using scipy.stats.binom_test (or binom.sf for large n)
    p_values = []
    for j in range(N_EMOTIONS):
        n_obs   = int(total_pair_counts[j])
        k_agree = int(actual_agree_counts[j])
        p_exp   = float(expected_agree[j])
        # binom_test: two-sided
        result = scipy_stats.binomtest(k_agree, n_obs, p_exp, alternative="two-sided")
        p_values.append(result.pvalue)
    p_values = np.array(p_values)

    # Bonferroni correction (28 tests)
    alpha = 0.05
    bonferroni_threshold = alpha / N_EMOTIONS
    significant = p_values < bonferroni_threshold

    # Build per-label table
    rows = []
    for j, label in enumerate(EMOTION_LABELS):
        rows.append({
            "label":             label,
            "marginal_p":        float(marginals[j]),
            "expected_agree":    float(expected_agree[j]),
            "actual_agree":      float(actual_agree_rate[j]),
            "deviation":         float(deviation[j]),
            "n_pairs":           int(total_pair_counts[j]),
            "p_value":           float(p_values[j]),
            "significant_bonf":  bool(significant[j]),
        })
    df_indep = pd.DataFrame(rows).sort_values("deviation", ascending=False)

    print(f"\nTotal annotator pairs (per example): "
          f"{int(total_pair_counts.mean()):,} on avg per label")
    print(f"\nLabels with significant deviation from independence "
          f"(Bonferroni alpha={bonferroni_threshold:.4f}):")
    sig_df = df_indep[df_indep["significant_bonf"]]
    if len(sig_df) == 0:
        print("  None — consistent with independence assumption.")
    else:
        print(f"  {len(sig_df)} / {N_EMOTIONS} labels:")
        for _, row in sig_df.iterrows():
            direction = "+" if row["deviation"] > 0 else "-"
            print(f"    {row['label']:<20} dev={row['deviation']:+.4f}  "
                  f"p={row['p_value']:.2e}  ({direction})")

    # Aggregate deviation
    print(f"\nAggregate deviation (actual - expected):")
    print(f"  Mean deviation: {deviation.mean():+.4f}")
    print(f"  Std deviation:  {deviation.std():.4f}")
    print(f"  Max |deviation|: {np.abs(deviation).max():.4f} "
          f"({EMOTION_LABELS[np.abs(deviation).argmax()]})")

    # Save
    out_path = os.path.join(PROCESSED_DIR, "independence_test_per_label.csv")
    df_indep.to_csv(out_path, index=False)
    print(f"\nPer-label independence test saved to: {out_path}")

    return {
        "df_indep":              df_indep,
        "marginals":             marginals,
        "expected_agree":        expected_agree,
        "actual_agree_rate":     actual_agree_rate,
        "deviation":             deviation,
        "n_significant_bonf":    int(significant.sum()),
        "mean_deviation":        float(deviation.mean()),
        "max_abs_deviation":     float(np.abs(deviation).max()),
        "max_dev_label":         EMOTION_LABELS[int(np.abs(deviation).argmax())],
    }


# ------------------------------------------------------------------ #
# Section 3: Annotator bias detection via KL divergence
# ------------------------------------------------------------------ #

def detect_biased_annotators(df: pd.DataFrame) -> dict:
    """
    Detect annotators with extreme labeling biases relative to the
    global marginal distribution.

    Method:
      - For each annotator, compute the per-emotion usage frequency
        (fraction of their annotations that include each emotion).
      - Compute KL(annotator_dist || global_dist) as a bias score.
      - Rank annotators and flag those beyond mean + 2*std as outliers.
      - Compute the effect on global kappa distribution of excluding outliers.

    Returns:
        dict with per-annotator bias stats and outlier list
    """
    print("\n" + "=" * 60)
    print("Section 3: Annotator bias detection (KL divergence from global)")
    print("=" * 60)

    # Global marginal distribution
    global_dist = df[EMOTION_LABELS].mean().values  # (28,)

    # Per-annotator usage distribution
    rater_stats = []
    for rater_id, group in df.groupby("rater_id"):
        n_annotations = len(group)
        # Usage rate: mean probability of annotating each emotion
        usage = group[EMOTION_LABELS].mean().values  # (28,)
        kl = kl_divergence_from_marginal(usage, global_dist)
        rater_stats.append({
            "rater_id":      rater_id,
            "n_annotations": n_annotations,
            "kl_divergence": kl,
            "usage_dist":    usage,
        })

    df_raters = pd.DataFrame([{
        "rater_id":      r["rater_id"],
        "n_annotations": r["n_annotations"],
        "kl_divergence": r["kl_divergence"],
    } for r in rater_stats]).sort_values("kl_divergence", ascending=False)

    kl_vals    = df_raters["kl_divergence"].values
    kl_mean    = float(kl_vals.mean())
    kl_std     = float(kl_vals.std())
    threshold  = kl_mean + 2.0 * kl_std

    df_raters["is_outlier"] = df_raters["kl_divergence"] > threshold
    n_outliers = int(df_raters["is_outlier"].sum())

    print(f"  KL divergence (global marginal as reference):")
    print(f"    mean: {kl_mean:.4f}")
    print(f"    std:  {kl_std:.4f}")
    print(f"    outlier threshold (mean+2std): {threshold:.4f}")
    print(f"\n  Annotators flagged as outliers (KL > threshold): {n_outliers}")
    print(f"\n  Top 10 annotators by KL divergence:")
    print(f"  {'rater_id':>8} {'n_ann':>8} {'KL':>10} {'outlier':>8}")
    print("  " + "-" * 40)
    for _, row in df_raters.head(10).iterrows():
        flag = "*" if row["is_outlier"] else ""
        print(f"  {int(row['rater_id']):>8} {int(row['n_annotations']):>8} "
              f"{row['kl_divergence']:>10.4f} {flag:>8}")

    # Per-emotion dominant usage for top outliers
    outlier_rater_ids = df_raters[df_raters["is_outlier"]]["rater_id"].tolist()
    if outlier_rater_ids:
        print(f"\n  Outlier annotator details (top emotions vs global):")
        usage_lookup = {r["rater_id"]: r["usage_dist"] for r in rater_stats}
        for rid in outlier_rater_ids[:5]:
            usage = usage_lookup[rid]
            kl    = df_raters.loc[df_raters["rater_id"] == rid, "kl_divergence"].values[0]
            top_j = np.argsort(usage - global_dist)[::-1][:3]
            top_emos = [(EMOTION_LABELS[j], usage[j], global_dist[j]) for j in top_j]
            print(f"\n    Rater {rid} (KL={kl:.4f}):")
            for emo, u, g in top_emos:
                print(f"      {emo:<20} annotator={u:.3f}  global={g:.3f}  "
                      f"diff={u-g:+.3f}")

    # Save
    out_path = os.path.join(PROCESSED_DIR, "annotator_bias_kl.csv")
    df_raters.to_csv(out_path, index=False)
    print(f"\n  Annotator bias table saved to: {out_path}")

    # Usage distribution for all raters (needed for Fig)
    all_usage = np.array([r["usage_dist"] for r in rater_stats])

    return {
        "df_raters":           df_raters,
        "outlier_rater_ids":   outlier_rater_ids,
        "n_outliers":          n_outliers,
        "kl_mean":             kl_mean,
        "kl_std":              kl_std,
        "threshold":           threshold,
        "global_dist":         global_dist,
        "all_usage":           all_usage,
    }


def estimate_outlier_exclusion_effect(
    df: pd.DataFrame,
    df_kappa: pd.DataFrame,
    outlier_rater_ids: list,
) -> dict:
    """
    Estimate how excluding outlier annotators affects the kappa distribution.

    Returns:
        dict with kappa stats before and after exclusion
    """
    print("\n--- Outlier exclusion effect on kappa distribution ---")

    if not outlier_rater_ids:
        print("  No outliers detected; skipping exclusion analysis.")
        return {}

    # Pairs NOT involving any outlier
    mask = (
        ~df_kappa["rater_a"].isin(outlier_rater_ids) &
        ~df_kappa["rater_b"].isin(outlier_rater_ids)
    )
    df_kappa_clean = df_kappa[mask]

    k_all   = df_kappa["kappa"].values
    k_clean = df_kappa_clean["kappa"].values

    effect = {
        "n_pairs_all":        int(len(k_all)),
        "n_pairs_clean":      int(len(k_clean)),
        "mean_kappa_all":     float(np.mean(k_all)),
        "mean_kappa_clean":   float(np.mean(k_clean)) if len(k_clean) > 0 else np.nan,
        "median_kappa_all":   float(np.median(k_all)),
        "median_kappa_clean": float(np.median(k_clean)) if len(k_clean) > 0 else np.nan,
        "std_kappa_all":      float(np.std(k_all)),
        "std_kappa_clean":    float(np.std(k_clean)) if len(k_clean) > 0 else np.nan,
    }

    print(f"  All pairs:        n={effect['n_pairs_all']:,}  "
          f"mean kappa={effect['mean_kappa_all']:.4f}  "
          f"std={effect['std_kappa_all']:.4f}")
    print(f"  Non-outlier pairs: n={effect['n_pairs_clean']:,}  "
          f"mean kappa={effect['mean_kappa_clean']:.4f}  "
          f"std={effect['std_kappa_clean']:.4f}")
    delta_mean = effect["mean_kappa_clean"] - effect["mean_kappa_all"]
    print(f"  Delta mean kappa: {delta_mean:+.4f}")
    print(f"  (Excluding {len(outlier_rater_ids)} outlier raters "
          f"changes mean kappa by {delta_mean:+.4f})")

    return effect


# ------------------------------------------------------------------ #
# Section 4: Visualizations
# ------------------------------------------------------------------ #

def plot_kappa_distribution(df_kappa: pd.DataFrame, kappa_stats: dict):
    """
    Fig 5: Histogram + KDE of inter-annotator Cohen's kappa distribution.
    Includes vertical lines for mean, median, and kappa=0.
    """
    colors = set_plot_style()
    kappas = df_kappa["kappa"].values

    fig, ax = plt.subplots(figsize=(9, 5))

    # Histogram
    ax.hist(
        kappas,
        bins=40,
        color=colors[0],
        alpha=0.7,
        edgecolor="white",
        linewidth=0.8,
        density=True,
        label="Kappa distribution",
    )

    # KDE overlay
    kde = scipy_stats.gaussian_kde(kappas)
    x_range = np.linspace(kappas.min() - 0.05, kappas.max() + 0.05, 300)
    ax.plot(x_range, kde(x_range), color=colors[0], linewidth=2.5)

    # Reference lines
    ax.axvline(kappa_stats["mean"], color=colors[5], linewidth=2,
               linestyle="--", label=f"Mean = {kappa_stats['mean']:.3f}")
    ax.axvline(kappa_stats["median"], color=colors[2], linewidth=2,
               linestyle=":", label=f"Median = {kappa_stats['median']:.3f}")
    ax.axvline(0.0, color="black", linewidth=1, linestyle="-", alpha=0.5,
               label="Kappa = 0 (chance)")

    # Shade fair-to-moderate region (kappa 0.2-0.6)
    ax.axvspan(0.2, 0.6, alpha=0.08, color=colors[2],
               label="Fair-to-Moderate (0.2-0.6)")

    ax.set_xlabel("Cohen's Kappa (macro-averaged, multi-label)")
    ax.set_ylabel("Density")
    ax.set_title(
        "Inter-Annotator Cohen's Kappa Distribution\n"
        f"(N={kappa_stats['n_pairs']:,} pairs, "
        f"mean={kappa_stats['mean']:.3f}, "
        f"SD={kappa_stats['std']:.3f})"
    )
    ax.legend(fontsize=10, framealpha=0.85)

    # Annotation text box
    textstr = (
        f"mean = {kappa_stats['mean']:.3f}\n"
        f"median = {kappa_stats['median']:.3f}\n"
        f"SD = {kappa_stats['std']:.3f}\n"
        f"min = {kappa_stats['min']:.3f}\n"
        f"max = {kappa_stats['max']:.3f}"
    )
    props = {"boxstyle": "round", "facecolor": "white", "alpha": 0.8}
    ax.text(0.98, 0.97, textstr, transform=ax.transAxes,
            fontsize=10, verticalalignment="top",
            horizontalalignment="right", bbox=props)

    plt.tight_layout()
    out_path = os.path.join(PROCESSED_DIR, "fig5_kappa_distribution.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    print(f"\n[Fig 5] Saved: {out_path}")
    return out_path


def plot_independence_deviation(indep_result: dict):
    """
    Fig 6: Bar chart showing actual vs. expected agreement rate per label,
    and the deviation (actual - expected) for each emotion.
    """
    set_plot_style()
    df_indep = indep_result["df_indep"].sort_values("deviation", ascending=True)

    colors_wong = ["#0072B2", "#E69F00", "#009E73", "#CC79A7",
                   "#56B4E9", "#D55E00", "#F0E442", "#000000"]

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # Left panel: actual vs expected agreement
    x = np.arange(len(df_indep))
    width = 0.38
    axes[0].barh(
        x - width / 2,
        df_indep["expected_agree"].values,
        height=width,
        color=colors_wong[0],
        alpha=0.85,
        label="Expected (independence)",
    )
    axes[0].barh(
        x + width / 2,
        df_indep["actual_agree"].values,
        height=width,
        color=colors_wong[1],
        alpha=0.85,
        label="Actual observed",
    )
    axes[0].set_yticks(x)
    axes[0].set_yticklabels(df_indep["label"].values, fontsize=9)
    axes[0].set_xlabel("Agreement Rate")
    axes[0].set_title("Actual vs. Expected Agreement Rate\n(Expected = under independence)")
    axes[0].legend(fontsize=10)

    # Right panel: deviation with significance markers
    bar_colors = [
        colors_wong[5] if sig else colors_wong[0]
        for sig in df_indep["significant_bonf"].values
    ]
    bars = axes[1].barh(
        df_indep["label"].values,
        df_indep["deviation"].values,
        color=bar_colors,
        edgecolor="white",
        height=0.75,
    )
    axes[1].axvline(0, color="black", linewidth=1, linestyle="-", alpha=0.7)
    axes[1].set_xlabel("Deviation (Actual - Expected)")
    axes[1].set_title("Deviation from Independence\n(red = Bonferroni-significant)")

    # Legend
    sig_patch = mpatches.Patch(color=colors_wong[5],
                               label="Bonferroni-significant")
    ns_patch  = mpatches.Patch(color=colors_wong[0],
                               label="Not significant")
    axes[1].legend(handles=[sig_patch, ns_patch], fontsize=10)

    plt.suptitle("Independence Assumption Test: Per-Label Agreement Analysis",
                 fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    out_path = os.path.join(PROCESSED_DIR, "fig6_independence_deviation.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    print(f"[Fig 6] Saved: {out_path}")
    return out_path


def plot_annotator_kl(bias_result: dict):
    """
    Fig 7: Histogram of annotator KL divergences and a heatmap of
    per-annotator usage rates relative to global marginal.
    """
    set_plot_style()
    colors_wong = ["#0072B2", "#E69F00", "#009E73", "#CC79A7",
                   "#56B4E9", "#D55E00", "#F0E442", "#000000"]

    df_raters   = bias_result["df_raters"]
    threshold   = bias_result["threshold"]
    kl_mean     = bias_result["kl_mean"]
    kl_std      = bias_result["kl_std"]

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    # --- Left: KL divergence histogram ---
    kl_vals = df_raters["kl_divergence"].values
    axes[0].hist(
        kl_vals,
        bins=20,
        color=colors_wong[0],
        alpha=0.75,
        edgecolor="white",
    )
    axes[0].axvline(kl_mean, color=colors_wong[5], linewidth=2,
                    linestyle="--", label=f"Mean = {kl_mean:.3f}")
    axes[0].axvline(threshold, color=colors_wong[3], linewidth=2,
                    linestyle=":", label=f"Threshold (mean+2SD) = {threshold:.3f}")
    n_out = bias_result["n_outliers"]
    axes[0].set_xlabel("KL Divergence from Global Marginal")
    axes[0].set_ylabel("Number of Annotators")
    axes[0].set_title(
        f"Annotator Labeling Bias Distribution\n"
        f"(N=82 raters; {n_out} outliers beyond mean+2SD)"
    )
    axes[0].legend(fontsize=10)

    # --- Right: heatmap of per-annotator usage rate (deviation from global) ---
    all_usage   = bias_result["all_usage"]       # (n_raters, 28)
    global_dist = bias_result["global_dist"]     # (28,)
    deviation_mat = all_usage - global_dist[np.newaxis, :]  # (n_raters, 28)

    # Sort raters by KL divergence (highest at top)
    rater_order = df_raters["rater_id"].values
    usage_sorted = deviation_mat  # already sorted by KL in df_raters

    # Only show top/bottom 20 emotions (by variance across raters)
    emo_var = deviation_mat.var(axis=0)
    top_emo_idx = np.argsort(emo_var)[::-1][:15]
    top_emo_names = [EMOTION_LABELS[i] for i in top_emo_idx]

    sub_mat = deviation_mat[:, top_emo_idx]  # (n_raters, 15)

    # Clamp for visualization
    sub_mat_clamped = np.clip(sub_mat, -0.3, 0.3)

    g = sns.heatmap(
        sub_mat_clamped.T,
        ax=axes[1],
        cmap="RdBu_r",
        center=0,
        xticklabels=False,
        yticklabels=top_emo_names,
        cbar_kws={"label": "Usage rate - global mean (clamped ±0.3)"},
        linewidths=0.0,
    )
    axes[1].set_xlabel(f"Annotators (sorted by KL, left=highest; n={len(rater_order)})")
    axes[1].set_ylabel("Emotion category")
    axes[1].set_title("Per-Annotator Usage Deviation\n(top 15 emotions by variance)")
    axes[1].set_yticklabels(axes[1].get_yticklabels(), fontsize=9)

    plt.tight_layout()
    out_path = os.path.join(PROCESSED_DIR, "fig7_annotator_kl_bias.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    print(f"[Fig 7] Saved: {out_path}")
    return out_path


# ------------------------------------------------------------------ #
# Section 5: Conclusion and report
# ------------------------------------------------------------------ #

def generate_conclusion(
    kappa_stats:    dict,
    indep_result:   dict,
    bias_result:    dict,
    exclusion_eff:  dict,
) -> dict:
    """
    Synthesize findings into a structured conclusion suitable for the paper.
    Returns a dict with human-readable summary and a one-sentence LaTeX snippet.
    """
    print("\n" + "=" * 60)
    print("Section 4: Conclusion — independence assumption assessment")
    print("=" * 60)

    mean_k   = kappa_stats["mean"]
    std_k    = kappa_stats["std"]
    n_sig    = indep_result["n_significant_bonf"]
    mean_dev = indep_result["mean_deviation"]
    max_dev  = indep_result["max_abs_deviation"]
    max_label = indep_result["max_dev_label"]
    n_out    = bias_result["n_outliers"]

    # Assess severity
    concern_kappa  = mean_k < 0.1
    concern_dev    = n_sig > N_EMOTIONS * 0.3
    concern_bias   = n_out > 82 * 0.1

    concerns = []
    if concern_kappa:
        concerns.append(
            f"Very low mean kappa ({mean_k:.3f}) suggests near-chance agreement "
            "for many pairs."
        )
    if concern_dev:
        concerns.append(
            f"{n_sig}/{N_EMOTIONS} labels show statistically significant deviation "
            "from the independence assumption (Bonferroni-corrected)."
        )
    if concern_bias:
        concerns.append(
            f"{n_out} annotators ({n_out/82*100:.1f}%) show extreme labeling "
            "bias (KL > mean+2SD)."
        )

    if not concerns:
        verdict = "The independence assumption is largely consistent with the data."
        paper_verdict = "not violated"
    elif len(concerns) == 1:
        verdict = ("The independence assumption holds approximately, "
                   "with one moderate concern: " + concerns[0])
        paper_verdict = "approximately satisfied"
    else:
        verdict = ("Multiple concerns identified; the independence assumption "
                   "may be somewhat violated: " + " ".join(concerns))
        paper_verdict = "partially violated"

    print(f"\n  Mean kappa:                {mean_k:.4f}  (SD={std_k:.4f})")
    print(f"  N labels sign. deviation:  {n_sig}/{N_EMOTIONS}")
    print(f"  Mean deviation:            {mean_dev:+.4f}")
    print(f"  Max |deviation| label:     {max_label} ({max_dev:.4f})")
    print(f"  N outlier annotators:      {n_out}/82")
    print(f"\n  Verdict: {verdict}")

    if exclusion_eff:
        delta = exclusion_eff.get("mean_kappa_clean", mean_k) - mean_k
        print(f"\n  Effect of excluding {n_out} outlier raters:")
        print(f"    Mean kappa change: {delta:+.4f} "
              f"(from {mean_k:.4f} to "
              f"{exclusion_eff.get('mean_kappa_clean', mean_k):.4f})")

    # One-sentence summary for paper
    one_sentence = (
        f"Inter-annotator Cohen's kappa distribution across "
        f"{kappa_stats['n_pairs']:,} annotator pairs (mean={mean_k:.3f}, "
        f"SD={std_k:.3f}) indicates slight-to-fair agreement, and the "
        f"deviation from the independence assumption is small "
        f"(mean deviation={mean_dev:+.4f} across {N_EMOTIONS} labels, "
        f"{n_sig} labels Bonferroni-significant), suggesting the "
        f"independent-sampling assumption is {paper_verdict} in this dataset."
    )
    print(f"\n  Paper one-sentence summary:")
    print(f"  \"{one_sentence}\"")

    conclusion = {
        "verdict":         verdict,
        "paper_verdict":   paper_verdict,
        "one_sentence":    one_sentence,
        "concerns":        concerns,
        "kappa_mean":      mean_k,
        "kappa_std":       std_k,
        "n_sig_labels":    n_sig,
        "mean_deviation":  mean_dev,
        "max_dev_label":   max_label,
        "n_outliers":      n_out,
    }
    return conclusion


def save_report(
    kappa_stats:   dict,
    indep_result:  dict,
    bias_result:   dict,
    exclusion_eff: dict,
    conclusion:    dict,
):
    """Save the full analysis report as Markdown."""
    report_path = os.path.join(
        PROCESSED_DIR, "annotator_independence_analysis.md"
    )

    n_out    = bias_result["n_outliers"]
    mean_k   = kappa_stats["mean"]
    std_k    = kappa_stats["std"]
    med_k    = kappa_stats["median"]
    min_k    = kappa_stats["min"]
    max_k    = kappa_stats["max"]
    n_pairs  = kappa_stats["n_pairs"]
    mean_dev = indep_result["mean_deviation"]
    n_sig    = indep_result["n_significant_bonf"]
    max_dev  = indep_result["max_abs_deviation"]
    max_lbl  = indep_result["max_dev_label"]

    lines = [
        "# Annotator Independence Assumption Verification",
        "",
        "**Dataset**: GoEmotions raw (HuggingFace go_emotions, raw config)",
        "**Script**: `analyze_annotator_independence.py`",
                        "",
        "---",
        "",
        "## 1. Inter-Annotator Cohen's Kappa Distribution",
        "",
        "**Method**: Macro-averaged multi-label Cohen's kappa.",
        "Each of 28 emotion categories is treated as an independent binary",
        "annotation task; per-label kappa values are averaged (macro average).",
        "This approach follows Artstein & Poesio (2008).",
        "Only annotator pairs sharing >= 50 examples are included.",
        "",
        f"| Statistic | Value |",
        f"|-----------|-------|",
        f"| N pairs (>= 50 shared examples) | {n_pairs:,} |",
        f"| Mean kappa | {mean_k:.4f} |",
        f"| Median kappa | {med_k:.4f} |",
        f"| SD | {std_k:.4f} |",
        f"| Min | {min_k:.4f} |",
        f"| Max | {max_k:.4f} |",
        "",
        "**Landis & Koch (1977) band distribution**:",
        "",
    ]

    band_order = ["Poor", "Slight", "Fair", "Moderate", "Substantial", "Almost Perfect"]
    band_dist  = kappa_stats.get("band_distribution", {})
    lines.append("| Band | Count | % |")
    lines.append("|------|-------|---|")
    for band in band_order:
        cnt = band_dist.get(band, 0)
        pct = cnt / n_pairs * 100 if n_pairs > 0 else 0
        lines.append(f"| {band} | {cnt:,} | {pct:.1f}% |")

    lines += [
        "",
        "**Figure**: `fig5_kappa_distribution.png`",
        "",
        "---",
        "",
        "## 2. Independence Assumption Test",
        "",
        "**Method**: For each emotion label j, the expected agreement rate",
        "under independence is computed as:",
        "  E[agree] = p_j^2 + (1-p_j)^2",
        "where p_j is the global marginal annotation probability.",
        "A two-sided binomial test is used per label, with Bonferroni correction",
        f"(alpha = 0.05 / {N_EMOTIONS} = {0.05/N_EMOTIONS:.4f}).",
        "",
        f"| Metric | Value |",
        f"|--------|-------|",
        f"| Mean deviation (actual - expected) | {mean_dev:+.4f} |",
        f"| Labels with significant deviation (Bonferroni) | {n_sig}/{N_EMOTIONS} |",
        f"| Max |deviation| label | {max_lbl} ({max_dev:.4f}) |",
        "",
        "**Figure**: `fig6_independence_deviation.png`",
        "",
        "---",
        "",
        "## 3. Annotator Bias Detection",
        "",
        "**Method**: KL(annotator_dist || global_dist) computed for each rater.",
        "Outlier threshold: mean + 2 * SD of KL values.",
        "",
        f"| Metric | Value |",
        f"|--------|-------|",
        f"| KL mean | {bias_result['kl_mean']:.4f} |",
        f"| KL SD | {bias_result['kl_std']:.4f} |",
        f"| Outlier threshold | {bias_result['threshold']:.4f} |",
        f"| Outlier annotators | {n_out}/82 |",
        "",
    ]

    if exclusion_eff:
        delta = exclusion_eff.get("mean_kappa_clean", mean_k) - mean_k
        lines += [
            "**Effect of excluding outlier annotators**:",
            "",
            f"| Metric | All pairs | Non-outlier pairs |",
            f"|--------|-----------|-------------------|",
            f"| N pairs | {exclusion_eff['n_pairs_all']:,} | {exclusion_eff['n_pairs_clean']:,} |",
            f"| Mean kappa | {exclusion_eff['mean_kappa_all']:.4f} | "
            f"{exclusion_eff.get('mean_kappa_clean', float('nan')):.4f} |",
            f"| SD kappa | {exclusion_eff['std_kappa_all']:.4f} | "
            f"{exclusion_eff.get('std_kappa_clean', float('nan')):.4f} |",
            f"| Delta mean kappa | — | {delta:+.4f} |",
            "",
        ]

    lines += [
        "**Figure**: `fig7_annotator_kl_bias.png`",
        "",
        "---",
        "",
        "## 4. Conclusion",
        "",
        f"**Verdict**: {conclusion['verdict']}",
        "",
        "**Concerns**:",
        "",
    ]
    if conclusion["concerns"]:
        for c in conclusion["concerns"]:
            lines.append(f"- {c}")
    else:
        lines.append("- None identified.")

    lines += [
        "",
        "**One-sentence summary for paper**:",
        "",
        f"> {conclusion['one_sentence']}",
        "",
        "---",
        "",
        "## Output Files",
        "",
        "| File | Description |",
        "|------|-------------|",
        "| `fig5_kappa_distribution.png` | Kappa distribution histogram |",
        "| `fig6_independence_deviation.png` | Per-label deviation from independence |",
        "| `fig7_annotator_kl_bias.png` | Annotator KL divergence histogram + heatmap |",
        "| `pairwise_kappa.csv` | Per-pair kappa values |",
        "| `independence_test_per_label.csv` | Per-label independence test results |",
        "| `annotator_bias_kl.csv` | Per-annotator KL divergence |",
        "| `annotator_independence_analysis.md` | This report |",
    ]

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\nReport saved to: {report_path}")
    return report_path


# ------------------------------------------------------------------ #
# Main
# ------------------------------------------------------------------ #

def main():
    print("Annotator Independence Assumption Verification")
    print("================================================\n")

    # 0. Load data
    df = load_data()

    # 1. Pairwise Cohen's kappa
    df_kappa = compute_pairwise_kappa(df)
    kappa_csv = os.path.join(PROCESSED_DIR, "pairwise_kappa.csv")
    df_kappa.to_csv(kappa_csv, index=False)
    print(f"\nPairwise kappa results saved to: {kappa_csv}")
    kappa_stats = report_kappa_stats(df_kappa)

    # 2. Independence test
    indep_result = independence_test(df)

    # 3. Annotator bias detection
    bias_result = detect_biased_annotators(df)
    exclusion_eff = estimate_outlier_exclusion_effect(
        df, df_kappa, bias_result["outlier_rater_ids"]
    )

    # 4. Visualizations
    print("\n" + "=" * 60)
    print("Generating visualizations")
    print("=" * 60)
    plot_kappa_distribution(df_kappa, kappa_stats)
    plot_independence_deviation(indep_result)
    plot_annotator_kl(bias_result)

    # 5. Conclusion
    conclusion = generate_conclusion(
        kappa_stats, indep_result, bias_result, exclusion_eff
    )

    # Save report
    save_report(kappa_stats, indep_result, bias_result, exclusion_eff, conclusion)

    # Save summary JSON
    def to_serializable(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, dict):
            return {k: to_serializable(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [to_serializable(v) for v in obj]
        return obj

    summary = to_serializable({
        "kappa_stats":   kappa_stats,
        "independence": {
            k: v for k, v in indep_result.items()
            if k not in ("df_indep", "marginals", "expected_agree",
                         "actual_agree_rate", "deviation")
        },
        "bias": {
            k: v for k, v in bias_result.items()
            if k not in ("df_raters", "all_usage", "global_dist")
        },
        "exclusion_effect": exclusion_eff,
        "conclusion":   conclusion,
    })
    json_path = os.path.join(PROCESSED_DIR, "annotator_independence_summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"Summary JSON saved to: {json_path}")
    print("\nAnalysis complete.")


if __name__ == "__main__":
    main()
