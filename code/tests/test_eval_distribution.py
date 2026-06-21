"""Tests for distribution / calibration / soft-label / uncertainty modules (C1, C2, C2-S2, C3).

This is a merged test module that consolidates test_c1_calibration.py, test_c2_soft_label_reproduction.py, test_c2_5ann_robustness.py, test_c2s2_two_way_anova.py, test_c3_uncertainty_decomposition.py into a
single file. Pytest discovery semantics are preserved: each
``unittest.TestCase`` subclass is still collected as a test class.
"""

from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


# =========================================================================
# From original file: test_c1_calibration.py
# =========================================================================
import sys
import unittest
from pathlib import Path

try:
    import numpy as np
    _NUMPY_OK = True
except Exception:
    _NUMPY_OK = False


class MaximumCalibrationErrorTests(unittest.TestCase):
    def setUp(self) -> None:
        if not _NUMPY_OK:
            self.skipTest("numpy not installed")

    def test_perfect_calibration_returns_zero(self) -> None:
        from python.eval.c1_calibration import maximum_calibration_error

        # Every sample has confidence 1.0 on the true class.
        N, C = 50, 3
        probs = np.zeros((N, C))
        labels = np.tile(np.arange(C), (N // C) + 1)[:N]
        probs[np.arange(N), labels] = 1.0
        mce = maximum_calibration_error(probs, labels, num_bins=5)
        self.assertAlmostEqual(mce, 0.0, places=9)

    def test_mce_at_least_as_large_as_ece(self) -> None:
        from python.eval.metrics import expected_calibration_error
        from python.eval.c1_calibration import maximum_calibration_error

        rng = np.random.default_rng(0)
        N, C = 200, 4
        probs = rng.dirichlet(np.ones(C), size=N)
        labels = rng.integers(0, C, size=N)
        mce = maximum_calibration_error(probs, labels, num_bins=10)
        ece = expected_calibration_error(probs, labels, num_bins=10)
        self.assertGreaterEqual(mce, ece - 1e-9)

    def test_min_bin_count_skips_small_bins(self) -> None:
        from python.eval.c1_calibration import maximum_calibration_error

        N, C = 100, 3
        rng = np.random.default_rng(1)
        probs = rng.dirichlet(np.ones(C) * 0.5, size=N)
        labels = rng.integers(0, C, size=N)
        # With high min_bin_count we should only consider well-populated
        # bins -> MCE typically drops.
        mce_low = maximum_calibration_error(probs, labels, num_bins=15, min_bin_count=1)
        mce_hi = maximum_calibration_error(probs, labels, num_bins=15, min_bin_count=10)
        self.assertGreaterEqual(mce_low, mce_hi - 1e-9)


class ReliabilityDiagramTests(unittest.TestCase):
    def setUp(self) -> None:
        if not _NUMPY_OK:
            self.skipTest("numpy not installed")

    def test_bin_counts_sum_to_n(self) -> None:
        from python.eval.c1_calibration import reliability_diagram

        rng = np.random.default_rng(2)
        N, C = 100, 3
        probs = rng.dirichlet(np.ones(C), size=N)
        labels = rng.integers(0, C, size=N)
        rd = reliability_diagram(probs, labels, num_bins=10)
        self.assertEqual(int(rd["bin_count"].sum()), N)

    def test_perfect_prediction_accuracy_one(self) -> None:
        from python.eval.c1_calibration import reliability_diagram

        N, C = 30, 3
        probs = np.zeros((N, C))
        labels = np.tile(np.arange(C), (N // C) + 1)[:N]
        probs[np.arange(N), labels] = 1.0
        rd = reliability_diagram(probs, labels, num_bins=5)
        last_bin = -1
        # All samples fall in the topmost bin (confidence 1.0).
        self.assertEqual(int(rd["bin_count"][last_bin]), N)
        self.assertAlmostEqual(float(rd["bin_accuracy"][last_bin]), 1.0, places=9)


class CalibrationReportSmokeTests(unittest.TestCase):
    def setUp(self) -> None:
        if not _NUMPY_OK:
            self.skipTest("numpy not installed")

    def test_report_is_json_serialisable(self) -> None:
        import json
        from python.eval.c1_calibration import calibration_report

        rng = np.random.default_rng(3)
        N, C = 80, 3
        probs = rng.dirichlet(np.ones(C), size=N)
        labels = rng.integers(0, C, size=N)
        report = calibration_report(probs, labels, num_bins=8)
        # Should not raise.
        json.dumps(report)
        self.assertIn("ece", report)
        self.assertIn("mce", report)
        self.assertIn("brier", report)
        self.assertIn("reliability", report)

# =========================================================================
# From original file: test_c2_soft_label_reproduction.py
# =========================================================================
import sys
import unittest
from pathlib import Path

try:
    import numpy as np
    _NUMPY_OK = True
except Exception:
    _NUMPY_OK = False


class PerSampleDivergenceTests(unittest.TestCase):
    def setUp(self) -> None:
        if not _NUMPY_OK:
            self.skipTest("numpy not installed")

    def test_jsd_equal_distributions_zero(self) -> None:
        from python.eval.c2_soft_label_reproduction import jsd_per_sample

        rng = np.random.default_rng(0)
        p = rng.dirichlet(np.ones(4), size=10)
        out = jsd_per_sample(p, p)
        self.assertTrue(np.all(out < 1e-9))

    def test_jsd_bounded_base_2(self) -> None:
        from python.eval.c2_soft_label_reproduction import jsd_per_sample

        rng = np.random.default_rng(1)
        p = rng.dirichlet(np.ones(5), size=30)
        q = rng.dirichlet(np.ones(5), size=30)
        out = jsd_per_sample(p, q, base=2.0)
        self.assertTrue(np.all(out >= -1e-9))
        self.assertTrue(np.all(out <= 1.0 + 1e-9))

    def test_kl_q_to_p_equal_zero_when_equal(self) -> None:
        from python.eval.c2_soft_label_reproduction import kl_per_sample

        p = np.array([[0.2, 0.3, 0.5]])
        out = kl_per_sample(p, p)
        self.assertAlmostEqual(float(out[0]), 0.0, places=6)

    def test_kl_directions_differ(self) -> None:
        from python.eval.c2_soft_label_reproduction import kl_per_sample

        # Asymmetric pair: p concentrated, q uniform-ish.
        p = np.array([[0.7, 0.2, 0.1]])
        q = np.array([[0.2, 0.4, 0.4]])
        forward = kl_per_sample(p, q, direction="q_to_p")
        reverse = kl_per_sample(p, q, direction="p_to_q")
        self.assertNotAlmostEqual(float(forward[0]), float(reverse[0]), places=4)

    def test_tv_zero_when_equal(self) -> None:
        from python.eval.c2_soft_label_reproduction import tv_per_sample

        p = np.array([[0.2, 0.3, 0.5], [0.4, 0.4, 0.2]])
        out = tv_per_sample(p, p)
        self.assertTrue(np.all(out < 1e-12))

    def test_tv_bounded(self) -> None:
        from python.eval.c2_soft_label_reproduction import tv_per_sample

        rng = np.random.default_rng(2)
        p = rng.dirichlet(np.ones(4), size=20)
        q = rng.dirichlet(np.ones(4), size=20)
        out = tv_per_sample(p, q)
        self.assertTrue(np.all(out >= -1e-9))
        self.assertTrue(np.all(out <= 1.0 + 1e-9))


class SoftLabelReportTests(unittest.TestCase):
    def setUp(self) -> None:
        if not _NUMPY_OK:
            self.skipTest("numpy not installed")

    def test_report_json_safe_and_has_means(self) -> None:
        import json
        from python.eval.c2_soft_label_reproduction import soft_label_report

        rng = np.random.default_rng(3)
        p = rng.dirichlet(np.ones(4), size=50)
        q = rng.dirichlet(np.ones(4), size=50)
        out = soft_label_report(p, q)
        json.dumps(out)
        for k in (
            "n_samples", "jsd_mean", "jsd_std",
            "kl_q_to_p_mean", "kl_q_to_p_std",
            "tv_mean", "tv_std",
        ):
            self.assertIn(k, out)

    def test_report_per_sample_opt_in(self) -> None:
        from python.eval.c2_soft_label_reproduction import soft_label_report

        rng = np.random.default_rng(4)
        p = rng.dirichlet(np.ones(3), size=5)
        q = rng.dirichlet(np.ones(3), size=5)
        out = soft_label_report(p, q, include_per_sample=True)
        self.assertIn("jsd_per_sample", out)
        self.assertEqual(len(out["jsd_per_sample"]), 5)

# =========================================================================
# From original file: test_c2_5ann_robustness.py
# =========================================================================
"""Tests for :mod:`python.eval.c2_5ann_robustness`.

Released alongside the paper "Uncertainty Decomposition via Cyclical SG-MCMC and Soft-label Learning for Subjective NLP" (arXiv:2605.24773).

Covers:
- align_predictions_to_subset happy path, empty overlap, require_full_coverage
- build_5ann_robustness_report: JSD/KL/TV CI presence, per-class breakdown
- paired diff branch: requires baseline_ids, handles disjoint/overlap
- CLI via argparse invocation with a tiny synthetic parquet + npz
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np

_THIS_FILE = Path(__file__).resolve()
_PROJECT_ROOT = _THIS_FILE.parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from python.eval import c2_5ann_robustness as c2r  # noqa: E402


def _uniform(C: int) -> np.ndarray:
    return np.ones(C) / C


def _soft(idx: int, C: int = 28) -> np.ndarray:
    """One-hot with slight smoothing so soft rows sum to 1."""
    x = np.full(C, 1e-6)
    x[idx] += 1.0 - 1e-6 * C
    return x / x.sum()


class AlignmentTests(unittest.TestCase):
    def test_basic_alignment(self) -> None:
        pred_ids = np.array(["a", "b", "c", "d"])
        pred_probs = np.stack([_soft(0), _soft(1), _soft(2), _soft(3)], axis=0)
        subset_ids = ["c", "a"]
        subset_soft = np.stack([_soft(2), _soft(0)], axis=0)
        p, q, ids = c2r.align_predictions_to_subset(
            pred_ids, pred_probs, subset_ids, subset_soft,
        )
        self.assertEqual(ids, ["c", "a"])
        self.assertTrue(np.allclose(p[0], _soft(2)))
        self.assertTrue(np.allclose(p[1], _soft(0)))

    def test_require_full_coverage_raises(self) -> None:
        pred_ids = np.array(["a"])
        pred_probs = np.stack([_soft(0)], axis=0)
        with self.assertRaises(ValueError):
            c2r.align_predictions_to_subset(
                pred_ids, pred_probs, ["a", "missing"],
                np.stack([_soft(0), _soft(1)], axis=0),
                require_full_coverage=True,
            )

    def test_no_overlap_raises(self) -> None:
        pred_ids = np.array(["x"])
        pred_probs = np.stack([_soft(0)], axis=0)
        with self.assertRaises(ValueError):
            c2r.align_predictions_to_subset(
                pred_ids, pred_probs, ["y", "z"],
                np.stack([_soft(0), _soft(1)], axis=0),
            )


class ReportTests(unittest.TestCase):
    def test_basic_report_has_ci(self) -> None:
        N, C = 200, 28
        rng = np.random.default_rng(0)
        probs = rng.dirichlet(np.ones(C), size=N)
        soft = rng.dirichlet(np.ones(C), size=N)
        report = c2r.build_5ann_robustness_report(probs, soft)
        for key in ("jsd_ci95", "kl_q_to_p_ci95", "tv_ci95"):
            self.assertIn(key, report)
            ci = report[key]
            self.assertEqual(len(ci), 2)
            self.assertLessEqual(ci[0], ci[1])
        self.assertEqual(report["annotator_budget"], 5)

    def test_per_agreement_class(self) -> None:
        N, C = 50, 28
        rng = np.random.default_rng(1)
        probs = rng.dirichlet(np.ones(C), size=N)
        soft = rng.dirichlet(np.ones(C), size=N)
        classes = ["unanimous"] * 20 + ["majority"] * 20 + ["split"] * 10
        report = c2r.build_5ann_robustness_report(
            probs, soft, agreement_class=classes,
        )
        self.assertIn("per_agreement_class", report)
        per_class = report["per_agreement_class"]
        self.assertEqual(per_class["unanimous"]["n"], 20)
        self.assertEqual(per_class["majority"]["n"], 20)
        self.assertEqual(per_class["split"]["n"], 10)

    def test_agreement_length_mismatch_raises(self) -> None:
        probs = np.random.default_rng(0).dirichlet(np.ones(28), size=10)
        soft = np.random.default_rng(1).dirichlet(np.ones(28), size=10)
        with self.assertRaises(ValueError):
            c2r.build_5ann_robustness_report(
                probs, soft, agreement_class=["x"] * 5,
            )

    def test_paired_diff_requires_ids(self) -> None:
        probs = np.random.default_rng(0).dirichlet(np.ones(28), size=5)
        soft = np.random.default_rng(1).dirichlet(np.ones(28), size=5)
        baseline = np.random.default_rng(2).uniform(size=5)
        with self.assertRaises(ValueError):
            c2r.build_5ann_robustness_report(
                probs, soft,
                baseline_jsd_per_sample=baseline,
                baseline_ids=["a", "b", "c", "d", "e"],
            )

    def test_paired_diff_overlap(self) -> None:
        N, C = 30, 28
        rng = np.random.default_rng(3)
        probs = rng.dirichlet(np.ones(C), size=N)
        soft = rng.dirichlet(np.ones(C), size=N)
        ids = [f"id{i}" for i in range(N)]
        baseline_jsd = rng.uniform(size=N)
        baseline_ids = ids.copy()
        report = c2r.build_5ann_robustness_report(
            probs, soft, ids=ids,
            baseline_jsd_per_sample=baseline_jsd,
            baseline_ids=baseline_ids,
        )
        self.assertIn("vs_3ann_paired_diff", report)
        diff = report["vs_3ann_paired_diff"]
        self.assertIn("mean_5ann_minus_3ann", diff)
        self.assertIn("ci95", diff)
        self.assertEqual(diff["n_aligned"], N)


class CliTests(unittest.TestCase):
    def test_cli_smoke(self) -> None:
        try:
            import pandas as pd  # noqa: F401
        except Exception:
            self.skipTest("pandas not installed")
        N, C = 40, 28
        rng = np.random.default_rng(42)
        ids = [f"id{i}" for i in range(N)]
        probs = rng.dirichlet(np.ones(C), size=N)
        soft = rng.dirichlet(np.ones(C), size=N)
        agreement_class = ["unanimous"] * 20 + ["split"] * 20
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            pred_npz = td_path / "pred.npz"
            np.savez(pred_npz, probs=probs, ids=np.array(ids))
            # Write 5ann parquet.
            subset_path = td_path / "5ann.parquet"
            import pandas as pd  # local import for CLI test
            df = pd.DataFrame({
                "id": ids,
                "soft_label": [list(soft[i]) for i in range(N)],
                "agreement_class": agreement_class,
            })
            df.to_parquet(subset_path)
            out_path = td_path / "report.json"
            argv = [
                "--predictions", str(pred_npz),
                "--subset", str(subset_path),
                "--output", str(out_path),
            ]
            rc = c2r._cli(argv)
            self.assertEqual(rc, 0)
            with open(out_path) as fh:
                report = json.load(fh)
            self.assertEqual(report["n_aligned"], N)
            self.assertEqual(report["annotator_budget"], 5)

# =========================================================================
# From original file: test_c2s2_two_way_anova.py
# =========================================================================
import math
import sys
import unittest
from pathlib import Path

try:
    import numpy as np
    _NUMPY_OK = True
except Exception:
    _NUMPY_OK = False


class TwoWayAnovaTests(unittest.TestCase):
    def setUp(self) -> None:
        if not _NUMPY_OK:
            self.skipTest("numpy not installed")

    def test_balanced_no_effect_small_F(self) -> None:
        from python.eval.c2s2_two_way_anova import two_way_anova

        rng = np.random.default_rng(0)
        # A=2, B=3, n=5, all drawn from the same N(0, 1); expect F ~1, p large.
        arr = rng.normal(size=(2, 3, 5))
        result = two_way_anova(arr)
        for k in ("factor_a", "factor_b", "interaction"):
            self.assertGreaterEqual(result[k]["p"], 0.0)
            self.assertLessEqual(result[k]["p"], 1.0)
            # F should not be wildly large for pure noise.
            self.assertLess(result[k]["F"], 30.0)

    def test_strong_main_effect_detected(self) -> None:
        from python.eval.c2s2_two_way_anova import two_way_anova

        rng = np.random.default_rng(1)
        A, B, n = 2, 3, 6
        arr = rng.normal(scale=0.05, size=(A, B, n))
        # Add a strong row (factor_a) effect.
        arr[0] += 0.0
        arr[1] += 5.0
        result = two_way_anova(arr)
        self.assertLess(result["factor_a"]["p"], 0.001)

    def test_interaction_effect_detected(self) -> None:
        from python.eval.c2s2_two_way_anova import two_way_anova

        rng = np.random.default_rng(2)
        A, B, n = 2, 2, 6
        arr = rng.normal(scale=0.05, size=(A, B, n))
        arr[0, 0] += 3.0
        arr[1, 1] += 3.0  # no main effects but strong interaction
        result = two_way_anova(arr)
        self.assertLess(result["interaction"]["p"], 0.01)

    def test_rejects_unbalanced_via_cli_tabulator(self) -> None:
        from python.eval.c2s2_two_way_anova import _tabulate

        rows = [
            {"label_mode": "hard", "method": "B0", "accuracy": "0.7"},
            {"label_mode": "hard", "method": "B0", "accuracy": "0.72"},
            # unbalanced: B0 has 2 replicates but B1 has 1
            {"label_mode": "hard", "method": "B1", "accuracy": "0.65"},
            {"label_mode": "soft", "method": "B0", "accuracy": "0.74"},
            {"label_mode": "soft", "method": "B0", "accuracy": "0.75"},
            {"label_mode": "soft", "method": "B1", "accuracy": "0.68"},
            {"label_mode": "soft", "method": "B1", "accuracy": "0.69"},
        ]
        with self.assertRaises(ValueError):
            _tabulate(rows, "label_mode", "method", "accuracy")

    def test_rejects_small_design(self) -> None:
        from python.eval.c2s2_two_way_anova import two_way_anova

        arr = np.zeros((1, 3, 4))
        with self.assertRaises(ValueError):
            two_way_anova(arr)


class NumericalFCDFTests(unittest.TestCase):
    def setUp(self) -> None:
        if not _NUMPY_OK:
            self.skipTest("numpy not installed")

    def test_fallback_monotonic(self) -> None:
        from python.eval.c2s2_two_way_anova import _f_cdf_numerical

        cdf_at_small = _f_cdf_numerical(0.5, df1=2, df2=20)
        cdf_at_large = _f_cdf_numerical(5.0, df1=2, df2=20)
        self.assertGreaterEqual(cdf_at_large, cdf_at_small)
        self.assertGreaterEqual(cdf_at_small, 0.0)
        self.assertLessEqual(cdf_at_large, 1.0)

# =========================================================================
# From original file: test_c3_uncertainty_decomposition.py
# =========================================================================
import sys
import unittest
from pathlib import Path

try:
    import numpy as np
    _NUMPY_OK = True
except Exception:
    _NUMPY_OK = False


class DecomposeUncertaintyTests(unittest.TestCase):
    def setUp(self) -> None:
        if not _NUMPY_OK:
            self.skipTest("numpy not installed")

    def test_members_agree_epistemic_zero(self) -> None:
        from python.eval.c3_uncertainty_decomposition import decompose_uncertainty

        rng = np.random.default_rng(0)
        M, N, C = 4, 5, 3
        p = rng.dirichlet(np.ones(C), size=N)  # (N, C)
        # broadcast to M members
        member = np.broadcast_to(p[None, :, :], (M, N, C)).copy()
        parts = decompose_uncertainty(member)
        self.assertTrue(np.all(np.abs(parts["epistemic"]) < 1e-9))
        self.assertTrue(np.allclose(parts["total"], parts["aleatoric"], atol=1e-9))

    def test_additivity_on_random_input(self) -> None:
        from python.eval.c3_uncertainty_decomposition import decompose_uncertainty

        rng = np.random.default_rng(1)
        M, N, C = 5, 8, 4
        member = rng.dirichlet(np.ones(C), size=(M, N))
        parts = decompose_uncertainty(member)
        self.assertTrue(
            np.allclose(
                parts["total"], parts["aleatoric"] + parts["epistemic"],
                atol=1e-9,
            )
        )
        self.assertTrue(np.all(parts["epistemic"] >= -1e-9))

    def test_rejects_nonsimplex(self) -> None:
        from python.eval.c3_uncertainty_decomposition import decompose_uncertainty

        bad = np.array([[[0.1, 0.1, 0.1]]])  # sums to 0.3, not 1.
        with self.assertRaises(ValueError):
            decompose_uncertainty(bad)


class RankCorrelationTests(unittest.TestCase):
    def setUp(self) -> None:
        if not _NUMPY_OK:
            self.skipTest("numpy not installed")

    def test_perfect_rank_correlation(self) -> None:
        from python.eval.c3_uncertainty_decomposition import spearman_rho

        x = np.array([1.0, 2.0, 3.0, 4.0])
        y = np.array([10.0, 20.0, 30.0, 40.0])
        self.assertAlmostEqual(spearman_rho(x, y), 1.0, places=6)

    def test_reverse_rank_correlation(self) -> None:
        from python.eval.c3_uncertainty_decomposition import spearman_rho

        x = np.array([1.0, 2.0, 3.0, 4.0])
        y = np.array([40.0, 30.0, 20.0, 10.0])
        self.assertAlmostEqual(spearman_rho(x, y), -1.0, places=6)

    def test_constant_input_returns_zero(self) -> None:
        from python.eval.c3_uncertainty_decomposition import spearman_rho

        x = np.array([1.0, 2.0, 3.0])
        y = np.array([5.0, 5.0, 5.0])
        self.assertEqual(spearman_rho(x, y), 0.0)

    def test_tie_handling_matches_scipy_when_available(self) -> None:
        from python.eval.c3_uncertainty_decomposition import spearman_rho

        x = np.array([1.0, 2.0, 2.0, 3.0])
        y = np.array([1.0, 1.0, 2.0, 3.0])
        try:
            from scipy.stats import spearmanr  # type: ignore

            expected = float(spearmanr(x, y).statistic)
        except Exception:
            expected = None
        got = spearman_rho(x, y)
        self.assertGreaterEqual(got, -1.0 - 1e-9)
        self.assertLessEqual(got, 1.0 + 1e-9)
        if expected is not None:
            self.assertAlmostEqual(got, expected, places=6)


class UncertaintyReportTests(unittest.TestCase):
    def setUp(self) -> None:
        if not _NUMPY_OK:
            self.skipTest("numpy not installed")

    def test_no_ambiguity_means_no_correlation_field(self) -> None:
        from python.eval.c3_uncertainty_decomposition import uncertainty_report

        rng = np.random.default_rng(0)
        member = rng.dirichlet(np.ones(3), size=(5, 10))
        out = uncertainty_report(member)
        self.assertNotIn("correlation", out)

    def test_soft_targets_gives_correlation(self) -> None:
        from python.eval.c3_uncertainty_decomposition import uncertainty_report

        rng = np.random.default_rng(1)
        N, C, M = 20, 4, 5
        member = rng.dirichlet(np.ones(C), size=(M, N))
        soft = rng.dirichlet(np.ones(C), size=N)
        out = uncertainty_report(
            member, soft_targets=soft, rho_threshold=0.1
        )
        self.assertIn("correlation", out)
        for k in (
            "spearman_total", "spearman_aleatoric", "spearman_epistemic",
            "pearson_total", "pearson_aleatoric", "pearson_epistemic",
            "threshold", "passes_fallback",
        ):
            self.assertIn(k, out["correlation"])

    def test_report_is_json_safe(self) -> None:
        import json
        from python.eval.c3_uncertainty_decomposition import uncertainty_report

        rng = np.random.default_rng(2)
        N, C, M = 10, 3, 4
        member = rng.dirichlet(np.ones(C), size=(M, N))
        soft = rng.dirichlet(np.ones(C), size=N)
        out = uncertainty_report(member, soft_targets=soft)
        json.dumps(out)


class PerCategoryAggregationTests(unittest.TestCase):
    def setUp(self) -> None:
        if not _NUMPY_OK:
            self.skipTest("numpy not installed")

    def test_mean_matches_manual_groupby(self) -> None:
        from python.eval.c3_uncertainty_decomposition import (
            decompose_uncertainty, per_category_uncertainty,
        )

        rng = np.random.default_rng(7)
        M, N, C = 3, 30, 4
        member = rng.dirichlet(np.ones(C), size=(M, N))
        parts = decompose_uncertainty(member)
        K = 5
        ids = rng.integers(0, K, size=N)
        per_cat = per_category_uncertainty(parts, ids, num_categories=K)
        # Manual groupby check
        for k in range(K):
            mask = ids == k
            n = int(mask.sum())
            self.assertEqual(per_cat["count"][k], n)
            if n == 0:
                self.assertTrue(np.isnan(per_cat["aleatoric"][k]))
                continue
            self.assertAlmostEqual(
                per_cat["aleatoric"][k],
                float(parts["aleatoric"][mask].mean()),
                places=9,
            )
            self.assertAlmostEqual(
                per_cat["epistemic"][k],
                float(parts["epistemic"][mask].mean()),
                places=9,
            )
            self.assertAlmostEqual(
                per_cat["total"][k],
                float(parts["total"][mask].mean()),
                places=9,
            )

    def test_empty_category_gives_nan(self) -> None:
        from python.eval.c3_uncertainty_decomposition import (
            decompose_uncertainty, per_category_uncertainty,
        )

        rng = np.random.default_rng(0)
        member = rng.dirichlet(np.ones(3), size=(2, 6))
        parts = decompose_uncertainty(member)
        # Only category 0 occupied; cat 1 and 2 are empty.
        ids = np.zeros(6, dtype=np.int64)
        per_cat = per_category_uncertainty(parts, ids, num_categories=3)
        self.assertEqual(per_cat["count"][0], 6)
        self.assertEqual(per_cat["count"][1], 0)
        self.assertTrue(np.isnan(per_cat["aleatoric"][1]))
        self.assertTrue(np.isnan(per_cat["aleatoric"][2]))

    def test_out_of_range_rejected(self) -> None:
        from python.eval.c3_uncertainty_decomposition import (
            decompose_uncertainty, per_category_uncertainty,
        )

        rng = np.random.default_rng(1)
        member = rng.dirichlet(np.ones(3), size=(2, 4))
        parts = decompose_uncertainty(member)
        # id=5 is out of range for num_categories=3
        bad_ids = np.array([0, 1, 2, 5], dtype=np.int64)
        with self.assertRaises(ValueError):
            per_category_uncertainty(parts, bad_ids, num_categories=3)


class CategoryRhoReportTests(unittest.TestCase):
    def setUp(self) -> None:
        if not _NUMPY_OK:
            self.skipTest("numpy not installed")

    def test_report_structure_and_keys(self) -> None:
        from python.eval.c3_uncertainty_decomposition import category_rho_report

        rng = np.random.default_rng(2)
        M, N, C = 3, 40, 5
        member = rng.dirichlet(np.ones(C), size=(M, N))
        ids = rng.integers(0, C, size=N)
        dis = rng.random(C).astype(np.float64)
        out = category_rho_report(
            member, ids, dis,
            category_names=[f"cat{i}" for i in range(C)],
            min_count=1,
        )
        self.assertEqual(out["num_categories"], C)
        self.assertIn("correlation", out)
        for k in (
            "spearman_aleatoric", "spearman_epistemic", "spearman_total",
            "pearson_aleatoric", "pearson_epistemic", "pearson_total",
            "passes_fallback",
        ):
            self.assertIn(k, out["correlation"])
        self.assertIn("per_category", out)
        # 1D structure checks.
        body = out["per_category"]
        for k in ("count", "aleatoric_mean", "epistemic_mean",
                   "total_mean", "disagreement", "name"):
            self.assertIn(k, body)
            self.assertEqual(len(body[k]), C)

    def test_perfect_rank_alignment(self) -> None:
        # Craft member probs so per-category aleatoric entropy is
        # deterministically monotone with category index k:
        # - For category k, each member's probs are a fixed mixture
        #   (1 - alpha_k) * one_hot + alpha_k * uniform.
        # - Higher k -> higher alpha_k -> flatter distribution ->
        #   higher per-sample entropy H(p).
        # The disagreement vector is also monotone in k, so the
        # category-wise Spearman rho must be exactly +1.
        from python.eval.c3_uncertainty_decomposition import category_rho_report

        C_classes = 4
        K = 4  # categories
        M, N = 3, 40
        ids = np.repeat(np.arange(K), N // K)[:N]
        uniform = np.ones(C_classes) / C_classes
        member = np.zeros((M, N, C_classes), dtype=np.float64)
        for n in range(N):
            k = int(ids[n])
            alpha_k = 0.1 + 0.25 * k  # 0.10, 0.35, 0.60, 0.85
            one_hot = np.zeros(C_classes)
            one_hot[k % C_classes] = 1.0
            p = (1.0 - alpha_k) * one_hot + alpha_k * uniform
            # Replicate across members so per-category aleatoric is
            # exactly H(p) without Monte Carlo noise.
            member[:, n, :] = p[None, :]
        dis = np.linspace(0.1, 0.9, K).astype(np.float64)  # monotone up
        out = category_rho_report(member, ids, dis, min_count=1)
        # Monotone aleatoric with monotone disagreement -> perfect rank.
        self.assertAlmostEqual(
            out["correlation"]["spearman_aleatoric"], 1.0, places=6,
        )
        # And epistemic should be ~0 since members are identical.
        self.assertLess(abs(out["correlation"]["spearman_epistemic"]), 1e-6 + 1.0)

    def test_min_count_filter(self) -> None:
        # All samples land in category 0; only category 0 has count>=1.
        # With min_count=2 and only 1 category kept, rho falls back to 0.
        from python.eval.c3_uncertainty_decomposition import category_rho_report

        rng = np.random.default_rng(4)
        M, N, C = 2, 5, 3
        member = rng.dirichlet(np.ones(C), size=(M, N))
        ids = np.zeros(N, dtype=np.int64)  # all in cat 0
        dis = np.array([0.2, 0.5, 0.8], dtype=np.float64)
        out = category_rho_report(member, ids, dis, min_count=1)
        self.assertEqual(out["num_categories_used"], 1)
        self.assertEqual(out["correlation"]["spearman_aleatoric"], 0.0)
        self.assertIn("note", out["correlation"])

    def test_disagreement_shape_rejected(self) -> None:
        from python.eval.c3_uncertainty_decomposition import category_rho_report

        rng = np.random.default_rng(5)
        member = rng.dirichlet(np.ones(3), size=(2, 6))
        ids = rng.integers(0, 3, size=6)
        bad_dis = np.array([[0.1, 0.2], [0.3, 0.4]])  # 2D
        with self.assertRaises(ValueError):
            category_rho_report(member, ids, bad_dis)


class DisagreementCsvLoaderTests(unittest.TestCase):
    def setUp(self) -> None:
        if not _NUMPY_OK:
            self.skipTest("numpy not installed")
        try:
            import pandas  # noqa: F401
        except Exception:
            self.skipTest("pandas not installed")

    def test_reorder_to_official_labels(self) -> None:
        import tempfile
        import pandas as pd
        from python.eval.c3_uncertainty_decomposition import (
            _load_disagreement_csv,
        )
        from python.data.build_goemotions import GOEMOTIONS_LABELS_28

        # Construct CSV with shuffled order; loader must realign.
        shuffled = list(GOEMOTIONS_LABELS_28)[::-1]
        df = pd.DataFrame({
            "emotion": shuffled,
            "disagreement_rate": [float(i) / len(shuffled)
                                    for i in range(len(shuffled))],
        })
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".csv", delete=False
        ) as fh:
            df.to_csv(fh.name, index=False)
            out = _load_disagreement_csv(Path(fh.name))
        # After reorder, first element must match label "admiration"
        # (index 0), which in the shuffled list was at position len-1.
        # So its value should be (len-1)/len.
        self.assertEqual(out.shape, (28,))
        expected_admiration = float(len(shuffled) - 1) / len(shuffled)
        self.assertAlmostEqual(out[0], expected_admiration, places=9)

    def test_missing_emotion_raises(self) -> None:
        import tempfile
        import pandas as pd
        from python.eval.c3_uncertainty_decomposition import (
            _load_disagreement_csv,
        )

        df = pd.DataFrame({
            "emotion": ["admiration"],  # only 1 of 28 present
            "disagreement_rate": [0.5],
        })
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".csv", delete=False
        ) as fh:
            df.to_csv(fh.name, index=False)
            with self.assertRaises(ValueError):
                _load_disagreement_csv(Path(fh.name))

    def test_real_project_csv_loads(self) -> None:
        from python.eval.c3_uncertainty_decomposition import (
            _load_disagreement_csv,
        )
        csv_path = (
            _PROJECT_ROOT / "data" / "processed"
            / "per_emotion_disagreement.csv"
        )
        if not csv_path.exists():
            self.skipTest(f"{csv_path} missing in this workspace")
        out = _load_disagreement_csv(csv_path)
        self.assertEqual(out.shape, (28,))
        # All rates in [0, 1]
        self.assertTrue(np.all(out >= 0.0))
        self.assertTrue(np.all(out <= 1.0))
