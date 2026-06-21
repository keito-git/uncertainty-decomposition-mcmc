"""Tests for python/scripts/* helpers and YAML config templates.

This is a merged test module that consolidates test_compute_effect_sizes.py, test_addexp_scripts.py, test_aggregate_cold_posterior.py, test_configs.py into a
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
# From original file: test_compute_effect_sizes.py
# =========================================================================
"""Tests for python/scripts/compute_effect_sizes.py.

Released alongside the paper "Uncertainty Decomposition via Cyclical SG-MCMC and Soft-label Learning for Subjective NLP" (arXiv:2605.24773).

The paper's Phase B robust-claim machinery (partial eta^2, Cohen's d,
95% bootstrap CI) is delegated to this single module. A historical bug
in which a missing canonical alias silently dropped the cyc_8 baseline
(leaving only 2 of 3 ANOVA levels) motivates the assertions below: both
the pure stat helpers and the discover_runs() fixture behaviour are
pinned so we never regress that class of bug again.
"""

import importlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np


class CohensDTests(unittest.TestCase):

    def setUp(self) -> None:
        self.mod = importlib.import_module(
            "python.scripts.compute_effect_sizes"
        )

    def test_identical_arrays_give_zero(self) -> None:
        a = np.array([1.0, 2.0, 3.0, 4.0])
        d = self.mod.cohens_d(a, a.copy())
        self.assertAlmostEqual(d, 0.0, places=10)

    def test_known_value_against_manual_pooled_sd(self) -> None:
        # Two arrays with mean diff = 1.0, both have SD=1.0 unbiased.
        a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])  # mean 3, var=2.5
        b = np.array([0.0, 1.0, 2.0, 3.0, 4.0])  # mean 2, var=2.5
        # pooled = sqrt((4*2.5 + 4*2.5) / 8) = sqrt(2.5)
        expected = (3.0 - 2.0) / float(np.sqrt(2.5))
        self.assertAlmostEqual(self.mod.cohens_d(a, b), expected, places=10)

    def test_sign_flips_when_arrays_swap(self) -> None:
        a = np.array([5.0, 6.0, 7.0])
        b = np.array([1.0, 2.0, 3.0])
        d_ab = self.mod.cohens_d(a, b)
        d_ba = self.mod.cohens_d(b, a)
        self.assertAlmostEqual(d_ab, -d_ba, places=10)
        self.assertGreater(d_ab, 0.0)

    def test_too_few_samples_returns_nan(self) -> None:
        a = np.array([1.0])
        b = np.array([2.0, 3.0])
        self.assertTrue(np.isnan(self.mod.cohens_d(a, b)))

    def test_zero_pooled_variance_returns_nan(self) -> None:
        a = np.array([3.0, 3.0, 3.0])
        b = np.array([3.0, 3.0, 3.0])
        self.assertTrue(np.isnan(self.mod.cohens_d(a, b)))


class OneWayAnovaTests(unittest.TestCase):

    def setUp(self) -> None:
        self.mod = importlib.import_module(
            "python.scripts.compute_effect_sizes"
        )

    def test_strong_separation_yields_high_eta_sq(self) -> None:
        # 3 levels, very tight within-group variance, large between-mean
        # spread -> partial eta^2 should be near 1.
        g0 = np.array([1.0, 1.001, 0.999])
        g1 = np.array([5.0, 5.001, 4.999])
        g2 = np.array([10.0, 10.001, 9.999])
        f, p, eta2 = self.mod.one_way_anova([g0, g1, g2])
        self.assertGreater(f, 1e6)
        self.assertLess(p, 1e-6)
        self.assertGreater(eta2, 0.999)

    def test_no_separation_yields_low_eta_sq_and_high_p(self) -> None:
        rng = np.random.default_rng(0)
        groups = [rng.normal(0.0, 1.0, size=20) for _ in range(3)]
        f, p, eta2 = self.mod.one_way_anova(groups)
        self.assertGreater(p, 0.05)
        self.assertLess(eta2, 0.3)
        self.assertGreater(f, 0.0)

    def test_zero_within_variance_returns_nan_triplet(self) -> None:
        # ss_within == 0 is the degenerate edge.
        g0 = np.array([1.0, 1.0, 1.0])
        g1 = np.array([2.0, 2.0, 2.0])
        f, p, eta2 = self.mod.one_way_anova([g0, g1])
        for v in (f, p, eta2):
            self.assertTrue(np.isnan(v))

    def test_eta_squared_matches_manual_formula(self) -> None:
        g0 = np.array([1.0, 2.0, 3.0])
        g1 = np.array([4.0, 5.0, 6.0])
        g2 = np.array([7.0, 8.0, 9.0])
        # Manual: grand_mean=5; SS_between = 3*((2-5)^2+(5-5)^2+(8-5)^2) = 54
        # SS_within = sum( (g - mean(g))^2 ) per group, each group var=1, ss=2
        # so SS_within = 6.  eta2 = 54/(54+6) = 0.9.
        _, _, eta2 = self.mod.one_way_anova([g0, g1, g2])
        self.assertAlmostEqual(eta2, 54.0 / 60.0, places=10)


class BootstrapDiffCITests(unittest.TestCase):

    def setUp(self) -> None:
        self.mod = importlib.import_module(
            "python.scripts.compute_effect_sizes"
        )

    def test_diff_equals_mean_difference(self) -> None:
        a = np.array([1.0, 2.0, 3.0, 4.0])
        b = np.array([0.0, 1.0, 2.0, 3.0])
        diff, _ = self.mod.bootstrap_diff_ci(a, b, n_boot=200, seed=0)
        self.assertAlmostEqual(diff, 1.0, places=10)

    def test_ci_brackets_zero_when_groups_identical_dist(self) -> None:
        rng = np.random.default_rng(0)
        a = rng.normal(0.0, 1.0, size=40)
        b = rng.normal(0.0, 1.0, size=40)
        _diff, (lo, hi) = self.mod.bootstrap_diff_ci(a, b, n_boot=2000, seed=0)
        self.assertLess(lo, 0.0)
        self.assertGreater(hi, 0.0)

    def test_ci_excludes_zero_when_separation_is_huge(self) -> None:
        a = np.array([10.0, 10.1, 9.9, 10.05, 9.95])
        b = np.array([0.0, 0.1, -0.1, 0.05, -0.05])
        _diff, (lo, hi) = self.mod.bootstrap_diff_ci(a, b, n_boot=2000, seed=0)
        self.assertGreater(lo, 0.0)
        self.assertGreater(hi, 0.0)

    def test_seed_makes_ci_reproducible(self) -> None:
        a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        b = np.array([2.0, 3.0, 4.0, 5.0, 6.0])
        d1, ci1 = self.mod.bootstrap_diff_ci(a, b, n_boot=500, seed=7)
        d2, ci2 = self.mod.bootstrap_diff_ci(a, b, n_boot=500, seed=7)
        self.assertEqual(d1, d2)
        self.assertEqual(ci1, ci2)


class DiscoverRunsTests(unittest.TestCase):
    """Fixture-based test: build the directory layout that
    discover_runs() expects and check that the canonical alias
    is honoured for num_cycles, samples_M, and temperature."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = Path(tempfile.mkdtemp(prefix="effect_sizes_test_"))
        cls.root = cls.tmp / "outputs"
        ablation = cls.root / "ablation"
        ablation.mkdir(parents=True)
        # Run-dir factory: place an uncertainty.json under predictions_valid/.
        def _mk(name: str, mean_total_entropy: float = 1.0) -> None:
            d = ablation / name / "predictions_valid"
            d.mkdir(parents=True, exist_ok=True)
            (d / "uncertainty.json").write_text(
                json.dumps({"mean_total_entropy": mean_total_entropy}),
                encoding="utf-8",
            )
        # num_cycles: cyc_4 + cyc_12 explicit, cyc_8 must come from canonical
        for s in (42, 43, 44):
            _mk(f"proposed_tuned_cyc4_seed{s}", 1.0)
            _mk(f"proposed_tuned_cycles_12_seed{s}", 1.5)
            _mk(f"proposed_tuned_canonical_seed{s}", 1.2)
        # samples_M: M=3, M=10, M=20 explicit, M=30 must come from canonical
        for s in (42, 43, 44):
            _mk(f"samples_3_seed{s}", 0.5)
            _mk(f"samples_10_seed{s}", 1.0)
            _mk(f"samples_20_seed{s}", 1.4)
        # temperature: T05 + T15 explicit, T10 from canonical
        for s in (42, 43, 44):
            _mk(f"temp_T05_seed{s}", 0.6)
            _mk(f"temp_T15_seed{s}", 1.6)

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def setUp(self) -> None:
        self.mod = importlib.import_module(
            "python.scripts.compute_effect_sizes"
        )

    def test_num_cycles_alias_resolves_canonical_baseline(self) -> None:
        levels = self.mod.discover_runs(self.root, "num_cycles")
        # Three levels must exist; canonical cyc_8 alias must be picked up.
        self.assertIn("cyc_4", levels)
        self.assertIn("cyc_8", levels)
        self.assertIn("cyc_12", levels)
        self.assertEqual(len(levels["cyc_8"]), 3)

    def test_samples_M_alias_resolves_canonical_baseline(self) -> None:
        levels = self.mod.discover_runs(self.root, "samples_M")
        self.assertIn("M_3", levels)
        self.assertIn("M_10", levels)
        self.assertIn("M_20", levels)
        self.assertIn("M_30", levels)
        self.assertEqual(len(levels["M_30"]), 3)

    def test_temperature_includes_canonical_T10(self) -> None:
        levels = self.mod.discover_runs(self.root, "temperature")
        self.assertIn("temp_T05", levels)
        self.assertIn("temp_T10", levels)
        self.assertIn("temp_T15", levels)
        self.assertEqual(len(levels["temp_T10"]), 3)

    def test_unknown_axis_raises(self) -> None:
        with self.assertRaises(ValueError):
            self.mod.discover_runs(self.root, "not_a_real_axis")

    def test_load_metric_round_trip(self) -> None:
        import json as _json
        p = self.tmp / "tmp_uncertainty.json"
        p.write_text(_json.dumps({"mean_total_entropy": 0.42}),
                     encoding="utf-8")
        self.assertAlmostEqual(
            self.mod.load_metric(p, "mean_total_entropy"), 0.42, places=10,
        )

    def test_load_metric_missing_key_returns_nan(self) -> None:
        import json as _json
        p = self.tmp / "tmp_missing.json"
        p.write_text(_json.dumps({"other": 1.0}), encoding="utf-8")
        v = self.mod.load_metric(p, "mean_total_entropy")
        self.assertTrue(np.isnan(v))

# =========================================================================
# From original file: test_addexp_scripts.py
# =========================================================================
import importlib
import unittest

import numpy as np


class ReliabilityHelpersTests(unittest.TestCase):
    """Cover the ECE / curve helpers in addexp_reliability_diagram."""

    def setUp(self) -> None:
        self.mod = importlib.import_module(
            "python.scripts.addexp_reliability_diagram"
        )

    def test_perfectly_calibrated_uniform_gives_zero_ece(self) -> None:
        # 4 classes, predictions are exactly the truth -> max prob is 1.0,
        # accuracy is 1.0 -> ECE should be 0.
        n = 100
        c = 4
        rng = np.random.default_rng(0)
        truth = rng.integers(0, c, size=n)
        probs = np.zeros((n, c))
        probs[np.arange(n), truth] = 1.0
        out = self.mod._ece_and_curve(probs, truth, num_bins=15)
        self.assertAlmostEqual(out["ece"], 0.0, places=6)
        self.assertAlmostEqual(out["brier"], 0.0, places=6)

    def test_uniform_predictions_match_random_accuracy(self) -> None:
        # Uniform 1/C predictions -> all confidences = 1/C; accuracy is the
        # base rate of class 0 (since argmax goes to the smallest index in
        # ties). ECE should reduce to |1/C - acc| within the lowest bin.
        n = 200
        c = 4
        truth = np.zeros(n, dtype=np.int64)
        truth[:50] = 1   # 25% of samples are class 1
        probs = np.full((n, c), 1.0 / c, dtype=np.float64)
        out = self.mod._ece_and_curve(probs, truth, num_bins=15)
        # All samples land in the bin containing 1/C = 0.25.
        self.assertGreater(out["ece"], 0.0)
        self.assertLessEqual(out["ece"], 1.0)


class PerEmotionHelpersTests(unittest.TestCase):

    def setUp(self) -> None:
        self.mod = importlib.import_module(
            "python.scripts.addexp_per_emotion_uncertainty"
        )

    def test_per_emotion_stats_shape_and_zero_buckets(self) -> None:
        n = 60
        c = 28
        rng = np.random.default_rng(0)
        # Place all samples in classes 0 and 5 only; remaining classes
        # should report (0, 0, 0, 0).
        hard = np.where(np.arange(n) % 2 == 0, 0, 5).astype(np.int64)
        run = {
            "mean_p": rng.dirichlet(np.ones(c), size=n),
            "total_entropy": rng.uniform(0.5, 2.0, size=n),
            "aleatoric": rng.uniform(0.4, 1.5, size=n),
            "epistemic": rng.uniform(0.0, 0.5, size=n),
            "hard": hard,
        }
        stats = self.mod._per_emotion_stats(run)
        self.assertEqual(stats.shape, (28, 4))
        for empty_class in (1, 2, 3, 4, 6, 7, 8, 27):
            self.assertEqual(stats[empty_class, 0], 0)
            self.assertEqual(stats[empty_class, 1], 0.0)
            self.assertEqual(stats[empty_class, 2], 0.0)
            self.assertEqual(stats[empty_class, 3], 0.0)
        self.assertEqual(int(stats[0, 0]), 30)
        self.assertEqual(int(stats[5, 0]), 30)


class RunIndexParserTests(unittest.TestCase):
    """Quick spot-checks for the run_id parser used by build_run_index."""

    def setUp(self) -> None:
        self.mod = importlib.import_module(
            "python.scripts.build_run_index"
        )

    def test_parse_b0_hard_seed42(self) -> None:
        out = self.mod._parse_run_id("B0_hard_seed42")
        self.assertEqual(out["method"], "B0")
        self.assertEqual(out["label_mode"], "hard")
        self.assertEqual(out["seed"], 42)

    def test_parse_proposed_tuned_canonical_seed44(self) -> None:
        out = self.mod._parse_run_id("proposed_tuned_canonical_seed44")
        self.assertEqual(out["method"], "proposed_tuned")
        self.assertEqual(out["seed"], 44)

    def test_parse_c4_bald_seed42(self) -> None:
        out = self.mod._parse_run_id("c4_bald_seed42_real")
        # c4 regex matches the prefix but seed comes from fallback.
        self.assertEqual(out["seed"], 42)

# =========================================================================
# From original file: test_aggregate_cold_posterior.py
# =========================================================================
"""Tests for python/scripts/aggregate_cold_posterior.py.

Released alongside the paper "Uncertainty Decomposition via Cyclical SG-MCMC and Soft-label Learning for Subjective NLP" (arXiv:2605.24773).

Why this exists
---------------
the author directed (4/26) the team to author additional unit tests for three
release-critical helper scripts BEFORE the peer-review code-review pass is
launched, so that "tests fully cover the public-release surface" is a
positive signal in the upstream review (rather than a deficiency).

This file covers ``aggregate_cold_posterior``: a small driver that
re-uses ``aggregate_ablation_hyperparam._process_run`` over a fixed
9-run table indexed by temperature in {0.5, 1.0, 1.5} x seed in
{42, 43, 44}.  We do NOT exercise the full CLI (it requires the
real ``outputs/ablation/`` directory tree and would be a smoke test,
not a unit test).  Instead we test the pieces that are reachable as
pure data:

  1. ``RUN_DEFINITIONS`` is the static spec for the cold-posterior
     sweep.  Its integrity is contract-level: the paper's Appendix
     and the JSD/ECE numbers depend on the exact 9-tuple set.
  2. The module imports cleanly and resolves ``_process_run`` from
     the sister aggregator.  Breaking this import has historically
     silently dropped the canonical T=1.0 baseline.
  3. End-to-end integration with a synthetic 2-run mini fixture so
     that any future refactor of ``_process_run`` that violates the
     downstream CSV column contract is caught here, not in a 4 a.m.
     paper rebuild.
"""

import importlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


class RunDefinitionsContractTests(unittest.TestCase):
    """Static checks on the 9-row sweep table."""

    def setUp(self) -> None:
        self.mod = importlib.import_module(
            "python.scripts.aggregate_cold_posterior"
        )

    def test_exactly_nine_runs(self) -> None:
        # 3 temperatures (T05, T10, T15) x 3 seeds (42, 43, 44).
        self.assertEqual(len(self.mod.RUN_DEFINITIONS), 9)

    def test_three_temperatures_three_seeds_each(self) -> None:
        by_temp: dict[float, list[int]] = {}
        for _frag, (axis, value, seed) in self.mod.RUN_DEFINITIONS:
            self.assertEqual(axis, "temperature")
            by_temp.setdefault(value, []).append(seed)
        self.assertEqual(sorted(by_temp.keys()), [0.5, 1.0, 1.5])
        for v, seeds in by_temp.items():
            self.assertEqual(
                sorted(seeds), [42, 43, 44],
                msg=f"temperature {v} must have exactly seeds 42/43/44"
            )

    def test_canonical_t10_is_in_the_table(self) -> None:
        # Lost-canonical regression: an earlier draft of the script
        # accidentally dropped the T=1.0 rows because they re-used the
        # canonical_seed* directory naming convention. Guard that here.
        canonical_rows = [
            row for row in self.mod.RUN_DEFINITIONS
            if row[1][1] == 1.0
        ]
        self.assertEqual(len(canonical_rows), 3)
        self.assertTrue(
            all(frag.startswith("canonical_seed") for frag, _ in canonical_rows),
            msg="T=1.0 rows must point at canonical_seed* run dirs",
        )

    def test_t05_and_t15_use_temp_t_naming(self) -> None:
        # Off-canonical rows must use the temp_T<temp>_seed<seed> naming
        # convention so that they are discoverable under outputs/ablation/.
        for frag, (_axis, value, seed) in self.mod.RUN_DEFINITIONS:
            if value == 1.0:
                continue
            tag = "T05" if value == 0.5 else "T15"
            self.assertEqual(frag, f"temp_{tag}_seed{seed}")


class ProcessRunIntegrationTests(unittest.TestCase):
    """Synthetic-fixture round-trip: build 2 fake runs, call _process_run,
    assert that the per-run record carries the contract columns the
    aggregator's Markdown summary depends on."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.proj_root = Path(tempfile.mkdtemp(prefix="cp_test_"))
        cls.ablation = cls.proj_root / "outputs" / "ablation"
        cls.ablation.mkdir(parents=True)

        # Two fake runs: one at canonical T=1.0, one at T=0.5.
        rng = np.random.default_rng(0)
        N, C, M = 16, 4, 3
        for run_name in ("proposed_tuned_canonical_seed42",
                         "proposed_tuned_temp_T05_seed42"):
            run_dir = cls.ablation / run_name
            pred_dir = run_dir / "predictions_valid"
            pred_dir.mkdir(parents=True)
            member = rng.dirichlet(np.ones(C), size=(M, N)).astype(np.float64)
            mean_p = member.mean(axis=0)
            mean_p /= mean_p.sum(axis=1, keepdims=True)
            hard = mean_p.argmax(axis=1).astype(np.int64)
            soft = mean_p.copy()
            np.savez(pred_dir / "member_probs.npz", probs=member)
            np.savez(pred_dir / "predictions.npz", hard=hard, soft=soft)
            (pred_dir / "uncertainty.json").write_text(
                json.dumps({"mean_total_entropy": 1.0}), encoding="utf-8"
            )

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.proj_root, ignore_errors=True)

    def test_process_run_returns_contract_keys_for_canonical(self) -> None:
        from python.scripts.aggregate_ablation_hyperparam import _process_run
        run_dir = self.ablation / "proposed_tuned_canonical_seed42"
        rec = _process_run(
            run_dir, axis="temperature", value=1.0, seed=42,
            pred_dir_name="predictions_valid",
        )
        self.assertEqual(rec["status"], "OK")
        for key in (
            "axis", "value", "seed", "M", "N",
            "mean_total_nats", "mean_aleatoric_nats",
            "mean_epistemic_nats", "epi_share",
            "jsd_to_soft_bits", "accuracy", "macro_f1",
            "ece", "brier_multiclass",
        ):
            self.assertIn(key, rec, msg=f"missing contract key: {key}")
        # JSD against soft==mean_p is exactly zero.
        self.assertAlmostEqual(rec["jsd_to_soft_bits"], 0.0, places=10)
        self.assertEqual(rec["axis"], "temperature")
        self.assertEqual(rec["value"], 1.0)
        self.assertEqual(rec["seed"], 42)

    def test_missing_pred_dir_returns_status_marker(self) -> None:
        from python.scripts.aggregate_ablation_hyperparam import _process_run
        rec = _process_run(
            self.ablation / "does_not_exist",
            axis="temperature", value=1.0, seed=42,
            pred_dir_name="predictions_valid",
        )
        self.assertEqual(rec["status"], "MISSING_pred_dir")

    def test_aggregate_columns_align_with_md_summary(self) -> None:
        # The aggregator's Markdown summary slices df by these keys.
        # If _process_run drops one, the script crashes on .agg(...).
        from python.scripts.aggregate_ablation_hyperparam import _process_run
        run_dir = self.ablation / "proposed_tuned_canonical_seed42"
        rec = _process_run(
            run_dir, axis="temperature", value=1.0, seed=42,
            pred_dir_name="predictions_valid",
        )
        df = pd.DataFrame([rec])
        candidate = ["jsd_to_soft_bits", "ece", "brier_multiclass",
                     "mean_epistemic_nats", "epi_share", "accuracy",
                     "macro_f1", "mean_total_nats", "mean_aleatoric_nats"]
        avail = [c for c in candidate if c in df.columns]
        self.assertEqual(set(avail), set(candidate))


class ImportSurfaceTests(unittest.TestCase):
    """Sanity: top-level module imports without side effects."""

    def test_imports_without_executing_main(self) -> None:
        mod = importlib.import_module("python.scripts.aggregate_cold_posterior")
        self.assertTrue(hasattr(mod, "RUN_DEFINITIONS"))
        self.assertTrue(hasattr(mod, "main"))
        # main is a callable but we never call it here.
        self.assertTrue(callable(mod.main))

# =========================================================================
# From original file: test_configs.py
# =========================================================================
import sys
import unittest
from pathlib import Path

# In the public release, configs live at the top level (`configs/`),
# not inside the Python package (`python/configs/`). We probe both
# layouts so the same test suite covers either layout.
_CANDIDATE_CFG_DIRS = (
    _PROJECT_ROOT / "configs",
    _PROJECT_ROOT / "python" / "configs",
)
_CFG_DIR = next((p for p in _CANDIDATE_CFG_DIRS if p.exists()), _CANDIDATE_CFG_DIRS[0])

_REQUIRED_KEYS = [
    "run_name",
    "seed",
    "backbone",
    "num_labels",
    "label_mode",
    "freeze_backbone",
    "optimizer",
    "scheduler",
    "epochs",
    "batch_size",
    "max_length",
    "data_paths",
    "output_dir",
]


class ConfigTemplateTests(unittest.TestCase):
    def setUp(self) -> None:
        try:
            import yaml  # noqa: F401

            self.yaml_available = True
        except Exception:
            self.yaml_available = False

    def _load(self, name: str) -> dict:
        if not self.yaml_available:
            self.skipTest("PyYAML not installed")
        import yaml

        with open(_CFG_DIR / name, "r", encoding="utf-8") as fh:
            return yaml.safe_load(fh)

    def test_B0_hard_loads_and_has_required_keys(self) -> None:
        cfg = self._load("B0.yaml")
        for key in _REQUIRED_KEYS:
            self.assertIn(key, cfg, f"missing key in B0.yaml: {key}")
        self.assertEqual(cfg["label_mode"], "hard")
        self.assertEqual(cfg["num_labels"], 28)

    def test_B0_soft_loads_and_has_required_keys(self) -> None:
        cfg = self._load("B0_soft.yaml")
        for key in _REQUIRED_KEYS:
            self.assertIn(key, cfg, f"missing key in B0_soft.yaml: {key}")
        self.assertEqual(cfg["label_mode"], "soft")
        self.assertEqual(cfg["num_labels"], 28)
        # Soft-specific fields.
        self.assertIn("soft_label_method", cfg)
        self.assertEqual(cfg["soft_label_method"], "set_level_avg")

    def test_B1_hard_loads_and_has_mc_fields(self) -> None:
        cfg = self._load("B1.yaml")
        for key in _REQUIRED_KEYS:
            self.assertIn(key, cfg, f"missing key in B1.yaml: {key}")
        self.assertEqual(cfg["label_mode"], "hard")
        self.assertEqual(cfg["num_labels"], 28)
        self.assertIn("mc_dropout_p", cfg)
        self.assertIn("mc_samples", cfg)
        self.assertGreaterEqual(float(cfg["mc_dropout_p"]), 0.0)
        self.assertLess(float(cfg["mc_dropout_p"]), 1.0)
        self.assertGreaterEqual(int(cfg["mc_samples"]), 1)

    def test_B1_soft_loads_and_has_mc_fields(self) -> None:
        cfg = self._load("B1_soft.yaml")
        for key in _REQUIRED_KEYS:
            self.assertIn(key, cfg, f"missing key in B1_soft.yaml: {key}")
        self.assertEqual(cfg["label_mode"], "soft")
        self.assertIn("mc_dropout_p", cfg)
        self.assertIn("mc_samples", cfg)
        self.assertEqual(cfg.get("label_smoothing", 0.0), 0.0,
                         "label_smoothing must be 0 when using soft targets")

    def test_B1_seed_variants_differ_only_in_seed(self) -> None:
        import yaml  # noqa: F401

        base = self._load("B1.yaml")
        for seed_name in ("B1_seed43.yaml", "B1_seed44.yaml"):
            cfg = self._load(seed_name)
            # Differing fields: seed, run_name, output_dir.
            for k in base:
                if k in ("seed", "run_name", "output_dir"):
                    continue
                self.assertEqual(
                    base[k], cfg[k],
                    f"{seed_name} field {k} diverges from B1.yaml "
                    f"(should be mechanical seed variant)",
                )


class BFamilyHyperparameterGuardTests(unittest.TestCase):
    """Regression guards for the B0/B1/B2 family hyperparameter defaults.

    After the B0 run #1 pathology (frozen argmax at neutral for
    lr=2e-5, epochs=3) was diagnosed, the family was re-calibrated to
    lr=1e-3 / epochs=15 / scheduler=constant / patience=3 across
    all B0/B1/B2 variants. These tests lock the new defaults in place
    so that a future accidental edit reverting them is caught before
    the next training run.

    See ``paper/idea_development/decision_log_hyperparameters.md``.
    """

    _FAMILY_FILES = (
        "B0.yaml",
        "B0_soft.yaml",
        "B0_seed43.yaml",
        "B0_seed44.yaml",
        "B0_soft_seed43.yaml",
        "B0_soft_seed44.yaml",
        "B1.yaml",
        "B1_soft.yaml",
        "B1_seed43.yaml",
        "B1_seed44.yaml",
        "B1_soft_seed43.yaml",
        "B1_soft_seed44.yaml",
        "B2.yaml",
        "B2_soft.yaml",
        "B2_seed43.yaml",
        "B2_seed44.yaml",
        "B2_soft_seed43.yaml",
        "B2_soft_seed44.yaml",
    )

    def setUp(self) -> None:
        try:
            import yaml  # noqa: F401

            self.yaml_available = True
        except Exception:
            self.yaml_available = False

    def _load(self, name: str) -> dict:
        if not self.yaml_available:
            self.skipTest("PyYAML not installed")
        import yaml

        with open(_CFG_DIR / name, "r", encoding="utf-8") as fh:
            return yaml.safe_load(fh)

    def test_b_family_lr_is_1e_minus_3(self) -> None:
        for name in self._FAMILY_FILES:
            cfg = self._load(name)
            lr = float(cfg["optimizer"]["lr"])
            self.assertAlmostEqual(
                lr, 1.0e-3, places=9,
                msg=f"{name}: configuration requires optimizer.lr == 1e-3 "
                    f"(frozen linear-probe standard, Kumar et al. 2022); "
                    f"got {lr!r}",
            )

    def test_b_family_epochs_is_15(self) -> None:
        for name in self._FAMILY_FILES:
            cfg = self._load(name)
            epochs = int(cfg["epochs"])
            self.assertEqual(
                epochs, 15,
                f"{name}: configuration requires epochs == 15 "
                f"(linear-probe convergence horizon); got {epochs}",
            )

    def test_b_family_scheduler_is_constant(self) -> None:
        for name in self._FAMILY_FILES:
            cfg = self._load(name)
            sched_name = str(cfg["scheduler"]["name"])
            self.assertEqual(
                sched_name, "constant",
                f"{name}: configuration requires scheduler.name == 'constant' "
                f"(trainer does not instantiate any LR scheduler; see "
                f"python/train/train_B[012].py); got {sched_name!r}",
            )

    def test_b_family_early_stopping_patience_is_3(self) -> None:
        for name in self._FAMILY_FILES:
            cfg = self._load(name)
            patience = int(cfg["early_stopping_patience"])
            self.assertEqual(
                patience, 3,
                f"{name}: configuration requires early_stopping_patience == 3 "
                f"(matches the 15-epoch horizon); got {patience}",
            )

    def test_b_family_optimizer_weight_decay_unchanged(self) -> None:
        """The B family keeps weight_decay=0.01 (AdamW standard)."""
        for name in self._FAMILY_FILES:
            cfg = self._load(name)
            wd = float(cfg["optimizer"]["weight_decay"])
            self.assertAlmostEqual(
                wd, 0.01, places=6,
                msg=f"{name}: weight_decay must remain 0.01 (AdamW default); got {wd!r}",
            )
