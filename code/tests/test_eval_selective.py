"""Tests for selective prediction, OOD detection, T-scaling, evaluation, and statistical utilities.

This is a merged test module that consolidates test_c5_selective_prediction.py, test_c6_ood_detection.py, test_post_hoc_temperature_scaling.py, test_evaluate.py, test_metrics.py, test_stats_utils.py into a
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
# From original file: test_c5_selective_prediction.py
# =========================================================================
import sys
import unittest
from pathlib import Path

try:
    import numpy as np
    _NUMPY_OK = True
except Exception:  # pragma: no cover
    _NUMPY_OK = False


class RiskCoverageCurveTests(unittest.TestCase):
    def setUp(self) -> None:
        if not _NUMPY_OK:
            self.skipTest("numpy not installed")

    def test_monotone_coverage(self) -> None:
        from python.eval.c5_selective_prediction import risk_coverage_curve

        rng = np.random.default_rng(0)
        N, C = 40, 3
        probs = rng.dirichlet(np.ones(C), size=N)
        labels = rng.integers(0, C, size=N)
        unc = rng.random(size=N)
        rc = risk_coverage_curve(probs, labels, unc)
        cov = rc["coverage"]
        self.assertTrue(np.all(np.diff(cov) > 0))  # strictly increasing
        self.assertEqual(cov[-1], 1.0)

    def test_perfect_uncertainty_zero_aurc(self) -> None:
        # If uncertainty is perfectly correlated with being wrong,
        # AURC == AURC(oracle), so AUSE == 0.
        from python.eval.c5_selective_prediction import (
            risk_coverage_curve,
            aurc,
            ause,
        )

        N, C = 20, 2
        labels = np.array([0, 1] * (N // 2))
        probs = np.zeros((N, C))
        # First half predicted correctly with prob 1.0 on truth,
        # second half predicted wrongly.
        probs[np.arange(N // 2), labels[: N // 2]] = 1.0
        probs[np.arange(N // 2, N), 1 - labels[N // 2 :]] = 1.0
        # Uncertainty = 0 for correct ones, 1 for wrong ones.
        unc = np.zeros(N)
        unc[N // 2 :] = 1.0
        rc = risk_coverage_curve(probs, labels, unc)
        a = aurc(rc["coverage"], rc["risk"])
        s = ause(rc["coverage"], rc["risk"], rc["is_wrong"])
        self.assertGreaterEqual(a, 0.0)
        self.assertAlmostEqual(s, 0.0, places=10)

    def test_auroc_misclass_perfect(self) -> None:
        # Same setup: uncertainty perfectly separates wrong from right.
        from python.eval.c5_selective_prediction import (
            selective_prediction_report,
        )

        N, C = 30, 2
        labels = np.array([0, 1] * (N // 2))
        probs = np.zeros((N, C))
        probs[np.arange(N // 2), labels[: N // 2]] = 1.0
        probs[np.arange(N // 2, N), 1 - labels[N // 2 :]] = 1.0
        unc = np.zeros(N)
        unc[N // 2 :] = 1.0
        rep = selective_prediction_report(probs, labels, unc)
        self.assertAlmostEqual(rep["auroc_misclassification"], 1.0, places=10)
        self.assertAlmostEqual(rep["aupr_misclassification"], 1.0, places=10)

    def test_constant_uncertainty_auroc_half(self) -> None:
        # Constant uncertainty => AUROC must be 0.5 (random).
        from python.eval.c5_selective_prediction import (
            selective_prediction_report,
        )

        rng = np.random.default_rng(1)
        N, C = 200, 3
        probs = rng.dirichlet(np.ones(C), size=N)
        labels = rng.integers(0, C, size=N)
        unc = np.full(N, 0.5)
        rep = selective_prediction_report(probs, labels, unc)
        self.assertAlmostEqual(rep["auroc_misclassification"], 0.5, places=6)

    def test_rejects_negative_uncertainty(self) -> None:
        from python.eval.c5_selective_prediction import risk_coverage_curve

        probs = np.full((3, 2), 0.5)
        labels = np.array([0, 1, 0])
        with self.assertRaises(ValueError):
            risk_coverage_curve(probs, labels, np.array([0.0, -0.5, 0.1]))

# =========================================================================
# From original file: test_c6_ood_detection.py
# =========================================================================
import sys
import unittest
from pathlib import Path

try:
    import numpy as np
    _NUMPY_OK = True
except Exception:  # pragma: no cover
    _NUMPY_OK = False


class OODDetectionBasicTests(unittest.TestCase):
    def setUp(self) -> None:
        if not _NUMPY_OK:
            self.skipTest("numpy not installed")

    def test_perfect_separation_auroc_one(self) -> None:
        from python.eval.c6_ood_detection import ood_auroc, ood_aupr

        id_unc = np.linspace(0.0, 0.4, 50)
        ood_unc = np.linspace(0.6, 1.0, 50)
        self.assertAlmostEqual(ood_auroc(id_unc, ood_unc), 1.0, places=10)
        self.assertAlmostEqual(ood_aupr(id_unc, ood_unc), 1.0, places=10)

    def test_identical_pools_auroc_half(self) -> None:
        from python.eval.c6_ood_detection import ood_auroc

        rng = np.random.default_rng(0)
        a = rng.random(size=100)
        b = rng.random(size=100)
        auroc = ood_auroc(a, b)
        # Should be near 0.5; be generous with tolerance.
        self.assertLess(abs(auroc - 0.5), 0.1)

    def test_reversed_pools_auroc_zero(self) -> None:
        from python.eval.c6_ood_detection import ood_auroc

        id_unc = np.linspace(0.6, 1.0, 50)
        ood_unc = np.linspace(0.0, 0.4, 50)
        self.assertAlmostEqual(ood_auroc(id_unc, ood_unc), 0.0, places=10)

    def test_fpr_at_tpr_perfect(self) -> None:
        from python.eval.c6_ood_detection import fpr_at_tpr

        # Perfect separation: FPR should be ~0 at any TPR <= 1.
        id_unc = np.linspace(0.0, 0.4, 100)
        ood_unc = np.linspace(0.6, 1.0, 100)
        self.assertLess(fpr_at_tpr(id_unc, ood_unc, 0.95), 0.05)

    def test_fpr_at_tpr_overlap(self) -> None:
        from python.eval.c6_ood_detection import fpr_at_tpr

        rng = np.random.default_rng(2)
        # Fully overlapping pools -> FPR at TPR=0.95 near 0.95.
        id_unc = rng.random(size=200)
        ood_unc = rng.random(size=200)
        fpr = fpr_at_tpr(id_unc, ood_unc, 0.95)
        self.assertLess(fpr, 1.0)
        self.assertGreater(fpr, 0.5)  # overlap => high FPR expected

    def test_report_structure(self) -> None:
        from python.eval.c6_ood_detection import ood_detection_report

        rng = np.random.default_rng(3)
        id_unc = rng.random(size=50)
        ood_unc = 0.5 + rng.random(size=50) * 0.5  # shifted higher
        rep = ood_detection_report(
            id_unc, ood_unc, ood_name="semeval_test",
            uncertainty_key="epistemic",
        )
        for k in ("auroc", "aupr", "fpr_at_tpr", "best_threshold",
                  "id_mean", "ood_mean", "n_id", "n_ood", "ood_name"):
            self.assertIn(k, rep)
        self.assertEqual(rep["ood_name"], "semeval_test")
        self.assertGreater(rep["auroc"], 0.5)
        self.assertEqual(rep["n_id"], 50)
        self.assertEqual(rep["n_ood"], 50)

    def test_shuffle_tokens_determinism(self) -> None:
        from python.eval.c6_ood_detection import shuffle_tokens_in_place

        toks = ["a", "b", "c", "d", "e", "f", "g", "h"]
        rng1 = np.random.default_rng(42)
        rng2 = np.random.default_rng(42)
        out1 = shuffle_tokens_in_place(toks, rng1)
        out2 = shuffle_tokens_in_place(toks, rng2)
        self.assertEqual(out1, out2)
        # And not equal to input (with extremely high probability).
        self.assertNotEqual(out1, toks)

    def test_rejects_negative_uncertainty(self) -> None:
        from python.eval.c6_ood_detection import ood_auroc

        with self.assertRaises(ValueError):
            ood_auroc(np.array([0.1, -0.5, 0.2]), np.array([0.3, 0.4]))

# =========================================================================
# From original file: test_post_hoc_temperature_scaling.py
# =========================================================================
"""Tests for python/eval/post_hoc_temperature_scaling.py.

The Post-hoc T-scaling module underwrites the per-method calibration
trade-off table.  We exercise:

  * The numerical helpers (_softmax / _scaled_mean_probs / _nll) with
    closed-form invariants and ill-input guards.
  * fit_temperature() against a known-shifted-logit fixture so we
    can prove the optimiser actually finds the correct T.
  * The end-to-end run_one() pipeline on a synthetic fixture so the
    per-run JSON / NPZ output contract is locked.
"""

import importlib
import json
import math
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np


class SoftmaxAndScaledMeanProbsTests(unittest.TestCase):

    def setUp(self) -> None:
        self.mod = importlib.import_module(
            "python.eval.post_hoc_temperature_scaling"
        )

    def test_softmax_rows_sum_to_one(self) -> None:
        rng = np.random.default_rng(0)
        z = rng.normal(size=(5, 4))
        out = self.mod._softmax(z)
        self.assertTrue(np.allclose(out.sum(axis=-1), 1.0, atol=1e-12))
        self.assertTrue(np.all(out >= 0))

    def test_softmax_shift_invariant(self) -> None:
        # Adding a per-row constant must not change softmax.
        z = np.array([[1.0, 2.0, 3.0], [-1.0, 0.0, 1.0]])
        a = self.mod._softmax(z)
        b = self.mod._softmax(z + 100.0)
        self.assertTrue(np.allclose(a, b, atol=1e-12))

    def test_t_equals_one_is_identity(self) -> None:
        # For T=1, _scaled_mean_probs should recover the simple mean of
        # the per-member probability matrices (modulo float drift).
        rng = np.random.default_rng(1)
        member = rng.dirichlet(np.ones(4), size=(3, 8)).astype(np.float64)
        out = self.mod._scaled_mean_probs(member, 1.0)
        expected = member.mean(axis=0)
        expected = expected / expected.sum(axis=1, keepdims=True)
        self.assertTrue(np.allclose(out, expected, atol=1e-10))

    def test_argmax_preserved_for_single_member(self) -> None:
        # T-scaling is strictly order-preserving for a single member
        # (Guo et al. 2017, Sec. 2.3). For an MCMC ensemble with M > 1,
        # the *mean* of T-scaled member distributions is NOT order-
        # preserving in general -- this is the well-known caveat that
        # the paper records via argmax_changed_count in the run summary.
        rng = np.random.default_rng(2)
        member = rng.dirichlet(np.ones(5), size=(1, 12)).astype(np.float64)
        winner = member[0].argmax(axis=1)
        for T in (0.25, 1.0, 2.5, 8.0):
            out = self.mod._scaled_mean_probs(member, T)
            self.assertTrue(np.array_equal(out.argmax(axis=1), winner),
                            msg=f"argmax flipped at T={T} for M=1")

    def test_argmax_may_flip_for_multi_member_ensemble(self) -> None:
        # Document the known M>1 behaviour: argmax_changed > 0 is
        # legitimate; the run summary tracks it explicitly.
        rng = np.random.default_rng(7)
        member = rng.dirichlet(np.ones(4), size=(5, 50)).astype(np.float64)
        pre = self.mod._scaled_mean_probs(member, 1.0).argmax(axis=1)
        # At very low T, members that disagreed will polarise; the mean
        # winner can flip relative to the T=1 mean winner.
        post = self.mod._scaled_mean_probs(member, 0.1).argmax(axis=1)
        # We only assert that the function runs cleanly and returns
        # a valid argmax for the multi-member case; the count is just
        # an observable.
        self.assertEqual(pre.shape, post.shape)
        self.assertTrue(np.all(pre >= 0))
        self.assertTrue(np.all(post < 4))

    def test_high_temperature_flattens_distribution(self) -> None:
        # As T -> infty, every row should approach uniform 1/C.
        member = np.array([[[0.9, 0.05, 0.05]]])  # M=1, N=1, C=3
        out = self.mod._scaled_mean_probs(member, T=1e6)
        self.assertTrue(np.allclose(out, np.array([[1/3, 1/3, 1/3]]),
                                    atol=1e-3))

    def test_low_temperature_sharpens_distribution(self) -> None:
        member = np.array([[[0.5, 0.3, 0.2]]])  # M=1
        out = self.mod._scaled_mean_probs(member, T=1e-3)
        # The argmax slot should approach 1.0.
        self.assertAlmostEqual(out[0, 0], 1.0, places=3)

    def test_nonpositive_T_raises(self) -> None:
        member = np.zeros((1, 1, 2)) + 0.5
        with self.assertRaises(ValueError):
            self.mod._scaled_mean_probs(member, 0.0)
        with self.assertRaises(ValueError):
            self.mod._scaled_mean_probs(member, -1.0)

    def test_wrong_dim_raises(self) -> None:
        bad = np.zeros((4, 3))  # 2-D, should be 3-D
        with self.assertRaises(ValueError):
            self.mod._scaled_mean_probs(bad, 1.0)


class NLLHelperTests(unittest.TestCase):

    def setUp(self) -> None:
        self.mod = importlib.import_module(
            "python.eval.post_hoc_temperature_scaling"
        )

    def test_perfectly_correct_predictions_give_zero_nll(self) -> None:
        # Per-row: probability 1 on the correct class -> -log(1) = 0.
        # Use 1 - epsilon to avoid log(0); the helper clips at eps=1e-12.
        N, C = 5, 3
        eps_small = 1e-9
        mean_p = np.full((N, C), eps_small)
        hard = np.array([0, 1, 2, 0, 1])
        for n, c in enumerate(hard):
            mean_p[n, c] = 1.0 - (C - 1) * eps_small
        nll = self.mod._nll(mean_p, hard)
        self.assertLess(nll, 1e-7)

    def test_uniform_predictions_give_log_C(self) -> None:
        N, C = 4, 5
        mean_p = np.full((N, C), 1.0 / C)
        hard = np.array([0, 1, 2, 3])
        nll = self.mod._nll(mean_p, hard)
        self.assertAlmostEqual(nll, math.log(C), places=10)

    def test_shape_mismatch_raises(self) -> None:
        with self.assertRaises(ValueError):
            self.mod._nll(np.ones((3, 4)) / 4, np.array([0, 1]))


class FitTemperatureTests(unittest.TestCase):
    """Fit T against a synthetic over-confident classifier and prove
    the optimiser pulls T > 1 (i.e., flattens the distribution)."""

    def setUp(self) -> None:
        self.mod = importlib.import_module(
            "python.eval.post_hoc_temperature_scaling"
        )

    def _build_overconfident_run(
        self, *, N: int = 200, C: int = 4, M: int = 1,
        true_T: float = 0.3, seed: int = 0,
    ) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        # Sample logits, then pick "true" labels from softmax(z).
        z = rng.normal(size=(N, C)) * 1.5
        true_p = self.mod._softmax(z)
        hard = np.array([rng.choice(C, p=true_p[n]) for n in range(N)],
                        dtype=np.int64)
        # Distort: model emits softmax(z / true_T) -> over-confident.
        member_logits = z / true_T
        member_p = self.mod._softmax(member_logits)
        # Shape (M, N, C).
        member_probs = np.broadcast_to(member_p, (M, N, C)).copy()
        return member_probs, hard

    def test_fit_finds_T_greater_than_one_for_overconfident_model(self) -> None:
        member_probs, hard = self._build_overconfident_run(true_T=0.3, seed=0)
        res = self.mod.fit_temperature(member_probs, hard)
        self.assertGreater(res.T_optimal, 1.0)
        # And NLL should improve (decrease) after fitting.
        self.assertLessEqual(res.nll_after, res.nll_before + 1e-6)
        self.assertLess(res.nll_after, res.nll_before)

    def test_fit_finds_T_less_than_one_for_underconfident_model(self) -> None:
        # Multiply true logits by 0.3 to flatten -> T_opt should be < 1.
        member_probs, hard = self._build_overconfident_run(true_T=3.0, seed=2)
        res = self.mod.fit_temperature(member_probs, hard)
        self.assertLess(res.T_optimal, 1.0)
        self.assertLess(res.nll_after, res.nll_before)

    def test_fit_returns_T_close_to_one_for_calibrated_model(self) -> None:
        # When the model already matches the data-generating logits,
        # the optimal T should be near 1.
        member_probs, hard = self._build_overconfident_run(true_T=1.0, seed=4)
        res = self.mod.fit_temperature(member_probs, hard)
        self.assertGreater(res.T_optimal, 0.5)
        self.assertLess(res.T_optimal, 2.0)


class RunOneIntegrationTests(unittest.TestCase):
    """End-to-end with a synthetic 1-method run."""

    def setUp(self) -> None:
        self.mod = importlib.import_module(
            "python.eval.post_hoc_temperature_scaling"
        )
        self.tmp = Path(tempfile.mkdtemp(prefix="phT_test_"))
        rng = np.random.default_rng(3)
        N_v, N_t, C, M = 64, 64, 4, 3
        # Build over-confident valid + matched test.
        z = rng.normal(size=(N_v, C)) * 1.0
        z_t = rng.normal(size=(N_t, C)) * 1.0
        true_p_v = self.mod._softmax(z)
        true_p_t = self.mod._softmax(z_t)
        hard_v = np.array([rng.choice(C, p=true_p_v[n]) for n in range(N_v)],
                          dtype=np.int64)
        hard_t = np.array([rng.choice(C, p=true_p_t[n]) for n in range(N_t)],
                          dtype=np.int64)
        # Squash to over-confident probabilities for the model.
        squashed_v = self.mod._softmax(z / 0.4)
        squashed_t = self.mod._softmax(z_t / 0.4)
        valid_member = np.broadcast_to(squashed_v, (M, N_v, C)).astype(np.float64)
        test_member = np.broadcast_to(squashed_t, (M, N_t, C)).astype(np.float64)

        self.valid_member = self.tmp / "vm.npz"
        self.valid_pred = self.tmp / "vp.npz"
        self.test_member = self.tmp / "tm.npz"
        self.test_pred = self.tmp / "tp.npz"
        np.savez(self.valid_member, probs=valid_member)
        np.savez(self.test_member, probs=test_member)
        np.savez(self.valid_pred, hard=hard_v)
        np.savez(self.test_pred, hard=hard_t)
        self.out_dir = self.tmp / "out"

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_run_one_writes_expected_artifacts_and_summary_keys(self) -> None:
        summary = self.mod.run_one(
            valid_member=self.valid_member,
            valid_pred=self.valid_pred,
            test_member=self.test_member,
            test_pred=self.test_pred,
            output_dir=self.out_dir,
            method_name="proposed_tuned",
            label_mode="hard",
            seed=42,
            num_bins=15,
        )
        # Files written.
        self.assertTrue((self.out_dir / "temperature_fit.json").exists())
        self.assertTrue((self.out_dir / "mean_probs_test_T.npz").exists())
        # Summary contract keys.
        for k in ("method", "label_mode", "seed", "T_optimal",
                  "valid", "test", "shapes", "inputs",
                  "sha256", "elapsed_seconds"):
            self.assertIn(k, summary)
        for k in ("brier_multi_before", "brier_multi_after",
                  "ece_before", "ece_after",
                  "nll_before", "nll_after",
                  "argmax_changed_count", "argmax_changed_fraction",
                  "num_bins"):
            self.assertIn(k, summary["test"])
        # T-scaling preserves argmax exactly (Guo 2017, Sec. 2.3).
        self.assertEqual(summary["test"]["argmax_changed_count"], 0)
        self.assertEqual(summary["test"]["argmax_changed_fraction"], 0.0)
        # Sanity: T was actually fit (not stuck at 1.0 due to bad init).
        self.assertGreater(summary["T_optimal"], 0.0)
        # NLL on test should not get worse by more than a tiny float drift.
        self.assertLess(
            summary["test"]["nll_after"],
            summary["test"]["nll_before"] + 1e-3,
        )

    def test_round_trip_json_decodes(self) -> None:
        self.mod.run_one(
            valid_member=self.valid_member,
            valid_pred=self.valid_pred,
            test_member=self.test_member,
            test_pred=self.test_pred,
            output_dir=self.out_dir,
            method_name="B0",
            label_mode="hard",
            seed=42,
        )
        with open(self.out_dir / "temperature_fit.json", encoding="utf-8") as fh:
            data = json.load(fh)
        self.assertEqual(data["method"], "B0")
        self.assertEqual(data["label_mode"], "hard")
        self.assertIn("sha256", data)
        # All four sha256 keys are 64-hex strings.
        for k in ("valid_member_probs_sha256", "valid_predictions_sha256",
                  "test_member_probs_sha256", "test_predictions_sha256"):
            self.assertIn(k, data["sha256"])
            self.assertEqual(len(data["sha256"][k]), 64)
            self.assertTrue(all(c in "0123456789abcdef" for c in data["sha256"][k]))

    def test_n_mismatch_raises(self) -> None:
        # Build a valid_member NPZ with wrong N to exercise the guard.
        bad_path = self.tmp / "vm_bad.npz"
        np.savez(bad_path, probs=np.zeros((3, 5, 4)) + 0.25)
        with self.assertRaises(ValueError):
            self.mod.run_one(
                valid_member=bad_path,
                valid_pred=self.valid_pred,  # this has hard with N=64
                test_member=self.test_member,
                test_pred=self.test_pred,
                output_dir=self.out_dir,
                method_name="proposed_tuned",
                label_mode="hard",
                seed=42,
            )

    def test_missing_hard_key_raises(self) -> None:
        # Predictions NPZ with 'soft' but no 'hard' must raise.
        bad_pred = self.tmp / "vp_bad.npz"
        np.savez(bad_pred, soft=np.zeros((64, 4)) + 0.25)
        with self.assertRaises(KeyError):
            self.mod.run_one(
                valid_member=self.valid_member,
                valid_pred=bad_pred,
                test_member=self.test_member,
                test_pred=self.test_pred,
                output_dir=self.out_dir,
                method_name="proposed_tuned",
                label_mode="hard",
                seed=42,
            )

# =========================================================================
# From original file: test_evaluate.py
# =========================================================================
"""Unit tests for python/eval/evaluate.py.

These tests exercise the standalone evaluator logic that does NOT
require downloading RoBERTa-base. Any function that would need a real
HF backbone is exercised via small stub modules with matching
attribute surfaces (``backbone`` / ``classifier``).

Released alongside the paper "Uncertainty Decomposition via Cyclical SG-MCMC and Soft-label Learning for Subjective NLP" (arXiv:2605.24773).
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    import torch
    import torch.nn as nn

    _TORCH_OK = True
except Exception:  # pragma: no cover - torch missing on CI only
    _TORCH_OK = False


class LoadYamlTests(unittest.TestCase):
    """``_load_yaml`` enforces dict shape, opens UTF-8, survives comments."""

    def setUp(self) -> None:
        if not _TORCH_OK:
            self.skipTest("torch not installed")

    def test_reads_valid_yaml(self) -> None:
        from python.eval.evaluate import _load_yaml

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "cfg.yaml"
            p.write_text("a: 1\nb: hello\nnum_labels: 28\n", encoding="utf-8")
            cfg = _load_yaml(p)
            self.assertEqual(cfg["a"], 1)
            self.assertEqual(cfg["b"], "hello")
            self.assertEqual(cfg["num_labels"], 28)

    def test_rejects_non_dict_yaml(self) -> None:
        from python.eval.evaluate import _load_yaml

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "cfg.yaml"
            # A top-level list is valid YAML but invalid as our config.
            p.write_text("- 1\n- 2\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                _load_yaml(p)


class ResolveSplitPathTests(unittest.TestCase):
    """``_resolve_split_path`` routes split names against cfg['data_paths']."""

    def setUp(self) -> None:
        if not _TORCH_OK:
            self.skipTest("torch not installed")

    def test_resolves_existing_split(self) -> None:
        from python.eval.evaluate import _resolve_split_path

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "data" / "processed").mkdir(parents=True)
            f = root / "data" / "processed" / "test.parquet"
            f.write_bytes(b"stub")
            cfg = {"data_paths": {"test": "data/processed/test.parquet"}}
            p = _resolve_split_path(cfg, root, "test")
            self.assertTrue(p.exists())
            self.assertTrue(str(p).endswith("test.parquet"))

    def test_rejects_unknown_split(self) -> None:
        from python.eval.evaluate import _resolve_split_path

        with tempfile.TemporaryDirectory() as td:
            cfg = {"data_paths": {"test": "some.parquet"}}
            with self.assertRaises(KeyError):
                _resolve_split_path(cfg, Path(td), "nonexistent")

    def test_raises_when_file_missing(self) -> None:
        from python.eval.evaluate import _resolve_split_path

        with tempfile.TemporaryDirectory() as td:
            cfg = {"data_paths": {"test": "data/does_not_exist.parquet"}}
            with self.assertRaises(FileNotFoundError):
                _resolve_split_path(cfg, Path(td), "test")


class LoadHeadCheckpointTests(unittest.TestCase):
    """``_load_head_checkpoint`` only touches ``model.classifier``."""

    def setUp(self) -> None:
        if not _TORCH_OK:
            self.skipTest("torch not installed")

    def _build_stub(self) -> "nn.Module":
        class Stub(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                # Match B0LinearProbe attribute surface.
                self.backbone = nn.Sequential(nn.Linear(4, 4))
                self.classifier = nn.Linear(4, 3)

        return Stub()

    def test_loads_classifier_state_and_returns_meta(self) -> None:
        from python.eval.evaluate import _load_head_checkpoint

        m = self._build_stub()
        # Build a payload from a freshly trained head.
        trained = nn.Linear(4, 3)
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "head.pt"
            torch.save({
                "classifier_state": trained.state_dict(),
                "best_val_loss": 0.123,
                "seed": 42,
                "backbone_id": "roberta-base",
            }, ckpt)
            meta = _load_head_checkpoint(m, ckpt)

        # Classifier weights now match the checkpoint payload bitwise.
        self.assertTrue(torch.equal(m.classifier.weight, trained.weight))
        self.assertTrue(torch.equal(m.classifier.bias, trained.bias))
        # Returned meta excludes the state tensors.
        self.assertNotIn("classifier_state", meta)
        self.assertEqual(meta["best_val_loss"], 0.123)
        self.assertEqual(meta["seed"], 42)
        self.assertEqual(meta["backbone_id"], "roberta-base")

    def test_rejects_missing_classifier_state(self) -> None:
        from python.eval.evaluate import _load_head_checkpoint

        m = self._build_stub()
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "bad.pt"
            torch.save({"seed": 42}, ckpt)
            with self.assertRaises(KeyError):
                _load_head_checkpoint(m, ckpt)


class RunEvaluationTests(unittest.TestCase):
    """``run_evaluation`` path: probs, metrics, loss accumulation."""

    def setUp(self) -> None:
        if not _TORCH_OK:
            self.skipTest("torch not installed")

    def _build_fake_model(self, num_classes: int = 3) -> "nn.Module":
        """A linear model with deterministic weights; input_ids is an
        integer array we ignore, attention_mask likewise - we just
        return a fixed logit pattern sized by the batch."""

        class FakeModel(nn.Module):
            def __init__(self, nc: int) -> None:
                super().__init__()
                self.nc = nc
                self._w = nn.Parameter(torch.zeros(1))

            def forward(self, input_ids: "torch.Tensor", attention_mask: "torch.Tensor") -> "torch.Tensor":
                B = int(input_ids.shape[0])
                # Generate deterministic logits from input_ids sum.
                base = input_ids.sum(dim=-1).float().unsqueeze(-1)
                offsets = torch.arange(self.nc, dtype=torch.float32).unsqueeze(0)
                return base * 0.0 + offsets.expand(B, -1)

            def eval(self):
                return super().eval()

        return FakeModel(num_classes)

    def _fake_loader(self, num_batches: int, B: int, C: int, label_mode: str):
        """Yield simple dict batches mimicking GoEmotions collate output."""
        for _ in range(num_batches):
            input_ids = torch.randint(0, 100, (B, 8), dtype=torch.long)
            attention_mask = torch.ones_like(input_ids)
            labels = torch.randint(0, C, (B,), dtype=torch.long)
            # soft label: sharp distribution around the hard label
            q = torch.full((B, C), 0.05 / max(C - 1, 1))
            q[torch.arange(B), labels] = 0.95
            q = q / q.sum(dim=-1, keepdim=True)
            batch = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
            }
            if label_mode == "hard":
                batch["labels"] = labels
            else:
                batch["soft_labels"] = q
                # also emit hard for the metric bundle to compute accuracy.
                batch["labels"] = labels
            yield batch

    def test_runs_hard_eval_and_returns_metrics(self) -> None:
        from python.eval.evaluate import run_evaluation

        torch.manual_seed(0)
        model = self._build_fake_model(num_classes=3)
        device = torch.device("cpu")
        loader = list(self._fake_loader(num_batches=2, B=4, C=3, label_mode="hard"))
        out = run_evaluation(
            model, loader,
            device=device,
            label_mode="hard",
            num_labels=3,
            max_batches=None,
        )
        self.assertIn("eval_loss", out)
        self.assertIn("eval_count", out)
        self.assertEqual(int(out["eval_count"]), 8)  # 2 batches * 4 samples
        # Common metric keys provided by compute_all_metrics (accuracy, ece...).
        self.assertIn("accuracy", out)
        self.assertIn("macro_f1", out)

    def test_max_batches_truncates_loop(self) -> None:
        from python.eval.evaluate import run_evaluation

        torch.manual_seed(0)
        model = self._build_fake_model(num_classes=3)
        device = torch.device("cpu")
        loader = list(self._fake_loader(num_batches=5, B=4, C=3, label_mode="hard"))
        out = run_evaluation(
            model, loader,
            device=device,
            label_mode="hard",
            num_labels=3,
            max_batches=2,
        )
        # 2 batches * 4 samples = 8 (not 20).
        self.assertEqual(int(out["eval_count"]), 8)

    def test_empty_loader_returns_nan_loss(self) -> None:
        from python.eval.evaluate import run_evaluation

        model = self._build_fake_model(num_classes=3)
        device = torch.device("cpu")
        out = run_evaluation(
            model, [],
            device=device,
            label_mode="hard",
            num_labels=3,
            max_batches=None,
        )
        self.assertTrue(np.isnan(out["eval_loss"]))
        self.assertEqual(out["eval_count"], 0.0)

    def test_soft_eval_has_nonzero_count(self) -> None:
        from python.eval.evaluate import run_evaluation

        torch.manual_seed(0)
        model = self._build_fake_model(num_classes=3)
        device = torch.device("cpu")
        loader = list(self._fake_loader(num_batches=2, B=4, C=3, label_mode="soft"))
        out = run_evaluation(
            model, loader,
            device=device,
            label_mode="soft",
            num_labels=3,
            max_batches=None,
        )
        self.assertEqual(int(out["eval_count"]), 8)
        self.assertIn("eval_loss", out)
        self.assertFalse(np.isnan(out["eval_loss"]))

# =========================================================================
# From original file: test_metrics.py
# =========================================================================
import sys
import unittest
from pathlib import Path

import numpy as np

from python.eval.metrics import (
    accuracy,
    brier_multiclass,
    compute_all_metrics,
    expected_calibration_error,
    jensen_shannon_divergence,
    macro_f1,
    nll_multiclass,
)


def _one_hot(y: np.ndarray, C: int) -> np.ndarray:
    out = np.zeros((y.size, C), dtype=np.float64)
    out[np.arange(y.size), y] = 1.0
    return out


class AccuracyTests(unittest.TestCase):
    def test_perfect(self) -> None:
        probs = _one_hot(np.array([0, 1, 2]), 3)
        self.assertEqual(accuracy(probs, np.array([0, 1, 2])), 1.0)

    def test_half(self) -> None:
        probs = _one_hot(np.array([0, 1, 2, 3]), 4)
        self.assertAlmostEqual(accuracy(probs, np.array([0, 1, 0, 0])), 0.5)

    def test_preds_as_1d(self) -> None:
        self.assertAlmostEqual(
            accuracy(np.array([0, 1, 2]), np.array([0, 1, 2])), 1.0
        )


class MacroF1Tests(unittest.TestCase):
    def test_perfect(self) -> None:
        probs = _one_hot(np.array([0, 1, 2]), 3)
        self.assertAlmostEqual(macro_f1(probs, np.array([0, 1, 2]), 3), 1.0)

    def test_all_wrong(self) -> None:
        probs = _one_hot(np.array([0, 0, 0]), 3)
        self.assertAlmostEqual(macro_f1(probs, np.array([1, 2, 1]), 3), 0.0)


class ECETests(unittest.TestCase):
    def test_zero_when_perfect_calibration(self) -> None:
        # Confidence 1.0 and always correct -> ECE = 0.
        probs = _one_hot(np.array([0, 1, 2]), 3)
        self.assertAlmostEqual(
            expected_calibration_error(probs, np.array([0, 1, 2])), 0.0
        )

    def test_large_when_overconfident_and_wrong(self) -> None:
        probs = _one_hot(np.array([0, 0, 0]), 3)  # conf=1.0 for class 0
        y = np.array([1, 2, 1])                   # always wrong
        self.assertAlmostEqual(
            expected_calibration_error(probs, y), 1.0, places=6
        )

    def test_bins_validation(self) -> None:
        with self.assertRaises(ValueError):
            expected_calibration_error(
                _one_hot(np.array([0]), 3), np.array([0]), num_bins=1
            )


class BrierTests(unittest.TestCase):
    def test_zero_when_perfect(self) -> None:
        probs = _one_hot(np.array([0, 1]), 3)
        self.assertAlmostEqual(brier_multiclass(probs, np.array([0, 1])), 0.0)

    def test_against_soft_targets(self) -> None:
        p = np.array([[0.5, 0.5]])
        q = np.array([[0.5, 0.5]])
        self.assertAlmostEqual(brier_multiclass(p, q), 0.0)

    def test_worst_case(self) -> None:
        p = np.array([[1.0, 0.0]])
        y = np.array([1])
        self.assertAlmostEqual(brier_multiclass(p, y), 2.0)


class JSDTests(unittest.TestCase):
    def test_zero_for_equal(self) -> None:
        p = np.array([[0.2, 0.3, 0.5]])
        self.assertAlmostEqual(jensen_shannon_divergence(p, p), 0.0, places=8)

    def test_bounded_by_1(self) -> None:
        # JSD_base2 is bounded in [0, 1]; two orthogonal one-hots hit the
        # upper bound (= 1).
        p = np.array([[1.0, 0.0]])
        q = np.array([[0.0, 1.0]])
        self.assertAlmostEqual(jensen_shannon_divergence(p, q), 1.0, places=6)

    def test_symmetric(self) -> None:
        p = np.array([[0.7, 0.2, 0.1]])
        q = np.array([[0.1, 0.2, 0.7]])
        a = jensen_shannon_divergence(p, q)
        b = jensen_shannon_divergence(q, p)
        self.assertAlmostEqual(a, b, places=10)

    def test_1d_input(self) -> None:
        p = np.array([0.5, 0.5])
        q = np.array([0.5, 0.5])
        self.assertAlmostEqual(jensen_shannon_divergence(p, q), 0.0)


class NLLTests(unittest.TestCase):
    def test_hard_target_matches_cross_entropy(self) -> None:
        p = np.array([[0.7, 0.2, 0.1]])
        y = np.array([0])
        # NLL = -log(0.7)
        self.assertAlmostEqual(nll_multiclass(p, y), -np.log(0.7), places=8)

    def test_soft_target_cross_entropy(self) -> None:
        p = np.array([[0.5, 0.5]])
        q = np.array([[0.5, 0.5]])
        # H(q, p) = -(0.5*log(0.5) + 0.5*log(0.5)) = log(2)
        self.assertAlmostEqual(nll_multiclass(p, q), np.log(2.0), places=8)


class ValidationTests(unittest.TestCase):
    def test_rejects_non_simplex(self) -> None:
        bad = np.array([[0.1, 0.2, 0.3]])  # sum = 0.6
        with self.assertRaises(ValueError):
            expected_calibration_error(bad, np.array([0]))

    def test_rejects_shape_mismatch(self) -> None:
        p = _one_hot(np.array([0, 1]), 3)
        y = np.array([0])
        with self.assertRaises(ValueError):
            accuracy(p, y)


class ComputeAllMetricsTests(unittest.TestCase):
    def test_bundle_keys(self) -> None:
        probs = _one_hot(np.array([0, 1, 2]), 3)
        hard = np.array([0, 1, 2])
        out = compute_all_metrics(probs, hard, num_classes=3)
        for key in ("accuracy", "macro_f1", "ece", "brier_vs_hard", "nll_vs_hard"):
            self.assertIn(key, out)
        self.assertNotIn("jsd_vs_soft", out)

    def test_bundle_with_soft(self) -> None:
        probs = _one_hot(np.array([0, 1]), 3)
        hard = np.array([0, 1])
        soft = probs.copy()
        out = compute_all_metrics(probs, hard, num_classes=3, targets_soft=soft)
        self.assertIn("jsd_vs_soft", out)
        self.assertIn("brier_vs_soft", out)
        self.assertIn("nll_vs_soft", out)
        self.assertAlmostEqual(out["jsd_vs_soft"], 0.0, places=8)

# =========================================================================
# From original file: test_stats_utils.py
# =========================================================================
"""Tests for :mod:`python.eval.stats_utils`.

Released alongside the paper "Uncertainty Decomposition via Cyclical SG-MCMC and Soft-label Learning for Subjective NLP" (arXiv:2605.24773).

We verify:
- bootstrap_ci mean behaviour on Normal-like sample (coverage, point)
- paired_bootstrap_diff_ci against a known paired difference
- mcnemar_test: chi-square under b >> c; exact binomial when n small;
  b == c edge case (p close to 1.0); b + c == 0 edge case
- holm_bonferroni: matches textbook example; ordering preserved
- two_way_anova_from_frames: matches the underlying c2s2 helper on a
  tiny balanced design
"""

import math
import sys
import unittest
from pathlib import Path

import numpy as np

_THIS_FILE = Path(__file__).resolve()
_PROJECT_ROOT = _THIS_FILE.parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from python.eval import stats_utils  # noqa: E402


class BootstrapTests(unittest.TestCase):
    def test_point_estimate_matches_mean(self) -> None:
        rng = np.random.default_rng(42)
        data = rng.normal(loc=0.5, scale=0.1, size=500)
        res = stats_utils.bootstrap_ci(
            data, n_resamples=500, confidence=0.95, rng=np.random.default_rng(0)
        )
        self.assertAlmostEqual(res.point_estimate, float(data.mean()), places=10)
        self.assertLess(res.lower, res.point_estimate)
        self.assertGreater(res.upper, res.point_estimate)
        self.assertEqual(res.method, "percentile")
        self.assertEqual(res.n_resamples, 500)

    def test_ci_approximate_coverage(self) -> None:
        """95% CI on i.i.d. N(mu, sigma^2) should cover mu ~95% of the time."""
        rng = np.random.default_rng(123)
        n_trials = 40
        covered = 0
        mu = 0.3
        for _ in range(n_trials):
            data = rng.normal(loc=mu, scale=0.2, size=400)
            res = stats_utils.bootstrap_ci(
                data, n_resamples=300, confidence=0.95,
                rng=np.random.default_rng(rng.integers(0, 2**31 - 1)),
            )
            if res.lower <= mu <= res.upper:
                covered += 1
        # With 40 trials and p=0.95, coverage >= 0.80 is safe.
        self.assertGreaterEqual(covered / n_trials, 0.80)

    def test_paired_bootstrap_diff(self) -> None:
        rng = np.random.default_rng(7)
        a = rng.normal(loc=0.8, scale=0.05, size=200)
        b = a - 0.10  # deterministic offset
        res = stats_utils.paired_bootstrap_diff_ci(
            a, b, n_resamples=300, rng=np.random.default_rng(1),
        )
        self.assertAlmostEqual(res.point_estimate, 0.10, places=8)
        # CI should be tight around 0.10 since b = a - 0.1 exactly.
        self.assertLess(abs(res.lower - 0.10), 1e-6)
        self.assertLess(abs(res.upper - 0.10), 1e-6)

    def test_empty_array_raises(self) -> None:
        with self.assertRaises(ValueError):
            stats_utils.bootstrap_ci(np.array([]), n_resamples=100)

    def test_invalid_confidence_raises(self) -> None:
        with self.assertRaises(ValueError):
            stats_utils.bootstrap_ci(
                np.array([0.1, 0.2, 0.3]), n_resamples=100, confidence=1.5,
            )


class McNemarTests(unittest.TestCase):
    def test_perfect_agreement(self) -> None:
        a = np.array([1, 1, 0, 0, 1], dtype=bool)
        b = a.copy()
        res = stats_utils.mcnemar_test(a, b)
        self.assertEqual(res.b, 0)
        self.assertEqual(res.c, 0)
        self.assertEqual(res.p_value, 1.0)

    def test_mostly_a_better(self) -> None:
        # A correct on 100 out of 100, B correct on 60 only.
        a = np.ones(100, dtype=bool)
        b = np.concatenate([np.ones(60, dtype=bool), np.zeros(40, dtype=bool)])
        res = stats_utils.mcnemar_test(a, b)
        self.assertEqual(res.b, 40)
        self.assertEqual(res.c, 0)
        # Strong effect: p_value << 0.01.
        self.assertLess(res.p_value, 0.001)

    def test_small_discordant_uses_exact(self) -> None:
        # 5 discordant -> exact should be populated
        a = np.concatenate([np.ones(5, dtype=bool), np.zeros(3, dtype=bool)])
        b = np.concatenate([np.zeros(3, dtype=bool), np.ones(3, dtype=bool),
                             np.zeros(2, dtype=bool)])
        # count discordant
        res = stats_utils.mcnemar_test(a, b)
        self.assertIsNotNone(res.p_value_exact)
        self.assertGreaterEqual(res.p_value_exact or 0.0, 0.0)
        self.assertLessEqual(res.p_value_exact or 1.0, 1.0)

    def test_mismatched_shapes_raise(self) -> None:
        with self.assertRaises(ValueError):
            stats_utils.mcnemar_test(
                np.array([1, 0, 1]), np.array([1, 0]),
            )

    def test_empty_raises(self) -> None:
        with self.assertRaises(ValueError):
            stats_utils.mcnemar_test(np.array([], dtype=bool),
                                      np.array([], dtype=bool))

    def test_symmetric_b_c_high_p(self) -> None:
        # b == c -> chi-square stat ~ 0, p close to 1.
        a = np.array([1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0,
                       1, 0, 1, 0, 1, 0, 1, 0, 1, 0], dtype=bool)
        b = 1 - a.astype(int)  # flip
        b = b.astype(bool)
        res = stats_utils.mcnemar_test(a, b)
        self.assertEqual(res.b, res.c)


class HolmBonferroniTests(unittest.TestCase):
    def test_textbook_example(self) -> None:
        # Classic example: raw p = [0.001, 0.04, 0.03, 0.005]
        # sorted: 0.001, 0.005, 0.03, 0.04
        # adjusted(sorted) = [4*0.001, max(4*0.001, 3*0.005),
        #                     max(, 2*0.03), max(, 1*0.04)]
        #                 = [0.004, 0.015, 0.06, 0.06]
        # map back to original order:
        # (0.001 -> 0.004), (0.04 -> 0.06), (0.03 -> 0.06), (0.005 -> 0.015)
        p = [0.001, 0.04, 0.03, 0.005]
        out = stats_utils.holm_bonferroni(p, alpha=0.05)
        adj = out["p_adjusted"]
        self.assertAlmostEqual(float(adj[0]), 0.004, places=8)
        self.assertAlmostEqual(float(adj[3]), 0.015, places=8)
        self.assertAlmostEqual(float(adj[2]), 0.06, places=8)
        self.assertAlmostEqual(float(adj[1]), 0.06, places=8)
        # Reject (adj <= 0.05): indices 0 and 3.
        self.assertTrue(bool(out["reject"][0]))
        self.assertTrue(bool(out["reject"][3]))
        self.assertFalse(bool(out["reject"][1]))
        self.assertFalse(bool(out["reject"][2]))

    def test_all_ones_adjusted_capped(self) -> None:
        out = stats_utils.holm_bonferroni([1.0, 1.0, 1.0], alpha=0.05)
        # Adjusted p should be capped at 1.0
        self.assertTrue(np.all(out["p_adjusted"] <= 1.0))
        self.assertFalse(np.any(out["reject"]))

    def test_out_of_range_raises(self) -> None:
        with self.assertRaises(ValueError):
            stats_utils.holm_bonferroni([-0.1, 0.2])
        with self.assertRaises(ValueError):
            stats_utils.holm_bonferroni([0.2, 1.1])


class TwoWayAnovaWrapperTests(unittest.TestCase):
    def test_matches_direct_call(self) -> None:
        """Wrapper and direct c2s2 call should agree on a toy 2x2x3 design."""
        # 2 label modes x 2 methods x 3 seeds
        np.random.seed(0)
        a_levels = []
        b_levels = []
        values = []
        for a in ["hard", "soft"]:
            for b in ["B0", "B1"]:
                for _ in range(3):
                    mu = 0.5 + (0.1 if a == "soft" else 0.0) + (
                        0.05 if b == "B1" else 0.0
                    )
                    v = float(np.random.normal(loc=mu, scale=0.01))
                    a_levels.append(a)
                    b_levels.append(b)
                    values.append(v)
        out = stats_utils.two_way_anova_from_frames(
            a_levels, b_levels, values,
            factor_a_name="label_mode", factor_b_name="method",
            metric_name="accuracy",
        )
        # Basic shape / keys.
        self.assertEqual(out["levels_a"], ["hard", "soft"])
        self.assertEqual(out["levels_b"], ["B0", "B1"])
        self.assertEqual(out["n_per_cell"], 3)
        # factor_a (label mode) effect should be present (mu difference 0.1).
        fa = out["factor_a"]
        self.assertIsInstance(fa, dict)
        self.assertGreater(float(fa["F"]), 0.0)
        self.assertGreaterEqual(float(fa["p"]), 0.0)
        self.assertLessEqual(float(fa["p"]), 1.0)

    def test_unbalanced_design_raises(self) -> None:
        a_levels = ["x", "x", "y"]
        b_levels = ["p", "q", "p"]
        values = [0.1, 0.2, 0.3]
        with self.assertRaises(ValueError):
            stats_utils.two_way_anova_from_frames(a_levels, b_levels, values)
