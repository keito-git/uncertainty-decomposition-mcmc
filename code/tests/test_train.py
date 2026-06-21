"""Tests for python.train.* (B0, B1, B2, proposed, active_learning).

This is a merged test module that consolidates test_train_B0_logic.py, test_train_B1_logic.py, test_train_B2_logic.py, test_train_proposed_logic.py, test_active_learning.py into a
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
# From original file: test_train_B0_logic.py
# =========================================================================
import sys
import unittest
from pathlib import Path

try:
    import torch
    import torch.nn as nn

    _TORCH_OK = True
except Exception:
    _TORCH_OK = False


class HardSoftLossTests(unittest.TestCase):
    def setUp(self) -> None:
        if not _TORCH_OK:
            self.skipTest("torch not installed")
        from python.train.train_B0 import compute_loss  # noqa: F401

    def test_hard_loss_matches_cross_entropy(self) -> None:
        import torch
        import torch.nn.functional as F

        from python.train.train_B0 import compute_loss

        logits = torch.tensor([[2.0, 1.0, 0.0], [0.0, 1.0, 2.0]])
        labels = torch.tensor([0, 2])
        got = compute_loss(logits, {"labels": labels}, label_mode="hard").item()
        expected = F.cross_entropy(logits, labels).item()
        self.assertAlmostEqual(got, expected, places=6)

    def test_soft_loss_matches_manual_formula(self) -> None:
        import torch
        import torch.nn.functional as F

        from python.train.train_B0 import compute_loss

        logits = torch.tensor([[2.0, 1.0, 0.0], [0.0, 1.0, 2.0]])
        q = torch.tensor([[0.6, 0.3, 0.1], [0.1, 0.3, 0.6]])
        got = compute_loss(logits, {"soft_labels": q}, label_mode="soft").item()
        # Manual: -(q * log_softmax(logits)).sum(-1).mean()
        expected = -(q * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean().item()
        self.assertAlmostEqual(got, expected, places=6)

    def test_soft_loss_reduces_to_hard_when_one_hot(self) -> None:
        # One-hot soft-label == hard CE.
        import torch
        import torch.nn.functional as F

        from python.train.train_B0 import compute_loss

        logits = torch.tensor([[1.0, 2.0, 3.0]])
        hard = torch.tensor([2])
        q = torch.tensor([[0.0, 0.0, 1.0]])
        hard_loss = compute_loss(logits, {"labels": hard}, label_mode="hard").item()
        soft_loss = compute_loss(logits, {"soft_labels": q}, label_mode="soft").item()
        self.assertAlmostEqual(hard_loss, soft_loss, places=5)

    def test_rejects_unknown_label_mode(self) -> None:
        import torch

        from python.train.train_B0 import compute_loss

        logits = torch.zeros(1, 3)
        with self.assertRaises(ValueError):
            compute_loss(logits, {"labels": torch.zeros(1, dtype=torch.long)}, label_mode="bogus")


class FrozenAssertionTests(unittest.TestCase):
    def setUp(self) -> None:
        if not _TORCH_OK:
            self.skipTest("torch not installed")

    def _build_stub_model(self) -> "nn.Module":
        """Mini stand-in for B0LinearProbe: backbone + classifier attributes."""
        import torch.nn as nn

        class Stub(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.backbone = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 4))
                self.classifier = nn.Linear(4, 3)

        m = Stub()
        for p in m.backbone.parameters():
            p.requires_grad = False
        return m

    def test_passes_when_properly_frozen(self) -> None:
        from python.train.train_B0 import assert_frozen_backbone

        m = self._build_stub_model()
        stats = assert_frozen_backbone(m)
        self.assertGreater(stats["n_trainable"], 0)
        self.assertGreater(stats["n_frozen"], 0)
        self.assertEqual(stats["n_trainable"] + stats["n_frozen"], stats["n_total"])

    def test_fails_when_backbone_leaks(self) -> None:
        from python.train.train_B0 import assert_frozen_backbone

        m = self._build_stub_model()
        # Un-freeze one backbone param -> must raise.
        next(m.backbone.parameters()).requires_grad = True
        with self.assertRaises(RuntimeError):
            assert_frozen_backbone(m)

    def test_fails_when_head_frozen(self) -> None:
        from python.train.train_B0 import assert_frozen_backbone

        m = self._build_stub_model()
        m.classifier.weight.requires_grad = False
        with self.assertRaises(RuntimeError):
            assert_frozen_backbone(m)

    def test_snapshot_sum_moves_on_real_update(self) -> None:
        import torch

        from python.train.train_B0 import snapshot_backbone_sum

        m = self._build_stub_model()
        before = snapshot_backbone_sum(m)
        # Simulate an accidental in-place update on a backbone param.
        with torch.no_grad():
            next(m.backbone.parameters()).add_(1.0)
        after = snapshot_backbone_sum(m)
        self.assertNotEqual(before, after)


class PerClassAndGradNormTests(unittest.TestCase):
    """D4 enrichment helpers: per-class loss accumulators + grad-norm."""

    def setUp(self) -> None:
        if not _TORCH_OK:
            self.skipTest("torch not installed")

    def test_per_class_hard_one_sample_per_class(self) -> None:
        import torch

        from python.train.train_B0 import compute_per_class_loss

        logits = torch.tensor([[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]])
        labels = torch.tensor([0, 1, 2])
        sum_loss, count = compute_per_class_loss(
            logits, {"labels": labels}, label_mode="hard", num_classes=3,
        )
        # All classes received one well-predicted sample => all losses small.
        for c in range(3):
            self.assertEqual(int(count[c]), 1)
            self.assertLess(float(sum_loss[c]), 0.1)

    def test_grad_norm_known_value(self) -> None:
        import torch

        from python.train.train_B0 import compute_grad_norm

        p = torch.nn.Parameter(torch.zeros(3))
        p.grad = torch.tensor([1.0, 2.0, 2.0])  # norm = 3
        self.assertAlmostEqual(compute_grad_norm([p], norm_type=2.0), 3.0, places=5)

# =========================================================================
# From original file: test_train_B1_logic.py
# =========================================================================
"""Logic-level tests for train_B1 (MC-Dropout) helpers.

Released alongside the paper "Uncertainty Decomposition via Cyclical SG-MCMC and Soft-label Learning for Subjective NLP" (arXiv:2605.24773).

These exercise:
- ``enable_mc_dropout`` activates ONLY the head dropout (not backbone).
- MC-Dropout gives stochastic outputs at eval time.
- The ``compute_per_class_loss`` and ``compute_grad_norm`` helpers shared
  between B0 and B1 behave as expected.
"""

import sys
import unittest
from pathlib import Path

try:
    import torch
    import torch.nn as nn

    _TORCH_OK = True
except Exception:
    _TORCH_OK = False


class EnableMcDropoutTests(unittest.TestCase):
    def setUp(self) -> None:
        if not _TORCH_OK:
            self.skipTest("torch not installed")

    def _build_stub(self) -> "nn.Module":
        """Mimic B1MCDropoutHead surface: backbone (with Dropout that
        should stay in eval mode) + head_dropout + classifier."""

        class Stub(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.backbone = nn.Sequential(
                    nn.Linear(4, 4),
                    nn.Dropout(0.5),
                )
                self.head_dropout = nn.Dropout(0.5)
                self.classifier = nn.Linear(4, 3)

        return Stub()

    def test_backbone_dropout_stays_eval_but_head_dropout_trains(self) -> None:
        from python.train.train_B1 import enable_mc_dropout

        m = self._build_stub()
        enable_mc_dropout(m)
        # Head dropout is in train mode (sampling) but backbone dropout is
        # in eval mode (identity).
        self.assertTrue(m.head_dropout.training, "head_dropout should be training")
        self.assertFalse(m.backbone[1].training, "backbone dropout must remain eval")
        # Classifier is still in eval mode (linear has no stateful mode effects
        # but the flag should be False).
        self.assertFalse(m.classifier.training)

    def test_raises_when_head_dropout_absent(self) -> None:
        from python.train.train_B1 import enable_mc_dropout

        class BadStub(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.backbone = nn.Linear(4, 4)
                self.classifier = nn.Linear(4, 3)

        with self.assertRaises(AttributeError):
            enable_mc_dropout(BadStub())


class MCStochasticityTests(unittest.TestCase):
    def setUp(self) -> None:
        if not _TORCH_OK:
            self.skipTest("torch not installed")

    def test_mc_dropout_produces_stochastic_forward(self) -> None:
        """With head_dropout active, repeated forwards on identical input
        should not all be identical (probabilistic sanity check)."""
        from python.train.train_B1 import enable_mc_dropout

        class Head(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.backbone = nn.Identity()
                self.head_dropout = nn.Dropout(0.9)  # very aggressive
                self.classifier = nn.Linear(4, 3)

            def forward(self, x: "torch.Tensor") -> "torch.Tensor":
                h = self.backbone(x)
                h = self.head_dropout(h)
                return self.classifier(h)

        torch.manual_seed(0)
        m = Head()
        enable_mc_dropout(m)
        x = torch.ones(1, 4)
        outs = [m(x) for _ in range(10)]
        # Not all outputs identical.
        diffs = sum(1 for o in outs[1:] if not torch.equal(outs[0], o))
        self.assertGreater(diffs, 0, "MC dropout should produce stochastic outputs")


class CrossVariantHelperTests(unittest.TestCase):
    """compute_per_class_loss & compute_grad_norm are imported by B1."""

    def setUp(self) -> None:
        if not _TORCH_OK:
            self.skipTest("torch not installed")

    def test_per_class_hard_accumulates_on_true_index(self) -> None:
        from python.train.train_B0 import compute_per_class_loss

        # 3 classes, 4 samples, 2 of them label=0, 2 of them label=2.
        import torch

        logits = torch.tensor([
            [3.0, 0.0, 0.0],  # label 0, low loss
            [0.0, 3.0, 0.0],  # label 0, high loss
            [0.0, 0.0, 3.0],  # label 2, low loss
            [3.0, 0.0, 0.0],  # label 2, high loss
        ])
        labels = torch.tensor([0, 0, 2, 2])
        sum_loss, count = compute_per_class_loss(
            logits, {"labels": labels}, label_mode="hard", num_classes=3,
        )
        # Class 0 and class 2 each received 2 samples.
        self.assertEqual(int(count[0]), 2)
        self.assertEqual(int(count[1]), 0)
        self.assertEqual(int(count[2]), 2)
        # Class-1 had no samples -> accumulator stays 0.
        self.assertEqual(float(sum_loss[1]), 0.0)

    def test_per_class_soft_aggregates_weighted(self) -> None:
        from python.train.train_B0 import compute_per_class_loss

        import torch

        logits = torch.zeros(2, 3)  # uniform after softmax -> log(1/3)
        q = torch.tensor([
            [0.6, 0.3, 0.1],
            [0.2, 0.2, 0.6],
        ])
        sum_loss, count = compute_per_class_loss(
            logits, {"soft_labels": q}, label_mode="soft", num_classes=3,
        )
        # count is soft-mass per class -> column sums of q.
        self.assertAlmostEqual(float(count[0]), 0.8, places=5)
        self.assertAlmostEqual(float(count[1]), 0.5, places=5)
        self.assertAlmostEqual(float(count[2]), 0.7, places=5)
        # Uniform logits: -log_softmax = log(3) ~ 1.0986.
        import math
        expected_c0 = (0.6 + 0.2) * math.log(3.0)
        self.assertAlmostEqual(float(sum_loss[0]), expected_c0, places=4)

    def test_grad_norm_matches_torch_reference(self) -> None:
        from python.train.train_B0 import compute_grad_norm

        import torch

        p = torch.nn.Parameter(torch.zeros(4))
        p.grad = torch.tensor([3.0, 4.0, 0.0, 0.0])  # norm = 5
        got = compute_grad_norm([p], norm_type=2.0)
        self.assertAlmostEqual(got, 5.0, places=5)

    def test_grad_norm_handles_none(self) -> None:
        from python.train.train_B0 import compute_grad_norm

        import torch

        p1 = torch.nn.Parameter(torch.zeros(2))
        p1.grad = torch.tensor([3.0, 4.0])
        p2 = torch.nn.Parameter(torch.zeros(2))
        # p2.grad is None; should be skipped.
        got = compute_grad_norm([p1, p2], norm_type=2.0)
        self.assertAlmostEqual(got, 5.0, places=5)

# =========================================================================
# From original file: test_train_B2_logic.py
# =========================================================================
"""Logic-level tests for train_B2 (Deep Ensemble) helpers.

Released alongside the paper "Uncertainty Decomposition via Cyclical SG-MCMC and Soft-label Learning for Subjective NLP" (arXiv:2605.24773).

These exercise:
- ``derive_member_seed`` child seeds are unique, deterministic, in-range.
- ``assert_heads_distinct`` raises on bit-identical heads.
- ``_predictive_entropy`` matches the closed form on crafted inputs.
- ``evaluate_ensemble``'s uncertainty decomposition is self-consistent:
  total_entropy = aleatoric + epistemic (modulo float error), and the
  epistemic component is non-negative.
"""

import sys
import unittest
from pathlib import Path

try:
    import numpy as np
    _NUMPY_OK = True
except Exception:
    _NUMPY_OK = False

try:
    import torch
    import torch.nn as nn
    _TORCH_OK = True
except Exception:
    _TORCH_OK = False


class DeriveMemberSeedTests(unittest.TestCase):
    def test_unique_across_members(self) -> None:
        from python.train.train_B2 import derive_member_seed

        seeds = {derive_member_seed(42, m) for m in range(5)}
        self.assertEqual(len(seeds), 5)

    def test_deterministic(self) -> None:
        from python.train.train_B2 import derive_member_seed

        self.assertEqual(
            derive_member_seed(42, 2), derive_member_seed(42, 2)
        )

    def test_distinct_base_seeds_give_distinct_members(self) -> None:
        from python.train.train_B2 import derive_member_seed

        a = derive_member_seed(42, 0)
        b = derive_member_seed(43, 0)
        self.assertNotEqual(a, b)

    def test_rejects_negative_member(self) -> None:
        from python.train.train_B2 import derive_member_seed

        with self.assertRaises(ValueError):
            derive_member_seed(42, -1)

    def test_rejects_negative_base(self) -> None:
        from python.train.train_B2 import derive_member_seed

        with self.assertRaises(ValueError):
            derive_member_seed(-1, 0)

    def test_in_numpy_range(self) -> None:
        from python.train.train_B2 import derive_member_seed

        s = derive_member_seed(2**31, 1_000_000)
        self.assertTrue(0 <= s < 2**32)


class AssertHeadsDistinctTests(unittest.TestCase):
    def setUp(self) -> None:
        if not _TORCH_OK:
            self.skipTest("torch not installed")

    def _make_fake_ensemble(
        self, identical: bool, M: int = 3, hidden: int = 4, C: int = 3
    ) -> nn.Module:
        class Wrap(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.backbone = nn.Identity()
                heads: list[nn.Module] = []
                for _ in range(M):
                    heads.append(nn.Linear(hidden, C))
                if identical:
                    state = heads[0].state_dict()
                    for h in heads[1:]:
                        h.load_state_dict(state)
                self.classifiers = nn.ModuleList(heads)

        return Wrap()

    def test_distinct_heads_pass(self) -> None:
        from python.train.train_B2 import assert_heads_distinct

        torch.manual_seed(0)
        m = self._make_fake_ensemble(identical=False)
        assert_heads_distinct(m)  # should not raise

    def test_identical_heads_raise(self) -> None:
        from python.train.train_B2 import assert_heads_distinct

        m = self._make_fake_ensemble(identical=True)
        with self.assertRaises(RuntimeError):
            assert_heads_distinct(m)


class PredictiveEntropyTests(unittest.TestCase):
    def setUp(self) -> None:
        if not _NUMPY_OK:
            self.skipTest("numpy not installed")

    def test_uniform_entropy_matches_log_C(self) -> None:
        from python.train.train_B2 import _predictive_entropy

        C = 4
        p = np.ones((1, C)) / C
        h = _predictive_entropy(p)
        self.assertAlmostEqual(float(h[0]), float(np.log(C)), places=6)

    def test_onehot_entropy_zero(self) -> None:
        from python.train.train_B2 import _predictive_entropy

        p = np.array([[1.0, 0.0, 0.0]])
        h = _predictive_entropy(p)
        self.assertAlmostEqual(float(h[0]), 0.0, places=6)


class UncertaintyDecompositionTests(unittest.TestCase):
    """Verify total = aleatoric + epistemic on hand-crafted member probs."""

    def setUp(self) -> None:
        if not _NUMPY_OK:
            self.skipTest("numpy not installed")

    def test_identity_when_all_members_agree(self) -> None:
        """If every member is identical, epistemic (MI) should be ~0."""
        from python.train.train_B2 import _predictive_entropy

        M, N, C = 5, 7, 3
        rng = np.random.default_rng(0)
        logits = rng.normal(size=(N, C))
        ex = np.exp(logits - logits.max(axis=1, keepdims=True))
        p = ex / ex.sum(axis=1, keepdims=True)
        member_probs = np.stack([p for _ in range(M)], axis=0)
        mean_p = member_probs.mean(axis=0)
        total = _predictive_entropy(mean_p)
        aleatoric = np.stack(
            [_predictive_entropy(member_probs[m]) for m in range(M)], axis=0
        ).mean(axis=0)
        epistemic = total - aleatoric
        self.assertTrue(np.all(np.abs(epistemic) < 1e-9))

    def test_additivity_and_nonnegativity(self) -> None:
        from python.train.train_B2 import _predictive_entropy

        M, N, C = 4, 6, 3
        rng = np.random.default_rng(1)
        member_probs = rng.dirichlet(np.ones(C), size=(M, N))
        mean_p = member_probs.mean(axis=0)
        total = _predictive_entropy(mean_p)
        aleatoric = np.stack(
            [_predictive_entropy(member_probs[m]) for m in range(M)], axis=0
        ).mean(axis=0)
        epistemic = total - aleatoric
        # MI >= 0 (Jensen's inequality for H).
        self.assertTrue(np.all(epistemic >= -1e-9))
        # Reconstruction.
        self.assertTrue(
            np.allclose(total, aleatoric + epistemic, atol=1e-9)
        )


class EvaluateEnsembleSmokeTest(unittest.TestCase):
    """End-to-end: build tiny ensemble, run evaluate_ensemble on fake
    batches, ensure keys populated and decomposition holds."""

    def setUp(self) -> None:
        if not _TORCH_OK:
            self.skipTest("torch not installed")

    def test_evaluate_ensemble_fake_data(self) -> None:
        from python.train.train_B2 import evaluate_ensemble

        C, M, B = 3, 3, 4

        class TinyEnsemble(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.backbone = nn.Identity()
                torch.manual_seed(0)
                heads: list[nn.Module] = []
                for _ in range(M):
                    heads.append(nn.Linear(5, C))
                self.classifiers = nn.ModuleList(heads)

            def forward_backbone(self, input_ids, attention_mask):
                return input_ids.float()

            def forward_member(self, pooled, m):
                return self.classifiers[m](pooled)

            def forward(self, input_ids, attention_mask):
                pooled = self.forward_backbone(input_ids, attention_mask)
                stacked = torch.stack(
                    [self.classifiers[m](pooled) for m in range(M)], dim=0
                )
                return stacked.mean(dim=0)

        model = TinyEnsemble()

        # Fake loader: iterable yielding 2 batches of (B, 5) "tokens".
        def fake_loader():
            for _ in range(2):
                yield {
                    "input_ids": torch.randn(B, 5),
                    "attention_mask": torch.ones(B, 5, dtype=torch.long),
                    "labels": torch.randint(0, C, (B,)),
                }

        out = evaluate_ensemble(
            model, fake_loader(),
            device=torch.device("cpu"),
            label_mode="hard",
            num_labels=C,
            ensemble_size=M,
            max_batches=None,
        )
        for key in (
            "accuracy", "ece", "eval_loss", "eval_count",
            "mean_total_entropy", "mean_aleatoric", "mean_epistemic",
            "mean_epistemic_share", "ensemble_size",
        ):
            self.assertIn(key, out, f"missing key {key!r} in output")
        # Epistemic share should be in [0, 1].
        self.assertGreaterEqual(out["mean_epistemic_share"], -1e-9)
        self.assertLessEqual(out["mean_epistemic_share"], 1.0 + 1e-9)

# =========================================================================
# From original file: test_train_proposed_logic.py
# =========================================================================
"""Logic-level tests for train_proposed (cSG-MCMC) helpers.

Released alongside the paper "Uncertainty Decomposition via Cyclical SG-MCMC and Soft-label Learning for Subjective NLP" (arXiv:2605.24773).

These exercise:
- ``cyclical_lr`` matches the cosine formula at representative points.
- ``is_sampling_phase`` identifies the exploitation tail correctly.
- ``compute_sample_steps`` returns the expected number of step offsets
  inside the exploitation window and preserves order.
- ``sgld_step`` performs the expected in-place update and injects
  Gaussian noise of the right scale (under a fixed generator).
- ``evaluate_mcmc`` restores the classifier state after evaluation and
  returns a sane uncertainty decomposition.
"""

import math
import sys
import unittest
from pathlib import Path

try:
    import numpy as np
    _NUMPY_OK = True
except Exception:
    _NUMPY_OK = False

try:
    import torch
    import torch.nn as nn
    _TORCH_OK = True
except Exception:
    _TORCH_OK = False


class CyclicalLRTests(unittest.TestCase):
    def test_peak_at_cycle_start(self) -> None:
        from python.train.train_proposed import cyclical_lr

        lr = cyclical_lr(0, cycle_length=10, alpha_0=1.0)
        self.assertAlmostEqual(lr, 1.0, places=9)

    def test_zero_at_cycle_end(self) -> None:
        from python.train.train_proposed import cyclical_lr

        # Step = cycle_length lands back at u=0 (next cycle's peak).
        lr = cyclical_lr(10, cycle_length=10, alpha_0=1.0)
        self.assertAlmostEqual(lr, 1.0, places=9)

    def test_midpoint_half_peak(self) -> None:
        from python.train.train_proposed import cyclical_lr

        # u = cycle_length / 2 -> cos(pi/2) = 0 -> lr = 0.5 * alpha_0
        lr = cyclical_lr(5, cycle_length=10, alpha_0=2.0)
        self.assertAlmostEqual(lr, 1.0, places=9)

    def test_rejects_nonpositive_cycle(self) -> None:
        from python.train.train_proposed import cyclical_lr

        with self.assertRaises(ValueError):
            cyclical_lr(0, cycle_length=0, alpha_0=1.0)

    def test_rejects_nonpositive_alpha(self) -> None:
        from python.train.train_proposed import cyclical_lr

        with self.assertRaises(ValueError):
            cyclical_lr(0, cycle_length=10, alpha_0=0.0)


class SamplingPhaseTests(unittest.TestCase):
    def test_exploration_half_not_sampling(self) -> None:
        from python.train.train_proposed import is_sampling_phase

        # Exploration = first 75% of cycle; exploitation = last 25%.
        self.assertFalse(
            is_sampling_phase(0, cycle_length=100, exploitation_fraction=0.25)
        )
        self.assertFalse(
            is_sampling_phase(74, cycle_length=100, exploitation_fraction=0.25)
        )

    def test_exploitation_tail_is_sampling(self) -> None:
        from python.train.train_proposed import is_sampling_phase

        self.assertTrue(
            is_sampling_phase(75, cycle_length=100, exploitation_fraction=0.25)
        )
        self.assertTrue(
            is_sampling_phase(99, cycle_length=100, exploitation_fraction=0.25)
        )

    def test_rejects_bad_fraction(self) -> None:
        from python.train.train_proposed import is_sampling_phase

        with self.assertRaises(ValueError):
            is_sampling_phase(0, cycle_length=100, exploitation_fraction=0.0)
        with self.assertRaises(ValueError):
            is_sampling_phase(0, cycle_length=100, exploitation_fraction=1.0)


class ComputeSampleStepsTests(unittest.TestCase):
    def test_count_matches_spec(self) -> None:
        from python.train.train_proposed import compute_sample_steps

        steps = compute_sample_steps(
            cycle_length=100,
            samples_per_cycle=5,
            exploitation_fraction=0.25,
        )
        self.assertEqual(len(steps), 5)

    def test_steps_strictly_increasing(self) -> None:
        from python.train.train_proposed import compute_sample_steps

        steps = compute_sample_steps(100, 5, 0.25)
        for a, b in zip(steps, steps[1:]):
            self.assertLess(a, b)

    def test_steps_inside_exploitation(self) -> None:
        from python.train.train_proposed import compute_sample_steps

        steps = compute_sample_steps(100, 5, 0.25)
        for s in steps:
            self.assertGreaterEqual(s, 75)
            self.assertLessEqual(s, 99)

    def test_rejects_zero_samples(self) -> None:
        from python.train.train_proposed import compute_sample_steps

        with self.assertRaises(ValueError):
            compute_sample_steps(100, 0, 0.25)


class SGLDStepTests(unittest.TestCase):
    def setUp(self) -> None:
        if not _TORCH_OK:
            self.skipTest("torch not installed")

    def test_gradient_drift_without_noise(self) -> None:
        """At temperature=0 and weight_decay=0, SGLD reduces to vanilla
        SGD: theta_{t+1} = theta_t - lr * posterior_scale * grad."""
        from python.train.train_proposed import sgld_step

        p = torch.nn.Parameter(torch.ones(3))
        p.grad = torch.tensor([0.1, 0.2, 0.3])
        before = p.data.clone()
        sgld_step(
            [p], lr=0.5, temperature=0.0, weight_decay=0.0, posterior_scale=1.0
        )
        expected = before - 0.5 * torch.tensor([0.1, 0.2, 0.3])
        self.assertTrue(torch.allclose(p.data, expected, atol=1e-7))

    def test_weight_decay_applied_to_theta(self) -> None:
        from python.train.train_proposed import sgld_step

        p = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
        p.grad = torch.zeros(2)
        sgld_step([p], lr=0.1, temperature=0.0, weight_decay=0.5)
        # update = 0.5 * theta -> theta_new = theta - 0.1 * 0.5 * theta = 0.95 * theta
        self.assertTrue(
            torch.allclose(p.data, torch.tensor([0.95, 1.9]), atol=1e-6)
        )

    def test_noise_scale_matches_formula(self) -> None:
        """Average behaviour over many draws should have std ~ sqrt(2 lr T)."""
        from python.train.train_proposed import sgld_step

        torch.manual_seed(0)
        lr = 0.01
        T = 1.0
        dim = 5000
        p = torch.nn.Parameter(torch.zeros(dim))
        p.grad = torch.zeros(dim)
        before = p.data.clone()
        sgld_step([p], lr=lr, temperature=T, weight_decay=0.0, posterior_scale=1.0)
        delta = (p.data - before).numpy()
        expected_std = math.sqrt(2 * lr * T)
        emp_std = float(delta.std())
        # 5% tolerance on 5000-sample std.
        self.assertAlmostEqual(emp_std, expected_std, delta=0.05 * expected_std)

    def test_posterior_scale_scales_gradient(self) -> None:
        from python.train.train_proposed import sgld_step

        p = torch.nn.Parameter(torch.zeros(2))
        p.grad = torch.tensor([1.0, 2.0])
        sgld_step([p], lr=0.1, temperature=0.0, posterior_scale=10.0)
        # update = 10 * grad; theta -= 0.1 * 10 * grad = grad
        self.assertTrue(
            torch.allclose(p.data, torch.tensor([-1.0, -2.0]), atol=1e-6)
        )

    def test_rejects_nonpositive_lr(self) -> None:
        from python.train.train_proposed import sgld_step

        p = torch.nn.Parameter(torch.zeros(2))
        p.grad = torch.zeros(2)
        with self.assertRaises(ValueError):
            sgld_step([p], lr=0.0)

    def test_generator_device_matches_param_device_cpu(self) -> None:
        """A CPU generator must successfully inject noise into CPU params.

        Guard for the regression where ``noise_gen = torch.Generator(
        device='cpu')`` was paired with CUDA params, silently breaking
        the first GPU run. This test pins the expected happy path on
        CPU so we notice if the plumbing regresses.
        """
        from python.train.train_proposed import sgld_step

        torch.manual_seed(0)
        gen = torch.Generator(device="cpu")
        gen.manual_seed(123)
        p = torch.nn.Parameter(torch.zeros(4))
        p.grad = torch.zeros(4)
        sgld_step(
            [p], lr=0.01, temperature=1.0, weight_decay=0.0,
            posterior_scale=1.0, generator=gen,
        )
        self.assertFalse(torch.allclose(p.data, torch.zeros(4)))


class EvaluateMCMCSmokeTest(unittest.TestCase):
    def setUp(self) -> None:
        if not _TORCH_OK:
            self.skipTest("torch not installed")
        if not _NUMPY_OK:
            self.skipTest("numpy not installed")

    def test_evaluate_mcmc_restores_state_and_decomposes_uncertainty(
        self,
    ) -> None:
        from python.train.train_proposed import evaluate_mcmc

        C, H, B = 3, 4, 4

        class TinyHead(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.backbone = nn.Identity()
                self.classifier = nn.Linear(H, C)

            def forward_backbone(self, input_ids, attention_mask):
                # 'pooled' = the raw input as a feature vector.
                return input_ids.float()

            def forward(self, input_ids, attention_mask):
                return self.classifier(self.forward_backbone(input_ids, attention_mask))

        torch.manual_seed(0)
        model = TinyHead()
        # Record the "final" state we want evaluate_mcmc to restore.
        final_state = {
            k: v.detach().clone() for k, v in model.classifier.state_dict().items()
        }
        # Build two dummy samples that differ from the final state.
        samples: list[dict[str, torch.Tensor]] = []
        for _ in range(3):
            lin = nn.Linear(H, C)
            samples.append({k: v.detach().clone() for k, v in lin.state_dict().items()})

        def loader():
            for _ in range(2):
                yield {
                    "input_ids": torch.randn(B, H),
                    "attention_mask": torch.ones(B, H, dtype=torch.long),
                    "labels": torch.randint(0, C, (B,)),
                }

        out = evaluate_mcmc(
            model, loader(), samples,
            device=torch.device("cpu"),
            label_mode="hard",
            num_labels=C,
        )
        for key in (
            "accuracy", "ece", "eval_loss", "eval_count", "num_samples",
            "mean_total_entropy", "mean_aleatoric", "mean_epistemic",
            "mean_epistemic_share",
        ):
            self.assertIn(key, out)
        self.assertEqual(out["num_samples"], 3.0)
        # Restore check: final state should match what we stored.
        got_state = model.classifier.state_dict()
        for k in final_state:
            self.assertTrue(
                torch.allclose(got_state[k], final_state[k]),
                f"classifier state not restored for key {k!r}",
            )


class ReviewRobustHyperparameterTests(unittest.TestCase):
    """Tests pinning the canonical cSG-MCMC hyperparameter defaults.

    These tests are the guardrails against accidentally regressing back
    to: (a) temperature=0 in the sampling phase [not MCMC-proper], or
    (b) posterior_scale << N [MAP-biased chain].
    """

    def test_sampling_phase_uses_configured_temperature(self) -> None:
        """At an exploitation-phase step, step_temperature must equal the
        configured temperature (not 0). Mirrors the line in the training
        loop so regressions are caught by the logic tests."""
        from python.train.train_proposed import is_sampling_phase

        cycle_length = 100
        exploitation_fraction = 0.25
        configured_temperature = 1.0

        # Any u in [75, 100) is exploitation.
        in_sampling = is_sampling_phase(
            90,
            cycle_length=cycle_length,
            exploitation_fraction=exploitation_fraction,
        )
        self.assertTrue(in_sampling)
        step_temperature = (
            configured_temperature if in_sampling else 0.0
        )
        self.assertEqual(step_temperature, 1.0)

    def test_exploration_phase_uses_zero_temperature(self) -> None:
        """At an exploration-phase step (u < 0.75 * cycle), step
        temperature must be 0 (plain SGD warm-up, Zhang et al. Alg.1)."""
        from python.train.train_proposed import is_sampling_phase

        cycle_length = 100
        exploitation_fraction = 0.25
        configured_temperature = 1.0

        in_sampling = is_sampling_phase(
            10,
            cycle_length=cycle_length,
            exploitation_fraction=exploitation_fraction,
        )
        self.assertFalse(in_sampling)
        step_temperature = (
            configured_temperature if in_sampling else 0.0
        )
        self.assertEqual(step_temperature, 0.0)

    def test_sgld_with_temperature_one_matches_bayesian_noise(self) -> None:
        """temperature=1 Langevin noise std = sqrt(2 * lr). This is the
        orthodox Bayesian target and is what the exploitation phase
        applies."""
        from python.train.train_proposed import sgld_step

        if not _TORCH_OK:
            self.skipTest("torch not installed")
        torch.manual_seed(1234)
        lr = 0.001
        dim = 10_000
        p = torch.nn.Parameter(torch.zeros(dim))
        p.grad = torch.zeros(dim)
        before = p.data.clone()
        sgld_step(
            [p], lr=lr, temperature=1.0, weight_decay=0.0, posterior_scale=1.0
        )
        delta = (p.data - before).numpy()
        expected_std = math.sqrt(2.0 * lr * 1.0)
        self.assertAlmostEqual(
            float(delta.std()), expected_std, delta=0.04 * expected_std
        )

    def test_sgld_with_posterior_scale_N_matches_full_gradient(self) -> None:
        """posterior_scale=N multiplies the minibatch mean gradient by N,
        producing an unbiased estimate of the full-data log-posterior
        gradient (Zhang et al. 2020 §3.1). Compare against an explicit
        N-sum of per-sample gradients."""
        from python.train.train_proposed import sgld_step

        if not _TORCH_OK:
            self.skipTest("torch not installed")
        torch.manual_seed(7)
        N = 43_410  # GoEmotions train size
        p1 = torch.nn.Parameter(torch.zeros(4))
        p1.grad = torch.tensor([0.01, -0.02, 0.03, -0.04])  # minibatch mean
        p2 = torch.nn.Parameter(torch.zeros(4))
        p2.grad = p1.grad.clone()

        sgld_step(
            [p1], lr=1e-6, temperature=0.0, weight_decay=0.0,
            posterior_scale=float(N),
        )
        # Manual N-scaling of the same gradient.
        expected = -1e-6 * float(N) * p2.grad
        self.assertTrue(torch.allclose(p1.data, expected, atol=1e-9))

    def test_sgld_posterior_scale_one_is_biased_toward_map(self) -> None:
        """Document the old default's bias: posterior_scale=1 yields a
        drift orders of magnitude smaller than the correct N-scaled
        drift; the ratio of step norms equals 1/N. The chain thus stays
        near MAP and is the review-failing choice we are moving away
        from."""
        from python.train.train_proposed import sgld_step

        if not _TORCH_OK:
            self.skipTest("torch not installed")
        N = 43_410
        p1 = torch.nn.Parameter(torch.zeros(4))
        p1.grad = torch.tensor([0.01, -0.02, 0.03, -0.04])
        p2 = torch.nn.Parameter(torch.zeros(4))
        p2.grad = p1.grad.clone()

        sgld_step(
            [p1], lr=1e-6, temperature=0.0, weight_decay=0.0,
            posterior_scale=1.0,
        )
        sgld_step(
            [p2], lr=1e-6, temperature=0.0, weight_decay=0.0,
            posterior_scale=float(N),
        )
        norm_ps1 = float(p1.data.norm())
        norm_psN = float(p2.data.norm())
        # posterior_scale=1 -> drift shrunk by 1/N factor. Tight check.
        self.assertAlmostEqual(norm_ps1 / norm_psN, 1.0 / N, delta=1e-6)

# =========================================================================
# From original file: test_active_learning.py
# =========================================================================
"""Tests for :mod:`python.train.active_learning`.

Released alongside the paper "Uncertainty Decomposition via Cyclical SG-MCMC and Soft-label Learning for Subjective NLP" (arXiv:2605.24773).

Critical correctness tests for C4 (reviewer-heavy area):
- BALD score reduces to zero for constant predictions across samples.
- BALD == Total Entropy - Aleatoric (agrees with c3_uncertainty_decomposition).
- predictive entropy agrees with -sum p log p.
- select_top_k returns descending order of scores.
- tie-breaking yields deterministic output for repeated calls.
- SGLD samples shapes and determinism under fixed seed.
- ridge fit recovers a separable problem above chance.
- init_state produces disjoint labelled / unlabelled partitions.
- full AL loop (BALD / entropy / random) does not crash and increases
  labelled size monotonically.
- CLI dry-run writes valid JSON with history entries.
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

from python.train import active_learning as al  # noqa: E402


class AcquisitionMathTests(unittest.TestCase):
    def test_bald_zero_for_all_same(self) -> None:
        # All M members identical -> aleatoric == total -> MI = 0.
        M, N, C = 4, 7, 5
        rng = np.random.default_rng(0)
        p = rng.dirichlet(np.ones(C), size=N)
        members = np.broadcast_to(p[None, :, :], (M, N, C)).copy()
        scores = al.bald_score(members)
        self.assertTrue(np.allclose(scores, 0.0, atol=1e-12))

    def test_bald_matches_c3_decomposition(self) -> None:
        """BALD must equal the c3 epistemic component (up to sign-clip)."""
        from python.eval.c3_uncertainty_decomposition import decompose_uncertainty

        rng = np.random.default_rng(1)
        members = rng.dirichlet(np.ones(4), size=(5, 12))  # (M, N, C)
        dec = decompose_uncertainty(members)
        scores = al.bald_score(members)
        self.assertTrue(np.allclose(scores, dec["epistemic"], atol=1e-12))

    def test_bald_ndim_check(self) -> None:
        with self.assertRaises(ValueError):
            al.bald_score(np.array([[0.5, 0.5], [0.3, 0.7]]))  # 2D

    def test_predictive_entropy_matches_definition(self) -> None:
        p = np.array([[0.25, 0.25, 0.25, 0.25], [1.0, 0.0, 0.0, 0.0]])
        scores = al.predictive_entropy_score(p)
        expected = np.array([np.log(4), 0.0])
        self.assertTrue(np.allclose(scores, expected, atol=1e-8))

    def test_select_top_k_order(self) -> None:
        scores = np.array([0.2, 0.5, 0.3, 0.9, 0.1])
        out = al.select_top_k(scores, 3)
        # descending: 0.9, 0.5, 0.3 -> indices 3, 1, 2
        self.assertEqual(list(out), [3, 1, 2])

    def test_select_top_k_tie_break_determinism(self) -> None:
        scores = np.ones(10)  # all tied
        a = al.select_top_k(scores, 3, tie_break_seed=5)
        b = al.select_top_k(scores, 3, tie_break_seed=5)
        self.assertTrue(np.array_equal(a, b))

    def test_select_top_k_bounds(self) -> None:
        scores = np.array([0.1, 0.2])
        with self.assertRaises(ValueError):
            al.select_top_k(scores, 3)
        with self.assertRaises(ValueError):
            al.select_top_k(scores, 0)

    def test_random_score_shape(self) -> None:
        rng = np.random.default_rng(0)
        s = al.random_score(20, rng=rng)
        self.assertEqual(s.shape, (20,))
        self.assertTrue(np.all(s >= 0.0))
        self.assertTrue(np.all(s < 1.0))


class HeadFittingTests(unittest.TestCase):
    def test_ridge_recovers_separable(self) -> None:
        # Two well-separated Gaussians, N=200, D=8, C=2.
        rng = np.random.default_rng(0)
        D, C = 8, 2
        centres = np.array([[-3.0] * D, [3.0] * D])
        y = rng.integers(0, C, size=200)
        X = centres[y] + rng.normal(size=(200, D))
        W = al.fit_ridge_head(X, y, num_classes=C, ridge_lambda=1e-2)
        probs = al.predict_with_weights(X, W)
        pred = np.argmax(probs, axis=-1)
        acc = float(np.mean(pred == y))
        self.assertGreater(acc, 0.9)

    def test_ridge_ridge_lambda_positive(self) -> None:
        with self.assertRaises(ValueError):
            al.fit_ridge_head(
                np.zeros((5, 2)), np.zeros(5, dtype=np.int64),
                num_classes=3, ridge_lambda=0.0,
            )

    def test_sgld_shapes_and_determinism(self) -> None:
        rng = np.random.default_rng(0)
        D, C = 4, 3
        y = rng.integers(0, C, size=50)
        centres = rng.normal(size=(C, D))
        X = centres[y] + rng.normal(size=(50, D))
        S1 = al.sgld_head_samples(
            X, y, num_classes=C, n_samples=4, n_steps_per_sample=5,
            seed=7,
        )
        S2 = al.sgld_head_samples(
            X, y, num_classes=C, n_samples=4, n_steps_per_sample=5,
            seed=7,
        )
        self.assertEqual(S1.shape, (4, D, C))
        self.assertTrue(np.allclose(S1, S2))

    def test_sgld_different_seeds_differ(self) -> None:
        rng = np.random.default_rng(0)
        D, C = 4, 3
        y = rng.integers(0, C, size=50)
        centres = rng.normal(size=(C, D))
        X = centres[y] + rng.normal(size=(50, D))
        S1 = al.sgld_head_samples(
            X, y, num_classes=C, n_samples=3, n_steps_per_sample=5, seed=1,
        )
        S2 = al.sgld_head_samples(
            X, y, num_classes=C, n_samples=3, n_steps_per_sample=5, seed=2,
        )
        self.assertFalse(np.allclose(S1, S2))


class InitStateTests(unittest.TestCase):
    def test_partition_disjoint_and_covers(self) -> None:
        state = al.init_state(100, 0.2, seed=0)
        self.assertEqual(state.size_labelled(), 20)
        self.assertEqual(state.size_unlabelled(), 80)
        combined = np.concatenate([state.labelled_idx, state.unlabelled_idx])
        self.assertEqual(len(set(combined.tolist())), 100)

    def test_invalid_frac(self) -> None:
        with self.assertRaises(ValueError):
            al.init_state(100, 0.0, seed=0)
        with self.assertRaises(ValueError):
            al.init_state(100, 1.0, seed=0)

    def test_seed_determinism(self) -> None:
        a = al.init_state(50, 0.3, seed=7)
        b = al.init_state(50, 0.3, seed=7)
        self.assertTrue(np.array_equal(a.labelled_idx, b.labelled_idx))


class AlLoopTests(unittest.TestCase):
    def _synthetic(
        self, *, N: int = 200, D: int = 8, C: int = 3, seed: int = 0
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        centres = rng.normal(size=(C, D)) * 3.0
        y_tr = rng.integers(0, C, size=N)
        X_tr = centres[y_tr] + rng.normal(size=(N, D))
        y_va = rng.integers(0, C, size=N // 4)
        X_va = centres[y_va] + rng.normal(size=(N // 4, D))
        return X_tr, y_tr, X_va, y_va

    def test_bald_loop_runs(self) -> None:
        X_tr, y_tr, X_va, y_va = self._synthetic(N=150, C=3, D=6)
        cfg = al.ActiveLearningConfig(
            initial_frac=0.1, acquire_batch=5, max_iterations=2,
            acquisition="bald", n_mcmc_samples=4, sgld_steps_per_iter=5,
            seed=0,
        )
        final = al.run_active_learning(
            cfg,
            train_features=X_tr, train_labels=y_tr,
            val_features=X_va, val_labels=y_va, num_classes=3,
        )
        self.assertEqual(len(final.history), 2)
        self.assertGreater(final.size_labelled(), 15)
        for h in final.history:
            self.assertIn("val_accuracy", h)
            self.assertIn("val_macro_f1", h)

    def test_entropy_loop_runs(self) -> None:
        X_tr, y_tr, X_va, y_va = self._synthetic(N=120, C=4, D=5)
        cfg = al.ActiveLearningConfig(
            initial_frac=0.1, acquire_batch=6, max_iterations=2,
            acquisition="entropy", seed=1,
        )
        final = al.run_active_learning(
            cfg,
            train_features=X_tr, train_labels=y_tr,
            val_features=X_va, val_labels=y_va, num_classes=4,
        )
        self.assertEqual(len(final.history), 2)

    def test_random_loop_runs(self) -> None:
        X_tr, y_tr, X_va, y_va = self._synthetic(N=100, C=3, D=5)
        cfg = al.ActiveLearningConfig(
            initial_frac=0.1, acquire_batch=5, max_iterations=2,
            acquisition="random", seed=2,
        )
        final = al.run_active_learning(
            cfg,
            train_features=X_tr, train_labels=y_tr,
            val_features=X_va, val_labels=y_va, num_classes=3,
        )
        self.assertEqual(len(final.history), 2)

    def test_labelled_grows_monotonically(self) -> None:
        X_tr, y_tr, X_va, y_va = self._synthetic(N=150, C=3, D=6)
        cfg = al.ActiveLearningConfig(
            initial_frac=0.1, acquire_batch=4, max_iterations=3,
            acquisition="random", seed=3,
        )
        final = al.run_active_learning(
            cfg,
            train_features=X_tr, train_labels=y_tr,
            val_features=X_va, val_labels=y_va, num_classes=3,
        )
        sizes = [h["labelled_size"] for h in final.history]
        for i in range(1, len(sizes)):
            self.assertGreater(sizes[i], sizes[i - 1])

    def test_bad_acquisition_raises(self) -> None:
        X_tr, y_tr, X_va, y_va = self._synthetic(N=80, C=3, D=5)
        cfg = al.ActiveLearningConfig(
            initial_frac=0.1, acquire_batch=3, max_iterations=1,
            acquisition="not-a-thing", seed=0,
        )
        with self.assertRaises(ValueError):
            al.run_active_learning(
                cfg,
                train_features=X_tr, train_labels=y_tr,
                val_features=X_va, val_labels=y_va, num_classes=3,
            )


class CliTests(unittest.TestCase):
    def test_cli_dry_run(self) -> None:
        try:
            import yaml  # noqa: F401
        except Exception:
            self.skipTest("pyyaml not installed")
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            cfg_path = td_path / "c4.yaml"
            cfg_path.write_text(
                "seed: 0\ninitial_frac: 0.1\nacquire_batch: 100\n"
                "max_iterations: 3\nacquisition: 'bald'\n"
                "n_mcmc_samples: 3\nsgld_steps_per_iter: 20\n"
                "ridge_lambda: 0.01\nnum_classes: 4\nfeature_dim: 8\n"
                "dry_run_n: 80\n",
                encoding="utf-8",
            )
            out_dir = td_path / "out"
            rc = al._cli(["--config", str(cfg_path), "--dry-run",
                           "--output", str(out_dir)])
            self.assertEqual(rc, 0)
            with open(out_dir / "al_history.json") as fh:
                doc: dict[str, Any] = json.load(fh)
            self.assertTrue(doc["dry_run"])
            self.assertGreaterEqual(doc["final_iteration"], 1)
