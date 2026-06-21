"""Unit tests for python/data/dataloader.py."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

try:
    import torch  # noqa: F401

    _TORCH_OK = True
except Exception:
    _TORCH_OK = False

from python.data.dataloader import (
    NUM_LABELS,
    DataLoaderConfig,
    GoEmotionsDataset,
    build_dataloader,
    pad_collate,
)


class _FakeTokenizer:
    """Minimal tokenizer stub: maps characters to integer ids."""

    pad_token_id: int = 1

    def __call__(
        self,
        text: str,
        *,
        truncation: bool,
        max_length: int,
        padding: bool,
        return_tensors,
        return_attention_mask: bool,
    ):
        ids = [ord(c) % 50000 for c in text]
        if truncation and len(ids) > max_length:
            ids = ids[:max_length]
        return {
            "input_ids": ids,
            "attention_mask": [1] * len(ids),
        }


def _write_hard_parquet(tmp: Path) -> Path:
    rows = []
    for i in range(4):
        rows.append({"id": f"id{i}", "text": f"hello world {i}", "hard_label": i % NUM_LABELS})
    df = pd.DataFrame(rows)
    p = tmp / "hard.parquet"
    df.to_parquet(p, index=False)
    return p


def _write_soft_parquet(tmp: Path) -> Path:
    rows = []
    rng = np.random.RandomState(0)
    for i in range(4):
        v = rng.dirichlet(np.ones(NUM_LABELS)).astype(np.float32)
        rows.append({
            "id": f"id{i}",
            "text": f"hi there {i}",
            "soft_set": v.tolist(),
            "soft_label": v.tolist(),
        })
    df = pd.DataFrame(rows)
    p = tmp / "soft.parquet"
    df.to_parquet(p, index=False)
    return p


class DatasetTests(unittest.TestCase):
    def setUp(self) -> None:
        if not _TORCH_OK:
            self.skipTest("torch not installed")
        import tempfile

        self._tmp_obj = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp_obj.name)

    def tearDown(self) -> None:
        if hasattr(self, "_tmp_obj"):
            self._tmp_obj.cleanup()

    def test_hard_dataset_basic_shape(self) -> None:
        p = _write_hard_parquet(self.tmp)
        ds = GoEmotionsDataset(p, _FakeTokenizer(), label_mode="hard", max_length=16)
        self.assertEqual(len(ds), 4)
        item = ds[0]
        self.assertIn("input_ids", item)
        self.assertIn("attention_mask", item)
        self.assertIn("label", item)
        self.assertNotIn("soft_label", item)

    def test_soft_dataset_simplex_sum(self) -> None:
        p = _write_soft_parquet(self.tmp)
        ds = GoEmotionsDataset(p, _FakeTokenizer(), label_mode="soft", max_length=16)
        self.assertEqual(len(ds), 4)
        item = ds[0]
        self.assertIn("soft_label", item)
        s = sum(item["soft_label"])
        self.assertAlmostEqual(s, 1.0, places=4)

    def test_missing_column_raises(self) -> None:
        df = pd.DataFrame([{"id": "a", "text": "t"}])  # no label
        p = self.tmp / "bad.parquet"
        df.to_parquet(p, index=False)
        with self.assertRaises(ValueError):
            GoEmotionsDataset(p, _FakeTokenizer(), label_mode="hard", max_length=16)

    def test_bad_label_mode(self) -> None:
        p = _write_hard_parquet(self.tmp)
        with self.assertRaises(ValueError):
            GoEmotionsDataset(p, _FakeTokenizer(), label_mode="oops", max_length=16)

    def test_file_not_found(self) -> None:
        with self.assertRaises(FileNotFoundError):
            GoEmotionsDataset(self.tmp / "nope.parquet", _FakeTokenizer(), label_mode="hard", max_length=16)

    def test_bad_hard_label_value(self) -> None:
        df = pd.DataFrame([
            {"id": "a", "text": "t", "hard_label": 99},  # out of range
        ])
        p = self.tmp / "bad_hard.parquet"
        df.to_parquet(p, index=False)
        with self.assertRaises(ValueError):
            GoEmotionsDataset(p, _FakeTokenizer(), label_mode="hard", max_length=16)

    def test_soft_rows_not_simplex_rejected(self) -> None:
        v = np.ones(NUM_LABELS, dtype=np.float32)  # sum = 28 != 1
        df = pd.DataFrame([
            {"id": "a", "text": "t", "soft_set": v.tolist(), "soft_label": v.tolist()},
        ])
        p = self.tmp / "bad_soft.parquet"
        df.to_parquet(p, index=False)
        with self.assertRaises(ValueError):
            GoEmotionsDataset(p, _FakeTokenizer(), label_mode="soft", max_length=16)


class CollateTests(unittest.TestCase):
    def setUp(self) -> None:
        if not _TORCH_OK:
            self.skipTest("torch not installed")
        import tempfile

        self._tmp_obj = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp_obj.name)

    def tearDown(self) -> None:
        if hasattr(self, "_tmp_obj"):
            self._tmp_obj.cleanup()

    def test_hard_collate_pads_to_max(self) -> None:
        import torch

        batch = [
            {"id": "a", "input_ids": [1, 2, 3], "attention_mask": [1, 1, 1], "label": 0},
            {"id": "b", "input_ids": [4, 5], "attention_mask": [1, 1], "label": 3},
        ]
        out = pad_collate(batch, pad_token_id=1, label_mode="hard")
        self.assertEqual(tuple(out["input_ids"].shape), (2, 3))
        self.assertEqual(int(out["attention_mask"][1, 2]), 0)  # padded
        self.assertTrue(torch.equal(out["labels"], torch.tensor([0, 3])))

    def test_soft_collate_shape(self) -> None:
        rng = np.random.RandomState(1)
        v1 = rng.dirichlet(np.ones(NUM_LABELS)).astype(np.float32)
        v2 = rng.dirichlet(np.ones(NUM_LABELS)).astype(np.float32)
        batch = [
            {"id": "a", "input_ids": [1, 2], "attention_mask": [1, 1],
             "label": int(v1.argmax()), "soft_label": v1.tolist()},
            {"id": "b", "input_ids": [3], "attention_mask": [1],
             "label": int(v2.argmax()), "soft_label": v2.tolist()},
        ]
        out = pad_collate(batch, pad_token_id=1, label_mode="soft")
        self.assertEqual(tuple(out["soft_labels"].shape), (2, NUM_LABELS))

    def test_empty_batch_rejected(self) -> None:
        with self.assertRaises(ValueError):
            pad_collate([], pad_token_id=1, label_mode="hard")


class BuildDataLoaderTests(unittest.TestCase):
    def setUp(self) -> None:
        if not _TORCH_OK:
            self.skipTest("torch not installed")
        import tempfile

        self._tmp_obj = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp_obj.name)

    def tearDown(self) -> None:
        if hasattr(self, "_tmp_obj"):
            self._tmp_obj.cleanup()

    def test_iterates_one_batch(self) -> None:
        p = _write_hard_parquet(self.tmp)
        ds = GoEmotionsDataset(p, _FakeTokenizer(), label_mode="hard", max_length=16)
        cfg = DataLoaderConfig(batch_size=2, max_length=16)
        loader = build_dataloader(ds, cfg, pad_token_id=1, is_train=False)
        count = 0
        for b in loader:
            count += 1
            self.assertIn("input_ids", b)
            self.assertIn("labels", b)
        self.assertEqual(count, 2)


if __name__ == "__main__":
    unittest.main()
