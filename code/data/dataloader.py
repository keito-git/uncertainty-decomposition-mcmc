"""
dataloader.py - GoEmotions DataLoader for B0 baseline (Task C).

Released alongside the paper "Uncertainty Decomposition via Cyclical SG-MCMC and Soft-label Learning for Subjective NLP" (arXiv:2605.24773).

Purpose
-------
Provide a thin, auditable wrapper around the P1-1 parquet files produced
by ``python/data/build_goemotions.py``. The DataLoader contract:

- Input: parquet path (train / validation / test) and a HuggingFace
  tokenizer (already loaded, so that the env_log manifest pins the exact
  revision).
- Output for ``hard`` mode:
      {"input_ids": LongTensor[B, L],
       "attention_mask": LongTensor[B, L],
       "labels": LongTensor[B]}
- Output for ``soft`` mode:
      {"input_ids": LongTensor[B, L],
       "attention_mask": LongTensor[B, L],
       "soft_labels": FloatTensor[B, C]}   # C = 28, rows sum to 1
  (``labels`` is additionally provided as the argmax for metric hooks
  that need a single integer label.)

Design notes
------------
- Tokenization is on-the-fly inside ``__getitem__``. On a 43 k training
  set with ``max_length=128`` this is cheap (few ms per sample) and it
  keeps the dataset object lightweight (strings only). A pre-tokenized
  cache is not worth the extra reproducibility surface.
- Parquet rows are loaded once per Dataset instance via pandas. Columns
  are validated at construction time so that any schema drift in the
  processed parquet (e.g. missing ``soft_label`` column) fails loudly
  before training begins.
- The default ``collate_fn`` pads to the longest sequence in the batch.
  We do NOT rely on ``tokenizer.pad`` inside workers to keep the
  behaviour deterministic when ``PYTHONHASHSEED`` differs between the
  main process and workers.
- Soft labels are stored as numpy ``object`` arrays in the parquet (list
  of 28 floats per row). We normalise to FloatTensor[28] in one place
  here, re-checking ``sum -1`` per-row tolerance.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

# ``torch`` is the hard requirement for training; the tests below skip
# cleanly when torch is absent.
try:
    import torch
    from torch.utils.data import DataLoader, Dataset
except Exception:  # pragma: no cover - environment dependent
    torch = None  # type: ignore[assignment]
    Dataset = object  # type: ignore[misc,assignment]
    DataLoader = None  # type: ignore[assignment]


# Number of emotion classes in GoEmotions (28 incl. neutral).
NUM_LABELS: int = 28

# Required columns per label mode.
_REQUIRED_HARD_COLS: tuple[str, ...] = ("id", "text", "hard_label")
_REQUIRED_SOFT_COLS: tuple[str, ...] = ("id", "text", "soft_label")

# Soft-label row-sum tolerance. Build pipeline targets 1e-6 but emits
# float32, so we relax slightly for robust loading.
_SOFT_SUM_TOL: float = 1e-4


@dataclass(frozen=True)
class DataLoaderConfig:
    """Minimal bundle of DataLoader hyperparameters.

    Kept as a dataclass (not a dict) so that the training entrypoint gets
    a type-checked view of what it is actually passing in.
    """

    batch_size: int
    max_length: int
    num_workers: int = 0
    pin_memory: bool = False
    shuffle_train: bool = True


class GoEmotionsDataset(Dataset):  # type: ignore[misc]
    """PyTorch Dataset over a single P1-1 parquet split.

    Parameters
    ----------
    parquet_path:
        Absolute or project-relative path to one of the
        ``goemotions_{split}_{hard|soft}.parquet`` files.
    tokenizer:
        A HuggingFace ``PreTrainedTokenizerBase`` instance.
    label_mode:
        ``"hard"`` or ``"soft"``. Must match the parquet type (the dataset
        asserts column presence).
    max_length:
        Max token length passed to the tokenizer. Truncation is enabled.
    """

    def __init__(
        self,
        parquet_path: Path,
        tokenizer: Any,
        *,
        label_mode: str,
        max_length: int,
    ) -> None:
        if label_mode not in ("hard", "soft"):
            raise ValueError(
                f"label_mode must be 'hard' or 'soft', got {label_mode!r}"
            )
        parquet_path = Path(parquet_path)
        if not parquet_path.exists():
            raise FileNotFoundError(f"parquet not found: {parquet_path}")
        if max_length <= 0:
            raise ValueError(f"max_length must be positive, got {max_length}")

        self.parquet_path = parquet_path
        self.tokenizer = tokenizer
        self.label_mode = label_mode
        self.max_length = int(max_length)

        df = pd.read_parquet(parquet_path)
        required = (
            _REQUIRED_HARD_COLS if label_mode == "hard" else _REQUIRED_SOFT_COLS
        )
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(
                f"parquet {parquet_path} is missing required columns "
                f"for label_mode={label_mode}: {missing}"
            )
        self._ids: list[str] = df["id"].astype(str).tolist()
        self._texts: list[str] = df["text"].astype(str).tolist()

        if label_mode == "hard":
            labels_arr = df["hard_label"].to_numpy(dtype=np.int64)
            if labels_arr.min() < 0 or labels_arr.max() >= NUM_LABELS:
                raise ValueError(
                    f"hard_label values outside [0,{NUM_LABELS - 1}] in "
                    f"{parquet_path}: min={labels_arr.min()} max={labels_arr.max()}"
                )
            self._hard: Optional[np.ndarray] = labels_arr
            self._soft: Optional[np.ndarray] = None
        else:
            # Soft labels: stack to [N, 28] and validate row-sum ~ 1.
            try:
                soft_stack = np.stack(
                    [np.asarray(x, dtype=np.float32) for x in df["soft_label"]]
                )
            except Exception as exc:  # pragma: no cover - defensive
                raise ValueError(
                    f"failed to stack soft_label column in {parquet_path}: {exc}"
                ) from exc
            if soft_stack.shape[1] != NUM_LABELS:
                raise ValueError(
                    f"soft_label must have {NUM_LABELS} columns, got "
                    f"{soft_stack.shape[1]} in {parquet_path}"
                )
            row_sums = soft_stack.sum(axis=1)
            if not np.allclose(row_sums, 1.0, atol=_SOFT_SUM_TOL):
                bad_idx = int(np.argmax(np.abs(row_sums - 1.0)))
                raise ValueError(
                    f"soft_label rows must sum to 1 (tol={_SOFT_SUM_TOL}); "
                    f"worst row idx={bad_idx} sum={row_sums[bad_idx]:.6f} "
                    f"in {parquet_path}"
                )
            self._soft = soft_stack
            # Provide argmax for metric hooks that want a single label.
            self._hard = soft_stack.argmax(axis=1).astype(np.int64)

    def __len__(self) -> int:
        return len(self._texts)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        if idx < 0 or idx >= len(self._texts):
            raise IndexError(idx)
        text = self._texts[idx]
        enc = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding=False,
            return_tensors=None,
            return_attention_mask=True,
        )
        item: dict[str, Any] = {
            "id": self._ids[idx],
            "input_ids": list(enc["input_ids"]),
            "attention_mask": list(enc["attention_mask"]),
        }
        if self._hard is not None:
            item["label"] = int(self._hard[idx])
        if self._soft is not None:
            item["soft_label"] = self._soft[idx].tolist()
        return item


def pad_collate(
    batch: list[dict[str, Any]],
    *,
    pad_token_id: int,
    label_mode: str,
) -> dict[str, Any]:
    """Pad a list of dataset items to a batched tensor dict.

    The pad length is the longest ``input_ids`` in the batch. This matches
    the HuggingFace convention (``dynamic padding``) while keeping the
    behaviour deterministic — we do not shuffle inside the collate, and
    we do not call the tokenizer again.

    Parameters
    ----------
    batch:
        List of dicts as returned by :class:`GoEmotionsDataset`.
    pad_token_id:
        Tokenizer pad token id. Most RoBERTa tokenizers use 1.
    label_mode:
        ``"hard"`` or ``"soft"``; determines the label tensor type.
    """
    if torch is None:  # pragma: no cover - environment dependent
        raise RuntimeError("torch is required for pad_collate but is not installed")
    if not batch:
        raise ValueError("pad_collate received an empty batch")
    if label_mode not in ("hard", "soft"):
        raise ValueError(f"label_mode must be 'hard' or 'soft', got {label_mode!r}")

    max_len = max(len(item["input_ids"]) for item in batch)
    input_ids = torch.full(
        (len(batch), max_len), fill_value=int(pad_token_id), dtype=torch.long
    )
    attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
    for i, item in enumerate(batch):
        L = len(item["input_ids"])
        input_ids[i, :L] = torch.as_tensor(item["input_ids"], dtype=torch.long)
        attention_mask[i, :L] = torch.as_tensor(
            item["attention_mask"], dtype=torch.long
        )

    out: dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "ids": [item["id"] for item in batch],
    }

    # Always include hard labels when available (needed for metrics even in
    # soft-label training).
    if "label" in batch[0]:
        out["labels"] = torch.as_tensor(
            [int(item["label"]) for item in batch], dtype=torch.long
        )

    if label_mode == "soft":
        soft = torch.as_tensor(
            np.stack([np.asarray(item["soft_label"], dtype=np.float32) for item in batch]),
            dtype=torch.float32,
        )
        out["soft_labels"] = soft

    return out


def build_dataloader(
    dataset: GoEmotionsDataset,
    cfg: DataLoaderConfig,
    *,
    pad_token_id: int,
    is_train: bool,
    generator: Optional[Any] = None,
    worker_init_fn: Optional[Any] = None,
) -> Any:
    """Build a ``torch.utils.data.DataLoader`` with project conventions.

    Parameters
    ----------
    dataset:
        A :class:`GoEmotionsDataset` instance.
    cfg:
        :class:`DataLoaderConfig` (batch_size / max_length / workers /
        pin_memory / shuffle_train).
    pad_token_id:
        Tokenizer pad token id, forwarded to :func:`pad_collate`.
    is_train:
        If True, shuffling is enabled (when ``cfg.shuffle_train``).
    generator:
        Optional torch.Generator for shuffling determinism. When seeds
        are managed via :func:`python.utils.seed_utils.set_all_seeds`,
        passing ``None`` inherits the global generator which is already
        seeded.
    worker_init_fn:
        Optional function to initialise each worker (typically
        ``python.utils.seed_utils.seed_worker``).
    """
    if DataLoader is None:  # pragma: no cover - env dep.
        raise RuntimeError("torch DataLoader unavailable")
    shuffle = bool(is_train and cfg.shuffle_train)
    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=shuffle,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
        drop_last=False,
        collate_fn=lambda batch: pad_collate(
            batch,
            pad_token_id=pad_token_id,
            label_mode=dataset.label_mode,
        ),
        generator=generator,
        worker_init_fn=worker_init_fn,
    )
    return loader
