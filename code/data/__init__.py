"""Data ingestion and loading for the GoEmotions experiments.

This package exposes two submodules:

- :mod:`python.data.build_goemotions` builds the P1-1 parquet files
  (hard / soft / soft_set labels) from the HuggingFace ``go_emotions``
  dataset. It also has a ``__main__`` CLI used in CI / reproduction.
- :mod:`python.data.dataloader` provides the lightweight PyTorch
  ``Dataset`` and ``DataLoader`` wrappers consumed by every training
  entrypoint.

Convenience re-exports allow callers to write ``from python.data import
GoEmotionsDataset`` directly. The submodule path remains valid for
``python -m python.data.build_goemotions`` and for callers that prefer
the explicit module name.
"""

from python.data.build_goemotions import (  # noqa: F401
    GOEMOTIONS_LABELS_28,
    BuildPaths,
    aggregate_per_example,
    build_all,
    build_official_split_frames,
    hard_label_from_counts,
    load_official_splits,
    soft_label_label_level,
    soft_label_set_level,
    validate_3ann_percentages,
    validate_hard_range,
    validate_soft_sums,
    validate_splits,
)
from python.data.dataloader import (  # noqa: F401
    NUM_LABELS,
    DataLoaderConfig,
    GoEmotionsDataset,
    build_dataloader,
    pad_collate,
)

__all__ = [
    "GOEMOTIONS_LABELS_28",
    "BuildPaths",
    "aggregate_per_example",
    "build_all",
    "build_official_split_frames",
    "hard_label_from_counts",
    "load_official_splits",
    "soft_label_label_level",
    "soft_label_set_level",
    "validate_3ann_percentages",
    "validate_hard_range",
    "validate_soft_sums",
    "validate_splits",
    "NUM_LABELS",
    "DataLoaderConfig",
    "GoEmotionsDataset",
    "build_dataloader",
    "pad_collate",
]
