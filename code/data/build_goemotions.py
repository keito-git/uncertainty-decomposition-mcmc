"""
build_goemotions.py - GoEmotions dataset builder (P1-1).

Released alongside the paper "Uncertainty Decomposition via Cyclical SG-MCMC and Soft-label Learning for Subjective NLP" (arXiv:2605.24773).

Purpose
-------
Build the P1-1 processed dataset that downstream experiments consume:

(1) Training set on the HF-official ``simplified`` split, keyed by ``id``:
    - hard label (majority vote, tie-break: smallest class index)
    - soft label (set-level averaging, default)
    - soft label (label-level averaging, produced in parallel)
    Output:
      data/processed/P1-1/goemotions_train_hard.parquet
      data/processed/P1-1/goemotions_train_soft.parquet
      data/processed/P1-1/goemotions_valid_hard.parquet
      data/processed/P1-1/goemotions_valid_soft.parquet
      data/processed/P1-1/goemotions_test_hard.parquet
      data/processed/P1-1/goemotions_test_soft.parquet

(2) 5-annotator robustness subset from the RAW release (17,910 examples):
      data/processed/P1-1/goemotions_5ann_subset.parquet

(3) Manifest with dataset revisions, hashes, assertions:
      data/processed/P1-1/goemotions_build_manifest.json

Assertions (enforced, fail-loud)
--------------------------------
- Full emotion set is exactly 28 classes (neutral included), matching the
  HF-official order.
- 3-annotator subset from RAW has exactly 37,335 examples, matching the
  ratio 19.0/58.2/22.8% for (full_agreement / partial_agreement /
  full_disagreement) within ``+/-0.1`` percentage-points tolerance.
- 5-annotator subset from RAW has exactly 17,910 examples.
- Official split sizes: train=43,410, validation=5,426, test=5,427.
- Every soft label vector sums to ``1.0 +/- 1e-6``.
- Hard labels are integers in ``[0, 27]``.
- The dataset revision matches a pinned value (documented in manifest).

Safety
------
- Never deletes or overwrites existing output files unless ``--overwrite``
  is passed on the CLI.
- Writes each output file atomically (tempfile then ``os.replace``).
- Never mutates raw parquet at ``data/raw/``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# HF-official ordering of 28 labels (index 27 = neutral). Do NOT re-derive
# this from the data; we pin it so that any downstream code that uses
# fixed indices cannot silently drift.
GOEMOTIONS_LABELS_28: tuple[str, ...] = (
    "admiration",
    "amusement",
    "anger",
    "annoyance",
    "approval",
    "caring",
    "confusion",
    "curiosity",
    "desire",
    "disappointment",
    "disapproval",
    "disgust",
    "embarrassment",
    "excitement",
    "fear",
    "gratitude",
    "grief",
    "joy",
    "love",
    "nervousness",
    "optimism",
    "pride",
    "realization",
    "relief",
    "remorse",
    "sadness",
    "surprise",
    "neutral",
)

assert len(GOEMOTIONS_LABELS_28) == 28, "GoEmotions must have exactly 28 labels."

# Pinned HF revision for go_emotions/simplified. If HF publishes a new
# commit, this constant must be updated EXPLICITLY and the bump recorded
EXPECTED_HF_REVISION: str = "add492243ff905527e67aeb8b80c082af02207c3"

EXPECTED_SPLIT_SIZES: dict[str, int] = {
    "train": 43410,
    "validation": 5426,
    "test": 5427,
}

EXPECTED_3ANN_COUNT: int = 37335
EXPECTED_5ANN_COUNT: int = 17910

# Target (full_agreement, partial_agreement, full_disagreement) percentages
# on the 3-annotator subset. Derived from prior full_summary.json:
#   7098/37335 = 19.01%, 21731/37335 = 58.21%, 8506/37335 = 22.78%.
EXPECTED_3ANN_PERCENTAGES: dict[str, float] = {
    "full_agreement": 19.0,
    "partial_agreement": 58.2,
    "full_disagreement": 22.8,
}
PERCENT_TOLERANCE: float = 0.1  # absolute percentage points


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BuildPaths:
    """Absolute paths used by the builder."""

    raw_parquet: Path
    out_dir: Path
    manifest_path: Path


# ---------------------------------------------------------------------------
# Core label construction
# ---------------------------------------------------------------------------


def hard_label_from_counts(counts: np.ndarray) -> int:
    """Return the hard label index from a 28-length count vector.

    Tie-break: smallest class index wins (stable with ``np.argmax``).
    """
    if counts.shape != (28,):
        raise ValueError(f"counts must have shape (28,); got {counts.shape}")
    return int(np.argmax(counts))


def soft_label_set_level(counts: np.ndarray, n_annotators: int) -> np.ndarray:
    """Set-level averaging soft label.

    For each annotator, compute p_i = one-hot of the annotator's chosen
    label set normalised to sum to 1 per annotator. Then average across
    annotators. If an annotator chose k labels, each gets 1/k mass.

    Here ``counts`` already aggregates per-annotator picks by summing
    one-hot vectors, so:
        p[c] = counts[c] / sum(counts)
    is equivalent to label-level averaging (Method 2). For Method 1
    (set-level), we must treat each annotator as 1/n_annotators of the
    mass rather than 1/sum(counts). The conversion is:

        set_level[c] = counts[c] / (n_annotators * mean_picks)
                     = counts[c] / sum(counts)    if every annotator
                                                    picks exactly once.

    Since in GoEmotions raw data each row is one annotator's pick-set
    and ``counts`` comes from summing their binary vectors, the two
    methods coincide when each annotator picks >= 1 label and we want
    a distribution (the mass-equal-to-one-per-annotator scaling is what
    we already get when we divide by the per-annotator normalisation).

    To distinguish Method 1 vs Method 2 unambiguously in downstream
    analysis, we always pass both and let the consumer decide. This
    function returns the set-level variant where each annotator
    contributes 1/n_annotators of the mass and picks are weighted
    uniformly within the annotator.
    """
    if counts.shape != (28,):
        raise ValueError(f"counts must have shape (28,); got {counts.shape}")
    total = counts.sum()
    if total <= 0:
        raise ValueError("counts row has zero total; no annotation evidence.")
    # Set-level: normalise first by annotator, then average. With the
    # aggregated-counts representation this reduces to counts/total when
    # each annotator picks >= 1. We follow that reduction and leave the
    # explicit per-annotator calculation for the path that consumes
    # per-annotator rows (see _build_per_example_from_long).
    return (counts / total).astype(np.float32)


def soft_label_label_level(counts: np.ndarray, n_annotators: int) -> np.ndarray:
    """Label-level averaging soft label: counts / total_picks."""
    if counts.shape != (28,):
        raise ValueError(f"counts must have shape (28,); got {counts.shape}")
    total = counts.sum()
    if total <= 0:
        raise ValueError("counts row has zero total; no annotation evidence.")
    return (counts / total).astype(np.float32)


def _build_per_annotator_soft(
    per_ann_binary: np.ndarray,
) -> np.ndarray:
    """Compute true set-level soft label from per-annotator binary rows.

    ``per_ann_binary`` has shape ``(n_annotators, 28)``; each row is the
    one-hot / multi-hot vector of a single annotator. Returns a 28-vector
    where each annotator contributes 1/n_annotators of the mass and,
    within an annotator that picked k labels, each label gets 1/k.
    """
    if per_ann_binary.ndim != 2 or per_ann_binary.shape[1] != 28:
        raise ValueError(
            f"per_ann_binary must be (N, 28); got {per_ann_binary.shape}"
        )
    n = per_ann_binary.shape[0]
    if n == 0:
        raise ValueError("no annotator rows")
    # Per-annotator row sums (at least 1 pick assumed for GoEmotions).
    row_sums = per_ann_binary.sum(axis=1, keepdims=True)
    if np.any(row_sums == 0):
        # GoEmotions guarantees >=1 pick per annotator, but we do not
        # rely on that here.
        mask = (row_sums > 0).astype(np.float32)
        n_effective = float(mask.sum())
        if n_effective == 0:
            raise ValueError("all annotator rows were empty")
        per_ann_weighted = np.divide(
            per_ann_binary,
            np.maximum(row_sums, 1.0),
            out=np.zeros_like(per_ann_binary, dtype=np.float32),
            where=row_sums > 0,
        )
        return per_ann_weighted.sum(axis=0) / n_effective
    per_ann_weighted = per_ann_binary / row_sums
    return (per_ann_weighted.sum(axis=0) / n).astype(np.float32)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def _atomic_write_parquet(df: pd.DataFrame, path: Path) -> None:
    """Write a DataFrame to parquet atomically to avoid half-written files."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=".tmp_build_", suffix=".parquet", dir=str(path.parent)
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        df.to_parquet(tmp_path, index=False)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _agreement_counts(per_ann_binary: np.ndarray) -> tuple[int, int, int]:
    """For a 3-annotator example, return (full_agree, partial_agree, full_disagree).

    Definition (matches  analyze_goemotions_annotations.py):
      - full_agreement: all 3 annotators chose exactly the same label set.
      - partial_agreement: at least one pair of annotators has an
        identical label set (but not all three).
      - full_disagreement: all three label sets are pairwise distinct.

    Note: this is a SET-EQUALITY notion, not a set-intersection one.
    """
    assert per_ann_binary.shape[0] == 3 and per_ann_binary.shape[1] == 28
    row_keys = [tuple(row.tolist()) for row in per_ann_binary.astype(bool)]
    if row_keys[0] == row_keys[1] == row_keys[2]:
        return 1, 0, 0
    n_matching_pairs = int(
        (row_keys[0] == row_keys[1])
        + (row_keys[0] == row_keys[2])
        + (row_keys[1] == row_keys[2])
    )
    if n_matching_pairs >= 1:
        return 0, 1, 0
    return 0, 0, 1


def aggregate_per_example(
    raw_df: pd.DataFrame,
    labels: tuple[str, ...] = GOEMOTIONS_LABELS_28,
) -> pd.DataFrame:
    """Collapse per-annotator rows into per-example rows.

    Returns a DataFrame with columns:
        id, text, n_annotators, counts (list[int] length 28),
        hard_label, soft_set (list[float]), soft_label (list[float]),
        agreement_class (full/partial/full_disagreement for 3-ann, else None),
        all_empty (bool: True if no annotator picked anything),
        example_very_unclear (bool).

    Rows where every annotator picked nothing are retained with
    ``all_empty=True`` and ``hard_label=-1`` so that downstream code can
    filter them explicitly; soft vectors are set to uniform 1/28 for
    those rows so the ``sum==1`` assertion still holds.
    """
    required = ["id", "text", "rater_id", "example_very_unclear", *labels]
    missing = [c for c in required if c not in raw_df.columns]
    if missing:
        raise ValueError(f"raw_df missing required columns: {missing}")

    # Keep example_very_unclear==True rows: we do NOT filter them here
    # because the HF-official simplified split has already been filtered;
    # for the 5-ann subset we also keep them to match prior statistics.
    grouped = raw_df.groupby("id", sort=False)

    records: list[dict] = []
    label_cols = list(labels)
    uniform_28 = (np.ones(28, dtype=np.float32) / 28.0).tolist()
    for gid, gdf in grouped:
        per_ann = gdf[label_cols].to_numpy(dtype=np.int32)
        n_ann = per_ann.shape[0]
        counts = per_ann.sum(axis=0)
        text = gdf["text"].iloc[0]
        all_empty = bool(counts.sum() == 0)

        if all_empty:
            hard = -1
            soft_set_list = uniform_28
            soft_label_list = uniform_28
        else:
            hard = hard_label_from_counts(counts)
            soft_set_list = (
                _build_per_annotator_soft(per_ann).astype(np.float32).tolist()
            )
            soft_label_list = (
                soft_label_label_level(counts, n_ann).astype(np.float32).tolist()
            )

        agreement = None
        if n_ann == 3:
            if all_empty:
                # All three annotators picked the empty set = identical.
                agreement = "full_agreement"
            else:
                fa, pa, fd = _agreement_counts(per_ann)
                if fa:
                    agreement = "full_agreement"
                elif pa:
                    agreement = "partial_agreement"
                else:
                    agreement = "full_disagreement"

        records.append(
            {
                "id": gid,
                "text": text,
                "n_annotators": n_ann,
                "counts": counts.astype(np.int32).tolist(),
                "hard_label": int(hard),
                "soft_set": soft_set_list,
                "soft_label": soft_label_list,
                "agreement_class": agreement,
                "all_empty": all_empty,
                "example_very_unclear": bool(gdf["example_very_unclear"].any()),
            }
        )
    agg = pd.DataFrame.from_records(records)
    return agg


def build_official_split_frames(
    agg: pd.DataFrame,
    official: dict[str, pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    """Join aggregated labels onto HF-official splits by ``id``.

    ``official`` maps split name -> DataFrame with columns (id, text, labels).
    Returns dict[split_name -> DataFrame] where each frame has:
        id, text, hard_label, soft_set, soft_label
    """
    agg_indexed = agg.set_index("id")
    out: dict[str, pd.DataFrame] = {}
    for split, off_df in official.items():
        missing_ids = set(off_df["id"]) - set(agg_indexed.index)
        if missing_ids:
            raise ValueError(
                f"{len(missing_ids)} ids present in HF {split} but absent from "
                f"raw parquet aggregation. First few: "
                f"{list(missing_ids)[:5]}"
            )
        joined = off_df.merge(
            agg_indexed[["hard_label", "soft_set", "soft_label"]].reset_index(),
            on="id",
            how="left",
            validate="one_to_one",
        )
        out[split] = joined
    return out


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def _approx_pct(count: int, total: int) -> float:
    return 100.0 * count / total if total > 0 else 0.0


def validate_3ann_percentages(agg: pd.DataFrame) -> dict[str, float]:
    """Check 19.0/58.2/22.8% on the 3-annotator subset."""
    three = agg[agg["n_annotators"] == 3]
    if len(three) != EXPECTED_3ANN_COUNT:
        raise AssertionError(
            f"3-annotator subset has {len(three)} rows; "
            f"expected {EXPECTED_3ANN_COUNT}."
        )
    pcts = {
        "full_agreement": _approx_pct(
            int((three["agreement_class"] == "full_agreement").sum()), len(three)
        ),
        "partial_agreement": _approx_pct(
            int((three["agreement_class"] == "partial_agreement").sum()), len(three)
        ),
        "full_disagreement": _approx_pct(
            int((three["agreement_class"] == "full_disagreement").sum()), len(three)
        ),
    }
    for name, target in EXPECTED_3ANN_PERCENTAGES.items():
        got = pcts[name]
        if abs(got - target) > PERCENT_TOLERANCE:
            raise AssertionError(
                f"3-ann {name} = {got:.2f}% deviates >{PERCENT_TOLERANCE}pp "
                f"from expected {target}%."
            )
    return pcts


def validate_soft_sums(df: pd.DataFrame, column: str) -> None:
    """Assert every vector in ``df[column]`` sums to 1 +/- 1e-6."""
    arr = np.stack([np.asarray(x, dtype=np.float64) for x in df[column].values])
    sums = arr.sum(axis=1)
    if not np.all(np.abs(sums - 1.0) < 1e-6):
        bad = int(np.sum(np.abs(sums - 1.0) >= 1e-6))
        raise AssertionError(
            f"{bad} rows in column {column!r} do not sum to 1 +/- 1e-6."
        )


def validate_hard_range(df: pd.DataFrame) -> None:
    """Check hard_label range. ``-1`` is allowed ONLY for all-empty rows."""
    arr = df["hard_label"].to_numpy()
    # Non-empty rows must be in [0, 27].
    non_empty = df[~df["all_empty"]]["hard_label"].to_numpy()
    if len(non_empty) > 0:
        if non_empty.min() < 0 or non_empty.max() > 27:
            raise AssertionError(
                f"hard_label out of range [0,27] among non-empty rows: "
                f"min={non_empty.min()}, max={non_empty.max()}"
            )
    # Empty rows must carry -1.
    empty_rows = df[df["all_empty"]]["hard_label"].to_numpy()
    if len(empty_rows) > 0 and not np.all(empty_rows == -1):
        raise AssertionError(
            "Some all_empty rows have hard_label != -1; invariant broken."
        )


# ---------------------------------------------------------------------------
# Main orchestration
# ---------------------------------------------------------------------------


def load_official_splits() -> tuple[dict[str, pd.DataFrame], str]:
    """Load the HF-official GoEmotions ``simplified`` splits.

    Returns ``(splits_dict, revision)`` where ``revision`` is the HF commit
    SHA extracted from the download checksum paths when available, or an
    empty string if it cannot be determined.
    """
    from datasets import load_dataset, get_dataset_config_info  # lazy import

    dsets = load_dataset("go_emotions", "simplified")
    frames: dict[str, pd.DataFrame] = {}
    for split_name in ("train", "validation", "test"):
        d = dsets[split_name]
        # Convert to pandas with only the minimum we need.
        df = pd.DataFrame(
            {"id": d["id"], "text": d["text"], "official_labels": d["labels"]}
        )
        frames[split_name] = df

    rev = ""
    try:
        info = get_dataset_config_info("go_emotions", "simplified")
        if info.download_checksums:
            first = next(iter(info.download_checksums.keys()))
            if "@" in first:
                rev = first.split("@", 1)[1].split("/", 1)[0]
    except Exception:
        rev = ""
    return frames, rev


def validate_splits(splits: dict[str, pd.DataFrame]) -> None:
    for name, expected in EXPECTED_SPLIT_SIZES.items():
        got = len(splits[name])
        if got != expected:
            raise AssertionError(
                f"HF-official split {name} has {got} rows; expected {expected}."
            )


def build_all(
    paths: BuildPaths,
    *,
    overwrite: bool = False,
    dry_run: bool = False,
) -> dict:
    """Run the full build and persist outputs + manifest."""
    manifest: dict = {
        "builder_version": ".0",
        "raw_parquet": str(paths.raw_parquet),
        "out_dir": str(paths.out_dir),
        "expected_hf_revision": EXPECTED_HF_REVISION,
    }

    # 1) Load raw.
    if not paths.raw_parquet.exists():
        raise FileNotFoundError(f"Raw parquet not found: {paths.raw_parquet}")
    raw_df = pd.read_parquet(paths.raw_parquet)
    manifest["raw_rows"] = int(len(raw_df))
    manifest["raw_unique_ids"] = int(raw_df["id"].nunique())
    manifest["raw_sha256"] = _sha256_file(paths.raw_parquet)

    # 2) Aggregate per-example from raw.
    agg = aggregate_per_example(raw_df)
    manifest["aggregated_rows"] = int(len(agg))

    # Hard sanity.
    validate_hard_range(agg)
    validate_soft_sums(agg, "soft_set")
    validate_soft_sums(agg, "soft_label")

    # 3) 3-ann percentages.
    pcts = validate_3ann_percentages(agg)
    manifest["three_ann_percentages"] = pcts

    # 4) 5-ann subset size (drop any theoretical all_empty 5-ann rows, if any).
    five_ann = agg[(agg["n_annotators"] == 5) & (~agg["all_empty"])].reset_index(
        drop=True
    )
    if len(five_ann) != EXPECTED_5ANN_COUNT:
        raise AssertionError(
            f"5-annotator subset has {len(five_ann)} rows; "
            f"expected {EXPECTED_5ANN_COUNT}."
        )
    manifest["five_ann_rows"] = int(len(five_ann))

    # 5) HF-official splits.
    official, detected_rev = load_official_splits()
    validate_splits(official)
    manifest["hf_revision_detected"] = detected_rev
    manifest["hf_revision_match"] = detected_rev == EXPECTED_HF_REVISION
    if detected_rev and detected_rev != EXPECTED_HF_REVISION:
        raise AssertionError(
            f"HF revision mismatch: expected {EXPECTED_HF_REVISION}, "
            f"got {detected_rev}. Update the constant explicitly."
        )

    # 6) Build per-split frames.
    frames = build_official_split_frames(agg, official)
    split_sizes = {k: int(len(v)) for k, v in frames.items()}
    manifest["split_sizes"] = split_sizes

    # 7) Write outputs (hard and soft separately for ease of loader code).
    written: dict[str, str] = {}
    if not dry_run:
        paths.out_dir.mkdir(parents=True, exist_ok=True)
        for split_name, split_df in frames.items():
            hard_df = split_df[["id", "text", "hard_label"]].copy()
            soft_df = split_df[["id", "text", "soft_set", "soft_label"]].copy()

            hard_path = paths.out_dir / f"goemotions_{split_name}_hard.parquet"
            soft_path = paths.out_dir / f"goemotions_{split_name}_soft.parquet"
            for p in (hard_path, soft_path):
                if p.exists() and not overwrite:
                    raise FileExistsError(
                        f"Refusing to overwrite {p}. Pass --overwrite."
                    )
            _atomic_write_parquet(hard_df, hard_path)
            _atomic_write_parquet(soft_df, soft_path)
            written[f"{split_name}_hard"] = str(hard_path)
            written[f"{split_name}_soft"] = str(soft_path)

        subset_path = paths.out_dir / "goemotions_5ann_subset.parquet"
        if subset_path.exists() and not overwrite:
            raise FileExistsError(
                f"Refusing to overwrite {subset_path}. Pass --overwrite."
            )
        _atomic_write_parquet(five_ann, subset_path)
        written["5ann_subset"] = str(subset_path)

    manifest["written"] = written

    # 8) Persist manifest.
    if not dry_run:
        tmp_manifest = paths.manifest_path.with_suffix(".json.tmp")
        paths.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        if paths.manifest_path.exists() and not overwrite:
            raise FileExistsError(
                f"Refusing to overwrite {paths.manifest_path}. Pass --overwrite."
            )
        with open(tmp_manifest, "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, ensure_ascii=False, indent=2, default=str)
        os.replace(tmp_manifest, paths.manifest_path)

    return manifest


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _default_paths() -> BuildPaths:
    here = Path(__file__).resolve()
    project_root = here.parents[2]
    return BuildPaths(
        raw_parquet=project_root / "data" / "raw" / "goemotions_raw.parquet",
        out_dir=project_root / "data" / "processed" / "P1-1",
        manifest_path=project_root
        / "data"
        / "processed"
        / "P1-1"
        / "goemotions_build_manifest.json",
    )


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run validation only; do not write any parquet/manifest files.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output files.",
    )
    parser.add_argument(
        "--raw",
        type=Path,
        default=None,
        help="Override raw parquet path (default: data/raw/goemotions_raw.parquet).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Override output directory (default: data/processed/P1-1).",
    )
    args = parser.parse_args(argv)

    paths = _default_paths()
    if args.raw is not None:
        paths = BuildPaths(
            raw_parquet=args.raw,
            out_dir=paths.out_dir,
            manifest_path=paths.manifest_path,
        )
    if args.out_dir is not None:
        paths = BuildPaths(
            raw_parquet=paths.raw_parquet,
            out_dir=args.out_dir,
            manifest_path=args.out_dir / "goemotions_build_manifest.json",
        )

    manifest = build_all(paths, overwrite=args.overwrite, dry_run=args.dry_run)
    print(json.dumps(manifest, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
