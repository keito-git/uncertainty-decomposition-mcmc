"""P1-8: Mini ablation over soft-label construction methods.

Released alongside the paper "Uncertainty Decomposition via Cyclical SG-MCMC and Soft-label Learning for Subjective NLP" (arXiv:2605.24773).

Purpose
-------
Secondary ablation to quantify how much of the B2-soft / proposed-soft
advantage over B0-hard is attributable to the specific soft-label
construction rule (set-level averaging, label-level averaging,
label-smoothed hard, Dirichlet-smoothed one-hot). This is a
secondary ablation -- it is not part of the main C2 claim, but anchors
the soft-label sensitivity question raised by Uma et al. (2021) and by
our Peterson/Uma positioning.

Two-stage design:

    stage 1  -- data prep (reuses existing soft / hard parquets
                 from data/processed/P1-1/ and emits three
                 transformed copies under
                 data/processed/P1-8/ WITHOUT touching the
                 originals).
    stage 2  -- run dispatch (invokes train_B0 on each variant
                 under label_mode=soft and collects val_metrics
                 into one summary JSON).

Variants (stage 1):
    v1  annotator_mean    : identical to existing P1-1 soft parquets
                             (set-level averaging). Baseline/control.
    v2  label_smoothed_hard: hard-label one-hot with epsilon=0.1
                             smoothing (Szegedy 2016). Decouples
                             annotator disagreement from smoothing.
    v3  dirichlet_soft    : Dirichlet(alpha=1 + counts) MAP estimate
                             from 3-annotator raw counts, giving
                             a principled smoothing that differs
                             from v1 only in how ties are resolved.

Seeds reused: 42, 43, 44 (same as main 2x2).

Output:
    data/processed/P1-8/goemotions_{train,valid,test}_v{1,2,3}.parquet
    outputs/P1-8_ablation_<timestamp>/summary.json

Safety contract
---------------
- Never touches data/raw/.
- Never overwrites data/processed/P1-1/.
- Creates a new folder data/processed/P1-8/ if it doesn't exist.
- Never deletes any existing file. If a P1-8 parquet already exists
  it is left in place and the script prints a SKIP.

Status
------
Stage 1 implemented as a pure-pandas transform. Stage 2 dispatcher
stubbed: it prints the commands that would be invoked and writes them
to ``planned_commands.sh`` for review-robust paper trail. Actual
execution is deferred to a separate queue invocation (same
CUDA_VISIBLE_DEVICES=2 discipline as the main queue).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# stage 1 -- soft-label transforms (pure-numpy, no torch)
# ---------------------------------------------------------------------------

NUM_LABELS = 28


def _one_hot(idx: int, n: int = NUM_LABELS) -> np.ndarray:
    v = np.zeros(n, dtype=np.float64)
    v[idx] = 1.0
    return v


def transform_v1_annotator_mean(df: pd.DataFrame) -> pd.DataFrame:
    """v1: identity transform (reuse existing soft label)."""
    required = {"id", "text", "soft_labels"}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"v1 input missing columns: {missing}")
    out = df.copy()
    out["soft_labels"] = out["soft_labels"].apply(
        lambda v: np.asarray(v, dtype=np.float64)
    )
    return out


def transform_v2_label_smoothed_hard(
    df: pd.DataFrame, *, epsilon: float = 0.1
) -> pd.DataFrame:
    """v2: label-smoothed one-hot from the hard labels.

    p_i = (1 - eps) * 1[i=y]  +  eps / NUM_LABELS.
    """
    if not 0.0 < epsilon < 1.0:
        raise ValueError("epsilon must be in (0, 1).")
    required = {"id", "text", "labels"}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"v2 input missing columns: {missing}")

    base = np.full(NUM_LABELS, epsilon / NUM_LABELS, dtype=np.float64)
    out = df.copy()
    out["soft_labels"] = out["labels"].apply(
        lambda y: base + (1.0 - epsilon) * _one_hot(int(y))
    )
    # sanity: each row sums to 1 (+/- 1e-9).
    sums = out["soft_labels"].apply(np.sum)
    if not np.allclose(sums.values, 1.0, atol=1e-9):
        raise RuntimeError(
            f"v2: soft label rows do not normalise; "
            f"observed sum range = [{sums.min():.6g}, {sums.max():.6g}]"
        )
    return out


def transform_v3_dirichlet(
    df: pd.DataFrame, *, alpha: float = 1.0
) -> pd.DataFrame:
    """v3: Dirichlet(alpha + counts) posterior mean from raw annotator counts.

    Requires a ``ann_counts`` column (length NUM_LABELS), the raw
    per-annotator label histogram from the 3-annotator subset. The
    posterior mean is (counts + alpha) / (sum(counts) + alpha *
    NUM_LABELS), which interpolates between annotator_mean (alpha=0)
    and uniform (alpha -> inf). We default alpha=1 (Laplace).
    """
    required = {"id", "text", "ann_counts"}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"v3 input missing columns: {missing}")

    def row_posterior(counts: Any) -> np.ndarray:
        c = np.asarray(counts, dtype=np.float64)
        if c.shape[-1] != NUM_LABELS:
            raise ValueError(
                f"v3: ann_counts wrong shape {c.shape}, expected last dim={NUM_LABELS}"
            )
        num = c + alpha
        den = num.sum()
        return num / den

    out = df.copy()
    out["soft_labels"] = out["ann_counts"].apply(row_posterior)
    sums = out["soft_labels"].apply(np.sum)
    if not np.allclose(sums.values, 1.0, atol=1e-9):
        raise RuntimeError(
            f"v3: soft label rows do not normalise; "
            f"observed sum range = [{sums.min():.6g}, {sums.max():.6g}]"
        )
    return out


# ---------------------------------------------------------------------------
# stage 1 -- IO
# ---------------------------------------------------------------------------


def ensure_parent_dir(p: Path) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)


def run_stage1(
    project_root: Path,
    *,
    epsilon_v2: float = 0.1,
    alpha_v3: float = 1.0,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Read data/processed/P1-1/* and emit v1/v2/v3 under data/processed/P1-8/."""
    src = project_root / "data" / "processed" / "P1-1"
    dst = project_root / "data" / "processed" / "P1-8"
    dst.mkdir(parents=True, exist_ok=True)

    splits = ["train", "validation", "test"]
    out_summary: dict[str, Any] = {
        "project_root": str(project_root),
        "src": str(src),
        "dst": str(dst),
        "epsilon_v2": epsilon_v2,
        "alpha_v3": alpha_v3,
        "dry_run": dry_run,
        "files_written": [],
        "files_skipped": [],
    }

    for split in splits:
        soft_path = src / f"goemotions_{split}_soft.parquet"
        hard_path = src / f"goemotions_{split}_hard.parquet"
        if not soft_path.exists():
            print(f"[P1-8] missing {soft_path}; stage1 aborting.")
            sys.exit(4)

        df_soft = pd.read_parquet(soft_path)
        df_hard = pd.read_parquet(hard_path) if hard_path.exists() else None

        # v1 = identity (for path stability, still write a dedicated file).
        v1 = transform_v1_annotator_mean(df_soft)
        v1_out = dst / f"goemotions_{split}_v1_annotator_mean.parquet"
        if v1_out.exists():
            out_summary["files_skipped"].append(str(v1_out))
        else:
            if not dry_run:
                ensure_parent_dir(v1_out)
                v1.to_parquet(v1_out, index=False)
            out_summary["files_written"].append(str(v1_out))

        # v2 needs hard labels
        if df_hard is not None:
            v2 = transform_v2_label_smoothed_hard(df_hard, epsilon=epsilon_v2)
            v2_out = dst / f"goemotions_{split}_v2_label_smoothed.parquet"
            if v2_out.exists():
                out_summary["files_skipped"].append(str(v2_out))
            else:
                if not dry_run:
                    ensure_parent_dir(v2_out)
                    v2.to_parquet(v2_out, index=False)
                out_summary["files_written"].append(str(v2_out))
        else:
            print(f"[P1-8] skip v2 for {split}: missing {hard_path}")

        # v3 requires ann_counts column (present in 3-annotator subset only).
        if "ann_counts" in df_soft.columns:
            v3 = transform_v3_dirichlet(df_soft, alpha=alpha_v3)
            v3_out = dst / f"goemotions_{split}_v3_dirichlet.parquet"
            if v3_out.exists():
                out_summary["files_skipped"].append(str(v3_out))
            else:
                if not dry_run:
                    ensure_parent_dir(v3_out)
                    v3.to_parquet(v3_out, index=False)
                out_summary["files_written"].append(str(v3_out))
        else:
            print(
                f"[P1-8] skip v3 for {split}: existing soft parquet has no "
                f"'ann_counts' column (rebuild required)."
            )

    return out_summary


# ---------------------------------------------------------------------------
# stage 2 -- dispatcher (prints planned commands, DOES NOT execute)
# ---------------------------------------------------------------------------


def run_stage2_plan(
    project_root: Path,
    out_dir: Path,
    seeds: list[int],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    plan_path = out_dir / "planned_commands.sh"
    variants = [
        ("v1_annotator_mean", "python/configs/B0_soft.yaml"),
        ("v2_label_smoothed", "python/configs/B0_soft.yaml"),
        ("v3_dirichlet", "python/configs/B0_soft.yaml"),
    ]
    lines = [
        "#!/bin/bash",
        "# Auto-generated by p1_8_soft_mini_ablation.py. Review before executing.",
        "set -euo pipefail",
        'cd "$PROJECT_ROOT"',
        "export CUDA_VISIBLE_DEVICES=2",
        "",
    ]
    for vname, cfg in variants:
        for seed in seeds:
            out_name = f"P1-8_{vname}_seed{seed}"
            lines.append(
                f"# {out_name}"
            )
            lines.append(
                '.venv/bin/python -m python.train.train_B0 '
                f'--config {cfg} '
                '--project-root "$PROJECT_ROOT" '
                f'--output-dir "$PROJECT_ROOT"/outputs/{out_name} '
                f'--override data_paths.train=data/processed/P1-8/goemotions_train_{vname}.parquet '
                f'--override data_paths.valid=data/processed/P1-8/goemotions_validation_{vname}.parquet '
                f'--override data_paths.test=data/processed/P1-8/goemotions_test_{vname}.parquet '
                f'--override seed={seed}'
            )
            lines.append("")

    plan_path.write_text("\n".join(lines))
    print(f"[P1-8 stage2] wrote plan -> {plan_path}")
    print("[P1-8 stage2] NOT executing; review the plan and invoke manually.")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(
        description="P1-8 soft-label mini ablation (two-stage)."
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(os.environ.get("PROJECT_ROOT", ".")),
        help="Project root containing data/processed/P1-1/.",
    )
    parser.add_argument("--epsilon-v2", type=float, default=0.1)
    parser.add_argument("--alpha-v3", type=float, default=1.0)
    parser.add_argument(
        "--stage",
        choices=["1", "2", "both"],
        default="both",
        help="Which stage to run: 1=data prep, 2=plan dispatch, both=sequential.",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[42, 43, 44],
        help="Seeds for stage-2 dispatcher plan.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory for summary / plan. "
        "Defaults to outputs/P1-8_ablation_<UTC timestamp>.",
    )
    args = parser.parse_args()

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = args.out_dir or (
        args.project_root / "outputs" / f"P1-8_ablation_{ts}"
    )

    if args.stage in {"1", "both"}:
        summary = run_stage1(
            args.project_root,
            epsilon_v2=args.epsilon_v2,
            alpha_v3=args.alpha_v3,
            dry_run=args.dry_run,
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "stage1_summary.json").write_text(
            json.dumps(summary, indent=2, default=str)
        )
        print(json.dumps(summary, indent=2, default=str))

    if args.stage in {"2", "both"}:
        run_stage2_plan(args.project_root, out_dir, args.seeds)

    print(f"[P1-8] done -> {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
