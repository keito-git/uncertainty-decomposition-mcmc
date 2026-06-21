"""run_post_hoc_T_scaling_all.py - Drive ``post_hoc_temperature_scaling``
across the 18 runs in scope (proposed_tuned + B0/B1/B2, hard/soft, seeds
42/43/44) and aggregate per-(method, label_mode) statistics for the paper.

Released alongside the paper "Uncertainty Decomposition via Cyclical SG-MCMC and Soft-label Learning for Subjective NLP" (arXiv:2605.24773).

Inputs
------
- ``--root``: root of the predictions tree. Defaults to the canonical
  ``server_backup_20260426/data_outputs/`` directory.
- ``--output-root``: where to write the per-run T-scaling artefacts and
  the aggregate CSV.

Outputs
-------
Per run:
  ``<output-root>/<run_name>/temperature_fit.json``
  ``<output-root>/<run_name>/mean_probs_test_T.npz``
  ``<output-root>/<run_name>/run_index_entry.json``

Top-level:
  ``<output-root>/post_hoc_T_scaling_per_run.csv``
    one row per run with T_opt, brier_pre/post, ece_pre/post, nll_pre/post.
  ``<output-root>/post_hoc_T_scaling_aggregate.csv``
    method x label_mode x split aggregates (mean +/- std across 3 seeds).
  ``<output-root>/run_index_post_hoc_T_scaling_<date>.csv``
    run_index style ledger for cross-reference.
  ``<output-root>/RUN_LOG.md``
    human-readable summary table for paper §6.2 input.
"""

from __future__ import annotations

import argparse
import csv
import datetime as _dt
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

_THIS_FILE = Path(__file__).resolve()
_PROJECT_ROOT = _THIS_FILE.parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# pylint: disable=wrong-import-position
from python.eval.post_hoc_temperature_scaling import run_one  # noqa: E402


# ---------------------------------------------------------------------------
# Run inventory
# ---------------------------------------------------------------------------


def _build_inventory(root: Path) -> list[dict[str, object]]:
    """Discover (method, label_mode, seed, paths) tuples to process."""
    methods = ["B0", "B1", "B2", "proposed_tuned"]
    label_modes = ["hard", "soft"]
    seeds = [42, 43, 44]

    items: list[dict[str, object]] = []
    for method in methods:
        for lm in label_modes:
            for seed in seeds:
                run_name = f"{method}_{lm}_seed{seed}"
                run_dir = root / run_name
                if not run_dir.exists():
                    raise FileNotFoundError(
                        f"missing run dir: {run_dir} (inventory cannot proceed)"
                    )
                vp = run_dir / "predictions_valid"
                tp = run_dir / "predictions_test"
                paths = {
                    "valid_member": vp / "member_probs.npz",
                    "valid_pred": vp / "predictions.npz",
                    "test_member": tp / "member_probs.npz",
                    "test_pred": tp / "predictions.npz",
                }
                for k, p in paths.items():
                    if not p.exists():
                        raise FileNotFoundError(
                            f"{run_name}: missing {k} = {p}"
                        )
                items.append({
                    "run_name": run_name,
                    "method": method,
                    "label_mode": lm,
                    "seed": seed,
                    **paths,
                })
    return items


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


def _aggregate(per_run_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    """Per (method, label_mode) compute mean/std of T, brier, ece, nll."""
    by_key: dict[tuple[str, str], list[dict[str, object]]] = {}
    for row in per_run_rows:
        key = (str(row["method"]), str(row["label_mode"]))
        by_key.setdefault(key, []).append(row)

    out: list[dict[str, object]] = []
    keys_to_aggregate = [
        ("T_optimal", "T_optimal"),
        ("brier_pre", "brier_multi_pre"),
        ("brier_post", "brier_multi_post"),
        ("ece_pre", "ece_pre"),
        ("ece_post", "ece_post"),
        ("nll_pre", "nll_pre"),
        ("nll_post", "nll_post"),
    ]
    for (method, lm), rows in sorted(by_key.items()):
        agg: dict[str, object] = {
            "method": method,
            "label_mode": lm,
            "n_seeds": len(rows),
        }
        for src, dst in keys_to_aggregate:
            vals = np.array([float(r[src]) for r in rows], dtype=np.float64)
            agg[f"{dst}_mean"] = float(vals.mean())
            agg[f"{dst}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        # Improvement percent (positive = improvement, since lower is better
        # for brier/ece/nll).
        for stem in ["brier_multi", "ece", "nll"]:
            pre_mean = float(agg[f"{stem}_pre_mean"])
            post_mean = float(agg[f"{stem}_post_mean"])
            improvement = (pre_mean - post_mean) / pre_mean if pre_mean > 0 else 0.0
            agg[f"{stem}_improvement_frac_mean"] = float(improvement)
        out.append(agg)
    return out


def _write_per_run_csv(rows: list[dict[str, object]], path: Path) -> None:
    fieldnames = [
        "run_name", "method", "label_mode", "seed",
        "T_optimal",
        "brier_pre", "brier_post",
        "ece_pre", "ece_post",
        "nll_pre", "nll_post",
        "argmax_changed_count", "argmax_changed_fraction",
        "valid_nll_before", "valid_nll_after",
        "elapsed_seconds",
        "valid_member_sha256", "valid_pred_sha256",
        "test_member_sha256", "test_pred_sha256",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def _write_aggregate_csv(rows: list[dict[str, object]], path: Path) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _write_runlog_md(
    per_run: list[dict[str, object]],
    agg: list[dict[str, object]],
    output_root: Path,
    *,
    timestamp: str,
) -> None:
    lines: list[str] = []
    lines.append(f"# Post-hoc Temperature Scaling RUN LOG ({timestamp})\n")
    lines.append("\n## 1. Aggregate (mean +/- std over 3 seeds)\n")
    lines.append(
        "| method | label | n | T_opt mean+/-std | "
        "Brier_multi pre->post | ECE pre->post | NLL pre->post |\n"
    )
    lines.append("|---|---|---|---|---|---|---|\n")
    for r in agg:
        lines.append(
            "| {method} | {lm} | {n} | {Tm:.3f} +/- {Ts:.3f} | "
            "{bpre:.4f} -> {bpost:.4f} ({bimpr:+.1%}) | "
            "{epre:.4f} -> {epost:.4f} ({eimpr:+.1%}) | "
            "{npre:.4f} -> {npost:.4f} ({nimpr:+.1%}) |\n".format(
                method=r["method"], lm=r["label_mode"], n=r["n_seeds"],
                Tm=r["T_optimal_mean"], Ts=r["T_optimal_std"],
                bpre=r["brier_multi_pre_mean"], bpost=r["brier_multi_post_mean"],
                bimpr=r["brier_multi_improvement_frac_mean"],
                epre=r["ece_pre_mean"], epost=r["ece_post_mean"],
                eimpr=r["ece_improvement_frac_mean"],
                npre=r["nll_pre_mean"], npost=r["nll_post_mean"],
                nimpr=r["nll_improvement_frac_mean"],
            )
        )
    lines.append("\n## 2. Per-run details\n")
    lines.append(
        "| run | T_opt | Brier pre/post | ECE pre/post | NLL pre/post | "
        "argmax changed |\n"
    )
    lines.append("|---|---|---|---|---|---|\n")
    for r in per_run:
        lines.append(
            "| {rn} | {T:.4f} | {bp:.4f}/{bq:.4f} | {ep:.4f}/{eq:.4f} | "
            "{np:.4f}/{nq:.4f} | {ac}/{tot} ({af:.2%}) |\n".format(
                rn=r["run_name"], T=float(r["T_optimal"]),
                bp=float(r["brier_pre"]), bq=float(r["brier_post"]),
                ep=float(r["ece_pre"]), eq=float(r["ece_post"]),
                np=float(r["nll_pre"]), nq=float(r["nll_post"]),
                ac=int(r["argmax_changed_count"]),
                tot=int(r.get("argmax_total", 0)),
                af=float(r["argmax_changed_fraction"]),
            )
        )

    output_root.mkdir(parents=True, exist_ok=True)
    with open(output_root / "RUN_LOG.md", "w", encoding="utf-8") as fh:
        fh.writelines(lines)


def _write_run_index(
    rows: list[dict[str, object]],
    output_root: Path,
    *,
    timestamp_short: str,
) -> Path:
    """Append a run-index style ledger for cross-reference."""
    fieldnames = [
        "timestamp",
        "experiment_kind",
        "run_name",
        "method",
        "label_mode",
        "seed",
        "T_optimal",
        "brier_pre",
        "brier_post",
        "ece_pre",
        "ece_post",
        "nll_pre",
        "nll_post",
        "test_member_sha256",
        "test_pred_sha256",
        "artefact_dir",
    ]
    path = output_root / f"run_index_post_hoc_T_scaling_{timestamp_short}.csv"
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({
                "timestamp": timestamp_short,
                "experiment_kind": "post_hoc_temperature_scaling",
                "run_name": r["run_name"],
                "method": r["method"],
                "label_mode": r["label_mode"],
                "seed": r["seed"],
                "T_optimal": r["T_optimal"],
                "brier_pre": r["brier_pre"],
                "brier_post": r["brier_post"],
                "ece_pre": r["ece_pre"],
                "ece_post": r["ece_post"],
                "nll_pre": r["nll_pre"],
                "nll_post": r["nll_post"],
                "test_member_sha256": r["test_member_sha256"],
                "test_pred_sha256": r["test_pred_sha256"],
                "artefact_dir": r["artefact_dir"],
            })
    return path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run post-hoc T-scaling across all 18 runs."
    )
    # relative to the repository root (this script lives at
    # ``<repo_root>/python/scripts/run_post_hoc_T_scaling_all.py``, so
    # repo_root is two parents up). Override via CLI flags below.
    _REPO_ROOT = Path(__file__).resolve().parents[2]
    default_root = _REPO_ROOT / "server_backup_20260426" / "data_outputs"
    default_out = _REPO_ROOT / "outputs" / "post_hoc_temperature_scaling_20260426"
    p.add_argument("--root", type=Path, default=default_root)
    p.add_argument("--output-root", type=Path, default=default_out)
    p.add_argument("--num-bins", type=int, default=15)
    p.add_argument("--dry-run", action="store_true",
                   help="Build the inventory and exit without running.")
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    timestamp = _dt.datetime.now().isoformat(timespec="seconds")
    timestamp_short = _dt.datetime.now().strftime("%Y%m%d")

    root = args.root.resolve()
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    print(f"[run_post_hoc_T_scaling_all] root={root}")
    print(f"[run_post_hoc_T_scaling_all] output_root={output_root}")
    inventory = _build_inventory(root)
    print(f"[run_post_hoc_T_scaling_all] inventory size = {len(inventory)} runs")

    if args.dry_run:
        for it in inventory:
            print(f"  - {it['run_name']}")
        return 0

    per_run_rows: list[dict[str, object]] = []
    t_total0 = time.time()
    for it in inventory:
        run_name = str(it["run_name"])
        out_dir = output_root / run_name
        print(f"[{run_name}] starting ...")
        t0 = time.time()
        summary = run_one(
            valid_member=it["valid_member"],  # type: ignore[arg-type]
            valid_pred=it["valid_pred"],      # type: ignore[arg-type]
            test_member=it["test_member"],    # type: ignore[arg-type]
            test_pred=it["test_pred"],        # type: ignore[arg-type]
            output_dir=out_dir,
            method_name=str(it["method"]),
            label_mode=str(it["label_mode"]),
            seed=int(it["seed"]),  # type: ignore[arg-type]
            num_bins=int(args.num_bins),
        )
        elapsed = time.time() - t0
        print(
            f"[{run_name}] done in {elapsed:.2f}s | "
            f"T={summary['T_optimal']:.4f} "
            f"Brier {summary['test']['brier_multi_before']:.4f}->"
            f"{summary['test']['brier_multi_after']:.4f}  "
            f"ECE {summary['test']['ece_before']:.4f}->"
            f"{summary['test']['ece_after']:.4f}  "
            f"NLL {summary['test']['nll_before']:.4f}->"
            f"{summary['test']['nll_after']:.4f}"
        )
        per_run_rows.append({
            "run_name": run_name,
            "method": summary["method"],
            "label_mode": summary["label_mode"],
            "seed": summary["seed"],
            "T_optimal": summary["T_optimal"],
            "brier_pre": summary["test"]["brier_multi_before"],
            "brier_post": summary["test"]["brier_multi_after"],
            "ece_pre": summary["test"]["ece_before"],
            "ece_post": summary["test"]["ece_after"],
            "nll_pre": summary["test"]["nll_before"],
            "nll_post": summary["test"]["nll_after"],
            "argmax_changed_count": summary["test"]["argmax_changed_count"],
            "argmax_changed_fraction": summary["test"]["argmax_changed_fraction"],
            "argmax_total": summary["shapes"]["test_N"],
            "valid_nll_before": summary["valid"]["nll_before"],
            "valid_nll_after": summary["valid"]["nll_after"],
            "elapsed_seconds": summary["elapsed_seconds"],
            "valid_member_sha256": summary["sha256"]["valid_member_probs_sha256"],
            "valid_pred_sha256": summary["sha256"]["valid_predictions_sha256"],
            "test_member_sha256": summary["sha256"]["test_member_probs_sha256"],
            "test_pred_sha256": summary["sha256"]["test_predictions_sha256"],
            "artefact_dir": str(out_dir),
        })

    total_elapsed = time.time() - t_total0
    print(f"[run_post_hoc_T_scaling_all] all runs done in {total_elapsed:.1f}s")

    # Aggregate.
    agg_rows = _aggregate(per_run_rows)

    # Persist.
    _write_per_run_csv(per_run_rows, output_root / "post_hoc_T_scaling_per_run.csv")
    _write_aggregate_csv(agg_rows, output_root / "post_hoc_T_scaling_aggregate.csv")
    _write_run_index(per_run_rows, output_root, timestamp_short=timestamp_short)
    _write_runlog_md(per_run_rows, agg_rows, output_root, timestamp=timestamp)

    print("[run_post_hoc_T_scaling_all] aggregates written.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
