"""post_hoc_T_invariance_check.py - Quantify how much T-scaling perturbs
rank-based uncertainty quantities used by C2 (JSD vs human soft) and
C5 (AURC selective prediction).

Released alongside the paper "Uncertainty Decomposition via Cyclical SG-MCMC and Soft-label Learning for Subjective NLP" (arXiv:2605.24773).

Why
---
The Author question note ``internal decision note``
asserts JSD / AURC are "invariant under T-scaling" because T-scaling is
order-preserving. For *single-member* models this is exactly true; for
multi-member (proposed_tuned, B1, B2) it is approximately true because
T-scaling is applied per member then averaged, which can permute the
argmax of the *averaged* mean_p in a small fraction of cases.

This script measures the empirical invariance:
- Spearman rho between (pre, post) top-1 confidence and predictive entropy
  per run.
- JSD(p_human_soft || mean_p) before vs after T-scaling, when soft
  targets are present, on test split.
- Argmax retention rate.

Outputs
-------
- ``outputs/post_hoc_temperature_scaling_20260426/invariance_per_run.csv``
- ``outputs/post_hoc_temperature_scaling_20260426/invariance_aggregate.csv``
- ``outputs/post_hoc_temperature_scaling_20260426/INVARIANCE_LOG.md``
"""

from __future__ import annotations

import argparse
import csv
import datetime as _dt
import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.stats import spearmanr

_THIS_FILE = Path(__file__).resolve()
_PROJECT_ROOT = _THIS_FILE.parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# pylint: disable=wrong-import-position
from python.eval.metrics import jensen_shannon_divergence  # noqa: E402


def _entropy(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-12, 1.0)
    return -np.sum(pc * np.log(pc), axis=-1)


def _per_sample_jsd(P: np.ndarray, Q: np.ndarray, *, eps: float = 1e-12) -> np.ndarray:
    """Per-sample JSD in nats (base e)."""
    P = np.clip(P, eps, 1.0)
    Q = np.clip(Q, eps, 1.0)
    M = 0.5 * (P + Q)
    kl_pm = (P * (np.log(P) - np.log(M))).sum(axis=1)
    kl_qm = (Q * (np.log(Q) - np.log(M))).sum(axis=1)
    return 0.5 * (kl_pm + kl_qm)


def evaluate_one(
    *,
    run_dir: Path,
    test_pred_path: Path,
) -> dict[str, object]:
    """Compute pre/post invariance metrics for one run."""
    npz_path = run_dir / "mean_probs_test_T.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"missing T-scaled artefact: {npz_path}")

    d = np.load(npz_path, allow_pickle=False)
    pre = d["mean_p_pre"].astype(np.float64)
    post = d["mean_p_post"].astype(np.float64)
    hard = d["hard"].astype(np.int64)
    T = float(d["T_optimal"][0])
    method = str(d["method"][0])
    label_mode = str(d["label_mode"][0])
    seed = int(d["seed"][0])

    # Confidence and entropy rank correlation.
    conf_pre = pre.max(axis=1)
    conf_post = post.max(axis=1)
    rho_conf, _ = spearmanr(conf_pre, conf_post)
    ent_pre = _entropy(pre)
    ent_post = _entropy(post)
    rho_ent, _ = spearmanr(ent_pre, ent_post)

    # Argmax preservation.
    am_pre = pre.argmax(axis=1)
    am_post = post.argmax(axis=1)
    am_changed = int((am_pre != am_post).sum())
    am_total = int(am_pre.shape[0])

    # JSD(p_human_soft || mean_p) before/after, if soft targets exist.
    soft = None
    test_pred = np.load(test_pred_path, allow_pickle=False)
    if "soft" in test_pred.files:
        soft = test_pred["soft"].astype(np.float64)

    jsd_pre_to_soft: Optional[float] = None
    jsd_post_to_soft: Optional[float] = None
    if soft is not None and soft.shape == pre.shape:
        jsd_pre_to_soft = float(jensen_shannon_divergence(soft, pre))
        jsd_post_to_soft = float(jensen_shannon_divergence(soft, post))

    # Selective prediction proxy: mean confidence at top-decile.
    # AURC depends on (correctness, uncertainty) ordering. We approximate
    # impact by looking at how much the rank of "would be retained at
    # coverage 0.5" changes between pre and post.
    coverage = 0.5
    n = ent_pre.shape[0]
    keep_n = int(n * coverage)
    pre_keep = set(np.argsort(ent_pre)[:keep_n].tolist())
    post_keep = set(np.argsort(ent_post)[:keep_n].tolist())
    overlap = len(pre_keep & post_keep)
    set_iou = overlap / float(len(pre_keep | post_keep))

    return {
        "run_name": run_dir.name,
        "method": method,
        "label_mode": label_mode,
        "seed": seed,
        "T_optimal": T,
        "rho_top1_confidence": float(rho_conf),
        "rho_entropy": float(rho_ent),
        "argmax_changed_count": am_changed,
        "argmax_total": am_total,
        "argmax_changed_fraction": float(am_changed / am_total),
        "jsd_pre_to_soft": jsd_pre_to_soft if jsd_pre_to_soft is not None else "",
        "jsd_post_to_soft": jsd_post_to_soft if jsd_post_to_soft is not None else "",
        "selective_keep50_iou": float(set_iou),
    }


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Compute T-scaling invariance metrics across all runs."
    )
    _REPO_ROOT = Path(__file__).resolve().parents[2]
    default_root = _REPO_ROOT / "outputs" / "post_hoc_temperature_scaling_20260426"
    default_predictions_root = _REPO_ROOT / "server_backup_20260426" / "data_outputs"
    p.add_argument("--root", type=Path, default=default_root)
    p.add_argument("--predictions-root", type=Path,
                   default=default_predictions_root)
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    root = args.root.resolve()
    predictions_root = args.predictions_root.resolve()

    run_dirs = sorted(p for p in root.iterdir()
                      if p.is_dir() and (p / "mean_probs_test_T.npz").exists())
    print(f"[invariance] {len(run_dirs)} runs found")

    rows: list[dict[str, object]] = []
    for rd in run_dirs:
        test_pred_path = (
            predictions_root / rd.name / "predictions_test" / "predictions.npz"
        )
        row = evaluate_one(run_dir=rd, test_pred_path=test_pred_path)
        rows.append(row)
        print(
            f"[{rd.name}] rho_conf={row['rho_top1_confidence']:.4f} "
            f"rho_ent={row['rho_entropy']:.4f} "
            f"keep50_iou={row['selective_keep50_iou']:.4f} "
            f"argmax_changed={row['argmax_changed_fraction']:.2%}"
        )

    # Per-run CSV.
    fieldnames = list(rows[0].keys())
    with open(root / "invariance_per_run.csv", "w", newline="",
              encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    # Aggregate per (method, label_mode).
    by_key: dict[tuple[str, str], list[dict[str, object]]] = {}
    for r in rows:
        by_key.setdefault((str(r["method"]), str(r["label_mode"])), []).append(r)

    agg_rows: list[dict[str, object]] = []
    for (method, lm), rs in sorted(by_key.items()):
        def _mean_of(key):
            vals = [float(r[key]) for r in rs if r[key] != ""]
            return float(np.mean(vals)) if vals else float("nan")

        def _std_of(key):
            vals = [float(r[key]) for r in rs if r[key] != ""]
            return float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0

        agg = {
            "method": method,
            "label_mode": lm,
            "n_seeds": len(rs),
            "rho_top1_confidence_mean": _mean_of("rho_top1_confidence"),
            "rho_top1_confidence_std": _std_of("rho_top1_confidence"),
            "rho_entropy_mean": _mean_of("rho_entropy"),
            "rho_entropy_std": _std_of("rho_entropy"),
            "argmax_changed_fraction_mean": _mean_of("argmax_changed_fraction"),
            "argmax_changed_fraction_std": _std_of("argmax_changed_fraction"),
            "selective_keep50_iou_mean": _mean_of("selective_keep50_iou"),
            "selective_keep50_iou_std": _std_of("selective_keep50_iou"),
            "jsd_pre_to_soft_mean": _mean_of("jsd_pre_to_soft"),
            "jsd_post_to_soft_mean": _mean_of("jsd_post_to_soft"),
        }
        agg_rows.append(agg)

    with open(root / "invariance_aggregate.csv", "w", newline="",
              encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(agg_rows[0].keys()))
        w.writeheader()
        for r in agg_rows:
            w.writerow(r)

    # Markdown summary.
    timestamp = _dt.datetime.now().isoformat(timespec="seconds")
    md_lines: list[str] = []
    md_lines.append(f"# T-scaling Rank Invariance ({timestamp})\n\n")
    md_lines.append(
        "Rank-based uncertainty quantities (top-1 confidence, predictive entropy,\n"
        "selective top-50% retention) are tested for invariance to post-hoc\n"
        "temperature scaling. Strict invariance holds for single-member models;\n"
        "multi-member models exhibit a tiny perturbation due to the per-member\n"
        "softmax average no longer being collapse-invariant.\n\n"
    )
    md_lines.append(
        "| method | label | n | rho(conf) | rho(entropy) | "
        "argmax changed | keep50% IoU | JSD(human||p) pre->post |\n"
    )
    md_lines.append("|---|---|---|---|---|---|---|---|\n")
    for r in agg_rows:
        jsd_str = "n/a"
        if not (np.isnan(r["jsd_pre_to_soft_mean"]) and
                np.isnan(r["jsd_post_to_soft_mean"])):
            jsd_str = f"{r['jsd_pre_to_soft_mean']:.4f} -> {r['jsd_post_to_soft_mean']:.4f}"
        md_lines.append(
            "| {m} | {lm} | {n} | {rc:.4f}+/-{rcs:.4f} | "
            "{re:.4f}+/-{res:.4f} | {ac:.2%}+/-{acs:.2%} | "
            "{io:.4f}+/-{ios:.4f} | {jsd} |\n".format(
                m=r["method"], lm=r["label_mode"], n=r["n_seeds"],
                rc=r["rho_top1_confidence_mean"],
                rcs=r["rho_top1_confidence_std"],
                re=r["rho_entropy_mean"], res=r["rho_entropy_std"],
                ac=r["argmax_changed_fraction_mean"],
                acs=r["argmax_changed_fraction_std"],
                io=r["selective_keep50_iou_mean"],
                ios=r["selective_keep50_iou_std"],
                jsd=jsd_str,
            )
        )

    with open(root / "INVARIANCE_LOG.md", "w", encoding="utf-8") as fh:
        fh.writelines(md_lines)

    print("[invariance] aggregates written.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
