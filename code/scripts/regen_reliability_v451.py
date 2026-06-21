"""regen_reliability_v451.py - Re-render reliability diagrams with
v4.5.1-enlarged fonts ("fontを大きく").

Why a new script
----------------
The PNGs under ``outputs/post_hoc_temperature_scaling_20260426/
reliability_diagrams/`` were originally produced server-side with a
helper that is not checked into the repo (the team ran it via the SSH
proxy). Rather than reach for the server again, we
regenerate the diagrams locally from the per-run ``mean_probs_test_T.npz``
artefacts that *are* in the repo. The plotted statistics are identical
(per-bin accuracy vs. mean confidence, 15 bins, pre vs. post T-scaling
overlay) -- only the figure styling changes:

- rcParams base/axes/tick/legend font 14/14/12/12 (was ~10/10/8/8)
- in-image title is *not* added (caption-only policy)
- figsize 5.2 x 4.6 (was ~5.0 x 4.5) for the larger fonts
- line markers + linewidth bumped for paper-print legibility

Inputs (per run, 8 runs total = 4 methods x 2 label modes, seed 42)
------------------------------------------------------------------
``outputs/post_hoc_temperature_scaling_20260426/<method>_<label>_seed42/
  mean_probs_test_T.npz``  with keys ``mean_p_pre`` (N, C),
  ``mean_p_post`` (N, C), ``hard`` (N,).

Outputs (overwrite in place; sha256 logged to stdout for audit)
---------------------------------------------------------------
``outputs/post_hoc_temperature_scaling_20260426/reliability_diagrams/
  reliability_<method>_<label>.png``  (8 files, 300 dpi)

The repo's ``paper/draft_jp/figures/reliability_*.png`` are symlinks to
those files, so the paper picks up the new versions automatically on
the next ``lualatex`` pass.

Released alongside the paper "Uncertainty Decomposition via Cyclical SG-MCMC and Soft-label Learning for Subjective NLP" (arXiv:2605.24773).
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

plt.rcParams.update({
    "font.size": 14,
    "axes.titlesize": 16,
    "axes.labelsize": 14,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 12,
    "figure.titlesize": 16,
})

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TS_ROOT = PROJECT_ROOT / "outputs" / "post_hoc_temperature_scaling_20260426"
OUT_DIR = TS_ROOT / "reliability_diagrams"

METHODS = ["B0", "B1", "B2", "proposed_tuned"]
LABEL_MODES = ["hard", "soft"]
SEED_CANONICAL = 42
NUM_BINS = 15


def _bin_curve(mean_p: np.ndarray, hard: np.ndarray,
               num_bins: int = NUM_BINS) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (bin_confidence_mean, bin_accuracy, bin_count) over equal-width bins."""
    conf = mean_p.max(axis=1)
    pred = mean_p.argmax(axis=1)
    correct = (pred == hard).astype(np.float64)

    edges = np.linspace(0.0, 1.0, num_bins + 1)
    # np.digitize returns 1..num_bins inside; -> shift to 0..num_bins-1
    idx = np.clip(np.digitize(conf, edges[1:-1], right=False), 0, num_bins - 1)

    bin_conf = np.zeros(num_bins, dtype=np.float64)
    bin_acc = np.zeros(num_bins, dtype=np.float64)
    bin_count = np.zeros(num_bins, dtype=np.int64)
    for b in range(num_bins):
        mask = idx == b
        bin_count[b] = int(mask.sum())
        if bin_count[b] > 0:
            bin_conf[b] = float(conf[mask].mean())
            bin_acc[b] = float(correct[mask].mean())
    return bin_conf, bin_acc, bin_count


def _plot_one(method: str, label_mode: str, out_path: Path) -> Path:
    run_dir = TS_ROOT / f"{method}_{label_mode}_seed{SEED_CANONICAL}"
    npz_path = run_dir / "mean_probs_test_T.npz"
    if not npz_path.is_file():
        raise FileNotFoundError(npz_path)
    with np.load(npz_path, allow_pickle=False) as npz:
        mean_p_pre = np.asarray(npz["mean_p_pre"], dtype=np.float64)
        mean_p_post = np.asarray(npz["mean_p_post"], dtype=np.float64)
        hard = np.asarray(npz["hard"], dtype=np.int64)

    conf_pre, acc_pre, count_pre = _bin_curve(mean_p_pre, hard)
    conf_post, acc_post, count_post = _bin_curve(mean_p_post, hard)

    # v4.5.1 figsize: 5.2 x 4.6 (was 5.0 x 4.5).
    fig, ax = plt.subplots(figsize=(5.2, 4.6), dpi=300)

    # Identity / ideal reference line.
    ax.plot([0, 1], [0, 1], linestyle="--", color="black",
            linewidth=1.2, label="ideal")

    # Pre T-scaling: red circles.
    m_pre = count_pre > 0
    ax.plot(conf_pre[m_pre], acc_pre[m_pre],
            marker="o", color="#D62728", markersize=8,
            linewidth=2.0, label="pre T-scaling")

    # Post T-scaling: blue squares.
    m_post = count_post > 0
    ax.plot(conf_post[m_post], acc_post[m_post],
            marker="s", color="#1F77B4", markersize=8,
            linewidth=2.0, label="post T-scaling")

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("Confidence (top-1 prob.)")
    ax.set_ylabel("Empirical accuracy")
    ax.legend(loc="upper left", frameon=True)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blob in iter(lambda: fh.read(chunk), b""):
            h.update(blob)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-symlink-targets", action="store_true",
                        help="Print the symlink targets in paper/draft_jp/figures/ "
                             "to verify they point at this OUT_DIR.")
    args = parser.parse_args()

    if args.check_symlink_targets:
        fig_dir = PROJECT_ROOT / "paper" / "draft_jp" / "figures"
        for method in METHODS:
            for lm in LABEL_MODES:
                link = fig_dir / f"reliability_{method}_{lm}.png"
                if link.is_symlink():
                    print(f"  {link.name} -> {link.resolve()}")
                else:
                    print(f"  {link.name}  (NOT a symlink)")
        return 0

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for method in METHODS:
        for lm in LABEL_MODES:
            out_path = OUT_DIR / f"reliability_{method}_{lm}.png"
            written = _plot_one(method, lm, out_path)
            print(f"[ok] {written}  sha256={_sha256(written)[:16]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
