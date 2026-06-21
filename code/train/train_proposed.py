"""
train_proposed.py - Proposed cSG-MCMC trainer (frozen RoBERTa + SGLD head).

Released alongside the paper "Uncertainty Decomposition via Cyclical SG-MCMC and Soft-label Learning for Subjective NLP" (arXiv:2605.24773).

Purpose
-------
Implements the paper's proposed method: posterior sampling over the
final linear head using Cyclical Stochastic Gradient MCMC
(Zhang et al., "Cyclical Stochastic Gradient MCMC for Bayesian Deep
Learning", ICLR 2020). The RoBERTa backbone is kept frozen (same as
B0/B1/B2) so the MCMC chain lives on a low-dimensional head posterior.

Theoretical recipe
------------------
For each step t with local step u inside cycle k:
    lr_t = 0.5 * alpha_0 * (cos(pi * u / U) + 1)
    theta_{t+1} = theta_t - lr_t * N * grad(U_mini)(theta_t)
                  + sqrt(2 * lr_t * temperature) * N(0, I)
where ``U_mini`` is the per-batch negative log posterior (prior + CE
loss, with the prior implemented as weight_decay), ``N`` is the full
dataset size (``posterior_scale`` must be set to the training set size
so that the minibatch gradient is an unbiased estimate of the full
posterior gradient; see Zhang et al. 2020 §3.1, Welling & Teh 2011),
and ``temperature`` is the SGLD noise temperature (default 1.0 =
standard Bayesian posterior).

Two-phase cyclical schedule (Zhang et al. ICLR 2020, Algorithm 1)
-----------------------------------------------------------------
- Each cycle has ``cycle_length`` steps total.
- The *first* ``1 - exploitation_fraction`` of each cycle is the
  "exploration phase": large learning rate, noise OFF (temperature=0)
  so the chain behaves like SGD and rapidly moves toward a mode.
- The *last* ``exploitation_fraction`` of each cycle is the "sampling
  phase": small learning rate, noise ON (temperature from config,
  default 1.0) so the chain samples from the local posterior. This
  matches the Zhang et al. recipe which explicitly advocates switching
  from SGD in exploration to SGLD/SGHMC in exploitation.
- Per cycle we collect ``samples_per_cycle`` snapshots of the head
  state_dict; we spread them uniformly across the exploitation phase.
- Total samples collected = ``(num_cycles - burn_in_cycles) *
  samples_per_cycle``. We keep the head weights RAM-side (they are
  small, ~28k params per sample for RoBERTa-base / 28 classes).

Hyperparameter defaults
---------------------------------------------------------------
- ``temperature = 1.0`` in the sampling phase (Bayesian orthodox;
  avoids "cold posterior" controversy, Wenzel et al. 2020).
- ``temperature = 0.0`` in the exploration phase (SGD warm-up per
  Zhang et al. Algorithm 1).
- ``posterior_scale = N`` (= training set size, 43410 for GoEmotions)
  so the SGLD drift matches the true posterior gradient; required for
  the chain to converge to p(theta | D) rather than an arbitrary
  tempered / scaled target.

Evaluation
----------
At eval time we iterate over collected samples, compute p_m(y|x) per
sample, and average. Uncertainty is decomposed identically to B2:
total entropy H[mean_p], aleatoric = E_m H[p_m], epistemic = MI.

Symmetry with B0/B1/B2
----------------------
- Same seed / manifest / GPU guard machinery.
- Same frozen-backbone invariants.
- Same hard/soft CE interface via ``python.train.train_B0.compute_loss``.
- Same CLI surface plus ``--num-samples-override`` (dry-run only) and
  ``--cycle-length-override`` for fast CPU smoke tests.

CLI
---
    python -m python.train.train_proposed --config python/configs/proposed.yaml --dry-run
    python -m python.train.train_proposed --config python/configs/proposed_soft.yaml --dry-run
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

# ---------------------------------------------------------------------------
# Project root resolution
# ---------------------------------------------------------------------------

_THIS_FILE = Path(__file__).resolve()
_PROJECT_ROOT = _THIS_FILE.parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# pylint: disable=wrong-import-position
from python.data.dataloader import (  # noqa: E402
    DataLoaderConfig,
    GoEmotionsDataset,
    build_dataloader,
)
from python.eval.metrics import compute_all_metrics  # noqa: E402
from python.train.train_B0 import (  # noqa: E402
    assert_frozen_backbone,
    compute_grad_norm,
    compute_loss,
    compute_per_class_loss,
    snapshot_backbone_sum,
)
from python.utils.env_log import write_env_manifest  # noqa: E402
from python.utils.gpu_guard import assert_single_visible_gpu  # noqa: E402
from python.utils.logger import get_logger, log_key_values  # noqa: E402
from python.utils.seed_utils import seed_worker, set_all_seeds  # noqa: E402


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@dataclass
class TrainArgs:
    """Parsed CLI + YAML bundle."""

    config_path: Path
    project_root: Path
    output_dir: Path
    dry_run: bool
    overwrite: bool
    resume_from: Optional[Path]
    cfg: dict[str, Any]


def _load_config(config_path: Path) -> dict[str, Any]:
    import yaml

    with open(config_path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise ValueError(f"config at {config_path} is not a dict")
    return cfg


def _resolve_paths(cfg: dict[str, Any], project_root: Path) -> dict[str, Path]:
    dp = cfg["data_paths"]
    resolved = {
        "train": (project_root / dp["train"]).resolve(),
        "valid": (project_root / dp["valid"]).resolve(),
        "test": (project_root / dp["test"]).resolve(),
    }
    for name, p in resolved.items():
        if not p.exists():
            raise FileNotFoundError(
                f"data_paths.{name} does not exist: {p}. "
                f"Did you run `python -m python.data.build_goemotions`?"
            )
    return resolved


# ---------------------------------------------------------------------------
# Cyclical schedule
# ---------------------------------------------------------------------------


def cyclical_lr(
    step: int,
    *,
    cycle_length: int,
    alpha_0: float,
) -> float:
    """Per-step learning rate under a cosine cyclical schedule.

    Formula (Zhang 2020, eq. 3):
        lr_t = (alpha_0 / 2) * ( cos(pi * ((step mod cycle_length) / cycle_length)) + 1 )

    Produces a half-cosine that drops from ``alpha_0`` to 0 over each
    cycle. The exploration phase is the first half (large LR); the
    exploitation / sampling phase is the second half (small LR, low
    noise amplitude, weights stay near a mode).
    """
    if cycle_length <= 0:
        raise ValueError(f"cycle_length must be > 0, got {cycle_length}")
    if alpha_0 <= 0:
        raise ValueError(f"alpha_0 must be > 0, got {alpha_0}")
    u = step % cycle_length
    return 0.5 * alpha_0 * (math.cos(math.pi * (u / cycle_length)) + 1.0)


def is_sampling_phase(
    step: int,
    *,
    cycle_length: int,
    exploitation_fraction: float,
) -> bool:
    """True if ``step`` is inside the exploitation phase of its cycle.

    The exploitation phase is the final ``exploitation_fraction`` of each
    cycle (e.g. 0.25 means the last quarter is used to collect samples).
    """
    if not 0.0 < exploitation_fraction < 1.0:
        raise ValueError(
            f"exploitation_fraction must be in (0, 1), got {exploitation_fraction}"
        )
    u = step % cycle_length
    threshold = cycle_length * (1.0 - exploitation_fraction)
    return u >= threshold


def compute_sample_steps(
    cycle_length: int,
    samples_per_cycle: int,
    exploitation_fraction: float,
) -> list[int]:
    """Return the step offsets (inside one cycle) at which to save a
    sample. Evenly spaced across the exploitation phase.
    """
    if samples_per_cycle < 1:
        raise ValueError(
            f"samples_per_cycle must be >= 1, got {samples_per_cycle}"
        )
    if not 0.0 < exploitation_fraction < 1.0:
        raise ValueError(
            f"exploitation_fraction must be in (0,1), got {exploitation_fraction}"
        )
    start = int(cycle_length * (1.0 - exploitation_fraction))
    end = cycle_length - 1
    span = max(end - start, 1)
    return [
        start + int(round(span * (i + 1) / (samples_per_cycle + 1)))
        for i in range(samples_per_cycle)
    ]


# ---------------------------------------------------------------------------
# Model - frozen backbone + linear head (same as B0)
# ---------------------------------------------------------------------------


def build_model(cfg: dict[str, Any]) -> tuple[Any, Any, int]:
    """Instantiate (tokenizer, model, hidden_size) for the proposed
    method. Reuses the B0 linear head topology."""
    import torch
    import torch.nn as nn
    from transformers import AutoModel, AutoTokenizer

    backbone_id = cfg["backbone"]
    hf_model_rev = cfg.get("hf_model_revision")
    hf_tok_rev = cfg.get("hf_tokenizer_revision")

    tok_kwargs: dict[str, Any] = {}
    if hf_tok_rev:
        tok_kwargs["revision"] = hf_tok_rev
    mod_kwargs: dict[str, Any] = {}
    if hf_model_rev:
        mod_kwargs["revision"] = hf_model_rev

    tokenizer = AutoTokenizer.from_pretrained(backbone_id, **tok_kwargs)
    backbone = AutoModel.from_pretrained(backbone_id, **mod_kwargs)
    hidden_size = int(backbone.config.hidden_size)
    num_labels = int(cfg["num_labels"])
    dropout_p = float(cfg.get("dropout", 0.0))

    class ProposedHead(nn.Module):
        """Frozen backbone + single linear head under cSG-MCMC."""

        def __init__(
            self,
            backbone: nn.Module,
            hidden: int,
            num_labels: int,
            dropout_p: float,
        ) -> None:
            super().__init__()
            self.backbone = backbone
            self.dropout = (
                nn.Dropout(dropout_p) if dropout_p > 0.0 else nn.Identity()
            )
            self.classifier = nn.Linear(hidden, num_labels)

        def forward_backbone(
            self, input_ids: "torch.Tensor", attention_mask: "torch.Tensor"
        ) -> "torch.Tensor":
            out = self.backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
                return_dict=True,
            )
            pooled = out.last_hidden_state[:, 0, :]
            pooled = self.dropout(pooled)
            return pooled

        def forward(
            self, input_ids: "torch.Tensor", attention_mask: "torch.Tensor"
        ) -> "torch.Tensor":
            pooled = self.forward_backbone(input_ids, attention_mask)
            return self.classifier(pooled)

    model = ProposedHead(backbone, hidden_size, num_labels, dropout_p)

    if bool(cfg.get("freeze_backbone", True)):
        for p in model.backbone.parameters():
            p.requires_grad = False

    return tokenizer, model, hidden_size


# ---------------------------------------------------------------------------
# SGLD step
# ---------------------------------------------------------------------------


def sgld_step(
    params: list[Any],
    *,
    lr: float,
    temperature: float = 1.0,
    weight_decay: float = 0.0,
    posterior_scale: float = 1.0,
    generator: Optional[Any] = None,
) -> None:
    """In-place SGLD update of ``params`` given current ``.grad``.

    Update rule (Welling & Teh 2011 / Zhang et al. 2020 §3.1):
        theta_{t+1} = theta_t
                     - lr * (posterior_scale * grad_U + weight_decay * theta_t)
                     + sqrt(2 * lr * temperature) * N(0, I)

    Notes
    -----
    - ``weight_decay`` implements an L2 prior: grad(1/2 * wd * |theta|^2).
    - ``posterior_scale`` scales the per-sample (or mean) minibatch
      gradient up to the full-posterior gradient. The **correct Bayesian
      choice is dataset_size N**: if ``loss = mean_i CE(x_i, y_i)`` over
      a minibatch, then ``N * grad(loss)`` is an unbiased estimate of
      ``grad(sum over all N training points)``, i.e. the full negative
      log-posterior gradient (prior handled separately via weight_decay).
      Values <<N bias the chain toward MAP (noise-dominated) and are
      discouraged by the canonical setting.
    - ``generator`` optional torch.Generator for deterministic noise.
    """
    import torch

    if lr <= 0:
        raise ValueError(f"lr must be > 0, got {lr}")
    if temperature < 0:
        raise ValueError(f"temperature must be >= 0, got {temperature}")
    noise_scale = (2.0 * lr * temperature) ** 0.5
    for p in params:
        if p.grad is None:
            continue
        grad = p.grad.detach()
        # Drift: gradient step + weight decay (prior contribution).
        update = posterior_scale * grad
        if weight_decay > 0:
            update = update + weight_decay * p.data
        p.data.add_(update, alpha=-lr)
        # Injected Gaussian noise.
        if temperature > 0:
            if generator is not None:
                noise = torch.empty_like(p.data).normal_(
                    mean=0.0, std=1.0, generator=generator
                )
            else:
                noise = torch.randn_like(p.data)
            p.data.add_(noise, alpha=noise_scale)


# ---------------------------------------------------------------------------
# MCMC evaluation
# ---------------------------------------------------------------------------


def evaluate_mcmc(
    model: Any,
    loader: Any,
    samples: list[dict[str, Any]],
    *,
    device: Any,
    label_mode: str,
    num_labels: int,
    max_batches: Optional[int] = None,
) -> dict[str, Any]:
    """Evaluate a cSG-MCMC chain by averaging ``samples`` classifier
    state_dicts over ``loader``.

    The procedure:
    - Cache each sample's classifier state; cache the final classifier
      state so we can restore it after eval.
    - For each batch, run the backbone ONCE. Then, for each sample,
      load its classifier state into the model, forward, softmax, and
      accumulate (M, B, C).
    - Compute metrics on the mean predictive distribution and report
      the uncertainty decomposition.
    """
    import numpy as np
    import torch
    import torch.nn.functional as F

    M = len(samples)
    if M < 1:
        return {"eval_loss": float("nan"), "eval_count": 0.0, "num_samples": 0.0}

    # Preserve current classifier state so we can restore it after eval.
    final_state = {k: v.detach().clone() for k, v in model.classifier.state_dict().items()}

    all_member_probs: list[np.ndarray] = []
    all_hard: list[np.ndarray] = []
    all_soft: list[np.ndarray] = []
    det_loss_sum = 0.0
    det_count = 0

    model.eval()
    with torch.no_grad():
        for i, batch in enumerate(loader):
            if max_batches is not None and i >= max_batches:
                break
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            pooled = model.forward_backbone(input_ids, attention_mask)
            B = int(input_ids.shape[0])
            member_probs = np.zeros((M, B, num_labels), dtype=np.float64)
            on_dev: dict[str, Any] = {}
            if "labels" in batch:
                on_dev["labels"] = batch["labels"].to(device)
            if "soft_labels" in batch:
                on_dev["soft_labels"] = batch["soft_labels"].to(device)
            loss_sum_batch = 0.0
            for m, sample in enumerate(samples):
                model.classifier.load_state_dict(sample)
                logits = model.classifier(pooled)
                if label_mode in ("hard", "soft"):
                    loss_m = compute_loss(logits, on_dev, label_mode=label_mode)
                    loss_sum_batch += float(loss_m.item())
                member_probs[m] = (
                    F.softmax(logits, dim=-1).cpu().numpy().astype(np.float64)
                )
            all_member_probs.append(member_probs)
            if "labels" in batch:
                all_hard.append(batch["labels"].cpu().numpy().astype(np.int64))
            if "soft_labels" in batch:
                all_soft.append(
                    batch["soft_labels"].cpu().numpy().astype(np.float64)
                )
            if label_mode in ("hard", "soft"):
                det_loss_sum += (loss_sum_batch / M) * B
                det_count += B

    # Restore final state so training can proceed if desired.
    model.classifier.load_state_dict(final_state)

    if not all_member_probs:
        return {"eval_loss": float("nan"), "eval_count": 0.0, "num_samples": float(M)}

    import numpy as np  # noqa: E402 (re-import for clarity)

    member_probs = np.concatenate(all_member_probs, axis=1)  # (M, N, C)
    mean_p = member_probs.mean(axis=0)
    mean_p = mean_p / mean_p.sum(axis=1, keepdims=True)
    hard = np.concatenate(all_hard, axis=0) if all_hard else None
    soft = np.concatenate(all_soft, axis=0) if all_soft else None

    metrics = compute_all_metrics(
        probs=mean_p,
        targets_hard=hard if hard is not None else mean_p.argmax(axis=1),
        num_classes=num_labels,
        targets_soft=soft,
    )

    def _entropy(p: "np.ndarray") -> "np.ndarray":
        pc = np.clip(p, 1e-12, 1.0)
        return -np.sum(pc * np.log(pc), axis=1)

    total = _entropy(mean_p)
    aleatoric = np.stack(
        [_entropy(member_probs[m]) for m in range(M)], axis=0
    ).mean(axis=0)
    epistemic = np.maximum(total - aleatoric, 0.0)

    metrics["eval_loss"] = (
        det_loss_sum / max(det_count, 1) if det_count else float("nan")
    )
    metrics["eval_count"] = float(det_count)
    metrics["num_samples"] = float(M)
    metrics["mean_total_entropy"] = float(total.mean())
    metrics["mean_aleatoric"] = float(aleatoric.mean())
    metrics["mean_epistemic"] = float(epistemic.mean())
    total_safe = np.clip(total, 1e-12, None)
    metrics["mean_epistemic_share"] = float((epistemic / total_safe).mean())
    return metrics


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def _parse_args() -> TrainArgs:
    parser = argparse.ArgumentParser(description="cSG-MCMC trainer (proposed).")
    parser.add_argument("--config", type=Path, required=True, help="YAML config path.")
    parser.add_argument(
        "--project-root",
        type=Path,
        default=_PROJECT_ROOT,
        help="Project root (default: inferred from this file).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Short CPU smoke test; writes to a dryrun_<ts> subdir.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow writing into a non-empty output_dir.",
    )
    parser.add_argument(
        "--resume-from",
        type=Path,
        default=None,
        help="Path to a previously saved MCMC bundle (samples + final head).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Override output_dir from YAML config. When set, the absolute path "
             "is used as-is (no project-root resolution). Useful to route run "
             "artefacts to /data/... on GPU hosts without editing the YAML.",
    )
    args = parser.parse_args()
    cfg = _load_config(args.config)
    if args.output_dir is not None:
        output_dir = args.output_dir.resolve()
    else:
        output_dir = (args.project_root / cfg["output_dir"]).resolve()
    return TrainArgs(
        config_path=args.config.resolve(),
        project_root=args.project_root.resolve(),
        output_dir=output_dir,
        dry_run=args.dry_run,
        overwrite=args.overwrite,
        resume_from=args.resume_from.resolve() if args.resume_from else None,
        cfg=cfg,
    )


def _prepare_output_dir(path: Path, overwrite: bool, dry_run: bool) -> None:
    if dry_run:
        return
    if path.exists() and any(path.iterdir()) and not overwrite:
        raise FileExistsError(
            f"output_dir {path} exists and is non-empty; pass --overwrite to proceed."
        )
    path.mkdir(parents=True, exist_ok=True)


def _save_mcmc_ckpt(
    path: Path,
    model: Any,
    samples: list[dict[str, Any]],
    cfg: dict[str, Any],
    args: TrainArgs,
    label_mode: str,
    best_val: float,
    global_step: int,
    epoch: int,
    seed: int,
    variant: str,
) -> None:
    import torch

    torch.save(
        {
            "samples": samples,
            "classifier_state": model.classifier.state_dict(),
            "config_path": str(args.config_path),
            "label_mode": label_mode,
            "best_val_loss": best_val,
            "global_step": global_step,
            "epoch": epoch,
            "backbone_id": cfg["backbone"],
            "hf_model_revision": cfg.get("hf_model_revision"),
            "seed": seed,
            "num_samples": len(samples),
            "model_variant": variant,
        },
        path,
    )


def main() -> int:
    import torch

    args = _parse_args()
    cfg = args.cfg
    label_mode = cfg.get("label_mode", cfg.get("label_type"))
    if label_mode not in ("hard", "soft"):
        raise ValueError(
            f"config label_mode must be 'hard' or 'soft', got {label_mode!r}"
        )

    # --- cSG-MCMC hyperparameters ---
    mcmc_cfg = cfg.get("mcmc", {}) or {}
    num_cycles = int(mcmc_cfg.get("num_cycles", cfg.get("num_cycles", 4)))
    cycle_length = int(mcmc_cfg.get("cycle_length", cfg.get("cycle_length", 1000)))
    exploitation_fraction = float(
        mcmc_cfg.get("exploitation_fraction",
                     cfg.get("exploitation_fraction", 0.25))
    )
    samples_per_cycle = int(
        mcmc_cfg.get("samples_per_cycle", cfg.get("samples_per_cycle", 5))
    )
    alpha_0 = float(mcmc_cfg.get("alpha_0", cfg.get("alpha_0", 5.0e-4)))
    temperature = float(mcmc_cfg.get("temperature", cfg.get("temperature", 1.0)))
    # posterior_scale may be the literal string "auto" (or "dataset_size")
    # to request automatic resolution to the training-set size at runtime.
    # N-scaling of the minibatch gradient to target the true posterior.
    _ps_raw = mcmc_cfg.get("posterior_scale", cfg.get("posterior_scale", "auto"))
    posterior_scale_spec = _ps_raw  # kept for logging
    prior_weight_decay = float(
        mcmc_cfg.get("prior_weight_decay", cfg.get("prior_weight_decay", 1.0e-4))
    )
    burn_in_cycles = int(
        mcmc_cfg.get("burn_in_cycles", cfg.get("burn_in_cycles", 1))
    )
    if num_cycles < 1:
        raise ValueError(f"num_cycles must be >= 1, got {num_cycles}")
    if burn_in_cycles < 0 or burn_in_cycles >= num_cycles:
        raise ValueError(
            f"burn_in_cycles must be in [0, num_cycles), got {burn_in_cycles}"
        )

    # --- Run directory ---
    if args.dry_run:
        ts = time.strftime("%Y%m%d_%H%M%S")
        run_dir = args.output_dir.parent / f"{args.output_dir.name}_dryrun_{ts}"
        run_dir.mkdir(parents=True, exist_ok=True)
        # Dry-run overrides: 2 cycles, short length, 2 samples / cycle,
        # 1 burn-in cycle. Matches CPU smoke-test budget.
        num_cycles = 2
        cycle_length = 3
        samples_per_cycle = 1
        burn_in_cycles = 1
    else:
        run_dir = args.output_dir
        _prepare_output_dir(run_dir, overwrite=args.overwrite, dry_run=False)

    logger = get_logger("train_proposed", run_dir)
    log_key_values(logger, "run_start", {
        "config_path": str(args.config_path),
        "run_dir": str(run_dir),
        "dry_run": args.dry_run,
        "label_mode": label_mode,
        "mcmc": {
            "num_cycles": num_cycles,
            "cycle_length": cycle_length,
            "exploitation_fraction": exploitation_fraction,
            "samples_per_cycle": samples_per_cycle,
            "alpha_0": alpha_0,
            "temperature": temperature,
            "posterior_scale_spec": posterior_scale_spec,
            "prior_weight_decay": prior_weight_decay,
            "burn_in_cycles": burn_in_cycles,
        },
    })

    # --- Seed ---
    seed = int(cfg.get("seed", 42))
    seed_state = set_all_seeds(
        seed, deterministic_torch=bool(cfg.get("deterministic", True))
    )
    log_key_values(logger, "seed_set", {
        "seed": seed, "cublas_cfg": seed_state.cublas_workspace_config,
    })

    # --- GPU guard ---
    guard_strict = (not args.dry_run)
    guard_report = assert_single_visible_gpu(
        strict=guard_strict, skip_torch_probe=False
    )
    log_key_values(logger, "gpu_guard", {
        "ok": guard_report.ok,
        "reason": guard_report.reason,
        "cvd": guard_report.cuda_visible_devices,
    })

    if torch.cuda.is_available() and guard_report.ok:
        device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")
    log_key_values(logger, "device_chosen", {"device": str(device)})

    # --- Data ---
    paths = _resolve_paths(cfg, args.project_root)
    log_key_values(logger, "data_paths_resolved", {k: str(v) for k, v in paths.items()})

    # --- Model ---
    tokenizer, model, hidden_size = build_model(cfg)
    model.to(device)
    pre_bb_sum = snapshot_backbone_sum(model)
    freeze_stats = assert_frozen_backbone(model)
    log_key_values(logger, "model_built", {
        "backbone": cfg["backbone"],
        "hidden_size": hidden_size,
        "pad_token_id": tokenizer.pad_token_id,
        "backbone_sum_initial": pre_bb_sum,
        **freeze_stats,
    })

    # --- Data loaders ---
    max_length = int(cfg.get("max_length", 128))
    batch_size = int(cfg.get("batch_size", 32))
    num_workers = int(cfg.get("num_workers", 0))

    train_ds = GoEmotionsDataset(
        paths["train"], tokenizer, label_mode=label_mode, max_length=max_length
    )
    valid_ds = GoEmotionsDataset(
        paths["valid"], tokenizer, label_mode=label_mode, max_length=max_length
    )
    if args.dry_run:
        train_ds._ids = train_ds._ids[:8]          # type: ignore[attr-defined]
        train_ds._texts = train_ds._texts[:8]      # type: ignore[attr-defined]
        if train_ds._hard is not None:             # type: ignore[attr-defined]
            train_ds._hard = train_ds._hard[:8]    # type: ignore[attr-defined]
        if train_ds._soft is not None:             # type: ignore[attr-defined]
            train_ds._soft = train_ds._soft[:8]    # type: ignore[attr-defined]
        valid_ds._ids = valid_ds._ids[:8]          # type: ignore[attr-defined]
        valid_ds._texts = valid_ds._texts[:8]      # type: ignore[attr-defined]
        if valid_ds._hard is not None:             # type: ignore[attr-defined]
            valid_ds._hard = valid_ds._hard[:8]    # type: ignore[attr-defined]
        if valid_ds._soft is not None:             # type: ignore[attr-defined]
            valid_ds._soft = valid_ds._soft[:8]    # type: ignore[attr-defined]

    # Resolve posterior_scale spec -> float. "auto" / "dataset_size" /
    # "N" all resolve to len(train_ds). Any other string is an error.
    # Numeric values (int / float) are accepted as-is but warned if they
    # posterior_scale == N).
    train_size = len(train_ds)
    if isinstance(posterior_scale_spec, str):
        key = posterior_scale_spec.strip().lower()
        if key in {"auto", "dataset_size", "n"}:
            posterior_scale = float(train_size)
            _resolved_how = f"auto -> N={train_size}"
        else:
            raise ValueError(
                f"posterior_scale string {posterior_scale_spec!r} not "
                f"recognised; use a float or one of "
                f"{{'auto', 'dataset_size', 'N'}}."
            )
    else:
        posterior_scale = float(posterior_scale_spec)
        _resolved_how = f"explicit={posterior_scale}"
        # Review-robust: warn loudly if the scale is <<N (MAP-like) or
        # grossly inconsistent with dataset size.
        if posterior_scale < 0.1 * train_size:
            log_key_values(logger, "posterior_scale_warning", {
                "posterior_scale": posterior_scale,
                "train_size": train_size,
                "message": (
                    "posterior_scale is <0.1 * N; the chain will be "
                    "biased toward MAP rather than the true posterior. "
                    "This is NOT review-robust. Prefer 'auto' (= N)."
                ),
            })
    log_key_values(logger, "posterior_scale_resolved", {
        "posterior_scale_spec": posterior_scale_spec,
        "posterior_scale_value": posterior_scale,
        "train_size": train_size,
        "how": _resolved_how,
    })

    dl_cfg = DataLoaderConfig(
        batch_size=batch_size,
        max_length=max_length,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        shuffle_train=True,
    )
    gen = torch.Generator()
    gen.manual_seed(seed)
    train_loader = build_dataloader(
        train_ds, dl_cfg, pad_token_id=int(tokenizer.pad_token_id or 1),
        is_train=True, generator=gen, worker_init_fn=seed_worker,
    )
    valid_loader = build_dataloader(
        valid_ds, dl_cfg, pad_token_id=int(tokenizer.pad_token_id or 1),
        is_train=False, generator=gen, worker_init_fn=seed_worker,
    )

    head_params = list(model.classifier.parameters())

    # --- Env manifest ---
    manifest_path = run_dir / "env_manifest.json"
    try:
        write_env_manifest(
            manifest_path,
            config_path=args.config_path,
            data_paths=[paths["train"], paths["valid"], paths["test"]],
            hf_model_revision=cfg.get("hf_model_revision"),
            hf_tokenizer_revision=cfg.get("hf_tokenizer_revision"),
            gpu_guard_report=guard_report,
            seed_state=seed_state,
            extra={
                "label_mode": label_mode,
                "freeze_stats": freeze_stats,
                "dry_run": args.dry_run,
                "num_cycles": num_cycles,
                "cycle_length": cycle_length,
                "exploitation_fraction": exploitation_fraction,
                "samples_per_cycle": samples_per_cycle,
                "alpha_0": alpha_0,
                "temperature": temperature,
                "posterior_scale_spec": posterior_scale_spec,
                "posterior_scale": posterior_scale,
                "train_size": train_size,
                "prior_weight_decay": prior_weight_decay,
                "burn_in_cycles": burn_in_cycles,
                "model_variant": "proposed_csg_mcmc",
            },
            overwrite=True,
        )
        log_key_values(logger, "env_manifest_written", {"path": str(manifest_path)})
    except Exception as exc:  # pragma: no cover
        log_key_values(logger, "env_manifest_error", {"error": repr(exc)})

    # --- Training loop ---
    train_log_path = run_dir / "train_log.jsonl"
    train_log_fh = open(train_log_path, "a", encoding="utf-8")

    def _write_step(payload: dict[str, Any]) -> None:
        train_log_fh.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")
        train_log_fh.flush()

    max_grad_norm = float(cfg.get("max_grad_norm", 0.0))  # 0 = disabled
    num_classes = int(cfg["num_labels"])

    sample_steps = compute_sample_steps(
        cycle_length, samples_per_cycle, exploitation_fraction
    )
    log_key_values(logger, "sample_schedule", {
        "sample_steps_in_cycle": sample_steps,
        "total_samples_planned": (num_cycles - burn_in_cycles) * samples_per_cycle,
    })

    samples: list[dict[str, Any]] = []
    # Noise generator: pinned to seed for reproducibility of Langevin noise.
    # The generator must live on the SAME device as the parameters it draws
    # noise for, otherwise ``torch.Tensor.normal_(generator=...)`` raises
    # ``RuntimeError: Expected a '<dev>' device type for generator but
    # found '<other>'`` at the first SGLD step in sampling phase.
    # Prior bug: we pinned the generator to CPU even when the head lived
    # on CUDA, which would break the first proposed run on GPU.
    if device.type == "cuda":
        noise_gen = torch.Generator(device=device)
    else:
        noise_gen = torch.Generator(device="cpu")
    noise_gen.manual_seed(seed + 9_999)
    log_key_values(logger, "noise_generator_initialised", {
        "device": str(device),
        "generator_device": str(noise_gen.device),
        "seed": seed + 9_999,
    })

    # Iterate cycles; within each cycle we step through the dataloader,
    # rewinding if the dataloader shorter than cycle_length.
    global_step = 0
    total_steps = num_cycles * cycle_length

    def _infinite_loader(loader: Any):
        while True:
            for batch in loader:
                yield batch

    data_iter = _infinite_loader(train_loader)

    best_val = float("inf")
    backbone_sum_mid = None
    last_eval: dict[str, Any] = {}
    try:
        for cycle in range(num_cycles):
            pc_sum = torch.zeros(num_classes, dtype=torch.float64)
            pc_count = torch.zeros(num_classes, dtype=torch.float64)
            cycle_loss_sum = 0.0
            cycle_count = 0
            in_burn_in = cycle < burn_in_cycles

            for u in range(cycle_length):
                batch = next(data_iter)
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                on_dev: dict[str, Any] = {}
                if "labels" in batch:
                    on_dev["labels"] = batch["labels"].to(device)
                if "soft_labels" in batch:
                    on_dev["soft_labels"] = batch["soft_labels"].to(device)

                # Forward pass (backbone no-grad; head grad enabled).
                with torch.no_grad():
                    pooled = model.forward_backbone(input_ids, attention_mask)
                logits = model.classifier(pooled.detach())
                loss = compute_loss(logits, on_dev, label_mode=label_mode)

                for p in head_params:
                    if p.grad is not None:
                        p.grad.detach_().zero_()
                loss.backward()
                grad_norm_pre = compute_grad_norm(head_params, norm_type=2.0)
                if max_grad_norm is not None and max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(head_params, max_grad_norm)

                lr_t = cyclical_lr(
                    u, cycle_length=cycle_length, alpha_0=alpha_0
                )
                # SGLD noise temperature (Zhang et al. ICLR 2020, Alg 1):
                # - Exploration phase (first 1 - exploitation_fraction of
                #   each cycle, high LR): temperature=0 -> plain SGD, so
                #   the chain rapidly descends to a mode.
                # - Exploitation / sampling phase (last
                #   exploitation_fraction, low LR): temperature=cfg value
                #   (default 1.0) -> SGLD sampling from the local
                #   posterior. This is the theoretically correct recipe
                #   temperature=1 avoids the "cold posterior" debate
                #   (Wenzel et al. 2020), and noise-on during sampling
                #   means the chain is MCMC-proper rather than SGD.
                in_sampling = is_sampling_phase(
                    u,
                    cycle_length=cycle_length,
                    exploitation_fraction=exploitation_fraction,
                )
                step_temperature = temperature if in_sampling else 0.0

                sgld_step(
                    head_params,
                    lr=lr_t,
                    temperature=step_temperature,
                    weight_decay=prior_weight_decay,
                    posterior_scale=posterior_scale,
                    generator=noise_gen,
                )

                # Bookkeeping.
                pc_s, pc_c = compute_per_class_loss(
                    logits.detach(), on_dev,
                    label_mode=label_mode, num_classes=num_classes,
                )
                pc_sum += pc_s
                pc_count += pc_c.to(torch.float64)
                bs = int(input_ids.shape[0])
                cycle_loss_sum += float(loss.item()) * bs
                cycle_count += bs

                # Sample collection: only after burn-in and only during
                # exploitation phase at pre-computed step offsets.
                if (not in_burn_in) and (u in sample_steps):
                    # Deep-copy head state to CPU so it is not mutated by
                    # subsequent SGLD updates.
                    snap = {
                        k: v.detach().cpu().clone()
                        for k, v in model.classifier.state_dict().items()
                    }
                    samples.append(snap)
                    _write_step({
                        "event": "sample_collected",
                        "cycle": cycle,
                        "step": global_step,
                        "u": u,
                        "lr_t": lr_t,
                        "num_samples_so_far": len(samples),
                    })

                global_step += 1
                if args.dry_run or (global_step % max(total_steps // 20, 1) == 0):
                    _write_step({
                        "event": "train_step",
                        "cycle": cycle,
                        "step": global_step,
                        "u": u,
                        "lr_t": lr_t,
                        "loss": float(loss.item()),
                        "grad_norm_pre_clip": grad_norm_pre,
                        "in_sampling_phase": in_sampling,
                        "in_burn_in": in_burn_in,
                        "step_temperature": step_temperature,
                    })

            # End-of-cycle summaries.
            post_bb_sum = snapshot_backbone_sum(model)
            if post_bb_sum != pre_bb_sum:
                raise RuntimeError(
                    f"Frozen-backbone invariant violated: backbone sum "
                    f"moved {pre_bb_sum!r} -> {post_bb_sum!r}."
                )
            backbone_sum_mid = post_bb_sum

            safe_count = torch.where(
                pc_count > 0, pc_count, torch.ones_like(pc_count)
            )
            per_class_mean = (pc_sum / safe_count).tolist()
            _write_step({
                "event": "per_class_cycle",
                "cycle": cycle,
                "step": global_step,
                "per_class_mean_loss": per_class_mean,
                "per_class_count": pc_count.tolist(),
                "train_loss_mean": cycle_loss_sum / max(cycle_count, 1),
                "in_burn_in": in_burn_in,
            })

            # End-of-cycle validation: only if we have at least one sample.
            if len(samples) >= 1:
                val_metrics = evaluate_mcmc(
                    model, valid_loader, samples,
                    device=device,
                    label_mode=label_mode,
                    num_labels=num_classes,
                    max_batches=1 if args.dry_run else None,
                )
                _write_step({
                    "event": "val_cycle",
                    "cycle": cycle,
                    "step": global_step,
                    **val_metrics,
                })
                last_eval = val_metrics
                if val_metrics.get("eval_loss", float("inf")) < best_val:
                    best_val = val_metrics["eval_loss"]
                    if not args.dry_run:
                        _save_mcmc_ckpt(
                            run_dir / "best_mcmc.pt", model, samples, cfg, args,
                            label_mode, best_val, global_step, cycle, seed,
                            "proposed_csg_mcmc",
                        )
                        log_key_values(logger, "best_checkpoint_saved", {
                            "path": str(run_dir / "best_mcmc.pt"),
                            "cycle": cycle, "val_loss": best_val,
                            "num_samples": len(samples),
                        })

        # --- Final checkpoint ---
        if args.dry_run:
            _save_mcmc_ckpt(
                run_dir / "dryrun_mcmc.pt", model, samples, cfg, args,
                label_mode, best_val, global_step, num_cycles - 1, seed,
                "proposed_csg_mcmc",
            )
            log_key_values(logger, "checkpoint_saved", {
                "path": str(run_dir / "dryrun_mcmc.pt"),
                "num_samples": len(samples),
            })
        else:
            _save_mcmc_ckpt(
                run_dir / "last_mcmc.pt", model, samples, cfg, args,
                label_mode, best_val, global_step, num_cycles - 1, seed,
                "proposed_csg_mcmc",
            )
            log_key_values(logger, "last_checkpoint_saved", {
                "path": str(run_dir / "last_mcmc.pt"),
                "num_samples": len(samples),
            })
            best_path = run_dir / "best_mcmc.pt"
            if not best_path.exists():
                _save_mcmc_ckpt(
                    best_path, model, samples, cfg, args,
                    label_mode, best_val, global_step, num_cycles - 1, seed,
                    "proposed_csg_mcmc",
                )
                log_key_values(logger, "best_checkpoint_fallback_saved", {
                    "path": str(best_path), "note": "no cycle improved; mirrored last",
                })
    finally:
        train_log_fh.close()

    log_key_values(logger, "run_done", {
        "global_step": global_step,
        "best_val_loss": best_val,
        "num_samples_collected": len(samples),
        "backbone_sum_initial": pre_bb_sum,
        "backbone_sum_after": backbone_sum_mid,
        "last_eval": last_eval,
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
