"""
train_B1.py - B1 MC-Dropout trainer (frozen RoBERTa + dropout + linear head).

Released alongside the paper "Uncertainty Decomposition via Cyclical SG-MCMC and Soft-label Learning for Subjective NLP" (arXiv:2605.24773).

Purpose
-------
Train the B1 baseline:
- Backbone : RoBERTa-base, ALL parameters frozen (same as B0).
- Head     : dropout layer + single ``nn.Linear`` classifier over ``<s>``.
- Loss     : hard- or soft-label CE depending on ``label_mode``.
- Eval     : MC-Dropout. At evaluation time the head's dropout is kept
             active, we sample T predictive distributions and average
             them to obtain the predictive mean. Head variance / per-
             sample entropy are also recorded in the eval JSON for
             downstream C2/C3 analysis.

Why a separate script
---------------------
B0 has strict invariants (``classifier`` is a bare ``nn.Linear``; no
dropout at eval). B1 intentionally relaxes the eval-time ``eval()``
semantics for dropout ONLY inside the head. Rather than gate this
behaviour behind a flag inside ``train_B0.py`` and risk cross-
contaminating the baseline, we keep a parallel script with a distinct
``B1MCDropoutHead`` module and its own eval routine.

Symmetry with B0
----------------
- Same seed / manifest / GPU guard machinery.
- Same frozen-backbone invariants (weights bitwise unchanged).
- Same hard/soft label CE implementation (re-uses ``compute_loss``
  from ``train_B0`` to prevent semantic drift).
- Same CLI surface: ``--config``, ``--dry-run``, ``--overwrite``,
  ``--resume-from``.

CLI
---
    python -m python.train.train_B1 --config python/configs/B1.yaml --dry-run
    python -m python.train.train_B1 --config python/configs/B1_soft.yaml --dry-run
"""

from __future__ import annotations

import argparse
import json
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
# Model - B1 MC-Dropout head
# ---------------------------------------------------------------------------


def build_model(cfg: dict[str, Any]) -> tuple[Any, Any, int]:
    """Instantiate (tokenizer, model, hidden_size) for B1.

    The head is ``Dropout(p=cfg['mc_dropout_p']) -> Linear(hidden, num_labels)``.
    Dropout is explicitly a named module so that eval-time activation is
    surgical (only this one module toggles).
    """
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
    mc_p = float(cfg.get("mc_dropout_p", 0.1))
    if not (0.0 <= mc_p < 1.0):
        raise ValueError(f"mc_dropout_p must be in [0, 1), got {mc_p}")

    class B1MCDropoutHead(nn.Module):
        """Frozen backbone + MC-dropout linear head."""

        def __init__(
            self, backbone: nn.Module, hidden: int, num_labels: int, p: float
        ) -> None:
            super().__init__()
            self.backbone = backbone
            self.head_dropout = nn.Dropout(p)  # named for targeted train() at eval
            self.classifier = nn.Linear(hidden, num_labels)

        def forward(
            self, input_ids: torch.Tensor, attention_mask: torch.Tensor
        ) -> torch.Tensor:
            out = self.backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
                return_dict=True,
            )
            pooled = out.last_hidden_state[:, 0, :]
            pooled = self.head_dropout(pooled)
            logits = self.classifier(pooled)
            return logits

    model = B1MCDropoutHead(backbone, hidden_size, num_labels, mc_p)

    if bool(cfg.get("freeze_backbone", True)):
        for p in model.backbone.parameters():
            p.requires_grad = False

    return tokenizer, model, hidden_size


def enable_mc_dropout(model: Any) -> None:
    """Put model in eval() mode, then re-activate the head dropout ONLY.

    This is the canonical MC-Dropout eval recipe: backbone is already
    frozen so its BatchNorm/LayerNorm running stats must remain in eval
    mode; only the stochastic head layers switch to train mode.
    """
    model.eval()
    # head_dropout attribute guaranteed by B1MCDropoutHead.
    head_dropout = getattr(model, "head_dropout", None)
    if head_dropout is None:
        raise AttributeError(
            "enable_mc_dropout: model does not expose `head_dropout` "
            "(B1 requires B1MCDropoutHead)."
        )
    head_dropout.train()


# ---------------------------------------------------------------------------
# MC-Dropout evaluation
# ---------------------------------------------------------------------------


def evaluate_mc(
    model: Any,
    loader: Any,
    *,
    device: Any,
    label_mode: str,
    num_labels: int,
    mc_samples: int,
    max_batches: Optional[int] = None,
) -> dict[str, Any]:
    """Run MC-Dropout evaluation and compute the full metric bundle.

    For each batch we:
      - activate head dropout (``enable_mc_dropout``),
      - forward ``mc_samples`` times with different dropout masks,
      - average predictive distributions (softmax on each sample),
      - compute predictive entropy and MC variance for diagnostics.

    The loss is reported only in *deterministic* eval mode (dropout off)
    so that optimisation progress in ``train_log.jsonl`` can be compared
    epoch-over-epoch without noise from T stochastic samples.
    """
    import numpy as np
    import torch
    import torch.nn.functional as F

    if mc_samples < 1:
        raise ValueError(f"mc_samples must be >= 1, got {mc_samples}")

    # --- Deterministic pass: loss for logging ---
    model.eval()
    all_det_probs: list[np.ndarray] = []
    all_hard: list[np.ndarray] = []
    all_soft: list[np.ndarray] = []
    det_loss_sum = 0.0
    det_count = 0
    with torch.no_grad():
        for i, batch in enumerate(loader):
            if max_batches is not None and i >= max_batches:
                break
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            logits = model(input_ids=input_ids, attention_mask=attention_mask)
            on_dev: dict[str, Any] = {}
            if "labels" in batch:
                on_dev["labels"] = batch["labels"].to(device)
            if "soft_labels" in batch:
                on_dev["soft_labels"] = batch["soft_labels"].to(device)
            if label_mode in ("hard", "soft"):
                loss = compute_loss(logits, on_dev, label_mode=label_mode)
                bs = int(input_ids.shape[0])
                det_loss_sum += float(loss.item()) * bs
                det_count += bs
            probs = F.softmax(logits, dim=-1).cpu().numpy().astype(np.float64)
            all_det_probs.append(probs)
            if "labels" in batch:
                all_hard.append(batch["labels"].cpu().numpy().astype(np.int64))
            if "soft_labels" in batch:
                all_soft.append(batch["soft_labels"].cpu().numpy().astype(np.float64))

    # --- MC-Dropout pass: sample T predictive distributions ---
    mc_accum_probs: list[np.ndarray] = []  # per-batch (T, B, C) means + variances
    mc_var_accum: list[np.ndarray] = []
    enable_mc_dropout(model)
    with torch.no_grad():
        for i, batch in enumerate(loader):
            if max_batches is not None and i >= max_batches:
                break
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            B = int(input_ids.shape[0])
            batch_probs = np.zeros((mc_samples, B, num_labels), dtype=np.float64)
            for t in range(mc_samples):
                logits = model(input_ids=input_ids, attention_mask=attention_mask)
                batch_probs[t] = F.softmax(logits, dim=-1).cpu().numpy().astype(np.float64)
            mean_p = batch_probs.mean(axis=0)  # (B, C)
            var_p = batch_probs.var(axis=0)    # (B, C)
            # Re-normalise mean_p against tiny float drift.
            mean_p = mean_p / mean_p.sum(axis=1, keepdims=True)
            mc_accum_probs.append(mean_p)
            mc_var_accum.append(var_p)

    if not mc_accum_probs:
        return {"eval_loss": float("nan"), "eval_count": 0.0}

    mc_probs = np.concatenate(mc_accum_probs, axis=0)
    mc_vars = np.concatenate(mc_var_accum, axis=0)
    hard = np.concatenate(all_hard, axis=0) if all_hard else None
    soft = np.concatenate(all_soft, axis=0) if all_soft else None

    metrics = compute_all_metrics(
        probs=mc_probs,
        targets_hard=hard if hard is not None else mc_probs.argmax(axis=1),
        num_classes=num_labels,
        targets_soft=soft,
    )
    metrics["eval_loss"] = det_loss_sum / max(det_count, 1) if det_count else float("nan")
    metrics["eval_count"] = float(det_count)
    metrics["mc_samples"] = float(mc_samples)
    # Diagnostics: mean predictive variance and mean top-1 margin drop.
    metrics["mc_mean_variance"] = float(mc_vars.mean())
    # Predictive entropy under the MC mean.
    ent = -np.sum(
        mc_probs * np.log(np.clip(mc_probs, 1e-12, 1.0)), axis=1
    )
    metrics["mc_mean_pred_entropy"] = float(ent.mean())
    return metrics


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def _parse_args() -> TrainArgs:
    parser = argparse.ArgumentParser(description="B1 MC-Dropout trainer.")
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
        help="One batch CPU pipeline check; does not write real checkpoints.",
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
        help="Path to a previously saved head checkpoint (best_head.pt or last_head.pt).",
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


def main() -> int:
    import torch

    args = _parse_args()
    cfg = args.cfg
    label_mode = cfg.get("label_mode", cfg.get("label_type"))
    if label_mode not in ("hard", "soft"):
        raise ValueError(f"config label_mode must be 'hard' or 'soft', got {label_mode!r}")
    mc_samples = int(cfg.get("mc_samples", 20))

    # --- Run directory ---
    if args.dry_run:
        ts = time.strftime("%Y%m%d_%H%M%S")
        run_dir = args.output_dir.parent / f"{args.output_dir.name}_dryrun_{ts}"
        run_dir.mkdir(parents=True, exist_ok=True)
    else:
        run_dir = args.output_dir
        _prepare_output_dir(run_dir, overwrite=args.overwrite, dry_run=False)

    logger = get_logger("train_B1", run_dir)
    log_key_values(logger, "run_start", {
        "config_path": str(args.config_path),
        "run_dir": str(run_dir),
        "dry_run": args.dry_run,
        "label_mode": label_mode,
        "mc_samples": mc_samples,
    })

    # --- Seed ---
    seed = int(cfg.get("seed", 42))
    seed_state = set_all_seeds(seed, deterministic_torch=bool(cfg.get("deterministic", True)))
    log_key_values(logger, "seed_set", {"seed": seed, "cublas_cfg": seed_state.cublas_workspace_config})

    # --- GPU guard ---
    guard_strict = (not args.dry_run)
    guard_report = assert_single_visible_gpu(strict=guard_strict, skip_torch_probe=False)
    log_key_values(logger, "gpu_guard", {
        "ok": guard_report.ok,
        "reason": guard_report.reason,
        "cvd": guard_report.cuda_visible_devices,
    })

    # --- Device ---
    if torch.cuda.is_available() and guard_report.ok:
        device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")
    log_key_values(logger, "device_chosen", {"device": str(device)})

    # --- Data paths ---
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
        "mc_dropout_p": float(cfg.get("mc_dropout_p", 0.1)),
        "backbone_sum_initial": pre_bb_sum,
        **freeze_stats,
    })

    # --- Datasets / loaders ---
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

    # --- Optimiser (head only: dropout has no params; only classifier) ---
    opt_cfg = cfg.get("optimizer", {})
    trainable = [p for p in model.parameters() if p.requires_grad]
    lr = float(opt_cfg.get("lr", 2.0e-5))
    wd = float(opt_cfg.get("weight_decay", 0.01))
    betas = tuple(opt_cfg.get("betas", [0.9, 0.999]))
    eps = float(opt_cfg.get("eps", 1e-8))
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=wd, betas=betas, eps=eps)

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
                "mc_dropout_p": float(cfg.get("mc_dropout_p", 0.1)),
                "mc_samples": mc_samples,
                "model_variant": "B1_mc_dropout",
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

    epochs = 1 if args.dry_run else int(cfg.get("epochs", 3))
    log_every = int(cfg.get("log_every_n_steps", 50))
    max_grad_norm = float(cfg.get("max_grad_norm", 1.0))
    num_classes = int(cfg["num_labels"])

    start_epoch = 0
    global_step = 0
    best_val = float("inf")
    backbone_sum_mid = None
    if args.resume_from is not None:
        if not args.resume_from.exists():
            raise FileNotFoundError(f"--resume-from path does not exist: {args.resume_from}")
        resume_payload = torch.load(args.resume_from, map_location="cpu", weights_only=False)
        if resume_payload.get("backbone_id") != cfg["backbone"]:
            raise RuntimeError(
                f"Resume backbone_id mismatch: ckpt={resume_payload.get('backbone_id')!r} "
                f"vs cfg={cfg['backbone']!r}"
            )
        if resume_payload.get("label_mode") != label_mode:
            raise RuntimeError(
                f"Resume label_mode mismatch: ckpt={resume_payload.get('label_mode')!r} "
                f"vs cfg={label_mode!r}"
            )
        missing, unexpected = model.classifier.load_state_dict(
            resume_payload["classifier_state"], strict=True
        )
        if missing or unexpected:
            raise RuntimeError(
                f"Resume classifier load mismatch: missing={missing}, unexpected={unexpected}"
            )
        start_epoch = int(resume_payload.get("epoch", -1)) + 1
        global_step = int(resume_payload.get("global_step", 0))
        best_val = float(resume_payload.get("best_val_loss", float("inf")))
        log_key_values(logger, "resume_loaded", {
            "path": str(args.resume_from),
            "start_epoch": start_epoch,
            "global_step": global_step,
            "best_val_loss": best_val,
        })

    last_epoch_done = start_epoch - 1
    try:
        for epoch in range(start_epoch, epochs):
            model.train()
            assert_frozen_backbone(model)

            pc_sum = torch.zeros(num_classes, dtype=torch.float64)
            pc_count = torch.zeros(num_classes, dtype=torch.float64)
            epoch_loss_sum = 0.0
            epoch_count = 0

            for step, batch in enumerate(train_loader):
                if args.dry_run and step >= 1:
                    break
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                on_dev: dict[str, Any] = {}
                if "labels" in batch:
                    on_dev["labels"] = batch["labels"].to(device)
                if "soft_labels" in batch:
                    on_dev["soft_labels"] = batch["soft_labels"].to(device)

                optimizer.zero_grad(set_to_none=True)
                logits = model(input_ids=input_ids, attention_mask=attention_mask)
                loss = compute_loss(logits, on_dev, label_mode=label_mode)
                loss.backward()
                grad_norm_pre = compute_grad_norm(trainable, norm_type=2.0)
                if max_grad_norm is not None and max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(trainable, max_grad_norm)
                optimizer.step()

                pc_s, pc_c = compute_per_class_loss(
                    logits.detach(), on_dev,
                    label_mode=label_mode, num_classes=num_classes,
                )
                pc_sum += pc_s
                pc_count += pc_c.to(torch.float64)
                bs = int(input_ids.shape[0])
                epoch_loss_sum += float(loss.item()) * bs
                epoch_count += bs

                global_step += 1
                if args.dry_run or (global_step % log_every == 0):
                    _write_step({
                        "event": "train_step",
                        "epoch": epoch,
                        "step": global_step,
                        "loss": float(loss.item()),
                        "grad_norm_pre_clip": grad_norm_pre,
                    })

            post_bb_sum = snapshot_backbone_sum(model)
            if post_bb_sum != pre_bb_sum:
                raise RuntimeError(
                    f"Frozen-backbone invariant violated: backbone sum "
                    f"moved {pre_bb_sum!r} -> {post_bb_sum!r}."
                )
            backbone_sum_mid = post_bb_sum

            safe_count = torch.where(pc_count > 0, pc_count, torch.ones_like(pc_count))
            per_class_mean = (pc_sum / safe_count).tolist()
            _write_step({
                "event": "per_class_epoch",
                "epoch": epoch,
                "step": global_step,
                "per_class_mean_loss": per_class_mean,
                "per_class_count": pc_count.tolist(),
                "train_loss_mean": epoch_loss_sum / max(epoch_count, 1),
            })

            # Validation: both deterministic and MC-Dropout pass; report MC.
            val_metrics = evaluate_mc(
                model, valid_loader,
                device=device,
                label_mode=label_mode,
                num_labels=num_classes,
                mc_samples=mc_samples if not args.dry_run else 3,
                max_batches=1 if args.dry_run else None,
            )
            _write_step({
                "event": "val_epoch",
                "epoch": epoch,
                "step": global_step,
                **val_metrics,
            })
            improved = val_metrics.get("eval_loss", float("inf")) < best_val
            if improved:
                best_val = val_metrics["eval_loss"]
                if not args.dry_run:
                    best_path = run_dir / "best_head.pt"
                    torch.save({
                        "classifier_state": model.classifier.state_dict(),
                        "config_path": str(args.config_path),
                        "label_mode": label_mode,
                        "best_val_loss": best_val,
                        "global_step": global_step,
                        "epoch": epoch,
                        "backbone_id": cfg["backbone"],
                        "hf_model_revision": cfg.get("hf_model_revision"),
                        "seed": seed,
                        "mc_dropout_p": float(cfg.get("mc_dropout_p", 0.1)),
                        "mc_samples": mc_samples,
                        "model_variant": "B1_mc_dropout",
                    }, best_path)
                    log_key_values(logger, "best_checkpoint_saved", {
                        "path": str(best_path), "epoch": epoch, "val_loss": best_val,
                    })

            last_epoch_done = epoch

        # --- Final checkpoint(s) ---
        if args.dry_run:
            ckpt_path = run_dir / "dryrun_head.pt"
            torch.save({
                "classifier_state": model.classifier.state_dict(),
                "config_path": str(args.config_path),
                "label_mode": label_mode,
                "best_val_loss": best_val,
                "global_step": global_step,
                "epoch": last_epoch_done,
                "backbone_id": cfg["backbone"],
                "hf_model_revision": cfg.get("hf_model_revision"),
                "seed": seed,
                "mc_dropout_p": float(cfg.get("mc_dropout_p", 0.1)),
                "mc_samples": mc_samples,
                "model_variant": "B1_mc_dropout",
            }, ckpt_path)
            log_key_values(logger, "checkpoint_saved", {"path": str(ckpt_path)})
        else:
            last_path = run_dir / "last_head.pt"
            torch.save({
                "classifier_state": model.classifier.state_dict(),
                "config_path": str(args.config_path),
                "label_mode": label_mode,
                "best_val_loss": best_val,
                "global_step": global_step,
                "epoch": last_epoch_done,
                "backbone_id": cfg["backbone"],
                "hf_model_revision": cfg.get("hf_model_revision"),
                "seed": seed,
                "mc_dropout_p": float(cfg.get("mc_dropout_p", 0.1)),
                "mc_samples": mc_samples,
                "model_variant": "B1_mc_dropout",
            }, last_path)
            log_key_values(logger, "last_checkpoint_saved", {
                "path": str(last_path), "epoch": last_epoch_done,
            })
            best_path = run_dir / "best_head.pt"
            if not best_path.exists():
                torch.save({
                    "classifier_state": model.classifier.state_dict(),
                    "config_path": str(args.config_path),
                    "label_mode": label_mode,
                    "best_val_loss": best_val,
                    "global_step": global_step,
                    "epoch": last_epoch_done,
                    "backbone_id": cfg["backbone"],
                    "hf_model_revision": cfg.get("hf_model_revision"),
                    "seed": seed,
                    "mc_dropout_p": float(cfg.get("mc_dropout_p", 0.1)),
                    "mc_samples": mc_samples,
                    "model_variant": "B1_mc_dropout",
                }, best_path)
                log_key_values(logger, "best_checkpoint_fallback_saved", {
                    "path": str(best_path), "note": "no epoch improved; mirrored last",
                })

    finally:
        train_log_fh.close()

    log_key_values(logger, "run_done", {
        "global_step": global_step,
        "best_val_loss": best_val,
        "backbone_sum_initial": pre_bb_sum,
        "backbone_sum_after": backbone_sum_mid,
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
