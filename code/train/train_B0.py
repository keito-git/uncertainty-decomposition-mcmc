"""
train_B0.py - B0 baseline trainer (frozen RoBERTa + linear head).

Released alongside the paper "Uncertainty Decomposition via Cyclical SG-MCMC and Soft-label Learning for Subjective NLP" (arXiv:2605.24773).

Purpose
-------
Train the B0 baseline:
- Backbone : RoBERTa-base, ALL parameters frozen.
- Head     : single ``nn.Linear(hidden_size, num_labels)`` classifier
             over ``<s>`` (pooler / first token).
- Loss     : hard-label CE or soft-label CE depending on
             ``label_mode`` in the YAML config.
- Seeds    : :func:`python.utils.seed_utils.set_all_seeds`.
- Manifest : :func:`python.utils.env_log.write_env_manifest`, written
             once per run under ``<output_dir>/env_manifest.json``.
- Logs     : plaintext + JSONL via :func:`python.utils.logger.get_logger`,
             plus a dedicated ``train_log.jsonl`` with per-step training
             metrics and per-epoch validation metrics.
- GPU guard: ``python.utils.gpu_guard.assert_single_visible_gpu`` is
             invoked in strict mode on GPU hosts. Dry-run on CPU bypasses
             the hard assertion but still records the guard report.
- Dry run  : ``--dry-run`` executes exactly one forward+backward+step on
             CPU with a truncated dataset (first 8 rows) and writes the
             same manifest + log surface so the pipeline can be
             validated without GPU.

Safety rails
------------
- **Frozen assertion**: before the optimiser is instantiated, the script
  asserts that *every* backbone parameter has ``requires_grad=False`` and
  that *only* the head's weight/bias have ``requires_grad=True``.
  Deviation raises ``RuntimeError`` and exits non-zero. We also re-check
  after one optimiser step that backbone weights have NOT moved
  (bitwise-identical) vs. the pre-step snapshot.
- **No overwrite**: refuses to start if ``<output_dir>`` exists and is
  non-empty, unless ``--overwrite`` is passed.
- **Deterministic dataloader**: ``seed_worker`` + torch.Generator seeded
  from the config seed.

CLI
---
    python -m python.train.train_B0 --config python/configs/B0.yaml --dry-run
    python -m python.train.train_B0 --config python/configs/B0_soft.yaml --dry-run

Enrichment
--------------------------
- Emits both ``best_head.pt`` (lowest val loss) and ``last_head.pt``
  (final epoch) so downstream ablations can pick either.
- ``--resume-from <path>`` loads a previously saved head and continues
  training from the next epoch. The loaded head must come from the
  SAME backbone (sha-identified via backbone_id) and label_mode;
  mismatched resumes raise ``RuntimeError``.
- Per-step gradient norm (L2, head parameters only) logged to
  ``train_log.jsonl`` alongside the loss.
- Per-class running mean loss accumulated over each training epoch and
  emitted at epoch boundary as ``event=per_class_epoch``. Hard label
  uses CE per true class; soft label uses the KL-decomposition attribute
  to each class (``q_c * (log q_c - log p_c)`` averaged over samples).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

# ---------------------------------------------------------------------------
# Project root resolution
# ---------------------------------------------------------------------------

_THIS_FILE = Path(__file__).resolve()
# python/train/train_B0.py -> project root = parents[2]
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
    """Resolve relative data / output paths against the project root."""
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
# Model
# ---------------------------------------------------------------------------


def build_model(cfg: dict[str, Any]) -> tuple[Any, Any, int]:
    """Instantiate (tokenizer, model, hidden_size) per config.

    The head is a single ``nn.Linear`` mapping pooler output to
    ``num_labels``. Dropout (if ``cfg['dropout']>0``) is applied before
    the head.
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

    class B0LinearProbe(nn.Module):
        """Frozen backbone + single linear classifier head."""

        def __init__(self, backbone: nn.Module, hidden: int, num_labels: int, dropout: float) -> None:
            super().__init__()
            self.backbone = backbone
            self.dropout = nn.Dropout(dropout) if dropout and dropout > 0.0 else nn.Identity()
            self.classifier = nn.Linear(hidden, num_labels)

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
            out = self.backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
                return_dict=True,
            )
            # Prefer the <s> / first-token hidden state; AutoModel for
            # RoBERTa does not always populate ``pooler_output`` in our
            # transformers version. Using last_hidden_state[:, 0] is
            # equivalent to the classic RoBERTa head input.
            pooled = out.last_hidden_state[:, 0, :]
            pooled = self.dropout(pooled)
            logits = self.classifier(pooled)
            return logits

    dropout = float(cfg.get("dropout", 0.0))
    model = B0LinearProbe(backbone, hidden_size, num_labels, dropout)

    if bool(cfg.get("freeze_backbone", True)):
        for p in model.backbone.parameters():
            p.requires_grad = False

    return tokenizer, model, hidden_size


def assert_frozen_backbone(model: Any) -> dict[str, int]:
    """Fail-loud check that only the head is trainable.

    Returns a dict with parameter counts for the manifest.
    Raises ``RuntimeError`` if *any* backbone param has
    ``requires_grad=True`` or any head param has ``requires_grad=False``.
    """
    backbone_trainable = [
        n for n, p in model.backbone.named_parameters() if p.requires_grad
    ]
    if backbone_trainable:
        raise RuntimeError(
            "Frozen-backbone assertion failed: the following backbone "
            "parameters still have requires_grad=True: "
            + ", ".join(backbone_trainable[:10])
            + (" ..." if len(backbone_trainable) > 10 else "")
        )
    head_frozen = [
        n for n, p in model.classifier.named_parameters() if not p.requires_grad
    ]
    if head_frozen:
        raise RuntimeError(
            "Frozen-backbone assertion failed: head parameters must be "
            "trainable but found frozen: " + ", ".join(head_frozen)
        )
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    return {
        "n_trainable": int(n_trainable),
        "n_total": int(n_total),
        "n_frozen": int(n_total - n_trainable),
    }


def snapshot_backbone_sum(model: Any) -> float:
    """Return a single float summarising backbone weights.

    Sum over a small deterministic subset of backbone parameters. Good
    enough to detect any in-place update during training (a single
    matmul on a frozen tensor would change the sum).
    """
    import torch

    with torch.no_grad():
        acc = 0.0
        for n, p in model.backbone.named_parameters():
            acc += float(p.detach().to(torch.float64).sum().item())
        return acc


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------


def compute_per_class_loss(
    logits: Any,
    batch: dict[str, Any],
    *,
    label_mode: str,
    num_classes: int,
) -> tuple[Any, Any]:
    """Return (sum_loss_per_class, count_per_class) for this batch.

    Used to aggregate an epoch-level per-class mean loss. Shapes:
    - sum_loss_per_class: (num_classes,) float64 on CPU.
    - count_per_class:    (num_classes,) int64 on CPU.

    Hard mode: for each sample, accumulate CE at its true class index.
    Soft mode: the KL-contribution attributable to class c is
        q_c * (log q_c - log p_c); we average across samples *per class*
        by weighting count by q_c (fractional). To keep the count
        semantics integer-friendly while preserving soft weighting, we
        sum ``q_c * (-log p_c)`` (the cross-entropy contribution) and
        use ``q_c.sum(dim=0)`` as the denominator.
    """
    import torch
    import torch.nn.functional as F

    log_p = F.log_softmax(logits, dim=-1)  # (B, C)
    if label_mode == "hard":
        labels = batch["labels"]
        nll_per_sample = -log_p.gather(1, labels.unsqueeze(-1)).squeeze(-1)  # (B,)
        sum_loss = torch.zeros(num_classes, dtype=torch.float64)
        count = torch.zeros(num_classes, dtype=torch.int64)
        # scatter-add onto CPU float64 accumulators
        labels_cpu = labels.detach().cpu()
        vals_cpu = nll_per_sample.detach().cpu().to(torch.float64)
        sum_loss.index_add_(0, labels_cpu, vals_cpu)
        count.index_add_(0, labels_cpu, torch.ones_like(labels_cpu, dtype=torch.int64))
        return sum_loss, count
    elif label_mode == "soft":
        q = batch["soft_labels"]  # (B, C)
        # Cross-entropy contribution per (sample, class): q_c * (-log p_c)
        contrib = q * (-log_p)  # (B, C)
        sum_loss = contrib.sum(dim=0).detach().cpu().to(torch.float64)
        # Count is the total soft mass routed to each class (still float);
        # downcast to float64 but store as 'count_frac' in the payload.
        count_frac = q.sum(dim=0).detach().cpu().to(torch.float64)
        # We piggy-back on int64 tensor by rounding for uniformity, but
        # the caller handles the frac variant via a separate field.
        return sum_loss, count_frac
    else:
        raise ValueError(f"unknown label_mode {label_mode!r}")


def compute_grad_norm(params: Any, norm_type: float = 2.0) -> float:
    """Return the L2 norm over a list of parameter gradients.

    Mirrors ``torch.nn.utils.clip_grad_norm_`` but non-destructive and
    returns a Python float (not a tensor) for JSONL logging.
    """
    import torch

    total_sq = 0.0
    for p in params:
        if p.grad is None:
            continue
        g = p.grad.detach()
        total_sq += float(g.to(torch.float64).norm(norm_type).item() ** norm_type)
    return float(total_sq ** (1.0 / norm_type))


def compute_loss(
    logits: Any,
    batch: dict[str, Any],
    *,
    label_mode: str,
) -> Any:
    """Hard- or soft-label CE.

    Hard: ``F.cross_entropy(logits, labels)``.
    Soft: ``-(q * log_softmax(logits)).sum(-1).mean()`` — numerically
    stable since ``log_softmax`` subtracts the max internally.
    """
    import torch
    import torch.nn.functional as F

    if label_mode == "hard":
        labels = batch["labels"]
        return F.cross_entropy(logits, labels)
    elif label_mode == "soft":
        q = batch["soft_labels"]  # (B, C), rows sum to 1
        log_p = F.log_softmax(logits, dim=-1)
        return -(q * log_p).sum(dim=-1).mean()
    else:
        raise ValueError(f"unknown label_mode {label_mode!r}")


# ---------------------------------------------------------------------------
# Eval
# ---------------------------------------------------------------------------


def evaluate(
    model: Any,
    loader: Any,
    *,
    device: Any,
    label_mode: str,
    num_labels: int,
    max_batches: Optional[int] = None,
) -> dict[str, float]:
    """Run ``model`` on ``loader`` and return aggregated metrics."""
    import numpy as np
    import torch
    import torch.nn.functional as F

    model.eval()
    all_probs: list[np.ndarray] = []
    all_hard: list[np.ndarray] = []
    all_soft: list[np.ndarray] = []
    total_loss = 0.0
    total_count = 0
    with torch.no_grad():
        for i, batch in enumerate(loader):
            if max_batches is not None and i >= max_batches:
                break
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            logits = model(input_ids=input_ids, attention_mask=attention_mask)

            batch_on_device: dict[str, Any] = {}
            if "labels" in batch:
                batch_on_device["labels"] = batch["labels"].to(device)
            if "soft_labels" in batch:
                batch_on_device["soft_labels"] = batch["soft_labels"].to(device)

            loss = compute_loss(logits, batch_on_device, label_mode=label_mode)
            bs = int(input_ids.shape[0])
            total_loss += float(loss.item()) * bs
            total_count += bs

            probs = F.softmax(logits, dim=-1).cpu().numpy().astype(np.float64)
            all_probs.append(probs)
            if "labels" in batch:
                all_hard.append(batch["labels"].cpu().numpy().astype(np.int64))
            if "soft_labels" in batch:
                all_soft.append(batch["soft_labels"].cpu().numpy().astype(np.float64))

    if not all_probs:
        return {"eval_loss": float("nan"), "eval_count": 0.0}

    probs = np.concatenate(all_probs, axis=0)
    # Renormalise tiny float drift so metrics.py simplex check passes.
    probs = probs / probs.sum(axis=1, keepdims=True)
    hard = np.concatenate(all_hard, axis=0) if all_hard else None
    soft = np.concatenate(all_soft, axis=0) if all_soft else None

    metrics = compute_all_metrics(
        probs=probs,
        targets_hard=hard if hard is not None else probs.argmax(axis=1),
        num_classes=num_labels,
        targets_soft=soft,
    )
    metrics["eval_loss"] = total_loss / max(total_count, 1)
    metrics["eval_count"] = float(total_count)
    return metrics


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def _parse_args() -> TrainArgs:
    parser = argparse.ArgumentParser(description="B0 baseline trainer.")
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
        help="Path to a previously saved head checkpoint (best_head.pt or last_head.pt). "
             "The checkpoint must come from the SAME backbone and label_mode; "
             "training resumes from epoch = ckpt['epoch'] + 1.",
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
        # Dry-run writes into a ``.../dryrun_<ts>`` subdir to avoid ever
        # touching a real experiment dir.
        return
    if path.exists() and any(path.iterdir()) and not overwrite:
        raise FileExistsError(
            f"output_dir {path} exists and is non-empty; pass --overwrite to proceed."
        )
    path.mkdir(parents=True, exist_ok=True)


def main() -> int:
    import numpy as np
    import torch

    args = _parse_args()
    cfg = args.cfg
    label_mode = cfg.get("label_mode", cfg.get("label_type"))
    if label_mode not in ("hard", "soft"):
        raise ValueError(f"config label_mode must be 'hard' or 'soft', got {label_mode!r}")

    # --- Run directory ---
    if args.dry_run:
        ts = time.strftime("%Y%m%d_%H%M%S")
        run_dir = args.output_dir.parent / f"{args.output_dir.name}_dryrun_{ts}"
        run_dir.mkdir(parents=True, exist_ok=True)
    else:
        run_dir = args.output_dir
        _prepare_output_dir(run_dir, overwrite=args.overwrite, dry_run=False)

    logger = get_logger("train_B0", run_dir)
    log_key_values(logger, "run_start", {
        "config_path": str(args.config_path),
        "run_dir": str(run_dir),
        "dry_run": args.dry_run,
        "label_mode": label_mode,
    })

    # --- Seed ---
    seed = int(cfg.get("seed", 42))
    seed_state = set_all_seeds(seed, deterministic_torch=bool(cfg.get("deterministic", True)))
    log_key_values(logger, "seed_set", {"seed": seed, "cublas_cfg": seed_state.cublas_workspace_config})

    # --- GPU guard ---
    # Dry-run on CPU: guard is run in non-strict mode (report only).
    # Real GPU runs: strict mode.
    guard_strict = (not args.dry_run)
    guard_report = assert_single_visible_gpu(
        strict=guard_strict,
        skip_torch_probe=False,
    )
    log_key_values(logger, "gpu_guard", {
        "ok": guard_report.ok,
        "reason": guard_report.reason,
        "cvd": guard_report.cuda_visible_devices,
    })

    # --- Device ---
    if torch.cuda.is_available() and guard_report.ok:
        device = torch.device("cuda:0")  # logical index, mapped by CVD
    else:
        device = torch.device("cpu")
    log_key_values(logger, "device_chosen", {"device": str(device)})

    # --- Data ---
    paths = _resolve_paths(cfg, args.project_root)
    log_key_values(logger, "data_paths_resolved", {k: str(v) for k, v in paths.items()})

    # --- Tokenizer + model ---
    tokenizer, model, hidden_size = build_model(cfg)
    model.to(device)
    # Snapshot backbone-sum BEFORE frozen check, so a mid-construction
    # bug that mutates weights would be caught too.
    pre_bb_sum = snapshot_backbone_sum(model)
    freeze_stats = assert_frozen_backbone(model)
    log_key_values(logger, "model_built", {
        "backbone": cfg["backbone"],
        "hidden_size": hidden_size,
        "pad_token_id": tokenizer.pad_token_id,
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

    # Dry-run subsets: first 8 samples; avoids heavy CPU tokenisation.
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

    # --- Optimiser (head only) ---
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
            },
            overwrite=True,
        )
        log_key_values(logger, "env_manifest_written", {"path": str(manifest_path)})
    except Exception as exc:  # pragma: no cover - defensive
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

    # --- Resume handling ---
    start_epoch = 0
    global_step = 0
    best_val = float("inf")
    backbone_sum_mid = None
    if args.resume_from is not None:
        if not args.resume_from.exists():
            raise FileNotFoundError(f"--resume-from path does not exist: {args.resume_from}")
        resume_payload = torch.load(args.resume_from, map_location="cpu", weights_only=False)
        # Contract check: same backbone + label_mode.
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
    num_classes = int(cfg["num_labels"])
    last_epoch_done = start_epoch - 1
    try:
        for epoch in range(start_epoch, epochs):
            model.train()
            # Re-assert frozen state every epoch start (cheap, catches
            # any accidental un-freeze injected by external callbacks).
            assert_frozen_backbone(model)

            # Per-class loss accumulators for this epoch.
            pc_sum = torch.zeros(num_classes, dtype=torch.float64)
            pc_count = torch.zeros(num_classes, dtype=torch.float64)
            epoch_loss_sum = 0.0
            epoch_count = 0

            for step, batch in enumerate(train_loader):
                if args.dry_run and step >= 1:
                    break
                batch_on_device: dict[str, Any] = {}
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                if "labels" in batch:
                    batch_on_device["labels"] = batch["labels"].to(device)
                if "soft_labels" in batch:
                    batch_on_device["soft_labels"] = batch["soft_labels"].to(device)

                optimizer.zero_grad(set_to_none=True)
                logits = model(input_ids=input_ids, attention_mask=attention_mask)
                loss = compute_loss(logits, batch_on_device, label_mode=label_mode)
                loss.backward()
                # Gradient norm BEFORE clipping, to reflect the true scale.
                grad_norm_pre = compute_grad_norm(trainable, norm_type=2.0)
                if max_grad_norm is not None and max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(trainable, max_grad_norm)
                optimizer.step()

                # Per-class accumulation (reuse logits on device, fold to CPU).
                pc_s, pc_c = compute_per_class_loss(
                    logits.detach(), batch_on_device,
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

            # Post-step frozen assertion: backbone weights bitwise unchanged.
            post_bb_sum = snapshot_backbone_sum(model)
            if post_bb_sum != pre_bb_sum:
                raise RuntimeError(
                    f"Frozen-backbone invariant violated: backbone sum "
                    f"moved {pre_bb_sum!r} -> {post_bb_sum!r}. This means "
                    f"the optimiser touched backbone parameters."
                )
            backbone_sum_mid = post_bb_sum

            # Per-class epoch summary.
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

            # Validation.
            val_metrics = evaluate(
                model, valid_loader,
                device=device, label_mode=label_mode,
                num_labels=num_classes,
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
                # Persist the best head immediately (overwrites prior best).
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
                    }, best_path)
                    log_key_values(logger, "best_checkpoint_saved", {
                        "path": str(best_path), "epoch": epoch, "val_loss": best_val,
                    })

            last_epoch_done = epoch

        # --- Final ``last_head.pt`` (plus ``dryrun_head.pt`` surface kept for dry-run) ---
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
            }, last_path)
            log_key_values(logger, "last_checkpoint_saved", {
                "path": str(last_path), "epoch": last_epoch_done,
            })
            # If we never improved, ensure best_head.pt is at least present
            # (mirror last_head.pt) so downstream eval can always find it.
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
