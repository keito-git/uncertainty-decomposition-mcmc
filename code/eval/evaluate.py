"""
evaluate.py - Standalone evaluation script for B0 baseline checkpoints.

Released alongside the paper "Uncertainty Decomposition via Cyclical SG-MCMC and Soft-label Learning for Subjective NLP" (arXiv:2605.24773).

Purpose
-------
Evaluate a trained B0 baseline (frozen RoBERTa + linear head) on the
P1-1 GoEmotions test set (or any configured split) and emit a JSON
result bundle. This is the D4-prefacing companion to ``train_B0.py``:

- Loads ``best_head.pt`` (or an arbitrary checkpoint path).
- Re-instantiates the tokenizer + frozen backbone from the backbone_id
  recorded in the checkpoint (no mutation of training config).
- Re-asserts the frozen-backbone invariant at load time (fail-loud if a
  checkpoint somehow trains backbone params).
- Runs the full metric bundle from ``python.eval.metrics.compute_all_metrics``.
- Writes a JSON report under ``<run_dir>/eval_<split>.json`` (never
  overwrites ``env_manifest.json`` or training logs).

Design contract
---------------
- Never touches ``data/raw/``.
- Never overwrites ``data/processed/``.
- Never deletes or modifies training-time artefacts. Emits a new JSON
  file per invocation, keyed by split + UTC timestamp.
- Dry-run mode (``--max-batches 1``) supported for CPU smoke tests.

CLI
---
    python -m python.eval.evaluate \
        --config python/configs/B0.yaml \
        --checkpoint outputs/B0_hard_v0/best_head.pt \
        --split test

    # Soft-label variant; split defaults to "test".
    python -m python.eval.evaluate \
        --config python/configs/B0_soft.yaml \
        --checkpoint outputs/B0_soft_v0/best_head.pt
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Optional

# Project-root bootstrapping matching train_B0.py.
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
    build_model,
    snapshot_backbone_sum,
)
from python.utils.gpu_guard import assert_single_visible_gpu  # noqa: E402
from python.utils.logger import get_logger, log_key_values  # noqa: E402


# ---------------------------------------------------------------------------
# Config + IO
# ---------------------------------------------------------------------------


def _load_yaml(path: Path) -> dict[str, Any]:
    import yaml

    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise ValueError(f"config at {path} is not a dict")
    return cfg


def _resolve_split_path(cfg: dict[str, Any], project_root: Path, split: str) -> Path:
    """Resolve the split key against cfg['data_paths']."""
    if split not in cfg["data_paths"]:
        raise KeyError(
            f"split={split!r} not in cfg['data_paths'] "
            f"(available: {sorted(cfg['data_paths'].keys())})"
        )
    p = (project_root / cfg["data_paths"][split]).resolve()
    if not p.exists():
        raise FileNotFoundError(f"{split} parquet does not exist: {p}")
    return p


# ---------------------------------------------------------------------------
# Checkpoint handling
# ---------------------------------------------------------------------------


def _load_head_checkpoint(model: Any, ckpt_path: Path) -> dict[str, Any]:
    """Load the linear head weights into ``model.classifier``.

    Returns the checkpoint metadata dict (without the state tensors) for
    the manifest.
    """
    import torch

    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if "classifier_state" not in payload:
        raise KeyError(
            f"checkpoint {ckpt_path} has no 'classifier_state' key; "
            f"keys={list(payload.keys())}"
        )
    missing, unexpected = model.classifier.load_state_dict(
        payload["classifier_state"], strict=True
    )
    # ``load_state_dict(..., strict=True)`` returns empty lists on success;
    # we still sanity-check in case a future PyTorch changes the surface.
    if missing or unexpected:
        raise RuntimeError(
            f"classifier load mismatch: missing={missing}, unexpected={unexpected}"
        )
    meta = {k: v for k, v in payload.items() if k != "classifier_state"}
    return meta


# ---------------------------------------------------------------------------
# Eval loop
# ---------------------------------------------------------------------------


def run_evaluation(
    model: Any,
    loader: Any,
    *,
    device: Any,
    label_mode: str,
    num_labels: int,
    max_batches: Optional[int] = None,
) -> dict[str, float]:
    """Full-pass evaluation. Mirrors ``train_B0.evaluate`` but standalone
    so that the module can be imported without triggering training-time
    imports unnecessarily.
    """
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

            # Loss on device for numeric fidelity.
            if label_mode == "hard" and "labels" in batch:
                labels = batch["labels"].to(device)
                loss = F.cross_entropy(logits, labels)
            elif label_mode == "soft" and "soft_labels" in batch:
                q = batch["soft_labels"].to(device)
                log_p = F.log_softmax(logits, dim=-1)
                loss = -(q * log_p).sum(dim=-1).mean()
            else:
                loss = torch.tensor(float("nan"))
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
    # Re-normalise tiny float drift so metrics.py simplex check passes.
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


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="B0 baseline evaluator.")
    parser.add_argument("--config", type=Path, required=True, help="YAML config used for training.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to the trained linear-head checkpoint (best_head.pt).",
    )
    parser.add_argument(
        "--project-root", type=Path, default=_PROJECT_ROOT,
        help="Project root (default: inferred from this file).",
    )
    parser.add_argument(
        "--split", type=str, default="test", choices=("train", "valid", "test"),
        help="Split to evaluate on (default: test).",
    )
    parser.add_argument(
        "--output-path", type=Path, default=None,
        help="Explicit JSON output path. Defaults to "
             "<checkpoint_parent>/eval_<split>_<UTC>.json.",
    )
    parser.add_argument(
        "--max-batches", type=int, default=None,
        help="Cap number of eval batches (CPU dry-run).",
    )
    parser.add_argument(
        "--batch-size", type=int, default=None,
        help="Override eval batch size (defaults to cfg['batch_size']).",
    )
    return parser.parse_args()


def main() -> int:
    import numpy as np
    import torch

    args = _parse_args()
    cfg = _load_yaml(args.config)
    label_mode = cfg.get("label_mode", cfg.get("label_type"))
    if label_mode not in ("hard", "soft"):
        raise ValueError(f"config label_mode must be 'hard' or 'soft', got {label_mode!r}")

    ckpt_path = args.checkpoint.resolve()
    if not ckpt_path.exists():
        raise FileNotFoundError(f"checkpoint not found: {ckpt_path}")
    out_dir = ckpt_path.parent
    ts = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    out_path = args.output_path.resolve() if args.output_path else (
        out_dir / f"eval_{args.split}_{ts}.json"
    )
    if out_path.exists():
        raise FileExistsError(
            f"refusing to overwrite existing eval result {out_path}; "
            f"pass a different --output-path"
        )

    logger = get_logger("evaluate_B0", out_dir)
    log_key_values(logger, "eval_start", {
        "config_path": str(args.config.resolve()),
        "checkpoint": str(ckpt_path),
        "split": args.split,
        "output_path": str(out_path),
    })

    # On laptops / CI we run with strict=False so torch-CPU smoke tests
    # still work; on the cluster CUDA_VISIBLE_DEVICES=2 must be exported
    # by the caller and the guard hard-fails otherwise.
    guard_strict = bool(torch.cuda.is_available())
    guard_report = assert_single_visible_gpu(
        strict=guard_strict, skip_torch_probe=False,
    )
    log_key_values(logger, "gpu_guard", {
        "ok": guard_report.ok,
        "reason": guard_report.reason,
        "physical_index": guard_report.physical_index,
        "physical_uuid": guard_report.physical_uuid,
    })

    # --- Device ---
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    log_key_values(logger, "device_chosen", {"device": str(device)})

    # --- Build model (frozen backbone) ---
    tokenizer, model, hidden_size = build_model(cfg)
    model.to(device)
    pre_bb_sum = snapshot_backbone_sum(model)
    freeze_stats = assert_frozen_backbone(model)
    log_key_values(logger, "model_built", {
        "backbone": cfg["backbone"],
        "hidden_size": hidden_size,
        "backbone_sum_initial": pre_bb_sum,
        **freeze_stats,
    })

    # --- Load head checkpoint ---
    ckpt_meta = _load_head_checkpoint(model, ckpt_path)
    log_key_values(logger, "checkpoint_loaded", {
        k: (v if isinstance(v, (str, int, float, bool)) else repr(v))
        for k, v in ckpt_meta.items()
    })

    # --- Re-assert frozen state after loading ---
    post_load_sum = snapshot_backbone_sum(model)
    if post_load_sum != pre_bb_sum:
        raise RuntimeError(
            f"Frozen-backbone invariant violated at checkpoint load: "
            f"backbone sum moved {pre_bb_sum!r} -> {post_load_sum!r}."
        )
    assert_frozen_backbone(model)

    # --- Build dataloader ---
    split_path = _resolve_split_path(cfg, args.project_root, args.split)
    ds = GoEmotionsDataset(
        split_path, tokenizer,
        label_mode=label_mode,
        max_length=int(cfg.get("max_length", 128)),
    )
    batch_size = int(args.batch_size or cfg.get("batch_size", 32))
    dl_cfg = DataLoaderConfig(
        batch_size=batch_size,
        max_length=int(cfg.get("max_length", 128)),
        num_workers=int(cfg.get("num_workers", 0)),
        pin_memory=(device.type == "cuda"),
        shuffle_train=False,
    )
    loader = build_dataloader(
        ds, dl_cfg,
        pad_token_id=int(tokenizer.pad_token_id or 1),
        is_train=False,
    )
    log_key_values(logger, "data_ready", {
        "split_path": str(split_path),
        "num_rows": len(ds),
        "batch_size": batch_size,
    })

    # --- Run eval ---
    metrics = run_evaluation(
        model, loader,
        device=device,
        label_mode=label_mode,
        num_labels=int(cfg["num_labels"]),
        max_batches=args.max_batches,
    )

    # --- Final re-assertion of frozen invariant (belt-and-suspenders) ---
    end_bb_sum = snapshot_backbone_sum(model)
    if end_bb_sum != pre_bb_sum:
        raise RuntimeError(
            f"Frozen-backbone invariant violated during evaluation: "
            f"backbone sum moved {pre_bb_sum!r} -> {end_bb_sum!r}."
        )

    # --- Emit JSON ---
    payload = {
        "schema_version": "evaluate_B0/1.0",
        "config_path": str(args.config.resolve()),
        "checkpoint": str(ckpt_path),
        "split": args.split,
        "split_path": str(split_path),
        "num_rows": len(ds),
        "batch_size": batch_size,
        "label_mode": label_mode,
        "backbone": cfg["backbone"],
        "device": str(device),
        "metrics": metrics,
        "checkpoint_meta": {
            k: (v if isinstance(v, (str, int, float, bool, type(None))) else repr(v))
            for k, v in ckpt_meta.items()
        },
        "freeze_stats": freeze_stats,
        "backbone_sum_initial": pre_bb_sum,
        "backbone_sum_final": end_bb_sum,
        "timestamp_utc": ts,
    }
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2, sort_keys=True)
    log_key_values(logger, "eval_done", {
        "output_path": str(out_path),
        "metric_keys": sorted(metrics.keys()),
    })

    # Also echo a compact summary to stdout for CI-style consumers.
    print(json.dumps({
        "split": args.split,
        "num_rows": len(ds),
        "metrics": metrics,
        "output_path": str(out_path),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
