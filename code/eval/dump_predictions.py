"""dump_predictions.py - Re-run inference for a trained checkpoint and dump
member-level probability predictions plus uncertainty arrays so that the
downstream C2 (JSD), C3 (per-emotion ρ), and C5 (selective prediction)
analyses can run without depending on training-time logs.

Released alongside the paper "Uncertainty Decomposition via Cyclical SG-MCMC and Soft-label Learning for Subjective NLP" (arXiv:2605.24773).

Why a separate script
---------------------
``train_*`` modules already implement the per-method evaluation but they
log only the *aggregated* metrics. For C2/C3/C5 we need the per-sample,
per-member array surface so that:
- aleatoric / epistemic uncertainty can be recomputed offline,
- per-category mean uncertainty can be aligned with
  ``data/processed/per_emotion_disagreement.csv`` for the 28-vector
  Spearman ρ judgement,
- JSD(p_predicted || p_human_soft) can be computed on the already-loaded
  predictions without re-running the model.

The script supports four method families and routes via ``--method``:

- ``B0``: frozen RoBERTa + single linear head
  (single-head deterministic; ``M=1``).
- ``B1``: frozen RoBERTa + dropout + single head
  (MC-Dropout with ``T = mc_samples`` stochastic forwards).
- ``B2``: frozen RoBERTa + Deep Ensemble of M heads (``M = ensemble_size``).
- ``proposed`` / ``proposed_tuned``: cSG-MCMC chain over a single linear
  head with ``M = num_samples`` posterior samples.

Inputs
------
- ``--config`` : YAML config used during training.
- ``--checkpoint`` : path to ``best_head.pt`` (B0/B1) /
  ``best_ensemble.pt`` (B2) / ``best_mcmc.pt`` (proposed*).
- ``--split`` : ``valid`` or ``test`` (default ``valid``).
- ``--output-dir`` : where to write the dump artefacts.
- Optional ``--mc-samples`` (B1 only override; default reads from cfg).
- Optional ``--max-batches`` for smoke checks.

Outputs (saved under ``--output-dir``):

- ``member_probs.npz`` : compressed npz with key ``probs`` of shape
  ``(M, N, C)`` plus ``method``, ``label_mode``, ``num_classes``,
  ``split``, ``checkpoint`` for traceability.
- ``predictions.npz``  : compressed npz with the per-sample mean p_bar,
  hard targets, soft targets (if available), per-sample total /
  aleatoric / epistemic entropy arrays.
- ``uncertainty.json`` : aggregated scalars (mean total, mean aleatoric,
  mean epistemic, mean epistemic share, M, N, num_classes) for quick
  inspection.

The script never writes into ``data/raw/`` and never touches existing
training artefacts. Output dir defaults to
``<run_dir>/predictions_<split>/`` if not overridden.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Optional

# Project-root bootstrapping (mirrors evaluate.py).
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
from python.utils.gpu_guard import assert_single_visible_gpu  # noqa: E402
from python.utils.logger import get_logger, log_key_values  # noqa: E402
from python.utils.seed_utils import seed_worker, set_all_seeds  # noqa: E402


# ---------------------------------------------------------------------------
# IO helpers
# ---------------------------------------------------------------------------


def _load_yaml(path: Path) -> dict[str, Any]:
    import yaml

    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise ValueError(f"config at {path} is not a dict")
    return cfg


def _resolve_split_path(cfg: dict[str, Any], project_root: Path, split: str) -> Path:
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
# Member-prob extraction per method
# ---------------------------------------------------------------------------


def _entropy(p):  # type: (Any) -> Any
    """Predictive entropy along the last axis. Accepts (..., C)."""
    import numpy as np

    pc = np.clip(p, 1e-12, 1.0)
    return -np.sum(pc * np.log(pc), axis=-1)


def _decompose(member_probs):  # type: (Any) -> tuple[Any, Any, Any, Any]
    """Compute mean predictive distribution and uncertainty arrays.

    Inputs
    ------
    member_probs : (M, N, C) float64

    Returns
    -------
    mean_p     : (N, C)
    total      : (N,)         H[p_bar]
    aleatoric  : (N,)         E_m H[p_m]
    epistemic  : (N,)         max(total - aleatoric, 0)
    """
    import numpy as np

    if member_probs.ndim != 3:
        raise ValueError(f"expected (M, N, C), got shape {member_probs.shape}")
    M = int(member_probs.shape[0])
    mean_p = member_probs.mean(axis=0)  # (N, C)
    # Renormalise to remove tiny float drift.
    mean_p = mean_p / np.clip(mean_p.sum(axis=1, keepdims=True), 1e-12, None)
    total = _entropy(mean_p)            # (N,)
    if M == 1:
        # Aleatoric and epistemic are degenerate for a single member;
        # we report aleatoric == total and epistemic == 0 for B0 by
        # definition (no spread between members).
        aleatoric = total.copy()
        epistemic = np.zeros_like(total)
    else:
        member_entropies = np.stack(
            [_entropy(member_probs[m]) for m in range(M)], axis=0
        )                                # (M, N)
        aleatoric = member_entropies.mean(axis=0)
        epistemic = np.maximum(total - aleatoric, 0.0)
    return mean_p, total, aleatoric, epistemic


def _build_loader(cfg: dict[str, Any], project_root: Path, split: str,
                  tokenizer: Any, device: Any, seed: int) -> Any:
    import torch

    label_mode = cfg.get("label_mode", cfg.get("label_type"))
    if label_mode not in ("hard", "soft"):
        raise ValueError(f"label_mode must be hard|soft, got {label_mode!r}")

    parquet_path = _resolve_split_path(cfg, project_root, split)
    max_length = int(cfg.get("max_length", 128))
    batch_size = int(cfg.get("batch_size", 32))
    num_workers = int(cfg.get("num_workers", 0))

    # Always load both hard and soft fields if present in the parquet so
    # downstream JSD / hard accuracy can both be computed offline.
    # The dataset class keys off label_mode, so we build it twice if soft
    # is also available. For simplicity here, build with the configured
    # label_mode and let the parquet carry the other field if present
    # (GoEmotionsDataset already reads both columns when available).
    ds = GoEmotionsDataset(
        parquet_path, tokenizer, label_mode=label_mode, max_length=max_length
    )
    dl_cfg = DataLoaderConfig(
        batch_size=batch_size,
        max_length=max_length,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        shuffle_train=False,
    )
    gen = torch.Generator()
    gen.manual_seed(seed)
    loader = build_dataloader(
        ds, dl_cfg, pad_token_id=int(tokenizer.pad_token_id or 1),
        is_train=False, generator=gen, worker_init_fn=seed_worker,
    )
    return loader, label_mode


# --- B0 / B1 / B2 / proposed dump variants ---------------------------------


def _dump_b0(cfg: dict[str, Any], ckpt_path: Path, project_root: Path,
             split: str, device: Any, seed: int, max_batches: Optional[int]):
    """B0: deterministic, M=1."""
    import numpy as np
    import torch
    import torch.nn.functional as F
    from python.train.train_B0 import build_model, assert_frozen_backbone

    tokenizer, model, _ = build_model(cfg)
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if "classifier_state" not in payload:
        raise KeyError(f"ckpt {ckpt_path} missing 'classifier_state'")
    model.classifier.load_state_dict(payload["classifier_state"], strict=True)
    assert_frozen_backbone(model)
    model.to(device)
    model.eval()

    loader, label_mode = _build_loader(cfg, project_root, split, tokenizer,
                                       device, seed)
    num_classes = int(cfg["num_labels"])
    all_probs: list = []
    all_hard: list = []
    all_soft: list = []

    with torch.no_grad():
        for i, batch in enumerate(loader):
            if max_batches is not None and i >= max_batches:
                break
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            logits = model(input_ids=input_ids, attention_mask=attention_mask)
            probs = F.softmax(logits, dim=-1).cpu().numpy().astype(np.float64)
            all_probs.append(probs)
            if "labels" in batch:
                all_hard.append(batch["labels"].cpu().numpy().astype(np.int64))
            if "soft_labels" in batch:
                all_soft.append(batch["soft_labels"].cpu().numpy().astype(np.float64))

    mean_p = np.concatenate(all_probs, axis=0)
    member_probs = mean_p[None, :, :]  # (1, N, C)
    hard = np.concatenate(all_hard, axis=0) if all_hard else None
    soft = np.concatenate(all_soft, axis=0) if all_soft else None
    return member_probs, hard, soft, label_mode, num_classes


def _dump_b1(cfg: dict[str, Any], ckpt_path: Path, project_root: Path,
             split: str, device: Any, seed: int, max_batches: Optional[int],
             mc_samples_override: Optional[int]):
    """B1: MC-Dropout, M = mc_samples."""
    import numpy as np
    import torch
    import torch.nn.functional as F
    from python.train.train_B1 import build_model, enable_mc_dropout

    tokenizer, model, _ = build_model(cfg)
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if "classifier_state" not in payload:
        raise KeyError(f"ckpt {ckpt_path} missing 'classifier_state'")
    model.classifier.load_state_dict(payload["classifier_state"], strict=True)
    model.to(device)

    loader, label_mode = _build_loader(cfg, project_root, split, tokenizer,
                                       device, seed)
    num_classes = int(cfg["num_labels"])

    mc_samples = int(mc_samples_override or cfg.get("mc_samples", 30))
    if mc_samples < 1:
        raise ValueError(f"mc_samples must be >= 1, got {mc_samples}")

    enable_mc_dropout(model)
    all_member_probs: list = []
    all_hard: list = []
    all_soft: list = []
    with torch.no_grad():
        for i, batch in enumerate(loader):
            if max_batches is not None and i >= max_batches:
                break
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            B = int(input_ids.shape[0])
            batch_probs = np.zeros((mc_samples, B, num_classes), dtype=np.float64)
            for t in range(mc_samples):
                logits = model(input_ids=input_ids, attention_mask=attention_mask)
                batch_probs[t] = F.softmax(logits, dim=-1).cpu().numpy().astype(np.float64)
            all_member_probs.append(batch_probs)
            if "labels" in batch:
                all_hard.append(batch["labels"].cpu().numpy().astype(np.int64))
            if "soft_labels" in batch:
                all_soft.append(batch["soft_labels"].cpu().numpy().astype(np.float64))

    member_probs = np.concatenate(all_member_probs, axis=1)  # (T, N, C)
    hard = np.concatenate(all_hard, axis=0) if all_hard else None
    soft = np.concatenate(all_soft, axis=0) if all_soft else None
    return member_probs, hard, soft, label_mode, num_classes


def _dump_b2(cfg: dict[str, Any], ckpt_path: Path, project_root: Path,
             split: str, device: Any, seed: int, max_batches: Optional[int]):
    """B2: Deep Ensemble, M = ensemble_size."""
    import numpy as np
    import torch
    import torch.nn.functional as F
    from python.train.train_B2 import build_model

    tokenizer, model, _ = build_model(cfg)
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    states = payload.get("classifiers_state")
    if states is None:
        raise KeyError(f"ckpt {ckpt_path} missing 'classifiers_state'")
    if len(states) != len(model.classifiers):
        raise RuntimeError(
            f"ensemble size mismatch: ckpt has {len(states)} heads, "
            f"model has {len(model.classifiers)}"
        )
    for m, st in enumerate(states):
        model.classifiers[m].load_state_dict(st, strict=True)
    model.to(device)
    model.eval()

    loader, label_mode = _build_loader(cfg, project_root, split, tokenizer,
                                       device, seed)
    num_classes = int(cfg["num_labels"])
    ensemble_size = len(model.classifiers)

    all_member_probs: list = []
    all_hard: list = []
    all_soft: list = []
    with torch.no_grad():
        for i, batch in enumerate(loader):
            if max_batches is not None and i >= max_batches:
                break
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            pooled = model.forward_backbone(input_ids, attention_mask)
            B = int(input_ids.shape[0])
            batch_probs = np.zeros(
                (ensemble_size, B, num_classes), dtype=np.float64
            )
            for m in range(ensemble_size):
                logits = model.forward_member(pooled, m)
                batch_probs[m] = (
                    F.softmax(logits, dim=-1).cpu().numpy().astype(np.float64)
                )
            all_member_probs.append(batch_probs)
            if "labels" in batch:
                all_hard.append(batch["labels"].cpu().numpy().astype(np.int64))
            if "soft_labels" in batch:
                all_soft.append(batch["soft_labels"].cpu().numpy().astype(np.float64))

    member_probs = np.concatenate(all_member_probs, axis=1)  # (M, N, C)
    hard = np.concatenate(all_hard, axis=0) if all_hard else None
    soft = np.concatenate(all_soft, axis=0) if all_soft else None
    return member_probs, hard, soft, label_mode, num_classes


def _dump_proposed(cfg: dict[str, Any], ckpt_path: Path, project_root: Path,
                   split: str, device: Any, seed: int, max_batches: Optional[int]):
    """Proposed cSG-MCMC: M = num_samples in the saved chain."""
    import numpy as np
    import torch
    import torch.nn.functional as F
    from python.train.train_proposed import build_model

    tokenizer, model, _ = build_model(cfg)
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    samples = payload.get("samples")
    if samples is None or len(samples) < 1:
        raise KeyError(f"ckpt {ckpt_path} missing 'samples' or empty")
    M = len(samples)
    model.to(device)

    loader, label_mode = _build_loader(cfg, project_root, split, tokenizer,
                                       device, seed)
    num_classes = int(cfg["num_labels"])

    # Cache final classifier state to restore after eval.
    final_state = {k: v.detach().clone() for k, v in model.classifier.state_dict().items()}

    all_member_probs: list = []
    all_hard: list = []
    all_soft: list = []
    model.eval()
    with torch.no_grad():
        for i, batch in enumerate(loader):
            if max_batches is not None and i >= max_batches:
                break
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            pooled = model.forward_backbone(input_ids, attention_mask)
            B = int(input_ids.shape[0])
            batch_probs = np.zeros((M, B, num_classes), dtype=np.float64)
            for m, sample in enumerate(samples):
                model.classifier.load_state_dict(sample)
                logits = model.classifier(pooled)
                batch_probs[m] = (
                    F.softmax(logits, dim=-1).cpu().numpy().astype(np.float64)
                )
            all_member_probs.append(batch_probs)
            if "labels" in batch:
                all_hard.append(batch["labels"].cpu().numpy().astype(np.int64))
            if "soft_labels" in batch:
                all_soft.append(batch["soft_labels"].cpu().numpy().astype(np.float64))

    # Restore final state.
    model.classifier.load_state_dict(final_state)

    member_probs = np.concatenate(all_member_probs, axis=1)  # (M, N, C)
    hard = np.concatenate(all_hard, axis=0) if all_hard else None
    soft = np.concatenate(all_soft, axis=0) if all_soft else None
    return member_probs, hard, soft, label_mode, num_classes


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Dump per-member predictions for a trained checkpoint."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--method",
        choices=["B0", "B1", "B2", "proposed"],
        required=True,
        help="Method family. proposed_tuned uses --method proposed.",
    )
    parser.add_argument(
        "--split",
        choices=["valid", "test", "train"],
        default="valid",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=_PROJECT_ROOT,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Where to write member_probs.npz / predictions.npz / uncertainty.json. "
             "Defaults to <run_dir>/predictions_<split>/ where run_dir = checkpoint.parent.",
    )
    parser.add_argument(
        "--max-batches",
        type=int,
        default=None,
        help="Optional smoke-test cap on number of batches (default: full split).",
    )
    parser.add_argument(
        "--mc-samples",
        type=int,
        default=None,
        help="Override mc_samples for B1 (default reads from config).",
    )
    parser.add_argument(
        "--strict-gpu",
        action="store_true",
        help="Fail if the GPU guard does not pass (use on GPU hosts).",
    )
    return parser.parse_args()


def main() -> int:
    import numpy as np
    import torch

    args = _parse_args()
    cfg = _load_yaml(args.config)

    seed = int(cfg.get("seed", 42))
    set_all_seeds(seed, deterministic_torch=bool(cfg.get("deterministic", True)))

    guard_report = assert_single_visible_gpu(
        strict=args.strict_gpu,
        skip_torch_probe=False,
    )
    if torch.cuda.is_available() and guard_report.ok:
        device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")

    out_dir = args.output_dir
    if out_dir is None:
        out_dir = args.checkpoint.parent / f"predictions_{args.split}"
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    logger = get_logger("dump_predictions", out_dir)
    log_key_values(logger, "dump_start", {
        "config": str(args.config),
        "checkpoint": str(args.checkpoint),
        "method": args.method,
        "split": args.split,
        "device": str(device),
        "out_dir": str(out_dir),
    })

    t0 = time.time()
    if args.method == "B0":
        member_probs, hard, soft, label_mode, num_classes = _dump_b0(
            cfg, args.checkpoint, args.project_root, args.split, device, seed,
            args.max_batches,
        )
    elif args.method == "B1":
        member_probs, hard, soft, label_mode, num_classes = _dump_b1(
            cfg, args.checkpoint, args.project_root, args.split, device, seed,
            args.max_batches, args.mc_samples,
        )
    elif args.method == "B2":
        member_probs, hard, soft, label_mode, num_classes = _dump_b2(
            cfg, args.checkpoint, args.project_root, args.split, device, seed,
            args.max_batches,
        )
    elif args.method == "proposed":
        member_probs, hard, soft, label_mode, num_classes = _dump_proposed(
            cfg, args.checkpoint, args.project_root, args.split, device, seed,
            args.max_batches,
        )
    else:
        raise ValueError(f"unknown method {args.method!r}")
    elapsed = time.time() - t0

    M, N, C = member_probs.shape
    if C != num_classes:
        raise RuntimeError(
            f"member_probs shape mismatch: C={C} vs num_classes={num_classes}"
        )

    mean_p, total, aleatoric, epistemic = _decompose(member_probs)

    member_path = out_dir / "member_probs.npz"
    pred_path = out_dir / "predictions.npz"
    unc_path = out_dir / "uncertainty.json"

    np.savez_compressed(
        member_path,
        probs=member_probs.astype(np.float32),
        method=np.array([args.method]),
        label_mode=np.array([label_mode]),
        num_classes=np.array([num_classes], dtype=np.int64),
        split=np.array([args.split]),
        checkpoint=np.array([str(args.checkpoint)]),
    )

    pred_payload: dict[str, Any] = {
        "mean_p": mean_p.astype(np.float64),
        "total_entropy": total.astype(np.float64),
        "aleatoric": aleatoric.astype(np.float64),
        "epistemic": epistemic.astype(np.float64),
    }
    if hard is not None:
        pred_payload["hard"] = hard.astype(np.int64)
    if soft is not None:
        pred_payload["soft"] = soft.astype(np.float64)
    np.savez_compressed(pred_path, **pred_payload)

    total_safe = float(np.clip(total, 1e-12, None).mean())
    unc_summary: dict[str, Any] = {
        "method": args.method,
        "label_mode": label_mode,
        "split": args.split,
        "checkpoint": str(args.checkpoint),
        "config": str(args.config),
        "num_samples": int(N),
        "num_members": int(M),
        "num_classes": int(num_classes),
        "elapsed_seconds": float(elapsed),
        "mean_total_entropy": float(total.mean()),
        "mean_aleatoric": float(aleatoric.mean()),
        "mean_epistemic": float(epistemic.mean()),
        # Average epistemic share, clipping the denominator to avoid /0.
        "mean_epistemic_share": float(
            (epistemic / np.clip(total, 1e-12, None)).mean()
        ),
        "_total_clipped_mean": total_safe,
    }
    with open(unc_path, "w", encoding="utf-8") as fh:
        json.dump(unc_summary, fh, ensure_ascii=False, indent=2)

    log_key_values(logger, "dump_done", {
        "member_path": str(member_path),
        "pred_path": str(pred_path),
        "unc_path": str(unc_path),
        "shape_M_N_C": [int(M), int(N), int(C)],
        "mean_total": unc_summary["mean_total_entropy"],
        "mean_aleatoric": unc_summary["mean_aleatoric"],
        "mean_epistemic": unc_summary["mean_epistemic"],
        "mean_epistemic_share": unc_summary["mean_epistemic_share"],
        "elapsed_seconds": elapsed,
    })
    print(json.dumps(unc_summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
