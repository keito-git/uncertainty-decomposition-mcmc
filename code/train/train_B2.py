"""
train_B2.py - B2 Deep Ensemble trainer (frozen RoBERTa + M linear heads).

Released alongside the paper "Uncertainty Decomposition via Cyclical SG-MCMC and Soft-label Learning for Subjective NLP" (arXiv:2605.24773).

Purpose
-------
Train the B2 Deep Ensemble baseline:
- Backbone : RoBERTa-base, ALL parameters frozen (same as B0/B1).
- Heads    : ``ensemble_size`` (default M=5) independently initialised
             ``nn.Linear`` classifiers over ``<s>`` (first-token hidden).
- Loss     : hard- or soft-label CE depending on ``label_mode``. Each
             head is trained with its own optimiser and child seed.
- Eval     : Average softmax predictions across all M heads to form the
             predictive posterior. Also reports the predictive entropy
             (total uncertainty), expected entropy per member (aleatoric
             component), and mutual information
             MI = H[mean_p] - E_m[H[p_m]] (epistemic component).

Why a separate script
---------------------
- B0 trains a single linear head; B1 swaps in one MC-Dropout layer. B2
  instead trains M parallel heads from different child seeds derived
  from the config seed (``base_seed + member_id``). This keeps each
  member fully deterministic and their outputs comparable, but the
  union represents an ensemble over the head weight posterior.
- We share the frozen backbone forward between heads for efficiency:
  every batch is fed through the backbone ONCE and the pooled
  ``<s>``-token hidden state is distributed to all M classifiers.

Symmetry with B0/B1
-------------------
- Same seed / manifest / GPU guard machinery.
- Same frozen-backbone invariants (weights bitwise unchanged).
- Same hard/soft label CE implementation (re-uses ``compute_loss``
  from ``train_B0`` to prevent semantic drift).
- Same CLI surface: ``--config``, ``--dry-run``, ``--overwrite``,
  ``--resume-from``.

CLI
---
    python -m python.train.train_B2 --config python/configs/B2.yaml --dry-run
    python -m python.train.train_B2 --config python/configs/B2_soft.yaml --dry-run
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
# Seed derivation
# ---------------------------------------------------------------------------


def derive_member_seed(base_seed: int, member_id: int) -> int:
    """Deterministically derive a per-member child seed.

    The formula is intentionally simple (``base + member_id``) so that
    audit logs and reviewers can reconstruct any member's initialisation
    state from the config file alone. We still keep the result within
    NumPy's MT19937 range via modulo.
    """
    if member_id < 0:
        raise ValueError(f"member_id must be >= 0, got {member_id}")
    if base_seed < 0:
        raise ValueError(f"base_seed must be >= 0, got {base_seed}")
    return int((base_seed + member_id) % (2**32))


# ---------------------------------------------------------------------------
# Model - B2 Deep Ensemble head
# ---------------------------------------------------------------------------


def build_model(cfg: dict[str, Any]) -> tuple[Any, Any, int]:
    """Instantiate (tokenizer, model, hidden_size) for B2.

    The head is a list of ``ensemble_size`` independent ``nn.Linear``
    layers. Each linear is initialised with its own child seed.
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
    ensemble_size = int(cfg.get("ensemble_size", 5))
    if ensemble_size < 2:
        raise ValueError(
            f"ensemble_size must be >= 2 for a Deep Ensemble, got {ensemble_size}"
        )
    base_seed = int(cfg.get("seed", 42))
    dropout_p = float(cfg.get("dropout", 0.0))

    class B2DeepEnsemble(nn.Module):
        """Frozen backbone + M independently initialised linear heads.

        The backbone is shared (we only need one forward pass). The
        ``classifiers`` attribute is exposed as an ``nn.ModuleList`` to
        mirror the naming convention used by B0 (``classifier``) so that
        ``assert_frozen_backbone`` can walk the head params generically
        via ``named_parameters`` if needed.
        """

        def __init__(
            self,
            backbone: nn.Module,
            hidden: int,
            num_labels: int,
            ensemble_size: int,
            base_seed: int,
            dropout_p: float,
        ) -> None:
            super().__init__()
            self.backbone = backbone
            self.dropout = (
                nn.Dropout(dropout_p) if dropout_p > 0.0 else nn.Identity()
            )
            # Build each head under a deterministic per-member seed so
            # that running the script twice yields the exact same weight
            # tensors across all members.
            heads: list[nn.Module] = []
            for m in range(ensemble_size):
                member_seed = derive_member_seed(base_seed, m)
                gen = torch.Generator()
                gen.manual_seed(member_seed)
                lin = nn.Linear(hidden, num_labels)
                with torch.no_grad():
                    # Kaiming-uniform (matches default torch.nn.Linear)
                    # under our own deterministic generator.
                    bound = (1.0 / hidden) ** 0.5
                    lin.weight.uniform_(-bound, bound, generator=gen)
                    lin.bias.uniform_(-bound, bound, generator=gen)
                heads.append(lin)
            self.classifiers = nn.ModuleList(heads)
            # ``classifier`` alias for cross-variant utilities that expect
            # a single attribute name (e.g. resume loader). Points to the
            # first head only; full ensemble state is in ``classifiers``.
            self.classifier = self.classifiers[0]

        def forward_backbone(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
        ) -> torch.Tensor:
            out = self.backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
                return_dict=True,
            )
            pooled = out.last_hidden_state[:, 0, :]
            pooled = self.dropout(pooled)
            return pooled

        def forward_member(
            self,
            pooled: torch.Tensor,
            member_id: int,
        ) -> torch.Tensor:
            return self.classifiers[member_id](pooled)

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
        ) -> torch.Tensor:
            """Returns logits averaged across all members (used for
            per-batch sanity checks; training iterates members
            explicitly)."""
            pooled = self.forward_backbone(input_ids, attention_mask)
            logits = torch.stack(
                [self.classifiers[m](pooled) for m in range(len(self.classifiers))],
                dim=0,
            )
            return logits.mean(dim=0)

    model = B2DeepEnsemble(
        backbone,
        hidden_size,
        num_labels,
        ensemble_size,
        base_seed,
        dropout_p,
    )

    if bool(cfg.get("freeze_backbone", True)):
        for p in model.backbone.parameters():
            p.requires_grad = False

    return tokenizer, model, hidden_size


def assert_heads_distinct(model: Any) -> None:
    """Fail-loud check that the ensemble's heads are not identical.

    A common bug when deriving child seeds is to accidentally reuse the
    same RNG for every member (e.g. by calling ``torch.manual_seed``
    inside a loop without re-reading the per-member value). If that
    happens, all M heads end up bit-wise identical and the ensemble
    collapses to a single-model baseline. We guard against this by
    verifying that consecutive heads differ.
    """
    import torch

    heads = list(model.classifiers)
    for i in range(len(heads) - 1):
        w_i = heads[i].weight.detach()
        w_j = heads[i + 1].weight.detach()
        if torch.equal(w_i, w_j):
            raise RuntimeError(
                f"Ensemble heads {i} and {i + 1} have bit-identical weights. "
                f"Child-seed derivation is broken."
            )


# ---------------------------------------------------------------------------
# Deep Ensemble evaluation + uncertainty decomposition
# ---------------------------------------------------------------------------


def _predictive_entropy(probs: Any) -> Any:
    """Per-sample entropy of a (B, C) probability array."""
    import numpy as np

    p = np.clip(probs, 1e-12, 1.0)
    return -np.sum(p * np.log(p), axis=1)


def evaluate_ensemble(
    model: Any,
    loader: Any,
    *,
    device: Any,
    label_mode: str,
    num_labels: int,
    ensemble_size: int,
    max_batches: Optional[int] = None,
) -> dict[str, Any]:
    """Run Deep Ensemble evaluation and compute the full metric bundle.

    Uncertainty decomposition
    -------------------------
    Let ``p_m`` be the predictive distribution of member m for a given
    input and ``p_bar = (1/M) sum_m p_m`` the ensemble mean.
    - Total predictive entropy (total uncertainty):  H[p_bar]
    - Mean member entropy (aleatoric):                E_m H[p_m]
    - Mutual information (epistemic):                 MI = H[p_bar] - E_m H[p_m]
    These are reported as sample means in the returned dict, and also
    per-sample arrays via ``per_sample_*`` keys so C3 can correlate them
    with category ambiguity offline.
    """
    import numpy as np
    import torch
    import torch.nn.functional as F

    model.eval()
    all_member_probs: list[np.ndarray] = []   # list of (M, B, C)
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
            pooled = model.forward_backbone(input_ids, attention_mask)
            B = int(input_ids.shape[0])
            member_probs = np.zeros(
                (ensemble_size, B, num_labels), dtype=np.float64
            )
            # Per-member forward + loss accumulation.
            member_loss_total = 0.0
            on_dev: dict[str, Any] = {}
            if "labels" in batch:
                on_dev["labels"] = batch["labels"].to(device)
            if "soft_labels" in batch:
                on_dev["soft_labels"] = batch["soft_labels"].to(device)
            for m in range(ensemble_size):
                logits = model.forward_member(pooled, m)
                if label_mode in ("hard", "soft"):
                    loss_m = compute_loss(logits, on_dev, label_mode=label_mode)
                    member_loss_total += float(loss_m.item())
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
            # Report the mean-over-members eval loss: this is what the
            # ensemble itself is scored on as a single model. (Logging
            # the average so a single scalar is comparable with B0/B1.)
            if label_mode in ("hard", "soft"):
                det_loss_sum += (member_loss_total / ensemble_size) * B
                det_count += B

    if not all_member_probs:
        return {"eval_loss": float("nan"), "eval_count": 0.0}

    member_probs = np.concatenate(all_member_probs, axis=1)  # (M, N, C)
    mean_p = member_probs.mean(axis=0)  # (N, C)
    # Renormalise mean to cancel tiny float drift so metrics simplex
    # check passes.
    mean_p = mean_p / mean_p.sum(axis=1, keepdims=True)
    hard = np.concatenate(all_hard, axis=0) if all_hard else None
    soft = np.concatenate(all_soft, axis=0) if all_soft else None

    metrics = compute_all_metrics(
        probs=mean_p,
        targets_hard=hard if hard is not None else mean_p.argmax(axis=1),
        num_classes=num_labels,
        targets_soft=soft,
    )

    # Uncertainty decomposition.
    total_entropy = _predictive_entropy(mean_p)                # H[p_bar], (N,)
    member_entropies = np.stack(
        [_predictive_entropy(member_probs[m]) for m in range(ensemble_size)],
        axis=0,
    )                                                           # (M, N)
    aleatoric = member_entropies.mean(axis=0)                   # (N,)
    epistemic = total_entropy - aleatoric                       # (N,)
    # Clip tiny negatives from float error before taking the mean.
    epistemic = np.maximum(epistemic, 0.0)

    metrics["eval_loss"] = (
        det_loss_sum / max(det_count, 1) if det_count else float("nan")
    )
    metrics["eval_count"] = float(det_count)
    metrics["ensemble_size"] = float(ensemble_size)
    metrics["mean_total_entropy"] = float(total_entropy.mean())
    metrics["mean_aleatoric"] = float(aleatoric.mean())
    metrics["mean_epistemic"] = float(epistemic.mean())
    # Reliability is the epistemic share of total uncertainty; bounded
    # in [0, 1] and useful for C3.
    total_safe = np.clip(total_entropy, 1e-12, None)
    metrics["mean_epistemic_share"] = float((epistemic / total_safe).mean())
    return metrics


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def _parse_args() -> TrainArgs:
    parser = argparse.ArgumentParser(description="B2 Deep Ensemble trainer.")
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
        help="Path to a previously saved ensemble checkpoint.",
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


def _save_ensemble_ckpt(
    path: Path,
    model: Any,
    cfg: dict[str, Any],
    args: TrainArgs,
    label_mode: str,
    best_val: float,
    global_step: int,
    epoch: int,
    seed: int,
    ensemble_size: int,
    variant: str,
) -> None:
    import torch

    torch.save(
        {
            "classifiers_state": [
                c.state_dict() for c in model.classifiers
            ],
            "classifier_state": model.classifier.state_dict(),  # alias = head 0
            "config_path": str(args.config_path),
            "label_mode": label_mode,
            "best_val_loss": best_val,
            "global_step": global_step,
            "epoch": epoch,
            "backbone_id": cfg["backbone"],
            "hf_model_revision": cfg.get("hf_model_revision"),
            "seed": seed,
            "ensemble_size": ensemble_size,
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
    ensemble_size = int(cfg.get("ensemble_size", 5))
    if ensemble_size < 2:
        raise ValueError(
            f"ensemble_size must be >= 2, got {ensemble_size}"
        )

    # --- Run directory ---
    if args.dry_run:
        ts = time.strftime("%Y%m%d_%H%M%S")
        run_dir = args.output_dir.parent / f"{args.output_dir.name}_dryrun_{ts}"
        run_dir.mkdir(parents=True, exist_ok=True)
    else:
        run_dir = args.output_dir
        _prepare_output_dir(run_dir, overwrite=args.overwrite, dry_run=False)

    logger = get_logger("train_B2", run_dir)
    log_key_values(logger, "run_start", {
        "config_path": str(args.config_path),
        "run_dir": str(run_dir),
        "dry_run": args.dry_run,
        "label_mode": label_mode,
        "ensemble_size": ensemble_size,
    })

    # --- Seed (base seed; per-member seeds derived inside build_model) ---
    seed = int(cfg.get("seed", 42))
    seed_state = set_all_seeds(
        seed, deterministic_torch=bool(cfg.get("deterministic", True))
    )
    log_key_values(logger, "seed_set", {
        "seed": seed,
        "cublas_cfg": seed_state.cublas_workspace_config,
        "child_seeds": [
            derive_member_seed(seed, m) for m in range(ensemble_size)
        ],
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
    assert_heads_distinct(model)
    log_key_values(logger, "model_built", {
        "backbone": cfg["backbone"],
        "hidden_size": hidden_size,
        "pad_token_id": tokenizer.pad_token_id,
        "backbone_sum_initial": pre_bb_sum,
        "ensemble_size": ensemble_size,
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

    # --- Optimiser (one per member head) ---
    opt_cfg = cfg.get("optimizer", {})
    lr = float(opt_cfg.get("lr", 2.0e-5))
    wd = float(opt_cfg.get("weight_decay", 0.01))
    betas = tuple(opt_cfg.get("betas", [0.9, 0.999]))
    eps = float(opt_cfg.get("eps", 1e-8))
    optimizers: list[Any] = []
    for m in range(ensemble_size):
        head_params = list(model.classifiers[m].parameters())
        optimizers.append(
            torch.optim.AdamW(
                head_params, lr=lr, weight_decay=wd, betas=betas, eps=eps
            )
        )
    trainable = [p for m in range(ensemble_size) for p in model.classifiers[m].parameters()]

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
                "ensemble_size": ensemble_size,
                "child_seeds": [
                    derive_member_seed(seed, m)
                    for m in range(ensemble_size)
                ],
                "model_variant": "B2_deep_ensemble",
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
            raise FileNotFoundError(
                f"--resume-from path does not exist: {args.resume_from}"
            )
        resume_payload = torch.load(
            args.resume_from, map_location="cpu", weights_only=False
        )
        if resume_payload.get("backbone_id") != cfg["backbone"]:
            raise RuntimeError(
                f"Resume backbone_id mismatch: "
                f"ckpt={resume_payload.get('backbone_id')!r} vs cfg={cfg['backbone']!r}"
            )
        if resume_payload.get("label_mode") != label_mode:
            raise RuntimeError(
                f"Resume label_mode mismatch: "
                f"ckpt={resume_payload.get('label_mode')!r} vs cfg={label_mode!r}"
            )
        states = resume_payload.get("classifiers_state")
        if states is None or len(states) != ensemble_size:
            raise RuntimeError(
                f"Resume ensemble size mismatch: ckpt has "
                f"{0 if states is None else len(states)} members, cfg wants {ensemble_size}"
            )
        for m, s in enumerate(states):
            missing, unexpected = model.classifiers[m].load_state_dict(
                s, strict=True
            )
            if missing or unexpected:
                raise RuntimeError(
                    f"Resume classifier[{m}] mismatch: "
                    f"missing={missing}, unexpected={unexpected}"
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

                # Single backbone forward (frozen, no grad needed).
                with torch.no_grad():
                    pooled = model.forward_backbone(input_ids, attention_mask)

                member_losses: list[float] = []
                member_grad_norms: list[float] = []
                for m in range(ensemble_size):
                    optimizers[m].zero_grad(set_to_none=True)
                    # Detach pooled so no grad flows into the backbone.
                    logits_m = model.classifiers[m](pooled.detach())
                    loss_m = compute_loss(logits_m, on_dev, label_mode=label_mode)
                    loss_m.backward()
                    gn = compute_grad_norm(
                        list(model.classifiers[m].parameters()), norm_type=2.0
                    )
                    member_grad_norms.append(gn)
                    if max_grad_norm is not None and max_grad_norm > 0:
                        torch.nn.utils.clip_grad_norm_(
                            list(model.classifiers[m].parameters()), max_grad_norm
                        )
                    optimizers[m].step()
                    member_losses.append(float(loss_m.item()))

                    pc_s, pc_c = compute_per_class_loss(
                        logits_m.detach(), on_dev,
                        label_mode=label_mode, num_classes=num_classes,
                    )
                    pc_sum += pc_s
                    pc_count += pc_c.to(torch.float64)

                # Average member loss for this step (ensemble training
                # loss proxy).
                mean_loss = sum(member_losses) / ensemble_size
                bs = int(input_ids.shape[0])
                epoch_loss_sum += mean_loss * bs
                epoch_count += bs

                global_step += 1
                if args.dry_run or (global_step % log_every == 0):
                    _write_step({
                        "event": "train_step",
                        "epoch": epoch,
                        "step": global_step,
                        "loss_mean": mean_loss,
                        "member_losses": member_losses,
                        "member_grad_norms": member_grad_norms,
                    })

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
                "event": "per_class_epoch",
                "epoch": epoch,
                "step": global_step,
                "per_class_mean_loss": per_class_mean,
                "per_class_count": pc_count.tolist(),
                "train_loss_mean": epoch_loss_sum / max(epoch_count, 1),
            })

            # --- Validation: ensemble eval with uncertainty split ---
            val_metrics = evaluate_ensemble(
                model, valid_loader,
                device=device,
                label_mode=label_mode,
                num_labels=num_classes,
                ensemble_size=ensemble_size,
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
                    _save_ensemble_ckpt(
                        run_dir / "best_ensemble.pt",
                        model, cfg, args, label_mode, best_val,
                        global_step, epoch, seed, ensemble_size,
                        "B2_deep_ensemble",
                    )
                    log_key_values(logger, "best_checkpoint_saved", {
                        "path": str(run_dir / "best_ensemble.pt"),
                        "epoch": epoch, "val_loss": best_val,
                    })

            last_epoch_done = epoch

        # --- Final checkpoint(s) ---
        if args.dry_run:
            _save_ensemble_ckpt(
                run_dir / "dryrun_ensemble.pt",
                model, cfg, args, label_mode, best_val,
                global_step, last_epoch_done, seed, ensemble_size,
                "B2_deep_ensemble",
            )
            log_key_values(logger, "checkpoint_saved", {
                "path": str(run_dir / "dryrun_ensemble.pt"),
            })
        else:
            _save_ensemble_ckpt(
                run_dir / "last_ensemble.pt",
                model, cfg, args, label_mode, best_val,
                global_step, last_epoch_done, seed, ensemble_size,
                "B2_deep_ensemble",
            )
            log_key_values(logger, "last_checkpoint_saved", {
                "path": str(run_dir / "last_ensemble.pt"),
                "epoch": last_epoch_done,
            })
            best_path = run_dir / "best_ensemble.pt"
            if not best_path.exists():
                _save_ensemble_ckpt(
                    best_path,
                    model, cfg, args, label_mode, best_val,
                    global_step, last_epoch_done, seed, ensemble_size,
                    "B2_deep_ensemble",
                )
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
