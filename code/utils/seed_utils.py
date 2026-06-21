"""
seed_utils.py - Reproducibility utilities for MCMC x Emotion project.

Released alongside the paper "Uncertainty Decomposition via Cyclical SG-MCMC and Soft-label Learning for Subjective NLP" (arXiv:2605.24773).

Purpose
-------
Provide a single, audited entry point for seeding all stochastic
components used in this project (Python, NumPy, PyTorch CPU + CUDA,
cuBLAS / cuDNN deterministic flags, ``PYTHONHASHSEED``). The project
manages seeds exclusively through YAML configs under ``python/configs``;
this module only takes an integer and applies it everywhere.

Determinism policy
------------------
- ``PYTHONHASHSEED`` is set via the process environment. This only
  affects *subsequent* subprocesses; the current interpreter's hash seed
  was fixed at start and cannot be retrofitted. Training entrypoints
  therefore call this function **before spawning** DataLoader workers.
- ``torch.use_deterministic_algorithms(True)`` requires
  ``CUBLAS_WORKSPACE_CONFIG`` to be set on CUDA, otherwise some kernels
  raise. We set ``":4096:8"`` which is the documented safe value.
- We do NOT silence the benchmark/cudnn warnings; they are expected to
  show up in logs so that auditors can verify deterministic mode.

Tested on CPU; the torch / numpy branches are exercised only when those
packages are importable.
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class SeedState:
    """Snapshot of the seed configuration applied by :func:`set_all_seeds`.

    Intended to be embedded in the env manifest so that the report
    captures not only the seed value but also which subsystems were
    actually seeded (torch may be absent in some environments).
    """

    seed: int
    python_hash_seed: str
    numpy_seeded: bool
    torch_seeded: bool
    torch_cuda_seeded: bool
    deterministic_algorithms: bool
    cublas_workspace_config: Optional[str]


def _try_import(module_name: str):
    """Import a module or return ``None`` if it is not installed.

    Keeping the import lazy allows this file to be imported in lightweight
    environments (CI, CPU laptops without torch) without raising.
    """
    try:
        return __import__(module_name)
    except Exception:  # pragma: no cover - environment dependent
        return None


def set_all_seeds(
    seed: int,
    *,
    deterministic_torch: bool = True,
    set_cublas_workspace: bool = True,
) -> SeedState:
    """Seed all stochastic components used by this project.

    Parameters
    ----------
    seed:
        Integer seed. Must be non-negative and fit into 32 bits to avoid
        NumPy's ``MT19937`` range error on some platforms.
    deterministic_torch:
        If True (default), enable ``torch.use_deterministic_algorithms``
        and pin ``cudnn.deterministic = True``, ``cudnn.benchmark = False``.
    set_cublas_workspace:
        If True (default) and CUDA is in use, export
        ``CUBLAS_WORKSPACE_CONFIG=:4096:8`` so that deterministic cuBLAS
        kernels can be selected. This is a no-op when torch/CUDA are
        absent.

    Returns
    -------
    SeedState
        Snapshot of what was actually applied.

    Raises
    ------
    ValueError
        If ``seed`` is negative or too large for NumPy's Mersenne Twister.
    """
    if not isinstance(seed, int):
        raise TypeError(f"seed must be int, got {type(seed).__name__}")
    if seed < 0 or seed >= 2**32:
        raise ValueError(
            f"seed must be in [0, 2**32) for NumPy compatibility; got {seed}."
        )

    # Python built-in RNG.
    random.seed(seed)

    # PYTHONHASHSEED: persists to subprocesses / DataLoader workers.
    os.environ["PYTHONHASHSEED"] = str(seed)

    # NumPy.
    numpy = _try_import("numpy")
    numpy_seeded = False
    if numpy is not None:
        try:
            numpy.random.seed(seed)
            numpy_seeded = True
        except Exception:  # pragma: no cover - defensive
            numpy_seeded = False

    # Torch.
    torch = _try_import("torch")
    torch_seeded = False
    torch_cuda_seeded = False
    deterministic_applied = False
    cublas_cfg: Optional[str] = None

    if torch is not None:
        try:
            torch.manual_seed(seed)
            torch_seeded = True
        except Exception:  # pragma: no cover - defensive
            torch_seeded = False

        try:
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
                torch_cuda_seeded = True
                if set_cublas_workspace:
                    cublas_cfg = os.environ.setdefault(
                        "CUBLAS_WORKSPACE_CONFIG", ":4096:8"
                    )
        except Exception:  # pragma: no cover - defensive
            torch_cuda_seeded = False

        if deterministic_torch:
            try:
                # ``warn_only=True`` lets non-deterministic ops degrade
                # gracefully with a warning instead of a hard crash, so
                # training does not stop mid-run for a minor op.
                torch.use_deterministic_algorithms(True, warn_only=True)
                deterministic_applied = True
            except Exception:  # pragma: no cover - older torch
                try:
                    torch.use_deterministic_algorithms(True)
                    deterministic_applied = True
                except Exception:
                    deterministic_applied = False
            try:
                # cudnn knobs (safe on CPU: these are no-ops).
                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.benchmark = False
            except Exception:  # pragma: no cover - defensive
                pass

    # Re-read cublas cfg after setdefault (handles the "already set" case).
    if cublas_cfg is None:
        cublas_cfg = os.environ.get("CUBLAS_WORKSPACE_CONFIG")

    return SeedState(
        seed=seed,
        python_hash_seed=os.environ["PYTHONHASHSEED"],
        numpy_seeded=numpy_seeded,
        torch_seeded=torch_seeded,
        torch_cuda_seeded=torch_cuda_seeded,
        deterministic_algorithms=deterministic_applied,
        cublas_workspace_config=cublas_cfg,
    )


def seed_worker(worker_id: int) -> None:  # pragma: no cover - used by DataLoader
    """``DataLoader(worker_init_fn=seed_worker)`` helper.

    Pulls the parent seed from ``torch.initial_seed`` so that each worker
    is deterministic *relative* to the parent, which matches PyTorch's
    recommended recipe. When torch is absent this becomes a no-op.
    """
    torch = _try_import("torch")
    if torch is None:
        return
    try:
        base = torch.initial_seed() % (2**32)
    except Exception:
        return
    random.seed(base + worker_id)
    numpy = _try_import("numpy")
    if numpy is not None:
        numpy.random.seed(base + worker_id)
