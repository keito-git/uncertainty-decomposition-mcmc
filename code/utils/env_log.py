"""
env_log.py - Environment manifest capture for MCMC x Emotion project.

Released alongside the paper "Uncertainty Decomposition via Cyclical SG-MCMC and Soft-label Learning for Subjective NLP" (arXiv:2605.24773).

Purpose
-------
Capture a reproducibility manifest at the start of every run. The
manifest answers the question: "given only this JSON file, could a
reviewer reconstruct the exact conditions under which this run
executed?" The answer we target is "yes, up to HF weight bytes".

Collected fields (best-effort, each probe is independent):
- Python / platform / hostname / timestamp (UTC ISO8601 with timezone)
- torch / transformers versions (if importable)
- CUDA runtime / cuDNN / driver version (via optional GpuGuardReport)
- git HEAD commit hash, dirty flag, current branch
- data hash (SHA256 of a user-supplied path)
- config hash (SHA256 of the raw YAML bytes)
- Hugging Face model / tokenizer revision pins (user-supplied)
- physical GPU UUID (via optional GpuGuardReport)
- CUDA_VISIBLE_DEVICES and PYTHONHASHSEED

Each probe catches its own exceptions and records an error string under
``errors`` in the output dict. A probe crash never raises out of this
module.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional


# ---------------------------------------------------------------------------
# Low-level probes
# ---------------------------------------------------------------------------


def _try_import(module_name: str):
    try:
        return __import__(module_name)
    except Exception:
        return None


def _probe_pip_freeze() -> Optional[list[str]]:
    """Best-effort ``pip freeze``; returns None on failure.

    We only record the *exact* installed packages, not the contents of
    ``requirements.txt``, because the former is what actually ran.
    """
    try:
        out = subprocess.run(
            [sys.executable, "-m", "pip", "freeze"],
            check=False,
            capture_output=True,
            text=True,
            timeout=30.0,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return None
    if out.returncode != 0:
        return None
    return [line.strip() for line in out.stdout.splitlines() if line.strip()]


def _probe_git(repo_path: Optional[Path] = None) -> dict[str, Any]:
    """Capture HEAD commit, branch, and dirty flag.

    When not inside a git repo, every field is None and the ``error``
    key describes why.
    """
    cwd = str(repo_path) if repo_path is not None else None

    def _git(*args: str) -> Optional[str]:
        try:
            out = subprocess.run(
                ["git", *args],
                check=False,
                capture_output=True,
                text=True,
                timeout=5.0,
                cwd=cwd,
            )
        except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
            return None
        if out.returncode != 0:
            return None
        return out.stdout.strip() or None

    commit = _git("rev-parse", "HEAD")
    if commit is None:
        return {
            "commit": None,
            "branch": None,
            "dirty": None,
            "error": "not a git repo or git unavailable",
        }
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    status = _git("status", "--porcelain")
    return {
        "commit": commit,
        "branch": branch,
        "dirty": bool(status),
        "error": None,
    }


def _probe_packages() -> dict[str, Any]:
    """Record versions of torch / transformers / datasets / numpy / pandas."""
    result: dict[str, Any] = {}
    for name in ("torch", "transformers", "datasets", "numpy", "pandas", "sklearn"):
        mod = _try_import(name)
        if mod is None:
            result[name] = None
            continue
        version = getattr(mod, "__version__", None)
        result[name] = version

    torch = _try_import("torch")
    if torch is not None:
        try:
            result["torch_cuda_runtime"] = getattr(torch.version, "cuda", None)
        except Exception:
            result["torch_cuda_runtime"] = None
        try:
            result["torch_cudnn"] = (
                torch.backends.cudnn.version()
                if hasattr(torch.backends, "cudnn")
                else None
            )
        except Exception:
            result["torch_cudnn"] = None
    else:
        result["torch_cuda_runtime"] = None
        result["torch_cudnn"] = None

    return result


def _hash_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def hash_file(path: Path) -> str:
    """SHA256 of a file's bytes. Streamed to avoid loading into memory."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalise_report(obj: Any) -> Any:
    """Convert a GpuGuardReport / dataclass / mapping to a plain dict."""
    if obj is None:
        return None
    if is_dataclass(obj):
        return asdict(obj)
    if isinstance(obj, dict):
        return obj
    # Last resort: try __dict__.
    if hasattr(obj, "__dict__"):
        return dict(obj.__dict__)
    return {"_repr": repr(obj)}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def capture_env(
    *,
    config_path: Optional[Path] = None,
    data_paths: Optional[list[Path]] = None,
    hf_model_revision: Optional[str] = None,
    hf_tokenizer_revision: Optional[str] = None,
    gpu_guard_report: Any = None,
    seed_state: Any = None,
    extra: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Return a fully-populated environment manifest as a plain dict.

    Parameters
    ----------
    config_path:
        Optional path to the YAML config used for this run. When provided,
        the SHA256 of its raw bytes is recorded under ``config_hash``.
    data_paths:
        Optional list of data file paths. Each is hashed and recorded
        under ``data_hashes``.
    hf_model_revision / hf_tokenizer_revision:
        Optional Hugging Face revision pins (commit SHAs, tag names, or
        branch names). These must match the ``revision`` argument actually
        passed to ``from_pretrained``.
    gpu_guard_report:
        Optional output of :func:`python.utils.gpu_guard.assert_single_visible_gpu`.
        When provided, the physical GPU info is merged into the manifest.
    seed_state:
        Optional :class:`python.utils.seed_utils.SeedState`.
    extra:
        Free-form dict merged under the top-level ``extra`` key.
    """
    manifest: dict[str, Any] = {}
    errors: dict[str, str] = {}

    manifest["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["hostname"] = platform.node()
    manifest["platform"] = platform.platform()
    manifest["python_version"] = sys.version
    manifest["python_executable"] = sys.executable
    manifest["cuda_visible_devices"] = os.environ.get("CUDA_VISIBLE_DEVICES")
    manifest["python_hash_seed"] = os.environ.get("PYTHONHASHSEED")

    try:
        manifest["packages"] = _probe_packages()
    except Exception as exc:  # pragma: no cover - defensive
        manifest["packages"] = None
        errors["packages"] = repr(exc)

    try:
        manifest["git"] = _probe_git()
    except Exception as exc:  # pragma: no cover - defensive
        manifest["git"] = None
        errors["git"] = repr(exc)

    try:
        manifest["pip_freeze"] = _probe_pip_freeze()
    except Exception as exc:  # pragma: no cover - defensive
        manifest["pip_freeze"] = None
        errors["pip_freeze"] = repr(exc)

    # Config hash.
    if config_path is not None:
        try:
            with open(config_path, "rb") as fh:
                raw = fh.read()
            manifest["config_path"] = str(config_path)
            manifest["config_hash_sha256"] = _hash_bytes(raw)
        except Exception as exc:
            manifest["config_path"] = str(config_path)
            manifest["config_hash_sha256"] = None
            errors["config_hash"] = repr(exc)
    else:
        manifest["config_path"] = None
        manifest["config_hash_sha256"] = None

    # Data hashes.
    if data_paths:
        hashes: dict[str, Optional[str]] = {}
        for p in data_paths:
            try:
                hashes[str(p)] = hash_file(Path(p))
            except Exception as exc:
                hashes[str(p)] = None
                errors[f"data_hash:{p}"] = repr(exc)
        manifest["data_hashes_sha256"] = hashes
    else:
        manifest["data_hashes_sha256"] = {}

    # HF revisions.
    manifest["hf_model_revision"] = hf_model_revision
    manifest["hf_tokenizer_revision"] = hf_tokenizer_revision

    # GPU guard report.
    manifest["gpu_guard"] = _normalise_report(gpu_guard_report)

    # Seed state.
    manifest["seed_state"] = _normalise_report(seed_state)

    # Extra user-supplied fields.
    if extra:
        manifest["extra"] = extra

    manifest["errors"] = errors
    return manifest


def write_env_manifest(
    out_path: Path,
    *,
    config_path: Optional[Path] = None,
    data_paths: Optional[list[Path]] = None,
    hf_model_revision: Optional[str] = None,
    hf_tokenizer_revision: Optional[str] = None,
    gpu_guard_report: Any = None,
    seed_state: Any = None,
    extra: Optional[dict[str, Any]] = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Capture and persist an environment manifest as JSON.

    Refuses to overwrite an existing file unless ``overwrite=True``; this
    matches the project's "never silently clobber outputs" rule.
    """
    out_path = Path(out_path)
    if out_path.exists() and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite existing manifest at {out_path}. "
            f"Pass overwrite=True explicitly if intended."
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    manifest = capture_env(
        config_path=config_path,
        data_paths=data_paths,
        hf_model_revision=hf_model_revision,
        hf_tokenizer_revision=hf_tokenizer_revision,
        gpu_guard_report=gpu_guard_report,
        seed_state=seed_state,
        extra=extra,
    )
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2, default=str)
    return manifest


def hash_dict_json(payload: dict[str, Any]) -> str:
    """Deterministic SHA256 of a JSON-serialisable dict.

    Uses ``sort_keys=True`` and stable separators so that logically equal
    dicts produce identical hashes regardless of insertion order.
    """
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()
