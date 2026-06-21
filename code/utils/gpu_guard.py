"""
gpu_guard.py - GPU safety guard for MCMC x Emotion uncertainty project.

Purpose
-------
Enforce a strict "single allowed GPU" policy at process start time, so
that no training / dry-run command can ever silently land on an
unintended physical GPU index on a multi-GPU host.

Design
------
- Rely on CUDA_VISIBLE_DEVICES (CVD) being exported to the single
  physical GPU index allocated to the running user. The expected index
  is configurable via the ``EXPECTED_PHYSICAL_GPU_INDEX`` constant
  below (default: 2). Set it to whichever physical index is allocated
  to your environment, or override via environment variable when
  forking this code.
- Inside the process, torch sees that single device as cuda:0. We do
  NOT hardcode cuda:0/1/2 anywhere in training code; we only ever use
  cuda:0 as a logical alias for "the one allowed device".
- We log the physical UUID, physical index, hostname, torch version,
  CUDA runtime version, driver version into the report, so any later
  GPU-mismatch is debuggable from the manifest alone.
- ``self_check`` exits non-zero if CVD is unset, points to more than one
  device, or if torch cannot see any CUDA device on a machine where CUDA
  is expected to be available.
- On CPU-only environments (local dev, CI), ``strict=False`` callers
  still get a structured report with ``ok=False`` and a human-readable
  ``reason``; torch-side probes are skipped gracefully when torch is
  absent.

CLI usage (self-check)
----------------------
    # On a GPU host:
    CUDA_VISIBLE_DEVICES=2 python -m python.utils.gpu_guard --self-check

    # On laptop / CPU-only host (expected to exit 1):
    python -m python.utils.gpu_guard --self-check
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

# Expected physical GPU index for this project.
# Adjust this constant to whichever physical GPU index the running user
# is permitted to use on the target host. Default 2 reflects the
# environment in which the released numbers were produced.
EXPECTED_PHYSICAL_GPU_INDEX: int = 2


@dataclass
class GpuGuardReport:
    """Structured guard output, suitable for env_log manifest inclusion.

    Every field is JSON-serialisable via ``dataclasses.asdict``. Optional
    fields are ``None`` when the corresponding probe was skipped (e.g.
    torch unavailable) or failed; readers must treat ``ok`` and
    ``reason`` as the authoritative pass/fail indicator.
    """

    hostname: str
    cuda_visible_devices: Optional[str]
    torch_version: Optional[str]
    cuda_runtime_version: Optional[str]
    driver_version: Optional[str]
    visible_device_count: int
    logical_device_index: int  # 0 if CVD pins exactly one GPU, -1 otherwise
    physical_uuid: Optional[str]
    physical_index_guess: Optional[int]  # derived from CVD string
    device_name: Optional[str] = None
    cudnn_version: Optional[int] = None
    is_cuda_available: Optional[bool] = None
    checks: list[str] = field(default_factory=list)
    ok: bool = False
    reason: str = ""


# ---------------------------------------------------------------------------
# CVD parsing
# ---------------------------------------------------------------------------


def _parse_cvd(cvd_raw: Optional[str]) -> list[int]:
    """Parse CUDA_VISIBLE_DEVICES into a list of physical indices.

    Only integer lists are supported; UUID-form CVD ("GPU-xxxxxxxx...") is
    explicitly rejected because the project pins GPU 2 by physical index
    and mixing UUID form would weaken the guard.

    Parameters
    ----------
    cvd_raw:
        Raw environment value, typically ``os.environ.get("CUDA_VISIBLE_DEVICES")``.

    Returns
    -------
    list[int]
        Parsed physical indices. Empty list when ``cvd_raw`` is ``None`` or
        blank.

    Raises
    ------
    ValueError
        If any token is not a non-negative integer.
    """
    if cvd_raw is None or cvd_raw.strip() == "":
        return []
    out: list[int] = []
    for tok in cvd_raw.split(","):
        tok = tok.strip()
        if tok == "":
            continue
        if not tok.isdigit():
            raise ValueError(
                f"CUDA_VISIBLE_DEVICES must be comma-separated non-negative "
                f"integers; got token {tok!r}. UUID form is not supported "
                f"by this guard."
            )
        out.append(int(tok))
    return out


# ---------------------------------------------------------------------------
# torch-side probes (lazy import so CPU-only machines don't need torch)
# ---------------------------------------------------------------------------


def _try_import_torch() -> Optional[Any]:
    """Lazily import torch. Returns None if torch is not installed.

    Returning ``None`` lets the guard produce a meaningful report on
    developer laptops without a torch install, instead of crashing the
    CLI self-check with an ImportError.
    """
    try:
        import torch  # type: ignore[import-not-found]

        return torch
    except Exception:  # pragma: no cover - environment dependent
        return None


def _probe_torch(report: GpuGuardReport) -> None:
    """Populate torch-side fields on ``report`` in-place.

    Does not raise; individual failures are recorded in ``report.checks``
    so that every probe attempt is visible in the manifest.
    """
    torch = _try_import_torch()
    if torch is None:
        report.checks.append("torch:not_installed")
        return

    report.torch_version = getattr(torch, "__version__", None)
    try:
        report.cuda_runtime_version = getattr(torch.version, "cuda", None)
    except Exception:
        report.cuda_runtime_version = None

    try:
        report.cudnn_version = (
            torch.backends.cudnn.version()
            if hasattr(torch.backends, "cudnn")
            else None
        )
    except Exception:
        report.cudnn_version = None

    try:
        report.is_cuda_available = bool(torch.cuda.is_available())
    except Exception:
        report.is_cuda_available = False

    if not report.is_cuda_available:
        report.checks.append("torch:cuda_unavailable")
        # Still useful: record device_count==0 to make the CPU run obvious.
        try:
            report.visible_device_count = int(torch.cuda.device_count())
        except Exception:
            report.visible_device_count = 0
        return

    try:
        report.visible_device_count = int(torch.cuda.device_count())
    except Exception:
        report.visible_device_count = 0
        report.checks.append("torch:device_count_failed")

    # Probe logical device 0 (the only allowed one under our CVD policy).
    try:
        props = torch.cuda.get_device_properties(0)
        report.device_name = getattr(props, "name", None)
        # Torch >=2.1 exposes ``uuid`` as bytes/UUID. Normalise to str.
        uuid_obj = getattr(props, "uuid", None)
        if uuid_obj is not None:
            try:
                report.physical_uuid = str(uuid_obj)
            except Exception:
                report.physical_uuid = None
        report.checks.append("torch:device0_ok")
    except Exception as exc:
        report.checks.append(f"torch:device_properties_failed:{type(exc).__name__}")


def _probe_driver_version() -> Optional[str]:
    """Best-effort driver version via ``nvidia-smi``.

    Returns ``None`` if ``nvidia-smi`` is missing (CPU-only hosts) or if
    the call times out. Never raises.
    """
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=driver_version",
                "--format=csv,noheader",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=3.0,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return None
    if out.returncode != 0:
        return None
    first_line = (out.stdout or "").strip().splitlines()
    if not first_line:
        return None
    # Multi-GPU hosts produce one line per GPU; under CVD=2 that is already
    # filtered to the visible device, so first line is the one we want.
    return first_line[0].strip() or None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def _make_failure(
    hostname: str,
    cvd_raw: Optional[str],
    reason: str,
    visible_device_count: int = 0,
    physical_index_guess: Optional[int] = None,
) -> GpuGuardReport:
    return GpuGuardReport(
        hostname=hostname,
        cuda_visible_devices=cvd_raw,
        torch_version=None,
        cuda_runtime_version=None,
        driver_version=None,
        visible_device_count=visible_device_count,
        logical_device_index=-1,
        physical_uuid=None,
        physical_index_guess=physical_index_guess,
        ok=False,
        reason=reason,
    )


def assert_single_visible_gpu(
    expected_physical_index: int = EXPECTED_PHYSICAL_GPU_INDEX,
    strict: bool = True,
    skip_torch_probe: bool = False,
) -> GpuGuardReport:
    """Run all guard checks and return a report.

    The guard raises :class:`RuntimeError` if ``strict`` and any check
    fails. It is designed to be the very first call in every training
    entrypoint (after config loading, before any model/tensor work).

    Parameters
    ----------
    expected_physical_index:
        Physical GPU index that CVD must pin to. Defaults to
        :data:`EXPECTED_PHYSICAL_GPU_INDEX` (currently 2).
    strict:
        If ``True`` (default), failures raise ``RuntimeError``. If
        ``False``, a structured report with ``ok=False`` is returned so
        that callers (e.g. CLI --self-check) can pretty-print.
    skip_torch_probe:
        If ``True``, skip torch/driver probes entirely. Useful in unit
        tests that mock ``os.environ`` but do not want to exercise torch.

    Returns
    -------
    GpuGuardReport
        Structured report with ``ok`` flag and ``reason``.
    """
    hostname = socket.gethostname()
    cvd_raw = os.environ.get("CUDA_VISIBLE_DEVICES")

    # Stage 1: CVD must be set.
    try:
        physical_list = _parse_cvd(cvd_raw)
    except ValueError as exc:
        report = _make_failure(
            hostname=hostname,
            cvd_raw=cvd_raw,
            reason=str(exc),
        )
        if strict:
            raise RuntimeError(report.reason) from exc
        return report

    if len(physical_list) == 0:
        report = _make_failure(
            hostname=hostname,
            cvd_raw=cvd_raw,
            reason="CUDA_VISIBLE_DEVICES is unset or empty.",
        )
        if strict:
            raise RuntimeError(report.reason)
        return report

    if len(physical_list) > 1:
        report = _make_failure(
            hostname=hostname,
            cvd_raw=cvd_raw,
            reason=(
                f"CUDA_VISIBLE_DEVICES must expose exactly one GPU; "
                f"got {physical_list!r}."
            ),
            visible_device_count=len(physical_list),
        )
        if strict:
            raise RuntimeError(report.reason)
        return report

    physical_index = physical_list[0]
    if physical_index != expected_physical_index:
        report = _make_failure(
            hostname=hostname,
            cvd_raw=cvd_raw,
            reason=(
                f"CUDA_VISIBLE_DEVICES={physical_index} but project is "
                f"locked to GPU {expected_physical_index}."
            ),
            visible_device_count=1,
            physical_index_guess=physical_index,
        )
        if strict:
            raise RuntimeError(report.reason)
        return report

    # Build a preliminary success report; torch probes fill in the rest.
    report = GpuGuardReport(
        hostname=hostname,
        cuda_visible_devices=cvd_raw,
        torch_version=None,
        cuda_runtime_version=None,
        driver_version=None,
        visible_device_count=1,  # will be overwritten by torch probe
        logical_device_index=0,
        physical_uuid=None,
        physical_index_guess=physical_index,
        ok=True,
        reason="cvd_ok",
    )
    report.checks.append("cvd:single_expected_index")

    # Stage 2: torch-side probes (skippable for unit tests).
    if skip_torch_probe:
        report.checks.append("torch:skipped")
    else:
        _probe_torch(report)

        # Re-check visible count from torch's perspective.
        if report.is_cuda_available is False:
            # On a CPU-only host, CVD can still be "2" but torch sees 0
            # devices. We treat this as "not ok" because training would
            # silently fall back to CPU.
            report.ok = False
            report.reason = (
                "torch reports CUDA unavailable; CVD is pinned but no "
                "visible CUDA device. Refuse to proceed."
            )
            if strict:
                raise RuntimeError(report.reason)
            return report

        if report.visible_device_count != 1:
            report.ok = False
            report.reason = (
                f"torch.cuda.device_count()={report.visible_device_count} "
                f"but exactly 1 device was expected under CVD={cvd_raw!r}."
            )
            if strict:
                raise RuntimeError(report.reason)
            return report

        # Driver version is best-effort; do not fail the guard if missing.
        report.driver_version = _probe_driver_version()
        if report.driver_version is None:
            report.checks.append("nvidia-smi:unavailable_or_failed")

        report.reason = (
            f"ok: single GPU visible as cuda:0 (physical={physical_index}, "
            f"device={report.device_name!r})."
        )

    return report


def guard_or_die(
    expected_physical_index: int = EXPECTED_PHYSICAL_GPU_INDEX,
) -> GpuGuardReport:
    """Hard-fail wrapper intended for every training entrypoint.

    Equivalent to ``assert_single_visible_gpu(..., strict=True)`` but
    returns the report on success to make it easy to log as the first
    manifest line.
    """
    return assert_single_visible_gpu(
        expected_physical_index=expected_physical_index, strict=True
    )


def _cli() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--self-check",
        action="store_true",
        help="Run guard and print report as JSON; exit non-zero on failure.",
    )
    parser.add_argument(
        "--expected-gpu",
        type=int,
        default=EXPECTED_PHYSICAL_GPU_INDEX,
        help="Expected physical GPU index (default: 2).",
    )
    parser.add_argument(
        "--skip-torch-probe",
        action="store_true",
        help="Skip torch/driver probes (testing / CVD-only check).",
    )
    args = parser.parse_args()

    if not args.self_check:
        parser.print_help()
        return 2

    try:
        report = assert_single_visible_gpu(
            expected_physical_index=args.expected_gpu,
            strict=False,
            skip_torch_probe=args.skip_torch_probe,
        )
    except Exception as exc:  # pragma: no cover - defensive
        print(
            json.dumps(
                {"ok": False, "error": repr(exc)}, ensure_ascii=False, indent=2
            )
        )
        return 1

    print(json.dumps(asdict(report), ensure_ascii=False, indent=2))
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(_cli())
