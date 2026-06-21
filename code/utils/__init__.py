"""Utilities shared across experiments.

This package groups four small modules under a single import name so that
callers can either depend on the per-module path (e.g. ``python.utils.gpu_guard``
which has its own ``__main__`` CLI for self-check) or on the convenience
re-exports from ``python.utils`` directly.

Re-exports:
- ``seed_utils``:  :func:`set_all_seeds`, :func:`seed_worker`, :class:`SeedState`
- ``env_log``:     :func:`capture_env`, :func:`write_env_manifest`,
                   :func:`hash_file`, :func:`hash_dict_json`
- ``logger``:      :func:`get_logger`, :func:`log_key_values`,
                   :func:`reset_logger`, :class:`JsonFormatter`
- ``gpu_guard``:   :func:`assert_single_visible_gpu`, :func:`guard_or_die`,
                   :data:`EXPECTED_PHYSICAL_GPU_INDEX`,
                   :class:`GpuGuardReport`

The per-submodule files are retained as importable modules so that
``python -m python.utils.gpu_guard --self-check`` continues to work; do
not remove them without also updating the CLI documentation.
"""

from python.utils.env_log import (  # noqa: F401
    capture_env,
    hash_dict_json,
    hash_file,
    write_env_manifest,
)
from python.utils.gpu_guard import (  # noqa: F401
    EXPECTED_PHYSICAL_GPU_INDEX,
    GpuGuardReport,
    assert_single_visible_gpu,
    guard_or_die,
)
from python.utils.logger import (  # noqa: F401
    JsonFormatter,
    get_logger,
    log_key_values,
    reset_logger,
)
from python.utils.seed_utils import (  # noqa: F401
    SeedState,
    seed_worker,
    set_all_seeds,
)

__all__ = [
    "capture_env",
    "hash_dict_json",
    "hash_file",
    "write_env_manifest",
    "EXPECTED_PHYSICAL_GPU_INDEX",
    "GpuGuardReport",
    "assert_single_visible_gpu",
    "guard_or_die",
    "JsonFormatter",
    "get_logger",
    "log_key_values",
    "reset_logger",
    "SeedState",
    "seed_worker",
    "set_all_seeds",
]
