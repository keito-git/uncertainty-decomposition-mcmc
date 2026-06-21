"""Tests for python.utils.* (seed_utils, env_log, logger, gpu_guard).

This is a merged test module that consolidates test_seed_utils.py, test_env_log.py, test_logger.py, test_gpu_guard.py into a
single file. Pytest discovery semantics are preserved: each
``unittest.TestCase`` subclass is still collected as a test class.
"""

from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


# =========================================================================
# From original file: test_seed_utils.py
# =========================================================================
import os
import random
import sys
import unittest
from pathlib import Path

# pylint: disable=wrong-import-position
from python.utils import seed_utils  # noqa: E402


class SeedValidationTests(unittest.TestCase):
    def test_negative_rejected(self) -> None:
        with self.assertRaises(ValueError):
            seed_utils.set_all_seeds(-1)

    def test_too_large_rejected(self) -> None:
        with self.assertRaises(ValueError):
            seed_utils.set_all_seeds(2**33)

    def test_wrong_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            seed_utils.set_all_seeds("42")  # type: ignore[arg-type]


class SeedDeterminismTests(unittest.TestCase):
    def test_python_rng_reproducible(self) -> None:
        seed_utils.set_all_seeds(123)
        a = [random.random() for _ in range(5)]
        seed_utils.set_all_seeds(123)
        b = [random.random() for _ in range(5)]
        self.assertEqual(a, b)

    def test_python_rng_different_seeds_differ(self) -> None:
        seed_utils.set_all_seeds(1)
        a = [random.random() for _ in range(5)]
        seed_utils.set_all_seeds(2)
        b = [random.random() for _ in range(5)]
        self.assertNotEqual(a, b)

    def test_pythonhashseed_set(self) -> None:
        state = seed_utils.set_all_seeds(7)
        self.assertEqual(os.environ["PYTHONHASHSEED"], "7")
        self.assertEqual(state.python_hash_seed, "7")

    def test_returns_seed_state(self) -> None:
        state = seed_utils.set_all_seeds(42)
        self.assertEqual(state.seed, 42)
        # numpy may or may not be installed; handle both.
        try:
            import numpy  # noqa: F401

            self.assertTrue(state.numpy_seeded)
        except Exception:
            self.assertFalse(state.numpy_seeded)


class NumpyDeterminismTests(unittest.TestCase):
    def setUp(self) -> None:
        try:
            import numpy  # noqa: F401

            self.numpy_available = True
        except Exception:
            self.numpy_available = False

    def test_numpy_reproducible(self) -> None:
        if not self.numpy_available:
            self.skipTest("numpy not installed")
        import numpy as np

        seed_utils.set_all_seeds(999)
        a = np.random.rand(4).tolist()
        seed_utils.set_all_seeds(999)
        b = np.random.rand(4).tolist()
        self.assertEqual(a, b)

# =========================================================================
# From original file: test_env_log.py
# =========================================================================
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

# pylint: disable=wrong-import-position
from python.utils import env_log, gpu_guard  # noqa: E402


class CaptureEnvTests(unittest.TestCase):
    def test_returns_expected_top_keys(self) -> None:
        m = env_log.capture_env()
        for key in (
            "timestamp_utc",
            "hostname",
            "platform",
            "python_version",
            "python_executable",
            "cuda_visible_devices",
            "python_hash_seed",
            "packages",
            "git",
            "pip_freeze",
            "config_path",
            "config_hash_sha256",
            "data_hashes_sha256",
            "hf_model_revision",
            "hf_tokenizer_revision",
            "gpu_guard",
            "seed_state",
            "errors",
        ):
            self.assertIn(key, m, f"missing key: {key}")

    def test_config_hash_matches_raw_bytes(self) -> None:
        with tempfile.NamedTemporaryFile(
            "wb", suffix=".yaml", delete=False
        ) as fh:
            fh.write(b"seed: 42\nbackbone: roberta-base\n")
            path = Path(fh.name)
        try:
            m = env_log.capture_env(config_path=path)
            expected = hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertEqual(m["config_hash_sha256"], expected)
        finally:
            path.unlink(missing_ok=True)

    def test_data_hashes_recorded(self) -> None:
        with tempfile.NamedTemporaryFile(
            "wb", suffix=".parquet", delete=False
        ) as fh:
            fh.write(b"arbitrary-bytes-1234567890")
            path = Path(fh.name)
        try:
            m = env_log.capture_env(data_paths=[path])
            self.assertIn(str(path), m["data_hashes_sha256"])
            self.assertEqual(
                m["data_hashes_sha256"][str(path)],
                hashlib.sha256(path.read_bytes()).hexdigest(),
            )
        finally:
            path.unlink(missing_ok=True)

    def test_gpu_guard_merged_when_provided(self) -> None:
        report = gpu_guard.GpuGuardReport(
            hostname="h",
            cuda_visible_devices="2",
            torch_version="2.3.0",
            cuda_runtime_version="12.1",
            driver_version="550.00",
            visible_device_count=1,
            logical_device_index=0,
            physical_uuid="GPU-UUID",
            physical_index_guess=2,
            ok=True,
            reason="ok",
        )
        m = env_log.capture_env(gpu_guard_report=report)
        self.assertIsInstance(m["gpu_guard"], dict)
        self.assertEqual(m["gpu_guard"]["physical_index_guess"], 2)
        self.assertTrue(m["gpu_guard"]["ok"])

    def test_hf_revisions_recorded(self) -> None:
        m = env_log.capture_env(
            hf_model_revision="abc123",
            hf_tokenizer_revision="def456",
        )
        self.assertEqual(m["hf_model_revision"], "abc123")
        self.assertEqual(m["hf_tokenizer_revision"], "def456")


class HashTests(unittest.TestCase):
    def test_hash_file_streaming_matches_hashlib(self) -> None:
        payload = b"hello world" * 10000
        with tempfile.NamedTemporaryFile(delete=False) as fh:
            fh.write(payload)
            path = Path(fh.name)
        try:
            self.assertEqual(
                env_log.hash_file(path),
                hashlib.sha256(payload).hexdigest(),
            )
        finally:
            path.unlink(missing_ok=True)

    def test_hash_dict_json_is_order_independent(self) -> None:
        a = {"x": 1, "y": 2, "z": [3, 4]}
        b = {"z": [3, 4], "y": 2, "x": 1}
        self.assertEqual(env_log.hash_dict_json(a), env_log.hash_dict_json(b))

    def test_hash_dict_json_changes_with_value(self) -> None:
        a = {"x": 1}
        b = {"x": 2}
        self.assertNotEqual(env_log.hash_dict_json(a), env_log.hash_dict_json(b))


class WriteManifestTests(unittest.TestCase):
    def test_refuses_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "manifest.json"
            env_log.write_env_manifest(out)
            with self.assertRaises(FileExistsError):
                env_log.write_env_manifest(out)

    def test_overwrite_flag_honours(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "manifest.json"
            env_log.write_env_manifest(out)
            env_log.write_env_manifest(out, overwrite=True)  # must not raise
            payload = json.loads(out.read_text(encoding="utf-8"))
            self.assertIn("timestamp_utc", payload)

# =========================================================================
# From original file: test_logger.py
# =========================================================================
import json
import logging
import sys
import tempfile
import unittest
from pathlib import Path

# pylint: disable=wrong-import-position
from python.utils import logger as logger_mod  # noqa: E402


class LoggerCreationTests(unittest.TestCase):
    def tearDown(self) -> None:
        logger_mod.reset_logger("test_run")
        logger_mod.reset_logger("test_run_extra")
        logger_mod.reset_logger("test_idempotent")

    def test_files_created(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run1"
            lg = logger_mod.get_logger("test_run", run_dir, also_stderr=False)
            lg.info("hello")
            for h in lg.handlers:
                h.flush()
            self.assertTrue((run_dir / "run.log").exists())
            self.assertTrue((run_dir / "run.jsonl").exists())

    def test_jsonl_preserves_extra(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run2"
            lg = logger_mod.get_logger(
                "test_run_extra", run_dir, also_stderr=False
            )
            logger_mod.log_key_values(
                lg, "step_done", {"loss": 0.125, "step": 10}
            )
            for h in lg.handlers:
                h.flush()
            lines = (run_dir / "run.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 1)
            record = json.loads(lines[0])
            self.assertEqual(record["msg"], "step_done")
            self.assertEqual(record["loss"], 0.125)
            self.assertEqual(record["step"], 10)
            self.assertEqual(record["level"], "INFO")

    def test_idempotent_handler_attachment(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run3"
            lg1 = logger_mod.get_logger(
                "test_idempotent", run_dir, also_stderr=False
            )
            count1 = len(lg1.handlers)
            lg2 = logger_mod.get_logger(
                "test_idempotent", run_dir, also_stderr=False
            )
            self.assertIs(lg1, lg2)
            self.assertEqual(len(lg2.handlers), count1)

    def test_log_key_values_renames_reserved(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run4"
            lg = logger_mod.get_logger(
                "test_run", run_dir, also_stderr=False, level=logging.INFO
            )
            # "name" is reserved; should be renamed to kv_name.
            logger_mod.log_key_values(lg, "evt", {"name": "rose", "loss": 1.0})
            for h in lg.handlers:
                h.flush()
            lines = (run_dir / "run.jsonl").read_text(encoding="utf-8").splitlines()
            record = json.loads(lines[-1])
            self.assertIn("kv_name", record)
            self.assertEqual(record["kv_name"], "rose")
            self.assertEqual(record["loss"], 1.0)

# =========================================================================
# From original file: test_gpu_guard.py
# =========================================================================
"""Unit tests for ``python.utils.gpu_guard``.

These tests are intentionally self-contained and do not require CUDA or
torch. The torch-side probe is skipped via ``skip_torch_probe=True`` so
that the tests exercise only the CVD-parsing + policy logic.

Invoke from the project root:
    cd "$PROJECT_ROOT"
    python -m pytest python/tests/test_gpu_guard.py -q
"""

import json
import os
import sys
import unittest
from pathlib import Path

# Ensure the project root (which holds the ``python`` package) is on
# sys.path so ``python -m pytest`` works from any CWD.
# pylint: disable=wrong-import-position
from python.utils import gpu_guard  # noqa: E402


class CvdParsingTests(unittest.TestCase):
    """Low-level parsing helper tests."""

    def test_none_returns_empty(self) -> None:
        self.assertEqual(gpu_guard._parse_cvd(None), [])

    def test_blank_returns_empty(self) -> None:
        self.assertEqual(gpu_guard._parse_cvd(""), [])
        self.assertEqual(gpu_guard._parse_cvd("   "), [])

    def test_single_index(self) -> None:
        self.assertEqual(gpu_guard._parse_cvd("2"), [2])

    def test_multi_index(self) -> None:
        self.assertEqual(gpu_guard._parse_cvd("2,3"), [2, 3])
        self.assertEqual(gpu_guard._parse_cvd("0, 1, 2"), [0, 1, 2])

    def test_uuid_form_rejected(self) -> None:
        with self.assertRaises(ValueError):
            gpu_guard._parse_cvd("GPU-abcdef12-3456-7890-abcd-ef0123456789")

    def test_non_integer_token_rejected(self) -> None:
        with self.assertRaises(ValueError):
            gpu_guard._parse_cvd("2,foo")


class GuardBehaviourTests(unittest.TestCase):
    """End-to-end behaviour of ``assert_single_visible_gpu``.

    Each test monkeypatches ``os.environ['CUDA_VISIBLE_DEVICES']`` and
    calls the guard with ``skip_torch_probe=True`` so that torch is not
    required for these tests to pass.
    """

    def setUp(self) -> None:
        self._saved = os.environ.get("CUDA_VISIBLE_DEVICES")
        if "CUDA_VISIBLE_DEVICES" in os.environ:
            del os.environ["CUDA_VISIBLE_DEVICES"]

    def tearDown(self) -> None:
        if self._saved is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = self._saved

    # --- CVD policy: unset / blank / multi / wrong / correct ---

    def test_unset_cvd_is_not_ok(self) -> None:
        report = gpu_guard.assert_single_visible_gpu(
            strict=False, skip_torch_probe=True
        )
        self.assertFalse(report.ok)
        self.assertIn("CUDA_VISIBLE_DEVICES", report.reason)

    def test_unset_cvd_strict_raises(self) -> None:
        with self.assertRaises(RuntimeError):
            gpu_guard.assert_single_visible_gpu(strict=True, skip_torch_probe=True)

    def test_blank_cvd_is_not_ok(self) -> None:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        report = gpu_guard.assert_single_visible_gpu(
            strict=False, skip_torch_probe=True
        )
        self.assertFalse(report.ok)
        self.assertIn("unset or empty", report.reason)

    def test_multi_cvd_is_not_ok(self) -> None:
        os.environ["CUDA_VISIBLE_DEVICES"] = "2,3"
        report = gpu_guard.assert_single_visible_gpu(
            strict=False, skip_torch_probe=True
        )
        self.assertFalse(report.ok)
        self.assertIn("exactly one GPU", report.reason)
        self.assertEqual(report.visible_device_count, 2)

    def test_wrong_cvd_is_not_ok(self) -> None:
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
        report = gpu_guard.assert_single_visible_gpu(
            strict=False, skip_torch_probe=True
        )
        self.assertFalse(report.ok)
        self.assertEqual(report.physical_index_guess, 0)
        self.assertIn("locked to GPU 2", report.reason)

    def test_correct_cvd_passes_cvd_stage(self) -> None:
        os.environ["CUDA_VISIBLE_DEVICES"] = "2"
        report = gpu_guard.assert_single_visible_gpu(
            strict=False, skip_torch_probe=True
        )
        # When the torch probe is skipped, the CVD stage alone is enough
        # to declare success.
        self.assertTrue(report.ok, msg=report.reason)
        self.assertEqual(report.physical_index_guess, 2)
        self.assertEqual(report.logical_device_index, 0)
        self.assertIn("cvd:single_expected_index", report.checks)

    def test_expected_gpu_override(self) -> None:
        """Callers may pin a different physical index (e.g. for tests)."""
        os.environ["CUDA_VISIBLE_DEVICES"] = "7"
        report = gpu_guard.assert_single_visible_gpu(
            expected_physical_index=7,
            strict=False,
            skip_torch_probe=True,
        )
        self.assertTrue(report.ok, msg=report.reason)
        self.assertEqual(report.physical_index_guess, 7)

    def test_uuid_form_cvd_rejected(self) -> None:
        os.environ["CUDA_VISIBLE_DEVICES"] = "GPU-abcdef12-3456-7890-abcd-ef0123456789"
        report = gpu_guard.assert_single_visible_gpu(
            strict=False, skip_torch_probe=True
        )
        self.assertFalse(report.ok)
        self.assertIn("UUID form", report.reason)

    # --- Report is JSON-serialisable ---

    def test_report_is_json_serialisable(self) -> None:
        os.environ["CUDA_VISIBLE_DEVICES"] = "2"
        report = gpu_guard.assert_single_visible_gpu(
            strict=False, skip_torch_probe=True
        )
        # dataclasses.asdict -> json.dumps must round-trip cleanly.
        from dataclasses import asdict

        payload = json.dumps(asdict(report), ensure_ascii=False)
        self.assertIn("\"ok\": true", payload)


class TorchProbeMockTests(unittest.TestCase):
    """Mock the internal ``_try_import_torch`` to exercise torch-side branch.

    We do not import real torch here; instead we inject a fake module
    object via ``gpu_guard._try_import_torch`` that provides the minimum
    surface used by ``_probe_torch``.
    """

    def setUp(self) -> None:
        self._saved_env = os.environ.get("CUDA_VISIBLE_DEVICES")
        self._saved_try_import = gpu_guard._try_import_torch
        os.environ["CUDA_VISIBLE_DEVICES"] = "2"

    def tearDown(self) -> None:
        gpu_guard._try_import_torch = self._saved_try_import  # type: ignore[assignment]
        if self._saved_env is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = self._saved_env

    def _make_fake_torch(
        self,
        *,
        cuda_available: bool,
        device_count: int,
        device_name: str = "MockGPU",
        uuid_str: str = "GPU-MOCK-0000",
        cuda_version: str = "12.1",
        cudnn_version: int = 8902,
    ):
        class _Props:
            name = device_name
            uuid = uuid_str

        class _Cuda:
            @staticmethod
            def is_available() -> bool:
                return cuda_available

            @staticmethod
            def device_count() -> int:
                return device_count

            @staticmethod
            def get_device_properties(_idx: int) -> _Props:
                return _Props()

        class _Cudnn:
            @staticmethod
            def version() -> int:
                return cudnn_version

        class _Backends:
            cudnn = _Cudnn()

        class _Version:
            cuda = cuda_version

        class _FakeTorch:
            __version__ = "2.3.0+fake"
            cuda = _Cuda()
            backends = _Backends()
            version = _Version()

        return _FakeTorch()

    def test_torch_reports_ok_when_device_count_is_one(self) -> None:
        gpu_guard._try_import_torch = lambda: self._make_fake_torch(  # type: ignore[assignment]
            cuda_available=True, device_count=1
        )
        report = gpu_guard.assert_single_visible_gpu(strict=False)
        self.assertTrue(report.ok, msg=report.reason)
        self.assertEqual(report.visible_device_count, 1)
        self.assertEqual(report.torch_version, "2.3.0+fake")
        self.assertEqual(report.cuda_runtime_version, "12.1")
        self.assertEqual(report.cudnn_version, 8902)
        self.assertEqual(report.device_name, "MockGPU")
        self.assertEqual(report.physical_uuid, "GPU-MOCK-0000")

    def test_torch_fails_when_cuda_unavailable(self) -> None:
        gpu_guard._try_import_torch = lambda: self._make_fake_torch(  # type: ignore[assignment]
            cuda_available=False, device_count=0
        )
        report = gpu_guard.assert_single_visible_gpu(strict=False)
        self.assertFalse(report.ok)
        self.assertIn("CUDA unavailable", report.reason)

    def test_torch_fails_when_device_count_not_one(self) -> None:
        gpu_guard._try_import_torch = lambda: self._make_fake_torch(  # type: ignore[assignment]
            cuda_available=True, device_count=2
        )
        report = gpu_guard.assert_single_visible_gpu(strict=False)
        self.assertFalse(report.ok)
        self.assertIn("device_count", report.reason)

    def test_torch_not_installed_is_tolerated_but_not_ok_after_probe(self) -> None:
        gpu_guard._try_import_torch = lambda: None  # type: ignore[assignment]
        report = gpu_guard.assert_single_visible_gpu(strict=False)
        # torch absent -> is_cuda_available stays None, visible_device_count
        # from CVD stage is 1. The guard's post-probe validation treats
        # ``is_cuda_available is False`` as fatal but ``is None`` as
        # "probe skipped, trust CVD". We document that by asserting ok=True
        # with a note in ``checks``.
        self.assertTrue(report.ok, msg=report.reason)
        self.assertIn("torch:not_installed", report.checks)
