"""
logger.py - Standard logging wrapper with JSON + plaintext output.

Released alongside the paper "Uncertainty Decomposition via Cyclical SG-MCMC and Soft-label Learning for Subjective NLP" (arXiv:2605.24773).

Purpose
-------
Provide a single ``get_logger`` factory so that every experiment
entrypoint writes
  (a) a human-readable plaintext log to ``<run_dir>/run.log``
  (b) a newline-delimited JSON log to ``<run_dir>/run.jsonl``
  (c) the same stream to stdout when ``also_stderr=True``.

Rotation (``RotatingFileHandler``) is used by default with a 10 MB file
cap and 3 backups, which is enough to survive long training runs without
silently filling the disk.

Design notes
------------
- We do NOT use ``logging.basicConfig`` because other libraries (HF
  Accelerate, Transformers) do, and calling it from multiple places
  causes duplicate handlers.
- JSON formatter emits one JSON object per line. ``extra`` keyword args
  passed to a log call are merged into the JSON record, so callers can
  write ``logger.info("step_done", extra={"loss": 0.12})`` and get
  structured fields without custom adapters.
- Handlers are idempotent: calling ``get_logger`` twice with the same
  name/dir does not double-attach file handlers.
"""

from __future__ import annotations

import json
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Optional

_STANDARD_LOG_RECORD_KEYS = {
    "name",
    "msg",
    "args",
    "levelname",
    "levelno",
    "pathname",
    "filename",
    "module",
    "exc_info",
    "exc_text",
    "stack_info",
    "lineno",
    "funcName",
    "created",
    "msecs",
    "relativeCreated",
    "thread",
    "threadName",
    "processName",
    "process",
    "asctime",
    "message",
    "taskName",
}


class JsonFormatter(logging.Formatter):
    """Minimal JSON-lines formatter.

    Emits ``{"ts": ..., "level": ..., "name": ..., "msg": ..., ...extra}``
    per log record. Any non-standard attribute attached via ``extra=``
    is preserved at the top level.
    """

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "name": record.name,
            "msg": record.getMessage(),
        }
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        # Merge user-supplied extras while dropping the built-in attrs.
        for key, value in record.__dict__.items():
            if key in _STANDARD_LOG_RECORD_KEYS:
                continue
            if key.startswith("_"):
                continue
            try:
                json.dumps(value, default=str)
                payload[key] = value
            except Exception:
                payload[key] = repr(value)
        return json.dumps(payload, ensure_ascii=False, default=str)


def get_logger(
    name: str,
    run_dir: Path,
    *,
    level: int = logging.INFO,
    also_stderr: bool = True,
    max_bytes: int = 10 * 1024 * 1024,
    backup_count: int = 3,
) -> logging.Logger:
    """Return (or lazily construct) a project logger writing to ``run_dir``.

    Parameters
    ----------
    name:
        Logger name. Reusing the same name returns the same logger
        instance (Python logging contract).
    run_dir:
        Directory under which ``run.log`` and ``run.jsonl`` are created.
        Created with ``mkdir(parents=True, exist_ok=True)``.
    level:
        Logger level (default ``INFO``).
    also_stderr:
        If True (default) attach a stderr ``StreamHandler`` as well.
    max_bytes / backup_count:
        ``RotatingFileHandler`` parameters.

    Returns
    -------
    logging.Logger
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False  # avoid double-logging through root

    text_path = run_dir / "run.log"
    json_path = run_dir / "run.jsonl"
    stderr_tag = f"{name}::stderr"
    text_tag = f"{name}::{text_path}"
    json_tag = f"{name}::{json_path}"

    existing_tags = {getattr(h, "_tag", None) for h in logger.handlers}

    text_formatter = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S%z",
    )
    json_formatter = JsonFormatter()

    if text_tag not in existing_tags:
        text_handler = RotatingFileHandler(
            text_path,
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding="utf-8",
        )
        text_handler.setLevel(level)
        text_handler.setFormatter(text_formatter)
        text_handler._tag = text_tag  # type: ignore[attr-defined]
        logger.addHandler(text_handler)

    if json_tag not in existing_tags:
        json_handler = RotatingFileHandler(
            json_path,
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding="utf-8",
        )
        json_handler.setLevel(level)
        json_handler.setFormatter(json_formatter)
        json_handler._tag = json_tag  # type: ignore[attr-defined]
        logger.addHandler(json_handler)

    if also_stderr and stderr_tag not in existing_tags:
        stderr_handler = logging.StreamHandler()
        stderr_handler.setLevel(level)
        stderr_handler.setFormatter(text_formatter)
        stderr_handler._tag = stderr_tag  # type: ignore[attr-defined]
        logger.addHandler(stderr_handler)

    return logger


def reset_logger(name: str) -> None:
    """Remove every handler from the logger with ``name``.

    Intended for unit tests that create/destroy logger instances.
    """
    logger = logging.getLogger(name)
    for h in list(logger.handlers):
        try:
            h.flush()
            h.close()
        except Exception:
            pass
        logger.removeHandler(h)


def log_key_values(
    logger: logging.Logger,
    event: str,
    values: Optional[dict[str, Any]] = None,
    level: int = logging.INFO,
) -> None:
    """Convenience helper: ``logger.log(level, event, extra=values)``.

    Using this instead of ``logger.info(event, extra=values)`` directly
    avoids accidental name clashes with logging's reserved keys.
    """
    values = dict(values or {})
    reserved = values.keys() & _STANDARD_LOG_RECORD_KEYS
    for key in reserved:
        # Rename clashing keys to ``kv_<key>`` instead of silently dropping.
        values[f"kv_{key}"] = values.pop(key)
    logger.log(level, event, extra=values)
