"""build_run_index.py - Build a single run-level traceability index.

Purpose
-------
Walk the local mirror of ``server_backup_20260426/data_outputs/`` and
produce a CSV + JSON index of every experimental run, capturing:

- run_id (directory name)
- method (B0/B1/B2/proposed_tuned/c4_<acquisition>)
- label_mode (hard/soft) when applicable
- seed (42/43/44/...) when applicable
- env_manifest fields (timestamp, hostname, torch, transformers, CVD)
- last/best checkpoint sha256 (when present)
- predictions_valid/uncertainty.json key numbers (num_members,
  mean_total_entropy, mean_aleatoric, mean_epistemic, num_samples)
- predictions_test/uncertainty.json key numbers (when present)
- run.jsonl last_eval line (accuracy / macro_f1 / nll / brier when
  emitted by training)

Why
---
For peer review (the peer-review scope: code + literature + body),
every numeric in the paper must be traceable to a specific run. This
index is the lookup table that makes that trivial: each row is "from
which run did this number come; what code version produced it; on what
hardware".

Outputs
-------
- ``outputs/run_index_20260426.csv``
- ``outputs/run_index_20260426.json``

CLI
---
    python -m python.scripts.build_run_index

Released alongside the paper "Uncertainty Decomposition via Cyclical SG-MCMC and Soft-label Learning for Subjective NLP" (arXiv:2605.24773).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SERVER_BACKUP = PROJECT_ROOT / "server_backup_20260426" / "data_outputs"
OUT_CSV = PROJECT_ROOT / "outputs" / "run_index_20260426.csv"
OUT_JSON = PROJECT_ROOT / "outputs" / "run_index_20260426.json"

# Useful run_id parsers.
_METHOD_PATTERNS = [
    (re.compile(r"^B0(?:_(\w+?))?_seed(\d+)"), "B0"),
    (re.compile(r"^B1(?:_(\w+?))?_seed(\d+)"), "B1"),
    (re.compile(r"^B2(?:_(\w+?))?_seed(\d+)"), "B2"),
    (re.compile(
        r"^proposed_tuned(?:_(\w+?))?_seed(\d+)"
    ), "proposed_tuned"),
    (re.compile(
        r"^proposed(?:_tuned)?_(hard|soft)_seed(\d+)"
    ), "proposed_tuned"),
    (re.compile(r"^c4_(bald|entropy|random)_seed(\d+)"), "c4"),
]


def _parse_run_id(run_id: str) -> dict[str, Any]:
    """Extract method/label_mode/seed (best effort)."""
    out: dict[str, Any] = {
        "run_id": run_id, "method": None, "label_mode": None, "seed": None,
    }
    for pattern, method in _METHOD_PATTERNS:
        m = pattern.match(run_id)
        if m is not None:
            out["method"] = method
            groups = m.groups()
            if len(groups) == 2:
                # First capture is "hard"/"soft"/<axis>/None depending on regex.
                first = groups[0]
                if first in {"hard", "soft"}:
                    out["label_mode"] = first
                out["seed"] = int(groups[1])
            return out
    # Ablation tag fallback (e.g. proposed_tuned_canonical_seed42).
    m = re.search(r"_seed(\d+)$", run_id)
    if m:
        out["seed"] = int(m.group(1))
    return out


def _sha256_head(path: Path, chunk: int = 1 << 20) -> str | None:
    """Return sha256 hex of the first chunk (for fast fingerprinting).

    We use head-only hashing here because full-file hashes for >100MB
    checkpoints are slow at index-build time; if a discrepancy is
    suspected, full sha256 should be recomputed offline.
    """
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fp:
        chunk_bytes = fp.read(chunk)
        h.update(chunk_bytes)
    return h.hexdigest()


def _load_json(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        with path.open("r", encoding="utf-8") as fp:
            return json.load(fp)
    except Exception:
        return None


def _last_eval_from_jsonl(path: Path) -> dict | None:
    """Return the last ``last_eval`` event payload from ``run.jsonl``."""
    if not path.is_file():
        return None
    last = None
    try:
        with path.open("r", encoding="utf-8") as fp:
            for line in fp:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if rec.get("event") in {"last_eval", "final_eval", "eval"}:
                    last = rec
    except Exception:
        return None
    return last


def _process_run(run_dir: Path) -> dict[str, Any]:
    parsed = _parse_run_id(run_dir.name)
    env = _load_json(run_dir / "env_manifest.json") or {}
    last_mcmc_sha = _sha256_head(run_dir / "last_mcmc.pt")
    best_mcmc_sha = _sha256_head(run_dir / "best_mcmc.pt")
    best_head_sha = _sha256_head(run_dir / "best_head.pt")
    pred_valid = _load_json(
        run_dir / "predictions_valid" / "uncertainty.json"
    ) or {}
    pred_valid_lastmcmc = _load_json(
        run_dir / "predictions_valid_lastmcmc" / "uncertainty.json"
    ) or {}
    pred_test = _load_json(
        run_dir / "predictions_test" / "uncertainty.json"
    ) or {}
    last_eval = _last_eval_from_jsonl(run_dir / "run.jsonl")

    row: dict[str, Any] = {
        "run_id": run_dir.name,
        "method": parsed.get("method"),
        "label_mode": parsed.get("label_mode"),
        "seed": parsed.get("seed"),
        "env_timestamp_utc": env.get("timestamp_utc"),
        "env_hostname": env.get("hostname"),
        "env_torch": (env.get("packages", {}) or {}).get("torch"),
        "env_transformers": (env.get("packages", {}) or {}).get("transformers"),
        "env_cuda_visible_devices": env.get("cuda_visible_devices"),
        "env_python_hash_seed": env.get("python_hash_seed"),
        "git_commit": (env.get("git", {}) or {}).get("commit"),
        "ckpt_last_mcmc_sha256_head": last_mcmc_sha,
        "ckpt_best_mcmc_sha256_head": best_mcmc_sha,
        "ckpt_best_head_sha256_head": best_head_sha,
        # Valid split (best_mcmc dump).
        "valid_num_members": pred_valid.get("num_members"),
        "valid_mean_total_entropy": pred_valid.get("mean_total_entropy"),
        "valid_mean_aleatoric": pred_valid.get("mean_aleatoric"),
        "valid_mean_epistemic": pred_valid.get("mean_epistemic"),
        "valid_mean_epistemic_share": pred_valid.get("mean_epistemic_share"),
        "valid_num_samples": pred_valid.get("num_samples"),
        # Valid split (last_mcmc dump - for bug-recovery audit).
        "valid_lastmcmc_num_members": pred_valid_lastmcmc.get("num_members"),
        "valid_lastmcmc_mean_total_entropy": pred_valid_lastmcmc.get(
            "mean_total_entropy"
        ),
        "valid_lastmcmc_mean_epistemic_share": pred_valid_lastmcmc.get(
            "mean_epistemic_share"
        ),
        # Test split.
        "test_num_members": pred_test.get("num_members"),
        "test_mean_total_entropy": pred_test.get("mean_total_entropy"),
        "test_mean_epistemic_share": pred_test.get("mean_epistemic_share"),
        # Last training eval line.
        "train_last_accuracy": (last_eval or {}).get("accuracy"),
        "train_last_macro_f1": (last_eval or {}).get("macro_f1"),
        "train_last_ece": (last_eval or {}).get("ece"),
    }
    return row


def _walk_runs(root: Path) -> Iterable[Path]:
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        # Recurse one level for the ablation/ subgroup.
        if child.name == "ablation":
            for sub in sorted(child.iterdir()):
                if sub.is_dir():
                    yield sub
            continue
        # Skip dryrun / interim viz / archive style sub-trees.
        if "dryrun" in child.name or "interim_viz" in child.name:
            continue
        yield child


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(list(argv) if argv is not None else None)

    rows = []
    for run_dir in _walk_runs(SERVER_BACKUP):
        rows.append(_process_run(run_dir))

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with OUT_CSV.open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    with OUT_JSON.open("w") as fp:
        json.dump(rows, fp, indent=2, sort_keys=True)
    print(f"[done] indexed {len(rows)} runs -> {OUT_CSV}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
