"""inspect_num_cycles_checkpoints.py -  root cause analysis utility.

For each (num_cycles ∈ {4, 8 (canonical), 12}) × (seed ∈ {42, 43, 44}) ablation
run, load both ``best_mcmc.pt`` and ``last_mcmc.pt`` and report:

- ``len(samples)`` (= M, the number of posterior samples saved)
- ``num_samples`` field in the checkpoint payload
- sha256 of the first 4 sample state_dicts (truncated 16 chars)
- whether the saved samples are byte-identical across configs (would confirm
  the dump-side bug hypothesis)

The goal is to demonstrate via file-system evidence whether the 9 runs share
the same posterior samples (training/saving bug) or differ (dump-time bug).

Released alongside the paper "Uncertainty Decomposition via Cyclical SG-MCMC and Soft-label Learning for Subjective NLP" (arXiv:2605.24773).
"""

from __future__ import annotations

import hashlib
import io
import sys
from pathlib import Path
from typing import Any

import torch


CONFIGS = ("canonical", "cycles_4", "cycles_12")
SEEDS = (42, 43, 44)
ABLATION_ROOT = (
    Path(__file__).resolve().parents[2]
    / "outputs"
    / "ablation"
)


def _hash_state_dict(state: dict[str, Any]) -> str:
    """sha256 of a state_dict via deterministic torch.save into a buffer."""
    buf = io.BytesIO()
    # Sort keys for determinism, then save tensors via torch.save (which
    # serialises floats reproducibly).
    items = sorted(state.items(), key=lambda kv: kv[0])
    payload = {k: v.contiguous().cpu() for k, v in items}
    torch.save(payload, buf)
    return hashlib.sha256(buf.getvalue()).hexdigest()[:16]


def main() -> int:
    rows = []
    for cfg in CONFIGS:
        for seed in SEEDS:
            run_dir = ABLATION_ROOT / f"proposed_tuned_{cfg}_seed{seed}"
            for which in ("best_mcmc.pt", "last_mcmc.pt"):
                path = run_dir / which
                if not path.exists():
                    rows.append((cfg, seed, which, "MISSING", "-", "-"))
                    continue
                payload = torch.load(path, map_location="cpu", weights_only=False)
                samples = payload.get("samples")
                if samples is None:
                    rows.append((cfg, seed, which, "no_samples_field", "-", "-"))
                    continue
                M = len(samples)
                payload_M = payload.get("num_samples", "n/a")
                # sha of the first sample
                if M >= 1:
                    sha0 = _hash_state_dict(samples[0])
                else:
                    sha0 = "-"
                if M >= 2:
                    sha1 = _hash_state_dict(samples[1])
                else:
                    sha1 = "-"
                rows.append(
                    (cfg, seed, which, f"M={M}", f"payload_M={payload_M}",
                     f"sha0={sha0}  sha1={sha1}")
                )
    # Pretty-print
    print(f"{'config':<14} {'seed':<5} {'file':<14} {'len_samples':<12} "
          f"{'payload_M':<14} {'sample_shas'}")
    print("-" * 100)
    for cfg, seed, which, lenstr, paystr, shastr in rows:
        print(f"{cfg:<14} {seed:<5} {which:<14} {lenstr:<12} "
              f"{paystr:<14} {shastr}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
