"""Generate ablation YAML configs for B2 (hyperparameter sensitivity)
and B4 (cold posterior) from the canonical proposed_tuned.yaml.

Released alongside the paper "Uncertainty Decomposition via Cyclical SG-MCMC and Soft-label Learning for Subjective NLP" (arXiv:2605.24773).
GPU runs are launched by python/scripts/run_proposed_tuned_queue.sh
or a thin wrapper after the experiment lead verifies GPU 2 availability.

Usage
-----
  python -m python.scripts.b2_b4_generate_ablation_configs

Outputs
-------
  python/configs/ablation/<axis>_<value>_seed<seed>.yaml

Design constraints
------------------
- One-knob-at-a-time ("star ablation"). Canonical (alpha_0=1e-4,
  num_cycles=8, samples_per_cycle=5, burn_in_cycles=2, T=1.0) is
  shared, so the canonical run is NOT regenerated here.
- Hard label only for B2 (B4 includes soft only on the headline knob).
- Seeds 42, 43, 44 for every cell.
- run_name and output_dir are derived from the axis/value/seed so
  the aggregation script can walk outputs deterministically.
"""

from __future__ import annotations

import copy
import pathlib
from typing import Any

import yaml


REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
CANONICAL = REPO_ROOT / "python" / "configs" / "proposed_tuned.yaml"
OUT_DIR = REPO_ROOT / "python" / "configs" / "ablation"


def load_canonical() -> dict[str, Any]:
    with CANONICAL.open() as f:
        return yaml.safe_load(f)


def write_one(
    axis: str,
    value_label: str,
    overrides: dict[str, Any],
    seed: int,
    label_mode: str = "hard",
) -> pathlib.Path:
    """Write a single ablation YAML."""
    cfg = copy.deepcopy(load_canonical())
    cfg["seed"] = seed
    cfg["label_mode"] = label_mode

    # Apply overrides (top-level or under mcmc.*).
    for key, val in overrides.items():
        if key.startswith("mcmc."):
            inner = key.split(".", 1)[1]
            cfg["mcmc"][inner] = val
        else:
            cfg[key] = val

    suffix = f"{axis}_{value_label}_seed{seed}"
    if label_mode == "soft":
        suffix += "_soft"
        cfg["data_paths"] = {
            "train": "data/processed/P1-1/goemotions_train_soft.parquet",
            "valid": "data/processed/P1-1/goemotions_validation_soft.parquet",
            "test":  "data/processed/P1-1/goemotions_test_soft.parquet",
        }
    cfg["run_name"] = f"proposed_tuned_{suffix}"
    cfg["output_dir"] = f"outputs/ablation/proposed_tuned_{suffix}"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"{suffix}.yaml"
    with out_path.open("w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return out_path


def main() -> None:
    seeds = [42, 43, 44]

    # Star ablation grid (B2). Canonical is omitted (already done as
    # proposed_tuned*).
    axes_b2 = {
        "alpha":     ("mcmc.alpha_0",            [("5e-4", 5e-4), ("1e-3", 1e-3)]),
        "cycles":    ("mcmc.num_cycles",         [("4", 4), ("12", 12)]),
        "samples":   ("mcmc.samples_per_cycle",  [("3", 3), ("10", 10)]),
        "burn":      ("mcmc.burn_in_cycles",     [("1", 1), ("3", 3)]),
    }
    written: list[pathlib.Path] = []
    for axis, (key, values) in axes_b2.items():
        for value_label, value in values:
            for seed in seeds:
                p = write_one(
                    axis=axis,
                    value_label=value_label,
                    overrides={key: value},
                    seed=seed,
                    label_mode="hard",
                )
                written.append(p)

    # B4 cold-posterior sweep, hard + soft.
    for value_label, value in [("T05", 0.5), ("T15", 1.5)]:
        for seed in seeds:
            for label_mode in ["hard", "soft"]:
                p = write_one(
                    axis="temp",
                    value_label=value_label,
                    overrides={"mcmc.temperature": value},
                    seed=seed,
                    label_mode=label_mode,
                )
                written.append(p)

    print(f"Generated {len(written)} ablation configs in {OUT_DIR}")
    for p in written[:5]:
        print(f"  - {p.relative_to(REPO_ROOT)}")
    if len(written) > 5:
        print(f"  ... and {len(written) - 5} more.")


if __name__ == "__main__":
    main()
