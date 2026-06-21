# Uncertainty Decomposition via Cyclical SG-MCMC and Soft-label Learning for Subjective NLP

This repository accompanies the paper
**"Uncertainty Decomposition via Cyclical SG-MCMC and Soft-label
Learning for Subjective NLP"**.

**arXiv**: [https://arxiv.org/abs/2605.24773](https://arxiv.org/abs/2605.24773)

## Project overview

We propose a **cyclical stochastic-gradient MCMC (cSG-MCMC) classifier head**
on top of a frozen RoBERTa-base backbone for fine-grained emotion
classification on **GoEmotions** (28 categories). The contribution is
a new evaluation framework for predictive uncertainty under annotator
disagreement, rather than an accuracy / F1 leaderboard entry. Accuracy
and macro-F1 are reported only as a sanity check.

This is a **code-only** release. The dataset, trained checkpoints,
prediction dumps, aggregated CSVs, and figure PDFs are **not shipped**
and must be regenerated locally by following the commands below. See
the accompanying paper for full methodological detail.

## Setup

Verified environment: Python 3.11.x, PyTorch 2.5.1, CUDA 12.1, cuDNN
9.1.0, single NVIDIA H100 NVL (also reproducible on A100 80 GiB or
RTX 3090/4090 24 GiB at smaller batch size). CPU dry-run is supported
on macOS arm64 / Linux x86_64.

```bash
# 1. Create a fresh virtual environment
python -m venv .venv
source .venv/bin/activate

# 2. Install pinned non-torch dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 3. Install the CUDA-matched torch wheel (GPU host)
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
# or (CPU dry-run only):
# pip install torch==2.5.1

# 4. Sanity check
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
pytest -q code/tests
```

## Data acquisition

GoEmotions is **not redistributed** with this repository. It is
downloaded from the HuggingFace `datasets` hub on demand; the user is
responsible for accepting the upstream licence (Apache 2.0).

```bash
python -m code.data.build_goemotions --output-dir data/processed/P1-1
```

This writes parquet files under `data/processed/P1-1/` with the
canonical 43,410 / 5,426 / 5,427 train / valid / test split, plus the
auxiliary `per_emotion_disagreement.csv` used by the C3 correlation
analysis. The build is deterministic and idempotent.

## Reproduction commands

The single sequence below reproduces a representative training run of
the proposed method (canonical hyperparameters, seed 42) and runs the
core evaluation pipelines on its outputs:

```bash
# 1. Environment + data (see above)

# 2. Train proposed (canonical hyper-params), seed 42
python -m code.train.train_proposed \
    --config configs/proposed_tuned.yaml \
    --project-root .

# 3. Dump predictions
python -m code.eval.dump_predictions --run outputs/<run-dir>

# 4. Evaluate
python -m code.eval.c2_soft_label_reproduction --run outputs/<run-dir>
python -m code.eval.c3_uncertainty_decomposition --run outputs/<run-dir>
python -m code.eval.c5_selective_prediction      --run outputs/<run-dir>
```

The full `4 method x 2 label-mode x 3 seed` main grid (24 runs) is
dispatched by `code/scripts/run_master_queue.sh`. Seed-variant configs
can be created by copying a base config and changing the `seed` and
`output_dir` fields. Ablation configs can be regenerated using
`code/scripts/b2_b4_generate_ablation_configs.py`. Per-seed aggregation
and effect-size CSVs are produced by
`code.scripts.aggregate_ablation_hyperparam` and
`code.scripts.compute_effect_sizes`.

### Reproducibility notes

- All training scripts call `torch.use_deterministic_algorithms(True)`
  and seed PyTorch / NumPy / Python `random` / HuggingFace data loader
  from the same seed value (42, 43, 44; `PYTHONHASHSEED=42`).
- Each run directory writes a per-run `env_manifest.json` (package
  hashes, dataset SHA, GPU properties, full configuration YAML),
  `predictions.npz`, and `member_probs.npz` (where M > 1).
- **Ablation runs that target the posterior tail** (cycles, samples
  M, temperature) must be dumped from `last_mcmc.pt`, not
  `best_mcmc.pt`, otherwise the dumped predictions collapse the
  ensemble to a single converged checkpoint. The ablation queue
  scripts pass `--checkpoint last_mcmc.pt` by default.

## Repository layout

```
mcmc_emotion_release/
|-- README.md           # this file
|-- LICENSE             # MIT
|-- .gitignore
|-- requirements.txt    # pinned non-torch deps
|-- configs/            # YAML configs (base configs; override seed for multi-seed runs)
`-- code/
    |-- analyze_*.py    # standalone GoEmotions annotation analysis scripts
    |-- data/           # GoEmotions loader + parquet builder
    |-- train/          # train_B0/B1/B2/proposed.py, active_learning.py
    |-- eval/           # c1..c6 evaluation pipelines + dump_predictions.py
    |-- scripts/        # aggregation, effect sizes, T-scaling, run-index
    |-- utils/          # gpu_guard, env_log, seed_utils, logger
    `-- tests/          # unit-test suite (6 modules)
```

Each package ships re-exports via its ``__init__.py`` so callers can write
e.g. ``from code.eval import bootstrap_ci`` or ``from code.utils import
set_all_seeds`` directly.

## Citation

```bibtex
@article{inoshita2026uncertainty,
  title   = {Uncertainty Decomposition via Cyclical {SG-MCMC} and
             Soft-label Learning for Subjective {NLP}},
  author  = {Inoshita, Keito and Zhou, Jianfeng},
  journal = {arXiv preprint arXiv:2605.24773},
  year    = {2026},
  url     = {https://arxiv.org/abs/2605.24773}
}
```

## License

MIT (see `LICENSE`).
