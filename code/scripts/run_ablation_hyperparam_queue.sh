#!/usr/bin/env bash
# run_ablation_hyperparam_queue.sh - Sequential queue for  hyperparameter
# sensitivity sweep (27 runs).
#
# Released alongside the paper "Uncertainty Decomposition via Cyclical SG-MCMC and Soft-label Learning for Subjective NLP" (arXiv:2605.24773).
#
# Axes (each paired against canonical baseline cycles=8, alpha_0=1e-4,
#  samples_per_cycle=5, burn_in=2):
#  - alpha_0 in {1e-4 [canonical], 5e-4, 1e-3} x 3 seeds = 9 runs
#  - num_cycles in {4, 8 [canonical], 12} x 3 seeds = 9 runs
#  - samples_per_cycle in {3, 5 [canonical], 10} x 3 seeds = 9 runs
# Total 27 runs. Note canonical (alpha=1e-4 / cycles=8 / samples=5) is the
# overlap point; we run all 27 configs as separate runs to keep each axis
# self-contained even if values overlap (this also gives the canonical
# triple 9 measurements rather than 3 -- useful for the within-canonical
# variance baseline).
#
# Lock-file synchronisation: only one queue may write to the lock file at
# a time; this prevents accidental double scheduling.
#
# Each run dumps predictions on the validation split via dump_predictions.py
# so we get per-run JSD / ECE / rho / epistemic_share immediately.

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"
cd "${PROJECT_ROOT}"

# Activate project venv (Python 3.10 + torch + transformers).
# shellcheck disable=SC1091
source "${PROJECT_ROOT}/.venv/bin/activate"

LOCK_FILE="${PROJECT_ROOT}/.queue.lock"
LOG_DIR="${PROJECT_ROOT}/logs/ablation_20260426"
mkdir -p "${LOG_DIR}"

# Acquire lock
exec 9>"${LOCK_FILE}"
if ! flock -n 9; then
  echo "[queue] Another queue is running; abort." >&2
  exit 1
fi

export CUDA_VISIBLE_DEVICES=2
export PYTHONHASHSEED=0
export TOKENIZERS_PARALLELISM=false

CONFIG_DIR="${PROJECT_ROOT}/python/configs/ablation"

# Hyperparameter sensitivity configs (27 perturbation runs).
# Canonical reference runs (proposed_tuned, alpha=1e-4 / cycles=8 / samples=5 /
# burn=2) for seeds 42/43/44 are scheduled separately via canonical block
# below so that we obtain the canonical baseline on the same hardware /
# software stack as the perturbations (avoids cross-host drift).
CONFIGS=(
  # Canonical (3 runs, treated as the reference triplet for all 4 axes)
  canonical_seed42 canonical_seed43 canonical_seed44
  # alpha_0 axis (6 perturbation runs)
  alpha_5e-4_seed42 alpha_5e-4_seed43 alpha_5e-4_seed44
  alpha_1e-3_seed42 alpha_1e-3_seed43 alpha_1e-3_seed44
  # num_cycles axis (6 perturbation runs)
  cycles_4_seed42  cycles_4_seed43  cycles_4_seed44
  cycles_12_seed42 cycles_12_seed43 cycles_12_seed44
  # samples_per_cycle axis (6 perturbation runs)
  samples_3_seed42 samples_3_seed43 samples_3_seed44
  samples_10_seed42 samples_10_seed43 samples_10_seed44
  # burn_in axis (6 perturbation runs)
  burn_1_seed42    burn_1_seed43    burn_1_seed44
  burn_3_seed42    burn_3_seed43    burn_3_seed44
)
# Total: 3 canonical + 24 perturbation = 27 runs.

START_ALL=$(date +%s)
echo "=== ABLATION HYPERPARAM QUEUE START $(date) ===" | tee -a "${LOG_DIR}/queue.log"
echo "${#CONFIGS[@]} configs to run" | tee -a "${LOG_DIR}/queue.log"

for cfg_name in "${CONFIGS[@]}"; do
  CFG="${CONFIG_DIR}/${cfg_name}.yaml"
  if [[ ! -f "${CFG}" ]]; then
    echo "[queue] missing ${CFG}; skip" | tee -a "${LOG_DIR}/queue.log"
    continue
  fi
  RUN_NAME="proposed_tuned_${cfg_name}"
  RUN_DIR="${PROJECT_ROOT}/outputs/ablation/${RUN_NAME}"
  RUN_LOG="${LOG_DIR}/${cfg_name}.log"
  T0=$(date +%s)
  echo "=== [${cfg_name}] START $(date) ===" | tee -a "${LOG_DIR}/queue.log"

  # 1) Train
  CUDA_VISIBLE_DEVICES=2 python -m python.train.train_proposed \
    --config "${CFG}" \
    > "${RUN_LOG}" 2>&1 || {
      echo "[queue] TRAIN FAILED for ${cfg_name}; see ${RUN_LOG}" | tee -a "${LOG_DIR}/queue.log"
      continue
    }

  # 2) Dump valid predictions (for JSD / ECE / rho / epistemic_share)
  CKPT="${RUN_DIR}/best_mcmc.pt"
  if [[ -f "${CKPT}" ]]; then
    CUDA_VISIBLE_DEVICES=2 python -m python.eval.dump_predictions \
      --config "${CFG}" \
      --checkpoint "${CKPT}" \
      --method proposed \
      --split valid \
      --output-dir "${RUN_DIR}/predictions_valid" \
      >> "${RUN_LOG}" 2>&1 || {
        echo "[queue] DUMP FAILED for ${cfg_name}" | tee -a "${LOG_DIR}/queue.log"
      }
  else
    echo "[queue] no checkpoint at ${CKPT}; skip dump" | tee -a "${LOG_DIR}/queue.log"
  fi

  T1=$(date +%s)
  ELAPSED=$((T1 - T0))
  echo "=== [${cfg_name}] DONE in ${ELAPSED}s ===" | tee -a "${LOG_DIR}/queue.log"
done

END_ALL=$(date +%s)
TOTAL=$((END_ALL - START_ALL))
echo "=== ABLATION HYPERPARAM QUEUE DONE in ${TOTAL}s @ $(date) ===" | tee -a "${LOG_DIR}/queue.log"
