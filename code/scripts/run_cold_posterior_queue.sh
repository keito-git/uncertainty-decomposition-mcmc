#!/usr/bin/env bash
# run_cold_posterior_queue.sh - Sequential queue for  cold posterior
# temperature sweep (9 hard runs).
#
# Released alongside the paper "Uncertainty Decomposition via Cyclical SG-MCMC and Soft-label Learning for Subjective NLP" (arXiv:2605.24773).
#
# Sweep:
#  - temperature in {0.5, 1.0 [canonical], 1.5} x 3 seeds = 9 runs (hard).
# Canonical (temperature=1.0) reuses the canonical_seed4{2,3,4} runs from
# the hyperparam queue, so this queue covers ONLY the T=0.5 and T=1.5
# perturbations (6 runs).
#
# Lock-file synchronisation prevents double scheduling against the
# hyperparam queue.

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"
cd "${PROJECT_ROOT}"

# shellcheck disable=SC1091
source "${PROJECT_ROOT}/.venv/bin/activate"

LOCK_FILE="${PROJECT_ROOT}/.queue.lock"
LOG_DIR="${PROJECT_ROOT}/logs/cold_posterior_20260426"
mkdir -p "${LOG_DIR}"

exec 9>"${LOCK_FILE}"
if ! flock -n 9; then
  echo "[queue] Another queue is running; abort." >&2
  exit 1
fi

export CUDA_VISIBLE_DEVICES=2
export PYTHONHASHSEED=0
export TOKENIZERS_PARALLELISM=false

CONFIG_DIR="${PROJECT_ROOT}/python/configs/ablation"

# Cold posterior configs (6 perturbation runs, hard only as per 
# minimum). Canonical T=1.0 is reused from hyperparam canonical block.
CONFIGS=(
  temp_T05_seed42 temp_T05_seed43 temp_T05_seed44
  temp_T15_seed42 temp_T15_seed43 temp_T15_seed44
)

START_ALL=$(date +%s)
echo "=== COLD POSTERIOR QUEUE START $(date) ===" | tee -a "${LOG_DIR}/queue.log"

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

  CUDA_VISIBLE_DEVICES=2 python -m python.train.train_proposed \
    --config "${CFG}" \
    > "${RUN_LOG}" 2>&1 || {
      echo "[queue] TRAIN FAILED ${cfg_name}; see ${RUN_LOG}" | tee -a "${LOG_DIR}/queue.log"
      continue
    }

  CKPT="${RUN_DIR}/best_mcmc.pt"
  if [[ -f "${CKPT}" ]]; then
    CUDA_VISIBLE_DEVICES=2 python -m python.eval.dump_predictions \
      --config "${CFG}" \
      --checkpoint "${CKPT}" \
      --method proposed \
      --split valid \
      --output-dir "${RUN_DIR}/predictions_valid" \
      >> "${RUN_LOG}" 2>&1 || {
        echo "[queue] DUMP FAILED ${cfg_name}" | tee -a "${LOG_DIR}/queue.log"
      }
  fi

  T1=$(date +%s)
  echo "=== [${cfg_name}] DONE in $((T1 - T0))s ===" | tee -a "${LOG_DIR}/queue.log"
done

END_ALL=$(date +%s)
echo "=== COLD POSTERIOR QUEUE DONE in $((END_ALL - START_ALL))s @ $(date) ===" | tee -a "${LOG_DIR}/queue.log"
