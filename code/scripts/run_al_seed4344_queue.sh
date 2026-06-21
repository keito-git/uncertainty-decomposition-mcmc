#!/usr/bin/env bash
# run_al_seed4344_queue.sh - Active Learning queue for seed 43 / 44 only
# (3 acquisitions x 2 seeds = 6 runs).
#
# Mirror of run_active_learning_queue.sh but:
#   - iterates ACQS x SEEDS=(43 44)
#   - uses log dir logs/al_seed4344_20260426/
#   - acquires the same global lock (.queue.lock) so it serialises with
#     ablation / cold posterior / samples_20 queues on GPU 2.
#
# Released alongside the paper "Uncertainty Decomposition via Cyclical SG-MCMC and Soft-label Learning for Subjective NLP" (arXiv:2605.24773).

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"
cd "${PROJECT_ROOT}"

# shellcheck disable=SC1091
source "${PROJECT_ROOT}/.venv/bin/activate"

LOCK_FILE="${PROJECT_ROOT}/.queue.lock"
LOG_DIR="${PROJECT_ROOT}/logs/al_seed4344_20260426"
mkdir -p "${LOG_DIR}"

exec 9>"${LOCK_FILE}"
if ! flock -n 9; then
  echo "[queue] Another queue is running; abort." >&2
  exit 1
fi

export CUDA_VISIBLE_DEVICES=2
export PYTHONHASHSEED=0
export TOKENIZERS_PARALLELISM=false

CONFIG_DIR="${PROJECT_ROOT}/python/configs"

ACQS=(bald entropy random)
SEEDS=(43 44)

START_ALL=$(date +%s)
echo "=== AL SEED4344 QUEUE START $(date) ===" | tee -a "${LOG_DIR}/queue.log"

for seed in "${SEEDS[@]}"; do
  for acq in "${ACQS[@]}"; do
    CFG="${CONFIG_DIR}/c4_active_learning_${acq}_seed${seed}.yaml"
    if [[ ! -f "${CFG}" ]]; then
      echo "[queue] missing ${CFG}; skip" | tee -a "${LOG_DIR}/queue.log"
      continue
    fi
    OUT="${PROJECT_ROOT}/outputs/c4_${acq}_seed${seed}_real"
    RUN_LOG="${LOG_DIR}/${acq}_seed${seed}.log"
    T0=$(date +%s)
    echo "=== [${acq}_seed${seed}] START $(date) ===" \
      | tee -a "${LOG_DIR}/queue.log"

    CUDA_VISIBLE_DEVICES=2 python -m python.train.active_learning \
      --config "${CFG}" \
      --output "${OUT}" \
      > "${RUN_LOG}" 2>&1 || {
        echo "[queue] AL FAILED ${acq}_seed${seed}; see ${RUN_LOG}" \
          | tee -a "${LOG_DIR}/queue.log"
        continue
      }
    T1=$(date +%s)
    echo "=== [${acq}_seed${seed}] DONE in $((T1 - T0))s ===" \
      | tee -a "${LOG_DIR}/queue.log"
  done
done

END_ALL=$(date +%s)
echo "=== AL SEED4344 QUEUE DONE in $((END_ALL - START_ALL))s @ $(date) ===" \
  | tee -a "${LOG_DIR}/queue.log"
