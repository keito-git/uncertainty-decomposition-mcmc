#!/usr/bin/env bash
# run_active_learning_queue.sh - Sequential queue for  active learning
# (3 acquisitions x seed 42 with the full 20-iteration loop, ~12h estimate).
#
# Released alongside the paper "Uncertainty Decomposition via Cyclical SG-MCMC and Soft-label Learning for Subjective NLP" (arXiv:2605.24773).
#
# Plan:
#  - seed 42 first for all 3 acquisitions (BALD / entropy / random).
#  - 20 iterations of acquire_batch=500 from initial 5% (=2,170)
#    -> final labelled size ~12,170 / 43,410 = ~28%.
#  - Feature cache lives at data/processed/P1-1/features/ and is reused
#    across the 3 acquisitions (no redundant RoBERTa forward pass).
#  - seed 43 / seed 44 are scheduled by an operator decision after the
#    seed 42 results are inspected for stability.

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"
cd "${PROJECT_ROOT}"

# shellcheck disable=SC1091
source "${PROJECT_ROOT}/.venv/bin/activate"

LOCK_FILE="${PROJECT_ROOT}/.queue.lock"
LOG_DIR="${PROJECT_ROOT}/logs/al_20260426"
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

START_ALL=$(date +%s)
echo "=== AL QUEUE START $(date) ===" | tee -a "${LOG_DIR}/queue.log"

for acq in "${ACQS[@]}"; do
  CFG="${CONFIG_DIR}/c4_active_learning_${acq}_seed42.yaml"
  RUN_LOG="${LOG_DIR}/${acq}_seed42.log"
  T0=$(date +%s)
  echo "=== [${acq}_seed42] START $(date) ===" | tee -a "${LOG_DIR}/queue.log"

  CUDA_VISIBLE_DEVICES=2 python -m python.train.active_learning \
    --config "${CFG}" \
    --output "${PROJECT_ROOT}/outputs/c4_${acq}_seed42_real" \
    > "${RUN_LOG}" 2>&1 || {
      echo "[queue] AL FAILED ${acq}_seed42; see ${RUN_LOG}" | tee -a "${LOG_DIR}/queue.log"
      continue
    }
  T1=$(date +%s)
  echo "=== [${acq}_seed42] DONE in $((T1 - T0))s ===" | tee -a "${LOG_DIR}/queue.log"
done

END_ALL=$(date +%s)
echo "=== AL QUEUE DONE in $((END_ALL - START_ALL))s @ $(date) ===" | tee -a "${LOG_DIR}/queue.log"
