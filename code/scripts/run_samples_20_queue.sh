#!/usr/bin/env bash
# run_samples_20_queue.sh - Sample budget sensitivity (samples_per_cycle=20)
# x 3 seeds = 3 runs.
#
# Purpose
# -------
# Adds a high-end point to the samples_per_cycle axis (canonical=5, lo=3,
# mid=10, hi=20). Combined with the existing 33-run hyperparam ablation,
# this gives a 4-point "sample budget" curve that lets us claim:
#   "proposed retains its uncertainty quality even at small ensemble
#    sizes; gains saturate beyond ~10 samples/cycle".
#
# Why a separate queue file
# -------------------------
# - Keeps the original 33-run history + lockfile cleanly separated.
# - Forces the dump step to come from ``last_mcmc.pt`` (the
#   to the burn-in cycle 2 with 5 samples regardless of total budget).
#
# GPU policy
# ----------
# - CUDA_VISIBLE_DEVICES=2 is pinned at the top and on every train/dump
#   invocation. The gpu_guard will hard-fail if anything else leaks in.
# - Lock-file synchronisation prevents accidental double scheduling.
#
# Released alongside the paper "Uncertainty Decomposition via Cyclical SG-MCMC and Soft-label Learning for Subjective NLP" (arXiv:2605.24773).

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"
cd "${PROJECT_ROOT}"

# Activate project venv (Python 3.10 + torch + transformers).
# shellcheck disable=SC1091
source "${PROJECT_ROOT}/.venv/bin/activate"

LOCK_FILE="${PROJECT_ROOT}/.queue.lock"
LOG_DIR="${PROJECT_ROOT}/logs/samples_20_20260426"
mkdir -p "${LOG_DIR}"

# Acquire lock (shared with master / ablation queues to avoid overlap).
exec 9>"${LOCK_FILE}"
if ! flock -n 9; then
  echo "[queue] Another queue is running; abort." >&2
  exit 1
fi

export CUDA_VISIBLE_DEVICES=2
export PYTHONHASHSEED=0
export TOKENIZERS_PARALLELISM=false

CONFIG_DIR="${PROJECT_ROOT}/python/configs/ablation"

CONFIGS=(
  samples_20_seed42
  samples_20_seed43
  samples_20_seed44
)

START_ALL=$(date +%s)
echo "=== SAMPLES_20 QUEUE START $(date) ===" | tee -a "${LOG_DIR}/queue.log"
echo "${#CONFIGS[@]} configs to run on GPU 2 only" | tee -a "${LOG_DIR}/queue.log"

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

  # 1) Train (proposed_tuned recipe at samples_per_cycle=20).
  CUDA_VISIBLE_DEVICES=2 python -m python.train.train_proposed \
    --config "${CFG}" \
    > "${RUN_LOG}" 2>&1 || {
      echo "[queue] TRAIN FAILED for ${cfg_name}; see ${RUN_LOG}" \
        | tee -a "${LOG_DIR}/queue.log"
      continue
    }

  # 2) Dump valid predictions from last_mcmc.pt (NOT best_mcmc.pt; see
  #    the recovery log for the best-checkpoint freezing bug).
  CKPT="${RUN_DIR}/last_mcmc.pt"
  if [[ -f "${CKPT}" ]]; then
    CUDA_VISIBLE_DEVICES=2 python -m python.eval.dump_predictions \
      --config "${CFG}" \
      --checkpoint "${CKPT}" \
      --method proposed \
      --split valid \
      --output-dir "${RUN_DIR}/predictions_valid_lastmcmc" \
      >> "${RUN_LOG}" 2>&1 || {
        echo "[queue] DUMP FAILED for ${cfg_name}" \
          | tee -a "${LOG_DIR}/queue.log"
      }
  else
    echo "[queue] no checkpoint at ${CKPT}; skip dump" \
      | tee -a "${LOG_DIR}/queue.log"
  fi

  T1=$(date +%s)
  ELAPSED=$((T1 - T0))
  echo "=== [${cfg_name}] DONE in ${ELAPSED}s ===" \
    | tee -a "${LOG_DIR}/queue.log"
done

END_ALL=$(date +%s)
TOTAL=$((END_ALL - START_ALL))
echo "=== SAMPLES_20 QUEUE DONE in ${TOTAL}s @ $(date) ===" \
  | tee -a "${LOG_DIR}/queue.log"
