#!/usr/bin/env bash
# run_dump_all_ablation.sh - Re-dump validation predictions for every
# ablation run (hyperparam + cold posterior). The queue runner inline
# dump-step uses a stale --method argument; this script is the
# definitive dump pass that runs after all training is complete.
#
# Released alongside the paper "Uncertainty Decomposition via Cyclical SG-MCMC and Soft-label Learning for Subjective NLP" (arXiv:2605.24773).
#
# Skip a run if predictions_valid/uncertainty.json already exists
# (idempotent re-runs are safe).

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"
cd "${PROJECT_ROOT}"

# shellcheck disable=SC1091
source "${PROJECT_ROOT}/.venv/bin/activate"

LOG_DIR="${PROJECT_ROOT}/logs/dump_20260426"
mkdir -p "${LOG_DIR}"

export CUDA_VISIBLE_DEVICES=2
export PYTHONHASHSEED=0
export TOKENIZERS_PARALLELISM=false

# All ablation run names (hyperparam 27 + cold posterior 6 = 33).
RUNS=(
  canonical_seed42 canonical_seed43 canonical_seed44
  alpha_5e-4_seed42 alpha_5e-4_seed43 alpha_5e-4_seed44
  alpha_1e-3_seed42 alpha_1e-3_seed43 alpha_1e-3_seed44
  cycles_4_seed42  cycles_4_seed43  cycles_4_seed44
  cycles_12_seed42 cycles_12_seed43 cycles_12_seed44
  samples_3_seed42 samples_3_seed43 samples_3_seed44
  samples_10_seed42 samples_10_seed43 samples_10_seed44
  burn_1_seed42    burn_1_seed43    burn_1_seed44
  burn_3_seed42    burn_3_seed43    burn_3_seed44
  temp_T05_seed42  temp_T05_seed43  temp_T05_seed44
  temp_T15_seed42  temp_T15_seed43  temp_T15_seed44
)

START_ALL=$(date +%s)
echo "=== DUMP ALL START $(date) ===" | tee -a "${LOG_DIR}/dump.log"

for run in "${RUNS[@]}"; do
  RUN_DIR="${PROJECT_ROOT}/outputs/ablation/proposed_tuned_${run}"
  CFG="${PROJECT_ROOT}/python/configs/ablation/${run}.yaml"
  CKPT="${RUN_DIR}/best_mcmc.pt"
  OUT_DIR="${RUN_DIR}/predictions_valid"
  RUN_LOG="${LOG_DIR}/${run}.log"

  if [[ ! -f "${CKPT}" ]]; then
    echo "[dump] no checkpoint at ${CKPT}; skip" | tee -a "${LOG_DIR}/dump.log"
    continue
  fi
  if [[ -f "${OUT_DIR}/uncertainty.json" ]]; then
    echo "[dump] ${run} already dumped; skip" | tee -a "${LOG_DIR}/dump.log"
    continue
  fi

  T0=$(date +%s)
  echo "=== [${run}] DUMP START $(date) ===" | tee -a "${LOG_DIR}/dump.log"
  CUDA_VISIBLE_DEVICES=2 python -m python.eval.dump_predictions \
    --config "${CFG}" \
    --checkpoint "${CKPT}" \
    --method proposed \
    --split valid \
    --output-dir "${OUT_DIR}" \
    > "${RUN_LOG}" 2>&1 || {
      echo "[dump] FAILED ${run}; see ${RUN_LOG}" | tee -a "${LOG_DIR}/dump.log"
      continue
    }
  T1=$(date +%s)
  echo "=== [${run}] DUMP DONE in $((T1 - T0))s ===" | tee -a "${LOG_DIR}/dump.log"
done

END_ALL=$(date +%s)
echo "=== DUMP ALL DONE in $((END_ALL - START_ALL))s @ $(date) ===" | tee -a "${LOG_DIR}/dump.log"
