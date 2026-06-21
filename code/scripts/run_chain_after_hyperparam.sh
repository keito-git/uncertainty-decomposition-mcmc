#!/usr/bin/env bash
# run_chain_after_hyperparam.sh - Wait for the hyperparam queue's
# completion marker, then sequentially launch cold_posterior and
# active_learning queues.
#
# Released alongside the paper "Uncertainty Decomposition via Cyclical SG-MCMC and Soft-label Learning for Subjective NLP" (arXiv:2605.24773).
#
# Why: hyperparam queue was already started in the foreground session;
# to chain cold + AL we poll for the DONE marker in its queue.log.
#
# Each child queue still uses the global lock so only one runs at a
# time on GPU 2.

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"
cd "${PROJECT_ROOT}"

CHAIN_LOG="${PROJECT_ROOT}/logs/chain_20260426.log"
HYPERPARAM_LOG="${PROJECT_ROOT}/logs/ablation_20260426/queue.log"

mkdir -p "${PROJECT_ROOT}/logs"

echo "=== CHAIN RUNNER START $(date) ===" | tee -a "${CHAIN_LOG}"

# Wait until the hyperparam queue prints its DONE marker.
WAIT_S=30
echo "[chain] waiting for hyperparam queue to finish..." | tee -a "${CHAIN_LOG}"
while true; do
  if [[ -f "${HYPERPARAM_LOG}" ]] && grep -q "ABLATION HYPERPARAM QUEUE DONE" "${HYPERPARAM_LOG}"; then
    echo "[chain] hyperparam queue finished at $(date)" | tee -a "${CHAIN_LOG}"
    break
  fi
  sleep "${WAIT_S}"
done

# Phase 2: cold posterior
echo "[chain] launching cold posterior queue at $(date)" | tee -a "${CHAIN_LOG}"
bash "${PROJECT_ROOT}/python/scripts/run_cold_posterior_queue.sh" \
  || echo "[chain] cold_posterior_queue exit non-zero" | tee -a "${CHAIN_LOG}"

# Phase 3: dump all ablation runs (hyperparam + cold posterior). The
# inline dump in the train queues uses a stale --method arg in early
# runs; this consolidated pass fills in any missing predictions_valid/.
echo "[chain] launching dump_all_ablation at $(date)" | tee -a "${CHAIN_LOG}"
bash "${PROJECT_ROOT}/python/scripts/run_dump_all_ablation.sh" \
  || echo "[chain] dump_all_ablation exit non-zero" | tee -a "${CHAIN_LOG}"

# Phase 4: active learning
echo "[chain] launching active learning queue at $(date)" | tee -a "${CHAIN_LOG}"
bash "${PROJECT_ROOT}/python/scripts/run_active_learning_queue.sh" \
  || echo "[chain] active_learning_queue exit non-zero" | tee -a "${CHAIN_LOG}"

echo "=== CHAIN RUNNER DONE $(date) ===" | tee -a "${CHAIN_LOG}"
