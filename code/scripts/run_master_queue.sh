#!/usr/bin/env bash
# run_master_queue.sh - Master sequencer that chains the three /7/8
# queues. Each child queue acquires the global lock so only one runs at
# a time on GPU 2.
#
# Order:
#   1. hyperparam (27 runs, ~2-3h)
#   2. cold posterior (6 runs, ~25min)
#   3. active learning seed 42 x 3 acquisitions (~12h, but BALD dominates)
#
# Each child writes its own log under logs/<topic>_20260426/.
# This master writes a top-level marker per phase to logs/master.log.

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"
cd "${PROJECT_ROOT}"

MASTER_LOG="${PROJECT_ROOT}/logs/master_20260426.log"
mkdir -p "${PROJECT_ROOT}/logs"

echo "=== MASTER QUEUE START $(date) ===" | tee -a "${MASTER_LOG}"

# Phase 1: hyperparameter sensitivity
echo "[$(date)] Phase 1: hyperparam_queue start" | tee -a "${MASTER_LOG}"
bash "${PROJECT_ROOT}/python/scripts/run_ablation_hyperparam_queue.sh" \
  || echo "[master] hyperparam_queue exit non-zero" | tee -a "${MASTER_LOG}"
echo "[$(date)] Phase 1: hyperparam_queue done" | tee -a "${MASTER_LOG}"

# Phase 2: cold posterior
echo "[$(date)] Phase 2: cold_posterior_queue start" | tee -a "${MASTER_LOG}"
bash "${PROJECT_ROOT}/python/scripts/run_cold_posterior_queue.sh" \
  || echo "[master] cold_posterior_queue exit non-zero" | tee -a "${MASTER_LOG}"
echo "[$(date)] Phase 2: cold_posterior_queue done" | tee -a "${MASTER_LOG}"

# Phase 3: active learning (seed 42 first)
echo "[$(date)] Phase 3: active_learning_queue start" | tee -a "${MASTER_LOG}"
bash "${PROJECT_ROOT}/python/scripts/run_active_learning_queue.sh" \
  || echo "[master] active_learning_queue exit non-zero" | tee -a "${MASTER_LOG}"
echo "[$(date)] Phase 3: active_learning_queue done" | tee -a "${MASTER_LOG}"

echo "=== MASTER QUEUE DONE $(date) ===" | tee -a "${MASTER_LOG}"
