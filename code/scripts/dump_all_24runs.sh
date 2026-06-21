#!/bin/bash
# dump_all_24runs.sh - Run dump_predictions.py for all 24 production runs.
#
# Released alongside the paper "Uncertainty Decomposition via Cyclical SG-MCMC and Soft-label Learning for Subjective NLP" (arXiv:2605.24773).
# Usage  : bash python/scripts/dump_all_24runs.sh [valid|test]
#
# Layout:
#   project_root  = "$PROJECT_ROOT"
#   code_root     = "$PROJECT_ROOT" (this script's caller cwd)
#   outputs       = $project_root/outputs/<run_dir>/predictions_<split>/
#
# Each run produces member_probs.npz, predictions.npz, uncertainty.json.
#
# proposed_tuned variants use last_mcmc.pt (M=30 samples) since best_mcmc.pt
# was saved at cycle 2 (M=5 samples) before the chain mixed; the last
# checkpoint matches the per-run.jsonl run_done metrics that the author cited.
# B0/B1 use best_head.pt; B2 uses best_ensemble.pt.

set -e

SPLIT=${1:-valid}
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"
OUTPUTS="${PROJECT_ROOT}/outputs"

# CUDA_VISIBLE_DEVICES is expected to be set to "2" by the caller.
if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    echo "WARNING: CUDA_VISIBLE_DEVICES is not set; the GPU guard expects 2."
fi

run_dump() {
    local method="$1"
    local config="$2"
    local run_dir="$3"
    local ckpt_name="$4"

    local ckpt="${OUTPUTS}/${run_dir}/${ckpt_name}"
    local out="${OUTPUTS}/${run_dir}/predictions_${SPLIT}"

    if [[ ! -f "$ckpt" ]]; then
        echo "[skip] missing checkpoint: $ckpt"
        return 0
    fi
    echo "[run ] ${method} ${run_dir} -> ${out}"
    python -m python.eval.dump_predictions \
        --config "$config" \
        --checkpoint "$ckpt" \
        --method "$method" \
        --split "$SPLIT" \
        --project-root "$PROJECT_ROOT" \
        --output-dir "$out" \
        --strict-gpu \
        > "${OUTPUTS}/${run_dir}/dump_${SPLIT}_stdout.log" 2>&1
    echo "[done] ${run_dir}"
}

# B0 hard / soft (3 seeds each)
for seed in 42 43 44; do
    cfg_hard="python/configs/B0.yaml"
    cfg_soft="python/configs/B0_soft.yaml"
    if [[ "$seed" == "43" ]]; then cfg_hard="python/configs/B0_seed43.yaml"; cfg_soft="python/configs/B0_soft_seed43.yaml"; fi
    if [[ "$seed" == "44" ]]; then cfg_hard="python/configs/B0_seed44.yaml"; cfg_soft="python/configs/B0_soft_seed44.yaml"; fi
    run_dump B0 "$cfg_hard" "B0_hard_seed${seed}" "best_head.pt"
    run_dump B0 "$cfg_soft" "B0_soft_seed${seed}" "best_head.pt"
done

# B1 hard / soft (3 seeds each)
for seed in 42 43 44; do
    cfg_hard="python/configs/B1.yaml"
    cfg_soft="python/configs/B1_soft.yaml"
    if [[ "$seed" == "43" ]]; then cfg_hard="python/configs/B1_seed43.yaml"; cfg_soft="python/configs/B1_soft_seed43.yaml"; fi
    if [[ "$seed" == "44" ]]; then cfg_hard="python/configs/B1_seed44.yaml"; cfg_soft="python/configs/B1_soft_seed44.yaml"; fi
    run_dump B1 "$cfg_hard" "B1_hard_seed${seed}" "best_head.pt"
    run_dump B1 "$cfg_soft" "B1_soft_seed${seed}" "best_head.pt"
done

# B2 hard / soft (3 seeds each)
for seed in 42 43 44; do
    cfg_hard="python/configs/B2.yaml"
    cfg_soft="python/configs/B2_soft.yaml"
    if [[ "$seed" == "43" ]]; then cfg_hard="python/configs/B2_seed43.yaml"; cfg_soft="python/configs/B2_soft_seed43.yaml"; fi
    if [[ "$seed" == "44" ]]; then cfg_hard="python/configs/B2_seed44.yaml"; cfg_soft="python/configs/B2_soft_seed44.yaml"; fi
    run_dump B2 "$cfg_hard" "B2_hard_seed${seed}" "best_ensemble.pt"
    run_dump B2 "$cfg_soft" "B2_soft_seed${seed}" "best_ensemble.pt"
done

# Proposed (cSG-MCMC) hard / soft using TUNED variants and last_mcmc.pt.
for seed in 42 43 44; do
    cfg_hard="python/configs/proposed_tuned.yaml"
    cfg_soft="python/configs/proposed_tuned_soft.yaml"
    if [[ "$seed" == "43" ]]; then cfg_hard="python/configs/proposed_tuned_seed43.yaml"; cfg_soft="python/configs/proposed_tuned_soft_seed43.yaml"; fi
    if [[ "$seed" == "44" ]]; then cfg_hard="python/configs/proposed_tuned_seed44.yaml"; cfg_soft="python/configs/proposed_tuned_soft_seed44.yaml"; fi
    run_dump proposed "$cfg_hard" "proposed_tuned_hard_seed${seed}" "last_mcmc.pt"
    run_dump proposed "$cfg_soft" "proposed_tuned_soft_seed${seed}" "last_mcmc.pt"
done

echo "ALL DONE."
