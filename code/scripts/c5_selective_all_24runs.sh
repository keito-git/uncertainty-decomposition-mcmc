#!/bin/bash
# c5_selective_all_24runs.sh - Run C5 selective prediction for all 24 runs.
#
# For each run, we compute three rankings:
#   - epistemic       : best for proposed (real epistemic signal); for B0 epistemic=0 so AURC degenerates
#   - aleatoric       : within-member spread is the main signal for B0 (all data uncertainty)
#   - total_entropy   : H[p_bar], well-defined for everyone
#
# Released alongside the paper "Uncertainty Decomposition via Cyclical SG-MCMC and Soft-label Learning for Subjective NLP" (arXiv:2605.24773).

set -e

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"
OUTPUTS="${PROJECT_ROOT}/outputs"

run_c5() {
    local run_dir="$1"
    local key="$2"
    local in="${OUTPUTS}/${run_dir}/predictions_valid/predictions.npz"
    local out="${OUTPUTS}/${run_dir}/c5_selective_${key}.json"
    if [[ ! -f "$in" ]]; then
        echo "[skip] missing input: $in"
        return 0
    fi
    python -m python.eval.c5_selective_prediction \
        --predictions "$in" \
        --uncertainty "$in" \
        --uncertainty-key "$key" \
        --output "$out" \
        > /dev/null 2>&1
    echo "[done] $run_dir [$key]"
}

for method in B0 B1 B2 proposed_tuned; do
    for label in hard soft; do
        for seed in 42 43 44; do
            run_c5 "${method}_${label}_seed${seed}" total_entropy
            run_c5 "${method}_${label}_seed${seed}" epistemic
            run_c5 "${method}_${label}_seed${seed}" aleatoric
        done
    done
done

echo "ALL DONE."
