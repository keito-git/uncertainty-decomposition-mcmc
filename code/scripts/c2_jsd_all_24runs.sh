#!/bin/bash
# c2_jsd_all_24runs.sh - Run C2 soft-label JSD/KL/TV reproduction for
# all 24 runs against the validation soft parquet.
#
# Released alongside the paper "Uncertainty Decomposition via Cyclical SG-MCMC and Soft-label Learning for Subjective NLP" (arXiv:2605.24773).
# Usage  : bash python/scripts/c2_jsd_all_24runs.sh

set -e

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"
OUTPUTS="${PROJECT_ROOT}/outputs"
SOFT_VALID="${PROJECT_ROOT}/data/processed/P1-1/goemotions_validation_soft.parquet"

run_c2() {
    local run_dir="$1"
    local in="${OUTPUTS}/${run_dir}/predictions_valid/predictions.npz"
    local out="${OUTPUTS}/${run_dir}/c2_jsd.json"
    if [[ ! -f "$in" ]]; then
        echo "[skip] missing input: $in"
        return 0
    fi
    python -m python.eval.c2_soft_label_reproduction \
        --predictions "$in" \
        --targets "$SOFT_VALID" \
        --output "$out" \
        > /dev/null 2>&1
    echo "[done] $run_dir"
}

for method in B0 B1 B2 proposed_tuned; do
    for label in hard soft; do
        for seed in 42 43 44; do
            run_c2 "${method}_${label}_seed${seed}"
        done
    done
done

echo "ALL DONE."
