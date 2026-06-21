#!/bin/bash
# c3_rho_all_24runs.sh - Run C3 per-category rho for all 24 runs.
#
# Released alongside the paper "Uncertainty Decomposition via Cyclical SG-MCMC and Soft-label Learning for Subjective NLP" (arXiv:2605.24773).
# Usage  : bash python/scripts/c3_rho_all_24runs.sh
#
# Reads each run's predictions_valid/member_probs.npz and emits
# c3_per_category.json next to it. Uses the validation parquet to
# extract hard targets and the disagreement CSV for the 28-vector
# correlation. min_category_count is set to 30 by default to avoid
# noise from tiny categories like nervousness (n=8 in valid).

set -e

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"
OUTPUTS="${PROJECT_ROOT}/outputs"
HARD_VALID="${PROJECT_ROOT}/data/processed/P1-1/goemotions_validation_hard.parquet"
DIS_CSV="${PROJECT_ROOT}/data/processed/per_emotion_disagreement.csv"

run_c3() {
    local run_dir="$1"
    local in="${OUTPUTS}/${run_dir}/predictions_valid/member_probs.npz"
    local out="${OUTPUTS}/${run_dir}/c3_per_category.json"
    if [[ ! -f "$in" ]]; then
        echo "[skip] missing input: $in"
        return 0
    fi
    python -m python.eval.c3_uncertainty_decomposition \
        --member-probs "$in" \
        --hard-targets "$HARD_VALID" \
        --disagreement-csv "$DIS_CSV" \
        --output "$out" \
        --rho-threshold 0.3 \
        --min-category-count 30 \
        > /dev/null 2>&1
    echo "[done] $run_dir"
}

for method in B0 B1 B2 proposed_tuned; do
    for label in hard soft; do
        for seed in 42 43 44; do
            run_c3 "${method}_${label}_seed${seed}"
        done
    done
done

echo "ALL DONE."
