#!/bin/bash
# Sequential queue runner for proposed_tuned (alpha_0=1e-4, num_cycles=8).
# ----------------------------------------------------------------------------
# Released alongside the paper "Uncertainty Decomposition via Cyclical SG-MCMC and Soft-label Learning for Subjective NLP" (arXiv:2605.24773).
# Purpose: Run the tuned proposed cSG-MCMC sweep on GPU 2 only, in
#          strict sequence (never in parallel). A lock file prevents
#          accidental double-invocation; if another queue is already
#          holding the lock, this script exits non-zero without
#          touching any run directory.
#
# Lock-file semantics:
#   LOCK_FILE = /tmp/proposed_tuned_queue.lock
#   - acquire:  `set -C` + redirect creates the file atomically; fails
#               if it already exists (no clobber).
#   - release:  `trap ... EXIT` removes the lock on any exit path
#               (normal, error, or signal). We also record the PID
#               so an operator can sanity check an orphaned lock.
#
# Invocation:
#   nohup bash "$PROJECT_ROOT"/python/scripts/run_proposed_tuned_queue.sh \
#     > "$PROJECT_ROOT"/nohup_proposed_tuned.log 2>&1 &
#
# Non-goals:
#   - no retry loop  (a single run failure stops the queue).
#   - no parallelism (GPU 2 budget must be respected).
#   - no eval dispatch (val_epoch is emitted inline by train_proposed.py).
#
# Review-robustness guardrails:
#   - CUDA_VISIBLE_DEVICES=2 pinned at the top; never overridden.
#   - No touching of data/raw/ (train_proposed.py reads from
#   - Failure of any single run propagates (`set -e`) so operators
#     see the problem immediately instead of silently proceeding.
# ----------------------------------------------------------------------------
set -euo pipefail

# Default PROJECT_ROOT to the repository root (script lives in python/scripts/).
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"

LOCK_FILE="/tmp/proposed_tuned_queue.lock"

# Atomically acquire the lock. Using `set -C` (noclobber) + shell
# redirect is POSIX-safe and does NOT depend on flock(1) being
# installed; this matches the review-robust "minimal dependency"
# posture for the dssv01 host.
set -C
{ echo "pid=$$"; date; } > "${LOCK_FILE}" || {
  echo "[queue] FATAL: lock held at ${LOCK_FILE}; abort."
  exit 2
}
set +C

# Ensure the lock is always removed on exit / error / signal.
trap 'rc=$?; rm -f "${LOCK_FILE}"; echo "[queue] trap exit rc=$rc"; exit $rc' EXIT

cd "$PROJECT_ROOT"
export HF_HUB_DISABLE_XET=1
export CUDA_VISIBLE_DEVICES=2

OUT_ROOT="${PROJECT_ROOT}/outputs"

# Order follows investigation priority:
#   (1) hard seed=42 first to replicate/compare to the alpha_0=5e-4
#       audit run; if epistemic_share plummets, the 0.76 result was an
#       artefact and we document it faithfully.
#   (2) hard seed=43,44 for seed-variance of the tuned finding.
#   (3) soft seed=42,43,44 in the same order for the 2x2 completeness.
CONFIGS=(
  "proposed_tuned.yaml           proposed_tuned_hard_seed42"
  "proposed_tuned_seed43.yaml    proposed_tuned_hard_seed43"
  "proposed_tuned_seed44.yaml    proposed_tuned_hard_seed44"
  "proposed_tuned_soft.yaml      proposed_tuned_soft_seed42"
  "proposed_tuned_soft_seed43.yaml  proposed_tuned_soft_seed43"
  "proposed_tuned_soft_seed44.yaml  proposed_tuned_soft_seed44"
)

for entry in "${CONFIGS[@]}"; do
  cfg="${entry%% *}"
  outname="$(echo "$entry" | awk '{print $NF}')"
  cfg_path="python/configs/${cfg}"
  out_dir="${OUT_ROOT}/${outname}"

  if [[ ! -f "${cfg_path}" ]]; then
    echo "[queue] FATAL: missing config ${cfg_path}"
    exit 3
  fi

  if [[ -f "${out_dir}/run.jsonl" ]] && grep -q '"msg": "run_done"' "${out_dir}/run.jsonl"; then
    echo "=== [$(date +%H:%M:%S)] SKIP  ${outname} (run_done already present) ==="
    continue
  fi

  echo "=== [$(date +%H:%M:%S)] START ${outname} (cfg=${cfg_path}) ==="
  .venv/bin/python -m python.train.train_proposed \
    --config "${cfg_path}" \
    --project-root "$PROJECT_ROOT" \
    --output-dir "${out_dir}" 2>&1 | tail -5
  echo "=== [$(date +%H:%M:%S)] DONE  ${outname} ==="
done

echo "=== ALL_PROPOSED_TUNED_DONE @ $(date) ==="
