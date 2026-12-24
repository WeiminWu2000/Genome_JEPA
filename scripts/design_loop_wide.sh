#!/bin/bash
# Protocol D-26: high selectivity at a kept-set size already known to be safe.
#
# k1 confounded two variables: it raised selectivity 1-in-250 -> 1-in-1250 by shrinking
# the kept set 600 -> 120 at a fixed 150,000-sequence pool.  Those have opposite effects.
# Selectivity accelerates the climb (k1 crosses 5.560 at round 5; d15 needs ~10 rounds),
# while a kept set of 120 over 25 epochs is what memorises -- 600 over 5 epochs never
# produces a single duplicate at any round.
#
# This separates them: keep 600 (safe) AND select 1-in-1250, by scaling the generation
# pool to 750,000 instead of shrinking the kept set.  Gradient budget per round is
# unchanged at 3,000 sample-passes; the only change from d15 is a 5x larger pool.
#
# Cost: ~100 min of generation per round, ~10 GPU-hours per run.  Run B and C in
# parallel on two GPUs for a paired seed in ~11 h wall-clock.
#
#   usage: GPU=<i> bash scripts/design_loop_wide.sh <arm> <seed>
#   e.g.   GPU=0 bash scripts/design_loop_wide.sh C 0
source ~/.bashrc >/dev/null 2>&1 || true
conda activate genome3 || exit 1
set -uo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${GPU:-0} OMP_NUM_THREADS=8 PYTHONPATH=external/pylibs
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ARM=$1
SEED=$2
OUT=runs_final/w1_${ARM}_s${SEED}
SRC=runs_final/d15_${ARM}_s${SEED}/adapted.pt
mkdir -p "$OUT" logs
# reuse d15's domain adaptation so the only difference is the generation pool
[ -f "$SRC" ] && [ ! -f "$OUT/adapted.pt" ] && cp "$SRC" "$OUT/adapted.pt"
# 750000 * 0.0008 = 600 kept, 1-in-1250, 5 epochs -> 3000 sample-passes per round
python -u src/design.py --arm "$ARM" --seed "$SEED" --out "$OUT" \
  --set rounds=5 n_gen=750000 top_frac=0.0008 round_epochs=5 gen_bs=500 \
        reward_path=\"external/drakes_models/reward_oracle_ft.ckpt\" reward_backend=\"drakes\" \
  >> logs/w1_${ARM}_s${SEED}.log 2>&1
