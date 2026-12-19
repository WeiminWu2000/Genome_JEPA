#!/bin/bash
# Round 5 (D-11): our ensemble reward model plus the KL anchor.
# usage:  GPU=0 bash run_final5.sh h1 A_0 B_0 C_0
source ~/.bashrc >/dev/null 2>&1 || true
conda activate genome3 || exit 1
set -uo pipefail
cd "${GJ_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export CUDA_VISIBLE_DEVICES=${GPU:?set GPU} OMP_NUM_THREADS=8
TAG=$1; shift
KL=${KL:-0.02}
mkdir -p logs
for pair in "$@"; do
  a=${pair%_*}; s=${pair#*_}
  OUT=runs_final/${TAG}_${a}_s${s}; mkdir -p "$OUT"
  [ -f "$OUT/adapted.pt" ] || cp runs_final/f1_${a}_s${s}/adapted.pt "$OUT/adapted.pt" || exit 1
  python -u src/design.py --arm $a --seed $s --out "$OUT" \
    --set rounds=10 top_frac=0.02 reward_backend='"own"' reward_path='"models/reward2.pt"' kl_weight=$KL \
    >> logs/final5_${TAG}_${a}_s${s}.log 2>&1
done
