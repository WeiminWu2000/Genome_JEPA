#!/bin/bash
source ~/.bashrc >/dev/null 2>&1 || true
conda activate genome3 || exit 1
set -uo pipefail
cd "${GJ_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export CUDA_VISIBLE_DEVICES=${GPU:?} OMP_NUM_THREADS=8
for pair in "$@"; do
  a=${pair%_*}; s=${pair#*_}
  python -u src/design.py --arm $a --seed $s --out runs_final/f2_${a}_s${s} \
    --set rounds=12 top_frac=0.02 reward_path='"models/reward2.pt"' >> logs/final3_f2_${a}_s${s}.log 2>&1
done
