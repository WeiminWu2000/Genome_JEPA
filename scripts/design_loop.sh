#!/bin/bash
# The design loop of reports/REPORT_MAIN.md §5.
#
#   GPU=0 bash scripts/design_loop.sh A_0 B_0 C_0      # arm_seed pairs
#
# Domain adaptation (2 epochs on split R, sequences only) runs on first use and is
# cached as runs_final/f1_<arm>_s<seed>/adapted.pt, then 10 rounds of
# generate 30,000 -> score -> keep top 2% -> continue training on them.
set -uo pipefail
source ~/.bashrc >/dev/null 2>&1 || true
conda activate "${GJ_ENV:-genome3}" || exit 1
cd "${GJ_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export CUDA_VISIBLE_DEVICES=${GPU:?set GPU} OMP_NUM_THREADS=8

RW=models/reward.pt
[ -f "$RW" ] || { echo "missing in-loop scorer $RW -- run src/reward.py first"; exit 1; }
mkdir -p logs

for pair in "$@"; do
  a=${pair%_*}; s=${pair#*_}
  OUT=runs_final/f1_${a}_s${s}; mkdir -p "$OUT"
  python -u src/design.py --arm "$a" --seed "$s" --out "$OUT" \
    --set rounds=10 top_frac=0.02 reward_path="\"$RW\"" \
    >> "logs/f1_${a}_s${s}.log" 2>&1
done
