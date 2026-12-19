#!/bin/bash
# Round 4 lambda screen (D-10): arm B seed 0 only, judged by oracle1/oracle2 on dev.
# usage:  GPU=0 bash run_screen4.sh 0.02 0.1 0.5
source ~/.bashrc >/dev/null 2>&1 || true
conda activate genome3 || exit 1
set -uo pipefail
cd "${GJ_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export CUDA_VISIBLE_DEVICES=${GPU:?set GPU} OMP_NUM_THREADS=8
FT=external/drakes_models/reward_oracle_ft.ckpt
mkdir -p logs
for kl in "$@"; do
  OUT=runs_screen/s4_kl${kl}
  mkdir -p "$OUT"
  [ -f "$OUT/adapted.pt" ] || cp runs_final/f1_B_s0/adapted.pt "$OUT/adapted.pt" || exit 1
  python -u src/design.py --arm B --seed 0 --out "$OUT" \
    --set rounds=8 top_frac=0.02 reward_backend='"drakes"' reward_path="\"$FT\"" kl_weight=$kl \
    >> logs/screen4_kl${kl}.log 2>&1
  python -u src/screen_judge.py --runs "$OUT" --out results/design/s4_kl${kl}.json >> logs/screen4_kl${kl}.log 2>&1
done
