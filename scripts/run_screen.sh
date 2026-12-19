#!/bin/bash
source ~/.bashrc >/dev/null 2>&1 || true
conda activate genome3 || exit 1
set -uo pipefail
cd "${GJ_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export CUDA_VISIBLE_DEVICES=${GPU:?} OMP_NUM_THREADS=8
NAME=$1; TF=$2
python -u src/design.py --arm B --seed 0 --out runs_screen/$NAME \
  --set rounds=20 top_frac=$TF > logs/screen_$NAME.log 2>&1
