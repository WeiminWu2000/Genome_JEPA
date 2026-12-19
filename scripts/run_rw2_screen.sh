#!/bin/bash
source ~/.bashrc >/dev/null 2>&1 || true
conda activate genome3 || exit 1
cd "${GJ_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
while [ ! -f models/reward2.json ]; do sleep 60; done
sleep 10
export CUDA_VISIBLE_DEVICES=${GPU:-2} OMP_NUM_THREADS=8
python -u src/design.py --arm B --seed 0 --out runs_screen/s_rw2 \
  --set rounds=12 top_frac=0.02 reward_path='"models/reward2.pt"' > logs/screen_s_rw2.log 2>&1
