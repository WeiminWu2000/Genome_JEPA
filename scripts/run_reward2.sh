#!/bin/bash
source ~/.bashrc >/dev/null 2>&1 || true
conda activate genome3 || exit 1
cd "${GJ_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export CUDA_VISIBLE_DEVICES=${GPU:-2} OMP_NUM_THREADS=8
python -u src/reward2.py --seeds 3 --epochs 40 > logs/reward2.log 2>&1
