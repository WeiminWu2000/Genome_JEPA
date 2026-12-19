#!/bin/bash
# usage: GPU=<idx> bash run_reward.sh <reward|oracle1|oracle2> [extra args]
source ~/.bashrc >/dev/null 2>&1 || true
conda activate genome3 || exit 1
set -euo pipefail
cd "${GJ_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export CUDA_VISIBLE_DEVICES=${GPU:?} OMP_NUM_THREADS=4
w=$1; shift
python -u src/reward.py --which $w "$@" > logs/reward_$w.log 2>&1
