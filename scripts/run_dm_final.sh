#!/bin/bash
source ~/.bashrc >/dev/null 2>&1 || true
conda activate genome3 || exit 1
cd "${GJ_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export CUDA_VISIBLE_DEVICES=${GPU:?} OMP_NUM_THREADS=8
TAG=$1; shift
python -u src/design_metrics.py --runs "runs_final/${TAG}_*" --out results/design/own_${TAG}.json --rounds "$@" > logs/dm_${TAG}.log 2>&1
echo DONE > /tmp/claude-7646/s/932423422024/scratchpad/dm_${TAG}_done
