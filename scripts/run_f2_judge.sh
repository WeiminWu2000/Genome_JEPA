#!/bin/bash
source ~/.bashrc >/dev/null 2>&1 || true
conda activate genome3 || exit 1
cd "${GJ_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
while [ $(ls runs_final/f2_*/done.json 2>/dev/null | wc -l) -lt 9 ]; do sleep 60; done
export CUDA_VISIBLE_DEVICES=${GPU:-0} OMP_NUM_THREADS=8
python -u src/screen_judge.py --runs 'runs_final/f2_*' --out results/design/f2_dev.json > logs/f2_dev.log 2>&1
echo DONE > /tmp/claude-7646/s/932423422024/scratchpad/f2_judge_done
