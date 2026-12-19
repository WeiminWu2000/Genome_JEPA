#!/bin/bash
# usage: GPU=<idx> bash run_design.sh <arm> <seed> [extra --set args]
source ~/.bashrc >/dev/null 2>&1 || true
conda activate genome3 || exit 1
set -euo pipefail
cd "${GJ_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export CUDA_VISIBLE_DEVICES=${GPU:?} OMP_NUM_THREADS=4
arm=$1; seed=$2; shift 2
name=d_${arm}_s${seed}
mkdir -p logs runs_design
echo "=== $(date -Is) gpu=$GPU $arm seed=$seed" >> logs/design_$name.log
python -u src/design.py --arm $arm --seed $seed --out runs_design/$name "$@" >> logs/design_$name.log 2>&1
