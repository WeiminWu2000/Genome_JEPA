#!/bin/bash
# usage: GPU=<idx> bash run_train.sh <config-name> [extra train.py args...]   (resumes automatically)
source ~/.bashrc >/dev/null 2>&1 || true
conda activate genome3 || exit 1
set -euo pipefail
cd "${GJ_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export CUDA_VISIBLE_DEVICES=${GPU:?} OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
name=$1; shift
mkdir -p logs runs/$name
echo "=== $(date -Is) host=$(hostname) gpu=$GPU args=$*" >> logs/train_$name.log
python -u src/train.py --config configs/$name.json "$@" >> logs/train_$name.log 2>&1
