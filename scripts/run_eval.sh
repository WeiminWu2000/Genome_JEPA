#!/bin/bash
# usage: GPU=<idx> bash run_eval.sh <logname> <evaluate.py args...>
source ~/.bashrc >/dev/null 2>&1 || true
conda activate genome3 || exit 1
set -euo pipefail
cd "${GJ_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export CUDA_VISIBLE_DEVICES=${GPU:?} OMP_NUM_THREADS=${THREADS:-8} MKL_NUM_THREADS=${THREADS:-8} OPENBLAS_NUM_THREADS=${THREADS:-8} TOKENIZERS_PARALLELISM=false
name=$1; shift; mkdir -p logs
echo "=== $(date -Is) gpu=$GPU args=$*" >> logs/eval_$name.log
/usr/bin/time -v python -u src/evaluate.py "$@" >> logs/eval_$name.log 2>&1
