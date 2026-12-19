#!/bin/bash
# usage: GPU=<idx> bash run_gen.sh <label> <model spec> [encoder]
source ~/.bashrc >/dev/null 2>&1 || true
conda activate genome3 || exit 1
set -euo pipefail
cd "${GJ_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export CUDA_VISIBLE_DEVICES=${GPU:?} OMP_NUM_THREADS=4
label=$1; model=$2; enc=${3:-online}
for s in 0 1 2; do
  f=results/generation/samples/${label}_s$s.jsonl.gz
  [ -f $f ] || python -u src/generate.py --model $model --encoder $enc --n 1000 --seed $s --target_bp 1000 --out $f >> logs/gen_$label.log 2>&1
done
