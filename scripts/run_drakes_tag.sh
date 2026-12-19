#!/bin/bash
# usage: GPU=0 bash run_drakes_tag.sh <tag> <max_round>
source ~/.bashrc >/dev/null 2>&1 || true
conda activate genome3 || exit 1
set -uo pipefail
cd "${GJ_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export CUDA_VISIBLE_DEVICES=${GPU:-0} OMP_NUM_THREADS=8 PYTHONPATH=external/pylibs
TAG=$1; MAXR=$2
python -u src/drakes_eval.py --runs "runs_final/${TAG}_*" --out "results/design/drakes_${TAG}.json" \
  --n 2000 --n_motif 640 --rounds $(seq 0 $MAXR)
