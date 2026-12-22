#!/bin/bash
# The DRAKES frozen judges, used exactly once per configuration at its reported round.
#   GPU=0 bash scripts/drakes_judge.sh d15 9
set -uo pipefail
source ~/.bashrc >/dev/null 2>&1 || true
conda activate "${GJ_ENV:-genome3}" || exit 1
cd "${GJ_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export CUDA_VISIBLE_DEVICES=${GPU:?set GPU} OMP_NUM_THREADS=8 PYTHONPATH=external/pylibs
TAG=$1; MAXR=$2
python -u src/drakes_eval.py --runs "runs_final/${TAG}_*" --out "results/design/drakes_${TAG}.json" \
  --n 2000 --n_motif 640 --rounds $(seq 0 $MAXR)
