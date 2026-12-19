#!/bin/bash
source ~/.bashrc >/dev/null 2>&1 || true
conda activate genome3 || exit 1
set -uo pipefail
cd "${GJ_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export CUDA_VISIBLE_DEVICES=${GPU:-0} OMP_NUM_THREADS=8 PYTHONPATH=external/pylibs
python -u src/drakes_eval.py --runs 'runs_final/g1_*' --out results/design/drakes_g1.json \
  --n 2000 --n_motif 640 --rounds 0 1 2 3 4 5
