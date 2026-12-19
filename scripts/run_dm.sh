#!/bin/bash
source ~/.bashrc >/dev/null 2>&1 || true
conda activate genome3 || exit 1
set -uo pipefail
cd "${GJ_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export CUDA_VISIBLE_DEVICES=${GPU:?} OMP_NUM_THREADS=8
OUT=$1; shift
python -u src/design_metrics.py --runs "$@" --out "$OUT"
