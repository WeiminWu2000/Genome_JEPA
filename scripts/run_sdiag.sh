#!/bin/bash
source ~/.bashrc >/dev/null 2>&1 || true
conda activate genome3 || exit 1
set -uo pipefail
cd "${GJ_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export CUDA_VISIBLE_DEVICES=${GPU:-0} OMP_NUM_THREADS=8 PYTHONPATH=external/pylibs
python -u src/scorer_diag.py --pool runs_final/g1_B_s0/gen_r0.jsonl.gz runs_final/g1_B_s0/gen_r3.jsonl.gz runs_final/f1_B_s0/gen_r3.jsonl.gz --out results/design/scorer_diag.json
