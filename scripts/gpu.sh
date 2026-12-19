#!/bin/bash
# Generic GPU runner: pins one GPU, activates the environment, resolves the repo root,
# and runs any module in src/ with the arguments you pass.
#
#   GPU=0 bash scripts/gpu.sh src/screen_judge.py --runs runs_final/f1_* --out results/design/f1_dev.json
#   GPU=1 bash scripts/gpu.sh src/design_metrics.py --runs runs_final/f1_A_s0 --out results/design/own_f1.json
#   GPU=2 bash scripts/gpu.sh src/drakes_eval.py --runs 'runs_final/f1_*' --out results/design/drakes_f1.json
#
# src/drakes_eval.py additionally needs the vendored gReLU/Enformer stack, which this adds to
# PYTHONPATH if present. Detach a long run with:  setsid nohup bash scripts/gpu.sh ... &
set -uo pipefail
source ~/.bashrc >/dev/null 2>&1 || true
conda activate "${GJ_ENV:-genome3}" || exit 1
cd "${GJ_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export CUDA_VISIBLE_DEVICES=${GPU:?set GPU} TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${THREADS:-8} MKL_NUM_THREADS=${THREADS:-8} OPENBLAS_NUM_THREADS=${THREADS:-8}
[ -d external/pylibs ] && export PYTHONPATH=external/pylibs${PYTHONPATH:+:$PYTHONPATH}
mkdir -p logs
exec python -u "$@"
