#!/bin/bash
# Continued pre-training for one arm. Resumes automatically from runs/<config>/state.pt.
#
#   GPU=0 bash scripts/train_cpt.sh fin_B_s0      # NTP only,      500M tokens
#   GPU=1 bash scripts/train_cpt.sh fin_C_s0      # NTP + JEPA,    500M tokens
#   GPU=2 bash scripts/train_cpt.sh fin_Bcm_s0    # NTP, equal compute to C (1.237B tokens)
#
# Configurations live in configs/<name>.json.
set -euo pipefail
source ~/.bashrc >/dev/null 2>&1 || true
conda activate "${GJ_ENV:-genome3}" || exit 1
cd "${GJ_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export CUDA_VISIBLE_DEVICES=${GPU:?set GPU} OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
name=$1; shift
mkdir -p logs "runs/$name"
echo "=== $(date -Is) host=$(hostname) gpu=$GPU args=$*" >> "logs/train_$name.log"
python -u src/train.py --config "configs/$name.json" "$@" >> "logs/train_$name.log" 2>&1
