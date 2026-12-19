#!/bin/bash
# Round 4 (D-10): design loop driven by DRAKES' own fine-tuning reward model.
# usage:  GPU=0 bash run_final4.sh g1 A_0 B_0 C_0
#         GPU=1 KL=0.1 bash run_final4.sh g2 A_0 B_0 C_0
source ~/.bashrc >/dev/null 2>&1 || true
conda activate genome3 || exit 1
set -uo pipefail
cd "${GJ_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export CUDA_VISIBLE_DEVICES=${GPU:?set GPU} OMP_NUM_THREADS=8
FT=external/drakes_models/reward_oracle_ft.ckpt
[ -f "$FT" ] || { echo "missing $FT"; exit 1; }
TAG=$1; shift
KL=${KL:-0}
mkdir -p logs
for pair in "$@"; do
  a=${pair%_*}; s=${pair#*_}
  OUT=runs_final/${TAG}_${a}_s${s}
  mkdir -p "$OUT"
  # reuse round-3 domain adaptation verbatim (D-10); it is identical across configs for a given arm/seed
  if [ ! -f "$OUT/adapted.pt" ]; then cp runs_final/f1_${a}_s${s}/adapted.pt "$OUT/adapted.pt" || exit 1; fi
  python -u src/design.py --arm $a --seed $s --out "$OUT" \
    --set rounds=10 top_frac=0.02 reward_backend='"drakes"' reward_path="\"$FT\"" kl_weight=$KL \
    >> logs/final4_${TAG}_${a}_s${s}.log 2>&1
done
