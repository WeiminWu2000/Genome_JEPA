#!/bin/bash
# One launcher for every published design configuration.
#
#   GPU=0 CFG=f1 bash scripts/design_loop.sh A_0 B_0 C_0
#
# CFG selects a row of the table below; the five rows are exactly the five
# configurations reported in reports/REPORT_FINAL.md. Arguments are ARM_SEED pairs.
set -uo pipefail
source ~/.bashrc >/dev/null 2>&1 || true
conda activate "${GJ_ENV:-genome3}" || exit 1
cd "${GJ_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export CUDA_VISIBLE_DEVICES=${GPU:?set GPU} OMP_NUM_THREADS=8

FT=external/drakes_models/reward_oracle_ft.ckpt
case "${CFG:?set CFG to one of f1 f2 g1 g2 h1}" in
  #       rounds  backend   reward model      KL
  f1) R=10; BK=own;    RW=models/reward.pt;  KL=0    ;;
  f2) R=12; BK=own;    RW=models/reward2.pt; KL=0    ;;
  g1) R=10; BK=drakes; RW=$FT;               KL=0    ;;
  g2) R=10; BK=drakes; RW=$FT;               KL=0.02 ;;
  h1) R=10; BK=own;    RW=models/reward2.pt; KL=0.02 ;;
  *)  echo "unknown CFG=$CFG"; exit 1 ;;
esac
[ -f "$RW" ] || { echo "missing reward model $RW"; exit 1; }
mkdir -p logs

for pair in "$@"; do
  a=${pair%_*}; s=${pair#*_}
  OUT=runs_final/${CFG}_${a}_s${s}; mkdir -p "$OUT"
  # g1/g2/h1 reuse f1's domain adaptation verbatim (protocol D-10): it is identical
  # across configurations for a given arm and seed, and is not a source of difference.
  if [ "$CFG" != f1 ] && [ "$CFG" != f2 ] && [ ! -f "$OUT/adapted.pt" ]; then
    cp "runs_final/f1_${a}_s${s}/adapted.pt" "$OUT/adapted.pt" || exit 1
  fi
  python -u src/design.py --arm "$a" --seed "$s" --out "$OUT" \
    --set rounds=$R top_frac=0.02 reward_backend="\"$BK\"" reward_path="\"$RW\"" kl_weight=$KL \
    >> "logs/${CFG}_${a}_s${s}.log" 2>&1
done
