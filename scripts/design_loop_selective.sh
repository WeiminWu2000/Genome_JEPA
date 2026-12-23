#!/bin/bash
# The 5x-selectivity pilot (PROTOCOL_DESIGN.md D-20..D-22).  FALSIFIED -- kept
# because the failure is the result.
#
#   GPU=0 bash scripts/design_loop_selective.sh C 0     # arm seed
#
# Identical to scripts/design_loop_strong.sh except that top_frac drops 0.004 ->
# 0.0008 (600 kept -> 120) while round_epochs rises 5 -> 25, so the gradient
# budget per round is unchanged at 3000 sample-passes and selectivity is the only
# variable.  It warm-starts from d15's domain-adapted checkpoint, so round 0 is
# bit-identical to d15's and the two diverge only through top_frac.
#
# Outcome: 8-mer diversity collapses from round 3 in BOTH arms (Jaccard 0.149 vs
# a 0.10 threshold; 47-54% exact duplicates among 150,000 samples, reaching 98%
# by round 6), the reported round falls to 2, and the DRAKES judge was therefore
# never run on these sequences.
set -uo pipefail
source ~/.bashrc >/dev/null 2>&1 || true
conda activate "${GJ_ENV:-genome3}" || exit 1
cd "${GJ_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
a=$1; s=$2
OUT=runs_final/k1_${a}_s${s}
mkdir -p "$OUT" logs
SRC=runs_final/d15_${a}_s${s}/adapted.pt
if [ -f "$SRC" ] && [ ! -f "$OUT/adapted.pt" ]; then cp "$SRC" "$OUT/adapted.pt"; fi
export CUDA_VISIBLE_DEVICES=${GPU:?set GPU} OMP_NUM_THREADS=8
python -u src/design.py --arm "$a" --seed "$s" --out "$OUT" \
  --set rounds=6 n_gen=150000 top_frac=0.0008 round_epochs=25 gen_bs=500 \
        reward_path=\"external/drakes_models/reward_oracle_ft.ckpt\" reward_backend=\"drakes\"
