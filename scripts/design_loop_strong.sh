#!/bin/bash
# The strengthened design loop (PROTOCOL_DESIGN.md D-15).
#
#   GPU=0 bash scripts/design_loop_strong.sh A 0        # arm seed
#
# Differences from scripts/design_loop.sh: the in-loop scorer is the DRAKES
# fine-tuned activity model instead of our own CNN, and the selection pressure is
# raised from 30,000 candidates / top 2% to 150,000 / top 0.4%.  The diagnosis
# behind both changes is in D-13: the binding constraint on how far the loop can
# climb before the safeguards stop it is scorer honesty, not step size.
#
# Seed 2 runs to round 10 rather than 12; see the D-15 deviation note.  The two
# missing rounds cannot change the reported round, which is already capped at 9
# by a seed-0 run that fails the safeguards at round 10.
set -uo pipefail
source ~/.bashrc >/dev/null 2>&1 || true
conda activate "${GJ_ENV:-genome3}" || exit 1
cd "${GJ_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
a=$1; s=$2
OUT=runs_final/d15_${a}_s${s}
mkdir -p "$OUT" logs
# warm-start from the domain-adapted checkpoint of the matching baseline run
SRC=runs_final/f1_${a}_s${s}/adapted.pt
if [ -f "$SRC" ] && [ ! -f "$OUT/adapted.pt" ]; then cp "$SRC" "$OUT/adapted.pt"; fi
export CUDA_VISIBLE_DEVICES=${GPU:?set GPU} OMP_NUM_THREADS=8
if [ "$s" = "2" ]; then R=10; else R=12; fi
python -u src/design.py --arm "$a" --seed "$s" --out "$OUT" \
  --set rounds=$R n_gen=150000 top_frac=0.004 \
        reward_path=\"external/drakes_models/reward_oracle_ft.ckpt\" reward_backend=\"drakes\"
