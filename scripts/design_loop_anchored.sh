#!/bin/bash
# Protocol D-23: high selectivity plus a KL anchor to the round-0 policy.
#
# k1 (scripts/design_loop_selective.sh) showed that keeping only 120 sequences and
# fine-tuning for 25 epochs makes the model memorise the kept set.  A KL anchor is the
# standard remedy for exactly that failure, so this sweeps its strength.
#
# The kept set stays at 120 (0.0024 x 50,000) so the collapse driver is reproduced at a
# third of k1's generation cost.  Warm-starts from k1's adapted checkpoint.
#
#   usage: GPU=<i> bash scripts/design_loop_anchored.sh <kl_weight> <tag_suffix>
#   e.g.   GPU=0 bash scripts/design_loop_anchored.sh 0.2 kl020
source ~/.bashrc >/dev/null 2>&1 || true
conda activate genome3 || exit 1
set -uo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${GPU:-0} OMP_NUM_THREADS=8 PYTHONPATH=external/pylibs
KL=$1
SUF=$2
OUT=runs_final/d23_${SUF}_C_s0
SRC=runs_final/k1_C_s0/adapted.pt
mkdir -p "$OUT" logs
# reuse the domain adaptation rather than recomputing it, so the sweep differs only in KL
[ -f "$SRC" ] && [ ! -f "$OUT/adapted.pt" ] && cp "$SRC" "$OUT/adapted.pt"
python -u src/design.py --arm C --seed 0 --out "$OUT" \
  --set rounds=5 n_gen=50000 top_frac=0.0024 round_epochs=25 gen_bs=500 kl_weight=$KL \
        reward_path=\"external/drakes_models/reward_oracle_ft.ckpt\" reward_backend=\"drakes\" \
  >> logs/d23_${SUF}.log 2>&1
