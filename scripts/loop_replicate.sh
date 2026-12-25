#!/usr/bin/env bash
# D-36: three design-loop replicates on ONE pair of CPT checkpoints.
#
# Everything is held at the d15 setting except --design_seed, which seeds stage-1
# finetuning, every sampling call and every round's finetune.  --seed still picks
# the checkpoint, so all three replicates start from runs/fin_{B,C}_s0.
# adapted.pt is copied from the d15 run so stage 1 is byte-identical and the
# replicates differ only from round 0 onward.
#
#   bash scripts/loop_replicate.sh <design_seed> <arm> <gpu>
set -euo pipefail
DS=${1:?design_seed}; ARM=${2:?arm B or C}; GPU=${3:?gpu index}
TAG=lr${DS}_${ARM}_s0
mkdir -p runs_final/$TAG
cp -n runs_final/d15_${ARM}_s0/adapted.pt runs_final/$TAG/adapted.pt
CUDA_VISIBLE_DEVICES=$GPU PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python -u src/design.py --arm $ARM --seed 0 --design_seed $DS \
  --out runs_final/$TAG \
  --set rounds=8 n_gen=150000 top_frac=0.004 round_epochs=5 gen_bs=500 \
        reward_path="external/drakes_models/reward_oracle_ft.ckpt" reward_backend="drakes"
