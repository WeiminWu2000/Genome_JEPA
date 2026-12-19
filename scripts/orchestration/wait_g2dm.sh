#!/bin/bash
for i in $(seq 1 120); do
  n=$(ssh -o BatchMode=yes -n qgpu0705 'ps -u vqc8153 -o args|grep -cE "[s]creen_judge|[d]esign_metrics"')
  h=$(ssh -o BatchMode=yes -n qgpu0705 'ls ${GJ_ROOT:-.}/runs_final/h1_{A,B,C}_s{0,1,2}/done.json 2>/dev/null|wc -l')
  [ "$n" = "0" ] && { echo "G2 DOWNSTREAM DONE after $((i*45))s ; h1_done=$h"; exit 0; }
  sleep 45
done
echo TIMEOUT
