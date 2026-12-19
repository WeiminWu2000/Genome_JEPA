#!/bin/bash
cd "${GJ_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
for i in $(seq 1 240); do
  n=$(ls runs_final/g2_{A,B,C}_s{0,1,2}/done.json 2>/dev/null | wc -l)
  [ "$n" -eq 9 ] && break
  sleep 30
done
echo "g2 done=$n, starting h1 seed 2 at $(date)"
GPU=2 setsid nohup bash run_final5.sh h1 A_2 B_2 C_2 > logs/r5_gpu2.log 2>&1 < /dev/null &
wait
