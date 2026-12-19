#!/bin/bash
cd "${GJ_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
for i in $(seq 1 400); do
  g=$(ssh -o BatchMode=yes -n qgpu0705 'ls ${GJ_ROOT:-.}/runs_final/g2_{A,B,C}_s{0,1,2}/done.json 2>/dev/null|wc -l')
  h=$(ssh -o BatchMode=yes -n qgpu0705 'ls ${GJ_ROOT:-.}/runs_final/h1_{A,B,C}_s{0,1,2}/done.json 2>/dev/null|wc -l')
  [ "$g" = "9" ] && [ "$h" = "9" ] && { echo "ALL RUNS DONE g2=$g h1=$h after $((i*60))s"; exit 0; }
  sleep 60
done
echo "TIMEOUT g2=$g h1=$h"; exit 1
