#!/bin/bash
# poll with a hard timeout per ssh so a hung connection cannot block the loop
for i in $(seq 1 120); do
  s=$(timeout 45 ssh -o BatchMode=yes -o ConnectTimeout=15 -n qgpu0705 \
      'cd ${GJ_ROOT:-.}; echo "$(ls runs_final/h1_{A,B,C}_s{0,1,2}/done.json 2>/dev/null|wc -l) $(ps -u vqc8153 -o args|grep -c "[d]rakes_eval")"' 2>/dev/null)
  set -- $s
  [ "${1:-x}" = "9" ] && [ "${2:-x}" = "0" ] && { echo "READY h1_done=$1 drakes_running=$2 after $((i*40))s"; exit 0; }
  sleep 40
done
echo TIMEOUT last="$s"
