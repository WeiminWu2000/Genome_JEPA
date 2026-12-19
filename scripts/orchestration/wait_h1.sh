#!/bin/bash
for i in $(seq 1 90); do
  n=$(timeout 45 ssh -o BatchMode=yes -o ConnectTimeout=15 -n qgpu0705 'ps -u vqc8153 -o args|grep -cE "[s]creen_judge|[d]esign_metrics"' 2>/dev/null)
  [ "${n:-x}" = "0" ] && { echo "H1 JUDGE+METRICS DONE after $((i*40))s"; exit 0; }
  sleep 40
done
echo TIMEOUT n=$n
