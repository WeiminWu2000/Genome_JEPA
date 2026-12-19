#!/bin/bash
for i in $(seq 1 60); do
  n=$(timeout 45 ssh -o BatchMode=yes -o ConnectTimeout=15 -n qgpu0705 'ps -u vqc8153 -o args|grep -c "[d]rakes_eval"' 2>/dev/null)
  [ "${n:-x}" = "0" ] && { echo "DRAKES H1 DONE after $((i*40))s"; exit 0; }
  sleep 40
done
echo TIMEOUT n=$n
