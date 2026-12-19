#!/bin/bash
cd "${GJ_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
for i in $(seq 1 120); do
  n=$(ls results/design/own_g1a.json results/design/own_g1b.json results/design/own_s4.json 2>/dev/null | wc -l)
  [ "$n" -eq 3 ] && { echo "DM DONE after $((i*20))s"; exit 0; }
  sleep 20
done
echo "DM TIMEOUT n=$n"; exit 1
