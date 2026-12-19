#!/bin/bash
# exits when all round-4 g1 runs and the lambda screen have finished (or after 3 h)
cd "${GJ_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
for i in $(seq 1 360); do
  n=$(ls runs_final/g1_{A,B,C}_s{0,1,2}/done.json 2>/dev/null | wc -l)
  m=$(ls results/design/s4_kl{0.02,0.1,0.5}.json 2>/dev/null | wc -l)
  if [ "$n" -eq 9 ] && [ "$m" -eq 3 ]; then echo "ALL DONE g1=$n/9 screen=$m/3 after $((i*30))s"; exit 0; fi
  sleep 30
done
echo "TIMEOUT g1=$n/9 screen=$m/3"; exit 1
