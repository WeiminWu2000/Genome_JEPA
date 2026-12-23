#!/bin/bash
# D-15 finalisation, run ONCE.  usage: GPU=<i> bash finalize_d15.sh
#   1. include only COMPLETE triples (all of A,B,C scored at that seed)  [protocol D-15]
#   2. primary guards (guards4) -> reported round;  secondary guards (guards_b) for the record;
#      post-hoc sensitivity guards over the two arms under comparison (protocol D-17)
#   3. DRAKES judge, exactly once, refusing to overwrite an existing verdict.  It covers rounds
#      0..JUDGE_MAX (default 10) rather than 0..R, so the sensitivity round is judged in the same
#      single invocation; both reporting rounds are on disk before it starts.
#   4. master table + aim summary
source ~/.bashrc >/dev/null 2>&1 || true
conda activate "${GJ_ENV:-genome3}" || exit 1
set -uo pipefail
cd "${GJ_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export CUDA_VISIBLE_DEVICES=${GPU:-0}

RUNS=""
for s in 0 1 2; do
  ok=1
  for a in A B C; do [ -f "results/design/d15_dev_d15_${a}_s${s}.json" ] || ok=0; done
  if [ $ok -eq 1 ]; then
    for a in A B C; do RUNS="$RUNS d15_${a}_s${s}"; done
    echo "seed $s: COMPLETE triple -> included"
  else
    echo "seed $s: incomplete -> EXCLUDED (protocol D-15)"
  fi
done
[ -z "$RUNS" ] && { echo "no complete triple; nothing to finalise"; exit 1; }
echo "included runs:$RUNS"

echo; echo "=== PRIMARY guards (five pre-registered) ==="
python src/guards4.py --dev results/design/d15_dev_*.json --own results/design/own_d15_*.json \
  --runs $RUNS --out results/design/d15_guards.json || exit 1
echo; echo "=== SECONDARY guards (set B, post-hoc) ==="
python src/guards_b.py --dev results/design/d15_dev_*.json --own results/design/own_d15_*.json \
  --runs $RUNS --out results/design/d15_guards_b.json

echo; echo "=== SENSITIVITY guards (B and C only, POST-HOC, protocol D-17) ==="
python src/guards4.py --dev results/design/d15_dev_*.json --own results/design/own_d15_*.json \
  --runs $(echo $RUNS | tr ' ' '\n' | grep -v '_A_' | tr '\n' ' ') \
  --out results/design/d15_guards_bc_only.json

R=$(python -c "import json;print(json.load(open('results/design/d15_guards.json'))['reported_round'])")
RS=$(python -c "import json;print(json.load(open('results/design/d15_guards_bc_only.json'))['reported_round'])")
echo; echo "REPORTED ROUND (primary) = $R ; sensitivity round = $RS"

if [ -f results/design/drakes_d15.json ]; then
  echo "REFUSING to re-run the judge: results/design/drakes_d15.json already exists."
  echo "The judge is used exactly once (protocol D-15).  Delete it only if it is a known bad run."
else
  echo; echo "=== DRAKES judge, rounds 0..${JUDGE_MAX:-10}, ONE run ==="
  GPU=${GPU:-0} bash scripts/drakes_judge.sh d15 "${JUDGE_MAX:-10}" || exit 1
fi

echo; echo "=== tables ==="
python src/master_table.py --tags f1 f2 g1 g2 h1 d15 || exit 1
python src/aim_summary.py --round f1=5 f2=4 g1=5 g2=5 h1=4 d15=$R \
  --out results/tables/aim_summary_with_d15.json
python tools/blog_numbers.py --tag d15 --out results/tables/blog_numbers_d15.json > /dev/null
echo; echo "FINALISED.  primary round $R, sensitivity round $RS"
