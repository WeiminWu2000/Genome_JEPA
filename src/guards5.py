"""The D-10 guards with the oracle-agreement guard corrected (protocol D-18).

Four of the five guards are exactly as pre-registered in D-10.  Only guard 2 changes,
because tools/oracle_calibration.py showed it to be mis-specified: on NATURAL measured
enhancers the pre-registered |median(o1) - median(o2)| <= 1.0 fires at true activity 4
and above, so the natural top 1% (gap 1.67) and top 0.1% (gap 1.83) are both flagged as
"reward hacking".  Oracle2, a 6-mer ridge, saturates near 3 while oracle1 keeps tracking.
A guard that flags real high-activity DNA cannot separate success from hacking.

The corrected guard asks the question the original one meant to ask: given this
population's oracle1 level, does oracle2 fall SHORT of what natural DNA delivers there?

    shortfall = o2_nat(median o1) - median o2   <=   tau

o2_nat and tau both come from tools/oracle_recalibrate.py, fitted on natural dev
sequences with measured labels, with no generated sequence or arm involved.

  python src/guards5.py --dev ... --own ... --cal results/design/oracle_recalibration.json \
      --runs ... --out results/design/d15_guards5.json
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT
from guards4 import load, G


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dev', nargs='+', required=True)
    ap.add_argument('--own', nargs='+', required=True)
    ap.add_argument('--cal', default='results/design/oracle_recalibration.json')
    ap.add_argument('--runs', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    cal = json.load(open(ROOT / a.cal))
    xs = np.array(cal['curve']['o1_median']); ys = np.array(cal['curve']['o2_median'])
    tau = cal['tau']
    o2_nat = lambda m: float(np.interp(m, xs, ys))

    dev, own = load(a.dev), load(a.own)
    rows, per_round = [], {}
    for run in a.runs:
        D, O = dev[run], own.get(run, {})
        base = D['0']['log_lik_median']
        for r in sorted(D, key=int):
            v = D[r]; o = O.get(r, {})
            jac = o.get('pairwise_jaccard8_mean', o.get('pairwise_jaccard8'))
            short = o2_nat(v['oracle1_median']) - v['oracle2_median']
            g = dict(
                dLL=abs(v['log_lik_median'] - base) <= G['dLL'],
                o2short=short <= tau,
                jac=(jac is None) or (jac <= G['jac']),
                cap=v['oracle1_median'] <= G['cap'],
                valid=v['valid_frac'] >= G['valid'])
            rows.append(dict(run=run, round=int(r), dLL=round(v['log_lik_median'] - base, 2),
                             o1=round(v['oracle1_median'], 4), o2=round(v['oracle2_median'], 4),
                             o2_expected_natural=round(o2_nat(v['oracle1_median']), 4),
                             shortfall=round(short, 4),
                             old_gap=round(abs(v['oracle1_median'] - v['oracle2_median']), 4),
                             jaccard8=None if jac is None else round(jac, 5),
                             valid_frac=round(v['valid_frac'], 4), passes=all(g.values()),
                             failed=[k for k, x in g.items() if not x]))
            per_round.setdefault(int(r), []).append(rows[-1]['passes'])

    adm = sorted(r for r, p in per_round.items() if len(p) == len(a.runs) and all(p))
    res = dict(thresholds={**{k: G[k] for k in ('dLL', 'jac', 'cap', 'valid')}, 'o2short': tau},
               calibration=a.cal, n_runs=len(a.runs), admissible_rounds=adm,
               reported_round=max(adm) if adm else None, rows=rows)
    json.dump(res, open(ROOT / a.out, 'w'), indent=1)
    print(f'corrected oracle guard: shortfall <= {tau:.3f} (natural GC x activity heterogeneity, p99)')
    print(f'admissible rounds (all {len(a.runs)} runs pass): {adm}')
    print(f'REPORTED ROUND = {res["reported_round"]}')
    for r in sorted(per_round):
        bad = [x['run'] + ':' + ','.join(x['failed']) for x in rows if x['round'] == r and not x['passes']]
        print(f'  r{r:<3d} pass {sum(1 for x in rows if x["round"]==r and x["passes"])}/{len(a.runs)}'
              + ('   ' + '  '.join(bad) if bad else ''))


main()
