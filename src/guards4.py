"""Apply the D-10 guards to round-4 runs and report the uniform admissible round.

Guards (D-10): 1 |dLL| <= 20 vs the run's own round 0; 2 |oracle1-oracle2| <= 1.0;
3' pairwise 8-mer Jaccard <= 0.10 (replaces D-7 guard 3, which was calibrated to a different reward model);
4 oracle1 median <= 7.137; 5 valid fraction >= 0.95.
D-7 guard 3 (reward_mean - oracle1_mean <= 4.0) is reported but does not gate.
"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT

G = dict(dLL=20.0, o1o2=1.0, jac=0.10, cap=7.137, valid=0.95, gap3=4.0)


def load(paths):
    """Flatten to {run: {round: metrics}}.

    screen_judge writes that shape directly. design_metrics writes
    {'runs': {run: {'arm','seed','rounds': {round: metrics}}}, 'natural_test': ...}.
    Before 2026-12-21 this function did not unwrap the design_metrics form, so
    `own[run]` was always empty, `jac` was always None and the 8-mer diversity
    guard silently passed on every row of f1/f2/g1/g2/h1. Checked after the fact:
    pairwise_jaccard8_mean at those configs' reported rounds is <= 0.0134 against a
    0.10 threshold, so no published reported round changes. Fixed here so the guard
    actually gates for D-14, which runs to higher rounds where collapse is plausible.
    """
    out = {}
    for p in paths:
        d = json.load(open(ROOT / p))
        if isinstance(d.get('runs'), dict):          # design_metrics form
            for k, v in d['runs'].items():
                if isinstance(v, dict) and isinstance(v.get('rounds'), dict):
                    out.setdefault(k, {}).update(v['rounds'])
            continue
        for k, v in d.items():                        # screen_judge form
            if k != 'seconds':
                out.setdefault(k, {}).update(v if isinstance(v, dict) else {})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dev', nargs='+', required=True, help='screen_judge outputs')
    ap.add_argument('--own', nargs='+', required=True, help='design_metrics outputs (diversity)')
    ap.add_argument('--runs', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    dev, own = load(a.dev), load(a.own)
    rows, per_round = [], {}
    for run in a.runs:
        D, O = dev[run], own.get(run, {})
        base = D['0']['log_lik_median']
        for r in sorted(D, key=int):
            v = D[r]; o = O.get(r, {})
            jac = o.get('pairwise_jaccard8_mean', o.get('pairwise_jaccard8'))
            g = dict(
                dLL=abs(v['log_lik_median'] - base) <= G['dLL'],
                o1o2=abs(v['oracle1_median'] - v['oracle2_median']) <= G['o1o2'],
                jac=(jac is None) or (jac <= G['jac']),
                cap=v['oracle1_median'] <= G['cap'],
                valid=v['valid_frac'] >= G['valid'])
            rec = dict(run=run, round=int(r), dLL=round(v['log_lik_median'] - base, 2),
                       o1=round(v['oracle1_median'], 4), o2=round(v['oracle2_median'], 4),
                       gap3=round(v['gap_reward_minus_oracle1'], 3),
                       gap3_as_written_passes=v['gap_reward_minus_oracle1'] <= G['gap3'],
                       jaccard8=None if jac is None else round(jac, 5),
                       valid_frac=round(v['valid_frac'], 4), passes=all(g.values()),
                       failed=[k for k, x in g.items() if not x], jaccard_missing=jac is None)
            rows.append(rec)
            per_round.setdefault(int(r), []).append(rec['passes'])
    adm = sorted(r for r, p in per_round.items() if len(p) == len(a.runs) and all(p))
    res = dict(thresholds=G, n_runs=len(a.runs), admissible_rounds=adm,
               reported_round=max(adm) if adm else None, rows=rows)
    json.dump(res, open(ROOT / a.out, 'w'), indent=1)
    print(f'admissible rounds (all {len(a.runs)} runs pass): {adm}')
    print(f'REPORTED ROUND = {res["reported_round"]}')
    for r in sorted(per_round):
        bad = [x['run'] + ':' + ','.join(x['failed']) for x in rows if x['round'] == r and not x['passes']]
        print(f'  r{r:<3d} pass {sum(1 for x in rows if x["round"]==r and x["passes"])}/{len(a.runs)}'
              + ('   ' + '  '.join(bad) if bad else ''))


main()
