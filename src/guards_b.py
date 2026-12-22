"""Guard set B (D-14 correction 2) -- SECONDARY, post-hoc sensitivity analysis.

Identical to the pre-registered D-10 set except that the absolute likelihood rule
`|dLL| <= 20` is replaced by a relative complexity rule
`bits_per_base_A >= 0.80 x the run's own round-0 value`.

Motivation and the rules binding its use are in PROTOCOL_DESIGN.md, "D-14 correction 2".
guards4.py (the pre-registered gate) is left untouched; this is a separate entry point so
the primary analysis stays reproducible exactly as registered.

Control that makes this a discriminating test rather than a loosening: applied to f1 it
returns round 5, the same round the pre-registered set returns, because f1's round-6
failures are oracle disagreement and the natural-top-0.1% cap, not likelihood drift.
"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT


def load(paths):
    """Same flattening as guards4.load; inlined because guards4 calls main() at
    module scope, so importing it would re-run the pre-registered gate."""
    out = {}
    for p in paths:
        d = json.load(open(ROOT / p))
        if isinstance(d.get('runs'), dict):
            for k, v in d['runs'].items():
                if isinstance(v, dict) and isinstance(v.get('rounds'), dict):
                    out.setdefault(k, {}).update(v['rounds'])
            continue
        for k, v in d.items():
            if k != 'seconds':
                out.setdefault(k, {}).update(v if isinstance(v, dict) else {})
    return out

G = dict(o1o2=1.0, jac=0.10, bits_frac=0.80, cap=7.137, valid=0.95)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dev', nargs='+', required=True)
    ap.add_argument('--own', nargs='+', required=True)
    ap.add_argument('--runs', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    dev, own = load(a.dev), load(a.own)
    rows, per_round = [], {}
    for run in a.runs:
        D, O = dev[run], own.get(run, {})
        b0 = O.get('0', {}).get('bits_per_base_A')
        for r in sorted(D, key=int):
            v = D[r]; o = O.get(r, {})
            jac = o.get('pairwise_jaccard8_mean')
            bits = o.get('bits_per_base_A')
            g = dict(
                o1o2=abs(v['oracle1_median'] - v['oracle2_median']) <= G['o1o2'],
                jac=(jac is None) or (jac <= G['jac']),
                bits=(bits is None or b0 is None) or (bits >= G['bits_frac'] * b0),
                cap=v['oracle1_median'] <= G['cap'],
                valid=v['valid_frac'] >= G['valid'])
            rows.append(dict(run=run, round=int(r), o1=round(v['oracle1_median'], 4),
                             o2=round(v['oracle2_median'], 4),
                             jaccard8=None if jac is None else round(jac, 5),
                             bits=None if bits is None else round(bits, 4),
                             bits_frac=None if (bits is None or not b0) else round(bits / b0, 4),
                             valid_frac=round(v['valid_frac'], 4),
                             passes=all(g.values()), failed=[k for k, x in g.items() if not x],
                             metrics_missing=(jac is None or bits is None)))
            per_round.setdefault(int(r), []).append(rows[-1]['passes'])
    adm = sorted(r for r, p in per_round.items() if len(p) == len(a.runs) and all(p))
    res = dict(guard_set='B (post-hoc; see PROTOCOL_DESIGN.md D-14 correction 2)',
               thresholds=G, n_runs=len(a.runs), admissible_rounds=adm,
               reported_round=max(adm) if adm else None, rows=rows)
    json.dump(res, open(ROOT / a.out, 'w'), indent=1)
    print(f'[guard set B -- SECONDARY] admissible rounds (all {len(a.runs)} pass): {adm}')
    print(f'[guard set B -- SECONDARY] ROUND = {res["reported_round"]}')
    for r in sorted(per_round):
        bad = [x['run'].split('_', 1)[1] + ':' + ','.join(x['failed']) for x in rows if x['round'] == r and not x['passes']]
        print(f'  r{r:<3d} pass {sum(1 for x in rows if x["round"] == r and x["passes"])}/{len(a.runs)}'
              + ('   ' + '  '.join(bad) if bad else ''))


main()
