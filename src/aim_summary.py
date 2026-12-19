"""Aim 1 (does JEPA help?) and Aim 2 (do we match DRAKES?) across every design configuration.

Reads results/tables/design_master.csv plus the reported round of each configuration
(fixed by guards4.py under the pre-registered rules, passed in as --round tag=r).
Reports every configuration that was run. No configuration is dropped, per D-11.
"""
import argparse, json, os
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DRAKES = dict(pred_activity_median=5.560, atac_acc_pct=91.9,
              kmer3_corr_999=0.886, jaspar_corr_999=0.910)
METRICS = list(DRAKES)
LABEL = {'pred_activity_median': 'Pred-Activity', 'atac_acc_pct': 'ATAC-Acc %',
         'kmer3_corr_999': '3-mer Corr', 'jaspar_corr_999': 'JASPAR Corr'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--master', default=f'{ROOT}/results/tables/design_master.csv')
    ap.add_argument('--round', nargs='+', required=True, help='tag=r, e.g. f1=5 f2=4 g1=5')
    ap.add_argument('--out', default=f'{ROOT}/results/tables/aim_summary.json')
    a = ap.parse_args()
    rep = {k: int(v) for k, v in (s.split('=') for s in a.round)}

    df = pd.read_csv(a.master)
    out = {'reported_round': rep, 'configs': {}}

    for tag, r in rep.items():
        s = df[(df.config == tag) & (df['round'] == r)]
        if s.empty:
            print(f'{tag}: no rows at round {r}'); continue
        rec = {'round': r, 'arm_mean': {}, 'arm_std': {}, 'per_seed': {}, 'C_minus_B': {}}
        for m in METRICS:
            g = s.groupby('arm')[m]
            rec['arm_mean'][m] = {k: float(v) for k, v in g.mean().items()}
            rec['arm_std'][m] = {k: float(v) for k, v in g.std().items()}
            d = []
            for sd in sorted(s.seed.unique()):
                b = s[(s.arm == 'B') & (s.seed == sd)][m]
                c = s[(s.arm == 'C') & (s.seed == sd)][m]
                d.append(float(c.iloc[0] - b.iloc[0]) if len(b) and len(c) else np.nan)
            rec['C_minus_B'][m] = d
        rec['C_gt_B_all_seeds'] = bool(
            all(x > 0 for x in rec['C_minus_B']['pred_activity_median'] if not np.isnan(x)))
        rec['C_gt_B_n_seeds'] = int(sum(x > 0 for x in rec['C_minus_B']['pred_activity_median']
                                        if not np.isnan(x)))
        # aim 2: parity needs all four, per D-10
        par = {}
        for arm in ['A', 'B', 'C']:
            v = {m: float(s[s.arm == arm][m].mean()) for m in METRICS}
            par[arm] = {'values': v,
                        'meets': {m: bool(v[m] >= DRAKES[m]) for m in METRICS},
                        'parity_all_four': bool(all(v[m] >= DRAKES[m] for m in METRICS))}
        rec['vs_drakes'] = par
        out['configs'][tag] = rec

    with open(a.out, 'w') as f:
        json.dump(out, f, indent=1)

    print('=' * 78)
    print('AIM 1   C > B on Pred-Activity at the reported round, every paired seed')
    print('=' * 78)
    n_ok = 0
    for tag, rec in out['configs'].items():
        d = rec['C_minus_B']['pred_activity_median']
        ok = rec['C_gt_B_all_seeds']
        n_ok += ok
        print(f"  {tag} (r{rec['round']})  C-B per seed " +
              '  '.join(f'{x:+.3f}' for x in d) +
              f"   {rec['C_gt_B_n_seeds']}/3   {'MET' if ok else 'NOT MET'}")
    print(f"\n  configurations meeting the criterion: {n_ok} / {len(out['configs'])}")

    print()
    print('=' * 78)
    print('AIM 2   parity with DRAKES needs all four metrics at the reported round')
    print('=' * 78)
    print('  ' + 'config arm'.ljust(14) + ''.join(LABEL[m].rjust(15) for m in METRICS))
    print('  ' + 'DRAKES'.ljust(14) + ''.join(f'{DRAKES[m]:15.3f}' for m in METRICS))
    for tag, rec in out['configs'].items():
        for arm in ['A', 'B', 'C']:
            p = rec['vs_drakes'][arm]
            cells = ''.join(f"{p['values'][m]:14.3f}" + ('*' if p['meets'][m] else ' ')
                            for m in METRICS)
            print(f"  {tag+' '+arm:<14}{cells}  {'PARITY' if p['parity_all_four'] else ''}")
    print('\n  * = at or above DRAKES on that metric')
    print('  wrote', a.out)


if __name__ == '__main__':
    main()
