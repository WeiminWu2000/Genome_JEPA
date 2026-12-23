"""Emit every number the blog page needs, straight from the result tables.

Nothing here selects a round or an arm: the round comes from the guard output
written by src/guards4.py, which is itself pre-registered.

  python tools/blog_numbers.py --tag d15            # after finalize_strong.sh
  python tools/blog_numbers.py --tag f1 --round 5   # regenerate the published page
"""
import argparse, json, os
import numpy as np, pandas as pd
from scipy.stats import ttest_rel, wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METRICS = [('pred_activity_median', 'Predicted activity', 5.560),
           ('atac_acc_pct', 'Predicted accessibility (%)', 91.9),
           ('kmer3_corr_999', '3-mer correlation', 0.886),
           ('jaspar_corr_999', 'JASPAR motif correlation', 0.910)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='d15')
    ap.add_argument('--round', type=int, default=None, help='default: read the guard output')
    ap.add_argument('--master', default=f'{ROOT}/results/tables/design_master.csv')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()

    r = a.round
    if r is None:
        g = f'{ROOT}/results/design/{a.tag}_guards.json'
        r = json.load(open(g))['reported_round']
        print(f'# reported round {r} read from {os.path.basename(g)}')

    d = pd.read_csv(a.master)
    d = d[(d.config == a.tag) & (d['round'] == r)].sort_values(['arm', 'seed'])
    if d.empty:
        raise SystemExit(f'no rows for config={a.tag} round={r}')
    seeds = sorted(set(d.seed))
    out = {'tag': a.tag, 'round': int(r), 'seeds': [int(s) for s in seeds], 'metrics': {}}

    for key, label, ref in METRICS:
        m = {}
        for arm in 'ABC':
            v = [d[(d.arm == arm) & (d.seed == s)][key] for s in seeds]
            v = [float(x.iloc[0]) for x in v if len(x)]
            m[arm] = dict(per_seed=v, mean=float(np.mean(v)), sd=float(np.std(v, ddof=1)) if len(v) > 1 else None)
        for hi, lo in (('C', 'B'), ('C', 'A'), ('B', 'A')):
            x, y = np.array(m[hi]['per_seed']), np.array(m[lo]['per_seed'])
            n = min(len(x), len(y)); x, y = x[:n], y[:n]
            diff = x - y
            rec = dict(per_seed=[float(z) for z in diff], mean=float(diff.mean()),
                       wins=int((diff > 0).sum()), n=n)
            if n >= 2:
                rec['p_ttest'] = float(ttest_rel(x, y).pvalue)
            if n >= 3:
                rec['p_wilcoxon'] = float(wilcoxon(diff).pvalue)
            m[f'{hi}-{lo}'] = rec
        m['drakes_ref'] = ref
        m['beats_drakes'] = {arm: bool(m[arm]['mean'] > ref) for arm in 'ABC'}
        out['metrics'][label] = m

    # ---- pooled across every configuration, each at its own pre-registered round ----
    # The rounds are read from the guard output, never chosen here.
    allm = pd.read_csv(a.master)
    rounds = {}
    for cfg in sorted(set(allm.config)):
        g = f'{ROOT}/results/design/{cfg}_guards.json'
        if os.path.exists(g):
            rounds[cfg] = int(json.load(open(g))['reported_round'])
    units = []
    for cfg, rr in rounds.items():
        s = allm[(allm.config == cfg) & (allm['round'] == rr)]
        for sd in sorted(set(s.seed)):
            t = s[s.seed == sd]
            rec = {'cfg': cfg, 'seed': int(sd)}
            for arm in 'ABC':
                v = t[t.arm == arm]
                if len(v):
                    for key, label, _ in METRICS:
                        rec[f'{arm}|{label}'] = float(v[key].iloc[0])
            units.append(rec)
    U = pd.DataFrame(units)
    pooled = {'rounds': rounds, 'configs': sorted(rounds), 'n_units': int(len(U)), 'metrics': {}}
    for key, label, ref in METRICS:
        pm = {'drakes_ref': ref}
        for arm in 'ABC':
            col = U.get(f'{arm}|{label}')
            vv = col.dropna().values if col is not None else np.array([])
            pm[arm] = dict(mean=float(vv.mean()) if len(vv) else None, n=int(len(vv)))
        for hi, lo in (('C', 'B'), ('C', 'A'), ('B', 'A')):
            x, y = U.get(f'{hi}|{label}'), U.get(f'{lo}|{label}')
            if x is None or y is None:
                continue
            msk = x.notna() & y.notna()
            dd = (x[msk] - y[msk]).values
            rec = dict(mean=float(dd.mean()), wins=int((dd > 0).sum()), n=int(len(dd)))
            if len(dd) >= 2:
                rec['p_ttest'] = float(ttest_rel(x[msk].values, y[msk].values).pvalue)
            if len(dd) >= 3:
                rec['p_wilcoxon'] = float(wilcoxon(dd).pvalue)
            rec['per_unit'] = [float(z) for z in dd]
            pm[f'{hi}-{lo}'] = rec
        pooled['metrics'][label] = pm
    out['pooled'] = pooled

    # ---- optional post-hoc sensitivity: guard set restricted to B and C ----
    sg = f'{ROOT}/results/design/{a.tag}_guards_bc_only.json'
    if os.path.exists(sg):
        rr = int(json.load(open(sg))['reported_round'])
        s = allm[(allm.config == a.tag) & (allm['round'] == rr)].sort_values(['arm', 'seed'])
        sens = {'round': rr, 'note': 'post-hoc: guard set restricted to the arms under comparison'}
        for key, label, ref in METRICS:
            e = {'drakes_ref': ref}
            for arm in 'ABC':
                v = s[s.arm == arm][key].values
                e[arm] = dict(mean=float(np.mean(v)), n=int(len(v)))
            x = s[s.arm == 'C'].sort_values('seed')[key].values
            y = s[s.arm == 'B'].sort_values('seed')[key].values
            dd = x - y
            e['C-B'] = dict(mean=float(dd.mean()), wins=int((dd > 0).sum()), n=int(len(dd)),
                            p_ttest=float(ttest_rel(x, y).pvalue))
            sens[label] = e
        out['sensitivity'] = sens

    txt = json.dumps(out, indent=1)
    print(txt)
    if a.out:
        open(a.out, 'w').write(txt)
        print('wrote', a.out)


if __name__ == '__main__':
    main()
