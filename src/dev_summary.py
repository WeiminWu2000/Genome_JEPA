"""Table of all dev-evaluation results (no test data)."""
import json, glob, sys
from pathlib import Path
rows = []
for f in sorted(glob.glob('results/*/*_dev.json')):
    R = json.load(open(f)); g = R['gue_linear']; d = R['drakes_linear']
    rows.append(dict(run=Path(f).parent.name, file=Path(f).stem.replace('_dev', ''), tokens=R.get('tokens', 0),
                     bpb=R.get('lm_dev', {}).get('bits_per_base', float('nan')), nll=R.get('lm_dev', {}).get('nll_per_token', float('nan')),
                     gue=g['selected_dev_mean'], gsel=g['selected'], **{t[:6]: v for t, v in g['selected_dev'].items()},
                     g12m=g['mean_dev']['12_mean'], g12l=g['mean_dev']['12_last'],
                     drk=d['selected_rec']['hepg2']['dev_pearson'], dsel=d['selected'], k562=d['selected_rec']['k562']['dev_pearson'], sknsh=d['selected_rec']['sknsh']['dev_pearson']))
keys = ['run', 'file', 'tokens', 'bpb', 'gue', 'gsel', 'emp_H3', 'emp_H4', 'human_', 'mouse_', 'g12m', 'g12l', 'drk', 'dsel', 'k562', 'sknsh']
print(' '.join(f'{k:>12}' for k in keys))
for r in rows:
    print(' '.join(f'{r[k]:>12.4f}' if isinstance(r[k], float) else f'{str(r[k])[-24:]:>12}' for k in keys))
