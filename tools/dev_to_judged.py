"""Where the DRAKES judge's 5.560 sits on the dev oracle, fit on already-published judgements.

The dev oracle (oracle1, split O) and the DRAKES eval judge (reward_oracle_eval.ckpt) are
different models, so a dev number has to be mapped before it can be compared with DRAKES'
published 5.560. The map is fit on the d15 configuration's 99 already-judged (round, run)
points -- same in-loop scorer (reward_oracle_ft.ckpt) and same activity-diversity frontier
as w1, so it is the right reference for projecting w1.

This is a forecast, not a measurement: it never chooses which round gets judged. That stays
the mechanical guard rule, and the judge still runs once, at whatever round the rule returns.

    python tools/dev_to_judged.py
"""
import argparse, glob, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))
from common import ROOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--judged', default='results/design/drakes_d15.json')
    ap.add_argument('--dev_glob', default='results/design/*dev*.json')
    ap.add_argument('--target', type=float, default=5.560, help="DRAKES' published Pred-Activity")
    ap.add_argument('--lo', type=float, default=3.0)
    ap.add_argument('--hi', type=float, default=6.5)
    a = ap.parse_args()
    dev = {}
    for p in sorted(glob.glob(str(ROOT / a.dev_glob))):
        for k, v in json.load(open(p)).items():
            if k != 'seconds' and isinstance(v, dict): dev.setdefault(k, {}).update(v)
    J = json.load(open(ROOT / a.judged)); J = J.get('runs', J)
    X, Y = [], []
    for run, rec in J.items():
        for r, v in rec.get('rounds', {}).items():
            o1 = dev.get(run, {}).get(str(r), {}).get('oracle1_median')
            if o1 is not None and 'pred_activity_median' in v:
                X.append(o1); Y.append(v['pred_activity_median'])
    X, Y = np.array(X), np.array(Y)
    for lo, hi, tag in [(-1e9, 1e9, 'all'), (a.lo, a.hi, f'dev {a.lo}-{a.hi}')]:
        m = (X >= lo) & (X <= hi)
        s, b = np.polyfit(X[m], Y[m], 1)
        rmse = float((Y[m] - (s * X[m] + b)).std())
        print(f"{tag:<14} n={m.sum():<4} judged = {s:.3f}*dev {b:+.3f}   "
              f"r={np.corrcoef(X[m], Y[m])[0, 1]:.4f}  rmse={rmse:.3f}   "
              f"dev needed for {a.target} -> {(a.target - b) / s:.3f}")
    w = (X >= 4.5) & (X <= 5.0)
    print(f"\nobserved judged values at dev 4.5-5.0 (n={w.sum()}): "
          + ', '.join(f'{y:.2f}' for y in np.sort(Y[w]))
          + f"\n  at or above {a.target}: {int((Y[w] >= a.target).sum())}/{int(w.sum())}")


if __name__ == '__main__':
    main()
