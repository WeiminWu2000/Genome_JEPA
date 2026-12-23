"""Is the oracle-agreement guard measuring reward hacking, or just high activity?

The guard that pinned the d15 matrix to round 4 fires when the two validation
oracles disagree by more than 1.0.  That is only a hacking detector if the two
oracles AGREE on genuinely high-activity DNA.  This script checks that on the
natural dev split (chr19+chr21), which neither oracle was trained on and which
carries real measured labels, so the answer cannot depend on any of our runs.

  python tools/oracle_calibration.py --out results/design/oracle_calibration.json
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))
from common import ROOT, json_dump
from reward import OracleCNN, predict_cnn, ridge_predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', default='dev')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()

    d = np.load(ROOT / f'data/design_{a.split}.npz')
    s, y = d['s'], d['y'][:, 0]          # column 0 = HepG2, the designed-for cell line
    print(f'{a.split}: {len(s)} natural sequences with measured labels')

    o1 = OracleCNN().cuda()
    o1.load_state_dict(torch.load(ROOT / 'models/oracle1.pt', weights_only=True)['state'])
    o1.eval()
    o2 = torch.load(ROOT / 'models/oracle2.pt', weights_only=True)

    p1 = predict_cnn(o1, torch.as_tensor(s))
    p2 = ridge_predict(o2, torch.as_tensor(s))
    gap = np.abs(p1 - p2)

    # Bin by TRUE label, so the binning cannot be contaminated by either oracle.
    edges = [-99, 0, 1, 2, 3, 4, 5, 6, 99]
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (y >= lo) & (y < hi)
        if m.sum() < 20:
            continue
        rows.append(dict(label_lo=lo, label_hi=hi, n=int(m.sum()),
                         true_median=float(np.median(y[m])),
                         o1_median=float(np.median(p1[m])), o2_median=float(np.median(p2[m])),
                         gap_median=float(np.median(gap[m])), gap_mean=float(gap[m].mean()),
                         frac_gap_over_1=float((gap[m] > 1.0).mean())))

    print(f"\n{'true label':>14}{'n':>8}{'o1 med':>9}{'o2 med':>9}{'|o1-o2| med':>13}{'frac>1.0':>10}  guard")
    for r in rows:
        trip = r['gap_median'] > 1.0
        print(f"  [{r['label_lo']:>3},{r['label_hi']:>3})" + f"{r['n']:8d}{r['o1_median']:9.3f}{r['o2_median']:9.3f}"
              f"{r['gap_median']:13.3f}{r['frac_gap_over_1']:10.3f}  {'TRIPS' if trip else 'passes'}")

    # The same statistic the guard actually uses: the gap between the two MEDIANS
    # of a population, for the top-k populations a design loop would produce.
    print(f"\n  what the guard actually computes -- |median(o1) - median(o2)| of a selected population:")
    pops = []
    for q in (0.0, 0.5, 0.9, 0.99, 0.999):
        k = max(50, int(len(y) * (1 - q)))
        idx = np.argsort(-y)[:k]
        g = abs(float(np.median(p1[idx])) - float(np.median(p2[idx])))
        pops.append(dict(top_quantile=q, n=int(k), true_median=float(np.median(y[idx])),
                         o1_median=float(np.median(p1[idx])), o2_median=float(np.median(p2[idx])),
                         guard_gap=g, trips=bool(g > 1.0)))
        print(f"    natural top {100*(1-q):6.1f}%  n={k:6d}  true {np.median(y[idx]):6.3f}  "
              f"o1 {np.median(p1[idx]):6.3f}  o2 {np.median(p2[idx]):6.3f}  gap {g:6.3f}  "
              f"{'TRIPS' if g > 1.0 else 'passes'}")

    out = dict(split=a.split, n=int(len(s)), by_true_label=rows, by_top_quantile=pops,
               note='oracles trained on split O; this split is disjoint from O and from R')
    if a.out:
        json_dump(out, ROOT / a.out)
        print('\nwrote', a.out)


if __name__ == '__main__':
    main()
