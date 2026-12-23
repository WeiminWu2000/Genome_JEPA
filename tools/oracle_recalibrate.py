"""Build a corrected oracle-agreement guard from NATURAL DNA only.

The pre-registered guard flags |median(o1) - median(o2)| > 1.0 as reward hacking.
tools/oracle_calibration.py shows that natural measured enhancers in the top 1%
produce a gap of 1.67 and the top 0.1% a gap of 1.83, so the guard fires on
genuine high activity: oracle2 (a 6-mer ridge) saturates near 3 while oracle1
keeps tracking.  The guard cannot tell success from hacking.

The correction below is defined ONLY from natural dev sequences with measured
labels -- no generated sequence, no arm, no round enters it.  For a population
with oracle1 median m, natural DNA at the same oracle1 level has some oracle2
median o2_nat(m).  Hacking means oracle2 falls SHORT of that:

        shortfall(population) = o2_nat(median o1) - median o2        (one-sided)

The threshold is the natural scatter of that statistic across natural
sub-populations, not a number chosen to produce any particular round.

  python tools/oracle_recalibrate.py --out results/design/oracle_recalibration.json
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))
from common import ROOT, json_dump
from reward import OracleCNN, predict_cnn, ridge_predict

rng = np.random.default_rng(20261223)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=None)
    a = ap.parse_args()

    d = np.load(ROOT / 'data/design_dev.npz')
    s, y = d['s'], d['y'][:, 0]
    o1m = OracleCNN().cuda()
    o1m.load_state_dict(torch.load(ROOT / 'models/oracle1.pt', weights_only=True)['state'])
    o1m.eval()
    o2m = torch.load(ROOT / 'models/oracle2.pt', weights_only=True)
    p1 = predict_cnn(o1m, torch.as_tensor(s))
    p2 = ridge_predict(o2m, torch.as_tensor(s))
    print(f'natural dev: {len(s)} sequences, oracle1 range [{p1.min():.2f}, {p1.max():.2f}]')

    # --- the calibration curve: natural o2 median as a function of natural o1 median.
    # Built from populations selected the way a design loop selects: top-k by oracle1.
    pts = []
    for q in np.concatenate([np.linspace(0.0, 0.99, 34), [0.995, 0.998, 0.999]]):
        k = max(50, int(len(p1) * (1 - q)))
        idx = np.argsort(-p1)[:k]
        pts.append((float(np.median(p1[idx])), float(np.median(p2[idx]))))
    pts = np.array(sorted(pts))
    xs, ys = pts[:, 0], pts[:, 1]
    print(f'calibration spans oracle1 median {xs.min():.3f} .. {xs.max():.3f}')

    def o2_nat(m):
        """natural oracle2 median expected at oracle1 median m; flat extrapolation above the
        calibrated range, which is the CONSERVATIVE choice (it keeps the expectation high and
        so makes the shortfall larger, i.e. easier to flag)."""
        return float(np.interp(m, xs, ys))

    # --- the threshold: how much the oracle1/oracle2 relationship legitimately differs
    # between DIFFERENT populations of real DNA.  Pure resampling noise is the wrong
    # yardstick (sd 0.037): a designed population differs in composition from a natural
    # one, and that is not hacking.  So the strata below are genuinely heterogeneous real
    # DNA -- GC quintile x activity level -- which is the closest natural analogue of
    # "a population with unusual composition but real activity".
    gc = (np.isin(s, [1, 2])).mean(1)            # C,G fraction per sequence
    gcq = np.digitize(gc, np.quantile(gc, [.2, .4, .6, .8]))
    short, strata = [], []
    for g in range(5):
        for q in (0.0, 0.5, 0.8, 0.9, 0.95, 0.99):
            sel = np.where(gcq == g)[0]
            if len(sel) < 200:
                continue
            k = max(50, int(len(sel) * (1 - q)))
            idx = sel[np.argsort(-p1[sel])[:k]]
            if len(idx) < 50:
                continue
            m1, m2 = float(np.median(p1[idx])), float(np.median(p2[idx]))
            sh = o2_nat(m1) - m2
            short.append(sh)
            strata.append(dict(gc_quintile=int(g), top_q=float(q), n=int(len(idx)),
                               o1_median=m1, o2_median=m2, shortfall=float(sh)))
    short = np.array(short)
    tau = float(np.quantile(short, 0.99))
    print(f'natural heterogeneity across {len(short)} GC x activity strata: '
          f'median {np.median(short):+.3f}, sd {short.std():.3f}, '
          f'p95 {np.quantile(short, .95):+.3f}, p99 {tau:+.3f}  ->  tau = {tau:.3f}')

    # --- what the OLD guard would have done to these same natural populations
    old_trip = float(np.mean([abs(o2_nat(m) - m) > 1.0 for m in xs]))
    print(f'old guard (|o1-o2| > 1.0) fires on {old_trip:.0%} of the natural calibration points')

    out = dict(curve=dict(o1_median=[float(v) for v in xs], o2_median=[float(v) for v in ys]),
               tau=tau, tau_rule='99th percentile of the shortfall across natural GC-quintile x '
                                 'activity-level strata of real measured DNA',
               strata=strata,
               shortfall_natural=dict(median=float(np.median(short)), sd=float(short.std()),
                                      p95=float(np.quantile(short, .95)), p99=tau),
               old_guard_false_positive_rate_on_natural=old_trip,
               source='data/design_dev.npz, natural measured enhancers, disjoint from O and R',
               defined_without='any generated sequence, any arm, any round')
    if a.out:
        json_dump(out, ROOT / a.out)
        print('wrote', a.out)


if __name__ == '__main__':
    main()
