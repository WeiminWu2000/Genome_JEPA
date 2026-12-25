"""The activity-diversity frontier: diversity plotted against activity, not against round.

Read against round number, `k1` (kept 120, 1-in-1250) looks like a much better design loop
than `d15` (kept 600, 1-in-250) -- it reaches dev oracle1 4.83 at round 3 where `d15` is at
3.41. Read against activity, `k1` is simply off the curve the other configurations lie on:
it buys that activity with 15x the 8-mer self-similarity. `w1` (kept 600, 1-in-1250)
separates the two factors and lands on `d15`'s curve, about one round ahead of it.

    python tools/frontier.py --runs d15_C_s0 w1_C_s0 k1_C_s0

Dev activity comes from screen_judge (oracle1, disjoint from the in-loop reward's split);
diversity from design_metrics (pairwise 8-mer Jaccard on a fixed 5,000-sequence prefix,
so it does not depend on pool size).
"""
import argparse, glob, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))
from common import ROOT

LABEL = {'d15': 'kept 600, 1-in-250', 'k1': 'kept 120, 1-in-1250', 'w1': 'kept 600, 1-in-1250'}


def flatten(paths):
    out = {}
    for p in paths:
        d = json.load(open(p))
        if isinstance(d.get('runs'), dict):                       # design_metrics form
            for k, v in d['runs'].items():
                if isinstance(v.get('rounds'), dict): out.setdefault(k, {}).update(v['rounds'])
        else:                                                     # screen_judge form
            for k, v in d.items():
                if k != 'seconds' and isinstance(v, dict): out.setdefault(k, {}).update(v)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', required=True)
    ap.add_argument('--dev_glob', default='results/design/*dev*.json')
    ap.add_argument('--own_glob', default='results/design/own_*.json')
    ap.add_argument('--jac_guard', type=float, default=0.10)
    a = ap.parse_args()
    dev = flatten(sorted(glob.glob(str(ROOT / a.dev_glob))))
    own = flatten(sorted(glob.glob(str(ROOT / a.own_glob))))
    print(f"{'run':<12}{'config':<22}{'r':>3}{'dev_oracle1':>13}{'jac8':>9}{'guard':>8}")
    for run in a.runs:
        cfg = LABEL.get(run.split('_')[0], '')
        for r in sorted(set(dev.get(run, {})) & set(own.get(run, {})), key=int):
            o1 = dev[run][r].get('oracle1_median'); j = own[run][r].get('pairwise_jaccard8_mean')
            if o1 is None or j is None: continue
            print(f"{run:<12}{cfg:<22}{r:>3}{o1:>13.3f}{j:>9.4f}{'ok' if j <= a.jac_guard else 'TRIP':>8}")
        print()


if __name__ == '__main__':
    main()
