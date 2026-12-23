"""Matched-activity C-B gap.

Comparing C and B at a fixed round confounds two things: how far each arm has
climbed, and how good the climb is.  This asks a question that does not depend
on the round: at the point where C first reaches activity a*, how far behind is
B?  Both arms are read off the same judged trajectory by linear interpolation
between rounds, so a fractional round is allowed.

gap(a*) = a* - B(r*)   where   C(r*) = a*

Usage:
  python tools/matched_activity.py --drakes results/design/drakes_k1.json \
      --seeds 0 --targets 3.0 4.5 5.560
"""
import argparse, json, glob, re
import numpy as np


def load(path):
    """-> {(arm, seed): {round: pred_activity_median}}"""
    raw = json.load(open(path))
    runs = raw.get('runs', raw)
    out = {}
    for key, v in runs.items():
        if not isinstance(v, dict):
            continue
        arm, seed = v.get('arm'), v.get('seed')
        if arm is None or seed is None:
            m = re.search(r'([A-C])_s(\d+)', key)
            if not m:
                continue
            arm, seed = m.group(1), int(m.group(2))
        for rk, rv in (v.get('rounds') or {}).items():
            if isinstance(rv, dict) and 'pred_activity_median' in rv:
                out.setdefault((arm, int(seed)), {})[int(rk)] = \
                    float(rv['pred_activity_median'])
    return out


def crossing(curve, target):
    """First fractional round at which the curve reaches target, else None."""
    rs = sorted(curve)
    for a, b in zip(rs, rs[1:]):
        ya, yb = curve[a], curve[b]
        if ya < target <= yb:
            return a + (target - ya) / (yb - ya) * (b - a)
    if curve[rs[0]] >= target:
        return float(rs[0])
    return None


def at(curve, r):
    """Interpolated value at fractional round r, clipped to the observed span."""
    rs = sorted(curve)
    if r <= rs[0]:
        return curve[rs[0]]
    if r >= rs[-1]:
        return curve[rs[-1]]
    return float(np.interp(r, rs, [curve[x] for x in rs]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--drakes', required=True)
    ap.add_argument('--seeds', nargs='+', type=int, required=True)
    ap.add_argument('--targets', nargs='+', type=float,
                    default=[3.0, 4.0, 4.5, 5.0, 5.560])
    ap.add_argument('--out')
    ap.add_argument('--pooled', action='store_true',
                    help='average each arm across seeds per round first, then cross')
    a = ap.parse_args()

    cur = load(a.drakes)
    if a.pooled:
        pooled = {}
        for arm in 'ABC':
            rs = {}
            for s in a.seeds:
                for r, y in cur.get((arm, s), {}).items():
                    rs.setdefault(r, []).append(y)
            if rs:
                pooled[(arm, -1)] = {r: float(np.mean(v)) for r, v in rs.items()}
        cur, a.seeds = pooled, [-1]
    res = {'source': a.drakes, 'seeds': a.seeds,
           'pooled': bool(a.pooled), 'targets': {}}
    for t in a.targets:
        per = []
        for s in a.seeds:
            if ('C', s) not in cur or ('B', s) not in cur:
                continue
            r = crossing(cur[('C', s)], t)
            if r is None:
                per.append({'seed': s, 'C_reaches': None,
                            'C_max': max(cur[('C', s)].values())})
                continue
            b = at(cur[('B', s)], r)
            per.append({'seed': s, 'C_reaches': round(r, 3),
                        'B_at_that_round': round(b, 4),
                        'gap': round(t - b, 4)})
        got = [p['gap'] for p in per if p.get('gap') is not None]
        res['targets'][f'{t:.3f}'] = {
            'per_seed': per,
            'mean_gap': round(float(np.mean(got)), 4) if got else None,
            'n_seeds_reaching': len(got), 'n_seeds': len(per)}
    print(json.dumps(res, indent=2))
    if a.out:
        json.dump(res, open(a.out, 'w'), indent=2)


if __name__ == '__main__':
    main()
