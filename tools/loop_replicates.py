"""D-36: how much of C - B at a fixed round is the design loop alone?

Three replicates share one pair of CPT checkpoints (d15 seed 0, arms B and C).
They differ only in --design_seed, which seeds stage-1 finetuning, every
sampling call and every round's finetune.  Any spread in C - B across the three
is therefore loop noise with the checkpoints held fixed, and is directly
comparable with the spread across CPT seeds at the same round.

Reads dev oracle1 medians only; the DRAKES judges are not touched here.
"""
import argparse, json, glob, os
import numpy as np


def load_dev(paths):
    """run -> {round: oracle1_median}."""
    out = {}
    for p in paths:
        for run, rounds in json.load(open(p)).items():
            if not isinstance(rounds, dict):
                continue          # screen_judge also writes a top-level "seconds"
            d = out.setdefault(run, {})
            for r, v in rounds.items():
                d[int(r)] = v['oracle1_median']
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dev', nargs='+', required=True)
    ap.add_argument('--round', type=int, default=8)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()

    dev = load_dev(a.dev)
    R = a.round

    # loop replicates: same checkpoints (d15 seed 0), three different loop seeds
    loop = []
    for tag, cl, bl in [('d15 (design_seed 0)', 'd15_C_s0', 'd15_B_s0'),
                        ('lr3 (design_seed 3)', 'lr3_C_s0', 'lr3_B_s0'),
                        ('lr4 (design_seed 4)', 'lr4_C_s0', 'lr4_B_s0')]:
        if cl in dev and bl in dev and R in dev[cl] and R in dev[bl]:
            loop.append((tag, dev[cl][R], dev[bl][R]))

    # CPT seeds: three different checkpoint pairs, one loop seed each
    cpt = []
    for s in (0, 1, 2):
        cl, bl = f'd15_C_s{s}', f'd15_B_s{s}'
        if cl in dev and bl in dev and R in dev[cl] and R in dev[bl]:
            cpt.append((f'd15 CPT seed {s}', dev[cl][R], dev[bl][R]))

    res = {'round': R}
    for name, rows in [('loop_replicates', loop), ('cpt_seeds', cpt)]:
        if not rows:
            print(f'{name}: no data at round {R}')
            continue
        d = np.array([c - b for _, c, b in rows])
        print(f'\n=== {name} at round {R}   (dev oracle1 median)')
        print(f'{"":22}{"C":>8}{"B":>8}{"C-B":>9}')
        for (t, c, b) in rows:
            print(f'{t:22}{c:8.3f}{b:8.3f}{c - b:+9.3f}')
        sd = float(d.std(ddof=1)) if len(d) > 1 else float('nan')
        print(f'{"mean":22}{np.mean([c for _, c, _ in rows]):8.3f}'
              f'{np.mean([b for _, _, b in rows]):8.3f}{d.mean():+9.3f}'
              f'   sd {sd:.3f}  n {len(d)}')
        res[name] = dict(rows=[dict(tag=t, C=c, B=b, diff=c - b) for t, c, b in rows],
                         mean=float(d.mean()), sd=sd, n=len(d))

    if 'loop_replicates' in res and 'cpt_seeds' in res:
        ls, cs = res['loop_replicates']['sd'], res['cpt_seeds']['sd']
        print(f'\nsd(C-B) from the loop alone      : {ls:.3f}')
        print(f'sd(C-B) across CPT checkpoints   : {cs:.3f}')
        print(f'ratio loop/CPT                   : {ls / cs:.2f}')
        print('\nD-36 prediction was: near-zero mean with small spread in all three'
              '\n=> the loop erases the difference; or spread comparable to the CPT'
              '\n   spread => single-replicate signs at high activity are noise.')

    if a.out:
        json.dump(res, open(a.out, 'w'), indent=1)
        print('wrote', a.out)


if __name__ == '__main__':
    main()
