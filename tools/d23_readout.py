"""D-23 primary readout, exactly as pre-registered.

Primary: pairwise_jaccard8_mean at rounds 3 and 4 against the 0.10 safeguard
threshold, and exact_duplicate_frac over the same rounds, for kl_weight
0.0 / 0.02 / 0.2.  Secondary: does the reward still climb under the anchor.

Control: the kl=0.0 run must reproduce the k1 collapse at the reduced
generation budget.  If it does not, the cheap configuration is not a valid
stand-in for k1 and nothing here transfers.

No DRAKES judge is run on these sequences (pre-registered).
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))
from common import ROOT

JAC = 0.10
SUF = [('kl000', 0.0), ('kl002', 0.02), ('kl020', 0.2)]


def flat(path):
    d = json.load(open(ROOT / path))
    out = {}
    if isinstance(d.get('runs'), dict):
        for k, v in d['runs'].items():
            if isinstance(v.get('rounds'), dict):
                out.setdefault(k, {}).update(v['rounds'])
    else:
        for k, v in d.items():
            if k != 'seconds':
                out.setdefault(k, {}).update(v)
    return out


def main():
    own, dev = {}, {}
    for s, _ in SUF:
        own.update(flat(f'results/design/own_d23_{s}.json'))
        dev.update(flat(f'results/design/d23_dev_{s}.json'))

    # k1 reference rows for the control check (same driver, 3x the generation budget)
    k1o = flat('results/design/own_k1_C_s0.json')['k1_C_s0']
    k1d = flat('results/design/k1_dev_k1_C_s0.json')['k1_C_s0']

    rounds = sorted({int(r) for v in own.values() for r in v})
    print(f'D-23  arm C, seed 0, kl_weight sweep.  threshold jac <= {JAC}\n')

    print('pairwise_jaccard8_mean   (diversity; collapse = large)')
    hdr = '  run'.ljust(22) + ''.join(f'r{r}'.rjust(10) for r in rounds)
    print(hdr)
    for s, w in SUF:
        row = own[f'd23_{s}_C_s0']
        print(f'  kl={w:<5g} (d23)'.ljust(22)
              + ''.join(f"{row[str(r)]['pairwise_jaccard8_mean']:10.4f}" if str(r) in row else ' ' * 10
                        for r in rounds))
    print('  k1 kl=0 (150k)'.ljust(22)
          + ''.join(f"{k1o[str(r)]['pairwise_jaccard8_mean']:10.4f}" if str(r) in k1o else ' ' * 10
                    for r in rounds))

    print('\nexact_duplicate_frac     (memorisation of the kept set)')
    print(hdr)
    for s, w in SUF:
        row = own[f'd23_{s}_C_s0']
        print(f'  kl={w:<5g} (d23)'.ljust(22)
              + ''.join(f"{row[str(r)]['exact_duplicate_frac']:10.4f}" if str(r) in row else ' ' * 10
                        for r in rounds))
    print('  k1 kl=0 (150k)'.ljust(22)
          + ''.join(f"{k1o[str(r)]['exact_duplicate_frac']:10.4f}" if str(r) in k1o else ' ' * 10
                    for r in rounds))

    print('\ndev oracle1 median       (does reward still climb)')
    print(hdr)
    for s, w in SUF:
        row = dev[f'd23_{s}_C_s0']
        print(f'  kl={w:<5g} (d23)'.ljust(22)
              + ''.join(f"{row[str(r)]['oracle1_median']:10.4f}" if str(r) in row else ' ' * 10
                        for r in rounds))
    print('  k1 kl=0 (150k)'.ljust(22)
          + ''.join(f"{k1d[str(r)]['oracle1_median']:10.4f}" if str(r) in k1d else ' ' * 10
                    for r in rounds))

    # --- pre-registered verdict -------------------------------------------------
    print('\n' + '=' * 72)
    ctrl = own['d23_kl000_C_s0']
    c34 = [ctrl[str(r)]['pairwise_jaccard8_mean'] for r in (3, 4) if str(r) in ctrl]
    ok_ctrl = any(x > JAC for x in c34)
    print(f'CONTROL  kl=0 at the reduced budget collapses by r4: {ok_ctrl}   '
          f'(jac r3,r4 = {", ".join(f"{x:.4f}" for x in c34)})')
    if not ok_ctrl:
        print('         -> the cheap configuration is NOT a valid stand-in for k1.')
        print('            Nothing below transfers to the 150k setting.')

    print()
    verdict = {}
    for s, w in SUF:
        row = own[f'd23_{s}_C_s0']
        drow = dev[f'd23_{s}_C_s0']
        j = {r: row[str(r)]['pairwise_jaccard8_mean'] for r in (3, 4) if str(r) in row}
        held = all(x <= JAC for x in j.values()) and len(j) == 2
        o1 = [drow[str(r)]['oracle1_median'] for r in sorted(map(int, drow))]
        climbs = len(o1) >= 5 and o1[4] > o1[0]
        verdict[s] = dict(kl=w, jac_r3=j.get(3), jac_r4=j.get(4), held=held,
                          o1_r0=o1[0], o1_r4=o1[4] if len(o1) > 4 else None, climbs=climbs,
                          passes=bool(held and climbs))
        print(f'  kl={w:<5g}  diversity held through r4: {str(held):5s}   '
              f'reward climbs r0->r4: {str(climbs):5s}   -> {"PASS" if held and climbs else "fail"}')

    any_pass = any(v['passes'] for v in verdict.values())
    print()
    if not ok_ctrl:
        print('VERDICT  inconclusive: control did not reproduce the collapse.')
    elif any_pass:
        print('VERDICT  the anchor rescues high selectivity.  PRELIMINARY: one arm, one')
        print('         seed, no B partner, no DRAKES judge.  A paired three-seed run at')
        print('         high selectivity would be needed to turn this into a result.')
    else:
        print('VERDICT  falsified.  No anchor strength keeps diversity under threshold')
        print('         while reward climbs.  The selectivity route stays closed and')
        print('         D-22 stands as the final word on target (ii).')
    json.dump(dict(threshold=JAC, control_collapses=ok_ctrl, runs=verdict),
              open(ROOT / 'results/design/d23_readout.json', 'w'), indent=1)
    print('\nwrote results/design/d23_readout.json')


if __name__ == '__main__':
    main()
