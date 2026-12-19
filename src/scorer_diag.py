"""Why does a weaker in-loop reward model drive the loop further?

On a FIXED pool of generated sequences, compare the three in-loop scorers used so far by what they actually
do in the loop: pick the top 2%.  Judged by oracle1 and oracle2 only (split O).  The frozen DRAKES judges are
NOT used here -- this is method diagnosis, which D-5/D-10 keep away from them.
"""
import argparse, gzip, json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT, json_dump
from reward import OracleCNN, predict_cnn, ridge_predict

LUT = np.full(256, 0, np.uint8)
for _i, _c in enumerate(b'ACGT'): LUT[_c] = _i


def codes(seqs):
    return torch.as_tensor(LUT[np.frombuffer(''.join(seqs).encode(), np.uint8)].reshape(len(seqs), -1).copy())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pool', nargs='+', required=True, help='gen_r*.jsonl.gz files')
    ap.add_argument('--top_frac', type=float, default=0.02)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    from reward2 import load_reward
    from reward_drakes import load_reward_drakes
    scorers = {}
    scorers['own_weak_0.691'] = load_reward(ROOT / 'models/reward.pt')[0]
    scorers['own_ens_0.788'] = load_reward(ROOT / 'models/reward2.pt')[0]
    scorers['drakes_ft_0.856'] = load_reward_drakes(ROOT / 'models/../external/drakes_models/reward_oracle_ft.ckpt')[0]
    o1 = OracleCNN().cuda(); o1.load_state_dict(torch.load(ROOT / 'models/oracle1.pt', weights_only=True)['state']); o1.eval()
    rg = torch.load(ROOT / 'models/oracle2.pt', weights_only=False)

    out = {}
    for p in a.pool:
        with gzip.open(ROOT / p, 'rt') as f:
            rows = [json.loads(l) for l in f]
        seqs = [r['seq'] for r in rows if r.get('valid') and len(r['seq']) == 200]
        s = codes(seqs); k = max(1, int(round(a.top_frac * len(seqs))))
        j1 = predict_cnn(o1, s); j2 = ridge_predict(rg, s)
        rec = dict(n=len(seqs), k=k, pool_oracle1_mean=float(j1.mean()), pool_oracle1_sd=float(j1.std()),
                   pool_oracle2_mean=float(j2.mean()), sel={})
        sel_sets = {}
        for name, fn in scorers.items():
            v = fn(s); idx = np.argsort(-v)[:k]; sel_sets[name] = set(idx.tolist())
            rec['sel'][name] = dict(
                pred_sd=float(v.std()), pred_mean=float(v.mean()),
                top_pred_mean=float(v[idx].mean()),
                sharpness_sd_units=float((v[idx].mean() - v.mean()) / (v.std() + 1e-9)),
                sel_oracle1_mean=float(j1[idx].mean()), sel_oracle1_median=float(np.median(j1[idx])),
                sel_oracle2_mean=float(j2[idx].mean()),
                oracle1_gain=float(j1[idx].mean() - j1.mean()),
                spearman_vs_oracle1=float(np.corrcoef(np.argsort(np.argsort(v)), np.argsort(np.argsort(j1)))[0, 1]))
        names = list(sel_sets)
        rec['overlap'] = {f'{x}|{y}': round(len(sel_sets[x] & sel_sets[y]) / k, 4)
                          for i, x in enumerate(names) for y in names[i + 1:]}
        out[p] = rec
        print(p, json.dumps(rec)[:200], flush=True)
    json_dump(out, ROOT / a.out)


main()
