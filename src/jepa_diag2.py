"""How much real signal was in the JEPA objective, once the shared direction is removed?

jepa_diag.py showed the mean-pooled space is a narrow cone: two unrelated sequences already
sit at cosine 0.78-0.87. Raw cosine therefore mostly measures that shared direction, not the
sequence. This script removes it and re-measures, and separately asks what the [MASK] token
does to a backbone that never saw [MASK] in pre-training (GenomeOcean is causal-LM only).

Levels reported, raw and mean-centred:
  chance     cos(target_i, target_j), i != j          -- the floor
  masked     cos(meanpool(masked_i), target_i)        -- context alone, no predictor
  shuffled   cos(meanpool(token-shuffled_i), target_i)-- keeps composition, destroys order
  dropped    cos(meanpool(spans deleted), target_i)   -- masking without the [MASK] token
"""
import argparse, json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, load_base, load_eval_model, Windows, valid_mask, PAD, MASK


def pooled(model, ids, L, dev, bs=32):
    zs = []
    for i in range(0, len(ids), bs):
        b, lb = ids[i:i+bs].to(dev), L[i:i+bs]
        h = model(input_ids=b, output_hidden_states=True, use_cache=False).hidden_states[-1]
        m = valid_mask(lb, b.shape[1], dev).float()
        m[:, 0] = 0
        m[torch.arange(len(lb), device=dev), (lb - 1).clamp(min=0).to(dev)] = 0
        zs.append(((h * m[..., None]).sum(1) / m.sum(1, keepdim=True).clamp(min=1)).float())
    return torch.cat(zs)


def make_variants(ids, L, frac, rng):
    msk, shuf, drop = ids.clone(), ids.clone(), ids.clone()
    dropL = L.clone()
    for b in range(len(ids)):
        n = int(L[b]) - 2
        if n <= 6:
            continue
        k = int(rng.integers(2, 5)); tot = int(frac * n); w = max(1, tot // k)
        cut = []
        for _ in range(k):
            s = int(rng.integers(1, max(2, n - w)))
            msk[b, s:s+w] = MASK
            cut += list(range(s, min(s + w, n + 1)))
        cut = sorted(set(cut))
        keep = [j for j in range(1, n + 1) if j not in cut]
        row = torch.cat([ids[b, :1], ids[b, keep], ids[b, int(L[b])-1:int(L[b])]])
        drop[b] = PAD; drop[b, :len(row)] = row; dropL[b] = len(row)
        perm = torch.randperm(n, generator=torch.Generator().manual_seed(b)) + 1
        shuf[b, 1:n+1] = ids[b, perm]
    return msk, shuf, drop, dropL


def stats(zt, zx, centre):
    t, x = (zt - zt.mean(0), zx - zt.mean(0)) if centre else (zt, zx)
    tn = torch.nn.functional.normalize(t, dim=-1)
    xn = torch.nn.functional.normalize(x, dim=-1)
    paired = (tn * xn).sum(-1).mean().item()
    off = (tn @ tn.T)[~torch.eye(len(tn), dtype=bool, device=tn.device)].mean().item()
    return paired, off


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', default=['base', 'runs/fin_C_s0', 'runs/fin_B_s0'])
    ap.add_argument('--n', type=int, default=512)
    ap.add_argument('--frac', type=float, default=0.37)
    ap.add_argument('--out', default=f'{ROOT}/results/jepa_diag2.json')
    a = ap.parse_args()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    rng = np.random.default_rng(0)

    rows = np.load(f'{ROOT}/data/heldout_lm_dev.npy')[:a.n]
    w = Windows(split='validation')
    ids, L = w.batch(rows)
    msk, shuf, drop, dropL = make_variants(ids, L, a.frac, rng)

    res = {}
    for r in a.runs:
        m = load_base(device=dev).eval() if r == 'base' else \
            load_eval_model(f'{r}/ckpt_500000000.pt', dev, 'ema').eval()
        with torch.no_grad():
            zt = pooled(m, ids, L, dev)
            zv = {'masked': pooled(m, msk, L, dev),
                  'shuffled': pooled(m, shuf, L, dev),
                  'dropped': pooled(m, drop, dropL, dev)}
        e = {}
        for centre in (False, True):
            tag = 'centred' if centre else 'raw'
            _, ch = stats(zt, zt, centre)
            e[tag] = {'chance': ch}
            for k, z in zv.items():
                e[tag][k] = stats(zt, z, centre)[0]
        res[r] = e
        print(f'  {r}')
        for tag in ('raw', 'centred'):
            d = e[tag]
            print(f'    {tag:8s} chance {d["chance"]:+.4f}   masked {d["masked"]:+.4f}   '
                  f'shuffled {d["shuffled"]:+.4f}   dropped {d["dropped"]:+.4f}')
        del m; torch.cuda.empty_cache()

    json.dump(dict(n=a.n, mask_frac=a.frac, runs=res), open(a.out, 'w'), indent=1)
    print('wrote', a.out)


if __name__ == '__main__':
    main()
