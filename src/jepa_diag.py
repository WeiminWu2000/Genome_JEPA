"""Was the JEPA prediction task ever non-trivial?

The JEPA loss is 1 - cos(predictor(masked context), EMA_target(full sequence)), where both
sides are mean-pooled over valid tokens. Training moved that cosine from 0.877 to 0.908.
Three reference levels decide whether that is learning or noise:

  trivial    cos(mean-pool of the MASKED sequence, mean-pool of the FULL sequence)
             -- no predictor at all. If this already matches the trained cosine, the
             predictor is redundant: masking barely perturbs a mean-pooled vector.
  chance     cos(target of sequence i, target of sequence j), i != j
             -- how much cosine any two sequences share. Cosine above this is informative.
  ceiling    cos(target, target) = 1

Reported for the untrained base model A and for each trained C.
"""
import argparse, json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, load_base, Windows, valid_mask, PAD, MASK, CLS, SEP


def pooled(model, ids, L, dev):
    """mean of the final hidden state over valid, non-special tokens"""
    out = model(input_ids=ids.to(dev), output_hidden_states=True, use_cache=False)
    h = out.hidden_states[-1]
    m = valid_mask(L, ids.shape[1], dev).float()
    m[:, 0] = 0                                   # [CLS]
    idx = (L - 1).clamp(min=0).to(dev)
    m[torch.arange(len(L), device=dev), idx] = 0  # [SEP]
    return (h * m[..., None]).sum(1) / m.sum(1, keepdim=True).clamp(min=1)


def span_mask(ids, L, frac, rng):
    """replace contiguous spans totalling ~frac of the valid interior with [MASK]"""
    out = ids.clone()
    for b in range(len(ids)):
        n = int(L[b]) - 2
        if n <= 4:
            continue
        k = rng.integers(2, 5)
        tot = int(frac * n)
        for _ in range(k):
            w = max(1, tot // k)
            s = rng.integers(1, max(2, n - w))
            out[b, s:s + w] = MASK
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', default=['base', 'runs/fin_C_s0', 'runs/fin_C_s1', 'runs/fin_C_s2'])
    ap.add_argument('--n', type=int, default=512)
    ap.add_argument('--frac', type=float, default=0.37, help='end-of-schedule mask fraction')
    ap.add_argument('--out', default=f'{ROOT}/results/jepa_diag.json')
    a = ap.parse_args()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    rng = np.random.default_rng(0)

    import numpy as _np
    rows = _np.load(f'{ROOT}/data/heldout_lm_dev.npy')[:a.n]
    w = Windows(split='validation')
    ids, L = w.batch(rows)
    masked = span_mask(ids, L, a.frac, rng)

    res = {}
    for r in a.runs:
        model = None
        if r == 'base':
            model = load_base(device=dev).eval()
        else:
            from common import load_eval_model
            model = load_eval_model(f'{r}/ckpt_500000000.pt', dev, 'ema').eval()
        with torch.no_grad():
            zt = torch.cat([pooled(model, ids[i:i+32], L[i:i+32], dev) for i in range(0, a.n, 32)]).float()
            zc = torch.cat([pooled(model, masked[i:i+32], L[i:i+32], dev) for i in range(0, a.n, 32)]).float()
        tn = torch.nn.functional.normalize(zt, dim=-1)
        cn = torch.nn.functional.normalize(zc, dim=-1)
        trivial = (tn * cn).sum(-1)
        off = (tn @ tn.T)[~torch.eye(len(tn), dtype=bool, device=tn.device)]
        res[r] = dict(trivial_cos_mean=float(trivial.mean()), trivial_cos_sd=float(trivial.std()),
                      chance_cos_mean=float(off.mean()), chance_cos_sd=float(off.std()),
                      headroom=float(1 - off.mean()),
                      frac_of_headroom_used_by_masking=float((1 - trivial.mean()) / (1 - off.mean())))
        print(f'  {r:20s} trivial {trivial.mean():.4f}+-{trivial.std():.4f}   '
              f'chance {off.mean():.4f}+-{off.std():.4f}   '
              f'masking costs {(1-trivial.mean())/(1-off.mean())*100:5.1f}% of the available range')
        del model
        torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(dict(n=a.n, mask_frac=a.frac, runs=res), open(a.out, 'w'), indent=1)
    print('wrote', a.out)


if __name__ == '__main__':
    main()
