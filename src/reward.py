"""Round 2: the fixed reward model and the two independent evaluation oracles (PROTOCOL_DESIGN.md).

  reward  CNN-A on one-hot 200 bp, trained on split R  -- the only scorer the design loop may use
  oracle1 CNN-B (different depth, widths, kernels, dilations, pooling, activation, seed), trained on split O
  oracle2 ridge on 6-mer frequencies, trained on split O

All three predict HepG2 log2FC.  CNNs early-stop on the dev chromosomes; the ridge alpha is chosen there too.
Accuracy is reported on the dev and test chromosomes.  Trained once, then frozen:
    python src/reward.py --which reward|oracle1|oracle2 --out models/<name>.pt
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT, DATA, json_dump

K = 6


def load(name):
    d = np.load(DATA / f'design_{name}.npz')
    return torch.as_tensor(d['s']), torch.as_tensor(d['y'][:, 0])          # HepG2


def onehot(s):
    return torch.nn.functional.one_hot(s.long(), 4).float().transpose(1, 2)   # (n,4,200)


def rc_codes(s):
    return (3 - s).flip(1)                                                     # A<->T, C<->G, reversed


class RewardCNN(nn.Module):
    """architecture A: three strided blocks, flatten, MLP head"""
    def __init__(self, ch=128):
        super().__init__()
        def blk(i, o, k): return nn.Sequential(nn.Conv1d(i, o, k, padding=k // 2), nn.BatchNorm1d(o), nn.ReLU(), nn.MaxPool1d(2))
        self.body = nn.Sequential(blk(4, ch, 15), blk(ch, ch, 5), blk(ch, ch, 5))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(ch * 25, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, 1))

    def forward(self, x): return self.head(self.body(x)).squeeze(-1)


class OracleCNN(nn.Module):
    """architecture B: dilated stack at constant resolution, avg+max global pooling, GELU"""
    def __init__(self, ch=96):
        super().__init__()
        def blk(i, o, k, d): return nn.Sequential(nn.Conv1d(i, o, k, padding=d * (k // 2), dilation=d), nn.BatchNorm1d(o), nn.GELU())
        self.body = nn.Sequential(blk(4, ch, 11, 1), blk(ch, ch, 5, 2), blk(ch, ch, 5, 4), blk(ch, ch, 5, 8))
        self.head = nn.Sequential(nn.Linear(2 * ch, 128), nn.GELU(), nn.Dropout(0.1), nn.Linear(128, 1))

    def forward(self, x):
        h = self.body(x)
        return self.head(torch.cat([h.mean(-1), h.amax(-1)], -1)).squeeze(-1)


def pearson(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def spearman(a, b):
    r = lambda v: np.argsort(np.argsort(v)).astype(np.float64)
    return pearson(r(a), r(b))


@torch.no_grad()
def predict_cnn(model, s, bs=2048, device='cuda', rc_average=True):
    model.eval(); out = []
    for i in range(0, len(s), bs):
        b = s[i:i + bs].to(device)
        p = model(onehot(b))
        if rc_average: p = (p + model(onehot(rc_codes(b)))) / 2
        out.append(p.float().cpu())
    return torch.cat(out).numpy()


def train_cnn(cls, train_name, seed, epochs=30, bs=256, lr=1e-3, device='cuda'):
    torch.manual_seed(seed); np.random.seed(seed)
    xs, ys = load(train_name); xd, yd = load('dev')
    model = cls().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    g = torch.Generator().manual_seed(seed)
    best = (-2, None, -1); curve = []
    for ep in range(epochs):
        model.train()
        for idx in torch.randperm(len(ys), generator=g).split(bs):
            b = xs[idx].to(device)
            flip = torch.rand(len(idx), generator=g) < 0.5                  # reverse-complement augmentation
            b = torch.where(flip.to(device)[:, None], rc_codes(b), b)
            loss = nn.functional.mse_loss(model(onehot(b)), ys[idx].to(device))
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        sched.step()
        r = pearson(predict_cnn(model, xd, device=device), yd.numpy()); curve.append(r)
        print(f'  epoch {ep+1} dev_pearson {r:.4f}', flush=True)
        if r > best[0]: best = (r, {k: v.detach().clone() for k, v in model.state_dict().items()}, ep + 1)
    model.load_state_dict(best[1])
    return model, dict(dev_pearson=best[0], best_epoch=best[2], curve=curve)


def kmer_freq(s, device='cuda', bs=8192):
    """(n, 4**K) 6-mer frequencies"""
    out = torch.empty(len(s), 4 ** K)
    for i in range(0, len(s), bs):
        b = s[i:i + bs].to(device).long(); n, L = b.shape
        idx = torch.zeros(n, L - K + 1, dtype=torch.long, device=device)
        for j in range(K): idx = idx * 4 + b[:, j:j + L - K + 1]
        c = torch.zeros(n, 4 ** K, device=device)
        c.scatter_add_(1, idx, torch.ones_like(idx, dtype=torch.float))
        out[i:i + bs] = (c / (L - K + 1)).cpu()
    return out


def train_ridge(train_name, device='cuda'):
    xs, ys = load(train_name); xd, yd = load('dev')
    X = kmer_freq(xs, device).to(device).double(); y = ys.to(device).double()
    Xd = kmer_freq(xd, device).to(device).double()
    mx, my = X.mean(0), y.mean()
    Xc = X - mx; XtX = Xc.T @ Xc; Xty = Xc.T @ (y - my)
    eye = torch.eye(XtX.shape[0], device=device, dtype=torch.float64)
    best = (-2, None, None)
    for al in [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]:
        w = torch.linalg.solve(XtX + al * eye, Xty)
        r = pearson(((Xd - mx) @ w + my).cpu().numpy(), yd.numpy())
        print(f'  alpha {al} dev_pearson {r:.4f}', flush=True)
        if r > best[0]: best = (r, al, w)
    return dict(w=best[2].float().cpu(), mx=mx.float().cpu(), my=float(my), alpha=best[1]), dict(dev_pearson=best[0], alpha=best[1])


def ridge_predict(m, s, device='cuda'):
    X = kmer_freq(s, device).to(device)
    return ((X - m['mx'].to(device)) @ m['w'].to(device) + m['my']).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--which', required=True, choices=['reward', 'oracle1', 'oracle2'])
    ap.add_argument('--epochs', type=int, default=30)
    a = ap.parse_args(); t0 = time.time()
    torch.backends.cudnn.benchmark = True
    (ROOT / 'models').mkdir(exist_ok=True)
    cfg = dict(reward=(RewardCNN, 'R', 11), oracle1=(OracleCNN, 'O', 707))[a.which] if a.which != 'oracle2' else None
    if a.which == 'oracle2':
        model, info = train_ridge('O'); kind = 'ridge6mer'; train_on = 'O'
        pred = lambda s: ridge_predict(model, s)
        torch.save(dict(kind=kind, **model), ROOT / f'models/{a.which}.pt')
    else:
        cls, train_on, seed = cfg
        model, info = train_cnn(cls, train_on, seed, epochs=a.epochs); kind = cls.__name__
        pred = lambda s: predict_cnn(model, s)
        torch.save(dict(kind=kind, state=model.state_dict()), ROOT / f'models/{a.which}.pt')
    rec = dict(which=a.which, kind=kind, trained_on=train_on, seconds=time.time() - t0, **info)
    for split in ('dev', 'test'):
        s, y = load(split); p = pred(s)
        rec[split] = dict(pearson=pearson(p, y.numpy()), spearman=spearman(p, y.numpy()),
                          pred_mean=float(p.mean()), pred_sd=float(p.std()), label_mean=float(y.mean()), label_sd=float(y.std()))
    json_dump(rec, ROOT / f'models/{a.which}.json')
    print(json.dumps({k: v for k, v in rec.items() if k != 'curve'}, indent=1))


if __name__ == '__main__':
    main()


def load_reward(path, device='cuda'):
    """Load the in-loop scorer. Returns (callable s -> np.ndarray, kind)."""
    ck = torch.load(path, map_location=device, weights_only=True)
    m = RewardCNN().to(device)
    m.load_state_dict(ck['state'])
    m.eval().requires_grad_(False)
    return (lambda s, device=device: predict_cnn(m, s, device=device)), ck['kind']
