"""Secondary evaluation: full fine-tuning on the four GUE tasks (final A/B/C only).

Fixed protocol: final-layer mean pooling over valid tokens, fresh linear head, AdamW (backbone 2e-5, head 5e-4, wd 0.01),
batch 64, 3 epochs, grad-clip 1.0, bf16 autocast. Epoch selected by dev MCC (earliest tie). Test is scored only with
--final (logged in audit/test_access.jsonl).
python src/finetune.py --ckpt A|<ckpt> --encoder online|ema --seed 0 [--final]
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).parent))
from common import *
from evaluate import TASKS, mcc


def run_task(spec, encoder, task, seed, final, max_train=0):
    torch.manual_seed(seed); np.random.seed(seed)
    model = load_eval_model(spec, 'cuda', encoder); model.requires_grad_(True); model.train()
    head = nn.Linear(768, 2).cuda()
    d = {s: np.load(DATA / f'gue_{task}_{s}.npz') for s in (['train', 'dev'] + (['test'] if final else []))}
    def tens(s): return torch.as_tensor(d[s]['x'].astype(np.int64)), torch.as_tensor(d[s]['L']), d[s]['y']
    xtr, Ltr, ytr = tens('train')
    if max_train: xtr, Ltr, ytr = xtr[:max_train], Ltr[:max_train], ytr[:max_train]   # smoke tests only
    ytr_t = torch.as_tensor(ytr)
    opt = torch.optim.AdamW([dict(params=model.parameters(), lr=2e-5), dict(params=head.parameters(), lr=5e-4)], weight_decay=0.01)
    def fwd(x, L):
        T = int(L.max()); x, L = x[:, :T].cuda(), L.cuda()
        with torch.autocast('cuda', torch.bfloat16):
            h, _ = hidden(model, x)
            return head(pool(h.float(), L, 'mean'))
    @torch.no_grad()
    def predict(s):
        model.eval(); x, L, y = tens(s); out = []
        order = torch.argsort(L)
        for i in range(0, len(L), 256):
            idx = order[i:i + 256]; out.append((idx, fwd(x[idx], L[idx]).argmax(1).cpu()))
        p = torch.empty(len(L), dtype=torch.long)
        for idx, o in out: p[idx] = o
        model.train(); return p.numpy(), y
    best, curve, state = -2, [], None
    g = torch.Generator().manual_seed(seed)
    for ep in range(3):
        for idx in torch.randperm(len(ytr), generator=g).split(64):
            loss = F.cross_entropy(fwd(xtr[idx], Ltr[idx]).float(), ytr_t[idx].cuda())
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(head.parameters()), 1.0); opt.step()
        p, y = predict('dev'); m = mcc(y, p); curve.append(m)
        if m > best:
            best = m; state = ({k: v.detach().clone() for k, v in model.state_dict().items()}, {k: v.detach().clone() for k, v in head.state_dict().items()})
    model.load_state_dict(state[0]); head.load_state_dict(state[1])
    rec = dict(dev=best, dev_curve=curve, epoch=int(np.argmax(curve)) + 1)
    if final:
        p, y = predict('test'); rec['test'] = mcc(y, p)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True); ap.add_argument('--encoder', default='online'); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--final', action='store_true'); ap.add_argument('--out', required=True)
    ap.add_argument('--max_train', type=int, default=0, help='smoke test only')
    a = ap.parse_args(); t0 = time.time()
    if a.final:
        (ROOT / 'audit').mkdir(exist_ok=True)
        with open(ROOT / 'audit/test_access.jsonl', 'a') as f:
            f.write(json.dumps(dict(time=time.strftime('%Y-%m-%dT%H:%M:%S'), ckpt=a.ckpt, encoder=a.encoder, kind='finetune', seed=a.seed)) + '\n')
    R = dict(ckpt=a.ckpt, encoder=a.encoder, seed=a.seed, final=a.final, max_train=a.max_train, tasks={})
    for t in TASKS:
        R['tasks'][t] = run_task(a.ckpt, a.encoder, t, a.seed, a.final, a.max_train); print(t, R['tasks'][t], flush=True)
    R['dev_mean'] = float(np.mean([v['dev'] for v in R['tasks'].values()]))
    if a.final: R['test_mean'] = float(np.mean([v['test'] for v in R['tasks'].values()]))
    R['seconds'] = time.time() - t0
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); json_dump(R, a.out); print(json.dumps({k: v for k, v in R.items() if k != 'tasks'}))


if __name__ == '__main__':
    main()
