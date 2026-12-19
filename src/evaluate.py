"""Frozen evaluation of one checkpoint/encoder: language modelling, GUE probes, DRAKES regression, diagnostics.

python src/evaluate.py --ckpt A|runs/<run>/ckpt_<tokens>.pt --encoder online|ema [--final] [--mlp] [--fewshot]

Without --final only dev data are scored (lm_dev, GUE dev, DRAKES dev).  With --final the dev-selected choices
(computed in the same call, from dev only) are applied once to the test data, and the access is logged in
audit/test_access.jsonl.  Representation candidates: layer {6, 9, 12} x pooling {mean, last}.
"""
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).parent))
from common import *
from tokenizers import Tokenizer

TASKS = ['emp_H3', 'emp_H4ac', 'human_tf_0', 'mouse_0']
LAYERS = [6, 9, 12]; POOLS = ['mean', 'last']
CANDS = [(l, p) for l in LAYERS for p in POOLS]
C_GRID = [1e-3, 1e-2, 1e-1, 1.0]
ALPHA_GRID = [1e0, 1e1, 1e2, 1e3, 1e4, 1e5]
dev = 'cuda'


def base_lengths():
    tk = Tokenizer.from_file(str(BASE / 'tokenizer.json'))
    v = tk.get_vocab(); out = np.zeros(len(v), np.int64)
    for t, i in v.items():
        out[i] = 0 if t.startswith('[') else len(t)
    return torch.from_numpy(out)


@torch.no_grad()
def lm_eval(model, split, bs=64):
    rows = np.load(DATA / f'heldout_{split}.npy'); W = Windows('validation'); bl = base_lengths().to(dev)
    tot = dict(nll_all=0.0, n_all=0, nll_dna=0.0, n_dna=0, bases=0, nll_sep=0.0, n_sep=0)
    for i in range(0, len(rows), bs):
        ids, L = W.batch(rows[i:i + bs]); T = int(L.max()); ids, L = ids[:, :T].to(dev), L.to(dev)
        with torch.autocast('cuda', torch.bfloat16):
            logits = model(input_ids=ids, use_cache=False).logits
        nll = F.cross_entropy(logits[:, :-1].float().transpose(1, 2), ids[:, 1:], reduction='none')
        tgt = ids[:, 1:]; v = valid_mask(L - 1, T - 1, dev)
        sep = v & (tgt == SEP); dna = v & (tgt > MASK)
        tot['nll_all'] += float(nll[v].sum()); tot['n_all'] += int(v.sum())
        tot['nll_dna'] += float(nll[dna].sum()); tot['n_dna'] += int(dna.sum()); tot['bases'] += int(bl[tgt[dna]].sum())
        tot['nll_sep'] += float(nll[sep].sum()); tot['n_sep'] += int(sep.sum())
    return dict(split=split, windows=len(rows), nll_per_token=tot['nll_all'] / tot['n_all'],
                nll_per_dna_token=tot['nll_dna'] / tot['n_dna'], bits_per_base=tot['nll_dna'] / math.log(2) / tot['bases'],
                sep_nll=tot['nll_sep'] / max(1, tot['n_sep']), predicted_tokens=tot['n_all'], dna_tokens=tot['n_dna'], bases=tot['bases'])


@torch.no_grad()
def features(model, x, L, bs=256):
    """Returns {(layer,pool): float32 [N,768]} for padded token array x (PAD-filled) and lengths L."""
    x = torch.as_tensor(x.astype(np.int64)); L = torch.as_tensor(L)
    order = torch.argsort(L, descending=True); out = {c: torch.empty(len(L), 768) for c in CANDS}
    for i in range(0, len(L), bs):
        idx = order[i:i + bs]; Lb = L[idx].to(dev); ids = x[idx, :int(Lb.max())].to(dev)
        with torch.autocast('cuda', torch.bfloat16):
            _, hs = hidden(model, ids, LAYERS)
        for l, p in CANDS:
            out[(l, p)][idx] = pool(hs[l].float(), Lb, p).cpu()
    return out


def standardize(tr, *others):
    mu, sd = tr.mean(0), tr.std(0).clamp_min(1e-6)
    return [(t - mu) / sd for t in (tr,) + others]


def logreg(X, y, C):
    """sklearn L2 logistic regression (lbfgs) on CPU; returns (w, b) as float64 torch tensors."""
    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression(C=C, max_iter=2000, tol=1e-6).fit(X.numpy().astype(np.float64), np.asarray(y))
    return torch.from_numpy(clf.coef_[0].astype(np.float64)), torch.tensor([float(clf.intercept_[0])], dtype=torch.float64)


def mcc(y, p):
    y = np.asarray(y).astype(bool); p = np.asarray(p).astype(bool)
    tp = (y & p).sum(); tn = (~y & ~p).sum(); fp = (~y & p).sum(); fn = (y & ~p).sum()
    d = math.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    return float((tp * tn - fp * fn) / d) if d > 0 else 0.0


def ridge(X, y, alpha):
    X = X.to(torch.float64); y = y.to(torch.float64); ym = y.mean()
    A = X.T @ X + alpha * torch.eye(X.shape[1], dtype=torch.float64)
    return torch.linalg.solve(A, X.T @ (y - ym)), ym


def pearson(a, b):
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64); return float(np.corrcoef(a, b)[0, 1])


def spearman(a, b):
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b)); return pearson(ra, rb)


def diagnostics(X, k=64):
    X = X.to(torch.float64); n = len(X)
    nrm = F.normalize(X, dim=1); cos = float(((nrm.sum(0) ** 2).sum() - n) / (n * (n - 1)))
    Xc = X - X.mean(0); s = torch.linalg.svdvals(Xc)
    ev = s ** 2; p = ev / ev.sum()
    erank = float(torch.exp(-(p * torch.log(p.clamp_min(1e-30))).sum()))
    return dict(effective_rank=erank, mean_feature_variance=float(X.var(0).mean()), mean_pairwise_cosine=cos,
                top1_var_frac=float(p[0]), spectrum=(s[:k] / s[0]).tolist())


def mlp_probe(Xtr, ytr, Xdv, ydv, kind, wd, Xte=None, epochs=30, patience=5, seed=0):
    torch.manual_seed(seed)
    out_dim = 1
    net = nn.Sequential(nn.Linear(Xtr.shape[1], 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, out_dim))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=wd)
    Xtr, ytr = Xtr.float(), torch.as_tensor(ytr, dtype=torch.float32); Xdv = Xdv.float()
    def pred(X):
        net.eval()
        with torch.no_grad(): return torch.cat([net(b).squeeze(-1) for b in X.split(4096)]).numpy()
    def score(p, y): return mcc(y, p > 0) if kind == 'cls' else pearson(p, y)
    best, state, bad, curve = -9, None, 0, []
    g = torch.Generator(device='cpu').manual_seed(seed)
    for ep in range(epochs):
        net.train()
        for idx in torch.randperm(len(ytr), generator=g).split(256):
            o = net(Xtr[idx]).squeeze(-1)
            loss = F.binary_cross_entropy_with_logits(o, ytr[idx]) if kind == 'cls' else F.mse_loss(o, ytr[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        s = score(pred(Xdv), ydv); curve.append(s)
        if s > best: best, state, bad = s, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience: break
    net.load_state_dict(state)
    res = dict(dev=best, epochs_run=len(curve), best_epoch=int(np.argmax(curve)) + 1, wd=wd)
    test_pred = pred(Xte.float()) if Xte is not None else None
    return res, test_pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True); ap.add_argument('--encoder', default='online')
    ap.add_argument('--final', action='store_true'); ap.add_argument('--mlp', action='store_true'); ap.add_argument('--fewshot', action='store_true')
    ap.add_argument('--no_lm', action='store_true'); ap.add_argument('--out'); ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    model = load_eval_model(a.ckpt, dev, a.encoder)
    if a.out: out_path = Path(a.out)
    elif a.ckpt == 'A': out_path = ROOT / 'results/A' / f'A_{"final" if a.final else "dev"}.json'
    else:
        p = Path(a.ckpt); out_path = ROOT / 'results' / p.parent.name / f'{p.stem}_{a.encoder}_{"final" if a.final else "dev"}.json'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    R = dict(ckpt=a.ckpt, encoder=a.encoder, final=a.final, seed=a.seed)
    if a.ckpt != 'A':
        meta = torch.load(a.ckpt, map_location='cpu', weights_only=False)
        R.update(step=meta['step'], tokens=meta['tokens'], train_gpu_seconds=meta['gpu_seconds'] + meta.get('pred_gpu_seconds', 0.0)); del meta
    if a.final:
        (ROOT / 'audit').mkdir(exist_ok=True)
        with open(ROOT / 'audit/test_access.jsonl', 'a') as f:
            f.write(json.dumps(dict(time=time.strftime('%Y-%m-%dT%H:%M:%S'), ckpt=a.ckpt, encoder=a.encoder, mlp=a.mlp, fewshot=a.fewshot)) + '\n')
    # ---------------- language modelling
    if not a.no_lm:
        R['lm_dev'] = lm_eval(model, 'lm_dev')
        if a.final: R['lm_test'] = lm_eval(model, 'lm_test')
    # ---------------- GUE
    splits = ['train', 'dev'] + (['test'] if a.final else [])
    G = {}
    for t in TASKS:
        for s in splits:
            d = np.load(DATA / f'gue_{t}_{s}.npz'); G[(t, s)] = (features(model, d['x'], d['L']), d['y'])
    gue = {}
    for c in CANDS:
        for t in TASKS:
            Xtr, Xdv = standardize(G[(t, 'train')][0][c], G[(t, 'dev')][0][c])
            ytr, ydv = G[(t, 'train')][1], G[(t, 'dev')][1]
            best = None
            for C in C_GRID:
                w, b = logreg(Xtr, torch.as_tensor(ytr), C)
                m = mcc(ydv, ((Xdv.to(torch.float64) @ w + b) > 0).cpu().numpy())
                if best is None or m > best[0]: best = (m, C, w, b)
            gue[f'{c[0]}_{c[1]}_{t}'] = dict(dev=best[0], C=best[1])
            if a.final:
                Xte = standardize(G[(t, 'train')][0][c], G[(t, 'test')][0][c])[1]
                gue[f'{c[0]}_{c[1]}_{t}']['test'] = mcc(G[(t, 'test')][1], ((Xte.to(torch.float64) @ best[2] + best[3]) > 0).cpu().numpy())
    mean_dev = {c: float(np.mean([gue[f'{c[0]}_{c[1]}_{t}']['dev'] for t in TASKS])) for c in CANDS}
    sel = max(CANDS, key=lambda c: (mean_dev[c], -LAYERS.index(c[0])))       # tie -> later in list order avoided: prefer deeper? keep first max
    R['gue_linear'] = dict(per_candidate=gue, mean_dev={f'{c[0]}_{c[1]}': v for c, v in mean_dev.items()}, selected=f'{sel[0]}_{sel[1]}',
                           selected_dev_mean=mean_dev[sel], selected_dev={t: gue[f'{sel[0]}_{sel[1]}_{t}']['dev'] for t in TASKS})
    if a.final:
        R['gue_linear']['selected_test'] = {t: gue[f'{sel[0]}_{sel[1]}_{t}']['test'] for t in TASKS}
        R['gue_linear']['selected_test_mean'] = float(np.mean(list(R['gue_linear']['selected_test'].values())))
        for fc in [(12, 'mean'), (12, 'last')]:
            R['gue_linear'][f'fixed_{fc[0]}_{fc[1]}_test_mean'] = float(np.mean([gue[f'{fc[0]}_{fc[1]}_{t}']['test'] for t in TASKS]))
    # diagnostics on GUE dev (first 1000 per task) for the selected and the two fixed final-layer views
    R['diag_gue_dev'] = {}
    for c in {sel, (12, 'mean'), (12, 'last')}:
        R['diag_gue_dev'][f'{c[0]}_{c[1]}'] = {t: diagnostics(G[(t, 'dev')][0][c][:1000]) for t in TASKS}
    # layer-wise probe summary is in per_candidate
    # ---------------- secondary: MLP probe and few-shot on the selected GUE view
    if a.mlp:
        R['gue_mlp'] = {}
        for t in TASKS:
            Xtr, Xdv, *rest = standardize(G[(t, 'train')][0][sel], G[(t, 'dev')][0][sel], *( [G[(t, 'test')][0][sel]] if a.final else []))
            best = None
            for wd in (1e-4, 1e-2):
                r, tp = mlp_probe(Xtr, G[(t, 'train')][1], Xdv, G[(t, 'dev')][1], 'cls', wd, rest[0] if rest else None, seed=a.seed)
                if best is None or r['dev'] > best[0]['dev']: best = (r, tp)
            R['gue_mlp'][t] = best[0]
            if a.final: R['gue_mlp'][t]['test'] = mcc(G[(t, 'test')][1], best[1] > 0)
    if a.fewshot:
        R['gue_fewshot'] = {}
        for n in (64, 512):
            for t in TASKS:
                scores = []
                for draw in range(5):
                    rng = np.random.default_rng(1000 * n + draw); ytr_all = G[(t, 'train')][1]
                    idx = np.concatenate([rng.choice(np.where(ytr_all == k)[0], n // 2, replace=False) for k in (0, 1)])
                    Xtr, Xdv, *rest = standardize(G[(t, 'train')][0][sel][idx], G[(t, 'dev')][0][sel], *([G[(t, 'test')][0][sel]] if a.final else []))
                    best = None
                    for C in C_GRID:
                        w, b = logreg(Xtr, torch.as_tensor(ytr_all[idx]), C)
                        m = mcc(G[(t, 'dev')][1], ((Xdv.to(torch.float64) @ w + b) > 0).cpu().numpy())
                        if best is None or m > best[0]: best = (m, w, b)
                    rec = dict(dev=best[0])
                    if a.final: rec['test'] = mcc(G[(t, 'test')][1], ((rest[0].to(torch.float64) @ best[1] + best[2]) > 0).cpu().numpy())
                    scores.append(rec)
                R['gue_fewshot'][f'{t}_n{n}'] = dict(dev=float(np.mean([s['dev'] for s in scores])), **({'test': float(np.mean([s['test'] for s in scores]))} if a.final else {}))
    del G; torch.cuda.empty_cache()
    # ---------------- DRAKES (Gosai MPRA) regression, chromosome-held-out
    D = {}
    for s in ['train', 'dev'] + (['test'] if a.final else []):
        d = np.load(DATA / f'drakes_{s}.npz'); D[s] = (features(model, d['x'], d['L']), d['y'])
    drk = {}
    for c in CANDS:
        Xtr, Xdv = standardize(D['train'][0][c], D['dev'][0][c])
        for j, cell in enumerate(['hepg2', 'k562', 'sknsh']):
            best = None
            for al in ALPHA_GRID:
                w, ym = ridge(Xtr, torch.as_tensor(D['train'][1][:, j]), al)
                p = (Xdv.to(torch.float64) @ w + ym).cpu().numpy(); r = pearson(p, D['dev'][1][:, j])
                if best is None or r > best[0]: best = (r, al, w, ym, p)
            rec = dict(dev_pearson=best[0], dev_spearman=spearman(best[4], D['dev'][1][:, j]), alpha=best[1])
            if a.final:
                Xte = standardize(D['train'][0][c], D['test'][0][c])[1]
                p = (Xte.to(torch.float64) @ best[2] + best[3]).cpu().numpy()
                rec.update(test_pearson=pearson(p, D['test'][1][:, j]), test_spearman=spearman(p, D['test'][1][:, j]))
            drk[f'{c[0]}_{c[1]}_{cell}'] = rec
    dsel = max(CANDS, key=lambda c: drk[f'{c[0]}_{c[1]}_hepg2']['dev_pearson'])
    R['drakes_linear'] = dict(per_candidate=drk, selected=f'{dsel[0]}_{dsel[1]}',
                              selected_rec={cell: drk[f'{dsel[0]}_{dsel[1]}_{cell}'] for cell in ['hepg2', 'k562', 'sknsh']})
    R['diag_drakes_dev'] = {f'{c[0]}_{c[1]}': diagnostics(D['dev'][0][c][:5000]) for c in {dsel, (12, 'mean'), (12, 'last')}}
    if a.mlp:
        Xtr, Xdv, *rest = standardize(D['train'][0][dsel], D['dev'][0][dsel], *([D['test'][0][dsel]] if a.final else []))
        best = None
        for wd in (1e-4, 1e-2):
            r, tp = mlp_probe(Xtr, D['train'][1][:, 0], Xdv, D['dev'][1][:, 0], 'reg', wd, rest[0] if rest else None, seed=a.seed)
            if best is None or r['dev'] > best[0]['dev']: best = (r, tp)
        R['drakes_mlp_hepg2'] = best[0]
        if a.final: R['drakes_mlp_hepg2'].update(test_pearson=pearson(best[1], D['test'][1][:, 0]), test_spearman=spearman(best[1], D['test'][1][:, 0]))
    R['eval_seconds'] = time.time() - t0
    json_dump(R, out_path)
    summ = dict(gue_dev=R['gue_linear']['selected_dev_mean'], gue_sel=R['gue_linear']['selected'], drakes_dev=R['drakes_linear']['selected_rec']['hepg2']['dev_pearson'],
                lm_dev_bpb=R.get('lm_dev', {}).get('bits_per_base'))
    print(out_path, json.dumps(summ), flush=True)


if __name__ == '__main__':
    main()
