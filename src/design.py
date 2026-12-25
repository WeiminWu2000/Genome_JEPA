"""Round 2 design loop: domain adaptation, then best-of-N distillation against the fixed reward model.

This script may touch ONLY the reward model.  The evaluation oracles are never loaded here; they are applied
afterwards by src/design_metrics.py, so nothing inside the loop can be tuned against them.

    python src/design.py --arm A|B|C --seed 0 --out runs_design/<name>

Stages, each resumable (re-running the same command continues):
  adapt            continued NTP on split R's sequences (labels never used), identical settings for every arm
  round r=0..R-1   sample N sequences; score with the reward model; keep the top `top_frac`; continue NTP on them
  final            the last sample is the designed set that gets evaluated

Everything that could differ between arms -- N, sampling seeds, temperature, selection fraction, optimiser,
learning rates, step counts, batch size -- is fixed in DEFAULTS and logged to config.json.
"""
import argparse, gzip, json, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT, DATA, BASE, PAD, CLS, SEP, load_base, ntp_loss, valid_mask, json_dump
import torch.nn.functional as F
from generate import sample
from reward import RewardCNN, predict_cnn
from tokenizers import Tokenizer

DEFAULTS = dict(
    # domain adaptation on split R (sequences only)
    adapt_epochs=2, adapt_lr=3e-5, adapt_warmup=100,
    # design rounds
    rounds=3, n_gen=30_000, top_frac=0.10, temperature=1.0, target_bp=200,
    round_epochs=5, round_lr=2e-5, round_warmup=20, reward_path='models/reward.pt',
    # in-loop scorer: 'own' = our CNN trained on split R; 'drakes' = DRAKES' published fine-tuning reward model
    reward_backend='own',
    # KL anchor to the round-0 (adapted) policy during the distillation rounds; 0.0 reproduces rounds 2-3
    kl_weight=0.0,
    # shared
    batch=128, micro=128, weight_decay=0.01, clip=1.0, betas=(0.9, 0.95), gen_bs=500,
)


def load_generator(arm, seed, device='cuda', ckpt=None):
    m = load_base(torch.float32, device)
    if ckpt is not None:                      # explicit checkpoint overrides the A/B/C mapping
        src = str(ckpt)
        sd = torch.load(src, map_location='cpu', weights_only=True)['online']
        m.load_state_dict({k: v.float() for k, v in sd.items()}, strict=True)
        return m, src
    if arm == 'A':
        src = 'A'
    else:
        src = str(ROOT / f'runs/fin_{arm}_s{seed}/ckpt_500000000.pt')
        sd = torch.load(src, map_location='cpu', weights_only=True)['online']    # the network carrying the LM head
        m.load_state_dict({k: v.float() for k, v in sd.items()}, strict=True)
    return m, src


def encode_seqs(tk, seqs):
    enc = tk.encode_batch(list(seqs))
    L = np.array([len(e.ids) for e in enc])
    x = np.full((len(enc), int(L.max())), PAD, np.int64)
    for i, e in enumerate(enc): x[i, :len(e.ids)] = e.ids
    assert (x[:, 0] == CLS).all() and (x[np.arange(len(L)), L - 1] == SEP).all()
    return torch.from_numpy(x), torch.from_numpy(L.astype(np.int64))


def finetune(model, x, L, cfg, epochs, lr, warmup, seed, tag, log, ref=None, kl_w=0.0):
    """NTP continued training; padding excluded by ntp_loss.

    With ref and kl_w > 0 an anchor term kl_w * KL(p_policy || p_ref) is added, averaged over the same
    valid next-token positions ntp_loss scores.  ref is frozen and never receives gradient.
    """
    model.train().requires_grad_(True)
    decay = [p for p in model.parameters() if p.ndim >= 2]; other = [p for p in model.parameters() if p.ndim < 2]
    opt = torch.optim.AdamW([dict(params=decay, weight_decay=cfg['weight_decay']), dict(params=other, weight_decay=0.0)],
                            lr=lr, betas=tuple(cfg['betas']), eps=1e-8)
    g = torch.Generator().manual_seed(seed)
    step = 0; t0 = time.time(); tokens = 0
    for ep in range(epochs):
        for idx in torch.randperm(len(L), generator=g).split(cfg['batch']):
            T = int(L[idx].max())
            ids = x[idx, :T].cuda(); Lb = L[idx].cuda()
            out = model(input_ids=ids, use_cache=False)
            ntp = ntp_loss(out.logits, ids, Lb)
            kl = torch.zeros((), device=ids.device)
            if ref is not None and kl_w > 0:
                with torch.no_grad():
                    rl = ref(input_ids=ids, use_cache=False).logits[:, :-1].float()
                pl = out.logits[:, :-1].float()
                m = valid_mask(Lb - 1, T - 1, ids.device)
                lp = F.log_softmax(pl, -1)
                kld = (lp.exp() * (lp - F.log_softmax(rl, -1))).sum(-1)
                kl = (kld * m).sum() / m.sum().clamp(min=1)
            loss = ntp + kl_w * kl
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['clip'])
            for gp in opt.param_groups: gp['lr'] = lr * min(1.0, (step + 1) / max(1, warmup))
            opt.step(); step += 1; tokens += int(Lb.sum())
            if step % 100 == 0:
                log(dict(phase=tag, step=step, epoch=ep, ntp=float(ntp), kl=float(kl), loss=float(loss),
                         tokens=tokens, seconds=time.time() - t0))
    log(dict(phase=tag + '_done', steps=step, tokens=tokens, seconds=time.time() - t0,
             peak_gb=torch.cuda.max_memory_allocated() / 2**30))
    model.eval().requires_grad_(False)
    return dict(steps=step, tokens=tokens, seconds=time.time() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', required=True, choices=['A', 'B', 'C'])
    ap.add_argument('--ckpt', default=None,
                    help='explicit generator checkpoint; overrides the A/B/C mapping. --arm still '
                         'labels the run and seeds every stochastic choice identically.')
    ap.add_argument('--seed', type=int, required=True)
    # D-36: vary only the design loop's RNG (generation order, kept-set batching) while
    # keeping --seed's checkpoint. Default None = use --seed, so every earlier run is
    # reproduced bit-identically by the default path.
    ap.add_argument('--design_seed', type=int, default=None)
    ap.add_argument('--out', required=True)
    ap.add_argument('--set', nargs='*', default=[])
    a = ap.parse_args()
    cfg = dict(DEFAULTS)
    for kv in a.set:
        k, v = kv.split('='); cfg[k] = json.loads(v)
    d = Path(a.out); d.mkdir(parents=True, exist_ok=True)
    logf = open(d / 'log.jsonl', 'a')
    def log(r):
        logf.write(json.dumps(r) + '\n'); logf.flush(); print(r, flush=True)

    torch.backends.cuda.matmul.allow_tf32 = False
    ds = a.seed if a.design_seed is None else a.design_seed
    torch.manual_seed(1000 * ds + 7); np.random.seed(1000 * ds + 7)
    tk = Tokenizer.from_file(str(BASE / 'tokenizer.json'))

    model, src = load_generator(a.arm, a.seed, ckpt=a.ckpt)
    json_dump(dict(arm=a.arm, seed=a.seed, design_seed=ds, source=src, **cfg), d / 'config.json')

    # fixed reward model (the only scorer this script may use)
    if cfg['reward_backend'] == 'drakes':
        from reward_drakes import load_reward_drakes as load_reward
    elif cfg['reward_backend'] == 'own':
        from reward2 import load_reward
    else:
        raise SystemExit(f"unknown reward_backend {cfg['reward_backend']!r}")
    rw_fn, rw_kind = load_reward(ROOT / cfg['reward_path'])
    log(dict(phase='reward', backend=cfg['reward_backend'], path=cfg['reward_path'], kind=rw_kind))
    LUT = np.full(256, 255, np.uint8)
    for i, c in enumerate(b'ACGT'): LUT[c] = i
    def score(seqs):
        s = torch.as_tensor(LUT[np.frombuffer(''.join(seqs).encode(), np.uint8)].reshape(len(seqs), -1).copy())
        return rw_fn(s)

    # ---------------- stage 1: domain adaptation on split R
    ad = d / 'adapted.pt'
    if ad.exists():
        model.load_state_dict(torch.load(ad, map_location='cuda', weights_only=True)); model.eval().requires_grad_(False)
        log(dict(phase='adapt', status='loaded'))
    else:
        R = np.load(DATA / 'design_R.npz')
        x, L = torch.as_tensor(R['x'].astype(np.int64)), torch.as_tensor(R['L'].astype(np.int64))
        log(dict(phase='adapt', status='start', n=len(L), mean_tokens=float(L.float().mean())))
        info = finetune(model, x, L, cfg, cfg['adapt_epochs'], cfg['adapt_lr'], cfg['adapt_warmup'], 5000 + ds, 'adapt', log)
        torch.save(model.state_dict(), ad); json_dump(info, d / 'adapt_info.json')

    # ---------------- reference policy for the KL anchor (frozen round-0 / adapted model)
    ref = None
    if cfg['kl_weight'] > 0:
        ref = load_base(torch.float32, 'cuda')
        ref.load_state_dict(torch.load(ad, map_location='cuda', weights_only=True))
        ref.eval().requires_grad_(False)
        log(dict(phase='kl_ref', path=str(ad), kl_weight=cfg['kl_weight']))

    # ---------------- stage 2: design rounds
    for r in range(cfg['rounds'] + 1):
        gf = d / f'gen_r{r}.jsonl.gz'
        if not gf.exists():
            rows, cost = sample(model, cfg['n_gen'], 10_000 * ds + r, cfg['target_bp'], bs=cfg['gen_bs'],
                                max_tokens=160, temperature=cfg['temperature'])
            ok = [x for x in rows if x['valid'] and len(x['seq']) == cfg['target_bp']]
            sc = score([x['seq'] for x in ok]) if ok else np.zeros(0)
            for x, v in zip(ok, sc): x['reward'] = float(v)
            with gzip.open(gf, 'wt') as f:
                for x in rows: f.write(json.dumps(x) + '\n')
            log(dict(phase='gen', round=r, n=len(rows), n_valid=len(ok), valid_frac=len(ok) / len(rows),
                     reward_mean=float(sc.mean()) if len(sc) else None, reward_median=float(np.median(sc)) if len(sc) else None,
                     reward_p90=float(np.quantile(sc, 0.9)) if len(sc) else None, **cost))
        if r == cfg['rounds']:
            break
        mf = d / f'model_r{r+1}.pt'
        if mf.exists():
            model.load_state_dict(torch.load(mf, map_location='cuda', weights_only=True)); model.eval().requires_grad_(False)
            log(dict(phase='finetune', round=r + 1, status='loaded')); continue
        with gzip.open(gf, 'rt') as f:
            rows = [json.loads(l) for l in f]
        ok = [x for x in rows if x.get('valid') and len(x['seq']) == cfg['target_bp'] and 'reward' in x]
        ok.sort(key=lambda x: -x['reward'])
        keep = ok[:max(1, int(round(cfg['top_frac'] * cfg['n_gen'])))]
        log(dict(phase='select', round=r + 1, n_pool=len(ok), n_keep=len(keep),
                 kept_reward_mean=float(np.mean([x['reward'] for x in keep])),
                 kept_reward_min=float(min(x['reward'] for x in keep))))
        x, L = encode_seqs(tk, [z['seq'] for z in keep])
        finetune(model, x, L, cfg, cfg['round_epochs'], cfg['round_lr'], cfg['round_warmup'], 6000 + 10 * ds + r,
                 f'ft_r{r+1}', log, ref=ref, kl_w=cfg['kl_weight'])
        torch.save(model.state_dict(), mf)
    json_dump(dict(done=True, time=time.strftime('%Y-%m-%dT%H:%M:%S')), d / 'done.json')
    log(dict(phase='done'))


if __name__ == '__main__':
    main()
