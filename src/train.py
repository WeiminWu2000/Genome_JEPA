"""Continued pre-training of GenomeOcean-100M: arm 'ntp' (B) or 'jepa' (C = NTP + JEPA-DNA-style latent objective).

Usage: python src/train.py --config configs/<name>.json [--max_steps N] [--run_dir DIR]
A run directory holds: config.json, state.pt (full resume state), ckpt_<tokens>.pt (fp32 online+EMA weights),
train_log.jsonl, flops.json, done.json.  Re-running the same command resumes from state.pt.
"""
import argparse, copy, json, math, os, random, signal, sys, threading, time, queue
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).parent))
from common import *

DEFAULTS = dict(
    arm='ntp', seed=0, optimizer='adamw', lr=1e-5, warmup_steps=500, warmup_start_frac=0.6, weight_decay=0.01,
    betas=(0.9, 0.95), momentum=0.9, clip=1.0, micro_bs=32, accum=4,
    total_tokens=500_000_000, ckpt_tokens=[50_000_000, 100_000_000, 250_000_000, 500_000_000],
    horizon_tokens=500_000_000,                      # EMA and masking schedules span this many tokens
    ema_start=0.996, ema_end=1.0,
    # JEPA (official reproduce params unless noted)
    w_ntp=1.0, w_jepa=1.0, w_var=25.0, w_cov=0.5, var_gamma=1.0,
    pred_depth=4, pred_heads=2, pred_dim=384,
    regions_start=2, regions_end=4, min_ratio_start=0.1, min_ratio_end=0.3, max_ratio_start=0.3, max_ratio_end=0.5,
    pred_warmup_steps=1000, pred_warmup_lr=1e-5, target_layernorm=True, rep='last', jepa_norm='none',
    log_every=50, diag_every=500, resume_every=500, pool_ext=False,
)


# ------------------------------------------------------------------ predictor (replica of official TransformerPredictor)
def sincos(dim, n):
    pos = np.arange(n, dtype=np.float32)[:, None]; div = np.exp(np.arange(dim, dtype=np.float32) * (-np.log(10000.0) / dim))
    pe = np.zeros((n, dim), np.float32); pe[:, 0::2] = np.sin(pos * div[0::2]); pe[:, 1::2] = np.cos(pos * div[1::2])
    return torch.from_numpy(pe)


class Predictor(nn.Module):
    def __init__(self, d=768, dp=384, depth=4, heads=2, max_len=WIN):
        super().__init__()
        self.embed = nn.Linear(d, dp); self.mask_token = nn.Parameter(torch.zeros(1, 1, dp))
        self.register_buffer('pos', sincos(dp, max_len)[None], persistent=False)
        layer = nn.TransformerEncoderLayer(dp, heads, 4 * dp, dropout=0.0, activation='gelu', batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dp); self.proj = nn.Linear(dp, d)
        for p in (self.mask_token, self.embed.weight, self.proj.weight): nn.init.trunc_normal_(p, std=0.02)
        nn.init.zeros_(self.embed.bias); nn.init.zeros_(self.proj.bias)

    def forward(self, h, tmask, valid):
        x = self.embed(h)
        x = torch.where(tmask[..., None], self.mask_token.to(x.dtype).expand_as(x), x)   # re-masking
        x = x + self.pos[:, :x.shape[1]].to(x.dtype)
        x = self.blocks(x, src_key_padding_mask=~valid)
        return self.proj(self.norm(x))


# ------------------------------------------------------------------ masking (replica of official DNAMaskSampler + linear schedule)
def mask_params(cfg, step, horizon):
    p = min(max(step / max(1, horizon), 0.0), 1.0)
    nr = int(round(cfg['regions_start'] + (cfg['regions_end'] - cfg['regions_start']) * p))
    lo = cfg['min_ratio_start'] + (cfg['min_ratio_end'] - cfg['min_ratio_start']) * p
    hi = max(lo, cfg['max_ratio_start'] + (cfg['max_ratio_end'] - cfg['max_ratio_start']) * p)
    return nr, lo, hi


def sample_masks(L, T, nr, lo, hi, rng):
    m = np.zeros((len(L), T), bool)
    for i, valid in enumerate(L.tolist()):
        a, b = 1, valid - 1                        # never mask [CLS] (pos 0) or the final token ([SEP])
        span = b - a
        if span <= 0: continue
        total = int(span * rng.uniform(lo, hi))
        if total <= 0: continue
        k = int(rng.integers(1, nr + 1))
        sizes, rem = [], total
        for j in range(k - 1):
            mx = rem - (k - j - 1)
            t = 1 if mx <= 1 else int(rng.integers(1, mx + 1))
            sizes.append(t); rem -= t
        sizes.append(rem); rng.shuffle(sizes)
        for s in sizes:
            ms = b - s
            if ms <= a: continue
            st = int(rng.integers(a, ms + 1)); m[i, st:st + s] = True
    return torch.from_numpy(m)


def agg(h, L, how):
    return pool(h, L, how)


def bstd(z):
    z = z.float(); return (z - z.mean(0)) / z.std(0).clamp_min(1e-4)


# ------------------------------------------------------------------ losses
def var_loss(z, gamma, eps=1e-4):
    return F.relu(gamma - z.float().std(0) + eps).mean()


def cov_loss(z):
    z = z.float(); n, d = z.shape; z = z - z.mean(0)
    c = z.T @ z / (n - 1)
    return (c.pow(2).sum() - c.diagonal().pow(2).sum()) / (d * (d - 1))


def cos_loss(p, t):
    return (1 - F.cosine_similarity(p.float(), t.float(), dim=-1)).mean()


# ------------------------------------------------------------------ trainer
class Trainer:
    def __init__(self, cfg, run_dir):
        self.cfg, self.dir = cfg, Path(run_dir); self.dir.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(cfg['seed']); np.random.seed(cfg['seed']); random.seed(cfg['seed'])
        self.dev = 'cuda'
        self.model = load_base(torch.float32)          # online (context) encoder + LM head, fp32 master weights
        self.model.train()
        self.ema = copy.deepcopy(self.model).requires_grad_(False).eval()   # target encoder (C) / EMA control (B)
        self.theta0_norm = math.sqrt(sum(p.detach().float().pow(2).sum().item() for p in self.model.parameters()))
        self.jepa = cfg['arm'] == 'jepa'
        self.pred = Predictor(768, cfg['pred_dim'], cfg['pred_depth'], cfg['pred_heads']).to(self.dev) if self.jepa else None
        # data
        pool = np.load(DATA / 'pool.npy')
        self.order = np.random.default_rng(10_000 + cfg['seed']).permutation(pool.shape[0])
        self.pool = pool[self.order]
        if cfg['pool_ext']:      # compute-matched continuation: fresh decontaminated windows appended after the main pool
            ext = np.load(DATA / 'pool_ext.npy'); ext = ext[np.random.default_rng(20_000 + cfg['seed']).permutation(len(ext))]
            assert not np.intersect1d(ext, pool).size
            self.pool = np.concatenate([self.pool, ext])
        self.win = Windows('train')
        self.bs = cfg['micro_bs'] * cfg['accum']
        mean_len = float(self.win.L[pool].mean())
        self.horizon = int(round(cfg['horizon_tokens'] / (self.bs * mean_len)))
        self.max_steps_data = len(self.pool) // self.bs
        # optimizer: decay only >=2-D tensors
        params = list(self.model.parameters()) + (list(self.pred.parameters()) if self.jepa else [])
        decay = [p for p in params if p.ndim >= 2]; no_decay = [p for p in params if p.ndim < 2]
        groups = [dict(params=decay, weight_decay=cfg['weight_decay']), dict(params=no_decay, weight_decay=0.0)]
        if cfg['optimizer'] == 'adamw':
            self.opt = torch.optim.AdamW(groups, lr=cfg['lr'], betas=tuple(cfg['betas']), eps=1e-8, fused=True)
        else:
            self.opt = torch.optim.SGD(groups, lr=cfg['lr'], momentum=cfg['momentum'])
        if self.jepa:
            pg = [p for p in self.pred.parameters()]
            self.popt = (torch.optim.AdamW(pg, lr=cfg['pred_warmup_lr'], betas=tuple(cfg['betas']), weight_decay=cfg['weight_decay'])
                         if cfg['optimizer'] == 'adamw' else torch.optim.SGD(pg, lr=cfg['pred_warmup_lr'], momentum=cfg['momentum'], weight_decay=cfg['weight_decay']))
        self.step = 0; self.pstep = 0; self.tokens = 0; self.padded_tokens = 0
        self.gpu_seconds = 0.0; self.pred_gpu_seconds = 0.0; self.saved = []
        self.gamma = (cfg['var_gamma'], cfg['var_gamma']) if cfg['var_gamma'] != 'init' else None
        self.stop = False
        signal.signal(signal.SIGTERM, self._sig); signal.signal(signal.SIGUSR1, self._sig)
        self.log = open(self.dir / 'train_log.jsonl', 'a')
        if (self.dir / 'state.pt').exists(): self._load()

    def _sig(self, *a): self.stop = True

    # ---------------- schedules
    def lr_at(self, s):
        c = self.cfg
        if s < c['warmup_steps']:
            return c['lr'] * (c['warmup_start_frac'] + (1 - c['warmup_start_frac']) * s / c['warmup_steps'])
        return c['lr']

    def ema_m(self, s):
        c = self.cfg
        return min(c['ema_end'], c['ema_start'] + s * (c['ema_end'] - c['ema_start']) / max(1, self.horizon))

    # ---------------- data
    def rows(self, s):
        return self.pool[s * self.bs:(s + 1) * self.bs]

    def prefetch(self, steps):
        q = queue.Queue(maxsize=4)
        def work():
            for s in steps:
                q.put((s, self.win.batch(self.rows(s))))
            q.put(None)
        threading.Thread(target=work, daemon=True).start()
        while (item := q.get()) is not None:
            yield item

    # ---------------- forward pieces
    def jepa_terms(self, ids, L, s, grad_backbone=True):
        """Returns dict of loss terms for one micro-batch (C)."""
        c = self.cfg; T = ids.shape[1]; valid = valid_mask(L, T, self.dev)
        nr, lo, hi = mask_params(c, s, self.horizon)
        rng = np.random.default_rng([c['seed'], s, int(ids[0, 1]), int(L.sum())])
        tm = sample_masks(L.cpu().numpy(), T, nr, lo, hi, rng).to(self.dev)
        ctx_ids = ids.masked_fill(tm, MASK)
        rep = c['rep']
        with torch.no_grad():
            ht, _ = hidden(self.ema, ids)
            if c['target_layernorm']: ht = F.layer_norm(ht.float(), (ht.shape[-1],))
            zt = agg(ht, L, rep)
        with torch.set_grad_enabled(grad_backbone):
            hc, _ = hidden(self.model, ctx_ids)
        if not grad_backbone: hc = hc.detach()
        zp = agg(self.pred(hc, tm, valid), L, rep)
        jl = cos_loss(bstd(zp), bstd(zt)) if c['jepa_norm'] == 'batch' else cos_loss(zp, zt)
        out = dict(jepa=jl, mask_frac=(tm.sum() / (L - 2).clamp_min(1).sum()).detach())
        if grad_backbone:
            hf, _ = hidden(self.model, ids)                     # unmasked forward: NTP + variance/covariance (no dropout in GenomeOcean)
            logits = self.model.lm_head(hf)
            out['ntp_sum'] = ntp_loss(logits, ids, L, reduction='sum')
            ze = agg(hf, L, rep)
            zq = agg(self.pred(hf, torch.zeros_like(tm), valid), L, rep)
            out['var_enc'] = var_loss(ze, self.gamma[0]); out['var_pred'] = var_loss(zq, self.gamma[1]); out['cov'] = cov_loss(ze)
            out['std_enc'] = ze.float().std(0).mean().detach(); out['std_pred'] = zq.float().std(0).mean().detach()
            out['std_tgt'] = zt.float().std(0).mean().detach()
            out['cos_raw'] = F.cosine_similarity(zp.float(), zt.float(), dim=-1).mean().detach()
        return out

    def total(self, o, n_pred_tokens):
        c = self.cfg
        if 'jepa' not in o:
            return o['ntp_sum'] / n_pred_tokens
        loss = c['w_jepa'] * o['jepa'] / c['accum']
        if 'ntp_sum' in o:
            loss = loss + c['w_ntp'] * o['ntp_sum'] / n_pred_tokens + (c['w_var'] * (o['var_enc'] + o['var_pred']) + c['w_cov'] * o['cov']) / c['accum']
        return loss

    def micro(self, ids, L, s, grad_backbone=True):
        if self.jepa:
            return self.jepa_terms(ids, L, s, grad_backbone)
        logits = self.model(input_ids=ids, use_cache=False).logits
        return dict(ntp_sum=ntp_loss(logits, ids, L, reduction='sum'))

    # ---------------- one optimizer step
    def train_step(self, batch, s, phase):
        ids_all, L_all = batch
        ids_all, L_all = ids_all.to(self.dev, non_blocking=True), L_all.to(self.dev)
        n_pred = (L_all - 1).sum()
        agg = {}
        opt = self.opt if phase == 'main' else self.popt
        opt.zero_grad(set_to_none=True)
        for ids, L in zip(ids_all.split(self.cfg['micro_bs']), L_all.split(self.cfg['micro_bs'])):
            T = int(L.max()); ids = ids[:, :T].contiguous()        # trim common right padding (exact for causal model)
            with torch.autocast('cuda', torch.bfloat16):
                o = self.micro(ids, L, s, grad_backbone=(phase == 'main'))
                loss = self.total(o, n_pred)
            loss.backward()
            for k, v in o.items(): agg[k] = agg.get(k, 0.0) + float(v)
            self.padded_tokens += ids.numel() if phase == 'main' else 0
        params = [p for g in opt.param_groups for p in g['params']]
        gn = torch.nn.utils.clip_grad_norm_(params, self.cfg['clip'])
        if not torch.isfinite(gn): raise FloatingPointError(f'non-finite grad norm at step {s}')
        lr = self.lr_at(s) if phase == 'main' else self.cfg['pred_warmup_lr']
        for g in opt.param_groups: g['lr'] = lr
        opt.step()
        if phase == 'main':
            m = self.ema_m(s)
            with torch.no_grad():
                for pe, po in zip(self.ema.parameters(), self.model.parameters()):
                    pe.mul_(m).add_(po.detach(), alpha=1 - m)
        k = self.cfg['accum']
        rec = {kk: (v / k) for kk, v in agg.items() if kk != 'ntp_sum'}
        if 'ntp_sum' in agg: rec['ntp'] = agg['ntp_sum'] / float(n_pred)
        rec.update(grad_norm=float(gn), lr=lr)
        if phase == 'main': rec['ema_m'] = m
        return rec, int(L_all.sum())

    # ---------------- diagnostics: per-term gradient norms w.r.t. backbone parameters (excluded from timing)
    def grad_diag(self, batch, s):
        ids, L = batch; ids, L = ids[:self.cfg['micro_bs']].to(self.dev), L[:self.cfg['micro_bs']].to(self.dev)
        ids = ids[:, :int(L.max())].contiguous()
        bp = [p for p in self.model.parameters()]
        out = {}
        with torch.autocast('cuda', torch.bfloat16):
            o = self.micro(ids, L, s)
            terms = {'ntp': o['ntp_sum'] / (L - 1).sum()}
            if self.jepa:
                c = self.cfg
                terms.update(jepa=c['w_jepa'] * o['jepa'], var=c['w_var'] * (o['var_enc'] + o['var_pred']), cov=c['w_cov'] * o['cov'])
                terms['ntp'] = c['w_ntp'] * terms['ntp']
        for name, t in terms.items():
            g = torch.autograd.grad(t, bp, retain_graph=True, allow_unused=True)
            out[f'gnorm_{name}'] = math.sqrt(sum(float(x.float().pow(2).sum()) for x in g if x is not None))
        drift = math.sqrt(sum(float((p.detach() - q).float().pow(2).sum()) for p, q in zip(self.model.parameters(), self.theta0)))
        out['rel_drift'] = drift / self.theta0_norm
        out['ema_online_dist'] = math.sqrt(sum(float((p.detach() - q.detach()).float().pow(2).sum()) for p, q in zip(self.model.parameters(), self.ema.parameters()))) / self.theta0_norm
        self.opt.zero_grad(set_to_none=True)
        return out

    @torch.no_grad()
    def measure_gamma(self, n_batches=4):
        """Scale-adapted VICReg threshold: mean per-dimension std of the encoder / predictor sequence
        representations at the start of joint training, on the first batches of the data order."""
        se, sp = [], []
        for s in range(n_batches):
            ids_all, L_all = self.win.batch(self.rows(s))
            for ids, L in zip(ids_all.split(self.cfg['micro_bs']), L_all.split(self.cfg['micro_bs'])):
                ids, L = ids[:, :int(L.max())].to(self.dev), L.to(self.dev)
                with torch.autocast('cuda', torch.bfloat16):
                    h, _ = hidden(self.model, ids)
                    valid = valid_mask(L, ids.shape[1], self.dev)
                    ze = agg(h, L, self.cfg['rep']); zq = agg(self.pred(h, torch.zeros_like(valid), valid), L, self.cfg['rep'])
                se.append(float(ze.float().std(0).mean())); sp.append(float(zq.float().std(0).mean()))
        return (float(np.mean(se)), float(np.mean(sp)))

    # ---------------- checkpointing
    def _state(self):
        st = dict(cfg=self.cfg, step=self.step, pstep=self.pstep, tokens=self.tokens, padded_tokens=self.padded_tokens,
                  gpu_seconds=self.gpu_seconds, pred_gpu_seconds=self.pred_gpu_seconds, saved=self.saved, gamma=self.gamma,
                  model=self.model.state_dict(), ema=self.ema.state_dict(), opt=self.opt.state_dict(),
                  rng=dict(torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all(), numpy=np.random.get_state(), python=random.getstate()),
                  log_pos=self.log.tell())
        if self.jepa: st.update(pred=self.pred.state_dict(), popt=self.popt.state_dict())
        return st

    def save_state(self):
        tmp = self.dir / 'state.pt.tmp'; torch.save(self._state(), tmp); tmp.replace(self.dir / 'state.pt')

    def _load(self):
        st = torch.load(self.dir / 'state.pt', map_location='cpu', weights_only=False)
        for k in ('step', 'pstep', 'tokens', 'padded_tokens', 'gpu_seconds', 'pred_gpu_seconds', 'saved', 'gamma'): setattr(self, k, st[k])
        self.model.load_state_dict(st['model']); self.ema.load_state_dict(st['ema']); self.opt.load_state_dict(st['opt'])
        if self.jepa: self.pred.load_state_dict(st['pred']); self.popt.load_state_dict(st['popt'])
        torch.set_rng_state(st['rng']['torch']); torch.cuda.set_rng_state_all(st['rng']['cuda'])
        np.random.set_state(st['rng']['numpy']); random.setstate(st['rng']['python'])
        self.log.truncate(st['log_pos']); self.log.seek(st['log_pos'])     # drop log lines written after the saved state
        print(f'resumed at step {self.step} pstep {self.pstep} tokens {self.tokens}', flush=True)

    def save_ckpt(self, tag):
        path = self.dir / f'ckpt_{tag}.pt'
        torch.save(dict(online=self.model.state_dict(), ema=self.ema.state_dict(), step=self.step, tokens=self.tokens,
                        gpu_seconds=self.gpu_seconds, pred_gpu_seconds=self.pred_gpu_seconds, padded_tokens=self.padded_tokens,
                        cfg=self.cfg), path.with_suffix('.tmp'))
        path.with_suffix('.tmp').replace(path)
        self.saved.append(dict(tag=tag, step=self.step, tokens=self.tokens, gpu_seconds=self.gpu_seconds + self.pred_gpu_seconds))

    def write(self, rec):
        self.log.write(json.dumps(rec) + '\n'); self.log.flush()

    # ---------------- flop count (one step of each phase, exact matmul/attention FLOPs from torch's counter)
    def count_flops(self):
        from torch.utils.flop_counter import FlopCounterMode
        res = {}
        model_sd = {k: v.clone() for k, v in self.model.state_dict().items()}
        pred_sd = {k: v.clone() for k, v in self.pred.state_dict().items()} if self.jepa else None
        ema_sd = {k: v.clone() for k, v in self.ema.state_dict().items()}
        opt_sd = copy.deepcopy(self.opt.state_dict()); popt_sd = copy.deepcopy(self.popt.state_dict()) if self.jepa else None
        phases = ['main'] + (['pred'] if self.jepa else [])
        g0 = self.gamma; self.gamma = self.gamma or (1.0, 1.0)
        batch = self.win.batch(self.rows(0))
        for ph in phases:
            pt = self.padded_tokens
            with FlopCounterMode(display=False) as fc:
                self.train_step(batch, 0, ph)
            res[ph] = dict(flops=int(fc.get_total_flops()), valid_tokens=int(batch[1].sum()))
            self.padded_tokens = pt
        self.model.load_state_dict(model_sd); self.ema.load_state_dict(ema_sd); self.opt.load_state_dict(opt_sd)
        if self.jepa: self.pred.load_state_dict(pred_sd); self.popt.load_state_dict(popt_sd)
        self.gamma = g0
        json_dump(res, self.dir / 'flops.json')
        return res

    # ---------------- main loop
    def run(self, max_steps=None):
        c = self.cfg
        json_dump(c, self.dir / 'config.json')
        self.theta0 = [p.detach().clone() for p in load_base(torch.float32).parameters()]
        if not (self.dir / 'flops.json').exists(): print('flops', self.count_flops(), flush=True)
        if self.step == 0 and self.pstep == 0 and not any(x['tag'] == 0 for x in self.saved):
            self.saved.append(dict(tag=0, step=0, tokens=0, gpu_seconds=0.0))   # token-0 checkpoint is A itself
        torch.cuda.reset_peak_memory_stats()
        # phase 1 (C only): predictor warmup on the first batches of the same data order; backbone frozen
        if self.jepa and self.pstep < c['pred_warmup_steps']:
            t_last = time.time()
            for s, batch in self.prefetch(range(self.pstep, c['pred_warmup_steps'])):
                torch.cuda.synchronize(); t0 = time.time()
                rec, ntok = self.train_step(batch, 0, 'pred')
                torch.cuda.synchronize(); self.pred_gpu_seconds += time.time() - t0
                self.pstep = s + 1
                if self.pstep % c['log_every'] == 0:
                    rec.update(phase='pred', pstep=self.pstep, pred_gpu_seconds=self.pred_gpu_seconds, peak_gb=torch.cuda.max_memory_allocated() / 2**30)
                    self.write(rec); print(rec, flush=True)
                if self.pstep % c['resume_every'] == 0 or self.stop: self.save_state()
                if self.stop: return
        # phase 2: joint training
        if self.jepa and self.gamma is None:
            self.gamma = self.measure_gamma(); self.write(dict(phase='gamma', gamma=list(self.gamma))); print('gamma', self.gamma, flush=True)
        next_ck = [t for t in c['ckpt_tokens'] if t not in [x['tag'] for x in self.saved]]
        last_step = self.max_steps_data if max_steps is None else min(self.max_steps_data, max_steps)
        win_t, win_tok = 0.0, 0
        for s, batch in self.prefetch(range(self.step, last_step)):
            if self.tokens >= c['total_tokens']: break
            if s % c['diag_every'] == 0:
                d = self.grad_diag(batch, s); d.update(phase='diag', step=s, tokens=self.tokens); self.write(d); print(d, flush=True)
            torch.cuda.synchronize(); t0 = time.time()
            rec, ntok = self.train_step(batch, s, 'main')
            torch.cuda.synchronize(); dt = time.time() - t0
            self.gpu_seconds += dt; win_t += dt; win_tok += ntok
            self.step = s + 1; self.tokens += ntok
            if self.step % c['log_every'] == 0:
                rec.update(phase='main', step=self.step, tokens=self.tokens, gpu_seconds=self.gpu_seconds,
                           tok_per_s=win_tok / win_t, peak_gb=torch.cuda.max_memory_allocated() / 2**30)
                win_t, win_tok = 0.0, 0
                self.write(rec); print(rec, flush=True)
            while next_ck and self.tokens >= next_ck[0]:
                self.save_ckpt(next_ck.pop(0)); self.save_state()
            if self.step % c['resume_every'] == 0 or self.stop: self.save_state()
            if self.stop: print('stopping on signal', flush=True); return
        self.save_state()
        if self.tokens >= c['total_tokens'] or self.step >= self.max_steps_data:
            json_dump(dict(step=self.step, tokens=self.tokens, padded_tokens=self.padded_tokens, gpu_seconds=self.gpu_seconds,
                           pred_gpu_seconds=self.pred_gpu_seconds, peak_gb=torch.cuda.max_memory_allocated() / 2**30, saved=self.saved),
                      self.dir / 'done.json')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True); ap.add_argument('--run_dir'); ap.add_argument('--max_steps', type=int)
    ap.add_argument('--set', nargs='*', default=[], help='key=json overrides')
    a = ap.parse_args()
    cfg = dict(DEFAULTS); cfg.update(json.load(open(a.config)))
    for kv in a.set:
        k, v = kv.split('=', 1); cfg[k] = json.loads(v)
    unknown = set(cfg) - set(DEFAULTS) - {'name', 'notes'}
    assert not unknown, unknown
    run_dir = a.run_dir or str(ROOT / 'runs' / cfg['name'])
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    Trainer(cfg, run_dir).run(a.max_steps)


if __name__ == '__main__':
    main()
