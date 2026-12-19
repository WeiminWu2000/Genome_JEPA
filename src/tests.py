"""Correctness checks for the CPT trainer. Writes results to cpt/audit/tests.json.  Run on one GPU."""
import json, shutil, sys, tempfile
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).parent))
from common import *
import train as T
from tokenizers import Tokenizer

R = {}
def check(name, ok, **info):
    R[name] = dict(ok=bool(ok), **info); print(name, 'OK' if ok else 'FAIL', info, flush=True)

torch.manual_seed(0)
dev = 'cuda'
# 1. tokenizer <-> embedding
tk = Tokenizer.from_file(str(BASE / 'tokenizer.json'))
m = load_base(torch.float32).eval()
check('tokenizer_vocab_matches_embedding', tk.get_vocab_size() == m.config.vocab_size == m.model.embed_tokens.weight.shape[0] == m.lm_head.weight.shape[0],
      vocab=tk.get_vocab_size(), emb=m.model.embed_tokens.weight.shape[0])
specials = {t: tk.token_to_id(t) for t in ['[UNK]', '[CLS]', '[SEP]', '[PAD]', '[MASK]']}
check('special_ids', specials == {'[UNK]': 0, '[CLS]': 1, '[SEP]': 2, '[PAD]': 3, '[MASK]': 4} and m.config.pad_token_id == 3, specials=specials)
s = 'ACGTTGCAAGGCTTAACCGGTATATCGCGATTTAAACCCGGGTTTACGT'
e = tk.encode(s)
check('tokenize_roundtrip', tk.decode(e.ids, skip_special_tokens=True).replace(' ', '') == s and e.ids[0] == CLS and e.ids[-1] == SEP)
W = Windows('train'); ids, L = W.batch(np.load(DATA / 'pool.npy')[:8])
check('window_format', bool((ids[:, 0] == CLS).all() and (ids[torch.arange(8), L - 1] == SEP).all() and (ids[valid_mask(L, 256) == False] == PAD).all()),
      lengths=L.tolist())
ids, L = ids.to(dev), L.to(dev)
# 2. causality: perturbing tokens after position t never changes logits at <= t
with torch.no_grad():
    base = m(input_ids=ids).logits
    t = 100; ids2 = ids.clone(); ids2[:, t + 1:] = torch.randint(5, 4096, ids2[:, t + 1:].shape, device=dev)
    pert = m(input_ids=ids2).logits
check('ntp_no_future_access', torch.allclose(base[:, :t + 1], pert[:, :t + 1], atol=1e-4), max_diff=float((base[:, :t + 1] - pert[:, :t + 1]).abs().max()))
# 3. padding invariance: no attention mask + right padding == explicit mask, and pad fill value irrelevant at valid positions
with torch.no_grad():
    am = valid_mask(L, 256, dev).long()
    ref = m(input_ids=ids, attention_mask=am).logits
    ids3 = ids.masked_fill(~am.bool(), 7)
    alt = m(input_ids=ids3).logits
    v = am.bool()
check('right_padding_exact_without_mask', torch.allclose(ref[v], base[v], atol=1e-4) and torch.allclose(alt[v], base[v], atol=1e-4),
      max_diff=float(max((ref[v] - base[v]).abs().max(), (alt[v] - base[v]).abs().max())))
# position ids: explicit 0..T-1 equals default
with torch.no_grad():
    pos = torch.arange(256, device=dev)[None].expand(8, -1)
    pp = m(input_ids=ids, position_ids=pos).logits
check('position_ids_default', torch.allclose(pp, base, atol=1e-5))
# 4. NTP loss ignores padding, includes [SEP]
lsum = ntp_loss(base, ids, L, 'sum'); lsum2 = ntp_loss(alt, ids3, L, 'sum')
manual = sum(F.cross_entropy(base[i, :L[i] - 1], ids[i, 1:L[i]], reduction='sum') for i in range(8))
check('ntp_loss_padding_free', torch.allclose(lsum, lsum2, rtol=1e-5) and torch.allclose(lsum, manual, rtol=1e-5), loss=float(lsum))
# 5. pooling ignores padding
h, _ = hidden(m, ids); h3, _ = hidden(m, ids3)
check('pooling_padding_free', torch.allclose(pool(h, L, 'mean'), pool(h3, L, 'mean'), atol=1e-4) and torch.allclose(pool(h, L, 'last'), pool(h3, L, 'last'), atol=1e-4))
# hidden-layer hooks: layer 12 equals final, intermediate differ
_, hs = hidden(m, ids, [6, 12])
check('layer_hooks', torch.equal(hs[12], h) and hs[6].shape == h.shape and not torch.allclose(hs[6], h))
del m
# 6. JEPA mechanics in the trainer
tmp = Path(tempfile.mkdtemp(dir=ROOT / 'runs'))
cfg = dict(T.DEFAULTS); cfg.update(name='test', arm='jepa', optimizer='adamw', lr=1e-5, pred_warmup_steps=2, log_every=1, diag_every=1000, resume_every=1000)
tr = T.Trainer(cfg, tmp / 'a')
ids, L = tr.win.batch(tr.rows(0)); ids, L = ids[:16].to(dev), L[:16].to(dev); ids = ids[:, :int(L.max())]
nr, lo, hi = T.mask_params(cfg, 0, tr.horizon)
rng = np.random.default_rng(0); tm = T.sample_masks(L.cpu().numpy(), ids.shape[1], nr, lo, hi, rng).to(dev)
Lc = L.cpu()
ok = all(not tm[i, 0] and not tm[i, Lc[i] - 1:].any() for i in range(16))
frac = float(tm.sum() / (L - 2).sum())
check('mask_excludes_cls_sep_padding', ok, mask_frac=frac, params=[nr, lo, hi])
# target leakage: changing original tokens at masked positions leaves context/predictor output unchanged
ctx = ids.masked_fill(tm, MASK)
ids_alt = torch.where(tm, torch.randint(5, 4096, ids.shape, device=dev), ids)
ctx_alt = ids_alt.masked_fill(tm, MASK)
valid = valid_mask(L, ids.shape[1], dev); idx = torch.arange(16, device=dev); last = last_index(L).to(dev)
with torch.no_grad():
    hc, _ = hidden(tr.model, ctx); hc2, _ = hidden(tr.model, ctx_alt)
    zp = tr.pred(hc, tm, valid)[idx, last]; zp2 = tr.pred(hc2, tm, valid)[idx, last]
    zt, _ = hidden(tr.ema, ids); zt2, _ = hidden(tr.ema, ids_alt)
check('context_blind_to_targets', torch.equal(ctx, ctx_alt) and torch.equal(zp, zp2) and not torch.allclose(zt, zt2))
# re-masking: predictor output independent of context states at masked positions
with torch.no_grad():
    noise = torch.where(tm[..., None], torch.randn_like(hc) * 10, hc)
    check('predictor_remask', torch.allclose(tr.pred(noise, tm, valid), tr.pred(hc, tm, valid), atol=1e-5))
    # predictor ignores padding
    h_pad = torch.where(valid[..., None], hc, torch.randn_like(hc) * 10)
    check('predictor_padding_free', torch.allclose(tr.pred(h_pad, tm, valid)[valid], tr.pred(hc, tm, valid)[valid], atol=1e-4))
# stop-gradient and EMA: after one main step, target params equal EMA formula exactly and have no grad
ema_before = [p.detach().clone() for p in tr.ema.parameters()]
tr.pstep = cfg['pred_warmup_steps']
batch = tr.win.batch(tr.rows(0))
rec, _ = tr.train_step(batch, 0, 'main')
mmt = tr.ema_m(0)
exp_ok = all(torch.allclose(pe, mmt * b + (1 - mmt) * po.detach(), atol=1e-7) for pe, b, po in zip(tr.ema.parameters(), ema_before, tr.model.parameters()))
check('target_no_grad_and_ema', all(p.grad is None and not p.requires_grad for p in tr.ema.parameters()) and exp_ok, ema_m=mmt, losses=rec)
check('all_backbone_params_updated', all(p.grad is not None for p in tr.model.parameters()) and all(p.grad is not None for p in tr.pred.parameters()))
# pred-warmup phase leaves backbone untouched
before = [p.detach().clone() for p in tr.model.parameters()]
pb = [p.detach().clone() for p in tr.pred.parameters()]
tr.train_step(batch, 0, 'pred')
check('pred_phase_freezes_backbone', all(torch.equal(a, b) for a, b in zip(before, tr.model.parameters())) and any(not torch.equal(a, b) for a, b in zip(pb, tr.pred.parameters())))
del tr; torch.cuda.empty_cache()
# 7. labels never used in training: the trainer reads only pool windows (structural check)
src = (Path(__file__).parent / 'train.py').read_text()
check('no_downstream_data_in_trainer', all(w not in src for w in ['gue_', 'drakes_', 'label']))
# 8. resume == continuous (both arms)
for arm in ['ntp', 'jepa']:
    c2 = dict(cfg); c2.update(arm=arm, pred_warmup_steps=3, resume_every=1000, log_every=1)
    a = T.Trainer(c2, tmp / f'cont_{arm}'); a.run(max_steps=8); pa = [p.detach().clone() for p in a.model.parameters()]
    la = [json.loads(l) for l in open(tmp / f'cont_{arm}' / 'train_log.jsonl') if '"main"' in l]
    del a; torch.cuda.empty_cache()
    b = T.Trainer(c2, tmp / f'res_{arm}'); b.run(max_steps=4); del b; torch.cuda.empty_cache()
    b = T.Trainer(c2, tmp / f'res_{arm}'); b.run(max_steps=8); pb = [p.detach().clone() for p in b.model.parameters()]
    lb = [json.loads(l) for l in open(tmp / f'res_{arm}' / 'train_log.jsonl') if '"main"' in l]
    diff = max(float((x - y).abs().max()) for x, y in zip(pa, pb))
    key = 'ntp'
    ldiff = max(abs(x[key] - y[key]) for x, y in zip(la, lb))
    check(f'resume_equals_continuous_{arm}', diff < 1e-4 and ldiff < 1e-3 and len(la) == len(lb) == 8, max_param_diff=diff, max_loss_diff=ldiff, steps=len(lb))
    del b; torch.cuda.empty_cache()
shutil.rmtree(tmp)
(ROOT / 'audit').mkdir(exist_ok=True)
json_dump(R, ROOT / 'audit/tests.json')
print('ALL OK' if all(v['ok'] for v in R.values()) else 'SOME FAILED')
