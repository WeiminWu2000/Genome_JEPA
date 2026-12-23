"""Benchmark the sampler and verify an optimisation is bit-identical.

The inner loop does `int(nxt[i])` per sequence per token -- one GPU->CPU sync each,
so ~m syncs per step instead of 1.  Replacing it with a single .tolist() per step is
mathematically identical (same tensor, same values) but should be far faster.
"""
import sys, time, json, argparse, torch
sys.path.insert(0, '/scratch/vqc8153/genome_jepa/cpt/src')
from common import ROOT
import generate as G
from generate import sample
from tokenizers import Tokenizer


def sample_fast(model, n, seed, target_bp, bs=250, max_tokens=600, temperature=1.0):
    tk = Tokenizer.from_file(str(G.BASE / 'tokenizer.json'))
    vocab = tk.get_vocab(); inv = {i: t for t, i in vocab.items()}
    blen = torch.tensor([0 if inv[i].startswith('[') else len(inv[i]) for i in range(len(inv))], device='cuda')
    special = torch.tensor([inv[i].startswith('[') for i in range(len(inv))], device='cuda')
    g = torch.Generator(device='cuda').manual_seed(seed)
    out = []; t0 = time.time(); total_tokens = 0
    for b0 in range(0, n, bs):
        m = min(bs, n - b0)
        ids = torch.full((m, 1), G.CLS, device='cuda'); bases = torch.zeros(m, dtype=torch.long, device='cuda')
        done = torch.zeros(m, dtype=torch.bool, device='cuda'); removed = torch.zeros(m, dtype=torch.float64, device='cuda')
        ntok = torch.zeros(m, dtype=torch.long, device='cuda')
        seqs = [[] for _ in range(m)]
        past = None; cur = ids
        for step in range(max_tokens):
            o = model(input_ids=cur, past_key_values=past, use_cache=True)
            past = o.past_key_values
            logp = torch.log_softmax(o.logits[:, -1].float() / temperature, -1)
            p_special = logp[:, special].exp().sum(-1).clamp(max=1 - 1e-12)
            removed += torch.where(done, torch.zeros_like(removed), torch.log1p(-p_special.double()))
            logp = logp.masked_fill(special[None], -float('inf'))
            nxt = torch.multinomial(logp.exp(), 1, generator=g).squeeze(1)
            nxt = torch.where(done, torch.full_like(nxt, G.PAD), nxt)
            ntok += (~done).long(); bases += torch.where(done, torch.zeros_like(bases), blen[nxt])
            # --- only change: one sync per step instead of one per live sequence ---
            live = (~done)
            nxt_l = nxt.tolist(); live_l = live.tolist()
            for i in range(m):
                if live_l[i]: seqs[i].append(nxt_l[i])
            # ----------------------------------------------------------------------
            done |= bases >= target_bp
            cur = nxt[:, None]
            if bool(done.all()): break
        total_tokens += int(ntok.sum())
        for i in range(m):
            s = ''.join(inv[t] for t in seqs[i])
            out.append(dict(i=b0 + i, raw_bp=len(s), tokens=len(seqs[i]), seq=s[:target_bp], reached=bool(done[i]),
                            log_p_no_special=float(removed[i]), valid=set(s[:target_bp]) <= set('ACGT')))
    return out, dict(seconds=time.time() - t0, sampled_tokens=total_tokens)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True); ap.add_argument('--n', type=int, default=2000)
    ap.add_argument('--bs', type=int, nargs='+', default=[500])
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    from common import load_base
    model = load_base(torch.float32, 'cuda')
    model.load_state_dict(torch.load(a.model, map_location='cuda', weights_only=True))
    model.eval().requires_grad_(False)
    res = {}
    for bs in a.bs:
        r0, c0 = sample(model, a.n, 7, 200, bs=bs, max_tokens=160)
        r1, c1 = sample_fast(model, a.n, 7, 200, bs=bs, max_tokens=160)
        same = all(x['seq'] == y['seq'] and x['tokens'] == y['tokens'] for x, y in zip(r0, r1))
        res[bs] = dict(orig_s=c0['seconds'], fast_s=c1['seconds'],
                       speedup=c0['seconds'] / c1['seconds'], identical=same)
        print(f"  bs={bs:5d}  orig {c0['seconds']:7.1f}s  fast {c1['seconds']:7.1f}s  "
              f"speedup {c0['seconds']/c1['seconds']:5.2f}x  bit-identical={same}", flush=True)
    print(json.dumps(res))
