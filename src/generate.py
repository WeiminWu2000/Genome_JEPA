"""Unconditional AR sampling with exact base-pair length by prefix cropping.

Protocol (fixed before any generation result was seen):
  prompt [CLS]; ancestral sampling, temperature 1.0, no top-k/top-p; special tokens [UNK],[CLS],[PAD],[MASK] are
  disallowed throughout and [SEP] (end of sequence) is disallowed until the sequence holds >= target_bp bases;
  sampling stops for a row once it reaches target_bp, and the decoded string is cropped to exactly target_bp.
  The cropped prefix is an exact sample of the model's prefix distribution conditioned on no special token being
  emitted before target_bp; it is not exact conditional sampling on total length. Per row we record the
  log-probability mass removed by the special-token mask (log P(no special token before target_bp)).
  'N' is allowed (model distribution) and counted as an invalid output.

python src/generate.py --model A|<ckpt> --encoder online --n 1000 --seed 0 --target_bp 1000 --out <file.jsonl.gz>
"""
import argparse, gzip, json, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).parent))
from common import *
from tokenizers import Tokenizer


@torch.no_grad()
def sample(model, n, seed, target_bp, bs=250, max_tokens=600, temperature=1.0):
    tk = Tokenizer.from_file(str(BASE / 'tokenizer.json'))
    vocab = tk.get_vocab(); inv = {i: t for t, i in vocab.items()}
    blen = torch.tensor([0 if inv[i].startswith('[') else len(inv[i]) for i in range(len(inv))], device='cuda')
    special = torch.tensor([inv[i].startswith('[') for i in range(len(inv))], device='cuda')
    g = torch.Generator(device='cuda').manual_seed(seed)
    out = []; t0 = time.time(); total_tokens = 0
    for b0 in range(0, n, bs):
        m = min(bs, n - b0)
        ids = torch.full((m, 1), CLS, device='cuda'); bases = torch.zeros(m, dtype=torch.long, device='cuda')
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
            nxt = torch.where(done, torch.full_like(nxt, PAD), nxt)
            ntok += (~done).long(); bases += torch.where(done, torch.zeros_like(bases), blen[nxt])
            # One GPU->CPU sync per step, not one per live sequence. `int(nxt[i])` inside a
            # per-sequence loop synchronised m times per token; .tolist() does it once and
            # yields the same values. Verified bit-identical at bs 500/1500/3000/6000
            # (tools/bench_sampler.py), and 1.78x faster end to end at bs=3000.
            nxt_l = nxt.tolist(); live_l = (~done).tolist()
            for i in range(m):
                if live_l[i]: seqs[i].append(nxt_l[i])
            done |= bases >= target_bp
            cur = nxt[:, None]
            if bool(done.all()): break
        total_tokens += int(ntok.sum())
        for i in range(m):
            s = ''.join(inv[t] for t in seqs[i])
            out.append(dict(i=b0 + i, raw_bp=len(s), tokens=len(seqs[i]), seq=s[:target_bp], reached=bool(done[i]),
                            log_p_no_special=float(removed[i]), valid=set(s[:target_bp]) <= set('ACGT')))
    return out, dict(seconds=time.time() - t0, sampled_tokens=total_tokens)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True); ap.add_argument('--encoder', default='online')
    ap.add_argument('--n', type=int, default=1000); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--target_bp', type=int, default=1000); ap.add_argument('--out', required=True)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    model = load_eval_model(a.model, 'cuda', a.encoder)
    rows, cost = sample(model, a.n, a.seed, a.target_bp)
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out, 'wt') as f:
        for r in rows: f.write(json.dumps(r) + '\n')
    meta = dict(model=a.model, encoder=a.encoder, n=a.n, seed=a.seed, target_bp=a.target_bp, temperature=1.0, **cost,
                length_success=float(np.mean([r['reached'] and len(r['seq']) == a.target_bp for r in rows])),
                valid_frac=float(np.mean([r['valid'] for r in rows])), mean_tokens=float(np.mean([r['tokens'] for r in rows])),
                mean_raw_bp=float(np.mean([r['raw_bp'] for r in rows])),
                mean_p_no_special=float(np.mean(np.exp([r['log_p_no_special'] for r in rows]))))
    json_dump(meta, out.with_suffix('').with_suffix('.meta.json'))
    print(json.dumps(meta))


if __name__ == '__main__':
    main()
