"""Round 2 evaluation: score the designed sets with the two held-out oracles and the diagnostic metrics.

The oracles live only here, never inside src/design.py, so nothing in the design loop could be tuned on them.

    python src/design_metrics.py --runs runs_design/* --out results/design/metrics.json

Per design run and per round: reward / oracle1 / oracle2 activity, the reward-minus-oracle gap (reward hacking),
diversity, 6-mer JSD to the natural test-chromosome sequences, bits per base under A, and memorization against
split R and against the CPT pool.  Natural test sequences give the reference scale.
"""
import argparse, glob, gzip, json, math, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT, DATA, SEP, MASK, valid_mask, load_base, json_dump
from prepare import kmer_hashes
from gen_metrics import (kmer_spectrum, kmer_ids, enc, jsd, kmer_sets, pairwise_jaccard, jaccard_nn,
                         longest_hit_frac, train_index, LUT)
from reward import RewardCNN, OracleCNN, predict_cnn, ridge_predict, pearson
import torch.nn.functional as F

BP = 200


def codes(seqs):
    return torch.as_tensor(LUT[np.frombuffer(''.join(seqs).encode(), np.uint8)].reshape(len(seqs), -1).copy())


def load_scorers():
    rw = RewardCNN().cuda(); rw.load_state_dict(torch.load(ROOT / 'models/reward.pt', weights_only=True)['state']); rw.eval()
    o1 = OracleCNN().cuda(); o1.load_state_dict(torch.load(ROOT / 'models/oracle1.pt', weights_only=True)['state']); o1.eval()
    o2 = torch.load(ROOT / 'models/oracle2.pt', weights_only=True)
    def f(seqs):
        s = codes(seqs)
        return dict(reward=predict_cnn(rw, s), oracle1=predict_cnn(o1, s), oracle2=ridge_predict(o2, s))
    return f


@torch.no_grad()
def bits_per_base(model, seqs, tk, bs=256):
    """bits per base under the fixed reference model A, same definition as round 1 (DNA tokens, [SEP] excluded)"""
    from design import encode_seqs
    x, L = encode_seqs(tk, seqs)
    nll_dna = 0.0; bases = 0
    bl = torch.zeros(4096, device='cuda')
    vocab = tk.get_vocab()
    for t, i in vocab.items(): bl[i] = 0 if t.startswith('[') else len(t)
    for i in range(0, len(L), bs):
        ids = x[i:i + bs].cuda(); Lb = L[i:i + bs].cuda(); T = ids.shape[1]
        with torch.autocast('cuda', torch.bfloat16):
            logits = model(input_ids=ids, use_cache=False).logits
        nll = F.cross_entropy(logits[:, :-1].float().transpose(1, 2), ids[:, 1:], reduction='none')
        tgt = ids[:, 1:]; v = valid_mask(Lb - 1, T - 1, 'cuda'); dna = v & (tgt > MASK)
        nll_dna += float(nll[dna].sum()); bases += int(bl[tgt[dna]].sum())
    return nll_dna / math.log(2) / bases


def set_stats(seqs, sc, ref_spec, ref_sets, idxR, idxP, seed=0):
    o1 = sc['oracle1']
    top = np.sort(o1)[::-1][:1000]
    out = dict(n=len(seqs),
               reward_mean=float(sc['reward'].mean()), reward_median=float(np.median(sc['reward'])),
               oracle1_mean=float(o1.mean()), oracle1_median=float(np.median(o1)),
               oracle1_top1000_median=float(np.median(top)), oracle1_p90=float(np.quantile(o1, 0.9)),
               oracle2_mean=float(sc['oracle2'].mean()), oracle2_median=float(np.median(sc['oracle2'])),
               reward_minus_oracle1=float(sc['reward'].mean() - o1.mean()),
               reward_oracle1_pearson=pearson(sc['reward'], o1))
    spec = {k: kmer_spectrum(seqs, k) for k in (1, 3, 6)}
    for k in (1, 3, 6): out[f'jsd_k{k}'] = jsd(spec[k], ref_spec[k])
    a = np.frombuffer(''.join(seqs).encode(), np.uint8).reshape(len(seqs), -1)
    out['gc_mean'] = float(np.isin(LUT[a], [1, 2]).mean())
    out['exact_duplicate_frac'] = 1 - len(set(seqs)) / len(seqs)
    allk = np.concatenate([kmer_ids(enc(s), 8) for s in seqs])       # same definition as round 1
    out['distinct_8mer_frac'] = float(len(np.unique(allk)) / len(allk))
    sub = seqs[:5000]                                                 # diversity on a fixed 5k prefix (cost)
    S = kmer_sets(sub)
    out['pairwise_jaccard8_mean'] = float(pairwise_jaccard(S, seed=seed))
    nn_self = jaccard_nn(S, S, same=True)
    out['intra_nn_jaccard8_mean'] = float(nn_self.mean()); out['intra_near_dup_frac(J>0.5)'] = float((nn_self > 0.5).mean())
    out['nn_ref_jaccard8_mean'] = float(jaccard_nn(S, ref_sets).mean())
    h, fr = longest_hit_frac(seqs, idxR, keep_mod=1)
    out['memorize_R_ge100bp_frac'] = float(h.mean()); out['R_64mer_hit_frac'] = float(fr.mean())
    h, fr = longest_hit_frac(seqs, idxP, keep_mod=4)
    out['memorize_pool_ge100bp_frac'] = float(h.mean()); out['pool_64mer_hit_frac'] = float(fr.mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--ref_n', type=int, default=5000)
    ap.add_argument('--rounds', nargs='*', type=int, default=None)
    # D-31: evaluate at most this many valid sequences a round, so pools of different
    # sizes stay comparable on the size-dependent diagnostics. 0 = all (default; the
    # path every published number was produced by, unchanged).
    ap.add_argument('--max_n', type=int, default=0)
    a = ap.parse_args(); t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    score = load_scorers()
    from tokenizers import Tokenizer
    from common import BASE
    tk = Tokenizer.from_file(str(BASE / 'tokenizer.json'))
    A = load_base(torch.float32, 'cuda'); A.eval().requires_grad_(False)

    # natural reference: test-chromosome sequences (never used to fit anything in round 2 except reporting)
    T = np.load(DATA / 'design_test.npz')
    inv = np.array(list('ACGT'))
    nat = [''.join(inv[r]) for r in T['s']]
    rng = np.random.default_rng(11)
    ref = [nat[i] for i in rng.choice(len(nat), a.ref_n, replace=False)]
    ref_spec = {k: kmer_spectrum(ref, k) for k in (1, 3, 6)}; ref_sets = kmer_sets(ref)
    idxR = np.load(DATA / 'design_R_64mers.npy'); idxP = train_index()
    sc_nat = score(nat)
    R = dict(natural_test=dict(n=len(nat),
                               oracle1_median=float(np.median(sc_nat['oracle1'])),
                               oracle1_top10pct_median=float(np.median(np.sort(sc_nat['oracle1'])[::-1][:len(nat) // 10])),
                               oracle1_max=float(sc_nat['oracle1'].max()),
                               oracle2_median=float(np.median(sc_nat['oracle2'])),
                               reward_median=float(np.median(sc_nat['reward'])),
                               label_median=float(np.median(T['y'][:, 0])),
                               label_top10pct_median=float(np.median(np.sort(T['y'][:, 0])[::-1][:len(nat) // 10])),
                               bits_per_base_A=bits_per_base(A, ref, tk)), runs={})
    print('natural', json.dumps(R['natural_test']), flush=True)

    for d in sorted(sum([glob.glob(x) for x in a.runs], [])):
        d = Path(d); cfg = json.load(open(d / 'config.json')); rec = dict(arm=cfg['arm'], seed=cfg['seed'], rounds={})
        for gf in sorted(d.glob('gen_r*.jsonl.gz')):
            r = int(gf.stem.split('.')[0][5:])
            if a.rounds is not None and r not in a.rounds: continue
            with gzip.open(gf, 'rt') as f: rows = [json.loads(l) for l in f]
            ok = [x['seq'] for x in rows if x.get('valid') and len(x['seq']) == BP]
            if not ok: continue
            # valid_frac is a property of the round, not of the scoring subsample, so it is
            # computed before --max_n truncates. screen_judge had this the wrong way round
            # until 2026-12-22; do not reintroduce it here.
            vfrac = len(ok) / len(rows)
            if a.max_n: ok = ok[:a.max_n]
            st = set_stats(ok, score(ok), ref_spec, ref_sets, idxR, idxP, seed=cfg['seed'])
            st['valid_frac'] = vfrac
            st['bits_per_base_A'] = bits_per_base(A, ok[:2000], tk)
            rec['rounds'][r] = st
            print(d.name, 'round', r, json.dumps({k: round(v, 4) for k, v in st.items() if isinstance(v, float)}), flush=True)
        R['runs'][d.name] = rec
        json_dump(R, a.out)
    R['seconds'] = time.time() - t0
    json_dump(R, a.out)


if __name__ == '__main__':
    main()
