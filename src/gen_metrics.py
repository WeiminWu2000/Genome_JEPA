"""Statistics of generated sequence sets against fixed held-out references and the CPT training data.

python src/gen_metrics.py --sets name=path.jsonl.gz ... --out results/generation/metrics.json [--lengths 200 1000]
Reference: 'gen_ref' held-out validation windows (DNABERT-2 dev records, never trained on).  'gen_ref2' (disjoint)
gives a natural-vs-natural noise floor at the same sample size.  Memorisation: exact >=100 bp matches against the
CPT pool windows actually consumed (first 500M tokens of seed-0 order) are detected with a 64-mer index subsampled
by hash (keep 1/4); a shared 100 bp substring contains 37 64-mers so detection probability > 0.9999.
"""
import argparse, gzip, json, sys, zlib
from pathlib import Path
import numpy as np
from scipy import sparse
sys.path.insert(0, str(Path(__file__).parent))
from common import *
from prepare import kmer_hashes
from tokenizers import Tokenizer

LUT = np.full(256, 255, np.uint8)
for i, c in enumerate(b'ACGT'): LUT[c] = i


def enc(s): return LUT[np.frombuffer(s.encode(), np.uint8)]


def kmer_ids(a, k):
    a = a.astype(np.int64)
    v = np.zeros(len(a) - k + 1, np.int64)
    for j in range(k): v = v * 4 + np.where(a[j:j + len(v)] == 255, 0, a[j:j + len(v)])
    bad = np.convolve((a == 255).astype(np.int32), np.ones(k, np.int32), 'valid') > 0
    return v[~bad]


def kmer_spectrum(seqs, k):
    c = np.zeros(4 ** k)
    for s in seqs: np.add.at(c, kmer_ids(enc(s), k), 1)
    return c / c.sum()


def jsd(p, q):
    m = (p + q) / 2
    def kl(a, b):
        z = a > 0; return float((a[z] * np.log2(a[z] / b[z])).sum())
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def gc(s): a = enc(s); return float(np.isin(a, [1, 2]).mean())


def w1(x, y):
    x, y = np.sort(x), np.sort(y); qs = np.linspace(0, 1, 1001)
    return float(np.abs(np.quantile(x, qs) - np.quantile(y, qs)).mean())


def low_complexity(s, w=64, thr=3.0):
    """fraction of non-overlapping 64-bp windows whose 3-mer Shannon entropy is < thr bits (max 6)."""
    a = enc(s); fr = []
    for i in range(0, len(a) - w + 1, w):
        ids = kmer_ids(a[i:i + w], 3); c = np.bincount(ids, minlength=64); p = c[c > 0] / c.sum()
        fr.append(-(p * np.log2(p)).sum() < thr)
    return float(np.mean(fr))


def longest_homopolymer(s):
    best = cur = 1
    for i in range(1, len(s)):
        cur = cur + 1 if s[i] == s[i - 1] else 1; best = max(best, cur)
    return best


def tandem_frac(s, min_len=20):
    """fraction of bases inside exact tandem repeats of period 1..6 spanning >= min_len bp."""
    n = len(s); cov = np.zeros(n, bool)
    for p in range(1, 7):
        run = 0
        for i in range(p, n):
            run = run + 1 if s[i] == s[i - p] else 0
            if run + p >= min_len: cov[i - run - p + 1:i + 1] = True
    return float(cov.mean())


def kmer_sets(seqs, k=8):
    rows, cols = [], []
    for i, s in enumerate(seqs):
        u = np.unique(kmer_ids(enc(s), k)); rows.append(np.full(len(u), i)); cols.append(u)
    M = sparse.csr_matrix((np.ones(sum(len(c) for c in cols), np.float32), (np.concatenate(rows), np.concatenate(cols))), shape=(len(seqs), 4 ** k))
    return M


def jaccard_nn(A, B, same=False, chunk=500):
    na = np.asarray(A.sum(1)).ravel(); nb = np.asarray(B.sum(1)).ravel(); out = np.zeros(A.shape[0])
    for i in range(0, A.shape[0], chunk):
        inter = (A[i:i + chunk] @ B.T).toarray()
        J = inter / (na[i:i + chunk, None] + nb[None] - inter)
        if same: J[np.arange(J.shape[0]), np.arange(i, i + J.shape[0])] = -1
        out[i:i + chunk] = J.max(1)
    return out


def pairwise_jaccard(A, n_pairs=5000, seed=0):
    rng = np.random.default_rng(seed); n = A.shape[0]
    i = rng.integers(0, n, n_pairs); j = rng.integers(0, n, n_pairs); keep = i != j; i, j = i[keep], j[keep]
    inter = np.asarray(A[i].multiply(A[j]).sum(1)).ravel(); na = np.asarray(A.sum(1)).ravel()
    return float(np.mean(inter / (na[i] + na[j] - inter)))


def decode_rows(split, rows, maxbp):
    tk = Tokenizer.from_file(str(BASE / 'tokenizer.json')); W = Windows(split)
    toks = [W.x[r, :W.L[r]].tolist() for r in rows]
    return [s.replace(' ', '')[:maxbp] for s in tk.decode_batch(toks, skip_special_tokens=True)]


def train_index(n_tokens=500_000_000, keep_mod=4):
    path = DATA / f'train64_index_mod{keep_mod}.npy'
    if path.exists(): return np.load(path)
    pool = np.load(DATA / 'pool.npy'); L = Windows('train').L
    order = np.random.default_rng(10_000).permutation(len(pool)); rows = pool[order]
    cum = np.cumsum(L[rows]); rows = rows[:int(np.searchsorted(cum, n_tokens)) + 1]
    hs = []
    for i in range(0, len(rows), 50_000):
        for s in decode_rows('train', np.sort(rows[i:i + 50_000]), 10 ** 6):
            h = kmer_hashes(s); hs.append(h[h % np.uint64(keep_mod) == 0])
        print('index', i, len(rows), flush=True)
    idx = np.unique(np.concatenate(hs)); np.save(path, idx); return idx


def longest_hit_frac(seqs, idx, keep_mod=4):
    """per sequence: whether any exact 100-bp-or-longer match to the training index is detected (approx), and
    fraction of its (sampled) 64-mers found in the training index."""
    hit100, frac = [], []
    for s in seqs:
        h = kmer_hashes(s); pos = np.arange(len(h)); sel = h % np.uint64(keep_mod) == 0
        hh, pp = h[sel], pos[sel]
        q = np.searchsorted(idx, hh); q[q == len(idx)] = 0; found = idx[q] == hh
        frac.append(float(found.mean()) if len(found) else 0.0)
        fp = np.sort(pp[found])
        # a >=100 bp exact match covers >= 37 consecutive 64-mer starts; require found sampled starts spanning >= 36
        ok = False
        if len(fp) >= 2:
            # group consecutive found positions with gaps <= 8 (sampling 1/4 => expected gap 4)
            start = fp[0]
            for a, b in zip(fp[:-1], fp[1:]):
                if b - a > 12: start = b
                if b - start >= 36: ok = True; break
        hit100.append(ok)
    return np.array(hit100), np.array(frac)


def set_metrics(seqs, ref, ref_sets, train_sets, idx, ref_spec, seed=0):
    M = kmer_sets(seqs)
    out = dict(n=len(seqs))
    for k in (1, 2, 3, 4, 5, 6):
        out[f'jsd_k{k}'] = jsd(kmer_spectrum(seqs, k), ref_spec[k])
    g = np.array([gc(s) for s in seqs]); gr = np.array([gc(s) for s in ref])
    out.update(gc_mean=float(g.mean()), gc_sd=float(g.std()), gc_w1=w1(g, gr))
    out['low_complexity_frac'] = float(np.mean([low_complexity(s) for s in seqs]))
    hp = np.array([longest_homopolymer(s) for s in seqs]); out['homopolymer_ge10_frac'] = float((hp >= 10).mean()); out['longest_homopolymer_mean'] = float(hp.mean())
    out['tandem_repeat_base_frac'] = float(np.mean([tandem_frac(s) for s in seqs]))
    out['zlib_ratio'] = float(np.mean([len(zlib.compress(s.encode(), 9)) / len(s) for s in seqs]))
    out['exact_duplicate_frac'] = 1 - len(set(seqs)) / len(seqs)
    nn_self = jaccard_nn(M, M, same=True)
    out['intra_nn_jaccard8_mean'] = float(nn_self.mean()); out['intra_near_dup_frac(J>0.5)'] = float((nn_self > 0.5).mean())
    out['pairwise_jaccard8_mean'] = pairwise_jaccard(M, seed=seed)
    allk = np.concatenate([kmer_ids(enc(s), 8) for s in seqs]); out['distinct_8mer_frac'] = len(np.unique(allk)) / len(allk)
    nr = jaccard_nn(M, ref_sets); out['nn_ref_jaccard8_mean'] = float(nr.mean())
    nt = jaccard_nn(M, train_sets); out['nn_train_sample_jaccard8_mean'] = float(nt.mean()); out['nn_train_sample_jaccard8_max'] = float(nt.max())
    if idx is not None:
        h100, fr = longest_hit_frac(seqs, idx)
        out['train_exact_ge100bp_frac'] = float(h100.mean()); out['train_64mer_hit_frac_mean'] = float(fr.mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sets', nargs='+', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--lengths', nargs='+', type=int, default=[200, 1000]); ap.add_argument('--no_index', action='store_true')
    a = ap.parse_args()
    ref_all = decode_rows('validation', np.load(DATA / 'heldout_gen_ref.npy'), 1000)
    ref2_all = decode_rows('validation', np.load(DATA / 'heldout_gen_ref2.npy'), 1000)
    ref_all = [s for s in ref_all if len(s) == 1000 and set(s) <= set('ACGT')]; ref2_all = [s for s in ref2_all if len(s) == 1000 and set(s) <= set('ACGT')]
    pool = np.load(DATA / 'pool.npy'); tr_sample = decode_rows('train', np.sort(np.random.default_rng(7).choice(pool, 20000, replace=False)), 1000)
    idx = None if a.no_index else train_index()
    sets = {}
    for kv in a.sets:
        name, path = kv.split('=', 1)
        with gzip.open(path, 'rt') as f: rows = [json.loads(l) for l in f]
        sets[name] = rows
    R = {}
    for Lbp in a.lengths:
        ref = [s[:Lbp] for s in ref_all]; ref_spec = {k: kmer_spectrum(ref, k) for k in range(1, 7)}
        ref_sets = kmer_sets(ref); tr_sets = kmer_sets([s[:Lbp] for s in tr_sample])
        for name, rows in list(sets.items()) + [(f'natural_ref2_draw{d}', None) for d in range(3)]:
            if rows is None:
                d = int(name[-1]); rng = np.random.default_rng(100 + d)
                seqs = [ref2_all[i][:Lbp] for i in rng.choice(len(ref2_all), 1000, replace=False)]; meta = {}
            else:
                seqs = [r['seq'][:Lbp] for r in rows if r['valid'] and len(r['seq']) >= Lbp]
                meta = dict(valid_frac=float(np.mean([r['valid'] for r in rows])), mean_tokens=float(np.mean([r['tokens'] for r in rows])),
                            mean_p_no_special=float(np.mean(np.exp([r['log_p_no_special'] for r in rows]))))
            R[f'{name}@{Lbp}'] = dict(**meta, **set_metrics(seqs, ref, ref_sets, tr_sets, idx, ref_spec))
            print(name, Lbp, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in R[f'{name}@{Lbp}'].items()}), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); json_dump(R, a.out)


if __name__ == '__main__':
    main()
