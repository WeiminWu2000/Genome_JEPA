"""Build every fixed data artifact of the CPT study (CPU only, deterministic).

Outputs in cpt/data/:
  pool.npy               int64 row ids of train windows usable for CPT, in global (seed 2026) order
  pool_manifest.json     counts, filtering, hashes
  heldout_*.npy          disjoint row ids of the validation windows: lm_dev, lm_test, gen_ref, gen_ref2
  gue_<task>_<split>.npz token ids (padded with PAD) + lengths + labels
  drakes_<split>.npz     token ids + lengths + 3 activity labels, chromosome-grouped split
  sources.json           input file hashes
Decontamination: drop a pool window if it shares any exact 64-mer (either strand) with any GUE
or DRAKES dev/test sequence.  This uses sequences only, never labels or model results.
"""
import hashlib, json, os, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'; DATA.mkdir(exist_ok=True)
BPE = Path(os.environ.get('GJ_BPE_DIR', ROOT / 'data/genomeocean-bpe-256-v1'))
TOK = ROOT / 'assets/GenomeOcean-100M-44b24d0/tokenizer.json'
GUE = Path(os.environ.get('GJ_GUE_DIR', ROOT / 'data/gue'))
DRK = ROOT / 'external/drakes/dataset.csv.gz'
TASKS = ['emp_H3', 'emp_H4ac', 'human_tf_0', 'mouse_0']
GLOBAL_SEED = 2026
POOL_CANDIDATES = 2_800_000          # windows examined; ~580M valid tokens before filtering
K = 64
PAD, CLS, SEP = 3, 1, 2
DRAKES_TEST, DRAKES_DEV = {'chr7', 'chr13'}, {'chr19', 'chr21'}   # Gosai/Malinois convention (chrX absent)
LUT = np.full(256, 255, np.uint8)
for i, c in enumerate(b'ACGT'): LUT[c] = i
M1, M2 = np.uint64(0x9E3779B97F4A7C15), np.uint64(0xC2B2AE3D27D4EB4F)


def sha256(p, limit=None):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        while chunk := f.read(1 << 24): h.update(chunk)
    return h.hexdigest()


def kmer_hashes(seq: str):
    """64-bit hashes of all exact 64-mers of an ACGT string (k-mers spanning non-ACGT are skipped)."""
    a = LUT[np.frombuffer(seq.encode(), np.uint8)]
    n = len(a) - K + 1
    if n <= 0: return np.empty(0, np.uint64)
    bad = np.convolve((a == 255).astype(np.int32), np.ones(K, np.int32), 'valid') > 0
    a = np.where(a == 255, 0, a).astype(np.uint64)
    v = np.zeros(len(a) - 31, np.uint64)
    for j in range(32): v = (v << np.uint64(2)) | a[j:j + len(v)]
    h = (v[:n] * M1) ^ (v[32:32 + n] * M2)
    return h[~bad]


COMP = str.maketrans('ACGTN', 'TGCAN')
def rc(s): return s.translate(COMP)[::-1]


def query_hashes(seqs):
    out = [kmer_hashes(s) for s in seqs] + [kmer_hashes(rc(s)) for s in seqs]
    return np.unique(np.concatenate(out))


_tk = _rows = _lens = _Q = None
def _init(q):
    global _tk, _rows, _lens, _Q
    _tk = Tokenizer.from_file(str(TOK))
    _rows = np.memmap(BPE / 'train_windows.uint16.bin', np.uint16, 'r').reshape(-1, 256)
    _lens = np.fromfile(BPE / 'train_windows.lengths.uint16.bin', np.uint16)
    _Q = q


def _scan(ids):
    ids = np.sort(ids)
    toks = [_rows[i, :_lens[i]].tolist() for i in ids]
    dna = [s.replace(' ', '') for s in _tk.decode_batch(toks, skip_special_tokens=True)]
    hit = np.zeros(len(ids), bool); nbases = np.zeros(len(ids), np.int64)
    for j, s in enumerate(dna):
        nbases[j] = len(s)
        h = kmer_hashes(s)
        if len(h):
            pos = np.searchsorted(_Q, h); pos[pos == len(_Q)] = 0
            hit[j] = bool((_Q[pos] == h).any())
    return ids, hit, nbases


def encode(tk, seqs, maxlen=256):
    enc = tk.encode_batch(list(seqs))      # template adds [CLS] ... [SEP]
    L = np.array([len(e.ids) for e in enc]); assert L.max() <= maxlen, L.max()
    x = np.full((len(enc), L.max()), PAD, np.int16)
    for i, e in enumerate(enc): x[i, :len(e.ids)] = e.ids
    assert (x[:, 0] == CLS).all() and (x[np.arange(len(L)), L - 1] == SEP).all()
    return x, L


def main():
    t0 = time.time()
    tk = Tokenizer.from_file(str(TOK))
    sources = {'tokenizer.json': sha256(TOK), 'drakes_dataset.csv.gz': sha256(DRK)}
    for f in ['train_windows.lengths.uint16.bin', 'validation_windows.uint16.bin', 'validation_windows.lengths.uint16.bin']:
        sources[f] = sha256(BPE / f)
    sources['train_windows.uint16.bin'] = 'ea80d13d4a75df7b5d477295c5beb3473cc8dacc6073d38e748024168e06ac67 (recorded in fast_verification.json; not rehashed)'
    # ---------------- downstream data ----------------
    query = []
    gue_stats = {}
    for t in TASKS:
        for s in ('train', 'dev', 'test'):
            p = GUE / f'{t}_{s}.csv'; sources[f'gue/{t}_{s}.csv'] = sha256(p)
            d = pd.read_csv(p)
            x, L = encode(tk, d.sequence)
            np.savez(DATA / f'gue_{t}_{s}.npz', x=x, L=L, y=d.label.values.astype(np.int64))
            gue_stats[f'{t}_{s}'] = dict(n=len(d), max_tokens=int(L.max()), mean_tokens=float(L.mean()), pos_frac=float(d.label.mean()))
            if s != 'train': query += list(d.sequence)
    drk = pd.read_csv(DRK)
    drk = drk[drk.seq.str.fullmatch('[ACGT]+')]
    split = np.where(drk.chrom.isin(DRAKES_TEST), 'test', np.where(drk.chrom.isin(DRAKES_DEV), 'dev', 'train'))
    drk['split'] = split
    # exact duplicate (either strand) sequences across splits: keep in the held-out split only
    key = drk.seq.map(lambda s: min(s, rc(s)))
    held = set(key[drk.split != 'train'])
    dup_train = drk.split.eq('train') & key.isin(held)
    test_keys = set(key[drk.split == 'test'])
    dup_dev = drk.split.eq('dev') & key.isin(test_keys)
    drk_stats = dict(rows=len(drk), removed_train_dups_of_heldout=int(dup_train.sum()), removed_dev_dups_of_test=int(dup_dev.sum()))
    drk = drk[~dup_train & ~dup_dev]
    rng = np.random.default_rng(GLOBAL_SEED)
    for s, cap in (('train', 100_000), ('dev', 20_000), ('test', None)):
        d = drk[drk.split == s]
        drk_stats[f'{s}_available'] = len(d)
        if cap and len(d) > cap: d = d.iloc[np.sort(rng.choice(len(d), cap, replace=False))]
        x, L = encode(tk, d.seq)
        np.savez(DATA / f'drakes_{s}.npz', x=x, L=L, y=d[['hepg2', 'k562', 'sknsh']].values.astype(np.float32), chrom=d.chrom.values.astype(str))
        drk_stats[f'{s}_used'] = len(d); drk_stats[f'{s}_chroms'] = sorted(d.chrom.unique().tolist())
        if s != 'train': query += list(d.seq)
    print('downstream done', time.time() - t0, flush=True)
    Q = query_hashes(query)
    print('query 64-mers', len(Q), flush=True)
    # ---------------- held-out (validation) partitions ----------------
    vL = np.fromfile(BPE / 'validation_windows.lengths.uint16.bin', np.uint16)
    vperm = np.random.default_rng(GLOBAL_SEED + 1).permutation(len(vL))
    parts = dict(lm_dev=vperm[:20000], lm_test=vperm[20000:40000], gen_ref=vperm[40000:45000], gen_ref2=vperm[45000:50000])
    for k, v in parts.items(): np.save(DATA / f'heldout_{k}.npy', np.sort(v))
    # ---------------- CPT pool ----------------
    L = np.fromfile(BPE / 'train_windows.lengths.uint16.bin', np.uint16)
    perm = np.random.default_rng(GLOBAL_SEED).permutation(len(L))[:POOL_CANDIDATES]
    chunks = np.array_split(perm, 280)
    hits = {}
    with Pool(24, initializer=_init, initargs=(Q,)) as pool:
        nb_total = 0
        for i, (ids, hit, nb) in enumerate(pool.imap_unordered(_scan, chunks)):
            for a, b in zip(ids, hit): hits[int(a)] = bool(b)
            nb_total += int(nb.sum())
            if i % 20 == 0: print('scan', i, time.time() - t0, flush=True)
    flag = np.array([hits[int(i)] for i in perm])
    keep = perm[~flag]
    np.save(DATA / 'pool.npy', keep)
    man = dict(
        source=str(BPE), global_seed=GLOBAL_SEED, candidates=int(len(perm)),
        decontam=dict(rule=f'drop window sharing any exact {K}-mer (either strand) with GUE dev/test or DRAKES dev/test sequences',
                      query_sequences=len(query), query_kmers=int(len(Q)), flagged=int(flag.sum()), flagged_frac=float(flag.mean()),
                      flagged_valid_tokens=int(L[perm[flag]].sum())),
        pool_windows=int(len(keep)), pool_valid_tokens=int(L[keep].sum()), pool_dna_bases_scanned_all_candidates=nb_total,
        pool_sha256=sha256(DATA / 'pool.npy'),
        train_totals=dict(windows=int(len(L)), valid_tokens=int(L.astype(np.int64).sum()), mean_len=float(L.mean()), padding_frac=float(1 - L.astype(np.int64).sum() / (256 * len(L)))),
        heldout={k: dict(windows=len(v), valid_tokens=int(vL[v].sum())) for k, v in parts.items()},
        gue=gue_stats, drakes=drk_stats, elapsed=time.time() - t0)
    json.dump(man, open(DATA / 'pool_manifest.json', 'w'), indent=1)
    json.dump(sources, open(DATA / 'sources.json', 'w'), indent=1)
    print(json.dumps(man, indent=1))


if __name__ == '__main__':
    main()
