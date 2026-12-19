"""Extension pool for the compute-matched NTP run: candidates 2.8M..6.8M of the same global permutation, same
64-mer decontamination.  Appended (seed-permuted) after the main pool, so earlier batches are unchanged."""
import json, sys, time
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, 'src')
import prepare as P
from tokenizers import Tokenizer
import pandas as pd

def main():
    t0 = time.time()
    query = []
    for t in P.TASKS:
        for s in ('dev', 'test'): query += list(pd.read_csv(P.GUE / f'{t}_{s}.csv').sequence)
    from pathlib import Path
    tk = Tokenizer.from_file(str(P.TOK))
    for s in ('dev', 'test'):
        d = np.load(P.DATA / f'drakes_{s}.npz'); x, L = d['x'], d['L']
        toks = [x[i, :L[i]].tolist() for i in range(len(L))]
        query += [q.replace(' ', '') for q in tk.decode_batch(toks, skip_special_tokens=True)]
    Q = P.query_hashes(query)
    L = np.fromfile(P.BPE / 'train_windows.lengths.uint16.bin', np.uint16)
    perm = np.random.default_rng(P.GLOBAL_SEED).permutation(len(L))[P.POOL_CANDIDATES:P.POOL_CANDIDATES + 4_000_000]
    hits = {}
    with Pool(24, initializer=P._init, initargs=(Q,)) as pool:
        for ids, hit, nb in pool.imap_unordered(P._scan, np.array_split(perm, 400)):
            for a, b in zip(ids, hit): hits[int(a)] = bool(b)
    flag = np.array([hits[int(i)] for i in perm]); keep = perm[~flag]
    np.save(P.DATA / 'pool_ext.npy', keep)
    man = dict(candidates_range=[P.POOL_CANDIDATES, P.POOL_CANDIDATES + 4_000_000], query_sequences=len(query), query_kmers=int(len(Q)),
               flagged=int(flag.sum()), flagged_frac=float(flag.mean()), windows=int(len(keep)), valid_tokens=int(L[keep].astype(np.int64).sum()),
               sha256=P.sha256(P.DATA / 'pool_ext.npy'), elapsed=time.time() - t0)
    json.dump(man, open(P.DATA / 'pool_ext_manifest.json', 'w'), indent=1); print(man)

if __name__ == '__main__':
    main()
