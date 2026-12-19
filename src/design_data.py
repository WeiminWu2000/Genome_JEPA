"""Round 2 data: disjoint reward/oracle halves of the DRAKES train chromosomes, plus dev/test arrays.

Writes data/design_{R,O,dev,test}.npz with
  s  uint8  (n, 200)  bases as 0..3 (A,C,G,T)
  y  float32(n, 3)    log2FC in HepG2, K562, SK-N-SH
and, for R only, x/L = GenomeOcean BPE token ids ([CLS] ... [SEP], PAD-filled) for domain adaptation.
Also data/design_R_64mers.npy, the sorted 64-mer hashes of R (both strands) for the memorization check.

Splits follow PROTOCOL_DESIGN.md: chr7+chr13 test, chr19+chr21 dev, the rest split in half by rng(3026)
into R (reward model + generator domain adaptation) and O (evaluation oracles).  Labels never reach a generator.
"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from tokenizers import Tokenizer
sys.path.insert(0, str(Path(__file__).parent))
from prepare import DRK, TOK, DATA, encode, rc, kmer_hashes, DRAKES_TEST, DRAKES_DEV, sha256

SPLIT_SEED = 3026
LUT = np.full(256, 255, np.uint8)
for i, c in enumerate(b'ACGT'): LUT[c] = i


def codes(seqs):
    a = np.frombuffer(''.join(seqs).encode(), np.uint8)
    return LUT[a].reshape(len(seqs), -1)


def main():
    t0 = time.time()
    drk = pd.read_csv(DRK)
    drk = drk[drk.seq.str.fullmatch('[ACGT]+') & drk.seq.str.len().eq(200)]
    drk['split'] = np.where(drk.chrom.isin(DRAKES_TEST), 'test', np.where(drk.chrom.isin(DRAKES_DEV), 'dev', 'train'))
    # same cross-split de-duplication rule as round 1 (either strand), keeping the held-out copy
    key = drk.seq.map(lambda s: min(s, rc(s)))
    held = set(key[drk.split != 'train']); test_keys = set(key[drk.split == 'test'])
    drk = drk[~(drk.split.eq('train') & key.isin(held)) & ~(drk.split.eq('dev') & key.isin(test_keys))]
    stats = dict(source=str(DRK), sha256=sha256(DRK), split_seed=SPLIT_SEED, rows=len(drk))

    tr = drk[drk.split == 'train'].reset_index(drop=True)
    perm = np.random.default_rng(SPLIT_SEED).permutation(len(tr))
    half = len(perm) // 2
    parts = {'R': tr.iloc[np.sort(perm[:half])], 'O': tr.iloc[np.sort(perm[half:])],
             'dev': drk[drk.split == 'dev'], 'test': drk[drk.split == 'test']}
    # R and O must share no sequence, on either strand
    kr, ko = set(key.loc[parts['R'].index]), set(key.loc[parts['O'].index])
    stats['R_O_shared_sequences'] = len(kr & ko)
    assert not (kr & ko)

    tk = Tokenizer.from_file(str(TOK))
    for name, d in parts.items():
        out = dict(s=codes(list(d.seq)), y=d[['hepg2', 'k562', 'sknsh']].values.astype(np.float32))
        if name == 'R':
            out['x'], out['L'] = encode(tk, d.seq)
        np.savez(DATA / f'design_{name}.npz', **out)
        stats[name] = dict(n=len(d), chroms=sorted(d.chrom.unique().tolist()),
                           hepg2_mean=float(d.hepg2.mean()), hepg2_sd=float(d.hepg2.std()))
        print(name, len(d), time.time() - t0, flush=True)

    h = np.unique(np.concatenate([kmer_hashes(s) for s in parts['R'].seq] + [kmer_hashes(rc(s)) for s in parts['R'].seq]))
    np.save(DATA / 'design_R_64mers.npy', h)
    stats['R_64mer_hashes'] = int(h.size)
    json.dump(stats, open(DATA / 'design_manifest.json', 'w'), indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == '__main__':
    main()
