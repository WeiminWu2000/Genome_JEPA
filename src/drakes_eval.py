"""Round 2 primary evaluation: the four DRAKES table metrics, using the authors' published evaluation assets.

  Pred-Activity (median)  median HepG2 prediction of reward_oracle_eval.ckpt (gReLU EnformerPretrainedModel)
  ATAC-Acc (%)            share with sigmoid(binary_atac_cell_lines.ckpt)[:, 1] > 0.5   (column 1 = HepG2)
  3-mer Corr              Pearson of 3-mer counts vs high-activity natural sequences (99th / 99.9th pct)
  JASPAR Corr             Spearman of per-motif FIMO hit counts vs the top-0.1% natural sequences
  App-Log-Lik             median per-sequence log-likelihood under the arm's own domain-adapted generator

Neither checkpoint is unpickled: both load with weights_only=True and the architecture is rebuilt locally, so no
code from the download is executed.  Definitions follow DRAKES' `drakes_dna/oracle.py` and `eval.ipynb`.

    PYTHONPATH=external/pylibs python src/drakes_eval.py --runs 'runs_design/d_*' --out results/design/drakes_metrics.json
"""
import argparse, glob, gzip, json, sys, tempfile, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT, DATA, BASE, load_base, json_dump

BP, INV = 200, np.array(list('ACGT'))
ORACLE = ROOT / 'external/drakes_models/reward_oracle_eval.ckpt'
ATAC = ROOT / 'external/drakes_models/binary_atac_cell_lines.ckpt'


def build_enformer(n_tasks, n_transformers):
    from grelu.model.models import EnformerModel, BaseModel
    from grelu.model.heads import ConvHead
    m = EnformerModel(crop_len=0, n_tasks=5313, channels=1536, n_transformers=11, n_heads=8, key_len=64,
                      attn_dropout=0.05, pos_dropout=0.01, ff_dropout=0.4, final_act_func=None, final_pool_func=None)
    m.embedding.transformer_tower.blocks = m.embedding.transformer_tower.blocks[:n_transformers]
    return BaseModel(embedding=m.embedding, head=ConvHead(n_tasks=n_tasks, in_channels=3072, pool_func='avg'))


def load_grelu(path, n_tasks, n_transformers):
    ck = torch.load(path, map_location='cpu', weights_only=True)          # no arbitrary unpickling
    sd = {k[6:]: v for k, v in ck['state_dict'].items() if k.startswith('model.')}
    m = build_enformer(n_tasks, n_transformers); m.load_state_dict(sd, strict=True)
    return m.eval().cuda().requires_grad_(False)


@torch.no_grad()
def grelu_predict(model, codes, bs=128):
    out = []
    for i in range(0, len(codes), bs):
        x = torch.nn.functional.one_hot(torch.as_tensor(codes[i:i + bs]).long(), 4).float().transpose(1, 2).cuda()
        out.append(model(x).squeeze(-1).float().cpu())
    return torch.cat(out).numpy()


def to_codes(seqs):
    lut = np.full(256, 0, np.uint8)
    for i, c in enumerate(b'ACGT'): lut[c] = i
    return lut[np.frombuffer(''.join(seqs).encode(), np.uint8)].reshape(len(seqs), -1)


def count_kmers(seqs, k=3):
    c = {}
    for s in seqs:
        for i in range(len(s) - k + 1): c[s[i:i + k]] = c.get(s[i:i + k], 0) + 1
    return c


def kmer_corr(gen_kmers, ref_kmers):
    """DRAKES cal_kmer_corr: Pearson over the union of k-mers (scale-invariant, so their normalisation is a no-op)"""
    keys = set(gen_kmers) | set(ref_kmers)
    a = np.array([gen_kmers.get(k, 0) for k in keys], float)
    b = np.array([ref_kmers.get(k, 0) for k in keys], float)
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def jaspar_motifs():
    from pyjaspar import jaspardb
    ms = jaspardb(release='JASPAR2024').fetch_motifs(collection='CORE', tax_group=['vertebrates'])
    out = {}
    for m in ms:
        p = np.array([m.pwm[b] for b in 'ACGT'], dtype=np.float32)
        out[f'{m.matrix_id} {m.name}'] = p / p.sum(0, keepdims=True)
    return out


def motif_counts(seqs, motifs, pthresh=1e-3):
    from memelite import fimo
    d = tempfile.mkdtemp(); p = f'{d}/s.fasta'
    with open(p, 'w') as f:
        for i, s in enumerate(seqs): f.write(f'>{i}\n{s}\n\n')
    hits = fimo(motifs={k: torch.tensor(v) for k, v in motifs.items()}, sequences=p, alphabet=list('ACGT'),
                bin_size=0.1, eps=1e-4, threshold=pthresh, reverse_complement=True, dim=1)
    c = {}
    for tab in hits:
        if len(tab) == 0: continue
        for name, n in tab.motif_name.value_counts().items(): c[name] = c.get(name, 0) + int(n)
    return c


def spearman_counts(a, b):
    keys = sorted(set(a) | set(b))
    x = np.array([a.get(k, 0) for k in keys], float); y = np.array([b.get(k, 0) for k in keys], float)
    r = lambda v: np.argsort(np.argsort(v)).astype(float)
    x, y = r(x), r(y); x, y = x - x.mean(), y - y.mean()
    return float((x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum()))


@torch.no_grad()
def log_likelihood(model, seqs, tk, bs=256):
    """median per-sequence natural-log likelihood under `model` (DRAKES' App-Log-Lik analogue)"""
    from design import encode_seqs
    import torch.nn.functional as F
    from common import valid_mask
    x, L = encode_seqs(tk, seqs); out = []
    for i in range(0, len(L), bs):
        ids = x[i:i + bs].cuda(); Lb = L[i:i + bs].cuda(); T = ids.shape[1]
        with torch.autocast('cuda', torch.bfloat16):
            logits = model(input_ids=ids, use_cache=False).logits
        nll = F.cross_entropy(logits[:, :-1].float().transpose(1, 2), ids[:, 1:], reduction='none')
        v = valid_mask(Lb - 1, T - 1, 'cuda')
        out.append(-(nll * v).sum(1).float().cpu())
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--n', type=int, default=5000, help='sequences per set for the oracle metrics')
    ap.add_argument('--n_motif', type=int, default=1000, help='sequences per set for FIMO')
    ap.add_argument('--rounds', nargs='+', type=int, default=[0, 3])
    a = ap.parse_args(); t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(str(BASE / 'tokenizer.json'))

    oracle = load_grelu(ORACLE, 3, 11)
    atac = load_grelu(ATAC, 7, 1)
    motifs = jaspar_motifs(); print('jaspar motifs', len(motifs), flush=True)

    # high-activity natural reference, DRAKES' definition applied to our train chromosomes
    R_, O_ = np.load(DATA / 'design_R.npz'), np.load(DATA / 'design_O.npz')
    s_tr = np.concatenate([R_['s'], O_['s']]); y_tr = np.concatenate([R_['y'], O_['y']])[:, 0]
    seqs_tr = [''.join(INV[r]) for r in s_tr]
    ref = {}
    for q, tag in ((0.99, '99'), (0.999, '999')):
        thr = np.quantile(y_tr, q); idx = np.flatnonzero(y_tr > thr)
        hs = [seqs_tr[i] for i in idx]
        ref[tag] = dict(n=len(hs), threshold=float(thr), kmers=count_kmers(hs),
                        motifs=motif_counts(hs[:a.n_motif], motifs), seqs=hs)
        print('highexp', tag, len(hs), 'thr %.3f' % thr, '%.0fs' % (time.time() - t0), flush=True)

    def score_set(seqs, ll_model=None):
        sub = seqs[:a.n]; codes = to_codes(sub)
        p = grelu_predict(oracle, codes); at = torch.sigmoid(torch.as_tensor(grelu_predict(atac, codes))).numpy()
        r = dict(n_scored=len(sub),
                 pred_activity_median=float(np.median(p[:, 0])), pred_activity_mean=float(p[:, 0].mean()),
                 pred_activity_p90=float(np.quantile(p[:, 0], 0.9)),
                 pred_k562_median=float(np.median(p[:, 1])), pred_sknsh_median=float(np.median(p[:, 2])),
                 atac_acc_pct=float(100 * (at[:, 1] > 0.5).mean()), atac_prob_median=float(np.median(at[:, 1])))
        gk = count_kmers(sub)
        r['kmer3_corr_99'] = kmer_corr(gk, ref['99']['kmers']); r['kmer3_corr_999'] = kmer_corr(gk, ref['999']['kmers'])
        gm = motif_counts(sub[:a.n_motif], motifs)
        r['jaspar_corr_999'] = spearman_counts(gm, ref['999']['motifs'])
        r['jaspar_corr_99'] = spearman_counts(gm, ref['99']['motifs'])
        r['n_motifs_hit'] = len(gm)
        if ll_model is not None:
            ll = log_likelihood(ll_model, sub[:2000], tk)
            r['app_log_lik_median'] = float(np.median(ll)); r['app_log_lik_mean'] = float(ll.mean())
        return r

    out = dict(reference={}, runs={})
    T = np.load(DATA / 'design_test.npz'); nat = [''.join(INV[r]) for r in T['s']]
    out['reference']['natural_test'] = score_set(nat)
    out['reference']['natural_test']['measured_hepg2_median'] = float(np.median(T['y'][:, 0]))
    out['reference']['highexp_999'] = score_set(ref['999']['seqs'])
    out['reference']['highexp_99'] = score_set(ref['99']['seqs'])
    for k in ('99', '999'): ref[k].pop('seqs')
    out['reference']['highexp_n'] = {k: ref[k]['n'] for k in ref}
    json_dump(out, a.out); print('reference done %.0fs' % (time.time() - t0), flush=True)
    print(json.dumps({k: {kk: round(vv, 4) for kk, vv in v.items() if isinstance(vv, float)}
                      for k, v in out['reference'].items() if isinstance(v, dict)}, indent=1), flush=True)

    for d in sorted(sum([glob.glob(x) for x in a.runs], [])):
        d = Path(d)
        if not (d / 'done.json').exists(): print('skip (unfinished)', d.name, flush=True); continue
        cfg = json.load(open(d / 'config.json'))
        gen = load_base(torch.float32, 'cuda'); gen.load_state_dict(
            torch.load(d / 'adapted.pt', map_location='cuda', weights_only=True)); gen.eval().requires_grad_(False)
        rec = dict(arm=cfg['arm'], seed=cfg['seed'], rounds={})
        for r in a.rounds:
            gf = d / f'gen_r{r}.jsonl.gz'
            if not gf.exists(): continue
            with gzip.open(gf, 'rt') as f: rows = [json.loads(l) for l in f]
            ok = [x['seq'] for x in rows if x.get('valid') and len(x['seq']) == BP]
            rec['rounds'][r] = score_set(ok, ll_model=gen)
            rec['rounds'][r]['valid_frac'] = len(ok) / len(rows)
            print(d.name, 'r%d' % r, json.dumps({k: round(v, 4) for k, v in rec['rounds'][r].items() if isinstance(v, float)}), flush=True)
        out['runs'][d.name] = rec; json_dump(out, a.out)
        del gen; torch.cuda.empty_cache()
    out['seconds'] = time.time() - t0; json_dump(out, a.out)


if __name__ == '__main__':
    main()
