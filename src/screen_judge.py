"""Development judge for round-3 method screening.

Scores a design run's generations with oracle1 (dilated CNN trained on split O) and oracle2 (6-mer ridge on O).
Both are disjoint from the in-loop reward model's training split R.  This script deliberately does NOT touch
the DRAKES published assets: under amendment D-5 those are the final judges and are frozen out of method
development.  Also reports the reward-minus-oracle gap, which is the reward-hacking signal.

    python src/screen_judge.py --runs 'runs_screen/s_*' --out results/design/screen.json
"""
import argparse, glob, gzip, json, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT, json_dump, load_base, valid_mask, BASE
from reward import OracleCNN, predict_cnn, ridge_predict

LUT = np.full(256, 0, np.uint8)
for _i, _c in enumerate(b'ACGT'): LUT[_c] = _i


def codes(seqs):
    return torch.as_tensor(LUT[np.frombuffer(''.join(seqs).encode(), np.uint8)].reshape(len(seqs), -1).copy())


@torch.no_grad()
def log_lik(model, seqs, tk, bs=256):
    """median per-sequence log-likelihood under the arm's own adapted prior (DRAKES' App-Log-Lik)"""
    import torch.nn.functional as F
    from design import encode_seqs
    x, L = encode_seqs(tk, seqs); out = []
    for i in range(0, len(L), bs):
        ids = x[i:i + bs].cuda(); Lb = L[i:i + bs].cuda(); T = ids.shape[1]
        with torch.autocast('cuda', torch.bfloat16):
            logits = model(input_ids=ids, use_cache=False).logits
        nll = F.cross_entropy(logits[:, :-1].float().transpose(1, 2), ids[:, 1:], reduction='none')
        out.append(-(nll * valid_mask(Lb - 1, T - 1, 'cuda')).sum(1).float().cpu())
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--n', type=int, default=0, help='0 = all valid sequences')
    a = ap.parse_args(); t0 = time.time()
    o1 = OracleCNN().cuda(); o1.load_state_dict(torch.load(ROOT / 'models/oracle1.pt', weights_only=True)['state']); o1.eval()
    o2 = torch.load(ROOT / 'models/oracle2.pt', weights_only=True)
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(str(BASE / 'tokenizer.json'))
    out = {}
    for d in sorted(sum([glob.glob(x) for x in a.runs], [])):
        d = Path(d); rec = {}
        prior = load_base(torch.float32, 'cuda')
        prior.load_state_dict(torch.load(d / 'adapted.pt', map_location='cuda', weights_only=True))
        prior.eval().requires_grad_(False)
        for gf in sorted(d.glob('gen_r*.jsonl.gz'), key=lambda p: int(p.stem.split('_r')[1].split('.')[0])):
            r = int(gf.stem.split('_r')[1].split('.')[0])
            with gzip.open(gf, 'rt') as f: rows = [json.loads(l) for l in f]
            ok = [x for x in rows if x.get('valid') and len(x['seq']) == 200]
            # valid_frac is a property of the round, not of the scoring subsample: compute it
            # before --n truncates.  Before 2026-12-22 this line came after the truncation, so
            # any run scored with --n < len(rows) reported valid_frac = n/len(rows) and failed
            # the >= 0.95 guard on every round.  Only d14 was ever scored that way; f1, f2, g1,
            # g2, h1, p13 and rw2 all used --n 0 and are unaffected (verified from their n and
            # valid_frac fields).
            vfrac = len(ok) / len(rows)
            if a.n: ok = ok[:a.n]
            if not ok: continue
            s = codes([x['seq'] for x in ok])
            p1, p2 = predict_cnn(o1, s), ridge_predict(o2, s)
            rw = np.array([x['reward'] for x in ok if 'reward' in x], np.float64)
            rec[r] = dict(n=len(ok), valid_frac=vfrac,
                          oracle1_median=float(np.median(p1)), oracle1_mean=float(p1.mean()),
                          oracle1_p90=float(np.quantile(p1, 0.9)),
                          oracle2_median=float(np.median(p2)), oracle2_mean=float(p2.mean()),
                          reward_mean=float(rw.mean()) if len(rw) else None,
                          gap_reward_minus_oracle1=float(rw.mean() - p1.mean()) if len(rw) else None,
                          log_lik_median=float(np.median(log_lik(prior, [x['seq'] for x in ok[:2000]], tk))))
            print(d.name, f'r{r}', json.dumps({k: round(v, 4) for k, v in rec[r].items() if isinstance(v, float)}), flush=True)
        out[d.name] = rec; json_dump(out, a.out)
        del prior; torch.cuda.empty_cache()
    out['seconds'] = time.time() - t0; json_dump(out, a.out)


if __name__ == '__main__':
    main()
