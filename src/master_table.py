"""Build one master table over every design configuration (rounds 2-5).

Reads, per configuration tag:
  results/design/drakes_<tag>.json   DRAKES frozen judges (the final arbiter)
  results/design/<tag>_dev.json      our dev judges (oracle1, oracle2, log-lik)
  results/design/own_<tag>*.json     diversity / naturalness / memorisation

Writes results/tables/design_master.csv with one row per (config, run, round).
Nothing here selects a round or an arm; selection lives in guards4.py and the
pre-registered amendments.
"""
import argparse, glob, json, os
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DRAKES_KEYS = ['pred_activity_median', 'pred_activity_mean', 'pred_activity_p90',
               'atac_acc_pct', 'kmer3_corr_999', 'kmer3_corr_99',
               'jaspar_corr_999', 'jaspar_corr_99', 'app_log_lik_median']
DEV_KEYS = ['valid_frac', 'oracle1_median', 'oracle1_mean', 'oracle2_median',
            'reward_mean', 'gap_reward_minus_oracle1', 'log_lik_median']
OWN_KEYS = ['pairwise_jaccard8_mean', 'distinct_8mer_frac', 'exact_duplicate_frac',
            'jsd_k6', 'jsd_k3', 'jsd_k1', 'gc_mean',
            'memorize_R_ge100bp_frac', 'memorize_pool_ge100bp_frac',
            'R_64mer_hit_frac', 'pool_64mer_hit_frac', 'intra_near_dup_frac(J>0.5)',
            'bits_per_base_A', 'reward_oracle1_pearson',
            'intra_nn_jaccard8_mean', 'nn_ref_jaccard8_mean']


def _load(path):
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


def collect(tag):
    dk = _load(f'{ROOT}/results/design/drakes_{tag}.json').get('runs', {})
    # Dev judge output comes in three shapes: one file per tag, a split file for a
    # rescored run (f1_dev_Cs1.json), and one file per run written by the scoring
    # chain (d15_dev_d15_A_s0.json).  Globbing and merging covers all three;
    # loading only '{tag}_dev.json' silently dropped the latter two.
    dv = {}
    for p in sorted(glob.glob(f'{ROOT}/results/design/{tag}_dev*.json')):
        j = _load(p)
        dv.update(j.get('runs', j))
    own = {}
    for p in sorted(glob.glob(f'{ROOT}/results/design/own_{tag}*.json')):
        own.update(_load(p).get('runs', {}))

    rows = []
    for run, rec in sorted(dk.items()):
        for r, m in sorted(rec['rounds'].items(), key=lambda kv: int(kv[0])):
            row = dict(config=tag, run=run, arm=rec['arm'], seed=rec['seed'], round=int(r))
            for k in DRAKES_KEYS:
                row[k] = m.get(k)
            d = dv.get(run, {})
            d = d.get('rounds', d).get(str(r), {})
            for k in DEV_KEYS:
                row['dev_' + k if not k.startswith('valid') else k] = d.get(k)
            o = own.get(run, {})
            o = o.get('rounds', o).get(str(r), {})
            for k in OWN_KEYS:
                row[k] = o.get(k)
            rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tags', nargs='+', default=['f1'])
    ap.add_argument('--out', default=f'{ROOT}/results/tables/design_master.csv')
    a = ap.parse_args()

    rows = []
    for t in a.tags:
        got = collect(t)
        print(f'{t}: {len(got)} rows, {len({r["run"] for r in got})} runs')
        rows += got
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    df.to_csv(a.out, index=False)
    print('wrote', a.out, df.shape)


if __name__ == '__main__':
    main()
