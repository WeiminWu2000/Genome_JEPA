"""Aggregate every result into tables and figures (results/tables/*.csv, figures/*.png).

Reads: runs/*/{config.json,flops.json,train_log.jsonl,done.json}, results/*/*.json, results/finetune/*.json,
results/generation/metrics*.json.  Model choice per checkpoint follows the pre-registered dev rule:
encoder in {online, ema} x view chosen by mean GUE dev MCC (A has one encoder).
"""
import glob, json, math, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT
TAB = ROOT / 'results/tables'; FIG = ROOT / 'figures'; TAB.mkdir(parents=True, exist_ok=True); FIG.mkdir(exist_ok=True)
TASKS = ['emp_H3', 'emp_H4ac', 'human_tf_0', 'mouse_0']


def load_evals():
    rows = []
    for f in glob.glob(str(ROOT / 'results/*/*.json')):
        p = Path(f)
        if p.parent.name in ('tables', 'generation', 'finetune'): continue
        R = json.load(open(f))
        if 'gue_linear' not in R: continue
        g, d = R['gue_linear'], R['drakes_linear']
        r = dict(run=p.parent.name, tag=0 if R['ckpt'] == 'A' else int(Path(R['ckpt']).stem.split('_')[1]), encoder=R['encoder'] if R['ckpt'] != 'A' else 'A',
                 final=R['final'], tokens=R.get('tokens', 0), train_gpu_s=R.get('train_gpu_seconds', 0.0),
                 lm_dev_bpb=R.get('lm_dev', {}).get('bits_per_base'), lm_dev_nll=R.get('lm_dev', {}).get('nll_per_token'),
                 lm_test_bpb=R.get('lm_test', {}).get('bits_per_base'), lm_test_nll=R.get('lm_test', {}).get('nll_per_token'),
                 gue_sel=g['selected'], gue_dev=g['selected_dev_mean'], gue_test=g.get('selected_test_mean'),
                 gue_12mean_dev=g['mean_dev']['12_mean'], gue_12last_dev=g['mean_dev']['12_last'],
                 gue_12mean_test=g.get('fixed_12_mean_test_mean'), gue_12last_test=g.get('fixed_12_last_test_mean'),
                 drk_sel=d['selected'])
        for t in TASKS:
            r[f'dev_{t}'] = g['selected_dev'][t]; r[f'test_{t}'] = g.get('selected_test', {}).get(t)
        for cell, v in d['selected_rec'].items():
            r[f'drk_{cell}_dev'] = v['dev_pearson']; r[f'drk_{cell}_test_pearson'] = v.get('test_pearson'); r[f'drk_{cell}_test_spearman'] = v.get('test_spearman')
        if 'gue_mlp' in R:
            r['gue_mlp_dev'] = float(np.mean([R['gue_mlp'][t]['dev'] for t in TASKS])); r['gue_mlp_test'] = float(np.mean([R['gue_mlp'][t].get('test', np.nan) for t in TASKS]))
        if 'gue_fewshot' in R:
            for n in (64, 512):
                r[f'fewshot{n}_dev'] = float(np.mean([R['gue_fewshot'][f'{t}_n{n}']['dev'] for t in TASKS]))
                r[f'fewshot{n}_test'] = float(np.mean([R['gue_fewshot'][f'{t}_n{n}'].get('test', np.nan) for t in TASKS]))
        if 'drakes_mlp_hepg2' in R:
            r['drk_mlp_dev'] = R['drakes_mlp_hepg2']['dev']; r['drk_mlp_test_pearson'] = R['drakes_mlp_hepg2'].get('test_pearson'); r['drk_mlp_test_spearman'] = R['drakes_mlp_hepg2'].get('test_spearman')
        for view, dd in R.get('diag_gue_dev', {}).items():
            r[f'diag_{view}_erank'] = float(np.mean([x['effective_rank'] for x in dd.values()])); r[f'diag_{view}_cos'] = float(np.mean([x['mean_pairwise_cosine'] for x in dd.values()]))
            r[f'diag_{view}_var'] = float(np.mean([x['mean_feature_variance'] for x in dd.values()]))
        rows.append(r)
    return pd.DataFrame(rows)


def choose_encoder(df):
    """per (run, tag, final): keep the encoder with the best GUE dev mean (pre-registered rule)."""
    df = df.sort_values('gue_dev', ascending=False)
    return df.groupby(['run', 'tag', 'final'], as_index=False).head(1)


def compute_table():
    rows = []
    for d in sorted(glob.glob(str(ROOT / 'runs/*'))):
        d = Path(d)
        if not (d / 'flops.json').exists(): continue
        cfg = json.load(open(d / 'config.json')); fl = json.load(open(d / 'flops.json'))
        logs = [json.loads(l) for l in open(d / 'train_log.jsonl')]
        main = [l for l in logs if l.get('phase') == 'main']; pred = [l for l in logs if l.get('phase') == 'pred']
        if not main: continue
        last = main[-1]; steps = last['step']; psteps = pred[-1]['pstep'] if pred else 0
        flops = steps * fl['main']['flops'] + psteps * fl.get('pred', {}).get('flops', 0)
        rows.append(dict(run=d.name, arm=cfg['arm'], seed=cfg['seed'], optimizer=cfg['optimizer'], lr=cfg['lr'], steps=steps, pred_steps=psteps,
                         tokens=last['tokens'], flops_per_step=fl['main']['flops'], total_flops=flops, pflops=flops / 1e15,
                         gpu_hours=(last['gpu_seconds'] + (pred[-1]['pred_gpu_seconds'] if pred else 0)) / 3600,
                         tok_per_s_median=float(np.median([l['tok_per_s'] for l in main[1:]])) if len(main) > 1 else last['tok_per_s'],
                         peak_gb=max(l.get('peak_gb', 0) for l in logs if 'peak_gb' in l)))
    return pd.DataFrame(rows)


def flops_at(run, tokens, comp):
    """FLOPs consumed by `run` when it had seen `tokens` (linear in steps)."""
    c = comp[comp.run == run].iloc[0]; per_tok = c.flops_per_step / (c.tokens / c.steps)
    fl = json.load(open(ROOT / f'runs/{run}/flops.json'))
    return tokens * per_tok + c.pred_steps * fl.get('pred', {}).get('flops', 0)


def main():
    ev = load_evals(); ev.to_csv(TAB / 'all_evals.csv', index=False)
    comp = compute_table(); comp.to_csv(TAB / 'compute.csv', index=False)
    sel = choose_encoder(ev); sel.to_csv(TAB / 'selected_evals.csv', index=False)
    print(comp.to_string()); print(sel[['run', 'tag', 'encoder', 'final', 'lm_dev_bpb', 'gue_dev', 'gue_sel', 'drk_hepg2_dev']].sort_values(['run', 'tag']).to_string())
    # learning curves (dev), final runs only
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        dev = sel[~sel.final]
        A = dev[dev.run == 'A'].iloc[0] if (dev.run == 'A').any() else None
        fig, ax = plt.subplots(1, 4, figsize=(18, 4))
        for run in sorted(dev.run.unique()):
            if not run.startswith('fin_'): continue
            d = dev[dev.run == run].sort_values('tag')
            if A is not None: d = pd.concat([pd.DataFrame([A]).assign(run=run, tag=0), d])
            col = 'C0' if '_B_' in run else 'C3'; ls = '-' if run.endswith('s0') or '_cm' in run else '--'
            x = d.tag / 1e6
            ax[0].plot(x, d.gue_dev, ls, color=col, marker='o', label=run); ax[1].plot(x, d.drk_hepg2_dev, ls, color=col, marker='o')
            ax[2].plot(x, d.lm_dev_bpb, ls, color=col, marker='o')
            if run in comp.run.values:
                fx = [flops_at(run, t, comp) / 1e15 if t > 0 else 0 for t in d.tag]
                ax[3].plot(fx, d.gue_dev, ls, color=col, marker='o')
        for a, t in zip(ax, ['GUE dev MCC (linear, selected view)', 'DRAKES HepG2 dev Pearson', 'LM dev bits/base', 'GUE dev MCC vs training PFLOPs']):
            a.set_title(t); a.set_xlabel('training tokens (M)' if 'PFLOP' not in t else 'PFLOPs'); a.grid(alpha=.3)
        ax[0].legend(fontsize=7); fig.tight_layout(); fig.savefig(FIG / 'learning_curves_dev.png', dpi=130)
    except Exception as e:
        print('figure skipped', e)


def load_finetune():
    rows = []
    for f in glob.glob(str(ROOT / 'results/finetune/*_final.json')):
        R = json.load(open(f)); name = Path(f).stem.removesuffix('_final').rsplit('_', 2)
        rows.append(dict(run=name[0], tag=int(name[1]), ft_encoder=name[2], ft_dev=R['dev_mean'], ft_test=R.get('test_mean'),
                         **{f'ft_test_{t}': R['tasks'][t].get('test') for t in TASKS}, ft_seconds=R['seconds']))
    return pd.DataFrame(rows)


GEN_KEYS = ['valid_frac', 'mean_tokens', 'jsd_k1', 'jsd_k3', 'jsd_k6', 'gc_mean', 'gc_sd', 'gc_w1', 'low_complexity_frac', 'homopolymer_ge10_frac',
            'tandem_repeat_base_frac', 'zlib_ratio', 'exact_duplicate_frac', 'intra_near_dup_frac(J>0.5)', 'pairwise_jaccard8_mean',
            'distinct_8mer_frac', 'nn_ref_jaccard8_mean', 'nn_train_sample_jaccard8_mean', 'nn_train_sample_jaccard8_max',
            'train_exact_ge100bp_frac', 'train_64mer_hit_frac_mean']


def load_generation():
    """one row per (model label, length): mean and SD over the 3 sampling seeds; natural draws give the floor."""
    rows = []
    for f in glob.glob(str(ROOT / 'results/generation/metrics_*.json')):
        R = json.load(open(f))
        groups = {}
        for k, v in R.items():
            name, L = k.rsplit('@', 1); base = name.rsplit('_', 1)[0] if not name.startswith('natural') else 'natural_ref2'
            groups.setdefault((base, int(L)), []).append(v)
        for (base, L), vs in groups.items():
            r = dict(model=base, length=L, n_sampling_seeds=len(vs))
            for k in GEN_KEYS:
                x = [v[k] for v in vs if k in v]
                if x: r[k] = float(np.mean(x)); r[k + '_sd'] = float(np.std(x, ddof=1)) if len(x) > 1 else np.nan
            rows.append(r)
    df = pd.DataFrame(rows)
    return df.drop_duplicates(subset=['model', 'length']) if len(df) else df


METRICS = [('gue_test', 'GUE linear MCC (test, mean of 4)'), ('drk_hepg2_test_pearson', 'DRAKES HepG2 test Pearson'),
           ('drk_hepg2_test_spearman', 'DRAKES HepG2 test Spearman'), ('drk_k562_test_pearson', 'DRAKES K562 test Pearson'),
           ('drk_sknsh_test_pearson', 'DRAKES SK-N-SH test Pearson'), ('gue_mlp_test', 'GUE MLP MCC (test)'),
           ('fewshot64_test', 'GUE few-shot n=64 (test)'), ('fewshot512_test', 'GUE few-shot n=512 (test)'),
           ('drk_mlp_test_pearson', 'DRAKES HepG2 MLP test Pearson'), ('ft_test', 'GUE full fine-tuning MCC (test)'),
           ('gue_12mean_test', 'GUE linear, fixed 12_mean view (test)'), ('gue_12last_test', 'GUE linear, fixed 12_last view (test)'),
           ('lm_test_bpb', 'LM test bits/base'), ('lm_test_nll', 'LM test NLL/token')]


def final_report():
    ev = load_evals(); fin = ev[ev.final].copy()
    if not len(fin): print('no final results yet'); return
    ft = load_finetune()
    if len(ft): fin = fin.merge(ft, on=['run', 'tag'], how='left')
    fin.to_csv(TAB / 'final_test.csv', index=False)
    cols = ['run', 'tag', 'encoder', 'gue_sel', 'drk_sel'] + [m for m, _ in METRICS if m in fin] + [f'test_{t}' for t in TASKS]
    print(fin[cols].sort_values(['run']).to_string())
    get = lambda run, tag: fin[(fin.run == run) & (fin.tag == tag)]
    out = dict(paired={}, equal_compute={}, criteria={})
    A = get('A', 0)
    # equal data: C_s - B_s per seed
    for m, lab in METRICS:
        if m not in fin: continue
        d = []
        for s in (0, 1, 2):
            b, c = get(f'fin_B_s{s}', 500_000_000), get(f'fin_C_s{s}', 500_000_000)
            if len(b) and len(c) and pd.notna(b[m].iloc[0]) and pd.notna(c[m].iloc[0]): d.append((s, float(c[m].iloc[0] - b[m].iloc[0]), float(b[m].iloc[0]), float(c[m].iloc[0])))
        if d:
            out['paired'][m] = dict(label=lab, per_seed={s: dict(B=bv, C=cv, C_minus_B=dv) for s, dv, bv, cv in d},
                                    mean_diff=float(np.mean([x[1] for x in d])), sd_diff=float(np.std([x[1] for x in d], ddof=1)) if len(d) > 1 else None,
                                    A=float(A[m].iloc[0]) if len(A) and m in A and pd.notna(A[m].iloc[0]) else None)
        b, c = get('fin_Bcm_s0', 1_237_300_000), get('fin_C_s0', 500_000_000)
        if len(b) and len(c) and pd.notna(b[m].iloc[0]) and pd.notna(c[m].iloc[0]):
            out['equal_compute'][m] = dict(label=lab, B_cm=float(b[m].iloc[0]), C=float(c[m].iloc[0]), C_minus_Bcm=float(c[m].iloc[0] - b[m].iloc[0]))
    # pre-registered criteria
    p = out['paired']; cr = out['criteria']
    if 'gue_test' in p:
        ds = [v['C_minus_B'] for v in p['gue_test']['per_seed'].values()]
        cr['i_gue_every_seed_ge_0.01'] = dict(diffs=ds, n_seeds=len(ds), met=bool(len(ds) == 3 and all(x >= 0.01 for x in ds)))
    if 'gue_test' in out['equal_compute']:
        cr['ii_equal_compute_same_sign'] = dict(diff=out['equal_compute']['gue_test']['C_minus_Bcm'], met=bool(out['equal_compute']['gue_test']['C_minus_Bcm'] > 0))
    if 'lm_test_bpb' in p:
        rel = [v['C'] / v['B'] - 1 for v in p['lm_test_bpb']['per_seed'].values()]
        cr['iii_lm_rel_increase_le_1pct'] = dict(rel=rel, met=bool(all(r <= 0.01 for r in rel)))
    g = load_generation()
    if len(g):
        g.to_csv(TAB / 'generation.csv', index=False)
        chk = {}
        for seed in (0, 1, 2):
            gb = g[(g.model == f'fin_B_s{seed}_500000000') & (g.length == 1000)]
            gc = g[(g.model == f'fin_C_s{seed}_500000000') & (g.length == 1000)]
            if not (len(gb) and len(gc)): continue
            gb, gc = gb.iloc[0], gc.iloc[0]
            for k in ['jsd_k6', 'exact_duplicate_frac', 'intra_near_dup_frac(J>0.5)', 'train_exact_ge100bp_frac']:
                lim = gb[k] + 2 * (gb[k + '_sd'] if pd.notna(gb[k + '_sd']) else 0.0)
                chk[f'seed{seed}:{k}'] = dict(B=gb[k], B_sampling_sd=gb[k + '_sd'], C=gc[k], limit=lim,
                                              met=bool(gc[k] <= lim + 1e-12))
        if chk:
            cr['iii_generation'] = dict(checks=chk, n_met=sum(v['met'] for v in chk.values()), n=len(chk),
                                        met=bool(all(v['met'] for v in chk.values())))
    json.dump(out, open(TAB / 'final_comparison.json', 'w'), indent=1, default=float)
    print(json.dumps(cr, indent=1, default=float))


if __name__ == '__main__':
    main()
    final_report()
