# Experiment manifest and iteration log (GenomeOcean-100M CPT: A / B / C)

Study root: `/scratch/vqc8153/genome_jepa/cpt`. Old work in `/scratch/vqc8153/genome_jepa/{src,full,checkpoints,results}`
(random-init GenomeOcean-style network, DNABERT-2 tokenizer) is **not** reused for any result here. Only the GUE CSVs
in `/scratch/vqc8153/genome_jepa/data/*.csv` are read; their hashes are re-recorded in `data/sources.json`.

## Entry points
| Purpose | Command |
|---|---|
| Data prep (pool, decontamination, held-out partitions, GUE/DRAKES tensors) | `python src/prepare.py` → `data/`, `data/pool_manifest.json`, `data/sources.json` |
| Correctness tests | `CUDA_VISIBLE_DEVICES=i python src/tests.py` → `audit/tests.json` |
| Train / resume (same command) | `GPU=i bash run_train.sh <config> [--set total_tokens=...]` → `runs/<config>/` |
| Dev evaluation of a checkpoint | `GPU=i bash run_eval.sh <log> --ckpt runs/<run>/ckpt_<tok>.pt --encoder online\|ema` |
| Final (test) evaluation | same plus `--final --mlp --fewshot` (logged to `audit/test_access.jsonl`) |
| Generation | `GPU=i bash run_gen.sh <label> <A\|ckpt>` → `results/generation/samples/` |
| Generation metrics | `python src/gen_metrics.py --sets name=path ... --out results/generation/metrics.json` |
| Full fine-tuning (secondary) | `python src/finetune.py --ckpt A\|<ckpt> --encoder <enc> [--final] --out results/finetune/<name>.json` |
| Auto dev-eval of every checkpoint | `GPU=i [MIN_TAG=n] bash eval_watch.sh <run> ...` |
| Compute-matched B continuation | `GPU=i bash launch_cm.sh` (copies `fin_B_s0` at 500M → `fin_Bcm_s0`, config `configs/fin_Bcm_s0.json`) |
| One-time final pipeline per model | `GPU=i bash final_model.sh <run> <tag> [gen]`: dev-rule encoder (`src/pick_encoder.py`), test eval, fine-tuning, generation |
| Generation metrics (waits for samples) | `bash genmetrics_wait.sh <label> ...` → `results/generation/metrics_<label>.json` |
| Report tables / figures | `python src/report.py` → `results/tables/`, `figures/` |

## Assets
- Base model: `assets/GenomeOcean-100M-44b24d0` (HF `DOEJGI/GenomeOcean-100M`, revision `44b24d0f3b2a6d5dd8a0113ebda51f1615374000`;
  model.safetensors sha256 in `assets/sha256.txt`).
- CPT corpus: `/scratch/vqc8153/diff_genome/dGenomeOcean/data/dnabert2/genomeocean-bpe-256-v1` (read-only; train_data sha256
  `ea80d13d…ac67` as recorded by its fast_verification.json).
- DRAKES / Gosai MPRA: `external/drakes/dataset.csv.gz` (sha256 `76e98147…0094`), extracted by HTTP range from the
  official DRAKES_data.zip (Dropbox link from the DRAKES/D-DOIT README). The DRAKES repository declares no license, so this
  is offline evaluation only and is not redistributed. The underlying MPRA is Gosai et al. (Nature 2024).
- Official JEPA-DNA code: `external/official/` (main.zip sha256 `5c250b65…24358`), read only, not executed.

## Runs (seed 0 screening; 50M tokens each; dev results, encoder and view chosen by the pre-registered rule)
| Run | Arm | Config diff | lm_dev bits/base | GUE dev MCC (enc, view) | DRAKES HepG2 dev r | Eligible (bpb ≤ 1.8429) |
|---|---|---|---|---|---|---|
| A | – | original | 1.8246 | 0.5666 (–, 12_last) | 0.5675 | – |
| r0_B_adamw1e-5 | B | AdamW 1e-5 | 1.7405 | 0.5605 (online, 12_last) | 0.5680 | yes |
| r0_B_adamw3e-5 | B | AdamW 3e-5 | 1.7121 | 0.5647 (ema, 12_last) | 0.5723 | yes |
| r0_B_sgd5e-6 | B | SGD 5e-6 (paper) | 1.8165 | 0.5683 (online, 12_last) | 0.5719 | yes |
| r1_B_adamw1e-4 | B | AdamW 1e-4 (extra B tuning 1/2) | 1.6916 | 0.5386 (ema, 6_mean) | 0.5717 | yes |
| **r1_B_sgd5e-5** | B | SGD 5e-5 (extra B tuning 2/2) | 1.8129 | **0.5746** (ema, 12_last) | 0.5711 | yes → **selected B** |
| r0_C_sgd5e-6_paper | C | paper-faithful | 1.9172 | 0.5615 (ema, 12_last) | 0.5808 | **no** (LM +5.1% vs A) |
| r0_C_adamw1e-5_paper | C | paper losses + AdamW 1e-5 | 1.8117 | 0.5423 (ema, 9_mean) | 0.5595 | yes |
| r0_C_adamw1e-5_ginit | C | It-1: γ=init | 1.7401 | 0.5491 (online, 6_mean) | 0.5626 | yes |
| it2_C_adamw3e-5_ginit | C | It-2: γ=init, LR matched to B 3e-5 | 1.7122 | 0.5478 (ema, 12_mean) | 0.5583 | yes |
| it3_C_adamw3e-5_ginit_bnorm | C | It-3: It-2 + batch-standardised JEPA | 1.7208 | 0.5507 (ema, 6_mean) | 0.5600 | yes |
| it4_C_adamw3e-5_ginit_mean | C | It-4: It-2 + mean aggregator | 1.7147 | 0.5567 (ema, 6_mean) | 0.5555 | yes → current best C |
| **it5_C_sgd5e-5_ginit_mean** | C | It-5: It-4 with B-best optimizer (SGD 5e-5) | 1.8222 | **0.5655** (ema, 12_last) | 0.5743 | yes → **selected C** |

Final runs (500M tokens, seeds 0/1/2): `fin_B_s*` use the r1_B_sgd5e-5 config, `fin_C_s*` the It-5 config. Each s0 run
resumes from a copy of its 50M screening run (PROVENANCE.txt). The copied 50M `done.json` was renamed
`done_screening50M.json`. The screening budget for C is spent, so no further method changes are made.
- The selection is made on dev at 50M. At that point the selected C is **below** the selected B on GUE dev by
  0.009 MCC (0.5655 vs 0.5746, ≈1 SE), is +0.003 on DRAKES HepG2 dev, and is 0.5% worse on LM (1.8222 vs 1.8129 bits/base).
- The pre-registered expansion trigger (C > B on dev) is therefore **not met** at screening. Paired seeds 1–2 run
  anyway under amendment A-1.
- Abandoned: `abandoned_it4cfg_fin_C_s{0,1}` were started with the It-4 config before It-5's result existed and were
  stopped by SIGTERM (state saved) at 76M/16M tokens. Their partial dev evals are kept under `results/abandoned_*`.
  A stale eval of the abandoned s1 checkpoint was killed before it wrote any output.

## Iteration log
Each entry gives: motivation, expected effect, configuration difference, budget, validation result, and decision.

### It-1: scale-adapted VICReg threshold (run concurrently with round 0)
- Motivation: step-0 gradient diagnostics (tests run, 8 steps). The var-hinge backbone-gradient norm was 63, against
  4.5 for NTP and 1.6 for JEPA. Last-token feature std was ≈0.06 against γ=1, and NTP loss rose 6.20→6.65 in 8 AdamW steps.
- Expectation: the hinge becomes inactive unless features collapse below their initial spread, so NTP is preserved.
  Risk: the JEPA objective on the [SEP] token may then be nearly trivial.
- Diff: `var_gamma="init"` (vs 1.0). Budget: 50M tokens, seed 0.
- Result: LM preserved (1.7401, the same as B AdamW 1e-5 at 1.7405); hinge inactive; JEPA loss ≈0.001–0.003 (trivial target).
  GUE dev 0.5491 vs 0.5605 for the matched B. Decision: keep γ=init as the LM-safe base; the paper's γ=1 breaks the
  LM constraint (r0_C_sgd5e-6_paper: +5.1% bpb vs A even at the paper's SGD LR; AdamW variant collapses the 12_last view to 0.31).

### It-2: LR matched to the round-0 best B (AdamW 3e-5)
- Motivation: a clean C-vs-B contrast needs the same optimizer and LR; the B tie rule picked AdamW 3e-5 in round 0.
- Diff: lr 3e-5 (vs 1e-5). Result: GUE dev 0.5478 (EMA) vs 0.5647 for the matched B; LM equal (1.7122 vs 1.7121). Kept as the iteration base.

### It-3: batch-standardised JEPA (addresses O-1)
- Motivation: the [SEP] target is almost constant across sequences; standardising prediction and target per dimension
  across the micro-batch makes the cosine measure sequence-specific variation.
- Expected: non-trivial JEPA loss; better probing if the latent objective adds information.
- Diff: `jepa_norm="batch"`. Result: JEPA loss ≈0.10 (non-trivial); GUE dev 0.5507 (+0.003 vs It-2, within the tie
  band), DRAKES 0.5600 (+0.002). Decision: not kept (no gain beyond noise).

### It-4: mean-pooled aggregator
- Motivation: same as It-3. The paper's alternative aggregator (mean pooling) has much higher between-sequence
  variance (pairwise cos 0.78–0.90 vs 0.998 for [SEP]).
- Diff: `rep="mean"`. Result: GUE dev 0.5567 (+0.009 vs It-2), DRAKES 0.5555 (−0.003). Decision: kept (best C so far),
  but it is still below the matched B (0.5647) and the selected B (0.5746).

### It-5: optimizer matched to the selected B (SGD 5e-5), on top of It-4
- Motivation: in both arms, GUE dev falls as the weights move more on this corpus (B: SGD 5e-5 0.575 > AdamW 1e-5
  0.561 > AdamW 1e-4 0.539). All C iterations so far used AdamW, so the C-vs-selected-B contrast was confounded with
  optimizer strength. This is the 4th and last further C iteration allowed by PROTOCOL.md.
- Diff: optimizer SGD, lr 5e-5, predictor warmup lr 1e-4.
- Result: GUE dev 0.5655 (EMA, 12_last; +0.009 vs It-4), DRAKES HepG2 0.5743 (+0.019 vs It-4), bpb 1.8222.
  The matched B (r1_B_sgd5e-5) gets 0.5746 / 0.5711 / 1.8129. Per task, C − B: H3 +0.016, H4ac −0.011, tf +0.004,
  mouse −0.044. The deficit is concentrated in mouse_0, the smallest and noisiest task.
- JEPA loss ≈0.22 (cos_raw 0.78): with the mean aggregator and SGD the latent task is far from trivial.
- Decision: kept, and it becomes the final C. It is the best C on dev. The method-selection budget is used up: 3 round-0 C configs (incl. It-1), plus the 4 further C iterations It-2 to It-5, plus 2 extra B configs.

### Observation O-1 (pre-training, no model selection): the [SEP]-token JEPA target is nearly degenerate for GenomeOcean
With an AdamW predictor warmup (lr 1e-4) and a frozen backbone, JEPA loss falls to 0.0012 within 150 steps (cos 0.9988).
A's final-layer last-token features have mean pairwise cosine 0.998 on GUE dev, so most of the cosine target is a shared direction.

## Round 1 final results (500M tokens, 3 paired seeds; test scored once per model)
Full numbers and the verdict are in `REPORT.md`; tables in `results/tables/`.

| | A | B (3 seeds) | C (3 seeds) | B compute-matched (1.2373B) |
|---|---|---|---|---|
| GUE linear test MCC (primary) | 0.5610 | 0.5622 ± 0.0005 | 0.5642 ± 0.0017 | 0.5651 |
| DRAKES HepG2 test Pearson | 0.5016 | 0.5079 ± 0.0004 | 0.5124 ± 0.0004 | 0.5084 |
| GUE full fine-tuning test MCC | 0.6439 | 0.6216 ± 0.0152 | 0.5981 ± 0.0131 | 0.6175 |
| LM test bits/base | 1.8267 | 1.8060 ± 0.0006 | 1.8125 ± 0.0008 | 1.8063 |
| 6-mer JSD of samples @1000 bp | 0.1729 | 0.00193 ± 0.00013 | 0.00210 ± 0.00013 | — |
| PFLOPs / GPU-hours (seed 0) | — | 381 / 4.2 | 944 / 5.2 | 946 / 7.4 |

Verdict: **not supported**. C − B on the primary metric is +0.0029 / +0.0030 / +0.0002 against a required
≥ +0.01 in every seed. DRAKES prediction is consistently better for C (3/3 seeds, 3/3 cell lines, +0.0045),
full fine-tuning consistently worse (−0.023).

### Abandoned and failed runs kept for the record
- `abandoned_it4cfg_fin_C_s{0,1}`: started with the It-4 config before It-5's dev result existed; stopped by
  SIGTERM with state saved at 76M / 16M tokens. Partial dev evals in `results/abandoned_*`.
- `r0_C_sgd5e-6_paper`: the paper-faithful configuration. Ineligible — language modelling 5.1% worse than A,
  over the pre-registered 1% limit.
- `r1_B_adamw1e-4`: strongest B learning rate tried; best language modelling of any run (1.6916 dev bits/base)
  but clearly the worst representations (GUE dev 0.5386). Not selected.

## Round 2: enhancer sequence design (pre-registered in `PROTOCOL_DESIGN.md`)
Tests the JEPA model in the **generator** role: A/B/C each adapt to the DRAKES enhancer distribution, then run
best-of-N distillation against one fixed, shared reward model. Evaluation uses two oracles that never enter the loop.

| Purpose | Command |
|---|---|
| Round-2 data (disjoint R/O halves, 64-mer index) | `python src/design_data.py` → `data/design_*.npz`, `data/design_manifest.json` |
| Reward model and oracles | `GPU=i bash run_reward.sh reward\|oracle1\|oracle2` → `models/*.pt`, `models/*.json` |
| Design run | `GPU=i bash run_design.sh <A\|B\|C> <seed>` → `runs_design/d_<arm>_s<seed>/` |
| Design evaluation (oracles live here only) | `python src/design_metrics.py --runs 'runs_design/d_*' --out results/design/metrics.json` |

Scorers (all trained before any design run; HepG2 log2FC):

| | architecture | trained on | dev Pearson | test Pearson | test Spearman |
|---|---|---|---|---|---|
| reward (used in the loop) | CNN-A, strided + MLP head | split R (311,786) | 0.779 | 0.691 | 0.582 |
| oracle 1 (primary judge) | CNN-B, dilated + global pooling | split O (311,787) | 0.800 | 0.717 | 0.615 |
| oracle 2 (independent check) | ridge on 6-mer frequencies | split O | 0.704 | 0.627 | 0.555 |

R and O share no sequence on either strand. Generators are adapted on R's sequences only and never see a label
or an oracle.

### Round 2 results — enhancer sequence design (9 runs: 3 arms × 3 paired seeds)
Full report in `REPORT_DESIGN.md`; tables in `results/tables/design_*.csv`.

DRAKES evaluation table, round 3 (designed set), mean ± SD over 3 seeds; round 0 is the adapted prior:

| | Pred-Activity (median) ↑ | ATAC-Acc (%) ↑ | 3-mer Corr ↑ | JASPAR Corr ↑ |
|---|---|---|---|---|
| natural test chromosomes | 0.109 | 1.10 | −0.094 | −0.024 |
| natural top 1% / top 0.1% | 5.071 / 6.266 | 59.7 / 78.7 | 0.941 / 1.000 | 0.893 / 1.000 |
| A round 0 → round 3 | 0.132 → 2.004 ± 0.220 | 1.57 → 29.18 ± 5.52 | −0.002 → 0.944 | 0.132 → 0.893 |
| B round 0 → round 3 | 0.149 → 2.046 ± 0.203 | 1.55 → 30.48 ± 3.59 | −0.027 → 0.954 | 0.088 → 0.892 |
| C round 0 → round 3 | 0.156 → 1.916 ± 0.099 | 1.88 → 29.30 ± 2.90 | −0.013 → 0.935 | 0.129 → 0.896 |

Verdict: **not supported**. C − B on the primary metric is +0.188 / −0.404 / −0.174 (C wins 1 of 3, mean
−0.13 ± 0.30); the criterion required C > B in every seed. B − A is +0.090 / +0.095 / −0.059, so the continued
pre-training buys nothing here either. The arms differ by less than one seed SD on every metric, and they are
already indistinguishable at round 0, i.e. after domain adaptation and before any reward training — the risk
written into the pre-registration. Reward hacking is present and equal across arms: the in-loop reward exceeds
the independent DRAKES judge by +0.19 at round 0 growing to +0.65…+0.72 at round 3.

### Round 3 — stronger design loop (2 configurations x 3 arms x 3 seeds = 18 runs)
Full report in `REPORT_DESIGN_R3.md`; tables in `results/tables/round3_*`.

Motivation: round 2's loop (3 rounds, top 10%) reached Pred-Activity 2.0 / ATAC 30% against DRAKES' published
5.56 / 91.9%, too weak for the A/B/C comparison to carry weight. Round 3 uses top-2% selection, up to 12 rounds,
and adds a stronger in-loop reward model (RewardCNN2 x3, test Pearson 0.788, vs 0.691).

DRAKES evaluation table, f1 configuration at the admissible round r5 (3 seeds):

| | Pred-Activity ↑ | ATAC-Acc ↑ | 3-mer ↑ | JASPAR ↑ |
|---|---|---|---|---|
| DRAKES (published) | 5.560 | 91.9% | 0.886 | 0.910 |
| A | 5.248 ± 0.369 | 78.3 ± 5.7 | 0.896 | 0.882 |
| B | 5.089 ± 0.135 | 75.8 ± 8.8 | 0.880 | 0.866 |
| C | 5.337 ± 0.080 | 79.0 ± 8.5 | 0.844 | 0.855 |

Findings: (1) still below DRAKES on all four metrics, but far closer than round 2 (activity 2.0 -> 5.3,
ATAC 30% -> 79%); (2) C > B on Pred-Activity in all 3 paired seeds at every admissible round from r2, in BOTH
configurations — a reversal of round 2's null, explained by round 2's loop being too weak for the prior to
matter; (3) at matched predicted activity the three arms lie on the same activity-naturalness curve, so the
JEPA gain is faster progress per round, not a better frontier; (4) A -> B (plain continued NTP) slightly HURTS
the design prior and JEPA more than recovers it. Reward hacking is severe with the weak reward model
(gap +3.18, collapsing to a single repeated 12-mer by r12) and absent with the strong one (gap -0.67);
DRAKES' App-Log-Lik does not detect the collapse (it rises 196 nats), while the disagreement between two
differently-biased held-out oracles does.

## Rounds 4-5 (2026-12-19): DRAKES' own reward model, and the KL anchor

Pre-registration: `PROTOCOL_DESIGN.md` amendments D-10 (round 4) and D-11 (round 5), both written
before any run of their round. Report: `REPORT_FINAL.md`.

| tag | in-loop reward (test Pearson) | KL | runs | reported round | guards |
|---|---|---|---|---|---|
| g1 | DRAKES `reward_oracle_ft` (0.856) | — | 9 | 5 | `results/design/g1_guards.json` |
| g2 | DRAKES `reward_oracle_ft` | 0.02 | 9 | 5 | `results/design/g2_guards.json` |
| h1 | our ensemble `reward2.pt` (0.788) | 0.02 | 9 | 4 | `results/design/h1_guards.json` |
| s4 | λ screen, arm B seed 0, λ ∈ {0.02, 0.1, 0.5} | — | 3 | — | `results/design/s4_kl*.json` |

New code: `src/reward_drakes.py` (loads `reward_oracle_ft.ckpt`, tensors only, `weights_only=True`),
`src/guards4.py` (D-10 guards), `src/scorer_diag.py` (selection-pressure diagnostic),
`src/master_table.py` (cross-configuration table), `src/aim_summary.py` (both aims),
`tools/fetch_drakes_member2.py` (chunked zip member fetch with retry; v1 truncated silently at 96 MiB).
`src/design.py` patched for `reward_backend` and `kl_weight`; defaults reproduce f1/f2 bit-identically
(backup `src/design.py.bak_r3`).

Assets: `external/drakes_models/reward_oracle_ft.ckpt`, 2,758,725,779 B,
sha256 `f57a3c38715085aee7c6f76dc20a9ac6dadd0ea93d62a29d95f4d9f0e704eea1`.

Launchers: `run_final4.sh` (g1/g2), `run_final5.sh` (h1), `run_screen4.sh` (λ screen),
`run_drakes_tag.sh <tag> <max_round>` (frozen judges), `run_sj.sh`, `run_dm.sh`, `run_sdiag.sh`.

Rebuild every table from the raw results:
```
python src/master_table.py
python src/aim_summary.py --round f1=5 f2=4 g1=5 g2=5 h1=4
```

Headline: 3 of 5 configurations meet the per-seed C > B criterion; pooled over 15 paired units
C − B = +0.233 Pred-Activity (Wilcoxon p = 0.015), but B − A = −0.246 (p = 0.018) and C − A = −0.013
(p = 0.85). No configuration reaches DRAKES parity on all four metrics.
