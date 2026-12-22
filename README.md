# Genome-JEPA: Can JEPA improve DNA sequence design?

Does adding a **Joint-Embedding Predictive Architecture** objective to continued pre-training of
pretrained **GenomeOcean-100M** produce a better DNA sequence designer?


---

## Result

200 bp HepG2 enhancer design. Round 5, mean ± sd over three paired seeds, scored once with DRAKES'
own frozen evaluation models.

| model | Pred-Activity ↑ | ATAC-Acc % ↑ | 3-mer Corr ↑ | JASPAR Corr ↑ |
|---|---|---|---|---|
| **GenomeOcean (A)** | 5.248 ± 0.369 | 78.3 ± 5.7 | **0.896 ± 0.042** | **0.882 ± 0.009** |
| **GO + CPT (B)** | 5.089 ± 0.135 | 75.8 ± 8.8 | 0.880 ± 0.072 | 0.866 ± 0.009 |
| **GO + CPT + JEPA (C)** | **5.337 ± 0.080** | **79.0 ± 8.5** | 0.844 ± 0.053 | 0.855 ± 0.013 |
| *DRAKES (published)* | *5.560* | *91.9* | *0.886* | *0.910* |
| *natural, top 0.1%* | *6.266* | *78.7* | — | — |
| *natural, all* | *0.109* | *1.1* | *−0.094* | *−0.024* |

| paired comparison | per seed | mean | seeds won | paired t |
|---|---|---|---|---|
| **C − B** | +0.173 +0.334 +0.236 | **+0.247** | **3 / 3** | **p = 0.034** |
| C − A | +0.248 +0.264 −0.247 | +0.089 | 2 / 3 | p = 0.65 |

**JEPA beats plain continued pre-training** on activity (+0.247, every seed) and accessibility
(+3.2 points), and is by far the most stable arm (seed sd 0.080 against A's 0.369). Continued
pre-training on its own made things *worse* than the original checkpoint; JEPA more than reverses
that. **Against the original checkpoint, C and A are not distinguishable here** (p = 0.65) — the
separation the data support is C > B.

C's lower naturalness scores are not a defect: at the same round it has travelled further along the
activity-versus-naturalness trade-off, and interpolating the arms to equal activity makes those
curves coincide.

### A stronger design loop is running (results not in yet)

The loop above is limited by its in-loop scorer, not by its step size. A two-cell pilot
(`docs/PROTOCOL_DESIGN.md`, D-13) replaced our own CNN scorer with the DRAKES fine-tuned activity
model and raised selection pressure from 30,000 candidates / top 2% to 150,000 / top 0.4%. With the
weak scorer, extra pressure bought faster *reward hacking* and the safeguards stopped the run at
round 3; with the honest scorer the loop ran all ten rounds without ever tripping them.

The full nine-run matrix at that setting (`d15`) is in progress. **Its frozen-judge numbers are not
in this repository yet** — the DRAKES judge is run exactly once, at the reported round, after the
matrix completes. The code, the pre-registration and the safeguards for it are all here; only the
results are pending. Nothing in the table above depends on it.

## The three models

One pinned checkpoint, GenomeOcean-100M:

| arm | definition |
|---|---|
| **A** | the original pretrained checkpoint, untouched |
| **B** | + continued next-token pre-training, 500M effective tokens |
| **C** | + continued next-token pre-training **and** JEPA, same tokens, same data order |

B and C differ in exactly one thing — the JEPA loss. Same initialisation, tokenizer, data order,
token budget and paired seeds (0, 1, 2). JEPA costs **2.47×** the compute at equal tokens.
Implementation and the four stated departures from the paper: [`docs/METHOD_SPEC.md`](docs/METHOD_SPEC.md).

## Method in brief

Domain-adapt each arm on 311,786 real enhancer sequences (**sequences only, no labels**), then run a
best-of-N distillation loop: generate 30,000 × 200 bp → score with a fixed reward model → keep the
top 2% → continue next-token training on them → repeat. The reward never flows back as a gradient.

Stopping is decided before any final score by **five pre-registered guards**, and the reported round
is the largest at which all nine runs pass all five. Full method: [`reports/REPORT_MAIN.md §5`](reports/REPORT_MAIN.md).

**Why that matters:** pushed far enough, the loop stops designing enhancers and starts exploiting
the scorer — ours eventually emitted a single 12-mer repeated sixteen times, rated **61.9** against
a natural maximum of 7.1. The standard log-likelihood check *passes* that set, because degenerate
sequences are trivially predictable and their likelihood goes **up** (+196 nats). What catches it is
disagreement between two held-out scorers with different inductive biases. We wrote the broken
one-sided guard ourselves first; the defect and its correction are in
[`docs/PROTOCOL_DESIGN.md`](docs/PROTOCOL_DESIGN.md) with timestamps.

## Layout

```
src/        13 modules, listed below
configs/    training configurations for the six continued-pre-training runs
scripts/    gpu.sh (generic runner), train_cpt.sh, design_loop.sh,
            design_loop_strong.sh, drakes_judge.sh, finalize_strong.sh
tools/      chunked archive fetchers for large third-party assets
docs/       PROTOCOL_DESIGN.md (pre-registration + amendments), METHOD_SPEC.md
reports/    REPORT_MAIN.md
results/    design/ (per-run metric JSON)  tables/ (CSV)
audit/      tests.json — 20 correctness checks, all passing
```

| module | what it does |
|---|---|
| `common.py` | model loading, window data access, pooling, NTP loss, paths |
| `prepare.py`, `prepare_ext.py` | CPT corpus, decontamination, split manifests |
| `train.py` | continued pre-training for both arms (NTP, and NTP + JEPA) |
| `tests.py` | the 20 correctness checks |
| `design_data.py` | enhancer splits R / O / dev / test, zero-overlap verified |
| `reward.py` | the in-loop scorer and the two independent judges |
| `generate.py` | sampling with base-pair length control |
| `design.py` | the generate-score-retrain loop |
| `screen_judge.py` | validation judging — oracle1, oracle2, log-likelihood |
| `guards4.py` | the five pre-registered guards → the reported round |
| `design_metrics.py` | diversity, naturalness, memorisation |
| `drakes_eval.py` | the four frozen DRAKES metrics + App-Log-Lik |
| `master_table.py` | assembles `results/tables/design_master.csv` |
| `reward2.py` | the stronger in-loop scorer: a 3-model CNN ensemble |
| `reward_drakes.py` | in-loop scorer backed by DRAKES' fine-tuning model (never their eval judge) |
| `guards_b.py` | an alternative guard set, reported as secondary and never used to select |
| `aim_summary.py` | paired C−B / C−A / B−A statistics across configurations |

## Reproducing

The committed results rebuild the table above without a GPU:

```bash
python src/master_table.py        # -> results/tables/design_master.csv, 54 rows
```

End to end, with GPUs and the external assets in place:

```bash
python src/prepare.py                                   # CPT corpus and split manifests
python src/tests.py                                     # the 20 correctness checks
GPU=0 bash scripts/train_cpt.sh fin_C_s0                # and fin_B_s0, seeds 1-2
GPU=0 bash scripts/gpu.sh src/design_data.py            # enhancer splits
GPU=0 bash scripts/gpu.sh src/reward.py --which reward  # in-loop scorer; also oracle1, oracle2
GPU=0 bash scripts/design_loop.sh A_0 B_0 C_0           # the design loop, seeds 1-2 likewise
GPU=0 bash scripts/gpu.sh src/screen_judge.py   --runs 'runs_final/f1_*' --out results/design/f1_dev.json
GPU=0 bash scripts/gpu.sh src/design_metrics.py --runs 'runs_final/f1_*' --out results/design/own_f1.json
python src/guards4.py --dev results/design/f1_dev.json --own results/design/own_f1.json \
                      --runs f1_A_s0 f1_A_s1 f1_A_s2 f1_B_s0 f1_B_s1 f1_B_s2 \
                             f1_C_s0 f1_C_s1 f1_C_s2 --out results/design/f1_guards.json
GPU=0 bash scripts/gpu.sh src/drakes_eval.py --runs 'runs_final/f1_*' \
                      --out results/design/drakes_f1.json --n 2000 --n_motif 640 --rounds 0 1 2 3 4 5
```

The strengthened configuration, same splits and same judges:

```bash
GPU=0 bash scripts/design_loop_strong.sh C 0      # each arm A/B/C x seed 0/1/2
GPU=0 bash scripts/finalize_strong.sh             # guards -> reported round -> judge once -> tables
```

`finalize_strong.sh` includes only *complete* arm triples, reads the reported round out of the guard
output rather than taking it as an argument, and refuses to re-run the DRAKES judge if a verdict
file already exists.

Detach a long run with `setsid nohup bash scripts/... &`.

### External assets

Not included here, by size or licence. Point the code at your own copies:

```bash
export GJ_ROOT=/path/to/this/repo          # scripts resolve this themselves if unset
export GJ_BPE_DIR=/path/to/genomeocean-bpe-256-v1
export GJ_GUE_DIR=/path/to/gue
```

- **GenomeOcean-100M** — Hugging Face, revision `44b24d0f3b2a6d5dd8a0113ebda51f1615374000`,
  expected at `assets/GenomeOcean-100M-44b24d0`.
- **DRAKES** (arXiv 2410.13643) — the enhancer dataset and the `reward_oracle_eval.ckpt` and
  `binary_atac_cell_lines.ckpt` Enformers used for scoring.
  `tools/fetch_drakes_member2.py` extracts single members from the published archive with
  per-chunk retry.
- **JEPA-DNA** (arXiv 2602.17162) — the paper this adapts.

## Limitations

Nothing was tested in a cell — the activity and accessibility figures are model predictions, and the
3-mer and JASPAR correlations measure resemblance to real high-activity sequences, not biological
function. Three seeds, one loop configuration, 100M parameters, one task family. The comparison to
DRAKES is not like-for-like: they backpropagate reward through a diffusion sampling chain, we do
best-of-N distillation on an autoregressive model. Contamination of GenomeOcean's own pre-training
corpus cannot be excluded; we controlled only our own.
[`reports/REPORT_MAIN.md §8`](reports/REPORT_MAIN.md) has the full list.
