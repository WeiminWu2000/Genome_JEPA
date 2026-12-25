# JEPA continued pre-training for enhancer design with GenomeOcean-100M

Primary report. One experiment, three models, four metrics, three paired seeds.

---

## 1. Question

Genomic language models are pretrained to predict the next piece of DNA. *JEPA-DNA*
(arXiv 2602.17162) argues they would learn better representations if they also had to predict their
own embedding of a masked-out region — a Joint-Embedding Predictive Architecture objective.

**Does adding JEPA to continued pre-training of an already-pretrained genomic model produce a better
sequence designer?**

Success criteria were written down before any result existed (`docs/PROTOCOL_DESIGN.md`). A negative
result was explicitly permitted.

## 2. Models

One pinned checkpoint, **GenomeOcean-100M**, Hugging Face revision
`44b24d0f3b2a6d5dd8a0113ebda51f1615374000`. 12 layers, hidden 768, 8 heads, RoPE θ = 1e6, 4,096-token
DNA BPE vocabulary.

| arm | definition |
|---|---|
| **A** | the original pretrained checkpoint, untouched |
| **B** | + continued next-token pre-training, 500M effective tokens |
| **C** | + continued next-token pre-training **and** JEPA, same tokens, same data order |

**B and C differ in exactly one thing: the JEPA loss.** Same initialisation, tokenizer, data order,
token budget, and paired seeds (0, 1, 2). Any B-vs-C difference is attributable to JEPA by
construction. JEPA costs **2.47×** the compute at equal tokens (944 vs 381 PFLOPs, 13.5 vs 7.7 GB).

CPT corpus: 2.7M 256-token windows, 561M effective tokens, from a DNABERT-2-derived corpus
re-tokenized with GenomeOcean's own BPE (sha256 `6a82424e…d9d6`).

### JEPA as implemented

Mask contiguous spans of the input; the online encoder produces a mean-pooled summary of what
remains; an EMA copy of the model (momentum 0.996 → 1.0, never updated by gradient) produces a
layer-normed summary of the **complete** sequence; a 4-layer bidirectional pre-norm predictor
(width 384, 2 heads, sincos positions, re-masking) maps the first to the second under a cosine loss.
VICReg variance and covariance terms guard against representation collapse. Masking ramps from 2–4
regions at 10–30% to 30–50% over training. 1,000 predictor-only warmup steps. **C keeps the
next-token objective at weight 1.0**, on a separate unmasked forward pass.

Four stated departures from the paper, each selected on validation data within a fixed budget:
mean pooling instead of the `[SEP]` aggregator (`[SEP]` was near-constant in this model); VICReg γ
set to the measured initial per-dimension std rather than 1; SGD at 5e-5 rather than 5e-6; constant
LR after warmup. **This is a JEPA-DNA-inspired adaptation to a causal backbone, not a reproduction
of the paper.** Full table in `docs/METHOD_SPEC.md`.

### Correctness

Twenty automated checks, all passing (`audit/tests.json`). The load-bearing ones: the causal model
never attends to future tokens; the JEPA target is unreachable from the masked context; the target
encoder receives no gradient and its EMA update is exact; padding enters neither loss nor pooling; a
resumed run matches an uninterrupted one numerically; no downstream label or evaluation path appears
anywhere in the trainer.

## 3. Task

Design 200 bp DNA sequences that act as strong enhancers in HepG2 liver cells — short stretches that,
placed near a gene, make the cell transcribe more of it. Benchmark from DRAKES (arXiv 2410.13643):
735,156 real human 200 bp sequences with measured HepG2 activity.

Scale: a natural sequence has median activity **0.11**; the natural top 0.1% average **6.27**;
DRAKES' published designed sequences reach **5.56**.

## 4. Data splits

Split by chromosome, then halve the training chromosomes at random (seed 3026):

| split | n | chromosomes | used for |
|---|---|---|---|
| **R** | 311,786 | 18 training chroms | domain adaptation; training the in-loop scorer |
| **O** | 311,787 | same chroms, disjoint sequences | training the two independent judges |
| dev | 49,393 | chr19, chr21 | checking scorers and judges |
| test | 62,190 | chr7, chr13 | the reference row in §7 |

**R and O share zero sequences — verified, reverse complements included.** This is why a judge cannot
inherit the blind spots of the scorer it checks. Provenance in `data/design_manifest.json`
(source sha256 `76e98147…`).

## 5. Method

Nine runs: 3 arms × 3 seeds. Identical procedure for all nine.

### 5.1 Domain adaptation

The arms were pretrained on whole genomes and have never seen this kind of 200 bp fragment. Each is
fine-tuned 2 epochs on R's 311,786 sequences — **sequences only, no activity labels** — with ordinary
next-token training, lr 3e-5, warmup 100, batch 128, AdamW (0.9, 0.95), weight decay 0.01, clip 1.0.

After this step the arms are indistinguishable: activity 0.13 / 0.15 / 0.16 for A / B / C, chromatin
accessibility 1.6 / 1.6 / 1.9%. They write ordinary DNA.

### 5.2 The design loop

Up to 10 rounds:

```
generate 30,000 sequences × 200 bp      (temperature 1.0, batch 500)
    ↓
score every one with a fixed reward model
    ↓
keep the best 2%  (600 sequences)
    ↓
continue next-token training on those 600   (5 epochs, lr 2e-5, warmup 20)
    ↓
repeat — the model is now likelier to produce sequences like them
```

The reward never flows back as a gradient; it only decides which of the model's own samples are
trained on. This is a **best-of-N distillation loop**, not reinforcement learning — which matters
when comparing against DRAKES, who backpropagate reward through a diffusion sampling chain.

**In-loop scorer** (`models/reward.pt`): a 3-layer strided convolutional network trained on R's
sequences and measured activities; test Pearson **0.691**. Deliberately not the model used to judge
the final result.

### 5.3 Stopping, decided before any final score

A loop like this fails in a way that looks like success: pushed far enough, the model stops designing
enhancers and starts exploiting the scorer. At round 15 ours emitted a single 12-mer repeated
sixteen times — `GCGCATGCGCAT…` — which the scorer rated **61.9** against a natural maximum of 7.1.

**The standard check does not catch it.** Per-sequence log-likelihood is the usual degradation test,
but a repeated 12-mer is trivially predictable, so its likelihood *rises*: the collapsed set scored
**+196 nats above** the starting point, and a one-sided test for likelihood *falling* passes it. We
wrote that one-sided guard ourselves (amendment D-6) and, applied literally, it selected a collapsed
set. Both the defect and the correction are in `docs/PROTOCOL_DESIGN.md` with timestamps.

**What works** is disagreement between two judges with different inductive biases, both trained on
split O, which the in-loop scorer has never seen:

- `oracle1`, a dilated convolutional network — test Pearson 0.717
- `oracle2`, a 6-mer ridge regression — test Pearson 0.627

They normally agree within 0.1; at full collapse they diverge by about 20.

**Five guards**, fixed in writing beforehand: two-sided |Δ log-likelihood| ≤ 20 nats; |oracle1 −
oracle2| ≤ 1.0; scorer − oracle1 ≤ 4.0; oracle1 median ≤ 7.137 (the natural top-0.1% level); valid
fraction ≥ 0.95.

**Reported round = the largest round at which all nine runs pass all five guards.** Here, **round 5**.
One rule applied to all three arms at once, so they are compared at equal optimisation pressure
rather than each at its own best moment. Every decision to this point used only `oracle1`, `oracle2`
and the dev split.

## 6. Evaluation

Only after configuration and round were frozen did we score with DRAKES' own published evaluation
models, used as they use them, 2,000 sequences per run, **once**:

| metric | what it measures |
|---|---|
| **Pred-Activity** | median HepG2 activity under `reward_oracle_eval.ckpt` (an Enformer) |
| **ATAC-Acc %** | fraction the chromatin-accessibility model says would open the DNA — a gene cannot be read while its DNA stays wound up, so this is a second and different requirement |
| **3-mer Corr** | do three-base frequencies match real high-activity sequences? |
| **JASPAR Corr** | scan 879 known transcription-factor motifs with FIMO; do hit counts match real high-activity sequences? |

The last two are brakes, not accelerators: they catch a model that reaches high activity by emitting
something unnatural that happens to fool the activity predictor.

---

## 7. Results

Round 5, mean ± sd over three paired seeds.

| model | Pred-Activity ↑ | ATAC-Acc % ↑ | 3-mer Corr ↑ | JASPAR Corr ↑ |
|---|---|---|---|---|
| **GenomeOcean (A)** | 5.248 ± 0.369 | 78.3 ± 5.7 | **0.896 ± 0.042** | **0.882 ± 0.009** |
| **GO + CPT (B)** | 5.089 ± 0.135 | 75.8 ± 8.8 | 0.880 ± 0.072 | 0.866 ± 0.009 |
| **GO + CPT + JEPA (C)** | **5.337 ± 0.080** | **79.0 ± 8.5** | 0.844 ± 0.053 | 0.855 ± 0.013 |
| *DRAKES (published)* | *5.560* | *91.9* | *0.886* | *0.910* |
| *natural, top 0.1%* | *6.266* | *78.7* | — | — |
| *natural, all* | *0.109* | *1.1* | *−0.094* | *−0.024* |

Per seed, Pred-Activity:

| | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| A | 5.066 | 5.005 | 5.672 |
| B | 5.142 | 4.936 | 5.190 |
| C | 5.315 | 5.270 | 5.425 |

Paired comparisons within this experiment:

| | per seed | mean | seeds won | paired t |
|---|---|---|---|---|
| **C − B** | +0.173 +0.334 +0.236 | **+0.247** | **3 / 3** | **p = 0.034** |
| C − A | +0.248 +0.264 −0.247 | +0.089 | 2 / 3 | p = 0.65 |
| B − A | +0.076 −0.070 −0.482 | −0.159 | 1 / 3 | p = 0.44 |

### 7.1 What the table shows

**The loop works.** Activity 0.14 → 5.2, accessibility 1.7% → 78%, in five rounds. At round 5 the
designed sequences sit at the level of the natural top 0.1%.

**JEPA beats plain continued pre-training.** C > B on activity by +0.247, on all three seeds,
p = 0.034. This was the pre-registered primary criterion, and it is met. The same holds on
accessibility: +3.2 points. C is also the most *stable* arm — its seed-to-seed sd is 0.080, against
0.369 for A and 0.135 for B.

**Continued pre-training on its own made things worse.** B is below A on both activity metrics
(−0.159 Pred-Activity, −2.5 points ATAC). Adding JEPA more than reverses that.

### 7.2 What the table does not show

**It does not show C > A.** The gap is +0.089 with p = 0.65, and A's seed 2 (5.672) beats every C
seed. Against the original checkpoint, C and A are not distinguishable in this experiment. The
separation the data support is **C > B**, not C > everything.

**C's lower naturalness scores are not a defect.** At the same round C has travelled further along
the activity-versus-naturalness trade-off. Interpolating all three arms to equal activity makes the
naturalness curves coincide: **JEPA buys speed along the curve, not a better curve.**

**No arm matches DRAKES.** Parity was defined in advance as all four metrics at once. Activity
reaches 96% of theirs and accessibility 86%; 3-mer and JASPAR are below. The comparison is also not
like-for-like: they backpropagate reward through a diffusion sampling chain, we do best-of-N
distillation on an autoregressive model.

### 7.3 How far this generalises: the variance is in the checkpoint, not the loop

The table above is one configuration at one round. Pushed harder -- a 750,000-sequence pool, eight
rounds, judged once -- both arms clear the published DRAKES activity figure: **C 6.363, B 6.676**
against 5.560. At that round C is *behind* B by 0.313, the opposite sign to §7.

Which of those signs means anything depends on how much a single run varies. Two things vary: the
design loop's own randomness, and which CPT checkpoint it starts from. Holding the checkpoints
fixed (`fin_B_s0`, `fin_C_s0`) and rerunning the loop with fresh loop seeds separates them:

| round 8, dev activity | C | B | C − B |
|---|---|---|---|
| loop seed 0 | 5.339 | 4.915 | +0.424 |
| loop seed 3 | 5.225 | 5.064 | +0.161 |
| loop seed 4 | 4.998 | 4.807 | +0.191 |
| | | | sd **0.144** |

C − B is positive in all 24 (round 1-8, replicate) cells. Across the three *CPT* seeds at the same
round the spread is **0.672**, and by round 10 it is **1.869** -- so 95% of the variance in C − B is
between checkpoints, and it grows without bound as the loop travels while the loop's own
contribution stays flat.

The six checkpoints are nonetheless indistinguishable by every intrinsic measure (500M, online
encoder, dev): GUE linear spans 0.0126 across all six, DRAKES Pearson 0.0021, bits/base 0.0068, and
`fin_C_s2` -- whose gap reaches −2.560 by round 10 -- sits mid-pack on all three. **The design loop
is a near-deterministic amplifier of checkpoint differences too small to measure directly.** A
single run is reproducible under reseeding while measuring a property of its one checkpoint.

Scored with the honest in-loop model across all three checkpoints, C − B is positive in **15 of 15**
cells over rounds 1-5 (mean +0.364, p = 0.10 at n = 3), where the loop is still below DRAKES, and in
**10 of 15** over rounds 6-10, which spans the crossing at round 8. The §7 result and the DRAKES
crossing sit two to three rounds apart on one axis, and the variance quadruples over that interval.

So §7's `p = 0.034` is real for that configuration and those three seeds, and it does not extend to
the high-activity regime: there, which checkpoint was drawn matters more than which objective
trained it. Protocol amendments D-36 and D-37; `tools/loop_replicates.py`.

### 7.4 Scope

Three seeds, one configuration of the design loop, 100M parameters, one task family. This
configuration is the one the pre-registered rule (amendment D-5, `docs/PROTOCOL_DESIGN.md`) selected
as primary before any final score existed. It is one experiment in a larger study; the result
reported here is the design result, and nothing here speaks to JEPA's effect on other downstream
uses of the representation.

## 8. Limitations

1. **Nothing was tested in a cell.** The activity and accessibility figures are model predictions;
   3-mer and JASPAR correlations measure resemblance to real high-activity sequences. None of this is
   biological function.
2. **Three seeds, and that is the binding limit.** C − B is consistent in sign across all three
   here, but §7.3 shows the between-checkpoint spread grows to 1.869 by round 10 while the loop's
   own spread stays at 0.144. Ranking two pre-training recipes by design-loop output needs far
   more CPT seeds than three; the checkpoints for more do not exist and would cost a full 500M-token
   CPT run each.
3. **One model scale, one task.** 100M parameters, 200 bp HepG2 enhancers. Nothing here supports a
   claim about JEPA in general.
4. **This is a JEPA-DNA-inspired adaptation**, with four stated departures from the paper (§2).
5. **The uniform-round rule couples the nine runs**, so one unstable run caps the whole experiment.
   Chosen for comparability across arms; it costs reach.
6. **Contamination of GenomeOcean's own pre-training corpus cannot be excluded.** We controlled our
   own leakage (exact 64-mer matching on either strand, 3.5% of the pool flagged and excluded) but
   have no visibility into what the base model saw.

## 9. Reproducing

```bash
GPU=0 bash scripts/train_cpt.sh fin_C_s0              # arm C, seed 0 (and fin_B_s0, seeds 1-2)
GPU=0 bash scripts/gpu.sh src/design_data.py          # splits R / O / dev / test
GPU=0 bash scripts/gpu.sh src/reward.py --which reward
GPU=0 CFG=f1 bash scripts/design_loop.sh A_0 B_0 C_0  # the loop in §5, seeds 1-2 likewise
GPU=0 bash scripts/gpu.sh src/screen_judge.py --runs 'runs_final/f1_*' --out results/design/f1_dev.json
python src/guards4.py --dev results/design/f1_dev.json --own results/design/own_f1.json \
                      --runs f1_A_s0 f1_A_s1 ... --out results/design/f1_guards.json
GPU=0 bash scripts/gpu.sh src/drakes_eval.py --runs 'runs_final/f1_*' \
                      --out results/design/drakes_f1.json --n 2000 --n_motif 640 --rounds 0 1 2 3 4 5
```

Rebuild the table from the committed results, no GPU needed:

```bash
python src/master_table.py        # -> results/tables/design_master.csv, 54 rows
```

Configuration `runs_final/f1_*/config.json` · loop `src/design.py` · scorer `src/reward.py` ·
judges `models/oracle{1,2}.pt` · guards `src/guards4.py` · scoring `src/drakes_eval.py` ·
results `results/design/drakes_f1.json`, `results/tables/design_master.csv` ·
protocol `docs/PROTOCOL_DESIGN.md` · method spec `docs/METHOD_SPEC.md`.
