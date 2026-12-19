# How the f1 design result was produced

Method and results for one table: the three arms at the f1 configuration, reported round 5.
Everything here is one configuration of one experiment; the wider study is in `REPORT_FINAL.md`.

---

## 1. What the task is

Design 200 bp DNA sequences that act as strong enhancers in HepG2 liver cells — short stretches of
DNA that, placed near a gene, make the cell transcribe it more. The benchmark comes from DRAKES
(arXiv 2410.13643): 735,156 real human 200 bp sequences, each with a measured HepG2 activity.

A natural sequence has median activity 0.11. The top 0.1% of natural sequences average 6.27. DRAKES'
own designed sequences reach 5.56. That is the scale everything below sits on.

## 2. The three models being compared

One pinned checkpoint, GenomeOcean-100M revision `44b24d0f3b2a…`:

| arm | what it is |
|---|---|
| **A** | the original pretrained model, untouched |
| **B** | + continued next-token pre-training, 500M tokens |
| **C** | + continued next-token pre-training **and** JEPA, same 500M tokens, same data order |

B and C differ in exactly one thing — the JEPA loss. Same start, same data, same order, same seeds
(0, 1, 2). So any difference between B and C is attributable to JEPA, and any difference from A is
attributable to continued pre-training.

## 3. Splitting the data so nothing leaks

The 735,156 sequences were split by chromosome, then the training chromosomes were halved at random:

| split | n | chromosomes | used for |
|---|---|---|---|
| **R** | 311,786 | 18 training chroms | domain adaptation; training the in-loop scorer |
| **O** | 311,787 | same 18 chroms, disjoint sequences | training the two independent judges |
| dev | 49,393 | chr19, chr21 | checking the scorers and judges |
| test | 62,190 | chr7, chr13 | the reference row in the results table |

R and O were verified to share **zero** sequences. This matters: the model that drives the design
loop and the judges that decide when to stop were trained on different data, so a judge cannot
inherit the same blind spots as the scorer it is checking.

## 4. The design loop

Each of the 9 runs (3 arms × 3 seeds) does this:

**Step 1 — teach the model what enhancers look like.** The three arms were pretrained on whole
genomes; they have never seen this particular kind of 200 bp fragment. So each is fine-tuned for 2
epochs on R's 311,786 sequences — **sequences only, no activity labels**. Ordinary next-token
training, learning rate 3e-5, batch 128. The result is `adapted.pt`, the round-0 model.

At this point all three arms are indistinguishable: median activity 0.13 / 0.15 / 0.16 for A / B / C,
ATAC 1.6 / 1.6 / 1.9%. They generate ordinary-looking DNA, as expected.

**Step 2 — the generate-score-retrain loop**, repeated up to 10 times:

```
generate 30,000 sequences × 200 bp     (temperature 1.0, batch 500)
    │
score every one with a fixed reward model
    │
keep the best 2%  (600 sequences)
    │
continue next-token training on those 600, 5 epochs, lr 2e-5
    │
    └─> the model is now more likely to produce sequences like them; repeat
```

Nothing clever — the model is nudged, round after round, toward the part of its own output
distribution the scorer likes. This is why we call it a weak design loop rather than reinforcement
learning: the reward never flows back as a gradient, it only decides which of the model's own
samples get trained on.

**The scorer that drives the loop** (`models/reward.pt`) is a 3-layer convolutional network trained
on R's sequences and their measured activities. It gets Pearson 0.691 on the held-out test
chromosomes. It is deliberately not the model used to judge the final result.

## 5. Deciding when to stop — before looking at any final score

This is the part that matters most, because a loop like this can go wrong in a way that looks like
success.

**What goes wrong.** Push it far enough and the model stops designing enhancers and starts exploiting
the scorer. At round 15 our loop produced sequences that were a single 12-mer repeated 16 times —
`GCGCATGCGCAT…` — and the scorer rated them **61.9**, against a natural maximum of 7.1.

**Why the obvious check fails.** DRAKES use per-sequence log-likelihood to detect degradation. But a
repeated 12-mer is extremely easy to predict, so its likelihood goes **up**: our collapsed set scored
196 nats *above* the starting point. A test for likelihood dropping waves it straight through. We
wrote that test first (amendment D-6) and it selected a collapsed set; the defect and its correction
are in `PROTOCOL_DESIGN.md` with timestamps.

**What works.** Two independent judges with different inductive biases, both trained on split O,
which the scorer has never seen:

- `oracle1`, a dilated convolutional network (test Pearson 0.717)
- `oracle2`, a 6-mer ridge regression (test Pearson 0.627)

Normally they agree within 0.1. The moment a loop starts exploiting its scorer, they diverge sharply
— by about 20 at full collapse. Disagreement, not likelihood, is the reliable alarm.

**The five guards**, fixed in writing before any final score existed:

1. two-sided |Δ log-likelihood| ≤ 20 nats versus round 0
2. |oracle1 − oracle2| ≤ 1.0
3. scorer − oracle1 ≤ 4.0
4. oracle1 median ≤ 7.137 (the natural top-0.1% level)
5. valid output fraction ≥ 0.95

**The reported round** is the largest round at which **all nine runs** pass **all five** guards. For
f1 that is **round 5**. One rule, applied to all three arms at once, so they are compared at the same
degree of optimisation rather than each at its own best moment. Every decision up to here used only
`oracle1`, `oracle2` and the dev split.

## 6. Scoring — one pass, with models we never trained

Only after the configuration and round were frozen did we score with DRAKES' own published
evaluation models, used exactly as they do, 2,000 sequences per run:

| metric | what it measures |
|---|---|
| **Pred-Activity** | median HepG2 activity under DRAKES' `reward_oracle_eval.ckpt`, an Enformer |
| **ATAC-Acc %** | fraction the chromatin-accessibility model says would open up the DNA — a gene cannot be read while its DNA stays wound up, so this is a second, different requirement |
| **3-mer Corr** | do the three-base-letter frequencies match real high-activity sequences? |
| **JASPAR Corr** | scan 879 known transcription-factor binding motifs with FIMO; do the hit counts match real high-activity sequences? |

The last two are brakes, not accelerators. They catch a model that reaches a high activity score by
emitting something unnatural that happens to fool the activity predictor.

---

## 7. Results

f1, round 5, mean ± sd over three paired seeds.

| model | Pred-Activity ↑ | ATAC-Acc % ↑ | 3-mer Corr ↑ | JASPAR Corr ↑ |
|---|---|---|---|---|
| **GenomeOcean (A)** | 5.248 ± 0.369 | 78.3 ± 5.7 | **0.896 ± 0.042** | **0.882 ± 0.009** |
| **GO + CPT (B)** | 5.089 ± 0.135 | 75.8 ± 8.8 | 0.880 ± 0.072 | 0.866 ± 0.009 |
| **GO + CPT + JEPA (C)** | **5.337 ± 0.080** | **79.0 ± 8.5** | 0.844 ± 0.053 | 0.855 ± 0.013 |
| *DRAKES (published)* | *5.560* | *91.9* | *0.886* | *0.910* |
| *natural, top 0.1%* | *6.266* | *78.7* | *—* | *—* |
| *natural, all* | *0.109* | *1.1* | *−0.094* | *−0.024* |

Per seed, Pred-Activity:

| | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| A | 5.066 | 5.005 | 5.672 |
| B | 5.142 | 4.936 | 5.190 |
| C | 5.315 | 5.270 | 5.425 |

### How to read it

**Starting point.** After domain adaptation and before any reward signal, all three arms sit at
activity ~0.14 and ATAC ~1.7%. Five rounds later they are at ~5.2 and ~78%. The loop works; the
question is only whether the arms differ.

**C beats B on activity, consistently.** +0.248 Pred-Activity and +3.2 points of ATAC, and C is
ahead on all three seeds. This was the pre-registered primary criterion and it is met.

**But plain CPT made things worse.** B is below A on both activity metrics. Adding JEPA brings C back
to roughly where A already was — and A's seed 2 (5.672) beats every C seed, so **A and C are not
distinguishable here**; the +0.089 between them is smaller than the seed-to-seed spread. The only
separation the data support is C > B.

**C is slightly lower on the two naturalness metrics.** Not a defect of C's sequences but a
consequence of where it sits: at the same round it has travelled further along the activity-vs-
naturalness trade-off. Interpolating all three arms to equal activity makes the naturalness curves
coincide. **JEPA buys speed along the curve, not a better curve.**

**All four metrics are below DRAKES.** Activity reaches 96% of theirs, ATAC 86%. Parity was defined
in advance as all four at once; no arm reaches it.

### What this result does not show

- Nothing was tested in a cell. 3-mer and JASPAR correlations measure resemblance to real
  high-activity sequences, not biological function.
- Three seeds, one configuration. Four further configurations were run and are reported in
  `REPORT_FINAL.md`; pooled across all five, C − B = +0.233 (Wilcoxon p = 0.015), but B − A = −0.246
  (p = 0.018) and C − A = −0.013 (p = 0.85). The conclusion that JEPA repairs what CPT breaks rather
  than adding capability comes from that pooled view, and this table is consistent with it.
- The comparison to DRAKES is not like-for-like: they optimise by backpropagating reward through a
  diffusion sampling chain, we do generate-select-retrain on an autoregressive model.

---

## 8. Where everything is

Configuration `runs_final/f1_*/config.json` · runs and checkpoints `runs_final/f1_{A,B,C}_s{0,1,2}`
· loop `src/design.py` · scorer `src/reward.py`, `models/reward.pt` · judges `models/oracle1.pt`,
`models/oracle2.pt` · guards `src/guards4.py` · final scoring `src/drakes_eval.py` ·
results `results/design/drakes_f1.json`, `results/tables/design_master.csv` ·
protocol and amendments `PROTOCOL_DESIGN.md` · data provenance `data/design_manifest.json`
(source sha256 `76e98147…`, split seed 3026, R∩O = 0).
