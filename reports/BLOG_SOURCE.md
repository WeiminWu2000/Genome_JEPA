# Source material for a blog post

Everything a writer needs about this study: the question, the setup, what happened, the numbers,
the mistakes, and what may and may not be claimed. Self-contained — no other file required.

All numbers here are verified against the raw result files. The study ran 2026-12-17 to 2026-12-19.

---

# PART I — The setup

## 1. The question in one sentence

Pretrained genomic language models are trained to predict the next piece of DNA. A 2026 paper,
*JEPA-DNA* (arXiv 2602.17162), argues they would learn better internal representations if they also
had to predict their own representation of a masked-out region — a self-supervised objective called
a Joint-Embedding Predictive Architecture. **Does adding JEPA to continued pre-training of an
already-pretrained genomic model actually help?**

The honest framing matters here: we were not trying to show JEPA works. We were trying to find out,
with the success criteria written down in advance and a negative result explicitly allowed.

## 2. What JEPA is, in plain terms

Next-token prediction asks: *given this DNA so far, what is the next piece?* The model is graded on
reproducing exact letters, including all the parts of DNA that are effectively noise.

JEPA asks something different. Take a sequence, hide a few chunks of it, and have the model produce
a summary vector of what it can still see. Separately, run a slowly-updated copy of the model — the
"target encoder" — on the *complete* sequence and get its summary vector. Now train a small
predictor network to turn the first vector into the second.

The idea is that you are forced to predict *meaning* rather than *letters*. You cannot recover the
exact bases you hid, so the only way to do well is to encode what kind of region this is.

Two details make it work at all, and both matter later:
- The target encoder is a frozen-ish exponential moving average of the main model, updated with
  momentum ~0.996 and never by gradient. Without this the model can cheat by making all
  representations identical.
- A regulariser (VICReg) penalises the representation for losing variance across the batch, as a
  second guard against that same collapse.

## 3. The models

Everything starts from one pinned checkpoint: **GenomeOcean-100M**, Hugging Face revision
`44b24d0f3b2a6d5dd8a0113ebda51f1615374000`. A 12-layer Mistral-architecture causal language model,
hidden size 768, 8 heads, RoPE θ = 1e6, vocabulary 4,096 byte-pair tokens over DNA.

| arm | what it is |
|---|---|
| **A** | the original checkpoint, untouched |
| **B** | + continued next-token pre-training, 500M effective tokens |
| **C** | + continued next-token pre-training **and** JEPA, same 500M tokens, same data order |
| *Bcm* | equal-**compute** control: next-token only, 1.237 billion tokens — the same FLOPs as C |

**B and C differ in exactly one thing: the JEPA loss term.** Same initialisation, same tokenizer,
same data in the same order, same paired seeds (0, 1, 2). Everything else about the comparison is
held fixed by construction, not by hope.

Data: 2.7 million 256-token windows (561 million effective tokens) from a DNABERT-2-derived corpus
re-tokenized with GenomeOcean's own BPE, sha256 `6a82424e…d9d6`.

## 4. What JEPA cost

| | FLOPs | peak GPU memory | tokens/sec |
|---|---|---|---|
| B (NTP, 500M tokens) | 381 PFLOPs | 7.7 GB | 37,800 |
| **C (NTP + JEPA, 500M tokens)** | **944 PFLOPs** | **13.5 GB** | 30,900 |
| Bcm (NTP, 1.237B tokens) | 946 PFLOPs | 7.8 GB | 47,800 |

**JEPA is 2.47× the compute at equal tokens.** That is why Bcm exists: comparing B and C at equal
tokens flatters JEPA, so we also trained next-token-only to the same FLOPs. Any honest verdict has
to survive both comparisons.

## 5. Checking the implementation before believing anything

Twenty automated correctness checks, all passing (`audit/tests.json`). The ones that would have
invalidated the study if they failed:

- the causal model never attends to future tokens
- the JEPA target is genuinely unreachable from the masked context — no leakage
- the target encoder receives no gradient, and its EMA update is exact
- padding enters neither the loss nor any pooling operation
- a run resumed from checkpoint matches an uninterrupted run numerically
- no downstream label or evaluation data path appears anywhere in the trainer

That last one matters because the whole study depends on the evaluation being untouched by training.

## 6. Where the implementation departs from the paper — stated, not hidden

The official JEPA-DNA code targets masked bidirectional encoders. GenomeOcean is an autoregressive
causal model. Four adaptations were needed, each tuned on validation data within a fixed budget:

| | paper | ours | why |
|---|---|---|---|
| global representation | last `[SEP]` token | **mean over valid tokens** | `[SEP]` was nearly constant across sequences in this model |
| VICReg threshold γ | 1.0 | measured initial per-dimension std | the model's features are far from unit scale |
| learning rate | SGD 5e-6 | SGD 5e-5 | 10× — 5e-6 made no measurable progress in the budget |
| LR schedule | decayed | constant after warmup | |

Plus: NTP keeps weight 1.0 in C (the paper down-weights the LM loss for text), run as a separate
unmasked forward pass. The predictor is a 4-layer bidirectional pre-norm Transformer at half width
(384), 2 heads, with 1,000 predictor-only warmup steps before the backbone unfreezes.

**This is a JEPA-DNA-inspired adaptation, not a reproduction of the paper.** That distinction should
survive into any blog post. The first of those four changes turns out to matter enormously — see
Part IV.

---

# PART II — What we measured, and what came out

## 7. Representation quality: the headline number, and a threshold it missed

The pre-registered primary metric: frozen linear probes on four GUE benchmark tasks (two histone
marks, human transcription-factor binding, mouse promoters), averaged. Frozen means the model's
weights do not move; you train only a linear classifier on top. It measures what the representation
already contains.

The bar, written down before any test score existed: **C must beat B by at least +0.01 MCC on every
seed.**

| test metric | A | B | C |
|---|---|---|---|
| **GUE linear probe MCC** | 0.5610 | 0.5622 | **0.5642** |
| GUE MLP probe | 0.5670 | 0.5724 | **0.5792** |
| GUE few-shot, n=512 | 0.4617 | 0.4629 | **0.4678** |
| DRAKES HepG2 activity, Pearson | 0.5016 | 0.5079 | **0.5124** |
| DRAKES HepG2, Spearman | 0.4664 | 0.4714 | **0.4765** |
| DRAKES K562, Pearson | 0.4524 | 0.4633 | **0.4645** |
| DRAKES SK-N-SH, Pearson | 0.5263 | 0.5283 | **0.5339** |
| DRAKES HepG2 MLP, Pearson | 0.5201 | 0.5220 | **0.5315** |

**Nine of nine frozen-representation metrics give the same ordering: C > B > A.** Over 33
(metric, seed) units C beats B on 26 — sign test p = 0.0013. The direction is solid.

The magnitude is not. **C − B on the primary metric was +0.0029, +0.0030, +0.0002 — five times below
the +0.01 threshold, with one seed essentially zero.** Pre-registered verdict: **not supported.**

This is the first thing a blog should get right. A consistent sign and a real p-value are not the
same thing as an effect worth 2.47× the compute. Both halves are true at once.

## 8. Three places the ordering breaks

**Full fine-tuning reverses it completely.**

| | A | B | C |
|---|---|---|---|
| GUE full fine-tuning MCC | **0.6439** | 0.6216 | 0.5981 |

C is worse on every seed (−0.0160, −0.0132, −0.0410 against B). Continued pre-training costs 2.2 MCC
points when you tune the whole network; JEPA costs another 2.4 on top. **The frozen-probe gain is
+0.003 and the fine-tuning loss is −0.046 — an order of magnitude larger.**

A plausible reading, supported by the diagnostics: effective rank falls monotonically
A 43.8 → B 32.1 → C 28.7. The representation is being concentrated into fewer directions. A linear
probe benefits if those happen to be the useful ones; full fine-tuning, which can use everything,
loses. The VICReg variance hinge never once activated during training, so this is not collapse in
the sense the regulariser guards against — but the trend is real.

**Language modelling: continued pre-training helps, JEPA gives a third of it back.**

| | A | B | C |
|---|---|---|---|
| bits per base (lower better) | 1.8267 | **1.8060** | 1.8125 |

C is 0.35% worse than B but still better than A, so no capability was lost against the starting
point.

**Equal compute erases the gain on the primary metric.**

| | A | B (500M) | C (500M) | **Bcm (1.24B, = C's FLOPs)** |
|---|---|---|---|---|
| GUE linear probe | 0.5610 | 0.5622 | 0.5642 | **0.5651** |
| LM bits/base | 1.8267 | 1.8060 | 1.8125 | **1.8063** |
| DRAKES HepG2 Pearson | 0.5016 | 0.5079 | **0.5124** | 0.5084 |
| GUE MLP probe | 0.5670 | 0.5724 | **0.5792** | 0.5577 |

**Spend JEPA's compute budget on more next-token training instead, and you match it on the primary
metric and beat it at language modelling.** JEPA keeps an edge on activity prediction (+0.0037
Pearson) and the MLP probe (+0.0122). Bcm is one seed, so it cannot settle that edge — but it
settles the primary metric.

## 9. Unconditional generation

Can these models write plausible DNA from scratch? Sample 1,000 bp sequences and compare 6-mer
frequency distributions to held-out natural sequence (Jensen-Shannon divergence, lower is better):

| | 6-mer JSD | GC content | valid output fraction |
|---|---|---|---|
| A | 0.1729 | 0.577 | 0.68 |
| B | **0.00193** | 0.400 | 0.84 |
| C | 0.00213 | 0.406 | 0.79 |
| natural floor | 0.00130 | 0.403 | — |

**Continued pre-training improves distribution match by two orders of magnitude.** The original
model generates DNA at 57.7% GC — wildly unlike the genome's 40%. Both CPT arms fix this almost
completely. JEPA is 10% worse than NTP here and produces slightly fewer valid outputs.

Memorisation of training data at ≥100 bp exact match: A 0%, B 0.18%, C 0.30%. For scale, natural
sequences match each other at that length 14.6% of the time. Nothing alarming, and worth saying
plainly: **not detecting memorisation is not proof there is none.**

---

# PART III — The design experiment

The representation result was a near-null. The obvious question: does the small difference show up
on a task anyone cares about?

## 10. The task

Design 200 bp DNA sequences that act as strong enhancers in HepG2 liver cells — short stretches that,
placed near a gene, make the cell transcribe more of it. The benchmark comes from DRAKES
(arXiv 2410.13643): 735,156 real human 200 bp sequences with measured HepG2 activity.

Scale: a natural sequence has median activity 0.11. The natural top 0.1% average 6.27. DRAKES'
published designed sequences reach 5.56.

## 11. Preventing leakage

Split by chromosome, then halve the training chromosomes at random (seed 3026):

| split | n | chromosomes | used for |
|---|---|---|---|
| **R** | 311,786 | 18 training chroms | domain adaptation; training the in-loop scorer |
| **O** | 311,787 | same chroms, disjoint sequences | training two independent judges |
| dev | 49,393 | chr19, chr21 | checking scorers and judges |
| test | 62,190 | chr7, chr13 | the reference row in results |

**R and O share zero sequences — verified, reverse complements included.** This is the structural
reason a judge cannot inherit the blind spots of the scorer it is checking.

## 12. The loop

Each of 9 runs per configuration (3 arms × 3 seeds):

**Step 1, domain adaptation.** The three arms were pretrained on whole genomes and have never seen
this kind of 200 bp fragment. Each is fine-tuned 2 epochs on R's 311,786 sequences — **sequences
only, no activity labels** — with ordinary next-token training, lr 3e-5, batch 128.

After this, the arms are indistinguishable: activity 0.13 / 0.15 / 0.16, chromatin accessibility
1.6 / 1.6 / 1.9%. They write ordinary DNA.

**Step 2, generate-score-retrain**, up to 10 rounds:

```
generate 30,000 sequences × 200 bp      (temperature 1.0)
    ↓
score all of them with a fixed reward model
    ↓
keep the best 2%  (600 sequences)
    ↓
continue next-token training on those 600, 5 epochs, lr 2e-5
    ↓
repeat — the model is now more likely to produce sequences like them
```

Deliberately simple. The reward never flows back as a gradient; it only decides which of the model's
own samples get trained on. This is a *weak* design loop, not reinforcement learning, and the
difference matters when comparing to DRAKES.

## 13. The part that is easy to get wrong

Push a loop like this far enough and the model stops designing enhancers and starts exploiting the
scorer. At round 15 ours produced sequences that were a single 12-mer repeated sixteen times —
`GCGCATGCGCAT…` — and the scorer rated them **61.9**, against a natural maximum of 7.1.

**The obvious check fails.** DRAKES use per-sequence log-likelihood to detect degradation. But a
repeated 12-mer is trivially predictable, so its likelihood goes **up**: our collapsed set scored
**196 nats above** the starting point. A one-sided test for likelihood *falling* waves it straight
through.

This was our own bug first. The guard was written one-sided (protocol amendment D-6) and, applied
literally, selected a collapsed set as a valid result. Both the defect and the correction are in the
protocol with timestamps, which is the only reason it can be reported as a finding rather than
quietly fixed.

**What works instead.** Two judges with different inductive biases, both trained on split O, which
the in-loop scorer has never seen:

- `oracle1`, a dilated convolutional network (test Pearson 0.717)
- `oracle2`, a 6-mer ridge regression (test Pearson 0.627)

Normally they agree within 0.1. The moment a loop starts exploiting its scorer they diverge — by
about 20 at full collapse. **Disagreement between differently-biased judges is the reliable alarm;
likelihood is not.**

Five guards, fixed in writing before any final score existed: two-sided |Δ log-likelihood| ≤ 20;
|oracle1 − oracle2| ≤ 1.0; scorer − oracle1 ≤ 4.0; oracle1 median ≤ 7.137 (natural top-0.1% level);
valid fraction ≥ 0.95. The **reported round** is the largest round at which *all nine runs* pass
*all five* — one rule for all three arms, so they are compared at equal optimisation pressure rather
than each at its own best moment.

## 14. Scoring, once

Only after configuration and round were frozen did we score with DRAKES' own published evaluation
models, 2,000 sequences per run:

| metric | what it measures |
|---|---|
| **Pred-Activity** | median HepG2 activity under DRAKES' `reward_oracle_eval.ckpt` (an Enformer) |
| **ATAC-Acc %** | fraction the chromatin-accessibility model says would open the DNA — a gene cannot be read while its DNA stays wound up, so this is a second and different requirement |
| **3-mer Corr** | do three-base frequencies match real high-activity sequences? |
| **JASPAR Corr** | scan 879 known transcription-factor binding motifs with FIMO; do hit counts match real high-activity sequences? |

The last two are brakes, not accelerators: they catch a model that reaches high activity by emitting
something unnatural that happens to fool the activity predictor.

## 15. The headline design table

Configuration f1, reported round 5, mean ± sd over three paired seeds.

| model | Pred-Activity ↑ | ATAC-Acc % ↑ | 3-mer Corr ↑ | JASPAR Corr ↑ |
|---|---|---|---|---|
| **GenomeOcean (A)** | 5.248 ± 0.369 | 78.3 ± 5.7 | **0.896 ± 0.042** | **0.882 ± 0.009** |
| **GO + CPT (B)** | 5.089 ± 0.135 | 75.8 ± 8.8 | 0.880 ± 0.072 | 0.866 ± 0.009 |
| **GO + CPT + JEPA (C)** | **5.337 ± 0.080** | **79.0 ± 8.5** | 0.844 ± 0.053 | 0.855 ± 0.013 |
| *DRAKES (published)* | *5.560* | *91.9* | *0.886* | *0.910* |
| *natural, top 0.1%* | *6.266* | *78.7* | — | — |
| *natural, all* | *0.109* | *1.1* | *−0.094* | *−0.024* |

Per seed, Pred-Activity: A 5.066 / 5.005 / 5.672 · B 5.142 / 4.936 / 5.190 · C 5.315 / 5.270 / 5.425.

Four readings, all of which belong in a blog:

1. **The loop works.** 0.14 → 5.2 activity, 1.7% → 78% accessibility, in five rounds.
2. **C beats B on all three seeds.** The pre-registered primary criterion, met.
3. **But plain CPT made things worse** (B below A), and **A's seed 2 beats every C seed** — A and C
   are not distinguishable here. The only separation the data support is C > B.
4. **C's lower naturalness scores are not a defect.** At the same round it has travelled further
   along the activity-vs-naturalness trade-off. Interpolate all three arms to equal activity and the
   naturalness curves coincide. **JEPA buys speed along the curve, not a better curve.**

## 16. Five configurations, because one is not evidence

The loop has knobs. Rather than report the one that looked best, every configuration run was
reported, and the protocol said so before the last two ran.

| config | in-loop reward (test Pearson) | KL anchor | reported round | C > B on every seed |
|---|---|---|---|---|
| f1 | our weak CNN (0.691) | — | 5 | **yes** (+0.173 +0.334 +0.236) |
| f2 | our ensemble (0.788) | — | 4 | **yes** (+0.596 +0.435 +0.159) |
| g1 | DRAKES `reward_oracle_ft` (0.856) | — | 5 | no, 2/3 (−0.247 +0.276 +0.277) |
| g2 | DRAKES `reward_oracle_ft` | λ = 0.02 | 5 | **yes** (+0.577 +0.375 +0.024) |
| h1 | our ensemble (0.788) | λ = 0.02 | 4 | no, 2/3 (+0.161 +0.576 −0.464) |

**3 of 5 meet the per-seed criterion.** Both failures are single-seed reversals; the means stay
positive (g1 +0.102, h1 +0.091).

Pooling all 15 paired (configuration, seed) units:

| | mean | units > 0 | Wilcoxon p |
|---|---|---|---|
| **C − B, Pred-Activity** | **+0.233** | **13 / 15** | **0.015** |
| **C − B, ATAC-Acc** | **+6.56** | **12 / 15** | **0.030** |
| C − B, 3-mer | +0.010 | 6 / 15 | 0.76 |
| C − B, JASPAR | +0.006 | 7 / 15 | 0.76 |
| **B − A, Pred-Activity** | **−0.246** | 5 / 15 | **0.018** |
| **C − A, Pred-Activity** | **−0.013** | 6 / 15 | **0.85** |

**This is the single most important result in the study.** Continued pre-training measurably damages
design performance. JEPA repairs that damage almost exactly. It does not get you past the model you
started with.

---

# PART IV — Three things that surprised us

## 17. DRAKES' published number is largely self-graded

DRAKES ship two Enformer checkpoints: `reward_oracle_ft.ckpt` drives their fine-tuning loop,
`reward_oracle_eval.ckpt` scores the result. We measured the agreement between them on held-out
sequences: **Pearson 0.944, Spearman 0.936.**

Their 5.560 is obtained by optimising against a model that correlates 0.94 with the judge that
scores it. Ours was not — which is part of why ours was lower, and the clean way to remove the
asymmetry was to switch our loop to their `ft` model. We did. That is configuration g1.

This is not an accusation; it is a property of their setup that their own file naming makes visible,
and the same caveat then applies to our g1 and g2 numbers. It does mean any "X vs DRAKES" comparison
in the literature is comparing against a partly self-graded number.

## 18. The most accurate reward model was the worst one to optimise against

Switching to DRAKES' `ft` model made our results **worse**: activity 3.7–4.2 instead of 5.1–5.3.

The diagnostic is clean. Take one fixed pool of 30,000 generated sequences. Let each scorer pick its
own top 2%. Judge the picks with the independent oracles:

| scorer | accuracy on natural sequences | oracle1 score of its top 2% | lift over the pool |
|---|---|---|---|
| our weak CNN | 0.691 | 6.071 | **+3.518** |
| our ensemble | 0.788 | 6.144 | **+3.591** |
| DRAKES `ft` | **0.856** | 5.158 | +2.605 |

Reproduced on three independent pools; the scorers' selections overlap only 24–30%, so they really
are picking different sequences.

**The model that ranks natural sequences best is the worst at picking winners out of generated
ones.** It loses about one activity unit per round, which compounds across rounds. Accuracy on the
training distribution did not predict usefulness as a selection signal off it.

Could our oracles be biased toward our own scorers, both coming from one dataset? The DRAKES eval
judge rules that out as the whole story: it correlates 0.944 with `ft`, so any bias it carries runs
the *other* way, and it still scored our earlier sequences higher.

## 19. A validation-selected improvement that did not transfer

DRAKES' own ablation shows their KL regulariser is what buys their better trade-off curve: remove it
and activity rises to 6.434 while 3-mer collapses to 0.314 and JASPAR to 0.535. Our loop had no such
anchor, so we added one.

The λ screen — one run, arm B seed 0, judged on validation — found λ = 0.02 improved the 6-mer
frontier by **11%** at matched activity. By the pre-registered rule that was sufficient, so the full
9-run configuration ran.

At full scale the effect was **3.5%** on the same validation axis, and **absent entirely** on the
frozen test metrics: g2's 3-mer frontier is slightly *below* g1's. A single-run screen overestimated
an effect threefold. The pre-registered replication at nine runs is the only reason we know.

**And no loop variant moved the trade-off curve at all:**

| at equal Pred-Activity 4.0 | ATAC % | 3-mer | JASPAR |
|---|---|---|---|
| f1 | 63.5 | 0.944 | 0.874 |
| f2 | 62.8 | 0.951 | 0.903 |
| g1 | 65.0 | 0.876 | 0.896 |
| g2 | 63.6 | 0.852 | 0.897 |
| h1 | 61.7 | 0.955 | 0.884 |
| **DRAKES at 5.56** | **91.9** | 0.886 | 0.910 |

Reward-model accuracy, reward-model identity, KL anchor — none of them lift the curve. More rounds
travel along it. The remaining differences from DRAKES are the optimiser (they backpropagate reward
through a diffusion sampling chain; we generate-select-retrain) and the model class. We did not test
those, and that is the obvious next experiment.

## 20. Reward hacking, quantified

The in-loop scorer's bias against the independent oracle, at the reported round:

| in-loop reward | scorer − oracle | what happens if you keep going |
|---|---|---|
| weak CNN (0.691) | **+1.8 to +3.2** | collapses to a repeated 12-mer by round 12–15 |
| DRAKES `ft` (0.856) | +0.5 to +0.6 | 3 of 9 runs collapse at rounds 6–8 |
| our 3-model ensemble (0.788) | **−0.1 to −1.5** | never overestimates; exceeds natural maximum activity |

An ensemble of three independently-seeded models is both the best selector and the only one that
never inflates. A generator has to fool all three at once.

---

# PART V — What can and cannot be claimed

## 21. The verdict

**JEPA continued pre-training is not supported as an improvement to GenomeOcean-100M.**

- **Representation** (pre-registered primary): not supported. +0.003 GUE MCC against a +0.01
  threshold, worse full fine-tuning, worse language modelling than NTP.
- **Design**: a real but small effect over NTP — +0.233 Pred-Activity, p = 0.015 over 15 paired
  units — which amounts to **repairing damage that NTP continued pre-training itself causes**. C does
  not beat A (p = 0.85).
- **Parity with DRAKES**: not reached by any configuration. Parity was defined in advance as all four
  metrics at once; 0 of 15 arm-configuration combinations reach it. Best singles: activity 5.337
  (96% of theirs), 3-mer 0.972 (above theirs) — never together.

If the goal is design performance on this task, **use the original checkpoint**. If continued
pre-training is required for some other reason, adding JEPA recovers what it costs, at 2.47× compute.

## 22. Limitations a blog must not drop

1. **Nothing was tested in a cell.** 3-mer and JASPAR correlations measure resemblance to real
   high-activity sequences. They are not biological function, and the activity numbers are model
   predictions, not measurements.
2. **Three seeds.** The 15 paired units come from five loops sharing a domain-adaptation step and a
   common structure. They are not fully independent.
3. **One model scale, one task family.** 100M parameters, 200 bp HepG2 enhancers. Nothing here
   supports any claim about JEPA in general, or about larger models.
4. **The uniform-round rule couples runs**, so one unstable run caps a whole configuration. Chosen
   for comparability across arms; it costs reach.
5. **Contamination of the base model's own pre-training cannot be excluded.** We controlled our own
   leakage (exact 64-mer matching on either strand, 3.5% of the pool flagged and excluded) but have
   no visibility into what GenomeOcean saw originally.
6. **This is a JEPA-DNA-inspired adaptation**, with four stated departures from the paper. A negative
   result here is evidence about this adaptation at this scale, not about the paper's method.
7. **The user stated a preferred outcome** before the last two configurations ran. It was recorded in
   the protocol as a bias risk, and every lever that could have produced it — configurations, λ
   candidates, guards, reported-round rule, parity definition — was fixed in writing beforehand. The
   preference was partly met and partly not.

## 23. An open thread

The JEPA training logs show the objective barely moved: cosine between the predictor's output and
the target went from **0.877 to 0.908** over 500M tokens.

A first diagnostic suggests why. The mean-pooled representation space is extremely anisotropic:
**two completely unrelated sequences already sit at cosine 0.78–0.87.** Most of a representation
vector is a shared direction carrying no sequence-specific information, so cosine similarity is a
weak training signal, and mean-pooling over ~200 tokens is barely perturbed by masking 20–37% of
them. Recall from §6 that mean-pooling was *our* substitution for the paper's `[SEP]` aggregator.

**This is a hypothesis, not a result.** The centred-signal measurement that would confirm it was
started and stopped; it is not finished. A blog may state it as the leading candidate explanation
and should not state it as established.

---

# PART VI — Reference

## 24. Numbers worth quoting

| | |
|---|---|
| JEPA compute premium | **2.47×** (944 vs 381 PFLOPs) |
| GUE linear probe, C − B | +0.0029 / +0.0030 / +0.0002 (threshold was +0.01) |
| Frozen-metric ordering | **C > B > A on 9 of 9**, sign test p = 0.0013 |
| Full fine-tuning | A 0.6439 > B 0.6216 > C 0.5981 — reversed |
| Equal-compute control on primary metric | Bcm 0.5651 vs C 0.5642 — **gain erased** |
| Design, pooled C − B | **+0.233**, 13/15 units, p = 0.015 |
| Design, pooled B − A | **−0.246**, 5/15 units, p = 0.018 |
| Design, pooled C − A | −0.013, 6/15, p = 0.85 — **no difference** |
| DRAKES ft vs eval agreement | **Pearson 0.944** |
| Best selector vs most accurate scorer | +3.591 (ens, 0.788) vs +2.605 (ft, 0.856) |
| Collapsed set log-likelihood | **+196 nats above baseline** — a one-sided test passes it |
| Collapse signature | one 12-mer repeated 16× scored **61.9** vs natural max 7.1 |
| λ screen effect, 1 run → 9 runs | 11% → 3.5%, and zero on frozen metrics |
| Total design compute | ~18.2 GPU-hours, 45 runs |

## 25. Story beats, in a possible order

1. A plausible idea with a paper behind it, tested properly instead of advocated.
2. The ordering comes out right — C > B > A on nine of nine frozen metrics — and it is still a null,
   because the size is five times below the bar set in advance.
3. Spend the same compute on plain next-token training and you match it. That is the sentence that
   decides the headline.
4. The design experiment finds a real effect, and then the right control shows what it is: JEPA is
   undoing harm that continued pre-training caused. There is no net gain over doing nothing.
5. Along the way: a reward model gets gamed into emitting `GCGCATGCGCAT…` and the standard check
   says it is fine, *because* collapse makes text more predictable — and we wrote that broken check
   ourselves first.
6. The most accurate reward model turns out to be the worst one to optimise against.
7. A validation-selected improvement shrinks threefold at scale and vanishes on the test metrics.
8. The honest ending: not supported, here is exactly what would be needed to change that, and here
   is the leading hypothesis for why — unconfirmed.

## 26. Where everything lives

Reports `REPORT.md` (round 1), `REPORT_DESIGN.md`, `REPORT_DESIGN_R3.md`, `REPORT_FINAL.md`
(all five configurations), `REPORT_CBA.md` (the C > B > A re-cut), `REPORT_F1_METHOD.md`
(method for the headline table).

Protocols `PROTOCOL.md`, `PROTOCOL_DESIGN.md` (amendments D-1 … D-11, each timestamped before the
work it governs). Method spec `METHOD_SPEC.md`. Index `EXPERIMENTS.md`. Audit `audit/tests.json`.

Tables `results/tables/design_master.csv` (252 rows: every configuration, run and scored round),
`selected_evals.csv`, `paired_units.csv`, `aim_summary.json`, `compute.csv`, `generation.csv`,
`results/design/scorer_diag.json`.

Rebuild every design table:
```
python src/master_table.py
python src/aim_summary.py --round f1=5 f2=4 g1=5 g2=5 h1=4
```
