# Pre-registered protocol, round 2: enhancer sequence design with the A / B / C generators

Frozen 2026-12-18 10:05 CST, before any design, reward-model or oracle result existed. Round 1's test results were
already known when this was written; they are stated in "Prior expectation" below so that the reader can see what
was known. Nothing in round 2 reuses round 1's test splits for fitting. Amendments are appended with a timestamp
and a reason and never use a round-2 design result.

This round is an **adaptation, not a reproduction of DRAKES** (arXiv 2410.13643). DRAKES fine-tunes a discrete
diffusion model by back-propagating a reward through the sampling chain. A/B/C are autoregressive models, and
round 1 excluded diffusion conversion, so the design loop here is a different algorithm (best-of-N distillation).

## Question
Does the JEPA-augmented continued pre-training (C) give a better **generator prior for enhancer design** than
NTP-only continued pre-training (B) or the original model (A), when all three optimise one identical reward?

The JEPA model is tested in the **generator** role only. The reward model is fixed and shared, and is built from
sequence alone, so no arm optimises a different target. Whether C's slightly better activity *predictor*
(round 1: +0.005 HepG2 test Pearson) helps as a *reward model* is a separate question and is not tested here.

## Prior expectation (recorded before running)
Round 1 found C − B = +0.005 HepG2 test Pearson, +0.003 mean GUE test MCC, worse full fine-tuning (−0.014),
+0.4% LM bits/base and a 6-mer JSD slightly over the pre-set generation limit. On that evidence the expected
design effect is small or null, and a null result is the most likely outcome. This round is run to measure it,
not to find a win.

## Models (generators)
- **A**: original GenomeOcean-100M @ `44b24d0…`.
- **B**: `runs/fin_B_s{0,1,2}/ckpt_500000000.pt`, **online** network (the one carrying the LM head).
- **C**: `runs/fin_C_s{0,1,2}/ckpt_500000000.pt`, **online** network.
- Pairing: design seed s uses B seed s and C seed s; A is a single model run under the three design seeds, so its
  spread measures design-loop noise alone.

## Data
Source: `external/drakes/dataset.csv.gz` (Gosai et al. MPRA, 735,156 sequences of 200 bp, labels log2FC in HepG2,
K562, SK-N-SH), the same file and the same chromosome grouping as round 1.
- test chromosomes chr7 + chr13 (62,190) and dev chromosomes chr19 + chr21 (49,393) keep their round-1 meaning.
- The 623,573 train-chromosome sequences are split **at random, disjointly**, by `default_rng(3026)` into
  - **R** (half): trains the reward model, and is the only text the generators are adapted on;
  - **O** (half): trains the evaluation oracles, and is never shown to a generator or to the reward model.
- Labels are used only to fit the reward model and the oracles. No generator ever sees a label.

## Reward model (fixed, shared by all arms)
One-hot CNN on the 200 bp sequence predicting HepG2 log2FC, trained on **R**, early-stopped on the dev chromosomes.
It is frozen before the first design run and is identical for A, B and C.

## Evaluation oracles (never used inside the design loop)
- **Oracle 1 (primary)**: a CNN with a different architecture, width, kernel sizes and seed, trained on **O**.
- **Oracle 2 (independent check)**: ridge regression on 6-mer counts, trained on **O**. Linear in k-mer space, so a
  very different inductive bias from both CNNs.
Both are frozen before the first design run. Their accuracy on the test chromosomes is reported.

## Design loop (identical for every arm and seed)
1. **Domain adaptation**: continued NTP on R's sequences only (no labels), fixed token budget, identical
   hyperparameters for all arms. Needed because A/B/C are genome-wide models while DRAKES' generator was
   pre-trained on these enhancer sequences; without it the three arms sample far off this distribution.
2. **Round 0**: generate N sequences; this is the adapted prior (best-of-N without any reward training).
3. **Rounds 1..3**: generate N sequences, drop non-ACGT, score with the reward model, keep the top 10%, and
   continue NTP training of the generator on that subset for a fixed number of steps.
4. **Final**: generate N sequences from the round-3 generator.
Sampling is the round-1 protocol: prompt [CLS], temperature 1.0, no top-k/top-p, 200 bp by prefix cropping.
N, the sampling seeds, the selection fraction, the number of rounds and every optimiser setting are the same for
all arms and are fixed here.

## Metrics
**Primary**: median Oracle-1 predicted HepG2 activity over the full final generated set (not a top-k slice, so
there is no selection effect), per arm and seed.

Secondary and diagnostic:
- median Oracle-1 activity of the top 1,000 designed sequences;
- Oracle-2 activity (independent check);
- **reward − oracle gap**: mean reward-model score minus mean Oracle-1 score. A gap that grows with design rounds
  is reward hacking, and a larger gap for one arm makes its reward gain untrustworthy;
- diversity: mean pairwise 8-mer Jaccard, distinct 8-mer fraction;
- naturalness: 6-mer JSD to the natural test-chromosome sequences, and NLL per base under A (fixed reference);
- memorization: fraction of designed sequences with a ≥100 bp exact match to R, and to the CPT pool;
- reference scale: Oracle-1 activity of the natural test-chromosome sequences (median, and median of their top 10%).

## Success criterion (fixed before any result)
"JEPA gives a better design prior in this setting" requires **all** of:
1. C > B on the primary metric in **every** one of the three paired seeds;
2. C's reward − oracle gap no larger than B's by more than 2 × (seed SD of B);
3. C no worse than B by more than 2 × (seed SD of B) on diversity, 6-mer JSD to natural, and memorization;
4. the same sign on Oracle 2;
5. no leakage or unfairness found.
Anything less is reported as "not supported". A win on the reward model alone, without Oracle 1 and Oracle 2,
is reported as reward hacking, not as a design gain.

## Limitations to state in the report regardless of outcome
- The reward model and both oracles are fit to the **same MPRA assay**. Agreement between them constrains
  reward hacking against *that model*, not against the assay's shared biases. None of this establishes biological
  function; there is no wet-lab validation.
- The design algorithm (best-of-N distillation) is not DRAKES' algorithm, so these numbers are not comparable to
  the published DRAKES results.
- Domain adaptation on a common corpus may itself erase differences between A, B and C. If the three arms converge,
  that is a finding about the pipeline, not evidence that the continued pre-training was equivalent.
- Single assay, single cell line (HepG2) for the primary metric.

## Amendments
- **2026-12-18 10:35 CST (D-1, concrete settings; no design, reward or oracle result existed yet).** The protocol
  fixed the loop's settings "here" without numbers. They are, identically for every arm and seed
  (`src/design.py DEFAULTS`, copied into each run's `config.json`):
  - domain adaptation: 2 epochs over split R (311,786 sequences, ~13.1M tokens/epoch), AdamW lr 3e-5,
    betas (0.9, 0.95), weight decay 0.01 on ≥2-D tensors, 100 warmup steps then constant, grad-clip 1.0, batch 128;
  - rounds: 3; N = 30,000 samples per generation; selection = top 10% by reward (3,000 sequences);
  - per-round training: 5 epochs over the selected set, AdamW lr 2e-5, 20 warmup steps, otherwise as above,
    with a fresh optimizer each round;
  - sampling: round-1 protocol, prompt [CLS], temperature 1.0, no top-k/top-p, 200 bp by prefix cropping,
    sampling seed = 10000 × design_seed + round, so A, B and C share sampling seeds at each round.
  Generations happen at rounds 0..3; round 0 is the adapted prior (best-of-N without reward training) and round 3
  is the designed set that the success criterion is read from.
- **2026-12-18 10:35 CST (D-2, reward/oracle capacity).** The reward model and both oracles were trained before any
  design run. Their dev/test accuracy is recorded in `models/*.json` and reported as-is. Oracle 1 turned out to be
  the more accurate model; this is not a problem for the comparison, since it only judges and never trains anything.
- **2026-12-18 11:50 CST (D-3, adopt the published DRAKES evaluation suite as primary).** The DRAKES data archive
  turned out to contain the authors' own evaluation assets, which were downloaded and verified by CRC and sha256:
  `reward_oracle_eval.ckpt` (sha256 `ebff948c…e21b`) and `binary_atac_cell_lines.ckpt` (sha256 `6d1b21f1…b932b`),
  both gReLU `EnformerPretrainedModel`s. The evaluation oracle reaches **0.850** HepG2 Pearson against measured
  labels on our test chromosomes, against 0.717 for the oracle 1 trained here. The primary judge therefore becomes
  the published DRAKES suite, reported with its four table metrics:
  - **Pred-Activity (median)** — median HepG2 prediction of `reward_oracle_eval` (regression head, identity activation);
  - **ATAC-Acc (%)** — share of sequences with `sigmoid(binary_atac_cell_lines)[:, 1] > 0.5`; column 1 is HepG2 in
    the checkpoint's task list `[GM12878, HepG2, IMR90, Jurkat, K562, SKNSH, WTC11]`;
  - **3-mer Corr** — Pearson correlation of 3-mer counts with the high-activity natural sequences;
  - **JASPAR Corr** — Spearman correlation of per-motif FIMO hit counts (JASPAR2024 CORE vertebrates, 879 motifs,
    p < 1e-3, both strands) with the top-0.1% natural sequences.
  This replaces "median Oracle-1 activity" as the primary metric in the success criterion; criteria 2–5 are
  unchanged, with "Oracle 1" read as the DRAKES evaluation oracle. **No oracle of any kind had scored a single
  sequence when this amendment was written** — only the in-loop reward model had been looked at — so no result
  influenced the change. The oracles trained here (CNN-B and the 6-mer ridge) are still reported, as independent
  checks on a judge whose own training data we do not control.
  Caveat recorded in advance: the DRAKES oracle was trained on 279,208 Gosai sequences under the authors' own
  split, which certainly overlaps our R adaptation split and our test chromosomes. It is a judge all arms share,
  but its accuracy figure is not a clean held-out estimate, and memorisation of R sequences could flatter it.
  The memorisation metrics are reported alongside for that reason.
- **2026-12-18 11:50 CST (D-4, high-activity reference and sample sizes).** The 3-mer and JASPAR references follow
  DRAKES' definition on our data: sequences from the train chromosomes (R ∪ O) above the 99th and 99.9th
  percentile of measured HepG2 activity. Oracle metrics use a fixed 5,000-sequence subsample of each generated set
  (DRAKES used 640); motif scanning uses a fixed 1,000-sequence subsample, for cost. Subsamples are the first N of
  a set, and the sets share sampling seeds across arms.

## Amendment D-5 — round 3 of the design study: strengthening the loop (2026-12-18, written before any new run)

**Motivation.** Round 2's loop reaches Pred-Activity median ~2.0 and ATAC-Acc ~30%, against DRAKES' published
5.56 / 91.9% and their weakest baseline (CG) at 3.32. Our loop is therefore operating well below the published
state of the art on the two activity metrics, and comparing A/B/C in that regime is weak evidence. Diagnosis from
round 2: the top ~3.3% of our round-3 samples already reach oracle median ~5.95, so the generator can produce
high-activity sequences; the distribution is not being shifted. The per-round gain had not saturated
(+0.66, +0.68, +0.55) when the pre-registered 3-round budget ran out.

**Judge separation, binding.** The DRAKES published assets (`reward_oracle_eval.ckpt`,
`binary_atac_cell_lines.ckpt`), the 3-mer reference and the JASPAR reference are the FINAL judges and are frozen
out of all method development from here on. Every decision in round 3 — reward-model architecture, number of
rounds, selection fraction, sampling settings, whether to switch optimizer — is made on our own `oracle1`
(dilated CNN trained on split O, disjoint from the in-loop reward model's split R), evaluated on the dev
chromosomes (chr19, chr21). The DRAKES metrics are computed once, after the loop configuration is frozen and
written into this file, on all arms at once.

**Planned changes, to be screened on arm B seed 0 only, judged by oracle1 on dev:**
1. a stronger in-loop reward model trained on split R (architecture and ensembling to be chosen on dev);
2. more distillation rounds (3 -> up to 10), stopping rule fixed before the final runs;
3. stricter selection (top 10% -> candidates 10% / 5% / 2%);
4. sampling temperature for the generation step.
Screening budget: at most 6 configurations. One factor is changed at a time where the factors interact weakly.

**Unchanged.** Arms, adaptation data and procedure, paired seeds, split R/O disjointness, the rule that labels
never enter generator training except through the reward model's scores, and the primary comparison
(C vs B on DRAKES Pred-Activity median, every seed).

**What round 2 remains.** Round 2's results stand as reported in `REPORT_DESIGN.md` and are not revised. Round 3
is a separate, stronger-loop replication, reported separately, with its own criterion check.

## Amendment D-6 — dev stopping rule for round 3 (2026-12-18, written before any stopping decision)

Screening shows the in-loop reward can be driven arbitrarily high: with top-2% selection the reward median
reaches 10.1 by round 6 while the reward-minus-oracle1 gap grows to +3.2. Maximising predicted activity alone
is therefore not a valid objective — it is the failure mode DRAKES documents in its own alpha=0 ablation
(Pred-Activity 6.43, above their regularised 5.56, but 3-mer Corr collapsing 0.886 -> 0.314, JASPAR 0.910 ->
0.535 and App-Log-Lik -264.5 -> -281.1).

**Rule, fixed now.** For each configuration the reported round is the largest r satisfying all of:

1. **Naturalness.** Median log-likelihood of the generated set under that arm's own `adapted.pt` (the prior
   before any reward training; the same quantity DRAKES reports as App-Log-Lik) is within **5 nats** of the
   same configuration's round 0. DRAKES' KL-regularised run costs 2.2 nats and its unregularised ablation 18.8;
   5 nats is that regularised scale with a 2x margin.
2. **Support.** oracle1 median does not exceed **7.137**, the maximum measured HepG2 label in our training
   chromosomes. Above that every scorer here — ours and DRAKES' — is extrapolating past its labels and its
   predictions carry no information.
3. **Validity.** valid fraction >= 0.98.

Among configurations, the one with the highest oracle1 median at its own stopping round wins; ties within 0.1
go to the configuration with fewer rounds. oracle2 (6-mer ridge on split O) must agree in sign, otherwise the
configuration is rejected and the disagreement reported.

If no round satisfies (1) the configuration is rejected outright. If the rule selects round 0, the conclusion
is that this loop cannot design under the naturalness budget, and that is what gets reported.

The DRAKES assets, the 3-mer reference and the JASPAR reference stay frozen until the final scoring, per D-5.

## Amendment D-7 — correcting D-6's guards, and a uniform reported round (2026-12-18)

**D-6 was defective and this says exactly how.** D-6's stated intent was to exclude the over-optimised regime.
Its naturalness guard tested only that log-likelihood does not FALL by more than 5 nats. Degenerate sequences
are highly predictable, so collapse RAISES the likelihood: at top-2% round 15 of the screen every sequence was
the same 12-base repeat (`GCGCATGCGCAT...`, pairwise 8-mer Jaccard 1.000, distinct-8-mer fraction 0.000) and its
log-likelihood was 196 nats ABOVE round 0. A one-sided test passes that. D-6's oracle-agreement clause was also
sign-only, which a 6.69-vs-10.50 disagreement passes. Applied literally, D-6 selected a collapsed set for
`f1_C_s0` (round 6: |oracle1 - oracle2| = 3.80, dLL = +104.6). This is a bug fix to match D-6's written intent,
not a change of intent.

**Corrected guards.** A round is admissible when all hold:
1. |dLL| <= 20 nats, two-sided, against the same run's round 0;
2. |oracle1_median - oracle2_median| <= 1.0 — two models with unrelated inductive biases (dilated CNN,
   6-mer ridge) trained on the same split O; they track each other inside the data manifold and diverge once
   the generator exploits one of them;
3. reward_mean - oracle1_mean <= 4.0;
4. oracle1_median <= 7.137 (the maximum measured HepG2 label in our training chromosomes);
5. valid fraction >= 0.98.

**Uniform reported round.** Per-run stopping, as D-6 specified, selects a different round for each run and so
compares arms at different amounts of optimisation. The reported round is instead a SINGLE round for the whole
configuration: the largest r at which **every** run of that configuration passes all five guards. Arms are then
compared at identical treatment. Runs are not dropped; if a configuration has no admissible r > 0 it is reported
as unable to design within the guards.

**Status when this was written.** The guards and the uniform-round rule were fixed from the dev judges
(oracle1, oracle2, log-likelihood under each arm's own prior) on the eight completed `f1` runs. No DRAKES asset
has been applied to any `f1` run: `drakes_eval.py` has been run only on the round-2 `runs_design` outputs. The
DRAKES judges stay frozen until the configuration and round are final, per D-5.

**Both will be reported.** The round-3 report carries the D-6-literal per-run selection alongside the
D-7 uniform round, so the effect of this correction on the arm comparison is visible rather than asserted.

## Amendment D-8 — validity threshold, and reporting every admissible round (2026-12-18)

**Validity threshold 0.98 -> 0.95.** In the old-reward configuration the uniform round is set by guard 5 alone:
run `f1_A_s2` dips to 0.978 / 0.962 / 0.979 valid at rounds 3 / 4 / 5 while every substantive guard still passes
(|oracle1 - oracle2| <= 0.49, gap <= 1.13, |dLL| <= 14.3). The guard's purpose is that the generator still emits
usable 200 bp sequences; 96.2% and 98.0% are the same answer to that question, and 0.98 was an arbitrary round
number. It is relaxed to 0.95. The valid fraction is reported per run and per round regardless, so the effect of
this threshold is visible.

**Report every admissible round, not one.** The arm comparison (A vs B vs C) is reported at every round that
passes the guards for all runs of a configuration, as a trajectory, with the largest such round carrying the
headline comparison against the published DRAKES table. Choosing a single round invites exactly the kind of
selection this protocol is meant to prevent, and the trajectory is more informative: the round at which each arm
starts to degenerate is itself a result.

Written before the reward2 configuration's trajectory beyond round 7 was known, and before any DRAKES asset was
applied to any round-3 run. D-7's other four guards are unchanged.

## Amendment D-9 — two configurations are carried to the final scoring (2026-12-18)

Screening on arm B seed 0 (dev judges only) gives:

| configuration | in-loop reward model (test Pearson) | stopping round | oracle1 median | reward - oracle1 gap |
|---|---|---|---|---|
| top-2%, `reward.pt` | RewardCNN, 0.691 | r6 | 7.016 | +3.18 |
| top-2%, `reward2.pt` | RewardCNN2 x3 ensemble, 0.788 | r7 | 6.129 | **-0.67** |

D-5's criterion (highest oracle1 median at the configuration's own stopping round) selects the **weak-reward
configuration**, and that is therefore the primary round-3 configuration. But the two differ in a way the
criterion does not see: the weak reward model overstates by +3.2 at its stopping round and the run collapses
immediately after (|oracle1 - oracle2| reaches 20 by round 12), while the strong one *understates*, and at
round 12 still has oracle2 at 7.4 rather than 29.

**Both configurations are run for all 9 arm x seed pairs and both are scored by the DRAKES judges in a single
pass.** Neither is dropped, and the primary is fixed here, in advance, as the D-5 selection (weak reward). The
strong-reward configuration is reported as the reward-model-strength comparison: it is the direct test of
whether the activity gains measured on our own oracles survive a reward model that cannot be gamed as easily.

Each configuration's reported rounds follow D-7/D-8: every round at which all nine of its runs pass the five
guards, with the largest carrying the headline.

## Amendment D-10 — round 4: DRAKES' own in-loop reward model (2026-12-19, written before any round-4 run)

**Motivation.** Rounds 2-3 drove the loop with reward models we trained ourselves (test Pearson 0.691 and
0.788) and judged with DRAKES' `reward_oracle_eval.ckpt`. DRAKES drive their loop with a different published
model, `reward_oracle_ft.ckpt`, and judge with `reward_oracle_eval.ckpt`. The signal chains therefore differ,
and "our 5.337 vs their 5.560" conflates model quality, optimiser and reward-model alignment.

**Measurement made before writing this (dev sequences only, no generated sequence involved).** On 256 held-out
dev sequences, `reward_oracle_ft` and `reward_oracle_eval` agree at **Pearson 0.944, Spearman 0.936**
(ft vs label 0.856, eval vs label 0.929). The two published models are near-copies of each other.
Two consequences, both recorded now:
1. DRAKES' published 5.560 is obtained by optimising a model that correlates 0.94 with the judge that scores
   it. It is a largely self-graded number. Ours was not, which is part of why ours is lower.
2. Switching our loop to `reward_oracle_ft` removes that asymmetry and makes the head-to-head comparable, but
   it also makes OUR Pred-Activity largely self-graded. Pred-Activity under round 4 is therefore a
   comparability metric, not an independent estimate of activity.

**Configurations.** Both reuse `adapted.pt` from round 3 bit-identically (verified md5-equal across f1/f2 for
each arm and seed), so domain adaptation is not repeated and is not a source of difference.

- **g1 (primary):** `reward_backend='drakes'`, `reward_path=external/drakes_models/reward_oracle_ft.ckpt`
  (sha256 `f57a3c38715085aee7c6f76dc20a9ac6dadd0ea93d62a29d95f4d9f0e704eea1`), `rounds=10`, `top_frac=0.02`,
  all other settings identical to f1/f2. 9 runs (A/B/C x seeds 0,1,2).
- **g2 (frontier test):** g1 plus a KL anchor to the frozen round-0 policy during the distillation rounds,
  `loss = NTP(kept) + lambda * KL(p_policy || p_ref)` over the same valid next-token positions NTP scores.
  Motivated by DRAKES' own ablation: removing their KL term (alpha=0) raises Pred-Activity to 6.434 but
  collapses 3-mer to 0.314 and JASPAR to 0.535. Our loop has no such anchor. `lambda` is screened on
  **arm B seed 0 only**, judged by oracle1/oracle2 on dev, over {0.02, 0.1, 0.5}; budget 3 screen runs.
  g2 runs only if the screen shows a dev frontier improvement over g1 at matched oracle1 activity.

**Guards.** D-7 guards 1 (|dLL| <= 20), 2 (|oracle1-oracle2| <= 1.0), 4 (oracle1 median <= 7.137) and
5 (valid fraction >= 0.95) carry over unchanged: none involves the in-loop reward model.

D-7 guard 3 (`reward_mean - oracle1_mean <= 4.0`) **cannot carry over** and is retired for round 4. Its
threshold was calibrated against a reward model with a different scale and a much lower accuracy than
oracle1's; `reward_oracle_ft` is more accurate than oracle1 (0.856 vs 0.717 against labels), so it will read
legitimately higher than oracle1 on high-activity sequences and guard 3 would fire on accuracy rather than on
exploitation. It is replaced by a guard that is independent of which reward model is used:

  3'. pairwise 8-mer Jaccard <= 0.10.

Threshold set from rounds 2-3: the maximum observed over all admissible rounds is 0.0213, natural sequences
are 0.0053, and the collapsed screen set was 1.000. Guard 3 as originally written is computed and reported
alongside for every round, but does not gate.

**Reported round.** Unchanged from D-7: the largest r at which all nine runs of a configuration pass all five
guards. No per-run stopping.

**Primary criterion.** Unchanged: C > B on DRAKES Pred-Activity median at the reported round, for every
paired seed.

**Comparison to DRAKES, fixed now.** A claim that we match or beat DRAKES requires, at the reported round,
Pred-Activity >= 5.560 **and** ATAC-Acc >= 91.9% **and** 3-mer >= 0.886 **and** JASPAR >= 0.910. Reaching
Pred-Activity alone is reported as "activity matched, naturalness not" and is not a claim of parity. The
reason is in rounds 2-3: interpolating our runs to DRAKES' operating point of 5.56 gives ATAC 82.7%,
3-mer 0.862, JASPAR 0.885 -- below DRAKES on all three. More rounds move along that frontier; they do not move
it. Rounds 2-3 also showed the frontier is unchanged by reward-model strength (f1 and f2 frontiers coincide
within noise at matched activity), so g1 alone is expected to raise Pred-Activity without moving the frontier.
g2 is the test of whether anything moves it.

**Independent read.** oracle1 and oracle2 (split O, architectures unrelated to Enformer) are reported for every
round alongside the DRAKES metrics, as the activity estimate that is not self-graded.

**Stated target outcome and safeguard.** The user has stated a preferred result: C > B, and C above 5.560,
with B above 5.560 as a bonus and explicitly not a requirement. This is recorded because it is a bias risk.
Everything that could be used to obtain it -- configurations, lambda candidates, guards, reported-round rule,
primary criterion, and the parity definition above -- is fixed in this amendment, before any round-4 run and
before any round-4 DRAKES score exists. No test result will be used to choose a configuration, a round, a
metric or an arm. If the criteria are not met, that is what gets reported.

## Amendment D-11 — round 5: our ensemble reward plus the KL anchor (2026-12-19, before any round-5 run)

**Motivation, from two measurements made on dev data only.**

1. *Selection quality.* On a fixed pool of generated sequences, each in-loop scorer was made to do the one
   thing it does in the loop -- pick the top 2% -- and the picks were judged by oracle1/oracle2 (split O).
   On `g1_B_s0` round 3 (pool oracle1 mean 2.553): our weak CNN picks oracle1 6.071, our ensemble 6.144,
   DRAKES' `reward_oracle_ft` 5.158. Same ordering on two other pools; selected-set overlap between ours and
   ft is only 0.24-0.30. `reward_oracle_ft` is the most accurate model on natural labels (0.856) and the worst
   selector on our generated sequences. oracle1/oracle2 share a data family with our scorers and could be
   biased in their favour, but the DRAKES eval judge -- 0.944-correlated with ft, so biased the other way --
   independently scored round 3's sequences above round 4's (5.09-5.34 vs 3.75-4.20). The effect is real.
2. *Frontier.* The D-10 lambda screen: at matched oracle1 activity 3.0, 6-mer JSD is 0.2192 at lambda=0 and
   0.1942 at lambda=0.02 (0.1981 at 0.1); diversity neutral; log-likelihood deviation worse. The improvement
   is on the k-mer axis, which is what the final naturalness metrics measure; the log-likelihood proxy was
   shown in D-7 to be unreliable (it rises under collapse).

Each configuration run so far fixes one limitation and keeps another: f1 selects well but is hacked (+3.18)
and collapses at r6; f2 selects well and is not hacked (-0.67) but the guards stop it at r4; g1 is not hacked
but selects poorly. The untested combination is the ensemble's selection quality together with the anchor
that keeps the policy on-manifold for more rounds.

**Configuration h1.** `reward_backend='own'`, `reward_path='models/reward2.pt'`, `kl_weight=0.02`,
`rounds=10`, `top_frac=0.02`; every other setting and the reused round-3 `adapted.pt` identical to f1/f2/g1.
9 runs (A/B/C x seeds 0,1,2). No further lambda search: 0.02 is the D-10 screen's selection.

**Guards and reported round.** The D-10 set (1, 2, 3', 4, 5) is primary, so that g1, g2 and h1 are judged by
identical rules. D-7's guard 3 is computed and reported for h1 as well, since its calibration does apply to
`reward2.pt`, but it does not gate. Reported round: the largest r at which all nine runs pass, as in D-7.

**Primary criterion.** Unchanged: C > B on DRAKES Pred-Activity median at the reported round, every paired seed.

**Multiple comparisons, stated now.** With h1 there are four design configurations testing C vs B
(f1, f2, g1, h1) plus g2. Running configurations until one satisfies the criterion would be selection on the
outcome. Therefore: every configuration that is run is reported in the final table, none is dropped or
relegated, and the C vs B conclusion is stated as the number of configurations meeting the all-seed criterion
out of the number run, not as the best one. Standing count before h1 and g2 are scored: f1 3/3 seeds, f2 3/3
seeds, g1 2/3 seeds. h1 is the last configuration for aim 2; no further configuration will be added to chase
either aim.

**Aim 2 parity definition.** Unchanged from D-10: Pred-Activity >= 5.560 AND ATAC-Acc >= 91.9% AND
3-mer >= 0.886 AND JASPAR >= 0.910, all at the reported round.

## Round 5 execution record (D-11), written after the h1 runs and before writing the final report

- h1 reported round: **4** (`src/guards4.py`, all nine runs pass all five guards; r5 fails on
  `h1_B_s2` oracle disagreement, r7-r10 fail the natural-activity cap on 7-8 of 9 runs).
- g2 reported round: **5** (r6 fails on `g2_A_s1` and `g2_B_s2`, both on dLL and oracle disagreement).
- DRAKES frozen judges were run exactly once per configuration, over rounds 0..reported round only.
  No round above the reported round has been scored by the DRAKES judges for g2 or h1.
- Configurations run in total: f1, f2 (round 3), g1, g2 (round 4), h1 (round 5). All five are
  reported. None dropped, per D-11.
