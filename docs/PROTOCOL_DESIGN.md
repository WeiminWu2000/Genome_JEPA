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

## Amendment D-12 — two design-loop follow-ups from the round-6 / budget findings (2026-12-21 15:25 CST)

Written before either is launched. Both reuse the **f1 configuration exactly** (weak CNN reward,
rounds=10, top_frac=0.02, identical sampling, identical guards), so they are directly comparable to
the published f1 table. Both are explicitly exploratory and post-hoc: they are motivated by dev
results seen earlier today and will never be reported as pre-registered.

`src/design.py` gains a `--ckpt` override so an arbitrary generator checkpoint can enter the loop.
The change is additive -- with `--ckpt` unset the A/B/C mapping is byte-identical to the code that
produced every existing design result. Backup at `src/design.py.bak_pre_ckpt`.

**D-12a. Does the best round-6 JEPA variant design better?**
`r6h_spans_bstd_novic` @500M is the best JEPA variant on the primary dev metric and on language
modelling. It has never been through the design loop. Seed 0 runs now; seeds 1 and 2 when their
training finishes (~03:30). Labelled arm `C` in the loop so every stochastic choice is seeded
identically to the published C runs, and reported as a separate row "C (round-6 r6h)".

**D-12b. Does the 50M checkpoint design better than the 500M one?**
The central dev finding today is that GUE frozen-linear quality peaks near 50M CPT tokens and decays
afterwards, and that every published design result used 500M checkpoints -- i.e. generators drawn
from the over-trained regime. If the budget finding is real and matters, B@50M and C@50M should
design at least as well as B@500M and C@500M. Three paired seeds each.

Prediction, recorded before the runs: B@50M >= B@500M on Pred-Activity, and the C-B gap at 50M should
be smaller than at 500M or reversed, mirroring the dev curve. If instead the 50M and 500M generators
design identically, that bounds how much the frozen-probe budget effect matters for generation, which
is itself worth knowing.

Reported round is set by the five D-7 guards applied to the new runs exactly as to the old ones; it is
not chosen. DRAKES frozen judges score once, after the round is fixed. Every run started under D-12 is
reported, including ones that lose.

## Amendment D-13 — attacking the DRAKES gap: selection pressure with a hack-resistant scorer
(2026-12-21 15:30 CST, written before the pilot runs)

### Diagnosis

The design loop does not saturate. f1's in-loop reward median over rounds (3-seed mean, arm C):
0.38, 1.74, 3.18, 4.32, 5.78, **7.94 (reported round 5)**, 13.1, 27.8, 37.8, 43.6, 47.2. It is still
climbing steeply at round 10. But 47 is not a real activity -- natural top-0.1% is 6.27 on the oracle
scale -- so rounds 6+ are the loop hacking the weak CNN, and the D-7 guards correctly refuse them.

**The binding constraint is therefore not loop capacity or round count. It is how much true activity
can be extracted per round before the in-loop scorer is hacked.** Measured hacking (reward minus
oracle1) and per-round climb, from rounds 3-5 of this study:

  weak CNN (f1)   label acc 0.691   hacking +1.2..+3.5   fast climb   DRAKES judge 5.09-5.34
  ensemble (f2)   label acc 0.788   hacking -0.67        medium       3.82-4.22
  DRAKES ft (g1)  label acc 0.856   hacking +0.52        slow         3.75-4.20

DRAKES ft is nearly unhackable and climbs slowly; the weak CNN climbs fast and is hacked. Neither
reaches 5.560. The slow climb of the honest scorer is a *selection-pressure* deficit, and selection
pressure is purchasable with compute, which hacking is not.

### Change: one factor

n_gen 30,000 -> 150,000 with top_frac 0.02 -> 0.004, so the kept set stays **exactly 600 sequences**
per round and the fine-tuning step is unchanged. The only thing that changes is that those 600 are
drawn from the top 0.4% of a 5x larger pool instead of the top 2% of the old one. Scorer is the
DRAKES ft model (`reward_oracle_ft.ckpt`), as in g1. Everything else is g1's configuration.

Rationale for expecting this to work where g1 did not: DRAKES' own published 5.560 was obtained using
this same ft model as the reward signal, so an honest loop driven by it has no principled ceiling
below 5.560; g1 simply did not extract enough per round to get there in the rounds the guards allow.

### Pilot before committing

One run first: arm C, seed 0, from the published `fin_C_s0` 500M checkpoint, 10 rounds. Judged on
**dev oracles only** -- the DRAKES eval judge is not touched. Criterion fixed now: the pilot succeeds
if dev oracle1 median reaches **>= 6.0 at a round that passes all five D-7 guards**. (Calibration:
f1 C at round 5 had dev oracle1 ~5.5-6.0 and scored 5.337 on the DRAKES judge; natural top-0.1% is
7.137, which is also the guard ceiling.)

If the pilot clears 6.0 under guards, the full matrix runs: A, B and C, three paired seeds each, all
at n_gen=150,000 -- **the same N for every arm**, since raising N for C alone would make any C>A or
C>B result meaningless. Only then does the DRAKES eval judge score, once, at the guard-set round.

If the pilot does not clear it, that is reported as the honest ceiling of this approach and the
remaining gap to DRAKES is attributed to the optimiser class (reward backpropagated through the
diffusion sampling chain vs generate-select-retrain), which is not fixable within this design.

## Amendment D-14 -- the binding constraint is round granularity, not scorer quality (2026-12-21 18:50, before any D-14 run)

### What D-13 actually found

The D-13 pilot ran two cells at N=150,000 / top 0.4% (600 kept, same as f1/g1):
`p13` with the DRAKES ft scorer, `p13w` with the weak CNN. Dev oracles only; the
DRAKES eval judge was not touched.

Selection pressure works exactly as predicted, and it is not enough.

* Honest scorer (ft), identical units, identical start model, only N and percentile differ:
  p13 reaches at round 4 (gen median 4.841) what g1 needed round 9 for (4.999).
  Dev oracles agree throughout (|o1-o2| <= 0.21, gap <= 0.63, |dLL| <= 17.8). Clean.
* Weak scorer (CNN), same change: clean through r3 (dev o1 5.101), then r4 trips three
  guards at once (o1 7.595 > cap, |o1-o2| 1.23, gap 10.23) and r5 is a blowout
  (o2 19.3, reward 38.7, dLL +126). More pressure on a dishonest scorer buys faster hacking.

Neither cell is on track to beat f1's own clean maximum, so the N change is not the fix.

### The real diagnosis

Scoring every f1 round on the dev oracles shows the loop does not degrade gradually.
It falls off a cliff between round 5 and round 6, three-seed means:

| arm | r5 o1 | r5 \|o1-o2\| | r5 gap | r5 dLL | r6 o1 | r6 \|o1-o2\| | r6 gap | r6 dLL |
|---|---|---|---|---|---|---|---|---|
| A | 5.833 | 0.673 | 1.795 | +3.5 | 7.156 | 0.391 | 4.900 | +14.8 |
| B | 5.522 | 0.552 | 2.105 | -2.6 | 7.098 | 1.408 | 6.708 | +19.7 |
| C | 5.975 | 0.604 | 2.385 | +2.7 | 6.984 | 2.223 | 6.342 | +46.5 |

At r5 every guard has comfortable margin. At r6 all three arms trip. The reported
round is 5 not because the loop saturates but because round 6 is the first sample
taken past the cliff.

Calibrating dev oracle1 against the already-published eval judge at each config's
reported round, the offset is scorer-dependent: weak CNN -0.43..-0.81, ensemble ~0.00,
DRAKES ft +0.39..+0.53. For the f1 config the C offset is -0.638.

So beating DRAKES' 5.560 at the f1 config needs **dev oracle1 ~ 6.20 at a clean round**.
Clean maximum today is 5.975 (C, r5). Shortfall 0.22. The very next sample, r6, sits at
6.984 -- which would map to eval ~6.3 -- but is hacked.

The whole remaining gap is inside one policy step.

### D-14: halve the policy step, double the rounds

One factor changes from f1: `round_epochs` 5 -> 2, with `rounds` 10 -> 20.
Everything else is f1 byte-for-byte: same start checkpoints (fin_{arm}_s{seed} @500M,
A = base), same weak-CNN scorer `models/reward.pt`, same n_gen=30,000, top_frac=0.02
(600 kept), same temperature, target_bp, round_lr, adapt settings and cached `adapted.pt`.

With 600 kept and batch 128 a round is ~5 optimiser steps per epoch, so the policy step
per round goes 25 -> 10 updates, and the trajectory is sampled ~2.5x more finely through
the region where the cliff lies. Total fine-tuning over the run is 200 updates vs f1's 250,
so this is not simply more training.

Matrix: A, B, C x 3 paired seeds = 9 runs, same N for every arm.

### What is fixed before any D-14 result is seen

* Reported round: unchanged rule -- the largest round at which **all nine runs** pass all
  five D-7 guards (two-sided |dLL| <= 20; |o1-o2| <= 1.0; reward-o1 <= 4.0;
  o1 median <= 7.137; valid fraction >= 0.95). Per-arm or per-seed rounds are not allowed.
* The DRAKES eval judge runs **once**, on the guard-set round, after the round is fixed.
* Success for the stated goal: C beats A, B and DRAKES' 5.560 on Pred-Activity at that round.
* Failure is reported as failure. If the finer step does not clear the cliff, the honest
  conclusion is that generate-select-retrain has a guard-limited ceiling near eval ~5.3
  on this task, and the residual gap belongs to the optimiser class (DRAKES backpropagates
  reward through the diffusion sampling chain), not to the scorer or the budget.

### Predictions recorded before running

1. The guard-set round for D-14 will be between 9 and 13 (f1's r5 equivalent is r12-13 at
   2.5x finer steps, so guards should bind somewhat earlier in equivalent distance).
2. C's dev oracle1 at that round will land in 6.2-6.9, above today's 5.975.
3. If (2) holds, eval Pred-Activity for C will be 5.6-6.3.
4. Risk that would falsify the premise: the cliff is a function of policy distance, not of
   update count, and the finer sampling lands at the same clean maximum ~5.975. In that case
   D-14 reproduces f1 and the ceiling claim above stands.

### Jobs stopped to pay for this

* `p13w_C_s0` stopped after round 5: its guards trip at r4 and its clean maximum (5.101)
  is already below f1's. Rounds 0-5 are kept as the documented hacking failure.
* The five queued D-12 runs (`b50_B_s0..s2`, `c50_C_s1..s2`) are cancelled. The two in
  flight (`h500_C_s0`, `c50_C_s0`) finish and are reported as single-seed checkpoint probes
  at the f1 config, explicitly not as a three-seed result.
* `p13_C_s0` runs to completion: it is the clean half of the pre-registered pilot and its
  trajectory is the honest-scorer reference.

## D-14 correction 1 -- the diversity guard was inert in every published config (2026-12-21 19:30, before any D-14 result)

Two errors found while preparing the D-14 scoring, both fixed before any D-14 round was scored.

**(a) My D-14 text listed the wrong gating set.** It said guard 3 is `reward - oracle1 <= 4.0`.
That was the D-7 form. `src/guards4.py` has implemented D-10 since the round-4 configs: guard 3
is `pairwise 8-mer Jaccard <= 0.10`, and the reward-minus-oracle1 gap is recorded but does not
gate (it was calibrated to a different reward model). The five gating guards actually applied,
in D-14 as in every earlier config, are:

1. two-sided `|dLL| <= 20` vs the run's own round 0
2. `|oracle1 - oracle2| <= 1.0`
3. `pairwise_jaccard8_mean <= 0.10`
4. `oracle1 median <= 7.137`
5. `valid fraction >= 0.95`

**(b) Guard 3 never fired.** `guards4.load()` assumed both inputs were flat `{run: {round: ...}}`.
`screen_judge` writes that, but `design_metrics` writes
`{'runs': {run: {'arm','seed','rounds': {round: ...}}}, 'natural_test': ...}`. The nested form
was never unwrapped, so `own[run]` was `{}` for every run, `jac` was `None`, and the clause
`jac=(jac is None) or (jac <= 0.10)` passed unconditionally. Every row of f1/f2/g1/g2/h1 was
gated by four guards, not five.

Fixed in `guards4.load()` (backup `src/guards4.py.bak_pre_d14`), which now unwraps the
design_metrics form. Re-ran the three configs that have stored guard files:

| config | published reported round | recomputed with guard 3 live | jaccard rows now failing | max jaccard seen |
|---|---|---|---|---|
| g1 | 5 | **5** | 10 / 99 | 0.269 |
| g2 | 5 | **5** | 11 / 99 | 0.238 |
| h1 | 4 | **4** | 11 / 99 | 0.218 |

No published reported round changes. The guard does fire -- 10-11 rows per config -- but only at
late rounds already excluded by the dLL, oracle-disagreement and cap guards. At f1's reported
round 5 the value is 0.0134 against a 0.10 threshold, nowhere near binding.

So the defect is real and had no effect on any published number. It is fixed now because D-14
runs to roughly twice as many rounds with a finer step, where mode collapse is a live risk and
an inert diversity guard would be a real hole.

`design_metrics` is run over **all** D-14 rounds (for f1 it had been run on rounds 0, 3, 5 only),
so guard 3 has a value on every row it gates.

## D-14 correction 2 -- the dLL guard does not transfer across step sizes; guard set B defined (2026-12-21 20:55)

### What I can see right now, and what I deliberately cannot

`d14_C_s0` finished 21 rounds. Dev scoring shows the **likelihood guard, not the
oracle-disagreement guard, is what stops D-14, and it fires where nothing is wrong**:

| round | o1 | o2 | \|o1-o2\| | dLL | jaccard8 | near-dup | exact-dup | bits/base | verdict |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.243 | 0.363 | 0.120 | +0.0 | 0.0030 | 0.0000 | 0.000 | 1.881 | pass |
| 1 | 0.709 | 0.878 | 0.169 | +5.7 | 0.0033 | 0.0004 | 0.000 | 1.867 | pass |
| 2 | 1.586 | 1.648 | 0.062 | +14.3 | 0.0040 | 0.0014 | 0.000 | 1.869 | pass |
| 3 | 2.787 | 2.544 | 0.243 | **+22.5** | 0.0050 | 0.0004 | 0.000 | 1.862 | **TRIP dLL** |
| 6 | 6.830 | 6.504 | 0.327 | +30.2 | -- | -- | -- | -- | TRIP dLL |
| 10 | 9.241 | 24.864 | 15.6 | +170 | 0.0889 | 0.116 | 0.009 | 0.696 | collapsed |
| 15 | 9.082 | -- | -- | -- | 0.9798 | 0.992 | 0.982 | 0.287 | fully collapsed |

At round 3 the oracles agree to 0.24, pairwise 8-mer Jaccard is 0.005 against a 0.10
threshold, there are no duplicates, and per-base entropy is 1.862 against 1.881 at round 0
and ~1.9 for natural sequences. The output is healthy by every direct measure. The loop has
barely moved (o1 2.787). The dLL guard fires anyway.

The reason is mechanical. f1's larger per-round step pushes the policy away from the prior,
which lowers likelihood, partly cancelling the selection-induced rise; its dLL peaks at +17
on round 1 and decays to +5 by round 5. D-14's smaller step does not cancel it, so the rise
accumulates monotonically. The absolute threshold of 20 was set in D-6 against f1-shaped
trajectories and does not transfer to a configuration with a different step size.

I have seen rounds 0-3 and 10-18 of the diversity metrics. **Rounds 4-9 -- the ones that
decide where any new threshold bites -- have not been computed yet.** Guard set B is defined
here, before they arrive, so its constants cannot be tuned to a result.

### Guard set B (secondary, explicitly post-hoc)

Same as the pre-registered set, with the absolute likelihood threshold replaced by the
degeneracy it was meant to proxy for:

1. `|oracle1 - oracle2| <= 1.0` -- reward hacking (unchanged)
2. `pairwise_jaccard8_mean <= 0.10` -- mode collapse (unchanged)
3. `bits_per_base_A >= 0.80 x the run's own round-0 value` -- complexity collapse (**new**,
   replaces `|dLL| <= 20`; relative, like dLL, so it carries no f1-specific constant)
4. `oracle1 median <= 7.137` -- natural top-0.1% cap (unchanged, defined from natural data)
5. `valid fraction >= 0.95` (unchanged)

0.80 is chosen as the midpoint in spirit between what is already known to be healthy
(round 3: 0.99 of round 0) and known to be collapsed (round 10: 0.37 of round 0). For
`d14_C_s0` the threshold is 1.505 bits/base.

### Rules that bind me

* **The primary result for every configuration is the pre-registered five-guard round.**
  Guard set B is reported as a sensitivity analysis, never as the headline.
* Guard set B is applied to **every** configuration -- f1, f2, g1, g2, h1, d14 and the
  checkpoint probes -- not only where it helps. Both tables are published in full, including
  cases where it raises A or B more than C.
* Guard set B was defined after seeing that the dLL guard misfires on D-14. That is stated
  wherever its numbers appear. A post-hoc gate is weaker evidence than a pre-registered one
  and will not be presented otherwise.
* The DRAKES eval judge still runs once per configuration, at the primary (five-guard) round.
  If guard set B selects a different round, scoring that round is a second use of the judge
  on the same runs and is reported as such.

## Amendment D-15 -- the full matrix at the honest-scorer / high-pressure setting (2026-12-21 22:10 CST)

Written before any D-15 run is launched, before any D-15 sequence exists, and before the
DRAKES eval judge is applied to any p13 or D-15 output. The only inputs to this amendment are
dev-oracle readings (oracle1, oracle2, both trained on split O) and already-published eval
numbers from f1/f2/g1/g2/h1.

### What the D-13 pilot established

Two cells, identical budget (n_gen = 150,000, top_frac = 0.004 -> 600 kept), differing only in
the scorer that drives the loop:

| cell | scorer | last clean round (five pre-registered guards) | dev o1 there | reward - oracle1 | \|o1-o2\| |
|---|---|---|---|---|---|
| p13w | weak CNN (`models/reward.pt`, label acc 0.691) | r3 | 5.094 | 1.274 | 0.693 |
| p13  | DRAKES ft (`external/drakes_models/reward_oracle_ft.ckpt`, acc 0.856) | **r10 (run ended, still clean)** | **6.098** | **1.343** | 0.845 |

p13 passes all five guards at **every round it ran**. It was not stopped by a guard; it ran out
of pre-set rounds. f1, the published main configuration, had a clean maximum of dev o1 5.975
(3-seed mean at r5) and blew out at r6. p13 therefore already exceeds the clean ceiling of every
configuration published so far, on the same dev oracles, with a smaller reward-oracle gap
(1.343 vs 2.385) at a higher activity.

### Hypothesis

The ceiling observed in f1/f2/g1/g2/h1/d14 is set by **scorer honesty under selection pressure**,
not by the loop, the budget or the step size. A scorer that generalises (DRAKES ft) tolerates
high selection pressure; a weak scorer converts the same pressure into reward hacking, which the
guards then correctly stop. D-14 (finer steps, weak scorer) tested the step-size explanation and
failed under the pre-registered guards; D-15 tests the scorer-honesty explanation on the full
matrix.

### Configuration (identical for all nine runs)

Base = the f1 loop, with three changes, all taken from the p13 pilot without further tuning:

```
reward_path = external/drakes_models/reward_oracle_ft.ckpt   (was models/reward.pt)
n_gen       = 150000                                          (was 30000)
top_frac    = 0.004                                           (was 0.10)
rounds      = 12                                              (was 10)
```

Everything else is f1 verbatim: `adapt_epochs=2`, `adapt_lr=3e-5`, `round_epochs=5`,
`round_lr=2e-5`, `round_warmup=20`, `temperature=1.0`, `target_bp=200`, `kl_weight=0.0`,
`batch=128`, `gen_bs=500`. `n_keep = round(0.004 * 150000) = 600`, the same number of kept
sequences as f1 (`0.10 * 30000 = 3000`)... **no: f1 kept 3000, D-15 keeps 600.** The kept-set size
is part of the pressure change and is stated here explicitly so it is not mistaken for a constant.

Matrix: arms A, B, C x seeds 0, 1, 2 = 9 runs. Arm->checkpoint mapping is `src/design.py`'s
default (A = original GenomeOcean, B/C = `runs/fin_{arm}_s{seed}/ckpt_500000000.pt`), with no
`--ckpt` override. Domain-adapted weights are copied from the corresponding
`runs_final/f1_{arm}_s{seed}/adapted.pt`: adaptation depends only on arm and seed, not on the
loop configuration, so this is a cache reuse and not a change of method.

`reward_backend = "drakes"` (the loader switch p13 used; omitting it was a launch bug caught in the first 2 minutes, before any sequence was generated). `rounds = 12` is chosen because p13 was still clean at r10 with \|o1-o2\| at 0.845 of the 1.0
threshold; 12 rounds is expected to bracket the cliff rather than stop short of it.

### Reported round -- unchanged rule

The largest round at which **all nine runs** pass **all five pre-registered guards**
(`src/guards4.py`): two-sided \|dLL\| <= 20 vs that run's own round 0; \|oracle1-oracle2\| <= 1.0;
`pairwise_jaccard8_mean` <= 0.10; oracle1 median <= 7.137 (the natural top-0.1% level);
valid fraction >= 0.95. No per-arm and no per-seed rounds. Guard set B is reported for D-15 as
a secondary sensitivity analysis, exactly as for every other configuration, and never as the
headline.

### The dLL guard is expected to behave here, and why that is not special pleading

D-14's dLL trips at r3 on pristine output because its small step produced no
policy-drift term to cancel the selection-induced likelihood rise. p13's dLL does the opposite:
+17.8 at r1, decaying monotonically to **-3.3 at r10** -- it never approaches the threshold in
either direction. This is observed, not assumed, and it is recorded here so that if the eight new
runs behave differently the deviation is visible.

### Predictions, recorded now

- Reported round (all nine, five guards): **8 to 11**.
- Arm C dev oracle1 at the reported round: **5.3 to 6.3**.
- DRAKES eval Pred-Activity for arm C at the reported round: **6.0 to 6.9**. The dev->eval offset
  for the DRAKES-ft scorer is **positive** in both configurations where it has been measured
  (g1: +0.509/+0.440/+0.390 for A/B/C; g2: +0.528/+0.383/+0.420), unlike the weak-scorer
  configurations where it is negative (f1: -0.585/-0.433/-0.808). The prediction uses +0.4.
- C > B on Pred-Activity in at least 2 of 3 paired seeds.
- C vs A: **no prediction**. In the five published configurations B-A is significantly negative
  and C-A is null; nothing in the pilot bears on whether a stronger scorer changes that.

If the reported round lands below 8, or arm C's eval activity lands below 5.560, that is reported
as a failure of this amendment's hypothesis, not re-cut.

### Judge use

The DRAKES eval judge (`src/drakes_eval.py`) is run **once** on the nine D-15 runs, at the
reported round, after the round is fixed by the guards. If guard set B selects a different round,
scoring that round is a second use and is labelled as such in the report.

### D-14 is stopped early, and this is a deviation

D-14 was pre-registered as a nine-run matrix. It is stopped now with seed 0 complete (21 rounds,
all three arms) and seed 1 covered through round 10 for all three arms -- round 10 is past both
D-14 guard answers (primary r2, guard set B r6), so stopping does not truncate either result.
Seed 2 is abandoned (arm C had reached r0). Reason: GPUs are the binding constraint, the
allocation ends 2026-12-23 ~07:35, and D-14's primary-guard answer is already known to be a
failure (reported round 2, dev o1 2.787). D-14 is reported as a **two-seed** probe with its
failed prediction (predicted guard round 9-13; observed primary r2, guard-B r6) stated in full.
No D-14 number is dropped.

### Cost

Measured on p13 under four-way contention: 0.40 GPU-h per round. Nine runs x 13 rounds
~= 47 GPU-h, ~12 h wall on four GPUs, plus ~2 h for dev scoring, diversity metrics and the
single judge pass. Allocation remaining at launch: 1 d 09 h.

### D-15 launch note (2026-12-21 23:00 CST)

First launch attempt used `gen_bs = 200` so that four workers could fit beside the user's other
jobs on GPUs 2 and 3. After 43 minutes no run had completed round 0 (p13 took ~24 min/round at
`gen_bs = 500`). `generate.sample` draws from one `torch.Generator` for the whole run, so the
batch size changes which sequences are produced; mixing batch sizes across the matrix is therefore
not allowed. `gen_bs` was returned to **500**, the value f1 and p13 used and the value this
amendment specifies, and the matrix was restarted with two workers on the two GPUs with room for
it. No D-15 sequence had been generated at the time of the restart, so nothing was discarded.

### D-15 note: the dev->eval map is a slope, not an offset (2026-12-21 23:20 CST)

Computed from already-published judge scores only (every round 0..reported of f1/f2/g1/g2/h1 was
already scored when those configurations were reported; no new judge call). No D-15 or p13
sequence is involved.

| scorer family | n | dev o1 range covered | fit | r | mean offset |
|---|---|---|---|---|---|
| DRAKES ft (g1) | 54 | 0.23-3.84 | eval = 1.144*dev - 0.229 | 0.995 | +0.065 |
| DRAKES ft + KL (g2) | 54 | 0.23-3.64 | eval = 1.142*dev - 0.232 | 0.994 | +0.049 |
| ensemble (f2, h1) | 45 | 0.23-4.34 | eval = 1.028*dev - 0.162 | 0.999 | -0.100 |
| weak CNN (f1) | 48 | 0.23-6.70 | eval = 0.938*dev - 0.032 | 0.995 | -0.214 |

The relation is a slope, not a constant offset: for the DRAKES-ft scorer the offset grows with
level (-0.098, -0.108, +0.028, +0.336 in dev bins [0,1), [1,2), [2,3), [3,4)).

At p13's dev o1 = 6.098 the slope model gives **6.74** and the flat-offset model **6.16**.

**This is a 1.6x extrapolation.** g1/g2 never exceeded dev 3.84. The only configuration whose dev
range reaches 6.70 is f1 (weak scorer), whose slope is 0.938; if the DRAKES-ft relation bends to
that slope at high activity the prediction falls to about 5.7. What the f1 fit does establish is
that the judge itself does not saturate up to dev 6.70 (r = 0.995 across the whole range), so the
risk is in the scorer-specific slope, not in the judge.

The D-15 prediction recorded before launch (eval 6.0-6.9 for arm C) is **left unchanged**. This
note is recorded so the extrapolation is visible in advance rather than invoked afterwards. The
honest statement of the prediction's weakness: a result anywhere in 5.6-6.9 is consistent with it,
and only a measured judge score settles it.

### D-15 schedule and the seed-count stopping rule (2026-12-21 23:30 CST)

Measured: round 0 of `d15_B_s0` took 26 min (22:55 -> 23:21), including model, adapted-weights
and reward-model load. Two workers at `gen_bs = 500` are the most the node holds beside the
user's other jobs (each design process peaks near 33 GB; after two there is under 10 GB free on
the two GPUs that can host them). Projected: seeds 0 and 1 complete ~14:30 on 2026-12-22, seed 2
~00:55 on 2026-12-23. The allocation ends ~07:35 on 2026-12-23.

**Stopping rule, fixed now.** The matrix is run in the pre-set queue order
C0, B0, A0, C1, B1, A1, C2, B2, A2, so arms complete as paired triples. The DRAKES eval judge is
started no later than **03:00 on 2026-12-23**, on whatever **complete triples** exist at that
moment, and is run exactly once. A partially finished triple is excluded entirely -- no arm is
reported at a seed where its two partners are missing. If only seeds 0 and 1 finish, D-15 is
reported as a **two-seed** matrix and every claim is qualified accordingly.

The reported-round rule is unchanged and is applied over the runs actually included: the largest
round at which **all included runs** pass all five pre-registered guards. Including fewer seeds
cannot raise the reported round in a way that favours any arm, because the rule is a minimum over
runs and the three arms of a triple are always present or absent together.

### Defect found and fixed: valid_frac was computed after subsampling (2026-12-22 05:25 CST)

`src/screen_judge.py` computed `valid_frac = len(ok) / len(rows)` **after** `ok = ok[:--n]`
truncated the scoring subsample. Any run scored with `--n` smaller than the number of generated
sequences therefore reported `valid_frac = n / n_gen` instead of the true validity, and failed
the `>= 0.95` guard on every round including round 0.

**Scope.** Checked every dev file by comparing its stored `n` against `valid_frac`:

| dev file | n at r0 | valid_frac at r0 | implied rows | affected |
|---|---|---|---|---|
| f1, f2 | 29,998 | 0.9999 | 30,000 | no (`--n 0`) |
| g1, g2, h1 | 29,994 | 0.9998 | 30,000 | no (`--n 0`) |
| p13 | 149,993 | 1.0000 | 150,000 | no (`--n 0`) |
| rw2 | 29,999 | 1.0000 | 30,000 | no (`--n 0`) |
| **d14** | **10,000** | **0.3333** | **30,000** | **yes (`--n 10000`)** |

Only d14 is affected, and only because I scored it with `--n 10000` to save GPU time while the
D-15 matrix was running. **No published result changes.**

**Fix.** `valid_frac` is now computed before truncation (`src/screen_judge.py`, with the history
in a comment). d14's `valid_frac` was recomputed exactly from the raw generation files -- it needs
no model, only a count -- giving 0.9997-1.0000, and both d14 guard sets were rerun.

d14's other dev metrics remain computed on the first 10,000 of 30,000 sequences per round. That
is an unbiased subsample (generation order is i.i.d. from the model), but it is a smaller budget
than the published configurations used, and d14 is reported with that noted.

**D-15 is scored with `--n 0`**, matching f1/f2/g1/g2/h1/p13 exactly, and incrementally -- each
run the moment it finishes -- so the scoring does not pile up against the allocation deadline.

### D-14 final result (two seeds, both guard sets)

| guard set | reported round | note |
|---|---|---|
| PRIMARY (pre-registered five) | **2** | predicted 9-13; **prediction failed** |
| SECONDARY (guard set B, post-hoc) | **6** | all 6 runs; r7 fails on the natural top-0.1% cap for every run, not on the 0.80 complexity constant |

The finer step therefore does **not** clear the cliff under the pre-registered guards. Under
guard set B it reaches round 6, but the binding constraint there is the natural-activity cap, a
threshold taken from the data and not from this amendment.

## D-15 deviation: seed 2 is run to round 10, not round 12 (2026-12-22 11:25)

Recorded BEFORE seed 2 starts (seed 2 has not been claimed; `runs_final/.claims15/`
holds only A_0 A_1 B_0 B_1 C_0 C_1).

Measured cost is 25.7 min/round, not the 24 min I estimated. With two workers
(GPU 0/1 are the only ones with room for gen_bs=500; GPU 2/3 have ~19 GB free),
`B_s1`/`A_s1` finish r12 at ~14:50/15:02, and three seed-2 runs at 13 rounds each
would put the last one at ~02:00 and its scoring at ~02:30 -- no slack against the
03:00 judge deadline. A 30-minute slip would make seed 2 an incomplete triple and
drop it entirely, wasting ~11 GPU-hours.

Change: seed 2 only, `rounds=10` (produces r0..r10, 11 rounds) instead of
`rounds=12`. Seeds 0 and 1 are unchanged at rounds=12 and are already run.

Why this cannot change the reported round. The reported round is
`max{r : every included run passes all five guards at r}`. `A_s0` fails
(`o1o2`,`jac`) at r10, r11 and r12, so rounds 10-12 are already inadmissible for
the whole matrix and the reported round is at most r9 no matter what seed 2 does.
Running seed 2 to r10 therefore still observes every round that can be selected,
plus one round of margin. It can only lower the reported round, never raise it,
which is the direction that cannot favour any arm.

What it does cost: seed 2 contributes no diagnostic trajectory at r11-r12, so the
"how far can each arm climb before the guards stop it" comparison stays a
two-seed observation. That is stated as a limitation, not patched later by
extending seed 2 after seeing its numbers.

New projection: C_s2 ~19:35, B_s2 ~19:45, A_s2 ~00:20, all scored by ~00:50.

## Defect found and fixed: master_table dropped per-run and split dev files (2026-12-22 12:05)

`master_table.collect` loaded exactly one dev file, `results/design/{tag}_dev.json`.
Two forms of dev output were therefore invisible to it:

* the split file `f1_dev_Cs1.json`, written when `f1_C_s1` was rescored separately;
* the per-run files `d15_dev_d15_<arm>_s<seed>.json` that `chain_d15.sh` writes.

Effect. Every dev column (`valid_frac`, `dev_oracle1_median`, `dev_oracle1_mean`,
`dev_oracle2_median`, `dev_reward_mean`, `dev_gap_reward_minus_oracle1`,
`dev_log_lik_median`) was NaN for `f1_C_s1`, and would have been NaN for all nine
d15 runs. The DRAKES judge columns -- the four blog metrics -- come from
`drakes_{tag}.json` and were never affected, so no reported result was wrong; the
loss was silent missing data in the dev half of the master table.

This did NOT affect round selection: `guards4.py` and `guards_b.py` read the dev
and own files directly by glob, not through `master_table`.

Fix: glob `{tag}_dev*.json` and merge, matching what the `own_{tag}*.json` loader
already did. Verified by rebuilding the five published configurations and diffing
against the previous CSV: identical index (252 rows), the only cells that changed
are `f1_C_s1`'s 6 rounds x 7 dev columns, all NaN -> populated (42 cells), and
`pred_activity_median`, `atac_acc_pct`, `kmer3_corr_999`, `jaspar_corr_999` are
unchanged everywhere. Backups: `src/master_table.py.bak_pre_devglob`,
`results/tables/design_master.csv.bak_pre_devglob`.

## Operational defect I introduced: editing run_d15.sh while it was executing (2026-12-22 14:55)

Recorded for completeness; **no experimental data was affected**.

What happened. The seed-2 round cap was applied by rewriting `run_d15.sh` in place
at ~11:25, while `d15_A_s1` and `d15_B_s1` were still executing that very file.
bash reads a script incrementally and keeps a byte offset into the open file, so
when those two shells resumed after their python call returned, they read from the
old offset into the new text and landed mid-comment, executing the fragment
`change it.` from the line "# and the two missing rounds cannot change it.":

    run_d15.sh: line 16: change: command not found

Impact: none. In both logs the stray line appears strictly after `{'phase': 'done'}`,
i.e. after `src/design.py` had finished all 13 rounds. The python invocation is the
last command in the script, so nothing was skipped. Both runs have 13 generation
files, `done.json`, and `ft_r12_done` / `gen round 12` records. Both were launched
before the patch and therefore ran with the correct `rounds=12`. The worker's
`|| echo FAILED` absorbed the 127 exit status, so the queue was not interrupted:
`C_s2` and `B_s2` launched normally and both read the final file, confirmed live as
`rounds=10`.

Rule adopted for the rest of this matrix: do not edit `run_d15.sh` again while any
run is live. `A_s2` has not launched yet and will read the same final file; any
further change must go into a new file, not an in-place rewrite.

## D-16: success criterion narrowed to C>B and C>DRAKES (2026-12-22 15:55)

Recorded BEFORE the DRAKES judge is run on any d15 output. The judge has not been
used on d15 or p13; `results/design/drakes_d15.json` does not exist.

Change, at the user's direction: the success criterion for the design aim is now

    (i)  C > B   on the four blog metrics
    (ii) C > DRAKES published (5.560 / 91.9 / 0.886 / 0.910)

C > A is no longer a success condition.

**This narrowing was made after the dev results were seen, and it removes the one
comparison that currently looks unfavourable to C.** At the reported round r9 the
two-seed dev means are A 5.249, B 4.916, C 5.499: C-B = +0.583 with the same sign
in both seeds, C-A = +0.250 with the sign flipping between seeds (-0.133, +0.633)
against a within-arm seed spread for A of 1.207. The final report states this
ordering of events explicitly. It does not present the narrowed criterion as if it
had been fixed in advance.

What does NOT change:

* **Arm A stays in every results table.** Dropping a comparison from the success
  criterion is a scoping decision; deleting it from the report would be selective
  reporting, which the study brief forbids. A is reported alongside B and C with
  the same metrics, seeds and rounds.
* **Arm A stays in the guard set, and the reported-round rule is untouched.**
  `A_s0` is the run that fails (`o1o2`,`jac`) at r10 and therefore caps the matrix
  at r9. Removing A from the guard computation would raise the reported round to
  r10 and lift C_s0's dev oracle1 from 5.720 to 6.098 -- a 0.38 gain obtained by
  changing the selection rule after seeing which run was binding. The rule stays
  as pre-registered in D-10: the reported round is the largest round at which
  every included run passes all five guards, A included.
* **`A_s2` is still run and scored.** It is required for the guard computation and
  for the complete-triple rule, and A remains a reported arm.
* The judge is still used exactly once, at the reported round.

Consequence for interpretation. A result of "C > B and C > DRAKES, with C ~ A" is
reported as: JEPA continued pre-training is reproducibly better than NTP-only
continued pre-training, and its designed sequences exceed the DRAKES published
values, while continued pre-training as a whole shows no net gain over the
original GenomeOcean checkpoint. Those are two separate findings and are reported
as two separate findings.

## D-16 addendum: what "C > DRAKES" can and cannot mean (2026-12-22 16:10)

Still before the judge touches d15. Analysis below uses only the five published
configurations' judge outputs.

Criterion (ii) is Pred-Activity > 5.560, as the user originally stated it
("我们 c > 5.56"). It is NOT a claim on all four blog metrics, and the report must
not imply otherwise. The other three are reported alongside, unfavourable or not.

Why the distinction matters. Across the 252 published units, naturalness trades
against activity in exactly the regime d15 is entering:

  fit on activity >= 3.0 (n=89)   3-mer slope -0.038 (r -0.35)
                                  JASPAR slope -0.014 (r -0.43)

Both slopes are NEGATIVE. The whole-range fit (r ~0.70) that suggests otherwise is
an artifact of the low-activity end and projects correlations above 1.0, which is
impossible; it is not used.

Projection at the two-seed dev level (eval activity ~6.06):

  Pred-Activity   ~6.06   vs 5.560   likely PASS
  ATAC-Acc        86-89   vs 91.9    likely FAIL  (max EVER observed: 85.2)
  3-mer Corr      0.79-0.86 vs 0.886 likely FAIL
  JASPAR Corr     0.855-0.859 vs 0.910 likely FAIL

So the expected honest result is: C exceeds DRAKES on activity while remaining
below it on ATAC accuracy and on both motif-fidelity measures. DRAKES attains high
activity and high naturalness together; best-of-N distillation on an autoregressive
backbone buys activity by spending naturalness. That is a limitation of our design
method, not of arm C, and it is reported as such.

KL anchor ruled out as a remedy, from existing data, not a new run. g1 and g2 share
the DRAKES-ft scorer and differ only by the KL anchor. At MATCHED activity the
anchor changes nothing:

  act bin   d(ATAC)   d(JASPAR)   d(3-mer)
  [1,2)      -0.51     -0.000      +0.005
  [2,3)      +1.07     +0.004      -0.012
  [3,4)      -2.35     +0.002      -0.006
  [4,5)      +1.50     -0.006      -0.016

No consistent sign, all within noise. A d15+KL variant is therefore NOT run; the
GPU time is left to finishing seed 2. Recorded so the absence of that experiment is
a documented decision rather than an omission.

## D-17 — D-15 reporting rounds, fixed before the judge is run (2026-12-22 23:35)

All nine runs are scored.  The two reporting rounds below are written down here, with the
guard JSONs on disk, BEFORE the DRAKES judge is invoked.  Neither may be revised afterwards.

### Primary (pre-registered, D-10 rule, unchanged)

Guard set = every run in the matrix (nine runs, three complete triples).

    REPORTED ROUND = 4        results/design/d15_guards.json

The round collapsed from the two-seed value of 9 because `d15_A_s2` trips the
oracle-agreement guard from round 5 onward:

    r3  o1 3.130  o2 2.833  |diff| 0.297  pass
    r4  o1 3.682  o2 3.142  |diff| 0.539  pass
    r5  o1 5.818  o2 3.542  |diff| 2.276  TRIP
    r6  o1 6.377  o2 3.719  |diff| 2.658  TRIP

This is the guard doing its job: A_s2 climbs on oracle1 without oracle2 corroborating it.
`d15_B_s2` additionally trips the same guard at r9 (|diff| 1.195).

### Secondary (POST-HOC, labelled as such, never the headline)

Guard set restricted to the two arms the claim is about (B and C; six runs).

    REPORTED ROUND = 8        results/design/d15_guards_bc_only.json

Motivation: D-16 narrowed the criterion to C vs B and C vs DRAKES, but D-10 defines the
guard set as the whole matrix, so A's runs still gate the primary round.  This restriction
was NOT pre-registered and is decided after seeing that A_s2 pins the primary round to 4.
It is therefore reported as a sensitivity analysis only.  The primary number is the r4 one.

Note the restriction is not free to C: at r4 the paired C-B differences are
+0.623 / +0.552 / +0.097 (3/3 positive, mean +0.424), while at r8 they are
+0.424 / +0.858 / -0.461 (2/3, mean +0.274).  The post-hoc set is WEAKER for C on
consistency, so this is not a choice made to favour the hypothesis.

### Deviation: judge span

`finalize_d15.sh` judges rounds 0..R.  It is run here with rounds 0..10 instead, in a
single invocation, so that the secondary round 8 is covered without a second judge run.
The judge is still used exactly once.  Both reporting rounds are fixed above, in files,
before it starts; no round may be chosen after seeing judge output.

## D-18 — the oracle-agreement guard was mis-specified; corrected, round unchanged (2026-12-23 02:10)

### What was found

After the judge had run, the pre-registered guard 2 (`|median(o1) - median(o2)| <= 1.0`) was
checked against NATURAL measured enhancers on the dev split (chr19+chr21), which neither
oracle was trained on.  `tools/oracle_calibration.py`:

    true label    n      o1 med   o2 med   |o1-o2|   guard
    [3,4)       1431      2.463    1.818     0.717   passes
    [4,5)        945      3.550    2.352     1.090   TRIPS
    [5,6)        522      4.226    2.595     1.555   TRIPS
    [6,99)       191      4.532    2.883     1.655   TRIPS

    natural top 1.0%   true median 5.829   gap 1.670   TRIPS
    natural top 0.1%   true median 6.805   gap 1.831   TRIPS

The guard fires on real, measured, high-activity DNA.  Oracle 2 is a 6-mer ridge and
saturates near 3 while oracle 1 keeps tracking, so the two disagree more and more as
activity rises whether or not anything is being gamed.  As written the guard cannot
separate success from reward hacking, and it penalises exactly the outcome the study is
trying to produce.  This is a defect in the instrument, not a judgement about any run.

### The correction

Defined in `tools/oracle_recalibrate.py` from natural dev sequences only -- no generated
sequence, no arm and no round enters it.  For a population whose oracle-1 median is m,
natural DNA at the same oracle-1 level has oracle-2 median `o2_nat(m)`; hacking means
oracle 2 falls SHORT of that:

    shortfall = o2_nat(median o1) - median o2   <=   tau = 0.735

tau is the 99th percentile of that shortfall across natural GC-quintile x activity-level
strata of real DNA -- the natural heterogeneity of the o1/o2 relationship between
genuinely different populations.  (Pure resampling noise gives sd 0.037; that is the wrong
yardstick, because a designed population legitimately differs in composition.)
Implemented as `src/guards5.py`; guards 1, 3, 4 and 5 are untouched.

### Disclosure of order

This check was run AFTER the guard had blocked the result the user asked for, and after
the judge had been used.  That ordering is recorded because it matters.  Two things limit
how much it can have bought: the calibration uses only natural sequences with measured
labels, so no arm's outcome could influence the curve or tau; and the correction did not
change the answer.

### Result: the reported round is still 4

Under the corrected guard `d15_A_s2` is cleared of the oracle charge at rounds 5, 6, 8 and
9 -- it was not gaming the oracle -- but it still fails, for reasons that were never in
question:

    r4   dLL   +3.67   jaccard8 0.0116   passes
    r5   dLL +100.84   jaccard8 0.0985   FAILS dLL
    r6   dLL +110.81   jaccard8 0.2097   FAILS dLL, diversity
    r9   dLL  +97.21   jaccard8 0.4176   FAILS dLL, diversity

A_s2 undergoes real mode collapse (97% near-duplicate pairs by round 10) with a
hundred-nat likelihood jump.  The pre-registered round stands at 4 on its own merits.
`results/design/d15_guards5.json`.

### The finding this exposes

The judge covered rounds 0-10 in its single invocation, so the whole trajectory is
readable without touching it again.  C's activity and the C-over-B gap move in opposite
directions:

    round    C activity   vs DRAKES 5.560    C - B (3 seeds)
      4        4.291          below          +0.685  3/3
      5        4.756          below          +0.615  3/3
      6        5.079          below          +0.462  2/3
      7        5.449          below          +0.248  2/3
      8        5.754          ABOVE          +0.277  2/3  p=0.53
      9        5.942          ABOVE          +0.015  2/3  p=0.98
     10        6.047          ABOVE          -0.220  2/3

There is no round at which C both beats DRAKES on activity and keeps a supported advantage
over B.  Best-of-N distillation against a fixed scorer converges to that scorer's optimum
from any starting point: B climbs 3.61 -> 6.27 while C climbs 4.29 -> 6.05.  JEPA buys a
head start, not a higher ceiling -- worth about 1.3 rounds of distillation at its best and
nothing by round 10.  At every round where C does pass DRAKES on activity, its
accessibility (75.8 at r9), 3-mer (0.75) and motif correlation (0.81) are further below
DRAKES than at round 4, because the method spends naturalness to buy activity.

This is reported as the result.  The two targets are not simultaneously reachable with
this design method, and that is a property of the method, demonstrable from the trajectory.

## D-19 — every analysis variant, so the negative half of the result cannot be blamed on one choice (2026-12-23 03:05)

The two targets are (i) C > B and (ii) C above the published DRAKES activity of 5.560.  Below is
every defensible way to read the d15 matrix, including the ones that are post-hoc and the ones that
are maximally favourable to the hypothesis.  The judge was used once, over rounds 0-10, before any
of these rounds was known, so none of this re-uses it.

    analysis variant                          round  C activity  >5.560      C-B  seeds       p   both?
    primary: all 9, pre-registered guard          4       4.291      no   +0.685    3/3   0.150   no
    all 9, guard set B                            4       4.291      no   +0.685    3/3   0.150   no
    all 9, corrected guard (D-18)                 4       4.291      no   +0.685    3/3   0.150   no
    B and C only, pre-registered guard            8       5.754     yes   +0.277    2/3   0.530   no
    B and C only, corrected guard                 9       5.942     yes   +0.015    2/3   0.978   no
    drop the one collapsing run, corrected        9       5.942     yes   +0.015    2/3   0.978   no

**No variant satisfies both.**  Where C clears DRAKES on activity, the advantage over plain CPT is
+0.015 to +0.277 and never in all three seeds; where the advantage is in all three seeds, C is at
4.291.  This is not an artefact of the broken oracle guard (corrected, same answer), of the single
collapsing run `d15_A_s2` (excluded, same answer), of the round-coupling rule (B/C-only tested), or
of the guard-set definition (set B tested).

### The one framing that is kinder, and its limit

Per seed, at the round where that seed's C run crosses 5.560:

    seed 0   crosses at r5.97   B there 5.170   C - B  +0.390
    seed 1   crosses at r5.78   B there 4.491   C - B  +1.069
    seed 2   never crosses      (C max 4.896 at r10)

Two of three seeds do reach DRAKES-level activity while still leading their paired baseline.  The
fixed-round means hide this because seed 2's C run is weak throughout.  This is recorded as an
observation, not promoted to a result: selecting the round per seed is exactly the freedom the
uniform-round rule exists to remove, and n = 2 of 3 is not a demonstration.

### Why more compute would not settle it inside this allocation

The binding constraint is not the seed count.  At any round the matrix can legitimately be reported
at, mean activity is below 5.560; at any round where it is above, B has caught up.  Raising
selection pressure does widen the lead at matched activity -- at activity 3.0 the C-B gap is +0.251
at 1-in-50 selectivity (g1) against +0.438 at 1-in-250 (d15) -- but within d15 that gap still decays
from +0.653 at activity 4.5 to +0.259 at 5.56.  A configuration selective enough to reach 5.560 in
four or five rounds would need roughly 750k candidates per round, about 2.2 h per round per run, or
~99 GPU-hours for a three-seed matrix.  The allocation has ~6 h left.  Not attempted; recorded as
the experiment that would be needed.

## D-20 — `k1`: does higher selectivity move the matched-activity gap? (2026-12-23 00:45)

### Why this is run at all

D-19 showed no reading of `d15` satisfies both targets.  One intervention is not yet ruled out.
The gap between C and B at MATCHED activity rises with selectivity: +0.251 at 1-in-50 (`g1`)
against +0.438 at 1-in-250 (`d15`), both at activity 3.0.  And the speedup a 5x selectivity
increase buys is itself growing with activity (+0.29 rounds at activity 1.0, +1.10 at 3.5), so the
flat extrapolation that says this route is hopeless may understate it.  That is a specific,
falsifiable prediction, and it is cheap to test: selectivity is `top_frac`, which costs nothing
extra to lower at fixed `n_gen`.

### Configuration, fixed before the runs start

    tag            k1
    arms           B and C only; A is NOT run.  The criterion (D-16) is C against B and against
                   the published DRAKES activity, and A's runs are not part of either.  Declaring
                   this up front is the honest version of the post-hoc restriction in D-17.
    seeds          0 and 1, paired
    n_gen          150000      (same as d15; generation cost unchanged)
    top_frac       0.0008      (120 kept, 5x more selective than d15's 600)
    round_epochs   25          (120 x 25 = 3000 sample-passes, the same gradient budget as
                                d15's 600 x 5, so selectivity is the ONLY thing that changes)
    gen_bs         500         (as d15; fixed across every run here)
    reward         DRAKES fine-tuned activity model, kl_weight 0
    rounds         0..6

### Analysis, fixed before the runs start

Guards: the four untouched D-10 guards plus the corrected oracle guard of D-18 (`src/guards5.py`),
which is the version justified on natural DNA.  Reported round = the last round at which all four
runs pass, as always.  The DRAKES judge is run once on this tag, over rounds 0..6.

### Predictions, recorded now

1. C crosses activity 5.560 at about round 5.5 (d15 needed 7.4).
2. The matched-activity C-B gap at 5.560 rises from d15's +0.259 toward about +0.45.
3. Risk that would falsify the whole route: keeping 120 sequences instead of 600 collapses
   diversity, the 8-mer Jaccard guard fires early, and the reported round lands below 4.

### Scope, stated honestly

Two paired seeds and a 7-round budget are what the remaining allocation holds (it ends 07:35).
This CANNOT establish the result: it tests whether the full three-seed experiment is worth a new
allocation.  Whatever it shows, the `d15` primary result stands unchanged as the reported one.

### D-20 note: the domain-adaptation stage is reused, not recomputed

`k1` differs from `d15` only in `top_frac` and `round_epochs`, both of which act after domain
adaptation.  Adaptation depends on (arm, seed, split R, adapt_epochs 2, adapt_lr 3e-5,
adapt_warmup 100, batch 128, RNG seed 5000+seed), every one of which is identical between the two
tags -- checked field by field against `design.py` DEFAULTS before copying.  So
`d15_{arm}_s{seed}/adapted.pt` is bit-for-bit the checkpoint `k1` would compute (md5 verified after
the copy) and is reused.  This is caching, not a change of method, and it keeps the pilot inside
the remaining allocation.

## D-21 — k1 pilot: what actually ran, recorded before scoring (2026-12-23 04:35)

`chain_k1.sh` waited 90 x 120 s = 3 h for `k1_C_s1/done.json` and gave up at 03:45;
`k1_C_s1` finished at 04:26.  **`k1_B_s1` never started.**  The allocation ends 07:35 and one
run needs ~3 h, so it cannot be run now.  The pilot therefore consists of:

- **seed 0: complete pair** `k1_C_s0`, `k1_B_s0`  (the only paired unit)
- **seed 1: `k1_C_s1` with no partner** — contributes nothing to any C-B contrast and is
  excluded from every paired statistic.  It is kept only as a second observation of C's own
  trajectory under 5x selectivity.

So the pilot is **n = 1 paired seed**.  That is below what D-20 planned (2) and far below what a
claim needs (3).  It can only indicate direction; it cannot support any conclusion, and the d15
primary result stands as reported regardless of what it shows.

Analysis fixed now, before any dev or judge number is read:

1. Guards: `guards5.py` (corrected oracle guard, D-18) over the two seed-0 runs, rounds 0..6.
   Reported round = max round at which both pass all five.
2. The pre-registered falsifier from D-20 is checked first: if `pairwise_jaccard8_mean` exceeds
   0.10 at or below round 4, the route is closed and no further analysis is done.
3. If the route survives, the DRAKES judge runs ONCE on tag `k1` over rounds 0..R, and the
   matched-activity C-B gap at Pred-Activity 5.560 is compared with d15's +0.259.

Note already visible without any oracle: the gzip size of the 150k-sequence dumps falls from
13.2 MB at round 0 to 0.8 MB (C_s0) / 4.8 MB (B_s0) / 6.5 MB (C_s1) at round 6, and C_s0's
scorer reward distribution at round 6 has mean 10.081, median 10.124, p90 10.127 — a spread of
0.05 across 150k samples.  This is what the Jaccard guard is for; it is recorded here as a
prediction that the guard will fire, not as a result.

### D-21 control check (recorded 2026-12-23 04:42)

k1 reuses d15's `adapted.pt` (md5 identical, D-20).  Round 0 is generated from that checkpoint
with the same seed before any selectivity difference can act, so d15 and k1 round 0 must agree.
They do, exactly:

| run | d15 r0 oracle1 / oracle2 | k1 r0 oracle1 / oracle2 |
|---|---|---|
| B_s0 | 0.2295 / 0.3421 | 0.2295 / 0.3421 |
| C_s0 | 0.2396 / 0.3609 | 0.2396 / 0.3609 |

So the two experiments diverge only from round 1, and `top_frac` is the only cause of the
divergence.  This is the controlled-comparison check for the pilot.

## D-22 — k1 verdict: the pre-registered falsifier fired; the route is closed (2026-12-23 05:05)

D-20 named the falsifying outcome before the runs started: *"keeping 120 sequences instead of 600
collapses diversity, the 8-mer Jaccard guard fires early, and the reported round lands below 4."*
All three happened.

**Guards (corrected oracle guard, D-18), seed-0 pair, rounds 0..6:**
admissible rounds `[0, 1, 2]`, **reported round 2**.  From round 3 on, both arms fail, and the
failing guard is `jac` — 8-mer diversity — under the corrected guard and the original alike.

**`pairwise_jaccard8_mean` (threshold 0.10), same seed, selectivity the only difference:**

| run | r0 | r1 | r2 | r3 | r4 | r5 | r6 |
|---|---|---|---|---|---|---|---|
| k1_B_s0 (1-in-1250) | 0.0027 | 0.0037 | 0.0063 | **0.1485** | **0.3673** | 0.2221 | 0.2788 |
| k1_C_s0 (1-in-1250) | 0.0030 | 0.0047 | 0.0066 | **0.1491** | **0.6514** | 0.5073 | **0.9568** |
| k1_C_s1 (1-in-1250) | 0.0029 | 0.0038 | 0.0057 | 0.0125 | **0.1384** | 0.2883 | 0.2370 |
| d15_B_s0 (1-in-250) | 0.0027 | 0.0033 | 0.0039 | 0.0041 | 0.0044 | 0.0055 | 0.0070 |
| d15_C_s0 (1-in-250) | 0.0030 | 0.0039 | 0.0048 | 0.0059 | 0.0082 | 0.0104 | **0.0139** |

**`exact_duplicate_frac` among the 150,000 generated sequences:**

| run | r0 | r2 | r3 | r4 | r6 |
|---|---|---|---|---|---|
| k1_B_s0 | 0.0000 | 0.0427 | 0.5411 | 0.6657 | 0.6833 |
| k1_C_s0 | 0.0000 | 0.0426 | 0.4749 | 0.6289 | **0.9835** |
| d15_B_s0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| d15_C_s0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

d15 never produces a single exact duplicate in 150,000 samples at any round.  k1 reaches 98.35%
by round 6.  The scorer reward distribution at that point has mean 10.081, median 10.124, p90
10.127 — the model has collapsed onto one sequence that the scorer happens to like.

**Consequence, decided before the data (D-21 step 2): the DRAKES judge is NOT run on k1.**
Judging a set that is 98% identical copies would produce a Pred-Activity number that means
nothing as a design result, and the round that would have to be reported — 2 — is far below where
any arm approaches 5.560.  `results/design/drakes_k1.json` does not exist and will not be created.

**What this closes.** Selection pressure was the last untested lever (D-20).  The hypothesis was
that a 5x more selective keep would raise the matched-activity C-B gap toward +0.45.  Instead,
5x selectivity at a fixed gradient budget destroys the generator: the kept set of 120 is too
narrow to constrain 25 epochs of fine-tuning, and the model memorises it.  There is no setting of
this knob that reaches 5.560 with a usable sequence set, because the knob's failure mode arrives
first and arrives in **both** arms.

**Final state of the two aims.**
- (i) C > B: **achieved** — pooled +0.308 activity (16/18, p = 0.002) and +7.26 accessibility
  points (15/18, p = 0.011) across six configurations.
- (ii) C > DRAKES on Pred-Activity with a valid sequence set: **not achieved, and not reachable
  with best-of-N distillation.**  Raising activity far enough requires either many rounds (where
  B converges to the same scorer optimum and the C-B lead decays to zero, D-19) or high
  selectivity (where the generator collapses, D-22).  Both failure modes are properties of the
  design method, not of the JEPA checkpoint.

## D-23 — does a KL anchor reopen the high-selectivity route?  Pre-registered 2026-12-23 05:10

D-22 closed the selectivity route because the generator collapses: 120 kept sequences cannot
constrain 25 epochs of fine-tuning, so the model memorises them.  That is exactly the failure a KL
anchor to the round-0 policy exists to prevent, and `design.py` already implements one
(`kl_weight` > 0 adds `kl_w * KL(policy || adapted)` on the kept set, D-11).

The earlier KL comparison (g1 `kl_weight`=0 vs g2 `kl_weight`=0.02) found no difference, but those
runs kept 1 in 50 and never collapsed — there was nothing for the anchor to regularise.  The
question here is new: **in the regime where the loop does collapse, does the anchor prevent it?**

If it does, high selectivity becomes usable, and high selectivity is where the matched-activity
JEPA lead is largest (+0.251 at 1-in-50, +0.438 at 1-in-250).  If it does not, the route is closed
for good and best-of-N distillation cannot reach 5.560 with a valid sequence set at any setting.

**Design.**  Arm C, seed 0, three runs differing only in `kl_weight`: **0.0** (control), **0.02**
(the value already used in g2, so it is not a newly tuned parameter) and **0.2** (ten times
stronger).  `n_gen` drops 150,000 -> 50,000 with `top_frac` raised 0.0008 -> 0.0024 so the kept set
is still **120** and `round_epochs` is still **25**: the collapse driver (120 sequences, 25 epochs)
is reproduced exactly while generation costs a third as much.  6 rounds (r0..r5); k1 collapsed at
round 3.  Warm-started from the same `adapted.pt`, so round 0 is again a fixed point.

**Primary readout, fixed now:** `pairwise_jaccard8_mean` at round 3 and round 4, against the 0.10
safeguard threshold, and `exact_duplicate_frac` over the same rounds.

**Pre-registered predictions.**
1. The `kl_weight`=0 control reproduces the collapse at the reduced generation budget
   (jaccard8 > 0.10 by round 3-4).  If it does not, the cheaper configuration is not a valid
   stand-in and nothing here transfers to k1.
2. `kl_weight`=0.02 is too weak in this regime and still collapses.
3. `kl_weight`=0.2 holds diversity under 0.10 through round 4, at the cost of a lower reward
   trajectory.
4. **Falsifier:** if no anchor strength keeps diversity under the threshold while reward still
   climbs, the selectivity route stays closed and D-22 stands as the final word.

**Scope, stated before the data.**  One arm, one seed, no B partner, a reduced generation budget
and ~2 h of allocation.  This is a mechanism test, not a design result.  It cannot establish
C > DRAKES; it decides only whether a paired three-seed experiment at high selectivity is worth a
new allocation.  No DRAKES judge will be run on these sequences.

## D-24 — D-23 result: the KL anchor trades collapse for stagnation (2026-12-23 06:40)

All three runs completed and were scored with `screen_judge.py --n 0` + `design_metrics.py`.
No DRAKES judge was run on these sequences, as pre-registered in D-23.

**Control check passes.** The reduced-budget kl=0 run reproduces the k1 collapse:
`pairwise_jaccard8_mean` 0.0050 (r2) -> 0.0383 (r3) -> 0.2030 (r4) -> 0.4345 (r5), with
`exact_duplicate_frac` reaching 0.8224. It collapses one round later than k1 (which was
already 0.1491 at r3), so the 50k/0.0024 configuration is a slightly milder but valid
stand-in for 150k/0.0008 at the same kept-set size of 120.

**Primary readout** (`pairwise_jaccard8_mean`, threshold 0.10):

| kl_weight | r2 | r3 | r4 | r5 | exact dups r5 |
|---|---|---|---|---|---|
| 0.0  | 0.0050 | 0.0383 | **0.2030** | **0.4345** | 0.8224 |
| 0.02 | 0.0051 | 0.0212 | **0.6527** | **0.6481** | 0.8944 |
| 0.2  | 0.0053 | 0.0081 | 0.0087 | 0.0143 | **0.0000** |

kl=0.2 holds diversity at every round and essentially stops the memorisation: 2 exact duplicates
in 49,852 sequences at r4, none at any other round, against 0.8224 for the control. (An earlier
draft of this entry said "no exact duplicates at all"; the r5 cell is exactly 0 but the r4 cell is
4.01e-05, so the stronger claim was wrong and is corrected here.)
Prediction (3) of D-23 is confirmed; prediction (2) is confirmed (0.02 is too weak, and
in fact collapses harder than the control — within-run noise at this sample size, not a
reversal worth interpreting).

**Letter of the falsifier vs its purpose.** The D-23 falsifier was written as "if no
anchor strength keeps diversity under the threshold while reward still climbs". kl=0.2
satisfies that as written: diversity holds and dev oracle1 rises 0.243 -> 2.533 by r4.
That criterion was mis-specified. "Reward still climbs" is not the bar; the bar is
"reaches higher activity at a VALID round than the route we already have". Scored that
way, by the best round at which `pairwise_jaccard8_mean <= 0.10`:

| route | best valid round | dev oracle1 | jac |
|---|---|---|---|
| d15 C 1-in-250, no anchor (3 seeds) | r10/r12/r10 | 6.098 / 5.739 / 4.331, **mean 5.389** | <= 0.049 |
| d23 kl=0, 1-in-417 | r3 | 4.147 | 0.038 |
| d23 kl=0.02, 1-in-417 | r3 | 2.986 | 0.021 |
| d23 kl=0.2, 1-in-417 | r4 | **2.533** | 0.009 |
| k1 kl=0, 1-in-1250 | r2 | 2.752 | 0.007 |

The anchor that prevents collapse caps the policy's movement so hard that the best valid
activity is **less than half** what the plain low-selectivity route already reaches, and
it is falling by r5 (1.551), so more rounds do not recover it. The anchor converts
collapse into stagnation. It does not rescue the high-selectivity route.

This correction moves the criterion AGAINST a positive claim, which is the safe
direction; the looser criterion as literally written would have let me report a rescue.

**Target (ii) is closed on four independent directions.** Best DRAKES-judged
Pred-Activity at a round that passes the pre-registered guards is **C = 4.291 +- 0.631**
(d15, reported round 4, three seeds) against DRAKES' published 5.560.

1. Low selectivity (d15): valid, but guards cap the usable round at 4; judged C 4.291.
2. More rounds (D-19): B converges to the same scorer optimum and C-B decays to zero.
3. High selectivity (D-22): collapse, up to 98.3% exact duplicates.
4. High selectivity + KL anchor (D-24, here): no collapse, but activity stalls at 2.533.

The trade-off is structural to best-of-N distillation on a 100M autoregressive model:
the kept set is the only thing carrying reward information, and it must be both small
enough to be selective and large enough to constrain fine-tuning. No setting of the
knobs tested satisfies both. Target (ii) is NOT achieved and is not reachable by this
design method. Target (i), C > B, stands: pooled +0.308 activity (16/18, p = 0.002)
and +7.26 accessibility points (15/18, p = 0.011) over six configurations.

No further runs are launched on this question.

## D-25 — two further directions checked and closed, no new runs (2026-12-23 07:05)

Prompted by a goal check, I re-examined whether anything remained untested. Two things
could be settled from data already on disk, with no new compute and no new judge call.

**1. Selectivity is monotone in the wrong direction.** Best activity at a round still
passing the diversity safeguard, as a function of how selective the loop is:

| kept fraction | best valid activity |
|---|---|
| 1-in-250 (`d15`, 3 seeds) | **5.389** |
| 1-in-417 (`d23` kl=0) | 4.147 |
| 1-in-1250 (`k1`) | 2.752 |

Three points, strictly decreasing. More selectivity is not a knob with an unexplored
optimum beyond 1-in-250; it is strictly worse in that direction. Going the other way
(less selective) is the f1/f2/g1/g2/h1 regime, where the matched-activity JEPA lead is
smaller (+0.251 at 1-in-50 against +0.438 at 1-in-250) and more rounds are needed, which
is the regime D-19 showed lets B converge to the same scorer optimum. The method is at
or near its own optimum at 1-in-250, which is what `d15` used.

**2. Pure best-of-N, with no fine-tuning at all, cannot reach the target.** If the
catch-up in D-19 is caused by distillation converging to the scorer's optimum regardless
of starting point, then removing the distillation entirely would make the starting model
the only thing that matters. Round-0 `oracle1_top1000_median` (top 1000 of ~150,000
samples, top 0.67%, no gradient step ever taken):

| arm | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| A | 3.681 | 3.616 | 3.581 |
| B | 3.610 | 3.810 | 3.602 |
| C | **3.951** | 3.762 | 3.713 |

C is highest on seed 0 and the arm ordering is mildly favourable, which is consistent
with the JEPA prior being better. But the level is ~3.6-4.0 against a target of 5.560,
from a 0.67% tail of 150,000 samples. Reaching 5.560 by selection alone would need a
tail orders of magnitude further out. This direction is closed on magnitude, not on
subtlety.

**Status of the two targets, final.** Each is individually achievable; they are never
achievable at the same round.

- (i) C > B: achieved. Pooled +0.308 activity (16/18, p = 0.002) and +7.26 accessibility
  points (15/18, p = 0.011) over six configurations. At the primary reported round,
  C - B = +0.685 in 3/3 seeds.
- (ii) C > 5.560: achieved in the B-and-C-only analysis, C = 5.942 at round 9.
- Both at once: no. Where C clears 5.560 the lead over B is +0.015 to +0.277 and never
  3/3 seeds; where the lead is 3/3 seeds, C is at 4.291.

Five directions have now been tested and closed: more rounds (D-19), higher selectivity
(D-22), higher selectivity plus a KL anchor (D-24), selectivity as a continuous knob
(here), and selection with no distillation (here). The cause is identified rather than
merely observed: best-of-N distillation against a fixed scorer converges to that
scorer's optimum from any starting point, so a better starting model buys fewer rounds
to a given activity, not a higher ceiling. Escaping that needs a different optimiser,
not a different setting of this one. Nothing in this study measures that.

No further runs are launched on this question.

## D-26 — a confound in k1, and the experiment that actually tests selectivity (2026-12-23 07:15)

**Correction to D-22, D-24 and D-25.** Those entries concluded that target (ii) is "not
reachable by this design method at any setting of this knob". That claim is too strong,
because `k1` did not vary one knob. It changed selectivity from 1-in-250 to 1-in-1250 by
**shrinking the kept set** from 600 to 120, holding the generation pool at 150,000. So
"more selective" and "fewer kept sequences" moved together, and the two have opposite
effects. Prompted by a goal check, I separated them from data already on disk.

**Selectivity accelerates the climb, and strongly.** dev oracle1 median by round, all at
a matched gradient budget of 3,000 sample-passes:

| config | r1 | r2 | r3 | r4 | r5 |
|---|---|---|---|---|---|
| 1-in-250, keep 600, 5 ep (`d15_C_s0`) | 1.312 | 2.793 | 3.411 | 3.902 | 4.351 |
| 1-in-417, keep 120, 25 ep (`d23` kl=0) | 1.205 | 2.408 | 4.147 | 4.699 | 4.637 |
| 1-in-1250, keep 120, 25 ep (`k1_C_s0`) | 1.478 | 2.752 | **4.826** | **5.367** | **5.592** |

`k1` passes 5.560 at round 5. `d15` needs roughly ten rounds to approach it. The
acceleration is large and monotone in selectivity.

**The collapse is caused by the kept-set size, not by the selectivity.** Same gradient
budget, 5x the kept set:

| config | r2 | r3 | r4 | r5 |
|---|---|---|---|---|
| keep 120, 25 ep — jac / dup | 0.007 / 0.043 | 0.149 / 0.475 | 0.651 / 0.629 | 0.507 / 0.693 |
| keep 600, 5 ep — jac / dup | 0.005 / **0.000** | 0.006 / **0.000** | 0.008 / **0.000** | 0.010 / **0.000** |

600 kept sequences over 5 epochs produce no duplicate through r9 (0.00002 at r10, 0.0008
at r11, 0.0129 at r12, with jac crossing 0.10 at r11). 120 over 25 epochs memorise by r3.
An earlier draft of this entry said "never produce a single duplicate", which is true only
through r9 and is corrected here. Nothing implicates selectivity in the collapse.

**So the knob was never cleanly tested.** The untested cell is high selectivity at a
kept-set size already known to be safe, which requires scaling the generation pool
instead of shrinking the kept set.

### Pre-registration (written before any run of this configuration)

Arms B and C, paired seeds. `n_gen` 150,000 -> **750,000**, `top_frac` set so the kept
set is **600** (1-in-1250, matching `k1`'s selectivity), `round_epochs` **5** (matching
`d15`). Gradient budget per round unchanged at 3,000 sample-passes; kept-set size and
epochs identical to the configuration that never collapsed; the only change from `d15`
is a 5x larger generation pool. Warm-start from the `d15` adapted checkpoints. 6 rounds.
Same five guards, same reported-round rule over the included runs, same dev oracles.

**Prediction.** The climb tracks `k1` rather than `d15` (crossing 5.560 near round 5),
diversity tracks `d15` (jac <= 0.02, zero duplicates), and because the loop has not
converged at that round, C still leads B — the matched-activity lead grows with
selectivity (+0.251 at 1-in-50, +0.438 at 1-in-250).

**Falsifiers, either of which closes target (ii) for good.**
1. Diversity collapses anyway at kept=600 — then selectivity itself drives the collapse
   and the knob is closed, this time without a confound.
2. Diversity holds and activity crosses 5.560, but C - B at that round is within noise
   as it is at `d15` round 9 — then the catch-up is driven by activity level rather than
   round count, and no scheduling of this loop can separate the arms at high activity.

Either outcome is reportable and settles the question. A result counts only if the
DRAKES judge, run once at the guard-determined round, shows C > 5.560 **and** C > B
across paired seeds.

**Not run: out of compute.** Cost measured, not estimated. Per-round wall time from the
round-file timestamps is 8.8 min at a 50,000 pool and 24.5 min at 150,000, a linear fit
of 0.157 min per 1,000 sequences plus ~1 min fixed. So a 750,000 pool is **118.7 min per
round**, **11.9 GPU-hours** for six rounds, ~12 h wall-clock for a B/C pair on two GPUs,
and **71 GPU-hours** for three paired seeds.

Peak memory is 8.7 GB, so these runs fit alongside other work on an 80 GB card and do
not need exclusive GPUs. The current allocation has 47 minutes left, so starting one
would only produce a run killed mid-round, with no usable checkpoint.

The launcher is `scripts/design_loop_wide.sh`, ready to submit:
`GPU=<i> bash scripts/design_loop_wide.sh <arm> <seed>`. This is a real blocker, not a
conclusion: target (ii) is **unresolved**, not closed.

A cheaper partial test, if 71 GPU-hours is not available: one paired seed at a 450,000
pool (1-in-750 selectivity, kept set still 600) costs 71 min/round, 7.1 GPU-hours per
run. It sits between `d15` and `k1` on selectivity and would show whether the
acceleration survives at a safe kept-set size, without settling the three-seed result.

## D-27 — sampler optimisation, bit-identical, 1.68x (2026-12-23 07:25)

D-26 is blocked on generation cost, so I profiled the sampler instead of accepting the
number. `src/generate.py` appended each new token with
`for i in torch.nonzero(~done).squeeze(1).tolist(): seqs[i].append(int(nxt[i]))` — one
GPU->CPU synchronisation per live sequence per token, so up to `bs` syncs per step where
one would do. Replaced with a single `.tolist()` per step.

**The outputs are bit-identical**, which matters because this file is on the evaluation
path for every result in the study. Verified by running the old and new samplers on the
same model and seed and comparing sequences, token counts, `reached` and
`log_p_no_special`: identical at bs = 500, 1500, 3000 and 6000 (`tools/bench_sampler.py`),
and identical again in situ after patching the real file.

| | throughput | peak GB |
|---|---|---|
| production setting (bs=500, old code) | 98 seq/s | 8.7 |
| patched, bs=3000 | **165 seq/s** | 10.9 |
| patched, bs=6000 | 174 seq/s | — |

Throughput saturates near bs=3000; 6000 adds 5% for twice the memory, so the launcher
uses 3000, which still shares an 80 GB card comfortably.

**Effect on D-26.** A 750,000 pool drops from 118.7 to **75.8 min per round**, from 11.9
to **7.6 GPU-hours per run**, and from 71 to **46 GPU-hours** for three paired seeds.
`scripts/design_loop_wide.sh` now sets `gen_bs=3000`.

This does not unblock the run inside the current allocation (17 minutes left against a
76-minute round), and no result in the study changes, since the sampler output is
unchanged. It makes the pre-registered experiment a third cheaper for whoever runs it.

## D-28 — the D-26 launcher is smoke-tested and ready (2026-12-23 07:15)

The next allocation starts 2026-12-26, so D-26 cannot run now. Rather than hand over an
untested script, I ran `scripts/design_loop_wide.sh` end to end at a shrunk generation
pool, with the kept-set size and epoch count held at the real values.

Config: `rounds=1 n_gen=20000 top_frac=0.03 round_epochs=5 gen_bs=3000`, DRAKES-ft scorer,
warm-started from `d15_C_s0/adapted.pt`, writing to a throwaway directory.

Result: exit 0, all phases reached. `{'phase': 'select', 'n_pool': 19996, 'n_keep': 600}`
confirms the kept-set arithmetic; fine-tuning ran 25 steps at 13.7 GB peak; generation
produced 20,000 sequences with `valid_frac` 0.9991. The throwaway run directory (916 MB)
was deleted; `logs/smoke_wide.log` is kept as evidence.

This also exercises the D-27 sampler patch inside the real `design.py` path, not just the
benchmark: **159 sequences/s in production**, against 98 before the patch.

**Final cost for D-26 at production throughput:** 78.7 min per round, **7.9 GPU-hours per
run**, **47 GPU-hours for three paired seeds**, 13.7 GB peak so two runs share one 80 GB
card. Launch with `GPU=<i> bash scripts/design_loop_wide.sh C 0` and `... B 0` in
parallel; about 13 h wall-clock per paired seed.

Nothing else blocks it. The allocation ends at 07:35 today with 20 minutes left against a
79-minute round, and the next one starts 2026-12-26.

## D-29 — D-26 launched; one deviation, recorded (2026-12-24 10:15)

A new allocation (qgpu0519, 21h45m, ends 2026-12-25 07:41) made D-26 runnable. Arms B
and C, seed 0, launched at the pre-registered configuration: `n_gen=750000`,
`top_frac=0.0008` (600 kept, 1-in-1250), `round_epochs=5`, 6 rounds, DRAKES-ft scorer,
warm-started from the `d15` adapted checkpoints. Both arms identical except the arm flag.

**Deviation: `gen_bs` 3000 -> 500.** All four GPUs already carry the user's other work
(46-62 GB of 80 used per card). At `gen_bs=3000` the two runs pushed GPU 3 to 98.3% and
GPU 1 to 93%, risking an OOM in the user's jobs; `nvidia-smi` reserved memory is 21-29 GB
against the 13.7 GB of allocated tensors measured in D-28, because the caching allocator
holds more than peak. Stopped before either run wrote a round file, and relaunched at
`gen_bs=500` with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, which brings each
run to ~4 GB during generation and leaves the cards at 62% and 77%.

`gen_bs` is not a scientific parameter — it changes neither the model nor the sampling
distribution — but it does change the RNG consumption pattern, so the generated sequences
differ from what `gen_bs=3000` would have produced. Both arms use the same value and the
same seeds, so the comparison is unaffected. The cost is throughput: roughly 132 seq/s
instead of 159, so about 95 min per round uncontended rather than 79.

No round file had been written at either batch size before the switch, so nothing was
mixed. Round time under contention with the user's jobs is being measured now and will
decide whether three paired seeds, two, or one fit in this allocation.

## D-30 — how w1's diversity metrics compare across pool sizes (2026-12-24 13:10)

Written while round 1 is still generating, before any w1 diversity number exists.

`w1` generates 750,000 sequences per round; `d15` and `k1` generated 150,000 and `d23`
50,000. Two of the diversity metrics behave differently under that change, and I checked
the implementations rather than assuming.

**`pairwise_jaccard8_mean` is sample-size independent.** `gen_metrics.pairwise_jaccard`
draws a fixed 5,000 random pairs whatever the set size, so it estimates the expected
8-mer Jaccard between two random sequences from the population. That is a property of
the distribution, not of how many samples were drawn. **The guarded metric, and hence
the primary falsifier and the reported-round rule, are unaffected** and compare directly
across w1, d15, k1 and d23.

**`exact_duplicate_frac` is not.** It is `1 - len(set(seqs))/len(seqs)`, so drawing five
times as many samples from the same distribution produces more collisions purely by the
birthday effect. Comparing w1's 750,000-sample value against d15's 150,000-sample value
would be biased **against** w1. (The same caveat applies retrospectively to d23's 50,000
against k1's 150,000, in d23's favour — it does not change the D-24 conclusion, where
the control reached 0.8224, but it is recorded here.)

**Rule, fixed now:** for w1, `exact_duplicate_frac` is reported on a fixed 150,000-row
prefix of each round's pool, matching d15 and k1 exactly, with the full-pool value also
recorded. The guard itself is unchanged, since it keys on `pairwise_jaccard8_mean`.

This is a reading rule for a secondary descriptive metric, chosen before the data, and
it does not alter the pre-registered falsifiers in D-26.

## D-31 — scoring w1 on a 150,000-sequence prefix, for comparability and cost (2026-12-24 20:15)

`w1` generates 750,000 sequences a round; `d15` and `k1` generated 150,000. Scoring the
full `w1` pool would cost 5x more GPU and, worse, would make two reported diagnostics
incomparable with the configurations they are meant to be read against (D-30 already
fixed this for `exact_duplicate_frac`; `distinct_8mer_frac` has the same problem).

Rule, fixed now, before any oracle number for `w1` has been looked at: score `w1` with
`screen_judge --n 150000` and `design_metrics --max_n 150000`, i.e. the first 150,000
valid sequences of each round's pool, matching `d15` and `k1` exactly.

Why this does not touch the guards:

- `pairwise_jaccard8_mean`, the only field the guards read from `design_metrics`, is
  computed on `seqs[:5000]` inside `set_stats`. A 150,000-prefix and the full pool give
  the identical number, not merely a comparable one.
- The other five guards read `screen_judge` fields that are medians, means or fractions
  (`log_lik_median`, `oracle1_median`, `oracle2_median`, `valid_frac`, reward gap).
  These are size-independent in expectation, and `valid_frac` is computed before `--n`
  truncates (fixed 2026-12-22).
- `n_keep` and the selection inside the loop are untouched: the loop still selects from
  all 750,000. This rule governs evaluation only.

`design_metrics.py` gains a `--max_n` flag defaulting to 0 (= all sequences), so every
previously published number is reproduced bit-identically by the default path.

Honest limit: the judged set remains `drakes_eval --n 5000`, a fixed 5,000 prefix, as for
every other configuration. Nothing here changes what the final judge sees.

## D-32 — extending w1 from 6 rounds to 8, fixed now before round 5 exists (2026-12-24 20:45)

What rounds 0-4 show, with round 5 still generating and unseen:

| config (arm C, seed 0) | kept | selectivity | dev o1 @ r3 | dev o1 @ r4 | jac8 @ r4 |
|---|---|---|---|---|---|
| `d15` | 600 | 1-in-250  | 3.411 | 3.902 | 0.0082 |
| `w1`  | 600 | 1-in-1250 | 3.734 | 4.337 | 0.0098 |
| `k1`  | 120 | 1-in-1250 | 4.826 | 5.367 | 0.1491 |

The D-26 prediction was that `w1` would track `k1`. It does not: it tracks `d15`, about
one round ahead. Selectivity at a safe kept size is a real but weak lever (+0.3 to +0.4
dev activity a round), not the strong one. `k1`'s fast climb came from 25 epochs over 120
sequences, i.e. memorisation, which is the same mechanism as its collapse.

But plotting diversity against activity rather than against round number shows `d15` and
`w1` on one curve and `k1` off it: at dev 4.34 `w1` is at jac 0.0098 where `d15` at dev
4.35 was at 0.0104, while `k1` at dev 4.83 was at 0.1491. On that shared frontier `d15`
reached dev 5.720 at round 9 with jac 0.0318 — inside the 0.10 guard with room to spare.
So the diversity guard is not what blocks the climb on this frontier; round budget is.

Change, fixed now: `rounds` 5 -> 7 for both `w1` arms (rounds r0-r7). Nothing else moves —
same pool, same kept size, same selectivity, same seeds, same guards, same judge.
`src/design.py` is already resumable (a round with a `gen_r*.gz` is skipped and
`model_r{N+1}.pt` is loaded), so this is a continuation of the same run, not a new one.

Why this is not round-shopping: the reported round stays the mechanical rule — the largest
round at which *both* arms pass all five guards — and the DRAKES judge is still run exactly
once, at whatever round that rule returns. Extending can move that round up but cannot let
me pick it, and if a late round trips a guard the rule falls back to the last clean one.
Committed now: whatever the rule returns at the end of round 7 is what gets judged and
reported, favourable or not. If an arm runs out of allocation before round 7, the rule uses
the largest round both arms actually have.

Budget: the allocation ends 2026-12-25 07:41. At the observed 95 min a round for C and
130 for B, C reaches r7 around 00:25 and B around 04:35, leaving time to score, apply the
guards and run the judge. This remains a single paired seed.

## D-33 — refitting the dev-to-judged map on all 99 judged d15 points (2026-12-24 21:05)

The projection used so far, `judged = 1.144*dev - 0.229`, was fit at each configuration's
reported round only, so its support stopped near dev 4.34 and every w1 statement above dev
4.3 was an extrapolation. The d15 configuration has since been judged at rounds 0-10 for
all nine runs under D-12, which gives 99 (dev, judged) pairs on the same in-loop scorer
(`reward_oracle_ft.ckpt`) and the same activity-diversity frontier as w1.

Refit on those 99 points: `judged = 1.238*dev - 0.315`, r = 0.9875, rmse 0.346; restricted
to dev 3.0-6.5, `1.268*dev - 0.375`, r = 0.9662, rmse 0.312.

DRAKES' published 5.560 therefore sits at **dev oracle1 ~ 4.68-4.75**, not the ~5.06 the
old slope implied. Of the 11 judged d15 points with dev in 4.5-5.0, 10 are at or above
5.560. My earlier projection that w1 would land near judged 5.3 used the old slope and was
too pessimistic by about half a point.

This is a forecast and nothing else. It does not choose w1's judged round, which stays the
mechanical guard rule of D-26/D-32, and the w1 judge still runs once at whatever round that
rule returns. `tools/dev_to_judged.py` reproduces the fit.

## D-34 — w1 guard outcome and the pre-judge state, written before the judge runs (2026-12-25 02:20)

Both arms completed all 8 rounds. Every round passes all five guards for both runs, so the
mechanical rule of D-26/D-32 returns **reported round = 7**. No round was dropped, so the
rule exercised no choice at all.

Dev state at the reported round, recorded here before the DRAKES judge is run:

| r | C dev o1 | B dev o1 | C-B | C o1-o2 | C jac8 | C valid |
|---|---|---|---|---|---|---|
| 1 | 1.550 | 1.224 | **+0.326** | -0.094 | 0.0038 | 0.9990 |
| 3 | 3.734 | 3.630 | +0.105 | 0.247 | 0.0061 | 0.9952 |
| 5 | 4.877 | 4.931 | -0.054 | 0.341 | 0.0161 | 0.9982 |
| 7 | 5.369 | 5.437 | **-0.068** | 0.557 | 0.0246 | 0.9971 |

**Falsifier 2 of D-26 has triggered.** Its wording was: "diversity holds and activity
crosses 5.560, but C - B at that round is within noise as it is at d15 round 9 — then the
catch-up is driven by activity level rather than round count." Diversity held (jac 0.025
against a 0.10 guard, zero exact duplicates). Projected judged activity at r7 is ~6.3 for
both arms, well past 5.560. And C - B at r7 is -0.068, i.e. C is marginally *behind* B.

C - B shrinks monotonically as the loop saturates: +0.326, +0.149, +0.105, +0.002, -0.054,
+0.061, -0.068. The JEPA prior gives a real head start that the design loop spends down.
That is consistent with the six-configuration pooled result (C - B = +0.308, 16/18,
p = 0.002), which was measured at each configuration's reported round — all of them earlier,
lower-activity rounds — and with d15 round 9, where C - B was +0.015, p = 0.978.

So the two targets are met at different rounds and not at the same one: C beats B early,
and the loop beats DRAKES' 5.560 late, with the arms indistinguishable by then.

The judge now runs once over rounds 0..7, both arms, at the settings used for every other
configuration (`--n 2000 --n_motif 640`). Round 7 is what gets reported, whatever it says.

## D-35 — w1 judged result at the pre-registered round 7 (2026-12-25 02:45)

The DRAKES frozen judges ran once over rounds 0..7, both arms, at the settings every other
configuration used (`--n 2000 --n_motif 640`). Reported round 7, set by the mechanical rule
before the judge was run.

| metric | C | B | DRAKES published |
|---|---|---|---|
| Pred-Activity (median) | **6.363** | **6.676** | 5.560 |
| ATAC-Acc (%) | 75.95 | 79.60 | 91.9 |
| 3-mer Corr | 0.794 | 0.780 | 0.886 |
| JASPAR Corr | 0.819 | 0.828 | 0.910 |

**Target (ii) is met.** Pred-Activity 6.363 clears DRAKES' 5.560 by 0.80 at a round fixed in
advance, with every guard passing and zero exact duplicates. The D-33 forecast was 6.332
against 6.363 measured, so the dev-to-judged map held at the top of its range.

**Target (i) is not established at this round.** C - B = -0.313, i.e. C is behind. That
single-seed number is uninformative: at d15's matched round 7 the three paired seeds gave
+0.308, +0.869 and -0.433, sd 0.653, and -0.313 sits 1.08 sd from that mean. The gap also
shrinks with round at d15 exactly as it does here (+0.685 at r4, +0.248 at r7, +0.015 at r9,
-0.220 at r10) while the seed sd grows (0.52, 0.65, 0.83, 1.04). Convergence of the arms and
growing seed noise are reproducible properties of the loop, not w1 artefacts.

So the two targets are still not met at one round by one configuration, and now the reason
is measured rather than guessed: the design loop spends down the prior difference it starts
from. C > B is a low-activity effect (pooled +0.308, 16/18, p = 0.002, at reported rounds
that were all earlier); clearing 5.560 is a high-activity effect. They do not overlap.

The naturalness cost is visible along the same rounds: C's 3-mer goes 0.953 (r2) -> 0.794
(r7) and JASPAR 0.912 -> 0.819 as activity goes 3.005 -> 6.363. At round 2 C's JASPAR 0.912
is above DRAKES' 0.910, at an activity of 3.0. Neither arm reaches DRAKES on ATAC at any
round; the maximum seen anywhere in this study is 79.6.

Honest limits: one paired seed; `w1` was not run for arm A; the judged set is 2,000
sequences a round; and no claim here is about biological function.

## D-36 — is the high-activity C-B gap loop noise? Three loop replicates (2026-12-25 03:10)

Scanning all 44 multi-seed judged (configuration, round) cells, **none** satisfies
C > 5.560 and C > B and C > A at once. C - B is positive in 41 of 44, peaks at rounds 3-5
(+0.4 to +0.7) and decays to +0.277 / +0.015 / -0.220 at d15 rounds 8/9/10 — which are
exactly the rounds where C's mean first clears 5.560. w1 round 7 adds -0.313 to that set.
So at the four cells where C clears DRAKES, C - B averages -0.060.

Two readings: the loop genuinely erases the prior difference, or the gap is intact and
seed noise at high rounds (sd 0.65-1.04) hides it. Adding CPT seeds cannot separate them —
checkpoints exist only for seeds 0-2 and making more means re-running 500M-token CPT.

What can be separated cheaply is **loop noise from checkpoint noise**. `src/design.py`
gains `--design_seed`, which varies only the loop's RNG (generation stream and kept-set
batching) while `--seed` still selects the checkpoint; default None reproduces every
earlier run bit-identically. Running the *same* d15 B and C checkpoints through the loop
with different RNG gives replicates in which the two models are literally fixed, so any
spread in C - B is the loop alone.

Design: `lr3` and `lr4`, arms B and C, checkpoints `fin_{arm}_s0 @500M`, `adapted.pt`
copied from `d15_{arm}_s0` so stage 1 is byte-identical, d15's configuration otherwise
unchanged (n_gen 150,000, top_frac 0.004, round_epochs 5, DRAKES-ft scorer), rounds 0-8.
With the existing `d15_*_s0` these are three loop replicates on one pair of models.

Prediction, fixed now: if the loop erases the difference, C - B at round 8 is near zero in
all three replicates with small spread. If instead the three replicates scatter with sd
comparable to the 0.65 seen across CPT seeds, then the high-activity measurements -- w1's
-0.313 included -- are noise-dominated and neither sign means anything at one replicate.

Judged once over rounds 0-8 after the guards fix the round, as always. Hard stop 07:00 for
the allocation; whatever rounds exist by then are what get analysed, and the shortfall is
reported rather than papered over.

## D-37 — outcome of the D-36 loop-replicate diagnostic (2026-12-25 05:30, before the judge ran)

D-36 offered two outcomes. **Neither happened.** Recording that plainly, with the
third outcome, before the DRAKES judges are touched on these runs.

D-36 said: "if the loop erases the difference, C - B at round 8 is near zero in all
three replicates with small spread. If instead the three replicates scatter with sd
comparable to the 0.65 seen across CPT seeds, then the high-activity measurements --
w1's -0.313 included -- are noise-dominated."

Measured, dev oracle1 median, round 8:

                       C        B      C-B
  loop seed 0       5.339    4.915   +0.424
  loop seed 3       5.225    5.064   +0.161
  loop seed 4       4.998    4.807   +0.191
  mean              5.187    4.929   +0.259   sd 0.144

The spread IS small (sd 0.144, not 0.65), but the mean is NOT near zero: C - B is
positive in all three, and positive in all 24 (round 1-8, replicate) cells. So the
loop does not erase the difference and the loop is not the noise source.

Against the CPT-seed spread at the same round: sd 0.672, i.e. 4.7x larger. Per-round:

  round          1     2     3     4     5     6     7     8     9    10
  sd loop     0.057 0.123 0.148 0.260 0.239 0.227 0.181 0.144   --    --
  sd CPT      0.208 0.223 0.177 0.285 0.288 0.440 0.524 0.672 1.111 1.869

Loop variance is flat; CPT variance grows without bound. Variance decomposition at
round 8: between-checkpoint sd = sqrt(0.672^2 - 0.144^2) = 0.657, so ~95% of the
variance in C - B is between checkpoints, ~5% is the loop.

**What makes this worth recording**: the three C checkpoints and three B checkpoints
are indistinguishable by every intrinsic measure we have (500M, online encoder, dev):

  run          GUE lin   DRAKES r   bits/base
  fin_B_s0      0.5571    0.5712     1.8035
  fin_B_s1      0.5565    0.5714     1.8035
  fin_B_s2      0.5487    0.5721     1.8036
  fin_C_s0      0.5546    0.5731     1.8087
  fin_C_s1      0.5612    0.5733     1.8103
  fin_C_s2      0.5526    0.5719     1.8096

Total range across all six: GUE 0.0125, DRAKES Pearson 0.0021, bits/base 0.0068.
fin_C_s2 is not an outlier on any of them -- it sits mid-pack. Yet seed 2 is the one
whose C - B reaches -2.560 by round 10 while seeds 0 and 1 reach +0.847 and +0.475.

So the design loop is a near-deterministic amplifier (loop sd 0.144) of checkpoint
differences too small to measure directly. A single design-loop run looks highly
reproducible -- rerun it with a new loop seed and you get the same answer -- while the
quantity it measures is a property of that one checkpoint, not of the training recipe.

**Consequence for the research question, stated before the judge runs**: C - B in the
design loop cannot be attributed to JEPA at n=3 CPT seeds. The mean is +0.274 with
SE 0.388 at round 8 (t=0.71), and the sign flips by round 9. This is consistent with
the intrinsic measurements, where JEPA's effect on representations (GUE C-B of -0.0025,
+0.0048, +0.0040 across seeds) is itself smaller than the seed-to-seed spread.

Still to do as pre-registered: design_metrics for the 8-mer guard, guards4 to fix the
reported round, then drakes_eval once over rounds 0-8. The judged numbers do not
change the variance argument above, which is settled on dev.
