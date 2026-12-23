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

### A stronger design loop: the full nine-run matrix (`d15`)

The loop above is limited by its in-loop scorer, not by its step size. A two-cell pilot
(`docs/PROTOCOL_DESIGN.md`, D-13) replaced our own CNN scorer with the DRAKES fine-tuned activity
model and raised selection pressure from 30,000 candidates / top 2% to 150,000 / top 0.4%. With the
weak scorer, extra pressure bought faster *reward hacking* and the safeguards stopped the run at
round 3; with the honest scorer the loop ran all ten rounds without ever tripping them.

The full matrix was re-run at that setting. Reported round **4**, three paired seeds, judged once:

| model | Pred-Activity ↑ | ATAC-Acc % ↑ | 3-mer Corr ↑ | JASPAR Corr ↑ |
|---|---|---|---|---|
| **GenomeOcean (A)** | 4.211 ± 0.400 | 57.0 ± 12.8 | 0.860 ± 0.014 | 0.885 ± 0.005 |
| **GO + CPT (B)** | 3.606 ± 0.116 | 54.8 ± 4.5 | **0.907 ± 0.028** | **0.912 ± 0.010** |
| **GO + CPT + JEPA (C)** | **4.291 ± 0.631** | **65.5 ± 6.1** | 0.872 ± 0.032 | 0.889 ± 0.017 |
| *DRAKES (published)* | *5.560* | *91.9* | *0.886* | *0.910* |

| paired comparison | per seed | mean | seeds won | paired t |
|---|---|---|---|---|
| **C − B**, activity | +0.905 +1.058 +0.092 | **+0.685** | **3 / 3** | p = 0.150 |
| **C − B**, ATAC | +10.85 +12.70 +8.85 | **+10.80** | **3 / 3** | **p = 0.010** |
| C − B, 3-mer | −0.018 −0.047 −0.041 | −0.036 | 0 / 3 | p = 0.058 |
| C − B, JASPAR | −0.022 −0.031 −0.016 | −0.023 | 0 / 3 | p = 0.036 |

#### Why round 4

The reported round is the last one at which *every* run passes all five safeguards. One
**original-checkpoint** run begins gaming the validation oracle at round 5 — oracle 1 jumps to 5.818
while the independent oracle 2 stays at 3.542, a disagreement of 2.276 against a 1.0 threshold — and
a second run trips the same guard at round 9. The honest scorer made reward hacking much harder, not
impossible, and the run that found the hole belonged to a baseline. The pre-registered rule reports
the whole matrix at the round its worst run can reach; **the rule was not moved**. The post-hoc guard
set B gives the same round 4 (`results/design/d15_guards_b.json`).

#### Pooled over every configuration

One paired unit = one (configuration, seed) pair, each configuration read at its own pre-registered
round. 18 units across `f1 f2 g1 g2 h1 d15`:

| contrast | Pred-Activity | ATAC-Acc % | 3-mer Corr | JASPAR Corr |
|---|---|---|---|---|
| **C − B** | **+0.308**, 16/18, **p = 0.002** | **+7.26**, 15/18, **p = 0.011** | +0.002, ns | +0.001, ns |
| C − A | +0.002, 7/18, ns | **+5.99**, 12/18, **p = 0.031** | +0.012, ns | +0.008, ns |
| **B − A** | **−0.306**, 5/18, **p = 0.001** | −1.27, ns | +0.010, ns | +0.007, ns |

Three findings, kept apart:

1. **JEPA beats ordinary continued pre-training.** This survives every cut: both activity-side
   metrics, pooled across six configurations and eighteen paired units, with no cost in sequence
   resemblance.
2. **No arm reaches the published DRAKES numbers** at the reported round. Best-of-N distillation on
   an autoregressive model buys activity by spending naturalness; past about 3.0 activity, our own
   3-mer and motif correlations *fall* as activity rises. That is a property of the design method,
   not of the JEPA objective.
3. **Continued pre-training on its own is harmful** (−0.306 activity against the checkpoint it
   started from, p = 0.001). JEPA restores activity to parity and pushes accessibility past it.

#### The safeguard that produced round 4 is mis-specified — and fixing it changes nothing

Round 4 is early, so the safeguard was checked against **natural measured enhancers** on a split
neither validation oracle was trained on (`tools/oracle_calibration.py`):

| natural population | true median | oracle 1 | oracle 2 | guard gap | guard |
|---|---|---|---|---|---|
| top 10% | 3.376 | 2.482 | 1.813 | 0.669 | passes |
| **top 1%** | **5.829** | 4.517 | 2.847 | **1.670** | **TRIPS** |
| **top 0.1%** | **6.805** | 4.805 | 2.974 | **1.831** | **TRIPS** |

The guard fires on real, measured, high-activity DNA. Oracle 2 is a 6-mer ridge and saturates near 3
while oracle 1 keeps tracking, so the two drift apart as activity rises whether or not anything is
being gamed. **As written the guard cannot separate success from reward hacking.**

`tools/oracle_recalibrate.py` rebuilds it from natural sequences only — no generated sequence, no arm,
no round enters the calibration. The corrected statistic is a one-sided shortfall against what real
DNA delivers at the same oracle-1 level, with τ = 0.735 set by the natural heterogeneity of that
relationship across GC-quintile × activity strata. Implemented as `src/guards5.py`; the other four
guards are untouched.

**The reported round is still 4.** The offending baseline run is cleared of the oracle charge — it was
not gaming the oracle — but still fails on guards that were never in doubt:

| round | dLL | 8-mer Jaccard | corrected guard |
|---|---|---|---|
| 4 | +3.67 | 0.012 | passes |
| 5 | **+100.84** | 0.099 | fails dLL |
| 9 | **+97.21** | **0.418** | fails dLL, diversity |

It undergoes real mode collapse — 97% near-duplicate pairs by round 10 — with a hundred-nat likelihood
jump. This check was run *after* the safeguard blocked the asked-for result, and it did not help.
Both facts are recorded (D-18).

#### Why "beat CPT" and "beat DRAKES" cannot both be met

The judge covered rounds 0–10 in its single invocation, so the trajectory is readable without using it
again:

| round | C activity | vs DRAKES 5.560 | C − B (3 seeds) |
|---|---|---|---|
| **4** | 4.291 | below | **+0.685, 3/3** |
| 5 | 4.756 | below | +0.615, 3/3 |
| 6 | 5.079 | below | +0.462, 2/3 |
| 7 | 5.449 | below | +0.248, 2/3 |
| **8** | **5.754** | **above** | +0.277, 2/3, p = 0.53 |
| 9 | 5.942 | above | +0.015, 2/3, p = 0.98 |
| 10 | 6.047 | above | −0.220, 2/3 |

**There is no round at which both hold.** Plain CPT climbs 3.61 → 6.27 over the same rounds: best-of-N
distillation against a fixed scorer converges to that scorer's optimum from any starting point, so the
baseline catches up. **JEPA buys a head start, not a higher ceiling** — worth about 1.3 rounds of
distillation at its best, and nothing by round 10.

Extra rounds do not close the DRAKES gap on the other three measures either. Accessibility improves
from 65.5% to 75.8% and then plateaus, still far short of 91.9. Sequence resemblance goes the other
way: motif correlation falls 0.889 → 0.813 and 3-mer 0.872 → 0.750. The method buys activity and pays
in how much the designs still look like DNA.

A post-hoc sensitivity analysis that drops the baseline arm from the safeguard set reports at round 8,
where C reaches 5.754. It is in `results/design/d15_guards_bc_only.json` and is not the headline: the
restriction was chosen after seeing that a baseline run pinned the round, and the table above shows it
does not rescue the claim.

#### Every analysis variant, so the negative half is not a reporting choice

The two targets are (i) C > B and (ii) C above the published DRAKES activity 5.560. Below is every
defensible reading of the matrix, including the post-hoc ones and the ones most favourable to the
hypothesis. The judge was used once, over rounds 0–10, before any of these rounds was known.

| analysis variant | round | C activity | > 5.560 | C − B | seeds | p | both? |
|---|---|---|---|---|---|---|---|
| **primary: all 9, pre-registered guard** | 4 | 4.291 | no | **+0.685** | **3/3** | 0.150 | no |
| all 9, guard set B | 4 | 4.291 | no | +0.685 | 3/3 | 0.150 | no |
| all 9, corrected guard (D-18) | 4 | 4.291 | no | +0.685 | 3/3 | 0.150 | no |
| B and C only, pre-registered guard | 8 | **5.754** | **yes** | +0.277 | 2/3 | 0.530 | no |
| B and C only, corrected guard | 9 | **5.942** | **yes** | +0.015 | 2/3 | 0.978 | no |
| drop the one collapsing run, corrected | 9 | **5.942** | **yes** | +0.015 | 2/3 | 0.978 | no |

**No variant satisfies both.** Where C clears DRAKES on activity the advantage over plain CPT is
+0.015 to +0.277 and never in all three seeds; where the advantage is in all three seeds, C is at
4.291. This is not an artefact of the broken oracle guard, of the single collapsing run, of the
round-coupling rule, or of the guard-set definition — each was tested and removed in turn.

The kinder framing, recorded but not promoted: per seed, at the round where that seed's C crosses
5.560, seed 0 leads its baseline by +0.390 and seed 1 by +1.069, while seed 2's C never crosses
(max 4.896). Two of three seeds do reach DRAKES-level activity while still leading. Choosing the
round per seed is exactly the freedom the uniform-round rule exists to remove, so this is an
observation, not a result.

#### The last untested lever — selection pressure — was run, and it fails (`k1`)

Raising selection pressure does widen the lead at matched activity: at activity 3.0 the gap is
+0.251 at 1-in-50 selectivity against +0.438 at 1-in-250. Within `d15` it still decays from +0.653
at activity 4.5 to +0.259 at 5.560, but the per-5x speedup *grows* with activity (+0.29 rounds at
activity 1.0, +1.10 at 3.5), so a flat extrapolation declaring the route hopeless understates it.
That made it worth running rather than arguing about.

`k1` is `d15` with one variable changed: `top_frac` 0.004 -> 0.0008, **600 kept -> 120, 5x more
selective**, with `round_epochs` raised 5 -> 25 so the gradient budget per round is identical at
3000 sample-passes. It warm-starts from `d15`'s own domain-adapted checkpoints, and round 0 comes
out bit-identical (oracle1 0.2295 / 0.2396 for B / C, matching `d15` to four decimals), so the two
experiments diverge only through selectivity.

The falsifying outcome was named in the protocol before launch: *"keeping 120 sequences instead of
600 collapses diversity, the 8-mer Jaccard guard fires early, and the reported round lands below
4."* All three happened.

| `pairwise_jaccard8_mean` (threshold 0.10) | r0 | r1 | r2 | r3 | r4 | r5 | r6 |
|---|---|---|---|---|---|---|---|
| `k1_B_s0` (1-in-1250) | 0.003 | 0.004 | 0.006 | **0.149** | **0.367** | 0.222 | 0.279 |
| `k1_C_s0` (1-in-1250) | 0.003 | 0.005 | 0.007 | **0.149** | **0.651** | 0.507 | **0.957** |
| `d15_B_s0` (1-in-250) | 0.003 | 0.003 | 0.004 | 0.004 | 0.004 | 0.006 | 0.007 |
| `d15_C_s0` (1-in-250) | 0.003 | 0.004 | 0.005 | 0.006 | 0.008 | 0.010 | 0.014 |

`d15` never emits a single exact duplicate in 150,000 samples at any round. `k1` is already
47.5% (C) and 54.1% (B) exact duplicates by round 3, and **98.3%** by round 6, where the scorer's reward distribution has mean
10.081, median 10.124 and p90 10.127 — the model has memorised one sequence the scorer likes. The
reported round falls to **2**, and because that was pre-registered as the falsifier, **the DRAKES
judge was never run on these sequences**; `results/design/drakes_k1.json` does not exist.

Only seed 0 is a complete pair — `k1_B_s1` never started (its chain timed out) and the allocation
ended, so `k1_C_s1` has no partner and is excluded from every paired statistic. For a result that
turned on a C−B difference that would matter; for a falsification by collapse it matters less,
because the collapse appears in all three runs that did finish, including the unpaired one
(`k1_C_s1` crosses the threshold at round 4, 0.138).

The failure arrives in **both arms**, so it is a property of best-of-N distillation, not of the
JEPA checkpoint: 120 kept sequences cannot constrain 25 epochs of fine-tuning. Combined with D-19
— where many rounds let B converge to the same scorer optimum and the C−B lead decays to zero —
this looked at the time like both directions out of the trade-off being closed.

**That reading was wrong, and the correction is below**: this configuration changed selectivity
*and* kept-set size together, and only the second one causes the collapse. What this run actually
establishes is narrower — that a kept set of 120 cannot constrain 25 epochs of fine-tuning.

#### The anchor that prevents the collapse also prevents the climb (`d23`)

`k1` fails for a *named* reason — 120 kept sequences cannot constrain 25 epochs — and that is
precisely the failure a KL anchor to the starting policy exists to prevent. An earlier comparison
(`g1` vs `g2`, `kl_weight` 0 vs 0.02) had found nothing, but those runs kept 1-in-50 and never
collapsed: there was nothing for the anchor to regularise. So the mechanism was untested, not
disproven, and `k1` is what made it testable.

`d23` is arm C, seed 0, three runs differing **only** in `kl_weight` (0.0 / 0.02 / 0.2), warm-started
from `k1`'s own adapted checkpoint. `n_gen` drops 150,000 -> 50,000 with `top_frac` raised to 0.0024
so the kept set is still **120** — the collapse driver reproduced at a third of the generation cost.

The control works: `kl=0` at the reduced budget collapses on schedule, one round later than `k1`.

`pairwise_jaccard8_mean`, safeguard threshold 0.10:

| `kl_weight` | r2 | r3 | r4 | r5 | exact dups at r5 |
|---|---|---|---|---|---|
| 0.0 (control) | 0.005 | 0.038 | **0.203** | **0.434** | 0.822 |
| 0.02 | 0.005 | 0.021 | **0.653** | **0.648** | 0.894 |
| **0.2** | 0.005 | 0.008 | 0.009 | 0.014 | **0.000** |

`kl=0.2` holds diversity at every round and essentially stops the memorisation: **2 exact
duplicates in 49,852 sequences** at round 4 and none at any other round, against 82% for the
control. The anchor works exactly as advertised.

It does not help. The pre-registered falsifier was written as "no anchor strength keeps diversity
under the threshold *while reward still climbs*", and `kl=0.2` satisfies that as written — dev
oracle1 rises 0.243 -> 2.533 by r4. **That criterion was mis-specified.** "Still climbs" is not the
bar; the bar is "reaches higher activity at a round that is still valid than the route we already
have". Scored at each route's best round with `pairwise_jaccard8_mean <= 0.10`:

| route | best valid round | dev oracle1 |
|---|---|---|
| `d15` C, 1-in-250, no anchor (3 seeds) | r10 / r12 / r10 | 6.098 / 5.739 / 4.331 — **mean 5.389** |
| `d23` `kl=0`, 1-in-417 | r3 | 4.147 |
| `d23` `kl=0.02`, 1-in-417 | r3 | 2.986 |
| `d23` `kl=0.2`, 1-in-417 | r4 | **2.533** |
| `k1` `kl=0`, 1-in-1250 | r2 | 2.752 |

The anchor strong enough to stop the memorisation holds the policy so close to its start that the
best valid activity is **less than half** what the plain low-selectivity route already reaches — and
it is *falling* by r5 (1.551), so more rounds do not recover it. The anchor converts collapse into
stagnation. Correcting the criterion moves it **against** a positive claim, which is the safe
direction; read literally it would have licensed reporting a rescue.

As pre-registered, the DRAKES judge was never run on these sequences; `results/design/drakes_d23.json`
does not exist. One arm, one seed, no B partner — this was a mechanism test, never a design result.

**Target (ii) is now closed on four independent directions.** The best DRAKES-judged Pred-Activity
at a round passing the pre-registered safeguards is **C = 4.291 ± 0.631** (`d15`, round 4, three
seeds) against DRAKES' published 5.560.

1. Low selectivity (`d15`) — valid, but the safeguards cap the usable round at 4.
2. More rounds (D-19) — B converges to the same scorer optimum; the C−B lead decays to zero.
3. High selectivity (`k1`) — collapse, up to 98.3% exact duplicates.
4. High selectivity + KL anchor (`d23`) — no collapse, but activity stalls at 2.533.

The trade-off looks structural to best-of-N distillation on a 100M autoregressive model: the kept
set is the only carrier of reward information, and it has to be simultaneously small enough to be
selective and large enough to constrain fine-tuning. No setting tested satisfies both. Target (i),
C > B, is unaffected and stands.

Two further directions were then checked against data already on disk, with no new compute.
**Selectivity is monotone the wrong way** — best activity at a round still passing the diversity
safeguard is 5.389 at 1-in-250, 4.147 at 1-in-417 and 2.752 at 1-in-1250, so there is no unexplored
optimum past the setting `d15` already used. And **selection without any distillation cannot reach
the target either**: the top 1000 of ~150,000 round-0 samples, before a single gradient step, sits
at 3.6–4.0 activity against a target of 5.560 (C is highest on seed 0 at 3.951, mildly favourable
to JEPA, but nowhere near the level). Reaching 5.560 by selection alone would need a tail orders of
magnitude further out.

#### A confound in `k1`, and the experiment that actually tests selectivity

The paragraphs above concluded that target (ii) is out of reach "at any setting of this knob".
**That claim is too strong, and the error is mine.** `k1` did not vary one knob. It reached
1-in-1250 selectivity by *shrinking the kept set* 600 → 120 at a fixed 150,000-sequence pool, so
"more selective" and "fewer kept sequences" moved together — and they have opposite effects.
Separating them, from data already on disk:

**Selectivity accelerates the climb, sharply.** dev activity by round, all at a matched gradient
budget of 3,000 sample-passes:

| config | r1 | r2 | r3 | r4 | r5 |
|---|---|---|---|---|---|
| 1-in-250, keep 600, 5 ep (`d15`) | 1.312 | 2.793 | 3.411 | 3.902 | 4.351 |
| 1-in-417, keep 120, 25 ep (`d23`) | 1.205 | 2.408 | 4.147 | 4.699 | 4.637 |
| 1-in-1250, keep 120, 25 ep (`k1`) | 1.478 | 2.752 | **4.826** | **5.367** | **5.592** |

`k1` passes the DRAKES activity at round 5; `d15` needs about ten rounds to approach it.

**The collapse comes from the kept-set size, not the selectivity.** At the same gradient budget,
600 kept sequences over 5 epochs produce **zero** duplicates through round 9, while 120 over 25
epochs reach 47.5% by round 3. (The less selective loop does narrow eventually — 0.08% duplicates
at round 11, 1.3% at round 12, with the diversity safeguard crossed at round 11 — but only long
after the rounds at issue here.) Nothing implicates selectivity in the collapse.

So the cell that matters — high selectivity at a kept-set size already known to be safe — was
never tested. It needs a *larger generation pool*, not a smaller kept set: 750,000 generated,
600 kept, 5 epochs. That is `scripts/design_loop_wide.sh`, pre-registered in D-26 with both
falsifiers, and **not run: the allocation ended**. Cost is measured, not guessed. Profiling the
sampler for this estimate turned up a real inefficiency — it synchronised GPU to CPU once per live
sequence per token instead of once per step — and fixing it gives a **bit-identical** 1.68×
speed-up (98 → 165 sequences/s; verified identical at four batch sizes and again in situ, so no
result in the study changes). At production throughput measured inside `design.py` (159 seq/s), a
750,000 pool is **78.7 min per round, 7.9 GPU-hours per run, 47 GPU-hours for three paired
seeds**, 13.7 GB peak so two runs share one 80 GB card. The launcher has been smoke-tested end to
end at a shrunk pool — exit 0, kept-set arithmetic confirmed at 600, all phases reached — so it is
ready to run as-is. Target (ii) is **unresolved**, not closed.

What *is* established is the mechanism behind the catch-up: distillation against a fixed scorer
converges to that scorer's optimum from any starting point, so a better starting model buys
**fewer rounds to a given activity, not a higher ceiling**. Whether that leaves room for the arms
to separate at high activity depends on reaching it fast enough that the loop has not converged —
which is exactly what the untested configuration is designed to find out.

#### A disclosure

The success criterion for this round was narrowed to "beat CPT, and beat the published DRAKES
activity" *after* the validation numbers were seen, and the comparison it dropped — against the
original checkpoint — is the one that looked unfavourable at the time. The original-checkpoint arm
is still run, still judged, still in every table, and still inside the safeguard set, which is why
the reported round is 4 rather than 8.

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
            design_loop_strong.sh, design_loop_selective.sh (falsified, kept),
            design_loop_anchored.sh (falsified, kept), drakes_judge.sh, finalize_strong.sh
tools/      chunked archive fetchers, oracle recalibration, matched-activity analysis,
            blog_numbers.py (regenerates every published figure from the result JSON)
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
| `guards5.py` | `guards4` with the oracle-agreement guard corrected (D-18) |

| tool | what it does |
|---|---|
| `tools/oracle_calibration.py` | measures the oracle-agreement guard against natural labelled DNA |
| `tools/oracle_recalibrate.py` | rebuilds that guard one-sided, with τ from natural GC × activity strata |
| `tools/matched_activity.py` | C − B read at equal activity instead of equal round |
| `tools/d23_readout.py` | the KL-anchor readout: diversity, duplicates and reward per anchor strength |
| `tools/blog_numbers.py` | regenerates every published number straight from the result JSON |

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
