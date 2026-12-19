# Does JEPA continued pre-training help GenomeOcean-100M?

Final report, five design configurations plus the round-1 representation / language-modelling /
generation study. Written 2026-12-19, after all runs and after the frozen judges had been applied
exactly once per configuration.

Entry points: `EXPERIMENTS.md`. Protocols: `PROTOCOL.md` (round 1), `PROTOCOL_DESIGN.md`
(rounds 2-5, amendments D-1 .. D-11). Method spec: `METHOD_SPEC.md`. Correctness audit:
`audit/tests.json` (20 checks, all pass).

---

## 0. The three models

All from one pinned checkpoint, GenomeOcean-100M revision `44b24d0f3b2a…`:

| arm | what it is |
|---|---|
| **A** | the original pretrained checkpoint, untouched |
| **B** | + continued NTP pre-training, 500M effective tokens |
| **C** | + continued NTP **and** JEPA, same 500M tokens, same data order, same seed |

B and C differ in exactly one thing: the JEPA loss. Same initialisation, tokenizer, data order,
token budget, paired seeds (0,1,2). 20 correctness checks pass, including: NTP never attends to
future tokens; the JEPA target is not reachable from the context; the target encoder receives no
gradient; padding enters neither loss nor pooling; a resumed run matches a continuous one.

JEPA cost 2.47x the compute of NTP at equal tokens (944 vs 381 PFLOPs, 13.5 vs 7.7 GB peak). An
equal-compute NTP control (`Bcm`, 1.237B tokens, 946 PFLOPs) was trained and is reported alongside.

---

## 1. Headline answers

**Aim 1 — does JEPA help?** Partly, in one specific way, and it does not beat doing nothing.

Pooling the 15 paired (configuration, seed) units from the five design loops:

| C − B | mean | median | units > 0 | Wilcoxon p |
|---|---|---|---|---|
| **Pred-Activity** | **+0.233** | +0.276 | **13 / 15** | **0.015** |
| **ATAC-Acc %** | **+6.56** | +5.10 | **12 / 15** | **0.030** |
| 3-mer Corr | +0.010 | −0.016 | 6 / 15 | 0.76 |
| JASPAR Corr | +0.006 | −0.003 | 7 / 15 | 0.76 |

But the comparison that matters more:

| | mean | units > 0 | Wilcoxon p |
|---|---|---|---|
| **B − A** (does CPT alone help?) | **−0.246** | 5 / 15 | **0.018** |
| **C − A** (does CPT+JEPA beat the original?) | −0.013 | 6 / 15 | 0.85 |

**Continued pre-training measurably damages design performance. JEPA repairs that damage almost
exactly, and adds nothing beyond it.** On this task the best available model is still the original
checkpoint, which cost us nothing.

**Aim 2 — do we match DRAKES?** No, on any configuration, and we established why not.

Parity was defined in advance as all four metrics at once: Pred-Activity ≥ 5.560 **and**
ATAC-Acc ≥ 91.9% **and** 3-mer ≥ 0.886 **and** JASPAR ≥ 0.910. **0 of 15 arm-configuration
combinations reach it.** The best single metric anywhere is f1 arm C at Pred-Activity 5.337 (96% of
theirs) and h1 arm A at 3-mer 0.972 (above theirs), never together.

---

## 2. Aim 1 in detail

### 2.1 Per configuration

All five loops share the domain-adaptation step and the best-of-N distillation structure; they
differ only in which reward model drives the loop and whether a KL anchor is applied.

| config | in-loop reward (test Pearson) | KL anchor | reported round | C > B on every seed |
|---|---|---|---|---|
| f1 | our weak CNN (0.691) | — | 5 | **yes** (+0.173 +0.334 +0.236) |
| f2 | our ensemble (0.788) | — | 4 | **yes** (+0.596 +0.435 +0.159) |
| g1 | DRAKES `reward_oracle_ft` (0.856) | — | 5 | no, 2/3 (−0.247 +0.276 +0.277) |
| g2 | DRAKES `reward_oracle_ft` | λ = 0.02 | 5 | **yes** (+0.577 +0.375 +0.024) |
| h1 | our ensemble (0.788) | λ = 0.02 | 4 | no, 2/3 (+0.161 +0.576 −0.464) |

**3 of 5 configurations meet the pre-registered per-seed criterion.** The two failures are
single-seed reversals, not reversals of the mean: g1's mean C−B is +0.102, h1's is +0.091, both
positive. The aggregate test above is the honest summary: a real but small effect, around a quarter
of a Pred-Activity unit, consistent in sign across loops but not in every individual run.

Reported rounds are fixed by the pre-registered rule (the largest round at which all nine runs of a
configuration pass all five guards), not chosen after seeing results.

### 2.2 Round 1: representation, language modelling, generation

Measured before any design work, on held-out data, three paired seeds.

| C − B | seed 0 | seed 1 | seed 2 | A (reference) |
|---|---|---|---|---|
| GUE linear probe MCC (4 tasks) | +0.0029 | +0.0030 | +0.0002 | 0.5610 |
| DRAKES HepG2 Pearson | +0.0045 | +0.0050 | +0.0040 | 0.5016 |
| GUE full fine-tuning MCC | −0.0160 | −0.0132 | −0.0410 | 0.6439 |
| LM bits per base (lower better) | +0.0063 | +0.0070 | +0.0062 | 1.8267 |

The pre-registered threshold was ≥ +0.01 GUE MCC on every seed. Observed: +0.003 at best, five
times short. **Not supported.** The only consistently positive representation result is DRAKES
activity prediction, +0.0045 Pearson, positive on all three seeds and all three cell lines — the
same direction as the design result, and the same small size.

Costs: full fine-tuning is worse for C on every seed, and language modelling is 0.35% worse.

Effective rank falls monotonically A 43.8 → B 32.1 → C 28.7 (layer 12, last token). The VICReg
variance hinge never activated, so this is not collapse in the sense the regulariser guards against,
but C's representation is lower-rank than B's while scoring marginally better on linear probes.

Unconditional generation at 1000 bp: 6-mer JSD against held-out natural sequence A 0.1729,
B 0.00193, C 0.00210 (natural floor 0.00130). CPT improves distribution match by two orders of
magnitude; JEPA is 9% worse than NTP on it. Training-data memorisation at ≥ 100 bp: A 0%, B 0.18%,
C 0.30%, natural-to-natural baseline 14.6%.

---

## 3. Aim 2 in detail: why we do not reach DRAKES

### 3.1 The frontier does not move

Every loop trades activity against naturalness. Interpolating each configuration's runs to matched
Pred-Activity:

| at Pred-Activity 4.0 | ATAC % | 3-mer | JASPAR |
|---|---|---|---|
| f1 (weak reward) | 63.5 | 0.944 | 0.874 |
| f2 (strong reward) | 62.8 | 0.951 | 0.903 |
| g1 (DRAKES reward) | 65.0 | 0.876 | 0.896 |
| g2 (DRAKES reward + KL) | 63.6 | 0.852 | 0.897 |
| h1 (strong reward + KL) | 61.7 | 0.955 | 0.884 |
| **DRAKES, at 5.56** | **91.9** | 0.886 | 0.910 |

The five curves coincide on ATAC and JASPAR within noise. Extrapolating f1, the only loop that
reached Pred-Activity 5, gives ATAC 77.0% at activity 5.0 and 82.7% at 5.56 — against DRAKES' 91.9%.

**Nothing we varied moved the frontier: not reward-model accuracy (0.691 → 0.788 → 0.856), not
reward-model identity (ours vs theirs), not the KL anchor.** More rounds travel along the curve.
They do not lift it.

### 3.2 The KL anchor: a dev-selected improvement that did not transfer

g2 existed to test one hypothesis: DRAKES' own ablation shows that removing their KL term raises
activity to 6.434 but collapses 3-mer to 0.314 and JASPAR to 0.535, so the KL anchor is what buys
their better curve, and our loop had none.

The λ screen (arm B seed 0, dev judges, λ ∈ {0.02, 0.1, 0.5}) found λ = 0.02 improved the 6-mer JSD
frontier by 11% at matched activity. By the pre-registered rule that was sufficient, and g2 ran.

At full scale the effect shrank to 3.5% on the same dev axis (0.1980 → 0.1911 at activity 3.0) and
**did not appear at all on the frozen DRAKES naturalness metrics** — g2's 3-mer frontier is in fact
slightly below g1's. A single-run screen overestimated an effect threefold; the pre-registered
replication at 9 runs is what caught it.

### 3.3 Reward-model strength is not the bottleneck — and a surprise

DRAKES drive their loop with `reward_oracle_ft` and judge with `reward_oracle_eval`. We measured the
two: **Pearson 0.944, Spearman 0.936**. Their published 5.560 is largely self-graded. Ours was not,
which is part of why ours is lower, and switching our loop to their `ft` model was the clean way to
remove that asymmetry.

It made things worse. g1's arms land at Pred-Activity 3.7–4.2, below round 3's 5.1–5.3.

The diagnostic (`src/scorer_diag.py`): take one fixed pool of 30,000 generated sequences, let each
scorer pick its own top 2%, and judge the picks with oracle1/oracle2 (trained on split O, unrelated
architectures).

| scorer | accuracy on natural labels | oracle1 of its top 2% | lift over pool |
|---|---|---|---|
| our weak CNN | 0.691 | 6.071 | **+3.518** |
| our ensemble | 0.788 | 6.144 | **+3.591** |
| DRAKES `ft` | **0.856** | 5.158 | +2.605 |

Reproduced on three independent pools. **The most accurate model on natural sequences is the worst
selector on generated ones.** Each round gains about one activity unit less, which compounds.

Our oracles could share a bias with our own reward models, both coming from one dataset split. The
DRAKES eval judge rules that out as the whole explanation: it correlates 0.944 with `ft`, so any bias
it has runs the other way, and it still scored round 3's sequences higher.

### 3.4 So where is the gap?

Not in the reward model, not in the KL anchor, not in the number of rounds. The remaining
differences are the optimiser and the model class: DRAKES backpropagate reward through the diffusion
sampling chain, we do generate-select-retrain on an autoregressive model. We did not test that, and
it is the obvious next experiment.

---

## 4. Two methodological findings

### 4.1 DRAKES' App-Log-Lik does not detect collapse

Their naturalness check is per-sequence log-likelihood under the model's own prior, read as a
one-sided test for degradation. Collapsed sequences are trivially predictable, so **their likelihood
goes up**: our collapsed set (a single repeated 12-mer `GCGCATGCGCAT…`, pairwise Jaccard 1.000,
reward 61.9 against a natural maximum of 7.1) scored **+196 nats above round 0**. A one-sided test
passes it.

This was our own bug first. Amendment D-6 wrote the guard one-sided and, applied literally, selected
a collapsed set for `f1_C_s0`. D-7 replaced it with a two-sided |ΔLL| ≤ 20 bound plus a disagreement
test between two held-out scorers with different inductive biases (a dilated CNN and a 6-mer ridge),
which separate by under 0.1 normally and by ~20 once a loop starts exploiting its scorer. Both the
defect and the fix are in `PROTOCOL_DESIGN.md` with timestamps.

Across all 45 runs, 16 collapsed by the +50-nat criterion: A 8/15, B 5/15, C 3/15. The ordering is
suggestive but **not significant** (Fisher B vs C p = 0.68; A+B vs C p = 0.19) and is confounded with
loop strength — all three f1 arms collapsed because the weak reward model is exploitable.

### 4.2 Reward hacking, quantified

At the reported round, the in-loop reward model's bias against the independent oracle:

| in-loop reward | reward − oracle1 | behaviour past the reported round |
|---|---|---|
| weak CNN (0.691) | **+1.8 to +3.2** | collapses to a repeated 12-mer by round 12-15 |
| DRAKES `ft` (0.856) | +0.5 to +0.6 | 3 of 9 runs collapse at r6-r8 |
| our ensemble (0.788) | **−0.1 to −1.5** | no hacking; activity exceeds the natural maximum |

The ensemble is both the best selector and the only one that never overestimates. Three independently
trained members have to be fooled at once.

---

## 5. Limitations

1. **Three seeds per configuration.** The aggregate test leans on 15 paired units from five loops
   that share a domain-adaptation step and a distillation structure; they are not fully independent.
2. **The uniform-round rule couples runs.** One unstable run caps a whole configuration. h1 stops at
   round 4 because of `h1_B_s2` alone, while its other runs were still climbing cleanly and reached
   independent-oracle activity of 5-7, exactly DRAKES' operating range. D-7 chose this for
   comparability across arms; it costs reach. DRAKES' own published operating point
   (ΔLL = −2.2, activity 5.56) sits well inside our guards, so the rule is not why f1 fell short of
   5.56 — but it does bind h1 early.
3. **Pred-Activity under g1/g2 is a comparability metric, not an independent activity estimate**,
   because the in-loop model correlates 0.944 with the judge. The same caveat applies in full to
   DRAKES' published 5.560.
4. **Generation statistics are not biological function.** No sequence was tested in a cell. 3-mer and
   JASPAR correlations measure resemblance to natural high-activity sequences, nothing more.
5. **Original GenomeOcean pre-training contamination cannot be excluded.** We controlled CPT-side
   leakage (exact 64-mer either strand, 3.5% of the pool flagged and excluded; splits R/O verified
   zero-overlap) but have no visibility into the base model's pre-training corpus.
6. **One model scale, one task family.** 100M parameters, 200 bp HepG2 enhancers. Nothing here
   supports a claim about JEPA in general.
7. **The user stated a preferred outcome** (C > B, and C above 5.560) before round 4. It is recorded
   in D-10 as a bias risk. Everything that could have been used to obtain it was fixed in writing
   before any round-4 run existed. The preferred outcome was partly met (C > B in 3 of 5 loops) and
   partly not (nothing reached 5.560).

---

## 6. Verdict

**JEPA continued pre-training is not supported as an improvement to GenomeOcean-100M.**

- Representation (round 1, pre-registered primary): **not supported.** +0.003 GUE MCC against a
  +0.01 threshold, with worse full fine-tuning and worse language modelling.
- Design (rounds 2-5): **a real but small effect on top of NTP** — C > B by +0.233 Pred-Activity,
  p = 0.015 over 15 paired units — that amounts to **repairing the damage NTP continued
  pre-training itself causes**. C does not beat A (p = 0.85).
- Parity with DRAKES: **not reached** on any configuration, and the gap is not attributable to the
  reward model, the KL anchor, or the round budget.

If the goal is design performance on this task, the evidence says use the original checkpoint. If
continued pre-training is required for another reason, adding JEPA recovers what it costs, at 2.47x
the compute.

---

## 7. What was run

| | runs | GPU-h |
|---|---|---|
| Round 1 CPT training and evaluation | 21 | see `results/tables/compute.csv` |
| Round 2 design loops | 9 | 1.6 |
| Round 3 (f1, f2) | 18 | 6.2 |
| Round 4 (g1, g2) + λ screen | 21 | 7.4 |
| Round 5 (h1) | 9 | 3.1 |
| Frozen DRAKES judging, 5 configurations | — | 0.34 |

Result tables: `results/tables/design_master.csv` (252 rows, every configuration, run and scored
round), `design_final_all_configs.csv`, `paired_units.csv`, `aim_summary.json`,
`results/design/scorer_diag.json`.

Failed and superseded experiments retained: round 2 (loop too weak to separate the arms), two
aborted It-4 configuration runs, four rejected screening configurations, λ = 0.1 and 0.5 screens,
and amendment D-6's defective guard with its correction.
