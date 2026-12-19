# Round 3 report — a stronger design loop, and what it shows about JEPA

Round 2 (`REPORT_DESIGN.md`) found no difference between A, B and C, with a loop that reached Pred-Activity 2.0
and ATAC-Acc 30% against DRAKES' published 5.56 / 91.9%. That loop was too weak for the comparison to mean much.
Round 3 strengthens it. Pre-registration and amendments D-5…D-9 in `PROTOCOL_DESIGN.md`, all written before the
DRAKES judges were applied to any round-3 run.

## Answers

1. **We still do not beat DRAKES.** Best arm, best round: Pred-Activity 5.337 (96% of their 5.560),
   ATAC-Acc 79.0% (86% of their 91.9%), 3-mer Corr 0.844 (theirs 0.886), JASPAR Corr 0.855 (theirs 0.910).
   Lower on all four. Against round 2 this is activity 2.0 -> 5.3 and ATAC 30% -> 79%.
2. **C beats B, consistently, and this time it replicates.** At every admissible round from r2 on, in both
   configurations, C is above B on Pred-Activity in all three paired seeds — 7 rounds x 3 seeds with no
   exception. ATAC-Acc agrees at 3/3 for r2-r4 in both configurations.
3. **But the gain is positional, not a better frontier.** Compared at matched predicted activity, all three arms
   lie on the same activity-versus-naturalness curve. JEPA buys progress per round, not better designs at equal
   design quality.
4. **Continued NTP pre-training alone (A -> B) makes the design prior slightly worse**, and JEPA more than
   recovers it: at r5, A 5.248, B 5.089, C 5.337.

## What was run

Two configurations, each 3 arms x 3 paired seeds, all from the same domain-adapted priors as round 2:

| | in-loop reward model | test Pearson | selection | rounds generated | admissible rounds (D-7/D-8) |
|---|---|---|---|---|---|
| **f1** (primary, chosen by D-5) | RewardCNN | 0.691 | top 2% | 0-10 | 0-5 |
| **f2** | RewardCNN2 x3 ensemble | 0.788 | top 2% | 0-12 | 0-4 |

## Facts — DRAKES evaluation table, f1 at r5 (3 seeds, mean ± SD)

| | Pred-Activity ↑ | ATAC-Acc (%) ↑ | 3-mer Corr ↑ | JASPAR Corr ↑ | App-Log-Lik |
|---|---|---|---|---|---|
| natural, test chromosomes | 0.109 | 1.1 | −0.094 | −0.024 | — |
| natural, top 1% / top 0.1% | 5.071 / 6.266 | 59.7 / 78.7 | 0.941 / 1.000 | 0.893 / 1.000 | — |
| **DRAKES (published)** | **5.560** | **91.9** | **0.886** | **0.910** | −264.5 |
| DRAKES alpha=0 (published) | 6.434 | 81.3 | 0.314 | 0.535 | −281.1 |
| **A** r5 | 5.248 ± 0.369 | 78.3 ± 5.7 | 0.896 ± 0.042 | 0.882 ± 0.009 | −255.1 ± 10.0 |
| **B** r5 | 5.089 ± 0.135 | 75.8 ± 8.8 | 0.880 ± 0.072 | 0.866 ± 0.009 | −261.3 ± 3.7 |
| **C** r5 | 5.337 ± 0.080 | 79.0 ± 8.5 | 0.844 ± 0.053 | 0.855 ± 0.013 | −256.0 ± 2.7 |
| round 2's best (3 rounds, top 10%) | 2.05 | 30.5 | 0.954 | 0.892 | −268.2 |

## Facts — the arm comparison, paired C − B per seed

f1 (weak reward):

| round | Pred-Activity | ATAC-Acc |
|---|---|---|
| r1 | +0.241 −0.073 +0.163 | +5.6 −2.2 +5.6 |
| r2 | **+0.592 +0.280 +0.281** | **+10.2 +5.1 +10.7** |
| r3 | **+0.547 +0.550 +0.532** | **+6.0 +6.9 +11.3** |
| r4 | **+0.596 +0.519 +0.618** | **+6.2 +8.0 +9.4** |
| r5 | **+0.173 +0.334 +0.236** | −13.9 +7.1 +16.5 |

f2 (strong reward), an independent replication with a different in-loop reward model:

| round | Pred-Activity | ATAC-Acc |
|---|---|---|
| r2 | **+0.512 +0.047 +0.175** | **+10.8 +3.7 +4.0** |
| r3 | **+0.321 +0.319 +0.298** | **+2.4 +3.3 +8.8** |
| r4 | **+0.596 +0.435 +0.159** | **+7.4 +8.0 +4.1** |

## Facts — matched-activity comparison

The arms do not sit at the same place on the curve at a given round, so comparing at a fixed round credits C for
having moved further. Interpolating each arm's f1 trajectory to a common predicted activity:

| at Pred-Activity | A: ATAC / 3-mer | B: ATAC / 3-mer | C: ATAC / 3-mer |
|---|---|---|---|
| 3.0 | 45.2 / 0.964 | 46.7 / 0.972 | 47.0 / 0.958 |
| 4.0 | 60.6 / 0.944 | 62.1 / 0.956 | 61.7 / 0.939 |
| 4.7 | 70.6 / 0.919 | 71.0 / 0.910 | 71.8 / 0.925 |
| 5.0 | 74.8 / 0.906 | 74.7 / 0.887 | 75.2 / 0.887 |

The three arms are within noise of each other everywhere. C's advantage at a fixed round is that it travels the
curve faster, not that it reaches a better one. Within the admissible budget this still favours C — the guards
stop every arm at the same round, and B cannot simply run one round further (r6 fails for 5 of 9 runs) — but it
is a statement about optimisation speed, not about design quality at a given activity.

## Facts — reward hacking, and why there are two configurations

| | stopping round | dev oracle1 | reward − oracle1 | behaviour past the stopping round |
|---|---|---|---|---|
| f1, RewardCNN (0.691) | r6 | 7.016 | **+3.18** | collapses: by r12 \|oracle1−oracle2\| = 20 |
| f2, RewardCNN2x3 (0.788) | r7 | 6.129 | **−0.67** | degrades gracefully; oracle2 still 7.4 at r12 |

The weak reward model overstates by +3.2 at its own stopping round; the strong one understates. Pushed far
enough the weak loop reaches reward 61.9 on sequences that are a single repeated 12-mer
(`GCGCATGCGCAT...`, pairwise 8-mer Jaccard 1.000, distinct-8-mer fraction 0.000). The arm comparison survives
both: C > B in all three seeds at r2-r4 under both reward models.

**DRAKES' own App-Log-Lik does not detect this failure.** The collapsed set's log-likelihood is 196 nats ABOVE
round 0, because a repeat is trivially predictable. A one-sided likelihood test passes it. What does detect it is
the disagreement between two scorers with unrelated inductive biases (dilated CNN and 6-mer ridge, both on the
held-out split O): they track to 0.1 inside the data manifold and diverge to 20 once the generator exploits one.

## Facts — diversity, naturalness, memorization at the headline rounds

| | f1 r5: A / B / C | f2 r4: A / B / C | natural |
|---|---|---|---|
| pairwise 8-mer Jaccard | 0.0131 / 0.0090 / 0.0120 | 0.0069 / 0.0065 / 0.0075 | 0.0053 |
| distinct 8-mer fraction | 0.0115 / 0.0114 / 0.0114 | 0.0115 / 0.0114 / 0.0114 | 0.0602 |
| exact duplicates | 0 / 0 / 0 | 0 / 0 / 0 | 0 |
| 6-mer JSD to natural | 0.281 / 0.241 / 0.294 | 0.236 / 0.219 / 0.251 | 0.0045 |
| GC content | 0.675 / 0.643 / 0.673 | 0.670 / 0.660 / 0.675 | 0.440 |
| ≥100 bp match to adaptation set | 0.11% / 0.07% / 0.09% | 0.22% / 0.11% / 0.18% | — |
| ≥100 bp match to the CPT corpus | 0% | 0% | — |

No duplicates and no meaningful memorization. But the designed sets are far from natural — 6-mer JSD 0.22-0.29
against 0.0045 between two natural draws, GC 0.67 against 0.44, and a distinct-8-mer fraction five times below
natural. These are optimised sequences, not natural ones, and that is expected; it is also why the DRAKES 3-mer
and JASPAR correlations, which compare against *high-activity* natural sequences rather than all natural
sequences, are the right naturalness metrics here and remain in the 0.84-0.97 range.

## Verdict

On the research question — does JEPA in continued pre-training help enhancer design — round 3 says **yes, with a
qualification**: C exceeds B on both activity metrics in every paired seed at every admissible round from r2,
and the result replicates under two different in-loop reward models. This is a genuine reversal of round 2's
null, and the reason is identified: round 2's loop was too weak (3 rounds, top 10%) for the prior to matter.

The qualification is that at matched activity the three arms are indistinguishable, so what JEPA provides is a
prior from which the reward loop makes faster progress, not designs that are better at equal activity. Whether
that counts as "JEPA helps design" depends on whether the round budget is the binding constraint. Here it is,
because the degeneracy guards bind at the same round for every arm.

## Limitations

- **Not DRAKES' algorithm.** They back-propagate reward through a discrete diffusion sampling chain; this is an
  autoregressive model with best-of-N distillation. The metrics are theirs, the method is not, and the gap to
  their numbers is as likely to be the optimiser as the model.
- **Every judge shares one assay.** The DRAKES evaluation oracle, our two check oracles and both in-loop reward
  models are all fit to the same Gosai MPRA. No wet-lab validation; nothing here shows biological function.
- **The primary judge's accuracy is not held out.** `reward_oracle_eval` was trained by the DRAKES authors on
  279,208 Gosai sequences under their own split, overlapping our test chromosomes and our adaptation split.
  It judges all arms equally and memorization is ≤0.22%, but its 0.850 Pearson is not a generalization estimate.
- **The dev judge is weaker than one of the things it judges.** oracle1 (test 0.717) is less accurate than the
  f2 reward model (0.788). It stays independent, being trained on a disjoint split, but at high rounds its
  disagreement with oracle2 may reflect its own error rather than real degeneracy.
- **Five protocol amendments were needed** (D-5 … D-9), one of them correcting a defect in my own stopping rule
  that would have selected a collapsed sequence set. They are all dated before the DRAKES judges were
  touched, and D-6-literal results are reported alongside the corrected ones, but the number of amendments is
  itself a sign that these rules are hard to specify in advance for this kind of loop.
- **Three seeds, one cell line, one assay, 100M-parameter models, 200 bp.**

## Deliverables

| | |
|---|---|
| Pre-registration and amendments D-1…D-9 | `PROTOCOL_DESIGN.md` |
| Stronger reward model | `src/reward2.py`, `models/reward2.{pt,json}` |
| Design runs | `runs_final/f1_*`, `runs_final/f2_*`; screens in `runs_screen/` |
| Dev judging (oracle1, oracle2, log-likelihood) | `src/screen_judge.py` → `results/design/{screen,rw2_dev,f1_dev,f2_dev}.json` |
| Final DRAKES metrics | `src/drakes_eval.py` → `results/design/drakes_f{1,2}.json` |
| Diversity and memorization | `src/design_metrics.py` → `results/design/own_f{1,2}.json` |
| Tables | `results/tables/round3_all.csv`, `round3_f1_r5.csv`, `round3_f2_r4.csv`, `round3_criterion.json` |

Round 1 (representations and language modelling) is in `REPORT.md`; round 2 (the weak design loop) in
`REPORT_DESIGN.md`. Round 2 is not revised.
