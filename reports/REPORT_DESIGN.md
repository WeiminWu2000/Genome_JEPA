# Round 2 report — enhancer sequence design with the A / B / C generators

Pre-registration and amendments in `PROTOCOL_DESIGN.md`, written before any design, reward or oracle result existed.
Runs in `runs_design/`, tables in `results/tables/design_*.csv`, raw metrics in `results/design/`.

## Answer

**Not supported, and the three generators are indistinguishable.** After adapting each model to the enhancer
distribution and running the identical best-of-N design loop against one shared reward model, C did **not** beat B
on the primary metric. Per paired seed the difference in DRAKES Pred-Activity (median) was
**+0.19, −0.40, −0.17** — C wins once of three, mean **−0.13 ± 0.30**. The pre-registered criterion required
C > B in every seed.

The continued pre-training itself (A → B) is also worth nothing here: **+0.09, +0.09, −0.06**, mean +0.04. The
original GenomeOcean-100M, once adapted, designs as well as either CPT model.

The loop itself works well, and that part is solid: every arm moves from near the natural median to roughly the
80th–90th percentile of natural activity, confirmed by three independent judges.

## What was run

Each arm: domain adaptation on 311,786 enhancer sequences from the train chromosomes (sequences only, no labels),
then 3 rounds of best-of-N distillation — generate 30,000 × 200 bp, score with a fixed shared reward model, keep
the top 10%, continue NTP training on them. Identical settings, batches, sampling seeds and budgets for all arms.
3 paired seeds; A is one model run under the three design seeds, so its spread is design-loop noise alone.

Scorers, all frozen before the first design run:

| | role | source | HepG2 Pearson on our test chromosomes |
|---|---|---|---|
| CNN-A (ours, split R) | **in the loop** | trained here | 0.691 |
| DRAKES `reward_oracle_eval` | **primary judge** | published by the DRAKES authors | 0.850 |
| `binary_atac_cell_lines` | ATAC judge | published by the DRAKES authors | — |
| CNN-B (ours, split O) | check | trained here | 0.717 |
| 6-mer ridge (ours, split O) | check | trained here | 0.627 |

The in-loop reward model shares no training sequence with our two check oracles (disjoint halves R / O, either
strand), and is architecturally unrelated to the DRAKES judges.

## Facts — DRAKES evaluation table

Round 0 is the adapted prior (best-of-N with no reward training); round 3 is the designed set. Mean ± SD over
3 paired seeds.

| | Pred-Activity (median) ↑ | ATAC-Acc (%) ↑ | 3-mer Corr ↑ | JASPAR Corr ↑ | App-Log-Lik (median) |
|---|---|---|---|---|---|
| natural, test chromosomes | 0.109 | 1.10 | −0.094 | −0.024 | — |
| natural, top 1% | 5.071 | 59.70 | 0.941 | 0.893 | — |
| natural, top 0.1% | 6.266 | 78.69 | 1.000 | 1.000 | — |
| **A** round 0 | 0.132 ± 0.019 | 1.57 ± 0.33 | −0.002 ± 0.07 | 0.132 ± 0.12 | — |
| **A** round 3 | **2.004 ± 0.220** | 29.18 ± 5.52 | 0.944 ± 0.019 | 0.893 ± 0.016 | −266.7 ± 1.2 |
| **B** round 0 | 0.149 ± 0.024 | 1.55 ± 0.09 | −0.026 ± 0.01 | 0.088 ± 0.04 | — |
| **B** round 3 | **2.046 ± 0.203** | 30.48 ± 3.59 | 0.954 ± 0.010 | 0.892 ± 0.012 | −268.2 ± 1.0 |
| **C** round 0 | 0.156 ± 0.007 | 1.88 ± 0.41 | −0.013 ± 0.03 | 0.129 ± 0.10 | — |
| **C** round 3 | **1.916 ± 0.099** | 29.30 ± 2.90 | 0.935 ± 0.012 | 0.896 ± 0.006 | −268.7 ± 1.8 |

Per-seed primary metric, round 3:

| seed | A | B | C | C − B |
|---|---|---|---|---|
| 0 | 1.752 | 1.842 | 2.029 | +0.188 |
| 1 | 2.154 | 2.248 | 1.844 | −0.404 |
| 2 | 2.108 | 2.049 | 1.875 | −0.174 |

The arms are separated by less than one seed SD on every metric. With 3 seeds and a seed SD of ~0.2, this design
can only exclude differences larger than roughly ±0.5 in Pred-Activity; it is not evidence that the arms are
exactly equal, only that any difference is small compared with design-loop noise.

## Facts — reward hacking

The gap between the in-loop reward model and the independent DRAKES judge grows monotonically with the rounds:

| | round 0 | round 1 | round 2 | round 3 |
|---|---|---|---|---|
| A | +0.19 | +0.31 | +0.50 | +0.65 |
| B | +0.20 | +0.32 | +0.54 | +0.69 |
| C | +0.19 | +0.34 | +0.54 | +0.72 |

So roughly a quarter of the apparent reward gain at round 3 is specific to the reward model and not seen by the
independent judge. The effect is the same size in all three arms, so it does not distort the comparison, but it
means the in-loop reward number (≈2.9) overstates the achieved activity (≈2.2). All three independent scorers
agree with each other: DRAKES oracle 2.17–2.27, our CNN-B 2.37–2.45, our 6-mer ridge 2.11–2.20.

## Facts — diversity, naturalness, memorization (round 3)

| | A | B | C | natural |
|---|---|---|---|---|
| pairwise 8-mer Jaccard | 0.0032 | 0.0033 | 0.0029 | 0.0028 |
| exact duplicates | 0 | 0 | 0 | 0 |
| 6-mer JSD to natural | 0.133 | 0.142 | 0.130 | ~0.005 |
| GC content | 0.606 | 0.611 | 0.598 | 0.402 |
| ≥100 bp exact match to the adaptation set | 0.33% | 0.25% | 0.28% | — |
| ≥100 bp exact match to the CPT corpus | 0.01% | 0.01% | 0.00% | — |

No mode collapse: diversity is at the natural level and there are no duplicates. The designed sequences are
however far from the natural distribution (6-mer JSD 0.13 vs ~0.005 between natural draws) and markedly GC-rich
(0.60 vs 0.40) — the expected signature of optimising for activity rather than for realism.

## Verdict against the pre-registered criteria

| Criterion | Result |
|---|---|
| 1. C > B on Pred-Activity median in **every** seed | **not met** (1 of 3; mean −0.13 ± 0.30) |
| 2. C's reward−oracle gap ≤ B's + 2 SD | met (0.72 vs limit 0.78) |
| 3. C no worse on diversity, naturalness, memorization | met |
| 4. same sign on the independent check oracles | met in the sense that all judges agree C ≤ B |
| 5. no leakage or unfairness found | met, with the caveats below |

**Not supported.**

## Hypotheses (not established)

- **Domain adaptation erased whatever separated the arms.** This was flagged as a risk in the pre-registration and
  is what the data look like: at round 0 the three arms are already within noise of each other on every metric
  (Pred-Activity 0.132 / 0.149 / 0.156), after 26M tokens of adaptation on the same 311k sequences. A 500M-token
  difference in continued pre-training does not survive that. If any JEPA benefit exists for design, this pipeline
  would not see it; a test without adaptation, or with much lighter adaptation, would be a different experiment.
- **The design signal is dominated by the loop, not the prior.** All arms gain a factor of ~15 in predicted
  activity from the same three rounds. The reward model and the selection fraction plausibly set the outcome, and
  the generator's pre-training contributes little once it can produce the right length and alphabet.

## Limitations

- **This is not DRAKES' algorithm.** DRAKES fine-tunes a discrete diffusion model by back-propagating the reward
  through the sampling chain; these are autoregressive models trained by best-of-N distillation. The absolute
  numbers are therefore not comparable with the published DRAKES table, even though the metrics are theirs.
- **The judges share the assay.** The DRAKES evaluation oracle, our two check oracles and the in-loop reward model
  are all fit to the same Gosai MPRA. Their agreement bounds reward hacking against any one model; it says nothing
  about biological function. There is no wet-lab validation, and none of this shows the designed sequences work.
- **The primary judge's accuracy figure is not held out.** `reward_oracle_eval` was trained by the DRAKES authors
  on 279,208 Gosai sequences under their own split, which certainly overlaps our test chromosomes and our
  adaptation split R. Its 0.850 Pearson is therefore partly in-sample. It is a judge all arms share equally, and
  the low memorization rates (≤0.33%) argue against the arms exploiting it by reproducing its training sequences,
  but the figure should not be read as a generalization estimate.
- **Three seeds, one cell line, one assay, 100M-parameter models.**
- **JASPAR Corr saturates.** All three arms reach 0.89–0.90 against the top-0.1% reference, which is also what the
  natural top-1% set scores (0.893). The metric cannot separate the arms once they are in the right regime.

## Deliverables

| | |
|---|---|
| Pre-registration and amendments D-1…D-4 | `PROTOCOL_DESIGN.md` |
| Data split (R / O, disjoint), manifest and hashes | `src/design_data.py`, `data/design_manifest.json` |
| Reward model and our two oracles | `src/reward.py`, `models/*.pt`, `models/*.json` |
| DRAKES assets (CRC + sha256 verified, loaded with `weights_only=True`) | `external/drakes_models/` |
| Design loop | `src/design.py`, `run_design.sh`, `runs_design/d_<arm>_s<seed>/` |
| DRAKES metrics | `src/drakes_eval.py` → `results/design/drakes_metrics.json` |
| Our oracles, diversity, memorization | `src/design_metrics.py` → `results/design/own_metrics.json` |
| Tables | `results/tables/design_{all,reference,summary_round3}.csv`, `design_criterion.json` |

Round 1 (the representation and language-modelling study) is reported separately in `REPORT.md`.
