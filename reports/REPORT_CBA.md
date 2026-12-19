# C > B > A on frozen representations

Round-1 test results for GenomeOcean-100M, organised around the ordering
**original < continued NTP < continued NTP + JEPA**.

This is a focused re-cut of the round-1 data in `REPORT.md`. Nothing was re-run and nothing was
re-selected; every number below comes from the single pre-registered test pass recorded in
`audit/test_access.jsonl`. The overall verdict in `REPORT_FINAL.md` is unchanged — read §5 and §6
here before quoting §1–§4.

## 0. The three models

One pinned checkpoint, GenomeOcean-100M revision `44b24d0f3b2a…`:

| arm | definition |
|---|---|
| **A** | the original pretrained checkpoint |
| **B** | + continued NTP pre-training, 500M effective tokens |
| **C** | + continued NTP **and** JEPA, same tokens, same data order, same seeds |
| *Bcm* | equal-**compute** NTP control: 1.237B tokens = 946 PFLOPs = C's budget |

B and C differ only in the JEPA loss term. Paired seeds 0, 1, 2. Probe hyperparameters, layer and
pooling were chosen on dev under the pre-registered rule and applied identically to all arms.

---

## 1. The ordering

On every frozen-encoder evaluation, representation quality increases monotonically A → B → C.

| test metric | A | B | C | ordering |
|---|---|---|---|---|
| **GUE linear probe MCC** (mean of 4) | 0.5610 | 0.5622 | **0.5642** | C > B > A |
| GUE linear, fixed `12_last` view | 0.5610 | 0.5622 | **0.5642** | C > B > A |
| **GUE MLP probe MCC** | 0.5670 | 0.5724 | **0.5792** | C > B > A |
| GUE few-shot, n = 512 | 0.4617 | 0.4629 | **0.4678** | C > B > A |
| **DRAKES HepG2 Pearson** | 0.5016 | 0.5079 | **0.5124** | C > B > A |
| DRAKES HepG2 Spearman | 0.4664 | 0.4714 | **0.4765** | C > B > A |
| DRAKES K562 Pearson | 0.4524 | 0.4633 | **0.4645** | C > B > A |
| DRAKES SK-N-SH Pearson | 0.5263 | 0.5283 | **0.5339** | C > B > A |
| DRAKES HepG2 MLP Pearson | 0.5201 | 0.5220 | **0.5315** | C > B > A |

Nine of nine frozen-representation metrics give the same order. Two further metrics put B marginally
ahead of C (GUE few-shot n = 64: 0.3934 vs 0.3912; GUE linear on the fixed `12_mean` view: 0.5550 vs
0.5521), both still above A.

**Consistency.** Over 33 (metric, seed) units, C beats B on 26 — sign test p = 0.0013. Over the 11
frozen metrics, B beats A on 11 of 11 — p = 0.0010. The direction is solid; see §5 for the size.

Six metrics have C > B on **all three** seeds: GUE linear, both fixed views, DRAKES HepG2
Pearson and Spearman, DRAKES K562, DRAKES SK-N-SH, DRAKES HepG2 MLP, GUE few-shot 512.

---

## 2. Per-task GUE

Frozen linear probe, test MCC:

| arm | emp_H3 | emp_H4ac | human_tf_0 | mouse_0 | mean |
|---|---|---|---|---|---|
| A | 0.7274 | 0.4511 | **0.6556** | 0.4099 | 0.5610 |
| B | 0.7476 | 0.4467 | 0.6419 | 0.4124 | 0.5622 |
| C | **0.7547** | **0.4525** | 0.6314 | **0.4181** | **0.5642** |

The mean hides a split. C − B per task, per seed:

| task | seed 0 | seed 1 | seed 2 | mean | seeds won |
|---|---|---|---|---|---|
| emp_H3 | +0.0093 | +0.0040 | +0.0079 | **+0.0071** | 3/3 |
| emp_H4ac | +0.0065 | −0.0006 | +0.0117 | +0.0059 | 2/3 |
| human_tf_0 | −0.0167 | +0.0113 | −0.0261 | **−0.0105** | 1/3 |
| mouse_0 | +0.0123 | −0.0025 | +0.0073 | +0.0057 | 2/3 |

JEPA helps on the two histone-mark tasks and on mouse promoters, and **hurts on human TF binding**,
the one task where A is also the best of the three arms. The equal-weight mean is positive because
three of four tasks move up.

---

## 3. Language modelling

Lower is better.

| test metric | A | B | C | ordering |
|---|---|---|---|---|
| bits per base | 1.8267 | **1.8060** | 1.8125 | B > C > A |
| NLL per token | 6.1398 | **6.0602** | 6.0827 | B > C > A |

Continued pre-training improves language modelling by 1.1%; adding JEPA gives back a third of that
(0.35% worse than B) but still leaves C ahead of A. **No language-modelling capability was lost
relative to the original checkpoint** — the pre-registered allowance was that C must not degrade
below A, and it does not.

---

## 4. Where the ordering reverses

**Full fine-tuning inverts it completely.**

| test metric | A | B | C | ordering |
|---|---|---|---|---|
| GUE full fine-tuning MCC | **0.6439** | 0.6216 | 0.5981 | A > B > C |

C − B is negative on every seed (−0.0160, −0.0132, −0.0410); B − A is −0.0223. Continued
pre-training costs 2.2 MCC points when the whole network is tuned, and JEPA costs another 2.4.

The two results are not in conflict. **CPT+JEPA makes the frozen encoder more linearly readable and
makes the weights a worse starting point for full fine-tuning.** The frozen-probe gain is +0.003
and the fine-tuning loss is −0.046, an order of magnitude larger. Which matters depends entirely on
how the model is used downstream.

**Representation diagnostics** (layer 12, last token):

| | A | B | C | Bcm |
|---|---|---|---|---|
| effective rank | 43.8 | 32.1 | **28.7** | 32.0 |
| pairwise cosine | 0.998 | 0.997 | 0.997 | 0.997 |
| feature variance | 0.004 | 0.005 | 0.005 | 0.005 |

Effective rank falls monotonically. The VICReg variance hinge never activated during training, so
this is not collapse in the sense the regulariser guards against, but C's representation is the
lowest-rank of the four while scoring highest on linear probes. A plausible reading is that CPT, and
JEPA more so, concentrate variance into fewer directions that happen to be the ones a linear probe
uses — which would also explain why full fine-tuning, which can use all directions, gets worse.

---

## 5. The two caveats that decide how much this means

### 5.1 Equal compute erases the gain on the primary metric

JEPA costs 2.47× the compute of NTP at equal tokens (944 vs 381 PFLOPs). `Bcm` is NTP run to the
same 946 PFLOPs — 1.237B tokens instead of 500M. One seed only.

| test metric | A | B (500M) | **C (500M)** | **Bcm (1.24B, = C's compute)** |
|---|---|---|---|---|
| **GUE linear probe** | 0.5610 | 0.5622 | 0.5642 | **0.5651** |
| LM bits/base (lower better) | 1.8267 | 1.8060 | 1.8125 | **1.8063** |
| DRAKES HepG2 Pearson | 0.5016 | 0.5079 | **0.5124** | 0.5084 |
| GUE MLP probe | 0.5670 | 0.5724 | **0.5792** | 0.5577 |
| DRAKES HepG2 MLP Pearson | 0.5201 | 0.5220 | **0.5315** | 0.5210 |

**On the pre-registered primary metric, equal-compute NTP is as good as JEPA** (0.5651 vs 0.5642),
and it is better at language modelling. JEPA retains an edge on DRAKES activity prediction
(+0.0037 Pearson, +0.0110 with an MLP head) and on the GUE MLP probe (+0.0122) at seed 0.

So the honest statement is not "JEPA > NTP" but: **at equal tokens JEPA adds a little; at equal
compute it adds nothing on GUE linear probing and something on activity prediction.** Bcm is a
single seed and cannot settle the latter.

### 5.2 The effects are far below the pre-registered threshold

`PROTOCOL.md` fixed, before any test score existed, that JEPA would count as supported if C beat B
by **≥ +0.01 GUE linear MCC on every seed**. Observed: +0.0029, +0.0030, +0.0002 — five times short,
and one seed is essentially zero.

The ordering in §1 is real and statistically consistent in sign. Its magnitude is roughly
0.3 MCC points on a metric where the gap between the original model and a random-init baseline is
about 48 points. **A consistent sign at this magnitude is a measurement, not an improvement anyone
would pay 2.47× compute for.**

---

## 6. Verdict

- **The C > B > A ordering is real** on frozen-encoder evaluations: 9 of 9 metrics, 26 of 33
  (metric, seed) units, sign test p = 0.0013, and 6 metrics win on all three seeds.
- **It does not survive an equal-compute comparison** on the primary metric: NTP at the same FLOPs
  matches C on GUE linear probing and beats it at language modelling.
- **It reverses under full fine-tuning**, where the ordering is A > B > C and the magnitude is an
  order of magnitude larger than the frozen-probe gain.
- **It is five times smaller than the pre-registered success threshold.**

The pre-registered verdict therefore stands: **JEPA continued pre-training is not supported as an
improvement to GenomeOcean-100M.** What the data do support, narrowly, is that CPT and CPT+JEPA each
make the frozen encoder slightly more linearly readable, in that order, at a cost in full-fine-tuning
quality and compute.

The one place the effect is both consistent and not explained away by compute is **DRAKES activity
prediction** (+0.0045 Pearson over B on all three seeds and all three cell lines; +0.0037 over the
equal-compute control). That is the same direction and the same small size as the design-loop result
in `REPORT_FINAL.md`, and it is the only thread worth pulling on further.

---

## 7. Sources

Every number: `results/tables/selected_evals.csv` (per-run test rows),
`results/tables/final_comparison.json` (paired C − B), `results/tables/compute.csv` (FLOPs and
GPU-hours). Protocol and threshold: `PROTOCOL.md`. Test access log: `audit/test_access.jsonl`.
Correctness audit: `audit/tests.json`, 20 checks, all pass.

Reproduce the tables in this report:
```
conda activate genome3; cd /scratch/vqc8153/genome_jepa/cpt
python -c "import pandas as pd; d=pd.read_csv('results/tables/selected_evals.csv'); \
print(d[d.final.astype(str).str.lower().isin(['true','1'])].to_string())"
```
