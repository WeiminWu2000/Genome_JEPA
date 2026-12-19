# Round 1 report — does JEPA continued pre-training improve GenomeOcean-100M?

Study root `/scratch/vqc8153/genome_jepa/cpt`. Protocol frozen in `PROTOCOL.md` before any downstream score of a
trained model existed; method in `METHOD_SPEC.md`; every run and every discarded iteration in `EXPERIMENTS.md`.
Test splits were scored once per model, each access logged in `audit/test_access.jsonl`.

## Answer

**Not supported.** Adding a JEPA-DNA-inspired latent objective to continued pre-training (C) did **not** beat
NTP-only continued pre-training (B) by the pre-registered margin on the primary metric. On mean GUE test MCC the
paired per-seed differences were **+0.0029, +0.0030, +0.0002**, against a required **≥ +0.01 in every seed**.

A small but entirely consistent secondary effect does exist: on DRAKES/Gosai activity prediction C beat B in
**3 of 3 seeds × 3 of 3 cell lines**, by +0.0045 HepG2 test Pearson (seed SD 0.0005), and by +0.0095 with an MLP
probe. It is reproducible and it survives the equal-compute comparison. It is also roughly the same size as the
benefit of the continued pre-training itself (A→B = +0.0062), and it comes with measurable costs: full
fine-tuning is worse by 0.023 MCC, 64-shot probing by 0.002, language modelling by 0.35%, and 6-mer JSD of
unconditional samples by about 9%.

## What was run

| | A | B | C |
|---|---|---|---|
| Definition | original GenomeOcean-100M @ `44b24d0…` | A + continued NTP | A + continued NTP + JEPA |
| Tokens | 0 | 500M × 3 seeds | 500M × 3 seeds |
| Final setting | — | SGD m=0.9, lr 5e-5 | same + JEPA (mean aggregator, γ = init spread), predictor warmup 1k steps |
| PFLOPs (seed 0) | 0 | 381 | 944 (2.47×) |
| GPU-hours (shared A100) | 0 | 3.6–4.2 | 4.7–6.4 |
| Peak memory | — | 7.7 GB | 13.5 GB |

Plus a **compute-matched B** (`fin_Bcm_s0`): seed-0 B continued on fresh decontaminated windows to 1.2373B tokens
= 946 PFLOPs, within 0.2% of C@500M.

Method screening used 7 C configurations and 5 B configurations at 50M tokens on dev only (`EXPERIMENTS.md`).
The paper-faithful C violated the pre-registered language-modelling limit (+5.1% bits/base vs A) and was ineligible.

## Facts — test results (three paired seeds)

C − B, equal data, per seed:

| Metric | seed 0 | seed 1 | seed 2 | mean ± SD | A (reference) |
|---|---|---|---|---|---|
| **GUE linear MCC (primary)** | +0.0029 | +0.0030 | +0.0002 | +0.0020 ± 0.0016 | 0.5610 |
| DRAKES HepG2 Pearson | +0.0045 | +0.0050 | +0.0040 | +0.0045 ± 0.0005 | 0.5016 |
| DRAKES HepG2 Spearman | +0.0054 | +0.0057 | +0.0041 | +0.0050 ± 0.0009 | 0.4664 |
| DRAKES K562 Pearson | +0.0015 | +0.0016 | +0.0006 | +0.0012 ± 0.0005 | 0.4524 |
| DRAKES SK-N-SH Pearson | +0.0058 | +0.0051 | +0.0058 | +0.0056 ± 0.0004 | 0.5263 |
| DRAKES HepG2 MLP probe | +0.0099 | +0.0100 | +0.0085 | +0.0095 ± 0.0008 | 0.5201 |
| GUE MLP probe | −0.0077 | +0.0253 | +0.0027 | +0.0068 ± 0.0168 | 0.5670 |
| GUE few-shot n=64 | −0.0015 | −0.0027 | −0.0024 | −0.0022 ± 0.0006 | 0.3859 |
| GUE few-shot n=512 | +0.0042 | +0.0047 | +0.0060 | +0.0050 ± 0.0009 | 0.4617 |
| **GUE full fine-tuning** | −0.0160 | −0.0132 | −0.0410 | −0.0234 ± 0.0153 | 0.6439 |
| LM test bits/base (lower better) | +0.0063 | +0.0070 | +0.0062 | +0.0065 ± 0.0005 | 1.8267 |

Absolute values, seed 0: B GUE 0.5627 / HepG2 0.5076 / bits-per-base 1.8053; C 0.5655 / 0.5121 / 1.8116.

**A → B** (the value of continued pre-training itself): bits/base 1.8267 → 1.8056 (−1.2%); GUE test MCC
0.5610 → 0.5621 (nil); DRAKES HepG2 0.5016 → 0.5078 (+0.0062); and a large change in generation (below).

**Equal compute** (C@500M = 944 PFLOPs vs B@1.2373B = 946 PFLOPs): GUE +0.0004, DRAKES HepG2 +0.0037,
DRAKES MLP +0.0110, full fine-tuning −0.0042. Same sign as equal data on the representation metrics.

The registered equal-compute comparison uses seed 0, the only seed with a compute-matched B. Read against C's
three-seed mean instead, the compute-matched B is **ahead** on the primary metric (0.5651 vs C's 0.5642 ± 0.0017)
and behind on DRAKES (0.5084 vs 0.5124 ± 0.0004). So on GUE the equal-compute result is a coin flip that happens
to land on C's side in the one seed where it could be computed; only the DRAKES direction is robust.

## Facts — unconditional generation (3 sampling seeds × 1000 sequences, 1000 bp)

| | A | B (3 seeds) | C (3 seeds) | natural floor |
|---|---|---|---|---|
| 6-mer JSD to reference | 0.1729 | 0.00193 ± 0.00013 | 0.00210 ± 0.00013 | 0.00130 |
| GC mean | 0.577 | 0.401 | 0.408 | 0.403 |
| ACGT-only fraction | 0.684 | 0.833 | 0.786 | — |
| pairwise 8-mer Jaccard | 0.0126 | 0.0139 | 0.0133 | 0.0137 |
| exact / near duplicates | 0 | 0 | 0 | 0 |
| ≥100 bp match to CPT data | 0% | 0.18% | 0.30% | 14.6% |

Continued pre-training changed generation drastically: A's samples are GC-rich (0.577) and far from the corpus
(6-mer JSD 0.173); after 500M tokens both B and C sit near the natural noise floor. Between B and C the
differences are small, and C is slightly worse on distribution match and on the fraction of clean ACGT output.

## Pre-registered criteria — verdict

| Criterion | Result |
|---|---|
| (i) C − B ≥ +0.01 mean GUE test MCC in **every** seed | **not met** (+0.0029, +0.0030, +0.0002) |
| (ii) same sign at equal compute | met (+0.0004) |
| (iii) LM degradation ≤ 1% | met (+0.35%, +0.39%, +0.34%) |
| (iii) generation limits | 11 of 12 checks met; seed 0's 6-mer JSD 0.00222 vs limit 0.00220 **fails** by 1% |
| (iv) no leakage or unfairness found | met, as far as the checks reach (see limitations) |

Criterion (i) fails by a factor of five, so the overall claim is **not supported**.

## Hypotheses (not established by this work)

- **The aggregator matters more than the loss.** GenomeOcean's `[SEP]` representation is nearly constant across
  sequences (mean pairwise cosine 0.998), so the paper's `[SEP]`-based JEPA target is close to degenerate here:
  the loss fell to 0.001 within 150 predictor-warmup steps. Switching to mean pooling made the latent task
  non-trivial (loss ≈0.22) and was the single largest dev gain among the C iterations (+0.009). This suggests the
  adaptation of JEPA-DNA to a causal, RMSNorm-scaled backbone is the binding constraint, not the objective itself.
- **The two evaluation families may be measuring different things.** C helps on DRAKES (regression on 200 bp
  enhancer fragments, chromosome-grouped) in every seed and cell line, and does not help on GUE classification,
  while hurting full fine-tuning. One reading is that a global latent objective improves a sequence-level summary
  while slightly reducing the plasticity of the weights. This is a hypothesis; nothing here isolates the cause.
- **This corpus may be the wrong place to look.** In both arms, GUE dev MCC *falls* as continued pre-training
  proceeds (B: 0.575 at 50M → 0.557 at 500M → 0.553 at 1.24B) while language modelling improves monotonically.
  The CPT corpus may be pulling representations away from what GUE rewards, which would compress any difference
  between B and C.

## Limitations

- **The equal-compute comparison is weaker than it looks.** B's EMA momentum reaches 1.0 at the 500M horizon, so
  its EMA encoder is frozen at 500M. The pre-registered rule (pick the encoder with the better GUE dev score)
  selected that frozen EMA for the compute-matched checkpoint, so "B at 1.2373B" is scored from 500M-token
  weights. Its online encoder, which did absorb the extra compute, is *worse* on dev (0.5525 vs 0.5549) and on
  DRAKES dev (0.5682 vs 0.5720), so the comparison is not favourable to C either way — but it does not cleanly
  test what extra compute buys. The rule was fixed in advance and was not changed after seeing this.
- **C is an adaptation of JEPA-DNA, not a reproduction.** The official code supports DNABERT-2, NTv3 and HyenaDNA,
  not a Mistral decoder. The final C also differs from the paper in aggregator, VICReg threshold, learning-rate
  schedule and NTP weight. A negative result here is evidence about *this* adaptation at *this* scale and budget.
- **Scale and budget.** One model size (100M), 500M CPT tokens, one corpus. The paper's effects were reported at
  different scales and on different backbones.
- **Single-corpus contamination.** CPT windows sharing a 64-mer with GUE or DRAKES dev/test were removed
  (3.5% of candidates), but contamination inside the *original* GenomeOcean pre-training cannot be ruled out and
  affects A, B and C alike. No homology or locus grouping was available for GUE; DRAKES uses a chromosome split.
- **Generation statistics are not biology.** Matching k-mer and GC distributions says nothing about function.
  Not detecting training-set matches is not proof that no memorization occurred.
- **The GUE MLP probe is too noisy to read** (seed SD 0.017, larger than any effect here).

## Deliverables

| | |
|---|---|
| Pre-registration, amendments | `PROTOCOL.md` |
| Method spec, paper/code/this-study diff | `METHOD_SPEC.md` |
| All runs, iteration log, failures | `EXPERIMENTS.md` |
| Correctness tests (20, all passing) | `src/tests.py` → `audit/tests.json` |
| Test-set access log | `audit/test_access.jsonl` |
| Result tables | `results/tables/{all_evals,selected_evals,final_test,compute,generation,final_comparison}.csv/json` |
| Learning curves | `figures/learning_curves_dev.png` |
| Raw per-model results | `results/<run>/`, `results/finetune/`, `results/generation/` |
| Checkpoints, logs, resume state | `runs/<run>/`, `logs/` |
| Data provenance and hashes | `data/pool_manifest.json`, `data/sources.json`, `assets/sha256.txt` |

Round 2 (enhancer sequence design with these generators) is pre-registered separately in `PROTOCOL_DESIGN.md`.
