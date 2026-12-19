# Pre-registered protocol: JEPA continued pre-training of GenomeOcean-100M

Frozen 2026-12-17 23:45 CST. Written before any downstream score of a trained model existed, and before any
test-split score of any model existed. Changes after this point are appended under "Amendments" with a
timestamp and a reason, and never use test results.

## Models
- **A**: original `DOEJGI/GenomeOcean-100M` @ `44b24d0f3b2a6d5dd8a0113ebda51f1615374000` (no training).
- **B**: A + continued NTP on the CPT pool.
- **C**: A + continued NTP + JEPA-DNA-style latent objective (method spec in `METHOD_SPEC.md`).
- B and C use the same initial weights, tokenizer, data pool, per-seed data order, batch (128 windows),
  token-budget accounting and evaluation code. Paired seeds: s0 for screening, then s1 and s2 if expansion is triggered.

## Data
- CPT pool: `data/pool.npy` (2,701,601 windows / 561.4M valid tokens). It is drawn from the DNABERT-2 train windows
  (GenomeOcean BPE, 256-token windows), with windows that share any exact 64-mer (either strand) with GUE or DRAKES
  dev/test sequences removed. Seed s orders the pool with `default_rng(10000+s)`.
- Token budget = valid (non-pad) input tokens consumed by optimizer steps that update the backbone, counting
  [CLS]/[SEP]. C's predictor-warmup steps replay the first batches of the same order with a frozen backbone. They
  are not counted as tokens but are counted in compute.
- Checkpoints: 0 (= A), 50M, 100M, 250M, 500M tokens (B also 750M/1000M/1250M if a compute-matched run is made).
- Held-out LM data: `heldout_lm_dev` (20k validation windows, model selection) and `heldout_lm_test` (20k, final).
  Generation references: `heldout_gen_ref` (5k) and `heldout_gen_ref2` (5k, noise floor). All are disjoint.

## Representation evaluation (frozen)
- Candidates: layer ∈ {6, 9, 12} × pooling ∈ {mean over valid tokens, last token = [SEP]}. For trained models,
  encoder ∈ {online, EMA}. For each model, one (encoder, layer, pooling) is chosen by the mean GUE dev MCC over
  the four tasks, and the same rule is applied to every model. DRAKES uses its own choice, by HepG2 dev Pearson.
- GUE tasks: emp_H3, emp_H4ac, human_tf_0, mouse_0 with the published train/dev/test splits (checked disjoint,
  including reverse complement). Linear probe: standardized features, L2 logistic regression with
  C ∈ {1e-3, 1e-2, 1e-1, 1}, chosen per task on dev MCC. Metric: MCC at 0.5, plus the equal-weight task mean.
- DRAKES / Gosai MPRA (735,156 sequences of 200 bp; labels log2FC in HepG2, K562 and SK-N-SH). Chromosome-grouped split:
  test chr7+chr13 (62,190), dev chr19+chr21 (20k sampled from 49,393), train the other chromosomes (100k sampled).
  Ridge regression with α ∈ {1..1e5}, chosen on dev Pearson. Report Pearson and Spearman per cell line; the
  primary cell line is HepG2. The chromosome split is the pre-specified grouped/OOD evaluation.
- Secondary: MLP probe (one 256-unit hidden layer, wd ∈ {1e-4, 1e-2}, ≤30 epochs, early stopping on dev);
  few-shot (n = 64 and 512 balanced, 5 draws, C chosen on dev); full fine-tuning of the final A/B/C only.
- Diagnostics (interpretation only): effective rank, mean feature variance, mean pairwise cosine, normalized singular spectrum.

## Language modelling
- NLL per token: mean over predicted positions 2..L (including the final [SEP]) on `heldout_lm_*`.
- Bits per base: summed NLL of predicted DNA tokens (excluding [SEP]) / ln 2 / number of bases those tokens spell.
  This scores the tokenizer's single segmentation, not the marginal over segmentations, so it is an upper bound on
  the model's per-base code length. It is comparable across A/B/C because tokenizer and segmentation are identical.

## Generation
- Fixed sampling: prompt [CLS], temperature 1.0, no top-k/top-p. Special tokens are disallowed, and [SEP] is disallowed
  until 1000 bp, then the sequence is cropped to exactly 1000 bp (prefix sampling; see `src/generate.py`).
  Settings: n=1000 per sampling seed, sampling seeds {0, 1, 2}. Metrics at 1000 bp and on 200-bp prefixes.
- Models: A, and the final B and C (online encoder, the network that carries the NTP head). Intermediate checkpoints
  are not used for generation unless the final comparison is ambiguous; in that case the 250M checkpoint of both
  arms is added, with nothing else changed.

## Primary metrics and success criteria (frozen)
- **Primary representation metric**: mean GUE test MCC (frozen linear probe, dev-selected view), C vs B at 500M
  tokens (equal data). Key secondary: DRAKES HepG2 test Pearson.
- **Equal compute**: C at 500M vs B at the checkpoint whose measured FLOPs (torch FlopCounter, per step, times
  steps, including predictor warmup and EMA-target forwards) are closest to C's. Wall-clock GPU time is reported
  too, but it is confounded by GPU sharing.
- **LM degradation allowed** for C vs B: ≤ 1.0% relative increase in lm_test bits per base.
- **Primary generation metric**: 6-mer JSD to `gen_ref` at 1000 bp (mean over 3 sampling seeds). Allowed:
  C ≤ B + 2 × (sampling-seed SD of B), with no increase of exact-duplicate rate, near-duplicate rate (J8 > 0.5)
  or train ≥100 bp exact-match rate above B by more than 2 SD.
- **"JEPA effective in this setting"** requires all of: (i) C − B ≥ +0.01 mean GUE test MCC in every paired
  seed (3 seeds); (ii) the same sign at equal compute; (iii) LM and generation within the limits above;
  (iv) no leakage or unfairness found. Anything less is reported as "not supported" or "preliminary" (single seed).
- **Expansion to 3 seeds**: if the best C configuration beats the best B configuration on mean GUE dev MCC by
  ≥ 0.01 at 50M or 500M tokens in seed 0. If not, the final A/B/C at 500M are still evaluated once on test,
  with one seed and labelled preliminary.

## Method-selection budget
- Round 0 (seed 0, 50M tokens): B ∈ {AdamW 1e-5, AdamW 3e-5, SGD 5e-6 (paper)}; C ∈ {paper-faithful SGD 5e-6,
  paper losses + AdamW 1e-5, AdamW 1e-5 with scale-adapted VICReg γ}.
- Up to 4 further C iterations (one main factor each, ≤ 100M tokens, seed 0, dev only). B gets up to 2 further
  configurations (e.g. LR) so that its tuning budget is proportionate.
- Selection rule for "best": highest mean GUE dev MCC (selected view), provided lm_dev bits per base is no worse
  than A's +1%. Ties within 0.005 go to the better DRAKES HepG2 dev Pearson.
- Test data are scored once, after all selection, by `src/evaluate.py --final`. Each access is logged in `audit/test_access.jsonl`.

## Amendments
- **2026-12-18 00:45 CST (A-1, scheduling; no 500M or test result exists yet).** Paired seeds 1 and 2 of the final B and C
  configurations are run whenever compute allows, independent of the expansion trigger. Reason: if the trigger
  could only be evaluated at 500M (about 9 h for C on a shared A100), the replicate runs would not fit in the remaining
  allocation. Running more paired seeds cannot bias the comparison. The trigger is still reported, and the
  success criteria are unchanged.
- **2026-12-18 00:45 CST (A-2, compute-matched B).** The compute-matched B is the seed-0 final B run continued on
  `data/pool_ext.npy` (3,859,112 fresh windows, 802M tokens, same decontamination, appended after the main pool) up
  to the token count whose FLOPs equal C@500M (≈1.24B tokens by the FLOP counter). Its checkpoints at 750M, 1000M,
  1250M and at the exact matched token count are evaluated.
