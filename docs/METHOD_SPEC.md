# Method specification: JEPA-DNA-inspired continued pre-training of GenomeOcean-100M

Sources read: arXiv 2602.17162v4 (main text and appendix A.1–A.3), and the official code
`NVIDIA-Digital-Bio/JEPA-DNA` (main.zip, sha256 `5c250b65…24358`, unpacked to `external/official/`). In particular:
`train/pretrain/jepa_pretrainer.py`, `jepa_losses.py`, `jepa_schedulers.py`, `jepa_data/jepa_mask_sampler.py`,
`models/predictors/{predictor,transformer}.py`, `models/encoders/hyena_dna_model.py` (the official AR/NTP backbone
adapter), and `paper_examples/reproduce_params_files/params_{hyenadna,dnabert2}.json`.

The official code supports DNABERT-2, NTv3 and HyenaDNA, not GenomeOcean (Mistral decoder). C is therefore
an **adaptation inspired by JEPA-DNA**. It is not a reproduction of the paper. The old study's token-level
next-state MSE objective is not used and is not called JEPA-DNA.

## Components: paper / official code / this study

| Component | Paper | Official code (AR path, HyenaDNA) | This study (C) |
|---|---|---|---|
| Context encoder | GFM on masked input | HF causal LM on `input_ids` with span positions replaced by the tokenizer [MASK] | GenomeOcean (causal Mistral) on input with spans replaced by [MASK]=4; right padding, causal attention, no attention mask (exact for valid positions, tested) |
| Target encoder | EMA copy, full unmasked input | EMA copy; `F.layer_norm` over features; no grad | same: EMA copy of all backbone weights incl. LM head, layer-normed final hidden state, `torch.no_grad`, `requires_grad=False` |
| Global representation | last [SEP] for NTP backbones | last valid token of final hidden state | final post-norm hidden state at the last valid token ([SEP]) |
| Predictor | 4-layer pre-norm Transformer, dim d/2, 3 heads, GELU, frozen sincos pos | same but `predictor_num_heads=2` in the reproduce params; bidirectional, padding mask | replica of the official class: d=768→384, 4 layers, 2 heads, MLP 4×, GELU, pre-norm, sincos, LayerNorm, proj→768, trunc-normal(0.02) init |
| Re-masking | masked positions of h_ctx replaced by a learnable token | `torch.where(target_mask, mask_token, x)` after input projection | same |
| JEPA loss | 1 − cos(ẑ_glob, z_glob) | cosine, weight 1 | same, weight 1 |
| Masking | spans, scheduled 1–2 → 1–4 regions, 10–30% → 30–50% | `DNAMaskSampler`: k ~ U{1..max}, ratio ~ U[min,max] of positions 1..L−2; linear schedule over total steps | same sampler and schedule. Schedule horizon = number of steps for 500M tokens (18,8xx), held fixed |
| LLM loss (AR) | NTP via an extra full-sequence forward through a weight-shared causal encoder; weight 0.1 (text) | NTP on a separate unmasked forward, **unweighted (1.0)** | NTP on the unmasked forward, weight 1.0 (code). C must keep NTP |
| VICReg | var (hinge, γ=1, w=25) on encoder and predictor global vectors; cov (w=0.5) on encoder; extra eval-mode forward without dropout | identical; cov normalized by d(d−1) | identical formulas, per micro-batch of 32. **The NTP forward and the VICReg forward are one pass**, because GenomeOcean has no dropout (attention_dropout=0) and the two official passes are then mathematically identical |
| Phase 1 | 1,000 steps, encoder frozen, predictor only, lr 1e-5 | same; EMA update is a no-op | same (1,000 steps, frozen backbone, JEPA loss only). The batches are the first 1,000 batches of the same data order; the backbone sees each window once while it is being updated |
| Phase 2 | SGD m=0.9, wd 0.01, warmup 500 steps 3e-6→5e-6, cosine to 1e-6 | same | warmup 500 steps 0.6×→1×, then **constant LR** (so each intermediate checkpoint is a valid prefix of a longer run). Optimizer is screened {SGD (paper), AdamW}; wd only on ≥2-D tensors; grad-norm clip 1.0 |
| EMA momentum | 0.996 → 1.0 over training | linear in global step | linear over the 500M-token horizon |
| Batch | 32 × 4 accumulation = 128 | same | 32 × 4 = 128 windows of ≤256 tokens |
| Early stopping | d_ema rule | yes | not used (fixed token budgets); d_ema-like distance is logged |
| Downstream encoder | EMA target encoder | target checkpoint | both EMA and online are evaluated. The choice uses the pre-registered dev rule, applied identically to B, which also keeps an EMA copy (cost: memory only) |
| Variance batch truncation | sequences truncated to a uniform length | — | not done (one shared forward with NTP); most windows are 200–215 tokens |

## Deliberate deviations and reasons
1. **Constant LR after warmup** instead of cosine decay: intermediate checkpoints and the compute-matched B can then
   be read from a single run. Applied identically to B.
2. **NTP weight 1.0** (official code) rather than 0.1 (paper text): the research question requires keeping LM ability.
3. **Shared NTP/VICReg forward**: exact equivalence without dropout; it saves one forward+backward per step. The
   saving is reported, so the compute comparison is against this efficient C, not the official one.
4. **Optimizer screened**: the paper reports that AdamW hurts JEPA. The NTP baseline is normally trained with AdamW,
   so both arms get the same optimizer options and the choice is made on dev.
5. **Scale-adapted VICReg threshold (candidate)**: GenomeOcean's final-norm last-token features have a per-dimension std
   of ≈0.06 at initialization, against ≈1 for DNABERT-2's LayerNorm outputs. At step 0 the γ=1 hinge then gives a
   backbone-gradient norm of 63, against 4.5 for NTP and 1.6 for JEPA. In 8 AdamW steps it pushed NTP loss from
   6.20 to 6.65 (tests log). Variant `var_gamma='init'` sets γ to the measured initial per-dim std of each branch,
   so the hinge only resists collapse below the starting spread.

## Verified properties (`src/tests.py` → `audit/tests.json`)
Tokenizer/embedding agreement; special ids; window format; NTP causality; padding invariance of logits, loss and
pooling; default position ids; masks exclude [CLS]/[SEP]/padding; context/predictor blind to target tokens;
predictor re-masking and padding invariance; target encoder no-grad plus exact EMA update; all backbone parameters
receive gradients in C; predictor warmup freezes the backbone; resume equals continuous training for both arms; no
downstream labels or data paths in the trainer.

## Logged during training
Per term: NTP, JEPA, var_enc, var_pred, cov, mask fraction, feature std of encoder/predictor/target; total grad
norm (pre-clip); every 500 steps, per-term backbone-gradient norms, relative weight drift from A and online–EMA
distance; LR; EMA momentum; tokens; padded tokens; step GPU-seconds; tokens/s; peak memory. FLOPs per optimizer step
for each phase come from `torch.utils.flop_counter` (flops.json).

## Final configurations (fixed on dev at 50M tokens; see EXPERIMENTS.md)
Everything not listed below follows the training defaults (`src/train.py DEFAULTS`): micro-batch 32 × 4, warmup
500 steps, constant LR, clip 1.0, EMA 0.996→1 over 500M tokens, wd 0.01 on ≥2-D tensors.

| | B (`configs/fin_B_s*.json`) | C (`configs/fin_C_s*.json`) |
|---|---|---|
| Objective | NTP | NTP (w 1) + JEPA cosine (w 1) + VICReg var (w 25) + cov (w 0.5) |
| Optimizer | SGD m=0.9, lr 5e-5 | SGD m=0.9, lr 5e-5; predictor warmup 1,000 steps at lr 1e-4 |
| Global representation (JEPA) | – | **mean of the final hidden state over valid tokens** (context, target and VICReg vectors). The paper uses [SEP] for NTP backbones; [SEP] was nearly constant across sequences here (O-1) |
| VICReg γ | – | **per-branch initial per-dim std** (`var_gamma="init"`), not 1 |
| Masking, predictor, EMA target | – | as in the table above (official sampler and schedule, 4-layer d/2 predictor, layer-normed EMA target) |

The final C thus differs from the paper in its aggregator, its VICReg threshold, the 10× LR (SGD 5e-5 vs 5e-6) and
the constant LR. It is a JEPA-DNA-inspired adaptation that was tuned on dev within the pre-registered budget.
