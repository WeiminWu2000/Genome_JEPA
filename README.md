# Does JEPA continued pre-training help a genomic language model?

A pre-registered study of whether adding a Joint-Embedding Predictive Architecture objective to
continued pre-training of **GenomeOcean-100M** improves transferable representations, while
preserving language modelling and unconditional generation quality.

**Short answer: no.** The effect is real in sign, five times below the threshold fixed in advance,
erased by an equal-compute control, and reversed under full fine-tuning. Full write-up:
[`reports/REPORT_FINAL.md`](reports/REPORT_FINAL.md).

---

## The comparison

Everything starts from one pinned checkpoint, GenomeOcean-100M revision `44b24d0f3b2a…`:

| arm | definition |
|---|---|
| **A** | the original pretrained checkpoint, untouched |
| **B** | + continued next-token pre-training, 500M effective tokens |
| **C** | + continued next-token pre-training **and** JEPA, same tokens, same data order |
| **Bcm** | equal-**compute** control: next-token only, 1.237B tokens = the same 946 PFLOPs as C |

B and C differ in exactly one thing — the JEPA loss. Same initialisation, tokenizer, data order,
token budget and paired seeds (0, 1, 2). JEPA costs **2.47×** the compute at equal tokens, which is
why Bcm exists.

## Headline results

**Representation** (pre-registered primary: frozen linear probe on 4 GUE tasks, threshold
C − B ≥ +0.01 MCC on every seed):

| | A | B | C | Bcm (= C's FLOPs) |
|---|---|---|---|---|
| GUE linear probe MCC | 0.5610 | 0.5622 | 0.5642 | **0.5651** |
| GUE full fine-tuning MCC | **0.6439** | 0.6216 | 0.5981 | — |
| LM bits per base (lower better) | 1.8267 | **1.8060** | 1.8125 | 1.8063 |

C − B was +0.0029 / +0.0030 / +0.0002. **Not supported.** The ordering C > B > A does hold on 9 of 9
frozen-representation metrics (sign test p = 0.0013) — see [`reports/REPORT_CBA.md`](reports/REPORT_CBA.md) —
but equal-compute next-token training matches it, and full fine-tuning reverses it.

**Design** (200 bp HepG2 enhancers, five loop configurations, 15 paired units):

| | mean | units > 0 | Wilcoxon p |
|---|---|---|---|
| C − B, Pred-Activity | **+0.233** | 13 / 15 | **0.015** |
| B − A, Pred-Activity | **−0.246** | 5 / 15 | **0.018** |
| C − A, Pred-Activity | −0.013 | 6 / 15 | 0.85 |

Continued pre-training damages design performance; JEPA repairs that damage and adds nothing beyond
the original checkpoint.

## Three findings that outlive the verdict

1. **A collapse detector that does not detect collapse.** Per-sequence log-likelihood is used to
   check that a tuned generator has not degenerated. But degenerate sequences are trivially
   predictable, so their likelihood *rises* — our collapsed set (one 12-mer repeated 16×) scored
   **+196 nats above** baseline and a one-sided test passed it. We wrote that broken check ourselves
   first; the defect and its fix are in [`docs/PROTOCOL_DESIGN.md`](docs/PROTOCOL_DESIGN.md) with
   timestamps. What works is the disagreement between two held-out scorers with different inductive
   biases.
2. **The most accurate reward model was the worst to optimise against.** On a fixed pool of
   generated sequences, each scorer picking its own top 2%: our 0.788-accuracy ensemble lifted
   independent-oracle activity by **+3.591**; a 0.856-accuracy published Enformer lifted it by
   **+2.605**. Accuracy on the natural distribution did not predict usefulness as a selection signal
   off it. See [`src/scorer_diag.py`](src/scorer_diag.py).
3. **A published number that is largely self-graded.** The two checkpoints DRAKES ship — one to
   drive their loop, one to judge the result — agree at **Pearson 0.944**.

## Repository layout

```
src/        all study code (see below)
configs/    training configurations, one JSON per continued-pre-training run
scripts/    three launchers: gpu.sh, train_cpt.sh, design_loop.sh
tools/      chunked archive fetchers for large third-party assets
docs/       PROTOCOL.md, PROTOCOL_DESIGN.md (amendments D-1..D-11), METHOD_SPEC.md, EXPERIMENTS.md
reports/    REPORT.md, REPORT_DESIGN*.md, REPORT_FINAL.md, REPORT_CBA.md, REPORT_F1_METHOD.md,
            BLOG_SOURCE.md
results/    tables/ (CSV + JSON summaries)  design/ (per-run metric JSON)
audit/      tests.json — 20 correctness checks, all passing
```

### Launchers

Three, all taking `GPU=<index>`:

| script | what it runs |
|---|---|
| `scripts/train_cpt.sh <config>` | continued pre-training, resumes automatically; `configs/<config>.json` |
| `scripts/design_loop.sh` | a design configuration; `CFG` selects one of the five published rows |
| `scripts/gpu.sh <module.py> [args]` | anything else in `src/`, with the environment and paths set |

### Code map

| file | what it does |
|---|---|
| `src/common.py` | model loading, window data access, pooling, NTP loss, paths |
| `src/prepare.py`, `prepare_ext.py` | corpus preparation, decontamination, split manifests |
| `src/train.py` | continued pre-training for both arms (NTP, and NTP + JEPA) |
| `src/tests.py` | the 20 correctness checks |
| `src/evaluate.py` | language modelling, GUE probes, DRAKES prediction, diagnostics |
| `src/finetune.py`, `pick_encoder.py` | full fine-tuning; dev-only encoder/layer selection |
| `src/generate.py`, `gen_metrics.py` | unconditional generation and its statistics |
| `src/design_data.py` | enhancer splits R / O / dev / test, zero-overlap verified |
| `src/reward.py`, `reward2.py`, `reward_drakes.py` | in-loop scorers and the independent judges |
| `src/design.py` | the generate-score-retrain design loop (`reward_backend`, `kl_weight`) |
| `src/screen_judge.py`, `guards4.py` | validation judging and the five pre-registered guards |
| `src/drakes_eval.py` | the four frozen DRAKES metrics + App-Log-Lik |
| `src/design_metrics.py` | diversity, naturalness, memorisation |
| `src/scorer_diag.py` | selection-pressure diagnostic (finding 2 above) |
| `src/master_table.py`, `aim_summary.py`, `report.py` | result tables and verdicts |
| `src/jepa_diag.py` | is the JEPA objective non-trivial? (see *Open thread*) |

## Reproducing the tables

The committed result files are enough to rebuild every table without a GPU:

```bash
python src/master_table.py
python src/aim_summary.py --round f1=5 f2=4 g1=5 g2=5 h1=4
```

## Reproducing the experiments

Not included here, by size or licence: the GenomeOcean-100M weights, the tokenized corpus, the
DRAKES dataset and Enformer checkpoints, and 359 GB of run checkpoints. Point the code at your own
copies:

```bash
export GJ_ROOT=/path/to/this/repo          # scripts resolve this themselves if unset
export GJ_BPE_DIR=/path/to/genomeocean-bpe-256-v1
export GJ_GUE_DIR=/path/to/gue
```

- **GenomeOcean-100M** — Hugging Face, revision `44b24d0f3b2a6d5dd8a0113ebda51f1615374000`,
  expected at `assets/GenomeOcean-100M-44b24d0`.
- **DRAKES** (arXiv 2410.13643) — enhancer dataset and the `reward_oracle_{ft,eval}.ckpt` /
  `binary_atac_cell_lines.ckpt` Enformers. `tools/fetch_drakes_member2.py` extracts single members
  from the published archive with per-chunk retry.
- **JEPA-DNA** (arXiv 2602.17162) — the paper this adapts. `docs/METHOD_SPEC.md` states every
  departure; this is an adaptation to a causal backbone, **not** a reproduction.

Then, in order:

```bash
python src/prepare.py                                   # corpus, decontamination, split manifests
python src/tests.py                                     # the 20 correctness checks
GPU=0 bash scripts/train_cpt.sh fin_B_s0                # arm B  (and fin_C_s0, fin_Bcm_s0, seeds 1-2)
GPU=0 bash scripts/gpu.sh src/evaluate.py --ckpt runs/fin_C_s0/ckpt_500000000.pt
GPU=0 bash scripts/gpu.sh src/design_data.py            # enhancer splits R / O / dev / test
GPU=0 bash scripts/gpu.sh src/reward.py  --which reward # in-loop scorer + the two judges
GPU=0 bash scripts/gpu.sh src/reward2.py --seeds 3 --epochs 40
GPU=0 CFG=f1 bash scripts/design_loop.sh A_0 B_0 C_0    # and CFG=f2 g1 g2 h1, seeds 1-2
GPU=0 bash scripts/gpu.sh src/screen_judge.py   --runs 'runs_final/f1_*' --out results/design/f1_dev.json
GPU=0 bash scripts/gpu.sh src/design_metrics.py --runs 'runs_final/f1_*' --out results/design/own_f1.json
python src/guards4.py --dev results/design/f1_dev.json --own results/design/own_f1.json \
                      --runs f1_A_s0 ... --out results/design/f1_guards.json   # -> reported round
GPU=0 bash scripts/gpu.sh src/drakes_eval.py --runs 'runs_final/f1_*' \
                      --out results/design/drakes_f1.json --n 2000 --n_motif 640 --rounds 0 1 2 3 4 5
```

Detach a long run with `setsid nohup bash scripts/... &`.

## How the study was kept honest

- Success criteria, guards and the reported-round rule were written down **before** any test score
  existed. All 11 amendments to the design protocol are timestamped and state what they changed and
  why — including D-6, which was our own defective guard, and D-7, which fixed it.
- Method selection used validation data only. The frozen DRAKES judges were run **once per
  configuration**, over rounds 0..reported round, and never again.
- All five design configurations that were run are reported. None was dropped. The multiple-
  comparisons risk from running five is stated in D-11 and in the final report.
- Failed and superseded experiments are retained in the record: round 2 (loop too weak to separate
  the arms), two aborted configuration runs, four rejected screening configurations, and the λ = 0.1
  and 0.5 screens.

## Open thread

The JEPA objective barely moved: cosine between predictor output and EMA target went from
**0.877 to 0.908** over 500M tokens. A first diagnostic (`src/jepa_diag.py`) found the mean-pooled
representation space is highly anisotropic — **two unrelated sequences already sit at cosine
0.78–0.87** — so cosine is a weak training signal, and a mean pool over ~200 tokens is barely
perturbed by masking 20–37% of them. Mean pooling was *our* substitution for the paper's `[SEP]`
aggregator (`docs/METHOD_SPEC.md`).

This is the leading hypothesis for the null result. **It is not established** — the follow-up that
would confirm it, measuring how much of the JEPA signal survives removing the shared direction, was
not completed, and no code for it is shipped here.

## Limitations

Nothing was tested in a cell — activity numbers are model predictions, and the 3-mer and JASPAR
correlations measure resemblance to real high-activity sequences, not biological function. Three
seeds, one model scale (100M), one task family (200 bp HepG2 enhancers). Contamination of
GenomeOcean's own pre-training corpus cannot be excluded; we controlled only our own.
[`reports/REPORT_FINAL.md §5`](reports/REPORT_FINAL.md) has the full list.

## Citation

```
JEPA-DNA            arXiv:2602.17162
DRAKES              arXiv:2410.13643
GenomeOcean-100M    https://huggingface.co/pGenomeOcean/GenomeOcean-100M
```
