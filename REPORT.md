# Fine-tuning vs prompting for requirement extraction from EU railway TSIs

**Author:** João Pedro Cardoso. **Plan:** [docs/PREREGISTRATION.md](docs/PREREGISTRATION.md),
frozen on 2026-11-08 before any labelling, tuning or training. **Final run:** 2026-12-04 (GPU systems)
and 2026-12-05 (R0, A1).

Every number below is produced by a script in this repository from committed predictions. The
command is given under each table.

## 1. Answer

1. **Fine-tuning beats prompting the same small model, clearly.** A LoRA adapter on
   `granite-4.2-3b` (L1) scores **+0.298 field micro-F1** over the best prompt for the same base
   model (B1). The 95% CI is [+0.147, +0.443]. The guardrail holds: the fine-tuned model does not
   fabricate more numbers. This is pre-registered **outcome A**.
2. **Against an API model, the two cannot be told apart.** L1 − `gemini-3.5-flash-lite` (A1) =
   **+0.099 [−0.095, +0.296]**. The pre-registered rule asks for a lower bound above −0.10. It
   passes by 0.005, so **the rule's recommendation is fine-tuning**.
3. **That margin is fragile.** It depends on one test passage that the labelling rules say should
   not have been sampled (section 5.3). Without that passage, the same rule recommends A1. This
   check is exploratory and does not replace the pre-registered result.
4. **Is it worth the effort?** Compared with prompting a 3B model, yes: it is the difference
   between a tool that misses most requirements and one that finds most of them. Compared with a
   cheap API model, this experiment shows no quality reason to fine-tune. Cost, privacy, offline
   use or rate limits may still decide it (section 7, judgement).

## 2. Task, data and systems

**Task.** Given one passage (at most 250 words) from an EU railway TSI, return every measurable
requirement as JSON (parameter, comparator, value or range, unit, conditions, verbatim quote), or
an empty list.

**Data.** Nine consolidated EUR-Lex texts, 2,503 passages. The splits use leakage-controlled section
groups (pre-registration section 3). Counts: `uv run python -m rail_extract.costs`.

| Split | Passages | With requirements | Gold requirements |
|---|---|---|---|
| Train | 250 | 112 | 324 |
| Validation | 50 | 21 | 52 |
| Test (8 documents) | 70 | 30 | 109 |
| Held-out TSI (INF, never trained on) | 30 | 11 | 30 |

**Labels are LLM-made and not checked by a human** (section 8, deviation 1).

**Systems.** All were selected on validation only (`docs/SELECTION.md`):

| ID | System | Selected setting |
|---|---|---|
| R0 | Regex and rules from train | — |
| B1 = P\* | `granite-4.2-3b`, zero-shot | prompt v4 (best of 8 variants) |
| B2 | same, few-shot | v4, k = 5 |
| B3 | same, schema-constrained decoding | v4 zero-shot |
| L1 = L\* | LoRA (r 16, lr 1e-4, 4 epochs; best of 8 configs), unconstrained | 3 seeds |
| L2 | same adapters, schema-constrained | 3 seeds |
| A1 | `gemini-3.5-flash-lite`, schema-enforced output | v4, k = 5 (best of 3) |

L\* was chosen as L1 because it had the higher 3-seed validation mean (0.663 vs 0.604).

## 3. Main results (test, n = 70)

`uv run python -m rail_extract.analysis` (writes `results/analysis.json`).

| System | Field micro-F1 [95% CI] | Precision | Recall | Exact match | Number-fidelity error | False extraction on empty passages |
|---|---|---|---|---|---|---|
| R0 | 0.347 [0.224, 0.463] | 0.497 | 0.266 | 0.457 | 0.000 | 0.200 |
| B1 (P\*) | 0.392 [0.265, 0.502] | 0.575 | 0.297 | 0.571 | 0.029 | 0.025 |
| B2 | 0.398 [0.256, 0.509] | 0.552 | 0.311 | 0.529 | 0.014 | 0.075 |
| B3 | 0.388 [0.262, 0.497] | 0.560 | 0.297 | 0.557 | 0.043 | 0.050 |
| **L1 (L\*)** | **0.690 [0.562, 0.802]** | 0.764 | 0.629 | 0.605 | 0.014 | 0.083 |
| L2 | 0.726 [0.621, 0.809] | 0.755 | 0.700 | 0.605 | 0.019 | 0.083 |
| A1 | 0.592 [0.416, 0.753] | 0.464 | 0.816 | 0.457 | 0.014 | 0.350 |

LoRA rows use per-passage counts averaged over seeds 1 to 3. Per seed, the F1 of L1 is
0.713 / 0.689 / 0.666 (SD 0.024) and of L2 is 0.713 / 0.733 / 0.733 (SD 0.011). On test, seed 1 of
L1 and L2 produced identical outputs.

**Primary comparison and decision** (95% paired percentile bootstrap, 10,000 resamples, seed
20261108):

| | Estimate | Resampling passages | Resampling section groups |
|---|---|---|---|
| **L\* − P\*** | **+0.298** | [+0.147, +0.443] | [+0.121, +0.456] |
| L\* − A1 | +0.099 | [−0.095, +0.296] | [−0.093, +0.260] |
| P\* − A1 | −0.200 | [−0.421, +0.022] | [−0.454, +0.076] |
| Guardrail: L\* − P\* passage fidelity error | −0.014 | limit +0.03 | holds |

- Outcome: **A** under both schemes (Δ ≥ 0.10, lower bound > 0, guardrail holds).
- Recommendation rule (section 9): outcome A and the L\* − A1 lower bound > −0.10, so
  **fine-tuning**.

**Secondary comparisons** (passage resampling, no significance claims):

| Comparison | F1 difference [95% CI] |
|---|---|
| L2 − L1 | +0.036 [+0.000, +0.106] |
| B3 − B2 | −0.009 [−0.136, +0.133] |
| L1 − R0 | +0.343 [+0.245, +0.456] |
| A1 − R0 | +0.245 [+0.050, +0.435] |
| B1 − R0 | +0.045 [−0.112, +0.194] |
| B2 − R0 | +0.051 [−0.112, +0.197] |
| B3 − R0 | +0.042 [−0.115, +0.190] |

- Prompting the 3B base model cannot be told apart from regular expressions on F1. It does have
  higher exact match (+0.114) and far fewer false extractions.
- Constrained decoding did not help the base model (B3 ≈ B2 ≈ B1).
- L2 is slightly ahead of L1 on test, the reverse of validation. L\* stays L1, as selected.
- Intervals for exact match, fidelity and false extraction for every comparison are in
  `results/analysis.json`.

## 4. Held-out TSI (INF, n = 30, descriptive only)

| System | F1 [95% CI] |
|---|---|
| R0 | 0.326 [0.111, 0.524] |
| B1 | 0.398 [0.073, 0.698] |
| B3 | 0.454 [0.174, 0.717] |
| L1 | 0.455 [0.180, 0.788] |
| A1 | 0.189 [0.054, 0.550] |

- L\* − P\* = +0.058 [−0.121, +0.247]. The gain seen on test does not show on a TSI the model never
  saw in training. With 30 passages, though, a gain of that size could not have been confirmed
  either.
- A1's score is driven by one empty-labelled limit table, from which it extracts 97 requirements
  (section 5.3).

## 5. Error analysis

`uv run python -m rail_extract.error_analysis` (writes `results/error_analysis.json`).

### 5.1 Where each system goes wrong (test, passages; seed means for LoRA)

| System | Empty: correct | Empty: false extraction | Exact | Partly right | Nothing extracted | Invalid output | Predicted / gold requirements |
|---|---|---|---|---|---|---|---|
| R0 | 32 | 8 | 0 | 22 | 8 | 0 | 78 / 109 |
| B1 | 39 (2 of them invalid output) | 1 | 1 | 19 | 8 | 2 | 68 / 109 |
| L1 | 36.7 | 3.3 | 5.7 | 21.7 | 1 | 1.7 | 98.7 / 109 |
| A1 | 26 | 14 | 6 | 23 | 1 | 0 | 193 / 109 |

1. **The base model under-extracts.** On 8 of the 30 passages that have requirements, B1 returns
   nothing. Missed conditions are its biggest error (140 condition FN, against 88 for L1).
2. **Fine-tuning mainly fixes recall** (0.297 → 0.629) and raises precision too (0.575 → 0.764).
3. **A1 over-extracts.** It returns 193 requirements for 109 gold and extracts something from 35%
   of empty passages. Its recall is the highest (0.816) and its precision the lowest (0.464). Most
   of its false positives are numbers the labelling rules exclude: test-procedure settings
   ("accelerate ... up to 30 km/h"), scope conditions ("if vmax ≥ 250 km/h"), procedural
   thresholds ("diverges by more than 25 %"), and limit tables (5.3). A few are arguable, for
   example a 75 mm door-sill gap. A user who wants high recall and will review every output might
   prefer A1's errors.
4. **Number fidelity is not a problem for any system.** At most 4.3% of passages (B3) contain an
   output value or unit that is not in the passage.
5. **The invalid-output caveat from validation does not repeat on test.** On validation, L1 and A1
   each gained from one invalid output on an empty passage, which scores as correct
   (`docs/SELECTION.md`). On test, no LoRA seed and no A1 run produces invalid output on an empty
   passage. B1 gains from this on 2 passages, B2 and B3 on 1 each.

### 5.2 Per field (test, FP / FN)

| System | parameter | comparator | value | unit | conditions |
|---|---|---|---|---|---|
| B1 | 20 / 61 | 38 / 79 | 38 / 79 | 14 / 50 | 18 / 140 |
| L1 | 32 / 43 | 25 / 35 | 16 / 26 | 11 / 24 | 29 / 88 |
| A1 | 104 / 20 | 100 / 16 | 92 / 8 | 83 / 8 | 170 / 55 |

Conditions are the hardest field for every system.

### 5.3 A labelling error that decides the A1 comparison (exploratory)

Labelling rule 6 (`docs/LABELLING.md`) says that a passage with a limit table of more than 8 rows is
dropped from sampling, not labelled. Four such passages were kept and labelled empty: one in test
(`tsi-loc-pas:Annex §Geometrical dimensions of wheelsets#1`) and three in held-out (INF Tables 22
and 33). A1 extracts the table rows (31 and 97 requirements), and all of them count as false
positives.

`uv run python -m rail_extract.analysis --exclude-rule6` (writes `results/analysis_rule6.json`):

| Test without that passage (n = 69) | Estimate [95% CI] |
|---|---|
| L\* − P\* | +0.298 [+0.149, +0.447], still outcome A |
| L\* − A1 | +0.019 [−0.129, +0.177], so the rule gives **prompting: A1** |
| A1 F1 | 0.671 (L1 stays 0.690) |

The four passages were found by checking every gold-empty passage that contains a table, not by
looking at system scores. But the check started after A1's output on them had been seen. Under the
pre-registration, labels are not changed once the test set is open. So this is reported as a
sensitivity result, not a correction.

The other margin was also checked for bootstrap noise: over bootstrap seeds 1 to 10 and both
resampling schemes, the L\* − A1 lower bound stays between −0.098 and −0.089 (`--seed-check`). The
fragility comes from the data, not from the resampling.

## 6. Cost and speed

### 6.1 Effort and money

| Item | Logged |
|---|---|
| Money spent | €0 (Kaggle free T4, Gemini free tier, public model) |
| Human labelling hours | 0. Labels were drafted and adjudicated by Claude models (deviation 1) |
| Engineering hours | Not logged (deviation 4) |
| GPU time logged (one T4) | 13.5 h: training 6.0 h (10 runs), validation generation 1.2 h, test and held-out generation 3.3 h, benchmark 3.1 h. Excludes model loading, crashed or repeated sessions, overfit and speed checks |
| Training one adapter | 24 to 29 min, peak 11.6 GB, adapter 42 MB, 10.5 M trainable parameters |
| A1 API requests | 250 (150 validation, 100 test and held-out) |
| A1 tokens | Not recorded. Estimated from characters at 4 per token: about 430 k input and 70 k output, excluding thinking tokens |

Command: `uv run python -m rail_extract.costs` (writes `results/costs.json`). Per-configuration
training figures: `uv run python -m rail_extract.tune_table`.

### 6.2 Shadow cost (published paid prices, December 2026, USD)

Prices: Gemini 3.5 Flash-Lite at $0.30 per million input tokens and $2.50 per million output
tokens (standard tier; from third-party price lists, not Google's own page); a Google Cloud T4 at
$0.35 per GPU-hour on demand, GPU only, without the VM. Both are constants in
`src/rail_extract/costs.py`, which computes this table.

| | Per passage | Basis |
|---|---|---|
| A1 | about $0.0014, plus thinking tokens | about 2,170 input and 290 output tokens per test or held-out request |
| L1 on one T4 | about $0.0005 | 0.18 passages/s at batch size 8 (fp16), GPU only |
| Whole tuning (all 10 training runs) | about $2.10 | 6.0 GPU-hours |

At these prices the local model saves about $0.0009 per passage. That would repay the GPU cost of
tuning after about 2,500 passages. The labour of building a labelled training set and the training
code costs far more than the GPU time, and it was not logged. So on money alone, the break-even
volume is unknown and much higher. These are estimates, not measurements.

### 6.3 Inference on one T4 (validation, 50 passages, one run per cell)

`uv run python -m rail_extract.bench_table`. Details and caveats: `docs/BENCHMARK.md`.

| System | Quant | Batch 1: p50 / p95 latency (s) | Passages/s (best batch size) | Peak GPU memory, batch 1 |
|---|---|---|---|---|
| B1 | fp16 | 0.9 / 20.4 | 0.19 (1) | 7.5 GB |
| B1 | 4-bit | 7.1 / 31.2 | 0.16 (8) | 2.9 GB |
| L1 | fp16 | 0.9 / 25.7 | 0.18 (8) | 7.5 GB |
| L1 | 4-bit | 1.1 / 34.7 | 0.22 (8) | 2.9 GB |

- Batching barely raises throughput. A batch waits for its slowest output.
- The adapter was not merged into the base weights. Merging could make L1 faster, but that was not
  measured.
- **4-bit costs the fine-tuned model quality.** On test, the 3-seed L1 F1 falls from 0.690 to 0.534;
  the difference is −0.156 [−0.274, −0.054]. Mostly the 4-bit model stops extracting (7.3
  passages with nothing extracted, against 1). For B1 the change is −0.027 [−0.171, +0.126].

## 7. When the answer would change (judgement, not result)

- **Choose the fine-tuned local model** when passages cannot leave the machine, when the work must
  run offline, when volume is high enough that API cost or free-tier rate limits
  matter, or when precision matters more than recall.
- **Choose the API model** when there is no labelled training set and no GPU, and a reviewer checks
  every output anyway. Then A1's higher recall is useful and its false extractions are cheap to
  reject.
- **Do not use the base 3B model with prompting alone** for this task. On F1 it does no better than
  regular expressions.

## 8. Deviations from the pre-registration

1. **Labels were not checked by a human.** The plan was that the author reviews every train and
   validation label and labels or fully checks every test label. Instead, two independent Claude
   drafters (Sonnet 5.5 and Opus 5.5) labelled every split. Where they disagreed or were both
   unsure, a third Opus 5.5 adjudicator chose one draft. Test: 57 agreed, 13 adjudicated.
   Held-out: 21 and 9. The author decided on 2026-11-09 not to review, for lack of domain
   knowledge (`data/drafts/README.md`). **The results measure agreement with LLM-made labels, not
   with verified ground truth.** The 15-passage consistency re-label, the 10% audit of agreed
   labels and the author's decision on `unsure` passages were not done. Unsure counts: train 33,
   validation 9, test 11, held-out 5. Test drafts were made in isolated sessions, and the session
   that wrote prompts and code never read test drafts or labels until the error analysis (step 8).
2. **Four table passages that labelling rule 6 excludes were labelled empty** (section 5.3). This
   was found after the test set was opened. Labels were left unchanged, and the effect is reported
   as a sensitivity result.
3. **Labelling time is zero human hours.** LLM drafting cost was not logged in tokens either.
4. **Engineering hours were not logged**, so the cost section cannot give a full break-even.
5. **A1 token counts were not recorded.** The response cache keeps text only. Tokens in section 6
   are estimates. A1 ran with the API's default thinking setting.
6. **The small-model prompts and the A1 plan were fixed after the fine-tuned model's validation
   scores had been seen.** No test data was involved, but the prompt author knew the target to
   beat.
7. **Training used fp16 on the T4**, which has no bf16 support. A resumed run is therefore not
   bit-exact. No final run needed a resume.
8. **The first Kaggle attempt at the final GPU run crashed** after B1 and B2. The cause was not
   found. Its outputs were not scored. The committed predictions come from a complete run on
   2026-12-04 that matched the committed freeze (`results/freeze.json`) and used greedy decoding,
   so a repeat cannot pick a better result.
9. **Interpretations made in step 8:** "the more conservative outcome" ranks C above B above A, and
   for LoRA systems the guardrail, exact match and false extraction also use per-passage seed means.
   Neither changed the outcome on test.
10. **Exploratory analyses, not pre-registered:** the rule-6 exclusion and the bootstrap-seed check
    (section 5.3).

No scorer bug was found after the test set was opened. Nothing was re-tuned.

## 9. Limitations

- **Labels:** see deviation 1. Any systematic LLM labelling bias, such as the rule-6 error, affects
  every system, but not equally. A1's style differs most from that of the Claude labellers.
- **Small samples.** 70 test passages and 30 held-out. Differences under about 0.15 F1 are mostly
  not resolvable, and the held-out results are descriptive.
- **One domain, English only, one base model, one API model, run once.** The API model may change
  behind the same name. A1 ran on 2026-12-05.
- **The sample is enriched in candidate passages**, so false-extraction rates do not reflect the
  natural share of requirement-bearing text.
- **Strict scoring:** an output that breaks the schema anywhere counts as an empty prediction for
  the whole passage.
- Tables are flattened to text, figures were dropped, and chunking can split a rule from its
  context.
- Consolidated texts have no legal effect, and nothing here is legal advice.

## 10. Reproducing

From a fresh clone, with no GPU and no key:

```bash
uv sync --frozen
uv run python -m rail_extract.final_run --score       # re-score every saved prediction
uv run python -m rail_extract.analysis                # bootstrap, decision, tables above
uv run python -m rail_extract.analysis --exclude-rule6
uv run python -m rail_extract.error_analysis
uv run python -m rail_extract.bench_table
uv run python -m rail_extract.costs
```

Regenerating predictions needs a GPU (`docs/KAGGLE.md`, `docs/FINAL_RUN.md`), the trained adapters
([cardohso/granite-rail-extract-lora](https://huggingface.co/cardohso/granite-rail-extract-lora) on Hugging Face, Apache 2.0, the exact files of the final
run), and a Gemini key for A1.

## 11. Licences and sources

Code: MIT. Base model `ibm-granite/granite-4.2-3b`, Apache 2.0, revision
`4e9c275e232f10211ec88644d106a1f6a1b60e06`. No weights are committed to git; the
three adapters are on Hugging Face (link above). Passages are quoted verbatim
from EUR-Lex, © European Union, and reused under Commission Decision 2011/833/EU
(`data/SOURCES.md`).
