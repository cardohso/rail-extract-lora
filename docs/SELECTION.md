# Selections made on validation

Every choice here uses the validation split only (50 passages, 21 with at least one requirement),
as fixed in `PREREGISTRATION.md`. The test and held-out splits have not been used by any system
chosen here. Table: `uv run python -m rail_extract.tune_table`.

## LoRA configuration: C2

C2 (r=16, learning rate 1e-4, 4 epochs, attention layers) had the highest validation F1 of C1 to C8
at seed 1: 0.639. The configurations ranged from 0.56 to 0.64. No interval has been computed for
these gaps, and with this few passages they should not be read as real differences.

## L*: L1 (unconstrained)

| Seed | L1 F1 | L2 F1 |
|---|---|---|
| 1 | 0.639 | 0.595 |
| 2 | 0.650 | 0.586 |
| 3 | 0.702 | 0.631 |
| Mean | 0.663 | 0.604 |

The pre-registered rule is the higher three-seed mean, so L* = L1.

**Caveat for the report.** L1 and L2 produce different text on only 1 or 2 of the 50 passages per
seed. In all three seeds, one of them is `tsi-prm:Appendix M §M.2 CHARACTERISTICS#1`, whose gold
answer is empty. L1 writes invalid JSON there, which scores as an empty prediction (the
pre-registered rule) and so counts as correct. L2 forces valid JSON and returns 9 to 11
requirements, all counted as false positives. Part of L1's lead therefore comes from failing in a
way that happens to score well. The rule is applied unchanged; the report must show this.

## P*: B1 (base model, zero-shot)

Eight prompt variants, the whole budget, run on the base model with thinking off. Scores are
validation field micro-F1. All records are under `predictions/B*/` and
`results/baselines_selection.json`.

| Run | F1 | Schema-valid |
|---|---|---|
| v1, zero-shot (the training instruction) | 0.355 | 86% |
| v2, short instruction | 0.029 | 48% |
| v3, with a procedure | 0.357 | 90% |
| **v4, with an empty-passage warning** | **0.447** | 92% |
| v5, example shape instead of schema | 0.392 | 94% |
| v4, k=3 | 0.153 | 78% |
| v4, k=5 | 0.289 | 82% |
| v4, k=8 | 0.136 | 80% |

B1 is v4 zero-shot (0.447), B2 is v4 with k=5 (0.289), and B3 is the v4 zero-shot prompt with
constrained decoding (0.397). The pre-registered rule picks the best of B1, B2 and B3, so P* = B1.
The three named runs repeat the generation; B1 scored the same as the run it repeats.

**Notes for the report.**
- An output that breaks the schema in any one requirement scores as an empty prediction for the
  whole passage (the pre-registered rule). This drives v2 (mostly empty `quote` strings) and part
  of the few-shot result.
- Few-shot made the base model worse. With k >= 3, 8 to 10 of the 21 passages that have
  requirements got an invalid output and 7 or 8 more got an empty list. The k=3 prompt was rendered
  with the model's chat template and its turns are formed as intended.
- Thinking "low" was allowed by the pre-registration and was not tried.
- The prompts were fixed before any base-model output on validation, but after the fine-tuned
  model's validation scores had been seen.

## A1: `gemini-3.5-flash-lite`, v4, k=5

Three prompt variants, the whole budget, run once on 2026-11-29 with schema-enforced output at
temperature 0 and the API's default thinking setting. The plan was fixed in
`src/rail_extract/run_a1.py` before any A1 output on validation. Records are under
`predictions/A*/` and `results/a1_selection.json`.

| Run | F1 | Schema-valid |
|---|---|---|
| v1, zero-shot | 0.544 | 100% |
| v4, zero-shot | 0.567 | 100% |
| **v4, k=5** | **0.594** | 98% |

A1 is v4 with the same five train examples as B2 (precision 0.458, recall 0.843, false extraction on
31.0% of empty passages). The run saved as `A1` was served from the response cache, so its text is
identical to `A-v4-k5`. The Groq fallback was not needed.

**Notes for the report.**
- No interval has been computed for the gaps between the three runs.
- A1's one invalid reply is on `tsi-loc-pas:Annex §7.1.2.2#8`, despite schema enforcement: 66,016
  characters that end in a repeating escape sequence. The cause was not investigated. That
  passage's gold answer is empty, so the invalid reply scores as correct, the same effect as in the
  L1 caveat.
- `generation_seconds` includes the 6.5 s pause between requests, so it is not a latency
  measurement. The value for `A1` itself (0.1 s) is a cache read.
- As with the small-model prompts, the A1 plan was fixed after the fine-tuned model's validation
  scores had been seen.
