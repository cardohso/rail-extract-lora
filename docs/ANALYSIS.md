# Step 8: statistics and error analysis

Every number here comes from a script run on the saved scores. Nothing was re-generated or
re-tuned after the test set was opened.

    uv run python -m rail_extract.analysis                  # pre-registered: results/analysis.json
    uv run python -m rail_extract.analysis --exclude-rule6  # exploratory: results/analysis_rule6.json
    uv run python -m rail_extract.analysis --seed-check     # exploratory: results/analysis_seed_check.json
    uv run python -m rail_extract.error_analysis            # results/error_analysis.json

P\* = B1 and L\* = L1 (`docs/SELECTION.md`). The LoRA figures use per-passage counts averaged over
seeds 1 to 3. Intervals are 95% paired percentile bootstrap intervals (10,000 resamples, seed
20261108).

## Pre-registered result (main test, n = 70)

| | Estimate | 95% CI, passages | 95% CI, section groups |
|---|---|---|---|
| L\* − P\* field micro-F1 | +0.298 | [+0.147, +0.443] | [+0.121, +0.456] |
| L\* − A1 | +0.099 | [−0.095, +0.296] | [−0.093, +0.260] |
| P\* − A1 | −0.200 | [−0.421, +0.022] | [−0.454, +0.076] |
| Guardrail: L\* − P\* passage fidelity error | −0.014 | | limit +0.03, holds |

- **Outcome A** under both resampling schemes: Δ ≥ 0.10, lower bound > 0, guardrail holds.
- **Recommendation by the section 9 rule: fine-tuning.** The L\* − A1 lower bound (−0.095 by passage
  resampling, −0.093 by section-group resampling) is above −0.10.
- System F1 on test: L1 0.690 [0.562, 0.802], L2 0.726, A1 0.592 [0.416, 0.753], B1 0.392
  [0.265, 0.502], B2 0.398, B3 0.388, R0 0.347. Seeds: L1 0.713 / 0.689 / 0.666 (SD 0.024).

## How firm the recommendation is

1. **Fine-tuned vs prompting the same small model: firm.** About +0.30 F1. The lower bound is
   between +0.12 and +0.15 under every resampling scheme and bootstrap seed tried. The guardrail
   holds.
2. **Fine-tuned vs the API model: not firm.** The rule passes by 0.005. Bootstrap seed noise does
   not change that: the lower bound ranges from −0.098 to −0.089 over 10 seeds and both schemes
   (exploratory). The margin does depend on the data, though (next point).
3. **One mislabelled test passage decides it (exploratory).** Labelling rule 6 says that a passage
   with a limit table of more than 8 rows is dropped from sampling. One test passage
   (`tsi-loc-pas:Annex §Geometrical dimensions of wheelsets#1`) and three held-out passages are such
   tables. They were kept and labelled empty instead. A1 extracts 31 requirements from the test one,
   and all of them count as false positives. Without that passage:
   - L\* − P\* = +0.298 [+0.149, +0.447], still outcome A;
   - L\* − A1 = +0.019 [−0.129, +0.177], so the section 9 rule gives **prompting: A1**;
   - A1 F1 goes from 0.592 to 0.671, and L1 stays at 0.690.

   The four passages came from a check of every gold-empty passage that contains a table, not from
   system outputs. But that check was started after seeing A1's output on them, so this is
   exploratory and not a correction. Under pre-registration section 5, labels are not changed after
   the test set is opened.

**Plain reading:** fine-tuning clearly beats prompting the same 3B model. Against
`gemini-3.5-flash-lite`, the two cannot be told apart on this test set. The pre-registered rule
says "fine-tuning" only because of a 0.005 margin that depends on one passage the labelling rules
should have excluded.

## Held-out TSI (INF, n = 30, descriptive only)

- L\* − P\* = +0.058 [−0.121, +0.247]. This would be outcome C.
- A1 F1 is 0.189. It extracts 97 requirements from one empty-labelled Table 33 passage, and 183
  requirements in all against 30 gold.
- Without the three rule-6 passages (exploratory): L\* − P\* = +0.121 [+0.021, +0.297], L1 0.524,
  A1 0.417, B1 0.404.
- With 30 passages and 16 section groups the intervals are wide, from −0.38 to +0.52 under group
  resampling. Read these figures as a direction, not a result.

## Secondary comparisons (test, passage resampling)

| Comparison | F1 | Exact match | Fidelity error | False extraction |
|---|---|---|---|---|
| L2 − L1 | +0.036 [+0.000, +0.106] | +0.000 | +0.005 | +0.000 |
| B3 − B2 | −0.009 [−0.136, +0.133] | +0.029 | +0.029 | −0.025 |
| L1 − R0 | +0.343 [+0.245, +0.456] | +0.148 | +0.014 | −0.117 |
| A1 − R0 | +0.245 [+0.050, +0.435] | +0.000 | +0.014 | +0.150 |
| B1 − R0 | +0.045 [−0.112, +0.194] | +0.114 | +0.029 | −0.175 |
| L1 4-bit − L1 | −0.156 [−0.274, −0.054] | −0.029 | +0.014 | −0.042 |
| B1 4-bit − B1 | −0.027 [−0.171, +0.126] | −0.100 | +0.057 | +0.150 |

- L2 scored higher than L1 on test (0.726 vs 0.690), the reverse of validation. L\* stays L1, as
  selected on validation.
- The base model with prompting cannot be told apart from the regex baseline on F1.
- 4-bit quantisation costs the fine-tuned model about 0.16 F1. It mostly stops extracting: 7.3
  passages get nothing at all, against 1 at fp16.
- Full tables, including intervals for every metric: `results/analysis.json`.

## Error analysis (test, passages per category; seed means for LoRA)

| System | Empty: correct | Empty: invalid = correct | Empty: false extraction | Exact | Partly right | Nothing extracted | Invalid | Predicted / gold requirements |
|---|---|---|---|---|---|---|---|---|
| R0 | 32 | 0 | 8 | 0 | 22 | 8 | 0 | 78 / 109 |
| B1 | 37 | 2 | 1 | 1 | 19 | 8 | 2 | 68 / 109 |
| L1 | 36.7 | 0 | 3.3 | 5.7 | 21.7 | 1 | 1.7 | 98.7 / 109 |
| L2 | 36.7 | 0 | 3.3 | 5.7 | 22.7 | 1 | 0.7 | 110.7 / 109 |
| A1 | 26 | 0 | 14 | 6 | 23 | 1 | 0 | 193 / 109 |

1. **The base model under-extracts.** B1 extracts nothing on 8 of 30 passages that have
   requirements, and its largest error is missed conditions (140 FN). Fine-tuning mostly fixes
   recall: 1 passage missed, condition FN down to 88.
2. **A1 over-extracts.** It predicts 193 requirements against 109 gold, and false extraction is 35%
   of empty passages. Its false positives are mostly numbers the labelling rules exclude:
   test-procedure settings ("accelerate ... up to 30 km/h"), scope conditions ("if vmax ... ≥ 250
   km/h"), procedural thresholds ("diverges ... by more than 25 %"), and the rule-6 table. A few,
   such as the 75 mm door-sill gap in `tsi-prm:Annex §Level access#1`, are arguable. No labels were
   audited by a human (see limitations).
3. **The validation caveat about invalid JSON does not apply to test.** On validation, L1 gained
   from invalid output on one empty passage. On test, no LoRA seed produces invalid output on an
   empty passage. L1's 1.7 invalid outputs per seed fall on passages with requirements and cost it
   recall. B1 gains on 2 empty passages, B2 and B3 on 1 each.
4. **Fidelity is not a problem for any system.** At most 4.3% of test passages (B3) have a value or
   unit that is not in the passage. 4-bit B1 is worse, at 8.6%.

## Interpretations and deviations for REPORT.md

- *Interpretation:* "the more conservative outcome" (section 7) ranks C above B above A. Both
  schemes gave A on test, so it did not matter.
- *Interpretation:* for LoRA systems, the guardrail, exact match and false extraction use per-passage
  seed means, like F1.
- *Exploratory, not pre-registered:* the rule-6 sensitivity analysis and the bootstrap-seed check.
- *Process error to report:* four passages that labelling rule 6 says should have been dropped were
  labelled empty. The labels were drafted and adjudicated by LLMs with no human review (a known
  deviation from section 3).
