# rail-extract

[![ci](https://github.com/cardohso/rail-extract-lora/actions/workflows/ci.yml/badge.svg)](https://github.com/cardohso/rail-extract-lora/actions/workflows/ci.yml)

Is a LoRA fine-tuned small model better than prompting at pulling measurable requirements
(parameter, comparator, value, unit, conditions) out of EU railway TSI passages, and is it worth
the effort? The plan was pre-registered before any labelling or training. The full write-up is
[REPORT.md](REPORT.md).

## 30-second summary

- **Fine-tuning beats prompting the same small model, clearly.** A LoRA adapter on
  `granite-4.2-3b` scores **0.690** field micro-F1 on 70 test passages. The best prompt for the same
  base model scores **0.392**. Difference **+0.298, 95% CI [+0.147, +0.443]**, with no extra
  invented numbers.
- **Against an API model (`gemini-3.5-flash-lite`, 0.592), the two cannot be told apart:** +0.099
  [−0.095, +0.296]. The pre-registered rule recommends fine-tuning, but by a margin of 0.005 that
  depends on one passage the labelling rules should have excluded. Without it, the rule picks the
  API model.
- **Prompting the 3B model alone does no better than regular expressions** (0.347).
- On a TSI the model never trained on (30 passages), every gap is too small to call.
- **Main caveat:** all labels were made by LLMs (Claude) and never checked by a human, so the
  scores measure agreement with those labels.
- Everything ran for €0 on a free Kaggle T4 and the Gemini free tier. One adapter trains in about
  25 minutes; it is 42 MB.

## Reproduce the reported numbers

No GPU and no key needed. Every number comes from the committed predictions.

```bash
uv sync --frozen
uv run python -m rail_extract.final_run --score    # re-score all saved test and held-out predictions
uv run python -m rail_extract.analysis             # bootstrap CIs and the pre-registered decision
uv run python -m rail_extract.error_analysis       # error categories
uv run python -m rail_extract.bench_table          # latency, throughput, memory
uv run python -m rail_extract.costs                # GPU hours, API use, shadow cost
```

Regenerating predictions needs a GPU ([docs/KAGGLE.md](docs/KAGGLE.md),
[docs/FINAL_RUN.md](docs/FINAL_RUN.md)), the trained adapters and a Gemini key for the API system.

**Adapters:** [cardohso/granite-rail-extract-lora](https://huggingface.co/cardohso/granite-rail-extract-lora) on Hugging Face (Apache 2.0). It holds
the three seeds used in the final run, in folders `C2-s1` to `C2-s3`, with a model card. The model
card is versioned here as [hf/README.md](hf/README.md).

## Repository map

| Path | What |
|---|---|
| [docs/PREREGISTRATION.md](docs/PREREGISTRATION.md) | The plan, frozen 2026-11-08 |
| [docs/LABELLING.md](docs/LABELLING.md) | Labelling rules |
| [docs/SELECTION.md](docs/SELECTION.md) | Choices made on validation |
| [docs/ANALYSIS.md](docs/ANALYSIS.md) | Statistics and error analysis notes |
| [docs/BENCHMARK.md](docs/BENCHMARK.md) | Inference benchmark method |
| `data/` | Passages, splits, labels (test hashes in `data/splits/FROZEN.sha256`) |
| `predictions/`, `results/` | Every system output and score |
| `src/rail_extract/` | Corpus, labelling, scoring, training, analysis |

## Development

```bash
uv run ruff check . && uv run ruff format --check . && uv run pytest
```

Tests run offline with models mocked. GPU runs use the `train` dependency group. The training
loop's own tests need torch: `uv run --frozen --group train pytest tests/test_train_loop.py`.

## Data and licences

Code: MIT. Base model `ibm-granite/granite-4.2-3b` (Apache 2.0). No weights are committed to git; the
adapters are on Hugging Face.
Passages are from EUR-Lex, © European Union, reused under Commission Decision 2011/833/EU
([data/SOURCES.md](data/SOURCES.md)). Consolidated texts have no legal effect, and nothing here is
legal advice.
