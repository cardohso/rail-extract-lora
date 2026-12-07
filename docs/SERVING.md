# Inference performance (after the study)

A follow-up on how fast the fine-tuned model (L1, seed 1) runs, done after the study was finished.
It uses the validation split only and changes nothing in [REPORT.md](../REPORT.md) or the
pre-registration.

**Status: part 1 is done. Part 2 (the GPU measurements) has not been run yet.**

## 1. Why p95 latency is 20 to 35 seconds

Source: `uv run --frozen --group train python -m rail_extract.output_lengths`, which reads the saved
validation outputs and the benchmark records. It needs no GPU.

**Long answers at a slow speed, not runaway outputs.** Tokens per output, batch size 1:

| System | p50 | p95 | Max | Outputs at the 2,048 limit | Seconds per token |
|---|---|---|---|---|---|
| B1, fp16 | 10 | 439 | 914 | 0 | 0.050 |
| B1, 4-bit | 102 | 465 | 645 | 0 | 0.069 |
| L1, fp16 | 6 | 326 | 697 | 0 | 0.082 |
| L1, 4-bit | 6 | 316 | 792 | 0 | 0.115 |

- More than half of L1's outputs are an empty list of about 6 tokens, so p50 is under a second. p95
  is an output with several requirements: 326 tokens at 0.082 s each is about 27 s, against 25.7 s
  measured.
- No output reached the limit, in these four runs or in the validation runs of seeds 1 to 3. The
  longest was 1,409 tokens (seed 2).
- The longest output of all three seeds is the same passage, PRM TSI Appendix M §M.2. Its label has
  no requirements, so that time goes on over-extraction.

**Fixed batches waste most of their slots.** A batch runs until its longest output ends. For L1 in
fp16:

| Batch size | Slots doing useful work | Seconds per step |
|---|---|---|
| 1 | 100% | 0.082 |
| 4 | 41% | 0.095 |
| 8 | 31% | 0.127 |
| 16 | 19% | 0.210 |

Each step also gets slower as the batch grows. Both effects together explain why batching barely
raised throughput in the study's benchmark.

## Token limit and stop settings, tested on the saved outputs

Decoding is greedy, so a lower limit only cuts an output short. Validation F1 for the three seeds:

| Setting | Seed 1 | Seed 2 | Seed 3 | Outputs cut (seeds 1, 2, 3) |
|---|---|---|---|---|
| 2,048, as run | 0.639 | 0.650 | 0.702 | 0, 0, 0 |
| 1,024 | 0.639 | 0.650 | 0.702 | 0, 1, 0 |
| 768 | 0.639 | 0.650 | 0.702 | 0, 1, 0 |
| 512 | 0.625 | 0.650 | 0.702 | 2, 1, 1 |
| 256 | 0.589 | 0.605 | 0.573 | 3, 3, 3 |
| Stop when the first JSON object closes | 0.588 | 0.650 | 0.702 | 1, 0, 0 |

- A limit of 1,024 costs no F1 here and bounds the worst case. It does not change p95, because p95
  outputs are far shorter than that.
- Stopping at the end of the first JSON object saves one token in total, because the model already
  stops by itself. It lowers seed 1's F1: one output has an extra closing brace, which makes it
  invalid, and an invalid output on a passage with no requirements is scored as correct. Stopping
  early makes it valid, and its false extractions then count. That is an effect of the scoring
  rule, not a worse model.

## 2. GPU measurements (not run yet)

Method: the docstring of [serving.py](../src/rail_extract/serving.py). How to run:
[KAGGLE.md](KAGGLE.md), stage `serving`. One Tesla T4, fp16, 50 validation passages.

| Configuration | What changes |
|---|---|
| `hf-lora-b1`, `hf-lora-b8` | Transformers, adapter not merged, batch 1 and 8 (the study's setup) |
| `hf-merged-b1`, `hf-merged-b8` | Adapter merged into the weights |
| `vllm-merged-c1`, `-c8`, `-c16` | vLLM with 1, 8 and 16 requests in flight |
| `vllm-lora-c8` | vLLM with the adapter loaded separately |
| `vllm-merged-c8-prefix` | vLLM reusing the instruction shared by all prompts |
| `hf-merged-b1-limit1024` | Token limit 1,024 instead of 2,048 |

Each configuration records p50 and p95 latency, throughput, peak GPU memory and validation F1.

Known risk: the vLLM documentation lists the T4 as supported, but its default attention code is
reported to be slow on that GPU, mostly when reading prompts
([vllm#60821](https://github.com/vllm-project/vllm/issues/60821)). If vLLM does not start, that is
recorded as the result.
