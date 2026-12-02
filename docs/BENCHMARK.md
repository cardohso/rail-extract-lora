# Inference benchmark: what was measured and what to keep in mind

Run on 2026-12-02 on one Kaggle Tesla T4, with torch 2.15.0, transformers 5.22.2, peft 0.21.2,
bitsandbytes 0.50.2. Method: `src/rail_extract/benchmark.py`. Table:
`uv run python -m rail_extract.bench_table`. Records: `results/benchmarks/` and
`predictions/bench-*/`.

The fine-tuned systems use the seed 1 adapter, whose SHA-256 starts `a14c3873aa51` (the 42 MB
weights; the same file as in the validation run of `L1-C2-s1`).

## Checks done on import

- All eight system and quantisation combinations ran, with no out-of-memory cell.
- Re-scoring the saved outputs reproduces every saved score.
- With no quantisation, batch size 1 gives the same text as the batch-size-4 validation run on all
  50 passages for L1 and L2, and on 49 of 50 for B1 and B3. L1 therefore scores 0.639 and L2 0.595
  in both. B1 scores 0.428 here against 0.447 in the validation run; one passage differs.

## Notes for the report

- **One run per cell, 50 passages, no repeats.** A cell's p95 is set by a handful of passages, and
  at batch size 16 there are only 4 batches. Do not read small timing differences as real.
- **A batch waits for its slowest passage.** Passages per second barely rises with batch size
  (about 0.12 to 0.22) and drops at 16. Padding to the longest prompt and the longest output eats
  the gain on this GPU with these passage lengths.
- **The adapter was not merged into the base weights.** Without quantisation, L1 generates
  about 12 tokens/s at batch size 1 against about 20 for B1 on the same GPU. The LoRA layers add
  work at every step, so merging could close part of that gap; this was not measured.
- **4-bit (NF4) cut GPU memory** from about 7.5 GB to about 2.9 GB at batch size 1, and was not
  faster at batch size 1 (B1 14.5 against 20.2 tokens/s).
- **4-bit lowered quality for the fine-tuned systems:** validation F1 of L1 fell from 0.639 to 0.545
  and L2 from 0.595 to 0.492. For B1 and B3 the change was small and mixed (0.428 to 0.418, and
  0.380 to 0.388). These are single-seed, 50-passage scores with no interval. The quantised
  primary metric on the test split is a later step.
- The 4-bit L1 run generated 3,731 tokens against 5,018 without quantisation, so its outputs
  differ in length, which also affects its latency.
