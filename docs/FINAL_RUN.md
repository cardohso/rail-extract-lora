# The one run on the test and held-out splits

`results/freeze.json` records every system as it stood on validation: prompt and examples (with
hashes), decoding, quantisation, adapter (SHA-256), the hashes of the test and held-out label
files, and the hashes of the code that defines prompts, schema, scoring and backends. It was
written and committed before any test prediction existed. `final_run` stops if a label file, a
prompt or an adapter differs from it. A changed code file only prints a warning, because a bug that
is unrelated to any one system may be fixed after the test is opened (PREREGISTRATION.md section 5);
any such fix is reported as a deviation and every system is re-scored.

## Systems (15)

R0; B1, B2, B3; L1 and L2 at seeds 1, 2, 3 (config C2); A1 (`gemini-3.5-flash-lite`, prompt v4 with
5 train examples); and the 4-bit versions of B1 and of L1 at seeds 1, 2, 3. Local models run at
batch size 4 in fp16. Each system runs once on `test` (70 passages) and once on `heldout` (30).
A system that already has predictions is skipped, and one with predictions for only one split stops
the run, so nothing is generated twice.

## Steps

1. Kaggle, `STAGE = "final"`, with the private adapter dataset attached: `--part gpu`. About 3 to 4
   hours. Predictions are mirrored to `runs/final` after every system.
2. On your machine, with `GEMINI_API_KEY` set in the terminal: `--part cpu` runs R0 and A1
   (100 requests, about 12 minutes at the paced rate).
3. Copy the Kaggle `predictions/` into the repository, then `--score`.
