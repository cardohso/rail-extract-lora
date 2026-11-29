"""Tune and run A1, the larger free-tier API model, on validation (PREREGISTRATION.md section 4).

    uv run python -m rail_extract.run_a1 --check     # one request: is the key and model working?
    uv run python -m rail_extract.run_a1

Needs GEMINI_API_KEY in the environment. The key is never printed or stored.

The plan is fixed here, before any A1 output exists, and uses the budget of three prompt variants:

1. Instruction v1 (the neutral one, also the training instruction), zero-shot.
2. Instruction v4 (the best zero-shot instruction for the small model), zero-shot.
3. The better of those two with k = 5 train examples.

"Best" is the highest validation field micro-F1; a tie goes to the earlier run. The best of the
three is saved again as A1; that repeat is served from the response cache and sends no request.
Output is schema-enforced by the API at temperature 0. Replies are cached under .cache/api/, so if
the daily quota runs out, running the same command later continues where it stopped."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rail_extract import labels as L
from rail_extract import prompts
from rail_extract.backends import Backend, GeminiBackend
from rail_extract.data import load_split
from rail_extract.predict import predict
from rail_extract.run_baselines import run_one

MODEL = "gemini-3.5-flash-lite"
SHOTS = 5


def run(backend: Backend, rows: list[dict], train_rows: list[dict], root: Path) -> dict:
    shots = prompts.select_examples(train_rows)
    scores: dict[str, float] = {}
    plans: dict[str, tuple[str, int]] = {}
    extra = {"precision": None, "thinking": "API default"}

    def go(system: str, variant: str, k: int) -> float:
        plans[system] = (variant, k)
        scores[system] = run_one(
            system, backend, rows, variant, shots[:k], True, root, extra_meta=extra
        )
        return scores[system]

    zero = {v: go(f"A-{v}-k0", v, 0) for v in ("v1", "v4")}
    best_v = max(zero, key=zero.get)  # max keeps the first of equal scores
    go(f"A-{best_v}-k{SHOTS}", best_v, SHOTS)
    best = max(scores, key=scores.get)
    variant, k = plans[best]
    go("A1", variant, k)
    selection = {"model": MODEL, "prompt": variant, "k": k, "val_f1": scores}
    (root / "results" / "a1_selection.json").write_text(json.dumps(selection, indent=1))
    return selection


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="send one request and show the result")
    a = ap.parse_args()
    backend = GeminiBackend(MODEL)
    if a.check:
        row = load_split("val")[0]
        record = predict("A1-check", [row], backend)[0]
        print("reply received; first 300 characters:")
        print(record["raw"][:300])
        return
    chosen = run(backend, load_split("val"), load_split("train"), L.ROOT)
    print(json.dumps(chosen, indent=1))


if __name__ == "__main__":
    main()
