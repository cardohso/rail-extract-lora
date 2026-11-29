"""Tune and run the base-model prompting systems B1, B2 and B3 on validation. Needs a GPU.

    uv run python -m rail_extract.run_baselines

The plan is fixed here, before any base-model output exists, and uses the whole budget of eight
prompt variants (PREREGISTRATION.md section 4):

1. The five instructions v1 to v5, zero-shot. The best one is B1.
2. B1's instruction with k = 3, 5 and 8 train examples. The best of the three is B2.
3. B3 is the better of the B1 and B2 prompts, with schema-constrained decoding.

"Best" is the highest validation field micro-F1. A tie goes to the earlier run, so to the lower
instruction number, the smaller k, and B1 over B2. P* is the best of B1, B2, B3; a tie goes to B3.
Thinking stays off throughout: the pre-registration allows "low" but does not require trying it.

Every run is saved under predictions/ and results/; B1, B2 and B3 are saved again under their own
names, and results/baselines_selection.json records all scores and choices. Validation only."""

from __future__ import annotations

import argparse
import datetime
import json
import shutil
import time
from collections.abc import Callable
from pathlib import Path

from rail_extract import labels as L
from rail_extract import prompts
from rail_extract.backends import Backend, HFBackend
from rail_extract.data import load_split
from rail_extract.evaluate import format_summary, score_rows
from rail_extract.predict import BASE_MODEL, BASE_REVISION, predict, save

INSTRUCTIONS = ("v1", "v2", "v3", "v4", "v5")
SHOTS = (3, 5, 8)


def run_one(
    system: str,
    backend: Backend,
    rows: list[dict],
    variant: str,
    examples: list[dict],
    constrained: bool,
    root: Path,
    extra_meta: dict | None = None,
) -> float:
    """Generate, save and score one system; returns its field micro-F1."""
    t0 = time.monotonic()
    records = predict(system, rows, backend, variant, examples or None)
    meta = {
        "system": system,
        "split": "val",
        "n": len(records),
        "backend": backend.name,
        "prompt": variant,
        "prompt_hash": prompts.prompt_hash(variant, examples or None),
        "k": len(examples),
        "example_ids": [e["id"] for e in examples],
        "constrained": constrained,
        "thinking": False,
        "precision": "fp16",
        "generation_seconds": round(time.monotonic() - t0, 1),
        "date": datetime.date.today().isoformat(),
    } | (extra_meta or {})
    save(system, "val", records, meta, root)
    result = score_rows(system, "val", rows, {r["id"]: r for r in records})
    out = root / "results" / f"{system}.val.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1, ensure_ascii=False))
    print(format_summary(result), f"\n  generation {meta['generation_seconds']} s", flush=True)
    return result["summary"]["f1"]


def run(
    plain: Backend,
    make_constrained: Callable[[], Backend],
    rows: list[dict],
    train_rows: list[dict],
    root: Path,
    after_each: Callable[[], None] = lambda: None,
) -> dict:
    shots = prompts.select_examples(train_rows)
    scores: dict[str, float] = {}

    def go(system, variant, k, backend=plain, constrained=False) -> float:
        scores[system] = run_one(system, backend, rows, variant, shots[:k], constrained, root)
        after_each()
        return scores[system]

    zero = {v: go(f"B-{v}-k0", v, 0) for v in INSTRUCTIONS}
    best_v = max(zero, key=zero.get)  # max keeps the first of equal scores
    few = {k: go(f"B-{best_v}-k{k}", best_v, k) for k in SHOTS}
    best_k = max(few, key=few.get)
    b1 = go("B1", best_v, 0)
    b2 = go("B2", best_v, best_k)
    b3_k = best_k if few[best_k] > zero[best_v] else 0
    b3 = go("B3", best_v, b3_k, make_constrained(), True)
    final = {"B3": b3, "B1": b1, "B2": b2}  # B3 first: it wins a tie
    selection = {
        "instruction": best_v,
        "b2_k": best_k,
        "b3_k": b3_k,
        "p_star": max(final, key=final.get),
        "val_f1": scores,
    }
    (root / "results" / "baselines_selection.json").write_text(json.dumps(selection, indent=1))
    after_each()
    return selection


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--copy-to", type=Path, help="mirror outputs here after every run")
    ap.add_argument("--batch-size", type=int, default=4)
    a = ap.parse_args()

    def mirror() -> None:
        if a.copy_to:
            for name in ("predictions", "results"):
                shutil.copytree(L.ROOT / name, a.copy_to / name, dirs_exist_ok=True)

    plain = HFBackend(BASE_MODEL, BASE_REVISION, batch_size=a.batch_size)

    def constrained() -> HFBackend:
        return HFBackend.from_loaded(
            plain.model, plain.tok, plain.name, constrained=True, batch_size=a.batch_size
        )

    chosen = run(
        plain, constrained, load_split("val"), load_split("train"), L.ROOT, after_each=mirror
    )
    print(json.dumps(chosen, indent=1), flush=True)


if __name__ == "__main__":
    main()
