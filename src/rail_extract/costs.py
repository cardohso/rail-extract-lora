"""Effort, GPU time, API use and shadow cost (PREREGISTRATION.md section 6, "Cost").

    uv run python -m rail_extract.costs        # writes results/costs.json, prints the figures

Reads the label files, the training logs, the prediction records and the benchmark records. Nothing
is run, fetched or paid for. The shadow prices are fixed constants below, with their source and
date; they are published list prices, not what this project paid (it paid nothing).

- GPU time counts what the records log: training time, generation time of every local-model run,
  and the timed benchmark batches. It leaves out model loading, warm-ups, crashed or repeated
  sessions, and the overfit and speed checks.
- API tokens were not recorded (the response cache keeps text only). They are estimated at
  4 characters per token from the rendered prompt and the saved reply, without thinking tokens."""

from __future__ import annotations

import json
from pathlib import Path

from rail_extract import labels as L

CHARS_PER_TOKEN = 4
# gemini-3.5-flash-lite, standard paid tier, per million tokens. Checked 2026-12-05 on third-party
# price lists (eesel.ai, pricepertoken.com), not on Google's own page.
API_INPUT_USD = 0.30
API_OUTPUT_USD = 2.50
# One NVIDIA T4 on Google Cloud, on demand, GPU only (no VM). Google Cloud GPU pricing page,
# checked 2026-12-05.
GPU_USD_PER_HOUR = 0.35
SPLITS = ("train", "val", "test", "heldout")
A1_RUNS = {  # API runs that sent requests: (system, split, prompt, k)
    ("A-v1-k0", "val"): ("v1", 0),
    ("A-v4-k0", "val"): ("v4", 0),
    ("A-v4-k5", "val"): ("v4", 5),  # the run saved as A1 on validation was a cache replay of this
    ("A1", "test"): ("v4", 5),
    ("A1", "heldout"): ("v4", 5),
}
FINAL_ADAPTER = "C2"


def tokens(chars: int) -> int:
    return round(chars / CHARS_PER_TOKEN)


def api_cost(input_tokens: float, output_tokens: float, passages: int) -> float:
    return (input_tokens * API_INPUT_USD + output_tokens * API_OUTPUT_USD) / 1e6 / passages


def gpu_cost_per_passage(passages_per_s: float) -> float:
    return GPU_USD_PER_HOUR / 3600 / passages_per_s


def break_even(fixed: float, api: float, local: float) -> float | None:
    """Passages after which the local model's saving per passage repays a fixed cost."""
    saving = api - local
    return fixed / saving if saving > 0 else None


def label_counts(root: Path = L.ROOT) -> dict:
    out = {}
    for split in SPLITS:
        rows = L.read_jsonl(root / "data" / "labels" / f"{split}.jsonl")
        sources: dict[str, int] = {}
        for r in rows:
            sources[r["source"]] = sources.get(r["source"], 0) + 1
        out[split] = {
            "passages": len(rows),
            "with_requirements": sum(bool(r["requirements"]) for r in rows),
            "requirements": sum(len(r["requirements"]) for r in rows),
            "unsure": sum(bool(r.get("unsure")) for r in rows),
            "sources": sources,
            "human_seconds": sum(r.get("seconds") or 0 for r in rows),
        }
    return out


def gpu_hours(root: Path = L.ROOT) -> dict:
    training = sum(
        json.loads(p.read_text()).get("train_seconds", 0)
        for p in (root / "results" / "training").glob("*.json")
    )
    generation = {"val": 0.0, "final": 0.0}
    for p in (root / "predictions").glob("*/*.meta.json"):
        meta = json.loads(p.read_text())
        if not meta.get("backend", "").startswith("hf:"):
            continue
        key = "val" if p.name.startswith("val.") else "final"
        generation[key] += meta.get("generation_seconds", 0)
    bench = sum(
        cell.get("total_s", 0)
        for p in (root / "results" / "benchmarks").glob("*.json")
        for cell in json.loads(p.read_text())["cells"]
    )
    hours = {
        "training": training / 3600,
        "validation": generation["val"] / 3600,
        "test_and_heldout": generation["final"] / 3600,
        "benchmark": bench / 3600,
    }
    return hours | {"total": sum(hours.values())}


def training_runs(root: Path = L.ROOT) -> dict:
    logs = [
        json.loads(p.read_text())
        for p in sorted((root / "results" / "training").glob(f"{FINAL_ADAPTER}-s*.json"))
    ]
    return {
        "config": FINAL_ADAPTER,
        "runs": len(logs),
        "minutes": [round(x["train_seconds"] / 60, 1) for x in logs],
        "peak_gpu_gb": max(x["peak_gpu_gb"] for x in logs),
        "adapter_mb": round(logs[0]["adapter_bytes"] / 1e6),
        "trainable_parameters": logs[0]["trainable_parameters"],
        "gpu": logs[0]["gpu"],
    }


def api_usage(root: Path = L.ROOT) -> dict:
    from rail_extract import prompts
    from rail_extract.data import load_split

    examples = prompts.select_examples(load_split("train", root=root))
    runs = {}
    for (system, split), (variant, k) in A1_RUNS.items():
        rows = load_split(split, final=split != "val", root=root)
        shots = examples[:k] if k else None
        chars_in = sum(
            len(m["content"]) for r in rows for m in prompts.build_messages(r, variant, shots)
        )
        replies = L.read_jsonl(root / "predictions" / system / f"{split}.jsonl")
        chars_out = sum(len(r["raw"]) for r in replies)
        runs[f"{system}.{split}"] = {
            "requests": len(replies),
            "input_tokens": tokens(chars_in),
            "output_tokens": tokens(chars_out),
        }
    total = {
        key: sum(r[key] for r in runs.values())
        for key in ("requests", "input_tokens", "output_tokens")
    }
    return {"runs": runs, "total": total}


def shadow(usage: dict, hours: dict, root: Path = L.ROOT) -> dict:
    final = [usage["runs"]["A1.test"], usage["runs"]["A1.heldout"]]
    passages = sum(r["requests"] for r in final)
    api = api_cost(
        sum(r["input_tokens"] for r in final), sum(r["output_tokens"] for r in final), passages
    )
    bench = json.loads((root / "results" / "benchmarks" / "L1-none.json").read_text())
    best = max(
        (c for c in bench["cells"] if "passages_per_s" in c), key=lambda c: c["passages_per_s"]
    )
    local = gpu_cost_per_passage(best["passages_per_s"])
    tuning = hours["training"] * GPU_USD_PER_HOUR
    return {
        "prices": {
            "api_input_usd_per_million": API_INPUT_USD,
            "api_output_usd_per_million": API_OUTPUT_USD,
            "gpu_usd_per_hour": GPU_USD_PER_HOUR,
        },
        "a1_tokens_per_passage": {
            "input": sum(r["input_tokens"] for r in final) / passages,
            "output": sum(r["output_tokens"] for r in final) / passages,
        },
        "a1_usd_per_passage": api,
        "l1_passages_per_s": best["passages_per_s"],
        "l1_batch_size": best["batch_size"],
        "l1_usd_per_passage": local,
        "tuning_usd": tuning,
        "break_even_passages": break_even(tuning, api, local),
    }


def report(root: Path = L.ROOT) -> dict:
    hours = gpu_hours(root)
    usage = api_usage(root)
    return {
        "labels": label_counts(root),
        "gpu_hours": hours,
        "training": training_runs(root),
        "api": usage,
        "shadow": shadow(usage, hours, root),
    }


def main() -> None:
    r = report()
    (L.ROOT / "results" / "costs.json").write_text(json.dumps(r, indent=1))
    print("labels: passages / with requirements / requirements / unsure / human seconds")
    for split, c in r["labels"].items():
        print(
            f"  {split:8} {c['passages']:4} {c['with_requirements']:4} {c['requirements']:4} "
            f"{c['unsure']:3} {c['human_seconds']:3}  {c['sources']}"
        )
    print("GPU hours: " + ", ".join(f"{k} {v:.1f}" for k, v in r["gpu_hours"].items()))
    t = r["training"]
    print(
        f"training {t['config']}: {t['minutes']} min, peak {t['peak_gpu_gb']} GB, "
        f"adapter {t['adapter_mb']} MB, {t['trainable_parameters']:,} trainable parameters"
    )
    a = r["api"]["total"]
    print(
        f"A1: {a['requests']} requests, about {a['input_tokens']:,} input and "
        f"{a['output_tokens']:,} output tokens (estimated)"
    )
    s = r["shadow"]
    per = s["a1_tokens_per_passage"]
    print(
        f"shadow: A1 ${s['a1_usd_per_passage']:.4f}/passage "
        f"({per['input']:.0f} in, {per['output']:.0f} out tokens); "
        f"L1 ${s['l1_usd_per_passage']:.4f}/passage at {s['l1_passages_per_s']:.3f} passages/s "
        f"(batch {s['l1_batch_size']}); tuning ${s['tuning_usd']:.2f}; "
        f"break-even {s['break_even_passages']:,.0f} passages"
    )


if __name__ == "__main__":
    main()
