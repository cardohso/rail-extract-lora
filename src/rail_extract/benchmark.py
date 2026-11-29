"""Inference latency, throughput and memory on one GPU (PREREGISTRATION.md section 6). One process
measures one system at one quantisation, so peak memory is not shared between configurations.

    uv run python -m rail_extract.benchmark --system B1 --quant none
    uv run python -m rail_extract.benchmark --system L1 --quant 4bit --adapter-root /kaggle/input

How it is measured:

- The 50 validation passages, in file order, in batches of 1, 4, 8 and 16. The test split is not
  used. Prompts are the ones each system was run with on validation.
- One untimed warm-up batch comes before each batch size.
- A batch's time covers tokenisation, generation and decoding. Every passage in a batch waits for
  the whole batch, so that time is its latency. p50 and p95 are over passages; at batch size 16
  there are only 4 batches, so treat that p95 as rough (n_batches is recorded).
- Peak memory is what PyTorch allocated during that batch size.
- 4-bit is bitsandbytes NF4 with double quantisation and fp16 compute; "none" is plain fp16.
- L1 and L2 use the seed 1 adapter (the first seed; none is selected by its score).
- Outputs from batch size 1 are scored, so quantised and unquantised quality can be compared
  without padding effects. This is a secondary result.

Writes results/benchmarks/<system>-<quant>.json after every batch size, and the scored outputs to
predictions/bench-<system>-<quant>/val.jsonl."""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import time
from collections.abc import Callable
from pathlib import Path

from rail_extract import labels as L
from rail_extract import prompts
from rail_extract import scoring as S
from rail_extract.data import load_split
from rail_extract.evaluate import score_rows
from rail_extract.predict import BASE_MODEL, BASE_REVISION, save

BATCH_SIZES = (1, 4, 8, 16)
QUANTS = ("none", "4bit")
SYSTEMS = ("B1", "B3", "L1", "L2")
ADAPTER_TAG = "C2-s1"


def percentile(values: list[float], q: float) -> float:
    """Linear interpolation between the two nearest ranks."""
    v = sorted(values)
    pos = (len(v) - 1) * q / 100
    low = int(pos)
    high = min(low + 1, len(v) - 1)
    return v[low] + (v[high] - v[low]) * (pos - low)


def system_spec(system: str, root: Path = L.ROOT) -> dict:
    """The prompt and decoding each system used on validation. B1 and B3 are read from the saved
    run records; L1 and L2 use the training instruction."""
    if system in ("L1", "L2"):
        return {"prompt": "v1", "k": 0, "constrained": system == "L2", "adapter": True}
    meta = json.loads((root / "predictions" / system / "val.meta.json").read_text())
    return {
        "prompt": meta["prompt"],
        "k": meta["k"],
        "constrained": meta["constrained"],
        "adapter": False,
    }


def find_adapter(base: Path, tag: str) -> Path:
    found = sorted(
        p.parent for p in base.rglob("adapter_config.json") if tag in p.relative_to(base).parts
    )
    if len(found) != 1:
        raise SystemExit(f"need exactly one adapter under a folder named {tag} in {base}: {found}")
    return found[0]


def adapter_info(path: Path) -> dict:
    weights = (path / "adapter_model.safetensors").read_bytes()
    return {
        "adapter_bytes": sum(f.stat().st_size for f in path.iterdir() if f.is_file()),
        "adapter_sha256": hashlib.sha256(weights).hexdigest(),
    }


def measure(
    backend,
    texts_in: list[str],
    batch_size: int,
    clock: Callable[[], float] = time.perf_counter,
) -> tuple[dict, list[str]]:
    backend.generate_batch(texts_in[:batch_size])  # warm-up, not timed
    outputs: list[str] = []
    latencies: list[float] = []
    total, tokens, n_batches = 0.0, 0, 0
    for start in range(0, len(texts_in), batch_size):
        batch = texts_in[start : start + batch_size]
        t0 = clock()
        out, new = backend.generate_batch(batch)
        seconds = clock() - t0
        outputs += out
        latencies += [seconds] * len(batch)
        total, tokens, n_batches = total + seconds, tokens + sum(new), n_batches + 1
    cell = {
        "batch_size": batch_size,
        "n_passages": len(texts_in),
        "n_batches": n_batches,
        "latency_p50_s": percentile(latencies, 50),
        "latency_p95_s": percentile(latencies, 95),
        "total_s": total,
        "passages_per_s": len(texts_in) / total,
        "new_tokens": tokens,
        "tokens_per_s": tokens / total,
    }
    return cell, outputs


def run_system(
    system: str,
    quant: str,
    backend,
    rows: list[dict],
    root: Path = L.ROOT,
    batch_sizes: tuple[int, ...] = BATCH_SIZES,
    clock: Callable[[], float] = time.perf_counter,
    info: dict | None = None,
    reset_memory: Callable[[], None] = lambda: None,
    peak_memory_gb: Callable[[], float | None] = lambda: None,
) -> dict:
    spec = system_spec(system)
    examples = None
    if spec["k"]:
        examples = prompts.select_examples(load_split("train"))[: spec["k"]]
    rendered = [backend.render(prompts.build_messages(r, spec["prompt"], examples)) for r in rows]
    report = {
        "system": system,
        "quant": quant,
        "split": "val",
        "backend": backend.name,
        "date": datetime.date.today().isoformat(),
        **spec,
        **(info or {}),
        "cells": [],
    }
    name = f"{system}-{quant}"
    out = root / "results" / "benchmarks" / f"{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    for size in batch_sizes:
        reset_memory()
        try:
            cell, texts = measure(backend, rendered, size, clock)
        except Exception as e:
            if type(e).__name__ != "OutOfMemoryError":  # only running out of memory is a result
                raise
            cell, texts = {"batch_size": size, "out_of_memory": True}, None
        else:
            cell["peak_gpu_gb"] = peak_memory_gb()
        report["cells"].append(cell)
        if texts is not None and "score" not in report:
            tag = f"bench-{name}"
            records = [S.make_prediction(r["id"], tag, t) for r, t in zip(rows, texts, strict=True)]
            save(tag, "val", records, {k: v for k, v in report.items() if k != "cells"}, root)
            scored = score_rows(tag, "val", rows, {r["id"]: r for r in records})
            report["score"] = scored["summary"]
            report["scored_batch_size"] = size
        out.write_text(json.dumps(report, indent=1, ensure_ascii=False))
        print(json.dumps(cell), flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--system", required=True, choices=SYSTEMS)
    ap.add_argument("--quant", required=True, choices=QUANTS)
    ap.add_argument("--adapter-root", type=Path, help="searched for the C2-s1 adapter (L1, L2)")
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=list(BATCH_SIZES))
    ap.add_argument("--limit", type=int, help="first N passages only (smoke runs)")
    a = ap.parse_args()

    from importlib.metadata import version

    import torch

    from rail_extract.backends import HFBackend

    if not torch.cuda.is_available():
        raise SystemExit("the benchmark needs a CUDA GPU")
    spec = system_spec(a.system)
    adapter, info = None, {}
    if spec["adapter"]:
        if not a.adapter_root:
            raise SystemExit(f"{a.system} needs --adapter-root")
        adapter = find_adapter(a.adapter_root, ADAPTER_TAG)
        info = {"adapter_run": ADAPTER_TAG} | adapter_info(adapter)
    backend = HFBackend(
        BASE_MODEL,
        BASE_REVISION,
        constrained=spec["constrained"],
        adapter=str(adapter) if adapter else None,
        precision="fp16",
        quant=None if a.quant == "none" else a.quant,
    )
    info |= {
        "gpu": torch.cuda.get_device_name(0),
        "versions": {
            p: version(p) for p in ("torch", "transformers", "peft", "xgrammar", "bitsandbytes")
        },
        "loaded_gpu_gb": round(torch.cuda.memory_allocated() / 1e9, 2),
        "max_new_tokens": backend.max_new_tokens,
    }

    def clock() -> float:
        torch.cuda.synchronize()
        return time.perf_counter()

    def reset_memory() -> None:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    run_system(
        a.system,
        a.quant,
        backend,
        load_split("val")[: a.limit],
        batch_sizes=tuple(a.batch_sizes),
        clock=clock,
        info=info,
        reset_memory=reset_memory,
        peak_memory_gb=lambda: round(torch.cuda.max_memory_allocated() / 1e9, 2),
    )


if __name__ == "__main__":
    main()
