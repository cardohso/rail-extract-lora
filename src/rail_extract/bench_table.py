"""Tables of the benchmark results (PREREGISTRATION.md section 6).

    uv run python -m rail_extract.bench_table

Reads results/benchmarks/*.json. Nothing is run here."""

from __future__ import annotations

import json

from rail_extract import labels as L

ORDER = {"none": 0, "4bit": 1}


def reports(root=L.ROOT) -> list[dict]:
    found = [json.loads(p.read_text()) for p in (root / "results" / "benchmarks").glob("*.json")]
    return sorted(found, key=lambda r: (r["system"], ORDER[r["quant"]]))


def rows(root=L.ROOT) -> list[dict]:
    return [
        {"system": r["system"], "quant": r["quant"]} | c for r in reports(root) for c in r["cells"]
    ]


def quality(root=L.ROOT) -> list[dict]:
    """Validation F1 of the batch-size-1 outputs, with and without 4-bit."""
    return [
        {"system": r["system"], "quant": r["quant"], "f1": r["score"]["f1"]}
        for r in reports(root)
        if "score" in r
    ]


def format_row(r: dict) -> str:
    head = f"{r['system']:<3} {r['quant']:<5} {r['batch_size']:>3}"
    if r.get("out_of_memory"):
        return f"{head}  out of memory"
    return (
        f"{head}  {r['latency_p50_s']:>8.1f} {r['latency_p95_s']:>8.1f} "
        f"{r['passages_per_s']:>9.3f} {r['tokens_per_s']:>8.1f} {r['peak_gpu_gb']:>7.2f}"
    )


def main() -> None:
    print("sys quant batch  p50 s    p95 s   passages/s  tokens/s  peak GB")
    for r in rows():
        print(format_row(r))
    print("\nvalidation F1 of the batch-size-1 outputs")
    for q in quality():
        print(f"{q['system']:<3} {q['quant']:<5} {q['f1']:.3f}")


if __name__ == "__main__":
    main()
