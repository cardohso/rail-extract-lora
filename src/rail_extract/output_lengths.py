"""Why p95 latency is high: tokens per validation output, batch waste, and what a lower token limit
or an earlier stop would change. Follow-up after the study; see docs/SERVING.md.

    uv run --frozen --group train python -m rail_extract.output_lengths

Reads saved validation outputs and benchmark records. No model is run, so no GPU is needed, but the
tokeniser is (it downloads a few MB the first time). Writes results/serving/output_lengths.json.

Decoding was greedy, so a lower limit only cuts an output short: it changes no earlier token. That
is why limits can be tested on saved text. Token counts come from re-tokenising that text, plus one
for the end token."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from rail_extract import labels as L
from rail_extract import scoring as S
from rail_extract.benchmark import percentile
from rail_extract.data import load_split
from rail_extract.evaluate import read_predictions, score_rows
from rail_extract.predict import BASE_MODEL, BASE_REVISION

LIMIT = 2048
CAPS = (256, 512, 768, 1024, 1536)
SEEDS = ("L1-C2-s1", "L1-C2-s2", "L1-C2-s3")
BENCH = ("B1-none", "B1-4bit", "L1-none", "L1-4bit")


def truncate(raw: str, cap: int, encode: Callable, decode: Callable) -> str:
    ids = encode(raw)
    return raw if len(ids) <= cap else decode(ids[:cap])


def first_json(raw: str) -> str:
    """The output as it would be if generation stopped when the first JSON value closed."""
    start = len(raw) - len(raw.lstrip())
    try:
        _, end = json.JSONDecoder().raw_decode(raw, start)
    except ValueError:
        return raw
    return raw[:end]


def length_summary(counts: list[int]) -> dict:
    return {
        "p50": percentile(counts, 50),
        "p90": percentile(counts, 90),
        "p95": percentile(counts, 95),
        "max": max(counts),
        "total": sum(counts),
        "at_limit": sum(c >= LIMIT for c in counts),
    }


def batch_use(counts: list[int], batch_size: int, total_s: float) -> dict:
    """A batch runs until its longest output ends; the other slots wait."""
    batches = [counts[i : i + batch_size] for i in range(0, len(counts), batch_size)]
    steps = sum(max(b) for b in batches)
    return {
        "batch_size": batch_size,
        "steps": steps,
        "slots_used": sum(counts) / sum(max(b) * len(b) for b in batches),
        "seconds_per_step": total_s / steps,
    }


def rescore(name: str, rows: list[dict], raws: dict[str, str]) -> dict:
    preds = {pid: S.make_prediction(pid, name, raw) for pid, raw in raws.items()}
    s = score_rows(name, "val", rows, preds)["summary"]
    return {"f1": s["f1"], "schema_valid": s["schema_valid"]}


def analyse(encode: Callable, decode: Callable, root: Path = L.ROOT) -> dict:
    rows = load_split("val", root=root)
    gold = {r["id"]: len(r["gold"]) for r in rows}

    def outputs(system: str) -> dict[str, str]:
        preds = read_predictions(system, "val", root)
        return {r["id"]: preds[r["id"]]["raw"] for r in rows}

    def count(raw: str) -> int:
        return len(encode(raw)) + 1

    report: dict = {"split": "val", "limit": LIMIT, "lengths": {}, "batches": {}, "settings": {}}
    for system in [f"bench-{b}" for b in BENCH] + list(SEEDS):
        raws = outputs(system)
        counts = {pid: count(raw) for pid, raw in raws.items()}
        preds = read_predictions(system, "val", root)
        longest = sorted(counts, key=counts.get, reverse=True)[:3]
        report["lengths"][system] = length_summary(list(counts.values())) | {
            "longest": [
                {
                    "id": pid,
                    "tokens": counts[pid],
                    "predicted": len(preds[pid]["requirements"]),
                    "gold": gold[pid],
                    "schema_valid": preds[pid]["schema_valid"],
                }
                for pid in longest
            ]
        }
    for b in BENCH:
        counts = [count(raw) for raw in outputs(f"bench-{b}").values()]
        bench = json.loads((root / "results" / "benchmarks" / f"{b}.json").read_text())
        # outputs were saved for batch size 1 only; other sizes are assumed to have those lengths
        report["batches"][b] = [
            batch_use(counts, c["batch_size"], c["total_s"])
            | {"same_total_tokens": c["new_tokens"] == sum(counts)}
            for c in bench["cells"]
            if "total_s" in c
        ]
    for system in SEEDS:
        raws = outputs(system)
        base = sum(map(count, raws.values()))
        variants = {"as run": raws}
        for cap in CAPS:
            variants[f"limit {cap}"] = {
                p: truncate(r, cap, encode, decode) for p, r in raws.items()
            }
        variants["stop at first JSON"] = {p: first_json(r) for p, r in raws.items()}
        report["settings"][system] = {
            name: rescore(system, rows, v)
            | {
                "outputs_changed": sum(v[p] != raws[p] for p in raws),
                "tokens_saved": base - sum(map(count, v.values())),
            }
            for name, v in variants.items()
        }
    return report


def format_report(r: dict) -> str:
    lines = [
        "| Validation output | p50 | p90 | p95 | Max | Total | At limit |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, s in r["lengths"].items():
        lines.append(
            f"| {name} | {s['p50']:.0f} | {s['p90']:.0f} | {s['p95']:.0f} | {s['max']} | "
            f"{s['total']} | {s['at_limit']} |"
        )
    lines += ["", "| System | Batch | Steps | Slots used | s/step |", "|---|---|---|---|---|"]
    for name, cells in r["batches"].items():
        for c in cells:
            note = "" if c["same_total_tokens"] else " (lengths approximate)"
            lines.append(
                f"| {name} | {c['batch_size']}{note} | {c['steps']} | {c['slots_used']:.0%} | "
                f"{c['seconds_per_step']:.3f} |"
            )
    lines += [
        "",
        "| Run | Setting | F1 | Outputs changed | Tokens saved |",
        "|---|---|---|---|---|",
    ]
    for name, settings in r["settings"].items():
        for setting, s in settings.items():
            lines.append(
                f"| {name} | {setting} | {s['f1']:.3f} | {s['outputs_changed']} | "
                f"{s['tokens_saved']} |"
            )
    return "\n".join(lines)


def main() -> None:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION)
    report = analyse(lambda t: tok.encode(t, add_special_tokens=False), tok.decode)
    out = L.ROOT / "results" / "serving" / "output_lengths.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(format_report(report))


if __name__ == "__main__":
    main()
