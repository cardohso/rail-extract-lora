"""Where each system goes wrong, by passage category and by field, from the saved scores.

    uv run python -m rail_extract.error_analysis       # writes results/error_analysis.json

Every passage gets exactly one category. Seeded systems (L1, L2, L1-4bit) show the mean number of
passages per category over seeds 1 to 3. Field errors are FP and FN summed over passages (seed
means for seeded systems). Nothing is generated and no label file is opened."""

from __future__ import annotations

import json
from pathlib import Path

from rail_extract import labels as L
from rail_extract.analysis import SEEDED, SPLITS, SYSTEMS
from rail_extract.scoring import FIELDS

CATEGORIES = (
    "empty, correct",
    "empty, invalid output scored as correct",
    "empty, false extraction",
    "requirements, exact",
    "requirements, partly right",
    "requirements, nothing extracted",
    "requirements, invalid output",
)


def category(p: dict) -> str:
    if p["n_gold"] == 0:
        if not p["schema_valid"]:
            return "empty, invalid output scored as correct"
        return "empty, correct" if p["n_pred"] == 0 else "empty, false extraction"
    if not p["schema_valid"]:
        return "requirements, invalid output"
    if p["n_pred"] == 0:
        return "requirements, nothing extracted"
    return "requirements, exact" if p["exact"] else "requirements, partly right"


def table(runs: list[list[dict]]) -> dict:
    k = len(runs)
    cats = dict.fromkeys(CATEGORIES, 0.0)
    fields = {f: {"fp": 0.0, "fn": 0.0} for f in FIELDS}
    n_pred = 0.0
    for run in runs:
        for p in run:
            cats[category(p)] += 1 / k
            n_pred += p["n_pred"] / k
            for f in FIELDS:
                fields[f]["fp"] += p["counts"][f][1] / k
                fields[f]["fn"] += p["counts"][f][2] / k
    return {
        "categories": cats,
        "fields": fields,
        "n_gold": sum(p["n_gold"] for p in runs[0]),
        "n_pred": n_pred,
    }


def analyse(split: str, root: Path = L.ROOT) -> dict:
    out = {}
    for system in SYSTEMS:
        runs = [
            json.loads((root / "results" / f"{r}.{split}.json").read_text())["passages"]
            for r in SEEDED.get(system, [system])
        ]
        out[system] = table(runs)
    return out


def format_split(split: str, r: dict) -> str:
    short = ["correct", "invalid=ok", "false ext", "exact", "partly", "missed", "invalid"]
    lines = [
        f"## {split}: passages per category",
        "",
        "| System | " + " | ".join(short) + " | gold reqs | predicted reqs |",
        "|---|" + "---|" * (len(short) + 2),
    ]
    for name, t in r.items():
        cells = [f"{t['categories'][c]:.1f}".rstrip("0").rstrip(".") for c in CATEGORIES]
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {t['n_gold']} | {t['n_pred']:.1f} |")
    lines += ["", f"## {split}: field errors (FP / FN)", ""]
    lines.append("| System | " + " | ".join(FIELDS) + " |")
    lines.append("|---|" + "---|" * len(FIELDS))
    for name, t in r.items():
        lines.append(
            f"| {name} | "
            + " | ".join(f"{t['fields'][f]['fp']:.0f} / {t['fields'][f]['fn']:.0f}" for f in FIELDS)
            + " |"
        )
    return "\n".join(lines)


def main() -> None:
    results = {split: analyse(split) for split in SPLITS}
    (L.ROOT / "results" / "error_analysis.json").write_text(json.dumps(results, indent=1))
    print("\n\n".join(format_split(s, results[s]) for s in SPLITS))


if __name__ == "__main__":
    main()
