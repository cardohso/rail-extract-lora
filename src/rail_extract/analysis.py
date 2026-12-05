"""Statistics and the decision (PREREGISTRATION.md sections 7 to 9), from the saved scores only.

    uv run python -m rail_extract.analysis            # writes results/analysis.json, prints tables

Reads results/<system>.<split>.json (per-passage counts written by final_run --score) and the
section groups in data/splits/manifest.jsonl. Nothing is generated and no label file is opened.

- Paired percentile bootstrap, 10,000 resamples of passages, seed 20261108. Every comparison
  uses the same resampled passages.
- LoRA systems: per-passage TP, FP and FN (and the other per-passage measures) are averaged over
  seeds 1 to 3 before any metric is computed. The F1 of each seed is reported separately.
- Sensitivity: the same bootstrap over section groups. If the outcomes differ, the more
  conservative one is reported (C is more conservative than B, and B more than A).
- The held-out TSI is analysed the same way and is descriptive only."""

from __future__ import annotations

import argparse
import json
import random
import statistics
from dataclasses import dataclass
from pathlib import Path

from rail_extract import labels as L
from rail_extract.benchmark import percentile
from rail_extract.scoring import FIELDS

SEED = 20261108
RESAMPLES = 10_000
SPLITS = ("test", "heldout")
P_STAR = "B1"  # docs/SELECTION.md
L_STAR = "L1"  # docs/SELECTION.md
THRESHOLD = 0.10  # section 8
GUARDRAIL = 0.03  # section 8, point estimate of L* - P* in passage number-fidelity error
A1_MARGIN = -0.10  # section 9
SEEDED = {  # seed-averaged systems and their saved runs
    "L1": [f"L1-C2-s{s}" for s in (1, 2, 3)],
    "L2": [f"L2-C2-s{s}" for s in (1, 2, 3)],
    "L1-4bit": [f"L1-C2-s{s}-4bit" for s in (1, 2, 3)],
}
# Exploratory, not pre-registered. Passages that docs/LABELLING.md rule 6 should have dropped from
# sampling (a limit table with more than 8 rows) but that were kept and labelled empty. Found in
# the step-8 error analysis, after the A1 outputs on them had been seen; listed by a check of every
# gold-empty passage containing a table, not by system output.
RULE6 = {
    "test": ["tsi-loc-pas:Annex §Geometrical dimensions of wheelsets#1"],
    "heldout": [
        "tsi-inf:Annex §P cases (11)#1",
        "tsi-inf:Annex §P cases (59)#3",
        "tsi-inf:Annex §P cases (59)#5",
    ],
}
SYSTEMS = ("R0", "B1", "B2", "B3", "L1", "L2", "A1", "B1-4bit", "L1-4bit")
METRICS = ("f1", "exact_match", "fidelity_error", "false_extraction")
SYSTEM_METRICS = (*METRICS, "precision", "recall")  # per system only, not compared
SECONDARY = [
    ("L1", "A1"),
    ("B1", "A1"),
    ("L2", "L1"),
    ("B3", "B2"),
    *[(s, "R0") for s in ("B1", "B2", "B3", "L1", "L2", "A1")],
    ("L1-4bit", "L1"),  # quantised primary metric, secondary only (section 6)
    ("B1-4bit", "B1"),
]


@dataclass
class Scores:
    """Per-passage measures of one system, in passage order. Seed-averaged systems hold means."""

    ids: list[str]
    tp: list[float]
    fp: list[float]
    fn: list[float]
    fidelity: list[float]
    exact: list[float]
    empty: list[bool]
    extracted: list[float]


def f1(tp: float, fp: float, fn: float) -> float:
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def _read(run: str, split: str, root: Path) -> list[dict]:
    path = root / "results" / f"{run}.{split}.json"
    return sorted(json.loads(path.read_text())["passages"], key=lambda p: p["id"])


def _totals(p: dict) -> list[int]:
    return [sum(p["counts"][f][i] for f in FIELDS) for i in range(3)]


def load_system(system: str, split: str, root: Path = L.ROOT) -> Scores:
    runs = [_read(r, split, root) for r in SEEDED.get(system, [system])]
    ids = [p["id"] for p in runs[0]]
    if any([p["id"] for p in r] != ids for r in runs):
        raise ValueError(f"{system} seeds cover different passages on {split}")
    if any([p["n_gold"] for p in r] != [p["n_gold"] for p in runs[0]] for r in runs):
        raise ValueError(f"{system} seeds disagree on the gold answer on {split}")
    k = len(runs)

    def mean(get) -> list[float]:
        return [sum(get(r[i]) for r in runs) / k for i in range(len(ids))]

    return Scores(
        ids=ids,
        tp=mean(lambda p: _totals(p)[0]),
        fp=mean(lambda p: _totals(p)[1]),
        fn=mean(lambda p: _totals(p)[2]),
        fidelity=mean(lambda p: float(p["fidelity_error"])),
        exact=mean(lambda p: float(p["exact"])),
        empty=[p["n_gold"] == 0 for p in runs[0]],
        extracted=mean(lambda p: float(p["n_pred"] > 0)),
    )


def subset(s: Scores, keep: set[str]) -> Scores:
    idx = [i for i, pid in enumerate(s.ids) if pid in keep]
    return Scores(**{k: [getattr(s, k)[i] for i in idx] for k in Scores.__dataclass_fields__})


def seed_spread(
    system: str, split: str, root: Path = L.ROOT, exclude: frozenset[str] = frozenset()
) -> dict:
    seeds = []
    for run in SEEDED[system]:
        kept = [p for p in _read(run, split, root) if p["id"] not in exclude]
        seeds.append(f1(*(sum(col) for col in zip(*map(_totals, kept), strict=True))))
    return {"seeds": seeds, "mean": statistics.mean(seeds), "sd": statistics.stdev(seeds)}


def metric(s: Scores, name: str, idx: list[int]) -> float | None:
    if name == "f1":
        return f1(sum(s.tp[i] for i in idx), sum(s.fp[i] for i in idx), sum(s.fn[i] for i in idx))
    if name in ("precision", "recall"):
        tp = sum(s.tp[i] for i in idx)
        other = sum((s.fp if name == "precision" else s.fn)[i] for i in idx)
        return tp / (tp + other) if tp else 0.0
    if name == "exact_match":
        return sum(s.exact[i] for i in idx) / len(idx)
    if name == "fidelity_error":
        return sum(s.fidelity[i] for i in idx) / len(idx)
    if name == "false_extraction":
        empty = [i for i in idx if s.empty[i]]
        return sum(s.extracted[i] for i in empty) / len(empty) if empty else None
    raise ValueError(name)


def resample_indices(
    ids: list[str],
    groups: dict[str, str] | None = None,
    resamples: int = RESAMPLES,
    seed: int = SEED,
) -> list[list[int]]:
    """Resampled passage positions. With groups, whole section groups are drawn."""
    members: dict[str, list[int]] = {}
    for i, pid in enumerate(ids):
        members.setdefault(groups[pid] if groups else pid, []).append(i)
    blocks = list(members.values())
    rng = random.Random(seed)
    return [
        [i for _ in blocks for i in blocks[rng.randrange(len(blocks))]] for _ in range(resamples)
    ]


def paired(x: Scores, y: Scores) -> None:
    if x.ids != y.ids:
        raise ValueError("the two systems were scored on different passages")


def compare(
    x: Scores,
    y: Scores,
    name: str,
    groups: dict[str, str] | None = None,
    resamples: int = RESAMPLES,
    draws: list[list[int]] | None = None,
) -> dict:
    """x minus y: point estimate and 95% percentile interval."""
    paired(x, y)
    everything = list(range(len(x.ids)))
    estimate = metric(x, name, everything) - metric(y, name, everything)
    diffs = []
    for idx in draws or resample_indices(x.ids, groups, resamples):
        a, b = metric(x, name, idx), metric(y, name, idx)
        if a is not None and b is not None:
            diffs.append(a - b)
    return {"estimate": estimate, "low": percentile(diffs, 2.5), "high": percentile(diffs, 97.5)}


def interval(s: Scores, name: str, draws: list[list[int]]) -> dict:
    values = [v for v in (metric(s, name, idx) for idx in draws) if v is not None]
    return {
        "estimate": metric(s, name, list(range(len(s.ids)))),
        "low": percentile(values, 2.5),
        "high": percentile(values, 97.5),
    }


def outcome(primary: dict, fidelity_delta: float) -> str:
    """Section 8."""
    if primary["estimate"] >= THRESHOLD and primary["low"] > 0 and fidelity_delta <= GUARDRAIL:
        return "A"
    if primary["high"] < THRESHOLD:
        return "B"
    return "C"


def small_gain(primary: dict, result: str) -> bool:
    return result == "B" and primary["low"] > 0


def conservative(a: str, b: str) -> str:
    return max(a, b)  # A < B < C


def recommend(result: str, l_vs_a1_low: float, p_vs_a1_low: float) -> str:
    """Section 9."""
    if result == "A" and l_vs_a1_low > A1_MARGIN:
        return "fine-tuning"
    return "prompting: P*" if p_vs_a1_low > A1_MARGIN else "prompting: A1"


def load_groups(root: Path = L.ROOT) -> dict[str, str]:
    return {r["id"]: r["group"] for r in L.read_jsonl(root / "data/splits/manifest.jsonl")}


def analyse(
    split: str,
    root: Path = L.ROOT,
    resamples: int = RESAMPLES,
    exclude: frozenset[str] = frozenset(),
) -> dict:
    systems = {s: load_system(s, split, root) for s in SYSTEMS}
    if exclude:
        keep = set(systems[P_STAR].ids) - exclude
        systems = {name: subset(s, keep) for name, s in systems.items()}
    ids = systems[P_STAR].ids
    groups = load_groups(root)
    by_passage = resample_indices(ids, None, resamples)
    by_group = resample_indices(ids, groups, resamples)
    lstar, pstar, a1 = systems[L_STAR], systems[P_STAR], systems["A1"]
    out: dict = {
        "split": split,
        "excluded": sorted(exclude),
        "n": len(ids),
        "n_empty": sum(pstar.empty),
        "n_groups": len({groups[i] for i in ids}),
        "resamples": resamples,
        "seed": SEED,
        "systems": {
            name: {m: interval(s, m, by_passage) for m in SYSTEM_METRICS}
            for name, s in systems.items()
        },
        "seeds": {name: seed_spread(name, split, root, exclude) for name in SEEDED},
    }
    fidelity_delta = compare(lstar, pstar, "fidelity_error", draws=by_passage)["estimate"]
    decision = {}
    for label, draws in (("passages", by_passage), ("groups", by_group)):
        primary = compare(lstar, pstar, "f1", draws=draws)
        result = outcome(primary, fidelity_delta)
        l_a1 = compare(lstar, a1, "f1", draws=draws)
        p_a1 = compare(pstar, a1, "f1", draws=draws)
        decision[label] = {
            "primary": primary,
            "outcome": result,
            "small_gain": small_gain(primary, result),
            "L*-A1": l_a1,
            "P*-A1": p_a1,
            "recommendation": recommend(result, l_a1["low"], p_a1["low"]),
        }
    final = conservative(decision["passages"]["outcome"], decision["groups"]["outcome"])
    chosen = "passages" if decision["passages"]["outcome"] == final else "groups"
    out["decision"] = {
        "P*": P_STAR,
        "L*": L_STAR,
        "fidelity_delta": fidelity_delta,
        "guardrail_holds": fidelity_delta <= GUARDRAIL,
        **decision,
        "outcome": final,
        "outcome_from": chosen,
        "recommendation": decision[chosen]["recommendation"],
        "descriptive_only": split != "test",
    }
    out["secondary"] = {
        f"{x}-{y}": {m: compare(systems[x], systems[y], m, draws=by_passage) for m in METRICS}
        for x, y in SECONDARY
    }
    return out


def seed_check(split: str = "test", seeds=range(1, 11), root: Path = L.ROOT) -> dict:
    """Exploratory: the lower bounds that decide the recommendation, under other bootstrap seeds,
    to show how much of the margin is resampling noise."""
    s = {k: load_system(k, split, root) for k in (L_STAR, P_STAR, "A1")}
    groups = load_groups(root)
    out = {}
    for seed in seeds:
        for label, g in (("passages", None), ("groups", groups)):
            draws = resample_indices(s[L_STAR].ids, g, RESAMPLES, seed)
            out[f"{seed}-{label}"] = {
                "L*-P* low": compare(s[L_STAR], s[P_STAR], "f1", draws=draws)["low"],
                "L*-A1 low": compare(s[L_STAR], s["A1"], "f1", draws=draws)["low"],
                "P*-A1 low": compare(s[P_STAR], s["A1"], "f1", draws=draws)["low"],
            }
    return out


def _ci(d: dict, signed: bool = False) -> str:
    fmt = "{:+.3f}" if signed else "{:.3f}"
    return f"{fmt.format(d['estimate'])} [{fmt.format(d['low'])}, {fmt.format(d['high'])}]"


def format_split(r: dict) -> str:
    d = r["decision"]
    lines = [
        f"## {r['split']} (n={r['n']}, {r['n_empty']} empty, {r['n_groups']} section groups)"
        + (f", excluding {len(r['excluded'])} (exploratory)" if r["excluded"] else ""),
        "",
        "| System | F1 [95% CI] | Exact match | Fidelity error | False extraction |",
        "|---|---|---|---|---|",
    ]
    for name, m in r["systems"].items():
        lines.append(
            f"| {name} | {_ci(m['f1'])} | {m['exact_match']['estimate']:.3f} | "
            f"{m['fidelity_error']['estimate']:.3f} | {m['false_extraction']['estimate']:.3f} |"
        )
    lines += [
        "",
        "LoRA seeds (F1): "
        + "; ".join(
            f"{k} {', '.join(f'{v:.3f}' for v in s['seeds'])} "
            f"(mean {s['mean']:.3f}, SD {s['sd']:.3f})"
            for k, s in r["seeds"].items()
        ),
        "",
    ]
    tag = " (descriptive only)" if d["descriptive_only"] else ""
    lines.append(f"Primary{tag}: L* ({d['L*']}) - P* ({d['P*']}), field micro-F1")
    for label in ("passages", "groups"):
        x = d[label]
        lines.append(
            f"- resampling {label}: {_ci(x['primary'], True)} -> outcome {x['outcome']}"
            f"{' (a real but small gain)' if x['small_gain'] else ''}; "
            f"L*-A1 {_ci(x['L*-A1'], True)}; P*-A1 {_ci(x['P*-A1'], True)}; "
            f"-> {x['recommendation']}"
        )
    lines += [
        f"- guardrail: L* - P* passage fidelity error {d['fidelity_delta']:+.3f} "
        f"({'holds' if d['guardrail_holds'] else 'fails'}, limit +{GUARDRAIL})",
        f"- outcome {d['outcome']} (from {d['outcome_from']}), recommendation: "
        f"{d['recommendation']}",
        "",
        "| Comparison | F1 | Exact match | Fidelity error | False extraction |",
        "|---|---|---|---|---|",
    ]
    for name, m in r["secondary"].items():
        lines.append(f"| {name} | " + " | ".join(_ci(m[k], True) for k in METRICS) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--resamples", type=int, default=RESAMPLES)
    ap.add_argument(
        "--exclude-rule6",
        action="store_true",
        help="exploratory: leave out the passages in RULE6 (writes results/analysis_rule6.json)",
    )
    ap.add_argument(
        "--seed-check",
        action="store_true",
        help="exploratory: decisive lower bounds under bootstrap seeds 1-10",
    )
    a = ap.parse_args()
    if a.seed_check:
        out = seed_check()
        (L.ROOT / "results" / "analysis_seed_check.json").write_text(json.dumps(out, indent=1))
        for key in ("L*-P* low", "L*-A1 low", "P*-A1 low"):
            values = [v[key] for v in out.values()]
            print(f"{key}: min {min(values):+.3f}, max {max(values):+.3f} over {len(values)} runs")
        return
    results = {
        split: analyse(
            split,
            resamples=a.resamples,
            exclude=frozenset(RULE6[split]) if a.exclude_rule6 else frozenset(),
        )
        for split in SPLITS
    }
    name = "analysis_rule6.json" if a.exclude_rule6 else "analysis.json"
    (L.ROOT / "results" / name).write_text(json.dumps(results, indent=1))
    print("\n\n".join(format_split(results[s]) for s in SPLITS))


if __name__ == "__main__":
    main()
