"""The one run on the test and held-out splits (PREREGISTRATION.md section 5).

Order of use:

    1. uv run python -m rail_extract.final_run --freeze --adapter-root DIR  (any machine; commit)
    2. uv run python -m rail_extract.final_run --part gpu --adapter-root DIR  (GPU, Kaggle)
    3. uv run python -m rail_extract.final_run --part cpu                     (R0 and A1)
    4. uv run python -m rail_extract.final_run --score

Nothing is tuned here. Every system runs with the prompt, examples, decoding and adapter it had
on validation (read from its validation record), and `results/freeze.json` records them and the
hashes of the label files and adapters before anything is run. A run stops if any of those hashes
differ. A system that already has its predictions is skipped, never regenerated, so an interrupted
run can be continued and nothing can be run twice. Scoring reads only saved predictions.

Systems: R0, B1, B2, B3, L1 and L2 at seeds 1 to 3 (config C2), A1, and the 4-bit versions of B1
and L1 (the quantised primary metric is a secondary result)."""

from __future__ import annotations

import argparse
import datetime
import gc
import hashlib
import json
import shutil
import time
from collections.abc import Callable
from pathlib import Path

from rail_extract import labels as L
from rail_extract import prompts
from rail_extract.benchmark import adapter_info, find_adapter
from rail_extract.data import load_split
from rail_extract.evaluate import format_summary, score_rows
from rail_extract.predict import BASE_MODEL, BASE_REVISION, predict, save

SPLITS = ("test", "heldout")
SEEDS = (1, 2, 3)
CONFIG = "C2"
BATCH_SIZE = 4
DATA_FILES = ("data/labels/test.jsonl", "data/labels/heldout.jsonl")
CODE_FILES = (
    "src/rail_extract/prompts.py",
    "src/rail_extract/schema.py",
    "src/rail_extract/scoring.py",
    "src/rail_extract/backends.py",
    "src/rail_extract/regex_baseline.py",
)
FREEZE = "results/freeze.json"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def plan(root: Path = L.ROOT) -> dict[str, dict]:
    """Every system and the settings it had on validation, read from its validation record."""

    def from_val(source: str) -> dict:
        meta = json.loads((root / "predictions" / source / "val.meta.json").read_text())
        return {
            "prompt": meta["prompt"],
            "k": meta["k"],
            "constrained": meta["constrained"],
            "adapter": None,
            "quant": None,
            "val_record": source,
        }

    systems: dict[str, dict] = {"R0": {"backend": "regex"}}
    for name in ("B1", "B2", "B3"):
        systems[name] = from_val(name)
    systems["B1-4bit"] = systems["B1"] | {"quant": "4bit"}
    for seed in SEEDS:
        tag = f"{CONFIG}-s{seed}"
        for kind in ("L1", "L2"):
            systems[f"{kind}-{tag}"] = from_val(f"{kind}-{tag}") | {"adapter": tag}
        systems[f"L1-{tag}-4bit"] = systems[f"L1-{tag}"] | {"quant": "4bit"}
    systems["A1"] = from_val("A1") | {"model": "gemini-3.5-flash-lite"}
    return systems


def gpu_groups(systems: dict[str, dict]) -> list[dict]:
    """Systems that share one loaded model (same adapter and quantisation), in a fixed order."""
    groups: dict[tuple, list[str]] = {}
    for name, s in systems.items():
        if name in ("R0", "A1"):
            continue
        groups.setdefault((s["adapter"], s["quant"]), []).append(name)
    return [
        {"adapter": a, "quant": q, "systems": names}
        for (a, q), names in sorted(groups.items(), key=lambda kv: (kv[0][1] or "", kv[0][0] or ""))
    ]


def check_data(root: Path = L.ROOT) -> None:
    """Stop if a test or held-out label file differs from the hashes frozen with the splits."""
    frozen = {}
    for line in (root / "data/splits/FROZEN.sha256").read_text().splitlines():
        digest, name = line.split()
        frozen[name] = digest
    for rel in DATA_FILES:
        name = Path(rel).name
        if _sha(root / rel) != frozen[name]:
            raise SystemExit(
                f"{name} differs from data/splits/FROZEN.sha256: the test is not frozen"
            )


def write_freeze(adapter_root: Path, root: Path = L.ROOT) -> dict:
    check_data(root)
    systems = plan(root)
    shots = prompts.select_examples(load_split("train", root=root))
    for name, s in systems.items():
        if name == "R0":
            continue
        s["prompt_hash"] = prompts.prompt_hash(s["prompt"], shots[: s["k"]] or None)
        if s["adapter"]:
            s["adapter_sha256"] = adapter_info(find_adapter(adapter_root, s["adapter"]))[
                "adapter_sha256"
            ]
    freeze = {
        "date": datetime.date.today().isoformat(),
        "base_model": BASE_MODEL,
        "base_revision": BASE_REVISION,
        "data_sha256": {rel: _sha(root / rel) for rel in DATA_FILES},
        "code_sha256": {rel: _sha(root / rel) for rel in CODE_FILES},
        "systems": systems,
    }
    (root / FREEZE).write_text(json.dumps(freeze, indent=1, ensure_ascii=False))
    return freeze


def check_freeze(adapter_root: Path | None, root: Path = L.ROOT) -> dict:
    """Stop if anything that was frozen has changed. A changed code file is only a warning, since
    a bug unrelated to any one system may be fixed (section 5); it must then be reported."""
    path = root / FREEZE
    if not path.exists():
        raise SystemExit(f"{FREEZE} is missing: freeze and commit before running")
    freeze = json.loads(path.read_text())
    check_data(root)
    if freeze["systems"] != _with_hashes(freeze["systems"], plan(root)):
        raise SystemExit("a system's validation settings differ from the freeze")
    shots = prompts.select_examples(load_split("train", root=root))
    for name, s in freeze["systems"].items():
        if name == "R0":
            continue
        if prompts.prompt_hash(s["prompt"], shots[: s["k"]] or None) != s["prompt_hash"]:
            raise SystemExit(f"the prompt of {name} differs from the freeze")
        if s["adapter"] and adapter_root:
            found = adapter_info(find_adapter(adapter_root, s["adapter"]))["adapter_sha256"]
            if found != s["adapter_sha256"]:
                raise SystemExit(f"adapter {s['adapter']} differs from the freeze")
    for rel, digest in freeze["code_sha256"].items():
        if _sha(root / rel) != digest:
            print(f"WARNING: {rel} changed since the freeze; report it as a deviation")
    return freeze


def _with_hashes(frozen: dict, current: dict) -> dict:
    """The current plan with the frozen hash fields copied in, for comparing the settings."""
    extra = ("prompt_hash", "adapter_sha256")
    return {
        name: current[name] | {k: s[k] for k in extra if k in s} if name in current else s
        for name, s in frozen.items()
    }


def _done(root: Path, system: str, split: str) -> bool:
    return (root / "predictions" / system / f"{split}.jsonl").exists()


def missing(root: Path, systems: list[str]) -> list[tuple[str, str]]:
    return [(s, sp) for s in systems for sp in SPLITS if not _done(root, s, sp)]


def generate(
    system: str,
    spec: dict,
    backend,
    rows: dict[str, list[dict]],
    root: Path = L.ROOT,
) -> bool:
    """Run one system on both splits and save. False if it was already done (nothing is run)."""
    todo = missing(root, [system])
    if not todo:
        return False
    if len(todo) < len(SPLITS):
        raise SystemExit(f"{system} has predictions for only one split; not overwriting")
    shots = []
    if spec.get("k"):
        shots = prompts.select_examples(load_split("train", root=root))[: spec["k"]]
    for split in SPLITS:
        t0 = time.monotonic()
        records = predict(system, rows[split], backend, spec.get("prompt", "v1"), shots or None)
        meta = {
            "system": system,
            "split": split,
            "final": True,
            "n": len(records),
            "backend": getattr(backend, "name", "regex"),
            "prompt": spec.get("prompt"),
            "prompt_hash": prompts.prompt_hash(spec["prompt"], shots or None)
            if spec.get("prompt")
            else None,
            "k": spec.get("k", 0),
            "example_ids": [e["id"] for e in shots],
            "constrained": spec.get("constrained", False),
            "quant": spec.get("quant"),
            "adapter": spec.get("adapter"),
            "thinking": "API default" if "model" in spec else False,
            "precision": None if "model" in spec or not spec.get("prompt") else "fp16",
            "generation_seconds": round(time.monotonic() - t0, 1),
            "date": datetime.date.today().isoformat(),
        }
        save(system, split, records, meta, root)
    return True


def final_rows() -> dict[str, list[dict]]:
    return {split: load_split(split, final=True) for split in SPLITS}


def run_gpu(
    systems: dict[str, dict],
    adapter_root: Path | None,
    make_backends: Callable[[dict], tuple],
    rows_fn: Callable[[], dict] = final_rows,
    root: Path = L.ROOT,
    after_each: Callable[[], None] = lambda: None,
) -> None:
    rows = None
    for group in gpu_groups(systems):
        todo = [s for s in group["systems"] if missing(root, [s])]
        if not todo:
            print(f"skip {group['systems']}: already done", flush=True)
            continue
        rows = rows or rows_fn()
        plain, make_constrained = make_backends(group)
        for name in todo:
            backend = make_constrained() if systems[name]["constrained"] else plain
            generate(name, systems[name], backend, rows, root)
            print(f"{name}: done", flush=True)
            after_each()
        del plain
        gc.collect()
        try:
            import torch

            torch.cuda.empty_cache()
        except ImportError:
            pass


def hf_backends(adapter_root: Path | None) -> Callable[[dict], tuple]:
    from rail_extract.backends import HFBackend

    def make(group: dict) -> tuple:
        adapter = find_adapter(adapter_root, group["adapter"]) if group["adapter"] else None
        plain = HFBackend(
            BASE_MODEL,
            BASE_REVISION,
            batch_size=BATCH_SIZE,
            adapter=str(adapter) if adapter else None,
            quant=group["quant"],
        )
        return plain, lambda: HFBackend.from_loaded(
            plain.model, plain.tok, plain.name, constrained=True, batch_size=BATCH_SIZE
        )

    return make


def run_cpu(systems: dict[str, dict], root: Path = L.ROOT, backend=None) -> None:
    rows = final_rows()
    if missing(root, ["R0"]):
        generate("R0", {}, None, rows, root)
        print("R0: done", flush=True)
    if missing(root, ["A1"]):
        from rail_extract.backends import GeminiBackend

        generate("A1", systems["A1"], backend or GeminiBackend(systems["A1"]["model"]), rows, root)
        print("A1: done", flush=True)


def score_all(freeze: dict, root: Path = L.ROOT) -> None:
    names = list(freeze["systems"])
    gaps = missing(root, names)
    if gaps:
        raise SystemExit(f"no predictions yet for {gaps[:4]} (and {max(len(gaps) - 4, 0)} more)")
    rows = final_rows()
    for system in names:
        for split in SPLITS:
            preds = {
                r["id"]: r for r in L.read_jsonl(root / "predictions" / system / f"{split}.jsonl")
            }
            result = score_rows(system, split, rows[split], preds)
            out = root / "results" / f"{system}.{split}.json"
            out.write_text(json.dumps(result, indent=1, ensure_ascii=False))
            print(format_summary(result), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--part", choices=["gpu", "cpu"])
    mode.add_argument("--score", action="store_true")
    ap.add_argument("--adapter-root", type=Path)
    ap.add_argument("--copy-to", type=Path, help="mirror predictions here after every system")
    a = ap.parse_args()

    if a.freeze:
        if not a.adapter_root:
            raise SystemExit("--freeze needs --adapter-root to record the adapter hashes")
        freeze = write_freeze(a.adapter_root)
        print(f"wrote {FREEZE}: {len(freeze['systems'])} systems")
        return
    freeze = check_freeze(a.adapter_root)
    if a.score:
        score_all(freeze)
    elif a.part == "gpu":
        if not a.adapter_root:
            raise SystemExit("--part gpu needs --adapter-root")

        def mirror() -> None:
            if a.copy_to:
                shutil.copytree(
                    L.ROOT / "predictions", a.copy_to / "predictions", dirs_exist_ok=True
                )

        run_gpu(freeze["systems"], a.adapter_root, hf_backends(a.adapter_root), after_each=mirror)
    else:
        run_cpu(freeze["systems"])


if __name__ == "__main__":
    main()
