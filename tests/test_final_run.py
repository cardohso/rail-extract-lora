import json
import shutil

import pytest

from rail_extract import final_run as F
from rail_extract import labels as L
from rail_extract.backends import MockBackend
from rail_extract.data import load_split

EMPTY = '{"requirements": []}'


def test_plan_lists_every_system_with_the_settings_it_had_on_validation():
    plan = F.plan()
    gpu = [s for g in F.gpu_groups(plan) for s in g["systems"]]
    assert sorted(gpu) == sorted(
        ["B1", "B2", "B3", "B1-4bit"]
        + [f"{t}-C2-s{n}{q}" for t in ("L1", "L2") for n in (1, 2, 3) for q in ("",)]
        + [f"L1-C2-s{n}-4bit" for n in (1, 2, 3)]
    )
    assert set(plan) == set(gpu) | {"R0", "A1"}
    assert plan["B1"]["quant"] is None  # plain fp16
    assert plan["B1-4bit"]["quant"] == "4bit" and plan["B1-4bit"]["prompt"] == plan["B1"]["prompt"]
    assert plan["B3"]["constrained"] and not plan["B1"]["constrained"]
    assert plan["B2"]["k"] > 0 and plan["B1"]["k"] == 0
    assert plan["L2-C2-s2"]["constrained"] and plan["L2-C2-s2"]["adapter"] == "C2-s2"
    assert plan["A1"]["model"] == "gemini-3.5-flash-lite" and plan["A1"]["k"] == 5
    for g in F.gpu_groups(plan):  # one loaded model per group, so its systems agree on it
        assert len({(plan[s]["adapter"], plan[s]["quant"]) for s in g["systems"]}) == 1


def test_frozen_label_files_still_match_their_recorded_hashes():
    F.check_data()  # raises if a test or held-out label file changed after the freeze


def test_a_changed_label_file_stops_the_run(tmp_path):
    for name in ("data/splits", "data/labels"):
        shutil.copytree(L.ROOT / name, tmp_path / name)
    F.check_data(tmp_path)
    path = tmp_path / "data/labels/test.jsonl"
    path.write_text(path.read_text() + "\n")
    with pytest.raises(SystemExit, match="test.jsonl"):
        F.check_data(tmp_path)


def rows():
    val = load_split("val")
    return {"test": val[:3], "heldout": val[3:5]}  # stand-ins: unit tests never open real test


def test_a_system_is_generated_once_for_every_split_and_never_overwritten(tmp_path):
    calls = []
    backend = MockBackend(lambda m: calls.append(1) or EMPTY)
    spec = F.plan()["B1"]
    assert F.generate("B1", spec, backend, rows(), tmp_path) is True
    assert len(calls) == 5
    for split, n in (("test", 3), ("heldout", 2)):
        assert len(L.read_jsonl(tmp_path / "predictions" / "B1" / f"{split}.jsonl")) == n
    meta = json.loads((tmp_path / "predictions" / "B1" / "test.meta.json").read_text())
    assert meta["split"] == "test" and meta["prompt"] == spec["prompt"] and meta["final"]
    assert F.generate("B1", spec, backend, rows(), tmp_path) is False  # already there: skipped
    assert len(calls) == 5


def test_scoring_needs_every_system_on_both_splits(tmp_path):
    assert F.missing(tmp_path, ["B1"]) == [("B1", "test"), ("B1", "heldout")]
    F.generate("B1", F.plan()["B1"], MockBackend(lambda m: EMPTY), rows(), tmp_path)
    assert F.missing(tmp_path, ["B1"]) == []


def fake_adapters(base):
    for n in (1, 2, 3):
        d = base / f"C2-s{n}"
        d.mkdir(parents=True)
        (d / "adapter_config.json").write_text("{}")
        (d / "adapter_model.safetensors").write_bytes(f"weights {n}".encode())
    return base


def test_freeze_records_hashes_and_stops_the_run_if_any_of_them_change(tmp_path, monkeypatch):
    monkeypatch.setattr(F, "FREEZE", str(tmp_path / "freeze.json"))
    adapters = fake_adapters(tmp_path / "adapters")
    freeze = F.write_freeze(adapters)
    assert (
        freeze["systems"]["L1-C2-s2"]["adapter_sha256"]
        and "adapter_sha256" not in (freeze["systems"]["B1"])
    )
    assert F.check_freeze(adapters) == freeze
    (adapters / "C2-s2" / "adapter_model.safetensors").write_bytes(b"retrained")
    with pytest.raises(SystemExit, match="C2-s2"):
        F.check_freeze(adapters)
    frozen = json.loads((tmp_path / "freeze.json").read_text())
    frozen["systems"]["B2"]["k"] = 3  # a system changed after the freeze
    (tmp_path / "freeze.json").write_text(json.dumps(frozen))
    with pytest.raises(SystemExit, match="validation settings"):
        F.check_freeze(None)


def test_gpu_run_uses_one_model_per_group_and_skips_finished_systems(tmp_path):
    systems = {k: v for k, v in F.plan().items() if k in ("B1", "B3", "B1-4bit")}
    loaded, plain_calls, constrained_calls = [], [], []

    def make(group):
        loaded.append((group["adapter"], group["quant"]))
        return (
            MockBackend(lambda m: plain_calls.append(1) or EMPTY),
            lambda: MockBackend(lambda m: constrained_calls.append(1) or EMPTY),
        )

    F.run_gpu(systems, None, make, rows_fn=rows, root=tmp_path)
    assert loaded == [(None, None), (None, "4bit")]  # B1 and B3 share one load
    assert len(plain_calls) == 10 and len(constrained_calls) == 5  # B1 and B1-4bit, and B3
    F.run_gpu(systems, None, make, rows_fn=lambda: pytest.fail("rows read"), root=tmp_path)
    assert len(loaded) == 2  # a second run loads nothing and generates nothing


def test_a_system_with_only_one_split_is_never_overwritten(tmp_path):
    F.generate("B1", F.plan()["B1"], MockBackend(lambda m: EMPTY), rows(), tmp_path)
    (tmp_path / "predictions" / "B1" / "heldout.jsonl").unlink()
    with pytest.raises(SystemExit, match="only one split"):
        F.generate("B1", F.plan()["B1"], MockBackend(lambda m: EMPTY), rows(), tmp_path)
