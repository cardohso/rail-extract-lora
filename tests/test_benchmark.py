import json

import pytest

from rail_extract import benchmark as B
from rail_extract import labels as L
from rail_extract.backends import count_new_tokens
from rail_extract.data import load_split

EMPTY = '{"requirements": []}'


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class FakeBackend:
    """Each batch takes as many seconds as it has prompts, plus one."""

    name = "fake"

    def __init__(self, clock, fail_at=None):
        self.clock, self.fail_at, self.calls = clock, fail_at, []

    def render(self, messages):
        return messages[-1]["content"]

    def generate_batch(self, prompts):
        self.calls.append(len(prompts))
        if self.fail_at and len(prompts) >= self.fail_at:
            raise type("OutOfMemoryError", (RuntimeError,), {})("out of memory")
        self.clock.now += len(prompts) + 1
        return [EMPTY] * len(prompts), [10] * len(prompts)


def test_percentile_interpolates_between_ranks():
    assert B.percentile([4.0, 1.0, 3.0, 2.0], 50) == 2.5
    assert B.percentile([1.0, 2.0, 3.0, 4.0, 5.0], 95) == pytest.approx(4.8)
    assert B.percentile([7.0], 95) == 7.0


def test_new_tokens_stop_at_the_first_end_token():
    assert count_new_tokens([5, 6, 2, 0, 0], {2}) == 3  # the end token was generated
    assert count_new_tokens([5, 6, 7], {2}) == 3  # cut off by the length limit


def test_measure_charges_each_passage_its_batch_time_and_skips_the_warmup():
    clock = FakeClock()
    backend = FakeBackend(clock)
    cell, texts = B.measure(backend, list("abcde"), 2, clock=clock)
    assert backend.calls == [2, 2, 2, 1]  # one untimed warm-up, then the batches in order
    # passage latencies are 3, 3, 3, 3, 2 seconds; the batches take 8 seconds in all
    assert cell["n_batches"] == 3 and cell["n_passages"] == 5
    assert cell["latency_p50_s"] == 3.0
    assert cell["total_s"] == 8.0
    assert cell["passages_per_s"] == pytest.approx(5 / 8)
    assert cell["new_tokens"] == 50 and cell["tokens_per_s"] == pytest.approx(50 / 8)
    assert texts == [EMPTY] * 5


def test_run_system_saves_every_batch_size_and_scores_batch_size_one(tmp_path):
    clock = FakeClock()
    rows = load_split("val")[:5]
    report = B.run_system(
        "L1", "none", FakeBackend(clock), rows, tmp_path, (1, 4), clock=clock, info={"gpu": "x"}
    )
    saved = json.loads((tmp_path / "results" / "benchmarks" / "L1-none.json").read_text())
    assert saved == json.loads(json.dumps(report))
    assert [c["batch_size"] for c in saved["cells"]] == [1, 4]
    assert saved["scored_batch_size"] == 1 and 0 <= saved["score"]["f1"] <= 1
    assert saved["gpu"] == "x" and saved["split"] == "val"
    preds = L.read_jsonl(tmp_path / "predictions" / "bench-L1-none" / "val.jsonl")
    assert [p["id"] for p in preds] == [r["id"] for r in rows]


def test_out_of_memory_is_recorded_and_earlier_cells_are_kept(tmp_path):
    clock = FakeClock()
    report = B.run_system(
        "L1",
        "4bit",
        FakeBackend(clock, fail_at=4),
        load_split("val")[:5],
        tmp_path,
        (1, 4),
        clock=clock,
    )
    assert report["cells"][0]["n_passages"] == 5
    assert report["cells"][1] == {"batch_size": 4, "out_of_memory": True}


def test_other_errors_are_not_swallowed(tmp_path):
    class Broken(FakeBackend):
        def generate_batch(self, prompts):
            raise ValueError("bug")

    with pytest.raises(ValueError):
        B.run_system(
            "L1",
            "none",
            Broken(FakeClock()),
            load_split("val")[:2],
            tmp_path,
            (1,),
            clock=FakeClock(),
        )


def test_specs_match_what_was_run_on_validation():
    assert B.system_spec("B1") == {"prompt": "v4", "k": 0, "constrained": False, "adapter": False}
    assert B.system_spec("B3") == {"prompt": "v4", "k": 0, "constrained": True, "adapter": False}
    assert B.system_spec("L1") == {"prompt": "v1", "k": 0, "constrained": False, "adapter": True}
    assert B.system_spec("L2") == {"prompt": "v1", "k": 0, "constrained": True, "adapter": True}


def test_find_adapter_needs_exactly_one_match(tmp_path):
    with pytest.raises(SystemExit):
        B.find_adapter(tmp_path, "C2-s1")
    for run in ("C2-s1", "C2-s2"):
        d = tmp_path / "ds" / run / "adapter"
        d.mkdir(parents=True)
        (d / "adapter_config.json").write_text("{}")
        (d / "adapter_model.safetensors").write_bytes(b"weights-" + run.encode())
    found = B.find_adapter(tmp_path, "C2-s1")
    assert found == tmp_path / "ds" / "C2-s1" / "adapter"
    info = B.adapter_info(found)
    assert info["adapter_bytes"] == 2 + 13 and len(info["adapter_sha256"]) == 64
    other = tmp_path / "again" / "C2-s1" / "adapter"
    other.mkdir(parents=True)
    (other / "adapter_config.json").write_text("{}")
    with pytest.raises(SystemExit):
        B.find_adapter(tmp_path, "C2-s1")
