"""Cost arithmetic on made-up figures. No test label is read."""

import json

import pytest

from rail_extract import costs as C


def test_tokens_are_estimated_from_characters():
    assert C.tokens(4000) == 1000
    assert C.tokens(0) == 0


def test_shadow_cost_per_passage():
    api = C.api_cost(input_tokens=2000, output_tokens=400, passages=1)
    assert api == pytest.approx(2000 * C.API_INPUT_USD / 1e6 + 400 * C.API_OUTPUT_USD / 1e6)
    assert C.gpu_cost_per_passage(passages_per_s=0.25) == pytest.approx(C.GPU_USD_PER_HOUR / 900)


def test_break_even_needs_a_saving():
    assert C.break_even(fixed=2.0, api=0.0015, local=0.0005) == pytest.approx(2000)
    assert C.break_even(fixed=2.0, api=0.0005, local=0.0005) is None


def test_gpu_hours_add_training_generation_and_benchmark(tmp_path):
    (tmp_path / "results" / "training").mkdir(parents=True)
    (tmp_path / "results" / "benchmarks").mkdir()
    (tmp_path / "results" / "training" / "C1-s1.json").write_text('{"train_seconds": 3600}')
    bench = {"cells": [{"total_s": 1800}, {"batch_size": 16, "out_of_memory": True}]}
    (tmp_path / "results" / "benchmarks" / "L1-none.json").write_text(json.dumps(bench))
    for run, split, backend, seconds in (
        ("B1", "val", "hf:x", 1800),
        ("B1", "test", "hf:x", 3600),
        ("A1", "test", "gemini:y", 999),  # an API run uses no GPU
        ("bench-B1-none", "val", "hf:x", 0),
    ):
        d = tmp_path / "predictions" / run
        d.mkdir(parents=True, exist_ok=True)
        meta = {"backend": backend, "generation_seconds": seconds}
        (d / f"{split}.meta.json").write_text(json.dumps(meta))
    hours = C.gpu_hours(tmp_path)
    assert hours == {
        "training": 1.0,
        "validation": 0.5,
        "test_and_heldout": 1.0,
        "benchmark": 0.5,
        "total": 3.0,
    }
