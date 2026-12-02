import json

from rail_extract import bench_table as T


def write(root, system, quant, cells, f1=0.5):
    d = root / "results" / "benchmarks"
    d.mkdir(parents=True, exist_ok=True)
    report = {"system": system, "quant": quant, "cells": cells, "score": {"f1": f1}}
    (d / f"{system}-{quant}.json").write_text(json.dumps(report))


def cell(size, **kw):
    base = {
        "batch_size": size,
        "latency_p50_s": 1.0,
        "latency_p95_s": 2.0,
        "passages_per_s": 0.5,
        "tokens_per_s": 10.0,
        "peak_gpu_gb": 7.5,
    }
    return base | kw


def test_one_row_per_system_quant_and_batch_size_in_a_fixed_order(tmp_path):
    write(tmp_path, "L1", "4bit", [cell(1), cell(4)])
    write(tmp_path, "B1", "none", [cell(1)])
    rows = T.rows(tmp_path)
    assert [(r["system"], r["quant"], r["batch_size"]) for r in rows] == [
        ("B1", "none", 1),
        ("L1", "4bit", 1),
        ("L1", "4bit", 4),
    ]


def test_out_of_memory_cells_are_shown_as_such(tmp_path):
    write(tmp_path, "L1", "none", [cell(1), {"batch_size": 16, "out_of_memory": True}])
    last = T.rows(tmp_path)[-1]
    assert last["out_of_memory"] and "out of memory" in T.format_row(last)


def test_quality_table_has_one_row_per_system_and_quant(tmp_path):
    write(tmp_path, "L1", "none", [cell(1)], f1=0.64)
    write(tmp_path, "L1", "4bit", [cell(1)], f1=0.55)
    quality = T.quality(tmp_path)
    assert [(q["system"], q["quant"], q["f1"]) for q in quality] == [
        ("L1", "none", 0.64),
        ("L1", "4bit", 0.55),
    ]
