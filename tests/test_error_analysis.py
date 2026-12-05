"""Error categories on made-up passages. No test label is read."""

import pytest

from rail_extract import error_analysis as E


def p(n_gold, n_pred, fp=0, fn=0, valid=True, exact=None):
    counts = {f: [0, 0, 0] for f in ("parameter", "comparator", "value", "unit", "conditions")}
    counts["value"] = [0, fp, fn]
    return {
        "id": "x",
        "n_gold": n_gold,
        "n_pred": n_pred,
        "schema_valid": valid,
        "exact": (fp == 0 and fn == 0) if exact is None else exact,
        "counts": counts,
    }


def test_each_passage_gets_one_category():
    assert E.category(p(0, 0)) == "empty, correct"
    assert E.category(p(0, 0, valid=False)) == "empty, invalid output scored as correct"
    assert E.category(p(0, 2, fp=2)) == "empty, false extraction"
    assert E.category(p(2, 0, valid=False, fn=2)) == "requirements, invalid output"
    assert E.category(p(2, 0, fn=2)) == "requirements, nothing extracted"
    assert E.category(p(2, 2)) == "requirements, exact"
    assert E.category(p(2, 3, fp=1)) == "requirements, partly right"


def test_table_averages_seeds():
    runs = [[p(0, 0), p(2, 2)], [p(0, 0, valid=False), p(2, 2)]]
    t = E.table(runs)
    assert t["categories"]["empty, correct"] == pytest.approx(0.5)
    assert t["categories"]["empty, invalid output scored as correct"] == pytest.approx(0.5)
    assert t["categories"]["requirements, exact"] == pytest.approx(1.0)
    assert t["n_gold"] == 2 and t["n_pred"] == pytest.approx(2.0)
