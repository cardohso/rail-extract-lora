"""The analysis plan (PREREGISTRATION.md sections 7 to 9) on made-up passages.

No test label is read."""

import json
import statistics

import pytest

from rail_extract import analysis as A


def passage(pid, tp, fp, fn, fid=False, exact=None, n_gold=None, n_pred=None):
    counts = {f: [0, 0, 0] for f in ("parameter", "comparator", "value", "unit", "conditions")}
    counts["parameter"] = [tp, fp, fn]
    return {
        "id": pid,
        "counts": counts,
        "fidelity_error": fid,
        "exact": (fp == 0 and fn == 0) if exact is None else exact,
        "n_gold": (tp + fn) if n_gold is None else n_gold,
        "n_pred": (tp + fp) if n_pred is None else n_pred,
    }


def write_result(root, system, split, passages):
    d = root / "results"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{system}.{split}.json").write_text(
        json.dumps({"system": system, "split": split, "passages": passages})
    )


def test_f1_from_pooled_counts():
    assert A.f1(2, 1, 1) == pytest.approx(4 / 6)
    assert A.f1(0, 0, 0) == 0.0


def test_lora_seeds_are_averaged_per_passage_before_f1(tmp_path):
    write_result(tmp_path, "L1-C2-s1", "test", [passage("a", 2, 0, 0), passage("b", 0, 2, 0)])
    write_result(tmp_path, "L1-C2-s2", "test", [passage("a", 0, 0, 2), passage("b", 0, 0, 0)])
    write_result(tmp_path, "L1-C2-s3", "test", [passage("a", 1, 0, 1), passage("b", 0, 1, 0)])
    s = A.load_system("L1", "test", tmp_path)
    assert s.ids == ["a", "b"]
    assert s.tp == [1.0, 0.0] and s.fp == [0.0, 1.0] and s.fn == [1.0, 0.0]
    assert s.exact == pytest.approx([1 / 3, 1 / 3])
    spread = A.seed_spread("L1", "test", tmp_path)
    assert spread["seeds"] == pytest.approx([2 / 3, 0.0, 0.5])
    assert spread["mean"] == pytest.approx(7 / 18)
    assert spread["sd"] == pytest.approx(statistics.stdev([2 / 3, 0.0, 0.5]))


def test_systems_must_cover_the_same_passages(tmp_path):
    write_result(tmp_path, "B1", "test", [passage("a", 1, 0, 0)])
    write_result(tmp_path, "R0", "test", [passage("b", 1, 0, 0)])
    with pytest.raises(ValueError):
        A.paired(A.load_system("B1", "test", tmp_path), A.load_system("R0", "test", tmp_path))


def test_bootstrap_of_a_system_against_itself_is_exactly_zero(tmp_path):
    write_result(tmp_path, "B1", "test", [passage(str(i), i % 3, i % 2, 1) for i in range(20)])
    s = A.load_system("B1", "test", tmp_path)
    out = A.compare(s, s, "f1", resamples=200)
    assert out == {"estimate": 0.0, "low": 0.0, "high": 0.0}


def test_bootstrap_is_reproducible_and_brackets_the_estimate(tmp_path):
    write_result(tmp_path, "X", "test", [passage(str(i), 2, i % 2, 0) for i in range(30)])
    write_result(tmp_path, "Y", "test", [passage(str(i), 1, 1, 1) for i in range(30)])
    x, y = A.load_system("X", "test", tmp_path), A.load_system("Y", "test", tmp_path)
    one = A.compare(x, y, "f1", resamples=500)
    assert one == A.compare(x, y, "f1", resamples=500)
    assert one["low"] <= one["estimate"] <= one["high"]
    assert one["estimate"] == pytest.approx(A.f1(60, 15, 0) - A.f1(30, 30, 30))


def test_group_bootstrap_keeps_a_group_together():
    # Two groups: resampling whole groups can only give totals made of whole groups.
    ids = ["a", "b", "c"]
    groups = {"a": "g1", "b": "g1", "c": "g2"}
    draws = A.resample_indices(ids, groups, resamples=50)
    for draw in draws:
        assert sorted(draw).count(0) == sorted(draw).count(1)  # a and b always travel together


def test_metrics_other_than_f1():
    s = A.Scores(
        ids=["a", "b", "c", "d"],
        tp=[1, 0, 0, 0],
        fp=[0, 1, 0, 0],
        fn=[0, 0, 0, 0],
        fidelity=[1.0, 0.0, 0.0, 0.0],
        exact=[1.0, 0.0, 1.0, 1.0],
        empty=[False, True, True, True],
        extracted=[1.0, 1.0, 0.0, 0.0],
    )
    idx = [0, 1, 2, 3]
    assert A.metric(s, "fidelity_error", idx) == 0.25
    assert A.metric(s, "exact_match", idx) == 0.75
    assert A.metric(s, "false_extraction", idx) == pytest.approx(1 / 3)
    assert A.metric(s, "false_extraction", [0, 0]) is None  # no empty passage drawn


@pytest.mark.parametrize(
    ("delta", "low", "high", "fidelity", "outcome"),
    [
        (0.15, 0.02, 0.30, 0.0, "A"),
        (0.15, 0.02, 0.30, 0.04, "C"),  # guardrail fails
        (0.15, -0.01, 0.30, 0.0, "C"),  # lower bound not above zero
        (0.03, -0.05, 0.09, 0.0, "B"),
        (0.05, 0.01, 0.099, 0.0, "B"),  # a real but small gain
        (0.08, -0.02, 0.20, 0.0, "C"),
    ],
)
def test_outcome_rule(delta, low, high, fidelity, outcome):
    primary = {"estimate": delta, "low": low, "high": high}
    assert A.outcome(primary, fidelity) == outcome


def test_real_but_small_gain_is_flagged():
    assert A.small_gain({"estimate": 0.05, "low": 0.01, "high": 0.09}, "B")
    assert not A.small_gain({"estimate": 0.05, "low": -0.01, "high": 0.09}, "B")


@pytest.mark.parametrize(
    ("outcome", "l_vs_a1_low", "p_vs_a1_low", "expected"),
    [
        ("A", -0.05, -0.30, "fine-tuning"),
        ("A", -0.15, -0.05, "prompting: P*"),
        ("A", -0.15, -0.30, "prompting: A1"),
        ("B", 0.20, -0.05, "prompting: P*"),
        ("C", 0.20, -0.30, "prompting: A1"),
    ],
)
def test_recommendation_rule(outcome, l_vs_a1_low, p_vs_a1_low, expected):
    assert A.recommend(outcome, l_vs_a1_low, p_vs_a1_low) == expected


def test_more_conservative_outcome_wins():
    assert A.conservative("A", "C") == "C"
    assert A.conservative("B", "A") == "B"
    assert A.conservative("C", "B") == "C"
    assert A.conservative("A", "A") == "A"


def test_subset_keeps_only_the_named_passages(tmp_path):
    write_result(tmp_path, "B1", "test", [passage(str(i), i, 0, 1) for i in range(4)])
    s = A.subset(A.load_system("B1", "test", tmp_path), {"1", "3"})
    assert s.ids == ["1", "3"] and s.tp == [1.0, 3.0] and s.fn == [1.0, 1.0]


def test_rule6_exclusions_name_real_passages_of_their_split():
    manifest = {
        r["id"]: r["split"] for r in A.L.read_jsonl(A.L.ROOT / "data/splits/manifest.jsonl")
    }
    for split, ids in A.RULE6.items():
        assert ids and all(manifest[i] == split for i in ids)


def test_precision_and_recall_pool_counts():
    s = A.Scores(
        ids=["a", "b"],
        tp=[2, 1],
        fp=[1, 0],
        fn=[0, 2],
        fidelity=[0.0, 0.0],
        exact=[0.0, 0.0],
        empty=[False, False],
        extracted=[1.0, 1.0],
    )
    assert A.metric(s, "precision", [0, 1]) == pytest.approx(3 / 4)
    assert A.metric(s, "recall", [0, 1]) == pytest.approx(3 / 5)
    assert A.metric(s, "precision", [1, 1]) == 1.0
