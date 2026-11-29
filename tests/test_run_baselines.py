import json

from rail_extract import prompts, run_baselines
from rail_extract.backends import MockBackend
from rail_extract.data import load_split


def test_every_variant_renders_and_differs():
    texts = [prompts.system_prompt(v) for v in run_baselines.INSTRUCTIONS]
    assert len(set(texts)) == 5
    assert all('{"requirements": []}' in t for t in texts)
    assert "placeholders" in texts[4] and '"additionalProperties"' not in texts[4]


def test_plan_uses_eight_variants_and_applies_tie_rules(tmp_path):
    rows, train = load_split("val")[:6], load_split("train")
    empty = MockBackend(lambda m: '{"requirements": []}')
    chosen = run_baselines.run(empty, lambda: empty, rows, train, tmp_path)
    tried = [s for s in chosen["val_f1"] if s.startswith("B-")]
    assert len(tried) == 8
    # every run scores the same, so each tie rule decides
    assert (chosen["instruction"], chosen["b2_k"], chosen["b3_k"]) == ("v1", 3, 0)
    assert chosen["p_star"] == "B3"
    meta = json.loads((tmp_path / "predictions" / "B3" / "val.meta.json").read_text())
    assert meta["constrained"] and meta["k"] == 0
    assert (tmp_path / "results" / "B2.val.json").exists()
    assert (tmp_path / "results" / "baselines_selection.json").exists()
