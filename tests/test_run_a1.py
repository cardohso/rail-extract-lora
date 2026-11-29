import json

import httpx
import pytest

from rail_extract import backends, run_a1
from rail_extract.data import load_split

EMPTY = {"candidates": [{"content": {"parts": [{"text": '{"requirements": []}'}]}}]}


def gemini(handler):
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return backends.GeminiBackend(run_a1.MODEL, client=client, sleep=lambda s: None)


def test_three_variants_and_the_final_repeat_sends_nothing(monkeypatch, tmp_path):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(backends, "CACHE_DIR", tmp_path / "cache")
    sent = []

    def handler(request):
        sent.append(request)
        return httpx.Response(200, json=EMPTY)

    rows = load_split("val")[:4]
    chosen = run_a1.run(gemini(handler), rows, load_split("train"), tmp_path)
    assert list(chosen["val_f1"]) == ["A-v1-k0", "A-v4-k0", "A-v1-k5", "A1"]
    assert (chosen["prompt"], chosen["k"]) == ("v1", 0)  # all tie: the earlier run wins
    assert len(sent) == 3 * len(rows)
    saved = (tmp_path / "predictions" / "A1" / "val.meta.json").read_text()
    assert json.loads(saved)["thinking"] == "API default"
    assert "test-key" not in saved


def test_http_error_explains_itself_without_the_key(monkeypatch, tmp_path):
    monkeypatch.setenv("GEMINI_API_KEY", "secret-key-123")
    monkeypatch.setattr(backends, "CACHE_DIR", tmp_path)
    be = gemini(lambda r: httpx.Response(400, text="bad key secret-key-123"))
    with pytest.raises(RuntimeError, match="HTTP 400: bad key") as err:
        be.generate([[{"role": "user", "content": "x"}]])
    assert "secret-key-123" not in str(err.value)
