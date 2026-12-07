import json
import socket
import sys
import threading

import httpx
import pytest

from rail_extract import labels as L
from rail_extract import serving as V
from rail_extract.data import load_split

EMPTY = '{"requirements": []}'


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def test_summary_uses_passage_latencies_and_wall_time():
    s = V.summarise([1.0, 2.0, 3.0], [10, 20, 30], wall=4.0, max_new_tokens=30)
    assert s["latency_p50_s"] == 2.0 and s["latency_p95_s"] == pytest.approx(2.9)
    assert s["passages_per_s"] == pytest.approx(0.75) and s["tokens_per_s"] == pytest.approx(15)
    assert s["new_tokens"] == 60 and s["max_tokens_in_one_output"] == 30
    assert s["reached_limit"] == 1


def test_batched_charges_each_passage_its_batch_time():
    clock = FakeClock()

    def generate(batch):
        clock.now += len(batch)
        return [EMPTY] * len(batch), [7] * len(batch)

    texts, latencies, tokens, wall = V.batched(generate, list("abcde"), 2, clock)
    assert latencies == [2, 2, 2, 2, 1] and wall == 5
    assert texts == [EMPTY] * 5 and tokens == [7] * 5


def test_concurrent_keeps_order_and_never_exceeds_the_limit():
    lock, active, seen = threading.Lock(), [0], []
    both = threading.Barrier(3, timeout=10)

    def send(prompt):
        with lock:
            active[0] += 1
            seen.append(active[0])
        both.wait()  # passes only if three requests are in flight together
        with lock:
            active[0] -= 1
        return prompt.upper(), len(prompt)

    prompts = ["a", "bb", "ccc", "dddd", "eeeee", "ffffff"]
    texts, latencies, tokens, wall = V.concurrent(send, prompts, 3)
    assert texts == [p.upper() for p in prompts] and tokens == [1, 2, 3, 4, 5, 6]
    assert max(seen) == 3 and len(latencies) == 6 and wall > 0


def test_a_failed_request_stops_the_run():
    def send(prompt):
        raise RuntimeError("server died")

    with pytest.raises(RuntimeError):
        V.concurrent(send, ["a", "b"], 2)


def test_server_command_for_merged_and_unmerged():
    merged = V.server_command(V.CONFIGS["vllm-merged-c8"], "/m", "/a", 8000)
    assert merged[:3] == ["vllm", "serve", "/m"]
    assert merged[merged.index("--max-num-seqs") + 1] == "8"
    assert merged[merged.index("--dtype") + 1] == "float16"  # the T4 has no bf16
    assert "--no-enable-prefix-caching" in merged and "--enable-lora" not in merged
    lora = V.server_command(V.CONFIGS["vllm-lora-c8"], "/m", "/a", 8000)
    assert lora[2] == V.BASE_MODEL and lora[lora.index("--revision") + 1] == V.BASE_REVISION
    assert lora[lora.index("--lora-modules") + 1] == "rail=/a"
    prefix = V.server_command(V.CONFIGS["vllm-merged-c8-prefix"], "/m", "/a", 8000)
    assert "--enable-prefix-caching" in prefix


def test_prefix_cache_config_runs_once():
    # a second pass over the same prompts would find them all in the cache
    assert all(c.repeats == 1 for c in V.CONFIGS.values() if c.prefix_cache)


def test_vllm_log_memory_figures():
    log = (
        "INFO [x.py:1] Model loading took 6.83 GiB memory and 12.3 seconds\n"
        "INFO [y.py:2] GPU KV cache size: 41,232 tokens\n"
    )
    assert V.log_memory(log) == {"weights_gib": 6.83, "kv_cache_tokens": 41232}
    assert V.log_memory("nothing") == {}


def test_run_saves_scores_for_each_repeat_outside_the_study_folders(tmp_path):
    rows = load_split("val")[:4]
    calls = []

    def once(prompts):
        calls.append(len(prompts))
        return [EMPTY] * len(prompts), [1.0] * len(prompts), [6] * len(prompts), 4.0

    cfg = V.CONFIGS["hf-merged-b1"]
    report = V.run("hf-merged-b1", cfg, once, rows, ["p"] * 4, tmp_path, {"gpu": "x"})
    assert calls == [4] * cfg.repeats and len(report["runs"]) == cfg.repeats
    saved = json.loads((tmp_path / "runs" / "hf-merged-b1.json").read_text())
    assert saved["split"] == "val" and saved["gpu"] == "x" and "f1" in saved["runs"][0]
    out = L.read_jsonl(tmp_path / "outputs" / "hf-merged-b1.jsonl")
    assert len(out) == 4 * cfg.repeats and out[0]["raw"] == EMPTY
    assert "hf-merged-b1" in V.table(tmp_path)


def test_adapter_with_the_wrong_hash_is_refused(tmp_path):
    (tmp_path / "adapter_model.safetensors").write_bytes(b"other weights")
    with pytest.raises(SystemExit):
        V.check_adapter(tmp_path)


def test_adapter_hash_is_the_one_in_the_benchmark_record():
    record = json.loads((L.ROOT / "results" / "benchmarks" / "L1-none.json").read_text())
    assert record["adapter_sha256"] == V.ADAPTER_SHA256


FAKE_VLLM = """#!{python}
import json, sys
from http.server import BaseHTTPRequestHandler, HTTPServer

if "--crash" in sys.argv:
    sys.exit("no kernel image for this GPU")


class H(BaseHTTPRequestHandler):
    def reply(self, data):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())

    def do_GET(self):
        self.reply({{}})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert body["temperature"] == 0 and body["add_special_tokens"] is False
        text = body["model"] + ":" + body["prompt"]
        self.reply({{"choices": [{{"text": text}}], "usage": {{"completion_tokens": 3}}}})


HTTPServer(("127.0.0.1", int(sys.argv[sys.argv.index("--port") + 1])), H).serve_forever()
"""


@pytest.fixture
def fake_vllm(tmp_path, monkeypatch):
    program = tmp_path / "bin" / "vllm"
    program.parent.mkdir()
    program.write_text(FAKE_VLLM.format(python=sys.executable))
    program.chmod(0o755)
    monkeypatch.setattr(V.sys, "executable", str(program.parent / "python"))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_server_starts_answers_and_is_stopped(tmp_path, fake_vllm):
    cmd = V.server_command(V.CONFIGS["vllm-merged-c8"], "/m", "/a", fake_vllm)
    with V.server(cmd, tmp_path / "x.log", fake_vllm), httpx.Client() as client:
        texts, _, tokens, _ = V.concurrent(V.sender(client, 5, fake_vllm), ["a", "b"], 2)
    assert texts == ["rail:a", "rail:b"] and tokens == [3, 3]
    with pytest.raises(httpx.HTTPError):
        httpx.get(f"http://127.0.0.1:{fake_vllm}/health", timeout=2)


def test_a_server_that_dies_reports_its_log(tmp_path, fake_vllm):
    with pytest.raises(SystemExit, match="no kernel image"):
        with V.server(["vllm", "--crash"], tmp_path / "x.log", fake_vllm):
            pass
