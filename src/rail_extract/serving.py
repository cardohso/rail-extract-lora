"""Inference performance of the fine-tuned model (L1, seed 1), measured after the study. Nothing
here changes a study result. Method and findings: docs/SERVING.md.

    python -m rail_extract.serving adapter --out /tmp/adapter       # download and check the hash
    python -m rail_extract.serving merge --adapter /tmp/adapter --out /tmp/merged
    python -m rail_extract.serving run --config hf-merged-b1 --adapter ... --merged ...
    python -m rail_extract.serving table

`run` needs a GPU. The hf-* configurations use the `train` dependency group; the vllm-* ones run in
a separate environment with vLLM, because vLLM pins its own torch.

How it is measured:

- The 50 validation passages, in file order, with the prompt L1 was trained on. Greedy decoding.
- Warm-up uses training passages and is not timed.
- Transformers: fixed batches. A passage's latency is the time of its whole batch.
- vLLM: a server on the same machine and a client that keeps N requests in flight. A passage's
  latency runs from sending its request to receiving the full reply. Waiting for a free client
  slot is not counted. N is also the server's own limit, so requests do not queue there.
- Throughput is passages (or generated tokens) over the wall time of the whole pass.
- Peak memory is what nvidia-smi reports for the GPU, sampled every second, so both engines are
  measured the same way. vLLM reserves most of the GPU for its cache whatever the model needs, so
  the size of its weights and cache is read from its log and recorded too.
- Every pass is scored on its own outputs.

Writes <out>/runs/<config>.json and <out>/outputs/<config>.jsonl; <out> is results/serving."""

from __future__ import annotations

import argparse
import contextlib
import datetime
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

from rail_extract import labels as L
from rail_extract import prompts
from rail_extract import scoring as S
from rail_extract.benchmark import adapter_info, percentile
from rail_extract.data import load_split
from rail_extract.evaluate import score_rows
from rail_extract.predict import BASE_MODEL, BASE_REVISION

OUT = L.ROOT / "results" / "serving"
ADAPTER_REPO = "cardohso/granite-rail-extract-lora"
ADAPTER_TAG = "C2-s1"  # the seed the study's benchmark used
ADAPTER_SHA256 = "a14c3873aa511642c90b4e9b2ae755986f713e885aac91fd7c153d9c00e09489"
PROMPT = "v1"
MAX_MODEL_LEN = 4096  # longest validation prompt is 1,132 tokens; the output limit is 2,048
PORT = 8000

Pass = tuple[list[str], list[float], list[int], float]  # texts, latencies, tokens, wall seconds


@dataclass(frozen=True)
class Config:
    engine: str  # "hf" or "vllm"
    merged: bool
    parallel: int  # batch size (hf) or requests in flight (vllm)
    max_new_tokens: int = 2048
    prefix_cache: bool = False
    repeats: int = 2


CONFIGS = {
    "hf-lora-b1": Config("hf", False, 1),
    "hf-lora-b8": Config("hf", False, 8),
    "hf-merged-b1": Config("hf", True, 1),
    "hf-merged-b8": Config("hf", True, 8),
    "hf-merged-b1-limit1024": Config("hf", True, 1, max_new_tokens=1024, repeats=1),
    "vllm-merged-c1": Config("vllm", True, 1),
    "vllm-merged-c8": Config("vllm", True, 8),
    "vllm-merged-c16": Config("vllm", True, 16),
    "vllm-lora-c8": Config("vllm", False, 8),
    # The instruction is the same for every passage, so vLLM can reuse it. One pass only: a second
    # would find every full prompt in the cache.
    "vllm-merged-c8-prefix": Config("vllm", True, 8, prefix_cache=True, repeats=1),
}


# ------------------------------------------------------------------ measuring


def summarise(latencies: list[float], tokens: list[int], wall: float, max_new_tokens: int) -> dict:
    return {
        "n_passages": len(latencies),
        "latency_p50_s": percentile(latencies, 50),
        "latency_p95_s": percentile(latencies, 95),
        "latency_max_s": max(latencies),
        "wall_s": wall,
        "passages_per_s": len(latencies) / wall,
        "new_tokens": sum(tokens),
        "tokens_per_s": sum(tokens) / wall,
        "max_tokens_in_one_output": max(tokens),
        "reached_limit": sum(t >= max_new_tokens for t in tokens),
    }


def batched(
    generate: Callable[[list[str]], tuple[list[str], list[int]]],
    texts_in: list[str],
    size: int,
    clock: Callable[[], float] = time.perf_counter,
) -> Pass:
    texts: list[str] = []
    latencies: list[float] = []
    tokens: list[int] = []
    start = clock()
    for i in range(0, len(texts_in), size):
        batch = texts_in[i : i + size]
        t0 = clock()
        out, new = generate(batch)
        latencies += [clock() - t0] * len(batch)
        texts += out
        tokens += new
    return texts, latencies, tokens, clock() - start


def concurrent(send: Callable[[str], tuple[str, int]], texts_in: list[str], in_flight: int) -> Pass:
    def one(prompt: str) -> tuple[str, int, float]:
        t0 = time.perf_counter()
        text, new = send(prompt)
        return text, new, time.perf_counter() - t0

    start = time.perf_counter()
    with ThreadPoolExecutor(in_flight) as pool:
        done = list(pool.map(one, texts_in))
    wall = time.perf_counter() - start
    return [d[0] for d in done], [d[2] for d in done], [d[1] for d in done], wall


class GpuMemory:
    """Peak memory in use on GPU 0 while the block runs, from nvidia-smi."""

    def __init__(self) -> None:
        self.peak_mib = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._watch, daemon=True)

    def _watch(self) -> None:
        cmd = ["nvidia-smi", "--id=0", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
        while not self._stop.is_set():
            out = subprocess.run(cmd, capture_output=True, text=True).stdout.strip()
            if out.isdigit():
                self.peak_mib = max(self.peak_mib, int(out))
            self._stop.wait(1)

    def __enter__(self) -> GpuMemory:
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()


def run(
    name: str,
    cfg: Config,
    once: Callable[[list[str]], Pass],
    rows: list[dict],
    rendered: list[str],
    out: Path = OUT,
    info: dict | None = None,
    memory: Callable[[], contextlib.AbstractContextManager] = contextlib.nullcontext,
) -> dict:
    report = {
        "config": name,
        **asdict(cfg),
        "split": "val",
        "date": datetime.date.today().isoformat(),
        **(info or {}),
        "runs": [],
    }
    (out / "runs").mkdir(parents=True, exist_ok=True)
    (out / "outputs").mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    for repeat in range(1, cfg.repeats + 1):
        with memory() as m:
            texts, latencies, tokens, wall = once(rendered)
        preds = {
            r["id"]: S.make_prediction(r["id"], name, t) for r, t in zip(rows, texts, strict=True)
        }
        score = score_rows(name, "val", rows, preds)["summary"]
        cell = {"repeat": repeat} | summarise(latencies, tokens, wall, cfg.max_new_tokens)
        cell["peak_gpu_gb"] = round(m.peak_mib * 2**20 / 1e9, 2) if m else None
        cell |= {"f1": score["f1"], "schema_valid": score["schema_valid"]}
        report["runs"].append(cell)
        records += [
            {"id": r["id"], "repeat": repeat, "raw": t, "new_tokens": n, "latency_s": round(s, 3)}
            for r, t, n, s in zip(rows, texts, tokens, latencies, strict=True)
        ]
        (out / "runs" / f"{name}.json").write_text(json.dumps(report, indent=1))
        (out / "outputs" / f"{name}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
        )
        print(json.dumps(cell), flush=True)
    return report


def table(out: Path = OUT) -> str:
    order = {name: i for i, name in enumerate(CONFIGS)}
    reports = [json.loads(p.read_text()) for p in (out / "runs").glob("*.json")]
    lines = [
        "| Configuration | Pass | p50 (s) | p95 (s) | Passages/s | Tokens/s | Peak GPU (GB) | F1 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in sorted(reports, key=lambda r: order[r["config"]]):
        for c in r["runs"]:
            peak = "n/a" if c["peak_gpu_gb"] is None else f"{c['peak_gpu_gb']:.1f}"
            lines.append(
                f"| {r['config']} | {c['repeat']} | {c['latency_p50_s']:.2f} | "
                f"{c['latency_p95_s']:.1f} | {c['passages_per_s']:.2f} | "
                f"{c['tokens_per_s']:.1f} | {peak} | {c['f1']:.3f} |"
            )
    return "\n".join(lines)


# ------------------------------------------------------------ adapter and merge


def check_adapter(path: Path) -> dict:
    info = adapter_info(path)
    if info["adapter_sha256"] != ADAPTER_SHA256:
        raise SystemExit(f"{path} is not the {ADAPTER_TAG} adapter used in the study")
    return info


def download_adapter(out: Path) -> Path:
    from huggingface_hub import snapshot_download

    snapshot_download(ADAPTER_REPO, allow_patterns=f"{ADAPTER_TAG}/*", local_dir=out)
    check_adapter(out / ADAPTER_TAG)
    return out / ADAPTER_TAG


def merge(adapter: Path, out: Path) -> None:
    """Fold the adapter into the base weights on the CPU in fp32, then save in fp16."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    check_adapter(adapter)
    net = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, revision=BASE_REVISION, dtype=torch.float32
    )
    net = PeftModel.from_pretrained(net, str(adapter)).merge_and_unload()
    net.to(torch.float16).save_pretrained(out)
    AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION).save_pretrained(out)


# ---------------------------------------------------------------- vLLM server


def server_command(cfg: Config, merged: str, adapter: str, port: int = PORT) -> list[str]:
    cmd = ["vllm", "serve", merged if cfg.merged else BASE_MODEL]
    if cfg.merged:
        cmd += ["--served-model-name", "rail"]
    else:
        cmd += ["--revision", BASE_REVISION, "--served-model-name", "base"]
        cmd += ["--enable-lora", "--max-lora-rank", "16", "--lora-modules", f"rail={adapter}"]
    cmd += ["--dtype", "float16", "--max-model-len", str(MAX_MODEL_LEN)]
    cmd += ["--max-num-seqs", str(cfg.parallel), "--generation-config", "vllm"]
    cmd += ["--enable-prefix-caching" if cfg.prefix_cache else "--no-enable-prefix-caching"]
    return cmd + ["--host", "127.0.0.1", "--port", str(port)]


def log_memory(log: str) -> dict:
    found = {}
    if m := re.search(r"Model loading took ([\d.]+) GiB", log):
        found["weights_gib"] = float(m[1])
    if m := re.search(r"GPU KV cache size: ([\d,]+) tokens", log):
        found["kv_cache_tokens"] = int(m[1].replace(",", ""))
    return found


@contextlib.contextmanager
def server(cmd: list[str], log: Path, port: int = PORT, wait_s: int = 900) -> Iterator[None]:
    import httpx

    # the vllm program sits next to this environment's python
    cmd = [str(Path(sys.executable).parent / cmd[0]), *cmd[1:]]
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as f:
        proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        deadline = time.monotonic() + wait_s
        while True:
            if proc.poll() is not None or time.monotonic() > deadline:
                tail = "\n".join(log.read_text(errors="replace").splitlines()[-60:])
                raise SystemExit(f"the vLLM server did not start. End of its log:\n{tail}")
            with contextlib.suppress(httpx.HTTPError):
                if httpx.get(f"http://127.0.0.1:{port}/health", timeout=5).status_code == 200:
                    break
            time.sleep(2)
        yield
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(60)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


def sender(client, max_new_tokens: int, port: int = PORT) -> Callable[[str], tuple[str, int]]:
    def send(prompt: str) -> tuple[str, int]:
        body = {
            "model": "rail",
            "prompt": prompt,
            "temperature": 0,
            "max_tokens": max_new_tokens,
            "add_special_tokens": False,  # the chat template already wrote them
        }
        r = client.post(f"http://127.0.0.1:{port}/v1/completions", json=body)
        r.raise_for_status()
        data = r.json()
        return data["choices"][0]["text"], data["usage"]["completion_tokens"]

    return send


# ------------------------------------------------------------------------ CLI


def versions(*packages: str) -> dict:
    from importlib.metadata import PackageNotFoundError, version

    found = {}
    for p in packages:
        with contextlib.suppress(PackageNotFoundError):
            found[p] = version(p)
    return found


def gpu_info() -> dict:
    out = subprocess.run(
        ["nvidia-smi", "--id=0", "--query-gpu=name,driver_version", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    name, driver = (x.strip() for x in out.split(","))
    return {"gpu": name, "driver": driver}


def run_config(name: str, adapter: Path, merged: Path, out: Path, limit: int | None) -> None:
    cfg = CONFIGS[name]
    info = gpu_info() | check_adapter(adapter) | {"adapter_run": ADAPTER_TAG}
    info["versions"] = versions("torch", "transformers", "peft", "vllm")
    rows = load_split("val")[:limit]
    warm_rows = load_split("train")[: cfg.parallel]

    def messages(r: dict) -> list[dict]:
        return prompts.build_messages(r, PROMPT, None)

    if cfg.engine == "hf":
        from rail_extract.backends import HFBackend

        backend = HFBackend(
            str(merged) if cfg.merged else BASE_MODEL,
            None if cfg.merged else BASE_REVISION,
            adapter=None if cfg.merged else str(adapter),
            max_new_tokens=cfg.max_new_tokens,
        )
        backend.generate_batch([backend.render(messages(r)) for r in warm_rows])
        rendered = [backend.render(messages(r)) for r in rows]
        info["attention"] = getattr(backend.model.config, "_attn_implementation", None)

        def once(p: list[str]) -> Pass:
            return batched(backend.generate_batch, p, cfg.parallel)

        run(name, cfg, once, rows, rendered, out, info, GpuMemory)
        return

    import httpx
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION)

    def render(r: dict) -> str:  # same call as HFBackend.render
        return tok.apply_chat_template(
            messages(r), tokenize=False, add_generation_prompt=True, enable_thinking=False
        )

    log = out / "logs" / f"{name}.log"
    cmd = server_command(cfg, str(merged), str(adapter))
    with server(cmd, log), httpx.Client(timeout=600) as client:
        send = sender(client, cfg.max_new_tokens)
        concurrent(send, [render(r) for r in warm_rows], cfg.parallel)
        text = log.read_text(errors="replace")
        info |= {"server_command": cmd, "vllm_memory": log_memory(text)}
        m = re.search(r"Using (\w+) attention backend", text)
        info["attention"] = m[1] if m else None

        def once(p: list[str]) -> Pass:
            return concurrent(send, p, cfg.parallel)

        run(name, cfg, once, rows, [render(r) for r in rows], out, info, GpuMemory)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("adapter", help="download the adapter and check its hash")
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("merge", help="fold the adapter into the base weights")
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("run", help="measure one configuration")
    p.add_argument("--config", required=True, choices=CONFIGS)
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--merged", type=Path, required=True)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--limit", type=int, help="first N passages only (smoke runs)")
    p = sub.add_parser("table", help="print the results")
    p.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    # a timeout must still stop the server, so turn SIGTERM into a normal exit
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    if a.cmd == "adapter":
        print(download_adapter(a.out))
    elif a.cmd == "merge":
        merge(a.adapter, a.out)
    elif a.cmd == "run":
        run_config(a.config, a.adapter, a.merged, a.out, a.limit)
    else:
        print(table(a.out))


if __name__ == "__main__":
    main()
