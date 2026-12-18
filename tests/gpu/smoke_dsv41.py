# SPDX-License-Identifier: Apache-2.0
"""GPU smoke test of SGLANG_KNAPSACK_DSV41_ATTN: serve a DeepSeek-V4.x model twice
with TP (plain, then replicated attention), send the same greedy requests and
compare. Not collected by pytest (needs GPUs and minutes).

    python tests/gpu/smoke_dsv41.py --model /path/to/model --tp 2 --out /tmp/smoke

With --tiny, a 6-layer, 32-expert bf16 cut of the model's config is served with
dummy weights (only the config and tokenizer are read): a functional check of the
patch (startup, CUDA graphs, ranks agree) that fits two 80 GB GPUs. Dummy weights
differ between the two layouts, so outputs are compared only with real weights.
"""

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):",
    "Explain tensor parallelism in one sentence:",
    "1, 2, 3, 5, 8, 13,",
]


def tiny_model(src: Path, out: Path) -> Path:
    """The config of `src` cut to 6 layers and 32 experts, bf16, no engram."""
    out.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.suffix in (".json", ".jinja") and f.name != "config.json":
            if not f.name.startswith("model"):
                shutil.copy(f, out / f.name)
    config = json.loads((src / "config.json").read_text())
    config.pop("quantization_config", None)
    text = config.get("text_config", config)
    text.update(
        num_hidden_layers=6,
        compress_ratios=[0, 0, 2, 2, 1, 1, 0, 0, 0],
        kv_source_layer_ids=[2, 4],
        index_source_layer_ids=[2, 4],
        candidate_source_layer_id=4,
        n_routed_experts=32,
        engram_layer_ids=[],
        engram_num_embeddings=[],
        dspark_target_layer_ids=[3, 4, 5],
    )
    (out / "config.json").write_text(json.dumps(config, indent=1))
    return out


def wait_ready(port: int, proc: subprocess.Popen, timeout: float) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited with {proc.returncode}")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5)
            return
        except OSError:
            time.sleep(5)
    raise TimeoutError("server not ready")


def generate(port: int, prompt: str, max_new_tokens: int) -> dict:
    body = {
        "text": prompt,
        "sampling_params": {"temperature": 0, "max_new_tokens": max_new_tokens},
        "return_logprob": True,
        "top_logprobs_num": 5,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/generate",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as r:
        out = json.loads(r.read())
    meta = out["meta_info"]
    return {
        "text": out["text"],
        "tokens": [t[1] for t in meta["output_token_logprobs"]],
        "logprobs": [t[0] for t in meta["output_token_logprobs"]],
    }


def serve(args, replicate: bool, log: Path) -> list[dict]:
    env = dict(os.environ)
    env["SGLANG_KNAPSACK_DSV41_ATTN"] = "1" if replicate else "0"
    if args.check_ranks:
        env["SGLANG_KNAPSACK_CHECK_RANKS"] = "1"
    cmd = [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--model-path",
        str(args.model),
        "--tp",
        str(args.tp),
        "--port",
        str(args.port),
        "--trust-remote-code",
        *(["--load-format", "dummy"] if args.tiny else []),
        # SGLang 1.0 names (0.5.x: --disable-cuda-graph).
        *(
            ["--disable-decode-cuda-graph", "--disable-prefill-cuda-graph"]
            if args.check_ranks
            else []
        ),
        *args.extra,
    ]
    print(("replicated" if replicate else "plain TP"), " ".join(cmd), flush=True)
    with open(log, "w") as f:
        proc = subprocess.Popen(cmd, env=env, stdout=f, stderr=subprocess.STDOUT)
    try:
        wait_ready(args.port, proc, args.timeout)
        ready_at = log.stat().st_size
        outs = [generate(args.port, p, args.max_new_tokens) for p in PROMPTS]
        # The startup warmup decodes over an uninitialized KV cache: skip it.
        served = log.read_bytes()[ready_at:].decode(errors="replace")
        assert "differs across TP ranks" not in served, "replicated ranks diverged"
        return outs
    finally:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(120)
        except subprocess.TimeoutExpired:
            proc.kill()
        time.sleep(10)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--port", type=int, default=31555)
    ap.add_argument("--out", type=Path, default=Path("smoke-out"))
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--check-ranks", action="store_true")
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--timeout", type=float, default=3600)
    ap.add_argument("--only", choices=["plain", "replicated"])
    ap.add_argument("extra", nargs="*", help="more sglang.launch_server arguments")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.tiny:
        args.model = tiny_model(args.model, args.out / "tiny-model")
    runs = {}
    for name, replicate in (("plain", False), ("replicated", True)):
        if args.only and args.only != name:
            continue
        runs[name] = serve(args, replicate, args.out / f"server-{name}.log")
        (args.out / f"{name}.json").write_text(json.dumps(runs[name], indent=1))
    if "replicated" in runs:
        log = (args.out / "server-replicated.log").read_text(errors="replace")
        assert "SGLANG_KNAPSACK_DSV41_ATTN: every decoder" in log, "no patch ran"
    if len(runs) == 2 and not args.tiny:
        same = sum(
            a["tokens"] == b["tokens"]
            for a, b in zip(runs["plain"], runs["replicated"])
        )
        first = max(
            abs(a["logprobs"][0] - b["logprobs"][0])
            for a, b in zip(runs["plain"], runs["replicated"])
        )
        print(
            f"identical greedy outputs: {same}/{len(PROMPTS)}; "
            f"max first-token logprob difference {first:.4f}"
        )
    for name, outs in runs.items():
        for p, o in zip(PROMPTS, outs):
            print(f"[{name}] {p!r} -> {o['text']!r}")


if __name__ == "__main__":
    main()
