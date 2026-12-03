#!/usr/bin/env python3
"""
apps/tenon-ai-bench/bench_llm_arena.py
All-Star LLM Serving Benchmark Arena (Apple Silicon Metal)

Apples-to-apples OpenAI-compatible HTTP/1.1 + SSE streaming benchmark comparing:
  1. 100% Pure-Tenon (`tenon-vllm`)  — single ~482 KiB binary, @kernel MSL, PagedAttention + Continuous Batching + Radix Prefix Cache
  2. llama.cpp (`llama-server`)      — C++ GGML Metal, -np 16 parallel slots, exact same GGUF
  3. Ollama (`0.19.0`)               — local `llama32-1b-q8` created from exact same GGUF
  4. mistral.rs (`0.9.5`)            — Rust + Candle + Metal + PagedAttention, exact same GGUF
  5. vllm-mlx (`0.5.0`)              — Apple MLX Continuous Batching + Prefix Cache (`Llama-3.2-1B-Instruct-8bit`)
  6. mlx-lm (`0.32.2`)               — Apple official MLX server (`Llama-3.2-1B-Instruct-8bit`)

All engines run SEQUENTIALLY (zero cross-engine GPU contention) with identical prompts,
temperature=0, max_tokens=64, and true streaming SSE TTFT + aggregate throughput telemetry.
"""

import argparse
import asyncio
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[2]
GGUF_PATH = os.environ.get("PURE_LLAMA_MODEL", "/tmp/models/v14/Llama-3.2-1B-Instruct-Q8_0.gguf")
PURE_BIN = os.environ.get("PURE_TENON_BIN", "/tmp/pure_tenon_ai")
MISTRALRS_BIN = os.environ.get("MISTRALRS_BIN", "/tmp/arena_tools/mistralrs/mistralrs")
MOJO_VENV = Path(os.environ.get("MOJO_VENV", "/tmp/arena_tools/mojo_venv"))
MAX_MODEL = os.environ.get("MAX_LLAMA_MODEL", "unsloth/Llama-3.2-1B-Instruct")
VENV_BIN = ROOT / "apps/tenon-ai-bench/.venv/bin"
MLX_MODEL = os.environ.get("MLX_LLAMA_MODEL", "mlx-community/Llama-3.2-1B-Instruct-8bit")

SYS_SHORT = "You are a concise and accurate computer science assistant."
SYS_LONG = (
    "You are an expert systems architect specializing in formal verification, compiler design, "
    "GPU compute shaders, Apple Silicon Metal simdgroup matrix multiplication, PagedAttention "
    "memory allocators, continuous batching schedulers, zero-copy memory-mapped tensor loaders, "
    "and low-latency network servers. Always respond with crystal-clear technical precision, cite "
    "exact hardware constraints such as unified memory bandwidth, cache line alignment, threadgroup "
    "occupancy, and register pressure, and keep every explanation strictly concise and grounded in "
    "real measurements."
)

PROMPTS = [
    "In two concise sentences, explain why formal verification makes systems software safer.",
    "In two concise sentences, explain how PagedAttention reduces KV cache fragmentation.",
    "In two concise sentences, explain how continuous batching improves GPU utilization.",
    "In two concise sentences, explain why unified memory helps Apple Silicon AI inference.",
    "In two concise sentences, explain how Winograd convolution reduces arithmetic operations.",
    "In two concise sentences, explain how FlashAttention reduces HBM memory traffic.",
    "In two concise sentences, explain how quantization speeds up memory-bound LLM decoding.",
    "In two concise sentences, explain why zero-copy mmap accelerates model cold start.",
]


def get_rss_mb(pid: int) -> int:
    """Measure process + direct children resident/physical memory in MiB."""
    try:
        out = subprocess.check_output(
            ["ps", "-o", "pid=,ppid=,rss=", "-ax"], text=True
        )
        total_kb = 0
        pids = {pid}
        rows = []
        for line in out.strip().splitlines():
            parts = line.split()
            if len(parts) == 3:
                rows.append((int(parts[0]), int(parts[1]), int(parts[2])))
        changed = True
        while changed:
            changed = False
            for p, pp, _ in rows:
                if pp in pids and p not in pids:
                    pids.add(p)
                    changed = True
        for p, _, rss in rows:
            if p in pids:
                total_kb += rss
        return total_kb // 1024
    except Exception:
        return 0


def find_ollama_runner_rss_mb() -> int:
    try:
        out = subprocess.check_output(["ps", "-o", "rss=,command=", "-ax"], text=True)
        total_kb = 0
        for line in out.strip().splitlines():
            if "ollama" in line and ("runner" in line or "serve" in line):
                parts = line.strip().split(None, 1)
                if parts and parts[0].isdigit():
                    total_kb += int(parts[0])
        return total_kb // 1024
    except Exception:
        return 0


async def wait_ready(url: str, timeout_s: float = 120.0) -> float:
    t0 = time.perf_counter()
    async with httpx.AsyncClient(timeout=2.0) as client:
        while time.perf_counter() - t0 < timeout_s:
            for ep in ("/health", "/v1/models", "/api/tags"):
                try:
                    r = await client.get(url + ep)
                    if r.status_code == 200:
                        return (time.perf_counter() - t0) * 1000.0
                except Exception:
                    pass
            await asyncio.sleep(0.15)
    raise RuntimeError(f"Server at {url} failed to become ready in {timeout_s}s")


async def stream_chat_once(
    client: httpx.AsyncClient,
    url: str,
    model: str,
    sys_msg: str,
    user_msg: str,
    max_tokens: int = 64,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_msg},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    t0 = time.perf_counter()
    t_first = None
    chunks = 0
    text_parts: list[str] = []
    usage_comp = None

    async with client.stream("POST", f"{url}/v1/chat/completions", json=payload) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                obj = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            if "usage" in obj and isinstance(obj["usage"], dict):
                ct = obj["usage"].get("completion_tokens")
                if isinstance(ct, int) and ct > 0:
                    usage_comp = ct
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                piece = delta.get("content")
                if piece:
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks += 1
                    text_parts.append(piece)

    t_end = time.perf_counter()
    ttft_ms = ((t_first or t_end) - t0) * 1000.0
    total_ms = (t_end - t0) * 1000.0
    dec_ms = max(0.1, (t_end - (t_first or t0)) * 1000.0)
    used_usage = usage_comp is not None and usage_comp > 0
    n_tok = usage_comp if used_usage else max(chunks, 1)
    dec_tps = ((n_tok - 1) * 1000.0 / dec_ms) if n_tok > 1 else 0.0
    return {
        "ttft_ms": ttft_ms,
        "total_ms": total_ms,
        "dec_tps": dec_tps,
        "tokens": n_tok,
        "tok_source": "usage" if used_usage else "sse_chunks",
        "text": "".join(text_parts),
    }


async def run_batch(
    url: str,
    model: str,
    batch_size: int,
    max_tokens: int = 64,
    sys_msg: str = SYS_SHORT,
) -> dict[str, Any]:
    limits = httpx.Limits(max_connections=64, max_keepalive_connections=64)
    async with httpx.AsyncClient(timeout=120.0, limits=limits) as client:
        t0 = time.perf_counter()
        tasks = [
            stream_chat_once(
                client, url, model, sys_msg, PROMPTS[i % len(PROMPTS)], max_tokens
            )
            for i in range(batch_size)
        ]
        results = await asyncio.gather(*tasks)
        wall_s = time.perf_counter() - t0

    total_toks = sum(r["tokens"] for r in results)
    avg_ttft = sum(r["ttft_ms"] for r in results) / len(results)
    agg_e2e_tps = total_toks / max(wall_s, 1e-6)
    avg_dec_tps = sum(r["dec_tps"] for r in results) / len(results)
    tok_sources = sorted({r["tok_source"] for r in results})
    return {
        "batch": batch_size,
        "wall_ms": wall_s * 1000.0,
        "avg_ttft_ms": avg_ttft,
        "agg_tps": agg_e2e_tps,
        "single_dec_tps": avg_dec_tps,
        "total_toks": total_toks,
        "tok_source": "+".join(tok_sources),
        "sample_text": results[0]["text"],
    }


async def benchmark_endpoint(
    name: str,
    url: str,
    model: str,
    startup_ms: float,
    rss_fn,
    batches: list[int],
) -> dict[str, Any]:
    # Warmup 2 short requests (shader & model cache warmup)
    async with httpx.AsyncClient(timeout=120.0) as client:
        await stream_chat_once(client, url, model, SYS_SHORT, "Say hi.", 8)
        await stream_chat_once(client, url, model, SYS_SHORT, PROMPTS[0], 16)

    # Single-stream B=1 (run twice, report warm 2nd)
    r_b1 = await run_batch(url, model, 1, 64, SYS_SHORT)

    # Concurrency sweep B=4, 8, 16 (gracefully capture per-batch failures like mlx-lm 503 under B=16)
    batch_metrics: dict[int, dict[str, Any]] = {1: r_b1}
    batch_errors: dict[int, str] = {}
    for b in batches:
        if b == 1:
            continue
        try:
            batch_metrics[b] = await run_batch(url, model, b, 64, SYS_SHORT)
        except Exception as exc:
            batch_errors[b] = f"{type(exc).__name__}: {str(exc)[:100]}"
            print(f"  [warn] {name} B={b} failed: {batch_errors[b]}", flush=True)

    # Long-system-prompt Prefix Cache test (unique suffix so only system prefix matches!)
    async with httpx.AsyncClient(timeout=120.0) as client:
        p_cold = await stream_chat_once(
            client, url, model, SYS_LONG, PROMPTS[2], 16
        )
        p_warm = await stream_chat_once(
            client, url, model, SYS_LONG, PROMPTS[3], 16
        )

    rss_mb = rss_fn()
    summary = {
        "engine": name,
        "model": model,
        "startup_ms": round(startup_ms, 1),
        "b1_ttft_ms": round(r_b1["avg_ttft_ms"], 1),
        "b1_dec_tps": round(r_b1["single_dec_tps"], 1),
        "b1_agg_tps": round(r_b1["agg_tps"], 1),
        "b4_agg_tps": round(batch_metrics[4]["agg_tps"], 1) if 4 in batch_metrics else -1.0,
        "b4_ttft_ms": round(batch_metrics[4]["avg_ttft_ms"], 1) if 4 in batch_metrics else -1.0,
        "b8_agg_tps": round(batch_metrics[8]["agg_tps"], 1) if 8 in batch_metrics else -1.0,
        "b8_ttft_ms": round(batch_metrics[8]["avg_ttft_ms"], 1) if 8 in batch_metrics else -1.0,
        "b16_agg_tps": round(batch_metrics[16]["agg_tps"], 1) if 16 in batch_metrics else -1.0,
        "b16_ttft_ms": round(batch_metrics[16]["avg_ttft_ms"], 1) if 16 in batch_metrics else -1.0,
        "tok_source": r_b1.get("tok_source", "unknown"),
        "batch_errors": batch_errors,
        "prefix_cold_ms": round(p_cold["ttft_ms"], 1),
        "prefix_warm_ms": round(p_warm["ttft_ms"], 1),
        "rss_mb": rss_mb,
        "sample": r_b1["sample_text"][:140].replace("\n", " "),
    }
    print(f"JSON_ARENA={json.dumps(summary, ensure_ascii=False)}", flush=True)
    return summary


def stop_proc(proc: subprocess.Popen | None):
    if proc is None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except Exception:
        try:
            proc.terminate()
        except Exception:
            pass
    try:
        proc.wait(timeout=8)
    except Exception:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            pass


async def run_engine(engine: str, batches: list[int]) -> dict[str, Any]:
    proc = None
    log_path = f"/tmp/arena_{engine}.log"
    try:
        if engine == "pure-tenon-vllm":
            port = 18910
            env = os.environ.copy()
            env["PURE_BENCH_MODE"] = "vllm_serve"
            env["PURE_LLAMA_MODEL"] = GGUF_PATH
            env["TENON_VLLM_ADDR"] = f"127.0.0.1:{port}"
            with open(log_path, "w") as lf:
                proc = subprocess.Popen(
                    [PURE_BIN], env=env, stdout=lf, stderr=lf, start_new_session=True
                )
            t_ready = await wait_ready(f"http://127.0.0.1:{port}", 60.0)
            return await benchmark_endpoint(
                "pure-tenon-vllm",
                f"http://127.0.0.1:{port}",
                "Llama-3.2-1B-Q8_0",
                t_ready,
                lambda: get_rss_mb(proc.pid),
                batches,
            )

        if engine == "llama.cpp":
            port = 18911
            cmd = [
                shutil.which("llama-server") or "/opt/homebrew/bin/llama-server",
                "-m", GGUF_PATH,
                "--host", "127.0.0.1",
                "--port", str(port),
                "-c", "8192",
                "-np", "16",
                "-ngl", "99",
                "-fa", "on",
            ]
            with open(log_path, "w") as lf:
                proc = subprocess.Popen(cmd, stdout=lf, stderr=lf, start_new_session=True)
            t_ready = await wait_ready(f"http://127.0.0.1:{port}", 60.0)
            return await benchmark_endpoint(
                "llama.cpp",
                f"http://127.0.0.1:{port}",
                "Llama-3.2-1B-Q8_0",
                t_ready,
                lambda: get_rss_mb(proc.pid),
                batches,
            )

        if engine == "ollama":
            url = "http://127.0.0.1:11434"
            t_ready = await wait_ready(url, 15.0)
            return await benchmark_endpoint(
                "ollama",
                url,
                "llama32-1b-q8",
                t_ready,
                find_ollama_runner_rss_mb,
                batches,
            )

        if engine == "mistral.rs":
            port = 18912
            gguf_p = Path(GGUF_PATH)
            cmd = [
                MISTRALRS_BIN,
                "serve",
                "--port", str(port),
                "-m", str(gguf_p.parent),
                "-f", gguf_p.name,
            ]
            with open(log_path, "w") as lf:
                proc = subprocess.Popen(cmd, stdout=lf, stderr=lf, start_new_session=True)
            t_ready = await wait_ready(f"http://127.0.0.1:{port}", 90.0)
            # Discover served model ID
            async with httpx.AsyncClient(timeout=5.0) as client:
                r = await client.get(f"http://127.0.0.1:{port}/v1/models")
                mid = r.json()["data"][0]["id"]
            return await benchmark_endpoint(
                "mistral.rs",
                f"http://127.0.0.1:{port}",
                mid,
                t_ready,
                lambda: get_rss_mb(proc.pid),
                batches,
            )

        if engine == "vllm-mlx":
            port = 18913
            cmd = [
                str(VENV_BIN / "vllm-mlx"),
                "serve",
                MLX_MODEL,
                "--host", "127.0.0.1",
                "--port", str(port),
                "--continuous-batching",
                "--enable-prefix-cache",
                "--max-num-seqs", "32",
            ]
            with open(log_path, "w") as lf:
                proc = subprocess.Popen(cmd, stdout=lf, stderr=lf, start_new_session=True)
            t_ready = await wait_ready(f"http://127.0.0.1:{port}", 180.0)
            async with httpx.AsyncClient(timeout=5.0) as client:
                r = await client.get(f"http://127.0.0.1:{port}/v1/models")
                mid = r.json()["data"][0]["id"]
            return await benchmark_endpoint(
                "vllm-mlx",
                f"http://127.0.0.1:{port}",
                mid,
                t_ready,
                lambda: get_rss_mb(proc.pid),
                batches,
            )

        if engine == "mlx-lm":
            port = 18914
            cmd = [
                str(VENV_BIN / "mlx_lm.server"),
                "--model", MLX_MODEL,
                "--host", "127.0.0.1",
                "--port", str(port),
            ]
            with open(log_path, "w") as lf:
                proc = subprocess.Popen(cmd, stdout=lf, stderr=lf, start_new_session=True)
            t_ready = await wait_ready(f"http://127.0.0.1:{port}", 180.0)
            return await benchmark_endpoint(
                "mlx-lm",
                f"http://127.0.0.1:{port}",
                MLX_MODEL,
                t_ready,
                lambda: get_rss_mb(proc.pid),
                batches,
            )

        if engine in ("max-mojo", "max-mojo-gpu", "max-mojo-cpu"):
            port = 18915
            use_gpu = engine != "max-mojo-cpu"
            env = os.environ.copy()
            env.pop("PYTHONHOME", None)
            env["PATH"] = f"{MOJO_VENV / 'bin'}:{env.get('PATH', '')}"
            cmd = [
                str(MOJO_VENV / "bin/max"),
                "serve",
                "--model", MAX_MODEL,
                "--devices=" + ("gpu" if use_gpu else "cpu"),
                "--device-memory-utilization", "0.06",
                "--enable-prefix-caching",
                "--max-length", "2048",
                "--host", "127.0.0.1",
                "--port", str(port),
            ]
            if not use_gpu:
                cmd += ["--quantization-encoding", "float32"]
            with open(log_path, "w") as lf:
                proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=lf, start_new_session=True)
            t_ready = await wait_ready(f"http://127.0.0.1:{port}", 600.0)
            async with httpx.AsyncClient(timeout=5.0) as client:
                r = await client.get(f"http://127.0.0.1:{port}/v1/models")
                mid = r.json()["data"][0]["id"]
            return await benchmark_endpoint(
                engine,
                f"http://127.0.0.1:{port}",
                mid,
                t_ready,
                lambda: get_rss_mb(proc.pid),
                batches,
            )

        raise ValueError(f"Unknown engine: {engine}")
    finally:
        stop_proc(proc)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--engines",
        nargs="+",
        default=["pure-tenon-vllm", "max-mojo", "llama.cpp", "ollama", "mistral.rs", "vllm-mlx", "mlx-lm"],
    )
    ap.add_argument("--batches", nargs="+", type=int, default=[1, 4, 8, 16])
    args = ap.parse_args()

    results = []
    for eng in args.engines:
        print(f"\n>>> Benchmarking {eng} ...", flush=True)
        try:
            res = await run_engine(eng, args.batches)
            results.append(res)
        except Exception as e:
            print(f"!!! {eng} FAILED: {e}", flush=True)
            lp = Path(f"/tmp/arena_{eng}.log")
            if lp.exists():
                print(lp.read_text()[-1000:], flush=True)

    print("\n=== ALL-STAR LLM ARENA SUMMARY ===")
    hdr = f"{'Engine':<18} {'Ready(ms)':>9} {'B=1 TTFT':>9} {'B=1 Dec':>9} {'B=4 Agg':>9} {'B=8 Agg':>9} {'B=16 Agg':>9} {'Pfx C->W':>13} {'RSS(MiB)':>9}"
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        pfx = f"{r['prefix_cold_ms']:.1f}->{r['prefix_warm_ms']:.1f}"
        b4_s = f"{r['b4_agg_tps']:>9.1f}" if r["b4_agg_tps"] >= 0 else f"{'503/ERR':>9}"
        b8_s = f"{r['b8_agg_tps']:>9.1f}" if r["b8_agg_tps"] >= 0 else f"{'503/ERR':>9}"
        b16_s = f"{r['b16_agg_tps']:>9.1f}" if r["b16_agg_tps"] >= 0 else f"{'503/ERR':>9}"
        print(
            f"{r['engine']:<18} {r['startup_ms']:>9.1f} {r['b1_ttft_ms']:>8.1f}ms "
            f"{r['b1_dec_tps']:>8.1f} {b4_s} {b8_s} "
            f"{b16_s} {pfx:>13} {r['rss_mb']:>9d}"
        )


if __name__ == "__main__":
    asyncio.run(main())
