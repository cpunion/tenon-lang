#!/usr/bin/env python3
"""
apps/tenon-ai-bench/python_interop/py_sd_worker.py
PyTorch MPS + HuggingFace `diffusers` `stabilityai/sd-turbo` Worker loading the EXACT SAME
local FP16 safetensors snapshot for an apples-to-apples comparison against Pure-Tenon SD-Turbo.

Supports:
  --bench                  Run cold 1-step, warm 1-step, warm 4-step & print JSON_METRIC
  --serve --port 18902     Serve HTTP /health & /generate for `tenon_py_client.tn`
"""

import argparse
import ctypes
import json
import os
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
import torch
from diffusers import AutoPipelineForText2Image


def get_phys_footprint_mb() -> int:
    try:
        lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        mach_task_self = lib.mach_task_self
        mach_task_self.restype = ctypes.c_uint32

        class TaskVMInfo(ctypes.Structure):
            _fields_ = [
                ("virtual_size", ctypes.c_uint64),
                ("region_count", ctypes.c_int32),
                ("page_size", ctypes.c_int32),
                ("resident_size", ctypes.c_uint64),
                ("resident_size_peak", ctypes.c_uint64),
                ("device", ctypes.c_uint64),
                ("device_peak", ctypes.c_uint64),
                ("internal", ctypes.c_uint64),
                ("internal_peak", ctypes.c_uint64),
                ("external", ctypes.c_uint64),
                ("external_peak", ctypes.c_uint64),
                ("reusable", ctypes.c_uint64),
                ("reusable_peak", ctypes.c_uint64),
                ("purgeable_volatile_pmap", ctypes.c_uint64),
                ("purgeable_volatile_resident", ctypes.c_uint64),
                ("purgeable_volatile_virtual", ctypes.c_uint64),
                ("compressed", ctypes.c_uint64),
                ("compressed_peak", ctypes.c_uint64),
                ("compressed_lifetime", ctypes.c_uint64),
                ("phys_footprint", ctypes.c_uint64),
                ("_pad", ctypes.c_uint64 * 32),
            ]

        info = TaskVMInfo()
        count = ctypes.c_uint32(ctypes.sizeof(info) // 4)
        kr = lib.task_info(mach_task_self(), 22, ctypes.byref(info), ctypes.byref(count))
        if kr == 0:
            return int(info.phys_footprint // (1024 * 1024))
    except Exception:
        pass
    import resource
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // (1024 * 1024))


DEFAULT_SNAP = "/Users/lijie/.cache/huggingface/hub/models--stabilityai--sd-turbo/snapshots/b261bac6fd2cf515557d5d0707481eafa0485ec2"


def load_sd_pipe(model_dir: str):
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    t0 = time.perf_counter()
    pipe = AutoPipelineForText2Image.from_pretrained(
        model_dir,
        dtype=torch.float16,
        variant="fp16",
        local_files_only=True,
    )
    pipe.set_progress_bar_config(disable=True)
    pipe = pipe.to(device)
    if device == "mps":
        torch.mps.synchronize()
    load_ms = (time.perf_counter() - t0) * 1000.0
    return pipe, device, load_ms


def run_sd_step(pipe, device: str, prompt: str, steps: int, seed: int, out_path: str):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    t0 = time.perf_counter()
    with torch.inference_mode():
        img = pipe(
            prompt=prompt,
            num_inference_steps=steps,
            guidance_scale=0.0,
            width=512,
            height=512,
            generator=gen,
        ).images[0]
    if device == "mps":
        torch.mps.synchronize()
    t1 = time.perf_counter()
    img.save(out_path, format="PNG")
    t2 = time.perf_counter()
    return (t2 - t0) * 1000.0, (t1 - t0) * 1000.0, (t2 - t1) * 1000.0, os.path.getsize(out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=os.environ.get("PURE_SD_MODEL_DIR", DEFAULT_SNAP))
    ap.add_argument("--prompt", default=os.environ.get("PURE_SD_PROMPT", "A cinematic sunset over a glowing neon cyberpunk city, ultra detailed, 8k"))
    ap.add_argument("--out1", default=os.environ.get("PY_SD_OUT1", "/tmp/py_sd_1step.png"))
    ap.add_argument("--out4", default=os.environ.get("PY_SD_OUT4", "/tmp/py_sd_4step.png"))
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--port", type=int, default=18902)
    args = ap.parse_args()

    pipe, device, load_ms = load_sd_pipe(args.model_dir)

    if args.serve:
        run_sd_step(pipe, device, args.prompt, 1, 42, args.out1)

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *a):
                return

            def do_GET(self):
                if self.path == "/health":
                    body = json.dumps({"status": "ok", "load_ms": round(load_ms, 1), "rss_mb": get_phys_footprint_mb()}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self):
                clen = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(clen) if clen > 0 else b"{}"
                req = json.loads(raw.decode("utf-8", "replace"))
                prompt = req.get("prompt", args.prompt)
                steps = int(req.get("steps", 1))
                seed = int(req.get("seed", 42))
                out_p = req.get("out_path", args.out1 if steps <= 1 else args.out4)
                tot_ms, gpu_ms, png_ms, fsz = run_sd_step(pipe, device, prompt, steps, seed, out_p)
                resp = {
                    "engine": "python-mps-diffusers",
                    "model": "stabilityai/sd-turbo",
                    "steps": steps,
                    "load_ms": round(load_ms, 1),
                    "total_ms": round(tot_ms, 1),
                    "gpu_ms": round(gpu_ms, 1),
                    "png_ms": round(png_ms, 1),
                    "bytes": fsz,
                    "rss_mb": get_phys_footprint_mb(),
                    "out_path": out_p,
                }
                body = json.dumps(resp).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = HTTPServer(("127.0.0.1", args.port), Handler)
        print(f"[py_sd_worker] listening on 127.0.0.1:{args.port} (load={load_ms:.1f}ms, rss={get_phys_footprint_mb()}MiB)", flush=True)
        srv.serve_forever()
        return

    cold1_ms, cold1_gpu, cold1_png, _ = run_sd_step(pipe, device, args.prompt, 1, 42, args.out1)
    warm1_ms, warm1_gpu, warm1_png, sz1 = run_sd_step(pipe, device, args.prompt, 1, 42, args.out1)
    warm4_ms, warm4_gpu, warm4_png, sz4 = run_sd_step(pipe, device, args.prompt, 4, 42, args.out4)
    rss = get_phys_footprint_mb()

    print("=== PYTHON PYTORCH MPS + DIFFUSERS STABILITYAI/SD-TURBO (512x512 FP16) ===")
    print(f"Device: {device} | PyTorch: {torch.__version__}")
    print(f"Load (from_pretrained + .to(mps)): {load_ms:.1f} ms | RSS: {rss} MiB")
    print(f"1-step (cold): total={cold1_ms:.1f} ms (gpu={cold1_gpu:.1f}, png={cold1_png:.1f})")
    print(f"1-step (warm): total={warm1_ms:.1f} ms (gpu={warm1_gpu:.1f}, png={warm1_png:.1f}) -> {args.out1} ({sz1} B)")
    print(f"4-step (warm): total={warm4_ms:.1f} ms (gpu={warm4_gpu:.1f}, png={warm4_png:.1f}) -> {args.out4} ({sz4} B)")
    print(
        "JSON_METRIC="
        + json.dumps({
            "engine": "python-mps-diffusers",
            "model": "stabilityai/sd-turbo",
            "load_ms": round(load_ms, 1),
            "step1_cold_ms": round(cold1_ms, 1),
            "step1_ms": round(warm1_ms, 1),
            "step4_ms": round(warm4_ms, 1),
            "rss_mb": rss,
        })
    )


if __name__ == "__main__":
    main()
