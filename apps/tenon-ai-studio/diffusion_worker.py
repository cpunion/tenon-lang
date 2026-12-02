#!/usr/bin/env python3
"""
apps/tenon-ai-studio/diffusion_worker.py
Persistent Apple Silicon MPS / CUDA / CPU Stable Diffusion Image Generation Worker
Called by the pure-Tenon AI Studio server (`POST /v1/images/generations`) over localhost HTTP.

Model: stabilityai/sd-turbo (fast 4-step 512x512 diffusion, ~1.0s/image on Apple Silicon MPS!).
"""
import argparse
import base64
import io
import json
import os
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import torch
from diffusers import AutoPipelineForText2Image

PIPE = None
DEVICE = "cpu"
MODEL_ID = "stabilityai/sd-turbo"
GEN_COUNT = 0


def load_pipeline(model_id: str):
    global PIPE, DEVICE, MODEL_ID
    MODEL_ID = model_id
    if torch.backends.mps.is_available():
        DEVICE = "mps"
        dtype = torch.float16
    elif torch.cuda.is_available():
        DEVICE = "cuda"
        dtype = torch.float16
    else:
        DEVICE = "cpu"
        dtype = torch.float32

    t0 = time.perf_counter()
    print(f"[diffusion-worker] Loading {model_id} on device={DEVICE} dtype={dtype} ...", flush=True)
    pipe = AutoPipelineForText2Image.from_pretrained(
        model_id,
        torch_dtype=dtype,
        variant="fp16" if dtype == torch.float16 else None,
    )
    pipe = pipe.to(DEVICE)
    pipe.set_progress_bar_config(disable=True)
    # Warm up 1 tiny pass on MPS so first user generation is fast
    if DEVICE == "mps":
        _ = pipe("warmup", num_inference_steps=1, guidance_scale=0.0, width=256, height=256).images[0]
    PIPE = pipe
    dt = time.perf_counter() - t0
    print(f"[diffusion-worker] Ready on {DEVICE} in {dt:.2f}s", flush=True)


class WorkerHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        print(f"[diffusion-worker] {self.address_string()} - {fmt % args}", flush=True)

    def _send_json(self, code: int, obj: dict):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._send_json(200, {
                "status": "ok",
                "model": MODEL_ID,
                "device": DEVICE,
                "generated": GEN_COUNT,
            })
        else:
            self._send_json(404, {"error": "not found"})

    def do_POST(self):
        global GEN_COUNT
        if self.path != "/generate":
            self._send_json(404, {"error": "not found"})
            return
        cl = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(cl) if cl > 0 else b"{}"
        try:
            req = json.loads(raw.decode("utf-8"))
        except Exception as e:
            self._send_json(400, {"error": f"bad json: {e}"})
            return

        prompt = str(req.get("prompt", "futuristic glass museum gallery, architectural daylight"))[:500]
        width = max(256, min(768, int(req.get("width", 512)) // 8 * 8))
        height = max(256, min(768, int(req.get("height", 512)) // 8 * 8))
        steps = max(1, min(8, int(req.get("steps", 4))))
        seed = req.get("seed")

        gen = None
        if seed is not None:
            gen = torch.Generator(device=DEVICE if DEVICE != "mps" else "cpu").manual_seed(int(seed))

        t0 = time.perf_counter()
        with torch.inference_mode():
            img = PIPE(
                prompt=prompt,
                num_inference_steps=steps,
                guidance_scale=0.0,
                width=width,
                height=height,
                generator=gen,
            ).images[0]
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        png_bytes = buf.getvalue()
        dt_ms = int((time.perf_counter() - t0) * 1000)
        GEN_COUNT += 1

        out_path = req.get("save_path")
        if out_path:
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            with open(out_path, "wb") as f:
                f.write(png_bytes)

        self._send_json(200, {
            "ok": True,
            "model": MODEL_ID,
            "device": DEVICE,
            "width": width,
            "height": height,
            "steps": steps,
            "latency_ms": dt_ms,
            "bytes": len(png_bytes),
            "b64_json": base64.b64encode(png_bytes).decode("ascii"),
        })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8096)
    ap.add_argument("--model", default=os.environ.get("TENON_DIFFUSION_MODEL", "stabilityai/sd-turbo"))
    args = ap.parse_args()
    load_pipeline(args.model)
    srv = HTTPServer((args.host, args.port), WorkerHandler)
    print(f"[diffusion-worker] Listening on http://{args.host}:{args.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
