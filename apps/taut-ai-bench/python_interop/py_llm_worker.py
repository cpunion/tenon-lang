#!/usr/bin/env python3
"""
apps/taut-ai-bench/python_interop/py_llm_worker.py
PyTorch MPS (Apple Silicon) Llama-3.2-1B-Instruct Worker loading the EXACT SAME
`/tmp/models/v14/Llama-3.2-1B-Instruct-Q8_0.gguf` weights for an apples-to-apples
comparison against the 100% Pure-Taut Metal `@gpu.kernel` engine.

Supports:
  --bench                  Run standalone cold + warm benchmark & print JSON_METRIC
  --serve --port 18901     Serve HTTP /health & /generate for `taut_py_client.taut`
"""

import argparse
import ctypes
import json
import mmap
import os
import struct
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
import numpy as np
import torch
import torch.nn.functional as F


# =========================================================================
# Exact macOS Mach `phys_footprint` (identical metric to `metal_compute.m`!)
# =========================================================================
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
        TASK_VM_INFO = 22
        kr = lib.task_info(mach_task_self(), TASK_VM_INFO, ctypes.byref(info), ctypes.byref(count))
        if kr == 0:
            return int(info.phys_footprint // (1024 * 1024))
    except Exception:
        pass
    import resource
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // (1024 * 1024))


# =========================================================================
# Exact GGUF v3 Parser + Q8_0 Dequantizer -> PyTorch MPS FP16 Tensors
# =========================================================================
def parse_gguf(path: str):
    f = open(path, "rb")
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    magic, ver, n_tensors, n_kv = struct.unpack_from("<IIQQ", mm, 0)
    assert magic == 0x46554747, f"Invalid GGUF magic: {magic:#x}"

    def rstr(off):
        l, = struct.unpack_from("<Q", mm, off)
        return mm[off + 8 : off + 8 + l].decode("utf-8", "replace"), off + 8 + l

    def skip(off, vt):
        if vt in (0, 1, 7): return off + 1
        if vt in (2, 3): return off + 2
        if vt in (4, 5, 6): return off + 4
        if vt in (10, 11, 12): return off + 8
        if vt == 8:
            l, = struct.unpack_from("<Q", mm, off)
            return off + 8 + l
        if vt == 9:
            et, cnt = struct.unpack_from("<IQ", mm, off)
            cur = off + 12
            if et in (0, 1, 7): return cur + cnt
            if et in (2, 3): return cur + cnt * 2
            if et in (4, 5, 6): return cur + cnt * 4
            if et in (10, 11, 12): return cur + cnt * 8
            for _ in range(cnt):
                cur = skip(cur, et)
            return cur
        raise ValueError(f"Unsupported GGUF type {vt}")

    meta = {
        "n_layers": 16, "d_model": 2048, "d_ff": 8192,
        "n_heads": 32, "n_kv": 8, "rope_theta": 500000.0,
        "rms_eps": 1e-5, "bos_id": 128000, "eos_id": 128009, "alignment": 32,
    }
    vocab = []
    cur = 24
    for _ in range(n_kv):
        k, p1 = rstr(cur)
        vt, = struct.unpack_from("<I", mm, p1)
        vp = p1 + 4
        if k == "llama.block_count": meta["n_layers"], = struct.unpack_from("<I", mm, vp); cur = vp + 4
        elif k == "llama.embedding_length": meta["d_model"], = struct.unpack_from("<I", mm, vp); cur = vp + 4
        elif k == "llama.feed_forward_length": meta["d_ff"], = struct.unpack_from("<I", mm, vp); cur = vp + 4
        elif k == "llama.attention.head_count": meta["n_heads"], = struct.unpack_from("<I", mm, vp); cur = vp + 4
        elif k == "llama.attention.head_count_kv": meta["n_kv"], = struct.unpack_from("<I", mm, vp); cur = vp + 4
        elif k == "llama.rope.freq_base": meta["rope_theta"], = struct.unpack_from("<f", mm, vp); cur = vp + 4
        elif k == "llama.attention.layer_norm_rms_epsilon": meta["rms_eps"], = struct.unpack_from("<f", mm, vp); cur = vp + 4
        elif k == "tokenizer.ggml.bos_token_id": meta["bos_id"], = struct.unpack_from("<I", mm, vp); cur = vp + 4
        elif k == "tokenizer.ggml.eos_token_id": meta["eos_id"], = struct.unpack_from("<I", mm, vp); cur = vp + 4
        elif k == "general.alignment": meta["alignment"], = struct.unpack_from("<I", mm, vp); cur = vp + 4
        elif k == "tokenizer.ggml.tokens":
            et, cnt = struct.unpack_from("<IQ", mm, vp)
            tp = vp + 12
            for _ in range(cnt):
                s, tp = rstr(tp)
                vocab.append(s)
            cur = tp
        else:
            cur = skip(vp, vt)

    raw_tensors = []
    for _ in range(n_tensors):
        tname, p1 = rstr(cur)
        nd, = struct.unpack_from("<I", mm, p1)
        dims = list(struct.unpack_from(f"<{nd}Q", mm, p1 + 4))
        p2 = p1 + 4 + nd * 8
        gty, rel_off = struct.unpack_from("<IQ", mm, p2)
        raw_tensors.append((tname, dims, gty, rel_off))
        cur = p2 + 12

    align = meta["alignment"]
    data_start = ((cur + align - 1) // align) * align
    tensors = {}
    for tname, dims, gty, rel_off in raw_tensors:
        tensors[tname] = (dims, gty, data_start + rel_off)
    return f, mm, meta, vocab, tensors


def load_gguf_tensor(mm, info, device, dtype=torch.float16):
    dims, gty, off = info
    # GGUF dims are reversed relative to PyTorch row-major shape (ne0=cols, ne1=rows)
    shape = tuple(reversed(dims))
    numel = 1
    for d in shape:
        numel *= d
    if gty == 0:  # F32
        arr = np.frombuffer(mm, dtype=np.float32, count=numel, offset=off).reshape(shape).copy()
        return torch.from_numpy(arr).to(device=device, dtype=dtype)
    elif gty == 8:  # Q8_0: blocks of 34 bytes = [f16 scale (2B)][32 x int8 (32B)]
        n_blks = numel // 32
        raw = np.frombuffer(mm, dtype=np.uint8, count=n_blks * 34, offset=off).reshape(n_blks, 34)
        scales = raw[:, :2].copy().view(np.float16).astype(np.float32)  # [n_blks, 1]
        quants = raw[:, 2:].view(np.int8).astype(np.float32)           # [n_blks, 32]
        out = (quants * scales).reshape(shape)
        return torch.from_numpy(out).to(device=device, dtype=dtype)
    raise ValueError(f"Unsupported GGML type {gty}")


class PyMpsLlamaModel:
    def __init__(self, gguf_path: str, max_ctx: int = 512):
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        self.max_ctx = max_ctx
        t0 = time.perf_counter()
        f, mm, meta, vocab, tensors = parse_gguf(gguf_path)
        self.meta = meta
        self.vocab = vocab
        self.tok2id = {s: i for i, s in enumerate(vocab)}

        self.n_layers = meta["n_layers"]
        self.d_model = meta["d_model"]
        self.n_heads = meta["n_heads"]
        self.n_kv = meta["n_kv"]
        self.head_dim = self.d_model // self.n_heads
        self.n_rep = self.n_heads // self.n_kv
        self.rms_eps = meta["rms_eps"]

        self.embd = load_gguf_tensor(mm, tensors["token_embd.weight"], self.device, torch.float16)
        self.lm_head = (
            load_gguf_tensor(mm, tensors["output.weight"], self.device, torch.float16)
            if "output.weight" in tensors
            else self.embd
        )
        self.out_norm = load_gguf_tensor(mm, tensors["output_norm.weight"], self.device, torch.float32)

        # Precompute Llama-3.2 YaRN RoPE cos/sin table `[max_ctx, head_dim//2]`
        freqs_idx = torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim
        inv_freq = 1.0 / (meta["rope_theta"] ** freqs_idx)
        if "rope_freqs.weight" in tensors:
            rf = load_gguf_tensor(mm, tensors["rope_freqs.weight"], torch.device("cpu"), torch.float32)
            inv_freq = inv_freq / rf
        pos = torch.arange(max_ctx, dtype=torch.float32)
        angles = torch.outer(pos, inv_freq)
        self.rope_cos = torch.cos(angles).to(self.device, torch.float16)
        self.rope_sin = torch.sin(angles).to(self.device, torch.float16)

        self.layers = []
        for l in range(self.n_layers):
            p = f"blk.{l}."
            self.layers.append({
                "attn_norm": load_gguf_tensor(mm, tensors[p + "attn_norm.weight"], self.device, torch.float32),
                "wq": load_gguf_tensor(mm, tensors[p + "attn_q.weight"], self.device, torch.float16),
                "wk": load_gguf_tensor(mm, tensors[p + "attn_k.weight"], self.device, torch.float16),
                "wv": load_gguf_tensor(mm, tensors[p + "attn_v.weight"], self.device, torch.float16),
                "wo": load_gguf_tensor(mm, tensors[p + "attn_output.weight"], self.device, torch.float16),
                "ffn_norm": load_gguf_tensor(mm, tensors[p + "ffn_norm.weight"], self.device, torch.float32),
                "wgate": load_gguf_tensor(mm, tensors[p + "ffn_gate.weight"], self.device, torch.float16),
                "wup": load_gguf_tensor(mm, tensors[p + "ffn_up.weight"], self.device, torch.float16),
                "wdown": load_gguf_tensor(mm, tensors[p + "ffn_down.weight"], self.device, torch.float16),
            })

        self.k_cache = torch.zeros((self.n_layers, 1, self.n_kv, max_ctx, self.head_dim), dtype=torch.float16, device=self.device)
        self.v_cache = torch.zeros((self.n_layers, 1, self.n_kv, max_ctx, self.head_dim), dtype=torch.float16, device=self.device)
        mm.close()
        f.close()
        if self.device.type == "mps":
            torch.mps.synchronize()
        self.load_ms = (time.perf_counter() - t0) * 1000.0

    def encode_segment(self, raw: str):
        s = raw.replace(" ", "\u0120").replace("\n", "\u010a").replace("\t", "\u0109")
        out = []
        pos = 0
        n = len(s)
        while pos < n:
            max_l = min(24, n - pos)
            matched = -1
            mlen = 1
            for l in range(max_l, 0, -1):
                tid = self.tok2id.get(s[pos : pos + l], -1)
                if tid >= 0:
                    matched = tid
                    mlen = l
                    break
            if matched >= 0:
                out.append(matched)
            pos += mlen
        return out

    def encode_llama3_chat(self, sys_msg: str, user_msg: str):
        return (
            [128000, 128006] + self.encode_segment("system") + [128007]
            + self.encode_segment("\n\n" + sys_msg) + [128009, 128006]
            + self.encode_segment("user") + [128007]
            + self.encode_segment("\n\n" + user_msg) + [128009, 128006]
            + self.encode_segment("assistant") + [128007]
            + self.encode_segment("\n\n")
        )

    def decode_token(self, tid: int) -> str:
        if 0 <= tid < len(self.vocab):
            return self.vocab[tid].replace("\u0120", " ").replace("\u010a", "\n").replace("\u0109", "\t").replace("\u010d", "\r")
        return ""

    def _rmsnorm(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.rms_eps)
        return (xf * inv * w).to(x.dtype)

    def _apply_rope(self, x: torch.Tensor, pos: int) -> torch.Tensor:
        # Interleaved pairs `(2i, 2i+1)` matching GGUF Llama-3.2!
        seq = x.shape[2]
        c = self.rope_cos[pos : pos + seq].unsqueeze(0).unsqueeze(0)  # [1, 1, seq, hd/2]
        s = self.rope_sin[pos : pos + seq].unsqueeze(0).unsqueeze(0)
        x0 = x[..., 0::2]
        x1 = x[..., 1::2]
        o0 = x0 * c - x1 * s
        o1 = x0 * s + x1 * c
        return torch.stack((o0, o1), dim=-1).flatten(-2)

    @torch.inference_mode()
    def forward(self, tok_ids: torch.Tensor, pos: int) -> int:
        # tok_ids: [1, seq]
        seq = tok_ids.shape[1]
        x = F.embedding(tok_ids, self.embd)  # [1, seq, d]

        for l, lw in enumerate(self.layers):
            h = self._rmsnorm(x, lw["attn_norm"])
            q = F.linear(h, lw["wq"]).view(1, seq, self.n_heads, self.head_dim).transpose(1, 2)
            k = F.linear(h, lw["wk"]).view(1, seq, self.n_kv, self.head_dim).transpose(1, 2)
            v = F.linear(h, lw["wv"]).view(1, seq, self.n_kv, self.head_dim).transpose(1, 2)

            q = self._apply_rope(q, pos)
            k = self._apply_rope(k, pos)
            self.k_cache[l, :, :, pos : pos + seq, :] = k
            self.v_cache[l, :, :, pos : pos + seq, :] = v

            k_all = self.k_cache[l, :, :, : pos + seq, :].repeat_interleave(self.n_rep, dim=1)
            v_all = self.v_cache[l, :, :, : pos + seq, :].repeat_interleave(self.n_rep, dim=1)
            attn = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=(seq > 1))
            attn = attn.transpose(1, 2).contiguous().view(1, seq, self.d_model)
            x = x + F.linear(attn, lw["wo"])

            h2 = self._rmsnorm(x, lw["ffn_norm"])
            gate = F.silu(F.linear(h2, lw["wgate"]))
            up = F.linear(h2, lw["wup"])
            x = x + F.linear(gate * up, lw["wdown"])

        last = self._rmsnorm(x[:, -1:, :], self.out_norm)
        logits = F.linear(last, self.lm_head)
        return int(torch.argmax(logits[0, 0]).item())

    def generate(self, sys_msg: str, user_msg: str, max_tokens: int = 64):
        ptoks = self.encode_llama3_chat(sys_msg, user_msg)
        n_prompt = len(ptoks)
        t0 = time.perf_counter()
        p_tensor = torch.tensor([ptoks], dtype=torch.long, device=self.device)
        next_tok = self.forward(p_tensor, 0)
        if self.device.type == "mps":
            torch.mps.synchronize()
        t1 = time.perf_counter()
        ttft_ms = (t1 - t0) * 1000.0

        pieces = []
        gen = 0
        pos = n_prompt
        while gen < max_tokens and pos < self.max_ctx:
            if next_tok in (self.meta["eos_id"], 128001, 128009):
                break
            pieces.append(self.decode_token(next_tok))
            gen += 1
            if gen >= max_tokens:
                break
            tok_t = torch.tensor([[next_tok]], dtype=torch.long, device=self.device)
            next_tok = self.forward(tok_t, pos)
            pos += 1
        if self.device.type == "mps":
            torch.mps.synchronize()
        t2 = time.perf_counter()
        dec_ms = (t2 - t1) * 1000.0
        dec_tps = ((gen - 1) * 1000.0 / dec_ms) if (dec_ms > 0.1 and gen > 1) else 0.0
        return "".join(pieces), n_prompt, gen, ttft_ms, dec_tps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("PURE_LLAMA_MODEL", "/tmp/models/v14/Llama-3.2-1B-Instruct-Q8_0.gguf"))
    ap.add_argument("--prompt", default=os.environ.get("PURE_LLAMA_PROMPT", "In two concise sentences, explain why formal verification makes systems software safer."))
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--port", type=int, default=18901)
    args = ap.parse_args()

    sys_msg = "You are a concise and accurate computer science assistant."
    model = PyMpsLlamaModel(args.model, max_ctx=512)

    if args.serve:
        # Warmup once before serving
        model.generate(sys_msg, args.prompt, 8)

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *a):
                return

            def do_GET(self):
                if self.path == "/health":
                    body = json.dumps({"status": "ok", "load_ms": round(model.load_ms, 1), "rss_mb": get_phys_footprint_mb()}).encode()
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
                max_toks = int(req.get("max_tokens", 64))
                reply, np_, ng_, ttft, tps = model.generate(sys_msg, prompt, max_toks)
                resp = {
                    "engine": "python-mps",
                    "model": "Llama-3.2-1B-Q8_0",
                    "load_ms": round(model.load_ms, 1),
                    "ttft_ms": round(ttft, 1),
                    "decode_tps": round(tps, 1),
                    "prompt_toks": np_,
                    "gen_toks": ng_,
                    "rss_mb": get_phys_footprint_mb(),
                    "text": reply,
                }
                body = json.dumps(resp).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = HTTPServer(("127.0.0.1", args.port), Handler)
        print(f"[py_llm_worker] listening on 127.0.0.1:{args.port} (load={model.load_ms:.1f}ms, rss={get_phys_footprint_mb()}MiB)", flush=True)
        srv.serve_forever()
        return

    reply1, np1, ng1, ttft1, tps1 = model.generate(sys_msg, args.prompt, args.max_tokens)
    reply2, np2, ng2, ttft2, tps2 = model.generate(sys_msg, args.prompt, args.max_tokens)
    rss = get_phys_footprint_mb()

    print("=== PYTHON PYTORCH MPS LLAMA-3.2-1B-INSTRUCT (SAME Q8_0 GGUF -> FP16 MPS) ===")
    print(f"Device: {model.device} | PyTorch: {torch.__version__} | Layers: {model.n_layers} | Dim: {model.d_model}")
    print(f"Load (GGUF parse + Q8_0 dequant + MPS upload): {model.load_ms:.1f} ms | RSS: {rss} MiB")
    print(f"Run 1 (cold): prompt={np1} tok, gen={ng1} tok, TTFT={ttft1:.1f} ms, Decode={tps1:.1f} tok/s")
    print(f"Run 2 (warm): prompt={np2} tok, gen={ng2} tok, TTFT={ttft2:.1f} ms, Decode={tps2:.1f} tok/s")
    print(f"OUTPUT:\n{reply2}")
    print(
        "JSON_METRIC="
        + json.dumps({
            "engine": "python-mps",
            "model": "Llama-3.2-1B-Q8_0",
            "load_ms": round(model.load_ms, 1),
            "ttft_ms": round(ttft2, 1),
            "decode_tps": round(tps2, 1),
            "prompt_toks": np2,
            "gen_toks": ng2,
            "rss_mb": rss,
        })
    )


if __name__ == "__main__":
    main()
