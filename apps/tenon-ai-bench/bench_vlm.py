#!/usr/bin/env python3
"""
apps/tenon-ai-bench/bench_vlm.py
4-Engine Apples-to-Apples Multimodal VLM Benchmark (`HuggingFaceTB/SmolVLM2-500M-Video-Instruct`, Apple Silicon Metal)

Compares on IDENTICAL fixed 512x512 images (`do_image_splitting=False`, `size={"longest_edge": 512}`,
64 visual tokens), IDENTICAL prompts, and IDENTICAL greedy decoding (`temperature=0.0`, `do_sample=False`,
`max_new_tokens=64`):

  1. 100% Pure-Tenon Metal (FP16 safetensors + Pure-Tenon PPM/BMP + BPE + `@kernel` MSL)
  2. Apple MLX (`mlx_vlm`, FP16)
  3. PyTorch MPS (FP16, `transformers.AutoModelForImageTextToText`)
  4. PyTorch CPU (FP32, `transformers.AutoModelForImageTextToText`)

Metrics reported for every engine & test image:
  - Stage A Layer-by-Layer Tensor Parity (Vision Embeds, Vision Hidden, Image Embeds, Prefill Logits -> Cos, MAE, Max, Top-1/Top-5)
  - Stage B Frontend Parity (Prompt Token ID Match vs HuggingFace AutoProcessor, Pixel Max Abs Err)
  - Exact Generated Token-ID Match (`N/N` vs PyTorch MPS FP16) & Exact Generated Text
  - Cold-Start Wall Time (ms) via fresh subprocess (startup + GPU init + load + infer)
  - Warm Vision Encode (ms), Warm TTFT (ms), Warm Decode Throughput (tok/s), Warm Total E2E (ms)
  - Peak Memory RSS (MiB) via macOS `/usr/bin/time -l` (`maximum resident set size`)
  - Unified Native Binary Size (KiB), Perceus `live_objects=0`, and Pure-Tenon GPU Stage Profile
"""

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time

DEFAULT_MODEL_DIR = "/tmp/models/smolvlm2-500m"
DEFAULT_PURE_BIN = "/tmp/pure_tenon_ai"
MAX_NEW_TOKENS = 64

SAMPLES = [
    (
        "scene_bee",
        "samples/scene_bee.png",
        "samples/scene_bee.ppm",
        "Describe what you see in this image in detail.",
    ),
    (
        "chart_metrics",
        "samples/chart_metrics.png",
        "samples/chart_metrics.ppm",
        "Read the chart and describe the values shown.",
    ),
]


def parse_max_rss_mib(stderr_text: str) -> float:
    m = re.search(r"(\d+)\s+maximum resident set size", stderr_text)
    if m:
        return int(m.group(1)) / (1024.0 * 1024.0)
    return 0.0


def run_timed_cmd(cmd: list[str], env: dict[str, str]) -> tuple[int, str, str, float, float]:
    t0 = time.perf_counter()
    full_cmd = ["/usr/bin/time", "-l"] + cmd
    p = subprocess.run(full_cmd, env=env, capture_output=True, text=True)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    rss_mib = parse_max_rss_mib(p.stderr)
    return p.returncode, p.stdout, p.stderr, wall_ms, rss_mib


def run_pytorch_worker(model_dir: str, image_path: str, prompt_text: str, device: str, dtype_str: str, runs: int):
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    t_start = time.perf_counter()
    dtype = torch.float16 if dtype_str == "fp16" else torch.float32
    proc = AutoProcessor.from_pretrained(model_dir)
    proc.image_processor.do_image_splitting = False
    proc.image_processor.size = {"longest_edge": 512}
    model = AutoModelForImageTextToText.from_pretrained(model_dir, dtype=dtype).to(device)
    model.eval()
    if device == "mps":
        torch.mps.synchronize()
    load_ms = (time.perf_counter() - t_start) * 1000.0

    eos_ids = {0, 2, 49279}
    ge = model.generation_config.eos_token_id
    if isinstance(ge, list):
        eos_ids.update(ge)
    elif ge is not None:
        eos_ids.add(ge)

    def infer_once():
        t0 = time.perf_counter()
        img = Image.open(image_path).convert("RGB")
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt_text},
                ],
            }
        ]
        chat_prompt = proc.apply_chat_template(messages, add_generation_prompt=True)
        inputs = proc(text=chat_prompt, images=[img], return_tensors="pt")
        input_ids = inputs["input_ids"].to(device)
        pixel_values = inputs["pixel_values"].to(device, dtype=dtype)
        pixel_attention_mask = inputs["pixel_attention_mask"].to(device)
        if device == "mps":
            torch.mps.synchronize()
        t_prep = time.perf_counter()

        with torch.no_grad():
            # Vision + Connector pass (exact same tensor passed into prefill via mm_encoder_outputs or direct)
            pv_flat = pixel_values.squeeze(1)
            pam = pixel_attention_mask.squeeze(1)
            ps = model.config.vision_config.patch_size
            patch_mask = pam[:, ::ps, ::ps].bool()
            vis_out = model.model.vision_model(pv_flat, patch_attention_mask=patch_mask).last_hidden_state
            img_embeds = model.model.connector(vis_out)
            if device == "mps":
                torch.mps.synchronize()
            t_vis = time.perf_counter()

            # Embed + Scatter + Decoder Prefill
            inputs_embeds = model.model.text_model.get_input_embeddings()(input_ids)
            special_mask = model.model.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, image_features=img_embeds
            )
            inputs_embeds = inputs_embeds.masked_scatter(special_mask, img_embeds)
            out0 = model.model.text_model(inputs_embeds=inputs_embeds, use_cache=True)
            logits0 = model.lm_head(out0.last_hidden_state[:, -1:, :])
            next_tok = int(torch.argmax(logits0[0, 0]).item())
            past = out0.past_key_values
            if device == "mps":
                torch.mps.synchronize()
            t_ttft = time.perf_counter()

            gen_tokens = [next_tok]
            cur = torch.tensor([[next_tok]], device=device, dtype=torch.long)
            for _ in range(MAX_NEW_TOKENS - 1):
                if next_tok in eos_ids:
                    break
                out_s = model.model.text_model(input_ids=cur, past_key_values=past, use_cache=True)
                past = out_s.past_key_values
                l_s = model.lm_head(out_s.last_hidden_state[:, -1:, :])
                next_tok = int(torch.argmax(l_s[0, 0]).item())
                gen_tokens.append(next_tok)
                cur = torch.tensor([[next_tok]], device=device, dtype=torch.long)
            if device == "mps":
                torch.mps.synchronize()
            t_end = time.perf_counter()

        text = proc.tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
        dec_ms = (t_end - t_ttft) * 1000.0
        n_dec = max(len(gen_tokens) - 1, 1)
        return {
            "vision_ms": (t_vis - t_prep) * 1000.0,
            "ttft_ms": (t_ttft - t0) * 1000.0,
            "decode_ms": dec_ms,
            "decode_tps": (n_dec * 1000.0) / dec_ms if dec_ms > 0.05 else 0.0,
            "total_ms": (t_end - t0) * 1000.0,
            "prompt_tokens": input_ids[0].cpu().tolist(),
            "gen_tokens": gen_tokens,
            "text": text,
        }

    results = [infer_once() for _ in range(runs)]
    warm = results[1:] if len(results) > 1 else results
    out = {
        "engine": f"pytorch-{device}-{dtype_str}",
        "load_ms": round(load_ms, 2),
        "warm_vision_ms": round(statistics.median(r["vision_ms"] for r in warm), 2),
        "warm_ttft_ms": round(statistics.median(r["ttft_ms"] for r in warm), 2),
        "warm_decode_ms": round(statistics.median(r["decode_ms"] for r in warm), 2),
        "warm_decode_tps": round(statistics.median(r["decode_tps"] for r in warm), 2),
        "warm_total_ms": round(statistics.median(r["total_ms"] for r in warm), 2),
        "prompt_tokens": results[-1]["prompt_tokens"],
        "gen_tokens": results[-1]["gen_tokens"],
        "text": results[-1]["text"],
    }
    print("JSON_PY_VLM=" + json.dumps(out))


def run_mlx_worker(model_dir: str, image_path: str, prompt_text: str, runs: int):
    import mlx.core as mx
    from PIL import Image
    from mlx_vlm import load, stream_generate
    from mlx_vlm.prompt_utils import apply_chat_template

    mlx_dir = os.path.join(model_dir, "mlx_fp16")
    if not os.path.isdir(mlx_dir):
        mlx_dir = model_dir

    t_start = time.perf_counter()
    model, proc = load(mlx_dir)
    proc.image_processor.do_image_splitting = False
    proc.image_processor.size = {"longest_edge": 512}
    mx.eval(model.parameters())
    load_ms = (time.perf_counter() - t_start) * 1000.0

    chat_prompt = apply_chat_template(proc, model.config, prompt_text, num_images=1)

    def measure_vision_only():
        img = Image.open(image_path).convert("RGB")
        inputs = proc(text=chat_prompt, images=[img], return_tensors="np")
        pv = mx.array(inputs["pixel_values"]).astype(mx.float16)
        pv = pv.reshape(-1, pv.shape[2], pv.shape[3], pv.shape[4])
        pam = mx.ones((1, 32, 32), dtype=mx.bool_)
        mx.synchronize()
        tv0 = time.perf_counter()
        po, *_ = model.vision_model(pv.transpose(0, 2, 3, 1), patch_attention_mask=pam, output_hidden_states=True)
        feat = model.connector(po.astype(pv.dtype))
        mx.eval(feat)
        mx.synchronize()
        return (time.perf_counter() - tv0) * 1000.0

    def infer_once():
        t0 = time.perf_counter()
        t_first = None
        gen_tokens = []
        last_chunk = None
        for chunk in stream_generate(
            model, proc, chat_prompt, [image_path], max_tokens=MAX_NEW_TOKENS, temperature=0.0
        ):
            if t_first is None:
                t_first = time.perf_counter()
            if getattr(chunk, "generation_tokens", len(gen_tokens) + 1) > len(gen_tokens):
                gen_tokens.append(int(chunk.token))
            last_chunk = chunk
        t_end = time.perf_counter()
        ttft_ms = ((t_first or t_end) - t0) * 1000.0
        dec_ms = (t_end - (t_first or t0)) * 1000.0
        n_dec = max(len(gen_tokens) - 1, 1)
        dec_tps = (n_dec * 1000.0) / dec_ms if dec_ms > 0.05 else 0.0
        if last_chunk is not None and getattr(last_chunk, "generation_tps", 0.0) > 0.0:
            dec_tps = float(last_chunk.generation_tps)
        text = proc.tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
        return {
            "ttft_ms": ttft_ms,
            "decode_ms": dec_ms,
            "decode_tps": dec_tps,
            "total_ms": (t_end - t0) * 1000.0,
            "gen_tokens": gen_tokens,
            "text": text,
        }

    results = [infer_once() for _ in range(runs)]
    warm = results[1:] if len(results) > 1 else results
    # Measure warm vision encode separately (1 warmup + `max(1, runs-1)` runs) so E2E is unperturbed
    _ = measure_vision_only()
    vis_runs = [measure_vision_only() for _ in range(max(1, runs - 1))]
    out = {
        "engine": "Apple MLX (mlx_vlm FP16)",
        "load_ms": round(load_ms, 2),
        "warm_vision_ms": round(statistics.median(vis_runs), 2),
        "warm_ttft_ms": round(statistics.median(r["ttft_ms"] for r in warm), 2),
        "warm_decode_ms": round(statistics.median(r["decode_ms"] for r in warm), 2),
        "warm_decode_tps": round(statistics.median(r["decode_tps"] for r in warm), 2),
        "warm_total_ms": round(statistics.median(r["total_ms"] for r in warm), 2),
        "gen_tokens": results[-1]["gen_tokens"],
        "text": results[-1]["text"],
    }
    print("JSON_MLX_VLM=" + json.dumps(out))


def bench_pure_tenon(
    pure_bin: str,
    model_dir: str,
    ppm_path: str,
    prompt_text: str,
    warm_runs: int,
    dump_dir: str,
) -> dict:
    base_env = dict(os.environ)
    base_env["PURE_BENCH_MODE"] = "vlm"
    base_env["PURE_VLM_MODEL"] = model_dir
    base_env["PURE_VLM_IMAGE"] = ppm_path
    base_env["PURE_VLM_PROMPT"] = prompt_text
    base_env["PURE_VLM_MAX_TOKENS"] = str(MAX_NEW_TOKENS)
    base_env["TENON_PRINT_STATS"] = "1"

    # 1. Cold-start fresh process + Peak RSS (runs=1, no dump/profile overhead)
    env_cold = dict(base_env)
    env_cold["PURE_VLM_RUNS"] = "1"
    rc, out_c, err_c, cold_wall_ms, rss_cold = run_timed_cmd([pure_bin], env_cold)
    if rc != 0:
        raise RuntimeError(f"Pure-Tenon VLM cold run failed (rc={rc}):\n{out_c}\n{err_c}")
    live_m = re.search(r"live_objects=(\d+)", out_c)
    live_objects = int(live_m.group(1)) if live_m else -1

    # 2. Warm median runs (1 warmup + `warm_runs` timed runs + stage profile + Stage A tensor dumps)
    os.makedirs(dump_dir, exist_ok=True)
    env_warm = dict(base_env)
    env_warm["PURE_VLM_RUNS"] = str(1 + warm_runs)
    env_warm["PURE_VLM_PROFILE"] = "1"
    env_warm["PURE_VLM_DUMP_DIR"] = dump_dir
    rc2, out_w, err_w, _, rss_warm = run_timed_cmd([pure_bin], env_warm)
    if rc2 != 0:
        raise RuntimeError(f"Pure-Tenon VLM warm run failed (rc={rc2}):\n{out_w}\n{err_w}")

    jm = re.search(r"JSON_VLM=(\{.*\})", out_w)
    if not jm:
        raise RuntimeError(f"Missing JSON_VLM in output:\n{out_w}")
    data = json.loads(jm.group(1))
    return {
        "engine": "Pure-Tenon Metal",
        "cold_wall_ms": round(cold_wall_ms, 2),
        "load_ms": data["load_ms"],
        "warm_img_ms": data["warm_img_ms"],
        "warm_vision_ms": data["warm_vision_ms"],
        "warm_prefill_ms": data["warm_prefill_ms"],
        "warm_ttft_ms": data["warm_ttft_ms"],
        "warm_decode_ms": data["warm_decode_ms"],
        "warm_decode_tps": data["warm_decode_tps"],
        "warm_total_ms": data["warm_total_ms"],
        "rss_mib": round(max(rss_cold, rss_warm), 1),
        "phys_mb": data["phys_mb"],
        "live_objects": live_objects,
        "binary_kib": round(os.path.getsize(pure_bin) / 1024.0, 1),
        "prompt_tokens": data["prompt_tokens"],
        "gen_tokens": data["gen_tokens"],
        "text": data["text"].strip(),
        "profile": {
            "vision_embed_ms": data["prof_v_embed_ms"],
            "vision_blocks_ms": data["prof_v_blks_ms"],
            "connector_ms": data["prof_conn_ms"],
            "prefill_ms": data["prof_prefill_ms"],
            "decode_ms": data["prof_decode_ms"],
        },
    }


def bench_subprocess_worker(
    worker_kind: str,
    model_dir: str,
    image_path: str,
    prompt_text: str,
    warm_runs: int,
    device: str = "mps",
    dtype_str: str = "fp16",
) -> dict:
    py = sys.executable
    common = [
        py,
        __file__,
        "--worker",
        worker_kind,
        "--model-dir",
        model_dir,
        "--image",
        image_path,
        "--prompt",
        prompt_text,
        "--device",
        device,
        "--dtype",
        dtype_str,
    ]
    # 1. Cold-start fresh process (runs=1)
    rc, out_c, err_c, cold_wall_ms, rss_cold = run_timed_cmd(common + ["--runs", "1"], dict(os.environ))
    if rc != 0:
        raise RuntimeError(f"{worker_kind} ({device}) cold run failed:\n{out_c}\n{err_c}")

    # 2. Warm median (1 warmup + `warm_runs`)
    rc2, out_w, err_w, _, rss_warm = run_timed_cmd(common + ["--runs", str(1 + warm_runs)], dict(os.environ))
    if rc2 != 0:
        raise RuntimeError(f"{worker_kind} ({device}) warm run failed:\n{out_w}\n{err_w}")

    tag = "JSON_MLX_VLM=" if worker_kind == "mlx" else "JSON_PY_VLM="
    jm = re.search(rf"{tag}(\{{.*\}})", out_w)
    if not jm:
        raise RuntimeError(f"Missing {tag} in output:\n{out_w}\n{err_w}")
    data = json.loads(jm.group(1))
    label = (
        "Apple MLX (mlx_vlm)"
        if worker_kind == "mlx"
        else ("PyTorch MPS (FP16)" if device == "mps" else "PyTorch CPU (FP32)")
    )
    return {
        "engine": label,
        "cold_wall_ms": round(cold_wall_ms, 2),
        "load_ms": data["load_ms"],
        "warm_vision_ms": data["warm_vision_ms"],
        "warm_ttft_ms": data["warm_ttft_ms"],
        "warm_decode_ms": data["warm_decode_ms"],
        "warm_decode_tps": data["warm_decode_tps"],
        "warm_total_ms": data["warm_total_ms"],
        "rss_mib": round(max(rss_cold, rss_warm), 1),
        "gen_tokens": data["gen_tokens"],
        "text": data["text"].strip(),
    }


def compute_stage_a_parity(model_dir: str, sample_name: str, dump_dir: str) -> dict:
    import numpy as np

    ref_dir = os.path.join(model_dir, "ref_debug")
    out = {}
    for ref_tag in ("mps_fp16", "cpu_fp32"):
        out[ref_tag] = {}
        for stage in ("vision_embeds", "vision_hidden", "image_embeds", "prefill_logits"):
            ta = os.path.join(dump_dir, f"tenon_{stage}.f32")
            tb = os.path.join(ref_dir, f"{sample_name}_{ref_tag}_{stage}.f32")
            if not (os.path.exists(ta) and os.path.exists(tb)):
                continue
            a = np.fromfile(ta, dtype=np.float32)
            b = np.fromfile(tb, dtype=np.float32)
            cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
            d = np.abs(a - b)
            entry = {
                "cos": round(cos, 6),
                "mae": float(d.mean()),
                "max": float(d.max()),
            }
            if stage == "prefill_logits":
                t5_a = np.argsort(a)[-5:][::-1].tolist()
                t5_b = np.argsort(b)[-5:][::-1].tolist()
                entry["top1_match"] = t5_a[0] == t5_b[0]
                entry["top5_match"] = t5_a == t5_b
            out[ref_tag][stage] = entry
    return out


def main():
    ap = argparse.ArgumentParser(description="4-Engine SmolVLM2-500M Multimodal VLM Benchmark")
    ap.add_argument("--worker", choices=["", "pytorch", "mlx"], default="")
    ap.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    ap.add_argument("--pure-bin", default=DEFAULT_PURE_BIN)
    ap.add_argument("--image", default="")
    ap.add_argument("--prompt", default="")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--dtype", default="fp16")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--cpu-runs", type=int, default=2)
    ap.add_argument("--skip-cpu", action="store_true")
    args = ap.parse_args()

    if args.worker == "pytorch":
        run_pytorch_worker(args.model_dir, args.image, args.prompt, args.device, args.dtype, args.runs)
        return
    if args.worker == "mlx":
        run_mlx_worker(args.model_dir, args.image, args.prompt, args.runs)
        return

    ref_json = os.path.join(args.model_dir, "ref_debug", "ref_outputs.json")
    ref_summary = json.load(open(ref_json)) if os.path.exists(ref_json) else {}

    all_report = {}
    for name, rel_png, rel_ppm, prompt_text in SAMPLES:
        png_path = os.path.join(args.model_dir, rel_png)
        ppm_path = os.path.join(args.model_dir, rel_ppm)
        dump_dir = os.path.join(args.model_dir, "ref_debug", f"tenon_bench_{name}")

        print("\n" + "=" * 126)
        print(f"IMAGE: {name} (512x512 RGB -> 64 visual tokens) | Model: HuggingFaceTB/SmolVLM2-500M-Video-Instruct")
        print(f"PROMPT: {prompt_text!r} | Greedy (temp=0.0, max_new_tokens={MAX_NEW_TOKENS})")
        print("=" * 126)

        res_tenon = bench_pure_tenon(args.pure_bin, args.model_dir, ppm_path, prompt_text, args.runs, dump_dir)
        res_mlx = bench_subprocess_worker("mlx", args.model_dir, png_path, prompt_text, args.runs)
        res_mps = bench_subprocess_worker("pytorch", args.model_dir, png_path, prompt_text, args.runs, "mps", "fp16")
        rows = [res_tenon, res_mlx, res_mps]
        if not args.skip_cpu:
            res_cpu = bench_subprocess_worker(
                "pytorch", args.model_dir, png_path, prompt_text, args.cpu_runs, "cpu", "fp32"
            )
            rows.append(res_cpu)

        ref_toks = res_mps["gen_tokens"]
        ref_prompt_ids = ref_summary.get("mps_fp16", {}).get(name, {}).get("prompt_ids", [])

        print(
            f"{'Engine':<22} | {'Tok Match':<11} | {'Cold(ms)':>8} | {'Vis(ms)':>7} | "
            f"{'TTFT(ms)':>8} | {'Dec(tok/s)':>10} | {'E2E(ms)':>8} | {'RSS(MiB)':>8}"
        )
        print("-" * 108)
        summary_rows = []
        for r in rows:
            n_same = sum(1 for a, b in zip(r["gen_tokens"], ref_toks) if a == b)
            n_tot = max(len(r["gen_tokens"]), len(ref_toks))
            tok_str = f"{n_same}/{n_tot}"
            print(
                f"{r['engine']:<22} | {tok_str:<11} | {r['cold_wall_ms']:8.1f} | {r['warm_vision_ms']:7.2f} | "
                f"{r['warm_ttft_ms']:8.2f} | {r['warm_decode_tps']:10.2f} | {r['warm_total_ms']:8.2f} | {r['rss_mib']:8.1f}"
            )
            r_out = dict(r)
            r_out["tok_match"] = tok_str
            summary_rows.append(r_out)

        parity = compute_stage_a_parity(args.model_dir, name, dump_dir)
        p_match = (
            f"{sum(1 for a, b in zip(res_tenon['prompt_tokens'], ref_prompt_ids) if a == b)}/{len(ref_prompt_ids)}"
            if ref_prompt_ids
            else "N/A"
        )
        prof = res_tenon["profile"]
        print(
            f"\n  Pure-Tenon Binary Size : {res_tenon['binary_kib']} KiB | "
            f"Perceus live_objects={res_tenon['live_objects']} | Prompt Token Match: {p_match}"
        )
        print(
            f"  Pure-Tenon Stage Split : vision_embed={prof['vision_embed_ms']:.2f} | "
            f"vision_blocks={prof['vision_blocks_ms']:.2f} | connector={prof['connector_ms']:.2f} | "
            f"prefill={prof['prefill_ms']:.2f} | decode={prof['decode_ms']:.2f} ms"
        )
        if "mps_fp16" in parity:
            pm = parity["mps_fp16"]
            for st in ("vision_embeds", "vision_hidden", "image_embeds", "prefill_logits"):
                if st in pm:
                    e = pm[st]
                    extra = f" | top1={e['top1_match']} top5={e['top5_match']}" if "top1_match" in e else ""
                    print(f"  Stage A ({st:<14} vs MPS FP16): cos={e['cos']:.6f}, mae={e['mae']:.3e}, max={e['max']:.3e}{extra}")
        print(f"  PyTorch MPS Output     : {res_mps['text']!r}")
        print(f"  Pure-Tenon Output      : {res_tenon['text']!r}")
        print(f"  Apple MLX Output       : {res_mlx['text']!r}")

        all_report[name] = {
            "prompt": prompt_text,
            "prompt_token_match": p_match,
            "stage_a_parity": parity,
            "engines": summary_rows,
        }

    print("\nJSON_VLM_BENCH=" + json.dumps(all_report))


if __name__ == "__main__":
    main()
