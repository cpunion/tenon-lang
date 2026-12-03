#!/usr/bin/env python3
"""
apps/tenon-ai-bench/export_vlm.py
Stage 0 & Stage A Preparation for 100% Pure-Tenon SmolVLM2-500M-Video-Instruct:
  1. Ensures HuggingFaceTB/SmolVLM2-500M-Video-Instruct is downloaded into /tmp/models/smolvlm2-500m/
  2. Exports clean FP16 safetensors (`smolvlm2_500m_f16.safetensors`, ~1.015 GB) preserving
     exact HuggingFace tensor names & shapes for zero-copy Apple Silicon Metal mmap + MMA.
  3. Prepares an MLX-ready FP16 directory (`mlx_fp16/`) with symlinks to config/tokenizer and
     `model.safetensors -> ../smolvlm2_500m_f16.safetensors`.
  4. Prepares TWO fixed, deterministic 512x512 RGB test images (BOTH `.png` AND `.ppm` with
     bit-identical RGB pixel values):
       - `samples/scene_bee.png` / `.ppm`: Real natural photograph (official SmolVLM HF demo bee on flower)
       - `samples/chart_metrics.png` / `.ppm`: Crisp labeled bar chart with readable values for OCR/reasoning
  5. Captures Stage A reference debug dumps (PyTorch MPS FP16 & PyTorch CPU FP32) into
     `/tmp/models/smolvlm2-500m/ref_debug/` for exact layer-by-layer parity verification:
       - `pixel_values.f32` (`[3, 512, 512]`)
       - `input_ids.json`
       - `vision_embeds.f32`, `vision_hidden.f32` (`[1024, 768]`)
       - `image_embeds.f32` (`[64, 960]`)
       - `prefill_logits.f32` (`[49280]`)
       - `ref_outputs.json` (generated token IDs & text for MPS FP16 and CPU FP32 on both images)
"""

import argparse
import json
import os
import struct
import urllib.request
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from safetensors import safe_open
from safetensors.torch import save_file

DEFAULT_MODEL_DIR = "/tmp/models/smolvlm2-500m"
REPO_ID = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
BEE_URL = "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/bee.jpg"

PROMPTS = {
    "scene_bee": "Describe what you see in this image in detail.",
    "chart_metrics": "Read the chart and describe the values shown.",
}


def ensure_model_downloaded(model_dir: str) -> None:
    os.makedirs(model_dir, exist_ok=True)
    if os.path.exists(os.path.join(model_dir, "model.safetensors")) and os.path.exists(
        os.path.join(model_dir, "tokenizer.json")
    ):
        print(f"[export_vlm] Model already present in {model_dir}")
        return
    from huggingface_hub import snapshot_download

    print(f"[export_vlm] Downloading {REPO_ID} to {model_dir}...")
    snapshot_download(
        repo_id=REPO_ID,
        local_dir=model_dir,
        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja", "*.model"],
    )


def export_fp16_safetensors(model_dir: str, force: bool = False) -> str:
    src_path = os.path.join(model_dir, "model.safetensors")
    dst_path = os.path.join(model_dir, "smolvlm2_500m_f16.safetensors")
    if os.path.exists(dst_path) and not force:
        print(f"[export_vlm] FP16 safetensors already exists: {dst_path} ({os.path.getsize(dst_path)/1e6:.2f} MB)")
    else:
        print(f"[export_vlm] Converting {src_path} (F32) -> {dst_path} (F16)...")
        tensors = {}
        with safe_open(src_path, framework="pt", device="cpu") as f:
            for k in f.keys():
                t = f.get_tensor(k)
                tensors[k] = t.to(torch.float16).contiguous()
        save_file(tensors, dst_path)
        print(
            f"[export_vlm] Saved {len(tensors)} FP16 tensors to {dst_path} "
            f"({os.path.getsize(dst_path)/1e6:.2f} MB)"
        )

    # Create MLX FP16 mirror directory so mlx_vlm loads native FP16 weights cleanly
    mlx_dir = os.path.join(model_dir, "mlx_fp16")
    os.makedirs(mlx_dir, exist_ok=True)
    for fn in os.listdir(model_dir):
        src = os.path.join(model_dir, fn)
        if not os.path.isfile(src):
            continue
        if fn in ("model.safetensors", "smolvlm2_500m_f16.safetensors"):
            continue
        dst = os.path.join(mlx_dir, fn)
        if os.path.lexists(dst):
            os.remove(dst)
        os.symlink(src, dst)
    mlx_weights = os.path.join(mlx_dir, "model.safetensors")
    if os.path.lexists(mlx_weights):
        os.remove(mlx_weights)
    os.symlink(dst_path, mlx_weights)
    return dst_path


def write_ppm_p6(img: Image.Image, path: str) -> None:
    rgb = img.convert("RGB")
    w, h = rgb.size
    header = f"P6\n{w} {h}\n255\n".encode("ascii")
    with open(path, "wb") as f:
        f.write(header)
        f.write(rgb.tobytes())


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = (
        [
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
        ]
        if bold
        else [
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
        ]
    )
    for fp in candidates:
        if os.path.exists(fp):
            return ImageFont.truetype(fp, size)
    return ImageFont.load_default()


def build_chart_image() -> Image.Image:
    """Deterministic 512x512 high-contrast bar chart for OCR & quantitative VLM reasoning."""
    W, H = 512, 512
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    font_title = load_font(26, bold=True)
    font_sub = load_font(16, bold=False)
    font_label = load_font(20, bold=True)
    font_val = load_font(20, bold=True)
    font_axis = load_font(15, bold=False)

    # Title
    draw.text((42, 24), "Quarterly Revenue (USD Millions)", fill=(20, 28, 45), font=font_title)
    draw.text((42, 58), "FY 2025 Product Performance Summary", fill=(95, 105, 120), font=font_sub)

    # Plot area
    left, right, top, bottom = 78, 478, 108, 430
    max_val = 100

    # Horizontal gridlines & Y-axis labels
    for yv in [0, 20, 40, 60, 80, 100]:
        y = int(bottom - (yv / max_val) * (bottom - top))
        color = (60, 65, 75) if yv == 0 else (218, 222, 230)
        width = 2 if yv == 0 else 1
        draw.line([(left, y), (right, y)], fill=color, width=width)
        draw.text((28, y - 9), f"{yv:3d}", fill=(55, 65, 80), font=font_axis)

    # Y-axis line
    draw.line([(left, top), (left, bottom)], fill=(60, 65, 75), width=2)

    bars = [
        ("Q1", 40, (46, 125, 210)),
        ("Q2", 65, (42, 168, 118)),
        ("Q3", 85, (235, 138, 38)),
        ("Q4", 95, (210, 66, 78)),
    ]
    n_bars = len(bars)
    slot_w = (right - left) / n_bars
    bar_w = 62

    for idx, (lbl, val, col) in enumerate(bars):
        cx = int(left + (idx + 0.5) * slot_w)
        x0 = cx - bar_w // 2
        x1 = cx + bar_w // 2
        y0 = int(bottom - (val / max_val) * (bottom - top))
        draw.rectangle([x0, y0, x1, bottom], fill=col, outline=(30, 35, 45), width=2)
        # Value label above bar
        val_txt = str(val)
        bbox = draw.textbbox((0, 0), val_txt, font=font_val)
        tw = bbox[2] - bbox[0]
        draw.text((cx - tw // 2, y0 - 28), val_txt, fill=(20, 25, 35), font=font_val)
        # X-axis label below bar
        lbbox = draw.textbbox((0, 0), lbl, font=font_label)
        lw = lbbox[2] - lbbox[0]
        draw.text((cx - lw // 2, bottom + 12), lbl, fill=(25, 30, 40), font=font_label)

    # Footer border
    draw.rectangle([12, 12, W - 13, H - 13], outline=(210, 215, 224), width=2)
    return img


def prepare_sample_images(model_dir: str, force: bool = False) -> dict[str, dict[str, str]]:
    samples_dir = os.path.join(model_dir, "samples")
    os.makedirs(samples_dir, exist_ok=True)
    out = {}

    # Image 1: Natural photograph (official HF SmolVLM bee-on-flower photo, center-cropped & resized to 512x512)
    bee_raw = os.path.join(samples_dir, "bee_raw.jpg")
    bee_png = os.path.join(samples_dir, "scene_bee.png")
    bee_ppm = os.path.join(samples_dir, "scene_bee.ppm")
    if force or not (os.path.exists(bee_png) and os.path.exists(bee_ppm)):
        if not os.path.exists(bee_raw):
            print(f"[export_vlm] Downloading natural test photo {BEE_URL}...")
            req = urllib.request.Request(BEE_URL, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                with open(bee_raw, "wb") as f:
                    f.write(r.read())
        raw_img = Image.open(bee_raw).convert("RGB")
        w, h = raw_img.size
        side = min(w, h)
        left = (w - side) // 2
        top = (h - side) // 2
        cropped = raw_img.crop((left, top, left + side, top + side))
        img512 = cropped.resize((512, 512), Image.Resampling.LANCZOS)
        img512.save(bee_png)
        write_ppm_p6(img512, bee_ppm)
        print(f"[export_vlm] Saved 512x512 natural scene: {bee_png} & {bee_ppm}")
    out["scene_bee"] = {"png": bee_png, "ppm": bee_ppm, "prompt": PROMPTS["scene_bee"]}

    # Image 2: Deterministic labeled bar chart (512x512)
    chart_png = os.path.join(samples_dir, "chart_metrics.png")
    chart_ppm = os.path.join(samples_dir, "chart_metrics.ppm")
    if force or not (os.path.exists(chart_png) and os.path.exists(chart_ppm)):
        chart_img = build_chart_image()
        chart_img.save(chart_png)
        write_ppm_p6(chart_img, chart_ppm)
        print(f"[export_vlm] Saved 512x512 chart image: {chart_png} & {chart_ppm}")
    out["chart_metrics"] = {"png": chart_png, "ppm": chart_ppm, "prompt": PROMPTS["chart_metrics"]}

    # Verify bit-identical RGB pixels between PNG and PPM for both samples
    for name, info in out.items():
        a = np.array(Image.open(info["png"]).convert("RGB"))
        b = np.array(Image.open(info["ppm"]).convert("RGB"))
        assert a.shape == (512, 512, 3) and np.array_equal(a, b), f"PNG/PPM mismatch for {name}"
    return out


def capture_reference_dumps(model_dir: str, samples: dict[str, dict[str, str]], max_new_tokens: int = 64) -> None:
    from transformers import AutoModelForImageTextToText, AutoProcessor

    ref_dir = os.path.join(model_dir, "ref_debug")
    os.makedirs(ref_dir, exist_ok=True)

    proc = AutoProcessor.from_pretrained(model_dir)
    proc.image_processor.do_image_splitting = False
    proc.image_processor.size = {"longest_edge": 512}

    summary = {}
    for run_tag, device, dtype in [
        ("mps_fp16", "mps", torch.float16),
        ("cpu_fp32", "cpu", torch.float32),
    ]:
        print(f"\n[export_vlm] Capturing PyTorch reference ({run_tag})...")
        model = AutoModelForImageTextToText.from_pretrained(model_dir, dtype=dtype).to(device)
        model.eval()
        summary[run_tag] = {}

        for name, info in samples.items():
            img = Image.open(info["png"]).convert("RGB")
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": info["prompt"]},
                    ],
                }
            ]
            chat_prompt = proc.apply_chat_template(messages, add_generation_prompt=True)
            inputs = proc(text=chat_prompt, images=[img], return_tensors="pt")
            input_ids = inputs["input_ids"].to(device)
            pixel_values = inputs["pixel_values"].to(device, dtype=dtype)
            pixel_attention_mask = inputs["pixel_attention_mask"].to(device)

            with torch.no_grad():
                # 1. Exact Vision Encoder + Connector intermediates
                pv_flat = pixel_values.squeeze(1)  # [1, 3, 512, 512]
                pam = pixel_attention_mask.squeeze(1)  # [1, 512, 512]
                patch_size = model.config.vision_config.patch_size
                patch_mask = pam[:, ::patch_size, ::patch_size].bool()
                vis_emb = model.model.vision_model.embeddings(pv_flat, patch_mask)
                vis_out = model.model.vision_model(pv_flat, patch_attention_mask=patch_mask).last_hidden_state
                img_embeds = model.model.connector(vis_out)

                # 2. First-step Prefill Logits & Greedy Autoregressive Decode
                out0 = model(
                    input_ids=input_ids,
                    pixel_values=pixel_values,
                    pixel_attention_mask=pixel_attention_mask,
                    use_cache=True,
                )
                logits0 = out0.logits[0, -1].float().cpu().numpy()
                past = out0.past_key_values
                next_tok = int(np.argmax(logits0))
                gen_tokens = [next_tok]
                eos_id = model.generation_config.eos_token_id
                if isinstance(eos_id, list):
                    eos_ids = set(eos_id)
                else:
                    eos_ids = {eos_id}
                eos_ids.update({0, 2, 49279})

                cur = torch.tensor([[next_tok]], device=device, dtype=torch.long)
                for _ in range(max_new_tokens - 1):
                    if next_tok in eos_ids:
                        break
                    out_s = model(input_ids=cur, past_key_values=past, use_cache=True)
                    past = out_s.past_key_values
                    next_tok = int(torch.argmax(out_s.logits[0, -1]).item())
                    gen_tokens.append(next_tok)
                    cur = torch.tensor([[next_tok]], device=device, dtype=torch.long)

                if device == "mps":
                    torch.mps.synchronize()

            gen_text = proc.tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
            print(f"  [{run_tag}] {name}: prompt_len={input_ids.shape[1]}, gen_len={len(gen_tokens)}")
            print(f"    text: {gen_text!r}")

            prefix = os.path.join(ref_dir, f"{name}_{run_tag}")
            inputs["pixel_values"][0, 0].float().cpu().numpy().astype(np.float32).tofile(f"{prefix}_pixel_values.f32")
            vis_emb[0].float().cpu().numpy().astype(np.float32).tofile(f"{prefix}_vision_embeds.f32")
            vis_out[0].float().cpu().numpy().astype(np.float32).tofile(f"{prefix}_vision_hidden.f32")
            img_embeds[0].float().cpu().numpy().astype(np.float32).tofile(f"{prefix}_image_embeds.f32")
            logits0.astype(np.float32).tofile(f"{prefix}_prefill_logits.f32")

            top5_idx = np.argsort(logits0)[-5:][::-1].tolist()
            top5_val = [float(logits0[i]) for i in top5_idx]

            summary[run_tag][name] = {
                "prompt": info["prompt"],
                "chat_prompt": chat_prompt,
                "prompt_ids": input_ids[0].cpu().tolist(),
                "gen_tokens": gen_tokens,
                "gen_text": gen_text,
                "top5_idx": top5_idx,
                "top5_val": top5_val,
                "vision_hidden_shape": list(vis_out[0].shape),
                "image_embeds_shape": list(img_embeds[0].shape),
            }

        del model
        if device == "mps":
            torch.mps.empty_cache()

    ref_json = os.path.join(ref_dir, "ref_outputs.json")
    with open(ref_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[export_vlm] Wrote reference summary to {ref_json}")


def main():
    ap = argparse.ArgumentParser(description="Prepare SmolVLM2-500M weights, test images, and PyTorch parity dumps")
    ap.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--skip-ref", action="store_true")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    args = ap.parse_args()

    ensure_model_downloaded(args.model_dir)
    export_fp16_safetensors(args.model_dir, force=args.force)
    samples = prepare_sample_images(args.model_dir, force=args.force)
    if not args.skip_ref:
        capture_reference_dumps(args.model_dir, samples, max_new_tokens=args.max_new_tokens)


if __name__ == "__main__":
    main()
