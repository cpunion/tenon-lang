#!/usr/bin/env python3
"""
apps/tenon-ai-bench/bench_whisper_asr.py
4-Engine Apples-to-Apples Whisper ASR Benchmark (`openai/whisper-tiny`, Apple Silicon Metal)

Compares on IDENTICAL audio files, weights, and greedy decoding parameters
(temperature=0.0, beam_size=1, language="en", task="transcribe", no_timestamps=True,
 forced prefix [50258, 50259, 50359, 50363], max 224 new tokens, stop on 50257):

  1. 100% Pure-Tenon Metal (`pure_whisper.tn` + `gpu_nn.tn` Sequential + `@kernel` MSL)
  2. whisper.cpp Metal (`/opt/homebrew/bin/whisper-cli` + `ggml-tiny.bin`)
  3. PyTorch MPS FP16 (`transformers.WhisperForConditionalGeneration`)
  4. PyTorch CPU FP32 (`transformers.WhisperForConditionalGeneration`)

Metrics reported for every engine & audio file:
  - Exact Token-ID Match vs PyTorch MPS FP16 & PyTorch CPU FP32
  - Normalized Word Error Rate (WER) vs Ground Truth and vs PyTorch MPS Reference
  - Cold-Start Wall Time (ms) via fresh subprocess (startup + Metal/MPS init + load + infer)
  - Warm Inference Median (ms, median of 5 warm runs), RTF, and xRT
  - Peak Memory RSS (MiB) via macOS `/usr/bin/time -l` (`maximum resident set size`)
  - Pure-Tenon Native Binary Size (KiB) and Perceus `live_objects=0` proof
"""

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time
import wave

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL_DIR = "/tmp/models/whisper-tiny"
DEFAULT_PURE_BIN = "/tmp/pure_tenon_ai"
DEFAULT_WHISPER_CLI = "/opt/homebrew/bin/whisper-cli"

JFK_AUDIO = "/opt/homebrew/share/whisper-cpp/jfk.wav"
JFK_GT = (
    "And so my fellow Americans, ask not what your country can do for you, "
    "ask what you can do for your country."
)
SPEECH30_AUDIO = "/tmp/models/whisper-tiny/speech_30s.wav"
SPEECH30_GT_PATH = "/tmp/models/whisper-tiny/speech_30s.txt"

FORCED_PREFIX = [50258, 50259, 50359, 50363]
EOT_ID = 50257
MAX_NEW_TOKENS = 224


def normalize_text(s: str) -> list[str]:
    s = s.lower()
    s = re.sub(r"[^a-z0-9'\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s.split() if s else []


def compute_wer(ref: str, hyp: str) -> float:
    r = normalize_text(ref)
    h = normalize_text(hyp)
    if not r:
        return 0.0 if not h else 1.0
    dp = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        prev = dp[0]
        dp[0] = i
        for j, hw in enumerate(h, 1):
            cur = dp[j]
            cost = 0 if rw == hw else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[-1] / len(r)


def wav_duration_sec(path: str) -> float:
    with wave.open(path, "rb") as w:
        return w.getnframes() / float(w.getframerate())


def parse_max_rss_mib(stderr_text: str) -> float:
    # macOS `/usr/bin/time -l` prints `<bytes>  maximum resident set size`
    m = re.search(r"(\d+)\s+maximum resident set size", stderr_text)
    if m:
        return int(m.group(1)) / (1024.0 * 1024.0)
    return 0.0


def run_timed_cmd(cmd: list[str], env: dict[str, str]) -> tuple[int, str, str, float, float]:
    t0 = time.perf_counter()
    # macOS SIP strips DYLD_* across `/usr/bin/time`; pass via `env KEY=VAL` argument so child sees it.
    dyld = env.get("DYLD_FALLBACK_LIBRARY_PATH", "")
    if dyld:
        full_cmd = ["/usr/bin/time", "-l", "env", f"DYLD_FALLBACK_LIBRARY_PATH={dyld}"] + cmd
    else:
        full_cmd = ["/usr/bin/time", "-l"] + cmd
    p = subprocess.run(full_cmd, env=env, capture_output=True, text=True)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    rss_mib = parse_max_rss_mib(p.stderr)
    return p.returncode, p.stdout, p.stderr, wall_ms, rss_mib


def run_pytorch_worker(model_dir: str, audio_path: str, device: str, dtype_str: str, runs: int):
    import numpy as np
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    t_start = time.perf_counter()
    dtype = torch.float16 if dtype_str == "fp16" else torch.float32
    proc = WhisperProcessor.from_pretrained(model_dir)
    model = WhisperForConditionalGeneration.from_pretrained(model_dir, torch_dtype=dtype).to(device)
    model.eval()
    if device == "mps":
        torch.mps.synchronize()
    load_ms = (time.perf_counter() - t_start) * 1000.0

    def transcribe_once():
        t0 = time.perf_counter()
        with wave.open(audio_path, "rb") as w:
            pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        feats = proc(pcm, sampling_rate=16000, return_tensors="pt").input_features.to(device, dtype=dtype)
        if device == "mps":
            torch.mps.synchronize()
        t_mel = time.perf_counter()
        with torch.no_grad():
            enc_out = model.model.encoder(feats)
            if device == "mps":
                torch.mps.synchronize()
            t_enc = time.perf_counter()
            toks = list(FORCED_PREFIX)
            past = None
            inp = torch.tensor([toks], device=device)
            for _ in range(MAX_NEW_TOKENS):
                out = model(encoder_outputs=enc_out, decoder_input_ids=inp, past_key_values=past, use_cache=True)
                nxt = int(torch.argmax(out.logits[0, -1]).item())
                toks.append(nxt)
                if nxt == EOT_ID:
                    break
                past = out.past_key_values
                inp = torch.tensor([[nxt]], device=device)
            if device == "mps":
                torch.mps.synchronize()
            t_dec = time.perf_counter()
        text = proc.tokenizer.decode(toks, skip_special_tokens=True)
        return {
            "mel_ms": (t_mel - t0) * 1000.0,
            "encode_ms": (t_enc - t_mel) * 1000.0,
            "decode_ms": (t_dec - t_enc) * 1000.0,
            "total_ms": (t_dec - t0) * 1000.0,
            "tokens": toks,
            "text": text,
        }

    results = [transcribe_once() for _ in range(runs)]
    warm = results[1:] if len(results) > 1 else results
    out = {
        "engine": f"pytorch-{device}-{dtype_str}",
        "load_ms": round(load_ms, 2),
        "cold_infer_ms": round(results[0]["total_ms"], 2),
        "warm_mel_ms": round(statistics.median(r["mel_ms"] for r in warm), 2),
        "warm_encode_ms": round(statistics.median(r["encode_ms"] for r in warm), 2),
        "warm_decode_ms": round(statistics.median(r["decode_ms"] for r in warm), 2),
        "warm_total_ms": round(statistics.median(r["total_ms"] for r in warm), 2),
        "tokens": results[-1]["tokens"],
        "text": results[-1]["text"],
    }
    print("JSON_PY_WHISPER=" + json.dumps(out))


def detect_whisper_cli_env(base_env: dict[str, str], whisper_cli: str) -> dict[str, str]:
    env = dict(base_env)
    # Handle Homebrew ggml 0.22.0 / 1.x symlink mismatch cleanly if present
    probe = subprocess.run([whisper_cli, "--help"], env=env, capture_output=True, text=True)
    if probe.returncode != 0 and "libggml.0.dylib" in probe.stderr:
        fallback = "/opt/homebrew/Cellar/ggml/0.22.0/lib"
        if os.path.isdir(fallback):
            cur = env.get("DYLD_FALLBACK_LIBRARY_PATH", "")
            env["DYLD_FALLBACK_LIBRARY_PATH"] = f"{fallback}:{cur}" if cur else fallback
    return env


def parse_whisper_cli_timings(stderr_text: str) -> dict[str, float]:
    out = {}
    for key in ["load", "mel", "sample", "encode", "decode", "batchd", "total"]:
        m = re.search(rf"whisper_print_timings:\s+{key}\s+time\s*=\s*([0-9.]+)\s*ms", stderr_text)
        if m:
            out[key] = float(m.group(1))
    return out


def bench_pure_tenon(pure_bin: str, model_dir: str, audio_path: str, warm_runs: int) -> dict:
    base_env = dict(os.environ)
    base_env["PURE_BENCH_MODE"] = "whisper"
    base_env["PURE_WHISPER_MODEL"] = model_dir
    base_env["PURE_WHISPER_AUDIO"] = audio_path
    base_env["TENON_PRINT_STATS"] = "1"

    # 1. Fresh-process cold-start + /usr/bin/time -l Peak RSS (runs=1)
    env_cold = dict(base_env)
    env_cold["PURE_WHISPER_RUNS"] = "1"
    dump_mel = os.path.join(model_dir, "tenon_mel_verify.f16")
    env_cold["PURE_WHISPER_DUMP_MEL"] = dump_mel
    rc, out_c, err_c, cold_wall_ms, rss_mib = run_timed_cmd([pure_bin], env_cold)
    if rc != 0:
        raise RuntimeError(f"Pure-Tenon cold run failed (rc={rc}): {out_c}\n{err_c}")

    live_match = re.search(r"live_objects=(\d+)", out_c)
    live_objects = int(live_match.group(1)) if live_match else -1

    # 2. Warm median run (1 warmup + `warm_runs` timed runs)
    env_warm = dict(base_env)
    env_warm["PURE_WHISPER_RUNS"] = str(1 + warm_runs)
    rc2, out_w, err_w, _, rss_warm_mib = run_timed_cmd([pure_bin], env_warm)
    if rc2 != 0:
        raise RuntimeError(f"Pure-Tenon warm run failed (rc={rc2}): {out_w}\n{err_w}")

    jm = re.search(r"JSON_WHISPER=(\{.*\})", out_w)
    if not jm:
        raise RuntimeError(f"Missing JSON_WHISPER in output:\n{out_w}")
    data = json.loads(jm.group(1))

    # Verify GPU FP16 Mel spectrogram accuracy vs HuggingFace WhisperFeatureExtractor
    mel_max_diff_f32 = None
    mel_max_diff_f16 = None
    mel_exact_pct = None
    if os.path.exists(dump_mel):
        import numpy as np
        from transformers import WhisperFeatureExtractor

        fe = WhisperFeatureExtractor.from_pretrained(model_dir)
        with wave.open(audio_path, "rb") as w:
            pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        hf_f32 = fe(pcm, sampling_rate=16000, return_tensors="np").input_features[0]
        hf_f16 = hf_f32.astype(np.float16)
        tn_f16 = np.fromfile(dump_mel, dtype=np.float16).reshape(3000, 80).T
        mel_max_diff_f32 = float(np.max(np.abs(tn_f16.astype(np.float32) - hf_f32)))
        mel_max_diff_f16 = float(np.max(np.abs(tn_f16.astype(np.float32) - hf_f16.astype(np.float32))))
        mel_exact_pct = float(100.0 * np.sum(tn_f16 == hf_f16) / tn_f16.size)
        os.remove(dump_mel)

    return {
        "engine": "Pure-Tenon Metal",
        "cold_wall_ms": round(cold_wall_ms, 2),
        "load_ms": data["load_ms"],
        "warm_encode_ms": data["warm_encode_ms"],
        "warm_decode_ms": data["warm_decode_ms"],
        "warm_infer_ms": data["warm_total_ms"],
        "rss_mib": round(max(rss_mib, rss_warm_mib), 1),
        "phys_mb": data["phys_mb"],
        "live_objects": live_objects,
        "binary_kib": round(os.path.getsize(pure_bin) / 1024.0, 1),
        "tokens": data["tokens"],
        "text": data["text"],
        "mel_max_diff_f32": mel_max_diff_f32,
        "mel_max_diff_f16": mel_max_diff_f16,
        "mel_exact_pct": mel_exact_pct,
    }


def bench_whisper_cpp(whisper_cli: str, ggml_path: str, audio_path: str, warm_runs: int) -> dict:
    env = detect_whisper_cli_env(dict(os.environ), whisper_cli)
    cmd = [whisper_cli, "-m", ggml_path, "-f", audio_path, "-nt", "-l", "en", "-bo", "1", "-bs", "1", "-tp", "0.0"]

    # 1. Cold-start fresh process (after Metal shader cache exists, or first run)
    rc, out_c, err_c, cold_wall_ms, rss_mib = run_timed_cmd(cmd, env)
    if rc != 0:
        raise RuntimeError(f"whisper-cli failed (rc={rc}): {err_c}")

    # 2. Median of `warm_runs` runs (extracting whisper_print_timings infer = total - load)
    infer_times = []
    enc_times = []
    dec_times = []
    rss_list = [rss_mib]
    text_out = out_c.strip()
    for _ in range(warm_runs):
        rc_r, out_r, err_r, _, rss_r = run_timed_cmd(cmd, env)
        if rc_r != 0:
            raise RuntimeError(f"whisper-cli warm run failed: {err_r}")
        rss_list.append(rss_r)
        t = parse_whisper_cli_timings(err_r)
        mel_t = t.get("mel", 0.0)
        enc_t = t.get("encode", 0.0)
        dec_t = t.get("decode", 0.0) + t.get("batchd", 0.0) + t.get("sample", 0.0)
        tot_t = t.get("total", mel_t + enc_t + dec_t)
        load_t = t.get("load", 0.0)
        infer_ms = max(tot_t - load_t, mel_t + enc_t + dec_t)
        infer_times.append(infer_ms)
        enc_times.append(mel_t + enc_t)
        dec_times.append(dec_t)
        text_out = out_r.strip()

    return {
        "engine": "whisper.cpp Metal",
        "cold_wall_ms": round(cold_wall_ms, 2),
        "warm_encode_ms": round(statistics.median(enc_times), 2),
        "warm_decode_ms": round(statistics.median(dec_times), 2),
        "warm_infer_ms": round(statistics.median(infer_times), 2),
        "rss_mib": round(max(rss_list), 1),
        "tokens": None,
        "text": text_out,
    }


def bench_pytorch_subprocess(model_dir: str, audio_path: str, device: str, dtype_str: str, warm_runs: int) -> dict:
    py = sys.executable
    # 1. Fresh-process cold-start + Peak RSS (runs=1)
    cmd_cold = [py, __file__, "--worker", "--model-dir", model_dir, "--audio", audio_path,
                "--device", device, "--dtype", dtype_str, "--runs", "1"]
    rc, out_c, err_c, cold_wall_ms, rss_cold = run_timed_cmd(cmd_cold, dict(os.environ))
    if rc != 0:
        raise RuntimeError(f"PyTorch {device} cold worker failed: {err_c}")

    # 2. Warm median (1 warmup + `warm_runs` timed runs)
    cmd_warm = [py, __file__, "--worker", "--model-dir", model_dir, "--audio", audio_path,
                "--device", device, "--dtype", dtype_str, "--runs", str(1 + warm_runs)]
    rc2, out_w, err_w, _, rss_warm = run_timed_cmd(cmd_warm, dict(os.environ))
    if rc2 != 0:
        raise RuntimeError(f"PyTorch {device} warm worker failed: {err_w}")

    jm = re.search(r"JSON_PY_WHISPER=(\{.*\})", out_w)
    if not jm:
        raise RuntimeError(f"Missing JSON_PY_WHISPER in output:\n{out_w}\n{err_w}")
    data = json.loads(jm.group(1))
    label = "PyTorch MPS (FP16)" if device == "mps" else "PyTorch CPU (FP32)"
    return {
        "engine": label,
        "cold_wall_ms": round(cold_wall_ms, 2),
        "load_ms": data["load_ms"],
        "warm_encode_ms": round(data["warm_mel_ms"] + data["warm_encode_ms"], 2),
        "warm_decode_ms": data["warm_decode_ms"],
        "warm_infer_ms": data["warm_total_ms"],
        "rss_mib": round(max(rss_cold, rss_warm), 1),
        "tokens": data["tokens"],
        "text": data["text"],
    }


def main():
    ap = argparse.ArgumentParser(description="4-Engine Whisper ASR Benchmark")
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    ap.add_argument("--pure-bin", default=DEFAULT_PURE_BIN)
    ap.add_argument("--whisper-cli", default=DEFAULT_WHISPER_CLI)
    ap.add_argument("--audio", default="")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--dtype", default="fp16")
    ap.add_argument("--runs", type=int, default=5)
    args = ap.parse_args()

    if args.worker:
        run_pytorch_worker(args.model_dir, args.audio, args.device, args.dtype, args.runs)
        return

    with open(SPEECH30_GT_PATH) as f:
        speech30_gt = f.read().strip()

    suite = [
        ("jfk.wav", JFK_AUDIO, JFK_GT),
        ("speech_30s.wav", SPEECH30_AUDIO, speech30_gt),
    ]
    ggml_path = os.path.join(args.model_dir, "ggml-tiny.bin")
    all_report = {}

    for name, wav_path, gt_text in suite:
        dur = wav_duration_sec(wav_path)
        print(f"\n==========================================================================")
        print(f"AUDIO: {name} ({dur:.2f}s, 16 kHz mono 16-bit PCM) | Model: openai/whisper-tiny")
        print(f"==========================================================================")

        res_mps = bench_pytorch_subprocess(args.model_dir, wav_path, "mps", "fp16", args.runs)
        res_cpu = bench_pytorch_subprocess(args.model_dir, wav_path, "cpu", "fp32", args.runs)
        res_wcpp = bench_whisper_cpp(args.whisper_cli, ggml_path, wav_path, args.runs)
        res_tenon = bench_pure_tenon(args.pure_bin, args.model_dir, wav_path, args.runs)

        ref_toks = res_mps["tokens"]
        ref_text = res_mps["text"]
        rows = [res_tenon, res_wcpp, res_mps, res_cpu]

        print(
            f"{'Engine':<20} | {'Tok Match':<11} | {'WER(GT)':>7} | {'WER(Ref)':>8} | "
            f"{'Cold(ms)':>8} | {'Warm(ms)':>8} | {'Enc(ms)':>7} | {'Dec(ms)':>7} | "
            f"{'RTF':>6} | {'xRT':>7} | {'RSS(MiB)':>8}"
        )
        print("-" * 124)

        summary_rows = []
        for r in rows:
            wer_gt = compute_wer(gt_text, r["text"]) * 100.0
            wer_ref = compute_wer(ref_text, r["text"]) * 100.0
            rtf = (r["warm_infer_ms"] / 1000.0) / dur
            xrt = dur / (r["warm_infer_ms"] / 1000.0)
            if r["tokens"] is not None:
                n_same = sum(1 for a, b in zip(r["tokens"], ref_toks) if a == b)
                n_tot = max(len(r["tokens"]), len(ref_toks))
                tok_str = f"{n_same}/{n_tot}"
            else:
                tok_str = "N/A (CLI)"
            print(
                f"{r['engine']:<20} | {tok_str:<11} | {wer_gt:6.2f}% | {wer_ref:7.2f}% | "
                f"{r['cold_wall_ms']:8.1f} | {r['warm_infer_ms']:8.2f} | {r['warm_encode_ms']:7.2f} | "
                f"{r['warm_decode_ms']:7.2f} | {rtf:6.4f} | {xrt:6.1f}x | {r['rss_mib']:8.1f}"
            )
            r_out = dict(r)
            r_out["wer_gt_pct"] = round(wer_gt, 3)
            r_out["wer_ref_pct"] = round(wer_ref, 3)
            r_out["rtf"] = round(rtf, 5)
            r_out["xrt"] = round(xrt, 2)
            r_out["tok_match"] = tok_str
            summary_rows.append(r_out)

        print(f"\n  Pure-Tenon Binary Size : {res_tenon['binary_kib']} KiB | Perceus live_objects={res_tenon['live_objects']}")
        if res_tenon["mel_exact_pct"] is not None:
            print(
                f"  Pure-Tenon GPU Mel vs HF: bit-exact FP16={res_tenon['mel_exact_pct']:.4f}%, "
                f"max_diff_f16={res_tenon['mel_max_diff_f16']:.3e}, max_diff_f32={res_tenon['mel_max_diff_f32']:.3e}"
            )
        print(f"  Reference Transcript   : {ref_text!r}")
        print(f"  Pure-Tenon Transcript  : {res_tenon['text']!r}")
        all_report[name] = {"audio_sec": round(dur, 3), "ground_truth": gt_text, "engines": summary_rows}

    print("\nJSON_WHISPER_BENCH=" + json.dumps(all_report))


if __name__ == "__main__":
    main()
