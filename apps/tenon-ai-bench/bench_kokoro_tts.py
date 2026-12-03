#!/usr/bin/env python3
"""
apps/tenon-ai-bench/bench_kokoro_tts.py
3-Engine Apples-to-Apples Kokoro-82M TTS Benchmark & Staged Acceptance Suite
(`hexgrad/Kokoro-82M`, voice `af_heart`, 24 kHz mono PCM16 WAV, Apple Silicon Metal)

Compares on IDENTICAL English texts & weights (`af_heart`, speed=1.0):
  1. 100% Pure-Tenon Metal (`pure_kokoro.tn` + `kokoro_g2p.tn` + `gpu_nn.tn` + `@kernel` MSL)
  2. PyTorch MPS (`kokoro.KModel` FP32 on Apple MPS with `PYTORCH_ENABLE_MPS_FALLBACK=1`)
  3. PyTorch CPU (`kokoro.KModel` FP32 on Apple Silicon CPU)

Acceptance stages reported:
  - Stage A: Controlled Tensor Parity (same phoneme IDs + same shared SineGen random noise)
  - Stage B: Pure-Tenon English G2P token-by-token match vs official `misaki`
  - Stage C: End-to-End Text -> WAV audio quality (duration, Log-Mel MAE/L2/cos for both
             shared-noise and stochastic sampling, waveform health, and Whisper ASR round-trip WER),
             plus Cold-Start ms, Warm Median ms, RTF, xRT, Peak RSS (`/usr/bin/time -l`),
             Binary Size (KiB), Perceus `live_objects=0`, and stage-by-stage GPU profiler timings!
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

import numpy as np
from scipy.signal import resample_poly

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL_DIR = "/tmp/models/kokoro-82m"
DEFAULT_WHISPER_DIR = "/tmp/models/whisper-tiny"
DEFAULT_PURE_BIN = "/tmp/pure_tenon_ai"

TEXT_SHORT = (
    "The quick brown fox jumps over the lazy dog, "
    "while Tenon compiles verified kernels to Metal."
)
TEXT_LONG = (
    "Welcome to Tenon, a verified systems language. "
    "In 2026, it doesn't need garbage collection; it runs speech synthesis "
    "on Apple Silicon with predictable memory and native Metal compute shaders."
)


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


def read_wav_f32(path: str) -> tuple[np.ndarray, int]:
    with wave.open(path, "rb") as wf:
        sr = wf.getframerate()
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2")
        return pcm.astype(np.float32) / 32767.0, sr


def write_wav_pcm16(path: str, audio_f32: np.ndarray, sr: int) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pcm = np.round(np.clip(audio_f32, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def mel_spectrogram_80(wav: np.ndarray, sr: int = 24000, n_fft: int = 1024, hop: int = 256, n_mels: int = 80) -> np.ndarray:
    pad = n_fft // 2
    x = np.pad(wav.astype(np.float64), (pad, pad), mode="reflect")
    n_frames = 1 + (len(x) - n_fft) // hop
    frames = np.lib.stride_tricks.as_strided(
        x, shape=(n_frames, n_fft), strides=(x.strides[0] * hop, x.strides[0])
    )
    win = np.hanning(n_fft + 1)[:-1]
    spec = np.abs(np.fft.rfft(frames * win, axis=1)) ** 2

    def hz2mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)

    def mel2hz(m):
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    freqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1)
    f_pts = mel2hz(np.linspace(hz2mel(0.0), hz2mel(sr / 2.0), n_mels + 2))
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float64)
    for m in range(n_mels):
        fl, fm, fh = f_pts[m], f_pts[m + 1], f_pts[m + 2]
        up = (freqs - fl) / max(fm - fl, 1e-12)
        dn = (fh - freqs) / max(fh - fm, 1e-12)
        fb[m] = np.maximum(0.0, np.minimum(up, dn))
    mel = np.matmul(spec, fb.T)
    return np.log(np.maximum(mel, 1e-5))


def compare_arrays(ref: np.ndarray, hyp: np.ndarray) -> dict:
    n = min(len(ref.ravel()), len(hyp.ravel()))
    r = ref.ravel()[:n].astype(np.float64)
    h = hyp.ravel()[:n].astype(np.float64)
    diff = np.abs(r - h)
    mae = float(np.mean(diff))
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    mx = float(np.max(diff))
    den = float(np.linalg.norm(r) * np.linalg.norm(h))
    cos = float(np.dot(r, h) / den) if den > 0 else 1.0
    return {"mae": mae, "rmse": rmse, "max": mx, "cos": cos}


def wav_health(wav: np.ndarray) -> dict:
    rms = float(np.sqrt(np.mean(wav.astype(np.float64) ** 2)))
    return {
        "samples": int(len(wav)),
        "dur_sec": round(len(wav) / 24000.0, 4),
        "peak": round(float(np.max(np.abs(wav))), 4),
        "rms_dbfs": round(20.0 * float(np.log10(max(rms, 1e-12))), 2),
        "dc_offset": float(np.mean(wav)),
        "clipped": int(np.sum(np.abs(wav) >= 1.0)),
        "nan_inf": int(np.sum(~np.isfinite(wav))),
    }


def parse_max_rss_mib(stderr_text: str) -> float:
    m = re.search(r"(\d+)\s+maximum resident set size", stderr_text)
    return int(m.group(1)) / (1024.0 * 1024.0) if m else 0.0


def run_timed_cmd(cmd: list[str], env: dict[str, str]) -> tuple[int, str, str, float, float]:
    t0 = time.perf_counter()
    p = subprocess.run(["/usr/bin/time", "-l"] + cmd, env=env, capture_output=True, text=True)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    return p.returncode, p.stdout, p.stderr, wall_ms, parse_max_rss_mib(p.stderr)


def run_pytorch_worker(model_dir: str, text: str, device: str, runs: int, out_wav: str, seed: int):
    import torch
    from kokoro import KModel, KPipeline

    t_start = time.perf_counter()
    cfg_path = os.path.join(model_dir, "config.json")
    pth_path = os.path.join(model_dir, "kokoro-v1_0.pth")
    voice_path = os.path.join(model_dir, "voices/af_heart.pt")

    pipe = KPipeline(lang_code="a", model=False, repo_id="hexgrad/Kokoro-82M")
    model = KModel(config=cfg_path, model=pth_path, repo_id="hexgrad/Kokoro-82M").to(device).eval()
    pack = torch.load(voice_path, map_location=device, weights_only=True)
    if device == "mps":
        torch.mps.synchronize()
    load_ms = (time.perf_counter() - t_start) * 1000.0

    def synth_once(save: bool):
        t0 = time.perf_counter()
        res = list(pipe(text))
        ps = res[0].phonemes
        t_g2p = time.perf_counter()
        torch.manual_seed(seed)
        with torch.no_grad():
            out = model(ps, pack[len(ps) - 1], speed=1.0, return_output=True)
        if device == "mps":
            torch.mps.synchronize()
        t_end = time.perf_counter()
        audio_np = out.audio.detach().cpu().numpy().astype(np.float32)
        if save and out_wav:
            write_wav_pcm16(out_wav, audio_np, 24000)
        return {
            "g2p_ms": (t_g2p - t0) * 1000.0,
            "infer_ms": (t_end - t_g2p) * 1000.0,
            "total_ms": (t_end - t0) * 1000.0,
            "t_audio": int(len(audio_np)),
            "t_frame": int(out.pred_dur.sum().item()),
            "audio_sec": round(len(audio_np) / 24000.0, 4),
            "phonemes": ps,
        }

    results = [synth_once(save=(i == 0)) for i in range(runs)]
    warm = results[1:] if len(results) > 1 else results
    summary = {
        "engine": f"pytorch-{device}-fp32",
        "load_ms": round(load_ms, 2),
        "warm_g2p_ms": round(statistics.median(r["g2p_ms"] for r in warm), 2),
        "warm_infer_ms": round(statistics.median(r["infer_ms"] for r in warm), 2),
        "warm_total_ms": round(statistics.median(r["total_ms"] for r in warm), 2),
        "t_audio": results[-1]["t_audio"],
        "t_frame": results[-1]["t_frame"],
        "audio_sec": results[-1]["audio_sec"],
        "phonemes": results[-1]["phonemes"],
    }
    print("JSON_PY_KOKORO=" + json.dumps(summary, ensure_ascii=False))


def bench_pytorch_subprocess(model_dir: str, text: str, device: str, warm_runs: int, out_wav: str, seed: int) -> dict:
    py = sys.executable
    env = dict(os.environ)
    env["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

    cmd_cold = [
        py, __file__, "--worker", "--model-dir", model_dir, "--text", text,
        "--device", device, "--runs", "1", "--out-wav", out_wav, "--seed", str(seed),
    ]
    rc, out_c, err_c, cold_wall_ms, rss_cold = run_timed_cmd(cmd_cold, env)
    if rc != 0:
        raise RuntimeError(f"PyTorch {device} cold failed: {err_c}")

    cmd_warm = [
        py, __file__, "--worker", "--model-dir", model_dir, "--text", text,
        "--device", device, "--runs", str(1 + warm_runs), "--out-wav", "", "--seed", str(seed),
    ]
    rc2, out_w, err_w, _, rss_warm = run_timed_cmd(cmd_warm, env)
    if rc2 != 0:
        raise RuntimeError(f"PyTorch {device} warm failed: {err_w}")

    jm = re.search(r"JSON_PY_KOKORO=(\{.*\})", out_w)
    if not jm:
        raise RuntimeError(f"Missing JSON_PY_KOKORO:\n{out_w}\n{err_w}")
    data = json.loads(jm.group(1))
    label = "PyTorch MPS (FP32)" if device == "mps" else "PyTorch CPU (FP32)"
    return {
        "engine": label,
        "cold_wall_ms": round(cold_wall_ms, 2),
        "load_ms": data["load_ms"],
        "warm_g2p_ms": data["warm_g2p_ms"],
        "warm_infer_ms": data["warm_infer_ms"],
        "warm_total_ms": data["warm_total_ms"],
        "rss_mib": round(max(rss_cold, rss_warm), 1),
        "t_audio": data["t_audio"],
        "t_frame": data["t_frame"],
        "audio_sec": data["audio_sec"],
        "phonemes": data["phonemes"],
    }


def bench_pure_tenon(
    pure_bin: str,
    model_dir: str,
    text: str,
    warm_runs: int,
    out_wav: str,
    seed: int,
    randn_override: str = "",
) -> dict:
    base_env = dict(os.environ)
    base_env["PURE_BENCH_MODE"] = "kokoro"
    base_env["PURE_KOKORO_MODEL"] = model_dir
    base_env["PURE_KOKORO_TEXT"] = text
    base_env["PURE_KOKORO_SEED"] = str(seed)
    base_env["TENON_PRINT_STATS"] = "1"
    if randn_override:
        base_env["PURE_KOKORO_RANDN"] = randn_override

    # 1. Cold-start fresh process (writes WAV + Perceus live_objects=0)
    env_cold = dict(base_env)
    env_cold["PURE_KOKORO_RUNS"] = "1"
    env_cold["PURE_KOKORO_OUT_WAV"] = out_wav
    rc, out_c, err_c, cold_wall_ms, rss_cold = run_timed_cmd([pure_bin], env_cold)
    if rc != 0:
        raise RuntimeError(f"Pure-Tenon cold failed (rc={rc}): {out_c}\n{err_c}")
    lm = re.search(r"live_objects=(\d+)", out_c)
    live_objects = int(lm.group(1)) if lm else -1

    # 2. Warm median (`1 + warm_runs`)
    env_warm = dict(base_env)
    env_warm["PURE_KOKORO_RUNS"] = str(1 + warm_runs)
    rc2, out_w, err_w, _, rss_warm = run_timed_cmd([pure_bin], env_warm)
    if rc2 != 0:
        raise RuntimeError(f"Pure-Tenon warm failed (rc={rc2}): {out_w}\n{err_w}")
    jm = re.search(r"JSON_KOKORO=(\{.*\})", out_w)
    if not jm:
        raise RuntimeError(f"Missing JSON_KOKORO:\n{out_w}")
    data = json.loads(jm.group(1))

    # 3. Stage-by-stage GPU profile run (2 runs: warmup + profiled run)
    env_prof = dict(base_env)
    env_prof["PURE_KOKORO_RUNS"] = "2"
    env_prof["PURE_KOKORO_PROFILE"] = "1"
    _, out_p, _, _, _ = run_timed_cmd([pure_bin], env_prof)
    pm = re.search(r"\[pure-kokoro:prof\]\s+(.*)", out_p)
    prof_line = pm.group(1).strip() if pm else ""

    return {
        "engine": "Pure-Tenon Metal",
        "cold_wall_ms": round(cold_wall_ms, 2),
        "load_ms": data["load_ms"],
        "warm_g2p_ms": data["g2p_ms"],
        "warm_infer_ms": data["warm_total_ms"],
        "warm_total_ms": round(data["g2p_ms"] + data["warm_total_ms"], 2),
        "rss_mib": round(max(rss_cold, rss_warm), 1),
        "phys_mb": data["phys_mb"],
        "peak_arena_mb": data["peak_arena_mb"],
        "live_objects": live_objects,
        "binary_kib": round(os.path.getsize(pure_bin) / 1024.0, 1),
        "t_audio": data["t_audio"],
        "t_frame": data["t_frame"],
        "audio_sec": data["audio_sec"],
        "phonemes": data["phonemes"],
        "token_ids": data["token_ids"],
        "profile": prof_line,
    }


def whisper_transcribe_24k_wav(pure_bin: str, whisper_dir: str, wav_24k_path: str) -> str:
    wav_f32, sr = read_wav_f32(wav_24k_path)
    assert sr == 24000, f"Expected 24 kHz WAV, got {sr}"
    # Exact polyphase resample 24 kHz -> 16 kHz (2/3)
    wav_16k = resample_poly(wav_f32, 2, 3).astype(np.float32)
    tmp_16k = wav_24k_path.replace(".wav", "_16k.wav")
    write_wav_pcm16(tmp_16k, wav_16k, 16000)

    env = dict(os.environ)
    env["PURE_BENCH_MODE"] = "whisper"
    env["PURE_WHISPER_MODEL"] = whisper_dir
    env["PURE_WHISPER_AUDIO"] = tmp_16k
    env["PURE_WHISPER_RUNS"] = "1"
    p = subprocess.run([pure_bin], env=env, capture_output=True, text=True)
    if os.path.exists(tmp_16k):
        os.remove(tmp_16k)
    if p.returncode != 0:
        raise RuntimeError(f"Whisper ASR round-trip failed: {p.stdout}\n{p.stderr}")
    jm = re.search(r"JSON_WHISPER=(\{.*\})", p.stdout)
    if not jm:
        raise RuntimeError(f"Missing JSON_WHISPER:\n{p.stdout}")
    return json.loads(jm.group(1))["text"].strip()


def verify_stage_a(pure_bin: str, model_dir: str, name: str) -> dict:
    ref_dir = os.path.join(model_dir, "ref_debug", name)
    hyp_dir = os.path.join(model_dir, "tenon_debug", name)
    os.makedirs(hyp_dir, exist_ok=True)
    env = dict(os.environ)
    env["PURE_BENCH_MODE"] = "kokoro"
    env["PURE_KOKORO_MODEL"] = model_dir
    env["PURE_KOKORO_PARITY_DIR"] = ref_dir
    env["PURE_KOKORO_DUMP_DIR"] = hyp_dir
    env["PURE_KOKORO_RUNS"] = "1"
    p = subprocess.run([pure_bin], env=env, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"Stage A parity run failed on {name}: {p.stdout}\n{p.stderr}")

    pd_ref = np.fromfile(os.path.join(ref_dir, "pred_dur.i32"), dtype="<i4")
    pd_hyp = np.fromfile(os.path.join(hyp_dir, "pred_dur.i32"), dtype="<i4")
    f0_m = compare_arrays(
        np.fromfile(os.path.join(ref_dir, "F0_pred.f32"), dtype="<f4"),
        np.fromfile(os.path.join(hyp_dir, "F0_pred.f32"), dtype="<f4"),
    )
    n_m = compare_arrays(
        np.fromfile(os.path.join(ref_dir, "N_pred.f32"), dtype="<f4"),
        np.fromfile(os.path.join(hyp_dir, "N_pred.f32"), dtype="<f4"),
    )
    dec_m = compare_arrays(
        np.fromfile(os.path.join(ref_dir, "dec_out.f32"), dtype="<f4"),
        np.fromfile(os.path.join(hyp_dir, "dec_out.f32"), dtype="<f4"),
    )
    wav_ref = np.fromfile(os.path.join(ref_dir, "audio.f32"), dtype="<f4")
    wav_hyp = np.fromfile(os.path.join(hyp_dir, "audio.f32"), dtype="<f4")
    wav_m = compare_arrays(wav_ref, wav_hyp)
    mel_m = compare_arrays(mel_spectrogram_80(wav_ref), mel_spectrogram_80(wav_hyp))
    return {
        "pred_dur_exact": f"{int(np.sum(pd_ref == pd_hyp))}/{len(pd_ref)}",
        "t_frame_ref": int(pd_ref.sum()),
        "t_frame_hyp": int(pd_hyp.sum()),
        "F0": f0_m,
        "N": n_m,
        "dec_out": dec_m,
        "audio": wav_m,
        "log_mel_80": mel_m,
    }


def main():
    ap = argparse.ArgumentParser(description="3-Engine Kokoro-82M TTS Benchmark & Acceptance Suite")
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    ap.add_argument("--whisper-dir", default=DEFAULT_WHISPER_DIR)
    ap.add_argument("--pure-bin", default=DEFAULT_PURE_BIN)
    ap.add_argument("--text", default="")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--out-wav", default="")
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    if args.worker:
        run_pytorch_worker(args.model_dir, args.text, args.device, args.runs, args.out_wav, args.seed)
        return

    samples_dir = os.path.join(args.model_dir, "samples")
    os.makedirs(samples_dir, exist_ok=True)
    suite = [("short", TEXT_SHORT), ("long", TEXT_LONG)]
    full_report = {}

    for name, text in suite:
        print(f"\n==========================================================================================")
        print(f"KOKORO-82M TTS [{name.upper()}] | Voice: af_heart | Text: {text!r}")
        print(f"==========================================================================================")

        # Stage A: Controlled Tensor Parity (same phoneme IDs + shared SineGen noise)
        sa = verify_stage_a(args.pure_bin, args.model_dir, name)
        print(
            f"[Stage A Parity] pred_dur={sa['pred_dur_exact']} (frames {sa['t_frame_hyp']}=={sa['t_frame_ref']}) | "
            f"F0 cos={sa['F0']['cos']:.6f} MAE={sa['F0']['mae']:.2e} | "
            f"N cos={sa['N']['cos']:.6f} MAE={sa['N']['mae']:.2e} | "
            f"dec_out cos={sa['dec_out']['cos']:.6f} | "
            f"wav cos={sa['audio']['cos']:.6f} MAE={sa['audio']['mae']:.2e} RMSE={sa['audio']['rmse']:.2e} | "
            f"LogMel80 cos={sa['log_mel_80']['cos']:.6f} MAE={sa['log_mel_80']['mae']:.4f} L2={sa['log_mel_80']['rmse']:.4f}"
        )

        # Stage B + C: End-to-end Text -> WAV for all 3 engines
        ref_wav_path = os.path.join(samples_dir, f"ref_{name}.wav")
        tenon_wav_path = os.path.join(samples_dir, f"tenon_{name}.wav")
        tenon_shared_wav = os.path.join(samples_dir, f"tenon_{name}_shared_rng.wav")

        res_mps = bench_pytorch_subprocess(args.model_dir, text, "mps", args.runs, "", args.seed)
        res_cpu = bench_pytorch_subprocess(args.model_dir, text, "cpu", args.runs, ref_wav_path, args.seed)
        res_tenon = bench_pure_tenon(args.pure_bin, args.model_dir, text, args.runs, tenon_wav_path, args.seed)

        # Also generate shared-RNG end-to-end WAV (Pure-Tenon G2P + shared SineGen noise) for Log-Mel comparison
        randn_path = os.path.join(args.model_dir, "ref_debug", name, "sinegen_randn.f32")
        _ = bench_pure_tenon(args.pure_bin, args.model_dir, text, 1, tenon_shared_wav, args.seed, randn_override=randn_path)

        # Stage B: Token-by-token G2P match vs official Misaki
        ref_meta = json.load(open(os.path.join(args.model_dir, "ref_debug", name, "meta.json")))
        ref_ids = ref_meta["input_ids"]
        hyp_ids = res_tenon["token_ids"]
        n_same = sum(1 for a, b in zip(ref_ids, hyp_ids) if a == b)
        n_tot = max(len(ref_ids), len(hyp_ids))
        g2p_pct = 100.0 * n_same / n_tot
        print(f"[Stage B G2P]    token_match={n_same}/{n_tot} ({g2p_pct:.2f}%) | phonemes exact={res_tenon['phonemes'] == ref_meta['phonemes']}")
        if res_tenon["phonemes"] != ref_meta["phonemes"]:
            print(f"  Ref Misaki : {ref_meta['phonemes']!r}")
            print(f"  Pure-Tenon : {res_tenon['phonemes']!r}")

        # Stage C: Audio quality & Whisper round-trip intelligibility
        w_ref, _ = read_wav_f32(ref_wav_path)
        w_tn_stoch, _ = read_wav_f32(tenon_wav_path)
        w_tn_shared, _ = read_wav_f32(tenon_shared_wav)
        mel_stoch = compare_arrays(mel_spectrogram_80(w_ref), mel_spectrogram_80(w_tn_stoch))
        mel_shared = compare_arrays(mel_spectrogram_80(w_ref), mel_spectrogram_80(w_tn_shared))
        health_tn = wav_health(w_tn_stoch)
        health_ref = wav_health(w_ref)

        asr_ref = whisper_transcribe_24k_wav(args.pure_bin, args.whisper_dir, ref_wav_path)
        asr_tn = whisper_transcribe_24k_wav(args.pure_bin, args.whisper_dir, tenon_wav_path)
        wer_ref_gt = compute_wer(text, asr_ref) * 100.0
        wer_tn_gt = compute_wer(text, asr_tn) * 100.0
        wer_tn_ref = compute_wer(asr_ref, asr_tn) * 100.0

        print(
            f"[Stage C Audio]  dur={health_tn['dur_sec']:.2f}s ({health_tn['samples']}=={health_ref['samples']} samp) | "
            f"LogMel(shared-RNG): MAE={mel_shared['mae']:.4f} L2={mel_shared['rmse']:.4f} cos={mel_shared['cos']:.6f} | "
            f"LogMel(stochastic): MAE={mel_stoch['mae']:.4f} L2={mel_stoch['rmse']:.4f} cos={mel_stoch['cos']:.6f}"
        )
        print(
            f"[Stage C Health] peak={health_tn['peak']:.4f} | rms={health_tn['rms_dbfs']:.2f} dBFS | "
            f"dc={health_tn['dc_offset']:.2e} | clipped={health_tn['clipped']} | nan/inf={health_tn['nan_inf']}"
        )
        print(
            f"[Stage C ASR]    Whisper round-trip WER(GT): Pure-Tenon={wer_tn_gt:.2f}% vs PyTorch-Ref={wer_ref_gt:.2f}% | WER(vs Ref)={wer_tn_ref:.2f}%"
        )
        print(f"  PyTorch Ref ASR : {asr_ref!r}")
        print(f"  Pure-Tenon ASR  : {asr_tn!r}")

        # Performance Benchmark Table
        dur = res_cpu["audio_sec"]
        print(
            f"\n{'Engine':<20} | {'Cold(ms)':>9} | {'Load(ms)':>8} | {'G2P(ms)':>7} | {'Warm(ms)':>8} | "
            f"{'RTF':>7} | {'xRT':>7} | {'RSS(MiB)':>8}"
        )
        print("-" * 96)
        rows = [res_tenon, res_mps, res_cpu]
        summary_rows = []
        for r in rows:
            rtf = (r["warm_total_ms"] / 1000.0) / dur
            xrt = dur / (r["warm_total_ms"] / 1000.0)
            print(
                f"{r['engine']:<20} | {r['cold_wall_ms']:9.1f} | {r['load_ms']:8.2f} | {r['warm_g2p_ms']:7.2f} | "
                f"{r['warm_total_ms']:8.2f} | {rtf:7.4f} | {xrt:6.1f}x | {r['rss_mib']:8.1f}"
            )
            r_out = dict(r)
            r_out["rtf"] = round(rtf, 5)
            r_out["xrt"] = round(xrt, 2)
            summary_rows.append(r_out)

        print(
            f"\n  Pure-Tenon Binary: {res_tenon['binary_kib']} KiB | Perceus live_objects={res_tenon['live_objects']} | "
            f"peak_arena={res_tenon['peak_arena_mb']} MB | phys_footprint={res_tenon['phys_mb']} MB"
        )
        print(f"  Pure-Tenon GPU Profile: {res_tenon['profile']}")
        print(f"  WAV Samples Saved: {tenon_wav_path} , {ref_wav_path}")

        full_report[name] = {
            "text": text,
            "audio_sec": dur,
            "stage_a": sa,
            "stage_b": {"token_match": f"{n_same}/{n_tot}", "match_pct": round(g2p_pct, 3), "exact_phonemes": res_tenon["phonemes"] == ref_meta["phonemes"]},
            "stage_c": {
                "mel_shared": mel_shared,
                "mel_stochastic": mel_stoch,
                "health_tenon": health_tn,
                "health_ref": health_ref,
                "whisper_asr_ref": asr_ref,
                "whisper_asr_tenon": asr_tn,
                "wer_tenon_gt_pct": round(wer_tn_gt, 2),
                "wer_ref_gt_pct": round(wer_ref_gt, 2),
                "wer_tenon_vs_ref_pct": round(wer_tn_ref, 2),
            },
            "engines": summary_rows,
        }

    print("\nJSON_KOKORO_BENCH=" + json.dumps(full_report, ensure_ascii=False))


if __name__ == "__main__":
    main()
