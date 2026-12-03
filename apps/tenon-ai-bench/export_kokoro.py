#!/usr/bin/env python3
"""
apps/tenon-ai-bench/export_kokoro.py
Stage 0 Preparation & Stage A Reference Capture for Kokoro-82M (`hexgrad/Kokoro-82M`).

Outputs under `--model-dir` (default: `/tmp/models/kokoro-82m`):
  - `config.json`, `kokoro-v1_0.pth`, `voices/af_heart.pt` (downloaded from HF if missing)
  - `kokoro_v1_0.safetensors` — exact FP32 weights with all `weight_norm` folded offline
  - `af_heart.bin`            — raw `[510, 256]` FP32 voice style pack (522,240 bytes)
  - `en_lexicon.tsv`          — US English IPA lexicon exported from Misaki gold + silver dicts
  - `ref_debug/{short,long}/` — exact PyTorch FP32 reference intermediates + captured SineGen RNG
  - `samples/ref_{short,long}.wav` — 24 kHz mono PCM16 reference WAVs
"""

import argparse
import json
import os
import wave
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import save_file
from torch.nn.utils import remove_weight_norm

DEFAULT_MODEL_DIR = "/tmp/models/kokoro-82m"

TEXT_SHORT = (
    "The quick brown fox jumps over the lazy dog, "
    "while Tenon compiles verified kernels to Metal."
)
TEXT_LONG = (
    "Welcome to Tenon, a verified systems language. "
    "In 2026, it doesn't need garbage collection; it runs speech synthesis "
    "on Apple Silicon with predictable memory and native Metal compute shaders."
)


def write_wav_pcm16(path: str, audio_f32: np.ndarray, sample_rate: int = 24000) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    clipped = np.clip(audio_f32, -1.0, 1.0)
    pcm16 = np.round(clipped * 32767.0).astype("<i2")
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())


def ensure_downloads(model_dir: str) -> tuple[str, str, str]:
    os.makedirs(model_dir, exist_ok=True)
    paths = []
    for fn in ["config.json", "kokoro-v1_0.pth", "voices/af_heart.pt"]:
        dst = os.path.join(model_dir, fn)
        if not os.path.exists(dst):
            hf_hub_download(repo_id="hexgrad/Kokoro-82M", filename=fn, local_dir=model_dir)
        paths.append(dst)
    return paths[0], paths[1], paths[2]


def export_lexicon(out_tsv: str) -> int:
    import misaki

    data_dir = os.path.join(os.path.dirname(misaki.__file__), "data")
    with open(os.path.join(data_dir, "us_gold.json"), "r", encoding="utf-8") as f:
        gold = json.load(f)
    with open(os.path.join(data_dir, "us_silver.json"), "r", encoding="utf-8") as f:
        silver = json.load(f)

    merged: dict[str, str] = {}

    def add_dict(d: dict, overwrite: bool) -> None:
        for k, v in d.items():
            if isinstance(v, dict):
                val = v.get("DEFAULT")
                if not isinstance(val, str) or not val:
                    continue
            elif isinstance(v, str) and v:
                val = v
            else:
                continue
            if "\t" in k or "\n" in k or "\t" in val or "\n" in val:
                continue
            if overwrite or k not in merged:
                merged[k] = val

    # Silver first, then gold overwrites silver so gold always has priority.
    add_dict(silver, overwrite=True)
    add_dict(gold, overwrite=True)

    with open(out_tsv, "w", encoding="utf-8") as f:
        for k in sorted(merged.keys()):
            f.write(f"{k}\t{merged[k]}\n")
    return len(merged)


def export_weights_and_voice(config_path: str, pth_path: str, voice_path: str, model_dir: str):
    from kokoro import KModel

    model = KModel(config=config_path, model=pth_path, repo_id="hexgrad/Kokoro-82M").eval()

    # Verify all AdaIN1d InstanceNorm affine params are exact identity (weight==1, bias==0)
    for k, v in model.state_dict().items():
        if k.endswith(".norm.weight"):
            assert torch.equal(v, torch.ones_like(v)), f"Non-identity {k}"
        elif k.endswith(".norm.bias"):
            assert torch.equal(v, torch.zeros_like(v)), f"Non-zero {k}"

    # Fold all weight_norm modules cleanly offline in FP32
    folded_count = 0
    for mod in model.modules():
        try:
            remove_weight_norm(mod)
            folded_count += 1
        except ValueError:
            pass

    tensors: dict[str, torch.Tensor] = {}
    for k, v in model.state_dict().items():
        if k.startswith("bert.pooler."):
            continue
        if k.endswith(".norm.weight") or k.endswith(".norm.bias"):
            continue
        tensors[k] = v.detach().to(dtype=torch.float32).contiguous()

    st_path = os.path.join(model_dir, "kokoro_v1_0.safetensors")
    save_file(tensors, st_path)

    # Export af_heart style pack `[510, 256]` FP32
    pack = torch.load(voice_path, map_location="cpu", weights_only=True)
    assert tuple(pack.shape) == (510, 1, 256), f"Unexpected voice pack shape: {pack.shape}"
    pack_f32 = pack.squeeze(1).to(dtype=torch.float32).contiguous().numpy()
    voice_bin = os.path.join(model_dir, "af_heart.bin")
    pack_f32.tofile(voice_bin)

    total_params = sum(t.numel() for t in tensors.values())
    print(
        f"[export] Folded {folded_count} weight_norm layers -> {len(tensors)} FP32 tensors "
        f"({total_params / 1e6:.2f}M params, {os.path.getsize(st_path) / (1024*1024):.1f} MiB) -> {st_path}"
    )
    print(f"[export] Voice pack af_heart [510, 256] FP32 ({os.path.getsize(voice_bin)} B) -> {voice_bin}")
    return model, pack


@torch.no_grad()
def capture_reference(model, pack: torch.Tensor, name: str, text: str, model_dir: str, seed: int = 1234):
    from kokoro import KPipeline

    pipe = KPipeline(lang_code="a", model=False, repo_id="hexgrad/Kokoro-82M")
    res = list(pipe(text))
    assert len(res) == 1, f"Expected single chunk for {name}, got {len(res)}"
    ps = res[0].phonemes
    vocab = model.vocab
    raw_ids = [vocab[c] for c in ps if c in vocab]
    input_ids_list = [0, *raw_ids, 0]
    input_ids = torch.LongTensor([input_ids_list])
    ref_s_idx = len(ps) - 1
    ref_s = pack[ref_s_idx]  # [1, 256]

    out_dir = os.path.join(model_dir, "ref_debug", name)
    os.makedirs(out_dir, exist_ok=True)

    # Step through KModel manually to dump EVERY intermediate tensor cleanly!
    input_lengths = torch.full((1,), input_ids.shape[-1], dtype=torch.long)
    text_mask = torch.zeros((1, input_ids.shape[-1]), dtype=torch.bool)

    bert_dur = model.bert(input_ids, attention_mask=(~text_mask).int())  # [1, T_txt, 768]
    d_en = model.bert_encoder(bert_dur).transpose(-1, -2)                # [1, 512, T_txt]
    s_style = ref_s[:, 128:]                                             # [1, 128]
    s_dec = ref_s[:, :128]                                               # [1, 128]

    d = model.predictor.text_encoder(d_en, s_style, input_lengths, text_mask)  # [1, T_txt, 640]
    x_dur, _ = model.predictor.lstm(d)                                         # [1, T_txt, 512]
    dur_logits = model.predictor.duration_proj(x_dur)                          # [1, T_txt, 50]
    duration = torch.sigmoid(dur_logits).sum(axis=-1)                          # [1, T_txt]
    pred_dur = torch.round(duration).clamp(min=1).long().squeeze(0)            # [T_txt]

    indices = torch.repeat_interleave(torch.arange(input_ids.shape[1]), pred_dur)
    pred_aln_trg = torch.zeros((input_ids.shape[1], indices.shape[0]))
    pred_aln_trg[indices, torch.arange(indices.shape[0])] = 1.0
    pred_aln_trg = pred_aln_trg.unsqueeze(0)

    en = d.transpose(-1, -2) @ pred_aln_trg                    # [1, 640, T_frame]
    F0_pred, N_pred = model.predictor.F0Ntrain(en, s_style)    # [1, 2*T_frame] each
    t_en = model.text_encoder(input_ids, input_lengths, text_mask)  # [1, 512, T_txt]
    asr = t_en @ pred_aln_trg                                  # [1, 512, T_frame]

    # Decoder pre-generator
    F0_c = model.decoder.F0_conv(F0_pred.unsqueeze(1))
    N_c = model.decoder.N_conv(N_pred.unsqueeze(1))
    xd = torch.cat([asr, F0_c, N_c], axis=1)
    xd = model.decoder.encode(xd, s_dec)
    asr_res = model.decoder.asr_res(asr)
    use_res = True
    for blk in model.decoder.decode:
        if use_res:
            xd = torch.cat([xd, asr_res, F0_c, N_c], axis=1)
        xd = blk(xd, s_dec)
        if blk.upsample_type != "none":
            use_res = False
    dec_out = xd  # [1, 512, 2*T_frame]

    # Generator with exact SineGen RNG capture!
    gen = model.decoder.generator
    torch.manual_seed(seed)
    f0_up = gen.f0_upsamp(F0_pred[:, None]).transpose(1, 2)  # [1, T_audio, 1]
    sg = gen.m_source.l_sin_gen
    fn = f0_up * torch.arange(1, sg.harmonic_num + 2, dtype=torch.float32).view(1, 1, -1)
    rad_values = (fn / sg.sampling_rate) % 1
    rand_ini = torch.rand(fn.shape[0], fn.shape[2])
    rand_ini[:, 0] = 0
    rad_values[:, 0, :] = rad_values[:, 0, :] + rand_ini
    rad_down = torch.nn.functional.interpolate(
        rad_values.transpose(1, 2), scale_factor=1.0 / sg.upsample_scale, mode="linear"
    ).transpose(1, 2)
    phase_sg = torch.cumsum(rad_down, dim=1) * 2.0 * torch.pi
    phase_up = torch.nn.functional.interpolate(
        phase_sg.transpose(1, 2) * sg.upsample_scale, scale_factor=sg.upsample_scale, mode="linear"
    ).transpose(1, 2)
    sine_waves = torch.sin(phase_up) * sg.sine_amp
    uv = (f0_up > sg.voiced_threshold).type(torch.float32)
    noise_amp = uv * sg.noise_std + (1.0 - uv) * sg.sine_amp / 3.0
    randn_noise = torch.randn_like(sine_waves)  # [1, T_audio, 9]
    sine_waves = sine_waves * uv + noise_amp * randn_noise
    har_source = gen.m_source.l_tanh(gen.m_source.l_linear(sine_waves)).transpose(1, 2).squeeze(1)  # [1, T_audio]

    har_spec, har_phase = gen.stft.transform(har_source)
    har = torch.cat([har_spec, har_phase], dim=1)  # [1, 22, T_stft]

    xg = dec_out
    for i in range(gen.num_upsamples):
        xg = torch.nn.functional.leaky_relu(xg, negative_slope=0.1)
        x_source = gen.noise_convs[i](har)
        x_source = gen.noise_res[i](x_source, s_dec)
        xg = gen.ups[i](xg)
        if i == gen.num_upsamples - 1:
            xg = gen.reflection_pad(xg)
        xg = xg + x_source
        xs = None
        for j in range(gen.num_kernels):
            rb_out = gen.resblocks[i * gen.num_kernels + j](xg, s_dec)
            xs = rb_out if xs is None else xs + rb_out
        xg = xs / gen.num_kernels
    xg = torch.nn.functional.leaky_relu(xg)
    xg = gen.conv_post(xg)
    spec = torch.exp(xg[:, : gen.post_n_fft // 2 + 1, :])
    phase = torch.sin(xg[:, gen.post_n_fft // 2 + 1 :, :])
    audio = gen.stft.inverse(spec, phase).squeeze()

    # Cross-check against direct model.forward_with_tokens with same seed!
    torch.manual_seed(seed)
    audio_direct, pred_dur_direct = model.forward_with_tokens(input_ids, ref_s, 1.0)
    direct_diff = (audio - audio_direct).abs().max().item()
    assert torch.equal(pred_dur, pred_dur_direct), "pred_dur mismatch vs direct forward!"
    assert direct_diff < 1e-6, f"Manual trace mismatch vs direct forward: {direct_diff}"

    # Save binaries in time-major [T, C] layout matching Pure-Tenon!
    np.array(input_ids_list, dtype="<i4").tofile(os.path.join(out_dir, "input_ids.i32"))
    ref_s.squeeze(0).numpy().astype("<f4").tofile(os.path.join(out_dir, "ref_s.f32"))
    rand_ini.squeeze(0).numpy().astype("<f4").tofile(os.path.join(out_dir, "sinegen_rand_ini.f32"))
    randn_noise.squeeze(0).numpy().astype("<f4").tofile(os.path.join(out_dir, "sinegen_randn.f32"))

    bert_dur.squeeze(0).numpy().astype("<f4").tofile(os.path.join(out_dir, "bert_dur.f32"))
    d_en.squeeze(0).T.contiguous().numpy().astype("<f4").tofile(os.path.join(out_dir, "d_en.f32"))
    d.squeeze(0).numpy().astype("<f4").tofile(os.path.join(out_dir, "d.f32"))
    dur_logits.squeeze(0).numpy().astype("<f4").tofile(os.path.join(out_dir, "dur_logits.f32"))
    pred_dur.numpy().astype("<i4").tofile(os.path.join(out_dir, "pred_dur.i32"))
    en.squeeze(0).T.contiguous().numpy().astype("<f4").tofile(os.path.join(out_dir, "en.f32"))
    F0_pred.squeeze(0).numpy().astype("<f4").tofile(os.path.join(out_dir, "F0_pred.f32"))
    N_pred.squeeze(0).numpy().astype("<f4").tofile(os.path.join(out_dir, "N_pred.f32"))
    t_en.squeeze(0).T.contiguous().numpy().astype("<f4").tofile(os.path.join(out_dir, "t_en.f32"))
    asr.squeeze(0).T.contiguous().numpy().astype("<f4").tofile(os.path.join(out_dir, "asr.f32"))
    dec_out.squeeze(0).T.contiguous().numpy().astype("<f4").tofile(os.path.join(out_dir, "dec_out.f32"))
    har_source.squeeze(0).numpy().astype("<f4").tofile(os.path.join(out_dir, "har_source.f32"))
    har.squeeze(0).T.contiguous().numpy().astype("<f4").tofile(os.path.join(out_dir, "har.f32"))
    spec.squeeze(0).T.contiguous().numpy().astype("<f4").tofile(os.path.join(out_dir, "spec.f32"))
    phase.squeeze(0).T.contiguous().numpy().astype("<f4").tofile(os.path.join(out_dir, "phase.f32"))
    audio_np = audio.numpy().astype("<f4")
    audio_np.tofile(os.path.join(out_dir, "audio.f32"))

    wav_path = os.path.join(model_dir, "samples", f"ref_{name}.wav")
    write_wav_pcm16(wav_path, audio_np, 24000)

    meta = {
        "name": name,
        "text": text,
        "phonemes": ps,
        "phoneme_len": len(ps),
        "ref_s_idx": ref_s_idx,
        "T_txt": len(input_ids_list),
        "T_frame": int(pred_dur.sum().item()),
        "T_f0": int(F0_pred.shape[-1]),
        "T_stft": int(har.shape[-1]),
        "T_audio": int(audio.shape[-1]),
        "duration_sec": round(float(audio.shape[-1]) / 24000.0, 4),
        "input_ids": input_ids_list,
        "pred_dur": [int(x) for x in pred_dur.tolist()],
        "seed": seed,
        "direct_trace_max_diff": direct_diff,
    }
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print(
        f"[ref:{name}] T_txt={meta['T_txt']}, T_frame={meta['T_frame']}, T_audio={meta['T_audio']} "
        f"({meta['duration_sec']:.2f}s), direct_diff={direct_diff:.2e} -> {wav_path}"
    )


def main():
    ap = argparse.ArgumentParser(description="Export Kokoro-82M weights, lexicon, and reference tensors")
    ap.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    config_path, pth_path, voice_path = ensure_downloads(args.model_dir)
    n_lex = export_lexicon(os.path.join(args.model_dir, "en_lexicon.tsv"))
    print(f"[export] Exported {n_lex} US English lexicon entries -> {os.path.join(args.model_dir, 'en_lexicon.tsv')}")

    model, pack = export_weights_and_voice(config_path, pth_path, voice_path, args.model_dir)
    capture_reference(model, pack, "short", TEXT_SHORT, args.model_dir, seed=args.seed)
    capture_reference(model, pack, "long", TEXT_LONG, args.model_dir, seed=args.seed)


if __name__ == "__main__":
    main()
