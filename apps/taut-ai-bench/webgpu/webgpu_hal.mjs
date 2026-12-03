// apps/taut-ai-bench/pure_taut/webgpu_hal.mjs
// Razor-Thin Generic Browser WebGPU HAL (~145 lines) for Pure-Taut WASM + WGSL Engines!
//
// Contains ZERO AI/model/GGUF/tokenizer/Transformer logic:
//   - Allocates GPUBuffers, uploads tensor byte slices requested by Taut WASM
//   - Resolves WGSL compute pipelines emitted by Taut `@kernel`
//   - Records batched compute dispatches with cached GPUBindGroups (zero per-token allocation!)
//   - Submits GPUCommandBuffer and reads back 1 Int32 result

const td = new TextDecoder("utf-8");
const te = new TextEncoder();

export async function createPureTautWebGpuRunner({ wasmBytes, wgslCode, fetchRange, maxCtx = 256, headerBytes = 12 * 1024 * 1024 }) {
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error("WebGPU adapter unavailable");
  const requiredFeatures = [];
  if (adapter.features.has("shader-f16")) requiredFeatures.push("shader-f16");
  if (adapter.features.has("subgroups")) requiredFeatures.push("subgroups");
  const device = await adapter.requestDevice({
    requiredFeatures,
    requiredLimits: {
      maxStorageBufferBindingSize: Math.min(adapter.limits.maxStorageBufferBindingSize, 1024 * 1024 * 1024),
      maxBufferSize: Math.min(adapter.limits.maxBufferSize, 2 * 1024 * 1024 * 1024),
    },
  });

  const shaderMod = device.createShaderModule({ code: wgslCode });
  const info = await shaderMod.getCompilationInfo();
  const errs = info.messages.filter((m) => m.type === "error");
  if (errs.length) throw new Error("Taut WGSL compile error: " + JSON.stringify(errs));

  const buffers = [null];
  const pendingUploads = [];
  const pipes = [null];
  const pipeByName = new Map();
  const bgCache = new Map();

  const uStride = 256;
  const maxDispatches = 512;
  const uBuf = device.createBuffer({ size: maxDispatches * uStride, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const uStaging = new ArrayBuffer(maxDispatches * uStride);
  const uI32 = new Int32Array(uStaging);
  const uF32 = new Float32Array(uStaging);
  const readBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });

  let slot = 0;
  let dispatches = [];
  let ex = null;

  const allocGpuBuf = (byteLen) => {
    const size = Math.max(64, Math.ceil(Number(byteLen) / 4) * 4);
    const buf = device.createBuffer({
      size,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });
    buffers.push(buf);
    return BigInt(buffers.length - 1);
  };

  const env = {
    tn_wgpu_buf_alloc: (byteLen) => allocGpuBuf(byteLen),
    tn_wgpu_tensor_register: (fileOff, byteLen) => {
      const h = allocGpuBuf(byteLen);
      pendingUploads.push({ idx: Number(h), fileOff: Number(fileOff), byteLen: Number(byteLen) });
      return h;
    },
    tn_wgpu_pipe_get: (namePtr, nameLen) => {
      const name = td.decode(new Uint8Array(ex.memory.buffer, Number(namePtr), Number(nameLen)));
      if (pipeByName.has(name)) return BigInt(pipeByName.get(name));
      const p = device.createComputePipeline({ layout: "auto", compute: { module: shaderMod, entryPoint: name } });
      pipes.push(p);
      const id = pipes.length - 1;
      pipeByName.set(name, id);
      return BigInt(id);
    },
    tn_wgpu_cmd_begin: () => {
      slot = 0;
      dispatches = [];
      return 1n;
    },
    tn_wgpu_dispatch: (pipe, b0, b1, b2, b3, b4, b5, nBufs, p0, p1, p2, p3, p4, f0, gx, gy, gz) => {
      const s = slot++;
      const base = (s * uStride) >> 2;
      uI32[base] = Number(p0);
      uI32[base + 1] = Number(p1);
      uI32[base + 2] = Number(p2);
      uI32[base + 3] = Number(p3);
      uI32[base + 4] = Number(p4);
      uI32[base + 5] = 0;
      uI32[base + 6] = 0;
      uI32[base + 7] = 0;
      uF32[base + 8] = f0;
      uF32[base + 9] = 0;
      uF32[base + 10] = 0;
      uF32[base + 11] = 0;
      const nb = Number(nBufs);
      const bs = [Number(b0), Number(b1), Number(b2), Number(b3), Number(b4), Number(b5)].slice(0, nb);
      dispatches.push({ pipe: Number(pipe), bs, uOff: s * uStride, gx: Number(gx), gy: Number(gy), gz: Number(gz) });
      return 1n;
    },
  };

  const { instance } = await WebAssembly.instantiate(wasmBytes, { env });
  ex = instance.exports;

  const writeText = (s) => {
    const raw = te.encode(String(s));
    const ptr = ex.taut_wasm_alloc_bytes(raw.length);
    new Uint8Array(ex.memory.buffer, ptr, raw.length).set(raw);
    return ex.taut_wasm_text_from_mem(ptr, raw.length);
  };
  const readText = (h) => {
    const ptr = ex.taut_wasm_text_ptr(h);
    const len = ex.taut_wasm_text_len(h);
    const s = td.decode(new Uint8Array(ex.memory.buffer, ptr, len));
    ex.taut_wasm_rc_dec(h);
    return s;
  };

  // Pass GGUF header bytes to Pure-Taut WASM for header/vocab/tensor parsing!
  const hdrAb = await fetchRange(0, headerBytes);
  const hdrU8 = new Uint8Array(hdrAb);
  const hdrPtr = ex.taut_wasm_alloc_bytes(hdrU8.byteLength);
  new Uint8Array(ex.memory.buffer, hdrPtr, hdrU8.byteLength).set(hdrU8);
  const hdrHandle = ex.taut_wasm_bytes_from_mem(hdrPtr, hdrU8.byteLength);
  const modelHandle = ex.wgpu_llama_init(hdrHandle, BigInt(maxCtx));
  ex.taut_wasm_rc_dec(hdrHandle);

  const meta = JSON.parse(readText(ex.wgpu_llama_meta_json(modelHandle)));
  if (!meta.valid) throw new Error("Pure-Taut WASM GGUF init failed");

  // Upload all tensor slices requested by Pure-Taut WASM in parallel batches
  for (let i = 0; i < pendingUploads.length; i += 8) {
    await Promise.all(pendingUploads.slice(i, i + 8).map(async (u) => {
      const ab = await fetchRange(u.fileOff, u.byteLen);
      const pad = Math.ceil(ab.byteLength / 4) * 4;
      if (pad === ab.byteLength) {
        device.queue.writeBuffer(buffers[u.idx], 0, ab);
      } else {
        const tmp = new Uint8Array(pad);
        tmp.set(new Uint8Array(ab));
        device.queue.writeBuffer(buffers[u.idx], 0, tmp);
      }
    }));
  }

  async function runStep(tokId, pos, computeLogits) {
    const tokBufH = Number(ex.wgpu_llama_encode_step(modelHandle, BigInt(tokId), BigInt(pos), computeLogits ? 1n : 0n));
    device.queue.writeBuffer(uBuf, 0, uStaging, 0, slot * uStride);
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    for (let i = 0; i < dispatches.length; i++) {
      const dp = dispatches[i];
      const pipe = pipes[dp.pipe];
      const key = `${dp.pipe}:${dp.bs.join(",")}:${dp.uOff}`;
      let bg = bgCache.get(key);
      if (!bg) {
        const entries = dp.bs.map((bh, idx) => ({ binding: idx, resource: { buffer: buffers[bh] } }));
        entries.push({ binding: dp.bs.length, resource: { buffer: uBuf, offset: dp.uOff, size: 48 } });
        bg = device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries });
        bgCache.set(key, bg);
      }
      pass.setPipeline(pipe);
      pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(dp.gx, dp.gy, dp.gz);
    }
    pass.end();
    if (computeLogits) enc.copyBufferToBuffer(buffers[tokBufH], 0, readBuf, 0, 4);
    device.queue.submit([enc.finish()]);
    if (!computeLogits) return -1;
    await readBuf.mapAsync(GPUMapMode.READ);
    const nextTok = new Int32Array(readBuf.getMappedRange())[0];
    readBuf.unmap();
    return nextTok;
  }

  return {
    meta,
    encodePrompt(prompt) {
      const h = writeText(prompt);
      const csv = readText(ex.wgpu_llama_encode_prompt(modelHandle, h));
      ex.taut_wasm_rc_dec(h);
      return csv.split(",").map(Number);
    },
    encodeChat(sysMsg, userMsg) {
      const hs = writeText(sysMsg);
      const hu = writeText(userMsg);
      const csv = readText(ex.wgpu_llama_encode_chat(modelHandle, hs, hu));
      ex.taut_wasm_rc_dec(hs);
      ex.taut_wasm_rc_dec(hu);
      return csv.split(",").map(Number);
    },
    decodeToken(tokId) {
      return readText(ex.wgpu_llama_decode_token(modelHandle, BigInt(tokId)));
    },
    runStep,
    dispose() {
      ex.taut_wasm_rc_dec(modelHandle);
      for (const b of buffers) if (b) b.destroy();
      uBuf.destroy();
      readBuf.destroy();
      return Number(ex.taut_wasm_live_objects());
    },
  };
}
