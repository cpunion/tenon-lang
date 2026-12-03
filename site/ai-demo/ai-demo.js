/* In-Browser Multilingual Quantized LLM Demo (@huggingface/transformers v4) */

const TRANSFORMERS_CDN = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/+esm";
const CACHE_NAME = "transformers-cache";

const DTYPE_SUFFIX = {
  fp32: "",
  fp16: "_fp16",
  int8: "_int8",
  uint8: "_uint8",
  q8: "_quantized",
  q4: "_q4",
  q4f16: "_q4f16",
};

function dtypeLabel(dt) {
  if (typeof dt === "string") return dt;
  return Object.values(dt).join("/");
}

const MODELS = {
  "gemma4-e2b": {
    id: "onnx-community/gemma-4-E2B-it-ONNX",
    label: "Gemma-4-E2B-IT",
    meta: "140+ langs · ~3.2 GB · WebGPU Flagship",
    kind: "gemma4",
    disableThinking: true,
    webgpuDtype: "q4f16",
    webgpuNoF16Dtype: "q4",
    cpuDtype: "q4",
    webgpuRecommended: true,
    weightPattern: (dtype) => {
      const s = DTYPE_SUFFIX[dtype] ?? `_${dtype}`;
      return [
        `onnx/decoder_model_merged${s}.onnx_data`,
        `onnx/embed_tokens${s}.onnx_data`,
      ];
    },
    systemPrompt: "You are a helpful, concise multilingual AI assistant. Reply directly in the same language as the user.",
  },
  "qwen35-2b": {
    id: "onnx-community/Qwen3.5-2B-ONNX",
    label: "Qwen3.5-2B",
    meta: "Multilingual · ~1.5 GB · Balanced",
    kind: "vlm",
    disableThinking: true,
    webgpuDtype: "q4f16",
    webgpuNoF16Dtype: "q4",
    cpuDtype: { decoder_model_merged: "q4", embed_tokens: "fp16", vision_encoder: "fp16" },
    weightPattern: (dtype) => {
      const dec = typeof dtype === "string" ? dtype : dtype.decoder_model_merged;
      const emb = typeof dtype === "string" ? dtype : dtype.embed_tokens;
      return [
        `onnx/decoder_model_merged${DTYPE_SUFFIX[dec] ?? `_${dec}`}.onnx_data`,
        `onnx/embed_tokens${DTYPE_SUFFIX[emb] ?? `_${emb}`}.onnx_data`,
      ];
    },
    systemPrompt: "You are a helpful, concise multilingual AI assistant. Reply directly in the same language as the user.",
  },
  "gemma3-1b": {
    id: "onnx-community/gemma-3-1b-it-ONNX",
    label: "Gemma-3-1B-IT",
    meta: "140+ langs · ~728 MB · WebGPU & CPU",
    kind: "causal",
    disableThinking: false,
    webgpuDtype: "q4f16",
    webgpuNoF16Dtype: "q4",
    cpuDtype: "int8",
    cpuUseExternalData: false,
    weightPattern: (dtype) => {
      if (dtype === "int8" || dtype === "uint8") return [`onnx/model_${dtype}.onnx`];
      return [`onnx/model${DTYPE_SUFFIX[dtype] ?? `_${dtype}`}.onnx_data`];
    },
    systemPrompt: "You are a helpful, concise multilingual AI assistant. Reply directly in the same language as the user.",
  },
  "qwen35-0.8b": {
    id: "onnx-community/Qwen3.5-0.8B-ONNX",
    label: "Qwen3.5-0.8B",
    meta: "Multilingual · ~615 MB · WebGPU & CPU",
    kind: "vlm",
    disableThinking: true,
    webgpuDtype: "q4f16",
    webgpuNoF16Dtype: "q4",
    cpuDtype: { decoder_model_merged: "q4", embed_tokens: "fp16", vision_encoder: "fp16" },
    weightPattern: (dtype) => {
      const dec = typeof dtype === "string" ? dtype : dtype.decoder_model_merged;
      const emb = typeof dtype === "string" ? dtype : dtype.embed_tokens;
      return [
        `onnx/decoder_model_merged${DTYPE_SUFFIX[dec] ?? `_${dec}`}.onnx_data`,
        `onnx/embed_tokens${DTYPE_SUFFIX[emb] ?? `_${emb}`}.onnx_data`,
      ];
    },
    systemPrompt: "You are a helpful, concise multilingual AI assistant. Reply directly in the same language as the user.",
  },
};

const els = {
  hwBadge: document.getElementById("ai-hw-badge"),
  statusBadge: document.getElementById("ai-status-badge"),
  cacheBadge: document.getElementById("ai-cache-badge"),
  clearCacheBtn: document.getElementById("ai-clear-cache-btn"),
  modelSelect: document.getElementById("ai-model-select"),
  deviceSelect: document.getElementById("ai-device-select"),
  mirrorSelect: document.getElementById("ai-mirror-select"),
  maxTokens: document.getElementById("ai-max-tokens"),
  maxTokensVal: document.getElementById("ai-max-tokens-val"),
  loadBtn: document.getElementById("ai-load-btn"),
  clearBtn: document.getElementById("ai-clear-btn"),
  progressWrap: document.getElementById("ai-progress-wrap"),
  progressFile: document.getElementById("ai-progress-file"),
  progressPct: document.getElementById("ai-progress-pct"),
  progressBar: document.getElementById("ai-progress-bar"),
  ttft: document.getElementById("ai-ttft"),
  tps: document.getElementById("ai-tps"),
  toks: document.getElementById("ai-toks"),
  chatLog: document.getElementById("ai-chat-log"),
  chatForm: document.getElementById("ai-chat-form"),
  promptInput: document.getElementById("ai-prompt-input"),
  sendBtn: document.getElementById("ai-send-btn"),
  stopBtn: document.getElementById("ai-stop-btn"),
  modelNote: document.getElementById("ai-model-note"),
};

const promptChips = Array.from(document.querySelectorAll("[data-prompt]"));

let tfLib = null;
let loadedSession = null; // { model, tokenizer, processor, kind }
let loadedKey = null;
let loadedBackend = null;
let loadedMirror = null;
let isLoading = false;
let isGenerating = false;
let stoppingCriteria = null;
let history = [];
let gpuCaps = { webgpu: false, f16: false };
let cacheStatus = {}; // key -> { exact: bool, any: bool }

function setStatus(text, kind) {
  els.statusBadge.textContent = text;
  els.statusBadge.className = `badge badge-${kind}`;
}

function appendMessage(role, text) {
  const div = document.createElement("div");
  div.className = `ai-msg ai-msg-${role}`;
  if (role !== "sys") {
    const label = document.createElement("span");
    label.className = "ai-msg-role";
    label.textContent = role === "user" ? "You" : (MODELS[loadedKey]?.label || "Assistant");
    div.appendChild(label);
    const body = document.createElement("span");
    body.className = "ai-msg-body";
    body.textContent = text;
    div.appendChild(body);
  } else {
    div.textContent = text;
  }
  els.chatLog.appendChild(div);
  els.chatLog.scrollTop = els.chatLog.scrollHeight;
  return div;
}

function sanitizeOutput(raw) {
  let s = raw.replace(/<think>[\s\S]*?<\/think>\s*/g, "");
  const openIdx = s.indexOf("<think>");
  if (openIdx !== -1) s = s.slice(0, openIdx);
  s = s.replace(/^\s*<\/think>\s*/g, "");
  return s;
}

function resolveBackend(modelSpec) {
  const pref = els.deviceSelect.value;
  const useWebGpu = pref === "webgpu" || (pref === "auto" && gpuCaps.webgpu);
  if (useWebGpu) {
    return {
      device: "webgpu",
      dtype: gpuCaps.f16 ? modelSpec.webgpuDtype : modelSpec.webgpuNoF16Dtype,
      label: "WebGPU",
    };
  }
  return {
    device: "wasm",
    dtype: modelSpec.cpuDtype,
    label: "CPU",
  };
}

function isCurrentSelectionLoaded() {
  if (!loadedSession || !loadedKey || !loadedBackend) return false;
  const key = els.modelSelect.value;
  const spec = MODELS[key];
  if (!spec || key !== loadedKey) return false;
  const backend = resolveBackend(spec);
  return (
    backend.device === loadedBackend.device &&
    dtypeLabel(backend.dtype) === dtypeLabel(loadedBackend.dtype) &&
    els.mirrorSelect.value === loadedMirror
  );
}

function renderModelOptions() {
  for (const opt of els.modelSelect.options) {
    const spec = MODELS[opt.value];
    if (!spec) continue;
    const st = cacheStatus[opt.value] || { exact: false, any: false };
    const prefix = st.exact
      ? "✓ [Cached] "
      : st.any
      ? "◐ [Cached · other mode] "
      : "○ ";
    opt.textContent = `${prefix}${spec.label} (${spec.meta})`;
  }
}

function syncUiState() {
  const key = els.modelSelect.value;
  const st = cacheStatus[key] || { exact: false, any: false };
  const ready = isCurrentSelectionLoaded();
  const busy = isLoading || isGenerating;

  if (els.cacheBadge) {
    if (st.exact) {
      els.cacheBadge.textContent = "Cached locally";
      els.cacheBadge.className = "badge badge-ok";
    } else if (st.any) {
      els.cacheBadge.textContent = "Cached (other backend)";
      els.cacheBadge.className = "badge badge-warn";
    } else {
      els.cacheBadge.textContent = "Not cached yet";
      els.cacheBadge.className = "badge badge-neutral";
    }
  }
  if (els.clearCacheBtn) {
    els.clearCacheBtn.hidden = !st.any;
    els.clearCacheBtn.disabled = busy || !st.any;
  }

  els.modelSelect.disabled = busy;
  els.deviceSelect.disabled = busy;
  els.mirrorSelect.disabled = busy;
  els.maxTokens.disabled = busy;
  els.clearBtn.disabled = busy;
  els.promptInput.disabled = busy;
  for (const chip of promptChips) {
    chip.disabled = busy;
  }

  if (isLoading) {
    els.loadBtn.disabled = true;
    els.loadBtn.textContent = "Loading...";
    els.sendBtn.disabled = true;
    els.sendBtn.textContent = "Loading...";
    els.stopBtn.hidden = true;
  } else if (isGenerating) {
    els.loadBtn.disabled = true;
    els.loadBtn.textContent = "Loaded";
    els.sendBtn.disabled = true;
    els.sendBtn.textContent = "Generating...";
    els.stopBtn.hidden = false;
    els.stopBtn.disabled = false;
  } else if (ready) {
    els.loadBtn.disabled = false;
    els.loadBtn.textContent = "Reload Model";
    els.sendBtn.disabled = false;
    els.sendBtn.textContent = "Send";
    els.stopBtn.hidden = true;
  } else {
    els.loadBtn.disabled = false;
    els.loadBtn.textContent = st.exact ? "Load Cached Model" : "Load Model";
    els.sendBtn.disabled = false;
    els.sendBtn.textContent = "Load & Send";
    els.stopBtn.hidden = true;
  }

  if (els.modelNote) {
    const spec = MODELS[key];
    const backend = spec ? resolveBackend(spec) : null;
    if (spec && backend && key === "gemma4-e2b" && backend.device === "wasm") {
      els.modelNote.textContent =
        "Gemma-4-E2B (~3.7 GB q4) works best on WebGPU. Browser 32-bit CPU/WASM tabs may hit memory limits — switch to WebGPU or select Gemma-3-1B / Qwen3.5-0.8B for CPU.";
    } else {
      els.modelNote.textContent =
        "Weights are fetched directly into browser Cache API (transformers-cache) — nothing is sent to any remote inference API.";
    }
  }
}

async function refreshCacheStatus() {
  const next = {};
  for (const k of Object.keys(MODELS)) {
    next[k] = { exact: false, any: false };
  }
  try {
    if (typeof caches !== "undefined") {
      const names = await caches.keys();
      if (names.includes(CACHE_NAME)) {
        const cache = await caches.open(CACHE_NAME);
        const requests = await cache.keys();
        const urls = requests.map((r) => r.url);
        for (const [key, spec] of Object.entries(MODELS)) {
          const modelUrls = urls.filter((u) => u.includes(`/${spec.id}/`));
          if (!modelUrls.length) continue;
          const activeDtype = resolveBackend(spec).dtype;
          const allDtypes = Array.from(
            new Set([spec.webgpuDtype, spec.webgpuNoF16Dtype, spec.cpuDtype])
          );
          const hasDtype = (dt) =>
            spec.weightPattern(dt).every((pat) => modelUrls.some((u) => u.includes(pat)));
          next[key] = {
            exact: hasDtype(activeDtype),
            any: allDtypes.some(hasDtype),
          };
        }
      }
    }
  } catch {
    // Ignore storage permission restrictions in private browsing
  }
  cacheStatus = next;
  renderModelOptions();
  syncUiState();
}

async function clearSelectedModelCache() {
  if (isLoading || isGenerating) return;
  const key = els.modelSelect.value;
  const spec = MODELS[key];
  if (!spec || typeof caches === "undefined") return;
  try {
    const names = await caches.keys();
    if (names.includes(CACHE_NAME)) {
      const cache = await caches.open(CACHE_NAME);
      const requests = await cache.keys();
      let deleted = 0;
      for (const req of requests) {
        if (req.url.includes(`/${spec.id}/`)) {
          await cache.delete(req);
          deleted += 1;
        }
      }
      if (deleted > 0) {
        appendMessage("sys", `Cleared ${deleted} cached file(s) for ${spec.label}.`);
      }
    }
  } catch (err) {
    appendMessage("sys", `Could not clear cache: ${err?.message || err}`);
  }
  await refreshCacheStatus();
}

async function detectHardware() {
  if ("gpu" in navigator) {
    try {
      const adapter = await navigator.gpu.requestAdapter();
      if (adapter) {
        gpuCaps.webgpu = true;
        gpuCaps.f16 = adapter.features.has("shader-f16");
      }
    } catch {
      gpuCaps.webgpu = false;
    }
  }
  if (gpuCaps.webgpu) {
    els.hwBadge.textContent = gpuCaps.f16 ? "WebGPU FP16 ready" : "WebGPU ready";
    els.hwBadge.className = "badge badge-ok";
  } else {
    els.hwBadge.textContent = "CPU mode (no WebGPU)";
    els.hwBadge.className = "badge badge-warn";
  }
  await refreshCacheStatus();
}

async function disposeLoaded() {
  if (loadedSession?.model && typeof loadedSession.model.dispose === "function") {
    try {
      await loadedSession.model.dispose();
    } catch {}
  }
  loadedSession = null;
  loadedKey = null;
  loadedBackend = null;
  loadedMirror = null;
}

async function loadSelectedModel({ autoSending = false } = {}) {
  if (isLoading || isGenerating) return false;
  const key = els.modelSelect.value;
  const spec = MODELS[key];
  if (!spec) return false;

  isLoading = true;
  syncUiState();
  els.progressWrap.hidden = false;
  els.progressBar.style.width = "2%";
  els.progressFile.textContent = "Initializing Transformers.js v4 runtime...";
  els.progressPct.textContent = "0%";
  setStatus("Loading model...", "info");

  try {
    if (!tfLib) {
      tfLib = await import(TRANSFORMERS_CDN);
    }
    tfLib.env.allowLocalModels = false;
    tfLib.env.remoteHost = els.mirrorSelect.value;

    const backend = resolveBackend(spec);
    await disposeLoaded();

    const fileProgress = new Map();
    const t0 = performance.now();

    const progress_callback = (info) => {
      if (!info) return;
      if (info.status === "progress_total" && typeof info.progress === "number") {
        const pct = Math.max(2, Math.min(100, info.progress));
        els.progressPct.textContent = `${Math.round(pct)}%`;
        els.progressBar.style.width = `${pct}%`;
        if (pct >= 99.5) {
          els.progressFile.textContent = "Compiling ONNX sessions...";
        }
      } else if (info.status === "progress" && info.file) {
        const pct = typeof info.progress === "number" ? info.progress : 0;
        fileProgress.set(info.file, pct);
        const shortName = info.file.split("/").pop();
        els.progressFile.textContent = `Fetching ${shortName} (${Math.round(pct)}%)...`;
        if (els.progressPct.textContent === "0%" && fileProgress.size > 0) {
          const avg = Array.from(fileProgress.values()).reduce((a, b) => a + b, 0) / fileProgress.size;
          els.progressBar.style.width = `${Math.max(4, Math.min(100, avg))}%`;
          els.progressPct.textContent = `${Math.round(avg)}%`;
        }
      } else if (info.status === "initiate" && info.file) {
        els.progressFile.textContent = `Loading ${info.file.split("/").pop()}...`;
      } else if (info.status === "ready") {
        els.progressFile.textContent = "Finalizing runtime...";
        els.progressPct.textContent = "100%";
        els.progressBar.style.width = "100%";
      }
    };

    let processor = null;
    let tokenizer = null;
    let model = null;

    const modelOpts = {
      device: backend.device,
      dtype: backend.dtype,
      progress_callback,
    };
    if (backend.device === "wasm" && spec.cpuUseExternalData === false) {
      modelOpts.use_external_data_format = false;
    }

    if (spec.kind === "gemma4") {
      processor = await tfLib.AutoProcessor.from_pretrained(spec.id, { progress_callback });
      tokenizer = processor.tokenizer;
      model = await tfLib.Gemma4ForConditionalGeneration.from_pretrained(spec.id, modelOpts);
    } else if (spec.kind === "vlm") {
      processor = await tfLib.AutoProcessor.from_pretrained(spec.id, { progress_callback });
      tokenizer = processor.tokenizer;
      model = await tfLib.AutoModelForImageTextToText.from_pretrained(spec.id, modelOpts);
    } else {
      tokenizer = await tfLib.AutoTokenizer.from_pretrained(spec.id, { progress_callback });
      model = await tfLib.AutoModelForCausalLM.from_pretrained(spec.id, modelOpts);
    }

    loadedSession = { model, tokenizer, processor, kind: spec.kind };
    loadedKey = key;
    loadedBackend = backend;
    loadedMirror = els.mirrorSelect.value;
    history = [];

    const elapsedSec = ((performance.now() - t0) / 1000).toFixed(1);
    const dtStr = dtypeLabel(backend.dtype);
    els.progressFile.textContent = `${spec.label} (${dtStr}) ready in ${elapsedSec}s`;
    els.progressPct.textContent = "100%";
    els.progressBar.style.width = "100%";
    appendMessage(
      "sys",
      `Loaded ${spec.label} (${dtStr} on ${backend.label}) in ${elapsedSec}s. Weights are now cached locally in your browser.`
    );
    isLoading = false;
    await refreshCacheStatus();
    if (autoSending) {
      setStatus("Generating...", "info");
    } else {
      setStatus(`${spec.label} · ${backend.label} (${dtStr})`, "ok");
    }
    return true;
  } catch (err) {
    const msg = err && err.message ? err.message : String(err);
    isLoading = false;
    els.progressFile.textContent = "Failed to load model";
    appendMessage(
      "sys",
      `Error loading ${spec.label}: ${msg}. Tip: for CPU/WASM or lower-RAM devices try Gemma-3-1B-IT or Qwen3.5-0.8B; on slow connections try HF Mirror.`
    );
    await refreshCacheStatus();
    syncUiState();
    setStatus("Load failed", "err");
    return false;
  } finally {
    isLoading = false;
    syncUiState();
  }
}

async function sendPrompt(promptText) {
  const text = promptText.trim();
  if (!text || !loadedSession || isGenerating || isLoading) return;

  const spec = MODELS[loadedKey];
  const { model, tokenizer, processor, kind } = loadedSession;

  isGenerating = true;
  syncUiState();
  setStatus("Generating...", "info");

  appendMessage("user", text);
  const assistantEl = appendMessage("assistant", "");
  const bodyEl = assistantEl.querySelector(".ai-msg-body");

  const messages = [
    { role: "system", content: spec.systemPrompt },
    ...history.slice(-6),
    { role: "user", content: text },
  ];

  const tStart = performance.now();
  let tFirstToken = null;
  let tokenCount = 0;
  let rawReply = "";

  els.ttft.textContent = "...";
  els.tps.textContent = "...";
  els.toks.textContent = "0";

  try {
    let inputs;
    if (kind === "gemma4") {
      const prompt = processor.apply_chat_template(messages, {
        enable_thinking: false,
        add_generation_prompt: true,
      });
      inputs = await processor(prompt, null, null, { add_special_tokens: false });
    } else if (kind === "vlm") {
      const prompt = processor.apply_chat_template(messages, {
        enable_thinking: false,
        add_generation_prompt: true,
      });
      inputs = tokenizer(prompt, { add_special_tokens: false });
    } else {
      const tplOpts = {
        add_generation_prompt: true,
        tokenize: true,
        return_dict: true,
      };
      if (spec.disableThinking) tplOpts.enable_thinking = false;
      inputs = tokenizer.apply_chat_template(messages, tplOpts);
    }

    stoppingCriteria = new tfLib.InterruptableStoppingCriteria();
    const streamer = new tfLib.TextStreamer(tokenizer, {
      skip_prompt: true,
      skip_special_tokens: true,
      callback_function: (chunk) => {
        const now = performance.now();
        if (tFirstToken === null) {
          tFirstToken = now;
          els.ttft.textContent = `${Math.round(tFirstToken - tStart)} ms`;
        }
        tokenCount += 1;
        rawReply += chunk;
        const clean = sanitizeOutput(rawReply);
        bodyEl.textContent = clean;
        els.toks.textContent = String(tokenCount);
        const genSec = Math.max(0.001, (now - tFirstToken) / 1000);
        if (tokenCount > 1) {
          els.tps.textContent = (tokenCount / genSec).toFixed(1);
        }
        els.chatLog.scrollTop = els.chatLog.scrollHeight;
      },
    });

    await model.generate({
      ...inputs,
      max_new_tokens: Number(els.maxTokens.value) || 256,
      do_sample: false,
      streamer,
      stopping_criteria: [stoppingCriteria],
    });

    const finalReply = sanitizeOutput(rawReply).trim();
    if (finalReply) {
      bodyEl.textContent = finalReply;
      history.push({ role: "user", content: text });
      history.push({ role: "assistant", content: finalReply });
    } else {
      bodyEl.textContent = "(Generation stopped before output)";
    }
    setStatus(`${spec.label} · ${loadedBackend.label} (${dtypeLabel(loadedBackend.dtype)})`, "ok");
  } catch (err) {
    const msg = err && err.message ? err.message : String(err);
    bodyEl.textContent = `Generation error: ${msg}`;
    setStatus("Error", "err");
  } finally {
    isGenerating = false;
    stoppingCriteria = null;
    syncUiState();
  }
}

async function loadAndSend(promptText) {
  const text = promptText.trim();
  if (!text || isLoading || isGenerating) return;
  if (!isCurrentSelectionLoaded()) {
    const ok = await loadSelectedModel({ autoSending: true });
    if (!ok) return;
  }
  await sendPrompt(text);
}

els.maxTokens.addEventListener("input", () => {
  els.maxTokensVal.textContent = els.maxTokens.value;
});

els.modelSelect.addEventListener("change", () => {
  syncUiState();
});

els.deviceSelect.addEventListener("change", () => {
  refreshCacheStatus();
});

els.mirrorSelect.addEventListener("change", () => {
  syncUiState();
});

els.loadBtn.addEventListener("click", () => {
  loadSelectedModel();
});

if (els.clearCacheBtn) {
  els.clearCacheBtn.addEventListener("click", clearSelectedModelCache);
}

els.clearBtn.addEventListener("click", () => {
  if (isLoading || isGenerating) return;
  history = [];
  els.chatLog.innerHTML = "";
  els.ttft.textContent = "—";
  els.tps.textContent = "—";
  els.toks.textContent = "0";
  appendMessage(
    "sys",
    isCurrentSelectionLoaded()
      ? `Conversation cleared. ${MODELS[loadedKey].label} is ready.`
      : "Conversation cleared. Click Load Model or Load & Send to begin."
  );
});

els.stopBtn.addEventListener("click", () => {
  if (stoppingCriteria) stoppingCriteria.interrupt();
});

els.chatForm.addEventListener("submit", (e) => {
  e.preventDefault();
  if (isLoading || isGenerating) return;
  const prompt = els.promptInput.value;
  if (!prompt.trim()) {
    els.promptInput.focus();
    return;
  }
  els.promptInput.value = "";
  loadAndSend(prompt);
});

els.promptInput.addEventListener("keydown", (e) => {
  if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
    e.preventDefault();
    if (!els.sendBtn.disabled && !isLoading && !isGenerating) {
      els.chatForm.requestSubmit();
    }
  }
});

for (const btn of promptChips) {
  btn.addEventListener("click", () => {
    if (isLoading || isGenerating) return;
    const p = btn.dataset.prompt || "";
    if (!p.trim()) return;
    els.promptInput.value = "";
    loadAndSend(p);
  });
}

renderModelOptions();
syncUiState();
detectHardware();
