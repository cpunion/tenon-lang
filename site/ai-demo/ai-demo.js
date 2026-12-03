/* In-Browser Multilingual Quantized LLM Demo (@huggingface/transformers v3) */

const TRANSFORMERS_CDN = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1/+esm";

const MODELS = {
  "qwen25-0.5b": {
    id: "onnx-community/Qwen2.5-0.5B-Instruct",
    label: "Qwen2.5-0.5B-Instruct",
    webgpuDtype: "q4f16",
    webgpuNoF16Dtype: "q4",
    cpuDtype: "q8",
    systemPrompt: "You are a helpful, concise multilingual AI assistant. Reply in the same language as the user.",
  },
  "qwen3-0.6b": {
    id: "onnx-community/Qwen3-0.6B-ONNX",
    label: "Qwen3-0.6B",
    webgpuDtype: "q4f16",
    webgpuNoF16Dtype: "q4",
    cpuDtype: "q8",
    systemPrompt: "You are a concise multilingual assistant. Answer directly in the user's language.",
  },
  "gemma3-270m": {
    id: "onnx-community/gemma-3-270m-it-ONNX",
    label: "Gemma-3-270M-IT",
    webgpuDtype: "q4f16",
    webgpuNoF16Dtype: "q4",
    cpuDtype: "q4",
    systemPrompt: "You are a concise multilingual assistant.",
  },
  "smollm2-135m": {
    id: "HuggingFaceTB/SmolLM2-135M-Instruct",
    label: "SmolLM2-135M-Instruct",
    webgpuDtype: "q4f16",
    webgpuNoF16Dtype: "q4",
    cpuDtype: "q8",
    systemPrompt: "You are a helpful, concise assistant.",
  },
  "llama32-1b": {
    id: "onnx-community/Llama-3.2-1B-Instruct-q4f16",
    label: "Llama-3.2-1B-Instruct",
    webgpuDtype: "q4f16",
    webgpuNoF16Dtype: "q4f16",
    cpuDtype: "q4f16",
    systemPrompt: "You are a helpful, concise multilingual AI assistant.",
  },
};

const els = {
  hwBadge: document.getElementById("ai-hw-badge"),
  statusBadge: document.getElementById("ai-status-badge"),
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
};

let tfLib = null;
let generator = null;
let loadedKey = null;
let loadedBackend = null;
let isLoading = false;
let isGenerating = false;
let stoppingCriteria = null;
let history = [];
let gpuCaps = { webgpu: false, f16: false };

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

async function loadSelectedModel() {
  if (isLoading || isGenerating) return;
  const key = els.modelSelect.value;
  const spec = MODELS[key];
  if (!spec) return;

  isLoading = true;
  els.loadBtn.disabled = true;
  els.sendBtn.disabled = true;
  els.progressWrap.hidden = false;
  els.progressBar.style.width = "2%";
  els.progressFile.textContent = "Initializing runtime...";
  els.progressPct.textContent = "0%";
  setStatus("Loading model...", "info");

  try {
    if (!tfLib) {
      tfLib = await import(TRANSFORMERS_CDN);
    }
    tfLib.env.allowLocalModels = false;
    tfLib.env.remoteHost = els.mirrorSelect.value;

    const backend = resolveBackend(spec);
    if (generator && typeof generator.dispose === "function") {
      try { await generator.dispose(); } catch {}
      generator = null;
    }

    const fileProgress = new Map();
    const t0 = performance.now();

    generator = await tfLib.pipeline("text-generation", spec.id, {
      device: backend.device,
      dtype: backend.dtype,
      progress_callback: (info) => {
        if (!info) return;
        if (info.status === "progress" && info.file) {
          const pct = typeof info.progress === "number" ? info.progress : 0;
          fileProgress.set(info.file, pct);
          const avg = Array.from(fileProgress.values()).reduce((a, b) => a + b, 0) / fileProgress.size;
          const shortName = info.file.split("/").pop();
          els.progressFile.textContent = `Downloading ${shortName}...`;
          els.progressPct.textContent = `${Math.round(pct)}%`;
          els.progressBar.style.width = `${Math.max(4, Math.min(100, avg))}%`;
        } else if (info.status === "initiate" && info.file) {
          els.progressFile.textContent = `Fetching ${info.file.split("/").pop()}...`;
        } else if (info.status === "ready") {
          els.progressFile.textContent = "Compiling model...";
          els.progressPct.textContent = "100%";
          els.progressBar.style.width = "100%";
        }
      },
    });

    loadedKey = key;
    loadedBackend = backend;
    history = [];
    const elapsedSec = ((performance.now() - t0) / 1000).toFixed(1);
    els.progressFile.textContent = `${spec.label} (${backend.dtype}) ready in ${elapsedSec}s`;
    els.progressPct.textContent = "100%";
    els.progressBar.style.width = "100%";
    setStatus(`${spec.label} · ${backend.label} (${backend.dtype})`, "ok");
    els.sendBtn.disabled = false;
    appendMessage("sys", `Loaded ${spec.label} (${backend.dtype} on ${backend.label}) in ${elapsedSec}s. Try a prompt above or type in any language!`);
  } catch (err) {
    const msg = err && err.message ? err.message : String(err);
    setStatus("Load failed", "err");
    els.progressFile.textContent = "Failed to load model";
    appendMessage("sys", `Error loading ${spec.label}: ${msg}. Tip: try a smaller model (SmolLM2-135M / Gemma-3-270M), switch Execution Backend to CPU, or switch Weight Download Host to HF Mirror.`);
  } finally {
    isLoading = false;
    els.loadBtn.disabled = false;
  }
}

async function sendPrompt(promptText) {
  const text = promptText.trim();
  if (!text || !generator || isGenerating || isLoading) return;

  const spec = MODELS[loadedKey];
  isGenerating = true;
  els.sendBtn.disabled = true;
  els.loadBtn.disabled = true;
  els.stopBtn.hidden = false;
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
  let fullReply = "";

  els.ttft.textContent = "...";
  els.tps.textContent = "...";
  els.toks.textContent = "0";

  try {
    stoppingCriteria = new tfLib.InterruptableStoppingCriteria();
    const streamer = new tfLib.TextStreamer(generator.tokenizer, {
      skip_prompt: true,
      skip_special_tokens: true,
      callback_function: (chunk) => {
        const now = performance.now();
        if (tFirstToken === null) {
          tFirstToken = now;
          els.ttft.textContent = `${Math.round(tFirstToken - tStart)} ms`;
        }
        tokenCount += 1;
        fullReply += chunk;
        bodyEl.textContent = fullReply;
        els.toks.textContent = String(tokenCount);
        const genSec = Math.max(0.001, (now - tFirstToken) / 1000);
        if (tokenCount > 1) {
          els.tps.textContent = (tokenCount / genSec).toFixed(1);
        }
        els.chatLog.scrollTop = els.chatLog.scrollHeight;
      },
    });

    await generator(messages, {
      max_new_tokens: Number(els.maxTokens.value) || 256,
      do_sample: true,
      temperature: 0.6,
      top_p: 0.9,
      streamer,
      stopping_criteria: [stoppingCriteria],
    });

    if (fullReply.trim()) {
      history.push({ role: "user", content: text });
      history.push({ role: "assistant", content: fullReply.trim() });
    } else {
      bodyEl.textContent = "(Generation stopped before output)";
    }
    setStatus(`${spec.label} · ${loadedBackend.label} (${loadedBackend.dtype})`, "ok");
  } catch (err) {
    const msg = err && err.message ? err.message : String(err);
    bodyEl.textContent = `Generation error: ${msg}`;
    setStatus("Error", "err");
  } finally {
    isGenerating = false;
    stoppingCriteria = null;
    els.stopBtn.hidden = true;
    els.sendBtn.disabled = !generator;
    els.loadBtn.disabled = false;
  }
}

els.maxTokens.addEventListener("input", () => {
  els.maxTokensVal.textContent = els.maxTokens.value;
});

els.loadBtn.addEventListener("click", loadSelectedModel);

els.clearBtn.addEventListener("click", () => {
  history = [];
  els.chatLog.innerHTML = "";
  els.ttft.textContent = "—";
  els.tps.textContent = "—";
  els.toks.textContent = "0";
  appendMessage("sys", generator ? `Conversation cleared. ${MODELS[loadedKey].label} is ready.` : "Conversation cleared. Click Load Model to begin.");
});

els.stopBtn.addEventListener("click", () => {
  if (stoppingCriteria) stoppingCriteria.interrupt();
});

els.chatForm.addEventListener("submit", (e) => {
  e.preventDefault();
  const prompt = els.promptInput.value;
  if (!prompt.trim()) return;
  els.promptInput.value = "";
  sendPrompt(prompt);
});

els.promptInput.addEventListener("keydown", (e) => {
  if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
    e.preventDefault();
    if (!els.sendBtn.disabled) els.chatForm.requestSubmit();
  }
});

document.querySelectorAll("[data-prompt]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const p = btn.dataset.prompt || "";
    els.promptInput.value = p;
    if (generator && !isGenerating && !isLoading) {
      els.promptInput.value = "";
      sendPrompt(p);
    } else {
      els.promptInput.focus();
    }
  });
});

detectHardware();
