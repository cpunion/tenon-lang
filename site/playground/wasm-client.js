/* Pure-WASM Tenon compiler bridge (zero external runtime or backend server). */
(function (global) {
  "use strict";

  const encoder = new TextEncoder();
  const decoder = new TextDecoder();

  let instancePromise = null;
  let cachedInfo = null;

  async function instantiateWasm(wasmUrl) {
    const resp = await fetch(wasmUrl);
    if (!resp.ok) {
      throw new Error(`Failed to fetch ${wasmUrl} (HTTP ${resp.status})`);
    }
    if (typeof WebAssembly.instantiateStreaming === "function") {
      try {
        const { instance } = await WebAssembly.instantiateStreaming(resp.clone(), {});
        return instance;
      } catch {
        // Fallback when static host does not serve application/wasm MIME type
      }
    }
    const bytes = await resp.arrayBuffer();
    const { instance } = await WebAssembly.instantiate(bytes, {});
    return instance;
  }

  function execOnInstance(instance, reqObj) {
    const { memory, tenon_wasm_alloc, tenon_wasm_free, tenon_wasm_exec } = instance.exports;
    const raw = encoder.encode(JSON.stringify(reqObj));
    const reqPtr = tenon_wasm_alloc(raw.length);
    if (!reqPtr) throw new Error("WASM alloc failed for request");

    new Uint8Array(memory.buffer, reqPtr, raw.length).set(raw);
    const slotPtr = tenon_wasm_alloc(8);
    if (!slotPtr) {
      tenon_wasm_free(reqPtr, raw.length);
      throw new Error("WASM alloc failed for output slots");
    }

    const t0 = performance.now();
    const rc = tenon_wasm_exec(reqPtr, raw.length, slotPtr, slotPtr + 4);
    const elapsedMs = performance.now() - t0;

    tenon_wasm_free(reqPtr, raw.length);
    const dv = new DataView(memory.buffer, slotPtr, 8);
    const outPtr = dv.getUint32(0, true);
    const outLen = dv.getUint32(4, true);
    tenon_wasm_free(slotPtr, 8);

    if (rc !== 0) {
      throw new Error(`tenon_wasm_exec failed with status ${rc}`);
    }
    const text = decoder.decode(new Uint8Array(memory.buffer, outPtr, outLen));
    tenon_wasm_free(outPtr, outLen);
    const parsed = JSON.parse(text);
    parsed._elapsed_ms = Math.round(elapsedMs * 10) / 10;
    return parsed;
  }

  const TenonWasm = {
    load(wasmUrl) {
      if (!instancePromise) {
        instancePromise = instantiateWasm(wasmUrl || "./tenon_playground.wasm").then((inst) => {
          cachedInfo = execOnInstance(inst, { action: "info" });
          return inst;
        });
      }
      return instancePromise;
    },
    async info(wasmUrl) {
      await TenonWasm.load(wasmUrl);
      return cachedInfo;
    },
    async exec(action, source, entry, wasmUrl) {
      const inst = await TenonWasm.load(wasmUrl);
      const req = { action, source: source || "" };
      if (entry) req.entry = entry;
      return execOnInstance(inst, req);
    },
  };

  global.TenonWasm = TenonWasm;
})(window);
