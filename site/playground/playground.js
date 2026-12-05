/* Taut Pure-WASM Browser Playground Controller */
(function () {
  "use strict";

  const presets = window.TAUT_PRESETS || [];
  const editor = document.getElementById("pg-editor");
  const highlightEl = document.getElementById("pg-highlight");
  const gutter = document.getElementById("pg-gutter");
  const presetSelect = document.getElementById("pg-preset");
  const presetDesc = document.getElementById("pg-preset-desc");
  const statusEl = document.getElementById("pg-status");
  const statusText = document.getElementById("pg-status-text");
  const outputEl = document.getElementById("pg-output");
  const outputTitle = document.getElementById("pg-output-title");
  const cursorInfo = document.getElementById("pg-cursor");

  if (!editor || !outputEl) return;

  function esc(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function syncHighlight() {
    if (!highlightEl) return;
    // Append trailing space when ending with newline so final empty line matches textarea height
    const raw = editor.value.endsWith("\n") ? editor.value + " " : editor.value;
    if (window.TautHighlight) {
      highlightEl.innerHTML = window.TautHighlight.highlight(raw, "taut");
    } else {
      highlightEl.textContent = raw;
    }
    highlightEl.scrollTop = editor.scrollTop;
    highlightEl.scrollLeft = editor.scrollLeft;
  }

  function updateGutter() {
    const lines = editor.value.split("\n").length;
    let out = "";
    for (let i = 1; i <= lines; i += 1) {
      out += i + (i === lines ? "" : "\n");
    }
    gutter.textContent = out;
    gutter.scrollTop = editor.scrollTop;
    syncHighlight();
  }

  function updateCursor() {
    const pos = editor.selectionStart || 0;
    const before = editor.value.slice(0, pos).split("\n");
    if (cursorInfo) {
      cursorInfo.textContent = `Ln ${before.length}, Col ${before[before.length - 1].length + 1}`;
    }
  }

  function jumpToLine(lineNum) {
    const lines = editor.value.split("\n");
    const target = Math.max(1, Math.min(lineNum || 1, lines.length));
    let offset = 0;
    for (let i = 0; i < target - 1; i += 1) {
      offset += lines[i].length + 1;
    }
    editor.focus();
    editor.setSelectionRange(offset, offset + (lines[target - 1] || "").length);
    const approxLineH = 21.5;
    editor.scrollTop = Math.max(0, (target - 5) * approxLineH);
    gutter.scrollTop = editor.scrollTop;
    if (highlightEl) {
      highlightEl.scrollTop = editor.scrollTop;
      highlightEl.scrollLeft = editor.scrollLeft;
    }
    updateCursor();
  }

  function encodeShareCode(src) {
    const bytes = new TextEncoder().encode(src);
    let bin = "";
    for (let i = 0; i < bytes.length; i += 1) bin += String.fromCharCode(bytes[i]);
    return btoa(bin).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
  }

  function decodeShareCode(b64) {
    const pad = b64.replace(/-/g, "+").replace(/_/g, "/");
    const bin = atob(pad + "=".repeat((4 - (pad.length % 4)) % 4));
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i += 1) bytes[i] = bin.charCodeAt(i);
    return new TextDecoder().decode(bytes);
  }

  function loadPresetById(id) {
    const p = presets.find((x) => x.id === id) || presets[0];
    if (!p) return null;
    presetSelect.value = p.id;
    editor.value = p.source;
    if (presetDesc) {
      presetDesc.innerHTML = `<span><strong>${esc(p.pillar)}:</strong> ${esc(p.description)}</span>`;
    }
    updateGutter();
    updateCursor();
    return p;
  }

  function renderGhostRecords(ghosts) {
    if (!ghosts || !ghosts.length) return "";
    const rows = ghosts.map((g) => {
      const sz = g.runtime_size_bytes != null ? `${g.runtime_size_bytes} B (align ${g.runtime_align_bytes})` : "erased";
      return `<tr>
        <td><code>${esc(g.record)}</code></td>
        <td>${g.ghost_fields.map((f) => `<code>${esc(f)}</code>`).join(", ")}</td>
        <td class="num-col">${g.total_fields} &rarr; ${g.runtime_fields}</td>
        <td class="num-col">${esc(sz)}</td>
      </tr>`;
    }).join("");
    return `<div class="pg-card">
      <div class="pg-card-head">
        <span>Ghost Field Runtime Erasure (Cranelift JIT &amp; LLVM AOT)</span>
        <span class="badge badge-ok">0 B runtime overhead</span>
      </div>
      <div class="table-wrapper" style="margin-top:0;border:0;border-radius:0;">
        <table class="data-table">
          <thead><tr><th>Record</th><th>Erased Ghost Fields</th><th class="num-col">Fields</th><th class="num-col">Runtime Layout</th></tr></thead>
          <tbody>${rows}</tbody>
        </table>
      </div>
    </div>`;
  }

  function renderModelCheckCases(cases) {
    if (!cases || !cases.length) return "";
    const items = cases.map((c) => {
      const badgeCls = c.passed ? "badge-ok" : "badge-err";
      const label = c.passed
        ? (c.expect_violation ? "NEGATIVE CONTROL HIT" : "PROVED")
        : "FAILED";
      const faultBadge = c.fault_traversed === true
        ? `<span class="badge badge-info">fault_traversed = true</span>`
        : (c.fault_traversed === false ? `<span class="badge badge-warn">fault_traversed = false</span>` : "");
      const trace = (c.counterexample_trace && c.counterexample_trace.length)
        ? `<div class="pg-trace"><strong>Counterexample trace:</strong> ${esc(c.counterexample_trace.join(" -> "))}</div>`
        : "";
      const cycle = (c.counterexample_cycle_events && c.counterexample_cycle_events.length)
        ? `<div class="pg-trace"><strong>Fairness lasso cycle:</strong> ${esc(c.counterexample_cycle_events.join(" -> "))}</div>`
        : "";
      const inv = c.violated_invariant
        ? `<div style="font-size:.83rem;color:var(--muted);">Triggered invariant: <code>${esc(c.violated_invariant)}</code></div>`
        : "";
      const reason = c.reason
        ? `<div style="font-size:.83rem;color:var(--muted);">${esc(c.reason)}</div>`
        : "";
      return `<div class="pg-mc-case">
        <div class="pg-diag-head">
          <div><strong>${esc(c.protocol)} :: ${esc(c.case_name)}</strong></div>
          <div style="display:flex;gap:.35rem;flex-wrap:wrap;">
            <span class="badge ${badgeCls}">${label}</span>
            <span class="badge badge-neutral">${esc(c.verdict)}</span>
            <span class="badge badge-neutral">${c.states_explored} states</span>
            ${faultBadge}
          </div>
        </div>
        ${inv}${reason}${trace}${cycle}
      </div>`;
    }).join("");
    return `<div class="pg-card">
      <div class="pg-card-head">
        <span>Shared-MIR Model Checker (BFS + Tarjan-SCC Liveness)</span>
        <span class="badge badge-neutral">${cases.length} check(s)</span>
      </div>
      <div class="pg-card-body">${items}</div>
    </div>`;
  }

  function renderDiagnostics(diags) {
    if (!diags || !diags.length) return "";
    return diags.map((d) => {
      const cls = d.wasm_smt_deferred ? "pg-diag-item is-wasm-note" : "pg-diag-item";
      const badgeCls = d.wasm_smt_deferred ? "badge-info" : "badge-err";
      const notes = (d.notes && d.notes.length)
        ? `<ul class="pg-diag-notes">${d.notes.map((n) => `<li>${esc(n)}</li>`).join("")}</ul>`
        : "";
      const ceKeys = d.counterexample ? Object.keys(d.counterexample) : [];
      const ce = ceKeys.length
        ? `<div class="pg-trace"><strong>Counterexample:</strong> ${ceKeys.map((k) => `${esc(k)} = ${esc(d.counterexample[k])}`).join(", ")}</div>`
        : "";
      return `<div class="${cls}">
        <div class="pg-diag-head">
          <span class="badge ${badgeCls}">${esc(d.code)}</span>
          <button type="button" class="pg-jump-btn" data-jump-line="${d.line}">Ln ${d.line}, Col ${d.col}</button>
        </div>
        <div style="font-weight:620;font-size:.9rem;">${esc(d.message)}</div>
        ${ce}${notes}
      </div>`;
    }).join("");
  }

  function renderProofs(proofs) {
    if (!proofs || !proofs.length) return "";
    const items = proofs.slice(0, 60).map((p) => {
      const cls = p.tier === "L0Fast" ? "badge-ok" : "badge-info";
      return `<li>
        <span>${esc(p.obligation)}</span>
        <span style="display:flex;gap:.35rem;align-items:center;flex:none;">
          <span class="badge ${cls}">${esc(p.tier)}</span>
          <button type="button" class="pg-jump-btn" data-jump-line="${p.line}">L${p.line}</button>
        </span>
      </li>`;
    }).join("");
    return `<div class="pg-card">
      <div class="pg-card-head">
        <span>Discharged Proof Obligations</span>
        <span class="badge badge-ok">${proofs.length} proved</span>
      </div>
      <div class="pg-card-body"><ul class="pg-proof-list">${items}</ul></div>
    </div>`;
  }

  function renderResponse(res) {
    const elapsed = res._elapsed_ms != null ? `${res._elapsed_ms} ms` : "";
    const summary = res.summary || {};

    if (res.parse_error) {
      const pe = res.parse_error;
      outputEl.innerHTML = `
        <div class="pg-banner" data-verdict="err">
          <strong>Syntax Error</strong>
          <span class="meta">${esc(elapsed)}</span>
        </div>
        <div class="pg-diag-item">
          <div class="pg-diag-head">
            <span class="badge badge-err">PARSE</span>
            <button type="button" class="pg-jump-btn" data-jump-line="${pe.line}">Ln ${pe.line}, Col ${pe.col}</button>
          </div>
          <div style="font-weight:620;">${esc(pe.message)}</div>
        </div>`;
      return;
    }

    if (res.action === "format" && res.ok) {
      editor.value = res.formatted;
      updateGutter();
      updateCursor();
      outputEl.innerHTML = `<div class="pg-banner" data-verdict="ok">
        <strong>Formatted with canonical Taut formatter</strong>
        <span class="meta">${esc(elapsed)}</span>
      </div>`;
      return;
    }

    if (res.action === "tla") {
      const specs = res.tla_specs || [];
      if (!specs.length) {
        outputEl.innerHTML = `<div class="pg-banner" data-verdict="warn">
          <strong>No protocol or StateMachine found for TLA+ export</strong>
          <span class="meta">${esc(elapsed)}</span>
        </div>
        <div class="callout callout-info">
          <strong>Tip</strong>
          <p>Switch to the <em>Code-as-Verification + ghost</em> or <em>Protocol &amp; Lock Lattice + TLA+</em> preset to inspect generated TLA+ specifications.</p>
        </div>`;
        return;
      }
      const hlTla = (s) => (window.TautHighlight ? window.TautHighlight.highlight(s, "tla") : esc(s));
      const blocks = specs.map((s) => `<div class="pg-card">
        <div class="pg-card-head"><span>${esc(s.name)}.tla</span><span class="badge badge-info">TLA+ Spec</span></div>
        <pre class="pg-code-out">${hlTla(s.tla)}</pre>
        <div class="pg-card-head" style="border-top:1px solid var(--line);"><span>${esc(s.name)}.cfg</span><span class="badge badge-neutral">TLC Config</span></div>
        <pre class="pg-code-out">${hlTla(s.cfg)}</pre>
      </div>`).join("");
      outputEl.innerHTML = `<div class="pg-banner" data-verdict="ok">
        <strong>Exported ${specs.length} TLA+ specification(s)</strong>
        <span class="meta">${esc(elapsed)}</span>
      </div>${blocks}`;
      return;
    }

    if (res.action === "quint") {
      const specs = res.quint_specs || [];
      if (!specs.length) {
        outputEl.innerHTML = `<div class="pg-banner" data-verdict="warn">
          <strong>No StateMachine found for Quint export</strong>
          <span class="meta">${esc(elapsed)}</span>
        </div>
        <div class="callout callout-info">
          <strong>Tip</strong>
          <p>Switch to the <em>Code-as-Verification + @ghost</em> or <em>Lock Lattice &amp; Fenced Lease + TLA+</em> preset to export executable Quint (<code>.qnt</code>) specifications.</p>
        </div>`;
        return;
      }
      const blocks = specs.map((s) => `<div class="pg-card">
        <div class="pg-card-head"><span>${esc(s.name)}.qnt</span><span class="badge badge-info">Quint Spec</span></div>
        <pre class="pg-code-out">${esc(s.quint)}</pre>
        <div class="pg-card-head" style="border-top:1px solid var(--line);"><span>${esc(s.name)}.scope.json</span><span class="badge badge-neutral">Quint Scope</span></div>
        <pre class="pg-code-out">${esc(s.scope)}</pre>
      </div>`).join("");
      outputEl.innerHTML = `<div class="pg-banner" data-verdict="ok">
        <strong>Exported ${specs.length} Quint specification(s)</strong>
        <span class="meta">${esc(elapsed)}</span>
      </div>${blocks}`;
      return;
    }

    if (res.action === "mir") {
      const verdict = res.ok ? "ok" : "err";
      outputEl.innerHTML = `
        <div class="pg-banner" data-verdict="${verdict}">
          <strong>${res.ok ? "Typed SSA/CFG MIR Lowered &amp; Verified" : "MIR Lowering Error"}</strong>
          <span class="meta">${esc(elapsed)}</span>
        </div>
        ${renderGhostRecords(summary.ghost_records)}
        ${res.mir_text ? `<div class="pg-card">
          <div class="pg-card-head"><span>Unified Shared-MIR (SSA CFG)</span><span class="badge badge-ok">verify_mir_program: PASS</span></div>
          <pre class="pg-code-out">${window.TautHighlight ? window.TautHighlight.highlight(res.mir_text, "mir") : esc(res.mir_text)}</pre>
        </div>` : ""}`;
      return;
    }

    // Check / Run / Model Check
    const onlyWasmSmtDeferred = !res.ok && summary.diagnostic_count > 0 && summary.diagnostic_count === summary.wasm_smt_deferred_count;
    const verdict = res.ok ? "ok" : (onlyWasmSmtDeferred ? "warn" : "err");
    const headline = res.ok
      ? (res.action === "run"
        ? `Executed \`${res.run_entry}()\` in Shared-MIR`
        : res.action === "modelcheck"
          ? `Model Check Passed (${summary.modelcheck_states || 0} states explored)`
          : "Verification Passed")
      : (onlyWasmSmtDeferred
        ? "L0 Proofs Passed — L1 SMT Obligation Needs Local Z3"
        : (res.error || "Verification Failed"));

    let html = `<div class="pg-banner" data-verdict="${verdict}">
      <strong>${esc(headline)}</strong>
      <span class="meta">${esc(elapsed)}</span>
    </div>`;

    // Metric pills
    const pills = [];
    if (summary.l0_proofs) pills.push(`<span class="badge badge-ok">${summary.l0_proofs} L0 proofs</span>`);
    if (summary.bounds_checks_elided) pills.push(`<span class="badge badge-ok">&#x26A1; ${summary.bounds_checks_elided} bounds elided</span>`);
    if (summary.overflow_free_ops) pills.push(`<span class="badge badge-ok">&#x26A1; ${summary.overflow_free_ops} nsw overflow-free</span>`);
    if (summary.nonzero_divs_proved) pills.push(`<span class="badge badge-ok">${summary.nonzero_divs_proved} div!=0 proved</span>`);
    if (summary.farkas_kernel_audited) pills.push(`<span class="badge badge-info">&#x1F6E1; ${summary.farkas_kernel_audited} Farkas kernel</span>`);
    if (summary.modelcheck_cases) pills.push(`<span class="badge badge-info">${summary.modelcheck_cases} model check(s) · ${summary.modelcheck_states} states</span>`);
    if (summary.ghost_records && summary.ghost_records.length) pills.push(`<span class="badge badge-ok">${summary.ghost_records.length} ghost record(s) erased</span>`);
    if (res.mir_verified) pills.push(`<span class="badge badge-ok">MIR verified</span>`);
    if (summary.diagnostic_count) pills.push(`<span class="badge ${onlyWasmSmtDeferred ? "badge-info" : "badge-err"}">${summary.diagnostic_count} diagnostic(s)</span>`);
    if (pills.length) html += `<div class="pg-metrics">${pills.join("")}</div>`;

    if (res.action === "run" && res.ok) {
      const stdoutText = (res.stdout && res.stdout.length) ? res.stdout.join("\n") : "(no stdout emitted)";
      html += `<div class="pg-card">
        <div class="pg-card-head">
          <span>Shared-MIR Execution Output (<code>${esc(res.run_entry)}()</code>)</span>
          <span class="badge badge-ok">Return: ${esc(res.run_value)}</span>
        </div>
        <div class="pg-card-body">
          <div class="pg-stdout">${esc(stdoutText)}</div>
        </div>
      </div>`;
    }

    html += renderDiagnostics(res.diagnostics);
    html += renderModelCheckCases(res.model_check_cases);
    html += renderGhostRecords(summary.ghost_records);
    html += renderProofs(res.proofs);

    if (res.action === "modelcheck" && (!res.model_check_cases || !res.model_check_cases.length) && res.ok) {
      html += `<div class="callout callout-info">
        <strong>No @verify.model_check or StateMachine blocks in this file</strong>
        <p>Add an <code>impl StateMachine</code> + <code>@verify.model_check(...)</code> or switch to the <em>Code-as-Verification</em> / <em>WF vs SF Liveness</em> presets.</p>
      </div>`;
    }

    outputEl.innerHTML = html;
  }

  async function runAction(action) {
    const labelMap = {
      check: "Static Verification (Zero-Annot. + L0 + ghost + protocols)",
      run: "Verify & Run (Shared-MIR Evaluator)",
      modelcheck: "Exhaustive Model Check (BFS + Tarjan SCC)",
      tla: "TLA+ Export",
      quint: "Quint (.qnt) Export",
      mir: "Unified Shared-MIR Inspection",
      format: "Format Source"
    };
    if (outputTitle) outputTitle.textContent = labelMap[action] || action;
    outputEl.innerHTML = `<div class="pg-banner"><strong>Running ${esc(action)}...</strong></div>`;
    try {
      const res = await window.TautWasm.exec(action, editor.value);
      renderResponse(res);
    } catch (err) {
      outputEl.innerHTML = `<div class="pg-banner" data-verdict="err">
        <strong>Compiler Execution Error</strong>
      </div>
      <div class="pg-diag-item"><div>${esc(err && err.message ? err.message : String(err))}</div></div>`;
    }
  }

  // Populate presets dropdown
  presets.forEach((p) => {
    const opt = document.createElement("option");
    opt.value = p.id;
    opt.textContent = `${p.pillar} — ${p.title}`;
    presetSelect.appendChild(opt);
  });

  presetSelect.addEventListener("change", () => {
    const p = loadPresetById(presetSelect.value);
    history.replaceState(null, "", `#preset=${encodeURIComponent(p.id)}`);
    if (p) runAction(p.defaultAction || "check");
  });

  // Action buttons
  document.querySelectorAll("[data-pg-action]").forEach((btn) => {
    btn.addEventListener("click", () => runAction(btn.dataset.pgAction));
  });

  const shareBtn = document.getElementById("pg-share");
  if (shareBtn) {
    shareBtn.addEventListener("click", async () => {
      const hash = `#code=${encodeShareCode(editor.value)}`;
      history.replaceState(null, "", hash);
      const url = window.location.href;
      try {
        await navigator.clipboard.writeText(url);
        shareBtn.textContent = "Link Copied";
      } catch {
        shareBtn.textContent = "URL Updated";
      }
      setTimeout(() => { shareBtn.textContent = "Share URL"; }, 1800);
    });
  }

  const dlBtn = document.getElementById("pg-download");
  if (dlBtn) {
    dlBtn.addEventListener("click", () => {
      const blob = new Blob([editor.value], { type: "text/plain;charset=utf-8" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = `${presetSelect.value || "taut_playground"}.taut`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 1000);
    });
  }

  // Click-to-jump from diagnostic/proof line badges
  outputEl.addEventListener("click", (e) => {
    const btn = e.target.closest("[data-jump-line]");
    if (btn) {
      jumpToLine(parseInt(btn.dataset.jumpLine, 10));
    }
  });

  // Editor ergonomics: line numbers, scroll sync, Tab indent, shortcuts
  editor.addEventListener("input", () => { updateGutter(); updateCursor(); });
  editor.addEventListener("scroll", () => {
    gutter.scrollTop = editor.scrollTop;
    if (highlightEl) {
      highlightEl.scrollTop = editor.scrollTop;
      highlightEl.scrollLeft = editor.scrollLeft;
    }
  });
  editor.addEventListener("click", updateCursor);
  editor.addEventListener("keyup", updateCursor);
  editor.addEventListener("keydown", (e) => {
    if (e.key === "Tab") {
      e.preventDefault();
      const s = editor.selectionStart;
      const end = editor.selectionEnd;
      editor.value = editor.value.slice(0, s) + "    " + editor.value.slice(end);
      editor.selectionStart = editor.selectionEnd = s + 4;
      updateGutter();
      updateCursor();
    } else if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
      e.preventDefault();
      runAction(e.shiftKey ? "modelcheck" : "run");
    } else if ((e.metaKey || e.ctrlKey) && e.shiftKey && e.key.toLowerCase() === "f") {
      e.preventDefault();
      runAction("format");
    }
  });

  // Parse initial URL hash (#preset=... or #code=...)
  let initialAction = "run";
  const hash = (window.location.hash || "").replace(/^#/, "");
  const params = new URLSearchParams(hash);
  if (params.get("code")) {
    try {
      editor.value = decodeShareCode(params.get("code"));
      if (presetDesc) presetDesc.innerHTML = "<span><strong>Shared snippet:</strong> Loaded from URL hash.</span>";
      updateGutter();
      updateCursor();
      initialAction = params.get("action") || "check";
    } catch {
      const p = loadPresetById("refinements");
      initialAction = p ? p.defaultAction : "check";
    }
  } else {
    const pid = params.get("preset") || "refinements";
    const p = loadPresetById(pid);
    initialAction = params.get("action") || (p ? p.defaultAction : "check");
  }

  // Boot the in-browser Taut compiler
  window.TautWasm.info("./taut_playground.wasm")
    .then((info) => {
      if (statusEl) statusEl.dataset.state = "ready";
      if (statusText) {
        statusText.textContent = `Compiler ready · v${info.version} · runs locally in browser`;
      }
      runAction(initialAction);
    })
    .catch((err) => {
      if (statusEl) statusEl.dataset.state = "error";
      if (statusText) statusText.textContent = "Compiler failed to load";
      outputEl.innerHTML = `<div class="pg-banner" data-verdict="err">
        <strong>Could not load browser compiler</strong>
      </div>
      <div class="callout">
        <strong>Local HTTP server required</strong>
        <p>${esc(err && err.message ? err.message : String(err))}. When previewing locally, serve <code>site/</code> with <code>python3 -m http.server -d site 8080</code>.</p>
      </div>`;
    });
})();
