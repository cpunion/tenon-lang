#!/usr/bin/env python3
"""CI verifier for README.md examples, website AI/Cookbook snippets,
Playground WASM presets, and the Browser Multilingual AI Demo (`site/ai-demo/`)."""

import html
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TAUT_BIN = Path(os.environ.get("TAUT_BIN", str(ROOT / "target/release/taut")))


def run_taut_check(label: str, source: str) -> None:
    src = source if "fn main" in source else (source + "\npub fn main() Int { 0 }\n")
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / f"{label}.taut"
        p.write_text(src, encoding="utf-8")
        r = subprocess.run([str(TAUT_BIN), "check", str(p)], capture_output=True, text=True)
        first = (r.stdout.strip().splitlines() or r.stderr.strip().splitlines() or [""])[0]
        if r.returncode != 0:
            raise RuntimeError(f"{label} failed `taut check`:\n{r.stdout}\n{r.stderr}")
        print(f"  [OK] {label}: {first}")


def verify_generated_site_in_sync() -> None:
    print("0. Verifying auto-generated site/ & README.md sections match live compiler/stdlib/benchmark sources...")
    r = subprocess.run(
        [sys.executable, str(ROOT / "scripts/sync_site.py"), "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        raise RuntimeError(f"`scripts/sync_site.py --check` failed:\n{r.stdout}\n{r.stderr}")
    for line in r.stdout.strip().splitlines():
        if "CHECK PASSED" in line:
            print(f"  [OK] {line.strip()}")


def verify_readme_examples() -> None:
    print("1. Verifying ALL Taut code blocks across README.md, docs/, site/, and examples/literate/ via `taut doctest`...")
    r = subprocess.run(
        [str(TAUT_BIN), "doctest", "--verbose", "README.md", "docs", "site", "examples/literate"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        raise RuntimeError(f"`taut doctest` failed:\n{r.stdout}\n{r.stderr}")
    for line in r.stdout.strip().splitlines():
        if line.startswith("Doctest PASSED") or line.strip().startswith("[OK]"):
            print(f"  {line.strip()}")


def verify_website_cookbook_ai_examples() -> None:
    print("2. Verifying negative control referenced by Cookbook & Overview (`bad_nn_shape.taut`)...")
    # Also verify negative control referenced by Cookbook & Overview still fails closed
    bad = ROOT / "examples/showcase/bad_nn_shape.taut"
    r = subprocess.run([str(TAUT_BIN), "check", str(bad)], capture_output=True, text=True)
    assert r.returncode != 0 and "E0440" in (r.stdout + r.stderr), (
        f"Expected bad_nn_shape.taut to fail with E0440, got rc={r.returncode}"
    )
    print("  [OK] cookbook negative control `bad_nn_shape.taut` fails closed with E0440")


def verify_site_links_and_js() -> None:
    print("3. Verifying all site/*.js syntax, links, and lossless TautHighlight...")
    for js in sorted((ROOT / "site").rglob("*.js")):
        subprocess.run(["node", "--check", str(js)], check=True)
    print("  [OK] All site/*.js pass `node --check`")

    html_files = sorted((ROOT / "site").rglob("*.html"))
    broken = []
    broken_repo_links = []
    repo_prefix = "https://github.com/taut-lang/taut/"
    for hf in html_files:
        txt = hf.read_text(encoding="utf-8")
        for m in re.finditer(r'(?:href|src)="([^"]+)"', txt):
            url = m.group(1)
            if url.startswith(repo_prefix):
                rest = url[len(repo_prefix):].split("#")[0].split("?")[0]
                for kind in ("blob/main/", "tree/main/"):
                    if rest.startswith(kind):
                        rel_path = rest[len(kind):]
                        if rel_path and not (ROOT / rel_path).exists():
                            broken_repo_links.append((str(hf.relative_to(ROOT)), rel_path))
                continue
            if url.startswith(("http://", "https://", "mailto:", "#", "javascript:")):
                continue
            path_part = url.split("#")[0].split("?")[0]
            if not path_part:
                continue
            target = (hf.parent / path_part).resolve()
            if target.is_dir():
                target = target / "index.html"
            if not target.exists():
                broken.append((str(hf.relative_to(ROOT)), url))
    assert not broken, f"Broken relative site links: {broken}"
    assert not broken_repo_links, f"Broken GitHub main repo links in site/: {broken_repo_links}"
    print(f"  [OK] {len(html_files)} HTML pages checked: 0 broken relative or GitHub main links")

    subprocess.run(
        [
            "node",
            "-e",
            """
const fs = require("fs"), vm = require("vm");
const sb = { window: {}, document: { querySelectorAll: () => [], getElementById: () => null } };
vm.runInNewContext(fs.readFileSync("site/site.js", "utf8"), sb);
const hl = sb.window.TautHighlight;
if (!hl) throw new Error("Missing window.TautHighlight");
for (const [lang, sample] of [
  ["taut", "import std.nn.module\\npub pure fn f(x Matrix[4, 8]) Int { 0 }\\n"],
  ["python", "import torch\\ndef proj(x, w):\\n    # shape\\n    return x @ w\\n"],
  ["shell", "taut check examples/refinements/percent.taut\\n"],
]) {
  const out = hl.highlight(sample, lang);
  const plain = out.replace(/<[^>]+>/g, "").replace(/&lt;/g,"<").replace(/&gt;/g,">").replace(/&amp;/g,"&");
  if (plain !== sample) throw new Error("Lossy highlight for " + lang);
}
console.log("  [OK] TautHighlight lossless across taut, python, shell");
""",
        ],
        cwd=ROOT,
        check=True,
    )


def verify_playground_wasm() -> None:
    print("4. Verifying all Playground presets in `site/playground/taut_playground.wasm`...")
    subprocess.run(
        [
            "node",
            "-e",
            """
const fs = require("fs"), vm = require("vm");
const wasmBytes = fs.readFileSync("site/playground/taut_playground.wasm");
const sb = { window: {} };
vm.runInNewContext(fs.readFileSync("site/playground/presets.js", "utf8"), sb);
const presets = sb.window.TAUT_PRESETS;
if (!presets || presets.length < 8) throw new Error("Expected >= 8 TAUT_PRESETS");
(async () => {
  const { instance } = await WebAssembly.instantiate(wasmBytes, {});
  const { memory, taut_wasm_alloc, taut_wasm_free, taut_wasm_exec } = instance.exports;
  const enc = new TextEncoder(), dec = new TextDecoder();
  function call(obj) {
    const raw = enc.encode(JSON.stringify(obj));
    const ptr = taut_wasm_alloc(raw.length);
    new Uint8Array(memory.buffer, ptr, raw.length).set(raw);
    const slot = taut_wasm_alloc(8);
    const rc = taut_wasm_exec(ptr, raw.length, slot, slot + 4);
    taut_wasm_free(ptr, raw.length);
    const dv = new DataView(memory.buffer, slot, 8);
    const op = dv.getUint32(0, true), ol = dv.getUint32(4, true);
    taut_wasm_free(slot, 8);
    if (rc !== 0) throw new Error("taut_wasm_exec rc=" + rc);
    const txt = dec.decode(new Uint8Array(memory.buffer, op, ol));
    taut_wasm_free(op, ol);
    return JSON.parse(txt);
  }
  const info = call({ action: "info" });
  if (!info.ok) throw new Error("WASM info failed: " + JSON.stringify(info));
  for (const p of presets) {
    const action = p.defaultAction || "check";
    const res = call({ action, source: p.source, filename: p.filename });
    if (p.id === "ghost-leak") {
      if (res.ok || !JSON.stringify(res).includes("E0703")) throw new Error("ghost-leak must emit E0703");
    } else if (!res.ok) {
      throw new Error(`Preset ${p.id} failed: ` + JSON.stringify(res));
    }
    if (p.id === "zero-annot-safety") {
      if (!res.summary || !(res.summary.bounds_checks_elided >= 2 && res.summary.farkas_kernel_audited >= 2 && res.summary.overflow_free_ops >= 1)) {
        throw new Error("zero-annot-safety expected bounds>=2, farkas>=2, nsw>=1, got " + JSON.stringify(res.summary));
      }
    }
    if (p.id === "state-machine") {
      const qnt = call({ action: "quint", source: p.source });
      if (!qnt.ok || !qnt.quint_specs || !qnt.quint_specs.length) {
        throw new Error("state-machine quint export failed: " + JSON.stringify(qnt));
      }
    }
  }
  console.log(`  [OK] ${presets.length}/${presets.length} Playground WASM presets + Quint export + zero-annot. telemetry verified`);
})();
""",
        ],
        cwd=ROOT,
        check=True,
    )


def verify_browser_ai_demo() -> None:
    print("5. Verifying Browser Multilingual Quantized AI Demo (`site/ai-demo/`)...")
    ai_html = (ROOT / "site/ai-demo/index.html").read_text(encoding="utf-8")
    ai_js = (ROOT / "site/ai-demo/ai-demo.js").read_text(encoding="utf-8")

    # Every getElementById(...) in ai-demo.js must exist in ai-demo/index.html
    js_ids = set(re.findall(r'getElementById\("([^"]+)"\)', ai_js))
    html_ids = set(re.findall(r'\bid="([^"]+)"', ai_html))
    missing_ids = sorted(js_ids - html_ids)
    assert not missing_ids, f"ai-demo.js references missing HTML IDs: {missing_ids}"

    # Every <option value="..."> inside ai-model-select must exist in MODELS map
    sel_m = re.search(r'<select id="ai-model-select"[^>]*>(.*?)</select>', ai_html, re.S)
    assert sel_m, "Missing #ai-model-select in site/ai-demo/index.html"
    opt_keys = re.findall(r'<option value="([^"]+)"', sel_m.group(1))
    assert len(opt_keys) >= 4, f"Expected >= 4 models in ai-model-select, got {opt_keys}"
    for k in opt_keys:
        assert f'"{k}":' in ai_js, f"Model key `{k}` missing from MODELS in site/ai-demo/ai-demo.js"

    # Verify multilingual prompt chips exist (Chinese, English, Japanese, Korean)
    prompts = re.findall(r'data-prompt="([^"]+)"', ai_html)
    assert len(prompts) >= 5, f"Expected >= 5 multilingual prompt chips, found {len(prompts)}"
    joined = "\n".join(prompts)
    assert re.search(r"[\u4e00-\u9fff]", joined), "Expected Chinese prompt chip in ai-demo"
    assert re.search(r"[\u3040-\u30ff]", joined), "Expected Japanese prompt chip in ai-demo"
    assert re.search(r"[\uac00-\ud7af]", joined), "Expected Korean prompt chip in ai-demo"

    # Verify backend resolution, cache status, Load & Send UX, and mirror logic in Node.js
    subprocess.run(
        [
            "node",
            "-e",
            """
const fs = require("fs");
const src = fs.readFileSync("site/ai-demo/ai-demo.js", "utf8");
const html = fs.readFileSync("site/ai-demo/index.html", "utf8");
// Extract MODELS object and validate every model defines id, kind, webgpuDtype, cpuDtype, weightPattern, systemPrompt
const dm = src.match(/const DTYPE_SUFFIX = (\\{[\\s\\S]*?\\n\\});/);
const m = src.match(/const MODELS = (\\{[\\s\\S]*?\\n\\});/);
if (!dm || !m) throw new Error("Could not locate DTYPE_SUFFIX or MODELS in ai-demo.js");
const MODELS = Function("const DTYPE_SUFFIX = " + dm[1] + "; return " + m[1])();
for (const [k, spec] of Object.entries(MODELS)) {
  if (!spec.id || !spec.id.includes("/")) throw new Error("Invalid HF repo id for " + k);
  if (!spec.kind || !spec.webgpuDtype || !spec.cpuDtype || !spec.systemPrompt || typeof spec.weightPattern !== "function") {
    throw new Error("Incomplete model config for " + k);
  }
  const pats = spec.weightPattern(spec.webgpuDtype);
  if (!Array.isArray(pats) || pats.length === 0) throw new Error("Empty weightPattern for " + k);
}
if (!src.includes("@huggingface/transformers@4")) {
  throw new Error("Expected @huggingface/transformers@4 in ai-demo.js for Gemma 4 & Qwen 3.5 support");
}
if (!MODELS["gemma4-e2b"]) {
  throw new Error("Expected verified Gemma-4-E2B-IT model in MODELS");
}
if (src.includes("Qwen2.5-0.5B")) {
  throw new Error("Weak Qwen2.5-0.5B model must not remain in ai-demo.js");
}
for (const reqToken of [
  "InterruptableStoppingCriteria",
  "TextStreamer",
  "remoteHost",
  "transformers-cache",
  "refreshCacheStatus",
  "Load & Send",
  "loadAndSend",
  "sanitizeOutput",
  "syncUiState",
]) {
  if (!src.includes(reqToken)) throw new Error("Missing required token in ai-demo.js: " + reqToken);
}
if (!html.includes("Load &amp; Send")) {
  throw new Error("Expected initial Load & Send button label in site/ai-demo/index.html");
}
console.log(`  [OK] ai-demo DOM/UX/cache contract (${Object.keys(MODELS).length} verified models, Gemma 4 + Qwen 3.5, Cache API status, Load & Send + load-lock)`);
""",
        ],
        cwd=ROOT,
        check=True,
    )


def main() -> int:
    assert TAUT_BIN.is_file(), f"Taut binary not found at {TAUT_BIN}"
    verify_generated_site_in_sync()
    verify_readme_examples()
    verify_website_cookbook_ai_examples()
    verify_site_links_and_js()
    verify_playground_wasm()
    verify_browser_ai_demo()
    print("\nALL WEBSITE, AI DEMO, PLAYGROUND & README CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
