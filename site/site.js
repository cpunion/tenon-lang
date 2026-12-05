/* Shared Taut site interactions: syntax highlighting, copy buttons, ARIA tabs, filter search, scrollspy */

/* ============================================================================
   Zero-Dependency Syntax Highlighter (Taut, Shell, YAML, PowerShell, TLA+, MIR)
   ============================================================================ */
(function (global) {
  "use strict";

/* BEGIN AUTO-GENERATED:TAUT_LEXER */
  const TAUT_KEYWORDS = new Set([
    "import", "as", "pub", "type", "record", "enum", "interface", "impl",
    "for", "in", "dyn", "fn", "pure", "async", "await", "inout",
    "comptime", "where", "let", "var", "if", "else", "while", "break",
    "continue", "defer", "unsafe", "extern", "union", "const", "match", "return",
    "assert", "mutate", "true", "false", "discard", "requires", "ensures", "decreases",
    "invariant", "ghost", "macro", "attr", "quote", "unquote", "forall", "exists",
    "old", "self", "result", "phase", "select", "io"
  ]);

  const TAUT_BUILTIN_TYPES = new Set([
    "Int", "Int8", "Int16", "Int32", "Int64", "UInt8",
    "UInt16", "UInt32", "UInt64", "USize", "Float", "Float16",
    "Float32", "Float64", "BFloat16", "Float32x4", "Float32x8", "Float64x4",
    "Int32x4", "Int64x4", "UInt8x16", "Bool", "Text", "Bytes",
    "Unit", "Any", "Self", "List", "Map", "Set",
    "OrderedMap", "OrderedSet", "Deque", "Heap", "Store", "Handle",
    "CyclicGraph", "Option", "Result", "Future", "AsyncIterator", "Matrix",
    "Tensor", "StateMachine", "Ptr", "MutPtr", "CVoid"
  ]);
/* END AUTO-GENERATED:TAUT_LEXER */

  const TLA_KEYWORDS = new Set([
    "MODULE", "EXTENDS", "VARIABLES", "VARIABLE", "CONSTANTS", "CONSTANT",
    "INIT", "NEXT", "INVARIANT", "UNCHANGED", "TRUE", "FALSE", "IF", "THEN",
    "ELSE", "LET", "IN", "CASE", "OTHER", "CHOOSE", "DOMAIN", "SUBSET", "UNION"
  ]);

  const SHELL_CMDS = new Set([
    "taut", "cargo", "git", "curl", "brew", "sudo", "apt-get", "dpkg",
    "winget", "cd", "export", "sh", "bash", "irm", "iex", "python3"
  ]);

  const PYTHON_KEYWORDS = new Set([
    "import", "from", "as", "def", "class", "return", "for", "in", "while",
    "if", "elif", "else", "with", "try", "except", "finally", "raise",
    "pass", "break", "continue", "and", "or", "not", "is", "lambda",
    "True", "False", "None", "assert", "yield", "async", "await"
  ]);

  function escHtml(s) {
    return String(s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");
  }

  function span(cls, text) {
    return `<span class="${cls}">${escHtml(text)}</span>`;
  }

  function highlightTaut(code) {
    let out = "";
    let i = 0;
    const n = code.length;
    let expectFnName = false;

    while (i < n) {
      const ch = code[i];
      const next = i + 1 < n ? code[i + 1] : "";

      // Line comment // ...
      if (ch === "/" && next === "/") {
        let j = i + 2;
        while (j < n && code[j] !== "\n") j += 1;
        out += span("hl-cm", code.slice(i, j));
        i = j;
        continue;
      }

      // Block comment /* ... */
      if (ch === "/" && next === "*") {
        let j = i + 2;
        while (j + 1 < n && !(code[j] === "*" && code[j + 1] === "/")) j += 1;
        j = Math.min(n, j + 2);
        out += span("hl-cm", code.slice(i, j));
        i = j;
        continue;
      }

      // String literal "..."
      if (ch === '"') {
        let j = i + 1;
        while (j < n && code[j] !== '"') {
          if (code[j] === "\\" && j + 1 < n) j += 2;
          else j += 1;
        }
        if (j < n) j += 1;
        out += span("hl-str", code.slice(i, j));
        i = j;
        expectFnName = false;
        continue;
      }

      // Attribute @name, dotted @domain.name, or schema version @v1
      if (ch === "@" && i + 1 < n && /[A-Za-z_]/.test(code[i + 1])) {
        let j = i + 1;
        while (j < n && /[A-Za-z0-9_]/.test(code[j])) j += 1;
        while (j + 1 < n && code[j] === "." && /[A-Za-z_]/.test(code[j + 1])) {
          j += 1;
          while (j < n && /[A-Za-z0-9_]/.test(code[j])) j += 1;
        }
        out += span("hl-attr", code.slice(i, j));
        i = j;
        expectFnName = false;
        continue;
      }

      // Numbers (hex, float, int)
      if (/[0-9]/.test(ch)) {
        let j = i + 1;
        if (ch === "0" && (code[j] === "x" || code[j] === "X")) {
          j += 1;
          while (j < n && /[0-9a-fA-F_]/.test(code[j])) j += 1;
        } else {
          while (j < n && /[0-9_]/.test(code[j])) j += 1;
          if (j < n && code[j] === "." && j + 1 < n && /[0-9]/.test(code[j + 1])) {
            j += 1;
            while (j < n && /[0-9_]/.test(code[j])) j += 1;
          }
        }
        out += span("hl-num", code.slice(i, j));
        i = j;
        expectFnName = false;
        continue;
      }

      // Identifiers, keywords, types, functions
      if (/[A-Za-z_]/.test(ch)) {
        let j = i + 1;
        while (j < n && /[A-Za-z0-9_]/.test(code[j])) j += 1;
        const word = code.slice(i, j);
        // Peek next non-space char to detect function calls
        let k = j;
        while (k < n && code[k] === " ") k += 1;
        const isCall = code[k] === "(" || code[k] === "!";

        if (expectFnName) {
          out += span("hl-fn", word);
          expectFnName = false;
        } else if (TAUT_KEYWORDS.has(word)) {
          out += span("hl-kw", word);
          if (word === "fn" || word === "macro") expectFnName = true;
        } else if (TAUT_BUILTIN_TYPES.has(word) || /^[A-Z][A-Za-z0-9_]*$/.test(word)) {
          out += span("hl-ty", word);
        } else if (isCall) {
          out += span("hl-fn", word);
        } else {
          out += escHtml(word);
        }
        i = j;
        continue;
      }

      // Multi-char operators
      const two = ch + next;
      if (["=>", "->", "<=", ">=", "==", "!=", "&&", "||", "~>", "as?", "::"].includes(two)) {
        out += span("hl-op", two);
        i += 2;
        continue;
      }

      if (!/\s/.test(ch)) expectFnName = false;
      out += escHtml(ch);
      i += 1;
    }
    return out;
  }

  function highlightShell(code) {
    return code.split("\n").map((line) => {
      const trimmed = line.trimStart();
      if (trimmed.startsWith("#")) return span("hl-cm", line);

      let out = "";
      let i = 0;
      const n = line.length;
      let isCmdStart = true;

      while (i < n) {
        const ch = line[i];
        if (ch === "#" && (i === 0 || /\s/.test(line[i - 1]))) {
          out += span("hl-cm", line.slice(i));
          break;
        }
        if (ch === '"' || ch === "'") {
          let j = i + 1;
          while (j < n && line[j] !== ch) {
            if (ch === '"' && line[j] === "\\" && j + 1 < n) j += 2;
            else j += 1;
          }
          if (j < n) j += 1;
          out += span("hl-str", line.slice(i, j));
          i = j;
          isCmdStart = false;
          continue;
        }
        if (ch === "$") {
          let j = i + 1;
          while (j < n && /[A-Za-z0-9_:{}.]/.test(line[j])) j += 1;
          out += span("hl-var", line.slice(i, j));
          i = j;
          continue;
        }
        if (/[A-Za-z0-9_./-]/.test(ch)) {
          let j = i;
          while (j < n && /[A-Za-z0-9_./:=+-]/.test(line[j])) j += 1;
          const tok = line.slice(i, j);
          if (tok.startsWith("-")) {
            out += span("hl-attr", tok);
          } else if (tok.includes("=") && /^[A-Za-z_][A-Za-z0-9_]*=/.test(tok)) {
            const eq = tok.indexOf("=");
            out += span("hl-var", tok.slice(0, eq)) + "=" + span("hl-str", tok.slice(eq + 1));
          } else if (isCmdStart && (SHELL_CMDS.has(tok) || tok.endsWith("/taut"))) {
            out += span("hl-fn", tok);
            isCmdStart = false;
          } else {
            out += escHtml(tok);
            isCmdStart = false;
          }
          i = j;
          continue;
        }
        if (ch === "|" || ch === "&" || ch === ";") {
          out += span("hl-op", ch);
          isCmdStart = true;
        } else {
          out += escHtml(ch);
        }
        i += 1;
      }
      return out;
    }).join("\n");
  }

  function highlightYaml(code) {
    return code.split("\n").map((line) => {
      const mComment = line.match(/^(\s*)(#.*)$/);
      if (mComment) return escHtml(mComment[1]) + span("hl-cm", mComment[2]);
      const mKv = line.match(/^(\s*-?\s*)([A-Za-z0-9_.-]+)(:)(\s*)(.*)$/);
      if (!mKv) return escHtml(line);
      const [, indent, key, colon, space, rest] = mKv;
      let valHtml = escHtml(rest);
      if (/^["'].*["']$/.test(rest)) valHtml = span("hl-str", rest);
      else if (/^(true|false|null)$/i.test(rest)) valHtml = span("hl-kw", rest);
      else if (/^[0-9.]+$/.test(rest)) valHtml = span("hl-num", rest);
      else if (rest.includes("#")) {
        const idx = rest.indexOf(" #");
        if (idx >= 0) valHtml = escHtml(rest.slice(0, idx)) + span("hl-cm", rest.slice(idx));
      }
      return escHtml(indent) + span("hl-fn", key) + span("hl-op", colon) + escHtml(space) + valHtml;
    }).join("\n");
  }

  function highlightTla(code) {
    return code.split("\n").map((line) => {
      const trimmed = line.trimStart();
      if (trimmed.startsWith("\\*")) return span("hl-cm", line);
      if (/^----\s+MODULE\b|^====$/.test(trimmed)) return span("hl-attr", line);
      return line.replace(/(\b[A-Z_][A-Z0-9_]*\b|\/\\|\\\/|=>|==|\b[0-9]+\b)/g, (tok) => {
        if (TLA_KEYWORDS.has(tok)) return span("hl-kw", tok);
        if (/^[0-9]+$/.test(tok)) return span("hl-num", tok);
        if (tok === "/\\" || tok === "\\/" || tok === "=>" || tok === "==") return span("hl-op", tok);
        return escHtml(tok);
      });
    }).join("\n");
  }

  function highlightPython(code) {
    let out = "";
    let i = 0;
    const n = code.length;
    let expectDefName = false;

    while (i < n) {
      const ch = code[i];
      if (ch === "#") {
        let j = i + 1;
        while (j < n && code[j] !== "\n") j += 1;
        out += span("hl-cm", code.slice(i, j));
        i = j;
        continue;
      }
      if (ch === '"' || ch === "'") {
        let j = i + 1;
        while (j < n && code[j] !== ch) {
          if (code[j] === "\\" && j + 1 < n) j += 2;
          else j += 1;
        }
        if (j < n) j += 1;
        out += span("hl-str", code.slice(i, j));
        i = j;
        expectDefName = false;
        continue;
      }
      if (ch === "@" && i + 1 < n && /[A-Za-z_]/.test(code[i + 1])) {
        let j = i + 1;
        while (j < n && /[A-Za-z0-9_.]/.test(code[j])) j += 1;
        out += span("hl-attr", code.slice(i, j));
        i = j;
        expectDefName = false;
        continue;
      }
      if (/[0-9]/.test(ch)) {
        let j = i + 1;
        while (j < n && /[0-9_.]/.test(code[j])) j += 1;
        out += span("hl-num", code.slice(i, j));
        i = j;
        expectDefName = false;
        continue;
      }
      if (/[A-Za-z_]/.test(ch)) {
        let j = i + 1;
        while (j < n && /[A-Za-z0-9_]/.test(code[j])) j += 1;
        const word = code.slice(i, j);
        let k = j;
        while (k < n && code[k] === " ") k += 1;
        const isCall = code[k] === "(";
        if (expectDefName) {
          out += span("hl-fn", word);
          expectDefName = false;
        } else if (PYTHON_KEYWORDS.has(word)) {
          out += span("hl-kw", word);
          if (word === "def" || word === "class") expectDefName = true;
        } else if (/^[A-Z][A-Za-z0-9_]*$/.test(word)) {
          out += span("hl-ty", word);
        } else if (isCall) {
          out += span("hl-fn", word);
        } else {
          out += escHtml(word);
        }
        i = j;
        continue;
      }
      if (!/\s/.test(ch)) expectDefName = false;
      out += escHtml(ch);
      i += 1;
    }
    return out;
  }

  function highlightMir(code) {
    return code.split("\n").map((line) => {
      const trimmed = line.trimStart();
      if (trimmed.startsWith("//") || trimmed.startsWith(";")) return span("hl-cm", line);
      return escHtml(line)
        .replace(/\b(fn|bb[0-9]+|jump|branch|return|unreachable|const_int|const_bool|const_float|const_text|load_local|store_local|call|method_call|alloc_record|field_load|field_store|binop|unary)\b/g, '<span class="hl-kw">$1</span>')
        .replace(/(%[0-9]+|\$[A-Za-z_][A-Za-z0-9_]*)/g, '<span class="hl-var">$1</span>')
        .replace(/\b(Int|Bool|Float|Text|Unit|Any)\b/g, '<span class="hl-ty">$1</span>');
    }).join("\n");
  }

  function detectLang(code, el) {
    const explicit = (el && (el.dataset.lang || (el.parentElement && el.parentElement.dataset.lang))) || "";
    if (explicit) return explicit.toLowerCase();
    const t = code.trim();
    if (/^(steps:|name:|on:|jobs:)/m.test(t) && /^\s+-\s+uses:/m.test(t)) return "yaml";
    if (/^(curl |irm |git |cargo |brew |sudo |taut |\.\/target\/|\$env:|#\s*(macOS|Ubuntu|Homebrew|WinGet|Linux|Optional))/m.test(t)) return "shell";
    return "taut";
  }

  function highlight(code, lang) {
    switch ((lang || "taut").toLowerCase()) {
      case "shell":
      case "bash":
      case "sh":
      case "powershell":
      case "ps1":
        return highlightShell(code);
      case "yaml":
      case "yml":
        return highlightYaml(code);
      case "tla":
        return highlightTla(code);
      case "python":
      case "py":
        return highlightPython(code);
      case "mir":
        return highlightMir(code);
      case "none":
      case "plain":
        return escHtml(code);
      default:
        return highlightTaut(code);
    }
  }

  global.TautHighlight = { highlight, detectLang, escHtml };
})(window);

/* Auto-highlight all static <pre><code> blocks across the site */
document.querySelectorAll("pre > code").forEach((codeEl) => {
  if (codeEl.dataset.noHighlight !== undefined || codeEl.id === "hero-code") return;
  if (codeEl.querySelector("span")) return;
  const raw = codeEl.textContent || "";
  if (!raw.trim()) return;
  const lang = window.TautHighlight.detectLang(raw, codeEl);
  codeEl.innerHTML = window.TautHighlight.highlight(raw, lang);
});

/* Copy buttons (code.textContent preserves exact plain source even when highlighted) */
document.querySelectorAll("[data-copy]").forEach((button) => {
  const code = document.getElementById(button.dataset.copy);
  if (!code) return;

  const label = button.textContent;
  let reset;
  button.hidden = false;
  button.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(code.textContent);
      button.textContent = "Copied";
    } catch {
      const selection = window.getSelection();
      const range = document.createRange();
      range.selectNodeContents(code);
      selection.removeAllRanges();
      selection.addRange(range);
      button.textContent = "Selected";
    }
    clearTimeout(reset);
    reset = setTimeout(() => { button.textContent = label; }, 1800);
  });
});

/* Accessible ARIA Tabs with roving tabindex + keyboard navigation */
document.querySelectorAll("[data-tabs]").forEach((shell) => {
  const tabs = Array.from(shell.querySelectorAll(':scope > [role="tablist"] [role="tab"], :scope > .tab-bar [role="tab"], :scope > .demo-tabs [role="tab"]'));
  if (!tabs.length) return;

  function activate(targetTab, focus) {
    tabs.forEach((tab) => {
      const active = tab === targetTab;
      tab.setAttribute("aria-selected", String(active));
      tab.tabIndex = active ? 0 : -1;
      const panelId = tab.getAttribute("aria-controls");
      const panel = panelId ? document.getElementById(panelId) : null;
      if (panel) panel.hidden = !active;
    });
    if (focus) targetTab.focus();
  }

  tabs.forEach((tab, idx) => {
    tab.addEventListener("click", () => activate(tab, false));
    tab.addEventListener("keydown", (e) => {
      let next = null;
      if (e.key === "ArrowRight") next = (idx + 1) % tabs.length;
      else if (e.key === "ArrowLeft") next = (idx - 1 + tabs.length) % tabs.length;
      else if (e.key === "Home") next = 0;
      else if (e.key === "End") next = tabs.length - 1;
      if (next !== null) {
        e.preventDefault();
        activate(tabs[next], true);
      }
    });
  });
});

/* Client-side search & category filter for Stdlib / References / Cookbook */
document.querySelectorAll("[data-filter-root]").forEach((root) => {
  const input = root.querySelector("[data-filter-input]");
  const chips = Array.from(root.querySelectorAll("[data-filter-chip]"));
  const items = Array.from(root.querySelectorAll("[data-filter-item]"));
  const counter = root.querySelector("[data-filter-count]");
  let activeCat = "all";

  function apply() {
    const q = (input ? input.value : "").trim().toLowerCase();
    let shown = 0;
    items.forEach((el) => {
      const cat = (el.dataset.category || "").toLowerCase();
      const hay = (el.dataset.search || el.textContent || "").toLowerCase();
      const matchCat = activeCat === "all" || cat.split(/\s+/).includes(activeCat);
      const matchQ = !q || hay.includes(q);
      const visible = matchCat && matchQ;
      el.hidden = !visible;
      if (visible) shown += 1;
    });
    if (counter) {
      counter.textContent = `${shown} of ${items.length} shown`;
    }
  }

  if (input) input.addEventListener("input", apply);
  chips.forEach((chip) => {
    chip.addEventListener("click", () => {
      activeCat = (chip.dataset.filterChip || "all").toLowerCase();
      chips.forEach((c) => c.setAttribute("aria-pressed", String(c === chip)));
      apply();
    });
  });
  apply();
});

/* Docs sidebar active section scrollspy */
const asideLinks = Array.from(document.querySelectorAll(".guide-aside nav a[href^='#']"));
if (asideLinks.length && "IntersectionObserver" in window) {
  const sections = asideLinks
    .map((a) => ({ a, el: document.querySelector(a.getAttribute("href")) }))
    .filter((x) => x.el);

  const observer = new IntersectionObserver(
    (entries) => {
      for (const entry of entries) {
        if (entry.isIntersecting) {
          sections.forEach(({ a, el }) => a.classList.toggle("is-active", el === entry.target));
        }
      }
    },
    { rootMargin: "-15% 0px -70% 0px", threshold: 0 }
  );
  sections.forEach(({ el }) => observer.observe(el));
}

/* Close mobile popover drawer on link click */
const navDrawer = document.getElementById("site-menu");
if (navDrawer) {
  navDrawer.querySelectorAll("a").forEach((a) => {
    a.addEventListener("click", () => {
      if (typeof navDrawer.hidePopover === "function") {
        try { navDrawer.hidePopover(); } catch {}
      }
    });
  });
}
