//! Literate Markdown (`.md` / `.taut.md`) extraction & HTML doc-snippet extraction.
//!
//! Enables Markdown files to act directly as first-class Taut source files
//! (`taut check/run/build/test guide.md`) with **1-to-1 line number preservation**
//! so every compiler diagnostic and source span points to the exact line in the
//! original Markdown document, and powers `taut doctest` across Markdown (`docs/`,
//! `README.md`) and HTML (`site/**/*.html`) documentation.

use std::path::Path;

/// Returns `true` when `path` is a Markdown file (`.md` or `.taut.md`).
pub fn is_markdown_path(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("md"))
}

/// Returns `true` when `path` is explicitly a `.taut.md` literate module
/// (eligible for directory package auto-discovery without accidentally sweeping
/// unrelated `README.md` or `CHANGELOG.md` files into a library package).
pub fn is_literate_module_path(path: &Path) -> bool {
    path.file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.to_ascii_lowercase().ends_with(".taut.md"))
}

/// Returns `true` when `path` is an HTML file (`.html` / `.htm`).
pub fn is_html_path(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("html") || e.eq_ignore_ascii_case("htm"))
}

/// Execution / verification directive attached to a fenced Markdown or HTML code block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DocBlockMode {
    /// Compile, verify, and execute `main()` / `@test` if present.
    Run,
    /// Parse and verify (`taut check`), do not execute at runtime.
    NoRun,
    /// Negative control: MUST fail parsing or verification (optionally matching an error code like `"E0440"`).
    CompileFail(Option<String>),
    /// Explicitly skipped by both Literate compilation and `taut doctest`.
    Ignore,
}

/// One extracted Taut code snippet from a Markdown or HTML document.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DocCodeBlock {
    /// 1-based line number of the first code line inside the original document.
    pub start_line: usize,
    /// Extracted Taut code text (already HTML-unescaped for `.html` files).
    pub code: String,
    /// Verification / execution mode parsed from fence info or `data-taut`.
    pub mode: DocBlockMode,
    /// Optional logical group name (`group=foo`); blocks sharing a group in one file
    /// are concatenated (with line-preserving padding) and checked as one program.
    pub group: Option<String>,
    /// Optional explicit label (`id` in HTML or block index).
    pub label: Option<String>,
}

/// Returns `true` if a Markdown file opts into whole-document Literate Taut mode
/// via an HTML comment directive `<!-- taut:literate -->` outside code fences.
pub fn has_literate_directive(src: &str) -> bool {
    src.contains("<!-- taut:literate -->") || src.contains("<!-- taut:literate:no_run -->")
}

/// Returns `true` if a literate Markdown file opts out of runtime execution via
/// `<!-- taut:literate:no_run -->` or `<!-- taut:no_run -->`.
pub fn has_no_run_directive(src: &str) -> bool {
    src.contains("<!-- taut:literate:no_run -->") || src.contains("<!-- taut:no_run -->")
}

/// Parse fence/attribute directives such as `no_run`, `compile_fail`,
/// `compile_fail=E0440`, `expect_error=E0822`, `ignore`, `group=demo`.
fn parse_directives(raw: &str) -> (DocBlockMode, Option<String>) {
    let mut mode = DocBlockMode::Run;
    let mut group = None;
    for tok in raw.split(|c: char| c == ',' || c.is_ascii_whitespace()) {
        let t = tok.trim();
        if t.is_empty() {
            continue;
        }
        let lower = t.to_ascii_lowercase();
        if lower == "ignore" || lower == "skip" || lower == "text" || lower == "fragment" {
            mode = DocBlockMode::Ignore;
        } else if lower == "no_run" || lower == "norun" || lower == "check" {
            if mode == DocBlockMode::Run {
                mode = DocBlockMode::NoRun;
            }
        } else if lower == "compile_fail" || lower == "compile-fail" {
            mode = DocBlockMode::CompileFail(None);
        } else if let Some(rest) = t
            .strip_prefix("compile_fail=")
            .or_else(|| t.strip_prefix("compile-fail="))
            .or_else(|| t.strip_prefix("expect_error="))
            .or_else(|| t.strip_prefix("error="))
        {
            let code = rest.trim();
            mode = DocBlockMode::CompileFail(if code.is_empty() {
                None
            } else {
                Some(code.to_string())
            });
        } else if let Some(g) = t.strip_prefix("group=") {
            let g = g.trim();
            if !g.is_empty() {
                group = Some(g.to_string());
            }
        }
    }
    (mode, group)
}

/// Check whether an opening fence info string targets Taut (`taut`, `taut,no_run`, `taut compile_fail=E0401`, etc.).
/// Returns `Some((mode, group))` when it is a Taut fence, `None` for other languages (rust, python, bash, ...).
fn parse_taut_fence_info(info: &str) -> Option<(DocBlockMode, Option<String>)> {
    let trimmed = info.trim();
    if trimmed.is_empty() {
        return None;
    }
    let split_idx = trimmed
        .find(|c: char| c == ',' || c.is_ascii_whitespace())
        .unwrap_or(trimmed.len());
    let lang = &trimmed[..split_idx];
    if !lang.eq_ignore_ascii_case("taut") {
        return None;
    }
    let rest = &trimmed[split_idx..];
    Some(parse_directives(rest))
}

/// Detect a Markdown opening fence line (` ```... ` or `~~~...` with up to 3 leading spaces).
fn detect_opening_fence(line: &str) -> Option<(char, usize, &str)> {
    let bytes = line.as_bytes();
    let mut i = 0;
    while i < bytes.len() && i < 3 && bytes[i] == b' ' {
        i += 1;
    }
    if i >= bytes.len() {
        return None;
    }
    let ch = bytes[i] as char;
    if ch != '`' && ch != '~' {
        return None;
    }
    let mut n = 0;
    while i + n < bytes.len() && bytes[i + n] as char == ch {
        n += 1;
    }
    if n < 3 {
        return None;
    }
    let info = &line[i + n..];
    // Per CommonMark, backtick fence info strings cannot contain backticks.
    if ch == '`' && info.contains('`') {
        return None;
    }
    Some((ch, n, info))
}

/// Detect a closing fence line matching `(fence_char, >= fence_len)`.
fn is_closing_fence(line: &str, fence_char: char, fence_len: usize) -> bool {
    let bytes = line.as_bytes();
    let mut i = 0;
    while i < bytes.len() && i < 3 && bytes[i] == b' ' {
        i += 1;
    }
    let mut n = 0;
    while i + n < bytes.len() && bytes[i + n] as char == fence_char {
        n += 1;
    }
    if n < fence_len {
        return false;
    }
    line[i + n..].trim().is_empty()
}

/// Extract all fenced `taut` code blocks from a Markdown document.
pub fn extract_markdown_blocks(src: &str) -> Vec<DocCodeBlock> {
    let mut blocks = Vec::new();
    let mut active_fence: Option<(char, usize, Option<(DocBlockMode, Option<String>)>)> = None;
    let mut cur_start_line = 0usize;
    let mut cur_lines: Vec<&str> = Vec::new();
    let mut block_idx = 0usize;

    for (idx, raw_line) in src.lines().enumerate() {
        let line_no = idx + 1;
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        if let Some((fch, flen, ref taut_meta)) = active_fence {
            if is_closing_fence(line, fch, flen) {
                if let Some((mode, group)) = taut_meta.clone() {
                    block_idx += 1;
                    let mut code = cur_lines.join("\n");
                    if !code.is_empty() {
                        code.push('\n');
                    }
                    blocks.push(DocCodeBlock {
                        start_line: cur_start_line,
                        code,
                        mode,
                        group,
                        label: Some(format!("block_{}", block_idx)),
                    });
                }
                cur_lines.clear();
                active_fence = None;
            } else if taut_meta.is_some() {
                cur_lines.push(line);
            }
        } else if let Some((fch, flen, info)) = detect_opening_fence(line) {
            let taut_meta = parse_taut_fence_info(info);
            cur_start_line = line_no + 1;
            cur_lines.clear();
            active_fence = Some((fch, flen, taut_meta));
        }
    }

    blocks
}

/// Extract a **byte- and line-preserving** Taut program from a Literate Markdown document.
///
/// Every non-code byte (prose, headers, non-Taut fences, `taut,ignore` and
/// `taut,compile_fail` blocks) is replaced with ASCII space `' '` while preserving
/// `\r` and `\n` verbatim, so BOTH 1-based line numbers AND byte offsets (`Span.start..Span.end`)
/// match the original `.md` file 1-to-1!
pub fn extract_literate_taut(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let mut active_fence: Option<(char, usize, bool)> = None;

    for raw_seg in src.split_inclusive('\n') {
        let (body, ending) = if let Some(s) = raw_seg.strip_suffix("\r\n") {
            (s, "\r\n")
        } else if let Some(s) = raw_seg.strip_suffix('\n') {
            (s, "\n")
        } else {
            (raw_seg, "")
        };
        if let Some((fch, flen, include_in_literate)) = active_fence {
            if is_closing_fence(body, fch, flen) {
                active_fence = None;
                for _ in 0..body.len() {
                    out.push(' ');
                }
                out.push_str(ending);
            } else if include_in_literate {
                out.push_str(body);
                out.push_str(ending);
            } else {
                for _ in 0..body.len() {
                    out.push(' ');
                }
                out.push_str(ending);
            }
        } else if let Some((fch, flen, info)) = detect_opening_fence(body) {
            let include = matches!(
                parse_taut_fence_info(info),
                Some((DocBlockMode::Run | DocBlockMode::NoRun, _))
            );
            active_fence = Some((fch, flen, include));
            for _ in 0..body.len() {
                out.push(' ');
            }
            out.push_str(ending);
        } else {
            for _ in 0..body.len() {
                out.push(' ');
            }
            out.push_str(ending);
        }
    }

    out
}

/// Decode standard HTML character references inside `<code ...>...</code>`.
fn html_unescape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'&' {
            if let Some(semi) = s[i..].find(';') {
                let ent = &s[i + 1..i + semi];
                let decoded: Option<char> = match ent {
                    "lt" => Some('<'),
                    "gt" => Some('>'),
                    "amp" => Some('&'),
                    "quot" => Some('"'),
                    "apos" | "#39" | "#x27" | "#X27" => Some('\''),
                    "nbsp" => Some(' '),
                    _ if ent.starts_with("#x") || ent.starts_with("#X") => {
                        u32::from_str_radix(&ent[2..], 16).ok().and_then(char::from_u32)
                    }
                    _ if ent.starts_with('#') => {
                        ent[1..].parse::<u32>().ok().and_then(char::from_u32)
                    }
                    _ => None,
                };
                if let Some(ch) = decoded {
                    out.push(ch);
                    i += semi + 1;
                    continue;
                }
            }
        }
        let ch = s[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Extract an HTML attribute value (`attr="value"` or `attr='value'`) from an opening tag slice.
fn extract_html_attr<'a>(attrs: &'a str, name: &str) -> Option<&'a str> {
    let mut rest = attrs;
    while let Some(pos) = rest.find(name) {
        let before_ok = pos == 0
            || rest.as_bytes()[pos - 1].is_ascii_whitespace()
            || rest.as_bytes()[pos - 1] == b'<';
        let after = &rest[pos + name.len()..];
        let after_trim = after.trim_start();
        if before_ok && after_trim.starts_with('=') {
            let val_part = after_trim[1..].trim_start();
            if let Some(q) = val_part.as_bytes().first().copied() {
                if q == b'"' || q == b'\'' {
                    let inner = &val_part[1..];
                    if let Some(end) = inner.find(q as char) {
                        return Some(&inner[..end]);
                    }
                }
            }
        }
        rest = &rest[pos + name.len()..];
    }
    None
}

/// Extract `<code data-lang="taut" ...>...</code>` and `<code class="...language-taut...">...</code>`
/// snippets from HTML documentation pages (e.g., `site/**/*.html`).
pub fn extract_html_blocks(src: &str) -> Vec<DocCodeBlock> {
    let mut blocks = Vec::new();
    let mut offset = 0usize;
    let mut block_idx = 0usize;

    while let Some(rel_start) = src[offset..].find("<code") {
        let tag_start = offset + rel_start;
        // Ensure `<code` is followed by whitespace or `>`
        let after_kw = tag_start + 5;
        if after_kw < src.len() {
            let next_b = src.as_bytes()[after_kw];
            if !next_b.is_ascii_whitespace() && next_b != b'>' {
                offset = after_kw;
                continue;
            }
        }
        let Some(rel_gt) = src[tag_start..].find('>') else {
            break;
        };
        let attrs = &src[after_kw..tag_start + rel_gt];
        let body_start = tag_start + rel_gt + 1;
        let Some(rel_close) = src[body_start..].find("</code>") else {
            break;
        };
        let body_end = body_start + rel_close;
        offset = body_end + 7;

        let is_taut = extract_html_attr(attrs, "data-lang")
            .is_some_and(|v| v.eq_ignore_ascii_case("taut"))
            || extract_html_attr(attrs, "class")
                .is_some_and(|cls| cls.split_whitespace().any(|c| c.eq_ignore_ascii_case("language-taut")));
        if !is_taut {
            continue;
        }

        block_idx += 1;
        let start_line = src[..body_start].bytes().filter(|&b| b == b'\n').count() + 1;
        let (mode, group) = match extract_html_attr(attrs, "data-taut") {
            Some(d) => parse_directives(d),
            None => (DocBlockMode::Run, None),
        };
        let label = extract_html_attr(attrs, "id")
            .map(|s| s.to_string())
            .or_else(|| Some(format!("code_{}", block_idx)));
        let raw_body = &src[body_start..body_end];
        let mut code = html_unescape(raw_body);
        if !code.ends_with('\n') {
            code.push('\n');
        }
        blocks.push(DocCodeBlock {
            start_line,
            code,
            mode,
            group,
            label,
        });
    }

    blocks
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn literate_extraction_preserves_exact_line_numbers() {
        let md = "\
# Title

Prose line 3

```taut
pub pure fn add(a Int, b Int) Int { a + b }
```

Ignored negative snippet:

```taut,compile_fail=E0401
pub pure fn bad() Int { 1 / 0 }
```

```python
print('not taut')
```

```taut
pub fn main() Int { add(20, 22) }
```
";
        let extracted = extract_literate_taut(md);
        // Byte-identical length guarantees exact 1-to-1 Span byte offsets & line numbers!
        assert_eq!(extracted.len(), md.len());
        let lines: Vec<&str> = extracted.lines().collect();
        // Line 6 (index 5) is `pub pure fn add...`
        assert_eq!(lines[5], "pub pure fn add(a Int, b Int) Int { a + b }");
        // Line 12 (index 11) was compile_fail -> blanked out in literate program
        assert!(lines[11].trim().is_empty());
        // Line 16 (index 15) was python -> blanked out
        assert!(lines[15].trim().is_empty());
        // Line 20 (index 19) is `pub fn main()...`
        assert_eq!(lines[19], "pub fn main() Int { add(20, 22) }");

        let blocks = extract_markdown_blocks(md);
        assert_eq!(blocks.len(), 3);
        assert_eq!(blocks[0].start_line, 6);
        assert_eq!(blocks[0].mode, DocBlockMode::Run);
        assert_eq!(blocks[1].start_line, 12);
        assert_eq!(
            blocks[1].mode,
            DocBlockMode::CompileFail(Some("E0401".into()))
        );
        assert_eq!(blocks[2].start_line, 20);
        assert_eq!(blocks[2].mode, DocBlockMode::Run);
    }

    #[test]
    fn html_extraction_decodes_entities_and_data_taut() {
        let doc = r#"<pre><code id="ex1" data-lang="taut" data-taut="no_run">if a &lt; b &amp;&amp; b &gt; 0 { print("ok") }</code></pre>
<pre><code data-lang="taut" data-taut="compile_fail=E0440">let x = a @ b</code></pre>
<pre><code data-lang="python">x = 1</code></pre>"#;
        let blocks = extract_html_blocks(doc);
        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[0].label.as_deref(), Some("ex1"));
        assert_eq!(blocks[0].mode, DocBlockMode::NoRun);
        assert_eq!(blocks[0].code, "if a < b && b > 0 { print(\"ok\") }\n");
        assert_eq!(
            blocks[1].mode,
            DocBlockMode::CompileFail(Some("E0440".into()))
        );
    }
}
