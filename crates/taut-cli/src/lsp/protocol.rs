use serde_json::{Value, json};
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use taut_syntax::{Program, Span};

pub(super) fn offset_to_line_col(text: &str, byte_off: usize) -> (u32, u32) {
    let clamped = byte_off.min(text.len());
    let prefix = &text[..clamped];
    let line = prefix.bytes().filter(|&b| b == b'\n').count() as u32;
    let col = prefix.rsplit('\n').next().map(|s| s.len()).unwrap_or(0) as u32;
    (line, col)
}

pub(super) fn line_start_offset(text: &str, line: usize) -> usize {
    let mut off = 0usize;
    for (idx, seg) in text.split_inclusive('\n').enumerate() {
        if idx == line {
            return off;
        }
        off += seg.len();
    }
    text.len()
}

pub(super) fn line_col_to_offset(text: &str, line: usize, col: usize) -> usize {
    let lstart = line_start_offset(text, line);
    let rest = &text[lstart..];
    let line_len = rest.split('\n').next().map(|s| s.len()).unwrap_or(0);
    (lstart + col.min(line_len)).min(text.len())
}

pub(super) fn find_word_occurrences(text: &str, word: &str) -> Vec<(u32, u32, u32)> {
    let mut out = Vec::new();
    if word.is_empty() {
        return out;
    }
    for (l_idx, line) in text.lines().enumerate() {
        let bytes = line.as_bytes();
        let wlen = word.len();
        let mut i = 0usize;
        while i + wlen <= bytes.len() {
            if &line[i..i + wlen] == word {
                let left_ok = i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
                let right_ok = i + wlen == bytes.len()
                    || !(bytes[i + wlen].is_ascii_alphanumeric() || bytes[i + wlen] == b'_');
                if left_ok && right_ok {
                    out.push((l_idx as u32, i as u32, (i + wlen) as u32));
                    i += wlen;
                    continue;
                }
            }
            i += 1;
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub(super) fn push_sem_tok(
    data: &mut Vec<u32>,
    prev_line: &mut u32,
    prev_col: &mut u32,
    line: u32,
    col: u32,
    len: u32,
    ty: u32,
    mods: u32,
) {
    let dl = line - *prev_line;
    let dc = if dl == 0 { col.saturating_sub(*prev_col) } else { col };
    data.extend_from_slice(&[dl, dc, len, ty, mods]);
    *prev_line = line;
    *prev_col = col;
}

// ---------------------------------------------------------------------------
// JSON-RPC 2.0 Content-Length framing
// ---------------------------------------------------------------------------

pub(super) fn read_lsp_message<R: BufRead>(reader: &mut R) -> io::Result<Option<Value>> {
    let mut content_length: Option<usize> = None;
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            return Ok(None);
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            break;
        }
        if let Some(rest) = trimmed.strip_prefix("Content-Length:") {
            if let Ok(len) = rest.trim().parse::<usize>() {
                content_length = Some(len);
            }
        }
    }
    let Some(len) = content_length else {
        return Ok(None);
    };
    let mut buf = vec![0u8; len];
    reader.read_exact(&mut buf)?;
    let val: Value = serde_json::from_slice(&buf)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    Ok(Some(val))
}

pub(super) fn write_lsp_message<W: Write>(writer: &mut W, msg: &Value) -> io::Result<()> {
    let body = serde_json::to_vec(msg)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    write!(writer, "Content-Length: {}\r\n\r\n", body.len())?;
    writer.write_all(&body)?;
    writer.flush()
}

// ---------------------------------------------------------------------------
// Helpers: URI, cursor text extraction, hover formatting, symbol lookup
// ---------------------------------------------------------------------------

pub(super) fn uri_to_path(uri: &str) -> Option<PathBuf> {
    let raw = uri.strip_prefix("file://")?;
    let mut bytes = Vec::with_capacity(raw.len());
    let src = raw.as_bytes();
    let mut i = 0;
    while i < src.len() {
        if src[i] == b'%' && i + 2 < src.len() {
            if let Ok(hex) = std::str::from_utf8(&src[i + 1..i + 3]) {
                if let Ok(b) = u8::from_str_radix(hex, 16) {
                    bytes.push(b);
                    i += 3;
                    continue;
                }
            }
        }
        bytes.push(src[i]);
        i += 1;
    }
    let s = String::from_utf8(bytes).ok()?;
    Some(PathBuf::from(s))
}

pub(super) fn collect_workspace_tn_files(dir: &Path, out: &mut Vec<PathBuf>, limit: usize) {
    if out.len() >= limit {
        return;
    }
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
    entries.sort();
    for path in entries {
        if out.len() >= limit {
            break;
        }
        if path.is_dir() {
            let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if matches!(
                name,
                ".git" | "target" | "node_modules" | ".taut-cache" | ".taut" | "dist" | "build"
            ) {
                continue;
            }
            collect_workspace_tn_files(&path, out, limit);
        } else if path.extension().and_then(|e| e.to_str()) == Some("taut") {
            out.push(path);
        }
    }
}


pub(super) fn path_to_uri(path: &Path) -> String {
    let s = path.to_string_lossy();
    let encoded = s.replace(' ', "%20");
    if encoded.starts_with('/') {
        format!("file://{}", encoded)
    } else {
        format!("file:///{}", encoded)
    }
}

pub(super) fn span_file_uri(prog: &Program, span: Span, fallback_uri: &str) -> String {
    if span.file_id == 0 {
        return fallback_uri.to_string();
    }
    if let Some(p) = prog.source_files.get(span.file_id as usize) {
        if !p.starts_with('<') {
            return path_to_uri(Path::new(p));
        }
    }
    fallback_uri.to_string()
}

pub(super) fn extract_text_doc_pos(params: &Value) -> Option<(String, usize, usize)> {
    let uri = params
        .get("textDocument")?
        .get("uri")?
        .as_str()?
        .to_string();
    let pos = params.get("position")?;
    let line = pos.get("line")?.as_u64()? as usize;
    let ch = pos.get("character")?.as_u64()? as usize;
    Some((uri, line, ch))
}

pub(super) fn line_prefix_before_cursor(text: &str, line: usize, ch: usize) -> String {
    let Some(ln) = text.lines().nth(line) else {
        return String::new();
    };
    ln.chars().take(ch).collect()
}

#[derive(Debug, Clone)]
pub(super) struct CursorToken {
    pub(super) word: String,
    pub(super) qual_prefix: Option<String>,
    /// Exact byte offset of the `.` immediately preceding `word`, if any (supports chained
    /// expressions like `wrap(21).describe` where `qual_prefix` is `None`).
    pub(super) dot_offset: Option<usize>,
    pub(super) is_attr: bool,
    pub(super) is_string_lit: bool,
}

pub(super) fn word_at_position(text: &str, line: usize, ch: usize) -> Option<CursorToken> {
    let ln = text.lines().nth(line)?;
    let chars: Vec<char> = ln.chars().collect();
    if chars.is_empty() {
        return None;
    }
    let idx = ch.min(chars.len().saturating_sub(1));
    let is_ident = |c: char| c.is_alphanumeric() || c == '_';
    let pivot = if is_ident(chars[idx]) {
        idx
    } else if idx > 0 && is_ident(chars[idx - 1]) {
        idx - 1
    } else {
        return None;
    };
    let mut start = pivot;
    while start > 0 && is_ident(chars[start - 1]) {
        start -= 1;
    }
    let mut end = pivot + 1;
    while end < chars.len() && is_ident(chars[end]) {
        end += 1;
    }
    let word: String = chars[start..end].iter().collect();

    // Check whether cursor is inside a string literal on this line
    let mut in_str = false;
    let mut i = 0;
    while i < start {
        if chars[i] == '\\' && in_str {
            i += 2;
            continue;
        }
        if chars[i] == '"' {
            in_str = !in_str;
        }
        i += 1;
    }

    // Recognize dotted attributes `@domain.name` regardless of which segment the cursor sits on.
    let mut attr_start = start;
    while attr_start >= 2 && chars[attr_start - 1] == '.' && is_ident(chars[attr_start - 2]) {
        attr_start -= 1;
        while attr_start > 0 && is_ident(chars[attr_start - 1]) {
            attr_start -= 1;
        }
    }
    let is_attr = !in_str && attr_start > 0 && chars[attr_start - 1] == '@';
    let (word, qual_prefix) = if is_attr {
        let mut attr_end = end;
        while attr_end + 1 < chars.len() && chars[attr_end] == '.' && is_ident(chars[attr_end + 1]) {
            attr_end += 1;
            while attr_end < chars.len() && is_ident(chars[attr_end]) {
                attr_end += 1;
            }
        }
        (chars[attr_start..attr_end].iter().collect(), None)
    } else {
        let qual_prefix = if !in_str && start >= 2 && chars[start - 1] == '.' {
            let mut pstart = start - 1;
            while pstart > 0 && is_ident(chars[pstart - 1]) {
                pstart -= 1;
            }
            if pstart < start - 1 {
                Some(chars[pstart..start - 1].iter().collect())
            } else {
                None
            }
        } else {
            None
        };
        (word, qual_prefix)
    };
    let dot_offset = if !is_attr && !in_str && start >= 1 && chars[start - 1] == '.' {
        let lstart = line_start_offset(text, line);
        let dot_byte_in_line: usize = chars[..start - 1].iter().map(|c| c.len_utf8()).sum();
        Some(lstart + dot_byte_in_line)
    } else {
        None
    };
    Some(CursorToken {
        word,
        qual_prefix,
        dot_offset,
        is_attr,
        is_string_lit: in_str,
    })
}

pub(super) fn make_doc_symbol(name: &str, kind: u32, span: Span, detail: String, children: Vec<Value>) -> Value {
    let l0 = span.line.saturating_sub(1);
    let c0 = span.col.saturating_sub(1);
    let range = json!({
        "start": { "line": l0, "character": c0 },
        "end": { "line": l0, "character": c0 + name.len().max(1) }
    });
    json!({
        "name": name,
        "detail": detail,
        "kind": kind,
        "range": range,
        "selectionRange": range,
        "children": children
    })
}

pub(super) fn compute_import_insert_pos(lines: &[&str], imp: &str) -> (usize, String) {
    let mut last_import: Option<usize> = None;
    for (idx, line) in lines.iter().enumerate() {
        let t = line.trim_start();
        if t.starts_with("import ") || t.starts_with("pub import ") {
            last_import = Some(idx);
        }
    }
    if let Some(idx) = last_import {
        return (idx + 1, format!("{}\n", imp));
    }
    let mut idx = 0usize;
    while idx < lines.len() {
        let t = lines[idx].trim();
        if t.starts_with("//") || t.is_empty() {
            idx += 1;
        } else {
            break;
        }
    }
    (idx, format!("{}\n\n", imp))
}

