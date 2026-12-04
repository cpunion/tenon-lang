//! Canonical source code formatter for Taut (shared between `taut fmt` CLI,
//! `taut lsp` `textDocument/formatting`, and the pure-WASM browser playground).

/// Normalizes redundant horizontal whitespace in `import` / `pub import` /
/// `attr` / `pub attr` header lines and removes stray spaces between `@domain.name`
/// and `(` on attribute lines, leaving string literals and `//` comments untouched.
fn normalize_header_line(trimmed: &str) -> String {
    let is_import = trimmed.starts_with("import ")
        || trimmed.starts_with("import\t")
        || trimmed.starts_with("pub import ")
        || trimmed.starts_with("pub import\t")
        || trimmed.starts_with("pub  ");
    let is_attr_decl = trimmed.starts_with("pub attr ")
        || trimmed.starts_with("pub attr\t")
        || trimmed.starts_with("attr ")
        || trimmed.starts_with("attr\t");
    let is_attr_use = trimmed.starts_with('@');

    if !(is_import || is_attr_decl || is_attr_use) {
        return trimmed.to_string();
    }

    // Split off trailing `//` comment outside string literals so comments stay verbatim.
    let (code_part, comment_part) = split_line_comment(trimmed);

    if is_attr_use {
        // Normalize `@domain.name  (...)` -> `@domain.name(...)` while preserving interior spacing.
        let bytes = code_part.as_bytes();
        let mut i = 1usize;
        while i < bytes.len()
            && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'.')
        {
            i += 1;
        }
        let mut j = i;
        while j < bytes.len() && (bytes[j] == b' ' || bytes[j] == b'\t') {
            j += 1;
        }
        let mut out = if j > i && j < bytes.len() && bytes[j] == b'(' {
            let mut s = String::with_capacity(code_part.len());
            s.push_str(&code_part[..i]);
            s.push_str(&code_part[j..]);
            s
        } else {
            code_part.trim_end().to_string()
        };
        if let Some(c) = comment_part {
            out.push(' ');
            out.push_str(c);
        }
        return out;
    }

    // Check specifically for `pub import` / `import` / `pub attr` / `attr` after collapsing whitespace.
    let collapsed = collapse_spaces_outside_strings(code_part.trim_end());
    let looks_like_decl = collapsed.starts_with("import ")
        || collapsed.starts_with("pub import ")
        || collapsed.starts_with("attr ")
        || collapsed.starts_with("pub attr ");
    if !looks_like_decl {
        return trimmed.to_string();
    }
    let mut out = if collapsed.starts_with("pub attr ") || collapsed.starts_with("attr ") {
        // Normalize `pub attr name (args)` -> `pub attr name(args)`.
        collapsed.replace(" (", "(")
    } else {
        // Normalize `import a.b.{ X , Y  as  Z }` spacing cleanly.
        collapsed
            .replace(" ,", ",")
            .replace("{ ", "{")
            .replace(" }", "}")
    };
    if let Some(c) = comment_part {
        out.push(' ');
        out.push_str(c);
    }
    out
}

fn split_line_comment(line: &str) -> (&str, Option<&str>) {
    let bytes = line.as_bytes();
    let mut idx = 0usize;
    let mut in_str = false;
    while idx < bytes.len() {
        let b = bytes[idx];
        if in_str {
            if b == b'\\' && idx + 1 < bytes.len() {
                idx += 2;
                continue;
            }
            if b == b'"' {
                in_str = false;
            }
        } else if b == b'"' {
            in_str = true;
        } else if b == b'/' && idx + 1 < bytes.len() && bytes[idx + 1] == b'/' {
            return (line[..idx].trim_end(), Some(&line[idx..]));
        }
        idx += 1;
    }
    (line, None)
}

fn collapse_spaces_outside_strings(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let bytes = s.as_bytes();
    let mut i = 0usize;
    let mut in_str = false;
    let mut prev_space = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            out.push(b as char);
            if b == b'\\' && i + 1 < bytes.len() {
                i += 1;
                out.push(bytes[i] as char);
            } else if b == b'"' {
                in_str = false;
            }
            prev_space = false;
            i += 1;
            continue;
        }
        if b == b'"' {
            in_str = true;
            prev_space = false;
            out.push('"');
            i += 1;
            continue;
        }
        if b == b' ' || b == b'\t' {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
            i += 1;
            continue;
        }
        prev_space = false;
        let ch = s[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Formats Taut source code with consistent 4-space `{}` / `()` / `[]`
/// indentation, collapsed consecutive blank lines, preserved multiline
/// `"""..."""` strings and `/* ... */` block comments, and normalized
/// `pub import` / `pub attr` / `@domain.name(...)` headers.
pub fn format_taut_source(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let mut indent: usize = 0;
    let mut prev_blank = false;
    let mut in_triple_str = false;
    let mut block_comment_depth: usize = 0;

    for raw_line in src.lines() {
        // Preserve lines inside multi-line `"""..."""` raw/triple strings verbatim.
        if in_triple_str {
            out.push_str(raw_line);
            out.push('\n');
            let bytes = raw_line.as_bytes();
            let mut idx = 0usize;
            while idx + 2 < bytes.len() {
                if bytes[idx] == b'\\' {
                    idx += 2;
                    continue;
                }
                if bytes[idx] == b'"' && bytes[idx + 1] == b'"' && bytes[idx + 2] == b'"' {
                    in_triple_str = false;
                    idx += 3;
                    continue;
                }
                idx += 1;
            }
            prev_blank = false;
            continue;
        }

        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            if !out.is_empty() && !prev_blank {
                out.push('\n');
                prev_blank = true;
            }
            continue;
        }
        prev_blank = false;

        let normalized = if block_comment_depth == 0 {
            normalize_header_line(trimmed)
        } else {
            trimmed.to_string()
        };

        // Count leading closing delimiters (`}`, `)`, `]`) on this line to dedent before printing.
        let mut leading_closes = 0usize;
        if block_comment_depth == 0 {
            for ch in normalized.chars() {
                if matches!(ch, '}' | ')' | ']') {
                    leading_closes += 1;
                } else {
                    break;
                }
            }
        }
        let line_indent = indent.saturating_sub(leading_closes);
        for _ in 0..line_indent {
            out.push_str("    ");
        }
        out.push_str(&normalized);
        out.push('\n');

        // Scan net delimiter delta outside strings, `"""..."""`, `/* ... */`, and `//` comments.
        let mut opens = 0usize;
        let mut closes = 0usize;
        let bytes = normalized.as_bytes();
        let mut idx = 0usize;
        let mut in_str = false;
        while idx < bytes.len() {
            let b = bytes[idx];
            if block_comment_depth > 0 {
                if b == b'/' && idx + 1 < bytes.len() && bytes[idx + 1] == b'*' {
                    block_comment_depth += 1;
                    idx += 2;
                    continue;
                }
                if b == b'*' && idx + 1 < bytes.len() && bytes[idx + 1] == b'/' {
                    block_comment_depth -= 1;
                    idx += 2;
                    continue;
                }
                idx += 1;
                continue;
            }
            if in_triple_str {
                if b == b'\\' && idx + 1 < bytes.len() {
                    idx += 2;
                    continue;
                }
                if idx + 2 < bytes.len()
                    && b == b'"'
                    && bytes[idx + 1] == b'"'
                    && bytes[idx + 2] == b'"'
                {
                    in_triple_str = false;
                    idx += 3;
                    continue;
                }
                idx += 1;
                continue;
            }
            if in_str {
                if b == b'\\' && idx + 1 < bytes.len() {
                    idx += 2;
                    continue;
                }
                if b == b'"' {
                    in_str = false;
                }
            } else {
                if b == b'/' && idx + 1 < bytes.len() && bytes[idx + 1] == b'/' {
                    break;
                }
                if b == b'/' && idx + 1 < bytes.len() && bytes[idx + 1] == b'*' {
                    block_comment_depth += 1;
                    idx += 2;
                    continue;
                }
                if idx + 2 < bytes.len()
                    && b == b'"'
                    && bytes[idx + 1] == b'"'
                    && bytes[idx + 2] == b'"'
                {
                    in_triple_str = true;
                    idx += 3;
                    continue;
                }
                if b == b'"' {
                    in_str = true;
                } else if matches!(b, b'{' | b'(' | b'[') {
                    opens += 1;
                } else if matches!(b, b'}' | b')' | b']') {
                    closes += 1;
                }
            }
            idx += 1;
        }
        indent = indent.saturating_add(opens).saturating_sub(closes);
    }
    while out.ends_with("\n\n") {
        out.pop();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::format_taut_source;

    #[test]
    fn formats_pub_import_pub_attr_domain_attrs_and_unsafe_idempotently() {
        let messy = "\
pub   import   std.gpu.attr   as   gpu
import   std.ffi.{ CStr ,  Ptr  as  RawPtr }


@builtin_attr (\"demo.tag\")
pub   attr   tag (...args Any)

@verify.model_check (
init = init_s,
events = all_evs,
invariants = [
inv_a,
inv_b,
],
)
pub fn run_it(x Int) Int {
let s = \"\"\"
  keep raw
    indentation { intact }
\"\"\"
unsafe {
let y = x + 1
y
}
}
";
        let once = format_taut_source(messy);
        let twice = format_taut_source(&once);
        assert_eq!(once, twice, "formatter must be strictly idempotent");
        assert!(once.contains("pub import std.gpu.attr as gpu\n"));
        assert!(once.contains("import std.ffi.{CStr, Ptr as RawPtr}\n"));
        assert!(once.contains("@builtin_attr(\"demo.tag\")\n"));
        assert!(once.contains("pub attr tag(...args Any)\n"));
        assert!(once.contains("@verify.model_check(\n    init = init_s,\n    events = all_evs,\n    invariants = [\n        inv_a,\n        inv_b,\n    ],\n)\n"));
        assert!(once.contains("  keep raw\n    indentation { intact }\n"));
        assert!(once.contains("    unsafe {\n        let y = x + 1\n        y\n    }\n"));
    }
}
