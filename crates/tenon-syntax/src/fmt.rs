//! Canonical source code formatter for Tenon (shared between `tenon fmt` CLI
//! and the pure-WASM browser playground).

/// Formats Tenon source code with consistent 4-space brace indentation and
/// collapsed consecutive blank lines.
pub fn format_tenon_source(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let mut indent: usize = 0;
    let mut prev_blank = false;

    for raw_line in src.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            if !out.is_empty() && !prev_blank {
                out.push('\n');
                prev_blank = true;
            }
            continue;
        }
        prev_blank = false;

        // Count leading closing braces on this line to dedent before printing
        let mut leading_closes = 0usize;
        for ch in trimmed.chars() {
            if ch == '}' {
                leading_closes += 1;
            } else {
                break;
            }
        }
        let line_indent = indent.saturating_sub(leading_closes);
        for _ in 0..line_indent {
            out.push_str("    ");
        }
        out.push_str(trimmed);
        out.push('\n');

        // Scan net `{` / `}` delta outside string literals and `//` comments
        let mut opens = 0usize;
        let mut closes = 0usize;
        let bytes = trimmed.as_bytes();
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
            } else {
                if b == b'/' && idx + 1 < bytes.len() && bytes[idx + 1] == b'/' {
                    break;
                }
                if b == b'"' {
                    in_str = true;
                } else if b == b'{' {
                    opens += 1;
                } else if b == b'}' {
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
