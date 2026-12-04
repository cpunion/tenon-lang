use std::env;
use std::fs;
use std::path::Path;
use taut_syntax::load_program_with_imports;
use taut_verify::{
    check_program, check_program_cached_on_disk, check_program_protocols,
    check_program_protocols_cached_on_disk,
};

pub(crate) fn disk_cache_enabled() -> bool {
    env::var("TAUT_NO_CACHE").as_deref() != Ok("1")
        && env::var("TAUT_NO_DISK_CACHE").as_deref() != Ok("1")
}

pub(crate) fn verify_program_cached(prog: &taut_syntax::Program) -> (taut_verify::CheckReport, bool) {
    if disk_cache_enabled() {
        check_program_cached_on_disk(prog, Path::new(".taut-cache"))
    } else {
        (check_program(prog), false)
    }
}

pub(crate) fn modelcheck_program_cached(
    prog: &taut_syntax::Program,
    no_cache: bool,
) -> (taut_verify::ModelCheckSuiteReport, bool) {
    if !no_cache && disk_cache_enabled() {
        check_program_protocols_cached_on_disk(prog, Path::new(".taut-cache"))
    } else {
        (check_program_protocols(prog), false)
    }
}


pub(crate) fn load_and_parse(path: &str) -> Result<taut_syntax::Program, String> {
    load_program_with_imports(Path::new(path))
}

pub(crate) fn is_verification_diag_code(code: &str) -> bool {
    code.starts_with("V10")
        || matches!(
            code,
            "E0410" | "E0411" | "E0412" | "E0413" | "E0420" | "E0421" | "E0430" | "E0440" | "E0441" | "E0442" | "E0443"
        )
}

pub(crate) fn extract_span_snippet(src: &str, span: taut_syntax::Span) -> Option<String> {
    if span.end <= span.start || span.end > src.len() {
        return None;
    }
    if !src.is_char_boundary(span.start) || !src.is_char_boundary(span.end) {
        return None;
    }
    let raw = src[span.start..span.end].trim();
    if raw.is_empty() {
        return None;
    }
    // Collapse multiline whitespace to a single readable condition line (capped at 140 Unicode chars)
    let compact: String = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    if compact.is_empty() {
        None
    } else if compact.chars().count() > 140 {
        let prefix: String = compact.chars().take(137).collect();
        Some(format!("{}...", prefix))
    } else {
        Some(compact)
    }
}

pub(crate) fn format_rich_diagnostic(file: &str, prog: &taut_syntax::Program, d: &taut_verify::Diagnostic) -> String {
    format_rich_diagnostic_with_src(file, prog, d, None)
}

pub(crate) fn format_rich_diagnostic_with_src(
    file: &str,
    prog: &taut_syntax::Program,
    d: &taut_verify::Diagnostic,
    src_override: Option<&str>,
) -> String {
    let mut out = String::new();
    let diag_file = prog
        .source_files
        .get(d.span.file_id as usize)
        .map(|s| s.as_str())
        .unwrap_or(file);
    out.push_str(&format!(
        "error[{}]: {}\n  --> {}:{}:{}\n",
        d.code, d.message, diag_file, d.span.line, d.span.col
    ));
    let owned_src;
    let src_opt: Option<&str> = if let Some(s) = src_override {
        Some(s)
    } else if d.span.line > 0 {
        owned_src = fs::read_to_string(diag_file).ok();
        owned_src.as_deref()
    } else {
        None
    };
    let mut condition_snippet: Option<String> = None;
    if d.span.line > 0 {
        if let Some(src) = src_opt {
            if is_verification_diag_code(&d.code) {
                condition_snippet = extract_span_snippet(src, d.span);
            }
            if let Some(src_line) = src.lines().nth(d.span.line - 1) {
                let lno = format!("{}", d.span.line);
                let pad = " ".repeat(lno.len());
                let col_off = d.span.col.saturating_sub(1);
                let max_line_w = src_line.len().saturating_sub(col_off).clamp(1, 100);
                let width = d.span.end.saturating_sub(d.span.start).clamp(1, max_line_w);
                out.push_str(&format!("  {} |\n", pad));
                out.push_str(&format!("  {} | {}\n", lno, src_line));
                out.push_str(&format!("  {} | {}{}\n", pad, " ".repeat(col_off), "^".repeat(width)));
            }
        }
    }
    if let Some(cond) = condition_snippet {
        out.push_str(&format!("  = condition: {}\n", cond));
    }
    for n in &d.notes {
        if let Some(v) = n.strip_prefix("verdict: ") {
            out.push_str(&format!("  = verdict: {}\n", v));
        } else {
            out.push_str(&format!("  = note: {}\n", n));
        }
    }
    if !d.counterexample.is_empty() {
        let pairs: Vec<String> = d
            .counterexample
            .iter()
            .map(|(k, v)| format!("{} = {}", k, v))
            .collect();
        out.push_str(&format!("  = counterexample: {}\n", pairs.join(", ")));
    }
    out
}

pub(crate) fn emit_sarif_report(file: &str, prog: &taut_syntax::Program, report: &taut_verify::CheckReport) -> String {
    let results: Vec<serde_json::Value> = report
        .diagnostics
        .iter()
        .map(|d| {
            let diag_file = prog
                .source_files
                .get(d.span.file_id as usize)
                .map(|s| s.as_str())
                .unwrap_or(file);
            let mut msg = d.message.clone();
            if !d.counterexample.is_empty() {
                let pairs: Vec<String> = d
                    .counterexample
                    .iter()
                    .map(|(k, v)| format!("{}={}", k, v))
                    .collect();
                msg.push_str(&format!(" (counterexample: {})", pairs.join(", ")));
            }
            serde_json::json!({
                "ruleId": d.code,
                "level": "error",
                "message": { "text": msg },
                "locations": [{
                    "physicalLocation": {
                        "artifactLocation": { "uri": diag_file },
                        "region": {
                            "startLine": d.span.line.max(1),
                            "startColumn": d.span.col.max(1)
                        }
                    }
                }]
            })
        })
        .collect();
    let doc = serde_json::json!({
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [{
            "tool": {
                "driver": {
                    "name": "taut",
                    "version": "1.0.0",
                    "informationUri": "https://github.com/taut-lang/taut"
                }
            },
            "results": results
        }]
    });
    serde_json::to_string_pretty(&doc).unwrap_or_else(|_| "{}".into())
}

