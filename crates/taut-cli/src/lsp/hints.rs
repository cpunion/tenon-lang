use super::protocol::{offset_to_line_col, push_sem_tok};
use super::LspServer;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use taut_syntax::{Block, Expr, ExprKind, Item, Program, ScalarKind, Span, Stmt, TypeExpr};
use taut_verify::{ProofTier, SemanticIndex};

impl LspServer {
    pub(super) fn handle_inlay_hint(&self, params: &Value) -> Value {
        let Some(uri) = params
            .get("textDocument")
            .and_then(|t| t.get("uri"))
            .and_then(|u| u.as_str())
        else {
            return json!([]);
        };
        let Some(doc) = self.docs.get(uri) else {
            return json!([]);
        };
        let Some(analyzed) = self.analysis.get(uri) else {
            return json!([]);
        };
        let Some(rep) = analyzed.report.as_ref() else {
            return json!([]);
        };
        let mut hints: Vec<Value> = Vec::new();
        let lines: Vec<&str> = doc.text.lines().collect();

        // 1. Subtype-dependent `refine_cast[T](x)` resolved return type hints (`-> Range[2, 6]` vs `-> Result[Range[2, 4], Text]`)
        for (&byte_off, resolved_ty) in &rep.mir.refine_cast_types {
            let (l, _) = offset_to_line_col(&doc.text, byte_off);
            if let Some(line_str) = lines.get(l as usize) {
                let end_col = line_str.len() as u32;
                hints.push(json!({
                    "position": { "line": l, "character": end_col },
                    "label": format!(" -> {}", resolved_ty),
                    "kind": 1,
                    "paddingLeft": true,
                    "tooltip": format!("Subtype-dependent `refine_cast` statically resolved to `{}`", resolved_ty)
                }));
            }
        }

        // 2. Per-function static verification badges (`✓ L0/Z3`, `⚡ bounds`, `⚡ nsw`, `🛡 Farkas`, `⚡ @mem.fip`)
        if let Some(prog) = analyzed.raw_program.as_ref() {
            let emit_fn_proof_hint = |f: &taut_syntax::FnDecl,
                                      fn_key: &str,
                                      hints: &mut Vec<Value>| {
                let fn_line = f.span.line.saturating_sub(1) as u32;
                let fn_start = f.span.start;
                let fn_end = f.body.span.end.max(f.span.end);
                let fn_l0 = rep
                    .proofs
                    .iter()
                    .filter(|p| {
                        p.span.file_id == analyzed.active_file_id
                            && p.span.start >= fn_start
                            && p.span.start <= fn_end
                            && p.tier == ProofTier::L0Fast
                    })
                    .count();
                let fn_l1 = rep
                    .proofs
                    .iter()
                    .filter(|p| {
                        p.span.file_id == analyzed.active_file_id
                            && p.span.start >= fn_start
                            && p.span.start <= fn_end
                            && p.tier == ProofTier::L1Smt
                    })
                    .count();
                let fn_bounds = rep
                    .mir
                    .proved_safe_indices
                    .iter()
                    .filter(|&&off| off >= fn_start && off <= fn_end)
                    .count();
                let fn_no_ov = rep
                    .mir
                    .proved_no_overflow
                    .iter()
                    .filter(|&&off| off >= fn_start && off <= fn_end)
                    .count();
                let is_fip = rep.mir.fip_verified_fns.contains(fn_key);
                let has_farkas = (fn_bounds > 0 || fn_no_ov > 0) && rep.summary.farkas_kernel_audited > 0;
                if fn_l0 + fn_l1 + fn_bounds + fn_no_ov > 0 || is_fip {
                    let mut parts = Vec::new();
                    if fn_l0 + fn_l1 > 0 {
                        parts.push(format!("✓ {} L0 / {} Z3", fn_l0, fn_l1));
                    }
                    if fn_bounds > 0 {
                        parts.push(format!("⚡ {} bounds", fn_bounds));
                    }
                    if fn_no_ov > 0 {
                        parts.push(format!("⚡ {} nsw", fn_no_ov));
                    }
                    if has_farkas {
                        parts.push("🛡 Farkas".into());
                    }
                    if is_fip {
                        parts.push("⚡ @mem.fip".into());
                    }
                    if let Some(line_str) = lines.get(fn_line as usize) {
                        hints.push(json!({
                            "position": { "line": fn_line, "character": line_str.len() as u32 },
                            "label": format!("  [{}]", parts.join(" · ")),
                            "kind": 2,
                            "paddingLeft": true,
                            "tooltip": format!("Automatic static verification summary for `{}`: {}", f.name, parts.join(", "))
                        }));
                    }
                }
            };

            for item in &prog.items {
                if let Item::Fn(f) = item {
                    emit_fn_proof_hint(f, &f.name, &mut hints);
                    // 3. LSP 2.0 Tensor/Matrix static shape & compact byte-size inlay hints!
                    //    e.g. `Tensor[1, 1, 2, 3, 4, DType = Float16]` -> ` // rank=5, numel=24, 48B Float16`
                    fn collect_tensor_hints(
                        blk: &Block,
                        lines: &[&str],
                        hints: &mut Vec<Value>,
                    ) {
                        for stmt in &blk.stmts {
                            if let Stmt::Let { ty: Some(t), span, .. } = stmt {
                                if let Some(summary) = format_tensor_shape_hint(t) {
                                    let ln = span.line.saturating_sub(1) as u32;
                                    if let Some(line_str) = lines.get(ln as usize) {
                                        hints.push(json!({
                                            "position": { "line": ln, "character": line_str.len() as u32 },
                                            "label": format!("  // {}", summary),
                                            "kind": 1,
                                            "paddingLeft": true,
                                            "tooltip": format!("Static dependent-shape tensor layout: {}", summary)
                                        }));
                                    }
                                }
                            }
                            if let Stmt::While { body, .. } | Stmt::For { body, .. } = stmt {
                                collect_tensor_hints(body, lines, hints);
                            }
                        }
                    }
                    collect_tensor_hints(&f.body, &lines, &mut hints);

                    // 4. Inferred local variable type inlay hints for untyped `let x = ...` / `var x = ...`
                    //    Authoritative compiler `SemanticIndex` first; AST heuristic fallback only if missing.
                    let mut locals: BTreeMap<String, String> = BTreeMap::new();
                    for p in &f.params {
                        locals.insert(p.name.clone(), p.ty.display_name());
                    }
                    let full_prog = analyzed.full_program.as_ref().unwrap_or(prog);
                    collect_inferred_let_hints(
                        &f.body,
                        full_prog,
                        Some(&rep.semantic),
                        analyzed.active_file_id,
                        &mut locals,
                        &lines,
                        &mut hints,
                    );
                } else if let Item::Impl(im) = item {
                    let full_prog = analyzed.full_program.as_ref().unwrap_or(prog);
                    let target_disp = im.target_ty.display_name();
                    let target_base = target_disp.split('[').next().unwrap_or(&target_disp);
                    for m in &im.methods {
                        let mkey = format!("__m__{}__{}", target_base, m.name);
                        emit_fn_proof_hint(m, &mkey, &mut hints);
                        let mut locals: BTreeMap<String, String> = BTreeMap::new();
                        for p in &m.params {
                            let pty = if p.name == "self" && p.ty.display_name() == "Self" {
                                im.target_ty.display_name()
                            } else {
                                p.ty.display_name()
                            };
                            locals.insert(p.name.clone(), pty);
                        }
                        collect_inferred_let_hints(
                            &m.body,
                            full_prog,
                            Some(&rep.semantic),
                            analyzed.active_file_id,
                            &mut locals,
                            &lines,
                            &mut hints,
                        );
                    }
                }
            }
        }
        json!(hints)
    }


    pub(super) fn handle_code_lens(&self, params: &Value) -> Value {
        let Some(uri) = params.get("textDocument").and_then(|t| t.get("uri")).and_then(|u| u.as_str()) else {
            return Value::Array(Vec::new());
        };
        let Some(an) = self.analysis.get(uri) else {
            return Value::Array(Vec::new());
        };
        let Some(prog) = an.raw_program.as_ref() else {
            return Value::Array(Vec::new());
        };
        let file_path = self
            .docs
            .get(uri)
            .and_then(|d| d.path.as_ref())
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| uri.to_string());
        let mut lenses = Vec::new();
        for item in &prog.items {
            if let Item::Fn(f) = item {
                let ln = f.span.line.saturating_sub(1);
                let range = json!({
                    "start": { "line": ln, "character": 0 },
                    "end": { "line": ln, "character": 0 }
                });
                if f.is_test {
                    lenses.push(json!({
                        "range": range,
                        "command": {
                            "title": "▶ Run Test",
                            "command": "taut.runTest",
                            "arguments": [file_path, f.name]
                        }
                    }));
                }
                if f.name == "main" {
                    lenses.push(json!({
                        "range": range,
                        "command": {
                            "title": "🐞 Debug",
                            "command": "taut.debugFile",
                            "arguments": [file_path]
                        }
                    }));
                }
                if let Some(rep) = &an.report {
                    let fn_start = f.span.start;
                    let fn_end = f.body.span.end.max(f.span.end);
                    let has_cex = rep.diagnostics.iter().any(|d| {
                        d.span.file_id == an.active_file_id
                            && d.span.start >= fn_start
                            && d.span.start <= fn_end
                            && !d.counterexample.is_empty()
                    });
                    if has_cex {
                        lenses.push(json!({
                            "range": range,
                            "command": {
                                "title": "🧪 Emit @test Repro",
                                "command": "taut.emitRepro",
                                "arguments": [file_path, f.name]
                            }
                        }));
                    }
                    let mut l0_count = 0usize;
                    let mut l1_count = 0usize;
                    for p in &rep.proofs {
                        if p.span.file_id == an.active_file_id
                            && p.span.start >= fn_start
                            && p.span.start <= fn_end
                        {
                            match p.tier {
                                ProofTier::L0Fast => l0_count += 1,
                                ProofTier::L1Smt => l1_count += 1,
                            }
                        }
                    }
                    let proof_count = l0_count + l1_count;
                    let bounds_elided = rep
                        .mir
                        .proved_safe_indices
                        .iter()
                        .filter(|&&off| off >= fn_start && off <= fn_end)
                        .count();
                    let no_ov_proved = rep
                        .mir
                        .proved_no_overflow
                        .iter()
                        .filter(|&&off| off >= fn_start && off <= fn_end)
                        .count();
                    let mut badges = Vec::new();
                    if proof_count > 0 {
                        badges.push(format!(
                            "✓ {} proof{} (L0:{}, L1:{})",
                            proof_count,
                            if proof_count == 1 { "" } else { "s" },
                            l0_count,
                            l1_count
                        ));
                    }
                    if bounds_elided > 0 {
                        badges.push(format!(
                            "⚡ {} bounds check{} elided",
                            bounds_elided,
                            if bounds_elided == 1 { "" } else { "s" }
                        ));
                    }
                    if no_ov_proved > 0 {
                        badges.push(format!("⚡ {} nsw", no_ov_proved));
                    }
                    if (bounds_elided > 0 || no_ov_proved > 0) && rep.summary.farkas_kernel_audited > 0 {
                        badges.push("🛡 Farkas-audited".into());
                    }
                    if f.attrs.iter().any(|a| a.name == "gpu.kernel") {
                        let has_barrier_err = rep.diagnostics.iter().any(|d| {
                            d.code == "E0842"
                                && d.span.start >= fn_start
                                && d.span.start <= fn_end
                        });
                        let has_barrier_proof = rep.proofs.iter().any(|p| {
                            p.span.start >= fn_start
                                && p.span.start <= fn_end
                                && p.obligation.contains("barrier-uniformity")
                        });
                        let write_error = rep.diagnostics.iter().find(|d| {
                            d.code == "E0843" && d.span.file_id == f.span.file_id
                                && (fn_start..=fn_end).contains(&d.span.start)
                        });
                        let write_proof = rep.proofs.iter().find(|p| {
                            p.span == f.span && p.obligation.starts_with("E0843 disjoint-write")
                        });
                        let barrier_lbl = if has_barrier_err {
                            "E0842 barrier-divergent"
                        } else if has_barrier_proof {
                            "E0842 barrier-uniform"
                        } else {
                            "E0842 barrier-unproved"
                        };
                        let write_lbl = if let Some(p) = write_proof {
                            &p.obligation
                        } else if write_error.is_some_and(|d| !d.message.contains("unproved")) {
                            "E0843 write-conflict"
                        } else {
                            "E0843 write-disjoint unproved"
                        };
                        badges.push(format!(
                            "⚡ @gpu.kernel: {} · {} (MSL + WGSL)",
                            barrier_lbl, write_lbl
                        ));
                    }
                    if let Some(plan) = rep.mir.gpu_graphs.iter().find(|g| g.fn_name == f.name) {
                        let fused_summary = if plan.fusions.is_empty() {
                            "0 fused".to_string()
                        } else {
                            let names: Vec<&str> = plan.fusions.iter().map(|fu| fu.fused_name.as_str()).collect();
                            format!("{} fused ({})", plan.fusions.len(), names.join(", "))
                        };
                        badges.push(format!(
                            "⚡ @gpu.graph: {} pass(es) · {} · {} barrier(s) · {} VRAM slot(s)",
                            plan.nodes.len(),
                            fused_summary,
                            plan.barriers,
                            plan.vram_slots_used
                        ));
                    }
                    if rep.mir.checkfree_verified_fns.contains(&f.name) {
                        badges.push("⚡ @verify.checkfree".into());
                    }
                    if rep.mir.fip_verified_fns.contains(&f.name) {
                        badges.push("♻ @mem.fip".into());
                    }
                    if rep.mir.arena_verified_fns.contains(&f.name) {
                        badges.push("⛁ @mem.arena".into());
                    }
                    if !badges.is_empty() {
                        badges.push(format!("⏱ {}ms", an.verify_ms));
                        lenses.push(json!({
                            "range": range,
                            "command": {
                                "title": badges.join(" · "),
                                "command": ""
                            }
                        }));
                    }
                }
            } else if let Item::Record(r) = item {
                if let Some(dattr) = r.attrs.iter().find(|a| a.name == "derive") {
                    let ln = r.span.line.saturating_sub(1);
                    let col = r.span.col.saturating_sub(1);
                    let traits: Vec<String> = dattr
                        .args
                        .iter()
                        .filter_map(|a| match &a.value.kind {
                            ExprKind::Ident(s) => Some(s.clone()),
                            _ => None,
                        })
                        .collect();
                    let impl_cnt = an
                        .full_program
                        .as_ref()
                        .map(|fp| {
                            fp.items
                                .iter()
                                .filter(|it| match it {
                                    Item::Impl(im) => {
                                        let td = im.target_ty.display_name();
                                        td.split('[').next().unwrap_or(&td) == r.name
                                    }
                                    _ => false,
                                })
                                .count()
                        })
                        .unwrap_or(0);
                    lenses.push(json!({
                        "range": {
                            "start": { "line": ln, "character": 0 },
                            "end": { "line": ln, "character": 0 }
                        },
                        "command": {
                            "title": format!("⚙ Expand @derive({}) ({} impl{})", traits.join(", "), impl_cnt, if impl_cnt == 1 { "" } else { "s" }),
                            "command": "taut.expandMacro",
                            "arguments": [uri, ln, col]
                        }
                    }));
                }
            } else if let Item::Enum(e) = item {
                if let Some(dattr) = e.attrs.iter().find(|a| a.name == "derive") {
                    let ln = e.span.line.saturating_sub(1);
                    let col = e.span.col.saturating_sub(1);
                    let traits: Vec<String> = dattr
                        .args
                        .iter()
                        .filter_map(|a| match &a.value.kind {
                            ExprKind::Ident(s) => Some(s.clone()),
                            _ => None,
                        })
                        .collect();
                    let impl_cnt = an
                        .full_program
                        .as_ref()
                        .map(|fp| {
                            fp.items
                                .iter()
                                .filter(|it| match it {
                                    Item::Impl(im) => {
                                        let td = im.target_ty.display_name();
                                        td.split('[').next().unwrap_or(&td) == e.name
                                    }
                                    _ => false,
                                })
                                .count()
                        })
                        .unwrap_or(0);
                    lenses.push(json!({
                        "range": {
                            "start": { "line": ln, "character": 0 },
                            "end": { "line": ln, "character": 0 }
                        },
                        "command": {
                            "title": format!("⚙ Expand @derive({}) ({} impl{})", traits.join(", "), impl_cnt, if impl_cnt == 1 { "" } else { "s" }),
                            "command": "taut.expandMacro",
                            "arguments": [uri, ln, col]
                        }
                    }));
                }
            } else if let Item::MacroCall { name, span, .. } = item {
                let ln = span.line.saturating_sub(1);
                let col = span.col.saturating_sub(1);
                lenses.push(json!({
                    "range": {
                        "start": { "line": ln, "character": 0 },
                        "end": { "line": ln, "character": 0 }
                    },
                    "command": {
                        "title": format!("⚙ Expand {}!()", name),
                        "command": "taut.expandMacro",
                        "arguments": [uri, ln, col]
                    }
                }));
            }
        }
        Value::Array(lenses)
    }

    pub(super) fn handle_semantic_tokens(&self, params: &Value) -> Value {
        let Some(uri) = params
            .get("textDocument")
            .and_then(|t| t.get("uri"))
            .and_then(|u| u.as_str())
        else {
            return json!({ "data": [] });
        };
        let Some(doc) = self.docs.get(uri) else {
            return json!({ "data": [] });
        };
        // Token types: 0=keyword, 1=type, 2=function, 3=variable, 4=number, 5=string, 6=operator, 7=macro
        // Modifiers: bit 0=declaration, bit 1=readonly, bit 2=ghost
        let mut data: Vec<u32> = Vec::new();
        let mut prev_line: u32 = 0;
        let mut prev_col: u32 = 0;
        for (l_idx, line) in doc.text.lines().enumerate() {
            let bytes = line.as_bytes();
            let mut i = 0usize;
            while i < bytes.len() {
                if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
                    break;
                }
                if bytes[i] == b'"' {
                    let start = i;
                    i += 1;
                    while i < bytes.len() && bytes[i] != b'"' {
                        if bytes[i] == b'\\' {
                            i += 1;
                        }
                        i += 1;
                    }
                    if i < bytes.len() {
                        i += 1;
                    }
                    push_sem_tok(&mut data, &mut prev_line, &mut prev_col, l_idx as u32, start as u32, (i - start) as u32, 5, 0);
                    continue;
                }
                if bytes[i].is_ascii_digit() {
                    let start = i;
                    while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'.') {
                        i += 1;
                    }
                    push_sem_tok(&mut data, &mut prev_line, &mut prev_col, l_idx as u32, start as u32, (i - start) as u32, 4, 0);
                    continue;
                }
                if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
                    let start = i;
                    while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                        i += 1;
                    }
                    let word = &line[start..i];
                    let is_macro = i < bytes.len() && bytes[i] == b'!';
                    if is_macro {
                        i += 1;
                        push_sem_tok(&mut data, &mut prev_line, &mut prev_col, l_idx as u32, start as u32, (i - start) as u32, 7, 0);
                    } else if matches!(
                        word,
                        "pub" | "fn" | "pure" | "async" | "await" | "unsafe" | "comptime" | "macro"
                            | "quote" | "attr" | "record" | "enum" | "interface" | "impl" | "type"
                            | "const" | "extern" | "bitfield" | "union" | "test" | "let" | "var"
                            | "if" | "else" | "match" | "while" | "for" | "in" | "return" | "break"
                            | "continue" | "defer" | "assert" | "mutate" | "import" | "as" | "where"
                            | "requires" | "ensures" | "invariant" | "decreases" | "old" | "forall"
                            | "exists" | "inout" | "dyn" | "true" | "false"
                    ) {
                        push_sem_tok(&mut data, &mut prev_line, &mut prev_col, l_idx as u32, start as u32, word.len() as u32, 0, 0);
                    } else if matches!(word, "ghost" | "lemma") {
                        push_sem_tok(&mut data, &mut prev_line, &mut prev_col, l_idx as u32, start as u32, word.len() as u32, 0, 4);
                    } else if word.chars().next().is_some_and(|c| c.is_ascii_uppercase()) {
                        push_sem_tok(&mut data, &mut prev_line, &mut prev_col, l_idx as u32, start as u32, word.len() as u32, 1, 0);
                    } else if i < bytes.len() && (bytes[i] == b'(' || bytes[i] == b'[') {
                        push_sem_tok(&mut data, &mut prev_line, &mut prev_col, l_idx as u32, start as u32, word.len() as u32, 2, 0);
                    }
                    continue;
                }
                i += 1;
            }
        }
        json!({ "data": data })
    }
}

pub(super) fn guess_var_type_in_source(src: &str, var_name: &str) -> Option<String> {
    // 1. Parameter pattern: `var_name TypeName` inside `(...)`
    for line in src.lines() {
        let tokens: Vec<&str> = line
            .split(|c: char| !c.is_alphanumeric() && c != '_')
            .filter(|t| !t.is_empty())
            .collect();
        for w in tokens.windows(2) {
            if w[0] == var_name && w[1].chars().next().is_some_and(|c| c.is_uppercase()) {
                return Some(w[1].to_string());
            }
        }
        // 2. Binding pattern: `let var_name = TypeName {` or `var var_name = TypeName.new(`
        for prefix in [format!("let {} = ", var_name), format!("var {} = ", var_name)] {
            if let Some(idx) = line.find(&prefix) {
                let rest = line[idx + prefix.len()..].trim();
                let ty_tok: String = rest.chars().take_while(|c| c.is_alphanumeric() || *c == '_').collect();
                if ty_tok.chars().next().is_some_and(|c| c.is_uppercase()) {
                    return Some(ty_tok);
                }
            }
        }
    }
    None
}

fn infer_let_inlay_type(
    expr: &Expr,
    prog: &Program,
    locals: &BTreeMap<String, String>,
) -> Option<String> {
    match &expr.kind {
        ExprKind::Int(_) => Some("Int".into()),
        ExprKind::Float(_) => Some("Float".into()),
        ExprKind::Bool(_) => Some("Bool".into()),
        ExprKind::Str(_) => Some("Text".into()),
        ExprKind::Ident(s) => locals.get(s).cloned(),
        ExprKind::RecordLit { name, .. } => Some(name.clone()),
        ExprKind::Cast { ty, .. } => Some(ty.display_name()),
        ExprKind::List(es) => {
            let elem = es
                .first()
                .and_then(|e| infer_let_inlay_type(e, prog, locals))
                .unwrap_or_else(|| "Any".into());
            Some(format!("List[{}]", elem))
        }
        ExprKind::Tuple(es) => {
            let parts: Vec<String> = es
                .iter()
                .map(|e| infer_let_inlay_type(e, prog, locals).unwrap_or_else(|| "_".into()))
                .collect();
            Some(format!("({})", parts.join(", ")))
        }
        ExprKind::Unary { op, expr: inner } => match op {
            taut_syntax::UnOp::Not => Some("Bool".into()),
            _ => infer_let_inlay_type(inner, prog, locals),
        },
        ExprKind::Binary { op, left, right } => match op {
            taut_syntax::BinOp::Eq
            | taut_syntax::BinOp::Ne
            | taut_syntax::BinOp::Lt
            | taut_syntax::BinOp::Le
            | taut_syntax::BinOp::Gt
            | taut_syntax::BinOp::Ge
            | taut_syntax::BinOp::And
            | taut_syntax::BinOp::Or
            | taut_syntax::BinOp::Implies => Some("Bool".into()),
            taut_syntax::BinOp::Concat => Some("Text".into()),
            _ => infer_let_inlay_type(left, prog, locals)
                .or_else(|| infer_let_inlay_type(right, prog, locals)),
        },
        ExprKind::Field { target, field } => {
            let recv_ty = infer_let_inlay_type(target, prog, locals)?;
            let short_recv = recv_ty.rsplit("__").next().unwrap_or(&recv_ty);
            for item in &prog.items {
                if let Item::Record(r) = item {
                    let rshort = r.name.rsplit("__").next().unwrap_or(&r.name);
                    if r.name == recv_ty || rshort == short_recv {
                        if let Some(f) = r.fields.iter().find(|fd| fd.name == *field) {
                            return Some(f.ty.display_name());
                        }
                    }
                }
            }
            None
        }
        ExprKind::Call { callee, .. } => {
            let fname = match &callee.kind {
                ExprKind::Ident(s) => Some(s.as_str()),
                ExprKind::Field { field, .. } => Some(field.as_str()),
                _ => None,
            }?;
            match fname {
                "len" | "byte_at" | "float_to_int" | "time_now_ms" | "thread_spawn"
                | "thread_join" | "task_spawn" | "task_join" => return Some("Int".into()),
                "int_to_float" | "parse_float" => return Some("Float".into()),
                "is_finite" | "float_is_nan" => return Some("Bool".into()),
                "str_slice" | "str_concat" | "float_to_text" | "int_to_text" => {
                    return Some("Text".into())
                }
                "atomic_new" => return Some("AtomicInt".into()),
                _ => {}
            }
            for item in &prog.items {
                match item {
                    Item::Fn(f) if f.name == fname || f.name.ends_with(&format!("__{}", fname)) => {
                        if let Some(rt) = &f.ret_ty {
                            return Some(rt.display_name());
                        }
                    }
                    Item::Impl(imp) => {
                        for m in &imp.methods {
                            if m.name == fname {
                                if let Some(rt) = &m.ret_ty {
                                    return Some(rt.display_name());
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
            None
        }
        ExprKind::If { then_block, else_branch, .. } => then_block
            .tail
            .as_deref()
            .and_then(|e| infer_let_inlay_type(e, prog, locals))
            .or_else(|| {
                else_branch
                    .as_deref()
                    .and_then(|e| infer_let_inlay_type(e, prog, locals))
            }),
        ExprKind::Block(b) | ExprKind::Unsafe(b) | ExprKind::Comptime(b) => b
            .tail
            .as_deref()
            .and_then(|e| infer_let_inlay_type(e, prog, locals)),
        _ => None,
    }
}

fn collect_inferred_let_hints(
    blk: &Block,
    prog: &Program,
    semantic: Option<&SemanticIndex>,
    active_file_id: u32,
    locals: &mut BTreeMap<String, String>,
    lines: &[&str],
    hints: &mut Vec<Value>,
) {
    for stmt in &blk.stmts {
        match stmt {
            Stmt::Let { name, ty, value, span, .. } => {
                if let Some(t) = ty {
                    locals.insert(name.clone(), t.display_name());
                } else if name != "_" {
                    let from_semantic = semantic.and_then(|s| {
                        s.local_type(active_file_id, span.start)
                            .or_else(|| s.local_type(span.file_id, span.start))
                            .map(|st| st.to_string())
                    });
                    if let Some(inferred) =
                        from_semantic.or_else(|| infer_let_inlay_type(value, prog, locals))
                    {
                        locals.insert(name.clone(), inferred.clone());
                        let ln = span.line.saturating_sub(1) as u32;
                        if let Some(line_str) = lines.get(ln as usize) {
                            let pat_let = format!("let {}", name);
                            let pat_var = format!("var {}", name);
                            let col_opt = line_str
                                .find(&pat_let)
                                .map(|i| i + pat_let.len())
                                .or_else(|| line_str.find(&pat_var).map(|i| i + pat_var.len()));
                            if let Some(col) = col_opt {
                                hints.push(json!({
                                    "position": { "line": ln, "character": col as u32 },
                                    "label": format!(": {}", inferred),
                                    "kind": 1,
                                    "paddingLeft": false,
                                    "paddingRight": false,
                                    "tooltip": format!("Inferred type `{}` for `{}`", inferred, name)
                                }));
                            }
                        }
                    }
                }
            }
            Stmt::While { body, .. }
            | Stmt::For { body, .. }
            | Stmt::Mutate { body, .. }
            | Stmt::Phase { body, .. } => {
                collect_inferred_let_hints(
                    body,
                    prog,
                    semantic,
                    active_file_id,
                    locals,
                    lines,
                    hints,
                );
            }
            _ => {}
        }
    }
}

fn format_tensor_shape_hint(ty: &TypeExpr) -> Option<String> {
    let TypeExpr::Named { name, args, .. } = ty else {
        return None;
    };
    if !matches!(name.as_str(), "Tensor" | "Matrix" | "Tensor3D" | "Tensor4D") || args.is_empty() {
        return None;
    }
    let mut dims: Vec<i64> = Vec::new();
    let mut dtype = "Float32".to_string();
    for a in args {
        if let Some((k, v)) = a.as_named_arg() {
            if k == "DType" {
                dtype = v.display_name();
            }
            continue;
        }
        let d = a.display_name();
        if let Ok(n) = d.parse::<i64>() {
            dims.push(n);
        } else if ScalarKind::from_name(&d).is_some() {
            dtype = d;
        }
    }
    if dims.is_empty() {
        return None;
    }
    let numel: i64 = dims.iter().try_fold(1i64, |acc, &x| acc.checked_mul(x))?;
    let elem_bytes = ScalarKind::from_name(&dtype).map(|k| k.byte_size() as i64).unwrap_or(4);
    let total_bytes = numel.checked_mul(elem_bytes)?;
    let byte_str = if total_bytes >= 1024 * 1024 {
        format!("{}MB", total_bytes / (1024 * 1024))
    } else if total_bytes >= 1024 {
        format!("{}KB", total_bytes / 1024)
    } else {
        format!("{}B", total_bytes)
    };
    Some(format!(
        "rank={}, numel={}, {} {}",
        dims.len(),
        numel,
        byte_str,
        dtype
    ))
}

fn collect_call_sites_expr(expr: &Expr, out: &mut Vec<(String, Span)>) {
    match &expr.kind {
        ExprKind::Call { callee, args } => {
            match &callee.kind {
                ExprKind::Ident(name) => out.push((name.clone(), callee.span)),
                ExprKind::Field { target, field } => {
                    out.push((field.clone(), callee.span));
                    collect_call_sites_expr(target, out);
                }
                ExprKind::GenericInst { expr: inner, .. } => {
                    match &inner.kind {
                        ExprKind::Ident(name) => out.push((name.clone(), inner.span)),
                        ExprKind::Field { target, field } => {
                            out.push((field.clone(), inner.span));
                            collect_call_sites_expr(target, out);
                        }
                        _ => collect_call_sites_expr(inner, out),
                    }
                }
                _ => collect_call_sites_expr(callee, out),
            }
            for a in args {
                collect_call_sites_expr(&a.value, out);
            }
        }
        ExprKind::Binary { left, right, .. } => {
            collect_call_sites_expr(left, out);
            collect_call_sites_expr(right, out);
        }
        ExprKind::Unary { expr: e, .. }
        | ExprKind::Field { target: e, .. }
        | ExprKind::TupleIndex { target: e, .. }
        | ExprKind::Cast { expr: e, .. }
        | ExprKind::TryCast { expr: e, .. }
        | ExprKind::Try(e)
        | ExprKind::Await(e) => collect_call_sites_expr(e, out),
        ExprKind::Index { target, index } => {
            collect_call_sites_expr(target, out);
            collect_call_sites_expr(index, out);
        }
        ExprKind::List(es) | ExprKind::Tuple(es) => {
            for e in es {
                collect_call_sites_expr(e, out);
            }
        }
        ExprKind::RecordLit { fields, .. } => {
            for (_, v) in fields {
                collect_call_sites_expr(v, out);
            }
        }
        ExprKind::If { cond, then_block, else_branch } => {
            collect_call_sites_expr(cond, out);
            collect_call_sites_block(then_block, out);
            if let Some(eb) = else_branch {
                collect_call_sites_expr(eb, out);
            }
        }
        ExprKind::Block(b) | ExprKind::Unsafe(b) => collect_call_sites_block(b, out),
        ExprKind::Match { scrutinee, arms } => {
            collect_call_sites_expr(scrutinee, out);
            for arm in arms {
                if let Some(g) = &arm.guard {
                    collect_call_sites_expr(g, out);
                }
                collect_call_sites_expr(&arm.body, out);
            }
        }
        ExprKind::Lambda { body, .. } => collect_call_sites_expr(body, out),
        _ => {}
    }
}

pub(super) fn collect_call_sites_block(blk: &Block, out: &mut Vec<(String, Span)>) {
    for s in &blk.stmts {
        match s {
            Stmt::Let { value, .. } | Stmt::LetTuple { value, .. } => {
                collect_call_sites_expr(value, out);
            }
            Stmt::Assign { target, value, .. } => {
                collect_call_sites_expr(target, out);
                collect_call_sites_expr(value, out);
            }
            Stmt::Expr { expr, .. }
            | Stmt::Assert { cond: expr, .. }
            | Stmt::Return { value: Some(expr), .. } => {
                collect_call_sites_expr(expr, out);
            }
            Stmt::While { cond, body, .. } => {
                collect_call_sites_expr(cond, out);
                collect_call_sites_block(body, out);
            }
            Stmt::For { iter, body, .. } => {
                collect_call_sites_expr(iter, out);
                collect_call_sites_block(body, out);
            }
            Stmt::Defer { body, .. }
            | Stmt::Mutate { body, .. }
            | Stmt::Phase { body, .. }
            | Stmt::Ghost { body, .. } => {
                collect_call_sites_block(body, out);
            }
            _ => {}
        }
    }
    if let Some(t) = &blk.tail {
        collect_call_sites_expr(t, out);
    }
}

