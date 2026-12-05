use super::*;

#[cfg(not(target_arch = "wasm32"))]
pub(super) fn collect_z3_errors<'a>(lines: impl IntoIterator<Item = &'a str>) -> Vec<String> {
    lines
        .into_iter()
        .map(str::trim)
        .filter(|l| l.starts_with("(error") || l.contains("(error "))
        .map(ToString::to_string)
        .collect()
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) struct PersistentZ3 {
    pub(super) child: Child,
    pub(super) stdin: ChildStdin,
    pub(super) stdout: BufReader<ChildStdout>,
}

#[cfg(not(target_arch = "wasm32"))]
impl PersistentZ3 {
    pub(super) fn spawn() -> Result<Self, String> {
        let mut child = Command::new("z3")
            .args(["-in", "-smt2"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("failed to launch persistent z3: {}", e))?;
        let stdin = child.stdin.take().ok_or_else(|| "missing z3 stdin".to_string())?;
        let stdout = BufReader::new(child.stdout.take().ok_or_else(|| "missing z3 stdout".to_string())?);
        Ok(Self { child, stdin, stdout })
    }

    pub(super) fn query(&mut self, script: &str, vars: &BTreeMap<String, SmtSort>) -> Result<SmtOutcome, String> {
        // Strip trailing `(get-model)` so UNSAT queries finish in 1 roundtrip with zero model overhead!
        let core_script = script.trim_end().trim_end_matches("(get-model)").trim_end();
        writeln!(self.stdin, "(reset)").map_err(|e| e.to_string())?;
        self.stdin.write_all(core_script.as_bytes()).map_err(|e| e.to_string())?;
        writeln!(self.stdin, "\n(echo \"__TAUT_Z3_STATUS_END__\")").map_err(|e| e.to_string())?;
        self.stdin.flush().map_err(|e| e.to_string())?;

        let mut status_lines = Vec::new();
        let mut line = String::new();
        loop {
            line.clear();
            let n = self.stdout.read_line(&mut line).map_err(|e| e.to_string())?;
            if n == 0 {
                return Err("persistent z3 EOF".into());
            }
            let t = line.trim();
            if t == "__TAUT_Z3_STATUS_END__" || t == "\"__TAUT_Z3_STATUS_END__\"" {
                break;
            }
            if !t.is_empty() {
                status_lines.push(t.to_string());
            }
        }
        // Fail-Closed: ANY `(error ...)` emitted by Z3 invalidates subsequent `sat`/`unsat` lines!
        let z3_errors = collect_z3_errors(status_lines.iter().map(String::as_str));
        if !z3_errors.is_empty() {
            return Ok(SmtOutcome::Unknown(format!(
                "z3 solver error (Fail-Closed): {}",
                z3_errors.join("; ")
            )));
        }
        let first = status_lines.last().map(|s| s.as_str()).unwrap_or("");
        match first {
            "unsat" => Ok(SmtOutcome::Proved),
            "sat" => {
                writeln!(self.stdin, "(get-model)\n(echo \"__TAUT_Z3_MODEL_END__\")")
                    .map_err(|e| e.to_string())?;
                self.stdin.flush().map_err(|e| e.to_string())?;
                let mut model_buf = String::new();
                loop {
                    line.clear();
                    let n = self.stdout.read_line(&mut line).map_err(|e| e.to_string())?;
                    if n == 0 {
                        break;
                    }
                    let t = line.trim();
                    if t == "__TAUT_Z3_MODEL_END__" || t == "\"__TAUT_Z3_MODEL_END__\"" {
                        break;
                    }
                    model_buf.push_str(&line);
                }
                let model_errors = collect_z3_errors(model_buf.lines());
                if !model_errors.is_empty() {
                    return Ok(SmtOutcome::Unknown(format!(
                        "z3 model error (Fail-Closed): {}",
                        model_errors.join("; ")
                    )));
                }
                let model = parse_z3_model(&model_buf, vars);
                Ok(SmtOutcome::Counterexample(model))
            }
            other => Ok(SmtOutcome::Unknown(format!("z3 returned `{}` (Fail-Closed)", other))),
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for PersistentZ3 {
    fn drop(&mut self) {
        let _ = writeln!(self.stdin, "(exit)");
        let _ = self.stdin.flush();
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[cfg(not(target_arch = "wasm32"))]
thread_local! {
    static Z3_DAEMON: std::cell::RefCell<Option<PersistentZ3>> = const { std::cell::RefCell::new(None) };
}

#[cfg(target_arch = "wasm32")]
pub(super) fn run_z3(_script: &str, _vars: &BTreeMap<String, SmtSort>) -> SmtOutcome {
    SmtOutcome::Unknown(
        "L1 SMT solver (z3) is unavailable in browser WASM (Fail-Closed); L0 proofs, ghost E0703, and Shared-MIR model checking ran natively — run `taut check` locally for full Z3/cvc5 discharge"
            .into(),
    )
}

#[cfg(target_arch = "wasm32")]
pub fn run_z3_oneshot(script: &str, vars: &BTreeMap<String, SmtSort>) -> SmtOutcome {
    run_z3(script, vars)
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) fn run_z3(script: &str, vars: &BTreeMap<String, SmtSort>) -> SmtOutcome {
    // Fast path: reuse thread-local persistent incremental Z3 daemon (`(reset)` + framing, 5-10x faster than spawn!)
    let daemon_res = Z3_DAEMON.with(|cell| {
        let mut slot = cell.borrow_mut();
        if slot.is_none() {
            if let Ok(z) = PersistentZ3::spawn() {
                *slot = Some(z);
            }
        }
        if let Some(z) = slot.as_mut() {
            match z.query(script, vars) {
                Ok(outcome) => return Some(outcome),
                Err(_) => {
                    *slot = None;
                }
            }
        }
        None
    });
    if let Some(outcome) = daemon_res {
        return outcome;
    }

    // Fallback one-shot invocation (preserves strict Fail-Closed diagnostics if z3 missing or crashed,
    // and ONLY requests `(get-model)` after receiving `sat` so `unsat` never triggers `model is not available`).
    run_z3_oneshot(script, vars)
}

/// Public one-shot Z3 invocation helper (also directly unit-tested as the fallback when the
/// persistent Z3 session exits). Never sends `(get-model)` unless Z3 answers `sat`.
#[cfg(not(target_arch = "wasm32"))]
pub fn run_z3_oneshot(script: &str, vars: &BTreeMap<String, SmtSort>) -> SmtOutcome {
    let mut child = match Command::new("z3")
        .args(["-in", "-smt2"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(e) => {
            return SmtOutcome::Unknown(format!(
                "failed to launch z3 (Fail-Closed: solver required for L1 obligations): {}",
                e
            ));
        }
    };

    let Some(mut stdin) = child.stdin.take() else {
        let _ = child.kill();
        let _ = child.wait();
        return SmtOutcome::Unknown("missing one-shot z3 stdin (Fail-Closed)".into());
    };
    let Some(stdout_raw) = child.stdout.take() else {
        let _ = child.kill();
        let _ = child.wait();
        return SmtOutcome::Unknown("missing one-shot z3 stdout (Fail-Closed)".into());
    };
    let mut stdout = BufReader::new(stdout_raw);

    let core_script = script.trim_end().trim_end_matches("(get-model)").trim_end();
    if let Err(e) = stdin
        .write_all(core_script.as_bytes())
        .and_then(|_| writeln!(stdin, "\n(echo \"__TAUT_Z3_STATUS_END__\")"))
        .and_then(|_| stdin.flush())
    {
        let _ = child.kill();
        let _ = child.wait();
        return SmtOutcome::Unknown(format!("one-shot z3 write failed (Fail-Closed): {}", e));
    }

    let mut status_lines = Vec::new();
    let mut line = String::new();
    loop {
        line.clear();
        match stdout.read_line(&mut line) {
            Ok(0) => break,
            Ok(_) => {
                let t = line.trim();
                if t == "__TAUT_Z3_STATUS_END__" || t == "\"__TAUT_Z3_STATUS_END__\"" {
                    break;
                }
                if !t.is_empty() {
                    status_lines.push(t.to_string());
                }
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return SmtOutcome::Unknown(format!("one-shot z3 read failed (Fail-Closed): {}", e));
            }
        }
    }

    let z3_errors = collect_z3_errors(status_lines.iter().map(String::as_str));
    if !z3_errors.is_empty() {
        let _ = writeln!(stdin, "(exit)");
        let _ = stdin.flush();
        let _ = child.wait();
        return SmtOutcome::Unknown(format!(
            "z3 solver error (Fail-Closed): {}",
            z3_errors.join("; ")
        ));
    }

    let status = status_lines.last().map(|s| s.as_str()).unwrap_or("");
    let outcome = match status {
        "unsat" => SmtOutcome::Proved,
        "sat" => {
            if writeln!(stdin, "(get-model)\n(echo \"__TAUT_Z3_MODEL_END__\")").is_ok()
                && stdin.flush().is_ok()
            {
                let mut model_buf = String::new();
                loop {
                    line.clear();
                    match stdout.read_line(&mut line) {
                        Ok(0) | Err(_) => break,
                        Ok(_) => {
                            let t = line.trim();
                            if t == "__TAUT_Z3_MODEL_END__" || t == "\"__TAUT_Z3_MODEL_END__\"" {
                                break;
                            }
                            model_buf.push_str(&line);
                        }
                    }
                }
                let model_errors = collect_z3_errors(model_buf.lines());
                if !model_errors.is_empty() {
                    SmtOutcome::Unknown(format!(
                        "z3 model error (Fail-Closed): {}",
                        model_errors.join("; ")
                    ))
                } else {
                    SmtOutcome::Counterexample(parse_z3_model(&model_buf, vars))
                }
            } else {
                SmtOutcome::Unknown("one-shot z3 failed to request model (Fail-Closed)".into())
            }
        }
        other => SmtOutcome::Unknown(format!("z3 returned `{}` (Fail-Closed)", other)),
    };

    let _ = writeln!(stdin, "(exit)");
    let _ = stdin.flush();
    drop(stdin);
    let _ = child.wait();
    outcome
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) fn parse_smt_bitvec_u64(tok: &str) -> Option<u64> {
    if let Some(b) = tok.strip_prefix("#b") {
        u64::from_str_radix(b, 2).ok()
    } else if let Some(h) = tok.strip_prefix("#x") {
        u64::from_str_radix(h, 16).ok()
    } else {
        None
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) fn format_z3_fp_value(raw: &str, sort: SmtSort) -> Option<String> {
    let t = raw.trim();
    if t.contains("NaN") {
        return Some("NaN".into());
    }
    if t.contains("+oo") {
        return Some("+Inf".into());
    }
    if t.contains("-oo") {
        return Some("-Inf".into());
    }
    if t.contains("+zero") {
        return Some("0.0".into());
    }
    if t.contains("-zero") {
        return Some("-0.0".into());
    }
    if let Some(inner) = t.strip_prefix("(fp ").and_then(|s| s.strip_suffix(')')) {
        let parts: Vec<&str> = inner.split_whitespace().collect();
        if parts.len() == 3 {
            let sign = parse_smt_bitvec_u64(parts[0])?;
            let exp = parse_smt_bitvec_u64(parts[1])?;
            let sig = parse_smt_bitvec_u64(parts[2])?;
            if sort == SmtSort::Float32 {
                let bits = (((sign & 1) as u32) << 31)
                    | (((exp & 0xFF) as u32) << 23)
                    | ((sig & 0x7FFFFF) as u32);
                return Some(format!("{}", f32::from_bits(bits)));
            } else {
                let bits = ((sign & 1) << 63) | ((exp & 0x7FF) << 52) | (sig & 0x000F_FFFF_FFFF_FFFF);
                return Some(format!("{}", f64::from_bits(bits)));
            }
        }
    }
    None
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) fn parse_z3_model(stdout: &str, vars: &BTreeMap<String, SmtSort>) -> BTreeMap<String, String> {
    let mut result = BTreeMap::new();
    let lines: Vec<&str> = stdout.lines().collect();
    for (idx, line) in lines.iter().enumerate() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("(define-fun ") {
            let mut parts = rest.split_whitespace();
            let Some(sym) = parts.next() else {
                continue;
            };
            let (orig, sort): (String, SmtSort) =
                if let Some((k, &s)) = vars.iter().find(|(k, _)| smt_ident(k) == sym) {
                    // Filter compiler-internal SSA / temporary symbols so diagnostics focus on user vars.
                    if k.starts_with("__ssa_")
                        || k.starts_with("__up_")
                        || k.starts_with("__uc_")
                        || k.starts_with("__sh_")
                        || k.starts_with("__dec_entry")
                        || k.starts_with("__call_ret_")
                    {
                        continue;
                    }
                    if let Some(rest) = k.strip_prefix("__len__") {
                        (format!("len({})", rest.replace("__", ".")), s)
                    } else {
                        (k.clone(), s)
                    }
                } else if let Some(rest) = sym.strip_prefix("__len__") {
                    // Auto-declared list/text/bytes lengths (`__len__xs`, `__len__self__buf`) -> readable `len(...)`.
                    (format!("len({})", rest.replace("__", ".")), SmtSort::Int)
                } else {
                    continue;
                };
            // Handle both single-line `(define-fun x () Int 1900)` and multi-line `(define-fun x () Float64\n  (fp ...))`
            let _params = parts.next();
            let _sort_tok = parts.next();
            let inline_val: Vec<&str> = parts.collect();
            let val_raw = if !inline_val.is_empty() && !inline_val[0].starts_with("(_") {
                inline_val.join(" ")
            } else if let Some(next_line) = lines.get(idx + 1) {
                next_line.trim().to_string()
            } else {
                continue;
            };
            let trimmed_val = val_raw.trim();
            // Strip only the single closing paren of `(define-fun ...)` when present on the same line
            let unclosed = if trimmed_val.ends_with("))") {
                &trimmed_val[..trimmed_val.len() - 1]
            } else {
                trimmed_val.trim_end_matches(')')
            };
            if sort.is_fp() {
                if let Some(fp_str) = format_z3_fp_value(unclosed, sort) {
                    result.insert(orig.clone(), fp_str);
                    continue;
                }
            }
            let stripped = trimmed_val.trim_end_matches(')').trim();
            let val = if let Some(neg) = stripped.strip_prefix("(- ") {
                format!("-{}", neg.trim())
            } else {
                stripped.to_string()
            };
            result.insert(orig.clone(), val);
        }
    }
    result
}



/// Executes a standalone SMT-LIB2 script (used for strictly sound IEEE-754 RNE Real-abstraction
/// fallbacks when `QF_FP` bit-blasting hits `rlimit` on bounded finite nonlinear expressions).
pub fn solve_raw_smtlib(script: &str, vars: &BTreeMap<String, SmtSort>) -> SmtOutcome {
    let mut hasher = Sha256::new();
    hasher.update(script.as_bytes());
    let hash = format!("{:x}", hasher.finalize());

    if let Some(hit) = cache().lock().unwrap().get(&hash).cloned() {
        if hit == SmtOutcome::Proved {
            maybe_record_proved_cert(&hash, script);
        }
        return hit;
    }
    let outcome = run_z3(script, vars);
    if outcome == SmtOutcome::Proved {
        maybe_record_proved_cert(&hash, script);
    }
    if matches!(outcome, SmtOutcome::Proved | SmtOutcome::Counterexample(_)) {
        insert_vc_cache(hash, outcome.clone());
    }
    outcome
}

