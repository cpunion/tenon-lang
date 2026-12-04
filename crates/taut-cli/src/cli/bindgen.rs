use std::fs;
use std::path::Path;
use std::process::ExitCode;

fn map_c_type_to_taut(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed == "const char*" || trimmed == "const char *" {
        return "CStr".into();
    }
    let s = trimmed
        .replace("const ", "")
        .replace("restrict ", "")
        .replace("__restrict ", "")
        .replace("volatile ", "")
        .trim()
        .to_string();
    if s.ends_with('*') {
        let base = s.trim_end_matches('*').trim();
        return match base {
            "char" => "Ptr[UInt8]".into(),
            "void" => "Ptr[CVoid]".into(),
            other => format!("Ptr[{}]", map_c_type_to_taut(other)),
        };
    }
    match s.as_str() {
        "void" => "CVoid".into(),
        "bool" | "_Bool" => "Bool".into(),
        "int8_t" | "signed char" => "Int8".into(),
        "uint8_t" | "unsigned char" | "char" => "UInt8".into(),
        "int16_t" | "short" => "Int16".into(),
        "uint16_t" | "unsigned short" => "UInt16".into(),
        "int32_t" | "int" => "Int32".into(),
        "uint32_t" | "unsigned int" | "unsigned" => "UInt32".into(),
        "int64_t" | "long" | "long long" => "Int64".into(),
        "uint64_t" | "unsigned long" | "unsigned long long" => "UInt64".into(),
        "size_t" => "USize".into(),
        "ssize_t" | "ptrdiff_t" => "ISize".into(),
        "float" => "Float32".into(),
        "double" => "Float64".into(),
        "_Float16" | "__fp16" => "Float16".into(),
        other => other.trim_start_matches("struct ").to_string(),
    }
}

fn sanitize_taut_param(name: &str, idx: usize) -> String {
    if name.is_empty()
        || matches!(
            name,
            "fn" | "let" | "var" | "if" | "else" | "match" | "while" | "for" | "in" | "return"
                | "record" | "enum" | "type" | "pub" | "import" | "impl" | "extern" | "unsafe"
                | "true" | "false" | "and" | "or" | "not" | "as" | "is" | "where" | "self"
        )
    {
        format!("arg{}", idx)
    } else {
        name.to_string()
    }
}

fn map_clang_qual_type(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.contains("(*)") || trimmed.contains("(*)(") {
        return "Ptr[CVoid]".into();
    }
    if let Some(br) = trimmed.find('[') {
        let base = trimmed[..br].trim();
        return format!("Ptr[{}]", map_clang_qual_type(base));
    }
    if trimmed == "const char *" || trimmed == "const char*" {
        return "CStr".into();
    }
    map_c_type_to_taut(trimmed)
}

fn try_bindgen_via_clang_ast(
    hpath: &str,
    include_dirs: &[String],
    defines: &[String],
    link_lib: Option<&str>,
    sysroot: Option<&str>,
) -> Result<(String, usize, usize, usize), String> {
    let mut cmd = std::process::Command::new("clang");
    cmd.args(["-x", "c", "-Xclang", "-ast-dump=json", "-fsyntax-only", "-Wno-everything"]);
    if let Some(sr) = sysroot {
        cmd.args(["-isysroot", sr]);
    } else if cfg!(target_os = "macos") {
        if let Ok(sdk) = std::process::Command::new("xcrun").arg("--show-sdk-path").output() {
            if sdk.status.success() {
                let p = String::from_utf8_lossy(&sdk.stdout).trim().to_string();
                if !p.is_empty() {
                    cmd.args(["-isysroot", &p]);
                }
            }
        }
    }
    for inc in include_dirs {
        cmd.arg(format!("-I{}", inc));
    }
    for def in defines {
        cmd.arg(format!("-D{}", def));
    }
    cmd.arg(hpath);
    let out = cmd.output().map_err(|e| format!("failed to run clang: {}", e))?;
    if out.stdout.is_empty() {
        return Err(String::from_utf8_lossy(&out.stderr).to_string());
    }
    let root: serde_json::Value =
        serde_json::from_slice(&out.stdout).map_err(|e| format!("invalid clang AST JSON: {}", e))?;
    let Some(inner) = root.get("inner").and_then(|v| v.as_array()) else {
        return Err("clang AST JSON missing top-level `inner` array".into());
    };

    let target_canon = fs::canonicalize(hpath)
        .map(|p| p.to_string_lossy().to_string())
        .unwrap_or_else(|_| hpath.to_string());
    let target_base = Path::new(hpath)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(hpath)
        .to_string();

    let mut cur_file = String::new();
    let mut seen_structs = std::collections::BTreeSet::new();
    let mut seen_enums = std::collections::BTreeSet::new();
    let mut seen_fns = std::collections::BTreeSet::new();
    let mut consts: Vec<String> = Vec::new();
    let mut records: Vec<String> = Vec::new();
    let mut extern_fns: Vec<String> = Vec::new();

    for node in inner {
        if let Some(f) = node
            .get("loc")
            .and_then(|l| l.get("file").or_else(|| l.get("expansionLoc").and_then(|e| e.get("file"))))
            .and_then(|v| v.as_str())
        {
            cur_file = f.to_string();
        }
        let in_target = cur_file == hpath
            || cur_file == target_canon
            || Path::new(&cur_file)
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n == target_base);
        if !in_target {
            continue;
        }
        let kind = node.get("kind").and_then(|k| k.as_str()).unwrap_or("");
        match kind {
            "EnumDecl" => {
                if let Some(items) = node.get("inner").and_then(|v| v.as_array()) {
                    let mut next_val: i64 = 0;
                    for ec in items {
                        if ec.get("kind").and_then(|k| k.as_str()) == Some("EnumConstantDecl") {
                            if let Some(ename) = ec.get("name").and_then(|n| n.as_str()) {
                                if let Some(val) = ec
                                    .get("inner")
                                    .and_then(|a| a.as_array())
                                    .and_then(|a| a.first())
                                    .and_then(|x| {
                                        x.get("value")
                                            .and_then(|v| v.as_str())
                                            .and_then(|s| s.parse::<i64>().ok())
                                            .or_else(|| {
                                                x.get("inner")
                                                    .and_then(|b| b.as_array())
                                                    .and_then(|b| b.first())
                                                    .and_then(|y| y.get("value"))
                                                    .and_then(|v| v.as_str())
                                                    .and_then(|s| s.parse::<i64>().ok())
                                            })
                                    })
                                {
                                    next_val = val;
                                }
                                if seen_enums.insert(ename.to_string()) {
                                    consts.push(format!("pub const {} Int = {}", ename, next_val));
                                }
                                next_val += 1;
                            }
                        }
                    }
                }
            }
            "RecordDecl" => {
                let tag_used = node.get("tagUsed").and_then(|t| t.as_str()).unwrap_or("struct");
                if tag_used != "struct" {
                    continue;
                }
                let Some(sname) = node.get("name").and_then(|n| n.as_str()) else {
                    continue;
                };
                if sname.is_empty() || sname.starts_with('_') {
                    continue;
                }
                let Some(fields_arr) = node.get("inner").and_then(|v| v.as_array()) else {
                    continue;
                };
                let mut fields = Vec::new();
                for fd in fields_arr {
                    if fd.get("kind").and_then(|k| k.as_str()) == Some("FieldDecl") {
                        if let Some(fname) = fd.get("name").and_then(|n| n.as_str()) {
                            let qt = fd
                                .get("type")
                                .and_then(|t| t.get("desugaredQualType").or_else(|| t.get("qualType")))
                                .and_then(|s| s.as_str())
                                .unwrap_or("int64_t");
                            fields.push((sanitize_taut_param(fname, fields.len()), map_clang_qual_type(qt)));
                        }
                    }
                }
                if !fields.is_empty() && seen_structs.insert(sname.to_string()) {
                    let mut s = format!("@ffi.repr(C)\npub record {} {{\n", sname);
                    for (fnm, fty) in fields {
                        s.push_str(&format!("    {} {}\n", fnm, fty));
                    }
                    s.push_str("}\n");
                    records.push(s);
                }
            }
            "FunctionDecl" => {
                let Some(fname) = node.get("name").and_then(|n| n.as_str()) else {
                    continue;
                };
                if fname.is_empty() || fname.starts_with("__") || node.get("isImplicit").and_then(|b| b.as_bool()) == Some(true) {
                    continue;
                }
                if node.get("storageClass").and_then(|s| s.as_str()) == Some("static") {
                    continue;
                }
                if !seen_fns.insert(fname.to_string()) {
                    continue;
                }
                let sig_str = node
                    .get("type")
                    .and_then(|t| t.get("qualType"))
                    .and_then(|s| s.as_str())
                    .unwrap_or("void ()");
                let raw_ret = sig_str.split('(').next().unwrap_or("void").trim();
                let taut_ret = map_clang_qual_type(raw_ret);
                let mut tparams = Vec::new();
                if let Some(children) = node.get("inner").and_then(|v| v.as_array()) {
                    for (pi, ch) in children.iter().enumerate() {
                        if ch.get("kind").and_then(|k| k.as_str()) == Some("ParmVarDecl") {
                            let pname = ch.get("name").and_then(|n| n.as_str()).unwrap_or("");
                            let pqt = ch
                                .get("type")
                                .and_then(|t| t.get("desugaredQualType").or_else(|| t.get("qualType")))
                                .and_then(|s| s.as_str())
                                .unwrap_or("int64_t");
                            tparams.push(format!(
                                "{} {}",
                                sanitize_taut_param(pname, pi),
                                map_clang_qual_type(pqt)
                            ));
                        }
                    }
                }
                if node.get("variadic").and_then(|b| b.as_bool()) == Some(true) {
                    tparams.push("...".into());
                }
                let ret_part = if taut_ret == "CVoid" {
                    String::new()
                } else {
                    format!(" {}", taut_ret)
                };
                extern_fns.push(format!("    pub fn {}({}){}", fname, tparams.join(", "), ret_part));
            }
            _ => {}
        }
    }

    // Also harvest integer `#define` constants from the direct target header
    if let Ok(raw_src) = fs::read_to_string(hpath) {
        for line in raw_src.lines() {
            if let Some(rest) = line.trim().strip_prefix("#define ") {
                let parts: Vec<&str> = rest.split_whitespace().collect();
                if parts.len() >= 2 && !parts[0].contains('(') && !parts[0].starts_with('_') {
                    let raw_val = parts[1]
                        .trim_matches(|c| c == '(' || c == ')')
                        .trim_end_matches(|c| matches!(c, 'u' | 'U' | 'l' | 'L'));
                    let parsed = if let Some(hex) = raw_val.strip_prefix("0x").or_else(|| raw_val.strip_prefix("0X")) {
                        i64::from_str_radix(hex, 16).ok()
                    } else {
                        raw_val.parse::<i64>().ok()
                    };
                    if let Some(v) = parsed {
                        if seen_enums.insert(parts[0].to_string()) {
                            consts.push(format!("pub const {} Int = {}", parts[0], v));
                        }
                    }
                }
            }
        }
    }

    let mut rendered = format!(
        "// Auto-generated by `taut bindgen` (Clang AST JSON) from `{}`\n\n",
        hpath
    );
    for c in &consts {
        rendered.push_str(c);
        rendered.push('\n');
    }
    if !consts.is_empty() {
        rendered.push('\n');
    }
    for r in &records {
        rendered.push_str(r);
        rendered.push('\n');
    }
    if !extern_fns.is_empty() {
        if let Some(lib) = link_lib {
            rendered.push_str(&format!("@ffi.link(\"{}\")\n", lib));
        }
        rendered.push_str("extern \"C\" {\n");
        for ef in &extern_fns {
            rendered.push_str(ef);
            rendered.push('\n');
        }
        rendered.push_str("}\n");
    }
    Ok((rendered, records.len(), extern_fns.len(), consts.len()))
}

/// Industrial Clang AST JSON C `.h` header importer (`taut bindgen <header.h> [-o <out.taut>] [-I <dir>] [-D <MACRO>] [--lib <name>]`):
/// translates C structs/enums/constants/prototypes into `@ffi.repr(C)` Taut records & `extern "C"` blocks!
pub(crate) fn cmd_bindgen(args: &[String]) -> ExitCode {
    if args.is_empty() {
        eprintln!("usage: taut bindgen <header.h> [-o <out.taut>] [-I <dir>] [-D <MACRO>] [--lib <name>] [--sysroot <dir>] [--no-clang]");
        return ExitCode::from(2);
    }
    let mut header_path: Option<String> = None;
    let mut out_path: Option<String> = None;
    let mut include_dirs: Vec<String> = Vec::new();
    let mut defines: Vec<String> = Vec::new();
    let mut link_lib: Option<String> = None;
    let mut sysroot: Option<String> = None;
    let mut no_clang = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-o" if i + 1 < args.len() => {
                out_path = Some(args[i + 1].clone());
                i += 2;
            }
            "-I" if i + 1 < args.len() => {
                include_dirs.push(args[i + 1].clone());
                i += 2;
            }
            "-D" if i + 1 < args.len() => {
                defines.push(args[i + 1].clone());
                i += 2;
            }
            "--lib" if i + 1 < args.len() => {
                link_lib = Some(args[i + 1].clone());
                i += 2;
            }
            "--sysroot" if i + 1 < args.len() => {
                sysroot = Some(args[i + 1].clone());
                i += 2;
            }
            "--no-clang" => {
                no_clang = true;
                i += 1;
            }
            s if s.starts_with("-I") && s.len() > 2 => {
                include_dirs.push(s[2..].to_string());
                i += 1;
            }
            s if s.starts_with("-D") && s.len() > 2 => {
                defines.push(s[2..].to_string());
                i += 1;
            }
            s if !s.starts_with('-') && header_path.is_none() => {
                header_path = Some(s.to_string());
                i += 1;
            }
            _ => i += 1,
        }
    }
    let Some(hpath) = header_path else {
        eprintln!("usage: taut bindgen <header.h> [-o <out.taut>] [-I <dir>] [-D <MACRO>] [--lib <name>]");
        return ExitCode::from(2);
    };

    if !no_clang {
        if let Ok((rendered, nrec, nfn, nconst)) = try_bindgen_via_clang_ast(
            &hpath,
            &include_dirs,
            &defines,
            link_lib.as_deref(),
            sysroot.as_deref(),
        ) {
            if nrec + nfn + nconst > 0 {
                if let Some(op) = out_path {
                    if let Err(e) = fs::write(&op, &rendered) {
                        eprintln!("error: failed to write `{}`: {}", op, e);
                        return ExitCode::from(1);
                    }
                    println!(
                        "Generated Taut C bindings via Clang AST ({} record(s), {} fn(s), {} const(s)) -> `{}`",
                        nrec, nfn, nconst, op
                    );
                } else {
                    print!("{}", rendered);
                }
                return ExitCode::SUCCESS;
            }
        }
    }

    let Ok(src) = fs::read_to_string(&hpath) else {
        eprintln!("error: failed to read C header `{}`", hpath);
        return ExitCode::from(1);
    };

    let mut out = format!("// Auto-generated by `taut bindgen` from `{}`\n\n", hpath);
    let mut extern_fns: Vec<String> = Vec::new();
    let lines: Vec<&str> = src.lines().collect();
    let mut li = 0usize;
    while li < lines.len() {
        let trimmed = lines[li].trim();
        if trimmed.is_empty() || trimmed.starts_with("//") || trimmed.starts_with("/*") {
            li += 1;
            continue;
        }
        // Parse integer `#define NAME 123` / `#define NAME 0x10` constants
        if let Some(rest) = trimmed.strip_prefix("#define ") {
            let parts: Vec<&str> = rest.split_whitespace().collect();
            if parts.len() >= 2 && !parts[0].contains('(') {
                let cname = parts[0];
                let raw_val = parts[1].trim_matches(|c| c == '(' || c == ')').trim_end_matches(|c| c == 'u' || c == 'U' || c == 'l' || c == 'L');
                let parsed = if let Some(hex) = raw_val.strip_prefix("0x").or_else(|| raw_val.strip_prefix("0X")) {
                    i64::from_str_radix(hex, 16).ok()
                } else {
                    raw_val.parse::<i64>().ok()
                };
                if let Some(v) = parsed {
                    out.push_str(&format!("pub const {} Int = {}\n", cname, v));
                }
            }
            li += 1;
            continue;
        }
        if trimmed.starts_with('#') {
            li += 1;
            continue;
        }
        // Parse `typedef struct { ... } Name;` or `struct Name { ... };`
        if (trimmed.starts_with("typedef struct") || trimmed.starts_with("struct ")) && trimmed.contains('{') {
            let mut fields = Vec::new();
            let mut sname = trimmed
                .strip_prefix("struct ")
                .and_then(|r| r.split('{').next())
                .map(|s| s.trim().to_string())
                .unwrap_or_default();
            li += 1;
            while li < lines.len() {
                let fl = lines[li].trim();
                if fl.starts_with('}') {
                    let after = fl.trim_start_matches('}').trim().trim_end_matches(';').trim();
                    if !after.is_empty() {
                        sname = after.to_string();
                    }
                    break;
                }
                let fl_no_comment = fl.split("/*").next().unwrap_or(fl).split("//").next().unwrap_or(fl).trim();
                if let Some(decl) = fl_no_comment.strip_suffix(';') {
                    let parts: Vec<&str> = decl.split_whitespace().collect();
                    if parts.len() >= 2 && !decl.contains('(') {
                        let raw_name = *parts.last().unwrap();
                        let ptr_stars = raw_name.chars().take_while(|&c| c == '*').count();
                        let fname = raw_name.trim_start_matches('*');
                        let mut cty = parts[..parts.len() - 1].join(" ");
                        for _ in 0..ptr_stars {
                            cty.push('*');
                        }
                        fields.push((fname.to_string(), map_c_type_to_taut(&cty)));
                    }
                }
                li += 1;
            }
            if !sname.is_empty() {
                out.push_str("@ffi.repr(C)\npub record ");
                out.push_str(&sname);
                out.push_str(" {\n");
                for (fnm, fty) in &fields {
                    out.push_str(&format!("    {} {}\n", fnm, fty));
                }
                out.push_str("}\n\n");
            }
            li += 1;
            continue;
        }
        // Parse function prototype: `ret_type fn_name(params...);`
        if trimmed.ends_with(';') && trimmed.contains('(') && trimmed.contains(')') && !trimmed.starts_with("typedef") {
            let no_semi = trimmed.trim_end_matches(';').trim();
            if let Some(lp) = no_semi.find('(') {
                if let Some(rp) = no_semi.rfind(')') {
                    let head = no_semi[..lp].trim().trim_start_matches("extern ").trim();
                    let params_str = no_semi[lp + 1..rp].trim();
                    let hparts: Vec<&str> = head.split_whitespace().collect();
                    if hparts.len() >= 2 {
                        let raw_fn = *hparts.last().unwrap();
                        let ptr_stars = raw_fn.chars().take_while(|&c| c == '*').count();
                        let fname = raw_fn.trim_start_matches('*');
                        let mut rty = hparts[..hparts.len() - 1].join(" ");
                        for _ in 0..ptr_stars {
                            rty.push('*');
                        }
                        let taut_ret = map_c_type_to_taut(&rty);
                        let mut tparams = Vec::new();
                        if !params_str.is_empty() && params_str != "void" {
                            for (pi, pseg) in params_str.split(',').enumerate() {
                                let pseg = pseg.trim();
                                if pseg == "..." {
                                    tparams.push("...".to_string());
                                    continue;
                                }
                                let pparts: Vec<&str> = pseg.split_whitespace().collect();
                                if pparts.len() >= 2 {
                                    let rpn = *pparts.last().unwrap();
                                    let ps = rpn.chars().take_while(|&c| c == '*').count();
                                    let pn = rpn.trim_start_matches('*');
                                    let mut pty = pparts[..pparts.len() - 1].join(" ");
                                    for _ in 0..ps {
                                        pty.push('*');
                                    }
                                    tparams.push(format!("{} {}", pn, map_c_type_to_taut(&pty)));
                                } else {
                                    tparams.push(format!("arg{} {}", pi, map_c_type_to_taut(pseg)));
                                }
                            }
                        }
                        let ret_part = if taut_ret == "CVoid" {
                            String::new()
                        } else {
                            format!(" {}", taut_ret)
                        };
                        extern_fns.push(format!("    pub fn {}({}){}", fname, tparams.join(", "), ret_part));
                    }
                }
            }
        }
        li += 1;
    }
    if !extern_fns.is_empty() {
        out.push_str("extern \"C\" {\n");
        for ef in &extern_fns {
            out.push_str(ef);
            out.push('\n');
        }
        out.push_str("}\n");
    }
    if let Some(op) = out_path {
        if let Err(e) = fs::write(&op, &out) {
            eprintln!("error: failed to write `{}`: {}", op, e);
            return ExitCode::from(1);
        }
        println!("Generated Taut C bindings ({} fn(s)) -> `{}`", extern_fns.len(), op);
    } else {
        print!("{}", out);
    }
    ExitCode::SUCCESS
}

