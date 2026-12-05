//! General-Purpose Taut -> Standalone Binary WebAssembly (`.wasm` 1.0 MVP) Compiler.
//! Zero external toolchain dependencies: directly compiles Taut `pub fn`s (scalar & refined
//! `Int`/`Float`/`Bool`, locals, arithmetic, bitwise, `if/else`, `while`, `break`/`continue`,
//! `return`, direct & recursive calls) into valid LEB128 `.wasm` binaries runnable in V8/Node/browsers.

use crate::lower_interfaces::prepare_program_for_codegen_with;
use std::collections::BTreeMap;
use taut_syntax::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WasmTy {
    I64,
    F32,
    F64,
}

impl WasmTy {
    fn byte(self) -> u8 {
        match self {
            WasmTy::I64 => 0x7E,
            WasmTy::F64 => 0x7C,
            WasmTy::F32 => 0x7D,
        }
    }
}

// Single-instruction scalar conversions in the MVP instruction set.
fn conversion(from: WasmTy, to: WasmTy) -> Option<u8> {
    use WasmTy::*;
    match (from, to) {
        (F64, F32) => Some(0xB6),
        (F32, F64) => Some(0xBB),
        (I64, F32) => Some(0xB4),
        (I64, F64) => Some(0xB9),
        (F32, I64) => Some(0xAE),
        (F64, I64) => Some(0xB0),
        _ => None,
    }
}

struct FnSigWasm {
    idx: u32,
    params: Vec<WasmTy>,
    ret: Option<WasmTy>,
}

/// Compiles all scalar/numeric concrete functions in `program` into a standalone `.wasm` binary.
pub fn compile_program_to_wasm(program: &Program) -> Result<Vec<u8>, String> {
    let prepared = prepare_program_for_codegen_with(
        program,
        crate::gpu_shader::inline_embedded_gpu_shaders,
    )?;
    let mut alias_bases: BTreeMap<String, TypeExpr> = BTreeMap::new();
    for item in &prepared.program.items {
        if let Item::TypeAlias(ta) = item {
            alias_bases.insert(ta.name.clone(), ta.base.clone());
        }
    }

    let mut fns: Vec<&FnDecl> = Vec::new();
    for item in &prepared.program.items {
        if let Item::Fn(f) = item {
            if !f.is_ghost && !f.is_evolution_lens_fn() && !f.is_async && !f.is_test && f.type_params.is_empty() {
                fns.push(f);
            }
        }
    }
    if fns.is_empty() {
        return Err("no compilable functions found for wasm32 target".into());
    }

    let mut sigs: BTreeMap<String, FnSigWasm> = BTreeMap::new();
    let mut ordered_sigs: Vec<(Vec<WasmTy>, Option<WasmTy>)> = Vec::new();
    for (idx, f) in fns.iter().enumerate() {
        let params: Vec<WasmTy> = f
            .params
            .iter()
            .map(|p| ty_to_wasm(&p.ty, &alias_bases))
            .collect();
        let ret = f.ret_ty.as_ref().map(|t| ty_to_wasm(t, &alias_bases));
        sigs.insert(
            f.name.clone(),
            FnSigWasm {
                idx: idx as u32,
                params: params.clone(),
                ret,
            },
        );
        ordered_sigs.push((params, ret));
    }

    let mut wasm = Vec::new();
    // Magic `\0asm` + Version 1
    wasm.extend_from_slice(&[0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00]);

    // Section 1: Type Section (1 signature entry per function)
    let mut type_sec = Vec::new();
    push_uleb(&mut type_sec, ordered_sigs.len() as u32);
    for (ps, rt) in &ordered_sigs {
        type_sec.push(0x60);
        push_uleb(&mut type_sec, ps.len() as u32);
        for p in ps {
            type_sec.push(p.byte());
        }
        if let Some(r) = rt {
            type_sec.push(0x01);
            type_sec.push(r.byte());
        } else {
            type_sec.push(0x00);
        }
    }
    emit_section(&mut wasm, 1, &type_sec);

    // Section 3: Function Section
    let mut func_sec = Vec::new();
    push_uleb(&mut func_sec, fns.len() as u32);
    for i in 0..fns.len() {
        push_uleb(&mut func_sec, i as u32);
    }
    emit_section(&mut wasm, 3, &func_sec);

    // Section 5: Memory Section (1 page = 64 KiB)
    let mut mem_sec = Vec::new();
    push_uleb(&mut mem_sec, 1);
    mem_sec.push(0x00);
    push_uleb(&mut mem_sec, 1);
    emit_section(&mut wasm, 5, &mem_sec);

    // Section 7: Export Section (memory + all `pub fn`s + `main`)
    let mut exports: Vec<(String, u8, u32)> = vec![("memory".into(), 0x02, 0)];
    for (idx, f) in fns.iter().enumerate() {
        if f.is_pub || f.name == "main" {
            exports.push((f.name.clone(), 0x00, idx as u32));
        }
    }
    let mut exp_sec = Vec::new();
    push_uleb(&mut exp_sec, exports.len() as u32);
    for (name, kind, idx) in &exports {
        push_uleb(&mut exp_sec, name.len() as u32);
        exp_sec.extend_from_slice(name.as_bytes());
        exp_sec.push(*kind);
        push_uleb(&mut exp_sec, *idx);
    }
    emit_section(&mut wasm, 7, &exp_sec);

    // Section 10: Code Section
    let mut code_sec = Vec::new();
    push_uleb(&mut code_sec, fns.len() as u32);
    for f in &fns {
        let body = compile_wasm_fn(f, &sigs, &alias_bases)?;
        push_uleb(&mut code_sec, body.len() as u32);
        code_sec.extend_from_slice(&body);
    }
    emit_section(&mut wasm, 10, &code_sec);

    Ok(wasm)
}

fn resolve_alias_base<'a>(ty: &'a TypeExpr, aliases: &'a BTreeMap<String, TypeExpr>) -> &'a TypeExpr {
    let mut cur = ty;
    for _ in 0..16 {
        if let TypeExpr::Named { name, .. } = cur {
            if let Some(next) = aliases.get(name) {
                cur = next;
                continue;
            }
        }
        break;
    }
    cur
}

fn ty_to_wasm(ty: &TypeExpr, aliases: &BTreeMap<String, TypeExpr>) -> WasmTy {
    match resolve_alias_base(ty, aliases) {
        TypeExpr::Named { name, .. } if name == "Float32" => WasmTy::F32,
        TypeExpr::Named { name, .. } if matches!(name.as_str(), "Float" | "Float64") => {
            WasmTy::F64
        }
        _ => WasmTy::I64,
    }
}

struct WasmFnEmitter<'a> {
    sigs: &'a BTreeMap<String, FnSigWasm>,
    return_ty: Option<WasmTy>,
    aliases: &'a BTreeMap<String, TypeExpr>,
    locals: BTreeMap<String, (u32, WasmTy)>,
    extra_locals: Vec<WasmTy>,
    next_local: u32,
    code: Vec<u8>,
    /// Depth stack for `while` loops: `(break_depth, continue_depth)` relative to current nesting
    nesting: u32,
    loop_depths: Vec<(u32, u32)>,
}

impl<'a> WasmFnEmitter<'a> {
    fn emit_as(&mut self, value: &Expr, ty: WasmTy) -> Result<(), String> {
        let actual = self.emit_expr(value)?;
        self.code.extend(conversion(actual, ty));
        Ok(())
    }

    fn alloc_temp(&mut self, ty: WasmTy) -> u32 {
        let idx = self.next_local;
        self.next_local += 1;
        self.extra_locals.push(ty);
        idx
    }

    fn alloc_local(&mut self, name: &str, ty: WasmTy) -> u32 {
        let idx = self.alloc_temp(ty);
        self.locals.insert(name.to_string(), (idx, ty));
        idx
    }

    fn emit_block(&mut self, blk: &Block, want_val: bool) -> Result<WasmTy, String> {
        let saved_locals = self.locals.clone();
        let res = (|| -> Result<WasmTy, String> {
            for s in &blk.stmts {
                self.emit_stmt(s)?;
            }
            if let Some(t) = &blk.tail {
                let ty = self.emit_expr(t)?;
                if !want_val {
                    self.code.push(0x1A); // drop
                }
                Ok(ty)
            } else {
                if want_val {
                    self.code.push(0x42); // i64.const 0
                    push_sleb64(&mut self.code, 0);
                }
                Ok(WasmTy::I64)
            }
        })();
        self.locals = saved_locals;
        res
    }

    fn emit_block_branch(&mut self, blk: &Block, want_val: bool) -> Result<Option<WasmTy>, String> {
        let saved_locals = self.locals.clone();
        let res = (|| -> Result<Option<WasmTy>, String> {
            for s in &blk.stmts {
                self.emit_stmt(s)?;
            }
            if let Some(t) = &blk.tail {
                let maybe_ty = self.emit_expr_opt(t)?;
                match maybe_ty {
                    Some(ty) => {
                        if !want_val {
                            self.code.push(0x1A); // drop
                        }
                        Ok(Some(ty))
                    }
                    None => Ok(None), // tail expression itself diverged (`unreachable` / `return` in all branches)
                }
            } else {
                let diverges = matches!(
                    blk.stmts.last(),
                    Some(Stmt::Return { .. } | Stmt::Break { .. } | Stmt::Continue { .. })
                );
                if diverges {
                    // Stack is already polymorphic after unconditional control transfer
                    Ok(None)
                } else {
                    if want_val {
                        self.code.push(0x42); // i64.const 0
                        push_sleb64(&mut self.code, 0);
                    }
                    Ok(Some(WasmTy::I64))
                }
            }
        })();
        self.locals = saved_locals;
        res
    }

    fn emit_expr_opt(&mut self, expr: &Expr) -> Result<Option<WasmTy>, String> {
        match &expr.kind {
            ExprKind::If {
                cond,
                then_block,
                else_branch,
            } => {
                let _ = self.emit_expr(cond)?;
                self.code.extend_from_slice(&[0x42, 0x00, 0x52]); // i64.const 0; i64.ne -> i32
                let has_else = else_branch.is_some();
                let if_ty_pos = self.code.len() + 1;
                if has_else {
                    self.code.extend_from_slice(&[0x04, WasmTy::I64.byte()]); // placeholder, patched after branches!
                } else {
                    self.code.extend_from_slice(&[0x04, 0x40]); // if (void)
                }
                self.nesting += 1;
                let t_ty = self.emit_block_branch(then_block, has_else)?;
                let mut both_diverge = false;
                let final_ty = if let Some(eb) = else_branch {
                    let then_end = self.code.len();
                    self.code.push(0x05); // else
                    let e_ty = match &eb.kind {
                        ExprKind::Block(b) | ExprKind::Unsafe(b) => self.emit_block_branch(b, true)?,
                        _ => self.emit_expr_opt(eb)?,
                    };
                    match (t_ty, e_ty) {
                        (Some(a), Some(b)) if a == b => {
                            self.code[if_ty_pos] = a.byte();
                            Some(a)
                        }
                        (Some(WasmTy::F32), Some(WasmTy::F64)) | (Some(WasmTy::F64), Some(WasmTy::F32)) => {
                            // Keep the wider branch intact. The consumer can narrow the joined result.
                            if t_ty == Some(WasmTy::F32) { self.code.insert(then_end, 0xBB); }
                            if e_ty == Some(WasmTy::F32) { self.code.push(0xBB); }
                            self.code[if_ty_pos] = WasmTy::F64.byte();
                            Some(WasmTy::F64)
                        }
                        (Some(a), None) => {
                            self.code[if_ty_pos] = a.byte();
                            Some(a)
                        }
                        (None, Some(b)) => {
                            self.code[if_ty_pos] = b.byte();
                            Some(b)
                        }
                        (None, None) => {
                            // Both branches terminate control flow (`return`/`break`/`continue`):
                            // emit `if (void) ... else ... end; unreachable` so the post-if stack is
                            // polymorphic and valid in ANY expected context (f64, i64, or void)!
                            self.code[if_ty_pos] = 0x40;
                            both_diverge = true;
                            None
                        }
                        (Some(a), Some(b)) => {
                            return Err(format!(
                                "wasm32 if/else branch type mismatch: {:?} vs {:?}",
                                a, b
                            ));
                        }
                    }
                } else {
                    Some(WasmTy::I64)
                };
                self.nesting -= 1;
                self.code.push(0x0B); // end
                if both_diverge {
                    self.code.push(0x00); // unreachable -> polymorphic Wasm stack
                } else if !has_else {
                    self.code.push(0x42);
                    push_sleb64(&mut self.code, 0);
                }
                Ok(final_ty)
            }
            ExprKind::Block(b) | ExprKind::Unsafe(b) => self.emit_block_branch(b, true),
            _ => Ok(Some(self.emit_expr(expr)?)),
        }
    }

    fn emit_stmt(&mut self, stmt: &Stmt) -> Result<(), String> {
        match stmt {
            Stmt::Let { name, ty, value, .. } => {
                let vty = self.emit_expr(value)?;
                let target_ty = ty
                    .as_ref()
                    .map(|t| ty_to_wasm(t, self.aliases))
                    .unwrap_or(vty);
                if name == "_" {
                    self.code.push(0x1A); // drop
                } else {
                    self.code.extend(conversion(vty, target_ty));
                    let idx = self.alloc_local(name, target_ty);
                    self.code.push(0x21); // local.set
                    push_uleb(&mut self.code, idx);
                }
            }
            Stmt::Assign { target, op, value, .. } => {
                let ExprKind::Ident(vname) = &target.kind else {
                    return Err("wasm32 backend supports scalar local assignment".into());
                };
                let Some(&(idx, vty)) = self.locals.get(vname) else {
                    return Err(format!("unknown local `{}` in wasm32 assign", vname));
                };
                if *op == AssignOp::Set {
                    self.emit_as(value, vty)?;
                } else {
                    self.code.push(0x20); // local.get
                    push_uleb(&mut self.code, idx);
                    self.emit_as(value, vty)?;
                    match (vty, op) {
                        (WasmTy::I64, AssignOp::AddSet) => self.code.push(0x7C), // i64.add
                        (WasmTy::I64, AssignOp::SubSet) => self.code.push(0x7D), // i64.sub
                        (WasmTy::I64, AssignOp::MulSet) => self.code.push(0x7E), // i64.mul
                        (WasmTy::I64, AssignOp::DivSet) => self.code.push(0x7F), // i64.div_s
                        (WasmTy::I64, AssignOp::BitAndSet) => self.code.push(0x83), // i64.and
                        (WasmTy::I64, AssignOp::BitOrSet) => self.code.push(0x84), // i64.or
                        (WasmTy::I64, AssignOp::BitXorSet) => self.code.push(0x85), // i64.xor
                        (WasmTy::I64, AssignOp::ShlSet) => self.code.push(0x86), // i64.shl
                        (WasmTy::I64, AssignOp::ShrSet) => self.code.push(0x88), // i64.shr_u
                        (WasmTy::F32, AssignOp::AddSet) => self.code.push(0x92),
                        (WasmTy::F32, AssignOp::SubSet) => self.code.push(0x93),
                        (WasmTy::F32, AssignOp::MulSet) => self.code.push(0x94),
                        (WasmTy::F32, AssignOp::DivSet) => self.code.push(0x95),
                        (WasmTy::F64, AssignOp::AddSet) => self.code.push(0xA0), // f64.add
                        (WasmTy::F64, AssignOp::SubSet) => self.code.push(0xA1), // f64.sub
                        (WasmTy::F64, AssignOp::MulSet) => self.code.push(0xA2), // f64.mul
                        (WasmTy::F64, AssignOp::DivSet) => self.code.push(0xA3), // f64.div
                        _ => return Err(format!("unsupported assign op {:?} in wasm32", op)),
                    }
                }
                self.code.push(0x21); // local.set
                push_uleb(&mut self.code, idx);
            }
            Stmt::Return { value, .. } => {
                if let Some(v) = value {
                    let ty = self.return_ty.ok_or("value returned from a void wasm32 function")?;
                    self.emit_as(v, ty)?;
                }
                self.code.push(0x0F); // return
            }
            Stmt::While { cond, body, .. } => {
                // block $break (void)
                //   loop $cont (void)
                //     <cond> -> i32; i32.eqz; br_if $break (depth 1)
                //     <body>
                //     br $cont (depth 0)
                //   end
                // end
                self.code.extend_from_slice(&[0x02, 0x40]); // block void
                self.code.extend_from_slice(&[0x03, 0x40]); // loop void
                let break_nest = self.nesting + 1;
                let cont_nest = self.nesting + 2;
                self.nesting += 2;
                self.loop_depths.push((break_nest, cont_nest));

                let _ = self.emit_expr(cond)?;
                self.code.push(0x50); // i64.eqz (cond == 0 => exit loop)
                self.code.push(0x0D); // br_if 1 ($break)
                push_uleb(&mut self.code, 1);

                let _ = self.emit_block(body, false)?;
                self.code.push(0x0C); // br 0 ($cont)
                push_uleb(&mut self.code, 0);

                self.loop_depths.pop();
                self.nesting -= 2;
                self.code.push(0x0B); // end loop
                self.code.push(0x0B); // end block
            }
            Stmt::Break { .. } => {
                if let Some(&(break_nest, _)) = self.loop_depths.last() {
                    let rel = self.nesting - break_nest;
                    self.code.push(0x0C); // br
                    push_uleb(&mut self.code, rel);
                }
            }
            Stmt::Continue { .. } => {
                if let Some(&(_, cont_nest)) = self.loop_depths.last() {
                    let rel = self.nesting - cont_nest;
                    self.code.push(0x0C); // br
                    push_uleb(&mut self.code, rel);
                }
            }
            Stmt::Assert { cond, .. } => {
                let _ = self.emit_expr(cond)?;
                self.code.push(0x50); // i64.eqz
                self.code.extend_from_slice(&[0x04, 0x40, 0x00, 0x0B]); // if (void) unreachable end
            }
            Stmt::Expr { expr, .. } => {
                let _ = self.emit_expr(expr)?;
                self.code.push(0x1A); // drop
            }
            Stmt::Ghost { .. } => {}
            Stmt::Defer { .. }
            | Stmt::LetTuple { .. }
            | Stmt::For { .. }
            | Stmt::Mutate { .. }
            | Stmt::Phase { .. } => {
                return Err("unsupported executable statement in the standalone Wasm MVP backend".into());
            }
        }
        Ok(())
    }

    fn emit_expr(&mut self, expr: &Expr) -> Result<WasmTy, String> {
        match &expr.kind {
            ExprKind::Int(n) => {
                self.code.push(0x42); // i64.const
                push_sleb64(&mut self.code, *n);
                Ok(WasmTy::I64)
            }
            ExprKind::Float(x) => {
                self.code.push(0x44); // f64.const
                self.code.extend_from_slice(&x.to_le_bytes());
                Ok(WasmTy::F64)
            }
            ExprKind::Bool(b) => {
                self.code.push(0x42); // i64.const 0/1
                push_sleb64(&mut self.code, if *b { 1 } else { 0 });
                Ok(WasmTy::I64)
            }
            ExprKind::Ident(s) => {
                let Some(&(idx, ty)) = self.locals.get(s) else {
                    return Err(format!("unknown identifier `{}` in wasm32 backend", s));
                };
                self.code.push(0x20); // local.get
                push_uleb(&mut self.code, idx);
                Ok(ty)
            }
            ExprKind::Unary { op, expr: inner } => {
                let ty = self.emit_expr(inner)?;
                match (ty, op) {
                    (WasmTy::I64, UnOp::Neg) => {
                        let tmp = self.alloc_temp(WasmTy::I64);
                        self.code.push(0x21);
                        push_uleb(&mut self.code, tmp);
                        self.code.push(0x42);
                        push_sleb64(&mut self.code, 0);
                        self.code.push(0x20);
                        push_uleb(&mut self.code, tmp);
                        self.code.push(0x7D); // i64.sub
                        Ok(WasmTy::I64)
                    }
                    (WasmTy::F32, UnOp::Neg) => {
                        self.code.push(0x8C); // f32.neg
                        Ok(WasmTy::F32)
                    }
                    (WasmTy::F64, UnOp::Neg) => {
                        self.code.push(0x9A); // f64.neg
                        Ok(WasmTy::F64)
                    }
                    (WasmTy::I64, UnOp::Not) => {
                        self.code.push(0x50); // i64.eqz -> i32
                        self.code.push(0xAD); // i64.extend_i32_u
                        Ok(WasmTy::I64)
                    }
                    (WasmTy::I64, UnOp::BitNot) => {
                        self.code.push(0x42);
                        push_sleb64(&mut self.code, -1);
                        self.code.push(0x85); // i64.xor
                        Ok(WasmTy::I64)
                    }
                    _ => Err(format!("unsupported unary op {:?} in wasm32", op)),
                }
            }
            ExprKind::Binary { op, left, right } => {
                // True short-circuit boolean control flow for `&&` and `||`: RHS is NOT evaluated when LHS decides result!
                if matches!(op, BinOp::And | BinOp::Or) {
                    let lt = self.emit_expr(left)?;
                    if lt != WasmTy::I64 {
                        return Err(format!("logical {:?} requires Bool/I64 operand in wasm32", op));
                    }
                    self.code.extend_from_slice(&[0x42, 0x00, 0x52]); // i64.const 0; i64.ne -> i32
                    self.code.extend_from_slice(&[0x04, WasmTy::I64.byte()]); // if (result i64)
                    self.nesting += 1;
                    if *op == BinOp::And {
                        let rt = self.emit_expr(right)?;
                        if rt != WasmTy::I64 {
                            return Err("logical && RHS must be Bool/I64 in wasm32".into());
                        }
                        self.code.extend_from_slice(&[0x42, 0x00, 0x52, 0xAD]); // normalize to 0/1
                        self.code.push(0x05); // else
                        self.code.extend_from_slice(&[0x42, 0x00]); // i64.const 0
                    } else {
                        self.code.extend_from_slice(&[0x42, 0x01]); // i64.const 1
                        self.code.push(0x05); // else
                        let rt = self.emit_expr(right)?;
                        if rt != WasmTy::I64 {
                            return Err("logical || RHS must be Bool/I64 in wasm32".into());
                        }
                        self.code.extend_from_slice(&[0x42, 0x00, 0x52, 0xAD]); // normalize to 0/1
                    }
                    self.nesting -= 1;
                    self.code.push(0x0B); // end
                    return Ok(WasmTy::I64);
                }
                let lt = self.emit_expr(left)?;
                let left_end = self.code.len();
                let rt = self.emit_expr(right)?;
                let op_ty = if lt == WasmTy::F32 || rt == WasmTy::F32 {
                    // Native codegen evaluates mixed Float32 operations in Float32.
                    if let Some(insn) = conversion(lt, WasmTy::F32) {
                        self.code.insert(left_end, insn);
                    }
                    self.code.extend(conversion(rt, WasmTy::F32));
                    WasmTy::F32
                } else { lt };
                match (op_ty, op) {
                    (WasmTy::I64, BinOp::Add) => { self.code.push(0x7C); Ok(WasmTy::I64) }
                    (WasmTy::I64, BinOp::Sub) => { self.code.push(0x7D); Ok(WasmTy::I64) }
                    (WasmTy::I64, BinOp::Mul) => { self.code.push(0x7E); Ok(WasmTy::I64) }
                    (WasmTy::I64, BinOp::Div) => { self.code.push(0x7F); Ok(WasmTy::I64) }
                    (WasmTy::I64, BinOp::Mod) => { self.code.push(0x81); Ok(WasmTy::I64) }
                    (WasmTy::I64, BinOp::BitAnd) => { self.code.push(0x83); Ok(WasmTy::I64) }
                    (WasmTy::I64, BinOp::BitOr) => { self.code.push(0x84); Ok(WasmTy::I64) }
                    (WasmTy::I64, BinOp::BitXor) => { self.code.push(0x85); Ok(WasmTy::I64) }
                    (WasmTy::I64, BinOp::Shl) => { self.code.push(0x86); Ok(WasmTy::I64) }
                    (WasmTy::I64, BinOp::Shr) => { self.code.push(0x88); Ok(WasmTy::I64) }
                    (WasmTy::I64, BinOp::Eq) => { self.code.extend_from_slice(&[0x51, 0xAD]); Ok(WasmTy::I64) }
                    (WasmTy::I64, BinOp::Ne) => { self.code.extend_from_slice(&[0x52, 0xAD]); Ok(WasmTy::I64) }
                    (WasmTy::I64, BinOp::Lt) => { self.code.extend_from_slice(&[0x53, 0xAD]); Ok(WasmTy::I64) }
                    (WasmTy::I64, BinOp::Gt) => { self.code.extend_from_slice(&[0x55, 0xAD]); Ok(WasmTy::I64) }
                    (WasmTy::I64, BinOp::Le) => { self.code.extend_from_slice(&[0x57, 0xAD]); Ok(WasmTy::I64) }
                    (WasmTy::I64, BinOp::Ge) => { self.code.extend_from_slice(&[0x59, 0xAD]); Ok(WasmTy::I64) }
                    (WasmTy::F32, BinOp::Add) => { self.code.push(0x92); Ok(WasmTy::F32) }
                    (WasmTy::F32, BinOp::Sub) => { self.code.push(0x93); Ok(WasmTy::F32) }
                    (WasmTy::F32, BinOp::Mul) => { self.code.push(0x94); Ok(WasmTy::F32) }
                    (WasmTy::F32, BinOp::Div) => { self.code.push(0x95); Ok(WasmTy::F32) }
                    (WasmTy::F32, BinOp::Eq) => { self.code.extend_from_slice(&[0x5B, 0xAD]); Ok(WasmTy::I64) }
                    (WasmTy::F32, BinOp::Ne) => { self.code.extend_from_slice(&[0x5C, 0xAD]); Ok(WasmTy::I64) }
                    (WasmTy::F32, BinOp::Lt) => { self.code.extend_from_slice(&[0x5D, 0xAD]); Ok(WasmTy::I64) }
                    (WasmTy::F32, BinOp::Gt) => { self.code.extend_from_slice(&[0x5E, 0xAD]); Ok(WasmTy::I64) }
                    (WasmTy::F32, BinOp::Le) => { self.code.extend_from_slice(&[0x5F, 0xAD]); Ok(WasmTy::I64) }
                    (WasmTy::F32, BinOp::Ge) => { self.code.extend_from_slice(&[0x60, 0xAD]); Ok(WasmTy::I64) }
                    (WasmTy::F64, BinOp::Add) => { self.code.push(0xA0); Ok(WasmTy::F64) }
                    (WasmTy::F64, BinOp::Sub) => { self.code.push(0xA1); Ok(WasmTy::F64) }
                    (WasmTy::F64, BinOp::Mul) => { self.code.push(0xA2); Ok(WasmTy::F64) }
                    (WasmTy::F64, BinOp::Div) => { self.code.push(0xA3); Ok(WasmTy::F64) }
                    (WasmTy::F64, BinOp::Eq) => { self.code.extend_from_slice(&[0x61, 0xAD]); Ok(WasmTy::I64) }
                    (WasmTy::F64, BinOp::Ne) => { self.code.extend_from_slice(&[0x62, 0xAD]); Ok(WasmTy::I64) }
                    (WasmTy::F64, BinOp::Lt) => { self.code.extend_from_slice(&[0x63, 0xAD]); Ok(WasmTy::I64) }
                    (WasmTy::F64, BinOp::Gt) => { self.code.extend_from_slice(&[0x64, 0xAD]); Ok(WasmTy::I64) }
                    (WasmTy::F64, BinOp::Le) => { self.code.extend_from_slice(&[0x65, 0xAD]); Ok(WasmTy::I64) }
                    (WasmTy::F64, BinOp::Ge) => { self.code.extend_from_slice(&[0x66, 0xAD]); Ok(WasmTy::I64) }
                    _ => Err(format!("unsupported binary op {:?} in wasm32", op)),
                }
            }
            ExprKind::Cast { expr: inner, ty } | ExprKind::TryCast { expr: inner, ty } => {
                let src = self.emit_expr(inner)?;
                let dst = ty_to_wasm(ty, self.aliases);
                self.code.extend(conversion(src, dst));
                Ok(dst)
            }
            ExprKind::If { .. } | ExprKind::Block(_) | ExprKind::Unsafe(_) => {
                Ok(self.emit_expr_opt(expr)?.unwrap_or(WasmTy::I64))
            }
            ExprKind::Call { callee, args } => {
                let ExprKind::Ident(fname) = &callee.kind else {
                    return Err("indirect calls not yet supported in general wasm32 MVP".into());
                };
                let Some(sig) = self.sigs.get(fname) else {
                    return Err(format!("unknown wasm32 function `{}`", fname));
                };
                if sig.params.len() != args.len() {
                    return Err(format!("wrong argument count for wasm32 function `{fname}`"));
                }
                for (arg, ty) in args.iter().zip(&sig.params) {
                    self.emit_as(&arg.value, *ty)?;
                }
                self.code.push(0x10); // call
                push_uleb(&mut self.code, sig.idx);
                if let Some(rt) = sig.ret {
                    Ok(rt)
                } else {
                    self.code.push(0x42);
                    push_sleb64(&mut self.code, 0);
                    Ok(WasmTy::I64)
                }
            }
            _ => Err(format!("unsupported expr in general wasm32 MVP: {:?}", expr.kind)),
        }
    }
}

fn compile_wasm_fn(
    f: &FnDecl,
    sigs: &BTreeMap<String, FnSigWasm>,
    aliases: &BTreeMap<String, TypeExpr>,
) -> Result<Vec<u8>, String> {
    let mut locals = BTreeMap::new();
    for (i, p) in f.params.iter().enumerate() {
        locals.insert(p.name.clone(), (i as u32, ty_to_wasm(&p.ty, aliases)));
    }
    let return_ty = f.ret_ty.as_ref().map(|ty| ty_to_wasm(ty, aliases));
    let mut emitter = WasmFnEmitter {
        sigs,
        return_ty,
        aliases,
        locals,
        extra_locals: Vec::new(),
        next_local: f.params.len() as u32,
        code: Vec::new(),
        nesting: 0,
        loop_depths: Vec::new(),
    };
    let want_ret = f.ret_ty.is_some();
    if let (Some(from), Some(to)) = (emitter.emit_block_branch(&f.body, want_ret)?, return_ty) {
        emitter.code.extend(conversion(from, to));
    }
    emitter.code.push(0x0B); // end function

    let mut body = Vec::new();
    if emitter.extra_locals.is_empty() {
        push_uleb(&mut body, 0);
    } else {
        push_uleb(&mut body, emitter.extra_locals.len() as u32);
        for lt in &emitter.extra_locals {
            push_uleb(&mut body, 1);
            body.push(lt.byte());
        }
    }
    body.extend_from_slice(&emitter.code);
    Ok(body)
}

fn emit_section(out: &mut Vec<u8>, id: u8, payload: &[u8]) {
    out.push(id);
    push_uleb(out, payload.len() as u32);
    out.extend_from_slice(payload);
}

fn push_uleb(out: &mut Vec<u8>, mut v: u32) {
    loop {
        let mut b = (v & 0x7F) as u8;
        v >>= 7;
        if v != 0 {
            b |= 0x80;
        }
        out.push(b);
        if v == 0 {
            break;
        }
    }
}

fn push_sleb64(out: &mut Vec<u8>, mut v: i64) {
    loop {
        let b = (v & 0x7F) as u8;
        v >>= 7;
        let done = (v == 0 && (b & 0x40) == 0) || (v == -1 && (b & 0x40) != 0);
        out.push(if done { b } else { b | 0x80 });
        if done {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;

    #[test]
    fn general_wasm32_compiles_and_executes_fib_while_and_refinements_in_v8() {
        let prog = taut_syntax::parse(r#"
pub type Range[LO Int, HI Int] = Int where self >= LO && self <= HI

pub pure fn fib(n Int) Int {
    if n <= 1 { n } else { fib(n - 1) + fib(n - 2) }
}

pub pure fn sum_to(n Int) Int {
    var i = 1
    var acc = 0
    while i <= n {
        acc += i
        i += 1
    }
    acc
}

pub pure fn widen_val(x Range[3, 5]) Range[2, 6] {
    refine_cast[Range[2, 6]](x)
}
"#)
        .unwrap();
        let rep = taut_verify::check_program(&prog);
        assert!(rep.ok, "verify failed: {:?}", rep.diagnostics);

        let bytes = compile_program_to_wasm(&prog).expect("general wasm32 compile");
        assert!(bytes.starts_with(b"\0asm"));

        let tmp = std::env::temp_dir().join(format!("taut_gen_wasm_{}.wasm", std::process::id()));
        std::fs::write(&tmp, &bytes).unwrap();
        let js = format!(
            "const fs=require('fs');const buf=fs.readFileSync({:?});WebAssembly.instantiate(buf).then(({{instance}})=>{{const e=instance.exports;const r=[Number(e.fib(10n)),Number(e.sum_to(100n)),Number(e.widen_val(4n))];console.log(JSON.stringify(r));if(r[0]!==55||r[1]!==5050||r[2]!==4)process.exit(1);}});",
            tmp.to_str().unwrap()
        );
        let out = Command::new("node").args(["-e", &js]).output().unwrap();
        let _ = std::fs::remove_file(&tmp);
        assert!(
            out.status.success(),
            "Node V8 execution of general wasm32 failed: stdout={} stderr={}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    fn general_wasm32_short_circuit_block_scoping_and_float_if_in_v8() {
        let prog = taut_syntax::parse(r#"
pub fn test_short_circuit_and() Int {
    var x = 0
    let _ = false && { x = 1; true }
    x
}

pub fn test_short_circuit_or() Int {
    var x = 0
    let _ = true || { x = 1; false }
    x
}

pub fn test_short_circuit_rhs_runs_when_needed() Int {
    var x = 0
    let _ = true && { x = 7; true }
    let _ = false || { x += 3; true }
    x
}

pub fn test_block_shadowing() Int {
    let x = 1
    var y = 10
    if true {
        let x = 2
        y = x + 20
    }
    x * 100 + y
}

pub fn choose_float(b Bool) Float {
    if b { 1.5 } else { 2.5 }
}

pub fn choose_nested_float(k Int) Float {
    if k < 0 { -1.25 } else if k == 0 { 0.5 } else { 3.75 }
}

pub fn choose_both_return_float(b Bool) Float {
    if b { return 1.5 } else { return 2.5 }
}

pub fn choose_nested_return_float(k Int) Float {
    if k < 0 { return -4.5 } else if k == 0 { return 0.25 } else { return 9.75 }
}
"#)
        .unwrap();
        let rep = taut_verify::check_program(&prog);
        assert!(rep.ok, "verify failed: {:?}", rep.diagnostics);

        let bytes = compile_program_to_wasm(&prog).expect("general wasm32 compile");
        let tmp = std::env::temp_dir().join(format!(
            "taut_gen_wasm_fixes_{}.wasm",
            std::process::id()
        ));
        std::fs::write(&tmp, &bytes).unwrap();
        let js = format!(
            "const fs=require('fs');const buf=fs.readFileSync({:?});WebAssembly.instantiate(buf).then(({{instance}})=>{{const e=instance.exports;const r=[Number(e.test_short_circuit_and()),Number(e.test_short_circuit_or()),Number(e.test_short_circuit_rhs_runs_when_needed()),Number(e.test_block_shadowing()),e.choose_float(1n),e.choose_float(0n),e.choose_nested_float(-1n),e.choose_nested_float(0n),e.choose_nested_float(5n),e.choose_both_return_float(1n),e.choose_both_return_float(0n),e.choose_nested_return_float(-1n),e.choose_nested_return_float(0n),e.choose_nested_return_float(7n)];console.log(JSON.stringify(r));if(r[0]!==0||r[1]!==0||r[2]!==10||r[3]!==122||r[4]!==1.5||r[5]!==2.5||r[6]!==-1.25||r[7]!==0.5||r[8]!==3.75||r[9]!==1.5||r[10]!==2.5||r[11]!==-4.5||r[12]!==0.25||r[13]!==9.75)process.exit(1);}});",
            tmp.to_str().unwrap()
        );
        let out = Command::new("node").args(["-e", &js]).output().unwrap();
        let _ = std::fs::remove_file(&tmp);
        assert!(
            out.status.success(),
            "Node V8 execution of wasm32 fixes failed: stdout={} stderr={}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }
}
