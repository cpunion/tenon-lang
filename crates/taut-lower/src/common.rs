use std::collections::{BTreeMap, BTreeSet};
use taut_syntax::*;

/// Minimal Taut Core Byte, OS/Network & Systems Syscall Table.
/// Shared between Cranelift JIT (`lib.rs`) and LLVM 22 AOT (`llvm_aot.rs`).
pub struct CoreSyscallSpec {
    pub taut_name: &'static str,
    pub c_symbol: &'static str,
    pub arity: usize,
    pub returns_rc: bool,
    #[allow(dead_code)]
    pub returns_text: bool,
    #[allow(dead_code)]
    pub returns_float: bool,
    pub ret_ty: &'static str,
}

pub fn is_consuming_cow_builtin(name: &str) -> bool {
    matches!(
        name,
        "bytes_set"
            | "bytes_push"
            | "bytes_write_u16_le"
            | "bytes_write_u16_be"
            | "bytes_write_u32_le"
            | "bytes_write_u32_be"
            | "bytes_write_u64_le"
            | "bytes_write_u64_be"
            | "simd_u8x16_set_lane"
    )
}

/// Returns `true` iff evaluating `expr` cannot mutate `var` and cannot exit early
/// via control flow (`return`/`break`/`continue`/`?`/`await`/`defer`/`unsafe`).
///
/// Consuming in-place optimizations (`x = push(x, arg)` / `b.xs = push(b.xs, arg)`)
/// either transfer ownership of `x` without an extra `rc_inc` or read `b.xs` after
/// evaluating `arg`. Because Taut enforces pure value semantics and the Law of
/// Exclusivity for `inout` parameters (with no mutable globals or mutable closure
/// captures), `expr` cannot mutate `var` if:
/// 1. It contains no `unsafe`, comptime/macro, or control-flow exit constructs; AND
/// 2. Either it never mentions `var`, OR it is strictly read-only (no calls, assignments,
///    `mutate` blocks, loops, or closures).
pub fn expr_safe_for_consuming_in_place(expr: &Expr, var: &str) -> bool {
    if expr_has_unsafe_or_control_exit(expr) {
        return false;
    }
    !expr_mentions_ident(expr, var) || expr_is_pure_read_only(expr)
}

fn block_has_unsafe_or_control_exit(blk: &Block) -> bool {
    blk.stmts.iter().any(stmt_has_unsafe_or_control_exit)
        || blk
            .tail
            .as_ref()
            .is_some_and(|e| expr_has_unsafe_or_control_exit(e))
}

fn stmt_has_unsafe_or_control_exit(stmt: &Stmt) -> bool {
    match stmt {
        Stmt::Let { value, .. }
        | Stmt::LetTuple { value, .. }
        | Stmt::Expr { expr: value, .. }
        | Stmt::Assert { cond: value, .. } => expr_has_unsafe_or_control_exit(value),
        Stmt::Assign { target, value, .. } => {
            expr_has_unsafe_or_control_exit(target) || expr_has_unsafe_or_control_exit(value)
        }
        Stmt::Mutate { body, .. } | Stmt::Phase { body, .. } => block_has_unsafe_or_control_exit(body),
        Stmt::Return { .. }
        | Stmt::Break { .. }
        | Stmt::Continue { .. }
        | Stmt::Defer { .. } => true,
        Stmt::While {
            cond,
            invariants,
            decreases,
            body,
            ..
        } => {
            expr_has_unsafe_or_control_exit(cond)
                || invariants.iter().any(expr_has_unsafe_or_control_exit)
                || decreases
                    .as_ref()
                    .is_some_and(expr_has_unsafe_or_control_exit)
                || block_has_unsafe_or_control_exit(body)
        }
        Stmt::For { iter, body, .. } => {
            expr_has_unsafe_or_control_exit(iter) || block_has_unsafe_or_control_exit(body)
        }
        Stmt::Ghost { .. } => false,
    }
}

fn expr_has_unsafe_or_control_exit(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::Int(_)
        | ExprKind::Float(_)
        | ExprKind::Bool(_)
        | ExprKind::Str(_)
        | ExprKind::Ident(_)
        | ExprKind::UnitValue { .. } => false,
        ExprKind::Binary { left, right, .. }
        | ExprKind::Range {
            start: left,
            end: right,
        }
        | ExprKind::Index {
            target: left,
            index: right,
        } => expr_has_unsafe_or_control_exit(left) || expr_has_unsafe_or_control_exit(right),
        ExprKind::Unary { expr: e, .. }
        | ExprKind::GenericInst { expr: e, .. }
        | ExprKind::Field { target: e, .. }
        | ExprKind::TupleIndex { target: e, .. }
        | ExprKind::ArrayRepeat { value: e, .. }
        | ExprKind::Cast { expr: e, .. }
        | ExprKind::TryCast { expr: e, .. }
        | ExprKind::Old(e) => expr_has_unsafe_or_control_exit(e),
        ExprKind::Call { callee, args } => {
            expr_has_unsafe_or_control_exit(callee)
                || args
                    .iter()
                    .any(|a| expr_has_unsafe_or_control_exit(&a.value))
        }
        ExprKind::Tuple(es) | ExprKind::List(es) => {
            es.iter().any(expr_has_unsafe_or_control_exit)
        }
        ExprKind::RecordLit { fields, .. } => {
            fields.iter().any(|(_, e)| expr_has_unsafe_or_control_exit(e))
        }
        ExprKind::If {
            cond,
            then_block,
            else_branch,
        } => {
            expr_has_unsafe_or_control_exit(cond)
                || block_has_unsafe_or_control_exit(then_block)
                || else_branch
                    .as_deref()
                    .is_some_and(expr_has_unsafe_or_control_exit)
        }
        ExprKind::Match { scrutinee, arms } => {
            expr_has_unsafe_or_control_exit(scrutinee)
                || arms.iter().any(|arm| {
                    arm.guard
                        .as_ref()
                        .is_some_and(expr_has_unsafe_or_control_exit)
                        || expr_has_unsafe_or_control_exit(&arm.body)
                })
        }
        ExprKind::Block(blk) => block_has_unsafe_or_control_exit(blk),
        // Constructing a lambda value does not execute its body immediately.
        ExprKind::Lambda { .. } => false,
        ExprKind::Try(_)
        | ExprKind::Await(_)
        | ExprKind::Unsafe(_)
        | ExprKind::Comptime(_)
        | ExprKind::ComptimeIf { .. }
        | ExprKind::ComptimeFor { .. }
        | ExprKind::MacroCall { .. } => true,
        ExprKind::Quantifier { lo, hi, body, .. } => {
            expr_has_unsafe_or_control_exit(lo)
                || expr_has_unsafe_or_control_exit(hi)
                || expr_has_unsafe_or_control_exit(body)
        }
        ExprKind::QuoteExpr(_) | ExprKind::QuoteItems(_) => true,
    }
}

fn block_mentions_ident(blk: &Block, var: &str) -> bool {
    blk.stmts.iter().any(|s| stmt_mentions_ident(s, var))
        || blk
            .tail
            .as_ref()
            .is_some_and(|e| expr_mentions_ident(e, var))
}

fn stmt_mentions_ident(stmt: &Stmt, var: &str) -> bool {
    match stmt {
        Stmt::Let { value, .. }
        | Stmt::LetTuple { value, .. }
        | Stmt::Expr { expr: value, .. }
        | Stmt::Assert { cond: value, .. } => expr_mentions_ident(value, var),
        Stmt::Assign { target, value, .. } => {
            expr_mentions_ident(target, var) || expr_mentions_ident(value, var)
        }
        Stmt::Return { value, .. } => value
            .as_ref()
            .is_some_and(|e| expr_mentions_ident(e, var)),
        Stmt::Mutate { target, body, .. } | Stmt::Phase { target, body, .. } => {
            target == var || block_mentions_ident(body, var)
        }
        Stmt::While {
            cond,
            invariants,
            decreases,
            body,
            ..
        } => {
            expr_mentions_ident(cond, var)
                || invariants.iter().any(|e| expr_mentions_ident(e, var))
                || decreases
                    .as_ref()
                    .is_some_and(|e| expr_mentions_ident(e, var))
                || block_mentions_ident(body, var)
        }
        Stmt::For { iter, body, .. } => {
            expr_mentions_ident(iter, var) || block_mentions_ident(body, var)
        }
        Stmt::Defer { body, .. } => block_mentions_ident(body, var),
        Stmt::Break { .. } | Stmt::Continue { .. } | Stmt::Ghost { .. } => false,
    }
}

fn expr_mentions_ident(expr: &Expr, var: &str) -> bool {
    match &expr.kind {
        ExprKind::Int(_)
        | ExprKind::Float(_)
        | ExprKind::Bool(_)
        | ExprKind::Str(_)
        | ExprKind::UnitValue { .. } => false,
        ExprKind::Ident(s) => s == var,
        ExprKind::Binary { left, right, .. }
        | ExprKind::Range {
            start: left,
            end: right,
        }
        | ExprKind::Index {
            target: left,
            index: right,
        } => expr_mentions_ident(left, var) || expr_mentions_ident(right, var),
        ExprKind::Unary { expr: e, .. }
        | ExprKind::GenericInst { expr: e, .. }
        | ExprKind::Field { target: e, .. }
        | ExprKind::TupleIndex { target: e, .. }
        | ExprKind::ArrayRepeat { value: e, .. }
        | ExprKind::Cast { expr: e, .. }
        | ExprKind::TryCast { expr: e, .. }
        | ExprKind::Try(e)
        | ExprKind::Await(e)
        | ExprKind::Old(e) => expr_mentions_ident(e, var),
        ExprKind::Call { callee, args } => {
            expr_mentions_ident(callee, var)
                || args.iter().any(|a| expr_mentions_ident(&a.value, var))
        }
        ExprKind::Lambda { body, .. } => expr_mentions_ident(body, var),
        ExprKind::RecordLit { fields, .. } => {
            fields.iter().any(|(_, e)| expr_mentions_ident(e, var))
        }
        ExprKind::Tuple(es) | ExprKind::List(es) => {
            es.iter().any(|e| expr_mentions_ident(e, var))
        }
        ExprKind::If {
            cond,
            then_block,
            else_branch,
        } => {
            expr_mentions_ident(cond, var)
                || block_mentions_ident(then_block, var)
                || else_branch
                    .as_deref()
                    .is_some_and(|e| expr_mentions_ident(e, var))
        }
        ExprKind::Match { scrutinee, arms } => {
            expr_mentions_ident(scrutinee, var)
                || arms.iter().any(|arm| {
                    arm.guard
                        .as_ref()
                        .is_some_and(|g| expr_mentions_ident(g, var))
                        || expr_mentions_ident(&arm.body, var)
                })
        }
        ExprKind::Block(blk) => block_mentions_ident(blk, var),
        ExprKind::Unsafe(_)
        | ExprKind::Comptime(_)
        | ExprKind::ComptimeIf { .. }
        | ExprKind::ComptimeFor { .. }
        | ExprKind::MacroCall { .. } => true,
        ExprKind::Quantifier { lo, hi, body, .. } => {
            expr_mentions_ident(lo, var)
                || expr_mentions_ident(hi, var)
                || expr_mentions_ident(body, var)
        }
        ExprKind::QuoteExpr(_) | ExprKind::QuoteItems(_) => false,
    }
}

fn block_is_pure_read_only(blk: &Block) -> bool {
    blk.stmts.iter().all(stmt_is_pure_read_only)
        && blk.tail.as_ref().is_none_or(|e| expr_is_pure_read_only(e))
}

fn stmt_is_pure_read_only(stmt: &Stmt) -> bool {
    match stmt {
        Stmt::Let { value, .. }
        | Stmt::LetTuple { value, .. }
        | Stmt::Expr { expr: value, .. }
        | Stmt::Assert { cond: value, .. } => expr_is_pure_read_only(value),
        Stmt::Ghost { .. } => true,
        Stmt::Assign { .. }
        | Stmt::Return { .. }
        | Stmt::Mutate { .. }
        | Stmt::Phase { .. }
        | Stmt::While { .. }
        | Stmt::For { .. }
        | Stmt::Break { .. }
        | Stmt::Continue { .. }
        | Stmt::Defer { .. } => false,
    }
}

fn expr_is_pure_read_only(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::Int(_)
        | ExprKind::Float(_)
        | ExprKind::Bool(_)
        | ExprKind::Str(_)
        | ExprKind::Ident(_)
        | ExprKind::UnitValue { .. } => true,
        ExprKind::Binary { left, right, .. }
        | ExprKind::Range {
            start: left,
            end: right,
        }
        | ExprKind::Index {
            target: left,
            index: right,
        } => expr_is_pure_read_only(left) && expr_is_pure_read_only(right),
        ExprKind::Unary { expr: e, .. }
        | ExprKind::GenericInst { expr: e, .. }
        | ExprKind::Field { target: e, .. }
        | ExprKind::TupleIndex { target: e, .. }
        | ExprKind::ArrayRepeat { value: e, .. }
        | ExprKind::Cast { expr: e, .. }
        | ExprKind::TryCast { expr: e, .. }
        | ExprKind::Old(e) => expr_is_pure_read_only(e),
        ExprKind::RecordLit { fields, .. } => {
            fields.iter().all(|(_, e)| expr_is_pure_read_only(e))
        }
        ExprKind::Tuple(es) | ExprKind::List(es) => es.iter().all(expr_is_pure_read_only),
        ExprKind::If {
            cond,
            then_block,
            else_branch,
        } => {
            expr_is_pure_read_only(cond)
                && block_is_pure_read_only(then_block)
                && else_branch.as_deref().is_none_or(expr_is_pure_read_only)
        }
        ExprKind::Match { scrutinee, arms } => {
            expr_is_pure_read_only(scrutinee)
                && arms.iter().all(|arm| {
                    arm.guard.as_ref().is_none_or(expr_is_pure_read_only)
                        && expr_is_pure_read_only(&arm.body)
                })
        }
        ExprKind::Block(blk) => block_is_pure_read_only(blk),
        ExprKind::Quantifier { lo, hi, body, .. } => {
            expr_is_pure_read_only(lo)
                && expr_is_pure_read_only(hi)
                && expr_is_pure_read_only(body)
        }
        ExprKind::Call { .. }
        | ExprKind::Lambda { .. }
        | ExprKind::Try(_)
        | ExprKind::Await(_)
        | ExprKind::Unsafe(_)
        | ExprKind::Comptime(_)
        | ExprKind::ComptimeIf { .. }
        | ExprKind::ComptimeFor { .. }
        | ExprKind::MacroCall { .. }
        | ExprKind::QuoteExpr(_)
        | ExprKind::QuoteItems(_) => false,
    }
}

pub const CORE_SYSCALLS: &[CoreSyscallSpec] = &[
    // 1. Core byte / text primitives (4)
    CoreSyscallSpec { taut_name: "byte_at", c_symbol: "taut_byte_at", arity: 2, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "str_slice", c_symbol: "taut_str_slice", arity: 3, returns_rc: true, returns_text: true, returns_float: false, ret_ty: "Text" },
    CoreSyscallSpec { taut_name: "byte_to_text", c_symbol: "taut_byte_to_text", arity: 1, returns_rc: true, returns_text: true, returns_float: false, ret_ty: "Text" },
    CoreSyscallSpec { taut_name: "str_concat", c_symbol: "taut_str_concat", arity: 2, returns_rc: true, returns_text: true, returns_float: false, ret_ty: "Text" },
    // 1b. O(n) Byte buffer primitives (4)
    CoreSyscallSpec { taut_name: "buf_new", c_symbol: "taut_buf_new", arity: 0, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "buf_push_str", c_symbol: "taut_buf_push_str", arity: 2, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "buf_push_slice", c_symbol: "taut_buf_push_slice", arity: 4, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "buf_push_byte", c_symbol: "taut_buf_push_byte", arity: 2, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "buf_finish", c_symbol: "taut_buf_finish", arity: 1, returns_rc: true, returns_text: true, returns_float: false, ret_ty: "Text" },
    // 1c. Minimal IEEE-754 Float64 primitives (6)
    CoreSyscallSpec { taut_name: "int_to_float", c_symbol: "taut_int_to_float", arity: 1, returns_rc: false, returns_text: false, returns_float: true, ret_ty: "Float" },
    CoreSyscallSpec { taut_name: "float_to_int", c_symbol: "taut_float_to_int", arity: 1, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "float_to_text", c_symbol: "taut_float_to_text", arity: 1, returns_rc: true, returns_text: true, returns_float: false, ret_ty: "Text" },
    CoreSyscallSpec { taut_name: "parse_float", c_symbol: "taut_parse_float", arity: 1, returns_rc: false, returns_text: false, returns_float: true, ret_ty: "Float" },
    CoreSyscallSpec { taut_name: "float_is_nan", c_symbol: "taut_float_is_nan", arity: 1, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Bool" },
    CoreSyscallSpec { taut_name: "is_finite", c_symbol: "taut_float_is_finite", arity: 1, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Bool" },
    CoreSyscallSpec { taut_name: "float_bits", c_symbol: "taut_float_bits", arity: 1, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    // 2. Minimal OS / I/O / FS / Process syscalls (10)
    CoreSyscallSpec { taut_name: "sys_write_stdout", c_symbol: "taut_sys_write_stdout", arity: 1, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "sys_write_stderr", c_symbol: "taut_sys_write_stderr", arity: 1, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "sys_read_line", c_symbol: "taut_sys_read_line", arity: 0, returns_rc: true, returns_text: true, returns_float: false, ret_ty: "Text" },
    CoreSyscallSpec { taut_name: "sys_is_eof", c_symbol: "taut_sys_is_eof", arity: 0, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Bool" },
    CoreSyscallSpec { taut_name: "sys_env", c_symbol: "taut_sys_env", arity: 1, returns_rc: true, returns_text: true, returns_float: false, ret_ty: "Text" },
    CoreSyscallSpec { taut_name: "sys_set_env", c_symbol: "taut_sys_set_env", arity: 2, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Bool" },
    CoreSyscallSpec { taut_name: "sys_cwd", c_symbol: "taut_sys_cwd", arity: 0, returns_rc: true, returns_text: true, returns_float: false, ret_ty: "Text" },
    CoreSyscallSpec { taut_name: "sys_read_file", c_symbol: "taut_sys_read_file", arity: 1, returns_rc: true, returns_text: true, returns_float: false, ret_ty: "Text" },
    CoreSyscallSpec { taut_name: "sys_file_ok", c_symbol: "taut_sys_file_ok", arity: 0, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Bool" },
    CoreSyscallSpec { taut_name: "sys_write_file", c_symbol: "taut_sys_write_file", arity: 2, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Bool" },
    CoreSyscallSpec { taut_name: "sys_exec", c_symbol: "taut_sys_exec", arity: 1, returns_rc: true, returns_text: true, returns_float: false, ret_ty: "Text" },
    CoreSyscallSpec { taut_name: "sys_exec_args", c_symbol: "taut_sys_exec_args", arity: 2, returns_rc: true, returns_text: true, returns_float: false, ret_ty: "Text" },
    CoreSyscallSpec { taut_name: "sys_exec_stderr", c_symbol: "taut_sys_exec_stderr", arity: 0, returns_rc: true, returns_text: true, returns_float: false, ret_ty: "Text" },
    CoreSyscallSpec { taut_name: "sys_exec_exit_code", c_symbol: "taut_sys_exec_exit_code", arity: 0, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "sys_fs_open", c_symbol: "taut_sys_fs_open", arity: 2, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "sys_fs_read_bytes", c_symbol: "taut_sys_fs_read_bytes", arity: 2, returns_rc: true, returns_text: false, returns_float: false, ret_ty: "Bytes" },
    CoreSyscallSpec { taut_name: "sys_fs_write_bytes", c_symbol: "taut_sys_fs_write_bytes", arity: 2, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "sys_fs_seek", c_symbol: "taut_sys_fs_seek", arity: 3, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "sys_fs_flush", c_symbol: "taut_sys_fs_flush", arity: 1, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Bool" },
    CoreSyscallSpec { taut_name: "sys_fs_close", c_symbol: "taut_sys_fs_close", arity: 1, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Bool" },
    CoreSyscallSpec { taut_name: "sys_fs_read_file_bytes", c_symbol: "taut_sys_fs_read_file_bytes", arity: 1, returns_rc: true, returns_text: false, returns_float: false, ret_ty: "Bytes" },
    CoreSyscallSpec { taut_name: "sys_fs_write_file_bytes", c_symbol: "taut_sys_fs_write_file_bytes", arity: 2, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Bool" },
    CoreSyscallSpec { taut_name: "sys_fs_exists", c_symbol: "taut_sys_fs_exists", arity: 1, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Bool" },
    CoreSyscallSpec { taut_name: "sys_fs_is_dir", c_symbol: "taut_sys_fs_is_dir", arity: 1, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Bool" },
    CoreSyscallSpec { taut_name: "sys_fs_is_file", c_symbol: "taut_sys_fs_is_file", arity: 1, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Bool" },
    CoreSyscallSpec { taut_name: "sys_fs_file_size", c_symbol: "taut_sys_fs_file_size", arity: 1, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "sys_fs_mtime_ms", c_symbol: "taut_sys_fs_mtime_ms", arity: 1, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "sys_fs_mkdir_all", c_symbol: "taut_sys_fs_mkdir_all", arity: 1, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Bool" },
    CoreSyscallSpec { taut_name: "sys_fs_remove_file", c_symbol: "taut_sys_fs_remove_file", arity: 1, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Bool" },
    CoreSyscallSpec { taut_name: "sys_fs_remove_dir_all", c_symbol: "taut_sys_fs_remove_dir_all", arity: 1, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Bool" },
    CoreSyscallSpec { taut_name: "sys_fs_rename", c_symbol: "taut_sys_fs_rename", arity: 2, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Bool" },
    CoreSyscallSpec { taut_name: "sys_fs_read_dir", c_symbol: "taut_sys_fs_read_dir", arity: 1, returns_rc: true, returns_text: false, returns_float: false, ret_ty: "List[Text]" },
    // 3. Minimal Raw HTTPS line-stream transport syscalls (6)
    CoreSyscallSpec { taut_name: "sys_http_open", c_symbol: "taut_sys_http_open", arity: 4, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "sys_http_sse_open", c_symbol: "taut_sys_http_sse_open", arity: 3, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "sys_http_sse_next_line", c_symbol: "taut_sys_http_sse_next_line", arity: 1, returns_rc: true, returns_text: true, returns_float: false, ret_ty: "Text" },
    CoreSyscallSpec { taut_name: "sys_http_sse_eof", c_symbol: "taut_sys_http_sse_eof", arity: 1, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Bool" },
    CoreSyscallSpec { taut_name: "sys_http_sse_error", c_symbol: "taut_sys_http_sse_error", arity: 1, returns_rc: true, returns_text: true, returns_float: false, ret_ty: "Text" },
    CoreSyscallSpec { taut_name: "sys_http_sse_close", c_symbol: "taut_sys_http_sse_close", arity: 1, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    // 4. S1 Bit intrinsics & Float32 text ops
    CoreSyscallSpec { taut_name: "clz", c_symbol: "taut_clz", arity: 1, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "ctz", c_symbol: "taut_ctz", arity: 1, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "popcnt", c_symbol: "taut_popcnt", arity: 1, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "bswap16", c_symbol: "taut_bswap16", arity: 1, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "UInt16" },
    CoreSyscallSpec { taut_name: "bswap32", c_symbol: "taut_bswap32", arity: 1, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "UInt32" },
    CoreSyscallSpec { taut_name: "bswap64", c_symbol: "taut_bswap64", arity: 1, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "UInt64" },
    CoreSyscallSpec { taut_name: "rotl64", c_symbol: "taut_rotl64", arity: 2, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "UInt64" },
    CoreSyscallSpec { taut_name: "rotr64", c_symbol: "taut_rotr64", arity: 2, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "UInt64" },
    CoreSyscallSpec { taut_name: "f32_to_text", c_symbol: "taut_f32_to_text", arity: 1, returns_rc: true, returns_text: true, returns_float: false, ret_ty: "Text" },
    CoreSyscallSpec { taut_name: "parse_f32", c_symbol: "taut_parse_f32", arity: 1, returns_rc: false, returns_text: false, returns_float: true, ret_ty: "Float32" },
    // 5. S1 Compact Bytes & zero-copy BytesSlice
    CoreSyscallSpec { taut_name: "bytes_new", c_symbol: "taut_bytes_new", arity: 1, returns_rc: true, returns_text: false, returns_float: false, ret_ty: "Bytes" },
    CoreSyscallSpec { taut_name: "bytes_filled", c_symbol: "taut_bytes_filled", arity: 2, returns_rc: true, returns_text: false, returns_float: false, ret_ty: "Bytes" },
    CoreSyscallSpec { taut_name: "bytes_len", c_symbol: "taut_bytes_len", arity: 1, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "bytes_get", c_symbol: "taut_bytes_get", arity: 2, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "UInt8" },
    CoreSyscallSpec { taut_name: "bytes_set", c_symbol: "taut_bytes_set", arity: 3, returns_rc: true, returns_text: false, returns_float: false, ret_ty: "Bytes" },
    CoreSyscallSpec { taut_name: "bytes_push", c_symbol: "taut_bytes_push", arity: 2, returns_rc: true, returns_text: false, returns_float: false, ret_ty: "Bytes" },
    CoreSyscallSpec { taut_name: "bytes_read_u16_le", c_symbol: "taut_bytes_read_u16_le", arity: 2, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "UInt16" },
    CoreSyscallSpec { taut_name: "bytes_read_u16_be", c_symbol: "taut_bytes_read_u16_be", arity: 2, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "UInt16" },
    CoreSyscallSpec { taut_name: "bytes_read_u32_le", c_symbol: "taut_bytes_read_u32_le", arity: 2, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "UInt32" },
    CoreSyscallSpec { taut_name: "bytes_read_u32_be", c_symbol: "taut_bytes_read_u32_be", arity: 2, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "UInt32" },
    CoreSyscallSpec { taut_name: "bytes_read_u64_le", c_symbol: "taut_bytes_read_u64_le", arity: 2, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "UInt64" },
    CoreSyscallSpec { taut_name: "bytes_read_u64_be", c_symbol: "taut_bytes_read_u64_be", arity: 2, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "UInt64" },
    CoreSyscallSpec { taut_name: "bytes_write_u16_le", c_symbol: "taut_bytes_write_u16_le", arity: 3, returns_rc: true, returns_text: false, returns_float: false, ret_ty: "Bytes" },
    CoreSyscallSpec { taut_name: "bytes_write_u16_be", c_symbol: "taut_bytes_write_u16_be", arity: 3, returns_rc: true, returns_text: false, returns_float: false, ret_ty: "Bytes" },
    CoreSyscallSpec { taut_name: "bytes_write_u32_le", c_symbol: "taut_bytes_write_u32_le", arity: 3, returns_rc: true, returns_text: false, returns_float: false, ret_ty: "Bytes" },
    CoreSyscallSpec { taut_name: "bytes_write_u32_be", c_symbol: "taut_bytes_write_u32_be", arity: 3, returns_rc: true, returns_text: false, returns_float: false, ret_ty: "Bytes" },
    CoreSyscallSpec { taut_name: "bytes_write_u64_le", c_symbol: "taut_bytes_write_u64_le", arity: 3, returns_rc: true, returns_text: false, returns_float: false, ret_ty: "Bytes" },
    CoreSyscallSpec { taut_name: "bytes_write_u64_be", c_symbol: "taut_bytes_write_u64_be", arity: 3, returns_rc: true, returns_text: false, returns_float: false, ret_ty: "Bytes" },
    CoreSyscallSpec { taut_name: "bytes_slice", c_symbol: "taut_bytes_slice", arity: 3, returns_rc: true, returns_text: false, returns_float: false, ret_ty: "BytesSlice" },
    CoreSyscallSpec { taut_name: "slice_len", c_symbol: "taut_slice_len", arity: 1, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "slice_get", c_symbol: "taut_slice_get", arity: 2, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "UInt8" },
    CoreSyscallSpec { taut_name: "bytes_to_text", c_symbol: "taut_bytes_to_text", arity: 1, returns_rc: true, returns_text: true, returns_float: false, ret_ty: "Text" },
    CoreSyscallSpec { taut_name: "text_to_bytes", c_symbol: "taut_text_to_bytes", arity: 1, returns_rc: true, returns_text: false, returns_float: false, ret_ty: "Bytes" },
    CoreSyscallSpec { taut_name: "bytes_ptr", c_symbol: "taut_bytes_ptr", arity: 1, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Ptr[UInt8]" },
    CoreSyscallSpec { taut_name: "list_data_ptr", c_symbol: "taut_list_data_ptr", arity: 1, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Ptr[UInt8]" },
    CoreSyscallSpec { taut_name: "gpu_global_id_x", c_symbol: "taut_gpu_gid_x", arity: 0, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "gpu_global_id_y", c_symbol: "taut_gpu_gid_y", arity: 0, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "gpu_global_id_z", c_symbol: "taut_gpu_gid_z", arity: 0, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "gpu_local_id_x", c_symbol: "taut_gpu_lid_x", arity: 0, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "gpu_local_id_y", c_symbol: "taut_gpu_lid_y", arity: 0, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "gpu_local_id_z", c_symbol: "taut_gpu_lid_z", arity: 0, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "gpu_group_id_x", c_symbol: "taut_gpu_wgid_x", arity: 0, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "gpu_group_id_y", c_symbol: "taut_gpu_wgid_y", arity: 0, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "gpu_group_id_z", c_symbol: "taut_gpu_wgid_z", arity: 0, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "gpu_lane_id", c_symbol: "taut_gpu_lane_id", arity: 0, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "gpu_simdgroup_id", c_symbol: "taut_gpu_sg_id", arity: 0, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "gpu_simd_sum", c_symbol: "taut_gpu_simd_sum", arity: 1, returns_rc: false, returns_text: false, returns_float: true, ret_ty: "Float32" },
    CoreSyscallSpec { taut_name: "gpu_simd_max", c_symbol: "taut_gpu_simd_max", arity: 1, returns_rc: false, returns_text: false, returns_float: true, ret_ty: "Float32" },
    CoreSyscallSpec { taut_name: "gpu_u16_bits_to_f32", c_symbol: "taut_gpu_u16_bits_to_f32", arity: 1, returns_rc: false, returns_text: false, returns_float: true, ret_ty: "Float32" },
    CoreSyscallSpec { taut_name: "gpu_u16_bits_to_f16", c_symbol: "taut_gpu_u16_bits_to_f16", arity: 1, returns_rc: false, returns_text: false, returns_float: true, ret_ty: "Float16" },
    CoreSyscallSpec { taut_name: "gpu_u8_to_i8_f32", c_symbol: "taut_gpu_u8_to_i8_f32", arity: 1, returns_rc: false, returns_text: false, returns_float: true, ret_ty: "Float32" },
    CoreSyscallSpec { taut_name: "gpu_fma", c_symbol: "taut_gpu_fma", arity: 3, returns_rc: false, returns_text: false, returns_float: true, ret_ty: "Float32" },
    CoreSyscallSpec { taut_name: "gpu_mma_zero", c_symbol: "taut_gpu_mma_zero", arity: 1, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "gpu_mma_load_a", c_symbol: "taut_gpu_mma_load_a", arity: 5, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "gpu_mma_load_b", c_symbol: "taut_gpu_mma_load_b", arity: 5, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "gpu_mma_load_c", c_symbol: "taut_gpu_mma_load_c", arity: 4, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "gpu_mma_mad", c_symbol: "taut_gpu_mma_mad", arity: 3, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "gpu_mma_store_sh", c_symbol: "taut_gpu_mma_store_sh", arity: 4, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "gpu_barrier", c_symbol: "taut_gpu_barrier", arity: 0, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "gpu_simd_barrier", c_symbol: "taut_gpu_simd_barrier", arity: 0, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "gpu_shared_f32", c_symbol: "taut_gpu_shared_f32", arity: 1, returns_rc: true, returns_text: false, returns_float: false, ret_ty: "List[Float32]" },
    CoreSyscallSpec { taut_name: "gpu_shared_f16", c_symbol: "taut_gpu_shared_f16", arity: 1, returns_rc: true, returns_text: false, returns_float: false, ret_ty: "List[Float16]" },
    CoreSyscallSpec { taut_name: "gpu_exp", c_symbol: "taut_gpu_exp", arity: 1, returns_rc: false, returns_text: false, returns_float: true, ret_ty: "Float32" },
    CoreSyscallSpec { taut_name: "gpu_sqrt", c_symbol: "taut_gpu_sqrt", arity: 1, returns_rc: false, returns_text: false, returns_float: true, ret_ty: "Float32" },
    CoreSyscallSpec { taut_name: "gpu_rsqrt", c_symbol: "taut_gpu_rsqrt", arity: 1, returns_rc: false, returns_text: false, returns_float: true, ret_ty: "Float32" },
    CoreSyscallSpec { taut_name: "gpu_cos", c_symbol: "taut_gpu_cos", arity: 1, returns_rc: false, returns_text: false, returns_float: true, ret_ty: "Float32" },
    CoreSyscallSpec { taut_name: "gpu_sin", c_symbol: "taut_gpu_sin", arity: 1, returns_rc: false, returns_text: false, returns_float: true, ret_ty: "Float32" },
    CoreSyscallSpec { taut_name: "gpu_pow", c_symbol: "taut_gpu_pow", arity: 2, returns_rc: false, returns_text: false, returns_float: true, ret_ty: "Float32" },
    CoreSyscallSpec { taut_name: "gpu_tanh", c_symbol: "taut_gpu_tanh", arity: 1, returns_rc: false, returns_text: false, returns_float: true, ret_ty: "Float32" },
    CoreSyscallSpec { taut_name: "tg_host_unsupported", c_symbol: "taut_tg_host_unsupported", arity: 1, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "text_cstr_ptr", c_symbol: "taut_text_cstr_ptr", arity: 1, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "CStr" },
    CoreSyscallSpec { taut_name: "cstr_to_text", c_symbol: "taut_cstr_to_text", arity: 1, returns_rc: true, returns_text: true, returns_float: false, ret_ty: "Text" },
    // 6. S2 Raw memory ops
    CoreSyscallSpec { taut_name: "raw_alloc", c_symbol: "taut_raw_alloc", arity: 1, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "MutPtr[UInt8]" },
    CoreSyscallSpec { taut_name: "raw_free", c_symbol: "taut_raw_free", arity: 2, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "raw_memcpy", c_symbol: "taut_raw_memcpy", arity: 3, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "MutPtr[UInt8]" },
    CoreSyscallSpec { taut_name: "raw_memset", c_symbol: "taut_raw_memset", arity: 3, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "MutPtr[UInt8]" },
    CoreSyscallSpec { taut_name: "raw_memcmp", c_symbol: "taut_raw_memcmp", arity: 3, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    // 7. S3 Threads, Atomics, Mutex, Channel
    CoreSyscallSpec { taut_name: "thread_spawn", c_symbol: "taut_thread_spawn", arity: 1, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "thread_join", c_symbol: "taut_thread_join", arity: 1, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "thread_sleep_ms", c_symbol: "taut_thread_sleep_ms", arity: 1, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "thread_hw_concurrency", c_symbol: "taut_thread_hw_concurrency", arity: 0, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "task_spawn", c_symbol: "taut_sched_spawn", arity: 1, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "task_join", c_symbol: "taut_sched_join", arity: 1, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "task_yield", c_symbol: "taut_sched_yield", arity: 0, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "sched_workers", c_symbol: "taut_sched_workers", arity: 0, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "sched_preemptions", c_symbol: "taut_sched_preemptions", arity: 0, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "sched_steals", c_symbol: "taut_sched_steals", arity: 0, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "sched_tasks_completed", c_symbol: "taut_sched_tasks_completed", arity: 0, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "atomic_new", c_symbol: "taut_atomic_new", arity: 1, returns_rc: true, returns_text: false, returns_float: false, ret_ty: "AtomicInt" },
    CoreSyscallSpec { taut_name: "atomic_load", c_symbol: "taut_atomic_load", arity: 2, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "atomic_store", c_symbol: "taut_atomic_store", arity: 3, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "atomic_fetch_add", c_symbol: "taut_atomic_fetch_add", arity: 3, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "atomic_fetch_sub", c_symbol: "taut_atomic_fetch_sub", arity: 3, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "atomic_cas", c_symbol: "taut_atomic_cas", arity: 4, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Bool" },
    CoreSyscallSpec { taut_name: "atomic_swap", c_symbol: "taut_atomic_swap", arity: 3, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "mutex_new", c_symbol: "taut_mutex_new", arity: 2, returns_rc: true, returns_text: false, returns_float: false, ret_ty: "Mutex" },
    CoreSyscallSpec { taut_name: "mutex_lock", c_symbol: "taut_mutex_lock", arity: 1, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "mutex_unlock", c_symbol: "taut_mutex_unlock", arity: 1, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "mutex_get", c_symbol: "taut_mutex_get", arity: 1, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Any" },
    CoreSyscallSpec { taut_name: "mutex_set", c_symbol: "taut_mutex_set", arity: 2, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "__cell_new", c_symbol: "taut_cell_new", arity: 2, returns_rc: true, returns_text: false, returns_float: false, ret_ty: "Cell" },
    CoreSyscallSpec { taut_name: "__cell_get", c_symbol: "taut_cell_get", arity: 1, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Any" },
    CoreSyscallSpec { taut_name: "__cell_set", c_symbol: "taut_cell_set", arity: 2, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "chan_new", c_symbol: "taut_chan_new", arity: 1, returns_rc: true, returns_text: false, returns_float: false, ret_ty: "Channel" },
    CoreSyscallSpec { taut_name: "chan_bounded", c_symbol: "taut_chan_bounded", arity: 2, returns_rc: true, returns_text: false, returns_float: false, ret_ty: "Channel" },
    CoreSyscallSpec { taut_name: "chan_send", c_symbol: "taut_chan_send", arity: 2, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Bool" },
    CoreSyscallSpec { taut_name: "chan_try_send", c_symbol: "taut_chan_try_send", arity: 2, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Bool" },
    CoreSyscallSpec { taut_name: "chan_recv", c_symbol: "taut_chan_recv", arity: 1, returns_rc: true, returns_text: false, returns_float: false, ret_ty: "Option" },
    CoreSyscallSpec { taut_name: "chan_try_recv", c_symbol: "taut_chan_try_recv", arity: 1, returns_rc: true, returns_text: false, returns_float: false, ret_ty: "Option" },
    CoreSyscallSpec { taut_name: "chan_close", c_symbol: "taut_chan_close", arity: 1, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "weak_new", c_symbol: "taut_weak_new", arity: 1, returns_rc: true, returns_text: false, returns_float: false, ret_ty: "Weak" },
    CoreSyscallSpec { taut_name: "weak_upgrade", c_symbol: "taut_weak_upgrade", arity: 1, returns_rc: true, returns_text: false, returns_float: false, ret_ty: "Option" },
    CoreSyscallSpec { taut_name: "weak_is_alive", c_symbol: "taut_weak_is_alive", arity: 1, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Bool" },
    // 8. S3 Non-blocking TCP sockets
    CoreSyscallSpec { taut_name: "net_tcp_listen", c_symbol: "taut_net_tcp_listen", arity: 1, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "net_tcp_local_port", c_symbol: "taut_net_tcp_local_port", arity: 1, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "net_tcp_accept", c_symbol: "taut_net_tcp_accept", arity: 1, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "net_tcp_connect", c_symbol: "taut_net_tcp_connect", arity: 1, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "net_set_nonblocking", c_symbol: "taut_net_set_nonblocking", arity: 2, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Bool" },
    CoreSyscallSpec { taut_name: "net_set_nodelay", c_symbol: "taut_net_set_nodelay", arity: 2, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Bool" },
    CoreSyscallSpec { taut_name: "net_last_would_block", c_symbol: "taut_net_last_would_block", arity: 0, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Bool" },
    CoreSyscallSpec { taut_name: "net_read", c_symbol: "taut_net_read", arity: 2, returns_rc: true, returns_text: false, returns_float: false, ret_ty: "Bytes" },
    CoreSyscallSpec { taut_name: "net_read_text", c_symbol: "taut_net_read_text", arity: 2, returns_rc: true, returns_text: true, returns_float: false, ret_ty: "Text" },
    CoreSyscallSpec { taut_name: "net_write", c_symbol: "taut_net_write", arity: 2, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "net_write_text", c_symbol: "taut_net_write_text", arity: 2, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "net_close", c_symbol: "taut_net_close", arity: 1, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "net_udp_bind", c_symbol: "taut_net_udp_bind", arity: 1, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "net_udp_local_port", c_symbol: "taut_net_udp_local_port", arity: 1, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "net_udp_send_to", c_symbol: "taut_net_udp_send_to", arity: 3, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "net_udp_recv_from", c_symbol: "taut_net_udp_recv_from", arity: 2, returns_rc: true, returns_text: false, returns_float: false, ret_ty: "Bytes" },
    CoreSyscallSpec { taut_name: "net_udp_last_peer", c_symbol: "taut_net_udp_last_peer", arity: 0, returns_rc: true, returns_text: true, returns_float: false, ret_ty: "Text" },
    CoreSyscallSpec { taut_name: "net_dns_lookup", c_symbol: "taut_net_dns_lookup", arity: 1, returns_rc: true, returns_text: false, returns_float: false, ret_ty: "List[Text]" },
    CoreSyscallSpec { taut_name: "net_unix_listen", c_symbol: "taut_net_unix_listen", arity: 1, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "net_unix_accept", c_symbol: "taut_net_unix_accept", arity: 1, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "net_unix_connect", c_symbol: "taut_net_unix_connect", arity: 1, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    // 8b. OS Event Reactor (kqueue/epoll) & Monotonic Clock
    CoreSyscallSpec { taut_name: "reactor_new", c_symbol: "taut_reactor_new", arity: 0, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "reactor_add", c_symbol: "taut_reactor_add", arity: 4, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Bool" },
    CoreSyscallSpec { taut_name: "reactor_del", c_symbol: "taut_reactor_del", arity: 2, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Bool" },
    CoreSyscallSpec { taut_name: "reactor_wait", c_symbol: "taut_reactor_wait", arity: 3, returns_rc: true, returns_text: false, returns_float: false, ret_ty: "List[Int]" },
    CoreSyscallSpec { taut_name: "reactor_close", c_symbol: "taut_reactor_close", arity: 1, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "time_now_ms", c_symbol: "taut_time_now_ms", arity: 0, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "time_now_ns", c_symbol: "taut_time_now_ns", arity: 0, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "time_unix_secs", c_symbol: "taut_time_unix_secs", arity: 0, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "time_local_offset_secs", c_symbol: "taut_time_local_offset_secs", arity: 0, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    // 9. S3 SIMD vector operations
    CoreSyscallSpec { taut_name: "simd_f32x4_new", c_symbol: "taut_simd_f32x4_new", arity: 4, returns_rc: true, returns_text: false, returns_float: false, ret_ty: "Float32x4" },
    CoreSyscallSpec { taut_name: "simd_f32x4_splat", c_symbol: "taut_simd_f32x4_splat", arity: 1, returns_rc: true, returns_text: false, returns_float: false, ret_ty: "Float32x4" },
    CoreSyscallSpec { taut_name: "simd_f32x4_lane", c_symbol: "taut_simd_f32x4_lane", arity: 2, returns_rc: false, returns_text: false, returns_float: true, ret_ty: "Float32" },
    CoreSyscallSpec { taut_name: "simd_f32x4_binop", c_symbol: "taut_simd_f32x4_binop", arity: 3, returns_rc: true, returns_text: false, returns_float: false, ret_ty: "Float32x4" },
    CoreSyscallSpec { taut_name: "simd_f32x4_fma", c_symbol: "taut_simd_f32x4_fma", arity: 3, returns_rc: true, returns_text: false, returns_float: false, ret_ty: "Float32x4" },
    CoreSyscallSpec { taut_name: "simd_f32x4_reduce_sum", c_symbol: "taut_simd_f32x4_reduce_sum", arity: 1, returns_rc: false, returns_text: false, returns_float: true, ret_ty: "Float32" },
    CoreSyscallSpec { taut_name: "simd_f32x4_dot", c_symbol: "taut_simd_f32x4_dot", arity: 2, returns_rc: false, returns_text: false, returns_float: true, ret_ty: "Float32" },
    CoreSyscallSpec { taut_name: "simd_f64x4_new", c_symbol: "taut_simd_f64x4_new", arity: 4, returns_rc: true, returns_text: false, returns_float: false, ret_ty: "Float64x4" },
    CoreSyscallSpec { taut_name: "simd_f64x4_splat", c_symbol: "taut_simd_f64x4_splat", arity: 1, returns_rc: true, returns_text: false, returns_float: false, ret_ty: "Float64x4" },
    CoreSyscallSpec { taut_name: "simd_f64x4_lane", c_symbol: "taut_simd_f64x4_lane", arity: 2, returns_rc: false, returns_text: false, returns_float: true, ret_ty: "Float" },
    CoreSyscallSpec { taut_name: "simd_f64x4_binop", c_symbol: "taut_simd_f64x4_binop", arity: 3, returns_rc: true, returns_text: false, returns_float: false, ret_ty: "Float64x4" },
    CoreSyscallSpec { taut_name: "simd_f64x4_fma", c_symbol: "taut_simd_f64x4_fma", arity: 3, returns_rc: true, returns_text: false, returns_float: false, ret_ty: "Float64x4" },
    CoreSyscallSpec { taut_name: "simd_f64x4_reduce_sum", c_symbol: "taut_simd_f64x4_reduce_sum", arity: 1, returns_rc: false, returns_text: false, returns_float: true, ret_ty: "Float" },
    CoreSyscallSpec { taut_name: "simd_f64x4_dot", c_symbol: "taut_simd_f64x4_dot", arity: 2, returns_rc: false, returns_text: false, returns_float: true, ret_ty: "Float" },
    CoreSyscallSpec { taut_name: "simd_i32x4_new", c_symbol: "taut_simd_i32x4_new", arity: 4, returns_rc: true, returns_text: false, returns_float: false, ret_ty: "Int32x4" },
    CoreSyscallSpec { taut_name: "simd_i32x4_splat", c_symbol: "taut_simd_i32x4_splat", arity: 1, returns_rc: true, returns_text: false, returns_float: false, ret_ty: "Int32x4" },
    CoreSyscallSpec { taut_name: "simd_i32x4_lane", c_symbol: "taut_simd_i32x4_lane", arity: 2, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int32" },
    CoreSyscallSpec { taut_name: "simd_i32x4_binop", c_symbol: "taut_simd_i32x4_binop", arity: 3, returns_rc: true, returns_text: false, returns_float: false, ret_ty: "Int32x4" },
    CoreSyscallSpec { taut_name: "simd_i32x4_reduce_sum", c_symbol: "taut_simd_i32x4_reduce_sum", arity: 1, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int32" },
    CoreSyscallSpec { taut_name: "simd_i64x4_new", c_symbol: "taut_simd_i64x4_new", arity: 4, returns_rc: true, returns_text: false, returns_float: false, ret_ty: "Int64x4" },
    CoreSyscallSpec { taut_name: "simd_i64x4_splat", c_symbol: "taut_simd_i64x4_splat", arity: 1, returns_rc: true, returns_text: false, returns_float: false, ret_ty: "Int64x4" },
    CoreSyscallSpec { taut_name: "simd_i64x4_lane", c_symbol: "taut_simd_i64x4_lane", arity: 2, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "simd_i64x4_binop", c_symbol: "taut_simd_i64x4_binop", arity: 3, returns_rc: true, returns_text: false, returns_float: false, ret_ty: "Int64x4" },
    CoreSyscallSpec { taut_name: "simd_i64x4_reduce_sum", c_symbol: "taut_simd_i64x4_reduce_sum", arity: 1, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "simd_u8x16_splat", c_symbol: "taut_simd_u8x16_splat", arity: 1, returns_rc: true, returns_text: false, returns_float: false, ret_ty: "UInt8x16" },
    CoreSyscallSpec { taut_name: "simd_u8x16_lane", c_symbol: "taut_simd_u8x16_lane", arity: 2, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "UInt8" },
    CoreSyscallSpec { taut_name: "simd_u8x16_set_lane", c_symbol: "taut_simd_u8x16_set_lane", arity: 3, returns_rc: true, returns_text: false, returns_float: false, ret_ty: "UInt8x16" },
    CoreSyscallSpec { taut_name: "simd_u8x16_binop", c_symbol: "taut_simd_u8x16_binop", arity: 3, returns_rc: true, returns_text: false, returns_float: false, ret_ty: "UInt8x16" },
    CoreSyscallSpec { taut_name: "simd_u8x16_reduce_sum", c_symbol: "taut_simd_u8x16_reduce_sum", arity: 1, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "simd_bytes_cmpeq_mask16", c_symbol: "taut_simd_bytes_cmpeq_mask16", arity: 3, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "simd_bytes_cmplt_mask16", c_symbol: "taut_simd_bytes_cmplt_mask16", arity: 3, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "simd_bytes_cmpgt_mask16", c_symbol: "taut_simd_bytes_cmpgt_mask16", arity: 3, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "simd_u8x16_load_bytes", c_symbol: "taut_simd_u8x16_load_bytes", arity: 2, returns_rc: true, returns_text: false, returns_float: false, ret_ty: "UInt8x16" },
    CoreSyscallSpec { taut_name: "simd_u8x16_cmpeq_mask", c_symbol: "taut_simd_u8x16_cmpeq_mask", arity: 2, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "simd_u8x16_cmpeq_vec_mask", c_symbol: "taut_simd_u8x16_cmpeq_vec_mask", arity: 2, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "simd_u8x16_cmplt_mask", c_symbol: "taut_simd_u8x16_cmplt_mask", arity: 2, returns_rc: false, returns_text: false, returns_float: false, ret_ty: "Int" },
    CoreSyscallSpec { taut_name: "simd_u8x16_shuffle", c_symbol: "taut_simd_u8x16_shuffle", arity: 2, returns_rc: true, returns_text: false, returns_float: false, ret_ty: "UInt8x16" },
    CoreSyscallSpec { taut_name: "simd_f32x4_load", c_symbol: "taut_simd_f32x4_load", arity: 2, returns_rc: true, returns_text: false, returns_float: false, ret_ty: "Float32x4" },
    CoreSyscallSpec { taut_name: "simd_f64x4_load", c_symbol: "taut_simd_f64x4_load", arity: 2, returns_rc: true, returns_text: false, returns_float: false, ret_ty: "Float64x4" },
    CoreSyscallSpec { taut_name: "simd_f32x4_select", c_symbol: "taut_simd_f32x4_select", arity: 3, returns_rc: true, returns_text: false, returns_float: false, ret_ty: "Float32x4" },
    CoreSyscallSpec { taut_name: "simd_f64x4_select", c_symbol: "taut_simd_f64x4_select", arity: 3, returns_rc: true, returns_text: false, returns_float: false, ret_ty: "Float64x4" },
    CoreSyscallSpec { taut_name: "simd_f32x8_splat", c_symbol: "taut_simd_f32x8_splat", arity: 1, returns_rc: true, returns_text: false, returns_float: false, ret_ty: "Float32x8" },
    CoreSyscallSpec { taut_name: "simd_f32x8_from_halves", c_symbol: "taut_simd_f32x8_from_halves", arity: 2, returns_rc: true, returns_text: false, returns_float: false, ret_ty: "Float32x8" },
    CoreSyscallSpec { taut_name: "simd_f32x8_load", c_symbol: "taut_simd_f32x8_load", arity: 2, returns_rc: true, returns_text: false, returns_float: false, ret_ty: "Float32x8" },
    CoreSyscallSpec { taut_name: "simd_f32x8_lane", c_symbol: "taut_simd_f32x8_lane", arity: 2, returns_rc: false, returns_text: false, returns_float: true, ret_ty: "Float32" },
    CoreSyscallSpec { taut_name: "simd_f32x8_binop", c_symbol: "taut_simd_f32x8_binop", arity: 3, returns_rc: true, returns_text: false, returns_float: false, ret_ty: "Float32x8" },
    CoreSyscallSpec { taut_name: "simd_f32x8_fma", c_symbol: "taut_simd_f32x8_fma", arity: 3, returns_rc: true, returns_text: false, returns_float: false, ret_ty: "Float32x8" },
    CoreSyscallSpec { taut_name: "simd_f32x8_reduce_sum", c_symbol: "taut_simd_f32x8_reduce_sum", arity: 1, returns_rc: false, returns_text: false, returns_float: true, ret_ty: "Float32" },
    CoreSyscallSpec { taut_name: "simd_f32x8_dot", c_symbol: "taut_simd_f32x8_dot", arity: 2, returns_rc: false, returns_text: false, returns_float: true, ret_ty: "Float32" },
    CoreSyscallSpec { taut_name: "simd_f32x8_select", c_symbol: "taut_simd_f32x8_select", arity: 3, returns_rc: true, returns_text: false, returns_float: false, ret_ty: "Float32x8" },
];

pub fn named_ty(name: &str) -> TypeExpr {
    TypeExpr::Named {
        name: name.to_string(),
        version: None,
        args: Vec::new(),
        span: Span::default(),
    }
}

pub fn generic_ty(name: &str, args: Vec<TypeExpr>) -> TypeExpr {
    TypeExpr::Named {
        name: name.to_string(),
        version: None,
        args,
        span: Span::default(),
    }
}

pub fn resolve_alias_ty(ty: &TypeExpr, aliases: &BTreeMap<String, TypeExpr>) -> TypeExpr {
    if let TypeExpr::Named { name, .. } = ty {
        if let Some(base) = aliases.get(name) {
            return resolve_alias_ty(base, aliases);
        }
    }
    ty.clone()
}

pub fn is_rc_type_expr(
    ty: &TypeExpr,
    aliases: &BTreeMap<String, TypeExpr>,
    record_names: &BTreeSet<String>,
    enum_names: &BTreeSet<String>,
) -> bool {
    let resolved = resolve_alias_ty(ty, aliases);
    match resolved {
        TypeExpr::Dyn { .. }
        | TypeExpr::Tuple(_, _)
        | TypeExpr::Fn { .. }
        | TypeExpr::Array { .. } => true,
        TypeExpr::Named { name, .. } => {
            record_names.contains(&name)
                || enum_names.contains(&name)
                || SimdKind::from_name(&name).is_some()
                || matches!(
                    name.as_str(),
                    "Text"
                        | "List"
                        | "Option"
                        | "Result"
                        | "Range"
                        | "Bytes"
                        | "BytesSlice"
                        | "AtomicInt"
                        | "Mutex"
                        | "Cell"
                        | "Channel"
                        | "Weak"
                        | "Future"
                )
        }
    }
}

pub fn is_text_type_expr(ty: &TypeExpr, aliases: &BTreeMap<String, TypeExpr>) -> bool {
    matches!(resolve_alias_ty(ty, aliases), TypeExpr::Named { name, .. } if name == "Text")
}

pub fn is_float_type_expr(ty: &TypeExpr, aliases: &BTreeMap<String, TypeExpr>) -> bool {
    matches!(
        resolve_alias_ty(ty, aliases),
        TypeExpr::Named { name, .. } if matches!(name.as_str(), "Float" | "Float64" | "Float32" | "Float16" | "BFloat16")
    )
}

pub fn is_f32_type_expr(ty: &TypeExpr, aliases: &BTreeMap<String, TypeExpr>) -> bool {
    matches!(resolve_alias_ty(ty, aliases), TypeExpr::Named { name, .. } if name == "Float32")
}

pub fn scalar_kind_of_ty(
    ty: &TypeExpr,
    aliases: &BTreeMap<String, TypeExpr>,
) -> Option<ScalarKind> {
    match resolve_alias_ty(ty, aliases) {
        TypeExpr::Named { name, .. } => ScalarKind::from_name(&name),
        _ => None,
    }
}

/// Rewrites `self.<field>` references inside a `record` `where` clause into bare `<field>`
/// identifiers so synthesized `Record::validate(f0, f1, ...)` constructors in both Cranelift JIT
/// and LLVM AOT accept both `where epoch >= 1` and `where self.epoch >= 1`.
pub fn rewrite_self_fields_to_idents(expr: &Expr, field_names: &BTreeSet<String>) -> Expr {
    let span = expr.span;
    let kind = match &expr.kind {
        ExprKind::Field { target, field } => {
            if let ExprKind::Ident(name) = &target.kind {
                if name == "self" && field_names.contains(field) {
                    return Expr {
                        kind: ExprKind::Ident(field.clone()),
                        span,
                    };
                }
            }
            ExprKind::Field {
                target: Box::new(rewrite_self_fields_to_idents(target, field_names)),
                field: field.clone(),
            }
        }
        ExprKind::Binary { op, left, right } => ExprKind::Binary {
            op: *op,
            left: Box::new(rewrite_self_fields_to_idents(left, field_names)),
            right: Box::new(rewrite_self_fields_to_idents(right, field_names)),
        },
        ExprKind::Unary { op, expr: inner } => ExprKind::Unary {
            op: *op,
            expr: Box::new(rewrite_self_fields_to_idents(inner, field_names)),
        },
        ExprKind::Call { callee, args } => ExprKind::Call {
            callee: Box::new(rewrite_self_fields_to_idents(callee, field_names)),
            args: args
                .iter()
                .map(|a| CallArg {
                    name: a.name.clone(),
                    value: rewrite_self_fields_to_idents(&a.value, field_names),
                })
                .collect(),
        },
        ExprKind::TupleIndex { target, index } => ExprKind::TupleIndex {
            target: Box::new(rewrite_self_fields_to_idents(target, field_names)),
            index: *index,
        },
        ExprKind::Index { target, index } => ExprKind::Index {
            target: Box::new(rewrite_self_fields_to_idents(target, field_names)),
            index: Box::new(rewrite_self_fields_to_idents(index, field_names)),
        },
        ExprKind::Try(inner) => {
            ExprKind::Try(Box::new(rewrite_self_fields_to_idents(inner, field_names)))
        }
        ExprKind::Range { start, end } => ExprKind::Range {
            start: Box::new(rewrite_self_fields_to_idents(start, field_names)),
            end: Box::new(rewrite_self_fields_to_idents(end, field_names)),
        },
        ExprKind::Cast { expr: inner, ty } => ExprKind::Cast {
            expr: Box::new(rewrite_self_fields_to_idents(inner, field_names)),
            ty: ty.clone(),
        },
        ExprKind::TryCast { expr: inner, ty } => ExprKind::TryCast {
            expr: Box::new(rewrite_self_fields_to_idents(inner, field_names)),
            ty: ty.clone(),
        },
        ExprKind::Tuple(es) => ExprKind::Tuple(
            es.iter()
                .map(|e| rewrite_self_fields_to_idents(e, field_names))
                .collect(),
        ),
        ExprKind::List(es) => ExprKind::List(
            es.iter()
                .map(|e| rewrite_self_fields_to_idents(e, field_names))
                .collect(),
        ),
        ExprKind::If {
            cond,
            then_block,
            else_branch,
        } => ExprKind::If {
            cond: Box::new(rewrite_self_fields_to_idents(cond, field_names)),
            then_block: rewrite_self_fields_in_block(then_block, field_names),
            else_branch: else_branch
                .as_ref()
                .map(|eb| Box::new(rewrite_self_fields_to_idents(eb, field_names))),
        },
        ExprKind::Match { scrutinee, arms } => ExprKind::Match {
            scrutinee: Box::new(rewrite_self_fields_to_idents(scrutinee, field_names)),
            arms: arms
                .iter()
                .map(|arm| MatchArm {
                    patterns: arm.patterns.clone(),
                    guard: arm
                        .guard
                        .as_ref()
                        .map(|g| rewrite_self_fields_to_idents(g, field_names)),
                    body: rewrite_self_fields_to_idents(&arm.body, field_names),
                    span: arm.span,
                })
                .collect(),
        },
        ExprKind::Block(b) => ExprKind::Block(rewrite_self_fields_in_block(b, field_names)),
        other => other.clone(),
    };
    Expr { kind, span }
}

fn rewrite_self_fields_in_block(blk: &Block, field_names: &BTreeSet<String>) -> Block {
    Block {
        stmts: blk
            .stmts
            .iter()
            .map(|st| match st {
                Stmt::Let {
                    name,
                    is_mut,
                    ty,
                    value,
                    span,
                } => Stmt::Let {
                    name: name.clone(),
                    is_mut: *is_mut,
                    ty: ty.clone(),
                    value: rewrite_self_fields_to_idents(value, field_names),
                    span: *span,
                },
                Stmt::Expr {
                    expr: e,
                    is_discard,
                    span,
                } => Stmt::Expr {
                    expr: rewrite_self_fields_to_idents(e, field_names),
                    is_discard: *is_discard,
                    span: *span,
                },
                other => other.clone(),
            })
            .collect(),
        tail: blk
            .tail
            .as_ref()
            .map(|t| Box::new(rewrite_self_fields_to_idents(t, field_names))),
        span: blk.span,
    }
}


pub fn parse_syscall_ret_ty(spec: &str) -> TypeExpr {
    if let Some((head, rest)) = spec.split_once('[') {
        if let Some(inner) = rest.strip_suffix(']') {
            let args = inner
                .split(',')
                .map(|a| parse_syscall_ret_ty(a.trim()))
                .collect();
            return generic_ty(head.trim(), args);
        }
    }
    named_ty(spec)
}

