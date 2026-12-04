use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::{
    AbiParam, ArgumentPurpose, Block as ClifBlock, InstBuilder, MemFlags, StackSlotData,
    StackSlotKind, TrapCode, Type, Value, types,
};
use cranelift_codegen::settings::{self, Configurable};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{DataDescription, DataId, FuncId, Linkage, Module};
use std::collections::{BTreeMap, BTreeSet};
use taut_lower::lower_interfaces::{DynInterfaceLayout, prepare_program_for_codegen};
use taut_lower::*;
use taut_rt::perceus;
use taut_rt::perceus::*;
use taut_rt::{syscalls, systems};
use taut_syntax::*;

mod compile;
mod exprs;
mod stmts;

#[derive(Debug, Clone)]
struct FieldLayout {
    name: String,
    ty: TypeExpr,
    preds: Vec<Expr>,
    is_rc: bool,
}

#[derive(Debug, Clone)]
struct RecordLayout {
    tag: i64,
    fields: Vec<FieldLayout>,
    rc_mask: i64,
    rc_mask_ptr: i64,
    where_clauses: Vec<Expr>,
    c_layout: Option<StructByteLayout>,
}

#[derive(Debug, Clone)]
struct EnumVariantLayout {
    enum_name: String,
    payload_tys: Vec<TypeExpr>,
}

#[derive(Debug, Clone)]
struct FnMeta {
    params_inout: Vec<bool>,
    param_tys: Vec<TypeExpr>,
    ret_ty: Option<TypeExpr>,
    returns_rc: bool,
}

#[derive(Clone, Copy)]
struct RtFuncs {
    assert_fail: FuncId,
    rt_panic: FuncId,
    trace_push: FuncId,
    trace_pop: FuncId,
    has_host_error: FuncId,
    rc_alloc: FuncId,
    rc_alloc_overflow: FuncId,
    rc_set_rc_mask: FuncId,
    rc_inc: FuncId,
    rc_dec: FuncId,
    rc_ensure_unique: FuncId,
    rc_get_field: FuncId,
    rc_set_field: FuncId,
    rc_set_field_raw: FuncId,
    rc_get_tag: FuncId,
    rc_get_len: FuncId,
    text_new: FuncId,
    text_eq: FuncId,
    str_concat: FuncId,
    list_push: FuncId,
    list_filled: FuncId,
    list_pop_shrink: FuncId,
    async_frame_alloc: FuncId,
    async_frame_alloc_overflow: FuncId,
    async_yield_create: FuncId,
    async_poll_frame: FuncId,
    async_block_on: FuncId,
    async_take_result: FuncId,
    async_wait_hint: FuncId,
    cstruct_alloc: FuncId,
    cstruct_data_ptr: FuncId,
    raw_memcpy: FuncId,
    volatile_read: FuncId,
    volatile_write: FuncId,
    f64_to_f16: FuncId,
    f16_to_f64: FuncId,
    f64_to_bf16: FuncId,
    bf16_to_f64: FuncId,
}

/// Reference-counted owner for a finalized Cranelift `JITModule` arena and its interned strings.
/// Shared with any background OS threads (`thread_spawn`) or M:N scheduler tasks (`task_spawn`)
/// spawned while this JIT module is executing, ensuring `JITModule::free_memory()` runs ONLY
/// after BOTH `JitProgram` AND every spawned background task have completed.
struct JitModuleArena {
    module: Option<JITModule>,
    _interned_strings: Vec<Box<[u8]>>,
    _overflow_rc_masks: Vec<Box<[u64]>>,
}

// SAFETY: `JitModuleArena` is never mutated or read through `&self` after `finalize_definitions()`.
// All finalized function pointers are cached in `JitProgram::func_ptrs` and point to immutable
// RX pages; `Drop` executes exclusively on the last `Arc` release (synchronized by `Arc`'s
// Release/Acquire fence) when zero callers or background tasks remain inside the arena.
unsafe impl Send for JitModuleArena {}
unsafe impl Sync for JitModuleArena {}

impl Drop for JitModuleArena {
    fn drop(&mut self) {
        if let Some(module) = self.module.take() {
            unsafe {
                module.free_memory();
            }
        }
    }
}

pub struct JitProgram {
    arena: std::sync::Arc<JitModuleArena>,
    func_ptrs: BTreeMap<String, usize>,
    drop_registrations: Vec<(i64, usize, bool)>,
    pub compiled_fns: Vec<String>,
    pub derived_parsers: Vec<String>,
    pub record_runtime_fields: BTreeMap<String, Vec<String>>,
}

fn program_calls_builtin(program: &Program, target: &str) -> bool {
    fn in_block(blk: &Block, target: &str) -> bool {
        blk.stmts.iter().any(|s| in_stmt(s, target))
            || blk.tail.as_ref().is_some_and(|e| in_expr(e, target))
    }
    fn in_stmt(stmt: &Stmt, target: &str) -> bool {
        match stmt {
            Stmt::Let { value, .. }
            | Stmt::LetTuple { value, .. }
            | Stmt::Expr { expr: value, .. }
            | Stmt::Assert { cond: value, .. } => in_expr(value, target),
            Stmt::Assign { target: lhs, value, .. } => in_expr(lhs, target) || in_expr(value, target),
            Stmt::Return { value, .. } => value.as_ref().is_some_and(|e| in_expr(e, target)),
            Stmt::While { cond, body, .. } => in_expr(cond, target) || in_block(body, target),
            Stmt::For { iter, body, .. } => in_expr(iter, target) || in_block(body, target),
            Stmt::Mutate { body, .. } | Stmt::Defer { body, .. } => in_block(body, target),
            _ => false,
        }
    }
    fn in_expr(expr: &Expr, target: &str) -> bool {
        match &expr.kind {
            ExprKind::Call { callee, args } => {
                if matches!(&callee.kind, ExprKind::Ident(s) if s == target) {
                    return true;
                }
                in_expr(callee, target) || args.iter().any(|a| in_expr(&a.value, target))
            }
            ExprKind::Binary { left, right, .. }
            | ExprKind::Index { target: left, index: right }
            | ExprKind::Range { start: left, end: right } => {
                in_expr(left, target) || in_expr(right, target)
            }
            ExprKind::Unary { expr: inner, .. }
            | ExprKind::Cast { expr: inner, .. }
            | ExprKind::TryCast { expr: inner, .. }
            | ExprKind::Field { target: inner, .. }
            | ExprKind::TupleIndex { target: inner, .. }
            | ExprKind::Try(inner)
            | ExprKind::Await(inner)
            | ExprKind::Old(inner)
            | ExprKind::ArrayRepeat { value: inner, .. } => in_expr(inner, target),
            ExprKind::If { cond, then_block, else_branch }
            | ExprKind::ComptimeIf { cond, then_block, else_branch } => {
                in_expr(cond, target)
                    || in_block(then_block, target)
                    || else_branch.as_deref().is_some_and(|e| in_expr(e, target))
            }
            ExprKind::Match { scrutinee, arms } => {
                in_expr(scrutinee, target)
                    || arms.iter().any(|a| {
                        a.guard.as_ref().is_some_and(|g| in_expr(g, target))
                            || in_expr(&a.body, target)
                    })
            }
            ExprKind::Block(b) | ExprKind::Unsafe(b) | ExprKind::Comptime(b) => in_block(b, target),
            ExprKind::Tuple(es) | ExprKind::List(es) | ExprKind::MacroCall { args: es, .. } => {
                es.iter().any(|e| in_expr(e, target))
            }
            ExprKind::RecordLit { fields, .. } => fields.iter().any(|(_, v)| in_expr(v, target)),
            ExprKind::Lambda { body, .. } => in_expr(body, target),
            _ => false,
        }
    }
    program.items.iter().any(|item| match item {
        Item::Fn(f) if !f.is_ghost => in_block(&f.body, target),
        _ => false,
    })
}


struct LoopCtx {
    hdr_blk: ClifBlock,
    exit_blk: ClifBlock,
    rc_scope_depth: usize,
    temp_scope_depth: usize,
}

struct SavedLexical {
    vars: BTreeMap<String, Variable>,
    var_types: BTreeMap<String, TypeExpr>,
    owned_rc_vars: BTreeSet<String>,
    borrowed_rc_vars: BTreeSet<String>,
}

struct FnLower<'a, 'b> {
    module: &'a mut JITModule,
    builder: &'a mut FunctionBuilder<'b>,
    rt: RtFuncs,
    func_ids: &'a BTreeMap<String, FuncId>,
    fn_metas: &'a BTreeMap<String, FnMeta>,
    alias_bases: &'a BTreeMap<String, TypeExpr>,
    records: &'a BTreeMap<String, RecordLayout>,
    record_names: &'a BTreeSet<String>,
    enum_names: &'a BTreeSet<String>,
    field_to_idx: &'a BTreeMap<String, usize>,
    enum_tags: &'a BTreeMap<String, i64>,
    enum_variants: &'a BTreeMap<String, EnumVariantLayout>,
    dyn_interfaces: &'a BTreeMap<String, DynInterfaceLayout>,
    vtable_data_ids: &'a BTreeMap<String, DataId>,
    vtable_ifaces: &'a BTreeMap<String, String>,
    layout_engine: &'a LayoutEngine,
    extern_fns: &'a BTreeMap<String, ExternFnDecl>,
    extern_func_ids: &'a BTreeMap<String, FuncId>,
    c_callback_ids: &'a BTreeMap<String, FuncId>,
    interned_strings: &'a mut Vec<Box<[u8]>>,
    overflow_rc_masks: &'a mut Vec<Box<[u64]>>,
    source_files: &'a [String],
    trace_active: bool,
    vars: BTreeMap<String, Variable>,
    var_types: BTreeMap<String, TypeExpr>,
    inout_vars: BTreeSet<String>,
    owned_rc_vars: BTreeSet<String>,
    borrowed_rc_vars: BTreeSet<String>,
    rc_scopes: Vec<Vec<(String, Variable)>>,
    temp_rc_scopes: Vec<Vec<Value>>,
    loop_stack: Vec<LoopCtx>,
    fn_returns_rc: bool,
    fn_ret_ty: Option<TypeExpr>,
    self_var: Option<String>,
    check_host_errors: bool,
    terminated: bool,
}


#[cfg(test)]
mod tests {
    use super::*;
    use taut_syntax::parse;

    #[test]
    fn cranelift_jits_and_runs_days_in_month_and_add_odds() {
        let src = r#"
pub type Odd = Int64 where self % 2 != 0
pub type Even = Int64 where self % 2 == 0

pub pure fn add_odds(a Odd, b Odd) Even {
    a + b
}

pub pure fn is_leap_year(y Int) Bool {
    (y % 4 == 0 && y % 100 != 0) || (y % 400 == 0)
}

pub pure fn days_in_month(y Int, m Int) Int {
    match m {
        2 => if is_leap_year(y) { 29 } else { 28 }
        4 | 6 | 9 | 11 => 30
        _ => 31
    }
}

pub fn main() Int {
    assert days_in_month(2024, 2) == 29
    assert days_in_month(2023, 2) == 28
    assert days_in_month(1900, 2) == 28
    assert days_in_month(2000, 2) == 29
    assert add_odds(3, 5) == 8
    days_in_month(2024, 2) + add_odds(3, 5)
}
"#;
        let prog = parse(src).unwrap();
        let jit = JitProgram::compile(&prog).unwrap();
        assert_eq!(jit.call_2("days_in_month", 2024, 2).unwrap(), 29);
        assert_eq!(jit.call_2("days_in_month", 1900, 2).unwrap(), 28);
        assert_eq!(jit.call_2("add_odds", 7, 9).unwrap(), 16);
        assert_eq!(jit.call_0("main").unwrap(), 37);
    }

    pub(crate) static PERCEUS_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn perceus_records_parse_mutate_cow_and_zero_leaks() {
        let src = r#"
pub pure fn is_leap_year(y Int) Bool {
    (y % 4 == 0 && y % 100 != 0) || (y % 400 == 0)
}

pub pure fn days_in_month(y Int, m Int where 1 <= self && self <= 12) Int {
    match m {
        2 => if is_leap_year(y) { 29 } else { 28 }
        4 | 6 | 9 | 11 => 30
        _ => 31
    }
}

pub record Date {
    year  Int where 1 <= self && self <= 9999
    month Int where 1 <= self && self <= 12
    day   Int where 1 <= self && self <= days_in_month(year, month)
}

pub fn shift_to_prev_year_safe(inout d Date)
    requires d.year > 1
{
    mutate d {
        d.year -= 1
        if d.month == 2 && d.day == 29 && !is_leap_year(d.year) {
            d.day = 28
        }
    }
}

pub fn main() Int {
    var d Date = Date { year = 2024, month = 2, day = 29 }
    shift_to_prev_year_safe(d)
    assert d.year == 2023
    assert d.day == 28

    let a Date = Date { year = 2024, month = 2, day = 29 }
    var b Date = a
    shift_to_prev_year_safe(b)
    assert a.year == 2024
    assert a.day == 29
    assert b.year == 2023
    assert b.day == 28

    let ok_day = match Date.parse(2024, 2, 29) {
        Ok(dt) => dt.day
        Err(code) => -code
    }
    let bad_code = match Date.parse(2023, 2, 29) {
        Ok(dt) => dt.day
        Err(code) => -code
    }
    assert ok_day == 29
    assert bad_code == -3

    let s = "hello"
    assert len(s) == 5
    var xs = [1, 2, 3]
    xs = push(xs, 4)
    assert len(xs) == 4
    assert xs[3] == 4

    ok_day + b.day + xs[3]
}
"#;
        let _perceus_guard = PERCEUS_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        perceus::reset_stats();
        let prog = parse(src).unwrap();
        let jit = JitProgram::compile(&prog).unwrap();
        assert!(jit.derived_parsers.contains(&"Date__parse".to_string()));
        let res = jit.call_0("main").unwrap();
        assert_eq!(res, 29 + 28 + 4);
        let stats = perceus::snapshot_stats();
        assert!(
            stats.reuse_hits >= 2,
            "expected Perceus unique in-place reuse hits, got {:?}",
            stats
        );
        assert!(
            stats.cow_clones >= 1,
            "expected MVS COW clone on shared Date, got {:?}",
            stats
        );
        assert_eq!(
            stats.live_objects, 0,
            "Perceus RC must leave 0 leaked heap objects, got {:?}",
            stats
        );
    }

    #[test]
    fn stackless_async_state_machine_suspends_resumes_and_frees_zero_leaks() {
        let src = r#"
import std.mem
@mem.no_heap
pub pure fn combine(a Int, b Int) Int { a * 2 + b }

pub async fn step(seed Int) Int {
    let first = await yield_val(seed + 10)
    let second = await yield_val(first + 5)
    second
}

pub async fn pipeline(base Int) Int {
    let x = await step(base)
    let y = await yield_val(base * 3)
    combine(x, y)
}

pub fn main() Int {
    block_on(pipeline(7))
}
"#;
        let _perceus_guard = PERCEUS_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        perceus::reset_stats();
        let prog = parse(src).unwrap();
        let jit = JitProgram::compile(&prog).unwrap();
        assert!(jit.compiled_fns.contains(&"pipeline__poll".to_string()));
        assert_eq!(jit.call_0("main").unwrap(), 65);
        let st = perceus::snapshot_stats();
        assert!(
            st.async_suspends >= 3,
            "expected >=3 stackless suspensions, got {:?}",
            st
        );
        assert!(
            st.async_polls >= 6,
            "expected >=6 cooperative polls, got {:?}",
            st
        );
        assert_eq!(
            st.live_objects, 0,
            "stackless async frames must leave 0 leaks, got {:?}",
            st
        );
    }

    #[test]
    fn core_byte_ops_concat_break_continue_text_records_zero_leaks() {
        let src = r#"
pub record Pair {
    key Text
    val Text
}

pub fn make_pair(k Text, v Text) Pair {
    Pair { key = k ++ "_k", val = v }
}

pub fn reverse_ascii(s Text) Text {
    var out = ""
    var i = len(s) - 1
    while i >= 0 {
        let b = byte_at(s, i)
        if b == 32 {
            i -= 1
            continue
        }
        out = out ++ byte_to_text(b)
        if len(out) == 5 {
            break
        }
        i -= 1
    }
    out
}

pub fn main() Int {
    let p = make_pair("foo", "bar")
    assert p.key == "foo_k"
    assert p.val == "bar"
    let r = reverse_ascii("h e l l o !")
    assert r == "!olle"
    let sl = str_slice("taut-lang", 0, 4)
    assert sl == "taut"
    let m = match sl {
        "rust" => 1
        "taut" => 42
        _ => 0
    }
    assert m == 42
    m
}
"#;
        let _perceus_guard = PERCEUS_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        perceus::reset_stats();
        let prog = parse(src).unwrap();
        let jit = JitProgram::compile(&prog).unwrap();
        assert_eq!(jit.call_0("main").unwrap(), 42);
        let st = perceus::snapshot_stats();
        assert_eq!(
            st.live_objects, 0,
            "core text/record/loop ops must leave 0 leaks, got {:?}",
            st
        );
    }

    #[test]
    fn recursive_payload_enum_option_result_and_rc_lists_zero_leaks() {
        let src = r#"
pub record Entry {
    key Text
    val Val
}

pub enum Val {
    VNull
    VInt(Int)
    VStr(Text)
    VArr(List[Val])
    VObj(List[Entry])
}

pub fn get_field(v Val, k Text) Option[Val] {
    match v {
        VObj(entries) => {
            var i = 0
            while i < len(entries) {
                let e = entries[i]
                if e.key == k {
                    return Some(e.val)
                }
                i += 1
            }
            None
        }
        _ => None
    }
}

pub fn summarize(v Val) Result[Text, Text] {
    match v {
        VNull => Ok("null")
        VInt(n) => Ok("int")
        VStr(s) => Ok("str:" ++ s)
        VArr(xs) => Ok("arr")
        VObj(es) => Ok("obj")
    }
}

pub fn main() Int {
    var xs List[Val] = []
    xs = push(xs, VInt(10))
    xs = push(xs, VStr("hello"))
    var entries List[Entry] = []
    entries = push(entries, Entry { key = "items", val = VArr(xs) })
    entries = push(entries, Entry { key = "name", val = VStr("taut") })
    let obj = VObj(entries)

    let name_ok = match get_field(obj, "name") {
        Some(v) => match summarize(v) {
            Ok(txt) => txt == "str:taut"
            Err(_) => false
        }
        None => false
    }
    assert name_ok

    let missing_ok = match get_field(obj, "nope") {
        Some(_) => false
        None => true
    }
    assert missing_ok
    99
}
"#;
        let _perceus_guard = PERCEUS_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        perceus::reset_stats();
        let prog = parse(src).unwrap();
        let jit = JitProgram::compile(&prog).unwrap();
        assert_eq!(jit.call_0("main").unwrap(), 99);
        let st = perceus::snapshot_stats();
        assert_eq!(
            st.live_objects, 0,
            "recursive payload enums + Option/Result + RC Lists must leave 0 leaks, got {:?}",
            st
        );
    }

    #[test]
    fn interfaces_methods_static_monomorph_and_dyn_vtable_zero_leaks() {
        let src = r#"
pub interface Greeter {
    pure fn greet(self, who Text) Text
    pure fn shout(self, who Text) Text {
        self.greet(who) ++ "!"
    }
}

pub interface Accumulator {
    fn add(inout self, delta Int) Int
    pure fn current(self) Int
}

pub record EnGreeter { prefix Text }
pub record ZhGreeter { prefix Text }

impl Greeter for EnGreeter {
    pure fn greet(self, who Text) Text { self.prefix ++ " " ++ who }
}

impl Greeter for ZhGreeter {
    pure fn greet(self, who Text) Text { self.prefix ++ ", " ++ who }
}

pub record Counter { val Int }

impl Counter {
    pure fn doubled(self) Int { self.val * 2 }
}

impl Accumulator for Counter {
    fn add(inout self, delta Int) Int {
        self.val += delta
        self.val
    }
    pure fn current(self) Int { self.val }
}

pub pure fn run_static[T Greeter](g T, name Text) Text {
    g.shout(name)
}

pub pure fn run_dyn(g dyn Greeter, name Text) Text {
    g.shout(name)
}

pub fn main() Int {
    let en = EnGreeter { prefix = "Hello" }
    let zh = ZhGreeter { prefix = "NiHao" }
    assert run_static(en, "Taut") == "Hello Taut!"
    assert run_static(zh, "Taut") == "NiHao, Taut!"

    var list List[dyn Greeter] = []
    list = push(list, en)
    list = push(list, zh)
    let b = buf_new()
    let _ = buf_push_str(b, run_dyn(list[0], "World"))
    let _ = buf_push_byte(b, 124)
    let _ = buf_push_str(b, list[1].greet("World"))
    let joined = buf_finish(b)
    assert joined == "Hello World!|NiHao, World"

    let c0 = Counter { val = 7 }
    assert c0.doubled() == 14

    var c dyn Accumulator = Counter { val = 10 }
    let c2 dyn Accumulator = c
    let v1 = c.add(5)
    assert v1 == 15
    assert c.current() == 15
    assert c2.current() == 10
    v1
}
"#;
        let _perceus_guard = PERCEUS_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        perceus::reset_stats();
        let prog = parse(src).unwrap();
        let jit = JitProgram::compile(&prog).unwrap();
        assert_eq!(jit.call_0("main").unwrap(), 15);
        let st = perceus::snapshot_stats();
        assert_eq!(
            st.live_objects, 0,
            "interfaces + default methods + static monomorph + dyn vtable + COW must leave 0 leaks, got {:?}",
            st
        );
    }

    #[test]
    fn dyn_interface_inout_params_and_sequential_composition_zero_leaks() {
        let src = r#"
pub record Ctx { ops Int }
pub record Tens { val Int }
pub record Holder { ctx Ctx }

pub interface Module {
    fn forward(self, inout ctx Ctx, x Tens) Tens
}

pub record AddLayer { delta Int }
pub record MulLayer { factor Int }
pub record Sequential { layers List[dyn Module] }

impl Module for AddLayer {
    fn forward(self, inout ctx Ctx, x Tens) Tens {
        ctx.ops += 1
        Tens { val = x.val + self.delta }
    }
}

impl Module for MulLayer {
    fn forward(self, inout ctx Ctx, x Tens) Tens {
        ctx.ops += 1
        Tens { val = x.val * self.factor }
    }
}

impl Module for Sequential {
    fn forward(self, inout ctx Ctx, x Tens) Tens {
        var cur = x
        var i = 0
        while i < len(self.layers) {
            cur = self.layers[i].forward(ctx, cur)
            i += 1
        }
        cur
    }
}

pub fn apply_static[M Module](m M, inout ctx Ctx, x Tens) Tens {
    m.forward(ctx, x)
}

pub fn main() Int {
    var ctx = Ctx { ops = 0 }
    var layers List[dyn Module] = []
    layers = push(layers, AddLayer { delta = 5 })
    layers = push(layers, MulLayer { factor = 3 })
    layers = push(layers, AddLayer { delta = 1 })
    let seq = Sequential { layers = layers }
    let y = apply_static(seq, ctx, Tens { val = 4 })
    assert y.val == 28
    assert ctx.ops == 3

    var holder = Holder { ctx = Ctx { ops = 10 } }
    let d dyn Module = AddLayer { delta = 7 }
    let z = d.forward(holder.ctx, y)
    assert z.val == 35
    assert holder.ctx.ops == 11
    0
}
"#;
        let _perceus_guard = PERCEUS_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        perceus::reset_stats();
        let prog = parse(src).unwrap();
        let jit = JitProgram::compile(&prog).unwrap();
        assert_eq!(jit.call_0("main").unwrap(), 0);
        let st = perceus::snapshot_stats();
        assert_eq!(
            st.live_objects, 0,
            "dyn interface inout params (var + field projection) must leave 0 leaks, got {:?}",
            st
        );

        // Also verify LLVM AOT native codegen parity!
        let tmp = std::env::temp_dir().join("taut_dyn_inout_aot_test");
        let opts = taut_llvm::llvm_aot::BuildOptions::default();
        let (_, output) = taut_llvm::llvm_aot::compile_and_run_for_test(&prog, &tmp, &opts).unwrap();
        let _ = std::fs::remove_file(&tmp);
        assert!(
            output.status.success(),
            "LLVM AOT dyn interface inout executable failed: {:?}",
            output
        );
    }

    #[test]
    fn nested_field_assign_cow_cascade_zero_leaks() {
        let src = r#"
pub record Leaf {
    mode Int
    tag  Text
}
pub record Mid {
    leaf Leaf
}
pub record Top {
    mid Mid
}

pub fn set_through_inout(inout t Top, m Int, s Text) {
    t.mid.leaf.mode = m
    t.mid.leaf.tag = s
}

pub fn main() Int {
    var a = Top { mid = Mid { leaf = Leaf { mode = 0, tag = "init" } } }
    let snap = a
    a.mid.leaf.mode = 2
    a.mid.leaf.mode += 5
    a.mid.leaf.tag = "updated"
    assert snap.mid.leaf.mode == 0
    assert snap.mid.leaf.tag == "init"
    assert a.mid.leaf.mode == 7
    assert a.mid.leaf.tag == "updated"

    set_through_inout(a, 42, "inout_ok")
    assert a.mid.leaf.mode == 42
    assert a.mid.leaf.tag == "inout_ok"
    assert snap.mid.leaf.mode == 0
    0
}
"#;
        let _perceus_guard = PERCEUS_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        perceus::reset_stats();
        let prog = parse(src).unwrap();
        let jit = JitProgram::compile(&prog).unwrap();
        assert_eq!(jit.call_0("main").unwrap(), 0);
        let st = perceus::snapshot_stats();
        assert_eq!(
            st.live_objects, 0,
            "nested field assignment + COW cascade must leave 0 leaks, got {:?}",
            st
        );

        let tmp = std::env::temp_dir().join("taut_nested_field_assign_aot");
        let opts = taut_llvm::llvm_aot::BuildOptions::default();
        let (_, output) = taut_llvm::llvm_aot::compile_and_run_for_test(&prog, &tmp, &opts).unwrap();
        let _ = std::fs::remove_file(&tmp);
        assert!(
            output.status.success(),
            "LLVM AOT nested field assign failed: {:?}",
            output
        );
    }

    #[test]
    fn oop_list_push_clear_and_inout_field_projection_zero_leaks() {
        let src = r#"
pub interface Plugin {
    pure fn label(self) Text
}

pub record Alpha { tag Text }
pub record Beta  { tag Text }

impl Plugin for Alpha {
    pure fn label(self) Text { "A:" ++ self.tag }
}

impl Plugin for Beta {
    pure fn label(self) Text { "B:" ++ self.tag }
}

impl[T] List[T] {
    pub pure fn len(self) Int { len(self) }
    pub pure fn push(inout self, item T) { self = push(self, item) }
    pub pure fn clear(inout self) {
        let empty List[T] = []
        self = empty
    }
}

pub record Registry {
    plugins List[dyn Plugin]
}

impl Registry {
    pub pure fn new() Registry {
        let empty List[dyn Plugin] = []
        Registry { plugins = empty }
    }

    pub pure fn register(inout self, p dyn Plugin) {
        self.plugins.push(p)
    }

    pub pure fn reset(inout self) {
        self.plugins.clear()
    }
}

pub fn main() Int {
    var reg = Registry.new()
    reg.register(Alpha { tag = "one" })
    let snapshot = reg
    reg.register(Beta { tag = "two" })

    assert snapshot.plugins.len() == 1
    assert reg.plugins.len() == 2
    assert reg.plugins[0].label() == "A:one"
    assert reg.plugins[1].label() == "B:two"

    reg.reset()
    assert reg.plugins.len() == 0
    assert snapshot.plugins.len() == 1
    42
}
"#;
        let _perceus_guard = PERCEUS_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        perceus::reset_stats();
        let prog = parse(src).unwrap();
        let jit = JitProgram::compile(&prog).unwrap();
        assert_eq!(jit.call_0("main").unwrap(), 42);
        let st = perceus::snapshot_stats();
        assert_eq!(
            st.live_objects, 0,
            "OOP List.push/clear + COW inout field projection must leave 0 leaks, got {:?}",
            st
        );
    }

    #[test]
    fn list_index_assign_filled_pop_bitwise_and_cow_zero_leaks() {
        let src = r#"
pub record Table {
    slots List[Int]
    names List[Text]
}

impl Table {
    pub pure fn set_slot(inout self, idx Int, v Int, name Text) {
        self.slots[idx] = v
        self.names[idx] = name
    }
}

pub fn main() Int {
    var xs = list_filled(4, -1)
    assert len(xs) == 4
    let snap = xs
    xs[0] = (15 ^ 6) << 2
    xs[1] = 128 >> 3
    xs[2] = 7
    xs[3] = 9
    assert snap[0] == -1
    assert xs[0] == 36
    assert xs[1] == 16
    xs = list_pop_shrink(xs)
    assert len(xs) == 3

    var tbl = Table {
        slots = list_filled(2, 0),
        names = list_filled(2, "init")
    }
    let tbl_snap = tbl
    tbl.set_slot(1, 42, "updated")
    assert tbl_snap.slots[1] == 0
    assert tbl_snap.names[1] == "init"
    assert tbl.slots[1] == 42
    assert tbl.names[1] == "updated"
    tbl.slots[1]
}
"#;
        let _perceus_guard = PERCEUS_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        perceus::reset_stats();
        let prog = parse(src).unwrap();
        let jit = JitProgram::compile(&prog).unwrap();
        assert_eq!(jit.call_0("main").unwrap(), 42);
        let st = perceus::snapshot_stats();
        assert_eq!(
            st.live_objects, 0,
            "list_filled + list_pop_shrink + index assign COW + bitwise ops must leave 0 leaks, got {:?}",
            st
        );
    }

    #[test]
    fn generic_record_monomorph_custom_key_map_zero_leaks() {
        let src = r#"
pub interface Eq {
    pure fn eq(self, other Self) Bool
}

pub interface Hash {
    pure fn hash(self) Int
}

impl Eq for Int {
    pub pure fn eq(self, other Int) Bool { self == other }
}

impl Hash for Int {
    pub pure fn hash(self) Int { self & 9223372036854775807 }
}

pub record PointKey {
    x Int
    y Int
}

impl Eq for PointKey {
    pub pure fn eq(self, other PointKey) Bool { self.x == other.x && self.y == other.y }
}

impl Hash for PointKey {
    pub pure fn hash(self) Int { ((self.x * 31) ^ self.y) & 9223372036854775807 }
}

pub record MiniMap[K Hash + Eq, V] {
    keys List[K]
    vals List[V]
}

impl[K Hash + Eq, V] MiniMap[K, V] {
    pub pure fn new() MiniMap[K, V] {
        let ek List[K] = []
        let ev List[V] = []
        MiniMap { keys = ek, vals = ev }
    }

    pub pure fn put(inout self, k K, v V) {
        var i = 0
        while i < len(self.keys) {
            if self.keys[i].eq(k) {
                self.vals[i] = v
                return
            }
            i += 1
        }
        self.keys = push(self.keys, k)
        self.vals = push(self.vals, v)
    }

    pub pure fn get_or(self, k K, fallback V) V {
        let _ = k.hash()
        var i = 0
        while i < len(self.keys) {
            if self.keys[i].eq(k) {
                return self.vals[i]
            }
            i += 1
        }
        fallback
    }
}

pub fn main() Int {
    var m1 = MiniMap[PointKey, Text].new()
    let p1 = PointKey { x = 1, y = 2 }
    let p2 = PointKey { x = 3, y = 4 }
    m1.put(p1, "alpha")
    m1.put(p2, "beta")
    m1.put(PointKey { x = 1, y = 2 }, "gamma")
    assert m1.get_or(PointKey { x = 1, y = 2 }, "") == "gamma"
    assert m1.get_or(PointKey { x = 3, y = 4 }, "") == "beta"

    var m2 MiniMap[Int, Int] = MiniMap.new()
    m2.put(10, 100)
    m2.put(20, 200)
    assert m2.get_or(10, 0) + m2.get_or(20, 0) == 300
    len(m1.keys) * 100 + m2.get_or(20, 0)
}
"#;
        let _perceus_guard = PERCEUS_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        perceus::reset_stats();
        let prog = parse(src).unwrap();
        let jit = JitProgram::compile(&prog).unwrap();
        assert_eq!(jit.call_0("main").unwrap(), 400);
        let st = perceus::snapshot_stats();
        assert_eq!(
            st.live_objects, 0,
            "generic record monomorphization across RC and primitive keys/vals must leave 0 leaks, got {:?}",
            st
        );
    }

    #[test]
    fn p0_expressiveness_jit_zero_leaks() {
        let src = r#"
pub type NonNegative = Int where self >= 0

pub interface Display {
    pure fn display(self) Text
}
pub interface Eq {
    pure fn eq(self, other Self) Bool
}
pub interface Hash {
    pure fn hash(self) NonNegative
}

impl Display for Text {
    pub pure fn display(self) Text { self }
}
impl Display for Float {
    pub pure fn display(self) Text { float_to_text(self) }
}
impl Eq for Int {
    pub pure fn eq(self, other Int) Bool { self == other }
}
impl Hash for Int {
    pub pure fn hash(self) NonNegative { self & 9223372036854775807 }
}
impl Eq for Text {
    pub pure fn eq(self, other Text) Bool { self == other }
}
impl Hash for Text {
    pub pure fn hash(self) NonNegative { len(self) }
}

@derive(Eq, Hash)
pub record TagPt {
    x   Int
    tag Text
}

pub enum Tree[T] {
    Empty
    Leaf(T)
    Node(Tree[T], T, Tree[T])
}

pub pure fn sum_tree(t Tree[Int]) Int {
    match t {
        Empty => 0
        Leaf(v) => v
        Node(Leaf(a), v, Leaf(b)) => a + v + b
        Node(l, v, r) => sum_tree(l) + v + sum_tree(r)
    }
}

pub pure fn join_tree(t Tree[Text]) Text {
    match t {
        Empty => ""
        Leaf(s) => s
        Node(l, s, r) => join_tree(l) ++ s ++ join_tree(r)
    }
}

pub pure fn make_greeter(prefix Text, bump Int) fn(Text) Text {
    |who| prefix ++ who ++ if bump > 0 { "!" } else { "." }
}

pub pure fn try_chain_res(ok_flag Bool) Result[Int, Text] {
    let alive = "keep_me_rc"
    let first Result[Int, Text] = if ok_flag { Ok(10) } else { Err("fail:" ++ alive) }
    let a = first?
    let second Result[Int, Text] = Ok(a + len(alive))
    let b = second?
    Ok(b)
}

pub pure fn try_chain_opt(present Bool) Option[Int] {
    let alive = "opt_rc"
    let o Option[Int] = if present { Some(20) } else { None }
    let v = o?
    Some(v + len(alive))
}

pub fn main() Int {
    // Float ops + parse/format
    var f = 2.0
    f += 1.5
    f *= 2.0
    f /= 3.5
    assert f == 2.0
    assert float_to_int(3.9) == 3
    assert int_to_float(5) == 5.0
    assert parse_float("1.25") == 1.25
    assert !float_is_nan(f)

    // Escaping closure capturing RC Text + primitive Int
    let g = make_greeter("hi ", 1)
    assert g("taut") == "hi taut!"

    // `for` over Range (with continue/break), standalone Range, and List
    var acc = 0
    for i in 0..8 {
        if i == 2 { continue }
        if i == 6 { break }
        acc += i
    }
    assert acc == 13

    let r = 1..5
    var rsum = 0
    for k in r { rsum += k }
    assert rsum == 10

    var lsum = 0
    let ws = ["a", "bb", "ccc"]
    for w in ws { lsum += len(w) }
    assert lsum == 6

    // Compound bitwise/mul/div assignments
    var bits = 4
    bits <<= 2
    bits >>= 1
    bits |= 3
    bits &= 10
    bits ^= 6
    bits *= 3
    bits /= 4
    assert bits == 9

    // `?` happy + early-return paths with RC locals alive
    assert match try_chain_res(true) { Ok(v) => v Err(_) => -1 } == 20
    assert match try_chain_res(false) { Ok(_) => "" Err(e) => e } == "fail:keep_me_rc"
    assert match try_chain_opt(true) { Some(v) => v None => -1 } == 26
    assert match try_chain_opt(false) { Some(_) => 1 None => 0 } == 0

    // Tuples + destructuring + nested match
    let tup = (7, "abc", 1.5)
    let (tn, ts, tf) = tup
    assert tn == 7 && ts == "abc" && tf == 1.5 && tup.0 == 7
    let nested Option[Result[(Int, Text), Text]] = Some(Ok((4, "xy")))
    let nv = match nested {
        Some(Ok((n, s))) => n + len(s)
        Some(Err(_)) => -1
        None => -2
    }
    assert nv == 6

    // Generic recursive enum at both primitive and RC types
    let it Tree[Int] = Node(Node(Leaf(1), 2, Leaf(3)), 4, Leaf(5))
    assert sum_tree(it) == 15
    let tt Tree[Text] = Node(Leaf("ta"), "u", Leaf("t"))
    assert join_tree(tt) == "taut"

    // f-string interpolation
    let fs = f"{ts}={tf}"
    assert fs == "abc=1.5"

    // @derive(Eq, Hash) + `==`/`!=`
    let p1 = TagPt { x = 1, tag = "k" }
    let p2 = TagPt { x = 1, tag = "k" }
    let p3 = TagPt { x = 2, tag = "k" }
    assert p1 == p2 && p1 != p3
    42
}
"#;
        let _perceus_guard = PERCEUS_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        perceus::reset_stats();
        let prog = parse(src).unwrap();
        let jit = JitProgram::compile(&prog).unwrap();
        assert_eq!(jit.call_0("main").unwrap(), 42);
        let st = perceus::snapshot_stats();
        assert_eq!(
            st.live_objects, 0,
            "P0 expressiveness features in Cranelift JIT must leave 0 leaks, got {:?}",
            st
        );
    }

    #[test]
    fn systems_suite_jit_zero_leaks() {
        let _perceus_guard = PERCEUS_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let repo_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap();
        let entry = repo_root.join("examples/systems_test.taut");
        let prog = load_program_with_imports(&entry).unwrap();

        perceus::reset_stats();
        let jit = JitProgram::compile(&prog).unwrap();
        assert_eq!(jit.call_0("main").unwrap(), 1110);
        let st = perceus::snapshot_stats();
        assert_eq!(
            st.live_objects, 0,
            "full systems programming suite (S1+S2+S3) in Cranelift JIT must leave 0 leaks, got {:?}",
            st
        );
    }

    #[test]
    fn llvm_aot_tier2_stack_promotion_slab_arena_and_flat_simd_list_zero_leaks() {
        let src = r#"
import std.mem
pub record Vec2 {
    x Int
    y Int
}

@mem.arena
pub fn compute_in_arena(n Int where self >= 1 && self <= 64) Int {
    var xs = list_filled(n, 2)
    var total = 0
    var i = 0
    while i < n invariant i >= 0 && i <= n {
        let v = Vec2 { x = xs[i], y = i }
        total = total + v.x + v.y
        i += 1
    }
    total
}

pub fn simd_flat_dot() Int {
    var a = list_filled(8, simd_f64x4_splat(1.0))
    var b = list_filled(8, simd_f64x4_splat(2.0))
    a[0] = simd_f64x4_new(1.0, 2.0, 3.0, 4.0)
    b[0] = simd_f64x4_new(2.0, 3.0, 4.0, 5.0)
    var s = 0.0
    var i = 0
    while i < 8 {
        s = s + simd_f64x4_dot(a[i], b[i])
        i += 1
    }
    s as Int
}

pub fn main() Int {
    let a = compute_in_arena(10)
    let b = simd_flat_dot()
    a + b
}
"#;
        let prog = parse(src).unwrap();
        let rep = taut_verify::check_program(&prog);
        assert!(rep.ok, "verify failed: {:?}", rep.diagnostics);
        assert!(rep.mir.arena_verified_fns.contains("compute_in_arena"));
        assert!(
            rep.mir
                .stack_promotable_vars
                .get("compute_in_arena")
                .is_some_and(|s| s.contains("v"))
        );

        let ll_path = std::env::temp_dir().join(format!("taut_tier2_{}.ll", std::process::id()));
        let bin_path = std::env::temp_dir().join(format!("taut_tier2_{}_bin", std::process::id()));
        let mut opts = taut_llvm::llvm_aot::BuildOptions::default();
        opts.apply_verified_mir(&rep.mir);
        opts.emit_ll_path = Some(ll_path.clone());
        let (_art, out) = taut_llvm::llvm_aot::compile_and_run_for_test(&prog, &bin_path, &opts).unwrap();

        let ir = std::fs::read_to_string(&ll_path).unwrap();
        assert!(ir.contains("@taut_arena_enter"), "expected @mem.arena enter in LLVM IR");
        assert!(ir.contains("@taut_arena_exit"), "expected @mem.arena exit in LLVM IR");
        assert!(ir.contains("%stkrec_"), "expected stack-promoted record alloca in LLVM IR");
        assert!(ir.contains("@taut_flat_list_filled"), "expected flat unboxed SIMD list in LLVM IR");

        let stdout = String::from_utf8_lossy(&out.stdout);
        // compute_in_arena(10) = 10*2 + (0..9)=45 = 65
        // simd_flat_dot() = (1*2+2*3+3*4+4*5)=40 + 7*(4*2)=56 = 96
        // total = 161
        assert!(
            out.status.success() && stdout.contains("main() => 161"),
            "unexpected run output: status={:?} stdout={} stderr={}",
            out.status,
            stdout,
            String::from_utf8_lossy(&out.stderr)
        );
        if stdout.contains("live_objects=") {
            assert!(stdout.contains("live_objects=0"), "leaked objects: {}", stdout);
        }
        let _ = std::fs::remove_file(&ll_path);
    }

    #[test]
    fn differential_fuzz_jit_vs_llvm_aot_vs_wasm32_and_parser_roundtrip() {
        let has_wasm = taut_llvm::wasm_llvm::has_llvm_wasm32_toolchain()
            && std::process::Command::new("node")
                .arg("--version")
                .output()
                .is_ok_and(|o| o.status.success());

        // Deterministic SplitMix64 differential fuzzer: generates diverse programs exercising
        // arithmetic, bitwise, branching, while loops, records, lists, and refinement casts,
        // and asserts IDENTICAL outputs + `live_objects == 0` across Cranelift JIT, LLVM AOT, and Wasm32 V8!
        let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next_u64 = || -> u64 {
            seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };

        // Combine all 8 fuzzed cases into ONE multi-function program so all 8 run identically across
        // Cranelift JIT, LLVM AOT (1 native binary), and Full LLVM Wasm32 V8 (1 wasm module) without
        // paying repeated OS Mach-O Gatekeeper/syspolicyd first-launch overhead per case.
        let pid = std::process::id();
        let mut combined = String::from(
            "pub type SmallPos = Int where self >= 1 && self <= 100\n\npub record Pair {\n    x Int\n    y Int\n}\n\n",
        );
        let mut call_sum = Vec::new();
        for case_idx in 0..8 {
            let a = ((next_u64() % 40) as i64) + 5;
            let b = ((next_u64() % 30) as i64) + 3;
            let n = ((next_u64() % 12) as i64) + 4;
            let mask = [7, 15, 31, 63][(next_u64() % 4) as usize];
            combined.push_str(&format!(
                r#"
pub pure fn step_{idx}(v Int, k Int) Int {{
    if (v & 1) == 0 {{
        (v + k) ^ (k & {mask})
    }} else {{
        (v * 3) + k - (v & {mask})
    }}
}}

pub fn fuzz_case_{idx}() Int {{
    let p = Pair {{ x = {a}, y = {b} }}
    var xs = list_filled({n}, p.x)
    var acc = p.y
    var i = 0
    while i < {n} invariant 0 <= i && i <= {n} {{
        let v = step_{idx}(xs[i] + i, p.y + i)
        xs[i] = v
        acc = acc + (v & 255)
        i += 1
    }}
    let sp SmallPos = {a}
    let widened Int = refine_cast[Int](sp)
    acc + widened + xs[0]
}}
"#,
                idx = case_idx,
                a = a,
                b = b,
                n = n,
                mask = mask
            ));
            call_sum.push(format!("fuzz_case_{}()", case_idx));
        }
        combined.push_str(&format!(
            "\npub fn main() Int {{\n    {}\n}}\n",
            call_sum.join(" + ")
        ));

        let prog = parse(&combined).expect("combined fuzzed program must parse");
        let rep = taut_verify::check_program(&prog);
        assert!(rep.ok, "combined fuzz failed verify: {:?}", rep.diagnostics);

        // Backend 1: Cranelift JIT + Perceus live_objects == 0 (hold lock ONLY during JIT execution!)
        let jit_res = {
            let _perceus_guard = PERCEUS_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            perceus::reset_stats();
            let jit = JitProgram::compile(&prog).unwrap();
            let res = jit.call_0("main").unwrap();
            let st = perceus::snapshot_stats();
            assert_eq!(st.live_objects, 0, "JIT leak in combined differential fuzz");
            res
        };

        // Backend 2: LLVM AOT + Perceus live_objects == 0 (all 8 cases in 1 binary)
        let bin = std::env::temp_dir().join(format!("taut_fuzz_all_{}", pid));
        let mut opts = taut_llvm::llvm_aot::BuildOptions::default();
        opts.opt_level = "O0".into();
        opts.apply_verified_mir(&rep.mir);
        let (_art, aot_out) = taut_llvm::llvm_aot::compile_and_run_for_test(&prog, &bin, &opts).unwrap();
        let aot_stdout = String::from_utf8_lossy(&aot_out.stdout);
        assert!(
            aot_out.status.success()
                && aot_stdout.contains(&format!("main() => {}", jit_res))
                && aot_stdout.contains("live_objects=0"),
            "LLVM AOT mismatch in combined fuzz: expected {}, got {}",
            jit_res,
            aot_stdout
        );

        // Backend 3: Full LLVM Wasm32 in Node.js V8 + Perceus live_objects == 0 (all 8 cases in 1 wasm module)
        if has_wasm {
            let wasm_p = std::env::temp_dir().join(format!("taut_fuzz_all_{}.wasm", pid));
            taut_llvm::wasm_llvm::compile_program_to_wasm32_llvm(&prog, &wasm_p, &opts).unwrap();
            let js = format!(
                "const fs=require('fs');(async()=>{{const {{instance}}=await WebAssembly.instantiate(fs.readFileSync({:?}),{{}});const r=instance.exports.main();const l=instance.exports.taut_wasm_live_objects();console.log(Number(r)+','+Number(l));}})();",
                wasm_p.to_string_lossy()
            );
            let wout = std::process::Command::new("node").args(["-e", &js]).output().unwrap();
            let _ = std::fs::remove_file(&wasm_p);
            let ws = String::from_utf8_lossy(&wout.stdout);
            assert_eq!(
                ws.trim(),
                format!("{},0", jit_res),
                "Wasm32 mismatch in combined fuzz: expected {},0 got {}",
                jit_res,
                ws
            );
        }
    }

    #[test]
    fn jit_arena_keeps_all_colocated_functions_within_arm64_bl_range() {
        // Build a program with 64 functions calling each other to verify `ArenaMemoryProvider`
        // keeps every `Linkage::Export` symbol within a single contiguous < 64 MiB arena
        // (strictly inside AArch64's ±128 MiB `Reloc::Arm64Call` BL limit).
        let mut src = String::new();
        src.push_str("pub fn f0(x Int) Int { x + 1 }\n");
        for i in 1..64 {
            src.push_str(&format!("pub fn f{}(x Int) Int {{ f{}(x) + 1 }}\n", i, i - 1));
        }
        src.push_str("pub fn main() Int { f63(0) }\n");
        let prog = taut_syntax::parse(&src).unwrap();
        let jit = JitProgram::compile(&prog).expect("JIT compile must succeed");
        let mut min_addr = usize::MAX;
        let mut max_addr = 0usize;
        for name in &jit.compiled_fns {
            let addr = *jit.func_ptrs.get(name).unwrap();
            min_addr = min_addr.min(addr);
            max_addr = max_addr.max(addr);
        }
        let span = max_addr - min_addr;
        assert!(
            span < 64 * 1024 * 1024,
            "expected all JIT functions within 64 MiB contiguous arena (< 128 MiB Arm64Call limit), got span={} bytes",
            span
        );
        assert_eq!(jit.call_0("main").unwrap(), 64);
    }

    #[test]
    fn jit_drop_frees_arena_without_unbounded_vmem_growth() {
        // Run VSZ growth check in an isolated subprocess so concurrent tests in the same
        // `cargo test` binary (which allocate 16 MiB stack threads, LLVM modules, and other
        // 64 MiB JIT arenas in parallel) cannot pollute this process's virtual memory delta.
        #[cfg(unix)]
        if std::env::var("TAUT_JIT_VMEM_ISOLATED").ok().as_deref() != Some("1") {
            let exe = std::env::current_exe().expect("locate current test executable");
            let out = std::process::Command::new(exe)
                .env("TAUT_JIT_VMEM_ISOLATED", "1")
                .args([
                    "--exact",
                    "tests::jit_drop_frees_arena_without_unbounded_vmem_growth",
                    "--nocapture",
                ])
                .output()
                .expect("spawn isolated jit vmem subprocess");
            assert!(
                out.status.success(),
                "isolated jit_drop_frees_arena_without_unbounded_vmem_growth failed:\nstdout={}\nstderr={}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            return;
        }

        let src = "pub fn main() Int { 42 }\n";
        let prog = taut_syntax::parse(src).unwrap();

        #[cfg(unix)]
        let read_vsz_rss_kib = || -> Option<(u64, u64)> {
            let out = std::process::Command::new("ps")
                .args(["-o", "vsz=,rss=", "-p", &std::process::id().to_string()])
                .output()
                .ok()?;
            let text = String::from_utf8_lossy(&out.stdout);
            let mut parts = text.split_whitespace();
            let vsz = parts.next()?.parse::<u64>().ok()?;
            let rss = parts.next()?.parse::<u64>().ok()?;
            Some((vsz, rss))
        };

        #[cfg(unix)]
        unsafe extern "C" {
            fn getpagesize() -> i32;
            fn msync(addr: *mut std::ffi::c_void, len: usize, flags: i32) -> i32;
        }
        #[cfg(unix)]
        const UNIX_MS_ASYNC: i32 = 1;
        #[cfg(unix)]
        const UNIX_ENOMEM: i32 = 12;

        // 1. Direct OS-kernel proof on EVERY single compile/run/drop cycle that
        //    `JitProgram::drop` synchronously releases the `Arc<JitModuleArena>` and unmaps its
        //    64 MiB `ArenaMemoryProvider` (`munmap`): on POSIX (macOS + Linux),
        //    `msync(page, page_size, MS_ASYNC)` succeeds while mapped and fails with `ENOMEM`
        //    immediately after `munmap`!
        let compile_run_drop_and_verify_unmap = |phase: &str, iter: usize| {
            let jit = JitProgram::compile(&prog)
                .unwrap_or_else(|e| panic!("{} iter {} JIT compile failed: {:?}", phase, iter, e));
            assert_eq!(jit.call_0("main").unwrap(), 42);
            let arena_weak = std::sync::Arc::downgrade(&jit.arena);
            #[cfg(unix)]
            let (page_ptr, page_size) = {
                let fn_addr = *jit.func_ptrs.get("main").expect("main func_ptr");
                let ps = unsafe { getpagesize() } as usize;
                let aligned = (fn_addr & !(ps - 1)) as *mut std::ffi::c_void;
                let rc_live = unsafe { msync(aligned, ps, UNIX_MS_ASYNC) };
                assert_eq!(
                    rc_live, 0,
                    "{} iter {}: expected live JIT code page {:p} to be mapped before drop",
                    phase, iter, aligned
                );
                (aligned, ps)
            };
            drop(jit);
            assert_eq!(
                arena_weak.strong_count(),
                0,
                "{} iter {}: JitProgram::drop left a live Arc<JitModuleArena> reference!",
                phase,
                iter
            );
            #[cfg(unix)]
            {
                let rc_dead = unsafe { msync(page_ptr, page_size, UNIX_MS_ASYNC) };
                let err = std::io::Error::last_os_error();
                assert!(
                    rc_dead != 0 && err.raw_os_error() == Some(UNIX_ENOMEM),
                    "{} iter {}: expected JIT arena page {:p} to be unmapped (ENOMEM) immediately after drop, got rc={} err={:?}",
                    phase,
                    iter,
                    page_ptr,
                    rc_dead,
                    err
                );
            }
        };

        #[cfg(unix)]
        let before_all = read_vsz_rss_kib();

        // 2. Two-phase bounded VSZ + RSS verification across 48 full compile/run/drop cycles
        //    (each individually verified unmapped via `msync == ENOMEM` above):
        //    - Phase 1 (16 cycles): warms Cranelift + OS allocator lazy virtual regions.
        //    - Phase 2 (32 cycles): would leak `32 * 64 MiB = 2,048 MiB` of VSZ if
        //      `JitProgram::drop` did not call `JITModule::free_memory()`.
        //      On macOS 15 ARM64, `libmalloc` lazily reserves up to ~274 MiB of one-time
        //      MALLOC_MEDIUM/SMALL/TINY virtual zones (plateauing at ~411,068,xxx KiB) and may
        //      defer the entire ~265–274 MiB (`271,360 KiB`) reservation until Phase 2.
        //      A `< 512 MiB` steady-state VSZ bound keeps a 4x safety margin against a real
        //      2,048 MiB arena leak (alongside 48/48 exact OS-kernel `msync == ENOMEM` proofs)
        //      while remaining immune to `libmalloc`'s deferred zone reservation timing.
        for i in 0..16 {
            compile_run_drop_and_verify_unmap("phase1", i);
        }

        #[cfg(unix)]
        let after_phase1 = read_vsz_rss_kib();

        for i in 0..32 {
            compile_run_drop_and_verify_unmap("phase2", i);
        }

        #[cfg(unix)]
        if let (Some((vsz0, _)), Some((vsz1, rss1)), Some((vsz2, rss2))) =
            (before_all, after_phase1, read_vsz_rss_kib())
        {
            let steady_vsz_kib = vsz2.saturating_sub(vsz1);
            let steady_rss_kib = rss2.saturating_sub(rss1);
            let total_vsz_kib = vsz2.saturating_sub(vsz0);
            assert!(
                steady_vsz_kib < 512 * 1024,
                "steady-state 32 JitProgram drop cycles grew virtual memory by {} KiB (phase1={} KiB, phase2={} KiB; expected < 512 MiB vs 2048 MiB if leaked)",
                steady_vsz_kib,
                vsz1,
                vsz2
            );
            assert!(
                steady_rss_kib < 64 * 1024,
                "steady-state 32 JitProgram drop cycles grew RSS by {} KiB (phase1={} KiB, phase2={} KiB)",
                steady_rss_kib,
                rss1,
                rss2
            );
            assert!(
                total_vsz_kib < 512 * 1024,
                "total 48 JitProgram drop cycles grew virtual memory by {} KiB (init={} KiB, final={} KiB; expected < 512 MiB vs 3072 MiB if leaked)",
                total_vsz_kib,
                vsz0,
                vsz2
            );
        }
    }

    #[test]
    fn jit_drop_keeps_arena_alive_while_background_thread_and_sched_task_run() {
        let _perceus_guard = PERCEUS_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        perceus::reset_stats();
        let src = r#"
pub fn spawn_bg(ready_ch Int, release_ch Int) Int {
    thread_spawn(|| {
        chan_send(ready_ch, 1)
        let _ = chan_recv(release_ch)
        42
    })
}

pub fn spawn_sched(ready_ch Int, release_ch Int) Int {
    task_spawn(|| {
        chan_send(ready_ch, 2)
        let _ = chan_recv(release_ch)
        99
    })
}
"#;
        let prog = taut_syntax::parse(src).unwrap();
        let jit = JitProgram::compile(&prog).expect("JIT compile bg tasks");
        let arena_weak = std::sync::Arc::downgrade(&jit.arena);
        let ready_ch = systems::taut_chan_new(0);
        let release_ch = systems::taut_chan_new(0);

        let th_os = jit
            .call_2("spawn_bg", ready_ch, release_ch)
            .expect("spawn_bg");
        let th_sched = jit
            .call_2("spawn_sched", ready_ch, release_ch)
            .expect("spawn_sched");

        // Deterministically wait until BOTH the OS thread and M:N scheduler task have
        // entered their JIT-compiled closures and are blocked on `release_ch`.
        let r1 = systems::taut_chan_recv(ready_ch);
        perceus::taut_rc_dec(r1);
        let r2 = systems::taut_chan_recv(ready_ch);
        perceus::taut_rc_dec(r2);

        // Drop `JitProgram` while BOTH background workers are provably alive inside JIT code.
        drop(jit);
        assert!(
            arena_weak.upgrade().is_some(),
            "JIT arena must stay alive while spawned background thread/task still run"
        );

        // Release both workers after `drop(jit)` and the liveness assertion have completed.
        assert_eq!(systems::taut_chan_send(release_ch, 1), 1);
        assert_eq!(systems::taut_chan_send(release_ch, 2), 1);

        let res_os = systems::taut_thread_join(th_os);
        let res_sched = systems::taut_sched_join(th_sched);
        assert_eq!(res_os, 42, "OS thread must complete safely after JitProgram::drop");
        assert_eq!(res_sched, 99, "M:N sched task must complete safely after JitProgram::drop");

        perceus::taut_rc_dec(ready_ch);
        perceus::taut_rc_dec(release_ch);

        // Both `taut_thread_join` and `taut_sched_join` synchronize-with `_jit_guard` drop,
        // so the arena must be released immediately with zero sleeps.
        assert!(
            arena_weak.upgrade().is_none(),
            "JIT arena must be freed once both JitProgram and all background tasks finish"
        );
        assert_eq!(
            perceus::snapshot_stats().live_objects,
            0,
            "background thread/sched closures must leave 0 leaked Perceus objects"
        );
    }
}
