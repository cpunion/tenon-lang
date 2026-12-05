//! 3-way Differential Parity & Memory-Safety Suite for Unified Typed SSA Lowered-IR:
//!   LoweredModule Reference Interpreter == Cranelift JIT Emitter == LLVM AOT Emitter
//!
//! Verifies identical return values, zero Perceus RC leaks (`live_objects == 0`), stack
//! promotion for POD records, Last-Use Move RC elision, and FIP drop-reuse (`taut_rc_drop_reuse`).

use taut_codegen::jit_compile_and_run_lowered;
use taut_llvm::{compile_and_run_lowered_aot, emit_llvm_ir_from_lowered};
use taut_lower::lower_interfaces::prepare_program_for_codegen_with_mir;
use taut_lower::ssa_ir::{
    LoweredValue, eval_lowered_module, lower_to_ssa_ir, verify_lowered_module,
};
use taut_lower::{LayoutTable, OwnershipPlan};
use taut_mir::{MirProofHints, lower_program_to_ssa_mir};
use taut_syntax::parse;
use taut_verify::check_program;

fn build_lowered(src: &str) -> taut_lower::LoweredModule {
    let prog = parse(src).expect("parse program");
    let report = check_program(&prog);
    assert!(
        report.ok,
        "program must verify cleanly: {:?}",
        report.diagnostics
    );
    let prepared = prepare_program_for_codegen_with_mir(&prog, Some(&report.mir), |_| Ok(()))
        .expect("prepare program");
    let hints = MirProofHints {
        proved_safe_indices: report.mir.proved_safe_indices.clone(),
        proved_no_overflow: report.mir.proved_no_overflow.clone(),
        stack_promotable_vars: report.mir.stack_promotable_vars.clone(),
        arena_verified_fns: report.mir.arena_verified_fns.clone(),
        fip_verified_fns: report.mir.fip_verified_fns.clone(),
    };
    let mir = lower_program_to_ssa_mir(&prepared.program, &hints);
    let layouts = LayoutTable::compute(&prepared);
    let ownership = OwnershipPlan::from_mir(Some(&report.mir), Some(&mir), &layouts);
    let lowered = lower_to_ssa_ir(&prepared, &mir, &layouts, &ownership);
    verify_lowered_module(&lowered).expect("LoweredModule must verify cleanly");
    lowered
}

fn assert_three_way_parity(
    module: &taut_lower::LoweredModule,
    entry: &str,
    args: &[i64],
    expected: i64,
) {
    let eval_args: Vec<LoweredValue> = args.iter().copied().map(LoweredValue::I64).collect();
    let (eval_val, eval_stats) =
        eval_lowered_module(module, entry, &eval_args).expect("reference interpreter");
    let eval_i64 = eval_val.as_i64().expect("i64 result");
    assert_eq!(eval_i64, expected, "interpreter mismatch for `{}`", entry);
    assert_eq!(
        eval_stats.live_objects, 0,
        "interpreter leaked objects in `{}`: {:?}",
        entry, eval_stats
    );

    let (jit_i64, jit_live) =
        jit_compile_and_run_lowered(module, entry, args).expect("Cranelift lowered JIT");
    assert_eq!(jit_i64, expected, "Cranelift JIT mismatch for `{}`", entry);
    assert_eq!(
        jit_live, 0,
        "Cranelift JIT leaked {} objects in `{}`",
        jit_live, entry
    );

    let (aot_i64, aot_live) =
        compile_and_run_lowered_aot(module, entry, args).expect("LLVM lowered AOT");
    assert_eq!(aot_i64, expected, "LLVM AOT mismatch for `{}`", entry);
    assert_eq!(
        aot_live, 0,
        "LLVM AOT leaked {} objects in `{}`",
        aot_live, entry
    );
}

#[test]
fn unified_ssa_ir_control_flow_loops_casts_and_calls_three_way_parity() {
    let src = r#"
pub pure fn clamp_u8(x Int) Int {
    let w = (x as UInt8) as Int
    if w > 100 {
        return 100
    }
    w
}

pub pure fn sum_clamped(n Int) Int {
    var acc = 0
    var i = 1
    while i <= n {
        acc = acc + clamp_u8(i * 30)
        i = i + 1
    }
    acc
}
"#;
    let module = build_lowered(src);
    assert!(
        module.fns.contains_key("clamp_u8") && module.fns.contains_key("sum_clamped"),
        "expected both fns lowered, skipped={:?}",
        module.skipped_reasons
    );
    // i=1 -> 30, i=2 -> 60, i=3 -> 90, i=4 -> 120->100, i=5 -> 150->100 => 380
    assert_three_way_parity(&module, "sum_clamped", &[5], 380);
    // i=9: 9*30=270 -> u8(14) -> 14!
    assert_three_way_parity(&module, "clamp_u8", &[270], 14);
}

#[test]
fn unified_ssa_ir_stack_promoted_pod_and_nested_rc_cow_and_fip_reuse() {
    let src = r#"
pub record Point {
    x Int
    y Int
}

pub record Pair {
    first Point
    second Point
}

pub pure fn pod_stack_sum(a Int, b Int) Int {
    let p = Point { x = a, y = b }
    p.x * 10 + p.y
}

pub pure fn make_pair(a Int, b Int) Pair {
    let p1 = Point { x = a, y = b }
    let p2 = Point { x = a + 1, y = b + 2 }
    Pair { first = p1, second = p2 }
}

pub pure fn nested_rc_pipeline(a Int, b Int) Int {
    let pair = make_pair(a, b)
    let kept = pair
    var updated = pair
    updated.first = Point { x = a + 100, y = b }
    let s1 = kept.first.x + kept.second.y
    let s2 = updated.first.x + updated.second.x
    s1 + s2
}

pub pure fn fip_rebuild(a Int, b Int) Int {
    let pair = make_pair(a, b)
    let p2 = Pair { first = pair.second, second = pair.first }
    p2.first.x * 10 + p2.second.y
}
"#;
    let module = build_lowered(src);
    assert!(
        module.fns.contains_key("pod_stack_sum")
            && module.fns.contains_key("nested_rc_pipeline")
            && module.fns.contains_key("fip_rebuild"),
        "expected all record fns lowered, skipped={:?}",
        module.skipped_reasons
    );

    // 1. POD stack promotion: ZERO heap allocations in interpreter and LLVM IR uses `alloca`!
    let pod_fn = &module.fns["pod_stack_sum"];
    assert!(
        pod_fn.stats.stack_promoted_allocs >= 1,
        "expected POD stack promotion in pod_stack_sum: {:?}",
        pod_fn.stats
    );
    let (_, pod_stats) = eval_lowered_module(
        &module,
        "pod_stack_sum",
        &[LoweredValue::I64(4), LoweredValue::I64(2)],
    )
    .unwrap();
    assert_eq!(pod_stats.heap_allocs, 0, "POD stack-promoted fn must do 0 heap allocs!");
    assert_eq!(pod_stats.stack_allocs, 1);
    assert_three_way_parity(&module, "pod_stack_sum", &[4, 2], 42);

    // Verify emitted LLVM IR contains stack `alloca i64, i64 3` for POD record!
    let llvm_ir = emit_llvm_ir_from_lowered(&module, "pod_stack_sum").unwrap();
    assert!(
        llvm_ir.contains("alloca i64, i64 3"),
        "expected stack-promoted alloca in LLVM IR:\n{}",
        llvm_ir
    );

    // 2. Nested RC record with shared COW update: kept.first.x=3, kept.second.y=9, updated.first.x=103, updated.second.x=4 => 119
    assert_three_way_parity(&module, "nested_rc_pipeline", &[3, 7], 119);

    // 3. FIP rebuild on heap RC record `Pair`:
    //    make_pair(10, 6) -> first=(10,6), second=(11,8) -> swapped first=(11,8), second=(10,6) -> 11*10 + 6 = 116
    let fip_fn = &module.fns["fip_rebuild"];
    assert!(
        fip_fn.stats.fip_reuses >= 1,
        "expected FIP drop-reuse optimization (`AllocReuseObj`) in fip_rebuild: {:?}",
        fip_fn.stats
    );
    let (_, fip_stats) = eval_lowered_module(
        &module,
        "fip_rebuild",
        &[LoweredValue::I64(10), LoweredValue::I64(6)],
    )
    .unwrap();
    assert!(
        fip_stats.fip_reuses >= 1,
        "expected runtime FIP drop-reuse hit in fip_rebuild: {:?}",
        fip_stats
    );
    assert_three_way_parity(&module, "fip_rebuild", &[10, 6], 116);
}

#[test]
fn unified_ssa_ir_tuples_payload_enums_and_phase_three_way_parity() {
    let src = r#"
pub record BoxedPair {
    a Int
    b Int
}

pub enum Shape {
    Circle(Int)
    Rect(Int, Int)
}

pub pure fn make_tuple(x Int, y Int) (Int, BoxedPair) {
    let bp = BoxedPair { a = x + 1, b = y + 2 }
    (x * 3, bp)
}

pub pure fn eval_shape(s Shape) Int {
    match s {
        Circle(r) => r * r
        Rect(w, h) => w * h
    }
}

pub pure fn tuple_enum_phase_pipeline(x Int, y Int) Int {
    let (k, bp) = make_tuple(x, y)
    var acc = k
    phase(bp) {
        acc = acc + bp.a + bp.b
    }
    let s1 = if x > y { Shape.Circle(x) } else { Shape.Rect(x, y) }
    acc + eval_shape(s1)
}
"#;
    let module = build_lowered(src);
    assert!(
        module.fns.contains_key("make_tuple")
            && module.fns.contains_key("eval_shape")
            && module.fns.contains_key("tuple_enum_phase_pipeline"),
        "expected tuple/enum/phase fns lowered, skipped={:?}",
        module.skipped_reasons
    );
    // x=5, y=3 -> k=15, bp=(6,5) -> acc=26, Circle(5)=25 -> 51
    assert_three_way_parity(&module, "tuple_enum_phase_pipeline", &[5, 3], 51);
    // x=3, y=5 -> k=9, bp=(4,7) -> acc=20, Rect(3,5)=15 -> 35
    assert_three_way_parity(&module, "tuple_enum_phase_pipeline", &[3, 5], 35);
}
