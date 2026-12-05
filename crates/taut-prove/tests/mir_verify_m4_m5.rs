//! Milestone 4–5 MIR Verifier Positive & Negative Fail-Closed Regression Suite.
//!
//! Exercises ALL 5 Milestone 4–5 capabilities directly over `taut-mir` CFG + Z3 SMT:
//! 1. Nested records + record `where` invariants
//! 2. Payload-bearing algebraic `enum` ADTs & tag-discriminated `match`
//! 3. `List[T]` length tracking & Fail-Closed bounds-safe indexing (`0 <= idx < len`)
//! 4. IEEE-754 `Float` / `Float32` SMT FP verification (Fail-Closed on `NaN`/`Inf`/`0.0`)
//! 5. Self-recursive `pure fn` with well-founded `@verify.decreases` termination & `inout` + `old(...)`

use taut_prove::{MirVerifyOutcome, verify_program_via_mir_m5};
use taut_syntax::parse;

#[test]
fn mir_m5_nested_records_and_where_invariants() {
    let src = r#"
pub record SpanRange {
    lo Int
    hi Int
    where lo >= 0 && lo <= hi && hi <= 1000000
}

pub record Window {
    span SpanRange
    weight Int where self >= 1
}

pub pure fn window_width_ok(w Window) Int
    ensures result >= 0 && result <= 1000000
{
    w.span.hi - w.span.lo
}

pub pure fn make_valid_window(a Int, b Int) Window
    requires a >= 0 && a <= b && b <= 1000
    ensures result.span.hi >= result.span.lo
{
    let s = SpanRange { lo = a, hi = b }
    Window { span = s, weight = 1 }
}

pub pure fn make_invalid_window_refuted(a Int, b Int) Window
    requires a >= 0 && b >= 0
{
    let s = SpanRange { lo = a, hi = b }
    Window { span = s, weight = 1 }
}
"#;
    let prog = parse(src).expect("parse nested records");
    let rep = verify_program_via_mir_m5(&prog);
    assert_eq!(
        rep.outcome_of("window_width_ok"),
        Some(&MirVerifyOutcome::Proved),
        "window_width_ok must prove via nested record where invariant: {:?}",
        rep.outcome_of("window_width_ok")
    );
    assert_eq!(
        rep.outcome_of("make_valid_window"),
        Some(&MirVerifyOutcome::Proved),
        "make_valid_window must prove: {:?}",
        rep.outcome_of("make_valid_window")
    );
    assert!(
        matches!(
            rep.outcome_of("make_invalid_window_refuted"),
            Some(MirVerifyOutcome::Refuted { .. })
        ),
        "make_invalid_window_refuted MUST fail closed with Refuted: {:?}",
        rep.outcome_of("make_invalid_window_refuted")
    );
}

#[test]
fn mir_m5_enum_adt_payload_match() {
    let src = r#"
pub enum Shape {
    Circle(Int)
    Rect(Int, Int)
    Empty
}

pub pure fn bounded_metric_ok(s Shape) Int
    ensures result >= 0
{
    match s {
        Shape.Circle(r) => if r >= 0 { r } else { 0 }
        Shape.Rect(w, h) => if w >= 0 && h >= 0 && w <= 1000 && h <= 1000 { w + h } else { 0 }
        Shape.Empty => 0
    }
}

pub pure fn construct_and_match_ok(v Int) Int
    requires v >= 1 && v <= 100
    ensures result == v + 1
{
    let s = Shape.Circle(v)
    match s {
        Shape.Circle(r) => r + 1
        Shape.Rect(w, _) => w
        Shape.Empty => 0
    }
}

pub pure fn buggy_enum_match_refuted(s Shape) Int
    ensures result >= 1
{
    match s {
        Shape.Circle(r) => if r >= 1 { r } else { 1 }
        Shape.Rect(w, _) => if w >= 1 { w } else { 1 }
        Shape.Empty => 0
    }
}
"#;
    let prog = parse(src).expect("parse enum ADT");
    let rep = verify_program_via_mir_m5(&prog);
    assert_eq!(
        rep.outcome_of("bounded_metric_ok"),
        Some(&MirVerifyOutcome::Proved),
        "bounded_metric_ok: {:?}",
        rep.outcome_of("bounded_metric_ok")
    );
    assert_eq!(
        rep.outcome_of("construct_and_match_ok"),
        Some(&MirVerifyOutcome::Proved),
        "construct_and_match_ok: {:?}",
        rep.outcome_of("construct_and_match_ok")
    );
    assert!(
        matches!(
            rep.outcome_of("buggy_enum_match_refuted"),
            Some(MirVerifyOutcome::Refuted { .. })
        ),
        "buggy_enum_match_refuted MUST be Refuted: {:?}",
        rep.outcome_of("buggy_enum_match_refuted")
    );
}

#[test]
fn mir_m5_list_bounds_and_literal_indexing() {
    let src = r#"
pub pure fn safe_list_get(xs List[Int], i Int) Int
    requires 0 <= i && i < len(xs)
{
    xs[i]
}

pub pure fn literal_list_second() Int
    ensures result == 20
{
    let xs = [10, 20, 30]
    xs[1]
}

pub pure fn unsafe_list_get_refuted(xs List[Int], i Int) Int
    requires 0 <= i && i <= len(xs)
{
    xs[i]
}
"#;
    let prog = parse(src).expect("parse list bounds");
    let rep = verify_program_via_mir_m5(&prog);
    assert_eq!(
        rep.outcome_of("safe_list_get"),
        Some(&MirVerifyOutcome::Proved),
        "safe_list_get: {:?}",
        rep.outcome_of("safe_list_get")
    );
    assert_eq!(
        rep.outcome_of("literal_list_second"),
        Some(&MirVerifyOutcome::Proved),
        "literal_list_second: {:?}",
        rep.outcome_of("literal_list_second")
    );
    assert!(
        matches!(
            rep.outcome_of("unsafe_list_get_refuted"),
            Some(MirVerifyOutcome::Refuted { .. })
        ),
        "unsafe_list_get_refuted MUST refute out-of-bounds `i == len(xs)`: {:?}",
        rep.outcome_of("unsafe_list_get_refuted")
    );
}

#[test]
fn mir_m5_ieee754_float_soundness_and_fail_closed_nan() {
    let src = r#"
pub pure fn bounded_float_add_ok(x Float, y Float) Float
    requires is_finite(x) && is_finite(y) && x >= 0.0 && x <= 10.0 && y >= 0.0 && y <= 10.0
    ensures is_finite(result) && result >= 0.0 && result <= 20.0
{
    x + y
}

pub pure fn safe_float_div_ok(x Float, d Float) Float
    requires is_finite(x) && is_finite(d) && x >= 0.0 && x <= 10.0 && d >= 1.0 && d <= 10.0
{
    x / d
}

pub pure fn safe_float_half_ok(x Float) Float
    requires is_finite(x) && x >= 0.0 && x <= 10.0
    ensures is_finite(result) && result >= 0.0 && result <= 5.0
{
    x / 2.0
}

pub pure fn bounded_float32_sub_ok(a Float32, b Float32) Float32
    requires is_finite(a) && is_finite(b) && a >= 1.0 && a <= 8.0 && b >= 0.0 && b <= 1.0
    ensures is_finite(result) && result >= 0.0 && result <= 8.0
{
    a - b
}

pub pure fn unguarded_float_nan_refuted(x Float) Float
    ensures is_finite(result)
{
    x + 1.0
}

pub pure fn unguarded_float_div_zero_refuted(x Float, d Float) Float
    requires is_finite(x) && is_finite(d)
{
    x / d
}
"#;
    let prog = parse(src).expect("parse float m5");
    let rep = verify_program_via_mir_m5(&prog);
    assert_eq!(
        rep.outcome_of("bounded_float_add_ok"),
        Some(&MirVerifyOutcome::Proved),
        "bounded_float_add_ok: {:?}",
        rep.outcome_of("bounded_float_add_ok")
    );
    assert_eq!(
        rep.outcome_of("safe_float_div_ok"),
        Some(&MirVerifyOutcome::Proved),
        "safe_float_div_ok: {:?}",
        rep.outcome_of("safe_float_div_ok")
    );
    assert_eq!(
        rep.outcome_of("safe_float_half_ok"),
        Some(&MirVerifyOutcome::Proved),
        "safe_float_half_ok: {:?}",
        rep.outcome_of("safe_float_half_ok")
    );
    assert_eq!(
        rep.outcome_of("bounded_float32_sub_ok"),
        Some(&MirVerifyOutcome::Proved),
        "bounded_float32_sub_ok: {:?}",
        rep.outcome_of("bounded_float32_sub_ok")
    );
    assert!(
        matches!(
            rep.outcome_of("unguarded_float_nan_refuted"),
            Some(MirVerifyOutcome::Refuted { .. })
        ),
        "unguarded_float_nan_refuted MUST refute NaN/Inf: {:?}",
        rep.outcome_of("unguarded_float_nan_refuted")
    );
    assert!(
        matches!(
            rep.outcome_of("unguarded_float_div_zero_refuted"),
            Some(MirVerifyOutcome::Refuted { .. })
        ),
        "unguarded_float_div_zero_refuted MUST refute d == 0.0: {:?}",
        rep.outcome_of("unguarded_float_div_zero_refuted")
    );
}

#[test]
fn mir_m5_recursive_decreases_and_inout_old_snapshots() {
    let src = r#"
pub record Counter {
    val Int
}

@decreases(n)
pub pure fn sum_to_ok(n Int) Int
    requires n >= 0 && n <= 1000
    ensures result >= n && result <= n * 1000
{
    if n == 0 {
        0
    } else {
        n + sum_to_ok(n - 1)
    }
}

@decreases(n)
pub pure fn bad_non_decreasing_refuted(n Int) Int
    requires n >= 0 && n <= 100
{
    if n == 0 {
        0
    } else {
        bad_non_decreasing_refuted(n)
    }
}

pub pure fn rec_without_decreases_unsupported(n Int) Int
    requires n >= 0
{
    if n == 0 { 0 } else { rec_without_decreases_unsupported(n - 1) }
}

pub fn bump_counter_ok(inout c Counter, delta Int) Int
    requires delta >= 1 && delta <= 100 && c.val >= 0 && c.val <= 1000
    ensures c.val == old(c.val) + delta && result == c.val
{
    c.val = c.val + delta
    c.val
}

pub fn bump_counter_buggy_refuted(inout c Counter, delta Int) Int
    requires delta >= 1 && delta <= 100 && c.val >= 0 && c.val <= 1000
    ensures c.val == old(c.val) + delta
{
    c.val = c.val + delta - 1
    c.val
}
"#;
    let prog = parse(src).expect("parse recursion & inout");
    let rep = verify_program_via_mir_m5(&prog);
    assert_eq!(
        rep.outcome_of("sum_to_ok"),
        Some(&MirVerifyOutcome::Proved),
        "sum_to_ok: {:?}",
        rep.outcome_of("sum_to_ok")
    );
    assert!(
        matches!(
            rep.outcome_of("bad_non_decreasing_refuted"),
            Some(MirVerifyOutcome::Refuted { .. })
        ),
        "bad_non_decreasing_refuted MUST refute non-decreasing measure: {:?}",
        rep.outcome_of("bad_non_decreasing_refuted")
    );
    assert!(
        matches!(
            rep.outcome_of("rec_without_decreases_unsupported"),
            Some(MirVerifyOutcome::Unsupported(_))
        ),
        "rec_without_decreases_unsupported MUST fail closed with Unsupported: {:?}",
        rep.outcome_of("rec_without_decreases_unsupported")
    );
    assert_eq!(
        rep.outcome_of("bump_counter_ok"),
        Some(&MirVerifyOutcome::Proved),
        "bump_counter_ok: {:?}",
        rep.outcome_of("bump_counter_ok")
    );
    assert!(
        matches!(
            rep.outcome_of("bump_counter_buggy_refuted"),
            Some(MirVerifyOutcome::Refuted { .. })
        ),
        "bump_counter_buggy_refuted MUST refute off-by-one inout postcondition: {:?}",
        rep.outcome_of("bump_counter_buggy_refuted")
    );
}
