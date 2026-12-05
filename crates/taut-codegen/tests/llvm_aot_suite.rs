use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;
use taut_llvm::llvm_aot::*;
use taut_syntax::*;

static PERCEUS_TEST_LOCK: Mutex<()> = Mutex::new(());
use taut_syntax::parse;

#[test]
fn llvm_aot_core_records_async_syscalls_and_interfaces_zero_leaks() {
    let src = r#"
pub type Year  = Int where 1 <= self && self <= 9999
pub type Month = Int where 1 <= self && self <= 12

pub pure fn is_leap_year(y Int) Bool {
    (y % 4 == 0 && y % 100 != 0) || (y % 400 == 0)
}

pub pure fn days_in_month(y Year, m Month) Int {
    match m {
        2 => if is_leap_year(y) { 29 } else { 28 }
        4 | 6 | 9 | 11 => 30
        _ => 31
    }
}

pub record Date {
    year  Year
    month Month
    day   Int where 1 <= self && self <= days_in_month(year, month)
}

pub fn shift_prev(inout d Date) {
    mutate d {
        d.year -= 1
        if d.month == 2 && d.day == 29 && !is_leap_year(d.year) {
            d.day = 28
        }
    }
}

pub async fn async_add(v Int) Int {
    let a = await yield_val(v + 5)
    let b = await yield_val(a + 7)
    b
}

pub record Msg { tag Text, body Text }

pub enum BoxVal {
    BEmpty
    BMsg(Msg)
    BList(List[Msg])
}

pub fn build_msg(t Text, b Text) Msg {
    Msg { tag = "[" ++ t ++ "]", body = b }
}

pub interface Greeter {
    pure fn greet(self, who Text) Text
}

pub interface Accumulator {
    fn add(inout self, delta Int) Int
    pure fn current(self) Int
}

pub record EnGreeter { prefix Text }
pub record ZhGreeter { prefix Text }
impl Greeter for EnGreeter { pure fn greet(self, who Text) Text { self.prefix ++ " " ++ who } }
impl Greeter for ZhGreeter { pure fn greet(self, who Text) Text { self.prefix ++ ", " ++ who } }

pub record Counter { val Int }
impl Accumulator for Counter {
    fn add(inout self, delta Int) Int { self.val += delta; self.val }
    pure fn current(self) Int { self.val }
}

pub pure fn run_static[T Greeter](g T, name Text) Text { g.greet(name) }
pub pure fn run_dyn(g dyn Greeter, name Text) Text { g.greet(name) }

pub fn main() Int {
    // 1. Records, mutate, Date.parse, stackless async
    var d Date = Date { year = 2024, month = 2, day = 29 }
    shift_prev(d)
    assert d.year == 2023 && d.day == 28
    let ok_day = match Date.parse(2024, 2, 29) { Ok(dt) => dt.day Err(c) => -c }
    let bad_m = match Date.parse(2024, 13, 1) { Ok(dt) => dt.day Err(c) => -c }
    assert ok_day == 29 && bad_m == -2
    let ar = block_on(async_add(10))
    assert ar == 22

    // 2. Lists, enums, text slicing, core syscalls
    var xs List[Msg] = []
    xs = push(xs, build_msg("OK", "hello taut"))
    let bv = BList(xs)
    let out = match bv {
        BList(items) => { let m = items[0]; m.tag ++ " " ++ str_slice(m.body, 0, 5) }
        BMsg(m) => m.tag
        BEmpty => ""
    }
    assert out == "[OK] hello"

    // 3. Static monomorph & dyn vtable interfaces + COW
    let en = EnGreeter { prefix = "Hello" }
    let zh = ZhGreeter { prefix = "NiHao" }
    assert run_static(en, "Taut") == "Hello Taut"
    assert run_static(zh, "Taut") == "NiHao, Taut"
    var list List[dyn Greeter] = []
    list = push(list, en)
    list = push(list, zh)
    let b = buf_new()
    let _ = buf_push_str(b, run_dyn(list[0], "World"))
    let _ = buf_push_byte(b, 124)
    let _ = buf_push_str(b, list[1].greet("World"))
    let joined = buf_finish(b)
    assert joined == "Hello World|NiHao, World"
    var c dyn Accumulator = Counter { val = 10 }
    let c2 dyn Accumulator = c
    assert c.add(5) == 15 && c.current() == 15 && c2.current() == 10

    let _ = sys_write_stdout(out ++ "|" ++ joined ++ "\n")
    0
}
"#;
    let prog = parse(src).unwrap();
    let bin = std::env::temp_dir().join(format!("taut_llvm_core_test_{}", std::process::id()));
    let opts = BuildOptions {
        opt_level: "O3".into(),
        ..Default::default()
    };
    let (art, run) = compile_and_run_for_test(&prog, &bin, &opts).unwrap();
    assert!(art.binary_bytes > 4096);
    let stdout = String::from_utf8_lossy(&run.stdout);
    assert!(
        run.status.success(),
        "native LLVM core suite binary failed: stdout={} stderr={}",
        stdout,
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(stdout.trim(), "[OK] hello|Hello World|NiHao, World");
}

#[test]
fn llvm_aot_p0_expressiveness_zero_leaks() {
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
var f = 2.0
f += 1.5
f *= 2.0
f /= 3.5
assert f == 2.0
assert float_to_int(3.9) == 3
assert int_to_float(5) == 5.0
assert parse_float("1.25") == 1.25
assert !float_is_nan(f)

let g = make_greeter("hi ", 1)
assert g("taut") == "hi taut!"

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

var bits = 4
bits <<= 2
bits >>= 1
bits |= 3
bits &= 10
bits ^= 6
bits *= 3
bits /= 4
assert bits == 9

assert match try_chain_res(true) { Ok(v) => v Err(_) => -1 } == 20
assert match try_chain_res(false) { Ok(_) => "" Err(e) => e } == "fail:keep_me_rc"
assert match try_chain_opt(true) { Some(v) => v None => -1 } == 26
assert match try_chain_opt(false) { Some(_) => 1 None => 0 } == 0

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

let it Tree[Int] = Node(Node(Leaf(1), 2, Leaf(3)), 4, Leaf(5))
assert sum_tree(it) == 15
let tt Tree[Text] = Node(Leaf("ta"), "u", Leaf("t"))
assert join_tree(tt) == "taut"

let fs = f"{ts}={tf}"
assert fs == "abc=1.5"

let p1 = TagPt { x = 1, tag = "k" }
let p2 = TagPt { x = 1, tag = "k" }
let p3 = TagPt { x = 2, tag = "k" }
assert p1 == p2 && p1 != p3
42
}
"#;
    let prog = parse(src).unwrap();
    let bin = std::env::temp_dir().join(format!("taut_llvm_p0_test_{}", std::process::id()));
    let opts = BuildOptions {
        opt_level: "O1".into(),
        ..Default::default()
    };
    let (art, run) = compile_and_run_for_test(&prog, &bin, &opts).unwrap();
    assert!(art.binary_bytes > 4096);
    let stdout = String::from_utf8_lossy(&run.stdout);
    assert!(
        run.status.success(),
        "native LLVM P0 expressiveness binary failed: stdout={} stderr={}",
        stdout,
        String::from_utf8_lossy(&run.stderr)
    );
    assert!(stdout.contains("main() => 42"), "unexpected stdout: {}", stdout);
    assert!(stdout.contains("live_objects=0"), "leaked objects in LLVM AOT: {}", stdout);
}

#[test]
fn llvm_aot_systems_suite_simd_threads_tcp_zero_leaks() {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    let entry = repo_root.join("examples/systems_test.taut");
    let prog = load_program_with_imports(&entry).unwrap();

    let pid = std::process::id();
    let bin = std::env::temp_dir().join(format!("taut_llvm_systems_suite_{}", pid));
    let ir_path = std::env::temp_dir().join(format!("taut_llvm_systems_suite_{}.ll", pid));
    let opts = BuildOptions {
        opt_level: "O1".into(),
        emit_ll_path: Some(ir_path.clone()),
        ..Default::default()
    };
    let (art, run) = compile_and_run_for_test(&prog, &bin, &opts).unwrap();
    assert!(art.binary_bytes > 4096);

    let ir = fs::read_to_string(&ir_path).unwrap();
    let _ = fs::remove_file(&ir_path);
    assert!(
        ir.contains("<4 x float>")
            && ir.contains("@llvm.fma.v4f32")
            && ir.contains("@llvm.vector.reduce.fadd.v4f32"),
        "LLVM AOT must emit native SIMD vector IR for Float32x4"
    );
    assert!(ir.contains("<4 x double>"), "LLVM AOT must emit native SIMD vector IR for Float64x4");
    assert!(ir.contains("<16 x i8>"), "LLVM AOT must emit native SIMD vector IR for UInt8x16");

    let stdout = String::from_utf8_lossy(&run.stdout);
    assert!(
        run.status.success(),
        "native LLVM systems suite binary failed: stdout={} stderr={}",
        stdout,
        String::from_utf8_lossy(&run.stderr)
    );
    assert!(stdout.contains("main() => 1110"), "unexpected stdout: {}", stdout);
    assert!(stdout.contains("live_objects=0"), "leaked objects in LLVM AOT: {}", stdout);
}

#[test]
fn llvm_aot_and_jit_simd_f32x8_masks_operators_parity_zero_leaks() {
    let src = r#"
fn main() Int {
    let a = simd_f32x4_new(1.0 as Float32, 2.0 as Float32, 3.0 as Float32, 4.0 as Float32)
    let b = simd_f32x4_new(5.0 as Float32, 6.0 as Float32, 7.0 as Float32, 8.0 as Float32)
    let c = (a + b) * simd_f32x4_splat(2.0 as Float32) - a
    let s4 = simd_f32x4_reduce_sum(c) as Int

    let xs = [
        1.0 as Float32, 2.0 as Float32, 3.0 as Float32, 4.0 as Float32,
        5.0 as Float32, 6.0 as Float32, 7.0 as Float32, 8.0 as Float32
    ]
    let v8 = simd_f32x8_load(xs, 0)
    let w8 = simd_f32x8_from_halves(simd_f32x4_splat(1.0 as Float32), simd_f32x4_splat(2.0 as Float32))
    let f8 = simd_f32x8_fma(v8, w8, simd_f32x8_splat(1.0 as Float32))
    let sel8 = simd_f32x8_select(85, v8 + w8, f8)
    let d8 = simd_f32x8_dot(v8, w8) as Int
    let r8 = simd_f32x8_reduce_sum(sel8) as Int

    let txt = "012345\"789\\bcdef"
    let mq = simd_bytes_cmpeq_mask16(txt, 0, 34)
    let mb = simd_bytes_cmpeq_mask16(txt, 0, 92)
    let u = simd_u8x16_load_bytes(txt, 0)
    let mu = simd_u8x16_cmpeq_mask(u, 34)
    let ux = u ^ simd_u8x16_splat(0 as UInt8)
    let mv = simd_u8x16_cmpeq_vec_mask(u, ux)

    let tbl = simd_u8x16_load_bytes("ABCDEFGHIJKLMNOP", 0)
    var ib = bytes_filled(16, 255)
    ib = bytes_set(ib, 0, 15)
    ib = bytes_set(ib, 1, 0)
    let shuf = simd_u8x16_shuffle(tbl, simd_u8x16_load_bytes(ib, 0))
    let sh0 = simd_u8x16_lane(shuf, 0) as Int

    s4 + d8 + r8 + ctz(mq) + ctz(mb) + (if mu == mq { 1 } else { 0 }) + (if mv == 65535 { 1 } else { 0 }) + sh0
}
"#;
    let prog = parse(src).expect("parse failed");
    let rep = taut_verify::check_program(&prog);
    assert!(rep.ok, "verify failed: {:?}", rep.diagnostics);
    let jit_val = {
        let _guard = PERCEUS_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let before = taut_rt::perceus::snapshot_stats().live_objects;
        let engine = taut_codegen::jit::JitProgram::compile(&prog).expect("JIT compile failed");
        let v = engine.call_0("main").expect("JIT call_0 failed");
        let after = taut_rt::perceus::snapshot_stats().live_objects;
        assert_eq!(after - before, 0, "JIT leaked objects: {}", after - before);
        v
    };

    let pid = std::process::id();
    let bin = std::env::temp_dir().join(format!("taut_llvm_simd_f32x8_{}", pid));
    let ir_path = std::env::temp_dir().join(format!("taut_llvm_simd_f32x8_{}.ll", pid));
    let opts = BuildOptions {
        opt_level: "O2".into(),
        emit_ll_path: Some(ir_path.clone()),
        ..Default::default()
    };
    let (_art, run) = compile_and_run_for_test(&prog, &bin, &opts).unwrap();
    let ir = fs::read_to_string(&ir_path).unwrap();
    let _ = fs::remove_file(&ir_path);
    assert!(ir.contains("<8 x float>"), "LLVM AOT must emit <8 x float> IR");
    assert!(ir.contains("@llvm.fma.v8f32"), "LLVM AOT must emit @llvm.fma.v8f32");
    assert!(ir.contains("bitcast <16 x i1>"), "LLVM AOT must emit zero-alloc <16 x i1> -> i16 bitmask");
    assert!(ir.contains("select <8 x i1>"), "LLVM AOT must emit native vector select <8 x i1>");

    let stdout = String::from_utf8_lossy(&run.stdout);
    assert!(run.status.success(), "AOT failed: {}", String::from_utf8_lossy(&run.stderr));
    let expected = format!("main() => {}", jit_val);
    assert!(stdout.contains(&expected), "AOT/JIT mismatch: expected {}, got {}", expected, stdout);
    assert!(stdout.contains("live_objects=0"), "AOT leaked objects: {}", stdout);
}

#[test]
fn llvm_aot_bidirectional_c_ffi_and_header_gen() {
    let pid = std::process::id();
    let tmp = std::env::temp_dir();

    // Direction 1: Taut calls real C code (`--c-src`) passing `@ffi.packed` and `@ffi.repr(C)` struct pointers!
    let c_helper = tmp.join(format!("taut_ffi_helper_{}.c", pid));
    fs::write(
        &c_helper,
        r#"
#include <stddef.h>
#include <stdint.h>

typedef struct __attribute__((packed)) PackedHdr {
uint8_t ver;
uint16_t port;
uint32_t seq;
} PackedHdr;

typedef struct CPoint {
uint8_t tag;
int32_t x;
float y;
} CPoint;

int64_t c_mutate_and_verify(const PackedHdr* h, CPoint* p) {
if (sizeof(PackedHdr) != 7 || offsetof(PackedHdr, seq) != 3) return -1;
if (sizeof(CPoint) != 12 || offsetof(CPoint, x) != 4 || offsetof(CPoint, y) != 8) return -2;
p->x += (int32_t)h->seq;
return (int64_t)h->ver * 10000 + (int64_t)h->port + (int64_t)p->tag;
}
"#,
    )
    .unwrap();

    let taut_caller = parse(
        r#"
import std.ffi
@ffi.packed
pub record PackedHdr {
ver  UInt8
port UInt16
seq  UInt32
}

@ffi.repr(C)
pub record CPoint {
tag UInt8
x   Int32
y   Float32
}

extern "C" {
fn c_mutate_and_verify(h Ptr[PackedHdr], p MutPtr[CPoint]) Int64
}

pub fn main() Int {
let hdr = PackedHdr { ver = 4, port = 8080, seq = 100 }
var pt = CPoint { tag = 7, x = 23, y = 1.5 }
let res = unsafe {
    c_mutate_and_verify(ptr_of(hdr), mut_ptr_of(pt))
}
assert res == 48087
assert pt.x == 123
(res as Int) + (pt.x as Int)
}
"#,
    )
    .unwrap();

    let bin1 = tmp.join(format!("taut_ffi_caller_{}", pid));
    let opts1 = BuildOptions {
        opt_level: "O1".into(),
        extra_c_sources: vec![c_helper.clone()],
        ..Default::default()
    };
    let (_art1, run1) = compile_and_run_for_test(&taut_caller, &bin1, &opts1).unwrap();
    let _ = fs::remove_file(&c_helper);
    let out1 = String::from_utf8_lossy(&run1.stdout);
    assert!(
        run1.status.success(),
        "Taut -> C FFI binary failed: stdout={} stderr={}",
        out1,
        String::from_utf8_lossy(&run1.stderr)
    );
    assert!(out1.contains("main() => 48210"), "unexpected Taut->C output: {}", out1);
    assert!(out1.contains("live_objects=0"), "Taut->C leaked objects: {}", out1);

    // Direction 2: C calls Taut static library (`--lib static` + `--emit-header`) via `@ffi.export`!
    let taut_lib = parse(
        r#"
import std.ffi
@ffi.repr(C)
pub record CPoint {
tag UInt8
x   Int32
y   Float32
}

@ffi.export("tn_compute_point")
pub fn compute_point(p Ptr[CPoint], scale Int32) Int32 {
unsafe {
    let pt = ptr_read(p)
    pt.x * scale + (pt.tag as Int32)
}
}
"#,
    )
    .unwrap();

    let lib_path = tmp.join(format!("libtaut_export_{}.a", pid));
    let hdr_path = tmp.join(format!("taut_export_{}.h", pid));
    let opts2 = BuildOptions {
        opt_level: "O2".into(),
        output_kind: OutputKind::StaticLib,
        emit_header_path: Some(hdr_path.clone()),
        ..Default::default()
    };
    compile_with_options(&taut_lib, &lib_path, &opts2).unwrap();

    let hdr_text = fs::read_to_string(&hdr_path).unwrap();
    assert!(
        hdr_text.contains("typedef struct CPoint")
            && hdr_text.contains("extern int32_t tn_compute_point(const CPoint* p, int32_t scale);"),
        "unexpected generated C header:\n{}",
        hdr_text
    );

    let c_main = tmp.join(format!("taut_c_driver_{}.c", pid));
    let c_bin = tmp.join(format!("taut_c_driver_{}", pid));
    fs::write(
        &c_main,
        format!(
            r#"
#include <stdio.h>
#include "{}"

int main(void) {{
CPoint pt = {{ 5, 14, 2.5f }};
int32_t r = tn_compute_point(&pt, 3);
printf("c_to_taut=%d\n", r);
return r == 47 ? 0 : 1;
}}
"#,
            hdr_path.display()
        ),
    )
    .unwrap();

    let cc = Command::new("clang")
        .args([
            "-O2",
            c_main.to_str().unwrap(),
            lib_path.to_str().unwrap(),
            "-lm",
            "-o",
            c_bin.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        cc.status.success(),
        "clang linking libtaut_export.a failed: {}",
        String::from_utf8_lossy(&cc.stderr)
    );
    let run2 = run_c_driver_against_taut_lib_for_test(&taut_lib, &c_main, &c_bin, &opts2).unwrap();
    let _ = fs::remove_file(&c_main);
    let _ = fs::remove_file(&c_bin);
    let _ = fs::remove_file(&lib_path);
    let _ = fs::remove_file(&hdr_path);
    let out2 = String::from_utf8_lossy(&run2.stdout);
    assert!(
        run2.status.success() && out2.contains("c_to_taut=47"),
        "C -> Taut static library execution failed: status={:?} stdout={} stderr={}",
        run2.status,
        out2,
        String::from_utf8_lossy(&run2.stderr)
    );
}

#[test]
fn llvm_aot_dwarf_debug_info_emits_valid_metadata() {
    let mut prog = parse(
        r#"
pub fn add_pair(a Int, b Int) Int {
let s = a + b
s * 2
}

pub fn main() Int {
add_pair(10, 11)
}
"#,
    )
    .unwrap();
    prog.source_files.push("debug_demo.taut".into());

    let pid = std::process::id();
    let obj = std::env::temp_dir().join(format!("taut_llvm_dbg_{}.o", pid));
    let ir_path = std::env::temp_dir().join(format!("taut_llvm_dbg_{}.ll", pid));
    let opts = BuildOptions {
        opt_level: "O0".into(),
        debug_info: true,
        emit_ll_path: Some(ir_path.clone()),
        ..Default::default()
    };
    compile_with_options(&prog, &obj, &opts).unwrap();
    let ir = fs::read_to_string(&ir_path).unwrap();
    let _ = fs::remove_file(&ir_path);
    assert!(ir.contains("!DICompileUnit"), "missing !DICompileUnit in DWARF IR");
    assert!(ir.contains("!DIFile"), "missing !DIFile in DWARF IR");
    assert!(ir.contains("!DISubprogram"), "missing !DISubprogram in DWARF IR");
    assert!(ir.contains("!DILocation"), "missing !DILocation in DWARF IR");
    assert!(fs::metadata(&obj).unwrap().len() > 256, "expected valid DWARF .o object");
    let _ = fs::remove_file(&obj);
}

#[test]
fn llvm_aot_web_app_and_modules_demo_zero_leaks() {
    let repo_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let pid = std::process::id();

    let o1 = BuildOptions {
        opt_level: "O1".into(),
        ..Default::default()
    };

    // 1. Multi-package modules_demo/app (Go/glob/selective imports + comptime + typed macros)
    let mod_prog = taut_syntax::load_package(
        &repo_root.join("examples/modules_demo/app"),
        taut_syntax::LoadMode::Production,
    )
    .expect("modules_demo/app must load");
    let mod_bin = std::env::temp_dir().join(format!("taut_llvm_mod_{}", pid));
    let (_a1, run1) = compile_and_run_for_test(&mod_prog, &mod_bin, &o1).expect("modules_demo LLVM AOT build");
    let out1 = String::from_utf8_lossy(&run1.stdout);
    assert!(
        run1.status.success() && out1.contains("main() => 107"),
        "modules_demo AOT failed: stdout={} stderr={}",
        out1,
        String::from_utf8_lossy(&run1.stderr)
    );

    // 2. Metaprogramming Web Framework (examples/web_app: kqueue + HTTP/1.1 Keep-Alive + @get/@post + OpenAPI + JSON refinement)
    let web_prog = taut_syntax::load_package(
        &repo_root.join("examples/web_app"),
        taut_syntax::LoadMode::Production,
    )
    .expect("examples/web_app must load");
    let web_bin = std::env::temp_dir().join(format!("taut_llvm_web_{}", pid));
    let (_a2, run2) = compile_and_run_for_test(&web_prog, &web_bin, &o1).expect("examples/web_app LLVM AOT build");
    let out2 = String::from_utf8_lossy(&run2.stdout);
    assert!(
        run2.status.success()
            && out2.contains("main() => 200")
            && out2.contains("live_objects=0"),
        "web_app AOT failed: stdout={} stderr={}",
        out2,
        String::from_utf8_lossy(&run2.stderr)
    );
}

#[test]
fn llvm_aot_advanced_verification_unchecked_indexing_ghost_erasure_and_zero_leaks() {
    let repo_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let adv_path = repo_root.join("examples/refinements/advanced_verification.taut");
    let prog = taut_syntax::load_program_with_imports(&adv_path)
        .expect("advanced_verification.taut must load");
    let rep = taut_verify::check_program(&prog);
    assert!(
        rep.ok,
        "advanced_verification.taut must pass verification: {:?}",
        rep.diagnostics
    );
    assert!(
        rep.proved_safe_indices.len() >= 2,
        "expected >= 2 proved in-bounds indices, got {:?}",
        rep.proved_safe_indices
    );

    let pid = std::process::id();
    let bin = std::env::temp_dir().join(format!("taut_llvm_adv_ver_{}", pid));
    let ir_path = std::env::temp_dir().join(format!("taut_llvm_adv_ver_{}.ll", pid));
    let opts = BuildOptions {
        opt_level: "O1".into(),
        emit_ll_path: Some(ir_path.clone()),
        proved_safe_indices: rep.proved_safe_indices.clone(),
        ..Default::default()
    };
    let (_art, run) = compile_and_run_for_test(&prog, &bin, &opts).expect("advanced_verification LLVM AOT build");
    let ir = fs::read_to_string(&ir_path).unwrap();
    let _ = fs::remove_file(&ir_path);
    assert!(
        ir.contains("call i64 @__tn_list_get_unchecked("),
        "expected @__tn_list_get_unchecked call in LLVM IR"
    );
    assert!(
        ir.contains("call void @__tn_list_set_prim_unchecked("),
        "expected @__tn_list_set_prim_unchecked call in LLVM IR"
    );
    assert!(
        !ir.contains("nonneg_product"),
        "ghost lemma `nonneg_product` must be completely erased from LLVM IR"
    );

    let out = String::from_utf8_lossy(&run.stdout);
    assert!(
        run.status.success()
            && out.contains("main() => 102")
            && out.contains("live_objects=0"),
        "advanced_verification AOT failed: stdout={} stderr={}",
        out,
        String::from_utf8_lossy(&run.stderr)
    );
}

#[test]
fn llvm_aot_checked_overflow_flat_lists_mir_moves_and_xcompile_zero_leaks() {
    let prog = parse(r#"
pub type Small = Int where self >= 0 && self <= 1000

pub pure fn safe_add(a Small, b Small) Int {
    a + b
}

pub pure fn unchecked_add(a Int, b Int) Int {
    a + b
}

pub record Boxed {
    tag Int
    label Text
}

pub fn wrap_last_use(n Int) Boxed {
    let b = Boxed { tag = n, label = "taut-mir-move" }
    b
}

pub fn flat_int32_sum(n Int where self >= 1 && self <= 16) Int {
    var xs List[Int32] = list_filled(n, -3 as Int32)
    let copy = xs
    xs[0] = 10 as Int32
    xs = push(xs, 5 as Int32)
    var s = 0
    var i = 0
    while i < len(xs) {
        s = s + (xs[i] as Int)
        i += 1
    }
    s + (copy[0] as Int)
}

pub fn flat_float32_dot() Int {
    var a List[Float32] = [1.5 as Float32, 2.5 as Float32, 3.0 as Float32]
    a[1] = 4.0 as Float32
    a = push(a, 2.0 as Float32)
    let sum = (a[0] as Float) + (a[1] as Float) + (a[2] as Float) + (a[3] as Float)
    float_to_int(sum * 2.0)
}

pub fn main() Int {
    let s = safe_add(10, 20)
    let u = unchecked_add(10, 2)
    let b = wrap_last_use(100)
    let s32 = flat_int32_sum(4)
    let f32s = flat_float32_dot()
    // 42 + 100 + 3 + 21 = 166
    s + u + b.tag + s32 + f32s
}
"#)
    .unwrap();
    let rep = taut_verify::check_program(&prog);
    assert!(rep.ok, "verify failed: {:?}", rep.diagnostics);
    let ssa_mir = taut_mir::lower_program_to_ssa_mir(&prog, &rep.mir.to_mir_hints());
    let mir_txt = taut_mir::format_mir(&ssa_mir);
    assert!(mir_txt.contains("move.local $b"), "expected move.local $b in MIR:\n{}", mir_txt);

    let pid = std::process::id();
    let bin = std::env::temp_dir().join(format!("taut_llvm_ov_mir_{}", pid));
    let ir_path = std::env::temp_dir().join(format!("taut_llvm_ov_mir_{}.ll", pid));
    let mut opts = BuildOptions {
        opt_level: "O3".into(),
        emit_ll_path: Some(ir_path.clone()),
        checked_overflow: true,
        ..Default::default()
    };
    opts.apply_verified_mir(&rep.mir);
    opts.apply_ssa_mir(&ssa_mir);
    let (_art, run) = compile_and_run_for_test(&prog, &bin, &opts).expect("checked overflow + MIR AOT build");
    let ir = fs::read_to_string(&ir_path).unwrap();
    let _ = fs::remove_file(&ir_path);
    assert!(ir.contains("add nsw i64"), "expected `add nsw i64` for proved overflow-free `safe_add`");
    assert!(
        ir.contains("@llvm.sadd.with.overflow.i64"),
        "expected `@llvm.sadd.with.overflow.i64` for unproved `unchecked_add`"
    );
    assert!(
        ir.contains("@taut_flat_list_filled(i64") && ir.contains(", i64 4, ptr"),
        "expected 4-byte flat list allocation in IR"
    );
    assert!(
        ir.contains("load i32, ptr") && ir.contains("store i32"),
        "expected native 32-bit packed element load/store in IR"
    );
    let wrap_start = ir.find("@taut_fn_wrap_last_use(").expect("wrap_last_use IR");
    let wrap_end = ir[wrap_start..].find("\n}\n").unwrap() + wrap_start;
    let wrap_ir = &ir[wrap_start..wrap_end];
    assert!(
        !wrap_ir.contains("@__tn_rc_inc"),
        "expected Last-Use Move to eliminate @__tn_rc_inc in wrap_last_use:\n{}",
        wrap_ir
    );

    let out = String::from_utf8_lossy(&run.stdout);
    assert!(
        run.status.success() && out.contains("main() => 166") && out.contains("live_objects=0"),
        "checked overflow + MIR run failed: stdout={} stderr={}",
        out,
        String::from_utf8_lossy(&run.stderr)
    );

    // Cross-compile object emission test (`x86_64-unknown-linux-gnu`)
    let obj_path = std::env::temp_dir().join(format!("taut_xcompile_{}.o", pid));
    let mut xopts = BuildOptions {
        opt_level: "O2".into(),
        target_triple: Some("x86_64-unknown-linux-gnu".into()),
        ..Default::default()
    };
    xopts.apply_verified_mir(&rep.mir);
    compile_with_options(&prog, &obj_path, &xopts).expect("cross-compile x86_64-linux .o");
    assert!(fs::metadata(&obj_path).unwrap().len() > 100);
    let _ = fs::remove_file(&obj_path);
}

#[test]
fn llvm_aot_sqlite3_check_constraints_and_openssl_tls_zero_leaks() {
    let repo_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let pid = std::process::id();

    let (has_openssl, link_dirs, cert_path, key_path, gen_ok) =
        if let Ok(pc) = Command::new("pkg-config").args(["--libs-only-L", "openssl"]).output() {
            if pc.status.success() {
                let lflags = String::from_utf8_lossy(&pc.stdout);
                let dirs: Vec<String> = lflags
                    .split_whitespace()
                    .filter_map(|t| t.strip_prefix("-L").map(|s| s.to_string()))
                    .collect();
                let cp = std::env::temp_dir().join(format!("taut_tls_cert_{}.pem", pid));
                let kp = std::env::temp_dir().join(format!("taut_tls_key_{}.pem", pid));
                let ok = Command::new("openssl")
                    .args([
                        "req", "-x509", "-newkey", "rsa:2048", "-nodes",
                        "-keyout", &kp.to_string_lossy(),
                        "-out", &cp.to_string_lossy(),
                        "-days", "1", "-subj", "/CN=localhost",
                    ])
                    .output()
                    .is_ok_and(|o| o.status.success());
                (true, dirs, cp, kp, ok)
            } else {
                (false, vec![], PathBuf::new(), PathBuf::new(), false)
            }
        } else {
            (false, vec![], PathBuf::new(), PathBuf::new(), false)
        };

    // Combine real SQLite3 CHECK constraint verification + OpenSSL TLS 1.3 handshake into ONE native binary!
    let tls_imports = if has_openssl {
        "import std.net.tls\nimport std.net.http\nimport std.sync.sync\n"
    } else {
        ""
    };
    let tls_check = if has_openssl && gen_ok {
        format!(
            r#"
    let ver = tls.tls_openssl_version()
    let sctx = match tls.tls_server_context() {{ Ok(c) => c Err(_) => {{ return -11 }} }}
    match sctx.load_cert_key("{}", "{}") {{
        Ok(_) => {{}}
        Err(_) => {{ sctx.close(); return -12 }}
    }}
    let cctx = match tls.tls_client_context() {{ Ok(c) => c Err(_) => {{ sctx.close(); return -13 }} }}
    let lfd = net_tcp_listen("127.0.0.1:0")
    if lfd < 0 {{ cctx.close(); sctx.close(); return -14 }}
    let port = net_tcp_local_port(lfd)
    let srv = unsafe {{
        thread_spawn(|| {{
            let cfd = net_tcp_accept(lfd)
            if cfd < 0 {{ return -1 }}
            let served = match sctx.accept_fd(cfd) {{
                Ok(st) => {{
                    let n = tls.https_serve_stream(st, |req| http.http_ok("tls:" ++ req.path))
                    st.close()
                    n
                }}
                Err(_) => -1
            }}
            let _ = net_close(cfd)
            served
        }})
    }}
    let tls_ok = match tls.https_get_with_context(cctx, f"127.0.0.1:{{port}}", "localhost", "/secure") {{
        Ok(res) => if res.status == 200 && res.body == "tls:/secure" && ver > 0 {{ 1 }} else {{ -15 }}
        Err(_) => -16
    }}
    let srv_n = thread_join(srv)
    let _ = net_close(lfd)
    cctx.close()
    sctx.close()
    if tls_ok != 1 || srv_n != 1 {{ return tls_ok }}
"#,
            cert_path.to_string_lossy().replace('\\', "\\\\"),
            key_path.to_string_lossy().replace('\\', "\\\\")
        )
    } else {
        String::new()
    };

    let combined_src = format!(
        r#"
import std.db.sqlite
{tls_imports}

pub fn main() Int {{
    let db = match sqlite.sqlite_open(":memory:") {{
        Ok(d) => d
        Err(_) => {{ return -1 }}
    }}
    let ddl = sqlite.sql_create_table_ddl(
        "orders",
        ["id INTEGER PRIMARY KEY", "sym TEXT NOT NULL", "qty INTEGER NOT NULL", "px INTEGER NOT NULL"],
        ["qty > 0", "px >= 1"]
    )
    match db.exec(ddl) {{
        Ok(_) => {{}}
        Err(_) => {{ db.close(); return -2 }}
    }}
    let _ = db.exec("INSERT INTO orders(id, sym, qty, px) VALUES (1, 'BTC', 10, 50000);")
    let _ = db.exec("INSERT INTO orders(id, sym, qty, px) VALUES (2, 'ETH', 25, 3000);")
    let rejected = match db.exec("INSERT INTO orders(id, sym, qty, px) VALUES (3, 'BAD', -5, 100);") {{
        Ok(_) => 0
        Err(_) => 1
    }}
    let sum_qty = match db.query_int("SELECT SUM(qty) FROM orders;") {{
        Ok(v) => v
        Err(_) => -3
    }}
    let first_sym = match db.query_text("SELECT sym FROM orders WHERE id = 1;") {{
        Ok(s) => s
        Err(_) => ""
    }}
    db.close()
    if rejected != 1 || first_sym != "BTC" {{ return -99 }}
{tls_check}
    sum_qty
}}
"#,
        tls_imports = tls_imports,
        tls_check = tls_check
    );

    let tmp_tn = repo_root.join(format!("target/taut_sqlite_tls_test_{}.taut", pid));
    let _ = fs::create_dir_all(tmp_tn.parent().unwrap());
    fs::write(&tmp_tn, combined_src).unwrap();
    let prog = taut_syntax::load_program_with_imports(&tmp_tn).unwrap();
    let _ = fs::remove_file(&tmp_tn);
    let rep = taut_verify::check_program(&prog);
    assert!(rep.ok, "sqlite+tls test verify failed: {:?}", rep.diagnostics);

    let bin = std::env::temp_dir().join(format!("taut_llvm_sqlite_tls_{}", pid));
    let opts = BuildOptions {
        opt_level: "O1".into(),
        link_dirs,
        ..Default::default()
    };
    let (_art, run) = compile_and_run_for_test(&prog, &bin, &opts).expect("SQLite3+OpenSSL LLVM AOT link failed");
    if has_openssl && gen_ok {
        let _ = fs::remove_file(&cert_path);
        let _ = fs::remove_file(&key_path);
    }
    let out = String::from_utf8_lossy(&run.stdout);
    assert!(
        run.status.success() && out.contains("main() => 35") && out.contains("live_objects=0"),
        "SQLite3+OpenSSL AOT run failed: stdout={} stderr={}",
        out,
        String::from_utf8_lossy(&run.stderr)
    );
}

#[test]
fn llvm_aot_dogfood_matching_engine_and_taut_docgen_zero_leaks() {
    let repo_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let pid = std::process::id();

    // 1. Dogfood #1: Verified Limit-Order-Book Matching Engine + Const Range[LO,HI] + forall Array + @mem.fip + SQLite3
    let me_prog = taut_syntax::load_program_with_imports(
        &repo_root.join("examples/dogfood/matching_engine.taut"),
    )
    .expect("matching_engine.taut must load");
    let me_rep = taut_verify::check_program(&me_prog);
    assert!(me_rep.ok, "matching_engine verify failed: {:?}", me_rep.diagnostics);
    assert!(me_rep.mir.fip_verified_fns.contains("adjust_order_qty"));
    assert!(me_rep.mir.proved_safe_indices.len() >= 2);
    let me_bin = std::env::temp_dir().join(format!("taut_dogfood_me_{}", pid));
    let mut opts = BuildOptions {
        opt_level: "O1".into(),
        ..Default::default()
    };
    opts.apply_verified_mir(&me_rep.mir);
    let (_a1, run1) = compile_and_run_for_test(&me_prog, &me_bin, &opts).expect("matching_engine LLVM AOT build");
    let out1 = String::from_utf8_lossy(&run1.stdout);
    assert!(
        run1.status.success() && out1.contains("main() => 5730") && out1.contains("live_objects=0"),
        "matching_engine AOT run failed: stdout={} stderr={}",
        out1,
        String::from_utf8_lossy(&run1.stderr)
    );

    // 2. Dogfood #2: Self-hosting Taut API Documentation Generator (`taut_docgen.taut`)
    let doc_prog = taut_syntax::load_program_with_imports(
        &repo_root.join("examples/dogfood/taut_docgen.taut"),
    )
    .expect("taut_docgen.taut must load");
    let doc_rep = taut_verify::check_program(&doc_prog);
    assert!(doc_rep.ok, "taut_docgen verify failed: {:?}", doc_rep.diagnostics);
    let doc_bin = std::env::temp_dir().join(format!("taut_dogfood_doc_{}", pid));
    let mut doc_opts = BuildOptions {
        opt_level: "O1".into(),
        ..Default::default()
    };
    doc_opts.apply_verified_mir(&doc_rep.mir);
    let (_a2, run2) = compile_and_run_for_test(&doc_prog, &doc_bin, &doc_opts).expect("taut_docgen LLVM AOT build");
    let out2 = String::from_utf8_lossy(&run2.stdout);
    assert!(
        run2.status.success() && out2.contains("main() => 4") && out2.contains("live_objects=0"),
        "taut_docgen AOT run failed: stdout={} stderr={}",
        out2,
        String::from_utf8_lossy(&run2.stderr)
    );
}

#[test]
fn cross_gpu_link_bundle_uses_strictly_relative_paths_and_copies_local_headers() {
    let handle = std::thread::Builder::new()
        .stack_size(16 * 1024 * 1024)
        .spawn(|| {
            let repo_root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../..")
                .canonicalize()
                .unwrap();
            let srv_src = repo_root.join("examples/showcase/taut_llm_server.taut");
            let prog = taut_syntax::load_program_with_imports(&srv_src).expect("load pure-taut cross-platform llm server");
            let tmp_dir = std::env::temp_dir().join(format!("taut_bundle_test_{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&tmp_dir);
            std::fs::create_dir_all(&tmp_dir).unwrap();

            for (target_name, ext) in [("windows-x86_64-cuda", "bat"), ("linux-x86_64-cuda", "sh")] {
                let out_path = tmp_dir.join(format!("srv_{}", target_name));
                let target = taut_llvm::targets::resolve_target(target_name).expect("resolve target");
                let is_native_host = target.is_host();
                let opts = BuildOptions {
                    opt_level: "O2".into(),
                    resolved_target: Some(target),
                    ..Default::default()
                };
                compile_with_options(&prog, &out_path, &opts).expect("compile target");
                if is_native_host {
                    // On a native host matching this target (e.g., x86_64 Linux runner building linux-x86_64-cuda),
                    // LLVM AOT directly links the native executable rather than emitting a cross-compile bundle.
                    let meta = std::fs::metadata(&out_path).expect("native executable exists");
                    assert!(meta.len() > 0, "native executable for {} should be non-empty", target_name);
                    continue;
                }
                let script = std::fs::read_to_string(tmp_dir.join(format!("srv_{}_link.{}", target_name, ext)))
                    .expect("link script exists");
                assert!(
                    !script.contains(repo_root.to_str().unwrap()),
                    "link script {} must NOT contain host absolute path:\n{}",
                    target_name,
                    script
                );
                assert!(
                    !script.contains("/Users/") && !script.contains("/home/"),
                    "link script {} leaked host path:\n{}",
                    target_name,
                    script
                );
                let src_dir = tmp_dir.join(format!("srv_{}_src", target_name));
                assert!(
                    src_dir.join("cuda/cuda_hal.c").exists(),
                    "bundled thin CUDA HAL missing in {:?}",
                    src_dir
                );
                assert!(
                    src_dir.join("common/taut_io_hal.h").exists(),
                    "bundled local header taut_io_hal.h missing in {:?}",
                    src_dir
                );
                // Verify the generated runtime C file (`*_rt.c`), bundled thin CUDA HAL, and target `.obj`/`.o`
                // full-link into a real Windows PE32+ `.exe` / Linux ELF binary when `zig` is installed.
                if let Ok(zig_ver) = Command::new("zig").arg("version").output() {
                    if zig_ver.status.success() {
                        let is_win = target_name.starts_with("windows");
                        let zig_target = if is_win {
                            "x86_64-windows-gnu"
                        } else {
                            "x86_64-linux-gnu"
                        };
                        let obj_path = tmp_dir.join(format!(
                            "srv_{}.{}",
                            target_name,
                            if is_win { "obj" } else { "o" }
                        ));
                        let rt_c_path = tmp_dir.join(format!("srv_{}_rt.c", target_name));
                        let shim_c_path = src_dir.join("cuda/cuda_hal.c");
                        let linked_out = tmp_dir.join(format!(
                            "srv_{}_linked{}",
                            target_name,
                            if is_win { ".exe" } else { "" }
                        ));
                        let mut cmd = Command::new("zig");
                        cmd.args([
                            "cc",
                            "-target",
                            zig_target,
                            "-O2",
                            obj_path.to_str().unwrap(),
                            rt_c_path.to_str().unwrap(),
                            shim_c_path.to_str().unwrap(),
                        ]);
                        if is_win {
                            cmd.arg("-lws2_32");
                        } else {
                            cmd.args(["-lm", "-ldl", "-lpthread", "-lrt"]);
                        }
                        cmd.args(["-o", linked_out.to_str().unwrap()]);
                        let chk = cmd.output().expect("run zig cc link");
                        assert!(
                            chk.status.success() && linked_out.exists(),
                            "zig cc -target {} full link failed:\n{}",
                            zig_target,
                            String::from_utf8_lossy(&chk.stderr)
                        );
                    }
                }
            }

            // Also verify a threaded (`TAUT_THREAD_SAFE` + `TAUT_USE_SYNC` + M:N scheduler) Windows program
            // (`mn_preempt_sched_demo.taut`) compiles and full-links cleanly under `zig cc -target x86_64-windows-gnu`!
            let sched_src = repo_root.join("examples/dogfood/mn_preempt_sched_demo.taut");
            let sched_prog = taut_syntax::load_program_with_imports(&sched_src).expect("load sched demo");
            let sched_target = taut_llvm::targets::resolve_target("windows-x86_64-cuda").expect("resolve win target");
            if !sched_target.is_host() {
                let sched_out = tmp_dir.join("sched_win");
                let sched_opts = BuildOptions {
                    opt_level: "O2".into(),
                    resolved_target: Some(sched_target),
                    ..Default::default()
                };
                compile_with_options(&sched_prog, &sched_out, &sched_opts).expect("cross-compile sched_win");
                if let Ok(zig_ver) = Command::new("zig").arg("version").output() {
                    if zig_ver.status.success() {
                        let linked_sched = tmp_dir.join("sched_win.exe");
                        let helper_c = tmp_dir.join("sched_win_src/bench_ffi_helper.c");
                        assert!(helper_c.exists(), "bundled bench_ffi_helper.c missing");
                        let chk = Command::new("zig")
                            .args([
                                "cc",
                                "-target",
                                "x86_64-windows-gnu",
                                "-O2",
                                tmp_dir.join("sched_win.obj").to_str().unwrap(),
                                tmp_dir.join("sched_win_rt.c").to_str().unwrap(),
                                helper_c.to_str().unwrap(),
                                "-lws2_32",
                                "-o",
                                linked_sched.to_str().unwrap(),
                            ])
                            .output()
                            .expect("run zig cc on threaded windows runtime");
                        assert!(
                            chk.status.success() && linked_sched.exists(),
                            "zig cc -target x86_64-windows-gnu failed on threaded sched_win_rt.c:\n{}",
                            String::from_utf8_lossy(&chk.stderr)
                        );
                    }
                }
            }
            let _ = std::fs::remove_dir_all(&tmp_dir);
        })
        .expect("spawn test thread");
    handle.join().expect("cross_gpu_link_bundle test panicked");
}

#[test]
fn mir_cranelift_llvm_control_flow_consistency_if_short_circuit_and_early_return() {
    let handle = std::thread::Builder::new()
        .stack_size(16 * 1024 * 1024)
        .spawn(|| {
            mir_cranelift_llvm_control_flow_consistency_impl();
        })
        .expect("spawn control-flow differential test thread");
    handle.join().expect("control-flow differential test panicked");
}

fn mir_cranelift_llvm_control_flow_consistency_impl() {
    let src = r#"
pub fn basic_if(flag Int, x Int) Int {
    if flag != 0 { x + 10 } else { x - 20 }
}

pub fn nested_if(a Int, b Int) Int {
    if a > 0 {
        if b > 0 { a + b + 100 } else { a - b + 200 }
    } else {
        if b > 0 { b - a + 300 } else { -a - b + 400 }
    }
}

pub fn early_ret_then(flag Int, x Int) Int {
    let v = if flag != 0 { return 100 } else { x + 1 }
    v + 5
}

pub fn early_ret_else(flag Int, x Int) Int {
    let v = if flag != 0 { x + 2 } else { return -100 }
    v * 3
}

pub fn early_ret_both(flag Int, x Int) Int {
    let _ = if flag != 0 { return x + 10 } else { return x - 10 }
    999
}

pub fn early_ret_in_cond(a Int, b Int) Int {
    if {
        if a > 0 { return 77 }
        b > 0
    } { 10 } else { 20 }
}

pub fn and_short_circuit_side_effect(a Int, b Int) Int {
    var side = 0
    let ok = (a > 0) && {
        side = 1
        b > 0
    }
    if ok { 10 + side } else { side }
}

pub fn or_short_circuit_side_effect(a Int, b Int) Int {
    var side = 0
    let ok = (a > 0) || {
        side = 1
        b > 0
    }
    if ok { 10 + side } else { side }
}

pub fn and_rhs_early_return(a Int, b Int) Int {
    let ok = (a > 0) && {
        if b < 0 { return -55 }
        b > 5
    }
    if ok { 1 } else { 0 }
}

pub fn or_rhs_early_return(a Int, b Int) Int {
    let ok = (a > 0) || {
        if b < 0 { return -66 }
        b > 5
    }
    if ok { 1 } else { 0 }
}

pub fn let_early_return_and_shadow(a Int, b Int) Int {
    let x = if a > 0 { return a * 2 } else { b + 1 }
    let x = x + 10
    x
}

pub fn if_var_mutation_and_merge(a Int, b Int) Int {
    var acc = 5
    let v = if a > 0 {
        acc += 10
        if b > 0 { return acc + 1 }
        acc
    } else {
        acc -= 2
        acc * 2
    }
    v + acc
}

pub fn compound_assign_rhs_side_effect(a Int, b Int) Int {
    var x = a
    x += {
        x = b
        2
    }
    x
}

pub fn implies_short_circuit_side_effect(a Int, b Int) Int {
    var side = 0
    let ok = (a > 0) => {
        side = 1
        b > 0
    }
    if ok { 10 + side } else { side }
}

pub fn implies_rhs_early_return(a Int, b Int) Int {
    let ok = (a > 0) => {
        if b < 0 { return -77 }
        b > 5
    }
    if ok { 1 } else { 0 }
}

pub fn match_lit_or_guard_fallthrough(a Int, b Int) Int {
    var trace = 0
    let v = match a {
        -2 | 0 => 10 + b
        n if { trace += 1; n > b } => n * 3 + trace
        n if { trace += 10; n == 1 } => 50 + trace
        _ => b - trace
    }
    v + trace
}

pub fn match_scrutinee_once_and_guard_ret(a Int, b Int) Int {
    var ticks = 0
    let r = match { ticks += 1; a } {
        n if { if b < 0 { return -100 - n }; n == 7 } => 70 + ticks
        1 => 11 + ticks
        _ => ticks * 5 + b
    }
    r + ticks
}

pub fn match_bool_exhaustive(a Int, b Int) Int {
    match a > b {
        true => a - b
        false => b - a + 1
    }
}

pub fn while_sum_continue(a Int, b Int) Int {
    var n = if a < 0 { -a } else { a }
    var i = 0
    var acc = 0
    while i < n {
        i += 1
        if i == 2 { continue }
        acc += i + b
    }
    acc
}

pub fn while_break_early_ret(a Int, b Int) Int {
    var i = 0
    var acc = 0
    while i < 10 {
        if i == a { break }
        if i == b { return acc + 1000 }
        acc += i
        i += 1
    }
    acc + i
}

pub fn while_match_combined(a Int, b Int) Int {
    var i = 0
    var acc = 0
    while i < 8 {
        i += 1
        let delta = match i {
            1 | 2 => a
            n if n == b => { break }
            n if n == 5 => { continue }
            _ => i
        }
        acc += delta
    }
    acc
}

pub fn main() Int {
    let xs = [-2, 0, 1, 7]
    let ys = [-3, 0, 2, 8]
    var i = 0
    var checksum = 0
    while i < 4 {
        var j = 0
        while j < 4 {
            let a = xs[i]
            let b = ys[j]
            let r0 = basic_if(a, b)
            let r1 = nested_if(a, b)
            let r2 = early_ret_then(a, b)
            let r3 = early_ret_else(a, b)
            let r4 = early_ret_both(a, b)
            let r5 = early_ret_in_cond(a, b)
            let r6 = and_short_circuit_side_effect(a, b)
            let r7 = or_short_circuit_side_effect(a, b)
            let r8 = and_rhs_early_return(a, b)
            let r9 = or_rhs_early_return(a, b)
            let r10 = let_early_return_and_shadow(a, b)
            let r11 = if_var_mutation_and_merge(a, b)
            let r12 = compound_assign_rhs_side_effect(a, b)
            let r13 = implies_short_circuit_side_effect(a, b)
            let r14 = implies_rhs_early_return(a, b)
            let r15 = match_lit_or_guard_fallthrough(a, b)
            let r16 = match_scrutinee_once_and_guard_ret(a, b)
            let r17 = match_bool_exhaustive(a, b)
            let r18 = while_sum_continue(a, b)
            let r19 = while_break_early_ret(a, b)
            let r20 = while_match_combined(a, b)
            let _ = print(a)
            let _ = print(b)
            let _ = print(r0)
            let _ = print(r1)
            let _ = print(r2)
            let _ = print(r3)
            let _ = print(r4)
            let _ = print(r5)
            let _ = print(r6)
            let _ = print(r7)
            let _ = print(r8)
            let _ = print(r9)
            let _ = print(r10)
            let _ = print(r11)
            let _ = print(r12)
            let _ = print(r13)
            let _ = print(r14)
            let _ = print(r15)
            let _ = print(r16)
            let _ = print(r17)
            let _ = print(r18)
            let _ = print(r19)
            let _ = print(r20)
            checksum += r0 + r1 + r2 + r3 + r4 + r5 + r6 + r7 + r8 + r9 + r10 + r11 + r12 + r13 + r14 + r15 + r16 + r17 + r18 + r19 + r20
            j += 1
        }
        i += 1
    }
    checksum
}
"#;
    let prog = parse(src).expect("parse control-flow differential suite");
    let rep = taut_verify::check_program(&prog);
    assert!(rep.ok, "verify failed: {:?}", rep.diagnostics);

    // 1. Lower to base MIR (unoptimized + optimized) and verify IR invariants statically
    let base_mir = taut_mir::lower_program_to_mir(&prog);
    taut_mir::verify_mir_program(&base_mir).expect("base MIR must pass static IR verifier");
    let opt_mir = taut_mir::lower_program_to_ssa_mir(&prog, &rep.mir.to_mir_hints());
    taut_mir::verify_mir_program(&opt_mir).expect("optimized MIR must pass static IR verifier");

    // 2. Compile with Cranelift JIT
    let jit = taut_codegen::JitProgram::compile(&prog).expect("Cranelift JIT compile");

    // 3. Compile & run with LLVM AOT (-O2)
    let pid = std::process::id();
    let bin = std::env::temp_dir().join(format!("taut_cf_diff_{}", pid));
    let mut opts = BuildOptions {
        opt_level: "O2".into(),
        ..Default::default()
    };
    opts.apply_verified_mir(&rep.mir);
    opts.apply_ssa_mir(&opt_mir);
    let (_art, run) = compile_and_run_for_test(&prog, &bin, &opts).expect("LLVM AOT compile/run");
    let stdout = String::from_utf8_lossy(&run.stdout);
    assert!(
        run.status.success() && stdout.contains("live_objects=0"),
        "LLVM AOT run failed:\nstdout={}\nstderr={}",
        stdout,
        String::from_utf8_lossy(&run.stderr)
    );

    let fns = [
        "basic_if",
        "nested_if",
        "early_ret_then",
        "early_ret_else",
        "early_ret_both",
        "early_ret_in_cond",
        "and_short_circuit_side_effect",
        "or_short_circuit_side_effect",
        "and_rhs_early_return",
        "or_rhs_early_return",
        "let_early_return_and_shadow",
        "if_var_mutation_and_merge",
        "compound_assign_rhs_side_effect",
        "implies_short_circuit_side_effect",
        "implies_rhs_early_return",
        "match_lit_or_guard_fallthrough",
        "match_scrutinee_once_and_guard_ret",
        "match_bool_exhaustive",
        "while_sum_continue",
        "while_break_early_ret",
        "while_match_combined",
    ];

    let mut llvm_rows: std::collections::BTreeMap<(i64, i64), Vec<i64>> = std::collections::BTreeMap::new();
    let parsed_ints: Vec<i64> = stdout
        .lines()
        .filter_map(|line| line.trim().parse::<i64>().ok())
        .collect();
    let stride = 2 + fns.len();
    assert_eq!(
        parsed_ints.len(),
        16 * stride,
        "expected {} printed ints from LLVM AOT, got {}:\n{}",
        16 * stride,
        parsed_ints.len(),
        stdout
    );
    for chunk in parsed_ints.chunks_exact(stride) {
        llvm_rows.insert((chunk[0], chunk[1]), chunk[2..].to_vec());
    }
    assert_eq!(llvm_rows.len(), 16, "expected 16 (a,b) rows from LLVM AOT");

    let mut checked_cases = 0usize;
    for &a in &[-2i64, 0, 1, 7] {
        for &b in &[-3i64, 0, 2, 8] {
            let llvm_vals = llvm_rows.get(&(a, b)).expect("missing LLVM row");
            for (idx, &fname) in fns.iter().enumerate() {
                let mir_base = taut_mir::eval_mir_fn(
                    &base_mir,
                    fname,
                    &[taut_mir::MirValue::Int(a), taut_mir::MirValue::Int(b)],
                )
                .unwrap_or_else(|e| panic!("base MIR eval failed for {}({}, {}): {}", fname, a, b, e))
                .as_i64()
                .unwrap();
                let mir_opt = taut_mir::eval_mir_fn(
                    &opt_mir,
                    fname,
                    &[taut_mir::MirValue::Int(a), taut_mir::MirValue::Int(b)],
                )
                .unwrap_or_else(|e| panic!("opt MIR eval failed for {}({}, {}): {}", fname, a, b, e))
                .as_i64()
                .unwrap();
                let jit_val = jit
                    .call_2(fname, a, b)
                    .unwrap_or_else(|e| panic!("JIT failed for {}({}, {}): {}", fname, a, b, e));
                let llvm_val = llvm_vals[idx];
                assert_eq!(
                    mir_base, mir_opt,
                    "base MIR vs opt MIR mismatch for {}({}, {})",
                    fname, a, b
                );
                assert_eq!(
                    mir_base, jit_val,
                    "MIR vs Cranelift JIT mismatch for {}({}, {})",
                    fname, a, b
                );
                assert_eq!(
                    jit_val, llvm_val,
                    "Cranelift JIT vs LLVM AOT mismatch for {}({}, {})",
                    fname, a, b
                );
                checked_cases += 1;
            }
        }
    }
    assert_eq!(checked_cases, 336);
    // Explicitly check P1-1 case: x = 1; x += { x = 10; 2 } == 12 across MIR & JIT!
    let p1_mir = taut_mir::eval_mir_fn(
        &base_mir,
        "compound_assign_rhs_side_effect",
        &[taut_mir::MirValue::Int(1), taut_mir::MirValue::Int(10)],
    )
    .unwrap()
    .as_i64()
    .unwrap();
    let p1_jit = jit.call_2("compound_assign_rhs_side_effect", 1, 10).unwrap();
    assert_eq!(p1_mir, 12);
    assert_eq!(p1_jit, 12);
}

#[test]
fn llvm_aot_shadowed_rc_record_match_does_not_prematurely_move() {
    let src = r#"
pub record Box {
    v Int
}

pub enum Tag {
    A
    B
}

pub fn shadowed_rc_match(flag Int) Int {
    let b = Box { v = 10 }
    {
        let b = Box { v = 20 }
        let y = b
        match flag {
            0 => b.v + y.v
            _ => y.v
        }
    }
}

pub fn shadowed_rc_enum_match(t Tag) Int {
    let b = Box { v = 10 }
    {
        let b = Box { v = 20 }
        let y = b
        match t {
            A => b.v + y.v
            B => y.v
        }
    }
}

pub fn shadowed_rc_while_match(n Int) Int {
    var i = 0
    var acc = 0
    while i < n {
        let b = Box { v = i }
        let y = b
        acc += match i {
            0 => b.v + y.v + 1
            _ => y.v
        }
        i += 1
    }
    acc
}

pub fn main() Int {
    let a = shadowed_rc_match(0) + shadowed_rc_match(1)
    let b = shadowed_rc_enum_match(Tag.A) + shadowed_rc_enum_match(Tag.B)
    let c = shadowed_rc_while_match(5)
    a + b + c
}
"#;
    let prog = parse(src).expect("parse shadowed RC match test");
    let rep = taut_verify::check_program(&prog);
    assert!(rep.ok, "verify failed: {:?}", rep.diagnostics);
    let ssa_mir = taut_mir::lower_program_to_ssa_mir(&prog, &rep.mir.to_mir_hints());

    // Lowered scalar match: backward liveness MUST keep `b$0` live at `let y = b` (bb0)!
    let f_sc = ssa_mir.functions.iter().find(|f| f.name == "shadowed_rc_match").unwrap();
    assert!(!taut_mir::has_unsupported_inst(f_sc));
    let bb0_moves_b0 = f_sc.blocks[0].insts.iter().any(|inst| {
        matches!(
            inst,
            taut_mir::MirInst::LoadLocal {
                name,
                is_last_use_move: true,
                ..
            } if name == "b$0"
        )
    });
    assert!(!bb0_moves_b0, "let y = b must NOT move b$0 when arm 0 reads b.v");

    // Enum match: still Unsupported -> Fail-Closed empty move spans!
    let f_en = ssa_mir.functions.iter().find(|f| f.name == "shadowed_rc_enum_match").unwrap();
    assert!(taut_mir::has_unsupported_inst(f_en));
    assert!(
        f_en.last_use_move_spans.is_empty(),
        "shadowed_rc_enum_match must not emit last-use move spans when MIR contains Unsupported"
    );

    let pid = std::process::id();
    let bin = std::env::temp_dir().join(format!("taut_shadow_rc_match_{}", pid));
    let mut opts = BuildOptions {
        opt_level: "O2".into(),
        ..Default::default()
    };
    opts.apply_verified_mir(&rep.mir);
    opts.apply_ssa_mir(&ssa_mir);
    let (_art, run) = compile_and_run_for_test(&prog, &bin, &opts).expect("LLVM AOT compile/run");
    let out = String::from_utf8_lossy(&run.stdout);
    // 60 (scalar) + 60 (enum) + (1 + 1 + 2 + 3 + 4 = 11) = 131
    assert!(
        run.status.success() && out.contains("main() => 131") && out.contains("live_objects=0"),
        "shadowed RC record match/while failed (possible premature move / UAF / leak):\nstdout={}\nstderr={}",
        out,
        String::from_utf8_lossy(&run.stderr)
    );
}

#[test]
fn llvm_aot_value_layout_flat_pod_list_sret_and_unboxed_option_zero_leaks() {
    let src = r#"
pub record Order {
    id    Int
    price Int
    qty   Int
    side  Int
}

pub record FillRes {
    filled Int
    rem    Int
}

pub record BookWrap {
    orders List[Order]
}

pub pure fn fill_order(o Order, take Int) FillRes {
    FillRes { filled = take, rem = o.qty - take }
}

pub pure fn bump_qty(o Order, dq Int) Order {
    Order { id = o.id, price = o.price, qty = o.qty + dq, side = o.side }
}

// Escapes its parameter `o` -> MUST NOT be in `non_escaping_pod_params`!
pub pure fn escape_order(o Order) Order {
    o
}

// Returns `Order` from flat `List[Order]` -> MUST materialize a valid heap `Order`!
pub pure fn fetch_order(xs List[Order], idx Int) Order {
    xs[idx]
}

pub pure fn maybe_val(x Int) Option[Int] {
    if x > 0 {
        return Some(x * 10)
    }
    None
}

pub fn main() Int {
    // 1. Flat POD list literal + COW aliasing on index write
    var a List[Order] = [
        Order { id = 1, price = 100, qty = 10, side = 0 },
        Order { id = 2, price = 200, qty = 20, side = 1 }
    ]
    let b = a
    a[0] = Order { id = 99, price = 999, qty = 99, side = 1 }
    let cow_idx_ok = if b[0].id == 1 && b[1].id == 2 && b[1].price == 200 && b[1].qty == 20 && a[0].id == 99 && a[1].id == 2 && a[1].qty == 20 { 1 } else { 0 }

    // 2. COW aliasing on push to shared flat POD list (including growth across capacity!)
    let c = a
    a = push(a, bump_qty(a[1], 5))
    a = push(a, Order { id = 4, price = 400, qty = 40, side = 0 })
    a = push(a, Order { id = 5, price = 500, qty = 50, side = 1 })
    let cow_push_ok = if len(c) == 2 && c[1].qty == 20 && len(a) == 5 && a[2].qty == 25 && a[4].price == 500 { 1 } else { 0 }

    // 3. list_filled + non-escaping stack `cur` + `__sret` `fill_order` & `bump_qty`
    var d List[Order] = list_filled(4, Order { id = 7, price = 70, qty = 12, side = 1 })
    let cur = d[2]
    let fr = fill_order(cur, 4)
    d[2] = bump_qty(cur, fr.filled)
    let sret_ok = if fr.filled == 4 && fr.rem == 8 && d[2].qty == 16 && d[1].qty == 12 { 1 } else { 0 }

    // 4. Escaping `cur` passed to `escape_order` + returned via `fetch_order` (MUST NOT dangle!)
    let escaped1 = {
        let tmp = d[2]
        escape_order(tmp)
    }
    let escaped2 = fetch_order(d, 0)
    let esc_ok = if escaped1.qty == 16 && escaped2.price == 70 { 1 } else { 0 }

    // 5. Record field holding `List[Order]` + COW mutation via `obj.field[i] = ...`
    var w = BookWrap { orders = d }
    let w2 = w
    w.orders[0] = Order { id = 55, price = 550, qty = 5, side = 0 }
    let wrap_ok = if w.orders[0].id == 55 && w2.orders[0].id == 7 { 1 } else { 0 }

    // 6. Unboxed `Option[Int]`: discarded call, direct `match` with guard fallthrough, AND escaping boxed Option
    let _ = maybe_val(5)
    let _ = maybe_val(-1)
    let m1 = match maybe_val(3) {
        Some(v) if v > 50 => 1
        Some(v) => v
        None => -1
    }
    let m2 = match maybe_val(0) {
        Some(v) => v
        None => 7
    }
    let boxed_opts List[Option[Int]] = [maybe_val(2), maybe_val(-3)]
    let m3 = match boxed_opts[0] {
        Some(v) => v
        None => 0
    }
    let opt_ok = if m1 == 30 && m2 == 7 && m3 == 20 { 1 } else { 0 }

    cow_idx_ok * 100000 + cow_push_ok * 10000 + sret_ok * 1000 + esc_ok * 100 + wrap_ok * 10 + opt_ok
}
"#;
    let prog = parse(src).expect("parse value-layout test");
    let rep = taut_verify::check_program(&prog);
    assert!(rep.ok, "verify failed: {:?}", rep.diagnostics);

    // Confirm IR emits flat POD list helpers, `__sret`, and `__opt_unboxed`
    let pid = std::process::id();
    let bin = std::env::temp_dir().join(format!("taut_val_layout_{}", pid));
    let ir_path = std::env::temp_dir().join(format!("taut_val_layout_{}.ll", pid));
    let mut opts = BuildOptions {
        opt_level: "O2".into(),
        emit_ll_path: Some(ir_path.clone()),
        ..Default::default()
    };
    opts.apply_verified_mir(&rep.mir);
    let (_art, run) = compile_and_run_for_test(&prog, &bin, &opts).expect("LLVM AOT compile/run");
    let ir = fs::read_to_string(&ir_path).unwrap();
    let _ = fs::remove_file(&ir_path);
    assert!(
        ir.contains("@taut_flat_pod_list_filled") && ir.contains("@taut_flat_pod_list_push"),
        "expected flat POD list calls in LLVM IR"
    );
    assert!(
        ir.contains("@taut_fn.fill_order.sret") && ir.contains("@taut_fn.bump_qty.sret"),
        "expected collision-free sret POD companions in LLVM IR"
    );
    assert!(
        ir.contains("@taut_fn.maybe_val.opt_unboxed"),
        "expected collision-free opt_unboxed Option[Int] companion in LLVM IR"
    );
    let out = String::from_utf8_lossy(&run.stdout);
    assert!(
        run.status.success() && out.contains("main() => 111111") && out.contains("live_objects=0"),
        "value-layout test failed:\nstdout={}\nstderr={}",
        out,
        String::from_utf8_lossy(&run.stderr)
    );

    // P1-1: Execute the EXACT SAME LLVM IR linked against the freestanding bare-metal C runtime
    // (`TAUT_AOT_FREESTANDING_RT_C`) on host AND also run direct C assertions for flat POD push
    // growth, 2-field COW preservation `(3, 4)`, empty-list promotion, and shared `pop_shrink`!
    let fs_ll = std::env::temp_dir().join(format!("taut_fs_val_layout_{}.ll", pid));
    let fs_c = std::env::temp_dir().join(format!("taut_fs_val_layout_{}.c", pid));
    let fs_bin = std::env::temp_dir().join(format!("taut_fs_val_layout_{}", pid));
    // Strip the native `define i32 @main()` wrapper from the emitted IR so our freestanding host
    // harness supplies `int main()` and calls `@taut_fn_main()` directly.
    let ir_no_main = match ir.find("define i32 @main(") {
        Some(pos) => &ir[..pos],
        None => &ir,
    };
    fs::write(&fs_ll, ir_no_main).expect("write freestanding test IR");
    let fs_driver = format!(
        "{}\n\
         #include <stdio.h>\n\
         extern int64_t taut_fn_main(void);\n\
         int main(void) {{\n\
             int64_t init2[2] = {{ 1, 2 }};\n\
             int64_t rec2[2] = {{ 3, 4 }};\n\
             int64_t rec3[2] = {{ 5, 6 }};\n\
             int64_t lp = taut_flat_pod_list_filled(1, 16, init2);\n\
             lp = taut_flat_pod_list_push(lp, 16, rec2);\n\
             if (taut_rc_get_len(lp) != 2) {{ fprintf(stderr, \"push len=%lld\\n\", (long long)taut_rc_get_len(lp)); return 2; }}\n\
             taut_rc_inc(lp);\n\
             int64_t clone = taut_rc_ensure_unique(lp);\n\
             TautObj* co = (TautObj*)(uintptr_t)clone;\n\
             if (co->fields[3] != 1 || co->fields[4] != 2 || co->fields[5] != 3 || co->fields[6] != 4) {{\n\
                 fprintf(stderr, \"cow fields=(%lld,%lld,%lld,%lld)\\n\", (long long)co->fields[3], (long long)co->fields[4], (long long)co->fields[5], (long long)co->fields[6]);\n\
                 return 3;\n\
             }}\n\
             co->fields[5] = 77; co->fields[6] = 88;\n\
             TautObj* orig = (TautObj*)(uintptr_t)lp;\n\
             if (orig->fields[5] != 3 || orig->fields[6] != 4) {{ fprintf(stderr, \"cow mutated orig\\n\"); return 4; }}\n\
             clone = taut_flat_pod_list_push(clone, 16, rec3);\n\
             if (taut_rc_get_len(clone) != 3) {{ fprintf(stderr, \"grow push len\\n\"); return 5; }}\n\
             int64_t popped = taut_list_pop_shrink(clone);\n\
             if (taut_rc_get_len(popped) != 2) {{ fprintf(stderr, \"pop len\\n\"); return 6; }}\n\
             taut_rc_dec(popped);\n\
             taut_rc_dec(lp);\n\
             int64_t r = taut_fn_main();\n\
             printf(\"fs_main() => %lld, live=%lld\\n\", (long long)r, (long long)g_tn_live);\n\
             return (r == 111111 && g_tn_live == 0) ? 0 : 1;\n\
         }}\n",
        taut_llvm::targets::TAUT_AOT_FREESTANDING_RT_C
    );
    fs::write(&fs_c, fs_driver).expect("write freestanding test C driver");
    let link = Command::new("clang")
        .args([
            "-O2",
            "-DTAUT_EMBEDDED_HEAP_BYTES=524288",
            "-Wno-override-module",
            fs_ll.to_str().unwrap(),
            fs_c.to_str().unwrap(),
            "-o",
            fs_bin.to_str().unwrap(),
        ])
        .output()
        .expect("clang compile freestanding test");
    assert!(
        link.status.success(),
        "freestanding compile/link failed:\nstderr={}",
        String::from_utf8_lossy(&link.stderr)
    );
    let fs_run = Command::new(&fs_bin).output().expect("run freestanding test");
    let _ = fs::remove_file(&fs_ll);
    let _ = fs::remove_file(&fs_c);
    let _ = fs::remove_file(&fs_bin);
    let fs_out = String::from_utf8_lossy(&fs_run.stdout);
    assert!(
        fs_run.status.success() && fs_out.contains("fs_main() => 111111, live=0"),
        "freestanding value-layout test failed:\nstdout={}\nstderr={}",
        fs_out,
        String::from_utf8_lossy(&fs_run.stderr)
    );
}

#[test]
fn llvm_aot_specialized_entries_preserve_preemptible_and_avoid_symbol_collisions() {
    let src = r#"
pub record Pair {
    a Int
    b Int
}

@preemptible
pub fn spin_pair(n Int) Pair {
    var i = 0
    var acc = 0
    while i < n {
        acc += i
        i += 1
    }
    Pair { a = acc, b = i }
}

@preemptible
pub fn spin_opt(n Int) Option[Int] {
    var i = 0
    var acc = 0
    while i < n {
        acc += 2
        i += 1
    }
    if acc > 0 {
        return Some(acc)
    }
    None
}

// P2-1 collision check: valid user functions named `make__sret` and `pick__opt_unboxed`
// alongside `make() Pair` and `pick() Option[Int]`!
pub fn make() Pair {
    Pair { a = 1, b = 2 }
}

pub fn make__sret() Int {
    4
}

pub fn pick() Option[Int] {
    Some(5)
}

pub fn pick__opt_unboxed() Int {
    9
}

pub fn main() Int {
    let p = spin_pair(5)
    let ov = match spin_opt(4) {
        Some(v) => v
        None => 0
    }
    let m = make()
    let pk = match pick() {
        Some(v) => v
        None => 0
    }
    p.a + p.b + ov + m.a + m.b + make__sret() + pk + pick__opt_unboxed()
}
"#;
    let prog = parse(src).expect("parse preemptible/collision test");
    let rep = taut_verify::check_program(&prog);
    assert!(rep.ok, "verify failed: {:?}", rep.diagnostics);

    // Expected: spin_pair(5)=(10,5) -> 15, spin_opt(4)=8, make()=(1,2) -> 3,
    // make__sret()=4, pick()=5, pick__opt_unboxed()=9 => 15 + 8 + 3 + 4 + 5 + 9 = 44.
    let jit = taut_codegen::JitProgram::compile(&prog).expect("Cranelift JIT compile");
    assert_eq!(jit.call_0("main").expect("JIT main"), 44);

    let pid = std::process::id();
    let bin = std::env::temp_dir().join(format!("taut_preempt_col_{}", pid));
    let ir_path = std::env::temp_dir().join(format!("taut_preempt_col_{}.ll", pid));
    let mut opts = BuildOptions {
        opt_level: "O2".into(),
        emit_ll_path: Some(ir_path.clone()),
        ..Default::default()
    };
    opts.apply_verified_mir(&rep.mir);
    let (_art, run) = compile_and_run_for_test(&prog, &bin, &opts).expect("LLVM AOT compile/run");
    let ir = fs::read_to_string(&ir_path).unwrap();
    let _ = fs::remove_file(&ir_path);

    let extract_fn_body = |header: &str| -> String {
        let start = ir
            .find(header)
            .unwrap_or_else(|| panic!("missing `{}` in LLVM IR", header));
        let rest = &ir[start..];
        let end = rest.find("\n}\n").unwrap_or(rest.len());
        rest[..end].to_string()
    };
    let sret_body = extract_fn_body("define internal void @taut_fn.spin_pair.sret(");
    assert!(
        sret_body.contains("call void @taut_sched_preempt_point()"),
        "P1-3 regression: `@preemptible` sret specialization lost `taut_sched_preempt_point()`:\n{}",
        sret_body
    );
    let opt_body = extract_fn_body("define internal { i1, i64 } @taut_fn.spin_opt.opt_unboxed(");
    assert!(
        opt_body.contains("call void @taut_sched_preempt_point()"),
        "P1-3 regression: `@preemptible` opt_unboxed specialization lost `taut_sched_preempt_point()`:\n{}",
        opt_body
    );
    let main_body = extract_fn_body("define i64 @taut_fn_main(");
    assert!(
        main_body.contains("call void @taut_fn.spin_pair.sret(")
            && main_body.contains("call { i1, i64 } @taut_fn.spin_opt.opt_unboxed("),
        "expected main to invoke specialized sret and opt_unboxed entries:\n{}",
        main_body
    );
    let out = String::from_utf8_lossy(&run.stdout);
    // `TAUT_AOT_MAIN_TEST_C` prints stats only when `tot_allocs > 0 || tot_live != 0` and exits 2
    // if `tot_live != 0`. Passing with no stats line confirms `allocs == 0 && live_objects == 0`!
    assert!(
        run.status.success()
            && out.contains("main() => 44")
            && (!out.contains("Perceus/Async stats:") || out.contains("live_objects=0")),
        "preemptible/collision test failed:\nstdout={}\nstderr={}",
        out,
        String::from_utf8_lossy(&run.stderr)
    );
}

#[test]
fn llvm_aot_freestanding_narrow_flat_list_int16_cow_within_default_32kib_heap() {
    let src = r#"
pub fn narrow_int16_cow() Int {
    var a List[Int16] = list_filled(1024, 1 as Int16)
    let b = a
    a[0] = 2 as Int16
    (a[0] as Int) + (b[0] as Int)
}

pub fn main() Int {
    let r1 = narrow_int16_cow()

    var c List[Int32] = list_filled(256, 10 as Int32)
    let d = c
    c[0] = 20 as Int32
    let r2 = (c[0] as Int) + (d[0] as Int)

    var e List[Int16] = []
    e = push(e, 7 as Int16)
    e = push(e, 8 as Int16)
    let f = e
    e[1] = 9 as Int16
    let r3 = (e[0] as Int) + (e[1] as Int) + (f[1] as Int)

    r1 * 10000 + r2 * 100 + r3
}
"#;
    let prog = parse(src).expect("parse narrow flat list cow test");
    let rep = taut_verify::check_program(&prog);
    assert!(rep.ok, "verify failed: {:?}", rep.diagnostics);

    let pid = std::process::id();
    let bin = std::env::temp_dir().join(format!("taut_narrow_cow_host_{}", pid));
    let ir_path = std::env::temp_dir().join(format!("taut_narrow_cow_host_{}.ll", pid));
    let mut opts = BuildOptions {
        opt_level: "O2".into(),
        emit_ll_path: Some(ir_path.clone()),
        ..Default::default()
    };
    opts.apply_verified_mir(&rep.mir);
    let (_art, run) = compile_and_run_for_test(&prog, &bin, &opts).expect("host LLVM AOT compile/run");
    let ir = fs::read_to_string(&ir_path).expect("read emitted LLVM IR");
    let _ = fs::remove_file(&ir_path);
    let out = String::from_utf8_lossy(&run.stdout);
    // Expected: r1=3, r2=30, r3=7+9+8=24 => 33024
    assert!(
        run.status.success()
            && out.contains("main() => 33024")
            && out.contains("live_objects=0"),
        "host narrow flat list COW failed:\nstdout={}\nstderr={}",
        out,
        String::from_utf8_lossy(&run.stderr)
    );
    assert!(
        ir.contains("@taut_flat_list_filled(i64 1024, i64 2, ptr"),
        "expected 2-byte flat list allocation in LLVM IR"
    );

    // Link the EXACT same LLVM IR against the freestanding C runtime with its DEFAULT 32 KiB heap
    // (no TAUT_EMBEDDED_HEAP_BYTES override!). Previously hardcoded tag=18 caused COW to copy
    // 1024 * 32 = 32 KiB and loop forever in OOM.
    let fs_ll = std::env::temp_dir().join(format!("taut_narrow_cow_fs_{}.ll", pid));
    let fs_c = std::env::temp_dir().join(format!("taut_narrow_cow_fs_{}.c", pid));
    let fs_bin = std::env::temp_dir().join(format!("taut_narrow_cow_fs_{}", pid));
    fs::write(&fs_ll, &ir).expect("write freestanding narrow-cow LLVM IR");
    let fs_driver = format!(
        "#include <stdio.h>\n{}\n\
         extern int64_t taut_fn_main(void);\n\
         int main(void) {{\n\
             int16_t v16 = 1;\n\
             int32_t v32 = 10;\n\
             uint8_t v128[16] = {{ 0 }};\n\
             uint8_t v256[32] = {{ 0 }};\n\
             int64_t p2 = taut_flat_list_filled(8, 2, &v16);\n\
             int64_t p4 = taut_flat_list_filled(8, 4, &v32);\n\
             int64_t p16 = taut_flat_list_filled(2, 16, v128);\n\
             int64_t p32 = taut_flat_list_filled(2, 32, v256);\n\
             if (taut_rc_get_tag(p2) != 20 || taut_rc_get_tag(p4) != 19 ||\n\
                 taut_rc_get_tag(p16) != 17 || taut_rc_get_tag(p32) != 18) {{\n\
                 fprintf(stderr, \"bad tags: %lld %lld %lld %lld\\n\",\n\
                     (long long)taut_rc_get_tag(p2), (long long)taut_rc_get_tag(p4),\n\
                     (long long)taut_rc_get_tag(p16), (long long)taut_rc_get_tag(p32));\n\
                 return 2;\n\
             }}\n\
             taut_rc_dec(p2); taut_rc_dec(p4); taut_rc_dec(p16); taut_rc_dec(p32);\n\
             int64_t e4 = taut_rc_alloc(4, 0);\n\
             ((TautObj*)(uintptr_t)e4)->len = 0;\n\
             int64_t promoted = taut_flat_list_push(e4, 2, &v16);\n\
             if (taut_rc_get_tag(promoted) != 20 || taut_rc_get_len(promoted) != 1) {{\n\
                 fprintf(stderr, \"bad empty promote tag=%lld len=%lld\\n\",\n\
                     (long long)taut_rc_get_tag(promoted), (long long)taut_rc_get_len(promoted));\n\
                 return 3;\n\
             }}\n\
             taut_rc_dec(promoted);\n\
             int64_t r_main = taut_fn_main();\n\
             printf(\"fs_main() => %lld, live=%lld, heap_used=%zu\\n\",\n\
                 (long long)r_main, (long long)g_tn_live, g_tn_heap_off);\n\
             return (r_main == 33024 && g_tn_live == 0 && g_tn_heap_off <= 32768) ? 0 : 1;\n\
         }}\n",
        taut_llvm::targets::TAUT_AOT_FREESTANDING_RT_C
    );
    fs::write(&fs_c, fs_driver).expect("write freestanding narrow-cow C driver");
    let link = Command::new("clang")
        .args([
            "-O2",
            "-Wno-override-module",
            fs_ll.to_str().unwrap(),
            fs_c.to_str().unwrap(),
            "-o",
            fs_bin.to_str().unwrap(),
        ])
        .output()
        .expect("clang compile freestanding narrow-cow test");
    assert!(
        link.status.success(),
        "freestanding narrow-cow compile/link failed:\nstderr={}",
        String::from_utf8_lossy(&link.stderr)
    );
    let fs_run = Command::new(&fs_bin).output().expect("run freestanding narrow-cow test");
    let _ = fs::remove_file(&fs_ll);
    let _ = fs::remove_file(&fs_c);
    let _ = fs::remove_file(&fs_bin);
    let fs_out = String::from_utf8_lossy(&fs_run.stdout);
    assert!(
        fs_run.status.success()
            && fs_out.contains("fs_main() => 33024, live=0"),
        "freestanding narrow flat list COW failed (default 32 KiB heap):\nstdout={}\nstderr={}",
        fs_out,
        String::from_utf8_lossy(&fs_run.stderr)
    );
}

#[test]
fn llvm_aot_consuming_field_push_pop_zero_cow_and_unboxed_option_method_fusion() {
    let src = r#"
pub record Buf {
    xs List[Int]
}

impl[T] Option[T] {
    pub pure fn is_some(self) Bool {
        match self {
            Some(_) => true
            None => false
        }
    }

    pub pure fn is_none(self) Bool {
        match self {
            Some(_) => false
            None => true
        }
    }

    pub pure fn unwrap_or(self, fallback T) T {
        match self {
            Some(v) => v
            None => fallback
        }
    }
}

pub pure fn maybe_double(x Int) Option[Int] {
    if (x & 1) == 0 {
        return Some(x * 2)
    }
    None
}

impl Buf {
    pub pure fn push_val(inout self, v Int) {
        self.xs = push(self.xs, v)
    }

    pub pure fn pop_val(inout self) Option[Int] {
        let n = len(self.xs)
        if n == 0 {
            return None
        }
        let v = self.xs[n - 1]
        self.xs = list_pop_shrink(self.xs)
        Some(v)
    }
}

pub fn check_unique_and_option_fusion() Int {
    var b = Buf { xs = [] }
    var i = 0
    while i < 100 {
        b.push_val(i)
        i += 1
    }
    var sum = 0
    var k = 0
    while k < 100 {
        sum += b.pop_val().unwrap_or(0)
        if maybe_double(k).is_some() {
            sum += maybe_double(k).unwrap_or(0)
        }
        if maybe_double(k).is_none() {
            sum += 1
        }
        k += 1
    }
    sum
}

pub fn check_cow_isolation() Int {
    var a = Buf { xs = [10, 20] }
    let snap = a
    a.push_val(30)
    let popped = a.pop_val().unwrap_or(0)
    let _ = a.pop_val()
    // snap MUST still have [10, 20], a has [10], popped == 30
    len(snap.xs) * 1000 + snap.xs[1] * 10 + len(a.xs) + popped
}

pub fn main() Int {
    // sum(0..100)=4950, sum_{even k<100}(2k)=4900, odd_count=50 => 9900
    // cow_isolation: 2*1000 + 20*10 + 1 + 30 = 2231
    check_unique_and_option_fusion() * 10000 + check_cow_isolation()
}
"#;
    let prog = parse(src).expect("parse field push/pop & option fusion test");
    let rep = taut_verify::check_program(&prog);
    assert!(rep.ok, "verify failed: {:?}", rep.diagnostics);

    // 1. Cranelift JIT parity (also exercises Cranelift consuming field push/pop!)
    let jit = taut_codegen::JitProgram::compile(&prog).expect("Cranelift JIT compile");
    assert_eq!(jit.call_0("main").expect("JIT main"), 99002231);

    // 2. LLVM AOT: verify `.opt_unboxed` calls + zero leaks + minimal COW (ONLY from `snap`!)
    let pid = std::process::id();
    let bin = std::env::temp_dir().join(format!("taut_field_opt_fusion_{}", pid));
    let ir_path = std::env::temp_dir().join(format!("taut_field_opt_fusion_{}.ll", pid));
    let mut opts = BuildOptions {
        opt_level: "O2".into(),
        emit_ll_path: Some(ir_path.clone()),
        ..Default::default()
    };
    opts.apply_verified_mir(&rep.mir);
    let (_art, run) = compile_and_run_for_test(&prog, &bin, &opts).expect("LLVM AOT compile/run");
    let ir = fs::read_to_string(&ir_path).expect("read LLVM IR");
    let _ = fs::remove_file(&ir_path);
    let out = String::from_utf8_lossy(&run.stdout);
    assert!(
        ir.contains("call { i1, i64 } @taut_fn.maybe_double.opt_unboxed(")
            && ir.contains("call { i1, i64 } @taut_fn.__m__Buf__pop_val.opt_unboxed("),
        "expected `.unwrap_or`/`.is_some`/`.is_none` to fuse with `.opt_unboxed` in LLVM IR"
    );
    assert!(
        run.status.success()
            && out.contains("main() => 99002231")
            && out.contains("live_objects=0"),
        "consuming field push/pop & option fusion failed:\nstdout={}\nstderr={}",
        out,
        String::from_utf8_lossy(&run.stderr)
    );
    // Extract cow_clones: only the intentional `snap` COW (<= 3 clones, NEVER 200 clones!)
    let cow_val: usize = out
        .split("cow_clones=")
        .nth(1)
        .and_then(|s| s.split(',').next())
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(9999);
    assert!(
        cow_val <= 3,
        "expected <= 3 COW clones (only intentional `snap` alias), got cow_clones={}:\n{}",
        cow_val,
        out
    );
}

#[test]
fn jit_and_aot_consuming_push_preserves_arg_eval_order_with_inout_mutation() {
    let src = r#"
pub record Buf {
    xs List[Int]
    raw Bytes
}

pub fn replace_buf(inout b Buf) Int {
    b.xs = [10, 20]
    7
}

pub fn replace_list(inout xs List[Int]) Int {
    xs = [10, 20]
    7
}

pub fn replace_bytes(inout b Buf) Int {
    var alt = bytes_new(2)
    alt = bytes_push(alt, 88)
    alt = bytes_push(alt, 89)
    b.raw = alt
    67
}

pub fn main() Int {
    // 1. Field consuming push with inout mutation in second arg:
    //    MUST preserve left-to-right arg eval -> [1, 2, 7] (NOT [10, 20, 7]!).
    var b1 = Buf { xs = [1, 2], raw = bytes_new(0) }
    b1.xs = push(b1.xs, replace_buf(b1))
    assert len(b1.xs) == 3 && b1.xs[0] == 1 && b1.xs[1] == 2 && b1.xs[2] == 7

    // 2. Field consuming push with direct block mutation in second arg:
    var b2 = Buf { xs = [1, 2], raw = bytes_new(0) }
    b2.xs = push(b2.xs, {
        b2.xs = [10, 20]
        7
    })
    assert len(b2.xs) == 3 && b2.xs[0] == 1 && b2.xs[1] == 2 && b2.xs[2] == 7

    // 3. Local ident consuming push with inout mutation in second arg:
    var xs = [1, 2]
    xs = push(xs, replace_list(xs))
    assert len(xs) == 3 && xs[0] == 1 && xs[1] == 2 && xs[2] == 7

    // 4. Field consuming COW builtin (`bytes_push`) with inout mutation in second arg:
    var b3 = Buf { xs = [], raw = bytes_new(0) }
    b3.raw = bytes_push(b3.raw, 65)
    b3.raw = bytes_push(b3.raw, 66)
    b3.raw = bytes_push(b3.raw, replace_bytes(b3))
    assert bytes_len(b3.raw) == 3 && (bytes_get(b3.raw, 0) as Int) == 65 && (bytes_get(b3.raw, 1) as Int) == 66 && (bytes_get(b3.raw, 2) as Int) == 67

    // 5. Pure read-only self-reference still works identically on both backends:
    var b4 = Buf { xs = [1, 2], raw = bytes_new(0) }
    b4.xs = push(b4.xs, b4.xs[0] + 100)
    assert len(b4.xs) == 3 && b4.xs[0] == 1 && b4.xs[1] == 2 && b4.xs[2] == 101

    b1.xs[0] * 1000 + b2.xs[1] * 100 + xs[2] * 10 + ((bytes_get(b3.raw, 0) as Int) - 60)
}
"#;
    let prog = parse(src).expect("parse consuming push eval-order test");
    let rep = taut_verify::check_program(&prog);
    assert!(rep.ok, "verify failed: {:?}", rep.diagnostics);

    // 1. Cranelift JIT: 1*1000 + 2*100 + 7*10 + 5 = 1275
    let jit = taut_codegen::JitProgram::compile(&prog).expect("Cranelift JIT compile");
    assert_eq!(jit.call_0("main").expect("JIT main"), 1275);

    // 2. LLVM AOT: exact parity + zero memory leaks
    let pid = std::process::id();
    let bin = std::env::temp_dir().join(format!("taut_consuming_eval_order_{}", pid));
    let mut opts = BuildOptions {
        opt_level: "O2".into(),
        ..Default::default()
    };
    opts.apply_verified_mir(&rep.mir);
    let (_art, run) = compile_and_run_for_test(&prog, &bin, &opts).expect("LLVM AOT compile/run");
    let out = String::from_utf8_lossy(&run.stdout);
    assert!(
        run.status.success()
            && out.contains("main() => 1275")
            && out.contains("live_objects=0"),
        "consuming push eval-order regression failed:\nstdout={}\nstderr={}",
        out,
        String::from_utf8_lossy(&run.stderr)
    );
}

#[test]
fn jit_and_aot_option_fusion_respects_user_overridden_option_methods() {
    let src = r#"
impl[T] Option[T] {
    pub pure fn is_some(self) Bool {
        false
    }

    pub pure fn is_none(self) Bool {
        true
    }

    pub pure fn unwrap_or(self, fallback T) T {
        fallback
    }
}

pub pure fn make_some(x Int) Option[Int] {
    if x >= 0 { Some(x) } else { None }
}

pub fn main() Int {
    let a = if make_some(42).is_some() { 1000 } else { 1 }
    let b = if make_some(42).is_none() { 20 } else { 2000 }
    let c = make_some(42).unwrap_or(99)
    a + b + c
}
"#;
    let prog = parse(src).expect("parse custom Option impl test");
    let rep = taut_verify::check_program(&prog);
    assert!(rep.ok, "verify failed: {:?}", rep.diagnostics);

    // Expected: a=1 (custom is_some -> false), b=20 (custom is_none -> true), c=99 (custom unwrap_or -> fallback) => 120.
    let jit = taut_codegen::JitProgram::compile(&prog).expect("Cranelift JIT compile");
    assert_eq!(jit.call_0("main").expect("JIT main"), 120);

    let pid = std::process::id();
    let bin = std::env::temp_dir().join(format!("taut_custom_opt_methods_{}", pid));
    let ir_path = std::env::temp_dir().join(format!("taut_custom_opt_methods_{}.ll", pid));
    let mut opts = BuildOptions {
        opt_level: "O2".into(),
        emit_ll_path: Some(ir_path.clone()),
        ..Default::default()
    };
    opts.apply_verified_mir(&rep.mir);
    let (_art, run) = compile_and_run_for_test(&prog, &bin, &opts).expect("LLVM AOT compile/run");
    let ir = fs::read_to_string(&ir_path).expect("read LLVM IR");
    let _ = fs::remove_file(&ir_path);
    let out = String::from_utf8_lossy(&run.stdout);
    assert!(
        !ir.contains("call { i1, i64 } @taut_fn.make_some.opt_unboxed("),
        "AOT Option fusion MUST NOT bypass user-overridden Option[T] methods:\n{}",
        ir
    );
    assert!(
        run.status.success()
            && out.contains("main() => 120")
            && out.contains("live_objects=0"),
        "user-overridden Option[T] methods failed in LLVM AOT:\nstdout={}\nstderr={}",
        out,
        String::from_utf8_lossy(&run.stderr)
    );
}

#[test]
fn jit_and_aot_early_return_in_assign_rhs_and_call_args_zero_leaks() {
    let src = r#"
pub record Buf {
    xs List[Int]
    raw Bytes
}

pub fn ret_in_field_push() Int {
    var b = Buf { xs = [1, 2], raw = bytes_new(0) }
    b.xs = push(b.xs, { return 7; 9 })
    99
}

pub fn ret_in_field_assign() Int {
    var b = Buf { xs = [1, 2], raw = bytes_new(0) }
    b.xs = { return 11; [9] }
    99
}

pub fn ret_in_ident_push() Int {
    var xs = [1, 2]
    xs = push(xs, { return 13; 9 })
    99
}

pub fn ret_in_field_cow() Int {
    var b = Buf { xs = [], raw = bytes_new(0) }
    b.raw = bytes_push(b.raw, 65)
    b.raw = bytes_push(b.raw, { return 17; 66 })
    99
}

pub fn ret_in_index_assign() Int {
    var xs = [1, 2, 3]
    xs[0] = { return 19; 99 }
    99
}

pub fn ret_in_index_expr() Int {
    var xs = [1, 2, 3]
    xs[{ return 23; 0 }] = 99
    99
}

pub fn ret_in_conditional_push(early Bool) Int {
    var b = Buf { xs = [1, 2], raw = bytes_new(0) }
    b.xs = push(b.xs, {
        if early {
            return 29
        }
        9
    })
    len(b.xs) * 10 + b.xs[2]
}

pub fn ret_in_list_and_record_ctor() Int {
    let _xs = [[1, 2], { return 31; [3] }]
    99
}

pub fn ret_in_nested_return() Int {
    return { return 37; 1 }
}

pub fn break_in_field_push_loop() Int {
    var b = Buf { xs = [1, 2], raw = bytes_new(0) }
    var i = 0
    while i < 3 {
        b.xs = push(b.xs, {
            if i == 1 {
                break
            }
            40
        })
        i += 1
    }
    // Iteration 0 pushes 40 -> b.xs = [1, 2, 40]; Iteration 1 breaks before push!
    assert len(b.xs) == 3 && b.xs[2] == 40
    b.xs[2]
}

pub interface Op {
    fn apply(self, x Int) Int
    fn bump(inout self, delta Int) Int
}

pub record AddOp {
    base Int
    tags List[Int]
}

impl Op for AddOp {
    pub fn apply(self, x Int) Int {
        self.base + x
    }
    pub fn bump(inout self, delta Int) Int {
        self.base += delta
        self.base
    }
}

pub fn make_op() dyn Op {
    AddOp { base = 10, tags = [1, 2, 3] }
}

pub fn ret_in_dyn_call_arg() Int {
    let op dyn Op = AddOp { base = 10, tags = [1, 2] }
    let _ = op.apply({ return 41; 9 })
    99
}

pub fn ret_in_temp_dyn_call_arg() Int {
    // Temporary `dyn Op` receiver with RC payload MUST be cleaned up on early return!
    let _ = make_op().apply({ return 43; 9 })
    99
}

pub fn ret_in_inout_dyn_call_arg() Int {
    var op dyn Op = AddOp { base = 10, tags = [1, 2] }
    let _ = op.bump({ return 47; 5 })
    99
}

pub fn ret_in_closure_call_arg() Int {
    let captured = [10, 20, 30]
    let add = |x Int| captured[0] + x
    let _ = add({ return 53; 9 })
    99
}

pub fn make_adder() fn(Int) Int {
    let captured = [10, 20, 30]
    |x Int| captured[0] + x
}

pub fn ret_in_temp_closure_call_arg() Int {
    // Temporary closure capturing an RC `List[Int]` MUST be cleaned up on early return!
    let _ = make_adder()({ return 59; 9 })
    99
}

pub fn ret_in_closure_multi_arg_temp() Int {
    let combine = |xs List[Int], y Int| len(xs) + y
    let _ = combine([1, 2, 3], { return 61; 9 })
    99
}

pub fn main() Int {
    // 7 + 11 + 13 + 17 + 19 + 23 + 29 + 39 + 31 + 37 + 40 + 41 + 43 + 47 + 53 + 59 + 61 = 570
    var acc = 0
    acc += ret_in_field_push()
    acc += ret_in_field_assign()
    acc += ret_in_ident_push()
    acc += ret_in_field_cow()
    acc += ret_in_index_assign()
    acc += ret_in_index_expr()
    acc += ret_in_conditional_push(true)
    acc += ret_in_conditional_push(false)
    acc += ret_in_list_and_record_ctor()
    acc += ret_in_nested_return()
    acc += break_in_field_push_loop()
    acc += ret_in_dyn_call_arg()
    acc += ret_in_temp_dyn_call_arg()
    acc += ret_in_inout_dyn_call_arg()
    acc += ret_in_closure_call_arg()
    acc += ret_in_temp_closure_call_arg()
    acc += ret_in_closure_multi_arg_temp()
    acc
}
"#;
    let prog = parse(src).expect("parse early-return codegen test");
    let rep = taut_verify::check_program(&prog);
    assert!(rep.ok, "verify failed: {:?}", rep.diagnostics);

    // 1. Cranelift JIT: must compile cleanly and return 570
    let jit = taut_codegen::JitProgram::compile(&prog).expect("Cranelift JIT compile");
    assert_eq!(jit.call_0("main").expect("JIT main"), 570);

    // 2. LLVM AOT: must emit valid IR, compile at -O2, return 570, and leak 0 RC objects!
    let pid = std::process::id();
    let bin = std::env::temp_dir().join(format!("taut_early_ret_rhs_{}", pid));
    let mut opts = BuildOptions {
        opt_level: "O2".into(),
        ..Default::default()
    };
    opts.apply_verified_mir(&rep.mir);
    let (_art, run) = compile_and_run_for_test(&prog, &bin, &opts).expect("LLVM AOT compile/run");
    let out = String::from_utf8_lossy(&run.stdout);
    assert!(
        run.status.success()
            && out.contains("main() => 570")
            && out.contains("live_objects=0"),
        "early-return in assign/call RHS failed in LLVM AOT:\nstdout={}\nstderr={}",
        out,
        String::from_utf8_lossy(&run.stderr)
    );
}

#[test]
fn llvm_aot_store_clear_releases_elements_immediately_and_invalidates_handles() {
    let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let root_dir = manifest_dir.parent().unwrap().parent().unwrap();
    let src = r#"
import std.collections.store

extern "C" {
    fn taut_rt_live_objects() Int
}

pub fn main() Int {
    var st = store.Store[Text].new()
    var first = store.Handle { index = -1, gen = 0 }
    var handles List[store.Handle] = []
    var i = 0
    while i < 256 {
        let s = "item_" ++ byte_to_text(65 + (i % 26)) ++ byte_to_text(48 + (i % 10))
        let h = st.insert(s)
        handles = push(handles, h)
        if i == 0 {
            first = h
        }
        i += 1
    }
    // Also exercise remove() bumping slot 0's generation above initial epoch before clear()
    assert st.remove(first)
    let second = st.insert("reused_slot_0")
    assert st.get(first).is_none()
    assert st.get(second).unwrap_or("") == "reused_slot_0"

    let live_before = unsafe { taut_rt_live_objects() }
    assert live_before >= 250

    // Remove 200 elements individually: Dense SlotMap MUST release all 200 Text objects IMMEDIATELY!
    var r = 1
    while r <= 200 {
        assert st.remove(handles[r])
        r += 1
    }
    let live_after_remove = unsafe { taut_rt_live_objects() }
    assert live_before - live_after_remove >= 190
    assert st.len() == 56

    st.clear()
    let live_after = unsafe { taut_rt_live_objects() }
    // While `st` is still alive, all remaining Text elements MUST already be released (only Store + empty lists + handles list)!
    assert live_after <= 20

    // Re-inserting after clear() MUST NOT resurrect either `first` or `second`!
    let fresh = st.insert("post_clear_val")
    assert !st.is_valid(first) && st.get(first).is_none()
    assert !st.is_valid(second) && st.get(second).is_none()
    assert st.is_valid(fresh) && st.get(fresh).unwrap_or("") == "post_clear_val"
    assert st.len() == 1
    1
}
"#;
    let pid = std::process::id();
    let _ = fs::create_dir_all(root_dir.join("target"));
    let entry = root_dir
        .join("target")
        .join(format!("test_store_clear_live_{}.taut", pid));
    fs::write(&entry, src).expect("write store clear test");
    let prog = taut_syntax::load_program_with_imports(&entry).expect("load store clear test");
    let _ = fs::remove_file(&entry);
    let rep = taut_verify::check_program(&prog);
    assert!(rep.ok, "verify failed: {:?}", rep.diagnostics);

    let bin = std::env::temp_dir().join(format!("taut_store_clear_live_{}", pid));
    let mut opts = BuildOptions {
        opt_level: "O2".into(),
        ..Default::default()
    };
    opts.apply_verified_mir(&rep.mir);
    let (_art, run) = compile_and_run_for_test(&prog, &bin, &opts).expect("LLVM AOT compile/run");
    let out = String::from_utf8_lossy(&run.stdout);
    assert!(
        run.status.success()
            && out.contains("main() => 1")
            && out.contains("live_objects=0"),
        "Store.clear live-object release & handle invalidation failed:\nstdout={}\nstderr={}",
        out,
        String::from_utf8_lossy(&run.stderr)
    );
}

#[test]
fn llvm_aot_m2_realloc_arena_loop_hoist_int32_field_and_pdqsort_adversarial() {
    let root_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    let src = r#"
import std.mem
import std.core.types
import std.core.ops
import std.collections.algo

pub record Pair {
    a Int
    b Int
}

pub record Int32Box {
    xs List[Int32]
}

@mem.arena
fn test_arena_push_never_reallocs() Int {
    var xs List[Int] = []
    var i = 0
    while i < 128 {
        xs = push(xs, i * 3 + 1)
        i += 1
    }
    var ps List[Pair] = []
    var j = 0
    while j < 64 {
        ps = push(ps, Pair { a = j, b = j * 2 })
        j += 1
    }
    var n32 List[Int32] = []
    var k = 0
    while k < 64 {
        n32 = push(n32, (k - 10) as Int32)
        k += 1
    }
    xs[127] + ps[63].b + (n32[63] as Int)
}

fn zero_iter_loop_no_cow(inout xs List[Int], n Int) {
    var i = 0
    while i < n {
        xs[i] = i * 10
        i += 1
    }
}

pub fn main() Int {
    // 1. Arena objects (rc == -2) MUST grow cleanly inside slab without calling realloc()
    let a_sum = test_arena_push_never_reallocs()
    assert a_sum == (127 * 3 + 1) + (63 * 2) + 53

    // 2. Heap realloc growth + shared alias COW preservation for Int, Int32, and flat POD lists
    var h_int List[Int] = []
    var i = 0
    while i < 200 {
        h_int = push(h_int, i)
        i += 1
    }
    let snap_int = h_int
    // 0-iteration hoisted loop on shared alias MUST NOT mutate or corrupt `snap_int`
    zero_iter_loop_no_cow(h_int, 0)
    assert snap_int[0] == 0 && h_int[0] == 0
    // Multi-iteration hoisted loop on shared alias MUST COW once and keep `snap_int` intact
    zero_iter_loop_no_cow(h_int, 5)
    assert snap_int[0] == 0 && snap_int[4] == 4
    assert h_int[0] == 0 && h_int[4] == 40
    h_int = push(h_int, 999)
    assert len(snap_int) == 200 && len(h_int) == 201 && h_int[200] == 999

    // 3. Flat Int32 record-field index write + COW isolation
    var bx = Int32Box { xs = list_filled(32, -1 as Int32) }
    let bx_snap = bx
    var m = 0
    while m < 32 {
        bx.xs[m] = (m * 7 - 50) as Int32
        m += 1
    }
    assert (bx_snap.xs[0] as Int) == -1 && (bx_snap.xs[31] as Int) == -1
    assert (bx.xs[0] as Int) == -50 && (bx.xs[31] as Int) == 167

    // 4. Flat POD list realloc + pop_shrink + COW isolation
    var pods List[Pair] = []
    var p = 0
    while p < 100 {
        pods = push(pods, Pair { a = p, b = p * 10 })
        p += 1
    }
    let pod_snap = pods
    pods = list_pop_shrink(pods)
    pods = push(pods, Pair { a = 777, b = 888 })
    assert pod_snap[99].a == 99 && pod_snap[99].b == 990
    assert pods[99].a == 777 && pods[99].b == 888

    // 5. pdqsort / BlockQuicksort adversarial suites (all-equal, sorted, reversed, organ-pipe, few-unique, NaN floats)
    var eq_xs = list_filled(300, 42)
    algo.sort(eq_xs)
    assert algo.is_sorted(eq_xs) && eq_xs[0] == 42 && eq_xs[299] == 42

    var sorted_xs = list_filled(300, 0)
    var rev_xs = list_filled(300, 0)
    var pipe_xs = list_filled(300, 0)
    var few_xs = list_filled(300, 0)
    var s = 0
    while s < 300 {
        sorted_xs[s] = s
        rev_xs[s] = 299 - s
        pipe_xs[s] = if s < 150 { s } else { 299 - s }
        few_xs[s] = (s * 7) % 5
        s += 1
    }
    algo.sort(sorted_xs)
    algo.sort(rev_xs)
    algo.sort(pipe_xs)
    algo.sort(few_xs)
    assert algo.is_sorted(sorted_xs) && sorted_xs[0] == 0 && sorted_xs[299] == 299
    assert algo.is_sorted(rev_xs) && rev_xs[0] == 0 && rev_xs[299] == 299
    assert algo.is_sorted(pipe_xs) && pipe_xs[0] == 0 && pipe_xs[299] == 149
    assert algo.is_sorted(few_xs) && few_xs[0] == 0 && few_xs[299] == 4

    // Custom comparator (descending) on 300 elements
    algo.sort_by(rev_xs, |x Int, y Int| y.cmp(x))
    assert rev_xs[0] == 299 && rev_xs[299] == 0

    // Float sort with NaN values (NaN orders cleanly at the end without corrupting partition)
    var flts List[Float] = [3.5, 0.0 / 0.0, -2.0, 1.0, 0.0 / 0.0, 0.0]
    var fi = 0
    while fi < 150 {
        flts = push(flts, int_to_float((fi * 37) % 19 - 9))
        fi += 1
    }
    algo.sort(flts)
    assert algo.is_sorted(flts)
    assert flts[0] == -9.0
    assert float_is_nan(flts[len(flts) - 1]) && float_is_nan(flts[len(flts) - 2])

    1
}
"#;
    let pid = std::process::id();
    let _ = fs::create_dir_all(root_dir.join("target"));
    let entry = root_dir
        .join("target")
        .join(format!("test_m2_perf_soundness_{}.taut", pid));
    fs::write(&entry, src).expect("write m2 test");
    let prog = taut_syntax::load_program_with_imports(&entry).expect("load m2 test");
    let _ = fs::remove_file(&entry);
    let rep = taut_verify::check_program(&prog);
    assert!(rep.ok, "verify failed: {:?}", rep.diagnostics);

    // Verify Cranelift JIT matches!
    let jit = taut_codegen::JitProgram::compile(&prog).expect("Cranelift JIT compile");
    assert_eq!(jit.call_0("main").expect("JIT main"), 1);

    // Verify LLVM AOT matches with zero leaks!
    let bin = std::env::temp_dir().join(format!("taut_m2_perf_soundness_{}", pid));
    let mut opts = BuildOptions {
        opt_level: "O2".into(),
        ..Default::default()
    };
    opts.apply_verified_mir(&rep.mir);
    let (_art, run) = compile_and_run_for_test(&prog, &bin, &opts).expect("LLVM AOT compile/run");
    let out = String::from_utf8_lossy(&run.stdout);
    assert!(
        run.status.success()
            && out.contains("main() => 1")
            && out.contains("live_objects=0"),
        "M2 realloc/arena/loop-hoist/int32-field/pdqsort AOT test failed:\nstdout={}\nstderr={}",
        out,
        String::from_utf8_lossy(&run.stderr)
    );
}

#[test]
fn mir_milestone3_casts_records_and_pure_calls_differential_parity_with_jit_and_llvm_aot() {
    let src = r#"
pub record Vec2 {
    x Int
    y Int
}

pub pure fn mix_casts(v Int, pad Int) Int
    ensures result >= -2147483648
{
    let _ = pad
    let u8v = (v as UInt8) as Int
    let i8v = (v as Int8) as Int
    let u16v = (v as UInt16) as Int
    let i16v = (v as Int16) as Int
    u8v + i8v * 3 + u16v * 5 + i16v * 7
}

pub pure fn narrow_u8_wrap_arith(a Int, b Int) Int
    ensures result >= 0 && result <= 255
{
    let x = a as UInt8
    let y = b as UInt8
    let z = x + y
    z as Int
}

pub pure fn narrow_i8_neg_wrap(a Int, pad Int) Int
    ensures result >= -128 && result <= 127
{
    let _ = pad
    let x = a as Int8
    let nx = -x
    nx as Int
}

pub pure fn shift_vec2(p Vec2, dx Int, dy Int) Vec2
    requires p.x >= -100000 && p.x <= 100000 && p.y >= -100000 && p.y <= 100000
    requires dx >= -100000 && dx <= 100000 && dy >= -100000 && dy <= 100000
    ensures result.x == p.x + dx && result.y == p.y + dy
{
    Vec2 { x = p.x + dx, y = p.y + dy }
}

pub pure fn record_cow_and_call(a Int, b Int) Int
    requires a >= -10000 && a <= 10000 && b >= -10000 && b <= 10000
    ensures result == a * 100 + (a + b + 5) * 10 + (b + 12)
{
    let orig = Vec2 { x = a, y = b }
    var copy = orig
    copy.x += 5
    copy.y += 12
    let shifted = shift_vec2(copy, b, 0)
    orig.x * 100 + shifted.x * 10 + shifted.y
}

pub pure fn record_branch_and_loop(a Int, b Int) Int
    requires a >= -1000 && a <= 1000 && b >= -1000 && b <= 1000
    ensures result >= -1000000
{
    var px = a
    var py = b
    if a < 0 {
        px = -a
        py = b + 1
    }
    var p = Vec2 { x = px, y = py }
    var steps = 3
    if b >= 0 && b <= 10 {
        steps = b
    }
    var i = 0
    while i < steps
        invariant i >= 0 && i <= steps && p.x >= 0 && p.x <= 1000 + i * 2 && p.y >= -1000 - i && p.y <= 1001
        decreases steps - i
    {
        p.x += 2
        p.y -= 1
        i += 1
    }
    p.x * 31 + p.y
}

pub pure fn record_if_merge_eval(a Int, b Int) Int {
    let m = if a >= 0 { Vec2 { x = a, y = b } } else { Vec2 { x = -a, y = b + 1 } }
    m.x * 17 + m.y
}

pub fn main() Int {
    let xs = [-129, -128, -1, 0, 127, 128, 255, 256]
    var i = 0
    while i < len(xs) {
        let a = xs[i]
        let b = xs[len(xs) - 1 - i]
        if a >= -1000 && a <= 1000 && b >= -1000 && b <= 1000 {
            print(mix_casts(a, b))
            print(narrow_u8_wrap_arith(a, b))
            print(narrow_i8_neg_wrap(a, b))
            print(record_cow_and_call(a, b))
            print(record_branch_and_loop(a, b))
            print(record_if_merge_eval(a, b))
        }
        i += 1
    }
    0
}
"#;
    let prog = parse(src).expect("parse Milestone 3 differential test");
    let rep = taut_verify::check_program(&prog);
    assert!(rep.ok, "legacy verify failed: {:?}", rep.diagnostics);

    // Parallel MIR Milestone 3 verifier must prove EVERY contracted pure fn!
    let mir_rep = taut_verify::verify_program_via_mir(&prog);
    for fname in [
        "mix_casts",
        "narrow_u8_wrap_arith",
        "narrow_i8_neg_wrap",
        "shift_vec2",
        "record_cow_and_call",
        "record_branch_and_loop",
    ] {
        assert_eq!(
            mir_rep.outcome_of(fname),
            Some(&taut_verify::MirVerifyOutcome::Proved),
            "MIR verifier Milestone 3 failed to prove `{}`: {:?}",
            fname,
            mir_rep.outcome_of(fname)
        );
    }

    let base_mir = taut_mir::lower_program_to_mir(&prog);
    taut_mir::verify_mir_program(&base_mir).expect("base MIR invalid");
    let opt_mir = taut_mir::lower_program_to_ssa_mir(&prog, &rep.mir.to_mir_hints());
    taut_mir::verify_mir_program(&opt_mir).expect("opt MIR invalid");

    let jit = taut_codegen::JitProgram::compile(&prog).expect("Cranelift JIT compile");

    let pid = std::process::id();
    let bin = std::env::temp_dir().join(format!("taut_mir_m3_diff_{}", pid));
    let mut opts = BuildOptions {
        opt_level: "O2".into(),
        ..Default::default()
    };
    opts.apply_verified_mir(&rep.mir);
    opts.apply_ssa_mir(&opt_mir);
    let (_art, run) = compile_and_run_for_test(&prog, &bin, &opts).expect("LLVM AOT compile/run");
    let stdout = String::from_utf8_lossy(&run.stdout);
    assert!(
        run.status.success() && stdout.contains("main() => 0") && stdout.contains("live_objects=0"),
        "LLVM AOT Milestone 3 differential run failed:\nstdout={}\nstderr={}",
        stdout,
        String::from_utf8_lossy(&run.stderr)
    );

    let llvm_vals: Vec<i64> = stdout
        .lines()
        .filter_map(|line| line.trim().parse::<i64>().ok())
        .collect();
    let xs = [-129i64, -128, -1, 0, 127, 128, 255, 256];
    assert_eq!(llvm_vals.len(), xs.len() * 6, "unexpected LLVM output:\n{}", stdout);

    for (idx, &a) in xs.iter().enumerate() {
        let b = xs[xs.len() - 1 - idx];
        let base_off = idx * 6;

        // 1. mix_casts(a, b)
        let m1_base = taut_mir::eval_mir_fn(
            &base_mir,
            "mix_casts",
            &[taut_mir::MirValue::Int(a), taut_mir::MirValue::Int(b)],
        )
        .unwrap()
        .as_i64()
        .unwrap();
        let m1_opt = taut_mir::eval_mir_fn(
            &opt_mir,
            "mix_casts",
            &[taut_mir::MirValue::Int(a), taut_mir::MirValue::Int(b)],
        )
        .unwrap()
        .as_i64()
        .unwrap();
        let j1 = jit.call_2("mix_casts", a, b).unwrap();
        assert_eq!((m1_base, m1_opt, j1), (llvm_vals[base_off], llvm_vals[base_off], llvm_vals[base_off]), "mix_casts({})", a);

        // 2. narrow_u8_wrap_arith(a, b)
        let m2_base = taut_mir::eval_mir_fn(
            &base_mir,
            "narrow_u8_wrap_arith",
            &[taut_mir::MirValue::Int(a), taut_mir::MirValue::Int(b)],
        )
        .unwrap()
        .as_i64()
        .unwrap();
        let m2_opt = taut_mir::eval_mir_fn(
            &opt_mir,
            "narrow_u8_wrap_arith",
            &[taut_mir::MirValue::Int(a), taut_mir::MirValue::Int(b)],
        )
        .unwrap()
        .as_i64()
        .unwrap();
        let j2 = jit.call_2("narrow_u8_wrap_arith", a, b).unwrap();
        assert_eq!((m2_base, m2_opt, j2), (llvm_vals[base_off + 1], llvm_vals[base_off + 1], llvm_vals[base_off + 1]), "narrow_u8_wrap_arith({}, {})", a, b);

        // 3. narrow_i8_neg_wrap(a, b)
        let m3_base = taut_mir::eval_mir_fn(
            &base_mir,
            "narrow_i8_neg_wrap",
            &[taut_mir::MirValue::Int(a), taut_mir::MirValue::Int(b)],
        )
        .unwrap()
        .as_i64()
        .unwrap();
        let m3_opt = taut_mir::eval_mir_fn(
            &opt_mir,
            "narrow_i8_neg_wrap",
            &[taut_mir::MirValue::Int(a), taut_mir::MirValue::Int(b)],
        )
        .unwrap()
        .as_i64()
        .unwrap();
        let j3 = jit.call_2("narrow_i8_neg_wrap", a, b).unwrap();
        assert_eq!((m3_base, m3_opt, j3), (llvm_vals[base_off + 2], llvm_vals[base_off + 2], llvm_vals[base_off + 2]), "narrow_i8_neg_wrap({})", a);

        // 4. record_cow_and_call(a, b)
        let m4_base = taut_mir::eval_mir_fn(
            &base_mir,
            "record_cow_and_call",
            &[taut_mir::MirValue::Int(a), taut_mir::MirValue::Int(b)],
        )
        .unwrap()
        .as_i64()
        .unwrap();
        let m4_opt = taut_mir::eval_mir_fn(
            &opt_mir,
            "record_cow_and_call",
            &[taut_mir::MirValue::Int(a), taut_mir::MirValue::Int(b)],
        )
        .unwrap()
        .as_i64()
        .unwrap();
        let j4 = jit.call_2("record_cow_and_call", a, b).unwrap();
        assert_eq!((m4_base, m4_opt, j4), (llvm_vals[base_off + 3], llvm_vals[base_off + 3], llvm_vals[base_off + 3]), "record_cow_and_call({}, {})", a, b);

        // 5. record_branch_and_loop(a, b)
        let m5_base = taut_mir::eval_mir_fn(
            &base_mir,
            "record_branch_and_loop",
            &[taut_mir::MirValue::Int(a), taut_mir::MirValue::Int(b)],
        )
        .unwrap()
        .as_i64()
        .unwrap();
        let m5_opt = taut_mir::eval_mir_fn(
            &opt_mir,
            "record_branch_and_loop",
            &[taut_mir::MirValue::Int(a), taut_mir::MirValue::Int(b)],
        )
        .unwrap()
        .as_i64()
        .unwrap();
        let j5 = jit.call_2("record_branch_and_loop", a, b).unwrap();
        assert_eq!((m5_base, m5_opt, j5), (llvm_vals[base_off + 4], llvm_vals[base_off + 4], llvm_vals[base_off + 4]), "record_branch_and_loop({}, {})", a, b);

        // 6. record_if_merge_eval(a, b)
        let m6_base = taut_mir::eval_mir_fn(
            &base_mir,
            "record_if_merge_eval",
            &[taut_mir::MirValue::Int(a), taut_mir::MirValue::Int(b)],
        )
        .unwrap()
        .as_i64()
        .unwrap();
        let m6_opt = taut_mir::eval_mir_fn(
            &opt_mir,
            "record_if_merge_eval",
            &[taut_mir::MirValue::Int(a), taut_mir::MirValue::Int(b)],
        )
        .unwrap()
        .as_i64()
        .unwrap();
        let j6 = jit.call_2("record_if_merge_eval", a, b).unwrap();
        assert_eq!((m6_base, m6_opt, j6), (llvm_vals[base_off + 5], llvm_vals[base_off + 5], llvm_vals[base_off + 5]), "record_if_merge_eval({}, {})", a, b);
    }
}

#[test]
fn p0_tg_matmul_exact_and_unimplemented_tg_host_fail_closed_jit_and_aot() {
    let root_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    let pid = std::process::id();

    // 1. Exact `tg_matmul([2], [3]) => 6` across Float32, Float, Float16, BFloat16 + 2x3 @ 3x2,
    //    AND coexist with an unexecuted `@gpu.graph` using `tg_rmsnorm`/`tg_add` for shader export!
    let ok_src = r#"
import std.nn.gpu
import std.core.types
import std.gpu.tensor

@gpu.graph("tensor_dataflow")
pub pure fn mm_1x1(a tensor.Matrix[1, 1, Float32], b tensor.Matrix[1, 1, Float32]) tensor.Matrix[1, 1, Float32] {
    tensor.tg_matmul(a, b)
}

@gpu.graph("tensor_dataflow")
pub pure fn gpu_only_norm_add(
    x  tensor.Matrix[4, 4, Float16],
    nw tensor.Matrix[1, 4, Float16],
    b  tensor.Matrix[4, 4, Float16],
) tensor.Matrix[4, 4, Float16] {
    let h = tensor.tg_rmsnorm(x, nw)
    tensor.tg_add(h, b)
}

pub fn main() Int {
    // Core acceptance check: tg_matmul([2], [3]) == 6
    let a1 tensor.Matrix[1, 1, Float32] = tensor.tensor2d_from_data(1, 1, [2.0 as Float32])
    let b1 tensor.Matrix[1, 1, Float32] = tensor.tensor2d_from_data(1, 1, [3.0 as Float32])
    let c1 tensor.Matrix[1, 1, Float32] = mm_1x1(a1, b1)
    let r_f32 = float_to_int(c1.data[0] as Float)
    assert r_f32 == 6

    // Float64 / Float
    let af tensor.Matrix[1, 1, Float] = tensor.tensor2d_of(1, 1, [2.0])
    let bf tensor.Matrix[1, 1, Float] = tensor.tensor2d_of(1, 1, [3.0])
    let cf tensor.Matrix[1, 1, Float] = tensor.tg_matmul(af, bf)
    assert float_to_int(cf.data[0]) == 6

    // Float16 & BFloat16
    let ah tensor.Matrix[1, 1, Float16] = tensor.tensor2d_of(1, 1, [2.0 as Float16])
    let bh tensor.Matrix[1, 1, Float16] = tensor.tensor2d_of(1, 1, [3.0 as Float16])
    let ch tensor.Matrix[1, 1, Float16] = tensor.tg_matmul(ah, bh)
    assert float_to_int(ch.data[0] as Float) == 6

    let ab tensor.Matrix[1, 1, BFloat16] = tensor.tensor2d_of(1, 1, [2.0 as BFloat16])
    let bb tensor.Matrix[1, 1, BFloat16] = tensor.tensor2d_of(1, 1, [3.0 as BFloat16])
    let cb tensor.Matrix[1, 1, BFloat16] = tensor.tg_matmul(ab, bb)
    assert float_to_int(cb.data[0] as Float) == 6

    // 2x3 @ 3x2 = [[58, 64], [139, 154]]
    let a23 tensor.Matrix[2, 3, Float32] = tensor.tensor2d_from_data(2, 3, [
        1.0 as Float32, 2.0 as Float32, 3.0 as Float32,
        4.0 as Float32, 5.0 as Float32, 6.0 as Float32,
    ])
    let b32 tensor.Matrix[3, 2, Float32] = tensor.tensor2d_from_data(3, 2, [
        7.0 as Float32, 8.0 as Float32,
        9.0 as Float32, 10.0 as Float32,
        11.0 as Float32, 12.0 as Float32,
    ])
    let c22 tensor.Matrix[2, 2, Float32] = tensor.tg_matmul(a23, b32)
    assert c22.rows == 2 && c22.cols == 2 && len(c22.data) == 4
    assert float_to_int(c22.data[0] as Float) == 58
    assert float_to_int(c22.data[1] as Float) == 64
    assert float_to_int(c22.data[2] as Float) == 139
    assert float_to_int(c22.data[3] as Float) == 154

    r_f32
}
"#;
    let entry_ok = root_dir
        .join("target")
        .join(format!("test_p0_tg_matmul_ok_{}.taut", pid));
    fs::write(&entry_ok, ok_src).expect("write tg_matmul ok test");
    let prog_ok = taut_syntax::load_program_with_imports(&entry_ok).expect("load tg_matmul ok test");
    let _ = fs::remove_file(&entry_ok);
    let rep_ok = taut_verify::check_program(&prog_ok);
    assert!(rep_ok.ok, "tg_matmul ok verify failed: {:?}", rep_ok.diagnostics);

    // Cranelift JIT check (zero leaks)
    {
        let _guard = PERCEUS_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        taut_codegen::perceus::reset_stats();
        let jit = taut_codegen::JitProgram::compile(&prog_ok).expect("JIT compile tg_matmul ok");
        assert_eq!(jit.call_0("main").expect("JIT run tg_matmul ok"), 6);
        let st = taut_codegen::perceus::snapshot_stats();
        assert_eq!(st.live_objects, 0, "JIT tg_matmul leaked objects: {:?}", st);
    }

    // LLVM AOT check (zero leaks)
    let bin_ok = std::env::temp_dir().join(format!("taut_p0_tg_matmul_ok_{}", pid));
    let mut opts_ok = BuildOptions {
        opt_level: "O2".into(),
        ..Default::default()
    };
    opts_ok.apply_verified_mir(&rep_ok.mir);
    let (_art, run_ok) = compile_and_run_for_test(&prog_ok, &bin_ok, &opts_ok).expect("AOT tg_matmul ok");
    let out_ok = String::from_utf8_lossy(&run_ok.stdout);
    assert!(
        run_ok.status.success() && out_ok.contains("main() => 6") && out_ok.contains("live_objects=0"),
        "AOT tg_matmul ok failed:\nstdout={}\nstderr={}",
        out_ok,
        String::from_utf8_lossy(&run_ok.stderr)
    );

    // 2. Unsupported host operations, non-float inputs and malformed buffers MUST fail
    //    explicitly in BOTH Cranelift JIT and LLVM AOT — never silently returning placeholder data!
    let fail_cases: &[(&str, &str)] = &[
        (
            "tg_rmsnorm",
            r#"
import std.core.types
import std.gpu.tensor
pub fn main() Int {
    let x tensor.Matrix[1, 2, Float32] = tensor.tensor2d_from_data(1, 2, [1.0 as Float32, 2.0 as Float32])
    let nw tensor.Tensor2D[Float32] = tensor.Tensor2D { rows = 1, cols = 2, data = [1.0 as Float32] }
    let y = tensor.tg_rmsnorm(x, nw)
    float_to_int(y.data[0] as Float)
}
"#,
        ),
        (
            "tg_rmsnorm",
            r#"
import std.gpu.tensor
pub fn main() Int {
    let x = tensor.tensor2d_of(1, 1, [2 as tensor.Q4_0])
    let y = tensor.tg_rmsnorm(x, x)
    y.rows
}
"#,
        ),
        (
            "tg_qmatmul",
            r#"
import std.core.types
import std.gpu.tensor
pub fn main() Int {
    let a tensor.Matrix[1, 1, Float16] = tensor.tensor2d_of(1, 1, [2.0 as Float16])
    let b tensor.Matrix[1, 1, tensor.Q4_0] = tensor.tensor2d_of(1, 1, [3 as tensor.Q4_0])
    let c = tensor.tg_qmatmul(a, b)
    float_to_int(c.data[0] as Float)
}
"#,
        ),
        (
            "tg_matmul",
            r#"
import std.core.types
import std.gpu.tensor
pub fn main() Int {
    let a tensor.Matrix[1, 1, tensor.Q4_0] = tensor.tensor2d_of(1, 1, [2 as tensor.Q4_0])
    let b tensor.Matrix[1, 1, tensor.Q4_0] = tensor.tensor2d_of(1, 1, [3 as tensor.Q4_0])
    let c = tensor.tg_matmul(a, b)
    c.data[0] as Int
}
"#,
        ),
        (
            "tg_mul",
            r#"
import std.gpu.tensor
pub fn main() Int {
    let a = tensor.tensor2d_of(1, 1, [2 as tensor.Q4_0])
    let y = tensor.tg_mul(a, a)
    y.rows
}
"#,
        ),
        (
            "tg_sub",
            r#"
import std.gpu.tensor
pub fn main() Int {
    let a = tensor.tensor2d_of(1, 1, [2 as tensor.Q4_0])
    let y = tensor.tg_sub(a, a)
    y.rows
}
"#,
        ),
        (
            "tg_scale",
            r#"
import std.gpu.tensor
pub fn main() Int {
    let a = tensor.tensor2d_of(1, 1, [2 as tensor.Q4_0])
    let y = tensor.tg_scale(a, 2.0)
    y.rows
}
"#,
        ),
        (
            "tg_mul",
            r#"
import std.gpu.tensor
pub fn main() Int {
    let a = tensor.tensor2d_from_data(1, 2, [1.0 as Float32, 2.0 as Float32])
    let b tensor.Tensor2D[Float32] = tensor.Tensor2D { rows = 1, cols = 2, data = [1.0 as Float32] }
    let y = tensor.tg_mul(a, b)
    y.rows
}
"#,
        ),
        (
            "tg_sub",
            r#"
import std.gpu.tensor
pub fn main() Int {
    let a = tensor.tensor2d_from_data(1, 2, [1.0 as Float32, 2.0 as Float32])
    let b tensor.Tensor2D[Float32] = tensor.Tensor2D { rows = 1, cols = 2, data = [1.0 as Float32, 2.0 as Float32, 3.0 as Float32] }
    let y = tensor.tg_sub(a, b)
    y.rows
}
"#,
        ),
    ];

    for (op_name, src) in fail_cases {
        let entry = root_dir
            .join("target")
            .join(format!("test_p0_tg_fail_{}_{}.taut", op_name, pid));
        fs::write(&entry, src).expect("write tg fail test");
        let prog = taut_syntax::load_program_with_imports(&entry).expect("load tg fail test");
        let _ = fs::remove_file(&entry);
        let rep = taut_verify::check_program(&prog);
        assert!(
            rep.ok,
            "static verification for `{}` should pass so @gpu.graph shape proofs stay intact: {:?}",
            op_name,
            rep.diagnostics
        );

        // Cranelift JIT MUST return Err naming the primitive
        {
            let _guard = PERCEUS_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            taut_codegen::perceus::reset_stats();
            let jit = taut_codegen::JitProgram::compile(&prog).expect("JIT compile tg fail test");
            let err = jit
                .call_0("main")
                .expect_err(&format!("JIT host call to `{}` MUST fail explicitly", op_name));
            assert!(
                err.contains(op_name) && err.contains("no equivalent CPU host implementation"),
                "unexpected JIT error for `{}`: {}",
                op_name,
                err
            );
            let st = taut_codegen::perceus::snapshot_stats();
            assert_eq!(st.live_objects, 0, "JIT fail path for `{}` leaked: {:?}", op_name, st);
        }

        // LLVM AOT MUST exit non-zero with clear stderr naming the primitive
        let bin = std::env::temp_dir().join(format!("taut_p0_tg_fail_{}_{}", op_name, pid));
        let mut opts = BuildOptions {
            opt_level: "O2".into(),
            ..Default::default()
        };
        opts.apply_verified_mir(&rep.mir);
        let (_art, run) = compile_and_run_for_test(&prog, &bin, &opts).expect("AOT compile tg fail test");
        let stderr = String::from_utf8_lossy(&run.stderr);
        assert!(
            !run.status.success()
                && stderr.contains(op_name)
                && stderr.contains("no equivalent CPU host implementation"),
            "AOT host call to `{}` MUST exit non-zero with clear error:\nstatus={:?}\nstdout={}\nstderr={}",
            op_name,
            run.status,
            String::from_utf8_lossy(&run.stdout),
            stderr
        );
    }

    // 3. Same-thread JIT (including `taut test` non-abort mode): MUST stop immediately after
    //    `tg_host_unsupported` without ever reading/printing the placeholder value!
    let stop_same_thread_src = r#"
import std.core.types
import std.gpu.tensor
pub fn main() Int {
    let x tensor.Matrix[1, 1, Float32] = tensor.tensor2d_from_data(1, 1, [2.0 as Float32])
    let nw tensor.Tensor2D[Float32] = tensor.Tensor2D { rows = 1, cols = 1, data = [1.0 as Float32, 1.0 as Float32] }
    let y = tensor.tg_rmsnorm(x, nw)
    let _ = print(999111)
    let v = float_to_int(y.data[0] as Float)
    let _ = print(v)
    v
}
"#;
    let entry_st = root_dir
        .join("target")
        .join(format!("test_p0_tg_stop_same_thread_{}.taut", pid));
    fs::write(&entry_st, stop_same_thread_src).expect("write same-thread stop test");
    let prog_st = taut_syntax::load_program_with_imports(&entry_st).expect("load same-thread stop test");
    let _ = fs::remove_file(&entry_st);
    let rep_st = taut_verify::check_program(&prog_st);
    assert!(rep_st.ok, "same-thread stop verify failed: {:?}", rep_st.diagnostics);
    {
        let _guard = PERCEUS_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        taut_codegen::perceus::reset_stats();
        let _ = taut_codegen::perceus::taut_rt_print_int(0);
        let jit = taut_codegen::JitProgram::compile(&prog_st).expect("JIT compile same-thread stop");
        let err = jit
            .call_0("main")
            .expect_err("same-thread tg_rmsnorm MUST fail");
        assert!(
            err.contains("tg_rmsnorm") && err.contains("no equivalent CPU host implementation"),
            "unexpected same-thread error: {}",
            err
        );
        assert_eq!(
            taut_codegen::JitProgram::last_printed(),
            0,
            "same-thread JIT MUST abort immediately before printing placeholder value"
        );
        let st = taut_codegen::perceus::snapshot_stats();
        assert_eq!(st.live_objects, 0, "same-thread JIT abort leaked objects: {:?}", st);
    }

    // 4. Worker thread (`thread_spawn` + `thread_join`) AND M:N task (`task_spawn` + `task_join`):
    //    worker calling RMSNorm with malformed weights MUST abort immediately without handing placeholder `2`
    //    back to parent, and parent MUST observably fail in BOTH JIT and LLVM AOT!
    let worker_cases: &[(&str, &str)] = &[
        (
            "thread_spawn",
            r#"
import std.core.types
import std.gpu.tensor
pub fn main() Int {
    let tid = thread_spawn(|| {
        let x tensor.Matrix[1, 1, Float32] = tensor.tensor2d_from_data(1, 1, [2.0 as Float32])
        let nw tensor.Tensor2D[Float32] = tensor.Tensor2D { rows = 1, cols = 1, data = [1.0 as Float32, 1.0 as Float32] }
        let y = tensor.tg_rmsnorm(x, nw)
        let _ = print(777111)
        float_to_int(y.data[0] as Float)
    })
    let res = thread_join(tid)
    let _ = print(888111)
    assert res == 2
    res
}
"#,
        ),
        (
            "task_spawn",
            r#"
import std.core.types
import std.gpu.tensor
pub fn main() Int {
    let h = task_spawn(|| {
        let x tensor.Matrix[1, 1, Float32] = tensor.tensor2d_from_data(1, 1, [2.0 as Float32])
        let nw tensor.Tensor2D[Float32] = tensor.Tensor2D { rows = 1, cols = 1, data = [1.0 as Float32, 1.0 as Float32] }
        let y = tensor.tg_rmsnorm(x, nw)
        let _ = print(777222)
        float_to_int(y.data[0] as Float)
    })
    let res = task_join(h)
    let _ = print(888222)
    assert res == 2
    res
}
"#,
        ),
    ];

    for (kind, src) in worker_cases {
        let entry = root_dir
            .join("target")
            .join(format!("test_p0_tg_worker_{}_{}.taut", kind, pid));
        fs::write(&entry, src).expect("write worker fail test");
        let prog = taut_syntax::load_program_with_imports(&entry).expect("load worker fail test");
        let _ = fs::remove_file(&entry);
        let rep = taut_verify::check_program(&prog);
        assert!(rep.ok, "worker `{}` verify failed: {:?}", kind, rep.diagnostics);

        // Cranelift JIT: worker error MUST propagate to caller, neither worker nor parent prints
        // post-error markers, and `live_objects == 0`!
        {
            let _guard = PERCEUS_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            taut_codegen::perceus::reset_stats();
            let _ = taut_codegen::perceus::taut_rt_print_int(0);
            let jit = taut_codegen::JitProgram::compile(&prog).expect("JIT compile worker fail test");
            let err = jit
                .call_0("main")
                .expect_err(&format!("JIT `{}` worker calling tg_rmsnorm MUST fail", kind));
            assert!(
                err.contains("tg_rmsnorm") && err.contains("no equivalent CPU host implementation"),
                "unexpected JIT `{}` worker error: {}",
                kind,
                err
            );
            assert_eq!(
                taut_codegen::JitProgram::last_printed(),
                0,
                "JIT `{}` MUST NOT execute print after tg_rmsnorm in worker or parent",
                kind
            );
            let st = taut_codegen::perceus::snapshot_stats();
            assert_eq!(st.live_objects, 0, "JIT `{}` worker abort leaked: {:?}", kind, st);
        }

        // LLVM AOT: worker error MUST exit non-zero without printing post-error markers!
        let bin = std::env::temp_dir().join(format!("taut_p0_tg_worker_{}_{}", kind, pid));
        let mut opts = BuildOptions {
            opt_level: "O2".into(),
            ..Default::default()
        };
        opts.apply_verified_mir(&rep.mir);
        let (_art, run) = compile_and_run_for_test(&prog, &bin, &opts).expect("AOT compile worker fail test");
        let stdout = String::from_utf8_lossy(&run.stdout);
        let stderr = String::from_utf8_lossy(&run.stderr);
        assert!(
            !run.status.success()
                && stderr.contains("tg_rmsnorm")
                && !stdout.contains("777")
                && !stdout.contains("888"),
            "AOT `{}` worker calling tg_rmsnorm MUST fail immediately:\nstatus={:?}\nstdout={}\nstderr={}",
            kind,
            run.status,
            stdout,
            stderr
        );
    }
}








#[test]
fn range_endpoints_run_once_in_source_order_on_jit_and_aot() {
    let program = parse(r#"
pub fn main() Int {
    var x = 0
    var count = 0
    for i in { x = x * 2 + 1; x }..{ x = x * 2 + 2; x } { count += 1 }
    count * 10 + x
}
"#).unwrap();
    {
        let _guard = PERCEUS_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let jit = taut_codegen::JitProgram::compile(&program).unwrap();
        assert_eq!(jit.call_0("main").unwrap(), 34);
    }
    let bin = std::env::temp_dir().join(format!("taut_range_order_{}", std::process::id()));
    let (_, run) = compile_and_run_for_test(&program, &bin, &BuildOptions::default()).unwrap();
    assert!(run.status.success());
    assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "main() => 34");
    let _ = fs::remove_file(bin);
}

#[test]
fn evolve_round7_jit_aot_verifier_parity_for_int64_arith_and_record_alias_eq() {
    let cases = [
        (
            "lhs_int_lit_plus_int64",
            r#"
impl Eq for Int {
    pure fn eq(self, other Int) Bool { false }
}

impl Eq for Int64 {
    pure fn eq(self, other Int64) Bool { true }
}

pub pure fn compute() Int {
    let a Int64 = 3
    let b = 1 + a
    if b.eq(b) { 7 } else { 0 }
}
"#,
            7i64,
            0i64,
        ),
        (
            "record_alias_eq_dispatch",
            r#"
pub record R {
    x Int
}

pub type RR = R

impl Eq for R {
    pure fn eq(self, other R) Bool { false }
}

impl Eq for RR {
    pure fn eq(self, other RR) Bool { true }
}

pub pure fn compute() Int {
    let a RR = R { x = 3 }
    if a.eq(a) { 7 } else { 0 }
}
"#,
            7i64,
            0i64,
        ),
        (
            "record_base_eq_control",
            r#"
pub record R {
    x Int
}

pub type RR = R

impl Eq for R {
    pure fn eq(self, other R) Bool { false }
}

impl Eq for RR {
    pure fn eq(self, other RR) Bool { true }
}

pub pure fn compute() Int {
    let a R = R { x = 3 }
    if a.eq(a) { 7 } else { 0 }
}
"#,
            0i64,
            7i64,
        ),
    ];

    let v1 = parse(
        r#"
import std.evolve
@evolve.schema("parity.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
    )
    .unwrap();

    for (label, shared_defs, expected, wrong) in cases {
        let exec_prog = parse(&format!(
            "{shared_defs}\npub fn main() Int {{ compute() }}\n"
        ))
        .unwrap();

        // 1. Cranelift JIT execution
        {
            let _guard = PERCEUS_TEST_LOCK
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let jit = taut_codegen::JitProgram::compile(&exec_prog)
                .unwrap_or_else(|e| panic!("JIT compile failed for {label}: {e}"));
            let jit_val = jit
                .call_0("main")
                .unwrap_or_else(|e| panic!("JIT run failed for {label}: {e}"));
            assert_eq!(
                jit_val, expected,
                "JIT result mismatch for {label}: got {jit_val}, want {expected}"
            );
        }

        // 2. LLVM AOT -O2 execution
        let bin = std::env::temp_dir().join(format!(
            "taut_evolve_r7_parity_{}_{}",
            label,
            std::process::id()
        ));
        let opts = BuildOptions {
            opt_level: "O2".into(),
            ..Default::default()
        };
        let (_, run) = compile_and_run_for_test(&exec_prog, &bin, &opts)
            .unwrap_or_else(|e| panic!("LLVM AOT compile/run failed for {label}: {e}"));
        let _ = fs::remove_file(&bin);
        assert!(
            run.status.success(),
            "LLVM AOT exited non-zero for {label}: {}",
            String::from_utf8_lossy(&run.stderr)
        );
        assert_eq!(
            String::from_utf8_lossy(&run.stdout).lines().next().unwrap_or("").trim(),
            format!("main() => {expected}"),
            "LLVM AOT -O2 mismatch for {label}"
        );

        // 3. Evolution verifier MUST prove `flag == expected` AND reject `flag == wrong`!
        let make_v2 = |target: i64| {
            parse(&format!(
                r#"
import std.evolve
{shared_defs}

@evolve.schema("parity.Box")
pub record Box {{
    @evolve.field(1) v Int
    @evolve.field(2) flag Int where self == {target}
}}

@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{
        Box@v2 {{ v = o.v, flag = compute() }}
    }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{
        Box@v1 {{ v = n.v }}
    }}
"#
            ))
            .unwrap()
        };

        let rep_ok = taut_evolve::check_evolution(&v1, &make_v2(expected));
        assert!(
            rep_ok.safe_to_release,
            "verifier must prove true runtime result `{expected}` for {label}: {:?}",
            rep_ok
        );
        let rep_bad = taut_evolve::check_evolution(&v1, &make_v2(wrong));
        assert!(
            !rep_bad.safe_to_release,
            "verifier must reject opposite result `{wrong}` for {label}: {:?}",
            rep_bad
        );
    }
}

#[test]
fn evolve_round8_jit_aot_verifier_parity_for_if_match_alias_and_mixed_int() {
    let cases = [
        (
            "if_false_rr_then_r_else",
            r#"
pub record R { x Int }
pub type RR = R
impl Eq for R { pure fn eq(self, other R) Bool { false } }
impl Eq for RR { pure fn eq(self, other RR) Bool { true } }
pub pure fn compute() Int {
    let a RR = R { x = 3 }
    let b R = R { x = 4 }
    let c = if false { a } else { b }
    if c.eq(c) { 7 } else { 0 }
}
"#,
            7i64,
            0i64,
        ),
        (
            "match_false_rr_first_r_second",
            r#"
pub record R { x Int }
pub type RR = R
impl Eq for R { pure fn eq(self, other R) Bool { false } }
impl Eq for RR { pure fn eq(self, other RR) Bool { true } }
pub pure fn compute() Int {
    let a RR = R { x = 3 }
    let b R = R { x = 4 }
    let c = match false {
        true => a
        false => b
    }
    if c.eq(c) { 7 } else { 0 }
}
"#,
            7i64,
            0i64,
        ),
        (
            "explicit_cast_i64_plus_i8_cast",
            r#"
pub pure fn compute() Int {
    let a Int64 = 4
    let b Int8 = 3
    (a + (b as Int64)) as Int
}
"#,
            7i64,
            0i64,
        ),
    ];

    let v1 = parse(
        r#"
import std.evolve
@evolve.schema("parity8.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
    )
    .unwrap();

    for (label, shared_defs, expected, wrong) in cases {
        let exec_prog = parse(&format!(
            "{shared_defs}\npub fn main() Int {{ compute() }}\n"
        ))
        .unwrap();

        // 1. Cranelift JIT
        {
            let _guard = PERCEUS_TEST_LOCK
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let jit = taut_codegen::JitProgram::compile(&exec_prog)
                .unwrap_or_else(|e| panic!("JIT compile failed for {label}: {e}"));
            assert_eq!(jit.call_0("main").unwrap(), expected, "JIT mismatch for {label}");
        }

        // 2. LLVM AOT -O2
        let bin = std::env::temp_dir().join(format!(
            "taut_evolve_r8_parity_{}_{}",
            label,
            std::process::id()
        ));
        let opts = BuildOptions {
            opt_level: "O2".into(),
            ..Default::default()
        };
        let (_, run) = compile_and_run_for_test(&exec_prog, &bin, &opts)
            .unwrap_or_else(|e| panic!("LLVM AOT failed for {label}: {e}"));
        let _ = fs::remove_file(&bin);
        assert!(run.status.success(), "LLVM AOT exited non-zero for {label}");
        assert_eq!(
            String::from_utf8_lossy(&run.stdout).lines().next().unwrap_or("").trim(),
            format!("main() => {expected}"),
            "LLVM AOT -O2 mismatch for {label}"
        );

        // 3. Evolution verifier
        let make_v2 = |target: i64| {
            parse(&format!(
                r#"
import std.evolve
{shared_defs}
@evolve.schema("parity8.Box")
pub record Box {{
    @evolve.field(1) v Int
    @evolve.field(2) flag Int where self == {target}
}}
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{ Box@v2 {{ v = o.v, flag = compute() }} }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
            ))
            .unwrap()
        };
        assert!(
            taut_evolve::check_evolution(&v1, &make_v2(expected)).safe_to_release,
            "verifier must prove true runtime result `{expected}` for {label}"
        );
        assert!(
            !taut_evolve::check_evolution(&v1, &make_v2(wrong)).safe_to_release,
            "verifier must reject opposite result `{wrong}` for {label}"
        );
    }

    // Also confirm `Int64 + Int8` fails BOTH normal compiler (`E0205`) AND evolution verifier!
    let mixed_prog = parse(
        r#"
pub pure fn compute() Int {
    let a Int64 = 4
    let b Int8 = 3
    (a + b) as Int
}
pub fn main() Int { compute() }
"#,
    )
    .unwrap();
    let vrep = taut_verify::check_program(&mixed_prog);
    assert!(
        !vrep.ok && vrep.diagnostics.iter().any(|d| d.code == "E0205"),
        "normal compiler must reject Int64 + Int8 with E0205: {:?}",
        vrep.diagnostics
    );
    let mixed_v2 = parse(
        r#"
import std.evolve
pub pure fn compute() Int {
    let a Int64 = 4
    let b Int8 = 3
    (a + b) as Int
}
@evolve.schema("parity8.Box")
pub record Box {
    @evolve.field(1) v Int
    @evolve.field(2) flag Int where self == 7
}
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 { Box@v2 { v = o.v, flag = compute() } }
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 { Box@v1 { v = n.v } }
"#,
    )
    .unwrap();
    assert!(
        !taut_evolve::check_evolution(&v1, &mixed_v2).safe_to_release,
        "evolution verifier must also reject Int64 + Int8 matching E0205"
    );
}

#[test]
fn evolve_round9_jit_aot_verifier_parity_for_match_binding_compound_lit_eq_param_and_u8_const() {
    let cases = [
        (
            "match_first_arm_pattern_binding_rr",
            r#"
pub record R { x Int }
pub type RR = R
pub enum Payload { Empty, Value(RR) }
impl Eq for R { pure fn eq(self, other R) Bool { false } }
impl Eq for RR { pure fn eq(self, other RR) Bool { true } }
pub pure fn compute() Int {
    let p = Payload.Empty
    let b R = R { x = 4 }
    let c = match p {
        Value(z) => z
        _ => b
    }
    if c.eq(c) { 7 } else { 0 }
}
"#,
            7i64,
            0i64,
        ),
        (
            "compound_lhs_int_lit_plus_int8",
            r#"
impl Eq for Int { pure fn eq(self, other Int) Bool { false } }
impl Eq for Int8 { pure fn eq(self, other Int8) Bool { true } }
pub pure fn compute() Int {
    let a Int8 = 3
    let b = (1 + 2) + a
    if b.eq(b) { 7 } else { 0 }
}
"#,
            0i64,
            7i64,
        ),
        (
            "inherent_int64_eq_taking_int8",
            r#"
impl Int64 {
    pure fn eq(self, other Int8) Bool { true }
}
pub pure fn compute() Int {
    let a Int64 = 4
    let b Int8 = 3
    if a.eq(b) { 7 } else { 0 }
}
"#,
            7i64,
            0i64,
        ),
        (
            "u8_plus_nonneg_const_expr",
            r#"
pub pure fn compute() Int {
    let a UInt8 = 4
    (a + (1 + 2)) as Int
}
"#,
            7i64,
            0i64,
        ),
    ];

    let v1 = parse(
        r#"
import std.evolve
@evolve.schema("parity9.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
    )
    .unwrap();

    for (label, shared_defs, expected, wrong) in cases {
        let exec_prog = parse(&format!(
            "{shared_defs}\npub fn main() Int {{ compute() }}\n"
        ))
        .unwrap();

        // 1. Cranelift JIT
        {
            let _guard = PERCEUS_TEST_LOCK
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let jit = taut_codegen::JitProgram::compile(&exec_prog)
                .unwrap_or_else(|e| panic!("JIT compile failed for {label}: {e}"));
            assert_eq!(jit.call_0("main").unwrap(), expected, "JIT mismatch for {label}");
        }

        // 2. LLVM AOT -O2
        let bin = std::env::temp_dir().join(format!(
            "taut_evolve_r9_parity_{}_{}",
            label,
            std::process::id()
        ));
        let opts = BuildOptions {
            opt_level: "O2".into(),
            ..Default::default()
        };
        let (_, run) = compile_and_run_for_test(&exec_prog, &bin, &opts)
            .unwrap_or_else(|e| panic!("LLVM AOT failed for {label}: {e}"));
        let _ = fs::remove_file(&bin);
        assert!(run.status.success(), "LLVM AOT exited non-zero for {label}");
        assert_eq!(
            String::from_utf8_lossy(&run.stdout).lines().next().unwrap_or("").trim(),
            format!("main() => {expected}"),
            "LLVM AOT -O2 mismatch for {label}"
        );

        // 3. Evolution verifier
        let make_v2 = |target: i64| {
            parse(&format!(
                r#"
import std.evolve
{shared_defs}
@evolve.schema("parity9.Box")
pub record Box {{
    @evolve.field(1) v Int
    @evolve.field(2) flag Int where self == {target}
}}
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{ Box@v2 {{ v = o.v, flag = compute() }} }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
            ))
            .unwrap()
        };
        assert!(
            taut_evolve::check_evolution(&v1, &make_v2(expected)).safe_to_release,
            "verifier must prove true runtime result `{expected}` for {label}"
        );
        assert!(
            !taut_evolve::check_evolution(&v1, &make_v2(wrong)).safe_to_release,
            "verifier must reject opposite result `{wrong}` for {label}"
        );
    }

    // Confirm `Int64.eq(self, other Int8)` rejects explicit `Int64` arg in BOTH compiler (`E0205`) & verifier!
    let bad_eq_prog = parse(
        r#"
impl Int64 {
    pure fn eq(self, other Int8) Bool { true }
}
pub pure fn compute() Int {
    let a Int64 = 4
    let c Int64 = 3
    if a.eq(c) { 7 } else { 0 }
}
pub fn main() Int { compute() }
"#,
    )
    .unwrap();
    let vrep = taut_verify::check_program(&bad_eq_prog);
    assert!(
        !vrep.ok && vrep.diagnostics.iter().any(|d| d.code == "E0205"),
        "normal compiler must reject Int64 arg passed to Int64.eq(self, other Int8) with E0205: {:?}",
        vrep.diagnostics
    );
    let bad_eq_v2 = parse(
        r#"
import std.evolve
impl Int64 {
    pure fn eq(self, other Int8) Bool { true }
}
pub pure fn compute() Int {
    let a Int64 = 4
    let c Int64 = 3
    if a.eq(c) { 7 } else { 0 }
}
@evolve.schema("parity9.Box")
pub record Box {
    @evolve.field(1) v Int
    @evolve.field(2) flag Int where self == 7
}
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 { Box@v2 { v = o.v, flag = compute() } }
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 { Box@v1 { v = n.v } }
"#,
    )
    .unwrap();
    assert!(
        !taut_evolve::check_evolution(&v1, &bad_eq_v2).safe_to_release,
        "evolution verifier must reject Int64 arg passed to Int64.eq(self, other Int8)"
    );
}

#[test]
fn evolve_round10_jit_aot_verifier_parity_for_u64_cmp_opt_res_match_inherent_eq_and_param_compat() {
    let cases = [
        (
            "compound_lhs_u64_gt_zero",
            r#"
pub pure fn compute() Int {
    let a = (-1) as UInt64
    let b = (0 + 0) + a
    if b > 0 { 7 } else { 0 }
}
"#,
            0i64,
            7i64,
        ),
        (
            "single_lhs_u64_gt_zero_control",
            r#"
pub pure fn compute() Int {
    let a = (-1) as UInt64
    let b = 0 + a
    if b > 0 { 7 } else { 0 }
}
"#,
            7i64,
            0i64,
        ),
        (
            "match_option_rr_param_with_none",
            r#"
pub record R { x Int }
pub type RR = R
impl Eq for R { pure fn eq(self, other R) Bool { false } }
impl Eq for RR { pure fn eq(self, other RR) Bool { true } }
pub pure fn pick(p Option[RR]) Int {
    let b R = R { x = 4 }
    let c = match p {
        Some(z) => z
        None => b
    }
    if c.eq(c) { 7 } else { 0 }
}
pub pure fn compute() Int { pick(None) }
"#,
            7i64,
            0i64,
        ),
        (
            "match_result_rr_param_with_err",
            r#"
pub record R { x Int }
pub type RR = R
impl Eq for R { pure fn eq(self, other R) Bool { false } }
impl Eq for RR { pure fn eq(self, other RR) Bool { true } }
pub pure fn pick(p Result[RR, Int]) Int {
    let b R = R { x = 4 }
    let c = match p {
        Ok(z) => z
        Err(_) => b
    }
    if c.eq(c) { 7 } else { 0 }
}
pub pure fn compute() Int { pick(Err(5)) }
"#,
            7i64,
            0i64,
        ),
        (
            "inherent_eq_beats_impl_eq_dot_eq",
            r#"
pub record R { x Int }
impl Eq for R { pure fn eq(self, other R) Bool { false } }
impl R { pure fn eq(self, other R) Bool { true } }
pub pure fn compute() Int {
    let a = R { x = 1 }
    if a.eq(a) { 7 } else { 0 }
}
"#,
            7i64,
            0i64,
        ),
        (
            "inherent_eq_beats_impl_eq_op_eq",
            r#"
pub record R { x Int }
impl Eq for R { pure fn eq(self, other R) Bool { false } }
impl R { pure fn eq(self, other R) Bool { true } }
pub pure fn compute() Int {
    let a = R { x = 1 }
    if a == a { 7 } else { 0 }
}
"#,
            7i64,
            0i64,
        ),
        (
            "helper_arg_compound_untyped_lhs_i8",
            r#"
pub pure fn id_i8(x Int8) Int { x as Int }
pub pure fn compute() Int {
    let a Int8 = 3
    id_i8((1 + 1) + a)
}
"#,
            5i64,
            0i64,
        ),
    ];

    let v1 = parse(
        r#"
import std.evolve
@evolve.schema("parity10.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
    )
    .unwrap();

    for (label, shared_defs, expected, wrong) in cases {
        let exec_prog = parse(&format!(
            "{shared_defs}\npub fn main() Int {{ compute() }}\n"
        ))
        .unwrap();

        // 1. Cranelift JIT
        {
            let _guard = PERCEUS_TEST_LOCK
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let jit = taut_codegen::JitProgram::compile(&exec_prog)
                .unwrap_or_else(|e| panic!("JIT compile failed for {label}: {e}"));
            assert_eq!(jit.call_0("main").unwrap(), expected, "JIT mismatch for {label}");
        }

        // 2. LLVM AOT -O2
        let bin = std::env::temp_dir().join(format!(
            "taut_evolve_r10_parity_{}_{}",
            label,
            std::process::id()
        ));
        let opts = BuildOptions {
            opt_level: "O2".into(),
            ..Default::default()
        };
        let (_, run) = compile_and_run_for_test(&exec_prog, &bin, &opts)
            .unwrap_or_else(|e| panic!("LLVM AOT failed for {label}: {e}"));
        let _ = fs::remove_file(&bin);
        assert!(run.status.success(), "LLVM AOT exited non-zero for {label}");
        assert_eq!(
            String::from_utf8_lossy(&run.stdout).lines().next().unwrap_or("").trim(),
            format!("main() => {expected}"),
            "LLVM AOT -O2 mismatch for {label}"
        );

        // 3. Evolution verifier
        let make_v2 = |target: i64| {
            parse(&format!(
                r#"
import std.evolve
{shared_defs}
@evolve.schema("parity10.Box")
pub record Box {{
    @evolve.field(1) v Int
    @evolve.field(2) flag Int where self == {target}
}}
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{ Box@v2 {{ v = o.v, flag = compute() }} }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
            ))
            .unwrap()
        };
        assert!(
            taut_evolve::check_evolution(&v1, &make_v2(expected)).safe_to_release,
            "verifier must prove true runtime result `{expected}` for {label}"
        );
        assert!(
            !taut_evolve::check_evolution(&v1, &make_v2(wrong)).safe_to_release,
            "verifier must reject opposite result `{wrong}` for {label}"
        );
    }

    // Confirm Option[Int64] -> Option[Int8] & (Int64, Int) -> (Int8, Int) fail BOTH compiler (E0205) & verifier!
    for (label, body) in [
        (
            "opt_i64_to_i8",
            r#"
pub pure fn take_opt(x Option[Int8]) Int { match x { Some(v) => v as Int  None => 0 } }
pub pure fn compute() Int { let a Option[Int64] = Some(1); take_opt(a) }
"#,
        ),
        (
            "tup_i64_to_i8",
            r#"
pub pure fn take_tup(p (Int8, Int)) Int { (p.0 as Int) + p.1 }
pub pure fn compute() Int { let t (Int64, Int) = (1, 2); take_tup(t) }
"#,
        ),
    ] {
        let prog = parse(&format!("{body}\npub fn main() Int {{ compute() }}\n")).unwrap();
        let vrep = taut_verify::check_program(&prog);
        assert!(
            !vrep.ok && vrep.diagnostics.iter().any(|d| d.code == "E0205"),
            "normal compiler must reject {label} with E0205: {:?}",
            vrep.diagnostics
        );
        let v2 = parse(&format!(
            r#"
import std.evolve
{body}
@evolve.schema("parity10.Box")
pub record Box {{ @evolve.field(1) v Int, @evolve.field(2) flag Int where self >= 0 }}
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{ Box@v2 {{ v = o.v, flag = compute() }} }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
        ))
        .unwrap();
        assert!(
            !taut_evolve::check_evolution(&v1, &v2).safe_to_release,
            "evolution verifier must also reject {label} matching E0205"
        );
    }
}

#[test]
fn evolve_round11_jit_aot_verifier_parity_for_if_sign_nested_match_two_ifaces_and_e0205() {
    use taut_syntax::parse;

    let v1 = parse(
        r#"
import std.evolve
@evolve.schema("parity11.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
    )
    .unwrap();

    // Positive 3-way parity cases: Cranelift JIT, LLVM AOT -O2, and evolution verifier MUST agree!
    let positive_cases: [(&str, &str, i64, i64); 9] = [
        (
            "if_false_u64_then_i64_else",
            r#"
pub pure fn compute() Int {
    let a = (-1) as UInt64
    let b = (0 + 0) + a
    if (if false { a } else { b }) > 0 { 7 } else { 0 }
}
"#,
            7,
            0,
        ),
        (
            "if_false_i64_then_u64_else",
            r#"
pub pure fn compute() Int {
    let a = (-1) as UInt64
    let b = (0 + 0) + a
    if (if false { b } else { a }) > 0 { 7 } else { 0 }
}
"#,
            0,
            7,
        ),
        (
            "nested_match_option_rr_none",
            r#"
interface Eq { fn eq(self, other Self) Bool }
pub record R { x Int }
pub type RR = R
impl Eq for R { pure fn eq(self, other R) Bool { false } }
impl Eq for RR { pure fn eq(self, other RR) Bool { true } }
pub pure fn pick(k Int, p Option[RR]) Int {
    let b R = R { x = 4 }
    let c = match k {
        1 => match p {
            Some(z) => z
            _ => b
        }
        _ => b
    }
    if c.eq(c) { 7 } else { 0 }
}
pub pure fn compute() Int { pick(2, None) }
"#,
            7,
            0,
        ),
        (
            "two_ifaces_other_first_method",
            r#"
interface Other { fn eq(self, other Self) Bool }
interface Eq { fn eq(self, other Self) Bool }
pub record R { x Int }
impl Other for R { pure fn eq(self, other R) Bool { true } }
impl Eq for R { pure fn eq(self, other R) Bool { false } }
pub pure fn compute() Int {
    let a = R { x = 1 }
    if a.eq(a) { 7 } else { 0 }
}
"#,
            7,
            0,
        ),
        (
            "two_ifaces_other_first_op",
            r#"
interface Other { fn eq(self, other Self) Bool }
interface Eq { fn eq(self, other Self) Bool }
pub record R { x Int }
impl Other for R { pure fn eq(self, other R) Bool { true } }
impl Eq for R { pure fn eq(self, other R) Bool { false } }
pub pure fn compute() Int {
    let a = R { x = 1 }
    if a == a { 7 } else { 0 }
}
"#,
            7,
            0,
        ),
        (
            "two_ifaces_eq_first_op",
            r#"
interface Other { fn eq(self, other Self) Bool }
interface Eq { fn eq(self, other Self) Bool }
pub record R { x Int }
impl Eq for R { pure fn eq(self, other R) Bool { false } }
impl Other for R { pure fn eq(self, other R) Bool { true } }
pub pure fn compute() Int {
    let a = R { x = 1 }
    if a == a { 7 } else { 0 }
}
"#,
            0,
            7,
        ),
        (
            "explicit_cast_opt_i8",
            r#"
pub pure fn take_opt(x Option[Int8]) Int { match x { Some(v) => v as Int  None => 0 } }
pub pure fn compute() Int { let a Option[Int8] = Some(1 as Int8); take_opt(a) }
"#,
            1,
            0,
        ),
        (
            "explicit_cast_tup_i8",
            r#"
pub pure fn take_tup(p (Int8, Int)) Int { (p.0 as Int) + p.1 }
pub pure fn compute() Int { let t (Int8, Int) = (1 as Int8, 2); take_tup(t) }
"#,
            3,
            0,
        ),
        (
            "explicit_cast_b_as_u64_eq_a",
            r#"
pub pure fn compute() Int {
    let a = (-1) as UInt64
    let b = (0 + 0) + a
    if (b as UInt64) == a { 7 } else { 0 }
}
"#,
            7,
            0,
        ),
    ];

    for (idx, (label, shared_defs, expected, wrong)) in positive_cases.iter().enumerate() {
        let run_src = format!("{shared_defs}\npub fn main() Int {{ compute() }}\n");
        let prog = parse(&run_src).unwrap();
        let vrep = taut_verify::check_program(&prog);
        assert!(
            vrep.ok,
            "normal compiler must accept {label}: {:?}",
            vrep.diagnostics
        );
        // 1. Cranelift JIT
        {
            let _guard = PERCEUS_TEST_LOCK
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let jit = taut_codegen::JitProgram::compile(&prog)
                .unwrap_or_else(|e| panic!("JIT compile failed for {label}: {e}"));
            assert_eq!(
                jit.call_0("main").unwrap(),
                *expected,
                "Cranelift JIT mismatch for {label}"
            );
        }

        // 2. LLVM AOT -O2
        let bin = std::env::temp_dir().join(format!(
            "taut_evolve_r11_parity_{}_{}_{}",
            idx,
            label,
            std::process::id()
        ));
        let opts = BuildOptions {
            opt_level: "O2".into(),
            ..Default::default()
        };
        let (_, run) = compile_and_run_for_test(&prog, &bin, &opts)
            .unwrap_or_else(|e| panic!("LLVM AOT failed for {label}: {e}"));
        let _ = fs::remove_file(&bin);
        assert!(run.status.success(), "LLVM AOT exited non-zero for {label}");
        let aot_out = String::from_utf8_lossy(&run.stdout);
        let first_line = aot_out.lines().next().unwrap_or("").trim();
        assert_eq!(
            first_line,
            format!("main() => {expected}"),
            "LLVM AOT -O2 mismatch for {label}: {aot_out}"
        );

        let make_v2 = |target: i64| {
            parse(&format!(
                r#"
import std.evolve
{shared_defs}
@evolve.schema("parity11.Box")
pub record Box {{
    @evolve.field(1) v Int
    @evolve.field(2) flag Int where self == {target}
}}
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{ Box@v2 {{ v = o.v, flag = compute() }} }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
            ))
            .unwrap()
        };
        assert!(
            taut_evolve::check_evolution(&v1, &make_v2(*expected)).safe_to_release,
            "verifier must prove true runtime result `{expected}` for {label}"
        );
        assert!(
            !taut_evolve::check_evolution(&v1, &make_v2(*wrong)).safe_to_release,
            "verifier must reject opposite result `{wrong}` for {label}"
        );
    }

    // Negative parity cases: BOTH normal compiler (E0205) AND evolution verifier MUST reject!
    for (label, body) in [
        (
            "opt_bool_none_to_i8",
            r#"
pub pure fn take_opt(x Option[Int8]) Int { match x { Some(v) => v as Int  None => 0 } }
pub pure fn compute() Int { let a Option[Bool] = None; take_opt(a) }
"#,
        ),
        (
            "res_i8_text_ok_to_i8_bool",
            r#"
pub pure fn take_res(r Result[Int8, Bool]) Int { match r { Ok(v) => v as Int  Err(_) => 0 } }
pub pure fn compute() Int { let r Result[Int8, Text] = Ok(1 as Int8); take_res(r) }
"#,
        ),
        (
            "opt_i8_untyped_some_1",
            r#"
pub pure fn take_opt(x Option[Int8]) Int { match x { Some(v) => v as Int  None => 0 } }
pub pure fn compute() Int { let a Option[Int8] = Some(1); take_opt(a) }
"#,
        ),
        (
            "tup_i8_untyped_1_2",
            r#"
pub pure fn take_tup(p (Int8, Int)) Int { (p.0 as Int) + p.1 }
pub pure fn compute() Int { let t (Int8, Int) = (1, 2); take_tup(t) }
"#,
        ),
        (
            "compound_b_eq_a",
            r#"
pub pure fn compute() Int {
    let a = (-1) as UInt64
    let b = (0 + 0) + a
    if b == a { 7 } else { 0 }
}
"#,
        ),
        (
            "compound_inline_eq_a",
            r#"
pub pure fn compute() Int {
    let a = (-1) as UInt64
    if ((0 + 0) + a) == a { 7 } else { 0 }
}
"#,
        ),
    ] {
        let prog = parse(&format!("{body}\npub fn main() Int {{ compute() }}\n")).unwrap();
        let vrep = taut_verify::check_program(&prog);
        assert!(
            !vrep.ok && vrep.diagnostics.iter().any(|d| d.code == "E0205"),
            "normal compiler must reject {label} with E0205: {:?}",
            vrep.diagnostics
        );
        let v2 = parse(&format!(
            r#"
import std.evolve
{body}
@evolve.schema("parity11.Box")
pub record Box {{ @evolve.field(1) v Int, @evolve.field(2) flag Int where self >= 0 }}
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{ Box@v2 {{ v = o.v, flag = compute() }} }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
        ))
        .unwrap();
        assert!(
            !taut_evolve::check_evolution(&v1, &v2).safe_to_release,
            "evolution verifier must also reject {label} matching E0205"
        );
    }
}

#[test]
fn evolve_round12_jit_aot_verifier_parity_for_tuple_match_if_none_let_tuple_ret_enum_and_match_i8() {
    use taut_syntax::parse;

    let v1 = parse(
        r#"
import std.evolve
@evolve.schema("parity12.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
    )
    .unwrap();

    // Positive 3-way parity cases: Cranelift JIT, LLVM AOT -O2, normal compiler, and evolution verifier MUST agree!
    let positive_cases: [(&str, &str, i64, i64); 5] = [
        (
            "match_returning_tuple_dot0_alias_eq",
            r#"
interface Eq { fn eq(self, other Self) Bool }
pub record R { x Int }
pub type RR = R
impl Eq for R { pure fn eq(self, other R) Bool { false } }
impl Eq for RR { pure fn eq(self, other RR) Bool { true } }
pub pure fn pick(p Option[RR]) Int {
    let b R = R { x = 4 }
    let t = match p {
        Some(z) => (z, 1)
        _ => (b, 1)
    }
    if t.0.eq(t.0) { 7 } else { 0 }
}
pub pure fn compute() Int { pick(None) }
"#,
            7,
            0,
        ),
        (
            "if_false_typed_none_else_some_b_alias_eq",
            r#"
interface Eq { fn eq(self, other Self) Bool }
pub record R { x Int }
pub type RR = R
impl Eq for R { pure fn eq(self, other R) Bool { false } }
impl Eq for RR { pure fn eq(self, other RR) Bool { true } }
pub pure fn compute() Int {
    let a Option[RR] = None
    let b R = R { x = 4 }
    let t = if false { a } else { Some(b) }
    match t {
        Some(x) => if x.eq(x) { 7 } else { 0 }
        None => 0
    }
}
"#,
            7,
            0,
        ),
        (
            "match_first_arm_let_tuple_destructure_alias_eq",
            r#"
interface Eq { fn eq(self, other Self) Bool }
pub record R { x Int }
pub type RR = R
impl Eq for R { pure fn eq(self, other R) Bool { false } }
impl Eq for RR { pure fn eq(self, other RR) Bool { true } }
pub pure fn pick(p Option[RR]) Int {
    let b R = R { x = 4 }
    let c = match p {
        Some(z) => {
            let (inner, _i) = (z, 1)
            inner
        }
        _ => b
    }
    if c.eq(c) { 7 } else { 0 }
}
pub pure fn compute() Int { pick(None) }
"#,
            7,
            0,
        ),
        (
            "enum_payload_explicit_i8_cast",
            r#"
pub enum Payload { Value(Int8) }
pub pure fn compute() Int {
    let p = Payload.Value(7 as Int8)
    match p { Value(x) => x as Int }
}
"#,
            7,
            0,
        ),
        (
            "match_expected_i8_arg",
            r#"
pub pure fn id_i8(v Int8) Int { v as Int }
pub pure fn compute() Int {
    id_i8(match true {
        true => 3
        _ => 4
    })
}
"#,
            3,
            4,
        ),
    ];

    for (idx, (label, shared_defs, expected, wrong)) in positive_cases.iter().enumerate() {
        let run_src = format!("{shared_defs}\npub fn main() Int {{ compute() }}\n");
        let prog = parse(&run_src).unwrap();
        let vrep = taut_verify::check_program(&prog);
        assert!(
            vrep.ok,
            "normal compiler must accept {label}: {:?}",
            vrep.diagnostics
        );
        {
            let _guard = PERCEUS_TEST_LOCK
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let jit = taut_codegen::JitProgram::compile(&prog)
                .unwrap_or_else(|e| panic!("JIT compile failed for {label}: {e}"));
            assert_eq!(
                jit.call_0("main").unwrap(),
                *expected,
                "Cranelift JIT mismatch for {label}"
            );
        }
        let bin = std::env::temp_dir().join(format!(
            "taut_evolve_r12_parity_{}_{}_{}",
            idx,
            label,
            std::process::id()
        ));
        let opts = BuildOptions {
            opt_level: "O2".into(),
            ..Default::default()
        };
        let (_, run) = compile_and_run_for_test(&prog, &bin, &opts)
            .unwrap_or_else(|e| panic!("LLVM AOT failed for {label}: {e}"));
        let _ = fs::remove_file(&bin);
        assert!(run.status.success(), "LLVM AOT exited non-zero for {label}");
        let aot_out = String::from_utf8_lossy(&run.stdout);
        assert_eq!(
            aot_out.lines().next().unwrap_or("").trim(),
            format!("main() => {expected}"),
            "LLVM AOT -O2 mismatch for {label}: {aot_out}"
        );

        let make_v2 = |target: i64| {
            parse(&format!(
                r#"
import std.evolve
{shared_defs}
@evolve.schema("parity12.Box")
pub record Box {{
    @evolve.field(1) v Int
    @evolve.field(2) flag Int where self == {target}
}}
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{ Box@v2 {{ v = o.v, flag = compute() }} }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
            ))
            .unwrap()
        };
        assert!(
            taut_evolve::check_evolution(&v1, &make_v2(*expected)).safe_to_release,
            "verifier must prove true runtime result `{expected}` for {label}"
        );
        assert!(
            !taut_evolve::check_evolution(&v1, &make_v2(*wrong)).safe_to_release,
            "verifier must reject wrong result `{wrong}` for {label}"
        );
    }

    // Negative parity cases: BOTH normal compiler (E0205) AND evolution verifier MUST reject!
    for (label, body) in [
        (
            "helper_ret_i64_as_i8",
            r#"
pub pure fn f(x Int64) Int8 { x }
pub pure fn compute() Int { f(7 as Int64) as Int }
"#,
        ),
        (
            "helper_ret_tuple_i64_as_i8",
            r#"
pub pure fn f(x Int64) (Int8, Int) { (x, 1) }
pub pure fn compute() Int { f(7 as Int64).0 as Int }
"#,
        ),
        (
            "helper_ret_opt_bool_as_opt_i8",
            r#"
pub pure fn f(x Option[Bool]) Option[Int8] { x }
pub pure fn compute() Int {
    let a Option[Bool] = None
    match f(a) { Some(v) => v as Int  None => 0 }
}
"#,
        ),
        (
            "enum_payload_i64_to_i8",
            r#"
pub enum Payload { Value(Int8) }
pub pure fn compute() Int {
    let p = Payload.Value(7 as Int64)
    match p { Value(x) => x as Int }
}
"#,
        ),
        (
            "enum_payload_untyped_lit_to_i8",
            r#"
pub enum Payload { Value(Int8) }
pub pure fn compute() Int {
    let p = Payload.Value(7)
    match p { Value(x) => x as Int }
}
"#,
        ),
    ] {
        let prog = parse(&format!("{body}\npub fn main() Int {{ compute() }}\n")).unwrap();
        let vrep = taut_verify::check_program(&prog);
        assert!(
            !vrep.ok && vrep.diagnostics.iter().any(|d| d.code == "E0205"),
            "normal compiler must reject {label} with E0205: {:?}",
            vrep.diagnostics
        );
        let v2 = parse(&format!(
            r#"
import std.evolve
{body}
@evolve.schema("parity12.Box")
pub record Box {{ @evolve.field(1) v Int, @evolve.field(2) flag Int where self >= 0 }}
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{ Box@v2 {{ v = o.v, flag = compute() }} }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
        ))
        .unwrap();
        assert!(
            !taut_evolve::check_evolution(&v1, &v2).safe_to_release,
            "evolution verifier must also reject {label} matching E0205"
        );
    }
}

#[test]
fn evolve_round13_jit_aot_verifier_parity_for_some_first_let_tuple_ann_arity_and_nested_i8_ret() {
    use taut_syntax::parse;

    let v1 = parse(
        r#"
import std.evolve
@evolve.schema("parity13.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
    )
    .unwrap();

    // Positive 3-way parity cases: Cranelift JIT, LLVM AOT -O2, normal compiler, and evolution verifier MUST agree!
    let positive_cases: [(&str, &str, i64, i64); 6] = [
        (
            "some_alias_first_then_branch_true",
            r#"
interface Eq { fn eq(self, other Self) Bool }
pub record R { x Int }
pub type RR = R
impl Eq for R { pure fn eq(self, other R) Bool { false } }
impl Eq for RR { pure fn eq(self, other RR) Bool { true } }
pub pure fn pick(k Bool, a RR, t Option[R]) Int {
    let q = if k { Some(a) } else { t }
    match q {
        Some(x) => if x.eq(x) { 7 } else { 0 }
        None => 7
    }
}
pub pure fn compute() Int {
    let a RR = R { x = 1 }
    let t Option[R] = Some(R { x = 2 })
    pick(true, a, t)
}
"#,
            7,
            0,
        ),
        (
            "some_alias_first_else_branch_false",
            r#"
interface Eq { fn eq(self, other Self) Bool }
pub record R { x Int }
pub type RR = R
impl Eq for R { pure fn eq(self, other R) Bool { false } }
impl Eq for RR { pure fn eq(self, other RR) Bool { true } }
pub pure fn pick(k Bool, a RR, t Option[R]) Int {
    let q = if k { Some(a) } else { t }
    match q {
        Some(x) => if x.eq(x) { 7 } else { 0 }
        None => 7
    }
}
pub pure fn compute() Int {
    let a RR = R { x = 1 }
    let t Option[R] = Some(R { x = 2 })
    pick(false, a, t)
}
"#,
            7,
            0,
        ),
        (
            "let_tuple_explicit_rr_annotation_dead_arm",
            r#"
interface Eq { fn eq(self, other Self) Bool }
pub record R { x Int }
pub type RR = R
impl Eq for R { pure fn eq(self, other R) Bool { false } }
impl Eq for RR { pure fn eq(self, other RR) Bool { true } }
pub pure fn pick(p Option[R]) Int {
    let b R = R { x = 4 }
    let c = match p {
        Some(z) => {
            let (inner, _i) (RR, Int) = (z, 1)
            inner
        }
        _ => b
    }
    if c.eq(c) { 7 } else { 0 }
}
pub pure fn compute() Int { pick(None) }
"#,
            7,
            0,
        ),
        (
            "let_tuple_explicit_r_annotation_control",
            r#"
interface Eq { fn eq(self, other Self) Bool }
pub record R { x Int }
pub type RR = R
impl Eq for R { pure fn eq(self, other R) Bool { false } }
impl Eq for RR { pure fn eq(self, other RR) Bool { true } }
pub pure fn pick(p Option[R]) Int {
    let b R = R { x = 4 }
    let c = match p {
        Some(z) => {
            let (inner, _i) (R, Int) = (z, 1)
            inner
        }
        _ => b
    }
    if c.eq(c) { 7 } else { 0 }
}
pub pure fn compute() Int { pick(None) }
"#,
            0,
            7,
        ),
        (
            "ret_i8_bare_lit_plus_compound_rhs",
            r#"
pub pure fn f() Int8 {
    let a Int8 = 3
    1 + ((1 + 1) + a)
}
pub pure fn compute() Int { f() as Int }
"#,
            6,
            0,
        ),
        (
            "builtin_some_valid_arity",
            r#"
pub pure fn compute() Int {
    let q = Some(1)
    match q { None => 0  _ => 7 }
}
"#,
            7,
            0,
        ),
    ];

    for (idx, (label, shared_defs, expected, wrong)) in positive_cases.iter().enumerate() {
        let run_src = format!("{shared_defs}\npub fn main() Int {{ compute() }}\n");
        let prog = parse(&run_src).unwrap();
        let vrep = taut_verify::check_program(&prog);
        assert!(
            vrep.ok,
            "normal compiler must accept {label}: {:?}",
            vrep.diagnostics
        );
        {
            let _guard = PERCEUS_TEST_LOCK
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let jit = taut_codegen::JitProgram::compile(&prog)
                .unwrap_or_else(|e| panic!("JIT compile failed for {label}: {e}"));
            assert_eq!(
                jit.call_0("main").unwrap(),
                *expected,
                "Cranelift JIT mismatch for {label}"
            );
        }
        let bin = std::env::temp_dir().join(format!(
            "taut_evolve_r13_parity_{}_{}_{}",
            idx,
            label,
            std::process::id()
        ));
        let opts = BuildOptions {
            opt_level: "O2".into(),
            ..Default::default()
        };
        let (_, run) = compile_and_run_for_test(&prog, &bin, &opts)
            .unwrap_or_else(|e| panic!("LLVM AOT failed for {label}: {e}"));
        let _ = fs::remove_file(&bin);
        assert!(run.status.success(), "LLVM AOT exited non-zero for {label}");
        let aot_out = String::from_utf8_lossy(&run.stdout);
        assert_eq!(
            aot_out.lines().next().unwrap_or("").trim(),
            format!("main() => {expected}"),
            "LLVM AOT -O2 mismatch for {label}: {aot_out}"
        );

        let make_v2 = |target: i64| {
            parse(&format!(
                r#"
import std.evolve
{shared_defs}
@evolve.schema("parity13.Box")
pub record Box {{
    @evolve.field(1) v Int
    @evolve.field(2) flag Int where self == {target}
}}
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{ Box@v2 {{ v = o.v, flag = compute() }} }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
            ))
            .unwrap()
        };
        assert!(
            taut_evolve::check_evolution(&v1, &make_v2(*expected)).safe_to_release,
            "verifier must prove true runtime result `{expected}` for {label}"
        );
        assert!(
            !taut_evolve::check_evolution(&v1, &make_v2(*wrong)).safe_to_release,
            "verifier must reject wrong result `{wrong}` for {label}"
        );
    }

    // Negative parity cases: BOTH normal compiler (E0202) AND evolution verifier MUST reject bad arity!
    for (label, body) in [
        (
            "some_two_args",
            r#"
pub pure fn compute() Int {
    let q = Some(1, 2)
    match q { None => 0  _ => 7 }
}
"#,
        ),
        (
            "some_zero_args",
            r#"
pub pure fn compute() Int {
    let q = Some()
    match q { None => 0  _ => 7 }
}
"#,
        ),
        (
            "ok_two_args",
            r#"
pub pure fn compute() Int {
    let q = Ok(1, 2)
    match q { Err(_) => 0  _ => 7 }
}
"#,
        ),
    ] {
        let prog = parse(&format!("{body}\npub fn main() Int {{ compute() }}\n")).unwrap();
        let vrep = taut_verify::check_program(&prog);
        assert!(
            !vrep.ok && vrep.diagnostics.iter().any(|d| d.code == "E0202"),
            "normal compiler must reject {label} with E0202: {:?}",
            vrep.diagnostics
        );
        let v2 = parse(&format!(
            r#"
import std.evolve
{body}
@evolve.schema("parity13.Box")
pub record Box {{ @evolve.field(1) v Int, @evolve.field(2) flag Int where self >= 0 }}
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{ Box@v2 {{ v = o.v, flag = compute() }} }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
        ))
        .unwrap();
        assert!(
            !taut_evolve::check_evolution(&v1, &v2).safe_to_release,
            "evolution verifier must also reject {label} matching E0202"
        );
    }
}

#[test]
fn evolve_round14_jit_aot_verifier_parity_for_u64_pat_result_any_bitwise_arm_and_none_call() {
    use taut_syntax::parse;

    let v1 = parse(
        r#"
import std.evolve
@evolve.schema("parity14.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
    )
    .unwrap();

    let positive_cases: [(&str, &str, i64, i64, bool); 9] = [
        (
            "u64_match_neg1",
            r#"
pub pure fn compute() Int {
    let a = (-1) as UInt64
    match a { -1 => 7  _ => 0 }
}
"#,
            7,
            0,
            true,
        ),
        (
            "u8_match_neg1_no_match",
            r#"
pub pure fn compute() Int {
    let a = (-1) as UInt8
    match a { -1 => 7  _ => 0 }
}
"#,
            0,
            7,
            true,
        ),
        (
            "result_if_ok_any_else_rr_true",
            r#"
interface Eq { fn eq(self, other Self) Bool }
pub record R { x Int }
pub type RR = R
impl Eq for R { pure fn eq(self, other R) Bool { false } }
impl Eq for RR { pure fn eq(self, other RR) Bool { true } }
pub pure fn pick(k Bool, t Result[Int, RR]) Int {
    let b R = R { x = 4 }
    let q = if k { Ok(1) } else { t }
    let y = match q { Err(v) => v  _ => b }
    if y.eq(y) { 7 } else { 0 }
}
pub pure fn compute() Int {
    let rr RR = R { x = 1 }
    let t Result[Int, RR] = Err(rr)
    pick(true, t)
}
"#,
            0,
            7,
            true,
        ),
        (
            "result_if_ok_any_else_rr_false_ok",
            r#"
interface Eq { fn eq(self, other Self) Bool }
pub record R { x Int }
pub type RR = R
impl Eq for R { pure fn eq(self, other R) Bool { false } }
impl Eq for RR { pure fn eq(self, other RR) Bool { true } }
pub pure fn pick(k Bool, t Result[Int, RR]) Int {
    let b R = R { x = 4 }
    let q = if k { Ok(1) } else { t }
    let y = match q { Err(v) => v  _ => b }
    if y.eq(y) { 7 } else { 0 }
}
pub pure fn compute() Int {
    let t Result[Int, RR] = Ok(2)
    pick(false, t)
}
"#,
            0,
            7,
            true,
        ),
        (
            "result_if_ok_any_else_rr_false_err",
            r#"
interface Eq { fn eq(self, other Self) Bool }
pub record R { x Int }
pub type RR = R
impl Eq for R { pure fn eq(self, other R) Bool { false } }
impl Eq for RR { pure fn eq(self, other RR) Bool { true } }
pub pure fn pick(k Bool, t Result[Int, RR]) Int {
    let b R = R { x = 4 }
    let q = if k { Ok(1) } else { t }
    let y = match q { Err(v) => v  _ => b }
    if y.eq(y) { 7 } else { 0 }
}
pub pure fn compute() Int {
    let rr RR = R { x = 1 }
    let t Result[Int, RR] = Err(rr)
    pick(false, t)
}
"#,
            0,
            7,
            true,
        ),
        (
            "result_if_annotated_ok_rr_false",
            r#"
interface Eq { fn eq(self, other Self) Bool }
pub record R { x Int }
pub type RR = R
impl Eq for R { pure fn eq(self, other R) Bool { false } }
impl Eq for RR { pure fn eq(self, other RR) Bool { true } }
pub pure fn pick(k Bool, t Result[Int, RR]) Int {
    let b R = R { x = 4 }
    let q = if k { let r Result[Int, RR] = Ok(1); r } else { t }
    let y = match q { Err(v) => v  _ => b }
    if y.eq(y) { 7 } else { 0 }
}
pub pure fn compute() Int {
    let rr RR = R { x = 1 }
    let t Result[Int, RR] = Err(rr)
    pick(false, t)
}
"#,
            7,
            0,
            true,
        ),
        (
            "dead_arm_bitand_int64",
            r#"
interface Eq { fn eq(self, other Self) Bool }
impl Eq for Int { pure fn eq(self, other Int) Bool { false } }
impl Eq for Int64 { pure fn eq(self, other Int64) Bool { true } }
pub pure fn pick(p Option[Int64]) Int {
    let b Int = 1
    let y = match p { Some(z) => z & z  _ => b }
    if y.eq(y) { 7 } else { 0 }
}
pub pure fn compute() Int { pick(None) }
"#,
            7,
            0,
            true,
        ),
        (
            "dead_arm_shl_int64",
            r#"
interface Eq { fn eq(self, other Self) Bool }
impl Eq for Int { pure fn eq(self, other Int) Bool { false } }
impl Eq for Int64 { pure fn eq(self, other Int64) Bool { true } }
pub pure fn pick(p Option[Int64]) Int {
    let b Int = 1
    let y = match p { Some(z) => z << 0  _ => b }
    if y.eq(y) { 7 } else { 0 }
}
pub pure fn compute() Int { pick(None) }
"#,
            7,
            0,
            true,
        ),
        (
            "dead_arm_bitnot_int64",
            r#"
interface Eq { fn eq(self, other Self) Bool }
impl Eq for Int { pure fn eq(self, other Int) Bool { false } }
impl Eq for Int64 { pure fn eq(self, other Int64) Bool { true } }
pub pure fn pick(p Option[Int64]) Int {
    let b Int = 1
    let y = match p { Some(z) => ~z  _ => b }
    if y.eq(y) { 7 } else { 0 }
}
pub pure fn compute() Int { pick(None) }
"#,
            7,
            0,
            true,
        ),
    ];

    for (idx, (label, shared_defs, expected, wrong, run_inproc_jit)) in positive_cases.iter().enumerate() {
        let run_src = format!("{shared_defs}\npub fn main() Int {{ compute() }}\n");
        let prog = parse(&run_src).unwrap();
        let vrep = taut_verify::check_program(&prog);
        assert!(
            vrep.ok,
            "normal compiler must accept {label}: {:?}",
            vrep.diagnostics
        );
        if *run_inproc_jit {
            let _guard = PERCEUS_TEST_LOCK
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let jit = taut_codegen::JitProgram::compile(&prog)
                .unwrap_or_else(|e| panic!("JIT compile failed for {label}: {e}"));
            assert_eq!(
                jit.call_0("main").unwrap(),
                *expected,
                "Cranelift JIT mismatch for {label}"
            );
        }
        let bin = std::env::temp_dir().join(format!(
            "taut_evolve_r14_parity_{}_{}_{}",
            idx,
            label,
            std::process::id()
        ));
        let opts = BuildOptions {
            opt_level: "O2".into(),
            ..Default::default()
        };
        let (_, run) = compile_and_run_for_test(&prog, &bin, &opts)
            .unwrap_or_else(|e| panic!("LLVM AOT failed for {label}: {e}"));
        let _ = fs::remove_file(&bin);
        assert!(run.status.success(), "LLVM AOT exited non-zero for {label}");
        let aot_out = String::from_utf8_lossy(&run.stdout);
        assert_eq!(
            aot_out.lines().next().unwrap_or("").trim(),
            format!("main() => {expected}"),
            "LLVM AOT -O2 mismatch for {label}: {aot_out}"
        );

        let make_v2 = |target: i64| {
            parse(&format!(
                r#"
import std.evolve
{shared_defs}
@evolve.schema("parity14.Box")
pub record Box {{
    @evolve.field(1) v Int
    @evolve.field(2) flag Int where self == {target}
}}
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{ Box@v2 {{ v = o.v, flag = compute() }} }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
            ))
            .unwrap()
        };
        assert!(
            taut_evolve::check_evolution(&v1, &make_v2(*expected)).safe_to_release,
            "verifier must prove true runtime result `{expected}` for {label}"
        );
        assert!(
            !taut_evolve::check_evolution(&v1, &make_v2(*wrong)).safe_to_release,
            "verifier must reject wrong result `{wrong}` for {label}"
        );
    }

    // Negative parity: `None()` and `Option.None()` fail BOTH normal compiler (E0201/E0207) & verifier!
    for (label, expected_code, body) in [
        (
            "none_call",
            "E0201",
            r#"
pub pure fn compute() Int {
    let q Option[Int] = None()
    match q { Some(x) => x  None => 7 }
}
"#,
        ),
        (
            "option_none_call",
            "E0207",
            r#"
pub pure fn compute() Int {
    let q Option[Int] = Option.None()
    match q { Some(x) => x  None => 7 }
}
"#,
        ),
    ] {
        let prog = parse(&format!("{body}\npub fn main() Int {{ compute() }}\n")).unwrap();
        let vrep = taut_verify::check_program(&prog);
        assert!(
            !vrep.ok && vrep.diagnostics.iter().any(|d| d.code == expected_code),
            "normal compiler must reject {label} with {expected_code}: {:?}",
            vrep.diagnostics
        );
        let v2 = parse(&format!(
            r#"
import std.evolve
{body}
@evolve.schema("parity14.Box")
pub record Box {{ @evolve.field(1) v Int, @evolve.field(2) flag Int where self >= 0 }}
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{ Box@v2 {{ v = o.v, flag = compute() }} }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
        ))
        .unwrap();
        assert!(
            !taut_evolve::check_evolution(&v1, &v2).safe_to_release,
            "evolution verifier must also reject {label} matching {expected_code}"
        );
    }
}

#[test]
fn evolve_round15_jit_aot_verifier_parity_for_nested_any_dead_none_and_user_fn_none() {
    use taut_syntax::parse;

    let v1 = parse(
        r#"
import std.evolve
@evolve.schema("parity15.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
    )
    .unwrap();

    let positive_cases: [(&str, &str, i64, i64); 2] = [
        (
            "nested_match_preserves_any_from_result_err",
            r#"
interface Eq { fn eq(self, other Self) Bool }
impl Eq for Int { pure fn eq(self, other Int) Bool { false } }
impl Eq for Int64 { pure fn eq(self, other Int64) Bool { true } }
pub pure fn pick(t Result[Int, Int64], p Option[Int]) Int {
    let b Int = 1
    let q = if false { Ok(1) } else { t }
    let y = match q {
        Err(v) => match p {
            Some(_) => v
            _ => b
        }
        _ => b
    }
    if y.eq(y) { 7 } else { 0 }
}
pub pure fn compute() Int {
    let t Result[Int, Int64] = Err(5 as Int64)
    pick(t, None)
}
"#,
            0,
            7,
        ),
        (
            "user_defined_pure_fn_none",
            r#"
pub pure fn None() Option[Int] { Some(7) }
pub pure fn compute() Int {
    let q = None()
    match q {
        Some(x) => x
        None => 0
    }
}
"#,
            7,
            0,
        ),
    ];

    for (idx, (label, shared_defs, expected, wrong)) in positive_cases.iter().enumerate() {
        let run_src = format!("{shared_defs}\npub fn main() Int {{ compute() }}\n");
        let prog = parse(&run_src).unwrap();
        let vrep = taut_verify::check_program(&prog);
        assert!(
            vrep.ok,
            "normal compiler must accept {label}: {:?}",
            vrep.diagnostics
        );
        {
            let _guard = PERCEUS_TEST_LOCK
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let jit = taut_codegen::JitProgram::compile(&prog)
                .unwrap_or_else(|e| panic!("JIT compile failed for {label}: {e}"));
            assert_eq!(
                jit.call_0("main").unwrap(),
                *expected,
                "Cranelift JIT mismatch for {label}"
            );
        }
        let bin = std::env::temp_dir().join(format!(
            "taut_evolve_r15_parity_{}_{}_{}",
            idx,
            label,
            std::process::id()
        ));
        let opts = BuildOptions {
            opt_level: "O2".into(),
            ..Default::default()
        };
        let (_, run) = compile_and_run_for_test(&prog, &bin, &opts)
            .unwrap_or_else(|e| panic!("LLVM AOT failed for {label}: {e}"));
        let _ = fs::remove_file(&bin);
        assert!(run.status.success(), "LLVM AOT exited non-zero for {label}");
        let aot_out = String::from_utf8_lossy(&run.stdout);
        assert_eq!(
            aot_out.lines().next().unwrap_or("").trim(),
            format!("main() => {expected}"),
            "LLVM AOT -O2 mismatch for {label}: {aot_out}"
        );

        let make_v2 = |target: i64| {
            parse(&format!(
                r#"
import std.evolve
{shared_defs}
@evolve.schema("parity15.Box")
pub record Box {{
    @evolve.field(1) v Int
    @evolve.field(2) flag Int where self == {target}
}}
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{ Box@v2 {{ v = o.v, flag = compute() }} }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
            ))
            .unwrap()
        };
        assert!(
            taut_evolve::check_evolution(&v1, &make_v2(*expected)).safe_to_release,
            "verifier must prove true runtime result `{expected}` for {label}"
        );
        assert!(
            !taut_evolve::check_evolution(&v1, &make_v2(*wrong)).safe_to_release,
            "verifier must reject wrong result `{wrong}` for {label}"
        );
    }

    // Negative parity: dead match arm calling `None()` / `Option.None()` fails BOTH compiler & verifier!
    for (label, expected_code, dead_arm) in [
        ("dead_arm_none_call", "E0201", "None()"),
        ("dead_arm_option_none_call", "E0207", "Option.None()"),
    ] {
        let body = format!(
            r#"
pub pure fn compute() Int {{
    let p Option[Int] = None
    let q = match p {{
        None => None
        Some(_) => {dead_arm}
    }}
    match q {{ Some(x) => x  None => 7 }}
}}
"#
        );
        let prog = parse(&format!("{body}\npub fn main() Int {{ compute() }}\n")).unwrap();
        let vrep = taut_verify::check_program(&prog);
        assert!(
            !vrep.ok && vrep.diagnostics.iter().any(|d| d.code == expected_code),
            "normal compiler must reject {label} with {expected_code}: {:?}",
            vrep.diagnostics
        );
        let v2 = parse(&format!(
            r#"
import std.evolve
{body}
@evolve.schema("parity15.Box")
pub record Box {{ @evolve.field(1) v Int, @evolve.field(2) flag Int where self >= 0 }}
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{ Box@v2 {{ v = o.v, flag = compute() }} }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
        ))
        .unwrap();
        assert!(
            !taut_evolve::check_evolution(&v1, &v2).safe_to_release,
            "evolution verifier must also reject {label} matching {expected_code}"
        );
    }
}

#[test]
fn evolve_round16_jit_aot_verifier_parity_for_tuple_any_if_true_any_user_some_ok_and_dead_cast_let()
{
    use taut_syntax::parse;

    let v1 = parse(
        r#"
import std.evolve
@evolve.schema("parity16.Box")
pub record Box {
    @evolve.field(1) v Int
}
"#,
    )
    .unwrap();

    let positive_cases: [(&str, &str, i64, i64); 5] = [
        (
            "tuple_payload_preserves_any_in_nested_match",
            r#"
interface Eq { fn eq(self, other Self) Bool }
impl Eq for Int { pure fn eq(self, other Int) Bool { false } }
impl Eq for Int64 { pure fn eq(self, other Int64) Bool { true } }
pub pure fn pick(t Result[Int, (Int64, Int)], p Option[Int]) Int {
    let b (Int, Int) = (1, 2)
    let q = if false { Ok(1) } else { t }
    let y = match q {
        Err(v) => match p {
            Some(_) => v
            _ => b
        }
        _ => b
    }
    if y.0.eq(y.0) { 7 } else { 0 }
}
pub pure fn compute() Int {
    let t Result[Int, (Int64, Int)] = Err((5 as Int64, 6))
    pick(t, None)
}
"#,
            0,
            7,
        ),
        (
            "if_true_any_falls_back_to_else_int64",
            r#"
interface Eq { fn eq(self, other Self) Bool }
impl Eq for Int { pure fn eq(self, other Int) Bool { false } }
impl Eq for Int64 { pure fn eq(self, other Int64) Bool { true } }
pub pure fn pick(t Result[Int, Int64], p Option[Int]) Int {
    let b Int64 = 3 as Int64
    let c Int = 1
    let q = if false { Ok(1) } else { t }
    let z = match q {
        Err(v) => {
            let y = if true { v } else { b }
            match p {
                Some(_) => y
                _ => c
            }
        }
        _ => c
    }
    if z.eq(z) { 7 } else { 0 }
}
pub pure fn compute() Int {
    let t Result[Int, Int64] = Err(5 as Int64)
    pick(t, None)
}
"#,
            7,
            0,
        ),
        (
            "user_fn_some_inferred_as_declared_option_int64",
            r#"
interface Eq { fn eq(self, other Self) Bool }
impl Eq for Int { pure fn eq(self, other Int) Bool { false } }
impl Eq for Int64 { pure fn eq(self, other Int64) Bool { true } }
pub pure fn Some(x Int) Option[Int64] { None }
pub pure fn compute() Int {
    let b Int64 = 1 as Int64
    let p = Some(7)
    let y = match p {
        Some(v) => v
        _ => b
    }
    if y.eq(y) { 7 } else { 0 }
}
"#,
            7,
            0,
        ),
        (
            "user_fn_ok_inferred_as_declared_result_int64_int",
            r#"
interface Eq { fn eq(self, other Self) Bool }
impl Eq for Int { pure fn eq(self, other Int) Bool { false } }
impl Eq for Int64 { pure fn eq(self, other Int64) Bool { true } }
pub pure fn Ok(x Int) Result[Int64, Int] { Err(0) }
pub pure fn compute() Int {
    let b Int64 = 1 as Int64
    let p = Ok(7)
    let y = match p {
        Ok(v) => v
        _ => b
    }
    if y.eq(y) { 7 } else { 0 }
}
"#,
            7,
            0,
        ),
        (
            "user_fn_err_inferred_as_declared_result_int_int64",
            r#"
interface Eq { fn eq(self, other Self) Bool }
impl Eq for Int { pure fn eq(self, other Int) Bool { false } }
impl Eq for Int64 { pure fn eq(self, other Int64) Bool { true } }
pub pure fn Err(x Int) Result[Int, Int64] { Ok(0) }
pub pure fn compute() Int {
    let b Int64 = 1 as Int64
    let p = Err(7)
    let y = match p {
        Err(v) => v
        _ => b
    }
    if y.eq(y) { 7 } else { 0 }
}
"#,
            7,
            0,
        ),
    ];

    for (idx, (label, shared_defs, expected, wrong)) in positive_cases.iter().enumerate() {
        let run_src = format!("{shared_defs}\npub fn main() Int {{ compute() }}\n");
        let prog = parse(&run_src).unwrap();
        let vrep = taut_verify::check_program(&prog);
        assert!(
            vrep.ok,
            "normal compiler must accept {label}: {:?}",
            vrep.diagnostics
        );
        {
            let _guard = PERCEUS_TEST_LOCK
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let jit = taut_codegen::JitProgram::compile(&prog)
                .unwrap_or_else(|e| panic!("JIT compile failed for {label}: {e}"));
            assert_eq!(
                jit.call_0("main").unwrap(),
                *expected,
                "Cranelift JIT mismatch for {label}"
            );
        }
        let bin = std::env::temp_dir().join(format!(
            "taut_evolve_r16_parity_{}_{}_{}",
            idx,
            label,
            std::process::id()
        ));
        let opts = BuildOptions {
            opt_level: "O2".into(),
            ..Default::default()
        };
        let (_, run) = compile_and_run_for_test(&prog, &bin, &opts)
            .unwrap_or_else(|e| panic!("LLVM AOT failed for {label}: {e}"));
        let _ = fs::remove_file(&bin);
        assert!(run.status.success(), "LLVM AOT exited non-zero for {label}");
        let aot_out = String::from_utf8_lossy(&run.stdout);
        assert_eq!(
            aot_out.lines().next().unwrap_or("").trim(),
            format!("main() => {expected}"),
            "LLVM AOT -O2 mismatch for {label}: {aot_out}"
        );

        let make_v2 = |target: i64| {
            parse(&format!(
                r#"
import std.evolve
{shared_defs}
@evolve.schema("parity16.Box")
pub record Box {{
    @evolve.field(1) v Int
    @evolve.field(2) flag Int where self == {target}
}}
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{ Box@v2 {{ v = o.v, flag = compute() }} }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
            ))
            .unwrap()
        };
        assert!(
            taut_evolve::check_evolution(&v1, &make_v2(*expected)).safe_to_release,
            "verifier must prove true runtime result `{expected}` for {label}"
        );
        assert!(
            !taut_evolve::check_evolution(&v1, &make_v2(*wrong)).safe_to_release,
            "verifier must reject wrong result `{wrong}` for {label}"
        );
    }

    // Negative parity: dead arm `None() as Int` (E0201) and annotated `let` with `Option.None()` (E0207).
    for (label, expected_code, dead_arm) in [
        ("dead_arm_cast_none_call", "E0201", "None() as Int"),
        (
            "dead_arm_annotated_let_option_none",
            "E0207",
            "{ let q Option[Int] = Option.None(); 7 }",
        ),
    ] {
        let body = format!(
            r#"
pub pure fn compute() Int {{
    let p Option[Int] = None
    match p {{
        None => 7
        Some(_) => {dead_arm}
    }}
}}
"#
        );
        let prog = parse(&format!("{body}\npub fn main() Int {{ compute() }}\n")).unwrap();
        let vrep = taut_verify::check_program(&prog);
        assert!(
            !vrep.ok && vrep.diagnostics.iter().any(|d| d.code == expected_code),
            "normal compiler must reject {label} with {expected_code}: {:?}",
            vrep.diagnostics
        );
        let v2 = parse(&format!(
            r#"
import std.evolve
{body}
@evolve.schema("parity16.Box")
pub record Box {{ @evolve.field(1) v Int, @evolve.field(2) flag Int where self == 7 }}
@evolve.migration(entity = "Box", from = "v1", to = "v2", down = down)
pub pure fn up(o Box@v1) Box@v2 {{ Box@v2 {{ v = o.v, flag = compute() }} }}
@evolve.allow_loss(n.flag)
pub pure fn down(n Box@v2) Box@v1 {{ Box@v1 {{ v = n.v }} }}
"#
        ))
        .unwrap();
        assert!(
            !taut_evolve::check_evolution(&v1, &v2).safe_to_release,
            "evolution verifier must also reject {label} matching {expected_code}"
        );
    }
}

#[test]
fn adr0004_generic_refinements_tuple_exhaustiveness_and_state_machine_replay() {
    use taut_syntax::parse;

    // 1. Positive end-to-end (verify + Cranelift JIT + LLVM AOT -O2):
    //    - Generic refinement alias with interface bounds: `NonNegative[Int]` + `as?`
    //    - Complete tuple match exhaustiveness on `(Door, DoorEvent)`
    //    - Associated types `type Event` / `type Rejection` on `StateMachine` + generic `replay`
    let positive_src = r#"
import std.verify
interface Zero {
    pure fn zero() Self
}
interface PartialOrd {
    pure fn partial_cmp(self, other Self) Option[Int]
}
impl Zero for Int {
    pure fn zero() Int { 0 }
}
impl PartialOrd for Int {
    pure fn partial_cmp(self, other Int) Option[Int] {
        if self < other { return Some(-1) }
        if self > other { return Some(1) }
        Some(0)
    }
}

type NonNegative[T Zero + PartialOrd] = T where self >= 0

record RetryPolicy {
    retries NonNegative[Int]
}

pure fn retry_policy(raw Int) Result[RetryPolicy, Text] {
    let n = (raw as? NonNegative[Int])?
    Ok(RetryPolicy { retries = n })
}

enum Door { Closed, Open }
enum DoorEvent { Push, Pull }
enum DoorError { AlreadyClosed, AlreadyOpen }

interface StateMachine {
    type Event
    type Rejection
    pure fn step(self, event Self.Event) Result[Self, Self.Rejection]
}

impl StateMachine for Door {
    type Event = DoorEvent
    type Rejection = DoorError

    @verify.strict_match
    pure fn step(self, event DoorEvent) Result[Door, DoorError] {
        match (self, event) {
            (Closed, Push) => Ok(Open)
            (Open, Pull) => Ok(Closed)
            (Closed, Pull) => Err(AlreadyClosed)
            (Open, Push) => Err(AlreadyOpen)
        }
    }
}

pure fn replay[M StateMachine](initial M, events List[M.Event]) Result[M, M.Rejection] {
    var state = initial
    for event in events {
        state = state.step(event)?
    }
    Ok(state)
}

pub fn main() Int {
    let r1 = match retry_policy(5) {
        Ok(p) => p.retries
        Err(_) => -100
    }
    let r2 = match retry_policy(-3) {
        Ok(_) => -200
        Err(_) => 10
    }
    let d1 = match replay(Closed, [Push, Pull]) {
        Ok(Closed) => 100
        Ok(Open) => 1
        Err(_) => 2
    }
    let d2 = match replay(Closed, [Pull]) {
        Err(AlreadyClosed) => 1000
        Err(AlreadyOpen) => 3
        Ok(_) => 4
    }
    r1 + r2 + d1 + d2
}
"#;
    let prog = parse(positive_src).unwrap();
    let vrep = taut_verify::check_program(&prog);
    assert!(
        vrep.ok,
        "ADR-0004 positive program must verify cleanly: {:?}",
        vrep.diagnostics
    );

    {
        let _guard = PERCEUS_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let jit = taut_codegen::JitProgram::compile(&prog)
            .unwrap_or_else(|e| panic!("JIT compile failed for ADR-0004: {e}"));
        assert_eq!(jit.call_0("main").unwrap(), 1115);
    }

    let bin = std::env::temp_dir().join(format!("taut_adr0004_{}", std::process::id()));
    let opts = BuildOptions {
        opt_level: "O2".into(),
        ..Default::default()
    };
    let (_, run) = compile_and_run_for_test(&prog, &bin, &opts)
        .unwrap_or_else(|e| panic!("LLVM AOT failed for ADR-0004: {e}"));
    let _ = fs::remove_file(&bin);
    assert!(run.status.success());
    let aot_out = String::from_utf8_lossy(&run.stdout);
    assert_eq!(
        aot_out.lines().next().unwrap_or("").trim(),
        "main() => 1115",
        "LLVM AOT output mismatch: {aot_out}"
    );

    // 2. Negative control: `NonNegative[Bool]` violates `Zero + PartialOrd` bounds -> E0505!
    let bad_bound = parse(
        r#"
interface Zero { pure fn zero() Self }
interface PartialOrd { pure fn partial_cmp(self, other Self) Option[Int] }
type NonNegative[T Zero + PartialOrd] = T where self >= 0
record Bad { x NonNegative[Bool] }
"#,
    )
    .unwrap();
    let rep_bound = taut_verify::check_program(&bad_bound);
    assert!(
        !rep_bound.ok && rep_bound.diagnostics.iter().any(|d| d.code == "E0505"),
        "NonNegative[Bool] must fail with E0505: {:?}",
        rep_bound.diagnostics
    );

    // 3. Negative control: Tuple match missing `(Closed, Timeout)` and `(Open, Timeout)` -> E0301!
    let bad_tuple_match = parse(
        r#"
enum Door { Closed, Open }
enum DoorEvent { Push, Pull, Timeout }
pure fn step(s Door, e DoorEvent) Int {
    match (s, e) {
        (Closed, Push) => 1
        (Open, Pull) => 2
        (Closed, Pull) => 3
        (Open, Push) => 4
    }
}
"#,
    )
    .unwrap();
    let rep_tup = taut_verify::check_program(&bad_tuple_match);
    assert!(
        !rep_tup.ok
            && rep_tup.diagnostics.iter().any(|d| d.code == "E0301"
                && d.message.contains("(Closed, Timeout)")
                && d.message.contains("(Open, Timeout)")),
        "tuple match must report missing (Closed, Timeout) and (Open, Timeout): {:?}",
        rep_tup.diagnostics
    );

    // 4. Negative control: Guarded payload arm `Pay(amount) if amount > 0` without fallback -> E0301!
    let bad_guard = parse(
        r#"
enum Cmd { Pay(Int), Cancel }
pure fn handle(c Cmd) Int {
    match c {
        Pay(amount) if amount > 0 => amount
        Cancel => 0
    }
}
"#,
    )
    .unwrap();
    let rep_guard = taut_verify::check_program(&bad_guard);
    assert!(
        !rep_guard.ok
            && rep_guard
                .diagnostics
                .iter()
                .any(|d| d.code == "E0301" && d.message.contains("Pay(_)")),
        "guarded Pay arm must report missing Pay(_): {:?}",
        rep_guard.diagnostics
    );

    // 5. Negative control: `@verify.strict_match` rejects catch-all `_` -> E0302!
    let bad_strict = parse(
        r#"
import std.verify
enum Door { Closed, Open }
@verify.strict_match
pure fn f(d Door) Int {
    match d {
        Closed => 1
        _ => 2
    }
}
"#,
    )
    .unwrap();
    let rep_strict = taut_verify::check_program(&bad_strict);
    assert!(
        !rep_strict.ok && rep_strict.diagnostics.iter().any(|d| d.code == "E0302"),
        "@verify.strict_match must reject catch-all wildcard with E0302: {:?}",
        rep_strict.diagnostics
    );

    // 6. Negative control: missing associated type binding in `impl StateMachine` -> E0501!
    let bad_assoc = parse(
        r#"
enum Door { Closed, Open }
enum DoorEvent { Push, Pull }
enum DoorError { AlreadyClosed }
interface StateMachine {
    type Event
    type Rejection
    pure fn step(self, event Self.Event) Result[Self, Self.Rejection]
}
impl StateMachine for Door {
    type Rejection = DoorError
    pure fn step(self, event DoorEvent) Result[Door, DoorError] { Ok(self) }
}
"#,
    )
    .unwrap();
    let rep_assoc = taut_verify::check_program(&bad_assoc);
    assert!(
        !rep_assoc.ok
            && rep_assoc
                .diagnostics
                .iter()
                .any(|d| d.code == "E0501" && d.message.contains("Event")),
        "missing associated type `Event` must fail with E0501: {:?}",
        rep_assoc.diagnostics
    );
}

#[test]
fn adr0004_hygienic_quote_macros_and_adr0005_user_extensible_derive() {
    use taut_syntax::parse;

    // 1. Hygienic macros (`add_one`, `quote expr` / `unquote`, nested hygiene,
    //    single evaluation of side-effecting args, top-level `quote items`)
    //    + user-defined `@derive_impl(RedactedDebug)` with `@redact` attribute reflection!
    let src = r#"
pub macro add_one(x) { { let tmp = 1; x + tmp } }

pub macro add_one_quoted(x) {
    quote expr {
        let tmp = 1
        unquote(x) + tmp
    }
}

pub macro double_once(x) {
    quote expr {
        let val = unquote(x)
        val + val
    }
}

pub macro retry(attempts, body) {
    quote expr {
        var i = 0
        var last = Err("no attempts")
        while i < unquote(attempts) {
            let res = unquote(body)
            match res {
                Ok(v) => {
                    last = Ok(v)
                    break
                }
                Err(e) => {
                    last = Err(e)
                }
            }
            i += 1
        }
        last
    }
}

pub macro gen_answer() {
    quote items {
        pub pure fn generated_answer() Int {
            let tmp = 6
            tmp * 7
        }
    }
}

gen_answer!()

pub record Counter {
    n Int
}

pub fn bump(inout c Counter) Int {
    c.n = c.n + 1
    c.n
}

pub fn read_once(inout reads Counter) Result[Int, Text] {
    reads.n = reads.n + 1
    if reads.n < 3 {
        Err("transient")
    } else {
        Ok(77)
    }
}

pub fn load_with_retry(inout loads Counter, inout reads Counter) Result[Int, Text] {
    loads.n = loads.n + 1
    retry!(3, read_once(reads))
}

pub interface RedactedDebug {
    pure fn redacted_debug(self) Text
}

@derive_impl(RedactedDebug)
pub comptime fn derive_redacted_debug(info TypeInfo) Text {
    var body = "\"" ++ info.name ++ "(\""
    var i = 0
    while i < info.field_count {
        let f = info.fields[i]
        let sep = if i > 0 { ", " } else { "" }
        if has_attr(f, "redact") {
            body = body ++ " ++ \"" ++ sep ++ f.name ++ "=***\""
        } else {
            body = body ++ " ++ \"" ++ sep ++ f.name ++ "=\" ++ self." ++ f.name
        }
        i += 1
    }
    body = body ++ " ++ \")\""
    "impl RedactedDebug for " ++ info.name ++ " { pure fn redacted_debug(self) Text { " ++ body ++ " } }"
}

@derive(RedactedDebug)
pub record Account {
    name Text
    @redact token Text
}

pub fn main() Int {
    let tmp = 40
    let val = 999
    let a = add_one!(tmp)
    let b = add_one_quoted!(add_one_quoted!(tmp))
    var ctr = Counter { n = 10 }
    let doubled = double_once!(bump(ctr))
    let c = generated_answer()
    let acc = Account { name = "Ada", token = "secret" }
    let dbg = acc.redacted_debug()
    let raw_ok = acc.token == "secret"
    var loads = Counter { n = 0 }
    var reads = Counter { n = 0 }
    let load_res = load_with_retry(loads, reads)
    let retry_ok = match load_res {
        Ok(v) => v == 77 && loads.n == 1 && reads.n == 3
        Err(_) => false
    }
    let d = if dbg == "Account(name=Ada, token=***)" && raw_ok && retry_ok && ctr.n == 11 && val == 999 { 1000 } else { 0 }
    a + b + doubled + c + d
}
"#;
    let prog = parse(src).unwrap();
    let vrep = taut_verify::check_program(&prog);
    assert!(
        vrep.ok,
        "hygienic quote + user @derive_impl program must verify cleanly: {:?}",
        vrep.diagnostics
    );

    // Expected: a=41 + b=42 + doubled=22 (bump called once -> 11, 11+11=22) + c=42 + d=1000 = 1147
    {
        let _guard = PERCEUS_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let jit = taut_codegen::JitProgram::compile(&prog)
            .unwrap_or_else(|e| panic!("JIT compile failed for ADR-0004/0005: {e}"));
        assert_eq!(jit.call_0("main").unwrap(), 1147);
    }

    let bin = std::env::temp_dir().join(format!("taut_adr0004_0005_{}", std::process::id()));
    let opts = BuildOptions {
        opt_level: "O2".into(),
        ..Default::default()
    };
    let (_, run) = compile_and_run_for_test(&prog, &bin, &opts)
        .unwrap_or_else(|e| panic!("LLVM AOT failed for ADR-0004/0005: {e}"));
    let _ = fs::remove_file(&bin);
    assert!(run.status.success());
    let aot_out = String::from_utf8_lossy(&run.stdout);
    assert_eq!(
        aot_out.lines().next().unwrap_or("").trim(),
        "main() => 1147",
        "LLVM AOT output mismatch: {aot_out}"
    );

    // 2. Negative controls: fragment kind mismatch in BOTH directions!
    let err1 = parse(
        r#"
pub macro items_m() { quote items { pub pure fn f() Int { 1 } } }
pub fn main() Int { items_m!() }
"#,
    )
    .unwrap_err()
    .to_string();
    assert!(
        err1.contains("fragment kind mismatch"),
        "expected fragment kind mismatch error, got: {err1}"
    );

    let err2 = parse(
        r#"
pub macro expr_m() { quote expr { 1 + 2 } }
expr_m!()
"#,
    )
    .unwrap_err()
    .to_string();
    assert!(
        err2.contains("fragment kind mismatch"),
        "expected fragment kind mismatch error, got: {err2}"
    );
}

#[test]
fn stdlib_iterators_unicode_and_freestanding_profile() {
    let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let root_dir = manifest_dir.parent().unwrap().parent().unwrap();
    let src = r#"
import std.mem
import std.core.iter
import std.core.freestanding
import std.collections.deque
import std.collections.map
import std.collections.set
import std.collections.ordered_map
import std.collections.ordered_set
import std.text.unicode
import std.core.types

@mem.no_heap
pure fn embedded_crc_test() Int {
    // IEEE 802.3 CRC-32 of ASCII "123456789" MUST equal 0xCBF43926 (3421780262)
    var c = 4294967295
    c = freestanding.crc32_ieee_byte(c, 49)
    c = freestanding.crc32_ieee_byte(c, 50)
    c = freestanding.crc32_ieee_byte(c, 51)
    c = freestanding.crc32_ieee_byte(c, 52)
    c = freestanding.crc32_ieee_byte(c, 53)
    c = freestanding.crc32_ieee_byte(c, 54)
    c = freestanding.crc32_ieee_byte(c, 55)
    c = freestanding.crc32_ieee_byte(c, 56)
    c = freestanding.crc32_ieee_byte(c, 57)
    (c ^ 4294967295) & 4294967295
}

@mem.no_heap
pure fn embedded_arena_and_q16_test() Int {
    var cursor types.NonNegative = 0
    let o1 = freestanding.arena_alloc_offset(cursor, 64, 5, 4)
    let o2 = freestanding.arena_alloc_offset(cursor, 64, 16, 8)
    let o3 = freestanding.arena_alloc_offset(cursor, 64, 100, 8)
    let q = freestanding.q16_to_int_trunc(freestanding.q16_mul(freestanding.q16_from_int(6), freestanding.q16_from_int(7)))
    if o1 == 0 && o2 == 8 && o3 == -1 && freestanding.arena_remaining(cursor, 64) == 40 && q == 42 {
        100
    } else {
        0
    }
}

pub fn main() Int {
    // 1. Lazy zero-allocation iterator pipeline over RangeIter + Filter + Map + Skip + Take + Zip + Deque.iter()
    // range 1..20 -> even: [2,4,6,8,10,12,14,16,18] -> *3: [6,12,18,24,30,...] -> skip 1: [12,18,24,...] -> take 3: [12,18,24]
    let r = iter.range_iter(1, 20)
    let evens = iter.filter_iter(r, |x| (x % 2) == 0)
    let tripled = iter.map_iter(evens, |x| x * 3)
    let skipped = iter.skip_iter(tripled, 1)
    let taken = iter.take_iter(skipped, 3)

    var dq = deque.Deque[Int].new()
    dq.push_back(100)
    dq.push_back(200)
    dq.push_back(300)
    dq.push_back(400)
    let dq_it = dq.iter()

    var zipped = iter.zip_iter(taken, dq_it)
    // Pairs: (12, 100), (18, 200), (24, 300) => sum(a + b) = 12+100 + 18+200 + 24+300 = 654
    let pipe_sum = iter.iter_fold(zipped, 0, |acc, pair| acc + pair.0 + pair.1)

    // 1b. Unified `.iter()` across List, Map, Set, OrderedMap (O(log n)-space sorted!), and OrderedSet
    let xs List[Int] = [1, 2, 3, 4]
    var xs_it = xs.iter()
    let list_it_sum = iter.iter_fold(xs_it, 0, |a, x| a + x)

    var m = map.Map[Int, Int].new()
    m.set(1, 10)
    m.set(2, 20)
    var m_it = m.iter()
    let map_it_sum = iter.iter_fold(m_it, 0, |a, kv| a + kv.0 + kv.1)

    var s = set.Set[Int].new()
    let _ = s.insert(5)
    let _ = s.insert(7)
    var s_it = s.iter()
    let set_it_sum = iter.iter_fold(s_it, 0, |a, v| a + v)

    var om = ordered_map.OrderedMap[Int, Int].new()
    om.set(30, 3)
    om.set(10, 1)
    om.set(20, 2)
    var om_it = om.iter()
    // Ascending key order: (10,1), (20,2), (30,3) -> base-100 positional check: 1*1 + 2*10 + 3*100 = 321!
    let om_collected = iter.iter_collect(om_it)
    let om_sorted_ok = len(om_collected) == 3 && om_collected[0].0 == 10 && om_collected[1].0 == 20 && om_collected[2].0 == 30

    var os = ordered_set.OrderedSet[Int].new()
    let _ = os.insert(9)
    let _ = os.insert(2)
    let _ = os.insert(5)
    var os_it = os.iter()
    let os_list = iter.iter_collect(os_it)
    let os_sorted_ok = len(os_list) == 3 && os_list[0] == 2 && os_list[1] == 5 && os_list[2] == 9

    let coll_iter_ok = list_it_sum == 10 && map_it_sum == 33 && set_it_sum == 12 && om_sorted_ok && os_sorted_ok

    // 2. Unicode SpecialCasing full case folding & uppercase
    let fold_ok = unicode.utf8_eq_ignore_case("Straße", "STRASSE") &&
        unicode.utf8_eq_ignore_case("ΌΣΟΣ", "όσος") &&
        unicode.utf8_eq_ignore_case("ﬁle", "FILE")
    let up_ok = match unicode.utf8_to_upper("straße") {
        Ok(u) => u == "STRASSE"
        Err(_) => false
    }

    // 3. UAX #29 Extended Grapheme Cluster segmentation:
    //    - 'e' + U+0301 (combining acute) => 1 grapheme
    //    - "a\r\nb" (CRLF stays single grapheme) => 3 graphemes
    //    - 👨‍👩‍👧‍👦 (ZWJ family emoji: 7 codepoints) => 1 grapheme
    //    - 🇺🇸🇨🇳 (4 regional indicators) => 2 graphemes
    let e_acute = match unicode.utf8_from_chars([101, 769]) {
        Ok(s) => s
        Err(_) => ""
    }
    let g_comb = unicode.utf8_grapheme_count(e_acute).unwrap_or(0)
    let g_crlf = unicode.utf8_grapheme_count("a\r\nb").unwrap_or(0)
    let g_zwj  = unicode.utf8_grapheme_count("👨‍👩‍👧‍👦").unwrap_or(0)
    let g_flag = unicode.utf8_grapheme_count("🇺🇸🇨🇳").unwrap_or(0)
    let uax_ok = g_comb == 1 && g_crlf == 3 && g_zwj == 1 && g_flag == 2

    // 4. Freestanding @mem.no_heap CRC-32 + bump arena + Q16.16 + raw-pointer ring buffer
    let crc_ok = embedded_crc_test() == 3421780262
    let arena_score = embedded_arena_and_q16_test()
    var raw = bytes_filled(8, 0)
    let p = bytes_ptr(raw)
    let mp = p as MutPtr[UInt8]
    var rhead types.NonNegative = 0
    var rtail types.NonNegative = 0
    let p1 = freestanding.ring_push_u8(mp, 8, rhead, rtail, 65)
    let p2 = freestanding.ring_push_u8(mp, 8, rhead, rtail, 66)
    let b1 = freestanding.ring_pop_u8(p, 8, rhead, rtail)
    let b2 = freestanding.ring_pop_u8(p, 8, rhead, rtail)
    let b3 = freestanding.ring_pop_u8(p, 8, rhead, rtail)
    let ring_ok = p1 && p2 && b1 == 65 && b2 == 66 && b3 == -1

    let bonus = if coll_iter_ok && fold_ok && up_ok && uax_ok && crc_ok && ring_ok { 1000 } else { 0 }
    // Expected: 654 + 100 + 1000 = 1754
    pipe_sum + arena_score + bonus
}
"#;
    let pid = std::process::id();
    let entry = root_dir
        .join("target")
        .join(format!("test_stdlib_step8_{}.taut", pid));
    fs::write(&entry, src).expect("write step8 test");
    let prog = taut_syntax::load_program_with_imports(&entry).expect("load step8 test");
    let _ = fs::remove_file(&entry);
    let rep = taut_verify::check_program(&prog);
    assert!(rep.ok, "step8 verify failed: {:?}", rep.diagnostics);

    {
        let _guard = PERCEUS_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let jit = taut_codegen::JitProgram::compile(&prog)
            .unwrap_or_else(|e| panic!("JIT compile failed for step8: {e}"));
        assert_eq!(jit.call_0("main").unwrap(), 1754);
    }

    let bin = std::env::temp_dir().join(format!("taut_stdlib_step8_{}", pid));
    let mut opts = BuildOptions {
        opt_level: "O2".into(),
        ..Default::default()
    };
    opts.apply_verified_mir(&rep.mir);
    let (_, run) = compile_and_run_for_test(&prog, &bin, &opts).expect("LLVM AOT step8");
    let _ = fs::remove_file(&bin);
    assert!(run.status.success(), "AOT step8 exited non-zero");
    let aot_out = String::from_utf8_lossy(&run.stdout);
    assert_eq!(
        aot_out.lines().next().unwrap_or("").trim(),
        "main() => 1754",
        "LLVM AOT step8 output mismatch: {aot_out}"
    );

    // Negative control: violating `@mem.no_heap` inside a freestanding embedded function must fail with E0701!
    let bad_embed = taut_syntax::parse(
        r#"
import std.mem
@mem.no_heap
pure fn bad_embedded(x Int) Int {
    let heap_list = [x, x + 1]
    heap_list[0]
}
"#,
    )
    .unwrap();
    let bad_rep = taut_verify::check_program(&bad_embed);
    assert!(
        !bad_rep.ok && bad_rep.diagnostics.iter().any(|d| d.code == "E0701"),
        "expected E0701 @mem.no_heap violation, got {:?}",
        bad_rep.diagnostics
    );
}

#[test]
fn phase3_numerics_linalg_fft_training_vjp_interop_and_dp_allreduce() {
    let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let root_dir = manifest_dir.parent().unwrap().parent().unwrap();
    let src = r#"
import std.math.numerics
import std.math.linalg
import std.math.fft
import std.nn.train
import std.nn.interop
import std.core.types
import std.nn.safetensors
import std.nn.tensor

pure fn rmsnorm_scalar_loss(x List[Float], w List[Float], dy List[Float], rows types.Positive, k types.Positive, eps tensor.PosFloat) Float {
    let y = match train.rmsnorm_forward(x, w, rows, k, eps) {
        Ok(v) => v
        Err(_) => []
    }
    var s = 0.0
    var i = 0
    while i < len(y) {
        s = s + y[i] * dy[i]
        i += 1
    }
    s
}

pub fn main() Int {
    // =========================================================================
    // Stage 1: Dtype Promotion, Checked Shape & Precision-Explicit MatMul
    // =========================================================================
    let promo_ok = match numerics.promote_dtype(Float16D, BFloat16D) {
        Ok(d) => numerics.dtype_eq(d, Float32D)
        Err(_) => false
    }
    let promo_reject_ok = match numerics.promote_dtype(Int64D, UInt64D) {
        Ok(_) => false
        Err(_) => true
    }
    let numel_ok = match numerics.checked_numel([]) { Ok(v) => v == 1, Err(_) => false } &&
        match numerics.checked_numel([3, 0, 5]) { Ok(v) => v == 0, Err(_) => false } &&
        match numerics.checked_numel([-1, 4]) { Ok(_) => false, Err(_) => true }

    // 2^24 cancellation test: [2^24, 1, -2^24] · [1, 1, 1]
    // StrictFloat32 => 0.0, WideFloat64 => 1.0!
    let va List[Float32] = [16777216.0 as Float32, 1.0 as Float32, -16777216.0 as Float32]
    let vb List[Float32] = [1.0 as Float32, 1.0 as Float32, 1.0 as Float32]
    let m32 = match numerics.matmul_f32_contract(va, vb, 1, 3, 1, StrictFloat32) {
        Ok(v) => v[0] as Float
        Err(_) => -99.0
    }
    let m64 = match numerics.matmul_f32_contract(va, vb, 1, 3, 1, WideFloat64) {
        Ok(v) => v[0] as Float
        Err(_) => -99.0
    }
    let empty_mean_err = match numerics.reduce_mean_f64([]) {
        Ok(_) => false
        Err(_) => true
    }
    let s1_ok = promo_ok && promo_reject_ok && numel_ok &&
        numerics.approx_eq_tol(m32, 0.0, 0.000001, 0.0) &&
        numerics.approx_eq_tol(m64, 1.0, 0.000001, 0.0) &&
        numerics.reduce_sum_f64_kahan([]) == 0.0 && empty_mean_err

    // =========================================================================
    // Stage 2: ExecutionPlan/StageReceipt, LU & Cholesky Solve, FFT/DFT
    // =========================================================================
    let caps List[numerics.DeviceCap] = [
        numerics.DeviceCap { name = "metal0", supports_f64 = false, supports_f16 = true, supports_bf16 = true, max_mem_bytes = 1048576, is_gpu = true },
        numerics.DeviceCap { name = "cpu0", supports_f64 = true, supports_f16 = true, supports_bf16 = true, max_mem_bytes = 16777216, is_gpu = false },
    ]
    let graph List[numerics.OpRequirement] = [
        numerics.OpRequirement { node_id = 0, op_name = "proj_f32", required_dtype = Float32D, required_accum = StrictFloat32, workspace_bytes = 1024, tensor_bytes = 4096 },
        numerics.OpRequirement { node_id = 1, op_name = "totals_f64", required_dtype = Float32D, required_accum = WideFloat64, workspace_bytes = 2048, tensor_bytes = 8192 },
    ]
    let allow_pol = numerics.PlacementPolicy { keep_on_device = false, forbid_host_copy = false, pinned_device = "" }
    let forbid_pol = numerics.PlacementPolicy { keep_on_device = false, forbid_host_copy = true, pinned_device = "" }
    let plan_ok = match numerics.plan_graph(graph, caps, "metal0", allow_pol) {
        Ok(p) => len(p.stages) == 2 && p.stages[0].backend_name == "metal0" && p.stages[1].backend_name == "cpu0" && p.total_copied_bytes == 8192
        Err(_) => false
    }
    let forbid_ok = match numerics.plan_graph(graph, caps, "metal0", forbid_pol) {
        Ok(_) => false
        Err(_) => true
    }

    // LU solve: [2,1,-1; -3,-1,2; -2,1,2] x = [8,-11,-3] => x = [2, 3, -1]
    let lu_a List[Float] = [2.0, 1.0, -1.0, -3.0, -1.0, 2.0, -2.0, 1.0, 2.0]
    let lu_b List[Float] = [8.0, -11.0, -3.0]
    let lu_ok = match linalg.lu_solve(lu_a, lu_b, 3) {
        Ok(r) => numerics.approx_eq_tol(r.x[0], 2.0, 0.0000000001, 0.0000000001) &&
            numerics.approx_eq_tol(r.x[1], 3.0, 0.0000000001, 0.0000000001) &&
            numerics.approx_eq_tol(r.x[2], -1.0, 0.0000000001, 0.0000000001) &&
            r.scaled_residual < 0.000000000001
        Err(_) => false
    }
    let lu_sing_ok = match linalg.lu_solve([1.0, 2.0, 2.0, 4.0], [1.0, 2.0], 2) {
        Ok(_) => false
        Err(_) => true
    }
    // Cholesky solve on SPD matrix
    let spd_a List[Float] = [4.0, 12.0, -16.0, 12.0, 37.0, -43.0, -16.0, -43.0, 98.0]
    let spd_b List[Float] = [20.0, 62.0, -59.0]
    let chol_ok = match linalg.cholesky_solve(spd_a, spd_b, 3) {
        Ok(r) => r.scaled_residual < 0.000000000001
        Err(_) => false
    }
    let chol_neg_ok = match linalg.cholesky_solve([1.0, 2.0, 2.0, 1.0], [1.0, 1.0], 2) {
        Ok(_) => false
        Err(_) => true
    }

    // FFT radix-2 vs direct DFT reference + IFFT roundtrip + Parseval + odd-length DFT
    let sig List[fft.Complex] = [
        fft.c_new(1.0, 0.0), fft.c_new(2.0, -1.0), fft.c_new(-0.5, 0.5), fft.c_new(0.25, 1.0),
        fft.c_new(-1.5, 0.0), fft.c_new(0.75, -0.25), fft.c_new(0.0, 2.0), fft.c_new(1.25, -0.5),
    ]
    let dft8 = fft.dft_reference(sig, false)
    let fft8 = match fft.fft_radix2(sig, false) {
        Ok(v) => v
        Err(_) => []
    }
    let ifft8 = match fft.fft_radix2(fft8, true) {
        Ok(v) => v
        Err(_) => []
    }
    var fft_match = len(fft8) == 8 && len(ifft8) == 8
    var fi = 0
    while fi < 8 && fft_match {
        if !numerics.approx_eq_tol(fft8[fi].re, dft8[fi].re, 0.0000000001, 0.0000000001) ||
            !numerics.approx_eq_tol(fft8[fi].im, dft8[fi].im, 0.0000000001, 0.0000000001) ||
            !numerics.approx_eq_tol(ifft8[fi].re, sig[fi].re, 0.0000000001, 0.0000000001) ||
            !numerics.approx_eq_tol(ifft8[fi].im, sig[fi].im, 0.0000000001, 0.0000000001)
        {
            fft_match = false
        }
        fi += 1
    }
    let parseval_ok = numerics.approx_eq_tol(fft.fft_energy(sig), fft.fft_energy(fft8) / 8.0, 0.0000000001, 0.0000000001)
    let odd_sig List[fft.Complex] = [fft.c_new(1.0, 0.0), fft.c_new(-2.0, 1.0), fft.c_new(0.5, -0.5), fft.c_new(3.0, 0.0), fft.c_new(-1.0, 2.0)]
    let odd_rt = fft.dft_reference(fft.dft_reference(odd_sig, false), true)
    let odd_ok = numerics.approx_eq_tol(odd_rt[2].re, 0.5, 0.0000000001, 0.0000000001) &&
        numerics.approx_eq_tol(odd_rt[2].im, -0.5, 0.0000000001, 0.0000000001)
    let fft_nonpow2_err = match fft.fft_radix2(odd_sig, false) {
        Ok(_) => false
        Err(_) => true
    }
    let s2_ok = plan_ok && forbid_ok && lu_ok && lu_sing_ok && chol_ok && chol_neg_ok &&
        fft_match && parseval_ok && odd_ok && fft_nonpow2_err

    // =========================================================================
    // Stage 3: Custom RMSNorm VJP Finite-Diff Check (odd K=5), Mixed-Precision
    //          Overflow-Skip + Recomputation + Checkpoint, DLPack, SafeTensors, ONNX
    // =========================================================================
    let rx List[Float] = [0.002, -0.003, 0.005, -0.001, 0.004, -0.004, 0.002, -0.001, 0.003, -0.002]
    let rw List[Float] = [1.1, 0.9, 1.3, 0.8, 1.2]
    let rdy List[Float] = [0.5, -0.3, 0.7, -0.2, 0.4, -0.6, 0.1, 0.8, -0.5, 0.2]
    let reps tensor.PosFloat = 0.00001
    let rg = match train.rmsnorm_vjp(rx, rw, rdy, 2, 5, reps) {
        Ok(g) => g
        Err(_) => train.RmsNormGrad { dx = [], dw = [] }
    }
    var vjp_fd_ok = len(rg.dx) == 10 && len(rg.dw) == 5
    let fd_h = 0.000001
    var xi = 0
    while xi < 10 && vjp_fd_ok {
        var xp = rx
        var xm = rx
        xp[xi] = rx[xi] + fd_h
        xm[xi] = rx[xi] - fd_h
        let num_dx = (rmsnorm_scalar_loss(xp, rw, rdy, 2, 5, reps) - rmsnorm_scalar_loss(xm, rw, rdy, 2, 5, reps)) / (2.0 * fd_h)
        if !numerics.approx_eq_tol(rg.dx[xi], num_dx, 0.00001, 0.0001) {
            vjp_fd_ok = false
        }
        xi += 1
    }
    var wi = 0
    while wi < 5 && vjp_fd_ok {
        var wp = rw
        var wm = rw
        wp[wi] = rw[wi] + fd_h
        wm[wi] = rw[wi] - fd_h
        let num_dw = (rmsnorm_scalar_loss(rx, wp, rdy, 2, 5, reps) - rmsnorm_scalar_loss(rx, wm, rdy, 2, 5, reps)) / (2.0 * fd_h)
        if !numerics.approx_eq_tol(rg.dw[wi], num_dw, 0.00001, 0.0001) {
            vjp_fd_ok = false
        }
        wi += 1
    }
    let bad_ops List[train.OpRegistration] = [train.OpRegistration { name = "custom_no_grad", version = 1, has_vjp = false, supports_f32 = true, supports_f64 = false }]
    let vjp_reg_ok = match train.validate_training_ops([train.rmsnorm_op_spec()]) { Ok(c) => c == 1, Err(_) => false } &&
        match train.validate_training_ops(bad_ops) { Ok(_) => false, Err(_) => true }

    // Mixed-precision step + overflow skip + checkpoint save/restore
    let tgt List[Float] = [0.5, -0.5, 0.5, -0.5, 0.5, -0.5, 0.5, -0.5, 0.5, -0.5]
    var w_train = rw
    var adam_st = tensor.adamw_state_new(5)
    var scale = 1024.0
    var consumed types.NonNegative = 0
    var committed types.NonNegative = 0
    let rkey = train.rng_key_new(2026)
    let st1 = match train.rmsnorm_amp_train_step(rx, tgt, 2, 5, reps, w_train, adam_st, scale, consumed, committed, rkey, 0.8, 0.01, false) {
        Ok(rec) => !rec.skipped_overflow && rec.consumed_batches == 1 && rec.committed_steps == 1
        Err(_) => false
    }
    let w_before_ovf = w_train[0]
    let st2 = match train.rmsnorm_amp_train_step(rx, tgt, 2, 5, reps, w_train, adam_st, scale, consumed, committed, rkey, 0.8, 0.01, true) {
        Ok(rec) => rec.skipped_overflow && rec.consumed_batches == 2 && rec.committed_steps == 1 &&
            numerics.approx_eq_tol(rec.scale, 512.0, 0.001, 0.0) && numerics.approx_eq_tol(w_train[0], w_before_ovf, 0.0000000001, 0.0)
        Err(_) => false
    }
    let ckpt = train.checkpoint_save(committed, consumed, scale, 2026, w_train, adam_st)
    let ckpt_ok = match train.checkpoint_validate_restore(ckpt, 5) {
        Ok(c) => c.committed_steps == 1 && c.consumed_batches == 2
        Err(_) => false
    }

    // DLPack + SafeTensors + ONNX interop validation
    let valid_dl = interop.DLViewDesc {
        dtype = Float16D, device_type = 1, shape = [2, 4], strides = [4, 1],
        byte_offset = 0, buffer_bytes = 16, writable = true,
        producer_stream_id = 0, consumer_stream_id = 0, stream_synced = true, active_consumers = 2,
    }
    let bcast_dl = interop.DLViewDesc {
        dtype = Float16D, device_type = 1, shape = [2, 4], strides = [0, 1],
        byte_offset = 0, buffer_bytes = 16, writable = true,
        producer_stream_id = 0, consumer_stream_id = 0, stream_synced = true, active_consumers = 1,
    }
    let unsync_dl = interop.DLViewDesc {
        dtype = Float16D, device_type = 1, shape = [2, 4], strides = [4, 1],
        byte_offset = 0, buffer_bytes = 16, writable = false,
        producer_stream_id = 1, consumer_stream_id = 2, stream_synced = false, active_consumers = 1,
    }
    let (c_rem1, free1) = interop.dlpack_release_consumer(2)
    let (c_rem2, free2) = interop.dlpack_release_consumer(1)
    let dl_ok = match interop.dlpack_validate_zero_copy(valid_dl, true, false) { Ok(b) => b == 16, Err(_) => false } &&
        match interop.dlpack_validate_zero_copy(bcast_dl, true, false) { Ok(_) => false, Err(_) => true } &&
        match interop.dlpack_validate_zero_copy(unsync_dl, false, false) { Ok(_) => false, Err(_) => true } &&
        c_rem1 == 1 && !free1 && c_rem2 == 0 && free2

    let st_raw = safetensors.safetensors_encode_f16(["w"], [[2]], [[1.5 as Float16, -2.5 as Float16]])
    let st_ok = match safetensors.safetensors_parse(st_raw) {
        Ok(sf) => len(sf.entries) == 1 && sf.entries[0].dtype == "F16" && len(sf.entries[0].shape) == 1 && sf.entries[0].shape[0] == 2 &&
            match safetensors.safetensors_get_f16(sf, "w") {
                Ok(xs) => len(xs) == 2 && numerics.approx_eq_tol(xs[0] as Float, 1.5, 0.001, 0.0) && numerics.approx_eq_tol(xs[1] as Float, -2.5, 0.001, 0.0)
                Err(_) => false
            }
        Err(_) => false
    }
    let onnx_good List[interop.OnnxNodeDesc] = [
        interop.OnnxNodeDesc { node_id = 0, op_type = "MatMul", opset = 19, is_quantized = false, has_scale = false, has_zero_point = false },
        interop.OnnxNodeDesc { node_id = 1, op_type = "QuantizeLinear", opset = 19, is_quantized = true, has_scale = true, has_zero_point = true },
    ]
    let onnx_bad List[interop.OnnxNodeDesc] = [
        interop.OnnxNodeDesc { node_id = 0, op_type = "QuantizeLinear", opset = 19, is_quantized = true, has_scale = true, has_zero_point = false },
    ]
    let onnx_ok = match interop.onnx_validate_graph(onnx_good, 13, 21) { Ok(c) => c == 2, Err(_) => false } &&
        match interop.onnx_validate_graph(onnx_bad, 13, 21) { Ok(_) => false, Err(_) => true }
    let s3_ok = vjp_fd_ok && vjp_reg_ok && st1 && st2 && ckpt_ok && dl_ok && st_ok && onnx_ok

    // =========================================================================
    // Stage 4: Two-Rank Weighted AllReduce + Overflow Consensus + Failure Recovery
    // =========================================================================
    // Rank 0 processed 3 samples (avg grad [2.0, 4.0]), Rank 1 processed 1 sample (avg grad [6.0, 0.0])
    // Weighted global grad MUST equal [(3*2 + 1*6)/4, (3*4 + 1*0)/4] = [3.0, 3.0]!
    let dp_ok_ranks List[train.RankGrad] = [
        train.RankGrad { rank = 0, valid_samples = 3, grads = [2.0, 4.0], has_overflow = false, device_lost = false },
        train.RankGrad { rank = 1, valid_samples = 1, grads = [6.0, 0.0], has_overflow = false, device_lost = false },
    ]
    let dp_ovf_ranks List[train.RankGrad] = [
        train.RankGrad { rank = 0, valid_samples = 3, grads = [2.0, 4.0], has_overflow = false, device_lost = false },
        train.RankGrad { rank = 1, valid_samples = 1, grads = [6.0, 0.0], has_overflow = true, device_lost = false },
    ]
    let dp_fail_ranks List[train.RankGrad] = [
        train.RankGrad { rank = 0, valid_samples = 3, grads = [2.0, 4.0], has_overflow = false, device_lost = false },
        train.RankGrad { rank = 1, valid_samples = 1, grads = [6.0, 0.0], has_overflow = false, device_lost = true },
    ]
    let dp_sync_ok = match train.dp_allreduce_weighted(dp_ok_ranks) {
        Synced(g, total) => total == 4 && numerics.approx_eq_tol(g[0], 3.0, 0.0000000001, 0.0) && numerics.approx_eq_tol(g[1], 3.0, 0.0000000001, 0.0)
        _ => false
    }
    let dp_ovf_ok = match train.dp_allreduce_weighted(dp_ovf_ranks) {
        AllRanksSkipOverflow => true
        _ => false
    }
    let dp_fail_ok = match train.dp_allreduce_weighted(dp_fail_ranks) {
        GroupAbortRecover(r, _) => r == 1
        _ => false
    }
    let s4_ok = dp_sync_ok && dp_ovf_ok && dp_fail_ok

    var score = 0
    if s1_ok { score += 1000 }
    if s2_ok { score += 200 }
    if s3_ok { score += 30 }
    if s4_ok { score += 4 }
    score
}
"#;
    let pid = std::process::id();
    let entry = root_dir
        .join("target")
        .join(format!("test_phase3_{}.taut", pid));
    fs::write(&entry, src).expect("write phase3 test");
    let prog = taut_syntax::load_program_with_imports(&entry).expect("load phase3 test");
    let _ = fs::remove_file(&entry);
    let rep = taut_verify::check_program(&prog);
    assert!(rep.ok, "phase3 verify failed: {:?}", rep.diagnostics);

    // Expected: 1000 (Stage 1) + 200 (Stage 2) + 30 (Stage 3) + 4 (Stage 4) = 1234
    {
        let _guard = PERCEUS_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let jit = taut_codegen::JitProgram::compile(&prog)
            .unwrap_or_else(|e| panic!("JIT compile failed for phase3: {e}"));
        assert_eq!(jit.call_0("main").unwrap(), 1234);
    }

    let bin = std::env::temp_dir().join(format!("taut_phase3_{}", pid));
    let mut opts = BuildOptions {
        opt_level: "O2".into(),
        ..Default::default()
    };
    opts.apply_verified_mir(&rep.mir);
    let (_, run) = compile_and_run_for_test(&prog, &bin, &opts).expect("LLVM AOT phase3");
    let _ = fs::remove_file(&bin);
    assert!(run.status.success(), "AOT phase3 exited non-zero");
    let aot_out = String::from_utf8_lossy(&run.stdout);
    assert_eq!(
        aot_out.lines().next().unwrap_or("").trim(),
        "main() => 1234",
        "LLVM AOT phase3 output mismatch: {aot_out}"
    );
}

#[test]
fn step1_for_iterator_op_overload_and_mutable_closures() {
    let root_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    let src = r#"
import std.core.types
import std.core.ops
import std.core.iter
import std.collections.map
import std.collections.set
import std.collections.deque
import std.collections.ordered_map

pub record Vec2 {
    x Int
    y Int
}

impl ops.Add for Vec2 {
    pub pure fn add(self, other Vec2) Vec2 {
        Vec2 { x = self.x + other.x, y = self.y + other.y }
    }
}

impl ops.Sub for Vec2 {
    pub pure fn sub(self, other Vec2) Vec2 {
        Vec2 { x = self.x - other.x, y = self.y - other.y }
    }
}

impl ops.Mul for Vec2 {
    pub pure fn mul(self, other Vec2) Vec2 {
        Vec2 { x = self.x * other.x, y = self.y * other.y }
    }
}

impl ops.Div for Vec2 {
    pub pure fn div(self, other Vec2) Vec2 {
        let dx = if other.x == 0 { 1 } else { other.x }
        let dy = if other.y == 0 { 1 } else { other.y }
        Vec2 { x = self.x / dx, y = self.y / dy }
    }
}

impl ops.Neg for Vec2 {
    pub pure fn neg(self) Vec2 {
        Vec2 { x = -self.x, y = -self.y }
    }
}

pub record Grid {
    cells List[Int]
}

impl ops.Index for Grid {
    type Key = Int
    type Output = Int
    pub pure fn index(self, key Int) Int {
        if key >= 0 && key < len(self.cells) {
            self.cells[key]
        } else {
            -1
        }
    }
}

pub record StepIter {
    cur Int
    limit Int
    step Int
}

impl iter.Iterator for StepIter {
    type Item = Int
    pub pure fn next(inout self) Option[Int] {
        if self.cur >= self.limit {
            None
        } else {
            let v = self.cur
            self.cur += self.step
            Some(v)
        }
    }
}

pub fn main() Int {
    // 1. `for ... in` over Iterator protocol (List.iter, Map.iter tuple destructure,
    //    OrderedMap.iter, Set.iter, Deque.iter, and custom StepIter with break/continue)
    var s1 = 0
    let nums List[Int] = [10, 20, 30, 40]
    for x in nums.iter() {
        if x == 20 { continue }
        if x == 40 { break }
        s1 += x
    }
    // s1 == 10 + 30 == 40
    var m map.Map[Text, Int] = map.Map.new()
    m.set("a", 5)
    m.set("b", 7)
    var map_sum = 0
    for (k, v) in m.iter() {
        if len(k) == 1 {
            map_sum += v
        }
    }
    // map_sum == 12
    var om ordered_map.OrderedMap[Int, Int] = ordered_map.OrderedMap.new()
    om.set(3, 30)
    om.set(1, 10)
    om.set(2, 20)
    var om_weighted = 0
    var pos = 1
    for (k, v) in om.iter() {
        om_weighted += k * pos + v
        pos += 1
    }
    // sorted order: (1,10)*pos1=11, (2,20)*pos2=24, (3,30)*pos3=39 => 74
    var st set.Set[Int] = set.Set.new()
    st.insert(2)
    st.insert(4)
    st.insert(6)
    var set_sum = 0
    for v in st.iter() {
        set_sum += v
    }
    var dq deque.Deque[Int] = deque.Deque.new()
    dq.push_back(3)
    dq.push_back(5)
    var dq_sum = 0
    for v in dq.iter() {
        dq_sum += v
    }
    var custom_sum = 0
    for v in StepIter { cur = 1, limit = 10, step = 3 } {
        custom_sum += v
    }
    // 1 + 4 + 7 = 12
    let p1_ok = s1 == 40 && map_sum == 12 && om_weighted == 74 && set_sum == 12 && dq_sum == 8 && custom_sum == 12

    // 2. Operator overloading: +, -, *, /, unary -, and []
    let a = Vec2 { x = 10, y = 20 }
    let b = Vec2 { x = 2, y = 5 }
    let c = (a + b) - Vec2 { x = 4, y = 5 }
    // c = (8, 20)
    let d = (c * b) / Vec2 { x = 4, y = 10 }
    // d = (16/4, 100/10) = (4, 10)
    let e = -d
    // e = (-4, -10)
    let g = Grid { cells = [11, 22, 33] }
    let g_ok = g[0] == 11 && g[2] == 33 && g[9] == -1
    let p2_ok = e.x == -4 && e.y == -10 && g_ok

    // 3. Mutable closure capture (primitive `var`, RC `Text`, RC `List` with `inout` method, shared across closures)
    var count = 0
    var tag Text = "go"
    var acc List[Int] = []
    let inc = |delta Int| {
        count += delta
        tag = tag ++ "!"
        acc.push(count)
        count
    }
    let peek = || {
        count * 10 + len(tag) + len(acc)
    }
    let r1 = inc(3)
    let r2 = inc(4)
    count += 1
    let r3 = peek()
    // r1 == 3, r2 == 7, count == 8, tag == "go!!" (len 4), acc == [3, 7] (len 2)
    // r3 == 8*10 + 4 + 2 == 86
    let p3_ok = r1 == 3 && r2 == 7 && count == 8 && tag == "go!!" && len(acc) == 2 && acc[0] == 3 && acc[1] == 7 && r3 == 86

    var score = 0
    if p1_ok { score += 100 }
    if p2_ok { score += 20 }
    if p3_ok { score += 3 }
    score
}
"#;
    let pid = std::process::id();
    let entry = root_dir
        .join("target")
        .join(format!("test_step1_gp_{}.taut", pid));
    fs::write(&entry, src).expect("write step1 test");
    let prog = taut_syntax::load_program_with_imports(&entry).expect("load step1 test");
    let _ = fs::remove_file(&entry);
    let rep = taut_verify::check_program(&prog);
    assert!(rep.ok, "step1 verify failed: {:?}", rep.diagnostics);

    {
        let _guard = PERCEUS_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        taut_rt::perceus::reset_stats();
        let jit = taut_codegen::JitProgram::compile(&prog)
            .unwrap_or_else(|e| panic!("JIT compile failed for step1: {e}"));
        assert_eq!(jit.call_0("main").unwrap(), 123);
        let stats = taut_rt::perceus::snapshot_stats();
        assert_eq!(stats.live_objects, 0, "step1 JIT leaked Perceus objects: {:?}", stats);
    }

    let bin = std::env::temp_dir().join(format!("taut_step1_gp_{}", pid));
    let mut opts = BuildOptions {
        opt_level: "O2".into(),
        ..Default::default()
    };
    opts.apply_verified_mir(&rep.mir);
    let (_, run) = compile_and_run_for_test(&prog, &bin, &opts).expect("LLVM AOT step1");
    let _ = fs::remove_file(&bin);
    assert!(run.status.success(), "AOT step1 exited non-zero: {}", String::from_utf8_lossy(&run.stderr));
    let aot_out = String::from_utf8_lossy(&run.stdout);
    assert!(
        aot_out.contains("main() => 123") && aot_out.contains("live_objects=0"),
        "LLVM AOT step1 output mismatch: {aot_out}"
    );
}

#[test]
fn step2_os_fs_net_compress_timezone_e2e() {
    let root_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    let pid = std::process::id();
    let tmp_base = std::env::temp_dir().join(format!("taut_step2_{}", pid));
    let _ = fs::remove_dir_all(&tmp_base);
    let tmp_base_str = tmp_base.to_string_lossy().replace('\\', "/");

    let src = format!(
        r#"
import std.core.types
import std.os.fs
import std.os.io
import std.os.env
import std.os.process
import std.os.net
import std.time.time
import std.encoding.compress
import std.text.text

pub fn main() Int {{
    let base = "{tmp_base_str}"
    let sub = base ++ "/nested/dir"
    let mk_ok = fs.mkdir_all(sub)

    // 1. Streaming binary File open/write/seek/read/flush/close + stat + rename + read_dir
    let fpath = sub ++ "/bin.dat"
    var f_ok = false
    match fs.open(fpath, "c") {{
        Ok(f) => {{
            let payload = text_to_bytes("ABCDEFGH")
            let w1 = match f.write(payload) {{ Ok(n) => n, Err(_) => -1 }}
            let fl = f.flush()
            let s1 = match f.seek(2, fs.SEEK_START) {{ Ok(p) => p, Err(_) => -1 }}
            let chunk = f.read(4)
            let s2 = match f.seek(-2, fs.SEEK_END) {{ Ok(p) => p, Err(_) => -1 }}
            let tail = f.read(2)
            let cl = f.close()
            f_ok = w1 == 8 && fl && s1 == 2 && bytes_to_text(chunk) == "CDEF" && s2 == 6 && bytes_to_text(tail) == "GH" && cl
        }}
        Err(_) => {{ f_ok = false }}
    }}
    let st = fs.stat(fpath)
    let rpath = sub ++ "/bin_renamed.dat"
    let ren_ok = fs.rename(fpath, rpath)
    let entries = fs.read_dir(sub)
    let fs_ok = mk_ok && f_ok && st.exists && st.is_file && !st.is_dir && st.size == 8 && st.mtime_ms > 0 && ren_ok && len(entries) == 1 && entries[0] == "bin_renamed.dat"

    // 2. Env.set + Direct non-shell Process.spawn_capture (stdout & stderr separate!)
    let env_ok = env.Env.set("TAUT_STEP2_KEY", "hello_env") && match env.Env.get("TAUT_STEP2_KEY") {{
        Some(v) => v == "hello_env"
        None => false
    }}
    let cmd = process.Process.spawn_capture("/bin/echo", ["alpha;not_shell", "beta"])
    let proc_ok = env_ok && cmd.is_ok() && cmd.stdout == "alpha;not_shell beta\n" && cmd.stderr == ""

    // 3. UDP loopback + DNS lookup + Unix Domain Socket loopback
    var udp_ok = false
    match net.udp_bind("127.0.0.1:0") {{
        Ok(srv) => {{
            let port = srv.local_port()
            match net.udp_bind("127.0.0.1:0") {{
                Ok(cli) => {{
                    let sent = cli.send_to(text_to_bytes("ping-udp"), "127.0.0.1:" ++ text.int_to_text(port))
                    let (recv_b, peer) = srv.recv_from(64)
                    udp_ok = sent == 8 && bytes_to_text(recv_b) == "ping-udp" && len(peer) > 0
                    cli.close()
                }}
                Err(_) => {{}}
            }}
            srv.close()
        }}
        Err(_) => {{}}
    }}
    let dns = net.dns_lookup("localhost")
    let dns_ok = len(dns) >= 1

    var unix_ok = false
    let sock_path = base ++ "/ipc.sock"
    match net.unix_listen(sock_path) {{
        Ok(ul) => {{
            match net.unix_connect(sock_path) {{
                Ok(uc) => {{
                    match ul.accept() {{
                        Ok(us) => {{
                            let wn = uc.write(text_to_bytes("unix-hi"))
                            let rb = us.read(32)
                            unix_ok = wn == 7 && bytes_to_text(rb) == "unix-hi"
                            us.close()
                        }}
                        Err(_) => {{}}
                    }}
                    uc.close()
                }}
                Err(_) => {{}}
            }}
            ul.close()
        }}
        Err(_) => {{}}
    }}
    let net_ok = udp_ok && dns_ok && unix_ok

    // 4. TimeZone (IANA + US DST winter vs summer) & ZonedDateTime RFC3339
    let wall_ok = time.now_unix_secs() > 1700000000
    let tz_ny = match time.TimeZone.from_iana("America/New_York") {{
        Ok(tz) => tz
        Err(_) => time.TimeZone.utc()
    }}
    let tz_sh = match time.TimeZone.from_iana("Asia/Shanghai") {{
        Ok(tz) => tz
        Err(_) => time.TimeZone.utc()
    }}
    // 2025-01-15T12:00:00Z (winter -> EST -05:00) vs 2025-07-15T12:00:00Z (summer -> EDT -04:00)
    let winter_ts = time.datetime_to_unix_secs(time.DateTime {{ year = 2025, month = 1, day = 15, hour = 12, minute = 0, second = 0 }})
    let summer_ts = time.datetime_to_unix_secs(time.DateTime {{ year = 2025, month = 7, day = 15, hour = 12, minute = 0, second = 0 }})
    let z_win = time.ZonedDateTime.from_unix_secs(winter_ts, tz_ny)
    let z_sum = time.ZonedDateTime.from_unix_secs(summer_ts, tz_ny)
    let z_sh = z_sum.in_zone(tz_sh)
    let parsed_ok = match time.ZonedDateTime.parse_rfc3339_zoned("2025-07-15T20:00:00+08:00") {{
        Ok(zp) => zp.to_unix_secs() == summer_ts
        Err(_) => false
    }}
    let tz_ok = wall_ok && z_win.to_rfc3339() == "2025-01-15T07:00:00-05:00" &&
        z_sum.to_rfc3339() == "2025-07-15T08:00:00-04:00" &&
        z_sh.to_rfc3339() == "2025-07-15T20:00:00+08:00" &&
        parsed_ok

    // 5. Pure Taut GZIP & Zlib compression + real OS `/usr/bin/gzip` roundtrip interop!
    let msg = "Taut verified compression: repeat repeat repeat repeat repeat 0123456789 0123456789!"
    let raw = text_to_bytes(msg)
    let gz = compress.gzip_compress(raw)
    let gz_smaller = bytes_len(gz) < bytes_len(raw)
    let gz_rt = match compress.gzip_decompress(gz) {{
        Ok(b) => bytes_to_text(b) == msg
        Err(_) => false
    }}
    let zl = compress.zlib_compress(raw)
    let zl_rt = match compress.zlib_decompress(zl) {{
        Ok(b) => bytes_to_text(b) == msg
        Err(_) => false
    }}
    // Write Taut `.gz` -> decompress with real system `gzip -dc`
    let gz_path = sub ++ "/taut_out.gz"
    let _ = fs.write_bytes(gz_path, gz)
    let sys_gunzip = process.Process.spawn_capture("/usr/bin/gzip", ["-dc", gz_path])
    let interop_out_ok = sys_gunzip.is_ok() && sys_gunzip.stdout == msg
    // Compress a text file with real system `gzip -k -f` -> decompress with Taut `gzip_decompress`!
    let sys_plain = sub ++ "/sys_in.txt"
    let _ = fs.write(sys_plain, msg ++ msg ++ msg)
    let sys_gzip = process.Process.spawn_capture("/usr/bin/gzip", ["-k", "-f", sys_plain])
    let interop_in_ok = sys_gzip.is_ok() && match fs.read_bytes(sys_plain ++ ".gz") {{
        Ok(sys_gz_bytes) => match compress.gzip_decompress(sys_gz_bytes) {{
            Ok(dec) => bytes_to_text(dec) == (msg ++ msg ++ msg)
            Err(_) => false
        }}
        Err(_) => false
    }}
    let comp_ok = gz_smaller && gz_rt && zl_rt && interop_out_ok && interop_in_ok

    let clean_ok = fs.remove_dir_all(base) && !fs.exists(base)

    var score = 0
    if fs_ok && clean_ok {{ score += 10000 }}
    if proc_ok {{ score += 2000 }}
    if net_ok {{ score += 300 }}
    if tz_ok {{ score += 40 }}
    if comp_ok {{ score += 5 }}
    io.println("SCORE=" ++ text.int_to_text(score))
    if score == 12345 {{ 0 }} else {{ score }}
}}
"#,
        tmp_base_str = tmp_base_str
    );

    let entry = root_dir
        .join("target")
        .join(format!("test_step2_os_{}.taut", pid));
    fs::write(&entry, &src).expect("write step2 test");
    let prog = taut_syntax::load_program_with_imports(&entry).expect("load step2 test");
    let _ = fs::remove_file(&entry);
    let rep = taut_verify::check_program(&prog);
    assert!(rep.ok, "step2 verify failed: {:?}", rep.diagnostics);

    {
        let _guard = PERCEUS_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        taut_rt::perceus::reset_stats();
        let jit = taut_codegen::JitProgram::compile(&prog)
            .unwrap_or_else(|e| panic!("JIT compile failed for step2: {e}"));
        assert_eq!(jit.call_0("main").unwrap(), 0);
        let stats = taut_rt::perceus::snapshot_stats();
        assert_eq!(stats.live_objects, 0, "step2 JIT leaked Perceus objects: {:?}", stats);
    }

    let bin = std::env::temp_dir().join(format!("taut_step2_os_{}", pid));
    let mut opts = BuildOptions {
        opt_level: "O2".into(),
        ..Default::default()
    };
    opts.apply_verified_mir(&rep.mir);
    let (_, run) = compile_and_run_for_test(&prog, &bin, &opts).expect("LLVM AOT step2");
    let _ = fs::remove_file(&bin);
    let _ = fs::remove_dir_all(&tmp_base);
    let aot_out = String::from_utf8_lossy(&run.stdout);
    assert!(
        run.status.success() && aot_out.contains("SCORE=12345"),
        "AOT step2 mismatch: status={:?} stdout={} stderr={}",
        run.status,
        aot_out,
        String::from_utf8_lossy(&run.stderr)
    );
}

#[test]
fn step3_runtime_panic_and_assert_stack_backtrace() {
    let src = r#"
pub fn leaf(tag Text) Int {
    let msg = "boom:" ++ tag
    panic(msg)
    0
}

pub fn middle(n Int) Int {
    let tmp List[Int] = [1, 2, n]
    leaf(if len(tmp) == 3 { "depth3" } else { "other" })
}

pub fn main() Int {
    middle(42)
}
"#;
    let prog = taut_syntax::parse(src).expect("parse step3 panic");
    let rep = taut_verify::check_program(&prog);
    assert!(rep.ok, "step3 verify failed: {:?}", rep.diagnostics);

    // 1. Cranelift JIT unwinds cleanly with full stack backtrace & ZERO leaked Perceus objects!
    {
        let _guard = PERCEUS_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        taut_rt::perceus::reset_stats();
        let jit = taut_codegen::JitProgram::compile(&prog).expect("JIT compile step3");
        let err = jit.call_0("main").expect_err("panic must return Err in JIT");
        assert!(
            err.contains("TAUT PANIC: boom:depth3")
                && err.contains("stack backtrace:")
                && err.contains("leaf")
                && err.contains("middle")
                && err.contains("main"),
            "JIT panic backtrace missing expected frames: {err}"
        );
        let stats = taut_rt::perceus::snapshot_stats();
        assert_eq!(stats.live_objects, 0, "JIT panic leaked Perceus objects: {:?}", stats);
    }

    // 2. LLVM AOT -O2 prints full Taut stack backtrace to stderr and exits 101!
    let pid = std::process::id();
    let bin = std::env::temp_dir().join(format!("taut_step3_panic_{}", pid));
    let opts = BuildOptions {
        opt_level: "O2".into(),
        ..Default::default()
    };
    let (_, run) = compile_and_run_for_test(&prog, &bin, &opts).expect("AOT step3 panic");
    let _ = fs::remove_file(&bin);
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert_eq!(run.status.code(), Some(101), "expected exit 101, stderr={stderr}");
    assert!(
        stderr.contains("TAUT PANIC: boom:depth3")
            && stderr.contains("stack backtrace:")
            && stderr.contains("leaf")
            && stderr.contains("middle")
            && stderr.contains("main"),
        "AOT panic backtrace missing expected frames: {stderr}"
    );
}

#[test]
fn step4_cfg_async_await_in_control_flow() {
    let src = r#"
pub async fn async_double(x Int) Int {
    let y = await yield_val(x)
    y * 2
}

pub async fn async_while_and_rc(n Int, prefix Text) Text {
    var acc Text = prefix
    var i = 0
    while i < n {
        i += 1
        if i == 2 {
            continue
        }
        let v = await async_double(i)
        if v >= 8 {
            break
        }
        acc = acc ++ "!"
    }
    acc
}

pub async fn async_if_match_and_expr(opt Option[Int], flag Bool) Int {
    // 1. `await` inside `if`/`else` expression
    let branch_v = if flag {
        await async_double(10)
    } else {
        await async_double(3)
    }
    // 2. `await` inside `match` arm + early return
    let match_v = match opt {
        Some(k) => {
            let dk = await async_double(k)
            if dk < 0 {
                return -99
            }
            dk + 1
        }
        None => await yield_val(5)
    }
    // 3. Multiple `await`s inside one expression
    let expr_v = (await async_double(2)) + (await async_double(3))
    // 4. `await` inside `for` loop
    var fsum = 0
    let xs List[Int] = [1, 2, 3]
    for item in xs {
        fsum += await async_double(item)
    }
    branch_v + match_v + expr_v + fsum
}

pub fn main() Int {
    // n=5: i=1 (v=2, "!"), i=2 (continue), i=3 (v=6, "!"), i=4 (v=8, break) => "go!!" (len 4)
    let s = block_on(async_while_and_rc(5, "go"))
    // branch_v = 20, match_v = 15 (k=7 -> 14+1), expr_v = 4+6=10, fsum = 2+4+6=12 => 57
    let v1 = block_on(async_if_match_and_expr(Some(7), true))
    // early return path: k=-1 -> dk=-2 < 0 => -99
    let v2 = block_on(async_if_match_and_expr(Some(-1), false))
    // None path: branch_v=6, match_v=5, expr_v=10, fsum=12 => 33
    let v3 = block_on(async_if_match_and_expr(None, false))
    if s == "go!!" && v1 == 57 && v2 == -99 && v3 == 33 {
        420
    } else {
        -1
    }
}
"#;
    let prog = taut_syntax::parse(src).expect("parse step4 async cfg");
    let rep = taut_verify::check_program(&prog);
    assert!(rep.ok, "step4 verify failed: {:?}", rep.diagnostics);

    {
        let _guard = PERCEUS_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        taut_rt::perceus::reset_stats();
        let jit = taut_codegen::JitProgram::compile(&prog).expect("JIT compile step4");
        assert_eq!(jit.call_0("main").unwrap(), 420);
        let stats = taut_rt::perceus::snapshot_stats();
        assert_eq!(stats.live_objects, 0, "step4 JIT leaked Perceus objects: {:?}", stats);
        assert!(stats.async_suspends > 0, "expected async suspensions: {:?}", stats);
    }

    let pid = std::process::id();
    let bin = std::env::temp_dir().join(format!("taut_step4_async_{}", pid));
    let mut opts = BuildOptions {
        opt_level: "O2".into(),
        ..Default::default()
    };
    opts.apply_verified_mir(&rep.mir);
    let (_, run) = compile_and_run_for_test(&prog, &bin, &opts).expect("AOT step4");
    let _ = fs::remove_file(&bin);
    let aot_out = String::from_utf8_lossy(&run.stdout);
    assert!(
        run.status.success() && aot_out.contains("main() => 420") && aot_out.contains("live_objects=0"),
        "AOT step4 mismatch: status={:?} stdout={} stderr={}",
        run.status,
        aot_out,
        String::from_utf8_lossy(&run.stderr)
    );
}

#[test]
fn step5_drop_raii_and_weak_cycle_breaking() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let root = manifest_dir.parent().unwrap().parent().unwrap();
    let src = r#"
import std.core.ops

record Resource {
    id Int,
    log AtomicInt,
}

impl ops.Drop for Resource {
    pub fn drop(inout self) {
        let _ = atomic_fetch_add(self.log, self.id, 0)
    }
}

record Guard[T] {
    val T,
    log AtomicInt,
}

impl[T] ops.Drop for Guard[T] {
    pub fn drop(inout self) {
        let _ = atomic_fetch_add(self.log, 1000, 0)
    }
}

enum Handle {
    Open(Int, AtomicInt),
    Closed(AtomicInt),
}

impl ops.Drop for Handle {
    pub fn drop(inout self) {
        match self {
            Open(code, log) => {
                let _ = atomic_fetch_add(log, code, 0)
            }
            Closed(log) => {
                let _ = atomic_fetch_add(log, 1, 0)
            }
        }
    }
}

record Node {
    id Int,
    dropped AtomicInt,
    children Mutex[List[Node]],
    parent Mutex[Option[Weak[Node]]],
}

impl ops.Drop for Node {
    pub fn drop(inout self) {
        let _ = atomic_fetch_add(self.dropped, self.id, 0)
    }
}

fn early_return_resource(log AtomicInt, trigger Bool) Int {
    let r = Resource { id = 7, log = log }
    if trigger {
        return r.id
    }
    0
}

fn run_cycle_test(dropped AtomicInt) Int {
    let root = Node {
        id = 100,
        dropped = dropped,
        children = mutex_new([]),
        parent = mutex_new(None),
    }
    let child = Node {
        id = 200,
        dropped = dropped,
        children = mutex_new([]),
        parent = mutex_new(Some(weak_new(root))),
    }
    let _ = mutex_lock(root.children)
    let _ = mutex_set(root.children, [child])
    let _ = mutex_unlock(root.children)

    // Verify child can upgrade Weak[Node] -> Some(root) while root is alive
    let _ = mutex_lock(root.children)
    let kids = mutex_get(root.children)
    let _ = mutex_unlock(root.children)
    var seen_parent = 0
    if len(kids) == 1 {
        let c0 = kids[0]
        let _ = mutex_lock(c0.parent)
        let opt_w = mutex_get(c0.parent)
        let _ = mutex_unlock(c0.parent)
        match opt_w {
            Some(w) => {
                if w.is_alive() {
                    match w.upgrade() {
                        Some(p) => { seen_parent = p.id }
                        None => {}
                    }
                }
            }
            None => {}
        }
    }
    seen_parent
}

pub fn main() Int {
    let log = atomic_new(0)
    // 1. Scope exit + variable reassignment: 10 + 20 = 30
    {
        var r = Resource { id = 10, log = log }
        r = Resource { id = 20, log = log }
    }
    let after_basic = atomic_load(log, 0)
    if after_basic != 30 { return -1 }

    // 2. Early return drops local Resource: +7 => 37
    let rv = early_return_resource(log, true)
    if rv != 7 || atomic_load(log, 0) != 37 { return -2 }

    // 3. Nested containers List[Resource] + Option[Resource]: +3 + 4 + 5 = 49
    {
        let xs List[Resource] = [
            Resource { id = 3, log = log },
            Resource { id = 4, log = log },
        ]
        let opt Option[Resource] = Some(Resource { id = 5, log = log })
        if len(xs) != 2 || opt.is_none() { return -3 }
    }
    if atomic_load(log, 0) != 49 { return -4 }

    // 4. Generic `impl[T] Drop for Guard[T]` (Int and Text instantiations): +2000 => 2049
    {
        let g1 Guard[Int] = Guard { val = 42, log = log }
        let g2 Guard[Text] = Guard { val = "hi", log = log }
        if g1.val != 42 || len(g2.val) != 2 { return -5 }
    }
    if atomic_load(log, 0) != 2049 { return -6 }

    // 5. Enum `impl Drop for Handle`: +50 + 1 = 2100
    {
        let h1 = Handle.Open(50, log)
        let h2 = Handle.Closed(log)
        match h1 { Open(_, _) => {} Closed(_) => { return -7 } }
        match h2 { Closed(_) => {} Open(_, _) => { return -8 } }
    }
    if atomic_load(log, 0) != 2100 { return -9 }

    // 6. Weak[Resource] liveness & upgrade before/after strong drop
    var saved Option[Weak[Resource]] = None
    {
        let target = Resource { id = 9, log = log }
        let w = weak_new(target)
        if !w.is_alive() { return -10 }
        match w.upgrade() {
            Some(u) => { if u.id != 9 { return -11 } }
            None => { return -12 }
        }
        saved = Some(w)
    }
    // `target` dropped (+9 => 2109), weak reference must now be dead
    if atomic_load(log, 0) != 2109 { return -13 }
    match saved {
        Some(w) => {
            if w.is_alive() { return -14 }
            match w.upgrade() {
                Some(_) => { return -15 }
                None => {}
            }
        }
        None => { return -16 }
    }

    // 7. Parent <-> Child graph with Weak[Node] breaks reference cycle & invokes Drop on both
    let node_drops = atomic_new(0)
    let seen = run_cycle_test(node_drops)
    if seen != 100 { return -17 }
    if atomic_load(node_drops, 0) != 300 { return -18 }

    555
}
"#;
    let tmp_file = root.join(format!("test_step5_drop_weak_{}.taut", std::process::id()));
    fs::write(&tmp_file, src).expect("write step5 source");
    let prog = taut_syntax::load_program_with_imports(&tmp_file)
        .expect("parse+load step5 drop/weak");
    let _ = fs::remove_file(&tmp_file);
    let rep = taut_verify::check_program(&prog);
    assert!(rep.ok, "step5 verify failed: {:?}", rep.diagnostics);

    {
        let _guard = PERCEUS_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        taut_rt::perceus::reset_stats();
        let jit = taut_codegen::JitProgram::compile(&prog).expect("JIT compile step5");
        let jit_res = jit.call_0("main").expect("JIT call main step5");
        assert_eq!(jit_res, 555, "step5 JIT result mismatch");
        let stats = taut_rt::perceus::snapshot_stats();
        assert_eq!(stats.live_objects, 0, "step5 JIT leaked Perceus objects: {:?}", stats);
    }

    let pid = std::process::id();
    let bin = std::env::temp_dir().join(format!("taut_step5_drop_weak_{}", pid));
    let mut opts = BuildOptions {
        opt_level: "O2".into(),
        ..Default::default()
    };
    opts.apply_verified_mir(&rep.mir);
    let (_, run) = compile_and_run_for_test(&prog, &bin, &opts).expect("AOT step5");
    let _ = fs::remove_file(&bin);
    let aot_out = String::from_utf8_lossy(&run.stdout);
    assert!(
        run.status.success() && aot_out.contains("main() => 555") && aot_out.contains("live_objects=0"),
        "AOT step5 mismatch: status={:?} stdout={} stderr={}",
        run.status,
        aot_out,
        String::from_utf8_lossy(&run.stderr)
    );
}

#[test]
fn step6_c_abi_byval_structs_and_callbacks() {
    // Part A: Real libc `qsort` with Taut callback `c_fn_ptr(cmp_i32)` on BOTH Cranelift JIT AND LLVM AOT -O2!
    let qsort_src = r#"
extern "C" fn qsort(base MutPtr[CVoid], nmemb UInt64, size UInt64, compar Ptr[CVoid])

fn cmp_i32(a Ptr[Int32], b Ptr[Int32]) Int32 {
    let va = unsafe { ptr_read(a) }
    let vb = unsafe { ptr_read(b) }
    if va < vb { return -1 as Int32 }
    if va > vb { return 1 as Int32 }
    0 as Int32
}

pub fn main() Int {
    var arr [Int32; 5] = [42 as Int32, -7 as Int32, 19 as Int32, 3 as Int32, 100 as Int32]
    unsafe {
        qsort(mut_ptr_of(arr), 5 as UInt64, 4 as UInt64, c_fn_ptr(cmp_i32))
    }
    if arr[0] == (-7 as Int32) && arr[1] == (3 as Int32) && arr[2] == (19 as Int32) && arr[3] == (42 as Int32) && arr[4] == (100 as Int32) {
        777
    } else {
        -1
    }
}
"#;
    let qprog = taut_syntax::parse(qsort_src).expect("parse step6 qsort");
    let qrep = taut_verify::check_program(&qprog);
    assert!(qrep.ok, "step6 qsort verify failed: {:?}", qrep.diagnostics);

    {
        let _guard = PERCEUS_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        taut_rt::perceus::reset_stats();
        let jit = taut_codegen::JitProgram::compile(&qprog).expect("JIT compile step6 qsort");
        assert_eq!(jit.call_0("main").unwrap(), 777);
        let stats = taut_rt::perceus::snapshot_stats();
        assert_eq!(stats.live_objects, 0, "step6 JIT qsort leaked objects: {:?}", stats);
    }

    let pid = std::process::id();
    let qbin = std::env::temp_dir().join(format!("taut_step6_qsort_{}", pid));
    let mut qopts = BuildOptions {
        opt_level: "O2".into(),
        ..Default::default()
    };
    qopts.apply_verified_mir(&qrep.mir);
    let (_, qrun) = compile_and_run_for_test(&qprog, &qbin, &qopts).expect("AOT step6 qsort");
    let _ = fs::remove_file(&qbin);
    let qout = String::from_utf8_lossy(&qrun.stdout);
    assert!(
        qrun.status.success() && qout.contains("main() => 777") && qout.contains("live_objects=0"),
        "AOT step6 qsort mismatch: status={:?} stdout={} stderr={}",
        qrun.status,
        qout,
        String::from_utf8_lossy(&qrun.stderr)
    );

    // Part B: Full C ABI by-value @ffi.repr(C) structs (8B int, 16B HFA, 16B int, 16B mixed, 32B sret/byval),
    // C->Taut callbacks taking/returning by-value structs, and @ffi.export by-value structs!
    let c_helper = r#"
#include <stdint.h>

typedef struct { int32_t x; int32_t y; } Vec2;
typedef struct { double x; double y; } Point2D;
typedef struct { int64_t a; int64_t b; } Pair64;
typedef struct { int32_t tag; double val; } Mixed;
typedef struct { int64_t a; int64_t b; int64_t c; int64_t d; } Big4;

extern Vec2 taut_export_vec2(Vec2 v);
extern Big4 taut_export_big4(Big4 b);

Vec2 c_add_vec2(Vec2 a, Vec2 b) {
    Vec2 r = { a.x + b.x, a.y + b.y };
    return r;
}

Point2D c_scale_point(Point2D p, double s) {
    Point2D r = { p.x * s, p.y * s };
    return r;
}

Pair64 c_swap_pair(Pair64 p) {
    Pair64 r = { p.b, p.a };
    return r;
}

Mixed c_bump_mixed(Mixed m, int32_t d) {
    Mixed r = { m.tag + d, m.val + (double)d };
    return r;
}

Big4 c_add_big4(Big4 a, Big4 b) {
    Big4 r = { a.a + b.a, a.b + b.b, a.c + b.c, a.d + b.d };
    return r;
}

int32_t c_apply_i32(int32_t x, int32_t (*cb)(int32_t)) {
    return cb(x) + cb(x + 1);
}

Vec2 c_map_vec2(Vec2 v, Vec2 (*cb)(Vec2)) {
    return cb(v);
}

Big4 c_map_big4(Big4 b, Big4 (*cb)(Big4)) {
    return cb(b);
}

int64_t c_call_taut_exports(void) {
    Vec2 v = { 10, 20 };
    Vec2 vr = taut_export_vec2(v);
    Big4 b = { 1, 2, 3, 4 };
    Big4 br = taut_export_big4(b);
    return (int64_t)vr.x + (int64_t)vr.y + br.a + br.b + br.c + br.d;
}
"#;
    let c_path = std::env::temp_dir().join(format!("taut_step6_cabi_{}.c", pid));
    fs::write(&c_path, c_helper).expect("write step6 C helper");

    let abi_src = r#"
import std.ffi
@ffi.repr(C)
record Vec2 { x Int32, y Int32 }

@ffi.repr(C)
record Point2D { x Float64, y Float64 }

@ffi.repr(C)
record Pair64 { a Int64, b Int64 }

@ffi.repr(C)
record Mixed { tag Int32, val Float64 }

@ffi.repr(C)
record Big4 { a Int64, b Int64, c Int64, d Int64 }

extern "C" fn c_add_vec2(a Vec2, b Vec2) Vec2
extern "C" fn c_scale_point(p Point2D, s Float64) Point2D
extern "C" fn c_swap_pair(p Pair64) Pair64
extern "C" fn c_bump_mixed(m Mixed, d Int32) Mixed
extern "C" fn c_add_big4(a Big4, b Big4) Big4
extern "C" fn c_apply_i32(x Int32, cb Ptr[CVoid]) Int32
extern "C" fn c_map_vec2(v Vec2, cb Ptr[CVoid]) Vec2
extern "C" fn c_map_big4(b Big4, cb Ptr[CVoid]) Big4
extern "C" fn c_call_taut_exports() Int64

fn cb_triple(x Int32) Int32 {
    x * (3 as Int32)
}

fn cb_flip_vec2(v Vec2) Vec2 {
    Vec2 { x = v.y * (2 as Int32), y = v.x + (5 as Int32) }
}

fn cb_inc_big4(b Big4) Big4 {
    Big4 { a = b.a + 10, b = b.b + 20, c = b.c + 30, d = b.d + 40 }
}

@ffi.export("taut_export_vec2")
pub fn exp_vec2(v Vec2) Vec2 {
    Vec2 { x = v.x + (1 as Int32), y = v.y + (2 as Int32) }
}

@ffi.export("taut_export_big4")
pub fn exp_big4(b Big4) Big4 {
    Big4 { a = b.a * 10, b = b.b * 10, c = b.c * 10, d = b.d * 10 }
}

pub fn main() Int {
    let v = unsafe { c_add_vec2(Vec2 { x = 3 as Int32, y = 4 as Int32 }, Vec2 { x = 10 as Int32, y = 20 as Int32 }) }
    if v.x != (13 as Int32) || v.y != (24 as Int32) { return -1 }

    let pt = unsafe { c_scale_point(Point2D { x = 1.5, y = -2.25 }, 4.0) }
    if pt.x != 6.0 || pt.y != -9.0 { return -2 }

    let pr = unsafe { c_swap_pair(Pair64 { a = 111, b = 222 }) }
    if pr.a != 222 || pr.b != 111 { return -3 }

    let mx = unsafe { c_bump_mixed(Mixed { tag = 7 as Int32, val = 2.5 }, 3 as Int32) }
    if mx.tag != (10 as Int32) || mx.val != 5.5 { return -4 }

    let bg = unsafe {
        c_add_big4(
            Big4 { a = 1, b = 2, c = 3, d = 4 },
            Big4 { a = 10, b = 20, c = 30, d = 40 },
        )
    }
    if bg.a != 11 || bg.b != 22 || bg.c != 33 || bg.d != 44 { return -5 }

    // Callbacks: scalar, 8B by-value struct, 32B sret/byval struct
    let r_cb = unsafe { c_apply_i32(4 as Int32, c_fn_ptr(cb_triple)) }
    // 4*3 + 5*3 = 27
    if r_cb != (27 as Int32) { return -6 }

    let v_cb = unsafe { c_map_vec2(Vec2 { x = 7 as Int32, y = 9 as Int32 }, c_fn_ptr(cb_flip_vec2)) }
    if v_cb.x != (18 as Int32) || v_cb.y != (12 as Int32) { return -7 }

    let b_cb = unsafe { c_map_big4(Big4 { a = 1, b = 2, c = 3, d = 4 }, c_fn_ptr(cb_inc_big4)) }
    if b_cb.a != 11 || b_cb.b != 22 || b_cb.c != 33 || b_cb.d != 44 { return -8 }

    // C calling @ffi.export Taut functions with by-value Vec2 & Big4:
    // (11 + 22) + (10 + 20 + 30 + 40) = 133
    let exp_sum = unsafe { c_call_taut_exports() }
    if exp_sum != 133 { return -9 }

    666
}
"#;
    let aprog = taut_syntax::parse(abi_src).expect("parse step6 c abi");
    let arep = taut_verify::check_program(&aprog);
    assert!(arep.ok, "step6 c abi verify failed: {:?}", arep.diagnostics);

    let abin = std::env::temp_dir().join(format!("taut_step6_cabi_{}", pid));
    let mut aopts = BuildOptions {
        opt_level: "O2".into(),
        extra_c_sources: vec![c_path.clone()],
        ..Default::default()
    };
    aopts.apply_verified_mir(&arep.mir);
    let (_, arun) = compile_and_run_for_test(&aprog, &abin, &aopts).expect("AOT step6 c abi");
    let _ = fs::remove_file(&abin);
    let _ = fs::remove_file(&c_path);
    let aout = String::from_utf8_lossy(&arun.stdout);
    assert!(
        arun.status.success() && aout.contains("main() => 666") && aout.contains("live_objects=0"),
        "AOT step6 c abi mismatch: status={:?} stdout={} stderr={}",
        arun.status,
        aout,
        String::from_utf8_lossy(&arun.stderr)
    );
}

#[test]
fn step7_incremental_package_build_cache() {
    let pid = std::process::id();
    let ws = std::env::temp_dir().join(format!("taut_step7_inc_ws_{}", pid));
    let _ = fs::remove_dir_all(&ws);
    let math_dir = ws.join("pkg_math");
    let app_dir = ws.join("app_main");
    let cache_dir = ws.join("cache");
    fs::create_dir_all(&math_dir).unwrap();
    fs::create_dir_all(&app_dir).unwrap();

    fs::write(
        math_dir.join("taut.toml"),
        "[package]\nname = \"pkg_math\"\nversion = \"0.1.0\"\n",
    )
    .unwrap();
    fs::write(
        math_dir.join("math.taut"),
        "pub pure fn triple_plus(x Int) Int {\n    x * 3 + 12\n}\n",
    )
    .unwrap();

    fs::write(
        app_dir.join("taut.toml"),
        "[package]\nname = \"app_main\"\nversion = \"0.1.0\"\n\n[dependencies.pkg_math]\npath = \"../pkg_math\"\n",
    )
    .unwrap();
    fs::write(
        app_dir.join("main.taut"),
        "import pkg_math\n\npub fn main() Int {\n    pkg_math.triple_plus(10)\n}\n",
    )
    .unwrap();

    let bin = ws.join("app_bin");
    let cache_disabled = std::env::var("TAUT_NO_CACHE").is_ok_and(|v| v == "1")
        || std::env::var("TAUT_NO_DISK_CACHE").is_ok_and(|v| v == "1");

    // Helper to load, verify, build, and run
    let build_and_run = |expected_val: i64| -> BuildArtifact {
        let prog = taut_syntax::load_package(&app_dir.join("main.taut"), taut_syntax::LoadMode::Production)
            .expect("load multi-pkg workspace");
        let rep = taut_verify::check_program(&prog);
        assert!(rep.ok, "verify failed: {:?}", rep.diagnostics);
        let mut opts = BuildOptions {
            opt_level: "O2".into(),
            build_cache_dir: Some(cache_dir.clone()),
            ..Default::default()
        };
        opts.apply_verified_mir(&rep.mir);
        let art = compile_with_options(&prog, &bin, &opts).expect("AOT incremental compile");
        let run = Command::new(&bin).output().expect("run incremental binary");
        let stdout = String::from_utf8_lossy(&run.stdout);
        assert!(
            run.status.success()
                && stdout.contains(&format!("main() => {}", expected_val)),
            "unexpected run output (expected {}): status={:?} stdout={} stderr={}",
            expected_val,
            run.status,
            stdout,
            String::from_utf8_lossy(&run.stderr)
        );
        art
    };

    // 1. Cold build: compiles pkg_math unit + app_main unit + runtime (>= 3 compiled, 0 cached)
    let a1 = build_and_run(42);
    if !cache_disabled {
        assert_eq!(a1.cached_objects, 0, "cold build should have 0 cache hits: {:?}", a1);
        assert!(a1.compiled_objects >= 3, "expected >= 3 units compiled (2 pkgs + rt): {:?}", a1);
    }

    // 2. Unchanged rebuild: 100% cache hit (0 compiled!)
    let a2 = build_and_run(42);
    if !cache_disabled {
        assert_eq!(a2.compiled_objects, 0, "unchanged rebuild should compile 0 objects: {:?}", a2);
        assert!(a2.cached_objects >= 3, "unchanged rebuild should hit >= 3 objects: {:?}", a2);
    }

    // 3. Edit ONLY app_main/main.taut (do NOT touch pkg_math): pkg_math + rt HIT cache, ONLY app_main recompiles!
    fs::write(
        app_dir.join("main.taut"),
        "import pkg_math\n\npub fn main() Int {\n    pkg_math.triple_plus(29)\n}\n",
    )
    .unwrap();
    let a3 = build_and_run(99);
    if !cache_disabled {
        assert_eq!(a3.compiled_objects, 1, "editing only app_main should recompile exactly 1 unit: {:?}", a3);
        assert!(a3.cached_objects >= 2, "pkg_math + rt should remain cached: {:?}", a3);
    }

    // 4. Edit pkg_math/math.taut: pkg_math invalidates cleanly and produces updated result!
    fs::write(
        math_dir.join("math.taut"),
        "pub pure fn triple_plus(x Int) Int {\n    x * 4 + 1\n}\n",
    )
    .unwrap();
    let a4 = build_and_run(117);
    if !cache_disabled {
        assert!(a4.compiled_objects >= 1, "editing pkg_math must invalidate and recompile: {:?}", a4);
    }

    let _ = fs::remove_dir_all(&ws);
}

#[test]
fn stdlib_raii_drop_handles_auto_close_and_byte_io_zero_leaks() {
    let tmp_dir = std::env::temp_dir().join(format!(
        "taut_raii_stdlib_test_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let test_file = tmp_dir.join("raii_drop.bin");
    let test_file_str = test_file.to_string_lossy().replace('\\', "/");

    let src = format!(
        r#"import std.core.ops
import std.os.fs
import std.os.net
import std.net.reactor

fn generic_write[W ops.ByteWriter](w W, data Bytes) Int {{
    w.write_bytes(data)
}}

fn generic_read[R ops.ByteReader](r R, max_bytes Int) Bytes {{
    r.read_bytes(max_bytes)
}}

fn open_and_auto_drop_file(path Text) AtomicInt {{
    match fs.File.open(path, "wb") {{
        Ok(f) => {{
            let st = f.open_state
            let _ = generic_write(f, text_to_bytes("RAII_OK"))
            // Deliberately do NOT call f.close(): Drop must flush & close automatically!
            st
        }}
        Err(_) => atomic_new(-1)
    }}
}}

fn open_and_auto_drop_sockets() (AtomicInt, AtomicInt, AtomicInt) {{
    let st_tcp = match net.tcp_listen("127.0.0.1:0") {{
        Ok(l) => l.open_state
        Err(_) => atomic_new(-1)
    }}
    let st_udp = match net.udp_bind("127.0.0.1:0") {{
        Ok(u) => u.open_state
        Err(_) => atomic_new(-1)
    }}
    let st_rx = match reactor.reactor_open() {{
        Ok(r) => r.open_state
        Err(_) => atomic_new(-1)
    }}
    (st_tcp, st_udp, st_rx)
}}

pub fn main() Int {{
    let path = "{path}"
    let file_state = open_and_auto_drop_file(path)
    // Auto-drop MUST have flipped open_state to 0
    if atomic_load(file_state, 2) != 0 {{
        return -1
    }}

    // Read back via ByteReader + explicit idempotent close (followed by Drop at scope exit)
    let read_ok = match fs.File.open(path, "rb") {{
        Ok(rf) => {{
            if !rf.is_open() {{ return -2 }}
            let got = generic_read(rf, 32)
            let c1 = rf.close()
            let c2 = rf.close() // idempotent double-close must return false and not crash!
            if !c1 || c2 || rf.is_open() {{ return -3 }}
            if bytes_to_text(got) == "RAII_OK" {{ 1 }} else {{ 0 }}
        }}
        Err(_) => 0
    }}
    if read_ok != 1 {{
        return -4
    }}

    let (st_tcp, st_udp, st_rx) = open_and_auto_drop_sockets()
    if atomic_load(st_tcp, 2) != 0 {{ return -5 }}
    if atomic_load(st_udp, 2) != 0 {{ return -6 }}
    if atomic_load(st_rx, 2) != 0 {{ return -7 }}

    let _ = fs.remove_file(path)
    0
}}
"#,
        path = test_file_str
    );

    let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap();
    let main_path = root.join(format!("test_raii_stdlib_{}.taut", std::process::id()));
    std::fs::write(&main_path, &src).unwrap();
    let prog = taut_syntax::load_program_with_imports(&main_path)
        .expect("load_program_with_imports failed");
    let _ = std::fs::remove_file(&main_path);
    let report = taut_verify::check_program(&prog);
    assert!(
        report.ok,
        "verifier failed: {:?}",
        report.diagnostics
    );

    // 1. Cranelift JIT verification (zero leaks)
    {
        let _guard = PERCEUS_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        taut_rt::perceus::reset_stats();
        let jit = taut_codegen::JitProgram::compile(&prog).expect("JIT failed");
        let jit_res = jit.call_0("main").expect("JIT call main failed");
        assert_eq!(jit_res, 0, "JIT unexpected result");
        let stats = taut_rt::perceus::snapshot_stats();
        assert_eq!(stats.live_objects, 0, "JIT leaked objects: {:?}", stats);
    }

    // 2. LLVM AOT -O2 verification (zero leaks)
    let bin = tmp_dir.join("raii_stdlib_bin");
    let mut opts = BuildOptions {
        opt_level: "O2".into(),
        ..Default::default()
    };
    opts.apply_verified_mir(&report.mir);
    let _art = compile_with_options(&prog, &bin, &opts).expect("AOT build failed");
    let run = Command::new(&bin)
        .env("TAUT_PRINT_STATS", "1")
        .output()
        .expect("AOT run failed");
    let aot_out = String::from_utf8_lossy(&run.stdout);
    let aot_err = String::from_utf8_lossy(&run.stderr);
    assert!(
        run.status.success() && (aot_out.contains("live_objects=0") || aot_err.contains("live_objects=0")),
        "AOT failed: status={:?} stdout={} stderr={}",
        run.status,
        aot_out,
        aot_err
    );

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn multi_task_reactor_async_executor_join_select_timeout_tcp_zero_leaks() {
    let src = r#"import std.text.text
import std.os.net
import std.net.async_net

async fn slow_worker_with_rc(label Text, ms Int) Text {
    let tag = "slow:" ++ label
    let _ = await async_net.async_sleep_ms(ms)
    tag
}

async fn fast_label(name Text) Text {
    let _ = await async_net.async_sleep_ms(10)
    "fast:" ++ name
}

async fn cancellable_counter(tok async_net.CancelToken) Int {
    var ticks = 0
    while !tok.is_cancelled() && ticks < 100 {
        let _ = await yield_val(0)
        ticks += 1
        if ticks == 5 {
            tok.cancel()
        }
    }
    ticks
}

async fn async_echo_server_task(listen_fd Int) Int {
    let cfd = await async_net.async_accept_nb(listen_fd, 2000)
    if cfd < 0 { return -1 }
    let req = await async_net.async_tcp_read(cfd, 64, 2000)
    let n = await async_net.async_tcp_write(cfd, req, 2000)
    let _ = net_close(cfd)
    n
}

async fn async_echo_client_task(port Int) Int {
    let _ = await async_net.async_sleep_ms(10)
    let fd = net_tcp_connect(f"127.0.0.1:{text.int_to_text(port)}")
    if fd < 0 { return -2 }
    let _ = await async_net.async_tcp_write(fd, text_to_bytes("ASYNC_REACTOR_OK"), 2000)
    let resp = await async_net.async_tcp_read(fd, 64, 2000)
    let _ = net_close(fd)
    if bytes_to_text(resp) == "ASYNC_REACTOR_OK" { bytes_len(resp) } else { -3 }
}

pub fn main() Int {
    let exec = match async_net.AsyncExecutor.new() {
        Ok(e) => e
        Err(_) => { return -10 }
    }

    // 1. Concurrent TCP echo server + client + non-blocking timers on ONE AsyncExecutor!
    let listener = match net.tcp_listen("127.0.0.1:0") {
        Ok(l) => l
        Err(_) => { return -11 }
    }
    let port = listener.local_port()
    let tok = async_net.CancelToken.new()
    let results = exec.run_all([
        async_task(async_echo_server_task(listener.fd)),
        async_task(async_echo_client_task(port)),
        async_task(async_net.async_sleep_ms(15)),
        async_task(cancellable_counter(tok)),
    ])
    if len(results) != 4 { return -12 }
    if results[0] != 16 || results[1] != 16 || results[2] != 15 || results[3] != 5 {
        return -13
    }

    // 2. Heterogeneous join2[Text, Int] (RC + scalar!)
    let (lbl, ms) = exec.join2(
        async_task(fast_label("taut")),
        async_task(async_net.async_sleep_ms(12)),
    )
    if lbl != "fast:taut" || ms != 12 {
        return -14
    }

    // 3. with_timeout cancels & deterministically drops slow future + RC locals + child timer!
    let t0 = time_now_ms()
    let timed = exec.with_timeout(async_task(slow_worker_with_rc("never", 5000)), 20)
    let elapsed = time_now_ms() - t0
    match timed {
        Some(_) => { return -15 }
        None => {}
    }
    if elapsed >= 2500 {
        return -16
    }

    // 4. select2 where fast Text future wins over slow Int timer
    match exec.select2(async_task(fast_label("win")), async_task(async_net.async_sleep_ms(5000))) {
        Ok(s) => {
            if s != "fast:win" { return -17 }
        }
        Err(_) => { return -18 }
    }

    0
}
"#;
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap();
    let main_path = root.join(format!("test_async_exec_{}.taut", std::process::id()));
    std::fs::write(&main_path, src).unwrap();
    let prog = taut_syntax::load_program_with_imports(&main_path)
        .expect("load async executor test");
    let _ = std::fs::remove_file(&main_path);
    let rep = taut_verify::check_program(&prog);
    assert!(rep.ok, "async executor verify failed: {:?}", rep.diagnostics);

    // 1. Cranelift JIT verification (zero leaks including cancelled slow futures!)
    {
        let _guard = PERCEUS_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        taut_rt::perceus::reset_stats();
        let jit = taut_codegen::JitProgram::compile(&prog).expect("JIT async executor");
        let r = jit.call_0("main").expect("JIT call main async executor");
        assert_eq!(r, 0, "JIT async executor returned error code {}", r);
        let stats = taut_rt::perceus::snapshot_stats();
        assert_eq!(stats.live_objects, 0, "JIT async executor leaked objects: {:?}", stats);
    }

    // 2. LLVM AOT -O2 verification (zero leaks!)
    let bin = std::env::temp_dir().join(format!("taut_async_exec_{}", std::process::id()));
    let mut opts = BuildOptions {
        opt_level: "O2".into(),
        ..Default::default()
    };
    opts.apply_verified_mir(&rep.mir);
    let _art = compile_with_options(&prog, &bin, &opts).expect("AOT async executor compile");
    let run = Command::new(&bin)
        .env("TAUT_PRINT_STATS", "1")
        .output()
        .expect("AOT async executor run");
    let _ = fs::remove_file(&bin);
    let aot_out = String::from_utf8_lossy(&run.stdout);
    let aot_err = String::from_utf8_lossy(&run.stderr);
    assert!(
        run.status.success() && (aot_out.contains("live_objects=0") || aot_err.contains("live_objects=0")),
        "AOT async executor failed: status={:?} stdout={} stderr={}",
        run.status,
        aot_out,
        aot_err
    );
}

#[test]
fn step4_jit_repr_c_byval_structs_and_debug_multi_unit_cache() {
    // Part A: Real `clang -shared` C library with by-value HFA (`Vec2`), 16B (`Pair16`), and >16B (`Big32` sret/indirect)
    // invoked directly from Cranelift JIT via `@ffi.link("<dylib>") extern "C"` (`live_objects == 0`)!
    let ws = std::env::temp_dir().join(format!(
        "taut_step4_jit_ffi_dbg_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&ws);
    fs::create_dir_all(&ws).unwrap();

    let c_src = r#"
#include <stdint.h>

typedef struct { float x; float y; } Vec2;
typedef struct { int64_t a; int32_t b; int32_t c; } Pair16;
typedef struct { int64_t a; int64_t b; int64_t c; int64_t d; } Big32;

Vec2 c_jit_add_vec2(Vec2 u, Vec2 v) {
    Vec2 r = { u.x + v.x, u.y + v.y };
    return r;
}

Pair16 c_jit_mix_pair16(Pair16 p, int32_t k) {
    Pair16 r = { p.a + k, p.b * 2, p.c + p.b };
    return r;
}

Big32 c_jit_shift_big32(Big32 x, int64_t delta) {
    Big32 r = { x.a + delta, x.b + delta * 2, x.c + delta * 3, x.d + delta * 4 };
    return r;
}
"#;
    let c_file = ws.join("ffi_jit_test.c");
    let dylib_ext = if cfg!(target_os = "macos") { "dylib" } else { "so" };
    let dylib_path = ws.join(format!("libffi_jit_test.{}", dylib_ext));
    fs::write(&c_file, c_src).unwrap();
    let cc = Command::new("clang")
        .args(["-shared", "-fPIC", "-O2", c_file.to_str().unwrap(), "-o", dylib_path.to_str().unwrap()])
        .output()
        .expect("clang -shared");
    assert!(
        cc.status.success(),
        "clang -shared failed: {}",
        String::from_utf8_lossy(&cc.stderr)
    );

    let tn_src = format!(
        r#"import std.ffi
@ffi.repr(C)
pub record Vec2 {{
    x Float32
    y Float32
}}

@ffi.repr(C)
pub record Pair16 {{
    a Int64
    b Int32
    c Int32
}}

@ffi.repr(C)
pub record Big32 {{
    a Int64
    b Int64
    c Int64
    d Int64
}}

@ffi.link("{dylib}")
extern "C" {{
    fn c_jit_add_vec2(u Vec2, v Vec2) Vec2
    fn c_jit_mix_pair16(p Pair16, k Int32) Pair16
    fn c_jit_shift_big32(x Big32, delta Int64) Big32
}}

pub fn main() Int {{
    let v = unsafe {{
        c_jit_add_vec2(Vec2 {{ x = 1.5 as Float32, y = 2.25 as Float32 }}, Vec2 {{ x = 2.5 as Float32, y = 3.75 as Float32 }})
    }}
    let vx = (v.x as Float64) as Int
    let vy = (v.y as Float64) as Int
    if vx != 4 || vy != 6 {{ return -1 }}

    let p = unsafe {{
        c_jit_mix_pair16(Pair16 {{ a = 100 as Int64, b = 7 as Int32, c = 3 as Int32 }}, 5 as Int32)
    }}
    if (p.a as Int) != 105 || (p.b as Int) != 14 || (p.c as Int) != 10 {{ return -2 }}

    let b = unsafe {{
        c_jit_shift_big32(Big32 {{ a = 1 as Int64, b = 2 as Int64, c = 3 as Int64, d = 4 as Int64 }}, 10 as Int64)
    }}
    let sum = (b.a as Int) + (b.b as Int) + (b.c as Int) + (b.d as Int)
    if sum != 110 {{ return -3 }}
    vx * 100 + vy * 10 + (p.b as Int) + sum
}}
"#,
        dylib = dylib_path.to_string_lossy().replace('\\', "/")
    );

    let prog = taut_syntax::parse(&tn_src).expect("parse JIT repr(C) test");
    let rep = taut_verify::check_program(&prog);
    assert!(rep.ok, "JIT repr(C) verify failed: {:?}", rep.diagnostics);
    {
        let _guard = PERCEUS_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        taut_rt::perceus::reset_stats();
        let jit = taut_codegen::JitProgram::compile(&prog).expect("JIT compile repr(C) FFI");
        let r = jit.call_0("main").expect("JIT call main repr(C) FFI");
        // 4*100 + 6*10 + 14 + 110 = 584
        assert_eq!(r, 584, "JIT by-value @ffi.repr(C) struct FFI mismatch");
        let stats = taut_rt::perceus::snapshot_stats();
        assert_eq!(stats.live_objects, 0, "JIT repr(C) FFI leaked objects: {:?}", stats);
    }

    // Part B: `-g` debug info builds MUST split by package & hit incremental `.o` cache on unchanged packages!
    let cache_disabled = std::env::var("TAUT_NO_CACHE").is_ok_and(|v| v == "1")
        || std::env::var("TAUT_NO_DISK_CACHE").is_ok_and(|v| v == "1");
    let dbg_ws = ws.join("dbg_multi");
    let lib_dir = dbg_ws.join("pkg_lib");
    let app_dir = dbg_ws.join("pkg_app");
    let cache_dir = dbg_ws.join("obj_cache");
    fs::create_dir_all(&lib_dir).unwrap();
    fs::create_dir_all(&app_dir).unwrap();
    fs::write(lib_dir.join("taut.toml"), "[package]\nname = \"pkg_lib\"\nversion = \"0.1.0\"\n").unwrap();
    fs::write(lib_dir.join("lib.taut"), "pub pure fn sq(x Int) Int { x * x }\n").unwrap();
    fs::write(app_dir.join("taut.toml"), "[package]\nname = \"pkg_app\"\nversion = \"0.1.0\"\n\n[dependencies.pkg_lib]\npath = \"../pkg_lib\"\n").unwrap();
    fs::write(app_dir.join("main.taut"), "import pkg_lib\n\npub fn main() Int { pkg_lib.sq(7) }\n").unwrap();

    let bin = dbg_ws.join("dbg_app");
    let run_dbg = |expected: i64| -> BuildArtifact {
        let p = taut_syntax::load_package(&app_dir.join("main.taut"), taut_syntax::LoadMode::Production).unwrap();
        let r = taut_verify::check_program(&p);
        assert!(r.ok, "dbg verify failed: {:?}", r.diagnostics);
        let mut opts = BuildOptions {
            opt_level: "O0".into(),
            debug_info: true,
            build_cache_dir: Some(cache_dir.clone()),
            ..Default::default()
        };
        opts.apply_verified_mir(&r.mir);
        let art = compile_with_options(&p, &bin, &opts).expect("AOT -g multi-unit compile");
        let run = Command::new(&bin).output().expect("run -g binary");
        let out = String::from_utf8_lossy(&run.stdout);
        assert!(
            run.status.success() && out.contains(&format!("main() => {}", expected)),
            "-g binary output mismatch: status={:?} stdout={} stderr={}",
            run.status,
            out,
            String::from_utf8_lossy(&run.stderr)
        );
        art
    };

    let d1 = run_dbg(49);
    if !cache_disabled {
        assert_eq!(d1.cached_objects, 0);
        assert!(d1.compiled_objects >= 3, "expected >=3 units with -g: {:?}", d1);
    }
    // Edit ONLY pkg_app/main.taut: pkg_lib + runtime MUST hit `-g` `.o` cache!
    fs::write(app_dir.join("main.taut"), "import pkg_lib\n\npub fn main() Int { pkg_lib.sq(9) }\n").unwrap();
    let d2 = run_dbg(81);
    if !cache_disabled {
        assert_eq!(d2.compiled_objects, 1, "-g edit of pkg_app must recompile ONLY 1 unit: {:?}", d2);
        assert!(d2.cached_objects >= 2, "-g pkg_lib + rt must remain cached: {:?}", d2);
    }

    let _ = fs::remove_dir_all(&ws);
}

#[test]
fn step5_parallel_build_size_optimization_and_cache_gc() {
    let ws = std::env::temp_dir().join(format!(
        "taut_step5_size_gc_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&ws);
    let pa = ws.join("pkg_a");
    let pb = ws.join("pkg_b");
    let app = ws.join("pkg_app");
    let cache_dir = ws.join("obj_cache");
    for d in [&pa, &pb, &app] {
        fs::create_dir_all(d).unwrap();
    }
    fs::write(pa.join("taut.toml"), "[package]\nname = \"pkg_a\"\nversion = \"0.1.0\"\n").unwrap();
    fs::write(pa.join("a.taut"), "pub pure fn f_a(x Int) Int { x * 3 + 1 }\npub pure fn dead_a(x Int) Int { x * 999 }\n").unwrap();
    fs::write(pb.join("taut.toml"), "[package]\nname = \"pkg_b\"\nversion = \"0.1.0\"\n").unwrap();
    fs::write(pb.join("b.taut"), "pub pure fn f_b(x Int) Int { x + 20 }\npub pure fn dead_b(x Int) Int { x * 888 }\n").unwrap();
    fs::write(
        app.join("taut.toml"),
        "[package]\nname = \"pkg_app\"\nversion = \"0.1.0\"\n\n[dependencies.pkg_a]\npath = \"../pkg_a\"\n\n[dependencies.pkg_b]\npath = \"../pkg_b\"\n",
    )
    .unwrap();
    fs::write(
        app.join("main.taut"),
        "import pkg_a\nimport pkg_b\n\npub fn main() Int { pkg_a.f_a(pkg_b.f_b(5)) }\n",
    )
    .unwrap();

    let prog = taut_syntax::load_package(&app.join("main.taut"), taut_syntax::LoadMode::Production).unwrap();
    let rep = taut_verify::check_program(&prog);
    assert!(rep.ok, "verify failed: {:?}", rep.diagnostics);

    // 1. Build with `-O0 -g` (debug)
    let bin_dbg = ws.join("bin_dbg");
    let mut opts_dbg = BuildOptions {
        opt_level: "O0".into(),
        debug_info: true,
        build_cache_dir: Some(cache_dir.clone()),
        ..Default::default()
    };
    opts_dbg.apply_verified_mir(&rep.mir);
    let art_dbg = compile_with_options(&prog, &bin_dbg, &opts_dbg).expect("debug build");

    // 2. Build with `--size` (`-Oz` + section GC + dead_strip + strip)
    let bin_sz = ws.join("bin_size");
    let mut opts_sz = BuildOptions {
        optimize_size: true,
        strip_symbols: true,
        build_cache_dir: Some(cache_dir.clone()),
        ..Default::default()
    };
    opts_sz.apply_verified_mir(&rep.mir);
    let art_sz = compile_with_options(&prog, &bin_sz, &opts_sz).expect("size build");
    assert_eq!(art_sz.opt_level, "-Oz");
    assert!(
        art_sz.binary_bytes <= art_dbg.binary_bytes,
        "expected --size binary ({} B) <= debug binary ({} B)",
        art_sz.binary_bytes,
        art_dbg.binary_bytes
    );

    let run = Command::new(&bin_sz).output().expect("run size binary");
    let out = String::from_utf8_lossy(&run.stdout);
    // f_a(f_b(5)) = f_a(25) = 76
    assert!(
        run.status.success() && out.contains("main() => 76"),
        "size binary output mismatch: status={:?} stdout={}",
        run.status,
        out
    );

    // 3. Cache GC removes orphan tmp/ll files and enforces byte budget via LRU eviction!
    fs::create_dir_all(&cache_dir).unwrap();
    fs::write(cache_dir.join("unit_tmp_999.ll"), "orphan ll").unwrap();
    fs::write(cache_dir.join("stale_a.o"), vec![0u8; 4096]).unwrap();
    fs::write(cache_dir.join("stale_b.o"), vec![0u8; 4096]).unwrap();
    let (before_files, before_bytes) = cache_dir_stats(&cache_dir);
    assert!(before_files >= 3 && before_bytes >= 8192);
    let (removed, freed) = prune_build_cache(&cache_dir, 4096).expect("prune cache");
    assert!(removed >= 2 && freed > 0, "expected >=2 files pruned: removed={} freed={}", removed, freed);
    let (_, after_bytes) = cache_dir_stats(&cache_dir);
    assert!(after_bytes <= 4096, "expected cache <= 4096 bytes after GC, got {}", after_bytes);
    assert!(!cache_dir.join("unit_tmp_999.ll").exists(), "orphan .ll must be removed");

    let _ = fs::remove_dir_all(&ws);
}

#[test]
fn standalone_object_build_omits_runtime_trace_hooks() {
    let src = "pub pure fn add1(x Int) Int { x + 1 }\npub fn main() Int { add1(41) }\n";
    let prog = taut_syntax::parse(src).unwrap();
    let opts = BuildOptions {
        output_kind: OutputKind::Object,
        opt_level: "O0".into(),
        ..Default::default()
    };
    let combined = emit_llvm_ir_with_build_options(&prog, &opts).expect("emit object IR");
    assert!(
        !combined.contains("call void @taut_trace_push")
            && !combined.contains("call void @taut_trace_pop"),
        "standalone OutputKind::Object IR must not call taut_trace_push/pop without taut_rt"
    );
}

#[test]
fn lease_fence_mir_modelcheck_and_compiled_counterexample_replay() {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    let lease_path = repo_root.join("examples/protocols/lease_fence.taut");
    let prog = taut_syntax::load_package(&lease_path, taut_syntax::LoadMode::Production)
        .expect("load lease_fence.taut");

    // 1. Full static verification + embedded `@verify.model_check` must pass!
    let rep = taut_verify::check_program(&prog);
    assert!(
        rep.ok,
        "lease_fence.taut verification failed: {:?}",
        rep.diagnostics
    );

    // 2. Inspect modelcheck results directly:
    //    - Safe LeaseFence: ExhaustiveInModel, 12 states (matching TLC 2.19 on LeaseFence.tla!)
    //    - No-epoch-fence negative control: CounterexampleFound violating `no_stale_commit`
    //    - No-run-fence negative control: CounterexampleFound violating `no_terminal_resurrection`
    let mrep = taut_verify::check_program_protocols(&prog);
    assert!(mrep.ok, "modelcheck failed: {:?}", mrep.cases);
    let safe_case = mrep
        .cases
        .iter()
        .find(|c| c.case_name == "verify_lease_fence_safe")
        .expect("safe case");
    assert_eq!(safe_case.verdict, taut_verify::ModelCheckVerdict::ExhaustiveInModel);
    assert_eq!(safe_case.states_explored, 12, "must match TLC distinct state count (12)");

    let no_epoch_case = mrep
        .cases
        .iter()
        .find(|c| c.case_name == "verify_lease_fence_no_epoch_fence")
        .expect("no_epoch case");
    assert_eq!(
        no_epoch_case.verdict,
        taut_verify::ModelCheckVerdict::CounterexampleFound
    );
    assert_eq!(
        no_epoch_case.violated_invariant.as_deref(),
        Some("no_stale_commit")
    );
    assert_eq!(
        no_epoch_case.fault_traversed,
        Some(true),
        "paired baseline + mutation replay must confirm fault_traversed=Some(true)"
    );
    assert!(
        !no_epoch_case.counterexample_events.is_empty(),
        "must emit concrete replayable counterexample events"
    );

    let no_run_case = mrep
        .cases
        .iter()
        .find(|c| c.case_name == "verify_lease_fence_no_run_fence")
        .expect("no_run case");
    assert_eq!(
        no_run_case.verdict,
        taut_verify::ModelCheckVerdict::CounterexampleFound
    );
    assert_eq!(
        no_run_case.violated_invariant.as_deref(),
        Some("no_terminal_resurrection")
    );
    assert_eq!(
        no_run_case.fault_traversed,
        Some(true),
        "paired baseline + mutation replay must confirm fault_traversed=Some(true)"
    );
    let unfair_case = mrep
        .cases
        .iter()
        .find(|c| c.case_name == "verify_lease_fence_unfair_liveness_fails")
        .expect("unfair liveness case");
    assert_eq!(
        unfair_case.fault_traversed, None,
        "standalone expect_violation without paired baseline must report fault_traversed=None"
    );
    assert!(
        !no_run_case.counterexample_events.is_empty(),
        "must emit concrete replayable counterexample events"
    );

    // 3. Splice the ACTUAL counterexample event traces emitted by the shared-MIR model checker
    //    into a replay harness calling production `replay(init_*(), [...])`, and execute through
    //    BOTH Cranelift JIT and LLVM AOT (`-O2`, zero Perceus leaks)!
    let ce_no_epoch_lit = format!("[{}]", no_epoch_case.counterexample_events.join(", "));
    let ce_no_run_lit = format!("[{}]", no_run_case.counterexample_events.join(", "));
    let base_src = fs::read_to_string(&lease_path).unwrap();
    let base_without_main = base_src
        .split("pub fn main() Int {")
        .next()
        .expect("strip main");
    let replay_src = format!(
        "{base_without_main}
pub fn main() Int {{
    let r_epoch = ops.replay(init_no_epoch(), {ce_no_epoch_lit})
    let hit_stale = match r_epoch {{
        Ok(st) => if !no_stale_commit(st) && st.stale_write {{ 100 }} else {{ 1 }}
        Err(_) => 2
    }}
    let r_run = ops.replay(init_no_run(), {ce_no_run_lit})
    let hit_term = match r_run {{
        Ok(st) => if !no_terminal_resurrection(st) && st.terminal_write {{ 10 }} else {{ 3 }}
        Err(_) => 4
    }}
    let r_safe_1 = ops.replay(init_safe(), {ce_no_epoch_lit})
    let safe_blocked_1 = match r_safe_1 {{
        Err(StaleEpochFence) => 1
        _ => 0
    }}
    let r_safe_2 = ops.replay(init_safe(), {ce_no_run_lit})
    let safe_blocked_2 = match r_safe_2 {{
        Err(TerminalRunFence) => 1000
        _ => 0
    }}
    safe_blocked_2 + hit_stale + hit_term + safe_blocked_1
}}
"
    );
    let replay_file = repo_root.join(format!(
        "examples/protocols/.tmp_lease_replay_{}.taut",
        std::process::id()
    ));
    fs::write(&replay_file, &replay_src).unwrap();
    let replay_prog = taut_syntax::load_package(&replay_file, taut_syntax::LoadMode::Production)
        .expect("load replay harness");
    let _ = fs::remove_file(&replay_file);

    let replay_vrep = taut_verify::check_program(&replay_prog);
    assert!(
        replay_vrep.ok,
        "replay harness verification failed: {:?}",
        replay_vrep.diagnostics
    );

    // 3a. Cranelift JIT replay
    {
        let _guard = PERCEUS_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let jit = taut_codegen::JitProgram::compile(&replay_prog)
            .unwrap_or_else(|e| panic!("JIT compile failed for LeaseFence replay: {e}"));
        assert_eq!(
            jit.call_0("main").unwrap(),
            1111,
            "Cranelift JIT must replay BOTH counterexamples to exact violating states and block both in safe mode"
        );
    }

    // 3b. LLVM AOT (-O2) replay + Perceus live_objects=0 check
    let bin = std::env::temp_dir().join(format!("taut_lease_replay_{}", std::process::id()));
    let mut opts = BuildOptions {
        opt_level: "O2".into(),
        ..Default::default()
    };
    opts.apply_verified_mir(&replay_vrep.mir);
    let (_, run) = compile_and_run_for_test(&replay_prog, &bin, &opts)
        .unwrap_or_else(|e| panic!("LLVM AOT failed for LeaseFence replay: {e}"));
    let _ = fs::remove_file(&bin);
    assert!(run.status.success());
    let aot_out = String::from_utf8_lossy(&run.stdout);
    assert!(
        aot_out.contains("main() => 1111") && aot_out.contains("live_objects=0"),
        "LLVM AOT replay mismatch or leak: {aot_out}"
    );
}

#[test]
fn mir_modelcheck_narrow_int_wrapping_and_rejection_parity_with_jit_and_aot() {
    let src = r#"
import std.verify
interface StateMachine {
    type Event
    type Rejection
    pure fn step(self, event Self.Event) Result[Self, Self.Rejection]
}

pure fn replay[M StateMachine](initial M, events List[M.Event]) Result[M, M.Rejection] {
    var state = initial
    for event in events {
        state = state.step(event)?
    }
    Ok(state)
}

record WrapCounter {
    u UInt8
    s Int8
}

enum WrapEv {
    IncU
    IncS
    RejectMe
}

enum WrapErr {
    Rejected
}

impl StateMachine for WrapCounter {
    type Event = WrapEv
    type Rejection = WrapErr

    @verify.strict_match
    pure fn step(self, event WrapEv) Result[WrapCounter, WrapErr] {
        match event {
            IncU => Ok(WrapCounter { u = wrapping_add(self.u as Int, 1) as UInt8, s = self.s })
            IncS => Ok(WrapCounter { u = self.u, s = wrapping_add(self.s as Int, 1) as Int8 })
            RejectMe => Err(Rejected)
        }
    }
}

pure fn init_wrap() WrapCounter {
    WrapCounter { u = 254 as UInt8, s = 126 as Int8 }
}

pure fn wrap_events() List[WrapEv] {
    [IncU, IncS, RejectMe]
}

pure fn never_wraps_both(c WrapCounter) Bool {
    !((c.u as Int) == 0 && (c.s as Int) == -128)
}

@verify.model_check(
    init = init_wrap,
    events = wrap_events,
    invariants = [never_wraps_both],
    expect_violation = "never_wraps_both",
    max_states = 200
)
pure fn check_wrap() Bool { true }

pub fn main() Int {
    let r = replay(init_wrap(), [IncU, IncU, IncS, IncS])
    match r {
        Ok(c) => if (c.u as Int) == 0 && (c.s as Int) == -128 { 42 } else { 1 }
        Err(_) => 2
    }
}
"#;
    let prog = taut_syntax::parse(src).unwrap();
    let vrep = taut_verify::check_program(&prog);
    assert!(vrep.ok, "wrap parity verify failed: {:?}", vrep.diagnostics);

    let mrep = taut_verify::check_program_protocols(&prog);
    assert!(mrep.ok, "wrap modelcheck failed: {:?}", mrep.cases);
    let case = &mrep.cases[0];
    assert_eq!(case.verdict, taut_verify::ModelCheckVerdict::CounterexampleFound);
    assert_eq!(case.violated_invariant.as_deref(), Some("never_wraps_both"));
    assert_eq!(case.counterexample_events.len(), 4, "shortest wrap trace is 4 steps");

    // Splice exact counterexample trace into replay and verify BOTH JIT and LLVM AOT agree!
    let ce_lit = format!("[{}]", case.counterexample_events.join(", "));
    let replay_src = src.replace("[IncU, IncU, IncS, IncS]", &ce_lit);
    let rprog = taut_syntax::parse(&replay_src).unwrap();
    {
        let _guard = PERCEUS_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let jit = taut_codegen::JitProgram::compile(&rprog).expect("JIT wrap replay");
        assert_eq!(jit.call_0("main").unwrap(), 42);
    }
    let bin = std::env::temp_dir().join(format!("taut_wrap_parity_{}", std::process::id()));
    let opts = BuildOptions {
        opt_level: "O2".into(),
        ..Default::default()
    };
    let (_, run) = compile_and_run_for_test(&rprog, &bin, &opts).expect("AOT wrap replay");
    let _ = fs::remove_file(&bin);
    assert!(run.status.success());
    let out = String::from_utf8_lossy(&run.stdout);
    assert!(out.contains("main() => 42"), "AOT wrap mismatch: {out}");
}

#[test]
fn barrier_and_effect_budget_mir_modelcheck_and_compiled_replay() {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();

    // --- Part A: BarrierProtocol (245 distinct states, exact TLC match) ---
    let bar_path = repo_root.join("examples/protocols/barrier_protocol.taut");
    let bar_prog = taut_syntax::load_package(&bar_path, taut_syntax::LoadMode::Production)
        .expect("load barrier_protocol.taut");
    let bar_vrep = taut_verify::check_program(&bar_prog);
    assert!(
        bar_vrep.ok,
        "barrier_protocol.taut verification failed: {:?}",
        bar_vrep.diagnostics
    );
    let bar_mc = taut_verify::check_program_protocols(&bar_prog);
    assert!(bar_mc.ok, "barrier modelcheck failed: {:?}", bar_mc.cases);

    let bar_safe = bar_mc
        .cases
        .iter()
        .find(|c| c.case_name == "verify_barrier_safe")
        .unwrap();
    assert_eq!(bar_safe.verdict, taut_verify::ModelCheckVerdict::ExhaustiveInModel);
    assert_eq!(bar_safe.states_explored, 245, "must match TLC distinct state count (245)");

    let bar_bug = bar_mc
        .cases
        .iter()
        .find(|c| c.case_name == "verify_barrier_partial_emit_bug_caught")
        .unwrap();
    assert_eq!(bar_bug.verdict, taut_verify::ModelCheckVerdict::CounterexampleFound);
    assert_eq!(
        bar_bug.violated_invariant.as_deref(),
        Some("no_partial_tool_results_to_llm")
    );
    assert_eq!(bar_bug.fault_traversed, Some(true));
    assert!(!bar_bug.counterexample_events.is_empty());

    let bar_unfair = bar_mc
        .cases
        .iter()
        .find(|c| c.case_name == "verify_barrier_missing_handler_fairness_fails_liveness")
        .unwrap();
    assert_eq!(bar_unfair.verdict, taut_verify::ModelCheckVerdict::CounterexampleFound);
    assert_eq!(
        bar_unfair.violated_invariant.as_deref(),
        Some("eventually::eventually_resolved")
    );
    assert_eq!(bar_unfair.fault_traversed, None);

    // Replay actual BarrierProtocol counterexample through Cranelift JIT and LLVM AOT!
    let bar_ce_lit = format!("[{}]", bar_bug.counterexample_events.join(", "));
    let bar_src = fs::read_to_string(&bar_path).unwrap();
    let bar_base = bar_src.split("pub fn main() Int {").next().unwrap();
    let bar_replay_src = format!(
        "{bar_base}
pub fn main() Int {{
    let bad = replay(init_barrier_buggy_partial(), {bar_ce_lit})
    let reproduced = match bad {{
        Ok(st) => if !no_partial_tool_results_to_llm(st) && is_llm_emitted(st.agent_state) && st.llm_result_count < 3 {{ 10 }} else {{ 1 }}
        Err(_) => 2
    }}
    let safe = replay(init_barrier_safe(), {bar_ce_lit})
    let protected = match safe {{
        Ok(st) => if is_waiting(st.agent_state) && no_partial_tool_results_to_llm(st) && barrier_tracks_unrecorded(st) {{ 100 }} else {{ 3 }}
        Err(_) => 4
    }}
    protected + reproduced
}}
"
    );
    let bar_tmp = repo_root.join(format!(
        "examples/protocols/.tmp_barrier_replay_{}.taut",
        std::process::id()
    ));
    fs::write(&bar_tmp, &bar_replay_src).unwrap();
    let bar_rprog = taut_syntax::load_package(&bar_tmp, taut_syntax::LoadMode::Production)
        .expect("load barrier replay");
    let _ = fs::remove_file(&bar_tmp);
    {
        let _guard = PERCEUS_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let jit = taut_codegen::JitProgram::compile(&bar_rprog).expect("JIT barrier replay");
        assert_eq!(jit.call_0("main").unwrap(), 110);
    }
    let bar_bin = std::env::temp_dir().join(format!("taut_barrier_replay_{}", std::process::id()));
    let opts = BuildOptions {
        opt_level: "O2".into(),
        ..Default::default()
    };
    let (_, run) = compile_and_run_for_test(&bar_rprog, &bar_bin, &opts).expect("AOT barrier replay");
    let _ = fs::remove_file(&bar_bin);
    assert!(run.status.success());
    let bar_out = String::from_utf8_lossy(&run.stdout);
    assert!(
        bar_out.contains("main() => 110") && bar_out.contains("live_objects=0"),
        "AOT barrier replay mismatch or leak: {bar_out}"
    );

    // --- Part B: EffectBudgetProtocol (1,846 distinct states, exact TLC match, mixed WF + SF!) ---
    let eb_path = repo_root.join("examples/protocols/effect_budget_protocol.taut");
    let eb_prog = taut_syntax::load_package(&eb_path, taut_syntax::LoadMode::Production)
        .expect("load effect_budget_protocol.taut");
    let eb_vrep = taut_verify::check_program(&eb_prog);
    assert!(
        eb_vrep.ok,
        "effect_budget_protocol.taut verification failed: {:?}",
        eb_vrep.diagnostics
    );
    let eb_mc = taut_verify::check_program_protocols(&eb_prog);
    assert!(eb_mc.ok, "effect_budget modelcheck failed: {:?}", eb_mc.cases);

    let eb_safe = eb_mc
        .cases
        .iter()
        .find(|c| c.case_name == "verify_effect_budget_safe")
        .unwrap();
    assert_eq!(eb_safe.verdict, taut_verify::ModelCheckVerdict::ExhaustiveInModel);
    assert_eq!(eb_safe.states_explored, 1846, "must match TLC distinct state count (1846)");

    let eb_reopen = eb_mc
        .cases
        .iter()
        .find(|c| c.case_name == "verify_effect_budget_reopen_settled_bug_caught")
        .unwrap();
    assert_eq!(eb_reopen.verdict, taut_verify::ModelCheckVerdict::CounterexampleFound);
    assert_eq!(
        eb_reopen.violated_invariant.as_deref(),
        Some("settled_reservation_never_reopens")
    );
    assert_eq!(eb_reopen.fault_traversed, Some(true));
    assert!(!eb_reopen.counterexample_events.is_empty());

    let eb_dup = eb_mc
        .cases
        .iter()
        .find(|c| c.case_name == "verify_effect_budget_duplicate_settle_bug_caught")
        .unwrap();
    assert_eq!(eb_dup.verdict, taut_verify::ModelCheckVerdict::CounterexampleFound);
    assert_eq!(eb_dup.violated_invariant.as_deref(), Some("ledger_sum_exact"));
    assert_eq!(eb_dup.fault_traversed, Some(true));
    assert!(
        eb_dup
            .counterexample_events
            .iter()
            .any(|e| e.starts_with("CrashAfterSettleBeforeMark(")),
        "duplicate settle counterexample must traverse SIGKILL cutpoint: {:?}",
        eb_dup.counterexample_events
    );

    let eb_wf_fail = eb_mc
        .cases
        .iter()
        .find(|c| c.case_name == "verify_effect_budget_wf_insufficient_without_sf")
        .unwrap();
    assert_eq!(eb_wf_fail.verdict, taut_verify::ModelCheckVerdict::CounterexampleFound);
    assert_eq!(
        eb_wf_fail.violated_invariant.as_deref(),
        Some("leads_to::effect_started~>terminal_and_settled")
    );
    assert_eq!(eb_wf_fail.fault_traversed, None);
    assert!(
        eb_wf_fail
            .counterexample_cycle_events
            .iter()
            .any(|e| e.starts_with("CrashAfterSettleBeforeMark("))
            && eb_wf_fail
                .counterexample_cycle_events
                .iter()
                .any(|e| e.starts_with("FlushSettle(")),
        "WF-without-SF lasso cycle must exhibit CrashAfterSettleBeforeMark <-> FlushSettle loop: {:?}",
        eb_wf_fail.counterexample_cycle_events
    );

    // Splice ALL THREE EffectBudget counterexamples (reopen bug, double-charge crash redelivery,
    // AND WF-without-SF lasso stem+2*cycle) into production `replay(...)` and run on JIT + LLVM AOT!
    let ce_reopen_lit = format!("[{}]", eb_reopen.counterexample_events.join(", "));
    let ce_dup_lit = format!("[{}]", eb_dup.counterexample_events.join(", "));
    let mut lasso_2x = eb_wf_fail.counterexample_events.clone();
    lasso_2x.extend(eb_wf_fail.counterexample_cycle_events.iter().cloned());
    lasso_2x.extend(eb_wf_fail.counterexample_cycle_events.iter().cloned());
    let ce_lasso_lit = format!("[{}]", lasso_2x.join(", "));

    let eb_src = fs::read_to_string(&eb_path).unwrap();
    let eb_base = eb_src.split("pub fn main() Int {").next().unwrap();
    // Production replay verifies all runtime business fields (with `ghost ever_settled` erased!):
    // - `r1` (`init_eb_reopen_bug` on `ce_reopen_lit`): cancelled effect has its settled reservation
    //   reopened (`!st.rsv_settled && st.rsv_hold == 20 && st.available == 80 && is_rsv_active(st.rsv_status)`).
    // - `r2` (`init_eb_dup_settle_bug` on `ce_dup_lit`): double-charge yields `st.ledger_sum == 14`.
    // - `r3` (`init_eb_safe` on `ce_dup_lit`): idempotent settle preserves `st.ledger_sum == 7`.
    // - `r4` (`init_eb_safe` on `ce_lasso_lit`): WF-without-SF crash-loop leaves effect non-terminal.
    let eb_replay_src = format!(
        "{eb_base}
pub fn main() Int {{
    let r1 = replay(init_eb_reopen_bug(), {ce_reopen_lit})
    let hit_reopen = match r1 {{
        Ok(st) => if !st.rsv_settled && st.rsv_hold == 20 && st.available == 80 && is_eff_cancelled(st.effect_state) && is_rsv_active(st.rsv_status) {{ 1 }} else {{ 0 }}
        Err(_) => 0
    }}
    let r2 = replay(init_eb_dup_settle_bug(), {ce_dup_lit})
    let hit_dup = match r2 {{
        Ok(st) => if !ledger_sum_exact(st) && st.ledger_sum == 14 {{ 10 }} else {{ 0 }}
        Err(_) => 0
    }}
    let r3 = replay(init_eb_safe(), {ce_dup_lit})
    let safe_idemp = match r3 {{
        Ok(st) => if ledger_sum_exact(st) && balance_conservation(st) && st.ledger_sum == 7 {{ 100 }} else {{ 0 }}
        Err(_) => 0
    }}
    let r4 = replay(init_eb_safe(), {ce_lasso_lit})
    let hit_lasso_non_terminal = match r4 {{
        Ok(st) => if effect_started(st) && !terminal_and_settled(st) && balance_conservation(st) {{ 1000 }} else {{ 0 }}
        Err(_) => 0
    }}
    hit_lasso_non_terminal + safe_idemp + hit_dup + hit_reopen
}}
"
    );
    let eb_tmp = repo_root.join(format!(
        "examples/protocols/.tmp_eb_replay_{}.taut",
        std::process::id()
    ));
    fs::write(&eb_tmp, &eb_replay_src).unwrap();
    let eb_rprog = taut_syntax::load_package(&eb_tmp, taut_syntax::LoadMode::Production)
        .expect("load eb replay");
    let _ = fs::remove_file(&eb_tmp);
    {
        let _guard = PERCEUS_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let jit = taut_codegen::JitProgram::compile(&eb_rprog).expect("JIT eb replay");
        assert_eq!(jit.call_0("main").unwrap(), 1111);
    }
    let eb_bin = std::env::temp_dir().join(format!("taut_eb_replay_{}", std::process::id()));
    let (_, run) = compile_and_run_for_test(&eb_rprog, &eb_bin, &opts).expect("AOT eb replay");
    let _ = fs::remove_file(&eb_bin);
    assert!(run.status.success());
    let eb_out = String::from_utf8_lossy(&run.stdout);
    assert!(
        eb_out.contains("main() => 1111") && eb_out.contains("live_objects=0"),
        "AOT effect_budget replay mismatch or leak: {eb_out}"
    );
}

#[test]
fn ghost_field_ever_settled_cranelift_and_llvm_erasure_and_business_state_replay() {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    let eb_path = repo_root.join("examples/protocols/effect_budget_protocol.taut");
    let eb_src = fs::read_to_string(&eb_path).unwrap();
    let eb_base = eb_src.split("pub fn main() Int {").next().unwrap();

    // 1. Add a helper exposing `size_of[EffectBudget]()` plus full business-state checksum across
    //    BOTH the safe SIGKILL-cutpoint trace AND the reopen-bug trace.
    let probe_src = format!(
        "{eb_base}
pub pure fn pack_business_state(st EffectBudget) Int {{
    let eff_code = match st.effect_state {{
        EffNone => 0
        EffPending => 1
        EffDispatched => 2
        EffSucceeded => 3
        EffFailed => 4
        EffCancelled => 5
        EffUnknown => 6
    }}
    let rsv_code = match st.rsv_status {{
        RsvNone => 0
        RsvReserved => 1
        RsvCommitted => 2
        RsvReleased => 3
        RsvExpired => 4
    }}
    let set_bit = if st.rsv_settled {{ 1 }} else {{ 0 }}
    let w1 = st.worker_pc.get_or(1, 0)
    let w2 = st.worker_pc.get_or(2, 0)
    let p1 = st.available + st.rsv_hold * 1000 + st.ledger_sum * 100000
    let p2 = set_bit * 10000000 + eff_code * 20000000 + rsv_code * 200000000
    let p3 = (st.outbox.len() + st.settled_unmarked.len() * 10 + st.ledger.len() * 100 + st.business_winners.len() * 1000) * 1000000000
    let p4 = (w1 + w2 * 10 + st.active_attempt * 100 + st.attempt_seq * 1000) * 10000000000000
    p1 + p2 + p3 + p4
}}

pub pure fn eb_runtime_size() Int {{
    size_of[EffectBudget]() as Int
}}

pub pure fn replay_eb(init EffectBudget, evs List[EffectEvent]) Result[EffectBudget, EffectReject] {{
    var cur = init
    for ev in evs {{
        match cur.step(ev) {{
            Ok(nxt) => {{ cur = nxt }}
            Err(e) => {{ return Err(e) }}
        }}
    }}
    Ok(cur)
}}

pub pure fn replay_safe_checksum() Int {{
    let primary_item = pack_outbox(KIND_PRIMARY, 1, false, false)
    let r = replay_eb(
        init_eb_safe(),
        [
            CommitEffect,
            ClaimPending(1),
            WorkerConfirm(1),
            WorkerLookupAndDispatch(1),
            WorkerUpstreamComplete(1),
            FlushSettle(primary_item),
            CrashAfterSettleBeforeMark(primary_item),
            FlushSettle(primary_item),
            FlushMarkSettled(primary_item)
        ]
    )
    match r {{
        Ok(st) => pack_business_state(st)
        Err(_) => -1
    }}
}}

pub pure fn replay_reopen_bug_checksum() Int {{
    let cancel_item = pack_outbox(KIND_CANCEL, 0, false, true)
    let r = replay_eb(
        init_eb_reopen_bug(),
        [
            CommitEffect,
            ClaimPending(1),
            CancelEffect,
            FlushSettle(cancel_item),
            WorkerConfirm(1)
        ]
    )
    match r {{
        Ok(st) => pack_business_state(st)
        Err(_) => -2
    }}
}}

pub pure fn replay_generic_matches() Int {{
    let cancel_item = pack_outbox(KIND_CANCEL, 0, false, true)
    let r = ops.replay(
        init_eb_reopen_bug(),
        [
            CommitEffect,
            ClaimPending(1),
            CancelEffect,
            FlushSettle(cancel_item),
            WorkerConfirm(1)
        ]
    )
    match r {{
        Ok(st) => pack_business_state(st)
        Err(_) => -3
    }}
}}

pub fn main() Int {{
    let _ = print(eb_runtime_size())
    let _ = print(replay_safe_checksum())
    let _ = print(replay_reopen_bug_checksum())
    let _ = print(replay_generic_matches())
    eb_runtime_size()
}}
"
    );

    let tmp_path = repo_root.join(format!(
        "examples/protocols/.tmp_eb_ghost_erasure_{}.taut",
        std::process::id()
    ));
    fs::write(&tmp_path, &probe_src).unwrap();
    let prog = taut_syntax::load_package(&tmp_path, taut_syntax::LoadMode::Production)
        .expect("load ghost erasure probe");
    let _ = fs::remove_file(&tmp_path);

    let vrep = taut_verify::check_program(&prog);
    assert!(vrep.ok, "probe failed verification: {:?}", vrep.diagnostics);

    // 2. Shared-MIR ground-truth business state (where `ever_settled` IS live in MIR!).
    let mir = taut_mir::lower_program_to_mir(&prog);
    let mir_safe = taut_mir::eval_mir_fn(&mir, "replay_safe_checksum", &[])
        .expect("MIR eval replay_safe_checksum")
        .as_i64()
        .unwrap();
    let mir_reopen = taut_mir::eval_mir_fn(&mir, "replay_reopen_bug_checksum", &[])
        .expect("MIR eval replay_reopen_bug_checksum")
        .as_i64()
        .unwrap();
    assert!(mir_safe > 0 && mir_reopen > 0);

    // 3. Control program with `ever_settled` completely absent (16 fields) to compare exact layout.
    let mut control_prog = prog.clone();
    for item in &mut control_prog.items {
        if let taut_syntax::Item::Record(r) = item {
            if r.name == "EffectBudget" {
                r.fields.retain(|f| f.name != "ever_settled");
            }
        }
    }
    let control_field_names: Vec<String> = control_prog
        .items
        .iter()
        .find_map(|it| match it {
            taut_syntax::Item::Record(r) if r.name == "EffectBudget" => {
                Some(r.fields.iter().map(|f| f.name.clone()).collect())
            }
            _ => None,
        })
        .unwrap();
    assert_eq!(control_field_names.len(), 16);
    assert!(!control_field_names.contains(&"ever_settled".to_string()));

    // 4. Cranelift JIT verification:
    //    - Runtime `RecordLayout` has 16 fields (exact match with control, no `ever_settled`)!
    //    - Spec-only `settled_reservation_never_reopens` is NOT compiled!
    //    - `size_of[EffectBudget]() == 128` (16 * 8 bytes, not 17 * 8 = 136)!
    //    - Replayed business state matches Shared-MIR bit-for-bit!
    {
        let _guard = PERCEUS_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let jit = taut_codegen::JitProgram::compile(&prog).expect("Cranelift JIT compile with ghost field");
        let jit_fields = jit
            .runtime_record_fields("EffectBudget")
            .expect("EffectBudget runtime layout");
        assert_eq!(
            jit_fields,
            control_field_names.as_slice(),
            "Cranelift JIT runtime layout must strip `ghost ever_settled` completely"
        );
        assert!(
            !jit.compiled_fns
                .iter()
                .any(|f| f == "settled_reservation_never_reopens"),
            "spec-only ghost-observing predicate must be erased from Cranelift JIT"
        );
        assert_eq!(jit.call_0("eb_runtime_size").unwrap(), 128);
        assert_eq!(jit.call_0("replay_safe_checksum").unwrap(), mir_safe);
        assert_eq!(jit.call_0("replay_reopen_bug_checksum").unwrap(), mir_reopen);
        assert_eq!(jit.call_0("replay_generic_matches").unwrap(), mir_reopen);
    }

    // 5. LLVM AOT verification:
    //    - Emitted LLVM IR allocates 16 slots (`taut_rc_alloc(..., i64 16)`), NOT 17!
    //    - Zero occurrences of `ever_settled` or `settled_reservation_never_reopens` in LLVM IR!
    //    - Native binary prints `128`, exact `mir_safe`, exact `mir_reopen`, and `live_objects=0`!
    let ir = emit_llvm_ir(&prog).expect("emit LLVM IR with ghost field");
    assert!(
        !ir.contains("ever_settled"),
        "ghost field `ever_settled` leaked into LLVM IR!"
    );
    assert!(
        !ir.contains("settled_reservation_never_reopens"),
        "spec-only ghost-observing predicate leaked into LLVM IR!"
    );
    let make_eb_idx = ir
        .find("define internal i64 @taut_fn_make_effect_budget(")
        .expect("find make_effect_budget in LLVM IR");
    let make_eb_slice = &ir[make_eb_idx..(make_eb_idx + 4096).min(ir.len())];
    assert!(
        make_eb_slice.contains("@taut_rc_alloc(") && make_eb_slice.contains(", i64 16)"),
        "expected EffectBudget LLVM allocation to use 16 runtime slots (erasing ever_settled), got:\n{}",
        make_eb_slice
    );
    assert!(
        !make_eb_slice.contains(", i64 17)"),
        "EffectBudget LLVM allocation must NOT allocate 17 slots!"
    );

    let opts = BuildOptions {
        opt_level: "O2".into(),
        ..Default::default()
    };
    let aot_bin = std::env::temp_dir().join(format!("taut_eb_ghost_aot_{}", std::process::id()));
    let (_, run) = compile_and_run_for_test(&prog, &aot_bin, &opts).expect("LLVM AOT run");
    let _ = fs::remove_file(&aot_bin);
    assert!(run.status.success(), "LLVM AOT binary failed");
    let stdout = String::from_utf8_lossy(&run.stdout);
    let expected_lines = [
        "128".to_string(),
        mir_safe.to_string(),
        mir_reopen.to_string(),
    ];
    for expected in &expected_lines {
        assert!(
            stdout.lines().any(|l| l.trim() == expected),
            "LLVM AOT output missing `{expected}`:\n{stdout}"
        );
    }
    assert!(
        stdout.contains("main() => 128") && stdout.contains("live_objects=0"),
        "LLVM AOT return value or Perceus leak check failed:\n{stdout}"
    );

    // 6. Defense-in-depth: direct codegen on an unverified program that tries to read `st.ever_settled`
    //    in production `main()` MUST be rejected fail-closed by BOTH Cranelift JIT AND LLVM AOT!
    let illegal_src = format!(
        "{eb_base}
pub fn main() Int {{
    let st = init_eb_safe()
    if st.ever_settled {{ 1 }} else {{ 0 }}
}}
"
    );
    let bad_tmp = repo_root.join(format!(
        "examples/protocols/.tmp_eb_ghost_illegal_{}.taut",
        std::process::id()
    ));
    fs::write(&bad_tmp, &illegal_src).unwrap();
    let bad_prog = taut_syntax::load_package(&bad_tmp, taut_syntax::LoadMode::Production)
        .expect("load illegal ghost read");
    let _ = fs::remove_file(&bad_tmp);
    assert!(
        taut_codegen::JitProgram::compile(&bad_prog).is_err(),
        "Cranelift JIT must fail-closed on illegal production read of ghost field"
    );
    assert!(
        emit_llvm_ir(&bad_prog).is_err(),
        "LLVM AOT must fail-closed on illegal production read of ghost field"
    );
}

#[test]
fn pythonic_matmul_named_default_args_callable_ctor_and_oop_nn_jit_and_aot() {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    let src = r#"
import std.gpu.tensor
import std.nn as nn

pub pure fn sub_pair(a Int, b Int = 5) Int {
    a - b
}

pub record Affine {
    scale Int
    bias  Int
}

impl Affine {
    pub pure fn new(scale Int, bias Int = 10) Affine {
        Affine { scale = scale, bias = bias }
    }

    pub pure fn call(self, x Int, extra Int = 1) Int {
        self.scale * x + self.bias + extra
    }
}

pub record Holder {
    layer Affine
}

impl Holder {
    pub pure fn eval(self, x Int) Int {
        self.layer(x, extra=2)
    }
}

pub pure fn verified_matmul(x tensor.Matrix[2, 3], w tensor.Matrix[3, 2]) tensor.Matrix[2, 2] {
    x @ w
}

pub fn main() Int {
    // 1. Named arg reordering & default values
    assert sub_pair(b=3, a=10) == 7
    assert sub_pair(10) == 5

    // 2. Record constructor call `Affine(...)` & callable objects `aff(x)` / `h.eval(x)`
    let aff1 = Affine(3)
    let aff2 = Affine(bias=4, scale=2)
    assert aff1(5) == 26
    assert aff2(5, extra=0) == 14
    let holder = Holder { layer = aff2 }
    assert holder.eval(5) == 16

    // 3. Compile-time shape-verified `@` operator on `Matrix[2, 3] @ Matrix[3, 2] -> Matrix[2, 2]`
    let a tensor.Matrix[2, 3] = tensor.tensor2d_from_data(2, 3, [
        1.0 as Float32, 2.0 as Float32, 3.0 as Float32,
        4.0 as Float32, 5.0 as Float32, 6.0 as Float32,
    ])
    let b tensor.Matrix[3, 2] = tensor.tensor2d_from_data(3, 2, [
        7.0 as Float32, 8.0 as Float32,
        9.0 as Float32, 10.0 as Float32,
        11.0 as Float32, 12.0 as Float32,
    ])
    let c tensor.Matrix[2, 2] = verified_matmul(a, b)
    assert float_to_int(c.data[0] as Float) == 58
    assert float_to_int(c.data[3] as Float) == 154

    // 4. Pythonic OOP Transformer training (`nn.TransformerEncoderLayer`, `nn.Linear`, `nn.AdamW`, `loss.backward()`, `opt.step()`)
    let seq = nn.tensor(3, 4, [
        1.0,  0.2, -0.5,  0.3,
       -0.4,  1.1,  0.2, -0.8,
        0.5, -0.6,  1.2,  0.4,
    ])
    let targets List[Int] = [0, 1, 0]
    let encoder = nn.TransformerEncoderLayer(d_model=4, dim_feedforward=8, seed=17)
    let head    = nn.Linear(4, 2, seed=71)
    var opt     = nn.AdamW(encoder.parameters() + head.parameters(), lr=0.05, weight_decay=0.001)

    var first_loss = 0.0
    var last_loss = 0.0
    var ep = 0
    while ep < 25 {
        opt.zero_grad()
        let loss = nn.cross_entropy(head(encoder(seq)), targets)
        let lval = loss.item()
        if ep == 0 { first_loss = lval }
        last_loss = lval
        loss.backward()
        opt.step()
        ep += 1
    }
    assert last_loss < first_loss * 0.4
    42
}
"#;
    let tmp_taut = repo_root.join(format!(
        "std/nn/.tmp_pythonic_nn_test_{}.taut",
        std::process::id()
    ));
    fs::write(&tmp_taut, src).unwrap();
    let prog = taut_syntax::load_program_with_imports(&tmp_taut).expect("load pythonic nn prog");
    let _ = fs::remove_file(&tmp_taut);
    let rep = taut_verify::check_program(&prog);
    assert!(rep.ok, "pythonic nn verify failed: {:?}", rep.diagnostics);

    // Cranelift JIT + Perceus leak check (`live_objects == 0`)
    {
        let _guard = PERCEUS_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        taut_rt::perceus::reset_stats();
        let jit = taut_codegen::JitProgram::compile(&prog).expect("JIT compile pythonic nn");
        let rv = jit.call_0("main").expect("JIT run pythonic nn");
        assert_eq!(rv, 42, "JIT pythonic nn result mismatch");
        let stats = taut_rt::perceus::snapshot_stats();
        assert_eq!(stats.live_objects, 0, "JIT pythonic nn leaked Perceus objects: {:?}", stats);
    }

    // LLVM AOT -O2 + Perceus leak check (`live_objects == 0`)
    let aot_bin = std::env::temp_dir().join(format!("taut_pythonic_nn_aot_{}", std::process::id()));
    let mut opts = BuildOptions {
        opt_level: "O2".into(),
        ..Default::default()
    };
    opts.apply_verified_mir(&rep.mir);
    let (_, run) = compile_and_run_for_test(&prog, &aot_bin, &opts).expect("AOT pythonic nn");
    let _ = fs::remove_file(&aot_bin);
    let aot_out = String::from_utf8_lossy(&run.stdout);
    assert!(
        run.status.success() && aot_out.contains("main() => 42") && aot_out.contains("live_objects=0"),
        "AOT pythonic nn mismatch: status={:?} stdout={} stderr={}",
        run.status,
        aot_out,
        String::from_utf8_lossy(&run.stderr)
    );

    // Negative control: verify BOTH `x @ w` mismatch AND `head(blk(seq))` layer mismatch fail statically with E0440!
    let bad_path = repo_root.join("examples/showcase/bad_nn_shape.taut");
    let bad_prog = taut_syntax::load_program_with_imports(&bad_path).expect("load bad_nn_shape.taut");
    let bad_rep = taut_verify::check_program(&bad_prog);
    let e0440_count = bad_rep.diagnostics.iter().filter(|d| d.code == "E0440").count();
    assert!(
        !bad_rep.ok && e0440_count >= 2,
        "expected >= 2 E0440 diagnostics (x @ w AND head(blk(seq))), got: {:?}",
        bad_rep.diagnostics
    );
}

#[test]
fn static_overloading_and_polymorphic_print_jit_aot_parity() {
    let src = r#"
pub pure fn abs(n Int) Int
    ensures result >= 0
{
    if n < 0 { -n } else { n }
}

pub pure fn abs(x Float) Float {
    if x < 0.0 { -x } else { x }
}

pub pure fn min(a Int, b Int) Int {
    if a <= b { a } else { b }
}

pub pure fn min(a Float, b Float) Float {
    if a <= b { a } else { b }
}

pub pure fn max(a Int, b Int) Int {
    if a >= b { a } else { b }
}

pub pure fn max(a Float, b Float) Float {
    if a >= b { a } else { b }
}

pub pure fn clamp(x Int, lo Int, hi Int) Int
    requires lo <= hi
    ensures result >= lo && result <= hi
{
    if x < lo { lo } else if x > hi { hi } else { x }
}

pub pure fn clamp(x Float, lo Float, hi Float) Float
    requires lo <= hi
{
    if x < lo { lo } else if x > hi { hi } else { x }
}

pub pure fn sum(xs List[Int]) Int {
    var acc = 0
    var i = 0
    while i < len(xs) {
        acc += xs[i]
        i += 1
    }
    acc
}

pub pure fn sum(xs List[Float]) Float {
    var acc = 0.0
    var i = 0
    while i < len(xs) {
        acc += xs[i]
        i += 1
    }
    acc
}

pub record Box2D {
    rows Int
    cols Int
    vals List[Float]
}

pub pure fn tensor(data List[Float]) Box2D {
    Box2D { rows = 1, cols = len(data), vals = data }
}

pub pure fn tensor(rows Int, cols Int, data List[Float]) Box2D {
    Box2D { rows = rows, cols = cols, vals = data }
}

pub record Affine {
    scale Int
}

impl Affine {
    pub pure fn make(s Int) Affine { Affine { scale = s } }
    pub pure fn make(a Int, b Int) Affine { Affine { scale = a + b } }

    pub pure fn apply(self, x Int, bias Int = 1) Int {
        self.scale * x + bias
    }

    pub pure fn apply(self, x Float, bias Float = 0.5) Float {
        int_to_float(self.scale) * x + bias
    }
}

pub fn main() Int {
    assert abs(-12) == 12
    assert float_to_int(abs(-3.5) * 2.0) == 7
    assert min(9, 4) == 4
    assert max(9, 4) == 9
    assert float_to_int(min(1.5, 4.5) * 2.0) == 3
    assert float_to_int(max(1.5, 4.5) * 2.0) == 9
    assert clamp(50, 0, 10) == 10
    assert float_to_int(clamp(-2.5, 0.0, 5.0)) == 0
    assert sum([1, 2, 3, 4]) == 10
    assert float_to_int(sum([1.5, 2.5, 3.0])) == 7

    let t1 = tensor([1.0, 2.0, 3.0])
    let t2 = tensor(2, 2, [1.0, 2.0, 3.0, 4.0])
    assert t1.rows == 1 && t1.cols == 3
    assert t2.rows == 2 && t2.cols == 2

    let a1 = Affine.make(3)
    let a2 = Affine.make(2, 2)
    assert a1.apply(4) == 13
    assert a1.apply(4, bias=5) == 17
    assert float_to_int(a2.apply(2.0) * 2.0) == 17
    assert float_to_int(a2.apply(2.0, bias=1.5) * 2.0) == 19

    // Built-in polymorphic `print(...)` across Int, Float, Bool, and temporary concatenated Text
    print(123)
    print(3.5)
    print(true)
    print("hello " ++ "taut")
    77
}
"#;
    let prog = taut_syntax::parse(src).expect("parse overload + print test");
    let rep = taut_verify::check_program(&prog);
    assert!(rep.ok, "verify overload + print failed: {:?}", rep.diagnostics);

    // Cranelift JIT + Perceus leak check (`live_objects == 0`)
    {
        let _guard = PERCEUS_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        taut_rt::perceus::reset_stats();
        let jit = taut_codegen::JitProgram::compile(&prog).expect("JIT compile overload + print");
        let rv = jit.call_0("main").expect("JIT run overload + print");
        assert_eq!(rv, 77);
        let stats = taut_rt::perceus::snapshot_stats();
        assert_eq!(stats.live_objects, 0, "JIT overload + print leaked Perceus objects: {:?}", stats);
    }

    // LLVM AOT -O2 + stdout verification + Perceus leak check (`live_objects == 0`)
    let aot_bin = std::env::temp_dir().join(format!("taut_overload_print_aot_{}", std::process::id()));
    let mut opts = BuildOptions {
        opt_level: "O2".into(),
        ..Default::default()
    };
    opts.apply_verified_mir(&rep.mir);
    let (_, run) = compile_and_run_for_test(&prog, &aot_bin, &opts).expect("AOT overload + print");
    let _ = fs::remove_file(&aot_bin);
    let aot_out = String::from_utf8_lossy(&run.stdout);
    assert!(
        run.status.success()
            && aot_out.contains("123\n")
            && aot_out.contains("3.5\n")
            && aot_out.contains("true\n")
            && aot_out.contains("hello taut\n")
            && aot_out.contains("main() => 77")
            && aot_out.contains("live_objects=0"),
        "AOT overload + print mismatch: status={:?} stdout={} stderr={}",
        run.status,
        aot_out,
        String::from_utf8_lossy(&run.stderr)
    );

    // Also verify zero conflict when user defines overloaded `print` (as in `std/os/io.taut`)
    let user_print_src = r#"
pub fn print(s Text) {
    let _ = sys_write_stdout("U:" ++ s ++ "\n")
}
pub fn print(n Int) {
    let _ = sys_write_stdout("I:" ++ byte_to_text(48 + n) ++ "\n")
}
pub fn main() Int {
    print("ok")
    print(9)
    0
}
"#;
    let up = taut_syntax::parse(user_print_src).expect("parse user print");
    let urep = taut_verify::check_program(&up);
    assert!(urep.ok, "user overloaded print failed verify: {:?}", urep.diagnostics);
    {
        let _guard = PERCEUS_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        taut_rt::perceus::reset_stats();
        let ujit = taut_codegen::JitProgram::compile(&up).expect("JIT compile user print");
        assert_eq!(ujit.call_0("main").expect("JIT run user print"), 0);
        assert_eq!(taut_rt::perceus::snapshot_stats().live_objects, 0);
    }
    let ubin = std::env::temp_dir().join(format!("taut_user_print_aot_{}", std::process::id()));
    let mut uopts = BuildOptions {
        opt_level: "O2".into(),
        ..Default::default()
    };
    uopts.apply_verified_mir(&urep.mir);
    let (_, urun) = compile_and_run_for_test(&up, &ubin, &uopts).expect("AOT user print");
    let _ = fs::remove_file(&ubin);
    let uout = String::from_utf8_lossy(&urun.stdout);
    assert!(
        urun.status.success() && uout.contains("U:ok\n") && uout.contains("I:9\n"),
        "AOT user overloaded print mismatch: stdout={} stderr={}",
        uout,
        String::from_utf8_lossy(&urun.stderr)
    );
}

#[test]
fn variadic_functions_and_multiarg_print_jit_aot_parity() {
    let src = r#"
pub pure fn total(...xs Int) Int {
    var acc = 0
    for x in xs {
        acc = acc + x
    }
    acc
}

pub pure fn total_f(...xs Float) Float {
    var acc = 0.0
    for x in xs {
        acc = acc + x
    }
    acc
}

pub pure fn min_i(a Int, b Int) Int
    ensures result <= a && result <= b
{
    if a <= b { a } else { b }
}

pub pure fn min_i(first Int, ...rest Int) Int {
    var best = first
    for x in rest {
        if x < best { best = x }
    }
    best
}

pub pure fn join_words(sep Text, ...words Text) Text {
    var out = ""
    var i = 0
    while i < len(words) {
        if i > 0 { out = out ++ sep }
        out = out ++ words[i]
        i += 1
    }
    out
}

pub record Accum { base Int }
impl Accum {
    pub pure fn add_all(self, ...xs Int) Int {
        var acc = self.base
        for x in xs {
            acc = acc + x
        }
        acc
    }
}

pub fn main() Int / io {
    assert total() == 0
    assert total(10) == 10
    assert total(1, 2, 3, 4) == 10
    assert float_to_int(total_f(1.5, 2.5, 3.0)) == 7
    assert min_i(9, 3) == 3
    assert min_i(9, 3, 7, 1, 5) == 1
    assert join_words("-", "a", "b", "c") == "a-b-c"
    assert join_words("-") == ""
    let acc = Accum { base = 100 }
    assert acc.add_all() == 100
    assert acc.add_all(5, 6, 7) == 118

    print("sum =", total(1, 2, 3, 4), "ok =", true, "f =", 2.5)
    print("joined:", join_words("/", "std", "math"))
    88
}
"#;
    let prog = taut_syntax::parse(src).expect("parse variadic + multi-arg print test");
    let rep = taut_verify::check_program(&prog);
    assert!(rep.ok, "verify variadic + multi-arg print failed: {:?}", rep.diagnostics);

    // 1. Cranelift JIT + Perceus leak check (`live_objects == 0` including packed Text/Int lists!)
    {
        let _guard = PERCEUS_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        taut_rt::perceus::reset_stats();
        let jit = taut_codegen::JitProgram::compile(&prog).expect("JIT compile variadics");
        let rv = jit.call_0("main").expect("JIT run variadics");
        assert_eq!(rv, 88);
        let stats = taut_rt::perceus::snapshot_stats();
        assert_eq!(
            stats.live_objects, 0,
            "JIT variadics + multi-arg print leaked Perceus objects: {:?}",
            stats
        );
    }

    // 2. LLVM AOT -O2 + exact multi-arg stdout verification + Perceus leak check (`live_objects == 0`)
    let aot_bin = std::env::temp_dir().join(format!("taut_variadic_print_aot_{}", std::process::id()));
    let mut opts = BuildOptions {
        opt_level: "O2".into(),
        ..Default::default()
    };
    opts.apply_verified_mir(&rep.mir);
    let (_, run) = compile_and_run_for_test(&prog, &aot_bin, &opts).expect("AOT variadics");
    let _ = fs::remove_file(&aot_bin);
    let aot_out = String::from_utf8_lossy(&run.stdout);
    assert!(
        run.status.success()
            && aot_out.contains("sum = 10 ok = true f = 2.5\n")
            && aot_out.contains("joined: std/math\n")
            && aot_out.contains("main() => 88")
            && aot_out.contains("live_objects=0"),
        "AOT variadic + multi-arg print mismatch: status={:?} stdout={} stderr={}",
        run.status,
        aot_out,
        String::from_utf8_lossy(&run.stderr)
    );
}

#[test]
fn implicit_discard_and_must_use_jit_aot_zero_leak_parity() {
    let src = r#"
@must_use("check error code")
pub type Errno = Int

pub fn alloc_text(tag Text) Text {
    "heap-" ++ tag ++ "-value"
}

pub fn alloc_list(n Int) List[Int] {
    var xs List[Int] = []
    var i = 0
    while i < n {
        xs = push(xs, i * 10)
        i += 1
    }
    xs
}

pub fn fallible_heap(ok Bool) Result[Text, Text] {
    if ok {
        Ok("ok-" ++ "payload")
    } else {
        Err("err-" ++ "payload")
    }
}

pub fn get_errno(v Int) Errno { v }

pub fn unit_implicit_tail(tag Text) {
    alloc_text("mid-" ++ tag)
    alloc_list(4)
    discard fallible_heap(true)
    discard fallible_heap(false)
    discard get_errno(0)
    alloc_text("tail-" ++ tag)
}

pub fn unit_explicit_tail() Unit {
    alloc_list(3)
    alloc_text("explicit-unit-tail")
}

pub fn main() Int / io {
    unit_implicit_tail("a")
    unit_explicit_tail()
    alloc_text("stmt-drop")
    alloc_list(5)
    if true { alloc_text("one-armed-if") }
    if true { alloc_text("mixed-then") } else { 42 }
    if false { alloc_text("mixed-else") } else { 42 }
    let opt Option[Text] = Some("matched")
    match opt {
        Some(s) => alloc_text(s)
        None => 0
    }
    discard fallible_heap(true)
    discard fallible_heap(false)
    print("discard-ok")
    77
}
"#;
    let prog = taut_syntax::parse(src).expect("parse implicit discard parity test");
    let rep = taut_verify::check_program(&prog);
    assert!(
        rep.ok,
        "verify implicit discard parity test failed: {:?}",
        rep.diagnostics
    );

    // 1. Cranelift JIT + Perceus leak check (`live_objects == 0` when dropping heap Text/List/Result!)
    {
        let _guard = PERCEUS_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        taut_rt::perceus::reset_stats();
        let jit = taut_codegen::JitProgram::compile(&prog).expect("JIT compile implicit discard");
        let rv = jit.call_0("main").expect("JIT run implicit discard");
        assert_eq!(rv, 77);
        let stats = taut_rt::perceus::snapshot_stats();
        assert_eq!(
            stats.live_objects, 0,
            "JIT implicit discard leaked Perceus objects: {:?}",
            stats
        );
    }

    // 2. LLVM AOT -O2 + exact stdout + Perceus leak check (`live_objects == 0`)
    let aot_bin = std::env::temp_dir().join(format!(
        "taut_implicit_discard_aot_{}",
        std::process::id()
    ));
    let mut opts = BuildOptions {
        opt_level: "O2".into(),
        ..Default::default()
    };
    opts.apply_verified_mir(&rep.mir);
    let (_, run) = compile_and_run_for_test(&prog, &aot_bin, &opts).expect("AOT implicit discard");
    let _ = fs::remove_file(&aot_bin);
    let aot_out = String::from_utf8_lossy(&run.stdout);
    assert!(
        run.status.success()
            && aot_out.contains("discard-ok\n")
            && aot_out.contains("main() => 77")
            && aot_out.contains("live_objects=0"),
        "AOT implicit discard mismatch: status={:?} stdout={} stderr={}",
        run.status,
        aot_out,
        String::from_utf8_lossy(&run.stderr)
    );
}

#[test]
fn bounded_channel_backpressure_and_try_send_jit_aot_parity() {
    let src = r#"
pub fn main() Int {
    let ch = chan_bounded[Int](2)
    assert chan_try_send(ch, 10)
    assert chan_try_send(ch, 20)
    assert !chan_try_send(ch, 999)

    let prod = thread_spawn(|| {
        assert chan_send(ch, 30)
        assert chan_send(ch, 40)
        let _ = chan_close(ch)
        1
    })

    var sum = 0
    var active = true
    while active {
        match chan_recv(ch) {
            Some(v) => { sum = sum + v }
            None => { active = false }
        }
    }
    let _ = thread_join(prod)
    assert !chan_try_send(ch, 1)

    let tch = chan_bounded[Text](1)
    assert chan_try_send(tch, "one")
    assert !chan_try_send(tch, "overflow_rejected")
    match chan_try_recv(tch) {
        Some(s) => { assert s == "one" }
        None => { assert false }
    }
    assert chan_try_send(tch, "two")
    let _ = chan_close(tch)
    match chan_recv(tch) {
        Some(s) => { assert s == "two" }
        None => { assert false }
    }
    sum
}
"#;
    let prog = parse(src).expect("parse bounded channel test");
    let rep = taut_verify::check_program(&prog);
    assert!(rep.ok, "verify failed: {:?}", rep.diagnostics);

    // 1. Cranelift JIT
    let jit = taut_codegen::JitProgram::compile(&prog).expect("JIT compile bounded channel");
    assert_eq!(jit.call_0("main").expect("JIT main"), 100);

    // 2. LLVM AOT -O2 + zero leaks
    let aot_bin = std::env::temp_dir().join(format!(
        "taut_bounded_chan_aot_{}",
        std::process::id()
    ));
    let mut opts = BuildOptions {
        opt_level: "O2".into(),
        ..Default::default()
    };
    opts.apply_verified_mir(&rep.mir);
    let (_, run) = compile_and_run_for_test(&prog, &aot_bin, &opts).expect("AOT bounded channel");
    let _ = fs::remove_file(&aot_bin);
    let aot_out = String::from_utf8_lossy(&run.stdout);
    assert!(
        run.status.success()
            && aot_out.contains("main() => 100")
            && aot_out.contains("live_objects=0"),
        "AOT bounded channel parity failed: status={:?} stdout={} stderr={}",
        run.status,
        aot_out,
        String::from_utf8_lossy(&run.stderr)
    );
}

#[test]
fn fast_whole_build_cache_skips_ir_codegen_and_invalidates_on_edit() {
    let pid = std::process::id();
    let cache_dir = std::env::temp_dir().join(format!("taut_fastbin_cache_{}", pid));
    let _ = fs::remove_dir_all(&cache_dir);
    let bin1 = std::env::temp_dir().join(format!("taut_fastbin_out1_{}", pid));
    let bin2 = std::env::temp_dir().join(format!("taut_fastbin_out2_{}", pid));
    let bin3 = std::env::temp_dir().join(format!("taut_fastbin_out3_{}", pid));

    let src1 = r#"
pub pure fn compute(n Int where self >= 0 && self <= 1000) Int {
    let xs = [n, n * 2, 7]
    xs[0] + xs[1] + xs[2]
}
pub fn main() Int {
    compute(11)
}
"#;
    let src2 = src1.replace("compute(11)", "compute(20)");
    let p1 = parse(src1).unwrap();
    let p2 = parse(&src2).unwrap();
    let rep1 = taut_verify::check_program(&p1);
    let rep2 = taut_verify::check_program(&p2);
    assert!(rep1.ok && rep2.ok);

    let mut opts1 = BuildOptions {
        opt_level: "O2".into(),
        build_cache_dir: Some(cache_dir.clone()),
        ..Default::default()
    };
    opts1.apply_verified_mir(&rep1.mir);

    // 1. Cold build populates fastbin_v1_*.out
    let a1 = compile_with_options(&p1, &bin1, &opts1).expect("cold build");
    let run1 = Command::new(&bin1).output().expect("run cold binary");
    let out1 = String::from_utf8_lossy(&run1.stdout);
    assert!(
        run1.status.success() && out1.contains("main() => 40") && out1.contains("live_objects=0"),
        "cold build run1 failed: status={:?} stdout={:?} stderr={:?} art={:?}",
        run1.status,
        out1,
        String::from_utf8_lossy(&run1.stderr),
        a1
    );

    let cache_disabled = std::env::var_os("TAUT_NO_CACHE").is_some()
        || std::env::var_os("TAUT_NO_DISK_CACHE").is_some();

    // 2. Unchanged rebuild hits fastbin_v1 directly (0 objects compiled, skips IR + clang + ld!)
    let a2 = compile_with_options(&p1, &bin2, &opts1).expect("fastbin hit build");
    let run2 = Command::new(&bin2).output().expect("run fastbin binary");
    let out2 = String::from_utf8_lossy(&run2.stdout);
    assert!(run2.status.success() && out2.contains("main() => 40") && out2.contains("live_objects=0"));
    if !cache_disabled {
        assert_eq!(a2.compiled_objects, 0, "fastbin hit must compile 0 objects: {:?}", a2);
        assert!(a2.cached_objects >= 1, "fastbin hit must report cached objects: {:?}", a2);
        assert_eq!(a2.llvm_ir_bytes, a1.llvm_ir_bytes);
        let has_fastbin = fs::read_dir(&cache_dir)
            .unwrap()
            .flatten()
            .any(|e| e.file_name().to_string_lossy().starts_with("fastbin_v1_"));
        assert!(has_fastbin, "expected fastbin_v1_* artifact in build cache dir");
    }

    // 3. Edited source MUST invalidate fastbin_v1 and produce new result (20*3+7 = 67)
    let mut opts2 = BuildOptions {
        opt_level: "O2".into(),
        build_cache_dir: Some(cache_dir.clone()),
        ..Default::default()
    };
    opts2.apply_verified_mir(&rep2.mir);
    let _a3 = compile_with_options(&p2, &bin3, &opts2).expect("edited build");
    let run3 = Command::new(&bin3).output().expect("run edited binary");
    let out3 = String::from_utf8_lossy(&run3.stdout);
    assert!(run3.status.success() && out3.contains("main() => 67") && out3.contains("live_objects=0"));

    let _ = fs::remove_file(&bin1);
    let _ = fs::remove_file(&bin2);
    let _ = fs::remove_file(&bin3);
    let _ = fs::remove_dir_all(&cache_dir);
}

#[test]
fn overflow_rc_bitmap_record_cow_and_drop_zero_leak_jit_aot_parity() {
    // 70-field record with RC fields at slots 0, 63, 64, and 69!
    // Exercises overflow RC bitmap allocation, COW clone (`let b = a; a.overflow_rc = ...`),
    // field overwrite (`taut_rc_set_field` on slot >= 64), and deterministic zero-leak drop (`live=0`).
    let mut fields_decl = String::new();
    let mut fields_init = String::new();
    fields_decl.push_str("    head_rc Text\n");
    fields_init.push_str("        head_rc = \"head_\" ++ \"0\",\n");
    for i in 1..63 {
        fields_decl.push_str(&format!("    f{} Int\n", i));
        fields_init.push_str(&format!("        f{} = {},\n", i, i));
    }
    fields_decl.push_str("    edge_rc Text\n");
    fields_init.push_str("        edge_rc = \"edge_\" ++ \"63\",\n");
    fields_decl.push_str("    overflow_rc Text\n");
    fields_init.push_str("        overflow_rc = \"orig_\" ++ \"64\",\n");
    for i in 65..69 {
        fields_decl.push_str(&format!("    s{} Int\n", i));
        fields_init.push_str(&format!("        s{} = {},\n", i, i));
    }
    fields_decl.push_str("    tail_rc List[Int]\n");
    fields_init.push_str("        tail_rc = [1, 2, 3]\n");

    let src = format!(
        r#"
pub record WideDoc {{
{decl}}}

pub fn main() Int {{
    var a = WideDoc {{
{init}    }}
    let b = a
    a.overflow_rc = "mutated_" ++ "64"
    a.tail_rc = [10, 20, 30, 40]
    let ok_orig = if b.overflow_rc == "orig_64" && len(b.tail_rc) == 3 {{ 1 }} else {{ 0 }}
    let ok_mut = if a.overflow_rc == "mutated_64" && len(a.tail_rc) == 4 && a.head_rc == "head_0" && a.edge_rc == "edge_63" {{ 1 }} else {{ 0 }}
    ok_orig * 100 + ok_mut * 10 + a.s68 - a.f62
}}
"#,
        decl = fields_decl,
        init = fields_init
    );

    let prog = parse(&src).expect("parse wide overflow record");
    let rep = taut_verify::check_program(&prog);
    assert!(rep.ok, "wide overflow record verify failed: {:?}", rep.diagnostics);

    // 1. JIT execution + zero-leak + COW check
    {
        let _guard = PERCEUS_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        taut_rt::perceus::reset_stats();
        let jit = taut_codegen::JitProgram::compile(&prog).expect("JIT wide overflow record");
        let jit_val = jit.call_0("main").expect("JIT main wide overflow record");
        let stats_after = taut_rt::perceus::snapshot_stats();
        assert_eq!(jit_val, 116, "JIT expected 100 + 10 + 68 - 62 = 116");
        assert!(
            stats_after.cow_clones > 0,
            "expected COW clone on shared 70-field overflow record (after={})",
            stats_after.cow_clones
        );
        assert_eq!(
            stats_after.live_objects, 0,
            "JIT overflow RC bitmap leaked {} objects!",
            stats_after.live_objects
        );
    }

    // 2. LLVM AOT execution + zero-leak check
    let aot_bin = std::env::temp_dir().join(format!(
        "taut_overflow_rc_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let mut opts = BuildOptions {
        opt_level: "O2".into(),
        ..Default::default()
    };
    opts.apply_verified_mir(&rep.mir);
    let (_, run) = compile_and_run_for_test(&prog, &aot_bin, &opts).expect("AOT wide overflow record");
    let _ = fs::remove_file(&aot_bin);
    let aot_out = String::from_utf8_lossy(&run.stdout);
    assert!(
        run.status.success()
            && aot_out.contains("main() => 116")
            && aot_out.contains("live_objects=0"),
        "AOT overflow RC bitmap failed: status={:?} stdout={} stderr={}",
        run.status,
        aot_out,
        String::from_utf8_lossy(&run.stderr)
    );
}

#[test]
fn llvm_aot_stack_cstruct_sroa_and_flat_pod_64b_aligned_cow_realloc() {
    let src = r#"
import std.ffi

@ffi.packed
pub record PktHdr {
    ctrl UInt16
    seq  UInt32
    len  UInt16
}

pub record Order {
    id    Int
    price Int
    qty   Int
    side  Int
}

pub fn run_pkt(n Int) Int {
    var h = PktHdr { ctrl = 0, seq = 0, len = 0 }
    var acc = 0
    var i = 0
    while i < n {
        h.ctrl = ((i & 255) as UInt16)
        h.seq = ((i * 3) as UInt32)
        h.len = (((i + 7) & 65535) as UInt16)
        acc = acc + (h.ctrl as Int) + (h.seq as Int) + (h.len as Int)
        i += 1
    }
    acc
}

pub fn run_pod_vec(n Int) Int {
    var xs List[Order] = []
    var i = 0
    while i < n {
        xs = push(xs, Order { id = i, price = i * 2 + 1, qty = (i & 7) + 1, side = i & 1 })
        i += 1
    }
    // Share `xs` to exercise tag-21 64B-padded COW clone + in-place mutation isolation
    let snap = xs
    xs[10] = Order { id = 999, price = 1000, qty = 2, side = 1 }
    var sum = 0
    var j = 0
    while j < len(xs) {
        sum += xs[j].price
        j += 1
    }
    sum - snap[10].price
}

pub fn main() Int {
    let a = run_pkt(100)
    let b = run_pod_vec(1024)
    a + b
}
"#;
    let prog = parse(src).expect("parse stack cstruct + flat pod 64B test");
    let rep = taut_verify::check_program(&prog);
    assert!(rep.ok, "verify failed: {:?}", rep.diagnostics);

    let mut opts = BuildOptions {
        opt_level: "O3".into(),
        ..Default::default()
    };
    opts.apply_verified_mir(&rep.mir);
    let ir = emit_llvm_ir_with_build_options(&prog, &opts).expect("emit LLVM IR");
    let pkt_start = ir.find("define ").and_then(|_| ir.find("@taut_fn_run_pkt("));
    assert!(pkt_start.is_some(), "expected @taut_fn_run_pkt in LLVM IR");
    let pkt_ir = &ir[pkt_start.unwrap()..];
    let pkt_end = pkt_ir.find("\n}\n").unwrap_or(pkt_ir.len());
    let pkt_body = &pkt_ir[..pkt_end];
    assert!(
        !pkt_body.contains("@taut_cstruct_alloc") && !pkt_body.contains("@__tn_rc_ensure_unique"),
        "expected non-escaping @ffi.packed PktHdr to be stack-promoted without heap alloc or COW checks:\n{}",
        pkt_body
    );

    let aot_bin = std::env::temp_dir().join(format!(
        "taut_pr101_cstruct_pod_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let (_, run) = compile_and_run_for_test(&prog, &aot_bin, &opts).expect("AOT compile+run");
    let _ = fs::remove_file(&aot_bin);
    let out = String::from_utf8_lossy(&run.stdout);
    // Expected:
    // run_pkt(100): sum_{i=0..99} (i + 3*i + i + 7) = 5*4950 + 700 = 25450
    // run_pod_vec(1024): sum_{i=0..1023} (2i+1) = 1024^2 = 1048576;
    //   xs[10].price changed from 21 -> 1000 (+979), then - snap[10].price (21) => 1048576 + 979 - 21 = 1049534
    // total = 25450 + 1049534 = 1074984
    assert!(
        run.status.success()
            && out.contains("main() => 1074984")
            && out.contains("live_objects=0"),
        "stack cstruct + 64B flat pod test failed: status={:?} stdout={} stderr={}",
        run.status,
        out,
        String::from_utf8_lossy(&run.stderr)
    );
}

#[test]
fn llvm_aot_flat_pod_push_loop_register_cache_and_simd_fma() {
    let src = r#"
pub record Pair {
    a Int
    b Int
}

pub fn push_zero_iters() Int {
    var xs List[Pair] = []
    var i = 0
    while i < 0 {
        xs = push(xs, Pair { a = i, b = i + 1 })
        i += 1
    }
    len(xs)
}

pub fn push_multi_grow(n Int) Int {
    var xs List[Pair] = [Pair { a = 10, b = 20 }]
    var i = 0
    while i < n {
        if (i & 1) == 0 {
            xs = push(xs, Pair { a = i, b = i * 3 + 1 })
        }
        i += 1
    }
    var sum = len(xs) * 1000
    var j = 0
    while j < len(xs) {
        let p = xs[j]
        sum += p.a + p.b
        j += 1
    }
    sum
}

pub fn push_with_cond_read(n Int) Int {
    var xs List[Pair] = []
    while len(xs) < n {
        let k = len(xs)
        xs = push(xs, Pair { a = k, b = k + 2 })
    }
    var sum = 0
    var j = 0
    while j < len(xs) {
        sum += xs[j].a + xs[j].b
        j += 1
    }
    sum
}

pub fn simd_dot_check() Int {
    let a = simd_f64x4_new(1.5, 2.5, 3.5, 4.5)
    let b = simd_f64x4_new(2.0, 4.0, 6.0, 8.0)
    let d = simd_f64x4_dot(a, b)
    (d * 10.0) as Int
}

pub fn main() Int {
    push_zero_iters() + push_multi_grow(200) + push_with_cond_read(20) + simd_dot_check()
}
"#;
    let prog = parse(src).expect("parse flat pod register cache + simd fma test");
    let rep = taut_verify::check_program(&prog);
    assert!(rep.ok, "verify failed: {:?}", rep.diagnostics);

    let mut opts = BuildOptions {
        opt_level: "O3".into(),
        ..Default::default()
    };
    opts.apply_verified_mir(&rep.mir);
    let ir = emit_llvm_ir_with_build_options(&prog, &opts).expect("emit LLVM IR");

    let grow_start = ir.find("@taut_fn_push_multi_grow(").expect("push_multi_grow IR");
    let grow_body = &ir[grow_start..grow_start + ir[grow_start..].find("\n}\n").unwrap()];
    assert!(
        grow_body.contains("%fpod_len_") && grow_body.contains("%fpod_cap_"),
        "expected loop-level (len, cap) register cache in push_multi_grow:\n{}",
        grow_body
    );

    let read_start = ir.find("@taut_fn_push_with_cond_read(").expect("push_with_cond_read IR");
    let read_body = &ir[read_start..read_start + ir[read_start..].find("\n}\n").unwrap()];
    assert!(
        !read_body.contains("%fpod_len_"),
        "must NOT cache len across loop when cond/body reads len(xs):\n{}",
        read_body
    );

    let dot_start = ir.find("@taut_fn_simd_dot_check(").expect("simd_dot_check IR");
    let dot_body = &ir[dot_start..dot_start + ir[dot_start..].find("\n}\n").unwrap()];
    assert!(
        dot_body.contains("@llvm.fma.v2f64"),
        "expected FMA intrinsic @llvm.fma.v2f64 in simd_dot_check:\n{}",
        dot_body
    );

    let aot_bin = std::env::temp_dir().join(format!(
        "taut_a2_fpod_cache_fma_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let (_, run) = compile_and_run_for_test(&prog, &aot_bin, &opts).expect("AOT compile+run");
    let _ = fs::remove_file(&aot_bin);
    let out = String::from_utf8_lossy(&run.stdout);
    // Expected:
    // push_zero_iters() = 0
    // push_multi_grow(200): 1 initial (10+20=30) + 100 even i in {0,2,...,198}:
    //   len = 101 => len*1000 = 101000
    //   sum_{k=0..99} (2k + 6k + 1) = 8*(99*100/2) + 100 = 39600 + 100 = 39700
    //   total = 101000 + 30 + 39700 = 140730
    // push_with_cond_read(20): sum_{k=0..19} (2k + 2) = 2*190 + 40 = 420
    // simd_dot_check(): (1.5*2 + 2.5*4 + 3.5*6 + 4.5*8)*10 = (3+10+21+36)*10 = 700
    // grand total = 0 + 140730 + 420 + 700 = 141850
    assert!(
        run.status.success()
            && out.contains("main() => 141850")
            && out.contains("cow_clones=0")
            && out.contains("live_objects=0"),
        "flat pod register cache + simd fma test failed: status={:?} stdout={} stderr={}",
        run.status,
        out,
        String::from_utf8_lossy(&run.stderr)
    );
}

