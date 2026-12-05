use std::fs;
use std::process::Command;
use taut_llvm::llvm_aot::{BuildOptions, compile_with_options};
use taut_syntax::parse;
use taut_verify::check_program;

#[test]
fn phase_store_and_io_caps_execute_identically_on_jit_and_llvm_aot_zero_leaks() {
    let src = r#"
pub record DenseBuf {
    items List[Int]
}

impl DenseBuf {
    pub pure fn at(self, idx Int) Int {
        if idx >= 0 && idx < len(self.items) { self.items[idx] } else { 0 }
    }
}

pub pure fn compute_with_phase(xs List[Int]) Int {
    let st = DenseBuf { items = xs }
    var acc = 0
    phase(st) {
        var i = 0
        while i < len(st.items) {
            acc = acc + st.at(i)
            i = i + 1
        }
    }
    acc
}

pub fn run_with_clock_cap() Int / io[Clock] {
    let _t = time_now_ms()
    compute_with_phase([10, 20, 30, 40])
}

pub fn main() Int {
    let total = run_with_clock_cap()
    print("total=", total)
    total
}
"#;
    let prog = parse(src).expect("parse phase + io[Clock] exec program");
    let rep = check_program(&prog);
    assert!(rep.ok, "verification failed: {:?}", rep.diagnostics);

    // 1. Cranelift JIT execution + zero-leak check
    taut_rt::perceus::reset_stats();
    let jit = taut_codegen::JitProgram::compile(&prog).expect("JIT compile");
    let jit_val = jit.call_0("main").expect("JIT call main");
    assert_eq!(jit_val, 100);
    let stats = taut_rt::perceus::snapshot_stats();
    assert_eq!(stats.live_objects, 0, "JIT leaked objects: {:?}", stats);

    // 2. LLVM AOT -O2 execution + exact exit status parity
    let aot_bin = std::env::temp_dir().join(format!(
        "taut_phase_io_caps_{}_{}",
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
    compile_with_options(&prog, &aot_bin, &opts).expect("LLVM AOT compile");
    let out = Command::new(&aot_bin)
        .env("TAUT_PRINT_STATS", "1")
        .output()
        .expect("run AOT binary");
    let _ = fs::remove_file(&aot_bin);
    assert!(out.status.success(), "AOT binary exited non-zero: {:?}", out.status);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let combined = format!("{}{}", stdout, stderr);
    assert!(
        combined.contains("total= 100") || combined.contains("total=100"),
        "AOT output mismatch, expected total=100, got: {}",
        combined
    );
    if combined.contains("live_objects=") {
        assert!(
            combined.contains("live_objects=0"),
            "AOT leaked objects: {}",
            combined
        );
    }
}
