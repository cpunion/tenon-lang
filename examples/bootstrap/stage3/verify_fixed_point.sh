#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
TAUT="${TAUT:-${ROOT}/target/release/taut}"
SELF="${ROOT}/examples/bootstrap/stage3/taut_selfhost.taut"
RT="${ROOT}/examples/bootstrap/stage3/stage3_rt.c"

echo "=== [Stage 1 -> Stage 2] Rust taut compiles taut_selfhost.taut ==="
"$TAUT" build --opt O2 -o /tmp/taut_s2 "$SELF"

echo "=== [Stage 2 -> Stage 3] Pure Taut compiles ITSELF (0% Rust!) ==="
TAUT_IN="$SELF" TAUT_OUT=/tmp/s3.ll /tmp/taut_s2
# Compile via identical input basename so ELF `STT_FILE` symbol matches byte-for-byte on Linux x86_64!
cp /tmp/s3.ll /tmp/taut_fp_stage.ll
clang -O2 -Wno-override-module -c /tmp/taut_fp_stage.ll -o /tmp/s3.o
clang -O2 /tmp/s3.o "$RT" -o /tmp/taut_s3

echo "=== [Stage 3 -> Stage 4] Self-hosted Stage-3 compiles ITSELF (0% Rust!) ==="
TAUT_IN="$SELF" TAUT_OUT=/tmp/s4.ll /tmp/taut_s3
cp /tmp/s4.ll /tmp/taut_fp_stage.ll
clang -O2 -Wno-override-module -c /tmp/taut_fp_stage.ll -o /tmp/s4.o
clang -O2 /tmp/s4.o "$RT" -o /tmp/taut_s4

echo "=== [Fixed-Point Verification: SHA-256(Stage-3) == SHA-256(Stage-4)] ==="
shasum -a 256 /tmp/s3.ll /tmp/s4.ll
cmp /tmp/s3.ll /tmp/s4.ll
echo "  -> LLVM IR (.ll) Fixed Point: BIT-EXACT IDENTICAL!"
shasum -a 256 /tmp/s3.o /tmp/s4.o
cmp /tmp/s3.o /tmp/s4.o
echo "  -> Native Machine Code (.o) Fixed Point: BIT-EXACT IDENTICAL!"

echo "=== [Stage-4 End-to-End Multi-File Import Target Compilation + L0 Div-Zero Rejection] ==="
/tmp/taut_s4
cat > /tmp/s4_math.taut << 'EOF'
pub type Positive = Int where self >= 1

pub pure fn safe_ratio(total Int, count Positive) Int {
    return total / count
}
EOF
cat > /tmp/s4_good.taut << 'EOF'
pub import s4_math

pub enum Mode {
    Fast
    Safe
    Turbo
}

pub record Point {
    x Int
    y Int
}

impl Point {
    pub pure fn sum(self) Int {
        return self.x + self.y
    }

    pub pure fn add_bias(self, delta Int) Int {
        return self.x + self.y + delta
    }
}

@verify.checkfree
pub fn main() Int {
    var p = Point { x = 10, y = 20 }
    p.x = 84
    p.y = 42
    let m = Turbo
    let bonus = match m {
        Fast => 1
        Safe => 2
        Turbo => 3
        _ => 0
    }
    let raw_sum = unsafe { p.sum() }
    let biased = p.add_bias(6)
    var range_sum = 0
    for idx in 1..=4 {
        range_sum += idx
    }
    var cnt = 0
    while cnt < 2
        invariant cnt >= 0
        decreases 2 - cnt
    {
        cnt += 1
    }
    let r = s4_math.safe_ratio(raw_sum, bonus)
    assert r == 42
    assert biased == 132
    assert range_sum == 10
    assert cnt == 2
    let _ = println("Stage-4 Native ARM64 Target (pub import+@attr+unsafe+type+record+impl+field-mut+enum+match+for..=+while-inv+assert): " ++ int_to_text(r + range_sum + cnt))
    return 0
}
EOF
TAUT_IN=/tmp/s4_good.taut TAUT_OUT=/tmp/s4_good.ll /tmp/taut_s4
clang -O2 -Wno-override-module /tmp/s4_good.ll "$RT" -o /tmp/s4_good_bin
/tmp/s4_good_bin

cat > /tmp/s4_bad.taut << 'EOF'
pub pure fn bad_div(a Int, b Int) Int { return a / b }
EOF
if TAUT_IN=/tmp/s4_bad.taut TAUT_OUT=/tmp/s4_bad.ll /tmp/taut_s4; then
  echo "ERROR: expected Stage-4 L0 verifier to reject unproved division by zero!"
  exit 1
else
  echo "  -> Stage-4 L0 Verifier Rejected Unproved Division by Zero (E0401) OK!"
fi

rm -f /tmp/taut_s2 /tmp/taut_s3 /tmp/taut_s4 /tmp/s3.ll /tmp/s4.ll /tmp/taut_fp_stage.ll /tmp/s3.o /tmp/s4.o /tmp/s4_math.taut /tmp/s4_good.taut /tmp/s4_good.ll /tmp/s4_good_bin /tmp/s4_bad.taut /tmp/s4_bad.ll
echo "=== STAGE-3 FIXED-POINT SELF-HOSTING BOOTSTRAP: 100% VERIFIED! ==="
