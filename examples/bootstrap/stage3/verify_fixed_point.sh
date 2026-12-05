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

echo "=== [Stage-4 End-to-End Target Compilation: ADTs, Generics, Closures, Selective Imports & L0 Refinements] ==="
/tmp/taut_s4
cat > /tmp/s4_math.taut << 'EOF'
pub type Positive = Int where self >= 1

pub pure fn safe_ratio(total Int, count Positive) Int {
    return total / count
}

pub pure fn guarded_div(a Int, b Int) Int
    requires b >= 1
{
    return a / b
}
EOF
cat > /tmp/s4_good.taut << 'EOF'
pub import s4_math.{safe_ratio, guarded_div, Positive}

pub enum Mode {
    Fast
    Safe
    Turbo
}

pub enum Shape {
    Circle(Int)
    Rect(Int, Int)
    Empty
}

pub record Point {
    x Int
    y Int
}

pub record Box[T] {
    val T
}

impl Point {
    pub pure fn sum(self) Int {
        return self.x + self.y
    }

    pub pure fn add_bias(self, delta Int) Int {
        return self.x + self.y + delta
    }
}

pub pure fn same[T](a T, b T) Bool {
    return a == b
}

pub pure fn unbox_int(b Box[Int]) Int {
    return b.val
}

pub fn apply_once(f fn(Int) Int, x Int) Int {
    return f(x)
}

pub pure fn shape_score(s Shape) Int {
    return match s {
        Shape.Circle(r) => r * 2
        Shape.Rect(w, h) => w * h
        Shape.Empty => 0
        _ => 0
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
        _ => 1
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
    let gd = guarded_div(84, 2)
    assert r == 42
    assert gd == 42
    assert biased == 132
    assert range_sum == 10
    assert cnt == 2

    // Payload-bearing enum ADTs & match destructuring
    let c = Shape.Circle(11)
    let rc = Shape.Rect(4, 5)
    let em = Shape.Empty
    assert shape_score(c) == 22
    assert shape_score(rc) == 20
    assert shape_score(em) == 0

    // Generic function monomorphization (Int icmp vs Text s3_str_eq!) & Generic Record
    assert same[Int](7, 7)
    assert !same[Int](7, 8)
    assert same[Text]("taut", "taut")
    assert !same[Text]("taut", "rust")
    let bx = Box[Int] { val = 99 }
    assert unbox_int(bx) == 99

    // Capturing closures & higher-order function values
    let offset = 10
    let add_off = |x Int| x + offset
    let clo_res = apply_once(add_off, 32)
    assert clo_res == 42

    // Atomic `mutate`, `phase(p)`, and LIFO `defer` cleanup blocks
    var trace = 0
    mutate p {
        p.x = 20
        p.y = 22
    }
    phase(p) {
        trace = p.x + p.y
    }
    assert trace == 42
    var lifo = 0
    if true {
        defer {
            lifo = lifo * 10 + 1
        }
        defer {
            lifo = lifo * 10 + 2
        }
        lifo = 3
    }
    // Execution order: lifo=3 -> second defer (32) -> first defer (321)
    assert lifo == 321

    let _ = println("Stage-4 Native Target (ADTs+Generics+Closures+SelectiveImport+Mutate+Phase+Defer+L0): " ++ int_to_text(r + range_sum + cnt + shape_score(c) + shape_score(rc)))
    return 0
}
EOF
TAUT_IN=/tmp/s4_good.taut TAUT_OUT=/tmp/s4_good.ll /tmp/taut_s4
# Verify real monomorphization produced distinct specialized LLVM functions!
grep -q "define i64 @s3_same__Int(" /tmp/s4_good.ll
grep -q "define i64 @s3_same__Text(" /tmp/s4_good.ll
grep -q "define i64 @s3___clo_0(" /tmp/s4_good.ll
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

cat > /tmp/s4_bad_call.taut << 'EOF'
pub import s4_math.{safe_ratio}
pub fn main() Int { return safe_ratio(10, 0) }
EOF
if TAUT_IN=/tmp/s4_bad_call.taut TAUT_OUT=/tmp/s4_bad_call.ll /tmp/taut_s4; then
  echo "ERROR: expected Stage-4 L0 verifier to reject call-site refinement violation (E0402)!"
  exit 1
else
  echo "  -> Stage-4 L0 Verifier Rejected Call-Site Refinement Violation (E0402) OK!"
fi

cat > /tmp/s4_bad_imp.taut << 'EOF'
pub import s4_math.{nonexistent_symbol}
pub fn main() Int { return 0 }
EOF
if TAUT_IN=/tmp/s4_bad_imp.taut TAUT_OUT=/tmp/s4_bad_imp.ll /tmp/taut_s4; then
  echo "ERROR: expected Stage-4 selective import to fail closed on missing symbol!"
  exit 1
else
  echo "  -> Stage-4 Selective Import Rejected Missing Symbol Fail-Closed OK!"
fi

rm -f /tmp/taut_s2 /tmp/taut_s3 /tmp/taut_s4 /tmp/s3.ll /tmp/s4.ll /tmp/taut_fp_stage.ll /tmp/s3.o /tmp/s4.o /tmp/s4_math.taut /tmp/s4_good.taut /tmp/s4_good.ll /tmp/s4_good_bin /tmp/s4_bad.taut /tmp/s4_bad.ll /tmp/s4_bad_call.taut /tmp/s4_bad_call.ll /tmp/s4_bad_imp.taut /tmp/s4_bad_imp.ll
echo "=== STAGE-3 FIXED-POINT SELF-HOSTING BOOTSTRAP: 100% VERIFIED! ==="
