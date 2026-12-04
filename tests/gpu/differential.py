"""Generate small, replayable integer-valued CPU/shader differential cases."""
import argparse
import json
import platform
import random
import re
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LANES = 4


def cases(seed):
    rng = random.Random(seed)
    k = rng.randint(2, 7)
    shift = rng.randint(1, 3)
    big = 16777216
    return [
        ("signed_div_rem", "let n = lane - 3; let hits = (n / 2) * 8 + n % 2", [-9, -8, -1, 0]),
        ("short_circuit", f"var n = lane; let taken = lane < 2 && {{ n += {k}; true }}; let hits = if taken {{ n + 1 }} else {{ n }}",
         [i + k + 1 if i < 2 else i for i in range(LANES)]),
        ("shadow", f"var x = lane; let y = {{ let x = {k}; x + 1 }}; let hits = x + y",
         [i + k + 1 for i in range(LANES)]),
        ("guard", f"var x = 0; var hits = 0; match 0 {{ _ if {{ x = lane + {k}; false }} => {{}} _ => {{ hits = x }} }}",
         [i + k for i in range(LANES)]),
        ("cast", f"let n = {big} + lane; let rounded = (n as Float32) as Int; let hits = if n == rounded {{ {k} }} else {{ 0 }}",
         [k, 0, k, 0]),
        ("range_bound", f"var start = 0; var hits = 0; for j in start..{{ start = lane + 1; {k} }} {{ hits += 1 }}; hits += start",
         [k + i + 1 for i in range(LANES)]),
        ("tuple_guard", f"let hits = match (lane, (true, {k})) {{ ({shift}, (true, n)) if n == {k} => n _ => 1 }}",
         [k if i == shift else 1 for i in range(LANES)]),
    ]


def run(cmd, **kw):
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, **kw)
    if result.returncode:
        raise RuntimeError(f"{cmd}\n{result.stdout}\n{result.stderr}")
    return result.stdout


def numeric(output):
    return [int(s) for s in output.splitlines() if re.fullmatch(r"-?\d+", s)]


def precision_cases(taut, directory):
    # All four integers are exactly representable as binary64. In binary32
    # the spacing above 2**24 is two and the midpoints round to even.
    entries = []
    for ty, expected in [("Float64", [0, 1, 2, 3]), ("Float32", [0, 0, 2, 4])]:
        body = f"let x = (16777216 + lane) as {ty}; let base = 16777216 as {ty}; (x - base) as Int"
        source = directory / f"precision_{ty}.taut"
        host = f"pub fn scalar(lane Int) Int {{ {body} }}\npub fn main() Int {{ for i in 0..4 {{ let _ = print(scalar(i)) }}; 0 }}"
        source.write_text(host)
        binary = directory / f"host_{ty}"
        run([taut, "build", source, "-o", binary, "--opt", "O2"])
        for cmd in ([taut, "run", source], [binary]):
            if numeric(run(cmd)) != expected:
                raise AssertionError(f"{ty} host precision: {cmd}")
        source.write_text("import std.nn.gpu\n@gpu.kernel\npub fn probe(inout out List[Float32]) { let lane = gpu_global_id_x(); "
                          + f"if lane < 4 {{ out[lane] = ({{ {body} }}) as Float32 }} }}\n" + host)
        targets = ["--emit-msl", source.with_suffix(".metal"), "--emit-wgsl", source.with_suffix(".wgsl")]
        if ty == "Float64":
            rejected = subprocess.run([taut, "build", source, "-o", binary, *targets], cwd=ROOT, capture_output=True, text=True)
            if rejected.returncode == 0 or "E0844" not in rejected.stdout + rejected.stderr or any(p.exists() for p in targets[1::2]):
                raise AssertionError("Float64 raw shader export must fail with E0844 before writing a shader")
        else:
            run([taut, "build", source, "-o", binary, *targets])
            entries.append(dict(key=source.stem, expected=expected))
    return entries


def generate(taut, directory, seed, only):
    entries = []
    for name, body, expected in cases(seed):
        if only and name != only:
            continue
        key = f"{name}_{seed}"
        source = directory / (key + ".taut")
        # Encode the memory result and a per-lane conditional barrier count together.
        first = expected[0]
        visits = f"var visits = 0; if hits == {first} {{ visits += 1 }}; hits * 2 + visits"
        program = f"""import std.nn.gpu
@gpu.kernel
pub fn probe(inout out List[Float32]) {{
    let lane = gpu_global_id_x()
    if gpu_global_id_y() == 0 && lane < {LANES} {{
        {body}
        let measured = {{ {visits} }}
        out[lane] = measured as Float32
    }}
}}
pub fn scalar(lane Int) Int {{ {body}; {visits} }}
pub fn main() Int {{
    var lane = 0
    while lane < {LANES} {{ let _ = print(scalar(lane)); lane += 1 }}
    0
}}
"""
        source.write_text(program)
        try:
            # Count hypothetical barrier visits per lane, never dispatch a divergent barrier.
            # A real barrier at this predicate must fail E0842 when the oracle visits differ.
            predicate = f"hits == {expected[0]}"
            if any(v != expected[0] for v in expected):
                control = directory / (key + "_divergent.taut")
                control.write_text(f"import std.nn.gpu\n@gpu.kernel\npub fn control() {{ let lane = gpu_global_id_x(); {body}; if {predicate} {{ let _ = gpu_barrier() }} }}")
                rejected = subprocess.run([taut, "check", control], cwd=ROOT, capture_output=True, text=True)
                if rejected.returncode == 0 or "E0842" not in rejected.stdout + rejected.stderr:
                    raise AssertionError(f"divergent barrier accepted or wrong diagnostic: {control.read_text()}")
            expected = [v * 2 + int(v == first) for v in expected]
            jit = run([taut, "run", source])
            binary = directory / key
            run([taut, "build", source, "-o", binary, "--opt", "O2", "--emit-msl",
                 source.with_suffix(".metal"), "--emit-wgsl", source.with_suffix(".wgsl")])
            aot = run([binary])
            for backend, output in [("JIT", jit), ("AOT", aot)]:
                if numeric(output) != expected:
                    raise AssertionError(f"{backend}: {numeric(output)} != {expected}")
        except Exception as err:
            raise RuntimeError(f"seed={seed} case={name}\n{program}") from err
        entries.append(dict(key=key, expected=expected))
    return entries


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--taut", type=Path, default=ROOT / "target/release/taut")
    p.add_argument("--seed", type=int, action="append")
    p.add_argument("--case", choices=[name for name, _, _ in cases(0)])
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--webgpu", action="store_true")
    p.add_argument("--require-metal", action="store_true")
    opts = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        directory = (opts.output_dir or Path(tmp)).resolve()
        directory.mkdir(parents=True, exist_ok=True)
        rows = [row for seed in opts.seed or [17, 53]
                for row in generate(opts.taut.resolve(), directory, seed, opts.case)]
        if not opts.case:
            rows.extend(precision_cases(opts.taut.resolve(), directory))
        (directory / "cases.json").write_text(json.dumps(rows))
        if opts.webgpu:
            print(run(["deno", "run", "--unstable-webgpu", "--allow-read", HERE / "readout.js", directory]), end="")
        if platform.system() == "Darwin":
            print(run(["swift", HERE / "readout.swift", directory, str(int(opts.require_metal))]), end="")
        elif opts.require_metal:
            raise RuntimeError("Metal device required")
        print(f"{len(rows)} cases passed on JIT and AOT")


if __name__ == "__main__":
    main()
