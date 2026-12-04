"""Compare exported dense transformer stages with independent scalar references."""
import argparse
import json
import math
import os
import struct
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def values(count, seed):
    return [((i * (seed | 1) + seed) % 29 - 14) / 16 for i in range(count)]


def rotary(x, rows, cols, width):
    out = x.copy()
    for row in range(rows):
        for head in range(0, cols, width):
            for j in range(0, width - 1, 2):
                i = row * cols + head + j
                theta = row / (10000 ** (j / width))
                a, b = x[i:i + 2]
                out[i] = a * math.cos(theta) - b * math.sin(theta)
                out[i + 1] = a * math.sin(theta) + b * math.cos(theta)
    return out


def attention(rope):
    s, dq, dk, width = 3, 256, 128, 64
    q, k, v = values(s * dq, 3), values(s * dk, 7), values(s * dk, 11)
    qr = rotary(q, s, dq, width) if rope else q
    kr = rotary(k, s, dk, width) if rope else k
    expected = []
    for row in range(s):
        for head in range(dq // width):
            qi = row * dq + head * width
            offsets = [t * dk + head // (dq // dk) * width for t in range(row + 1)]
            scores = [sum(a*b for a, b in zip(qr[qi:qi+width], kr[i:i+width])) / math.sqrt(width) for i in offsets]
            weights = [math.exp(score - max(scores)) for score in scores]
            for j in range(width):
                expected.append(sum(w * v[i+j] for w, i in zip(weights, offsets)) / sum(weights))
    body = 'let rq = tensor.tg_rope(q); let rk = tensor.tg_rope(k); tensor.tg_gqa_attention(rq,rk,v)' if rope else 'tensor.tg_gqa_attention(q,k,v)'
    return dict(kind='attention', shape=[s, dq], params=[('q', s, dq, q), ('k', s, dk, k), ('v', s, dk, v)],
                body=body, expected=expected, entry='stage0_gqa_flash_decode', groups=dq//width, shared=0)


def gated():
    s, d, f = 3, 67, 7
    x, nw, gate, up = values(s*d, 5), values(d, 7), values(d*f, 11), values(d*f, 13)
    expected = []
    for row in range(s):
        r = x[row*d:(row+1)*d]
        inv = 1 / math.sqrt(sum(z*z for z in r) / d + 1e-5)
        h = [z * inv * w for z, w in zip(r, nw)]
        for col in range(f):
            g = sum(z * gate[i*f+col] for i, z in enumerate(h))
            u = sum(z * up[i*f+col] for i, z in enumerate(h))
            expected.append(g / (1 + math.exp(-g)) * u)
    # Define up before gate to exercise the non-commutative fusion.
    return dict(kind='gated', shape=[s, f], params=[('x',s,d,x), ('nw',1,d,nw), ('gate',d,f,gate), ('up',d,f,up)],
                body='let h = tensor.tg_rmsnorm(x,nw); let u = tensor.tg_matmul(h,up); let g = tensor.tg_matmul(h,gate); tensor.tg_swiglu(g,u)',
                expected=expected, entry='stage0_fused_norm_swiglu', groups=f, shared=d*4)


def standalone():
    rows, cols = 3, 7
    data = values(rows*cols, 7)
    return dict(kind='rope', shape=[rows,cols], params=[('x',rows,cols,data)], body='tensor.tg_rope(x)',
                expected=rotary(data,rows,cols,cols), entry='stage0_rope', groups=1, shared=0)


def check_hlo(mlir, name, c, directory):
    rows, cols = c["shape"]
    vmfb = mlir.with_suffix('.vmfb')
    subprocess.run(['iree-compile', mlir, '--iree-hal-target-backends=llvm-cpu', '--iree-llvmcpu-target-cpu=host', '-o', vmfb], check=True)
    inputs = [f'--input={r}x{w}xf32='+' '.join(map(str, v)) for _, r, w, v in c['params']]
    output = directory / (name + '.bin')
    output.unlink(missing_ok=True)
    subprocess.run(['iree-run-module', f'--module={vmfb}', '--device=local-task', '--function=main', *inputs,
                    f'--output=+{output}'], check=True, stdout=subprocess.DEVNULL)
    actual = struct.unpack(f'<{rows*cols}f', output.read_bytes())
    for i, (x, y) in enumerate(zip(actual, c['expected'])):
        if not math.isclose(x, y, rel_tol=2e-5, abs_tol=2e-5):
            raise ValueError(f'IREE {name}[{i}] was {x}, expected {y}')
    print(f'IREE {name}: {len(actual)} elements')


def execute(directory, args):
    compiler = args.taut.resolve()
    fixture = HERE / "bfloat_layout.taut"
    subprocess.run([compiler, "build", fixture, "-o", directory/"host", "--emit-msl", directory/"bf16.metal"], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    for opt, path in [("--emit-wgsl", "bf16.wgsl"), ("--emit-webgpu", "bf16.mjs")]:
        rejected = subprocess.run([compiler, "build", fixture, "-o", directory/"host", opt, directory/path], cwd=ROOT, capture_output=True, text=True)
        if rejected.returncode == 0 or "2-byte BFloat16" not in rejected.stderr or (directory/path).exists():
            raise AssertionError(f"BF16 export unexpectedly succeeded or lacked a layout diagnostic: {opt}")
    graph = HERE/"binary64_graph.taut"
    for cmd in [[compiler, "run", graph], [compiler, "build", graph, "-o", directory/"wide"], [directory/"wide"]]:
        result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        result.check_returncode()
        if cmd[1:2] != ["build"] and "main() => 1" not in result.stdout.splitlines():
            raise AssertionError(f"Float64 host graph: {result.stdout} {result.stderr}")
    for opt in ["--emit-cuda", "--emit-msl", "--emit-stablehlo", "--emit-wgsl", "--emit-webgpu"]:
        rejected = subprocess.run([compiler, "build", graph, "-o", directory/"wide", opt, directory/"wide.shader"], cwd=ROOT, capture_output=True, text=True)
        if rejected.returncode == 0 or "E0844" not in rejected.stderr or (directory/"wide.shader").exists():
            raise AssertionError(f"Float64 graph export failed to diagnose precision: {opt}")
    cases = []
    for name, c in [('rotated', attention(True)), ('plain', attention(False)), ('gated', gated()), ('rotary', standalone())]:
        params = ', '.join(f'{p} tensor.Matrix[{r},{cols}]' for p, r, cols, _ in c['params'])
        rows, cols = c['shape']
        src = directory / (name + '.taut')
        src.write_text(f'import std.gpu.tensor\nimport std.nn.gpu\n@gpu.graph\npub fn {name}({params}) tensor.Matrix[{rows},{cols}] {{ {c["body"]} }}\npub fn main() Int {{ 0 }}\n')
        mlir = src.with_suffix('.mlir')
        subprocess.run([args.taut.resolve(), 'build', src, '-o', directory/'host', '--emit-msl', src.with_suffix('.metal'),
                        '--emit-cuda', src.with_suffix('.cu'), '--emit-stablehlo', mlir], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
        if args.iree:
            check_hlo(mlir, name, c, directory)
        cases.append(dict(name=name, kind=c['kind'], rows=rows, cols=cols, inputs=[p[3] for p in c['params']],
                          expected=c['expected'], entry=name+'_'+c['entry'], groups=c['groups'], shared=c['shared']))
        # Use the public embedding API so the dispatch plan and shader come from the same settings.
        tile = "tile_" + name
        exports = [("msl", "metal"), ("cuda", "cu"), ("plan", "plan"), ("stablehlo", "mlir")]
        writes = [f'let _ = sys_write_file({json.dumps(str(directory/(tile+"."+ext)))}, gpu_embedded_{backend}_opt("none,+general_fusion"))' for backend, ext in exports]
        embedded = directory / ("embed_" + name + ".taut")
        embedded.write_text(src.read_text().replace("pub fn main() Int { 0 }", "pub fn main() Int {\n" + "\n".join(writes) + "\n0\n}"))
        subprocess.run([compiler, "run", embedded], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
        dispatch, = (line.split("|") for line in (directory/(tile+".plan")).read_text().splitlines() if line.startswith("DISPATCH|"))
        launch = {key: value for key, value in (field.split("=", 1) for field in dispatch[2:])}
        inputs = {p[0]: p[3] for p in c["params"]}
        entry = dict(cases[-1], name=tile, entry=dispatch[1], inputs=[inputs[i] for i in launch["args"].split(",")[:-1]],
                     grid=list(map(int, launch["tg"].split(","))), threads=int(launch["th"].split(",")[0]), shared=int(launch["smem"]))
        cases.append(entry)
        if args.iree:
            check_hlo(directory/(tile+".mlir"), tile, c, directory)
    (directory/'dense.json').write_text(json.dumps(cases))
    if args.metal:
        result = subprocess.run(['swift', HERE/'dense_stages.swift', directory])
        if result.returncode == 77 and not args.require_metal:
            return
        result.check_returncode()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--taut', type=Path, default=os.environ.get('TAUT', ROOT/'target/release/taut'))
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--iree', action='store_true')
    parser.add_argument('--metal', action='store_true')
    parser.add_argument('--require-metal', action='store_true')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        directory = (args.output_dir or Path(tmp)).resolve()
        directory.mkdir(exist_ok=True, parents=True)
        execute(directory, args)
