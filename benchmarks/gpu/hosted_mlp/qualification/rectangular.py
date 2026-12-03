"""Print the seeded, CUDA-required two-layer cases used for NVIDIA qualification."""

from pathlib import Path
from random import Random


ROOT = Path(__file__).resolve().parents[4]
SHAPES = [(1, 1, 1, 1), (3, 7, 2, 5), (7, 2, 9, 4), (2, 4, 7, 11),
          (5, 3, 4, 7), (2, 3, 2, 1), (4, 3, 5, 2), (3, 5, 7, 6)]


def dense(inputs, weights, bias):
    # Quarter-integer inputs keep both layers exactly representable in FP32.
    return [
        [
            max(0.0, sum(x * y for x, y in zip(row, col)) + bias[i % len(bias)][j])
            for j, col in enumerate(zip(*weights))
        ]
        for i, row in enumerate(inputs)
    ]


def literal(matrix):
    values = (f"{x:.8f} as Float32" for row in matrix for x in row)
    return "[" + ", ".join(values) + "]"


def main():
    rng = Random(7491)

    def matrix(rows, cols):
        return [[rng.randrange(-8, 9) / 4 for _ in range(cols)] for _ in range(rows)]

    model = (ROOT / "examples/gpu/two_layer_mlp.taut").read_text().split("pub fn main()")[0]
    cases = []
    for i, (m, k, h, n) in enumerate(SHAPES):
        a, w = matrix(m, k), matrix(k, h)
        b = matrix(1 if i % 2 == 0 else m, h)
        v, c = matrix(h, n), matrix(1 if i % 4 <= 1 else m, n)
        expected = dense(dense(a, w, b), v, c)
        lines = [f"fn case_{i}() Bool {{"]
        for name, data in zip(("a", "w", "b", "v", "c"), (a, w, b, v, c)):
            lines.append(f"let {name} = tensor2d_from_data({len(data)}, {len(data[0])}, {literal(data)})")
        lines.extend([
            "let output = model(a,w,b,v,c)",
            f"let expected List[Float32] = {literal(expected)}",
            "let ran = match gpu_last_linear_relu_trace() { Some(trace) => match trace.actual_backend { "
            "CudaBackend => trace.fused_passes == 2 _ => false } None => false }",
            "var i=0",
            "while i < len(expected) { if output.data[i] != expected[i] { return false }; i += 1 }",
            "ran",
            "}",
        ])
        cases.append("\n".join(lines))
    checks = " && ".join(f"case_{i}()" for i in range(len(SHAPES)))
    cases.append(f"pub fn main() Int {{ if {checks} {{ 0 }} else {{ 1 }} }}")
    print(model + "\n".join(cases), end="")


if __name__ == "__main__":
    main()
