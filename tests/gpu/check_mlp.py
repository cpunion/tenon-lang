"""Run identical Tenon sources in JIT and AOT. Use --expect cuda for NVIDIA acceptance."""

import argparse
import os
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--expect", choices=["cpu", "metal", "cuda", "auto"], required=True
    )
    parser.add_argument("--tenon", type=Path, default=ROOT / "target/release/tenon")
    args = parser.parse_args()
    cli = args.tenon.resolve()
    env = dict(
        os.environ, TENON_PRINT_STATS="1", TENON_NO_CACHE="1", TENON_NO_DISK_CACHE="1"
    )
    with tempfile.TemporaryDirectory() as tmp:
        for name in ["linear_relu", "two_layer_mlp"]:
            src = ROOT / "examples/gpu" / (name + ".tn")
            binary = Path(tmp) / name
            jit = subprocess.check_output(
                [cli, "run", src], cwd=ROOT, text=True, env=env
            )
            subprocess.run(
                [cli, "build", src, "--opt", "O2", "-o", binary],
                cwd=ROOT,
                env=env,
                check=True,
            )
            aot = subprocess.check_output([binary], env=env, text=True)
            observed = []
            for label, out in [("JIT", jit), ("AOT", aot)]:
                result = [
                    int(line) for line in out.splitlines() if line in ("0", "1", "2")
                ]
                if (
                    len(result) != 1
                    or "main() => 0" not in out
                    or "live_objects=0" not in out
                ):
                    raise RuntimeError(f"{name} {label}: {out}")
                actual = ["cpu", "metal", "cuda"][result[0]]
                if args.expect not in ("auto", actual):
                    raise RuntimeError(
                        f"{name} {label}: expected {args.expect}, got {actual}"
                    )
                observed.append(actual)
                print(
                    f"{name} {label}: {actual}; numerical oracle, strict policy and RC passed"
                )
            if observed[0] != observed[1]:
                raise RuntimeError(f"backend mismatch: {observed}")


if __name__ == "__main__":
    main()
