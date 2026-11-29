"""Cold first call and warm end-to-end inference. Rotate mode order across fresh processes."""

import argparse
import json
import os
import platform
import statistics
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tenon", type=Path, default=ROOT / "target/release/tenon")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=5)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("rounds must be positive")
    runs = []
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp) / "model"
        subprocess.run(
            [
                args.tenon.resolve(),
                "build",
                HERE / "model.tn",
                "--opt",
                "O3",
                "-o",
                binary,
            ],
            check=True,
        )
        for r in range(args.rounds):
            for n in [4, 16, 32, 64, 128, 256]:
                for layers in [1, 2]:
                    for backend in ["cpu", "gpu"] if r % 2 == 0 else ["gpu", "cpu"]:
                        env = dict(
                            os.environ,
                            TENON_MLP_SIZE=str(n),
                            TENON_MLP_LAYERS=str(layers),
                            TENON_MLP_DEVICE=backend,
                            TENON_PRINT_STATS="1",
                        )
                        out = subprocess.check_output([binary], text=True, env=env)
                        ns = [
                            int(line) for line in out.splitlines() if line.isdecimal()
                        ]
                        if len(ns) != 8 or "live_objects=0" not in out:
                            raise RuntimeError(out)
                        runs.append(
                            dict(
                                round=r + 1,
                                n=n,
                                layers=layers,
                                backend=backend,
                                first_ns=ns[0],
                                warm_ns=ns[1:],
                            )
                        )
    args.output.write_text(
        json.dumps(dict(platform=platform.platform(), trials=runs), indent=2) + "\n"
    )
    for layers in [1, 2]:
        for n in [4, 16, 32, 64, 128, 256]:
            row = []
            for mode in ["cpu", "gpu"]:
                trials = [
                    t
                    for t in runs
                    if (t["layers"], t["n"], t["backend"]) == (layers, n, mode)
                ]
                row += [
                    round(statistics.median(t["first_ns"] for t in trials) / 1000, 1),
                    round(
                        statistics.median(
                            statistics.median(t["warm_ns"]) for t in trials
                        )
                        / 1000,
                        1,
                    ),
                ]
            print(layers, n, *row)


if __name__ == "__main__":
    main()
