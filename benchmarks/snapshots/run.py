"""Build once, rotate fresh processes; nearest-rank latency per mode, including timer overhead."""
import argparse
import json
import math
import os
import platform
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODES = ("unique", "mixed", "shared")
N = 32768


def trial(binary, mode):
    env = dict(os.environ, TENON_SNAPSHOT_MODE=mode, TENON_PRINT_STATS="1")
    output = subprocess.check_output([binary], env=env, text=True)
    values = [int(s) for s in output.splitlines() if s.isdecimal()]
    assert len(values) == N + 1 and values[0] == 262144, output[-300:]
    stats = re.search(r"cow_clones=(\d+), live_objects=(\d+)", output)
    clones, live = map(int, stats.groups())
    assert clones == {"mixed": N // 16, "unique": 0, "shared": N}[mode] and live == 0
    return sorted(values[1:]), clones


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tenon", default=str(ROOT / "target/release/tenon"))
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--output", type=Path)
    opts = parser.parse_args()
    if opts.rounds < 1:
        parser.error("--rounds must be positive")
    result = {"platform": platform.platform(), "arch": platform.machine(), "levels": 4096,
              "updates_per_trial": N, "checksum": 262144, "opt": "O3", "trials": []}
    with tempfile.TemporaryDirectory() as directory:
        binary = Path(directory) / "snapshot"
        subprocess.run([opts.tenon, "build", str(Path(__file__).with_name("update.tn")), "--opt", "O3",
                        "-o", binary], cwd=ROOT, check=True)
        for r in range(opts.rounds):
            for mode in MODES[r % 3:] + MODES[:r % 3]:
                samples, clones = trial(binary, mode)
                qs = {name: samples[math.ceil(N * q) - 1] for name, q in
                      [("p50_ns", .5), ("p99_ns", .99), ("p999_ns", .999)]}
                result["trials"].append(dict(round=r+1, mode=mode, cow_clones=clones, live_objects=0, **qs))
    document = json.dumps(result, indent=2)
    if opts.output:
        opts.output.write_text(document + "\n")
    print(document)


if __name__ == "__main__":
    main()
