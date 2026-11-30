"""Exercise the emitted Float32 QKV stage on a CUDA device with CuPy installed."""
import argparse
import subprocess
import tempfile
from pathlib import Path

import cupy as cp
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tenon", default="target/release/tenon", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        source = Path(temp) / "qkv.cu"
        fixture = Path(__file__).with_name("metal_qkv.tn")
        subprocess.run([args.tenon.resolve(), "build", fixture, "--emit-cuda", source,
                        "-o", Path(temp) / "qkv"], check=True)
        module = cp.RawModule(code=source.read_text())
        project = module.get_function("project_qkv_stage0_fused_norm_qkv")

    rows, features, outputs = 3, 67, 4
    i = np.arange(rows * features)
    x = ((i * 7 + 3) % 17 - 8).reshape(rows, features) * np.array([[0.001], [3], [0]])
    x = x.astype(np.float32)
    nw = (((np.arange(features) * 3) % 9 - 4) * 0.25).astype(np.float32)
    w = (((np.arange(outputs * features) * 5) % 13 - 6) * 0.125).astype(np.float32).reshape(outputs, features)
    reference = x.astype(np.float64)
    expected = ((reference / np.sqrt((reference**2).mean(axis=1, keepdims=True) + 1e-5)) * nw) @ w.T
    inputs = tuple(cp.asarray(data) for data in (x, nw, w))
    for threads in (32, 37, 128):
        warps = (threads + 31) // 32
        result = cp.full((rows + 1) * (outputs + 2 * warps), np.nan, dtype=cp.float32)
        project(((outputs + warps - 1) // warps + 1, rows + 1), (threads,),
                (*inputs, result, np.float32(np.nan)))
        actual = cp.asnumpy(result)
        np.testing.assert_allclose(actual[:expected.size].reshape(expected.shape), expected,
                                   rtol=1e-5, atol=1e-5, equal_nan=False)
        if not np.isnan(actual[expected.size:]).all():
            raise AssertionError("unexpected write past the QKV output")
    print("CUDA QKV matched all 12 projections at 32, 37 and 128 threads per block")


if __name__ == "__main__":
    main()
