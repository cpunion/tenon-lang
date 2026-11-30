"""Run precompiled <name>.ptx and dense.json fixtures using only the CUDA driver."""
import ctypes as C
import json
import math
import sys
from pathlib import Path


def main(directory):
    cuda = C.CDLL("libcuda.so.1")
    ptr, size, u32 = C.c_void_p, C.c_size_t, C.c_uint

    def call(name, *args):
        code = getattr(cuda, name)(*args)
        if code:
            error = C.c_char_p()
            cuda.cuGetErrorString(code, C.byref(error))
            raise RuntimeError(f"{name}: {code} {error.value!r}")

    call("cuInit", 0)
    device, context = C.c_int(), ptr()
    call("cuDeviceGet", C.byref(device), 0)
    name = C.create_string_buffer(128)
    call("cuDeviceGetName", name, len(name), device)
    call("cuCtxCreate_v2", C.byref(context), 0, device)
    print("CUDA device", name.value.decode(), flush=True)
    try:
        for fixture in json.loads((directory/"dense.json").read_text()):
            module, function = ptr(), ptr()
            call("cuModuleLoad", C.byref(module), str(directory/(fixture["name"]+".ptx")).encode())
            call("cuModuleGetFunction", C.byref(function), module, fixture["entry"].encode())
            allocations = []

            def upload(values):
                data = (C.c_float * len(values))(*values)
                dest = ptr()
                call("cuMemAlloc_v2", C.byref(dest), size(C.sizeof(data)))
                allocations.append(dest)
                call("cuMemcpyHtoD_v2", dest, data, size(C.sizeof(data)))
                return dest

            expected = fixture["expected"]
            inputs = [upload(data) for data in fixture["inputs"]]
            guards = [math.nan] * (len(expected) + 512)
            output = upload(guards)
            tile = "grid" in fixture
            for threads in (32, 37, 128):
                for pos in ([0, 1, fixture["rows"]] if fixture["kind"] == "attention" and not tile else [0]):
                    reset = (C.c_float * len(guards))(*guards)
                    call("cuMemcpyHtoD_v2", output, reset, size(C.sizeof(reset)))
                    args = [*inputs, output]
                    if fixture["kind"] == "attention" and not tile:
                        args.append(u32(pos))
                    if fixture["kind"] == "qkv":
                        args.append(C.c_float(math.nan))
                    params = (ptr * len(args))(*(C.addressof(a) for a in args))
                    nx = fixture["groups"] if fixture["kind"] != "rope" else math.ceil(len(expected) / threads)
                    ny = 1 if fixture["kind"] == "rope" or pos else fixture["rows"] + 1
                    if tile and fixture["kind"] == "attention":
                        nx, ny = fixture["rows"], fixture["groups"] + 1
                    call("cuLaunchKernel", function, nx+1, ny, 1, threads, 1, 1, fixture["shared"], ptr(), params, ptr())
                    call("cuCtxSynchronize")
                    call("cuMemcpyDtoH_v2", reset, output, size(C.sizeof(reset)))
                    for i, x in enumerate(reset):
                        if i >= len(expected) or (pos and i//fixture["cols"] != pos):
                            if not math.isnan(x):
                                raise AssertionError(f"{fixture['name']} overwrote guard {i}")
                        elif not math.isclose(x, expected[i], rel_tol=2e-5, abs_tol=2e-5):
                            raise AssertionError(f"{fixture['name']} at {i}/{threads}/{pos}: {x} expected {expected[i]}")
            for dest in allocations:
                call("cuMemFree_v2", dest)
            call("cuModuleUnload", module)
            print(f"{fixture['name']}: {len(expected)} elements passed at 32, 37 and 128 threads", flush=True)
    finally:
        call("cuCtxDestroy_v2", context)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
