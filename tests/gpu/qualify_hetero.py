#!/usr/bin/env python3
"""Heterogeneous GPU/Accelerator Qualification Receipt Collector.

Probes physical AMD ROCm, Intel/Mesa Vulkan, Multi-GPU NVIDIA CUDA, and Google TPU
devices on the current host and emits a structured JSON receipt. Never fabricates
hardware results: missing physical accelerators are honestly marked `unavailable`.
"""

import json
import os
import platform
import shutil
import subprocess
import sys
import time


def run_probe(cmd):
    exe = shutil.which(cmd[0])
    if not exe:
        return None
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT, timeout=10, text=True)
        return out.strip()
    except Exception as e:
        return f"error: {e}"


def main():
    receipt = {
        "format": "taut-hetero-device-qualification-v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": {
            "os": platform.system(),
            "arch": platform.machine(),
            "release": platform.release(),
        },
        "devices": {},
    }

    # 1. NVIDIA CUDA / Multi-GPU probe
    nv = run_probe(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"])
    if nv and not nv.startswith("error:"):
        gpus = [line.strip() for line in nv.splitlines() if line.strip()]
        receipt["devices"]["nvidia_cuda"] = {
            "status": "available",
            "gpu_count": len(gpus),
            "gpus": gpus,
            "multi_gpu_ready": len(gpus) >= 2,
        }
    else:
        receipt["devices"]["nvidia_cuda"] = {"status": "unavailable"}

    # 2. AMD ROCm probe
    rocm = run_probe(["rocminfo"])
    if rocm and not rocm.startswith("error:"):
        agents = [l.strip() for l in rocm.splitlines() if "Marketing Name:" in l]
        receipt["devices"]["amd_rocm"] = {"status": "available", "agents": agents[:8]}
    else:
        receipt["devices"]["amd_rocm"] = {"status": "unavailable"}

    # 3. Vulkan (Intel / AMD / NVIDIA / MoltenVK / Lavapipe) probe
    vk = run_probe(["vulkaninfo", "--summary"])
    if vk and not vk.startswith("error:"):
        names = [l.strip() for l in vk.splitlines() if "deviceName" in l]
        receipt["devices"]["vulkan"] = {"status": "available", "adapters": names[:8]}
    else:
        receipt["devices"]["vulkan"] = {"status": "unavailable"}

    # 4. Google TPU probe
    tpu_env = os.environ.get("TPU_NAME") or os.environ.get("CLOUD_TPU_TASK_ID")
    if tpu_env:
        receipt["devices"]["google_tpu"] = {"status": "available", "tpu": tpu_env}
    else:
        receipt["devices"]["google_tpu"] = {"status": "unavailable"}

    text = json.dumps(receipt, indent=2)
    if len(sys.argv) > 1 and sys.argv[1] == "--out" and len(sys.argv) > 2:
        with open(sys.argv[2], "w", encoding="utf-8") as f:
            f.write(text + "\n")
    else:
        print(text)


if __name__ == "__main__":
    main()
