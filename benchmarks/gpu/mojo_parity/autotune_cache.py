#!/usr/bin/env python3
"""Persistent hardware autotune cache for Taut Tile-IR GPU schedules.

Stores winning physical-hardware schedule telemetry in `~/.cache/taut/gpu_autotune_v1.json`
(overridable via `TAUT_GPU_AUTOTUNE_CACHE`), keyed by:
    (device_name, kernel, shape, tile_ir_version)
"""

from __future__ import annotations

import datetime as dt
import json
import os
import sys
from pathlib import Path
from typing import Any

TILE_IR_CACHE_VERSION = "tile-ir-v1"


def default_cache_path() -> Path:
    env = os.environ.get("TAUT_GPU_AUTOTUNE_CACHE")
    if env:
        return Path(env).expanduser()
    taut_cache = os.environ.get("TAUT_CACHE_DIR")
    if taut_cache and taut_cache.strip():
        return Path(taut_cache).expanduser() / "gpu" / "gpu_autotune_v1.json"
    xdg = os.environ.get("XDG_CACHE_HOME")
    if xdg and xdg.strip():
        return Path(xdg).expanduser() / "taut" / "gpu" / "gpu_autotune_v1.json"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "taut" / "gpu" / "gpu_autotune_v1.json"
    return Path.home() / ".cache" / "taut" / "gpu" / "gpu_autotune_v1.json"


def make_cache_key(device: str, kernel: str, shape: str, version: str = TILE_IR_CACHE_VERSION) -> str:
    return f"{device}|{kernel}|{shape}|{version}"


def load_cache(path: Path | None = None) -> dict[str, Any]:
    p = path or default_cache_path()
    if not p.exists():
        return {"format": "taut-gpu-autotune-cache-v1", "entries": {}}
    try:
        data = json.loads(p.read_text())
        if isinstance(data, dict) and isinstance(data.get("entries"), dict):
            return data
    except Exception:
        pass
    return {"format": "taut-gpu-autotune-cache-v1", "entries": {}}


def lookup_cache(
    device: str,
    kernel: str,
    shape: str,
    *,
    path: Path | None = None,
    version: str = TILE_IR_CACHE_VERSION,
) -> dict[str, Any] | None:
    data = load_cache(path)
    return data["entries"].get(make_cache_key(device, kernel, shape, version))


def store_cache(
    device: str,
    kernel: str,
    shape: str,
    entry: dict[str, Any],
    *,
    path: Path | None = None,
    version: str = TILE_IR_CACHE_VERSION,
) -> Path:
    p = path or default_cache_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    data = load_cache(p)
    payload = dict(entry)
    payload["device"] = device
    payload["kernel"] = kernel
    payload["shape"] = shape
    payload["tile_ir_version"] = version
    payload["updated_utc"] = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()
    data["entries"][make_cache_key(device, kernel, shape, version)] = payload
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    tmp.replace(p)
    return p
