"""LLDB pretty-printer and inspector for Taut AOT binaries (Perceus TautObj layout).

Usage inside LLDB:
    (lldb) command script import editors/lldb_taut.py
    (lldb) taut-inspect <expr_or_addr> [--depth 3] [--max-items 16]
    (lldb) tn <expr_or_addr>

Taut AOT Perceus `TautObj` memory layout (see `crates/taut-codegen/src/llvm_aot_rt.rs`
and `crates/taut-rt/src/perceus.rs`):
    offset  0: int64_t  rc       (low 32 bits = refcount, high 32 bits = biased owner_tid; <=0 immortal/arena)
    offset  8: int64_t  tag      (0=Err..25=Weak, >=100=Enum, >=10000=Record)
    offset 16: int64_t  len      (byte length for Text/Bytes, field/element count otherwise)
    offset 24: int64_t  cap      (allocated slot/byte capacity)
    offset 32: uint64_t rc_mask  (bit i = fields[i] is an RC TautObj*; UINT64_MAX = all elements RC)
    offset 40: payload  fields[] (int64_t[len] or raw UTF-8/byte buffer for Text/Bytes)
"""

from __future__ import annotations

import shlex
import struct
from typing import Callable, Optional, Tuple

HEADER_SIZE = 40
RC_MASK_ALL = 0xFFFFFFFFFFFFFFFF

TAG_ERR = 0
TAG_OK = 1
TAG_NONE = 2
TAG_SOME = 3
TAG_LIST = 4
TAG_TEXT = 5
TAG_ASYNC_FRAME = 6
TAG_DYN = 7
TAG_CLOSURE = 8
TAG_TUPLE = 9
TAG_BYTES = 10
TAG_SLICE = 11
TAG_CSTRUCT = 12
TAG_ATOMIC = 13
TAG_MUTEX = 14
TAG_CHANNEL = 15
TAG_SIMD = 16
TAG_ARRAY = 17
TAG_CELL = 24
TAG_WEAK = 25
TAG_ENUM_BASE = 100
TAG_RECORD_BASE = 10_000

_TAG_NAMES = {
    TAG_ERR: "Err",
    TAG_OK: "Ok",
    TAG_NONE: "None",
    TAG_SOME: "Some",
    TAG_LIST: "List",
    TAG_TEXT: "Text",
    TAG_ASYNC_FRAME: "AsyncFrame",
    TAG_DYN: "Dyn",
    TAG_CLOSURE: "Closure",
    TAG_TUPLE: "Tuple",
    TAG_BYTES: "Bytes",
    TAG_SLICE: "Slice",
    TAG_CSTRUCT: "CStruct",
    TAG_ATOMIC: "Atomic",
    TAG_MUTEX: "Mutex",
    TAG_CHANNEL: "Channel",
    TAG_SIMD: "Simd",
    TAG_ARRAY: "Array",
    TAG_CELL: "Cell",
    TAG_WEAK: "Weak",
}


def tag_name(tag: int) -> str:
    if tag in _TAG_NAMES:
        return _TAG_NAMES[tag]
    if tag >= TAG_RECORD_BASE:
        return f"Record#{tag - TAG_RECORD_BASE}"
    if tag >= TAG_ENUM_BASE:
        return f"Enum#{tag - TAG_ENUM_BASE}"
    return f"UnknownTag({tag})"


def decode_rc(rc: int) -> str:
    if rc <= 0:
        return f"immortal/arena({rc})"
    refcount = rc & 0xFFFFFFFF
    owner_tid = (rc >> 32) & 0xFFFFFFFF
    if owner_tid == 0:
        return f"rc={refcount} (shared/atomic)"
    return f"rc={refcount} (biased tid={owner_tid})"


def _is_rc_slot(rc_mask: int, idx: int) -> bool:
    if rc_mask == RC_MASK_ALL:
        return True
    if idx < 64:
        return bool((rc_mask >> idx) & 1)
    return False


def format_taut_obj(
    addr: int,
    read_mem: Callable[[int, int], Optional[bytes]],
    *,
    depth: int = 2,
    max_items: int = 16,
    max_text: int = 96,
    seen: Optional[set[int]] = None,
) -> str:
    """Decode and format a `TautObj*` at `addr` using a `read_mem(address, size)` callback."""
    if addr == 0:
        return "null"
    if seen is None:
        seen = set()
    if addr in seen:
        return f"<cycle @ 0x{addr:x}>"

    hdr = read_mem(addr, HEADER_SIZE)
    if hdr is None or len(hdr) < HEADER_SIZE:
        return f"<unreadable TautObj @ 0x{addr:x}>"

    rc, tag, length, cap, rc_mask = struct.unpack("<qqqqQ", hdr)
    tname = tag_name(tag)
    rc_desc = decode_rc(rc)

    if tag == TAG_NONE:
        return f"None [{rc_desc}]"

    if tag == TAG_TEXT:
        if length < 0 or length > (1 << 30):
            return f"Text(corrupt len={length}) [{rc_desc}]"
        n = min(length, max_text)
        raw = read_mem(addr + HEADER_SIZE, n) if n > 0 else b""
        if raw is None:
            return f"Text(len={length}, <unreadable>) [{rc_desc}]"
        text = raw.decode("utf-8", errors="replace")
        suffix = "..." if length > max_text else ""
        return f'Text({text!r}{suffix}, len={length}) [{rc_desc}]'

    if tag == TAG_BYTES:
        if length < 0 or length > (1 << 30):
            return f"Bytes(corrupt len={length}) [{rc_desc}]"
        n = min(length, 32)
        raw = read_mem(addr + HEADER_SIZE, n) if n > 0 else b""
        if raw is None:
            return f"Bytes(len={length}, <unreadable>) [{rc_desc}]"
        hex_preview = " ".join(f"{b:02x}" for b in raw)
        suffix = " ..." if length > n else ""
        return f"Bytes(len={length}, [{hex_preview}{suffix}]) [{rc_desc}]"

    if length < 0 or length > 10_000_000:
        return f"{tname}(corrupt len={length}, cap={cap}) [{rc_desc}]"

    if depth <= 0:
        return f"{tname}(len={length}, cap={cap}, @0x{addr:x}) [{rc_desc}]"

    seen_next = set(seen)
    seen_next.add(addr)

    n_show = min(length, max_items)
    payload = read_mem(addr + HEADER_SIZE, n_show * 8) if n_show > 0 else b""
    if payload is None or len(payload) < n_show * 8:
        return f"{tname}(len={length}, cap={cap}, <unreadable fields>) [{rc_desc}]"

    slots = struct.unpack(f"<{n_show}q", payload) if n_show > 0 else ()
    parts = []
    for i, val in enumerate(slots):
        if _is_rc_slot(rc_mask, i) and val > 0x1000:
            parts.append(
                format_taut_obj(
                    val,
                    read_mem,
                    depth=depth - 1,
                    max_items=max_items,
                    max_text=max_text,
                    seen=seen_next,
                )
            )
        else:
            parts.append(str(val))
    if length > n_show:
        parts.append(f"... (+{length - n_show} more)")

    if tag in (TAG_SOME, TAG_OK, TAG_ERR):
        inner = ", ".join(parts)
        return f"{tname}({inner}) [{rc_desc}]"
    if tag in (TAG_LIST, TAG_ARRAY):
        return f"{tname}(len={length}, cap={cap}) [{', '.join(parts)}] [{rc_desc}]"
    if tag == TAG_TUPLE:
        return f"({', '.join(parts)}) [{rc_desc}]"
    return f"{tname}(len={length}, mask=0x{rc_mask:x}) {{{', '.join(parts)}}} [{rc_desc}]"


def _make_lldb_reader(process) -> Callable[[int, int], Optional[bytes]]:
    import lldb  # type: ignore

    def _read(address: int, size: int) -> Optional[bytes]:
        if size <= 0:
            return b""
        err = lldb.SBError()
        data = process.ReadMemory(address, size, err)
        if err.Fail() or data is None:
            return None
        return bytes(data)

    return _read


def taut_obj_summary(valobj, _internal_dict) -> str:
    """LLDB type summary callback for `TautObj` / `TautObj *`."""
    try:
        proc = valobj.GetProcess()
        if not proc or not proc.IsValid():
            return "<no process>"
        t = valobj.GetType()
        if t.IsPointerType():
            addr = valobj.GetValueAsUnsigned(0)
        else:
            addr = valobj.GetLoadAddress()
        if addr == 0 or addr == 0xFFFFFFFFFFFFFFFF:
            return "null"
        return format_taut_obj(addr, _make_lldb_reader(proc), depth=2, max_items=8)
    except Exception as exc:  # pragma: no cover - defensive LLDB boundary
        return f"<taut summary error: {exc}>"


def _parse_inspect_args(command: str) -> Tuple[str, int, int]:
    tokens = shlex.split(command)
    expr_parts = []
    depth = 3
    max_items = 16
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok == "--depth" and i + 1 < len(tokens):
            depth = max(0, int(tokens[i + 1]))
            i += 2
        elif tok == "--max-items" and i + 1 < len(tokens):
            max_items = max(1, int(tokens[i + 1]))
            i += 2
        else:
            expr_parts.append(tok)
            i += 1
    return " ".join(expr_parts), depth, max_items


def taut_inspect_command(debugger, command, result, _internal_dict) -> None:
    """LLDB command `taut-inspect <expr_or_addr> [--depth N] [--max-items M]`."""
    expr, depth, max_items = _parse_inspect_args(command)
    if not expr:
        result.SetError("usage: taut-inspect <expr_or_addr> [--depth N] [--max-items M]")
        return

    target = debugger.GetSelectedTarget()
    process = target.GetProcess() if target else None
    if not process or not process.IsValid():
        result.SetError("taut-inspect: no active process")
        return

    frame = process.GetSelectedThread().GetSelectedFrame()
    val = frame.EvaluateExpression(expr) if frame and frame.IsValid() else None
    if val is not None and val.IsValid() and val.GetError().Success():
        addr = val.GetValueAsUnsigned(0)
    else:
        try:
            addr = int(expr, 0)
        except ValueError:
            err_msg = val.GetError().GetCString() if val else "unable to evaluate expression"
            result.SetError(f"taut-inspect: failed to evaluate '{expr}': {err_msg}")
            return

    summary = format_taut_obj(
        addr,
        _make_lldb_reader(process),
        depth=depth,
        max_items=max_items,
    )
    result.AppendMessage(f"0x{addr:x}: {summary}")


def __lldb_init_module(debugger, _internal_dict) -> None:
    debugger.HandleCommand(
        "command script add -f lldb_taut.taut_inspect_command taut-inspect"
    )
    debugger.HandleCommand(
        "command script add -f lldb_taut.taut_inspect_command tn"
    )
    debugger.HandleCommand(
        'type summary add -F lldb_taut.taut_obj_summary -x "^TautObj(\\s*\\*)?$" -w taut'
    )
    debugger.HandleCommand("type category enable taut")
    print("[taut] Loaded LLDB pretty-printers (`taut-inspect` / `tn`, TautObj* summaries).")


def _self_test() -> None:
    """Offline smoke test verifying Perceus TautObj decoding without LLDB."""
    mem: dict[int, bytes] = {}
    text_addr = 0x10000
    text_bytes = b"hello taut"
    mem[text_addr] = struct.pack("<qqqqQ", (1 << 32) | 1, TAG_TEXT, len(text_bytes), 16, 0) + text_bytes

    list_addr = 0x20000
    mem[list_addr] = struct.pack("<qqqqQ", 2, TAG_LIST, 2, 4, RC_MASK_ALL) + struct.pack("<qq", text_addr, text_addr)

    bytes_addr = 0x30000
    raw = bytes([0xDE, 0xAD, 0xBE, 0xEF])
    mem[bytes_addr] = struct.pack("<qqqqQ", -1, TAG_BYTES, len(raw), 8, 0) + raw

    def reader(addr: int, size: int) -> Optional[bytes]:
        for base, buf in mem.items():
            if base <= addr and addr + size <= base + len(buf):
                off = addr - base
                return buf[off : off + size]
        return None

    out_text = format_taut_obj(text_addr, reader)
    assert "'hello taut'" in out_text and "biased tid=1" in out_text, out_text

    out_list = format_taut_obj(list_addr, reader)
    assert "List(len=2, cap=4)" in out_list and "'hello taut'" in out_list and "shared/atomic" in out_list, out_list

    out_bytes = format_taut_obj(bytes_addr, reader)
    assert "de ad be ef" in out_bytes and "immortal/arena(-1)" in out_bytes, out_bytes


if __name__ == "__main__":
    _self_test()
    print("lldb_taut.py self-test OK")
