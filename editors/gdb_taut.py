"""GDB pretty-printer and inspector for Taut AOT binaries (Perceus TautObj layout).

Usage inside GDB (Linux / ELF / DWARF):
    (gdb) source editors/gdb_taut.py
    (gdb) taut-inspect <expr_or_addr> [--depth 3] [--max-items 16]
    (gdb) tn <expr_or_addr>

Taut AOT Perceus `TautObj` memory layout (see `crates/taut-llvm/src/llvm_aot_rt.rs`
and `crates/taut-rt/src/perceus.rs`):
    offset  0: int64_t  rc       (low 32 bits = refcount, high 32 bits = biased owner_tid; <=0 immortal/arena)
    offset  8: int64_t  tag      (0=Err..25=Weak, >=100=Enum, >=10000=Record)
    offset 16: int64_t  len      (byte length for Text/Bytes, field/element count otherwise)
    offset 24: int64_t  cap      (allocated slot/byte capacity)
    offset 32: uint64_t rc_mask  (bit i = fields[i] is an RC TautObj*; UINT64_MAX = all elements RC;
                                  UINT64_MAX-1 = overflow bitmap pointer stored at fields[len])
    offset 40: payload  fields[] (int64_t[len] or raw UTF-8/byte buffer for Text/Bytes)
"""

from __future__ import annotations

import shlex
import struct
from typing import Callable, Optional, Tuple

HEADER_SIZE = 40
RC_MASK_ALL = 0xFFFFFFFFFFFFFFFF
RC_MASK_OVERFLOW = 0xFFFFFFFFFFFFFFFE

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


def _read_overflow_bitmap(
    addr: int,
    length: int,
    read_mem: Callable[[int, int], Optional[bytes]],
) -> Optional[Tuple[int, ...]]:
    """Reads the static `*const u64` overflow RC bitmap pointed to by `fields[length]`."""
    ptr_raw = read_mem(addr + HEADER_SIZE + length * 8, 8)
    if ptr_raw is None or len(ptr_raw) < 8:
        return None
    (bitmap_ptr,) = struct.unpack("<Q", ptr_raw)
    if bitmap_ptr == 0:
        return None
    n_words = (length + 63) // 64
    words_raw = read_mem(bitmap_ptr, n_words * 8)
    if words_raw is None or len(words_raw) < n_words * 8:
        return None
    return struct.unpack(f"<{n_words}Q", words_raw)


def _is_rc_slot(
    rc_mask: int,
    idx: int,
    overflow_words: Optional[Tuple[int, ...]] = None,
) -> bool:
    if rc_mask == RC_MASK_ALL:
        return True
    if rc_mask == RC_MASK_OVERFLOW:
        if overflow_words is None:
            return False
        word = idx // 64
        if word >= len(overflow_words):
            return False
        return bool((overflow_words[word] >> (idx % 64)) & 1)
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
        return f"Text({text!r}{suffix}, len={length}) [{rc_desc}]"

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

    overflow_words = (
        _read_overflow_bitmap(addr, length, read_mem)
        if rc_mask == RC_MASK_OVERFLOW
        else None
    )
    slots = struct.unpack(f"<{n_show}q", payload) if n_show > 0 else ()
    parts = []
    for i, val in enumerate(slots):
        if _is_rc_slot(rc_mask, i, overflow_words) and val > 0x1000:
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
    mask_desc = "overflow" if rc_mask == RC_MASK_OVERFLOW else f"0x{rc_mask:x}"
    return f"{tname}(len={length}, mask={mask_desc}) {{{', '.join(parts)}}} [{rc_desc}]"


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


try:
    import gdb  # type: ignore
    import gdb.printing  # type: ignore

    def _make_gdb_reader(inferior) -> Callable[[int, int], Optional[bytes]]:
        def _read(address: int, size: int) -> Optional[bytes]:
            if size <= 0:
                return b""
            try:
                mem = inferior.read_memory(address, size)
                return bytes(mem)
            except gdb.MemoryError:
                return None

        return _read

    class TautObjPrinter:
        """GDB pretty-printer for `TautObj` / `TautObj *`."""

        def __init__(self, val):
            self.val = val

        def to_string(self) -> str:
            try:
                inf = gdb.selected_inferior()
                if inf is None or not inf.is_valid():
                    return "<no inferior>"
                t = self.val.type.strip_typedefs()
                if t.code == gdb.TYPE_CODE_PTR:
                    addr = int(self.val)
                else:
                    addr = int(self.val.address) if self.val.address is not None else 0
                if addr == 0:
                    return "null"
                return format_taut_obj(addr, _make_gdb_reader(inf), depth=2, max_items=8)
            except Exception as exc:  # pragma: no cover
                return f"<taut gdb summary error: {exc}>"

    class TautObjSubPrettyPrinter(gdb.printing.PrettyPrinter):
        def __init__(self):
            super().__init__("taut")

        def __call__(self, val):
            t = val.type.strip_typedefs()
            if t.code == gdb.TYPE_CODE_PTR:
                target = t.target().strip_typedefs()
                if target.name == "TautObj" or target.tag == "TautObj":
                    return TautObjPrinter(val)
            elif t.name == "TautObj" or t.tag == "TautObj":
                return TautObjPrinter(val)
            return None

    class TautInspectCommand(gdb.Command):
        """Inspect a Taut Perceus TautObj* pointer: `taut-inspect <expr_or_addr> [--depth N] [--max-items M]`."""

        def __init__(self, name: str):
            super().__init__(name, gdb.COMMAND_DATA)

        def invoke(self, arg: str, _from_tty: bool) -> None:
            expr, depth, max_items = _parse_inspect_args(arg)
            if not expr:
                print("usage: taut-inspect <expr_or_addr> [--depth N] [--max-items M]")
                return
            inf = gdb.selected_inferior()
            if inf is None or not inf.is_valid():
                print("taut-inspect: no active inferior")
                return
            try:
                addr = int(gdb.parse_and_eval(expr))
            except Exception:
                try:
                    addr = int(expr, 0)
                except ValueError as exc:
                    print(f"taut-inspect: failed to evaluate '{expr}': {exc}")
                    return
            summary = format_taut_obj(
                addr, _make_gdb_reader(inf), depth=depth, max_items=max_items
            )
            print(f"0x{addr:x}: {summary}")

    gdb.printing.register_pretty_printer(None, TautObjSubPrettyPrinter(), replace=True)
    TautInspectCommand("taut-inspect")
    TautInspectCommand("taut")
    print("[taut] Loaded GDB pretty-printers (`taut-inspect` / `tn`, TautObj* summaries).")
except ImportError:
    pass


def _self_test() -> None:
    """Offline smoke test verifying Perceus TautObj decoding without GDB."""
    mem: dict[int, bytes] = {}
    text_addr = 0x10000
    text_bytes = b"hello taut gdb"
    mem[text_addr] = (
        struct.pack("<qqqqQ", (2 << 32) | 1, TAG_TEXT, len(text_bytes), 24, 0)
        + text_bytes
    )

    rec_addr = 0x20000
    mem[rec_addr] = struct.pack(
        "<qqqqQ", 1, TAG_RECORD_BASE + 7, 2, 2, 0b01
    ) + struct.pack("<qq", text_addr, 42)

    bytes_addr = 0x30000
    raw = bytes([0xCA, 0xFE, 0xBA, 0xBE])
    mem[bytes_addr] = struct.pack("<qqqqQ", -1, TAG_BYTES, len(raw), 8, 0) + raw

    def reader(addr: int, size: int) -> Optional[bytes]:
        for base, buf in mem.items():
            if base <= addr and addr + size <= base + len(buf):
                off = addr - base
                return buf[off : off + size]
        return None

    out_text = format_taut_obj(text_addr, reader)
    assert "'hello taut gdb'" in out_text and "biased tid=2" in out_text, out_text

    out_rec = format_taut_obj(rec_addr, reader)
    assert "Record#7" in out_rec and "'hello taut gdb'" in out_rec and "42" in out_rec, out_rec

    out_bytes = format_taut_obj(bytes_addr, reader)
    assert "ca fe ba be" in out_bytes and "immortal/arena(-1)" in out_bytes, out_bytes

    # 70-field overflow RC bitmap record check
    bitmap_addr = 0x40000
    mem[bitmap_addr] = struct.pack("<QQ", 1 << 0, 1 << (64 - 64))
    wide_addr = 0x50000
    wide_fields = [i for i in range(70)]
    wide_fields[0] = text_addr
    wide_fields[64] = text_addr
    mem[wide_addr] = (
        struct.pack("<qqqqQ", 1, TAG_RECORD_BASE + 12, 70, 71, RC_MASK_OVERFLOW)
        + struct.pack("<70q", *wide_fields)
        + struct.pack("<Q", bitmap_addr)
    )
    out_wide = format_taut_obj(wide_addr, reader, max_items=70)
    assert "Record#12(len=70, mask=overflow)" in out_wide, out_wide
    assert out_wide.count("'hello taut gdb'") == 2, out_wide


if __name__ == "__main__":
    _self_test()
    print("gdb_taut.py self-test OK")
