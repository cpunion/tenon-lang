//! Zero-dependency Systems Programming Runtime Primitives (S1 + S2 + S3):
//! - Compact 1-byte-per-element `Bytes` + zero-copy RC-backed `BytesSlice` + endian I/O
//! - `@ffi.repr(C)` / `@ffi.packed` / `union` raw byte buffers & raw memory ops + C string interop
//! - Bit intrinsics, overflow trap, `Float32` formatting/parsing
//! - Real OS threads, explicit-ordering `AtomicInt`, `Mutex[T]`, MPMC `Channel[T]`
//! - Non-blocking TCP sockets (`TcpListener` / `TcpStream`)
//! - SIMD 4-lane/16-lane vector operations (`Float32x4`, `Float64x4`, `Int32x4`, `Int64x4`, `UInt8x16`)
//! - Dynamic `dlsym` lookup for JIT `extern "C"` calls

use crate::perceus::{
    ObjHeader, RC_MASK_ALL, TAG_ATOMIC, TAG_BYTES, TAG_CHANNEL, TAG_CSTRUCT, TAG_LIST, TAG_MUTEX,
    TAG_NONE, TAG_SIMD, TAG_SLICE, TAG_SOME, TAG_TEXT, fields_ptr, make_text, make_text_bytes,
    read_text, read_text_bytes, taut_rc_alloc, taut_rc_dec, taut_rc_ensure_unique,
    taut_rc_inc, taut_rc_set_rc_mask,
};
use std::alloc::{Layout, alloc, dealloc};
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, VecDeque};
use std::ffi::{CStr, c_char};
#[cfg(unix)]
use std::ffi::{CString, c_void};
use std::io::{ErrorKind, Read, Write};
use std::net::{TcpListener, TcpStream, ToSocketAddrs, UdpSocket};
#[cfg(unix)]
use std::os::fd::AsRawFd;
#[cfg(unix)]
use std::os::unix::net::{UnixListener, UnixStream};
#[cfg(windows)]
use std::os::windows::io::AsRawSocket;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

// =========================================================================
// 0. Dynamic C Symbol Lookup (for Cranelift JIT `extern "C"` interop)
// =========================================================================

#[cfg(unix)]
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: std::ffi::c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

#[cfg(unix)]
static DLOPEN_CACHE: OnceLock<Mutex<BTreeMap<String, usize>>> = OnceLock::new();

#[cfg(unix)]
fn dlopen_cached(lib_name: &str) -> Option<*mut c_void> {
    let cache = DLOPEN_CACHE.get_or_init(|| Mutex::new(BTreeMap::new()));
    if let Ok(guard) = cache.lock() {
        if let Some(&addr) = guard.get(lib_name) {
            return if addr == 0 { None } else { Some(addr as *mut c_void) };
        }
    }
    let mut candidates: Vec<String> = Vec::new();
    if lib_name.contains('/') || lib_name.contains(".so") || lib_name.contains(".dylib") {
        candidates.push(lib_name.to_string());
    } else {
        #[cfg(target_os = "macos")]
        {
            candidates.push(format!("lib{}.dylib", lib_name));
            candidates.push(format!("/usr/lib/lib{}.dylib", lib_name));
            candidates.push(format!("/opt/homebrew/lib/lib{}.dylib", lib_name));
            candidates.push(format!("/usr/local/lib/lib{}.dylib", lib_name));
        }
        #[cfg(not(target_os = "macos"))]
        {
            candidates.push(format!("lib{}.so", lib_name));
            candidates.push(format!("lib{}.so.0", lib_name));
            candidates.push(format!("lib{}.so.1", lib_name));
            candidates.push(format!("lib{}.so.3", lib_name));
            candidates.push(format!("lib{}.so.4", lib_name));
            candidates.push(format!("lib{}.so.1.1", lib_name));
            candidates.push(format!("lib{}.so.6", lib_name));
        }
    }
    // RTLD_LAZY = 1 on both Linux and macOS; RTLD_LOCAL = 0 on Linux, 4 on macOS.
    #[cfg(target_os = "macos")]
    let flags: std::ffi::c_int = 0x1 | 0x4;
    #[cfg(not(target_os = "macos"))]
    let flags: std::ffi::c_int = 0x1;

    let mut opened: *mut c_void = std::ptr::null_mut();
    for cand in &candidates {
        if let Ok(cpath) = CString::new(cand.as_str()) {
            let h = unsafe { dlopen(cpath.as_ptr(), flags) };
            if !h.is_null() {
                opened = h;
                break;
            }
        }
    }
    if let Ok(mut guard) = cache.lock() {
        guard.insert(lib_name.to_string(), opened as usize);
    }
    if opened.is_null() {
        None
    } else {
        Some(opened)
    }
}

/// Resolve a C ABI symbol from the current process / loaded dynamic libraries (libc, libm, etc.).
pub fn lookup_c_symbol(name: &str) -> Option<*const u8> {
    lookup_c_symbol_with_lib(name, None)
}

/// Resolve a C ABI symbol, lazily `dlopen`-ing `@ffi.link("<lib>")` shared libraries when the symbol
/// is not already linked into the host executable (e.g. `libsqlite3.so.0` on Linux CI).
pub fn lookup_c_symbol_with_lib(name: &str, link_lib: Option<&str>) -> Option<*const u8> {
    #[cfg(unix)]
    {
        let cstr = CString::new(name).ok()?;
        #[cfg(target_os = "macos")]
        let rtld_default = (-2isize) as *mut c_void;
        #[cfg(not(target_os = "macos"))]
        let rtld_default = std::ptr::null_mut();
        let ptr = unsafe { dlsym(rtld_default, cstr.as_ptr()) };
        if !ptr.is_null() {
            return Some(ptr as *const u8);
        }
        let inferred = if link_lib.is_none() && name.starts_with("sqlite3_") {
            Some("sqlite3")
        } else {
            link_lib
        };
        if let Some(lib) = inferred {
            if let Some(handle) = dlopen_cached(lib) {
                let p2 = unsafe { dlsym(handle, cstr.as_ptr()) };
                if !p2.is_null() {
                    return Some(p2 as *const u8);
                }
            }
        }
        None
    }
    #[cfg(not(unix))]
    {
        let _ = (name, link_lib);
        None
    }
}

// =========================================================================
// 1. Hardware Bit / Overflow / Float32 Runtime Helpers
// =========================================================================

#[unsafe(no_mangle)]
pub extern "C" fn taut_clz(x: i64) -> i64 {
    (x as u64).leading_zeros() as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_ctz(x: i64) -> i64 {
    (x as u64).trailing_zeros() as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_popcnt(x: i64) -> i64 {
    (x as u64).count_ones() as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_bswap16(x: i64) -> i64 {
    ((x as u16).swap_bytes()) as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_bswap32(x: i64) -> i64 {
    ((x as u32).swap_bytes()) as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_bswap64(x: i64) -> i64 {
    (x as u64).swap_bytes() as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_rotl64(x: i64, n: i64) -> i64 {
    (x as u64).rotate_left((n as u32) & 63) as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_rotr64(x: i64, n: i64) -> i64 {
    (x as u64).rotate_right((n as u32) & 63) as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_overflow_trap(line: i64) {
    crate::perceus::taut_rt_overflow_trap(line);
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_f32_to_text(bits: i64) -> i64 {
    let v = f32::from_bits(bits as u32);
    let clean = if v == 0.0 { 0.0f32 } else { v };
    make_text(&format!("{}", clean))
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_parse_f32(s: i64) -> i64 {
    let txt = read_text(s);
    match txt.trim().parse::<f32>() {
        Ok(v) => v.to_bits() as i64,
        Err(_) => f32::NAN.to_bits() as i64,
    }
}

// =========================================================================
// 2. Compact 1-Byte `Bytes` + Zero-Copy `BytesSlice` + Endian I/O
// =========================================================================

#[unsafe(no_mangle)]
pub extern "C" fn taut_bytes_new(cap_bytes: i64) -> i64 {
    let cb = cap_bytes.max(0) as usize;
    let words = cb.div_ceil(8).max(1);
    let obj = taut_rc_alloc(TAG_BYTES, words as i64) as *mut ObjHeader;
    unsafe {
        (*obj).len = 0;
    }
    obj as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_bytes_filled(len_bytes: i64, fill_byte: i64) -> i64 {
    let lb = len_bytes.max(0) as usize;
    let words = lb.div_ceil(8).max(1);
    let obj = taut_rc_alloc(TAG_BYTES, words as i64) as *mut ObjHeader;
    unsafe {
        (*obj).len = lb as i64;
        if lb > 0 {
            let dst = fields_ptr(obj) as *mut u8;
            std::ptr::write_bytes(dst, (fill_byte & 0xFF) as u8, lb);
        }
    }
    obj as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_bytes_len(b: i64) -> i64 {
    if b == 0 {
        return 0;
    }
    unsafe { (*(b as *const ObjHeader)).len }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_bytes_get(b: i64, idx: i64) -> i64 {
    if b == 0 || idx < 0 {
        return 0;
    }
    unsafe {
        let hdr = b as *mut ObjHeader;
        let i = idx as usize;
        if i >= (*hdr).len.max(0) as usize {
            return 0;
        }
        *(fields_ptr(hdr) as *const u8).add(i) as i64
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_bytes_set(b: i64, idx: i64, byte_val: i64) -> i64 {
    if b == 0 || idx < 0 {
        return b;
    }
    let uniq = taut_rc_ensure_unique(b);
    unsafe {
        let hdr = uniq as *mut ObjHeader;
        let i = idx as usize;
        if i < (*hdr).len.max(0) as usize {
            *(fields_ptr(hdr) as *mut u8).add(i) = (byte_val & 0xFF) as u8;
        }
    }
    uniq
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_bytes_push(b: i64, byte_val: i64) -> i64 {
    let bval = (byte_val & 0xFF) as u8;
    if b == 0 {
        let fresh = taut_bytes_filled(1, bval as i64);
        return fresh;
    }
    unsafe {
        let hdr = b as *mut ObjHeader;
        let old_len = (*hdr).len.max(0) as usize;
        let cap_bytes = ((*hdr).cap.max(0) as usize).saturating_mul(8);
        if (*hdr).rc.load(Ordering::SeqCst) == 1 && old_len < cap_bytes {
            *(fields_ptr(hdr) as *mut u8).add(old_len) = bval;
            (*hdr).len = (old_len + 1) as i64;
            return b;
        }
        let new_cap_bytes = if old_len >= cap_bytes {
            (old_len + 1).max(cap_bytes * 2).max(16)
        } else {
            (old_len + 16).max(16)
        };
        let new_words = new_cap_bytes.div_ceil(8).max(1);
        let fresh = taut_rc_alloc(TAG_BYTES, new_words as i64) as *mut ObjHeader;
        (*fresh).len = (old_len + 1) as i64;
        let dst = fields_ptr(fresh) as *mut u8;
        if old_len > 0 {
            std::ptr::copy_nonoverlapping(fields_ptr(hdr) as *const u8, dst, old_len);
        }
        *dst.add(old_len) = bval;
        taut_rc_dec(b);
        fresh as i64
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_bytes_read_u16_le(b: i64, off: i64) -> i64 {
    if b == 0 || off < 0 {
        return 0;
    }
    unsafe {
        let hdr = b as *mut ObjHeader;
        let o = off as usize;
        if o + 2 > (*hdr).len.max(0) as usize {
            return 0;
        }
        let p = (fields_ptr(hdr) as *const u8).add(o);
        u16::from_le_bytes([*p, *p.add(1)]) as i64
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_bytes_read_u16_be(b: i64, off: i64) -> i64 {
    if b == 0 || off < 0 {
        return 0;
    }
    unsafe {
        let hdr = b as *mut ObjHeader;
        let o = off as usize;
        if o + 2 > (*hdr).len.max(0) as usize {
            return 0;
        }
        let p = (fields_ptr(hdr) as *const u8).add(o);
        u16::from_be_bytes([*p, *p.add(1)]) as i64
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_bytes_read_u32_le(b: i64, off: i64) -> i64 {
    if b == 0 || off < 0 {
        return 0;
    }
    unsafe {
        let hdr = b as *mut ObjHeader;
        let o = off as usize;
        if o + 4 > (*hdr).len.max(0) as usize {
            return 0;
        }
        let p = (fields_ptr(hdr) as *const u8).add(o);
        let mut buf = [0u8; 4];
        std::ptr::copy_nonoverlapping(p, buf.as_mut_ptr(), 4);
        u32::from_le_bytes(buf) as i64
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_bytes_read_u32_be(b: i64, off: i64) -> i64 {
    if b == 0 || off < 0 {
        return 0;
    }
    unsafe {
        let hdr = b as *mut ObjHeader;
        let o = off as usize;
        if o + 4 > (*hdr).len.max(0) as usize {
            return 0;
        }
        let p = (fields_ptr(hdr) as *const u8).add(o);
        let mut buf = [0u8; 4];
        std::ptr::copy_nonoverlapping(p, buf.as_mut_ptr(), 4);
        u32::from_be_bytes(buf) as i64
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_bytes_read_u64_le(b: i64, off: i64) -> i64 {
    if b == 0 || off < 0 {
        return 0;
    }
    unsafe {
        let hdr = b as *mut ObjHeader;
        let o = off as usize;
        if o + 8 > (*hdr).len.max(0) as usize {
            return 0;
        }
        let p = (fields_ptr(hdr) as *const u8).add(o);
        let mut buf = [0u8; 8];
        std::ptr::copy_nonoverlapping(p, buf.as_mut_ptr(), 8);
        u64::from_le_bytes(buf) as i64
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_bytes_read_u64_be(b: i64, off: i64) -> i64 {
    if b == 0 || off < 0 {
        return 0;
    }
    unsafe {
        let hdr = b as *mut ObjHeader;
        let o = off as usize;
        if o + 8 > (*hdr).len.max(0) as usize {
            return 0;
        }
        let p = (fields_ptr(hdr) as *const u8).add(o);
        let mut buf = [0u8; 8];
        std::ptr::copy_nonoverlapping(p, buf.as_mut_ptr(), 8);
        u64::from_be_bytes(buf) as i64
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_bytes_write_u16_le(b: i64, off: i64, val: i64) -> i64 {
    let uniq = taut_rc_ensure_unique(b);
    if uniq == 0 || off < 0 {
        return uniq;
    }
    unsafe {
        let hdr = uniq as *mut ObjHeader;
        let o = off as usize;
        if o + 2 <= (*hdr).len.max(0) as usize {
            let bs = (val as u16).to_le_bytes();
            std::ptr::copy_nonoverlapping(bs.as_ptr(), (fields_ptr(hdr) as *mut u8).add(o), 2);
        }
    }
    uniq
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_bytes_write_u16_be(b: i64, off: i64, val: i64) -> i64 {
    let uniq = taut_rc_ensure_unique(b);
    if uniq == 0 || off < 0 {
        return uniq;
    }
    unsafe {
        let hdr = uniq as *mut ObjHeader;
        let o = off as usize;
        if o + 2 <= (*hdr).len.max(0) as usize {
            let bs = (val as u16).to_be_bytes();
            std::ptr::copy_nonoverlapping(bs.as_ptr(), (fields_ptr(hdr) as *mut u8).add(o), 2);
        }
    }
    uniq
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_bytes_write_u32_le(b: i64, off: i64, val: i64) -> i64 {
    let uniq = taut_rc_ensure_unique(b);
    if uniq == 0 || off < 0 {
        return uniq;
    }
    unsafe {
        let hdr = uniq as *mut ObjHeader;
        let o = off as usize;
        if o + 4 <= (*hdr).len.max(0) as usize {
            let bs = (val as u32).to_le_bytes();
            std::ptr::copy_nonoverlapping(bs.as_ptr(), (fields_ptr(hdr) as *mut u8).add(o), 4);
        }
    }
    uniq
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_bytes_write_u32_be(b: i64, off: i64, val: i64) -> i64 {
    let uniq = taut_rc_ensure_unique(b);
    if uniq == 0 || off < 0 {
        return uniq;
    }
    unsafe {
        let hdr = uniq as *mut ObjHeader;
        let o = off as usize;
        if o + 4 <= (*hdr).len.max(0) as usize {
            let bs = (val as u32).to_be_bytes();
            std::ptr::copy_nonoverlapping(bs.as_ptr(), (fields_ptr(hdr) as *mut u8).add(o), 4);
        }
    }
    uniq
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_bytes_write_u64_le(b: i64, off: i64, val: i64) -> i64 {
    let uniq = taut_rc_ensure_unique(b);
    if uniq == 0 || off < 0 {
        return uniq;
    }
    unsafe {
        let hdr = uniq as *mut ObjHeader;
        let o = off as usize;
        if o + 8 <= (*hdr).len.max(0) as usize {
            let bs = (val as u64).to_le_bytes();
            std::ptr::copy_nonoverlapping(bs.as_ptr(), (fields_ptr(hdr) as *mut u8).add(o), 8);
        }
    }
    uniq
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_bytes_write_u64_be(b: i64, off: i64, val: i64) -> i64 {
    let uniq = taut_rc_ensure_unique(b);
    if uniq == 0 || off < 0 {
        return uniq;
    }
    unsafe {
        let hdr = uniq as *mut ObjHeader;
        let o = off as usize;
        if o + 8 <= (*hdr).len.max(0) as usize {
            let bs = (val as u64).to_be_bytes();
            std::ptr::copy_nonoverlapping(bs.as_ptr(), (fields_ptr(hdr) as *mut u8).add(o), 8);
        }
    }
    uniq
}

/// Zero-copy slice `(owner_rc, offset, len)` over `Bytes` or `Text`.
#[unsafe(no_mangle)]
pub extern "C" fn taut_bytes_slice(owner: i64, start: i64, end: i64) -> i64 {
    let olen = if owner == 0 {
        0
    } else {
        unsafe { (*(owner as *const ObjHeader)).len }
    };
    let st = start.clamp(0, olen);
    let en = end.clamp(st, olen);
    let sl = taut_rc_alloc(TAG_SLICE, 3) as *mut ObjHeader;
    taut_rc_set_rc_mask(sl as i64, 1); // field 0 = owner RC pointer
    unsafe {
        let fp = fields_ptr(sl);
        *fp = taut_rc_inc(owner);
        *fp.add(1) = st;
        *fp.add(2) = en - st;
    }
    sl as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_slice_len(sl: i64) -> i64 {
    if sl == 0 {
        return 0;
    }
    unsafe { *fields_ptr(sl as *mut ObjHeader).add(2) }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_slice_get(sl: i64, idx: i64) -> i64 {
    if sl == 0 || idx < 0 {
        return 0;
    }
    unsafe {
        let fp = fields_ptr(sl as *mut ObjHeader);
        let owner = *fp;
        let off = *fp.add(1);
        let len = *fp.add(2);
        if owner == 0 || idx >= len {
            return 0;
        }
        *(fields_ptr(owner as *mut ObjHeader) as *const u8).add((off + idx) as usize) as i64
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_bytes_to_text(b: i64) -> i64 {
    if b == 0 {
        return make_text_bytes(&[]);
    }
    let bs = read_text_bytes(b);
    make_text_bytes(bs)
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_text_to_bytes(s: i64) -> i64 {
    let bs = read_text_bytes(s);
    let words = bs.len().div_ceil(8).max(1);
    let obj = taut_rc_alloc(TAG_BYTES, words as i64) as *mut ObjHeader;
    unsafe {
        (*obj).len = bs.len() as i64;
        if !bs.is_empty() {
            std::ptr::copy_nonoverlapping(bs.as_ptr(), fields_ptr(obj) as *mut u8, bs.len());
        }
    }
    obj as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_bytes_ptr(b: i64) -> i64 {
    if b == 0 {
        return 0;
    }
    unsafe { fields_ptr(b as *mut ObjHeader) as i64 }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_list_data_ptr(xs: i64) -> i64 {
    if xs == 0 {
        return 0;
    }
    unsafe { fields_ptr(xs as *mut ObjHeader) as i64 }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_gpu_gid_x() -> i64 { 0 }

#[unsafe(no_mangle)]
pub extern "C" fn taut_gpu_gid_y() -> i64 { 0 }

#[unsafe(no_mangle)]
pub extern "C" fn taut_gpu_gid_z() -> i64 { 0 }

#[unsafe(no_mangle)]
pub extern "C" fn taut_gpu_lid_x() -> i64 { 0 }

#[unsafe(no_mangle)]
pub extern "C" fn taut_gpu_lid_y() -> i64 { 0 }

#[unsafe(no_mangle)]
pub extern "C" fn taut_gpu_wgid_x() -> i64 { 0 }

#[unsafe(no_mangle)]
pub extern "C" fn taut_gpu_wgid_y() -> i64 { 0 }

#[unsafe(no_mangle)]
pub extern "C" fn taut_gpu_barrier() -> i64 { 0 }

#[unsafe(no_mangle)]
pub extern "C" fn taut_gpu_shared_f32(n: i64) -> i64 {
    crate::perceus::taut_list_filled(n, 0, 0)
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_gpu_shared_f16(n: i64) -> i64 {
    crate::perceus::taut_list_filled(n, 0, 0)
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_gpu_exp(bits: i64) -> i64 {
    f32::from_bits(bits as u32).exp().to_bits() as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_gpu_sqrt(bits: i64) -> i64 {
    f32::from_bits(bits as u32).sqrt().to_bits() as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_gpu_rsqrt(bits: i64) -> i64 {
    (1.0f32 / f32::from_bits(bits as u32).sqrt()).to_bits() as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_gpu_cos(bits: i64) -> i64 {
    f32::from_bits(bits as u32).cos().to_bits() as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_gpu_sin(bits: i64) -> i64 {
    f32::from_bits(bits as u32).sin().to_bits() as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_gpu_pow(a_bits: i64, b_bits: i64) -> i64 {
    f32::from_bits(a_bits as u32).powf(f32::from_bits(b_bits as u32)).to_bits() as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_gpu_tanh(bits: i64) -> i64 {
    f32::from_bits(bits as u32).tanh().to_bits() as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_gpu_lid_z() -> i64 { 0 }
#[unsafe(no_mangle)]
pub extern "C" fn taut_gpu_wgid_z() -> i64 { 0 }
#[unsafe(no_mangle)]
pub extern "C" fn taut_gpu_lane_id() -> i64 { 0 }
#[unsafe(no_mangle)]
pub extern "C" fn taut_gpu_sg_id() -> i64 { 0 }
#[unsafe(no_mangle)]
pub extern "C" fn taut_gpu_simd_sum(bits: i64) -> i64 { bits }
#[unsafe(no_mangle)]
pub extern "C" fn taut_gpu_simd_max(bits: i64) -> i64 { bits }
#[unsafe(no_mangle)]
pub extern "C" fn taut_gpu_mma_zero(_slot: i64) -> i64 { 0 }
#[unsafe(no_mangle)]
pub extern "C" fn taut_gpu_mma_load_a(_r: i64, _b: i64, _o: i64, _st: i64, _tr: i64) -> i64 { 0 }
#[unsafe(no_mangle)]
pub extern "C" fn taut_gpu_mma_load_b(_r: i64, _b: i64, _o: i64, _st: i64, _tr: i64) -> i64 { 0 }
#[unsafe(no_mangle)]
pub extern "C" fn taut_gpu_mma_load_c(_c: i64, _b: i64, _o: i64, _st: i64) -> i64 { 0 }
#[unsafe(no_mangle)]
pub extern "C" fn taut_gpu_mma_mad(_c: i64, _a: i64, _b: i64) -> i64 { 0 }
#[unsafe(no_mangle)]
pub extern "C" fn taut_gpu_mma_store_sh(_c: i64, _b: i64, _o: i64, _st: i64) -> i64 { 0 }
#[unsafe(no_mangle)]
pub extern "C" fn taut_gpu_simd_barrier() -> i64 { 0 }
#[unsafe(no_mangle)]
pub extern "C" fn taut_gpu_u16_bits_to_f16(u: i64) -> i64 { taut_gpu_u16_bits_to_f32(u) }
#[unsafe(no_mangle)]
pub extern "C" fn taut_gpu_u16_bits_to_f32(u: i64) -> i64 {
    let h = (u & 0xFFFF) as u16;
    let s = ((h >> 15) as u32) << 31;
    let e = ((h >> 10) & 31) as u32;
    let mut m = (h & 1023) as u32;
    let f32_bits = if e == 0 {
        if m == 0 { s } else {
            let mut sh = 0u32;
            while (m & 1024) == 0 { m <<= 1; sh += 1; }
            s | ((127 - 14 - sh) << 23) | ((m & 1023) << 13)
        }
    } else if e == 31 {
        s | (255 << 23) | (m << 13)
    } else {
        s | ((e + 112) << 23) | (m << 13)
    };
    f32_bits as i64
}
#[unsafe(no_mangle)]
pub extern "C" fn taut_gpu_u8_to_i8_f32(b: i64) -> i64 {
    ((b as u8) as i8 as f32).to_bits() as i64
}
#[unsafe(no_mangle)]
pub extern "C" fn taut_gpu_fma(a: i64, b: i64, c: i64) -> i64 {
    let fa = f32::from_bits(a as u32);
    let fb = f32::from_bits(b as u32);
    let fc = f32::from_bits(c as u32);
    fa.mul_add(fb, fc).to_bits() as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_text_cstr_ptr(s: i64) -> i64 {
    if s == 0 {
        return c"".as_ptr() as i64;
    }
    // `taut_text_new` guarantees trailing NUL termination!
    unsafe { fields_ptr(s as *mut ObjHeader) as i64 }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_cstr_to_text(ptr: i64) -> i64 {
    if ptr == 0 {
        return make_text_bytes(&[]);
    }
    unsafe {
        let cs = CStr::from_ptr(ptr as *const c_char);
        make_text_bytes(cs.to_bytes())
    }
}

// =========================================================================
// 3. C-Struct / Union Raw Allocation & Raw Memory Ops
// =========================================================================

#[unsafe(no_mangle)]
pub extern "C" fn taut_cstruct_alloc(byte_size: i64) -> i64 {
    let bs = byte_size.max(0) as usize;
    let words = bs.div_ceil(8).max(1);
    let obj = taut_rc_alloc(TAG_CSTRUCT, words as i64) as *mut ObjHeader;
    unsafe {
        (*obj).len = bs as i64;
    }
    obj as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_cstruct_data_ptr(obj: i64) -> i64 {
    if obj == 0 {
        return 0;
    }
    unsafe { fields_ptr(obj as *mut ObjHeader) as i64 }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_raw_alloc(byte_size: i64) -> i64 {
    let bs = byte_size.max(1) as usize;
    let layout = Layout::from_size_align(bs, 16).unwrap();
    unsafe {
        let p = alloc(layout);
        if p.is_null() {
            return 0;
        }
        std::ptr::write_bytes(p, 0, bs);
        p as i64
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_raw_free(ptr: i64, byte_size: i64) -> i64 {
    if ptr == 0 {
        return 0;
    }
    let bs = byte_size.max(1) as usize;
    let layout = Layout::from_size_align(bs, 16).unwrap();
    unsafe {
        dealloc(ptr as *mut u8, layout);
    }
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_raw_memcpy(dst: i64, src: i64, n: i64) -> i64 {
    if dst != 0 && src != 0 && n > 0 {
        unsafe {
            std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, n as usize);
        }
    }
    dst
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_raw_memset(dst: i64, val: i64, n: i64) -> i64 {
    if dst != 0 && n > 0 {
        unsafe {
            std::ptr::write_bytes(dst as *mut u8, (val & 0xFF) as u8, n as usize);
        }
    }
    dst
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_raw_memcmp(a: i64, b: i64, n: i64) -> i64 {
    if a == b || n <= 0 {
        return 0;
    }
    if a == 0 {
        return -1;
    }
    if b == 0 {
        return 1;
    }
    unsafe {
        let sa = std::slice::from_raw_parts(a as *const u8, n as usize);
        let sb = std::slice::from_raw_parts(b as *const u8, n as usize);
        match sa.cmp(sb) {
            std::cmp::Ordering::Less => -1,
            std::cmp::Ordering::Equal => 0,
            std::cmp::Ordering::Greater => 1,
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_volatile_read(ptr: i64, width_signed: i64) -> i64 {
    if ptr == 0 {
        return 0;
    }
    unsafe {
        match width_signed {
            1 => std::ptr::read_volatile(ptr as *const u8) as i64,
            -1 => std::ptr::read_volatile(ptr as *const i8) as i64,
            2 => std::ptr::read_volatile(ptr as *const u16) as i64,
            -2 => std::ptr::read_volatile(ptr as *const i16) as i64,
            4 => std::ptr::read_volatile(ptr as *const u32) as i64,
            -4 => std::ptr::read_volatile(ptr as *const i32) as i64,
            _ => std::ptr::read_volatile(ptr as *const i64),
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_volatile_write(ptr: i64, val: i64, width: i64) -> i64 {
    if ptr == 0 {
        return 0;
    }
    unsafe {
        match width {
            1 => std::ptr::write_volatile(ptr as *mut u8, val as u8),
            2 => std::ptr::write_volatile(ptr as *mut u16, val as u16),
            4 => std::ptr::write_volatile(ptr as *mut u32, val as u32),
            _ => std::ptr::write_volatile(ptr as *mut i64, val),
        }
    }
    0
}

// =========================================================================
// 3b. Exact IEEE-754 Float16 (binary16) & BFloat16 scalar conversions
// =========================================================================

#[inline]
pub fn f32_to_f16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;
    if exp == 255 {
        if frac == 0 {
            return sign | 0x7C00;
        }
        return sign | 0x7E00 | ((frac >> 13) as u16);
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let mant = (frac | 0x0080_0000) >> (1 - new_exp);
        let round_bit = 1u32 << 12;
        let half = mant >> 13;
        let rem = mant & 0x1FFF;
        let rounded = if rem > round_bit || (rem == round_bit && (half & 1) != 0) {
            half + 1
        } else {
            half
        };
        return sign | (rounded as u16);
    }
    let round_bit = 1u32 << 12;
    let rem = frac & 0x1FFF;
    let mut h_mant = frac >> 13;
    let mut h_exp = new_exp as u32;
    if rem > round_bit || (rem == round_bit && (h_mant & 1) != 0) {
        h_mant += 1;
        if h_mant == 0x400 {
            h_mant = 0;
            h_exp += 1;
            if h_exp >= 31 {
                return sign | 0x7C00;
            }
        }
    }
    sign | ((h_exp as u16) << 10) | (h_mant as u16)
}

#[inline]
pub fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let frac = (h & 0x03FF) as u32;
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut f = frac;
        let mut e: i32 = -14;
        while (f & 0x0400) == 0 {
            f <<= 1;
            e -= 1;
        }
        f &= 0x03FF;
        let f32_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f32_exp | (f << 13));
    }
    if exp == 31 {
        if frac == 0 {
            return f32::from_bits(sign | 0x7F80_0000);
        }
        return f32::from_bits(sign | 0x7FC0_0000 | (frac << 13));
    }
    let f32_exp = (exp + 127 - 15) << 23;
    f32::from_bits(sign | f32_exp | (frac << 13))
}

#[inline]
pub fn f32_to_bf16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7FFF + lsb;
    ((bits.wrapping_add(rounding_bias)) >> 16) as u16
}

#[inline]
pub fn bf16_bits_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_f64_to_f16(bits: i64) -> i64 {
    let v = f64::from_bits(bits as u64) as f32;
    f32_to_f16_bits(v) as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_f16_to_f64(bits: i64) -> i64 {
    let v = f16_bits_to_f32((bits & 0xFFFF) as u16) as f64;
    v.to_bits() as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_f64_to_bf16(bits: i64) -> i64 {
    let v = f64::from_bits(bits as u64) as f32;
    f32_to_bf16_bits(v) as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_bf16_to_f64(bits: i64) -> i64 {
    let v = bf16_bits_to_f32((bits & 0xFFFF) as u16) as f64;
    v.to_bits() as i64
}

// =========================================================================
// 4. Real OS Multi-Threading, Explicit-Ordering Atomics, Mutex & Channel
// =========================================================================

type JitOwnerToken = std::sync::Arc<dyn std::any::Any + Send + Sync>;

thread_local! {
    static ACTIVE_JIT_OWNER: std::cell::RefCell<Option<JitOwnerToken>> =
        const { std::cell::RefCell::new(None) };
}

/// RAII guard binding the currently executing Cranelift JIT module's lifetime token
/// to the active thread so any background thread or M:N scheduler task spawned while
/// JIT code is running retains the module's executable arena until the task exits.
///
/// `!Send` and `!Sync` so the guard cannot be moved to another thread (dropping it
/// MUST restore the originating thread's TLS slot):
///
/// ```compile_fail
/// fn assert_send<T: Send>() {}
/// assert_send::<taut_rt::systems::ActiveJitGuard>();
/// ```
pub struct ActiveJitGuard {
    prev: Option<JitOwnerToken>,
    _not_send_sync: std::marker::PhantomData<*const ()>,
}

impl Drop for ActiveJitGuard {
    fn drop(&mut self) {
        let prev = self.prev.take();
        ACTIVE_JIT_OWNER.with(|slot| {
            *slot.borrow_mut() = prev;
        });
    }
}

pub fn enter_jit_owner(owner: JitOwnerToken) -> ActiveJitGuard {
    let prev = ACTIVE_JIT_OWNER.with(|slot| slot.borrow_mut().replace(owner));
    ActiveJitGuard {
        prev,
        _not_send_sync: std::marker::PhantomData,
    }
}

fn current_jit_owner() -> Option<JitOwnerToken> {
    ACTIVE_JIT_OWNER.with(|slot| slot.borrow().clone())
}

static NEXT_THREAD_ID: AtomicI64 = AtomicI64::new(1);

fn thread_table() -> &'static Mutex<BTreeMap<i64, JoinHandle<i64>>> {
    static TABLE: OnceLock<Mutex<BTreeMap<i64, JoinHandle<i64>>>> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(BTreeMap::new()))
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_thread_spawn(closure_ptr: i64) -> i64 {
    if closure_ptr == 0 {
        return 0;
    }
    let retained = taut_rc_inc(closure_ptr);
    let jit_owner = current_jit_owner();
    let jit_exec = crate::perceus::current_jit_exec();
    let handle = thread::spawn(move || {
        // Keep the JIT arena mapped and propagate the invocation host-error context for the full
        // duration of this OS thread (and any nested `thread_spawn` / `task_spawn` calls).
        let _jit_guard = jit_owner.map(enter_jit_owner);
        let _exec_guard = jit_exec.map(crate::perceus::enter_jit_exec);
        let fn_addr = unsafe { *fields_ptr(retained as *mut ObjHeader) };
        let res = if fn_addr != 0 {
            let f: extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(fn_addr as usize) };
            f(retained)
        } else {
            0
        };
        taut_rc_dec(retained);
        res
    });
    let id = NEXT_THREAD_ID.fetch_add(1, Ordering::SeqCst);
    thread_table().lock().unwrap().insert(id, handle);
    id
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_thread_join(handle_id: i64) -> i64 {
    let jh = thread_table().lock().unwrap().remove(&handle_id);
    match jh {
        Some(h) => h.join().unwrap_or(0),
        None => 0,
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_thread_sleep_ms(ms: i64) -> i64 {
    if ms > 0 {
        thread::sleep(Duration::from_millis(ms as u64));
    }
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_thread_hw_concurrency() -> i64 {
    thread::available_parallelism()
        .map(|n| n.get() as i64)
        .unwrap_or(1)
}

// =========================================================================
// 4b. M:N Preemptive Work-Stealing Scheduler (Cranelift JIT Runtime)
// =========================================================================

struct JitTask {
    closure: i64,
    jit_owner: Mutex<Option<JitOwnerToken>>,
    jit_exec: Mutex<Option<crate::perceus::JitExecToken>>,
    done: std::sync::atomic::AtomicBool,
    result: AtomicI64,
}

struct JitSched {
    num_workers: usize,
    queue: Mutex<std::collections::VecDeque<std::sync::Arc<JitTask>>>,
    cv: std::sync::Condvar,
    completed: AtomicI64,
    steals: AtomicI64,
    preemptions: AtomicI64,
}

fn jit_sched() -> &'static JitSched {
    static SCHED: OnceLock<JitSched> = OnceLock::new();
    SCHED.get_or_init(|| {
        let nw = thread::available_parallelism()
            .map(|n| n.get().clamp(2, 16))
            .unwrap_or(4);
        JitSched {
            num_workers: nw,
            queue: Mutex::new(std::collections::VecDeque::new()),
            cv: std::sync::Condvar::new(),
            completed: AtomicI64::new(0),
            steals: AtomicI64::new(0),
            preemptions: AtomicI64::new(0),
        }
    })
}

fn ensure_jit_workers_started() {
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        let s = jit_sched();
        for _ in 0..s.num_workers {
            thread::spawn(move || loop {
                let task = {
                    let mut q = s.queue.lock().unwrap();
                    while q.is_empty() {
                        q = s.cv.wait(q).unwrap();
                    }
                    q.pop_front()
                };
                if let Some(t) = task {
                    run_jit_task(&t);
                }
            });
        }
    });
}

fn run_jit_task(t: &JitTask) {
    // Take ownership of the JIT arena token & invocation host-error context for the full duration
    // of this task (propagating both to nested spawns and releasing immediately after completion
    // even if the caller never joins the handle).
    let owner = t.jit_owner.lock().unwrap().take();
    let exec = t.jit_exec.lock().unwrap().take();
    let _jit_guard = owner.map(enter_jit_owner);
    let _exec_guard = exec.map(crate::perceus::enter_jit_exec);
    let cl = t.closure;
    let fn_addr = unsafe { *fields_ptr(cl as *mut ObjHeader) };
    let res = if fn_addr != 0 {
        let f: extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(fn_addr as usize) };
        f(cl)
    } else {
        0
    };
    taut_rc_dec(cl);
    // Release the JIT guards BEFORE signaling completion (`t.done = true`) so
    // `taut_sched_join` observes a deterministic happens-after edge with arena/error publication.
    drop(_exec_guard);
    drop(_jit_guard);
    t.result.store(res, Ordering::Release);
    t.done.store(true, Ordering::Release);
    jit_sched().completed.fetch_add(1, Ordering::Relaxed);
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_sched_spawn(closure_ptr: i64) -> i64 {
    if closure_ptr == 0 {
        return 0;
    }
    ensure_jit_workers_started();
    let t = std::sync::Arc::new(JitTask {
        closure: taut_rc_inc(closure_ptr),
        jit_owner: Mutex::new(current_jit_owner()),
        jit_exec: Mutex::new(crate::perceus::current_jit_exec()),
        done: std::sync::atomic::AtomicBool::new(false),
        result: AtomicI64::new(0),
    });
    let handle = std::sync::Arc::into_raw(t.clone()) as i64;
    let s = jit_sched();
    {
        let mut q = s.queue.lock().unwrap();
        q.push_back(t);
    }
    s.cv.notify_one();
    handle
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_sched_join(handle: i64) -> i64 {
    if handle == 0 {
        return 0;
    }
    let t = unsafe { std::sync::Arc::from_raw(handle as *const JitTask) };
    let s = jit_sched();
    while !t.done.load(Ordering::Acquire) {
        let stolen = {
            let mut q = s.queue.lock().unwrap();
            q.pop_back()
        };
        if let Some(st) = stolen {
            s.steals.fetch_add(1, Ordering::Relaxed);
            run_jit_task(&st);
        } else {
            thread::yield_now();
        }
    }
    t.result.load(Ordering::Acquire)
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_sched_yield() -> i64 {
    let s = jit_sched();
    let stolen = s.queue.lock().unwrap().pop_back();
    if let Some(st) = stolen {
        s.preemptions.fetch_add(1, Ordering::Relaxed);
        run_jit_task(&st);
    } else {
        thread::yield_now();
    }
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_sched_workers() -> i64 {
    ensure_jit_workers_started();
    jit_sched().num_workers as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_sched_preemptions() -> i64 {
    jit_sched().preemptions.load(Ordering::Relaxed)
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_sched_steals() -> i64 {
    jit_sched().steals.load(Ordering::Relaxed)
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_sched_tasks_completed() -> i64 {
    jit_sched().completed.load(Ordering::Relaxed)
}

fn decode_ordering(ord: i64) -> Ordering {
    match ord {
        0 => Ordering::Relaxed,
        1 => Ordering::Acquire,
        2 => Ordering::Release,
        3 => Ordering::AcqRel,
        _ => Ordering::SeqCst,
    }
}

fn decode_load_ordering(ord: i64) -> Ordering {
    match ord {
        0 => Ordering::Relaxed,
        1 | 3 => Ordering::Acquire,
        _ => Ordering::SeqCst,
    }
}

fn decode_store_ordering(ord: i64) -> Ordering {
    match ord {
        0 => Ordering::Relaxed,
        2 | 3 => Ordering::Release,
        _ => Ordering::SeqCst,
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_atomic_new(init_val: i64) -> i64 {
    let obj = taut_rc_alloc(TAG_ATOMIC, 1) as *mut ObjHeader;
    unsafe {
        let slot = fields_ptr(obj) as *mut AtomicI64;
        slot.write(AtomicI64::new(init_val));
    }
    obj as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_atomic_load(a: i64, ord: i64) -> i64 {
    if a == 0 {
        return 0;
    }
    unsafe {
        let slot = &*(fields_ptr(a as *mut ObjHeader) as *const AtomicI64);
        slot.load(decode_load_ordering(ord))
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_atomic_store(a: i64, val: i64, ord: i64) -> i64 {
    if a == 0 {
        return 0;
    }
    unsafe {
        let slot = &*(fields_ptr(a as *mut ObjHeader) as *const AtomicI64);
        slot.store(val, decode_store_ordering(ord));
    }
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_atomic_fetch_add(a: i64, delta: i64, ord: i64) -> i64 {
    if a == 0 {
        return 0;
    }
    unsafe {
        let slot = &*(fields_ptr(a as *mut ObjHeader) as *const AtomicI64);
        slot.fetch_add(delta, decode_ordering(ord))
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_atomic_fetch_sub(a: i64, delta: i64, ord: i64) -> i64 {
    if a == 0 {
        return 0;
    }
    unsafe {
        let slot = &*(fields_ptr(a as *mut ObjHeader) as *const AtomicI64);
        slot.fetch_sub(delta, decode_ordering(ord))
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_atomic_cas(a: i64, expected: i64, desired: i64, ord: i64) -> i64 {
    if a == 0 {
        return 0;
    }
    unsafe {
        let slot = &*(fields_ptr(a as *mut ObjHeader) as *const AtomicI64);
        let succ = decode_ordering(ord);
        let fail = decode_load_ordering(ord);
        if slot.compare_exchange(expected, desired, succ, fail).is_ok() {
            1
        } else {
            0
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_atomic_swap(a: i64, val: i64, ord: i64) -> i64 {
    if a == 0 {
        return 0;
    }
    unsafe {
        let slot = &*(fields_ptr(a as *mut ObjHeader) as *const AtomicI64);
        slot.swap(val, decode_ordering(ord))
    }
}

struct TautMutexInner {
    locked: Mutex<bool>,
    cv: Condvar,
}

pub(crate) fn drop_mutex_handle(raw: i64) {
    if raw != 0 {
        unsafe {
            let _ = Box::from_raw(raw as *mut TautMutexInner);
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_mutex_new(init_val: i64, elem_is_rc: i64) -> i64 {
    let inner = Box::into_raw(Box::new(TautMutexInner {
        locked: Mutex::new(false),
        cv: Condvar::new(),
    }));
    let obj = taut_rc_alloc(TAG_MUTEX, 2) as *mut ObjHeader;
    if elem_is_rc != 0 {
        taut_rc_set_rc_mask(obj as i64, 2); // slot 1 is RC
        taut_rc_inc(init_val);
    }
    unsafe {
        let fp = fields_ptr(obj);
        *fp = inner as i64;
        *fp.add(1) = init_val;
    }
    obj as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_mutex_lock(m: i64) -> i64 {
    if m == 0 {
        return 0;
    }
    unsafe {
        let inner = &*(*fields_ptr(m as *mut ObjHeader) as *const TautMutexInner);
        let mut g = inner.locked.lock().unwrap();
        while *g {
            g = inner.cv.wait(g).unwrap();
        }
        *g = true;
    }
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_mutex_unlock(m: i64) -> i64 {
    if m == 0 {
        return 0;
    }
    unsafe {
        let inner = &*(*fields_ptr(m as *mut ObjHeader) as *const TautMutexInner);
        let mut g = inner.locked.lock().unwrap();
        *g = false;
        inner.cv.notify_one();
    }
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_mutex_get(m: i64) -> i64 {
    if m == 0 {
        return 0;
    }
    unsafe {
        let hdr = m as *mut ObjHeader;
        let v = *fields_ptr(hdr).add(1);
        if ((*hdr).rc_mask & 2) != 0 && v != 0 {
            taut_rc_inc(v);
        }
        v
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_mutex_set(m: i64, val: i64) -> i64 {
    if m == 0 {
        return 0;
    }
    unsafe {
        let hdr = m as *mut ObjHeader;
        let is_rc = ((*hdr).rc_mask & 2) != 0;
        let fp = fields_ptr(hdr);
        let old = *fp.add(1);
        if is_rc && val != 0 {
            taut_rc_inc(val);
        }
        *fp.add(1) = val;
        if is_rc && old != 0 {
            taut_rc_dec(old);
        }
    }
    0
}

struct TautChannelInner {
    state: Mutex<(VecDeque<i64>, bool)>,
    capacity: usize, // 0 = unbounded, >0 = bounded backpressure capacity
    cv_not_empty: Condvar,
    cv_not_full: Condvar,
}

pub(crate) fn drop_channel_handle(raw: i64, is_rc: bool) {
    if raw != 0 {
        unsafe {
            let boxed = Box::from_raw(raw as *mut TautChannelInner);
            if is_rc {
                let mut g = boxed.state.lock().unwrap();
                while let Some(v) = g.0.pop_front() {
                    if v != 0 {
                        taut_rc_dec(v);
                    }
                }
            }
        }
    }
}

fn alloc_channel_inner(capacity: usize, elem_is_rc: i64) -> i64 {
    let inner = Box::into_raw(Box::new(TautChannelInner {
        state: Mutex::new((VecDeque::new(), false)),
        capacity,
        cv_not_empty: Condvar::new(),
        cv_not_full: Condvar::new(),
    }));
    let obj = taut_rc_alloc(TAG_CHANNEL, 2) as *mut ObjHeader;
    unsafe {
        let fp = fields_ptr(obj);
        *fp = inner as i64;
        *fp.add(1) = if elem_is_rc != 0 { 1 } else { 0 };
    }
    obj as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_chan_new(elem_is_rc: i64) -> i64 {
    alloc_channel_inner(0, elem_is_rc)
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_chan_bounded(cap: i64, elem_is_rc: i64) -> i64 {
    let bounded_cap = if cap <= 0 { 1usize } else { cap as usize };
    alloc_channel_inner(bounded_cap, elem_is_rc)
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_chan_send(ch: i64, val: i64) -> i64 {
    if ch == 0 {
        return 0;
    }
    unsafe {
        let fp = fields_ptr(ch as *mut ObjHeader);
        let inner = &*(*fp as *const TautChannelInner);
        let is_rc = *fp.add(1) != 0;
        let mut g = inner.state.lock().unwrap();
        let in_jit = crate::perceus::current_jit_exec().is_some();
        while inner.capacity > 0 && g.0.len() >= inner.capacity && !g.1 {
            if in_jit {
                if crate::perceus::taut_rt_has_host_error() != 0 {
                    return 0;
                }
                let (guard, _) = inner
                    .cv_not_full
                    .wait_timeout(g, Duration::from_millis(5))
                    .unwrap();
                g = guard;
            } else {
                g = inner.cv_not_full.wait(g).unwrap();
            }
        }
        if g.1 {
            return 0;
        }
        if is_rc && val != 0 {
            taut_rc_inc(val);
        }
        g.0.push_back(val);
        inner.cv_not_empty.notify_one();
        1
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_chan_try_send(ch: i64, val: i64) -> i64 {
    if ch == 0 {
        return 0;
    }
    unsafe {
        let fp = fields_ptr(ch as *mut ObjHeader);
        let inner = &*(*fp as *const TautChannelInner);
        let is_rc = *fp.add(1) != 0;
        let mut g = inner.state.lock().unwrap();
        if g.1 || (inner.capacity > 0 && g.0.len() >= inner.capacity) {
            return 0;
        }
        if is_rc && val != 0 {
            taut_rc_inc(val);
        }
        g.0.push_back(val);
        inner.cv_not_empty.notify_one();
        1
    }
}

fn make_option_val(val: Option<i64>, is_rc: bool) -> i64 {
    match val {
        Some(v) => {
            let opt = taut_rc_alloc(TAG_SOME, 1) as *mut ObjHeader;
            if is_rc {
                taut_rc_set_rc_mask(opt as i64, 1);
            }
            unsafe {
                *fields_ptr(opt) = v;
            }
            opt as i64
        }
        None => taut_rc_alloc(TAG_NONE, 0),
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_chan_recv(ch: i64) -> i64 {
    if ch == 0 {
        return make_option_val(None, false);
    }
    unsafe {
        let fp = fields_ptr(ch as *mut ObjHeader);
        let inner = &*(*fp as *const TautChannelInner);
        let is_rc = *fp.add(1) != 0;
        let mut g = inner.state.lock().unwrap();
        let in_jit = crate::perceus::current_jit_exec().is_some();
        loop {
            if let Some(v) = g.0.pop_front() {
                if inner.capacity > 0 {
                    inner.cv_not_full.notify_one();
                }
                return make_option_val(Some(v), is_rc);
            }
            if g.1 {
                return make_option_val(None, is_rc);
            }
            if in_jit {
                if crate::perceus::taut_rt_has_host_error() != 0 {
                    return 0;
                }
                let (guard, _) = inner
                    .cv_not_empty
                    .wait_timeout(g, Duration::from_millis(5))
                    .unwrap();
                g = guard;
            } else {
                g = inner.cv_not_empty.wait(g).unwrap();
            }
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_chan_try_recv(ch: i64) -> i64 {
    if ch == 0 {
        return make_option_val(None, false);
    }
    unsafe {
        let fp = fields_ptr(ch as *mut ObjHeader);
        let inner = &*(*fp as *const TautChannelInner);
        let is_rc = *fp.add(1) != 0;
        let mut g = inner.state.lock().unwrap();
        let item = g.0.pop_front();
        if item.is_some() && inner.capacity > 0 {
            inner.cv_not_full.notify_one();
        }
        make_option_val(item, is_rc)
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_chan_close(ch: i64) -> i64 {
    if ch == 0 {
        return 0;
    }
    unsafe {
        let inner = &*(*fields_ptr(ch as *mut ObjHeader) as *const TautChannelInner);
        let mut g = inner.state.lock().unwrap();
        g.1 = true;
        inner.cv_not_empty.notify_all();
        inner.cv_not_full.notify_all();
    }
    0
}

// =========================================================================
// 5. Real Non-Blocking TCP Sockets (`std::net`)
// =========================================================================

enum NetHandle {
    Listener(TcpListener),
    Stream(TcpStream),
    Udp(UdpSocket),
    #[cfg(unix)]
    UnixListener(UnixListener),
    #[cfg(unix)]
    UnixStream(UnixStream),
}

static NEXT_NET_ID: AtomicI64 = AtomicI64::new(1);

fn net_table() -> &'static Mutex<BTreeMap<i64, NetHandle>> {
    static TABLE: OnceLock<Mutex<BTreeMap<i64, NetHandle>>> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(BTreeMap::new()))
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_net_tcp_listen(addr_text: i64) -> i64 {
    let addr = read_text(addr_text);
    match TcpListener::bind(&addr) {
        Ok(l) => {
            let id = NEXT_NET_ID.fetch_add(1, Ordering::SeqCst);
            net_table().lock().unwrap().insert(id, NetHandle::Listener(l));
            id
        }
        Err(_) => -1,
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_net_tcp_local_port(handle: i64) -> i64 {
    let tbl = net_table().lock().unwrap();
    match tbl.get(&handle) {
        Some(NetHandle::Listener(l)) => l.local_addr().map(|a| a.port() as i64).unwrap_or(-1),
        Some(NetHandle::Stream(s)) => s.local_addr().map(|a| a.port() as i64).unwrap_or(-1),
        Some(NetHandle::Udp(u)) => u.local_addr().map(|a| a.port() as i64).unwrap_or(-1),
        _ => -1,
    }
}

thread_local! {
    static LAST_WOULD_BLOCK: Cell<bool> = const { Cell::new(false) };
    static LAST_UDP_PEER: RefCell<String> = const { RefCell::new(String::new()) };
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_net_tcp_accept(listener_handle: i64) -> i64 {
    LAST_WOULD_BLOCK.with(|c| c.set(false));
    let cloned = {
        let tbl = net_table().lock().unwrap();
        match tbl.get(&listener_handle) {
            Some(NetHandle::Listener(l)) => l.try_clone().ok(),
            _ => None,
        }
    };
    let Some(l) = cloned else {
        return -1;
    };
    match l.accept() {
        Ok((stream, _)) => {
            let _ = stream.set_nodelay(true);
            let id = NEXT_NET_ID.fetch_add(1, Ordering::SeqCst);
            net_table().lock().unwrap().insert(id, NetHandle::Stream(stream));
            id
        }
        Err(e) => {
            if e.kind() == ErrorKind::WouldBlock {
                LAST_WOULD_BLOCK.with(|c| c.set(true));
            }
            -1
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_net_tcp_connect(addr_text: i64) -> i64 {
    let addr = read_text(addr_text);
    match TcpStream::connect(&addr) {
        Ok(s) => {
            let _ = s.set_nodelay(true);
            let id = NEXT_NET_ID.fetch_add(1, Ordering::SeqCst);
            net_table().lock().unwrap().insert(id, NetHandle::Stream(s));
            id
        }
        Err(_) => -1,
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_net_set_nonblocking(handle: i64, nonblocking: i64) -> i64 {
    let tbl = net_table().lock().unwrap();
    let nb = nonblocking != 0;
    let res = match tbl.get(&handle) {
        Some(NetHandle::Listener(l)) => l.set_nonblocking(nb),
        Some(NetHandle::Stream(s)) => s.set_nonblocking(nb),
        Some(NetHandle::Udp(u)) => u.set_nonblocking(nb),
        #[cfg(unix)]
        Some(NetHandle::UnixListener(l)) => l.set_nonblocking(nb),
        #[cfg(unix)]
        Some(NetHandle::UnixStream(s)) => s.set_nonblocking(nb),
        None => return 0,
    };
    if res.is_ok() { 1 } else { 0 }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_net_set_nodelay(handle: i64, nodelay: i64) -> i64 {
    let tbl = net_table().lock().unwrap();
    let res = match tbl.get(&handle) {
        Some(NetHandle::Stream(s)) => s.set_nodelay(nodelay != 0),
        _ => return 0,
    };
    if res.is_ok() { 1 } else { 0 }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_net_last_would_block() -> i64 {
    if LAST_WOULD_BLOCK.with(|c| c.get()) { 1 } else { 0 }
}

enum StreamClone {
    Tcp(TcpStream),
    #[cfg(unix)]
    Unix(UnixStream),
}

impl StreamClone {
    fn read_buf(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self {
            StreamClone::Tcp(s) => s.read(buf),
            #[cfg(unix)]
            StreamClone::Unix(s) => s.read(buf),
        }
    }

    fn write_all_buf(&mut self, data: &[u8]) -> std::io::Result<()> {
        match self {
            StreamClone::Tcp(s) => s.write_all(data),
            #[cfg(unix)]
            StreamClone::Unix(s) => s.write_all(data),
        }
    }
}

fn clone_stream_handle(stream_handle: i64) -> Option<StreamClone> {
    let tbl = net_table().lock().unwrap();
    match tbl.get(&stream_handle) {
        Some(NetHandle::Stream(s)) => s.try_clone().ok().map(StreamClone::Tcp),
        #[cfg(unix)]
        Some(NetHandle::UnixStream(s)) => s.try_clone().ok().map(StreamClone::Unix),
        _ => None,
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_net_read(stream_handle: i64, max_bytes: i64) -> i64 {
    LAST_WOULD_BLOCK.with(|c| c.set(false));
    let Some(mut s) = clone_stream_handle(stream_handle) else {
        return taut_bytes_new(0);
    };
    let cap = max_bytes.clamp(1, 1024 * 1024) as usize;
    let mut buf = vec![0u8; cap];
    match s.read_buf(&mut buf) {
        Ok(n) => {
            let words = n.div_ceil(8).max(1);
            let obj = taut_rc_alloc(TAG_BYTES, words as i64) as *mut ObjHeader;
            unsafe {
                (*obj).len = n as i64;
                if n > 0 {
                    std::ptr::copy_nonoverlapping(buf.as_ptr(), fields_ptr(obj) as *mut u8, n);
                }
            }
            obj as i64
        }
        Err(e) => {
            if e.kind() == ErrorKind::WouldBlock {
                LAST_WOULD_BLOCK.with(|c| c.set(true));
            }
            taut_bytes_new(0)
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_net_read_text(stream_handle: i64, max_bytes: i64) -> i64 {
    LAST_WOULD_BLOCK.with(|c| c.set(false));
    let Some(mut s) = clone_stream_handle(stream_handle) else {
        return make_text("");
    };
    let cap = max_bytes.clamp(1, 1024 * 1024) as usize;
    let mut buf = vec![0u8; cap];
    match s.read_buf(&mut buf) {
        Ok(n) if n > 0 => {
            let words = (n + 1).div_ceil(8).max(1);
            let obj = taut_rc_alloc(TAG_TEXT, words as i64) as *mut ObjHeader;
            unsafe {
                (*obj).len = n as i64;
                let dst = fields_ptr(obj) as *mut u8;
                std::ptr::copy_nonoverlapping(buf.as_ptr(), dst, n);
                *dst.add(n) = 0;
            }
            obj as i64
        }
        Ok(_) => make_text(""),
        Err(e) => {
            if e.kind() == ErrorKind::WouldBlock {
                LAST_WOULD_BLOCK.with(|c| c.set(true));
            }
            make_text("")
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_net_write(stream_handle: i64, bytes_obj: i64) -> i64 {
    let Some(mut s) = clone_stream_handle(stream_handle) else {
        return -1;
    };
    let data = read_text_bytes(bytes_obj);
    match s.write_all_buf(data) {
        Ok(()) => data.len() as i64,
        Err(_) => -1,
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_net_write_text(stream_handle: i64, text_obj: i64) -> i64 {
    taut_net_write(stream_handle, text_obj)
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_net_close(handle: i64) -> i64 {
    net_table().lock().unwrap().remove(&handle);
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_net_udp_bind(addr_text: i64) -> i64 {
    let addr = read_text(addr_text);
    match UdpSocket::bind(&addr) {
        Ok(sock) => {
            let id = NEXT_NET_ID.fetch_add(1, Ordering::SeqCst);
            net_table().lock().unwrap().insert(id, NetHandle::Udp(sock));
            id
        }
        Err(_) => -1,
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_net_udp_local_port(handle: i64) -> i64 {
    let tbl = net_table().lock().unwrap();
    match tbl.get(&handle) {
        Some(NetHandle::Udp(u)) => u.local_addr().map(|a| a.port() as i64).unwrap_or(-1),
        _ => -1,
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_net_udp_send_to(handle: i64, bytes_obj: i64, addr_text: i64) -> i64 {
    let cloned = {
        let tbl = net_table().lock().unwrap();
        match tbl.get(&handle) {
            Some(NetHandle::Udp(u)) => u.try_clone().ok(),
            _ => None,
        }
    };
    let Some(u) = cloned else {
        return -1;
    };
    let addr = read_text(addr_text);
    let data = read_text_bytes(bytes_obj);
    match u.send_to(data, &addr) {
        Ok(n) => n as i64,
        Err(_) => -1,
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_net_udp_recv_from(handle: i64, max_bytes: i64) -> i64 {
    LAST_WOULD_BLOCK.with(|c| c.set(false));
    LAST_UDP_PEER.with(|p| p.borrow_mut().clear());
    let cloned = {
        let tbl = net_table().lock().unwrap();
        match tbl.get(&handle) {
            Some(NetHandle::Udp(u)) => u.try_clone().ok(),
            _ => None,
        }
    };
    let Some(u) = cloned else {
        return taut_bytes_new(0);
    };
    let cap = max_bytes.clamp(1, 65536) as usize;
    let mut buf = vec![0u8; cap];
    match u.recv_from(&mut buf) {
        Ok((n, peer)) => {
            LAST_UDP_PEER.with(|p| *p.borrow_mut() = peer.to_string());
            let words = n.div_ceil(8).max(1);
            let obj = taut_rc_alloc(TAG_BYTES, words as i64) as *mut ObjHeader;
            unsafe {
                (*obj).len = n as i64;
                if n > 0 {
                    std::ptr::copy_nonoverlapping(buf.as_ptr(), fields_ptr(obj) as *mut u8, n);
                }
            }
            obj as i64
        }
        Err(e) => {
            if e.kind() == ErrorKind::WouldBlock {
                LAST_WOULD_BLOCK.with(|c| c.set(true));
            }
            taut_bytes_new(0)
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_net_udp_last_peer() -> i64 {
    LAST_UDP_PEER.with(|p| make_text(&p.borrow()))
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_net_dns_lookup(host_text: i64) -> i64 {
    let host = read_text(host_text);
    let mut ips: Vec<String> = Vec::new();
    let target = if host.contains(':') {
        host.clone()
    } else {
        format!("{}:0", host)
    };
    if let Ok(iter) = target.to_socket_addrs() {
        for sa in iter {
            let s = sa.ip().to_string();
            if !ips.contains(&s) {
                ips.push(s);
            }
        }
    }
    let list = taut_rc_alloc(TAG_LIST, ips.len() as i64);
    taut_rc_set_rc_mask(list, RC_MASK_ALL as i64);
    unsafe {
        let fp = fields_ptr(list as *mut ObjHeader);
        for (i, ip) in ips.iter().enumerate() {
            *fp.add(i) = make_text(ip);
        }
    }
    list
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_net_unix_listen(path_text: i64) -> i64 {
    #[cfg(unix)]
    {
        let p = read_text(path_text);
        let _ = std::fs::remove_file(&p);
        match UnixListener::bind(&p) {
            Ok(l) => {
                let id = NEXT_NET_ID.fetch_add(1, Ordering::SeqCst);
                net_table().lock().unwrap().insert(id, NetHandle::UnixListener(l));
                id
            }
            Err(_) => -1,
        }
    }
    #[cfg(not(unix))]
    {
        let _ = path_text;
        -1
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_net_unix_accept(listener_handle: i64) -> i64 {
    LAST_WOULD_BLOCK.with(|c| c.set(false));
    #[cfg(unix)]
    {
        let cloned = {
            let tbl = net_table().lock().unwrap();
            match tbl.get(&listener_handle) {
                Some(NetHandle::UnixListener(l)) => l.try_clone().ok(),
                _ => None,
            }
        };
        let Some(l) = cloned else {
            return -1;
        };
        match l.accept() {
            Ok((stream, _)) => {
                let id = NEXT_NET_ID.fetch_add(1, Ordering::SeqCst);
                net_table().lock().unwrap().insert(id, NetHandle::UnixStream(stream));
                id
            }
            Err(e) => {
                if e.kind() == ErrorKind::WouldBlock {
                    LAST_WOULD_BLOCK.with(|c| c.set(true));
                }
                -1
            }
        }
    }
    #[cfg(not(unix))]
    {
        let _ = listener_handle;
        -1
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_net_unix_connect(path_text: i64) -> i64 {
    #[cfg(unix)]
    {
        let p = read_text(path_text);
        match UnixStream::connect(&p) {
            Ok(s) => {
                let id = NEXT_NET_ID.fetch_add(1, Ordering::SeqCst);
                net_table().lock().unwrap().insert(id, NetHandle::UnixStream(s));
                id
            }
            Err(_) => -1,
        }
    }
    #[cfg(not(unix))]
    {
        let _ = path_text;
        -1
    }
}

// =========================================================================
// 5b. OS Event Reactor (kqueue on macOS/BSD, epoll on Linux) & Monotonic Clock
// =========================================================================

fn mono_origin() -> &'static Instant {
    static ORIGIN: OnceLock<Instant> = OnceLock::new();
    ORIGIN.get_or_init(Instant::now)
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_time_now_ms() -> i64 {
    mono_origin().elapsed().as_millis() as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_time_now_ns() -> i64 {
    mono_origin().elapsed().as_nanos() as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_time_unix_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_time_local_offset_secs() -> i64 {
    #[cfg(unix)]
    {
        #[repr(C)]
        struct Tm {
            tm_sec: i32,
            tm_min: i32,
            tm_hour: i32,
            tm_mday: i32,
            tm_mon: i32,
            tm_year: i32,
            tm_wday: i32,
            tm_yday: i32,
            tm_isdst: i32,
            tm_gmtoff: isize,
            tm_zone: *const c_char,
        }
        unsafe extern "C" {
            fn localtime_r(timep: *const isize, result: *mut Tm) -> *mut Tm;
        }
        let now = taut_time_unix_secs() as isize;
        let mut tm = std::mem::MaybeUninit::<Tm>::zeroed();
        unsafe {
            if !localtime_r(&now, tm.as_mut_ptr()).is_null() {
                return tm.assume_init().tm_gmtoff as i64;
            }
        }
        0
    }
    #[cfg(windows)]
    {
        #[repr(C)]
        struct SystemTimeWin {
            year: u16,
            month: u16,
            dow: u16,
            day: u16,
            hour: u16,
            minute: u16,
            second: u16,
            millis: u16,
        }
        #[repr(C)]
        struct TimeZoneInfo {
            bias: i32,
            std_name: [u16; 32],
            std_date: SystemTimeWin,
            std_bias: i32,
            dst_name: [u16; 32],
            dst_date: SystemTimeWin,
            dst_bias: i32,
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetTimeZoneInformation(lp: *mut TimeZoneInfo) -> u32;
        }
        let mut tzi = std::mem::MaybeUninit::<TimeZoneInfo>::zeroed();
        unsafe {
            let mode = GetTimeZoneInformation(tzi.as_mut_ptr());
            let info = tzi.assume_init();
            let total_bias_mins = if mode == 2 {
                info.bias + info.dst_bias
            } else {
                info.bias + info.std_bias
            };
            // Windows Bias satisfies UTC = local + bias => local - UTC = -bias
            -(total_bias_mins as i64) * 60
        }
    }
    #[cfg(all(not(unix), not(windows)))]
    {
        0
    }
}

#[cfg(unix)]
#[allow(dead_code)]
fn handle_to_raw_fd(handle: i64) -> Option<i32> {
    let tbl = net_table().lock().unwrap();
    match tbl.get(&handle) {
        Some(NetHandle::Listener(l)) => Some(l.as_raw_fd()),
        Some(NetHandle::Stream(s)) => Some(s.as_raw_fd()),
        Some(NetHandle::Udp(u)) => Some(u.as_raw_fd()),
        Some(NetHandle::UnixListener(l)) => Some(l.as_raw_fd()),
        Some(NetHandle::UnixStream(s)) => Some(s.as_raw_fd()),
        None => None,
    }
}

#[cfg(target_os = "macos")]
mod os_reactor {
    use super::*;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct KEvent {
        ident: usize,
        filter: i16,
        flags: u16,
        fflags: u32,
        data: isize,
        udata: *mut c_void,
    }

    #[repr(C)]
    struct Timespec {
        tv_sec: isize,
        tv_nsec: isize,
    }

    const EVFILT_READ: i16 = -1;
    const EVFILT_WRITE: i16 = -2;
    const EV_ADD: u16 = 0x0001;
    const EV_DELETE: u16 = 0x0002;
    const EV_ENABLE: u16 = 0x0004;
    const EV_RECEIPT: u16 = 0x0040;
    const EV_EOF: u16 = 0x8000;
    const EV_ERROR: u16 = 0x4000;
    const ENOENT_ERR: isize = 2;

    unsafe extern "C" {
        fn kqueue() -> i32;
        fn kevent(
            kq: i32,
            changelist: *const KEvent,
            nchanges: i32,
            eventlist: *mut KEvent,
            nevents: i32,
            timeout: *const Timespec,
        ) -> i32;
        fn close(fd: i32) -> i32;
    }

    pub fn new() -> i64 {
        unsafe { kqueue() as i64 }
    }

    pub fn register(rfd: i64, handle: i64, mask: i64, token: i64) -> i64 {
        let Some(fd) = handle_to_raw_fd(handle) else {
            return 0;
        };
        let changes = [
            if (mask & 1) != 0 {
                KEvent {
                    ident: fd as usize,
                    filter: EVFILT_READ,
                    flags: EV_ADD | EV_ENABLE | EV_RECEIPT,
                    fflags: 0,
                    data: 0,
                    udata: token as usize as *mut c_void,
                }
            } else {
                KEvent {
                    ident: fd as usize,
                    filter: EVFILT_READ,
                    flags: EV_DELETE | EV_RECEIPT,
                    ..Default::default()
                }
            },
            if (mask & 2) != 0 {
                KEvent {
                    ident: fd as usize,
                    filter: EVFILT_WRITE,
                    flags: EV_ADD | EV_ENABLE | EV_RECEIPT,
                    fflags: 0,
                    data: 0,
                    udata: token as usize as *mut c_void,
                }
            } else {
                KEvent {
                    ident: fd as usize,
                    filter: EVFILT_WRITE,
                    flags: EV_DELETE | EV_RECEIPT,
                    ..Default::default()
                }
            },
        ];
        let mut out = [KEvent::default(); 2];
        let rc = unsafe {
            kevent(
                rfd as i32,
                changes.as_ptr(),
                2,
                out.as_mut_ptr(),
                2,
                std::ptr::null(),
            )
        };
        if rc < 0 {
            return 0;
        }
        for ev in &out[..(rc as usize).min(2)] {
            if (ev.flags & EV_ERROR) != 0 && ev.data != 0 {
                let expected_enoent = ev.data == ENOENT_ERR
                    && ((ev.filter == EVFILT_READ && (mask & 1) == 0)
                        || (ev.filter == EVFILT_WRITE && (mask & 2) == 0));
                if !expected_enoent {
                    return 0;
                }
            }
        }
        1
    }

    pub fn remove(rfd: i64, handle: i64) -> i64 {
        let Some(fd) = handle_to_raw_fd(handle) else {
            return 0;
        };
        let changes = [
            KEvent {
                ident: fd as usize,
                filter: EVFILT_READ,
                flags: EV_DELETE,
                ..Default::default()
            },
            KEvent {
                ident: fd as usize,
                filter: EVFILT_WRITE,
                flags: EV_DELETE,
                ..Default::default()
            },
        ];
        unsafe {
            let _ = kevent(
                rfd as i32,
                changes.as_ptr(),
                2,
                std::ptr::null_mut(),
                0,
                std::ptr::null(),
            );
        }
        1
    }

    pub fn wait(rfd: i64, timeout_ms: i64, max_events: i64) -> i64 {
        if rfd < 0 {
            return taut_rc_alloc(TAG_LIST, 0);
        }
        let cap = max_events.clamp(1, 1024) as usize;
        let mut evs = vec![KEvent::default(); cap];
        let deadline = if timeout_ms > 0 {
            Some(std::time::Instant::now() + std::time::Duration::from_millis(timeout_ms as u64))
        } else {
            None
        };
        let n = loop {
            let ts = if timeout_ms == 0 {
                Some(Timespec { tv_sec: 0, tv_nsec: 0 })
            } else if let Some(dl) = deadline {
                let rem = dl.saturating_duration_since(std::time::Instant::now());
                if rem.is_zero() {
                    break 0;
                }
                Some(Timespec {
                    tv_sec: rem.as_secs() as isize,
                    tv_nsec: rem.subsec_nanos() as isize,
                })
            } else {
                None
            };
            let rc = unsafe {
                kevent(
                    rfd as i32,
                    std::ptr::null(),
                    0,
                    evs.as_mut_ptr(),
                    cap as i32,
                    ts.as_ref().map(|t| t as *const Timespec).unwrap_or(std::ptr::null()),
                )
            };
            if rc < 0 && std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            break rc;
        };
        let count = n.max(0) as usize;
        let list = taut_rc_alloc(TAG_LIST, count as i64) as *mut ObjHeader;
        unsafe {
            let fp = fields_ptr(list);
            for i in 0..count {
                let ev = evs[i];
                let mut rev: i64 = 0;
                if ev.filter == EVFILT_READ {
                    rev |= 1;
                }
                if ev.filter == EVFILT_WRITE {
                    rev |= 2;
                }
                if (ev.flags & (EV_EOF | EV_ERROR)) != 0 {
                    rev |= 4;
                }
                let tok = ev.udata as usize as i64;
                *fp.add(i) = (tok << 8) | rev;
            }
        }
        list as i64
    }

    pub fn close_fd(rfd: i64) -> i64 {
        if rfd >= 0 {
            unsafe {
                let _ = close(rfd as i32);
            }
        }
        0
    }
}

#[cfg(target_os = "linux")]
mod os_reactor {
    use super::*;

    // Linux kernel ABI: `struct epoll_event` is packed (12 bytes) ONLY on x86_64;
    // on aarch64 and other 64-bit Linux architectures it has natural alignment (16 bytes).
    #[cfg(target_arch = "x86_64")]
    #[repr(C, packed)]
    #[derive(Clone, Copy, Default)]
    struct EpollEvent {
        events: u32,
        u64: u64,
    }

    #[cfg(not(target_arch = "x86_64"))]
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct EpollEvent {
        events: u32,
        u64: u64,
    }

    const EPOLL_CLOEXEC: i32 = 0o2000000;
    const EPOLL_CTL_ADD: i32 = 1;
    const EPOLL_CTL_DEL: i32 = 2;
    const EPOLL_CTL_MOD: i32 = 3;
    const EPOLLIN: u32 = 0x001;
    const EPOLLOUT: u32 = 0x004;
    const EPOLLERR: u32 = 0x008;
    const EPOLLHUP: u32 = 0x010;
    const EPOLLRDHUP: u32 = 0x2000;
    const EEXIST: i32 = 17;

    unsafe extern "C" {
        fn epoll_create1(flags: i32) -> i32;
        fn epoll_ctl(epfd: i32, op: i32, fd: i32, event: *mut EpollEvent) -> i32;
        fn epoll_wait(epfd: i32, events: *mut EpollEvent, maxevents: i32, timeout: i32) -> i32;
        fn close(fd: i32) -> i32;
    }

    pub fn new() -> i64 {
        unsafe { epoll_create1(EPOLL_CLOEXEC) as i64 }
    }

    pub fn register(rfd: i64, handle: i64, mask: i64, token: i64) -> i64 {
        if rfd < 0 {
            return 0;
        }
        let Some(fd) = handle_to_raw_fd(handle) else {
            return 0;
        };
        let mut events: u32 = 0;
        if (mask & 1) != 0 {
            events |= EPOLLIN | EPOLLRDHUP;
        }
        if (mask & 2) != 0 {
            events |= EPOLLOUT;
        }
        let mut ev = EpollEvent {
            events,
            u64: token as u64,
        };
        let rc = unsafe { epoll_ctl(rfd as i32, EPOLL_CTL_ADD, fd, &mut ev) };
        if rc == 0 {
            return 1;
        }
        // Match macOS `kqueue(EV_ADD)` semantics: re-registering an existing fd updates its mask/token.
        if std::io::Error::last_os_error().raw_os_error() == Some(EEXIST) {
            let rc2 = unsafe { epoll_ctl(rfd as i32, EPOLL_CTL_MOD, fd, &mut ev) };
            return if rc2 == 0 { 1 } else { 0 };
        }
        0
    }

    pub fn remove(rfd: i64, handle: i64) -> i64 {
        if rfd < 0 {
            return 0;
        }
        let Some(fd) = handle_to_raw_fd(handle) else {
            return 0;
        };
        unsafe {
            let _ = epoll_ctl(rfd as i32, EPOLL_CTL_DEL, fd, std::ptr::null_mut());
        }
        1
    }

    pub fn wait(rfd: i64, timeout_ms: i64, max_events: i64) -> i64 {
        if rfd < 0 {
            if timeout_ms > 0 {
                thread::sleep(Duration::from_millis(timeout_ms as u64));
            }
            return taut_rc_alloc(TAG_LIST, 0);
        }
        let cap = max_events.clamp(1, 1024) as usize;
        let mut evs = vec![EpollEvent::default(); cap];
        let deadline = if timeout_ms > 0 {
            Some(std::time::Instant::now() + std::time::Duration::from_millis(timeout_ms as u64))
        } else {
            None
        };
        let n = loop {
            let timeout = if timeout_ms < 0 {
                -1
            } else if timeout_ms == 0 {
                0
            } else if let Some(dl) = deadline {
                let rem = dl.saturating_duration_since(std::time::Instant::now());
                if rem.is_zero() {
                    break 0;
                }
                rem.as_millis().clamp(1, i32::MAX as u128) as i32
            } else {
                0
            };
            let rc = unsafe { epoll_wait(rfd as i32, evs.as_mut_ptr(), cap as i32, timeout) };
            if rc < 0 && std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            break rc;
        };
        let count = n.max(0) as usize;
        let list = taut_rc_alloc(TAG_LIST, count as i64) as *mut ObjHeader;
        unsafe {
            let fp = fields_ptr(list);
            for i in 0..count {
                let ev_flags = evs[i].events;
                let ev_data = evs[i].u64;
                let mut rev: i64 = 0;
                if (ev_flags & EPOLLIN) != 0 {
                    rev |= 1;
                }
                if (ev_flags & EPOLLOUT) != 0 {
                    rev |= 2;
                }
                if (ev_flags & (EPOLLHUP | EPOLLERR | EPOLLRDHUP)) != 0 {
                    rev |= 4;
                }
                let tok = ev_data as i64;
                *fp.add(i) = (tok << 8) | rev;
            }
        }
        list as i64
    }

    pub fn close_fd(rfd: i64) -> i64 {
        if rfd >= 0 {
            unsafe {
                let _ = close(rfd as i32);
            }
        }
        0
    }
}

#[cfg(target_os = "windows")]
mod os_reactor {
    use super::*;

    const POLLRDNORM: i16 = 0x0100;
    const POLLWRNORM: i16 = 0x0010;
    const POLLERR: i16 = 0x0001;
    const POLLHUP: i16 = 0x0002;
    const POLLNVAL: i16 = 0x0004;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct WsaPollFd {
        fd: usize,
        events: i16,
        revents: i16,
    }

    #[link(name = "ws2_32")]
    unsafe extern "system" {
        fn WSAPoll(fd_array: *mut WsaPollFd, fds: u32, timeout: i32) -> i32;
    }

    struct WinReactorState {
        entries: Vec<(i64, usize, i16, i64)>, // (handle, raw_socket, events, token)
    }

    static NEXT_WR: AtomicI64 = AtomicI64::new(1);
    fn wr_table() -> &'static Mutex<BTreeMap<i64, WinReactorState>> {
        static TBL: OnceLock<Mutex<BTreeMap<i64, WinReactorState>>> = OnceLock::new();
        TBL.get_or_init(|| Mutex::new(BTreeMap::new()))
    }

    fn handle_to_raw_socket(handle: i64) -> Option<usize> {
        let tbl = net_table().lock().unwrap();
        match tbl.get(&handle) {
            Some(NetHandle::Listener(l)) => Some(l.as_raw_socket() as usize),
            Some(NetHandle::Stream(s)) => Some(s.as_raw_socket() as usize),
            Some(NetHandle::Udp(u)) => Some(u.as_raw_socket() as usize),
            None => None,
        }
    }

    pub fn new() -> i64 {
        let id = NEXT_WR.fetch_add(1, Ordering::SeqCst);
        wr_table().lock().unwrap().insert(id, WinReactorState { entries: Vec::new() });
        id
    }

    pub fn register(rfd: i64, handle: i64, mask: i64, token: i64) -> i64 {
        let Some(sock) = handle_to_raw_socket(handle) else { return 0; };
        let mut ev = 0i16;
        if (mask & 1) != 0 { ev |= POLLRDNORM; }
        if (mask & 2) != 0 { ev |= POLLWRNORM; }
        let mut tbl = wr_table().lock().unwrap();
        let Some(st) = tbl.get_mut(&rfd) else { return 0; };
        if let Some(e) = st.entries.iter_mut().find(|e| e.0 == handle) {
            e.1 = sock;
            e.2 = ev;
            e.3 = token;
        } else {
            st.entries.push((handle, sock, ev, token));
        }
        1
    }

    pub fn remove(rfd: i64, handle: i64) -> i64 {
        let mut tbl = wr_table().lock().unwrap();
        if let Some(st) = tbl.get_mut(&rfd) {
            st.entries.retain(|e| e.0 != handle);
            1
        } else {
            0
        }
    }

    pub fn wait(rfd: i64, timeout_ms: i64, max_events: i64) -> i64 {
        let snapshot: Vec<(WsaPollFd, i64)> = {
            let tbl = wr_table().lock().unwrap();
            match tbl.get(&rfd) {
                Some(st) => st
                    .entries
                    .iter()
                    .map(|&(_, sock, ev, tok)| (WsaPollFd { fd: sock, events: ev, revents: 0 }, tok))
                    .collect(),
                None => Vec::new(),
            }
        };
        if snapshot.is_empty() {
            if timeout_ms > 0 {
                thread::sleep(Duration::from_millis(timeout_ms as u64));
            }
            return taut_rc_alloc(TAG_LIST, 0);
        }
        let mut pfds: Vec<WsaPollFd> = snapshot.iter().map(|(p, _)| *p).collect();
        let rc = unsafe { WSAPoll(pfds.as_mut_ptr(), pfds.len() as u32, timeout_ms as i32) };
        if rc <= 0 {
            return taut_rc_alloc(TAG_LIST, 0);
        }
        let cap = max_events.clamp(1, 1024) as usize;
        let mut ready = Vec::new();
        for (i, p) in pfds.iter().enumerate() {
            if p.revents != 0 && ready.len() < cap {
                let mut rev = 0i64;
                if (p.revents & POLLRDNORM) != 0 { rev |= 1; }
                if (p.revents & POLLWRNORM) != 0 { rev |= 2; }
                if (p.revents & (POLLHUP | POLLERR | POLLNVAL)) != 0 { rev |= 4; }
                let tok = snapshot[i].1;
                ready.push((tok << 8) | rev);
            }
        }
        let list = taut_rc_alloc(TAG_LIST, ready.len() as i64) as *mut ObjHeader;
        unsafe {
            let fp = fields_ptr(list);
            for (i, v) in ready.iter().enumerate() {
                *fp.add(i) = *v;
            }
        }
        list as i64
    }

    pub fn close_fd(rfd: i64) -> i64 {
        wr_table().lock().unwrap().remove(&rfd);
        0
    }
}

#[cfg(all(not(target_os = "macos"), not(target_os = "linux"), not(target_os = "windows")))]
mod os_reactor {
    use super::*;
    pub fn new() -> i64 { 0 }
    pub fn register(_rfd: i64, _handle: i64, _mask: i64, _token: i64) -> i64 { 1 }
    pub fn remove(_rfd: i64, _handle: i64) -> i64 { 1 }
    pub fn wait(_rfd: i64, timeout_ms: i64, _max_events: i64) -> i64 {
        if timeout_ms > 0 {
            thread::sleep(Duration::from_millis(timeout_ms as u64));
        }
        taut_rc_alloc(TAG_LIST, 0)
    }
    pub fn close_fd(_rfd: i64) -> i64 { 0 }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_reactor_new() -> i64 {
    os_reactor::new()
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_reactor_add(rfd: i64, handle: i64, mask: i64, token: i64) -> i64 {
    os_reactor::register(rfd, handle, mask, token)
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_reactor_del(rfd: i64, handle: i64) -> i64 {
    os_reactor::remove(rfd, handle)
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_reactor_wait(rfd: i64, timeout_ms: i64, max_events: i64) -> i64 {
    os_reactor::wait(rfd, timeout_ms, max_events)
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_reactor_close(rfd: i64) -> i64 {
    os_reactor::close_fd(rfd)
}

// =========================================================================
// 6. SIMD Vector Runtime Primitives (JIT & Shared Representation)
// =========================================================================

fn simd_alloc(byte_size: usize) -> *mut ObjHeader {
    let words = byte_size.div_ceil(8).max(1);
    let obj = taut_rc_alloc(TAG_SIMD, words as i64) as *mut ObjHeader;
    unsafe {
        (*obj).len = byte_size as i64;
    }
    obj
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_simd_f32x4_new(a: i64, b: i64, c: i64, d: i64) -> i64 {
    let obj = simd_alloc(16);
    unsafe {
        let p = fields_ptr(obj) as *mut f32;
        *p.add(0) = f32::from_bits(a as u32);
        *p.add(1) = f32::from_bits(b as u32);
        *p.add(2) = f32::from_bits(c as u32);
        *p.add(3) = f32::from_bits(d as u32);
    }
    obj as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_simd_f32x4_splat(v: i64) -> i64 {
    taut_simd_f32x4_new(v, v, v, v)
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_simd_f32x4_lane(vec: i64, idx: i64) -> i64 {
    if vec == 0 || !(0..4).contains(&idx) {
        return 0;
    }
    unsafe { (*(fields_ptr(vec as *mut ObjHeader) as *const u32).add(idx as usize)) as i64 }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_simd_f32x4_binop(a: i64, b: i64, op: i64) -> i64 {
    let out = simd_alloc(16);
    unsafe {
        let pa = fields_ptr(a as *mut ObjHeader) as *const f32;
        let pb = fields_ptr(b as *mut ObjHeader) as *const f32;
        let po = fields_ptr(out) as *mut f32;
        for i in 0..4 {
            let x = *pa.add(i);
            let y = *pb.add(i);
            *po.add(i) = match op {
                0 => x + y,
                1 => x - y,
                2 => x * y,
                3 => x / y,
                4 => x.min(y),
                _ => x.max(y),
            };
        }
    }
    out as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_simd_f32x4_fma(a: i64, b: i64, c: i64) -> i64 {
    let out = simd_alloc(16);
    unsafe {
        let pa = fields_ptr(a as *mut ObjHeader) as *const f32;
        let pb = fields_ptr(b as *mut ObjHeader) as *const f32;
        let pc = fields_ptr(c as *mut ObjHeader) as *const f32;
        let po = fields_ptr(out) as *mut f32;
        for i in 0..4 {
            *po.add(i) = (*pa.add(i)).mul_add(*pb.add(i), *pc.add(i));
        }
    }
    out as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_simd_f32x4_reduce_sum(v: i64) -> i64 {
    if v == 0 {
        return 0;
    }
    unsafe {
        let p = fields_ptr(v as *mut ObjHeader) as *const f32;
        let s = *p + *p.add(1) + *p.add(2) + *p.add(3);
        s.to_bits() as i64
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_simd_f32x4_dot(a: i64, b: i64) -> i64 {
    unsafe {
        let pa = fields_ptr(a as *mut ObjHeader) as *const f32;
        let pb = fields_ptr(b as *mut ObjHeader) as *const f32;
        let mut s = 0.0f32;
        for i in 0..4 {
            s += *pa.add(i) * *pb.add(i);
        }
        s.to_bits() as i64
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_simd_f64x4_new(a: i64, b: i64, c: i64, d: i64) -> i64 {
    let obj = simd_alloc(32);
    unsafe {
        let p = fields_ptr(obj) as *mut i64;
        *p.add(0) = a;
        *p.add(1) = b;
        *p.add(2) = c;
        *p.add(3) = d;
    }
    obj as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_simd_f64x4_splat(v: i64) -> i64 {
    taut_simd_f64x4_new(v, v, v, v)
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_simd_f64x4_lane(vec: i64, idx: i64) -> i64 {
    if vec == 0 || !(0..4).contains(&idx) {
        return 0;
    }
    unsafe { *fields_ptr(vec as *mut ObjHeader).add(idx as usize) }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_simd_f64x4_binop(a: i64, b: i64, op: i64) -> i64 {
    let out = simd_alloc(32);
    unsafe {
        let pa = fields_ptr(a as *mut ObjHeader) as *const f64;
        let pb = fields_ptr(b as *mut ObjHeader) as *const f64;
        let po = fields_ptr(out) as *mut f64;
        for i in 0..4 {
            let x = *pa.add(i);
            let y = *pb.add(i);
            *po.add(i) = match op {
                0 => x + y,
                1 => x - y,
                2 => x * y,
                3 => x / y,
                4 => x.min(y),
                _ => x.max(y),
            };
        }
    }
    out as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_simd_f64x4_fma(a: i64, b: i64, c: i64) -> i64 {
    let out = simd_alloc(32);
    unsafe {
        let pa = fields_ptr(a as *mut ObjHeader) as *const f64;
        let pb = fields_ptr(b as *mut ObjHeader) as *const f64;
        let pc = fields_ptr(c as *mut ObjHeader) as *const f64;
        let po = fields_ptr(out) as *mut f64;
        for i in 0..4 {
            *po.add(i) = (*pa.add(i)).mul_add(*pb.add(i), *pc.add(i));
        }
    }
    out as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_simd_f64x4_reduce_sum(v: i64) -> i64 {
    if v == 0 {
        return 0;
    }
    unsafe {
        let p = fields_ptr(v as *mut ObjHeader) as *const f64;
        let s = *p + *p.add(1) + *p.add(2) + *p.add(3);
        s.to_bits() as i64
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_simd_f64x4_dot(a: i64, b: i64) -> i64 {
    unsafe {
        let pa = fields_ptr(a as *mut ObjHeader) as *const f64;
        let pb = fields_ptr(b as *mut ObjHeader) as *const f64;
        let s0 = (*pa.add(2)).mul_add(*pb.add(2), *pa * *pb);
        let s1 = (*pa.add(3)).mul_add(*pb.add(3), *pa.add(1) * *pb.add(1));
        (s0 + s1).to_bits() as i64
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_simd_i32x4_new(a: i64, b: i64, c: i64, d: i64) -> i64 {
    let obj = simd_alloc(16);
    unsafe {
        let p = fields_ptr(obj) as *mut i32;
        *p.add(0) = a as i32;
        *p.add(1) = b as i32;
        *p.add(2) = c as i32;
        *p.add(3) = d as i32;
    }
    obj as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_simd_i32x4_splat(v: i64) -> i64 {
    taut_simd_i32x4_new(v, v, v, v)
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_simd_i32x4_lane(vec: i64, idx: i64) -> i64 {
    if vec == 0 || !(0..4).contains(&idx) {
        return 0;
    }
    unsafe { (*(fields_ptr(vec as *mut ObjHeader) as *const i32).add(idx as usize)) as i64 }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_simd_i32x4_binop(a: i64, b: i64, op: i64) -> i64 {
    let out = simd_alloc(16);
    unsafe {
        let pa = fields_ptr(a as *mut ObjHeader) as *const i32;
        let pb = fields_ptr(b as *mut ObjHeader) as *const i32;
        let po = fields_ptr(out) as *mut i32;
        for i in 0..4 {
            let x = *pa.add(i);
            let y = *pb.add(i);
            *po.add(i) = match op {
                0 => x.wrapping_add(y),
                1 => x.wrapping_sub(y),
                _ => x.wrapping_mul(y),
            };
        }
    }
    out as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_simd_i32x4_reduce_sum(v: i64) -> i64 {
    if v == 0 {
        return 0;
    }
    unsafe {
        let p = fields_ptr(v as *mut ObjHeader) as *const i32;
        (*p).wrapping_add(*p.add(1))
            .wrapping_add(*p.add(2))
            .wrapping_add(*p.add(3)) as i64
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_simd_i64x4_new(a: i64, b: i64, c: i64, d: i64) -> i64 {
    let obj = simd_alloc(32);
    unsafe {
        let p = fields_ptr(obj);
        *p.add(0) = a;
        *p.add(1) = b;
        *p.add(2) = c;
        *p.add(3) = d;
    }
    obj as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_simd_i64x4_splat(v: i64) -> i64 {
    taut_simd_i64x4_new(v, v, v, v)
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_simd_i64x4_lane(vec: i64, idx: i64) -> i64 {
    if vec == 0 || !(0..4).contains(&idx) {
        return 0;
    }
    unsafe { *fields_ptr(vec as *mut ObjHeader).add(idx as usize) }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_simd_i64x4_binop(a: i64, b: i64, op: i64) -> i64 {
    let out = simd_alloc(32);
    unsafe {
        let pa = fields_ptr(a as *mut ObjHeader);
        let pb = fields_ptr(b as *mut ObjHeader);
        let po = fields_ptr(out);
        for i in 0..4 {
            let x = *pa.add(i);
            let y = *pb.add(i);
            *po.add(i) = match op {
                0 => x.wrapping_add(y),
                1 => x.wrapping_sub(y),
                _ => x.wrapping_mul(y),
            };
        }
    }
    out as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_simd_i64x4_reduce_sum(v: i64) -> i64 {
    if v == 0 {
        return 0;
    }
    unsafe {
        let p = fields_ptr(v as *mut ObjHeader);
        (*p).wrapping_add(*p.add(1))
            .wrapping_add(*p.add(2))
            .wrapping_add(*p.add(3))
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_simd_u8x16_splat(v: i64) -> i64 {
    let obj = simd_alloc(16);
    unsafe {
        std::ptr::write_bytes(fields_ptr(obj) as *mut u8, (v & 0xFF) as u8, 16);
    }
    obj as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_simd_u8x16_lane(vec: i64, idx: i64) -> i64 {
    if vec == 0 || !(0..16).contains(&idx) {
        return 0;
    }
    unsafe { (*(fields_ptr(vec as *mut ObjHeader) as *const u8).add(idx as usize)) as i64 }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_simd_u8x16_set_lane(vec: i64, idx: i64, val: i64) -> i64 {
    let uniq = taut_rc_ensure_unique(vec);
    if uniq != 0 && (0..16).contains(&idx) {
        unsafe {
            *(fields_ptr(uniq as *mut ObjHeader) as *mut u8).add(idx as usize) = (val & 0xFF) as u8;
        }
    }
    uniq
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_simd_u8x16_binop(a: i64, b: i64, op: i64) -> i64 {
    let out = simd_alloc(16);
    unsafe {
        let pa = fields_ptr(a as *mut ObjHeader) as *const u8;
        let pb = fields_ptr(b as *mut ObjHeader) as *const u8;
        let po = fields_ptr(out) as *mut u8;
        for i in 0..16 {
            let x = *pa.add(i);
            let y = *pb.add(i);
            *po.add(i) = match op {
                0 => x.wrapping_add(y),
                1 => x.wrapping_sub(y),
                _ => x ^ y,
            };
        }
    }
    out as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_simd_u8x16_reduce_sum(v: i64) -> i64 {
    if v == 0 {
        return 0;
    }
    unsafe {
        let p = fields_ptr(v as *mut ObjHeader) as *const u8;
        let mut s = 0i64;
        for i in 0..16 {
            s += *p.add(i) as i64;
        }
        s
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_simd_bytes_cmpeq_mask16(buf: i64, off: i64, target: i64) -> i64 {
    if buf == 0 || off < 0 {
        return 0;
    }
    unsafe {
        let hdr = buf as *mut ObjHeader;
        let len = (*hdr).len.max(0) as usize;
        let o = off as usize;
        if o.saturating_add(16) > len {
            return 0;
        }
        let p = (fields_ptr(hdr) as *const u8).add(o);
        let t = (target & 0xFF) as u8;
        let mut mask = 0i64;
        for i in 0..16 {
            if *p.add(i) == t {
                mask |= 1i64 << i;
            }
        }
        mask
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_simd_bytes_cmplt_mask16(buf: i64, off: i64, bound: i64) -> i64 {
    if buf == 0 || off < 0 {
        return 0;
    }
    unsafe {
        let hdr = buf as *mut ObjHeader;
        let len = (*hdr).len.max(0) as usize;
        let o = off as usize;
        if o.saturating_add(16) > len {
            return 0;
        }
        let p = (fields_ptr(hdr) as *const u8).add(o);
        let b = (bound & 0xFF) as u8;
        let mut mask = 0i64;
        for i in 0..16 {
            if *p.add(i) < b {
                mask |= 1i64 << i;
            }
        }
        mask
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_simd_bytes_cmpgt_mask16(buf: i64, off: i64, bound: i64) -> i64 {
    if buf == 0 || off < 0 {
        return 0;
    }
    unsafe {
        let hdr = buf as *mut ObjHeader;
        let len = (*hdr).len.max(0) as usize;
        let o = off as usize;
        if o.saturating_add(16) > len {
            return 0;
        }
        let p = (fields_ptr(hdr) as *const u8).add(o);
        let b = (bound & 0xFF) as u8;
        let mut mask = 0i64;
        for i in 0..16 {
            if *p.add(i) > b {
                mask |= 1i64 << i;
            }
        }
        mask
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_simd_u8x16_load_bytes(buf: i64, off: i64) -> i64 {
    let out = simd_alloc(16);
    unsafe {
        let po = fields_ptr(out) as *mut u8;
        std::ptr::write_bytes(po, 0, 16);
        if buf != 0 && off >= 0 {
            let hdr = buf as *mut ObjHeader;
            let len = (*hdr).len.max(0) as usize;
            let o = off as usize;
            if o < len {
                let avail = (len - o).min(16);
                let src = (fields_ptr(hdr) as *const u8).add(o);
                std::ptr::copy_nonoverlapping(src, po, avail);
            }
        }
    }
    out as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_simd_u8x16_cmpeq_mask(v: i64, target: i64) -> i64 {
    if v == 0 {
        return 0;
    }
    unsafe {
        let p = fields_ptr(v as *mut ObjHeader) as *const u8;
        let t = (target & 0xFF) as u8;
        let mut mask = 0i64;
        for i in 0..16 {
            if *p.add(i) == t {
                mask |= 1i64 << i;
            }
        }
        mask
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_simd_u8x16_cmpeq_vec_mask(a: i64, b: i64) -> i64 {
    if a == 0 || b == 0 {
        return 0;
    }
    unsafe {
        let pa = fields_ptr(a as *mut ObjHeader) as *const u8;
        let pb = fields_ptr(b as *mut ObjHeader) as *const u8;
        let mut mask = 0i64;
        for i in 0..16 {
            if *pa.add(i) == *pb.add(i) {
                mask |= 1i64 << i;
            }
        }
        mask
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_simd_u8x16_cmplt_mask(v: i64, bound: i64) -> i64 {
    if v == 0 {
        return 0;
    }
    unsafe {
        let p = fields_ptr(v as *mut ObjHeader) as *const u8;
        let b = (bound & 0xFF) as u8;
        let mut mask = 0i64;
        for i in 0..16 {
            if *p.add(i) < b {
                mask |= 1i64 << i;
            }
        }
        mask
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_simd_u8x16_shuffle(table: i64, indices: i64) -> i64 {
    let out = simd_alloc(16);
    unsafe {
        let po = fields_ptr(out) as *mut u8;
        std::ptr::write_bytes(po, 0, 16);
        if table != 0 && indices != 0 {
            let pt = fields_ptr(table as *mut ObjHeader) as *const u8;
            let pi = fields_ptr(indices as *mut ObjHeader) as *const u8;
            for i in 0..16 {
                let idx = *pi.add(i);
                *po.add(i) = if idx < 16 { *pt.add(idx as usize) } else { 0 };
            }
        }
    }
    out as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_simd_f32x4_load(xs: i64, off: i64) -> i64 {
    let out = simd_alloc(16);
    unsafe {
        let po = fields_ptr(out) as *mut f32;
        for i in 0..4 {
            *po.add(i) = 0.0f32;
        }
        if xs != 0 && off >= 0 {
            let hdr = xs as *mut ObjHeader;
            let len = (*hdr).len.max(0) as usize;
            let o = off as usize;
            if o < len {
                let avail = (len - o).min(4);
                if (*hdr).tag == 19 {
                    let src = (fields_ptr(hdr) as *const f32).add(o);
                    for i in 0..avail {
                        *po.add(i) = *src.add(i);
                    }
                } else {
                    let src = fields_ptr(hdr).add(o);
                    for i in 0..avail {
                        *po.add(i) = f32::from_bits(*src.add(i) as u32);
                    }
                }
            }
        }
    }
    out as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_simd_f64x4_load(xs: i64, off: i64) -> i64 {
    let out = simd_alloc(32);
    unsafe {
        let po = fields_ptr(out) as *mut f64;
        for i in 0..4 {
            *po.add(i) = 0.0f64;
        }
        if xs != 0 && off >= 0 {
            let hdr = xs as *mut ObjHeader;
            let len = (*hdr).len.max(0) as usize;
            let o = off as usize;
            if o < len {
                let avail = (len - o).min(4);
                let src = (fields_ptr(hdr) as *const f64).add(o);
                for i in 0..avail {
                    *po.add(i) = *src.add(i);
                }
            }
        }
    }
    out as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_simd_f32x4_select(mask: i64, a: i64, b: i64) -> i64 {
    let out = simd_alloc(16);
    unsafe {
        let pa = fields_ptr(a as *mut ObjHeader) as *const f32;
        let pb = fields_ptr(b as *mut ObjHeader) as *const f32;
        let po = fields_ptr(out) as *mut f32;
        for i in 0..4 {
            *po.add(i) = if ((mask >> i) & 1) != 0 { *pa.add(i) } else { *pb.add(i) };
        }
    }
    out as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_simd_f64x4_select(mask: i64, a: i64, b: i64) -> i64 {
    let out = simd_alloc(32);
    unsafe {
        let pa = fields_ptr(a as *mut ObjHeader) as *const f64;
        let pb = fields_ptr(b as *mut ObjHeader) as *const f64;
        let po = fields_ptr(out) as *mut f64;
        for i in 0..4 {
            *po.add(i) = if ((mask >> i) & 1) != 0 { *pa.add(i) } else { *pb.add(i) };
        }
    }
    out as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_simd_f32x8_splat(v: i64) -> i64 {
    let out = simd_alloc(32);
    unsafe {
        let f = f32::from_bits(v as u32);
        let po = fields_ptr(out) as *mut f32;
        for i in 0..8 {
            *po.add(i) = f;
        }
    }
    out as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_simd_f32x8_from_halves(lo: i64, hi: i64) -> i64 {
    let out = simd_alloc(32);
    unsafe {
        let plo = fields_ptr(lo as *mut ObjHeader) as *const f32;
        let phi = fields_ptr(hi as *mut ObjHeader) as *const f32;
        let po = fields_ptr(out) as *mut f32;
        for i in 0..4 {
            *po.add(i) = *plo.add(i);
            *po.add(i + 4) = *phi.add(i);
        }
    }
    out as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_simd_f32x8_load(xs: i64, off: i64) -> i64 {
    let out = simd_alloc(32);
    unsafe {
        let po = fields_ptr(out) as *mut f32;
        for i in 0..8 {
            *po.add(i) = 0.0f32;
        }
        if xs != 0 && off >= 0 {
            let hdr = xs as *mut ObjHeader;
            let len = (*hdr).len.max(0) as usize;
            let o = off as usize;
            if o < len {
                let avail = (len - o).min(8);
                if (*hdr).tag == 19 {
                    let src = (fields_ptr(hdr) as *const f32).add(o);
                    for i in 0..avail {
                        *po.add(i) = *src.add(i);
                    }
                } else {
                    let src = fields_ptr(hdr).add(o);
                    for i in 0..avail {
                        *po.add(i) = f32::from_bits(*src.add(i) as u32);
                    }
                }
            }
        }
    }
    out as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_simd_f32x8_lane(vec: i64, idx: i64) -> i64 {
    if vec == 0 || !(0..8).contains(&idx) {
        return 0;
    }
    unsafe { (*(fields_ptr(vec as *mut ObjHeader) as *const u32).add(idx as usize)) as i64 }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_simd_f32x8_binop(a: i64, b: i64, op: i64) -> i64 {
    let out = simd_alloc(32);
    unsafe {
        let pa = fields_ptr(a as *mut ObjHeader) as *const f32;
        let pb = fields_ptr(b as *mut ObjHeader) as *const f32;
        let po = fields_ptr(out) as *mut f32;
        for i in 0..8 {
            let x = *pa.add(i);
            let y = *pb.add(i);
            *po.add(i) = match op {
                0 => x + y,
                1 => x - y,
                2 => x * y,
                3 => x / y,
                4 => x.min(y),
                _ => x.max(y),
            };
        }
    }
    out as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_simd_f32x8_fma(a: i64, b: i64, c: i64) -> i64 {
    let out = simd_alloc(32);
    unsafe {
        let pa = fields_ptr(a as *mut ObjHeader) as *const f32;
        let pb = fields_ptr(b as *mut ObjHeader) as *const f32;
        let pc = fields_ptr(c as *mut ObjHeader) as *const f32;
        let po = fields_ptr(out) as *mut f32;
        for i in 0..8 {
            *po.add(i) = (*pa.add(i)).mul_add(*pb.add(i), *pc.add(i));
        }
    }
    out as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_simd_f32x8_reduce_sum(v: i64) -> i64 {
    if v == 0 {
        return 0;
    }
    unsafe {
        let p = fields_ptr(v as *mut ObjHeader) as *const f32;
        let mut s = 0.0f32;
        for i in 0..8 {
            s += *p.add(i);
        }
        s.to_bits() as i64
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_simd_f32x8_dot(a: i64, b: i64) -> i64 {
    unsafe {
        let pa = fields_ptr(a as *mut ObjHeader) as *const f32;
        let pb = fields_ptr(b as *mut ObjHeader) as *const f32;
        let mut s = 0.0f32;
        for i in 0..8 {
            s += *pa.add(i) * *pb.add(i);
        }
        s.to_bits() as i64
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_simd_f32x8_select(mask: i64, a: i64, b: i64) -> i64 {
    let out = simd_alloc(32);
    unsafe {
        let pa = fields_ptr(a as *mut ObjHeader) as *const f32;
        let pb = fields_ptr(b as *mut ObjHeader) as *const f32;
        let po = fields_ptr(out) as *mut f32;
        for i in 0..8 {
            *po.add(i) = if ((mask >> i) & 1) != 0 { *pa.add(i) } else { *pb.add(i) };
        }
    }
    out as i64
}

#[cfg(all(test, any(target_os = "macos", target_os = "linux")))]
mod reactor_tests {
    use super::*;

    #[test]
    fn reactor_wait_delivers_ready_tcp_listener_event() {
        let addr_txt = make_text("127.0.0.1:0");
        let lhandle = taut_net_tcp_listen(addr_txt);
        taut_rc_dec(addr_txt);
        assert!(lhandle > 0, "expected valid tcp listener handle");
        assert_eq!(taut_net_set_nonblocking(lhandle, 1), 1);

        let port = taut_net_tcp_local_port(lhandle);
        assert!(port > 0, "expected ephemeral port > 0");

        let rfd = taut_reactor_new();
        assert!(rfd >= 0, "expected valid reactor fd");
        assert_eq!(taut_reactor_add(rfd, lhandle, 1, 77), 1);
        // Re-registering same handle should succeed cleanly (epoll EPOLL_CTL_MOD / kqueue EV_ADD).
        assert_eq!(taut_reactor_add(rfd, lhandle, 1, 77), 1);

        let _client = TcpStream::connect(("127.0.0.1", port as u16))
            .expect("loopback client connect must succeed");

        let evs = taut_reactor_wait(rfd, 500, 16);
        assert!(evs != 0, "expected non-null event list");
        let hdr = unsafe { &*(evs as *const ObjHeader) };
        assert!(
            hdr.len >= 1,
            "expected at least 1 readable event on listening socket, got 0"
        );
        let first_ev = unsafe { *fields_ptr(evs as *mut ObjHeader) };
        let tok = first_ev >> 8;
        let rev = first_ev & 0xff;
        assert_eq!(tok, 77, "expected reactor token 77, got {}", tok);
        assert_ne!(rev & 1, 0, "expected EVENT_READ bit set, got rev={}", rev);
        taut_rc_dec(evs);

        let ahandle = taut_net_tcp_accept(lhandle);
        assert!(ahandle > 0, "expected accepted peer handle > 0");

        let _ = taut_reactor_del(rfd, lhandle);
        let _ = taut_reactor_close(rfd);
        let _ = taut_net_close(ahandle);
        let _ = taut_net_close(lhandle);
    }

    #[test]
    fn active_jit_guard_restores_tls_and_releases_owner_on_drop() {
        let tok1: JitOwnerToken = std::sync::Arc::new(1u64);
        let tok2: JitOwnerToken = std::sync::Arc::new(2u64);
        assert_eq!(std::sync::Arc::strong_count(&tok1), 1);
        assert_eq!(std::sync::Arc::strong_count(&tok2), 1);
        {
            let _g1 = enter_jit_owner(tok1.clone());
            assert_eq!(std::sync::Arc::strong_count(&tok1), 2);
            {
                let _g2 = enter_jit_owner(tok2.clone());
                assert_eq!(std::sync::Arc::strong_count(&tok2), 2);
                // `tok1` is stashed in `_g2.prev`, still held once more until `_g2` drops.
                assert_eq!(std::sync::Arc::strong_count(&tok1), 2);
            }
            // `_g2` dropped -> `tok2` released, `tok1` restored to TLS.
            assert_eq!(std::sync::Arc::strong_count(&tok2), 1);
            assert_eq!(std::sync::Arc::strong_count(&tok1), 2);
        }
        // `_g1` dropped -> TLS cleared, `tok1` released.
        assert_eq!(std::sync::Arc::strong_count(&tok1), 1);
        assert!(current_jit_owner().is_none());
    }
}

// Shared with native AOT executables via the std/gpu/runtime.taut companion source.
unsafe extern "C" {
    pub fn tn_linear_backend_status() -> i64;
    pub fn tn_linear_graph_run(a:*const f64,w:*const f64,b:*const f64,w2:*const f64,b2:*const f64,out:*mut f64,shape:*const i64) -> i64;
    pub fn tn_linear_relu_last() -> i64;
    pub fn tn_linear_relu_record(value: i64) -> i64;
    pub fn tn_linear_relu_metal_status() -> i64;
    pub fn tn_linear_relu_metal_run(a: *const f64, b: *const f64, bias: *const f64,
        out: *mut f64, m: i64, k: i64, n: i64) -> i64;
}
