use std::cell::RefCell;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

pub const TAG_ERR: i64 = 0;
pub const TAG_OK: i64 = 1;
pub const TAG_NONE: i64 = 2;
pub const TAG_SOME: i64 = 3;
pub const TAG_LIST: i64 = 4;
pub const TAG_TEXT: i64 = 5;
pub const TAG_ASYNC_FRAME: i64 = 6;
pub const TAG_DYN: i64 = 7;
pub const TAG_CLOSURE: i64 = 8;
pub const TAG_TUPLE: i64 = 9;
pub const TAG_BYTES: i64 = 10;
pub const TAG_SLICE: i64 = 11;
pub const TAG_CSTRUCT: i64 = 12;
pub const TAG_ATOMIC: i64 = 13;
pub const TAG_MUTEX: i64 = 14;
pub const TAG_CHANNEL: i64 = 15;
pub const TAG_SIMD: i64 = 16;
pub const TAG_ARRAY: i64 = 17;
pub const TAG_CELL: i64 = 24;
pub const TAG_WEAK: i64 = 25;
pub const TAG_ENUM_BASE: i64 = 100;
pub const TAG_RECORD_BASE: i64 = 10_000;
/// Sentinel `rc_mask` meaning EVERY element in `0..len` is an RC pointer (used for `List[T]` of RC `T`).
pub const RC_MASK_ALL: u64 = u64::MAX;
/// Sentinel `rc_mask` meaning `fields[len]` holds a static `*const u64` bitmap pointer for `>64`-field objects.
pub const RC_MASK_OVERFLOW: u64 = u64::MAX - 1;

static LAST_ASSERT_FAILED: AtomicI64 = AtomicI64::new(0);
static LAST_PRINTED: AtomicI64 = AtomicI64::new(0);
static ABORT_ON_HOST_ERROR: AtomicBool = AtomicBool::new(false);

/// Invocation-scoped host runtime error and Drop destructor state shared across
/// the root JIT thread and every `thread_spawn` / `task_spawn` worker spawned from it.
pub struct JitExecState {
    has_error: AtomicBool,
    message: Mutex<Option<String>>,
    has_drops: AtomicBool,
    drops: Mutex<BTreeMap<i64, (i64, bool)>>,
}

impl JitExecState {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            has_error: AtomicBool::new(false),
            message: Mutex::new(None),
            has_drops: AtomicBool::new(false),
            drops: Mutex::new(BTreeMap::new()),
        })
    }

    pub fn set_error(&self, msg: String) {
        if let Ok(mut guard) = self.message.lock() {
            if guard.is_none() {
                *guard = Some(msg);
            }
        }
        self.has_error.store(true, Ordering::Release);
    }

    pub fn has_error(&self) -> bool {
        self.has_error.load(Ordering::Acquire)
    }

    pub fn take_error(&self) -> Option<String> {
        self.message.lock().ok().and_then(|g| g.clone())
    }

    pub fn register_drop(&self, tag: i64, fn_ptr: i64, is_inout: bool) {
        if fn_ptr == 0 {
            return;
        }
        if let Ok(mut g) = self.drops.lock() {
            g.insert(tag, (fn_ptr, is_inout));
            self.has_drops.store(true, Ordering::Release);
        }
    }

    pub fn lookup_drop(&self, tag: i64) -> Option<(i64, bool)> {
        if !self.has_drops.load(Ordering::Acquire) {
            return None;
        }
        self.drops.lock().ok().and_then(|g| g.get(&tag).copied())
    }
}

static GLOBAL_HAS_DROPS: AtomicBool = AtomicBool::new(false);
static GLOBAL_DROPS: OnceLock<Mutex<BTreeMap<i64, (i64, bool)>>> = OnceLock::new();

fn lookup_active_drop(tag: i64) -> Option<(i64, bool)> {
    let from_exec = ACTIVE_JIT_EXEC.with(|slot| {
        slot.borrow()
            .as_ref()
            .and_then(|st| st.lookup_drop(tag))
    });
    if from_exec.is_some() {
        return from_exec;
    }
    if GLOBAL_HAS_DROPS.load(Ordering::Acquire) {
        if let Some(m) = GLOBAL_DROPS.get() {
            if let Ok(g) = m.lock() {
                return g.get(&tag).copied();
            }
        }
    }
    None
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_rc_register_drop(tag: i64, fn_ptr: i64, is_inout: i64) {
    if fn_ptr == 0 {
        return;
    }
    let inout = is_inout != 0;
    let handled = ACTIVE_JIT_EXEC.with(|slot| {
        if let Some(st) = slot.borrow().as_ref() {
            st.register_drop(tag, fn_ptr, inout);
            true
        } else {
            false
        }
    });
    if !handled {
        let m = GLOBAL_DROPS.get_or_init(|| Mutex::new(BTreeMap::new()));
        if let Ok(mut g) = m.lock() {
            g.insert(tag, (fn_ptr, inout));
            GLOBAL_HAS_DROPS.store(true, Ordering::Release);
        }
    }
}


/// JIT callback invoked by `crates/taut-rt/c/taut_perceus_core.c` during `taut_rc_free_slow`.
#[unsafe(no_mangle)]
pub extern "C" fn taut_jit_lookup_drop(tag: i64, out_is_inout: *mut i64) -> i64 {
    if let Some((fn_ptr, is_inout)) = lookup_active_drop(tag) {
        if !out_is_inout.is_null() {
            unsafe {
                *out_is_inout = if is_inout { 1 } else { 0 };
            }
        }
        fn_ptr
    } else {
        0
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_jit_drop_mutex(raw: i64) {
    crate::systems::drop_mutex_handle(raw);
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_jit_drop_channel(raw: i64, is_rc: i64) {
    crate::systems::drop_channel_handle(raw, is_rc != 0);
}

// Core Perceus RC, Weak, Text, List, Cell, and AsyncFrame ABI implemented once in
// `crates/taut-rt/c/taut_perceus_core.c` (shared bit-for-bit with LLVM AOT).
unsafe extern "C" {
    pub safe fn taut_rc_alloc(tag: i64, len: i64) -> i64;
    pub safe fn taut_rc_alloc_overflow(tag: i64, len: i64, bitmap_ptr: i64) -> i64;
    pub safe fn taut_rc_set_rc_mask(ptr: i64, mask: i64);
    pub safe fn taut_rc_inc(ptr: i64) -> i64;
    pub safe fn taut_rc_dec(ptr: i64);
    pub safe fn taut_rc_ensure_unique(ptr: i64) -> i64;
    pub safe fn taut_rc_drop_reuse(ptr: i64, tag: i64, len: i64, rc_mask: i64) -> i64;
    pub safe fn taut_rc_get_field(ptr: i64, idx: i64) -> i64;
    pub safe fn taut_rc_set_field(ptr: i64, idx: i64, val: i64);
    pub safe fn taut_rc_set_field_raw(ptr: i64, idx: i64, val: i64);
    pub safe fn taut_rc_get_tag(ptr: i64) -> i64;
    pub safe fn taut_rc_get_len(ptr: i64) -> i64;
    pub safe fn taut_weak_new(target: i64) -> i64;
    pub safe fn taut_weak_upgrade(weak_obj: i64) -> i64;
    pub safe fn taut_weak_is_alive(weak_obj: i64) -> i64;
    pub safe fn taut_text_new(data_ptr: i64, byte_len: i64) -> i64;
    pub safe fn taut_text_eq(a: i64, b: i64) -> i64;
    pub safe fn taut_list_push(ptr: i64, val: i64) -> i64;
    pub safe fn taut_list_filled(len: i64, init_val: i64, elem_is_rc: i64) -> i64;
    pub safe fn taut_list_pop_shrink(ptr: i64) -> i64;
    pub safe fn taut_cell_new(init_val: i64, elem_is_rc: i64) -> i64;
    pub safe fn taut_cell_get(cell: i64) -> i64;
    pub safe fn taut_cell_set(cell: i64, val: i64) -> i64;
    pub safe fn taut_async_frame_alloc(total_slots: i64, poll_fn_ptr: i64) -> i64;
    pub safe fn taut_async_frame_alloc_overflow(
        total_slots: i64,
        poll_fn_ptr: i64,
        bitmap_ptr: i64,
    ) -> i64;
    pub safe fn taut_async_yield_create(val: i64) -> i64;
    pub safe fn taut_async_poll_frame(frame: i64) -> i64;
    pub safe fn taut_async_block_on(frame: i64) -> i64;
    pub safe fn taut_async_take_result(frame: i64) -> i64;
    pub safe fn taut_async_wait_hint(frame: i64) -> i64;
    fn taut_perceus_reset_stats();
    fn taut_perceus_snapshot_stats(out: *mut i64);
}

pub type JitExecToken = Arc<JitExecState>;

#[derive(Clone, Copy)]
struct TraceFrame {
    fn_name: *const std::ffi::c_char,
    file: *const std::ffi::c_char,
    line: i64,
}

struct TraceStack {
    frames: [TraceFrame; 256],
    depth: usize,
}

impl TraceStack {
    const fn new() -> Self {
        Self {
            frames: [TraceFrame {
                fn_name: std::ptr::null(),
                file: std::ptr::null(),
                line: 0,
            }; 256],
            depth: 0,
        }
    }
}

thread_local! {
    static LAST_RUNTIME_ERROR: RefCell<Option<String>> = const { RefCell::new(None) };
    static LAST_BACKTRACE: RefCell<Option<String>> = const { RefCell::new(None) };
    static ACTIVE_JIT_EXEC: RefCell<Option<JitExecToken>> = const { RefCell::new(None) };
    static TRACE_STACK: RefCell<TraceStack> = const { RefCell::new(TraceStack::new()) };
}

pub struct ActiveJitExecGuard {
    prev: Option<JitExecToken>,
}

impl Drop for ActiveJitExecGuard {
    fn drop(&mut self) {
        let prev = self.prev.take();
        ACTIVE_JIT_EXEC.with(|slot| {
            *slot.borrow_mut() = prev;
        });
        reset_trace_stack();
    }
}

pub fn reset_trace_stack() {
    TRACE_STACK.with(|st| {
        st.borrow_mut().depth = 0;
    });
}

pub fn clear_backtrace() {
    LAST_BACKTRACE.with(|b| {
        *b.borrow_mut() = None;
    });
}

pub fn last_backtrace() -> Option<String> {
    LAST_BACKTRACE.with(|b| b.borrow().clone())
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_trace_push(fn_name_ptr: i64, file_ptr: i64, line: i64) {
    TRACE_STACK.with(|st| {
        let mut s = st.borrow_mut();
        if s.depth < 256 {
            let idx = s.depth;
            s.frames[idx] = TraceFrame {
                fn_name: fn_name_ptr as usize as *const std::ffi::c_char,
                file: file_ptr as usize as *const std::ffi::c_char,
                line,
            };
        }
        s.depth += 1;
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_trace_pop() {
    TRACE_STACK.with(|st| {
        let mut s = st.borrow_mut();
        if s.depth > 0 {
            s.depth -= 1;
        }
    });
}

fn cstr_ptr_to_str<'a>(p: *const std::ffi::c_char) -> &'a str {
    if p.is_null() {
        "<unknown>"
    } else {
        unsafe { std::ffi::CStr::from_ptr(p) }
            .to_str()
            .unwrap_or("<invalid-utf8>")
    }
}

pub fn format_trace_stack() -> String {
    TRACE_STACK.with(|st| {
        let s = st.borrow();
        let n = s.depth.min(256);
        let mut out = String::new();
        if n > 0 {
            out.push_str("stack backtrace:\n");
            for (idx, frame_idx) in (0..n).rev().enumerate() {
                let fr = s.frames[frame_idx];
                let fname = cstr_ptr_to_str(fr.fn_name);
                let ffile = cstr_ptr_to_str(fr.file);
                out.push_str(&format!("  {:2}: {} ({}:{})\n", idx, fname, ffile, fr.line));
            }
        }
        out
    })
}

fn record_host_error(msg: String, exit_code: i32) {
    LAST_BACKTRACE.with(|b| {
        *b.borrow_mut() = Some(msg.clone());
    });
    if ABORT_ON_HOST_ERROR.load(Ordering::SeqCst) {
        eprintln!("{}", msg);
        std::process::exit(exit_code);
    }
    let recorded_in_exec = ACTIVE_JIT_EXEC.with(|slot| {
        if let Some(st) = slot.borrow().as_ref() {
            st.set_error(msg.clone());
            true
        } else {
            false
        }
    });
    if !recorded_in_exec {
        LAST_RUNTIME_ERROR.with(|slot| {
            let mut guard = slot.borrow_mut();
            if guard.is_none() {
                *guard = Some(msg);
            }
        });
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_rt_panic(msg_obj: i64, file_ptr: i64, line: i64) -> i64 {
    let msg = read_text(msg_obj);
    let file = cstr_ptr_to_str(file_ptr as usize as *const std::ffi::c_char);
    let bt = format_trace_stack();
    let full = if bt.is_empty() {
        format!("TAUT PANIC: {} at {}:{}", msg, file, line)
    } else {
        format!("TAUT PANIC: {} at {}:{}\n{}", msg, file, line, bt)
    };
    record_host_error(full, 101);
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_rt_overflow_trap(line: i64) {
    LAST_ASSERT_FAILED.store(line, Ordering::SeqCst);
    let bt = format_trace_stack();
    let full = if bt.is_empty() {
        format!("TAUT INTEGER OVERFLOW TRAP at line {}", line)
    } else {
        format!("TAUT INTEGER OVERFLOW TRAP at line {}\n{}", line, bt)
    };
    LAST_BACKTRACE.with(|b| {
        *b.borrow_mut() = Some(full.clone());
    });
    if ABORT_ON_HOST_ERROR.load(Ordering::SeqCst) {
        eprintln!("{}", full);
        std::process::exit(1);
    }
}

pub fn new_jit_exec() -> JitExecToken {
    JitExecState::new()
}

pub fn enter_jit_exec(state: JitExecToken) -> ActiveJitExecGuard {
    let prev = ACTIVE_JIT_EXEC.with(|slot| slot.borrow_mut().replace(state));
    ActiveJitExecGuard { prev }
}

pub fn current_jit_exec() -> Option<JitExecToken> {
    ACTIVE_JIT_EXEC.with(|slot| slot.borrow().clone())
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PerceusStats {
    pub live_objects: usize,
    pub total_allocs: usize,
    pub reuse_hits: usize,
    pub cow_clones: usize,
    pub async_polls: usize,
    pub async_suspends: usize,
}

pub fn reset_stats() {
    unsafe {
        taut_perceus_reset_stats();
    }
}

pub fn snapshot_stats() -> PerceusStats {
    let mut raw = [0i64; 6];
    unsafe {
        taut_perceus_snapshot_stats(raw.as_mut_ptr());
    }
    PerceusStats {
        live_objects: raw[0].max(0) as usize,
        total_allocs: raw[1].max(0) as usize,
        reuse_hits: raw[2].max(0) as usize,
        cow_clones: raw[3].max(0) as usize,
        async_polls: raw[4].max(0) as usize,
        async_suspends: raw[5].max(0) as usize,
    }
}

pub fn clear_assert_failed() {
    LAST_ASSERT_FAILED.store(0, Ordering::SeqCst);
}

pub fn last_assert_failed() -> i64 {
    LAST_ASSERT_FAILED.load(Ordering::SeqCst)
}

pub fn last_printed() -> i64 {
    LAST_PRINTED.load(Ordering::SeqCst)
}

pub fn set_abort_on_host_error(abort: bool) {
    ABORT_ON_HOST_ERROR.store(abort, Ordering::SeqCst);
}

pub fn clear_runtime_error() {
    LAST_RUNTIME_ERROR.with(|slot| {
        *slot.borrow_mut() = None;
    });
}

pub fn last_runtime_error() -> Option<String> {
    LAST_RUNTIME_ERROR.with(|slot| slot.borrow().clone())
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_rt_has_host_error() -> i64 {
    let active_err = ACTIVE_JIT_EXEC.with(|slot| {
        slot.borrow()
            .as_ref()
            .is_some_and(|st| st.has_error())
    });
    if active_err {
        return 1;
    }
    let tls_err = LAST_RUNTIME_ERROR.with(|slot| slot.borrow().is_some());
    if tls_err { 1 } else { 0 }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_tg_host_unsupported(op_name: i64) -> i64 {
    let name = read_text(op_name);
    let msg = if name.is_empty() {
        "GPU tensor primitive has no equivalent CPU host implementation (execute on GPU via shader export/dispatch, not host fallback)".to_string()
    } else {
        format!(
            "GPU tensor primitive `{}` has no equivalent CPU host implementation (execute on GPU via shader export/dispatch, not host fallback)",
            name
        )
    };
    if ABORT_ON_HOST_ERROR.load(Ordering::SeqCst) {
        eprintln!("TAUT RUNTIME ERROR: {}", msg);
        std::process::exit(1);
    }
    let recorded_in_exec = ACTIVE_JIT_EXEC.with(|slot| {
        if let Some(st) = slot.borrow().as_ref() {
            st.set_error(msg.clone());
            true
        } else {
            false
        }
    });
    if !recorded_in_exec {
        LAST_RUNTIME_ERROR.with(|slot| {
            let mut guard = slot.borrow_mut();
            if guard.is_none() {
                *guard = Some(msg);
            }
        });
    }
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_rt_assert_fail(line: i64) {
    LAST_ASSERT_FAILED.store(line, Ordering::SeqCst);
    let bt = format_trace_stack();
    let full = if bt.is_empty() {
        format!("TAUT ASSERTION FAILED at line {}", line)
    } else {
        format!("TAUT ASSERTION FAILED at line {}\n{}", line, bt)
    };
    LAST_BACKTRACE.with(|b| {
        *b.borrow_mut() = Some(full);
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_rt_print_int(val: i64) -> i64 {
    LAST_PRINTED.store(val, Ordering::SeqCst);
    println!("{}", val);
    val
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_rt_print_float(bits: i64) -> i64 {
    let v = f64::from_bits(bits as u64);
    let clean = if v == 0.0 { 0.0 } else { v };
    println!("{}", clean);
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_rt_print_bool(val: i64) -> i64 {
    println!("{}", if val != 0 { "true" } else { "false" });
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_rt_print_text(ptr: i64) -> i64 {
    use std::io::Write;
    let bytes = read_text_bytes(ptr);
    let mut stdout = std::io::stdout().lock();
    let _ = stdout.write_all(bytes);
    let _ = stdout.write_all(b"\n");
    let _ = stdout.flush();
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_rt_print_int_part(val: i64) -> i64 {
    use std::io::Write;
    LAST_PRINTED.store(val, Ordering::SeqCst);
    let mut stdout = std::io::stdout().lock();
    let _ = write!(stdout, "{} ", val);
    val
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_rt_print_float_part(bits: i64) -> i64 {
    use std::io::Write;
    let v = f64::from_bits(bits as u64);
    let clean = if v == 0.0 { 0.0 } else { v };
    let mut stdout = std::io::stdout().lock();
    let _ = write!(stdout, "{} ", clean);
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_rt_print_bool_part(val: i64) -> i64 {
    use std::io::Write;
    let mut stdout = std::io::stdout().lock();
    let _ = write!(stdout, "{} ", if val != 0 { "true" } else { "false" });
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_rt_print_text_part(ptr: i64) -> i64 {
    use std::io::Write;
    let bytes = read_text_bytes(ptr);
    let mut stdout = std::io::stdout().lock();
    let _ = stdout.write_all(bytes);
    let _ = stdout.write_all(b" ");
    0
}

#[repr(C)]
pub(crate) struct ObjHeader {
    pub(crate) rc: AtomicI64,
    pub(crate) tag: i64,
    pub(crate) len: i64,
    pub(crate) cap: i64,
    pub(crate) rc_mask: u64,
}

const _: () = {
    assert!(std::mem::size_of::<ObjHeader>() == 40);
    assert!(std::mem::offset_of!(ObjHeader, rc) == 0);
    assert!(std::mem::offset_of!(ObjHeader, tag) == 8);
    assert!(std::mem::offset_of!(ObjHeader, len) == 16);
    assert!(std::mem::offset_of!(ObjHeader, cap) == 24);
    assert!(std::mem::offset_of!(ObjHeader, rc_mask) == 32);
};

pub(crate) unsafe fn fields_ptr(hdr: *mut ObjHeader) -> *mut i64 {
    unsafe { (hdr as *mut u8).add(std::mem::size_of::<ObjHeader>()) as *mut i64 }
}

pub fn read_text_bytes<'a>(ptr: i64) -> &'a [u8] {
    if ptr == 0 {
        return &[];
    }
    unsafe {
        let hdr = ptr as *mut ObjHeader;
        let blen = (*hdr).len.max(0) as usize;
        std::slice::from_raw_parts(fields_ptr(hdr) as *const u8, blen)
    }
}

pub fn read_text(ptr: i64) -> String {
    String::from_utf8_lossy(read_text_bytes(ptr)).to_string()
}

pub fn make_text_bytes(bytes: &[u8]) -> i64 {
    taut_text_new(bytes.as_ptr() as usize as i64, bytes.len() as i64)
}

pub fn make_text(s: &str) -> i64 {
    make_text_bytes(s.as_bytes())
}

