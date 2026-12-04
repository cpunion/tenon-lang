use std::alloc::{Layout, alloc, dealloc};
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicUsize, Ordering};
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

static LIVE_OBJECTS: AtomicUsize = AtomicUsize::new(0);
static TOTAL_ALLOCS: AtomicUsize = AtomicUsize::new(0);
static REUSE_HITS: AtomicUsize = AtomicUsize::new(0);
static COW_CLONES: AtomicUsize = AtomicUsize::new(0);
static ASYNC_POLLS: AtomicUsize = AtomicUsize::new(0);
static ASYNC_SUSPENDS: AtomicUsize = AtomicUsize::new(0);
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

struct DroppingStack {
    ptrs: [i64; 64],
    depth: usize,
}

impl DroppingStack {
    const fn new() -> Self {
        Self {
            ptrs: [0; 64],
            depth: 0,
        }
    }
}

struct WeakControlBlock {
    target: i64,
    alive: bool,
    weak_count: usize,
}

static ACTIVE_WEAK_COUNT: AtomicUsize = AtomicUsize::new(0);
static WEAK_REGISTRY: OnceLock<Mutex<HashMap<i64, usize>>> = OnceLock::new();

fn weak_registry() -> &'static Mutex<HashMap<i64, usize>> {
    WEAK_REGISTRY.get_or_init(|| Mutex::new(HashMap::new()))
}

fn weak_invalidate_target(ptr: i64) {
    if ACTIVE_WEAK_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    if let Ok(mut map) = weak_registry().lock() {
        if let Some(cb_addr) = map.remove(&ptr) {
            ACTIVE_WEAK_COUNT.fetch_sub(1, Ordering::Release);
            let cb_ptr = cb_addr as *mut WeakControlBlock;
            unsafe {
                (*cb_ptr).alive = false;
                (*cb_ptr).target = 0;
                if (*cb_ptr).weak_count == 0 {
                    drop(Box::from_raw(cb_ptr));
                }
            }
        }
    }
}

fn weak_release_cb(cb_addr: i64) {
    if cb_addr == 0 {
        return;
    }
    if let Ok(mut map) = weak_registry().lock() {
        let cb_ptr = cb_addr as usize as *mut WeakControlBlock;
        unsafe {
            if (*cb_ptr).weak_count > 0 {
                (*cb_ptr).weak_count -= 1;
            }
            if (*cb_ptr).weak_count == 0 {
                if (*cb_ptr).alive && (*cb_ptr).target != 0 {
                    if map.remove(&(*cb_ptr).target).is_some() {
                        ACTIVE_WEAK_COUNT.fetch_sub(1, Ordering::Release);
                    }
                }
                drop(Box::from_raw(cb_ptr));
            }
        }
    }
}

fn weak_retain_cb(cb_addr: i64) {
    if cb_addr == 0 {
        return;
    }
    if let Ok(_map) = weak_registry().lock() {
        let cb_ptr = cb_addr as usize as *mut WeakControlBlock;
        unsafe {
            (*cb_ptr).weak_count += 1;
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_weak_new(target: i64) -> i64 {
    let w = taut_rc_alloc(TAG_WEAK, 1) as *mut ObjHeader;
    if target == 0 {
        return w as i64;
    }
    let cb_addr = if let Ok(mut map) = weak_registry().lock() {
        if let Some(&existing) = map.get(&target) {
            let cb_ptr = existing as *mut WeakControlBlock;
            unsafe {
                (*cb_ptr).weak_count += 1;
            }
            existing
        } else {
            let cb_ptr = Box::into_raw(Box::new(WeakControlBlock {
                target,
                alive: true,
                weak_count: 1,
            }));
            let addr = cb_ptr as usize;
            map.insert(target, addr);
            ACTIVE_WEAK_COUNT.fetch_add(1, Ordering::Release);
            addr
        }
    } else {
        0
    };
    unsafe {
        *fields_ptr(w) = cb_addr as i64;
    }
    w as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_weak_upgrade(weak_obj: i64) -> i64 {
    if weak_obj == 0 {
        return taut_rc_alloc(TAG_NONE, 0);
    }
    let cb_addr = unsafe { *fields_ptr(weak_obj as *mut ObjHeader) };
    if cb_addr == 0 {
        return taut_rc_alloc(TAG_NONE, 0);
    }
    let target = if let Ok(_map) = weak_registry().lock() {
        let cb_ptr = cb_addr as usize as *const WeakControlBlock;
        unsafe {
            if (*cb_ptr).alive && (*cb_ptr).target != 0 {
                let t = (*cb_ptr).target;
                taut_rc_inc(t);
                Some(t)
            } else {
                None
            }
        }
    } else {
        None
    };
    if let Some(t) = target {
        let opt = taut_rc_alloc(TAG_SOME, 1) as *mut ObjHeader;
        taut_rc_set_rc_mask(opt as i64, 1);
        unsafe {
            *fields_ptr(opt) = t;
        }
        opt as i64
    } else {
        taut_rc_alloc(TAG_NONE, 0)
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_weak_is_alive(weak_obj: i64) -> i64 {
    if weak_obj == 0 {
        return 0;
    }
    let cb_addr = unsafe { *fields_ptr(weak_obj as *mut ObjHeader) };
    if cb_addr == 0 {
        return 0;
    }
    if let Ok(_map) = weak_registry().lock() {
        let cb_ptr = cb_addr as usize as *const WeakControlBlock;
        unsafe {
            if (*cb_ptr).alive && (*cb_ptr).target != 0 {
                return 1;
            }
        }
    }
    0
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
    static DROPPING_STACK: RefCell<DroppingStack> = const { RefCell::new(DroppingStack::new()) };
}

fn is_currently_dropping(ptr: i64) -> bool {
    DROPPING_STACK.with(|st| {
        let s = st.borrow();
        let n = s.depth.min(64);
        for i in 0..n {
            if s.ptrs[i] == ptr {
                return true;
            }
        }
        false
    })
}

fn push_dropping(ptr: i64) {
    DROPPING_STACK.with(|st| {
        let mut s = st.borrow_mut();
        if s.depth < 64 {
            let idx = s.depth;
            s.ptrs[idx] = ptr;
        }
        s.depth += 1;
    });
}

fn pop_dropping() {
    DROPPING_STACK.with(|st| {
        let mut s = st.borrow_mut();
        if s.depth > 0 {
            s.depth -= 1;
        }
    });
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
    LIVE_OBJECTS.store(0, Ordering::SeqCst);
    TOTAL_ALLOCS.store(0, Ordering::SeqCst);
    REUSE_HITS.store(0, Ordering::SeqCst);
    COW_CLONES.store(0, Ordering::SeqCst);
    ASYNC_POLLS.store(0, Ordering::SeqCst);
    ASYNC_SUSPENDS.store(0, Ordering::SeqCst);
}

pub fn snapshot_stats() -> PerceusStats {
    PerceusStats {
        live_objects: LIVE_OBJECTS.load(Ordering::SeqCst),
        total_allocs: TOTAL_ALLOCS.load(Ordering::SeqCst),
        reuse_hits: REUSE_HITS.load(Ordering::SeqCst),
        cow_clones: COW_CLONES.load(Ordering::SeqCst),
        async_polls: ASYNC_POLLS.load(Ordering::SeqCst),
        async_suspends: ASYNC_SUSPENDS.load(Ordering::SeqCst),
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
    pub(crate) rc: AtomicUsize,
    pub(crate) tag: i64,
    pub(crate) len: usize,
    pub(crate) cap: usize,
    pub(crate) rc_mask: u64,
}

pub(crate) fn obj_layout(cap: usize) -> Layout {
    let header_size = std::mem::size_of::<ObjHeader>();
    let fields_size = cap * std::mem::size_of::<i64>();
    Layout::from_size_align(header_size + fields_size, std::mem::align_of::<ObjHeader>()).unwrap()
}

pub(crate) unsafe fn fields_ptr(hdr: *mut ObjHeader) -> *mut i64 {
    unsafe { (hdr as *mut u8).add(std::mem::size_of::<ObjHeader>()) as *mut i64 }
}

pub(crate) fn is_byte_payload_tag(tag: i64) -> bool {
    matches!(tag, TAG_TEXT | TAG_BYTES | TAG_CSTRUCT | TAG_SIMD)
}

pub fn read_text_bytes<'a>(ptr: i64) -> &'a [u8] {
    if ptr == 0 {
        return &[];
    }
    unsafe {
        let hdr = ptr as *mut ObjHeader;
        let blen = (*hdr).len;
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

#[unsafe(no_mangle)]
pub extern "C" fn taut_rc_alloc(tag: i64, len: i64) -> i64 {
    let len_u = len.max(0) as usize;
    let cap = len_u.max(1);
    let layout = obj_layout(cap);
    unsafe {
        let raw = alloc(layout) as *mut ObjHeader;
        if raw.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        raw.write(ObjHeader {
            rc: AtomicUsize::new(1),
            tag,
            len: len_u,
            cap,
            rc_mask: 0,
        });
        let fp = fields_ptr(raw);
        for i in 0..cap {
            *fp.add(i) = 0;
        }
        LIVE_OBJECTS.fetch_add(1, Ordering::SeqCst);
        TOTAL_ALLOCS.fetch_add(1, Ordering::SeqCst);
        raw as i64
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_rc_alloc_overflow(tag: i64, len: i64, bitmap_ptr: i64) -> i64 {
    let len_u = len.max(0) as usize;
    let cap = len_u + 1;
    let layout = obj_layout(cap);
    unsafe {
        let raw = alloc(layout) as *mut ObjHeader;
        if raw.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        raw.write(ObjHeader {
            rc: AtomicUsize::new(1),
            tag,
            len: len_u,
            cap,
            rc_mask: RC_MASK_OVERFLOW,
        });
        let fp = fields_ptr(raw);
        for i in 0..len_u {
            *fp.add(i) = 0;
        }
        *fp.add(len_u) = bitmap_ptr;
        LIVE_OBJECTS.fetch_add(1, Ordering::SeqCst);
        TOTAL_ALLOCS.fetch_add(1, Ordering::SeqCst);
        raw as i64
    }
}

#[inline]
unsafe fn rc_slot_is_rc(hdr: *mut ObjHeader, idx: usize) -> bool {
    unsafe {
        let mask = (*hdr).rc_mask;
        if mask == 0 {
            false
        } else if mask == RC_MASK_ALL {
            true
        } else if mask == RC_MASK_OVERFLOW {
            let len = (*hdr).len;
            let bm = *fields_ptr(hdr).add(len) as usize as *const u64;
            if bm.is_null() {
                false
            } else {
                ((*bm.add(idx >> 6)) >> (idx & 63)) & 1 != 0
            }
        } else {
            idx < 64 && (mask & (1u64 << idx)) != 0
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_rc_set_rc_mask(ptr: i64, mask: i64) {
    if ptr == 0 {
        return;
    }
    unsafe {
        (*(ptr as *mut ObjHeader)).rc_mask = mask as u64;
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_rc_inc(ptr: i64) -> i64 {
    if ptr == 0 {
        return 0;
    }
    unsafe {
        let hdr = ptr as *const ObjHeader;
        (*hdr).rc.fetch_add(1, Ordering::SeqCst);
    }
    ptr
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_rc_dec(ptr: i64) {
    if ptr == 0 {
        return;
    }
    unsafe {
        let hdr = ptr as *mut ObjHeader;
        let prev = (*hdr).rc.fetch_sub(1, Ordering::SeqCst);
        if prev == 1 {
            if is_currently_dropping(ptr) {
                return;
            }
            weak_invalidate_target(ptr);
            let tag = (*hdr).tag;
            if let Some((drop_fn_ptr, is_inout)) = lookup_active_drop(tag) {
                push_dropping(ptr);
                (*hdr).rc.store(1, Ordering::SeqCst);
                let drop_fn: extern "C" fn(i64) -> i64 =
                    std::mem::transmute(drop_fn_ptr as usize);
                if is_inout {
                    let mut slot: i64 = ptr;
                    let slot_addr = (&mut slot as *mut i64) as usize as i64;
                    let _ = drop_fn(slot_addr);
                    if slot != ptr && slot != 0 {
                        taut_rc_dec(slot);
                    }
                } else {
                    let _ = drop_fn(ptr);
                }
                pop_dropping();
                let post_rc = (*hdr).rc.load(Ordering::SeqCst);
                if post_rc > 1 {
                    (*hdr).rc.fetch_sub(1, Ordering::SeqCst);
                    return;
                }
                (*hdr).rc.store(0, Ordering::SeqCst);
            }
            let rc_mask = (*hdr).rc_mask;
            if rc_mask == RC_MASK_ALL {
                let len = (*hdr).len;
                let fp = fields_ptr(hdr);
                for i in 0..len {
                    let child = *fp.add(i);
                    if child != 0 {
                        taut_rc_dec(child);
                    }
                }
            } else if rc_mask == RC_MASK_OVERFLOW {
                let len = (*hdr).len;
                let fp = fields_ptr(hdr);
                let bm = *fp.add(len) as usize as *const u64;
                if !bm.is_null() {
                    for i in 0..len {
                        if ((*bm.add(i >> 6)) >> (i & 63)) & 1 != 0 {
                            let child = *fp.add(i);
                            if child != 0 {
                                taut_rc_dec(child);
                            }
                        }
                    }
                }
            } else if rc_mask != 0 {
                let len = (*hdr).len.min(64);
                let fp = fields_ptr(hdr);
                for i in 0..len {
                    if (rc_mask & (1u64 << i)) != 0 {
                        let child = *fp.add(i);
                        if child != 0 {
                            taut_rc_dec(child);
                        }
                    }
                }
            }
            if tag == TAG_WEAK {
                let cb_addr = *fields_ptr(hdr);
                weak_release_cb(cb_addr);
            } else if tag == TAG_MUTEX {
                let raw_mu = *fields_ptr(hdr);
                crate::systems::drop_mutex_handle(raw_mu);
            } else if tag == TAG_CHANNEL {
                let raw_ch = *fields_ptr(hdr);
                let is_rc = *fields_ptr(hdr).add(1) != 0;
                crate::systems::drop_channel_handle(raw_ch, is_rc);
            }
            let cap = (*hdr).cap;
            LIVE_OBJECTS.fetch_sub(1, Ordering::SeqCst);
            dealloc(hdr as *mut u8, obj_layout(cap));
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_rc_ensure_unique(ptr: i64) -> i64 {
    if ptr == 0 {
        return 0;
    }
    unsafe {
        let hdr = ptr as *mut ObjHeader;
        if (*hdr).rc.load(Ordering::SeqCst) == 1 {
            REUSE_HITS.fetch_add(1, Ordering::SeqCst);
            return ptr;
        }
        COW_CLONES.fetch_add(1, Ordering::SeqCst);
        let tag = (*hdr).tag;
        let len = (*hdr).len;
        let rc_mask = (*hdr).rc_mask;
        if is_byte_payload_tag(tag) {
            let extra = if tag == TAG_TEXT { 1 } else { 0 };
            let words = (len + extra).div_ceil(8).max(1);
            let fresh = taut_rc_alloc(tag, words as i64) as *mut ObjHeader;
            (*fresh).len = len;
            (*fresh).rc_mask = 0;
            let src_b = fields_ptr(hdr) as *const u8;
            let dst_b = fields_ptr(fresh) as *mut u8;
            if len > 0 {
                std::ptr::copy_nonoverlapping(src_b, dst_b, len);
            }
            if tag == TAG_TEXT {
                *dst_b.add(len) = 0;
            }
            taut_rc_dec(ptr);
            return fresh as i64;
        }
        let src_f = fields_ptr(hdr);
        let fresh = if rc_mask == RC_MASK_OVERFLOW {
            let bm_ptr = *src_f.add(len);
            taut_rc_alloc_overflow(tag, len as i64, bm_ptr) as *mut ObjHeader
        } else {
            let f = taut_rc_alloc(tag, len as i64) as *mut ObjHeader;
            (*f).rc_mask = rc_mask;
            f
        };
        let dst_f = fields_ptr(fresh);
        for i in 0..len {
            let v = *src_f.add(i);
            *dst_f.add(i) = v;
            if rc_slot_is_rc(hdr, i) && v != 0 {
                taut_rc_inc(v);
            }
        }
        if tag == TAG_WEAK {
            weak_retain_cb(*dst_f);
        }
        taut_rc_dec(ptr);
        fresh as i64
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_rc_get_field(ptr: i64, idx: i64) -> i64 {
    if ptr == 0 || idx < 0 {
        return 0;
    }
    unsafe {
        let hdr = ptr as *mut ObjHeader;
        let i = idx as usize;
        if i >= (*hdr).len {
            return 0;
        }
        *fields_ptr(hdr).add(i)
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_rc_set_field(ptr: i64, idx: i64, val: i64) {
    if ptr == 0 || idx < 0 {
        return;
    }
    unsafe {
        let hdr = ptr as *mut ObjHeader;
        let i = idx as usize;
        if i < (*hdr).len {
            let fp = fields_ptr(hdr);
            let old = *fp.add(i);
            *fp.add(i) = val;
            if rc_slot_is_rc(hdr, i) && old != 0 {
                taut_rc_dec(old);
            }
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_rc_set_field_raw(ptr: i64, idx: i64, val: i64) {
    if ptr == 0 || idx < 0 {
        return;
    }
    unsafe {
        let hdr = ptr as *mut ObjHeader;
        let i = idx as usize;
        if i < (*hdr).len {
            *fields_ptr(hdr).add(i) = val;
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_rc_get_tag(ptr: i64) -> i64 {
    if ptr == 0 {
        return -1;
    }
    unsafe { (*(ptr as *const ObjHeader)).tag }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_rc_get_len(ptr: i64) -> i64 {
    if ptr == 0 {
        return 0;
    }
    unsafe { (*(ptr as *const ObjHeader)).len as i64 }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_text_new(data_ptr: i64, byte_len: i64) -> i64 {
    let blen = byte_len.max(0) as usize;
    let words = (blen + 1).div_ceil(8).max(1);
    let obj = taut_rc_alloc(TAG_TEXT, words as i64) as *mut ObjHeader;
    unsafe {
        (*obj).len = blen;
        let dst = fields_ptr(obj) as *mut u8;
        if blen > 0 && data_ptr != 0 {
            let src = data_ptr as *const u8;
            std::ptr::copy_nonoverlapping(src, dst, blen);
        }
        *dst.add(blen) = 0;
    }
    obj as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_text_eq(a: i64, b: i64) -> i64 {
    if a == b {
        return 1;
    }
    if a == 0 || b == 0 {
        return 0;
    }
    unsafe {
        let ha = a as *mut ObjHeader;
        let hb = b as *mut ObjHeader;
        if (*ha).len != (*hb).len {
            return 0;
        }
        let sa = std::slice::from_raw_parts(fields_ptr(ha) as *const u8, (*ha).len);
        let sb = std::slice::from_raw_parts(fields_ptr(hb) as *const u8, (*hb).len);
        if sa == sb { 1 } else { 0 }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_list_push(ptr: i64, val: i64) -> i64 {
    if ptr == 0 {
        let fresh = taut_rc_alloc(TAG_LIST, 1);
        taut_rc_set_field(fresh, 0, val);
        return fresh;
    }
    unsafe {
        let hdr = ptr as *mut ObjHeader;
        let old_len = (*hdr).len;
        let rc_mask = (*hdr).rc_mask;
        let shared = (*hdr).rc.load(Ordering::SeqCst) > 1;
        if !shared && old_len < (*hdr).cap {
            REUSE_HITS.fetch_add(1, Ordering::SeqCst);
            *fields_ptr(hdr).add(old_len) = val;
            (*hdr).len = old_len + 1;
            return ptr;
        }
        let new_cap = if old_len >= (*hdr).cap {
            (old_len + 1).max((*hdr).cap * 2).max(4)
        } else {
            (old_len + 4).max(4)
        };
        let fresh = taut_rc_alloc(TAG_LIST, new_cap as i64) as *mut ObjHeader;
        (*fresh).len = old_len + 1;
        (*fresh).rc_mask = rc_mask;
        let src_f = fields_ptr(hdr);
        let dst_f = fields_ptr(fresh);
        for i in 0..old_len {
            let elem = *src_f.add(i);
            *dst_f.add(i) = elem;
            if shared && rc_mask == RC_MASK_ALL && elem != 0 {
                taut_rc_inc(elem);
            }
        }
        *dst_f.add(old_len) = val;
        if shared {
            COW_CLONES.fetch_add(1, Ordering::SeqCst);
        } else {
            REUSE_HITS.fetch_add(1, Ordering::SeqCst);
            // Elements were moved into `fresh`; prevent `taut_rc_dec(ptr)` from freeing them!
            (*hdr).rc_mask = 0;
        }
        taut_rc_dec(ptr);
        fresh as i64
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_list_filled(len: i64, init_val: i64, elem_is_rc: i64) -> i64 {
    let n = len.max(0) as usize;
    let fresh = taut_rc_alloc(TAG_LIST, n as i64) as *mut ObjHeader;
    unsafe {
        (*fresh).len = n;
        if elem_is_rc != 0 {
            (*fresh).rc_mask = RC_MASK_ALL;
        }
        let fp = fields_ptr(fresh);
        for i in 0..n {
            *fp.add(i) = init_val;
            if elem_is_rc != 0 && init_val != 0 {
                taut_rc_inc(init_val);
            }
        }
    }
    fresh as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_list_pop_shrink(ptr: i64) -> i64 {
    if ptr == 0 {
        return 0;
    }
    let uniq = taut_rc_ensure_unique(ptr);
    unsafe {
        let hdr = uniq as *mut ObjHeader;
        if (*hdr).len > 0 {
            let last_idx = (*hdr).len - 1;
            let fp = fields_ptr(hdr);
            let old = *fp.add(last_idx);
            *fp.add(last_idx) = 0;
            (*hdr).len = last_idx;
            if (*hdr).rc_mask == RC_MASK_ALL && old != 0 {
                taut_rc_dec(old);
            }
        }
    }
    uniq
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_async_frame_alloc(total_slots: i64, poll_fn_ptr: i64) -> i64 {
    let slots = total_slots.max(4);
    let frame = taut_rc_alloc(TAG_ASYNC_FRAME, slots);
    taut_rc_set_field(frame, 0, 0);
    taut_rc_set_field(frame, 1, poll_fn_ptr);
    taut_rc_set_field(frame, 2, 0);
    taut_rc_set_field(frame, 3, 0);
    frame
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_async_frame_alloc_overflow(
    total_slots: i64,
    poll_fn_ptr: i64,
    bitmap_ptr: i64,
) -> i64 {
    let slots = total_slots.max(4);
    let frame = taut_rc_alloc_overflow(TAG_ASYNC_FRAME, slots, bitmap_ptr);
    taut_rc_set_field_raw(frame, 0, 0);
    taut_rc_set_field_raw(frame, 1, poll_fn_ptr);
    taut_rc_set_field_raw(frame, 2, 0);
    taut_rc_set_field_raw(frame, 3, 0);
    frame
}

extern "C" fn taut_async_yield_poll(frame: i64) -> i64 {
    let st = taut_rc_get_field(frame, 0);
    if st == 0 {
        taut_rc_set_field(frame, 0, 1);
        ASYNC_SUSPENDS.fetch_add(1, Ordering::SeqCst);
        0
    } else {
        let val = taut_rc_get_field(frame, 4);
        taut_rc_set_field(frame, 2, val);
        taut_rc_set_field(frame, 0, -1);
        1
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_async_yield_create(val: i64) -> i64 {
    let frame = taut_async_frame_alloc(5, taut_async_yield_poll as *const u8 as usize as i64);
    taut_rc_set_field(frame, 4, val);
    frame
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_async_poll_frame(frame: i64) -> i64 {
    if frame == 0 {
        return 1;
    }
    ASYNC_POLLS.fetch_add(1, Ordering::SeqCst);
    let poll_ptr = taut_rc_get_field(frame, 1);
    if poll_ptr == 0 {
        return 1;
    }
    let poll_fn: extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(poll_ptr as usize) };
    poll_fn(frame)
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_cell_new(init_val: i64, elem_is_rc: i64) -> i64 {
    let obj = taut_rc_alloc(TAG_CELL, 1) as *mut ObjHeader;
    if elem_is_rc != 0 {
        taut_rc_set_rc_mask(obj as i64, 1);
        if init_val != 0 {
            taut_rc_inc(init_val);
        }
    }
    unsafe {
        *fields_ptr(obj) = init_val;
    }
    obj as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_cell_get(cell: i64) -> i64 {
    if cell == 0 {
        return 0;
    }
    unsafe {
        let hdr = cell as *mut ObjHeader;
        let v = *fields_ptr(hdr);
        if ((*hdr).rc_mask & 1) != 0 && v != 0 {
            taut_rc_inc(v);
        }
        v
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_cell_set(cell: i64, val: i64) -> i64 {
    if cell == 0 {
        return 0;
    }
    unsafe {
        let hdr = cell as *mut ObjHeader;
        let is_rc = ((*hdr).rc_mask & 1) != 0;
        let fp = fields_ptr(hdr);
        let old = *fp;
        if is_rc && val != 0 {
            taut_rc_inc(val);
        }
        *fp = val;
        if is_rc && old != 0 {
            taut_rc_dec(old);
        }
    }
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_async_block_on(frame: i64) -> i64 {
    loop {
        if taut_async_poll_frame(frame) != 0 {
            let res = taut_rc_get_field(frame, 2);
            taut_rc_dec(frame);
            return res;
        }
        if taut_rt_has_host_error() != 0 {
            taut_rc_dec(frame);
            return 0;
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_async_take_result(frame: i64) -> i64 {
    if frame == 0 {
        return 0;
    }
    let res = taut_rc_get_field(frame, 2);
    taut_rc_set_field_raw(frame, 2, 0);
    res
}

#[unsafe(no_mangle)]
pub extern "C" fn taut_async_wait_hint(frame: i64) -> i64 {
    let yield_ptr = taut_async_yield_poll as *const u8 as usize as i64;
    let mut cur = frame;
    for _ in 0..64 {
        if cur == 0 {
            return 0;
        }
        let tag = taut_rc_get_tag(cur);
        if tag != TAG_ASYNC_FRAME as i64 {
            return 0;
        }
        let pp = taut_rc_get_field(cur, 1);
        if pp == yield_ptr {
            return taut_rc_get_field(cur, 4);
        }
        let child = taut_rc_get_field(cur, 3);
        if child == 0 || child == cur {
            return 0;
        }
        cur = child;
    }
    0
}
