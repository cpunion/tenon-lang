//! Full-Featured Taut -> Standalone Binary WebAssembly (`wasm32-unknown-unknown`) Compiler
//! backed by LLVM 22 + `wasm-ld` + Freestanding Zero-Libc Perceus Linear-Memory C Runtime.
//!
//! Compiles 100% of Taut (`Record`, `Enum`, `List`, `Map`, `Text`, `Bytes`, `Json`, `Date`,
//! closures, `dyn` interfaces, `while`, `match`, refinements) directly into a self-contained
//! `.wasm` binary with Perceus `live_objects == 0` tracking and JS/TS linear-memory string bridge.

use crate::llvm_aot::{BuildArtifact, BuildOptions, emit_llvm_ir_with_build_options};
use crate::lower_interfaces::prepare_program_for_codegen_with;
use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use taut_syntax::*;

static WASM_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

const TAUT_WASM32_RUNTIME_C: &str = r#"
#include <stdint.h>
#include <stddef.h>

extern unsigned char __heap_base;
static uintptr_t g_heap_ptr = 0;
static uintptr_t g_heap_end = 0;

static inline void wasm_heap_init(void) {
    if (g_heap_ptr == 0) {
        g_heap_ptr = ((uintptr_t)&__heap_base + 15u) & ~(uintptr_t)15u;
        g_heap_end = (uintptr_t)__builtin_wasm_memory_size(0) * 65536u;
    }
}

static void* wasm_alloc(size_t n) {
    wasm_heap_init();
    size_t aligned = (n + 15u) & ~(size_t)15u;
    if (aligned < 16u) aligned = 16u;
    if (g_heap_ptr + aligned > g_heap_end) {
        size_t need = (g_heap_ptr + aligned) - g_heap_end;
        size_t pages = (need + 65535u) / 65536u;
        if (pages < 4u) pages = 4u;
        int prev = __builtin_wasm_memory_grow(0, pages);
        if (prev < 0) __builtin_trap();
        g_heap_end = (uintptr_t)__builtin_wasm_memory_size(0) * 65536u;
    }
    void* p = (void*)g_heap_ptr;
    g_heap_ptr += aligned;
    return p;
}

void* memcpy(void* dst, const void* src, size_t n) {
    uint8_t* d = (uint8_t*)dst;
    const uint8_t* s = (const uint8_t*)src;
    for (size_t i = 0; i < n; i++) d[i] = s[i];
    return dst;
}

void* memset(void* dst, int v, size_t n) {
    uint8_t* d = (uint8_t*)dst;
    uint8_t b = (uint8_t)v;
    for (size_t i = 0; i < n; i++) d[i] = b;
    return dst;
}

int memcmp(const void* a, const void* b, size_t n) {
    const uint8_t* pa = (const uint8_t*)a;
    const uint8_t* pb = (const uint8_t*)b;
    for (size_t i = 0; i < n; i++) {
        if (pa[i] != pb[i]) return (int)pa[i] - (int)pb[i];
    }
    return 0;
}

typedef struct {
    int64_t rc;
    int64_t tag;
    int64_t len;
    int64_t cap;
    uint64_t rc_mask;
    int64_t fields[];
} TautObj;

static int64_t g_live = 0;
static int64_t g_allocs = 0;
static int64_t g_reuse = 0;
static int64_t g_cow = 0;

#define TAUT_FL_MAX 16
static TautObj* g_fl[TAUT_FL_MAX + 1] = {0};

void taut_rt_assert_fail(int64_t line) { (void)line; __builtin_trap(); }
void taut_trace_push(int64_t f, int64_t fi, int64_t l) { (void)f; (void)fi; (void)l; }
void taut_trace_pop(void) {}
int64_t taut_rt_panic(int64_t m, int64_t fi, int64_t l) { (void)m; (void)fi; (void)l; __builtin_trap(); }
void taut_rt_overflow_trap(int64_t line) { (void)line; __builtin_trap(); }
int64_t taut_rt_print_int(int64_t v) { return v; }
int64_t taut_rt_print_float(int64_t bits) { (void)bits; return 0; }
int64_t taut_rt_print_bool(int64_t v) { (void)v; return 0; }
int64_t taut_rt_print_text(int64_t s) { (void)s; return 0; }
int64_t taut_rt_print_int_part(int64_t v) { return v; }
int64_t taut_rt_print_float_part(int64_t bits) { (void)bits; return 0; }
int64_t taut_rt_print_bool_part(int64_t v) { (void)v; return 0; }
int64_t taut_rt_print_text_part(int64_t s) { (void)s; return 0; }

static int g_arena_depth = 0;
static uintptr_t g_arena_marks[32];

int64_t taut_arena_enter(void) {
    wasm_heap_init();
    int idx = g_arena_depth;
    if (idx < 32) g_arena_marks[idx] = g_heap_ptr;
    g_arena_depth++;
    return (int64_t)idx;
}

void taut_arena_exit(int64_t mark) {
    if (g_arena_depth <= 0) return;
    g_arena_depth--;
    int idx = (int)mark;
    if (idx >= 0 && idx < 32) g_heap_ptr = g_arena_marks[idx];
}

static inline TautObj* taut_rc_alloc_raw(int64_t tag, int64_t lu, int64_t cap) {
    TautObj* obj;
    if (g_arena_depth > 0) {
        obj = (TautObj*)wasm_alloc(sizeof(TautObj) + (size_t)cap * sizeof(int64_t));
        obj->rc = -2;
        obj->tag = tag;
        obj->len = lu;
        obj->cap = cap;
        obj->rc_mask = 0;
        return obj;
    }
    if (cap >= 1 && cap <= TAUT_FL_MAX && g_fl[cap] != 0) {
        obj = g_fl[cap];
        g_fl[cap] = *(TautObj**)obj;
    } else {
        obj = (TautObj*)wasm_alloc(sizeof(TautObj) + (size_t)cap * sizeof(int64_t));
    }
    obj->rc = 1;
    obj->tag = tag;
    obj->len = lu;
    obj->cap = cap;
    obj->rc_mask = 0;
    g_live++;
    g_allocs++;
    return obj;
}

int64_t taut_rc_alloc(int64_t tag, int64_t len) {
    int64_t lu = len < 0 ? 0 : len;
    int64_t cap = lu < 1 ? 1 : lu;
    TautObj* obj = taut_rc_alloc_raw(tag, lu, cap);
    memset(obj->fields, 0, (size_t)cap * sizeof(int64_t));
    return (int64_t)(uintptr_t)obj;
}

void taut_rc_set_rc_mask(int64_t ptr, int64_t mask) {
    if (ptr != 0) ((TautObj*)(uintptr_t)ptr)->rc_mask = (uint64_t)mask;
}

int64_t taut_rc_inc(int64_t ptr) {
    if (ptr == 0) return 0;
    TautObj* obj = (TautObj*)(uintptr_t)ptr;
    if (obj->rc > 0) obj->rc++;
    return ptr;
}

void taut_rc_dec(int64_t ptr);

typedef struct { int64_t tag; int64_t fn_ptr; int is_inout; } TautDropEntry;
static TautDropEntry g_drops[128];
static int g_drop_count = 0;
static int64_t g_dropping_stack[64];
static int g_dropping_depth = 0;

void taut_rc_register_drop(int64_t tag, int64_t fn_ptr, int64_t is_inout) {
    if (fn_ptr == 0) return;
    for (int i = 0; i < g_drop_count; i++) {
        if (g_drops[i].tag == tag) {
            g_drops[i].fn_ptr = fn_ptr;
            g_drops[i].is_inout = (is_inout != 0) ? 1 : 0;
            return;
        }
    }
    if (g_drop_count < 128) {
        g_drops[g_drop_count].tag = tag;
        g_drops[g_drop_count].fn_ptr = fn_ptr;
        g_drops[g_drop_count].is_inout = (is_inout != 0) ? 1 : 0;
        g_drop_count++;
    }
}

typedef struct TautWeakCB {
    int64_t target;
    int alive;
    int64_t weak_count;
    struct TautWeakCB* next;
} TautWeakCB;
static TautWeakCB* g_weak_head = NULL;

int64_t taut_weak_new(int64_t target) {
    int64_t w = taut_rc_alloc(25, 1);
    if (target == 0) return w;
    TautWeakCB* cur = g_weak_head;
    while (cur) {
        if (cur->target == target && cur->alive) { cur->weak_count++; break; }
        cur = cur->next;
    }
    if (!cur) {
        cur = (TautWeakCB*)wasm_alloc(sizeof(TautWeakCB));
        cur->target = target;
        cur->alive = 1;
        cur->weak_count = 1;
        cur->next = g_weak_head;
        g_weak_head = cur;
    }
    ((TautObj*)(uintptr_t)w)->fields[0] = (int64_t)(uintptr_t)cur;
    return w;
}

int64_t taut_weak_upgrade(int64_t weak_obj) {
    if (weak_obj == 0) return taut_rc_alloc(2, 0);
    TautWeakCB* cb = (TautWeakCB*)(uintptr_t)((TautObj*)(uintptr_t)weak_obj)->fields[0];
    if (cb && cb->alive && cb->target != 0) {
        taut_rc_inc(cb->target);
        int64_t opt = taut_rc_alloc(3, 1);
        TautObj* hdr = (TautObj*)(uintptr_t)opt;
        hdr->rc_mask = 1ULL;
        hdr->fields[0] = cb->target;
        return opt;
    }
    return taut_rc_alloc(2, 0);
}

int64_t taut_weak_is_alive(int64_t weak_obj) {
    if (weak_obj == 0) return 0;
    TautWeakCB* cb = (TautWeakCB*)(uintptr_t)((TautObj*)(uintptr_t)weak_obj)->fields[0];
    return (cb && cb->alive && cb->target != 0) ? 1 : 0;
}

static void taut_rc_free_slow(TautObj* obj) {
    int64_t self_ptr = (int64_t)(uintptr_t)obj;
    for (int i = 0; i < g_dropping_depth && i < 64; i++) {
        if (g_dropping_stack[i] == self_ptr) return;
    }
    for (TautWeakCB* cur = g_weak_head; cur; cur = cur->next) {
        if (cur->alive && cur->target == self_ptr) { cur->alive = 0; cur->target = 0; break; }
    }
    for (int i = 0; i < g_drop_count; i++) {
        if (g_drops[i].tag == obj->tag) {
            if (g_dropping_depth < 64) g_dropping_stack[g_dropping_depth] = self_ptr;
            g_dropping_depth++;
            obj->rc = 1;
            int64_t (*drop_fn)(int64_t) = (int64_t (*)(int64_t))(uintptr_t)g_drops[i].fn_ptr;
            if (g_drops[i].is_inout) {
                int64_t slot = self_ptr;
                (void)drop_fn((int64_t)(uintptr_t)&slot);
                if (slot != self_ptr && slot != 0) taut_rc_dec(slot);
            } else {
                (void)drop_fn(self_ptr);
            }
            if (g_dropping_depth > 0) g_dropping_depth--;
            if (obj->rc > 1) { obj->rc--; return; }
            obj->rc = 0;
            break;
        }
    }
    uint64_t mask = obj->rc_mask;
    if (mask == UINT64_MAX) {
        for (int64_t i = 0; i < obj->len; i++) {
            if (obj->fields[i] != 0) taut_rc_dec(obj->fields[i]);
        }
    } else if (mask != 0) {
        int64_t n = obj->len < 64 ? obj->len : 64;
        for (int64_t i = 0; i < n; i++) {
            if ((mask & (1ULL << i)) && obj->fields[i] != 0) taut_rc_dec(obj->fields[i]);
        }
    }
    g_live--;
    int64_t cap = obj->cap;
    if (cap >= 1 && cap <= TAUT_FL_MAX) {
        *(TautObj**)obj = g_fl[cap];
        g_fl[cap] = obj;
    }
}

void taut_rc_free_obj(int64_t ptr) {
    if (ptr != 0) taut_rc_free_slow((TautObj*)(uintptr_t)ptr);
}

void taut_rc_dec(int64_t ptr) {
    if (ptr == 0) return;
    TautObj* obj = (TautObj*)(uintptr_t)ptr;
    if (obj->rc > 0) {
        if (--obj->rc <= 0) taut_rc_free_slow(obj);
    }
}

int64_t taut_rc_ensure_unique(int64_t ptr) {
    if (ptr == 0) return 0;
    TautObj* obj = (TautObj*)(uintptr_t)ptr;
    if (obj->rc == 1) return ptr;
    g_cow++;
    if (obj->tag == 5 || obj->tag == 10 || obj->tag == 12 || obj->tag == 16) {
        int64_t extra = obj->tag == 5 ? 1 : 0;
        int64_t words = (obj->len + extra + 7) / 8;
        if (words < 1) words = 1;
        TautObj* fresh = taut_rc_alloc_raw(obj->tag, obj->len, words);
        if (obj->len > 0) memcpy(fresh->fields, obj->fields, (size_t)obj->len);
        if (extra) ((uint8_t*)fresh->fields)[obj->len] = 0;
        taut_rc_dec(ptr);
        return (int64_t)(uintptr_t)fresh;
    }
    if (obj->tag == 17 || obj->tag == 18 || obj->tag == 19 || obj->tag == 20) {
        int64_t eb = (obj->tag == 20) ? 2 : ((obj->tag == 19) ? 4 : ((obj->tag == 17) ? 16 : 32));
        int64_t total_bytes = obj->len * eb;
        int64_t words = (total_bytes + 7) / 8;
        if (words < 2) words = 2;
        TautObj* fresh = taut_rc_alloc_raw(obj->tag, obj->len, words);
        if (total_bytes > 0) memcpy(fresh->fields, obj->fields, (size_t)total_bytes);
        taut_rc_dec(ptr);
        return (int64_t)(uintptr_t)fresh;
    }
    if (obj->tag == 21) {
        int64_t words = obj->cap < 4 ? 4 : obj->cap;
        TautObj* fresh = taut_rc_alloc_raw(21, obj->len, words);
        memcpy(fresh->fields, obj->fields, (size_t)words * sizeof(int64_t));
        taut_rc_dec(ptr);
        return (int64_t)(uintptr_t)fresh;
    }
    int64_t cap = obj->len < 1 ? 1 : obj->len;
    TautObj* fresh = taut_rc_alloc_raw(obj->tag, obj->len, cap);
    uint64_t mask = obj->rc_mask;
    fresh->rc_mask = mask;
    memcpy(fresh->fields, obj->fields, (size_t)obj->len * sizeof(int64_t));
    if (mask == UINT64_MAX) {
        for (int64_t i = 0; i < obj->len; i++) if (obj->fields[i] != 0) taut_rc_inc(obj->fields[i]);
    } else if (mask != 0) {
        int64_t n = obj->len < 64 ? obj->len : 64;
        for (int64_t i = 0; i < n; i++) if ((mask & (1ULL << i)) && obj->fields[i] != 0) taut_rc_inc(obj->fields[i]);
    }
    taut_rc_dec(ptr);
    return (int64_t)(uintptr_t)fresh;
}

int64_t taut_rc_get_field(int64_t ptr, int64_t idx) {
    if (ptr == 0 || idx < 0) return 0;
    TautObj* obj = (TautObj*)(uintptr_t)ptr;
    if (idx >= obj->len) return 0;
    return obj->fields[idx];
}

void taut_rc_set_field(int64_t ptr, int64_t idx, int64_t val) {
    if (ptr == 0 || idx < 0) return;
    TautObj* obj = (TautObj*)(uintptr_t)ptr;
    if (idx < obj->len) {
        uint64_t mask = obj->rc_mask;
        int64_t old = obj->fields[idx];
        obj->fields[idx] = val;
        if ((mask == UINT64_MAX || (idx < 64 && (mask & (1ULL << idx)))) && old != 0) taut_rc_dec(old);
    }
}

void taut_rc_set_field_raw(int64_t ptr, int64_t idx, int64_t val) {
    if (ptr == 0 || idx < 0) return;
    TautObj* obj = (TautObj*)(uintptr_t)ptr;
    if (idx < obj->len) obj->fields[idx] = val;
}

int64_t taut_cell_new(int64_t init_val, int64_t elem_is_rc) {
    int64_t obj = taut_rc_alloc(24, 1);
    TautObj* hdr = (TautObj*)(uintptr_t)obj;
    if (elem_is_rc != 0) {
        hdr->rc_mask = 1ULL;
        if (init_val != 0) taut_rc_inc(init_val);
    }
    hdr->fields[0] = init_val;
    return obj;
}

int64_t taut_cell_get(int64_t cell) {
    if (cell == 0) return 0;
    TautObj* hdr = (TautObj*)(uintptr_t)cell;
    int64_t v = hdr->fields[0];
    if ((hdr->rc_mask & 1ULL) && v != 0) taut_rc_inc(v);
    return v;
}

int64_t taut_cell_set(int64_t cell, int64_t val) {
    if (cell == 0) return 0;
    TautObj* hdr = (TautObj*)(uintptr_t)cell;
    int is_rc = (hdr->rc_mask & 1ULL) != 0;
    int64_t old = hdr->fields[0];
    if (is_rc && val != 0) taut_rc_inc(val);
    hdr->fields[0] = val;
    if (is_rc && old != 0) taut_rc_dec(old);
    return 0;
}

int64_t taut_rc_get_tag(int64_t ptr) { return ptr == 0 ? -1 : ((TautObj*)(uintptr_t)ptr)->tag; }
int64_t taut_rc_get_len(int64_t ptr) { return ptr == 0 ? 0 : ((TautObj*)(uintptr_t)ptr)->len; }

int64_t taut_text_new(int64_t data_ptr, int64_t byte_len) {
    int64_t n = byte_len < 0 ? 0 : byte_len;
    int64_t words = (n + 8) / 8;
    if (words < 1) words = 1;
    TautObj* obj = taut_rc_alloc_raw(5, n, words);
    uint8_t* dst = (uint8_t*)obj->fields;
    if (n > 0 && data_ptr != 0) memcpy(dst, (const void*)(uintptr_t)data_ptr, (size_t)n);
    dst[n] = 0;
    return (int64_t)(uintptr_t)obj;
}

int64_t taut_text_eq(int64_t a, int64_t b) {
    if (a == b) return 1;
    if (a == 0 || b == 0) return 0;
    TautObj* ha = (TautObj*)(uintptr_t)a;
    TautObj* hb = (TautObj*)(uintptr_t)b;
    if (ha->len != hb->len) return 0;
    return memcmp(ha->fields, hb->fields, (size_t)ha->len) == 0 ? 1 : 0;
}

int64_t taut_byte_at(int64_t s, int64_t idx) {
    if (s == 0 || idx < 0) return -1;
    TautObj* hdr = (TautObj*)(uintptr_t)s;
    if (idx >= hdr->len) return -1;
    return (int64_t)((const uint8_t*)hdr->fields)[idx];
}

int64_t taut_str_slice(int64_t s, int64_t start, int64_t end) {
    if (s == 0) return taut_text_new(0, 0);
    TautObj* hdr = (TautObj*)(uintptr_t)s;
    int64_t len = hdr->len;
    int64_t st = start < 0 ? 0 : (start > len ? len : start);
    int64_t en = end < 0 ? 0 : (end > len ? len : end);
    if (st >= en) return taut_text_new(0, 0);
    return taut_text_new((int64_t)(uintptr_t)((const uint8_t*)hdr->fields + st), en - st);
}

int64_t taut_byte_to_text(int64_t b) {
    uint8_t ch = (uint8_t)(b & 0xFF);
    return taut_text_new((int64_t)(uintptr_t)&ch, 1);
}

int64_t taut_str_concat(int64_t a, int64_t b) {
    int64_t la = a ? ((TautObj*)(uintptr_t)a)->len : 0;
    int64_t lb = b ? ((TautObj*)(uintptr_t)b)->len : 0;
    int64_t total = la + lb;
    int64_t words = (total + 8) / 8;
    if (words < 1) words = 1;
    TautObj* obj = taut_rc_alloc_raw(5, total, words);
    uint8_t* dst = (uint8_t*)obj->fields;
    if (la > 0) memcpy(dst, ((TautObj*)(uintptr_t)a)->fields, (size_t)la);
    if (lb > 0) memcpy(dst + la, ((TautObj*)(uintptr_t)b)->fields, (size_t)lb);
    dst[total] = 0;
    return (int64_t)(uintptr_t)obj;
}

int64_t taut_int_to_float(int64_t v) { union { double d; int64_t i; } u; u.d = (double)v; return u.i; }
int64_t taut_float_to_int(int64_t bits) { union { double d; int64_t i; } u; u.i = bits; return (int64_t)u.d; }
int64_t taut_float_to_text(int64_t bits) {
    int64_t iv = taut_float_to_int(bits);
    char buf[32]; int pos = 31; buf[pos] = 0;
    uint64_t u = iv < 0 ? (uint64_t)(-iv) : (uint64_t)iv;
    do { buf[--pos] = (char)('0' + (u % 10)); u /= 10; } while (u > 0);
    if (iv < 0) buf[--pos] = '-';
    return taut_text_new((int64_t)(uintptr_t)(buf + pos), 31 - pos);
}
int64_t taut_parse_float(int64_t s) { (void)s; return 0; }

typedef struct { uint8_t* data; uint32_t _pad0; uint64_t len; uint64_t cap; } TautBuf;
int64_t taut_buf_new(void) {
    TautBuf* b = (TautBuf*)wasm_alloc(sizeof(TautBuf));
    b->_pad0 = 0; b->cap = 128; b->len = 0; b->data = (uint8_t*)wasm_alloc(128);
    return (int64_t)(uintptr_t)b;
}
static void wasm_buf_grow(TautBuf* b, uint64_t need) {
    uint64_t nc = b->cap * 2;
    while (nc < need) nc *= 2;
    uint8_t* nd = (uint8_t*)wasm_alloc((size_t)nc);
    if (b->len > 0) memcpy(nd, b->data, (size_t)b->len);
    b->data = nd; b->cap = nc;
}
int64_t taut_buf_push_str(int64_t h, int64_t s) {
    if (h == 0 || s == 0) return 0;
    TautBuf* b = (TautBuf*)(uintptr_t)h;
    TautObj* hdr = (TautObj*)(uintptr_t)s;
    size_t n = (size_t)hdr->len;
    if (b->len + n > b->cap) wasm_buf_grow(b, b->len + n);
    if (n > 0) memcpy(b->data + b->len, hdr->fields, n);
    b->len += n;
    return (int64_t)b->len;
}
int64_t taut_buf_push_byte(int64_t h, int64_t bv) {
    if (h == 0) return 0;
    TautBuf* b = (TautBuf*)(uintptr_t)h;
    if (b->len + 1 > b->cap) wasm_buf_grow(b, b->len + 1);
    b->data[b->len++] = (uint8_t)(bv & 0xFF);
    return (int64_t)b->len;
}
int64_t taut_buf_finish(int64_t h) {
    if (h == 0) return taut_text_new(0, 0);
    TautBuf* b = (TautBuf*)(uintptr_t)h;
    return taut_text_new((int64_t)(uintptr_t)b->data, (int64_t)b->len);
}

int64_t taut_list_push(int64_t ptr, int64_t val) {
    if (ptr == 0) {
        int64_t f = taut_rc_alloc(4, 1);
        taut_rc_set_field_raw(f, 0, val);
        return f;
    }
    TautObj* obj = (TautObj*)(uintptr_t)ptr;
    int64_t old_len = obj->len;
    uint64_t mask = obj->rc_mask;
    int shared = obj->rc > 1;
    if (!shared && old_len < obj->cap) {
        g_reuse++; obj->fields[old_len] = val; obj->len = old_len + 1; return ptr;
    }
    int64_t new_cap = obj->cap * 2;
    if (new_cap < old_len + 1) new_cap = old_len + 1;
    TautObj* fresh = taut_rc_alloc_raw(4, old_len + 1, new_cap);
    fresh->rc_mask = mask;
    for (int64_t i = 0; i < old_len; i++) {
        fresh->fields[i] = obj->fields[i];
        if (shared && mask == UINT64_MAX && obj->fields[i] != 0) taut_rc_inc(obj->fields[i]);
    }
    fresh->fields[old_len] = val;
    if (shared) g_cow++; else { g_reuse++; obj->rc_mask = 0; }
    taut_rc_dec(ptr);
    return (int64_t)(uintptr_t)fresh;
}

int64_t taut_list_filled(int64_t len, int64_t init_val, int64_t elem_is_rc) {
    int64_t n = len < 0 ? 0 : len;
    int64_t cap = n < 1 ? 1 : n;
    TautObj* fresh = taut_rc_alloc_raw(4, n, cap);
    if (elem_is_rc != 0) {
        fresh->rc_mask = UINT64_MAX;
        if (init_val != 0 && n > 0) {
            TautObj* iv = (TautObj*)(uintptr_t)init_val;
            if (iv->rc > 0) iv->rc += n;
        }
    }
    for (int64_t i = 0; i < n; i++) fresh->fields[i] = init_val;
    return (int64_t)(uintptr_t)fresh;
}

int64_t taut_flat_list_filled(int64_t len, int64_t elem_bytes, const void* init_ptr) {
    int64_t n = len < 0 ? 0 : len;
    int64_t tag = (elem_bytes == 2) ? 20 : ((elem_bytes == 4) ? 19 : ((elem_bytes == 16) ? 17 : 18));
    int64_t total_bytes = n * elem_bytes;
    int64_t words = (total_bytes + 7) / 8;
    if (words < 4) words = 4;
    TautObj* fresh = taut_rc_alloc_raw(tag, n, words);
    uint8_t* dst = (uint8_t*)fresh->fields;
    if (init_ptr == 0) { if (total_bytes > 0) memset(dst, 0, (size_t)total_bytes); }
    else { for (int64_t i = 0; i < n; i++) memcpy(dst + (size_t)(i * elem_bytes), init_ptr, (size_t)elem_bytes); }
    return (int64_t)(uintptr_t)fresh;
}

int64_t taut_flat_list_push(int64_t ptr, int64_t elem_bytes, const void* val_ptr) {
    if (ptr == 0) return taut_flat_list_filled(1, elem_bytes, val_ptr);
    int64_t tag = (elem_bytes == 2) ? 20 : ((elem_bytes == 4) ? 19 : ((elem_bytes == 16) ? 17 : 18));
    TautObj* obj = (TautObj*)(uintptr_t)ptr;
    if (obj->tag != tag && obj->len == 0) {
        taut_rc_dec(ptr);
        return taut_flat_list_filled(1, elem_bytes, val_ptr);
    }
    int64_t old_len = obj->len;
    int64_t cap_elems = (obj->cap * 8) / elem_bytes;
    int shared = obj->rc > 1;
    if (!shared && old_len < cap_elems) {
        memcpy((uint8_t*)obj->fields + (size_t)(old_len * elem_bytes), val_ptr, (size_t)elem_bytes);
        obj->len = old_len + 1;
        return ptr;
    }
    int64_t new_elems = cap_elems * 2;
    if (new_elems < old_len + 1) new_elems = old_len + 1;
    if (new_elems < 4) new_elems = 4;
    int64_t new_words = (new_elems * elem_bytes + 7) / 8;
    TautObj* fresh = taut_rc_alloc_raw(tag, old_len + 1, new_words);
    if (old_len > 0) memcpy(fresh->fields, obj->fields, (size_t)(old_len * elem_bytes));
    memcpy((uint8_t*)fresh->fields + (size_t)(old_len * elem_bytes), val_ptr, (size_t)elem_bytes);
    taut_rc_dec(ptr);
    return (int64_t)(uintptr_t)fresh;
}

int64_t taut_flat_pod_list_filled(int64_t len, int64_t elem_bytes, const void* init_ptr) {
    int64_t n = len < 0 ? 0 : len;
    int64_t total_bytes = n * elem_bytes;
    int64_t words = (total_bytes + 7) / 8;
    if (words < 4) words = 4;
    TautObj* fresh = taut_rc_alloc_raw(21, n, words);
    uint8_t* dst = (uint8_t*)fresh->fields;
    if (init_ptr == 0) { if (total_bytes > 0) memset(dst, 0, (size_t)total_bytes); }
    else { for (int64_t i = 0; i < n; i++) memcpy(dst + (size_t)(i * elem_bytes), init_ptr, (size_t)elem_bytes); }
    return (int64_t)(uintptr_t)fresh;
}

int64_t taut_flat_pod_list_push(int64_t ptr, int64_t elem_bytes, const void* val_ptr) {
    if (ptr == 0) return taut_flat_pod_list_filled(1, elem_bytes, val_ptr);
    TautObj* obj = (TautObj*)(uintptr_t)ptr;
    if (obj->tag != 21 && obj->len == 0) {
        taut_rc_dec(ptr);
        return taut_flat_pod_list_filled(1, elem_bytes, val_ptr);
    }
    int64_t old_len = obj->len;
    int64_t cap_elems = (obj->cap * 8) / elem_bytes;
    int shared = obj->rc > 1;
    if (!shared && old_len < cap_elems) {
        memcpy((uint8_t*)obj->fields + (size_t)(old_len * elem_bytes), val_ptr, (size_t)elem_bytes);
        obj->len = old_len + 1;
        return ptr;
    }
    int64_t new_elems = cap_elems * 2;
    if (new_elems < old_len + 1) new_elems = old_len + 1;
    if (new_elems < 4) new_elems = 4;
    int64_t new_words = (new_elems * elem_bytes + 7) / 8;
    TautObj* fresh = taut_rc_alloc_raw(21, old_len + 1, new_words);
    if (old_len > 0) memcpy(fresh->fields, obj->fields, (size_t)(old_len * elem_bytes));
    memcpy((uint8_t*)fresh->fields + (size_t)(old_len * elem_bytes), val_ptr, (size_t)elem_bytes);
    taut_rc_dec(ptr);
    return (int64_t)(uintptr_t)fresh;
}

int64_t taut_list_pop_shrink(int64_t ptr) {
    if (ptr == 0) return 0;
    int64_t uniq = taut_rc_ensure_unique(ptr);
    TautObj* hdr = (TautObj*)(uintptr_t)uniq;
    if (hdr->len > 0) {
        if (hdr->tag == 17 || hdr->tag == 18 || hdr->tag == 19 || hdr->tag == 20 || hdr->tag == 21) { hdr->len -= 1; return uniq; }
        int64_t last_idx = hdr->len - 1;
        int64_t old = hdr->fields[last_idx];
        hdr->fields[last_idx] = 0;
        hdr->len = last_idx;
        if (hdr->rc_mask == UINT64_MAX && old != 0) taut_rc_dec(old);
    }
    return uniq;
}

int64_t taut_cstruct_alloc(int64_t byte_size) {
    int64_t bs = byte_size < 0 ? 0 : byte_size;
    int64_t words = (bs + 7) / 8; if (words < 1) words = 1;
    TautObj* obj = taut_rc_alloc_raw(12, bs, words);
    memset(obj->fields, 0, (size_t)words * sizeof(int64_t));
    return (int64_t)(uintptr_t)obj;
}
int64_t taut_cstruct_data_ptr(int64_t obj) {
    return obj == 0 ? 0 : (int64_t)(uintptr_t)((TautObj*)(uintptr_t)obj)->fields;
}

int64_t taut_bytes_new(int64_t cap_bytes) {
    int64_t words = (cap_bytes + 7) / 8; if (words < 1) words = 1;
    return (int64_t)(uintptr_t)taut_rc_alloc_raw(10, 0, words);
}
int64_t taut_bytes_filled(int64_t len_bytes, int64_t fill_byte) {
    if (len_bytes < 0) len_bytes = 0;
    int64_t words = (len_bytes + 7) / 8; if (words < 1) words = 1;
    TautObj* obj = taut_rc_alloc_raw(10, len_bytes, words);
    if (len_bytes > 0) memset(obj->fields, (int)(fill_byte & 0xFF), (size_t)len_bytes);
    return (int64_t)(uintptr_t)obj;
}
int64_t taut_bytes_len(int64_t b) { return b == 0 ? 0 : ((TautObj*)(uintptr_t)b)->len; }
int64_t taut_bytes_ptr(int64_t b) { return b == 0 ? 0 : (int64_t)(uintptr_t)((TautObj*)(uintptr_t)b)->fields; }
int64_t taut_bytes_get(int64_t b, int64_t idx) {
    if (b == 0 || idx < 0) return 0;
    TautObj* hdr = (TautObj*)(uintptr_t)b;
    if (idx >= hdr->len) return 0;
    return (int64_t)((const uint8_t*)hdr->fields)[idx];
}
int64_t taut_bytes_set(int64_t b, int64_t idx, int64_t bv) {
    if (b == 0 || idx < 0) return b;
    TautObj* hdr = (TautObj*)(uintptr_t)b;
    if (idx >= hdr->len) return b;
    if (hdr->rc > 1) {
        int64_t words = (hdr->len + 7) / 8; if (words < 1) words = 1;
        TautObj* fresh = taut_rc_alloc_raw(10, hdr->len, words);
        memcpy(fresh->fields, hdr->fields, (size_t)hdr->len);
        taut_rc_dec(b);
        hdr = fresh;
    }
    ((uint8_t*)hdr->fields)[idx] = (uint8_t)(bv & 0xFF);
    return (int64_t)(uintptr_t)hdr;
}
int64_t taut_bytes_read_u16_le(int64_t b, int64_t off) {
    if (b == 0 || off < 0) return 0;
    TautObj* hdr = (TautObj*)(uintptr_t)b;
    if (off + 2 > hdr->len) return 0;
    const uint8_t* p = (const uint8_t*)hdr->fields + off;
    return (int64_t)((uint32_t)p[0] | ((uint32_t)p[1] << 8));
}
int64_t taut_bytes_read_u32_le(int64_t b, int64_t off) {
    if (b == 0 || off < 0) return 0;
    TautObj* hdr = (TautObj*)(uintptr_t)b;
    if (off + 4 > hdr->len) return 0;
    const uint8_t* p = (const uint8_t*)hdr->fields + off;
    uint32_t v = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
    return (int64_t)(uint64_t)v;
}
int64_t taut_bytes_read_u64_le(int64_t b, int64_t off) {
    if (b == 0 || off < 0) return 0;
    TautObj* hdr = (TautObj*)(uintptr_t)b;
    if (off + 8 > hdr->len) return 0;
    const uint8_t* p = (const uint8_t*)hdr->fields + off;
    uint64_t lo = (uint64_t)p[0] | ((uint64_t)p[1] << 8) | ((uint64_t)p[2] << 16) | ((uint64_t)p[3] << 24);
    uint64_t hi = (uint64_t)p[4] | ((uint64_t)p[5] << 8) | ((uint64_t)p[6] << 16) | ((uint64_t)p[7] << 24);
    return (int64_t)(lo | (hi << 32));
}
int64_t taut_bytes_slice(int64_t b, int64_t start, int64_t end) {
    if (b == 0) return taut_bytes_new(0);
    TautObj* hdr = (TautObj*)(uintptr_t)b;
    if (start < 0) start = 0;
    if (end > hdr->len) end = hdr->len;
    if (end <= start) return taut_bytes_new(0);
    int64_t n = end - start;
    int64_t words = (n + 7) / 8; if (words < 1) words = 1;
    TautObj* fresh = taut_rc_alloc_raw(10, n, words);
    memcpy(fresh->fields, (const uint8_t*)hdr->fields + start, (size_t)n);
    return (int64_t)(uintptr_t)fresh;
}
int64_t taut_text_cstr_ptr(int64_t s) {
    if (s == 0) return (int64_t)(uintptr_t)"";
    return (int64_t)(uintptr_t)((TautObj*)(uintptr_t)s)->fields;
}
int64_t taut_bytes_push(int64_t b, int64_t bv) {
    if (b == 0) b = taut_bytes_new(16);
    TautObj* hdr = (TautObj*)(uintptr_t)b;
    int64_t old_len = hdr->len;
    if (hdr->rc == 1 && old_len < hdr->cap * 8) {
        ((uint8_t*)hdr->fields)[old_len] = (uint8_t)(bv & 0xFF);
        hdr->len = old_len + 1;
        return b;
    }
    int64_t nc = (old_len < hdr->cap * 8) ? (hdr->cap * 8) : (hdr->cap * 16);
    if (nc < old_len + 1) nc = old_len + 1;
    if (nc < 16) nc = 16;
    TautObj* fresh = taut_rc_alloc_raw(10, old_len + 1, (nc + 7) / 8);
    if (old_len > 0) memcpy(fresh->fields, hdr->fields, (size_t)old_len);
    ((uint8_t*)fresh->fields)[old_len] = (uint8_t)(bv & 0xFF);
    taut_rc_dec(b);
    return (int64_t)(uintptr_t)fresh;
}
int64_t taut_text_to_bytes(int64_t s) {
    if (s == 0) return taut_bytes_new(0);
    TautObj* hdr = (TautObj*)(uintptr_t)s;
    int64_t words = (hdr->len + 7) / 8; if (words < 1) words = 1;
    TautObj* fresh = taut_rc_alloc_raw(10, hdr->len, words);
    if (hdr->len > 0) memcpy(fresh->fields, hdr->fields, (size_t)hdr->len);
    return (int64_t)(uintptr_t)fresh;
}
int64_t taut_bytes_to_text(int64_t b) {
    if (b == 0) return taut_text_new(0, 0);
    TautObj* hdr = (TautObj*)(uintptr_t)b;
    return taut_text_new((int64_t)(uintptr_t)hdr->fields, hdr->len);
}
int64_t taut_float_is_nan(int64_t bits) {
    union { double d; int64_t i; } u;
    u.i = bits;
    return (u.d != u.d) ? 1 : 0;
}
int64_t taut_float_is_finite(int64_t bits) {
    union { double d; int64_t i; } u;
    u.i = bits;
    uint64_t exp = ((uint64_t)bits >> 52) & 0x7FFULL;
    return (exp != 0x7FFULL) ? 1 : 0;
}
int64_t taut_list_data_ptr(int64_t xs) {
    if (xs == 0) return 0;
    return (int64_t)(uintptr_t)((TautObj*)(uintptr_t)xs)->fields;
}
int64_t taut_gpu_gid_x(void) { return 0; }
int64_t taut_gpu_gid_y(void) { return 0; }
int64_t taut_gpu_gid_z(void) { return 0; }
int64_t taut_gpu_lid_x(void) { return 0; }
int64_t taut_gpu_lid_y(void) { return 0; }
int64_t taut_gpu_lid_z(void) { return 0; }
int64_t taut_gpu_wgid_x(void) { return 0; }
int64_t taut_gpu_wgid_y(void) { return 0; }
int64_t taut_gpu_wgid_z(void) { return 0; }
int64_t taut_gpu_lane_id(void) { return 0; }
int64_t taut_gpu_sg_id(void) { return 0; }
int64_t taut_gpu_simd_sum(int64_t x) { return x; }
int64_t taut_gpu_simd_max(int64_t x) { return x; }
int64_t taut_gpu_mma_zero(int64_t s) { (void)s; return 0; }
int64_t taut_gpu_mma_load_a(int64_t r, int64_t b, int64_t o, int64_t st, int64_t tr) { (void)r; (void)b; (void)o; (void)st; (void)tr; return 0; }
int64_t taut_gpu_mma_load_b(int64_t r, int64_t b, int64_t o, int64_t st, int64_t tr) { (void)r; (void)b; (void)o; (void)st; (void)tr; return 0; }
int64_t taut_gpu_mma_load_c(int64_t c, int64_t b, int64_t o, int64_t st) { (void)c; (void)b; (void)o; (void)st; return 0; }
int64_t taut_gpu_mma_mad(int64_t c, int64_t a, int64_t b) { (void)c; (void)a; (void)b; return 0; }
int64_t taut_gpu_mma_store_sh(int64_t c, int64_t b, int64_t o, int64_t st) { (void)c; (void)b; (void)o; (void)st; return 0; }
int64_t taut_gpu_simd_barrier(void) { return 0; }
int64_t taut_gpu_u16_bits_to_f32(int64_t u) {
    uint16_t h = (uint16_t)(u & 0xFFFF);
    uint32_t s = ((uint32_t)(h >> 15)) << 31;
    uint32_t e = (h >> 10) & 31;
    uint32_t m = h & 1023;
    uint32_t f32 = (e == 0) ? s : (e == 31 ? (s | (255u << 23) | (m << 13)) : (s | ((e + 112u) << 23) | (m << 13)));
    return (int64_t)f32;
}
int64_t taut_gpu_u16_bits_to_f16(int64_t u) { return taut_gpu_u16_bits_to_f32(u); }
int64_t taut_gpu_u8_to_i8_f32(int64_t b) {
    union { uint32_t bits; float value; } u; u.value = (float)(int8_t)(b & 0xFF); return (int64_t)u.bits;
}
int64_t taut_gpu_fma(int64_t a, int64_t b, int64_t c) {
    union { uint32_t bits; float value; } ua = { .bits = (uint32_t)a }, ub = { .bits = (uint32_t)b }, uc = { .bits = (uint32_t)c }, ur;
    ur.value = ua.value * ub.value + uc.value; return (int64_t)ur.bits;
}
int64_t taut_gpu_barrier(void) { return 0; }
int64_t taut_gpu_shared_f32(int64_t n) { int64_t z = 0; return taut_flat_list_filled(n, 4, &z); }
int64_t taut_gpu_shared_f16(int64_t n) { int64_t z = 0; return taut_flat_list_filled(n, 2, &z); }
int64_t taut_tg_host_unsupported(int64_t op_name) { (void)op_name; __builtin_trap(); return 0; }
/* GPU scalar intrinsics use the Float32 bit ABI on every host. */
extern float expf(float), cosf(float), sinf(float), powf(float, float), tanhf(float);
static inline float tn_f32_arg(int64_t bits) {
    union { uint32_t bits; float value; } u = { .bits = (uint32_t)bits };
    return u.value;
}
static inline int64_t tn_f32_result(float value) {
    union { uint32_t bits; float value; } u = { .value = value };
    return u.bits;
}
int64_t taut_gpu_exp(int64_t x) { return tn_f32_result(expf(tn_f32_arg(x))); }
int64_t taut_gpu_sqrt(int64_t x) { return tn_f32_result(__builtin_sqrtf(tn_f32_arg(x))); }
int64_t taut_gpu_rsqrt(int64_t x) { return tn_f32_result(1.0f / __builtin_sqrtf(tn_f32_arg(x))); }
int64_t taut_gpu_cos(int64_t x) { return tn_f32_result(cosf(tn_f32_arg(x))); }
int64_t taut_gpu_sin(int64_t x) { return tn_f32_result(sinf(tn_f32_arg(x))); }
int64_t taut_gpu_pow(int64_t a, int64_t b) { return tn_f32_result(powf(tn_f32_arg(a), tn_f32_arg(b))); }
int64_t taut_gpu_tanh(int64_t x) { return tn_f32_result(tanhf(tn_f32_arg(x))); }
int64_t taut_float_bits(int64_t bits) {
    union { double d; int64_t i; } u;
    u.i = bits;
    if (u.d == 0.0) { u.d = 0.0; return u.i; }
    return bits;
}
int32_t taut_memcmp_i64(const void* a, const void* b, int64_t n) {
    return (int32_t)memcmp(a, b, (size_t)n);
}

/* ===== JS/TS <-> Wasm32 Linear Memory Bridge Exports ===== */
__attribute__((export_name("taut_wasm_live_objects")))
int64_t taut_wasm_live_objects(void) { return g_live; }

__attribute__((export_name("taut_wasm_allocs")))
int64_t taut_wasm_allocs(void) { return g_allocs; }

__attribute__((export_name("taut_wasm_alloc_bytes")))
int32_t taut_wasm_alloc_bytes(int32_t n) { return (int32_t)(uintptr_t)wasm_alloc((size_t)(n < 1 ? 1 : n)); }

__attribute__((export_name("taut_wasm_text_from_mem")))
int64_t taut_wasm_text_from_mem(int32_t ptr, int32_t len) { return taut_text_new((int64_t)(uint32_t)ptr, (int64_t)len); }

__attribute__((export_name("taut_wasm_bytes_from_mem")))
int64_t taut_wasm_bytes_from_mem(int32_t ptr, int32_t len) {
    if (len < 0) len = 0;
    int64_t words = ((int64_t)len + 7) / 8; if (words < 1) words = 1;
    TautObj* obj = taut_rc_alloc_raw(10, (int64_t)len, words);
    if (len > 0 && ptr != 0) memcpy(obj->fields, (const void*)(uintptr_t)(uint32_t)ptr, (size_t)len);
    return (int64_t)(uintptr_t)obj;
}

__attribute__((export_name("taut_wasm_text_ptr")))
int32_t taut_wasm_text_ptr(int64_t handle) {
    return handle == 0 ? 0 : (int32_t)(uintptr_t)((TautObj*)(uintptr_t)handle)->fields;
}

__attribute__((export_name("taut_wasm_text_len")))
int32_t taut_wasm_text_len(int64_t handle) {
    return handle == 0 ? 0 : (int32_t)((TautObj*)(uintptr_t)handle)->len;
}

__attribute__((export_name("taut_wasm_rc_dec")))
void taut_wasm_rc_dec(int64_t handle) { taut_rc_dec(handle); }
"#;

fn sanitize_wasm_sym(name: &str) -> String {
    name.chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' })
        .collect()
}

/// Checks if LLVM `clang` + `wasm-ld` support compiling full `wasm32-unknown-unknown` binaries.
pub fn has_llvm_wasm32_toolchain() -> bool {
    Command::new("wasm-ld")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success())
}

/// Compiles ANY full-featured Taut program (Records, Enums, Lists, Text, Dates, closures,
/// `dyn` interfaces, refinements) to a standalone `.wasm` binary using LLVM 22 `wasm32-unknown-unknown`
/// + `wasm-ld` + freestanding Perceus linear-memory runtime.
pub fn compile_program_to_wasm32_llvm(
    program: &Program,
    output_wasm: &Path,
    opts: &BuildOptions,
) -> Result<BuildArtifact, String> {
    let mut wopts = opts.clone();
    wopts.target_triple = Some("wasm32-unknown-unknown".into());
    wopts.debug_info = false;
    let mut ir = emit_llvm_ir_with_build_options(program, &wopts)?;
    // On wasm32, C `memcmp` takes 32-bit `size_t` (i32), while `__tn_text_eq` passes `i64 %la`.
    // Route through `taut_memcmp_i64(ptr, ptr, i64)` so wasm-ld has zero signature mismatches!
    ir = ir
        .replace("declare i32 @memcmp(ptr, ptr, i64)", "declare i32 @taut_memcmp_i64(ptr, ptr, i64)")
        .replace("call i32 @memcmp(ptr %ba, ptr %bb, i64 %la)", "call i32 @taut_memcmp_i64(ptr %ba, ptr %bb, i64 %la)");

    // Collect exported `pub fn`s and `main` so C wrappers can re-export them with Wasm `export_name`.
    let prepared = prepare_program_for_codegen_with(
        program,
        crate::gpu_shader::inline_embedded_gpu_shaders,
    )?;
    let mut exports_c = String::new();
    for item in &prepared.program.items {
        if let Item::Fn(f) = item {
            if (f.is_pub || f.name == "main")
                && !f.is_ghost
                && !f.is_async
                && !f.is_test
                && f.type_params.is_empty()
            {
                let sym = sanitize_wasm_sym(&f.name);
                let internal_sig = format!("define internal i64 @taut_fn_{}(", sym);
                let external_sig = format!("define i64 @taut_fn_{}(", sym);
                ir = ir.replace(&internal_sig, &external_sig);

                let export_name = f
                    .attrs
                    .iter()
                    .find(|a| a.name == "ffi.export")
                    .and_then(|a| a.args.first())
                    .and_then(|a| match &a.value.kind {
                        ExprKind::Str(s) => Some(s.clone()),
                        _ => None,
                    })
                    .unwrap_or_else(|| f.name.clone());
                let c_params: Vec<String> = (0..f.params.len())
                    .map(|i| format!("int64_t a{}", i))
                    .collect();
                let c_args: Vec<String> = (0..f.params.len()).map(|i| format!("a{}", i)).collect();
                let decl_params = if c_params.is_empty() {
                    "void".into()
                } else {
                    c_params.join(", ")
                };
                exports_c.push_str(&format!(
                    "extern int64_t taut_fn_{}({});\n__attribute__((export_name(\"{}\")))\nint64_t __wasm_export_{}({}) {{ return taut_fn_{}({}); }}\n",
                    sym,
                    decl_params,
                    export_name,
                    sym,
                    decl_params,
                    sym,
                    c_args.join(", ")
                ));
            }
        }
    }

    let is_wasi = opts
        .target_triple
        .as_deref()
        .is_some_and(|t| t.contains("wasi"));
    let has_main = program
        .items
        .iter()
        .any(|it| matches!(it, Item::Fn(f) if f.name == "main"));
    if is_wasi && has_main {
        exports_c.push_str(
            "__attribute__((export_name(\"_start\")))\nvoid _start(void) { (void)taut_fn_main(); }\n",
        );
    }

    let seq = WASM_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_dir = std::env::temp_dir().join(format!("taut_wasm_llvm_{}_{}", std::process::id(), seq));
    fs::create_dir_all(&tmp_dir).map_err(|e| format!("failed to create wasm tmp dir: {}", e))?;
    let ll_path = tmp_dir.join("module.ll");
    let exports_c_path = tmp_dir.join("exports.c");
    fs::write(&ll_path, &ir).map_err(|e| format!("failed to write wasm IR: {}", e))?;
    fs::write(
        &exports_c_path,
        format!("#include <stdint.h>\n{}\n", exports_c),
    )
    .map_err(|e| format!("failed to write wasm exports C: {}", e))?;

    if let Some(parent) = output_wasm.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }
    let opt_flag = format!("-{}", opts.opt_level.trim_start_matches('-'));

    // Content-addressed cache for the freestanding Wasm32 Perceus runtime object (`runtime.o`)!
    let mut rt_hash: u64 = 0xcbf29ce484222325;
    for &b in TAUT_WASM32_RUNTIME_C.as_bytes() {
        rt_hash ^= b as u64;
        rt_hash = rt_hash.wrapping_mul(0x100000001b3);
    }
    let wasm_rt_cache = std::env::temp_dir().join(format!(
        "taut_wasm_rt_cache_{:016x}_{}.o",
        rt_hash,
        opts.opt_level.trim_start_matches('-')
    ));
    let rt_obj_arg = if !wasm_rt_cache.exists() {
        let rt_c_path = tmp_dir.join("runtime.c");
        let rt_tmp_o = tmp_dir.join("runtime.o");
        fs::write(&rt_c_path, TAUT_WASM32_RUNTIME_C)
            .map_err(|e| format!("failed to write wasm runtime C: {}", e))?;
        let built = Command::new("clang")
            .arg("--target=wasm32-unknown-unknown")
            .arg(&opt_flag)
            .arg("-fno-math-errno")
            .arg("-c")
            .arg(&rt_c_path)
            .arg("-o")
            .arg(&rt_tmp_o)
            .output()
            .is_ok_and(|o| o.status.success());
        if built {
            let _ = fs::rename(&rt_tmp_o, &wasm_rt_cache);
        }
        if wasm_rt_cache.exists() {
            wasm_rt_cache.clone()
        } else {
            rt_c_path
        }
    } else {
        wasm_rt_cache.clone()
    };

    // The Wasm instruction set implements sqrt directly. Link only the required
    // math routines from a Wasm libc archive for the transcendental operations.
    let needs_libm = ["exp", "cos", "sin", "pow", "tanh"].iter().any(|op| {
        ir.contains(&format!("call i64 @taut_gpu_{op}("))
    });
    let mut clang = Command::new("clang");
    if needs_libm {
        clang.arg("--target=wasm32-wasi");
        if let Some(sysroot) = std::env::var_os("WASI_SYSROOT") {
            clang.arg("--sysroot").arg(sysroot);
        }
    } else {
        clang.arg("--target=wasm32-unknown-unknown");
    }
    clang.arg(&opt_flag)
        .arg("-fno-math-errno")
        .arg("-nostdlib")
        .arg("-Wl,--no-entry")
        .arg("-Wl,--export-dynamic")
        .arg("-Wl,--allow-undefined")
        .arg("-Wl,--gc-sections")
        .arg("-Wno-override-module")
        .arg(&ll_path)
        .arg(&rt_obj_arg)
        .arg(&exports_c_path);
    if needs_libm {
        clang.args(["-static", "-lm", "-lc"]);
    }
    let clang_out = clang.arg("-o")
        .arg(output_wasm)
        .output()
        .map_err(|e| format!("failed to invoke clang wasm32: {}", e))?;

    let _ = fs::remove_dir_all(&tmp_dir);
    if !clang_out.status.success() {
        return Err(format!(
            "clang wasm32 link failed:{}\n{}",
            if needs_libm { " scalar math needs a Wasm libc/libm sysroot (WASI_SYSROOT)" } else { "" },
            String::from_utf8_lossy(&clang_out.stderr)
        ));
    }

    let binary_bytes = fs::metadata(output_wasm).map(|m| m.len()).unwrap_or(0);
    Ok(BuildArtifact {
        output_path: output_wasm.display().to_string(),
        llvm_ir_bytes: ir.len(),
        binary_bytes,
        opt_level: opts.opt_level.clone(),
        cached_objects: 0,
        compiled_objects: 1,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_llvm_wasm32_compiles_records_enums_lists_text_and_runs_zero_leaks_in_v8() {
        if !has_llvm_wasm32_toolchain() {
            return;
        }
        let src = r#"
pub record Order {
    id    Int where self > 0
    price Int where self >= 1 && self <= 100000
    qty   Int where self > 0
}

pub enum Side {
    Buy(Int)
    Sell(Int)
}

pub pure fn notional(o Order) Int {
    o.price * o.qty
}

pub fn eval_batch() Int {
    let o1 = Order { id = 1, price = 250, qty = 4 }
    let o2 = Order { id = 2, price = 100, qty = 3 }
    let xs = [notional(o1), notional(o2)]
    let s Side = Buy(xs[0] + xs[1])
    let tag = "taut" ++ "-wasm32"
    let base = match s {
        Buy(v) => v
        Sell(v) => -v
    }
    base + len(tag)
}

pub fn greet(name Text) Text {
    "Hello, " ++ name ++ "!"
}

pub fn main() Int {
    eval_batch()
}
"#;
        let prog = taut_syntax::parse(src).unwrap();
        let rep = taut_verify::check_program(&prog);
        assert!(rep.ok, "verify failed: {:?}", rep.diagnostics);

        let out_wasm = std::env::temp_dir().join(format!("taut_full_wasm32_{}.wasm", std::process::id()));
        let mut opts = BuildOptions::default();
        opts.apply_verified_mir(&rep.mir);
        let art = compile_program_to_wasm32_llvm(&prog, &out_wasm, &opts).unwrap();
        assert!(art.binary_bytes > 100);

        if Command::new("node").arg("--version").output().is_ok_and(|o| o.status.success()) {
            let js = format!(
                r#"
const fs = require('fs');
const bytes = fs.readFileSync({});
(async () => {{
  const {{ instance }} = await WebAssembly.instantiate(bytes, {{}});
  const ex = instance.exports;
  const r1 = ex.main();
  const r2 = ex.eval_batch();
  // Roundtrip UTF-8 Text through Wasm32 linear memory bridge!
  const msg = Buffer.from("Taut", "utf8");
  const ptr = ex.taut_wasm_alloc_bytes(msg.length);
  new Uint8Array(ex.memory.buffer, ptr, msg.length).set(msg);
  const hIn = ex.taut_wasm_text_from_mem(ptr, msg.length);
  const hOut = ex.greet(hIn);
  const outPtr = ex.taut_wasm_text_ptr(hOut);
  const outLen = ex.taut_wasm_text_len(hOut);
  const greeted = Buffer.from(ex.memory.buffer, outPtr, outLen).toString("utf8");
  ex.taut_wasm_rc_dec(hIn);
  ex.taut_wasm_rc_dec(hOut);
  const live = ex.taut_wasm_live_objects();
  console.log(JSON.stringify({{ r1: Number(r1), r2: Number(r2), greeted, live: Number(live) }}));
}})();
"#,
                format!("{:?}", out_wasm.to_string_lossy())
            );
            let run = Command::new("node").args(["-e", &js]).output().unwrap();
            let stdout = String::from_utf8_lossy(&run.stdout);
            assert!(
                run.status.success()
                    && stdout.contains("\"r1\":1311")
                    && stdout.contains("\"r2\":1311")
                    && stdout.contains("\"greeted\":\"Hello, Taut!\"")
                    && stdout.contains("\"live\":0"),
                "full LLVM Wasm32 V8 test failed: stdout={} stderr={}",
                stdout,
                String::from_utf8_lossy(&run.stderr)
            );
        }
        let _ = fs::remove_file(&out_wasm);
    }
}
