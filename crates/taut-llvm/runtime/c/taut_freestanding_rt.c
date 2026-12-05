
/* ===== Taut Freestanding Bare-Metal Perceus Runtime (Zero libc / Zero OS!) ===== */
#include <stddef.h>
#include <stdint.h>

#ifndef TAUT_EMBEDDED_HEAP_BYTES
#define TAUT_EMBEDDED_HEAP_BYTES 32768
#endif

typedef struct {
    int64_t rc;
    int64_t tag;
    int64_t len;
    int64_t cap;
    uint64_t rc_mask;
    int64_t fields[];
} TautObj;

static uint8_t g_tn_static_heap[TAUT_EMBEDDED_HEAP_BYTES] __attribute__((aligned(16)));
static size_t g_tn_heap_off = 0;
static int64_t g_tn_live = 0;

static void* tn_fs_alloc(size_t bytes) {
    size_t aligned = (bytes + 15u) & ~(size_t)15u;
    if (g_tn_heap_off + aligned > sizeof(g_tn_static_heap)) {
        for (;;) {} /* OOM trap on bare-metal MCU */
    }
    void* p = &g_tn_static_heap[g_tn_heap_off];
    g_tn_heap_off += aligned;
    return p;
}

static void tn_fs_zero(void* dst, size_t n) {
    uint8_t* p = (uint8_t*)dst;
    for (size_t i = 0; i < n; i++) p[i] = 0;
}

static void tn_fs_copy(void* dst, const void* src, size_t n) {
    uint8_t* d = (uint8_t*)dst;
    const uint8_t* s = (const uint8_t*)src;
    for (size_t i = 0; i < n; i++) d[i] = s[i];
}

void taut_rt_assert_fail(int64_t line) { (void)line; for (;;) {} }
void taut_trace_push(int64_t f, int64_t fi, int64_t l) { (void)f; (void)fi; (void)l; }
void taut_trace_pop(void) {}
int64_t taut_rt_panic(int64_t m, int64_t fi, int64_t l) { (void)m; (void)fi; (void)l; for (;;) {} }
void taut_rt_overflow_trap(int64_t line) { (void)line; for (;;) {} }
int64_t taut_tg_host_unsupported(int64_t op_name) { (void)op_name; for (;;) {} }
int64_t taut_rt_print_int(int64_t v) { return v; }
int64_t taut_rt_print_float(int64_t bits) { (void)bits; return 0; }
int64_t taut_rt_print_bool(int64_t v) { (void)v; return 0; }
int64_t taut_rt_print_text(int64_t s) { (void)s; return 0; }
int64_t taut_rt_print_int_part(int64_t v) { return v; }
int64_t taut_rt_print_float_part(int64_t bits) { (void)bits; return 0; }
int64_t taut_rt_print_bool_part(int64_t v) { (void)v; return 0; }
int64_t taut_rt_print_text_part(int64_t s) { (void)s; return 0; }
int64_t taut_arena_enter(void) { return (int64_t)g_tn_heap_off; }
void taut_arena_exit(int64_t mark) {
    if (mark >= 0 && (size_t)mark <= g_tn_heap_off) g_tn_heap_off = (size_t)mark;
}

int64_t taut_rc_alloc(int64_t tag, int64_t len) {
    int64_t lu = len < 0 ? 0 : len;
    int64_t cap = lu < 1 ? 1 : lu;
    TautObj* obj = (TautObj*)tn_fs_alloc(sizeof(TautObj) + (size_t)cap * sizeof(int64_t));
    obj->rc = 1;
    obj->tag = tag;
    obj->len = lu;
    obj->cap = cap;
    obj->rc_mask = 0;
    tn_fs_zero(obj->fields, (size_t)cap * sizeof(int64_t));
    g_tn_live++;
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
void taut_rc_register_drop(int64_t tag, int64_t fn_ptr, int64_t is_inout) { (void)tag; (void)fn_ptr; (void)is_inout; }
int64_t taut_weak_new(int64_t target) { (void)target; return taut_rc_alloc(25, 1); }
int64_t taut_weak_upgrade(int64_t w) { (void)w; return taut_rc_alloc(2, 0); }
int64_t taut_weak_is_alive(int64_t w) { (void)w; return 0; }
void taut_rc_free_obj(int64_t ptr) {
    if (ptr == 0) return;
    TautObj* obj = (TautObj*)(uintptr_t)ptr;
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
    g_tn_live--;
}

void taut_rc_dec(int64_t ptr) {
    if (ptr == 0) return;
    TautObj* obj = (TautObj*)(uintptr_t)ptr;
    if (obj->rc <= 0) return;
    obj->rc--;
    if (obj->rc == 0) taut_rc_free_obj(ptr);
}

int64_t taut_rc_ensure_unique(int64_t ptr) {
    if (ptr == 0) return 0;
    TautObj* obj = (TautObj*)(uintptr_t)ptr;
    if (obj->rc <= 1) return ptr;
    if (obj->tag == 1 || obj->tag == 5 || obj->tag == 10 || obj->tag == 12 || obj->tag == 16) {
        int64_t extra = (obj->tag == 1 || obj->tag == 5) ? 1 : 0;
        int64_t words = (obj->len + extra + 7) / 8;
        if (words < 1) words = 1;
        int64_t fp = taut_rc_alloc(obj->tag, words);
        TautObj* fresh = (TautObj*)(uintptr_t)fp;
        fresh->len = obj->len;
        if (obj->len > 0) tn_fs_copy(fresh->fields, obj->fields, (size_t)obj->len);
        if (extra) ((uint8_t*)fresh->fields)[obj->len] = 0;
        taut_rc_dec(ptr);
        return fp;
    }
    if (obj->tag == 17 || obj->tag == 18 || obj->tag == 19 || obj->tag == 20) {
        int64_t eb = (obj->tag == 20) ? 2 : ((obj->tag == 19) ? 4 : ((obj->tag == 17) ? 16 : 32));
        int64_t pad = (obj->tag == 17 || obj->tag == 18) ? 3 : 0;
        int64_t total_bytes = obj->len * eb;
        int64_t words = (total_bytes + 7) / 8;
        if (words < 2) words = 2;
        int64_t fp = taut_rc_alloc(obj->tag, words + pad);
        TautObj* fresh = (TautObj*)(uintptr_t)fp;
        fresh->len = obj->len;
        fresh->cap = words;
        if (total_bytes > 0) tn_fs_copy(fresh->fields + pad, obj->fields + pad, (size_t)total_bytes);
        taut_rc_dec(ptr);
        return fp;
    }
    if (obj->tag == 21) {
        int64_t words = obj->cap < 4 ? 4 : obj->cap;
        int64_t fp = taut_rc_alloc(21, words + 3);
        TautObj* fresh = (TautObj*)(uintptr_t)fp;
        fresh->len = obj->len;
        fresh->cap = words;
        tn_fs_copy(fresh->fields + 3, obj->fields + 3, (size_t)words * sizeof(int64_t));
        taut_rc_dec(ptr);
        return fp;
    }
    int64_t cap = obj->cap < obj->len ? obj->len : obj->cap;
    if (cap < 1) cap = 1;
    int64_t fp = taut_rc_alloc(obj->tag, cap);
    TautObj* fresh = (TautObj*)(uintptr_t)fp;
    fresh->len = obj->len;
    uint64_t mask = obj->rc_mask;
    fresh->rc_mask = mask;
    if (obj->len > 0) tn_fs_copy(fresh->fields, obj->fields, (size_t)obj->len * sizeof(int64_t));
    if (mask == UINT64_MAX) {
        for (int64_t i = 0; i < obj->len; i++) {
            if (obj->fields[i] != 0) taut_rc_inc(obj->fields[i]);
        }
    } else if (mask != 0) {
        int64_t n = obj->len < 64 ? obj->len : 64;
        for (int64_t i = 0; i < n; i++) {
            if ((mask & (1ULL << i)) && obj->fields[i] != 0) taut_rc_inc(obj->fields[i]);
        }
    }
    taut_rc_dec(ptr);
    return fp;
}

int64_t taut_rc_get_field(int64_t ptr, int64_t idx) {
    if (ptr == 0) return 0;
    return ((TautObj*)(uintptr_t)ptr)->fields[idx];
}
void taut_rc_set_field(int64_t ptr, int64_t idx, int64_t val) {
    if (ptr != 0) ((TautObj*)(uintptr_t)ptr)->fields[idx] = val;
}
void taut_rc_set_field_raw(int64_t ptr, int64_t idx, int64_t val) {
    if (ptr != 0) ((TautObj*)(uintptr_t)ptr)->fields[idx] = val;
}
int64_t taut_rc_get_tag(int64_t ptr) { return ptr ? ((TautObj*)(uintptr_t)ptr)->tag : 0; }
int64_t taut_rc_get_len(int64_t ptr) { return ptr ? ((TautObj*)(uintptr_t)ptr)->len : 0; }

int64_t taut_text_new(int64_t data_ptr, int64_t byte_len) {
    int64_t lu = byte_len < 0 ? 0 : byte_len;
    int64_t words = (lu + 8) / 8;
    int64_t p = taut_rc_alloc(1, words);
    TautObj* obj = (TautObj*)(uintptr_t)p;
    obj->len = lu;
    if (data_ptr != 0 && lu > 0) tn_fs_copy(obj->fields, (const void*)(uintptr_t)data_ptr, (size_t)lu);
    return p;
}
int64_t taut_text_eq(int64_t a, int64_t b) {
    if (a == b) return 1;
    if (!a || !b) return 0;
    TautObj* oa = (TautObj*)(uintptr_t)a;
    TautObj* ob = (TautObj*)(uintptr_t)b;
    if (oa->len != ob->len) return 0;
    const uint8_t* pa = (const uint8_t*)oa->fields;
    const uint8_t* pb = (const uint8_t*)ob->fields;
    for (int64_t i = 0; i < oa->len; i++) if (pa[i] != pb[i]) return 0;
    return 1;
}
int64_t taut_list_filled(int64_t len, int64_t init_val, int64_t elem_is_rc) {
    int64_t p = taut_rc_alloc(4, len);
    TautObj* obj = (TautObj*)(uintptr_t)p;
    if (elem_is_rc) obj->rc_mask = UINT64_MAX;
    for (int64_t i = 0; i < len; i++) obj->fields[i] = init_val;
    return p;
}
int64_t taut_list_push(int64_t ptr, int64_t val) {
    if (ptr == 0) { int64_t f = taut_rc_alloc(4, 1); ((TautObj*)(uintptr_t)f)->fields[0] = val; return f; }
    TautObj* obj = (TautObj*)(uintptr_t)ptr;
    if (obj->rc <= 1 && obj->len < obj->cap) { obj->fields[obj->len++] = val; return ptr; }
    int64_t nc = obj->cap < 4 ? 4 : obj->cap * 2;
    int64_t fp = taut_rc_alloc(4, nc);
    TautObj* fresh = (TautObj*)(uintptr_t)fp;
    fresh->len = obj->len + 1;
    fresh->rc_mask = obj->rc_mask;
    tn_fs_copy(fresh->fields, obj->fields, (size_t)obj->len * sizeof(int64_t));
    fresh->fields[obj->len] = val;
    taut_rc_dec(ptr);
    return fp;
}
int64_t taut_list_pop_shrink(int64_t ptr) {
    if (ptr == 0) return 0;
    int64_t uniq = taut_rc_ensure_unique(ptr);
    TautObj* obj = (TautObj*)(uintptr_t)uniq;
    if (obj->len > 0) {
        if (obj->tag == 17 || obj->tag == 18 || obj->tag == 19 || obj->tag == 20 || obj->tag == 21) {
            obj->len--;
            return uniq;
        }
        int64_t last_idx = obj->len - 1;
        int64_t old = obj->fields[last_idx];
        obj->fields[last_idx] = 0;
        obj->len = last_idx;
        if (obj->rc_mask == UINT64_MAX && old != 0) taut_rc_dec(old);
    }
    return uniq;
}
int64_t taut_flat_list_filled(int64_t len, int64_t eb, const void* init_ptr) {
    int64_t n = len < 0 ? 0 : len;
    int64_t stride = eb <= 0 ? 8 : eb;
    int64_t tag = (stride == 2) ? 20 : ((stride == 4) ? 19 : ((stride == 16) ? 17 : 18));
    int64_t pad = (tag == 17 || tag == 18) ? 3 : 0;
    int64_t words = (n * stride + 7) / 8;
    if (words < 4) words = 4;
    int64_t p = taut_rc_alloc(tag, words + pad);
    TautObj* obj = (TautObj*)(uintptr_t)p;
    obj->len = n;
    obj->cap = words;
    uint8_t* dst = (uint8_t*)(obj->fields + pad);
    if (init_ptr) {
        for (int64_t i = 0; i < n; i++) tn_fs_copy(dst + (size_t)(i * stride), init_ptr, (size_t)stride);
    }
    return p;
}
int64_t taut_flat_list_push(int64_t ptr, int64_t eb, const void* val_ptr) {
    int64_t stride = eb <= 0 ? 8 : eb;
    int64_t tag = (stride == 2) ? 20 : ((stride == 4) ? 19 : ((stride == 16) ? 17 : 18));
    int64_t pad = (tag == 17 || tag == 18) ? 3 : 0;
    if (ptr == 0) return taut_flat_list_filled(1, stride, val_ptr);
    TautObj* obj = (TautObj*)(uintptr_t)ptr;
    if (obj->tag != tag && obj->len == 0) {
        taut_rc_dec(ptr);
        return taut_flat_list_filled(1, stride, val_ptr);
    }
    int64_t old_len = obj->len;
    int64_t cap_elems = (obj->cap * 8) / stride;
    int shared = obj->rc > 1;
    if (!shared && old_len < cap_elems) {
        if (val_ptr) tn_fs_copy((uint8_t*)(obj->fields + pad) + (size_t)(old_len * stride), val_ptr, (size_t)stride);
        obj->len = old_len + 1;
        return ptr;
    }
    int64_t new_elems = (old_len >= cap_elems) ? (cap_elems * 2) : (old_len + 4);
    if (new_elems < old_len + 1) new_elems = old_len + 1;
    if (new_elems < 4) new_elems = 4;
    int64_t new_words = (new_elems * stride + 7) / 8;
    int64_t fp = taut_rc_alloc(tag, new_words + pad);
    TautObj* fresh = (TautObj*)(uintptr_t)fp;
    fresh->len = old_len + 1;
    fresh->cap = new_words;
    if (old_len > 0) tn_fs_copy(fresh->fields + pad, obj->fields + pad, (size_t)(old_len * stride));
    if (val_ptr) tn_fs_copy((uint8_t*)(fresh->fields + pad) + (size_t)(old_len * stride), val_ptr, (size_t)stride);
    taut_rc_dec(ptr);
    return fp;
}
int64_t taut_flat_pod_list_filled(int64_t len, int64_t eb, const void* init_ptr) {
    int64_t n = len < 0 ? 0 : len;
    int64_t stride = eb <= 0 ? 8 : eb;
    int64_t words = (n * stride + 7) / 8;
    if (words < 4) words = 4;
    int64_t p = taut_rc_alloc(21, words + 3);
    TautObj* obj = (TautObj*)(uintptr_t)p;
    obj->len = n;
    obj->cap = words;
    uint8_t* dst = (uint8_t*)(obj->fields + 3);
    if (init_ptr) {
        for (int64_t i = 0; i < n; i++) tn_fs_copy(dst + (size_t)(i * stride), init_ptr, (size_t)stride);
    }
    return p;
}
int64_t taut_flat_pod_list_push(int64_t ptr, int64_t eb, const void* val_ptr) {
    int64_t stride = eb <= 0 ? 8 : eb;
    if (ptr == 0) return taut_flat_pod_list_filled(1, stride, val_ptr);
    TautObj* obj = (TautObj*)(uintptr_t)ptr;
    if (obj->tag != 21 && obj->len == 0) {
        taut_rc_dec(ptr);
        return taut_flat_pod_list_filled(1, stride, val_ptr);
    }
    int64_t old_len = obj->len;
    int64_t cap_elems = (obj->cap * 8) / stride;
    int shared = obj->rc > 1;
    if (!shared && old_len < cap_elems) {
        if (val_ptr) tn_fs_copy((uint8_t*)(obj->fields + 3) + (size_t)(old_len * stride), val_ptr, (size_t)stride);
        obj->len = old_len + 1;
        return ptr;
    }
    int64_t new_elems = (old_len >= cap_elems) ? (cap_elems * 2) : (old_len + 4);
    if (new_elems < old_len + 1) new_elems = old_len + 1;
    if (new_elems < 4) new_elems = 4;
    int64_t new_words = (new_elems * stride + 7) / 8;
    int64_t fp = taut_rc_alloc(21, new_words + 3);
    TautObj* fresh = (TautObj*)(uintptr_t)fp;
    fresh->len = old_len + 1;
    fresh->cap = new_words;
    if (old_len > 0) tn_fs_copy(fresh->fields + 3, obj->fields + 3, (size_t)(old_len * stride));
    if (val_ptr) tn_fs_copy((uint8_t*)(fresh->fields + 3) + (size_t)(old_len * stride), val_ptr, (size_t)stride);
    taut_rc_dec(ptr);
    return fp;
}
int64_t taut_cstruct_alloc(int64_t bytes) {
    int64_t words = (bytes + 7) / 8;
    return taut_rc_alloc(16, words);
}
int64_t taut_cstruct_data_ptr(int64_t ptr) {
    return ptr ? (int64_t)(uintptr_t)((TautObj*)(uintptr_t)ptr)->fields : 0;
}
