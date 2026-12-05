/* Standalone ASan/UBSan test harness for Taut's unified C11 Perceus core + AOT runtime.
 * Compiled in 3 modes:
 *   1. Single-threaded AOT
 *   2. Multi-threaded AOT (-DTAUT_THREAD_SAFE -lpthread)
 *   3. Multi-threaded JIT (-DTAUT_JIT_RUNTIME -DTAUT_THREAD_SAFE -lpthread)
 */
#include "../../../taut-rt/c/taut_perceus_core.c"
#ifdef TAUT_JIT_RUNTIME
/* Stub JIT callbacks for standalone C ASan/UBSan verification */
int64_t taut_jit_lookup_drop(int64_t tag, int64_t* out_is_inout) {
    (void)tag;
    if (out_is_inout) *out_is_inout = 0;
    return 0;
}
void taut_jit_drop_mutex(int64_t raw) { (void)raw; }
void taut_jit_drop_channel(int64_t raw, int64_t is_rc) { (void)raw; (void)is_rc; }
int64_t taut_rt_has_host_error(void) { return 0; }
#endif
#include "taut_aot_core.c"
#include "taut_systems_core.c"

#include <assert.h>

static void test_text_and_concat(void) {
    int64_t a = taut_text_new((int64_t)(uintptr_t)"hello ", 6);
    int64_t b = taut_text_new((int64_t)(uintptr_t)"world", 5);
    int64_t c = taut_str_concat(a, b);
    assert(taut_text_byte_len(c) == 11);
    assert(memcmp(taut_text_data_ptr(c), "hello world", 11) == 0);
    int64_t expected = taut_text_new((int64_t)(uintptr_t)"hello world", 11);
    assert(taut_text_eq(c, expected) == 1);
    taut_rc_dec(expected);
    taut_rc_dec(c);
    taut_rc_dec(b);
    taut_rc_dec(a);
}

static void test_list_cow_and_reuse(void) {
    int64_t lst = taut_rc_alloc(4, 0);
    taut_rc_set_rc_mask(lst, (int64_t)UINT64_MAX);
    for (int i = 0; i < 32; i++) {
        char buf[16];
        int n = snprintf(buf, sizeof(buf), "item-%d", i);
        int64_t s = taut_text_new((int64_t)(uintptr_t)buf, (int64_t)n);
        lst = taut_list_push(lst, s);
    }
    assert(taut_rc_get_len(lst) == 32);

    /* Share list -> push must COW without mutating original */
    taut_rc_inc(lst);
    int64_t extra = taut_text_new((int64_t)(uintptr_t)"cow-extra", 9);
    int64_t lst2 = taut_list_push(lst, extra);
    assert(lst2 != lst);
    assert(taut_rc_get_len(lst) == 32);
    assert(taut_rc_get_len(lst2) == 33);

    taut_rc_dec(lst);
    taut_rc_dec(lst2);
}

static void test_bytes_and_cstruct(void) {
    int64_t b = taut_bytes_filled(64, 0xAB);
    assert(taut_rc_get_len(b) == 64);
    int64_t cs = taut_cstruct_alloc(32);
    assert(taut_cstruct_data_ptr(cs) != 0);
    int64_t raw = taut_raw_alloc(48);
    taut_raw_memset(raw, 0x5A, 48);
    assert(taut_raw_memcmp(raw, raw, 48) == 0);
    taut_raw_free(raw, 48);
    taut_rc_dec(cs);
    taut_rc_dec(b);
}

static void test_overflow_rc_70_fields(void) {
    /* 70-field record: RC fields at slots 0, 63, 64, 69 (spans word 0 and word 1). */
    static const uint64_t bitmap[2] = {
        (1ULL << 0) | (1ULL << 63),
        (1ULL << (64 - 64)) | (1ULL << (69 - 64))
    };
    int64_t rec = taut_rc_alloc_overflow(100, 70, (int64_t)(uintptr_t)bitmap);
    assert(taut_rc_get_len(rec) == 70);

    int64_t s0 = taut_text_new((int64_t)(uintptr_t)"slot-0", 6);
    int64_t s63 = taut_text_new((int64_t)(uintptr_t)"slot-63", 7);
    int64_t s64 = taut_text_new((int64_t)(uintptr_t)"slot-64", 7);
    int64_t s69 = taut_text_new((int64_t)(uintptr_t)"slot-69", 7);

    taut_rc_set_field(rec, 0, s0);
    taut_rc_set_field(rec, 1, 123456);
    taut_rc_set_field(rec, 63, s63);
    taut_rc_set_field(rec, 64, s64);
    taut_rc_set_field(rec, 69, s69);

    /* Replace slot 64 and slot 69: old RC values must be dec'd cleanly */
    int64_t s64_new = taut_text_new((int64_t)(uintptr_t)"slot-64-v2", 10);
    taut_rc_set_field(rec, 64, s64_new);
    assert(taut_rc_get_field(rec, 64) == s64_new);

    /* Mark shared (MT) + inc + ensure_unique -> COW clones overflow bitmap & incs all 4 RC slots */
#ifdef TAUT_THREAD_SAFE
    taut_rc_mark_shared(rec);
#endif
    taut_rc_inc(rec);
    int64_t rec2 = taut_rc_ensure_unique(rec);
    assert(rec2 != rec);
    assert(taut_rc_get_field(rec2, 69) == s69);

    int64_t s69_new = taut_text_new((int64_t)(uintptr_t)"slot-69-v2", 10);
    taut_rc_set_field(rec2, 69, s69_new);
    assert(taut_rc_get_field(rec, 69) == s69);
    assert(taut_rc_get_field(rec2, 69) == s69_new);

    taut_rc_dec(rec2);
    taut_rc_dec(rec);
}

#ifdef TAUT_THREAD_SAFE
typedef struct {
    int64_t shared_rec;
} WorkerArg;

static void* mt_worker(void* p) {
    WorkerArg* a = (WorkerArg*)p;
    int64_t r = a->shared_rec;
    for (int i = 0; i < 64; i++) {
        taut_rc_inc(r);
        int64_t uniq = taut_rc_ensure_unique(r);
        int64_t txt = taut_text_new((int64_t)(uintptr_t)"mt-slot-69", 10);
        taut_rc_set_field(uniq, 69, txt);
        taut_rc_dec(uniq);
    }
    taut_rc_dec(r);
    return NULL;
}

static void test_mt_overflow_rc(void) {
    static const uint64_t bitmap[2] = {
        (1ULL << 0),
        (1ULL << (69 - 64))
    };
    int64_t rec = taut_rc_alloc_overflow(101, 70, (int64_t)(uintptr_t)bitmap);
    taut_rc_set_field(rec, 0, taut_text_new((int64_t)(uintptr_t)"mt-0", 4));
    taut_rc_set_field(rec, 69, taut_text_new((int64_t)(uintptr_t)"mt-69", 5));
    taut_rc_mark_shared(rec);

    pthread_t th[4];
    WorkerArg args[4];
    for (int i = 0; i < 4; i++) {
        taut_rc_inc(rec);
        args[i].shared_rec = rec;
        assert(pthread_create(&th[i], NULL, mt_worker, &args[i]) == 0);
    }
    for (int i = 0; i < 4; i++) {
        assert(pthread_join(th[i], NULL) == 0);
    }
    taut_rc_dec(rec);
}
#endif

static void test_drop_reuse(void) {
    int64_t child1 = taut_text_new((int64_t)(uintptr_t)"alpha", 5);
    int64_t a = taut_rc_alloc(10001, 2);
    taut_rc_set_rc_mask(a, 1);
    taut_rc_set_field_raw(a, 0, child1);
    taut_rc_set_field_raw(a, 1, 42);
    // Unique object: MUST reuse the exact same allocation address with 0 fresh mallocs!
    int64_t reused = taut_rc_drop_reuse(a, 10002, 2, 0);
    assert(reused == a);
    assert(taut_rc_get_tag(reused) == 10002);
    taut_rc_set_field_raw(reused, 0, 7);
    taut_rc_set_field_raw(reused, 1, 9);
    // Shared object: MUST decrement shared handle and allocate fresh!
    taut_rc_inc(reused);
    int64_t fresh = taut_rc_drop_reuse(reused, 10003, 2, 0);
    assert(fresh != reused);
    taut_rc_dec(reused);
    taut_rc_dec(fresh);
}

int main(void) {
    test_drop_reuse();
    int64_t base_live = taut_rt_live_objects();
    assert(base_live == 0);

    test_text_and_concat();
    assert(taut_rt_live_objects() == 0);

    test_list_cow_and_reuse();
    assert(taut_rt_live_objects() == 0);

    test_bytes_and_cstruct();
    assert(taut_rt_live_objects() == 0);

    test_overflow_rc_70_fields();
    assert(taut_rt_live_objects() == 0);

#ifdef TAUT_THREAD_SAFE
    test_mt_overflow_rc();
    assert(taut_rt_live_objects() == 0);
#endif

    return 0;
}
