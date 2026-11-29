// Benchmark 12 (C): 200,000-element Int64 Introsort + 100,000 lower_bound binary searches
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static uint64_t rng_state = 987654321ULL;
static inline int64_t rng_next(void) {
    rng_state += 0x9e3779b97f4a7c15ULL;
    uint64_t z = rng_state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return (int64_t)(z ^ (z >> 31));
}

static void insertion_sort(int64_t* a, int64_t lo, int64_t hi) {
    for (int64_t i = lo + 1; i <= hi; i++) {
        int64_t key = a[i];
        int64_t j = i - 1;
        while (j >= lo && a[j] > key) {
            a[j + 1] = a[j];
            j--;
        }
        a[j + 1] = key;
    }
}

static void sift_down(int64_t* a, int64_t base, int64_t start, int64_t count) {
    int64_t root = start;
    int64_t val = a[base + root];
    int64_t half = count / 2;
    while (root < half) {
        int64_t child = root * 2 + 1;
        int64_t right = child + 1;
        if (right < count && a[base + right] > a[base + child]) child = right;
        if (val >= a[base + child]) break;
        a[base + root] = a[base + child];
        root = child;
    }
    a[base + root] = val;
}

static void heapsort_range(int64_t* a, int64_t lo, int64_t hi) {
    int64_t count = hi - lo + 1;
    if (count <= 1) return;
    for (int64_t s = (count - 2) / 2; s >= 0; s--) sift_down(a, lo, s, count);
    for (int64_t e = count - 1; e > 0; e--) {
        int64_t t = a[lo]; a[lo] = a[lo + e]; a[lo + e] = t;
        sift_down(a, lo, 0, e);
    }
}

static void introsort_i64(int64_t* a, int64_t n) {
    if (n <= 1) return;
    if (n <= 24) { insertion_sort(a, 0, n - 1); return; }
    int64_t stk_lo[64], stk_hi[64], stk_dp[64];
    int sp = 0;
    int64_t lo = 0, hi = n - 1, depth = 0;
    for (int64_t x = n; x > 1; x >>= 1) depth++;
    depth *= 2;
    for (;;) {
        while (hi - lo > 24) {
            if (depth <= 0) { heapsort_range(a, lo, hi); lo = hi; break; }
            depth--;
            int64_t mid = lo + ((hi - lo) >> 1);
            if (a[mid] < a[lo]) { int64_t t = a[lo]; a[lo] = a[mid]; a[mid] = t; }
            if (a[hi] < a[lo]) { int64_t t = a[lo]; a[lo] = a[hi]; a[hi] = t; }
            if (a[hi] < a[mid]) { int64_t t = a[mid]; a[mid] = a[hi]; a[hi] = t; }
            int64_t pivot = a[mid];
            int64_t i = lo, j = hi;
            for (;;) {
                while (a[i] < pivot) i++;
                while (a[j] > pivot) j--;
                if (i >= j) break;
                int64_t t = a[i]; a[i] = a[j]; a[j] = t;
                i++; j--;
            }
            if (j - lo < hi - (j + 1)) {
                if (j + 1 < hi) { stk_lo[sp] = j + 1; stk_hi[sp] = hi; stk_dp[sp] = depth; sp++; }
                hi = j;
            } else {
                if (lo < j) { stk_lo[sp] = lo; stk_hi[sp] = j; stk_dp[sp] = depth; sp++; }
                lo = j + 1;
            }
        }
        if (hi > lo) insertion_sort(a, lo, hi);
        if (sp == 0) break;
        sp--;
        lo = stk_lo[sp]; hi = stk_hi[sp]; depth = stk_dp[sp];
    }
}

static inline int64_t lower_bound_i64(const int64_t* a, int64_t n, int64_t target) {
    int64_t lo = 0, hi = n;
    while (lo < hi) {
        int64_t mid = lo + ((hi - lo) >> 1);
        if (a[mid] < target) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

int main(void) {
    const int64_t n = 200000;
    int64_t* xs = (int64_t*)malloc((size_t)n * sizeof(int64_t));
    for (int64_t i = 0; i < n; i++) {
        xs[i] = rng_next() & 0x3FFFFFFFLL;
    }
    introsort_i64(xs, n);
    int64_t checksum = xs[0] + xs[n / 2] + xs[n - 1];
    for (int64_t q = 0; q < 100000; q++) {
        int64_t target = (q & 1) == 0 ? xs[(q * 7) % n] : (rng_next() & 0x3FFFFFFFLL);
        checksum += lower_bound_i64(xs, n, target);
    }
    printf("%lld\n", (long long)checksum);
    free(xs);
    return 0;
}
