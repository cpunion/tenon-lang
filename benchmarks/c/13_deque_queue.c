// Benchmark 13 (C): 1,000,000-op Double-Ended Ring-Buffer Deque
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct {
    int64_t* buf;
    size_t cap;
    size_t head;
    size_t count;
} Deque;

static void dq_grow(Deque* d) {
    size_t ncap = d->cap == 0 ? 8 : d->cap * 2;
    int64_t* nb = (int64_t*)malloc(ncap * sizeof(int64_t));
    if (d->count > 0) {
        size_t mask = d->cap - 1;
        for (size_t i = 0; i < d->count; i++) {
            nb[i] = d->buf[(d->head + i) & mask];
        }
    }
    free(d->buf);
    d->buf = nb;
    d->cap = ncap;
    d->head = 0;
}

static inline void dq_push_back(Deque* d, int64_t v) {
    if (d->count >= d->cap) dq_grow(d);
    size_t mask = d->cap - 1;
    d->buf[(d->head + d->count) & mask] = v;
    d->count++;
}

static inline void dq_push_front(Deque* d, int64_t v) {
    if (d->count >= d->cap) dq_grow(d);
    size_t mask = d->cap - 1;
    d->head = (d->head - 1) & mask;
    d->buf[d->head] = v;
    d->count++;
}

static inline int64_t dq_pop_front(Deque* d) {
    if (d->count == 0) return 0;
    size_t mask = d->cap - 1;
    int64_t v = d->buf[d->head];
    d->count--;
    d->head = d->count == 0 ? 0 : ((d->head + 1) & mask);
    return v;
}

static inline int64_t dq_pop_back(Deque* d) {
    if (d->count == 0) return 0;
    size_t mask = d->cap - 1;
    size_t idx = (d->head + d->count - 1) & mask;
    int64_t v = d->buf[idx];
    d->count--;
    if (d->count == 0) d->head = 0;
    return v;
}

int main(void) {
    Deque dq = {NULL, 0, 0, 0};
    for (int64_t i = 0; i < 4096; i++) {
        if ((i & 1) == 0) dq_push_back(&dq, i * 3 + 1);
        else dq_push_front(&dq, i * 5 + 2);
    }
    int64_t checksum = 0;
    for (int64_t step = 0; step < 1000000; step++) {
        if ((step & 1) == 0) {
            dq_push_back(&dq, step * 7 + 11);
            checksum += dq_pop_front(&dq);
        } else {
            dq_push_front(&dq, step * 13 + 17);
            checksum += dq_pop_back(&dq);
        }
        if ((step & 15) == 0) {
            size_t mask = dq.cap - 1;
            checksum += dq.buf[dq.head] + dq.buf[(dq.head + dq.count - 1) & mask];
        }
    }
    int64_t k = 0;
    while (dq.count > 0) {
        if ((k & 1) == 0) checksum += dq_pop_front(&dq);
        else checksum += dq_pop_back(&dq);
        k++;
    }
    printf("%lld\n", (long long)checksum);
    free(dq.buf);
    return 0;
}
