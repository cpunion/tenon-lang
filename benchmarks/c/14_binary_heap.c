// Benchmark 14 (C): 300,000-op Array-Backed Binary Min-Heap Priority Queue
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static uint64_t rng_state = 246813579ULL;
static inline int64_t rng_next(void) {
    rng_state += 0x9e3779b97f4a7c15ULL;
    uint64_t z = rng_state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return (int64_t)(z ^ (z >> 31));
}

typedef struct {
    int64_t* data;
    size_t len;
    size_t cap;
} MinHeap;

static inline void heap_push(MinHeap* h, int64_t item) {
    if (h->len == h->cap) {
        h->cap = h->cap ? h->cap * 2 : 16;
        h->data = (int64_t*)realloc(h->data, h->cap * sizeof(int64_t));
    }
    size_t hole = h->len++;
    while (hole > 0) {
        size_t parent = (hole - 1) / 2;
        if (item >= h->data[parent]) break;
        h->data[hole] = h->data[parent];
        hole = parent;
    }
    h->data[hole] = item;
}

static inline int64_t heap_pop(MinHeap* h) {
    if (h->len == 0) return 0;
    int64_t top = h->data[0];
    size_t last_idx = --h->len;
    if (last_idx == 0) return top;
    int64_t val = h->data[last_idx];
    size_t hole = 0;
    size_t half = last_idx / 2;
    while (hole < half) {
        size_t child = hole * 2 + 1;
        size_t right = child + 1;
        if (right < last_idx && h->data[right] < h->data[child]) child = right;
        if (val <= h->data[child]) break;
        h->data[hole] = h->data[child];
        hole = child;
    }
    h->data[hole] = val;
    return top;
}

int main(void) {
    MinHeap h = {NULL, 0, 0};
    for (int64_t i = 0; i < 100000; i++) {
        heap_push(&h, rng_next() & 0x3FFFFFFFLL);
    }
    int64_t checksum = 0;
    for (int64_t step = 0; step < 200000; step++) {
        int64_t v = heap_pop(&h);
        checksum += v * ((step & 7) + 1);
        heap_push(&h, rng_next() & 0x3FFFFFFFLL);
    }
    int64_t prev = -1;
    int64_t k = 0;
    while (h.len > 0) {
        int64_t v = heap_pop(&h);
        if (v < prev) return 2;
        prev = v;
        checksum += v * ((k & 3) + 1);
        k++;
    }
    printf("%lld\n", (long long)checksum);
    free(h.data);
    return 0;
}
