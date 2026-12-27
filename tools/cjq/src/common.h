#pragma once

#include <stdalign.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdckdint.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__APPLE__) && defined(__aarch64__)
#define CJQ_CACHE_LINE 128
#define CJQ_PAGE_SIZE 16384
#else
#define CJQ_CACHE_LINE 64
#define CJQ_PAGE_SIZE 4096
#endif

#define CJQ_LIKELY(x) __builtin_expect(!!(x), 1)
#define CJQ_UNLIKELY(x) __builtin_expect(!!(x), 0)
#define CJQ_INLINE static inline __attribute__((always_inline))
#define CJQ_NOINLINE __attribute__((noinline))
#define CJQ_COLD __attribute__((cold, noinline))

#if defined(__has_feature)
#define CJQ_HAS_ASAN_FEAT __has_feature(address_sanitizer)
#define CJQ_HAS_TSAN_FEAT __has_feature(thread_sanitizer)
#define CJQ_HAS_UBSAN_FEAT __has_feature(undefined_behavior_sanitizer)
#define CJQ_HAS_MSAN_FEAT __has_feature(memory_sanitizer)
#else
#define CJQ_HAS_ASAN_FEAT 0
#define CJQ_HAS_TSAN_FEAT 0
#define CJQ_HAS_UBSAN_FEAT 0
#define CJQ_HAS_MSAN_FEAT 0
#endif

#if defined(NDEBUG) && !defined(CJQ_PGO_GENERATE) && !defined(__SANITIZE_ADDRESS__) &&             \
    !defined(__SANITIZE_THREAD__) && !defined(__SANITIZE_UNDEFINED__) && !CJQ_HAS_ASAN_FEAT &&     \
    !CJQ_HAS_TSAN_FEAT && !CJQ_HAS_UBSAN_FEAT && !CJQ_HAS_MSAN_FEAT
#define CJQ_FAST_EXIT_ALLOWED 1
#else
#define CJQ_FAST_EXIT_ALLOWED 0
#endif

#ifndef CJQ_VERSION
#define CJQ_VERSION "0.1.2"
#endif

// Per-process CSPRNG hash seed (initialized once before main() in val.c; 0-overhead relaxed load)
extern _Atomic uint64_t g_cjq_hash_seed;

// Fast 64-bit word-at-a-time hash (SplitMix64/Murmur3 avalanche, strict-aliasing safe)
CJQ_INLINE uint64_t cjq_hash_bytes(const char *data, size_t len) {
    const unsigned char *p = (const unsigned char *)data;
    uint64_t seed = atomic_load_explicit(&g_cjq_hash_seed, memory_order_relaxed);
    uint64_t h = seed ^ ((uint64_t)len * 0xbf58476d1ce4e5b9ULL);
    while (len >= 8) {
        uint64_t w;
        memcpy(&w, p, 8);
        h ^= w;
        h *= 0x94d049bb133111ebULL;
        h ^= h >> 31;
        p += 8;
        len -= 8;
    }
    if (len >= 4) {
        uint32_t w;
        memcpy(&w, p, 4);
        h ^= (uint64_t)w;
        h *= 0xbf58476d1ce4e5b9ULL;
        p += 4;
        len -= 4;
    }
    if (len >= 2) {
        uint16_t w;
        memcpy(&w, p, 2);
        h ^= (uint64_t)w;
        h *= 0x94d049bb133111ebULL;
        p += 2;
        len -= 2;
    }
    if (len == 1) {
        h ^= (uint64_t)p[0];
        h *= 0xbf58476d1ce4e5b9ULL;
    }
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    return h;
}

// Reusable bump arena (O(1) reset between streaming NDJSON records!)
typedef struct cjq_arena_block {
    struct cjq_arena_block *prev;
    size_t cap;
    size_t used;
    alignas(16) unsigned char data[];
} cjq_arena_block_t;

typedef struct {
    cjq_arena_block_t *head;
    cjq_arena_block_t *first; // kept across cjq_arena_reset() to avoid malloc churn!
    size_t default_block_size;
} cjq_arena_t;

static inline void cjq_arena_init(cjq_arena_t *a, size_t block_size) {
    a->head = nullptr;
    a->first = nullptr;
    a->default_block_size = block_size < 4096 ? 4096 : block_size;
}

static inline void cjq_arena_reset(cjq_arena_t *a) {
    if (CJQ_LIKELY(a->head == a->first)) {
        if (a->first != nullptr) {
            a->first->used = 0;
        }
        return;
    }
    cjq_arena_block_t *b = a->head;
    while (b != nullptr && b != a->first) {
        cjq_arena_block_t *prev = b->prev;
        free(b);
        b = prev;
    }
    if (a->first != nullptr) {
        a->first->used = 0;
        a->first->prev = nullptr;
    }
    a->head = a->first;
}

static inline void cjq_arena_destroy(cjq_arena_t *a) {
    cjq_arena_block_t *b = a->head;
    while (b != nullptr) {
        cjq_arena_block_t *prev = b->prev;
        free(b);
        b = prev;
    }
    a->head = nullptr;
    a->first = nullptr;
}

[[nodiscard]] static inline void *cjq_arena_alloc_aligned(cjq_arena_t *a, size_t size,
                                                          size_t align) {
    if (align < 8) {
        align = 8;
    }
    cjq_arena_block_t *b = a->head;
    size_t aligned_used = 0;
    bool fits = false;
    if (b != nullptr) {
        if (!ckd_add(&aligned_used, b->used, align - 1)) {
            aligned_used &= ~(align - 1);
            if (aligned_used <= b->cap && size <= b->cap - aligned_used) {
                fits = true;
            }
        }
    }
    if (!fits) {
        size_t need = 0;
        if (CJQ_UNLIKELY(ckd_add(&need, size, align))) {
            return nullptr;
        }
        size_t cap = a->default_block_size;
        if (b != nullptr) {
            constexpr size_t CJQ_ARENA_MAX_GROW = 4ULL * 1024ULL * 1024ULL;
            size_t grown = b->cap <= (CJQ_ARENA_MAX_GROW / 2) ? (b->cap * 2) : CJQ_ARENA_MAX_GROW;
            if (grown > cap) {
                cap = grown;
            }
        }
        if (need > cap) {
            size_t rounded = 0;
            if (CJQ_UNLIKELY(ckd_add(&rounded, need, CJQ_PAGE_SIZE - 1))) {
                return nullptr;
            }
            cap = rounded & ~(size_t)(CJQ_PAGE_SIZE - 1);
        }
        size_t alloc_bytes = 0;
        if (CJQ_UNLIKELY(ckd_add(&alloc_bytes, sizeof(cjq_arena_block_t), cap))) {
            return nullptr;
        }
        cjq_arena_block_t *nb = (cjq_arena_block_t *)malloc(alloc_bytes);
        if (CJQ_UNLIKELY(nb == nullptr)) {
            return nullptr;
        }
        nb->prev = b;
        nb->cap = cap;
        nb->used = 0;
        if (a->first == nullptr && cap <= a->default_block_size * 4) {
            a->first = nb;
        }
        a->head = nb;
        b = nb;
        aligned_used = 0;
    }
    void *ptr = b->data + aligned_used;
    b->used = aligned_used + size;
    return ptr;
}

[[nodiscard]] static inline void *cjq_arena_alloc(cjq_arena_t *a, size_t size) {
    return cjq_arena_alloc_aligned(a, size, 8);
}

[[nodiscard]] static inline char *cjq_arena_strndup(cjq_arena_t *a, const char *s, size_t len) {
    char *dst = (char *)cjq_arena_alloc_aligned(a, len + 1, 1);
    if (CJQ_UNLIKELY(dst == nullptr)) {
        return nullptr;
    }
    if (len > 0) {
        memcpy(dst, s, len);
    }
    dst[len] = '\0';
    return dst;
}

// Growable output/staging byte buffer
typedef struct {
    char *data;
    size_t len;
    size_t cap;
} cjq_buf_t;

static inline void cjq_buf_init(cjq_buf_t *b) {
    b->data = nullptr;
    b->len = 0;
    b->cap = 0;
}

static inline void cjq_buf_destroy(cjq_buf_t *b) {
    free(b->data);
    b->data = nullptr;
    b->len = 0;
    b->cap = 0;
}

bool cjq_buf_reserve(cjq_buf_t *b, size_t extra);
bool cjq_buf_append(cjq_buf_t *b, const char *s, size_t n);
bool cjq_buf_append_ch(cjq_buf_t *b, char c);
bool cjq_buf_append_i64(cjq_buf_t *b, int64_t v);
bool cjq_buf_append_double(cjq_buf_t *b, double v);
bool cjq_buf_append_json_str(cjq_buf_t *b, const char *s, size_t n);

CJQ_INLINE bool cjq_buf_ensure_inline(cjq_buf_t *b, size_t extra) {
    if (CJQ_LIKELY(extra <= b->cap - b->len)) {
        return true;
    }
    return cjq_buf_reserve(b, extra);
}
