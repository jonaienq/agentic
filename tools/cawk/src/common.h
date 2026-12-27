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
#define CAWK_CACHE_LINE 128
#define CAWK_PAGE_SIZE 16384
#else
#define CAWK_CACHE_LINE 64
#define CAWK_PAGE_SIZE 4096
#endif

#define CAWK_LIKELY(x) __builtin_expect(!!(x), 1)
#define CAWK_UNLIKELY(x) __builtin_expect(!!(x), 0)
#define CAWK_INLINE static inline __attribute__((always_inline))
#define CAWK_COLD __attribute__((cold, noinline))

#if defined(__has_feature)
#define CAWK_HAS_ASAN_FEAT __has_feature(address_sanitizer)
#define CAWK_HAS_TSAN_FEAT __has_feature(thread_sanitizer)
#define CAWK_HAS_UBSAN_FEAT __has_feature(undefined_behavior_sanitizer)
#define CAWK_HAS_MSAN_FEAT __has_feature(memory_sanitizer)
#else
#define CAWK_HAS_ASAN_FEAT 0
#define CAWK_HAS_TSAN_FEAT 0
#define CAWK_HAS_UBSAN_FEAT 0
#define CAWK_HAS_MSAN_FEAT 0
#endif

#if defined(NDEBUG) && !defined(CAWK_PGO_GENERATE) && !defined(__SANITIZE_ADDRESS__) &&            \
    !defined(__SANITIZE_THREAD__) && !defined(__SANITIZE_UNDEFINED__) && !CAWK_HAS_ASAN_FEAT &&    \
    !CAWK_HAS_TSAN_FEAT && !CAWK_HAS_UBSAN_FEAT && !CAWK_HAS_MSAN_FEAT
#define CAWK_FAST_EXIT_ALLOWED 1
#else
#define CAWK_FAST_EXIT_ALLOWED 0
#endif

#ifndef CAWK_VERSION
#define CAWK_VERSION "0.1.2"
#endif

// Safety bounds against exponential string/printf/field expansion DoS bombs
constexpr size_t CAWK_MAX_STRING_BYTES = 64u * 1024u * 1024u;
constexpr uint32_t CAWK_MAX_FIELDS = 1000000u;

CAWK_INLINE uint64_t cawk_hash_bytes(const char *data, size_t len) {
    uint64_t h = 0xcbf29ce484222325ULL;
    const unsigned char *p = (const unsigned char *)data;
    for (size_t i = 0; i < len; ++i) {
        h ^= p[i];
        h *= 0x100000001b3ULL;
    }
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    return h;
}

typedef struct cawk_arena_block {
    struct cawk_arena_block *prev;
    size_t cap;
    size_t used;
    alignas(16) unsigned char data[];
} cawk_arena_block_t;

typedef struct {
    cawk_arena_block_t *head;
    size_t default_block_size;
} cawk_arena_t;

static inline void cawk_arena_init(cawk_arena_t *a, size_t block_size) {
    a->head = nullptr;
    a->default_block_size = block_size < 4096 ? 4096 : block_size;
}

static inline void cawk_arena_destroy(cawk_arena_t *a) {
    cawk_arena_block_t *b = a->head;
    while (b != nullptr) {
        cawk_arena_block_t *prev = b->prev;
        free(b);
        b = prev;
    }
    a->head = nullptr;
}

[[nodiscard]] static inline void *cawk_arena_alloc_aligned(cawk_arena_t *a, size_t size,
                                                           size_t align) {
    if (align < 8) {
        align = 8;
    }
    cawk_arena_block_t *b = a->head;
    size_t aligned_used = 0;
    if (b != nullptr) {
        aligned_used = (b->used + (align - 1)) & ~(align - 1);
    }
    if (b == nullptr || aligned_used + size > b->cap) {
        size_t need = size + align;
        size_t cap = a->default_block_size;
        if (need > cap) {
            cap = (need + CAWK_PAGE_SIZE - 1) & ~(size_t)(CAWK_PAGE_SIZE - 1);
        }
        cawk_arena_block_t *nb = (cawk_arena_block_t *)malloc(sizeof(cawk_arena_block_t) + cap);
        if (CAWK_UNLIKELY(nb == nullptr)) {
            return nullptr;
        }
        nb->prev = b;
        nb->cap = cap;
        nb->used = 0;
        a->head = nb;
        b = nb;
        aligned_used = 0;
    }
    void *ptr = b->data + aligned_used;
    b->used = aligned_used + size;
    return ptr;
}

[[nodiscard]] static inline void *cawk_arena_alloc(cawk_arena_t *a, size_t size) {
    return cawk_arena_alloc_aligned(a, size, 8);
}

[[nodiscard]] static inline char *cawk_arena_strndup(cawk_arena_t *a, const char *s, size_t len) {
    char *dst = (char *)cawk_arena_alloc_aligned(a, len + 1, 1);
    if (CAWK_UNLIKELY(dst == nullptr)) {
        return nullptr;
    }
    if (len > 0) {
        memcpy(dst, s, len);
    }
    dst[len] = '\0';
    return dst;
}

typedef struct {
    char *data;
    size_t len;
    size_t cap;
} cawk_buf_t;

static inline void cawk_buf_init(cawk_buf_t *b) {
    b->data = nullptr;
    b->len = 0;
    b->cap = 0;
}

static inline void cawk_buf_destroy(cawk_buf_t *b) {
    free(b->data);
    b->data = nullptr;
    b->len = 0;
    b->cap = 0;
}

bool cawk_buf_reserve(cawk_buf_t *b, size_t extra);
bool cawk_buf_append(cawk_buf_t *b, const char *s, size_t n);
bool cawk_buf_append_ch(cawk_buf_t *b, char c);
bool cawk_buf_append_i64(cawk_buf_t *b, int64_t v);
