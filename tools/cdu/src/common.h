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
#define CDU_CACHE_LINE 128
#define CDU_PAGE_SIZE 16384
#else
#define CDU_CACHE_LINE 64
#define CDU_PAGE_SIZE 4096
#endif

#define CDU_LIKELY(x) __builtin_expect(!!(x), 1)
#define CDU_UNLIKELY(x) __builtin_expect(!!(x), 0)
#define CDU_INLINE static inline __attribute__((always_inline))
#define CDU_COLD __attribute__((cold, noinline))

#if defined(__has_feature)
#define CDU_HAS_ASAN_FEAT __has_feature(address_sanitizer)
#define CDU_HAS_TSAN_FEAT __has_feature(thread_sanitizer)
#define CDU_HAS_UBSAN_FEAT __has_feature(undefined_behavior_sanitizer)
#define CDU_HAS_MSAN_FEAT __has_feature(memory_sanitizer)
#else
#define CDU_HAS_ASAN_FEAT 0
#define CDU_HAS_TSAN_FEAT 0
#define CDU_HAS_UBSAN_FEAT 0
#define CDU_HAS_MSAN_FEAT 0
#endif

#if defined(NDEBUG) && !defined(CDU_PGO_GENERATE) && !defined(__SANITIZE_ADDRESS__) &&              \
    !defined(__SANITIZE_THREAD__) && !defined(__SANITIZE_UNDEFINED__) && !CDU_HAS_ASAN_FEAT &&     \
    !CDU_HAS_TSAN_FEAT && !CDU_HAS_UBSAN_FEAT && !CDU_HAS_MSAN_FEAT
#define CDU_FAST_EXIT_ALLOWED 1
#else
#define CDU_FAST_EXIT_ALLOWED 0
#endif

#ifndef CDU_VERSION
#define CDU_VERSION "0.1.0"
#endif

// Mix 64-bit hash for (dev, ino) keys
CDU_INLINE uint64_t cdu_hash_dev_ino(uint64_t dev, uint64_t ino) {
    uint64_t h = ino ^ (dev * 0x9e3779b97f4a7c15ULL);
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27;
    h *= 0x94d049bb133111ebULL;
    h ^= h >> 31;
    return h;
}

CDU_INLINE uint64_t cdu_hash_bytes(const char *data, size_t len) {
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

typedef struct {
    char *data;
    size_t len;
    size_t cap;
} cdu_buf_t;

static inline void cdu_buf_init(cdu_buf_t *b) {
    b->data = nullptr;
    b->len = 0;
    b->cap = 0;
}

static inline void cdu_buf_destroy(cdu_buf_t *b) {
    free(b->data);
    b->data = nullptr;
    b->len = 0;
    b->cap = 0;
}

bool cdu_buf_reserve(cdu_buf_t *b, size_t extra);
bool cdu_buf_append(cdu_buf_t *b, const char *s, size_t n);
bool cdu_buf_append_ch(cdu_buf_t *b, char c);
bool cdu_buf_append_str(cdu_buf_t *b, const char *s);
bool cdu_buf_append_u64(cdu_buf_t *b, uint64_t v);
bool cdu_buf_append_i64(cdu_buf_t *b, int64_t v);

// Iterative ReDoS-safe glob matcher (supports *, ?, [abc], [!a-z])
bool cdu_glob_match(const char *pat, size_t plen, const char *str, size_t slen);

// Parse human size string (e.g. "10M", "1.5G", "4096", "1KB", "1KiB", "-10M")
bool cdu_parse_size(const char *s, bool allow_negative, int64_t *out_bytes);
bool cdu_parse_block_size(const char *s, uint64_t *out_block_size, bool *out_si_suffix,
                          char *out_suffix_char);
