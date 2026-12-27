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
#define AG_CACHE_LINE 128
#define AG_PAGE_SIZE 16384
#else
#define AG_CACHE_LINE 64
#define AG_PAGE_SIZE 4096
#endif

#define AG_LIKELY(x) __builtin_expect(!!(x), 1)
#define AG_UNLIKELY(x) __builtin_expect(!!(x), 0)
#define AG_INLINE static inline __attribute__((always_inline))
#define AG_COLD __attribute__((cold, noinline))

#if defined(__has_feature)
#define AG_HAS_ASAN_FEAT __has_feature(address_sanitizer)
#define AG_HAS_TSAN_FEAT __has_feature(thread_sanitizer)
#define AG_HAS_UBSAN_FEAT __has_feature(undefined_behavior_sanitizer)
#else
#define AG_HAS_ASAN_FEAT 0
#define AG_HAS_TSAN_FEAT 0
#define AG_HAS_UBSAN_FEAT 0
#endif

#if defined(NDEBUG) && !defined(AGENTIC_PGO_GENERATE) && !defined(__SANITIZE_ADDRESS__) &&          \
    !defined(__SANITIZE_THREAD__) && !defined(__SANITIZE_UNDEFINED__) && !AG_HAS_ASAN_FEAT &&       \
    !AG_HAS_TSAN_FEAT && !AG_HAS_UBSAN_FEAT
#define AG_FAST_EXIT_ALLOWED 1
#else
#define AG_FAST_EXIT_ALLOWED 0
#endif

#ifndef AGENTIC_VERSION
#define AGENTIC_VERSION "0.1.0"
#endif

// FNV-1a 64-bit with avalanche finalizer
AG_INLINE uint64_t ag_hash_bytes(const char *data, size_t len) {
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

// Bump-pointer arena
typedef struct ag_arena_block {
    struct ag_arena_block *prev;
    size_t cap;
    size_t used;
    alignas(16) unsigned char data[];
} ag_arena_block_t;

typedef struct {
    ag_arena_block_t *head;
    size_t default_block_size;
} ag_arena_t;

void ag_arena_init(ag_arena_t *a, size_t block_size);
void ag_arena_destroy(ag_arena_t *a);
[[nodiscard]] void *ag_arena_alloc_aligned(ag_arena_t *a, size_t size, size_t align);
[[nodiscard]] void *ag_arena_alloc(ag_arena_t *a, size_t size);
[[nodiscard]] char *ag_arena_strndup(ag_arena_t *a, const char *s, size_t len);

// Growable byte buffer
typedef struct {
    char *data;
    size_t len;
    size_t cap;
} ag_buf_t;

static inline void ag_buf_init(ag_buf_t *b) {
    b->data = nullptr;
    b->len = 0;
    b->cap = 0;
}

static inline void ag_buf_destroy(ag_buf_t *b) {
    free(b->data);
    b->data = nullptr;
    b->len = 0;
    b->cap = 0;
}

bool ag_buf_reserve(ag_buf_t *b, size_t extra);
bool ag_buf_append(ag_buf_t *b, const char *s, size_t n);
bool ag_buf_append_ch(ag_buf_t *b, char c);
bool ag_buf_append_str(ag_buf_t *b, const char *s);
bool ag_buf_append_i64(ag_buf_t *b, int64_t v);
bool ag_buf_append_u64(ag_buf_t *b, uint64_t v);
bool ag_buf_append_json_str(ag_buf_t *b, const char *s, size_t len);

// Whole-file / stdin reader (returns heap NUL-terminated buffer)
bool ag_read_all_fd(int fd, ag_buf_t *out);
bool ag_read_file(const char *path, ag_buf_t *out);
bool ag_write_all_fd(int fd, const char *data, size_t len);

// Iterative ReDoS-safe glob matcher (*, ?, [abc], [!a-z], **/)
bool ag_glob_match(const char *pat, size_t plen, const char *str, size_t slen);

// SIMD-accelerated byte/literal search
const char *ag_simd_memchr(const char *buf, uint8_t needle, size_t len);
const char *ag_simd_find_lit(const char *hay, size_t hlen, const char *needle, size_t nlen);
size_t ag_simd_count_nl(const char *buf, size_t len);

// Linux: widen stdout pipe buffer to 1 MiB to cut backpressure blocking on heavy output
void ag_linux_widen_stdout_pipe(void);
