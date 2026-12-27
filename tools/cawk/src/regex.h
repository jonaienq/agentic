#pragma once

#include "common.h"
#include "simd.h"

// Compiled AWK ERE regex with SIMD literal fast path + lazy dlopen PCRE2 JIT (+ POSIX fallback).

typedef struct cawk_regex cawk_regex_t;

cawk_regex_t *cawk_regex_compile(const char *pat, size_t len, char *err_buf, size_t err_cap);
void cawk_regex_destroy(cawk_regex_t *re);

// Test whether `re` matches anywhere in [str, str+len).
bool cawk_regex_test(const cawk_regex_t *re, const char *str, size_t len);

// Find first match in [str, str+len) starting at byte offset `from`.
// Writes 0-based [*out_start, *out_end) and returns true on match.
bool cawk_regex_find(const cawk_regex_t *re, const char *str, size_t len, size_t from,
                     size_t *out_start, size_t *out_end);

// Same as cawk_regex_find, with explicit control over whether '^' may match at offset `from`.
bool cawk_regex_find_opts(const cawk_regex_t *re, const char *str, size_t len, size_t from,
                          bool notbol, size_t *out_start, size_t *out_end);

// Inspect whether a compiled regex is a pure non-empty literal (for whole-buffer SIMD scan).
bool cawk_regex_is_literal(const cawk_regex_t *re, const cawk_lit_finder_t **out_lit);

// Perform sub() (global=false) or gsub() (global=true) into `dst` (which is reset first).
// Handles AWK replacement rules (& = matched text, \& = literal &, \\ = literal \ in posix mode).
// Returns number of substitutions performed.
uint64_t cawk_regex_sub(const cawk_regex_t *re, const char *src, size_t src_len,
                        const char *repl, size_t repl_len, bool global, bool posix_mode,
                        cawk_buf_t *dst);

// Same as cawk_regex_sub, enforcing an upper bound on `dst->len` (0 = unlimited).
// Sets `*out_limit_hit = true` if output expansion exceeds `max_out_bytes` or OOM occurs.
uint64_t cawk_regex_sub_checked(const cawk_regex_t *re, const char *src, size_t src_len,
                                const char *repl, size_t repl_len, bool global, bool posix_mode,
                                cawk_buf_t *dst, size_t max_out_bytes, bool *out_limit_hit);

// Per-VM LRU regex cache for dynamic regex strings (e.g., $0 ~ pat, split(s, a, sep), sub(re, ...))
typedef struct cawk_regex_cache cawk_regex_cache_t;
cawk_regex_cache_t *cawk_regex_cache_new(void);
void cawk_regex_cache_destroy(cawk_regex_cache_t *cache);
const cawk_regex_t *cawk_regex_cache_get(cawk_regex_cache_t *cache, const char *pat, size_t len,
                                         char *err_buf, size_t err_cap);
