#pragma once

#include "common.h"

// Multi-arch SIMD primitives for AWK record/field splitting and literal matching
// (ARM64 NEON + SVE2 runtime dispatch, x86-64 AVX-512BW / AVX2 / SSE2 runtime dispatch,
// RISC-V RVV 1.0, scalar fallback).

const char *cawk_simd_memchr(const char *buf, uint8_t needle, size_t len);
const char *cawk_simd_memrchr(const char *buf, uint8_t needle, size_t len);

// Advance past runs of ASCII space (' ') and tab ('\t') (default FS == " " fast path)
const char *cawk_simd_skip_sp_tab(const char *p, const char *end);

// Advance to next ASCII space (' ') or tab ('\t') (default FS == " " fast path)
const char *cawk_simd_find_sp_tab(const char *p, const char *end);

// Count newlines in [buf, buf+len) (used for fast NR-only / END { print NR } scans!)
size_t cawk_simd_count_nl(const char *buf, size_t len);

// SIMD field locators for sentinel-terminated line buffers [p, end) (end[-1] == '\n').
// Locate 1-based field `k` (or both `k` and `m`) and return pointer to byte after '\n'.
const char *cawk_simd_ws_field_range(const char *p, const char *end, uint32_t k,
                                     const char **out_fs, const char **out_fe);
const char *cawk_simd_ws_fields_2(const char *p, const char *end, uint32_t k, uint32_t m,
                                  const char **out_ks, const char **out_ke,
                                  const char **out_ms, const char **out_me);
const char *cawk_simd_char_field_range(const char *p, const char *end, char sep, uint32_t k,
                                       const char **out_fs, const char **out_fe);
const char *cawk_simd_char_fields_2(const char *p, const char *end, char sep, uint32_t k,
                                    uint32_t m, const char **out_ks, const char **out_ke,
                                    const char **out_ms, const char **out_me);

// Whole-chunk SIMD word / single-char-FS field counters (for `{ w += NF }` fast path).
// `*io_prev_state` is 1 at start of file (preceded by delimiter/newline) and updated on return.
void cawk_simd_count_ws_words(const char *buf, size_t len, uint8_t *io_prev_delim,
                              uint64_t *out_words, uint64_t *out_lines);
void cawk_simd_count_char_nf(const char *buf, size_t len, char sep, uint8_t *io_prev_nl,
                             uint64_t *out_nf, uint64_t *out_lines);

// Rare-byte 2-byte pair SIMD literal finder (accelerates /literal/, index(), sub(), gsub()!)
typedef struct {
    const char *needle;
    size_t len;
    size_t off0;
    size_t off1;
    uint8_t b0;
    uint8_t b1;
} cawk_lit_finder_t;

void cawk_lit_finder_init(cawk_lit_finder_t *f, const char *needle, size_t len);
const char *cawk_simd_find_lit(const cawk_lit_finder_t *f, const char *hay, size_t len);
const char *cawk_simd_find_exact(const char *hay, size_t hlen, const char *needle, size_t nlen);
