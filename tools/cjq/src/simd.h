#pragma once

#include "common.h"

// Multi-arch SIMD primitives for JSON structural scanning & string processing
// (ARM64 NEON + SVE2 runtime dispatch, x86-64 AVX-512BW / AVX2 / SSE2 runtime dispatch,
// RISC-V RVV 1.0, scalar fallback).

// Advance p past ASCII JSON whitespace (' ', '\t', '\r', '\n').
const char *cjq_simd_skip_ws(const char *p, const char *end);

// Scan inside a JSON string starting at p for the first byte that is '"', '\\', or < 0x20.
// Returns pointer to that byte, or end if none found.
const char *cjq_simd_scan_str(const char *p, const char *end);

// Scan inside a string starting at p for the first byte that requires JSON escaping or terminates
// a JSON string: '"', '\\', < 0x20, or 0x7F (DEL).
// Returns pointer to that byte, or end if none found.
const char *cjq_simd_scan_str_esc(const char *p, const char *end);

// Fast forward byte search
const char *cjq_simd_memchr(const char *buf, uint8_t needle, size_t len);
const char *cjq_simd_memrchr(const char *buf, uint8_t needle, size_t len);

// Fast SIMD skip over a complete JSON value starting at p (after whitespace).
// Does NOT allocate any DOM nodes or unescape strings — ideal for on-demand field extraction!
// Returns pointer just past the skipped value, or nullptr on malformed JSON.
const char *cjq_simd_skip_value(const char *p, const char *end);

// Ultra-fast SIMD JSON array element counter starting at p (must point to '[').
// Uses 64-byte NEON/AVX2 bitmask + carryless prefix-XOR scanning to count elements at depth 1
// while validating bracket balance and string boundaries.
// Returns true on success (setting *out_count and *out_end past ']'), false on malformed/deep JSON.
bool cjq_simd_count_array(const char *p, const char *end, int64_t *out_count, const char **out_end);

// Single-pass 64-byte SIMD array element extractor supporting both non-negative (`>= 0`) and
// negative (`-16 .. -1`) indices simultaneously (e.g. `.items[0], .items[-1]`).
typedef struct {
    int64_t idx; // >= 0 or -16..-1
    const char *elem_s;
    const char *elem_e;
    bool found;
} cjq_arr_idx_req_t;

bool cjq_simd_find_arr_indices(const char *p, const char *end, cjq_arr_idx_req_t *reqs,
                               uint32_t req_count, const char **out_arr_end);

// Callback for cjq_simd_filter_array_objs: receives exact [elem_s, elem_e) slice of a candidate object.
typedef bool (*cjq_arr_obj_cb)(const char *elem_s, const char *elem_e, void *udata);

// Ultra-fast 64-byte SIMD pre-filtering scanner over a JSON array of objects `[ {...}, ... ]`.
// Invokes `cb` ONLY for elements that contain `needle[0..nlen)` or a JSON string escape '\\'.
// Returns true on complete array (setting *out_end past ']'), false if non-object/malformed/cb aborted.
bool cjq_simd_filter_array_objs(const char *p, const char *end, const char *needle, size_t nlen,
                                cjq_arr_obj_cb cb, void *udata, const char **out_end);

// Fast exact substring search (for jq contains/index/split)
const char *cjq_simd_find_exact(const char *hay, size_t hlen, const char *needle, size_t nlen);

// Stage-1 64-byte SIMD JSON structural bitmask indexer (chunked, L1/L2-cache resident).
// Token encoding in uint16_t:
//   bits  0..14: byte offset relative to chunk base (0 .. 32767)
//   bit  15:     CJQ_S1_TOK_STR_SPECIAL (set on closing '"' if string contained '\\' or ctrl < 0x20)
static constexpr uint16_t CJQ_S1_TOK_OFF_MASK = 0x7FFFu;
static constexpr uint16_t CJQ_S1_TOK_STR_SPECIAL = 0x8000u;

typedef struct {
    uint64_t prev_in_str;   // ~0ULL if previous chunk ended inside a string, else 0
    uint64_t prev_esc;      // 1 if previous chunk ended with an odd backslash run, else 0
    uint64_t prev_delim;    // 1 if previous chunk ended on ws/op/closing-quote (init 1)
    bool cur_str_special;   // true if an open string spanning chunks saw '\\' or ctrl < 0x20
} cjq_s1_state_t;

// Index `len` bytes (must be <= 32768) starting at `buf` into `out_toks`.
// Caller MUST provide `out_toks` with capacity >= len + 64 elements.
// Updates *st across consecutive chunks and returns the number of emitted tokens.
uint32_t cjq_simd_index_chunk(const char *buf, size_t len, uint16_t *out_toks, cjq_s1_state_t *st);
