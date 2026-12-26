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

// Callback for cjq_simd_filter_array_objs: receives exact [elem_s, elem_e) slice of a candidate object.
typedef bool (*cjq_arr_obj_cb)(const char *elem_s, const char *elem_e, void *udata);

// Ultra-fast 64-byte SIMD pre-filtering scanner over a JSON array of objects `[ {...}, ... ]`.
// Invokes `cb` ONLY for elements that contain `needle[0..nlen)` or a JSON string escape '\\'.
// Returns true on complete array (setting *out_end past ']'), false if non-object/malformed/cb aborted.
bool cjq_simd_filter_array_objs(const char *p, const char *end, const char *needle, size_t nlen,
                                cjq_arr_obj_cb cb, void *udata, const char **out_end);

// Fast exact substring search (for jq contains/index/split)
const char *cjq_simd_find_exact(const char *hay, size_t hlen, const char *needle, size_t nlen);
