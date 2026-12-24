#include "cyq.h"

#include <math.h>
#include <stdlib.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__AVX2__) || defined(__SSE2__)
#include <immintrin.h>
#endif

// ============================================================================
// SIMD Line & Indentation Scanners (NEON / AVX2 / SSE2 / Portable Scalar)
// ============================================================================

AG_INLINE const char *fp_find_nl(const char *p, const char *end) {
    if (p >= end) return end;
    const char *nl = ag_simd_memchr(p, (uint8_t)'\n', (size_t)(end - p));
    return nl != nullptr ? nl : end;
}

// Fast-skip from current position (at or inside a skipped line) to the start of
// the next column-0 line whose first byte is NOT ' ', '\n', '\r', or '#'.
// Uses NEON / AVX2 / SSE2 to scan 16–32 bytes at a time for '\n'.
static const char *fp_skip_indented_col0(const char *p, const char *end) {
    if (p >= end) return end;
    // First advance to the end of the current line if not already right after '\n'
    p = fp_find_nl(p, end);
    if (p >= end) return end;
    p++; // move past '\n'
    if (p >= end) return end;
    {
        char c = *p;
        if (c != ' ' && c != '\n' && c != '\r' && c != '#') {
            return p;
        }
    }

#if defined(__aarch64__)
    const uint8x16_t v_nl = vdupq_n_u8((uint8_t)'\n');
    while (p + 16 <= end) {
        uint8x16_t v = vld1q_u8((const uint8_t *)p);
        uint8x16_t eq = vceqq_u8(v, v_nl);
        uint8x8_t narrowed = vshrn_n_u16(vreinterpretq_u16_u8(eq), 4);
        uint64_t mask = vget_lane_u64(vreinterpret_u64_u8(narrowed), 0) & 0x8888888888888888ULL;
        while (mask != 0) {
            unsigned idx = (unsigned)__builtin_ctzll(mask) >> 2;
            const char *cand = p + idx + 1;
            if (cand >= end) return end;
            char c = *cand;
            if (c != ' ' && c != '\n' && c != '\r' && c != '#') {
                return cand;
            }
            mask &= mask - 1;
        }
        p += 16;
    }
#elif defined(__AVX2__)
    const __m256i v_nl = _mm256_set1_epi8('\n');
    while (p + 32 <= end) {
        __m256i v = _mm256_loadu_si256((const __m256i *)p);
        uint32_t mask = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, v_nl));
        while (mask != 0) {
            unsigned idx = (unsigned)__builtin_ctz(mask);
            const char *cand = p + idx + 1;
            if (cand >= end) return end;
            char c = *cand;
            if (c != ' ' && c != '\n' && c != '\r' && c != '#') {
                return cand;
            }
            mask &= mask - 1;
        }
        p += 32;
    }
#elif defined(__SSE2__)
    const __m128i v_nl = _mm_set1_epi8('\n');
    while (p + 16 <= end) {
        __m128i v = _mm_loadu_si128((const __m128i *)p);
        uint32_t mask = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(v, v_nl));
        while (mask != 0) {
            unsigned idx = (unsigned)__builtin_ctz(mask);
            const char *cand = p + idx + 1;
            if (cand >= end) return end;
            char c = *cand;
            if (c != ' ' && c != '\n' && c != '\r' && c != '#') {
                return cand;
            }
            mask &= mask - 1;
        }
        p += 16;
    }
#endif

    while (p < end) {
        p = fp_find_nl(p, end);
        if (p >= end) return end;
        p++;
        if (p >= end) return end;
        char c = *p;
        if (c != ' ' && c != '\n' && c != '\r' && c != '#') {
            return p;
        }
    }
    return end;
}

AG_INLINE bool fp_is_ws_eol(const char *p, const char *end) {
    if (p >= end) return true;
    char c = *p;
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

AG_INLINE bool fp_at_marker_col0(const char *p, const char *end, const char m[3]) {
    return (p + 3 <= end) && p[0] == m[0] && p[1] == m[1] && p[2] == m[2] &&
           fp_is_ws_eol(p + 3, end);
}

// Find the next column-0 "---" or "..." marker starting strictly at or after `p`
// (caller ensures `p` is at start of a line).
static const char *fp_find_next_doc_marker(const char *p, const char *end) {
    if (p >= end) return end;
    if ((p[0] == '-' && fp_at_marker_col0(p, end, "---")) ||
        (p[0] == '.' && fp_at_marker_col0(p, end, "..."))) {
        return p;
    }

#if defined(__aarch64__)
    const uint8x16_t v_nl = vdupq_n_u8((uint8_t)'\n');
    while (p + 16 <= end) {
        uint8x16_t v = vld1q_u8((const uint8_t *)p);
        uint8x16_t eq = vceqq_u8(v, v_nl);
        uint8x8_t narrowed = vshrn_n_u16(vreinterpretq_u16_u8(eq), 4);
        uint64_t mask = vget_lane_u64(vreinterpret_u64_u8(narrowed), 0) & 0x8888888888888888ULL;
        while (mask != 0) {
            unsigned idx = (unsigned)__builtin_ctzll(mask) >> 2;
            const char *cand = p + idx + 1;
            if (cand + 3 <= end) {
                char c = *cand;
                if ((c == '-' && fp_at_marker_col0(cand, end, "---")) ||
                    (c == '.' && fp_at_marker_col0(cand, end, "..."))) {
                    return cand;
                }
            }
            mask &= mask - 1;
        }
        p += 16;
    }
#elif defined(__AVX2__)
    const __m256i v_nl = _mm256_set1_epi8('\n');
    while (p + 32 <= end) {
        __m256i v = _mm256_loadu_si256((const __m256i *)p);
        uint32_t mask = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, v_nl));
        while (mask != 0) {
            unsigned idx = (unsigned)__builtin_ctz(mask);
            const char *cand = p + idx + 1;
            if (cand + 3 <= end) {
                char c = *cand;
                if ((c == '-' && fp_at_marker_col0(cand, end, "---")) ||
                    (c == '.' && fp_at_marker_col0(cand, end, "..."))) {
                    return cand;
                }
            }
            mask &= mask - 1;
        }
        p += 32;
    }
#elif defined(__SSE2__)
    const __m128i v_nl = _mm_set1_epi8('\n');
    while (p + 16 <= end) {
        __m128i v = _mm_loadu_si128((const __m128i *)p);
        uint32_t mask = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(v, v_nl));
        while (mask != 0) {
            unsigned idx = (unsigned)__builtin_ctz(mask);
            const char *cand = p + idx + 1;
            if (cand + 3 <= end) {
                char c = *cand;
                if ((c == '-' && fp_at_marker_col0(cand, end, "---")) ||
                    (c == '.' && fp_at_marker_col0(cand, end, "..."))) {
                    return cand;
                }
            }
            mask &= mask - 1;
        }
        p += 16;
    }
#endif

    while (p < end) {
        p = fp_find_nl(p, end);
        if (p >= end) return end;
        p++;
        if (p + 3 <= end) {
            char c = *p;
            if ((c == '-' && fp_at_marker_col0(p, end, "---")) ||
                (c == '.' && fp_at_marker_col0(p, end, "..."))) {
                return p;
            }
        }
    }
    return end;
}

// ============================================================================
// Fast YAML Document Splitter (exact parity with cyq_parse_yaml doc rules)
// ============================================================================

typedef struct {
    const char *raw_start; // full slice for DOM fallback (may include "--- inline")
    const char *raw_end;
    const char *body_start; // start of block body (after "---\n")
    const char *body_end;
    bool has_inline_doc_start;
    bool is_explicit_empty;
} fp_yaml_doc_t;

static const char *fp_skip_blank_comment_lines(const char *p, const char *end) {
    while (p < end) {
        const char *q = p;
        while (q < end && (*q == ' ' || *q == '\t')) q++;
        if (q >= end) return end;
        if (*q == '\r' || *q == '\n' || *q == '#') {
            p = fp_find_nl(q, end);
            if (p < end) p++;
            continue;
        }
        return p;
    }
    return end;
}

static bool fp_next_yaml_doc(const char **cursor, const char *end, fp_yaml_doc_t *doc) {
    const char *p = *cursor;
    for (;;) {
        p = fp_skip_blank_comment_lines(p, end);
        if (p >= end) {
            *cursor = end;
            return false;
        }
        // Skip %YAML / %TAG directives at col 0
        if (*p == '%') {
            p = fp_find_nl(p, end);
            if (p < end) p++;
            continue;
        }
        // Skip stray "..." markers
        if (*p == '.' && fp_at_marker_col0(p, end, "...")) {
            p = fp_find_nl(p, end);
            if (p < end) p++;
            continue;
        }
        break;
    }

    const char *raw_start = p;
    bool explicit_start = false;
    bool inline_start = false;
    const char *body_start = p;

    if (*p == '-' && fp_at_marker_col0(p, end, "---")) {
        explicit_start = true;
        const char *q = p + 3;
        while (q < end && (*q == ' ' || *q == '\t')) q++;
        if (q < end && *q != '#' && *q != '\r' && *q != '\n') {
            inline_start = true;
            // Advance to end of this line then find next marker
            const char *nl = fp_find_nl(q, end);
            const char *next_line = nl < end ? nl + 1 : end;
            const char *doc_end = fp_find_next_doc_marker(next_line, end);
            const char *after = doc_end;
            if (doc_end < end && *doc_end == '.' && fp_at_marker_col0(doc_end, end, "...")) {
                after = fp_find_nl(doc_end, end);
                if (after < end) after++;
            }
            doc->raw_start = raw_start;
            doc->raw_end = doc_end;
            doc->body_start = raw_start;
            doc->body_end = doc_end;
            doc->has_inline_doc_start = true;
            doc->is_explicit_empty = false;
            *cursor = after;
            return true;
        }
        const char *nl = fp_find_nl(q, end);
        body_start = nl < end ? nl + 1 : end;
    }

    const char *scan_start = fp_skip_blank_comment_lines(body_start, end);
    if (scan_start >= end) {
        if (explicit_start) {
            doc->raw_start = raw_start;
            doc->raw_end = end;
            doc->body_start = end;
            doc->body_end = end;
            doc->has_inline_doc_start = false;
            doc->is_explicit_empty = true;
            *cursor = end;
            return true;
        }
        *cursor = end;
        return false;
    }

    if ((*scan_start == '-' && fp_at_marker_col0(scan_start, end, "---")) ||
        (*scan_start == '.' && fp_at_marker_col0(scan_start, end, "..."))) {
        const char *after = scan_start;
        if (*scan_start == '.') {
            after = fp_find_nl(scan_start, end);
            if (after < end) after++;
        }
        if (explicit_start) {
            doc->raw_start = raw_start;
            doc->raw_end = scan_start;
            doc->body_start = scan_start;
            doc->body_end = scan_start;
            doc->has_inline_doc_start = false;
            doc->is_explicit_empty = true;
            *cursor = after;
            return true;
        }
        *cursor = after;
        return fp_next_yaml_doc(cursor, end, doc);
    }

    const char *doc_end = fp_find_next_doc_marker(scan_start, end);
    const char *after = doc_end;
    if (doc_end < end && *doc_end == '.' && fp_at_marker_col0(doc_end, end, "...")) {
        after = fp_find_nl(doc_end, end);
        if (after < end) after++;
    }

    doc->raw_start = raw_start;
    doc->raw_end = doc_end;
    doc->body_start = scan_start;
    doc->body_end = doc_end;
    doc->has_inline_doc_start = inline_start;
    doc->is_explicit_empty = false;
    *cursor = after;
    return true;
}

// ============================================================================
// Zero-DOM YAML Dotted-Path Extractor
// ============================================================================

typedef enum : uint8_t {
    FP_DOC_OK = 0,
    FP_DOC_FALLBACK = 1,
} fp_doc_res_t;

// Fast check for simple unquoted YAML output string (no quoting needed in YAML/raw)
static bool fp_is_simple_plain_yaml_str(const char *s, size_t len) {
    if (len == 0) return false;
    unsigned char c0 = (unsigned char)s[0];
    if (!((c0 >= 'A' && c0 <= 'Z') || (c0 >= 'a' && c0 <= 'z') || c0 == '_')) {
        return false;
    }
    // Check common YAML 1.1/1.2 keywords that yaml_needs_quoting quotes
    if ((len == 2 && (memcmp(s, "no", 2) == 0 || memcmp(s, "No", 2) == 0 ||
                      memcmp(s, "NO", 2) == 0 || memcmp(s, "on", 2) == 0 ||
                      memcmp(s, "On", 2) == 0 || memcmp(s, "ON", 2) == 0)) ||
        (len == 3 && (memcmp(s, "yes", 3) == 0 || memcmp(s, "Yes", 3) == 0 ||
                      memcmp(s, "YES", 3) == 0 || memcmp(s, "off", 3) == 0 ||
                      memcmp(s, "Off", 3) == 0 || memcmp(s, "OFF", 3) == 0)) ||
        (len == 4 && (memcmp(s, "null", 4) == 0 || memcmp(s, "Null", 4) == 0 ||
                      memcmp(s, "NULL", 4) == 0 || memcmp(s, "true", 4) == 0 ||
                      memcmp(s, "True", 4) == 0 || memcmp(s, "TRUE", 4) == 0)) ||
        (len == 5 && (memcmp(s, "false", 5) == 0 || memcmp(s, "False", 5) == 0 ||
                      memcmp(s, "FALSE", 5) == 0))) {
        return false;
    }
    if (s[len - 1] == ' ' || s[len - 1] == '\t') return false;
    for (size_t i = 0; i < len; ++i) {
        unsigned char c = (unsigned char)s[i];
        if (c < 0x20 || c == 0x7F) return false;
        if (c == ':' && (i + 1 == len || s[i + 1] == ' ' || s[i + 1] == '\t')) return false;
        if (c == '#' && i > 0 && (s[i - 1] == ' ' || s[i - 1] == '\t')) return false;
    }
    return true;
}

static bool fp_emit_scalar_fast(const cyq_val_t *v, const cyq_emit_opts_t *eo, bool need_sep,
                                ag_buf_t *out, cyq_err_t *err) {
    if (need_sep && (eo->format == CYQ_FMT_YAML || eo->format == CYQ_FMT_AUTO) &&
        !(eo->raw_output && (v->type == CYQ_STR || v->type == CYQ_DATETIME))) {
        if (!ag_buf_append(out, "---\n", 4)) return false;
    }
    if (v->type == CYQ_STR) {
        if (eo->raw_output ||
            ((eo->format == CYQ_FMT_YAML || eo->format == CYQ_FMT_AUTO ||
              eo->format == CYQ_FMT_TOML) &&
             fp_is_simple_plain_yaml_str(v->u.s.ptr, v->u.s.len))) {
            return ag_buf_append(out, v->u.s.ptr, v->u.s.len) && ag_buf_append_ch(out, '\n');
        }
    } else if (v->type == CYQ_INT && eo->format != CYQ_FMT_PROPS) {
        return ag_buf_append_i64(out, v->u.i) && ag_buf_append_ch(out, '\n');
    } else if (v->type == CYQ_BOOL && eo->format != CYQ_FMT_PROPS) {
        return ag_buf_append(out, v->u.b ? "true\n" : "false\n", v->u.b ? 5 : 6);
    } else if (v->type == CYQ_NULL && eo->format != CYQ_FMT_PROPS) {
        return ag_buf_append(out, "null\n", 5);
    }
    return cyq_emit_val(v, eo, out, err);
}

// Peek indentation of the next non-blank, non-comment line inside [p, end),
// stopping at column-0 "---" or "..." document markers.
// Returns -1 if none exists before doc/file end, -2 on tab indent.
static int fp_peek_next_indent_doc(const char *p, const char *end, bool *starts_seq) {
    *starts_seq = false;
    p = fp_skip_blank_comment_lines(p, end);
    if (p >= end) return -1;
    if ((*p == '-' && fp_at_marker_col0(p, end, "---")) ||
        (*p == '.' && fp_at_marker_col0(p, end, "..."))) {
        return -1;
    }
    int ind = 0;
    while (p < end && *p == ' ') {
        ind++;
        p++;
    }
    if (p < end && *p == '\t') return -2; // tab indent -> bail
    if (p < end && *p == '-' && fp_is_ws_eol(p + 1, end)) {
        *starts_seq = true;
    }
    return ind;
}

// Single-pass zero-DOM extractor: scans from `body_start` directly until EOF or
// column-0 "---"/"..." marker, setting `*out_doc_end` to the exact end of this doc!
static fp_doc_res_t fp_yaml_extract_doc_single_pass(const char *body_start, const char *end,
                                                    const cyq_path_seg_t *segs, size_t nsegs,
                                                    cyq_val_t *out_val, const char **out_doc_end) {
    memset(out_val, 0, sizeof(*out_val));
    out_val->type = CYQ_NULL;

    if (body_start >= end) {
        *out_doc_end = end;
        return FP_DOC_OK;
    }

    int map_indent[16];
    int parent_indent[16];
    for (size_t i = 0; i < nsegs; ++i) {
        map_indent[i] = -1;
        parent_indent[i] = -1;
    }

    size_t depth = 0;
    int skip_indent = -1;
    int root_indent = -1;
    const char *p = body_start;

    while (p < end) {
        // Fast SIMD skip when skipping children of a non-matching col-0 key
        if (skip_indent == 0 && root_indent == 0) {
            p = fp_skip_indented_col0(p, end);
            if (p >= end) break;
            skip_indent = -1;
            // Check document boundary right at col 0!
            if ((*p == '-' && fp_at_marker_col0(p, end, "---")) ||
                (*p == '.' && fp_at_marker_col0(p, end, "..."))) {
                *out_doc_end = p;
                return FP_DOC_OK;
            }
        }

        // Check document boundary at start of line (before counting spaces)
        if ((*p == '-' && fp_at_marker_col0(p, end, "---")) ||
            (*p == '.' && fp_at_marker_col0(p, end, "..."))) {
            *out_doc_end = p;
            return FP_DOC_OK;
        }

        // Count leading spaces
        int ind = 0;
        while (p < end && *p == ' ') {
            ind++;
            p++;
        }
        if (p >= end) break;
        char c = *p;
        if (c == '\r' || c == '\n' || c == '#') {
            p = fp_find_nl(p, end);
            if (p < end) p++;
            continue;
        }
        if (c == '\t') {
            return FP_DOC_FALLBACK;
        }

        if (skip_indent >= 0) {
            if (ind > skip_indent) {
                p = fp_find_nl(p, end);
                if (p < end) p++;
                continue;
            }
            skip_indent = -1;
        }

        // Pop nested mapping levels whose block has ended
        while (depth > 0 && ind <= parent_indent[depth - 1]) {
            depth--;
        }

        if (root_indent < 0) {
            root_indent = ind;
            map_indent[0] = ind;
        } else if (map_indent[depth] < 0) {
            if (depth > 0 && ind <= parent_indent[depth - 1]) {
                continue;
            }
            map_indent[depth] = ind;
        } else if (ind != map_indent[depth]) {
            return FP_DOC_FALLBACK;
        }

        // Reject complex/flow/quoted/anchor/tag/sequence lines at active mapping level
        if (c == '-' || c == '?' || c == '[' || c == '{' || c == '&' || c == '!' || c == '*' ||
            c == '"' || c == '\'' || c == '|' || c == '>' || c == '%') {
            return FP_DOC_FALLBACK;
        }

        const char *line_end = fp_find_nl(p, end);
        const char *next_line = line_end < end ? line_end + 1 : end;
        const char *vis_end = line_end;
        if (vis_end > p && vis_end[-1] == '\r') vis_end--;

        // Locate mapping colon ':' followed by ws/EOL
        const char *colon = nullptr;
        for (const char *q = p; q < vis_end; ++q) {
            if (*q == ':' && (q + 1 == vis_end || q[1] == ' ' || q[1] == '\t')) {
                colon = q;
                break;
            }
            if (*q == '#' && q > p && (q[-1] == ' ' || q[-1] == '\t')) {
                break;
            }
        }
        if (colon == nullptr) {
            return FP_DOC_FALLBACK;
        }

        const char *kend = colon;
        while (kend > p && (kend[-1] == ' ' || kend[-1] == '\t')) kend--;
        size_t klen = (size_t)(kend - p);

        // Merge key '<<:' at active mapping level -> bail to DOM
        if (klen == 2 && p[0] == '<' && p[1] == '<') {
            return FP_DOC_FALLBACK;
        }

        const cyq_path_seg_t *want = &segs[depth];
        if (klen != want->len || (klen > 0 && memcmp(p, want->ptr, klen) != 0)) {
            skip_indent = ind;
            if (skip_indent == 0 && root_indent == 0) {
                p = colon;
            } else {
                p = next_line;
            }
            continue;
        }

        // Key matched segs[depth]! Inspect value portion after ':'
        const char *vp = colon + 1;
        while (vp < vis_end && (*vp == ' ' || *vp == '\t')) vp++;

        if (depth + 1 < nsegs) {
            if (vp < vis_end && *vp != '#') {
                return FP_DOC_FALLBACK;
            }
            parent_indent[depth] = ind;
            depth++;
            map_indent[depth] = -1;
            p = next_line;
            continue;
        }

        // Final target segment matched!
        if (vp >= vis_end || *vp == '#') {
            bool starts_seq = false;
            int next_ind = fp_peek_next_indent_doc(next_line, end, &starts_seq);
            if (next_ind == -2 || next_ind > ind || (next_ind == ind && starts_seq)) {
                return FP_DOC_FALLBACK;
            }
            memset(out_val, 0, sizeof(*out_val));
            out_val->type = CYQ_NULL;
            p = next_line;
            continue;
        }

        char vc = *vp;
        if (vc == '&' || vc == '*' || vc == '!' || vc == '|' || vc == '>' || vc == '[' ||
            vc == '{') {
            return FP_DOC_FALLBACK;
        }
        if (vc == '"') {
            const char *sstart = vp + 1;
            const char *q = sstart;
            while (q < vis_end && *q != '"' && *q != '\\') q++;
            if (q >= vis_end || *q != '"') {
                return FP_DOC_FALLBACK;
            }
            const char *after_q = q + 1;
            while (after_q < vis_end && (*after_q == ' ' || *after_q == '\t')) after_q++;
            if (after_q < vis_end && *after_q != '#') {
                return FP_DOC_FALLBACK;
            }
            memset(out_val, 0, sizeof(*out_val));
            out_val->type = CYQ_STR;
            out_val->flags = CYQ_FLAG_STR_QUOTED;
            out_val->u.s.ptr = sstart;
            out_val->u.s.len = (size_t)(q - sstart);
            p = next_line;
            continue;
        }
        if (vc == '\'') {
            const char *sstart = vp + 1;
            const char *q = sstart;
            while (q < vis_end && *q != '\'') q++;
            if (q >= vis_end || (q + 1 < vis_end && q[1] == '\'')) {
                return FP_DOC_FALLBACK;
            }
            const char *after_q = q + 1;
            while (after_q < vis_end && (*after_q == ' ' || *after_q == '\t')) after_q++;
            if (after_q < vis_end && *after_q != '#') {
                return FP_DOC_FALLBACK;
            }
            memset(out_val, 0, sizeof(*out_val));
            out_val->type = CYQ_STR;
            out_val->flags = CYQ_FLAG_STR_QUOTED;
            out_val->u.s.ptr = sstart;
            out_val->u.s.len = (size_t)(q - sstart);
            p = next_line;
            continue;
        }

        // Plain scalar on same line: strip inline comment & trailing ws
        const char *vend = vp;
        while (vend < vis_end) {
            if (*vend == '#' && vend > vp && (vend[-1] == ' ' || vend[-1] == '\t')) {
                break;
            }
            vend++;
        }
        while (vend > vp && (vend[-1] == ' ' || vend[-1] == '\t')) vend--;

        // Fast inline check for multiline plain scalar continuation (avoids helper call in common case)
        if (next_line < end) {
            const char *np = next_line;
            int nind = 0;
            while (np < end && *np == ' ' && nind <= ind) {
                nind++;
                np++;
            }
            if (nind > ind || np >= end || *np == '\r' || *np == '\n' || *np == '#' || *np == '\t') {
                bool starts_seq = false;
                int next_ind = fp_peek_next_indent_doc(next_line, end, &starts_seq);
                if (next_ind == -2 || next_ind > ind) {
                    return FP_DOC_FALLBACK;
                }
            }
        }

        cyq_yaml_resolve_plain_into(vp, (size_t)(vend - vp), out_val);
        p = next_line;
    }

    *out_doc_end = end;
    return FP_DOC_OK;
}

static bool fp_eval_doc_dom_fallback(ag_arena_t *scratch, const char *raw_start,
                                     const char *raw_end, const cyq_expr_t *expr,
                                     const cyq_emit_opts_t *eo, bool *emitted_any_doc,
                                     ag_buf_t *out, bool *any_emitted, bool *last_truthy,
                                     cyq_err_t *err) {
    cyq_arena_reset(scratch);
    cyq_val_list_t docs;
    cyq_list_init(&docs);
    if (!cyq_parse_yaml(scratch, raw_start, (size_t)(raw_end - raw_start), &docs, err)) {
        cyq_list_destroy(&docs);
        return false;
    }
    cyq_val_list_t results;
    cyq_list_init(&results);
    bool ok = true;
    for (size_t i = 0; ok && i < docs.len; ++i) {
        ok = cyq_query_eval(scratch, expr, docs.items[i], &results, err);
    }
    cyq_list_destroy(&docs);
    if (!ok) {
        cyq_list_destroy(&results);
        return false;
    }
    for (size_t i = 0; i < results.len; ++i) {
        cyq_val_t *rv = results.items[i];
        if (*emitted_any_doc && (eo->format == CYQ_FMT_YAML || eo->format == CYQ_FMT_AUTO) &&
            !(eo->raw_output && rv != nullptr &&
              (rv->type == CYQ_STR || rv->type == CYQ_DATETIME))) {
            if (!ag_buf_append(out, "---\n", 4)) {
                cyq_list_destroy(&results);
                return false;
            }
        }
        if (!cyq_emit_val(rv, eo, out, err)) {
            cyq_list_destroy(&results);
            return false;
        }
        *emitted_any_doc = true;
        *any_emitted = true;
        *last_truthy = cyq_val_truthy(rv);
    }
    cyq_list_destroy(&results);
    return true;
}

cyq_fp_status_t cyq_fast_path_yaml(const char *src, size_t len, const cyq_expr_t *expr,
                                   const cyq_path_seg_t *segs, size_t nsegs, int64_t doc_idx,
                                   const cyq_emit_opts_t *eo, ag_buf_t *out, bool *any_emitted,
                                   bool *last_truthy, cyq_err_t *err) {
    if (nsegs == 0 || nsegs > 16 || eo->format == CYQ_FMT_PROPS) {
        return CYQ_FP_FALLBACK;
    }

    const char *p = src;
    const char *end = src + len;
    if (len >= 3 && (unsigned char)src[0] == 0xEF && (unsigned char)src[1] == 0xBB &&
        (unsigned char)src[2] == 0xBF) {
        p += 3;
    }

    // Pre-reserve output buffer to avoid repeated realloc/memcpy on multi-doc streams
    if (doc_idx < 0 && len >= 65536) {
        size_t est = len / 8;
        if (est > 1048576) est = 1048576;
        (void)ag_buf_reserve(out, est);
    }

    ag_arena_t scratch;
    ag_arena_init(&scratch, 65536);

    int64_t di = 0;
    bool emitted_any_doc = false;

    for (;;) {
        // Advance to next document start (skipping blank lines, comments, directives, stray "...")
        for (;;) {
            p = fp_skip_blank_comment_lines(p, end);
            if (p >= end) break;
            if (*p == '%') {
                p = fp_find_nl(p, end);
                if (p < end) p++;
                continue;
            }
            if (*p == '.' && fp_at_marker_col0(p, end, "...")) {
                p = fp_find_nl(p, end);
                if (p < end) p++;
                continue;
            }
            break;
        }
        if (p >= end) break;

        // If skipping documents before doc_idx, jump straight across markers with SIMD
        if (doc_idx >= 0 && di < doc_idx) {
            fp_yaml_doc_t skipped;
            if (!fp_next_yaml_doc(&p, end, &skipped)) break;
            di++;
            continue;
        }

        const char *raw_start = p;
        bool explicit_start = false;
        const char *body_start = p;

        if (*p == '-' && fp_at_marker_col0(p, end, "---")) {
            explicit_start = true;
            const char *q = p + 3;
            while (q < end && (*q == ' ' || *q == '\t')) q++;
            if (q < end && *q != '#' && *q != '\r' && *q != '\n') {
                // Inline document start (e.g. "--- foo" or "--- {a: 1}") -> DOM fallback
                const char *nl = fp_find_nl(q, end);
                const char *next_l = nl < end ? nl + 1 : end;
                const char *doc_end = fp_find_next_doc_marker(next_l, end);
                if (!fp_eval_doc_dom_fallback(&scratch, raw_start, doc_end, expr, eo,
                                              &emitted_any_doc, out, any_emitted, last_truthy,
                                              err)) {
                    ag_arena_destroy(&scratch);
                    return CYQ_FP_ERROR;
                }
                p = doc_end;
                if (p < end && *p == '.' && fp_at_marker_col0(p, end, "...")) {
                    p = fp_find_nl(p, end);
                    if (p < end) p++;
                }
                di++;
                if (doc_idx >= 0 && di > doc_idx) break;
                continue;
            }
            const char *nl = fp_find_nl(q, end);
            body_start = nl < end ? nl + 1 : end;
        }

        const char *scan_start = fp_skip_blank_comment_lines(body_start, end);
        if (scan_start >= end ||
            (*scan_start == '-' && fp_at_marker_col0(scan_start, end, "---")) ||
            (*scan_start == '.' && fp_at_marker_col0(scan_start, end, "..."))) {
            if (explicit_start) {
                cyq_val_t nv = {.type = CYQ_NULL};
                if (!fp_emit_scalar_fast(&nv, eo, emitted_any_doc, out, err)) {
                    ag_arena_destroy(&scratch);
                    return CYQ_FP_ERROR;
                }
                emitted_any_doc = true;
                *any_emitted = true;
                *last_truthy = false;
                di++;
            }
            p = scan_start;
            if (p < end && *p == '.' && fp_at_marker_col0(p, end, "...")) {
                p = fp_find_nl(p, end);
                if (p < end) p++;
            }
            if (doc_idx >= 0 && di > doc_idx) break;
            continue;
        }

        cyq_val_t val;
        const char *doc_end = end;
        if (fp_yaml_extract_doc_single_pass(scan_start, end, segs, nsegs, &val, &doc_end) ==
            FP_DOC_OK) {
            if (!fp_emit_scalar_fast(&val, eo, emitted_any_doc, out, err)) {
                ag_arena_destroy(&scratch);
                return CYQ_FP_ERROR;
            }
            emitted_any_doc = true;
            *any_emitted = true;
            *last_truthy = cyq_val_truthy(&val);
        } else {
            doc_end = fp_find_next_doc_marker(scan_start, end);
            if (!fp_eval_doc_dom_fallback(&scratch, raw_start, doc_end, expr, eo, &emitted_any_doc,
                                          out, any_emitted, last_truthy, err)) {
                ag_arena_destroy(&scratch);
                return CYQ_FP_ERROR;
            }
        }

        p = doc_end;
        if (p < end && *p == '.' && fp_at_marker_col0(p, end, "...")) {
            p = fp_find_nl(p, end);
            if (p < end) p++;
        }
        di++;
        if (doc_idx >= 0 && di > doc_idx) {
            break;
        }
    }

    // Empty YAML document -> single null doc (matches cyq_parse_yaml)
    if (di == 0 && doc_idx <= 0) {
        cyq_val_t nv = {.type = CYQ_NULL};
        if (!fp_emit_scalar_fast(&nv, eo, emitted_any_doc, out, err)) {
            ag_arena_destroy(&scratch);
            return CYQ_FP_ERROR;
        }
        *any_emitted = true;
        *last_truthy = false;
    }

    ag_arena_destroy(&scratch);
    return CYQ_FP_HANDLED;
}

// ============================================================================
// Streaming Doc-by-Doc Full-DOM YAML Evaluator (keeps RSS < 3 MiB on 4k docs)
// ============================================================================

bool cyq_stream_yaml_eval(const char *src, size_t len, const cyq_expr_t *expr, int64_t doc_idx,
                          const cyq_emit_opts_t *eo, ag_buf_t *out, bool *any_emitted,
                          bool *last_truthy, cyq_err_t *err) {
    const char *p = src;
    const char *end = src + len;
    if (len >= 3 && (unsigned char)src[0] == 0xEF && (unsigned char)src[1] == 0xBB &&
        (unsigned char)src[2] == 0xBF) {
        p += 3;
    }

    ag_arena_t doc_arena;
    ag_arena_init(&doc_arena, 65536);

    int64_t di = 0;
    bool emitted_any_doc = false;
    fp_yaml_doc_t doc;

    while (fp_next_yaml_doc(&p, end, &doc)) {
        if (doc_idx >= 0 && di != doc_idx) {
            di++;
            if (di > doc_idx) break;
            continue;
        }
        if (!fp_eval_doc_dom_fallback(&doc_arena, doc.raw_start, doc.raw_end, expr, eo,
                                      &emitted_any_doc, out, any_emitted, last_truthy, err)) {
            ag_arena_destroy(&doc_arena);
            return false;
        }
        di++;
        if (doc_idx >= 0 && di > doc_idx) {
            break;
        }
    }

    if (di == 0 && doc_idx <= 0) {
        cyq_arena_reset(&doc_arena);
        cyq_val_list_t results;
        cyq_list_init(&results);
        if (!cyq_query_eval(&doc_arena, expr, cyq_val_null(&doc_arena), &results, err)) {
            cyq_list_destroy(&results);
            ag_arena_destroy(&doc_arena);
            return false;
        }
        for (size_t i = 0; i < results.len; ++i) {
            if (!cyq_emit_val(results.items[i], eo, out, err)) {
                cyq_list_destroy(&results);
                ag_arena_destroy(&doc_arena);
                return false;
            }
            *any_emitted = true;
            *last_truthy = cyq_val_truthy(results.items[i]);
        }
        cyq_list_destroy(&results);
    }

    ag_arena_destroy(&doc_arena);
    return true;
}

// ============================================================================
// Zero-DOM TOML Dotted-Path Fast Path (bails cleanly to full TOML validator)
// ============================================================================

AG_INLINE bool fp_toml_bare(char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') ||
           c == '_' || c == '-';
}

static bool fp_toml_parse_bare_path(const char *p, const char *end, cyq_path_seg_t *out,
                                    size_t max_n, size_t *out_n) {
    size_t n = 0;
    while (p < end) {
        while (p < end && (*p == ' ' || *p == '\t')) p++;
        if (p >= end || !fp_toml_bare(*p) || n >= max_n) return false;
        const char *s = p;
        while (p < end && fp_toml_bare(*p)) p++;
        out[n].ptr = s;
        out[n].len = (size_t)(p - s);
        n++;
        while (p < end && (*p == ' ' || *p == '\t')) p++;
        if (p < end && *p == '.') {
            p++;
            continue;
        }
        break;
    }
    if (p != end || n == 0) return false;
    *out_n = n;
    return true;
}

cyq_fp_status_t cyq_fast_path_toml(const char *src, size_t len, const cyq_path_seg_t *segs,
                                   size_t nsegs, const cyq_emit_opts_t *eo, ag_buf_t *out,
                                   bool *any_emitted, bool *last_truthy, cyq_err_t *err) {
    if (nsegs == 0 || nsegs > 16 || eo->format == CYQ_FMT_PROPS) {
        return CYQ_FP_FALLBACK;
    }

    const char *p = src;
    const char *end = src + len;
    if (len >= 3 && (unsigned char)src[0] == 0xEF && (unsigned char)src[1] == 0xBB &&
        (unsigned char)src[2] == 0xBF) {
        p += 3;
    }

    cyq_path_seg_t cur_tbl[16];
    size_t cur_tbl_n = 0;
    bool cur_tbl_matches_prefix = (nsegs == 1);

    bool found = false;
    cyq_val_t found_val = {.type = CYQ_NULL};

    while (p < end) {
        const char *line_end = fp_find_nl(p, end);
        const char *next_line = line_end < end ? line_end + 1 : end;
        const char *vis_end = line_end;
        if (vis_end > p && vis_end[-1] == '\r') vis_end--;

        const char *q = p;
        while (q < vis_end && (*q == ' ' || *q == '\t')) q++;
        if (q >= vis_end || *q == '#') {
            // Validate no control chars in comment
            for (const char *c = q; c < vis_end; ++c) {
                unsigned char uc = (unsigned char)*c;
                if ((uc < 0x20 && uc != '\t') || uc == 0x7F) return CYQ_FP_FALLBACK;
            }
            p = next_line;
            continue;
        }

        if (*q == '[') {
            if (q + 1 < vis_end && q[1] == '[') {
                // Array of tables [[...]] -> bail to DOM
                return CYQ_FP_FALLBACK;
            }
            const char *rb = (const char *)memchr(q + 1, ']', (size_t)(vis_end - (q + 1)));
            if (rb == nullptr) return CYQ_FP_FALLBACK;
            const char *after = rb + 1;
            while (after < vis_end && (*after == ' ' || *after == '\t')) after++;
            if (after < vis_end && *after != '#') return CYQ_FP_FALLBACK;

            if (!fp_toml_parse_bare_path(q + 1, rb, cur_tbl, 16, &cur_tbl_n)) {
                return CYQ_FP_FALLBACK;
            }
            // Check if cur_tbl is an exact prefix of segs[0..nsegs-1]
            cur_tbl_matches_prefix = false;
            if (cur_tbl_n < nsegs) {
                bool eq = true;
                for (size_t i = 0; i < cur_tbl_n; ++i) {
                    if (cur_tbl[i].len != segs[i].len ||
                        memcmp(cur_tbl[i].ptr, segs[i].ptr, cur_tbl[i].len) != 0) {
                        eq = false;
                        break;
                    }
                }
                cur_tbl_matches_prefix = eq;
            } else if (cur_tbl_n == nsegs) {
                // Target itself is a table -> DOM needed to emit table
                bool eq = true;
                for (size_t i = 0; i < cur_tbl_n; ++i) {
                    if (cur_tbl[i].len != segs[i].len ||
                        memcmp(cur_tbl[i].ptr, segs[i].ptr, cur_tbl[i].len) != 0) {
                        eq = false;
                        break;
                    }
                }
                if (eq) return CYQ_FP_FALLBACK;
            }
            p = next_line;
            continue;
        }

        // Key = value line
        const char *eq = (const char *)memchr(q, '=', (size_t)(vis_end - q));
        if (eq == nullptr) return CYQ_FP_FALLBACK;

        cyq_path_seg_t ksegs[16];
        size_t kn = 0;
        if (!fp_toml_parse_bare_path(q, eq, ksegs, 16, &kn)) {
            return CYQ_FP_FALLBACK;
        }

        const char *vp = eq + 1;
        while (vp < vis_end && (*vp == ' ' || *vp == '\t')) vp++;
        if (vp >= vis_end) return CYQ_FP_FALLBACK;

        // Handle single-line inline tables / arrays on non-matching tables without bailing
        if (*vp == '{' || *vp == '[' ||
            (vp + 3 <= vis_end && ((vp[0] == '"' && vp[1] == '"' && vp[2] == '"') ||
                                   (vp[0] == '\'' && vp[1] == '\'' && vp[2] == '\'')))) {
            if (cur_tbl_matches_prefix) {
                return CYQ_FP_FALLBACK;
            }
            if (*vp == '[' && memchr(vp, ']', (size_t)(vis_end - vp)) != nullptr) {
                p = next_line;
                continue;
            }
            if (*vp == '{' && memchr(vp, '}', (size_t)(vis_end - vp)) != nullptr) {
                p = next_line;
                continue;
            }
            return CYQ_FP_FALLBACK;
        }

        if (cur_tbl_matches_prefix && cur_tbl_n + kn == nsegs) {
            bool match = true;
            for (size_t i = 0; i < kn; ++i) {
                if (ksegs[i].len != segs[cur_tbl_n + i].len ||
                    memcmp(ksegs[i].ptr, segs[cur_tbl_n + i].ptr, ksegs[i].len) != 0) {
                    match = false;
                    break;
                }
            }
            if (match) {
                if (found) return CYQ_FP_FALLBACK; // duplicate key -> let DOM error
                if (*vp == '"') {
                    const char *s = vp + 1;
                    const char *r = s;
                    while (r < vis_end && *r != '"' && *r != '\\') {
                        unsigned char uc = (unsigned char)*r;
                        if ((uc < 0x20 && uc != '\t') || uc == 0x7F) return CYQ_FP_FALLBACK;
                        r++;
                    }
                    if (r >= vis_end || *r != '"') return CYQ_FP_FALLBACK;
                    const char *after = r + 1;
                    while (after < vis_end && (*after == ' ' || *after == '\t')) after++;
                    if (after < vis_end && *after != '#') return CYQ_FP_FALLBACK;
                    found_val.type = CYQ_STR;
                    found_val.u.s.ptr = s;
                    found_val.u.s.len = (size_t)(r - s);
                    found = true;
                } else if (*vp == '\'') {
                    const char *s = vp + 1;
                    const char *r = s;
                    while (r < vis_end && *r != '\'') {
                        unsigned char uc = (unsigned char)*r;
                        if ((uc < 0x20 && uc != '\t') || uc == 0x7F) return CYQ_FP_FALLBACK;
                        r++;
                    }
                    if (r >= vis_end) return CYQ_FP_FALLBACK;
                    const char *after = r + 1;
                    while (after < vis_end && (*after == ' ' || *after == '\t')) after++;
                    if (after < vis_end && *after != '#') return CYQ_FP_FALLBACK;
                    found_val.type = CYQ_STR;
                    found_val.u.s.ptr = s;
                    found_val.u.s.len = (size_t)(r - s);
                    found = true;
                } else {
                    // Boolean or simple decimal int
                    const char *r = vp;
                    while (r < vis_end && *r != ' ' && *r != '\t' && *r != '#') r++;
                    const char *after = r;
                    while (after < vis_end && (*after == ' ' || *after == '\t')) after++;
                    if (after < vis_end && *after != '#') return CYQ_FP_FALLBACK;
                    size_t slen = (size_t)(r - vp);
                    if (slen == 4 && memcmp(vp, "true", 4) == 0) {
                        found_val.type = CYQ_BOOL;
                        found_val.u.b = true;
                        found = true;
                    } else if (slen == 5 && memcmp(vp, "false", 5) == 0) {
                        found_val.type = CYQ_BOOL;
                        found_val.u.b = false;
                        found = true;
                    } else {
                        return CYQ_FP_FALLBACK;
                    }
                }
            }
        }
        p = next_line;
    }

    if (!found) {
        // Missing key might still be a sub-table or invalid syntax -> fallback for full validation
        return CYQ_FP_FALLBACK;
    }

    if (!fp_emit_scalar_fast(&found_val, eo, false, out, err)) {
        return CYQ_FP_ERROR;
    }
    *any_emitted = true;
    *last_truthy = cyq_val_truthy(&found_val);
    return CYQ_FP_HANDLED;
}
