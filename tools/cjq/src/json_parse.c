#include "json_parse.h"

#include "simd.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <unistd.h>

static constexpr uint32_t CJQ_MAX_DEPTH = 10000;

typedef struct {
    cjq_arena_t *a;
    const char *p;
    const char *end;
    char *err_buf;
    size_t err_cap;
    uint32_t depth;
    bool jsonc;
} cjq_parser_t;

CJQ_COLD static void cjq_parse_set_err(cjq_parser_t *ps, const char *msg) {
    if (ps->err_buf != nullptr && ps->err_cap > 0) {
        snprintf(ps->err_buf, ps->err_cap, "%s", msg);
    }
}

CJQ_COLD static bool cjq_parse_skip_comments_cold(cjq_parser_t *ps) {
    const char *p = ps->p;
    const char *end = ps->end;
    for (;;) {
        p = cjq_simd_skip_ws(p, end);
        if (p >= end || *p != '/') {
            ps->p = p;
            return true;
        }
        if (p + 1 >= end) {
            ps->p = p;
            cjq_parse_set_err(ps, "unexpected '/' in JSONC");
            return false;
        }
        if (p[1] == '/') {
            p += 2;
            while (p < end && *p != '\n' && *p != '\r') {
                p++;
            }
            continue;
        }
        if (p[1] == '*') {
            p += 2;
            bool closed = false;
            while (p < end) {
                const char *star = cjq_simd_memchr(p, '*', (size_t)(end - p));
                if (star == nullptr) {
                    break;
                }
                if (star + 1 < end && star[1] == '/') {
                    p = star + 2;
                    closed = true;
                    break;
                }
                p = star + 1;
            }
            if (!closed) {
                ps->p = end;
                cjq_parse_set_err(ps, "unterminated block comment");
                return false;
            }
            continue;
        }
        ps->p = p;
        cjq_parse_set_err(ps, "unexpected '/' in JSONC");
        return false;
    }
}

CJQ_INLINE bool cjq_parse_skip_ws(cjq_parser_t *ps) {
    ps->p = cjq_simd_skip_ws(ps->p, ps->end);
    if (CJQ_UNLIKELY(ps->jsonc && ps->p < ps->end && *ps->p == '/')) {
        return cjq_parse_skip_comments_cold(ps);
    }
    return true;
}

CJQ_INLINE bool cjq_parse_is_ident_u8(uint8_t c) {
    return (c >= '0' && c <= '9') || ((c | 0x20u) >= 'a' && (c | 0x20u) <= 'z') || c == '_';
}

static inline int cjq_hex_val(uint8_t c) {
    if (c >= '0' && c <= '9') {
        return (int)(c - '0');
    }
    uint8_t lo = c | 0x20u;
    if (lo >= 'a' && lo <= 'f') {
        return 10 + (int)(lo - 'a');
    }
    return -1;
}

static inline bool cjq_parse_hex4(const char *p, uint32_t *out) {
    int h0 = cjq_hex_val((uint8_t)p[0]);
    int h1 = cjq_hex_val((uint8_t)p[1]);
    int h2 = cjq_hex_val((uint8_t)p[2]);
    int h3 = cjq_hex_val((uint8_t)p[3]);
    if (CJQ_UNLIKELY((h0 | h1 | h2 | h3) < 0)) {
        return false;
    }
    *out = ((uint32_t)h0 << 12) | ((uint32_t)h1 << 8) | ((uint32_t)h2 << 4) | (uint32_t)h3;
    return true;
}

typedef struct {
    char *data;
    size_t len;
    size_t cap;
    bool on_heap;
} cjq_str_stage_t;

static bool cjq_stage_append(cjq_str_stage_t *st, const char *src, size_t n) {
    if (n == 0) {
        return true;
    }
    size_t need = 0;
    if (CJQ_UNLIKELY(ckd_add(&need, st->len, n))) {
        return false;
    }
    if (CJQ_UNLIKELY(need > st->cap)) {
        size_t new_cap = st->cap;
        while (new_cap < need) {
            size_t doubled = 0;
            if (CJQ_UNLIKELY(ckd_mul(&doubled, new_cap, (size_t)2))) {
                new_cap = need;
                break;
            }
            new_cap = doubled;
        }
        char *nd = nullptr;
        if (st->on_heap) {
            nd = (char *)realloc(st->data, new_cap);
            if (CJQ_UNLIKELY(nd == nullptr)) {
                return false;
            }
        } else {
            nd = (char *)malloc(new_cap);
            if (CJQ_UNLIKELY(nd == nullptr)) {
                return false;
            }
            if (st->len > 0) {
                memcpy(nd, st->data, st->len);
            }
            st->on_heap = true;
        }
        st->data = nd;
        st->cap = new_cap;
    }
    memcpy(st->data + st->len, src, n);
    st->len += n;
    return true;
}

static inline bool cjq_stage_append_utf8(cjq_str_stage_t *st, uint32_t cp) {
    char u8[4];
    size_t n = 0;
    if (cp <= 0x7Fu) {
        u8[0] = (char)cp;
        n = 1;
    } else if (cp <= 0x7FFu) {
        u8[0] = (char)(0xC0u | (cp >> 6));
        u8[1] = (char)(0x80u | (cp & 0x3Fu));
        n = 2;
    } else if (cp <= 0xFFFFu) {
        u8[0] = (char)(0xE0u | (cp >> 12));
        u8[1] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        u8[2] = (char)(0x80u | (cp & 0x3Fu));
        n = 3;
    } else {
        u8[0] = (char)(0xF0u | (cp >> 18));
        u8[1] = (char)(0x80u | ((cp >> 12) & 0x3Fu));
        u8[2] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        u8[3] = (char)(0x80u | (cp & 0x3Fu));
        n = 4;
    }
    return cjq_stage_append(st, u8, n);
}

// Keep out of recursive stack frames so deep nesting stays stack-light on 512 KiB worker stacks.
__attribute__((noinline)) static bool cjq_parse_str_escaped_ex(cjq_parser_t *ps, const char *start,
                                                               const char *hit, bool alloc_heap,
                                                               const char **out_ptr,
                                                               size_t *out_len) {
    char stack_buf[512];
    cjq_str_stage_t st = {
        .data = stack_buf,
        .len = 0,
        .cap = sizeof(stack_buf),
        .on_heap = false,
    };

    const char *p = start;
    const char *end = ps->end;

    for (;;) {
        if (hit > p) {
            if (CJQ_UNLIKELY(!cjq_stage_append(&st, p, (size_t)(hit - p)))) {
                cjq_parse_set_err(ps, "out of memory while unescaping string");
                goto fail;
            }
        }
        if (CJQ_UNLIKELY(hit >= end)) {
            ps->p = end;
            cjq_parse_set_err(ps, "unterminated string");
            goto fail;
        }
        uint8_t c = (uint8_t)*hit;
        if (c == '"') {
            ps->p = hit + 1;
            char *dst = nullptr;
            if (alloc_heap) {
                dst = (char *)malloc(st.len + 1);
                if (dst != nullptr) {
                    if (st.len > 0) {
                        memcpy(dst, st.data, st.len);
                    }
                    dst[st.len] = '\0';
                }
            } else {
                dst = cjq_arena_strndup(ps->a, st.data, st.len);
            }
            if (st.on_heap) {
                free(st.data);
            }
            if (CJQ_UNLIKELY(dst == nullptr)) {
                cjq_parse_set_err(ps, "out of memory");
                return false;
            }
            *out_ptr = dst;
            *out_len = st.len;
            return true;
        }
        if (CJQ_UNLIKELY(c < 0x20u)) {
            ps->p = hit;
            cjq_parse_set_err(ps, "unescaped control character in string");
            goto fail;
        }
        // Escape sequence starting at '\\'
        p = hit + 1;
        if (CJQ_UNLIKELY(p >= end)) {
            ps->p = end;
            cjq_parse_set_err(ps, "unterminated escape sequence");
            goto fail;
        }
        char esc_ch = 0;
        switch (*p) {
        case '"':
            esc_ch = '"';
            p++;
            break;
        case '\\':
            esc_ch = '\\';
            p++;
            break;
        case '/':
            esc_ch = '/';
            p++;
            break;
        case 'b':
            esc_ch = '\b';
            p++;
            break;
        case 'f':
            esc_ch = '\f';
            p++;
            break;
        case 'n':
            esc_ch = '\n';
            p++;
            break;
        case 'r':
            esc_ch = '\r';
            p++;
            break;
        case 't':
            esc_ch = '\t';
            p++;
            break;
        case 'u': {
            p++;
            if (CJQ_UNLIKELY((size_t)(end - p) < 4)) {
                ps->p = p;
                cjq_parse_set_err(ps, "truncated \\uXXXX escape");
                goto fail;
            }
            uint32_t cp = 0;
            if (CJQ_UNLIKELY(!cjq_parse_hex4(p, &cp))) {
                ps->p = p;
                cjq_parse_set_err(ps, "invalid hex digit in \\uXXXX escape");
                goto fail;
            }
            p += 4;
            if (cp >= 0xD800u && cp <= 0xDBFFu) {
                // High surrogate: look ahead for \uDC00..\uDFFF
                uint32_t low = 0;
                if ((size_t)(end - p) >= 6 && p[0] == '\\' && p[1] == 'u' &&
                    cjq_parse_hex4(p + 2, &low) && low >= 0xDC00u && low <= 0xDFFFu) {
                    cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
                    p += 6;
                } else {
                    // Lone high surrogate -> U+FFFD replacement character
                    cp = 0xFFFDu;
                }
            } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                // Lone low surrogate -> U+FFFD replacement character
                cp = 0xFFFDu;
            }
            if (CJQ_UNLIKELY(!cjq_stage_append_utf8(&st, cp))) {
                cjq_parse_set_err(ps, "out of memory while unescaping string");
                goto fail;
            }
            hit = cjq_simd_scan_str(p, end);
            continue;
        }
        default:
            ps->p = p;
            cjq_parse_set_err(ps, "invalid escape sequence in string");
            goto fail;
        }
        if (CJQ_UNLIKELY(!cjq_stage_append(&st, &esc_ch, 1))) {
            cjq_parse_set_err(ps, "out of memory while unescaping string");
            goto fail;
        }
        hit = cjq_simd_scan_str(p, end);
    }

fail:
    if (st.on_heap) {
        free(st.data);
    }
    return false;
}

static inline bool cjq_parse_str_slice(cjq_parser_t *ps, const char **out_ptr, size_t *out_len) {
    // Caller guarantees ps->p < ps->end && *ps->p == '"'
    const char *start = ps->p + 1;
    const char *hit = cjq_simd_scan_str(start, ps->end);
    if (CJQ_LIKELY(hit < ps->end && *hit == '"')) {
        *out_ptr = start;
        *out_len = (size_t)(hit - start);
        ps->p = hit + 1;
        return true;
    }
    return cjq_parse_str_escaped_ex(ps, start, hit, false, out_ptr, out_len);
}

__attribute__((noinline)) static bool cjq_parse_double_leaf(cjq_parser_t *ps, const char *start,
                                                            size_t raw_len, cjq_val_t *out) {
    char stack_buf[128];
    char *nb = stack_buf;
    if (CJQ_UNLIKELY(raw_len >= sizeof(stack_buf))) {
        nb = (char *)malloc(raw_len + 1);
        if (CJQ_UNLIKELY(nb == nullptr)) {
            cjq_parse_set_err(ps, "out of memory");
            return false;
        }
    }
    memcpy(nb, start, raw_len);
    nb[raw_len] = '\0';
    double d = strtod(nb, nullptr);
    if (nb != stack_buf) {
        free(nb);
    }
    if (!isfinite(d)) {
        *out = cjq_num(ps->a, d);
    } else {
        *out = cjq_num_raw(ps->a, d, start, (uint32_t)raw_len);
    }
    if (CJQ_UNLIKELY(out->kind != CJQ_NUM)) {
        cjq_parse_set_err(ps, "out of memory");
        return false;
    }
    return true;
}

static const double CJQ_POW10[23] = {
    1e0,  1e1,  1e2,  1e3,  1e4,  1e5,  1e6,  1e7,  1e8,  1e9,  1e10, 1e11,
    1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22,
};

static bool cjq_parse_number(cjq_parser_t *ps, cjq_val_t *out) {
    const char *p = ps->p;
    const char *end = ps->end;
    const char *start = p;

    bool neg = false;
    if (*p == '-') {
        neg = true;
        p++;
        if (CJQ_UNLIKELY(p >= end)) {
            ps->p = p;
            cjq_parse_set_err(ps, "unexpected end of number after '-'");
            return false;
        }
    }

    uint64_t uval = 0;
    bool overflow = false;
    if (*p == '0') {
        p++;
        if (CJQ_UNLIKELY(p < end && *p >= '0' && *p <= '9')) {
            ps->p = p;
            cjq_parse_set_err(ps, "leading zeros are not allowed in JSON numbers");
            return false;
        }
    } else if (CJQ_LIKELY(*p >= '1' && *p <= '9')) {
        uval = (uint64_t)(*p - '0');
        p++;
        while (p < end && *p >= '0' && *p <= '9') {
            uint64_t d = (uint64_t)(*p - '0');
            if (CJQ_LIKELY(uval <= 1844674407370955160ULL)) {
                uval = uval * 10ULL + d;
            } else if (!overflow) {
                uint64_t tmp = 0;
                if (ckd_mul(&tmp, uval, (uint64_t)10) || ckd_add(&uval, tmp, d)) {
                    overflow = true;
                }
            }
            p++;
        }
    } else {
        ps->p = p;
        cjq_parse_set_err(ps, "invalid number");
        return false;
    }

    bool is_float = false;
    int64_t frac_digits = 0;
    bool float_sig_ok = !overflow && (uval <= 9007199254740991ULL);
    if (p < end && *p == '.') {
        is_float = true;
        p++;
        if (CJQ_UNLIKELY(p >= end || *p < '0' || *p > '9')) {
            ps->p = p;
            cjq_parse_set_err(ps, "expected digit after decimal point");
            return false;
        }
        do {
            uint64_t d = (uint64_t)(*p - '0');
            if (float_sig_ok) {
                if (uval <= 900719925474098ULL) {
                    uval = uval * 10ULL + d;
                } else if (uval == 900719925474099ULL && d <= 1ULL) {
                    uval = uval * 10ULL + d;
                } else {
                    float_sig_ok = false;
                }
            }
            frac_digits++;
            p++;
        } while (p < end && *p >= '0' && *p <= '9');
    }

    int64_t exp_val = 0;
    if (p < end && (*p == 'e' || *p == 'E')) {
        is_float = true;
        p++;
        bool exp_neg = false;
        if (p < end && (*p == '+' || *p == '-')) {
            exp_neg = (*p == '-');
            p++;
        }
        if (CJQ_UNLIKELY(p >= end || *p < '0' || *p > '9')) {
            ps->p = p;
            cjq_parse_set_err(ps, "expected digit in number exponent");
            return false;
        }
        do {
            if (exp_val < 1000000) {
                exp_val = exp_val * 10 + (int64_t)(*p - '0');
            }
            p++;
        } while (p < end && *p >= '0' && *p <= '9');
        if (exp_neg) {
            exp_val = -exp_val;
        }
    }

    ps->p = p;
    size_t raw_len = (size_t)(p - start);

    if (!is_float && !overflow) {
        if (neg) {
            if (uval == 0) {
                *out = cjq_num_raw(ps->a, -0.0, start, (uint32_t)raw_len);
                if (CJQ_UNLIKELY(out->kind != CJQ_NUM)) {
                    cjq_parse_set_err(ps, "out of memory");
                    return false;
                }
                return true;
            }
            if (uval <= (uint64_t)INT64_MAX) {
                *out = cjq_int(-(int64_t)uval);
                return true;
            }
            if (uval == (uint64_t)INT64_MAX + 1ULL) {
                *out = cjq_int(INT64_MIN);
                return true;
            }
        } else if (uval <= (uint64_t)INT64_MAX) {
            *out = cjq_int((int64_t)uval);
            return true;
        }
    }

    // Exact IEEE-754 double fast path (Clinger's theorem: sig < 2^53 and |exp10| <= 22)
    if (CJQ_LIKELY(float_sig_ok)) {
        if (uval == 0) {
            *out = cjq_num_raw(ps->a, neg ? -0.0 : 0.0, start, (uint32_t)raw_len);
            if (CJQ_UNLIKELY(out->kind != CJQ_NUM)) {
                cjq_parse_set_err(ps, "out of memory");
                return false;
            }
            return true;
        }
        int64_t exp10 = exp_val - frac_digits;
        if (exp10 >= -22 && exp10 <= 22) {
            double d = (exp10 >= 0) ? ((double)uval * CJQ_POW10[exp10])
                                    : ((double)uval / CJQ_POW10[-exp10]);
            if (neg) {
                d = -d;
            }
            *out = cjq_num_raw(ps->a, d, start, (uint32_t)raw_len);
            if (CJQ_UNLIKELY(out->kind != CJQ_NUM)) {
                cjq_parse_set_err(ps, "out of memory");
                return false;
            }
            return true;
        }
    }

    return cjq_parse_double_leaf(ps, start, raw_len, out);
}

CJQ_NOINLINE static bool cjq_parse_value(cjq_parser_t *ps, cjq_val_t *out);

static bool cjq_parse_array(cjq_parser_t *ps, cjq_val_t *out) {
    if (CJQ_UNLIKELY(ps->depth >= CJQ_MAX_DEPTH)) {
        cjq_parse_set_err(ps, "Exceeds depth limit for parsing");
        return false;
    }
    ps->depth++;
    ps->p++;
    if (CJQ_UNLIKELY(!cjq_parse_skip_ws(ps))) {
        ps->depth--;
        return false;
    }

    if (ps->p < ps->end && *ps->p == ']') {
        ps->p++;
        ps->depth--;
        *out = cjq_arr_new(ps->a, 0);
        if (CJQ_UNLIKELY(out->kind != CJQ_ARR)) {
            cjq_parse_set_err(ps, "out of memory");
            return false;
        }
        return true;
    }

    cjq_val_t arr = cjq_arr_new(ps->a, 4);
    if (CJQ_UNLIKELY(arr.kind != CJQ_ARR)) {
        ps->depth--;
        cjq_parse_set_err(ps, "out of memory");
        return false;
    }

    for (;;) {
        if (CJQ_UNLIKELY(ps->p >= ps->end)) {
            ps->depth--;
            cjq_parse_set_err(ps, "unterminated array");
            return false;
        }
        cjq_val_t elem;
        if (CJQ_UNLIKELY(!cjq_parse_value(ps, &elem))) {
            ps->depth--;
            return false;
        }
        if (CJQ_UNLIKELY(!cjq_arr_push(ps->a, arr, elem))) {
            ps->depth--;
            cjq_parse_set_err(ps, "out of memory");
            return false;
        }
        if (CJQ_UNLIKELY(!cjq_parse_skip_ws(ps))) {
            ps->depth--;
            return false;
        }
        if (CJQ_UNLIKELY(ps->p >= ps->end)) {
            ps->depth--;
            cjq_parse_set_err(ps, "unterminated array");
            return false;
        }
        char c = *ps->p;
        if (c == ',') {
            ps->p++;
            if (CJQ_UNLIKELY(!cjq_parse_skip_ws(ps))) {
                ps->depth--;
                return false;
            }
            if (CJQ_UNLIKELY(ps->p < ps->end && *ps->p == ']')) {
                if (ps->jsonc) {
                    ps->p++;
                    ps->depth--;
                    *out = arr;
                    return true;
                }
                ps->depth--;
                cjq_parse_set_err(ps, "trailing comma in array");
                return false;
            }
            continue;
        }
        if (CJQ_LIKELY(c == ']')) {
            ps->p++;
            ps->depth--;
            *out = arr;
            return true;
        }
        ps->depth--;
        cjq_parse_set_err(ps, "expected ',' or ']' in array");
        return false;
    }
}

static bool cjq_parse_object(cjq_parser_t *ps, cjq_val_t *out) {
    if (CJQ_UNLIKELY(ps->depth >= CJQ_MAX_DEPTH)) {
        cjq_parse_set_err(ps, "Exceeds depth limit for parsing");
        return false;
    }
    ps->depth++;
    ps->p++;
    if (CJQ_UNLIKELY(!cjq_parse_skip_ws(ps))) {
        ps->depth--;
        return false;
    }

    if (ps->p < ps->end && *ps->p == '}') {
        ps->p++;
        ps->depth--;
        *out = cjq_obj_new(ps->a, 0);
        if (CJQ_UNLIKELY(out->kind != CJQ_OBJ)) {
            cjq_parse_set_err(ps, "out of memory");
            return false;
        }
        return true;
    }

    cjq_val_t obj = cjq_obj_new(ps->a, 4);
    if (CJQ_UNLIKELY(obj.kind != CJQ_OBJ)) {
        ps->depth--;
        cjq_parse_set_err(ps, "out of memory");
        return false;
    }

    for (;;) {
        if (CJQ_UNLIKELY(ps->p >= ps->end || *ps->p != '"')) {
            ps->depth--;
            cjq_parse_set_err(ps, "expected string key in object");
            return false;
        }
        const char *kptr = nullptr;
        size_t klen = 0;
        if (CJQ_UNLIKELY(!cjq_parse_str_slice(ps, &kptr, &klen))) {
            ps->depth--;
            return false;
        }
        if (CJQ_UNLIKELY(!cjq_parse_skip_ws(ps))) {
            ps->depth--;
            return false;
        }
        if (CJQ_UNLIKELY(ps->p >= ps->end || *ps->p != ':')) {
            ps->depth--;
            cjq_parse_set_err(ps, "expected ':' after object key");
            return false;
        }
        ps->p++;
        if (CJQ_UNLIKELY(!cjq_parse_skip_ws(ps))) {
            ps->depth--;
            return false;
        }
        cjq_val_t val;
        if (CJQ_UNLIKELY(!cjq_parse_value(ps, &val))) {
            ps->depth--;
            return false;
        }
        if (CJQ_UNLIKELY(!cjq_obj_set(ps->a, obj, kptr, klen, val))) {
            ps->depth--;
            cjq_parse_set_err(ps, "out of memory");
            return false;
        }
        if (CJQ_UNLIKELY(!cjq_parse_skip_ws(ps))) {
            ps->depth--;
            return false;
        }
        if (CJQ_UNLIKELY(ps->p >= ps->end)) {
            ps->depth--;
            cjq_parse_set_err(ps, "unterminated object");
            return false;
        }
        char c = *ps->p;
        if (c == ',') {
            ps->p++;
            if (CJQ_UNLIKELY(!cjq_parse_skip_ws(ps))) {
                ps->depth--;
                return false;
            }
            if (CJQ_UNLIKELY(ps->p < ps->end && *ps->p == '}')) {
                if (ps->jsonc) {
                    ps->p++;
                    ps->depth--;
                    *out = obj;
                    return true;
                }
                ps->depth--;
                cjq_parse_set_err(ps, "trailing comma in object");
                return false;
            }
            continue;
        }
        if (CJQ_LIKELY(c == '}')) {
            ps->p++;
            ps->depth--;
            *out = obj;
            return true;
        }
        ps->depth--;
        cjq_parse_set_err(ps, "expected ',' or '}' in object");
        return false;
    }
}

static bool cjq_parse_scalar(cjq_parser_t *ps, cjq_val_t *out) {
    char c = *ps->p;
    switch (c) {
    case '"': {
        const char *sptr = nullptr;
        size_t slen = 0;
        if (CJQ_UNLIKELY(!cjq_parse_str_slice(ps, &sptr, &slen))) {
            return false;
        }
        *out = cjq_str_view(ps->a, sptr, slen);
        if (CJQ_UNLIKELY(out->kind != CJQ_STR)) {
            cjq_parse_set_err(ps, "out of memory");
            return false;
        }
        return true;
    }
    case 't':
        if (CJQ_LIKELY((size_t)(ps->end - ps->p) >= 4 && memcmp(ps->p, "true", 4) == 0)) {
            ps->p += 4;
            if (CJQ_UNLIKELY(ps->p < ps->end && cjq_parse_is_ident_u8((uint8_t)*ps->p))) {
                cjq_parse_set_err(ps, "invalid literal");
                return false;
            }
            *out = cjq_bool(true);
            return true;
        }
        cjq_parse_set_err(ps, "invalid literal");
        return false;
    case 'f':
        if (CJQ_LIKELY((size_t)(ps->end - ps->p) >= 5 && memcmp(ps->p, "false", 5) == 0)) {
            ps->p += 5;
            if (CJQ_UNLIKELY(ps->p < ps->end && cjq_parse_is_ident_u8((uint8_t)*ps->p))) {
                cjq_parse_set_err(ps, "invalid literal");
                return false;
            }
            *out = cjq_bool(false);
            return true;
        }
        cjq_parse_set_err(ps, "invalid literal");
        return false;
    case 'n':
        if (CJQ_LIKELY((size_t)(ps->end - ps->p) >= 4 && memcmp(ps->p, "null", 4) == 0)) {
            ps->p += 4;
            if (CJQ_UNLIKELY(ps->p < ps->end && cjq_parse_is_ident_u8((uint8_t)*ps->p))) {
                cjq_parse_set_err(ps, "invalid literal");
                return false;
            }
            *out = cjq_null();
            return true;
        }
        if ((size_t)(ps->end - ps->p) >= 3 && memcmp(ps->p, "nan", 3) == 0) {
            const char *tok_s = ps->p;
            ps->p += 3;
            if (ps->p < ps->end && cjq_parse_is_ident_u8((uint8_t)*ps->p)) {
                while (ps->p < ps->end && cjq_parse_is_ident_u8((uint8_t)*ps->p)) ps->p++;
                size_t tlen = (size_t)(ps->p - tok_s);
                if (ps->err_buf != nullptr && ps->err_cap > 0) {
                    snprintf(ps->err_buf, ps->err_cap,
                             "Invalid numeric literal at EOF at line 1, column %zu (while parsing '%.*s')",
                             tlen, (int)tlen, tok_s);
                }
                return false;
            }
            *out = cjq_num(ps->a, (double)NAN);
            return true;
        }
        cjq_parse_set_err(ps, "invalid literal");
        return false;
    case 'N':
        if ((size_t)(ps->end - ps->p) >= 3 && memcmp(ps->p, "NaN", 3) == 0) {
            const char *tok_s = ps->p;
            ps->p += 3;
            if (ps->p < ps->end && cjq_parse_is_ident_u8((uint8_t)*ps->p)) {
                while (ps->p < ps->end && cjq_parse_is_ident_u8((uint8_t)*ps->p)) ps->p++;
                size_t tlen = (size_t)(ps->p - tok_s);
                if (ps->err_buf != nullptr && ps->err_cap > 0) {
                    snprintf(ps->err_buf, ps->err_cap,
                             "Invalid numeric literal at EOF at line 1, column %zu (while parsing '%.*s')",
                             tlen, (int)tlen, tok_s);
                }
                return false;
            }
            *out = cjq_num(ps->a, (double)NAN);
            return true;
        }
        cjq_parse_set_err(ps, "invalid literal");
        return false;
    case 'I':
        if ((size_t)(ps->end - ps->p) >= 8 && memcmp(ps->p, "Infinity", 8) == 0) {
            ps->p += 8;
            if (ps->p < ps->end && cjq_parse_is_ident_u8((uint8_t)*ps->p)) {
                cjq_parse_set_err(ps, "invalid literal");
                return false;
            }
            *out = cjq_num(ps->a, (double)INFINITY);
            return true;
        }
        cjq_parse_set_err(ps, "invalid literal");
        return false;
    case '-':
        if ((size_t)(ps->end - ps->p) >= 4 &&
            (memcmp(ps->p, "-NaN", 4) == 0 || memcmp(ps->p, "-nan", 4) == 0)) {
            const char *tok_s = ps->p;
            ps->p += 4;
            if (ps->p < ps->end && cjq_parse_is_ident_u8((uint8_t)*ps->p)) {
                while (ps->p < ps->end && cjq_parse_is_ident_u8((uint8_t)*ps->p)) ps->p++;
                size_t tlen = (size_t)(ps->p - tok_s);
                if (ps->err_buf != nullptr && ps->err_cap > 0) {
                    snprintf(ps->err_buf, ps->err_cap,
                             "Invalid numeric literal at EOF at line 1, column %zu (while parsing '%.*s')",
                             tlen, (int)tlen, tok_s);
                }
                return false;
            }
            *out = cjq_num(ps->a, -(double)NAN);
            return true;
        }
        if ((size_t)(ps->end - ps->p) >= 9 && memcmp(ps->p, "-Infinity", 9) == 0) {
            ps->p += 9;
            if (ps->p < ps->end && cjq_parse_is_ident_u8((uint8_t)*ps->p)) {
                cjq_parse_set_err(ps, "invalid literal");
                return false;
            }
            *out = cjq_num(ps->a, -(double)INFINITY);
            return true;
        }
        return cjq_parse_number(ps, out);
    case '0':
    case '1':
    case '2':
    case '3':
    case '4':
    case '5':
    case '6':
    case '7':
    case '8':
    case '9':
        return cjq_parse_number(ps, out);
    default:
        cjq_parse_set_err(ps, "unexpected character in JSON");
        return false;
    }
}

static bool cjq_parse_value(cjq_parser_t *ps, cjq_val_t *out) {
    if (CJQ_UNLIKELY(ps->p >= ps->end)) {
        cjq_parse_set_err(ps, "unexpected end of JSON input");
        return false;
    }
    char c = *ps->p;
    if (c == '{') {
        return cjq_parse_object(ps, out);
    }
    if (c == '[') {
        return cjq_parse_array(ps, out);
    }
    return cjq_parse_scalar(ps, out);
}

// ============================================================================
// Stage-1 64-byte SIMD Structural Indexer + Iterative Stage-2 DOM Builder
// ============================================================================

static constexpr size_t CJQ_SIMD_PARSE_MIN_BYTES = 512;
static constexpr size_t CJQ_S1_CHUNK_MAX = 8192; // 128 x 64B SIMD blocks -> 16 KiB tokens (L1 hot)
static constexpr uint32_t CJQ_S2_FRAMES_INLINE = 64;
static constexpr uint32_t CJQ_S2_VALS_INLINE = 256;
static constexpr uint32_t CJQ_S2_KVS_INLINE = 128;

typedef struct {
    uint64_t bloom;
    uint32_t base;
    bool is_obj;
    bool maybe_dup;
} cjq_s2_frame_t;

typedef struct {
    cjq_arena_t *a;
    unsigned char *bump_cur;
    unsigned char *bump_end;

    const char *buf_cur;
    const char *buf_end;
    const char *chunk_base;
    const char *err_pos;
    char *err_buf;
    size_t err_cap;

    size_t next_chunk_bytes;
    const uint16_t *tok_p;
    const uint16_t *tok_end;
    cjq_s1_state_t s1;

    cjq_s2_frame_t *frames;
    uint32_t depth;
    uint32_t frame_cap;
    bool frames_heap;

    cjq_val_t *vals;
    uint32_t val_len;
    uint32_t val_cap;
    bool vals_heap;

    cjq_kv_t *kvs;
    uint32_t kv_len;
    uint32_t kv_cap;
    bool kvs_heap;

    uint16_t toks[CJQ_S1_CHUNK_MAX + 64];
    cjq_s2_frame_t frames_inline[CJQ_S2_FRAMES_INLINE];
    cjq_val_t vals_inline[CJQ_S2_VALS_INLINE];
    cjq_kv_t kvs_inline[CJQ_S2_KVS_INLINE];
} cjq_s2_t;

CJQ_INLINE bool cjq_s2_is_ws(uint8_t c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

CJQ_COLD static void cjq_s2_set_err(cjq_s2_t *s, const char *pos, const char *msg) {
    s->err_pos = pos;
    if (s->err_buf != nullptr && s->err_cap > 0) {
        snprintf(s->err_buf, s->err_cap, "%s", msg);
    }
}

CJQ_INLINE void cjq_s2_arena_sync_in(cjq_s2_t *s) {
    cjq_arena_block_t *b = s->a->head;
    if (b != nullptr) {
        size_t aligned = (b->used + 7u) & ~(size_t)7u;
        if (aligned <= b->cap) {
            s->bump_cur = b->data + aligned;
            s->bump_end = b->data + b->cap;
            return;
        }
    }
    s->bump_cur = nullptr;
    s->bump_end = nullptr;
}

CJQ_INLINE void cjq_s2_arena_sync_out(cjq_s2_t *s) {
    cjq_arena_block_t *b = s->a->head;
    if (b != nullptr && s->bump_cur != nullptr) {
        b->used = (size_t)(s->bump_cur - b->data);
    }
}

CJQ_NOINLINE static void *cjq_s2_alloc8_slow(cjq_s2_t *s, size_t size) {
    cjq_s2_arena_sync_out(s);
    void *ptr = cjq_arena_alloc_aligned(s->a, size, 8);
    cjq_s2_arena_sync_in(s);
    return ptr;
}

CJQ_INLINE void *cjq_s2_alloc8(cjq_s2_t *s, size_t size) {
    if (CJQ_LIKELY((size_t)(s->bump_end - s->bump_cur) >= size)) {
        void *ptr = s->bump_cur;
        s->bump_cur += size;
        return ptr;
    }
    return cjq_s2_alloc8_slow(s, size);
}

CJQ_NOINLINE static bool cjq_s2_refill(cjq_s2_t *s) {
    while (s->buf_cur < s->buf_end) {
        size_t rem = (size_t)(s->buf_end - s->buf_cur);
        size_t take = s->next_chunk_bytes;
        if (take > rem) {
            take = rem;
        }
        if (s->next_chunk_bytes < CJQ_S1_CHUNK_MAX) {
            size_t grown = s->next_chunk_bytes * 4u;
            s->next_chunk_bytes = grown < CJQ_S1_CHUNK_MAX ? grown : CJQ_S1_CHUNK_MAX;
        }
        s->chunk_base = s->buf_cur;
        uint32_t n = cjq_simd_index_chunk(s->buf_cur, take, s->toks, &s->s1);
        s->buf_cur += take;
        if (n > 0) {
            s->tok_p = s->toks;
            s->tok_end = s->toks + n;
            return true;
        }
    }
    s->tok_p = s->toks;
    s->tok_end = s->toks;
    return false;
}

CJQ_NOINLINE static bool cjq_s2_grow_frames(cjq_s2_t *s) {
    uint32_t new_cap = s->frame_cap * 2u;
    if (new_cap > CJQ_MAX_DEPTH) {
        new_cap = CJQ_MAX_DEPTH;
    }
    if (new_cap <= s->frame_cap) {
        return false;
    }
    cjq_s2_frame_t *nf = nullptr;
    if (s->frames_heap) {
        nf = (cjq_s2_frame_t *)realloc(s->frames, (size_t)new_cap * sizeof(cjq_s2_frame_t));
        if (nf == nullptr) {
            return false;
        }
    } else {
        nf = (cjq_s2_frame_t *)malloc((size_t)new_cap * sizeof(cjq_s2_frame_t));
        if (nf == nullptr) {
            return false;
        }
        memcpy(nf, s->frames, (size_t)s->depth * sizeof(cjq_s2_frame_t));
        s->frames_heap = true;
    }
    s->frames = nf;
    s->frame_cap = new_cap;
    return true;
}

CJQ_NOINLINE static bool cjq_s2_grow_vals(cjq_s2_t *s) {
    uint32_t new_cap = 0;
    if (ckd_mul(&new_cap, s->val_cap, (uint32_t)2)) {
        return false;
    }
    size_t bytes = 0;
    if (ckd_mul(&bytes, (size_t)new_cap, sizeof(cjq_val_t))) {
        return false;
    }
    cjq_val_t *nv = nullptr;
    if (s->vals_heap) {
        nv = (cjq_val_t *)realloc(s->vals, bytes);
        if (nv == nullptr) {
            return false;
        }
    } else {
        nv = (cjq_val_t *)malloc(bytes);
        if (nv == nullptr) {
            return false;
        }
        memcpy(nv, s->vals, (size_t)s->val_len * sizeof(cjq_val_t));
        s->vals_heap = true;
    }
    s->vals = nv;
    s->val_cap = new_cap;
    return true;
}

CJQ_NOINLINE static bool cjq_s2_grow_kvs(cjq_s2_t *s) {
    uint32_t new_cap = 0;
    if (ckd_mul(&new_cap, s->kv_cap, (uint32_t)2)) {
        return false;
    }
    size_t bytes = 0;
    if (ckd_mul(&bytes, (size_t)new_cap, sizeof(cjq_kv_t))) {
        return false;
    }
    cjq_kv_t *nk = nullptr;
    if (s->kvs_heap) {
        nk = (cjq_kv_t *)realloc(s->kvs, bytes);
        if (nk == nullptr) {
            return false;
        }
    } else {
        nk = (cjq_kv_t *)malloc(bytes);
        if (nk == nullptr) {
            return false;
        }
        memcpy(nk, s->kvs, (size_t)s->kv_len * sizeof(cjq_kv_t));
        s->kvs_heap = true;
    }
    s->kvs = nk;
    s->kv_cap = new_cap;
    return true;
}

CJQ_NOINLINE static bool cjq_s2_parse_str_slow(cjq_s2_t *s, const char *open_ptr,
                                               const char *close_ptr, bool had_close,
                                               const char **out_ptr, size_t *out_len) {
    cjq_s2_arena_sync_out(s);
    cjq_parser_t tmp = {
        .a = s->a,
        .p = open_ptr,
        .end = s->buf_end,
        .err_buf = s->err_buf,
        .err_cap = s->err_cap,
        .depth = s->depth,
    };
    const char *start = open_ptr + 1;
    const char *hit = cjq_simd_scan_str(start, s->buf_end);
    bool ok = cjq_parse_str_escaped_ex(&tmp, start, hit, false, out_ptr, out_len);
    cjq_s2_arena_sync_in(s);
    if (CJQ_UNLIKELY(!ok)) {
        s->err_pos = tmp.p;
        return false;
    }
    if (CJQ_UNLIKELY(!had_close || tmp.p != close_ptr + 1)) {
        cjq_s2_set_err(s, tmp.p, "unterminated string");
        return false;
    }
    return true;
}

CJQ_NOINLINE static bool cjq_s2_parse_double_slow(cjq_s2_t *s, const char *start, size_t raw_len,
                                                  cjq_val_t *out) {
    cjq_s2_arena_sync_out(s);
    cjq_parser_t tmp = {
        .a = s->a,
        .p = start + raw_len,
        .end = s->buf_end,
        .err_buf = s->err_buf,
        .err_cap = s->err_cap,
        .depth = s->depth,
    };
    bool ok = cjq_parse_double_leaf(&tmp, start, raw_len, out);
    cjq_s2_arena_sync_in(s);
    if (!ok) {
        s->err_pos = tmp.p;
    }
    return ok;
}

CJQ_NOINLINE static bool cjq_s2_parse_literal_rare(cjq_s2_t *s, const char *p,
                                                   const char *next_ptr, cjq_val_t *out) {
    const char *end = s->buf_end;
    const char *after = nullptr;
    double d = 0.0;
    char c = *p;

    if (c == 'n' || c == 'N') {
        if ((size_t)(end - p) >= 3 && (memcmp(p, "nan", 3) == 0 || memcmp(p, "NaN", 3) == 0)) {
            after = p + 3;
            if (after < end && cjq_parse_is_ident_u8((uint8_t)*after)) {
                while (after < end && cjq_parse_is_ident_u8((uint8_t)*after)) {
                    after++;
                }
                size_t tlen = (size_t)(after - p);
                s->err_pos = after;
                if (s->err_buf != nullptr && s->err_cap > 0) {
                    snprintf(s->err_buf, s->err_cap,
                             "Invalid numeric literal at EOF at line 1, column %zu (while parsing '%.*s')",
                             tlen, (int)tlen, p);
                }
                return false;
            }
            d = (double)NAN;
        } else {
            cjq_s2_set_err(s, p, "invalid literal");
            return false;
        }
    } else if (c == 'I') {
        if ((size_t)(end - p) >= 8 && memcmp(p, "Infinity", 8) == 0) {
            after = p + 8;
            if (after < end && cjq_parse_is_ident_u8((uint8_t)*after)) {
                cjq_s2_set_err(s, after, "invalid literal");
                return false;
            }
            d = (double)INFINITY;
        } else {
            cjq_s2_set_err(s, p, "invalid literal");
            return false;
        }
    } else if (c == '-') {
        if ((size_t)(end - p) >= 4 &&
            (memcmp(p, "-NaN", 4) == 0 || memcmp(p, "-nan", 4) == 0)) {
            after = p + 4;
            if (after < end && cjq_parse_is_ident_u8((uint8_t)*after)) {
                while (after < end && cjq_parse_is_ident_u8((uint8_t)*after)) {
                    after++;
                }
                size_t tlen = (size_t)(after - p);
                s->err_pos = after;
                if (s->err_buf != nullptr && s->err_cap > 0) {
                    snprintf(s->err_buf, s->err_cap,
                             "Invalid numeric literal at EOF at line 1, column %zu (while parsing '%.*s')",
                             tlen, (int)tlen, p);
                }
                return false;
            }
            d = -(double)NAN;
        } else if ((size_t)(end - p) >= 9 && memcmp(p, "-Infinity", 9) == 0) {
            after = p + 9;
            if (after < end && cjq_parse_is_ident_u8((uint8_t)*after)) {
                cjq_s2_set_err(s, after, "invalid literal");
                return false;
            }
            d = -(double)INFINITY;
        } else {
            cjq_s2_set_err(s, p + 1, "invalid number");
            return false;
        }
    } else {
        cjq_s2_set_err(s, p, "unexpected character in JSON");
        return false;
    }

    if (CJQ_UNLIKELY(after != next_ptr && (after >= end || !cjq_s2_is_ws((uint8_t)*after)))) {
        cjq_s2_set_err(s, after, "expected ',' or closing delimiter");
        return false;
    }
    cjq_num_t *num = (cjq_num_t *)cjq_s2_alloc8(s, sizeof(cjq_num_t));
    if (CJQ_UNLIKELY(num == nullptr)) {
        cjq_s2_set_err(s, after, "out of memory");
        return false;
    }
    num->d = d;
    num->raw = nullptr;
    num->raw_len = 0;
    *out = (cjq_val_t){.kind = CJQ_NUM, .u.num = num};
    return true;
}

CJQ_NOINLINE static bool cjq_s2_finalize_obj_large(cjq_s2_t *s, const cjq_kv_t *src, uint32_t n,
                                                   cjq_val_t *out) {
    uint32_t table_size = 32u;
    while (table_size < n * 2u) {
        uint32_t doubled = table_size * 2u;
        if (CJQ_UNLIKELY(doubled <= table_size)) {
            cjq_s2_set_err(s, s->buf_cur, "out of memory");
            return false;
        }
        table_size = doubled;
    }

    size_t kv_bytes = 0;
    size_t obj_total = 0;
    size_t idx_bytes = 0;
    if (CJQ_UNLIKELY(ckd_mul(&kv_bytes, (size_t)n, sizeof(cjq_kv_t)) ||
                     ckd_add(&obj_total, sizeof(cjq_obj_t), kv_bytes) ||
                     ckd_mul(&idx_bytes, (size_t)table_size, sizeof(int32_t)))) {
        cjq_s2_set_err(s, s->buf_cur, "out of memory");
        return false;
    }
    size_t idx_alloc = (idx_bytes + 7u) & ~(size_t)7u;
    size_t grand_total = 0;
    if (CJQ_UNLIKELY(ckd_add(&grand_total, obj_total, idx_alloc))) {
        cjq_s2_set_err(s, s->buf_cur, "out of memory");
        return false;
    }

    unsigned char *mem = (unsigned char *)cjq_s2_alloc8(s, grand_total);
    if (CJQ_UNLIKELY(mem == nullptr)) {
        cjq_s2_set_err(s, s->buf_cur, "out of memory");
        return false;
    }
    cjq_obj_t *o = (cjq_obj_t *)mem;
    cjq_kv_t *pairs = (cjq_kv_t *)(mem + sizeof(cjq_obj_t));
    int32_t *idx = (int32_t *)(mem + obj_total);
    memset(idx, 0xFF, idx_bytes);

    uint32_t mask = table_size - 1u;
    uint32_t out_len = 0;
    for (uint32_t i = 0; i < n; ++i) {
        cjq_kv_t kv = src[i];
        uint32_t kh = cjq_key_hash32(kv.key, kv.key_len);
        kv.key_hash = kh;
        uint32_t slot = kh & mask;
        for (;;) {
            int32_t pi = idx[slot];
            if (pi < 0) {
                idx[slot] = (int32_t)out_len;
                pairs[out_len++] = kv;
                break;
            }
            cjq_kv_t *ex = &pairs[(uint32_t)pi];
            if (CJQ_UNLIKELY(ex->key_hash == kh && ex->key_len == kv.key_len &&
                             (kv.key_len == 0 || memcmp(ex->key, kv.key, kv.key_len) == 0))) {
                ex->val = kv.val;
                break;
            }
            slot = (slot + 1u) & mask;
        }
    }

    o->pairs = pairs;
    o->len = out_len;
    o->cap = n;
    o->index = idx;
    o->index_mask = mask;
    *out = (cjq_val_t){.kind = CJQ_OBJ, .u.obj = o};
    return true;
}

CJQ_NOINLINE static cjq_parse_status_t cjq_json_parse_simd(cjq_arena_t *a, const char **pos,
                                                           const char *end, cjq_val_t *out,
                                                           char *err_buf, size_t err_cap) {
    cjq_s2_t s;
    s.a = a;
    s.buf_cur = *pos;
    s.buf_end = end;
    s.chunk_base = *pos;
    s.err_pos = *pos;
    s.err_buf = err_buf;
    s.err_cap = err_cap;
    s.next_chunk_bytes = 256u; // adaptive: 256 -> 1024 -> 4096 -> 8192 (zero NDJSON over-scan!)
    s.tok_p = s.toks;
    s.tok_end = s.toks;
    s.s1 = (cjq_s1_state_t){
        .prev_in_str = 0,
        .prev_esc = 0,
        .prev_delim = 1,
        .cur_str_special = false,
    };

    s.frames = s.frames_inline;
    s.depth = 0;
    s.frame_cap = CJQ_S2_FRAMES_INLINE;
    s.frames_heap = false;

    s.vals = s.vals_inline;
    s.val_len = 0;
    s.val_cap = CJQ_S2_VALS_INLINE;
    s.vals_heap = false;

    s.kvs = s.kvs_inline;
    s.kv_len = 0;
    s.kv_cap = CJQ_S2_KVS_INLINE;
    s.kvs_heap = false;

    cjq_s2_arena_sync_in(&s);

    // Pin hot state in local CPU registers (avoid reloading across cold slow-path calls)
    const uint16_t *tok_p = s.tok_p;
    const uint16_t *tok_end = s.tok_end;
    const char *chunk_base = s.chunk_base;
    unsigned char *bump_cur = s.bump_cur;
    unsigned char *bump_end = s.bump_end;

    cjq_s2_frame_t *frames = s.frames;
    uint32_t depth = 0;
    uint32_t frame_cap = CJQ_S2_FRAMES_INLINE;

    cjq_val_t *vals = s.vals;
    uint32_t val_len = 0;
    uint32_t val_cap = CJQ_S2_VALS_INLINE;

    cjq_kv_t *kvs = s.kvs;
    uint32_t kv_len = 0;
    uint32_t kv_cap = CJQ_S2_KVS_INLINE;

#define S2_REFILL_OR_FAIL(eof_msg)                                                                 \
    do {                                                                                           \
        if (CJQ_UNLIKELY(tok_p >= tok_end)) {                                                      \
            if (!cjq_s2_refill(&s)) {                                                              \
                cjq_s2_set_err(&s, end, (eof_msg));                                                \
                goto done;                                                                         \
            }                                                                                      \
            tok_p = s.tok_p;                                                                       \
            tok_end = s.tok_end;                                                                   \
            chunk_base = s.chunk_base;                                                             \
        }                                                                                          \
    } while (0)

#define S2_ALLOC8(dst_ptr, bytes_expr, err_p)                                                      \
    do {                                                                                           \
        size_t _sz = (bytes_expr);                                                                 \
        if (CJQ_LIKELY((size_t)(bump_end - bump_cur) >= _sz)) {                                    \
            (dst_ptr) = (void *)bump_cur;                                                          \
            bump_cur += _sz;                                                                       \
        } else {                                                                                   \
            s.bump_cur = bump_cur;                                                                 \
            s.bump_end = bump_end;                                                                 \
            (dst_ptr) = cjq_s2_alloc8_slow(&s, _sz);                                               \
            bump_cur = s.bump_cur;                                                                 \
            bump_end = s.bump_end;                                                                 \
            if (CJQ_UNLIKELY((dst_ptr) == nullptr)) {                                              \
                cjq_s2_set_err(&s, (err_p), "out of memory");                                      \
                goto done;                                                                         \
            }                                                                                      \
        }                                                                                          \
    } while (0)

    cjq_parse_status_t status = CJQ_PARSE_ERR;
    const char *last_close = *pos;
    cjq_val_t cur_val = cjq_null();

    // Consume opening '{' or '[' token (caller guarantees *pos points to '{' or '[')
    S2_REFILL_OR_FAIL("unexpected end of JSON input");
    const char *tp = chunk_base + ((*tok_p++) & CJQ_S1_TOK_OFF_MASK);
    if (*tp == '{') {
        frames[depth++] = (cjq_s2_frame_t){.bloom = 0, .base = 0, .is_obj = true, .maybe_dup = false};
        goto obj_first_key;
    }
    frames[depth++] = (cjq_s2_frame_t){.bloom = 0, .base = 0, .is_obj = false, .maybe_dup = false};
    goto arr_first_elem;

obj_first_key:
    S2_REFILL_OR_FAIL("unterminated object");
    tp = chunk_base + ((*tok_p++) & CJQ_S1_TOK_OFF_MASK);
    if (*tp == '}') {
        last_close = tp;
        depth--;
        cjq_obj_t *eo = nullptr;
        S2_ALLOC8(eo, sizeof(cjq_obj_t), tp);
        eo->pairs = nullptr;
        eo->len = 0;
        eo->cap = 0;
        eo->index = nullptr;
        eo->index_mask = 0;
        cur_val = (cjq_val_t){.kind = CJQ_OBJ, .u.obj = eo};
        goto after_value;
    }
    goto obj_parse_key;

obj_next_key:
    S2_REFILL_OR_FAIL("unterminated object");
    tp = chunk_base + ((*tok_p++) & CJQ_S1_TOK_OFF_MASK);
    if (CJQ_UNLIKELY(*tp == '}')) {
        cjq_s2_set_err(&s, tp, "trailing comma in object");
        goto done;
    }

obj_parse_key: {
    if (CJQ_UNLIKELY(*tp != '"')) {
        cjq_s2_set_err(&s, tp, "expected string key in object");
        goto done;
    }
    const char *kptr = nullptr;
    size_t klen = 0;
    const char *vp = nullptr;

    // Ultra-hot batched path: close_q, ':', and val_tok all already in current L1 token buffer!
    if (CJQ_LIKELY(tok_p + 3 <= tok_end)) {
        uint16_t r_close = tok_p[0];
        uint16_t r_colon = tok_p[1];
        uint16_t r_val = tok_p[2];
        if (CJQ_LIKELY((r_close & CJQ_S1_TOK_STR_SPECIAL) == 0 &&
                       chunk_base[r_colon & CJQ_S1_TOK_OFF_MASK] == ':')) {
            tok_p += 3;
            kptr = tp + 1;
            klen = (size_t)((chunk_base + r_close) - kptr);
            vp = chunk_base + (r_val & CJQ_S1_TOK_OFF_MASK);
            goto obj_key_ready;
        }
    }

    // General path across chunk boundary or escaped key
    {
        bool had_close = true;
        uint16_t close_raw = 0;
        const char *close_ptr = nullptr;
        if (CJQ_UNLIKELY(tok_p >= tok_end)) {
            if (!cjq_s2_refill(&s)) {
                had_close = false;
            } else {
                tok_p = s.tok_p;
                tok_end = s.tok_end;
                chunk_base = s.chunk_base;
            }
        }
        if (had_close) {
            close_raw = *tok_p++;
            close_ptr = chunk_base + (close_raw & CJQ_S1_TOK_OFF_MASK);
        }
        if (CJQ_LIKELY(had_close && (close_raw & CJQ_S1_TOK_STR_SPECIAL) == 0)) {
            kptr = tp + 1;
            klen = (size_t)(close_ptr - kptr);
        } else {
            s.bump_cur = bump_cur;
            s.bump_end = bump_end;
            s.depth = depth;
            if (!cjq_s2_parse_str_slow(&s, tp, close_ptr, had_close, &kptr, &klen)) {
                goto done;
            }
            bump_cur = s.bump_cur;
            bump_end = s.bump_end;
        }
        S2_REFILL_OR_FAIL("expected ':' after object key");
        const char *colon_p = chunk_base + ((*tok_p++) & CJQ_S1_TOK_OFF_MASK);
        if (CJQ_UNLIKELY(*colon_p != ':')) {
            cjq_s2_set_err(&s, colon_p, "expected ':' after object key");
            goto done;
        }
        S2_REFILL_OR_FAIL("unexpected end of JSON input");
        vp = chunk_base + ((*tok_p++) & CJQ_S1_TOK_OFF_MASK);
    }

obj_key_ready:
    if (CJQ_UNLIKELY(kv_len == kv_cap)) {
        s.kv_len = kv_len;
        s.kv_cap = kv_cap;
        if (!cjq_s2_grow_kvs(&s)) {
            cjq_s2_set_err(&s, tp, "out of memory");
            goto done;
        }
        kvs = s.kvs;
        kv_cap = s.kv_cap;
    }
    {
        // Update 64-bit Bloom filter on the current object frame (zero work at '}' if unique!)
        cjq_s2_frame_t *of = &frames[depth - 1];
        uint32_t sig = (uint32_t)klen * 17u +
                       (klen != 0 ? (uint32_t)(uint8_t)kptr[0] +
                                        (uint32_t)(uint8_t)kptr[klen - 1] * 3u
                                  : 0u);
        uint64_t bbit = 1ULL << (sig & 63u);
        if (CJQ_UNLIKELY((of->bloom & bbit) != 0)) {
            of->maybe_dup = true;
        }
        of->bloom |= bbit;
    }

    // Ultra-hot inline fast path for `"key": "unescaped_str" , / }` (no jump through parse_val/after_value!)
    if (*vp == '"' && CJQ_LIKELY(tok_p + 2 <= tok_end && (*tok_p & CJQ_S1_TOK_STR_SPECIAL) == 0)) {
        const char *vclose = chunk_base + tok_p[0];
        const char *vsep = chunk_base + (tok_p[1] & CJQ_S1_TOK_OFF_MASK);
        tok_p += 2;
        cjq_str_t *st = nullptr;
        S2_ALLOC8(st, sizeof(cjq_str_t), vp);
        st->ptr = vp + 1;
        st->len = (uint32_t)(vclose - (vp + 1));
        st->hash = 0;
        kvs[kv_len++] = (cjq_kv_t){
            .key = kptr,
            .key_len = (uint32_t)klen,
            .key_hash = 0,
            .val = (cjq_val_t){.kind = CJQ_STR, .u.str = st},
        };
        if (*vsep == ',') {
            if (CJQ_LIKELY(tok_p < tok_end)) {
                tp = chunk_base + ((*tok_p++) & CJQ_S1_TOK_OFF_MASK);
                if (CJQ_LIKELY(*tp == '"')) {
                    goto obj_parse_key;
                }
                if (*tp == '}') {
                    cjq_s2_set_err(&s, tp, "trailing comma in object");
                    goto done;
                }
                cjq_s2_set_err(&s, tp, "expected string key in object");
                goto done;
            }
            goto obj_next_key;
        }
        if (CJQ_LIKELY(*vsep == '}')) {
            last_close = vsep;
            goto obj_close_direct;
        }
        cjq_s2_set_err(&s, vsep, "expected ',' or '}' in object");
        goto done;
    }

    // Ultra-hot inline fast path for `"key": <uint64> , / }`
    if ((unsigned)(uint8_t)(*vp - '0') <= 9u && CJQ_LIKELY(tok_p < tok_end)) {
        const char *vsep = chunk_base + ((*tok_p) & CJQ_S1_TOK_OFF_MASK);
        const char *np = vp;
        uint64_t uval = 0;
        bool int_ok = true;
        if (*np == '0') {
            np++;
            if (CJQ_UNLIKELY(np < end && (unsigned)(uint8_t)(*np - '0') <= 9u)) {
                int_ok = false;
            }
        } else {
            uval = (uint64_t)(*np - '0');
            np++;
            while (np < end) {
                unsigned d = (unsigned)(uint8_t)(*np - '0');
                if (d > 9u) {
                    break;
                }
                if (CJQ_UNLIKELY(uval > 922337203685477580ULL ||
                                 (uval == 922337203685477580ULL && d > 7u))) {
                    int_ok = false;
                    break;
                }
                uval = uval * 10ULL + d;
                np++;
            }
        }
        if (CJQ_LIKELY(int_ok && (np == vsep || (np < vsep && cjq_s2_is_ws((uint8_t)*np))))) {
            if (CJQ_UNLIKELY(np < vsep)) {
                while (np < vsep && cjq_s2_is_ws((uint8_t)*np)) {
                    np++;
                }
            }
            if (CJQ_LIKELY(np == vsep)) {
                tok_p++;
                kvs[kv_len++] = (cjq_kv_t){
                    .key = kptr,
                    .key_len = (uint32_t)klen,
                    .key_hash = 0,
                    .val = cjq_int((int64_t)uval),
                };
                if (*vsep == ',') {
                    if (CJQ_LIKELY(tok_p < tok_end)) {
                        tp = chunk_base + ((*tok_p++) & CJQ_S1_TOK_OFF_MASK);
                        if (CJQ_LIKELY(*tp == '"')) {
                            goto obj_parse_key;
                        }
                        if (*tp == '}') {
                            cjq_s2_set_err(&s, tp, "trailing comma in object");
                            goto done;
                        }
                        cjq_s2_set_err(&s, tp, "expected string key in object");
                        goto done;
                    }
                    goto obj_next_key;
                }
                if (CJQ_LIKELY(*vsep == '}')) {
                    last_close = vsep;
                    goto obj_close_direct;
                }
                cjq_s2_set_err(&s, vsep, "expected ',' or '}' in object");
                goto done;
            }
        }
    }

    // Ultra-hot inline fast path for `"key": true / false , / }`
    if ((*vp == 't' || *vp == 'f') && CJQ_LIKELY(tok_p < tok_end)) {
        const char *vsep = chunk_base + ((*tok_p) & CJQ_S1_TOK_OFF_MASK);
        bool is_true = (*vp == 't');
        size_t lit_len = is_true ? 4u : 5u;
        if (CJQ_LIKELY((size_t)(vsep - vp) >= lit_len &&
                       memcmp(vp, is_true ? "true" : "false", lit_len) == 0)) {
            const char *np = vp + lit_len;
            while (np < vsep && cjq_s2_is_ws((uint8_t)*np)) {
                np++;
            }
            if (CJQ_LIKELY(np == vsep)) {
                tok_p++;
                kvs[kv_len++] = (cjq_kv_t){
                    .key = kptr,
                    .key_len = (uint32_t)klen,
                    .key_hash = 0,
                    .val = cjq_bool(is_true),
                };
                if (*vsep == ',') {
                    if (CJQ_LIKELY(tok_p < tok_end)) {
                        tp = chunk_base + ((*tok_p++) & CJQ_S1_TOK_OFF_MASK);
                        if (CJQ_LIKELY(*tp == '"')) {
                            goto obj_parse_key;
                        }
                        if (*tp == '}') {
                            cjq_s2_set_err(&s, tp, "trailing comma in object");
                            goto done;
                        }
                        cjq_s2_set_err(&s, tp, "expected string key in object");
                        goto done;
                    }
                    goto obj_next_key;
                }
                if (CJQ_LIKELY(*vsep == '}')) {
                    last_close = vsep;
                    goto obj_close_direct;
                }
                cjq_s2_set_err(&s, vsep, "expected ',' or '}' in object");
                goto done;
            }
        }
    }

    // key_hash stays 0 (lazy) for small objects (<16 keys); computed only if >=16 keys!
    kvs[kv_len++] = (cjq_kv_t){
        .key = kptr,
        .key_len = (uint32_t)klen,
        .key_hash = 0,
        .val = cjq_null(),
    };
    tp = vp;
    goto parse_val;
}

arr_first_elem:
    S2_REFILL_OR_FAIL("unterminated array");
    tp = chunk_base + ((*tok_p++) & CJQ_S1_TOK_OFF_MASK);
    if (*tp == ']') {
        last_close = tp;
        depth--;
        cjq_arr_t *ea = nullptr;
        S2_ALLOC8(ea, sizeof(cjq_arr_t), tp);
        ea->items = nullptr;
        ea->len = 0;
        ea->cap = 0;
        cur_val = (cjq_val_t){.kind = CJQ_ARR, .u.arr = ea};
        goto after_value;
    }
    goto parse_val;

arr_next_elem:
    S2_REFILL_OR_FAIL("unterminated array");
    tp = chunk_base + ((*tok_p++) & CJQ_S1_TOK_OFF_MASK);
    if (CJQ_UNLIKELY(*tp == ']')) {
        cjq_s2_set_err(&s, tp, "trailing comma in array");
        goto done;
    }

parse_val: {
    char vc = *tp;
    if (vc == '"') {
        const char *sptr = nullptr;
        size_t slen = 0;
        if (CJQ_LIKELY(tok_p < tok_end && (*tok_p & CJQ_S1_TOK_STR_SPECIAL) == 0)) {
            const char *close_ptr = chunk_base + (*tok_p++);
            sptr = tp + 1;
            slen = (size_t)(close_ptr - sptr);
        } else {
            bool had_close = true;
            uint16_t close_raw = 0;
            const char *close_ptr = nullptr;
            if (tok_p >= tok_end) {
                if (!cjq_s2_refill(&s)) {
                    had_close = false;
                } else {
                    tok_p = s.tok_p;
                    tok_end = s.tok_end;
                    chunk_base = s.chunk_base;
                }
            }
            if (had_close) {
                close_raw = *tok_p++;
                close_ptr = chunk_base + (close_raw & CJQ_S1_TOK_OFF_MASK);
            }
            if (CJQ_LIKELY(had_close && (close_raw & CJQ_S1_TOK_STR_SPECIAL) == 0)) {
                sptr = tp + 1;
                slen = (size_t)(close_ptr - sptr);
            } else {
                s.bump_cur = bump_cur;
                s.bump_end = bump_end;
                s.depth = depth;
                if (!cjq_s2_parse_str_slow(&s, tp, close_ptr, had_close, &sptr, &slen)) {
                    goto done;
                }
                bump_cur = s.bump_cur;
                bump_end = s.bump_end;
            }
        }
        cjq_str_t *st = nullptr;
        S2_ALLOC8(st, sizeof(cjq_str_t), tp);
        st->ptr = sptr;
        st->len = (uint32_t)slen;
        st->hash = 0;
        cur_val = (cjq_val_t){.kind = CJQ_STR, .u.str = st};
        goto after_value;
    }
    if (vc == '{') {
        if (CJQ_UNLIKELY(depth >= CJQ_MAX_DEPTH)) {
            cjq_s2_set_err(&s, tp, "Exceeds depth limit for parsing");
            goto done;
        }
        if (CJQ_UNLIKELY(depth == frame_cap)) {
            s.depth = depth;
            s.frame_cap = frame_cap;
            if (!cjq_s2_grow_frames(&s)) {
                cjq_s2_set_err(&s, tp, "out of memory");
                goto done;
            }
            frames = s.frames;
            frame_cap = s.frame_cap;
        }
        frames[depth++] = (cjq_s2_frame_t){.bloom = 0, .base = kv_len, .is_obj = true, .maybe_dup = false};
        goto obj_first_key;
    }
    if (vc == '[') {
        if (CJQ_UNLIKELY(depth >= CJQ_MAX_DEPTH)) {
            cjq_s2_set_err(&s, tp, "Exceeds depth limit for parsing");
            goto done;
        }
        if (CJQ_UNLIKELY(depth == frame_cap)) {
            s.depth = depth;
            s.frame_cap = frame_cap;
            if (!cjq_s2_grow_frames(&s)) {
                cjq_s2_set_err(&s, tp, "out of memory");
                goto done;
            }
            frames = s.frames;
            frame_cap = s.frame_cap;
        }
        frames[depth++] = (cjq_s2_frame_t){.bloom = 0, .base = val_len, .is_obj = false, .maybe_dup = false};
        goto arr_first_elem;
    }

    // Peek next structural token boundary for scalar validation
    const char *next_ptr = end;
    if (CJQ_LIKELY(tok_p < tok_end)) {
        next_ptr = chunk_base + ((*tok_p) & CJQ_S1_TOK_OFF_MASK);
    } else if (cjq_s2_refill(&s)) {
        tok_p = s.tok_p;
        tok_end = s.tok_end;
        chunk_base = s.chunk_base;
        next_ptr = chunk_base + ((*tok_p) & CJQ_S1_TOK_OFF_MASK);
    }

    // Inline fast number parser (int64 + Clinger IEEE-754 double fast path)
    if ((unsigned)(uint8_t)(vc - '0') <= 9u ||
        (vc == '-' && tp + 1 < end && (unsigned)(uint8_t)(tp[1] - '0') <= 9u)) {
        const char *p = tp;
        bool neg = (vc == '-');
        if (neg) {
            p++;
        }
        uint64_t uval = 0;
        bool overflow = false;
        if (*p == '0') {
            p++;
            if (CJQ_UNLIKELY(p < end && (unsigned)(uint8_t)(*p - '0') <= 9u)) {
                cjq_s2_set_err(&s, p, "leading zeros are not allowed in JSON numbers");
                goto done;
            }
        } else {
            uval = (uint64_t)(*p - '0');
            p++;
            while (p < end) {
                unsigned d = (unsigned)(uint8_t)(*p - '0');
                if (d > 9u) {
                    break;
                }
                if (CJQ_LIKELY(uval <= 1844674407370955160ULL)) {
                    uval = uval * 10ULL + d;
                } else if (!overflow) {
                    uint64_t tmp = 0;
                    if (ckd_mul(&tmp, uval, (uint64_t)10) || ckd_add(&uval, tmp, (uint64_t)d)) {
                        overflow = true;
                    }
                }
                p++;
            }
        }

        // Ultra-hot integer fast path: stops right at next_ptr (',' / '}' / ']') or whitespace
        if (CJQ_LIKELY(p == next_ptr || (p < end && cjq_s2_is_ws((uint8_t)*p)))) {
            if (CJQ_LIKELY(!overflow)) {
                if (!neg) {
                    if (CJQ_LIKELY(uval <= (uint64_t)INT64_MAX)) {
                        cur_val = cjq_int((int64_t)uval);
                        goto after_value;
                    }
                } else if (uval != 0) {
                    if (uval <= (uint64_t)INT64_MAX) {
                        cur_val = cjq_int(-(int64_t)uval);
                        goto after_value;
                    }
                    if (uval == (uint64_t)INT64_MAX + 1ULL) {
                        cur_val = cjq_int(INT64_MIN);
                        goto after_value;
                    }
                } else {
                    cjq_num_t *num = nullptr;
                    S2_ALLOC8(num, sizeof(cjq_num_t), tp);
                    num->d = -0.0;
                    num->raw = tp;
                    num->raw_len = (uint32_t)(p - tp);
                    cur_val = (cjq_val_t){.kind = CJQ_NUM, .u.num = num};
                    goto after_value;
                }
            }
            s.bump_cur = bump_cur;
            s.bump_end = bump_end;
            s.depth = depth;
            if (!cjq_s2_parse_double_slow(&s, tp, (size_t)(p - tp), &cur_val)) {
                goto done;
            }
            bump_cur = s.bump_cur;
            bump_end = s.bump_end;
            goto after_value;
        }

        // Fractional / exponent number path
        int64_t frac_digits = 0;
        bool float_sig_ok = !overflow && (uval <= 9007199254740991ULL);
        if (p < end && *p == '.') {
            p++;
            if (CJQ_UNLIKELY(p >= end || (unsigned)(uint8_t)(*p - '0') > 9u)) {
                cjq_s2_set_err(&s, p, "expected digit after decimal point");
                goto done;
            }
            do {
                unsigned d = (unsigned)(uint8_t)(*p - '0');
                if (float_sig_ok) {
                    if (uval <= 900719925474098ULL) {
                        uval = uval * 10ULL + d;
                    } else if (uval == 900719925474099ULL && d <= 1u) {
                        uval = uval * 10ULL + d;
                    } else {
                        float_sig_ok = false;
                    }
                }
                frac_digits++;
                p++;
            } while (p < end && (unsigned)(uint8_t)(*p - '0') <= 9u);
        }

        int64_t exp_val = 0;
        if (p < end && (*p == 'e' || *p == 'E')) {
            p++;
            bool exp_neg = false;
            if (p < end && (*p == '+' || *p == '-')) {
                exp_neg = (*p == '-');
                p++;
            }
            if (CJQ_UNLIKELY(p >= end || (unsigned)(uint8_t)(*p - '0') > 9u)) {
                cjq_s2_set_err(&s, p, "expected digit in number exponent");
                goto done;
            }
            do {
                if (exp_val < 1000000) {
                    exp_val = exp_val * 10 + (int64_t)(*p - '0');
                }
                p++;
            } while (p < end && (unsigned)(uint8_t)(*p - '0') <= 9u);
            if (exp_neg) {
                exp_val = -exp_val;
            }
        }

        if (CJQ_UNLIKELY(p != next_ptr && (p >= end || !cjq_s2_is_ws((uint8_t)*p)))) {
            cjq_s2_set_err(&s, p, "expected ',' or closing delimiter");
            goto done;
        }

        size_t raw_len = (size_t)(p - tp);
        if (CJQ_LIKELY(float_sig_ok)) {
            int64_t exp10 = exp_val - frac_digits;
            if (uval == 0) {
                cjq_num_t *num = nullptr;
                S2_ALLOC8(num, sizeof(cjq_num_t), tp);
                num->d = neg ? -0.0 : 0.0;
                num->raw = tp;
                num->raw_len = (uint32_t)raw_len;
                cur_val = (cjq_val_t){.kind = CJQ_NUM, .u.num = num};
                goto after_value;
            }
            if (CJQ_LIKELY(exp10 >= -22 && exp10 <= 22)) {
                double d = (exp10 >= 0) ? ((double)uval * CJQ_POW10[exp10])
                                        : ((double)uval / CJQ_POW10[-exp10]);
                if (neg) {
                    d = -d;
                }
                cjq_num_t *num = nullptr;
                S2_ALLOC8(num, sizeof(cjq_num_t), tp);
                num->d = d;
                num->raw = tp;
                num->raw_len = (uint32_t)raw_len;
                cur_val = (cjq_val_t){.kind = CJQ_NUM, .u.num = num};
                goto after_value;
            }
        }
        s.bump_cur = bump_cur;
        s.bump_end = bump_end;
        s.depth = depth;
        if (!cjq_s2_parse_double_slow(&s, tp, raw_len, &cur_val)) {
            goto done;
        }
        bump_cur = s.bump_cur;
        bump_end = s.bump_end;
        goto after_value;
    }

    if (vc == 't') {
        if (CJQ_LIKELY((size_t)(end - tp) >= 4 && memcmp(tp, "true", 4) == 0)) {
            const char *after = tp + 4;
            if (CJQ_LIKELY(after == next_ptr || (after < end && cjq_s2_is_ws((uint8_t)*after)))) {
                cur_val = cjq_bool(true);
                goto after_value;
            }
        }
        cjq_s2_set_err(&s, tp, "invalid literal");
        goto done;
    }
    if (vc == 'f') {
        if (CJQ_LIKELY((size_t)(end - tp) >= 5 && memcmp(tp, "false", 5) == 0)) {
            const char *after = tp + 5;
            if (CJQ_LIKELY(after == next_ptr || (after < end && cjq_s2_is_ws((uint8_t)*after)))) {
                cur_val = cjq_bool(false);
                goto after_value;
            }
        }
        cjq_s2_set_err(&s, tp, "invalid literal");
        goto done;
    }
    if (vc == 'n') {
        if (CJQ_LIKELY((size_t)(end - tp) >= 4 && memcmp(tp, "null", 4) == 0)) {
            const char *after = tp + 4;
            if (CJQ_LIKELY(after == next_ptr || (after < end && cjq_s2_is_ws((uint8_t)*after)))) {
                cur_val = cjq_null();
                goto after_value;
            }
        }
    }
    s.bump_cur = bump_cur;
    s.bump_end = bump_end;
    s.depth = depth;
    if (!cjq_s2_parse_literal_rare(&s, tp, next_ptr, &cur_val)) {
        goto done;
    }
    bump_cur = s.bump_cur;
    bump_end = s.bump_end;
}

after_value:
    for (;;) {
        if (CJQ_UNLIKELY(depth == 0)) {
            *out = cur_val;
            *pos = last_close + 1;
            status = CJQ_PARSE_OK;
            goto done;
        }
        cjq_s2_frame_t *f = &frames[depth - 1];
        if (f->is_obj) {
            kvs[kv_len - 1].val = cur_val;
            S2_REFILL_OR_FAIL("unterminated object");
            const char *sep = chunk_base + ((*tok_p++) & CJQ_S1_TOK_OFF_MASK);
            if (*sep == ',') {
                goto obj_next_key;
            }
            if (CJQ_LIKELY(*sep == '}')) {
                last_close = sep;
            obj_close_direct: {
                cjq_s2_frame_t closed_f = frames[--depth];
                uint32_t base = closed_f.base;
                uint32_t n = kv_len - base;
                kv_len = base;
                if (CJQ_UNLIKELY(n >= 16u)) {
                    s.bump_cur = bump_cur;
                    s.bump_end = bump_end;
                    if (!cjq_s2_finalize_obj_large(&s, kvs + base, n, &cur_val)) {
                        goto done;
                    }
                    bump_cur = s.bump_cur;
                    bump_end = s.bump_end;
                } else {
                    unsigned char *mem = nullptr;
                    S2_ALLOC8(mem, sizeof(cjq_obj_t) + (size_t)n * sizeof(cjq_kv_t), last_close);
                    cjq_obj_t *o = (cjq_obj_t *)mem;
                    cjq_kv_t *pairs = (cjq_kv_t *)(mem + sizeof(cjq_obj_t));
                    const cjq_kv_t *src = kvs + base;
                    if (CJQ_LIKELY(!closed_f.maybe_dup)) {
                        // Fast path (>98% of small objects): Bloom proved all keys unique!
                        memcpy(pairs, src, (size_t)n * sizeof(cjq_kv_t));
                        o->len = n;
                    } else {
                        uint32_t out_len = 0;
                        for (uint32_t i = 0; i < n; ++i) {
                            cjq_kv_t kv = src[i];
                            bool dup = false;
                            for (uint32_t j = 0; j < out_len; ++j) {
                                if (pairs[j].key_len == kv.key_len &&
                                    (kv.key_len == 0 ||
                                     memcmp(pairs[j].key, kv.key, kv.key_len) == 0)) {
                                    pairs[j].val = kv.val;
                                    dup = true;
                                    break;
                                }
                            }
                            if (!dup) {
                                pairs[out_len++] = kv;
                            }
                        }
                        o->len = out_len;
                    }
                    o->pairs = pairs;
                    o->cap = n;
                    o->index = nullptr;
                    o->index_mask = 0;
                    cur_val = (cjq_val_t){.kind = CJQ_OBJ, .u.obj = o};
                }
                continue;
            }
            }
            cjq_s2_set_err(&s, sep, "expected ',' or '}' in object");
            goto done;
        } else {
            if (CJQ_UNLIKELY(val_len == val_cap)) {
                s.val_len = val_len;
                s.val_cap = val_cap;
                if (!cjq_s2_grow_vals(&s)) {
                    cjq_s2_set_err(&s, tp, "out of memory");
                    goto done;
                }
                vals = s.vals;
                val_cap = s.val_cap;
            }
            vals[val_len++] = cur_val;
            S2_REFILL_OR_FAIL("unterminated array");
            const char *sep = chunk_base + ((*tok_p++) & CJQ_S1_TOK_OFF_MASK);
            if (*sep == ',') {
                goto arr_next_elem;
            }
            if (CJQ_LIKELY(*sep == ']')) {
                last_close = sep;
                uint32_t base = f->base;
                depth--;
                uint32_t n = val_len - base;
                val_len = base;
                size_t elem_bytes = 0;
                size_t total = 0;
                if (CJQ_UNLIKELY(ckd_mul(&elem_bytes, (size_t)n, sizeof(cjq_val_t)) ||
                                 ckd_add(&total, sizeof(cjq_arr_t), elem_bytes))) {
                    cjq_s2_set_err(&s, sep, "out of memory");
                    goto done;
                }
                unsigned char *mem = nullptr;
                S2_ALLOC8(mem, total, sep);
                cjq_arr_t *ar = (cjq_arr_t *)mem;
                cjq_val_t *items = (cjq_val_t *)(mem + sizeof(cjq_arr_t));
                memcpy(items, vals + base, elem_bytes);
                ar->items = items;
                ar->len = n;
                ar->cap = n;
                cur_val = (cjq_val_t){.kind = CJQ_ARR, .u.arr = ar};
                continue;
            }
            cjq_s2_set_err(&s, sep, "expected ',' or ']' in array");
            goto done;
        }
    }

#undef S2_ALLOC8
#undef S2_REFILL_OR_FAIL

done:
    s.bump_cur = bump_cur;
    s.bump_end = bump_end;
    cjq_s2_arena_sync_out(&s);
    if (s.frames_heap) {
        free(s.frames);
    }
    if (s.vals_heap) {
        free(s.vals);
    }
    if (s.kvs_heap) {
        free(s.kvs);
    }
    if (status != CJQ_PARSE_OK) {
        *pos = s.err_pos;
    }
    return status;
}

cjq_parse_status_t cjq_json_parse_one_ex(cjq_arena_t *a, const char **pos, const char *end,
                                         bool jsonc, cjq_val_t *out, char *err_buf,
                                         size_t err_cap) {
    if (err_buf != nullptr && err_cap > 0) {
        err_buf[0] = '\0';
    }
    const char *p = cjq_simd_skip_ws(*pos, end);
    if (p >= end) {
        *pos = p;
        return CJQ_PARSE_EOF;
    }

    if (!jsonc && (size_t)(end - p) >= CJQ_SIMD_PARSE_MIN_BYTES && (*p == '{' || *p == '[')) {
        *pos = p;
        return cjq_json_parse_simd(a, pos, end, out, err_buf, err_cap);
    }

    cjq_parser_t ps = {
        .a = a,
        .p = p,
        .end = end,
        .err_buf = err_buf,
        .err_cap = err_cap,
        .depth = 0,
        .jsonc = jsonc,
    };

    if (CJQ_UNLIKELY(jsonc && *ps.p == '/')) {
        if (!cjq_parse_skip_comments_cold(&ps)) {
            *pos = ps.p;
            return CJQ_PARSE_ERR;
        }
        if (ps.p >= ps.end) {
            *pos = ps.p;
            return CJQ_PARSE_EOF;
        }
    }

    if (CJQ_UNLIKELY(!cjq_parse_value(&ps, out))) {
        *pos = ps.p;
        return CJQ_PARSE_ERR;
    }
    *pos = ps.p;
    return CJQ_PARSE_OK;
}

cjq_parse_status_t cjq_json_parse_one(cjq_arena_t *a, const char **pos, const char *end,
                                      cjq_val_t *out, char *err_buf, size_t err_cap) {
    return cjq_json_parse_one_ex(a, pos, end, false, out, err_buf, err_cap);
}

// ============================================================================
// Streaming JSON Parser (`--stream`): O(depth) memory, jq 1.8.2 parity
// ============================================================================

static constexpr uint32_t CJQ_STREAM_INLINE_CAP = 32;
static constexpr size_t CJQ_STREAM_DEFAULT_CHUNK = 262144;
static constexpr size_t CJQ_STREAM_MIN_BUF_CAP = 64;
static constexpr size_t CJQ_STREAM_KEY_INLINE_CAP = 48;
static constexpr size_t CJQ_STREAM_KEY_SHRINK_CAP = 4096;
static constexpr size_t CJQ_STREAM_STR_SHRINK_CAP = 65536;
static constexpr size_t CJQ_STREAM_NUM_SHRINK_CAP = 4096;

typedef struct {
    const char *key_view; // non-null only for zero-copy in-memory buffer mode
    char *key_heap;       // reusable heap buffer for this depth slot
    size_t key_heap_cap;
    size_t key_len;
    size_t fmt_start; // saved byte offset in path_fmt for incremental formatting
    int64_t arr_idx;
    cjq_str_t key_str; // pre-materialized cjq_str_t for zero-alloc fd streaming
    bool is_obj;
    bool key_uses_heap;
    char key_inline[CJQ_STREAM_KEY_INLINE_CAP];
} cjq_stream_frame_t;

typedef struct {
    cjq_parser_t base;
    cjq_stream_event_fn on_event;
    void *udata;
    cjq_stream_frame_t *path;
    cjq_val_t *path_vals;
    uint32_t path_cap;
    bool path_on_heap;
    bool stopped;
    bool copy_to_arena; // true in buffer mode (ev may outlive on_event, e.g. -s --stream)
    int fd;             // < 0 for in-memory buffer mode, >= 0 for chunked fd streaming
    char *buf;
    size_t buf_cap;
    size_t read_step;
    bool eof;
    bool read_err;
    cjq_buf_t str_scratch;
    cjq_buf_t num_scratch;
    cjq_buf_t path_fmt;
    cjq_arr_t reusable_path_arr;
    cjq_arr_t reusable_ev_arr;
    cjq_val_t reusable_ev_items[2];
    cjq_str_t reusable_leaf_str;
    cjq_num_t reusable_leaf_num;
    cjq_arr_t reusable_empty_arr;
    cjq_obj_t reusable_empty_obj;
    cjq_val_t inline_path_vals[CJQ_STREAM_INLINE_CAP];
    cjq_stream_frame_t inline_path[CJQ_STREAM_INLINE_CAP];
} cjq_stream_parser_t;

CJQ_INLINE const char *cjq_stream_frame_key(const cjq_stream_frame_t *f) {
    if (f->key_view != nullptr) {
        return f->key_view;
    }
    return f->key_uses_heap ? f->key_heap : f->key_inline;
}

static inline bool cjq_buf_append_utf8(cjq_buf_t *b, uint32_t cp) {
    char u8[4];
    size_t n = 0;
    if (cp <= 0x7Fu) {
        u8[0] = (char)cp;
        n = 1;
    } else if (cp <= 0x7FFu) {
        u8[0] = (char)(0xC0u | (cp >> 6));
        u8[1] = (char)(0x80u | (cp & 0x3Fu));
        n = 2;
    } else if (cp <= 0xFFFFu) {
        u8[0] = (char)(0xE0u | (cp >> 12));
        u8[1] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        u8[2] = (char)(0x80u | (cp & 0x3Fu));
        n = 3;
    } else {
        u8[0] = (char)(0xF0u | (cp >> 18));
        u8[1] = (char)(0x80u | ((cp >> 12) & 0x3Fu));
        u8[2] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        u8[3] = (char)(0x80u | (cp & 0x3Fu));
        n = 4;
    }
    return cjq_buf_append(b, u8, n);
}

CJQ_NOINLINE static bool cjq_stream_ensure_slow(cjq_stream_parser_t *sps, size_t need) {
    size_t have = (size_t)(sps->base.end - sps->base.p);
    if (have >= need) {
        return true;
    }
    if (sps->eof || sps->fd < 0) {
        return false;
    }
    if (have > 0 && sps->base.p != sps->buf) {
        memmove(sps->buf, sps->base.p, have);
    }
    sps->base.p = sps->buf;
    sps->base.end = sps->buf + have;

    while (have < need) {
        size_t avail = sps->buf_cap - have;
        if (CJQ_UNLIKELY(avail == 0)) {
            return false;
        }
        size_t to_read = (avail < sps->read_step) ? avail : sps->read_step;
        ssize_t n = read(sps->fd, sps->buf + have, to_read);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            sps->read_err = true;
            sps->eof = true;
            cjq_parse_set_err(&sps->base, strerror(errno));
            return false;
        }
        if (n == 0) {
            sps->eof = true;
            return false;
        }
        have += (size_t)n;
        sps->base.end = sps->buf + have;
    }
    return true;
}

CJQ_INLINE bool cjq_stream_have(cjq_stream_parser_t *sps, size_t need) {
    if (CJQ_LIKELY((size_t)(sps->base.end - sps->base.p) >= need)) {
        return true;
    }
    return cjq_stream_ensure_slow(sps, need);
}

CJQ_NOINLINE static bool cjq_stream_skip_ws_slow(cjq_stream_parser_t *sps) {
    for (;;) {
        sps->base.p = cjq_simd_skip_ws(sps->base.p, sps->base.end);
        if (sps->base.p < sps->base.end) {
            return true;
        }
        if (!cjq_stream_ensure_slow(sps, 1)) {
            return false;
        }
    }
}

CJQ_INLINE bool cjq_stream_skip_ws(cjq_stream_parser_t *sps) {
    const char *p = sps->base.p;
    if (CJQ_LIKELY(p < sps->base.end && (uint8_t)*p > ' ')) {
        return true;
    }
    return cjq_stream_skip_ws_slow(sps);
}

static bool cjq_stream_push_frame(cjq_stream_parser_t *sps, bool is_obj) {
    uint32_t d = sps->base.depth;
    if (CJQ_UNLIKELY(d >= CJQ_MAX_DEPTH)) {
        cjq_parse_set_err(&sps->base, "Exceeds depth limit for parsing");
        return false;
    }
    if (CJQ_UNLIKELY(d >= sps->path_cap)) {
        uint32_t old_cap = sps->path_cap;
        uint32_t new_cap = old_cap * 2;
        if (new_cap < d + 1) {
            new_cap = d + 1;
        }
        cjq_stream_frame_t *np = nullptr;
        cjq_val_t *nv = nullptr;
        if (sps->path_on_heap) {
            np = (cjq_stream_frame_t *)realloc(sps->path,
                                               (size_t)new_cap * sizeof(cjq_stream_frame_t));
            if (CJQ_UNLIKELY(np == nullptr)) {
                cjq_parse_set_err(&sps->base, "out of memory");
                return false;
            }
            sps->path = np;
            nv = (cjq_val_t *)realloc(sps->path_vals, (size_t)new_cap * sizeof(cjq_val_t));
            if (CJQ_UNLIKELY(nv == nullptr)) {
                cjq_parse_set_err(&sps->base, "out of memory");
                return false;
            }
            sps->path_vals = nv;
        } else {
            np = (cjq_stream_frame_t *)malloc((size_t)new_cap * sizeof(cjq_stream_frame_t));
            nv = (cjq_val_t *)malloc((size_t)new_cap * sizeof(cjq_val_t));
            if (CJQ_UNLIKELY(np == nullptr || nv == nullptr)) {
                free(np);
                free(nv);
                cjq_parse_set_err(&sps->base, "out of memory");
                return false;
            }
            memcpy(np, sps->path, (size_t)old_cap * sizeof(cjq_stream_frame_t));
            memcpy(nv, sps->path_vals, (size_t)old_cap * sizeof(cjq_val_t));
            sps->path = np;
            sps->path_vals = nv;
        }
        memset(np + old_cap, 0, (size_t)(new_cap - old_cap) * sizeof(cjq_stream_frame_t));
        sps->path_cap = new_cap;
        sps->path_on_heap = true;
        // Fix up interior pointers after path / path_vals relocation
        for (uint32_t i = 0; i < d; ++i) {
            if (sps->path[i].is_obj) {
                sps->path[i].key_str.ptr = cjq_stream_frame_key(&sps->path[i]);
                sps->path_vals[i] = (cjq_val_t){.kind = CJQ_STR, .u.str = &sps->path[i].key_str};
            }
        }
    }
    cjq_stream_frame_t *f = &sps->path[d];
    f->key_view = nullptr;
    f->key_len = 0;
    f->arr_idx = 0;
    f->is_obj = is_obj;
    f->key_uses_heap = false;
    if (!is_obj) {
        sps->path_vals[d] = cjq_int(0);
    }
    sps->base.depth = d + 1;
    return true;
}

static inline void cjq_stream_pop_frame(cjq_stream_parser_t *sps) {
    uint32_t d = sps->base.depth - 1;
    cjq_stream_frame_t *f = &sps->path[d];
    if (CJQ_UNLIKELY(f->key_heap_cap > CJQ_STREAM_KEY_SHRINK_CAP)) {
        free(f->key_heap);
        f->key_heap = nullptr;
        f->key_heap_cap = 0;
    }
    f->key_view = nullptr;
    f->key_len = 0;
    f->key_uses_heap = false;
    sps->base.depth = d;
}

static bool cjq_stream_frame_set_key(cjq_stream_parser_t *sps, uint32_t frame_idx,
                                     const char *src, size_t len, bool is_view) {
    cjq_stream_frame_t *f = &sps->path[frame_idx];
    if (CJQ_UNLIKELY(len > UINT32_MAX)) {
        cjq_parse_set_err(&sps->base, "string exceeds maximum length");
        return false;
    }
    if (is_view && sps->fd < 0) {
        if (CJQ_UNLIKELY(f->key_heap_cap > CJQ_STREAM_KEY_SHRINK_CAP)) {
            free(f->key_heap);
            f->key_heap = nullptr;
            f->key_heap_cap = 0;
        }
        f->key_view = src;
        f->key_len = len;
        f->key_uses_heap = false;
        return true;
    }
    f->key_view = nullptr;
    f->key_len = len;
    if (CJQ_LIKELY(len <= CJQ_STREAM_KEY_INLINE_CAP)) {
        if (CJQ_UNLIKELY(f->key_heap_cap > CJQ_STREAM_KEY_SHRINK_CAP)) {
            free(f->key_heap);
            f->key_heap = nullptr;
            f->key_heap_cap = 0;
        }
        if (len > 0) {
            memcpy(f->key_inline, src, len);
        }
        f->key_uses_heap = false;
        if (!sps->copy_to_arena) {
            f->key_str.ptr = f->key_inline;
            f->key_str.len = (uint32_t)len;
            f->key_str.hash = 0;
            sps->path_vals[frame_idx] = (cjq_val_t){.kind = CJQ_STR, .u.str = &f->key_str};
        }
        return true;
    }
    if (len > f->key_heap_cap) {
        size_t ncap = f->key_heap_cap == 0 ? 128 : f->key_heap_cap;
        while (ncap < len) {
            size_t doubled = 0;
            if (CJQ_UNLIKELY(ckd_mul(&doubled, ncap, (size_t)2))) {
                ncap = len;
                break;
            }
            ncap = doubled;
        }
        char *nb = (char *)realloc(f->key_heap, ncap);
        if (CJQ_UNLIKELY(nb == nullptr)) {
            cjq_parse_set_err(&sps->base, "out of memory");
            return false;
        }
        f->key_heap = nb;
        f->key_heap_cap = ncap;
    } else if (CJQ_UNLIKELY(f->key_heap_cap > CJQ_STREAM_KEY_SHRINK_CAP &&
                            len <= CJQ_STREAM_KEY_SHRINK_CAP)) {
        free(f->key_heap);
        f->key_heap = (char *)malloc(len);
        if (CJQ_UNLIKELY(f->key_heap == nullptr)) {
            f->key_heap_cap = 0;
            cjq_parse_set_err(&sps->base, "out of memory");
            return false;
        }
        f->key_heap_cap = len;
    }
    memcpy(f->key_heap, src, len);
    f->key_uses_heap = true;
    if (!sps->copy_to_arena) {
        f->key_str.ptr = f->key_heap;
        f->key_str.len = (uint32_t)len;
        f->key_str.hash = 0;
        sps->path_vals[frame_idx] = (cjq_val_t){.kind = CJQ_STR, .u.str = &f->key_str};
    }
    return true;
}

static void cjq_stream_parser_destroy(cjq_stream_parser_t *sps) {
    for (uint32_t i = 0; i < sps->path_cap; ++i) {
        free(sps->path[i].key_heap);
    }
    if (sps->path_on_heap) {
        free(sps->path);
        free(sps->path_vals);
    }
    cjq_buf_destroy(&sps->str_scratch);
    cjq_buf_destroy(&sps->num_scratch);
    cjq_buf_destroy(&sps->path_fmt);
    free(sps->buf);
}

static bool cjq_stream_build_path(cjq_stream_parser_t *sps, cjq_val_t *out_path) {
    cjq_arena_t *a = sps->base.a;
    uint32_t d = sps->base.depth;
    cjq_val_t path_arr = cjq_arr_new(a, d);
    if (CJQ_UNLIKELY(path_arr.kind != CJQ_ARR)) {
        cjq_parse_set_err(&sps->base, "out of memory");
        return false;
    }
    for (uint32_t i = 0; i < d; ++i) {
        cjq_val_t seg;
        if (sps->path[i].is_obj) {
            const cjq_stream_frame_t *f = &sps->path[i];
            const char *kptr = cjq_stream_frame_key(f);
            if (sps->copy_to_arena && f->key_view == nullptr) {
                seg = cjq_str_copy(a, kptr, f->key_len);
            } else {
                seg = cjq_str_view(a, kptr, f->key_len);
            }
            if (CJQ_UNLIKELY(seg.kind != CJQ_STR)) {
                cjq_parse_set_err(&sps->base, "out of memory");
                return false;
            }
        } else {
            seg = cjq_int(sps->path[i].arr_idx);
        }
        if (CJQ_UNLIKELY(!cjq_arr_push(a, path_arr, seg))) {
            cjq_parse_set_err(&sps->base, "out of memory");
            return false;
        }
    }
    *out_path = path_arr;
    return true;
}

static bool cjq_stream_emit_leaf(cjq_stream_parser_t *sps, cjq_val_t leaf) {
    cjq_val_t ev;
    if (CJQ_LIKELY(!sps->copy_to_arena)) {
        uint32_t d = sps->base.depth;
        sps->reusable_path_arr.items = sps->path_vals;
        sps->reusable_path_arr.len = d;
        sps->reusable_path_arr.cap = d;
        sps->reusable_ev_items[0] = (cjq_val_t){.kind = CJQ_ARR, .u.arr = &sps->reusable_path_arr};
        sps->reusable_ev_items[1] = leaf;
        sps->reusable_ev_arr.items = sps->reusable_ev_items;
        sps->reusable_ev_arr.len = 2;
        sps->reusable_ev_arr.cap = 2;
        ev = (cjq_val_t){.kind = CJQ_ARR, .u.arr = &sps->reusable_ev_arr};
    } else {
        cjq_val_t path_arr;
        if (CJQ_UNLIKELY(!cjq_stream_build_path(sps, &path_arr))) {
            return false;
        }
        ev = cjq_arr_new(sps->base.a, 2);
        if (CJQ_UNLIKELY(ev.kind != CJQ_ARR || !cjq_arr_push(sps->base.a, ev, path_arr) ||
                         !cjq_arr_push(sps->base.a, ev, leaf))) {
            cjq_parse_set_err(&sps->base, "out of memory");
            return false;
        }
    }
    bool ok = sps->on_event(ev, sps->udata);
    if (CJQ_UNLIKELY(sps->str_scratch.cap > CJQ_STREAM_STR_SHRINK_CAP)) {
        cjq_buf_destroy(&sps->str_scratch);
    }
    if (CJQ_UNLIKELY(sps->num_scratch.cap > CJQ_STREAM_NUM_SHRINK_CAP)) {
        cjq_buf_destroy(&sps->num_scratch);
    }
    if (!ok) {
        sps->stopped = true;
        return false;
    }
    return true;
}

static bool cjq_stream_emit_close(cjq_stream_parser_t *sps) {
    cjq_val_t ev;
    if (CJQ_LIKELY(!sps->copy_to_arena)) {
        uint32_t d = sps->base.depth;
        sps->reusable_path_arr.items = sps->path_vals;
        sps->reusable_path_arr.len = d;
        sps->reusable_path_arr.cap = d;
        sps->reusable_ev_items[0] = (cjq_val_t){.kind = CJQ_ARR, .u.arr = &sps->reusable_path_arr};
        sps->reusable_ev_arr.items = sps->reusable_ev_items;
        sps->reusable_ev_arr.len = 1;
        sps->reusable_ev_arr.cap = 2;
        ev = (cjq_val_t){.kind = CJQ_ARR, .u.arr = &sps->reusable_ev_arr};
    } else {
        cjq_val_t path_arr;
        if (CJQ_UNLIKELY(!cjq_stream_build_path(sps, &path_arr))) {
            return false;
        }
        ev = cjq_arr_new(sps->base.a, 1);
        if (CJQ_UNLIKELY(ev.kind != CJQ_ARR || !cjq_arr_push(sps->base.a, ev, path_arr))) {
            cjq_parse_set_err(&sps->base, "out of memory");
            return false;
        }
    }
    if (!sps->on_event(ev, sps->udata)) {
        sps->stopped = true;
        return false;
    }
    return true;
}

CJQ_NOINLINE static bool cjq_stream_parse_str_slow(cjq_stream_parser_t *sps, const char *start,
                                                   const char *hit) {
    cjq_buf_t *dst = &sps->str_scratch;
    dst->len = 0;

    for (;;) {
        if (hit > start) {
            if (CJQ_UNLIKELY(!cjq_buf_append(dst, start, (size_t)(hit - start)))) {
                cjq_parse_set_err(&sps->base, "out of memory while unescaping string");
                return false;
            }
        }
        if (hit >= sps->base.end) {
            sps->base.p = sps->base.end;
            if (!cjq_stream_ensure_slow(sps, 1)) {
                if (!sps->read_err) {
                    cjq_parse_set_err(&sps->base, "unterminated string");
                }
                return false;
            }
            start = sps->base.p;
            hit = cjq_simd_scan_str(start, sps->base.end);
            continue;
        }
        uint8_t c = (uint8_t)*hit;
        if (c == '"') {
            sps->base.p = hit + 1;
            if (CJQ_UNLIKELY(dst->len > UINT32_MAX)) {
                cjq_parse_set_err(&sps->base, "string exceeds maximum length");
                return false;
            }
            return true;
        }
        if (CJQ_UNLIKELY(c < 0x20u)) {
            sps->base.p = hit;
            cjq_parse_set_err(&sps->base, "unescaped control character in string");
            return false;
        }
        // Escape sequence starting at '\\'
        sps->base.p = hit + 1;
        if (CJQ_UNLIKELY(!cjq_stream_have(sps, 1))) {
            if (!sps->read_err) {
                cjq_parse_set_err(&sps->base, "unterminated escape sequence");
            }
            return false;
        }
        char esc_ch = 0;
        switch (*sps->base.p) {
        case '"':
            esc_ch = '"';
            sps->base.p++;
            break;
        case '\\':
            esc_ch = '\\';
            sps->base.p++;
            break;
        case '/':
            esc_ch = '/';
            sps->base.p++;
            break;
        case 'b':
            esc_ch = '\b';
            sps->base.p++;
            break;
        case 'f':
            esc_ch = '\f';
            sps->base.p++;
            break;
        case 'n':
            esc_ch = '\n';
            sps->base.p++;
            break;
        case 'r':
            esc_ch = '\r';
            sps->base.p++;
            break;
        case 't':
            esc_ch = '\t';
            sps->base.p++;
            break;
        case 'u': {
            sps->base.p++;
            if (CJQ_UNLIKELY(!cjq_stream_have(sps, 4))) {
                if (!sps->read_err) {
                    cjq_parse_set_err(&sps->base, "truncated \\uXXXX escape");
                }
                return false;
            }
            uint32_t cp = 0;
            if (CJQ_UNLIKELY(!cjq_parse_hex4(sps->base.p, &cp))) {
                cjq_parse_set_err(&sps->base, "invalid hex digit in \\uXXXX escape");
                return false;
            }
            sps->base.p += 4;
            if (cp >= 0xD800u && cp <= 0xDBFFu) {
                uint32_t low = 0;
                if (cjq_stream_have(sps, 1) && sps->base.p[0] == '\\' &&
                    cjq_stream_have(sps, 2) && sps->base.p[1] == 'u' &&
                    cjq_stream_have(sps, 6) && cjq_parse_hex4(sps->base.p + 2, &low) &&
                    low >= 0xDC00u && low <= 0xDFFFu) {
                    cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
                    sps->base.p += 6;
                } else if (sps->read_err) {
                    return false;
                } else {
                    cp = 0xFFFDu;
                }
            } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                cp = 0xFFFDu;
            }
            if (CJQ_UNLIKELY(!cjq_buf_append_utf8(dst, cp))) {
                cjq_parse_set_err(&sps->base, "out of memory while unescaping string");
                return false;
            }
            start = sps->base.p;
            hit = cjq_simd_scan_str(start, sps->base.end);
            continue;
        }
        default:
            cjq_parse_set_err(&sps->base, "invalid escape sequence in string");
            return false;
        }
        if (CJQ_UNLIKELY(!cjq_buf_append_ch(dst, esc_ch))) {
            cjq_parse_set_err(&sps->base, "out of memory while unescaping string");
            return false;
        }
        start = sps->base.p;
        hit = cjq_simd_scan_str(start, sps->base.end);
    }
}

static bool cjq_stream_parse_key(cjq_stream_parser_t *sps, uint32_t frame_idx) {
    // Caller guarantees sps->base.p < sps->base.end && *sps->base.p == '"'
    const char *start = sps->base.p + 1;
    const char *hit = cjq_simd_scan_str(start, sps->base.end);
    if (CJQ_LIKELY(hit < sps->base.end && *hit == '"')) {
        sps->base.p = hit + 1;
        return cjq_stream_frame_set_key(sps, frame_idx, start, (size_t)(hit - start), true);
    }
    if (CJQ_UNLIKELY(!cjq_stream_parse_str_slow(sps, start, hit))) {
        return false;
    }
    bool ok = cjq_stream_frame_set_key(sps, frame_idx,
                                       sps->str_scratch.data ? sps->str_scratch.data : "",
                                       sps->str_scratch.len, false);
    if (CJQ_UNLIKELY(sps->str_scratch.cap > CJQ_STREAM_STR_SHRINK_CAP)) {
        cjq_buf_destroy(&sps->str_scratch);
    }
    return ok;
}

CJQ_NOINLINE static bool cjq_stream_parse_number_slow(cjq_stream_parser_t *sps, cjq_val_t *out) {
    cjq_buf_t *nb = &sps->num_scratch;
    nb->len = 0;

    if (!cjq_stream_have(sps, 1)) {
        if (!sps->read_err) {
            cjq_parse_set_err(&sps->base, "unexpected end of JSON input");
        }
        return false;
    }
    if (*sps->base.p == '-') {
        if (CJQ_UNLIKELY(!cjq_buf_append_ch(nb, '-'))) {
            cjq_parse_set_err(&sps->base, "out of memory");
            return false;
        }
        sps->base.p++;
        if (CJQ_UNLIKELY(!cjq_stream_have(sps, 1))) {
            if (!sps->read_err) {
                cjq_parse_set_err(&sps->base, "unexpected end of number after '-'");
            }
            return false;
        }
    }

    char c = *sps->base.p;
    if (c == '0') {
        if (CJQ_UNLIKELY(!cjq_buf_append_ch(nb, '0'))) {
            cjq_parse_set_err(&sps->base, "out of memory");
            return false;
        }
        sps->base.p++;
        if (cjq_stream_have(sps, 1)) {
            if (*sps->base.p >= '0' && *sps->base.p <= '9') {
                cjq_parse_set_err(&sps->base, "leading zeros are not allowed in JSON numbers");
                return false;
            }
        } else if (sps->read_err) {
            return false;
        }
    } else if (c >= '1' && c <= '9') {
        for (;;) {
            const char *run_s = sps->base.p;
            const char *p = run_s;
            const char *end = sps->base.end;
            while (p < end && *p >= '0' && *p <= '9') {
                p++;
            }
            if (p > run_s) {
                if (CJQ_UNLIKELY(!cjq_buf_append(nb, run_s, (size_t)(p - run_s)))) {
                    cjq_parse_set_err(&sps->base, "out of memory");
                    return false;
                }
                sps->base.p = p;
            }
            if (p < end) {
                break;
            }
            if (!cjq_stream_ensure_slow(sps, 1)) {
                if (sps->read_err) {
                    return false;
                }
                break;
            }
        }
    } else {
        cjq_parse_set_err(&sps->base, "invalid number");
        return false;
    }

    // Fractional part
    if (cjq_stream_have(sps, 1) && *sps->base.p == '.') {
        if (CJQ_UNLIKELY(!cjq_buf_append_ch(nb, '.'))) {
            cjq_parse_set_err(&sps->base, "out of memory");
            return false;
        }
        sps->base.p++;
        if (CJQ_UNLIKELY(!cjq_stream_have(sps, 1) || *sps->base.p < '0' || *sps->base.p > '9')) {
            if (!sps->read_err) {
                cjq_parse_set_err(&sps->base, "expected digit after decimal point");
            }
            return false;
        }
        for (;;) {
            const char *run_s = sps->base.p;
            const char *p = run_s;
            const char *end = sps->base.end;
            while (p < end && *p >= '0' && *p <= '9') {
                p++;
            }
            if (p > run_s) {
                if (CJQ_UNLIKELY(!cjq_buf_append(nb, run_s, (size_t)(p - run_s)))) {
                    cjq_parse_set_err(&sps->base, "out of memory");
                    return false;
                }
                sps->base.p = p;
            }
            if (p < end) {
                break;
            }
            if (!cjq_stream_ensure_slow(sps, 1)) {
                if (sps->read_err) {
                    return false;
                }
                break;
            }
        }
    } else if (sps->read_err) {
        return false;
    }

    // Exponent part
    if (cjq_stream_have(sps, 1) && (*sps->base.p == 'e' || *sps->base.p == 'E')) {
        if (CJQ_UNLIKELY(!cjq_buf_append_ch(nb, *sps->base.p))) {
            cjq_parse_set_err(&sps->base, "out of memory");
            return false;
        }
        sps->base.p++;
        if (cjq_stream_have(sps, 1) && (*sps->base.p == '+' || *sps->base.p == '-')) {
            if (CJQ_UNLIKELY(!cjq_buf_append_ch(nb, *sps->base.p))) {
                cjq_parse_set_err(&sps->base, "out of memory");
                return false;
            }
            sps->base.p++;
        } else if (sps->read_err) {
            return false;
        }
        if (CJQ_UNLIKELY(!cjq_stream_have(sps, 1) || *sps->base.p < '0' || *sps->base.p > '9')) {
            if (!sps->read_err) {
                cjq_parse_set_err(&sps->base, "expected digit in number exponent");
            }
            return false;
        }
        for (;;) {
            const char *run_s = sps->base.p;
            const char *p = run_s;
            const char *end = sps->base.end;
            while (p < end && *p >= '0' && *p <= '9') {
                p++;
            }
            if (p > run_s) {
                if (CJQ_UNLIKELY(!cjq_buf_append(nb, run_s, (size_t)(p - run_s)))) {
                    cjq_parse_set_err(&sps->base, "out of memory");
                    return false;
                }
                sps->base.p = p;
            }
            if (p < end) {
                break;
            }
            if (!cjq_stream_ensure_slow(sps, 1)) {
                if (sps->read_err) {
                    return false;
                }
                break;
            }
        }
    } else if (sps->read_err) {
        return false;
    }

    if (CJQ_UNLIKELY(nb->len > UINT32_MAX)) {
        cjq_parse_set_err(&sps->base, "number exceeds maximum length");
        return false;
    }

    cjq_parser_t tmp = {
        .a = sps->base.a,
        .p = nb->data,
        .end = nb->data + nb->len,
        .err_buf = sps->base.err_buf,
        .err_cap = sps->base.err_cap,
        .depth = 0,
    };
    return cjq_parse_number(&tmp, out);
}

static bool cjq_stream_parse_number(cjq_stream_parser_t *sps, cjq_val_t *out) {
    const char *start = sps->base.p;
    const char *p = start;
    const char *end = sps->base.end;

    bool neg = false;
    if (*p == '-') {
        neg = true;
        p++;
        if (CJQ_UNLIKELY(p >= end)) {
            if (!sps->eof) {
                return cjq_stream_parse_number_slow(sps, out);
            }
            sps->base.p = p;
            cjq_parse_set_err(&sps->base, "unexpected end of number after '-'");
            return false;
        }
    }

    uint64_t uval = 0;
    bool overflow = false;
    if (*p == '0') {
        p++;
        if (CJQ_UNLIKELY(p >= end && !sps->eof)) {
            return cjq_stream_parse_number_slow(sps, out);
        }
        if (p < end && *p >= '0' && *p <= '9') {
            sps->base.p = p;
            cjq_parse_set_err(&sps->base, "leading zeros are not allowed in JSON numbers");
            return false;
        }
    } else if (*p >= '1' && *p <= '9') {
        while (p < end && *p >= '0' && *p <= '9') {
            uint64_t d = (uint64_t)(*p - '0');
            if (!overflow) {
                uint64_t tmp = 0;
                if (ckd_mul(&tmp, uval, (uint64_t)10) || ckd_add(&uval, tmp, d)) {
                    overflow = true;
                }
            }
            p++;
        }
        if (CJQ_UNLIKELY(p >= end && !sps->eof)) {
            return cjq_stream_parse_number_slow(sps, out);
        }
    } else {
        sps->base.p = p;
        cjq_parse_set_err(&sps->base, "invalid number");
        return false;
    }

    bool is_float = false;
    if (p < end && *p == '.') {
        is_float = true;
        p++;
        if (CJQ_UNLIKELY(p >= end && !sps->eof)) {
            return cjq_stream_parse_number_slow(sps, out);
        }
        if (CJQ_UNLIKELY(p >= end || *p < '0' || *p > '9')) {
            sps->base.p = p;
            cjq_parse_set_err(&sps->base, "expected digit after decimal point");
            return false;
        }
        p++;
        while (p < end && *p >= '0' && *p <= '9') {
            p++;
        }
        if (CJQ_UNLIKELY(p >= end && !sps->eof)) {
            return cjq_stream_parse_number_slow(sps, out);
        }
    }

    if (p < end && (*p == 'e' || *p == 'E')) {
        is_float = true;
        p++;
        if (CJQ_UNLIKELY(p >= end && !sps->eof)) {
            return cjq_stream_parse_number_slow(sps, out);
        }
        if (p < end && (*p == '+' || *p == '-')) {
            p++;
            if (CJQ_UNLIKELY(p >= end && !sps->eof)) {
                return cjq_stream_parse_number_slow(sps, out);
            }
        }
        if (CJQ_UNLIKELY(p >= end || *p < '0' || *p > '9')) {
            sps->base.p = p;
            cjq_parse_set_err(&sps->base, "expected digit in number exponent");
            return false;
        }
        p++;
        while (p < end && *p >= '0' && *p <= '9') {
            p++;
        }
        if (CJQ_UNLIKELY(p >= end && !sps->eof)) {
            return cjq_stream_parse_number_slow(sps, out);
        }
    }

    sps->base.p = p;
    size_t raw_len = (size_t)(p - start);

    if (!is_float && !overflow) {
        if (neg) {
            if (uval == 0) {
                if (!sps->copy_to_arena) {
                    sps->reusable_leaf_num = (cjq_num_t){
                        .d = -0.0,
                        .raw = start,
                        .raw_len = (uint32_t)raw_len,
                    };
                    *out = (cjq_val_t){.kind = CJQ_NUM, .u.num = &sps->reusable_leaf_num};
                    return true;
                }
                *out = cjq_num_raw(sps->base.a, -0.0, start, (uint32_t)raw_len);
                if (CJQ_UNLIKELY(out->kind != CJQ_NUM)) {
                    cjq_parse_set_err(&sps->base, "out of memory");
                    return false;
                }
                return true;
            }
            if (uval <= (uint64_t)INT64_MAX) {
                *out = cjq_int(-(int64_t)uval);
                return true;
            }
            if (uval == (uint64_t)INT64_MAX + 1ULL) {
                *out = cjq_int(INT64_MIN);
                return true;
            }
        } else if (uval <= (uint64_t)INT64_MAX) {
            *out = cjq_int((int64_t)uval);
            return true;
        }
    }

    if (!sps->copy_to_arena) {
        char stack_buf[128];
        char *nb = stack_buf;
        if (CJQ_UNLIKELY(raw_len >= sizeof(stack_buf))) {
            nb = (char *)malloc(raw_len + 1);
            if (CJQ_UNLIKELY(nb == nullptr)) {
                cjq_parse_set_err(&sps->base, "out of memory");
                return false;
            }
        }
        memcpy(nb, start, raw_len);
        nb[raw_len] = '\0';
        double d = strtod(nb, nullptr);
        if (nb != stack_buf) {
            free(nb);
        }
        sps->reusable_leaf_num = (cjq_num_t){
            .d = d,
            .raw = isfinite(d) ? start : nullptr,
            .raw_len = isfinite(d) ? (uint32_t)raw_len : 0u,
        };
        *out = (cjq_val_t){.kind = CJQ_NUM, .u.num = &sps->reusable_leaf_num};
        return true;
    }

    return cjq_parse_double_leaf(&sps->base, start, raw_len, out);
}

CJQ_COLD static bool cjq_stream_invalid_nan_ident(cjq_stream_parser_t *sps, const char *prefix,
                                                  size_t plen) {
    cjq_buf_t *nb = &sps->num_scratch;
    nb->len = 0;
    (void)cjq_buf_append(nb, prefix, plen);
    while (cjq_stream_have(sps, 1) && cjq_parse_is_ident_u8((uint8_t)*sps->base.p)) {
        (void)cjq_buf_append_ch(nb, *sps->base.p);
        sps->base.p++;
    }
    if (sps->read_err) {
        return false;
    }
    if (sps->base.err_buf != nullptr && sps->base.err_cap > 0) {
        snprintf(sps->base.err_buf, sps->base.err_cap,
                 "Invalid numeric literal at EOF at line 1, column %zu (while parsing '%.*s')",
                 nb->len, (int)nb->len, nb->data ? nb->data : prefix);
    }
    return false;
}

static bool cjq_stream_parse_scalar(cjq_stream_parser_t *sps, cjq_val_t *out) {
    char c = *sps->base.p;
    switch (c) {
    case '"': {
        const char *start = sps->base.p + 1;
        const char *hit = cjq_simd_scan_str(start, sps->base.end);
        if (CJQ_LIKELY(hit < sps->base.end && *hit == '"')) {
            sps->base.p = hit + 1;
            if (CJQ_LIKELY(!sps->copy_to_arena)) {
                sps->reusable_leaf_str = (cjq_str_t){
                    .ptr = start,
                    .len = (uint32_t)(hit - start),
                    .hash = 0,
                };
                *out = (cjq_val_t){.kind = CJQ_STR, .u.str = &sps->reusable_leaf_str};
                return true;
            }
            *out = cjq_str_view(sps->base.a, start, (size_t)(hit - start));
            if (CJQ_UNLIKELY(out->kind != CJQ_STR)) {
                cjq_parse_set_err(&sps->base, "out of memory");
                return false;
            }
            return true;
        }
        if (CJQ_UNLIKELY(!cjq_stream_parse_str_slow(sps, start, hit))) {
            return false;
        }
        const char *sdata = sps->str_scratch.data ? sps->str_scratch.data : "";
        if (!sps->copy_to_arena) {
            sps->reusable_leaf_str = (cjq_str_t){
                .ptr = sdata,
                .len = (uint32_t)sps->str_scratch.len,
                .hash = 0,
            };
            *out = (cjq_val_t){.kind = CJQ_STR, .u.str = &sps->reusable_leaf_str};
            return true;
        }
        *out = cjq_str_copy(sps->base.a, sdata, sps->str_scratch.len);
        if (CJQ_UNLIKELY(out->kind != CJQ_STR)) {
            cjq_parse_set_err(&sps->base, "out of memory");
            return false;
        }
        return true;
    }
    case 't':
        if (CJQ_LIKELY(cjq_stream_have(sps, 4) && memcmp(sps->base.p, "true", 4) == 0)) {
            sps->base.p += 4;
            if (CJQ_UNLIKELY(cjq_stream_have(sps, 1) &&
                             cjq_parse_is_ident_u8((uint8_t)*sps->base.p))) {
                cjq_parse_set_err(&sps->base, "invalid literal");
                return false;
            }
            if (CJQ_UNLIKELY(sps->read_err)) {
                return false;
            }
            *out = cjq_bool(true);
            return true;
        }
        if (!sps->read_err) {
            cjq_parse_set_err(&sps->base, "invalid literal");
        }
        return false;
    case 'f':
        if (CJQ_LIKELY(cjq_stream_have(sps, 5) && memcmp(sps->base.p, "false", 5) == 0)) {
            sps->base.p += 5;
            if (CJQ_UNLIKELY(cjq_stream_have(sps, 1) &&
                             cjq_parse_is_ident_u8((uint8_t)*sps->base.p))) {
                cjq_parse_set_err(&sps->base, "invalid literal");
                return false;
            }
            if (CJQ_UNLIKELY(sps->read_err)) {
                return false;
            }
            *out = cjq_bool(false);
            return true;
        }
        if (!sps->read_err) {
            cjq_parse_set_err(&sps->base, "invalid literal");
        }
        return false;
    case 'n':
        if (!cjq_stream_have(sps, 2)) {
            if (!sps->read_err) {
                cjq_parse_set_err(&sps->base, "invalid literal");
            }
            return false;
        }
        if (CJQ_LIKELY(sps->base.p[1] == 'u')) {
            if (CJQ_LIKELY(cjq_stream_have(sps, 4) && memcmp(sps->base.p, "null", 4) == 0)) {
                sps->base.p += 4;
                if (CJQ_UNLIKELY(cjq_stream_have(sps, 1) &&
                                 cjq_parse_is_ident_u8((uint8_t)*sps->base.p))) {
                    cjq_parse_set_err(&sps->base, "invalid literal");
                    return false;
                }
                if (CJQ_UNLIKELY(sps->read_err)) {
                    return false;
                }
                *out = cjq_null();
                return true;
            }
        } else if (sps->base.p[1] == 'a') {
            if (cjq_stream_have(sps, 3) && memcmp(sps->base.p, "nan", 3) == 0) {
                sps->base.p += 3;
                if (cjq_stream_have(sps, 1) && cjq_parse_is_ident_u8((uint8_t)*sps->base.p)) {
                    return cjq_stream_invalid_nan_ident(sps, "nan", 3);
                }
                if (CJQ_UNLIKELY(sps->read_err)) {
                    return false;
                }
                *out = cjq_num(sps->base.a, (double)NAN);
                return true;
            }
        }
        if (!sps->read_err) {
            cjq_parse_set_err(&sps->base, "invalid literal");
        }
        return false;
    case 'N':
        if (cjq_stream_have(sps, 3) && memcmp(sps->base.p, "NaN", 3) == 0) {
            sps->base.p += 3;
            if (cjq_stream_have(sps, 1) && cjq_parse_is_ident_u8((uint8_t)*sps->base.p)) {
                return cjq_stream_invalid_nan_ident(sps, "NaN", 3);
            }
            if (CJQ_UNLIKELY(sps->read_err)) {
                return false;
            }
            *out = cjq_num(sps->base.a, (double)NAN);
            return true;
        }
        if (!sps->read_err) {
            cjq_parse_set_err(&sps->base, "invalid literal");
        }
        return false;
    case 'I':
        if (cjq_stream_have(sps, 8) && memcmp(sps->base.p, "Infinity", 8) == 0) {
            sps->base.p += 8;
            if (cjq_stream_have(sps, 1) && cjq_parse_is_ident_u8((uint8_t)*sps->base.p)) {
                cjq_parse_set_err(&sps->base, "invalid literal");
                return false;
            }
            if (CJQ_UNLIKELY(sps->read_err)) {
                return false;
            }
            *out = cjq_num(sps->base.a, (double)INFINITY);
            return true;
        }
        if (!sps->read_err) {
            cjq_parse_set_err(&sps->base, "invalid literal");
        }
        return false;
    case '-':
        if (!cjq_stream_have(sps, 2)) {
            if (!sps->read_err) {
                cjq_parse_set_err(&sps->base, "unexpected end of number after '-'");
            }
            return false;
        }
        if (CJQ_UNLIKELY(sps->base.p[1] == 'I')) {
            if (cjq_stream_have(sps, 9) && memcmp(sps->base.p, "-Infinity", 9) == 0) {
                sps->base.p += 9;
                if (cjq_stream_have(sps, 1) && cjq_parse_is_ident_u8((uint8_t)*sps->base.p)) {
                    cjq_parse_set_err(&sps->base, "invalid literal");
                    return false;
                }
                if (CJQ_UNLIKELY(sps->read_err)) {
                    return false;
                }
                *out = cjq_num(sps->base.a, -(double)INFINITY);
                return true;
            }
            if (!sps->read_err) {
                cjq_parse_set_err(&sps->base, "invalid literal");
            }
            return false;
        }
        if (CJQ_UNLIKELY(sps->base.p[1] == 'N' || sps->base.p[1] == 'n')) {
            if (cjq_stream_have(sps, 4) && (memcmp(sps->base.p, "-NaN", 4) == 0 ||
                                            memcmp(sps->base.p, "-nan", 4) == 0)) {
                char pref[4];
                memcpy(pref, sps->base.p, 4);
                sps->base.p += 4;
                if (cjq_stream_have(sps, 1) && cjq_parse_is_ident_u8((uint8_t)*sps->base.p)) {
                    return cjq_stream_invalid_nan_ident(sps, pref, 4);
                }
                if (CJQ_UNLIKELY(sps->read_err)) {
                    return false;
                }
                *out = cjq_num(sps->base.a, -(double)NAN);
                return true;
            }
            if (!sps->read_err) {
                cjq_parse_set_err(&sps->base, "invalid literal");
            }
            return false;
        }
        return cjq_stream_parse_number(sps, out);
    case '0':
    case '1':
    case '2':
    case '3':
    case '4':
    case '5':
    case '6':
    case '7':
    case '8':
    case '9':
        return cjq_stream_parse_number(sps, out);
    default:
        cjq_parse_set_err(&sps->base, "unexpected character in JSON");
        return false;
    }
}

CJQ_NOINLINE static bool cjq_stream_parse_value(cjq_stream_parser_t *sps);

static bool cjq_stream_parse_array(cjq_stream_parser_t *sps) {
    if (CJQ_UNLIKELY(sps->base.depth >= CJQ_MAX_DEPTH)) {
        cjq_parse_set_err(&sps->base, "Exceeds depth limit for parsing");
        return false;
    }
    sps->base.p++;
    if (CJQ_UNLIKELY(!cjq_stream_skip_ws(sps))) {
        if (!sps->read_err) {
            cjq_parse_set_err(&sps->base, "unterminated array");
        }
        return false;
    }

    if (*sps->base.p == ']') {
        sps->base.p++;
        cjq_val_t empty_arr;
        if (CJQ_LIKELY(!sps->copy_to_arena)) {
            empty_arr = (cjq_val_t){.kind = CJQ_ARR, .u.arr = &sps->reusable_empty_arr};
        } else {
            empty_arr = cjq_arr_new(sps->base.a, 0);
            if (CJQ_UNLIKELY(empty_arr.kind != CJQ_ARR)) {
                cjq_parse_set_err(&sps->base, "out of memory");
                return false;
            }
        }
        return cjq_stream_emit_leaf(sps, empty_arr);
    }

    uint32_t my_idx = sps->base.depth;
    if (CJQ_UNLIKELY(!cjq_stream_push_frame(sps, false))) {
        return false;
    }

    for (;;) {
        if (CJQ_UNLIKELY(!cjq_stream_parse_value(sps))) {
            cjq_stream_pop_frame(sps);
            return false;
        }
        if (CJQ_UNLIKELY(!cjq_stream_skip_ws(sps))) {
            cjq_stream_pop_frame(sps);
            if (!sps->read_err) {
                cjq_parse_set_err(&sps->base, "unterminated array");
            }
            return false;
        }
        char c = *sps->base.p;
        if (c == ',') {
            sps->base.p++;
            if (CJQ_UNLIKELY(!cjq_stream_skip_ws(sps))) {
                cjq_stream_pop_frame(sps);
                if (!sps->read_err) {
                    cjq_parse_set_err(&sps->base, "unterminated array");
                }
                return false;
            }
            if (CJQ_UNLIKELY(*sps->base.p == ']')) {
                cjq_stream_pop_frame(sps);
                cjq_parse_set_err(&sps->base, "trailing comma in array");
                return false;
            }
            sps->path[my_idx].arr_idx++;
            sps->path_vals[my_idx] = cjq_int(sps->path[my_idx].arr_idx);
            continue;
        }
        if (CJQ_LIKELY(c == ']')) {
            sps->base.p++;
            bool ok = cjq_stream_emit_close(sps);
            cjq_stream_pop_frame(sps);
            return ok;
        }
        cjq_stream_pop_frame(sps);
        cjq_parse_set_err(&sps->base, "expected ',' or ']' in array");
        return false;
    }
}

static bool cjq_stream_parse_object(cjq_stream_parser_t *sps) {
    if (CJQ_UNLIKELY(sps->base.depth >= CJQ_MAX_DEPTH)) {
        cjq_parse_set_err(&sps->base, "Exceeds depth limit for parsing");
        return false;
    }
    sps->base.p++;
    if (CJQ_UNLIKELY(!cjq_stream_skip_ws(sps))) {
        if (!sps->read_err) {
            cjq_parse_set_err(&sps->base, "unterminated object");
        }
        return false;
    }

    if (*sps->base.p == '}') {
        sps->base.p++;
        cjq_val_t empty_obj;
        if (CJQ_LIKELY(!sps->copy_to_arena)) {
            empty_obj = (cjq_val_t){.kind = CJQ_OBJ, .u.obj = &sps->reusable_empty_obj};
        } else {
            empty_obj = cjq_obj_new(sps->base.a, 0);
            if (CJQ_UNLIKELY(empty_obj.kind != CJQ_OBJ)) {
                cjq_parse_set_err(&sps->base, "out of memory");
                return false;
            }
        }
        return cjq_stream_emit_leaf(sps, empty_obj);
    }

    uint32_t my_idx = sps->base.depth;
    if (CJQ_UNLIKELY(!cjq_stream_push_frame(sps, true))) {
        return false;
    }

    for (;;) {
        if (CJQ_UNLIKELY(*sps->base.p != '"')) {
            cjq_stream_pop_frame(sps);
            cjq_parse_set_err(&sps->base, "expected string key in object");
            return false;
        }
        if (CJQ_UNLIKELY(!cjq_stream_parse_key(sps, my_idx))) {
            cjq_stream_pop_frame(sps);
            return false;
        }
        if (CJQ_UNLIKELY(!cjq_stream_skip_ws(sps) || *sps->base.p != ':')) {
            cjq_stream_pop_frame(sps);
            if (!sps->read_err) {
                cjq_parse_set_err(&sps->base, "expected ':' after object key");
            }
            return false;
        }
        sps->base.p++;
        if (CJQ_UNLIKELY(!cjq_stream_skip_ws(sps))) {
            cjq_stream_pop_frame(sps);
            if (!sps->read_err) {
                cjq_parse_set_err(&sps->base, "unexpected end of JSON input");
            }
            return false;
        }
        if (CJQ_UNLIKELY(!cjq_stream_parse_value(sps))) {
            cjq_stream_pop_frame(sps);
            return false;
        }
        if (CJQ_UNLIKELY(!cjq_stream_skip_ws(sps))) {
            cjq_stream_pop_frame(sps);
            if (!sps->read_err) {
                cjq_parse_set_err(&sps->base, "unterminated object");
            }
            return false;
        }
        char c = *sps->base.p;
        if (c == ',') {
            sps->base.p++;
            if (CJQ_UNLIKELY(!cjq_stream_skip_ws(sps))) {
                cjq_stream_pop_frame(sps);
                if (!sps->read_err) {
                    cjq_parse_set_err(&sps->base, "unterminated object");
                }
                return false;
            }
            if (CJQ_UNLIKELY(*sps->base.p == '}')) {
                cjq_stream_pop_frame(sps);
                cjq_parse_set_err(&sps->base, "trailing comma in object");
                return false;
            }
            continue;
        }
        if (CJQ_LIKELY(c == '}')) {
            sps->base.p++;
            bool ok = cjq_stream_emit_close(sps);
            cjq_stream_pop_frame(sps);
            return ok;
        }
        cjq_stream_pop_frame(sps);
        cjq_parse_set_err(&sps->base, "expected ',' or '}' in object");
        return false;
    }
}

static bool cjq_stream_parse_value(cjq_stream_parser_t *sps) {
    if (CJQ_UNLIKELY(!cjq_stream_have(sps, 1))) {
        if (!sps->read_err) {
            cjq_parse_set_err(&sps->base, "unexpected end of JSON input");
        }
        return false;
    }
    char c = *sps->base.p;
    if (c == '{') {
        return cjq_stream_parse_object(sps);
    }
    if (c == '[') {
        return cjq_stream_parse_array(sps);
    }
    cjq_val_t leaf;
    if (CJQ_UNLIKELY(!cjq_stream_parse_scalar(sps, &leaf))) {
        return false;
    }
    return cjq_stream_emit_leaf(sps, leaf);
}

cjq_parse_status_t cjq_json_stream_parse_one(cjq_arena_t *ev_arena, const char **pos,
                                             const char *end, cjq_stream_event_fn on_event,
                                             void *udata, char *err_buf, size_t err_cap) {
    if (err_buf != nullptr && err_cap > 0) {
        err_buf[0] = '\0';
    }
    const char *p = cjq_simd_skip_ws(*pos, end);
    if (p >= end) {
        *pos = p;
        return CJQ_PARSE_EOF;
    }

    cjq_stream_parser_t sps = {};
    sps.base.a = ev_arena;
    sps.base.p = p;
    sps.base.end = end;
    sps.base.err_buf = err_buf;
    sps.base.err_cap = err_cap;
    sps.base.depth = 0;
    sps.on_event = on_event;
    sps.udata = udata;
    sps.path = sps.inline_path;
    sps.path_vals = sps.inline_path_vals;
    sps.path_cap = CJQ_STREAM_INLINE_CAP;
    sps.path_on_heap = false;
    sps.stopped = false;
    sps.copy_to_arena = true;
    sps.fd = -1;
    sps.eof = true;

    bool ok = cjq_stream_parse_value(&sps);
    *pos = sps.base.p;
    bool stopped = sps.stopped;
    cjq_stream_parser_destroy(&sps);

    if (ok) {
        return CJQ_PARSE_OK;
    }
    return stopped ? CJQ_PARSE_STOPPED : CJQ_PARSE_ERR;
}

cjq_parse_status_t cjq_json_stream_parse_fd_ex(int fd, size_t chunk_size, cjq_arena_t *ev_arena,
                                               cjq_stream_event_fn on_event, void *udata,
                                               char *err_buf, size_t err_cap, bool *is_read_err) {
    if (err_buf != nullptr && err_cap > 0) {
        err_buf[0] = '\0';
    }
    if (is_read_err != nullptr) {
        *is_read_err = false;
    }

    size_t read_step = (chunk_size == 0) ? CJQ_STREAM_DEFAULT_CHUNK : chunk_size;
    size_t buf_cap = (read_step < CJQ_STREAM_MIN_BUF_CAP) ? CJQ_STREAM_MIN_BUF_CAP : read_step;
    char *buf = (char *)malloc(buf_cap);
    if (CJQ_UNLIKELY(buf == nullptr)) {
        if (err_buf != nullptr && err_cap > 0) {
            snprintf(err_buf, err_cap, "out of memory");
        }
        return CJQ_PARSE_ERR;
    }

    cjq_stream_parser_t sps = {};
    sps.base.a = ev_arena;
    sps.base.p = buf;
    sps.base.end = buf;
    sps.base.err_buf = err_buf;
    sps.base.err_cap = err_cap;
    sps.base.depth = 0;
    sps.on_event = on_event;
    sps.udata = udata;
    sps.path = sps.inline_path;
    sps.path_vals = sps.inline_path_vals;
    sps.path_cap = CJQ_STREAM_INLINE_CAP;
    sps.path_on_heap = false;
    sps.stopped = false;
    sps.copy_to_arena = false;
    sps.fd = fd;
    sps.buf = buf;
    sps.buf_cap = buf_cap;
    sps.read_step = read_step;
    sps.eof = false;
    sps.read_err = false;

    // Strip optional leading UTF-8 BOM without over-reading pipes on non-BOM inputs
    if (cjq_stream_have(&sps, 1) && (uint8_t)sps.base.p[0] == 0xEFu) {
        if (cjq_stream_have(&sps, 3) && (uint8_t)sps.base.p[1] == 0xBBu &&
            (uint8_t)sps.base.p[2] == 0xBFu) {
            sps.base.p += 3;
        }
    }

    cjq_parse_status_t status = CJQ_PARSE_OK;
    if (sps.read_err) {
        status = CJQ_PARSE_ERR;
    } else {
        for (;;) {
            if (!cjq_stream_skip_ws(&sps)) {
                if (sps.read_err) {
                    status = CJQ_PARSE_ERR;
                }
                break;
            }
            if (!cjq_stream_parse_value(&sps)) {
                status = sps.stopped ? CJQ_PARSE_STOPPED : CJQ_PARSE_ERR;
                break;
            }
        }
    }

    if (is_read_err != nullptr) {
        *is_read_err = sps.read_err;
    }
    cjq_stream_parser_destroy(&sps);
    return status;
}

cjq_parse_status_t cjq_json_stream_parse_fd(int fd, cjq_arena_t *ev_arena,
                                            cjq_stream_event_fn on_event, void *udata,
                                            char *err_buf, size_t err_cap, bool *is_read_err) {
    return cjq_json_stream_parse_fd_ex(fd, CJQ_STREAM_DEFAULT_CHUNK, ev_arena, on_event, udata,
                                       err_buf, err_cap, is_read_err);
}

// ============================================================================
// Fused Zero-Allocation `--stream` Direct Fast Path
// ============================================================================

static bool cjq_ast_extract_i64(const cjq_ast_t *node, int64_t *out) {
    if (node == nullptr || node->optional) {
        return false;
    }
    if (node->kind == CJQ_AST_LIT && node->u.lit.kind == CJQ_INT) {
        *out = node->u.lit.u.i64;
        return true;
    }
    if (node->kind == CJQ_AST_UNOP && node->u.unop.arg != nullptr && !node->u.unop.arg->optional &&
        node->u.unop.arg->kind == CJQ_AST_LIT && node->u.unop.arg->u.lit.kind == CJQ_INT &&
        node->u.unop.arg->u.lit.u.i64 > 0) {
        *out = -node->u.unop.arg->u.lit.u.i64;
        return true;
    }
    return false;
}

static bool cjq_ast_is_identity(const cjq_ast_t *node) {
    return node == nullptr || (node->kind == CJQ_AST_IDENTITY && !node->optional);
}

static bool cjq_ast_is_root_index(const cjq_ast_t *node, int64_t want_idx) {
    if (node == nullptr || node->kind != CJQ_AST_INDEX) {
        return false;
    }
    int64_t idx = 0;
    return cjq_ast_is_identity(node->u.index.base) && cjq_ast_extract_i64(node->u.index.idx, &idx) &&
           idx == want_idx;
}

static bool cjq_ast_is_call0(const cjq_ast_t *node, const char *name, size_t nlen) {
    return node != nullptr && !node->optional && node->kind == CJQ_AST_CALL &&
           node->u.call.arg_count == 0 && node->u.call.name_len == nlen &&
           memcmp(node->u.call.name, name, nlen) == 0;
}

static bool cjq_ast_is_path_idx(const cjq_ast_t *node, int64_t *out_idx) {
    if (node == nullptr || node->kind != CJQ_AST_INDEX) {
        return false;
    }
    return cjq_ast_is_root_index(node->u.index.base, 0) &&
           cjq_ast_extract_i64(node->u.index.idx, out_idx);
}

static bool cjq_ast_is_pipe_index_call0(const cjq_ast_t *node, int64_t root_idx, const char *name,
                                        size_t nlen) {
    return node != nullptr && !node->optional && node->kind == CJQ_AST_PIPE &&
           cjq_ast_is_root_index(node->u.pair.lhs, root_idx) &&
           cjq_ast_is_call0(node->u.pair.rhs, name, nlen);
}

static bool cjq_parse_type_name(const char *s, uint32_t len, cjq_kind_t *out_kind) {
    if (len == 4 && memcmp(s, "null", 4) == 0) {
        *out_kind = CJQ_NULL;
        return true;
    }
    if (len == 7 && memcmp(s, "boolean", 7) == 0) {
        *out_kind = CJQ_TRUE;
        return true;
    }
    if (len == 6 && memcmp(s, "number", 6) == 0) {
        *out_kind = CJQ_INT;
        return true;
    }
    if (len == 6 && memcmp(s, "string", 6) == 0) {
        *out_kind = CJQ_STR;
        return true;
    }
    if (len == 5 && memcmp(s, "array", 5) == 0) {
        *out_kind = CJQ_ARR;
        return true;
    }
    if (len == 6 && memcmp(s, "object", 6) == 0) {
        *out_kind = CJQ_OBJ;
        return true;
    }
    return false;
}

static bool cjq_stream_add_pred(cjq_stream_fast_plan_t *plan, cjq_stream_pred_t pred) {
    if (plan->pred_count >= CJQ_STREAM_MAX_PREDS) {
        return false;
    }
    plan->preds[plan->pred_count++] = pred;
    return true;
}

static bool cjq_stream_compile_cmp_pair(cjq_stream_fast_plan_t *plan, const cjq_ast_t *expr,
                                        const cjq_ast_t *lit, bool is_ne) {
    if (lit == nullptr || lit->optional) {
        return false;
    }

    // length == 2 / length == 1 / length != 1 / length != 2
    if (cjq_ast_is_call0(expr, "length", 6)) {
        int64_t iv = 0;
        if (!cjq_ast_extract_i64(lit, &iv)) {
            return false;
        }
        if ((iv == 2 && !is_ne) || (iv == 1 && is_ne)) {
            return cjq_stream_add_pred(plan, (cjq_stream_pred_t){.kind = CJQ_SPRED_LEN_EQ_2});
        }
        if ((iv == 1 && !is_ne) || (iv == 2 && is_ne)) {
            return cjq_stream_add_pred(plan, (cjq_stream_pred_t){.kind = CJQ_SPRED_LEN_EQ_1});
        }
        return false;
    }

    // .[0][K] == "str" / .[0][K] == N
    int64_t pidx = 0;
    if (cjq_ast_is_path_idx(expr, &pidx)) {
        if (lit->kind == CJQ_AST_LIT && lit->u.lit.kind == CJQ_STR) {
            return cjq_stream_add_pred(plan, (cjq_stream_pred_t){
                                                 .kind = CJQ_SPRED_PATH_STR,
                                                 .negated = is_ne,
                                                 .path_idx = pidx,
                                                 .str = lit->u.lit.u.str->ptr,
                                                 .str_len = lit->u.lit.u.str->len,
                                             });
        }
        int64_t iv = 0;
        if (cjq_ast_extract_i64(lit, &iv)) {
            return cjq_stream_add_pred(plan, (cjq_stream_pred_t){
                                                 .kind = CJQ_SPRED_PATH_INT,
                                                 .negated = is_ne,
                                                 .path_idx = pidx,
                                                 .int_val = iv,
                                             });
        }
        return false;
    }

    // (.[0] | length) == N
    if (cjq_ast_is_pipe_index_call0(expr, 0, "length", 6)) {
        int64_t iv = 0;
        if (!cjq_ast_extract_i64(lit, &iv) || iv < 0) {
            return false;
        }
        return cjq_stream_add_pred(plan, (cjq_stream_pred_t){
                                             .kind = CJQ_SPRED_PATH_LEN,
                                             .negated = is_ne,
                                             .int_val = iv,
                                         });
    }

    // (.[1] | type) == "string" / "number" / ...
    if (cjq_ast_is_pipe_index_call0(expr, 1, "type", 4)) {
        if (lit->kind != CJQ_AST_LIT || lit->u.lit.kind != CJQ_STR) {
            return false;
        }
        cjq_kind_t tk = CJQ_NULL;
        if (!cjq_parse_type_name(lit->u.lit.u.str->ptr, lit->u.lit.u.str->len, &tk)) {
            return false;
        }
        return cjq_stream_add_pred(plan, (cjq_stream_pred_t){
                                             .kind = CJQ_SPRED_LEAF_TYPE,
                                             .negated = is_ne,
                                             .target_kind = tk,
                                         });
    }

    return false;
}

static bool cjq_stream_compile_pred_ast(cjq_stream_fast_plan_t *plan, const cjq_ast_t *node) {
    if (node == nullptr || node->optional || node->kind != CJQ_AST_BINOP) {
        return false;
    }
    if (node->u.binop.op == CJQ_OP_AND) {
        return cjq_stream_compile_pred_ast(plan, node->u.binop.lhs) &&
               cjq_stream_compile_pred_ast(plan, node->u.binop.rhs);
    }
    if (node->u.binop.op == CJQ_OP_EQ || node->u.binop.op == CJQ_OP_NE) {
        bool is_ne = (node->u.binop.op == CJQ_OP_NE);
        if (cjq_stream_compile_cmp_pair(plan, node->u.binop.lhs, node->u.binop.rhs, is_ne)) {
            return true;
        }
        return cjq_stream_compile_cmp_pair(plan, node->u.binop.rhs, node->u.binop.lhs, is_ne);
    }
    return false;
}

static bool cjq_stream_flatten_pipe(const cjq_ast_t *node, const cjq_ast_t **stages,
                                    uint32_t *count, uint32_t max_stages) {
    if (node == nullptr) {
        return false;
    }
    if (node->kind == CJQ_AST_PIPE && !node->optional) {
        return cjq_stream_flatten_pipe(node->u.pair.lhs, stages, count, max_stages) &&
               cjq_stream_flatten_pipe(node->u.pair.rhs, stages, count, max_stages);
    }
    if (*count >= max_stages) {
        return false;
    }
    stages[(*count)++] = node;
    return true;
}

bool cjq_stream_fast_plan_compile(const cjq_ast_t *ast, const cjq_fmt_opts_t *fmt_opts,
                                  cjq_stream_fast_plan_t *out_plan) {
    if (ast == nullptr || fmt_opts == nullptr || out_plan == nullptr) {
        return false;
    }
    if (fmt_opts->use_color) {
        return false;
    }

    const cjq_ast_t *stages[16];
    uint32_t stage_count = 0;
    if (!cjq_stream_flatten_pipe(ast, stages, &stage_count, 16) || stage_count == 0) {
        return false;
    }

    cjq_stream_fast_plan_t plan = {};
    plan.proj = CJQ_SPROJ_IDENTITY;
    bool has_proj = false;

    for (uint32_t i = 0; i < stage_count; ++i) {
        const cjq_ast_t *st = stages[i];
        if (!has_proj && !st->optional && st->kind == CJQ_AST_CALL && st->u.call.arg_count == 1 &&
            st->u.call.name_len == 6 && memcmp(st->u.call.name, "select", 6) == 0) {
            if (!cjq_stream_compile_pred_ast(&plan, st->u.call.args[0])) {
                return false;
            }
            continue;
        }
        if (st->kind == CJQ_AST_IDENTITY && !st->optional) {
            continue;
        }
        if (!has_proj && i + 1 == stage_count) {
            if (cjq_ast_is_root_index(st, 1)) {
                plan.proj = CJQ_SPROJ_LEAF;
                has_proj = true;
                continue;
            }
            if (cjq_ast_is_root_index(st, 0)) {
                plan.proj = CJQ_SPROJ_PATH;
                has_proj = true;
                continue;
            }
        }
        return false;
    }

    // Non-compact pretty-printing affects array output ([path, leaf] and path),
    // whereas scalar/empty leaf projections are identical in compact & pretty mode.
    if (plan.proj != CJQ_SPROJ_LEAF && !fmt_opts->compact) {
        return false;
    }

    bool need_keys = false;
    bool has_len2 = false;
    bool has_len1 = false;
    bool close_rejected = false;
    bool has_leaf_type = false;
    uint32_t path_pred_count = 0;

    for (uint32_t i = 0; i < plan.pred_count; ++i) {
        const cjq_stream_pred_t *pr = &plan.preds[i];
        switch (pr->kind) {
        case CJQ_SPRED_LEN_EQ_2:
            has_len2 = true;
            close_rejected = true;
            break;
        case CJQ_SPRED_LEN_EQ_1:
            has_len1 = true;
            break;
        case CJQ_SPRED_PATH_STR:
            need_keys = true;
            path_pred_count++;
            break;
        case CJQ_SPRED_PATH_INT:
        case CJQ_SPRED_PATH_LEN:
            path_pred_count++;
            break;
        case CJQ_SPRED_LEAF_TYPE:
            has_leaf_type = true;
            // On close event, .[1] is null -> type is "null"
            if ((!pr->negated && pr->target_kind != CJQ_NULL) ||
                (pr->negated && pr->target_kind == CJQ_NULL)) {
                close_rejected = true;
            }
            break;
        }
    }

    // Contradictory length == 1 and length == 2 -> skip everything cleanly
    plan.needs_path_fmt = (plan.proj == CJQ_SPROJ_IDENTITY || plan.proj == CJQ_SPROJ_PATH);
    plan.inc_path_fmt = plan.needs_path_fmt && (path_pred_count == 0) && !has_leaf_type && !has_len1;
    // If we format path on demand (non-incremental), we need object keys stored in path frames
    if (plan.needs_path_fmt && !plan.inc_path_fmt) {
        need_keys = true;
    }
    plan.needs_path_keys = need_keys;
    plan.can_skip_close = close_rejected || (has_len2 && has_len1);
    plan.skip_all_leaves = has_len1;
    plan.has_leaf_type_pred = has_leaf_type;
    plan.only_last_key_eq = (plan.pred_count == 1 && plan.preds[0].kind == CJQ_SPRED_PATH_STR &&
                             !plan.preds[0].negated && plan.preds[0].path_idx == -1);

    *out_plan = plan;
    return true;
}

static constexpr size_t CJQ_STREAM_FAST_FLUSH_SIZE = 65536u;

static bool cjq_stream_fast_write_all(int fd, const char *data, size_t len, bool *pipe_broken) {
    size_t off = 0;
    while (off < len) {
        ssize_t n = write(fd, data + off, len - off);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            if (errno == EPIPE) {
                *pipe_broken = true;
                return true;
            }
            return false;
        }
        off += (size_t)n;
    }
    return true;
}

CJQ_NOINLINE static bool cjq_stream_fast_flush(cjq_stream_fast_out_t *out) {
    if (out->out_fd < 0 || out->out->len == 0) {
        return !out->pipe_broken;
    }
    if (!cjq_stream_fast_write_all(out->out_fd, out->out->data, out->out->len, &out->pipe_broken)) {
        snprintf(out->err_msg, sizeof(out->err_msg), "write error: %s", strerror(errno));
        out->had_error = true;
        return false;
    }
    out->out->len = 0;
    if (CJQ_UNLIKELY(out->out->cap > CJQ_STREAM_FAST_FLUSH_SIZE * 4u)) {
        cjq_buf_destroy(out->out);
        (void)cjq_buf_reserve(out->out, CJQ_STREAM_FAST_FLUSH_SIZE);
    }
    return !out->pipe_broken;
}

CJQ_INLINE bool cjq_stream_fast_maybe_flush(cjq_stream_fast_out_t *out) {
    if (CJQ_UNLIKELY(out->out_fd >= 0 &&
                     (out->unbuffered || out->out->len >= CJQ_STREAM_FAST_FLUSH_SIZE))) {
        return cjq_stream_fast_flush(out);
    }
    return true;
}

CJQ_INLINE bool cjq_stream_kind_matches_type(cjq_kind_t actual, cjq_kind_t target) {
    if (target == CJQ_TRUE) {
        return actual == CJQ_TRUE || actual == CJQ_FALSE;
    }
    if (target == CJQ_INT) {
        return actual == CJQ_INT || actual == CJQ_NUM;
    }
    return actual == target;
}

CJQ_INLINE bool cjq_stream_fast_check_leaf_type(const cjq_stream_fast_plan_t *plan,
                                                cjq_kind_t leaf_kind) {
    if (CJQ_LIKELY(!plan->has_leaf_type_pred)) {
        return true;
    }
    for (uint32_t i = 0; i < plan->pred_count; ++i) {
        const cjq_stream_pred_t *pr = &plan->preds[i];
        if (pr->kind == CJQ_SPRED_LEAF_TYPE) {
            bool eq = cjq_stream_kind_matches_type(leaf_kind, pr->target_kind);
            if (pr->negated ? eq : !eq) {
                return false;
            }
        }
    }
    return true;
}

CJQ_INLINE bool cjq_stream_fast_check_path(const cjq_stream_parser_t *sps,
                                           const cjq_stream_fast_plan_t *plan) {
    if (CJQ_LIKELY(plan->only_last_key_eq)) {
        uint32_t d = sps->base.depth;
        if (CJQ_UNLIKELY(d == 0)) {
            return false;
        }
        const cjq_stream_frame_t *fr = &sps->path[d - 1u];
        const cjq_stream_pred_t *pr = &plan->preds[0];
        return fr->is_obj && fr->key_len == pr->str_len &&
               (pr->str_len == 0 ||
                memcmp(cjq_stream_frame_key(fr), pr->str, pr->str_len) == 0);
    }
    uint32_t d = sps->base.depth;
    for (uint32_t i = 0; i < plan->pred_count; ++i) {
        const cjq_stream_pred_t *pr = &plan->preds[i];
        if (pr->kind == CJQ_SPRED_PATH_STR || pr->kind == CJQ_SPRED_PATH_INT) {
            int64_t idx = pr->path_idx;
            if (idx < 0) {
                idx += (int64_t)d;
            }
            bool eq = false;
            if (idx >= 0 && idx < (int64_t)d) {
                const cjq_stream_frame_t *fr = &sps->path[(uint32_t)idx];
                if (pr->kind == CJQ_SPRED_PATH_STR) {
                    eq = fr->is_obj && fr->key_len == pr->str_len &&
                         (pr->str_len == 0 ||
                          memcmp(cjq_stream_frame_key(fr), pr->str, pr->str_len) == 0);
                } else {
                    eq = !fr->is_obj && fr->arr_idx == pr->int_val;
                }
            }
            if (pr->negated ? eq : !eq) {
                return false;
            }
        } else if (pr->kind == CJQ_SPRED_PATH_LEN) {
            bool eq = ((int64_t)d == pr->int_val);
            if (pr->negated ? eq : !eq) {
                return false;
            }
        }
    }
    return true;
}

static bool cjq_stream_fast_format_path_ondemand(cjq_stream_parser_t *sps) {
    cjq_buf_t *pf = &sps->path_fmt;
    pf->len = 0;
    if (CJQ_UNLIKELY(!cjq_buf_append_ch(pf, '['))) {
        return false;
    }
    uint32_t d = sps->base.depth;
    for (uint32_t i = 0; i < d; ++i) {
        if (i > 0 && CJQ_UNLIKELY(!cjq_buf_append_ch(pf, ','))) {
            return false;
        }
        const cjq_stream_frame_t *fr = &sps->path[i];
        if (fr->is_obj) {
            if (CJQ_UNLIKELY(!cjq_buf_append_json_str(pf, cjq_stream_frame_key(fr), fr->key_len))) {
                return false;
            }
        } else {
            if (CJQ_UNLIKELY(!cjq_buf_append_i64(pf, fr->arr_idx))) {
                return false;
            }
        }
    }
    return true;
}

static bool cjq_stream_fast_emit_leaf_raw(cjq_stream_parser_t *sps,
                                          const cjq_stream_fast_plan_t *plan,
                                          cjq_stream_fast_out_t *out, const char *leaf_ptr,
                                          size_t leaf_len, bool truthy) {
    cjq_buf_t *dst = out->out;
    const char *term = out->line_term;
    size_t term_len = out->line_term_len;

    if (plan->proj == CJQ_SPROJ_LEAF) {
        size_t need = leaf_len + term_len;
        if (CJQ_UNLIKELY(!cjq_buf_ensure_inline(dst, need))) {
            snprintf(out->err_msg, sizeof(out->err_msg), "out of memory");
            out->had_error = true;
            sps->stopped = true;
            return false;
        }
        char *w = dst->data + dst->len;
        if (leaf_len > 0) {
            memcpy(w, leaf_ptr, leaf_len);
            w += leaf_len;
        }
        if (CJQ_LIKELY(term_len == 1)) {
            *w++ = term[0];
        } else if (term_len > 1) {
            memcpy(w, term, term_len);
            w += term_len;
        }
        dst->len = (size_t)(w - dst->data);
        out->emitted_any = true;
        out->last_truthy = truthy;
        if (CJQ_UNLIKELY(!cjq_stream_fast_maybe_flush(out))) {
            sps->stopped = true;
            return false;
        }
        return true;
    }

    if (!plan->inc_path_fmt) {
        if (CJQ_UNLIKELY(!cjq_stream_fast_format_path_ondemand(sps))) {
            snprintf(out->err_msg, sizeof(out->err_msg), "out of memory");
            out->had_error = true;
            sps->stopped = true;
            return false;
        }
    }

    const char *pfmt = sps->path_fmt.data;
    size_t pfmt_len = sps->path_fmt.len;

    if (plan->proj == CJQ_SPROJ_IDENTITY) {
        size_t need = 1u + pfmt_len + 2u + leaf_len + 1u + term_len;
        if (CJQ_UNLIKELY(!cjq_buf_ensure_inline(dst, need))) {
            snprintf(out->err_msg, sizeof(out->err_msg), "out of memory");
            out->had_error = true;
            sps->stopped = true;
            return false;
        }
        char *w = dst->data + dst->len;
        *w++ = '[';
        memcpy(w, pfmt, pfmt_len);
        w += pfmt_len;
        *w++ = ']';
        *w++ = ',';
        if (leaf_len > 0) {
            memcpy(w, leaf_ptr, leaf_len);
            w += leaf_len;
        }
        *w++ = ']';
        if (CJQ_LIKELY(term_len == 1)) {
            *w++ = term[0];
        } else if (term_len > 1) {
            memcpy(w, term, term_len);
            w += term_len;
        }
        dst->len = (size_t)(w - dst->data);
    } else {
        // CJQ_SPROJ_PATH
        size_t need = pfmt_len + 1u + term_len;
        if (CJQ_UNLIKELY(!cjq_buf_ensure_inline(dst, need))) {
            snprintf(out->err_msg, sizeof(out->err_msg), "out of memory");
            out->had_error = true;
            sps->stopped = true;
            return false;
        }
        char *w = dst->data + dst->len;
        memcpy(w, pfmt, pfmt_len);
        w += pfmt_len;
        *w++ = ']';
        if (CJQ_LIKELY(term_len == 1)) {
            *w++ = term[0];
        } else if (term_len > 1) {
            memcpy(w, term, term_len);
            w += term_len;
        }
        dst->len = (size_t)(w - dst->data);
    }

    out->emitted_any = true;
    out->last_truthy = true; // array is always truthy
    if (CJQ_UNLIKELY(!cjq_stream_fast_maybe_flush(out))) {
        sps->stopped = true;
        return false;
    }
    return true;
}

static bool cjq_stream_fast_emit_close(cjq_stream_parser_t *sps,
                                       const cjq_stream_fast_plan_t *plan,
                                       cjq_stream_fast_out_t *out) {
    if (plan->can_skip_close) {
        return true;
    }
    if (!cjq_stream_fast_check_path(sps, plan)) {
        return true;
    }
    if (plan->has_leaf_type_pred && !cjq_stream_fast_check_leaf_type(plan, CJQ_NULL)) {
        return true;
    }

    cjq_buf_t *dst = out->out;
    const char *term = out->line_term;
    size_t term_len = out->line_term_len;

    if (plan->proj == CJQ_SPROJ_LEAF) {
        // On a closing event [path], .[1] evaluates to null
        size_t need = 4u + term_len;
        if (CJQ_UNLIKELY(!cjq_buf_ensure_inline(dst, need))) {
            snprintf(out->err_msg, sizeof(out->err_msg), "out of memory");
            out->had_error = true;
            sps->stopped = true;
            return false;
        }
        char *w = dst->data + dst->len;
        memcpy(w, "null", 4);
        w += 4;
        if (CJQ_LIKELY(term_len == 1)) {
            *w++ = term[0];
        } else if (term_len > 1) {
            memcpy(w, term, term_len);
            w += term_len;
        }
        dst->len = (size_t)(w - dst->data);
        out->emitted_any = true;
        out->last_truthy = false;
        if (CJQ_UNLIKELY(!cjq_stream_fast_maybe_flush(out))) {
            sps->stopped = true;
            return false;
        }
        return true;
    }

    if (!plan->inc_path_fmt) {
        if (CJQ_UNLIKELY(!cjq_stream_fast_format_path_ondemand(sps))) {
            snprintf(out->err_msg, sizeof(out->err_msg), "out of memory");
            out->had_error = true;
            sps->stopped = true;
            return false;
        }
    }

    const char *pfmt = sps->path_fmt.data;
    size_t pfmt_len = sps->path_fmt.len;

    if (plan->proj == CJQ_SPROJ_IDENTITY) {
        size_t need = 1u + pfmt_len + 2u + term_len;
        if (CJQ_UNLIKELY(!cjq_buf_ensure_inline(dst, need))) {
            snprintf(out->err_msg, sizeof(out->err_msg), "out of memory");
            out->had_error = true;
            sps->stopped = true;
            return false;
        }
        char *w = dst->data + dst->len;
        *w++ = '[';
        memcpy(w, pfmt, pfmt_len);
        w += pfmt_len;
        *w++ = ']';
        *w++ = ']';
        if (CJQ_LIKELY(term_len == 1)) {
            *w++ = term[0];
        } else if (term_len > 1) {
            memcpy(w, term, term_len);
            w += term_len;
        }
        dst->len = (size_t)(w - dst->data);
    } else {
        size_t need = pfmt_len + 1u + term_len;
        if (CJQ_UNLIKELY(!cjq_buf_ensure_inline(dst, need))) {
            snprintf(out->err_msg, sizeof(out->err_msg), "out of memory");
            out->had_error = true;
            sps->stopped = true;
            return false;
        }
        char *w = dst->data + dst->len;
        memcpy(w, pfmt, pfmt_len);
        w += pfmt_len;
        *w++ = ']';
        if (CJQ_LIKELY(term_len == 1)) {
            *w++ = term[0];
        } else if (term_len > 1) {
            memcpy(w, term, term_len);
            w += term_len;
        }
        dst->len = (size_t)(w - dst->data);
    }

    out->emitted_any = true;
    out->last_truthy = true;
    if (CJQ_UNLIKELY(!cjq_stream_fast_maybe_flush(out))) {
        sps->stopped = true;
        return false;
    }
    return true;
}

CJQ_NOINLINE static bool cjq_stream_fast_scan_num_slow(cjq_stream_parser_t *sps, bool *out_has_exp) {
    cjq_buf_t *nb = &sps->num_scratch;
    nb->len = 0;
    *out_has_exp = false;

    if (!cjq_stream_have(sps, 1)) {
        if (!sps->read_err) {
            cjq_parse_set_err(&sps->base, "unexpected end of JSON input");
        }
        return false;
    }
    if (*sps->base.p == '-') {
        if (CJQ_UNLIKELY(!cjq_buf_append_ch(nb, '-'))) {
            cjq_parse_set_err(&sps->base, "out of memory");
            return false;
        }
        sps->base.p++;
        if (CJQ_UNLIKELY(!cjq_stream_have(sps, 1))) {
            if (!sps->read_err) {
                cjq_parse_set_err(&sps->base, "unexpected end of number after '-'");
            }
            return false;
        }
    }

    char c = *sps->base.p;
    if (c == '0') {
        if (CJQ_UNLIKELY(!cjq_buf_append_ch(nb, '0'))) {
            cjq_parse_set_err(&sps->base, "out of memory");
            return false;
        }
        sps->base.p++;
        if (cjq_stream_have(sps, 1)) {
            if (*sps->base.p >= '0' && *sps->base.p <= '9') {
                cjq_parse_set_err(&sps->base, "leading zeros are not allowed in JSON numbers");
                return false;
            }
        } else if (sps->read_err) {
            return false;
        }
    } else if (c >= '1' && c <= '9') {
        for (;;) {
            const char *run_s = sps->base.p;
            const char *p = run_s;
            const char *end = sps->base.end;
            while (p < end && *p >= '0' && *p <= '9') {
                p++;
            }
            if (p > run_s) {
                if (CJQ_UNLIKELY(!cjq_buf_append(nb, run_s, (size_t)(p - run_s)))) {
                    cjq_parse_set_err(&sps->base, "out of memory");
                    return false;
                }
                sps->base.p = p;
            }
            if (p < end) {
                break;
            }
            if (!cjq_stream_ensure_slow(sps, 1)) {
                if (sps->read_err) {
                    return false;
                }
                break;
            }
        }
    } else {
        cjq_parse_set_err(&sps->base, "invalid number");
        return false;
    }

    if (cjq_stream_have(sps, 1) && *sps->base.p == '.') {
        if (CJQ_UNLIKELY(!cjq_buf_append_ch(nb, '.'))) {
            cjq_parse_set_err(&sps->base, "out of memory");
            return false;
        }
        sps->base.p++;
        if (CJQ_UNLIKELY(!cjq_stream_have(sps, 1) || *sps->base.p < '0' || *sps->base.p > '9')) {
            if (!sps->read_err) {
                cjq_parse_set_err(&sps->base, "expected digit after decimal point");
            }
            return false;
        }
        for (;;) {
            const char *run_s = sps->base.p;
            const char *p = run_s;
            const char *end = sps->base.end;
            while (p < end && *p >= '0' && *p <= '9') {
                p++;
            }
            if (p > run_s) {
                if (CJQ_UNLIKELY(!cjq_buf_append(nb, run_s, (size_t)(p - run_s)))) {
                    cjq_parse_set_err(&sps->base, "out of memory");
                    return false;
                }
                sps->base.p = p;
            }
            if (p < end) {
                break;
            }
            if (!cjq_stream_ensure_slow(sps, 1)) {
                if (sps->read_err) {
                    return false;
                }
                break;
            }
        }
    } else if (sps->read_err) {
        return false;
    }

    if (cjq_stream_have(sps, 1) && (*sps->base.p == 'e' || *sps->base.p == 'E')) {
        *out_has_exp = true;
        if (CJQ_UNLIKELY(!cjq_buf_append_ch(nb, *sps->base.p))) {
            cjq_parse_set_err(&sps->base, "out of memory");
            return false;
        }
        sps->base.p++;
        if (cjq_stream_have(sps, 1) && (*sps->base.p == '+' || *sps->base.p == '-')) {
            if (CJQ_UNLIKELY(!cjq_buf_append_ch(nb, *sps->base.p))) {
                cjq_parse_set_err(&sps->base, "out of memory");
                return false;
            }
            sps->base.p++;
        } else if (sps->read_err) {
            return false;
        }
        if (CJQ_UNLIKELY(!cjq_stream_have(sps, 1) || *sps->base.p < '0' || *sps->base.p > '9')) {
            if (!sps->read_err) {
                cjq_parse_set_err(&sps->base, "expected digit in number exponent");
            }
            return false;
        }
        for (;;) {
            const char *run_s = sps->base.p;
            const char *p = run_s;
            const char *end = sps->base.end;
            while (p < end && *p >= '0' && *p <= '9') {
                p++;
            }
            if (p > run_s) {
                if (CJQ_UNLIKELY(!cjq_buf_append(nb, run_s, (size_t)(p - run_s)))) {
                    cjq_parse_set_err(&sps->base, "out of memory");
                    return false;
                }
                sps->base.p = p;
            }
            if (p < end) {
                break;
            }
            if (!cjq_stream_ensure_slow(sps, 1)) {
                if (sps->read_err) {
                    return false;
                }
                break;
            }
        }
    } else if (sps->read_err) {
        return false;
    }

    if (CJQ_UNLIKELY(nb->len > UINT32_MAX)) {
        cjq_parse_set_err(&sps->base, "number exceeds maximum length");
        return false;
    }
    return true;
}

static bool cjq_stream_fast_emit_number_text(cjq_stream_parser_t *sps,
                                             const cjq_stream_fast_plan_t *plan,
                                             cjq_stream_fast_out_t *out, const char *num_ptr,
                                             size_t num_len, bool has_exp) {
    if (CJQ_UNLIKELY(has_exp || num_len > 300u)) {
        char stack_buf[320];
        char *nb = stack_buf;
        if (CJQ_UNLIKELY(num_len >= sizeof(stack_buf))) {
            nb = (char *)malloc(num_len + 1u);
            if (CJQ_UNLIKELY(nb == nullptr)) {
                cjq_parse_set_err(&sps->base, "out of memory");
                return false;
            }
        }
        memcpy(nb, num_ptr, num_len);
        nb[num_len] = '\0';
        double d = strtod(nb, nullptr);
        if (nb != stack_buf) {
            free(nb);
        }
        if (!isfinite(d)) {
            if (d < 0.0) {
                num_ptr = "-1.7976931348623157e+308";
                num_len = 24;
            } else {
                num_ptr = "1.7976931348623157e+308";
                num_len = 23;
            }
        }
    }
    return cjq_stream_fast_emit_leaf_raw(sps, plan, out, num_ptr, num_len, true);
}

static bool cjq_stream_fast_handle_number(cjq_stream_parser_t *sps,
                                          const cjq_stream_fast_plan_t *plan,
                                          cjq_stream_fast_out_t *out, bool should_emit) {
    const char *start = sps->base.p;
    const char *p = start;
    const char *end = sps->base.end;
    bool has_exp = false;

    if (*p == '-') {
        p++;
        if (CJQ_UNLIKELY(p >= end)) {
            if (!sps->eof) {
                goto slow_num;
            }
            sps->base.p = p;
            cjq_parse_set_err(&sps->base, "unexpected end of number after '-'");
            return false;
        }
    }

    if (*p == '0') {
        p++;
        if (CJQ_UNLIKELY(p >= end && !sps->eof)) {
            goto slow_num;
        }
        if (CJQ_UNLIKELY(p < end && (unsigned)(*p - '0') <= 9u)) {
            sps->base.p = p;
            cjq_parse_set_err(&sps->base, "leading zeros are not allowed in JSON numbers");
            return false;
        }
    } else if (CJQ_LIKELY((unsigned)(*p - '1') <= 8u)) {
        p++;
        while (p < end && (unsigned)(*p - '0') <= 9u) {
            p++;
        }
        if (CJQ_UNLIKELY(p >= end && !sps->eof)) {
            goto slow_num;
        }
    } else {
        sps->base.p = p;
        cjq_parse_set_err(&sps->base, "invalid number");
        return false;
    }

    if (p < end && *p == '.') {
        p++;
        if (CJQ_UNLIKELY(p >= end && !sps->eof)) {
            goto slow_num;
        }
        if (CJQ_UNLIKELY(p >= end || (unsigned)(*p - '0') > 9u)) {
            sps->base.p = p;
            cjq_parse_set_err(&sps->base, "expected digit after decimal point");
            return false;
        }
        p++;
        while (p < end && (unsigned)(*p - '0') <= 9u) {
            p++;
        }
        if (CJQ_UNLIKELY(p >= end && !sps->eof)) {
            goto slow_num;
        }
    }

    if (CJQ_UNLIKELY(p < end && (*p == 'e' || *p == 'E'))) {
        has_exp = true;
        p++;
        if (CJQ_UNLIKELY(p >= end && !sps->eof)) {
            goto slow_num;
        }
        if (p < end && (*p == '+' || *p == '-')) {
            p++;
            if (CJQ_UNLIKELY(p >= end && !sps->eof)) {
                goto slow_num;
            }
        }
        if (CJQ_UNLIKELY(p >= end || (unsigned)(*p - '0') > 9u)) {
            sps->base.p = p;
            cjq_parse_set_err(&sps->base, "expected digit in number exponent");
            return false;
        }
        p++;
        while (p < end && (unsigned)(*p - '0') <= 9u) {
            p++;
        }
        if (CJQ_UNLIKELY(p >= end && !sps->eof)) {
            goto slow_num;
        }
    }

    sps->base.p = p;
    if (!should_emit || !cjq_stream_fast_check_leaf_type(plan, CJQ_INT)) {
        return true;
    }
    return cjq_stream_fast_emit_number_text(sps, plan, out, start, (size_t)(p - start), has_exp);

slow_num:
    if (CJQ_UNLIKELY(!cjq_stream_fast_scan_num_slow(sps, &has_exp))) {
        return false;
    }
    bool ok = true;
    if (should_emit && cjq_stream_fast_check_leaf_type(plan, CJQ_INT)) {
        ok = cjq_stream_fast_emit_number_text(sps, plan, out, sps->num_scratch.data,
                                              sps->num_scratch.len, has_exp);
    }
    if (CJQ_UNLIKELY(sps->num_scratch.cap > CJQ_STREAM_NUM_SHRINK_CAP)) {
        cjq_buf_destroy(&sps->num_scratch);
    }
    return ok;
}

static bool cjq_stream_fast_handle_string(cjq_stream_parser_t *sps,
                                          const cjq_stream_fast_plan_t *plan,
                                          cjq_stream_fast_out_t *out, bool should_emit) {
    const char *open_q = sps->base.p;
    const char *start = open_q + 1;
    const char *end = sps->base.end;
    bool emit_this = should_emit && cjq_stream_fast_check_leaf_type(plan, CJQ_STR);
    bool emit_raw = (plan->proj == CJQ_SPROJ_LEAF && out->raw_output);

    if (!emit_this) {
        const char *hit = cjq_simd_scan_str(start, end);
        if (CJQ_LIKELY(hit < end && *hit == '"')) {
            sps->base.p = hit + 1;
            return true;
        }
        if (CJQ_UNLIKELY(!cjq_stream_parse_str_slow(sps, start, hit))) {
            return false;
        }
        if (CJQ_UNLIKELY(sps->str_scratch.cap > CJQ_STREAM_STR_SHRINK_CAP)) {
            cjq_buf_destroy(&sps->str_scratch);
        }
        return true;
    }

    const char *hit = emit_raw ? cjq_simd_scan_str(start, end) : cjq_simd_scan_str_esc(start, end);
    if (CJQ_LIKELY(hit < end && *hit == '"')) {
        sps->base.p = hit + 1;
        if (emit_raw) {
            return cjq_stream_fast_emit_leaf_raw(sps, plan, out, start, (size_t)(hit - start),
                                                 true);
        }
        return cjq_stream_fast_emit_leaf_raw(sps, plan, out, open_q, (size_t)(hit + 1 - open_q),
                                             true);
    }

    if (hit < end && (uint8_t)*hit == 0x7Fu) {
        hit = cjq_simd_scan_str(hit + 1, end);
    }
    if (CJQ_UNLIKELY(!cjq_stream_parse_str_slow(sps, start, hit))) {
        return false;
    }
    const char *sdata = sps->str_scratch.data ? sps->str_scratch.data : "";
    size_t slen = sps->str_scratch.len;

    bool ok = true;
    if (emit_raw) {
        if (CJQ_UNLIKELY(out->raw_output0 && slen > 0 && memchr(sdata, '\0', slen) != nullptr)) {
            snprintf(out->err_msg, sizeof(out->err_msg),
                     "Cannot dump a string containing NUL with --raw-output0");
            out->had_error = true;
            sps->stopped = true;
            ok = false;
        } else {
            ok = cjq_stream_fast_emit_leaf_raw(sps, plan, out, sdata, slen, true);
        }
    } else {
        // Re-encode escaped/0x7F string into num_scratch (reusable scratch buffer) and emit
        sps->num_scratch.len = 0;
        if (CJQ_UNLIKELY(!cjq_buf_append_json_str(&sps->num_scratch, sdata, slen))) {
            snprintf(out->err_msg, sizeof(out->err_msg), "out of memory");
            out->had_error = true;
            sps->stopped = true;
            ok = false;
        } else {
            ok = cjq_stream_fast_emit_leaf_raw(sps, plan, out, sps->num_scratch.data,
                                               sps->num_scratch.len, true);
        }
        if (CJQ_UNLIKELY(sps->num_scratch.cap > CJQ_STREAM_NUM_SHRINK_CAP)) {
            cjq_buf_destroy(&sps->num_scratch);
        }
    }
    if (CJQ_UNLIKELY(sps->str_scratch.cap > CJQ_STREAM_STR_SHRINK_CAP)) {
        cjq_buf_destroy(&sps->str_scratch);
    }
    return ok;
}

static bool cjq_stream_fast_handle_scalar(cjq_stream_parser_t *sps,
                                          const cjq_stream_fast_plan_t *plan,
                                          cjq_stream_fast_out_t *out, bool should_emit) {
    char c = *sps->base.p;
    switch (c) {
    case '"':
        return cjq_stream_fast_handle_string(sps, plan, out, should_emit);
    case '0':
    case '1':
    case '2':
    case '3':
    case '4':
    case '5':
    case '6':
    case '7':
    case '8':
    case '9':
        return cjq_stream_fast_handle_number(sps, plan, out, should_emit);
    case 't':
        if (CJQ_LIKELY(cjq_stream_have(sps, 4) && memcmp(sps->base.p, "true", 4) == 0)) {
            sps->base.p += 4;
            if (CJQ_UNLIKELY(cjq_stream_have(sps, 1) &&
                             cjq_parse_is_ident_u8((uint8_t)*sps->base.p))) {
                cjq_parse_set_err(&sps->base, "invalid literal");
                return false;
            }
            if (CJQ_UNLIKELY(sps->read_err)) {
                return false;
            }
            if (!should_emit || !cjq_stream_fast_check_leaf_type(plan, CJQ_TRUE)) {
                return true;
            }
            return cjq_stream_fast_emit_leaf_raw(sps, plan, out, "true", 4, true);
        }
        if (!sps->read_err) {
            cjq_parse_set_err(&sps->base, "invalid literal");
        }
        return false;
    case 'f':
        if (CJQ_LIKELY(cjq_stream_have(sps, 5) && memcmp(sps->base.p, "false", 5) == 0)) {
            sps->base.p += 5;
            if (CJQ_UNLIKELY(cjq_stream_have(sps, 1) &&
                             cjq_parse_is_ident_u8((uint8_t)*sps->base.p))) {
                cjq_parse_set_err(&sps->base, "invalid literal");
                return false;
            }
            if (CJQ_UNLIKELY(sps->read_err)) {
                return false;
            }
            if (!should_emit || !cjq_stream_fast_check_leaf_type(plan, CJQ_FALSE)) {
                return true;
            }
            return cjq_stream_fast_emit_leaf_raw(sps, plan, out, "false", 5, false);
        }
        if (!sps->read_err) {
            cjq_parse_set_err(&sps->base, "invalid literal");
        }
        return false;
    case 'n':
        if (!cjq_stream_have(sps, 2)) {
            if (!sps->read_err) {
                cjq_parse_set_err(&sps->base, "invalid literal");
            }
            return false;
        }
        if (CJQ_LIKELY(sps->base.p[1] == 'u')) {
            if (CJQ_LIKELY(cjq_stream_have(sps, 4) && memcmp(sps->base.p, "null", 4) == 0)) {
                sps->base.p += 4;
                if (CJQ_UNLIKELY(cjq_stream_have(sps, 1) &&
                                 cjq_parse_is_ident_u8((uint8_t)*sps->base.p))) {
                    cjq_parse_set_err(&sps->base, "invalid literal");
                    return false;
                }
                if (CJQ_UNLIKELY(sps->read_err)) {
                    return false;
                }
                if (!should_emit || !cjq_stream_fast_check_leaf_type(plan, CJQ_NULL)) {
                    return true;
                }
                return cjq_stream_fast_emit_leaf_raw(sps, plan, out, "null", 4, false);
            }
        } else if (sps->base.p[1] == 'a') {
            if (cjq_stream_have(sps, 3) && memcmp(sps->base.p, "nan", 3) == 0) {
                sps->base.p += 3;
                if (cjq_stream_have(sps, 1) && cjq_parse_is_ident_u8((uint8_t)*sps->base.p)) {
                    return cjq_stream_invalid_nan_ident(sps, "nan", 3);
                }
                if (CJQ_UNLIKELY(sps->read_err)) {
                    return false;
                }
                if (!should_emit || !cjq_stream_fast_check_leaf_type(plan, CJQ_NUM)) {
                    return true;
                }
                // NaN is a number (truthy in jq) that formats as "null"
                return cjq_stream_fast_emit_leaf_raw(sps, plan, out, "null", 4, true);
            }
        }
        if (!sps->read_err) {
            cjq_parse_set_err(&sps->base, "invalid literal");
        }
        return false;
    case 'N':
        if (cjq_stream_have(sps, 3) && memcmp(sps->base.p, "NaN", 3) == 0) {
            sps->base.p += 3;
            if (cjq_stream_have(sps, 1) && cjq_parse_is_ident_u8((uint8_t)*sps->base.p)) {
                return cjq_stream_invalid_nan_ident(sps, "NaN", 3);
            }
            if (CJQ_UNLIKELY(sps->read_err)) {
                return false;
            }
            if (!should_emit || !cjq_stream_fast_check_leaf_type(plan, CJQ_NUM)) {
                return true;
            }
            return cjq_stream_fast_emit_leaf_raw(sps, plan, out, "null", 4, true);
        }
        if (!sps->read_err) {
            cjq_parse_set_err(&sps->base, "invalid literal");
        }
        return false;
    case 'I':
        if (cjq_stream_have(sps, 8) && memcmp(sps->base.p, "Infinity", 8) == 0) {
            sps->base.p += 8;
            if (cjq_stream_have(sps, 1) && cjq_parse_is_ident_u8((uint8_t)*sps->base.p)) {
                cjq_parse_set_err(&sps->base, "invalid literal");
                return false;
            }
            if (CJQ_UNLIKELY(sps->read_err)) {
                return false;
            }
            if (!should_emit || !cjq_stream_fast_check_leaf_type(plan, CJQ_NUM)) {
                return true;
            }
            return cjq_stream_fast_emit_leaf_raw(sps, plan, out, "1.7976931348623157e+308", 23,
                                                 true);
        }
        if (!sps->read_err) {
            cjq_parse_set_err(&sps->base, "invalid literal");
        }
        return false;
    case '-':
        if (!cjq_stream_have(sps, 2)) {
            if (!sps->read_err) {
                cjq_parse_set_err(&sps->base, "unexpected end of number after '-'");
            }
            return false;
        }
        if (CJQ_UNLIKELY(sps->base.p[1] == 'I')) {
            if (cjq_stream_have(sps, 9) && memcmp(sps->base.p, "-Infinity", 9) == 0) {
                sps->base.p += 9;
                if (cjq_stream_have(sps, 1) && cjq_parse_is_ident_u8((uint8_t)*sps->base.p)) {
                    cjq_parse_set_err(&sps->base, "invalid literal");
                    return false;
                }
                if (CJQ_UNLIKELY(sps->read_err)) {
                    return false;
                }
                if (!should_emit || !cjq_stream_fast_check_leaf_type(plan, CJQ_NUM)) {
                    return true;
                }
                return cjq_stream_fast_emit_leaf_raw(sps, plan, out, "-1.7976931348623157e+308", 24,
                                                     true);
            }
            if (!sps->read_err) {
                cjq_parse_set_err(&sps->base, "invalid literal");
            }
            return false;
        }
        if (CJQ_UNLIKELY(sps->base.p[1] == 'N' || sps->base.p[1] == 'n')) {
            if (cjq_stream_have(sps, 4) && (memcmp(sps->base.p, "-NaN", 4) == 0 ||
                                            memcmp(sps->base.p, "-nan", 4) == 0)) {
                char pref[4];
                memcpy(pref, sps->base.p, 4);
                sps->base.p += 4;
                if (cjq_stream_have(sps, 1) && cjq_parse_is_ident_u8((uint8_t)*sps->base.p)) {
                    return cjq_stream_invalid_nan_ident(sps, pref, 4);
                }
                if (CJQ_UNLIKELY(sps->read_err)) {
                    return false;
                }
                if (!should_emit || !cjq_stream_fast_check_leaf_type(plan, CJQ_NUM)) {
                    return true;
                }
                return cjq_stream_fast_emit_leaf_raw(sps, plan, out, "null", 4, true);
            }
            if (!sps->read_err) {
                cjq_parse_set_err(&sps->base, "invalid literal");
            }
            return false;
        }
        return cjq_stream_fast_handle_number(sps, plan, out, should_emit);
    default:
        cjq_parse_set_err(&sps->base, "unexpected character in JSON");
        return false;
    }
}

static bool cjq_stream_fast_parse_key(cjq_stream_parser_t *sps, const cjq_stream_fast_plan_t *plan,
                                      uint32_t frame_idx) {
    const char *open_q = sps->base.p;
    const char *start = open_q + 1;
    const char *end = sps->base.end;

    if (!plan->needs_path_keys && !plan->inc_path_fmt) {
        const char *hit = cjq_simd_scan_str(start, end);
        if (CJQ_LIKELY(hit < end && *hit == '"')) {
            sps->base.p = hit + 1;
            return true;
        }
        if (CJQ_UNLIKELY(!cjq_stream_parse_str_slow(sps, start, hit))) {
            return false;
        }
        if (CJQ_UNLIKELY(sps->str_scratch.cap > CJQ_STREAM_STR_SHRINK_CAP)) {
            cjq_buf_destroy(&sps->str_scratch);
        }
        return true;
    }

    if (plan->inc_path_fmt) {
        sps->path_fmt.len = sps->path[frame_idx].fmt_start;
        const char *hit = cjq_simd_scan_str_esc(start, end);
        if (CJQ_LIKELY(hit < end && *hit == '"')) {
            sps->base.p = hit + 1;
            size_t qlen = (size_t)(hit + 1 - open_q);
            size_t need = qlen + (frame_idx > 0 ? 1u : 0u);
            if (CJQ_UNLIKELY(!cjq_buf_ensure_inline(&sps->path_fmt, need))) {
                cjq_parse_set_err(&sps->base, "out of memory");
                return false;
            }
            char *w = sps->path_fmt.data + sps->path_fmt.len;
            if (frame_idx > 0) {
                *w++ = ',';
            }
            memcpy(w, open_q, qlen);
            sps->path_fmt.len += need;
            if (plan->needs_path_keys) {
                return cjq_stream_frame_set_key(sps, frame_idx, start, (size_t)(hit - start), true);
            }
            return true;
        }
        if (hit < end && (uint8_t)*hit == 0x7Fu) {
            hit = cjq_simd_scan_str(hit + 1, end);
        }
        if (CJQ_UNLIKELY(!cjq_stream_parse_str_slow(sps, start, hit))) {
            return false;
        }
        const char *sdata = sps->str_scratch.data ? sps->str_scratch.data : "";
        size_t slen = sps->str_scratch.len;
        if (frame_idx > 0 && CJQ_UNLIKELY(!cjq_buf_append_ch(&sps->path_fmt, ','))) {
            cjq_parse_set_err(&sps->base, "out of memory");
            return false;
        }
        if (CJQ_UNLIKELY(!cjq_buf_append_json_str(&sps->path_fmt, sdata, slen))) {
            cjq_parse_set_err(&sps->base, "out of memory");
            return false;
        }
        bool ok = true;
        if (plan->needs_path_keys) {
            ok = cjq_stream_frame_set_key(sps, frame_idx, sdata, slen, false);
        }
        if (CJQ_UNLIKELY(sps->str_scratch.cap > CJQ_STREAM_STR_SHRINK_CAP)) {
            cjq_buf_destroy(&sps->str_scratch);
        }
        return ok;
    }

    // needs_path_keys && !inc_path_fmt: fast inline copy for short unescaped keys
    const char *hit = cjq_simd_scan_str(start, end);
    if (CJQ_LIKELY(hit < end && *hit == '"')) {
        sps->base.p = hit + 1;
        size_t klen = (size_t)(hit - start);
        cjq_stream_frame_t *fr = &sps->path[frame_idx];
        if (CJQ_LIKELY(klen <= CJQ_STREAM_KEY_INLINE_CAP && fr->key_heap_cap == 0)) {
            fr->key_view = nullptr;
            fr->key_len = klen;
            fr->key_uses_heap = false;
            if (klen > 0) {
                memcpy(fr->key_inline, start, klen);
            }
            return true;
        }
        return cjq_stream_frame_set_key(sps, frame_idx, start, klen, true);
    }
    if (CJQ_UNLIKELY(!cjq_stream_parse_str_slow(sps, start, hit))) {
        return false;
    }
    bool ok = cjq_stream_frame_set_key(sps, frame_idx,
                                       sps->str_scratch.data ? sps->str_scratch.data : "",
                                       sps->str_scratch.len, false);
    if (CJQ_UNLIKELY(sps->str_scratch.cap > CJQ_STREAM_STR_SHRINK_CAP)) {
        cjq_buf_destroy(&sps->str_scratch);
    }
    return ok;
}

static inline void cjq_stream_fast_pop_frame(cjq_stream_parser_t *sps,
                                             const cjq_stream_fast_plan_t *plan) {
    uint32_t d = sps->base.depth - 1u;
    if (plan->inc_path_fmt) {
        sps->path_fmt.len = sps->path[d].fmt_start;
        if (CJQ_UNLIKELY(d == 0 && sps->path_fmt.cap > CJQ_STREAM_STR_SHRINK_CAP)) {
            cjq_buf_destroy(&sps->path_fmt);
            (void)cjq_buf_append_ch(&sps->path_fmt, '[');
        }
    }
    cjq_stream_pop_frame(sps);
}

CJQ_NOINLINE static bool cjq_stream_fast_parse_value(cjq_stream_parser_t *sps,
                                                     const cjq_stream_fast_plan_t *plan,
                                                     cjq_stream_fast_out_t *out);

static bool cjq_stream_fast_parse_array(cjq_stream_parser_t *sps,
                                        const cjq_stream_fast_plan_t *plan,
                                        cjq_stream_fast_out_t *out) {
    if (CJQ_UNLIKELY(sps->base.depth >= CJQ_MAX_DEPTH)) {
        cjq_parse_set_err(&sps->base, "Exceeds depth limit for parsing");
        return false;
    }
    sps->base.p++;
    if (CJQ_UNLIKELY(!cjq_stream_skip_ws(sps))) {
        if (!sps->read_err) {
            cjq_parse_set_err(&sps->base, "unterminated array");
        }
        return false;
    }

    if (*sps->base.p == ']') {
        sps->base.p++;
        if (plan->skip_all_leaves || !cjq_stream_fast_check_path(sps, plan) ||
            !cjq_stream_fast_check_leaf_type(plan, CJQ_ARR)) {
            return true;
        }
        return cjq_stream_fast_emit_leaf_raw(sps, plan, out, "[]", 2, true);
    }

    uint32_t my_idx = sps->base.depth;
    if (CJQ_UNLIKELY(!cjq_stream_push_frame(sps, false))) {
        return false;
    }
    if (plan->inc_path_fmt) {
        sps->path[my_idx].fmt_start = sps->path_fmt.len;
        if (CJQ_UNLIKELY(!cjq_buf_append(&sps->path_fmt, my_idx > 0 ? ",0" : "0",
                                         my_idx > 0 ? 2u : 1u))) {
            cjq_stream_fast_pop_frame(sps, plan);
            cjq_parse_set_err(&sps->base, "out of memory");
            return false;
        }
    }

    for (;;) {
        char vc = *sps->base.p;
        bool val_ok;
        if (CJQ_LIKELY(vc != '{' && vc != '[')) {
            bool should_emit = !plan->skip_all_leaves && cjq_stream_fast_check_path(sps, plan);
            val_ok = cjq_stream_fast_handle_scalar(sps, plan, out, should_emit);
        } else {
            val_ok = cjq_stream_fast_parse_value(sps, plan, out);
        }
        if (CJQ_UNLIKELY(!val_ok)) {
            cjq_stream_fast_pop_frame(sps, plan);
            return false;
        }
        if (CJQ_UNLIKELY(!cjq_stream_skip_ws(sps))) {
            cjq_stream_fast_pop_frame(sps, plan);
            if (!sps->read_err) {
                cjq_parse_set_err(&sps->base, "unterminated array");
            }
            return false;
        }
        char c = *sps->base.p;
        if (c == ',') {
            sps->base.p++;
            if (CJQ_UNLIKELY(!cjq_stream_skip_ws(sps))) {
                cjq_stream_fast_pop_frame(sps, plan);
                if (!sps->read_err) {
                    cjq_parse_set_err(&sps->base, "unterminated array");
                }
                return false;
            }
            if (CJQ_UNLIKELY(*sps->base.p == ']')) {
                cjq_stream_fast_pop_frame(sps, plan);
                cjq_parse_set_err(&sps->base, "trailing comma in array");
                return false;
            }
            int64_t next_idx = ++sps->path[my_idx].arr_idx;
            if (plan->inc_path_fmt) {
                sps->path_fmt.len = sps->path[my_idx].fmt_start;
                if (my_idx > 0 && CJQ_UNLIKELY(!cjq_buf_append_ch(&sps->path_fmt, ','))) {
                    cjq_stream_fast_pop_frame(sps, plan);
                    cjq_parse_set_err(&sps->base, "out of memory");
                    return false;
                }
                if (CJQ_UNLIKELY(!cjq_buf_append_i64(&sps->path_fmt, next_idx))) {
                    cjq_stream_fast_pop_frame(sps, plan);
                    cjq_parse_set_err(&sps->base, "out of memory");
                    return false;
                }
            }
            continue;
        }
        if (CJQ_LIKELY(c == ']')) {
            sps->base.p++;
            bool ok = cjq_stream_fast_emit_close(sps, plan, out);
            cjq_stream_fast_pop_frame(sps, plan);
            return ok;
        }
        cjq_stream_fast_pop_frame(sps, plan);
        cjq_parse_set_err(&sps->base, "expected ',' or ']' in array");
        return false;
    }
}

static bool cjq_stream_fast_parse_object(cjq_stream_parser_t *sps,
                                         const cjq_stream_fast_plan_t *plan,
                                         cjq_stream_fast_out_t *out) {
    if (CJQ_UNLIKELY(sps->base.depth >= CJQ_MAX_DEPTH)) {
        cjq_parse_set_err(&sps->base, "Exceeds depth limit for parsing");
        return false;
    }
    sps->base.p++;
    if (CJQ_UNLIKELY(!cjq_stream_skip_ws(sps))) {
        if (!sps->read_err) {
            cjq_parse_set_err(&sps->base, "unterminated object");
        }
        return false;
    }

    if (*sps->base.p == '}') {
        sps->base.p++;
        if (plan->skip_all_leaves || !cjq_stream_fast_check_path(sps, plan) ||
            !cjq_stream_fast_check_leaf_type(plan, CJQ_OBJ)) {
            return true;
        }
        return cjq_stream_fast_emit_leaf_raw(sps, plan, out, "{}", 2, true);
    }

    uint32_t my_idx = sps->base.depth;
    if (CJQ_UNLIKELY(!cjq_stream_push_frame(sps, true))) {
        return false;
    }
    if (plan->inc_path_fmt) {
        sps->path[my_idx].fmt_start = sps->path_fmt.len;
    }

    for (;;) {
        if (CJQ_UNLIKELY(*sps->base.p != '"')) {
            cjq_stream_fast_pop_frame(sps, plan);
            cjq_parse_set_err(&sps->base, "expected string key in object");
            return false;
        }
        if (CJQ_UNLIKELY(!cjq_stream_fast_parse_key(sps, plan, my_idx))) {
            cjq_stream_fast_pop_frame(sps, plan);
            return false;
        }
        if (CJQ_UNLIKELY(!cjq_stream_skip_ws(sps) || *sps->base.p != ':')) {
            cjq_stream_fast_pop_frame(sps, plan);
            if (!sps->read_err) {
                cjq_parse_set_err(&sps->base, "expected ':' after object key");
            }
            return false;
        }
        sps->base.p++;
        if (CJQ_UNLIKELY(!cjq_stream_skip_ws(sps))) {
            cjq_stream_fast_pop_frame(sps, plan);
            if (!sps->read_err) {
                cjq_parse_set_err(&sps->base, "unexpected end of JSON input");
            }
            return false;
        }
        char vc = *sps->base.p;
        bool val_ok;
        if (CJQ_LIKELY(vc != '{' && vc != '[')) {
            bool should_emit = !plan->skip_all_leaves && cjq_stream_fast_check_path(sps, plan);
            val_ok = cjq_stream_fast_handle_scalar(sps, plan, out, should_emit);
        } else {
            val_ok = cjq_stream_fast_parse_value(sps, plan, out);
        }
        if (CJQ_UNLIKELY(!val_ok)) {
            cjq_stream_fast_pop_frame(sps, plan);
            return false;
        }
        if (CJQ_UNLIKELY(!cjq_stream_skip_ws(sps))) {
            cjq_stream_fast_pop_frame(sps, plan);
            if (!sps->read_err) {
                cjq_parse_set_err(&sps->base, "unterminated object");
            }
            return false;
        }
        char c = *sps->base.p;
        if (c == ',') {
            sps->base.p++;
            if (CJQ_UNLIKELY(!cjq_stream_skip_ws(sps))) {
                cjq_stream_fast_pop_frame(sps, plan);
                if (!sps->read_err) {
                    cjq_parse_set_err(&sps->base, "unterminated object");
                }
                return false;
            }
            if (CJQ_UNLIKELY(*sps->base.p == '}')) {
                cjq_stream_fast_pop_frame(sps, plan);
                cjq_parse_set_err(&sps->base, "trailing comma in object");
                return false;
            }
            continue;
        }
        if (CJQ_LIKELY(c == '}')) {
            sps->base.p++;
            bool ok = cjq_stream_fast_emit_close(sps, plan, out);
            cjq_stream_fast_pop_frame(sps, plan);
            return ok;
        }
        cjq_stream_fast_pop_frame(sps, plan);
        cjq_parse_set_err(&sps->base, "expected ',' or '}' in object");
        return false;
    }
}

static bool cjq_stream_fast_parse_value(cjq_stream_parser_t *sps,
                                        const cjq_stream_fast_plan_t *plan,
                                        cjq_stream_fast_out_t *out) {
    if (CJQ_UNLIKELY(!cjq_stream_have(sps, 1))) {
        if (!sps->read_err) {
            cjq_parse_set_err(&sps->base, "unexpected end of JSON input");
        }
        return false;
    }
    char c = *sps->base.p;
    if (c == '{') {
        return cjq_stream_fast_parse_object(sps, plan, out);
    }
    if (c == '[') {
        return cjq_stream_fast_parse_array(sps, plan, out);
    }
    bool should_emit = !plan->skip_all_leaves && cjq_stream_fast_check_path(sps, plan);
    return cjq_stream_fast_handle_scalar(sps, plan, out, should_emit);
}

cjq_parse_status_t cjq_json_stream_fast_fd_ex(int fd, size_t chunk_size,
                                              const cjq_stream_fast_plan_t *plan,
                                              cjq_stream_fast_out_t *out, char *err_buf,
                                              size_t err_cap, bool *is_read_err) {
    if (err_buf != nullptr && err_cap > 0) {
        err_buf[0] = '\0';
    }
    if (is_read_err != nullptr) {
        *is_read_err = false;
    }

    size_t read_step = (chunk_size == 0) ? CJQ_STREAM_DEFAULT_CHUNK : chunk_size;
    size_t buf_cap = (read_step < CJQ_STREAM_MIN_BUF_CAP) ? CJQ_STREAM_MIN_BUF_CAP : read_step;
    char *buf = (char *)malloc(buf_cap);
    if (CJQ_UNLIKELY(buf == nullptr)) {
        if (err_buf != nullptr && err_cap > 0) {
            snprintf(err_buf, err_cap, "out of memory");
        }
        return CJQ_PARSE_ERR;
    }

    cjq_stream_parser_t sps = {};
    sps.base.p = buf;
    sps.base.end = buf;
    sps.base.err_buf = err_buf;
    sps.base.err_cap = err_cap;
    sps.base.depth = 0;
    sps.path = sps.inline_path;
    sps.path_vals = sps.inline_path_vals;
    sps.path_cap = CJQ_STREAM_INLINE_CAP;
    sps.path_on_heap = false;
    sps.stopped = false;
    sps.copy_to_arena = false;
    sps.fd = fd;
    sps.buf = buf;
    sps.buf_cap = buf_cap;
    sps.read_step = read_step;
    sps.eof = false;
    sps.read_err = false;

    if (plan->inc_path_fmt) {
        if (CJQ_UNLIKELY(!cjq_buf_reserve(&sps.path_fmt, 256) ||
                         !cjq_buf_append_ch(&sps.path_fmt, '['))) {
            if (err_buf != nullptr && err_cap > 0) {
                snprintf(err_buf, err_cap, "out of memory");
            }
            cjq_stream_parser_destroy(&sps);
            return CJQ_PARSE_ERR;
        }
    }

    // Strip optional leading UTF-8 BOM without over-reading pipes on non-BOM inputs
    if (cjq_stream_have(&sps, 1) && (uint8_t)sps.base.p[0] == 0xEFu) {
        if (cjq_stream_have(&sps, 3) && (uint8_t)sps.base.p[1] == 0xBBu &&
            (uint8_t)sps.base.p[2] == 0xBFu) {
            sps.base.p += 3;
        }
    }

    cjq_parse_status_t status = CJQ_PARSE_OK;
    if (sps.read_err) {
        status = CJQ_PARSE_ERR;
    } else {
        for (;;) {
            if (!cjq_stream_skip_ws(&sps)) {
                if (sps.read_err) {
                    status = CJQ_PARSE_ERR;
                }
                break;
            }
            if (!cjq_stream_fast_parse_value(&sps, plan, out)) {
                status = sps.stopped ? CJQ_PARSE_STOPPED : CJQ_PARSE_ERR;
                break;
            }
        }
    }

    if (is_read_err != nullptr) {
        *is_read_err = sps.read_err;
    }
    cjq_stream_parser_destroy(&sps);
    return status;
}

cjq_parse_status_t cjq_json_stream_fast_fd(int fd, const cjq_stream_fast_plan_t *plan,
                                           cjq_stream_fast_out_t *out, char *err_buf,
                                           size_t err_cap, bool *is_read_err) {
    return cjq_json_stream_fast_fd_ex(fd, CJQ_STREAM_DEFAULT_CHUNK, plan, out, err_buf, err_cap,
                                      is_read_err);
}
