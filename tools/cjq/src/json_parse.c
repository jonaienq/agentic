#include "json_parse.h"

#include "simd.h"

#include <math.h>
#include <stdio.h>

static constexpr uint32_t CJQ_MAX_DEPTH = 10000;

typedef struct {
    cjq_arena_t *a;
    const char *p;
    const char *end;
    char *err_buf;
    size_t err_cap;
    uint32_t depth;
} cjq_parser_t;

CJQ_COLD static void cjq_parse_set_err(cjq_parser_t *ps, const char *msg) {
    if (ps->err_buf != nullptr && ps->err_cap > 0) {
        snprintf(ps->err_buf, ps->err_cap, "%s", msg);
    }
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

static inline bool cjq_parse_str_key_heap(cjq_parser_t *ps, const char **out_ptr, char **out_owned,
                                          size_t *out_len) {
    // Caller guarantees ps->p < ps->end && *ps->p == '"'
    const char *start = ps->p + 1;
    const char *hit = cjq_simd_scan_str(start, ps->end);
    if (CJQ_LIKELY(hit < ps->end && *hit == '"')) {
        *out_ptr = start;
        *out_owned = nullptr;
        *out_len = (size_t)(hit - start);
        ps->p = hit + 1;
        return true;
    }
    const char *escaped = nullptr;
    if (!cjq_parse_str_escaped_ex(ps, start, hit, true, &escaped, out_len)) {
        return false;
    }
    *out_ptr = escaped;
    *out_owned = (char *)(uintptr_t)escaped;
    return true;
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
        if (p < end && *p >= '0' && *p <= '9') {
            ps->p = p;
            cjq_parse_set_err(ps, "leading zeros are not allowed in JSON numbers");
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
    } else {
        ps->p = p;
        cjq_parse_set_err(ps, "invalid number");
        return false;
    }

    bool is_float = false;
    if (p < end && *p == '.') {
        is_float = true;
        p++;
        if (CJQ_UNLIKELY(p >= end || *p < '0' || *p > '9')) {
            ps->p = p;
            cjq_parse_set_err(ps, "expected digit after decimal point");
            return false;
        }
        p++;
        while (p < end && *p >= '0' && *p <= '9') {
            p++;
        }
    }

    if (p < end && (*p == 'e' || *p == 'E')) {
        is_float = true;
        p++;
        if (p < end && (*p == '+' || *p == '-')) {
            p++;
        }
        if (CJQ_UNLIKELY(p >= end || *p < '0' || *p > '9')) {
            ps->p = p;
            cjq_parse_set_err(ps, "expected digit in number exponent");
            return false;
        }
        p++;
        while (p < end && *p >= '0' && *p <= '9') {
            p++;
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

    return cjq_parse_double_leaf(ps, start, raw_len, out);
}

CJQ_NOINLINE static bool cjq_parse_value(cjq_parser_t *ps, cjq_val_t *out);

static bool cjq_parse_array(cjq_parser_t *ps, cjq_val_t *out) {
    if (CJQ_UNLIKELY(ps->depth >= CJQ_MAX_DEPTH)) {
        cjq_parse_set_err(ps, "Exceeds depth limit for parsing");
        return false;
    }
    ps->depth++;
    ps->p = cjq_simd_skip_ws(ps->p + 1, ps->end);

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
        ps->p = cjq_simd_skip_ws(ps->p, ps->end);
        if (CJQ_UNLIKELY(ps->p >= ps->end)) {
            ps->depth--;
            cjq_parse_set_err(ps, "unterminated array");
            return false;
        }
        char c = *ps->p;
        if (c == ',') {
            ps->p = cjq_simd_skip_ws(ps->p + 1, ps->end);
            if (CJQ_UNLIKELY(ps->p < ps->end && *ps->p == ']')) {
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
    ps->p = cjq_simd_skip_ws(ps->p + 1, ps->end);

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
        ps->p = cjq_simd_skip_ws(ps->p, ps->end);
        if (CJQ_UNLIKELY(ps->p >= ps->end || *ps->p != ':')) {
            ps->depth--;
            cjq_parse_set_err(ps, "expected ':' after object key");
            return false;
        }
        ps->p = cjq_simd_skip_ws(ps->p + 1, ps->end);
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
        ps->p = cjq_simd_skip_ws(ps->p, ps->end);
        if (CJQ_UNLIKELY(ps->p >= ps->end)) {
            ps->depth--;
            cjq_parse_set_err(ps, "unterminated object");
            return false;
        }
        char c = *ps->p;
        if (c == ',') {
            ps->p = cjq_simd_skip_ws(ps->p + 1, ps->end);
            if (CJQ_UNLIKELY(ps->p < ps->end && *ps->p == '}')) {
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

cjq_parse_status_t cjq_json_parse_one(cjq_arena_t *a, const char **pos, const char *end,
                                      cjq_val_t *out, char *err_buf, size_t err_cap) {
    if (err_buf != nullptr && err_cap > 0) {
        err_buf[0] = '\0';
    }
    const char *p = cjq_simd_skip_ws(*pos, end);
    if (p >= end) {
        *pos = p;
        return CJQ_PARSE_EOF;
    }

    cjq_parser_t ps = {
        .a = a,
        .p = p,
        .end = end,
        .err_buf = err_buf,
        .err_cap = err_cap,
        .depth = 0,
    };

    if (CJQ_UNLIKELY(!cjq_parse_value(&ps, out))) {
        *pos = ps.p;
        return CJQ_PARSE_ERR;
    }
    *pos = ps.p;
    return CJQ_PARSE_OK;
}

// ============================================================================
// Streaming JSON Parser (`--stream`): O(depth) memory, jq 1.8.2 parity
// ============================================================================

static constexpr uint32_t CJQ_STREAM_INLINE_CAP = 32;

typedef struct {
    const char *key_ptr;
    char *key_owned;
    size_t key_len;
    int64_t arr_idx;
    bool is_obj;
} cjq_stream_frame_t;

typedef struct {
    cjq_parser_t base;
    cjq_stream_event_fn on_event;
    void *udata;
    cjq_stream_frame_t *path;
    uint32_t path_cap;
    bool path_on_heap;
    bool stopped;
    cjq_stream_frame_t inline_path[CJQ_STREAM_INLINE_CAP];
} cjq_stream_parser_t;

static bool cjq_stream_push_frame(cjq_stream_parser_t *sps, cjq_stream_frame_t frame) {
    uint32_t d = sps->base.depth;
    if (CJQ_UNLIKELY(d >= CJQ_MAX_DEPTH)) {
        cjq_parse_set_err(&sps->base, "Exceeds depth limit for parsing");
        return false;
    }
    if (CJQ_UNLIKELY(d >= sps->path_cap)) {
        uint32_t new_cap = sps->path_cap * 2;
        if (new_cap < d + 1) {
            new_cap = d + 1;
        }
        cjq_stream_frame_t *np = nullptr;
        if (sps->path_on_heap) {
            np = (cjq_stream_frame_t *)realloc(sps->path,
                                               (size_t)new_cap * sizeof(cjq_stream_frame_t));
        } else {
            np = (cjq_stream_frame_t *)malloc((size_t)new_cap * sizeof(cjq_stream_frame_t));
            if (np != nullptr) {
                memcpy(np, sps->path, (size_t)d * sizeof(cjq_stream_frame_t));
            }
        }
        if (CJQ_UNLIKELY(np == nullptr)) {
            cjq_parse_set_err(&sps->base, "out of memory");
            return false;
        }
        sps->path = np;
        sps->path_cap = new_cap;
        sps->path_on_heap = true;
    }
    sps->path[d] = frame;
    sps->base.depth = d + 1;
    return true;
}

static inline void cjq_stream_pop_frame(cjq_stream_parser_t *sps) {
    uint32_t d = sps->base.depth - 1;
    free(sps->path[d].key_owned);
    sps->path[d].key_owned = nullptr;
    sps->base.depth = d;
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
            if (sps->path[i].key_owned != nullptr) {
                seg = cjq_str_copy(a, sps->path[i].key_owned, sps->path[i].key_len);
            } else {
                seg = cjq_str_view(a, sps->path[i].key_ptr, sps->path[i].key_len);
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
    cjq_val_t path_arr;
    if (CJQ_UNLIKELY(!cjq_stream_build_path(sps, &path_arr))) {
        return false;
    }
    cjq_val_t ev = cjq_arr_new(sps->base.a, 2);
    if (CJQ_UNLIKELY(ev.kind != CJQ_ARR || !cjq_arr_push(sps->base.a, ev, path_arr) ||
                     !cjq_arr_push(sps->base.a, ev, leaf))) {
        cjq_parse_set_err(&sps->base, "out of memory");
        return false;
    }
    if (!sps->on_event(ev, sps->udata)) {
        sps->stopped = true;
        return false;
    }
    return true;
}

static bool cjq_stream_emit_close(cjq_stream_parser_t *sps) {
    cjq_val_t path_arr;
    if (CJQ_UNLIKELY(!cjq_stream_build_path(sps, &path_arr))) {
        return false;
    }
    cjq_val_t ev = cjq_arr_new(sps->base.a, 1);
    if (CJQ_UNLIKELY(ev.kind != CJQ_ARR || !cjq_arr_push(sps->base.a, ev, path_arr))) {
        cjq_parse_set_err(&sps->base, "out of memory");
        return false;
    }
    if (!sps->on_event(ev, sps->udata)) {
        sps->stopped = true;
        return false;
    }
    return true;
}

CJQ_NOINLINE static bool cjq_stream_parse_value(cjq_stream_parser_t *sps);

static bool cjq_stream_parse_array(cjq_stream_parser_t *sps) {
    if (CJQ_UNLIKELY(sps->base.depth >= CJQ_MAX_DEPTH)) {
        cjq_parse_set_err(&sps->base, "Exceeds depth limit for parsing");
        return false;
    }
    sps->base.p = cjq_simd_skip_ws(sps->base.p + 1, sps->base.end);

    if (sps->base.p < sps->base.end && *sps->base.p == ']') {
        sps->base.p++;
        cjq_val_t empty_arr = cjq_arr_new(sps->base.a, 0);
        if (CJQ_UNLIKELY(empty_arr.kind != CJQ_ARR)) {
            cjq_parse_set_err(&sps->base, "out of memory");
            return false;
        }
        return cjq_stream_emit_leaf(sps, empty_arr);
    }

    uint32_t my_idx = sps->base.depth;
    if (CJQ_UNLIKELY(!cjq_stream_push_frame(sps, (cjq_stream_frame_t){
                                                     .key_ptr = nullptr,
                                                     .key_owned = nullptr,
                                                     .key_len = 0,
                                                     .arr_idx = 0,
                                                     .is_obj = false,
                                                 }))) {
        return false;
    }

    for (;;) {
        if (CJQ_UNLIKELY(sps->base.p >= sps->base.end)) {
            cjq_stream_pop_frame(sps);
            cjq_parse_set_err(&sps->base, "unterminated array");
            return false;
        }
        if (CJQ_UNLIKELY(!cjq_stream_parse_value(sps))) {
            cjq_stream_pop_frame(sps);
            return false;
        }
        sps->base.p = cjq_simd_skip_ws(sps->base.p, sps->base.end);
        if (CJQ_UNLIKELY(sps->base.p >= sps->base.end)) {
            cjq_stream_pop_frame(sps);
            cjq_parse_set_err(&sps->base, "unterminated array");
            return false;
        }
        char c = *sps->base.p;
        if (c == ',') {
            sps->base.p = cjq_simd_skip_ws(sps->base.p + 1, sps->base.end);
            if (CJQ_UNLIKELY(sps->base.p < sps->base.end && *sps->base.p == ']')) {
                cjq_stream_pop_frame(sps);
                cjq_parse_set_err(&sps->base, "trailing comma in array");
                return false;
            }
            sps->path[my_idx].arr_idx++;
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
    sps->base.p = cjq_simd_skip_ws(sps->base.p + 1, sps->base.end);

    if (sps->base.p < sps->base.end && *sps->base.p == '}') {
        sps->base.p++;
        cjq_val_t empty_obj = cjq_obj_new(sps->base.a, 0);
        if (CJQ_UNLIKELY(empty_obj.kind != CJQ_OBJ)) {
            cjq_parse_set_err(&sps->base, "out of memory");
            return false;
        }
        return cjq_stream_emit_leaf(sps, empty_obj);
    }

    uint32_t my_idx = sps->base.depth;
    if (CJQ_UNLIKELY(!cjq_stream_push_frame(sps, (cjq_stream_frame_t){
                                                     .key_ptr = nullptr,
                                                     .key_owned = nullptr,
                                                     .key_len = 0,
                                                     .arr_idx = 0,
                                                     .is_obj = true,
                                                 }))) {
        return false;
    }

    for (;;) {
        if (CJQ_UNLIKELY(sps->base.p >= sps->base.end || *sps->base.p != '"')) {
            cjq_stream_pop_frame(sps);
            cjq_parse_set_err(&sps->base, "expected string key in object");
            return false;
        }
        const char *kptr = nullptr;
        char *kowned = nullptr;
        size_t klen = 0;
        if (CJQ_UNLIKELY(!cjq_parse_str_key_heap(&sps->base, &kptr, &kowned, &klen))) {
            cjq_stream_pop_frame(sps);
            return false;
        }
        free(sps->path[my_idx].key_owned);
        sps->path[my_idx].key_ptr = kptr;
        sps->path[my_idx].key_owned = kowned;
        sps->path[my_idx].key_len = klen;

        sps->base.p = cjq_simd_skip_ws(sps->base.p, sps->base.end);
        if (CJQ_UNLIKELY(sps->base.p >= sps->base.end || *sps->base.p != ':')) {
            cjq_stream_pop_frame(sps);
            cjq_parse_set_err(&sps->base, "expected ':' after object key");
            return false;
        }
        sps->base.p = cjq_simd_skip_ws(sps->base.p + 1, sps->base.end);
        if (CJQ_UNLIKELY(!cjq_stream_parse_value(sps))) {
            cjq_stream_pop_frame(sps);
            return false;
        }
        sps->base.p = cjq_simd_skip_ws(sps->base.p, sps->base.end);
        if (CJQ_UNLIKELY(sps->base.p >= sps->base.end)) {
            cjq_stream_pop_frame(sps);
            cjq_parse_set_err(&sps->base, "unterminated object");
            return false;
        }
        char c = *sps->base.p;
        if (c == ',') {
            sps->base.p = cjq_simd_skip_ws(sps->base.p + 1, sps->base.end);
            if (CJQ_UNLIKELY(sps->base.p < sps->base.end && *sps->base.p == '}')) {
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
    if (CJQ_UNLIKELY(sps->base.p >= sps->base.end)) {
        cjq_parse_set_err(&sps->base, "unexpected end of JSON input");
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
    if (CJQ_UNLIKELY(!cjq_parse_scalar(&sps->base, &leaf))) {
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
    sps.path_cap = CJQ_STREAM_INLINE_CAP;
    sps.path_on_heap = false;
    sps.stopped = false;

    bool ok = cjq_stream_parse_value(&sps);
    for (uint32_t i = 0; i < sps.base.depth; ++i) {
        free(sps.path[i].key_owned);
    }
    if (sps.path_on_heap) {
        free(sps.path);
    }

    *pos = sps.base.p;
    if (ok) {
        return CJQ_PARSE_OK;
    }
    return sps.stopped ? CJQ_PARSE_STOPPED : CJQ_PARSE_ERR;
}
