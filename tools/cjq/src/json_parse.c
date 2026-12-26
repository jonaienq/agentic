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
    int64_t arr_idx;
    bool is_obj;
    bool key_uses_heap;
    char key_inline[CJQ_STREAM_KEY_INLINE_CAP];
} cjq_stream_frame_t;

typedef struct {
    cjq_parser_t base;
    cjq_stream_event_fn on_event;
    void *udata;
    cjq_stream_frame_t *path;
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
        if (sps->path_on_heap) {
            np = (cjq_stream_frame_t *)realloc(sps->path,
                                               (size_t)new_cap * sizeof(cjq_stream_frame_t));
        } else {
            np = (cjq_stream_frame_t *)malloc((size_t)new_cap * sizeof(cjq_stream_frame_t));
            if (np != nullptr) {
                memcpy(np, sps->path, (size_t)old_cap * sizeof(cjq_stream_frame_t));
            }
        }
        if (CJQ_UNLIKELY(np == nullptr)) {
            cjq_parse_set_err(&sps->base, "out of memory");
            return false;
        }
        memset(np + old_cap, 0, (size_t)(new_cap - old_cap) * sizeof(cjq_stream_frame_t));
        sps->path = np;
        sps->path_cap = new_cap;
        sps->path_on_heap = true;
    }
    cjq_stream_frame_t *f = &sps->path[d];
    f->key_view = nullptr;
    f->key_len = 0;
    f->arr_idx = 0;
    f->is_obj = is_obj;
    f->key_uses_heap = false;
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

static bool cjq_stream_frame_set_key(cjq_stream_parser_t *sps, cjq_stream_frame_t *f,
                                     const char *src, size_t len, bool is_view) {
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
    return true;
}

static void cjq_stream_parser_destroy(cjq_stream_parser_t *sps) {
    for (uint32_t i = 0; i < sps->path_cap; ++i) {
        free(sps->path[i].key_heap);
    }
    if (sps->path_on_heap) {
        free(sps->path);
    }
    cjq_buf_destroy(&sps->str_scratch);
    cjq_buf_destroy(&sps->num_scratch);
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
        return cjq_stream_frame_set_key(sps, &sps->path[frame_idx], start, (size_t)(hit - start),
                                        true);
    }
    if (CJQ_UNLIKELY(!cjq_stream_parse_str_slow(sps, start, hit))) {
        return false;
    }
    bool ok = cjq_stream_frame_set_key(sps, &sps->path[frame_idx],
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
        if (sps->copy_to_arena) {
            *out = cjq_str_copy(sps->base.a, sdata, sps->str_scratch.len);
        } else {
            *out = cjq_str_view(sps->base.a, sdata, sps->str_scratch.len);
        }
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
        cjq_val_t empty_arr = cjq_arr_new(sps->base.a, 0);
        if (CJQ_UNLIKELY(empty_arr.kind != CJQ_ARR)) {
            cjq_parse_set_err(&sps->base, "out of memory");
            return false;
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
        cjq_val_t empty_obj = cjq_obj_new(sps->base.a, 0);
        if (CJQ_UNLIKELY(empty_obj.kind != CJQ_OBJ)) {
            cjq_parse_set_err(&sps->base, "out of memory");
            return false;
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
