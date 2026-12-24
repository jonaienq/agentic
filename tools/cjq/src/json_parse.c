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
__attribute__((noinline)) static bool cjq_parse_str_escaped(cjq_parser_t *ps, const char *start,
                                                            const char *hit, const char **out_ptr,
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
            char *dst = cjq_arena_strndup(ps->a, st.data, st.len);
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
    return cjq_parse_str_escaped(ps, start, hit, out_ptr, out_len);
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

static bool cjq_parse_value(cjq_parser_t *ps, cjq_val_t *out) {
    if (CJQ_UNLIKELY(ps->p >= ps->end)) {
        cjq_parse_set_err(ps, "unexpected end of JSON input");
        return false;
    }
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
    case '{':
        return cjq_parse_object(ps, out);
    case '[':
        return cjq_parse_array(ps, out);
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
