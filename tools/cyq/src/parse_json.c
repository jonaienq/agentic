#include "cyq.h"

#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>

typedef struct {
    const char *src;
    size_t len;
    size_t pos;
    size_t line;
    size_t line_start;
    ag_arena_t *arena;
    cyq_err_t *err;
} json_p_t;

static inline size_t jp_col(const json_p_t *p) {
    return (p->pos - p->line_start) + 1;
}

static inline void jp_skip_ws(json_p_t *p) {
    while (p->pos < p->len) {
        char c = p->src[p->pos];
        if (c == ' ' || c == '\t' || c == '\r') {
            p->pos++;
        } else if (c == '\n') {
            p->pos++;
            p->line++;
            p->line_start = p->pos;
        } else {
            break;
        }
    }
}

static int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

static bool jp_parse_hex4(json_p_t *p, uint32_t *out) {
    if (p->pos + 4 > p->len) {
        cyq_err_set(p->err, p->line, jp_col(p), "json: truncated \\u escape");
        return false;
    }
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) {
        int d = hex_val(p->src[p->pos + (size_t)i]);
        if (d < 0) {
            cyq_err_set(p->err, p->line, jp_col(p), "json: invalid hex digit in \\u escape");
            return false;
        }
        v = (v << 4) | (uint32_t)d;
    }
    p->pos += 4;
    *out = v;
    return true;
}

static bool jp_parse_string_raw(json_p_t *p, const char **out_ptr, size_t *out_len) {
    if (p->pos >= p->len || p->src[p->pos] != '"') {
        cyq_err_set(p->err, p->line, jp_col(p), "json: expected '\"'");
        return false;
    }
    p->pos++; // skip '"'
    size_t start = p->pos;

    // Fast path: scan for closing quote without escapes
    while (p->pos < p->len) {
        unsigned char c = (unsigned char)p->src[p->pos];
        if (c == '"') {
            size_t slen = p->pos - start;
            char *copy = ag_arena_strndup(p->arena, p->src + start, slen);
            if (AG_UNLIKELY(copy == nullptr)) {
                cyq_err_set(p->err, p->line, jp_col(p), "json: out of memory");
                return false;
            }
            p->pos++;
            *out_ptr = copy;
            *out_len = slen;
            return true;
        }
        if (c == '\\') {
            break;
        }
        if (c < 0x20) {
            cyq_err_set(p->err, p->line, jp_col(p), "json: unescaped control character in string");
            return false;
        }
        p->pos++;
    }

    // Slow path: string contains escapes
    ag_buf_t buf;
    ag_buf_init(&buf);
    if (p->pos > start && !ag_buf_append(&buf, p->src + start, p->pos - start)) {
        ag_buf_destroy(&buf);
        cyq_err_set(p->err, p->line, jp_col(p), "json: out of memory");
        return false;
    }

    while (p->pos < p->len) {
        unsigned char c = (unsigned char)p->src[p->pos];
        if (c == '"') {
            p->pos++;
            char *copy = ag_arena_strndup(p->arena, buf.data != nullptr ? buf.data : "", buf.len);
            size_t blen = buf.len;
            ag_buf_destroy(&buf);
            if (AG_UNLIKELY(copy == nullptr)) {
                cyq_err_set(p->err, p->line, jp_col(p), "json: out of memory");
                return false;
            }
            *out_ptr = copy;
            *out_len = blen;
            return true;
        }
        if (c < 0x20) {
            ag_buf_destroy(&buf);
            cyq_err_set(p->err, p->line, jp_col(p), "json: unescaped control character in string");
            return false;
        }
        if (c != '\\') {
            size_t run = p->pos;
            while (p->pos < p->len) {
                unsigned char ch = (unsigned char)p->src[p->pos];
                if (ch == '"' || ch == '\\' || ch < 0x20) break;
                p->pos++;
            }
            if (!ag_buf_append(&buf, p->src + run, p->pos - run)) {
                ag_buf_destroy(&buf);
                cyq_err_set(p->err, p->line, jp_col(p), "json: out of memory");
                return false;
            }
            continue;
        }

        p->pos++; // skip '\'
        if (p->pos >= p->len) {
            ag_buf_destroy(&buf);
            cyq_err_set(p->err, p->line, jp_col(p), "json: unterminated escape sequence");
            return false;
        }
        char esc = p->src[p->pos++];
        char ch = 0;
        switch (esc) {
        case '"': ch = '"'; break;
        case '\\': ch = '\\'; break;
        case '/': ch = '/'; break;
        case 'b': ch = '\b'; break;
        case 'f': ch = '\f'; break;
        case 'n': ch = '\n'; break;
        case 'r': ch = '\r'; break;
        case 't': ch = '\t'; break;
        case 'u': {
            uint32_t cp = 0;
            if (!jp_parse_hex4(p, &cp)) {
                ag_buf_destroy(&buf);
                return false;
            }
            if (cp >= 0xD800u && cp <= 0xDBFFu) {
                if (p->pos + 2 <= p->len && p->src[p->pos] == '\\' && p->src[p->pos + 1] == 'u') {
                    p->pos += 2;
                    uint32_t low = 0;
                    if (!jp_parse_hex4(p, &low)) {
                        ag_buf_destroy(&buf);
                        return false;
                    }
                    if (low >= 0xDC00u && low <= 0xDFFFu) {
                        cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
                    } else {
                        ag_buf_destroy(&buf);
                        cyq_err_set(p->err, p->line, jp_col(p), "json: invalid UTF-16 low surrogate");
                        return false;
                    }
                } else {
                    ag_buf_destroy(&buf);
                    cyq_err_set(p->err, p->line, jp_col(p), "json: lone UTF-16 high surrogate");
                    return false;
                }
            } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                ag_buf_destroy(&buf);
                cyq_err_set(p->err, p->line, jp_col(p), "json: lone UTF-16 low surrogate");
                return false;
            }
            char utf8[4];
            size_t ulen = cyq_encode_utf8(cp, utf8);
            if (!ag_buf_append(&buf, utf8, ulen)) {
                ag_buf_destroy(&buf);
                cyq_err_set(p->err, p->line, jp_col(p), "json: out of memory");
                return false;
            }
            continue;
        }
        default:
            ag_buf_destroy(&buf);
            cyq_err_set(p->err, p->line, jp_col(p), "json: invalid escape '\\%c'", esc);
            return false;
        }
        if (!ag_buf_append_ch(&buf, ch)) {
            ag_buf_destroy(&buf);
            cyq_err_set(p->err, p->line, jp_col(p), "json: out of memory");
            return false;
        }
    }

    ag_buf_destroy(&buf);
    cyq_err_set(p->err, p->line, jp_col(p), "json: unterminated string");
    return false;
}

static cyq_val_t *jp_parse_number(json_p_t *p) {
    size_t start = p->pos;
    bool neg = false;
    if (p->pos < p->len && p->src[p->pos] == '-') {
        neg = true;
        p->pos++;
    }
    if (p->pos >= p->len) {
        cyq_err_set(p->err, p->line, jp_col(p), "json: invalid number");
        return nullptr;
    }
    if (p->src[p->pos] == '0') {
        p->pos++;
        if (p->pos < p->len && p->src[p->pos] >= '0' && p->src[p->pos] <= '9') {
            cyq_err_set(p->err, p->line, jp_col(p), "json: leading zero in number");
            return nullptr;
        }
    } else if (p->src[p->pos] >= '1' && p->src[p->pos] <= '9') {
        while (p->pos < p->len && p->src[p->pos] >= '0' && p->src[p->pos] <= '9') {
            p->pos++;
        }
    } else {
        cyq_err_set(p->err, p->line, jp_col(p), "json: invalid number");
        return nullptr;
    }

    bool is_float = false;
    if (p->pos < p->len && p->src[p->pos] == '.') {
        is_float = true;
        p->pos++;
        if (p->pos >= p->len || p->src[p->pos] < '0' || p->src[p->pos] > '9') {
            cyq_err_set(p->err, p->line, jp_col(p), "json: expected digit after '.'");
            return nullptr;
        }
        while (p->pos < p->len && p->src[p->pos] >= '0' && p->src[p->pos] <= '9') {
            p->pos++;
        }
    }
    if (p->pos < p->len && (p->src[p->pos] == 'e' || p->src[p->pos] == 'E')) {
        is_float = true;
        p->pos++;
        if (p->pos < p->len && (p->src[p->pos] == '+' || p->src[p->pos] == '-')) {
            p->pos++;
        }
        if (p->pos >= p->len || p->src[p->pos] < '0' || p->src[p->pos] > '9') {
            cyq_err_set(p->err, p->line, jp_col(p), "json: expected digit in exponent");
            return nullptr;
        }
        while (p->pos < p->len && p->src[p->pos] >= '0' && p->src[p->pos] <= '9') {
            p->pos++;
        }
    }

    size_t nlen = p->pos - start;
    if (!is_float) {
        uint64_t acc = 0;
        size_t i = neg ? start + 1 : start;
        uint64_t limit = neg ? ((uint64_t)INT64_MAX + 1ULL) : (uint64_t)INT64_MAX;
        bool overflow = false;
        for (; i < p->pos; ++i) {
            uint64_t d = (uint64_t)(p->src[i] - '0');
            if (acc > (limit - d) / 10ULL) {
                overflow = true;
                break;
            }
            acc = acc * 10ULL + d;
        }
        if (!overflow) {
            int64_t iv = 0;
            if (neg) {
                iv = (acc == (uint64_t)INT64_MAX + 1ULL) ? INT64_MIN : -(int64_t)acc;
            } else {
                iv = (int64_t)acc;
            }
            return cyq_val_int(p->arena, iv);
        }
    }

    char stack_buf[128];
    char *tmp = stack_buf;
    if (nlen >= sizeof(stack_buf)) {
        tmp = (char *)malloc(nlen + 1);
        if (tmp == nullptr) {
            cyq_err_set(p->err, p->line, jp_col(p), "json: out of memory");
            return nullptr;
        }
    }
    memcpy(tmp, p->src + start, nlen);
    tmp[nlen] = '\0';
    errno = 0;
    char *endptr = nullptr;
    double dv = strtod(tmp, &endptr);
    bool ok = (endptr == tmp + nlen) && !isnan(dv) && !isinf(dv);
    if (tmp != stack_buf) {
        free(tmp);
    }
    if (!ok) {
        cyq_err_set(p->err, p->line, jp_col(p), "json: number out of range");
        return nullptr;
    }
    return cyq_val_float(p->arena, dv);
}

static cyq_val_t *jp_parse_value(json_p_t *p, int depth);

static cyq_val_t *jp_parse_array(json_p_t *p, int depth) {
    p->pos++; // skip '['
    cyq_val_t *arr = cyq_val_array(p->arena);
    if (arr == nullptr) {
        cyq_err_set(p->err, p->line, jp_col(p), "json: out of memory");
        return nullptr;
    }
    jp_skip_ws(p);
    if (p->pos < p->len && p->src[p->pos] == ']') {
        p->pos++;
        return arr;
    }
    for (;;) {
        cyq_val_t *item = jp_parse_value(p, depth + 1);
        if (item == nullptr) return nullptr;
        if (!cyq_arr_push(p->arena, arr, item)) {
            cyq_err_set(p->err, p->line, jp_col(p), "json: out of memory");
            return nullptr;
        }
        jp_skip_ws(p);
        if (p->pos >= p->len) {
            cyq_err_set(p->err, p->line, jp_col(p), "json: unterminated array");
            return nullptr;
        }
        if (p->src[p->pos] == ']') {
            p->pos++;
            return arr;
        }
        if (p->src[p->pos] != ',') {
            cyq_err_set(p->err, p->line, jp_col(p), "json: expected ',' or ']' in array");
            return nullptr;
        }
        p->pos++;
        jp_skip_ws(p);
    }
}

static cyq_val_t *jp_parse_object(json_p_t *p, int depth) {
    p->pos++; // skip '{'
    cyq_val_t *map = cyq_val_map(p->arena);
    if (map == nullptr) {
        cyq_err_set(p->err, p->line, jp_col(p), "json: out of memory");
        return nullptr;
    }
    jp_skip_ws(p);
    if (p->pos < p->len && p->src[p->pos] == '}') {
        p->pos++;
        return map;
    }
    for (;;) {
        const char *kptr = nullptr;
        size_t klen = 0;
        if (!jp_parse_string_raw(p, &kptr, &klen)) {
            return nullptr;
        }
        jp_skip_ws(p);
        if (p->pos >= p->len || p->src[p->pos] != ':') {
            cyq_err_set(p->err, p->line, jp_col(p), "json: expected ':' after object key");
            return nullptr;
        }
        p->pos++;
        jp_skip_ws(p);
        cyq_val_t *val = jp_parse_value(p, depth + 1);
        if (val == nullptr) return nullptr;
        if (!cyq_map_set(p->arena, map, kptr, klen, val)) {
            cyq_err_set(p->err, p->line, jp_col(p), "json: out of memory");
            return nullptr;
        }
        jp_skip_ws(p);
        if (p->pos >= p->len) {
            cyq_err_set(p->err, p->line, jp_col(p), "json: unterminated object");
            return nullptr;
        }
        if (p->src[p->pos] == '}') {
            p->pos++;
            return map;
        }
        if (p->src[p->pos] != ',') {
            cyq_err_set(p->err, p->line, jp_col(p), "json: expected ',' or '}' in object");
            return nullptr;
        }
        p->pos++;
        jp_skip_ws(p);
    }
}

static cyq_val_t *jp_parse_value(json_p_t *p, int depth) {
    if (depth > CYQ_MAX_DEPTH) {
        cyq_err_set(p->err, p->line, jp_col(p), "json: maximum nesting depth exceeded");
        return nullptr;
    }
    jp_skip_ws(p);
    if (p->pos >= p->len) {
        cyq_err_set(p->err, p->line, jp_col(p), "json: unexpected end of input");
        return nullptr;
    }
    char c = p->src[p->pos];
    if (c == '"') {
        const char *s = nullptr;
        size_t slen = 0;
        if (!jp_parse_string_raw(p, &s, &slen)) return nullptr;
        return cyq_val_str_owned(p->arena, s, slen);
    }
    if (c == '{') return jp_parse_object(p, depth);
    if (c == '[') return jp_parse_array(p, depth);
    if (c == 't') {
        if (p->pos + 4 <= p->len && memcmp(p->src + p->pos, "true", 4) == 0) {
            p->pos += 4;
            return cyq_val_bool(p->arena, true);
        }
        cyq_err_set(p->err, p->line, jp_col(p), "json: invalid literal");
        return nullptr;
    }
    if (c == 'f') {
        if (p->pos + 5 <= p->len && memcmp(p->src + p->pos, "false", 5) == 0) {
            p->pos += 5;
            return cyq_val_bool(p->arena, false);
        }
        cyq_err_set(p->err, p->line, jp_col(p), "json: invalid literal");
        return nullptr;
    }
    if (c == 'n') {
        if (p->pos + 4 <= p->len && memcmp(p->src + p->pos, "null", 4) == 0) {
            p->pos += 4;
            return cyq_val_null(p->arena);
        }
        cyq_err_set(p->err, p->line, jp_col(p), "json: invalid literal");
        return nullptr;
    }
    if (c == '-' || (c >= '0' && c <= '9')) {
        return jp_parse_number(p);
    }
    cyq_err_set(p->err, p->line, jp_col(p), "json: unexpected character '%c'", c);
    return nullptr;
}

static inline bool jp_is_ws(char c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

cyq_val_t *cyq_parse_json(ag_arena_t *a, const char *src, size_t len, cyq_err_t *err) {
    json_p_t p = {
        .src = src,
        .len = len,
        .pos = 0,
        .line = 1,
        .line_start = 0,
        .arena = a,
        .err = err,
    };
    if (len >= 3 && (unsigned char)src[0] == 0xEF && (unsigned char)src[1] == 0xBB &&
        (unsigned char)src[2] == 0xBF) {
        p.pos = 3;
        p.line_start = 3;
    }
    cyq_val_t *v = jp_parse_value(&p, 0);
    if (v == nullptr) return nullptr;
    jp_skip_ws(&p);
    if (p.pos < p.len) {
        cyq_err_set(err, p.line, jp_col(&p), "json: trailing characters after value");
        return nullptr;
    }
    return v;
}

bool cyq_parse_json_docs(ag_arena_t *a, const char *src, size_t len, cyq_val_list_t *docs,
                         cyq_err_t *err) {
    json_p_t p = {
        .src = src,
        .len = len,
        .pos = 0,
        .line = 1,
        .line_start = 0,
        .arena = a,
        .err = err,
    };
    if (len >= 3 && (unsigned char)src[0] == 0xEF && (unsigned char)src[1] == 0xBB &&
        (unsigned char)src[2] == 0xBF) {
        p.pos = 3;
        p.line_start = 3;
    }
    jp_skip_ws(&p);
    while (p.pos < p.len) {
        cyq_val_t *v = jp_parse_value(&p, 0);
        if (v == nullptr) return false;
        if ((v->type == CYQ_NULL || v->type == CYQ_BOOL || v->type == CYQ_INT ||
             v->type == CYQ_FLOAT) &&
            p.pos < p.len) {
            char next = p.src[p.pos];
            if (!jp_is_ws(next) && next != '{' && next != '[' && next != '"') {
                cyq_err_set(err, p.line, jp_col(&p), "json: trailing characters after value");
                return false;
            }
        }
        if (!cyq_list_push(docs, v)) {
            cyq_err_set(err, p.line, jp_col(&p), "json: out of memory");
            return false;
        }
        jp_skip_ws(&p);
    }
    return true;
}
