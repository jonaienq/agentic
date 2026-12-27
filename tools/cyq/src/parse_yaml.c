#include "cyq.h"
#include "cyq_simd.h"

#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>

typedef struct {
    const char *name;
    size_t name_len;
    uint64_t hash;
    cyq_val_t *val;
} yaml_anchor_t;

constexpr size_t CYQ_YAML_ALIAS_BUDGET = 250000;

typedef struct {
    const char *src;
    size_t len;
    size_t pos;
    size_t line;
    size_t line_start;
    ag_arena_t *arena;
    cyq_err_t *err;
    yaml_anchor_t *anchors;
    size_t anchor_len;
    size_t anchor_cap;
    size_t alias_budget;
} yaml_p_t;

typedef enum : uint8_t {
    YTAG_NONE = 0,
    YTAG_STR,
    YTAG_INT,
    YTAG_FLOAT,
    YTAG_BOOL,
    YTAG_NULL,
    YTAG_OTHER,
} yaml_tag_t;

typedef struct {
    const char *anchor;
    size_t anchor_len;
    yaml_tag_t tag;
} yaml_props_t;

static inline int yp_col(const yaml_p_t *p) {
    return (int)(p->pos - p->line_start);
}

static inline bool is_ws_inline(char c) {
    return c == ' ' || c == '\t';
}

static inline bool is_ws_or_eol(const yaml_p_t *p, size_t idx) {
    if (idx >= p->len) return true;
    char c = p->src[idx];
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

static inline bool is_flow_indicator(char c) {
    return c == ',' || c == '[' || c == ']' || c == '{' || c == '}';
}

static bool yp_at_marker(const yaml_p_t *p, const char marker[3]) {
    if (p->pos != p->line_start) return false;
    if (p->pos + 3 > p->len) return false;
    if (memcmp(p->src + p->pos, marker, 3) != 0) return false;
    return is_ws_or_eol(p, p->pos + 3);
}

static bool yp_at_doc_start(const yaml_p_t *p) {
    return yp_at_marker(p, "---");
}

static bool yp_at_doc_end(const yaml_p_t *p) {
    return yp_at_marker(p, "...");
}

static inline void yp_skip_inline_ws(yaml_p_t *p) {
    if (p->pos >= p->len) return;
    char c = p->src[p->pos];
    if (c == ' ') {
        p->pos++;
        if (p->pos < p->len && p->src[p->pos] == ' ') {
            p->pos += cyq_simd_skip_spaces(p->src + p->pos, p->len - p->pos);
        }
        if (p->pos < p->len && p->src[p->pos] == '\t') {
            while (p->pos < p->len && is_ws_inline(p->src[p->pos])) p->pos++;
        }
    } else if (c == '\t') {
        while (p->pos < p->len && is_ws_inline(p->src[p->pos])) p->pos++;
    }
}

static inline void yp_consume_eol(yaml_p_t *p) {
    if (p->pos < p->len && p->src[p->pos] == '\r') {
        p->pos++;
        if (p->pos < p->len && p->src[p->pos] == '\n') {
            p->pos++;
        }
        p->line++;
        p->line_start = p->pos;
    } else if (p->pos < p->len && p->src[p->pos] == '\n') {
        p->pos++;
        p->line++;
        p->line_start = p->pos;
    }
}

static void yp_skip_to_next_line(yaml_p_t *p) {
    const char *base = p->src + p->pos;
    size_t rem = p->len - p->pos;
    const char *nl = ag_simd_memchr(base, '\n', rem);
    size_t span = (nl != nullptr) ? (size_t)(nl - base) : rem;
    const char *cr = (span > 0) ? (const char *)memchr(base, '\r', span) : nullptr;
    if (AG_UNLIKELY(cr != nullptr)) {
        size_t cr_pos = (size_t)(cr - p->src);
        p->pos = (cr_pos + 1 < p->len && p->src[cr_pos + 1] == '\n') ? (cr_pos + 2) : (cr_pos + 1);
        p->line++;
        p->line_start = p->pos;
    } else if (nl != nullptr) {
        p->pos = (size_t)(nl - p->src) + 1;
        p->line++;
        p->line_start = p->pos;
    } else {
        p->pos = p->len;
    }
}

static void yp_skip_comment_to_eol(yaml_p_t *p) {
    yp_skip_inline_ws(p);
    if (p->pos < p->len && p->src[p->pos] == '#') {
        const char *base = p->src + p->pos;
        size_t rem = p->len - p->pos;
        const char *nl = ag_simd_memchr(base, '\n', rem);
        size_t span = (nl != nullptr) ? (size_t)(nl - base) : rem;
        const char *cr = (span > 0) ? (const char *)memchr(base, '\r', span) : nullptr;
        if (AG_UNLIKELY(cr != nullptr)) {
            p->pos = (size_t)(cr - p->src);
        } else if (nl != nullptr) {
            p->pos = (size_t)(nl - p->src);
        } else {
            p->pos = p->len;
        }
    }
}

static void yp_skip_blank_and_comments(yaml_p_t *p) {
    while (p->pos < p->len) {
        yp_skip_inline_ws(p);
        if (p->pos >= p->len) {
            return;
        }
        char c = p->src[p->pos];
        if (c == '\r' || c == '\n') {
            yp_consume_eol(p);
            continue;
        }
        if (c == '#') {
            yp_skip_to_next_line(p);
            continue;
        }
        return;
    }
}

static bool yp_is_seq_entry(const yaml_p_t *p) {
    return p->pos < p->len && p->src[p->pos] == '-' && is_ws_or_eol(p, p->pos + 1);
}

static bool yp_anchor_set(yaml_p_t *p, const char *name, size_t len, cyq_val_t *val) {
    if (name == nullptr || len == 0) return true;
    uint64_t h = ag_hash_bytes(name, len);
    for (size_t i = 0; i < p->anchor_len; ++i) {
        if (p->anchors[i].hash == h && p->anchors[i].name_len == len &&
            memcmp(p->anchors[i].name, name, len) == 0) {
            p->anchors[i].val = val;
            return true;
        }
    }
    if (p->anchor_len == p->anchor_cap) {
        size_t ncap = p->anchor_cap == 0 ? 16 : p->anchor_cap * 2;
        yaml_anchor_t *na = (yaml_anchor_t *)realloc(p->anchors, ncap * sizeof(yaml_anchor_t));
        if (na == nullptr) return false;
        p->anchors = na;
        p->anchor_cap = ncap;
    }
    p->anchors[p->anchor_len++] = (yaml_anchor_t){
        .name = name,
        .name_len = len,
        .hash = h,
        .val = val,
    };
    return true;
}

static cyq_val_t *yp_anchor_get(const yaml_p_t *p, const char *name, size_t len) {
    uint64_t h = ag_hash_bytes(name, len);
    for (size_t i = 0; i < p->anchor_len; ++i) {
        if (p->anchors[i].hash == h && p->anchors[i].name_len == len &&
            memcmp(p->anchors[i].name, name, len) == 0) {
            return p->anchors[i].val;
        }
    }
    return nullptr;
}

static int hex_d(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

static bool yp_parse_hex_n(yaml_p_t *p, int n, uint32_t *out) {
    if (p->pos + (size_t)n > p->len) {
        cyq_err_set(p->err, p->line, (size_t)yp_col(p) + 1, "yaml: truncated hex escape");
        return false;
    }
    uint32_t v = 0;
    for (int i = 0; i < n; ++i) {
        int d = hex_d(p->src[p->pos + (size_t)i]);
        if (d < 0) {
            cyq_err_set(p->err, p->line, (size_t)yp_col(p) + 1, "yaml: invalid hex escape");
            return false;
        }
        v = (v << 4) | (uint32_t)d;
    }
    p->pos += (size_t)n;
    *out = v;
    return true;
}

static bool yp_parse_dquoted(yaml_p_t *p, const char **out_ptr, size_t *out_len) {
    p->pos++; // skip '"'
    size_t fast_start = p->pos;
    // Fast path: SIMD scan for single-line double-quoted string with no escapes
    size_t step = cyq_simd_find_yaml_dq_stop(p->src + p->pos, p->len - p->pos);
    p->pos += step;
    if (p->pos < p->len && p->src[p->pos] == '"') {
        size_t flen = p->pos - fast_start;
        p->pos++;
        *out_ptr = p->src + fast_start;
        *out_len = flen;
        return true;
    }

    ag_buf_t buf;
    ag_buf_init(&buf);
    if (p->pos > fast_start && !ag_buf_append(&buf, p->src + fast_start, p->pos - fast_start)) {
        ag_buf_destroy(&buf);
        return false;
    }

    while (p->pos < p->len) {
        char c = p->src[p->pos];
        if (c == '"') {
            p->pos++;
            char *copy = ag_arena_strndup(p->arena, buf.data != nullptr ? buf.data : "", buf.len);
            size_t blen = buf.len;
            ag_buf_destroy(&buf);
            if (copy == nullptr) return false;
            *out_ptr = copy;
            *out_len = blen;
            return true;
        }
        if (c == '\\') {
            p->pos++;
            if (p->pos >= p->len) {
                ag_buf_destroy(&buf);
                cyq_err_set(p->err, p->line, (size_t)yp_col(p) + 1, "yaml: unterminated escape");
                return false;
            }
            char e = p->src[p->pos++];
            if (e == '\r' || e == '\n') {
                // Escaped line break: fold away line break and leading whitespace on next line
                if (e == '\r' && p->pos < p->len && p->src[p->pos] == '\n') p->pos++;
                p->line++;
                p->line_start = p->pos;
                if (yp_at_doc_start(p) || yp_at_doc_end(p)) {
                    ag_buf_destroy(&buf);
                    cyq_err_set(p->err, p->line, 1,
                                "yaml: unexpected document marker in double-quoted string");
                    return false;
                }
                yp_skip_inline_ws(p);
                continue;
            }
            char ch = 0;
            bool simple = true;
            switch (e) {
            case '0': ch = '\0'; break;
            case 'a': ch = '\a'; break;
            case 'b': ch = '\b'; break;
            case 't':
            case '\t': ch = '\t'; break;
            case 'n': ch = '\n'; break;
            case 'v': ch = '\v'; break;
            case 'f': ch = '\f'; break;
            case 'r': ch = '\r'; break;
            case 'e': ch = '\x1b'; break;
            case ' ': ch = ' '; break;
            case '"': ch = '"'; break;
            case '/': ch = '/'; break;
            case '\\': ch = '\\'; break;
            case 'N': {
                simple = false;
                char u8[4];
                size_t ul = cyq_encode_utf8(0x85u, u8);
                if (!ag_buf_append(&buf, u8, ul)) { ag_buf_destroy(&buf); return false; }
                break;
            }
            case '_': {
                simple = false;
                char u8[4];
                size_t ul = cyq_encode_utf8(0xA0u, u8);
                if (!ag_buf_append(&buf, u8, ul)) { ag_buf_destroy(&buf); return false; }
                break;
            }
            case 'L': {
                simple = false;
                char u8[4];
                size_t ul = cyq_encode_utf8(0x2028u, u8);
                if (!ag_buf_append(&buf, u8, ul)) { ag_buf_destroy(&buf); return false; }
                break;
            }
            case 'P': {
                simple = false;
                char u8[4];
                size_t ul = cyq_encode_utf8(0x2029u, u8);
                if (!ag_buf_append(&buf, u8, ul)) { ag_buf_destroy(&buf); return false; }
                break;
            }
            case 'x': {
                simple = false;
                uint32_t cp = 0;
                if (!yp_parse_hex_n(p, 2, &cp)) { ag_buf_destroy(&buf); return false; }
                char u8[4];
                size_t ul = cyq_encode_utf8(cp, u8);
                if (!ag_buf_append(&buf, u8, ul)) { ag_buf_destroy(&buf); return false; }
                break;
            }
            case 'u': {
                simple = false;
                uint32_t cp = 0;
                if (!yp_parse_hex_n(p, 4, &cp)) { ag_buf_destroy(&buf); return false; }
                if (cp >= 0xD800u && cp <= 0xDBFFu && p->pos + 2 <= p->len &&
                    p->src[p->pos] == '\\' && p->src[p->pos + 1] == 'u') {
                    p->pos += 2;
                    uint32_t lo = 0;
                    if (!yp_parse_hex_n(p, 4, &lo)) { ag_buf_destroy(&buf); return false; }
                    if (lo >= 0xDC00u && lo <= 0xDFFFu) {
                        cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                    }
                }
                char u8[4];
                size_t ul = cyq_encode_utf8(cp, u8);
                if (!ag_buf_append(&buf, u8, ul)) { ag_buf_destroy(&buf); return false; }
                break;
            }
            case 'U': {
                simple = false;
                uint32_t cp = 0;
                if (!yp_parse_hex_n(p, 8, &cp)) { ag_buf_destroy(&buf); return false; }
                char u8[4];
                size_t ul = cyq_encode_utf8(cp, u8);
                if (!ag_buf_append(&buf, u8, ul)) { ag_buf_destroy(&buf); return false; }
                break;
            }
            default:
                ag_buf_destroy(&buf);
                cyq_err_set(p->err, p->line, (size_t)yp_col(p) + 1, "yaml: invalid escape '\\%c'",
                            e);
                return false;
            }
            if (simple && !ag_buf_append_ch(&buf, ch)) {
                ag_buf_destroy(&buf);
                return false;
            }
            continue;
        }
        if (c == '\r' || c == '\n') {
            // Trim trailing spaces before newline
            while (buf.len > 0 && (buf.data[buf.len - 1] == ' ' || buf.data[buf.len - 1] == '\t')) {
                buf.len--;
            }
            size_t nl_count = 0;
            while (p->pos < p->len) {
                if (p->src[p->pos] == '\r' || p->src[p->pos] == '\n') {
                    yp_consume_eol(p);
                    if (yp_at_doc_start(p) || yp_at_doc_end(p)) {
                        ag_buf_destroy(&buf);
                        cyq_err_set(p->err, p->line, 1,
                                    "yaml: unexpected document marker in double-quoted string");
                        return false;
                    }
                    nl_count++;
                    yp_skip_inline_ws(p);
                } else {
                    break;
                }
            }
            if (nl_count == 1) {
                if (!ag_buf_append_ch(&buf, ' ')) { ag_buf_destroy(&buf); return false; }
            } else {
                for (size_t i = 1; i < nl_count; ++i) {
                    if (!ag_buf_append_ch(&buf, '\n')) { ag_buf_destroy(&buf); return false; }
                }
            }
            continue;
        }
        p->pos++;
        if (!ag_buf_append_ch(&buf, c)) {
            ag_buf_destroy(&buf);
            return false;
        }
    }
    ag_buf_destroy(&buf);
    cyq_err_set(p->err, p->line, (size_t)yp_col(p) + 1, "yaml: unterminated double-quoted string");
    return false;
}

static bool yp_parse_squoted(yaml_p_t *p, const char **out_ptr, size_t *out_len) {
    p->pos++; // skip '\''
    size_t fast_start = p->pos;
    // Fast path: SIMD scan for single-line single-quoted string with no '' escapes
    size_t step = cyq_simd_find_yaml_sq_stop(p->src + p->pos, p->len - p->pos);
    p->pos += step;
    if (p->pos < p->len && p->src[p->pos] == '\'' &&
        !(p->pos + 1 < p->len && p->src[p->pos + 1] == '\'')) {
        size_t flen = p->pos - fast_start;
        p->pos++;
        *out_ptr = p->src + fast_start;
        *out_len = flen;
        return true;
    }

    ag_buf_t buf;
    ag_buf_init(&buf);
    if (p->pos > fast_start && !ag_buf_append(&buf, p->src + fast_start, p->pos - fast_start)) {
        ag_buf_destroy(&buf);
        return false;
    }

    while (p->pos < p->len) {
        char c = p->src[p->pos];
        if (c == '\'') {
            if (p->pos + 1 < p->len && p->src[p->pos + 1] == '\'') {
                p->pos += 2;
                if (!ag_buf_append_ch(&buf, '\'')) { ag_buf_destroy(&buf); return false; }
                continue;
            }
            p->pos++;
            char *copy = ag_arena_strndup(p->arena, buf.data != nullptr ? buf.data : "", buf.len);
            size_t blen = buf.len;
            ag_buf_destroy(&buf);
            if (copy == nullptr) return false;
            *out_ptr = copy;
            *out_len = blen;
            return true;
        }
        if (c == '\r' || c == '\n') {
            while (buf.len > 0 && (buf.data[buf.len - 1] == ' ' || buf.data[buf.len - 1] == '\t')) {
                buf.len--;
            }
            size_t nl_count = 0;
            while (p->pos < p->len) {
                if (p->src[p->pos] == '\r' || p->src[p->pos] == '\n') {
                    yp_consume_eol(p);
                    if (yp_at_doc_start(p) || yp_at_doc_end(p)) {
                        ag_buf_destroy(&buf);
                        cyq_err_set(p->err, p->line, 1,
                                    "yaml: unexpected document marker in single-quoted string");
                        return false;
                    }
                    nl_count++;
                    yp_skip_inline_ws(p);
                } else {
                    break;
                }
            }
            if (nl_count == 1) {
                if (!ag_buf_append_ch(&buf, ' ')) { ag_buf_destroy(&buf); return false; }
            } else {
                for (size_t i = 1; i < nl_count; ++i) {
                    if (!ag_buf_append_ch(&buf, '\n')) { ag_buf_destroy(&buf); return false; }
                }
            }
            continue;
        }
        p->pos++;
        if (!ag_buf_append_ch(&buf, c)) {
            ag_buf_destroy(&buf);
            return false;
        }
    }
    ag_buf_destroy(&buf);
    cyq_err_set(p->err, p->line, (size_t)yp_col(p) + 1, "yaml: unterminated single-quoted string");
    return false;
}

void cyq_yaml_resolve_plain_into(const char *s, size_t len, cyq_val_t *out) {
    out->flags = 0;
    out->map_bkt_log2 = 0;
    if (len == 0) {
        out->type = CYQ_NULL;
        return;
    }
    unsigned char c0 = (unsigned char)s[0];
    // Fast reject: almost all plain strings start with a letter that isn't n/N/t/T/f/F, or aren't 1/4/5 chars
    if (c0 > '9') {
        if (len == 4) {
            if ((c0 == 't' || c0 == 'T') &&
                (memcmp(s, "true", 4) == 0 || memcmp(s, "True", 4) == 0 ||
                 memcmp(s, "TRUE", 4) == 0)) {
                out->type = CYQ_BOOL;
                out->u.b = true;
                return;
            }
            if ((c0 == 'n' || c0 == 'N') &&
                (memcmp(s, "null", 4) == 0 || memcmp(s, "Null", 4) == 0 ||
                 memcmp(s, "NULL", 4) == 0)) {
                out->type = CYQ_NULL;
                return;
            }
        } else if (len == 5 && (c0 == 'f' || c0 == 'F')) {
            if (memcmp(s, "false", 5) == 0 || memcmp(s, "False", 5) == 0 ||
                memcmp(s, "FALSE", 5) == 0) {
                out->type = CYQ_BOOL;
                out->u.b = false;
                return;
            }
        } else if (len == 1 && c0 == '~') {
            out->type = CYQ_NULL;
            return;
        }
        out->type = CYQ_STR;
        out->u.s.ptr = s;
        out->u.s.len = len;
        return;
    }

    // Fast reject: if first char cannot start a number or special float ('.', '+', '-', '0'..'9')
    if (!((c0 >= '0' && c0 <= '9') || c0 == '+' || c0 == '-' || c0 == '.')) {
        out->type = CYQ_STR;
        out->u.s.ptr = s;
        out->u.s.len = len;
        return;
    }

    // Special YAML 1.2 floats
    if (c0 == '.' && len == 4) {
        if (memcmp(s, ".inf", 4) == 0 || memcmp(s, ".Inf", 4) == 0 || memcmp(s, ".INF", 4) == 0) {
            out->type = CYQ_FLOAT;
            out->u.f = INFINITY;
            return;
        }
        if (memcmp(s, ".nan", 4) == 0 || memcmp(s, ".NaN", 4) == 0 || memcmp(s, ".NAN", 4) == 0) {
            out->type = CYQ_FLOAT;
            out->u.f = NAN;
            return;
        }
    } else if (len == 5 && (c0 == '+' || c0 == '-') && s[1] == '.') {
        if (memcmp(s + 1, ".inf", 4) == 0 || memcmp(s + 1, ".Inf", 4) == 0 ||
            memcmp(s + 1, ".INF", 4) == 0) {
            out->type = CYQ_FLOAT;
            out->u.f = (c0 == '-') ? -INFINITY : INFINITY;
            return;
        }
    }

    // Hex / Octal integers (YAML 1.2 core schema: 0x..., 0o...)
    if (len >= 3 && c0 == '0' && (s[1] == 'x' || s[1] == 'o')) {
        uint64_t base = s[1] == 'x' ? 16ULL : 8ULL;
        uint64_t acc = 0;
        bool valid = true;
        for (size_t i = 2; i < len; ++i) {
            int d = hex_d(s[i]);
            if (d < 0 || (uint64_t)d >= base || acc > ((uint64_t)INT64_MAX - (uint64_t)d) / base) {
                valid = false;
                break;
            }
            acc = acc * base + (uint64_t)d;
        }
        if (valid) {
            out->type = CYQ_INT;
            out->u.i = (int64_t)acc;
            return;
        }
    }

    // Decimal integer or float (single-pass accumulation + Clinger bit-exact float fast path)
    size_t i = 0;
    bool neg = false;
    if (c0 == '+' || c0 == '-') {
        neg = (c0 == '-');
        i++;
    }
    if (i < len && ((s[i] >= '0' && s[i] <= '9') || s[i] == '.')) {
        uint64_t mant = 0;
        uint64_t limit = neg ? ((uint64_t)INT64_MAX + 1ULL) : (uint64_t)INT64_MAX;
        bool int_overflow = false;
        bool mant_overflow = false;
        size_t int_digits = 0;
        while (i < len && s[i] >= '0' && s[i] <= '9') {
            uint64_t d = (uint64_t)(s[i] - '0');
            if (!int_overflow) {
                if (mant > (limit - d) / 10ULL) {
                    int_overflow = true;
                    mant_overflow = true;
                } else {
                    mant = mant * 10ULL + d;
                }
            }
            int_digits++;
            i++;
        }
        if (i == len && int_digits > 0 && !int_overflow) {
            out->type = CYQ_INT;
            out->u.i = neg ? (mant == (uint64_t)INT64_MAX + 1ULL ? INT64_MIN : -(int64_t)mant)
                           : (int64_t)mant;
            return;
        }
        bool has_dot = false;
        size_t frac_digits = 0;
        int exp10 = 0;
        if (i < len && s[i] == '.') {
            has_dot = true;
            i++;
            while (i < len && s[i] >= '0' && s[i] <= '9') {
                uint64_t d = (uint64_t)(s[i] - '0');
                if (!mant_overflow) {
                    if (mant <= (9007199254740991ULL - d) / 10ULL && exp10 > -10000) {
                        mant = mant * 10ULL + d;
                        exp10--;
                    } else {
                        mant_overflow = true;
                    }
                }
                frac_digits++;
                i++;
            }
        }
        bool has_exp = false;
        size_t exp_digits = 0;
        int explicit_exp = 0;
        bool exp_neg = false;
        if (i < len && (s[i] == 'e' || s[i] == 'E') && (int_digits > 0 || frac_digits > 0)) {
            has_exp = true;
            i++;
            if (i < len && (s[i] == '+' || s[i] == '-')) {
                exp_neg = (s[i] == '-');
                i++;
            }
            while (i < len && s[i] >= '0' && s[i] <= '9') {
                if (explicit_exp < 10000) {
                    explicit_exp = explicit_exp * 10 + (s[i] - '0');
                } else {
                    mant_overflow = true;
                }
                exp_digits++;
                i++;
            }
        }
        if (i == len && (int_digits > 0 || frac_digits > 0) && (!has_exp || exp_digits > 0) &&
            (has_dot || has_exp)) {
            if (!mant_overflow) {
                int total_exp = exp10 + (exp_neg ? -explicit_exp : explicit_exp);
                double dv = 0.0;
                if (cyq_clinger_double(mant, total_exp, neg, &dv)) {
                    out->type = CYQ_FLOAT;
                    out->u.f = dv;
                    return;
                }
            }
            char stack_tmp[128];
            char *tmp = stack_tmp;
            if (len >= sizeof(stack_tmp)) {
                tmp = (char *)malloc(len + 1);
            }
            if (tmp != nullptr) {
                memcpy(tmp, s, len);
                tmp[len] = '\0';
                char *endp = nullptr;
                double dv = strtod(tmp, &endp);
                bool ok_f = (endp == tmp + len);
                if (tmp != stack_tmp) free(tmp);
                if (ok_f) {
                    out->type = CYQ_FLOAT;
                    out->u.f = dv;
                    return;
                }
            }
        }
    }

    out->type = CYQ_STR;
    out->u.s.ptr = s;
    out->u.s.len = len;
}

static cyq_val_t *yp_resolve_plain_scalar(ag_arena_t *a, const char *s, size_t len,
                                          yaml_tag_t tag, bool borrow) {
    if (AG_LIKELY(tag == YTAG_NONE)) {
        if (AG_UNLIKELY(len == 0)) return cyq_val_null(a);
        unsigned char c0 = (unsigned char)s[0];
        if (AG_LIKELY(c0 > '9')) {
            if (len > 5 || (len != 4 && len != 5 && len != 1)) {
                return borrow ? cyq_val_str_owned(a, s, len) : cyq_val_str(a, s, len);
            }
            if (len == 4) {
                if ((c0 == 't' || c0 == 'T') &&
                    (memcmp(s, "true", 4) == 0 || memcmp(s, "True", 4) == 0 ||
                     memcmp(s, "TRUE", 4) == 0)) {
                    return cyq_val_bool(a, true);
                }
                if ((c0 == 'n' || c0 == 'N') &&
                    (memcmp(s, "null", 4) == 0 || memcmp(s, "Null", 4) == 0 ||
                     memcmp(s, "NULL", 4) == 0)) {
                    return cyq_val_null(a);
                }
            } else if (len == 5 && (c0 == 'f' || c0 == 'F')) {
                if (memcmp(s, "false", 5) == 0 || memcmp(s, "False", 5) == 0 ||
                    memcmp(s, "FALSE", 5) == 0) {
                    return cyq_val_bool(a, false);
                }
            } else if (len == 1 && c0 == '~') {
                return cyq_val_null(a);
            }
            return borrow ? cyq_val_str_owned(a, s, len) : cyq_val_str(a, s, len);
        }
        cyq_val_t tmp;
        cyq_yaml_resolve_plain_into(s, len, &tmp);
        switch (tmp.type) {
        case CYQ_NULL: return cyq_val_null(a);
        case CYQ_BOOL: return cyq_val_bool(a, tmp.u.b);
        case CYQ_INT: return cyq_val_int(a, tmp.u.i);
        case CYQ_FLOAT: return cyq_val_float(a, tmp.u.f);
        default: return borrow ? cyq_val_str_owned(a, s, len) : cyq_val_str(a, s, len);
        }
    }
    if (tag == YTAG_STR) {
        return borrow ? cyq_val_str_owned(a, s, len) : cyq_val_str(a, s, len);
    }
    if (tag == YTAG_NULL) {
        return cyq_val_null(a);
    }
    if (tag == YTAG_OTHER || tag == YTAG_INT) {
        cyq_val_t tmp;
        cyq_yaml_resolve_plain_into(s, len, &tmp);
        switch (tmp.type) {
        case CYQ_NULL: return cyq_val_null(a);
        case CYQ_BOOL: return cyq_val_bool(a, tmp.u.b);
        case CYQ_INT: return cyq_val_int(a, tmp.u.i);
        case CYQ_FLOAT: return cyq_val_float(a, tmp.u.f);
        default: return borrow ? cyq_val_str_owned(a, s, len) : cyq_val_str(a, s, len);
        }
    }
    if (tag == YTAG_BOOL) {
        return cyq_val_bool(a, len > 0 && (s[0] == 't' || s[0] == 'T' || s[0] == 'y' || s[0] == 'Y'));
    }
    // YTAG_FLOAT
    cyq_val_t tmp;
    cyq_yaml_resolve_plain_into(s, len, &tmp);
    if (tmp.type == CYQ_FLOAT) return cyq_val_float(a, tmp.u.f);
    if (tmp.type == CYQ_INT) return cyq_val_float(a, (double)tmp.u.i);
    return borrow ? cyq_val_str_owned(a, s, len) : cyq_val_str(a, s, len);
}

static bool yp_parse_props(yaml_p_t *p, yaml_props_t *props) {
    props->anchor = nullptr;
    props->anchor_len = 0;
    props->tag = YTAG_NONE;

    for (int iter = 0; iter < 2; ++iter) {
        yp_skip_inline_ws(p);
        if (p->pos >= p->len) break;
        char c = p->src[p->pos];
        if (c == '&' && props->anchor == nullptr) {
            p->pos++;
            size_t start = p->pos;
            while (p->pos < p->len && !is_ws_or_eol(p, p->pos) && !is_flow_indicator(p->src[p->pos])) {
                p->pos++;
            }
            if (p->pos == start) {
                cyq_err_set(p->err, p->line, (size_t)yp_col(p) + 1, "yaml: empty anchor name");
                return false;
            }
            props->anchor = p->src + start;
            props->anchor_len = p->pos - start;
        } else if (c == '!' && props->tag == YTAG_NONE) {
            size_t start = p->pos;
            if (p->pos + 1 < p->len && p->src[p->pos + 1] == '<') {
                p->pos += 2;
                while (p->pos < p->len && p->src[p->pos] != '>' &&
                       p->src[p->pos] != '\n' && p->src[p->pos] != '\r') {
                    p->pos++;
                }
                if (p->pos >= p->len || p->src[p->pos] != '>') {
                    cyq_err_set(p->err, p->line, (size_t)yp_col(p) + 1,
                                "yaml: unterminated verbatim tag");
                    return false;
                }
                p->pos++;
            } else {
                while (p->pos < p->len && !is_ws_or_eol(p, p->pos) &&
                       !is_flow_indicator(p->src[p->pos])) {
                    p->pos++;
                }
            }
            const char *ts = p->src + start;
            size_t tlen = p->pos - start;
            if ((tlen == 5 && memcmp(ts, "!!str", 5) == 0) ||
                (tlen == 24 && memcmp(ts, "!<tag:yaml.org,2002:str>", 24) == 0)) {
                props->tag = YTAG_STR;
            } else if (tlen == 5 && memcmp(ts, "!!int", 5) == 0) {
                props->tag = YTAG_INT;
            } else if (tlen == 7 && memcmp(ts, "!!float", 7) == 0) {
                props->tag = YTAG_FLOAT;
            } else if (tlen == 6 && memcmp(ts, "!!bool", 6) == 0) {
                props->tag = YTAG_BOOL;
            } else if (tlen == 6 && memcmp(ts, "!!null", 6) == 0) {
                props->tag = YTAG_NULL;
            } else {
                props->tag = YTAG_OTHER;
            }
        } else {
            break;
        }
    }
    yp_skip_inline_ws(p);
    return true;
}

static cyq_val_t *yp_parse_block_scalar(yaml_p_t *p, int parent_indent) {
    bool folded = (p->src[p->pos] == '>');
    p->pos++;

    int chomp = 0; // 0 = clip, -1 = strip, 1 = keep
    int explicit_indent = 0;
    for (int i = 0; i < 2 && p->pos < p->len; ++i) {
        char c = p->src[p->pos];
        if (c == '-' && chomp == 0) {
            chomp = -1;
            p->pos++;
        } else if (c == '+' && chomp == 0) {
            chomp = 1;
            p->pos++;
        } else if (c >= '1' && c <= '9' && explicit_indent == 0) {
            explicit_indent = c - '0';
            p->pos++;
        } else {
            break;
        }
    }
    yp_skip_comment_to_eol(p);
    if (p->pos < p->len && p->src[p->pos] != '\n' && p->src[p->pos] != '\r') {
        cyq_err_set(p->err, p->line, (size_t)yp_col(p) + 1, "yaml: invalid block scalar header");
        return nullptr;
    }
    yp_consume_eol(p);

    typedef struct {
        const char *ptr;
        size_t len;
        int spaces;
        bool empty;
    } b_line_t;

    b_line_t *lines = nullptr;
    size_t nlines = 0;
    size_t cap = 0;

    int min_indent = parent_indent < 0 ? 0 : parent_indent + 1;
    int content_indent = explicit_indent > 0 ? ((parent_indent < 0 ? 0 : parent_indent) + explicit_indent) : -1;

    while (p->pos < p->len) {
        if (yp_at_doc_start(p) || yp_at_doc_end(p)) {
            break;
        }
        size_t lstart = p->pos;
        size_t sp = 0;
        while (p->pos + sp < p->len && p->src[p->pos + sp] == ' ') {
            sp++;
        }
        size_t lend = p->pos + sp;
        while (lend < p->len && p->src[lend] != '\n' && p->src[lend] != '\r') {
            lend++;
        }
        bool is_empty = (lend == p->pos + sp);

        if (!is_empty) {
            if (content_indent < 0) {
                if ((int)sp < min_indent) {
                    break;
                }
                content_indent = (int)sp;
            } else if ((int)sp < content_indent) {
                break;
            }
        }

        if (nlines == cap) {
            size_t ncap = cap == 0 ? 16 : cap * 2;
            b_line_t *nl = (b_line_t *)realloc(lines, ncap * sizeof(b_line_t));
            if (nl == nullptr) {
                free(lines);
                return nullptr;
            }
            lines = nl;
            cap = ncap;
        }
        lines[nlines++] = (b_line_t){
            .ptr = p->src + lstart,
            .len = lend - lstart,
            .spaces = (int)sp,
            .empty = is_empty,
        };
        p->pos = lend;
        yp_consume_eol(p);
    }

    if (content_indent < 0) {
        content_indent = min_indent;
    }

    // Count trailing empty lines
    size_t content_end = nlines;
    while (content_end > 0 && lines[content_end - 1].empty) {
        content_end--;
    }
    size_t trailing_blanks = nlines - content_end;

    ag_buf_t out;
    ag_buf_init(&out);

    if (content_end == 0) {
        if (chomp > 0) {
            for (size_t i = 0; i < trailing_blanks; ++i) {
                if (!ag_buf_append_ch(&out, '\n')) {
                    free(lines);
                    ag_buf_destroy(&out);
                    return nullptr;
                }
            }
        }
    } else if (!folded) {
        for (size_t i = 0; i < content_end; ++i) {
            if (i > 0 && !ag_buf_append_ch(&out, '\n')) {
                free(lines);
                ag_buf_destroy(&out);
                return nullptr;
            }
            if (!lines[i].empty) {
                size_t skip = (size_t)content_indent;
                if (skip > lines[i].len) skip = lines[i].len;
                if (!ag_buf_append(&out, lines[i].ptr + skip, lines[i].len - skip)) {
                    free(lines);
                    ag_buf_destroy(&out);
                    return nullptr;
                }
            } else if (lines[i].spaces > content_indent) {
                size_t extra = (size_t)(lines[i].spaces - content_indent);
                if (!ag_buf_append(&out, lines[i].ptr + content_indent, extra)) {
                    free(lines);
                    ag_buf_destroy(&out);
                    return nullptr;
                }
            }
        }
    } else {
        // Folded scalar (>)
        bool prev_more = false;
        bool has_prev = false;
        size_t blank_run = 0;
        for (size_t i = 0; i < content_end; ++i) {
            if (lines[i].empty) {
                blank_run++;
                continue;
            }
            size_t skip = (size_t)content_indent;
            if (skip > lines[i].len) skip = lines[i].len;
            const char *txt = lines[i].ptr + skip;
            size_t tlen = lines[i].len - skip;
            bool cur_more = (tlen > 0 && (txt[0] == ' ' || txt[0] == '\t'));

            if (!has_prev) {
                for (size_t b = 0; b < blank_run; ++b) {
                    if (!ag_buf_append_ch(&out, '\n')) {
                        free(lines);
                        ag_buf_destroy(&out);
                        return nullptr;
                    }
                }
            } else if (prev_more || cur_more) {
                for (size_t b = 0; b <= blank_run; ++b) {
                    if (!ag_buf_append_ch(&out, '\n')) {
                        free(lines);
                        ag_buf_destroy(&out);
                        return nullptr;
                    }
                }
            } else if (blank_run == 0) {
                if (!ag_buf_append_ch(&out, ' ')) {
                    free(lines);
                    ag_buf_destroy(&out);
                    return nullptr;
                }
            } else {
                for (size_t b = 0; b < blank_run; ++b) {
                    if (!ag_buf_append_ch(&out, '\n')) {
                        free(lines);
                        ag_buf_destroy(&out);
                        return nullptr;
                    }
                }
            }
            if (!ag_buf_append(&out, txt, tlen)) {
                free(lines);
                ag_buf_destroy(&out);
                return nullptr;
            }
            blank_run = 0;
            has_prev = true;
            prev_more = cur_more;
        }
    }

    if (content_end > 0) {
        if (chomp == 0) {
            if (!ag_buf_append_ch(&out, '\n')) {
                free(lines);
                ag_buf_destroy(&out);
                return nullptr;
            }
        } else if (chomp > 0) {
            for (size_t i = 0; i <= trailing_blanks; ++i) {
                if (!ag_buf_append_ch(&out, '\n')) {
                    free(lines);
                    ag_buf_destroy(&out);
                    return nullptr;
                }
            }
        }
    }

    free(lines);
    cyq_val_t *v = cyq_val_str(p->arena, out.data != nullptr ? out.data : "", out.len);
    ag_buf_destroy(&out);
    return v;
}

static cyq_val_t *yp_parse_flow_node(yaml_p_t *p, int depth);

static void yp_skip_flow_ws(yaml_p_t *p) {
    while (p->pos < p->len) {
        char c = p->src[p->pos];
        if (c == ' ' || c == '\t') {
            p->pos++;
        } else if (c == '\r' || c == '\n') {
            yp_consume_eol(p);
            if (yp_at_doc_start(p) || yp_at_doc_end(p)) {
                break;
            }
        } else if (c == '#') {
            yp_skip_to_next_line(p);
            if (yp_at_doc_start(p) || yp_at_doc_end(p)) {
                break;
            }
        } else {
            break;
        }
    }
}

static cyq_val_t *yp_parse_flow_seq(yaml_p_t *p, int depth) {
    p->pos++; // skip '['
    cyq_val_t *arr = cyq_val_array(p->arena);
    if (arr == nullptr) return nullptr;

    for (;;) {
        yp_skip_flow_ws(p);
        if (p->pos >= p->len) {
            cyq_err_set(p->err, p->line, (size_t)yp_col(p) + 1, "yaml: unterminated flow sequence");
            return nullptr;
        }
        if (p->src[p->pos] == ']') {
            p->pos++;
            return arr;
        }
        cyq_val_t *item = yp_parse_flow_node(p, depth + 1);
        if (item == nullptr) return nullptr;
        if (!cyq_arr_push(p->arena, arr, item)) return nullptr;

        yp_skip_flow_ws(p);
        if (p->pos >= p->len) {
            cyq_err_set(p->err, p->line, (size_t)yp_col(p) + 1, "yaml: unterminated flow sequence");
            return nullptr;
        }
        if (p->src[p->pos] == ',') {
            p->pos++;
            continue;
        }
        if (p->src[p->pos] == ']') {
            p->pos++;
            return arr;
        }
        cyq_err_set(p->err, p->line, (size_t)yp_col(p) + 1,
                    "yaml: expected ',' or ']' in flow sequence");
        return nullptr;
    }
}

static cyq_val_t *yp_clone_alias(yaml_p_t *p, const cyq_val_t *orig) {
    cyq_val_t *c = cyq_val_clone_budget(p->arena, orig, &p->alias_budget);
    if (c == nullptr && p->alias_budget == 0) {
        cyq_err_set(p->err, p->line, (size_t)yp_col(p) + 1,
                    "yaml: alias expansion limit exceeded");
    }
    return c;
}

static bool yp_merge_into_map(yaml_p_t *p, cyq_val_t *dst, const cyq_val_t *src, int depth) {
    if (src == nullptr) return true;
    if (depth > CYQ_MAX_DEPTH) {
        cyq_err_set(p->err, p->line, (size_t)yp_col(p) + 1, "yaml: merge nesting too deep");
        return false;
    }
    if (src->type == CYQ_MAP) {
        for (size_t i = 0; i < src->map_len; ++i) {
            const cyq_kv_t *e = &src->u.map.entries[i];
            if (cyq_map_find(dst, e->key, e->key_len) == nullptr) {
                cyq_val_t *cloned = yp_clone_alias(p, e->val);
                if (cloned == nullptr ||
                    !cyq_map_set_owned(p->arena, dst, e->key, e->key_len, cloned)) {
                    return false;
                }
            }
        }
        return true;
    }
    if (src->type == CYQ_ARRAY) {
        for (size_t i = 0; i < src->u.arr.len; ++i) {
            if (src->u.arr.items[i] != nullptr && src->u.arr.items[i]->type == CYQ_MAP) {
                if (!yp_merge_into_map(p, dst, src->u.arr.items[i], depth + 1)) return false;
            }
        }
        return true;
    }
    return true;
}

static cyq_val_t *yp_parse_flow_map(yaml_p_t *p, int depth) {
    p->pos++; // skip '{'
    cyq_val_t *map = cyq_val_map(p->arena);
    if (map == nullptr) return nullptr;

    for (;;) {
        yp_skip_flow_ws(p);
        if (p->pos >= p->len) {
            cyq_err_set(p->err, p->line, (size_t)yp_col(p) + 1, "yaml: unterminated flow mapping");
            return nullptr;
        }
        if (p->src[p->pos] == '}') {
            p->pos++;
            return map;
        }

        const char *kptr = nullptr;
        size_t klen = 0;
        bool key_quoted = false;
        char c = p->src[p->pos];
        if (c == '"') {
            if (!yp_parse_dquoted(p, &kptr, &klen)) return nullptr;
            key_quoted = true;
        } else if (c == '\'') {
            if (!yp_parse_squoted(p, &kptr, &klen)) return nullptr;
            key_quoted = true;
        } else {
            size_t start = p->pos;
            while (p->pos < p->len) {
                char ch = p->src[p->pos];
                if (is_flow_indicator(ch) || ch == '\n' || ch == '\r') break;
                if (ch == ':' && (is_ws_or_eol(p, p->pos + 1) ||
                                  (p->pos + 1 < p->len && is_flow_indicator(p->src[p->pos + 1])))) {
                    break;
                }
                if (ch == '#' && p->pos > start && is_ws_inline(p->src[p->pos - 1])) break;
                p->pos++;
            }
            size_t end = p->pos;
            while (end > start && is_ws_inline(p->src[end - 1])) end--;
            kptr = p->src + start;
            klen = end - start;
        }

        yp_skip_flow_ws(p);
        cyq_val_t *val = nullptr;
        if (p->pos < p->len && p->src[p->pos] == ':') {
            p->pos++;
            yp_skip_flow_ws(p);
            if (p->pos < p->len && (p->src[p->pos] == ',' || p->src[p->pos] == '}')) {
                val = cyq_val_null(p->arena);
            } else {
                val = yp_parse_flow_node(p, depth + 1);
            }
        } else {
            val = cyq_val_null(p->arena);
        }
        if (val == nullptr) return nullptr;

        if (!key_quoted && klen == 2 && memcmp(kptr, "<<", 2) == 0 &&
            (val->type == CYQ_MAP || val->type == CYQ_ARRAY)) {
            if (!yp_merge_into_map(p, map, val, 0)) return nullptr;
        } else {
            if (!cyq_map_set_owned(p->arena, map, kptr, klen, val)) return nullptr;
        }

        yp_skip_flow_ws(p);
        if (p->pos >= p->len) {
            cyq_err_set(p->err, p->line, (size_t)yp_col(p) + 1, "yaml: unterminated flow mapping");
            return nullptr;
        }
        if (p->src[p->pos] == ',') {
            p->pos++;
            continue;
        }
        if (p->src[p->pos] == '}') {
            p->pos++;
            return map;
        }
        cyq_err_set(p->err, p->line, (size_t)yp_col(p) + 1,
                    "yaml: expected ',' or '}' in flow mapping");
        return nullptr;
    }
}

static cyq_val_t *yp_parse_flow_node(yaml_p_t *p, int depth) {
    if (depth > CYQ_MAX_DEPTH) {
        cyq_err_set(p->err, p->line, (size_t)yp_col(p) + 1, "yaml: maximum nesting depth exceeded");
        return nullptr;
    }
    yp_skip_flow_ws(p);
    if (p->pos >= p->len) {
        return cyq_val_null(p->arena);
    }
    yaml_props_t props = {};
    if (!yp_parse_props(p, &props)) return nullptr;
    yp_skip_flow_ws(p);
    if (p->pos >= p->len) {
        cyq_val_t *v = cyq_val_null(p->arena);
        if (props.anchor != nullptr && !yp_anchor_set(p, props.anchor, props.anchor_len, v)) {
            return nullptr;
        }
        return v;
    }

    char c = p->src[p->pos];
    cyq_val_t *v = nullptr;
    if (c == '*') {
        p->pos++;
        size_t start = p->pos;
        while (p->pos < p->len && !is_ws_or_eol(p, p->pos) && !is_flow_indicator(p->src[p->pos])) {
            p->pos++;
        }
        cyq_val_t *orig = yp_anchor_get(p, p->src + start, p->pos - start);
        if (orig == nullptr) {
            cyq_err_set(p->err, p->line, (size_t)yp_col(p) + 1, "yaml: unknown alias '*%.*s'",
                        (int)(p->pos - start), p->src + start);
            return nullptr;
        }
        return yp_clone_alias(p, orig);
    }
    if (c == '[') {
        v = yp_parse_flow_seq(p, depth);
    } else if (c == '{') {
        v = yp_parse_flow_map(p, depth);
    } else if (c == '"') {
        const char *s = nullptr;
        size_t slen = 0;
        if (!yp_parse_dquoted(p, &s, &slen)) return nullptr;
        v = cyq_val_str_owned(p->arena, s, slen);
        if (v != nullptr) v->flags |= CYQ_FLAG_STR_QUOTED;
    } else if (c == '\'') {
        const char *s = nullptr;
        size_t slen = 0;
        if (!yp_parse_squoted(p, &s, &slen)) return nullptr;
        v = cyq_val_str_owned(p->arena, s, slen);
        if (v != nullptr) v->flags |= CYQ_FLAG_STR_QUOTED;
    } else {
        size_t start = p->pos;
        while (p->pos < p->len) {
            char ch = p->src[p->pos];
            if (is_flow_indicator(ch) || ch == '\n' || ch == '\r') break;
            if (ch == '#' && p->pos > start && is_ws_inline(p->src[p->pos - 1])) break;
            p->pos++;
        }
        size_t end = p->pos;
        while (end > start && is_ws_inline(p->src[end - 1])) end--;
        v = yp_resolve_plain_scalar(p->arena, p->src + start, end - start, props.tag, true);
    }
    if (v != nullptr && props.anchor != nullptr) {
        if (!yp_anchor_set(p, props.anchor, props.anchor_len, v)) return nullptr;
    }
    return v;
}

// Returns true if current line starts a block map entry.
// For plain keys, sets *out_colon_pos to the exact ':' index (SIZE_MAX for quoted/? keys).
static bool yp_find_block_map_colon(const yaml_p_t *p, size_t *out_colon_pos) {
    if (out_colon_pos != nullptr) *out_colon_pos = SIZE_MAX;
    if (p->pos >= p->len) return false;
    char first = p->src[p->pos];
    if (first == '?' && is_ws_or_eol(p, p->pos + 1)) return true;
    if (first == '-' && is_ws_or_eol(p, p->pos + 1)) return false;
    if (first == '[' || first == '{' || first == '|' || first == '>' || first == '*' ||
        first == '&' || first == '!') {
        return false;
    }

    size_t i = p->pos;
    if (first == '"') {
        i++;
        while (i < p->len) {
            i += cyq_simd_find_yaml_dq_stop(p->src + i, p->len - i);
            if (i >= p->len || p->src[i] == '\n' || p->src[i] == '\r') return false;
            if (p->src[i] == '\\') {
                i += (i + 1 < p->len) ? 2 : 1;
                continue;
            }
            if (p->src[i] == '"') {
                i++;
                while (i < p->len && is_ws_inline(p->src[i])) i++;
                return i < p->len && p->src[i] == ':' && is_ws_or_eol(p, i + 1);
            }
        }
        return false;
    }
    if (first == '\'') {
        i++;
        while (i < p->len) {
            i += cyq_simd_find_yaml_sq_stop(p->src + i, p->len - i);
            if (i >= p->len || p->src[i] == '\n' || p->src[i] == '\r') return false;
            if (p->src[i] == '\'') {
                if (i + 1 < p->len && p->src[i + 1] == '\'') {
                    i += 2;
                    continue;
                }
                i++;
                while (i < p->len && is_ws_inline(p->src[i])) i++;
                return i < p->len && p->src[i] == ':' && is_ws_or_eol(p, i + 1);
            }
        }
        return false;
    }

    while (i < p->len) {
        i += cyq_simd_find_yaml_key_stop(p->src + i, p->len - i);
        if (i >= p->len) return false;
        char ch = p->src[i];
        if (ch == '\n' || ch == '\r') return false;
        if (ch == '#') {
            if (i > p->pos && is_ws_inline(p->src[i - 1])) return false;
            i++;
            continue;
        }
        // ch == ':'
        if (is_ws_or_eol(p, i + 1)) {
            if (out_colon_pos != nullptr) *out_colon_pos = i;
            return true;
        }
        i++;
    }
    return false;
}

static bool yp_line_has_block_map_colon(const yaml_p_t *p) {
    return yp_find_block_map_colon(p, nullptr);
}

static cyq_val_t *yp_parse_plain_block_scalar(yaml_p_t *p, int min_cont_indent, yaml_tag_t tag) {
    // First line (SIMD scan + zero heap alloc fast path when single-line!)
    size_t start = p->pos;
    while (p->pos < p->len) {
        p->pos += cyq_simd_find_yaml_plain_stop(p->src + p->pos, p->len - p->pos);
        if (p->pos >= p->len) break;
        char ch = p->src[p->pos];
        if (ch == '\n' || ch == '\r') break;
        // ch == '#'
        if (p->pos > start && is_ws_inline(p->src[p->pos - 1])) break;
        p->pos++;
    }
    size_t end = p->pos;
    while (end > start && is_ws_inline(p->src[end - 1])) end--;
    if (p->pos < p->len && p->src[p->pos] == '#') {
        yp_skip_comment_to_eol(p);
    }
    yp_consume_eol(p);

    // Fast reject for the 99.9% single-line case: skip leading spaces on next line ONCE and leave
    // p->pos right at the first non-space token (preserving p->line_start so yp_col(p) == sp!)
    if (p->pos < p->len) {
        size_t sp = cyq_simd_skip_spaces(p->src + p->pos, p->len - p->pos);
        if (p->pos + sp < p->len) {
            char nc = p->src[p->pos + sp];
            if (nc != '\n' && nc != '\r' && nc != '\t' && nc != '#' &&
                min_cont_indent > 0 && sp < (size_t)min_cont_indent) {
                if (sp > 0) {
                    p->pos += sp;
                }
                return yp_resolve_plain_scalar(p->arena, p->src + start, end - start, tag, true);
            }
        }
    }

    // Peek for multiline continuation before allocating any buffer
    ag_buf_t buf;
    ag_buf_init(&buf);
    bool multiline = false;

    while (p->pos < p->len) {
        size_t save_pos = p->pos;
        size_t save_line = p->line;
        size_t save_ls = p->line_start;

        size_t blank_lines = 0;
        while (p->pos < p->len) {
            if (yp_at_doc_start(p) || yp_at_doc_end(p)) break;
            size_t ls = p->pos;
            yp_skip_inline_ws(p);
            if (p->pos >= p->len || p->src[p->pos] == '#') {
                p->pos = ls;
                break;
            }
            if (p->src[p->pos] == '\r' || p->src[p->pos] == '\n') {
                yp_consume_eol(p);
                blank_lines++;
                continue;
            }
            break;
        }

        if (p->pos >= p->len || yp_at_doc_start(p) || yp_at_doc_end(p) ||
            p->src[p->pos] == '#' || yp_col(p) < min_cont_indent || yp_is_seq_entry(p) ||
            yp_line_has_block_map_colon(p)) {
            p->pos = save_pos;
            p->line = save_line;
            p->line_start = save_ls;
            break;
        }

        if (!multiline) {
            multiline = true;
            if (!ag_buf_append(&buf, p->src + start, end - start)) {
                ag_buf_destroy(&buf);
                return nullptr;
            }
        }
        if (blank_lines == 0) {
            if (!ag_buf_append_ch(&buf, ' ')) {
                ag_buf_destroy(&buf);
                return nullptr;
            }
        } else {
            for (size_t b = 0; b < blank_lines; ++b) {
                if (!ag_buf_append_ch(&buf, '\n')) {
                    ag_buf_destroy(&buf);
                    return nullptr;
                }
            }
        }

        size_t cstart = p->pos;
        while (p->pos < p->len) {
            p->pos += cyq_simd_find_yaml_plain_stop(p->src + p->pos, p->len - p->pos);
            if (p->pos >= p->len) break;
            char ch = p->src[p->pos];
            if (ch == '\n' || ch == '\r') break;
            if (p->pos > cstart && is_ws_inline(p->src[p->pos - 1])) break;
            p->pos++;
        }
        size_t cend = p->pos;
        while (cend > cstart && is_ws_inline(p->src[cend - 1])) cend--;
        if (!ag_buf_append(&buf, p->src + cstart, cend - cstart)) {
            ag_buf_destroy(&buf);
            return nullptr;
        }
        if (p->pos < p->len && p->src[p->pos] == '#') {
            yp_skip_comment_to_eol(p);
        }
        yp_consume_eol(p);
    }

    if (!multiline) {
        return yp_resolve_plain_scalar(p->arena, p->src + start, end - start, tag, true);
    }
    cyq_val_t *v = yp_resolve_plain_scalar(p->arena, buf.data != nullptr ? buf.data : "", buf.len,
                                           tag, false);
    ag_buf_destroy(&buf);
    return v;
}

static cyq_val_t *yp_parse_block_node(yaml_p_t *p, int min_indent, int depth);
static cyq_val_t *yp_parse_block_map(yaml_p_t *p, int map_indent, int depth, size_t first_colon);
static cyq_val_t *yp_parse_block_seq(yaml_p_t *p, int seq_indent, int depth);

static cyq_val_t *yp_parse_inline_or_nested(yaml_p_t *p, int parent_indent, bool allow_same_seq,
                                            int depth) {
    if (depth > CYQ_MAX_DEPTH) {
        cyq_err_set(p->err, p->line, (size_t)yp_col(p) + 1, "yaml: maximum nesting depth exceeded");
        return nullptr;
    }

    yp_skip_inline_ws(p);
    yaml_props_t props = {};
    if (p->pos < p->len && (p->src[p->pos] == '&' || p->src[p->pos] == '!')) {
        if (!yp_parse_props(p, &props)) return nullptr;
    }

    // If nothing left on current line (comment or EOL or EOF), value is on next line(s)
    if (p->pos >= p->len || p->src[p->pos] == '#' || p->src[p->pos] == '\r' ||
        p->src[p->pos] == '\n') {
        yp_skip_comment_to_eol(p);
        yp_consume_eol(p);
        yp_skip_blank_and_comments(p);
        if (p->pos >= p->len || yp_at_doc_start(p) || yp_at_doc_end(p)) {
            cyq_val_t *nv = cyq_val_null(p->arena);
            if (props.anchor != nullptr && !yp_anchor_set(p, props.anchor, props.anchor_len, nv)) {
                return nullptr;
            }
            return nv;
        }
        int next_indent = yp_col(p);
        cyq_val_t *v = nullptr;
        if (next_indent > parent_indent) {
            v = yp_parse_block_node(p, next_indent, depth + 1);
        } else if (allow_same_seq && next_indent == parent_indent && yp_is_seq_entry(p)) {
            v = yp_parse_block_seq(p, next_indent, depth + 1);
        } else {
            v = cyq_val_null(p->arena);
        }
        if (v != nullptr && props.anchor != nullptr) {
            if (!yp_anchor_set(p, props.anchor, props.anchor_len, v)) return nullptr;
        }
        return v;
    }

    char c = p->src[p->pos];
    cyq_val_t *v = nullptr;
    if (c == '*') {
        p->pos++;
        size_t start = p->pos;
        while (p->pos < p->len && !is_ws_or_eol(p, p->pos) && !is_flow_indicator(p->src[p->pos])) {
            p->pos++;
        }
        cyq_val_t *orig = yp_anchor_get(p, p->src + start, p->pos - start);
        if (orig == nullptr) {
            cyq_err_set(p->err, p->line, (size_t)yp_col(p) + 1, "yaml: unknown alias '*%.*s'",
                        (int)(p->pos - start), p->src + start);
            return nullptr;
        }
        yp_skip_comment_to_eol(p);
        yp_consume_eol(p);
        v = yp_clone_alias(p, orig);
    } else if (c == '|' || c == '>') {
        v = yp_parse_block_scalar(p, parent_indent);
    } else if (c == '[') {
        v = yp_parse_flow_seq(p, depth + 1);
        if (v != nullptr) {
            yp_skip_comment_to_eol(p);
            yp_consume_eol(p);
        }
    } else if (c == '{') {
        v = yp_parse_flow_map(p, depth + 1);
        if (v != nullptr) {
            yp_skip_comment_to_eol(p);
            yp_consume_eol(p);
        }
    } else if (c == '"') {
        const char *s = nullptr;
        size_t slen = 0;
        if (!yp_parse_dquoted(p, &s, &slen)) return nullptr;
        v = cyq_val_str_owned(p->arena, s, slen);
        if (v != nullptr) v->flags |= CYQ_FLAG_STR_QUOTED;
        yp_skip_comment_to_eol(p);
        yp_consume_eol(p);
    } else if (c == '\'') {
        const char *s = nullptr;
        size_t slen = 0;
        if (!yp_parse_squoted(p, &s, &slen)) return nullptr;
        v = cyq_val_str_owned(p->arena, s, slen);
        if (v != nullptr) v->flags |= CYQ_FLAG_STR_QUOTED;
        yp_skip_comment_to_eol(p);
        yp_consume_eol(p);
    } else {
        v = yp_parse_plain_block_scalar(p, parent_indent + 1, props.tag);
    }

    if (v != nullptr && props.anchor != nullptr) {
        if (!yp_anchor_set(p, props.anchor, props.anchor_len, v)) return nullptr;
    }
    return v;
}

static cyq_val_t *yp_parse_block_seq(yaml_p_t *p, int seq_indent, int depth) {
    if (depth > CYQ_MAX_DEPTH) {
        cyq_err_set(p->err, p->line, (size_t)yp_col(p) + 1, "yaml: maximum nesting depth exceeded");
        return nullptr;
    }
    cyq_val_t *arr = cyq_val_array(p->arena);
    if (arr == nullptr) return nullptr;

    while (p->pos < p->len) {
        yp_skip_blank_and_comments(p);
        if (p->pos >= p->len || yp_at_doc_start(p) || yp_at_doc_end(p)) break;
        if (yp_col(p) != seq_indent || !yp_is_seq_entry(p)) break;

        p->pos++; // consume '-'
        yp_skip_inline_ws(p);

        cyq_val_t *item = nullptr;
        if (p->pos >= p->len || p->src[p->pos] == '#' || p->src[p->pos] == '\r' ||
            p->src[p->pos] == '\n') {
            yp_skip_comment_to_eol(p);
            yp_consume_eol(p);
            yp_skip_blank_and_comments(p);
            if (p->pos < p->len && !yp_at_doc_start(p) && !yp_at_doc_end(p) &&
                yp_col(p) > seq_indent) {
                item = yp_parse_block_node(p, yp_col(p), depth + 1);
            } else {
                item = cyq_val_null(p->arena);
            }
        } else if (yp_is_seq_entry(p)) {
            item = yp_parse_block_seq(p, yp_col(p), depth + 1);
        } else {
            size_t colon_pos = SIZE_MAX;
            if (yp_find_block_map_colon(p, &colon_pos)) {
                item = yp_parse_block_map(p, yp_col(p), depth + 1, colon_pos);
            } else {
                item = yp_parse_inline_or_nested(p, seq_indent, false, depth + 1);
            }
        }

        if (item == nullptr) return nullptr;
        if (!cyq_arr_push(p->arena, arr, item)) return nullptr;
    }
    return arr;
}

// Helper to stage up to 8 map entries on the stack, then finalize into a single contiguous
// exact-fit allocation (eliminates over-allocation and arena doubling waste on small YAML maps!)
enum { YP_MAP_STAGE_CAP = 8 };

static bool yp_map_builder_put(ag_arena_t *a, cyq_val_t **map_out, cyq_kv_t *stage, uint32_t *slen,
                               const char *key, size_t key_len, cyq_val_t *val) {
    if (*map_out != nullptr) {
        return cyq_map_set_owned(a, *map_out, key, key_len, val);
    }
    if (AG_UNLIKELY(key_len > UINT32_MAX)) return false;
    uint32_t h = cyq_hash32(key, key_len);
    uint32_t n = *slen;
    for (uint32_t i = 0; i < n; ++i) {
        if (stage[i].hash == h && stage[i].key_len == key_len &&
            (key_len == 0 || memcmp(stage[i].key, key, key_len) == 0)) {
            stage[i].val = val;
            return true;
        }
    }
    if (n < YP_MAP_STAGE_CAP) {
        stage[n].key = key != nullptr ? key : "";
        stage[n].val = val;
        stage[n].key_len = (uint32_t)key_len;
        stage[n].hash = h;
        *slen = n + 1;
        return true;
    }
    // Spill staged entries into a growable map (cap=16) and insert the 9th key
    cyq_val_t *m = cyq_val_map_cap(a, 16);
    if (AG_UNLIKELY(m == nullptr)) return false;
    memcpy(m->u.map.entries, stage, (size_t)n * sizeof(cyq_kv_t));
    m->map_len = n;
    *map_out = m;
    return cyq_map_set_owned(a, m, key, key_len, val);
}

static bool yp_map_builder_spill(ag_arena_t *a, cyq_val_t **map_out, const cyq_kv_t *stage,
                                 uint32_t slen) {
    if (*map_out != nullptr) return true;
    cyq_val_t *m = cyq_val_map_cap(a, slen >= 8 ? 16 : (slen >= 4 ? 8 : 4));
    if (AG_UNLIKELY(m == nullptr)) return false;
    if (slen > 0) {
        memcpy(m->u.map.entries, stage, (size_t)slen * sizeof(cyq_kv_t));
        m->map_len = slen;
    }
    *map_out = m;
    return true;
}

static cyq_val_t *yp_parse_block_map(yaml_p_t *p, int map_indent, int depth, size_t first_colon) {
    if (depth > CYQ_MAX_DEPTH) {
        cyq_err_set(p->err, p->line, (size_t)yp_col(p) + 1, "yaml: maximum nesting depth exceeded");
        return nullptr;
    }
    cyq_kv_t stage[YP_MAP_STAGE_CAP];
    uint32_t slen = 0;
    cyq_val_t *map = nullptr;

    bool have_first = true;
    while (p->pos < p->len) {
        size_t colon_pos = SIZE_MAX;
        if (have_first) {
            have_first = false;
            colon_pos = first_colon;
        } else {
            if (p->pos < p->len) {
                char c0 = p->src[p->pos];
                if (c0 == ' ' || c0 == '\t' || c0 == '\n' || c0 == '\r' || c0 == '#') {
                    yp_skip_blank_and_comments(p);
                }
            }
            if (p->pos >= p->len) break;
            int indent = yp_col(p);
            if (indent != map_indent) break;
            if (AG_UNLIKELY(map_indent == 0 && (yp_at_doc_start(p) || yp_at_doc_end(p)))) break;
            if (!yp_find_block_map_colon(p, &colon_pos)) break;
        }

        const char *kptr = nullptr;
        size_t klen = 0;
        bool key_quoted = false;

        if (AG_LIKELY(colon_pos != SIZE_MAX)) {
            // Fast path: plain key already located by single SIMD scan!
            size_t start = p->pos;
            size_t end = colon_pos;
            while (end > start && is_ws_inline(p->src[end - 1])) end--;
            kptr = p->src + start;
            klen = end - start;
            p->pos = colon_pos + 1; // consume ':'

            // Ultra-fast path for simple `key: plain_scalar\n` or `key:\n  nested...`
            if (AG_LIKELY(p->pos < p->len && !(klen == 2 && kptr[0] == '<' && kptr[1] == '<'))) {
                char after = p->src[p->pos];
                if (after == ' ' && p->pos + 1 < p->len) {
                    size_t vpos = p->pos + 1;
                    char vc = p->src[vpos];
                    if (vc > ' ' && vc != '#' && vc != '"' && vc != '\'' && vc != '[' &&
                        vc != '{' && vc != '|' && vc != '>' && vc != '&' && vc != '!' &&
                        vc != '*') {
                        // Scan single-line plain scalar directly
                        size_t vstart = vpos;
                        size_t save_line = p->line;
                        size_t save_ls = p->line_start;
                        p->pos = vpos;
                        while (p->pos < p->len) {
                            p->pos += cyq_simd_find_yaml_plain_stop(p->src + p->pos, p->len - p->pos);
                            if (p->pos >= p->len) break;
                            char ch = p->src[p->pos];
                            if (ch == '\n' || ch == '\r') break;
                            if (p->pos > vstart && is_ws_inline(p->src[p->pos - 1])) break;
                            p->pos++;
                        }
                        size_t vend = p->pos;
                        while (vend > vstart && is_ws_inline(p->src[vend - 1])) vend--;
                        if (AG_UNLIKELY(p->pos < p->len && p->src[p->pos] == '#')) {
                            yp_skip_comment_to_eol(p);
                        }
                        yp_consume_eol(p);

                        // Peek next line indent ONCE; if non-blank & <= map_indent, no continuation!
                        bool single_line = (p->pos >= p->len);
                        if (!single_line) {
                            size_t sp = cyq_simd_skip_spaces(p->src + p->pos, p->len - p->pos);
                            if (p->pos + sp < p->len) {
                                char nc = p->src[p->pos + sp];
                                if (nc != '\n' && nc != '\r' && nc != '\t' && nc != '#' &&
                                    map_indent >= 0 && sp <= (size_t)map_indent) {
                                    if (sp > 0) p->pos += sp;
                                    single_line = true;
                                }
                            }
                        }
                        if (AG_LIKELY(single_line)) {
                            cyq_val_t *val = yp_resolve_plain_scalar(
                                p->arena, p->src + vstart, vend - vstart, YTAG_NONE, true);
                            if (AG_UNLIKELY(val == nullptr ||
                                            !yp_map_builder_put(p->arena, &map, stage, &slen, kptr,
                                                                klen, val))) {
                                return nullptr;
                            }
                            continue;
                        }
                        // Rare multiline continuation or blank/comment after scalar: restore and run general path
                        p->pos = vstart;
                        p->line = save_line;
                        p->line_start = save_ls;
                    }
                } else if (after == '\n') {
                    // Ultra-fast path for nested block map/seq (`key:\n  subkey: ...`)
                    size_t save_ls = p->line_start;
                    p->pos++;
                    p->line++;
                    p->line_start = p->pos;
                    if (p->pos < p->len) {
                        size_t sp = cyq_simd_skip_spaces(p->src + p->pos, p->len - p->pos);
                        if (p->pos + sp < p->len && sp <= (size_t)INT_MAX) {
                            char nc = p->src[p->pos + sp];
                            if (nc != '\n' && nc != '\r' && nc != '\t' && nc != '#' &&
                                nc != '&' && nc != '!') {
                                p->pos += sp;
                                cyq_val_t *val = nullptr;
                                if ((int)sp > map_indent) {
                                    size_t sub_colon = SIZE_MAX;
                                    if (yp_is_seq_entry(p)) {
                                        val = yp_parse_block_seq(p, (int)sp, depth + 2);
                                    } else if (yp_find_block_map_colon(p, &sub_colon)) {
                                        val = yp_parse_block_map(p, (int)sp, depth + 2, sub_colon);
                                    } else {
                                        val = yp_parse_inline_or_nested(p, (int)sp - 1, false,
                                                                        depth + 2);
                                    }
                                } else if ((int)sp == map_indent && yp_is_seq_entry(p)) {
                                    val = yp_parse_block_seq(p, (int)sp, depth + 1);
                                } else {
                                    val = cyq_val_null(p->arena);
                                }
                                if (AG_UNLIKELY(val == nullptr ||
                                                !yp_map_builder_put(p->arena, &map, stage, &slen,
                                                                    kptr, klen, val))) {
                                    return nullptr;
                                }
                                continue;
                            }
                        }
                    }
                    p->pos--;
                    p->line--;
                    p->line_start = save_ls;
                }
            }
        } else {
            char c = p->src[p->pos];
            if (c == '?' && is_ws_or_eol(p, p->pos + 1)) {
                p->pos++;
                cyq_val_t *kv = yp_parse_inline_or_nested(p, map_indent, false, depth + 1);
                if (kv == nullptr) return nullptr;
                if (kv->type == CYQ_STR || kv->type == CYQ_DATETIME) {
                    kptr = kv->u.s.ptr;
                    klen = kv->u.s.len;
                } else {
                    ag_buf_t kb;
                    ag_buf_init(&kb);
                    cyq_emit_opts_t eo = {.format = CYQ_FMT_JSON, .compact = true};
                    (void)cyq_emit_val(kv, &eo, &kb, nullptr);
                    if (kb.len > 0 && kb.data[kb.len - 1] == '\n') kb.len--;
                    kptr = ag_arena_strndup(p->arena, kb.data != nullptr ? kb.data : "", kb.len);
                    klen = kb.len;
                    ag_buf_destroy(&kb);
                    if (kptr == nullptr) return nullptr;
                }
                yp_skip_blank_and_comments(p);
                cyq_val_t *val = nullptr;
                if (p->pos < p->len && yp_col(p) == map_indent && p->src[p->pos] == ':' &&
                    is_ws_or_eol(p, p->pos + 1)) {
                    p->pos++;
                    val = yp_parse_inline_or_nested(p, map_indent, true, depth + 1);
                } else {
                    val = cyq_val_null(p->arena);
                }
                if (val == nullptr) return nullptr;
                if (!yp_map_builder_put(p->arena, &map, stage, &slen, kptr, klen, val)) {
                    return nullptr;
                }
                continue;
            } else if (c == '"') {
                if (!yp_parse_dquoted(p, &kptr, &klen)) return nullptr;
                key_quoted = true;
                yp_skip_inline_ws(p);
                if (p->pos >= p->len || p->src[p->pos] != ':') {
                    cyq_err_set(p->err, p->line, (size_t)yp_col(p) + 1, "yaml: expected ':' after key");
                    return nullptr;
                }
                p->pos++;
            } else if (c == '\'') {
                if (!yp_parse_squoted(p, &kptr, &klen)) return nullptr;
                key_quoted = true;
                yp_skip_inline_ws(p);
                if (p->pos >= p->len || p->src[p->pos] != ':') {
                    cyq_err_set(p->err, p->line, (size_t)yp_col(p) + 1, "yaml: expected ':' after key");
                    return nullptr;
                }
                p->pos++;
            } else {
                size_t start = p->pos;
                while (p->pos < p->len && p->src[p->pos] != '\n' && p->src[p->pos] != '\r') {
                    if (p->src[p->pos] == ':' && is_ws_or_eol(p, p->pos + 1)) {
                        break;
                    }
                    p->pos++;
                }
                size_t end = p->pos;
                while (end > start && is_ws_inline(p->src[end - 1])) end--;
                kptr = p->src + start;
                klen = end - start;
                if (p->pos >= p->len || p->src[p->pos] != ':') {
                    cyq_err_set(p->err, p->line, (size_t)yp_col(p) + 1, "yaml: expected ':' after key");
                    return nullptr;
                }
                p->pos++; // consume ':'
            }
        }

        cyq_val_t *val = yp_parse_inline_or_nested(p, map_indent, true, depth + 1);
        if (val == nullptr) return nullptr;

        if (!key_quoted && klen == 2 && memcmp(kptr, "<<", 2) == 0 &&
            (val->type == CYQ_MAP || val->type == CYQ_ARRAY)) {
            if (!yp_map_builder_spill(p->arena, &map, stage, slen)) return nullptr;
            if (!yp_merge_into_map(p, map, val, 0)) return nullptr;
        } else {
            if (!yp_map_builder_put(p->arena, &map, stage, &slen, kptr, klen, val)) return nullptr;
        }
    }
    return map != nullptr ? map : cyq_val_map_from_kvs(p->arena, stage, slen);
}

static cyq_val_t *yp_parse_block_node(yaml_p_t *p, int min_indent, int depth) {
    if (depth > CYQ_MAX_DEPTH) {
        cyq_err_set(p->err, p->line, (size_t)yp_col(p) + 1, "yaml: maximum nesting depth exceeded");
        return nullptr;
    }
    yp_skip_blank_and_comments(p);
    if (p->pos >= p->len || yp_at_doc_start(p) || yp_at_doc_end(p)) {
        return cyq_val_null(p->arena);
    }

    int indent = yp_col(p);
    if (indent < min_indent) {
        return cyq_val_null(p->arena);
    }

    // Check if starts with node property (&anchor / !tag) on its own line or before collection
    if (p->src[p->pos] == '&' || p->src[p->pos] == '!') {
        size_t save_pos = p->pos;
        size_t save_line = p->line;
        size_t save_ls = p->line_start;
        yaml_props_t props = {};
        if (!yp_parse_props(p, &props)) return nullptr;
        if (p->pos >= p->len || p->src[p->pos] == '#' || p->src[p->pos] == '\r' ||
            p->src[p->pos] == '\n') {
            yp_skip_comment_to_eol(p);
            yp_consume_eol(p);
            yp_skip_blank_and_comments(p);
            cyq_val_t *v = yp_parse_block_node(p, indent, depth + 1);
            if (v != nullptr && props.anchor != nullptr) {
                if (!yp_anchor_set(p, props.anchor, props.anchor_len, v)) return nullptr;
            }
            return v;
        }
        p->pos = save_pos;
        p->line = save_line;
        p->line_start = save_ls;
    }

    if (yp_is_seq_entry(p)) {
        return yp_parse_block_seq(p, indent, depth + 1);
    }
    size_t colon_pos = SIZE_MAX;
    if (yp_find_block_map_colon(p, &colon_pos)) {
        return yp_parse_block_map(p, indent, depth + 1, colon_pos);
    }
    return yp_parse_inline_or_nested(p, indent - 1, false, depth + 1);
}

static bool yp_parse_docs_internal(ag_arena_t *a, const char *src, size_t len, int64_t target_doc,
                                   cyq_val_list_t *docs, cyq_yaml_doc_cb_t cb, void *ctx,
                                   cyq_err_t *err) {
    yaml_p_t p = {
        .src = src,
        .len = len,
        .pos = 0,
        .line = 1,
        .line_start = 0,
        .arena = a,
        .err = err,
        .anchors = nullptr,
        .anchor_len = 0,
        .anchor_cap = 0,
        .alias_budget = CYQ_YAML_ALIAS_BUDGET,
    };

    if (len >= 3 && (unsigned char)src[0] == 0xEF && (unsigned char)src[1] == 0xBB &&
        (unsigned char)src[2] == 0xBF) {
        p.pos = 3;
        p.line_start = 3;
    }

    bool ok = true;
    int64_t di = 0;
    while (p.pos < p.len) {
        yp_skip_blank_and_comments(&p);
        if (p.pos >= p.len) break;

        // Skip directives (%YAML, %TAG)
        while (p.pos < p.len && p.pos == p.line_start && p.src[p.pos] == '%') {
            yp_skip_to_next_line(&p);
            yp_skip_blank_and_comments(&p);
        }
        if (p.pos >= p.len) break;

        // Skip stray document end markers
        if (yp_at_doc_end(&p)) {
            yp_skip_to_next_line(&p);
            continue;
        }

        // Anchors are per-document in YAML 1.2.
        // Only reset alias_budget when streaming (arena is reset per doc); otherwise enforce
        // a cumulative budget across all documents so chained "---" bombs cannot OOM.
        p.anchor_len = 0;
        if (cb != nullptr) {
            p.alias_budget = CYQ_YAML_ALIAS_BUDGET;
            cyq_arena_reset(a);
        }

        bool explicit_start = false;
        if (yp_at_doc_start(&p)) {
            explicit_start = true;
            p.pos += 3;
            yp_skip_inline_ws(&p);
            // Content can start on the same line as "---" (e.g., "--- foo" or "--- {a: 1}")
            if (p.pos < p.len && p.src[p.pos] != '#' && p.src[p.pos] != '\r' &&
                p.src[p.pos] != '\n') {
                cyq_val_t *v = yp_parse_inline_or_nested(&p, -1, false, 0);
                if (v == nullptr) {
                    ok = false;
                    break;
                }
                if (cb != nullptr) {
                    if (target_doc < 0 || di == target_doc) {
                        if (!cb(v, di, ctx)) { ok = false; break; }
                    }
                } else {
                    if (!cyq_list_push(docs, v)) { ok = false; break; }
                }
                di++;
                if (target_doc >= 0 && di > target_doc) break;
                yp_skip_blank_and_comments(&p);
                if (p.pos < p.len) {
                    if (yp_at_doc_end(&p)) {
                        yp_skip_to_next_line(&p);
                    } else if (!yp_at_doc_start(&p)) {
                        cyq_err_set(err, p.line, (size_t)yp_col(&p) + 1,
                                    "yaml: unexpected content after document");
                        ok = false;
                        break;
                    }
                }
                continue;
            }
            yp_skip_comment_to_eol(&p);
            yp_consume_eol(&p);
        }

        yp_skip_blank_and_comments(&p);
        if (p.pos >= p.len) {
            if (explicit_start) {
                cyq_val_t *nv = cyq_val_null(a);
                if (cb != nullptr) {
                    if (target_doc < 0 || di == target_doc) {
                        if (!cb(nv, di, ctx)) ok = false;
                    }
                } else if (nv == nullptr || !cyq_list_push(docs, nv)) {
                    ok = false;
                }
                di++;
            }
            break;
        }
        if (yp_at_doc_end(&p)) {
            if (explicit_start) {
                cyq_val_t *nv = cyq_val_null(a);
                if (cb != nullptr) {
                    if (target_doc < 0 || di == target_doc) {
                        if (!cb(nv, di, ctx)) { ok = false; break; }
                    }
                } else if (nv == nullptr || !cyq_list_push(docs, nv)) {
                    ok = false;
                    break;
                }
                di++;
                if (target_doc >= 0 && di > target_doc) break;
            }
            yp_skip_to_next_line(&p);
            continue;
        }
        if (yp_at_doc_start(&p)) {
            if (explicit_start) {
                cyq_val_t *nv = cyq_val_null(a);
                if (cb != nullptr) {
                    if (target_doc < 0 || di == target_doc) {
                        if (!cb(nv, di, ctx)) { ok = false; break; }
                    }
                } else if (nv == nullptr || !cyq_list_push(docs, nv)) {
                    ok = false;
                    break;
                }
                di++;
                if (target_doc >= 0 && di > target_doc) break;
            }
            continue;
        }

        cyq_val_t *doc = yp_parse_block_node(&p, 0, 0);
        if (doc == nullptr) {
            ok = false;
            break;
        }
        if (cb != nullptr) {
            if (target_doc < 0 || di == target_doc) {
                if (!cb(doc, di, ctx)) { ok = false; break; }
            }
        } else {
            if (!cyq_list_push(docs, doc)) { ok = false; break; }
        }
        di++;
        if (target_doc >= 0 && di > target_doc) break;

        yp_skip_blank_and_comments(&p);
        if (p.pos < p.len) {
            if (yp_at_doc_end(&p)) {
                yp_skip_to_next_line(&p);
            } else if (!yp_at_doc_start(&p)) {
                cyq_err_set(err, p.line, (size_t)yp_col(&p) + 1,
                            "yaml: unexpected content after document");
                ok = false;
                break;
            }
        }
    }

    free(p.anchors);

    // Empty YAML document -> single null doc (matches yq)
    if (ok && di == 0 && (target_doc <= 0)) {
        if (cb != nullptr) {
            cyq_arena_reset(a);
            if (!cb(cyq_val_null(a), 0, ctx)) return false;
        } else {
            cyq_val_t *nv = cyq_val_null(a);
            if (nv == nullptr || !cyq_list_push(docs, nv)) return false;
        }
    }
    return ok;
}

bool cyq_parse_yaml(ag_arena_t *a, const char *src, size_t len, cyq_val_list_t *docs,
                    cyq_err_t *err) {
    return yp_parse_docs_internal(a, src, len, -1, docs, nullptr, nullptr, err);
}

bool cyq_parse_yaml_stream(ag_arena_t *a, const char *src, size_t len, int64_t target_doc,
                           cyq_yaml_doc_cb_t cb, void *ctx, cyq_err_t *err) {
    return yp_parse_docs_internal(a, src, len, target_doc, nullptr, cb, ctx, err);
}
