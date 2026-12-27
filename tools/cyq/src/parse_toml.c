#include "cyq.h"
#include "cyq_simd.h"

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
} toml_p_t;

typedef struct {
    const char *ptr;
    size_t len;
} toml_key_seg_t;

static inline size_t tp_col(const toml_p_t *p) {
    return (p->pos - p->line_start) + 1;
}

static inline bool is_ws(char c) {
    return c == ' ' || c == '\t';
}

static inline bool is_bare_key_ch(char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') ||
           c == '_' || c == '-';
}

static inline bool is_digit(char c) {
    return c >= '0' && c <= '9';
}

static int hex_digit(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

static void tp_skip_ws(toml_p_t *p) {
    while (p->pos < p->len && is_ws(p->src[p->pos])) {
        p->pos++;
    }
}

static bool tp_skip_comment(toml_p_t *p) {
    if (p->pos < p->len && p->src[p->pos] == '#') {
        p->pos++;
        while (p->pos < p->len && p->src[p->pos] != '\n') {
            unsigned char c = (unsigned char)p->src[p->pos];
            if (c == '\r') {
                if (p->pos + 1 < p->len && p->src[p->pos + 1] == '\n') {
                    p->pos++;
                    break;
                }
                cyq_err_set(p->err, p->line, tp_col(p), "toml: bare CR in comment");
                return false;
            }
            if ((c < 0x20 && c != '\t') || c == 0x7F) {
                cyq_err_set(p->err, p->line, tp_col(p), "toml: control character in comment");
                return false;
            }
            p->pos++;
        }
    }
    return true;
}

static bool tp_skip_ws_nl_comments(toml_p_t *p) {
    while (p->pos < p->len) {
        char c = p->src[p->pos];
        if (c == ' ' || c == '\t') {
            p->pos++;
        } else if (c == '\r') {
            if (p->pos + 1 < p->len && p->src[p->pos + 1] == '\n') {
                p->pos += 2;
                p->line++;
                p->line_start = p->pos;
            } else {
                cyq_err_set(p->err, p->line, tp_col(p), "toml: bare CR");
                return false;
            }
        } else if (c == '\n') {
            p->pos++;
            p->line++;
            p->line_start = p->pos;
        } else if (c == '#') {
            if (!tp_skip_comment(p)) return false;
        } else {
            break;
        }
    }
    return true;
}

static inline bool tp_expect_eol_or_eof(toml_p_t *p) {
    if (AG_LIKELY(p->pos < p->len && p->src[p->pos] == '\n')) {
        p->pos++;
        p->line++;
        p->line_start = p->pos;
        return true;
    }
    tp_skip_ws(p);
    if (!tp_skip_comment(p)) return false;
    if (p->pos >= p->len) return true;
    if (p->src[p->pos] == '\r') {
        p->pos++;
        if (p->pos < p->len && p->src[p->pos] == '\n') {
            p->pos++;
            p->line++;
            p->line_start = p->pos;
            return true;
        }
        cyq_err_set(p->err, p->line, tp_col(p), "toml: bare CR");
        return false;
    }
    if (p->src[p->pos] == '\n') {
        p->pos++;
        p->line++;
        p->line_start = p->pos;
        return true;
    }
    cyq_err_set(p->err, p->line, tp_col(p), "toml: unexpected trailing character '%c'",
                p->src[p->pos]);
    return false;
}

static bool tp_parse_hex_n(toml_p_t *p, int n, uint32_t *out) {
    if (p->pos + (size_t)n > p->len) {
        cyq_err_set(p->err, p->line, tp_col(p), "toml: truncated unicode escape");
        return false;
    }
    uint32_t v = 0;
    for (int i = 0; i < n; ++i) {
        int d = hex_digit(p->src[p->pos + (size_t)i]);
        if (d < 0) {
            cyq_err_set(p->err, p->line, tp_col(p), "toml: invalid hex digit in unicode escape");
            return false;
        }
        v = (v << 4) | (uint32_t)d;
    }
    if (v > 0x10FFFFu || (v >= 0xD800u && v <= 0xDFFFu)) {
        cyq_err_set(p->err, p->line, tp_col(p), "toml: invalid unicode scalar value U+%X", v);
        return false;
    }
    p->pos += (size_t)n;
    *out = v;
    return true;
}

static bool tp_parse_basic_escape(toml_p_t *p, ag_buf_t *buf, bool multiline) {
    if (p->pos >= p->len) {
        cyq_err_set(p->err, p->line, tp_col(p), "toml: unterminated escape");
        return false;
    }
    char esc = p->src[p->pos++];
    switch (esc) {
    case 'b': return ag_buf_append_ch(buf, '\b');
    case 't': return ag_buf_append_ch(buf, '\t');
    case 'n': return ag_buf_append_ch(buf, '\n');
    case 'f': return ag_buf_append_ch(buf, '\f');
    case 'r': return ag_buf_append_ch(buf, '\r');
    case '"': return ag_buf_append_ch(buf, '"');
    case '\\': return ag_buf_append_ch(buf, '\\');
    case 'u': {
        uint32_t cp = 0;
        if (!tp_parse_hex_n(p, 4, &cp)) return false;
        char u8[4];
        size_t ulen = cyq_encode_utf8(cp, u8);
        return ag_buf_append(buf, u8, ulen);
    }
    case 'U': {
        uint32_t cp = 0;
        if (!tp_parse_hex_n(p, 8, &cp)) return false;
        char u8[4];
        size_t ulen = cyq_encode_utf8(cp, u8);
        return ag_buf_append(buf, u8, ulen);
    }
    case ' ':
    case '\t':
    case '\r':
    case '\n':
        if (multiline) {
            // Line-ending backslash: trim all spaces, tabs, CR, LF
            p->pos--;
            bool saw_nl = false;
            while (p->pos < p->len) {
                char c = p->src[p->pos];
                if (c == ' ' || c == '\t' || c == '\r') {
                    p->pos++;
                } else if (c == '\n') {
                    saw_nl = true;
                    p->pos++;
                    p->line++;
                    p->line_start = p->pos;
                } else {
                    break;
                }
            }
            if (!saw_nl) {
                cyq_err_set(p->err, p->line, tp_col(p), "toml: invalid line-ending backslash");
                return false;
            }
            return true;
        }
        cyq_err_set(p->err, p->line, tp_col(p), "toml: invalid escape '\\%c'", esc);
        return false;
    default:
        cyq_err_set(p->err, p->line, tp_col(p), "toml: invalid escape '\\%c'", esc);
        return false;
    }
}

static bool tp_parse_basic_str(toml_p_t *p, bool allow_ml, const char **out_ptr, size_t *out_len) {
    bool ml = false;
    if (AG_UNLIKELY(allow_ml && p->pos + 3 <= p->len && p->src[p->pos + 1] == '"' &&
                    p->src[p->pos + 2] == '"')) {
        ml = true;
        p->pos += 3;
        if (p->pos < p->len && p->src[p->pos] == '\r' && p->pos + 1 < p->len &&
            p->src[p->pos + 1] == '\n') {
            p->pos += 2;
            p->line++;
            p->line_start = p->pos;
        } else if (p->pos < p->len && p->src[p->pos] == '\n') {
            p->pos++;
            p->line++;
            p->line_start = p->pos;
        }
    } else {
        p->pos++; // skip '"'
        // Fast path: SIMD scan for single-line basic string with no escapes (zero-copy slice)
        size_t fstart = p->pos;
        while (p->pos < p->len) {
            p->pos += cyq_simd_find_json_escape(p->src + p->pos, p->len - p->pos);
            if (p->pos >= p->len) break;
            unsigned char fc = (unsigned char)p->src[p->pos];
            if (fc == '"') {
                size_t flen = p->pos - fstart;
                p->pos++;
                *out_ptr = p->src + fstart;
                *out_len = flen;
                return true;
            }
            if (fc == '\t') {
                p->pos++;
                continue;
            }
            break;
        }
        p->pos = fstart;
    }

    ag_buf_t buf;
    ag_buf_init(&buf);

    while (p->pos < p->len) {
        unsigned char c = (unsigned char)p->src[p->pos];
        if (ml) {
            if (c == '"' && p->pos + 3 <= p->len && p->src[p->pos + 1] == '"' &&
                p->src[p->pos + 2] == '"') {
                // Count total consecutive quotes (up to 5: 3 closing + up to 2 content quotes)
                size_t qcount = 0;
                while (p->pos + qcount < p->len && p->src[p->pos + qcount] == '"') {
                    qcount++;
                }
                if (qcount > 5) {
                    ag_buf_destroy(&buf);
                    cyq_err_set(p->err, p->line, tp_col(p), "toml: too many consecutive quotes");
                    return false;
                }
                for (size_t i = 0; i < qcount - 3; ++i) {
                    if (!ag_buf_append_ch(&buf, '"')) {
                        ag_buf_destroy(&buf);
                        return false;
                    }
                }
                p->pos += qcount;
                char *copy =
                    ag_arena_strndup(p->arena, buf.data != nullptr ? buf.data : "", buf.len);
                size_t blen = buf.len;
                ag_buf_destroy(&buf);
                if (copy == nullptr) return false;
                *out_ptr = copy;
                *out_len = blen;
                return true;
            }
            if (c == '\\') {
                p->pos++;
                if (!tp_parse_basic_escape(p, &buf, true)) {
                    ag_buf_destroy(&buf);
                    return false;
                }
                continue;
            }
            if (c == '\n') {
                p->pos++;
                p->line++;
                p->line_start = p->pos;
                if (!ag_buf_append_ch(&buf, '\n')) {
                    ag_buf_destroy(&buf);
                    return false;
                }
                continue;
            }
            if (c == '\r' && p->pos + 1 < p->len && p->src[p->pos + 1] == '\n') {
                p->pos += 2;
                p->line++;
                p->line_start = p->pos;
                if (!ag_buf_append_ch(&buf, '\n')) {
                    ag_buf_destroy(&buf);
                    return false;
                }
                continue;
            }
            if ((c < 0x20 && c != '\t') || c == 0x7F) {
                ag_buf_destroy(&buf);
                cyq_err_set(p->err, p->line, tp_col(p), "toml: control character in string");
                return false;
            }
            p->pos++;
            if (!ag_buf_append_ch(&buf, (char)c)) {
                ag_buf_destroy(&buf);
                return false;
            }
        } else {
            if (c == '"') {
                p->pos++;
                char *copy =
                    ag_arena_strndup(p->arena, buf.data != nullptr ? buf.data : "", buf.len);
                size_t blen = buf.len;
                ag_buf_destroy(&buf);
                if (copy == nullptr) return false;
                *out_ptr = copy;
                *out_len = blen;
                return true;
            }
            if (c == '\\') {
                p->pos++;
                if (!tp_parse_basic_escape(p, &buf, false)) {
                    ag_buf_destroy(&buf);
                    return false;
                }
                continue;
            }
            if (c == '\n' || c == '\r' || (c < 0x20 && c != '\t') || c == 0x7F) {
                ag_buf_destroy(&buf);
                cyq_err_set(p->err, p->line, tp_col(p), "toml: invalid character in basic string");
                return false;
            }
            p->pos++;
            if (!ag_buf_append_ch(&buf, (char)c)) {
                ag_buf_destroy(&buf);
                return false;
            }
        }
    }

    ag_buf_destroy(&buf);
    cyq_err_set(p->err, p->line, tp_col(p), "toml: unterminated basic string");
    return false;
}

static bool tp_parse_literal_str(toml_p_t *p, bool allow_ml, const char **out_ptr,
                                 size_t *out_len) {
    bool ml = false;
    if (allow_ml && p->pos + 3 <= p->len && p->src[p->pos] == '\'' &&
        p->src[p->pos + 1] == '\'' && p->src[p->pos + 2] == '\'') {
        ml = true;
        p->pos += 3;
        if (p->pos < p->len && p->src[p->pos] == '\r' && p->pos + 1 < p->len &&
            p->src[p->pos + 1] == '\n') {
            p->pos += 2;
            p->line++;
            p->line_start = p->pos;
        } else if (p->pos < p->len && p->src[p->pos] == '\n') {
            p->pos++;
            p->line++;
            p->line_start = p->pos;
        }
    } else {
        p->pos++; // skip '\''
    }

    if (!ml) {
        size_t start = p->pos;
        while (p->pos < p->len) {
            p->pos += cyq_simd_find_toml_lit_stop(p->src + p->pos, p->len - p->pos);
            if (p->pos >= p->len) break;
            unsigned char c = (unsigned char)p->src[p->pos];
            if (c == '\'') {
                size_t slen = p->pos - start;
                p->pos++;
                *out_ptr = p->src + start;
                *out_len = slen;
                return true;
            }
            if (c == '\t') {
                p->pos++;
                continue;
            }
            cyq_err_set(p->err, p->line, tp_col(p), "toml: invalid char in literal string");
            return false;
        }
        cyq_err_set(p->err, p->line, tp_col(p), "toml: unterminated literal string");
        return false;
    }

    ag_buf_t buf;
    ag_buf_init(&buf);
    while (p->pos < p->len) {
        unsigned char c = (unsigned char)p->src[p->pos];
        if (c == '\'' && p->pos + 3 <= p->len && p->src[p->pos + 1] == '\'' &&
            p->src[p->pos + 2] == '\'') {
            size_t qcount = 0;
            while (p->pos + qcount < p->len && p->src[p->pos + qcount] == '\'') {
                qcount++;
            }
            if (qcount > 5) {
                ag_buf_destroy(&buf);
                cyq_err_set(p->err, p->line, tp_col(p), "toml: too many consecutive single quotes");
                return false;
            }
            for (size_t i = 0; i < qcount - 3; ++i) {
                if (!ag_buf_append_ch(&buf, '\'')) {
                    ag_buf_destroy(&buf);
                    return false;
                }
            }
            p->pos += qcount;
            char *copy = ag_arena_strndup(p->arena, buf.data != nullptr ? buf.data : "", buf.len);
            size_t blen = buf.len;
            ag_buf_destroy(&buf);
            if (copy == nullptr) return false;
            *out_ptr = copy;
            *out_len = blen;
            return true;
        }
        if (c == '\r' && p->pos + 1 < p->len && p->src[p->pos + 1] == '\n') {
            p->pos += 2;
            p->line++;
            p->line_start = p->pos;
            if (!ag_buf_append_ch(&buf, '\n')) {
                ag_buf_destroy(&buf);
                return false;
            }
            continue;
        }
        if (c == '\n') {
            p->pos++;
            p->line++;
            p->line_start = p->pos;
            if (!ag_buf_append_ch(&buf, '\n')) {
                ag_buf_destroy(&buf);
                return false;
            }
            continue;
        }
        if ((c < 0x20 && c != '\t') || c == 0x7F) {
            ag_buf_destroy(&buf);
            cyq_err_set(p->err, p->line, tp_col(p), "toml: control char in multiline literal string");
            return false;
        }
        p->pos++;
        if (!ag_buf_append_ch(&buf, (char)c)) {
            ag_buf_destroy(&buf);
            return false;
        }
    }
    ag_buf_destroy(&buf);
    cyq_err_set(p->err, p->line, tp_col(p), "toml: unterminated multiline literal string");
    return false;
}

static bool tp_parse_key_segment(toml_p_t *p, toml_key_seg_t *out) {
    tp_skip_ws(p);
    if (p->pos >= p->len) {
        cyq_err_set(p->err, p->line, tp_col(p), "toml: expected key");
        return false;
    }
    char c = p->src[p->pos];
    if (c == '"') {
        return tp_parse_basic_str(p, false, &out->ptr, &out->len);
    }
    if (c == '\'') {
        return tp_parse_literal_str(p, false, &out->ptr, &out->len);
    }
    if (is_bare_key_ch(c)) {
        size_t start = p->pos;
        p->pos += cyq_simd_scan_toml_bare_key(p->src + p->pos, p->len - p->pos);
        out->ptr = p->src + start;
        out->len = p->pos - start;
        return true;
    }
    cyq_err_set(p->err, p->line, tp_col(p), "toml: invalid key character '%c'", c);
    return false;
}

static bool tp_parse_key_path(toml_p_t *p, toml_key_seg_t *segs, size_t max_segs, size_t *out_n) {
    size_t n = 0;
    for (;;) {
        if (n >= max_segs) {
            cyq_err_set(p->err, p->line, tp_col(p), "toml: dotted key path too deep");
            return false;
        }
        if (!tp_parse_key_segment(p, &segs[n++])) {
            return false;
        }
        tp_skip_ws(p);
        if (p->pos < p->len && p->src[p->pos] == '.') {
            p->pos++;
            continue;
        }
        break;
    }
    *out_n = n;
    return true;
}

static bool parse_2d(const char *s, int *out) {
    if (!is_digit(s[0]) || !is_digit(s[1])) return false;
    *out = (s[0] - '0') * 10 + (s[1] - '0');
    return true;
}

static bool validate_time_part(const char *s, size_t len, size_t *out_end) {
    if (len < 8 || s[2] != ':' || s[5] != ':') return false;
    int hh = 0, mm = 0, ss = 0;
    if (!parse_2d(s, &hh) || !parse_2d(s + 3, &mm) || !parse_2d(s + 6, &ss)) return false;
    if (hh > 23 || mm > 59 || ss > 60) return false;
    size_t i = 8;
    if (i < len && s[i] == '.') {
        i++;
        size_t fstart = i;
        while (i < len && is_digit(s[i])) i++;
        if (i == fstart) return false;
    }
    *out_end = i;
    return true;
}

static bool validate_date_part(const char *s, size_t len) {
    if (len < 10 || s[4] != '-' || s[7] != '-') return false;
    if (!is_digit(s[0]) || !is_digit(s[1]) || !is_digit(s[2]) || !is_digit(s[3])) return false;
    int year = (s[0] - '0') * 1000 + (s[1] - '0') * 100 + (s[2] - '0') * 10 + (s[3] - '0');
    int mon = 0, day = 0;
    if (!parse_2d(s + 5, &mon) || !parse_2d(s + 8, &day)) return false;
    if (mon < 1 || mon > 12 || day < 1) return false;
    static const int mdays[13] = {0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    int maxd = mdays[mon];
    if (mon == 2 && ((year % 4 == 0 && year % 100 != 0) || (year % 400 == 0))) {
        maxd = 29;
    }
    return day <= maxd;
}

static bool validate_datetime_str(const char *s, size_t len) {
    // Local time: HH:MM:SS(.frac)?
    if (len >= 8 && is_digit(s[0]) && is_digit(s[1]) && s[2] == ':') {
        size_t tend = 0;
        return validate_time_part(s, len, &tend) && tend == len;
    }
    // Date or DateTime: YYYY-MM-DD([Tt ]HH:MM:SS(.frac)?(Z|z|[+-]HH:MM)?)?
    if (!validate_date_part(s, len)) return false;
    if (len == 10) return true;
    char sep = s[10];
    if (sep != 'T' && sep != 't' && sep != ' ') return false;
    size_t tend = 0;
    if (!validate_time_part(s + 11, len - 11, &tend)) return false;
    size_t pos = 11 + tend;
    if (pos == len) return true;
    if (s[pos] == 'Z' || s[pos] == 'z') {
        return pos + 1 == len;
    }
    if ((s[pos] == '+' || s[pos] == '-') && pos + 6 == len && s[pos + 3] == ':') {
        int oh = 0, om = 0;
        if (!parse_2d(s + pos + 1, &oh) || !parse_2d(s + pos + 4, &om)) return false;
        return oh <= 23 && om <= 59;
    }
    return false;
}

static bool looks_like_datetime(const char *s, size_t len) {
    if (len >= 8 && is_digit(s[0]) && is_digit(s[1]) && s[2] == ':') return true;
    if (len >= 10 && is_digit(s[0]) && is_digit(s[1]) && is_digit(s[2]) && is_digit(s[3]) &&
        s[4] == '-' && is_digit(s[5]) && is_digit(s[6]) && s[7] == '-') {
        return true;
    }
    return false;
}

static inline bool is_toml_delim_ch(char c) {
    return c == '\n' || c == ' ' || c == '\r' || c == '\t' || c == '#' || c == ',' || c == ']' ||
           c == '}';
}

static cyq_val_t *tp_parse_scalar(toml_p_t *p) {
    size_t start = p->pos;
    if (AG_UNLIKELY(start >= p->len)) {
        cyq_err_set(p->err, p->line, tp_col(p), "toml: expected value");
        return nullptr;
    }
    const char *s = p->src + start;
    char c0 = s[0];

    // Fast path 1: booleans (zero SIMD LUT overhead)
    if (c0 == 't' && start + 4 <= p->len && memcmp(s, "true", 4) == 0 &&
        (start + 4 == p->len || is_toml_delim_ch(s[4]))) {
        p->pos = start + 4;
        return cyq_val_bool(p->arena, true);
    }
    if (c0 == 'f' && start + 5 <= p->len && memcmp(s, "false", 5) == 0 &&
        (start + 5 == p->len || is_toml_delim_ch(s[5]))) {
        p->pos = start + 5;
        return cyq_val_bool(p->arena, false);
    }

    // Fast path 2: positive decimal integers & simple floats (single pass, zero SIMD LUT)
    if (AG_LIKELY(c0 >= '1' && c0 <= '9')) {
        size_t q = start + 1;
        uint64_t mant = (uint64_t)(c0 - '0');
        bool overflow = false;
        while (q < p->len) {
            unsigned char d = (unsigned char)(p->src[q] - '0');
            if (d <= 9) {
                if (!overflow) {
                    if (mant <= ((uint64_t)INT64_MAX - d) / 10ULL) {
                        mant = mant * 10ULL + d;
                    } else {
                        overflow = true;
                    }
                }
                q++;
            } else {
                break;
            }
        }
        if (q == p->len || is_toml_delim_ch(p->src[q])) {
            if (!overflow) {
                p->pos = q;
                return cyq_val_int(p->arena, (int64_t)mant);
            }
        } else if (p->src[q] == '.' && q + 1 < p->len && is_digit(p->src[q + 1])) {
            q++;
            int frac_exp = 0;
            bool mant_ovf = overflow || (mant > 9007199254740991ULL);
            while (q < p->len) {
                unsigned char d = (unsigned char)(p->src[q] - '0');
                if (d <= 9) {
                    if (!mant_ovf) {
                        if (mant <= (9007199254740991ULL - d) / 10ULL) {
                            mant = mant * 10ULL + d;
                            frac_exp--;
                        } else {
                            mant_ovf = true;
                        }
                    }
                    q++;
                } else {
                    break;
                }
            }
            if ((q == p->len || is_toml_delim_ch(p->src[q])) && !mant_ovf) {
                double dv = 0.0;
                if (cyq_clinger_double(mant, frac_exp, false, &dv)) {
                    p->pos = q;
                    return cyq_val_float(p->arena, dv);
                }
            }
        }
        // Any underscore, exponent, datetime ('-' or ':'), or error falls through to full validator
    }

    p->pos += cyq_simd_find_toml_val_delim(p->src + p->pos, p->len - p->pos);
    size_t slen = p->pos - start;
    if (slen == 0) {
        cyq_err_set(p->err, p->line, tp_col(p), "toml: expected value");
        return nullptr;
    }

    // Special floats
    if (c0 == 'i' && slen == 3 && memcmp(s, "inf", 3) == 0) return cyq_val_float(p->arena, INFINITY);
    if (c0 == 'n' && slen == 3 && memcmp(s, "nan", 3) == 0) return cyq_val_float(p->arena, NAN);

    // Handle space-separated datetime: "YYYY-MM-DD HH:MM:SS..."
    if (AG_UNLIKELY(slen >= 8 && looks_like_datetime(s, slen))) {
        if (slen == 10 && p->pos < p->len && p->src[p->pos] == ' ') {
            size_t save = p->pos;
            p->pos++;
            if (p->pos + 8 <= p->len && is_digit(p->src[p->pos]) && is_digit(p->src[p->pos + 1]) &&
                p->src[p->pos + 2] == ':') {
                p->pos += cyq_simd_find_toml_val_delim(p->src + p->pos, p->len - p->pos);
                slen = p->pos - start;
                if (!validate_datetime_str(s, slen)) {
                    cyq_err_set(p->err, p->line, tp_col(p), "toml: invalid datetime '%.*s'",
                                (int)slen, s);
                    return nullptr;
                }
                return cyq_val_datetime_owned(p->arena, s, slen);
            }
            p->pos = save;
        }
        if (!validate_datetime_str(s, slen)) {
            cyq_err_set(p->err, p->line, tp_col(p), "toml: invalid datetime '%.*s'", (int)slen, s);
            return nullptr;
        }
        return cyq_val_datetime_owned(p->arena, s, slen);
    }

    // Signed special floats
    if (slen == 4 && (c0 == '+' || c0 == '-')) {
        if (memcmp(s + 1, "inf", 3) == 0) {
            return cyq_val_float(p->arena, c0 == '-' ? -INFINITY : INFINITY);
        }
        if (memcmp(s + 1, "nan", 3) == 0) {
            return cyq_val_float(p->arena, NAN);
        }
    }

    // Base-prefixed integers (0x, 0o, 0b)
    if (slen >= 3 && c0 == '0' && (s[1] == 'x' || s[1] == 'o' || s[1] == 'b')) {
        uint64_t base = s[1] == 'x' ? 16ULL : (s[1] == 'o' ? 8ULL : 2ULL);
        uint64_t acc = 0;
        bool prev_us = true;
        for (size_t i = 2; i < slen; ++i) {
            char ch = s[i];
            if (ch == '_') {
                if (prev_us || i + 1 == slen) {
                    cyq_err_set(p->err, p->line, tp_col(p), "toml: invalid underscore in integer");
                    return nullptr;
                }
                prev_us = true;
                continue;
            }
            int d = hex_digit(ch);
            if (d < 0 || (uint64_t)d >= base) {
                cyq_err_set(p->err, p->line, tp_col(p), "toml: invalid digit in base-%llu integer",
                            (unsigned long long)base);
                return nullptr;
            }
            prev_us = false;
            if (acc > ((uint64_t)INT64_MAX - (uint64_t)d) / base) {
                cyq_err_set(p->err, p->line, tp_col(p), "toml: integer overflow");
                return nullptr;
            }
            acc = acc * base + (uint64_t)d;
        }
        return cyq_val_int(p->arena, (int64_t)acc);
    }

    // Decimal integer or float (inline int64 + Clinger double fast path, strtod fallback)
    bool is_float = false;
    bool neg = false;
    size_t i = 0;
    if (c0 == '+' || c0 == '-') {
        neg = (c0 == '-');
        i++;
    }
    if (i >= slen || !is_digit(s[i])) {
        cyq_err_set(p->err, p->line, tp_col(p), "toml: invalid value '%.*s'", (int)slen, s);
        return nullptr;
    }
    // Disallow leading zeros in decimal numbers (except 0, 0.x, 0e...)
    if (s[i] == '0' && i + 1 < slen && (is_digit(s[i + 1]) || s[i + 1] == '_')) {
        cyq_err_set(p->err, p->line, tp_col(p), "toml: leading zero in number");
        return nullptr;
    }

    uint64_t mant = 0;
    uint64_t int_limit = neg ? ((uint64_t)INT64_MAX + 1ULL) : (uint64_t)INT64_MAX;
    bool int_overflow = false;
    bool mant_overflow = false;
    int frac_exp = 0;
    int explicit_exp = 0;
    bool exp_neg = false;
    bool prev_digit = false;
    bool seen_dot = false;
    bool seen_exp = false;
    for (; i < slen; ++i) {
        char ch = s[i];
        if (ch == '_') {
            if (!prev_digit || i + 1 >= slen || !is_digit(s[i + 1])) {
                cyq_err_set(p->err, p->line, tp_col(p), "toml: invalid underscore in number");
                return nullptr;
            }
            prev_digit = false;
            continue;
        }
        if (ch == '.') {
            if (seen_dot || seen_exp || !prev_digit || i + 1 >= slen || !is_digit(s[i + 1])) {
                cyq_err_set(p->err, p->line, tp_col(p), "toml: invalid decimal point in float");
                return nullptr;
            }
            seen_dot = true;
            is_float = true;
            prev_digit = false;
            continue;
        }
        if (ch == 'e' || ch == 'E') {
            if (seen_exp || !prev_digit) {
                cyq_err_set(p->err, p->line, tp_col(p), "toml: invalid exponent in float");
                return nullptr;
            }
            seen_exp = true;
            is_float = true;
            prev_digit = false;
            if (i + 1 < slen && (s[i + 1] == '+' || s[i + 1] == '-')) {
                exp_neg = (s[i + 1] == '-');
                i++;
            }
            if (i + 1 >= slen || !is_digit(s[i + 1])) {
                cyq_err_set(p->err, p->line, tp_col(p), "toml: missing exponent digits");
                return nullptr;
            }
            continue;
        }
        if (is_digit(ch)) {
            uint64_t d = (uint64_t)(ch - '0');
            prev_digit = true;
            if (!is_float) {
                if (!int_overflow) {
                    if (mant > (int_limit - d) / 10ULL) {
                        int_overflow = true;
                        mant_overflow = true;
                    } else {
                        mant = mant * 10ULL + d;
                    }
                }
            } else if (!seen_exp) {
                if (!mant_overflow) {
                    if (mant <= (9007199254740991ULL - d) / 10ULL && frac_exp > -10000) {
                        mant = mant * 10ULL + d;
                        frac_exp--;
                    } else {
                        mant_overflow = true;
                    }
                }
            } else {
                if (explicit_exp < 10000) {
                    explicit_exp = explicit_exp * 10 + (int)d;
                } else {
                    mant_overflow = true;
                }
            }
            continue;
        }
        cyq_err_set(p->err, p->line, tp_col(p), "toml: invalid character '%c' in number", ch);
        return nullptr;
    }

    if (!is_float) {
        if (int_overflow) {
            cyq_err_set(p->err, p->line, tp_col(p), "toml: integer out of range");
            return nullptr;
        }
        int64_t iv = neg ? (mant == (uint64_t)INT64_MAX + 1ULL ? INT64_MIN : -(int64_t)mant)
                         : (int64_t)mant;
        return cyq_val_int(p->arena, iv);
    }

    if (!mant_overflow) {
        int total_exp = frac_exp + (exp_neg ? -explicit_exp : explicit_exp);
        double dv = 0.0;
        if (cyq_clinger_double(mant, total_exp, neg, &dv)) {
            return cyq_val_float(p->arena, dv);
        }
    }

    // Slow path fallback for >15-digit or extreme-exponent floats: strip underscores and call strtod
    char clean[128];
    size_t clen = 0;
    for (size_t k = 0; k < slen; ++k) {
        if (s[k] == '_') continue;
        if (clen + 1 >= sizeof(clean)) {
            cyq_err_set(p->err, p->line, tp_col(p), "toml: number too long");
            return nullptr;
        }
        clean[clen++] = s[k];
    }
    clean[clen] = '\0';
    errno = 0;
    char *endp = nullptr;
    double dv = strtod(clean, &endp);
    if (endp != clean + clen) {
        cyq_err_set(p->err, p->line, tp_col(p), "toml: invalid float '%.*s'", (int)slen, s);
        return nullptr;
    }
    return cyq_val_float(p->arena, dv);
}

static cyq_val_t *tp_parse_value(toml_p_t *p, int depth);

static cyq_val_t *tp_parse_array(toml_p_t *p, int depth) {
    p->pos++; // skip '['
    cyq_val_t *arr = cyq_val_array(p->arena);
    if (arr == nullptr) return nullptr;

    for (;;) {
        if (!tp_skip_ws_nl_comments(p)) return nullptr;
        if (p->pos >= p->len) {
            cyq_err_set(p->err, p->line, tp_col(p), "toml: unterminated array");
            return nullptr;
        }
        if (p->src[p->pos] == ']') {
            p->pos++;
            return arr;
        }
        cyq_val_t *item = tp_parse_value(p, depth + 1);
        if (item == nullptr) return nullptr;
        if (!cyq_arr_push(p->arena, arr, item)) return nullptr;
        if (!tp_skip_ws_nl_comments(p)) return nullptr;
        if (p->pos >= p->len) {
            cyq_err_set(p->err, p->line, tp_col(p), "toml: unterminated array");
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
        cyq_err_set(p->err, p->line, tp_col(p), "toml: expected ',' or ']' in array");
        return nullptr;
    }
}

static bool tp_assign_dotted(toml_p_t *p, cyq_val_t *table, const toml_key_seg_t *segs, size_t n,
                             cyq_val_t *val) {
    cyq_val_t *cur = table;
    for (size_t i = 0; i + 1 < n; ++i) {
        cyq_val_t *next = cyq_map_get(cur, segs[i].ptr, segs[i].len);
        if (next == nullptr) {
            next = cyq_val_map(p->arena);
            if (next == nullptr) return false;
            next->flags |= CYQ_FLAG_TOML_DOTTED;
            if (!cyq_map_set_owned(p->arena, cur, segs[i].ptr, segs[i].len, next)) return false;
        } else if (next->type != CYQ_MAP ||
                   (next->flags & (CYQ_FLAG_TOML_INLINE | CYQ_FLAG_TOML_EXPLICIT)) != 0) {
            cyq_err_set(p->err, p->line, tp_col(p), "toml: cannot extend non-table key '%.*s'",
                        (int)segs[i].len, segs[i].ptr);
            return false;
        }
        cur = next;
    }
    const toml_key_seg_t *last = &segs[n - 1];
    bool dup = false;
    if (!cyq_map_insert_unique_owned(p->arena, cur, last->ptr, last->len, val, &dup)) {
        if (dup) {
            cyq_err_set(p->err, p->line, tp_col(p), "toml: duplicate key '%.*s'", (int)last->len,
                        last->ptr);
        }
        return false;
    }
    return true;
}

static cyq_val_t *tp_parse_inline_table(toml_p_t *p, int depth) {
    p->pos++; // skip '{'
    cyq_val_t *map = cyq_val_map(p->arena);
    if (map == nullptr) return nullptr;
    map->flags |= CYQ_FLAG_TOML_INLINE | CYQ_FLAG_TOML_EXPLICIT;

    tp_skip_ws(p);
    if (p->pos < p->len && p->src[p->pos] == '}') {
        p->pos++;
        return map;
    }
    for (;;) {
        toml_key_seg_t segs[64];
        size_t nsegs = 0;
        if (!tp_parse_key_path(p, segs, 64, &nsegs)) return nullptr;
        tp_skip_ws(p);
        if (p->pos >= p->len || p->src[p->pos] != '=') {
            cyq_err_set(p->err, p->line, tp_col(p), "toml: expected '=' in inline table");
            return nullptr;
        }
        p->pos++;
        tp_skip_ws(p);
        cyq_val_t *val = tp_parse_value(p, depth + 1);
        if (val == nullptr) return nullptr;
        if (!tp_assign_dotted(p, map, segs, nsegs, val)) return nullptr;
        tp_skip_ws(p);
        if (p->pos >= p->len) {
            cyq_err_set(p->err, p->line, tp_col(p), "toml: unterminated inline table");
            return nullptr;
        }
        if (p->src[p->pos] == '}') {
            p->pos++;
            return map;
        }
        if (p->src[p->pos] != ',') {
            cyq_err_set(p->err, p->line, tp_col(p), "toml: expected ',' or '}' in inline table");
            return nullptr;
        }
        p->pos++;
        tp_skip_ws(p);
        if (p->pos < p->len && p->src[p->pos] == '}') {
            cyq_err_set(p->err, p->line, tp_col(p), "toml: trailing comma in inline table");
            return nullptr;
        }
    }
}

static cyq_val_t *tp_parse_value(toml_p_t *p, int depth) {
    if (depth > CYQ_MAX_DEPTH) {
        cyq_err_set(p->err, p->line, tp_col(p), "toml: maximum nesting depth exceeded");
        return nullptr;
    }
    tp_skip_ws(p);
    if (p->pos >= p->len) {
        cyq_err_set(p->err, p->line, tp_col(p), "toml: unexpected end of input");
        return nullptr;
    }
    char c = p->src[p->pos];
    if (c == '"') {
        const char *s = nullptr;
        size_t slen = 0;
        if (!tp_parse_basic_str(p, true, &s, &slen)) return nullptr;
        return cyq_val_str_owned(p->arena, s, slen);
    }
    if (c == '\'') {
        const char *s = nullptr;
        size_t slen = 0;
        if (!tp_parse_literal_str(p, true, &s, &slen)) return nullptr;
        return cyq_val_str_owned(p->arena, s, slen);
    }
    if (c == '[') return tp_parse_array(p, depth);
    if (c == '{') return tp_parse_inline_table(p, depth);
    return tp_parse_scalar(p);
}

static cyq_val_t *tp_open_table(toml_p_t *p, cyq_val_t *root, const toml_key_seg_t *segs, size_t n,
                                bool is_aot) {
    cyq_val_t *cur = root;
    for (size_t i = 0; i + 1 < n; ++i) {
        cyq_val_t *next = cyq_map_get(cur, segs[i].ptr, segs[i].len);
        if (next == nullptr) {
            next = cyq_val_map(p->arena);
            if (next == nullptr) return nullptr;
            if (!cyq_map_set_owned(p->arena, cur, segs[i].ptr, segs[i].len, next)) return nullptr;
            cur = next;
        } else if (next->type == CYQ_MAP) {
            if ((next->flags & CYQ_FLAG_TOML_INLINE) != 0) {
                cyq_err_set(p->err, p->line, tp_col(p), "toml: cannot extend inline table '%.*s'",
                            (int)segs[i].len, segs[i].ptr);
                return nullptr;
            }
            cur = next;
        } else if (next->type == CYQ_ARRAY && (next->flags & CYQ_FLAG_TOML_AOT) != 0 &&
                   next->u.arr.len > 0) {
            cur = next->u.arr.items[next->u.arr.len - 1];
        } else {
            cyq_err_set(p->err, p->line, tp_col(p), "toml: key '%.*s' is not a table",
                        (int)segs[i].len, segs[i].ptr);
            return nullptr;
        }
    }

    const toml_key_seg_t *last = &segs[n - 1];
    cyq_val_t *existing = cyq_map_get(cur, last->ptr, last->len);

    if (is_aot) {
        cyq_val_t *arr = nullptr;
        if (existing == nullptr) {
            arr = cyq_val_array(p->arena);
            if (arr == nullptr) return nullptr;
            arr->flags |= CYQ_FLAG_TOML_AOT;
            if (!cyq_map_set_owned(p->arena, cur, last->ptr, last->len, arr)) return nullptr;
        } else if (existing->type == CYQ_ARRAY && (existing->flags & CYQ_FLAG_TOML_AOT) != 0) {
            arr = existing;
        } else {
            cyq_err_set(p->err, p->line, tp_col(p),
                        "toml: cannot redefine non-array-of-tables '%.*s'", (int)last->len,
                        last->ptr);
            return nullptr;
        }
        cyq_val_t *elem = cyq_val_map_cap(p->arena, 8);
        if (elem == nullptr) return nullptr;
        elem->flags |= CYQ_FLAG_TOML_EXPLICIT;
        if (!cyq_arr_push(p->arena, arr, elem)) return nullptr;
        return elem;
    }

    if (existing == nullptr) {
        cyq_val_t *tbl = cyq_val_map_cap(p->arena, 8);
        if (tbl == nullptr) return nullptr;
        tbl->flags |= CYQ_FLAG_TOML_EXPLICIT;
        if (!cyq_map_set_owned(p->arena, cur, last->ptr, last->len, tbl)) return nullptr;
        return tbl;
    }
    if (existing->type == CYQ_MAP &&
        (existing->flags & (CYQ_FLAG_TOML_EXPLICIT | CYQ_FLAG_TOML_DOTTED | CYQ_FLAG_TOML_INLINE)) ==
            0) {
        existing->flags |= CYQ_FLAG_TOML_EXPLICIT;
        return existing;
    }
    cyq_err_set(p->err, p->line, tp_col(p), "toml: cannot redefine table '%.*s'", (int)last->len,
                last->ptr);
    return nullptr;
}

cyq_val_t *cyq_parse_toml(ag_arena_t *a, const char *src, size_t len, cyq_err_t *err) {
    toml_p_t p = {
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
    }

    cyq_val_t *root = cyq_val_map(a);
    if (root == nullptr) {
        cyq_err_set(err, 1, 1, "toml: out of memory");
        return nullptr;
    }
    cyq_val_t *cur_table = root;

    for (;;) {
        if (!tp_skip_ws_nl_comments(&p)) return nullptr;
        if (p.pos >= p.len) break;

        if (p.src[p.pos] == '[') {
            bool is_aot = false;
            p.pos++;
            if (p.pos < p.len && p.src[p.pos] == '[') {
                is_aot = true;
                p.pos++;
            }
            toml_key_seg_t segs[64];
            size_t nsegs = 0;
            if (!tp_parse_key_path(&p, segs, 64, &nsegs)) return nullptr;
            tp_skip_ws(&p);
            if (is_aot) {
                if (p.pos + 2 > p.len || p.src[p.pos] != ']' || p.src[p.pos + 1] != ']') {
                    cyq_err_set(err, p.line, tp_col(&p), "toml: expected ']]'");
                    return nullptr;
                }
                p.pos += 2;
            } else {
                if (p.pos >= p.len || p.src[p.pos] != ']') {
                    cyq_err_set(err, p.line, tp_col(&p), "toml: expected ']'");
                    return nullptr;
                }
                p.pos++;
            }
            if (!tp_expect_eol_or_eof(&p)) return nullptr;
            cur_table = tp_open_table(&p, root, segs, nsegs, is_aot);
            if (cur_table == nullptr) return nullptr;
        } else {
            // Fast path: single bare key `key = val` (avoids segs[64] + dotted traversal)
            char kc = p.src[p.pos];
            if (AG_LIKELY(is_bare_key_ch(kc))) {
                size_t kstart = p.pos;
                p.pos += cyq_simd_scan_toml_bare_key(p.src + p.pos, p.len - p.pos);
                size_t klen = p.pos - kstart;
                tp_skip_ws(&p);
                if (AG_LIKELY(p.pos < p.len && p.src[p.pos] == '=')) {
                    p.pos++;
                    tp_skip_ws(&p);
                    cyq_val_t *val = tp_parse_value(&p, 0);
                    if (val == nullptr) return nullptr;
                    if (!tp_expect_eol_or_eof(&p)) return nullptr;
                    bool dup = false;
                    if (!cyq_map_insert_unique_owned(p.arena, cur_table, p.src + kstart, klen, val,
                                                     &dup)) {
                        if (dup) {
                            cyq_err_set(err, p.line, tp_col(&p), "toml: duplicate key '%.*s'",
                                        (int)klen, p.src + kstart);
                        }
                        return nullptr;
                    }
                    continue;
                }
                // Dotted key or syntax error: rewind to kstart and take general path
                p.pos = kstart;
            }
            toml_key_seg_t segs[64];
            size_t nsegs = 0;
            if (!tp_parse_key_path(&p, segs, 64, &nsegs)) return nullptr;
            tp_skip_ws(&p);
            if (p.pos >= p.len || p.src[p.pos] != '=') {
                cyq_err_set(err, p.line, tp_col(&p), "toml: expected '=' after key");
                return nullptr;
            }
            p.pos++;
            tp_skip_ws(&p);
            cyq_val_t *val = tp_parse_value(&p, 0);
            if (val == nullptr) return nullptr;
            if (!tp_expect_eol_or_eof(&p)) return nullptr;
            if (!tp_assign_dotted(&p, cur_table, segs, nsegs, val)) return nullptr;
        }
    }
    return root;
}
