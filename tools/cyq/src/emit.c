#include "cyq.h"
#include "cyq_simd.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

// ============================================================================
// Fast Inline Output Buffer Helpers (single NUL termination at emit boundary)
// ============================================================================

static const char k_nl_spaces[130] =
    "\n                                                                "
    "                                                                ";

static const char k_comma_nl_spaces[131] =
    ",\n                                                                "
    "                                                                ";

static const char k_digits200[201] =
    "0001020304050607080910111213141516171819202122232425262728293031323334353637383940414243444546"
    "4748495051525354555657585960616263646566676869707172737475767778798081828384858687888990919293"
    "949596979899";

static const uint8_t k_json_esc_need[256] = {
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, // 0x00..0x0F
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, // 0x10..0x1F
    0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, // 0x20..0x2F ('"' = 0x22)
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, // 0x30..0x3F
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, // 0x40..0x4F
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, // 0x50..0x5F ('\\' = 0x5C)
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, // 0x60..0x6F
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, // 0x70..0x7F (0x7F)
    // 0x80..0xFF all 0
};

// Inline fixed-width copy for short buffers (avoids macOS dyld stub call to _platform_memmove!)
AG_INLINE void emit_copy_short(char *dst, const char *src, size_t n) {
    if (n <= 16) {
        if (n >= 8) {
            memcpy(dst, src, 8);
            memcpy(dst + n - 8, src + n - 8, 8);
        } else if (n >= 4) {
            memcpy(dst, src, 4);
            memcpy(dst + n - 4, src + n - 4, 4);
        } else if (n >= 2) {
            memcpy(dst, src, 2);
            dst[n - 1] = src[n - 1];
        } else if (n == 1) {
            dst[0] = src[0];
        }
        return;
    }
    if (n <= 32) {
        memcpy(dst, src, 16);
        memcpy(dst + n - 16, src + n - 16, 16);
        return;
    }
    memcpy(dst, src, n);
}

AG_INLINE bool emit_ensure(ag_buf_t *b, size_t extra) {
    if (AG_LIKELY(b->cap - b->len > extra)) {
        return true;
    }
    return ag_buf_reserve(b, extra);
}

AG_INLINE bool emit_raw(ag_buf_t *b, const char *s, size_t n) {
    if (AG_UNLIKELY(b->cap - b->len <= n)) {
        if (!ag_buf_reserve(b, n)) return false;
    }
    if (n > 0) {
        emit_copy_short(b->data + b->len, s, n);
        b->len += n;
    }
    return true;
}

AG_INLINE bool emit_ch(ag_buf_t *b, char c) {
    if (AG_UNLIKELY(b->cap - b->len <= 1)) {
        if (!ag_buf_reserve(b, 1)) return false;
    }
    b->data[b->len++] = c;
    return true;
}

AG_INLINE bool emit_spaces(ag_buf_t *b, int n) {
    if (AG_LIKELY(n <= 16)) {
        if (AG_UNLIKELY(b->cap - b->len <= 16)) {
            if (!ag_buf_reserve(b, 16)) return false;
        }
        memcpy(b->data + b->len, k_nl_spaces + 1, 16);
        b->len += (size_t)n;
        return true;
    }
    if (AG_LIKELY(n <= 128)) {
        return emit_raw(b, k_nl_spaces + 1, (size_t)n);
    }
    while (n > 0) {
        int chunk = n > 128 ? 128 : n;
        if (!emit_raw(b, k_nl_spaces + 1, (size_t)chunk)) return false;
        n -= chunk;
    }
    return true;
}

AG_INLINE bool emit_nl_indent(ag_buf_t *b, int n) {
    if (AG_LIKELY(n <= 15)) {
        if (AG_UNLIKELY(b->cap - b->len <= 16)) {
            if (!ag_buf_reserve(b, 16)) return false;
        }
        memcpy(b->data + b->len, k_nl_spaces, 16);
        b->len += 1u + (size_t)n;
        return true;
    }
    if (AG_LIKELY(n <= 31)) {
        if (AG_UNLIKELY(b->cap - b->len <= 32)) {
            if (!ag_buf_reserve(b, 32)) return false;
        }
        memcpy(b->data + b->len, k_nl_spaces, 32);
        b->len += 1u + (size_t)n;
        return true;
    }
    if (AG_LIKELY(n <= 128)) {
        return emit_raw(b, k_nl_spaces, 1u + (size_t)n);
    }
    if (!emit_ch(b, '\n')) return false;
    return emit_spaces(b, n);
}

AG_INLINE bool emit_comma_nl_indent(ag_buf_t *b, int n) {
    if (AG_LIKELY(n <= 14)) {
        if (AG_UNLIKELY(b->cap - b->len <= 16)) {
            if (!ag_buf_reserve(b, 16)) return false;
        }
        memcpy(b->data + b->len, k_comma_nl_spaces, 16);
        b->len += 2u + (size_t)n;
        return true;
    }
    if (AG_LIKELY(n <= 30)) {
        if (AG_UNLIKELY(b->cap - b->len <= 32)) {
            if (!ag_buf_reserve(b, 32)) return false;
        }
        memcpy(b->data + b->len, k_comma_nl_spaces, 32);
        b->len += 2u + (size_t)n;
        return true;
    }
    if (AG_LIKELY(n <= 128)) {
        return emit_raw(b, k_comma_nl_spaces, 2u + (size_t)n);
    }
    if (!emit_raw(b, ",\n", 2)) return false;
    return emit_spaces(b, n);
}

AG_INLINE bool emit_u64_fast(ag_buf_t *b, uint64_t v) {
    if (!emit_ensure(b, 24)) return false;
    char tmp[24];
    char *p = tmp + sizeof(tmp);
    while (v >= 100) {
        uint64_t q = v / 100;
        unsigned r = (unsigned)(v - q * 100);
        v = q;
        p -= 2;
        p[0] = k_digits200[r * 2];
        p[1] = k_digits200[r * 2 + 1];
    }
    if (v >= 10) {
        unsigned r = (unsigned)v;
        p -= 2;
        p[0] = k_digits200[r * 2];
        p[1] = k_digits200[r * 2 + 1];
    } else {
        *--p = (char)('0' + v);
    }
    size_t n = (size_t)(tmp + sizeof(tmp) - p);
    emit_copy_short(b->data + b->len, p, n);
    b->len += n;
    return true;
}

AG_INLINE bool emit_i64_fast(ag_buf_t *b, int64_t v) {
    if (v < 0) {
        if (!emit_ch(b, '-')) return false;
        uint64_t uv = (uint64_t)(-(v + 1)) + 1ULL;
        return emit_u64_fast(b, uv);
    }
    return emit_u64_fast(b, (uint64_t)v);
}

static bool emit_json_str_slow(ag_buf_t *b, const char *s, size_t len, size_t first_esc) {
    static const char hex[] = "0123456789abcdef";
    if (!emit_ensure(b, len + 8)) return false;
    b->data[b->len++] = '"';
    if (first_esc > 0) {
        memcpy(b->data + b->len, s, first_esc);
        b->len += first_esc;
    }
    size_t i = first_esc;
    while (i < len) {
        unsigned char c = (unsigned char)s[i];
        if (!emit_ensure(b, 6)) return false;
        char *dst = b->data + b->len;
        if (c == '"') {
            dst[0] = '\\';
            dst[1] = '"';
            b->len += 2;
        } else if (c == '\\') {
            dst[0] = '\\';
            dst[1] = '\\';
            b->len += 2;
        } else if (c == '\b') {
            dst[0] = '\\';
            dst[1] = 'b';
            b->len += 2;
        } else if (c == '\f') {
            dst[0] = '\\';
            dst[1] = 'f';
            b->len += 2;
        } else if (c == '\n') {
            dst[0] = '\\';
            dst[1] = 'n';
            b->len += 2;
        } else if (c == '\r') {
            dst[0] = '\\';
            dst[1] = 'r';
            b->len += 2;
        } else if (c == '\t') {
            dst[0] = '\\';
            dst[1] = 't';
            b->len += 2;
        } else {
            dst[0] = '\\';
            dst[1] = 'u';
            dst[2] = '0';
            dst[3] = '0';
            dst[4] = hex[c >> 4];
            dst[5] = hex[c & 0xF];
            b->len += 6;
        }
        i++;
        if (i < len) {
            size_t next = cyq_simd_find_json_escape(s + i, len - i);
            if (next > 0) {
                if (!emit_raw(b, s + i, next)) return false;
                i += next;
            }
        }
    }
    return emit_ch(b, '"');
}

AG_INLINE bool emit_json_str(ag_buf_t *b, const char *s, size_t len) {
    size_t esc = 0;
    if (len < 16) {
        for (; esc < len; ++esc) {
            if (AG_UNLIKELY(k_json_esc_need[(unsigned char)s[esc]])) break;
        }
    } else {
        esc = cyq_simd_find_json_escape(s, len);
    }
    if (AG_LIKELY(esc == len)) {
        if (AG_UNLIKELY(b->cap - b->len <= len + 2)) {
            if (!ag_buf_reserve(b, len + 2)) return false;
        }
        char *dst = b->data + b->len;
        dst[0] = '"';
        if (len > 0) emit_copy_short(dst + 1, s, len);
        dst[len + 1] = '"';
        b->len += len + 2;
        return true;
    }
    return emit_json_str_slow(b, s, len, esc);
}

typedef struct {
    const cyq_kv_t *kv;
} kv_ptr_t;

static int cmp_kv_ptr(const void *a, const void *b) {
    const cyq_kv_t *ka = ((const kv_ptr_t *)a)->kv;
    const cyq_kv_t *kb = ((const kv_ptr_t *)b)->kv;
    size_t min_len = ka->key_len < kb->key_len ? ka->key_len : kb->key_len;
    if (min_len > 0) {
        int c = memcmp(ka->key, kb->key, min_len);
        if (c != 0) return c;
    }
    return ka->key_len < kb->key_len ? -1 : (ka->key_len > kb->key_len ? 1 : 0);
}

static bool get_sorted_entries(const cyq_val_t *v, kv_ptr_t *stack_buf, size_t stack_cap,
                               kv_ptr_t **out_arr, bool *out_heap) {
    *out_heap = false;
    kv_ptr_t *arr = stack_buf;
    size_t len = v->map_len;
    if (len > stack_cap) {
        arr = (kv_ptr_t *)malloc(len * sizeof(kv_ptr_t));
        if (arr == nullptr) return false;
        *out_heap = true;
    }
    for (size_t i = 0; i < len; ++i) {
        arr[i].kv = &v->u.map.entries[i];
    }
    if (len > 1) {
        qsort(arr, len, sizeof(kv_ptr_t), cmp_kv_ptr);
    }
    *out_arr = arr;
    return true;
}

static const struct {
    const char *s;
    uint8_t len;
} k_frac16[16] = {
    {".0", 2},     {".0625", 5}, {".125", 4},  {".1875", 5},
    {".25", 3},    {".3125", 5}, {".375", 4},  {".4375", 5},
    {".5", 2},     {".5625", 5}, {".625", 4},  {".6875", 5},
    {".75", 3},    {".8125", 5}, {".875", 4},  {".9375", 5},
};

static bool append_double_fmt(ag_buf_t *out, double f, cyq_fmt_t fmt) {
    if (AG_UNLIKELY(isnan(f))) {
        if (fmt == CYQ_FMT_JSON) return emit_raw(out, "null", 4);
        if (fmt == CYQ_FMT_YAML) return emit_raw(out, ".nan", 4);
        return emit_raw(out, "nan", 3);
    }
    if (AG_UNLIKELY(isinf(f))) {
        if (fmt == CYQ_FMT_JSON) return emit_raw(out, "null", 4);
        if (fmt == CYQ_FMT_YAML) {
            return f < 0 ? emit_raw(out, "-.inf", 5) : emit_raw(out, ".inf", 4);
        }
        return f < 0 ? emit_raw(out, "-inf", 4) : emit_raw(out, "inf", 3);
    }
    // Bit-exact fast path for exact binary multiples of 1/16 in safe range (matches %.17g identically)
    if (f == 0.0) {
        if (signbit(f) && !emit_ch(out, '-')) return false;
        return fmt != CYQ_FMT_PROPS ? emit_raw(out, "0.0", 3) : emit_ch(out, '0');
    }
    double af = fabs(f);
    if (af >= 0.0625 && af < 1e12) {
        double scaled = af * 16.0;
        double tr = trunc(scaled);
        if (scaled == tr) {
            uint64_t s16 = (uint64_t)tr;
            uint64_t ip = s16 >> 4;
            unsigned fp = (unsigned)(s16 & 15u);
            if (f < 0.0 && !emit_ch(out, '-')) return false;
            if (!emit_u64_fast(out, ip)) return false;
            if (fp != 0 || fmt != CYQ_FMT_PROPS) {
                return emit_raw(out, k_frac16[fp].s, k_frac16[fp].len);
            }
            return true;
        }
    }
    char buf[64];
    int n = snprintf(buf, sizeof(buf), "%.17g", f);
    if (n <= 0 || (size_t)n >= sizeof(buf)) return false;
    bool has_dot_or_e = false;
    for (int i = 0; i < n; ++i) {
        if (buf[i] == '.' || buf[i] == 'e' || buf[i] == 'E') {
            has_dot_or_e = true;
            break;
        }
    }
    if (!emit_raw(out, buf, (size_t)n)) return false;
    if (!has_dot_or_e && fmt != CYQ_FMT_PROPS) {
        if (!emit_raw(out, ".0", 2)) return false;
    }
    return true;
}

// Fast lightweight size estimator for root containers (avoids repeated realloc/memcpy)
static size_t estimate_val_bytes(const cyq_val_t *v, int depth) {
    if (v == nullptr) return 6;
    switch (v->type) {
    case CYQ_NULL:
    case CYQ_BOOL:
        return 6;
    case CYQ_INT:
    case CYQ_FLOAT:
        return 12;
    case CYQ_STR:
    case CYQ_DATETIME:
        return v->u.s.len + 4;
    case CYQ_ARRAY: {
        size_t n = v->u.arr.len;
        if (n == 0) return 4;
        if (depth >= 3) return n * 24 + 8;
        size_t sample = n < 16 ? n : 16;
        size_t sum = 0;
        for (size_t i = 0; i < sample; ++i) {
            sum += estimate_val_bytes(v->u.arr.items[i], depth + 1) + 8;
        }
        return (sum / sample) * n + 8;
    }
    case CYQ_MAP: {
        size_t n = v->map_len;
        if (n == 0) return 4;
        if (depth >= 3) return n * 32 + 8;
        size_t sample = n < 16 ? n : 16;
        size_t sum = 0;
        for (size_t i = 0; i < sample; ++i) {
            sum += v->u.map.entries[i].key_len + 12 +
                   estimate_val_bytes(v->u.map.entries[i].val, depth + 1);
        }
        return (sum / sample) * n + 8;
    }
    }
    return 8;
}

// ---------- JSON Emitter ----------

static bool emit_json_rec(const cyq_val_t *v, const cyq_emit_opts_t *opts, ag_buf_t *out,
                          int level) {
    if (v == nullptr || v->type == CYQ_NULL) {
        return emit_raw(out, "null", 4);
    }
    switch (v->type) {
    case CYQ_NULL:
        return emit_raw(out, "null", 4);
    case CYQ_BOOL:
        return v->u.b ? emit_raw(out, "true", 4) : emit_raw(out, "false", 5);
    case CYQ_INT:
        return emit_i64_fast(out, v->u.i);
    case CYQ_FLOAT:
        return append_double_fmt(out, v->u.f, CYQ_FMT_JSON);
    case CYQ_STR:
    case CYQ_DATETIME:
        return emit_json_str(out, v->u.s.ptr, v->u.s.len);
    case CYQ_ARRAY: {
        size_t len = v->u.arr.len;
        if (len == 0) {
            return emit_raw(out, "[]", 2);
        }
        if (opts->compact) {
            if (!emit_ch(out, '[')) return false;
            for (size_t i = 0; i < len; ++i) {
                if (i > 0 && !emit_ch(out, ',')) return false;
                if (!emit_json_rec(v->u.arr.items[i], opts, out, level + 1)) return false;
            }
            return emit_ch(out, ']');
        }
        int step = opts->indent > 0 ? opts->indent : 2;
        int child_ind = (level + 1) * step;
        if (!emit_ch(out, '[')) return false;
        if (!emit_nl_indent(out, child_ind)) return false;
        for (size_t i = 0; i < len; ++i) {
            if (i > 0 && !emit_comma_nl_indent(out, child_ind)) return false;
            if (!emit_json_rec(v->u.arr.items[i], opts, out, level + 1)) return false;
        }
        if (!emit_nl_indent(out, level * step)) return false;
        return emit_ch(out, ']');
    }
    case CYQ_MAP: {
        size_t len = v->map_len;
        if (len == 0) {
            return emit_raw(out, "{}", 2);
        }
        int step = opts->indent > 0 ? opts->indent : 2;
        int child_ind = (level + 1) * step;
        if (!opts->sort_keys) {
            const cyq_kv_t *entries = v->u.map.entries;
            if (opts->compact) {
                if (!emit_ch(out, '{')) return false;
                for (size_t i = 0; i < len; ++i) {
                    if (i > 0 && !emit_ch(out, ',')) return false;
                    if (!emit_json_str(out, entries[i].key, entries[i].key_len)) return false;
                    if (!emit_ch(out, ':')) return false;
                    if (!emit_json_rec(entries[i].val, opts, out, level + 1)) return false;
                }
                return emit_ch(out, '}');
            }
            if (!emit_ch(out, '{')) return false;
            if (!emit_nl_indent(out, child_ind)) return false;
            for (size_t i = 0; i < len; ++i) {
                if (i > 0 && !emit_comma_nl_indent(out, child_ind)) return false;
                if (!emit_json_str(out, entries[i].key, entries[i].key_len)) return false;
                if (!emit_raw(out, ": ", 2)) return false;
                if (!emit_json_rec(entries[i].val, opts, out, level + 1)) return false;
            }
            if (!emit_nl_indent(out, level * step)) return false;
            return emit_ch(out, '}');
        }
        kv_ptr_t stack_buf[64];
        kv_ptr_t *entries = nullptr;
        bool heap = false;
        if (!get_sorted_entries(v, stack_buf, 64, &entries, &heap)) {
            return false;
        }
        bool ok = emit_ch(out, '{');
        if (ok && !opts->compact) ok = emit_nl_indent(out, child_ind);
        for (size_t i = 0; ok && i < len; ++i) {
            if (i > 0) {
                ok = opts->compact ? emit_ch(out, ',') : emit_comma_nl_indent(out, child_ind);
            }
            if (ok) ok = emit_json_str(out, entries[i].kv->key, entries[i].kv->key_len);
            if (ok) ok = emit_raw(out, opts->compact ? ":" : ": ", opts->compact ? 1 : 2);
            if (ok) ok = emit_json_rec(entries[i].kv->val, opts, out, level + 1);
        }
        if (ok && !opts->compact) {
            ok = emit_nl_indent(out, level * step);
        }
        if (ok) ok = emit_ch(out, '}');
        if (heap) free(entries);
        return ok;
    }
    }
    return false;
}

// ---------- YAML Emitter ----------

static bool yaml_looks_like_keyword_or_num(const char *s, size_t len) {
    if (len == 0) return true;
    unsigned char c0 = (unsigned char)s[0];
    // Fast path: check first character to reject 95% of strings immediately
    if (c0 > '9') {
        if (len <= 5) {
            if (len == 1 && c0 == '~') return true;
            if (len == 2 && (c0 == 'n' || c0 == 'N' || c0 == 'o' || c0 == 'O')) {
                return memcmp(s, "no", 2) == 0 || memcmp(s, "No", 2) == 0 ||
                       memcmp(s, "NO", 2) == 0 || memcmp(s, "on", 2) == 0 ||
                       memcmp(s, "On", 2) == 0 || memcmp(s, "ON", 2) == 0;
            }
            if (len == 3 && (c0 == 'y' || c0 == 'Y' || c0 == 'o' || c0 == 'O')) {
                return memcmp(s, "yes", 3) == 0 || memcmp(s, "Yes", 3) == 0 ||
                       memcmp(s, "YES", 3) == 0 || memcmp(s, "off", 3) == 0 ||
                       memcmp(s, "Off", 3) == 0 || memcmp(s, "OFF", 3) == 0;
            }
            if (len == 4 && (c0 == 'n' || c0 == 'N' || c0 == 't' || c0 == 'T')) {
                return memcmp(s, "null", 4) == 0 || memcmp(s, "Null", 4) == 0 ||
                       memcmp(s, "NULL", 4) == 0 || memcmp(s, "true", 4) == 0 ||
                       memcmp(s, "True", 4) == 0 || memcmp(s, "TRUE", 4) == 0;
            }
            if (len == 5 && (c0 == 'f' || c0 == 'F')) {
                return memcmp(s, "false", 5) == 0 || memcmp(s, "False", 5) == 0 ||
                       memcmp(s, "FALSE", 5) == 0;
            }
        }
        return false;
    }

    if (len == 1 && (c0 == '-' || c0 == '?' || c0 == ':')) return true;
    if (!((c0 >= '0' && c0 <= '9') || c0 == '+' || c0 == '-' || c0 == '.')) return false;

    if (c0 == '.' && len == 4) {
        if (memcmp(s, ".inf", 4) == 0 || memcmp(s, ".Inf", 4) == 0 || memcmp(s, ".INF", 4) == 0 ||
            memcmp(s, ".nan", 4) == 0 || memcmp(s, ".NaN", 4) == 0 || memcmp(s, ".NAN", 4) == 0) {
            return true;
        }
    }
    if (len == 5 && (c0 == '+' || c0 == '-') &&
        (memcmp(s + 1, ".inf", 4) == 0)) {
        return true;
    }

    // Check if it looks like a valid YAML number (decimal int, hex, octal, binary, or float)
    if (len >= 3 && c0 == '0' && (s[1] == 'x' || s[1] == 'o' || s[1] == 'b')) {
        bool valid_base = true;
        for (size_t j = 2; j < len; ++j) {
            char c = s[j];
            bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F') ||
                      c == '_';
            if (!ok) {
                valid_base = false;
                break;
            }
        }
        if (valid_base) return true;
    }
    size_t i = 0;
    if (c0 == '+' || c0 == '-') i++;
    if (i < len && ((s[i] >= '0' && s[i] <= '9') || s[i] == '.')) {
        size_t int_d = 0;
        while (i < len && ((s[i] >= '0' && s[i] <= '9') || s[i] == '_')) {
            if (s[i] != '_') int_d++;
            i++;
        }
        size_t frac_d = 0;
        if (i < len && s[i] == '.') {
            i++;
            while (i < len && ((s[i] >= '0' && s[i] <= '9') || s[i] == '_')) {
                if (s[i] != '_') frac_d++;
                i++;
            }
        }
        bool has_exp = false;
        size_t exp_d = 0;
        if (i < len && (s[i] == 'e' || s[i] == 'E') && (int_d > 0 || frac_d > 0)) {
            has_exp = true;
            i++;
            if (i < len && (s[i] == '+' || s[i] == '-')) i++;
            while (i < len && ((s[i] >= '0' && s[i] <= '9') || s[i] == '_')) {
                if (s[i] != '_') exp_d++;
                i++;
            }
        }
        if (i == len && (int_d > 0 || frac_d > 0) && (!has_exp || exp_d > 0)) {
            return true;
        }
    }
    return false;
}

static const uint8_t k_yaml_bad_first[256] = {
    [' '] = 1,  ['\t'] = 1, ['-'] = 1, ['?'] = 1, [':'] = 1, [','] = 1,  ['['] = 1,
    [']'] = 1,  ['{'] = 1,  ['}'] = 1, ['#'] = 1, ['&'] = 1, ['*'] = 1,  ['!'] = 1,
    ['|'] = 1,  ['>'] = 1,  ['\''] = 1, ['"'] = 1, ['%'] = 1, ['@'] = 1,  ['`'] = 1,
};

static bool yaml_can_block_scalar(const char *s, size_t len, size_t start_pos) {
    bool has_nl = false;
    for (size_t i = start_pos; i < len; ++i) {
        unsigned char c = (unsigned char)s[i];
        if (c == '\n') {
            has_nl = true;
        } else if ((c < 0x20 && c != '\t') || c == 0x7F) {
            return false;
        }
    }
    return has_nl;
}

// Bit 0 (1): < 0x20 || 0x7F || ':' || '#' (special in both YAML values and keys)
// Bit 1 (2): ',' || '[' || ']' || '{' || '}' (special in YAML keys only)
static const uint8_t k_yaml_spec_lut[256] = {
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, // 0x00..0x0F
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, // 0x10..0x1F
    0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, // 0x20..0x2F ('#'=0x23, ','=0x2C)
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, // 0x30..0x3F (':'=0x3A)
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, // 0x40..0x4F
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 2, 0, 0, // 0x50..0x5F ('['=0x5B, ']'=0x5D)
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, // 0x60..0x6F
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 2, 0, 1, // 0x70..0x7F ('{'=0x7B, '}'=0x7D, 0x7F)
};

static bool emit_yaml_str(const char *s, size_t len, int indent, bool is_key, ag_buf_t *out) {
    if (AG_UNLIKELY(len == 0)) {
        return emit_raw(out, "\"\"", 2);
    }

    // Fast path for short strings (< 16 bytes): branchless LUT reduction
    size_t spec = len;
    if (len < 16) {
        uint8_t mask = is_key ? 3u : 1u;
        uint8_t acc = 0;
        for (size_t i = 0; i < len; ++i) {
            acc |= k_yaml_spec_lut[(unsigned char)s[i]];
        }
        if (AG_UNLIKELY((acc & mask) != 0)) {
            for (size_t i = 0; i < len; ++i) {
                if (k_yaml_spec_lut[(unsigned char)s[i]] & mask) {
                    spec = i;
                    break;
                }
            }
        }
    } else {
        spec = cyq_simd_find_yaml_emit_special(s, len, is_key);
    }

    if (AG_LIKELY(spec == len)) {
        // Fast path: no control chars, no '\n', no ':', no '#' (and no flow chars if key)
        unsigned char c0 = (unsigned char)s[0];
        if (AG_UNLIKELY(k_yaml_bad_first[c0] || s[len - 1] == ' ' || s[len - 1] == '\t')) {
            return emit_json_str(out, s, len);
        }
        if (AG_UNLIKELY(len <= 5 || c0 <= '9')) {
            if (yaml_looks_like_keyword_or_num(s, len)) {
                return emit_json_str(out, s, len);
            }
        }
        return emit_raw(out, s, len);
    }

    // Slow path: hit at least one special character at `spec`
    if (!is_key && yaml_can_block_scalar(s, len, spec)) {
        const char *hdr = "|-";
        size_t hdr_len = 2;
        size_t body_len = len;
        if (len >= 2 && s[len - 1] == '\n' && s[len - 2] == '\n') {
            hdr = "|+";
            hdr_len = 2;
            body_len = len - 1;
        } else if (len >= 1 && s[len - 1] == '\n') {
            hdr = "|";
            hdr_len = 1;
            body_len = len - 1;
        }
        if (!emit_raw(out, hdr, hdr_len)) return false;
        if (!emit_ch(out, '\n')) return false;
        size_t pos = 0;
        while (pos <= body_len) {
            const char *nl = (const char *)memchr(s + pos, '\n', body_len - pos);
            size_t line_len = nl != nullptr ? (size_t)(nl - (s + pos)) : (body_len - pos);
            if (line_len > 0) {
                if (!emit_spaces(out, indent)) return false;
                if (!emit_raw(out, s + pos, line_len)) return false;
            }
            if (nl == nullptr) break;
            if (!emit_ch(out, '\n')) return false;
            pos += line_len + 1;
        }
        return true;
    }

    // Check if any special char actually requires quoting (e.g. "https://..." has ':' not followed by ws!)
    bool need_q = k_yaml_bad_first[(unsigned char)s[0]] || s[len - 1] == ' ' ||
                  s[len - 1] == '\t' || yaml_looks_like_keyword_or_num(s, len);
    if (!need_q) {
        size_t i = spec;
        while (i < len) {
            unsigned char c = (unsigned char)s[i];
            if (c < 0x20 || c == 0x7F) {
                need_q = true;
                break;
            }
            if (c == ':' && (i + 1 == len || s[i + 1] == ' ' || s[i + 1] == '\t')) {
                need_q = true;
                break;
            }
            if (c == '#' && i > 0 && (s[i - 1] == ' ' || s[i - 1] == '\t')) {
                need_q = true;
                break;
            }
            if (is_key && (c == '[' || c == ']' || c == '{' || c == '}' || c == ',')) {
                need_q = true;
                break;
            }
            i++;
            if (i < len) {
                i += cyq_simd_find_yaml_emit_special(s + i, len - i, is_key);
            }
        }
    }
    if (need_q) {
        return emit_json_str(out, s, len);
    }
    return emit_raw(out, s, len);
}

static bool emit_yaml_rec(const cyq_val_t *v, const cyq_emit_opts_t *opts, ag_buf_t *out,
                          int indent, bool inline_first) {
    if (v == nullptr || v->type == CYQ_NULL) {
        return emit_raw(out, "null", 4);
    }
    int step = opts->indent > 0 ? opts->indent : 2;
    switch (v->type) {
    case CYQ_NULL:
        return emit_raw(out, "null", 4);
    case CYQ_BOOL:
        return v->u.b ? emit_raw(out, "true", 4) : emit_raw(out, "false", 5);
    case CYQ_INT:
        return emit_i64_fast(out, v->u.i);
    case CYQ_FLOAT:
        return append_double_fmt(out, v->u.f, CYQ_FMT_YAML);
    case CYQ_STR:
    case CYQ_DATETIME:
        return emit_yaml_str(v->u.s.ptr, v->u.s.len, indent + step, false, out);
    case CYQ_ARRAY: {
        size_t len = v->u.arr.len;
        if (len == 0) {
            return emit_raw(out, "[]", 2);
        }
        for (size_t i = 0; i < len; ++i) {
            if (i > 0) {
                if (!emit_nl_indent(out, indent)) return false;
            } else if (!inline_first) {
                if (!emit_spaces(out, indent)) return false;
            }
            if (!emit_raw(out, "- ", 2)) return false;
            if (!emit_yaml_rec(v->u.arr.items[i], opts, out, indent + 2, true)) return false;
        }
        return true;
    }
    case CYQ_MAP: {
        size_t len = v->map_len;
        if (len == 0) {
            return emit_raw(out, "{}", 2);
        }
        if (!opts->sort_keys) {
            const cyq_kv_t *entries = v->u.map.entries;
            for (size_t i = 0; i < len; ++i) {
                if (i > 0) {
                    if (!emit_nl_indent(out, indent)) return false;
                } else if (!inline_first) {
                    if (!emit_spaces(out, indent)) return false;
                }
                const cyq_kv_t *kv = &entries[i];
                if (!emit_yaml_str(kv->key, kv->key_len, indent, true, out)) return false;
                const cyq_val_t *val = kv->val;
                bool complex_nonempty =
                    val != nullptr &&
                    ((val->type == CYQ_MAP && val->map_len > 0) ||
                     (val->type == CYQ_ARRAY && val->u.arr.len > 0));
                if (complex_nonempty) {
                    if (!emit_raw(out, ":\n", 2)) return false;
                    if (!emit_yaml_rec(val, opts, out, indent + step, false)) return false;
                } else {
                    if (!emit_raw(out, ": ", 2)) return false;
                    if (!emit_yaml_rec(val, opts, out, indent, true)) return false;
                }
            }
            return true;
        }
        kv_ptr_t stack_buf[64];
        kv_ptr_t *entries = nullptr;
        bool heap = false;
        if (!get_sorted_entries(v, stack_buf, 64, &entries, &heap)) {
            return false;
        }
        bool ok = true;
        for (size_t i = 0; ok && i < len; ++i) {
            if (i > 0) {
                ok = emit_nl_indent(out, indent);
            } else if (!inline_first) {
                ok = emit_spaces(out, indent);
            }
            if (!ok) break;
            const cyq_kv_t *kv = entries[i].kv;
            ok = emit_yaml_str(kv->key, kv->key_len, indent, true, out);
            if (!ok) break;
            const cyq_val_t *val = kv->val;
            bool complex_nonempty =
                val != nullptr &&
                ((val->type == CYQ_MAP && val->map_len > 0) ||
                 (val->type == CYQ_ARRAY && val->u.arr.len > 0));
            if (complex_nonempty) {
                ok = emit_raw(out, ":\n", 2);
                if (ok) ok = emit_yaml_rec(val, opts, out, indent + step, false);
            } else {
                ok = emit_raw(out, ": ", 2);
                if (ok) ok = emit_yaml_rec(val, opts, out, indent, true);
            }
        }
        if (heap) free(entries);
        return ok;
    }
    }
    return false;
}

// ---------- TOML Emitter ----------

static bool toml_is_bare_key(const char *s, size_t len) {
    if (len == 0) return false;
    return cyq_simd_scan_toml_bare_key(s, len) == len;
}

static bool emit_toml_key(const char *s, size_t len, ag_buf_t *out) {
    if (toml_is_bare_key(s, len)) {
        return emit_raw(out, s, len);
    }
    return emit_json_str(out, s, len);
}

static bool is_toml_aot(const cyq_val_t *v) {
    if (v == nullptr || v->type != CYQ_ARRAY || v->u.arr.len == 0) return false;
    for (size_t i = 0; i < v->u.arr.len; ++i) {
        if (v->u.arr.items[i] == nullptr || v->u.arr.items[i]->type != CYQ_MAP) return false;
    }
    return true;
}

static bool emit_toml_inline_val(const cyq_val_t *v, const cyq_emit_opts_t *opts, ag_buf_t *out);

static bool emit_toml_inline_map(const cyq_val_t *v, const cyq_emit_opts_t *opts, ag_buf_t *out) {
    kv_ptr_t stack_buf[32];
    kv_ptr_t *entries = nullptr;
    bool heap = false;
    if (opts->sort_keys && !get_sorted_entries(v, stack_buf, 32, &entries, &heap)) {
        return false;
    }
    bool ok = emit_raw(out, "{ ", 2);
    size_t emitted = 0;
    for (size_t i = 0; ok && i < v->map_len; ++i) {
        const cyq_kv_t *kv = opts->sort_keys ? entries[i].kv : &v->u.map.entries[i];
        if (kv->val == nullptr || kv->val->type == CYQ_NULL) continue;
        if (emitted > 0) ok = emit_raw(out, ", ", 2);
        if (ok) ok = emit_toml_key(kv->key, kv->key_len, out);
        if (ok) ok = emit_raw(out, " = ", 3);
        if (ok) ok = emit_toml_inline_val(kv->val, opts, out);
        emitted++;
    }
    if (ok) {
        if (emitted == 0) {
            out->len--; // replace "{ " with "{}"
            ok = emit_ch(out, '}');
        } else {
            ok = emit_raw(out, " }", 2);
        }
    }
    if (heap) free(entries);
    return ok;
}

static bool emit_toml_inline_val(const cyq_val_t *v, const cyq_emit_opts_t *opts, ag_buf_t *out) {
    if (v == nullptr || v->type == CYQ_NULL) {
        return emit_raw(out, "\"\"", 2);
    }
    switch (v->type) {
    case CYQ_NULL:
        return emit_raw(out, "\"\"", 2);
    case CYQ_BOOL:
        return v->u.b ? emit_raw(out, "true", 4) : emit_raw(out, "false", 5);
    case CYQ_INT:
        return emit_i64_fast(out, v->u.i);
    case CYQ_FLOAT:
        return append_double_fmt(out, v->u.f, CYQ_FMT_TOML);
    case CYQ_STR:
        return emit_json_str(out, v->u.s.ptr, v->u.s.len);
    case CYQ_DATETIME:
        return emit_raw(out, v->u.s.ptr, v->u.s.len);
    case CYQ_ARRAY: {
        if (!emit_ch(out, '[')) return false;
        size_t emitted = 0;
        for (size_t i = 0; i < v->u.arr.len; ++i) {
            if (v->u.arr.items[i] == nullptr || v->u.arr.items[i]->type == CYQ_NULL) continue;
            if (emitted > 0 && !emit_raw(out, ", ", 2)) return false;
            if (!emit_toml_inline_val(v->u.arr.items[i], opts, out)) return false;
            emitted++;
        }
        return emit_ch(out, ']');
    }
    case CYQ_MAP:
        return emit_toml_inline_map(v, opts, out);
    }
    return false;
}

static bool map_has_only_subtables(const cyq_val_t *v) {
    if (v == nullptr || v->type != CYQ_MAP || v->map_len == 0) return false;
    for (size_t i = 0; i < v->map_len; ++i) {
        const cyq_val_t *val = v->u.map.entries[i].val;
        if (val == nullptr || val->type == CYQ_NULL) continue;
        if (val->type == CYQ_MAP && (val->flags & CYQ_FLAG_TOML_INLINE) == 0) continue;
        if (is_toml_aot(val)) continue;
        return false;
    }
    return true;
}

static bool emit_toml_table(const cyq_val_t *map, const char *prefix, size_t prefix_len,
                            const cyq_emit_opts_t *opts, ag_buf_t *out, bool *any_emitted) {
    kv_ptr_t stack_buf[64];
    kv_ptr_t *entries = nullptr;
    bool heap = false;
    if (opts->sort_keys && !get_sorted_entries(map, stack_buf, 64, &entries, &heap)) {
        return false;
    }

    bool ok = true;
    // Pass 1: scalar, inline-table, and regular array entries
    for (size_t i = 0; ok && i < map->map_len; ++i) {
        const cyq_kv_t *kv = opts->sort_keys ? entries[i].kv : &map->u.map.entries[i];
        const cyq_val_t *val = kv->val;
        if (val == nullptr || val->type == CYQ_NULL) continue;
        if (val->type == CYQ_MAP && (val->flags & CYQ_FLAG_TOML_INLINE) == 0) continue;
        if (is_toml_aot(val)) continue;

        ok = emit_toml_key(kv->key, kv->key_len, out) && emit_raw(out, " = ", 3) &&
             emit_toml_inline_val(val, opts, out) && emit_ch(out, '\n');
        *any_emitted = true;
    }

    // Pass 2: sub-tables and arrays of tables
    for (size_t i = 0; ok && i < map->map_len; ++i) {
        const cyq_kv_t *kv = opts->sort_keys ? entries[i].kv : &map->u.map.entries[i];
        const cyq_val_t *val = kv->val;
        if (val == nullptr || val->type == CYQ_NULL) continue;

        if (val->type == CYQ_MAP && (val->flags & CYQ_FLAG_TOML_INLINE) == 0) {
            ag_buf_t sub;
            ag_buf_init(&sub);
            if (prefix_len > 0) {
                ok = emit_raw(&sub, prefix, prefix_len) && emit_ch(&sub, '.');
            }
            if (ok) ok = emit_toml_key(kv->key, kv->key_len, &sub);
            if (ok && (!map_has_only_subtables(val) || val->map_len == 0)) {
                if (*any_emitted) ok = emit_ch(out, '\n');
                if (ok) {
                    ok = emit_ch(out, '[') && emit_raw(out, sub.data, sub.len) &&
                         emit_raw(out, "]\n", 2);
                }
                *any_emitted = true;
            }
            if (ok) ok = emit_toml_table(val, sub.data, sub.len, opts, out, any_emitted);
            ag_buf_destroy(&sub);
        } else if (is_toml_aot(val)) {
            ag_buf_t sub;
            ag_buf_init(&sub);
            if (prefix_len > 0) {
                ok = emit_raw(&sub, prefix, prefix_len) && emit_ch(&sub, '.');
            }
            if (ok) ok = emit_toml_key(kv->key, kv->key_len, &sub);
            for (size_t j = 0; ok && j < val->u.arr.len; ++j) {
                if (*any_emitted) ok = emit_ch(out, '\n');
                if (ok) {
                    ok = emit_raw(out, "[[", 2) && emit_raw(out, sub.data, sub.len) &&
                         emit_raw(out, "]]\n", 3);
                }
                *any_emitted = true;
                if (ok) {
                    ok = emit_toml_table(val->u.arr.items[j], sub.data, sub.len, opts, out,
                                         any_emitted);
                }
            }
            ag_buf_destroy(&sub);
        }
    }

    if (heap) free(entries);
    return ok;
}

// ---------- Props Emitter ----------

static bool emit_props_rec(const cyq_val_t *v, const char *prefix, size_t prefix_len,
                           const cyq_emit_opts_t *opts, ag_buf_t *out) {
    if (v == nullptr || v->type == CYQ_NULL) {
        if (prefix_len > 0) {
            return emit_raw(out, prefix, prefix_len) && emit_raw(out, " = \n", 4);
        }
        return true;
    }
    switch (v->type) {
    case CYQ_NULL:
        return true;
    case CYQ_BOOL:
        if (prefix_len > 0 && (!emit_raw(out, prefix, prefix_len) || !emit_raw(out, " = ", 3))) {
            return false;
        }
        return v->u.b ? emit_raw(out, "true\n", 5) : emit_raw(out, "false\n", 6);
    case CYQ_INT:
        if (prefix_len > 0 && (!emit_raw(out, prefix, prefix_len) || !emit_raw(out, " = ", 3))) {
            return false;
        }
        return emit_i64_fast(out, v->u.i) && emit_ch(out, '\n');
    case CYQ_FLOAT:
        if (prefix_len > 0 && (!emit_raw(out, prefix, prefix_len) || !emit_raw(out, " = ", 3))) {
            return false;
        }
        return append_double_fmt(out, v->u.f, CYQ_FMT_PROPS) && emit_ch(out, '\n');
    case CYQ_STR:
    case CYQ_DATETIME:
        if (prefix_len > 0 && (!emit_raw(out, prefix, prefix_len) || !emit_raw(out, " = ", 3))) {
            return false;
        }
        for (size_t i = 0; i < v->u.s.len; ++i) {
            char c = v->u.s.ptr[i];
            if (c == '\n') {
                if (!emit_raw(out, "\\n", 2)) return false;
            } else if (c == '\r') {
                if (!emit_raw(out, "\\r", 2)) return false;
            } else if (!emit_ch(out, c)) {
                return false;
            }
        }
        return emit_ch(out, '\n');
    case CYQ_ARRAY: {
        for (size_t i = 0; i < v->u.arr.len; ++i) {
            ag_buf_t sub;
            ag_buf_init(&sub);
            bool ok = true;
            if (prefix_len > 0) {
                ok = emit_raw(&sub, prefix, prefix_len) && emit_ch(&sub, '.');
            }
            if (ok) ok = emit_u64_fast(&sub, (uint64_t)i);
            if (ok) ok = emit_props_rec(v->u.arr.items[i], sub.data, sub.len, opts, out);
            ag_buf_destroy(&sub);
            if (!ok) return false;
        }
        return true;
    }
    case CYQ_MAP: {
        kv_ptr_t stack_buf[64];
        kv_ptr_t *entries = nullptr;
        bool heap = false;
        if (opts->sort_keys && !get_sorted_entries(v, stack_buf, 64, &entries, &heap)) {
            return false;
        }
        bool ok = true;
        for (size_t i = 0; ok && i < v->map_len; ++i) {
            const cyq_kv_t *kv = opts->sort_keys ? entries[i].kv : &v->u.map.entries[i];
            ag_buf_t sub;
            ag_buf_init(&sub);
            if (prefix_len > 0) {
                ok = emit_raw(&sub, prefix, prefix_len) && emit_ch(&sub, '.');
            }
            if (ok) ok = emit_raw(&sub, kv->key, kv->key_len);
            if (ok) ok = emit_props_rec(kv->val, sub.data, sub.len, opts, out);
            ag_buf_destroy(&sub);
        }
        if (heap) free(entries);
        return ok;
    }
    }
    return false;
}

// ---------- Public Emit API ----------

bool cyq_emit_val(const cyq_val_t *v, const cyq_emit_opts_t *opts, ag_buf_t *out, cyq_err_t *err) {
    if (opts->raw_output && v != nullptr && (v->type == CYQ_STR || v->type == CYQ_DATETIME)) {
        bool ok = emit_raw(out, v->u.s.ptr, v->u.s.len) && emit_ch(out, '\n');
        if (ok && out->data != nullptr) out->data[out->len] = '\0';
        return ok;
    }

    // Pre-reserve output buffer for large root containers (eliminates repeated realloc/memcpy)
    if (v != nullptr && (v->type == CYQ_MAP || v->type == CYQ_ARRAY)) {
        size_t est = estimate_val_bytes(v, 0);
        if (est >= 4096 && est > out->cap - out->len) {
            if (est > 128u * 1024u * 1024u) est = 128u * 1024u * 1024u;
            (void)ag_buf_reserve(out, est);
        }
    }

    bool ok = false;
    switch (opts->format) {
    case CYQ_FMT_JSON:
        ok = emit_json_rec(v, opts, out, 0) && emit_ch(out, '\n');
        break;
    case CYQ_FMT_AUTO:
    case CYQ_FMT_YAML:
        ok = emit_yaml_rec(v, opts, out, 0, true) && emit_ch(out, '\n');
        break;
    case CYQ_FMT_TOML: {
        if (v == nullptr || v->type != CYQ_MAP) {
            // Match yq v4 behavior: scalar/array query results from TOML emit cleanly as YAML/raw
            (void)err;
            ok = emit_yaml_rec(v, opts, out, 0, true) && emit_ch(out, '\n');
        } else {
            bool any = false;
            ok = emit_toml_table(v, "", 0, opts, out, &any);
        }
        break;
    }
    case CYQ_FMT_PROPS:
        ok = emit_props_rec(v, "", 0, opts, out);
        break;
    }
    if (ok && out->data != nullptr) {
        out->data[out->len] = '\0';
    }
    return ok;
}

bool cyq_emit_yaml_scalar_styled(const cyq_val_t *v, cyq_quote_style_t style, ag_buf_t *out) {
    bool ok = false;
    if (v == nullptr || v->type == CYQ_NULL) {
        ok = emit_raw(out, "null", 4);
    } else {
        switch (v->type) {
        case CYQ_NULL:
            ok = emit_raw(out, "null", 4);
            break;
        case CYQ_BOOL:
            ok = v->u.b ? emit_raw(out, "true", 4) : emit_raw(out, "false", 5);
            break;
        case CYQ_INT:
            ok = emit_i64_fast(out, v->u.i);
            break;
        case CYQ_FLOAT:
            ok = append_double_fmt(out, v->u.f, CYQ_FMT_YAML);
            break;
        case CYQ_STR:
        case CYQ_DATETIME: {
            const char *s = v->u.s.ptr;
            size_t len = v->u.s.len;
            if (style == CYQ_QUOTE_DOUBLE) {
                ok = emit_json_str(out, s, len);
            } else if (style == CYQ_QUOTE_SINGLE) {
                bool can_sq = true;
                for (size_t i = 0; i < len; ++i) {
                    unsigned char c = (unsigned char)s[i];
                    if ((c < 0x20 && c != '\t') || c == 0x7F) {
                        can_sq = false;
                        break;
                    }
                }
                if (!can_sq) {
                    ok = emit_json_str(out, s, len);
                } else {
                    ok = emit_ch(out, '\'');
                    for (size_t i = 0; ok && i < len; ++i) {
                        if (s[i] == '\'') {
                            ok = emit_raw(out, "''", 2);
                        } else {
                            ok = emit_ch(out, s[i]);
                        }
                    }
                    if (ok) ok = emit_ch(out, '\'');
                }
            } else {
                ok = emit_yaml_str(s, len, 2, false, out);
            }
            break;
        }
        case CYQ_ARRAY:
        case CYQ_MAP:
            return false;
        }
    }
    if (ok && out->data != nullptr) {
        out->data[out->len] = '\0';
    }
    return ok;
}

bool cyq_emit_docs(const cyq_val_list_t *docs, const cyq_emit_opts_t *opts, ag_buf_t *out,
                   cyq_err_t *err) {
    for (size_t i = 0; i < docs->len; ++i) {
        if (i > 0 && (opts->format == CYQ_FMT_YAML || opts->format == CYQ_FMT_AUTO) &&
            !(opts->raw_output && docs->items[i] != nullptr &&
              (docs->items[i]->type == CYQ_STR || docs->items[i]->type == CYQ_DATETIME))) {
            if (!emit_raw(out, "---\n", 4)) return false;
        }
        if (!cyq_emit_val(docs->items[i], opts, out, err)) return false;
    }
    if (out->data != nullptr) {
        out->data[out->len] = '\0';
    }
    return true;
}

// ---------- Format Auto-Detection ----------

static bool eq_ci_ext(const char *ext, const char *target) {
    while (*ext != '\0' && *target != '\0') {
        if (tolower((unsigned char)*ext) != tolower((unsigned char)*target)) return false;
        ext++;
        target++;
    }
    return *ext == '\0' && *target == '\0';
}

cyq_fmt_t cyq_detect_fmt_path(const char *path) {
    if (path == nullptr) return CYQ_FMT_AUTO;
    const char *dot = strrchr(path, '.');
    if (dot == nullptr) return CYQ_FMT_AUTO;
    if (eq_ci_ext(dot, ".yaml") || eq_ci_ext(dot, ".yml")) return CYQ_FMT_YAML;
    if (eq_ci_ext(dot, ".toml")) return CYQ_FMT_TOML;
    if (eq_ci_ext(dot, ".json") || eq_ci_ext(dot, ".jsonl") || eq_ci_ext(dot, ".ndjson")) {
        return CYQ_FMT_JSON;
    }
    return CYQ_FMT_AUTO;
}

cyq_fmt_t cyq_detect_fmt_content(const char *src, size_t len) {
    size_t i = 0;
    if (len >= 3 && (unsigned char)src[0] == 0xEF && (unsigned char)src[1] == 0xBB &&
        (unsigned char)src[2] == 0xBF) {
        i = 3;
    }
    while (i < len && (src[i] == ' ' || src[i] == '\t' || src[i] == '\r' || src[i] == '\n')) {
        i++;
    }
    if (i >= len) return CYQ_FMT_YAML;

    // Leading '{' -> JSON
    if (src[i] == '{') {
        return CYQ_FMT_JSON;
    }

    // Leading '[' -> distinguish JSON array vs TOML table header [table] / [[aot]]
    if (src[i] == '[') {
        size_t line_end = i;
        while (line_end < len && src[line_end] != '\n' && src[line_end] != '\r') line_end++;
        size_t next = line_end;
        while (next < len) {
            if (src[next] == ' ' || src[next] == '\t' || src[next] == '\r' || src[next] == '\n') {
                next++;
            } else if (src[next] == '#') {
                while (next < len && src[next] != '\n') next++;
            } else {
                break;
            }
        }
        size_t trim_end = line_end;
        bool in_q = false;
        char qc = 0;
        for (size_t k = i; k < line_end; ++k) {
            if (!in_q && (src[k] == '"' || src[k] == '\'')) {
                in_q = true;
                qc = src[k];
            } else if (in_q && src[k] == qc) {
                in_q = false;
            } else if (!in_q && src[k] == '#') {
                trim_end = k;
                break;
            }
        }
        while (trim_end > i && (src[trim_end - 1] == ' ' || src[trim_end - 1] == '\t')) trim_end--;
        bool ends_bracket = (trim_end > i + 1 && src[trim_end - 1] == ']');
        bool has_comma = false;
        for (size_t k = i + 1; k + 1 < trim_end; ++k) {
            if (src[k] == ',' || src[k] == '{') {
                has_comma = true;
                break;
            }
        }
        if (ends_bracket && !has_comma && next < len) {
            size_t nl2 = next;
            while (nl2 < len && src[nl2] != '\n' && src[nl2] != '\r') nl2++;
            if (src[next] == '[' || memchr(src + next, '=', nl2 - next) != nullptr) {
                return CYQ_FMT_TOML;
            }
        }
        if (ends_bracket && !has_comma && i + 1 < trim_end - 1) {
            char c1 = src[i + 1];
            if ((c1 >= 'A' && c1 <= 'Z') || (c1 >= 'a' && c1 <= 'z') || c1 == '_') {
                size_t inner_len = trim_end - i - 2;
                const char *inner = src + i + 1;
                if (!((inner_len == 4 && memcmp(inner, "true", 4) == 0) ||
                      (inner_len == 5 && memcmp(inner, "false", 5) == 0) ||
                      (inner_len == 4 && memcmp(inner, "null", 4) == 0))) {
                    return CYQ_FMT_TOML;
                }
            }
        }
        return CYQ_FMT_JSON;
    }

    // Skip leading comments and blank lines to inspect first content line
    while (i < len) {
        while (i < len && (src[i] == ' ' || src[i] == '\t' || src[i] == '\r' || src[i] == '\n')) {
            i++;
        }
        if (i < len && src[i] == '#') {
            while (i < len && src[i] != '\n') i++;
            continue;
        }
        break;
    }
    if (i >= len) return CYQ_FMT_YAML;

    if (i + 3 <= len && memcmp(src + i, "---", 3) == 0 &&
        (i + 3 == len || src[i + 3] == ' ' || src[i + 3] == '\t' || src[i + 3] == '\r' ||
         src[i + 3] == '\n')) {
        return CYQ_FMT_YAML;
    }
    if (src[i] == '[') {
        return CYQ_FMT_TOML;
    }

    // Scan first content line for `key = val` (TOML) vs `key: val` (YAML)
    size_t line_end = i;
    while (line_end < len && src[line_end] != '\n' && src[line_end] != '\r') line_end++;
    bool in_q = false;
    char qc = 0;
    for (size_t k = i; k < line_end; ++k) {
        char c = src[k];
        if (!in_q && (c == '"' || c == '\'')) {
            in_q = true;
            qc = c;
        } else if (in_q && c == '\\' && qc == '"' && k + 1 < line_end) {
            k++;
        } else if (in_q && c == qc) {
            in_q = false;
        } else if (!in_q) {
            if (c == '#') break;
            if (c == ':' && (k + 1 == line_end || src[k + 1] == ' ' || src[k + 1] == '\t')) {
                return CYQ_FMT_YAML;
            }
            if (c == '=' && (k + 1 == line_end || src[k + 1] != '=')) {
                return CYQ_FMT_TOML;
            }
        }
    }
    return CYQ_FMT_YAML;
}
