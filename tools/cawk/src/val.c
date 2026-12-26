#include "val.h"

#include <math.h>
#include <pthread.h>
#include <stdio.h>

// ============================================================================
// Growable Byte Buffer (`cawk_buf_*` declared in common.h)
// ============================================================================

bool cawk_buf_reserve(cawk_buf_t *b, size_t extra) {
    size_t need = 0;
    size_t need_nul = 0;
    if (CAWK_UNLIKELY(ckd_add(&need, b->len, extra) || ckd_add(&need_nul, need, (size_t)1))) {
        return false;
    }
    if (CAWK_LIKELY(need_nul <= b->cap)) {
        return true;
    }
    size_t new_cap = b->cap == 0 ? 64 : b->cap;
    while (new_cap < need_nul) {
        size_t doubled = 0;
        if (ckd_mul(&doubled, new_cap, (size_t)2)) {
            new_cap = need_nul;
            break;
        }
        new_cap = doubled;
    }
    char *nd = (char *)realloc(b->data, new_cap);
    if (CAWK_UNLIKELY(nd == nullptr)) {
        return false;
    }
    b->data = nd;
    b->cap = new_cap;
    return true;
}

bool cawk_buf_append(cawk_buf_t *b, const char *s, size_t n) {
    if (CAWK_UNLIKELY(!cawk_buf_reserve(b, n))) {
        return false;
    }
    if (n > 0) {
        memcpy(b->data + b->len, s, n);
        b->len += n;
    }
    b->data[b->len] = '\0';
    return true;
}

bool cawk_buf_append_ch(cawk_buf_t *b, char c) {
    if (CAWK_UNLIKELY(b->len + 2 > b->cap)) {
        if (!cawk_buf_reserve(b, 1)) {
            return false;
        }
    }
    b->data[b->len++] = c;
    b->data[b->len] = '\0';
    return true;
}

static const char DIGITS2[200] = {
    '0', '0', '0', '1', '0', '2', '0', '3', '0', '4', '0', '5', '0', '6', '0', '7', '0', '8', '0',
    '9', '1', '0', '1', '1', '1', '2', '1', '3', '1', '4', '1', '5', '1', '6', '1', '7', '1', '8',
    '1', '9', '2', '0', '2', '1', '2', '2', '2', '3', '2', '4', '2', '5', '2', '6', '2', '7', '2',
    '8', '2', '9', '3', '0', '3', '1', '3', '2', '3', '3', '3', '4', '3', '5', '3', '6', '3', '7',
    '3', '8', '3', '9', '4', '0', '4', '1', '4', '2', '4', '3', '4', '4', '4', '5', '4', '6', '4',
    '7', '4', '8', '4', '9', '5', '0', '5', '1', '5', '2', '5', '3', '5', '4', '5', '5', '5', '6',
    '5', '7', '5', '8', '5', '9', '6', '0', '6', '1', '6', '2', '6', '3', '6', '4', '6', '5', '6',
    '6', '6', '7', '6', '8', '6', '9', '7', '0', '7', '1', '7', '2', '7', '3', '7', '4', '7', '5',
    '7', '6', '7', '7', '7', '8', '7', '9', '8', '0', '8', '1', '8', '2', '8', '3', '8', '4', '8',
    '5', '8', '6', '8', '7', '8', '8', '8', '9', '9', '0', '9', '1', '9', '2', '9', '3', '9', '4',
    '9', '5', '9', '6', '9', '7', '9', '8', '9', '9',
};

static size_t fmt_i64_raw(char out[24], int64_t v) {
    char tmp[24];
    char *p = tmp + sizeof(tmp);
    bool neg = v < 0;
    // UB-safe unsigned magnitude even for INT64_MIN
    uint64_t u = neg ? ((uint64_t)0 - (uint64_t)v) : (uint64_t)v;

    while (u >= 100ULL) {
        uint64_t q = u / 100ULL;
        size_t r = (size_t)(u - q * 100ULL) * 2u;
        u = q;
        *--p = DIGITS2[r + 1];
        *--p = DIGITS2[r];
    }
    if (u >= 10ULL) {
        size_t r = (size_t)u * 2u;
        *--p = DIGITS2[r + 1];
        *--p = DIGITS2[r];
    } else {
        *--p = (char)('0' + u);
    }
    if (neg) {
        *--p = '-';
    }
    size_t n = (size_t)((tmp + sizeof(tmp)) - p);
    memcpy(out, p, n);
    return n;
}

bool cawk_buf_append_i64(cawk_buf_t *b, int64_t v) {
    char tmp[24];
    size_t n = fmt_i64_raw(tmp, v);
    return cawk_buf_append(b, tmp, n);
}

// ============================================================================
// Refcounted Strings & Value Lifecycle
// ============================================================================

static _Atomic(cawk_str_t *) g_empty_str = nullptr;
static pthread_once_t g_empty_once = PTHREAD_ONCE_INIT;
static alignas(cawk_str_t) unsigned char g_empty_storage[sizeof(cawk_str_t) + 1];

static void init_empty_str(void) {
    cawk_str_t *s = (cawk_str_t *)g_empty_storage;
    s->refcnt = UINT32_MAX;
    s->len = 0;
    s->hash = cawk_hash_bytes("", 0);
    s->data[0] = '\0';
    atomic_store_explicit(&g_empty_str, s, memory_order_release);
}

cawk_str_t *cawk_str_empty(void) {
    cawk_str_t *s = atomic_load_explicit(&g_empty_str, memory_order_acquire);
    if (CAWK_UNLIKELY(s == nullptr)) {
        pthread_once(&g_empty_once, init_empty_str);
        s = atomic_load_explicit(&g_empty_str, memory_order_acquire);
    }
    return s;
}

cawk_str_t *cawk_str_new(const char *data, size_t len) {
    if (len == 0) {
        return cawk_str_empty();
    }
    if (CAWK_UNLIKELY(len > UINT32_MAX - 1u)) {
        return nullptr;
    }
    cawk_str_t *s = (cawk_str_t *)malloc(sizeof(cawk_str_t) + len + 1);
    if (CAWK_UNLIKELY(s == nullptr)) {
        return nullptr;
    }
    s->refcnt = 1;
    s->len = (uint32_t)len;
    s->hash = cawk_hash_bytes(data, len);
    memcpy(s->data, data, len);
    s->data[len] = '\0';
    return s;
}

cawk_val_t cawk_val_copy_owned(const cawk_val_t *v) {
    if (v->flags == CAWK_V_UNINIT) {
        return cawk_val_uninit();
    }
    if ((v->flags & CAWK_V_STR) != 0) {
        if ((v->flags & CAWK_V_BORROWED) != 0) {
            cawk_str_t *ns = cawk_str_new(v->s.slice_ptr != nullptr ? v->s.slice_ptr : "",
                                          v->slice_len);
            cawk_val_t out = {
                .flags = (uint8_t)(v->flags & ~(uint8_t)CAWK_V_BORROWED),
                .slice_len = 0,
                .s.str = ns != nullptr ? ns : cawk_str_empty(),
                .num = v->num,
            };
            return out;
        }
        cawk_str_retain(v->s.str);
        return *v;
    }
    return *v;
}

// ============================================================================
// Fast ASCII Number Parser & POSIX AWK Numeric Semantics
// ============================================================================

CAWK_INLINE bool is_awk_space(char c) {
    return c == ' ' || (unsigned char)(c - '\t') <= (unsigned char)('\r' - '\t');
}

// Exact IEEE-754 powers of 10 from 10^0 to 10^22 (all 23 are exact in double!)
static const double POW10_EXACT[23] = {
    1e0,  1e1,  1e2,  1e3,  1e4,  1e5,  1e6,  1e7,  1e8,  1e9,  1e10, 1e11,
    1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22,
};

double cawk_fast_strtod(const char *s, size_t len, bool *out_full_match) {
    if (CAWK_UNLIKELY(s == nullptr || len == 0)) {
        if (out_full_match != nullptr) {
            *out_full_match = false;
        }
        return 0.0;
    }

    const char *p = s;
    const char *end = s + len;

    while (p < end && is_awk_space(*p)) {
        ++p;
    }
    if (p == end) {
        if (out_full_match != nullptr) {
            *out_full_match = false;
        }
        return 0.0;
    }

    const char *num_start = p;
    bool neg = false;
    if (*p == '+' || *p == '-') {
        neg = (*p == '-');
        ++p;
    }

    if (p == end) {
        if (out_full_match != nullptr) {
            *out_full_match = false;
        }
        return 0.0;
    }

    // Must begin with an ASCII digit or '.' followed by an ASCII digit.
    // This immediately rejects non-numeric strings as well as "inf"/"infinity"/"nan".
    bool starts_digit = (unsigned char)(*p - '0') <= 9u;
    bool starts_dot_digit = (*p == '.' && (p + 1 < end) && (unsigned char)(p[1] - '0') <= 9u);
    if (!starts_digit && !starts_dot_digit) {
        if (out_full_match != nullptr) {
            *out_full_match = false;
        }
        return 0.0;
    }

    // Disallow C99 hex floats/ints (0x / 0X): POSIX AWK stops at 'x' after parsing '0'.
    if (*p == '0' && (p + 1 < end) && (p[1] == 'x' || p[1] == 'X')) {
        if (out_full_match != nullptr) {
            *out_full_match = false;
        }
        return neg ? -0.0 : 0.0;
    }

    uint64_t mant = 0;
    int sig_digits = 0;
    int frac_digits = 0;
    bool need_fallback = false;

    while (p < end && (unsigned char)(*p - '0') <= 9u) {
        uint32_t d = (uint32_t)(*p - '0');
        if (sig_digits > 0 || d != 0) {
            if (sig_digits < 15) {
                mant = mant * 10ULL + d;
                sig_digits++;
            } else {
                need_fallback = true;
                break;
            }
        }
        ++p;
    }

    if (!need_fallback && p < end && *p == '.') {
        ++p;
        while (p < end && (unsigned char)(*p - '0') <= 9u) {
            uint32_t d = (uint32_t)(*p - '0');
            if (sig_digits > 0 || d != 0) {
                if (sig_digits < 15) {
                    mant = mant * 10ULL + d;
                    sig_digits++;
                    frac_digits++;
                } else {
                    need_fallback = true;
                    break;
                }
            } else {
                frac_digits++;
            }
            if (frac_digits > 22) {
                need_fallback = true;
                break;
            }
            ++p;
        }
    }

    if (!need_fallback && p < end && (*p == 'e' || *p == 'E')) {
        need_fallback = true;
    }

    if (CAWK_LIKELY(!need_fallback)) {
        double val = (double)mant;
        if (frac_digits > 0 && mant != 0) {
            val /= POW10_EXACT[frac_digits];
        }
        if (neg) {
            val = -val;
        }
        if (out_full_match != nullptr) {
            const char *q = p;
            while (q < end && is_awk_space(*q)) {
                ++q;
            }
            *out_full_match = (q == end);
        }
        return val;
    }

    // Fallback to stack-buffered strtod for exponents or >15 significant digits.
    // Note: num_start is guaranteed to start with optional +/- then digit or .digit,
    // and NOT 0x/0X, so libc strtod cannot parse hex floats or inf/nan here.
    size_t rem = (size_t)(end - num_start);
    char stack_buf[256];
    char *buf = stack_buf;
    if (CAWK_UNLIKELY(rem >= sizeof(stack_buf))) {
        buf = (char *)malloc(rem + 1);
        if (CAWK_UNLIKELY(buf == nullptr)) {
            if (out_full_match != nullptr) {
                *out_full_match = false;
            }
            return 0.0;
        }
    }
    memcpy(buf, num_start, rem);
    buf[rem] = '\0';

    char *endp = nullptr;
    double d = strtod(buf, &endp);

    if (out_full_match != nullptr) {
        const char *q = endp;
        const char *bend = buf + rem;
        while (q < bend && is_awk_space(*q)) {
            ++q;
        }
        *out_full_match = (endp > buf && q == bend && isfinite(d));
    }

    if (CAWK_UNLIKELY(buf != stack_buf)) {
        free(buf);
    }
    return d;
}

bool cawk_str_is_numeric(const char *s, size_t len, double *out_num) {
    bool full = false;
    double d = cawk_fast_strtod(s, len, &full);
    if (full && out_num != nullptr) {
        *out_num = d;
    }
    return full;
}

double cawk_val_to_num(const cawk_val_t *v) {
    if ((v->flags & CAWK_V_NUM) != 0) {
        return v->num;
    }
    if ((v->flags & CAWK_V_STR) != 0) {
        if ((v->flags & CAWK_V_BORROWED) != 0) {
            return cawk_fast_strtod(v->s.slice_ptr, v->slice_len, nullptr);
        }
        if (v->s.str != nullptr) {
            return cawk_fast_strtod(v->s.str->data, v->s.str->len, nullptr);
        }
    }
    return 0.0;
}

// Validate user-controlled OFMT/CONVFMT format string before passing to snprintf(..., double).
// Prevents format-string vulnerabilities (%s/%n/%p/%*/$ or multiple specifiers).
static const char *sanitize_num_fmt(const char *fmt) {
    if (fmt == nullptr || fmt[0] == '\0') {
        return "%.6g";
    }
    size_t len = 0;
    int spec_count = 0;
    const char *p = fmt;
    while (*p != '\0') {
        if (++len > 256) {
            return "%.6g";
        }
        if (*p != '%') {
            ++p;
            continue;
        }
        ++p;
        if (*p == '%') {
            ++p;
            continue;
        }
        if (++spec_count > 1) {
            return "%.6g";
        }
        // Optional flags
        while (*p == '-' || *p == '+' || *p == ' ' || *p == '#' || *p == '0') {
            ++p;
        }
        // Optional width (digits only, capped)
        int width = 0;
        while (*p >= '0' && *p <= '9') {
            width = width * 10 + (*p - '0');
            if (width > 1000) {
                return "%.6g";
            }
            ++p;
        }
        // Optional .precision (digits only, capped)
        if (*p == '.') {
            ++p;
            int prec = 0;
            while (*p >= '0' && *p <= '9') {
                prec = prec * 10 + (*p - '0');
                if (prec > 1000) {
                    return "%.6g";
                }
                ++p;
            }
        }
        // Must end with a standard double conversion specifier
        switch (*p) {
        case 'e':
        case 'E':
        case 'f':
        case 'F':
        case 'g':
        case 'G':
        case 'a':
        case 'A':
            ++p;
            break;
        default:
            return "%.6g";
        }
    }
    return spec_count == 1 ? fmt : "%.6g";
}

void cawk_fmt_num(cawk_buf_t *dst, double d, const char *fmt) {
    if (d == 0.0) {
        d = 0.0; // Normalize -0.0 to +0.0 per POSIX/onetrueawk
    }
    if (isfinite(d) && fabs(d) < 1e15) {
        int64_t iv = (int64_t)d;
        if ((double)iv == d) {
            (void)cawk_buf_append_i64(dst, iv);
            return;
        }
    }
    const char *f = sanitize_num_fmt(fmt);
    char tmp[128];
    int n = snprintf(tmp, sizeof(tmp), f, d);
    if (n <= 0) {
        return;
    }
    if ((size_t)n < sizeof(tmp)) {
        (void)cawk_buf_append(dst, tmp, (size_t)n);
        return;
    }
    size_t un = (size_t)n;
    if (!cawk_buf_reserve(dst, un)) {
        return;
    }
    (void)snprintf(dst->data + dst->len, un + 1, f, d);
    dst->len += un;
    dst->data[dst->len] = '\0';
}

static const char *fmt_num_to_stack(char buf[128], double d, const char *fmt, size_t *out_len,
                                    cawk_buf_t *fallback) {
    if (d == 0.0) {
        d = 0.0; // Normalize -0.0 to +0.0 per POSIX/onetrueawk
    }
    if (isfinite(d) && fabs(d) < 1e15) {
        int64_t iv = (int64_t)d;
        if ((double)iv == d) {
            size_t n = fmt_i64_raw(buf, iv);
            buf[n] = '\0';
            *out_len = n;
            return buf;
        }
    }
    const char *f = sanitize_num_fmt(fmt);
    int n = snprintf(buf, 128, f, d);
    if (n <= 0) {
        *out_len = 0;
        return "";
    }
    if ((size_t)n < 128) {
        *out_len = (size_t)n;
        return buf;
    }
    fallback->len = 0;
    cawk_fmt_num(fallback, d, f);
    *out_len = fallback->len;
    return fallback->data != nullptr ? fallback->data : "";
}

const char *cawk_val_to_str_view(const cawk_val_t *v, const char *convfmt, cawk_buf_t *tmp,
                                 size_t *out_len) {
    if ((v->flags & CAWK_V_STR) != 0) {
        if ((v->flags & CAWK_V_BORROWED) != 0) {
            *out_len = v->slice_len;
            return v->s.slice_ptr != nullptr ? v->s.slice_ptr : "";
        }
        if (v->s.str != nullptr) {
            *out_len = v->s.str->len;
            return v->s.str->data;
        }
        *out_len = 0;
        return "";
    }
    if ((v->flags & CAWK_V_NUM) != 0) {
        tmp->len = 0;
        cawk_fmt_num(tmp, v->num, convfmt);
        *out_len = tmp->len;
        return tmp->data != nullptr ? tmp->data : "";
    }
    *out_len = 0;
    return "";
}

cawk_str_t *cawk_val_to_str_owned(const cawk_val_t *v, const char *convfmt) {
    if ((v->flags & CAWK_V_STR) != 0) {
        if ((v->flags & CAWK_V_BORROWED) != 0) {
            cawk_str_t *ns = cawk_str_new(v->s.slice_ptr != nullptr ? v->s.slice_ptr : "",
                                          v->slice_len);
            return ns != nullptr ? ns : cawk_str_empty();
        }
        return v->s.str != nullptr ? cawk_str_retain(v->s.str) : cawk_str_empty();
    }
    if ((v->flags & CAWK_V_NUM) != 0) {
        char stack[128];
        cawk_buf_t fb;
        cawk_buf_init(&fb);
        size_t len = 0;
        const char *p = fmt_num_to_stack(stack, v->num, convfmt, &len, &fb);
        cawk_str_t *ns = cawk_str_new(p, len);
        cawk_buf_destroy(&fb);
        return ns != nullptr ? ns : cawk_str_empty();
    }
    return cawk_str_empty();
}

bool cawk_val_truthy(const cawk_val_t *v) {
    if (v->flags == CAWK_V_UNINIT) {
        return false;
    }
    if ((v->flags & CAWK_V_NUM) != 0) {
        return v->num != 0.0;
    }
    if ((v->flags & CAWK_V_STRNUM) != 0) {
        return cawk_val_to_num(v) != 0.0;
    }
    if ((v->flags & CAWK_V_STR) != 0) {
        if ((v->flags & CAWK_V_BORROWED) != 0) {
            return v->slice_len != 0;
        }
        return v->s.str != nullptr && v->s.str->len != 0;
    }
    return false;
}

CAWK_INLINE bool val_is_numeric_operand(const cawk_val_t *v) {
    return v->flags == CAWK_V_UNINIT || (v->flags & (CAWK_V_NUM | CAWK_V_STRNUM)) != 0;
}

int cawk_val_cmp(const cawk_val_t *a, const cawk_val_t *b, const char *convfmt) {
    if (val_is_numeric_operand(a) && val_is_numeric_operand(b)) {
        double da = cawk_val_to_num(a);
        double db = cawk_val_to_num(b);
        if (da < db) {
            return -1;
        }
        if (da > db) {
            return 1;
        }
        if (da == db) {
            return 0;
        }
        // NaN ordering fallback
        return isnan(da) ? (isnan(db) ? 0 : 1) : -1;
    }

    char stack_a[128];
    char stack_b[128];
    cawk_buf_t fba;
    cawk_buf_t fbb;
    cawk_buf_init(&fba);
    cawk_buf_init(&fbb);

    const char *sa = "";
    size_t la = 0;
    if ((a->flags & CAWK_V_STR) != 0) {
        if ((a->flags & CAWK_V_BORROWED) != 0) {
            sa = a->s.slice_ptr != nullptr ? a->s.slice_ptr : "";
            la = a->slice_len;
        } else if (a->s.str != nullptr) {
            sa = a->s.str->data;
            la = a->s.str->len;
        }
    } else if ((a->flags & CAWK_V_NUM) != 0) {
        sa = fmt_num_to_stack(stack_a, a->num, convfmt, &la, &fba);
    }

    const char *sb = "";
    size_t lb = 0;
    if ((b->flags & CAWK_V_STR) != 0) {
        if ((b->flags & CAWK_V_BORROWED) != 0) {
            sb = b->s.slice_ptr != nullptr ? b->s.slice_ptr : "";
            lb = b->slice_len;
        } else if (b->s.str != nullptr) {
            sb = b->s.str->data;
            lb = b->s.str->len;
        }
    } else if ((b->flags & CAWK_V_NUM) != 0) {
        sb = fmt_num_to_stack(stack_b, b->num, convfmt, &lb, &fbb);
    }

    size_t minl = la < lb ? la : lb;
    int r = minl > 0 ? memcmp(sa, sb, minl) : 0;

    if (CAWK_UNLIKELY(fba.data != nullptr)) {
        cawk_buf_destroy(&fba);
    }
    if (CAWK_UNLIKELY(fbb.data != nullptr)) {
        cawk_buf_destroy(&fbb);
    }

    if (r != 0) {
        return r < 0 ? -1 : 1;
    }
    return (la > lb) - (la < lb);
}

// ============================================================================
// Robin-Hood Open-Addressed Associative Array (Backward-Shift Deletion)
// ============================================================================

void cawk_array_init(cawk_array_t *a) {
    a->slots = nullptr;
    a->cap = 0;
    a->len = 0;
    a->mask = 0;
}

void cawk_array_clear(cawk_array_t *a) {
    if (a->slots == nullptr || a->len == 0) {
        a->len = 0;
        return;
    }
    for (uint32_t i = 0; i < a->cap; ++i) {
        cawk_arr_slot_t *s = &a->slots[i];
        if (s->key != nullptr) {
            cawk_str_release(s->key);
            cawk_val_release(&s->val);
            s->key = nullptr;
            s->hash = 0;
            s->dist = 0;
        }
    }
    a->len = 0;
}

void cawk_array_destroy(cawk_array_t *a) {
    cawk_array_clear(a);
    free(a->slots);
    a->slots = nullptr;
    a->cap = 0;
    a->mask = 0;
}

CAWK_INLINE bool arr_slot_eq(const cawk_arr_slot_t *s, uint64_t h, const char *key, size_t klen) {
    return s->hash == h && s->key->len == klen &&
           (klen == 0 || memcmp(s->key->data, key, klen) == 0);
}

static cawk_arr_slot_t *arr_find_slot(const cawk_array_t *a, uint64_t h, const char *key,
                                      size_t klen) {
    if (a->len == 0) {
        return nullptr;
    }
    uint32_t idx = (uint32_t)h & a->mask;
    uint32_t dist = 0;
    for (;;) {
        cawk_arr_slot_t *s = &a->slots[idx];
        if (s->key == nullptr || dist > s->dist) {
            return nullptr;
        }
        if (arr_slot_eq(s, h, key, klen)) {
            return s;
        }
        idx = (idx + 1u) & a->mask;
        ++dist;
    }
}

static bool arr_grow(cawk_array_t *a) {
    uint32_t new_cap = a->cap == 0 ? 16u : (a->cap << 1);
    if (CAWK_UNLIKELY(new_cap == 0)) {
        return false;
    }
    cawk_arr_slot_t *new_slots = (cawk_arr_slot_t *)calloc(new_cap, sizeof(cawk_arr_slot_t));
    if (CAWK_UNLIKELY(new_slots == nullptr)) {
        return false;
    }
    uint32_t new_mask = new_cap - 1u;

    if (a->slots != nullptr) {
        for (uint32_t i = 0; i < a->cap; ++i) {
            if (a->slots[i].key == nullptr) {
                continue;
            }
            cawk_arr_slot_t cur = a->slots[i];
            cur.dist = 0;
            uint32_t idx = (uint32_t)cur.hash & new_mask;
            for (;;) {
                cawk_arr_slot_t *dst = &new_slots[idx];
                if (dst->key == nullptr) {
                    *dst = cur;
                    break;
                }
                if (cur.dist > dst->dist) {
                    cawk_arr_slot_t tmp = *dst;
                    *dst = cur;
                    cur = tmp;
                }
                cur.dist++;
                idx = (idx + 1u) & new_mask;
            }
        }
        free(a->slots);
    }

    a->slots = new_slots;
    a->cap = new_cap;
    a->mask = new_mask;
    return true;
}

bool cawk_array_has(const cawk_array_t *a, const char *key, size_t klen) {
    if (a->len == 0) {
        return false;
    }
    uint64_t h = cawk_hash_bytes(key, klen);
    return arr_find_slot(a, h, key, klen) != nullptr;
}

cawk_val_t *cawk_array_get_existing(cawk_array_t *a, const char *key, size_t klen) {
    if (a->len == 0) {
        return nullptr;
    }
    uint64_t h = cawk_hash_bytes(key, klen);
    cawk_arr_slot_t *s = arr_find_slot(a, h, key, klen);
    return s != nullptr ? &s->val : nullptr;
}

cawk_val_t *cawk_array_get_or_insert(cawk_array_t *a, const char *key, size_t klen) {
    uint64_t h = cawk_hash_bytes(key, klen);
    cawk_arr_slot_t *existing = arr_find_slot(a, h, key, klen);
    if (existing != nullptr) {
        return &existing->val;
    }

    if (a->cap == 0 || (uint64_t)(a->len + 1u) * 4ULL > (uint64_t)a->cap * 3ULL) {
        if (CAWK_UNLIKELY(!arr_grow(a))) {
            return nullptr;
        }
    }

    cawk_str_t *owned_key = cawk_str_new(key, klen);
    if (CAWK_UNLIKELY(owned_key == nullptr)) {
        return nullptr;
    }

    cawk_arr_slot_t cur = {
        .key = owned_key,
        .hash = h,
        .dist = 0,
        .val = cawk_val_uninit(),
    };

    uint32_t idx = (uint32_t)h & a->mask;
    uint32_t placed_idx = UINT32_MAX;
    for (;;) {
        cawk_arr_slot_t *s = &a->slots[idx];
        if (s->key == nullptr) {
            *s = cur;
            if (placed_idx == UINT32_MAX) {
                placed_idx = idx;
            }
            a->len++;
            return &a->slots[placed_idx].val;
        }
        if (cur.dist > s->dist) {
            cawk_arr_slot_t tmp = *s;
            *s = cur;
            if (placed_idx == UINT32_MAX) {
                placed_idx = idx;
            }
            cur = tmp;
        }
        cur.dist++;
        idx = (idx + 1u) & a->mask;
    }
}

void cawk_array_delete(cawk_array_t *a, const char *key, size_t klen) {
    if (a->len == 0) {
        return;
    }
    uint64_t h = cawk_hash_bytes(key, klen);
    uint32_t idx = (uint32_t)h & a->mask;
    uint32_t dist = 0;

    for (;;) {
        cawk_arr_slot_t *s = &a->slots[idx];
        if (s->key == nullptr || dist > s->dist) {
            return;
        }
        if (arr_slot_eq(s, h, key, klen)) {
            break;
        }
        idx = (idx + 1u) & a->mask;
        ++dist;
    }

    cawk_str_release(a->slots[idx].key);
    cawk_val_release(&a->slots[idx].val);
    a->len--;

    // Backward-shift deletion preserves Robin-Hood probe distances with zero tombstones
    for (;;) {
        uint32_t next = (idx + 1u) & a->mask;
        cawk_arr_slot_t *ns = &a->slots[next];
        if (ns->key == nullptr || ns->dist == 0) {
            a->slots[idx].key = nullptr;
            a->slots[idx].hash = 0;
            a->slots[idx].dist = 0;
            a->slots[idx].val = cawk_val_uninit();
            break;
        }
        a->slots[idx] = *ns;
        a->slots[idx].dist--;
        idx = next;
    }
}
