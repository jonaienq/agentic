#include "cjsonl.h"

#include <math.h>
#include <pthread.h>
#include <regex.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(AGENTIC_HAVE_PCRE2) && AGENTIC_HAVE_PCRE2
#include <pcre2.h>
#if defined(AGENTIC_PCRE2_DLOPEN) && AGENTIC_PCRE2_DLOPEN
#include <dlfcn.h>
#endif
#endif

#if defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__x86_64__)
#include <immintrin.h>
#endif

#if defined(__x86_64__)
#if defined(__AVX512F__) && defined(__AVX512BW__)
#define CJSONL_X86_STATIC_AVX512 1
#define CJSONL_TARGET_AVX512
#elif defined(__AVX2__)
#define CJSONL_X86_STATIC_AVX2 1
#define CJSONL_TARGET_AVX2
#else
#define CJSONL_X86_DISPATCH 1
#define CJSONL_TARGET_AVX2 __attribute__((target("avx2,popcnt"), noinline))
#define CJSONL_TARGET_AVX512 __attribute__((target("avx512f,avx512bw,popcnt"), noinline))

enum : uint32_t {
    CJSONL_X86_INIT = 1u << 0,
    CJSONL_X86_AVX2 = 1u << 1,
    CJSONL_X86_AVX512BW = 1u << 2,
};

static _Atomic uint32_t g_cjsonl_x86_caps = 0;

static inline void cjsonl_cpuid(uint32_t leaf, uint32_t subleaf, uint32_t *eax, uint32_t *ebx,
                                uint32_t *ecx, uint32_t *edx) {
    __asm__ volatile("cpuid"
                     : "=a"(*eax), "=b"(*ebx), "=c"(*ecx), "=d"(*edx)
                     : "a"(leaf), "c"(subleaf));
}

static inline uint64_t cjsonl_xgetbv0(void) {
    uint32_t eax = 0;
    uint32_t edx = 0;
    __asm__ volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0u));
    return ((uint64_t)edx << 32) | eax;
}

static uint32_t cjsonl_x86_detect_caps(void) {
    uint32_t c = atomic_load_explicit(&g_cjsonl_x86_caps, memory_order_relaxed);
    if (AG_LIKELY(c != 0u)) {
        return c;
    }
    uint32_t caps = CJSONL_X86_INIT;
    uint32_t eax = 0, ebx = 0, ecx = 0, edx = 0;
    cjsonl_cpuid(0u, 0u, &eax, &ebx, &ecx, &edx);
    if (eax >= 7u) {
        cjsonl_cpuid(1u, 0u, &eax, &ebx, &ecx, &edx);
        bool popcnt = (ecx & (1u << 23)) != 0u;
        bool osxsave = (ecx & (1u << 27)) != 0u;
        bool avx = (ecx & (1u << 28)) != 0u;
        if (popcnt && osxsave && avx) {
            uint64_t xcr0 = cjsonl_xgetbv0();
            bool ymm_ok = (xcr0 & 0x6ULL) == 0x6ULL;
            bool zmm_ok = (xcr0 & 0xE6ULL) == 0xE6ULL;
            cjsonl_cpuid(7u, 0u, &eax, &ebx, &ecx, &edx);
            if (ymm_ok && (ebx & (1u << 5)) != 0u) {
                caps |= CJSONL_X86_AVX2;
            }
            if (zmm_ok && (ebx & (1u << 16)) != 0u && (ebx & (1u << 30)) != 0u) {
                caps |= CJSONL_X86_AVX512BW;
            }
        }
    }
    atomic_store_explicit(&g_cjsonl_x86_caps, caps, memory_order_relaxed);
    return caps;
}
#endif

#if defined(CJSONL_X86_DISPATCH)
static const char *find_byte_sse2(const char *buf, size_t len, uint8_t needle) {
    const uint8_t *p = (const uint8_t *)buf;
    const uint8_t *end = p + len;
    __m128i vn = _mm_set1_epi8((char)needle);
    while (p + 16 <= end) {
        __m128i v = _mm_loadu_si128((const __m128i *)(const void *)p);
        uint32_t m = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(v, vn));
        if (m != 0u) {
            return (const char *)(p + (unsigned)__builtin_ctz(m));
        }
        p += 16;
    }
    while (p < end) {
        if (*p == needle) {
            return (const char *)p;
        }
        ++p;
    }
    return nullptr;
}
#endif

#if defined(CJSONL_X86_DISPATCH) || defined(CJSONL_X86_STATIC_AVX2)
CJSONL_TARGET_AVX2 static const char *find_byte_avx2(const char *buf, size_t len, uint8_t needle) {
    const uint8_t *p = (const uint8_t *)buf;
    const uint8_t *end = p + len;
    __m256i vn = _mm256_set1_epi8((char)needle);
    while (p + 32 <= end) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(const void *)p);
        uint32_t m = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, vn));
        if (m != 0u) {
            return (const char *)(p + (unsigned)__builtin_ctz(m));
        }
        p += 32;
    }
    if (p + 16 <= end) {
        __m128i v = _mm_loadu_si128((const __m128i *)(const void *)p);
        uint32_t m = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(v, _mm256_castsi256_si128(vn)));
        if (m != 0u) {
            return (const char *)(p + (unsigned)__builtin_ctz(m));
        }
        p += 16;
    }
    while (p < end) {
        if (*p == needle) {
            return (const char *)p;
        }
        ++p;
    }
    return nullptr;
}
#endif

#if defined(CJSONL_X86_DISPATCH) || defined(CJSONL_X86_STATIC_AVX512)
CJSONL_TARGET_AVX512 static const char *find_byte_avx512(const char *buf, size_t len,
                                                         uint8_t needle) {
    const uint8_t *p = (const uint8_t *)buf;
    const uint8_t *end = p + len;
    __m512i vn = _mm512_set1_epi8((char)needle);
    while (p + 64 <= end) {
        __m512i v = _mm512_loadu_si512((const void *)p);
        uint64_t m = (uint64_t)_mm512_cmpeq_epi8_mask(v, vn);
        if (m != 0ULL) {
            return (const char *)(p + (unsigned)__builtin_ctzll(m));
        }
        p += 64;
    }
    if (p + 32 <= end) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(const void *)p);
        uint32_t m =
            (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, _mm512_castsi512_si256(vn)));
        if (m != 0u) {
            return (const char *)(p + (unsigned)__builtin_ctz(m));
        }
        p += 32;
    }
    if (p + 16 <= end) {
        __m128i v = _mm_loadu_si128((const __m128i *)(const void *)p);
        uint32_t m = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(v, _mm512_castsi512_si128(vn)));
        if (m != 0u) {
            return (const char *)(p + (unsigned)__builtin_ctz(m));
        }
        p += 16;
    }
    while (p < end) {
        if (*p == needle) {
            return (const char *)p;
        }
        ++p;
    }
    return nullptr;
}
#endif
#endif

const char *cjsonl_find_byte(const char *buf, size_t len, uint8_t needle) {
    if (len == 0u) {
        return nullptr;
    }
#if defined(__x86_64__)
#if defined(CJSONL_X86_STATIC_AVX512)
    return find_byte_avx512(buf, len, needle);
#elif defined(CJSONL_X86_STATIC_AVX2)
    return find_byte_avx2(buf, len, needle);
#else
    uint32_t caps = cjsonl_x86_detect_caps();
    if (len >= 64u && (caps & CJSONL_X86_AVX512BW) != 0u) {
        return find_byte_avx512(buf, len, needle);
    }
    if (len >= 32u && (caps & CJSONL_X86_AVX2) != 0u) {
        return find_byte_avx2(buf, len, needle);
    }
    return find_byte_sse2(buf, len, needle);
#endif
#else
    return (const char *)memchr(buf, (int)needle, len);
#endif
}

// ---------------------------------------------------------------------------
// Fast inline JSON number parser (exact up to 15 digits, strtod fallback)
// ---------------------------------------------------------------------------

static const double k_pow10[23] = {
    1e0,  1e1,  1e2,  1e3,  1e4,  1e5,  1e6,  1e7,  1e8,  1e9,  1e10, 1e11,
    1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22,
};

bool cjsonl_parse_double(const char *s, size_t len, double *out) {
    if (AG_UNLIKELY(len == 0 || s == nullptr)) return false;
    const char *p = s;
    const char *end = s + len;

    bool neg = false;
    if (*p == '-') {
        neg = true;
        p++;
        if (AG_UNLIKELY(p == end)) return false;
    } else if (AG_UNLIKELY(*p == '+')) {
        p++;
        if (p == end) return false;
    }

    // Ultra-fast branch-minimal path for <= 15 chars (covers 99.99% of JSON numbers)
    if (AG_LIKELY((size_t)(end - p) <= 15u)) {
        uint64_t mant = 0;
        const char *int_start = p;
        while (p < end) {
            unsigned d = (unsigned)(*p - '0');
            if (d >= 10u) break;
            mant = mant * 10u + d;
            p++;
        }
        if (AG_LIKELY(p == end)) {
            if (AG_UNLIKELY(p == int_start)) return false;
            double v = (double)mant;
            *out = neg ? -v : v;
            return true;
        }
        if (AG_LIKELY(*p == '.')) {
            p++;
            const char *frac_start = p;
            while (p < end) {
                unsigned d = (unsigned)(*p - '0');
                if (d >= 10u) break;
                mant = mant * 10u + d;
                p++;
            }
            if (AG_LIKELY(p == end && (p != frac_start || frac_start - 1 != int_start))) {
                size_t frac_digits = (size_t)(p - frac_start);
                double v = (double)mant;
                if (frac_digits > 0u) {
                    v /= k_pow10[frac_digits];
                }
                *out = neg ? -v : v;
                return true;
            }
        }
    }

    // General path (> 15 chars or scientific notation)
    p = s;
    neg = false;
    if (*p == '-') {
        neg = true;
        p++;
    } else if (*p == '+') {
        p++;
    }

    uint64_t mant = 0;
    uint32_t digits = 0;
    uint32_t int_digits = 0;
    while (p < end && (unsigned)(*p - '0') < 10u) {
        if (digits < 15u) {
            mant = mant * 10u + (uint64_t)(*p - '0');
        }
        digits++;
        int_digits++;
        p++;
    }

    uint32_t frac_digits = 0;
    if (p < end && *p == '.') {
        p++;
        while (p < end && (unsigned)(*p - '0') < 10u) {
            if (digits < 15u) {
                mant = mant * 10u + (uint64_t)(*p - '0');
                frac_digits++;
            }
            digits++;
            p++;
        }
    }

    if (digits == 0) return false;

    if (AG_LIKELY(p == end && digits <= 15u && frac_digits <= 22u)) {
        double v = (double)mant;
        if (frac_digits > 0u) {
            v /= k_pow10[frac_digits];
        }
        *out = neg ? -v : v;
        return true;
    }

    // Fallback to strtod for exponents or >15 digits (heap fallback lifts 128-char cap)
    if (int_digits == 0 && frac_digits == 0) return false;
    if (p < end && *p != 'e' && *p != 'E') return false;
    char stack_tmp[128];
    char *tmp = stack_tmp;
    if (AG_UNLIKELY(len >= sizeof(stack_tmp))) {
        size_t alloc_len = 0;
        if (ckd_add(&alloc_len, len, 1u)) return false;
        tmp = (char *)malloc(alloc_len);
        if (tmp == nullptr) return false;
    }
    memcpy(tmp, s, len);
    tmp[len] = '\0';
    char *ep = nullptr;
    double v = strtod(tmp, &ep);
    bool ok = (ep == tmp + len) && isfinite(v);
    if (AG_UNLIKELY(tmp != stack_tmp)) {
        free(tmp);
    }
    if (!ok) return false;
    *out = v;
    return true;
}

// ---------------------------------------------------------------------------
// Fast ISO-8601 + Unix epoch (s/ms/us/ns) timestamp parser -> int64_t ns
// ---------------------------------------------------------------------------

AG_INLINE int64_t days_from_civil(int64_t y, unsigned m, unsigned d) {
    y -= (m <= 2u) ? 1 : 0;
    int64_t era = (y >= 0 ? y : y - 399) / 400;
    unsigned yoe = (unsigned)(y - era * 400);
    unsigned mp = (m > 2u) ? (m - 3u) : (m + 9u);
    unsigned doy = (153u * mp + 2u) / 5u + d - 1u;
    unsigned doe = yoe * 365u + yoe / 4u - yoe / 100u + doy;
    return era * 146097 + (int64_t)doe - 719468;
}

AG_INLINE bool parse_udigits(const char *p, size_t n, uint32_t *out) {
    uint32_t v = 0;
    for (size_t i = 0; i < n; ++i) {
        unsigned d = (unsigned)(p[i] - '0');
        if (d >= 10u) return false;
        v = v * 10u + d;
    }
    *out = v;
    return true;
}

static bool parse_iso8601_ns(const char *s, size_t len, int64_t *out_ns) {
    // Minimum: YYYY-MM-DD (10 chars)
    if (len < 10u || s[4] != '-' || s[7] != '-') return false;
    uint32_t year = 0, month = 0, day = 0;
    if (!parse_udigits(s, 4, &year) || !parse_udigits(s + 5, 2, &month) ||
        !parse_udigits(s + 8, 2, &day)) {
        return false;
    }
    if (month < 1u || month > 12u || day < 1u || day > 31u) return false;

    uint32_t hour = 0, min = 0, sec = 0;
    int64_t frac_ns = 0;
    int64_t tz_off_sec = 0;

    size_t pos = 10u;
    if (pos < len) {
        char sep = s[pos];
        if (sep != 'T' && sep != 't' && sep != ' ') return false;
        pos++;
        if (pos + 8u > len || s[pos + 2] != ':' || s[pos + 5] != ':') return false;
        if (!parse_udigits(s + pos, 2, &hour) || !parse_udigits(s + pos + 3, 2, &min) ||
            !parse_udigits(s + pos + 6, 2, &sec)) {
            return false;
        }
        if (hour > 23u || min > 59u || sec > 60u) return false;
        pos += 8u;

        // Optional fractional seconds (.sss...)
        if (pos < len && (s[pos] == '.' || s[pos] == ',')) {
            pos++;
            int64_t scale = 100000000LL;
            size_t fdig = 0;
            while (pos < len && (unsigned)(s[pos] - '0') < 10u) {
                if (scale > 0) {
                    frac_ns += (int64_t)(s[pos] - '0') * scale;
                    scale /= 10;
                }
                fdig++;
                pos++;
            }
            if (fdig == 0) return false;
        }

        // Optional timezone: Z / z / +HH:MM / -HH:MM / +HHMM / -HHMM
        if (pos < len) {
            char tz = s[pos];
            if (tz == 'Z' || tz == 'z') {
                pos++;
            } else if (tz == '+' || tz == '-') {
                int sign = (tz == '+') ? 1 : -1;
                pos++;
                uint32_t tzh = 0, tzm = 0;
                if (pos + 5u <= len && s[pos + 2] == ':') {
                    if (!parse_udigits(s + pos, 2, &tzh) || !parse_udigits(s + pos + 3, 2, &tzm)) {
                        return false;
                    }
                    pos += 5u;
                } else if (pos + 4u <= len) {
                    if (!parse_udigits(s + pos, 2, &tzh) || !parse_udigits(s + pos + 2, 2, &tzm)) {
                        return false;
                    }
                    pos += 4u;
                } else if (pos + 2u <= len) {
                    if (!parse_udigits(s + pos, 2, &tzh)) return false;
                    pos += 2u;
                } else {
                    return false;
                }
                if (tzh > 23u || tzm > 59u) return false;
                tz_off_sec = (int64_t)sign * ((int64_t)tzh * 3600LL + (int64_t)tzm * 60LL);
            } else {
                return false;
            }
        }
    }

    if (pos != len) return false;

    int64_t days = days_from_civil((int64_t)year, month, day);
    int64_t secs = 0;
    if (ckd_mul(&secs, days, 86400LL)) return false;
    int64_t tod = (int64_t)hour * 3600LL + (int64_t)min * 60LL + (int64_t)sec - tz_off_sec;
    if (ckd_add(&secs, secs, tod)) return false;
    int64_t ns = 0;
    if (ckd_mul(&ns, secs, 1000000000LL)) return false;
    if (ckd_add(&ns, ns, frac_ns)) return false;
    *out_ns = ns;
    return true;
}

bool cjsonl_parse_ts_ns(const char *s, size_t len, int64_t *out_ns) {
    if (s == nullptr || len == 0) return false;

    // Trim surrounding quotes if passed a raw JSON string token
    if (len >= 2u && s[0] == '"' && s[len - 1] == '"') {
        s++;
        len -= 2u;
        if (len == 0) return false;
    }

    // ISO-8601 fast check: YYYY-MM-DD...
    if (len >= 10u && s[4] == '-' && s[7] == '-') {
        return parse_iso8601_ns(s, len, out_ns);
    }

    // Numeric Unix epoch: detect exact integer vs float and scale (s / ms / us / ns)
    const char *p = s;
    const char *end = s + len;
    bool neg = false;
    if (*p == '-') {
        neg = true;
        p++;
        if (p == end) return false;
    }

    uint64_t ipart = 0;
    size_t idigits = 0;
    while (p < end && (unsigned)(*p - '0') < 10u) {
        if (idigits < 19u) {
            ipart = ipart * 10u + (uint64_t)(*p - '0');
        }
        idigits++;
        p++;
    }
    if (idigits == 0 || idigits > 19u) return false;

    int64_t frac_ns = 0;
    bool has_frac = false;
    if (p < end && *p == '.') {
        has_frac = true;
        p++;
        int64_t scale = 100000000LL;
        size_t fdig = 0;
        while (p < end && (unsigned)(*p - '0') < 10u) {
            if (scale > 0) {
                frac_ns += (int64_t)(*p - '0') * scale;
                scale /= 10;
            }
            fdig++;
            p++;
        }
        if (fdig == 0) return false;
    }
    if (p != end) return false;

    if (ipart > (uint64_t)INT64_MAX) return false;
    int64_t iv = (int64_t)ipart;

    int64_t ns = 0;
    if (has_frac || iv < 100000000000LL) {
        // Seconds (with optional fractional seconds)
        if (ckd_mul(&ns, iv, 1000000000LL)) return false;
        if (ckd_add(&ns, ns, frac_ns)) return false;
    } else if (iv < 100000000000000LL) {
        // Milliseconds
        if (ckd_mul(&ns, iv, 1000000LL)) return false;
    } else if (iv < 100000000000000000LL) {
        // Microseconds
        if (ckd_mul(&ns, iv, 1000LL)) return false;
    } else {
        // Nanoseconds
        ns = iv;
    }

    *out_ns = neg ? -ns : ns;
    return true;
}

bool cjsonl_extract_ts_raw_and_ns(const cjsonl_cfg_t *cfg, const cjsonl_row_t *row,
                                  const char **raw_out, size_t *raw_len_out, int64_t *out_ns) {
    const cjsonl_val_t *found_v = nullptr;
    if (cfg->ts_slot != CJSONL_INVALID_SLOT) {
        const cjsonl_val_t *v = &row->vals[cfg->ts_slot];
        if ((v->kind == CJSONL_VAL_STRING || v->kind == CJSONL_VAL_NUMBER) &&
            cjsonl_parse_ts_ns(v->raw, v->raw_len, out_ns)) {
            found_v = v;
        }
    } else {
        for (size_t i = 0; i < 4u; ++i) {
            uint16_t sid = cfg->plan.auto_ts_slots[i];
            if (sid == CJSONL_INVALID_SLOT) continue;
            const cjsonl_val_t *v = &row->vals[sid];
            if ((v->kind == CJSONL_VAL_STRING || v->kind == CJSONL_VAL_NUMBER) &&
                cjsonl_parse_ts_ns(v->raw, v->raw_len, out_ns)) {
                found_v = v;
                break;
            }
        }
    }
    if (found_v == nullptr) return false;
    const char *r = found_v->raw;
    size_t rl = found_v->raw_len;
    if (found_v->kind == CJSONL_VAL_STRING && rl >= 2u && r[0] == '"' && r[rl - 1u] == '"') {
        r++;
        rl -= 2u;
    }
    if (raw_out != nullptr) *raw_out = r;
    if (raw_len_out != nullptr) *raw_len_out = rl;
    return true;
}

bool cjsonl_extract_ts_ns(const cjsonl_cfg_t *cfg, const cjsonl_row_t *row, int64_t *out_ns) {
    return cjsonl_extract_ts_raw_and_ns(cfg, row, nullptr, nullptr, out_ns);
}

// ---------------------------------------------------------------------------
// JSON string unescaping (only called when has_escapes == true or TSV/raw)
// ---------------------------------------------------------------------------

static int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static bool parse_hex4(const char *p, uint32_t *out) {
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) {
        int h = hex_val(p[i]);
        if (h < 0) return false;
        v = (v << 4) | (uint32_t)h;
    }
    *out = v;
    return true;
}

static size_t encode_utf8(uint32_t cp, char *dst, size_t rem) {
    if (cp <= 0x7Fu) {
        if (rem < 1u) return 0;
        dst[0] = (char)cp;
        return 1u;
    }
    if (cp <= 0x7FFu) {
        if (rem < 2u) return 0;
        dst[0] = (char)(0xC0u | (cp >> 6));
        dst[1] = (char)(0x80u | (cp & 0x3Fu));
        return 2u;
    }
    if (cp <= 0xFFFFu) {
        if (rem < 3u) return 0;
        dst[0] = (char)(0xE0u | (cp >> 12));
        dst[1] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        dst[2] = (char)(0x80u | (cp & 0x3Fu));
        return 3u;
    }
    if (cp <= 0x10FFFFu) {
        if (rem < 4u) return 0;
        dst[0] = (char)(0xF0u | (cp >> 18));
        dst[1] = (char)(0x80u | ((cp >> 12) & 0x3Fu));
        dst[2] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        dst[3] = (char)(0x80u | (cp & 0x3Fu));
        return 4u;
    }
    return 0;
}

size_t cjsonl_unescape_json_str(const char *src, size_t len, char *dst, size_t dst_cap) {
    size_t out = 0;
    size_t i = 0;
    while (i < len && out < dst_cap) {
        char c = src[i++];
        if (c != '\\' || i >= len) {
            dst[out++] = c;
            continue;
        }
        char e = src[i++];
        switch (e) {
            case '"':
                dst[out++] = '"';
                break;
            case '\\':
                dst[out++] = '\\';
                break;
            case '/':
                dst[out++] = '/';
                break;
            case 'b':
                dst[out++] = '\b';
                break;
            case 'f':
                dst[out++] = '\f';
                break;
            case 'n':
                dst[out++] = '\n';
                break;
            case 'r':
                dst[out++] = '\r';
                break;
            case 't':
                dst[out++] = '\t';
                break;
            case 'u':
                if (i + 4u <= len) {
                    uint32_t cp = 0;
                    if (parse_hex4(src + i, &cp)) {
                        i += 4u;
                        if (cp >= 0xD800u && cp <= 0xDBFFu && i + 6u <= len && src[i] == '\\' &&
                            src[i + 1] == 'u') {
                            uint32_t low = 0;
                            if (parse_hex4(src + i + 2, &low) && low >= 0xDC00u && low <= 0xDFFFu) {
                                i += 6u;
                                cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
                            }
                        }
                        out += encode_utf8(cp, dst + out, dst_cap - out);
                        break;
                    }
                }
                dst[out++] = 'u';
                break;
            default:
                dst[out++] = e;
                break;
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Compiled Field Extraction Trie
// ---------------------------------------------------------------------------

void cjsonl_plan_init(cjsonl_plan_t *plan) {
    memset(plan, 0, sizeof(*plan));
    plan->node_count = 1u;
    plan->nodes[0].first_edge = CJSONL_INVALID_NODE;
    for (size_t i = 0; i < 4u; ++i) {
        plan->auto_ts_slots[i] = CJSONL_INVALID_SLOT;
    }
    for (size_t i = 0; i < CJSONL_MAX_SLOTS; ++i) {
        plan->slot_edge[i] = CJSONL_INVALID_NODE;
    }
    ag_arena_init(&plan->arena, 4096u);
}

void cjsonl_plan_destroy(cjsonl_plan_t *plan) {
    ag_arena_destroy(&plan->arena);
}

static int32_t parse_array_idx(const char *seg, size_t len) {
    if (len == 0 || len > 9u) return -1;
    uint32_t v = 0;
    for (size_t i = 0; i < len; ++i) {
        unsigned d = (unsigned)(seg[i] - '0');
        if (d >= 10u) return -1;
        v = v * 10u + d;
    }
    return (int32_t)v;
}

uint16_t cjsonl_plan_add_path(cjsonl_plan_t *plan, const char *path, bool is_auto_ts) {
    if (path == nullptr || *path == '\0') return CJSONL_INVALID_SLOT;
    if (*path == '.') path++;  // Allow optional leading '.'
    if (*path == '\0') return CJSONL_INVALID_SLOT;

    uint16_t cur_node = 0;
    const char *p = path;
    uint16_t edge_idx = CJSONL_INVALID_NODE;

    while (*p != '\0') {
        const char *dot = strchr(p, '.');
        size_t seg_len = (dot != nullptr) ? (size_t)(dot - p) : strlen(p);
        if (seg_len == 0 || seg_len > UINT16_MAX) return CJSONL_INVALID_SLOT;

        // Search existing edges on cur_node
        uint16_t found = CJSONL_INVALID_NODE;
        for (uint16_t ei = plan->nodes[cur_node].first_edge; ei != CJSONL_INVALID_NODE;
             ei = plan->edges[ei].next_sib) {
            if (plan->edges[ei].key_len == seg_len && memcmp(plan->edges[ei].key, p, seg_len) == 0) {
                found = ei;
                break;
            }
        }

        if (found == CJSONL_INVALID_NODE) {
            if (plan->edge_count >= CJSONL_MAX_NODES) return CJSONL_INVALID_SLOT;
            found = plan->edge_count++;
            char *kcopy = ag_arena_strndup(&plan->arena, p, seg_len);
            if (kcopy == nullptr) return CJSONL_INVALID_SLOT;
            uint8_t fb = (uint8_t)kcopy[0];
            int32_t aidx = parse_array_idx(kcopy, seg_len);

            plan->edges[found] = (cjsonl_trie_edge_t){
                .key = kcopy,
                .key_len = (uint16_t)seg_len,
                .child_node = CJSONL_INVALID_NODE,
                .slot_id = CJSONL_INVALID_SLOT,
                .next_sib = plan->nodes[cur_node].first_edge,
                .array_index = aidx,
                .first_byte = fb,
            };
            plan->nodes[cur_node].first_edge = found;
            plan->nodes[cur_node].first_byte_mask[fb >> 6] |= (1ULL << (fb & 63u));
            if (aidx >= 0) {
                plan->nodes[cur_node].has_array_edge = 1u;
            }
        }

        edge_idx = found;
        if (dot != nullptr && dot[1] != '\0') {
            if (plan->edges[found].child_node == CJSONL_INVALID_NODE) {
                if (plan->node_count >= CJSONL_MAX_NODES) return CJSONL_INVALID_SLOT;
                uint16_t nn = plan->node_count++;
                memset(&plan->nodes[nn], 0, sizeof(plan->nodes[nn]));
                plan->nodes[nn].first_edge = CJSONL_INVALID_NODE;
                plan->edges[found].child_node = nn;
            }
            cur_node = plan->edges[found].child_node;
            p = dot + 1;
        } else {
            break;
        }
    }

    if (edge_idx == CJSONL_INVALID_NODE) return CJSONL_INVALID_SLOT;
    uint16_t sid = plan->edges[edge_idx].slot_id;
    if (sid == CJSONL_INVALID_SLOT) {
        if (plan->slot_count >= CJSONL_MAX_SLOTS) return CJSONL_INVALID_SLOT;
        sid = plan->slot_count++;
        plan->edges[edge_idx].slot_id = sid;
        if (cur_node == 0u) {
            plan->slot_edge[sid] = edge_idx;
        }
    }

    if (is_auto_ts) {
        plan->slot_is_auto_ts[sid] = 1u;
    } else if (plan->slot_is_required[sid] == 0u) {
        plan->slot_is_required[sid] = 1u;
        plan->required_slots++;
    }
    return sid;
}

bool cjsonl_plan_enable_auto_ts(cjsonl_plan_t *plan) {
    static const char *const k_ts_names[4] = {"ts", "timestamp", "time", "@timestamp"};
    plan->auto_ts = true;
    for (size_t i = 0; i < 4u; ++i) {
        uint16_t sid = cjsonl_plan_add_path(plan, k_ts_names[i], true);
        if (sid == CJSONL_INVALID_SLOT) return false;
        plan->auto_ts_slots[i] = sid;
    }
    return true;
}

// ---------------------------------------------------------------------------
// SIMD Zero-DOM JSON Scanner
// ---------------------------------------------------------------------------

AG_INLINE const char *skip_ws(const char *p, const char *end) {
    while (p < end && (unsigned char)*p <= ' ') {
        p++;
    }
    return p;
}

#if defined(__x86_64__)
#if defined(CJSONL_X86_DISPATCH) || defined(CJSONL_X86_STATIC_AVX2)
CJSONL_TARGET_AVX2 static const char *skip_json_string_avx2(const char *p, const char *end,
                                                            bool *has_escapes) {
    bool saw_esc = false;
    const __m256i vq = _mm256_set1_epi8('"');
    const __m256i vb = _mm256_set1_epi8('\\');
    while (p + 32 <= end) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(const void *)p);
        int mask = _mm256_movemask_epi8(
            _mm256_or_si256(_mm256_cmpeq_epi8(v, vq), _mm256_cmpeq_epi8(v, vb)));
        if (mask != 0) {
            unsigned idx = (unsigned)__builtin_ctz((unsigned)mask);
            if (p[idx] == '"') {
                *has_escapes = saw_esc;
                return p + idx + 1;
            }
            saw_esc = true;
            p += idx + 2;
            if (p > end) {
                *has_escapes = saw_esc;
                return end;
            }
            continue;
        }
        p += 32;
    }
    while (p + 16 <= end) {
        __m128i v = _mm_loadu_si128((const __m128i *)(const void *)p);
        int mask = _mm_movemask_epi8(_mm_or_si128(_mm_cmpeq_epi8(v, _mm256_castsi256_si128(vq)),
                                                  _mm_cmpeq_epi8(v, _mm256_castsi256_si128(vb))));
        if (mask != 0) {
            unsigned idx = (unsigned)__builtin_ctz((unsigned)mask);
            if (p[idx] == '"') {
                *has_escapes = saw_esc;
                return p + idx + 1;
            }
            saw_esc = true;
            p += idx + 2;
            if (p > end) {
                *has_escapes = saw_esc;
                return end;
            }
            continue;
        }
        p += 16;
    }
    while (p < end) {
        char c = *p++;
        if (c == '"') {
            *has_escapes = saw_esc;
            return p;
        }
        if (c == '\\') {
            saw_esc = true;
            if (p < end) p++;
        }
    }
    *has_escapes = saw_esc;
    return end;
}
#endif

#if defined(CJSONL_X86_DISPATCH) || defined(CJSONL_X86_STATIC_AVX512)
CJSONL_TARGET_AVX512 static const char *skip_json_string_avx512(const char *p, const char *end,
                                                                bool *has_escapes) {
    bool saw_esc = false;
    const __m512i vq = _mm512_set1_epi8('"');
    const __m512i vb = _mm512_set1_epi8('\\');
    while (p + 64 <= end) {
        __m512i v = _mm512_loadu_si512((const void *)p);
        uint64_t mask = (uint64_t)_mm512_cmpeq_epi8_mask(v, vq) |
                        (uint64_t)_mm512_cmpeq_epi8_mask(v, vb);
        if (mask != 0ULL) {
            unsigned idx = (unsigned)__builtin_ctzll(mask);
            if (p[idx] == '"') {
                *has_escapes = saw_esc;
                return p + idx + 1;
            }
            saw_esc = true;
            p += idx + 2;
            if (p > end) {
                *has_escapes = saw_esc;
                return end;
            }
            continue;
        }
        p += 64;
    }
    while (p + 32 <= end) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(const void *)p);
        int mask = _mm256_movemask_epi8(
            _mm256_or_si256(_mm256_cmpeq_epi8(v, _mm512_castsi512_si256(vq)),
                            _mm256_cmpeq_epi8(v, _mm512_castsi512_si256(vb))));
        if (mask != 0) {
            unsigned idx = (unsigned)__builtin_ctz((unsigned)mask);
            if (p[idx] == '"') {
                *has_escapes = saw_esc;
                return p + idx + 1;
            }
            saw_esc = true;
            p += idx + 2;
            if (p > end) {
                *has_escapes = saw_esc;
                return end;
            }
            continue;
        }
        p += 32;
    }
    while (p + 16 <= end) {
        __m128i v = _mm_loadu_si128((const __m128i *)(const void *)p);
        int mask = _mm_movemask_epi8(_mm_or_si128(_mm_cmpeq_epi8(v, _mm512_castsi512_si128(vq)),
                                                  _mm_cmpeq_epi8(v, _mm512_castsi512_si128(vb))));
        if (mask != 0) {
            unsigned idx = (unsigned)__builtin_ctz((unsigned)mask);
            if (p[idx] == '"') {
                *has_escapes = saw_esc;
                return p + idx + 1;
            }
            saw_esc = true;
            p += idx + 2;
            if (p > end) {
                *has_escapes = saw_esc;
                return end;
            }
            continue;
        }
        p += 16;
    }
    while (p < end) {
        char c = *p++;
        if (c == '"') {
            *has_escapes = saw_esc;
            return p;
        }
        if (c == '\\') {
            saw_esc = true;
            if (p < end) p++;
        }
    }
    *has_escapes = saw_esc;
    return end;
}
#endif
#endif

// p points right after opening '"'. Returns pointer right after closing '"', or end.
AG_INLINE const char *skip_json_string(const char *p, const char *end, bool *has_escapes) {
    bool saw_esc = false;

#if defined(__aarch64__)
    const uint8x16_t vq = vdupq_n_u8('"');
    const uint8x16_t vb = vdupq_n_u8('\\');
    while (p + 16 <= end) {
        uint8x16_t v = vld1q_u8((const uint8_t *)p);
        uint8x16_t eq = vorrq_u8(vceqq_u8(v, vq), vceqq_u8(v, vb));
        uint8x8_t narrow = vshrn_n_u16(vreinterpretq_u16_u8(eq), 4);
        uint64_t mask = vget_lane_u64(vreinterpret_u64_u8(narrow), 0);
        if (mask != 0) {
            unsigned idx = (unsigned)(__builtin_ctzll(mask) >> 2);
            if (p[idx] == '"') {
                *has_escapes = saw_esc;
                return p + idx + 1;
            }
            saw_esc = true;
            p += idx + 2;
            if (p > end) {
                *has_escapes = saw_esc;
                return end;
            }
            continue;
        }
        p += 16;
    }
#elif defined(__x86_64__)
#if defined(CJSONL_X86_STATIC_AVX512)
    if (p + 64 <= end) {
        return skip_json_string_avx512(p, end, has_escapes);
    }
#elif defined(CJSONL_X86_STATIC_AVX2)
    if (p + 32 <= end) {
        return skip_json_string_avx2(p, end, has_escapes);
    }
#else
    if (p + 32 <= end) {
        uint32_t caps = cjsonl_x86_detect_caps();
        if (p + 64 <= end && (caps & CJSONL_X86_AVX512BW) != 0u) {
            return skip_json_string_avx512(p, end, has_escapes);
        }
        if ((caps & CJSONL_X86_AVX2) != 0u) {
            return skip_json_string_avx2(p, end, has_escapes);
        }
    }
#endif
    const __m128i vq = _mm_set1_epi8('"');
    const __m128i vb = _mm_set1_epi8('\\');
    while (p + 16 <= end) {
        __m128i v = _mm_loadu_si128((const __m128i *)(const void *)p);
        int mask = _mm_movemask_epi8(_mm_or_si128(_mm_cmpeq_epi8(v, vq), _mm_cmpeq_epi8(v, vb)));
        if (mask != 0) {
            unsigned idx = (unsigned)__builtin_ctz((unsigned)mask);
            if (p[idx] == '"') {
                *has_escapes = saw_esc;
                return p + idx + 1;
            }
            saw_esc = true;
            p += idx + 2;
            if (p > end) {
                *has_escapes = saw_esc;
                return end;
            }
            continue;
        }
        p += 16;
    }
#endif

    while (p < end) {
        char c = *p++;
        if (c == '"') {
            *has_escapes = saw_esc;
            return p;
        }
        if (c == '\\') {
            saw_esc = true;
            if (p < end) p++;
        }
    }
    *has_escapes = saw_esc;
    return end;
}

#if defined(__x86_64__)
#if defined(CJSONL_X86_DISPATCH)
static const char *skip_json_compound_sse2(const char *p, const char *end, char open_ch,
                                           char close_ch) {
    size_t depth = 1u;
    const __m128i vq = _mm_set1_epi8('"');
    const __m128i vo = _mm_set1_epi8(open_ch);
    const __m128i vc = _mm_set1_epi8(close_ch);

    while (p < end) {
        while (p + 16 <= end) {
            __m128i v = _mm_loadu_si128((const __m128i *)(const void *)p);
            int mask = _mm_movemask_epi8(
                _mm_or_si128(_mm_cmpeq_epi8(v, vq),
                             _mm_or_si128(_mm_cmpeq_epi8(v, vo), _mm_cmpeq_epi8(v, vc))));
            if (mask != 0) {
                unsigned idx = (unsigned)__builtin_ctz((unsigned)mask);
                char ch = p[idx];
                p += idx + 1;
                if (ch == '"') {
                    bool dummy = false;
                    p = skip_json_string(p, end, &dummy);
                } else if (ch == open_ch) {
                    depth++;
                } else {
                    depth--;
                    if (depth == 0) return p;
                }
                goto next_sse2;
            }
            p += 16;
        }
        if (p >= end) break;
        {
            char ch = *p++;
            if (ch == '"') {
                bool dummy = false;
                p = skip_json_string(p, end, &dummy);
            } else if (ch == open_ch) {
                depth++;
            } else if (ch == close_ch) {
                depth--;
                if (depth == 0) return p;
            }
        }
    next_sse2:;
    }
    return end;
}
#endif

#if defined(CJSONL_X86_DISPATCH) || defined(CJSONL_X86_STATIC_AVX2)
CJSONL_TARGET_AVX2 static const char *skip_json_compound_avx2(const char *p, const char *end,
                                                              char open_ch, char close_ch) {
    size_t depth = 1u;
    const __m256i vq = _mm256_set1_epi8('"');
    const __m256i vo = _mm256_set1_epi8(open_ch);
    const __m256i vc = _mm256_set1_epi8(close_ch);

    while (p < end) {
        while (p + 32 <= end) {
            __m256i v = _mm256_loadu_si256((const __m256i *)(const void *)p);
            int mask = _mm256_movemask_epi8(
                _mm256_or_si256(_mm256_cmpeq_epi8(v, vq),
                                _mm256_or_si256(_mm256_cmpeq_epi8(v, vo),
                                                _mm256_cmpeq_epi8(v, vc))));
            if (mask != 0) {
                unsigned idx = (unsigned)__builtin_ctz((unsigned)mask);
                char ch = p[idx];
                p += idx + 1;
                if (ch == '"') {
                    bool dummy = false;
                    p = skip_json_string_avx2(p, end, &dummy);
                } else if (ch == open_ch) {
                    depth++;
                } else {
                    depth--;
                    if (depth == 0) return p;
                }
                goto next_avx2;
            }
            p += 32;
        }
        while (p + 16 <= end) {
            __m128i v = _mm_loadu_si128((const __m128i *)(const void *)p);
            int mask = _mm_movemask_epi8(
                _mm_or_si128(_mm_cmpeq_epi8(v, _mm256_castsi256_si128(vq)),
                             _mm_or_si128(_mm_cmpeq_epi8(v, _mm256_castsi256_si128(vo)),
                                          _mm_cmpeq_epi8(v, _mm256_castsi256_si128(vc)))));
            if (mask != 0) {
                unsigned idx = (unsigned)__builtin_ctz((unsigned)mask);
                char ch = p[idx];
                p += idx + 1;
                if (ch == '"') {
                    bool dummy = false;
                    p = skip_json_string_avx2(p, end, &dummy);
                } else if (ch == open_ch) {
                    depth++;
                } else {
                    depth--;
                    if (depth == 0) return p;
                }
                goto next_avx2;
            }
            p += 16;
        }
        if (p >= end) break;
        {
            char ch = *p++;
            if (ch == '"') {
                bool dummy = false;
                p = skip_json_string_avx2(p, end, &dummy);
            } else if (ch == open_ch) {
                depth++;
            } else if (ch == close_ch) {
                depth--;
                if (depth == 0) return p;
            }
        }
    next_avx2:;
    }
    return end;
}
#endif

#if defined(CJSONL_X86_DISPATCH) || defined(CJSONL_X86_STATIC_AVX512)
CJSONL_TARGET_AVX512 static const char *skip_json_compound_avx512(const char *p, const char *end,
                                                                  char open_ch, char close_ch) {
    size_t depth = 1u;
    const __m512i vq = _mm512_set1_epi8('"');
    const __m512i vo = _mm512_set1_epi8(open_ch);
    const __m512i vc = _mm512_set1_epi8(close_ch);

    while (p < end) {
        while (p + 64 <= end) {
            __m512i v = _mm512_loadu_si512((const void *)p);
            uint64_t mask = (uint64_t)_mm512_cmpeq_epi8_mask(v, vq) |
                            (uint64_t)_mm512_cmpeq_epi8_mask(v, vo) |
                            (uint64_t)_mm512_cmpeq_epi8_mask(v, vc);
            if (mask != 0ULL) {
                unsigned idx = (unsigned)__builtin_ctzll(mask);
                char ch = p[idx];
                p += idx + 1;
                if (ch == '"') {
                    bool dummy = false;
                    p = skip_json_string_avx512(p, end, &dummy);
                } else if (ch == open_ch) {
                    depth++;
                } else {
                    depth--;
                    if (depth == 0) return p;
                }
                goto next_avx512;
            }
            p += 64;
        }
        while (p + 32 <= end) {
            __m256i v = _mm256_loadu_si256((const __m256i *)(const void *)p);
            int mask = _mm256_movemask_epi8(
                _mm256_or_si256(_mm256_cmpeq_epi8(v, _mm512_castsi512_si256(vq)),
                                _mm256_or_si256(_mm256_cmpeq_epi8(v, _mm512_castsi512_si256(vo)),
                                                _mm256_cmpeq_epi8(v, _mm512_castsi512_si256(vc)))));
            if (mask != 0) {
                unsigned idx = (unsigned)__builtin_ctz((unsigned)mask);
                char ch = p[idx];
                p += idx + 1;
                if (ch == '"') {
                    bool dummy = false;
                    p = skip_json_string_avx512(p, end, &dummy);
                } else if (ch == open_ch) {
                    depth++;
                } else {
                    depth--;
                    if (depth == 0) return p;
                }
                goto next_avx512;
            }
            p += 32;
        }
        if (p >= end) break;
        {
            char ch = *p++;
            if (ch == '"') {
                bool dummy = false;
                p = skip_json_string_avx512(p, end, &dummy);
            } else if (ch == open_ch) {
                depth++;
            } else if (ch == close_ch) {
                depth--;
                if (depth == 0) return p;
            }
        }
    next_avx512:;
    }
    return end;
}
#endif
#endif

// p points right after opening '{' or '['. Returns pointer right after matching close_ch, or end.
static const char *skip_json_compound(const char *p, const char *end, char open_ch, char close_ch) {
#if defined(__x86_64__)
#if defined(CJSONL_X86_STATIC_AVX512)
    return skip_json_compound_avx512(p, end, open_ch, close_ch);
#elif defined(CJSONL_X86_STATIC_AVX2)
    return skip_json_compound_avx2(p, end, open_ch, close_ch);
#else
    uint32_t caps = cjsonl_x86_detect_caps();
    if (p + 64 <= end && (caps & CJSONL_X86_AVX512BW) != 0u) {
        return skip_json_compound_avx512(p, end, open_ch, close_ch);
    }
    if (p + 32 <= end && (caps & CJSONL_X86_AVX2) != 0u) {
        return skip_json_compound_avx2(p, end, open_ch, close_ch);
    }
    return skip_json_compound_sse2(p, end, open_ch, close_ch);
#endif
#else
    size_t depth = 1u;

#if defined(__aarch64__)
    const uint8x16_t vq = vdupq_n_u8('"');
    const uint8x16_t vo = vdupq_n_u8((uint8_t)open_ch);
    const uint8x16_t vc = vdupq_n_u8((uint8_t)close_ch);
#endif

    while (p < end) {
#if defined(__aarch64__)
        while (p + 16 <= end) {
            uint8x16_t v = vld1q_u8((const uint8_t *)p);
            uint8x16_t eq = vorrq_u8(vceqq_u8(v, vq), vorrq_u8(vceqq_u8(v, vo), vceqq_u8(v, vc)));
            uint8x8_t narrow = vshrn_n_u16(vreinterpretq_u16_u8(eq), 4);
            uint64_t mask = vget_lane_u64(vreinterpret_u64_u8(narrow), 0);
            if (mask != 0) {
                unsigned idx = (unsigned)(__builtin_ctzll(mask) >> 2);
                char ch = p[idx];
                p += idx + 1;
                if (ch == '"') {
                    bool dummy = false;
                    p = skip_json_string(p, end, &dummy);
                } else if (ch == open_ch) {
                    depth++;
                } else {
                    depth--;
                    if (depth == 0) return p;
                }
                goto continue_loop;
            }
            p += 16;
        }
#endif
        if (p >= end) break;
        {
            char ch = *p++;
            if (ch == '"') {
                bool dummy = false;
                p = skip_json_string(p, end, &dummy);
            } else if (ch == open_ch) {
                depth++;
            } else if (ch == close_ch) {
                depth--;
                if (depth == 0) return p;
            }
        }
#if defined(__aarch64__)
    continue_loop:;
#endif
    }
    return end;
#endif
}

AG_INLINE const char *skip_json_prim(const char *p, const char *end) {
    while (p < end) {
        unsigned char c = (unsigned char)*p;
        if (c <= ' ' || c == ',' || c == '}' || c == ']') break;
        p++;
    }
    return p;
}

static const char *skip_json_value(const char *p, const char *end) {
    if (p >= end) return end;
    char c = *p;
    if (c == '"') {
        bool dummy = false;
        return skip_json_string(p + 1, end, &dummy);
    }
    if (c == '{') {
        return skip_json_compound(p + 1, end, '{', '}');
    }
    if (c == '[') {
        return skip_json_compound(p + 1, end, '[', ']');
    }
    return skip_json_prim(p, end);
}

static const char *capture_json_value(const char *p, const char *end, cjsonl_val_t *out) {
    if (p >= end) {
        out->kind = CJSONL_VAL_MISSING;
        return end;
    }
    const char *start = p;
    char c = *p;
    if (c == '"') {
        bool esc = false;
        const char *q = skip_json_string(p + 1, end, &esc);
        out->raw = start;
        out->raw_len = (uint32_t)(q - start);
        out->kind = CJSONL_VAL_STRING;
        out->has_escapes = esc;
        return q;
    }
    if (c == '{') {
        const char *q = skip_json_compound(p + 1, end, '{', '}');
        out->raw = start;
        out->raw_len = (uint32_t)(q - start);
        out->kind = CJSONL_VAL_OBJECT;
        out->has_escapes = false;
        return q;
    }
    if (c == '[') {
        const char *q = skip_json_compound(p + 1, end, '[', ']');
        out->raw = start;
        out->raw_len = (uint32_t)(q - start);
        out->kind = CJSONL_VAL_ARRAY;
        out->has_escapes = false;
        return q;
    }
    const char *q = skip_json_prim(p, end);
    size_t vlen = (size_t)(q - start);
    out->raw = start;
    out->raw_len = (uint32_t)vlen;
    out->has_escapes = false;
    if ((c >= '0' && c <= '9') || c == '-') {
        out->kind = CJSONL_VAL_NUMBER;
    } else if (vlen == 4u && memcmp(start, "true", 4) == 0) {
        out->kind = CJSONL_VAL_BOOL;
    } else if (vlen == 5u && memcmp(start, "false", 5) == 0) {
        out->kind = CJSONL_VAL_BOOL;
    } else if (vlen == 4u && memcmp(start, "null", 4) == 0) {
        out->kind = CJSONL_VAL_NULL;
    } else {
        out->kind = CJSONL_VAL_MISSING;
    }
    return q;
}

typedef struct {
    const cjsonl_plan_t *plan;
    const cjsonl_cfg_t *filter_cfg;
    cjsonl_row_t *row;
    uint64_t eval_pred_mask;
    uint16_t found_req;
    bool found_ts;
    bool done;
    bool rejected;
} scan_ctx_t;

static bool eval_single_pred(const cjsonl_pred_t *pr, const cjsonl_val_t *v);

AG_INLINE void record_slot(scan_ctx_t *ctx, uint16_t sid, const cjsonl_val_t *val) {
    bool was_missing = (ctx->row->vals[sid].kind == CJSONL_VAL_MISSING);
    ctx->row->vals[sid] = *val;
    if (ctx->filter_cfg != nullptr &&
        (ctx->filter_cfg->pred_slot_mask[sid >> 6] & (1ULL << (sid & 63u))) != 0) {
        const cjsonl_cfg_t *fcfg = ctx->filter_cfg;
        for (size_t i = 0; i < fcfg->pred_count; ++i) {
            if (fcfg->preds[i].slot_id == sid) {
                if (!eval_single_pred(&fcfg->preds[i], val)) {
                    ctx->rejected = true;
                    ctx->done = true;
                    return;
                }
                ctx->eval_pred_mask |= (1ULL << i);
            }
        }
    }
    if (was_missing && val->kind != CJSONL_VAL_MISSING) {
        if (ctx->plan->slot_is_required[sid]) {
            ctx->found_req++;
        }
        if (ctx->plan->slot_is_auto_ts[sid]) {
            ctx->found_ts = true;
        }
        if (ctx->found_req >= ctx->plan->required_slots && ctx->found_ts) {
            ctx->done = true;
        }
    }
}

static const char *scan_container(scan_ctx_t *ctx, uint16_t node_id, const char *p, const char *end,
                                  bool need_end, uint32_t depth);

static const char *scan_object(scan_ctx_t *ctx, uint16_t node_id, const char *p, const char *end,
                               bool need_end, uint32_t depth) {
    // p points right after '{'
    const cjsonl_plan_t *plan = ctx->plan;
    const cjsonl_trie_node_t *node = &plan->nodes[node_id];

    while (p < end) {
        p = skip_ws(p, end);
        if (p >= end) return end;
        if (*p == '}') return p + 1;
        if (*p == ',') {
            p++;
            continue;
        }
        if (*p != '"') return end;  // Malformed object

        const char *kstart = p + 1;
        bool k_esc = false;
        const char *kafter = skip_json_string(kstart, end, &k_esc);
        if (kafter <= kstart || kafter[-1] != '"') return end;
        size_t klen = (size_t)(kafter - kstart - 1);

        p = skip_ws(kafter, end);
        if (p >= end || *p != ':') return end;
        p = skip_ws(p + 1, end);
        if (p >= end) return end;

        // Fast match against trie edges on node
        uint16_t matched_edge = CJSONL_INVALID_NODE;
        if (klen > 0) {
            if (AG_LIKELY(!k_esc)) {
                uint8_t fb = (uint8_t)kstart[0];
                if ((node->first_byte_mask[fb >> 6] & (1ULL << (fb & 63u))) != 0) {
                    for (uint16_t ei = node->first_edge; ei != CJSONL_INVALID_NODE;
                         ei = plan->edges[ei].next_sib) {
                        const cjsonl_trie_edge_t *e = &plan->edges[ei];
                        if (e->key_len == klen && e->first_byte == fb &&
                            memcmp(e->key, kstart, klen) == 0) {
                            matched_edge = ei;
                            break;
                        }
                    }
                }
            } else {
                char ubuf[256];
                size_t ulen = cjsonl_unescape_json_str(kstart, klen, ubuf, sizeof(ubuf));
                if (ulen > 0) {
                    uint8_t fb = (uint8_t)ubuf[0];
                    if ((node->first_byte_mask[fb >> 6] & (1ULL << (fb & 63u))) != 0) {
                        for (uint16_t ei = node->first_edge; ei != CJSONL_INVALID_NODE;
                             ei = plan->edges[ei].next_sib) {
                            const cjsonl_trie_edge_t *e = &plan->edges[ei];
                            if (e->key_len == ulen && e->first_byte == fb &&
                                memcmp(e->key, ubuf, ulen) == 0) {
                                matched_edge = ei;
                                break;
                            }
                        }
                    }
                }
            }
        }

        if (matched_edge == CJSONL_INVALID_NODE) {
            p = skip_json_value(p, end);
        } else {
            const cjsonl_trie_edge_t *e = &plan->edges[matched_edge];
            if (e->child_node != CJSONL_INVALID_NODE && depth < CJSONL_MAX_DEPTH &&
                (*p == '{' || *p == '[')) {
                const char *vstart = p;
                bool want_val = (e->slot_id != CJSONL_INVALID_SLOT);
                char open_c = *p;
                p = scan_container(ctx, e->child_node, p, end, need_end || want_val, depth + 1u);
                if (want_val) {
                    cjsonl_val_t v = {
                        .raw = vstart,
                        .raw_len = (uint32_t)(p - vstart),
                        .kind = (open_c == '{') ? CJSONL_VAL_OBJECT : CJSONL_VAL_ARRAY,
                        .has_escapes = false,
                    };
                    record_slot(ctx, e->slot_id, &v);
                }
            } else if (e->slot_id != CJSONL_INVALID_SLOT) {
                cjsonl_val_t v;
                p = capture_json_value(p, end, &v);
                record_slot(ctx, e->slot_id, &v);
            } else {
                p = skip_json_value(p, end);
            }

            if (ctx->rejected || (ctx->done && !need_end)) return p;
        }
    }
    return end;
}

static const char *scan_array(scan_ctx_t *ctx, uint16_t node_id, const char *p, const char *end,
                              bool need_end, uint32_t depth) {
    // p points right after '['
    const cjsonl_plan_t *plan = ctx->plan;
    const cjsonl_trie_node_t *node = &plan->nodes[node_id];
    if (!node->has_array_edge) {
        return skip_json_compound(p, end, '[', ']');
    }

    int32_t idx = 0;
    while (p < end) {
        p = skip_ws(p, end);
        if (p >= end) return end;
        if (*p == ']') return p + 1;
        if (*p == ',') {
            p++;
            continue;
        }
        if (*p == '}') return end;  // Malformed array

        const char *before = p;
        uint16_t matched_edge = CJSONL_INVALID_NODE;
        for (uint16_t ei = node->first_edge; ei != CJSONL_INVALID_NODE;
             ei = plan->edges[ei].next_sib) {
            if (plan->edges[ei].array_index == idx) {
                matched_edge = ei;
                break;
            }
        }

        if (matched_edge == CJSONL_INVALID_NODE) {
            p = skip_json_value(p, end);
        } else {
            const cjsonl_trie_edge_t *e = &plan->edges[matched_edge];
            if (e->child_node != CJSONL_INVALID_NODE && depth < CJSONL_MAX_DEPTH &&
                (*p == '{' || *p == '[')) {
                const char *vstart = p;
                bool want_val = (e->slot_id != CJSONL_INVALID_SLOT);
                char open_c = *p;
                p = scan_container(ctx, e->child_node, p, end, need_end || want_val, depth + 1u);
                if (want_val) {
                    cjsonl_val_t v = {
                        .raw = vstart,
                        .raw_len = (uint32_t)(p - vstart),
                        .kind = (open_c == '{') ? CJSONL_VAL_OBJECT : CJSONL_VAL_ARRAY,
                        .has_escapes = false,
                    };
                    record_slot(ctx, e->slot_id, &v);
                }
            } else if (e->slot_id != CJSONL_INVALID_SLOT) {
                cjsonl_val_t v;
                p = capture_json_value(p, end, &v);
                record_slot(ctx, e->slot_id, &v);
            } else {
                p = skip_json_value(p, end);
            }

            if (ctx->rejected || (ctx->done && !need_end)) return p;
        }
        if (p <= before) return end;
        idx++;
    }
    return end;
}

static const char *scan_container(scan_ctx_t *ctx, uint16_t node_id, const char *p, const char *end,
                                  bool need_end, uint32_t depth) {
    if (*p == '{') {
        return scan_object(ctx, node_id, p + 1, end, need_end, depth);
    }
    if (*p == '[') {
        return scan_array(ctx, node_id, p + 1, end, need_end, depth);
    }
    return skip_json_value(p, end);
}

// ---------------------------------------------------------------------------
// SIMD Flat Top-Level Object Key Locator (ARM64 NEON / x86_64 AVX-512BW, AVX2, SSE2)
// ---------------------------------------------------------------------------

typedef enum : uint8_t {
    FLAT_KEY_FOUND = 0,
    FLAT_KEY_MISSING = 1,
    FLAT_KEY_FALLBACK = 2,
} flat_key_res_t;

AG_INLINE int verify_flat_candidate(const char *obj_start, const char *blk_start, const char *cand,
                                    const char *end, const char *key, size_t klen,
                                    bool prev_had_bad, uint32_t prev_qparity,
                                    const char **val_out) {
    if (klen > 2u) {
        if (memcmp(cand + 1, key, klen) != 0) return 0;
    } else if (klen == 2u) {
        if (cand[2] != key[1]) return 0;
    }

    const char *after = skip_ws(cand + klen + 2u, end);
    if (after >= end || *after != ':') {
        return 0;
    }

    if (AG_UNLIKELY(prev_had_bad)) {
        return -1;
    }

    uint32_t qpar = prev_qparity;
    for (const char *q = blk_start; q < cand; ++q) {
        char c = *q;
        if (c == '\\' || c == '{' || c == '[' || c == '}') {
            return -1;
        }
        if (c == '"') {
            qpar ^= 1u;
        }
    }
    if ((qpar & 1u) != 0u) {
        return 0;
    }

    const char *pb = cand;
    while (pb > obj_start && (unsigned char)pb[-1] <= ' ') {
        pb--;
    }
    if (pb > obj_start && pb[-1] != ',') {
        return -1;
    }

    *val_out = skip_ws(after + 1, end);
    return 1;
}

AG_INLINE flat_key_res_t find_flat_top_key_tail(const char *obj_start, const char *p,
                                                const char *end, const char *key, size_t klen,
                                                bool any_bad, bool any_bs, uint32_t qpar,
                                                const char **val_out, const char **key_pos_out) {
    char k0 = key[0];
    while (p < end) {
        if (p + klen + 2u <= end && p[0] == '"' && p[1] == k0 && p[klen + 1u] == '"') {
            int r = verify_flat_candidate(obj_start, p, p, end, key, klen, any_bad, qpar, val_out);
            if (r == 1) {
                if (key_pos_out != nullptr) *key_pos_out = p;
                return FLAT_KEY_FOUND;
            }
            if (r < 0) return FLAT_KEY_FALLBACK;
        }
        char c = *p++;
        if (c == '"') {
            qpar ^= 1u;
        } else if (c == '\\') {
            any_bs = true;
            any_bad = true;
        } else if (c == '{' || c == '[' || c == '}') {
            any_bad = true;
        }
    }
    return any_bs ? FLAT_KEY_FALLBACK : FLAT_KEY_MISSING;
}

#if defined(__x86_64__)
#if defined(CJSONL_X86_DISPATCH)
static flat_key_res_t find_flat_top_key_sse2(const char *obj_start, const char *scan_start,
                                             const char *end, const char *key, size_t klen,
                                             const char **val_out, const char **key_pos_out) {
    const char *p = scan_start;
    const __m128i vq = _mm_set1_epi8('"');
    const __m128i vk0 = _mm_set1_epi8(key[0]);
    const __m128i vbs = _mm_set1_epi8('\\');
    const __m128i v20 = _mm_set1_epi8(0x20);
    const __m128i vlb = _mm_set1_epi8('{');
    const __m128i vrb = _mm_set1_epi8('}');

    bool any_bad = false;
    bool any_bs = false;
    uint32_t qpar = 0;

    while ((size_t)(end - p) >= 16u + klen + 1u) {
        __m128i v0 = _mm_loadu_si128((const __m128i *)(const void *)p);
        __m128i v1 = _mm_loadu_si128((const __m128i *)(const void *)(p + 1));
        __m128i v2 = _mm_loadu_si128((const __m128i *)(const void *)(p + klen + 1u));
        __m128i eq_q0 = _mm_cmpeq_epi8(v0, vq);
        __m128i m =
            _mm_and_si128(_mm_and_si128(eq_q0, _mm_cmpeq_epi8(v1, vk0)), _mm_cmpeq_epi8(v2, vq));
        uint32_t mm = (uint32_t)_mm_movemask_epi8(m);
        while (AG_UNLIKELY(mm != 0u)) {
            unsigned idx = (unsigned)__builtin_ctz(mm);
            int r = verify_flat_candidate(obj_start, p, p + idx, end, key, klen, any_bad, qpar,
                                          val_out);
            if (r == 1) {
                if (key_pos_out != nullptr) *key_pos_out = p + idx;
                return FLAT_KEY_FOUND;
            }
            if (r < 0) return FLAT_KEY_FALLBACK;
            mm &= mm - 1u;
        }
        uint32_t qm = (uint32_t)_mm_movemask_epi8(eq_q0);
        qpar ^= (uint32_t)__builtin_popcount(qm) & 1u;
        __m128i eq_bs = _mm_cmpeq_epi8(v0, vbs);
        if (AG_UNLIKELY(_mm_movemask_epi8(eq_bs) != 0)) {
            any_bs = true;
            any_bad = true;
        }
        if (!any_bad) {
            __m128i bad = _mm_or_si128(_mm_cmpeq_epi8(_mm_or_si128(v0, v20), vlb),
                                       _mm_cmpeq_epi8(v0, vrb));
            if (AG_UNLIKELY(_mm_movemask_epi8(bad) != 0)) any_bad = true;
        }
        p += 16;
    }
    return find_flat_top_key_tail(obj_start, p, end, key, klen, any_bad, any_bs, qpar, val_out,
                                  key_pos_out);
}
#endif

#if defined(CJSONL_X86_DISPATCH) || defined(CJSONL_X86_STATIC_AVX2)
CJSONL_TARGET_AVX2 static flat_key_res_t find_flat_top_key_avx2(const char *obj_start,
                                                                const char *scan_start,
                                                                const char *end, const char *key,
                                                                size_t klen, const char **val_out,
                                                                const char **key_pos_out) {
    const char *p = scan_start;
    const __m256i vq = _mm256_set1_epi8('"');
    const __m256i vk0 = _mm256_set1_epi8(key[0]);
    const __m256i vbs = _mm256_set1_epi8('\\');
    const __m256i v20 = _mm256_set1_epi8(0x20);
    const __m256i vlb = _mm256_set1_epi8('{');
    const __m256i vrb = _mm256_set1_epi8('}');

    __m256i v_any_bad = _mm256_setzero_si256();
    __m256i v_any_bs = _mm256_setzero_si256();
    uint32_t qpar = 0;

    while ((size_t)(end - p) >= 32u + klen + 1u) {
        __m256i v0 = _mm256_loadu_si256((const __m256i *)(const void *)p);
        __m256i v1 = _mm256_loadu_si256((const __m256i *)(const void *)(p + 1));
        __m256i v2 = _mm256_loadu_si256((const __m256i *)(const void *)(p + klen + 1u));
        __m256i eq_q0 = _mm256_cmpeq_epi8(v0, vq);
        __m256i m = _mm256_and_si256(_mm256_and_si256(eq_q0, _mm256_cmpeq_epi8(v1, vk0)),
                                     _mm256_cmpeq_epi8(v2, vq));
        uint32_t mm = (uint32_t)_mm256_movemask_epi8(m);
        if (AG_UNLIKELY(mm != 0u)) {
            bool prev_bad = (_mm256_movemask_epi8(v_any_bad) != 0);
            while (mm != 0u) {
                unsigned idx = (unsigned)__builtin_ctz(mm);
                int r = verify_flat_candidate(obj_start, p, p + idx, end, key, klen, prev_bad, qpar,
                                              val_out);
                if (r == 1) {
                    if (key_pos_out != nullptr) *key_pos_out = p + idx;
                    return FLAT_KEY_FOUND;
                }
                if (r < 0) return FLAT_KEY_FALLBACK;
                mm &= mm - 1u;
            }
        }
        uint32_t qm = (uint32_t)_mm256_movemask_epi8(eq_q0);
        qpar ^= (uint32_t)__builtin_popcount(qm) & 1u;
        __m256i eq_bs = _mm256_cmpeq_epi8(v0, vbs);
        v_any_bs = _mm256_or_si256(v_any_bs, eq_bs);
        __m256i bad = _mm256_or_si256(
            eq_bs, _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_or_si256(v0, v20), vlb),
                                   _mm256_cmpeq_epi8(v0, vrb)));
        v_any_bad = _mm256_or_si256(v_any_bad, bad);
        p += 32;
    }
    bool any_bad = (_mm256_movemask_epi8(v_any_bad) != 0);
    bool any_bs = (_mm256_movemask_epi8(v_any_bs) != 0);
    return find_flat_top_key_tail(obj_start, p, end, key, klen, any_bad, any_bs, qpar, val_out,
                                  key_pos_out);
}
#endif

#if defined(CJSONL_X86_DISPATCH) || defined(CJSONL_X86_STATIC_AVX512)
CJSONL_TARGET_AVX512 static flat_key_res_t find_flat_top_key_avx512(
    const char *obj_start, const char *scan_start, const char *end, const char *key, size_t klen,
    const char **val_out, const char **key_pos_out) {
    const char *p = scan_start;
    const __m512i vq = _mm512_set1_epi8('"');
    const __m512i vk0 = _mm512_set1_epi8(key[0]);
    const __m512i vbs = _mm512_set1_epi8('\\');
    const __m512i v20 = _mm512_set1_epi8(0x20);
    const __m512i vlb = _mm512_set1_epi8('{');
    const __m512i vrb = _mm512_set1_epi8('}');

    uint64_t any_bad_m = 0;
    uint64_t any_bs_m = 0;
    uint32_t qpar = 0;

    while ((size_t)(end - p) >= 64u + klen + 1u) {
        __m512i v0 = _mm512_loadu_si512((const void *)p);
        __m512i v1 = _mm512_loadu_si512((const void *)(p + 1));
        __m512i v2 = _mm512_loadu_si512((const void *)(p + klen + 1u));
        uint64_t eq_q0 = (uint64_t)_mm512_cmpeq_epi8_mask(v0, vq);
        uint64_t mm = eq_q0 & (uint64_t)_mm512_cmpeq_epi8_mask(v1, vk0) &
                      (uint64_t)_mm512_cmpeq_epi8_mask(v2, vq);
        while (AG_UNLIKELY(mm != 0ULL)) {
            unsigned idx = (unsigned)__builtin_ctzll(mm);
            int r = verify_flat_candidate(obj_start, p, p + idx, end, key, klen, any_bad_m != 0ULL,
                                          qpar, val_out);
            if (r == 1) {
                if (key_pos_out != nullptr) *key_pos_out = p + idx;
                return FLAT_KEY_FOUND;
            }
            if (r < 0) return FLAT_KEY_FALLBACK;
            mm &= mm - 1ULL;
        }
        qpar ^= (uint32_t)__builtin_popcountll(eq_q0) & 1u;
        uint64_t bs_m = (uint64_t)_mm512_cmpeq_epi8_mask(v0, vbs);
        any_bs_m |= bs_m;
        any_bad_m |= bs_m | (uint64_t)_mm512_cmpeq_epi8_mask(_mm512_or_si512(v0, v20), vlb) |
                     (uint64_t)_mm512_cmpeq_epi8_mask(v0, vrb);
        p += 64;
    }
    return find_flat_top_key_tail(obj_start, p, end, key, klen, any_bad_m != 0ULL,
                                  any_bs_m != 0ULL, qpar, val_out, key_pos_out);
}
#endif
#endif

// Ultra-light SIMD search inside [obj_start, clean_end) where zero '\', '{', '[', '}' is already
// proven. Non-inlined or compact so caller keeps hot registers clean.
static bool find_flat_top_key_clean_prefix(const char *obj_start, const char *clean_end,
                                           const char *full_end, const char *key, size_t klen,
                                           const char **val_out) {
    const char *p = obj_start;
    uint32_t qpar = 0;

#if defined(__aarch64__)
    const uint8x16_t vq = vdupq_n_u8('"');
    const uint8x16_t vk0 = vdupq_n_u8((uint8_t)key[0]);
    uint8x16_t v_qxor = vdupq_n_u8(0);

    while ((size_t)(clean_end - p) >= 16u + klen + 1u) {
        uint8x16_t v0 = vld1q_u8((const uint8_t *)p);
        uint8x16_t v1 = vld1q_u8((const uint8_t *)(p + 1));
        uint8x16_t v2 = vld1q_u8((const uint8_t *)(p + klen + 1u));
        uint8x16_t eq_q0 = vceqq_u8(v0, vq);
        uint8x16_t m = vandq_u8(vandq_u8(eq_q0, vceqq_u8(v1, vk0)), vceqq_u8(v2, vq));
        if (AG_UNLIKELY(vmaxvq_u8(m) != 0u)) {
            uint8x8_t nm = vshrn_n_u16(vreinterpretq_u16_u8(m), 4);
            uint64_t mm = vget_lane_u64(vreinterpret_u64_u8(nm), 0) & 0x1111111111111111ULL;
            uint64_t qx = vgetq_lane_u64(vreinterpretq_u64_u8(v_qxor), 0) ^
                          vgetq_lane_u64(vreinterpretq_u64_u8(v_qxor), 1);
            qx ^= qx >> 32;
            qx ^= qx >> 16;
            qx ^= qx >> 8;
            uint32_t prev_qpar = (uint32_t)(qx & 1u);
            while (mm != 0ULL) {
                unsigned idx = (unsigned)(__builtin_ctzll(mm) >> 2);
                const char *cand = p + idx;
                if ((klen <= 1u || (klen == 2u ? cand[2] == key[1]
                                               : memcmp(cand + 1, key, klen) == 0))) {
                    const char *after = skip_ws(cand + klen + 2u, full_end);
                    if (after < full_end && *after == ':') {
                        uint32_t qp = prev_qpar;
                        for (const char *q = p; q < cand; ++q) {
                            if (*q == '"') qp ^= 1u;
                        }
                        if ((qp & 1u) == 0u) {
                            const char *pb = cand;
                            while (pb > obj_start && (unsigned char)pb[-1] <= ' ') pb--;
                            if (pb == obj_start || pb[-1] == ',') {
                                *val_out = skip_ws(after + 1, full_end);
                                return true;
                            }
                        }
                    }
                }
                mm &= mm - 1ULL;
            }
        }
        v_qxor = veorq_u8(v_qxor, eq_q0);
        p += 16;
    }
    uint64_t qx = vgetq_lane_u64(vreinterpretq_u64_u8(v_qxor), 0) ^
                  vgetq_lane_u64(vreinterpretq_u64_u8(v_qxor), 1);
    qx ^= qx >> 32;
    qx ^= qx >> 16;
    qx ^= qx >> 8;
    qpar = (uint32_t)(qx & 1u);
#endif

    char k0 = key[0];
    while ((size_t)(clean_end - p) >= klen + 2u) {
        if (p[0] == '"' && p[1] == k0 && p[klen + 1u] == '"') {
            if ((klen <= 1u || (klen == 2u ? p[2] == key[1] : memcmp(p + 1, key, klen) == 0))) {
                const char *after = skip_ws(p + klen + 2u, full_end);
                if (after < full_end && *after == ':' && (qpar & 1u) == 0u) {
                    const char *pb = p;
                    while (pb > obj_start && (unsigned char)pb[-1] <= ' ') pb--;
                    if (pb == obj_start || pb[-1] == ',') {
                        *val_out = skip_ws(after + 1, full_end);
                        return true;
                    }
                }
            }
        }
        if (*p++ == '"') qpar ^= 1u;
    }
    return false;
}

AG_INLINE const char *skip_hws(const char *p, const char *end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r')) {
        p++;
    }
    return p;
}

#if defined(__aarch64__)
AG_INLINE uint64_t neon_mask16(uint8x16_t eq) {
    uint8x8_t n = vshrn_n_u16(vreinterpretq_u16_u8(eq), 4);
    return vget_lane_u64(vreinterpret_u64_u8(n), 0) & 0x1111111111111111ULL;
}

AG_INLINE uint32_t neon_qparity(uint8x16_t v_qxor) {
    uint64_t qx = vgetq_lane_u64(vreinterpretq_u64_u8(v_qxor), 0) ^
                  vgetq_lane_u64(vreinterpretq_u64_u8(v_qxor), 1);
    qx ^= qx >> 32;
    qx ^= qx >> 16;
    qx ^= qx >> 8;
    return (uint32_t)(qx & 1u);
}
#endif

// Parse a JSON number directly starting at p (stopping at JSON delimiter ',', '}', ']', or ws).
// Returns true and sets *out and *end_out on valid JSON number; false otherwise.
AG_INLINE bool parse_json_double_inline(const char *p, const char *end, double *out,
                                        const char **end_out) {
    if (AG_UNLIKELY(p >= end)) {
        if (end_out != nullptr) *end_out = p;
        return false;
    }
    const char *start = p;
    bool neg = false;
    if (*p == '-') {
        neg = true;
        p++;
        if (AG_UNLIKELY(p >= end)) {
            if (end_out != nullptr) *end_out = p;
            return false;
        }
    }

    uint64_t mant = 0;
    const char *int_start = p;
    while (p < end) {
        unsigned d = (unsigned)(*p - '0');
        if (d >= 10u) break;
        mant = mant * 10u + d;
        p++;
    }
    size_t int_digits = (size_t)(p - int_start);
    if (AG_LIKELY(int_digits > 0u && int_digits <= 15u)) {
        if (p == end || *p == ',' || *p == '}' || *p == ']' || (unsigned char)*p <= ' ') {
            double v = (double)mant;
            *out = neg ? -v : v;
            if (end_out != nullptr) *end_out = p;
            return true;
        }
        if (AG_LIKELY(*p == '.')) {
            p++;
            const char *frac_start = p;
            while (p < end) {
                unsigned d = (unsigned)(*p - '0');
                if (d >= 10u) break;
                mant = mant * 10u + d;
                p++;
            }
            size_t frac_digits = (size_t)(p - frac_start);
            if (AG_LIKELY(frac_digits > 0u && int_digits + frac_digits <= 15u &&
                          (p == end || *p == ',' || *p == '}' || *p == ']' ||
                           (unsigned char)*p <= ' '))) {
                double v = (double)mant / k_pow10[frac_digits];
                *out = neg ? -v : v;
                if (end_out != nullptr) *end_out = p;
                return true;
            }
        }
    }

    // Fallback: reject non-number tokens quickly, else locate primitive end and use general parser
    if (int_digits == 0u && *start != '-') {
        if (end_out != nullptr) *end_out = start;
        return false;
    }
    const char *q = p;
    while (q < end) {
        unsigned char c = (unsigned char)*q;
        if (c <= ' ' || c == ',' || c == '}' || c == ']') break;
        q++;
    }
    if (end_out != nullptr) *end_out = q;
    return cjsonl_parse_double(start, (size_t)(q - start), out);
}

// Fast 1-pass predicate evaluation directly from raw JSON value token pointer `val_p`.
// Returns 1 = match, 0 = reject, -1 = fallback to capture_json_value + eval_single_pred.
AG_INLINE int eval_num_pred_at_ptr(const cjsonl_pred_t *pr, const char *p, const char *end,
                                   const char **end_out) {
    if (AG_UNLIKELY(p >= end || !pr->rhs_is_i64 || pr->rhs_i64 < 0)) {
        if (end_out != nullptr) *end_out = p;
        return -1;
    }
    unsigned d0 = (unsigned)(*p - '0');
    if (AG_UNLIKELY(d0 >= 10u)) {
        if (end_out != nullptr) *end_out = p;
        return (*p == '-') ? -1 : 0;  // Non-number (string/null/bool/etc.) rejects immediately
    }
    uint64_t uiv = (uint64_t)d0;
    p++;
    size_t ndig = 1u;
    while (p < end) {
        unsigned d = (unsigned)(*p - '0');
        if (d >= 10u) break;
        if (AG_UNLIKELY(ndig >= 15u)) {
            if (end_out != nullptr) *end_out = p;
            return -1;
        }
        uiv = uiv * 10ULL + (uint64_t)d;
        p++;
        ndig++;
    }
    int64_t iv = (int64_t)uiv;

    if (p == end || *p == ',' || *p == '}' || *p == ']' || (unsigned char)*p <= ' ') {
        if (end_out != nullptr) *end_out = p;
        if (pr->op == CJSONL_OP_GE) return iv >= pr->rhs_i64 ? 1 : 0;
        if (pr->op == CJSONL_OP_GT) return iv > pr->rhs_i64 ? 1 : 0;
        if (pr->op == CJSONL_OP_LE) return iv <= pr->rhs_i64 ? 1 : 0;
        return iv < pr->rhs_i64 ? 1 : 0;
    }
    if (AG_LIKELY(*p == '.')) {
        p++;
        const char *fstart = p;
        bool nonzero_frac = false;
        while (p < end) {
            unsigned d = (unsigned)(*p - '0');
            if (d >= 10u) break;
            if (d != 0u) nonzero_frac = true;
            p++;
        }
        if (AG_LIKELY(p > fstart && (p == end || *p == ',' || *p == '}' || *p == ']' ||
                                     (unsigned char)*p <= ' '))) {
            if (end_out != nullptr) *end_out = p;
            if (pr->op == CJSONL_OP_GE) return iv >= pr->rhs_i64 ? 1 : 0;
            if (pr->op == CJSONL_OP_LT) return iv < pr->rhs_i64 ? 1 : 0;
            if (pr->op == CJSONL_OP_GT) {
                return (iv > pr->rhs_i64 || (iv == pr->rhs_i64 && nonzero_frac)) ? 1 : 0;
            }
            return (iv < pr->rhs_i64 || (iv == pr->rhs_i64 && !nonzero_frac)) ? 1 : 0;
        }
    }
    if (end_out != nullptr) *end_out = p;
    return -1;
}

// Single-pass tail scan stopping at '\n' or buf_end
AG_INLINE flat_key_res_t find_key_to_nl_tail(const char *obj_start, const char *p,
                                             const char *buf_end, const char *key, size_t klen,
                                             bool any_bad, bool any_bs, uint32_t qpar,
                                             const char **val_out, const char **kpos_out,
                                             const char **nl_out) {
    char k0 = key[0];
    while (p < buf_end) {
        char c = *p;
        if (c == '\n') {
            *nl_out = p;
            return any_bs ? FLAT_KEY_FALLBACK : FLAT_KEY_MISSING;
        }
        if (c == '"' && p + klen + 2u <= buf_end && p[1] == k0 && p[klen + 1u] == '"') {
            if (klen <= 1u || (klen == 2u ? p[2] == key[1] : memcmp(p + 1, key, klen) == 0)) {
                const char *after = skip_hws(p + klen + 2u, buf_end);
                if (after < buf_end && *after == ':') {
                    if (AG_UNLIKELY(any_bad)) return FLAT_KEY_FALLBACK;
                    if ((qpar & 1u) == 0u) {
                        const char *pb = p;
                        while (pb > obj_start && (unsigned char)pb[-1] <= ' ') pb--;
                        if (pb > obj_start && pb[-1] != ',') return FLAT_KEY_FALLBACK;
                        *val_out = skip_hws(after + 1, buf_end);
                        if (kpos_out != nullptr) *kpos_out = p;
                        return FLAT_KEY_FOUND;
                    }
                }
            }
        }
        p++;
        if (c == '"') {
            qpar ^= 1u;
        } else if (c == '\\') {
            any_bs = true;
            any_bad = true;
        } else if (c == '{' || c == '[' || c == '}') {
            any_bad = true;
        }
    }
    *nl_out = buf_end;
    return any_bs ? FLAT_KEY_FALLBACK : FLAT_KEY_MISSING;
}

#if defined(__x86_64__)
#if defined(CJSONL_X86_DISPATCH)
static flat_key_res_t find_key_to_nl_sse2(const char *obj_start, const char *buf_end,
                                          const char *key, size_t klen, const char **val_out,
                                          const char **kpos_out, const char **nl_out) {
    const char *p = obj_start;
    const __m128i vq = _mm_set1_epi8('"');
    const __m128i vk0 = _mm_set1_epi8(key[0]);
    const __m128i vnl = _mm_set1_epi8('\n');
    const __m128i vbs = _mm_set1_epi8('\\');
    const __m128i v20 = _mm_set1_epi8(0x20);
    const __m128i vlb = _mm_set1_epi8('{');
    const __m128i vrb = _mm_set1_epi8('}');

    bool any_bad = false;
    bool any_bs = false;
    uint32_t qpar = 0;

    while ((size_t)(buf_end - p) >= 16u + klen + 1u) {
        __m128i v0 = _mm_loadu_si128((const __m128i *)(const void *)p);
        __m128i v1 = _mm_loadu_si128((const __m128i *)(const void *)(p + 1));
        __m128i v2 = _mm_loadu_si128((const __m128i *)(const void *)(p + klen + 1u));
        __m128i eq_q0 = _mm_cmpeq_epi8(v0, vq);
        __m128i eq_nl = _mm_cmpeq_epi8(v0, vnl);
        __m128i m =
            _mm_and_si128(_mm_and_si128(eq_q0, _mm_cmpeq_epi8(v1, vk0)), _mm_cmpeq_epi8(v2, vq));
        __m128i eq_bs = _mm_cmpeq_epi8(v0, vbs);
        __m128i bad = _mm_or_si128(
            eq_bs, _mm_or_si128(_mm_cmpeq_epi8(_mm_or_si128(v0, v20), vlb),
                                _mm_cmpeq_epi8(v0, vrb)));
        uint32_t hit = (uint32_t)_mm_movemask_epi8(_mm_or_si128(m, eq_nl));
        if (AG_UNLIKELY(hit != 0u)) {
            uint32_t nlm = (uint32_t)_mm_movemask_epi8(eq_nl);
            uint32_t mm = (uint32_t)_mm_movemask_epi8(m);
            unsigned nl_idx = (nlm != 0u) ? (unsigned)__builtin_ctz(nlm) : 16u;
            if (mm != 0u) {
                uint32_t bm = (uint32_t)_mm_movemask_epi8(bad);
                uint32_t qm = (uint32_t)_mm_movemask_epi8(eq_q0);
                while (mm != 0u) {
                    unsigned idx = (unsigned)__builtin_ctz(mm);
                    if (idx >= nl_idx) break;
                    const char *cand = p + idx;
                    if (klen <= 1u ||
                        (klen == 2u ? cand[2] == key[1] : memcmp(cand + 1, key, klen) == 0)) {
                        const char *after = skip_hws(cand + klen + 2u, buf_end);
                        if (after < buf_end && *after == ':') {
                            uint32_t pfx = (1u << idx) - 1u;
                            if (AG_UNLIKELY(any_bad || (bm & pfx) != 0u)) return FLAT_KEY_FALLBACK;
                            uint32_t qp = qpar ^ ((uint32_t)__builtin_popcount(qm & pfx) & 1u);
                            if ((qp & 1u) == 0u) {
                                const char *pb = cand;
                                while (pb > obj_start && (unsigned char)pb[-1] <= ' ') pb--;
                                if (pb > obj_start && pb[-1] != ',') return FLAT_KEY_FALLBACK;
                                *val_out = skip_hws(after + 1, buf_end);
                                if (kpos_out != nullptr) *kpos_out = cand;
                                return FLAT_KEY_FOUND;
                            }
                        }
                    }
                    mm &= mm - 1u;
                }
            }
            if (nl_idx < 16u) {
                uint32_t pfx = (1u << nl_idx) - 1u;
                uint32_t bsm = (uint32_t)_mm_movemask_epi8(eq_bs);
                if (AG_UNLIKELY(any_bs || (bsm & pfx) != 0u)) return FLAT_KEY_FALLBACK;
                *nl_out = p + nl_idx;
                return FLAT_KEY_MISSING;
            }
        }
        qpar ^= (uint32_t)__builtin_popcount((unsigned)_mm_movemask_epi8(eq_q0)) & 1u;
        if (AG_UNLIKELY(_mm_movemask_epi8(eq_bs) != 0)) any_bs = true;
        if (AG_UNLIKELY(_mm_movemask_epi8(bad) != 0)) any_bad = true;
        p += 16;
    }
    return find_key_to_nl_tail(obj_start, p, buf_end, key, klen, any_bad, any_bs, qpar, val_out,
                               kpos_out, nl_out);
}
#endif

#if defined(CJSONL_X86_DISPATCH) || defined(CJSONL_X86_STATIC_AVX2)
CJSONL_TARGET_AVX2 static flat_key_res_t find_key_to_nl_avx2(const char *obj_start,
                                                             const char *buf_end, const char *key,
                                                             size_t klen, const char **val_out,
                                                             const char **kpos_out,
                                                             const char **nl_out) {
    const char *p = obj_start;
    const __m256i vq = _mm256_set1_epi8('"');
    const __m256i vk0 = _mm256_set1_epi8(key[0]);
    const __m256i vnl = _mm256_set1_epi8('\n');
    const __m256i vbs = _mm256_set1_epi8('\\');
    const __m256i v20 = _mm256_set1_epi8(0x20);
    const __m256i vlb = _mm256_set1_epi8('{');
    const __m256i vrb = _mm256_set1_epi8('}');

    __m256i v_any_bad = _mm256_setzero_si256();
    __m256i v_any_bs = _mm256_setzero_si256();
    uint32_t qpar = 0;

    while ((size_t)(buf_end - p) >= 32u + klen + 1u) {
        __m256i v0 = _mm256_loadu_si256((const __m256i *)(const void *)p);
        __m256i v1 = _mm256_loadu_si256((const __m256i *)(const void *)(p + 1));
        __m256i v2 = _mm256_loadu_si256((const __m256i *)(const void *)(p + klen + 1u));
        __m256i eq_q0 = _mm256_cmpeq_epi8(v0, vq);
        __m256i eq_nl = _mm256_cmpeq_epi8(v0, vnl);
        __m256i m = _mm256_and_si256(_mm256_and_si256(eq_q0, _mm256_cmpeq_epi8(v1, vk0)),
                                     _mm256_cmpeq_epi8(v2, vq));
        __m256i eq_bs = _mm256_cmpeq_epi8(v0, vbs);
        __m256i bad = _mm256_or_si256(
            eq_bs, _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_or_si256(v0, v20), vlb),
                                   _mm256_cmpeq_epi8(v0, vrb)));
        uint32_t hit = (uint32_t)_mm256_movemask_epi8(_mm256_or_si256(m, eq_nl));
        if (AG_UNLIKELY(hit != 0u)) {
            uint32_t nlm = (uint32_t)_mm256_movemask_epi8(eq_nl);
            uint32_t mm = (uint32_t)_mm256_movemask_epi8(m);
            unsigned nl_idx = (nlm != 0u) ? (unsigned)__builtin_ctz(nlm) : 32u;
            if (mm != 0u) {
                uint32_t bm = (uint32_t)_mm256_movemask_epi8(bad);
                uint32_t qm = (uint32_t)_mm256_movemask_epi8(eq_q0);
                bool prev_bad = (_mm256_movemask_epi8(v_any_bad) != 0);
                while (mm != 0u) {
                    unsigned idx = (unsigned)__builtin_ctz(mm);
                    if (idx >= nl_idx) break;
                    const char *cand = p + idx;
                    if (klen <= 1u ||
                        (klen == 2u ? cand[2] == key[1] : memcmp(cand + 1, key, klen) == 0)) {
                        const char *after = skip_hws(cand + klen + 2u, buf_end);
                        if (after < buf_end && *after == ':') {
                            uint32_t pfx = (idx == 0u) ? 0u : ((1u << idx) - 1u);
                            if (AG_UNLIKELY(prev_bad || (bm & pfx) != 0u)) return FLAT_KEY_FALLBACK;
                            uint32_t qp = qpar ^ ((uint32_t)__builtin_popcount(qm & pfx) & 1u);
                            if ((qp & 1u) == 0u) {
                                const char *pb = cand;
                                while (pb > obj_start && (unsigned char)pb[-1] <= ' ') pb--;
                                if (pb > obj_start && pb[-1] != ',') return FLAT_KEY_FALLBACK;
                                *val_out = skip_hws(after + 1, buf_end);
                                if (kpos_out != nullptr) *kpos_out = cand;
                                return FLAT_KEY_FOUND;
                            }
                        }
                    }
                    mm &= mm - 1u;
                }
            }
            if (nl_idx < 32u) {
                uint32_t pfx = (nl_idx == 0u) ? 0u : ((1u << nl_idx) - 1u);
                uint32_t bsm = (uint32_t)_mm256_movemask_epi8(eq_bs);
                if (AG_UNLIKELY(_mm256_movemask_epi8(v_any_bs) != 0 || (bsm & pfx) != 0u)) {
                    return FLAT_KEY_FALLBACK;
                }
                *nl_out = p + nl_idx;
                return FLAT_KEY_MISSING;
            }
        }
        qpar ^= (uint32_t)__builtin_popcount((unsigned)_mm256_movemask_epi8(eq_q0)) & 1u;
        v_any_bs = _mm256_or_si256(v_any_bs, eq_bs);
        v_any_bad = _mm256_or_si256(v_any_bad, bad);
        p += 32;
    }
    bool any_bad = (_mm256_movemask_epi8(v_any_bad) != 0);
    bool any_bs = (_mm256_movemask_epi8(v_any_bs) != 0);
    return find_key_to_nl_tail(obj_start, p, buf_end, key, klen, any_bad, any_bs, qpar, val_out,
                               kpos_out, nl_out);
}
#endif

#if defined(CJSONL_X86_DISPATCH) || defined(CJSONL_X86_STATIC_AVX512)
CJSONL_TARGET_AVX512 static flat_key_res_t find_key_to_nl_avx512(
    const char *obj_start, const char *buf_end, const char *key, size_t klen, const char **val_out,
    const char **kpos_out, const char **nl_out) {
    const char *p = obj_start;
    const __m512i vq = _mm512_set1_epi8('"');
    const __m512i vk0 = _mm512_set1_epi8(key[0]);
    const __m512i vnl = _mm512_set1_epi8('\n');
    const __m512i vbs = _mm512_set1_epi8('\\');
    const __m512i v20 = _mm512_set1_epi8(0x20);
    const __m512i vlb = _mm512_set1_epi8('{');
    const __m512i vrb = _mm512_set1_epi8('}');

    uint64_t any_bad_m = 0;
    uint64_t any_bs_m = 0;
    uint32_t qpar = 0;

    while ((size_t)(buf_end - p) >= 64u + klen + 1u) {
        __m512i v0 = _mm512_loadu_si512((const void *)p);
        __m512i v1 = _mm512_loadu_si512((const void *)(p + 1));
        __m512i v2 = _mm512_loadu_si512((const void *)(p + klen + 1u));
        uint64_t qm = (uint64_t)_mm512_cmpeq_epi8_mask(v0, vq);
        uint64_t nlm = (uint64_t)_mm512_cmpeq_epi8_mask(v0, vnl);
        uint64_t mm = qm & (uint64_t)_mm512_cmpeq_epi8_mask(v1, vk0) &
                      (uint64_t)_mm512_cmpeq_epi8_mask(v2, vq);
        uint64_t bsm = (uint64_t)_mm512_cmpeq_epi8_mask(v0, vbs);
        uint64_t bm = bsm | (uint64_t)_mm512_cmpeq_epi8_mask(_mm512_or_si512(v0, v20), vlb) |
                      (uint64_t)_mm512_cmpeq_epi8_mask(v0, vrb);
        if (AG_UNLIKELY((mm | nlm) != 0ULL)) {
            unsigned nl_idx = (nlm != 0ULL) ? (unsigned)__builtin_ctzll(nlm) : 64u;
            while (mm != 0ULL) {
                unsigned idx = (unsigned)__builtin_ctzll(mm);
                if (idx >= nl_idx) break;
                const char *cand = p + idx;
                if (klen <= 1u ||
                    (klen == 2u ? cand[2] == key[1] : memcmp(cand + 1, key, klen) == 0)) {
                    const char *after = skip_hws(cand + klen + 2u, buf_end);
                    if (after < buf_end && *after == ':') {
                        uint64_t pfx = (idx == 0u) ? 0ULL : ((1ULL << idx) - 1ULL);
                        if (AG_UNLIKELY(any_bad_m != 0ULL || (bm & pfx) != 0ULL)) {
                            return FLAT_KEY_FALLBACK;
                        }
                        uint32_t qp = qpar ^ ((uint32_t)__builtin_popcountll(qm & pfx) & 1u);
                        if ((qp & 1u) == 0u) {
                            const char *pb = cand;
                            while (pb > obj_start && (unsigned char)pb[-1] <= ' ') pb--;
                            if (pb > obj_start && pb[-1] != ',') return FLAT_KEY_FALLBACK;
                            *val_out = skip_hws(after + 1, buf_end);
                            if (kpos_out != nullptr) *kpos_out = cand;
                            return FLAT_KEY_FOUND;
                        }
                    }
                }
                mm &= mm - 1ULL;
            }
            if (nl_idx < 64u) {
                uint64_t pfx = (nl_idx == 0u) ? 0ULL : ((1ULL << nl_idx) - 1ULL);
                if (AG_UNLIKELY(any_bs_m != 0ULL || (bsm & pfx) != 0ULL)) {
                    return FLAT_KEY_FALLBACK;
                }
                *nl_out = p + nl_idx;
                return FLAT_KEY_MISSING;
            }
        }
        qpar ^= (uint32_t)__builtin_popcountll(qm) & 1u;
        any_bs_m |= bsm;
        any_bad_m |= bm;
        p += 64;
    }
    return find_key_to_nl_tail(obj_start, p, buf_end, key, klen, any_bad_m != 0ULL,
                               any_bs_m != 0ULL, qpar, val_out, kpos_out, nl_out);
}
#endif
#endif

// Single-pass top-level key finder that ALSO stops at '\n' (zero double-scanning of prefix!)
AG_INLINE flat_key_res_t find_key_to_nl(const char *obj_start, const char *buf_end,
                                        const char *key, size_t klen, const char **val_out,
                                        const char **kpos_out, const char **nl_out) {
#if defined(__aarch64__)
    const char *p = obj_start;
    const uint8x16_t vq = vdupq_n_u8('"');
    const uint8x16_t vk0 = vdupq_n_u8((uint8_t)key[0]);
    const uint8x16_t vnl = vdupq_n_u8('\n');
    const uint8x16_t vbs = vdupq_n_u8('\\');
    const uint8x16_t v20 = vdupq_n_u8(0x20);
    const uint8x16_t vlb = vdupq_n_u8('{');
    const uint8x16_t vrb = vdupq_n_u8('}');

    uint8x16_t v_any_bad = vdupq_n_u8(0);
    uint8x16_t v_any_bs = vdupq_n_u8(0);
    uint8x16_t v_qxor = vdupq_n_u8(0);

    while ((size_t)(buf_end - p) >= 16u + klen + 1u) {
        uint8x16_t v0 = vld1q_u8((const uint8_t *)p);
        uint8x16_t v1 = vld1q_u8((const uint8_t *)(p + 1));
        uint8x16_t v2 = vld1q_u8((const uint8_t *)(p + klen + 1u));
        uint8x16_t eq_q0 = vceqq_u8(v0, vq);
        uint8x16_t eq_nl = vceqq_u8(v0, vnl);
        uint8x16_t m = vandq_u8(vandq_u8(eq_q0, vceqq_u8(v1, vk0)), vceqq_u8(v2, vq));
        uint8x16_t eq_bs = vceqq_u8(v0, vbs);
        uint8x16_t bad =
            vorrq_u8(eq_bs, vorrq_u8(vceqq_u8(vorrq_u8(v0, v20), vlb), vceqq_u8(v0, vrb)));

        if (AG_UNLIKELY(vmaxvq_u8(vorrq_u8(m, eq_nl)) != 0u)) {
            uint64_t nlm = neon_mask16(eq_nl);
            uint64_t mm = neon_mask16(m);
            unsigned nl_idx = (nlm != 0ULL) ? (unsigned)(__builtin_ctzll(nlm) >> 2) : 16u;
            if (mm != 0ULL) {
                uint64_t bm = neon_mask16(bad);
                uint64_t qm = neon_mask16(eq_q0);
                bool prev_bad = (vmaxvq_u8(v_any_bad) != 0u);
                uint32_t prev_qpar = neon_qparity(v_qxor);
                while (mm != 0ULL) {
                    unsigned idx = (unsigned)(__builtin_ctzll(mm) >> 2);
                    if (idx >= nl_idx) break;
                    const char *cand = p + idx;
                    if (klen <= 1u ||
                        (klen == 2u ? cand[2] == key[1] : memcmp(cand + 1, key, klen) == 0)) {
                        const char *after = skip_hws(cand + klen + 2u, buf_end);
                        if (after < buf_end && *after == ':') {
                            uint64_t pfx = (idx == 0u) ? 0ULL : ((1ULL << (idx * 4u)) - 1ULL);
                            if (AG_UNLIKELY(prev_bad || (bm & pfx) != 0ULL)) {
                                return FLAT_KEY_FALLBACK;
                            }
                            uint32_t qp =
                                prev_qpar ^ ((uint32_t)__builtin_popcountll(qm & pfx) & 1u);
                            if ((qp & 1u) == 0u) {
                                const char *pb = cand;
                                while (pb > obj_start && (unsigned char)pb[-1] <= ' ') pb--;
                                if (pb > obj_start && pb[-1] != ',') return FLAT_KEY_FALLBACK;
                                *val_out = skip_hws(after + 1, buf_end);
                                if (kpos_out != nullptr) *kpos_out = cand;
                                return FLAT_KEY_FOUND;
                            }
                        }
                    }
                    mm &= mm - 1ULL;
                }
            }
            if (nl_idx < 16u) {
                uint64_t pfx = (nl_idx == 0u) ? 0ULL : ((1ULL << (nl_idx * 4u)) - 1ULL);
                uint64_t bsm = neon_mask16(eq_bs);
                if (AG_UNLIKELY(vmaxvq_u8(v_any_bs) != 0u || (bsm & pfx) != 0ULL)) {
                    return FLAT_KEY_FALLBACK;
                }
                *nl_out = p + nl_idx;
                return FLAT_KEY_MISSING;
            }
        }
        v_qxor = veorq_u8(v_qxor, eq_q0);
        v_any_bs = vorrq_u8(v_any_bs, eq_bs);
        v_any_bad = vorrq_u8(v_any_bad, bad);
        p += 16;
    }

    bool any_bad = (vmaxvq_u8(v_any_bad) != 0u);
    bool any_bs = (vmaxvq_u8(v_any_bs) != 0u);
    uint32_t qpar = neon_qparity(v_qxor);
    return find_key_to_nl_tail(obj_start, p, buf_end, key, klen, any_bad, any_bs, qpar, val_out,
                               kpos_out, nl_out);
#elif defined(__x86_64__)
#if defined(CJSONL_X86_STATIC_AVX512)
    return find_key_to_nl_avx512(obj_start, buf_end, key, klen, val_out, kpos_out, nl_out);
#elif defined(CJSONL_X86_STATIC_AVX2)
    return find_key_to_nl_avx2(obj_start, buf_end, key, klen, val_out, kpos_out, nl_out);
#else
    uint32_t caps = cjsonl_x86_detect_caps();
    size_t rem = (size_t)(buf_end - obj_start);
    if (rem >= 64u + klen + 1u && (caps & CJSONL_X86_AVX512BW) != 0u) {
        return find_key_to_nl_avx512(obj_start, buf_end, key, klen, val_out, kpos_out, nl_out);
    }
    if (rem >= 32u + klen + 1u && (caps & CJSONL_X86_AVX2) != 0u) {
        return find_key_to_nl_avx2(obj_start, buf_end, key, klen, val_out, kpos_out, nl_out);
    }
    return find_key_to_nl_sse2(obj_start, buf_end, key, klen, val_out, kpos_out, nl_out);
#endif
#else
    return find_key_to_nl_tail(obj_start, obj_start, buf_end, key, klen, false, false, 0u, val_out,
                               kpos_out, nl_out);
#endif
}

static flat_key_res_t find_flat_top_key_from(const char *obj_start, const char *scan_start,
                                             const char *end, const char *key, size_t klen,
                                             const char **val_out, const char **key_pos_out) {
#if defined(__aarch64__)
    const char *p = scan_start;
    const uint8x16_t vq = vdupq_n_u8('"');
    const uint8x16_t vk0 = vdupq_n_u8((uint8_t)key[0]);
    const uint8x16_t vbs = vdupq_n_u8('\\');
    const uint8x16_t v20 = vdupq_n_u8(0x20);
    const uint8x16_t vlb = vdupq_n_u8('{');
    const uint8x16_t vrb = vdupq_n_u8('}');

    uint8x16_t v_any_bad = vdupq_n_u8(0);
    uint8x16_t v_any_bs = vdupq_n_u8(0);
    uint8x16_t v_qxor = vdupq_n_u8(0);

    while ((size_t)(end - p) >= 16u + klen + 1u) {
        uint8x16_t v0 = vld1q_u8((const uint8_t *)p);
        uint8x16_t v1 = vld1q_u8((const uint8_t *)(p + 1));
        uint8x16_t v2 = vld1q_u8((const uint8_t *)(p + klen + 1u));
        uint8x16_t eq_q0 = vceqq_u8(v0, vq);
        uint8x16_t m = vandq_u8(vandq_u8(eq_q0, vceqq_u8(v1, vk0)), vceqq_u8(v2, vq));
        if (AG_UNLIKELY(vmaxvq_u8(m) != 0u)) {
            uint8x8_t nm = vshrn_n_u16(vreinterpretq_u16_u8(m), 4);
            uint64_t mm = vget_lane_u64(vreinterpret_u64_u8(nm), 0) & 0x1111111111111111ULL;
            bool prev_bad = (vmaxvq_u8(v_any_bad) != 0u);
            uint64_t qx = vgetq_lane_u64(vreinterpretq_u64_u8(v_qxor), 0) ^
                          vgetq_lane_u64(vreinterpretq_u64_u8(v_qxor), 1);
            qx ^= qx >> 32;
            qx ^= qx >> 16;
            qx ^= qx >> 8;
            uint32_t prev_qpar = (uint32_t)(qx & 1u);
            while (mm != 0ULL) {
                unsigned idx = (unsigned)(__builtin_ctzll(mm) >> 2);
                int r = verify_flat_candidate(obj_start, p, p + idx, end, key, klen, prev_bad,
                                              prev_qpar, val_out);
                if (r == 1) {
                    if (key_pos_out != nullptr) *key_pos_out = p + idx;
                    return FLAT_KEY_FOUND;
                }
                if (r < 0) return FLAT_KEY_FALLBACK;
                mm &= mm - 1ULL;
            }
        }
        v_qxor = veorq_u8(v_qxor, eq_q0);
        uint8x16_t eq_bs = vceqq_u8(v0, vbs);
        v_any_bs = vorrq_u8(v_any_bs, eq_bs);
        uint8x16_t bad = vorrq_u8(eq_bs, vorrq_u8(vceqq_u8(vorrq_u8(v0, v20), vlb),
                                                  vceqq_u8(v0, vrb)));
        v_any_bad = vorrq_u8(v_any_bad, bad);
        p += 16;
    }

    bool any_bad = (vmaxvq_u8(v_any_bad) != 0u);
    bool any_bs = (vmaxvq_u8(v_any_bs) != 0u);
    uint64_t qx = vgetq_lane_u64(vreinterpretq_u64_u8(v_qxor), 0) ^
                  vgetq_lane_u64(vreinterpretq_u64_u8(v_qxor), 1);
    qx ^= qx >> 32;
    qx ^= qx >> 16;
    qx ^= qx >> 8;
    uint32_t qpar = (uint32_t)(qx & 1u);
    return find_flat_top_key_tail(obj_start, p, end, key, klen, any_bad, any_bs, qpar, val_out,
                                  key_pos_out);
#elif defined(__x86_64__)
#if defined(CJSONL_X86_STATIC_AVX512)
    return find_flat_top_key_avx512(obj_start, scan_start, end, key, klen, val_out, key_pos_out);
#elif defined(CJSONL_X86_STATIC_AVX2)
    return find_flat_top_key_avx2(obj_start, scan_start, end, key, klen, val_out, key_pos_out);
#else
    uint32_t caps = cjsonl_x86_detect_caps();
    size_t rem = (size_t)(end - scan_start);
    if (rem >= 64u + klen + 1u && (caps & CJSONL_X86_AVX512BW) != 0u) {
        return find_flat_top_key_avx512(obj_start, scan_start, end, key, klen, val_out,
                                        key_pos_out);
    }
    if (rem >= 32u + klen + 1u && (caps & CJSONL_X86_AVX2) != 0u) {
        return find_flat_top_key_avx2(obj_start, scan_start, end, key, klen, val_out, key_pos_out);
    }
    return find_flat_top_key_sse2(obj_start, scan_start, end, key, klen, val_out, key_pos_out);
#endif
#else
    return find_flat_top_key_tail(obj_start, scan_start, end, key, klen, false, false, 0u, val_out,
                                  key_pos_out);
#endif
}

AG_INLINE flat_key_res_t find_flat_top_key(const char *obj_start, const char *end, const char *key,
                                           size_t klen, const char **val_out,
                                           const char **clean_end_io) {
    const char *clean_end = *clean_end_io;
    if (clean_end > obj_start) {
        if (find_flat_top_key_clean_prefix(obj_start, clean_end, end, key, klen, val_out)) {
            return FLAT_KEY_FOUND;
        }
        // Not in clean prefix [obj_start, clean_end): resume at clean_end (qpar=0, any_bad=false)
        const char *kpos = nullptr;
        flat_key_res_t fr =
            find_flat_top_key_from(obj_start, clean_end, end, key, klen, val_out, &kpos);
        if (fr == FLAT_KEY_FOUND && kpos > *clean_end_io) {
            *clean_end_io = kpos;
        }
        return fr;
    }
    const char *kpos = nullptr;
    flat_key_res_t fr =
        find_flat_top_key_from(obj_start, obj_start, end, key, klen, val_out, &kpos);
    if (fr == FLAT_KEY_FOUND && kpos > *clean_end_io) {
        *clean_end_io = kpos;
    }
    return fr;
}

void cjsonl_extract_line(const cjsonl_plan_t *plan, const char *line, size_t len,
                         cjsonl_row_t *row) {
    if (plan->slot_count == 0) return;

    const char *end = line + len;
    const char *p = skip_ws(line, end);

    // Fast path for flat top-level object plans (1..8 keys, no nested paths, no auto-ts)
    if (AG_LIKELY(plan->node_count == 1u && !plan->auto_ts && plan->slot_count <= 8u && p < end &&
                  *p == '{')) {
        const char *obj_start = p + 1;
        const char *clean_end = obj_start;
        bool fallback = false;
        for (uint16_t sid = 0; sid < plan->slot_count; ++sid) {
            uint16_t ei = plan->slot_edge[sid];
            const cjsonl_trie_edge_t *e = &plan->edges[ei];
            const char *val_p = nullptr;
            flat_key_res_t fr =
                find_flat_top_key(obj_start, end, e->key, e->key_len, &val_p, &clean_end);
            if (fr == FLAT_KEY_FOUND) {
                (void)capture_json_value(val_p, end, &row->vals[sid]);
            } else if (fr == FLAT_KEY_MISSING) {
                row->vals[sid] = (cjsonl_val_t){nullptr, 0, CJSONL_VAL_MISSING, false};
            } else {
                fallback = true;
                break;
            }
        }
        if (AG_LIKELY(!fallback)) {
            return;
        }
    }

    // Only zero active slots (fast for typical 1-8 slots)
    for (uint16_t i = 0; i < plan->slot_count; ++i) {
        row->vals[i].kind = CJSONL_VAL_MISSING;
        row->vals[i].raw = nullptr;
        row->vals[i].raw_len = 0;
        row->vals[i].has_escapes = false;
    }
    if (p >= end || (*p != '{' && *p != '[')) return;

    scan_ctx_t ctx = {
        .plan = plan,
        .filter_cfg = nullptr,
        .row = row,
        .eval_pred_mask = 0,
        .found_req = 0,
        .found_ts = !plan->auto_ts,
        .done = false,
        .rejected = false,
    };
    (void)scan_container(&ctx, 0, p, end, false, 0);
}

// ---------------------------------------------------------------------------
// Regex Engine: Lazy dlopen PCRE2 (match_limit=250000, depth_limit=2000) + POSIX ERE fallback
// ---------------------------------------------------------------------------

#if defined(AGENTIC_HAVE_PCRE2) && AGENTIC_HAVE_PCRE2

#if defined(AGENTIC_PCRE2_DLOPEN) && AGENTIC_PCRE2_DLOPEN

typedef pcre2_code *(*fn_p2_compile_t)(PCRE2_SPTR, PCRE2_SIZE, uint32_t, int *, PCRE2_SIZE *,
                                       pcre2_compile_context *);
typedef void (*fn_p2_code_free_t)(pcre2_code *);
typedef int (*fn_p2_jit_compile_t)(pcre2_code *, uint32_t);
typedef pcre2_match_data *(*fn_p2_md_create_t)(const pcre2_code *, pcre2_general_context *);
typedef void (*fn_p2_md_free_t)(pcre2_match_data *);
typedef int (*fn_p2_match_t)(const pcre2_code *, PCRE2_SPTR, PCRE2_SIZE, PCRE2_SIZE, uint32_t,
                             pcre2_match_data *, pcre2_match_context *);
typedef int (*fn_p2_jit_match_t)(const pcre2_code *, PCRE2_SPTR, PCRE2_SIZE, PCRE2_SIZE, uint32_t,
                                 pcre2_match_data *, pcre2_match_context *);
typedef int (*fn_p2_get_error_t)(int, PCRE2_UCHAR *, PCRE2_SIZE);
typedef pcre2_match_context *(*fn_p2_mctx_create_t)(pcre2_general_context *);
typedef int (*fn_p2_set_match_limit_t)(pcre2_match_context *, uint32_t);
typedef int (*fn_p2_set_depth_limit_t)(pcre2_match_context *, uint32_t);
typedef int (*fn_p2_set_heap_limit_t)(pcre2_match_context *, uint32_t);

typedef struct {
    bool available;
    void *handle;
    fn_p2_compile_t compile;
    fn_p2_code_free_t code_free;
    fn_p2_jit_compile_t jit_compile;
    fn_p2_md_create_t md_create;
    fn_p2_md_free_t md_free;
    fn_p2_match_t match;
    fn_p2_jit_match_t jit_match;
    fn_p2_get_error_t get_error;
    fn_p2_mctx_create_t mctx_create;
    fn_p2_set_match_limit_t set_match_limit;
    fn_p2_set_depth_limit_t set_depth_limit;
    fn_p2_set_heap_limit_t set_heap_limit;
    pcre2_match_context *mctx;
} cjsonl_pcre2_api_t;

static cjsonl_pcre2_api_t g_cjsonl_p2 = {};
static pthread_once_t g_cjsonl_p2_once = PTHREAD_ONCE_INIT;

static bool p2_load_sym(void *h, const char *name, void *out_fn, size_t sz) {
    void *sym = dlsym(h, name);
    if (sym == nullptr) return false;
    memcpy(out_fn, &sym, sz);
    return true;
}

static void cjsonl_p2_load_once(void) {
    static const char *const k_cands[] = {
#ifdef AGENTIC_PCRE2_LIB_PATH
        AGENTIC_PCRE2_LIB_PATH,
#endif
#if defined(__APPLE__)
        "libpcre2-8.0.dylib",
        "/opt/homebrew/lib/libpcre2-8.0.dylib",
        "/usr/local/lib/libpcre2-8.0.dylib",
#else
        "libpcre2-8.so.0",
        "libpcre2-8.so",
#endif
    };
    void *h = nullptr;
    for (size_t i = 0; i < sizeof(k_cands) / sizeof(k_cands[0]); ++i) {
        h = dlopen(k_cands[i], RTLD_LAZY | RTLD_LOCAL);
        if (h != nullptr) break;
    }
    if (h == nullptr) {
        g_cjsonl_p2.available = false;
        return;
    }

    bool ok = true;
    ok &= p2_load_sym(h, "pcre2_compile_8", &g_cjsonl_p2.compile, sizeof(g_cjsonl_p2.compile));
    ok &= p2_load_sym(h, "pcre2_code_free_8", &g_cjsonl_p2.code_free,
                      sizeof(g_cjsonl_p2.code_free));
    ok &= p2_load_sym(h, "pcre2_match_data_create_from_pattern_8", &g_cjsonl_p2.md_create,
                      sizeof(g_cjsonl_p2.md_create));
    ok &= p2_load_sym(h, "pcre2_match_data_free_8", &g_cjsonl_p2.md_free,
                      sizeof(g_cjsonl_p2.md_free));
    ok &= p2_load_sym(h, "pcre2_match_8", &g_cjsonl_p2.match, sizeof(g_cjsonl_p2.match));
    ok &= p2_load_sym(h, "pcre2_get_error_message_8", &g_cjsonl_p2.get_error,
                      sizeof(g_cjsonl_p2.get_error));
    (void)p2_load_sym(h, "pcre2_jit_compile_8", &g_cjsonl_p2.jit_compile,
                      sizeof(g_cjsonl_p2.jit_compile));
    (void)p2_load_sym(h, "pcre2_jit_match_8", &g_cjsonl_p2.jit_match,
                      sizeof(g_cjsonl_p2.jit_match));
    (void)p2_load_sym(h, "pcre2_match_context_create_8", &g_cjsonl_p2.mctx_create,
                      sizeof(g_cjsonl_p2.mctx_create));
    (void)p2_load_sym(h, "pcre2_set_match_limit_8", &g_cjsonl_p2.set_match_limit,
                      sizeof(g_cjsonl_p2.set_match_limit));
    (void)p2_load_sym(h, "pcre2_set_depth_limit_8", &g_cjsonl_p2.set_depth_limit,
                      sizeof(g_cjsonl_p2.set_depth_limit));
    (void)p2_load_sym(h, "pcre2_set_heap_limit_8", &g_cjsonl_p2.set_heap_limit,
                      sizeof(g_cjsonl_p2.set_heap_limit));
    if (!ok) {
        dlclose(h);
        memset(&g_cjsonl_p2, 0, sizeof(g_cjsonl_p2));
        return;
    }
    if (g_cjsonl_p2.mctx_create != nullptr) {
        g_cjsonl_p2.mctx = g_cjsonl_p2.mctx_create(nullptr);
        if (g_cjsonl_p2.mctx != nullptr) {
            if (g_cjsonl_p2.set_match_limit != nullptr) {
                (void)g_cjsonl_p2.set_match_limit(g_cjsonl_p2.mctx, 250000u);
            }
            if (g_cjsonl_p2.set_depth_limit != nullptr) {
                (void)g_cjsonl_p2.set_depth_limit(g_cjsonl_p2.mctx, 2000u);
            }
            if (g_cjsonl_p2.set_heap_limit != nullptr) {
                (void)g_cjsonl_p2.set_heap_limit(g_cjsonl_p2.mctx, 16384u);
            }
        }
    }
    g_cjsonl_p2.handle = h;
    g_cjsonl_p2.available = true;
}

static bool cjsonl_p2_ensure(void) {
    (void)pthread_once(&g_cjsonl_p2_once, cjsonl_p2_load_once);
    return g_cjsonl_p2.available;
}

static pcre2_match_context *cjsonl_p2_mctx(void) { return g_cjsonl_p2.mctx; }

#define CJSONL_P2_COMPILE g_cjsonl_p2.compile
#define CJSONL_P2_CODE_FREE g_cjsonl_p2.code_free
#define CJSONL_P2_JIT_COMPILE g_cjsonl_p2.jit_compile
#define CJSONL_P2_MD_CREATE g_cjsonl_p2.md_create
#define CJSONL_P2_MD_FREE g_cjsonl_p2.md_free
#define CJSONL_P2_MATCH g_cjsonl_p2.match
#define CJSONL_P2_JIT_MATCH g_cjsonl_p2.jit_match
#define CJSONL_P2_GET_ERROR g_cjsonl_p2.get_error

#else // Static PCRE2

static pcre2_match_context *g_cjsonl_p2_static_mctx = nullptr;
static pthread_once_t g_cjsonl_p2_static_once = PTHREAD_ONCE_INIT;

static void cjsonl_p2_static_init(void) {
    g_cjsonl_p2_static_mctx = pcre2_match_context_create_8(nullptr);
    if (g_cjsonl_p2_static_mctx != nullptr) {
        (void)pcre2_set_match_limit_8(g_cjsonl_p2_static_mctx, 250000u);
        (void)pcre2_set_depth_limit_8(g_cjsonl_p2_static_mctx, 2000u);
        (void)pcre2_set_heap_limit_8(g_cjsonl_p2_static_mctx, 16384u);
    }
}

static bool cjsonl_p2_ensure(void) {
    (void)pthread_once(&g_cjsonl_p2_static_once, cjsonl_p2_static_init);
    return true;
}

static pcre2_match_context *cjsonl_p2_mctx(void) { return g_cjsonl_p2_static_mctx; }

#define CJSONL_P2_COMPILE pcre2_compile_8
#define CJSONL_P2_CODE_FREE pcre2_code_free_8
#define CJSONL_P2_JIT_COMPILE pcre2_jit_compile_8
#define CJSONL_P2_MD_CREATE pcre2_match_data_create_from_pattern_8
#define CJSONL_P2_MD_FREE pcre2_match_data_free_8
#define CJSONL_P2_MATCH pcre2_match_8
#define CJSONL_P2_JIT_MATCH pcre2_jit_match_8
#define CJSONL_P2_GET_ERROR pcre2_get_error_message_8

#endif // AGENTIC_PCRE2_DLOPEN

#endif // AGENTIC_HAVE_PCRE2

typedef struct {
    bool is_pcre2;
#if defined(AGENTIC_HAVE_PCRE2) && AGENTIC_HAVE_PCRE2
    pcre2_code *p2_code;
    bool p2_jit;
#endif
    regex_t posix_re;
} cjsonl_regex_t;

static cjsonl_regex_t *cjsonl_regex_compile(const char *pat, size_t plen, char *err_buf,
                                            size_t err_cap) {
    cjsonl_regex_t *re = (cjsonl_regex_t *)calloc(1, sizeof(cjsonl_regex_t));
    if (re == nullptr) {
        snprintf(err_buf, err_cap, "out of memory");
        return nullptr;
    }

#if defined(AGENTIC_HAVE_PCRE2) && AGENTIC_HAVE_PCRE2
    if (cjsonl_p2_ensure()) {
        int errcode = 0;
        PCRE2_SIZE erroff = 0;
        pcre2_code *code = CJSONL_P2_COMPILE((PCRE2_SPTR)pat, plen, PCRE2_UTF, &errcode, &erroff,
                                             nullptr);
        if (code == nullptr) {
            PCRE2_UCHAR pmsg[128] = {};
#if defined(AGENTIC_PCRE2_DLOPEN) && AGENTIC_PCRE2_DLOPEN
            if (CJSONL_P2_GET_ERROR != nullptr) {
                (void)CJSONL_P2_GET_ERROR(errcode, pmsg, sizeof(pmsg));
            }
#else
            (void)CJSONL_P2_GET_ERROR(errcode, pmsg, sizeof(pmsg));
#endif
            snprintf(err_buf, err_cap, "invalid regex '%s': %s", pat, (const char *)pmsg);
            free(re);
            return nullptr;
        }
        re->is_pcre2 = true;
        re->p2_code = code;
#if defined(AGENTIC_PCRE2_DLOPEN) && AGENTIC_PCRE2_DLOPEN
        if (CJSONL_P2_JIT_COMPILE != nullptr && CJSONL_P2_JIT_MATCH != nullptr) {
            re->p2_jit = (CJSONL_P2_JIT_COMPILE(code, PCRE2_JIT_COMPLETE) == 0);
        }
#else
        re->p2_jit = (CJSONL_P2_JIT_COMPILE(code, PCRE2_JIT_COMPLETE) == 0);
#endif
        return re;
    }
#endif

    // POSIX ERE fallback (requires NUL-terminated pattern)
    (void)plen;
    int rc = regcomp(&re->posix_re, pat, REG_EXTENDED | REG_NOSUB);
    if (rc != 0) {
        char pmsg[128] = {};
        regerror(rc, &re->posix_re, pmsg, sizeof(pmsg));
        snprintf(err_buf, err_cap, "invalid regex '%s': %s", pat, pmsg);
        free(re);
        return nullptr;
    }
    re->is_pcre2 = false;
    return re;
}

static void cjsonl_regex_free(cjsonl_regex_t *re) {
    if (re == nullptr) return;
#if defined(AGENTIC_HAVE_PCRE2) && AGENTIC_HAVE_PCRE2
    if (re->is_pcre2) {
        if (re->p2_code != nullptr) {
            CJSONL_P2_CODE_FREE(re->p2_code);
        }
        free(re);
        return;
    }
#endif
    regfree(&re->posix_re);
    free(re);
}

static bool cjsonl_regex_match_buf(const cjsonl_regex_t *re, const char *s, size_t len) {
    if (re == nullptr) return false;
#if defined(AGENTIC_HAVE_PCRE2) && AGENTIC_HAVE_PCRE2
    if (re->is_pcre2) {
        pcre2_match_data *md = CJSONL_P2_MD_CREATE(re->p2_code, nullptr);
        if (md == nullptr) return false;
        int rc;
        if (re->p2_jit) {
            rc = CJSONL_P2_JIT_MATCH(re->p2_code, (PCRE2_SPTR)s, len, 0, 0, md, cjsonl_p2_mctx());
        } else {
            rc = CJSONL_P2_MATCH(re->p2_code, (PCRE2_SPTR)s, len, 0, 0, md, cjsonl_p2_mctx());
        }
        CJSONL_P2_MD_FREE(md);
        return rc >= 0;
    }
#endif
    char sbuf[1024];
    char *tmp = sbuf;
    char *heap = nullptr;
    if (len >= sizeof(sbuf)) {
        heap = (char *)malloc(len + 1u);
        if (heap == nullptr) return false;
        tmp = heap;
    }
    if (len > 0u) memcpy(tmp, s, len);
    tmp[len] = '\0';
    bool matched = (regexec(&re->posix_re, tmp, 0, nullptr, 0) == 0);
    free(heap);
    return matched;
}

void cjsonl_free_pred_regexes(cjsonl_cfg_t *cfg) {
    if (cfg == nullptr) return;
    for (size_t i = 0; i < cfg->pred_count; ++i) {
        if (cfg->preds[i].re_handle != nullptr) {
            cjsonl_regex_free((cjsonl_regex_t *)cfg->preds[i].re_handle);
            cfg->preds[i].re_handle = nullptr;
        }
    }
}

// ---------------------------------------------------------------------------
// Predicate Compilation & Evaluation
// ---------------------------------------------------------------------------

static bool is_safe_prefilter_str(const char *s, size_t len) {
    if (len < 2u) return false;
    for (size_t i = 0; i < len; ++i) {
        unsigned char c = (unsigned char)s[i];
        if (c < 0x20u || c > 0x7Eu || c == '"' || c == '\\') {
            return false;
        }
    }
    return true;
}

bool cjsonl_parse_pred(cjsonl_cfg_t *cfg, const char *expr, char *err_buf, size_t err_cap) {
    if (cfg->pred_count >= CJSONL_MAX_PREDS) {
        snprintf(err_buf, err_cap, "too many --where predicates (max %zu)", CJSONL_MAX_PREDS);
        return false;
    }
    if (expr == nullptr || *expr == '\0') {
        snprintf(err_buf, err_cap, "empty --where expression");
        return false;
    }

    // Locate first operator character
    const char *op_p = expr;
    while (*op_p != '\0' && *op_p != '=' && *op_p != '!' && *op_p != '>' && *op_p != '<' &&
           *op_p != '~' && *op_p != '?') {
        op_p++;
    }

    size_t flen = (size_t)(op_p - expr);
    if (flen == 0 || *op_p == '\0') {
        snprintf(err_buf, err_cap, "invalid --where expression '%s' (expected field<op>val or field?)",
                 expr);
        return false;
    }

    cjsonl_pred_op_t op;
    const char *rhs = nullptr;
    if (op_p[0] == '=' && op_p[1] == '~') {
        op = CJSONL_OP_REGEX;
        rhs = op_p + 2;
    } else if (op_p[0] == '=' && op_p[1] == '=') {
        op = CJSONL_OP_EQ;
        rhs = op_p + 2;
    } else if (op_p[0] == '=') {
        op = CJSONL_OP_EQ;
        rhs = op_p + 1;
    } else if (op_p[0] == '!' &&
               ((op_p[1] == '~' && op_p[2] == '=') || (op_p[1] == '=' && op_p[2] == '~'))) {
        op = CJSONL_OP_NOT_REGEX;
        rhs = op_p + 3;
    } else if (op_p[0] == '!' && op_p[1] == '=') {
        op = CJSONL_OP_NE;
        rhs = op_p + 2;
    } else if (op_p[0] == '!' && op_p[1] == '~') {
        op = CJSONL_OP_NOT_CONTAINS;
        rhs = op_p + 2;
    } else if (op_p[0] == '>' && op_p[1] == '=') {
        op = CJSONL_OP_GE;
        rhs = op_p + 2;
    } else if (op_p[0] == '>') {
        op = CJSONL_OP_GT;
        rhs = op_p + 1;
    } else if (op_p[0] == '<' && op_p[1] == '=') {
        op = CJSONL_OP_LE;
        rhs = op_p + 2;
    } else if (op_p[0] == '<') {
        op = CJSONL_OP_LT;
        rhs = op_p + 1;
    } else if (op_p[0] == '~') {
        op = CJSONL_OP_CONTAINS;
        rhs = op_p + 1;
    } else if (op_p[0] == '?' && op_p[1] == '\0') {
        op = CJSONL_OP_EXISTS;
        rhs = op_p + 1;
    } else {
        snprintf(err_buf, err_cap, "invalid operator in --where expression '%s'", expr);
        return false;
    }

    // Copy field name into plan arena for registration
    char *field_name = ag_arena_strndup(&cfg->plan.arena, expr, flen);
    if (field_name == nullptr) {
        snprintf(err_buf, err_cap, "out of memory");
        return false;
    }
    uint16_t sid = cjsonl_plan_add_path(&cfg->plan, field_name, false);
    if (sid == CJSONL_INVALID_SLOT) {
        snprintf(err_buf, err_cap, "invalid or too many field paths: '%s'", field_name);
        return false;
    }

    size_t rlen = strlen(rhs);
    char *rcopy = ag_arena_strndup(&cfg->plan.arena, rhs, rlen);
    if (rcopy == nullptr) {
        snprintf(err_buf, err_cap, "out of memory");
        return false;
    }

    double rnum = 0.0;
    bool ris_num = cjsonl_parse_double(rcopy, rlen, &rnum);
    if (op == CJSONL_OP_GT || op == CJSONL_OP_GE || op == CJSONL_OP_LT || op == CJSONL_OP_LE) {
        if (!ris_num) {
            snprintf(err_buf, err_cap, "numeric comparison requires number in '%s'", expr);
            return false;
        }
    }

    bool ris_null = (rlen == 4u && memcmp(rcopy, "null", 4) == 0);
    bool prefilter = false;
    if (op == CJSONL_OP_CONTAINS) {
        prefilter = is_safe_prefilter_str(rcopy, rlen);
    } else if (op == CJSONL_OP_EQ && !ris_num && !ris_null) {
        prefilter = is_safe_prefilter_str(rcopy, rlen);
    }

    bool ris_i64 = false;
    int64_t ri64 = 0;
    if (ris_num && rnum >= -1e15 && rnum <= 1e15) {
        int64_t trunc_v = (int64_t)rnum;
        if ((double)trunc_v == rnum) {
            ris_i64 = true;
            ri64 = trunc_v;
        }
    }

    void *re_handle = nullptr;
    if (op == CJSONL_OP_REGEX || op == CJSONL_OP_NOT_REGEX) {
        re_handle = cjsonl_regex_compile(rcopy, rlen, err_buf, err_cap);
        if (re_handle == nullptr) {
            return false;
        }
    }

    cfg->preds[cfg->pred_count++] = (cjsonl_pred_t){
        .slot_id = sid,
        .op = op,
        .rhs = rcopy,
        .rhs_len = rlen,
        .rhs_num = rnum,
        .rhs_i64 = ri64,
        .rhs_is_num = ris_num,
        .rhs_is_i64 = ris_i64,
        .rhs_is_null = ris_null,
        .can_prefilter = prefilter,
        .re_handle = re_handle,
    };
    if (prefilter) {
        cfg->has_prefilter = true;
    }
    if (sid < CJSONL_MAX_SLOTS) {
        cfg->pred_slot_mask[sid >> 6] |= (1ULL << (sid & 63u));
    }
    return true;
}

bool cjsonl_line_prefilter(const cjsonl_cfg_t *cfg, const char *line, size_t len) {
    for (size_t i = 0; i < cfg->pred_count; ++i) {
        const cjsonl_pred_t *pr = &cfg->preds[i];
        if (!pr->can_prefilter) continue;
        if (ag_simd_find_lit(line, len, pr->rhs, pr->rhs_len) == nullptr) {
            // Only skip if there are no escape sequences that could spell rhs via \uXXXX
            if (cjsonl_find_byte(line, len, '\\') == nullptr) {
                return false;
            }
        }
    }
    return true;
}

static bool val_equals_pred(const cjsonl_val_t *v, const cjsonl_pred_t *pr) {
    switch (v->kind) {
        case CJSONL_VAL_MISSING:
            return false;
        case CJSONL_VAL_NULL:
            return pr->rhs_is_null;
        case CJSONL_VAL_BOOL:
            return v->raw_len == pr->rhs_len && memcmp(v->raw, pr->rhs, pr->rhs_len) == 0;
        case CJSONL_VAL_NUMBER:
            if (v->raw_len == pr->rhs_len && memcmp(v->raw, pr->rhs, pr->rhs_len) == 0) {
                return true;
            }
            if (pr->rhs_is_num) {
                double dv = 0.0;
                if (cjsonl_parse_double(v->raw, v->raw_len, &dv)) {
                    return dv == pr->rhs_num;
                }
            }
            return false;
        case CJSONL_VAL_STRING: {
            if (v->raw_len < 2u) return false;
            const char *s = v->raw + 1;
            size_t slen = v->raw_len - 2u;
            if (AG_LIKELY(!v->has_escapes)) {
                return slen == pr->rhs_len && memcmp(s, pr->rhs, slen) == 0;
            }
            char sbuf[1024];
            char *dst = sbuf;
            char *heap = nullptr;
            size_t cap = sizeof(sbuf);
            if (slen > cap) {
                heap = (char *)malloc(slen);
                if (heap == nullptr) return false;
                dst = heap;
                cap = slen;
            }
            size_t ulen = cjsonl_unescape_json_str(s, slen, dst, cap);
            bool eq = (ulen == pr->rhs_len && memcmp(dst, pr->rhs, ulen) == 0);
            free(heap);
            return eq;
        }
        case CJSONL_VAL_OBJECT:
        case CJSONL_VAL_ARRAY:
            return v->raw_len == pr->rhs_len && memcmp(v->raw, pr->rhs, pr->rhs_len) == 0;
    }
    return false;
}

static bool val_contains_pred(const cjsonl_val_t *v, const cjsonl_pred_t *pr) {
    if (v->kind == CJSONL_VAL_MISSING || v->kind == CJSONL_VAL_NULL) return false;
    if (pr->rhs_len == 0) return true;
    if (v->kind == CJSONL_VAL_STRING) {
        if (v->raw_len < 2u) return false;
        const char *s = v->raw + 1;
        size_t slen = v->raw_len - 2u;
        if (AG_LIKELY(!v->has_escapes)) {
            return ag_simd_find_lit(s, slen, pr->rhs, pr->rhs_len) != nullptr;
        }
        char sbuf[1024];
        char *dst = sbuf;
        char *heap = nullptr;
        size_t cap = sizeof(sbuf);
        if (slen > cap) {
            heap = (char *)malloc(slen);
            if (heap == nullptr) return false;
            dst = heap;
            cap = slen;
        }
        size_t ulen = cjsonl_unescape_json_str(s, slen, dst, cap);
        bool found = (ag_simd_find_lit(dst, ulen, pr->rhs, pr->rhs_len) != nullptr);
        free(heap);
        return found;
    }
    return ag_simd_find_lit(v->raw, v->raw_len, pr->rhs, pr->rhs_len) != nullptr;
}

AG_INLINE bool eval_num_cmp_fast(const cjsonl_pred_t *pr, const cjsonl_val_t *v) {
    if (AG_LIKELY(pr->rhs_is_i64 && pr->rhs_i64 >= 0 && v->raw_len > 0u && v->raw_len <= 15u)) {
        const char *p = v->raw;
        const char *end = p + v->raw_len;
        if (AG_LIKELY((unsigned)(*p - '0') < 10u)) {
            int64_t iv = 0;
            while (p < end) {
                unsigned d = (unsigned)(*p - '0');
                if (d >= 10u) break;
                iv = iv * 10 + (int64_t)d;
                p++;
            }
            if (AG_LIKELY(p == end)) {
                if (pr->op == CJSONL_OP_GE) return iv >= pr->rhs_i64;
                if (pr->op == CJSONL_OP_GT) return iv > pr->rhs_i64;
                if (pr->op == CJSONL_OP_LE) return iv <= pr->rhs_i64;
                return iv < pr->rhs_i64;
            }
            if (AG_LIKELY(*p == '.')) {
                p++;
                const char *fstart = p;
                bool nonzero_frac = false;
                while (p < end) {
                    unsigned d = (unsigned)(*p - '0');
                    if (d >= 10u) break;
                    if (d != 0u) nonzero_frac = true;
                    p++;
                }
                if (AG_LIKELY(p == end && p > fstart)) {
                    if (pr->op == CJSONL_OP_GE) return iv >= pr->rhs_i64;
                    if (pr->op == CJSONL_OP_LT) return iv < pr->rhs_i64;
                    if (pr->op == CJSONL_OP_GT) {
                        return iv > pr->rhs_i64 || (iv == pr->rhs_i64 && nonzero_frac);
                    }
                    return iv < pr->rhs_i64 || (iv == pr->rhs_i64 && !nonzero_frac);
                }
            }
        }
    }

    double dv = 0.0;
    if (!cjsonl_parse_double(v->raw, v->raw_len, &dv)) return false;
    if (pr->op == CJSONL_OP_GT) return dv > pr->rhs_num;
    if (pr->op == CJSONL_OP_GE) return dv >= pr->rhs_num;
    if (pr->op == CJSONL_OP_LT) return dv < pr->rhs_num;
    return dv <= pr->rhs_num;
}

static bool val_regex_pred(const cjsonl_val_t *v, const cjsonl_pred_t *pr) {
    if (v->kind == CJSONL_VAL_MISSING || v->kind == CJSONL_VAL_NULL) return false;
    const cjsonl_regex_t *re = (const cjsonl_regex_t *)pr->re_handle;
    if (v->kind == CJSONL_VAL_STRING) {
        if (v->raw_len < 2u) return cjsonl_regex_match_buf(re, "", 0u);
        const char *s = v->raw + 1;
        size_t slen = v->raw_len - 2u;
        if (AG_LIKELY(!v->has_escapes)) {
            return cjsonl_regex_match_buf(re, s, slen);
        }
        char sbuf[1024];
        char *dst = sbuf;
        char *heap = nullptr;
        size_t cap = sizeof(sbuf);
        if (slen > cap) {
            heap = (char *)malloc(slen);
            if (heap == nullptr) return false;
            dst = heap;
            cap = slen;
        }
        size_t ulen = cjsonl_unescape_json_str(s, slen, dst, cap);
        bool matched = cjsonl_regex_match_buf(re, dst, ulen);
        free(heap);
        return matched;
    }
    return cjsonl_regex_match_buf(re, v->raw, v->raw_len);
}

static bool eval_single_pred(const cjsonl_pred_t *pr, const cjsonl_val_t *v) {
    switch (pr->op) {
        case CJSONL_OP_EQ:
            return val_equals_pred(v, pr);
        case CJSONL_OP_NE:
            if (v->kind == CJSONL_VAL_MISSING && pr->rhs_is_null) return false;
            return !val_equals_pred(v, pr);
        case CJSONL_OP_GT:
        case CJSONL_OP_GE:
        case CJSONL_OP_LT:
        case CJSONL_OP_LE: {
            if (v->kind != CJSONL_VAL_NUMBER) return false;
            return eval_num_cmp_fast(pr, v);
        }
        case CJSONL_OP_CONTAINS:
            return val_contains_pred(v, pr);
        case CJSONL_OP_NOT_CONTAINS:
            return !val_contains_pred(v, pr);
        case CJSONL_OP_EXISTS:
            return v->kind != CJSONL_VAL_MISSING && v->kind != CJSONL_VAL_NULL;
        case CJSONL_OP_REGEX:
            return val_regex_pred(v, pr);
        case CJSONL_OP_NOT_REGEX:
            return !val_regex_pred(v, pr);
    }
    return false;
}

bool cjsonl_eval_row(const cjsonl_cfg_t *cfg, const cjsonl_row_t *row) {
    for (size_t i = 0; i < cfg->pred_count; ++i) {
        const cjsonl_pred_t *pr = &cfg->preds[i];
        const cjsonl_val_t *v = &row->vals[pr->slot_id];
        if (!eval_single_pred(pr, v)) return false;
    }

    if (cfg->has_since || cfg->has_until) {
        int64_t ts_ns = 0;
        if (!cjsonl_extract_ts_ns(cfg, row, &ts_ns)) return false;
        if (cfg->has_since && ts_ns < cfg->since_ns) return false;
        if (cfg->has_until && ts_ns > cfg->until_ns) return false;
    }

    return true;
}

bool cjsonl_extract_single_number(const cjsonl_cfg_t *cfg, uint16_t slot_id, const char *line,
                                  size_t len, double *out_val) {
    const cjsonl_plan_t *plan = &cfg->plan;
    const char *end = line + len;
    const char *p = skip_ws(line, end);

    if (AG_LIKELY(plan->node_count == 1u && !plan->auto_ts && p < end && *p == '{')) {
        uint16_t ei = plan->slot_edge[slot_id];
        const cjsonl_trie_edge_t *e = &plan->edges[ei];
        const char *val_p = nullptr;
        flat_key_res_t fr =
            find_flat_top_key_from(p + 1, p + 1, end, e->key, e->key_len, &val_p, nullptr);
        if (AG_LIKELY(fr == FLAT_KEY_FOUND)) {
            return parse_json_double_inline(val_p, end, out_val, nullptr);
        }
        if (fr == FLAT_KEY_MISSING) {
            return false;
        }
    }

    cjsonl_row_t row;
    cjsonl_extract_line(plan, line, len, &row);
    const cjsonl_val_t *sv = &row.vals[slot_id];
    if (sv->kind != CJSONL_VAL_NUMBER) return false;
    return cjsonl_parse_double(sv->raw, sv->raw_len, out_val);
}

bool cjsonl_extract_and_filter(const cjsonl_cfg_t *cfg, const char *line, size_t len,
                               cjsonl_row_t *row) {
    const cjsonl_plan_t *plan = &cfg->plan;
    const char *end = line + len;
    const char *p = skip_ws(line, end);

    // Fast path for flat top-level object plans (1..8 slots, no nested paths, no auto-ts)
    if (AG_LIKELY(plan->node_count == 1u && !plan->auto_ts && plan->slot_count >= 1u &&
                  plan->slot_count <= 8u && p < end && *p == '{')) {
        const char *obj_start = p + 1;

        // Ultra-fast 1-slot, 1-numeric-predicate pure filter (e.g., -c -w 'status>=500', -w 'status>=500')
        if (cfg->pred_count == 1u && plan->slot_count == 1u && !cfg->has_since && !cfg->has_until &&
            cfg->field_count == 0u && cfg->mode != CJSONL_MODE_STATS && cfg->group_field == nullptr) {
            const cjsonl_pred_t *pr = &cfg->preds[0];
            if (pr->op == CJSONL_OP_GE || pr->op == CJSONL_OP_GT || pr->op == CJSONL_OP_LE ||
                pr->op == CJSONL_OP_LT) {
                uint16_t ei = plan->slot_edge[pr->slot_id];
                const cjsonl_trie_edge_t *e = &plan->edges[ei];
                const char *val_p = nullptr;
                flat_key_res_t fr = find_flat_top_key_from(obj_start, obj_start, end, e->key,
                                                           e->key_len, &val_p, nullptr);
                if (AG_LIKELY(fr == FLAT_KEY_FOUND)) {
                    int r = eval_num_pred_at_ptr(pr, val_p, end, nullptr);
                    if (AG_LIKELY(r >= 0)) return r != 0;
                    (void)capture_json_value(val_p, end, &row->vals[pr->slot_id]);
                    return eval_single_pred(pr, &row->vals[pr->slot_id]);
                }
                if (fr == FLAT_KEY_MISSING) return false;
                goto slow_scan;
            }
        }

        const char *clean_end = obj_start;
        uint32_t fetched_mask = 0;
        bool fallback = false;

        // 1. Fetch & evaluate predicate slots FIRST to reject non-matching lines early
        for (size_t i = 0; i < cfg->pred_count; ++i) {
            const cjsonl_pred_t *pr = &cfg->preds[i];
            uint16_t sid = pr->slot_id;
            if ((fetched_mask & (1u << sid)) == 0u) {
                uint16_t ei = plan->slot_edge[sid];
                const cjsonl_trie_edge_t *e = &plan->edges[ei];
                const char *val_p = nullptr;
                flat_key_res_t fr =
                    find_flat_top_key(obj_start, end, e->key, e->key_len, &val_p, &clean_end);
                if (fr == FLAT_KEY_FOUND) {
                    (void)capture_json_value(val_p, end, &row->vals[sid]);
                } else if (fr == FLAT_KEY_MISSING) {
                    row->vals[sid] = (cjsonl_val_t){nullptr, 0, CJSONL_VAL_MISSING, false};
                } else {
                    fallback = true;
                    break;
                }
                fetched_mask |= (1u << sid);
            }
            if (!eval_single_pred(pr, &row->vals[sid])) {
                return false;
            }
        }

        if (AG_LIKELY(!fallback)) {
            // 2. Fetch remaining required slots (e.g., --fields, --stats, --group-by, --ts-field)
            for (uint16_t sid = 0; sid < plan->slot_count; ++sid) {
                if ((fetched_mask & (1u << sid)) != 0u) continue;
                uint16_t ei = plan->slot_edge[sid];
                const cjsonl_trie_edge_t *e = &plan->edges[ei];
                const char *val_p = nullptr;
                flat_key_res_t fr =
                    find_flat_top_key(obj_start, end, e->key, e->key_len, &val_p, &clean_end);
                if (fr == FLAT_KEY_FOUND) {
                    (void)capture_json_value(val_p, end, &row->vals[sid]);
                } else if (fr == FLAT_KEY_MISSING) {
                    row->vals[sid] = (cjsonl_val_t){nullptr, 0, CJSONL_VAL_MISSING, false};
                } else {
                    fallback = true;
                    break;
                }
            }
            if (AG_LIKELY(!fallback)) {
                if (AG_UNLIKELY(cfg->has_since || cfg->has_until)) {
                    int64_t ts_ns = 0;
                    if (!cjsonl_extract_ts_ns(cfg, row, &ts_ns)) return false;
                    if (cfg->has_since && ts_ns < cfg->since_ns) return false;
                    if (cfg->has_until && ts_ns > cfg->until_ns) return false;
                }
                return true;
            }
        }
    }

slow_scan:
    for (uint16_t i = 0; i < plan->slot_count; ++i) {
        row->vals[i].kind = CJSONL_VAL_MISSING;
        row->vals[i].raw = nullptr;
        row->vals[i].raw_len = 0;
        row->vals[i].has_escapes = false;
    }

    uint64_t eval_pred_mask = 0;
    if (p < end && (*p == '{' || *p == '[')) {
        scan_ctx_t ctx = {
            .plan = plan,
            .filter_cfg = (cfg->pred_count > 0) ? cfg : nullptr,
            .row = row,
            .eval_pred_mask = 0,
            .found_req = 0,
            .found_ts = !plan->auto_ts,
            .done = false,
            .rejected = false,
        };
        (void)scan_container(&ctx, 0, p, end, false, 0);
        if (ctx.rejected) return false;
        eval_pred_mask = ctx.eval_pred_mask;
    }

    if (cfg->pred_count > 0) {
        uint64_t all_mask =
            (cfg->pred_count >= 64u) ? ~0ULL : ((1ULL << cfg->pred_count) - 1ULL);
        if (eval_pred_mask != all_mask) {
            for (size_t i = 0; i < cfg->pred_count; ++i) {
                if ((eval_pred_mask & (1ULL << i)) != 0ULL) continue;
                const cjsonl_pred_t *pr = &cfg->preds[i];
                if (!eval_single_pred(pr, &row->vals[pr->slot_id])) return false;
            }
        }
    }

    if (cfg->has_since || cfg->has_until) {
        int64_t ts_ns = 0;
        if (!cjsonl_extract_ts_ns(cfg, row, &ts_ns)) return false;
        if (cfg->has_since && ts_ns < cfg->since_ns) return false;
        if (cfg->has_until && ts_ns > cfg->until_ns) return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Single-Pass Buffer Scanners for Hot Flat Top-Level Queries
// ---------------------------------------------------------------------------

static bool is_flat_clean_key(const cjsonl_trie_edge_t *e) {
    return e->key_len > 0u && memchr(e->key, '\n', e->key_len) == nullptr;
}

bool cjsonl_can_fast_flat_count_num(const cjsonl_cfg_t *cfg) {
    if (cfg->pred_count != 1u || cfg->plan.node_count != 1u || cfg->plan.auto_ts ||
        cfg->plan.slot_count != 1u || cfg->has_since || cfg->has_until ||
        cfg->group_field != nullptr) {
        return false;
    }
    const cjsonl_pred_t *pr = &cfg->preds[0];
    if (pr->op != CJSONL_OP_GE && pr->op != CJSONL_OP_GT && pr->op != CJSONL_OP_LE &&
        pr->op != CJSONL_OP_LT) {
        return false;
    }
    uint16_t ei = cfg->plan.slot_edge[pr->slot_id];
    return ei != CJSONL_INVALID_NODE && is_flat_clean_key(&cfg->plan.edges[ei]);
}

uint64_t cjsonl_scan_buf_count_flat_num(const cjsonl_cfg_t *cfg, const char *buf, size_t len) {
    const cjsonl_pred_t *pr = &cfg->preds[0];
    const cjsonl_trie_edge_t *e = &cfg->plan.edges[cfg->plan.slot_edge[pr->slot_id]];
    const char *key = e->key;
    size_t klen = e->key_len;

    uint64_t count = 0;
    const char *p = buf;
    const char *end = buf + len;

    while (p < end) {
        if (AG_LIKELY(*p == '{')) {
            const char *val_p = nullptr;
            const char *nl = nullptr;
            flat_key_res_t fr = find_key_to_nl(p + 1, end, key, klen, &val_p, nullptr, &nl);
            if (AG_LIKELY(fr == FLAT_KEY_FOUND)) {
                const char *val_end = val_p;
                int r = eval_num_pred_at_ptr(pr, val_p, end, &val_end);
                const char *eol = cjsonl_find_byte(val_end, (size_t)(end - val_end), '\n');
                if (AG_LIKELY(r >= 0)) {
                    count += (uint64_t)r;
                } else {
                    size_t llen = (eol != nullptr) ? (size_t)(eol - p) : (size_t)(end - p);
                    while (llen > 0u && p[llen - 1u] == '\r') llen--;
                    cjsonl_row_t row;
                    if (llen > 0u && cjsonl_extract_and_filter(cfg, p, llen, &row)) count++;
                }
                p = (eol != nullptr) ? (eol + 1) : end;
                continue;
            }
            if (fr == FLAT_KEY_MISSING) {
                p = (nl < end) ? (nl + 1) : end;
                continue;
            }
        }

        // Slow fallback for non-'{' line or escaped/nested line
        const char *eol = cjsonl_find_byte(p, (size_t)(end - p), '\n');
        size_t llen = (eol != nullptr) ? (size_t)(eol - p) : (size_t)(end - p);
        while (llen > 0u && p[llen - 1u] == '\r') llen--;
        if (llen > 0u) {
            cjsonl_row_t row;
            if (cjsonl_extract_and_filter(cfg, p, llen, &row)) count++;
        }
        p = (eol != nullptr) ? (eol + 1) : end;
    }
    return count;
}

bool cjsonl_filter_flat_num_line_in_buf(const cjsonl_cfg_t *cfg, const char *line,
                                        const char *buf_end, const char **nl_out) {
    if (AG_UNLIKELY(line >= buf_end)) {
        *nl_out = nullptr;
        return false;
    }
    const cjsonl_pred_t *pr = &cfg->preds[0];
    const cjsonl_trie_edge_t *e = &cfg->plan.edges[cfg->plan.slot_edge[pr->slot_id]];

    if (AG_LIKELY(*line == '{')) {
        const char *val_p = nullptr;
        const char *nl = nullptr;
        flat_key_res_t fr =
            find_key_to_nl(line + 1, buf_end, e->key, e->key_len, &val_p, nullptr, &nl);
        if (AG_LIKELY(fr == FLAT_KEY_FOUND)) {
            const char *val_end = val_p;
            int r = eval_num_pred_at_ptr(pr, val_p, buf_end, &val_end);
            const char *eol = cjsonl_find_byte(val_end, (size_t)(buf_end - val_end), '\n');
            *nl_out = eol;
            if (AG_LIKELY(r >= 0)) return r != 0;
            size_t llen = (eol != nullptr) ? (size_t)(eol - line) : (size_t)(buf_end - line);
            while (llen > 0u && line[llen - 1u] == '\r') llen--;
            cjsonl_row_t row;
            return llen > 0u && cjsonl_extract_and_filter(cfg, line, llen, &row);
        }
        if (fr == FLAT_KEY_MISSING) {
            *nl_out = (nl < buf_end) ? nl : nullptr;
            return false;
        }
    }

    const char *eol = cjsonl_find_byte(line, (size_t)(buf_end - line), '\n');
    *nl_out = eol;
    size_t llen = (eol != nullptr) ? (size_t)(eol - line) : (size_t)(buf_end - line);
    while (llen > 0u && line[llen - 1u] == '\r') llen--;
    if (llen == 0u) return false;
    cjsonl_row_t row;
    return cjsonl_extract_and_filter(cfg, line, llen, &row);
}

bool cjsonl_can_fast_flat_filter_proj(const cjsonl_cfg_t *cfg) {
    if (cfg->pred_count != 1u || cfg->field_count == 0u || cfg->plan.node_count != 1u ||
        cfg->plan.auto_ts || cfg->plan.slot_count == 0u || cfg->plan.slot_count > 8u ||
        cfg->has_since || cfg->has_until) {
        return false;
    }
    const cjsonl_pred_t *pr = &cfg->preds[0];
    if (pr->op != CJSONL_OP_GE && pr->op != CJSONL_OP_GT && pr->op != CJSONL_OP_LE &&
        pr->op != CJSONL_OP_LT) {
        return false;
    }
    for (uint16_t sid = 0; sid < cfg->plan.slot_count; ++sid) {
        uint16_t ei = cfg->plan.slot_edge[sid];
        if (ei == CJSONL_INVALID_NODE || !is_flat_clean_key(&cfg->plan.edges[ei])) return false;
    }
    return true;
}

bool cjsonl_filter_flat_proj_line_in_buf(const cjsonl_cfg_t *cfg, const char *line,
                                         const char *buf_end, cjsonl_row_t *row,
                                         const char **nl_out) {
    if (AG_UNLIKELY(line >= buf_end)) {
        *nl_out = nullptr;
        return false;
    }
    const cjsonl_plan_t *plan = &cfg->plan;
    const cjsonl_pred_t *pr = &cfg->preds[0];
    const uint16_t pred_sid = pr->slot_id;
    const cjsonl_trie_edge_t *pe = &plan->edges[plan->slot_edge[pred_sid]];

    if (AG_LIKELY(*line == '{')) {
        const char *obj_start = line + 1;
        const char *val_p = nullptr;
        const char *kpos = nullptr;
        const char *nl = nullptr;
        flat_key_res_t fr =
            find_key_to_nl(obj_start, buf_end, pe->key, pe->key_len, &val_p, &kpos, &nl);
        if (AG_LIKELY(fr == FLAT_KEY_FOUND)) {
            const char *val_end = val_p;
            int r = eval_num_pred_at_ptr(pr, val_p, buf_end, &val_end);
            const char *eol = cjsonl_find_byte(val_end, (size_t)(buf_end - val_end), '\n');
            *nl_out = eol;
            if (r == 0) return false;
            if (AG_LIKELY(r > 0)) {
                row->vals[pred_sid] = (cjsonl_val_t){
                    .raw = val_p,
                    .raw_len = (uint32_t)(val_end - val_p),
                    .kind = CJSONL_VAL_NUMBER,
                    .has_escapes = false,
                };
                const char *line_end = (eol != nullptr) ? eol : buf_end;
                while (line_end > line && line_end[-1] == '\r') line_end--;
                const char *clean_end = kpos;
                bool fallback = false;

                for (uint16_t sid = 0; sid < plan->slot_count; ++sid) {
                    if (sid == pred_sid) continue;
                    const cjsonl_trie_edge_t *e = &plan->edges[plan->slot_edge[sid]];
                    const char *fval_p = nullptr;
                    if (AG_LIKELY(find_flat_top_key_clean_prefix(obj_start, clean_end, line_end,
                                                                 e->key, e->key_len, &fval_p))) {
                        if (AG_LIKELY(fval_p < clean_end && *fval_p == '"')) {
                            const char *close_q = fval_p + 1;
                            while (close_q < clean_end && *close_q != '"') close_q++;
                            if (AG_LIKELY(close_q < clean_end)) {
                                row->vals[sid] = (cjsonl_val_t){
                                    .raw = fval_p,
                                    .raw_len = (uint32_t)(close_q - fval_p + 1),
                                    .kind = CJSONL_VAL_STRING,
                                    .has_escapes = false,
                                };
                                continue;
                            }
                        }
                        (void)capture_json_value(fval_p, line_end, &row->vals[sid]);
                    } else {
                        const char *kpos2 = nullptr;
                        flat_key_res_t fr2 = find_flat_top_key_from(
                            obj_start, clean_end, line_end, e->key, e->key_len, &fval_p, &kpos2);
                        if (fr2 == FLAT_KEY_FOUND) {
                            if (kpos2 > clean_end) clean_end = kpos2;
                            (void)capture_json_value(fval_p, line_end, &row->vals[sid]);
                        } else if (fr2 == FLAT_KEY_MISSING) {
                            row->vals[sid] = (cjsonl_val_t){nullptr, 0, CJSONL_VAL_MISSING, false};
                        } else {
                            fallback = true;
                            break;
                        }
                    }
                }
                if (AG_LIKELY(!fallback)) return true;
                return cjsonl_extract_and_filter(cfg, line, (size_t)(line_end - line), row);
            }
            size_t llen = (eol != nullptr) ? (size_t)(eol - line) : (size_t)(buf_end - line);
            while (llen > 0u && line[llen - 1u] == '\r') llen--;
            return llen > 0u && cjsonl_extract_and_filter(cfg, line, llen, row);
        }
        if (fr == FLAT_KEY_MISSING) {
            *nl_out = (nl < buf_end) ? nl : nullptr;
            return false;
        }
    }

    const char *eol = cjsonl_find_byte(line, (size_t)(buf_end - line), '\n');
    *nl_out = eol;
    size_t llen = (eol != nullptr) ? (size_t)(eol - line) : (size_t)(buf_end - line);
    while (llen > 0u && line[llen - 1u] == '\r') llen--;
    if (llen == 0u) return false;
    return cjsonl_extract_and_filter(cfg, line, llen, row);
}

bool cjsonl_can_fast_flat_stats(const cjsonl_cfg_t *cfg) {
    if (cfg->mode != CJSONL_MODE_STATS || cfg->group_field != nullptr || cfg->pred_count != 0u ||
        cfg->has_since || cfg->has_until || cfg->plan.node_count != 1u || cfg->plan.auto_ts ||
        cfg->stats_slot == CJSONL_INVALID_SLOT) {
        return false;
    }
    uint16_t ei = cfg->plan.slot_edge[cfg->stats_slot];
    return ei != CJSONL_INVALID_NODE && is_flat_clean_key(&cfg->plan.edges[ei]);
}

bool cjsonl_scan_buf_stats_flat_ex(const cjsonl_cfg_t *cfg, const char *buf, size_t len,
                                   cjsonl_dvec_t *samples, uint64_t *count_io,
                                   uint64_t *nulls_io, uint64_t *missing_io, double *sum_io,
                                   double *min_io, double *max_io) {
    const cjsonl_trie_edge_t *e = &cfg->plan.edges[cfg->plan.slot_edge[cfg->stats_slot]];
    const char *key = e->key;
    size_t klen = e->key_len;

    uint64_t cnt = *count_io;
    uint64_t nulls = (nulls_io != nullptr) ? *nulls_io : 0u;
    uint64_t missing = (missing_io != nullptr) ? *missing_io : 0u;
    double sum = *sum_io;
    double min_v = *min_io;
    double max_v = *max_io;

    const char *p = buf;
    const char *end = buf + len;

    while (p < end) {
        if (AG_LIKELY(*p == '{')) {
            const char *val_p = nullptr;
            const char *nl = nullptr;
            flat_key_res_t fr = find_key_to_nl(p + 1, end, key, klen, &val_p, nullptr, &nl);
            if (AG_LIKELY(fr == FLAT_KEY_FOUND)) {
                double dv = 0.0;
                const char *val_end = val_p;
                bool ok_num = parse_json_double_inline(val_p, end, &dv, &val_end);
                const char *eol = cjsonl_find_byte(val_end, (size_t)(end - val_end), '\n');
                if (AG_LIKELY(ok_num)) {
                    if (AG_UNLIKELY(!cjsonl_dvec_push(samples, dv))) return false;
                    cnt++;
                    sum += dv;
                    if (dv < min_v) min_v = dv;
                    if (dv > max_v) max_v = dv;
                } else if ((size_t)(end - val_p) >= 4u && memcmp(val_p, "null", 4u) == 0 &&
                           (val_p + 4 == end || (unsigned char)val_p[4] <= ' ' ||
                            val_p[4] == ',' || val_p[4] == '}')) {
                    nulls++;
                }
                p = (eol != nullptr) ? (eol + 1) : end;
                continue;
            }
            if (fr == FLAT_KEY_MISSING) {
                missing++;
                p = (nl < end) ? (nl + 1) : end;
                continue;
            }
        }

        const char *eol = cjsonl_find_byte(p, (size_t)(end - p), '\n');
        size_t llen = (eol != nullptr) ? (size_t)(eol - p) : (size_t)(end - p);
        while (llen > 0u && p[llen - 1u] == '\r') llen--;
        if (llen > 0u) {
            cjsonl_row_t row;
            cjsonl_extract_line(&cfg->plan, p, llen, &row);
            const cjsonl_val_t *sv = &row.vals[cfg->stats_slot];
            double dv = 0.0;
            if (sv->kind == CJSONL_VAL_NUMBER && cjsonl_parse_double(sv->raw, sv->raw_len, &dv)) {
                if (AG_UNLIKELY(!cjsonl_dvec_push(samples, dv))) return false;
                cnt++;
                sum += dv;
                if (dv < min_v) min_v = dv;
                if (dv > max_v) max_v = dv;
            } else if (sv->kind == CJSONL_VAL_NULL) {
                nulls++;
            } else if (sv->kind == CJSONL_VAL_MISSING) {
                const char *s = skip_ws(p, p + llen);
                if (s < p + llen && *s == '{') {
                    missing++;
                }
            }
        }
        p = (eol != nullptr) ? (eol + 1) : end;
    }

    *count_io = cnt;
    if (nulls_io != nullptr) *nulls_io = nulls;
    if (missing_io != nullptr) *missing_io = missing;
    *sum_io = sum;
    *min_io = min_v;
    *max_io = max_v;
    return true;
}

bool cjsonl_scan_buf_stats_flat(const cjsonl_cfg_t *cfg, const char *buf, size_t len,
                                cjsonl_dvec_t *samples, uint64_t *count_io, double *sum_io,
                                double *min_io, double *max_io) {
    return cjsonl_scan_buf_stats_flat_ex(cfg, buf, len, samples, count_io, nullptr, nullptr, sum_io,
                                         min_io, max_io);
}

bool cjsonl_can_fast_flat_groupby_stats(const cjsonl_cfg_t *cfg) {
    if (cfg->mode != CJSONL_MODE_STATS || cfg->group_field == nullptr || cfg->pred_count != 0u ||
        cfg->has_since || cfg->has_until || cfg->plan.node_count != 1u || cfg->plan.auto_ts ||
        cfg->stats_slot == CJSONL_INVALID_SLOT || cfg->group_slot == CJSONL_INVALID_SLOT ||
        cfg->stats_slot == cfg->group_slot) {
        return false;
    }
    uint16_t es = cfg->plan.slot_edge[cfg->stats_slot];
    uint16_t eg = cfg->plan.slot_edge[cfg->group_slot];
    return es != CJSONL_INVALID_NODE && eg != CJSONL_INVALID_NODE &&
           is_flat_clean_key(&cfg->plan.edges[es]) && is_flat_clean_key(&cfg->plan.edges[eg]);
}

bool cjsonl_scan_buf_groupby_stats_flat(const cjsonl_cfg_t *cfg, const char *buf, size_t len,
                                        cjsonl_ht_t *ht, uint64_t *count_io) {
    (void)count_io;
    const cjsonl_trie_edge_t *es = &cfg->plan.edges[cfg->plan.slot_edge[cfg->stats_slot]];
    const cjsonl_trie_edge_t *eg = &cfg->plan.edges[cfg->plan.slot_edge[cfg->group_slot]];

    const char *p = buf;
    const char *end = buf + len;

    while (p < end) {
        if (AG_LIKELY(*p == '{')) {
            const char *obj_start = p + 1;
            const char *sval_p = nullptr;
            const char *spos = nullptr;
            const char *nl = nullptr;
            flat_key_res_t fr =
                find_key_to_nl(obj_start, end, es->key, es->key_len, &sval_p, &spos, &nl);
            if (AG_LIKELY(fr == FLAT_KEY_FOUND)) {
                double dv = 0.0;
                const char *val_end = sval_p;
                bool ok_num = parse_json_double_inline(sval_p, end, &dv, &val_end);
                const char *eol = cjsonl_find_byte(val_end, (size_t)(end - val_end), '\n');
                if (AG_LIKELY(ok_num)) {
                    const char *gval_p = nullptr;
                    if (AG_LIKELY(find_flat_top_key_clean_prefix(obj_start, spos, end, eg->key,
                                                                 eg->key_len, &gval_p))) {
                        // Fast unescaped string group key (guaranteed zero '\' in [obj_start, spos))
                        if (AG_LIKELY(gval_p < spos && *gval_p == '"')) {
                            const char *gs = gval_p + 1;
                            const char *gq = gs;
                            while (gq < spos && *gq != '"') gq++;
                            if (AG_LIKELY(gq < spos)) {
                                if (!cjsonl_ht_add_sample(ht, gs, (size_t)(gq - gs), dv)) {
                                    return false;
                                }
                                p = (eol != nullptr) ? (eol + 1) : end;
                                continue;
                            }
                        }
                    }
                    // Group key after stats key, missing, or non-string -> full line fallback
                    size_t llen = (eol != nullptr) ? (size_t)(eol - p) : (size_t)(end - p);
                    while (llen > 0u && p[llen - 1u] == '\r') llen--;
                    cjsonl_row_t row;
                    cjsonl_extract_line(&cfg->plan, p, llen, &row);
                    const cjsonl_val_t *gv = &row.vals[cfg->group_slot];
                    const char *gk = "null";
                    size_t gklen = 4u;
                    char ubuf[256];
                    char *heap = nullptr;
                    if (gv->kind == CJSONL_VAL_STRING) {
                        if (gv->raw_len >= 2u) {
                            const char *s = gv->raw + 1;
                            size_t slen = gv->raw_len - 2u;
                            if (!gv->has_escapes) {
                                gk = s;
                                gklen = slen;
                            } else {
                                char *dst = ubuf;
                                size_t cap = sizeof(ubuf);
                                if (slen > cap) {
                                    heap = (char *)malloc(slen);
                                    if (heap == nullptr) return false;
                                    dst = heap;
                                    cap = slen;
                                }
                                gk = dst;
                                gklen = cjsonl_unescape_json_str(s, slen, dst, cap);
                            }
                        } else {
                            gk = "";
                            gklen = 0;
                        }
                    } else if (gv->kind != CJSONL_VAL_MISSING && gv->kind != CJSONL_VAL_NULL) {
                        gk = gv->raw;
                        gklen = gv->raw_len;
                    }
                    bool ok_add = cjsonl_ht_add_sample(ht, gk, gklen, dv);
                    free(heap);
                    if (!ok_add) return false;
                }
                p = (eol != nullptr) ? (eol + 1) : end;
                continue;
            }
            if (fr == FLAT_KEY_MISSING) {
                p = (nl < end) ? (nl + 1) : end;
                continue;
            }
        }

        const char *eol = cjsonl_find_byte(p, (size_t)(end - p), '\n');
        size_t llen = (eol != nullptr) ? (size_t)(eol - p) : (size_t)(end - p);
        while (llen > 0u && p[llen - 1u] == '\r') llen--;
        if (llen > 0u) {
            cjsonl_row_t row;
            cjsonl_extract_line(&cfg->plan, p, llen, &row);
            const cjsonl_val_t *sv = &row.vals[cfg->stats_slot];
            double dv = 0.0;
            if (sv->kind == CJSONL_VAL_NUMBER && cjsonl_parse_double(sv->raw, sv->raw_len, &dv)) {
                const cjsonl_val_t *gv = &row.vals[cfg->group_slot];
                const char *gk = "null";
                size_t gklen = 4u;
                char ubuf[256];
                char *heap = nullptr;
                if (gv->kind == CJSONL_VAL_STRING) {
                    if (gv->raw_len >= 2u) {
                        const char *s = gv->raw + 1;
                        size_t slen = gv->raw_len - 2u;
                        if (!gv->has_escapes) {
                            gk = s;
                            gklen = slen;
                        } else {
                            char *dst = ubuf;
                            size_t cap = sizeof(ubuf);
                            if (slen > cap) {
                                heap = (char *)malloc(slen);
                                if (heap == nullptr) return false;
                                dst = heap;
                                cap = slen;
                            }
                            gk = dst;
                            gklen = cjsonl_unescape_json_str(s, slen, dst, cap);
                        }
                    } else {
                        gk = "";
                        gklen = 0;
                    }
                } else if (gv->kind != CJSONL_VAL_MISSING && gv->kind != CJSONL_VAL_NULL) {
                    gk = gv->raw;
                    gklen = gv->raw_len;
                }
                bool ok_add = cjsonl_ht_add_sample(ht, gk, gklen, dv);
                free(heap);
                if (!ok_add) return false;
            }
        }
        p = (eol != nullptr) ? (eol + 1) : end;
    }
    return true;
}
