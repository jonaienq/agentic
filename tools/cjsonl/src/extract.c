#include "cjsonl.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    if (len == 0 || s == nullptr) return false;
    const char *p = s;
    const char *end = s + len;

    bool neg = false;
    if (*p == '-') {
        neg = true;
        p++;
        if (p == end) return false;
    } else if (*p == '+') {
        p++;
        if (p == end) return false;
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

    // Fast path: exact IEEE-754 double without exponent and <= 15 digits
    if (AG_LIKELY(p == end && digits <= 15u && frac_digits <= 22u)) {
        double v = (double)mant;
        if (frac_digits > 0u) {
            v /= k_pow10[frac_digits];
        }
        *out = neg ? -v : v;
        return true;
    }

    // Fallback to strtod for exponents or >15 digits
    if (int_digits == 0 && frac_digits == 0) return false;
    char tmp[128];
    if (len >= sizeof(tmp)) return false;
    memcpy(tmp, s, len);
    tmp[len] = '\0';
    char *ep = nullptr;
    double v = strtod(tmp, &ep);
    if (ep != tmp + len || !isfinite(v)) return false;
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

bool cjsonl_extract_ts_ns(const cjsonl_cfg_t *cfg, const cjsonl_row_t *row, int64_t *out_ns) {
    if (cfg->ts_slot != CJSONL_INVALID_SLOT) {
        const cjsonl_val_t *v = &row->vals[cfg->ts_slot];
        if (v->kind != CJSONL_VAL_STRING && v->kind != CJSONL_VAL_NUMBER) return false;
        return cjsonl_parse_ts_ns(v->raw, v->raw_len, out_ns);
    }
    for (size_t i = 0; i < 4u; ++i) {
        uint16_t sid = cfg->plan.auto_ts_slots[i];
        if (sid == CJSONL_INVALID_SLOT) continue;
        const cjsonl_val_t *v = &row->vals[sid];
        if (v->kind == CJSONL_VAL_STRING || v->kind == CJSONL_VAL_NUMBER) {
            if (cjsonl_parse_ts_ns(v->raw, v->raw_len, out_ns)) {
                return true;
            }
        }
    }
    return false;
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
            if (fcfg->preds[i].slot_id == sid && !eval_single_pred(&fcfg->preds[i], val)) {
                ctx->rejected = true;
                ctx->done = true;
                return;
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

void cjsonl_extract_line(const cjsonl_plan_t *plan, const char *line, size_t len,
                         cjsonl_row_t *row) {
    // Only zero active slots (fast for typical 1-8 slots)
    for (uint16_t i = 0; i < plan->slot_count; ++i) {
        row->vals[i].kind = CJSONL_VAL_MISSING;
        row->vals[i].raw = nullptr;
        row->vals[i].raw_len = 0;
        row->vals[i].has_escapes = false;
    }
    if (plan->slot_count == 0) return;

    const char *end = line + len;
    const char *p = skip_ws(line, end);
    if (p >= end || (*p != '{' && *p != '[')) return;

    scan_ctx_t ctx = {
        .plan = plan,
        .filter_cfg = nullptr,
        .row = row,
        .found_req = 0,
        .found_ts = !plan->auto_ts,
        .done = false,
        .rejected = false,
    };
    (void)scan_container(&ctx, 0, p, end, false, 0);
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
    if (op_p[0] == '=' && op_p[1] == '=') {
        op = CJSONL_OP_EQ;
        rhs = op_p + 2;
    } else if (op_p[0] == '=') {
        op = CJSONL_OP_EQ;
        rhs = op_p + 1;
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

    cfg->preds[cfg->pred_count++] = (cjsonl_pred_t){
        .slot_id = sid,
        .op = op,
        .rhs = rcopy,
        .rhs_len = rlen,
        .rhs_num = rnum,
        .rhs_is_num = ris_num,
        .rhs_is_null = ris_null,
        .can_prefilter = prefilter,
    };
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
            double dv = 0.0;
            if (!cjsonl_parse_double(v->raw, v->raw_len, &dv)) return false;
            if (pr->op == CJSONL_OP_GT) return dv > pr->rhs_num;
            if (pr->op == CJSONL_OP_GE) return dv >= pr->rhs_num;
            if (pr->op == CJSONL_OP_LT) return dv < pr->rhs_num;
            return dv <= pr->rhs_num;
        }
        case CJSONL_OP_CONTAINS:
            return val_contains_pred(v, pr);
        case CJSONL_OP_NOT_CONTAINS:
            return !val_contains_pred(v, pr);
        case CJSONL_OP_EXISTS:
            return v->kind != CJSONL_VAL_MISSING && v->kind != CJSONL_VAL_NULL;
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

bool cjsonl_extract_and_filter(const cjsonl_cfg_t *cfg, const char *line, size_t len,
                               cjsonl_row_t *row) {
    const cjsonl_plan_t *plan = &cfg->plan;
    for (uint16_t i = 0; i < plan->slot_count; ++i) {
        row->vals[i].kind = CJSONL_VAL_MISSING;
        row->vals[i].raw = nullptr;
        row->vals[i].raw_len = 0;
        row->vals[i].has_escapes = false;
    }

    const char *end = line + len;
    const char *p = skip_ws(line, end);
    if (p < end && (*p == '{' || *p == '[')) {
        scan_ctx_t ctx = {
            .plan = plan,
            .filter_cfg = (cfg->pred_count > 0) ? cfg : nullptr,
            .row = row,
            .found_req = 0,
            .found_ts = !plan->auto_ts,
            .done = false,
            .rejected = false,
        };
        (void)scan_container(&ctx, 0, p, end, false, 0);
        if (ctx.rejected) return false;
    }

    if (cfg->pred_count > 0 || cfg->has_since || cfg->has_until) {
        return cjsonl_eval_row(cfg, row);
    }
    return true;
}
