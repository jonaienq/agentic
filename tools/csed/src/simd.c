#include "csed.h"

#include <string.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__x86_64__)
#include <immintrin.h>
#endif

// Pure expression lowercase helper (avoids GCC always_inline target-option mismatch)
#define CSED_TOLOWER_U8(c)                                                                         \
    ((unsigned char)(((unsigned char)(c) >= 'A' && (unsigned char)(c) <= 'Z')                      \
                         ? ((unsigned char)(c) | 0x20u)                                            \
                         : (unsigned char)(c)))

static bool csed_memeq_ci_lower(const char *hay, const char *needle_lower, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        if (CSED_TOLOWER_U8(hay[i]) != (unsigned char)needle_lower[i]) {
            return false;
        }
    }
    return true;
}

#if defined(__x86_64__)

#if defined(__AVX512F__) && defined(__AVX512BW__)
#define CSED_X86_STATIC_AVX512 1
#define CSED_TARGET_AVX512
#elif defined(__AVX2__)
#define CSED_X86_STATIC_AVX2 1
#define CSED_TARGET_AVX2
#else
#define CSED_X86_DISPATCH 1
#define CSED_TARGET_AVX2 __attribute__((target("avx2,popcnt"), noinline))
#define CSED_TARGET_AVX512 __attribute__((target("avx512f,avx512bw,popcnt"), noinline))

enum : uint32_t {
    CSED_X86_INIT = 1u << 0,
    CSED_X86_AVX2 = 1u << 1,
    CSED_X86_AVX512BW = 1u << 2,
};

static _Atomic uint32_t g_csed_x86_caps = 0;

static inline void csed_cpuid(uint32_t leaf, uint32_t subleaf, uint32_t *eax, uint32_t *ebx,
                              uint32_t *ecx, uint32_t *edx) {
    __asm__ volatile("cpuid"
                     : "=a"(*eax), "=b"(*ebx), "=c"(*ecx), "=d"(*edx)
                     : "a"(leaf), "c"(subleaf));
}

static inline uint64_t csed_xgetbv0(void) {
    uint32_t eax = 0;
    uint32_t edx = 0;
    __asm__ volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0u));
    return ((uint64_t)edx << 32) | eax;
}

static uint32_t csed_x86_detect_caps(void) {
    uint32_t c = atomic_load_explicit(&g_csed_x86_caps, memory_order_relaxed);
    if (AG_LIKELY(c != 0u)) {
        return c;
    }
    uint32_t caps = CSED_X86_INIT;
    uint32_t eax = 0, ebx = 0, ecx = 0, edx = 0;
    csed_cpuid(0u, 0u, &eax, &ebx, &ecx, &edx);
    if (eax >= 7u) {
        csed_cpuid(1u, 0u, &eax, &ebx, &ecx, &edx);
        bool popcnt = (ecx & (1u << 23)) != 0u;
        bool osxsave = (ecx & (1u << 27)) != 0u;
        bool avx = (ecx & (1u << 28)) != 0u;
        if (popcnt && osxsave && avx) {
            uint64_t xcr0 = csed_xgetbv0();
            bool ymm_ok = (xcr0 & 0x6ULL) == 0x6ULL;
            bool zmm_ok = (xcr0 & 0xE6ULL) == 0xE6ULL;
            csed_cpuid(7u, 0u, &eax, &ebx, &ecx, &edx);
            if (ymm_ok && (ebx & (1u << 5)) != 0u) {
                caps |= CSED_X86_AVX2;
            }
            if (zmm_ok && (ebx & (1u << 16)) != 0u && (ebx & (1u << 30)) != 0u) {
                caps |= CSED_X86_AVX512BW;
            }
        }
    }
    atomic_store_explicit(&g_csed_x86_caps, caps, memory_order_relaxed);
    return caps;
}
#endif

typedef struct {
    uint8_t lo;
    uint8_t span;
    uint8_t delta;
} csed_lut_run_t;

// Decompose a 256-byte LUT into disjoint contiguous runs where (lut[c] - c) is constant != 0.
// Returns number of runs, or > max_runs if the LUT exceeds max_runs.
static size_t csed_lut_find_runs(const uint8_t *lut, csed_lut_run_t *runs, size_t max_runs) {
    size_t n = 0;
    size_t c = 0;
    while (c < 256u) {
        uint8_t d = (uint8_t)(lut[c] - (uint8_t)c);
        if (d == 0u) {
            c++;
            continue;
        }
        size_t start = c;
        c++;
        while (c < 256u && (uint8_t)(lut[c] - (uint8_t)c) == d) {
            c++;
        }
        if (n >= max_runs) {
            return max_runs + 1u;
        }
        runs[n].lo = (uint8_t)start;
        runs[n].span = (uint8_t)(c - 1u - start);
        runs[n].delta = d;
        n++;
    }
    return n;
}

static void translit_scalar(unsigned char *dst, const unsigned char *src, size_t len,
                            const uint8_t *lut) {
    size_t i = 0;
    for (; i + 4u <= len; i += 4u) {
        dst[i] = lut[src[i]];
        dst[i + 1u] = lut[src[i + 1u]];
        dst[i + 2u] = lut[src[i + 2u]];
        dst[i + 3u] = lut[src[i + 3u]];
    }
    for (; i < len; ++i) {
        dst[i] = lut[src[i]];
    }
}

// ---------------------------------------------------------------------------
// x86-64 SSE2 baseline kernels
// ---------------------------------------------------------------------------
#if defined(CSED_X86_DISPATCH)

static const char *memchr_sse2(const char *buf, uint8_t needle, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t i = 0;
    if (len >= 16u) {
        __m128i vn = _mm_set1_epi8((char)needle);
        for (; i + 16u <= len; i += 16u) {
            uint32_t m = (uint32_t)_mm_movemask_epi8(
                _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)(const void *)(p + i)), vn));
            if (m != 0u) {
                return (const char *)(p + i + (unsigned)__builtin_ctz(m));
            }
        }
    }
    for (; i < len; ++i) {
        if (p[i] == needle) {
            return (const char *)(p + i);
        }
    }
    return nullptr;
}

static const char *memrchr_sse2(const char *buf, uint8_t needle, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t i = len;
    if (i >= 16u) {
        __m128i vn = _mm_set1_epi8((char)needle);
        while (i >= 16u) {
            i -= 16u;
            uint32_t m = (uint32_t)_mm_movemask_epi8(
                _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)(const void *)(p + i)), vn));
            if (m != 0u) {
                return (const char *)(p + i + (31u - (unsigned)__builtin_clz(m)));
            }
        }
    }
    while (i > 0u) {
        --i;
        if (p[i] == needle) {
            return (const char *)(p + i);
        }
    }
    return nullptr;
}

static size_t count_nl_sse2(const char *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t total = 0;
    size_t i = 0;
    if (len >= 16u) {
        __m128i vnl = _mm_set1_epi8('\n');
        __m128i zero = _mm_setzero_si128();
        while (i + 64u <= len) {
            size_t blocks = (len - i) / 64u;
            if (blocks > 255u) {
                blocks = 255u;
            }
            __m128i a0 = zero, a1 = zero, a2 = zero, a3 = zero;
            for (size_t b = 0; b < blocks; ++b, i += 64u) {
                a0 = _mm_sub_epi8(
                    a0, _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)(const void *)(p + i)), vnl));
                a1 = _mm_sub_epi8(
                    a1,
                    _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)(const void *)(p + i + 16u)),
                                   vnl));
                a2 = _mm_sub_epi8(
                    a2,
                    _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)(const void *)(p + i + 32u)),
                                   vnl));
                a3 = _mm_sub_epi8(
                    a3,
                    _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)(const void *)(p + i + 48u)),
                                   vnl));
            }
            __m128i s = _mm_add_epi64(
                _mm_add_epi64(_mm_sad_epu8(a0, zero), _mm_sad_epu8(a1, zero)),
                _mm_add_epi64(_mm_sad_epu8(a2, zero), _mm_sad_epu8(a3, zero)));
            total += (size_t)_mm_cvtsi128_si64(s) +
                     (size_t)_mm_cvtsi128_si64(_mm_srli_si128(s, 8));
        }
        for (; i + 16u <= len; i += 16u) {
            uint32_t m = (uint32_t)_mm_movemask_epi8(
                _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)(const void *)(p + i)), vnl));
            total += (size_t)__builtin_popcount(m);
        }
    }
    for (; i < len; ++i) {
        total += (size_t)(p[i] == '\n');
    }
    return total;
}

static const char *find_lit_cs_sse2(const char *hay, size_t hlen, const char *needle, size_t nlen) {
    uint8_t first = (uint8_t)needle[0];
    uint8_t last = (uint8_t)needle[nlen - 1u];
    size_t last_off = nlen - 1u;
    size_t limit = hlen - nlen + 1u;
    size_t i = 0;

    if (limit >= 16u) {
        __m128i vfirst = _mm_set1_epi8((char)first);
        __m128i vlast = _mm_set1_epi8((char)last);
        for (; i + 16u <= limit; i += 16u) {
            __m128i h0 = _mm_loadu_si128((const __m128i *)(const void *)(hay + i));
            __m128i h1 = _mm_loadu_si128((const __m128i *)(const void *)(hay + i + last_off));
            uint32_t mask = (uint32_t)_mm_movemask_epi8(
                _mm_and_si128(_mm_cmpeq_epi8(h0, vfirst), _mm_cmpeq_epi8(h1, vlast)));
            while (AG_UNLIKELY(mask != 0u)) {
                size_t bit = (size_t)__builtin_ctz(mask);
                if (nlen <= 2u || memcmp(hay + i + bit + 1u, needle + 1u, nlen - 2u) == 0) {
                    return hay + i + bit;
                }
                mask &= mask - 1u;
            }
        }
    }
    for (; i < limit; ++i) {
        if ((uint8_t)hay[i] == first && (uint8_t)hay[i + last_off] == last &&
            (nlen <= 2u || memcmp(hay + i + 1u, needle + 1u, nlen - 2u) == 0)) {
            return hay + i;
        }
    }
    return nullptr;
}

static const char *find_lit_ci_sse2(const char *hay, size_t hlen, const char *needle_lower,
                                    size_t nlen) {
    uint8_t first_lo = (uint8_t)needle_lower[0];
    uint8_t last_lo = (uint8_t)needle_lower[nlen - 1u];
    uint8_t m0 = (first_lo >= 'a' && first_lo <= 'z') ? 0x20u : 0x00u;
    uint8_t m1 = (last_lo >= 'a' && last_lo <= 'z') ? 0x20u : 0x00u;
    size_t last_off = nlen - 1u;
    size_t limit = hlen - nlen + 1u;
    size_t i = 0;

    if (limit >= 16u) {
        __m128i vfirst = _mm_set1_epi8((char)first_lo);
        __m128i vlast = _mm_set1_epi8((char)last_lo);
        __m128i vm0 = _mm_set1_epi8((char)m0);
        __m128i vm1 = _mm_set1_epi8((char)m1);
        for (; i + 16u <= limit; i += 16u) {
            __m128i h0 = _mm_or_si128(_mm_loadu_si128((const __m128i *)(const void *)(hay + i)), vm0);
            __m128i h1 = _mm_or_si128(
                _mm_loadu_si128((const __m128i *)(const void *)(hay + i + last_off)), vm1);
            uint32_t mask = (uint32_t)_mm_movemask_epi8(
                _mm_and_si128(_mm_cmpeq_epi8(h0, vfirst), _mm_cmpeq_epi8(h1, vlast)));
            while (AG_UNLIKELY(mask != 0u)) {
                size_t bit = (size_t)__builtin_ctz(mask);
                const char *cand = hay + i + bit;
                if (nlen <= 2u || csed_memeq_ci_lower(cand + 1u, needle_lower + 1u, nlen - 2u)) {
                    return cand;
                }
                mask &= mask - 1u;
            }
        }
    }
    for (; i < limit; ++i) {
        if (((uint8_t)hay[i] | m0) == first_lo && ((uint8_t)hay[i + last_off] | m1) == last_lo &&
            (nlen <= 2u || csed_memeq_ci_lower(hay + i + 1u, needle_lower + 1u, nlen - 2u))) {
            return hay + i;
        }
    }
    return nullptr;
}

static void translit_runs_sse2(unsigned char *dst, const unsigned char *src, size_t len,
                               const csed_lut_run_t *runs, size_t nruns, const uint8_t *lut) {
    size_t i = 0;
    const __m128i zero = _mm_setzero_si128();
    if (nruns == 1u) {
        const __m128i vlo = _mm_set1_epi8((char)runs[0].lo);
        const __m128i vspan = _mm_set1_epi8((char)runs[0].span);
        const __m128i vdelta = _mm_set1_epi8((char)runs[0].delta);
        for (; i + 16u <= len; i += 16u) {
            __m128i v = _mm_loadu_si128((const __m128i *)(const void *)(src + i));
            __m128i in = _mm_cmpeq_epi8(_mm_subs_epu8(_mm_sub_epi8(v, vlo), vspan), zero);
            __m128i out = _mm_add_epi8(v, _mm_and_si128(in, vdelta));
            _mm_storeu_si128((__m128i *)(void *)(dst + i), out);
        }
    } else {
        __m128i vlo[4], vspan[4], vdelta[4];
        for (size_t k = 0; k < nruns; ++k) {
            vlo[k] = _mm_set1_epi8((char)runs[k].lo);
            vspan[k] = _mm_set1_epi8((char)runs[k].span);
            vdelta[k] = _mm_set1_epi8((char)runs[k].delta);
        }
        for (; i + 16u <= len; i += 16u) {
            __m128i v = _mm_loadu_si128((const __m128i *)(const void *)(src + i));
            __m128i adj = zero;
            for (size_t k = 0; k < nruns; ++k) {
                __m128i in = _mm_cmpeq_epi8(_mm_subs_epu8(_mm_sub_epi8(v, vlo[k]), vspan[k]), zero);
                adj = _mm_or_si128(adj, _mm_and_si128(in, vdelta[k]));
            }
            _mm_storeu_si128((__m128i *)(void *)(dst + i), _mm_add_epi8(v, adj));
        }
    }
    if (i < len) {
        translit_scalar(dst + i, src + i, len - i, lut);
    }
}

#endif // CSED_X86_DISPATCH

// ---------------------------------------------------------------------------
// x86-64 AVX2 kernels (32 bytes/iter)
// ---------------------------------------------------------------------------
#if defined(CSED_X86_DISPATCH) || defined(CSED_X86_STATIC_AVX2)

CSED_TARGET_AVX2 static const char *memchr_avx2(const char *buf, uint8_t needle, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t i = 0;
    if (len >= 32u) {
        __m256i vn = _mm256_set1_epi8((char)needle);
        for (; i + 32u <= len; i += 32u) {
            uint32_t m = (uint32_t)_mm256_movemask_epi8(
                _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(const void *)(p + i)), vn));
            if (m != 0u) {
                return (const char *)(p + i + (unsigned)__builtin_ctz(m));
            }
        }
    }
    if (i + 16u <= len) {
        __m128i vn = _mm_set1_epi8((char)needle);
        uint32_t m = (uint32_t)_mm_movemask_epi8(
            _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)(const void *)(p + i)), vn));
        if (m != 0u) {
            return (const char *)(p + i + (unsigned)__builtin_ctz(m));
        }
        i += 16u;
    }
    for (; i < len; ++i) {
        if (p[i] == needle) {
            return (const char *)(p + i);
        }
    }
    return nullptr;
}

CSED_TARGET_AVX2 static const char *memrchr_avx2(const char *buf, uint8_t needle, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t i = len;
    if (i >= 32u) {
        __m256i vn = _mm256_set1_epi8((char)needle);
        while (i >= 32u) {
            i -= 32u;
            uint32_t m = (uint32_t)_mm256_movemask_epi8(
                _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(const void *)(p + i)), vn));
            if (m != 0u) {
                return (const char *)(p + i + (31u - (unsigned)__builtin_clz(m)));
            }
        }
    }
    if (i >= 16u) {
        i -= 16u;
        __m128i vn = _mm_set1_epi8((char)needle);
        uint32_t m = (uint32_t)_mm_movemask_epi8(
            _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)(const void *)(p + i)), vn));
        if (m != 0u) {
            return (const char *)(p + i + (31u - (unsigned)__builtin_clz(m)));
        }
    }
    while (i > 0u) {
        --i;
        if (p[i] == needle) {
            return (const char *)(p + i);
        }
    }
    return nullptr;
}

CSED_TARGET_AVX2 static size_t count_nl_avx2(const char *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t total = 0;
    size_t i = 0;
    if (len >= 32u) {
        __m256i vnl = _mm256_set1_epi8('\n');
        __m256i zero = _mm256_setzero_si256();
        while (i + 128u <= len) {
            size_t blocks = (len - i) / 128u;
            if (blocks > 255u) {
                blocks = 255u;
            }
            __m256i a0 = zero, a1 = zero, a2 = zero, a3 = zero;
            for (size_t b = 0; b < blocks; ++b, i += 128u) {
                a0 = _mm256_sub_epi8(
                    a0, _mm256_cmpeq_epi8(
                            _mm256_loadu_si256((const __m256i *)(const void *)(p + i)), vnl));
                a1 = _mm256_sub_epi8(
                    a1,
                    _mm256_cmpeq_epi8(
                        _mm256_loadu_si256((const __m256i *)(const void *)(p + i + 32u)), vnl));
                a2 = _mm256_sub_epi8(
                    a2,
                    _mm256_cmpeq_epi8(
                        _mm256_loadu_si256((const __m256i *)(const void *)(p + i + 64u)), vnl));
                a3 = _mm256_sub_epi8(
                    a3,
                    _mm256_cmpeq_epi8(
                        _mm256_loadu_si256((const __m256i *)(const void *)(p + i + 96u)), vnl));
            }
            __m256i sum = _mm256_add_epi64(
                _mm256_add_epi64(_mm256_sad_epu8(a0, zero), _mm256_sad_epu8(a1, zero)),
                _mm256_add_epi64(_mm256_sad_epu8(a2, zero), _mm256_sad_epu8(a3, zero)));
            __m128i lo = _mm256_castsi256_si128(sum);
            __m128i hi = _mm256_extracti128_si256(sum, 1);
            __m128i s128 = _mm_add_epi64(lo, hi);
            total += (size_t)_mm_cvtsi128_si64(s128) +
                     (size_t)_mm_cvtsi128_si64(_mm_srli_si128(s128, 8));
        }
        for (; i + 32u <= len; i += 32u) {
            uint32_t m = (uint32_t)_mm256_movemask_epi8(
                _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(const void *)(p + i)), vnl));
            total += (size_t)__builtin_popcount(m);
        }
    }
    if (i + 16u <= len) {
        __m128i vnl = _mm_set1_epi8('\n');
        uint32_t m = (uint32_t)_mm_movemask_epi8(
            _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)(const void *)(p + i)), vnl));
        total += (size_t)__builtin_popcount(m);
        i += 16u;
    }
    for (; i < len; ++i) {
        total += (size_t)(p[i] == '\n');
    }
    return total;
}

CSED_TARGET_AVX2 static const char *find_lit_cs_avx2(const char *hay, size_t hlen,
                                                     const char *needle, size_t nlen) {
    uint8_t first = (uint8_t)needle[0];
    uint8_t last = (uint8_t)needle[nlen - 1u];
    size_t last_off = nlen - 1u;
    size_t limit = hlen - nlen + 1u;
    size_t i = 0;

    if (limit >= 32u) {
        __m256i vfirst = _mm256_set1_epi8((char)first);
        __m256i vlast = _mm256_set1_epi8((char)last);
        for (; i + 32u <= limit; i += 32u) {
            __m256i h0 = _mm256_loadu_si256((const __m256i *)(const void *)(hay + i));
            __m256i h1 = _mm256_loadu_si256((const __m256i *)(const void *)(hay + i + last_off));
            uint32_t mask = (uint32_t)_mm256_movemask_epi8(
                _mm256_and_si256(_mm256_cmpeq_epi8(h0, vfirst), _mm256_cmpeq_epi8(h1, vlast)));
            while (AG_UNLIKELY(mask != 0u)) {
                size_t bit = (size_t)__builtin_ctz(mask);
                if (nlen <= 2u || memcmp(hay + i + bit + 1u, needle + 1u, nlen - 2u) == 0) {
                    return hay + i + bit;
                }
                mask &= mask - 1u;
            }
        }
    }
    if (i + 16u <= limit) {
        __m128i vfirst = _mm_set1_epi8((char)first);
        __m128i vlast = _mm_set1_epi8((char)last);
        __m128i h0 = _mm_loadu_si128((const __m128i *)(const void *)(hay + i));
        __m128i h1 = _mm_loadu_si128((const __m128i *)(const void *)(hay + i + last_off));
        uint32_t mask = (uint32_t)_mm_movemask_epi8(
            _mm_and_si128(_mm_cmpeq_epi8(h0, vfirst), _mm_cmpeq_epi8(h1, vlast)));
        while (AG_UNLIKELY(mask != 0u)) {
            size_t bit = (size_t)__builtin_ctz(mask);
            if (nlen <= 2u || memcmp(hay + i + bit + 1u, needle + 1u, nlen - 2u) == 0) {
                return hay + i + bit;
            }
            mask &= mask - 1u;
        }
        i += 16u;
    }
    for (; i < limit; ++i) {
        if ((uint8_t)hay[i] == first && (uint8_t)hay[i + last_off] == last &&
            (nlen <= 2u || memcmp(hay + i + 1u, needle + 1u, nlen - 2u) == 0)) {
            return hay + i;
        }
    }
    return nullptr;
}

CSED_TARGET_AVX2 static const char *find_lit_ci_avx2(const char *hay, size_t hlen,
                                                     const char *needle_lower, size_t nlen) {
    uint8_t first_lo = (uint8_t)needle_lower[0];
    uint8_t last_lo = (uint8_t)needle_lower[nlen - 1u];
    uint8_t m0 = (first_lo >= 'a' && first_lo <= 'z') ? 0x20u : 0x00u;
    uint8_t m1 = (last_lo >= 'a' && last_lo <= 'z') ? 0x20u : 0x00u;
    size_t last_off = nlen - 1u;
    size_t limit = hlen - nlen + 1u;
    size_t i = 0;

    if (limit >= 32u) {
        __m256i vfirst = _mm256_set1_epi8((char)first_lo);
        __m256i vlast = _mm256_set1_epi8((char)last_lo);
        __m256i vm0 = _mm256_set1_epi8((char)m0);
        __m256i vm1 = _mm256_set1_epi8((char)m1);
        for (; i + 32u <= limit; i += 32u) {
            __m256i h0 =
                _mm256_or_si256(_mm256_loadu_si256((const __m256i *)(const void *)(hay + i)), vm0);
            __m256i h1 = _mm256_or_si256(
                _mm256_loadu_si256((const __m256i *)(const void *)(hay + i + last_off)), vm1);
            uint32_t mask = (uint32_t)_mm256_movemask_epi8(
                _mm256_and_si256(_mm256_cmpeq_epi8(h0, vfirst), _mm256_cmpeq_epi8(h1, vlast)));
            while (AG_UNLIKELY(mask != 0u)) {
                size_t bit = (size_t)__builtin_ctz(mask);
                const char *cand = hay + i + bit;
                if (nlen <= 2u || csed_memeq_ci_lower(cand + 1u, needle_lower + 1u, nlen - 2u)) {
                    return cand;
                }
                mask &= mask - 1u;
            }
        }
    }
    if (i + 16u <= limit) {
        __m128i vfirst = _mm_set1_epi8((char)first_lo);
        __m128i vlast = _mm_set1_epi8((char)last_lo);
        __m128i vm0 = _mm_set1_epi8((char)m0);
        __m128i vm1 = _mm_set1_epi8((char)m1);
        __m128i h0 = _mm_or_si128(_mm_loadu_si128((const __m128i *)(const void *)(hay + i)), vm0);
        __m128i h1 = _mm_or_si128(
            _mm_loadu_si128((const __m128i *)(const void *)(hay + i + last_off)), vm1);
        uint32_t mask = (uint32_t)_mm_movemask_epi8(
            _mm_and_si128(_mm_cmpeq_epi8(h0, vfirst), _mm_cmpeq_epi8(h1, vlast)));
        while (AG_UNLIKELY(mask != 0u)) {
            size_t bit = (size_t)__builtin_ctz(mask);
            const char *cand = hay + i + bit;
            if (nlen <= 2u || csed_memeq_ci_lower(cand + 1u, needle_lower + 1u, nlen - 2u)) {
                return cand;
            }
            mask &= mask - 1u;
        }
        i += 16u;
    }
    for (; i < limit; ++i) {
        if (((uint8_t)hay[i] | m0) == first_lo && ((uint8_t)hay[i + last_off] | m1) == last_lo &&
            (nlen <= 2u || csed_memeq_ci_lower(hay + i + 1u, needle_lower + 1u, nlen - 2u))) {
            return hay + i;
        }
    }
    return nullptr;
}

CSED_TARGET_AVX2 static void translit_runs_avx2(unsigned char *dst, const unsigned char *src,
                                                size_t len, const csed_lut_run_t *runs,
                                                size_t nruns, const uint8_t *lut) {
    size_t i = 0;
    const __m256i zero = _mm256_setzero_si256();
    if (nruns == 1u) {
        const __m256i vlo = _mm256_set1_epi8((char)runs[0].lo);
        const __m256i vspan = _mm256_set1_epi8((char)runs[0].span);
        const __m256i vdelta = _mm256_set1_epi8((char)runs[0].delta);
        for (; i + 32u <= len; i += 32u) {
            __m256i v = _mm256_loadu_si256((const __m256i *)(const void *)(src + i));
            __m256i in = _mm256_cmpeq_epi8(_mm256_subs_epu8(_mm256_sub_epi8(v, vlo), vspan), zero);
            __m256i out = _mm256_add_epi8(v, _mm256_and_si256(in, vdelta));
            _mm256_storeu_si256((__m256i *)(void *)(dst + i), out);
        }
    } else {
        __m256i vlo[4], vspan[4], vdelta[4];
        for (size_t k = 0; k < nruns; ++k) {
            vlo[k] = _mm256_set1_epi8((char)runs[k].lo);
            vspan[k] = _mm256_set1_epi8((char)runs[k].span);
            vdelta[k] = _mm256_set1_epi8((char)runs[k].delta);
        }
        for (; i + 32u <= len; i += 32u) {
            __m256i v = _mm256_loadu_si256((const __m256i *)(const void *)(src + i));
            __m256i adj = zero;
            for (size_t k = 0; k < nruns; ++k) {
                __m256i in =
                    _mm256_cmpeq_epi8(_mm256_subs_epu8(_mm256_sub_epi8(v, vlo[k]), vspan[k]), zero);
                adj = _mm256_or_si256(adj, _mm256_and_si256(in, vdelta[k]));
            }
            _mm256_storeu_si256((__m256i *)(void *)(dst + i), _mm256_add_epi8(v, adj));
        }
    }
    if (i < len) {
        translit_scalar(dst + i, src + i, len - i, lut);
    }
}

#endif // CSED_X86_DISPATCH || CSED_X86_STATIC_AVX2

// ---------------------------------------------------------------------------
// x86-64 AVX-512BW kernels (64 bytes/iter)
// ---------------------------------------------------------------------------
#if defined(CSED_X86_DISPATCH) || defined(CSED_X86_STATIC_AVX512)

CSED_TARGET_AVX512 static const char *memchr_avx512(const char *buf, uint8_t needle, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t i = 0;
    if (len >= 64u) {
        __m512i vn = _mm512_set1_epi8((char)needle);
        for (; i + 64u <= len; i += 64u) {
            uint64_t m =
                (uint64_t)_mm512_cmpeq_epi8_mask(_mm512_loadu_si512((const void *)(p + i)), vn);
            if (m != 0u) {
                return (const char *)(p + i + (unsigned)__builtin_ctzll(m));
            }
        }
    }
    if (i + 32u <= len) {
        __m256i vn = _mm256_set1_epi8((char)needle);
        uint32_t m = (uint32_t)_mm256_movemask_epi8(
            _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(const void *)(p + i)), vn));
        if (m != 0u) {
            return (const char *)(p + i + (unsigned)__builtin_ctz(m));
        }
        i += 32u;
    }
    if (i + 16u <= len) {
        __m128i vn = _mm_set1_epi8((char)needle);
        uint32_t m = (uint32_t)_mm_movemask_epi8(
            _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)(const void *)(p + i)), vn));
        if (m != 0u) {
            return (const char *)(p + i + (unsigned)__builtin_ctz(m));
        }
        i += 16u;
    }
    for (; i < len; ++i) {
        if (p[i] == needle) {
            return (const char *)(p + i);
        }
    }
    return nullptr;
}

CSED_TARGET_AVX512 static const char *memrchr_avx512(const char *buf, uint8_t needle, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t i = len;
    if (i >= 64u) {
        __m512i vn = _mm512_set1_epi8((char)needle);
        while (i >= 64u) {
            i -= 64u;
            uint64_t m =
                (uint64_t)_mm512_cmpeq_epi8_mask(_mm512_loadu_si512((const void *)(p + i)), vn);
            if (m != 0u) {
                return (const char *)(p + i + (63u - (unsigned)__builtin_clzll(m)));
            }
        }
    }
    if (i >= 32u) {
        i -= 32u;
        __m256i vn = _mm256_set1_epi8((char)needle);
        uint32_t m = (uint32_t)_mm256_movemask_epi8(
            _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(const void *)(p + i)), vn));
        if (m != 0u) {
            return (const char *)(p + i + (31u - (unsigned)__builtin_clz(m)));
        }
    }
    if (i >= 16u) {
        i -= 16u;
        __m128i vn = _mm_set1_epi8((char)needle);
        uint32_t m = (uint32_t)_mm_movemask_epi8(
            _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)(const void *)(p + i)), vn));
        if (m != 0u) {
            return (const char *)(p + i + (31u - (unsigned)__builtin_clz(m)));
        }
    }
    while (i > 0u) {
        --i;
        if (p[i] == needle) {
            return (const char *)(p + i);
        }
    }
    return nullptr;
}

CSED_TARGET_AVX512 static size_t count_nl_avx512(const char *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t total = 0;
    size_t i = 0;
    if (len >= 64u) {
        __m512i vnl = _mm512_set1_epi8('\n');
        for (; i + 256u <= len; i += 256u) {
            uint64_t m0 =
                (uint64_t)_mm512_cmpeq_epi8_mask(_mm512_loadu_si512((const void *)(p + i)), vnl);
            uint64_t m1 = (uint64_t)_mm512_cmpeq_epi8_mask(
                _mm512_loadu_si512((const void *)(p + i + 64u)), vnl);
            uint64_t m2 = (uint64_t)_mm512_cmpeq_epi8_mask(
                _mm512_loadu_si512((const void *)(p + i + 128u)), vnl);
            uint64_t m3 = (uint64_t)_mm512_cmpeq_epi8_mask(
                _mm512_loadu_si512((const void *)(p + i + 192u)), vnl);
            total += (size_t)__builtin_popcountll(m0) + (size_t)__builtin_popcountll(m1) +
                     (size_t)__builtin_popcountll(m2) + (size_t)__builtin_popcountll(m3);
        }
        for (; i + 64u <= len; i += 64u) {
            uint64_t m =
                (uint64_t)_mm512_cmpeq_epi8_mask(_mm512_loadu_si512((const void *)(p + i)), vnl);
            total += (size_t)__builtin_popcountll(m);
        }
    }
    if (i + 32u <= len) {
        __m256i vnl = _mm256_set1_epi8('\n');
        uint32_t m = (uint32_t)_mm256_movemask_epi8(
            _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(const void *)(p + i)), vnl));
        total += (size_t)__builtin_popcount(m);
        i += 32u;
    }
    if (i + 16u <= len) {
        __m128i vnl = _mm_set1_epi8('\n');
        uint32_t m = (uint32_t)_mm_movemask_epi8(
            _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)(const void *)(p + i)), vnl));
        total += (size_t)__builtin_popcount(m);
        i += 16u;
    }
    for (; i < len; ++i) {
        total += (size_t)(p[i] == '\n');
    }
    return total;
}

CSED_TARGET_AVX512 static const char *find_lit_cs_avx512(const char *hay, size_t hlen,
                                                         const char *needle, size_t nlen) {
    uint8_t first = (uint8_t)needle[0];
    uint8_t last = (uint8_t)needle[nlen - 1u];
    size_t last_off = nlen - 1u;
    size_t limit = hlen - nlen + 1u;
    size_t i = 0;

    if (limit >= 64u) {
        __m512i vfirst = _mm512_set1_epi8((char)first);
        __m512i vlast = _mm512_set1_epi8((char)last);
        for (; i + 64u <= limit; i += 64u) {
            __m512i h0 = _mm512_loadu_si512((const void *)(hay + i));
            __m512i h1 = _mm512_loadu_si512((const void *)(hay + i + last_off));
            uint64_t mask = (uint64_t)(_mm512_cmpeq_epi8_mask(h0, vfirst) &
                                       _mm512_cmpeq_epi8_mask(h1, vlast));
            while (AG_UNLIKELY(mask != 0u)) {
                size_t bit = (size_t)__builtin_ctzll(mask);
                if (nlen <= 2u || memcmp(hay + i + bit + 1u, needle + 1u, nlen - 2u) == 0) {
                    return hay + i + bit;
                }
                mask &= mask - 1ULL;
            }
        }
    }
    if (i + 32u <= limit) {
        __m256i vfirst = _mm256_set1_epi8((char)first);
        __m256i vlast = _mm256_set1_epi8((char)last);
        __m256i h0 = _mm256_loadu_si256((const __m256i *)(const void *)(hay + i));
        __m256i h1 = _mm256_loadu_si256((const __m256i *)(const void *)(hay + i + last_off));
        uint32_t mask = (uint32_t)_mm256_movemask_epi8(
            _mm256_and_si256(_mm256_cmpeq_epi8(h0, vfirst), _mm256_cmpeq_epi8(h1, vlast)));
        while (AG_UNLIKELY(mask != 0u)) {
            size_t bit = (size_t)__builtin_ctz(mask);
            if (nlen <= 2u || memcmp(hay + i + bit + 1u, needle + 1u, nlen - 2u) == 0) {
                return hay + i + bit;
            }
            mask &= mask - 1u;
        }
        i += 32u;
    }
    if (i + 16u <= limit) {
        __m128i vfirst = _mm_set1_epi8((char)first);
        __m128i vlast = _mm_set1_epi8((char)last);
        __m128i h0 = _mm_loadu_si128((const __m128i *)(const void *)(hay + i));
        __m128i h1 = _mm_loadu_si128((const __m128i *)(const void *)(hay + i + last_off));
        uint32_t mask = (uint32_t)_mm_movemask_epi8(
            _mm_and_si128(_mm_cmpeq_epi8(h0, vfirst), _mm_cmpeq_epi8(h1, vlast)));
        while (AG_UNLIKELY(mask != 0u)) {
            size_t bit = (size_t)__builtin_ctz(mask);
            if (nlen <= 2u || memcmp(hay + i + bit + 1u, needle + 1u, nlen - 2u) == 0) {
                return hay + i + bit;
            }
            mask &= mask - 1u;
        }
        i += 16u;
    }
    for (; i < limit; ++i) {
        if ((uint8_t)hay[i] == first && (uint8_t)hay[i + last_off] == last &&
            (nlen <= 2u || memcmp(hay + i + 1u, needle + 1u, nlen - 2u) == 0)) {
            return hay + i;
        }
    }
    return nullptr;
}

CSED_TARGET_AVX512 static const char *find_lit_ci_avx512(const char *hay, size_t hlen,
                                                         const char *needle_lower, size_t nlen) {
    uint8_t first_lo = (uint8_t)needle_lower[0];
    uint8_t last_lo = (uint8_t)needle_lower[nlen - 1u];
    uint8_t m0 = (first_lo >= 'a' && first_lo <= 'z') ? 0x20u : 0x00u;
    uint8_t m1 = (last_lo >= 'a' && last_lo <= 'z') ? 0x20u : 0x00u;
    size_t last_off = nlen - 1u;
    size_t limit = hlen - nlen + 1u;
    size_t i = 0;

    if (limit >= 64u) {
        __m512i vfirst = _mm512_set1_epi8((char)first_lo);
        __m512i vlast = _mm512_set1_epi8((char)last_lo);
        __m512i vm0 = _mm512_set1_epi8((char)m0);
        __m512i vm1 = _mm512_set1_epi8((char)m1);
        for (; i + 64u <= limit; i += 64u) {
            __m512i h0 = _mm512_or_si512(_mm512_loadu_si512((const void *)(hay + i)), vm0);
            __m512i h1 =
                _mm512_or_si512(_mm512_loadu_si512((const void *)(hay + i + last_off)), vm1);
            uint64_t mask = (uint64_t)(_mm512_cmpeq_epi8_mask(h0, vfirst) &
                                       _mm512_cmpeq_epi8_mask(h1, vlast));
            while (AG_UNLIKELY(mask != 0u)) {
                size_t bit = (size_t)__builtin_ctzll(mask);
                const char *cand = hay + i + bit;
                if (nlen <= 2u || csed_memeq_ci_lower(cand + 1u, needle_lower + 1u, nlen - 2u)) {
                    return cand;
                }
                mask &= mask - 1ULL;
            }
        }
    }
    if (i + 32u <= limit) {
        __m256i vfirst = _mm256_set1_epi8((char)first_lo);
        __m256i vlast = _mm256_set1_epi8((char)last_lo);
        __m256i vm0 = _mm256_set1_epi8((char)m0);
        __m256i vm1 = _mm256_set1_epi8((char)m1);
        __m256i h0 =
            _mm256_or_si256(_mm256_loadu_si256((const __m256i *)(const void *)(hay + i)), vm0);
        __m256i h1 = _mm256_or_si256(
            _mm256_loadu_si256((const __m256i *)(const void *)(hay + i + last_off)), vm1);
        uint32_t mask = (uint32_t)_mm256_movemask_epi8(
            _mm256_and_si256(_mm256_cmpeq_epi8(h0, vfirst), _mm256_cmpeq_epi8(h1, vlast)));
        while (AG_UNLIKELY(mask != 0u)) {
            size_t bit = (size_t)__builtin_ctz(mask);
            const char *cand = hay + i + bit;
            if (nlen <= 2u || csed_memeq_ci_lower(cand + 1u, needle_lower + 1u, nlen - 2u)) {
                return cand;
            }
            mask &= mask - 1u;
        }
        i += 32u;
    }
    if (i + 16u <= limit) {
        __m128i vfirst = _mm_set1_epi8((char)first_lo);
        __m128i vlast = _mm_set1_epi8((char)last_lo);
        __m128i vm0 = _mm_set1_epi8((char)m0);
        __m128i vm1 = _mm_set1_epi8((char)m1);
        __m128i h0 = _mm_or_si128(_mm_loadu_si128((const __m128i *)(const void *)(hay + i)), vm0);
        __m128i h1 = _mm_or_si128(
            _mm_loadu_si128((const __m128i *)(const void *)(hay + i + last_off)), vm1);
        uint32_t mask = (uint32_t)_mm_movemask_epi8(
            _mm_and_si128(_mm_cmpeq_epi8(h0, vfirst), _mm_cmpeq_epi8(h1, vlast)));
        while (AG_UNLIKELY(mask != 0u)) {
            size_t bit = (size_t)__builtin_ctz(mask);
            const char *cand = hay + i + bit;
            if (nlen <= 2u || csed_memeq_ci_lower(cand + 1u, needle_lower + 1u, nlen - 2u)) {
                return cand;
            }
            mask &= mask - 1u;
        }
        i += 16u;
    }
    for (; i < limit; ++i) {
        if (((uint8_t)hay[i] | m0) == first_lo && ((uint8_t)hay[i + last_off] | m1) == last_lo &&
            (nlen <= 2u || csed_memeq_ci_lower(hay + i + 1u, needle_lower + 1u, nlen - 2u))) {
            return hay + i;
        }
    }
    return nullptr;
}

CSED_TARGET_AVX512 static void translit_runs_avx512(unsigned char *dst, const unsigned char *src,
                                                    size_t len, const csed_lut_run_t *runs,
                                                    size_t nruns, const uint8_t *lut) {
    size_t i = 0;
    if (nruns == 1u) {
        const __m512i vlo = _mm512_set1_epi8((char)runs[0].lo);
        const __m512i vspan = _mm512_set1_epi8((char)runs[0].span);
        const __m512i vdelta = _mm512_set1_epi8((char)runs[0].delta);
        for (; i + 64u <= len; i += 64u) {
            __m512i v = _mm512_loadu_si512((const void *)(src + i));
            __mmask64 m = _mm512_cmple_epu8_mask(_mm512_sub_epi8(v, vlo), vspan);
            __m512i out = _mm512_mask_add_epi8(v, m, v, vdelta);
            _mm512_storeu_si512((void *)(dst + i), out);
        }
    } else {
        __m512i vlo[8], vspan[8], vdelta[8];
        for (size_t k = 0; k < nruns; ++k) {
            vlo[k] = _mm512_set1_epi8((char)runs[k].lo);
            vspan[k] = _mm512_set1_epi8((char)runs[k].span);
            vdelta[k] = _mm512_set1_epi8((char)runs[k].delta);
        }
        for (; i + 64u <= len; i += 64u) {
            __m512i v = _mm512_loadu_si512((const void *)(src + i));
            __m512i res = v;
            for (size_t k = 0; k < nruns; ++k) {
                __mmask64 m = _mm512_cmple_epu8_mask(_mm512_sub_epi8(v, vlo[k]), vspan[k]);
                res = _mm512_mask_add_epi8(res, m, res, vdelta[k]);
            }
            _mm512_storeu_si512((void *)(dst + i), res);
        }
    }
    if (i < len) {
        translit_scalar(dst + i, src + i, len - i, lut);
    }
}

#endif // CSED_X86_DISPATCH || CSED_X86_STATIC_AVX512

#endif // __x86_64__

// ============================================================================
// Public Dispatched Entry Points
// ============================================================================

const char *csed_simd_memchr(const char *buf, uint8_t needle, size_t len) {
    if (len == 0u) {
        return nullptr;
    }
#if defined(__x86_64__)
#if defined(CSED_X86_STATIC_AVX512)
    return memchr_avx512(buf, needle, len);
#elif defined(CSED_X86_STATIC_AVX2)
    return memchr_avx2(buf, needle, len);
#else
    uint32_t caps = csed_x86_detect_caps();
    if (len >= 64u && (caps & CSED_X86_AVX512BW) != 0u) {
        return memchr_avx512(buf, needle, len);
    }
    if ((caps & CSED_X86_AVX2) != 0u) {
        return memchr_avx2(buf, needle, len);
    }
    return memchr_sse2(buf, needle, len);
#endif
#else
    return ag_simd_memchr(buf, needle, len);
#endif
}

const char *csed_simd_memrchr(const char *buf, uint8_t needle, size_t len) {
    if (len == 0u) {
        return nullptr;
    }
#if defined(__x86_64__)
#if defined(CSED_X86_STATIC_AVX512)
    return memrchr_avx512(buf, needle, len);
#elif defined(CSED_X86_STATIC_AVX2)
    return memrchr_avx2(buf, needle, len);
#else
    uint32_t caps = csed_x86_detect_caps();
    if (len >= 64u && (caps & CSED_X86_AVX512BW) != 0u) {
        return memrchr_avx512(buf, needle, len);
    }
    if ((caps & CSED_X86_AVX2) != 0u) {
        return memrchr_avx2(buf, needle, len);
    }
    return memrchr_sse2(buf, needle, len);
#endif
#else
    size_t i = len;
    while (i > 0u) {
        --i;
        if ((uint8_t)buf[i] == needle) {
            return buf + i;
        }
    }
    return nullptr;
#endif
}

size_t csed_simd_count_nl(const char *buf, size_t len) {
    if (len == 0u) {
        return 0u;
    }
#if defined(__x86_64__)
#if defined(CSED_X86_STATIC_AVX512)
    return count_nl_avx512(buf, len);
#elif defined(CSED_X86_STATIC_AVX2)
    return count_nl_avx2(buf, len);
#else
    uint32_t caps = csed_x86_detect_caps();
    if (len >= 64u && (caps & CSED_X86_AVX512BW) != 0u) {
        return count_nl_avx512(buf, len);
    }
    if ((caps & CSED_X86_AVX2) != 0u) {
        return count_nl_avx2(buf, len);
    }
    return count_nl_sse2(buf, len);
#endif
#else
    return ag_simd_count_nl(buf, len);
#endif
}

const char *csed_find_lit_cs(const char *hay, size_t hlen, const char *needle, size_t nlen) {
    if (nlen == 0u) {
        return hay;
    }
    if (nlen > hlen) {
        return nullptr;
    }
    if (nlen == 1u) {
        return csed_simd_memchr(hay, (uint8_t)needle[0], hlen);
    }
#if defined(__x86_64__)
#if defined(CSED_X86_STATIC_AVX512)
    return find_lit_cs_avx512(hay, hlen, needle, nlen);
#elif defined(CSED_X86_STATIC_AVX2)
    return find_lit_cs_avx2(hay, hlen, needle, nlen);
#else
    uint32_t caps = csed_x86_detect_caps();
    if (hlen >= 64u && (caps & CSED_X86_AVX512BW) != 0u) {
        return find_lit_cs_avx512(hay, hlen, needle, nlen);
    }
    if ((caps & CSED_X86_AVX2) != 0u) {
        return find_lit_cs_avx2(hay, hlen, needle, nlen);
    }
    return find_lit_cs_sse2(hay, hlen, needle, nlen);
#endif
#else
    return ag_simd_find_lit(hay, hlen, needle, nlen);
#endif
}

const char *csed_find_lit_ci(const char *hay, size_t hlen, const char *needle_lower, size_t nlen) {
    if (nlen == 0u) {
        return hay;
    }
    if (nlen > hlen) {
        return nullptr;
    }
#if defined(__x86_64__)
#if defined(CSED_X86_STATIC_AVX512)
    return find_lit_ci_avx512(hay, hlen, needle_lower, nlen);
#elif defined(CSED_X86_STATIC_AVX2)
    return find_lit_ci_avx2(hay, hlen, needle_lower, nlen);
#else
    uint32_t caps = csed_x86_detect_caps();
    if (hlen >= 64u && (caps & CSED_X86_AVX512BW) != 0u) {
        return find_lit_ci_avx512(hay, hlen, needle_lower, nlen);
    }
    if ((caps & CSED_X86_AVX2) != 0u) {
        return find_lit_ci_avx2(hay, hlen, needle_lower, nlen);
    }
    return find_lit_ci_sse2(hay, hlen, needle_lower, nlen);
#endif
#else
    uint8_t first_lo = (uint8_t)needle_lower[0];
    uint8_t last_lo = (uint8_t)needle_lower[nlen - 1u];
    bool first_alpha = (first_lo >= 'a' && first_lo <= 'z');
    bool last_alpha = (last_lo >= 'a' && last_lo <= 'z');
    size_t limit = hlen - nlen + 1u;
    size_t i = 0;

#if defined(__aarch64__)
    uint8x16_t vfirst = vdupq_n_u8(first_lo);
    uint8x16_t vlast = vdupq_n_u8(last_lo);
    uint8x16_t vmask20 = vdupq_n_u8(0x20u);
    static const uint8_t k_bits[16] = {1, 2, 4, 8, 16, 32, 64, 128,
                                       1, 2, 4, 8, 16, 32, 64, 128};
    uint8x16_t vbits = vld1q_u8(k_bits);
    while (i + 16u <= limit) {
        uint8x16_t h0 = vld1q_u8((const uint8_t *)(hay + i));
        uint8x16_t h1 = vld1q_u8((const uint8_t *)(hay + i + nlen - 1u));
        if (first_alpha) {
            h0 = vorrq_u8(h0, vmask20);
        }
        if (last_alpha) {
            h1 = vorrq_u8(h1, vmask20);
        }
        uint8x16_t eq = vandq_u8(vceqq_u8(h0, vfirst), vceqq_u8(h1, vlast));
        if (vmaxvq_u8(eq) != 0u) {
            uint8x16_t masked = vandq_u8(eq, vbits);
            uint8x16_t p1 = vpaddq_u8(masked, masked);
            uint8x16_t p2 = vpaddq_u8(p1, p1);
            uint8x16_t p3 = vpaddq_u8(p2, p2);
            uint16_t mask = vgetq_lane_u16(vreinterpretq_u16_u8(p3), 0);
            while (mask != 0u) {
                int bit = __builtin_ctz(mask);
                const char *cand = hay + i + (size_t)bit;
                if (csed_memeq_ci_lower(cand, needle_lower, nlen)) {
                    return cand;
                }
                mask &= (uint16_t)(mask - 1u);
            }
        }
        i += 16u;
    }
#endif

    for (; i < limit; ++i) {
        if (CSED_TOLOWER_U8(hay[i]) == first_lo &&
            CSED_TOLOWER_U8(hay[i + nlen - 1u]) == last_lo &&
            csed_memeq_ci_lower(hay + i, needle_lower, nlen)) {
            return hay + i;
        }
    }
    return nullptr;
#endif
}

void csed_translit_bytes(unsigned char *dst, const unsigned char *src, size_t len,
                         const uint8_t *lut) {
#if defined(__aarch64__)
    size_t i = 0;
    if (len >= 16u) {
        uint8x16x4_t t0 = {
            {vld1q_u8(lut), vld1q_u8(lut + 16), vld1q_u8(lut + 32), vld1q_u8(lut + 48)}};
        uint8x16x4_t t1 = {
            {vld1q_u8(lut + 64), vld1q_u8(lut + 80), vld1q_u8(lut + 96), vld1q_u8(lut + 112)}};
        uint8x16x4_t t2 = {
            {vld1q_u8(lut + 128), vld1q_u8(lut + 144), vld1q_u8(lut + 160), vld1q_u8(lut + 176)}};
        uint8x16x4_t t3 = {
            {vld1q_u8(lut + 192), vld1q_u8(lut + 208), vld1q_u8(lut + 224), vld1q_u8(lut + 240)}};
        uint8x16_t c64 = vdupq_n_u8(64);
        uint8x16_t c128 = vdupq_n_u8(128);
        uint8x16_t c192 = vdupq_n_u8(192);
        for (; i + 16u <= len; i += 16u) {
            uint8x16_t v = vld1q_u8(src + i);
            uint8x16_t r0 = vqtbl4q_u8(t0, v);
            uint8x16_t r1 = vqtbl4q_u8(t1, vsubq_u8(v, c64));
            uint8x16_t r2 = vqtbl4q_u8(t2, vsubq_u8(v, c128));
            uint8x16_t r3 = vqtbl4q_u8(t3, vsubq_u8(v, c192));
            vst1q_u8(dst + i, vorrq_u8(vorrq_u8(r0, r1), vorrq_u8(r2, r3)));
        }
    }
    for (; i + 4u <= len; i += 4u) {
        dst[i] = lut[src[i]];
        dst[i + 1u] = lut[src[i + 1u]];
        dst[i + 2u] = lut[src[i + 2u]];
        dst[i + 3u] = lut[src[i + 3u]];
    }
    for (; i < len; ++i) {
        dst[i] = lut[src[i]];
    }
#elif defined(__x86_64__)
    if (len == 0u) {
        return;
    }
    if (len >= 16u) {
        csed_lut_run_t runs[8];
        size_t nruns = csed_lut_find_runs(lut, runs, 8u);
        if (nruns == 0u) {
            if (dst != src) {
                memmove(dst, src, len);
            }
            return;
        }
#if defined(CSED_X86_STATIC_AVX512)
        if (nruns <= 8u && len >= 64u) {
            translit_runs_avx512(dst, src, len, runs, nruns, lut);
            return;
        }
#elif defined(CSED_X86_STATIC_AVX2)
        if (nruns <= 4u && len >= 32u) {
            translit_runs_avx2(dst, src, len, runs, nruns, lut);
            return;
        }
#else
        uint32_t caps = csed_x86_detect_caps();
        if (nruns <= 8u && len >= 64u && (caps & CSED_X86_AVX512BW) != 0u) {
            translit_runs_avx512(dst, src, len, runs, nruns, lut);
            return;
        }
        if (nruns <= 4u && len >= 32u && (caps & CSED_X86_AVX2) != 0u) {
            translit_runs_avx2(dst, src, len, runs, nruns, lut);
            return;
        }
        if (nruns <= 4u) {
            translit_runs_sse2(dst, src, len, runs, nruns, lut);
            return;
        }
#endif
    }
    translit_scalar(dst, src, len, lut);
#else
    size_t i = 0;
    for (; i + 4u <= len; i += 4u) {
        dst[i] = lut[src[i]];
        dst[i + 1u] = lut[src[i + 1u]];
        dst[i + 2u] = lut[src[i + 2u]];
        dst[i + 3u] = lut[src[i + 3u]];
    }
    for (; i < len; ++i) {
        dst[i] = lut[src[i]];
    }
#endif
}
