#pragma once

#include "common.h"

#include <stddef.h>
#include <stdint.h>

#if defined(__aarch64__) && (!defined(__BYTE_ORDER__) || __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
#define CYQ_SIMD_NEON 1
#include <arm_neon.h>
#elif defined(__x86_64__)
#define CYQ_SIMD_X86 1
#include <immintrin.h>

#if defined(__AVX512F__) && defined(__AVX512BW__)
#define CYQ_SIMD_X86_STATIC_AVX512 1
#define CYQ_SIMD_TGT_AVX512
#elif defined(__AVX2__)
#define CYQ_SIMD_X86_STATIC_AVX2 1
#define CYQ_SIMD_TGT_AVX2
#else
#define CYQ_SIMD_X86_DISPATCH 1
#define CYQ_SIMD_TGT_AVX2 __attribute__((target("avx2,popcnt"), noinline))
#define CYQ_SIMD_TGT_AVX512 __attribute__((target("avx512f,avx512bw,popcnt"), noinline))

enum : uint32_t {
    CYQ_SIMD_CAP_INIT = 1u << 0,
    CYQ_SIMD_CAP_AVX2 = 1u << 1,
    CYQ_SIMD_CAP_AVX512BW = 1u << 2,
};

[[maybe_unused]] static _Atomic uint32_t g_cyq_simd_x86_caps = 0;

[[maybe_unused]] static inline uint32_t cyq_simd_x86_caps(void) {
    uint32_t c = atomic_load_explicit(&g_cyq_simd_x86_caps, memory_order_relaxed);
    if (AG_LIKELY(c != 0)) {
        return c;
    }
    uint32_t caps = CYQ_SIMD_CAP_INIT;
    uint32_t eax = 0, ebx = 0, ecx = 0, edx = 0;
    __asm__ volatile("cpuid"
                     : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx)
                     : "a"(0u), "c"(0u));
    if (eax >= 7) {
        __asm__ volatile("cpuid"
                         : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx)
                         : "a"(1u), "c"(0u));
        bool popcnt = (ecx & (1u << 23)) != 0;
        bool osxsave = (ecx & (1u << 27)) != 0;
        bool avx = (ecx & (1u << 28)) != 0;
        if (popcnt && osxsave && avx) {
            uint32_t xlo = 0, xhi = 0;
            __asm__ volatile("xgetbv" : "=a"(xlo), "=d"(xhi) : "c"(0u));
            uint64_t xcr0 = ((uint64_t)xhi << 32) | xlo;
            bool ymm_ok = (xcr0 & 0x6ULL) == 0x6ULL;
            bool zmm_ok = (xcr0 & 0xE6ULL) == 0xE6ULL;
            __asm__ volatile("cpuid"
                             : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx)
                             : "a"(7u), "c"(0u));
            if (ymm_ok && (ebx & (1u << 5))) {
                caps |= CYQ_SIMD_CAP_AVX2;
            }
            if (zmm_ok && (ebx & (1u << 16)) && (ebx & (1u << 30))) {
                caps |= CYQ_SIMD_CAP_AVX512BW;
            }
        }
    }
    atomic_store_explicit(&g_cyq_simd_x86_caps, caps, memory_order_relaxed);
    return caps;
}
#endif
#endif

// Exact IEEE-754 binary64 powers of 10 (10^0 .. 10^22 are all exact in 53-bit significand)
static const double k_cyq_pow10[23] = {
    1e0,  1e1,  1e2,  1e3,  1e4,  1e5,  1e6,  1e7,  1e8,  1e9,  1e10, 1e11,
    1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22,
};

// Clinger's bit-exact fast path: exact iff mant <= 2^53 - 1 and -22 <= exp10 <= 22
AG_INLINE bool cyq_clinger_double(uint64_t mant, int exp10, bool neg, double *out) {
    if (mant == 0) {
        *out = neg ? -0.0 : 0.0;
        return true;
    }
    if (mant <= 9007199254740991ULL && exp10 >= -22 && exp10 <= 22) {
        double v = (double)mant;
        if (exp10 > 0) {
            v *= k_cyq_pow10[exp10];
        } else if (exp10 < 0) {
            v /= k_cyq_pow10[-exp10];
        }
        *out = neg ? -v : v;
        return true;
    }
    return false;
}

#if defined(CYQ_SIMD_NEON)
AG_INLINE unsigned cyq_neon_first_match(uint8x16_t mask) {
    uint8x8_t narrowed = vshrn_n_u16(vreinterpretq_u16_u8(mask), 4);
    uint64_t bits = vget_lane_u64(vreinterpret_u64_u8(narrowed), 0);
    return (unsigned)(__builtin_ctzll(bits) >> 2);
}
#endif

// ============================================================================
// 1. Skip leading ASCII spaces (' ')
// ============================================================================
AG_INLINE size_t cyq_simd_skip_spaces(const char *s, size_t len) {
    size_t i = 0;
#if defined(CYQ_SIMD_NEON)
    const uint8x16_t vsp = vdupq_n_u8(' ');
    while (i + 16 <= len) {
        uint8x16_t v = vld1q_u8((const uint8_t *)(s + i));
        uint8x16_t neq = vmvnq_u8(vceqq_u8(v, vsp));
        if (vmaxvq_u8(neq) != 0) {
            return i + cyq_neon_first_match(neq);
        }
        i += 16;
    }
#endif
    while (i + 8 <= len) {
        uint64_t w = 0;
        memcpy(&w, s + i, 8);
        uint64_t diff = w ^ 0x2020202020202020ULL;
        if (diff != 0) {
            return i + (size_t)(__builtin_ctzll(diff) >> 3);
        }
        i += 8;
    }
    while (i < len && s[i] == ' ') i++;
    return i;
}

// ============================================================================
// 2. Find JSON escape byte: < 0x20 || == '"' || == '\\' || == 0x7F
// ============================================================================
#if defined(CYQ_SIMD_X86)
#if defined(CYQ_SIMD_X86_DISPATCH)
static inline size_t cyq_find_json_esc_sse2(const char *s, size_t len) {
    size_t i = 0;
    const __m128i v_1f = _mm_set1_epi8(0x1F);
    const __m128i v_q = _mm_set1_epi8('"');
    const __m128i v_bs = _mm_set1_epi8('\\');
    const __m128i v_7f = _mm_set1_epi8(0x7F);
    while (i + 16 <= len) {
        __m128i v = _mm_loadu_si128((const __m128i *)(s + i));
        __m128i ctrl = _mm_cmpeq_epi8(_mm_max_epu8(v, v_1f), v_1f);
        __m128i hit = _mm_or_si128(_mm_or_si128(ctrl, _mm_cmpeq_epi8(v, v_q)),
                                   _mm_or_si128(_mm_cmpeq_epi8(v, v_bs),
                                                _mm_cmpeq_epi8(v, v_7f)));
        uint32_t m = (uint32_t)_mm_movemask_epi8(hit);
        if (m != 0) return i + (unsigned)__builtin_ctz(m);
        i += 16;
    }
    for (; i < len; ++i) {
        unsigned char c = (unsigned char)s[i];
        if (c < 0x20 || c == '"' || c == '\\' || c == 0x7F) return i;
    }
    return len;
}
#endif
#if defined(CYQ_SIMD_X86_DISPATCH) || defined(CYQ_SIMD_X86_STATIC_AVX2)
[[maybe_unused]] CYQ_SIMD_TGT_AVX2 static size_t cyq_find_json_esc_avx2(const char *s, size_t len) {
    size_t i = 0;
    const __m256i v_1f = _mm256_set1_epi8(0x1F);
    const __m256i v_q = _mm256_set1_epi8('"');
    const __m256i v_bs = _mm256_set1_epi8('\\');
    const __m256i v_7f = _mm256_set1_epi8(0x7F);
    while (i + 32 <= len) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(s + i));
        __m256i ctrl = _mm256_cmpeq_epi8(_mm256_max_epu8(v, v_1f), v_1f);
        __m256i hit = _mm256_or_si256(_mm256_or_si256(ctrl, _mm256_cmpeq_epi8(v, v_q)),
                                      _mm256_or_si256(_mm256_cmpeq_epi8(v, v_bs),
                                                      _mm256_cmpeq_epi8(v, v_7f)));
        uint32_t m = (uint32_t)_mm256_movemask_epi8(hit);
        if (m != 0) return i + (unsigned)__builtin_ctz(m);
        i += 32;
    }
    for (; i < len; ++i) {
        unsigned char c = (unsigned char)s[i];
        if (c < 0x20 || c == '"' || c == '\\' || c == 0x7F) return i;
    }
    return len;
}
#endif
#if defined(CYQ_SIMD_X86_DISPATCH) || defined(CYQ_SIMD_X86_STATIC_AVX512)
[[maybe_unused]] CYQ_SIMD_TGT_AVX512 static size_t cyq_find_json_esc_avx512(const char *s, size_t len) {
    size_t i = 0;
    const __m512i v_20 = _mm512_set1_epi8(0x20);
    const __m512i v_q = _mm512_set1_epi8('"');
    const __m512i v_bs = _mm512_set1_epi8('\\');
    const __m512i v_7f = _mm512_set1_epi8(0x7F);
    while (i + 64 <= len) {
        __m512i v = _mm512_loadu_si512((const void *)(s + i));
        __mmask64 m = _mm512_cmplt_epu8_mask(v, v_20) | _mm512_cmpeq_epi8_mask(v, v_q) |
                      _mm512_cmpeq_epi8_mask(v, v_bs) | _mm512_cmpeq_epi8_mask(v, v_7f);
        if (m != 0) return i + (unsigned)__builtin_ctzll(m);
        i += 64;
    }
    for (; i < len; ++i) {
        unsigned char c = (unsigned char)s[i];
        if (c < 0x20 || c == '"' || c == '\\' || c == 0x7F) return i;
    }
    return len;
}
#endif
#endif

AG_INLINE size_t cyq_simd_find_json_escape(const char *s, size_t len) {
#if defined(CYQ_SIMD_NEON)
    size_t i = 0;
    const uint8x16_t v_20 = vdupq_n_u8(0x20);
    const uint8x16_t v_q = vdupq_n_u8('"');
    const uint8x16_t v_bs = vdupq_n_u8('\\');
    const uint8x16_t v_7f = vdupq_n_u8(0x7F);
    while (i + 16 <= len) {
        uint8x16_t v = vld1q_u8((const uint8_t *)(s + i));
        uint8x16_t hit = vorrq_u8(vorrq_u8(vcltq_u8(v, v_20), vceqq_u8(v, v_q)),
                                  vorrq_u8(vceqq_u8(v, v_bs), vceqq_u8(v, v_7f)));
        if (vmaxvq_u8(hit) != 0) {
            return i + cyq_neon_first_match(hit);
        }
        i += 16;
    }
    for (; i < len; ++i) {
        unsigned char c = (unsigned char)s[i];
        if (c < 0x20 || c == '"' || c == '\\' || c == 0x7F) return i;
    }
    return len;
#elif defined(CYQ_SIMD_X86_STATIC_AVX512)
    return cyq_find_json_esc_avx512(s, len);
#elif defined(CYQ_SIMD_X86_STATIC_AVX2)
    return cyq_find_json_esc_avx2(s, len);
#elif defined(CYQ_SIMD_X86_DISPATCH)
    if (len >= 32) {
        uint32_t caps = cyq_simd_x86_caps();
        if (len >= 64 && (caps & CYQ_SIMD_CAP_AVX512BW)) return cyq_find_json_esc_avx512(s, len);
        if (caps & CYQ_SIMD_CAP_AVX2) return cyq_find_json_esc_avx2(s, len);
    }
    return cyq_find_json_esc_sse2(s, len);
#else
    for (size_t i = 0; i < len; ++i) {
        unsigned char c = (unsigned char)s[i];
        if (c < 0x20 || c == '"' || c == '\\' || c == 0x7F) return i;
    }
    return len;
#endif
}

// ============================================================================
// 3. YAML double-quoted stop: '"', '\\', '\n', '\r'
// ============================================================================
AG_INLINE size_t cyq_simd_find_yaml_dq_stop(const char *s, size_t len) {
    size_t i = 0;
#if defined(CYQ_SIMD_NEON)
    const uint8x16_t v_q = vdupq_n_u8('"');
    const uint8x16_t v_bs = vdupq_n_u8('\\');
    const uint8x16_t v_nl = vdupq_n_u8('\n');
    const uint8x16_t v_cr = vdupq_n_u8('\r');
    while (i + 16 <= len) {
        uint8x16_t v = vld1q_u8((const uint8_t *)(s + i));
        uint8x16_t hit = vorrq_u8(vorrq_u8(vceqq_u8(v, v_q), vceqq_u8(v, v_bs)),
                                  vorrq_u8(vceqq_u8(v, v_nl), vceqq_u8(v, v_cr)));
        if (vmaxvq_u8(hit) != 0) {
            return i + cyq_neon_first_match(hit);
        }
        i += 16;
    }
#elif defined(CYQ_SIMD_X86)
    const __m128i v_q = _mm_set1_epi8('"');
    const __m128i v_bs = _mm_set1_epi8('\\');
    const __m128i v_nl = _mm_set1_epi8('\n');
    const __m128i v_cr = _mm_set1_epi8('\r');
    while (i + 16 <= len) {
        __m128i v = _mm_loadu_si128((const __m128i *)(s + i));
        __m128i hit = _mm_or_si128(_mm_or_si128(_mm_cmpeq_epi8(v, v_q), _mm_cmpeq_epi8(v, v_bs)),
                                   _mm_or_si128(_mm_cmpeq_epi8(v, v_nl), _mm_cmpeq_epi8(v, v_cr)));
        uint32_t m = (uint32_t)_mm_movemask_epi8(hit);
        if (m != 0) return i + (unsigned)__builtin_ctz(m);
        i += 16;
    }
#endif
    for (; i < len; ++i) {
        char c = s[i];
        if (c == '"' || c == '\\' || c == '\n' || c == '\r') return i;
    }
    return len;
}

// ============================================================================
// 4. YAML single-quoted stop: '\'', '\n', '\r'
// ============================================================================
AG_INLINE size_t cyq_simd_find_yaml_sq_stop(const char *s, size_t len) {
    size_t i = 0;
#if defined(CYQ_SIMD_NEON)
    const uint8x16_t v_sq = vdupq_n_u8('\'');
    const uint8x16_t v_nl = vdupq_n_u8('\n');
    const uint8x16_t v_cr = vdupq_n_u8('\r');
    while (i + 16 <= len) {
        uint8x16_t v = vld1q_u8((const uint8_t *)(s + i));
        uint8x16_t hit = vorrq_u8(vceqq_u8(v, v_sq), vorrq_u8(vceqq_u8(v, v_nl), vceqq_u8(v, v_cr)));
        if (vmaxvq_u8(hit) != 0) {
            return i + cyq_neon_first_match(hit);
        }
        i += 16;
    }
#elif defined(CYQ_SIMD_X86)
    const __m128i v_sq = _mm_set1_epi8('\'');
    const __m128i v_nl = _mm_set1_epi8('\n');
    const __m128i v_cr = _mm_set1_epi8('\r');
    while (i + 16 <= len) {
        __m128i v = _mm_loadu_si128((const __m128i *)(s + i));
        __m128i hit = _mm_or_si128(_mm_cmpeq_epi8(v, v_sq),
                                   _mm_or_si128(_mm_cmpeq_epi8(v, v_nl), _mm_cmpeq_epi8(v, v_cr)));
        uint32_t m = (uint32_t)_mm_movemask_epi8(hit);
        if (m != 0) return i + (unsigned)__builtin_ctz(m);
        i += 16;
    }
#endif
    for (; i < len; ++i) {
        char c = s[i];
        if (c == '\'' || c == '\n' || c == '\r') return i;
    }
    return len;
}

// ============================================================================
// 5. YAML plain block scalar stop: '\n', '\r', '#'
// ============================================================================
AG_INLINE size_t cyq_simd_find_yaml_plain_stop(const char *s, size_t len) {
    size_t i = 0;
#if defined(CYQ_SIMD_NEON)
    const uint8x16_t v_nl = vdupq_n_u8('\n');
    const uint8x16_t v_cr = vdupq_n_u8('\r');
    const uint8x16_t v_hs = vdupq_n_u8('#');
    while (i + 16 <= len) {
        uint8x16_t v = vld1q_u8((const uint8_t *)(s + i));
        uint8x16_t hit = vorrq_u8(vceqq_u8(v, v_nl), vorrq_u8(vceqq_u8(v, v_cr), vceqq_u8(v, v_hs)));
        if (vmaxvq_u8(hit) != 0) {
            return i + cyq_neon_first_match(hit);
        }
        i += 16;
    }
#elif defined(CYQ_SIMD_X86)
    const __m128i v_nl = _mm_set1_epi8('\n');
    const __m128i v_cr = _mm_set1_epi8('\r');
    const __m128i v_hs = _mm_set1_epi8('#');
    while (i + 16 <= len) {
        __m128i v = _mm_loadu_si128((const __m128i *)(s + i));
        __m128i hit = _mm_or_si128(_mm_cmpeq_epi8(v, v_nl),
                                   _mm_or_si128(_mm_cmpeq_epi8(v, v_cr), _mm_cmpeq_epi8(v, v_hs)));
        uint32_t m = (uint32_t)_mm_movemask_epi8(hit);
        if (m != 0) return i + (unsigned)__builtin_ctz(m);
        i += 16;
    }
#endif
    for (; i < len; ++i) {
        char c = s[i];
        if (c == '\n' || c == '\r' || c == '#') return i;
    }
    return len;
}

// ============================================================================
// 6. YAML block-map key stop: ':', '\n', '\r', '#'
// ============================================================================
AG_INLINE size_t cyq_simd_find_yaml_key_stop(const char *s, size_t len) {
    size_t i = 0;
#if defined(CYQ_SIMD_NEON)
    const uint8x16_t v_co = vdupq_n_u8(':');
    const uint8x16_t v_nl = vdupq_n_u8('\n');
    const uint8x16_t v_cr = vdupq_n_u8('\r');
    const uint8x16_t v_hs = vdupq_n_u8('#');
    while (i + 16 <= len) {
        uint8x16_t v = vld1q_u8((const uint8_t *)(s + i));
        uint8x16_t hit = vorrq_u8(vorrq_u8(vceqq_u8(v, v_co), vceqq_u8(v, v_nl)),
                                  vorrq_u8(vceqq_u8(v, v_cr), vceqq_u8(v, v_hs)));
        if (vmaxvq_u8(hit) != 0) {
            return i + cyq_neon_first_match(hit);
        }
        i += 16;
    }
#elif defined(CYQ_SIMD_X86)
    const __m128i v_co = _mm_set1_epi8(':');
    const __m128i v_nl = _mm_set1_epi8('\n');
    const __m128i v_cr = _mm_set1_epi8('\r');
    const __m128i v_hs = _mm_set1_epi8('#');
    while (i + 16 <= len) {
        __m128i v = _mm_loadu_si128((const __m128i *)(s + i));
        __m128i hit = _mm_or_si128(_mm_or_si128(_mm_cmpeq_epi8(v, v_co), _mm_cmpeq_epi8(v, v_nl)),
                                   _mm_or_si128(_mm_cmpeq_epi8(v, v_cr), _mm_cmpeq_epi8(v, v_hs)));
        uint32_t m = (uint32_t)_mm_movemask_epi8(hit);
        if (m != 0) return i + (unsigned)__builtin_ctz(m);
        i += 16;
    }
#endif
    for (; i < len; ++i) {
        char c = s[i];
        if (c == ':' || c == '\n' || c == '\r' || c == '#') return i;
    }
    return len;
}

// ============================================================================
// 7. YAML emit special check: < 0x20 || 0x7F || ':' || '#' (+ flow chars if key)
// ============================================================================
AG_INLINE size_t cyq_simd_find_yaml_emit_special(const char *s, size_t len, bool is_key) {
    size_t i = 0;
#if defined(CYQ_SIMD_NEON)
    const uint8x16_t v_20 = vdupq_n_u8(0x20);
    const uint8x16_t v_7f = vdupq_n_u8(0x7F);
    const uint8x16_t v_co = vdupq_n_u8(':');
    const uint8x16_t v_hs = vdupq_n_u8('#');
    if (!is_key) {
        while (i + 16 <= len) {
            uint8x16_t v = vld1q_u8((const uint8_t *)(s + i));
            uint8x16_t hit = vorrq_u8(vorrq_u8(vcltq_u8(v, v_20), vceqq_u8(v, v_7f)),
                                      vorrq_u8(vceqq_u8(v, v_co), vceqq_u8(v, v_hs)));
            if (vmaxvq_u8(hit) != 0) {
                return i + cyq_neon_first_match(hit);
            }
            i += 16;
        }
    } else {
        // Nibble LUT for {',', '[', ']', '{', '}', ':', '#'}
        static const uint8_t k_lo[16] = {
            0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x02, 0x0C, 0x01, 0x0C, 0x00, 0x00,
        };
        static const uint8_t k_hi[16] = {
            0x00, 0x00, 0x01, 0x02, 0x00, 0x04, 0x00, 0x08,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        };
        const uint8x16_t lo_tbl = vld1q_u8(k_lo);
        const uint8x16_t hi_tbl = vld1q_u8(k_hi);
        const uint8x16_t v_0f = vdupq_n_u8(0x0F);
        while (i + 16 <= len) {
            uint8x16_t v = vld1q_u8((const uint8_t *)(s + i));
            uint8x16_t lut_lo = vqtbl1q_u8(lo_tbl, vandq_u8(v, v_0f));
            uint8x16_t lut_hi = vqtbl1q_u8(hi_tbl, vshrq_n_u8(v, 4));
            uint8x16_t spec = vtstq_u8(lut_lo, lut_hi);
            uint8x16_t hit = vorrq_u8(spec, vorrq_u8(vcltq_u8(v, v_20), vceqq_u8(v, v_7f)));
            if (vmaxvq_u8(hit) != 0) {
                return i + cyq_neon_first_match(hit);
            }
            i += 16;
        }
    }
#elif defined(CYQ_SIMD_X86)
    const __m128i v_1f = _mm_set1_epi8(0x1F);
    const __m128i v_7f = _mm_set1_epi8(0x7F);
    const __m128i v_co = _mm_set1_epi8(':');
    const __m128i v_hs = _mm_set1_epi8('#');
    if (!is_key) {
        while (i + 16 <= len) {
            __m128i v = _mm_loadu_si128((const __m128i *)(s + i));
            __m128i ctrl = _mm_cmpeq_epi8(_mm_max_epu8(v, v_1f), v_1f);
            __m128i hit = _mm_or_si128(_mm_or_si128(ctrl, _mm_cmpeq_epi8(v, v_7f)),
                                       _mm_or_si128(_mm_cmpeq_epi8(v, v_co),
                                                    _mm_cmpeq_epi8(v, v_hs)));
            uint32_t m = (uint32_t)_mm_movemask_epi8(hit);
            if (m != 0) return i + (unsigned)__builtin_ctz(m);
            i += 16;
        }
    }
#endif
    for (; i < len; ++i) {
        unsigned char c = (unsigned char)s[i];
        if (c < 0x20 || c == 0x7F || c == ':' || c == '#') return i;
        if (is_key && (c == '[' || c == ']' || c == '{' || c == '}' || c == ',')) return i;
    }
    return len;
}

// ============================================================================
// 8. TOML literal string stop: '\'', < 0x20, 0x7F
// ============================================================================
AG_INLINE size_t cyq_simd_find_toml_lit_stop(const char *s, size_t len) {
    size_t i = 0;
#if defined(CYQ_SIMD_NEON)
    const uint8x16_t v_sq = vdupq_n_u8('\'');
    const uint8x16_t v_20 = vdupq_n_u8(0x20);
    const uint8x16_t v_7f = vdupq_n_u8(0x7F);
    while (i + 16 <= len) {
        uint8x16_t v = vld1q_u8((const uint8_t *)(s + i));
        uint8x16_t hit = vorrq_u8(vceqq_u8(v, v_sq), vorrq_u8(vcltq_u8(v, v_20), vceqq_u8(v, v_7f)));
        if (vmaxvq_u8(hit) != 0) {
            return i + cyq_neon_first_match(hit);
        }
        i += 16;
    }
#elif defined(CYQ_SIMD_X86)
    const __m128i v_sq = _mm_set1_epi8('\'');
    const __m128i v_1f = _mm_set1_epi8(0x1F);
    const __m128i v_7f = _mm_set1_epi8(0x7F);
    while (i + 16 <= len) {
        __m128i v = _mm_loadu_si128((const __m128i *)(s + i));
        __m128i ctrl = _mm_cmpeq_epi8(_mm_max_epu8(v, v_1f), v_1f);
        __m128i hit = _mm_or_si128(_mm_cmpeq_epi8(v, v_sq),
                                   _mm_or_si128(ctrl, _mm_cmpeq_epi8(v, v_7f)));
        uint32_t m = (uint32_t)_mm_movemask_epi8(hit);
        if (m != 0) return i + (unsigned)__builtin_ctz(m);
        i += 16;
    }
#endif
    for (; i < len; ++i) {
        unsigned char c = (unsigned char)s[i];
        if (c == '\'' || c < 0x20 || c == 0x7F) return i;
    }
    return len;
}

// ============================================================================
// 9. TOML bare key scan: returns offset of first non-[A-Za-z0-9_-] byte
// ============================================================================
AG_INLINE size_t cyq_simd_scan_toml_bare_key(const char *s, size_t len) {
    size_t i = 0;
#if defined(CYQ_SIMD_NEON)
    const uint8x16_t v_0 = vdupq_n_u8('0');
    const uint8x16_t v_9 = vdupq_n_u8(9);
    const uint8x16_t v_20 = vdupq_n_u8(0x20);
    const uint8x16_t v_a = vdupq_n_u8('a');
    const uint8x16_t v_25 = vdupq_n_u8(25);
    const uint8x16_t v_us = vdupq_n_u8('_');
    const uint8x16_t v_da = vdupq_n_u8('-');
    while (i + 16 <= len) {
        uint8x16_t v = vld1q_u8((const uint8_t *)(s + i));
        uint8x16_t is_dig = vcleq_u8(vsubq_u8(v, v_0), v_9);
        uint8x16_t is_alp = vcleq_u8(vsubq_u8(vorrq_u8(v, v_20), v_a), v_25);
        uint8x16_t ok = vorrq_u8(vorrq_u8(is_dig, is_alp),
                                 vorrq_u8(vceqq_u8(v, v_us), vceqq_u8(v, v_da)));
        uint8x16_t bad = vmvnq_u8(ok);
        if (vmaxvq_u8(bad) != 0) {
            return i + cyq_neon_first_match(bad);
        }
        i += 16;
    }
#endif
    for (; i < len; ++i) {
        char c = s[i];
        if (!((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') ||
              c == '_' || c == '-')) {
            return i;
        }
    }
    return len;
}

// ============================================================================
// 10. TOML scalar delimiter stop: ' ', '\t', '\r', '\n', '#', ',', ']', '}'
// ============================================================================
AG_INLINE size_t cyq_simd_find_toml_val_delim(const char *s, size_t len) {
    size_t i = 0;
#if defined(CYQ_SIMD_NEON)
    static const uint8_t k_lo[16] = {
        0x02, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x01, 0x01, 0x00, 0x02, 0x0D, 0x00, 0x00,
    };
    static const uint8_t k_hi[16] = {
        0x01, 0x00, 0x02, 0x00, 0x00, 0x04, 0x00, 0x08,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    };
    const uint8x16_t lo_tbl = vld1q_u8(k_lo);
    const uint8x16_t hi_tbl = vld1q_u8(k_hi);
    const uint8x16_t v_0f = vdupq_n_u8(0x0F);
    while (i + 16 <= len) {
        uint8x16_t v = vld1q_u8((const uint8_t *)(s + i));
        uint8x16_t lut_lo = vqtbl1q_u8(lo_tbl, vandq_u8(v, v_0f));
        uint8x16_t lut_hi = vqtbl1q_u8(hi_tbl, vshrq_n_u8(v, 4));
        uint8x16_t hit = vtstq_u8(lut_lo, lut_hi);
        if (vmaxvq_u8(hit) != 0) {
            return i + cyq_neon_first_match(hit);
        }
        i += 16;
    }
#endif
    for (; i < len; ++i) {
        char c = s[i];
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '#' || c == ',' || c == ']' ||
            c == '}') {
            return i;
        }
    }
    return len;
}
