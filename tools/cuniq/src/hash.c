#include "cuniq.h"

#include <fcntl.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__x86_64__)
#include <immintrin.h>
#endif

#if defined(__x86_64__)
#if defined(__AVX512F__) && defined(__AVX512BW__)
#define CUNIQ_X86_STATIC_AVX512 1
#define CUNIQ_TARGET_AVX512
#define CUNIQ_TARGET_AVX2
#elif defined(__AVX2__)
#define CUNIQ_X86_STATIC_AVX2 1
#define CUNIQ_TARGET_AVX2
#else
#define CUNIQ_X86_DISPATCH 1
#define CUNIQ_TARGET_AVX2 __attribute__((target("avx2,popcnt"), noinline))
#define CUNIQ_TARGET_AVX512 __attribute__((target("avx512f,avx512bw,popcnt"), noinline))

enum : uint32_t {
    CUNIQ_X86_INIT = 1u << 0,
    CUNIQ_X86_AVX2 = 1u << 1,
    CUNIQ_X86_AVX512BW = 1u << 2,
};

static _Atomic uint32_t g_cuniq_x86_caps = 0;

static inline void cuniq_cpuid(uint32_t leaf, uint32_t subleaf, uint32_t *eax, uint32_t *ebx,
                               uint32_t *ecx, uint32_t *edx) {
    __asm__ volatile("cpuid"
                     : "=a"(*eax), "=b"(*ebx), "=c"(*ecx), "=d"(*edx)
                     : "a"(leaf), "c"(subleaf));
}

static inline uint64_t cuniq_xgetbv0(void) {
    uint32_t eax = 0;
    uint32_t edx = 0;
    __asm__ volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0u));
    return ((uint64_t)edx << 32) | eax;
}

static uint32_t cuniq_x86_detect_caps(void) {
    uint32_t c = atomic_load_explicit(&g_cuniq_x86_caps, memory_order_relaxed);
    if (AG_LIKELY(c != 0u)) {
        return c;
    }
    uint32_t caps = CUNIQ_X86_INIT;
    uint32_t eax = 0, ebx = 0, ecx = 0, edx = 0;
    cuniq_cpuid(0u, 0u, &eax, &ebx, &ecx, &edx);
    if (eax >= 7u) {
        cuniq_cpuid(1u, 0u, &eax, &ebx, &ecx, &edx);
        bool popcnt = (ecx & (1u << 23)) != 0u;
        bool osxsave = (ecx & (1u << 27)) != 0u;
        bool avx = (ecx & (1u << 28)) != 0u;
        if (popcnt && osxsave && avx) {
            uint64_t xcr0 = cuniq_xgetbv0();
            bool ymm_ok = (xcr0 & 0x6ULL) == 0x6ULL;
            bool zmm_ok = (xcr0 & 0xE6ULL) == 0xE6ULL;
            cuniq_cpuid(7u, 0u, &eax, &ebx, &ecx, &edx);
            if (ymm_ok && (ebx & (1u << 5)) != 0u) {
                caps |= CUNIQ_X86_AVX2;
            }
            if (zmm_ok && (ebx & (1u << 16)) != 0u && (ebx & (1u << 30)) != 0u) {
                caps |= CUNIQ_X86_AVX512BW;
            }
        }
    }
    atomic_store_explicit(&g_cuniq_x86_caps, caps, memory_order_relaxed);
    return caps;
}
#endif
#endif

static const uint64_t k_wy0 = 0xa0761d6478bd642fULL;
static const uint64_t k_wy1 = 0xe7037ed1a0b428dbULL;
static const uint64_t k_wy2 = 0x8ebc6af09c88c6e3ULL;
static const uint64_t k_wy3 = 0x589965cc75374cc3ULL;

static _Atomic uint64_t g_cuniq_hash_seed = 0;

AG_INLINE uint64_t wy_mix(uint64_t a, uint64_t b) {
#if defined(__SIZEOF_INT128__)
    __extension__ typedef unsigned __int128 cuniq_u128_t;
    cuniq_u128_t r = (cuniq_u128_t)a * (cuniq_u128_t)b;
    return (uint64_t)r ^ (uint64_t)(r >> 64);
#else
    uint64_t a0 = a & 0xffffffffULL;
    uint64_t a1 = a >> 32;
    uint64_t b0 = b & 0xffffffffULL;
    uint64_t b1 = b >> 32;
    uint64_t p00 = a0 * b0;
    uint64_t p01 = a0 * b1;
    uint64_t p10 = a1 * b0;
    uint64_t p11 = a1 * b1;
    uint64_t mid = (p00 >> 32) + (p01 & 0xffffffffULL) + (p10 & 0xffffffffULL);
    uint64_t lo = (p00 & 0xffffffffULL) | (mid << 32);
    uint64_t hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
    return lo ^ hi;
#endif
}

static uint64_t cuniq_generate_seed(void) {
    uint64_t s = 0;
#if defined(__APPLE__) || defined(__FreeBSD__) || defined(__OpenBSD__) || defined(__NetBSD__)
    arc4random_buf(&s, sizeof(s));
#else
    int fd = open("/dev/urandom", O_RDONLY | O_CLOEXEC);
    if (fd >= 0) {
        ssize_t n = read(fd, &s, sizeof(s));
        close(fd);
        if (n != (ssize_t)sizeof(s)) {
            s = 0;
        }
    }
    if (s == 0) {
        s = (uint64_t)(uintptr_t)&g_cuniq_hash_seed ^ ((uint64_t)getpid() << 32) ^ k_wy0;
    }
#endif
    s ^= k_wy0 ^ wy_mix(k_wy0, k_wy1);
    if (s == 0) {
        s = k_wy0 ^ wy_mix(k_wy0, k_wy1);
    }
    return s;
}

__attribute__((constructor)) static void cuniq_init_hash_seed(void) {
    if (atomic_load_explicit(&g_cuniq_hash_seed, memory_order_relaxed) == 0) {
        atomic_store_explicit(&g_cuniq_hash_seed, cuniq_generate_seed(), memory_order_relaxed);
    }
}

AG_INLINE uint64_t cuniq_get_hash_seed(void) {
    uint64_t s = atomic_load_explicit(&g_cuniq_hash_seed, memory_order_relaxed);
    if (AG_UNLIKELY(s == 0)) {
        s = cuniq_generate_seed();
        uint64_t expected = 0;
        if (!atomic_compare_exchange_strong_explicit(&g_cuniq_hash_seed, &expected, s,
                                                     memory_order_relaxed, memory_order_relaxed)) {
            s = expected;
        }
    }
    return s;
}

AG_INLINE uint64_t rd8(const unsigned char *p) {
    uint64_t v = 0;
    memcpy(&v, p, 8);
    return v;
}

AG_INLINE uint64_t rd4(const unsigned char *p) {
    uint32_t v = 0;
    memcpy(&v, p, 4);
    return (uint64_t)v;
}

AG_INLINE uint8_t ascii_lower_u8(uint8_t c) {
    return (uint8_t)(c + ((uint8_t)((uint8_t)(c - (uint8_t)'A') <= 25u) << 5));
}

// Branchless 8-byte SWAR ASCII lowercaser ('A'..'Z' -> 'a'..'z', all other bytes unchanged).
AG_INLINE uint64_t swar_lower8(uint64_t w) {
    uint64_t lo = w & 0x7f7f7f7f7f7f7f7fULL;
    uint64_t ge_a = (lo + 0x3f3f3f3f3f3f3f3fULL) & 0x8080808080808080ULL;
    uint64_t gt_z = (lo + 0x2525252525252525ULL) & 0x8080808080808080ULL;
    uint64_t upper_hi = (~w) & ge_a & (~gt_z) & 0x8080808080808080ULL;
    return w | (upper_hi >> 2);
}

AG_INLINE uint64_t rd8_lower(const unsigned char *p) {
    return swar_lower8(rd8(p));
}

AG_INLINE uint64_t rd4_lower(const unsigned char *p) {
    return swar_lower8(rd4(p));
}

uint64_t cuniq_hash_bytes(const char *data, size_t len) {
    const unsigned char *p = (const unsigned char *)data;
    uint64_t seed = cuniq_get_hash_seed();
    uint64_t s1 = seed ^ k_wy1;
    uint64_t a = 0;
    uint64_t b = 0;

    if (AG_LIKELY(len <= 16u)) {
        if (len >= 4u) {
            size_t shift = (len >> 3) << 2;
            a = (rd4(p) << 32) | rd4(p + shift);
            b = (rd4(p + len - 4u) << 32) | rd4(p + len - 4u - shift);
        } else if (len > 0u) {
            a = ((uint64_t)p[0] << 16) | ((uint64_t)p[len >> 1] << 8) | (uint64_t)p[len - 1u];
            b = 0;
        }
    } else {
        size_t rem = len;
        if (rem > 48u) {
            uint64_t see1 = seed;
            uint64_t see2 = seed;
            do {
                seed = wy_mix(rd8(p) ^ s1, rd8(p + 8) ^ seed);
                see1 = wy_mix(rd8(p + 16) ^ k_wy2, rd8(p + 24) ^ see1);
                see2 = wy_mix(rd8(p + 32) ^ k_wy3, rd8(p + 40) ^ see2);
                p += 48;
                rem -= 48;
            } while (rem > 48u);
            seed ^= see1 ^ see2;
        }
        while (rem > 16u) {
            seed = wy_mix(rd8(p) ^ s1, rd8(p + 8) ^ seed);
            p += 16;
            rem -= 16;
        }
        a = rd8(p + rem - 16u);
        b = rd8(p + rem - 8u);
    }

    return wy_mix(s1 ^ (uint64_t)len, wy_mix(a ^ s1, b ^ seed));
}

uint64_t cuniq_hash_bytes_icase(const char *data, size_t len) {
    const unsigned char *p = (const unsigned char *)data;
    uint64_t seed = cuniq_get_hash_seed();
    uint64_t s1 = seed ^ k_wy1;
    uint64_t a = 0;
    uint64_t b = 0;

    if (AG_LIKELY(len <= 16u)) {
        if (len >= 4u) {
            size_t shift = (len >> 3) << 2;
            a = (rd4_lower(p) << 32) | rd4_lower(p + shift);
            b = (rd4_lower(p + len - 4u) << 32) | rd4_lower(p + len - 4u - shift);
        } else if (len > 0u) {
            a = ((uint64_t)ascii_lower_u8(p[0]) << 16) |
                ((uint64_t)ascii_lower_u8(p[len >> 1]) << 8) |
                (uint64_t)ascii_lower_u8(p[len - 1u]);
            b = 0;
        }
    } else {
        size_t rem = len;
        if (rem > 48u) {
            uint64_t see1 = seed;
            uint64_t see2 = seed;
            do {
                seed = wy_mix(rd8_lower(p) ^ s1, rd8_lower(p + 8) ^ seed);
                see1 = wy_mix(rd8_lower(p + 16) ^ k_wy2, rd8_lower(p + 24) ^ see1);
                see2 = wy_mix(rd8_lower(p + 32) ^ k_wy3, rd8_lower(p + 40) ^ see2);
                p += 48;
                rem -= 48;
            } while (rem > 48u);
            seed ^= see1 ^ see2;
        }
        while (rem > 16u) {
            seed = wy_mix(rd8_lower(p) ^ s1, rd8_lower(p + 8) ^ seed);
            p += 16;
            rem -= 16;
        }
        a = rd8_lower(p + rem - 16u);
        b = rd8_lower(p + rem - 8u);
    }

    return wy_mix(s1 ^ (uint64_t)len, wy_mix(a ^ s1, b ^ seed));
}

#if defined(__x86_64__)
#if defined(CUNIQ_X86_DISPATCH)
static bool bytes_eq_sse2(const unsigned char *pa, const unsigned char *pb, size_t len) {
    size_t i = 0;
    for (; i + 16u <= len; i += 16u) {
        __m128i va = _mm_loadu_si128((const __m128i *)(const void *)(pa + i));
        __m128i vb = _mm_loadu_si128((const __m128i *)(const void *)(pb + i));
        if (_mm_movemask_epi8(_mm_cmpeq_epi8(va, vb)) != 0xFFFF) {
            return false;
        }
    }
    if (i < len) {
        __m128i va = _mm_loadu_si128((const __m128i *)(const void *)(pa + len - 16u));
        __m128i vb = _mm_loadu_si128((const __m128i *)(const void *)(pb + len - 16u));
        if (_mm_movemask_epi8(_mm_cmpeq_epi8(va, vb)) != 0xFFFF) {
            return false;
        }
    }
    return true;
}
#endif

#if defined(CUNIQ_X86_DISPATCH) || defined(CUNIQ_X86_STATIC_AVX2)
CUNIQ_TARGET_AVX2 static bool bytes_eq_avx2(const unsigned char *pa, const unsigned char *pb,
                                            size_t len) {
    size_t i = 0;
    for (; i + 32u <= len; i += 32u) {
        __m256i va = _mm256_loadu_si256((const __m256i *)(const void *)(pa + i));
        __m256i vb = _mm256_loadu_si256((const __m256i *)(const void *)(pb + i));
        if (_mm256_movemask_epi8(_mm256_cmpeq_epi8(va, vb)) != -1) {
            return false;
        }
    }
    if (i < len) {
        __m256i va = _mm256_loadu_si256((const __m256i *)(const void *)(pa + len - 32u));
        __m256i vb = _mm256_loadu_si256((const __m256i *)(const void *)(pb + len - 32u));
        if (_mm256_movemask_epi8(_mm256_cmpeq_epi8(va, vb)) != -1) {
            return false;
        }
    }
    return true;
}
#endif

#if defined(CUNIQ_X86_DISPATCH) || defined(CUNIQ_X86_STATIC_AVX512)
CUNIQ_TARGET_AVX512 static bool bytes_eq_avx512(const unsigned char *pa, const unsigned char *pb,
                                                size_t len) {
    size_t i = 0;
    for (; i + 64u <= len; i += 64u) {
        __m512i va = _mm512_loadu_si512((const void *)(pa + i));
        __m512i vb = _mm512_loadu_si512((const void *)(pb + i));
        if (_mm512_cmpneq_epi8_mask(va, vb) != 0ULL) {
            return false;
        }
    }
    if (i < len) {
        __m512i va = _mm512_loadu_si512((const void *)(pa + len - 64u));
        __m512i vb = _mm512_loadu_si512((const void *)(pb + len - 64u));
        if (_mm512_cmpneq_epi8_mask(va, vb) != 0ULL) {
            return false;
        }
    }
    return true;
}
#endif
#endif

bool cuniq_bytes_eq(const char *a, const char *b, size_t len) {
#if defined(__x86_64__)
    const unsigned char *pa = (const unsigned char *)a;
    const unsigned char *pb = (const unsigned char *)b;
#if defined(CUNIQ_X86_STATIC_AVX512)
    if (len >= 64u) {
        return bytes_eq_avx512(pa, pb, len);
    }
#elif defined(CUNIQ_X86_STATIC_AVX2)
    if (len >= 32u) {
        return bytes_eq_avx2(pa, pb, len);
    }
#else
    if (len >= 16u) {
        uint32_t caps = cuniq_x86_detect_caps();
        if (len >= 64u && (caps & CUNIQ_X86_AVX512BW) != 0u) {
            return bytes_eq_avx512(pa, pb, len);
        }
        if (len >= 32u && (caps & CUNIQ_X86_AVX2) != 0u) {
            return bytes_eq_avx2(pa, pb, len);
        }
        return bytes_eq_sse2(pa, pb, len);
    }
#endif
#elif defined(__aarch64__)
    if (len >= 16u) {
        const unsigned char *pa = (const unsigned char *)a;
        const unsigned char *pb = (const unsigned char *)b;
        size_t i = 0;
        for (; i + 32u <= len; i += 32u) {
            uint8x16_t d0 = veorq_u8(vld1q_u8(pa + i), vld1q_u8(pb + i));
            uint8x16_t d1 = veorq_u8(vld1q_u8(pa + i + 16u), vld1q_u8(pb + i + 16u));
            if (vmaxvq_u8(vorrq_u8(d0, d1)) != 0u) {
                return false;
            }
        }
        if (i + 16u <= len) {
            uint8x16_t d = veorq_u8(vld1q_u8(pa + i), vld1q_u8(pb + i));
            if (vmaxvq_u8(d) != 0u) {
                return false;
            }
            i += 16u;
        }
        if (i < len) {
            uint8x16_t d = veorq_u8(vld1q_u8(pa + len - 16u), vld1q_u8(pb + len - 16u));
            if (vmaxvq_u8(d) != 0u) {
                return false;
            }
        }
        return true;
    }
#endif
    return memcmp(a, b, len) == 0;
}

#if defined(__x86_64__)
#if defined(CUNIQ_X86_DISPATCH)
static bool eq_icase_sse2(const unsigned char *pa, const unsigned char *pb, size_t len) {
    const __m128i v63 = _mm_set1_epi8(63);
    const __m128i vm102 = _mm_set1_epi8(-102);
    const __m128i v20 = _mm_set1_epi8(0x20);
    size_t i = 0;
    for (; i + 16u <= len; i += 16u) {
        __m128i va = _mm_loadu_si128((const __m128i *)(const void *)(pa + i));
        __m128i vb = _mm_loadu_si128((const __m128i *)(const void *)(pb + i));
        if (_mm_movemask_epi8(_mm_cmpeq_epi8(va, vb)) == 0xFFFF) {
            continue;
        }
        __m128i ma = _mm_cmpgt_epi8(vm102, _mm_add_epi8(va, v63));
        __m128i mb = _mm_cmpgt_epi8(vm102, _mm_add_epi8(vb, v63));
        __m128i la = _mm_or_si128(va, _mm_and_si128(ma, v20));
        __m128i lb = _mm_or_si128(vb, _mm_and_si128(mb, v20));
        if (_mm_movemask_epi8(_mm_cmpeq_epi8(la, lb)) != 0xFFFF) {
            return false;
        }
    }
    if (i < len) {
        __m128i va = _mm_loadu_si128((const __m128i *)(const void *)(pa + len - 16u));
        __m128i vb = _mm_loadu_si128((const __m128i *)(const void *)(pb + len - 16u));
        if (_mm_movemask_epi8(_mm_cmpeq_epi8(va, vb)) != 0xFFFF) {
            __m128i ma = _mm_cmpgt_epi8(vm102, _mm_add_epi8(va, v63));
            __m128i mb = _mm_cmpgt_epi8(vm102, _mm_add_epi8(vb, v63));
            __m128i la = _mm_or_si128(va, _mm_and_si128(ma, v20));
            __m128i lb = _mm_or_si128(vb, _mm_and_si128(mb, v20));
            if (_mm_movemask_epi8(_mm_cmpeq_epi8(la, lb)) != 0xFFFF) {
                return false;
            }
        }
    }
    return true;
}
#endif

#if defined(CUNIQ_X86_DISPATCH) || defined(CUNIQ_X86_STATIC_AVX2)
CUNIQ_TARGET_AVX2 static bool eq_icase_avx2(const unsigned char *pa, const unsigned char *pb,
                                            size_t len) {
    const __m256i v63 = _mm256_set1_epi8(63);
    const __m256i vm102 = _mm256_set1_epi8(-102);
    const __m256i v20 = _mm256_set1_epi8(0x20);
    size_t i = 0;
    for (; i + 32u <= len; i += 32u) {
        __m256i va = _mm256_loadu_si256((const __m256i *)(const void *)(pa + i));
        __m256i vb = _mm256_loadu_si256((const __m256i *)(const void *)(pb + i));
        if (_mm256_movemask_epi8(_mm256_cmpeq_epi8(va, vb)) == -1) {
            continue;
        }
        __m256i ma = _mm256_cmpgt_epi8(vm102, _mm256_add_epi8(va, v63));
        __m256i mb = _mm256_cmpgt_epi8(vm102, _mm256_add_epi8(vb, v63));
        __m256i la = _mm256_or_si256(va, _mm256_and_si256(ma, v20));
        __m256i lb = _mm256_or_si256(vb, _mm256_and_si256(mb, v20));
        if (_mm256_movemask_epi8(_mm256_cmpeq_epi8(la, lb)) != -1) {
            return false;
        }
    }
    if (i < len) {
        __m256i va = _mm256_loadu_si256((const __m256i *)(const void *)(pa + len - 32u));
        __m256i vb = _mm256_loadu_si256((const __m256i *)(const void *)(pb + len - 32u));
        if (_mm256_movemask_epi8(_mm256_cmpeq_epi8(va, vb)) != -1) {
            __m256i ma = _mm256_cmpgt_epi8(vm102, _mm256_add_epi8(va, v63));
            __m256i mb = _mm256_cmpgt_epi8(vm102, _mm256_add_epi8(vb, v63));
            __m256i la = _mm256_or_si256(va, _mm256_and_si256(ma, v20));
            __m256i lb = _mm256_or_si256(vb, _mm256_and_si256(mb, v20));
            if (_mm256_movemask_epi8(_mm256_cmpeq_epi8(la, lb)) != -1) {
                return false;
            }
        }
    }
    return true;
}
#endif

#if defined(CUNIQ_X86_DISPATCH) || defined(CUNIQ_X86_STATIC_AVX512)
CUNIQ_TARGET_AVX512 static bool eq_icase_avx512(const unsigned char *pa, const unsigned char *pb,
                                                size_t len) {
    const __m512i vA = _mm512_set1_epi8('A');
    const __m512i v25 = _mm512_set1_epi8(25);
    const __m512i v20 = _mm512_set1_epi8(0x20);
    size_t i = 0;
    for (; i + 64u <= len; i += 64u) {
        __m512i va = _mm512_loadu_si512((const void *)(pa + i));
        __m512i vb = _mm512_loadu_si512((const void *)(pb + i));
        if (_mm512_cmpneq_epi8_mask(va, vb) == 0ULL) {
            continue;
        }
        __mmask64 ma = _mm512_cmple_epu8_mask(_mm512_sub_epi8(va, vA), v25);
        __mmask64 mb = _mm512_cmple_epu8_mask(_mm512_sub_epi8(vb, vA), v25);
        __m512i la = _mm512_mask_add_epi8(va, ma, va, v20);
        __m512i lb = _mm512_mask_add_epi8(vb, mb, vb, v20);
        if (_mm512_cmpneq_epi8_mask(la, lb) != 0ULL) {
            return false;
        }
    }
    if (i < len) {
        __m512i va = _mm512_loadu_si512((const void *)(pa + len - 64u));
        __m512i vb = _mm512_loadu_si512((const void *)(pb + len - 64u));
        if (_mm512_cmpneq_epi8_mask(va, vb) != 0ULL) {
            __mmask64 ma = _mm512_cmple_epu8_mask(_mm512_sub_epi8(va, vA), v25);
            __mmask64 mb = _mm512_cmple_epu8_mask(_mm512_sub_epi8(vb, vA), v25);
            __m512i la = _mm512_mask_add_epi8(va, ma, va, v20);
            __m512i lb = _mm512_mask_add_epi8(vb, mb, vb, v20);
            if (_mm512_cmpneq_epi8_mask(la, lb) != 0ULL) {
                return false;
            }
        }
    }
    return true;
}
#endif
#endif

bool cuniq_eq_icase(const char *a, const char *b, size_t len) {
    const unsigned char *pa = (const unsigned char *)a;
    const unsigned char *pb = (const unsigned char *)b;
    size_t i = 0;

#if defined(__aarch64__)
    if (len >= 16u) {
        uint8x16_t vA = vdupq_n_u8((uint8_t)'A');
        uint8x16_t v25 = vdupq_n_u8(25u);
        uint8x16_t v20 = vdupq_n_u8(0x20u);
        for (; i + 16u <= len; i += 16u) {
            uint8x16_t va = vld1q_u8(pa + i);
            uint8x16_t vb = vld1q_u8(pb + i);
            uint8x16_t diff = veorq_u8(va, vb);
            if (vmaxvq_u8(diff) == 0u) {
                continue;
            }
            uint8x16_t ma = vcleq_u8(vsubq_u8(va, vA), v25);
            uint8x16_t mb = vcleq_u8(vsubq_u8(vb, vA), v25);
            uint8x16_t la = vorrq_u8(va, vandq_u8(ma, v20));
            uint8x16_t lb = vorrq_u8(vb, vandq_u8(mb, v20));
            if (vminvq_u8(vceqq_u8(la, lb)) != 0xffu) {
                return false;
            }
        }
    }
#elif defined(__x86_64__)
#if defined(CUNIQ_X86_STATIC_AVX512)
    if (len >= 64u) {
        return eq_icase_avx512(pa, pb, len);
    }
#elif defined(CUNIQ_X86_STATIC_AVX2)
    if (len >= 32u) {
        return eq_icase_avx2(pa, pb, len);
    }
#else
    if (len >= 16u) {
        uint32_t caps = cuniq_x86_detect_caps();
        if (len >= 64u && (caps & CUNIQ_X86_AVX512BW) != 0u) {
            return eq_icase_avx512(pa, pb, len);
        }
        if (len >= 32u && (caps & CUNIQ_X86_AVX2) != 0u) {
            return eq_icase_avx2(pa, pb, len);
        }
        return eq_icase_sse2(pa, pb, len);
    }
#endif
#endif

    for (; i + 8u <= len; i += 8u) {
        uint64_t wa = rd8(pa + i);
        uint64_t wb = rd8(pb + i);
        if (wa != wb && swar_lower8(wa) != swar_lower8(wb)) {
            return false;
        }
    }

    for (; i < len; ++i) {
        if (pa[i] != pb[i] && ascii_lower_u8(pa[i]) != ascii_lower_u8(pb[i])) {
            return false;
        }
    }
    return true;
}

#if defined(__x86_64__)
#if defined(CUNIQ_X86_DISPATCH)
static const char *find_delim_sse2(const char *p, const char *end, uint8_t delim) {
    __m128i vdelim = _mm_set1_epi8((char)delim);
    while ((size_t)(end - p) >= 16u) {
        __m128i v = _mm_loadu_si128((const __m128i *)(const void *)p);
        int mask = _mm_movemask_epi8(_mm_cmpeq_epi8(v, vdelim));
        if (mask != 0) {
            return p + (size_t)__builtin_ctz((unsigned)mask);
        }
        p += 16;
    }
    while (p < end) {
        if ((uint8_t)*p == delim) {
            return p;
        }
        p++;
    }
    return nullptr;
}
#endif

#if defined(CUNIQ_X86_DISPATCH) || defined(CUNIQ_X86_STATIC_AVX2)
CUNIQ_TARGET_AVX2 static const char *find_delim_avx2(const char *p, const char *end,
                                                     uint8_t delim) {
    __m256i vdelim = _mm256_set1_epi8((char)delim);
    while ((size_t)(end - p) >= 32u) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(const void *)p);
        int mask = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, vdelim));
        if (mask != 0) {
            return p + (size_t)__builtin_ctz((unsigned)mask);
        }
        p += 32;
    }
    if ((size_t)(end - p) >= 16u) {
        __m128i v = _mm_loadu_si128((const __m128i *)(const void *)p);
        int mask = _mm_movemask_epi8(_mm_cmpeq_epi8(v, _mm256_castsi256_si128(vdelim)));
        if (mask != 0) {
            return p + (size_t)__builtin_ctz((unsigned)mask);
        }
        p += 16;
    }
    while (p < end) {
        if ((uint8_t)*p == delim) {
            return p;
        }
        p++;
    }
    return nullptr;
}
#endif

#if defined(CUNIQ_X86_DISPATCH) || defined(CUNIQ_X86_STATIC_AVX512)
CUNIQ_TARGET_AVX512 static const char *find_delim_avx512(const char *p, const char *end,
                                                         uint8_t delim) {
    __m512i vdelim = _mm512_set1_epi8((char)delim);
    while ((size_t)(end - p) >= 64u) {
        __m512i v = _mm512_loadu_si512((const void *)p);
        uint64_t mask = (uint64_t)_mm512_cmpeq_epi8_mask(v, vdelim);
        if (mask != 0ULL) {
            return p + (size_t)__builtin_ctzll(mask);
        }
        p += 64;
    }
    if ((size_t)(end - p) >= 32u) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(const void *)p);
        int mask = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, _mm512_castsi512_si256(vdelim)));
        if (mask != 0) {
            return p + (size_t)__builtin_ctz((unsigned)mask);
        }
        p += 32;
    }
    if ((size_t)(end - p) >= 16u) {
        __m128i v = _mm_loadu_si128((const __m128i *)(const void *)p);
        int mask = _mm_movemask_epi8(_mm_cmpeq_epi8(v, _mm512_castsi512_si128(vdelim)));
        if (mask != 0) {
            return p + (size_t)__builtin_ctz((unsigned)mask);
        }
        p += 16;
    }
    while (p < end) {
        if ((uint8_t)*p == delim) {
            return p;
        }
        p++;
    }
    return nullptr;
}
#endif
#endif

const char *cuniq_find_delim(const char *buf, const char *end, uint8_t delim) {
    const char *p = buf;
#if defined(__aarch64__)
    uint8x16_t vdelim = vdupq_n_u8(delim);
    if (AG_LIKELY((size_t)(end - p) >= 16u)) {
        uint8x16_t eq = vceqq_u8(vld1q_u8((const uint8_t *)p), vdelim);
        uint64_t mask =
            vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(eq), 4)), 0);
        if (mask != 0u) {
            return p + ((size_t)__builtin_ctzll(mask) >> 2);
        }
        p += 16;
    }
    while ((size_t)(end - p) >= 64u) {
        uint8x16_t eq0 = vceqq_u8(vld1q_u8((const uint8_t *)p), vdelim);
        uint8x16_t eq1 = vceqq_u8(vld1q_u8((const uint8_t *)(p + 16)), vdelim);
        uint8x16_t eq2 = vceqq_u8(vld1q_u8((const uint8_t *)(p + 32)), vdelim);
        uint8x16_t eq3 = vceqq_u8(vld1q_u8((const uint8_t *)(p + 48)), vdelim);
        uint8x16_t any = vorrq_u8(vorrq_u8(eq0, eq1), vorrq_u8(eq2, eq3));
        if (vmaxvq_u8(any) != 0u) {
            uint64_t m0 =
                vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(eq0), 4)), 0);
            if (m0 != 0u) {
                return p + ((size_t)__builtin_ctzll(m0) >> 2);
            }
            uint64_t m1 =
                vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(eq1), 4)), 0);
            if (m1 != 0u) {
                return p + 16u + ((size_t)__builtin_ctzll(m1) >> 2);
            }
            uint64_t m2 =
                vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(eq2), 4)), 0);
            if (m2 != 0u) {
                return p + 32u + ((size_t)__builtin_ctzll(m2) >> 2);
            }
            uint64_t m3 =
                vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(eq3), 4)), 0);
            return p + 48u + ((size_t)__builtin_ctzll(m3) >> 2);
        }
        p += 64;
    }
    while ((size_t)(end - p) >= 16u) {
        uint8x16_t v = vld1q_u8((const uint8_t *)p);
        uint8x16_t eq = vceqq_u8(v, vdelim);
        uint8x8_t nib = vshrn_n_u16(vreinterpretq_u16_u8(eq), 4);
        uint64_t mask = vget_lane_u64(vreinterpret_u64_u8(nib), 0);
        if (mask != 0u) {
            return p + ((size_t)__builtin_ctzll(mask) >> 2);
        }
        p += 16;
    }
    if (p < end && (size_t)(end - buf) >= 16u) {
        const char *tail = end - 16;
        uint8x16_t v = vld1q_u8((const uint8_t *)tail);
        uint8x16_t eq = vceqq_u8(v, vdelim);
        uint8x8_t nib = vshrn_n_u16(vreinterpretq_u16_u8(eq), 4);
        uint64_t mask = vget_lane_u64(vreinterpret_u64_u8(nib), 0);
        if (mask != 0u) {
            return tail + ((size_t)__builtin_ctzll(mask) >> 2);
        }
        return nullptr;
    }
    while (p < end) {
        if ((uint8_t)*p == delim) {
            return p;
        }
        p++;
    }
    return nullptr;
#elif defined(__x86_64__)
#if defined(CUNIQ_X86_STATIC_AVX512)
    return find_delim_avx512(p, end, delim);
#elif defined(CUNIQ_X86_STATIC_AVX2)
    return find_delim_avx2(p, end, delim);
#else
    uint32_t caps = cuniq_x86_detect_caps();
    if ((size_t)(end - p) >= 64u && (caps & CUNIQ_X86_AVX512BW) != 0u) {
        return find_delim_avx512(p, end, delim);
    }
    if ((caps & CUNIQ_X86_AVX2) != 0u) {
        return find_delim_avx2(p, end, delim);
    }
    return find_delim_sse2(p, end, delim);
#endif
#endif
    size_t rem = (size_t)(end - p);
    if (rem == 0u) {
        return nullptr;
    }
    return ag_simd_memchr(p, delim, rem);
}

AG_INLINE bool is_field_sep(char ch) {
    return ch == ' ' || ch == '\t' || ch == '\n';
}

void cuniq_extract_key(const cuniq_cfg_t *cfg, const char *line, size_t len, const char **key_out,
                       size_t *klen_out) {
    size_t off = 0;
    if (cfg->skip_fields > 0u) {
        for (size_t f = 0; f < cfg->skip_fields && off < len; ++f) {
            while (off < len && is_field_sep(line[off])) {
                off++;
            }
            while (off < len && !is_field_sep(line[off])) {
                off++;
            }
        }
    }
    if (cfg->skip_chars > 0u) {
        if (cfg->skip_chars >= len - off) {
            off = len;
        } else {
            off += cfg->skip_chars;
        }
    }
    size_t rem = len - off;
    if (cfg->has_check_chars && rem > cfg->check_chars) {
        rem = cfg->check_chars;
    }
    *key_out = line + off;
    *klen_out = rem;
}

static size_t next_pow2(size_t n) {
    if (n <= 64u) {
        return 64u;
    }
    size_t p = 64u;
    while (p < n) {
        size_t doubled = 0;
        if (ckd_mul(&doubled, p, 2u)) {
            return 0;
        }
        p = doubled;
    }
    return p;
}

AG_INLINE uint8_t swiss_h2(uint64_t h) {
    return (uint8_t)(h >> 57); // 7-bit fingerprint in [0x00, 0x7F]
}

AG_INLINE void swiss_set_ctrl(uint8_t *ctrl, size_t cap, size_t pos, uint8_t h2) {
    ctrl[pos] = h2;
    if (AG_UNLIKELY(pos < 32u)) {
        ctrl[cap + pos] = h2;
    }
}

bool cuniq_table_init(cuniq_table_t *t, size_t initial_cap, bool ignore_case, bool copy_lines,
                      bool track_all_dups) {
    memset(t, 0, sizeof(*t));
    size_t scap = next_pow2(initial_cap);
    if (scap == 0u) {
        return false;
    }
    size_t ctrl_bytes = 0;
    size_t idx_bytes = 0;
    if (ckd_add(&ctrl_bytes, scap, 32u) || ckd_mul(&idx_bytes, scap, sizeof(uint32_t))) {
        return false;
    }
    t->ctrl = (uint8_t *)malloc(ctrl_bytes);
    t->slot_idx = (uint32_t *)malloc(idx_bytes);
    if (t->ctrl == nullptr || t->slot_idx == nullptr) {
        free(t->ctrl);
        free(t->slot_idx);
        t->ctrl = nullptr;
        t->slot_idx = nullptr;
        return false;
    }
    memset(t->ctrl, CUNIQ_CTRL_EMPTY, ctrl_bytes);

    size_t ecap = (scap * 7u) / 8u;
    if (ecap < 64u) {
        ecap = 64u;
    }
    size_t entry_bytes = 0;
    if (ckd_mul(&entry_bytes, ecap, sizeof(cuniq_entry_t))) {
        free(t->ctrl);
        free(t->slot_idx);
        t->ctrl = nullptr;
        t->slot_idx = nullptr;
        return false;
    }
    t->entries = (cuniq_entry_t *)malloc(entry_bytes);
    if (t->entries == nullptr) {
        free(t->ctrl);
        free(t->slot_idx);
        t->ctrl = nullptr;
        t->slot_idx = nullptr;
        return false;
    }

    t->slot_cap = scap;
    t->entry_cap = ecap;
    t->entry_len = 0;
    t->ignore_case = ignore_case;
    t->copy_lines = copy_lines;
    t->track_all_dups = track_all_dups;
    ag_arena_init(&t->arena, 1024u * 1024u);
    return true;
}

void cuniq_table_destroy(cuniq_table_t *t) {
    free(t->ctrl);
    free(t->slot_idx);
    free(t->entries);
    free(t->occs);
    ag_arena_destroy(&t->arena);
    memset(t, 0, sizeof(*t));
}

#if defined(__x86_64__)
#if defined(CUNIQ_X86_DISPATCH)
static size_t swiss_find_empty_sse2(const uint8_t *ctrl, size_t mask, uint64_t h) {
    size_t pos = (size_t)(h & (uint64_t)mask);
    size_t step = 0;
    const __m128i v_empty = _mm_set1_epi8((char)CUNIQ_CTRL_EMPTY);
    for (;;) {
        __m128i g = _mm_loadu_si128((const __m128i *)(const void *)(ctrl + pos));
        uint32_t m = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(g, v_empty));
        if (AG_LIKELY(m != 0u)) {
            return (pos + (size_t)__builtin_ctz(m)) & mask;
        }
        step += 16u;
        pos = (pos + step) & mask;
    }
}
#endif

CUNIQ_TARGET_AVX2 static size_t swiss_find_empty_avx2(const uint8_t *ctrl, size_t mask,
                                                      uint64_t h) {
    size_t pos = (size_t)(h & (uint64_t)mask);
    size_t step = 0;
    const __m256i v_empty = _mm256_set1_epi8((char)CUNIQ_CTRL_EMPTY);
    for (;;) {
        __m256i g = _mm256_loadu_si256((const __m256i *)(const void *)(ctrl + pos));
        uint32_t m = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(g, v_empty));
        if (AG_LIKELY(m != 0u)) {
            return (pos + (size_t)__builtin_ctz(m)) & mask;
        }
        step += 32u;
        pos = (pos + step) & mask;
    }
}
#endif

static size_t swiss_find_empty(const uint8_t *ctrl, size_t mask, uint64_t h) {
#if defined(__aarch64__)
    size_t pos = (size_t)(h & (uint64_t)mask);
    size_t step = 0;
    const uint8x16_t v_empty = vdupq_n_u8(CUNIQ_CTRL_EMPTY);
    for (;;) {
        uint8x16_t g = vld1q_u8(ctrl + pos);
        uint8x16_t eq = vceqq_u8(g, v_empty);
        uint64_t m =
            vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(eq), 4)), 0);
        if (AG_LIKELY(m != 0ULL)) {
            size_t bit = (size_t)__builtin_ctzll(m) >> 2;
            return (pos + bit) & mask;
        }
        step += 16u;
        pos = (pos + step) & mask;
    }
#elif defined(__x86_64__)
#if defined(CUNIQ_X86_STATIC_AVX512) || defined(CUNIQ_X86_STATIC_AVX2)
    return swiss_find_empty_avx2(ctrl, mask, h);
#else
    if ((cuniq_x86_detect_caps() & CUNIQ_X86_AVX2) != 0u) {
        return swiss_find_empty_avx2(ctrl, mask, h);
    }
    return swiss_find_empty_sse2(ctrl, mask, h);
#endif
#else
    size_t pos = (size_t)(h & (uint64_t)mask);
    size_t step = 0;
    for (;;) {
        for (size_t k = 0; k < 16u; ++k) {
            if (ctrl[pos + k] == CUNIQ_CTRL_EMPTY) {
                return (pos + k) & mask;
            }
        }
        step += 16u;
        pos = (pos + step) & mask;
    }
#endif
}

static bool table_rehash(cuniq_table_t *t, size_t new_cap) {
    size_t ctrl_bytes = 0;
    size_t idx_bytes = 0;
    if (ckd_add(&ctrl_bytes, new_cap, 32u) || ckd_mul(&idx_bytes, new_cap, sizeof(uint32_t))) {
        return false;
    }
    uint8_t *nctrl = (uint8_t *)malloc(ctrl_bytes);
    uint32_t *nidx = (uint32_t *)malloc(idx_bytes);
    if (nctrl == nullptr || nidx == nullptr) {
        free(nctrl);
        free(nidx);
        return false;
    }
    memset(nctrl, CUNIQ_CTRL_EMPTY, ctrl_bytes);

    size_t mask = new_cap - 1u;
    const cuniq_entry_t *entries = t->entries;
    for (size_t i = 0; i < t->entry_len; ++i) {
        uint64_t h = entries[i].hash;
        size_t s = swiss_find_empty(nctrl, mask, h);
        swiss_set_ctrl(nctrl, new_cap, s, swiss_h2(h));
        nidx[s] = (uint32_t)i;
    }

    free(t->ctrl);
    free(t->slot_idx);
    t->ctrl = nctrl;
    t->slot_idx = nidx;
    t->slot_cap = new_cap;
    return true;
}

static bool table_append_occ(cuniq_table_t *t, cuniq_entry_t *e, const char *stored_line,
                             size_t line_len) {
    if (t->occ_len >= (size_t)(UINT32_MAX - 1u)) {
        return false;
    }
    if (t->occ_len == t->occ_cap) {
        size_t ncap = (t->occ_cap == 0u) ? 256u : 0u;
        if (ncap == 0u && ckd_mul(&ncap, t->occ_cap, 2u)) {
            return false;
        }
        size_t bytes = 0;
        if (ckd_mul(&bytes, ncap, sizeof(cuniq_occ_t))) {
            return false;
        }
        cuniq_occ_t *no = (cuniq_occ_t *)realloc(t->occs, bytes);
        if (no == nullptr) {
            return false;
        }
        t->occs = no;
        t->occ_cap = ncap;
    }
    uint32_t oid = (uint32_t)t->occ_len++;
    t->occs[oid].line = stored_line;
    t->occs[oid].line_len = line_len;
    t->occs[oid].next = CUNIQ_EMPTY_SLOT;
    if (e->occ_head == CUNIQ_EMPTY_SLOT) {
        e->occ_head = oid;
        e->occ_tail = oid;
    } else {
        t->occs[e->occ_tail].next = oid;
        e->occ_tail = oid;
    }
    return true;
}

static const char *table_store_line(cuniq_table_t *t, const char *line, size_t line_len) {
    if (!t->copy_lines) {
        return line;
    }
    if (line_len == 0u) {
        return "";
    }
    char *dst = (char *)ag_arena_alloc_aligned(&t->arena, line_len, 1u);
    if (AG_UNLIKELY(dst == nullptr)) {
        return nullptr;
    }
    memcpy(dst, line, line_len);
    return dst;
}

static bool swiss_entry_matches(const cuniq_table_t *t, cuniq_entry_t *e, uint64_t h,
                                const char *key, size_t key_len) {
    if (AG_UNLIKELY(e->hash != h || e->key_len != key_len)) {
        return false;
    }
    if (key_len == 0u) {
        return true;
    }
    const char *ekey = e->line + e->key_off;
    return t->ignore_case ? cuniq_eq_icase(ekey, key, key_len)
                          : cuniq_bytes_eq(ekey, key, key_len);
}

#if defined(__x86_64__)
// Returns existing matching entry pointer, or nullptr while setting *insert_pos_out.
#if defined(CUNIQ_X86_DISPATCH)
static cuniq_entry_t *swiss_probe_sse2(cuniq_table_t *t, uint64_t h, uint8_t h2, const char *key,
                                       size_t key_len, size_t *insert_pos_out) {
    const size_t mask = t->slot_cap - 1u;
    size_t pos = (size_t)(h & (uint64_t)mask);
    size_t step = 0;
    const uint8_t *ctrl = t->ctrl;
    const uint32_t *slot_idx = t->slot_idx;
    const __m128i vh2 = _mm_set1_epi8((char)h2);
    const __m128i vempty = _mm_set1_epi8((char)CUNIQ_CTRL_EMPTY);

    for (;;) {
        __m128i g = _mm_loadu_si128((const __m128i *)(const void *)(ctrl + pos));
        uint32_t mh2 = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(g, vh2));
        while (mh2 != 0u) {
            size_t bit = (size_t)__builtin_ctz(mh2);
            size_t s = (pos + bit) & mask;
            cuniq_entry_t *e = &t->entries[slot_idx[s]];
            if (AG_LIKELY(swiss_entry_matches(t, e, h, key, key_len))) {
                return e;
            }
            mh2 &= mh2 - 1u;
        }
        uint32_t me = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(g, vempty));
        if (AG_LIKELY(me != 0u)) {
            *insert_pos_out = (pos + (size_t)__builtin_ctz(me)) & mask;
            return nullptr;
        }
        step += 16u;
        pos = (pos + step) & mask;
    }
}
#endif

CUNIQ_TARGET_AVX2 static cuniq_entry_t *swiss_probe_avx2(cuniq_table_t *t, uint64_t h, uint8_t h2,
                                                         const char *key, size_t key_len,
                                                         size_t *insert_pos_out) {
    const size_t mask = t->slot_cap - 1u;
    size_t pos = (size_t)(h & (uint64_t)mask);
    size_t step = 0;
    const uint8_t *ctrl = t->ctrl;
    const uint32_t *slot_idx = t->slot_idx;
    const __m256i vh2 = _mm256_set1_epi8((char)h2);
    const __m256i vempty = _mm256_set1_epi8((char)CUNIQ_CTRL_EMPTY);

    for (;;) {
        __m256i g = _mm256_loadu_si256((const __m256i *)(const void *)(ctrl + pos));
        uint32_t mh2 = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(g, vh2));
        while (mh2 != 0u) {
            size_t bit = (size_t)__builtin_ctz(mh2);
            size_t s = (pos + bit) & mask;
            cuniq_entry_t *e = &t->entries[slot_idx[s]];
            if (AG_LIKELY(swiss_entry_matches(t, e, h, key, key_len))) {
                return e;
            }
            mh2 &= mh2 - 1u;
        }
        uint32_t me = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(g, vempty));
        if (AG_LIKELY(me != 0u)) {
            *insert_pos_out = (pos + (size_t)__builtin_ctz(me)) & mask;
            return nullptr;
        }
        step += 32u;
        pos = (pos + step) & mask;
    }
}
#endif

bool cuniq_table_insert(cuniq_table_t *t, const char *line, size_t line_len, size_t key_off,
                        size_t key_len, bool *is_new_out) {
    const char *key = line + key_off;
    uint64_t h = t->ignore_case ? cuniq_hash_bytes_icase(key, key_len)
                                : cuniq_hash_bytes(key, key_len);
    uint8_t h2 = swiss_h2(h);

    // Keep SwissTable load factor <= 87.5% (7/8)
    if (AG_UNLIKELY((t->entry_len + 1u) * 8u >= t->slot_cap * 7u)) {
        size_t ncap = 0;
        if (ckd_mul(&ncap, t->slot_cap, 2u) || !table_rehash(t, ncap)) {
            return false;
        }
    }

    size_t insert_pos = 0;

#if defined(__x86_64__)
    cuniq_entry_t *found = nullptr;
#if defined(CUNIQ_X86_STATIC_AVX512) || defined(CUNIQ_X86_STATIC_AVX2)
    found = swiss_probe_avx2(t, h, h2, key, key_len, &insert_pos);
#else
    if ((cuniq_x86_detect_caps() & CUNIQ_X86_AVX2) != 0u) {
        found = swiss_probe_avx2(t, h, h2, key, key_len, &insert_pos);
    } else {
        found = swiss_probe_sse2(t, h, h2, key, key_len, &insert_pos);
    }
#endif
    if (found != nullptr) {
        found->count++;
        if (t->track_all_dups) {
            const char *stored = table_store_line(t, line, line_len);
            if (stored == nullptr || !table_append_occ(t, found, stored, line_len)) {
                return false;
            }
        }
        if (is_new_out != nullptr) {
            *is_new_out = false;
        }
        return true;
    }
#elif defined(__aarch64__)
    size_t mask = t->slot_cap - 1u;
    size_t pos = (size_t)(h & (uint64_t)mask);
    size_t step = 0;
    const uint8_t *ctrl = t->ctrl;
    const uint32_t *slot_idx = t->slot_idx;
    const uint8x16_t vh2 = vdupq_n_u8(h2);
    const uint8x16_t vempty = vdupq_n_u8(CUNIQ_CTRL_EMPTY);
    for (;;) {
        uint8x16_t g = vld1q_u8(ctrl + pos);
        uint8x16_t mh2_v = vceqq_u8(g, vh2);
        uint64_t mh2 =
            vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(mh2_v), 4)), 0);
        while (mh2 != 0ULL) {
            size_t bit = (size_t)__builtin_ctzll(mh2) >> 2;
            size_t s = (pos + bit) & mask;
            cuniq_entry_t *e = &t->entries[slot_idx[s]];
            if (AG_LIKELY(swiss_entry_matches(t, e, h, key, key_len))) {
                e->count++;
                if (t->track_all_dups) {
                    const char *stored = table_store_line(t, line, line_len);
                    if (stored == nullptr || !table_append_occ(t, e, stored, line_len)) {
                        return false;
                    }
                }
                if (is_new_out != nullptr) {
                    *is_new_out = false;
                }
                return true;
            }
            mh2 &= ~(0xFULL << (bit << 2));
        }

        uint8x16_t me_v = vceqq_u8(g, vempty);
        uint64_t me =
            vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(me_v), 4)), 0);
        if (AG_LIKELY(me != 0ULL)) {
            size_t bit = (size_t)__builtin_ctzll(me) >> 2;
            insert_pos = (pos + bit) & mask;
            break;
        }
        step += 16u;
        pos = (pos + step) & mask;
    }
#else
    size_t mask = t->slot_cap - 1u;
    size_t pos = (size_t)(h & (uint64_t)mask);
    size_t step = 0;
    const uint8_t *ctrl = t->ctrl;
    const uint32_t *slot_idx = t->slot_idx;
    for (;;) {
        size_t first_empty = SIZE_MAX;
        for (size_t k = 0; k < 16u; ++k) {
            uint8_t c = ctrl[pos + k];
            if (c == h2) {
                size_t s = (pos + k) & mask;
                cuniq_entry_t *e = &t->entries[slot_idx[s]];
                if (swiss_entry_matches(t, e, h, key, key_len)) {
                    e->count++;
                    if (t->track_all_dups) {
                        const char *stored = table_store_line(t, line, line_len);
                        if (stored == nullptr || !table_append_occ(t, e, stored, line_len)) {
                            return false;
                        }
                    }
                    if (is_new_out != nullptr) {
                        *is_new_out = false;
                    }
                    return true;
                }
            } else if (c == CUNIQ_CTRL_EMPTY && first_empty == SIZE_MAX) {
                first_empty = (pos + k) & mask;
            }
        }
        if (first_empty != SIZE_MAX) {
            insert_pos = first_empty;
            break;
        }
        step += 16u;
        pos = (pos + step) & mask;
    }
#endif

    if (AG_UNLIKELY(t->entry_len >= (size_t)(UINT32_MAX - 1u))) {
        return false;
    }
    if (AG_UNLIKELY(t->entry_len == t->entry_cap)) {
        size_t ncap = 16u;
        size_t bytes = 0;
        if ((t->entry_cap > 0u && ckd_mul(&ncap, t->entry_cap, 2u)) ||
            ckd_mul(&bytes, ncap, sizeof(cuniq_entry_t))) {
            return false;
        }
        cuniq_entry_t *ne = (cuniq_entry_t *)realloc(t->entries, bytes);
        if (ne == nullptr) {
            return false;
        }
        t->entries = ne;
        t->entry_cap = ncap;
    }

    const char *stored = table_store_line(t, line, line_len);
    if (AG_UNLIKELY(stored == nullptr)) {
        return false;
    }

    uint32_t idx = (uint32_t)t->entry_len++;
    cuniq_entry_t *e = &t->entries[idx];
    e->hash = h;
    e->count = 1u;
    e->line = stored;
    e->line_len = line_len;
    e->key_off = key_off;
    e->key_len = key_len;
    e->occ_head = CUNIQ_EMPTY_SLOT;
    e->occ_tail = CUNIQ_EMPTY_SLOT;

    if (t->track_all_dups) {
        if (!table_append_occ(t, e, stored, line_len)) {
            t->entry_len--;
            return false;
        }
    }

    swiss_set_ctrl(t->ctrl, t->slot_cap, insert_pos, h2);
    t->slot_idx[insert_pos] = idx;

    if (is_new_out != nullptr) {
        *is_new_out = true;
    }
    return true;
}

AG_INLINE bool entry_better(const cuniq_entry_t *entries, uint32_t a, uint32_t b) {
    uint64_t ca = entries[a].count;
    uint64_t cb = entries[b].count;
    if (ca != cb) {
        return ca > cb;
    }
    return a < b;
}

static void heap_sift_up(const cuniq_entry_t *entries, uint32_t *heap, size_t pos) {
    while (pos > 0u) {
        size_t parent = (pos - 1u) >> 1;
        // Min-heap by rank: worse element rises to root (parent better than child => swap)
        if (entry_better(entries, heap[parent], heap[pos])) {
            uint32_t tmp = heap[parent];
            heap[parent] = heap[pos];
            heap[pos] = tmp;
            pos = parent;
        } else {
            break;
        }
    }
}

static void heap_sift_down(const cuniq_entry_t *entries, uint32_t *heap, size_t hsize, size_t pos) {
    for (;;) {
        size_t left = (pos << 1) + 1u;
        if (left >= hsize) {
            break;
        }
        size_t right = left + 1u;
        size_t worst = left;
        if (right < hsize && entry_better(entries, heap[left], heap[right])) {
            worst = right;
        }
        if (entry_better(entries, heap[pos], heap[worst])) {
            uint32_t tmp = heap[pos];
            heap[pos] = heap[worst];
            heap[worst] = tmp;
            pos = worst;
        } else {
            break;
        }
    }
}

bool cuniq_table_top_n(const cuniq_table_t *t, uint64_t top_n, bool only_repeated, bool only_unique,
                       uint32_t **indices_out, size_t *count_out) {
    *indices_out = nullptr;
    *count_out = 0;

    if (top_n == 0u || t->entry_len == 0u || (only_repeated && only_unique)) {
        return true;
    }

    size_t cap = (top_n < (uint64_t)t->entry_len) ? (size_t)top_n : t->entry_len;
    size_t bytes = 0;
    if (ckd_mul(&bytes, cap, sizeof(uint32_t))) {
        return false;
    }
    uint32_t *heap = (uint32_t *)malloc(bytes);
    if (heap == nullptr) {
        return false;
    }

    size_t hsize = 0;
    const cuniq_entry_t *entries = t->entries;
    for (size_t i = 0; i < t->entry_len; ++i) {
        uint64_t cnt = entries[i].count;
        if (only_repeated && cnt <= 1u) {
            continue;
        }
        if (only_unique && cnt != 1u) {
            continue;
        }
        uint32_t idx = (uint32_t)i;
        if (hsize < cap) {
            heap[hsize] = idx;
            heap_sift_up(entries, heap, hsize);
            hsize++;
        } else if (entry_better(entries, idx, heap[0])) {
            heap[0] = idx;
            heap_sift_down(entries, heap, hsize, 0u);
        }
    }

    if (hsize == 0u) {
        free(heap);
        return true;
    }

    // In-place heap sort: pop worst elements to the end -> [0..hsize-1] becomes best-to-worst
    for (size_t rem = hsize; rem > 1u; --rem) {
        uint32_t worst = heap[0];
        heap[0] = heap[rem - 1u];
        heap[rem - 1u] = worst;
        heap_sift_down(entries, heap, rem - 1u, 0u);
    }

    *indices_out = heap;
    *count_out = hsize;
    return true;
}
