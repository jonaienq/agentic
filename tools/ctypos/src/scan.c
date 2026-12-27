#include "ctypos.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <pthread/qos.h>
#include <sys/attr.h>
#include <sys/sysctl.h>
#include <sys/vnode.h>
#elif defined(__linux__)
#include <sys/syscall.h>
#if defined(__has_include)
#if __has_include(<linux/io_uring.h>) && defined(__NR_io_uring_setup) &&                           \
    defined(__NR_io_uring_enter) && defined(__NR_io_uring_register)
#include <linux/io_uring.h>
#include <sys/mman.h>
#define CT_USE_IO_URING 1
#endif
#endif
#ifndef CT_USE_IO_URING
#define CT_USE_IO_URING 0
#endif
struct ct_linux_dirent64 {
    uint64_t d_ino;
    int64_t d_off;
    uint16_t d_reclen;
    uint8_t d_type;
    char d_name[];
};
#endif

#if defined(__aarch64__) && (!defined(__BYTE_ORDER__) || __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
#define CT_USE_NEON 1
#include <arm_neon.h>
#elif defined(__x86_64__)
#define CT_USE_X86 1
#include <immintrin.h>
#endif

#if defined(CT_USE_X86)
#if defined(__AVX512F__) && defined(__AVX512BW__)
#define CT_X86_STATIC_AVX512 1
#define CT_X86_STATIC_AVX2 0
#define CT_X86_DISPATCH 0
#define CT_TARGET_AVX512
#define CT_TARGET_AVX512_INLINE
#elif defined(__AVX2__)
#define CT_X86_STATIC_AVX512 0
#define CT_X86_STATIC_AVX2 1
#define CT_X86_DISPATCH 0
#define CT_TARGET_AVX2
#define CT_TARGET_AVX2_INLINE
#else
#define CT_X86_STATIC_AVX512 0
#define CT_X86_STATIC_AVX2 0
#define CT_X86_DISPATCH 1
#define CT_TARGET_AVX2 __attribute__((target("avx2,popcnt"), noinline))
#define CT_TARGET_AVX2_INLINE __attribute__((target("avx2,popcnt")))
#define CT_TARGET_AVX512 __attribute__((target("avx512f,avx512bw,popcnt"), noinline))
#define CT_TARGET_AVX512_INLINE __attribute__((target("avx512f,avx512bw,popcnt")))

enum : uint32_t {
    CT_X86_INIT = 1u << 0,
    CT_X86_AVX2 = 1u << 1,
    CT_X86_AVX512BW = 1u << 2,
};

static _Atomic uint32_t g_ct_x86_caps = 0;

static inline void ct_cpuid(uint32_t leaf, uint32_t subleaf, uint32_t *eax, uint32_t *ebx,
                            uint32_t *ecx, uint32_t *edx) {
    __asm__ volatile("cpuid"
                     : "=a"(*eax), "=b"(*ebx), "=c"(*ecx), "=d"(*edx)
                     : "a"(leaf), "c"(subleaf));
}

static inline uint64_t ct_xgetbv0(void) {
    uint32_t eax = 0;
    uint32_t edx = 0;
    __asm__ volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0u));
    return ((uint64_t)edx << 32) | eax;
}

static uint32_t ct_x86_detect_caps(void) {
    uint32_t c = atomic_load_explicit(&g_ct_x86_caps, memory_order_relaxed);
    if (AG_LIKELY(c != 0u)) {
        return c;
    }
    uint32_t caps = CT_X86_INIT;
    uint32_t eax = 0, ebx = 0, ecx = 0, edx = 0;
    ct_cpuid(0u, 0u, &eax, &ebx, &ecx, &edx);
    if (eax >= 7u) {
        ct_cpuid(1u, 0u, &eax, &ebx, &ecx, &edx);
        bool popcnt = (ecx & (1u << 23)) != 0u;
        bool osxsave = (ecx & (1u << 27)) != 0u;
        bool avx = (ecx & (1u << 28)) != 0u;
        if (popcnt && osxsave && avx) {
            uint64_t xcr0 = ct_xgetbv0();
            bool ymm_ok = (xcr0 & 0x6ULL) == 0x6ULL;
            bool zmm_ok = (xcr0 & 0xE6ULL) == 0xE6ULL;
            ct_cpuid(7u, 0u, &eax, &ebx, &ecx, &edx);
            if (ymm_ok && (ebx & (1u << 5)) != 0u) {
                caps |= CT_X86_AVX2;
            }
            if (zmm_ok && (ebx & (1u << 16)) != 0u && (ebx & (1u << 30)) != 0u) {
                caps |= CT_X86_AVX512BW;
            }
        }
    }
    atomic_store_explicit(&g_ct_x86_caps, caps, memory_order_relaxed);
    return caps;
}
#endif
#endif

// ============================================================================
// Results container
// ============================================================================

void ct_results_init(ct_results_t *res) {
    memset(res, 0, sizeof(*res));
    ag_arena_init(&res->arena, 32768);
    ag_buf_init(&res->diff_buf);
}

void ct_results_destroy(ct_results_t *res) {
    free(res->items);
    ag_arena_destroy(&res->arena);
    ag_buf_destroy(&res->diff_buf);
    memset(res, 0, sizeof(*res));
}

static bool results_push(ct_results_t *res, const char *path, size_t path_len,
                         uint32_t line_num, uint32_t col_num, uint32_t byte_offset,
                         size_t file_offset, const char *typo, uint16_t typo_len,
                         const char *corr, uint16_t corr_len) {
    if (res->len == res->cap) {
        size_t ncap = res->cap == 0 ? 32 : res->cap * 2;
        ct_finding_t *ni = (ct_finding_t *)realloc(res->items, ncap * sizeof(ct_finding_t));
        if (AG_UNLIKELY(ni == nullptr)) {
            return false;
        }
        res->items = ni;
        res->cap = ncap;
    }

    char *pdup = nullptr;
    if (res->len > 0 && res->items[res->len - 1].path_len == path_len &&
        memcmp(res->items[res->len - 1].path, path, path_len) == 0) {
        pdup = res->items[res->len - 1].path;
    } else {
        pdup = ag_arena_strndup(&res->arena, path, path_len);
        if (AG_UNLIKELY(pdup == nullptr)) return false;
    }

    char *tdup = ag_arena_strndup(&res->arena, typo, typo_len);
    char *cdup = ag_arena_strndup(&res->arena, corr, corr_len);
    if (AG_UNLIKELY(tdup == nullptr || cdup == nullptr)) {
        return false;
    }

    res->items[res->len++] = (ct_finding_t){
        .path = pdup,
        .path_len = path_len,
        .line_num = line_num,
        .col_num = col_num,
        .byte_offset = byte_offset,
        .file_offset = file_offset,
        .typo_len = typo_len,
        .corr_len = corr_len,
        .typo = tdup,
        .correction = cdup,
    };
    return true;
}

static int cmp_finding(const void *a, const void *b) {
    const ct_finding_t *fa = (const ct_finding_t *)a;
    const ct_finding_t *fb = (const ct_finding_t *)b;
    int c = strcmp(fa->path, fb->path);
    if (c != 0) return c;
    if (fa->file_offset < fb->file_offset) return -1;
    if (fa->file_offset > fb->file_offset) return 1;
    return 0;
}

void ct_results_sort(ct_results_t *res) {
    if (res->len > 1) {
        qsort(res->items, res->len, sizeof(ct_finding_t), cmp_finding);
    }
}

// ============================================================================
// Binary detection (SIMD: ARM64 NEON + x86_64 SSE2/AVX2/AVX-512BW) & span helpers
// ============================================================================

#if defined(CT_USE_X86)
#if CT_X86_STATIC_AVX512 || CT_X86_DISPATCH
static CT_TARGET_AVX512 bool ct_is_binary_avx512(const unsigned char *p, size_t n) {
    size_t i = 0;
    const __m512i vzero = _mm512_setzero_si512();
    for (; i + 64 <= n; i += 64) {
        __m512i v = _mm512_loadu_si512((const void *)(p + i));
        if (AG_UNLIKELY(_mm512_cmpeq_epi8_mask(v, vzero) != 0)) {
            return true;
        }
    }
    if (i + 32 <= n) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(const void *)(p + i));
        if (AG_UNLIKELY(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, _mm256_setzero_si256())) != 0)) {
            return true;
        }
        i += 32;
    }
    if (i + 16 <= n) {
        __m128i v = _mm_loadu_si128((const __m128i *)(const void *)(p + i));
        if (AG_UNLIKELY(_mm_movemask_epi8(_mm_cmpeq_epi8(v, _mm_setzero_si128())) != 0)) {
            return true;
        }
        i += 16;
    }
    for (; i < n; ++i) {
        if (p[i] == 0) return true;
    }
    return false;
}
#endif

#if CT_X86_STATIC_AVX2 || CT_X86_DISPATCH
static CT_TARGET_AVX2 bool ct_is_binary_avx2(const unsigned char *p, size_t n) {
    size_t i = 0;
    const __m256i vzero = _mm256_setzero_si256();
    for (; i + 64 <= n; i += 64) {
        __m256i v0 = _mm256_loadu_si256((const __m256i *)(const void *)(p + i));
        __m256i v1 = _mm256_loadu_si256((const __m256i *)(const void *)(p + i + 32));
        __m256i m = _mm256_min_epu8(v0, v1);
        if (AG_UNLIKELY(_mm256_movemask_epi8(_mm256_cmpeq_epi8(m, vzero)) != 0)) {
            return true;
        }
    }
    if (i + 32 <= n) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(const void *)(p + i));
        if (AG_UNLIKELY(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, vzero)) != 0)) {
            return true;
        }
        i += 32;
    }
    if (i + 16 <= n) {
        __m128i v = _mm_loadu_si128((const __m128i *)(const void *)(p + i));
        if (AG_UNLIKELY(_mm_movemask_epi8(_mm_cmpeq_epi8(v, _mm_setzero_si128())) != 0)) {
            return true;
        }
        i += 16;
    }
    for (; i < n; ++i) {
        if (p[i] == 0) return true;
    }
    return false;
}
#endif

#if CT_X86_DISPATCH
static bool ct_is_binary_sse2(const unsigned char *p, size_t n) {
    size_t i = 0;
    const __m128i vzero = _mm_setzero_si128();
    for (; i + 32 <= n; i += 32) {
        __m128i v0 = _mm_loadu_si128((const __m128i *)(const void *)(p + i));
        __m128i v1 = _mm_loadu_si128((const __m128i *)(const void *)(p + i + 16));
        __m128i m = _mm_min_epu8(v0, v1);
        if (AG_UNLIKELY(_mm_movemask_epi8(_mm_cmpeq_epi8(m, vzero)) != 0)) {
            return true;
        }
    }
    if (i + 16 <= n) {
        __m128i v = _mm_loadu_si128((const __m128i *)(const void *)(p + i));
        if (AG_UNLIKELY(_mm_movemask_epi8(_mm_cmpeq_epi8(v, vzero)) != 0)) {
            return true;
        }
        i += 16;
    }
    for (; i < n; ++i) {
        if (p[i] == 0) return true;
    }
    return false;
}
#endif
#endif

bool ct_is_binary(const char *buf, size_t len) {
    size_t n = len < CT_BINARY_CHECK_BYTES ? len : CT_BINARY_CHECK_BYTES;
    if (n == 0) return false;
    const unsigned char *p = (const unsigned char *)buf;

#if defined(CT_USE_NEON)
    size_t i = 0;
    for (; i + 64 <= n; i += 64) {
        uint8x16_t v0 = vld1q_u8(p + i);
        uint8x16_t v1 = vld1q_u8(p + i + 16);
        uint8x16_t v2 = vld1q_u8(p + i + 32);
        uint8x16_t v3 = vld1q_u8(p + i + 48);
        uint8x16_t m01 = vminq_u8(v0, v1);
        uint8x16_t m23 = vminq_u8(v2, v3);
        if (AG_UNLIKELY(vminvq_u8(vminq_u8(m01, m23)) == 0)) {
            return true;
        }
    }
    for (; i + 16 <= n; i += 16) {
        if (AG_UNLIKELY(vminvq_u8(vld1q_u8(p + i)) == 0)) {
            return true;
        }
    }
    for (; i < n; ++i) {
        if (p[i] == 0) return true;
    }
    return false;
#elif defined(CT_USE_X86)
#if CT_X86_STATIC_AVX512
    return ct_is_binary_avx512(p, n);
#elif CT_X86_STATIC_AVX2
    return ct_is_binary_avx2(p, n);
#else
    if (n < 16) {
        for (size_t i = 0; i < n; ++i) {
            if (p[i] == 0) return true;
        }
        return false;
    }
    uint32_t caps = ct_x86_detect_caps();
    if ((caps & CT_X86_AVX512BW) != 0u) {
        return ct_is_binary_avx512(p, n);
    }
    if ((caps & CT_X86_AVX2) != 0u) {
        return ct_is_binary_avx2(p, n);
    }
    return ct_is_binary_sse2(p, n);
#endif
#else
    return memchr(p, '\0', n) != nullptr;
#endif
}

static int cmp_span(const void *a, const void *b) {
    const ct_span_t *sa = (const ct_span_t *)a;
    const ct_span_t *sb = (const ct_span_t *)b;
    if (sa->start < sb->start) return -1;
    if (sa->start > sb->start) return 1;
    if (sa->end < sb->end) return -1;
    if (sa->end > sb->end) return 1;
    return 0;
}

static size_t sort_and_merge_spans(ct_span_t *spans, size_t n) {
    if (n <= 1) return n;
    qsort(spans, n, sizeof(ct_span_t), cmp_span);
    size_t out = 0;
    for (size_t i = 0; i < n; ++i) {
        if (out > 0 && spans[i].start <= spans[out - 1].end) {
            if (spans[i].end > spans[out - 1].end) {
                spans[out - 1].end = spans[i].end;
            }
        } else {
            spans[out++] = spans[i];
        }
    }
    return out;
}

AG_INLINE bool span_overlaps(const ct_span_t *spans, size_t n, size_t *cursor,
                             size_t start, size_t end) {
    size_t i = *cursor;
    while (i < n && spans[i].end <= start) {
        i++;
    }
    *cursor = i;
    return i < n && spans[i].start < end;
}

// ============================================================================
// Fast ASCII classification tables (L1-resident) & SIMD non-ident skipper
// ============================================================================

enum : uint8_t {
    CH_LOWER = 1U << 0,
    CH_UPPER = 1U << 1,
    CH_DIGIT = 1U << 2,
    CH_UNDER = 1U << 3,
};

static const uint8_t k_ch_cls[256] = {
    ['0'] = CH_DIGIT, ['1'] = CH_DIGIT, ['2'] = CH_DIGIT, ['3'] = CH_DIGIT, ['4'] = CH_DIGIT,
    ['5'] = CH_DIGIT, ['6'] = CH_DIGIT, ['7'] = CH_DIGIT, ['8'] = CH_DIGIT, ['9'] = CH_DIGIT,
    ['A'] = CH_UPPER, ['B'] = CH_UPPER, ['C'] = CH_UPPER, ['D'] = CH_UPPER, ['E'] = CH_UPPER,
    ['F'] = CH_UPPER, ['G'] = CH_UPPER, ['H'] = CH_UPPER, ['I'] = CH_UPPER, ['J'] = CH_UPPER,
    ['K'] = CH_UPPER, ['L'] = CH_UPPER, ['M'] = CH_UPPER, ['N'] = CH_UPPER, ['O'] = CH_UPPER,
    ['P'] = CH_UPPER, ['Q'] = CH_UPPER, ['R'] = CH_UPPER, ['S'] = CH_UPPER, ['T'] = CH_UPPER,
    ['U'] = CH_UPPER, ['V'] = CH_UPPER, ['W'] = CH_UPPER, ['X'] = CH_UPPER, ['Y'] = CH_UPPER,
    ['Z'] = CH_UPPER, ['_'] = CH_UNDER,
    ['a'] = CH_LOWER, ['b'] = CH_LOWER, ['c'] = CH_LOWER, ['d'] = CH_LOWER, ['e'] = CH_LOWER,
    ['f'] = CH_LOWER, ['g'] = CH_LOWER, ['h'] = CH_LOWER, ['i'] = CH_LOWER, ['j'] = CH_LOWER,
    ['k'] = CH_LOWER, ['l'] = CH_LOWER, ['m'] = CH_LOWER, ['n'] = CH_LOWER, ['o'] = CH_LOWER,
    ['p'] = CH_LOWER, ['q'] = CH_LOWER, ['r'] = CH_LOWER, ['s'] = CH_LOWER, ['t'] = CH_LOWER,
    ['u'] = CH_LOWER, ['v'] = CH_LOWER, ['w'] = CH_LOWER, ['x'] = CH_LOWER, ['y'] = CH_LOWER,
    ['z'] = CH_LOWER,
};

static inline bool is_lower(unsigned char c) { return c >= 'a' && c <= 'z'; }
static inline bool is_upper(unsigned char c) { return c >= 'A' && c <= 'Z'; }
static inline bool is_alpha(unsigned char c) { return ((c | 0x20U) >= 'a' && (c | 0x20U) <= 'z'); }
static inline bool is_digit(unsigned char c) { return c >= '0' && c <= '9'; }
static inline bool is_hex(unsigned char c) {
    return (c >= '0' && c <= '9') || ((c | 0x20U) >= 'a' && (c | 0x20U) <= 'f');
}
static inline bool is_ident(unsigned char c) { return k_ch_cls[c] != 0; }
static inline bool is_url_stop(unsigned char c) {
    return c <= ' ' || c == '"' || c == '\'' || c == '`' || c == ')' || c == ']' ||
           c == '}' || c == '>' || c == '<' || c == ',' || c == ';';
}
static inline bool is_b64_char(unsigned char c) {
    return k_ch_cls[c] != 0 ? (c != '_') : (c == '+' || c == '/' || c == '=');
}

// ============================================================================
// Vectorized 64-byte / 32-byte / 16-byte ASCII Identifier Classifiers
// (ARM64 NEON + x86_64 Runtime-Dispatched SSE2 / AVX2 / AVX-512BW)
// ============================================================================

#if defined(CT_USE_NEON)

static inline uint32_t ct_neon_movemask_16(uint8x16_t m) {
    static const uint8_t k_bits[16] = {0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
                                       0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80};
    uint8x16_t t = vandq_u8(m, vld1q_u8(k_bits));
    uint8x16_t p1 = vpaddq_u8(t, t);
    uint8x16_t p2 = vpaddq_u8(p1, p1);
    uint8x16_t p3 = vpaddq_u8(p2, p2);
    return (uint32_t)vgetq_lane_u16(vreinterpretq_u16_u8(p3), 0);
}

static inline uint64_t ct_neon_movemask_64x4(uint8x16_t m0, uint8x16_t m1,
                                             uint8x16_t m2, uint8x16_t m3) {
    static const uint8_t k_bits[16] = {0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
                                       0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80};
    uint8x16_t vb = vld1q_u8(k_bits);
    uint8x16_t t0 = vandq_u8(m0, vb);
    uint8x16_t t1 = vandq_u8(m1, vb);
    uint8x16_t t2 = vandq_u8(m2, vb);
    uint8x16_t t3 = vandq_u8(m3, vb);
    uint8x16_t sum0 = vpaddq_u8(t0, t1);
    uint8x16_t sum1 = vpaddq_u8(t2, t3);
    sum0 = vpaddq_u8(sum0, sum1);
    sum0 = vpaddq_u8(sum0, sum0);
    return vgetq_lane_u64(vreinterpretq_u64_u8(sum0), 0);
}

static inline size_t ct_classify_neon(const char *ptr, size_t avail_len,
                                      uint64_t *out_ident, uint64_t *out_lower,
                                      uint64_t *out_upper, uint64_t *out_bs,
                                      uint64_t *out_nl) {
    const uint8_t *p = (const uint8_t *)ptr;
    const uint8x16_t v_a = vdupq_n_u8((uint8_t)'a');
    const uint8x16_t v_A = vdupq_n_u8((uint8_t)'A');
    const uint8x16_t v_25 = vdupq_n_u8(25U);
    const uint8x16_t v_0 = vdupq_n_u8((uint8_t)'0');
    const uint8x16_t v_9 = vdupq_n_u8(9U);
    const uint8x16_t v_us = vdupq_n_u8((uint8_t)'_');
    const uint8x16_t v_bs = vdupq_n_u8((uint8_t)'\\');
    const uint8x16_t v_nl = vdupq_n_u8((uint8_t)'\n');

    if (AG_LIKELY(avail_len >= 64)) {
        uint8x16_t v0 = vld1q_u8(p);
        uint8x16_t v1 = vld1q_u8(p + 16);
        uint8x16_t v2 = vld1q_u8(p + 32);
        uint8x16_t v3 = vld1q_u8(p + 48);

        uint8x16_t lo0 = vcleq_u8(vsubq_u8(v0, v_a), v_25);
        uint8x16_t lo1 = vcleq_u8(vsubq_u8(v1, v_a), v_25);
        uint8x16_t lo2 = vcleq_u8(vsubq_u8(v2, v_a), v_25);
        uint8x16_t lo3 = vcleq_u8(vsubq_u8(v3, v_a), v_25);

        uint8x16_t up0 = vcleq_u8(vsubq_u8(v0, v_A), v_25);
        uint8x16_t up1 = vcleq_u8(vsubq_u8(v1, v_A), v_25);
        uint8x16_t up2 = vcleq_u8(vsubq_u8(v2, v_A), v_25);
        uint8x16_t up3 = vcleq_u8(vsubq_u8(v3, v_A), v_25);

        uint8x16_t du0 = vorrq_u8(vcleq_u8(vsubq_u8(v0, v_0), v_9), vceqq_u8(v0, v_us));
        uint8x16_t du1 = vorrq_u8(vcleq_u8(vsubq_u8(v1, v_0), v_9), vceqq_u8(v1, v_us));
        uint8x16_t du2 = vorrq_u8(vcleq_u8(vsubq_u8(v2, v_0), v_9), vceqq_u8(v2, v_us));
        uint8x16_t du3 = vorrq_u8(vcleq_u8(vsubq_u8(v3, v_0), v_9), vceqq_u8(v3, v_us));

        uint8x16_t id0 = vorrq_u8(vorrq_u8(lo0, up0), du0);
        uint8x16_t id1 = vorrq_u8(vorrq_u8(lo1, up1), du1);
        uint8x16_t id2 = vorrq_u8(vorrq_u8(lo2, up2), du2);
        uint8x16_t id3 = vorrq_u8(vorrq_u8(lo3, up3), du3);

        uint8x16_t bs0 = vceqq_u8(v0, v_bs);
        uint8x16_t bs1 = vceqq_u8(v1, v_bs);
        uint8x16_t bs2 = vceqq_u8(v2, v_bs);
        uint8x16_t bs3 = vceqq_u8(v3, v_bs);

        uint8x16_t nl0 = vceqq_u8(v0, v_nl);
        uint8x16_t nl1 = vceqq_u8(v1, v_nl);
        uint8x16_t nl2 = vceqq_u8(v2, v_nl);
        uint8x16_t nl3 = vceqq_u8(v3, v_nl);

        uint64_t im = ct_neon_movemask_64x4(id0, id1, id2, id3);
        uint64_t bm = 0;
        if (AG_UNLIKELY(vmaxvq_u8(vorrq_u8(vorrq_u8(bs0, bs1), vorrq_u8(bs2, bs3))) != 0)) {
            bm = ct_neon_movemask_64x4(bs0, bs1, bs2, bs3);
        }
        uint64_t nm = 0;
        if (vmaxvq_u8(vorrq_u8(vorrq_u8(nl0, nl1), vorrq_u8(nl2, nl3))) != 0) {
            nm = ct_neon_movemask_64x4(nl0, nl1, nl2, nl3);
        }
        *out_ident = im;
        *out_bs = bm;
        *out_nl = nm;
        if (AG_UNLIKELY(im == 0)) {
            *out_lower = 0;
            *out_upper = 0;
            return 64;
        }
        *out_lower = ct_neon_movemask_64x4(lo0, lo1, lo2, lo3);
        if (vmaxvq_u8(vorrq_u8(vorrq_u8(up0, up1), vorrq_u8(up2, up3))) != 0) {
            *out_upper = ct_neon_movemask_64x4(up0, up1, up2, up3);
        } else {
            *out_upper = 0;
        }
        return 64;
    }

    if (avail_len >= 16) {
        uint8x16_t v = vld1q_u8(p);
        uint8x16_t lo = vcleq_u8(vsubq_u8(v, v_a), v_25);
        uint8x16_t up = vcleq_u8(vsubq_u8(v, v_A), v_25);
        uint8x16_t du = vorrq_u8(vcleq_u8(vsubq_u8(v, v_0), v_9), vceqq_u8(v, v_us));
        uint8x16_t id = vorrq_u8(vorrq_u8(lo, up), du);
        uint8x16_t bs = vceqq_u8(v, v_bs);
        uint8x16_t nl = vceqq_u8(v, v_nl);

        uint64_t im = (uint64_t)ct_neon_movemask_16(id);
        *out_ident = im;
        *out_bs = AG_UNLIKELY(vmaxvq_u8(bs) != 0) ? (uint64_t)ct_neon_movemask_16(bs) : 0;
        *out_nl = vmaxvq_u8(nl) != 0 ? (uint64_t)ct_neon_movemask_16(nl) : 0;
        if (im == 0) {
            *out_lower = 0;
            *out_upper = 0;
            return 16;
        }
        *out_lower = (uint64_t)ct_neon_movemask_16(lo);
        *out_upper = vmaxvq_u8(up) != 0 ? (uint64_t)ct_neon_movemask_16(up) : 0;
        return 16;
    }

    return 0;
}

#elif defined(CT_USE_X86)

#if CT_X86_STATIC_AVX512 || CT_X86_DISPATCH
static inline CT_TARGET_AVX512_INLINE size_t
ct_classify_avx512(const char *ptr, size_t avail_len,
                   uint64_t *out_ident, uint64_t *out_lower,
                   uint64_t *out_upper, uint64_t *out_bs,
                   uint64_t *out_nl) {
    if (AG_LIKELY(avail_len >= 64)) {
        __m512i v = _mm512_loadu_si512((const void *)ptr);
        __m512i v_25 = _mm512_set1_epi8(25);
        __mmask64 m_lo = _mm512_cmple_epu8_mask(_mm512_sub_epi8(v, _mm512_set1_epi8('a')), v_25);
        __mmask64 m_up = _mm512_cmple_epu8_mask(_mm512_sub_epi8(v, _mm512_set1_epi8('A')), v_25);
        __mmask64 m_dg = _mm512_cmple_epu8_mask(_mm512_sub_epi8(v, _mm512_set1_epi8('0')),
                                                _mm512_set1_epi8(9));
        __mmask64 m_us = _mm512_cmpeq_epi8_mask(v, _mm512_set1_epi8('_'));
        __mmask64 m_bs = _mm512_cmpeq_epi8_mask(v, _mm512_set1_epi8('\\'));
        __mmask64 m_nl = _mm512_cmpeq_epi8_mask(v, _mm512_set1_epi8('\n'));
        *out_lower = (uint64_t)m_lo;
        *out_upper = (uint64_t)m_up;
        *out_ident = (uint64_t)(m_lo | m_up | m_dg | m_us);
        *out_bs = (uint64_t)m_bs;
        *out_nl = (uint64_t)m_nl;
        return 64;
    }
    if (avail_len >= 32) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(const void *)ptr);
        __m256i v_lim26 = _mm256_set1_epi8((char)(-128 + 26));
        __m256i lo = _mm256_cmpgt_epi8(v_lim26, _mm256_sub_epi8(v, _mm256_set1_epi8((char)('a' + 128))));
        __m256i up = _mm256_cmpgt_epi8(v_lim26, _mm256_sub_epi8(v, _mm256_set1_epi8((char)('A' + 128))));
        __m256i dg = _mm256_cmpgt_epi8(_mm256_set1_epi8((char)(-128 + 10)),
                                       _mm256_sub_epi8(v, _mm256_set1_epi8((char)('0' + 128))));
        __m256i us = _mm256_cmpeq_epi8(v, _mm256_set1_epi8('_'));
        __m256i bs = _mm256_cmpeq_epi8(v, _mm256_set1_epi8('\\'));
        __m256i nl = _mm256_cmpeq_epi8(v, _mm256_set1_epi8('\n'));
        __m256i id = _mm256_or_si256(_mm256_or_si256(lo, up), _mm256_or_si256(dg, us));
        *out_ident = (uint64_t)(uint32_t)_mm256_movemask_epi8(id);
        *out_lower = (uint64_t)(uint32_t)_mm256_movemask_epi8(lo);
        *out_upper = (uint64_t)(uint32_t)_mm256_movemask_epi8(up);
        *out_bs = (uint64_t)(uint32_t)_mm256_movemask_epi8(bs);
        *out_nl = (uint64_t)(uint32_t)_mm256_movemask_epi8(nl);
        return 32;
    }
    if (avail_len >= 16) {
        __m128i v = _mm_loadu_si128((const __m128i *)(const void *)ptr);
        __m128i v_lim26 = _mm_set1_epi8((char)(-128 + 26));
        __m128i lo = _mm_cmpgt_epi8(v_lim26, _mm_sub_epi8(v, _mm_set1_epi8((char)('a' + 128))));
        __m128i up = _mm_cmpgt_epi8(v_lim26, _mm_sub_epi8(v, _mm_set1_epi8((char)('A' + 128))));
        __m128i dg = _mm_cmpgt_epi8(_mm_set1_epi8((char)(-128 + 10)),
                                    _mm_sub_epi8(v, _mm_set1_epi8((char)('0' + 128))));
        __m128i us = _mm_cmpeq_epi8(v, _mm_set1_epi8('_'));
        __m128i bs = _mm_cmpeq_epi8(v, _mm_set1_epi8('\\'));
        __m128i nl = _mm_cmpeq_epi8(v, _mm_set1_epi8('\n'));
        __m128i id = _mm_or_si128(_mm_or_si128(lo, up), _mm_or_si128(dg, us));
        *out_ident = (uint64_t)(uint32_t)_mm_movemask_epi8(id);
        *out_lower = (uint64_t)(uint32_t)_mm_movemask_epi8(lo);
        *out_upper = (uint64_t)(uint32_t)_mm_movemask_epi8(up);
        *out_bs = (uint64_t)(uint32_t)_mm_movemask_epi8(bs);
        *out_nl = (uint64_t)(uint32_t)_mm_movemask_epi8(nl);
        return 16;
    }
    return 0;
}
#endif

#if CT_X86_STATIC_AVX2 || CT_X86_DISPATCH
static inline CT_TARGET_AVX2_INLINE size_t
ct_classify_avx2(const char *ptr, size_t avail_len,
                 uint64_t *out_ident, uint64_t *out_lower,
                 uint64_t *out_upper, uint64_t *out_bs,
                 uint64_t *out_nl) {
    if (AG_LIKELY(avail_len >= 64)) {
        __m256i v_lim26 = _mm256_set1_epi8((char)(-128 + 26));
        __m256i v_lim10 = _mm256_set1_epi8((char)(-128 + 10));
        __m256i v_a = _mm256_set1_epi8((char)('a' + 128));
        __m256i v_A = _mm256_set1_epi8((char)('A' + 128));
        __m256i v_0 = _mm256_set1_epi8((char)('0' + 128));
        __m256i v_us = _mm256_set1_epi8('_');
        __m256i v_bs = _mm256_set1_epi8('\\');
        __m256i v_nl = _mm256_set1_epi8('\n');

        __m256i v0 = _mm256_loadu_si256((const __m256i *)(const void *)ptr);
        __m256i v1 = _mm256_loadu_si256((const __m256i *)(const void *)(ptr + 32));

        __m256i lo0 = _mm256_cmpgt_epi8(v_lim26, _mm256_sub_epi8(v0, v_a));
        __m256i lo1 = _mm256_cmpgt_epi8(v_lim26, _mm256_sub_epi8(v1, v_a));
        __m256i up0 = _mm256_cmpgt_epi8(v_lim26, _mm256_sub_epi8(v0, v_A));
        __m256i up1 = _mm256_cmpgt_epi8(v_lim26, _mm256_sub_epi8(v1, v_A));
        __m256i du0 = _mm256_or_si256(_mm256_cmpgt_epi8(v_lim10, _mm256_sub_epi8(v0, v_0)),
                                      _mm256_cmpeq_epi8(v0, v_us));
        __m256i du1 = _mm256_or_si256(_mm256_cmpgt_epi8(v_lim10, _mm256_sub_epi8(v1, v_0)),
                                      _mm256_cmpeq_epi8(v1, v_us));
        __m256i id0 = _mm256_or_si256(_mm256_or_si256(lo0, up0), du0);
        __m256i id1 = _mm256_or_si256(_mm256_or_si256(lo1, up1), du1);
        __m256i bs0 = _mm256_cmpeq_epi8(v0, v_bs);
        __m256i bs1 = _mm256_cmpeq_epi8(v1, v_bs);
        __m256i nl0 = _mm256_cmpeq_epi8(v0, v_nl);
        __m256i nl1 = _mm256_cmpeq_epi8(v1, v_nl);

        uint64_t im = (uint64_t)(uint32_t)_mm256_movemask_epi8(id0) |
                      ((uint64_t)(uint32_t)_mm256_movemask_epi8(id1) << 32);
        *out_ident = im;
        *out_bs = (uint64_t)(uint32_t)_mm256_movemask_epi8(bs0) |
                  ((uint64_t)(uint32_t)_mm256_movemask_epi8(bs1) << 32);
        *out_nl = (uint64_t)(uint32_t)_mm256_movemask_epi8(nl0) |
                  ((uint64_t)(uint32_t)_mm256_movemask_epi8(nl1) << 32);
        if (AG_UNLIKELY(im == 0)) {
            *out_lower = 0;
            *out_upper = 0;
            return 64;
        }
        *out_lower = (uint64_t)(uint32_t)_mm256_movemask_epi8(lo0) |
                     ((uint64_t)(uint32_t)_mm256_movemask_epi8(lo1) << 32);
        *out_upper = (uint64_t)(uint32_t)_mm256_movemask_epi8(up0) |
                     ((uint64_t)(uint32_t)_mm256_movemask_epi8(up1) << 32);
        return 64;
    }
    if (avail_len >= 32) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(const void *)ptr);
        __m256i v_lim26 = _mm256_set1_epi8((char)(-128 + 26));
        __m256i lo = _mm256_cmpgt_epi8(v_lim26, _mm256_sub_epi8(v, _mm256_set1_epi8((char)('a' + 128))));
        __m256i up = _mm256_cmpgt_epi8(v_lim26, _mm256_sub_epi8(v, _mm256_set1_epi8((char)('A' + 128))));
        __m256i dg = _mm256_cmpgt_epi8(_mm256_set1_epi8((char)(-128 + 10)),
                                       _mm256_sub_epi8(v, _mm256_set1_epi8((char)('0' + 128))));
        __m256i us = _mm256_cmpeq_epi8(v, _mm256_set1_epi8('_'));
        __m256i bs = _mm256_cmpeq_epi8(v, _mm256_set1_epi8('\\'));
        __m256i nl = _mm256_cmpeq_epi8(v, _mm256_set1_epi8('\n'));
        __m256i id = _mm256_or_si256(_mm256_or_si256(lo, up), _mm256_or_si256(dg, us));
        *out_ident = (uint64_t)(uint32_t)_mm256_movemask_epi8(id);
        *out_lower = (uint64_t)(uint32_t)_mm256_movemask_epi8(lo);
        *out_upper = (uint64_t)(uint32_t)_mm256_movemask_epi8(up);
        *out_bs = (uint64_t)(uint32_t)_mm256_movemask_epi8(bs);
        *out_nl = (uint64_t)(uint32_t)_mm256_movemask_epi8(nl);
        return 32;
    }
    if (avail_len >= 16) {
        __m128i v = _mm_loadu_si128((const __m128i *)(const void *)ptr);
        __m128i v_lim26 = _mm_set1_epi8((char)(-128 + 26));
        __m128i lo = _mm_cmpgt_epi8(v_lim26, _mm_sub_epi8(v, _mm_set1_epi8((char)('a' + 128))));
        __m128i up = _mm_cmpgt_epi8(v_lim26, _mm_sub_epi8(v, _mm_set1_epi8((char)('A' + 128))));
        __m128i dg = _mm_cmpgt_epi8(_mm_set1_epi8((char)(-128 + 10)),
                                    _mm_sub_epi8(v, _mm_set1_epi8((char)('0' + 128))));
        __m128i us = _mm_cmpeq_epi8(v, _mm_set1_epi8('_'));
        __m128i bs = _mm_cmpeq_epi8(v, _mm_set1_epi8('\\'));
        __m128i nl = _mm_cmpeq_epi8(v, _mm_set1_epi8('\n'));
        __m128i id = _mm_or_si128(_mm_or_si128(lo, up), _mm_or_si128(dg, us));
        *out_ident = (uint64_t)(uint32_t)_mm_movemask_epi8(id);
        *out_lower = (uint64_t)(uint32_t)_mm_movemask_epi8(lo);
        *out_upper = (uint64_t)(uint32_t)_mm_movemask_epi8(up);
        *out_bs = (uint64_t)(uint32_t)_mm_movemask_epi8(bs);
        *out_nl = (uint64_t)(uint32_t)_mm_movemask_epi8(nl);
        return 16;
    }
    return 0;
}
#endif

#if CT_X86_DISPATCH
static inline size_t
ct_classify_sse2(const char *ptr, size_t avail_len,
                 uint64_t *out_ident, uint64_t *out_lower,
                 uint64_t *out_upper, uint64_t *out_bs,
                 uint64_t *out_nl) {
    __m128i v_lim26 = _mm_set1_epi8((char)(-128 + 26));
    __m128i v_lim10 = _mm_set1_epi8((char)(-128 + 10));
    __m128i v_a = _mm_set1_epi8((char)('a' + 128));
    __m128i v_A = _mm_set1_epi8((char)('A' + 128));
    __m128i v_0 = _mm_set1_epi8((char)('0' + 128));
    __m128i v_us = _mm_set1_epi8('_');
    __m128i v_bs = _mm_set1_epi8('\\');
    __m128i v_nl = _mm_set1_epi8('\n');

    if (AG_LIKELY(avail_len >= 64)) {
        uint64_t im = 0, lm = 0, um = 0, bm = 0, nm = 0;
        for (unsigned k = 0; k < 4; ++k) {
            __m128i v = _mm_loadu_si128((const __m128i *)(const void *)(ptr + k * 16));
            __m128i lo = _mm_cmpgt_epi8(v_lim26, _mm_sub_epi8(v, v_a));
            __m128i up = _mm_cmpgt_epi8(v_lim26, _mm_sub_epi8(v, v_A));
            __m128i du = _mm_or_si128(_mm_cmpgt_epi8(v_lim10, _mm_sub_epi8(v, v_0)),
                                      _mm_cmpeq_epi8(v, v_us));
            __m128i id = _mm_or_si128(_mm_or_si128(lo, up), du);
            __m128i bs = _mm_cmpeq_epi8(v, v_bs);
            __m128i nl = _mm_cmpeq_epi8(v, v_nl);
            unsigned sh = k * 16;
            im |= (uint64_t)(uint32_t)_mm_movemask_epi8(id) << sh;
            lm |= (uint64_t)(uint32_t)_mm_movemask_epi8(lo) << sh;
            um |= (uint64_t)(uint32_t)_mm_movemask_epi8(up) << sh;
            bm |= (uint64_t)(uint32_t)_mm_movemask_epi8(bs) << sh;
            nm |= (uint64_t)(uint32_t)_mm_movemask_epi8(nl) << sh;
        }
        *out_ident = im;
        *out_lower = lm;
        *out_upper = um;
        *out_bs = bm;
        *out_nl = nm;
        return 64;
    }
    if (avail_len >= 16) {
        __m128i v = _mm_loadu_si128((const __m128i *)(const void *)ptr);
        __m128i lo = _mm_cmpgt_epi8(v_lim26, _mm_sub_epi8(v, v_a));
        __m128i up = _mm_cmpgt_epi8(v_lim26, _mm_sub_epi8(v, v_A));
        __m128i du = _mm_or_si128(_mm_cmpgt_epi8(v_lim10, _mm_sub_epi8(v, v_0)),
                                  _mm_cmpeq_epi8(v, v_us));
        __m128i id = _mm_or_si128(_mm_or_si128(lo, up), du);
        __m128i bs = _mm_cmpeq_epi8(v, v_bs);
        __m128i nl = _mm_cmpeq_epi8(v, v_nl);
        *out_ident = (uint64_t)(uint32_t)_mm_movemask_epi8(id);
        *out_lower = (uint64_t)(uint32_t)_mm_movemask_epi8(lo);
        *out_upper = (uint64_t)(uint32_t)_mm_movemask_epi8(up);
        *out_bs = (uint64_t)(uint32_t)_mm_movemask_epi8(bs);
        *out_nl = (uint64_t)(uint32_t)_mm_movemask_epi8(nl);
        return 16;
    }
    return 0;
}
#endif
#endif

// Detect email address starting at `p` (local@domain.tld).
// Only called when identifier at `p` is immediately followed by '@', '.', '+', or '-'.
static size_t detect_email_len(const char *buf, size_t p, size_t id_end, size_t end) {
    size_t q = id_end;
    while (q < end) {
        unsigned char c = (unsigned char)buf[q];
        if (k_ch_cls[c] != 0 || c == '.' || c == '+' || c == '-' || c == '%') {
            q++;
        } else {
            break;
        }
    }
    if (q >= end || buf[q] != '@' || q == p) {
        return 0;
    }
    q++; // skip '@'
    size_t dom_start = q;
    size_t dots = 0;
    size_t label_len = 0;
    size_t last_label_alpha = 0;
    while (q < end) {
        unsigned char c = (unsigned char)buf[q];
        if (is_alpha(c)) {
            label_len++;
            last_label_alpha++;
            q++;
        } else if (is_digit(c) || c == '-') {
            label_len++;
            last_label_alpha = 0;
            q++;
        } else if (c == '.') {
            if (label_len == 0) return 0;
            dots++;
            label_len = 0;
            last_label_alpha = 0;
            q++;
        } else {
            break;
        }
    }
    if (dots >= 1 && label_len >= 2 && last_label_alpha >= 2 && q > dom_start) {
        return q - p;
    }
    return 0;
}

static bool is_uuid_at(const char *buf, size_t p, size_t end) {
    if (p + 36 > end) return false;
    if (buf[p + 8] != '-' || buf[p + 13] != '-' || buf[p + 18] != '-' || buf[p + 23] != '-') {
        return false;
    }
    if (p + 36 < end && is_ident((unsigned char)buf[p + 36])) {
        return false;
    }
    for (size_t i = 0; i < 36; ++i) {
        if (i == 8 || i == 13 || i == 18 || i == 23) continue;
        if (!is_hex((unsigned char)buf[p + i])) return false;
    }
    return true;
}

static size_t detect_url_len(const char *buf, size_t p, size_t end) {
    if (!is_alpha((unsigned char)buf[p])) return 0;
    // Check "mailto:" explicitly
    if (p + 7 < end && (buf[p] == 'm' || buf[p] == 'M') &&
        (buf[p + 6] == ':') &&
        ((buf[p + 1] | 0x20) == 'a') && ((buf[p + 2] | 0x20) == 'i') &&
        ((buf[p + 3] | 0x20) == 'l') && ((buf[p + 4] | 0x20) == 't') &&
        ((buf[p + 5] | 0x20) == 'o')) {
        size_t q = p + 7;
        while (q < end && !is_url_stop((unsigned char)buf[q])) q++;
        return q - p;
    }
    // Check scheme "://" (scheme length 2..15)
    size_t q = p + 1;
    size_t max_scheme = p + 16 < end ? p + 16 : end;
    while (q < max_scheme) {
        unsigned char c = (unsigned char)buf[q];
        if (c == ':') {
            if (q - p >= 2 && q + 2 < end && buf[q + 1] == '/' && buf[q + 2] == '/') {
                size_t u = q + 3;
                while (u < end && !is_url_stop((unsigned char)buf[u])) u++;
                return u - p;
            }
            return 0;
        }
        if (!(is_alpha(c) || is_digit(c) || c == '+' || c == '-' || c == '.')) {
            return 0;
        }
        q++;
    }
    return 0;
}

// Returns length to skip if token at p is a base64 blob or long hex hash, else 0.
static size_t detect_opaque_or_hash_len(const char *buf, size_t p, size_t end) {
    // Pure hex hash (length >= 16, contains >= 1 digit, no trailing identifier letter)
    if (is_hex((unsigned char)buf[p])) {
        size_t q = p;
        size_t digits = 0;
        while (q < end && is_hex((unsigned char)buf[q])) {
            if (is_digit((unsigned char)buf[q])) digits++;
            q++;
        }
        if (q - p >= 16 && digits >= 1 && (q == end || !is_ident((unsigned char)buf[q]))) {
            return q - p;
        }
    }

    // Base64 / JWT / opaque API token
    size_t q = p;
    size_t digits = 0, uppers = 0, lowers = 0, pluses = 0, slashes = 0, eqs = 0;
    while (q < end && is_b64_char((unsigned char)buf[q])) {
        unsigned char c = (unsigned char)buf[q];
        if (is_digit(c)) digits++;
        else if (is_upper(c)) uppers++;
        else if (is_lower(c)) lowers++;
        else if (c == '+') pluses++;
        else if (c == '/') slashes++;
        else if (c == '=') eqs++;
        q++;
    }
    size_t run = q - p;
    if (run >= 20) {
        // Explicit base64 padding '=' at end (and no path-only slashes without digits/pluses)
        if (eqs > 0 && buf[q - 1] == '=' && (digits > 0 || pluses > 0 || (uppers >= 2 && lowers >= 2))) {
            return run;
        }
        // Contains '+' with mixed alphanumerics (never a normal identifier or path)
        if (pluses > 0 && uppers >= 2 && lowers >= 2) {
            return run;
        }
        // Long high-entropy token without '/' (e.g. JWT segment, base64url, API key)
        if (slashes == 0 && run >= 24 && digits >= 2 && uppers >= 3 && lowers >= 3) {
            return run;
        }
        // Very long base64 with '/' AND mixed digits + uppers + lowers (e.g. PEM line)
        if (slashes > 0 && run >= 32 && digits >= 3 && uppers >= 4 && lowers >= 4) {
            return run;
        }
    }
    return 0;
}

static bool matches_any_regex(ct_regex_t *const *res, size_t n, ct_regex_scratch_t *scratch,
                              const char *tok, size_t len) {
    for (size_t i = 0; i < n; ++i) {
        if (ct_regex_matches_token(res[i], scratch, tok, len)) {
            return true;
        }
    }
    return false;
}

static bool build_fixed_and_diff(const char *path, size_t path_len,
                                 const char *buf, size_t len,
                                 const ct_finding_t *findings, size_t count,
                                 ag_buf_t *out_fixed, ag_buf_t *out_diff) {
    if (count == 0) {
        return true;
    }

    if (out_fixed != nullptr) {
        out_fixed->len = 0;
        if (!ag_buf_reserve(out_fixed, len + count * 4)) {
            return false;
        }
        size_t prev = 0;
        for (size_t i = 0; i < count; ++i) {
            const ct_finding_t *f = &findings[i];
            if (f->file_offset < prev || f->file_offset + f->typo_len > len) {
                continue;
            }
            if (!ag_buf_append(out_fixed, buf + prev, f->file_offset - prev)) return false;
            if (!ag_buf_append(out_fixed, f->correction, f->corr_len)) return false;
            prev = f->file_offset + f->typo_len;
        }
        if (prev < len && !ag_buf_append(out_fixed, buf + prev, len - prev)) {
            return false;
        }
    }

    if (out_diff != nullptr) {
        if (!ag_buf_append_str(out_diff, "--- ") ||
            !ag_buf_append(out_diff, path, path_len) ||
            !ag_buf_append_str(out_diff, "\toriginal\n+++ ") ||
            !ag_buf_append(out_diff, path, path_len) ||
            !ag_buf_append_str(out_diff, "\tfixed\n")) {
            return false;
        }
        size_t i = 0;
        while (i < count) {
            uint32_t ln = findings[i].line_num;
            size_t line_start = findings[i].file_offset - findings[i].byte_offset;
            const char *nl = (const char *)memchr(buf + line_start, '\n', len - line_start);
            size_t line_end = nl != nullptr ? (size_t)(nl - buf) : len;
            size_t vis_end = line_end;
            if (vis_end > line_start && buf[vis_end - 1] == '\r') {
                vis_end--;
            }

            // Group all findings on this same line
            size_t j = i + 1;
            while (j < count && findings[j].line_num == ln) {
                j++;
            }

            if (!ag_buf_append_str(out_diff, "@@ -") ||
                !ag_buf_append_u64(out_diff, ln) ||
                !ag_buf_append_str(out_diff, " +") ||
                !ag_buf_append_u64(out_diff, ln) ||
                !ag_buf_append_str(out_diff, " @@\n-") ||
                !ag_buf_append(out_diff, buf + line_start, vis_end - line_start) ||
                !ag_buf_append_str(out_diff, "\n+")) {
                return false;
            }
            size_t prev = line_start;
            for (size_t k = i; k < j; ++k) {
                const ct_finding_t *f = &findings[k];
                if (f->file_offset < prev || f->file_offset + f->typo_len > vis_end) {
                    continue;
                }
                if (!ag_buf_append(out_diff, buf + prev, f->file_offset - prev)) return false;
                if (!ag_buf_append(out_diff, f->correction, f->corr_len)) return false;
                prev = f->file_offset + f->typo_len;
            }
            if (prev < vis_end && !ag_buf_append(out_diff, buf + prev, vis_end - prev)) {
                return false;
            }
            if (!ag_buf_append_ch(out_diff, '\n')) {
                return false;
            }
            i = j;
        }
    }

    return true;
}

typedef struct {
    const ct_config_t *cfg;
    ct_regex_scratch_t *re_scratch;
    const char *path;
    size_t path_len;
    const char *buf;
    size_t len;
    const ct_span_t *spans;
    size_t spans_len;
    size_t span_cursor;
    ct_results_t *res;
    bool oom;
} ct_scan_ctx_t;

static size_t ct_skip_escape(const char *buf, size_t p, size_t line_end) {
    if (p + 1 < line_end) {
        unsigned char nxt = (unsigned char)buf[p + 1];
        if (nxt == 'x' && p + 3 < line_end &&
            is_hex((unsigned char)buf[p + 2]) && is_hex((unsigned char)buf[p + 3])) {
            return p + 4;
        }
        if (nxt == 'u' && p + 5 < line_end &&
            is_hex((unsigned char)buf[p + 2]) && is_hex((unsigned char)buf[p + 3]) &&
            is_hex((unsigned char)buf[p + 4]) && is_hex((unsigned char)buf[p + 5])) {
            return p + 6;
        }
        if (nxt == 'U' && p + 9 < line_end) {
            bool all_h = true;
            for (size_t k = 2; k < 10; ++k) {
                if (!is_hex((unsigned char)buf[p + k])) {
                    all_h = false;
                    break;
                }
            }
            if (all_h) {
                return p + 10;
            }
        }
        if (nxt == 'n' || nxt == 'r' || nxt == 't' || nxt == 'b' || nxt == 'f' ||
            nxt == 'a' || nxt == 'v' || nxt == '0' || nxt == '\\' || nxt == '"' ||
            nxt == '\'') {
            return p + 2;
        }
    }
    return p + 1;
}

AG_COLD static bool ct_record_word_hit(ct_scan_ctx_t *sc, uint32_t line_num, size_t line_start,
                                       size_t w_start, size_t w_len, const ct_dict_slot_t *slot) {
    if (AG_UNLIKELY(sc->cfg->ignore_word_re_len > 0 &&
                    matches_any_regex(sc->cfg->ignore_word_re, sc->cfg->ignore_word_re_len,
                                      sc->re_scratch, sc->buf + w_start, w_len))) {
        return true;
    }
    char corr_buf[256];
    size_t clen = ct_apply_case(sc->buf + w_start, w_len,
                                slot->val, slot->val_len,
                                (slot->flags & CT_SLOT_EXACT_VAL) != 0,
                                corr_buf, sizeof(corr_buf));
    uint32_t boff = (uint32_t)(w_start - line_start);
    if (!results_push(sc->res, sc->path, sc->path_len, line_num, boff + 1, boff,
                      w_start, sc->buf + w_start, (uint16_t)w_len,
                      corr_buf, (uint16_t)clen)) {
        sc->oom = true;
        return false;
    }
    return true;
}

static size_t ct_process_ident_full(ct_scan_ctx_t *sc, uint32_t line_num, size_t line_start,
                                    size_t line_end, size_t id_start, size_t id_end,
                                    uint8_t cls_mask) {
    const char *buf = sc->buf;
    const ct_config_t *cfg = sc->cfg;
    size_t id_len = id_end - id_start;
    unsigned char ch = (unsigned char)buf[id_start];
    unsigned char after = (id_end < line_end) ? (unsigned char)buf[id_end] : 0;

    // Hex literal 0x... (only when starting with '0')
    if (AG_UNLIKELY(ch == '0' && id_len >= 3 &&
                    (buf[id_start + 1] == 'x' || buf[id_start + 1] == 'X') &&
                    is_hex((unsigned char)buf[id_start + 2]))) {
        bool all_hex_tail = true;
        for (size_t k = id_start + 3; k < id_end; ++k) {
            unsigned char hc = (unsigned char)buf[k];
            if (!is_hex(hc) && hc != '_') {
                all_hex_tail = false;
                break;
            }
        }
        if (all_hex_tail) {
            return id_end;
        }
    }

    // Trigger URL/email/UUID checks ONLY when boundary character matches
    if (AG_UNLIKELY(after == ':' || after == '@' || after == '+' || after == '-' || after == '.')) {
        if (after == ':' || after == '+' || after == '-' || after == '.') {
            size_t url_len = detect_url_len(buf, id_start, line_end);
            if (url_len > 0) {
                return id_start + url_len;
            }
        }
        if (after == '@' || after == '.' || after == '+' || after == '-') {
            size_t mail_len = detect_email_len(buf, id_start, id_end, line_end);
            if (mail_len > 0) {
                return id_start + mail_len;
            }
        }
        if (id_len == 8 && after == '-' && is_hex(ch) && is_uuid_at(buf, id_start, line_end)) {
            return id_start + 36;
        }
    }

    // Trigger Base64 / long hex hash / JWT check ONLY when length >= 16 or followed by '+'/'/'
    if (AG_UNLIKELY(id_len >= 16 || after == '+' || after == '/')) {
        size_t opaque_len = detect_opaque_or_hash_len(buf, id_start, line_end);
        if (opaque_len > 0) {
            return id_start + opaque_len;
        }
    }

    if (AG_UNLIKELY(sc->spans_len > 0 &&
                    span_overlaps(sc->spans, sc->spans_len, &sc->span_cursor, id_start, id_end))) {
        return id_end;
    }

    if (AG_UNLIKELY(cfg->ignore_ident_re_len > 0 &&
                    matches_any_regex(cfg->ignore_ident_re, cfg->ignore_ident_re_len,
                                      sc->re_scratch, buf + id_start, id_len))) {
        return id_end;
    }

    // Check [default.extend-identifiers] before splitting
    if (AG_UNLIKELY(cfg->dict.has_ident_rules && id_len < 256)) {
        char idlow[256];
        uint64_t ih = ct_lower_and_hash(buf + id_start, id_len, idlow);
        const ct_dict_slot_t *islot = ct_htab_find_fast(&cfg->dict.identifiers, idlow, id_len, ih);
        if (islot != nullptr) {
            if (islot->val == nullptr) {
                return id_end;
            }
            char corr_buf[256];
            size_t clen = ct_apply_case(buf + id_start, id_len,
                                        islot->val, islot->val_len,
                                        (islot->flags & CT_SLOT_EXACT_VAL) != 0,
                                        corr_buf, sizeof(corr_buf));
            uint32_t boff = (uint32_t)(id_start - line_start);
            if (!results_push(sc->res, sc->path, sc->path_len, line_num, boff + 1, boff, id_start,
                              buf + id_start, (uint16_t)id_len, corr_buf, (uint16_t)clen)) {
                sc->oom = true;
            }
            return id_end;
        }
    }

    // Pure digits/underscores (zero letters) -> skip immediately
    if ((cls_mask & (CH_LOWER | CH_UPPER)) == 0) {
        return id_end;
    }

    // Pure lowercase single word [a-z]+
    if (cls_mask == CH_LOWER) {
        if (id_len >= 3 && id_len <= CT_MAX_WORD_LEN) {
            uint64_t wh = ct_hash_lower(buf + id_start, id_len);
            const ct_dict_slot_t *slot = ct_htab_find_fast(&cfg->dict.words, buf + id_start,
                                                           id_len, wh);
            if (AG_UNLIKELY(slot != nullptr && slot->val != nullptr)) {
                (void)ct_record_word_hit(sc, line_num, line_start, id_start, id_len, slot);
            }
        }
        return id_end;
    }

    // snake_case / lower+digits (no uppercase)
    if ((cls_mask & CH_UPPER) == 0) {
        size_t w = id_start;
        while (w < id_end) {
            while (w < id_end && !is_lower((unsigned char)buf[w])) {
                w++;
            }
            if (w >= id_end) break;
            size_t w_start = w;
            while (w < id_end && is_lower((unsigned char)buf[w])) {
                w++;
            }
            size_t w_len = w - w_start;
            if (w_len < 3 || w_len > CT_MAX_WORD_LEN) {
                continue;
            }
            uint64_t wh = ct_hash_lower(buf + w_start, w_len);
            const ct_dict_slot_t *slot = ct_htab_find_fast(&cfg->dict.words, buf + w_start,
                                                           w_len, wh);
            if (AG_UNLIKELY(slot != nullptr && slot->val != nullptr)) {
                if (!ct_record_word_hit(sc, line_num, line_start, w_start, w_len, slot)) {
                    return id_end;
                }
            }
        }
        return id_end;
    }

    // Mixed-case / camelCase / PascalCase / SCREAMING_SNAKE / acronym splitter
    char wlow[CT_MAX_WORD_LEN + 1];
    size_t w = id_start;
    while (w < id_end) {
        while (w < id_end && !is_alpha((unsigned char)buf[w])) {
            w++;
        }
        if (w >= id_end) break;

        size_t w_start = w++;
        while (w < id_end && is_alpha((unsigned char)buf[w])) {
            unsigned char prev_c = (unsigned char)buf[w - 1];
            unsigned char cur_c = (unsigned char)buf[w];
            if (is_lower(prev_c) && is_upper(cur_c)) {
                break;
            }
            if (is_upper(prev_c) && is_upper(cur_c) &&
                w + 1 < id_end && is_lower((unsigned char)buf[w + 1])) {
                // Do not split a single trailing lowercase 's'/'d' suffix off an all-caps
                // acronym (e.g. DELETEs, UUIDs, HTTPs, DELETEd) when it ends the word.
                unsigned char next_c = (unsigned char)buf[w + 1];
                if ((next_c == 's' || next_c == 'd') &&
                    (w + 2 == id_end || !is_alpha((unsigned char)buf[w + 2]))) {
                    w++;
                    continue;
                }
                break;
            }
            w++;
        }
        size_t w_len = w - w_start;
        if (w_len < 3 || w_len > CT_MAX_WORD_LEN) {
            continue;
        }
        uint64_t wh = ct_lower_and_hash(buf + w_start, w_len, wlow);
        const ct_dict_slot_t *slot = ct_htab_find_fast(&cfg->dict.words, wlow, w_len, wh);
        if (AG_UNLIKELY(slot != nullptr && slot->val != nullptr)) {
            if (!ct_record_word_hit(sc, line_num, line_start, w_start, w_len, slot)) {
                return id_end;
            }
        }
    }
    return id_end;
}

static bool ct_scan_tail_scalar(ct_scan_ctx_t *sc, size_t p, uint32_t *line_num_io,
                                size_t *line_start_io, size_t *line_findings_io) {
    const char *buf = sc->buf;
    const size_t len = sc->len;
    uint32_t line_num = *line_num_io;
    size_t line_start = *line_start_io;
    size_t line_findings = *line_findings_io;

    while (p < len) {
        unsigned char ch = (unsigned char)buf[p];
        if (ch == '\n') {
            size_t le = (p > line_start && buf[p - 1] == '\r') ? p - 1 : p;
            size_t llen = le - line_start;
            if (AG_UNLIKELY(llen > CT_MAX_LINE_LEN || llen < 3)) {
                sc->res->len = line_findings;
            }
            p++;
            line_start = p;
            line_num++;
            line_findings = sc->res->len;
            continue;
        }
        if (ch == '\\') {
            p = ct_skip_escape(buf, p, len);
            continue;
        }
        uint8_t cls_mask = k_ch_cls[ch];
        if (cls_mask == 0) {
            p++;
            continue;
        }
        size_t id_start = p++;
        while (p < len) {
            uint8_t ccls = k_ch_cls[(unsigned char)buf[p]];
            if (ccls == 0) break;
            cls_mask |= ccls;
            p++;
        }
        p = ct_process_ident_full(sc, line_num, line_start, len, id_start, p, cls_mask);
        if (AG_UNLIKELY(sc->oom)) return false;
    }
    *line_num_io = line_num;
    *line_start_io = line_start;
    *line_findings_io = line_findings;
    return true;
}

#define CT_DEFINE_SCAN_LINES(FN_NAME, TARGET_ATTR, CLASSIFY_FN)                                    \
    static TARGET_ATTR bool FN_NAME(ct_scan_ctx_t *sc) {                                           \
        const char *buf = sc->buf;                                                                 \
        const size_t len = sc->len;                                                                \
        const ct_htab_t *words_tab = &sc->cfg->dict.words;                                         \
        const bool has_special_rules = (sc->spans_len > 0 || sc->cfg->ignore_ident_re_len > 0 ||   \
                                        sc->cfg->dict.has_ident_rules);                            \
        uint32_t line_num = 1;                                                                     \
        size_t line_start = 0;                                                                     \
        size_t line_findings = sc->res->len;                                                       \
        size_t p = 0;                                                                              \
        while (p < len) {                                                                          \
            if (AG_UNLIKELY(p > line_start + CT_MAX_LINE_LEN + 1)) {                               \
                sc->res->len = line_findings;                                                      \
                const char *nl = ag_simd_memchr(buf + p, '\n', len - p);                           \
                if (nl == nullptr) {                                                               \
                    return true;                                                                   \
                }                                                                                  \
                p = (size_t)(nl - buf) + 1;                                                        \
                line_start = p;                                                                    \
                line_num++;                                                                        \
                line_findings = sc->res->len;                                                      \
                continue;                                                                          \
            }                                                                                      \
            uint64_t ident_mask = 0, lower_mask = 0, upper_mask = 0, bs_mask = 0, nl_mask = 0;     \
            size_t clen = CLASSIFY_FN(buf + p, len - p, &ident_mask, &lower_mask, &upper_mask,     \
                                      &bs_mask, &nl_mask);                                         \
            if (AG_UNLIKELY(clen == 0)) {                                                          \
                if (!ct_scan_tail_scalar(sc, p, &line_num, &line_start, &line_findings)) {         \
                    return false;                                                                  \
                }                                                                                  \
                break;                                                                             \
            }                                                                                      \
            uint64_t active_all = ident_mask | bs_mask | nl_mask;                                  \
            if (AG_UNLIKELY(active_all == 0)) {                                                    \
                p += clen;                                                                         \
                continue;                                                                          \
            }                                                                                      \
            size_t chunk_base = p;                                                                 \
            size_t chunk_end = p + clen;                                                           \
            unsigned pos = 0;                                                                      \
            for (;;) {                                                                             \
                uint64_t active = active_all >> pos;                                               \
                if (active == 0) {                                                                 \
                    p = chunk_end;                                                                 \
                    break;                                                                         \
                }                                                                                  \
                pos += (unsigned)__builtin_ctzll(active);                                          \
                if (((nl_mask >> pos) & 1ULL) != 0) {                                              \
                    size_t nl_pos = chunk_base + pos;                                              \
                    size_t le = (nl_pos > line_start && buf[nl_pos - 1] == '\r') ? nl_pos - 1      \
                                                                                 : nl_pos;         \
                    size_t llen = le - line_start;                                                 \
                    if (AG_UNLIKELY(llen > CT_MAX_LINE_LEN || llen < 3)) {                         \
                        sc->res->len = line_findings;                                              \
                    }                                                                              \
                    line_start = nl_pos + 1;                                                       \
                    line_num++;                                                                    \
                    line_findings = sc->res->len;                                                  \
                    pos++;                                                                         \
                    if (pos >= clen) {                                                             \
                        p = chunk_end;                                                             \
                        break;                                                                     \
                    }                                                                              \
                    continue;                                                                      \
                }                                                                                  \
                size_t id_start = chunk_base + pos;                                                \
                if (AG_UNLIKELY(((bs_mask >> pos) & 1ULL) != 0)) {                                 \
                    size_t next_p = ct_skip_escape(buf, id_start, len);                            \
                    if (next_p >= chunk_end) {                                                     \
                        p = next_p;                                                                \
                        break;                                                                     \
                    }                                                                              \
                    pos = (unsigned)(next_p - chunk_base);                                         \
                    continue;                                                                      \
                }                                                                                  \
                uint64_t id_sh = ident_mask >> pos;                                                \
                unsigned in_len = (id_sh == ~0ULL) ? (64u - pos)                                   \
                                                   : (unsigned)__builtin_ctzll(~id_sh);            \
                if (AG_UNLIKELY((size_t)pos + in_len == clen && chunk_end < len)) {                \
                    size_t id_end = chunk_end;                                                     \
                    uint64_t tok_bits = ((~0ULL) >> (64u - in_len)) << pos;                        \
                    uint8_t cls_mask = 0;                                                          \
                    if ((tok_bits & lower_mask) != 0) cls_mask |= CH_LOWER;                        \
                    if ((tok_bits & upper_mask) != 0) cls_mask |= CH_UPPER;                        \
                    if ((tok_bits & ~(lower_mask | upper_mask)) != 0) cls_mask |= CH_DIGIT;        \
                    while (id_end < len) {                                                         \
                        uint8_t ccls = k_ch_cls[(unsigned char)buf[id_end]];                       \
                        if (ccls == 0) break;                                                      \
                        cls_mask |= ccls;                                                          \
                        id_end++;                                                                  \
                    }                                                                              \
                    p = ct_process_ident_full(sc, line_num, line_start, len, id_start, id_end,     \
                                              cls_mask);                                           \
                    if (AG_UNLIKELY(sc->oom)) return false;                                        \
                    break;                                                                         \
                }                                                                                  \
                size_t id_len = (size_t)in_len;                                                    \
                size_t id_end = id_start + id_len;                                                 \
                uint64_t tok_bits = ((~0ULL) >> (64u - in_len)) << pos;                            \
                unsigned char after = (id_end < len) ? (unsigned char)buf[id_end] : 0;             \
                bool special_after =                                                               \
                    (after == ':' || after == '@' || after == '+' || after == '.' ||               \
                     after == '/' ||                                                               \
                     (after == '-' && !(id_end + 1 < len && buf[id_end + 1] == '>')) ||            \
                     (after == '=' && id_len >= 16));                                              \
                size_t resume_p = id_end;                                                          \
                if (AG_LIKELY(!has_special_rules && !special_after)) {                             \
                    if (id_len < 3) {                                                              \
                        /* 1-2 char identifier with normal delimiter -> skip immediately */        \
                    } else if (AG_LIKELY((tok_bits & ~lower_mask) == 0)) {                         \
                        if (id_len <= CT_MAX_WORD_LEN) {                                           \
                            uint64_t wh = ct_hash_lower(buf + id_start, id_len);                   \
                            const ct_dict_slot_t *slot =                                           \
                                ct_htab_find_fast(words_tab, buf + id_start, id_len, wh);          \
                            if (AG_UNLIKELY(slot != nullptr && slot->val != nullptr)) {            \
                                if (!ct_record_word_hit(sc, line_num, line_start,                  \
                                                        id_start, id_len, slot)) {                 \
                                    return false;                                                  \
                                }                                                                  \
                            }                                                                      \
                        }                                                                          \
                    } else if ((tok_bits & (lower_mask | upper_mask)) == 0) {                      \
                        /* Pure digits / underscores -> skip immediately */                        \
                    } else if ((tok_bits & upper_mask) == 0) {                                     \
                        bool skipped = false;                                                      \
                        if (AG_UNLIKELY(buf[id_start] == '0' &&                                    \
                                        (buf[id_start + 1] == 'x' || buf[id_start + 1] == 'X') &&  \
                                        is_hex((unsigned char)buf[id_start + 2]))) {               \
                            bool all_hex = true;                                                   \
                            for (size_t k = id_start + 3; k < id_end; ++k) {                       \
                                unsigned char hc = (unsigned char)buf[k];                          \
                                if (!is_hex(hc) && hc != '_') {                                    \
                                    all_hex = false;                                               \
                                    break;                                                         \
                                }                                                                  \
                            }                                                                      \
                            skipped = all_hex;                                                     \
                        }                                                                          \
                        if (!skipped && AG_UNLIKELY(id_len >= 16)) {                               \
                            uint64_t non_lo = tok_bits & ~lower_mask;                              \
                            unsigned first_nl = (unsigned)__builtin_ctzll(non_lo) - pos;           \
                            if (!(first_nl < 16 && buf[id_start + first_nl] == '_')) {             \
                                size_t op = detect_opaque_or_hash_len(buf, id_start, len);         \
                                if (op > 0) {                                                      \
                                    resume_p = id_start + op;                                      \
                                    skipped = true;                                                \
                                }                                                                  \
                            }                                                                      \
                        }                                                                          \
                        if (!skipped) {                                                            \
                            uint64_t sub = tok_bits & lower_mask;                                  \
                            while (sub != 0) {                                                     \
                                unsigned ws = (unsigned)__builtin_ctzll(sub);                      \
                                uint64_t sh = sub >> ws;                                           \
                                unsigned wlen = (sh == ~0ULL)                                      \
                                                    ? (64u - ws)                                   \
                                                    : (unsigned)__builtin_ctzll(~sh);              \
                                sub &= ~(((~0ULL) >> (64u - wlen)) << ws);                         \
                                if (wlen >= 3 && wlen <= CT_MAX_WORD_LEN) {                        \
                                    size_t w_start = chunk_base + ws;                              \
                                    uint64_t wh = ct_hash_lower(buf + w_start, wlen);              \
                                    const ct_dict_slot_t *slot =                                   \
                                        ct_htab_find_fast(words_tab, buf + w_start, wlen, wh);     \
                                    if (AG_UNLIKELY(slot != nullptr && slot->val != nullptr)) {    \
                                        if (!ct_record_word_hit(sc, line_num, line_start,          \
                                                                w_start, wlen, slot)) {            \
                                            return false;                                          \
                                        }                                                          \
                                    }                                                              \
                                }                                                                  \
                            }                                                                      \
                        }                                                                          \
                    } else {                                                                       \
                        uint8_t cls_mask = CH_UPPER;                                               \
                        if ((tok_bits & lower_mask) != 0) cls_mask |= CH_LOWER;                    \
                        if ((tok_bits & ~(lower_mask | upper_mask)) != 0) {                        \
                            cls_mask |= CH_DIGIT;                                                  \
                        }                                                                          \
                        resume_p = ct_process_ident_full(sc, line_num, line_start, len,            \
                                                         id_start, id_end, cls_mask);              \
                        if (AG_UNLIKELY(sc->oom)) return false;                                    \
                    }                                                                              \
                } else {                                                                           \
                    uint8_t cls_mask = 0;                                                          \
                    if ((tok_bits & lower_mask) != 0) cls_mask |= CH_LOWER;                        \
                    if ((tok_bits & upper_mask) != 0) cls_mask |= CH_UPPER;                        \
                    if ((tok_bits & ~(lower_mask | upper_mask)) != 0) {                            \
                        cls_mask |= CH_DIGIT;                                                      \
                    }                                                                              \
                    resume_p = ct_process_ident_full(sc, line_num, line_start, len,                \
                                                     id_start, id_end, cls_mask);                  \
                    if (AG_UNLIKELY(sc->oom)) return false;                                        \
                }                                                                                  \
                if (resume_p >= chunk_end) {                                                       \
                    p = resume_p;                                                                  \
                    break;                                                                         \
                }                                                                                  \
                pos = (unsigned)(resume_p - chunk_base);                                           \
            }                                                                                      \
        }                                                                                          \
        if (line_start < len) {                                                                    \
            size_t le = (buf[len - 1] == '\r') ? len - 1 : len;                                    \
            size_t llen = le - line_start;                                                         \
            if (AG_UNLIKELY(llen > CT_MAX_LINE_LEN || llen < 3)) {                                 \
                sc->res->len = line_findings;                                                      \
            }                                                                                      \
        }                                                                                          \
        return true;                                                                               \
    }

#if defined(CT_USE_NEON)
CT_DEFINE_SCAN_LINES(ct_scan_lines_neon, , ct_classify_neon)
#elif defined(CT_USE_X86)
#if CT_X86_STATIC_AVX512 || CT_X86_DISPATCH
CT_DEFINE_SCAN_LINES(ct_scan_lines_avx512, CT_TARGET_AVX512, ct_classify_avx512)
#endif
#if CT_X86_STATIC_AVX2 || CT_X86_DISPATCH
CT_DEFINE_SCAN_LINES(ct_scan_lines_avx2, CT_TARGET_AVX2, ct_classify_avx2)
#endif
#if CT_X86_DISPATCH
CT_DEFINE_SCAN_LINES(ct_scan_lines_sse2, , ct_classify_sse2)
#endif
#else
static bool ct_scan_lines_scalar(ct_scan_ctx_t *sc) {
    uint32_t line_num = 1;
    size_t line_start = 0;
    size_t line_findings = sc->res->len;
    if (!ct_scan_tail_scalar(sc, 0, &line_num, &line_start, &line_findings)) {
        return false;
    }
    if (line_start < sc->len) {
        size_t le = (sc->buf[sc->len - 1] == '\r') ? sc->len - 1 : sc->len;
        size_t llen = le - line_start;
        if (AG_UNLIKELY(llen > CT_MAX_LINE_LEN || llen < 3)) {
            sc->res->len = line_findings;
        }
    }
    return true;
}
#endif

static bool scan_push_span(ct_span_t **spans, size_t *len, size_t *cap,
                           size_t start, size_t end) {
    if (end <= start) {
        return true;
    }
    if (*len == *cap) {
        size_t ncap = *cap == 0 ? 16 : *cap * 2;
        ct_span_t *ns = (ct_span_t *)realloc(*spans, ncap * sizeof(ct_span_t));
        if (ns == nullptr) {
            return false;
        }
        *spans = ns;
        *cap = ncap;
    }
    (*spans)[(*len)++] = (ct_span_t){.start = start, .end = end};
    return true;
}

static inline bool ct_ascii_ieq(const char *s, const char *lower_lit, size_t n) {
    for (size_t k = 0; k < n; ++k) {
        unsigned char c = (unsigned char)s[k];
        if (c >= 'A' && c <= 'Z') {
            c = (unsigned char)(c | 0x20U);
        }
        if (c != (unsigned char)lower_lit[k]) {
            return false;
        }
    }
    return true;
}

#if defined(CT_USE_NEON)
static size_t ct_find_directive_colon_neon(const char *buf, size_t len, size_t start) {
    if (start + 1 >= len) {
        return len;
    }
    const uint8_t *p = (const uint8_t *)buf;
    size_t i = start;
    const uint8x16_t v_colon = vdupq_n_u8((uint8_t)':');
    const uint8x16_t v_20 = vdupq_n_u8(0x20U);
    const uint8x16_t v_s = vdupq_n_u8((uint8_t)'s');
    const uint8x16_t v_r = vdupq_n_u8((uint8_t)'r');

    for (; i + 65 <= len; i += 64) {
        uint8x16_t c0 = vceqq_u8(vld1q_u8(p + i + 1), v_colon);
        uint8x16_t c1 = vceqq_u8(vld1q_u8(p + i + 17), v_colon);
        uint8x16_t c2 = vceqq_u8(vld1q_u8(p + i + 33), v_colon);
        uint8x16_t c3 = vceqq_u8(vld1q_u8(p + i + 49), v_colon);
        if (AG_UNLIKELY(vmaxvq_u8(vorrq_u8(vorrq_u8(c0, c1), vorrq_u8(c2, c3))) != 0)) {
            uint8x16_t v0 = vorrq_u8(vld1q_u8(p + i), v_20);
            uint8x16_t v1 = vorrq_u8(vld1q_u8(p + i + 16), v_20);
            uint8x16_t v2 = vorrq_u8(vld1q_u8(p + i + 32), v_20);
            uint8x16_t v3 = vorrq_u8(vld1q_u8(p + i + 48), v_20);
            uint8x16_t h0 = vandq_u8(c0, vorrq_u8(vceqq_u8(v0, v_s), vceqq_u8(v0, v_r)));
            uint8x16_t h1 = vandq_u8(c1, vorrq_u8(vceqq_u8(v1, v_s), vceqq_u8(v1, v_r)));
            uint8x16_t h2 = vandq_u8(c2, vorrq_u8(vceqq_u8(v2, v_s), vceqq_u8(v2, v_r)));
            uint8x16_t h3 = vandq_u8(c3, vorrq_u8(vceqq_u8(v3, v_s), vceqq_u8(v3, v_r)));
            if (AG_UNLIKELY(vmaxvq_u8(vorrq_u8(vorrq_u8(h0, h1), vorrq_u8(h2, h3))) != 0)) {
                uint64_t m = ct_neon_movemask_64x4(h0, h1, h2, h3);
                return i + (size_t)__builtin_ctzll(m);
            }
        }
    }
    for (; i + 17 <= len; i += 16) {
        uint8x16_t c = vceqq_u8(vld1q_u8(p + i + 1), v_colon);
        if (AG_UNLIKELY(vmaxvq_u8(c) != 0)) {
            uint8x16_t v = vorrq_u8(vld1q_u8(p + i), v_20);
            uint8x16_t h = vandq_u8(c, vorrq_u8(vceqq_u8(v, v_s), vceqq_u8(v, v_r)));
            if (AG_UNLIKELY(vmaxvq_u8(h) != 0)) {
                uint32_t m = ct_neon_movemask_16(h);
                return i + (size_t)__builtin_ctz(m);
            }
        }
    }
    for (; i + 1 < len; ++i) {
        if (p[i + 1] == ':' && ((p[i] | 0x20U) == 's' || (p[i] | 0x20U) == 'r')) {
            return i;
        }
    }
    return len;
}
#elif defined(CT_USE_X86)
#if CT_X86_STATIC_AVX512 || CT_X86_DISPATCH
static CT_TARGET_AVX512 size_t ct_find_directive_colon_avx512(const char *buf, size_t len,
                                                              size_t start) {
    if (start + 1 >= len) {
        return len;
    }
    const unsigned char *p = (const unsigned char *)buf;
    size_t i = start;
    const __m512i v_colon = _mm512_set1_epi8(':');
    const __m512i v_20 = _mm512_set1_epi8(0x20);
    const __m512i v_s = _mm512_set1_epi8('s');
    const __m512i v_r = _mm512_set1_epi8('r');
    for (; i + 65 <= len; i += 64) {
        __mmask64 cm = _mm512_cmpeq_epi8_mask(_mm512_loadu_si512((const void *)(p + i + 1)),
                                              v_colon);
        if (AG_UNLIKELY(cm != 0)) {
            __m512i v = _mm512_or_si512(_mm512_loadu_si512((const void *)(p + i)), v_20);
            __mmask64 hm = cm & (_mm512_cmpeq_epi8_mask(v, v_s) | _mm512_cmpeq_epi8_mask(v, v_r));
            if (AG_UNLIKELY(hm != 0)) {
                return i + (size_t)__builtin_ctzll((unsigned long long)hm);
            }
        }
    }
    for (; i + 1 < len; ++i) {
        if (p[i + 1] == ':' && ((p[i] | 0x20U) == 's' || (p[i] | 0x20U) == 'r')) {
            return i;
        }
    }
    return len;
}
#endif
#if CT_X86_STATIC_AVX2 || CT_X86_DISPATCH
static CT_TARGET_AVX2 size_t ct_find_directive_colon_avx2(const char *buf, size_t len,
                                                          size_t start) {
    if (start + 1 >= len) {
        return len;
    }
    const unsigned char *p = (const unsigned char *)buf;
    size_t i = start;
    const __m256i v_colon = _mm256_set1_epi8(':');
    const __m256i v_20 = _mm256_set1_epi8(0x20);
    const __m256i v_s = _mm256_set1_epi8('s');
    const __m256i v_r = _mm256_set1_epi8('r');
    for (; i + 65 <= len; i += 64) {
        __m256i c0 = _mm256_cmpeq_epi8(
            _mm256_loadu_si256((const __m256i *)(const void *)(p + i + 1)), v_colon);
        __m256i c1 = _mm256_cmpeq_epi8(
            _mm256_loadu_si256((const __m256i *)(const void *)(p + i + 33)), v_colon);
        if (AG_UNLIKELY(_mm256_movemask_epi8(_mm256_or_si256(c0, c1)) != 0)) {
            __m256i v0 = _mm256_or_si256(
                _mm256_loadu_si256((const __m256i *)(const void *)(p + i)), v_20);
            __m256i h0 = _mm256_and_si256(
                c0, _mm256_or_si256(_mm256_cmpeq_epi8(v0, v_s), _mm256_cmpeq_epi8(v0, v_r)));
            uint32_t m0 = (uint32_t)_mm256_movemask_epi8(h0);
            if (AG_UNLIKELY(m0 != 0)) {
                return i + (size_t)__builtin_ctz(m0);
            }
            __m256i v1 = _mm256_or_si256(
                _mm256_loadu_si256((const __m256i *)(const void *)(p + i + 32)), v_20);
            __m256i h1 = _mm256_and_si256(
                c1, _mm256_or_si256(_mm256_cmpeq_epi8(v1, v_s), _mm256_cmpeq_epi8(v1, v_r)));
            uint32_t m1 = (uint32_t)_mm256_movemask_epi8(h1);
            if (AG_UNLIKELY(m1 != 0)) {
                return i + 32 + (size_t)__builtin_ctz(m1);
            }
        }
    }
    for (; i + 1 < len; ++i) {
        if (p[i + 1] == ':' && ((p[i] | 0x20U) == 's' || (p[i] | 0x20U) == 'r')) {
            return i;
        }
    }
    return len;
}
#endif
#if CT_X86_DISPATCH
static size_t ct_find_directive_colon_sse2(const char *buf, size_t len, size_t start) {
    if (start + 1 >= len) {
        return len;
    }
    const unsigned char *p = (const unsigned char *)buf;
    size_t i = start;
    const __m128i v_colon = _mm_set1_epi8(':');
    const __m128i v_20 = _mm_set1_epi8(0x20);
    const __m128i v_s = _mm_set1_epi8('s');
    const __m128i v_r = _mm_set1_epi8('r');
    for (; i + 33 <= len; i += 32) {
        __m128i c0 = _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)(const void *)(p + i + 1)),
                                    v_colon);
        __m128i c1 = _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)(const void *)(p + i + 17)),
                                    v_colon);
        if (AG_UNLIKELY(_mm_movemask_epi8(_mm_or_si128(c0, c1)) != 0)) {
            __m128i v0 = _mm_or_si128(_mm_loadu_si128((const __m128i *)(const void *)(p + i)),
                                      v_20);
            uint32_t m0 = (uint32_t)_mm_movemask_epi8(
                _mm_and_si128(c0, _mm_or_si128(_mm_cmpeq_epi8(v0, v_s), _mm_cmpeq_epi8(v0, v_r))));
            if (AG_UNLIKELY(m0 != 0)) {
                return i + (size_t)__builtin_ctz(m0);
            }
            __m128i v1 = _mm_or_si128(
                _mm_loadu_si128((const __m128i *)(const void *)(p + i + 16)), v_20);
            uint32_t m1 = (uint32_t)_mm_movemask_epi8(
                _mm_and_si128(c1, _mm_or_si128(_mm_cmpeq_epi8(v1, v_s), _mm_cmpeq_epi8(v1, v_r))));
            if (AG_UNLIKELY(m1 != 0)) {
                return i + 16 + (size_t)__builtin_ctz(m1);
            }
        }
    }
    for (; i + 1 < len; ++i) {
        if (p[i + 1] == ':' && ((p[i] | 0x20U) == 's' || (p[i] | 0x20U) == 'r')) {
            return i;
        }
    }
    return len;
}
#endif
#endif

static size_t ct_find_directive_colon(const char *buf, size_t len, size_t start) {
#if defined(CT_USE_NEON)
    return ct_find_directive_colon_neon(buf, len, start);
#elif defined(CT_USE_X86)
#if CT_X86_STATIC_AVX512
    return ct_find_directive_colon_avx512(buf, len, start);
#elif CT_X86_STATIC_AVX2
    return ct_find_directive_colon_avx2(buf, len, start);
#else
    uint32_t caps = ct_x86_detect_caps();
    if ((caps & CT_X86_AVX512BW) != 0u) {
        return ct_find_directive_colon_avx512(buf, len, start);
    }
    if ((caps & CT_X86_AVX2) != 0u) {
        return ct_find_directive_colon_avx2(buf, len, start);
    }
    return ct_find_directive_colon_sse2(buf, len, start);
#endif
#else
    const unsigned char *p = (const unsigned char *)buf;
    for (size_t i = start; i + 1 < len; ++i) {
        if (p[i + 1] == ':' && ((p[i] | 0x20U) == 's' || (p[i] | 0x20U) == 'r')) {
            return i;
        }
    }
    return len;
#endif
}

typedef enum : uint8_t {
    CT_DIR_NONE = 0,
    CT_DIR_LINE,
    CT_DIR_NEXT_LINE,
    CT_DIR_OFF,
    CT_DIR_ON,
} ct_directive_kind_t;

static ct_directive_kind_t ct_parse_directive_action(const char *act, size_t len) {
    switch (len) {
        case 2:
            if (ct_ascii_ieq(act, "on", 2)) return CT_DIR_ON;
            break;
        case 3:
            if (ct_ascii_ieq(act, "off", 3)) return CT_DIR_OFF;
            break;
        case 6:
            if (ct_ascii_ieq(act, "ignore", 6)) return CT_DIR_LINE;
            if (ct_ascii_ieq(act, "enable", 6)) return CT_DIR_ON;
            break;
        case 7:
            if (ct_ascii_ieq(act, "disable", 7)) return CT_DIR_OFF;
            break;
        case 11:
            if (ct_ascii_ieq(act, "ignore-line", 11)) return CT_DIR_LINE;
            break;
        case 12:
            if (ct_ascii_ieq(act, "disable-line", 12)) return CT_DIR_LINE;
            break;
        case 16:
            if (ct_ascii_ieq(act, "ignore-next-line", 16)) return CT_DIR_NEXT_LINE;
            break;
        case 17:
            if (ct_ascii_ieq(act, "disable-next-line", 17)) return CT_DIR_NEXT_LINE;
            break;
        default:
            break;
    }
    return CT_DIR_NONE;
}

// Collect byte spans suppressed by inline directives (typos:ignore, typos:ignore-next-line,
// typos:off/on, typos:disable/enable, spellchecker:disable/enable, etc., case-insensitive).
// Fast path: 1 SIMD pass for [sSrR]: skips 99.9% of files with zero allocations.
static void ct_collect_inline_ignore_spans(const char *buf, size_t len,
                                           ct_span_t **spans, size_t *spans_len,
                                           size_t *spans_cap) {
    if (len < 8) {
        return;
    }
    bool in_off = false;
    size_t off_start = 0;
    size_t pos = 4; // shortest prefix is "typos:" -> 's' at index >= 4

    while (pos + 1 < len) {
        size_t i = ct_find_directive_colon(buf, len, pos);
        if (i >= len) {
            break;
        }
        size_t dir_start = 0;
        bool matched_prefix = false;
        unsigned char prev_c = (unsigned char)buf[i];
        if ((prev_c | 0x20U) == 's' && i >= 4 && ct_ascii_ieq(buf + i - 4, "typos", 5) &&
            (i == 4 || !is_ident((unsigned char)buf[i - 5]))) {
            dir_start = i - 4;
            matched_prefix = true;
        } else if ((prev_c | 0x20U) == 'r' && i >= 11 &&
                   ct_ascii_ieq(buf + i - 11, "spellchecker", 12) &&
                   (i == 11 || !is_ident((unsigned char)buf[i - 12]))) {
            dir_start = i - 11;
            matched_prefix = true;
        }
        if (!matched_prefix) {
            pos = i + 2;
            continue;
        }

        size_t j = i + 2;
        while (j < len && (buf[j] == ' ' || buf[j] == '\t')) {
            j++;
        }
        size_t act_start = j;
        while (j < len) {
            unsigned char c = (unsigned char)buf[j];
            if (is_alpha(c) || is_digit(c) || c == '-' || c == '_') {
                j++;
            } else {
                break;
            }
        }
        ct_directive_kind_t kind = ct_parse_directive_action(buf + act_start, j - act_start);
        if (kind == CT_DIR_NONE) {
            pos = i + 2;
            continue;
        }
        size_t dir_end = j;
        switch (kind) {
            case CT_DIR_LINE: {
                size_t ls = dir_start;
                while (ls > 0 && buf[ls - 1] != '\n') {
                    ls--;
                }
                const char *nl = ag_simd_memchr(buf + dir_end, '\n', len - dir_end);
                size_t le = nl != nullptr ? (size_t)(nl - buf) : len;
                (void)scan_push_span(spans, spans_len, spans_cap, ls, le);
                break;
            }
            case CT_DIR_NEXT_LINE: {
                const char *nl = ag_simd_memchr(buf + dir_end, '\n', len - dir_end);
                if (nl != nullptr) {
                    size_t nstart = (size_t)(nl - buf) + 1;
                    if (nstart < len) {
                        const char *nl2 = ag_simd_memchr(buf + nstart, '\n', len - nstart);
                        size_t nend = nl2 != nullptr ? (size_t)(nl2 - buf) : len;
                        (void)scan_push_span(spans, spans_len, spans_cap, nstart, nend);
                    }
                }
                break;
            }
            case CT_DIR_OFF:
                if (!in_off) {
                    in_off = true;
                    off_start = dir_start;
                }
                break;
            case CT_DIR_ON:
                if (in_off) {
                    (void)scan_push_span(spans, spans_len, spans_cap, off_start, dir_end);
                    in_off = false;
                }
                break;
            case CT_DIR_NONE:
                break;
        }
        pos = dir_end;
    }

    if (in_off) {
        (void)scan_push_span(spans, spans_len, spans_cap, off_start, len);
    }
}

bool ct_scan_buffer(const ct_config_t *cfg, const ct_opts_t *opts,
                    ct_regex_scratch_t *re_scratch,
                    const char *path, size_t path_len,
                    const char *buf, size_t len,
                    ct_results_t *res,
                    ag_buf_t *out_fixed) {
    if (len == 0 || ct_is_binary(buf, len)) {
        return true;
    }

    // Optional ignore spans: [default] extend-ignore-re + inline ignore directives
    ct_span_t *spans = nullptr;
    size_t spans_len = 0;
    size_t spans_cap = 0;
    if (AG_UNLIKELY(cfg->ignore_re_len > 0)) {
        for (size_t i = 0; i < cfg->ignore_re_len; ++i) {
            (void)ct_regex_find_spans(cfg->ignore_re[i], re_scratch, buf, len,
                                      &spans, &spans_len, &spans_cap);
        }
    }
    ct_collect_inline_ignore_spans(buf, len, &spans, &spans_len, &spans_cap);
    if (AG_UNLIKELY(spans_len > 1)) {
        spans_len = sort_and_merge_spans(spans, spans_len);
    }

    size_t start_findings = res->len;
    ct_scan_ctx_t sc = {
        .cfg = cfg,
        .re_scratch = re_scratch,
        .path = path,
        .path_len = path_len,
        .buf = buf,
        .len = len,
        .spans = spans,
        .spans_len = spans_len,
        .span_cursor = 0,
        .res = res,
        .oom = false,
    };

    bool ok = true;
#if defined(CT_USE_NEON)
    ok = ct_scan_lines_neon(&sc);
#elif defined(CT_USE_X86)
#if CT_X86_STATIC_AVX512
    ok = ct_scan_lines_avx512(&sc);
#elif CT_X86_STATIC_AVX2
    ok = ct_scan_lines_avx2(&sc);
#else
    uint32_t caps = ct_x86_detect_caps();
    if ((caps & CT_X86_AVX512BW) != 0u) {
        ok = ct_scan_lines_avx512(&sc);
    } else if ((caps & CT_X86_AVX2) != 0u) {
        ok = ct_scan_lines_avx2(&sc);
    } else {
        ok = ct_scan_lines_sse2(&sc);
    }
#endif
#else
    ok = ct_scan_lines_scalar(&sc);
#endif

    free(spans);
    if (!ok) {
        return false;
    }

    size_t added = res->len - start_findings;
    if (added > 0 && (out_fixed != nullptr || opts->diff_mode)) {
        if (!build_fixed_and_diff(path, path_len, buf, len,
                                  res->items + start_findings, added,
                                  out_fixed, opts->diff_mode ? &res->diff_buf : nullptr)) {
            return false;
        }
    }

    return true;
}

// ============================================================================
// Atomic in-place file replacement (--write-changes)
// ============================================================================

static _Atomic uint64_t g_tmp_seq = 0;

static uint64_t ct_tmp_nonce(void) {
    uint64_t r = 0;
#if defined(__APPLE__)
    arc4random_buf(&r, sizeof(r));
#else
    int ufd = open("/dev/urandom", O_RDONLY | O_CLOEXEC);
    if (ufd >= 0) {
        ssize_t nr = read(ufd, &r, sizeof(r));
        (void)nr;
        close(ufd);
    }
#endif
    uint64_t seq = atomic_fetch_add_explicit(&g_tmp_seq, 1, memory_order_relaxed);
    return r ^ ((uint64_t)getpid() << 32) ^ (seq * 0x9e3779b97f4a7c15ULL);
}

static bool write_file_atomic(const char *path, const char *data, size_t len, mode_t mode) {
    if (path == nullptr || path[0] == '\0') {
        return false;
    }
    // Refuse to clobber symlinks, FIFOs, devices, or directories
    struct stat target_st;
    if (lstat(path, &target_st) != 0 || !S_ISREG(target_st.st_mode)) {
        return false;
    }

    const char *slash = strrchr(path, '/');
    size_t dlen = (slash != nullptr) ? (size_t)(slash - path) : 0;
    size_t prefix_len = (slash != nullptr) ? (dlen == 0 ? 1u : dlen + 1u) : 0;

    // Strip SUID/SGID/sticky bits (07000) — only preserve standard rwxrwxrwx permissions
    mode_t safe_mode = mode & (mode_t)0777;
    unsigned long pid = (unsigned long)getpid();

    char tmp_path[PATH_MAX];
    int fd = -1;
    for (int attempt = 0; attempt < 32; ++attempt) {
        uint64_t nonce = ct_tmp_nonce();
        char suffix[64];
        int sn = snprintf(suffix, sizeof(suffix), ".ctypos.tmp.%lu.%016llx",
                          pid, (unsigned long long)nonce);
        if (sn <= 0 || (size_t)sn >= sizeof(suffix)) {
            return false;
        }
        size_t total_len = 0;
        if (ckd_add(&total_len, prefix_len, (size_t)sn) || total_len >= sizeof(tmp_path)) {
            return false;
        }
        if (slash != nullptr) {
            if (dlen == 0) {
                tmp_path[0] = '/';
            } else {
                memcpy(tmp_path, path, dlen);
                tmp_path[dlen] = '/';
            }
        }
        memcpy(tmp_path + prefix_len, suffix, (size_t)sn + 1u);

        // Create with restrictive 0600 + O_NOFOLLOW + O_CLOEXEC; apply safe_mode via deferred fchmod
        fd = open(tmp_path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
        if (fd >= 0 || errno != EEXIST) {
            break;
        }
    }
    if (fd < 0) {
        return false;
    }

    bool ok = ag_write_all_fd(fd, data, len);
    if (ok && fchmod(fd, safe_mode) != 0) {
        ok = false;
    }
    if (close(fd) != 0) {
        ok = false;
    }
    if (!ok) {
        (void)unlink(tmp_path);
        return false;
    }

    // Re-check target right before rename to narrow TOCTOU window against symlink swaps
    struct stat post_st;
    if (lstat(path, &post_st) != 0 || !S_ISREG(post_st.st_mode) ||
        post_st.st_dev != target_st.st_dev || post_st.st_ino != target_st.st_ino) {
        (void)unlink(tmp_path);
        return false;
    }
    if (rename(tmp_path, path) != 0) {
        (void)unlink(tmp_path);
        return false;
    }
    return true;
}

// ============================================================================
// Parallel directory walker & scanner
// ============================================================================

typedef struct ct_ignore_node {
    ct_glob_list_t list;
    char *prefix;        // relative directory prefix (empty for root)
    size_t prefix_len;
    const struct ct_ignore_node *parent;
    struct ct_ignore_node *alloc_next;
} ct_ignore_node_t;

typedef struct {
    size_t name_off;
    uint16_t name_len;
    bool is_dir;
    bool is_reg;
    int64_t file_size; // -1 if unknown
} ct_dirent_item_t;

typedef struct {
    size_t name_off;
    uint16_t name_len;
    int64_t file_size;
} ct_reg_entry_t;

typedef struct {
    int dirfd;
    char *dir_path;
    size_t dir_path_len;
    bool root_is_dot;
    bool trailing_slash;
    char *names;
    ct_reg_entry_t *files;
    size_t count;
    alignas(AG_CACHE_LINE) _Atomic size_t next_idx;
    alignas(AG_CACHE_LINE) _Atomic int refs;
} ct_file_batch_t;

typedef enum : uint8_t {
    CT_TASK_DIR = 0,
    CT_TASK_BATCH = 1,
} ct_task_kind_t;

typedef struct {
    ct_task_kind_t kind;
    union {
        struct {
            char *path;
            size_t path_len;
            char *rel_path;
            size_t rel_len;
            const ct_ignore_node_t *ignore;
        } dir;
        ct_file_batch_t *batch;
    } u;
} ct_task_t;

#if defined(__linux__) && CT_USE_IO_URING
constexpr uint32_t CT_URING_BATCH = 16;
constexpr uint32_t CT_URING_ENTRIES = 64; // >= 3 * CT_URING_BATCH (power of 2)
constexpr size_t CT_URING_BUF_SIZE = 65536U; // 64 KiB per slot (1 MiB total per worker)

typedef enum : uint8_t {
    CT_URING_UNINIT = 0,
    CT_URING_READY = 1,
    CT_URING_FAILED = 2,
} ct_uring_state_t;

typedef struct {
    ct_uring_state_t state;
    int fd;
    void *sq_ring_ptr;
    size_t sq_ring_sz;
    void *cq_ring_ptr;
    size_t cq_ring_sz;
    struct io_uring_sqe *sqes;
    size_t sqes_sz;
    bool single_mmap;

    _Atomic uint32_t *sq_head;
    _Atomic uint32_t *sq_tail;
    uint32_t *sq_array;
    uint32_t sq_mask;
    uint32_t sq_entries;

    _Atomic uint32_t *cq_head;
    _Atomic uint32_t *cq_tail;
    struct io_uring_cqe *cqes;
    uint32_t cq_mask;

    char *buf_slab;
    size_t buf_slab_sz;
    ag_buf_t path_scratch;
} ct_uring_t;
#endif

typedef struct {
    const ct_config_t *cfg;
    const ct_opts_t *opts;
    int nthreads;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    ct_task_t *queue;
    size_t q_head;
    size_t q_tail;
    size_t q_cap;
    size_t active;
    _Atomic size_t queued_count;
#if defined(__linux__) && CT_USE_IO_URING
    _Atomic int uring_disabled;
#endif
    bool done;
    ct_ignore_node_t *ignore_alloc_head;
} ct_work_pool_t;

typedef struct {
    alignas(AG_CACHE_LINE) ct_work_pool_t *pool;
    ct_results_t results;
    ct_regex_scratch_t *re_scratch;
    ag_buf_t file_buf;
    ag_buf_t fixed_buf;
    ag_buf_t dir_names;
    ct_dirent_item_t *dir_items;
    size_t dir_items_cap;
    ct_task_t *local_stack;
    size_t local_len;
    size_t local_cap;
#if defined(__APPLE__)
    unsigned char *bulk_buf;
    size_t bulk_buf_cap;
#elif defined(__linux__)
    char *dir_buf;
    size_t dir_buf_cap;
#if CT_USE_IO_URING
    ct_uring_t uring;
#endif
#endif
} ct_worker_t;

static bool ignore_chain_excluded(const ct_ignore_node_t *node, const char *rel_path,
                                  size_t rel_len, const char *base, size_t base_len, bool is_dir) {
    // Walk from outermost ancestor to innermost so child .gitignore rules override parent rules.
    const ct_ignore_node_t *stack[64];
    size_t depth = 0;
    for (const ct_ignore_node_t *cur = node; cur != nullptr && depth < 64; cur = cur->parent) {
        stack[depth++] = cur;
    }
    bool excluded = false;
    for (size_t i = depth; i > 0; --i) {
        const ct_ignore_node_t *cur = stack[i - 1];
        const char *sub_rel = rel_path;
        size_t sub_len = rel_len;
        if (cur->prefix_len > 0 && rel_len > cur->prefix_len &&
            memcmp(rel_path, cur->prefix, cur->prefix_len) == 0 &&
            rel_path[cur->prefix_len] == '/') {
            sub_rel = rel_path + cur->prefix_len + 1;
            sub_len = rel_len - cur->prefix_len - 1;
        }
        for (size_t r = 0; r < cur->list.len; ++r) {
            if (ct_glob_rule_match(&cur->list.rules[r], sub_rel, sub_len, base, base_len, is_dir)) {
                excluded = !cur->list.rules[r].negated;
            }
        }
    }
    return excluded;
}

static bool is_default_ignored_dir(const char *name, size_t len, bool ignore_vcs) {
    if (ignore_vcs) {
        if ((len == 4 && memcmp(name, ".git", 4) == 0) ||
            (len == 3 && memcmp(name, ".hg", 3) == 0) ||
            (len == 4 && memcmp(name, ".svn", 4) == 0)) {
            return true;
        }
    }
    if ((len == 6 && memcmp(name, "target", 6) == 0) ||
        (len == 12 && memcmp(name, "node_modules", 12) == 0) ||
        (len == 5 && memcmp(name, "build", 5) == 0)) {
        return true;
    }
    return false;
}

static bool should_skip_entry(const ct_config_t *cfg, const ct_opts_t *opts,
                              const ct_ignore_node_t *ignore_chain,
                              const char *rel_path, size_t rel_len,
                              const char *name, size_t name_len, bool is_dir) {
    bool respect_ignore = !opts->no_ignore;
    bool skip_hidden = !opts->hidden;
    if (cfg->ignore_hidden_set && !opts->hidden) {
        skip_hidden = cfg->ignore_hidden;
    }
    bool respect_vcs = respect_ignore;
    if (cfg->ignore_vcs_set && !opts->no_ignore) {
        respect_vcs = cfg->ignore_vcs;
    }

    if (name_len > 0 && name[0] == '.') {
        if (respect_vcs && name_len == 4 && memcmp(name, ".git", 4) == 0) {
            return true;
        }
        if (skip_hidden) {
            return true;
        }
    }
    if (is_dir && respect_ignore && is_default_ignored_dir(name, name_len, respect_vcs)) {
        return true;
    }
    if (!is_dir && respect_ignore &&
        ((name_len == 11 && (memcmp(name, "_typos.toml", 11) == 0 ||
                             memcmp(name, ".typos.toml", 11) == 0)) ||
         (name_len == 10 && memcmp(name, "typos.toml", 10) == 0))) {
        return true;
    }
    if (cfg->excludes.len > 0 &&
        ct_glob_list_is_excluded(&cfg->excludes, rel_path, rel_len, name, name_len, is_dir)) {
        return true;
    }
    if (respect_ignore && ignore_chain != nullptr &&
        ignore_chain_excluded(ignore_chain, rel_path, rel_len, name, name_len, is_dir)) {
        return true;
    }
    return false;
}

static bool pool_reserve_locked(ct_work_pool_t *pool, size_t extra) {
    size_t count = pool->q_tail - pool->q_head;
    if (count + extra <= pool->q_cap) {
        return true;
    }
    size_t ncap = pool->q_cap == 0 ? 128 : pool->q_cap;
    while (ncap < count + extra) {
        ncap *= 2;
    }
    ct_task_t *nq = (ct_task_t *)malloc(ncap * sizeof(ct_task_t));
    if (nq == nullptr) {
        return false;
    }
    for (size_t i = 0; i < count; ++i) {
        nq[i] = pool->queue[(pool->q_head + i) & (pool->q_cap - 1)];
    }
    free(pool->queue);
    pool->queue = nq;
    pool->q_head = 0;
    pool->q_tail = count;
    pool->q_cap = ncap;
    return true;
}

static bool pool_push_tasks(ct_work_pool_t *pool, const ct_task_t *tasks, size_t n) {
    if (n == 0) return true;
    pthread_mutex_lock(&pool->mu);
    if (!pool_reserve_locked(pool, n)) {
        pthread_mutex_unlock(&pool->mu);
        return false;
    }
    for (size_t i = 0; i < n; ++i) {
        pool->queue[pool->q_tail & (pool->q_cap - 1)] = tasks[i];
        pool->q_tail++;
    }
    pool->active += n;
    atomic_store_explicit(&pool->queued_count, pool->q_tail - pool->q_head, memory_order_relaxed);
    if (n == 1) {
        pthread_cond_signal(&pool->cv);
    } else {
        pthread_cond_broadcast(&pool->cv);
    }
    pthread_mutex_unlock(&pool->mu);
    return true;
}

static bool pool_push_dir(ct_work_pool_t *pool, const char *path, size_t path_len,
                          const char *rel_path, size_t rel_len,
                          const ct_ignore_node_t *ignore) {
    char *pdup = (char *)malloc(path_len + 1);
    char *rdup = (char *)malloc(rel_len + 1);
    if (pdup == nullptr || rdup == nullptr) {
        free(pdup);
        free(rdup);
        return false;
    }
    memcpy(pdup, path, path_len);
    pdup[path_len] = '\0';
    if (rel_len > 0) memcpy(rdup, rel_path, rel_len);
    rdup[rel_len] = '\0';

    ct_task_t t = {
        .kind = CT_TASK_DIR,
        .u.dir = {
            .path = pdup,
            .path_len = path_len,
            .rel_path = rdup,
            .rel_len = rel_len,
            .ignore = ignore,
        },
    };
    if (!pool_push_tasks(pool, &t, 1)) {
        free(pdup);
        free(rdup);
        return false;
    }
    return true;
}

static void file_batch_release(ct_file_batch_t *batch) {
    if (atomic_fetch_sub_explicit(&batch->refs, 1, memory_order_acq_rel) == 1) {
        close(batch->dirfd);
        free(batch->dir_path);
        free(batch->names);
        free(batch->files);
        free(batch);
    }
}

static void scan_single_fd(ct_worker_t *w, int fd, int64_t known_size,
                           const char *full_path, size_t full_len);

#if defined(__linux__) && CT_USE_IO_URING
static void scan_in_memory_buf(ct_worker_t *w, const char *data, size_t len,
                               const char *full_path, size_t full_len) {
    if (len == 0) {
        return;
    }
    size_t prev_findings = w->results.len;
    ag_buf_t *fixed_ptr = w->pool->opts->write_changes ? &w->fixed_buf : nullptr;
    (void)ct_scan_buffer(w->pool->cfg, w->pool->opts, w->re_scratch,
                         full_path, full_len, data, len, &w->results, fixed_ptr);

    if (w->pool->opts->write_changes && w->results.len > prev_findings) {
        struct stat st;
        if (lstat(full_path, &st) != 0 || !S_ISREG(st.st_mode) ||
            !write_file_atomic(full_path, w->fixed_buf.data, w->fixed_buf.len, st.st_mode)) {
            w->results.write_error = true;
        }
    }
}
#endif

static size_t format_child_path(char *dst, size_t dst_cap, const char *dir_path,
                                size_t dir_path_len, bool root_is_dot, bool trailing_slash,
                                const char *name, size_t nlen) {
    if (root_is_dot) {
        if (2 + nlen >= dst_cap) return 0;
        dst[0] = '.';
        dst[1] = '/';
        memcpy(dst + 2, name, nlen + 1);
        return 2 + nlen;
    }
    if (trailing_slash) {
        if (dir_path_len + nlen >= dst_cap) return 0;
        memcpy(dst, dir_path, dir_path_len);
        memcpy(dst + dir_path_len, name, nlen + 1);
        return dir_path_len + nlen;
    }
    if (dir_path_len + 1 + nlen >= dst_cap) return 0;
    memcpy(dst, dir_path, dir_path_len);
    dst[dir_path_len] = '/';
    memcpy(dst + dir_path_len + 1, name, nlen + 1);
    return dir_path_len + 1 + nlen;
}

#if defined(__linux__) && CT_USE_IO_URING

static void ct_uring_destroy(ct_uring_t *u) {
    if (u->sqes != nullptr) {
        munmap(u->sqes, u->sqes_sz);
        u->sqes = nullptr;
    }
    if (u->cq_ring_ptr != nullptr && !u->single_mmap) {
        munmap(u->cq_ring_ptr, u->cq_ring_sz);
        u->cq_ring_ptr = nullptr;
    }
    if (u->sq_ring_ptr != nullptr) {
        munmap(u->sq_ring_ptr, u->sq_ring_sz);
        u->sq_ring_ptr = nullptr;
        u->cq_ring_ptr = nullptr;
    }
    if (u->buf_slab != nullptr) {
        free(u->buf_slab);
        u->buf_slab = nullptr;
        u->buf_slab_sz = 0;
    }
    if (u->fd >= 0) {
        close(u->fd);
        u->fd = -1;
    }
    ag_buf_destroy(&u->path_scratch);
}

AG_COLD static bool ct_uring_try_init(ct_work_pool_t *pool, ct_uring_t *u) {
    if (atomic_load_explicit(&pool->uring_disabled, memory_order_relaxed) != 0) {
        u->state = CT_URING_FAILED;
        return false;
    }

    u->fd = -1;
    struct io_uring_params params;
    memset(&params, 0, sizeof(params));
    uint32_t setup_flags = 0;
#ifdef IORING_SETUP_SINGLE_ISSUER
    setup_flags |= IORING_SETUP_SINGLE_ISSUER;
#endif
#ifdef IORING_SETUP_DEFER_TASKRUN
    setup_flags |= IORING_SETUP_DEFER_TASKRUN;
#endif
    params.flags = setup_flags;

    long rfd = syscall(__NR_io_uring_setup, CT_URING_ENTRIES, &params);
    if (rfd < 0 && errno == EINVAL && setup_flags != 0) {
        memset(&params, 0, sizeof(params));
        rfd = syscall(__NR_io_uring_setup, CT_URING_ENTRIES, &params);
    }
    if (rfd < 0) {
        if (errno == ENOSYS || errno == EPERM || errno == EACCES || errno == EINVAL) {
            atomic_store_explicit(&pool->uring_disabled, 1, memory_order_relaxed);
        }
        u->state = CT_URING_FAILED;
        return false;
    }
    u->fd = (int)rfd;

    size_t sring_sz = (size_t)params.sq_off.array + (size_t)params.sq_entries * sizeof(uint32_t);
    size_t cring_sz =
        (size_t)params.cq_off.cqes + (size_t)params.cq_entries * sizeof(struct io_uring_cqe);
    u->single_mmap = (params.features & IORING_FEAT_SINGLE_MMAP) != 0;
    if (u->single_mmap && cring_sz > sring_sz) {
        sring_sz = cring_sz;
    }

    void *sq_ptr = mmap(nullptr, sring_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, u->fd,
                        IORING_OFF_SQ_RING);
    if (sq_ptr == MAP_FAILED) {
        ct_uring_destroy(u);
        u->state = CT_URING_FAILED;
        return false;
    }
    u->sq_ring_ptr = sq_ptr;
    u->sq_ring_sz = sring_sz;

    if (u->single_mmap) {
        u->cq_ring_ptr = sq_ptr;
        u->cq_ring_sz = sring_sz;
    } else {
        void *cq_ptr = mmap(nullptr, cring_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                            u->fd, IORING_OFF_CQ_RING);
        if (cq_ptr == MAP_FAILED) {
            ct_uring_destroy(u);
            u->state = CT_URING_FAILED;
            return false;
        }
        u->cq_ring_ptr = cq_ptr;
        u->cq_ring_sz = cring_sz;
    }

    size_t sqes_sz = (size_t)params.sq_entries * sizeof(struct io_uring_sqe);
    void *sqes_ptr = mmap(nullptr, sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                          u->fd, IORING_OFF_SQES);
    if (sqes_ptr == MAP_FAILED) {
        ct_uring_destroy(u);
        u->state = CT_URING_FAILED;
        return false;
    }
    u->sqes = (struct io_uring_sqe *)sqes_ptr;
    u->sqes_sz = sqes_sz;

    char *sq_base = (char *)u->sq_ring_ptr;
    char *cq_base = (char *)u->cq_ring_ptr;
    u->sq_head = (_Atomic uint32_t *)(void *)(sq_base + params.sq_off.head);
    u->sq_tail = (_Atomic uint32_t *)(void *)(sq_base + params.sq_off.tail);
    u->sq_array = (uint32_t *)(void *)(sq_base + params.sq_off.array);
    u->sq_mask = *(uint32_t *)(void *)(sq_base + params.sq_off.ring_mask);
    u->sq_entries = params.sq_entries;

    u->cq_head = (_Atomic uint32_t *)(void *)(cq_base + params.cq_off.head);
    u->cq_tail = (_Atomic uint32_t *)(void *)(cq_base + params.cq_off.tail);
    u->cqes = (struct io_uring_cqe *)(void *)(cq_base + params.cq_off.cqes);
    u->cq_mask = *(uint32_t *)(void *)(cq_base + params.cq_off.ring_mask);

    for (uint32_t i = 0; i < u->sq_entries; ++i) {
        u->sq_array[i] = i;
    }

    // Page-aligned 16 x 64 KiB read slab (1 MiB per worker: L2/SLC-friendly, zero munmap shootdowns)
    size_t slab_sz = (size_t)CT_URING_BATCH * CT_URING_BUF_SIZE;
    void *slab = nullptr;
    if (posix_memalign(&slab, AG_PAGE_SIZE, slab_sz) != 0 || slab == nullptr) {
        ct_uring_destroy(u);
        u->state = CT_URING_FAILED;
        return false;
    }
    u->buf_slab = (char *)slab;
    u->buf_slab_sz = slab_sz;

    bool files_ok = false;
#if defined(IORING_REGISTER_FILES_SPARSE) && defined(IORING_RSRC_REGISTER_SPARSE)
    {
        struct io_uring_rsrc_register reg;
        memset(&reg, 0, sizeof(reg));
        reg.nr = CT_URING_BATCH;
        reg.flags = IORING_RSRC_REGISTER_SPARSE;
        if (syscall(__NR_io_uring_register, u->fd, IORING_REGISTER_FILES_SPARSE, &reg,
                    sizeof(reg)) == 0) {
            files_ok = true;
        }
    }
#endif
    if (!files_ok) {
        int empty_fds[CT_URING_BATCH];
        for (uint32_t i = 0; i < CT_URING_BATCH; ++i) {
            empty_fds[i] = -1;
        }
        if (syscall(__NR_io_uring_register, u->fd, IORING_REGISTER_FILES, empty_fds,
                    CT_URING_BATCH) == 0) {
            files_ok = true;
        }
    }
    if (!files_ok) {
        if (errno == ENOSYS || errno == EPERM || errno == EACCES || errno == EINVAL) {
            atomic_store_explicit(&pool->uring_disabled, 1, memory_order_relaxed);
        }
        ct_uring_destroy(u);
        u->state = CT_URING_FAILED;
        return false;
    }

    u->state = CT_URING_READY;
    return true;
}

static void ct_uring_scan_chunk(ct_worker_t *w, int dirfd, const char *dir_path,
                                size_t dir_path_len, bool root_is_dot, bool trailing_slash,
                                const char *names_base, const ct_reg_entry_t *entries,
                                size_t count) {
    ct_uring_t *u = &w->uring;
    char child_path[PATH_MAX];

    if (count == 0) {
        return;
    }
    if (count == 1 || u->state == CT_URING_FAILED ||
        atomic_load_explicit(&w->pool->uring_disabled, memory_order_relaxed) != 0) {
        for (size_t i = 0; i < count; ++i) {
            const char *name = names_base + entries[i].name_off;
            size_t cp_len = format_child_path(child_path, sizeof(child_path), dir_path,
                                              dir_path_len, root_is_dot, trailing_slash, name,
                                              entries[i].name_len);
            if (cp_len == 0) continue;
            int fd = openat(dirfd, name, O_RDONLY | O_CLOEXEC);
            if (fd >= 0) {
                scan_single_fd(w, fd, entries[i].file_size, child_path, cp_len);
                close(fd);
            }
        }
        return;
    }

    if (AG_UNLIKELY(u->state == CT_URING_UNINIT)) {
        (void)ct_uring_try_init(w->pool, u);
    }
    if (AG_UNLIKELY(u->state != CT_URING_READY)) {
        for (size_t i = 0; i < count; ++i) {
            const char *name = names_base + entries[i].name_off;
            size_t cp_len = format_child_path(child_path, sizeof(child_path), dir_path,
                                              dir_path_len, root_is_dot, trailing_slash, name,
                                              entries[i].name_len);
            if (cp_len == 0) continue;
            int fd = openat(dirfd, name, O_RDONLY | O_CLOEXEC);
            if (fd >= 0) {
                scan_single_fd(w, fd, entries[i].file_size, child_path, cp_len);
                close(fd);
            }
        }
        return;
    }

    // Build full paths into u->path_scratch for the batch (<= CT_URING_BATCH)
    u->path_scratch.len = 0;
    size_t path_offs[CT_URING_BATCH];
    size_t path_lens[CT_URING_BATCH];
    const char *req_names[CT_URING_BATCH];
    int64_t req_sizes[CT_URING_BATCH];
    uint32_t batch = 0;

    for (size_t i = 0; i < count && batch < CT_URING_BATCH; ++i) {
        const char *name = names_base + entries[i].name_off;
        size_t cp_len = format_child_path(child_path, sizeof(child_path), dir_path, dir_path_len,
                                          root_is_dot, trailing_slash, name, entries[i].name_len);
        if (cp_len == 0) continue;
        size_t off = u->path_scratch.len;
        if (!ag_buf_append(&u->path_scratch, child_path, cp_len) ||
            !ag_buf_append_ch(&u->path_scratch, '\0')) {
            break;
        }
        path_offs[batch] = off;
        path_lens[batch] = cp_len;
        req_names[batch] = name;
        req_sizes[batch] = entries[i].file_size;
        batch++;
    }
    if (batch == 0) {
        return;
    }

    uint32_t tail = atomic_load_explicit(u->sq_tail, memory_order_relaxed);
    for (uint32_t i = 0; i < batch; ++i) {
        uint32_t slot = i;

        // SQE 0: OPENAT into fixed file slot (slot + 1). Do NOT pass O_CLOEXEC with direct fds!
        struct io_uring_sqe *s0 = &u->sqes[tail & u->sq_mask];
        memset(s0, 0, sizeof(*s0));
        s0->opcode = IORING_OP_OPENAT;
        s0->flags = IOSQE_IO_LINK;
        s0->fd = dirfd;
        s0->addr = (uint64_t)(uintptr_t)req_names[i];
        s0->open_flags = (uint32_t)O_RDONLY;
        s0->file_index = slot + 1u;
        s0->user_data = ((uint64_t)i << 2) | 0ULL;
        u->sq_array[tail & u->sq_mask] = tail & u->sq_mask;
        tail++;

        // SQE 1: READ from fixed file slot into demand-paged 256 KiB slot buffer
        struct io_uring_sqe *s1 = &u->sqes[tail & u->sq_mask];
        memset(s1, 0, sizeof(*s1));
        s1->opcode = IORING_OP_READ;
        s1->flags = IOSQE_FIXED_FILE | IOSQE_IO_HARDLINK;
        s1->fd = (int32_t)slot;
        s1->addr = (uint64_t)(uintptr_t)(u->buf_slab + (size_t)i * CT_URING_BUF_SIZE);
        s1->len = (uint32_t)CT_URING_BUF_SIZE;
        s1->off = 0;
        s1->user_data = ((uint64_t)i << 2) | 1ULL;
        u->sq_array[tail & u->sq_mask] = tail & u->sq_mask;
        tail++;

        // SQE 2: CLOSE fixed file slot (slot + 1)
        struct io_uring_sqe *s2 = &u->sqes[tail & u->sq_mask];
        memset(s2, 0, sizeof(*s2));
        s2->opcode = IORING_OP_CLOSE;
        s2->flags = 0;
        s2->fd = 0;
        s2->file_index = slot + 1u;
        s2->user_data = ((uint64_t)i << 2) | 2ULL;
        u->sq_array[tail & u->sq_mask] = tail & u->sq_mask;
        tail++;
    }
    atomic_store_explicit(u->sq_tail, tail, memory_order_release);

    uint32_t total_ops = batch * 3u;
    uint32_t pending_submit = total_ops;
    uint32_t completed = 0;
    int32_t open_res[CT_URING_BATCH];
    int32_t read_res[CT_URING_BATCH];
    for (uint32_t i = 0; i < batch; ++i) {
        open_res[i] = -EIO;
        read_res[i] = -EIO;
    }

    bool ring_broken = false;
    while (completed < total_ops) {
        uint32_t need = total_ops - completed;
        long ret = syscall(__NR_io_uring_enter, (unsigned int)u->fd, pending_submit, need,
                           (unsigned int)IORING_ENTER_GETEVENTS, (const void *)nullptr, (size_t)0);
        if (ret < 0) {
            if (errno == EINTR) continue;
            ring_broken = true;
            break;
        }
        if ((uint32_t)ret >= pending_submit) {
            pending_submit = 0;
        } else {
            pending_submit -= (uint32_t)ret;
        }

        uint32_t cq_head = atomic_load_explicit(u->cq_head, memory_order_relaxed);
        uint32_t cq_tail = atomic_load_explicit(u->cq_tail, memory_order_acquire);
        while (cq_head != cq_tail) {
            const struct io_uring_cqe *cqe = &u->cqes[cq_head & u->cq_mask];
            uint64_t ud = cqe->user_data;
            uint32_t idx = (uint32_t)(ud >> 2);
            uint32_t stage = (uint32_t)(ud & 3u);
            if (idx < batch) {
                if (stage == 0u) {
                    open_res[idx] = cqe->res;
                } else if (stage == 1u) {
                    read_res[idx] = cqe->res;
                }
            }
            cq_head++;
            completed++;
        }
        atomic_store_explicit(u->cq_head, cq_head, memory_order_release);
    }

    if (AG_UNLIKELY(!ring_broken && open_res[0] == -EINVAL)) {
        ring_broken = true;
        atomic_store_explicit(&w->pool->uring_disabled, 1, memory_order_relaxed);
    }

    if (AG_UNLIKELY(ring_broken)) {
        for (uint32_t i = 0; i < batch; ++i) {
            int fd = openat(dirfd, req_names[i], O_RDONLY | O_CLOEXEC);
            if (fd >= 0) {
                scan_single_fd(w, fd, req_sizes[i], u->path_scratch.data + path_offs[i],
                               path_lens[i]);
                close(fd);
            }
        }
        ct_uring_destroy(u);
        u->state = CT_URING_FAILED;
        return;
    }

    for (uint32_t i = 0; i < batch; ++i) {
        const char *full_path = u->path_scratch.data + path_offs[i];
        size_t full_len = path_lens[i];
        if (AG_LIKELY(open_res[i] == 0 && read_res[i] >= 0 &&
                      (size_t)read_res[i] < CT_URING_BUF_SIZE)) {
            if (read_res[i] > 0) {
                const char *fbuf = u->buf_slab + (size_t)i * CT_URING_BUF_SIZE;
                scan_in_memory_buf(w, fbuf, (size_t)read_res[i], full_path, full_len);
            }
        } else if (open_res[i] == -ENOENT || open_res[i] == -EACCES || open_res[i] == -EISDIR ||
                   open_res[i] == -ELOOP) {
            continue;
        } else {
            int fd = openat(dirfd, req_names[i], O_RDONLY | O_CLOEXEC);
            if (fd >= 0) {
                scan_single_fd(w, fd, req_sizes[i], full_path, full_len);
                close(fd);
            }
        }
    }
}
#endif

static void scan_dir_files_slice(ct_worker_t *w, int dirfd, const char *dir_path,
                                 size_t dir_path_len, bool root_is_dot, bool trailing_slash,
                                 const char *names_base, const ct_reg_entry_t *entries,
                                 size_t count) {
#if defined(__linux__) && CT_USE_IO_URING
    size_t pos = 0;
    while (pos < count) {
        size_t take = count - pos;
        if (take > CT_URING_BATCH) take = CT_URING_BATCH;
        ct_uring_scan_chunk(w, dirfd, dir_path, dir_path_len, root_is_dot, trailing_slash,
                            names_base, entries + pos, take);
        pos += take;
    }
#else
    char child_path[PATH_MAX];
    for (size_t i = 0; i < count; ++i) {
        const ct_reg_entry_t *fe = &entries[i];
        const char *name = names_base + fe->name_off;
        size_t cp_len = format_child_path(child_path, sizeof(child_path), dir_path, dir_path_len,
                                          root_is_dot, trailing_slash, name, fe->name_len);
        if (cp_len == 0) continue;
        int fd = openat(dirfd, name, O_RDONLY | O_CLOEXEC);
        if (fd >= 0) {
            scan_single_fd(w, fd, fe->file_size, child_path, cp_len);
            close(fd);
        }
    }
#endif
}

static bool worker_push_local(ct_worker_t *w, ct_task_t task) {
    if (w->local_len == w->local_cap) {
        size_t ncap = w->local_cap == 0 ? 32 : w->local_cap * 2;
        ct_task_t *ns = (ct_task_t *)realloc(w->local_stack, ncap * sizeof(ct_task_t));
        if (ns == nullptr) return false;
        w->local_stack = ns;
        w->local_cap = ncap;
    }
    w->local_stack[w->local_len++] = task;
    return true;
}

static void worker_process_file_batch(ct_worker_t *w, ct_file_batch_t *batch) {
    constexpr size_t CHUNK = 16;
    for (;;) {
        size_t start = atomic_fetch_add_explicit(&batch->next_idx, CHUNK, memory_order_relaxed);
        if (start >= batch->count) {
            break;
        }
        size_t stop = start + CHUNK;
        if (stop > batch->count) stop = batch->count;
        scan_dir_files_slice(w, batch->dirfd, batch->dir_path, batch->dir_path_len,
                             batch->root_is_dot, batch->trailing_slash, batch->names,
                             batch->files + start, stop - start);
    }
    file_batch_release(batch);
}

static const ct_ignore_node_t *pool_load_gitignore(ct_work_pool_t *pool, int dirfd,
                                                   const char *rel_path, size_t rel_len,
                                                   const ct_ignore_node_t *parent,
                                                   ag_buf_t *scratch_buf) {
    int fd = openat(dirfd, ".gitignore", O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return parent;
    }
    scratch_buf->len = 0;
    bool ok = ag_read_all_fd(fd, scratch_buf);
    close(fd);
    if (!ok || scratch_buf->len == 0) {
        return parent;
    }

    ct_ignore_node_t *node = (ct_ignore_node_t *)calloc(1, sizeof(ct_ignore_node_t));
    if (node == nullptr) {
        return parent;
    }
    if (!ct_glob_list_parse_gitignore(&node->list, scratch_buf->data, scratch_buf->len) ||
        node->list.len == 0) {
        ct_glob_list_destroy(&node->list);
        free(node);
        return parent;
    }
    node->prefix = (char *)malloc(rel_len + 1);
    if (node->prefix == nullptr) {
        ct_glob_list_destroy(&node->list);
        free(node);
        return parent;
    }
    if (rel_len > 0) memcpy(node->prefix, rel_path, rel_len);
    node->prefix[rel_len] = '\0';
    node->prefix_len = rel_len;
    node->parent = parent;

    pthread_mutex_lock(&pool->mu);
    node->alloc_next = pool->ignore_alloc_head;
    pool->ignore_alloc_head = node;
    pthread_mutex_unlock(&pool->mu);
    return node;
}

static bool read_fd_into_buf(int fd, int64_t known_size, ag_buf_t *buf) {
    buf->len = 0;
    if (known_size == 0) {
        return true;
    }
    if (known_size > (int64_t)CT_MAX_FILE_SIZE) {
        return false;
    }
    if (known_size > 0) {
        size_t want = (size_t)known_size;
        if (!ag_buf_reserve(buf, want)) {
            return false;
        }
        size_t total = 0;
        while (total < want) {
            ssize_t n = read(fd, buf->data + total, want - total);
            if (n < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (n == 0) break;
            total += (size_t)n;
        }
        buf->len = total;
        buf->data[total] = '\0';
        return true;
    }

    // Unknown size (Linux or direct file path): fstat once or stream into reusable buf
    struct stat st;
    if (fstat(fd, &st) == 0 && S_ISREG(st.st_mode)) {
        if (st.st_size == 0) {
            return true;
        }
        if ((size_t)st.st_size > CT_MAX_FILE_SIZE) {
            return false;
        }
        size_t want = (size_t)st.st_size;
        if (!ag_buf_reserve(buf, want)) {
            return false;
        }
        size_t total = 0;
        while (total < want) {
            ssize_t n = read(fd, buf->data + total, want - total);
            if (n < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (n == 0) break;
            total += (size_t)n;
        }
        buf->len = total;
        buf->data[total] = '\0';
        return true;
    }
    return ag_read_all_fd(fd, buf);
}

static void scan_single_fd(ct_worker_t *w, int fd, int64_t known_size,
                           const char *full_path, size_t full_len) {
    if (!read_fd_into_buf(fd, known_size, &w->file_buf) || w->file_buf.len == 0) {
        return;
    }

    size_t prev_findings = w->results.len;
    ag_buf_t *fixed_ptr = w->pool->opts->write_changes ? &w->fixed_buf : nullptr;
    (void)ct_scan_buffer(w->pool->cfg, w->pool->opts, w->re_scratch,
                         full_path, full_len,
                         w->file_buf.data, w->file_buf.len,
                         &w->results, fixed_ptr);

    if (w->pool->opts->write_changes && w->results.len > prev_findings) {
        struct stat st;
        if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) ||
            !write_file_atomic(full_path, w->fixed_buf.data, w->fixed_buf.len, st.st_mode)) {
            w->results.write_error = true;
        }
    }
}

static bool worker_push_dirent(ct_worker_t *w, size_t *count, const char *name, size_t nlen,
                               bool is_dir, bool is_reg, int64_t fsize) {
    if (*count == w->dir_items_cap) {
        size_t ncap = w->dir_items_cap == 0 ? 128 : w->dir_items_cap * 2;
        ct_dirent_item_t *ni = (ct_dirent_item_t *)realloc(w->dir_items,
                                                           ncap * sizeof(ct_dirent_item_t));
        if (ni == nullptr) return false;
        w->dir_items = ni;
        w->dir_items_cap = ncap;
    }
    size_t off = w->dir_names.len;
    if (!ag_buf_append(&w->dir_names, name, nlen) || !ag_buf_append_ch(&w->dir_names, '\0')) {
        return false;
    }
    w->dir_items[(*count)++] = (ct_dirent_item_t){
        .name_off = off,
        .name_len = (uint16_t)nlen,
        .is_dir = is_dir,
        .is_reg = is_reg,
        .file_size = fsize,
    };
    return true;
}

static void worker_process_dir(ct_worker_t *w, const ct_task_t *task) {
    const char *dir_path = task->u.dir.path;
    size_t dir_path_len = task->u.dir.path_len;
    const char *dir_rel = task->u.dir.rel_path;
    size_t dir_rel_len = task->u.dir.rel_len;

    int dirfd = open(dir_path, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dirfd < 0) {
        return;
    }

    w->dir_names.len = 0;
    size_t entry_count = 0;
    bool has_gitignore = false;

#if defined(__APPLE__)
    struct attrlist al;
    memset(&al, 0, sizeof(al));
    al.bitmapcount = ATTR_BIT_MAP_COUNT;
    al.commonattr = ATTR_CMN_RETURNED_ATTRS | ATTR_CMN_NAME | ATTR_CMN_OBJTYPE;
    al.fileattr = ATTR_FILE_DATALENGTH;

    if (w->bulk_buf == nullptr) {
        w->bulk_buf_cap = 65536;
        w->bulk_buf = (unsigned char *)malloc(w->bulk_buf_cap);
        if (w->bulk_buf == nullptr) {
            close(dirfd);
            return;
        }
    }

    for (;;) {
        int nret = getattrlistbulk(dirfd, &al, w->bulk_buf, w->bulk_buf_cap, 0);
        if (nret <= 0) {
            break;
        }
        const unsigned char *ptr = w->bulk_buf;
        for (int i = 0; i < nret; ++i) {
            uint32_t rec_len = 0;
            memcpy(&rec_len, ptr, sizeof(rec_len));
            if (rec_len < sizeof(uint32_t) + sizeof(attribute_set_t)) {
                break;
            }
            const unsigned char *cur = ptr + sizeof(uint32_t);
            attribute_set_t ret_attrs;
            memcpy(&ret_attrs, cur, sizeof(ret_attrs));
            cur += sizeof(ret_attrs);

            const char *name = nullptr;
            size_t nlen = 0;
            if (ret_attrs.commonattr & ATTR_CMN_NAME) {
                attrreference_t nref;
                memcpy(&nref, cur, sizeof(nref));
                name = (const char *)(cur + nref.attr_dataoffset);
                nlen = strnlen(name, nref.attr_length);
                cur += sizeof(nref);
            }
            fsobj_type_t otype = VNON;
            if (ret_attrs.commonattr & ATTR_CMN_OBJTYPE) {
                memcpy(&otype, cur, sizeof(otype));
                cur += sizeof(otype);
            }
            int64_t fsize = -1;
            if (ret_attrs.fileattr & ATTR_FILE_DATALENGTH) {
                off_t dl = 0;
                memcpy(&dl, cur, sizeof(dl));
                fsize = (int64_t)dl;
            }

            ptr += rec_len;

            if (name == nullptr || nlen == 0 || nlen > 1024) continue;
            if (name[0] == '.' && (nlen == 1 || (nlen == 2 && name[1] == '.'))) continue;

            if (otype == VREG && nlen == 10 && memcmp(name, ".gitignore", 10) == 0) {
                has_gitignore = true;
            }
            if (otype == VDIR || otype == VREG) {
                if (!worker_push_dirent(w, &entry_count, name, nlen,
                                        otype == VDIR, otype == VREG, fsize)) {
                    break;
                }
            }
        }
    }
#elif defined(__linux__)
    if (w->dir_buf == nullptr) {
        w->dir_buf_cap = 32768;
        w->dir_buf = (char *)malloc(w->dir_buf_cap);
        if (w->dir_buf == nullptr) {
            close(dirfd);
            return;
        }
    }
    for (;;) {
        long nread = syscall(SYS_getdents64, dirfd, w->dir_buf, w->dir_buf_cap);
        if (nread <= 0) {
            if (nread < 0 && errno == EINTR) continue;
            break;
        }
        for (long bpos = 0; bpos < nread;) {
            const struct ct_linux_dirent64 *d =
                (const struct ct_linux_dirent64 *)(const void *)(w->dir_buf + bpos);
            bpos += d->d_reclen;
            const char *name = d->d_name;
            size_t nlen = strlen(name);
            if (nlen == 0 || nlen > 1024) continue;
            if (name[0] == '.' && (nlen == 1 || (nlen == 2 && name[1] == '.'))) continue;

            bool is_dir = false;
            bool is_reg = false;
            if (d->d_type == DT_DIR) {
                is_dir = true;
            } else if (d->d_type == DT_REG) {
                is_reg = true;
            } else if (d->d_type == DT_UNKNOWN) {
                struct stat st;
                if (fstatat(dirfd, name, &st, AT_SYMLINK_NOFOLLOW) == 0) {
                    is_dir = S_ISDIR(st.st_mode);
                    is_reg = S_ISREG(st.st_mode);
                }
            }
            if (is_reg && nlen == 10 && memcmp(name, ".gitignore", 10) == 0) {
                has_gitignore = true;
            }
            if (is_dir || is_reg) {
                if (!worker_push_dirent(w, &entry_count, name, nlen, is_dir, is_reg, -1)) {
                    break;
                }
            }
        }
    }
#else
    int dup_fd = dup(dirfd);
    DIR *dp = dup_fd >= 0 ? fdopendir(dup_fd) : nullptr;
    if (dp != nullptr) {
        struct dirent *de = nullptr;
        while ((de = readdir(dp)) != nullptr) {
            const char *name = de->d_name;
            size_t nlen = strlen(name);
            if (nlen == 0 || nlen > 1024) continue;
            if (name[0] == '.' && (nlen == 1 || (nlen == 2 && name[1] == '.'))) continue;

            bool is_dir = false;
            bool is_reg = false;
            if (de->d_type == DT_DIR) {
                is_dir = true;
            } else if (de->d_type == DT_REG) {
                is_reg = true;
            } else if (de->d_type == DT_UNKNOWN) {
                struct stat st;
                if (fstatat(dirfd, name, &st, AT_SYMLINK_NOFOLLOW) == 0) {
                    is_dir = S_ISDIR(st.st_mode);
                    is_reg = S_ISREG(st.st_mode);
                }
            }
            if (is_reg && nlen == 10 && memcmp(name, ".gitignore", 10) == 0) {
                has_gitignore = true;
            }
            if (is_dir || is_reg) {
                if (!worker_push_dirent(w, &entry_count, name, nlen, is_dir, is_reg, -1)) {
                    break;
                }
            }
        }
        closedir(dp);
    } else if (dup_fd >= 0) {
        close(dup_fd);
    }
#endif

    const ct_ignore_node_t *cur_ignore = task->u.dir.ignore;
    if (has_gitignore && !w->pool->opts->no_ignore) {
        cur_ignore = pool_load_gitignore(w->pool, dirfd, dir_rel, dir_rel_len,
                                         task->u.dir.ignore, &w->file_buf);
    }

    char child_path[PATH_MAX];
    char child_rel[PATH_MAX];
    bool root_is_dot = (dir_path_len == 1 && dir_path[0] == '.');
    bool trailing_slash = (dir_path_len > 0 && dir_path[dir_path_len - 1] == '/');

    // First pass: collect kept subdirs (pushed in one batch) and kept regular files
    ct_task_t dir_stack[32];
    ct_task_t *dir_tasks = dir_stack;
    size_t dir_tasks_len = 0;
    size_t dir_tasks_cap = 32;

    size_t reg_indices_stack[64];
    size_t *reg_indices = reg_indices_stack;
    size_t reg_count = 0;
    size_t reg_cap = 64;

    for (size_t i = 0; i < entry_count; ++i) {
        const ct_dirent_item_t *it = &w->dir_items[i];
        const char *name = w->dir_names.data + it->name_off;
        size_t nlen = it->name_len;

        size_t cr_len = 0;
        if (dir_rel_len == 0) {
            if (nlen >= sizeof(child_rel)) continue;
            memcpy(child_rel, name, nlen + 1);
            cr_len = nlen;
        } else {
            if (dir_rel_len + 1 + nlen >= sizeof(child_rel)) continue;
            memcpy(child_rel, dir_rel, dir_rel_len);
            child_rel[dir_rel_len] = '/';
            memcpy(child_rel + dir_rel_len + 1, name, nlen + 1);
            cr_len = dir_rel_len + 1 + nlen;
        }

        if (should_skip_entry(w->pool->cfg, w->pool->opts, cur_ignore,
                              child_rel, cr_len, name, nlen, it->is_dir)) {
            continue;
        }

        if (it->is_dir) {
            size_t cp_len = 0;
            if (root_is_dot) {
                if (2 + nlen >= sizeof(child_path)) continue;
                child_path[0] = '.';
                child_path[1] = '/';
                memcpy(child_path + 2, name, nlen + 1);
                cp_len = 2 + nlen;
            } else if (trailing_slash) {
                if (dir_path_len + nlen >= sizeof(child_path)) continue;
                memcpy(child_path, dir_path, dir_path_len);
                memcpy(child_path + dir_path_len, name, nlen + 1);
                cp_len = dir_path_len + nlen;
            } else {
                if (dir_path_len + 1 + nlen >= sizeof(child_path)) continue;
                memcpy(child_path, dir_path, dir_path_len);
                child_path[dir_path_len] = '/';
                memcpy(child_path + dir_path_len + 1, name, nlen + 1);
                cp_len = dir_path_len + 1 + nlen;
            }
            char *pdup = (char *)malloc(cp_len + 1);
            char *rdup = (char *)malloc(cr_len + 1);
            if (pdup == nullptr || rdup == nullptr) {
                free(pdup);
                free(rdup);
                continue;
            }
            memcpy(pdup, child_path, cp_len + 1);
            memcpy(rdup, child_rel, cr_len + 1);
            if (dir_tasks_len == dir_tasks_cap) {
                size_t ncap = dir_tasks_cap * 2;
                ct_task_t *nt = (ct_task_t *)malloc(ncap * sizeof(ct_task_t));
                if (nt == nullptr) {
                    free(pdup);
                    free(rdup);
                    continue;
                }
                memcpy(nt, dir_tasks, dir_tasks_len * sizeof(ct_task_t));
                if (dir_tasks != dir_stack) free(dir_tasks);
                dir_tasks = nt;
                dir_tasks_cap = ncap;
            }
            dir_tasks[dir_tasks_len++] = (ct_task_t){
                .kind = CT_TASK_DIR,
                .u.dir = {
                    .path = pdup,
                    .path_len = cp_len,
                    .rel_path = rdup,
                    .rel_len = cr_len,
                    .ignore = cur_ignore,
                },
            };
        } else if (it->is_reg) {
            if (it->file_size == 0 || it->file_size > (int64_t)CT_MAX_FILE_SIZE) {
                continue;
            }
            if (reg_count == reg_cap) {
                size_t ncap = reg_cap * 2;
                size_t *nr = (size_t *)malloc(ncap * sizeof(size_t));
                if (nr == nullptr) continue;
                memcpy(nr, reg_indices, reg_count * sizeof(size_t));
                if (reg_indices != reg_indices_stack) free(reg_indices);
                reg_indices = nr;
                reg_cap = ncap;
            }
            reg_indices[reg_count++] = i;
        }
    }

    if (dir_tasks_len > 0) {
        if (w->pool->nthreads <= 1) {
            // Single-threaded: keep all subdirectories on local stack (zero mutex locks)
            for (size_t i = dir_tasks_len; i > 0; --i) {
                if (!worker_push_local(w, dir_tasks[i - 1])) {
                    free(dir_tasks[i - 1].u.dir.path);
                    free(dir_tasks[i - 1].u.dir.rel_path);
                }
            }
        } else if (dir_tasks_len == 1) {
            // Single child subdir: inline DFS continuation (zero mutex locks!)
            if (!worker_push_local(w, dir_tasks[0])) {
                if (!pool_push_tasks(w->pool, dir_tasks, 1)) {
                    free(dir_tasks[0].u.dir.path);
                    free(dir_tasks[0].u.dir.rel_path);
                }
            }
        } else {
            // Keep first subdir locally and push remaining subdirs in one batch lock grab
            size_t push_start = 0;
            if (worker_push_local(w, dir_tasks[0])) {
                push_start = 1;
            }
            size_t n_push = dir_tasks_len - push_start;
            if (n_push > 0 && !pool_push_tasks(w->pool, dir_tasks + push_start, n_push)) {
                for (size_t i = push_start; i < dir_tasks_len; ++i) {
                    free(dir_tasks[i].u.dir.path);
                    free(dir_tasks[i].u.dir.rel_path);
                }
            }
        }
    }
    if (dir_tasks != dir_stack) free(dir_tasks);

    // Share a directory's regular files via atomic chunk-stealing when there are fewer
    // queued directories than worker threads (e.g., flat directory or tail straggler)
    // so all cores stay busy without APFS dirfd lock contention on deep multi-dir trees.
    if (w->pool->nthreads > 1 && reg_count > 32 && w->local_len == 0 &&
        atomic_load_explicit(&w->pool->queued_count, memory_order_relaxed) <
            (size_t)w->pool->nthreads) {
        void *batch_raw = nullptr;
        ct_file_batch_t *batch = nullptr;
        if (posix_memalign(&batch_raw, AG_CACHE_LINE, sizeof(ct_file_batch_t)) == 0 &&
            batch_raw != nullptr) {
            memset(batch_raw, 0, sizeof(ct_file_batch_t));
            batch = (ct_file_batch_t *)batch_raw;
        }
        if (batch != nullptr) {
            char *dp_copy = (char *)malloc(dir_path_len + 1);
            char *names_copy = (char *)malloc(w->dir_names.len + 1);
            ct_reg_entry_t *files = (ct_reg_entry_t *)malloc(reg_count * sizeof(ct_reg_entry_t));
            if (dp_copy != nullptr && names_copy != nullptr && files != nullptr) {
                memcpy(dp_copy, dir_path, dir_path_len + 1);
                memcpy(names_copy, w->dir_names.data, w->dir_names.len);
                names_copy[w->dir_names.len] = '\0';
                for (size_t k = 0; k < reg_count; ++k) {
                    const ct_dirent_item_t *it = &w->dir_items[reg_indices[k]];
                    files[k] = (ct_reg_entry_t){
                        .name_off = it->name_off,
                        .name_len = it->name_len,
                        .file_size = it->file_size,
                    };
                }
                size_t chunks = (reg_count + 15) / 16;
                size_t helpers = chunks > 1 ? chunks - 1 : 0;
                if (helpers > (size_t)(w->pool->nthreads - 1)) {
                    helpers = (size_t)(w->pool->nthreads - 1);
                }
                batch->dirfd = dirfd;
                batch->dir_path = dp_copy;
                batch->dir_path_len = dir_path_len;
                batch->root_is_dot = root_is_dot;
                batch->trailing_slash = trailing_slash;
                batch->names = names_copy;
                batch->files = files;
                batch->count = reg_count;
                atomic_init(&batch->next_idx, 0);
                atomic_init(&batch->refs, (int)(1 + helpers));

                if (helpers > 0) {
                    ct_task_t htasks[64];
                    size_t hcap = helpers < 64 ? helpers : 64;
                    for (size_t h = 0; h < hcap; ++h) {
                        htasks[h].kind = CT_TASK_BATCH;
                        htasks[h].u.batch = batch;
                    }
                    if (!pool_push_tasks(w->pool, htasks, hcap)) {
                        atomic_fetch_sub_explicit(&batch->refs, (int)hcap, memory_order_relaxed);
                    }
                }
                if (reg_indices != reg_indices_stack) free(reg_indices);
                worker_process_file_batch(w, batch);
                return; // batch owns and closes dirfd
            }
            free(dp_copy);
            free(names_copy);
            free(files);
            free(batch);
        }
    }

    // Inline fast path (uses io_uring 32-file batching on Linux, openat+read on macOS/BSD)
    if (reg_count > 0) {
        ct_reg_entry_t reg_stack[64];
        ct_reg_entry_t *entries = reg_stack;
        if (reg_count > 64) {
            entries = (ct_reg_entry_t *)malloc(reg_count * sizeof(ct_reg_entry_t));
        }
        if (entries != nullptr) {
            for (size_t k = 0; k < reg_count; ++k) {
                const ct_dirent_item_t *it = &w->dir_items[reg_indices[k]];
                entries[k] = (ct_reg_entry_t){
                    .name_off = it->name_off,
                    .name_len = it->name_len,
                    .file_size = it->file_size,
                };
            }
            scan_dir_files_slice(w, dirfd, dir_path, dir_path_len, root_is_dot, trailing_slash,
                                 w->dir_names.data, entries, reg_count);
            if (entries != reg_stack) free(entries);
        }
    }

    if (reg_indices != reg_indices_stack) free(reg_indices);
    close(dirfd);
}

static void *worker_thread_main(void *arg) {
    ct_worker_t *w = (ct_worker_t *)arg;
    ct_work_pool_t *pool = w->pool;
    size_t completed_global = 0;

    for (;;) {
        ct_task_t task;
        if (w->local_len > 0) {
            task = w->local_stack[--w->local_len];
        } else {
            pthread_mutex_lock(&pool->mu);
            if (completed_global > 0) {
                pool->active -= completed_global;
                completed_global = 0;
                if (pool->active == 0 && pool->q_head == pool->q_tail) {
                    pool->done = true;
                    pthread_cond_broadcast(&pool->cv);
                    pthread_mutex_unlock(&pool->mu);
                    break;
                }
            }
            while (pool->q_head == pool->q_tail && !pool->done) {
                pthread_cond_wait(&pool->cv, &pool->mu);
            }
            if (pool->q_head == pool->q_tail && pool->done) {
                pthread_mutex_unlock(&pool->mu);
                break;
            }
            size_t avail = pool->q_tail - pool->q_head;
            size_t take = 1;
            if (pool->nthreads > 1 && avail > (size_t)pool->nthreads) {
                take = avail / (size_t)pool->nthreads;
                if (take > 8) take = 8;
            }
            task = pool->queue[pool->q_head & (pool->q_cap - 1)];
            pool->q_head++;
            size_t popped = 1;
            while (popped < take && pool->q_head < pool->q_tail) {
                ct_task_t next = pool->queue[pool->q_head & (pool->q_cap - 1)];
                if (next.kind != CT_TASK_DIR) {
                    break;
                }
                if (!worker_push_local(w, next)) {
                    break;
                }
                pool->q_head++;
                popped++;
            }
            completed_global = popped;
            atomic_store_explicit(&pool->queued_count, pool->q_tail - pool->q_head,
                                  memory_order_relaxed);
            pthread_mutex_unlock(&pool->mu);
        }

        if (task.kind == CT_TASK_DIR) {
            worker_process_dir(w, &task);
            free(task.u.dir.path);
            free(task.u.dir.rel_path);
        } else {
            worker_process_file_batch(w, task.u.batch);
        }
    }
    return nullptr;
}

static void worker_init(ct_worker_t *w, ct_work_pool_t *pool) {
    memset(w, 0, sizeof(*w));
    w->pool = pool;
    ct_results_init(&w->results);
    w->re_scratch = ct_regex_scratch_create(pool->cfg);
    ag_buf_init(&w->file_buf);
    ag_buf_init(&w->fixed_buf);
    ag_buf_init(&w->dir_names);
    (void)ag_buf_reserve(&w->file_buf, 65536);
#if defined(__linux__) && CT_USE_IO_URING
    w->uring.fd = -1;
    ag_buf_init(&w->uring.path_scratch);
#endif
}

static void worker_destroy(ct_worker_t *w) {
    ct_results_destroy(&w->results);
    ct_regex_scratch_destroy(w->re_scratch);
    ag_buf_destroy(&w->file_buf);
    ag_buf_destroy(&w->fixed_buf);
    ag_buf_destroy(&w->dir_names);
    free(w->dir_items);
    free(w->local_stack);
#if defined(__APPLE__)
    free(w->bulk_buf);
#elif defined(__linux__)
    free(w->dir_buf);
#if CT_USE_IO_URING
    ct_uring_destroy(&w->uring);
#endif
#endif
}

static bool merge_worker_results(ct_results_t *dst, const ct_results_t *src) {
    if (src->write_error) {
        dst->write_error = true;
    }
    if (src->diff_buf.len > 0) {
        if (!ag_buf_append(&dst->diff_buf, src->diff_buf.data, src->diff_buf.len)) {
            return false;
        }
    }
    for (size_t i = 0; i < src->len; ++i) {
        const ct_finding_t *f = &src->items[i];
        if (!results_push(dst, f->path, f->path_len, f->line_num, f->col_num, f->byte_offset,
                          f->file_offset, f->typo, f->typo_len, f->correction, f->corr_len)) {
            return false;
        }
    }
    return true;
}

static int resolve_thread_count(int requested) {
    if (requested > 0) {
        return requested > 64 ? 64 : requested;
    }
#if defined(__APPLE__)
    // Pin worker count to P-core count on Apple Silicon to maximize throughput and avoid APFS lock thrash.
    int pcores = 0;
    size_t sz = sizeof(pcores);
    if (sysctlbyname("hw.perflevel0.logicalcpu", &pcores, &sz, nullptr, 0) == 0 && pcores > 0) {
        if (pcores > 8) pcores = 8;
        return pcores;
    }
#endif
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpu <= 1) return 1;
    return ncpu > 12 ? 12 : (int)ncpu;
}

bool ct_scan_paths(const ct_config_t *cfg, const ct_opts_t *opts,
                   const char *const *paths, size_t path_count,
                   ct_results_t *res) {
#if defined(__APPLE__)
    (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif
    ct_work_pool_t pool;
    memset(&pool, 0, sizeof(pool));
    pool.cfg = cfg;
    pool.opts = opts;
    pool.nthreads = resolve_thread_count(opts->threads);
#if defined(__linux__) && CT_USE_IO_URING
    {
        const char *no_uring = getenv("CTYPOS_NO_IO_URING");
        if (no_uring != nullptr && no_uring[0] != '\0' && strcmp(no_uring, "0") != 0) {
            atomic_init(&pool.uring_disabled, 1);
        } else {
            atomic_init(&pool.uring_disabled, 0);
        }
    }
#endif
    pthread_mutex_init(&pool.mu, nullptr);
    pthread_cond_init(&pool.cv, nullptr);

    ct_worker_t main_worker;
    worker_init(&main_worker, &pool);

    size_t queued_dirs = 0;
    for (size_t i = 0; i < path_count; ++i) {
        const char *p = paths[i];
        size_t plen = strlen(p);
        if (plen == 1 && p[0] == '-') {
            const char *disp_path =
                (opts->stdin_filename != nullptr && opts->stdin_filename[0] != '\0')
                    ? opts->stdin_filename
                    : "-";
            size_t disp_len = strlen(disp_path);
            bool excluded = false;
            if (opts->stdin_filename != nullptr && opts->stdin_filename[0] != '\0' &&
                cfg->excludes.len > 0) {
                const char *rel = disp_path;
                size_t rel_len = disp_len;
                if (rel[0] == '/') {
                    char cwd[PATH_MAX];
                    if (getcwd(cwd, sizeof(cwd)) != nullptr) {
                        size_t cwd_len = strlen(cwd);
                        if (cwd_len > 0 && rel_len > cwd_len &&
                            memcmp(rel, cwd, cwd_len) == 0 && rel[cwd_len] == '/') {
                            rel += cwd_len + 1;
                            rel_len -= cwd_len + 1;
                        }
                    }
                }
                while (rel_len >= 2 && rel[0] == '.' && rel[1] == '/') {
                    rel += 2;
                    rel_len -= 2;
                }
                const char *slash = strrchr(rel, '/');
                const char *base = (slash != nullptr) ? slash + 1 : rel;
                size_t base_len =
                    (slash != nullptr) ? (size_t)((rel + rel_len) - base) : rel_len;
                excluded = ct_glob_list_is_excluded(&cfg->excludes, rel, rel_len,
                                                    base, base_len, false);
            }
            main_worker.file_buf.len = 0;
            if (!excluded && ag_read_all_fd(STDIN_FILENO, &main_worker.file_buf)) {
                (void)ct_scan_buffer(cfg, opts, main_worker.re_scratch,
                                     disp_path, disp_len,
                                     main_worker.file_buf.data, main_worker.file_buf.len,
                                     &main_worker.results, nullptr);
            }
            continue;
        }

        struct stat st;
        if (opts->write_changes) {
            struct stat lst;
            if (lstat(p, &lst) != 0) {
                fprintf(stderr, "ctypos: cannot access '%s': %s\n", p, strerror(errno));
                continue;
            }
            if (S_ISLNK(lst.st_mode)) {
                fprintf(stderr, "ctypos: refusing to overwrite symlink '%s'\n", p);
                main_worker.results.write_error = true;
                continue;
            }
            st = lst;
        } else if (stat(p, &st) != 0) {
            fprintf(stderr, "ctypos: cannot access '%s': %s\n", p, strerror(errno));
            continue;
        }

        if (S_ISDIR(st.st_mode)) {
            if (pool_push_dir(&pool, p, plen, "", 0, nullptr)) {
                queued_dirs++;
            }
        } else if (S_ISREG(st.st_mode)) {
            int open_flags = O_RDONLY | O_NONBLOCK | O_CLOEXEC;
            if (opts->write_changes) {
                open_flags |= O_NOFOLLOW;
            }
            int fd = open(p, open_flags);
            if (fd >= 0) {
                struct stat fst;
                if (fstat(fd, &fst) == 0 && S_ISREG(fst.st_mode)) {
                    scan_single_fd(&main_worker, fd, (int64_t)fst.st_size, p, plen);
                } else if (opts->write_changes) {
                    main_worker.results.write_error = true;
                }
                close(fd);
            } else if (opts->write_changes) {
                main_worker.results.write_error = true;
            }
        }
    }

    if (queued_dirs > 0) {
        int nthreads = pool.nthreads;
        if (nthreads <= 1) {
            (void)worker_thread_main(&main_worker);
        } else {
            int bg_count = nthreads - 1;
            size_t alloc_sz = ((size_t)bg_count * sizeof(ct_worker_t) + AG_CACHE_LINE - 1) &
                              ~((size_t)AG_CACHE_LINE - 1);
            ct_worker_t *workers = (ct_worker_t *)aligned_alloc(AG_CACHE_LINE, alloc_sz);
            pthread_t *tids = (pthread_t *)calloc((size_t)bg_count, sizeof(pthread_t));
            if (workers == nullptr || tids == nullptr) {
                free(workers);
                free(tids);
                (void)worker_thread_main(&main_worker);
            } else {
                memset(workers, 0, alloc_sz);
                pthread_attr_t attr;
                pthread_attr_init(&attr);
#if defined(__APPLE__)
                (void)pthread_attr_set_qos_class_np(&attr, QOS_CLASS_USER_INITIATED, 0);
#endif
                int started = 0;
                for (int t = 0; t < bg_count; ++t) {
                    worker_init(&workers[t], &pool);
                    if (pthread_create(&tids[t], &attr, worker_thread_main, &workers[t]) == 0) {
                        started++;
                    } else {
                        worker_destroy(&workers[t]);
                        break;
                    }
                }
                pthread_attr_destroy(&attr);
                // Main thread participates as worker 0 immediately!
                (void)worker_thread_main(&main_worker);
                for (int t = 0; t < started; ++t) {
                    pthread_join(tids[t], nullptr);
                    (void)merge_worker_results(&main_worker.results, &workers[t].results);
                    worker_destroy(&workers[t]);
                }
                free(workers);
                free(tids);
            }
        }
    }

    (void)merge_worker_results(res, &main_worker.results);
    worker_destroy(&main_worker);

    // Free pool resources after all workers joined
    for (size_t i = pool.q_head; i < pool.q_tail; ++i) {
        ct_task_t *tk = &pool.queue[i & (pool.q_cap - 1)];
        if (tk->kind == CT_TASK_DIR) {
            free(tk->u.dir.path);
            free(tk->u.dir.rel_path);
        } else if (tk->u.batch != nullptr) {
            file_batch_release(tk->u.batch);
        }
    }
    free(pool.queue);
    ct_ignore_node_t *ig = pool.ignore_alloc_head;
    while (ig != nullptr) {
        ct_ignore_node_t *next = ig->alloc_next;
        ct_glob_list_destroy(&ig->list);
        free(ig->prefix);
        free(ig);
        ig = next;
    }
    pthread_cond_destroy(&pool.cv);
    pthread_mutex_destroy(&pool.mu);

    // Deterministic output order (O(K log K) on findings count K)
    ct_results_sort(res);
    return true;
}

// ============================================================================
// Output formatting (long / brief / json / sarif / diff)
// ============================================================================

static bool format_sarif(const ct_results_t *res, ag_buf_t *out) {
    if (!ag_buf_append_str(
            out,
            "{\"$schema\":\"https://json.schemastore.org/sarif-2.1.0.json\","
            "\"version\":\"2.1.0\","
            "\"runs\":[{\"tool\":{\"driver\":{\"name\":\"ctypos\",\"version\":") ||
        !ag_buf_append_json_str(out, AGENTIC_VERSION, strlen(AGENTIC_VERSION)) ||
        !ag_buf_append_str(
            out,
            ",\"rules\":[{\"id\":\"typo\","
            "\"shortDescription\":{\"text\":\"Possible spelling mistake\"},"
            "\"defaultConfiguration\":{\"level\":\"warning\"}}]}},"
            "\"results\":[")) {
        return false;
    }

    ag_buf_t msg;
    ag_buf_init(&msg);
    for (size_t i = 0; i < res->len; ++i) {
        const ct_finding_t *f = &res->items[i];
        if (i > 0 && !ag_buf_append_ch(out, ',')) {
            ag_buf_destroy(&msg);
            return false;
        }
        msg.len = 0;
        if (!ag_buf_append_ch(&msg, '`') ||
            !ag_buf_append(&msg, f->typo, f->typo_len) ||
            !ag_buf_append_str(&msg, "` should be `") ||
            !ag_buf_append(&msg, f->correction, f->corr_len) ||
            !ag_buf_append_ch(&msg, '`')) {
            ag_buf_destroy(&msg);
            return false;
        }
        uint64_t end_col = (uint64_t)f->col_num + (uint64_t)f->typo_len;
        if (!ag_buf_append_str(out, "{\"ruleId\":\"typo\",\"level\":\"warning\","
                                    "\"message\":{\"text\":") ||
            !ag_buf_append_json_str(out, msg.data, msg.len) ||
            !ag_buf_append_str(out, "},\"locations\":[{\"physicalLocation\":{"
                                    "\"artifactLocation\":{\"uri\":") ||
            !ag_buf_append_json_str(out, f->path, f->path_len) ||
            !ag_buf_append_str(out, "},\"region\":{\"startLine\":") ||
            !ag_buf_append_u64(out, f->line_num) ||
            !ag_buf_append_str(out, ",\"startColumn\":") ||
            !ag_buf_append_u64(out, f->col_num) ||
            !ag_buf_append_str(out, ",\"endColumn\":") ||
            !ag_buf_append_u64(out, end_col) ||
            !ag_buf_append_str(out, "}}}]")) {
            ag_buf_destroy(&msg);
            return false;
        }
        if (!ag_buf_append_ch(out, '}')) {
            ag_buf_destroy(&msg);
            return false;
        }
    }
    ag_buf_destroy(&msg);
    return ag_buf_append_str(out, "]}]}\n");
}

bool ct_format_results(const ct_results_t *res, const ct_opts_t *opts, ag_buf_t *out) {
    if (opts->diff_mode) {
        if (res->diff_buf.len > 0) {
            return ag_buf_append(out, res->diff_buf.data, res->diff_buf.len);
        }
        return true;
    }
    if (opts->format == CT_FMT_SILENT) {
        return true;
    }
    if (opts->format == CT_FMT_SARIF) {
        return format_sarif(res, out);
    }

    bool use_color = opts->use_color || (opts->color == CT_COLOR_ALWAYS);
    if (opts->color == CT_COLOR_NEVER) {
        use_color = false;
    }

    for (size_t i = 0; i < res->len; ++i) {
        const ct_finding_t *f = &res->items[i];
        switch (opts->format) {
            case CT_FMT_LONG:
                if (use_color) {
                    if (!ag_buf_append_str(out, "\x1b[1;31merror\x1b[0m: `\x1b[31m") ||
                        !ag_buf_append(out, f->typo, f->typo_len) ||
                        !ag_buf_append_str(out, "\x1b[0m` should be `\x1b[32m") ||
                        !ag_buf_append(out, f->correction, f->corr_len) ||
                        !ag_buf_append_str(out, "\x1b[0m`\n  --> \x1b[1;36m") ||
                        !ag_buf_append(out, f->path, f->path_len) ||
                        !ag_buf_append_ch(out, ':') ||
                        !ag_buf_append_u64(out, f->line_num) ||
                        !ag_buf_append_ch(out, ':') ||
                        !ag_buf_append_u64(out, f->col_num) ||
                        !ag_buf_append_str(out, "\x1b[0m\n")) {
                        return false;
                    }
                } else {
                    if (!ag_buf_append_str(out, "error: `") ||
                        !ag_buf_append(out, f->typo, f->typo_len) ||
                        !ag_buf_append_str(out, "` should be `") ||
                        !ag_buf_append(out, f->correction, f->corr_len) ||
                        !ag_buf_append_str(out, "`\n  --> ") ||
                        !ag_buf_append(out, f->path, f->path_len) ||
                        !ag_buf_append_ch(out, ':') ||
                        !ag_buf_append_u64(out, f->line_num) ||
                        !ag_buf_append_ch(out, ':') ||
                        !ag_buf_append_u64(out, f->col_num) ||
                        !ag_buf_append_ch(out, '\n')) {
                        return false;
                    }
                }
                break;

            case CT_FMT_BRIEF:
                if (use_color) {
                    if (!ag_buf_append_str(out, "\x1b[1;36m") ||
                        !ag_buf_append(out, f->path, f->path_len) ||
                        !ag_buf_append_ch(out, ':') ||
                        !ag_buf_append_u64(out, f->line_num) ||
                        !ag_buf_append_ch(out, ':') ||
                        !ag_buf_append_u64(out, f->col_num) ||
                        !ag_buf_append_str(out, "\x1b[0m: \x1b[1;31merror\x1b[0m: `\x1b[31m") ||
                        !ag_buf_append(out, f->typo, f->typo_len) ||
                        !ag_buf_append_str(out, "\x1b[0m` should be `\x1b[32m") ||
                        !ag_buf_append(out, f->correction, f->corr_len) ||
                        !ag_buf_append_str(out, "\x1b[0m`\n")) {
                        return false;
                    }
                } else {
                    if (!ag_buf_append(out, f->path, f->path_len) ||
                        !ag_buf_append_ch(out, ':') ||
                        !ag_buf_append_u64(out, f->line_num) ||
                        !ag_buf_append_ch(out, ':') ||
                        !ag_buf_append_u64(out, f->col_num) ||
                        !ag_buf_append_str(out, ": error: `") ||
                        !ag_buf_append(out, f->typo, f->typo_len) ||
                        !ag_buf_append_str(out, "` should be `") ||
                        !ag_buf_append(out, f->correction, f->corr_len) ||
                        !ag_buf_append_str(out, "`\n")) {
                        return false;
                    }
                }
                break;

            case CT_FMT_JSON:
                if (!ag_buf_append_str(out, "{\"type\":\"typo\",\"path\":") ||
                    !ag_buf_append_json_str(out, f->path, f->path_len) ||
                    !ag_buf_append_str(out, ",\"line_num\":") ||
                    !ag_buf_append_u64(out, f->line_num) ||
                    !ag_buf_append_str(out, ",\"byte_offset\":") ||
                    !ag_buf_append_u64(out, f->byte_offset) ||
                    !ag_buf_append_str(out, ",\"typo\":") ||
                    !ag_buf_append_json_str(out, f->typo, f->typo_len) ||
                    !ag_buf_append_str(out, ",\"corrections\":[") ||
                    !ag_buf_append_json_str(out, f->correction, f->corr_len) ||
                    !ag_buf_append_str(out, "]}\n")) {
                    return false;
                }
                break;

            case CT_FMT_SARIF:
            case CT_FMT_SILENT:
                break;
        }
    }
    return true;
}
