#include "cyq.h"

#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif

#if defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__x86_64__)
#include <immintrin.h>

#if defined(__AVX512F__) && defined(__AVX512BW__)
#define CYQ_X86_STATIC_AVX512 1
#define CYQ_TARGET_AVX512
#elif defined(__AVX2__)
#define CYQ_X86_STATIC_AVX2 1
#define CYQ_TARGET_AVX2
#else
#define CYQ_X86_DISPATCH 1
#define CYQ_TARGET_AVX2 __attribute__((target("avx2,popcnt"), noinline))
#define CYQ_TARGET_AVX512 __attribute__((target("avx512f,avx512bw,popcnt"), noinline))

enum : uint32_t {
    CYQ_X86_INIT = 1u << 0,
    CYQ_X86_AVX2 = 1u << 1,
    CYQ_X86_AVX512BW = 1u << 2,
};

static _Atomic uint32_t g_cyq_x86_caps = 0;

static inline void cyq_cpuid(uint32_t leaf, uint32_t subleaf, uint32_t *eax, uint32_t *ebx,
                             uint32_t *ecx, uint32_t *edx) {
    __asm__ volatile("cpuid"
                     : "=a"(*eax), "=b"(*ebx), "=c"(*ecx), "=d"(*edx)
                     : "a"(leaf), "c"(subleaf));
}

static inline uint64_t cyq_xgetbv0(void) {
    uint32_t eax = 0;
    uint32_t edx = 0;
    __asm__ volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0u));
    return ((uint64_t)edx << 32) | eax;
}

static uint32_t cyq_x86_detect_caps(void) {
    uint32_t c = atomic_load_explicit(&g_cyq_x86_caps, memory_order_relaxed);
    if (AG_LIKELY(c != 0)) {
        return c;
    }
    uint32_t caps = CYQ_X86_INIT;
    uint32_t eax = 0, ebx = 0, ecx = 0, edx = 0;
    cyq_cpuid(0, 0, &eax, &ebx, &ecx, &edx);
    if (eax >= 7) {
        cyq_cpuid(1, 0, &eax, &ebx, &ecx, &edx);
        bool popcnt = (ecx & (1u << 23)) != 0;
        bool osxsave = (ecx & (1u << 27)) != 0;
        bool avx = (ecx & (1u << 28)) != 0;
        if (popcnt && osxsave && avx) {
            uint64_t xcr0 = cyq_xgetbv0();
            bool ymm_ok = (xcr0 & 0x6ULL) == 0x6ULL;
            bool zmm_ok = (xcr0 & 0xE6ULL) == 0xE6ULL;
            cyq_cpuid(7, 0, &eax, &ebx, &ecx, &edx);
            if (ymm_ok && (ebx & (1u << 5))) {
                caps |= CYQ_X86_AVX2;
            }
            if (zmm_ok && (ebx & (1u << 16)) && (ebx & (1u << 30))) {
                caps |= CYQ_X86_AVX512BW;
            }
        }
    }
    atomic_store_explicit(&g_cyq_x86_caps, caps, memory_order_relaxed);
    return caps;
}
#endif
#endif

// ============================================================================
// SIMD Line & Indentation Scanners (NEON / AVX-512BW / AVX2 / SSE2 / Scalar)
// ============================================================================

AG_INLINE bool fp_is_ws_eol(const char *p, const char *end) {
    if (p >= end) return true;
    char c = *p;
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

AG_INLINE bool fp_at_marker_col0(const char *p, const char *end, const char m[3]) {
    return (p + 3 <= end) && p[0] == m[0] && p[1] == m[1] && p[2] == m[2] &&
           fp_is_ws_eol(p + 3, end);
}

#if defined(__x86_64__)

#if defined(CYQ_X86_DISPATCH)
static const char *fp_find_nl_sse2(const char *p, const char *end) {
    const __m128i v_nl = _mm_set1_epi8('\n');
    while ((size_t)(end - p) >= 16u) {
        uint32_t m = (uint32_t)_mm_movemask_epi8(
            _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)p), v_nl));
        if (m != 0) {
            return p + (unsigned)__builtin_ctz(m);
        }
        p += 16;
    }
    while (p < end && *p != '\n') p++;
    return p;
}

static const char *fp_skip_indented_col0_sse2(const char *p, const char *end) {
    const __m128i v_nl = _mm_set1_epi8('\n');
    const __m128i v_sp = _mm_set1_epi8(' ');
    const __m128i v_cr = _mm_set1_epi8('\r');
    const __m128i v_hash = _mm_set1_epi8('#');
    while ((size_t)(end - p) >= 17u) {
        __m128i v0 = _mm_loadu_si128((const __m128i *)p);
        __m128i v1 = _mm_loadu_si128((const __m128i *)(p + 1));
        __m128i is_eol = _mm_or_si128(_mm_cmpeq_epi8(v0, v_nl), _mm_cmpeq_epi8(v0, v_cr));
        __m128i skip = _mm_or_si128(_mm_or_si128(_mm_cmpeq_epi8(v1, v_sp),
                                                 _mm_cmpeq_epi8(v1, v_nl)),
                                    _mm_or_si128(_mm_cmpeq_epi8(v1, v_cr),
                                                 _mm_cmpeq_epi8(v1, v_hash)));
        uint32_t mask = (uint32_t)_mm_movemask_epi8(_mm_andnot_si128(skip, is_eol));
        if (AG_UNLIKELY(mask != 0)) {
            return p + (unsigned)__builtin_ctz(mask) + 1;
        }
        p += 16;
    }
    while (p < end) {
        while (p < end && *p != '\n' && *p != '\r') p++;
        if (p >= end) return end;
        if (*p == '\r' && p + 1 < end && p[1] == '\n') p += 2;
        else p++;
        if (p >= end) return end;
        char c = *p;
        if (c != ' ' && c != '\n' && c != '\r' && c != '#') {
            return p;
        }
    }
    return end;
}

static const char *fp_find_next_doc_marker_sse2(const char *p, const char *end) {
    const __m128i v_nl = _mm_set1_epi8('\n');
    const __m128i v_cr = _mm_set1_epi8('\r');
    const __m128i v_dash = _mm_set1_epi8('-');
    const __m128i v_dot = _mm_set1_epi8('.');
    while ((size_t)(end - p) >= 17u) {
        __m128i v0 = _mm_loadu_si128((const __m128i *)p);
        __m128i v1 = _mm_loadu_si128((const __m128i *)(p + 1));
        __m128i is_eol = _mm_or_si128(_mm_cmpeq_epi8(v0, v_nl), _mm_cmpeq_epi8(v0, v_cr));
        __m128i is_mk = _mm_or_si128(_mm_cmpeq_epi8(v1, v_dash), _mm_cmpeq_epi8(v1, v_dot));
        uint32_t mask = (uint32_t)_mm_movemask_epi8(_mm_and_si128(is_eol, is_mk));
        while (AG_UNLIKELY(mask != 0)) {
            unsigned idx = (unsigned)__builtin_ctz(mask);
            const char *cand = p + idx + 1;
            if ((size_t)(end - cand) >= 3u) {
                char c = *cand;
                if ((c == '-' && fp_at_marker_col0(cand, end, "---")) ||
                    (c == '.' && fp_at_marker_col0(cand, end, "..."))) {
                    return cand;
                }
            }
            mask &= mask - 1u;
        }
        p += 16;
    }
    while (p < end) {
        while (p < end && *p != '\n' && *p != '\r') p++;
        if (p >= end) return end;
        if (*p == '\r' && p + 1 < end && p[1] == '\n') p += 2;
        else p++;
        if ((size_t)(end - p) >= 3u) {
            char c = *p;
            if ((c == '-' && fp_at_marker_col0(p, end, "---")) ||
                (c == '.' && fp_at_marker_col0(p, end, "..."))) {
                return p;
            }
        }
    }
    return end;
}
#endif

#if defined(CYQ_X86_DISPATCH) || defined(CYQ_X86_STATIC_AVX2)
CYQ_TARGET_AVX2 static const char *fp_find_nl_avx2(const char *p, const char *end) {
    const __m256i v_nl = _mm256_set1_epi8('\n');
    while ((size_t)(end - p) >= 32u) {
        uint32_t m = (uint32_t)_mm256_movemask_epi8(
            _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)p), v_nl));
        if (m != 0) {
            return p + (unsigned)__builtin_ctz(m);
        }
        p += 32;
    }
    while (p < end && *p != '\n') p++;
    return p;
}

CYQ_TARGET_AVX2 static const char *fp_skip_indented_col0_avx2(const char *p, const char *end) {
    const __m256i v_nl = _mm256_set1_epi8('\n');
    const __m256i v_sp = _mm256_set1_epi8(' ');
    const __m256i v_cr = _mm256_set1_epi8('\r');
    const __m256i v_hash = _mm256_set1_epi8('#');
    while ((size_t)(end - p) >= 33u) {
        __m256i v0 = _mm256_loadu_si256((const __m256i *)p);
        __m256i v1 = _mm256_loadu_si256((const __m256i *)(p + 1));
        __m256i is_eol = _mm256_or_si256(_mm256_cmpeq_epi8(v0, v_nl), _mm256_cmpeq_epi8(v0, v_cr));
        __m256i skip = _mm256_or_si256(_mm256_or_si256(_mm256_cmpeq_epi8(v1, v_sp),
                                                       _mm256_cmpeq_epi8(v1, v_nl)),
                                       _mm256_or_si256(_mm256_cmpeq_epi8(v1, v_cr),
                                                       _mm256_cmpeq_epi8(v1, v_hash)));
        uint32_t mask = (uint32_t)_mm256_movemask_epi8(_mm256_andnot_si256(skip, is_eol));
        if (AG_UNLIKELY(mask != 0)) {
            return p + (unsigned)__builtin_ctz(mask) + 1;
        }
        p += 32;
    }
    while (p < end) {
        while (p < end && *p != '\n' && *p != '\r') p++;
        if (p >= end) return end;
        if (*p == '\r' && p + 1 < end && p[1] == '\n') p += 2;
        else p++;
        if (p >= end) return end;
        char c = *p;
        if (c != ' ' && c != '\n' && c != '\r' && c != '#') {
            return p;
        }
    }
    return end;
}

CYQ_TARGET_AVX2 static const char *fp_find_next_doc_marker_avx2(const char *p, const char *end) {
    const __m256i v_nl = _mm256_set1_epi8('\n');
    const __m256i v_cr = _mm256_set1_epi8('\r');
    const __m256i v_dash = _mm256_set1_epi8('-');
    const __m256i v_dot = _mm256_set1_epi8('.');
    while ((size_t)(end - p) >= 33u) {
        __m256i v0 = _mm256_loadu_si256((const __m256i *)p);
        __m256i v1 = _mm256_loadu_si256((const __m256i *)(p + 1));
        __m256i is_eol = _mm256_or_si256(_mm256_cmpeq_epi8(v0, v_nl), _mm256_cmpeq_epi8(v0, v_cr));
        __m256i is_mk = _mm256_or_si256(_mm256_cmpeq_epi8(v1, v_dash),
                                        _mm256_cmpeq_epi8(v1, v_dot));
        uint32_t mask = (uint32_t)_mm256_movemask_epi8(_mm256_and_si256(is_eol, is_mk));
        while (AG_UNLIKELY(mask != 0)) {
            unsigned idx = (unsigned)__builtin_ctz(mask);
            const char *cand = p + idx + 1;
            if ((size_t)(end - cand) >= 3u) {
                char c = *cand;
                if ((c == '-' && fp_at_marker_col0(cand, end, "---")) ||
                    (c == '.' && fp_at_marker_col0(cand, end, "..."))) {
                    return cand;
                }
            }
            mask &= mask - 1u;
        }
        p += 32;
    }
    while (p < end) {
        while (p < end && *p != '\n' && *p != '\r') p++;
        if (p >= end) return end;
        if (*p == '\r' && p + 1 < end && p[1] == '\n') p += 2;
        else p++;
        if ((size_t)(end - p) >= 3u) {
            char c = *p;
            if ((c == '-' && fp_at_marker_col0(p, end, "---")) ||
                (c == '.' && fp_at_marker_col0(p, end, "..."))) {
                return p;
            }
        }
    }
    return end;
}
#endif

#if defined(CYQ_X86_DISPATCH) || defined(CYQ_X86_STATIC_AVX512)
CYQ_TARGET_AVX512 static const char *fp_find_nl_avx512(const char *p, const char *end) {
    const __m512i v_nl = _mm512_set1_epi8('\n');
    while ((size_t)(end - p) >= 64u) {
        uint64_t m = (uint64_t)_mm512_cmpeq_epi8_mask(_mm512_loadu_si512((const void *)p), v_nl);
        if (m != 0ULL) {
            return p + (unsigned)__builtin_ctzll(m);
        }
        p += 64;
    }
    while (p < end && *p != '\n') p++;
    return p;
}

CYQ_TARGET_AVX512 static const char *fp_skip_indented_col0_avx512(const char *p, const char *end) {
    const __m512i v_nl = _mm512_set1_epi8('\n');
    const __m512i v_sp = _mm512_set1_epi8(' ');
    const __m512i v_cr = _mm512_set1_epi8('\r');
    const __m512i v_hash = _mm512_set1_epi8('#');
    while ((size_t)(end - p) >= 65u) {
        __m512i v0 = _mm512_loadu_si512((const void *)p);
        __m512i v1 = _mm512_loadu_si512((const void *)(p + 1));
        uint64_t is_eol = (uint64_t)_mm512_cmpeq_epi8_mask(v0, v_nl) |
                          (uint64_t)_mm512_cmpeq_epi8_mask(v0, v_cr);
        if (is_eol != 0ULL) {
            uint64_t skip = (uint64_t)_mm512_cmpeq_epi8_mask(v1, v_sp) |
                            (uint64_t)_mm512_cmpeq_epi8_mask(v1, v_nl) |
                            (uint64_t)_mm512_cmpeq_epi8_mask(v1, v_cr) |
                            (uint64_t)_mm512_cmpeq_epi8_mask(v1, v_hash);
            uint64_t hit = is_eol & ~skip;
            if (AG_UNLIKELY(hit != 0ULL)) {
                return p + (unsigned)__builtin_ctzll(hit) + 1;
            }
        }
        p += 64;
    }
    while (p < end) {
        while (p < end && *p != '\n' && *p != '\r') p++;
        if (p >= end) return end;
        if (*p == '\r' && p + 1 < end && p[1] == '\n') p += 2;
        else p++;
        if (p >= end) return end;
        char c = *p;
        if (c != ' ' && c != '\n' && c != '\r' && c != '#') {
            return p;
        }
    }
    return end;
}

CYQ_TARGET_AVX512 static const char *fp_find_next_doc_marker_avx512(const char *p,
                                                                    const char *end) {
    const __m512i v_nl = _mm512_set1_epi8('\n');
    const __m512i v_cr = _mm512_set1_epi8('\r');
    const __m512i v_dash = _mm512_set1_epi8('-');
    const __m512i v_dot = _mm512_set1_epi8('.');
    while ((size_t)(end - p) >= 65u) {
        __m512i v0 = _mm512_loadu_si512((const void *)p);
        __m512i v1 = _mm512_loadu_si512((const void *)(p + 1));
        uint64_t is_eol = (uint64_t)_mm512_cmpeq_epi8_mask(v0, v_nl) |
                          (uint64_t)_mm512_cmpeq_epi8_mask(v0, v_cr);
        if (is_eol != 0ULL) {
            uint64_t is_mk = (uint64_t)_mm512_cmpeq_epi8_mask(v1, v_dash) |
                             (uint64_t)_mm512_cmpeq_epi8_mask(v1, v_dot);
            uint64_t mask = is_eol & is_mk;
            while (AG_UNLIKELY(mask != 0ULL)) {
                unsigned idx = (unsigned)__builtin_ctzll(mask);
                const char *cand = p + idx + 1;
                if ((size_t)(end - cand) >= 3u) {
                    char c = *cand;
                    if ((c == '-' && fp_at_marker_col0(cand, end, "---")) ||
                        (c == '.' && fp_at_marker_col0(cand, end, "..."))) {
                        return cand;
                    }
                }
                mask &= mask - 1ULL;
            }
        }
        p += 64;
    }
    while (p < end) {
        while (p < end && *p != '\n' && *p != '\r') p++;
        if (p >= end) return end;
        if (*p == '\r' && p + 1 < end && p[1] == '\n') p += 2;
        else p++;
        if ((size_t)(end - p) >= 3u) {
            char c = *p;
            if ((c == '-' && fp_at_marker_col0(p, end, "---")) ||
                (c == '.' && fp_at_marker_col0(p, end, "..."))) {
                return p;
            }
        }
    }
    return end;
}
#endif

#endif // defined(__x86_64__)

AG_INLINE const char *fp_find_nl(const char *p, const char *end) {
    if (p >= end) return end;
#if defined(__x86_64__)
#if defined(CYQ_X86_STATIC_AVX512)
    return fp_find_nl_avx512(p, end);
#elif defined(CYQ_X86_STATIC_AVX2)
    return fp_find_nl_avx2(p, end);
#else
    size_t rem = (size_t)(end - p);
    if (rem >= 32) {
        uint32_t caps = cyq_x86_detect_caps();
        if (rem >= 64 && (caps & CYQ_X86_AVX512BW)) {
            return fp_find_nl_avx512(p, end);
        }
        if (caps & CYQ_X86_AVX2) {
            return fp_find_nl_avx2(p, end);
        }
    }
    return fp_find_nl_sse2(p, end);
#endif
#else
    const char *nl = ag_simd_memchr(p, (uint8_t)'\n', (size_t)(end - p));
    return nl != nullptr ? nl : end;
#endif
}

AG_INLINE const char *fp_next_line_start(const char *p, const char *end) {
    const char *nl = fp_find_nl(p, end);
    const char *cr = (nl > p) ? (const char *)memchr(p, '\r', (size_t)(nl - p)) : nullptr;
    if (AG_UNLIKELY(cr != nullptr)) {
        if (cr + 1 < end && cr[1] == '\n') return cr + 2;
        return cr + 1;
    }
    return nl < end ? nl + 1 : end;
}

// Verify that a skipped indented block [start, end) contains no multiline quoted string or
// multiline flow collection that could swallow a subsequent line at <= skip_indent.
static bool fp_skipped_lines_safe(const char *start, const char *end) {
    bool in_dq = false;
    bool in_sq = false;
    int flow_depth = 0;
    const char *p = start;
    bool line_start = true;
    while (p < end) {
        char c = *p;
        if (in_dq) {
            if (c == '\\') {
                p++;
                if (p >= end || *p == '\n' || *p == '\r') return false;
                p++;
                continue;
            }
            if (c == '"') {
                in_dq = false;
                p++;
                continue;
            }
            if (c == '\n' || c == '\r') return false;
            p++;
            continue;
        }
        if (in_sq) {
            if (c == '\'') {
                if (p + 1 < end && p[1] == '\'') {
                    p += 2;
                    continue;
                }
                in_sq = false;
                p++;
                continue;
            }
            if (c == '\n' || c == '\r') return false;
            p++;
            continue;
        }
        if (c == '\n' || c == '\r') {
            if (flow_depth != 0) return false;
            if (c == '\r' && p + 1 < end && p[1] == '\n') p += 2;
            else p++;
            line_start = true;
            continue;
        }
        if (c == '#' && (line_start || p[-1] == ' ' || p[-1] == '\t')) {
            if (flow_depth != 0) return false;
            p = fp_next_line_start(p, end);
            line_start = true;
            continue;
        }
        if (c == '"') {
            if (flow_depth > 0 || line_start) {
                in_dq = true;
            } else {
                unsigned char prev = (unsigned char)p[-1];
                bool alnum = (prev >= 'A' && prev <= 'Z') || (prev >= 'a' && prev <= 'z') ||
                             (prev >= '0' && prev <= '9');
                if (!alnum) in_dq = true;
            }
            line_start = false;
            p++;
            continue;
        }
        if (c == '\'') {
            if (flow_depth > 0 || line_start) {
                in_sq = true;
            } else {
                unsigned char prev = (unsigned char)p[-1];
                bool alnum = (prev >= 'A' && prev <= 'Z') || (prev >= 'a' && prev <= 'z') ||
                             (prev >= '0' && prev <= '9');
                if (!alnum) in_sq = true;
            }
            line_start = false;
            p++;
            continue;
        }
        if (c == '[' || c == '{') {
            flow_depth++;
        } else if (c == ']' || c == '}') {
            if (flow_depth <= 0) return false;
            flow_depth--;
        }
        line_start = false;
        p++;
    }
    return !in_dq && !in_sq && flow_depth == 0;
}

// Fast-skip from current position (at or inside a skipped line) to the start of
// the next column-0 line whose first byte is NOT ' ', '\n', '\r', or '#'.
// Uses branchless NEON / AVX-512BW / AVX2 / SSE2 next-byte filtering so indented
// blocks skip at full SIMD memory bandwidth without per-newline branches.
static const char *fp_skip_indented_col0(const char *p, const char *end) {
    if (p >= end) return end;
    // First advance to the start of the next line (handles LF, CRLF, and bare CR)
    p = fp_next_line_start(p, end);
    if (p >= end) return end;
    {
        char c = *p;
        if (c != ' ' && c != '\n' && c != '\r' && c != '#') {
            return p;
        }
    }

#if defined(__aarch64__)
    const uint8x16_t v_nl = vdupq_n_u8((uint8_t)'\n');
    const uint8x16_t v_sp = vdupq_n_u8((uint8_t)' ');
    const uint8x16_t v_cr = vdupq_n_u8((uint8_t)'\r');
    const uint8x16_t v_hash = vdupq_n_u8((uint8_t)'#');
    while ((size_t)(end - p) >= 33u) {
        uint8x16_t a0 = vld1q_u8((const uint8_t *)p);
        uint8x16_t a1 = vld1q_u8((const uint8_t *)(p + 1));
        uint8x16_t b0 = vld1q_u8((const uint8_t *)(p + 16));
        uint8x16_t b1 = vld1q_u8((const uint8_t *)(p + 17));
        uint8x16_t nl_a = vorrq_u8(vceqq_u8(a0, v_nl), vceqq_u8(a0, v_cr));
        uint8x16_t nl_b = vorrq_u8(vceqq_u8(b0, v_nl), vceqq_u8(b0, v_cr));
        uint8x16_t skip_a = vorrq_u8(vorrq_u8(vceqq_u8(a1, v_sp), vceqq_u8(a1, v_nl)),
                                     vorrq_u8(vceqq_u8(a1, v_cr), vceqq_u8(a1, v_hash)));
        uint8x16_t skip_b = vorrq_u8(vorrq_u8(vceqq_u8(b1, v_sp), vceqq_u8(b1, v_nl)),
                                     vorrq_u8(vceqq_u8(b1, v_cr), vceqq_u8(b1, v_hash)));
        uint8x16_t hit_a = vbicq_u8(nl_a, skip_a);
        uint8x16_t hit_b = vbicq_u8(nl_b, skip_b);
        if (AG_UNLIKELY(vmaxvq_u8(vorrq_u8(hit_a, hit_b)) != 0)) {
            uint8x8_t na = vshrn_n_u16(vreinterpretq_u16_u8(hit_a), 4);
            uint64_t ma = vget_lane_u64(vreinterpret_u64_u8(na), 0);
            if (ma != 0) {
                return p + ((unsigned)__builtin_ctzll(ma) >> 2) + 1;
            }
            uint8x8_t nb = vshrn_n_u16(vreinterpretq_u16_u8(hit_b), 4);
            uint64_t mb = vget_lane_u64(vreinterpret_u64_u8(nb), 0);
            return p + 16 + ((unsigned)__builtin_ctzll(mb) >> 2) + 1;
        }
        p += 32;
    }
    while ((size_t)(end - p) >= 17u) {
        uint8x16_t a0 = vld1q_u8((const uint8_t *)p);
        uint8x16_t a1 = vld1q_u8((const uint8_t *)(p + 1));
        uint8x16_t nl_a = vorrq_u8(vceqq_u8(a0, v_nl), vceqq_u8(a0, v_cr));
        uint8x16_t skip_a = vorrq_u8(vorrq_u8(vceqq_u8(a1, v_sp), vceqq_u8(a1, v_nl)),
                                     vorrq_u8(vceqq_u8(a1, v_cr), vceqq_u8(a1, v_hash)));
        uint8x16_t hit_a = vbicq_u8(nl_a, skip_a);
        uint8x8_t na = vshrn_n_u16(vreinterpretq_u16_u8(hit_a), 4);
        uint64_t ma = vget_lane_u64(vreinterpret_u64_u8(na), 0);
        if (AG_UNLIKELY(ma != 0)) {
            return p + ((unsigned)__builtin_ctzll(ma) >> 2) + 1;
        }
        p += 16;
    }
#elif defined(__x86_64__)
#if defined(CYQ_X86_STATIC_AVX512)
    return fp_skip_indented_col0_avx512(p, end);
#elif defined(CYQ_X86_STATIC_AVX2)
    return fp_skip_indented_col0_avx2(p, end);
#else
    uint32_t caps = cyq_x86_detect_caps();
    if ((size_t)(end - p) >= 65 && (caps & CYQ_X86_AVX512BW)) {
        return fp_skip_indented_col0_avx512(p, end);
    }
    if ((size_t)(end - p) >= 33 && (caps & CYQ_X86_AVX2)) {
        return fp_skip_indented_col0_avx2(p, end);
    }
    return fp_skip_indented_col0_sse2(p, end);
#endif
#endif

    while (p < end) {
        p = fp_next_line_start(p, end);
        if (p >= end) return end;
        char c = *p;
        if (c != ' ' && c != '\n' && c != '\r' && c != '#') {
            return p;
        }
    }
    return end;
}

// Find the next column-0 "---" or "..." marker starting strictly at or after `p`
// (caller ensures `p` is at start of a line).
static const char *fp_find_next_doc_marker(const char *p, const char *end) {
    if (p >= end) return end;
    if ((p[0] == '-' && fp_at_marker_col0(p, end, "---")) ||
        (p[0] == '.' && fp_at_marker_col0(p, end, "..."))) {
        return p;
    }

#if defined(__aarch64__)
    const uint8x16_t v_nl = vdupq_n_u8((uint8_t)'\n');
    const uint8x16_t v_cr = vdupq_n_u8((uint8_t)'\r');
    const uint8x16_t v_dash = vdupq_n_u8((uint8_t)'-');
    const uint8x16_t v_dot = vdupq_n_u8((uint8_t)'.');
    while ((size_t)(end - p) >= 33u) {
        uint8x16_t a0 = vld1q_u8((const uint8_t *)p);
        uint8x16_t a1 = vld1q_u8((const uint8_t *)(p + 1));
        uint8x16_t b0 = vld1q_u8((const uint8_t *)(p + 16));
        uint8x16_t b1 = vld1q_u8((const uint8_t *)(p + 17));
        uint8x16_t eol_a = vorrq_u8(vceqq_u8(a0, v_nl), vceqq_u8(a0, v_cr));
        uint8x16_t eol_b = vorrq_u8(vceqq_u8(b0, v_nl), vceqq_u8(b0, v_cr));
        uint8x16_t hit_a = vandq_u8(eol_a, vorrq_u8(vceqq_u8(a1, v_dash), vceqq_u8(a1, v_dot)));
        uint8x16_t hit_b = vandq_u8(eol_b, vorrq_u8(vceqq_u8(b1, v_dash), vceqq_u8(b1, v_dot)));
        if (AG_UNLIKELY(vmaxvq_u8(vorrq_u8(hit_a, hit_b)) != 0)) {
            uint8x8_t na = vshrn_n_u16(vreinterpretq_u16_u8(hit_a), 4);
            uint64_t ma = vget_lane_u64(vreinterpret_u64_u8(na), 0) & 0x8888888888888888ULL;
            while (ma != 0) {
                unsigned idx = (unsigned)__builtin_ctzll(ma) >> 2;
                const char *cand = p + idx + 1;
                if ((size_t)(end - cand) >= 3u) {
                    char c = *cand;
                    if ((c == '-' && fp_at_marker_col0(cand, end, "---")) ||
                        (c == '.' && fp_at_marker_col0(cand, end, "..."))) {
                        return cand;
                    }
                }
                ma &= ma - 1ULL;
            }
            uint8x8_t nb = vshrn_n_u16(vreinterpretq_u16_u8(hit_b), 4);
            uint64_t mb = vget_lane_u64(vreinterpret_u64_u8(nb), 0) & 0x8888888888888888ULL;
            while (mb != 0) {
                unsigned idx = (unsigned)__builtin_ctzll(mb) >> 2;
                const char *cand = p + 16 + idx + 1;
                if ((size_t)(end - cand) >= 3u) {
                    char c = *cand;
                    if ((c == '-' && fp_at_marker_col0(cand, end, "---")) ||
                        (c == '.' && fp_at_marker_col0(cand, end, "..."))) {
                        return cand;
                    }
                }
                mb &= mb - 1ULL;
            }
        }
        p += 32;
    }
    while ((size_t)(end - p) >= 17u) {
        uint8x16_t a0 = vld1q_u8((const uint8_t *)p);
        uint8x16_t a1 = vld1q_u8((const uint8_t *)(p + 1));
        uint8x16_t eol_a = vorrq_u8(vceqq_u8(a0, v_nl), vceqq_u8(a0, v_cr));
        uint8x16_t hit_a = vandq_u8(eol_a, vorrq_u8(vceqq_u8(a1, v_dash), vceqq_u8(a1, v_dot)));
        uint8x8_t na = vshrn_n_u16(vreinterpretq_u16_u8(hit_a), 4);
        uint64_t ma = vget_lane_u64(vreinterpret_u64_u8(na), 0) & 0x8888888888888888ULL;
        while (AG_UNLIKELY(ma != 0)) {
            unsigned idx = (unsigned)__builtin_ctzll(ma) >> 2;
            const char *cand = p + idx + 1;
            if ((size_t)(end - cand) >= 3u) {
                char c = *cand;
                if ((c == '-' && fp_at_marker_col0(cand, end, "---")) ||
                    (c == '.' && fp_at_marker_col0(cand, end, "..."))) {
                    return cand;
                }
            }
            ma &= ma - 1ULL;
        }
        p += 16;
    }
#elif defined(__x86_64__)
#if defined(CYQ_X86_STATIC_AVX512)
    return fp_find_next_doc_marker_avx512(p, end);
#elif defined(CYQ_X86_STATIC_AVX2)
    return fp_find_next_doc_marker_avx2(p, end);
#else
    uint32_t caps = cyq_x86_detect_caps();
    if ((size_t)(end - p) >= 65 && (caps & CYQ_X86_AVX512BW)) {
        return fp_find_next_doc_marker_avx512(p, end);
    }
    if ((size_t)(end - p) >= 33 && (caps & CYQ_X86_AVX2)) {
        return fp_find_next_doc_marker_avx2(p, end);
    }
    return fp_find_next_doc_marker_sse2(p, end);
#endif
#endif

    while (p < end) {
        p = fp_next_line_start(p, end);
        if ((size_t)(end - p) >= 3u) {
            char c = *p;
            if ((c == '-' && fp_at_marker_col0(p, end, "---")) ||
                (c == '.' && fp_at_marker_col0(p, end, "..."))) {
                return p;
            }
        }
    }
    return end;
}

// ============================================================================
// Fast YAML Document Splitter (exact parity with cyq_parse_yaml doc rules)
// ============================================================================

typedef struct {
    const char *raw_start; // full slice for DOM fallback (may include "--- inline")
    const char *raw_end;
    const char *body_start; // start of block body (after "---\n")
    const char *body_end;
    bool has_inline_doc_start;
    bool is_explicit_empty;
} fp_yaml_doc_t;

static const char *fp_skip_blank_comment_lines(const char *p, const char *end) {
    while (p < end) {
        const char *q = p;
        while (q < end && (*q == ' ' || *q == '\t')) q++;
        if (q >= end) return end;
        if (*q == '\r') {
            p = (q + 1 < end && q[1] == '\n') ? (q + 2) : (q + 1);
            continue;
        }
        if (*q == '\n') {
            p = q + 1;
            continue;
        }
        if (*q == '#') {
            p = fp_next_line_start(q, end);
            continue;
        }
        return p;
    }
    return end;
}

static bool fp_next_yaml_doc(const char **cursor, const char *end, fp_yaml_doc_t *doc) {
    const char *p = *cursor;
    for (;;) {
        p = fp_skip_blank_comment_lines(p, end);
        if (p >= end) {
            *cursor = end;
            return false;
        }
        // Skip %YAML / %TAG directives at col 0
        if (*p == '%') {
            p = fp_next_line_start(p, end);
            continue;
        }
        // Skip stray "..." markers
        if (*p == '.' && fp_at_marker_col0(p, end, "...")) {
            p = fp_next_line_start(p, end);
            continue;
        }
        break;
    }

    const char *raw_start = p;
    bool explicit_start = false;
    bool inline_start = false;
    const char *body_start = p;

    if (*p == '-' && fp_at_marker_col0(p, end, "---")) {
        explicit_start = true;
        const char *q = p + 3;
        while (q < end && (*q == ' ' || *q == '\t')) q++;
        if (q < end && *q != '#' && *q != '\r' && *q != '\n') {
            inline_start = true;
            // Advance to end of this line then find next marker
            const char *next_line = fp_next_line_start(q, end);
            const char *doc_end = fp_find_next_doc_marker(next_line, end);
            const char *after = doc_end;
            if (doc_end < end && *doc_end == '.' && fp_at_marker_col0(doc_end, end, "...")) {
                after = fp_next_line_start(doc_end, end);
            }
            doc->raw_start = raw_start;
            doc->raw_end = doc_end;
            doc->body_start = raw_start;
            doc->body_end = doc_end;
            doc->has_inline_doc_start = true;
            doc->is_explicit_empty = false;
            *cursor = after;
            return true;
        }
        body_start = fp_next_line_start(q, end);
    }

    const char *scan_start = fp_skip_blank_comment_lines(body_start, end);
    if (scan_start >= end) {
        if (explicit_start) {
            doc->raw_start = raw_start;
            doc->raw_end = end;
            doc->body_start = end;
            doc->body_end = end;
            doc->has_inline_doc_start = false;
            doc->is_explicit_empty = true;
            *cursor = end;
            return true;
        }
        *cursor = end;
        return false;
    }

    if ((*scan_start == '-' && fp_at_marker_col0(scan_start, end, "---")) ||
        (*scan_start == '.' && fp_at_marker_col0(scan_start, end, "..."))) {
        const char *after = scan_start;
        if (*scan_start == '.') {
            after = fp_next_line_start(scan_start, end);
        }
        if (explicit_start) {
            doc->raw_start = raw_start;
            doc->raw_end = scan_start;
            doc->body_start = scan_start;
            doc->body_end = scan_start;
            doc->has_inline_doc_start = false;
            doc->is_explicit_empty = true;
            *cursor = after;
            return true;
        }
        *cursor = after;
        return fp_next_yaml_doc(cursor, end, doc);
    }

    const char *doc_end = fp_find_next_doc_marker(scan_start, end);
    const char *after = doc_end;
    if (doc_end < end && *doc_end == '.' && fp_at_marker_col0(doc_end, end, "...")) {
        after = fp_next_line_start(doc_end, end);
    }

    doc->raw_start = raw_start;
    doc->raw_end = doc_end;
    doc->body_start = scan_start;
    doc->body_end = doc_end;
    doc->has_inline_doc_start = inline_start;
    doc->is_explicit_empty = false;
    *cursor = after;
    return true;
}

// ============================================================================
// Zero-DOM YAML Dotted-Path Extractor
// ============================================================================

typedef enum : uint8_t {
    FP_DOC_OK = 0,
    FP_DOC_FALLBACK = 1,
} fp_doc_res_t;

// Fast check for simple unquoted YAML output string (no quoting needed in YAML/raw)
static bool fp_is_simple_plain_yaml_str(const char *s, size_t len) {
    if (len == 0) return false;
    unsigned char c0 = (unsigned char)s[0];
    if (!((c0 >= 'A' && c0 <= 'Z') || (c0 >= 'a' && c0 <= 'z') || c0 == '_')) {
        return false;
    }
    // Check common YAML 1.1/1.2 keywords that yaml_needs_quoting quotes
    if ((len == 2 && (memcmp(s, "no", 2) == 0 || memcmp(s, "No", 2) == 0 ||
                      memcmp(s, "NO", 2) == 0 || memcmp(s, "on", 2) == 0 ||
                      memcmp(s, "On", 2) == 0 || memcmp(s, "ON", 2) == 0)) ||
        (len == 3 && (memcmp(s, "yes", 3) == 0 || memcmp(s, "Yes", 3) == 0 ||
                      memcmp(s, "YES", 3) == 0 || memcmp(s, "off", 3) == 0 ||
                      memcmp(s, "Off", 3) == 0 || memcmp(s, "OFF", 3) == 0)) ||
        (len == 4 && (memcmp(s, "null", 4) == 0 || memcmp(s, "Null", 4) == 0 ||
                      memcmp(s, "NULL", 4) == 0 || memcmp(s, "true", 4) == 0 ||
                      memcmp(s, "True", 4) == 0 || memcmp(s, "TRUE", 4) == 0)) ||
        (len == 5 && (memcmp(s, "false", 5) == 0 || memcmp(s, "False", 5) == 0 ||
                      memcmp(s, "FALSE", 5) == 0))) {
        return false;
    }
    if (s[len - 1] == ' ' || s[len - 1] == '\t') return false;
    for (size_t i = 0; i < len; ++i) {
        unsigned char c = (unsigned char)s[i];
        if (c < 0x20 || c == 0x7F) return false;
        if (c == ':' && (i + 1 == len || s[i + 1] == ' ' || s[i + 1] == '\t')) return false;
        if (c == '#' && i > 0 && (s[i - 1] == ' ' || s[i - 1] == '\t')) return false;
    }
    return true;
}

static bool fp_emit_scalar_fast(const cyq_val_t *v, const cyq_emit_opts_t *eo, bool need_sep,
                                ag_buf_t *out, cyq_err_t *err) {
    if (need_sep && (eo->format == CYQ_FMT_YAML || eo->format == CYQ_FMT_AUTO) &&
        !(eo->raw_output && (v->type == CYQ_STR || v->type == CYQ_DATETIME))) {
        if (!ag_buf_append(out, "---\n", 4)) return false;
    }
    if (v->type == CYQ_STR) {
        if (eo->raw_output ||
            ((eo->format == CYQ_FMT_YAML || eo->format == CYQ_FMT_AUTO ||
              eo->format == CYQ_FMT_TOML) &&
             fp_is_simple_plain_yaml_str(v->u.s.ptr, v->u.s.len))) {
            return ag_buf_append(out, v->u.s.ptr, v->u.s.len) && ag_buf_append_ch(out, '\n');
        }
    } else if (v->type == CYQ_INT && eo->format != CYQ_FMT_PROPS) {
        return ag_buf_append_i64(out, v->u.i) && ag_buf_append_ch(out, '\n');
    } else if (v->type == CYQ_BOOL && eo->format != CYQ_FMT_PROPS) {
        return ag_buf_append(out, v->u.b ? "true\n" : "false\n", v->u.b ? 5 : 6);
    } else if (v->type == CYQ_NULL && eo->format != CYQ_FMT_PROPS) {
        return ag_buf_append(out, "null\n", 5);
    }
    return cyq_emit_val(v, eo, out, err);
}

// Peek indentation of the next non-blank, non-comment line inside [p, end),
// stopping at column-0 "---" or "..." document markers.
// Returns -1 if none exists before doc/file end, -2 on tab indent.
static int fp_peek_next_indent_doc(const char *p, const char *end, bool *starts_seq) {
    *starts_seq = false;
    p = fp_skip_blank_comment_lines(p, end);
    if (p >= end) return -1;
    if ((*p == '-' && fp_at_marker_col0(p, end, "---")) ||
        (*p == '.' && fp_at_marker_col0(p, end, "..."))) {
        return -1;
    }
    int ind = 0;
    while (p < end && *p == ' ') {
        ind++;
        p++;
    }
    if (p < end && (*p == '\t' || *p == '\r')) return -2; // tab indent or bare CR -> bail
    if (p < end && *p == '-' && fp_is_ws_eol(p + 1, end)) {
        *starts_seq = true;
    }
    return ind;
}

// Single-pass zero-DOM extractor: scans from `body_start` directly until EOF or
// column-0 "---"/"..." marker, setting `*out_doc_end` to the exact end of this doc!
static fp_doc_res_t fp_yaml_extract_doc_single_pass(const char *body_start, const char *end,
                                                    const cyq_path_seg_t *segs, size_t nsegs,
                                                    cyq_val_t *out_val, const char **out_doc_end) {
    memset(out_val, 0, sizeof(*out_val));
    out_val->type = CYQ_NULL;

    if (body_start >= end) {
        *out_doc_end = end;
        return FP_DOC_OK;
    }

    int map_indent[16];
    int parent_indent[16];
    for (size_t i = 0; i < nsegs; ++i) {
        map_indent[i] = -1;
        parent_indent[i] = -1;
    }

    size_t depth = 0;
    int skip_indent = -1;
    int root_indent = -1;
    const char *p = body_start;

    while (p < end) {
        // Fast SIMD skip when skipping children of a non-matching col-0 key
        if (skip_indent == 0 && root_indent == 0) {
            const char *ind_start = fp_next_line_start(p, end);
            p = fp_skip_indented_col0(p, end);
            if (ind_start < p && !fp_skipped_lines_safe(ind_start, p)) {
                return FP_DOC_FALLBACK;
            }
            if (p >= end) break;
            skip_indent = -1;
            // Check document boundary right at col 0!
            if ((*p == '-' && fp_at_marker_col0(p, end, "---")) ||
                (*p == '.' && fp_at_marker_col0(p, end, "..."))) {
                *out_doc_end = p;
                return FP_DOC_OK;
            }
        }

        // Check document boundary at start of line (before counting spaces)
        if ((*p == '-' && fp_at_marker_col0(p, end, "---")) ||
            (*p == '.' && fp_at_marker_col0(p, end, "..."))) {
            *out_doc_end = p;
            return FP_DOC_OK;
        }

        // Count leading spaces
        int ind = 0;
        while (p < end && *p == ' ') {
            ind++;
            p++;
        }
        if (p >= end) break;
        char c = *p;
        if (c == '\r') {
            if (p + 1 < end && p[1] == '\n') {
                p += 2;
                continue;
            }
            return FP_DOC_FALLBACK;
        }
        if (c == '\n' || c == '#') {
            p = fp_next_line_start(p, end);
            continue;
        }
        if (c == '\t') {
            return FP_DOC_FALLBACK;
        }

        if (skip_indent >= 0) {
            if (ind > skip_indent) {
                const char *ls = p;
                p = fp_next_line_start(p, end);
                if (!fp_skipped_lines_safe(ls, p)) {
                    return FP_DOC_FALLBACK;
                }
                continue;
            }
            skip_indent = -1;
        }

        // Pop nested mapping levels whose block has ended
        while (depth > 0 && ind <= parent_indent[depth - 1]) {
            depth--;
        }

        if (root_indent < 0) {
            root_indent = ind;
            map_indent[0] = ind;
        } else if (map_indent[depth] < 0) {
            if (depth > 0 && ind <= parent_indent[depth - 1]) {
                continue;
            }
            map_indent[depth] = ind;
        } else if (ind != map_indent[depth]) {
            return FP_DOC_FALLBACK;
        }

        // Reject complex/flow/quoted/anchor/tag/sequence lines at active mapping level
        if (c == '-' || c == '?' || c == '[' || c == '{' || c == '&' || c == '!' || c == '*' ||
            c == '"' || c == '\'' || c == '|' || c == '>' || c == '%') {
            return FP_DOC_FALLBACK;
        }

        const char *line_end = fp_find_nl(p, end);
        const char *next_line = line_end < end ? line_end + 1 : end;
        const char *vis_end = line_end;
        if (vis_end > p && vis_end[-1] == '\r') {
            if (line_end >= end) return FP_DOC_FALLBACK;
            vis_end--;
        }
        if (memchr(p, '\r', (size_t)(vis_end - p)) != nullptr) {
            return FP_DOC_FALLBACK;
        }

        // Locate mapping colon ':' followed by ws/EOL
        const char *colon = nullptr;
        for (const char *q = p; q < vis_end; ++q) {
            if (*q == ':' && (q + 1 == vis_end || q[1] == ' ' || q[1] == '\t')) {
                colon = q;
                break;
            }
            if (*q == '#' && q > p && (q[-1] == ' ' || q[-1] == '\t')) {
                break;
            }
        }
        if (colon == nullptr) {
            return FP_DOC_FALLBACK;
        }

        const char *kend = colon;
        while (kend > p && (kend[-1] == ' ' || kend[-1] == '\t')) kend--;
        size_t klen = (size_t)(kend - p);

        // Empty key ':' or merge key '<<:' at active mapping level -> bail to DOM
        if (klen == 0 || (klen == 2 && p[0] == '<' && p[1] == '<')) {
            return FP_DOC_FALLBACK;
        }

        const cyq_path_seg_t *want = &segs[depth];
        if (klen != want->len || (klen > 0 && memcmp(p, want->ptr, klen) != 0)) {
            // Verify non-matching key's inline value cannot span col-0 via multiline quotes/flow
            // or contain anchors/tags/syntax errors that diverge from full DOM parsing.
            const char *svp = colon + 1;
            while (svp < vis_end && (*svp == ' ' || *svp == '\t')) svp++;
            if (svp < vis_end && *svp != '#') {
                char svc = *svp;
                if (svc == '&' || svc == '*' || svc == '!' || svc == '[' || svc == '{') {
                    return FP_DOC_FALLBACK;
                }
                if (svc == '"') {
                    const char *q = svp + 1;
                    while (q < vis_end && *q != '"' && *q != '\\') q++;
                    if (q >= vis_end || *q != '"') return FP_DOC_FALLBACK;
                    q++;
                    while (q < vis_end && (*q == ' ' || *q == '\t')) q++;
                    if (q < vis_end && *q != '#') return FP_DOC_FALLBACK;
                } else if (svc == '\'') {
                    const char *q = svp + 1;
                    while (q < vis_end && *q != '\'') q++;
                    if (q >= vis_end || (q + 1 < vis_end && q[1] == '\'')) return FP_DOC_FALLBACK;
                    q++;
                    while (q < vis_end && (*q == ' ' || *q == '\t')) q++;
                    if (q < vis_end && *q != '#') return FP_DOC_FALLBACK;
                } else if (svc == '|' || svc == '>') {
                    const char *q = svp + 1;
                    int chomp = 0, eind = 0;
                    for (int k = 0; k < 2 && q < vis_end; ++k) {
                        if ((*q == '-' || *q == '+') && chomp == 0) {
                            chomp = 1;
                            q++;
                        } else if (*q >= '1' && *q <= '9' && eind == 0) {
                            eind = 1;
                            q++;
                        } else {
                            break;
                        }
                    }
                    while (q < vis_end && (*q == ' ' || *q == '\t')) q++;
                    if (q < vis_end && *q != '#') return FP_DOC_FALLBACK;
                }
            }
            skip_indent = ind;
            if (skip_indent == 0 && root_indent == 0) {
                p = colon;
            } else {
                p = next_line;
            }
            continue;
        }

        // Key matched segs[depth]! Inspect value portion after ':'
        const char *vp = colon + 1;
        while (vp < vis_end && (*vp == ' ' || *vp == '\t')) vp++;

        if (depth + 1 < nsegs) {
            if (vp < vis_end && *vp != '#') {
                return FP_DOC_FALLBACK;
            }
            // A duplicate parent key replaces the earlier mapping in YAML, so clear any prior match.
            memset(out_val, 0, sizeof(*out_val));
            out_val->type = CYQ_NULL;
            parent_indent[depth] = ind;
            depth++;
            map_indent[depth] = -1;
            p = next_line;
            continue;
        }

        // Final target segment matched!
        if (vp >= vis_end || *vp == '#') {
            bool starts_seq = false;
            int next_ind = fp_peek_next_indent_doc(next_line, end, &starts_seq);
            if (next_ind == -2 || next_ind > ind || (next_ind == ind && starts_seq)) {
                return FP_DOC_FALLBACK;
            }
            memset(out_val, 0, sizeof(*out_val));
            out_val->type = CYQ_NULL;
            p = next_line;
            continue;
        }

        char vc = *vp;
        if (vc == '&' || vc == '*' || vc == '!' || vc == '|' || vc == '>' || vc == '[' ||
            vc == '{') {
            return FP_DOC_FALLBACK;
        }
        if (vc == '"') {
            const char *sstart = vp + 1;
            const char *q = sstart;
            while (q < vis_end && *q != '"' && *q != '\\') q++;
            if (q >= vis_end || *q != '"') {
                return FP_DOC_FALLBACK;
            }
            const char *after_q = q + 1;
            while (after_q < vis_end && (*after_q == ' ' || *after_q == '\t')) after_q++;
            if (after_q < vis_end && *after_q != '#') {
                return FP_DOC_FALLBACK;
            }
            memset(out_val, 0, sizeof(*out_val));
            out_val->type = CYQ_STR;
            out_val->flags = CYQ_FLAG_STR_QUOTED;
            out_val->u.s.ptr = sstart;
            out_val->u.s.len = (size_t)(q - sstart);
            p = next_line;
            continue;
        }
        if (vc == '\'') {
            const char *sstart = vp + 1;
            const char *q = sstart;
            while (q < vis_end && *q != '\'') q++;
            if (q >= vis_end || (q + 1 < vis_end && q[1] == '\'')) {
                return FP_DOC_FALLBACK;
            }
            const char *after_q = q + 1;
            while (after_q < vis_end && (*after_q == ' ' || *after_q == '\t')) after_q++;
            if (after_q < vis_end && *after_q != '#') {
                return FP_DOC_FALLBACK;
            }
            memset(out_val, 0, sizeof(*out_val));
            out_val->type = CYQ_STR;
            out_val->flags = CYQ_FLAG_STR_QUOTED;
            out_val->u.s.ptr = sstart;
            out_val->u.s.len = (size_t)(q - sstart);
            p = next_line;
            continue;
        }

        // Plain scalar on same line: strip inline comment & trailing ws
        const char *vend = vp;
        while (vend < vis_end) {
            if (*vend == '#' && vend > vp && (vend[-1] == ' ' || vend[-1] == '\t')) {
                break;
            }
            vend++;
        }
        while (vend > vp && (vend[-1] == ' ' || vend[-1] == '\t')) vend--;

        // Fast inline check for multiline plain scalar continuation (avoids helper call in common case)
        if (next_line < end) {
            const char *np = next_line;
            int nind = 0;
            while (np < end && *np == ' ' && nind <= ind) {
                nind++;
                np++;
            }
            if (nind > ind || np >= end || *np == '\r' || *np == '\n' || *np == '#' || *np == '\t') {
                bool starts_seq = false;
                int next_ind = fp_peek_next_indent_doc(next_line, end, &starts_seq);
                if (next_ind == -2 || next_ind > ind) {
                    return FP_DOC_FALLBACK;
                }
            }
        }

        cyq_yaml_resolve_plain_into(vp, (size_t)(vend - vp), out_val);
        p = next_line;
    }

    *out_doc_end = end;
    return FP_DOC_OK;
}

static bool fp_eval_doc_dom_fallback(ag_arena_t *scratch, const char *raw_start,
                                     const char *raw_end, const cyq_expr_t *expr,
                                     const cyq_var_t *vars, size_t nvars,
                                     const cyq_emit_opts_t *eo, bool *emitted_any_doc,
                                     ag_buf_t *out, bool *any_emitted, bool *last_truthy,
                                     cyq_err_t *err) {
    cyq_arena_reset(scratch);
    cyq_val_list_t docs;
    cyq_list_init(&docs);
    if (!cyq_parse_yaml(scratch, raw_start, (size_t)(raw_end - raw_start), &docs, err)) {
        cyq_list_destroy(&docs);
        return false;
    }
    cyq_val_list_t results;
    cyq_list_init(&results);
    bool ok = true;
    for (size_t i = 0; ok && i < docs.len; ++i) {
        ok = cyq_query_eval_vars(scratch, expr, docs.items[i], vars, nvars, &results, err);
    }
    cyq_list_destroy(&docs);
    if (!ok) {
        cyq_list_destroy(&results);
        return false;
    }
    for (size_t i = 0; i < results.len; ++i) {
        cyq_val_t *rv = results.items[i];
        if (*emitted_any_doc && (eo->format == CYQ_FMT_YAML || eo->format == CYQ_FMT_AUTO) &&
            !(eo->raw_output && rv != nullptr &&
              (rv->type == CYQ_STR || rv->type == CYQ_DATETIME))) {
            if (!ag_buf_append(out, "---\n", 4)) {
                cyq_list_destroy(&results);
                return false;
            }
        }
        if (!cyq_emit_val(rv, eo, out, err)) {
            cyq_list_destroy(&results);
            return false;
        }
        *emitted_any_doc = true;
        *any_emitted = true;
        *last_truthy = cyq_val_truthy(rv);
    }
    cyq_list_destroy(&results);
    return true;
}

enum : uint32_t {
    CYQ_PAR_MAX_THREADS = 8,
};

static constexpr size_t CYQ_PAR_MIN_SIZE = 2ULL * 1024ULL * 1024ULL;

static uint32_t fp_choose_threads(size_t len) {
    if (len < CYQ_PAR_MIN_SIZE) {
        return 1u;
    }
    const char *env_t = getenv("CYQ_THREADS");
    if (env_t != nullptr && env_t[0] != '\0') {
        long v = strtol(env_t, nullptr, 10);
        if (v <= 1) {
            return 1u;
        }
        if (v > (long)CYQ_PAR_MAX_THREADS) {
            v = (long)CYQ_PAR_MAX_THREADS;
        }
        return (uint32_t)v;
    }

    uint32_t max_t = 1u;
#if defined(__APPLE__)
    int pcores = 0;
    size_t sz = sizeof(pcores);
    if (sysctlbyname("hw.perflevel0.physicalcpu", &pcores, &sz, nullptr, 0) == 0 && pcores > 0) {
        max_t = (uint32_t)pcores;
    } else
#endif
    {
        long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
        if (ncpu > 1) {
            max_t = (uint32_t)ncpu;
        }
    }
    if (max_t > CYQ_PAR_MAX_THREADS) {
        max_t = CYQ_PAR_MAX_THREADS;
    }
    size_t by_size = len / (512ULL * 1024ULL);
    if (by_size < 1u) {
        by_size = 1u;
    }
    return (by_size < (size_t)max_t) ? (uint32_t)by_size : max_t;
}

static void fp_set_worker_qos(void) {
#if defined(__APPLE__)
    (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif
}

AG_INLINE bool fp_val_sep_eligible(const cyq_val_t *v, const cyq_emit_opts_t *eo) {
    return (eo->format == CYQ_FMT_YAML || eo->format == CYQ_FMT_AUTO) &&
           !(eo->raw_output && (v->type == CYQ_STR || v->type == CYQ_DATETIME));
}

typedef struct {
    alignas(AG_CACHE_LINE) const char *start;
    const char *end;
    const cyq_path_seg_t *segs;
    size_t nsegs;
    const cyq_emit_opts_t *eo;
    _Atomic bool *abort_par;

    ag_buf_t out;
    cyq_err_t err;
    uint64_t doc_count;
    bool emitted_any;
    bool first_doc_sep_eligible;
    bool last_truthy;
    cyq_fp_status_t status;
} cyq_par_worker_t;

static void *fp_yaml_worker_main(void *arg) {
    cyq_par_worker_t *w = (cyq_par_worker_t *)arg;
    fp_set_worker_qos();

    const char *p = w->start;
    const char *end = w->end;
    const cyq_path_seg_t *segs = w->segs;
    size_t nsegs = w->nsegs;
    const cyq_emit_opts_t *eo = w->eo;

    size_t chunk_len = (size_t)(end - p);
    if (chunk_len >= 65536) {
        size_t est = chunk_len / 8;
        if (est > 262144) est = 262144;
        (void)ag_buf_reserve(&w->out, est);
    }

    uint64_t di = 0;
    bool emitted_any_doc = false;

    for (;;) {
        if ((di & 31ULL) == 0 && atomic_load_explicit(w->abort_par, memory_order_relaxed)) {
            w->status = CYQ_FP_FALLBACK;
            return nullptr;
        }

        for (;;) {
            p = fp_skip_blank_comment_lines(p, end);
            if (p >= end) break;
            if (*p == '%') {
                if (p + 4 <= end && memcmp(p, "%TAG", 4) == 0) {
                    atomic_store_explicit(w->abort_par, true, memory_order_seq_cst);
                    w->status = CYQ_FP_FALLBACK;
                    return nullptr;
                }
                p = fp_next_line_start(p, end);
                continue;
            }
            if (*p == '.' && fp_at_marker_col0(p, end, "...")) {
                p = fp_next_line_start(p, end);
                continue;
            }
            break;
        }
        if (p >= end) break;

        bool explicit_start = false;
        const char *body_start = p;

        if (*p == '-' && fp_at_marker_col0(p, end, "---")) {
            explicit_start = true;
            const char *q = p + 3;
            while (q < end && (*q == ' ' || *q == '\t')) q++;
            if (q < end && *q != '#' && *q != '\r' && *q != '\n') {
                // Inline document start (e.g. "--- foo" or "--- {a: 1}") -> full DOM fallback
                atomic_store_explicit(w->abort_par, true, memory_order_seq_cst);
                w->status = CYQ_FP_FALLBACK;
                return nullptr;
            }
            body_start = fp_next_line_start(q, end);
        }

        const char *scan_start = fp_skip_blank_comment_lines(body_start, end);
        if (scan_start >= end ||
            (*scan_start == '-' && fp_at_marker_col0(scan_start, end, "---")) ||
            (*scan_start == '.' && fp_at_marker_col0(scan_start, end, "..."))) {
            if (explicit_start) {
                cyq_val_t nv = {.type = CYQ_NULL};
                if (!emitted_any_doc) {
                    w->first_doc_sep_eligible = fp_val_sep_eligible(&nv, eo);
                }
                if (!fp_emit_scalar_fast(&nv, eo, emitted_any_doc, &w->out, &w->err)) {
                    atomic_store_explicit(w->abort_par, true, memory_order_seq_cst);
                    w->status = CYQ_FP_ERROR;
                    return nullptr;
                }
                emitted_any_doc = true;
                w->emitted_any = true;
                w->last_truthy = false;
                di++;
            }
            p = scan_start;
            if (p < end && *p == '.' && fp_at_marker_col0(p, end, "...")) {
                p = fp_next_line_start(p, end);
            }
            continue;
        }

        cyq_val_t val;
        const char *doc_end = end;
        if (fp_yaml_extract_doc_single_pass(scan_start, end, segs, nsegs, &val, &doc_end) !=
            FP_DOC_OK) {
            atomic_store_explicit(w->abort_par, true, memory_order_seq_cst);
            w->status = CYQ_FP_FALLBACK;
            return nullptr;
        }

        if (!emitted_any_doc) {
            w->first_doc_sep_eligible = fp_val_sep_eligible(&val, eo);
        }
        if (!fp_emit_scalar_fast(&val, eo, emitted_any_doc, &w->out, &w->err)) {
            atomic_store_explicit(w->abort_par, true, memory_order_seq_cst);
            w->status = CYQ_FP_ERROR;
            return nullptr;
        }
        emitted_any_doc = true;
        w->emitted_any = true;
        w->last_truthy = cyq_val_truthy(&val);

        p = doc_end;
        if (p < end && *p == '.' && fp_at_marker_col0(p, end, "...")) {
            p = fp_next_line_start(p, end);
        }
        di++;
    }

    w->doc_count = di;
    w->status = CYQ_FP_HANDLED;
    return nullptr;
}

static cyq_fp_status_t fp_yaml_parallel(const char *p_start, const char *end,
                                        const cyq_path_seg_t *segs, size_t nsegs,
                                        const cyq_emit_opts_t *eo, ag_buf_t *out,
                                        bool *any_emitted, bool *last_truthy, cyq_err_t *err,
                                        bool *used_parallel) {
    *used_parallel = false;
    size_t len = (size_t)(end - p_start);
    uint32_t nthreads = fp_choose_threads(len);
    if (nthreads <= 1u) {
        return CYQ_FP_HANDLED;
    }

    // Compute strictly column-0 "\n---" document-aligned cut points in O(nthreads)
    const char *raw_splits[CYQ_PAR_MAX_THREADS + 1];
    raw_splits[0] = p_start;
    raw_splits[nthreads] = end;

    for (uint32_t t = 1u; t < nthreads; ++t) {
        const char *cand = p_start + (len * (size_t)t) / (size_t)nthreads;
        if (cand < raw_splits[t - 1u]) {
            cand = raw_splits[t - 1u];
        }
        // Advance to start of next line (column 0)
        cand = fp_next_line_start(cand, end);
        // Find next column-0 "---" document start marker
        while (cand < end) {
            cand = fp_find_next_doc_marker(cand, end);
            if (cand >= end) break;
            if (*cand == '-' && fp_at_marker_col0(cand, end, "---")) {
                break;
            }
            // Hit "...", advance past it and keep searching for "---"
            cand = fp_next_line_start(cand, end);
        }
        raw_splits[t] = cand;
    }

    // Deduplicate empty chunks (e.g., huge single-doc YAML without "---")
    const char *chunk_starts[CYQ_PAR_MAX_THREADS];
    const char *chunk_ends[CYQ_PAR_MAX_THREADS];
    uint32_t nchunks = 0;
    for (uint32_t t = 0; t < nthreads; ++t) {
        if (raw_splits[t] < raw_splits[t + 1u]) {
            chunk_starts[nchunks] = raw_splits[t];
            chunk_ends[nchunks] = raw_splits[t + 1u];
            nchunks++;
        }
    }
    if (nchunks <= 1u) {
        return CYQ_FP_HANDLED;
    }

    void *wraw = nullptr;
    if (posix_memalign(&wraw, AG_CACHE_LINE, (size_t)nchunks * sizeof(cyq_par_worker_t)) != 0 ||
        wraw == nullptr) {
        return CYQ_FP_HANDLED; // OOM -> gracefully fall back to single-threaded
    }
    cyq_par_worker_t *workers = (cyq_par_worker_t *)wraw;
    memset(workers, 0, (size_t)nchunks * sizeof(cyq_par_worker_t));

    _Atomic bool abort_par = false;
    for (uint32_t t = 0; t < nchunks; ++t) {
        workers[t].start = chunk_starts[t];
        workers[t].end = chunk_ends[t];
        workers[t].segs = segs;
        workers[t].nsegs = nsegs;
        workers[t].eo = eo;
        workers[t].abort_par = &abort_par;
        ag_buf_init(&workers[t].out);
        workers[t].status = CYQ_FP_FALLBACK;
    }

    pthread_t tids[CYQ_PAR_MAX_THREADS];
    uint32_t spawned = 0;
    bool spawn_failed = false;
    for (uint32_t t = 1u; t < nchunks; ++t) {
        if (pthread_create(&tids[t], nullptr, fp_yaml_worker_main, &workers[t]) != 0) {
            spawn_failed = true;
            atomic_store_explicit(&abort_par, true, memory_order_seq_cst);
            break;
        }
        spawned++;
    }

    if (!spawn_failed && !atomic_load_explicit(&abort_par, memory_order_relaxed)) {
        (void)fp_yaml_worker_main(&workers[0]);
    }

    for (uint32_t t = 1u; t <= spawned; ++t) {
        (void)pthread_join(tids[t], nullptr);
    }

    if (spawn_failed) {
        for (uint32_t t = 0; t < nchunks; ++t) {
            ag_buf_destroy(&workers[t].out);
        }
        free(workers);
        return CYQ_FP_HANDLED; // Let single-threaded path run
    }

    *used_parallel = true;

    for (uint32_t t = 0; t < nchunks; ++t) {
        if (workers[t].status == CYQ_FP_ERROR) {
            if (err != nullptr) {
                *err = workers[t].err;
            }
            for (uint32_t u = 0; u < nchunks; ++u) {
                ag_buf_destroy(&workers[u].out);
            }
            free(workers);
            return CYQ_FP_ERROR;
        }
    }
    if (atomic_load_explicit(&abort_par, memory_order_seq_cst)) {
        for (uint32_t t = 0; t < nchunks; ++t) {
            ag_buf_destroy(&workers[t].out);
        }
        free(workers);
        return CYQ_FP_FALLBACK;
    }
    for (uint32_t t = 0; t < nchunks; ++t) {
        if (workers[t].status != CYQ_FP_HANDLED) {
            for (uint32_t u = 0; u < nchunks; ++u) {
                ag_buf_destroy(&workers[u].out);
            }
            free(workers);
            return CYQ_FP_FALLBACK;
        }
    }

    // Reserve exact total output size once and concatenate worker buffers in document order
    size_t total_extra = 0;
    uint64_t total_docs = 0;
    for (uint32_t t = 0; t < nchunks; ++t) {
        total_extra += workers[t].out.len + 4;
        total_docs += workers[t].doc_count;
    }
    if (total_extra > 0 && !ag_buf_reserve(out, total_extra)) {
        for (uint32_t t = 0; t < nchunks; ++t) {
            ag_buf_destroy(&workers[t].out);
        }
        free(workers);
        cyq_err_set(err, 0, 0, "out of memory");
        return CYQ_FP_ERROR;
    }

    bool emitted_any_doc = false;
    for (uint32_t t = 0; t < nchunks; ++t) {
        if (workers[t].emitted_any) {
            if (emitted_any_doc && workers[t].first_doc_sep_eligible) {
                if (!ag_buf_append(out, "---\n", 4)) {
                    for (uint32_t u = 0; u < nchunks; ++u) {
                        ag_buf_destroy(&workers[u].out);
                    }
                    free(workers);
                    cyq_err_set(err, 0, 0, "out of memory");
                    return CYQ_FP_ERROR;
                }
            }
            if (workers[t].out.len > 0 && !ag_buf_append(out, workers[t].out.data, workers[t].out.len)) {
                for (uint32_t u = 0; u < nchunks; ++u) {
                    ag_buf_destroy(&workers[u].out);
                }
                free(workers);
                cyq_err_set(err, 0, 0, "out of memory");
                return CYQ_FP_ERROR;
            }
            emitted_any_doc = true;
            *any_emitted = true;
            *last_truthy = workers[t].last_truthy;
        }
        ag_buf_destroy(&workers[t].out);
    }
    free(workers);

    if (total_docs == 0) {
        cyq_val_t nv = {.type = CYQ_NULL};
        if (!fp_emit_scalar_fast(&nv, eo, emitted_any_doc, out, err)) {
            return CYQ_FP_ERROR;
        }
        *any_emitted = true;
        *last_truthy = false;
    }

    return CYQ_FP_HANDLED;
}

cyq_fp_status_t cyq_fast_path_yaml(const char *src, size_t len, const cyq_expr_t *expr,
                                   const cyq_path_seg_t *segs, size_t nsegs, int64_t doc_idx,
                                   const cyq_emit_opts_t *eo, ag_buf_t *out, bool *any_emitted,
                                   bool *last_truthy, cyq_err_t *err) {
    if (nsegs == 0 || nsegs > 16 || eo->format == CYQ_FMT_PROPS) {
        return CYQ_FP_FALLBACK;
    }

    const char *p = src;
    const char *end = src + len;
    if (len >= 3 && (unsigned char)src[0] == 0xEF && (unsigned char)src[1] == 0xBB &&
        (unsigned char)src[2] == 0xBF) {
        p += 3;
    }

    // Parallel multi-doc YAML fast path for >= 2 MiB streams querying all documents
    if (doc_idx < 0 && (size_t)(end - p) >= CYQ_PAR_MIN_SIZE) {
        bool used_parallel = false;
        cyq_fp_status_t pst = fp_yaml_parallel(p, end, segs, nsegs, eo, out, any_emitted,
                                               last_truthy, err, &used_parallel);
        if (used_parallel) {
            return pst;
        }
    }

    // Pre-reserve output buffer to avoid repeated realloc/memcpy on multi-doc streams
    if (doc_idx < 0 && len >= 65536) {
        size_t est = len / 8;
        if (est > 1048576) est = 1048576;
        (void)ag_buf_reserve(out, est);
    }

    ag_arena_t scratch;
    ag_arena_init(&scratch, 65536);

    int64_t di = 0;
    bool emitted_any_doc = false;

    for (;;) {
        // Advance to next document start (skipping blank lines, comments, directives, stray "...")
        for (;;) {
            p = fp_skip_blank_comment_lines(p, end);
            if (p >= end) break;
            if (*p == '%') {
                p = fp_next_line_start(p, end);
                continue;
            }
            if (*p == '.' && fp_at_marker_col0(p, end, "...")) {
                p = fp_next_line_start(p, end);
                continue;
            }
            break;
        }
        if (p >= end) break;

        // If skipping documents before doc_idx, jump straight across markers with SIMD
        if (doc_idx >= 0 && di < doc_idx) {
            fp_yaml_doc_t skipped;
            if (!fp_next_yaml_doc(&p, end, &skipped)) break;
            di++;
            continue;
        }

        const char *raw_start = p;
        bool explicit_start = false;
        const char *body_start = p;

        if (*p == '-' && fp_at_marker_col0(p, end, "---")) {
            explicit_start = true;
            const char *q = p + 3;
            while (q < end && (*q == ' ' || *q == '\t')) q++;
            if (q < end && *q != '#' && *q != '\r' && *q != '\n') {
                // Inline document start (e.g. "--- foo" or "--- {a: 1}") -> DOM fallback
                const char *next_l = fp_next_line_start(q, end);
                const char *doc_end = fp_find_next_doc_marker(next_l, end);
                if (!fp_eval_doc_dom_fallback(&scratch, raw_start, doc_end, expr, nullptr, 0, eo,
                                              &emitted_any_doc, out, any_emitted, last_truthy,
                                              err)) {
                    ag_arena_destroy(&scratch);
                    return CYQ_FP_ERROR;
                }
                p = doc_end;
                if (p < end && *p == '.' && fp_at_marker_col0(p, end, "...")) {
                    p = fp_next_line_start(p, end);
                }
                di++;
                if (doc_idx >= 0 && di > doc_idx) break;
                continue;
            }
            body_start = fp_next_line_start(q, end);
        }

        const char *scan_start = fp_skip_blank_comment_lines(body_start, end);
        if (scan_start >= end ||
            (*scan_start == '-' && fp_at_marker_col0(scan_start, end, "---")) ||
            (*scan_start == '.' && fp_at_marker_col0(scan_start, end, "..."))) {
            if (explicit_start) {
                cyq_val_t nv = {.type = CYQ_NULL};
                if (!fp_emit_scalar_fast(&nv, eo, emitted_any_doc, out, err)) {
                    ag_arena_destroy(&scratch);
                    return CYQ_FP_ERROR;
                }
                emitted_any_doc = true;
                *any_emitted = true;
                *last_truthy = false;
                di++;
            }
            p = scan_start;
            if (p < end && *p == '.' && fp_at_marker_col0(p, end, "...")) {
                p = fp_next_line_start(p, end);
            }
            if (doc_idx >= 0 && di > doc_idx) break;
            continue;
        }

        cyq_val_t val;
        const char *doc_end = end;
        if (fp_yaml_extract_doc_single_pass(scan_start, end, segs, nsegs, &val, &doc_end) ==
            FP_DOC_OK) {
            if (!fp_emit_scalar_fast(&val, eo, emitted_any_doc, out, err)) {
                ag_arena_destroy(&scratch);
                return CYQ_FP_ERROR;
            }
            emitted_any_doc = true;
            *any_emitted = true;
            *last_truthy = cyq_val_truthy(&val);
        } else {
            doc_end = fp_find_next_doc_marker(scan_start, end);
            if (!fp_eval_doc_dom_fallback(&scratch, raw_start, doc_end, expr, nullptr, 0, eo,
                                          &emitted_any_doc, out, any_emitted, last_truthy, err)) {
                ag_arena_destroy(&scratch);
                return CYQ_FP_ERROR;
            }
        }

        p = doc_end;
        if (p < end && *p == '.' && fp_at_marker_col0(p, end, "...")) {
            p = fp_next_line_start(p, end);
        }
        di++;
        if (doc_idx >= 0 && di > doc_idx) {
            break;
        }
    }

    // Empty YAML document -> single null doc (matches cyq_parse_yaml)
    if (di == 0 && doc_idx <= 0) {
        cyq_val_t nv = {.type = CYQ_NULL};
        if (!fp_emit_scalar_fast(&nv, eo, emitted_any_doc, out, err)) {
            ag_arena_destroy(&scratch);
            return CYQ_FP_ERROR;
        }
        *any_emitted = true;
        *last_truthy = false;
    }

    ag_arena_destroy(&scratch);
    return CYQ_FP_HANDLED;
}

// ============================================================================
// Streaming Doc-by-Doc Full-DOM YAML Evaluator (keeps RSS < 3 MiB on 4k docs)
// ============================================================================

typedef struct {
    ag_arena_t *arena;
    const cyq_expr_t *expr;
    const cyq_var_t *vars;
    size_t nvars;
    const cyq_emit_opts_t *eo;
    ag_buf_t *out;
    bool *any_emitted;
    bool *last_truthy;
    bool emitted_any_doc;
    cyq_err_t *err;
} stream_yaml_ctx_t;

static bool stream_yaml_doc_cb(cyq_val_t *doc, int64_t doc_idx, void *vctx) {
    (void)doc_idx;
    stream_yaml_ctx_t *ctx = (stream_yaml_ctx_t *)vctx;
    cyq_val_list_t results;
    cyq_list_init(&results);
    if (!cyq_query_eval_vars(ctx->arena, ctx->expr, doc, ctx->vars, ctx->nvars, &results,
                             ctx->err)) {
        cyq_list_destroy(&results);
        return false;
    }
    for (size_t i = 0; i < results.len; ++i) {
        cyq_val_t *rv = results.items[i];
        if (ctx->emitted_any_doc &&
            (ctx->eo->format == CYQ_FMT_YAML || ctx->eo->format == CYQ_FMT_AUTO) &&
            !(ctx->eo->raw_output && rv != nullptr &&
              (rv->type == CYQ_STR || rv->type == CYQ_DATETIME))) {
            if (!ag_buf_append(ctx->out, "---\n", 4)) {
                cyq_list_destroy(&results);
                return false;
            }
        }
        if (!cyq_emit_val(rv, ctx->eo, ctx->out, ctx->err)) {
            cyq_list_destroy(&results);
            return false;
        }
        ctx->emitted_any_doc = true;
        *ctx->any_emitted = true;
        *ctx->last_truthy = cyq_val_truthy(rv);
    }
    cyq_list_destroy(&results);
    return true;
}

bool cyq_stream_yaml_eval_vars(const char *src, size_t len, const cyq_expr_t *expr,
                               const cyq_var_t *vars, size_t nvars, int64_t doc_idx,
                               const cyq_emit_opts_t *eo, ag_buf_t *out, bool *any_emitted,
                               bool *last_truthy, cyq_err_t *err) {
    // When targeting a specific doc_idx > 0, use SIMD marker skipping to jump past 0..doc_idx-1
    if (doc_idx > 0) {
        const char *p = src;
        const char *end = src + len;
        if (len >= 3 && (unsigned char)src[0] == 0xEF && (unsigned char)src[1] == 0xBB &&
            (unsigned char)src[2] == 0xBF) {
            p += 3;
        }
        ag_arena_t doc_arena;
        ag_arena_init(&doc_arena, 65536);
        int64_t di = 0;
        bool emitted_any_doc = false;
        fp_yaml_doc_t doc;
        while (fp_next_yaml_doc(&p, end, &doc)) {
            if (di != doc_idx) {
                di++;
                if (di > doc_idx) break;
                continue;
            }
            size_t doc_len = (size_t)(doc.raw_end - doc.raw_start);
            if (doc_len >= 131072) {
                size_t bsz = doc_len / 2;
                if (bsz > 2u * 1024u * 1024u) bsz = 2u * 1024u * 1024u;
                if (bsz > doc_arena.default_block_size) doc_arena.default_block_size = bsz;
            }
            if (!fp_eval_doc_dom_fallback(&doc_arena, doc.raw_start, doc.raw_end, expr, vars,
                                          nvars, eo, &emitted_any_doc, out, any_emitted,
                                          last_truthy, err)) {
                ag_arena_destroy(&doc_arena);
                return false;
            }
            break;
        }
        ag_arena_destroy(&doc_arena);
        return true;
    }

    // Single-pass streaming parse (zero pre-scan over the input file!)
    // Use moderate initial block size (64 KiB) so multi-doc streams stay low-RSS, while large
    // single-doc files scale up smoothly via arena block growth.
    size_t init_bsz = 65536;
    if (len >= 512u * 1024u) {
        // Check first 4 KiB for multi-doc marker: if none, this is likely a large single-doc YAML
        const char *probe_end = src + (len < 4096 ? len : 4096);
        const char *p0 = src;
        if (len >= 3 && (unsigned char)src[0] == 0xEF && (unsigned char)src[1] == 0xBB &&
            (unsigned char)src[2] == 0xBF) {
            p0 += 3;
        }
        const char *mk = fp_find_next_doc_marker(p0, probe_end);
        if (mk >= probe_end) {
            init_bsz = 2u * 1024u * 1024u;
        }
    }

    ag_arena_t doc_arena;
    ag_arena_init(&doc_arena, init_bsz);
    stream_yaml_ctx_t ctx = {
        .arena = &doc_arena,
        .expr = expr,
        .vars = vars,
        .nvars = nvars,
        .eo = eo,
        .out = out,
        .any_emitted = any_emitted,
        .last_truthy = last_truthy,
        .emitted_any_doc = false,
        .err = err,
    };
    bool ok = cyq_parse_yaml_stream(&doc_arena, src, len, doc_idx, stream_yaml_doc_cb, &ctx, err);
    ag_arena_destroy(&doc_arena);
    return ok;
}

bool cyq_stream_yaml_eval(const char *src, size_t len, const cyq_expr_t *expr, int64_t doc_idx,
                          const cyq_emit_opts_t *eo, ag_buf_t *out, bool *any_emitted,
                          bool *last_truthy, cyq_err_t *err) {
    return cyq_stream_yaml_eval_vars(src, len, expr, nullptr, 0, doc_idx, eo, out, any_emitted,
                                     last_truthy, err);
}

// ============================================================================
// Surgical Comment- & Blank-Line-Preserving In-Place YAML Span Patcher
// ============================================================================

typedef struct {
    size_t start;
    size_t end;
    cyq_quote_style_t quote_style;
    bool prepend_space;
    bool append_space;
    bool is_delete;
} fp_yaml_patch_t;

// Validate a child line inside a deleted YAML block contains no anchors, aliases,
// tags, flow collections, block scalars, or unclosed quotes.
static bool fp_del_child_line_safe(const char *p, const char *vis_end) {
    bool in_dq = false;
    bool in_sq = false;
    for (const char *q = p; q < vis_end; ++q) {
        char c = *q;
        if (in_dq) {
            if (c == '\\') {
                q++;
                if (q >= vis_end) return false;
            } else if (c == '"') {
                in_dq = false;
            }
            continue;
        }
        if (in_sq) {
            if (c == '\'') {
                if (q + 1 < vis_end && q[1] == '\'') {
                    q++;
                    continue;
                }
                in_sq = false;
            }
            continue;
        }
        if (c == '#' && (q == p || q[-1] == ' ' || q[-1] == '\t')) {
            break;
        }
        if (c == '"') {
            if (q == p || q[-1] == ' ' || q[-1] == '\t' || q[-1] == ':') {
                in_dq = true;
            }
            continue;
        }
        if (c == '\'') {
            if (q == p || q[-1] == ' ' || q[-1] == '\t' || q[-1] == ':') {
                in_sq = true;
            }
            continue;
        }
        bool token_start = (q == p || q[-1] == ' ' || q[-1] == '\t');
        if (token_start &&
            (c == '&' || c == '*' || c == '!' || c == '[' || c == '{' || c == '|' || c == '>')) {
            return false;
        }
    }
    return !in_dq && !in_sq;
}

static fp_doc_res_t fp_yaml_locate_edit_span(const char *src, const char *body_start,
                                             const char *end, const cyq_simple_edit_t *edit,
                                             bool *out_has_patch, fp_yaml_patch_t *out_patch,
                                             const char **out_doc_end) {
    *out_has_patch = false;
    memset(out_patch, 0, sizeof(*out_patch));
    *out_doc_end = end;

    if (body_start >= end || edit == nullptr || edit->nsegs == 0 || edit->nsegs > 16) {
        return FP_DOC_FALLBACK;
    }

    int map_indent[16];
    int parent_indent[16];
    bool matched_at_depth[16];
    for (size_t i = 0; i < edit->nsegs; ++i) {
        map_indent[i] = -1;
        parent_indent[i] = -1;
        matched_at_depth[i] = false;
    }

    size_t depth = 0;
    int root_indent = -1;
    int skip_indent = -1;
    bool skip_allow_same_ind_seq = false;

    bool skipping_del_block = false;
    int del_key_indent = -1;
    bool del_allow_same_ind_seq = false;

    bool found_target = false;
    size_t target_siblings = 0;

    const char *p = body_start;
    while (p < end) {
        // Document boundary at column 0
        if ((*p == '-' && fp_at_marker_col0(p, end, "---")) ||
            (*p == '.' && fp_at_marker_col0(p, end, "..."))) {
            *out_doc_end = p;
            break;
        }

        const char *line_start = p;
        int ind = 0;
        while (p < end && *p == ' ') {
            ind++;
            p++;
        }
        if (p >= end) break;
        char c = *p;
        if (c == '\r') {
            if (p + 1 < end && p[1] == '\n') {
                p += 2;
                continue;
            }
            return FP_DOC_FALLBACK;
        }
        if (c == '\n') {
            p++;
            continue;
        }
        if (c == '#') {
            p = fp_next_line_start(p, end);
            continue;
        }
        if (c == '\t') {
            return FP_DOC_FALLBACK;
        }

        const char *line_end = fp_find_nl(p, end);
        const char *next_line = line_end < end ? line_end + 1 : end;
        const char *vis_end = line_end;
        if (vis_end > p && vis_end[-1] == '\r') {
            if (line_end >= end) return FP_DOC_FALLBACK;
            vis_end--;
        }
        if (memchr(p, '\r', (size_t)(vis_end - p)) != nullptr) {
            return FP_DOC_FALLBACK;
        }

        if (skipping_del_block) {
            bool is_child =
                (ind > del_key_indent) ||
                (del_allow_same_ind_seq && ind == del_key_indent && c == '-' &&
                 fp_is_ws_eol(p + 1, vis_end));
            if (is_child) {
                if (!fp_del_child_line_safe(p, vis_end)) {
                    return FP_DOC_FALLBACK;
                }
                out_patch->end = (size_t)(next_line - src);
                p = next_line;
                continue;
            }
            skipping_del_block = false;
        }

        if (skip_indent >= 0) {
            bool is_skipped =
                (ind > skip_indent) ||
                (skip_allow_same_ind_seq && ind == skip_indent && c == '-' &&
                 fp_is_ws_eol(p + 1, vis_end));
            if (is_skipped) {
                if (!fp_skipped_lines_safe(line_start, next_line)) {
                    return FP_DOC_FALLBACK;
                }
                p = next_line;
                continue;
            }
            skip_indent = -1;
            skip_allow_same_ind_seq = false;
        }

        while (depth > 0 && ind <= parent_indent[depth - 1]) {
            depth--;
        }

        if (root_indent < 0) {
            root_indent = ind;
            map_indent[0] = ind;
        } else if (map_indent[depth] < 0) {
            if (depth > 0 && ind <= parent_indent[depth - 1]) {
                return FP_DOC_FALLBACK;
            }
            map_indent[depth] = ind;
        } else if (ind != map_indent[depth]) {
            return FP_DOC_FALLBACK;
        }

        // Reject sequences, complex keys, flow collections, anchors, aliases, tags, block scalars
        if (c == '-' || c == '?' || c == '[' || c == '{' || c == '&' || c == '!' || c == '*' ||
            c == '|' || c == '>' || c == '%') {
            return FP_DOC_FALLBACK;
        }

        // Parse mapping key (plain or simple unescaped single/double-quoted)
        const char *kstart = p;
        size_t klen = 0;
        const char *colon = nullptr;
        bool quoted_key = false;

        if (c == '"') {
            quoted_key = true;
            const char *q = p + 1;
            while (q < vis_end && *q != '"' && *q != '\\') q++;
            if (q >= vis_end || *q != '"') return FP_DOC_FALLBACK;
            kstart = p + 1;
            klen = (size_t)(q - kstart);
            q++;
            while (q < vis_end && (*q == ' ' || *q == '\t')) q++;
            if (q >= vis_end || *q != ':' ||
                !(q + 1 == vis_end || q[1] == ' ' || q[1] == '\t')) {
                return FP_DOC_FALLBACK;
            }
            colon = q;
        } else if (c == '\'') {
            quoted_key = true;
            const char *q = p + 1;
            while (q < vis_end && *q != '\'') q++;
            if (q >= vis_end || (q + 1 < vis_end && q[1] == '\'')) return FP_DOC_FALLBACK;
            kstart = p + 1;
            klen = (size_t)(q - kstart);
            q++;
            while (q < vis_end && (*q == ' ' || *q == '\t')) q++;
            if (q >= vis_end || *q != ':' ||
                !(q + 1 == vis_end || q[1] == ' ' || q[1] == '\t')) {
                return FP_DOC_FALLBACK;
            }
            colon = q;
        } else {
            for (const char *q = p; q < vis_end; ++q) {
                if (*q == ':' && (q + 1 == vis_end || q[1] == ' ' || q[1] == '\t')) {
                    colon = q;
                    break;
                }
                if (*q == '#' && q > p && (q[-1] == ' ' || q[-1] == '\t')) {
                    break;
                }
            }
            if (colon == nullptr) return FP_DOC_FALLBACK;
            const char *kend = colon;
            while (kend > p && (kend[-1] == ' ' || kend[-1] == '\t')) kend--;
            klen = (size_t)(kend - p);
        }

        // Empty key or YAML merge key '<<:' at active mapping level -> bail to DOM
        if (klen == 0 || (!quoted_key && klen == 2 && kstart[0] == '<' && kstart[1] == '<')) {
            return FP_DOC_FALLBACK;
        }

        const char *vp = colon + 1;
        while (vp < vis_end && (*vp == ' ' || *vp == '\t')) vp++;

        const cyq_path_seg_t *want = &edit->segs[depth];
        if (klen != want->len || memcmp(kstart, want->ptr, klen) != 0) {
            if (depth + 1 == edit->nsegs) {
                target_siblings++;
            }
            // Validate inline value of skipped sibling cannot be multiline quote/flow or invalid header
            if (vp < vis_end && *vp != '#') {
                char svc = *vp;
                if (svc == '|' || svc == '>') {
                    const char *q = vp + 1;
                    int chomp = 0, eind = 0;
                    for (int k = 0; k < 2 && q < vis_end; ++k) {
                        if ((*q == '-' || *q == '+') && chomp == 0) {
                            chomp = 1;
                            q++;
                        } else if (*q >= '1' && *q <= '9' && eind == 0) {
                            eind = 1;
                            q++;
                        } else {
                            break;
                        }
                    }
                    while (q < vis_end && (*q == ' ' || *q == '\t')) q++;
                    if (q < vis_end && *q != '#') return FP_DOC_FALLBACK;
                } else if (!fp_skipped_lines_safe(vp, vis_end)) {
                    return FP_DOC_FALLBACK;
                }
            }
            skip_indent = ind;
            skip_allow_same_ind_seq = (vp >= vis_end || *vp == '#');
            p = next_line;
            continue;
        }

        // Key matched edit->segs[depth]! Reject duplicate key on path!
        if (matched_at_depth[depth]) {
            return FP_DOC_FALLBACK;
        }
        matched_at_depth[depth] = true;

        if (depth + 1 < edit->nsegs) {
            // Ancestor key must lead into a block mapping (no inline value/flow/anchor/alias)
            if (vp < vis_end && *vp != '#') {
                return FP_DOC_FALLBACK;
            }
            parent_indent[depth] = ind;
            depth++;
            map_indent[depth] = -1;
            matched_at_depth[depth] = false;
            p = next_line;
            continue;
        }

        // Final target key matched!
        if (edit->kind == CYQ_EDIT_SET_SCALAR) {
            if (vp >= vis_end || *vp == '#') {
                bool starts_seq = false;
                int next_ind = fp_peek_next_indent_doc(next_line, end, &starts_seq);
                if (next_ind == -2 || next_ind > ind || (next_ind == ind && starts_seq)) {
                    // Target is a nested mapping/sequence, not a scalar -> fallback
                    return FP_DOC_FALLBACK;
                }
                out_patch->quote_style = CYQ_QUOTE_PLAIN;
                out_patch->is_delete = false;
                if (vp < vis_end && *vp == '#') {
                    out_patch->start = (size_t)((colon + 1) - src);
                    if ((size_t)(vp - (colon + 1)) <= 1u) {
                        out_patch->end = (size_t)(vp - src);
                        out_patch->prepend_space = true;
                        out_patch->append_space = true;
                    } else {
                        out_patch->end = (size_t)((colon + 2) - src);
                        out_patch->prepend_space = true;
                        out_patch->append_space = false;
                    }
                } else {
                    out_patch->start = (size_t)((colon + 1) - src);
                    out_patch->end = (size_t)(vis_end - src);
                    out_patch->prepend_space = true;
                    out_patch->append_space = false;
                }
                found_target = true;
                p = next_line;
                continue;
            }

            char vc = *vp;
            if (vc == '&' || vc == '*' || vc == '!' || vc == '|' || vc == '>' || vc == '[' ||
                vc == '{' || vc == '?' || vc == '@' || vc == '`') {
                return FP_DOC_FALLBACK;
            }
            if (vc == '"') {
                const char *q = vp + 1;
                while (q < vis_end && *q != '"') {
                    if (*q == '\\') {
                        q++;
                        if (q >= vis_end) return FP_DOC_FALLBACK;
                    }
                    q++;
                }
                if (q >= vis_end || *q != '"') return FP_DOC_FALLBACK;
                const char *vend = q + 1;
                const char *after = vend;
                while (after < vis_end && (*after == ' ' || *after == '\t')) after++;
                if (after < vis_end && *after != '#') return FP_DOC_FALLBACK;

                out_patch->start = (size_t)(vp - src);
                out_patch->end = (size_t)(vend - src);
                out_patch->quote_style = CYQ_QUOTE_DOUBLE;
                out_patch->is_delete = false;
                found_target = true;
                p = next_line;
                continue;
            }
            if (vc == '\'') {
                const char *q = vp + 1;
                while (q < vis_end) {
                    if (*q == '\'') {
                        if (q + 1 < vis_end && q[1] == '\'') {
                            q += 2;
                            continue;
                        }
                        break;
                    }
                    q++;
                }
                if (q >= vis_end || *q != '\'') return FP_DOC_FALLBACK;
                const char *vend = q + 1;
                const char *after = vend;
                while (after < vis_end && (*after == ' ' || *after == '\t')) after++;
                if (after < vis_end && *after != '#') return FP_DOC_FALLBACK;

                out_patch->start = (size_t)(vp - src);
                out_patch->end = (size_t)(vend - src);
                out_patch->quote_style = CYQ_QUOTE_SINGLE;
                out_patch->is_delete = false;
                found_target = true;
                p = next_line;
                continue;
            }

            // Plain scalar on single line
            if (vc == '-' && fp_is_ws_eol(vp + 1, vis_end)) {
                return FP_DOC_FALLBACK;
            }
            const char *vend = vp;
            while (vend < vis_end) {
                if (*vend == '#' && vend > vp && (vend[-1] == ' ' || vend[-1] == '\t')) {
                    break;
                }
                vend++;
            }
            while (vend > vp && (vend[-1] == ' ' || vend[-1] == '\t')) vend--;
            for (const char *q = vp; q < vend; ++q) {
                if (*q == ':' && (q + 1 == vend || q[1] == ' ' || q[1] == '\t')) {
                    return FP_DOC_FALLBACK;
                }
            }
            // Reject multiline plain scalar continuations
            bool starts_seq = false;
            int next_ind = fp_peek_next_indent_doc(next_line, end, &starts_seq);
            if (next_ind == -2 || next_ind > ind) {
                return FP_DOC_FALLBACK;
            }

            out_patch->start = (size_t)(vp - src);
            out_patch->end = (size_t)(vend - src);
            out_patch->quote_style = CYQ_QUOTE_PLAIN;
            out_patch->is_delete = false;
            found_target = true;
            p = next_line;
            continue;
        }

        // CYQ_EDIT_DEL_KEY
        out_patch->start = (size_t)(line_start - src);
        out_patch->end = (size_t)(next_line - src);
        out_patch->is_delete = true;
        found_target = true;

        if (vp >= vis_end || *vp == '#') {
            skipping_del_block = true;
            del_key_indent = ind;
            del_allow_same_ind_seq = true;
            p = next_line;
            continue;
        }

        char vc = *vp;
        if (vc == '&' || vc == '*' || vc == '!' || vc == '|' || vc == '>' || vc == '[' ||
            vc == '{' || vc == '?') {
            return FP_DOC_FALLBACK;
        }
        if (vc == '"') {
            const char *q = vp + 1;
            while (q < vis_end && *q != '"') {
                if (*q == '\\') {
                    q++;
                    if (q >= vis_end) return FP_DOC_FALLBACK;
                }
                q++;
            }
            if (q >= vis_end || *q != '"') return FP_DOC_FALLBACK;
            const char *after = q + 1;
            while (after < vis_end && (*after == ' ' || *after == '\t')) after++;
            if (after < vis_end && *after != '#') return FP_DOC_FALLBACK;
        } else if (vc == '\'') {
            const char *q = vp + 1;
            while (q < vis_end) {
                if (*q == '\'') {
                    if (q + 1 < vis_end && q[1] == '\'') {
                        q += 2;
                        continue;
                    }
                    break;
                }
                q++;
            }
            if (q >= vis_end || *q != '\'') return FP_DOC_FALLBACK;
            const char *after = q + 1;
            while (after < vis_end && (*after == ' ' || *after == '\t')) after++;
            if (after < vis_end && *after != '#') return FP_DOC_FALLBACK;
        } else {
            bool starts_seq = false;
            int next_ind = fp_peek_next_indent_doc(next_line, end, &starts_seq);
            if (next_ind == -2 || next_ind > ind) {
                return FP_DOC_FALLBACK;
            }
        }
        p = next_line;
    }

    if (root_indent < 0) {
        return FP_DOC_FALLBACK;
    }

    if (edit->kind == CYQ_EDIT_SET_SCALAR) {
        if (!found_target) {
            return FP_DOC_FALLBACK;
        }
        *out_has_patch = true;
        return FP_DOC_OK;
    }

    // CYQ_EDIT_DEL_KEY
    if (!found_target) {
        *out_has_patch = false;
        return FP_DOC_OK;
    }
    if (target_siblings == 0) {
        // Deleting the only key in a mapping changes it to `{}`; fall back to full DOM emit
        return FP_DOC_FALLBACK;
    }
    *out_has_patch = true;
    return FP_DOC_OK;
}

cyq_fp_status_t cyq_fast_path_yaml_inplace_patch(const char *src, size_t len,
                                                 const cyq_simple_edit_t *edit, int64_t doc_idx,
                                                 ag_buf_t *out, cyq_err_t *err) {
    if (src == nullptr || edit == nullptr || edit->kind == CYQ_EDIT_NONE || edit->nsegs == 0 ||
        edit->nsegs > 16) {
        return CYQ_FP_FALLBACK;
    }

    const char *p = src;
    const char *end = src + len;
    if (len >= 3 && (unsigned char)src[0] == 0xEF && (unsigned char)src[1] == 0xBB &&
        (unsigned char)src[2] == 0xBF) {
        p += 3;
    }

    fp_yaml_patch_t stack_patches[32];
    fp_yaml_patch_t *patches = stack_patches;
    size_t npatches = 0;
    size_t cap_patches = 32;
    bool heap_patches = false;

    int64_t di = 0;
    bool target_doc_seen = false;

    for (;;) {
        for (;;) {
            p = fp_skip_blank_comment_lines(p, end);
            if (p >= end) break;
            if (*p == '%') {
                p = fp_next_line_start(p, end);
                continue;
            }
            if (*p == '.' && fp_at_marker_col0(p, end, "...")) {
                p = fp_next_line_start(p, end);
                continue;
            }
            break;
        }
        if (p >= end) break;

        if (doc_idx >= 0 && di != doc_idx) {
            fp_yaml_doc_t skipped;
            if (!fp_next_yaml_doc(&p, end, &skipped)) break;
            di++;
            continue;
        }

        target_doc_seen = true;
        bool explicit_start = false;
        const char *body_start = p;

        if (*p == '-' && fp_at_marker_col0(p, end, "---")) {
            explicit_start = true;
            const char *q = p + 3;
            while (q < end && (*q == ' ' || *q == '\t')) q++;
            if (q < end && *q != '#' && *q != '\r' && *q != '\n') {
                if (heap_patches) free(patches);
                return CYQ_FP_FALLBACK;
            }
            body_start = fp_next_line_start(q, end);
        }

        const char *scan_start = fp_skip_blank_comment_lines(body_start, end);
        if (scan_start >= end ||
            (*scan_start == '-' && fp_at_marker_col0(scan_start, end, "---")) ||
            (*scan_start == '.' && fp_at_marker_col0(scan_start, end, "..."))) {
            // Empty null doc cannot be surgically patched for SET/DEL -> fallback
            (void)explicit_start;
            if (heap_patches) free(patches);
            return CYQ_FP_FALLBACK;
        }

        bool has_patch = false;
        fp_yaml_patch_t patch = {};
        const char *doc_end = end;
        if (fp_yaml_locate_edit_span(src, scan_start, end, edit, &has_patch, &patch, &doc_end) !=
            FP_DOC_OK) {
            if (heap_patches) free(patches);
            return CYQ_FP_FALLBACK;
        }

        if (has_patch) {
            if (npatches == cap_patches) {
                size_t ncap = cap_patches * 2;
                fp_yaml_patch_t *np = (fp_yaml_patch_t *)malloc(ncap * sizeof(fp_yaml_patch_t));
                if (np == nullptr) {
                    if (heap_patches) free(patches);
                    cyq_err_set(err, 0, 0, "out of memory");
                    return CYQ_FP_ERROR;
                }
                memcpy(np, patches, npatches * sizeof(fp_yaml_patch_t));
                if (heap_patches) free(patches);
                patches = np;
                cap_patches = ncap;
                heap_patches = true;
            }
            patches[npatches++] = patch;
        }

        p = doc_end;
        if (p < end && *p == '.' && fp_at_marker_col0(p, end, "...")) {
            p = fp_next_line_start(p, end);
        }
        di++;
    }

    if (di == 0 || (doc_idx >= 0 && !target_doc_seen)) {
        if (heap_patches) free(patches);
        return CYQ_FP_FALLBACK;
    }

    // Splice patches in a single linear pass
    if (!ag_buf_reserve(out, len + npatches * 32 + 16)) {
        if (heap_patches) free(patches);
        cyq_err_set(err, 0, 0, "out of memory");
        return CYQ_FP_ERROR;
    }

    size_t pos = 0;
    bool ok = true;
    for (size_t i = 0; ok && i < npatches; ++i) {
        const fp_yaml_patch_t *pt = &patches[i];
        if (pt->start < pos || pt->end < pt->start || pt->end > len) {
            if (heap_patches) free(patches);
            return CYQ_FP_FALLBACK;
        }
        if (pt->start > pos) {
            ok = ag_buf_append(out, src + pos, pt->start - pos);
        }
        if (ok && !pt->is_delete) {
            if (pt->prepend_space) {
                ok = ag_buf_append_ch(out, ' ');
            }
            if (ok) {
                ok = cyq_emit_yaml_scalar_styled(edit->val, pt->quote_style, out);
            }
            if (ok && pt->append_space) {
                ok = ag_buf_append_ch(out, ' ');
            }
        }
        pos = pt->end;
    }
    if (ok && pos < len) {
        ok = ag_buf_append(out, src + pos, len - pos);
    }

    if (heap_patches) free(patches);
    if (!ok) {
        cyq_err_set(err, 0, 0, "out of memory");
        return CYQ_FP_ERROR;
    }
    return CYQ_FP_HANDLED;
}

// ============================================================================
// Zero-DOM TOML Dotted-Path Fast Path (bails cleanly to full TOML validator)
// ============================================================================

AG_INLINE bool fp_toml_bare(char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') ||
           c == '_' || c == '-';
}

static bool fp_toml_parse_bare_path(const char *p, const char *end, cyq_path_seg_t *out,
                                    size_t max_n, size_t *out_n) {
    size_t n = 0;
    for (;;) {
        while (p < end && (*p == ' ' || *p == '\t')) p++;
        if (p >= end || !fp_toml_bare(*p) || n >= max_n) return false;
        const char *s = p;
        while (p < end && fp_toml_bare(*p)) p++;
        out[n].ptr = s;
        out[n].len = (size_t)(p - s);
        n++;
        while (p < end && (*p == ' ' || *p == '\t')) p++;
        if (p < end && *p == '.') {
            p++;
            continue;
        }
        break;
    }
    if (p != end || n == 0) return false;
    *out_n = n;
    return true;
}

cyq_fp_status_t cyq_fast_path_toml(const char *src, size_t len, const cyq_path_seg_t *segs,
                                   size_t nsegs, const cyq_emit_opts_t *eo, ag_buf_t *out,
                                   bool *any_emitted, bool *last_truthy, cyq_err_t *err) {
    if (nsegs == 0 || nsegs > 16 || eo->format == CYQ_FMT_PROPS) {
        return CYQ_FP_FALLBACK;
    }

    const char *p = src;
    const char *end = src + len;
    if (len >= 3 && (unsigned char)src[0] == 0xEF && (unsigned char)src[1] == 0xBB &&
        (unsigned char)src[2] == 0xBF) {
        p += 3;
    }

    // Track seen table & per-table key hashes to guarantee duplicate-table / duplicate-key
    // validation parity with cyq_parse_toml without heap allocations (bail if capacity exceeded).
    uint64_t seen_tables[64];
    size_t n_seen_tables = 0;
    uint64_t seen_keys[128];
    size_t n_seen_keys = 0;

    cyq_path_seg_t cur_tbl[16];
    size_t cur_tbl_n = 0;
    bool cur_tbl_matches_prefix = (nsegs == 1);

    bool found = false;
    cyq_val_t found_val = {.type = CYQ_NULL};

    while (p < end) {
        const char *line_end = fp_find_nl(p, end);
        const char *next_line = line_end < end ? line_end + 1 : end;
        const char *vis_end = line_end;
        if (vis_end > p && vis_end[-1] == '\r') {
            if (line_end >= end) return CYQ_FP_FALLBACK; // bare CR at EOF
            vis_end--;
        }
        // Reject bare CR anywhere inside line
        if (memchr(p, '\r', (size_t)(vis_end - p)) != nullptr) return CYQ_FP_FALLBACK;

        const char *q = p;
        while (q < vis_end && (*q == ' ' || *q == '\t')) q++;
        if (q >= vis_end || *q == '#') {
            for (const char *c = q; c < vis_end; ++c) {
                unsigned char uc = (unsigned char)*c;
                if ((uc < 0x20 && uc != '\t') || uc == 0x7F) return CYQ_FP_FALLBACK;
            }
            p = next_line;
            continue;
        }

        if (*q == '[') {
            if (q + 1 < vis_end && q[1] == '[') {
                // Array of tables [[...]] -> bail to DOM
                return CYQ_FP_FALLBACK;
            }
            const char *rb = (const char *)memchr(q + 1, ']', (size_t)(vis_end - (q + 1)));
            if (rb == nullptr) return CYQ_FP_FALLBACK;
            const char *after = rb + 1;
            while (after < vis_end && (*after == ' ' || *after == '\t')) after++;
            if (after < vis_end) {
                if (*after != '#') return CYQ_FP_FALLBACK;
                for (const char *c = after; c < vis_end; ++c) {
                    unsigned char uc = (unsigned char)*c;
                    if ((uc < 0x20 && uc != '\t') || uc == 0x7F) return CYQ_FP_FALLBACK;
                }
            }

            if (!fp_toml_parse_bare_path(q + 1, rb, cur_tbl, 16, &cur_tbl_n)) {
                return CYQ_FP_FALLBACK;
            }
            // Reject duplicate table headers or table collisions (bail to DOM for exact check)
            if (n_seen_tables >= 64u) return CYQ_FP_FALLBACK;
            uint64_t th = 0xcbf29ce484222325ULL;
            for (size_t i = 0; i < cur_tbl_n; ++i) {
                th ^= ag_hash_bytes(cur_tbl[i].ptr, cur_tbl[i].len);
                th *= 0x100000001b3ULL;
            }
            for (size_t i = 0; i < n_seen_tables; ++i) {
                if (seen_tables[i] == th) return CYQ_FP_FALLBACK;
            }
            seen_tables[n_seen_tables++] = th;
            n_seen_keys = 0;

            // Check if cur_tbl is an exact prefix of segs[0..nsegs-1]
            cur_tbl_matches_prefix = false;
            if (cur_tbl_n < nsegs) {
                bool eq = true;
                for (size_t i = 0; i < cur_tbl_n; ++i) {
                    if (cur_tbl[i].len != segs[i].len ||
                        memcmp(cur_tbl[i].ptr, segs[i].ptr, cur_tbl[i].len) != 0) {
                        eq = false;
                        break;
                    }
                }
                cur_tbl_matches_prefix = eq;
            } else {
                // cur_tbl_n >= nsegs: if segs is a prefix of cur_tbl, target is a table (or invalid redef)
                bool eq = true;
                for (size_t i = 0; i < nsegs; ++i) {
                    if (cur_tbl[i].len != segs[i].len ||
                        memcmp(cur_tbl[i].ptr, segs[i].ptr, cur_tbl[i].len) != 0) {
                        eq = false;
                        break;
                    }
                }
                if (eq) return CYQ_FP_FALLBACK;
            }
            p = next_line;
            continue;
        }

        // Key = value line
        const char *eq = (const char *)memchr(q, '=', (size_t)(vis_end - q));
        if (eq == nullptr) return CYQ_FP_FALLBACK;

        cyq_path_seg_t ksegs[16];
        size_t kn = 0;
        if (!fp_toml_parse_bare_path(q, eq, ksegs, 16, &kn)) {
            return CYQ_FP_FALLBACK;
        }
        // Dotted keys can conflict with tables/subkeys -> let full DOM validate
        if (kn > 1u) return CYQ_FP_FALLBACK;

        // Track duplicate keys in the current table (and bail if too many)
        if (n_seen_keys >= 128u) return CYQ_FP_FALLBACK;
        uint64_t kh = ag_hash_bytes(ksegs[0].ptr, ksegs[0].len);
        for (size_t i = 0; i < n_seen_keys; ++i) {
            if (seen_keys[i] == kh) return CYQ_FP_FALLBACK;
        }
        seen_keys[n_seen_keys++] = kh;
        // Also bail if root-level key could collide with a later [table]
        if (cur_tbl_n == 0u) {
            if (n_seen_tables >= 64u) return CYQ_FP_FALLBACK;
            uint64_t rth = (0xcbf29ce484222325ULL ^ kh) * 0x100000001b3ULL;
            for (size_t i = 0; i < n_seen_tables; ++i) {
                if (seen_tables[i] == rth) return CYQ_FP_FALLBACK;
            }
            seen_tables[n_seen_tables++] = rth;
        }

        const char *vp = eq + 1;
        while (vp < vis_end && (*vp == ' ' || *vp == '\t')) vp++;
        if (vp >= vis_end) return CYQ_FP_FALLBACK;

        // Parse & validate simple scalar value on EVERY line so invalid TOML always falls back!
        cyq_val_t line_val = {.type = CYQ_NULL};
        if (*vp == '"') {
            if (vp + 3 <= vis_end && vp[1] == '"' && vp[2] == '"') return CYQ_FP_FALLBACK;
            const char *s = vp + 1;
            const char *r = s;
            while (r < vis_end && *r != '"' && *r != '\\') {
                unsigned char uc = (unsigned char)*r;
                if ((uc < 0x20 && uc != '\t') || uc == 0x7F) return CYQ_FP_FALLBACK;
                r++;
            }
            if (r >= vis_end || *r != '"') return CYQ_FP_FALLBACK;
            const char *after = r + 1;
            while (after < vis_end && (*after == ' ' || *after == '\t')) after++;
            if (after < vis_end) {
                if (*after != '#') return CYQ_FP_FALLBACK;
                for (const char *c = after; c < vis_end; ++c) {
                    unsigned char uc = (unsigned char)*c;
                    if ((uc < 0x20 && uc != '\t') || uc == 0x7F) return CYQ_FP_FALLBACK;
                }
            }
            line_val.type = CYQ_STR;
            line_val.u.s.ptr = s;
            line_val.u.s.len = (size_t)(r - s);
        } else if (*vp == '\'') {
            if (vp + 3 <= vis_end && vp[1] == '\'' && vp[2] == '\'') return CYQ_FP_FALLBACK;
            const char *s = vp + 1;
            const char *r = s;
            while (r < vis_end && *r != '\'') {
                unsigned char uc = (unsigned char)*r;
                if ((uc < 0x20 && uc != '\t') || uc == 0x7F) return CYQ_FP_FALLBACK;
                r++;
            }
            if (r >= vis_end) return CYQ_FP_FALLBACK;
            const char *after = r + 1;
            while (after < vis_end && (*after == ' ' || *after == '\t')) after++;
            if (after < vis_end) {
                if (*after != '#') return CYQ_FP_FALLBACK;
                for (const char *c = after; c < vis_end; ++c) {
                    unsigned char uc = (unsigned char)*c;
                    if ((uc < 0x20 && uc != '\t') || uc == 0x7F) return CYQ_FP_FALLBACK;
                }
            }
            line_val.type = CYQ_STR;
            line_val.u.s.ptr = s;
            line_val.u.s.len = (size_t)(r - s);
        } else {
            const char *r = vp;
            while (r < vis_end && *r != ' ' && *r != '\t' && *r != '#') r++;
            const char *after = r;
            while (after < vis_end && (*after == ' ' || *after == '\t')) after++;
            if (after < vis_end) {
                if (*after != '#') return CYQ_FP_FALLBACK;
                for (const char *c = after; c < vis_end; ++c) {
                    unsigned char uc = (unsigned char)*c;
                    if ((uc < 0x20 && uc != '\t') || uc == 0x7F) return CYQ_FP_FALLBACK;
                }
            }
            size_t slen = (size_t)(r - vp);
            if (slen == 4 && memcmp(vp, "true", 4) == 0) {
                line_val.type = CYQ_BOOL;
                line_val.u.b = true;
            } else if (slen == 5 && memcmp(vp, "false", 5) == 0) {
                line_val.type = CYQ_BOOL;
                line_val.u.b = false;
            } else {
                // Simple decimal integer validation (no leading zeros)
                if (slen == 0 || slen > 18) return CYQ_FP_FALLBACK;
                size_t k = 0;
                bool neg = false;
                if (vp[0] == '-' || vp[0] == '+') {
                    neg = (vp[0] == '-');
                    k = 1;
                }
                if (k >= slen || vp[k] < '0' || vp[k] > '9') return CYQ_FP_FALLBACK;
                if (vp[k] == '0' && k + 1 < slen) return CYQ_FP_FALLBACK;
                int64_t iv = 0;
                for (; k < slen; ++k) {
                    if (vp[k] < '0' || vp[k] > '9') return CYQ_FP_FALLBACK;
                    iv = iv * 10 + (int64_t)(vp[k] - '0');
                }
                line_val.type = CYQ_INT;
                line_val.u.i = neg ? -iv : iv;
            }
        }

        if (cur_tbl_matches_prefix && cur_tbl_n + kn == nsegs) {
            if (ksegs[0].len == segs[cur_tbl_n].len &&
                memcmp(ksegs[0].ptr, segs[cur_tbl_n].ptr, ksegs[0].len) == 0) {
                if (found) return CYQ_FP_FALLBACK;
                found_val = line_val;
                found = true;
            }
        }
        p = next_line;
    }

    if (!found) {
        // Missing key might still be a sub-table or invalid syntax -> fallback for full validation
        return CYQ_FP_FALLBACK;
    }

    if (!fp_emit_scalar_fast(&found_val, eo, false, out, err)) {
        return CYQ_FP_ERROR;
    }
    *any_emitted = true;
    *last_truthy = cyq_val_truthy(&found_val);
    return CYQ_FP_HANDLED;
}
