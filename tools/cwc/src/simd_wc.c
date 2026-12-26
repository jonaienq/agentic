#include "cwc.h"

#include <string.h>

#if defined(__aarch64__) && (!defined(__BYTE_ORDER__) || __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
#define CWC_USE_NEON 1
#include <arm_neon.h>
#elif defined(__x86_64__)
#define CWC_USE_X86 1
#include <immintrin.h>
#endif

#if defined(CWC_USE_X86)
#if defined(__AVX512F__) && defined(__AVX512BW__)
#define CWC_X86_STATIC_AVX512 1
#define CWC_TARGET_AVX512
#elif defined(__AVX2__)
#define CWC_X86_STATIC_AVX2 1
#define CWC_TARGET_AVX2
#else
#define CWC_X86_DISPATCH 1
#define CWC_TARGET_AVX2 __attribute__((target("avx2,popcnt"), noinline))
#define CWC_TARGET_AVX512 __attribute__((target("avx512f,avx512bw,popcnt"), noinline))

enum : uint32_t {
    CWC_X86_INIT = 1u << 0,
    CWC_X86_AVX2 = 1u << 1,
    CWC_X86_AVX512BW = 1u << 2,
};

static _Atomic uint32_t g_cwc_x86_caps = 0;

static inline void cwc_cpuid(uint32_t leaf, uint32_t subleaf, uint32_t *eax, uint32_t *ebx,
                             uint32_t *ecx, uint32_t *edx) {
    __asm__ volatile("cpuid"
                     : "=a"(*eax), "=b"(*ebx), "=c"(*ecx), "=d"(*edx)
                     : "a"(leaf), "c"(subleaf));
}

static inline uint64_t cwc_xgetbv0(void) {
    uint32_t eax = 0;
    uint32_t edx = 0;
    __asm__ volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0u));
    return ((uint64_t)edx << 32) | eax;
}

static uint32_t cwc_x86_detect_caps(void) {
    uint32_t c = atomic_load_explicit(&g_cwc_x86_caps, memory_order_relaxed);
    if (AG_LIKELY(c != 0u)) {
        return c;
    }
    uint32_t caps = CWC_X86_INIT;
    uint32_t eax = 0, ebx = 0, ecx = 0, edx = 0;
    cwc_cpuid(0u, 0u, &eax, &ebx, &ecx, &edx);
    if (eax >= 7u) {
        cwc_cpuid(1u, 0u, &eax, &ebx, &ecx, &edx);
        bool popcnt = (ecx & (1u << 23)) != 0u;
        bool osxsave = (ecx & (1u << 27)) != 0u;
        bool avx = (ecx & (1u << 28)) != 0u;
        if (popcnt && osxsave && avx) {
            uint64_t xcr0 = cwc_xgetbv0();
            bool ymm_ok = (xcr0 & 0x6ULL) == 0x6ULL;
            bool zmm_ok = (xcr0 & 0xE6ULL) == 0xE6ULL;
            cwc_cpuid(7u, 0u, &eax, &ebx, &ecx, &edx);
            if (ymm_ok && (ebx & (1u << 5)) != 0u) {
                caps |= CWC_X86_AVX2;
            }
            if (zmm_ok && (ebx & (1u << 16)) != 0u && (ebx & (1u << 30)) != 0u) {
                caps |= CWC_X86_AVX512BW;
            }
        }
    }
    atomic_store_explicit(&g_cwc_x86_caps, caps, memory_order_relaxed);
    return caps;
}
#endif
#endif

// 256-byte ASCII whitespace lookup table: ' ', '\t', '\n', '\v', '\f', '\r'
static const uint8_t CWC_WS_LUT[256] = {
    ['\t'] = 1, ['\n'] = 1, ['\v'] = 1, ['\f'] = 1, ['\r'] = 1, [' '] = 1,
};

AG_INLINE bool cwc_is_ws_byte(uint8_t b) {
    return CWC_WS_LUT[b] != 0;
}

// ---------------------------------------------------------------------------
// Unicode display width (zero external dependencies, wcwidth-compatible)
// ---------------------------------------------------------------------------

typedef struct {
    uint32_t lo;
    uint32_t hi;
} cwc_cp_range_t;

// Sorted non-overlapping zero-width combining/format ranges (Unicode 15+)
static const cwc_cp_range_t CWC_ZERO_WIDTH_RANGES[] = {
    {0x0300, 0x036F},   {0x0483, 0x0489},   {0x0591, 0x05BD},   {0x05BF, 0x05BF},
    {0x05C1, 0x05C2},   {0x05C4, 0x05C5},   {0x05C7, 0x05C7},   {0x0600, 0x0605},
    {0x0610, 0x061A},   {0x061C, 0x061C},   {0x064B, 0x065F},   {0x0670, 0x0670},
    {0x06D6, 0x06DD},   {0x06DF, 0x06E4},   {0x06E7, 0x06E8},   {0x06EA, 0x06ED},
    {0x070F, 0x070F},   {0x0711, 0x0711},   {0x0730, 0x074A},   {0x07A6, 0x07B0},
    {0x07EB, 0x07F3},   {0x07FD, 0x07FD},   {0x0816, 0x0819},   {0x081B, 0x0823},
    {0x0825, 0x0827},   {0x0829, 0x082D},   {0x0859, 0x085B},   {0x0890, 0x0891},
    {0x0898, 0x089F},   {0x08CA, 0x0902},   {0x093A, 0x093A},   {0x093C, 0x093C},
    {0x0941, 0x0948},   {0x094D, 0x094D},   {0x0951, 0x0957},   {0x0962, 0x0963},
    {0x0981, 0x0981},   {0x09BC, 0x09BC},   {0x09C1, 0x09C4},   {0x09CD, 0x09CD},
    {0x09E2, 0x09E3},   {0x09FE, 0x09FE},   {0x0A01, 0x0A02},   {0x0A3C, 0x0A3C},
    {0x0A41, 0x0A42},   {0x0A47, 0x0A48},   {0x0A4B, 0x0A4D},   {0x0A51, 0x0A51},
    {0x0A70, 0x0A71},   {0x0A75, 0x0A75},   {0x0A81, 0x0A82},   {0x0ABC, 0x0ABC},
    {0x0AC1, 0x0AC5},   {0x0AC7, 0x0AC8},   {0x0ACD, 0x0ACD},   {0x0AE2, 0x0AE3},
    {0x0AFA, 0x0AFF},   {0x0B01, 0x0B01},   {0x0B3C, 0x0B3C},   {0x0B3F, 0x0B3F},
    {0x0B41, 0x0B44},   {0x0B4D, 0x0B4D},   {0x0B55, 0x0B56},   {0x0B62, 0x0B63},
    {0x0B82, 0x0B82},   {0x0BC0, 0x0BC0},   {0x0BCD, 0x0BCD},   {0x0C00, 0x0C00},
    {0x0C04, 0x0C04},   {0x0C3C, 0x0C3C},   {0x0C3E, 0x0C40},   {0x0C46, 0x0C48},
    {0x0C4A, 0x0C4D},   {0x0C55, 0x0C56},   {0x0C62, 0x0C63},   {0x0C81, 0x0C81},
    {0x0CBC, 0x0CBC},   {0x0CBF, 0x0CBF},   {0x0CC6, 0x0CC6},   {0x0CCC, 0x0CCD},
    {0x0CE2, 0x0CE3},   {0x0D00, 0x0D01},   {0x0D3B, 0x0D3C},   {0x0D41, 0x0D44},
    {0x0D4D, 0x0D4D},   {0x0D62, 0x0D63},   {0x0D81, 0x0D81},   {0x0DCA, 0x0DCA},
    {0x0DD2, 0x0DD4},   {0x0DD6, 0x0DD6},   {0x0E31, 0x0E31},   {0x0E34, 0x0E3A},
    {0x0E47, 0x0E4E},   {0x0EB1, 0x0EB1},   {0x0EB4, 0x0EBC},   {0x0EC8, 0x0ECE},
    {0x0F18, 0x0F19},   {0x0F35, 0x0F35},   {0x0F37, 0x0F37},   {0x0F39, 0x0F39},
    {0x0F71, 0x0F7E},   {0x0F80, 0x0F84},   {0x0F86, 0x0F87},   {0x0F8D, 0x0F97},
    {0x0F99, 0x0FBC},   {0x0FC6, 0x0FC6},   {0x1160, 0x11FF},   {0x1AB0, 0x1AFF},
    {0x1DC0, 0x1DFF},   {0x200B, 0x200F},   {0x202A, 0x202E},   {0x2060, 0x206F},
    {0x20D0, 0x20FF},   {0xFE00, 0xFE0F},   {0xFE20, 0xFE2F},   {0xFEFF, 0xFEFF},
    {0xFFF9, 0xFFFB},   {0xE0001, 0xE0001}, {0xE0020, 0xE007F}, {0xE0100, 0xE01EF},
};

// Sorted non-overlapping double-width ranges (East Asian Wide/Fullwidth + Emoji)
static const cwc_cp_range_t CWC_WIDE_RANGES[] = {
    {0x1100, 0x115F},   {0x231A, 0x231B},   {0x2329, 0x232A},   {0x23E9, 0x23EC},
    {0x23F0, 0x23F0},   {0x23F3, 0x23F3},   {0x25FD, 0x25FE},   {0x2614, 0x2615},
    {0x2648, 0x2653},   {0x267F, 0x267F},   {0x2693, 0x2693},   {0x26A1, 0x26A1},
    {0x26AA, 0x26AB},   {0x26BD, 0x26BE},   {0x26C4, 0x26C5},   {0x26CE, 0x26CE},
    {0x26D4, 0x26D4},   {0x26EA, 0x26EA},   {0x26F2, 0x26F3},   {0x26F5, 0x26F5},
    {0x26FA, 0x26FA},   {0x26FD, 0x26FD},   {0x2705, 0x2705},   {0x270A, 0x270B},
    {0x2728, 0x2728},   {0x274C, 0x274C},   {0x274E, 0x274E},   {0x2753, 0x2755},
    {0x2757, 0x2757},   {0x2795, 0x2797},   {0x27B0, 0x27B0},   {0x27BF, 0x27BF},
    {0x2B1B, 0x2B1C},   {0x2B50, 0x2B50},   {0x2B55, 0x2B55},   {0x2E80, 0x303E},
    {0x3041, 0x33FF},   {0x3400, 0x4DBF},   {0x4E00, 0xA4CF},   {0xA960, 0xA97C},
    {0xAC00, 0xD7A3},   {0xF900, 0xFAFF},   {0xFE10, 0xFE19},   {0xFE30, 0xFE6B},
    {0xFF01, 0xFF60},   {0xFFE0, 0xFFE6},   {0x16FE0, 0x16FE4}, {0x16FF0, 0x16FF1},
    {0x17000, 0x187F7}, {0x18800, 0x18CD5}, {0x18D00, 0x18D08}, {0x1AFF0, 0x1AFFE},
    {0x1B000, 0x1B122}, {0x1B132, 0x1B132}, {0x1B150, 0x1B152}, {0x1B155, 0x1B155},
    {0x1B164, 0x1B167}, {0x1B170, 0x1B2FB}, {0x1F004, 0x1F004}, {0x1F0CF, 0x1F0CF},
    {0x1F18E, 0x1F18E}, {0x1F191, 0x1F19A}, {0x1F200, 0x1F202}, {0x1F210, 0x1F23B},
    {0x1F240, 0x1F248}, {0x1F250, 0x1F251}, {0x1F260, 0x1F265}, {0x1F300, 0x1F64F},
    {0x1F680, 0x1F6FF}, {0x1F7E0, 0x1F7EB}, {0x1F7F0, 0x1F7F0}, {0x1F90C, 0x1F9FF},
    {0x1FA70, 0x1FAFF}, {0x20000, 0x2FFFD}, {0x30000, 0x3FFFD},
};

static bool cp_in_ranges(uint32_t cp, const cwc_cp_range_t *tbl, size_t n) {
    size_t lo = 0;
    size_t hi = n;
    while (lo < hi) {
        size_t mid = lo + ((hi - lo) >> 1);
        if (cp < tbl[mid].lo) {
            hi = mid;
        } else if (cp > tbl[mid].hi) {
            lo = mid + 1u;
        } else {
            return true;
        }
    }
    return false;
}

uint32_t cwc_utf8_display_width(uint32_t cp) {
    if (cp >= 0x20u && cp <= 0x7Eu) {
        return 1u;
    }
    if (cp < 0x20u || (cp >= 0x7Fu && cp <= 0x9Fu)) {
        return 0u;
    }
    if (cp < 0x0300u) {
        return 1u;
    }
    if (cp_in_ranges(cp, CWC_ZERO_WIDTH_RANGES,
                     sizeof(CWC_ZERO_WIDTH_RANGES) / sizeof(CWC_ZERO_WIDTH_RANGES[0]))) {
        return 0u;
    }
    if (cp >= 0x1100u &&
        cp_in_ranges(cp, CWC_WIDE_RANGES, sizeof(CWC_WIDE_RANGES) / sizeof(CWC_WIDE_RANGES[0]))) {
        return 2u;
    }
    return 1u;
}

// Decode one UTF-8 codepoint starting at `p < end`.
// Returns byte length consumed (>= 1) and sets *out_width (0, 1, or 2).
AG_INLINE size_t cwc_decode_utf8_width(const uint8_t *p, const uint8_t *end, uint32_t *out_width) {
    uint8_t b0 = p[0];
    if (b0 < 0x80u) {
        *out_width = (b0 >= 0x20u && b0 <= 0x7Eu) ? 1u : 0u;
        return 1u;
    }
    size_t avail = (size_t)(end - p);
    if ((b0 & 0xE0u) == 0xC0u) {
        if (avail >= 2u && b0 >= 0xC2u && (p[1] & 0xC0u) == 0x80u) {
            uint32_t cp = ((uint32_t)(b0 & 0x1Fu) << 6) | (uint32_t)(p[1] & 0x3Fu);
            *out_width = cwc_utf8_display_width(cp);
            return 2u;
        }
        *out_width = 0u;
        return 1u;
    }
    if ((b0 & 0xF0u) == 0xE0u) {
        if (avail >= 3u && (p[1] & 0xC0u) == 0x80u && (p[2] & 0xC0u) == 0x80u) {
            if ((b0 == 0xE0u && p[1] < 0xA0u) || (b0 == 0xEDu && p[1] >= 0xA0u)) {
                *out_width = 0u;
                return 1u;
            }
            uint32_t cp = ((uint32_t)(b0 & 0x0Fu) << 12) | ((uint32_t)(p[1] & 0x3Fu) << 6) |
                          (uint32_t)(p[2] & 0x3Fu);
            *out_width = cwc_utf8_display_width(cp);
            return 3u;
        }
        *out_width = 0u;
        return 1u;
    }
    if ((b0 & 0xF8u) == 0xF0u) {
        if (avail >= 4u && b0 <= 0xF4u && (p[1] & 0xC0u) == 0x80u && (p[2] & 0xC0u) == 0x80u &&
            (p[3] & 0xC0u) == 0x80u) {
            if ((b0 == 0xF0u && p[1] < 0x90u) || (b0 == 0xF4u && p[1] >= 0x90u)) {
                *out_width = 0u;
                return 1u;
            }
            uint32_t cp = ((uint32_t)(b0 & 0x07u) << 18) | ((uint32_t)(p[1] & 0x3Fu) << 12) |
                          ((uint32_t)(p[2] & 0x3Fu) << 6) | (uint32_t)(p[3] & 0x3Fu);
            *out_width = cwc_utf8_display_width(cp);
            return 4u;
        }
        *out_width = 0u;
        return 1u;
    }
    *out_width = 0u;
    return 1u;
}

// Scalar exact UTF-8 character counter (matches GNU wc -m: counts valid UTF-8
// codepoints only; skips invalid bytes and truncated trailing sequences).
static uint64_t count_chars_utf8_scalar(const uint8_t *buf, size_t len) {
    uint64_t count = 0;
    size_t i = 0;
    while (i < len) {
        uint8_t b0 = buf[i];
        if (AG_LIKELY(b0 < 0x80u)) {
            count++;
            i++;
        } else if ((b0 & 0xE0u) == 0xC0u) {
            if (i + 1u < len && b0 >= 0xC2u && (buf[i + 1u] & 0xC0u) == 0x80u) {
                count++;
                i += 2u;
            } else {
                i++;
            }
        } else if ((b0 & 0xF0u) == 0xE0u) {
            if (i + 2u < len && (buf[i + 1u] & 0xC0u) == 0x80u && (buf[i + 2u] & 0xC0u) == 0x80u &&
                !(b0 == 0xE0u && buf[i + 1u] < 0xA0u) && !(b0 == 0xEDu && buf[i + 1u] >= 0xA0u)) {
                count++;
                i += 3u;
            } else {
                i++;
            }
        } else if ((b0 & 0xF8u) == 0xF0u) {
            if (i + 3u < len && b0 <= 0xF4u && (buf[i + 1u] & 0xC0u) == 0x80u &&
                (buf[i + 2u] & 0xC0u) == 0x80u && (buf[i + 3u] & 0xC0u) == 0x80u &&
                !(b0 == 0xF0u && buf[i + 1u] < 0x90u) && !(b0 == 0xF4u && buf[i + 1u] >= 0x90u)) {
                count++;
                i += 4u;
            } else {
                i++;
            }
        } else {
            i++;
        }
    }
    return count;
}

// Determine trailing incomplete valid UTF-8 sequence length (0..3) at end of slice.
static size_t simd_utf8_trailing_incomplete(const uint8_t *buf, size_t len) {
    if (len == 0u) {
        return 0u;
    }
    size_t back = (len < 3u) ? len : 3u;
    for (size_t k = 1u; k <= back; ++k) {
        uint8_t b = buf[len - k];
        if ((b & 0x80u) == 0u) {
            return 0u;
        }
        if ((b & 0xC0u) != 0x80u) {
            size_t need = 0u;
            if ((b & 0xE0u) == 0xC0u && b >= 0xC2u) {
                need = 2u;
            } else if ((b & 0xF0u) == 0xE0u) {
                need = 3u;
            } else if ((b & 0xF8u) == 0xF0u && b <= 0xF4u) {
                need = 4u;
            }
            return (need > k) ? k : 0u;
        }
    }
    return 0u;
}

#if defined(CWC_USE_NEON)
// Keiser-Lemire branchless NEON UTF-8 validator + non-continuation counter.
// Returns true and sets *out_chars if buf[0..len) is 100% valid UTF-8.
static bool neon_validate_and_count_utf8(const uint8_t *buf, size_t len, uint64_t *out_chars) {
    static const uint8_t k_tbl1_hi[16] = {
        0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02,
        0x80, 0x80, 0x80, 0x80, 0x21, 0x01, 0x15, 0x49,
    };
    static const uint8_t k_tbl1_lo[16] = {
        0xE7, 0xA3, 0x83, 0x83, 0x8B, 0xCB, 0xCB, 0xCB,
        0xCB, 0xCB, 0xCB, 0xCB, 0xCB, 0xDB, 0xCB, 0xCB,
    };
    static const uint8_t k_tbl2_hi[16] = {
        0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
        0xE6, 0xAE, 0xBA, 0xBA, 0x01, 0x01, 0x01, 0x01,
    };

    const uint8x16_t t1_hi = vld1q_u8(k_tbl1_hi);
    const uint8x16_t t1_lo = vld1q_u8(k_tbl1_lo);
    const uint8x16_t t2_hi = vld1q_u8(k_tbl2_hi);
    const uint8x16_t v_0f = vdupq_n_u8(0x0Fu);
    const uint8x16_t v_80 = vdupq_n_u8(0x80u);
    const uint8x16_t v_e0 = vdupq_n_u8(0xE0u);
    const uint8x16_t v_f0 = vdupq_n_u8(0xF0u);
    const int8x16_t v_m65 = vdupq_n_s8(-65);

    uint8x16_t prev = vdupq_n_u8(0);
    uint8x16_t err = vdupq_n_u8(0);
    uint64_t total = 0;
    size_t i = 0;

    while (i + 16u <= len) {
        size_t iters = (len - i) / 16u;
        if (iters > 255u) {
            iters = 255u;
        }
        uint8x16_t acc = vdupq_n_u8(0);
        for (size_t k = 0; k < iters; ++k) {
            uint8x16_t curr = vld1q_u8(buf + i);
            uint8x16_t p1 = vextq_u8(prev, curr, 15);
            uint8x16_t p2 = vextq_u8(prev, curr, 14);
            uint8x16_t p3 = vextq_u8(prev, curr, 13);

            uint8x16_t sc = vandq_u8(
                vandq_u8(vqtbl1q_u8(t1_hi, vshrq_n_u8(p1, 4)),
                         vqtbl1q_u8(t1_lo, vandq_u8(p1, v_0f))),
                vqtbl1q_u8(t2_hi, vshrq_n_u8(curr, 4)));
            uint8x16_t is23 = vandq_u8(vorrq_u8(vcgeq_u8(p2, v_e0), vcgeq_u8(p3, v_f0)), v_80);
            err = vorrq_u8(err, veorq_u8(sc, is23));

            acc = vsubq_u8(acc, vcgtq_s8(vreinterpretq_s8_u8(curr), v_m65));
            prev = curr;
            i += 16u;
        }
        total += (uint64_t)vaddlvq_u8(acc);
    }

    if (AG_UNLIKELY(vmaxvq_u8(err) != 0u)) {
        return false;
    }

    // Validate the final boundary between the SIMD prefix and the tail (or end of buffer).
    if (i > 0u) {
        size_t tail_back = simd_utf8_trailing_incomplete(buf, i);
        if (tail_back > 0u) {
            // Rewind past the incomplete sequence so scalar validates & counts the tail cleanly
            uint64_t rewind_non_cont = 0;
            for (size_t j = i - tail_back; j < i; ++j) {
                rewind_non_cont += (uint64_t)((int8_t)buf[j] > -65);
            }
            total -= rewind_non_cont;
            i -= tail_back;
        } else {
            // Also reject lone invalid lead bytes at end of prev (e.g. C0, C1, F5..FF)
            uint8_t last = buf[i - 1u];
            if (last >= 0xC0u) {
                return false;
            }
            if (i >= 2u && buf[i - 2u] >= 0xE0u) {
                return false;
            }
            if (i >= 3u && buf[i - 3u] >= 0xF0u) {
                return false;
            }
        }
    }

    if (i < len) {
        total += count_chars_utf8_scalar(buf + i, len - i);
    }
    *out_chars = total;
    return true;
}
#endif

// ---------------------------------------------------------------------------
// Portable scalar / SWAR reference helpers
// ---------------------------------------------------------------------------

#if !defined(CWC_USE_NEON) && !defined(CWC_USE_X86)
static uint64_t count_lines_swar(const uint8_t *buf, size_t len) {
    uint64_t total = 0;
    size_t i = 0;
    constexpr uint64_t NL_MASK = 0x0A0A0A0A0A0A0A0AULL;
    constexpr uint64_t LO_BITS = 0x0101010101010101ULL;
    constexpr uint64_t MASK_7F = 0x7F7F7F7F7F7F7F7FULL;
    constexpr uint64_t HI_BITS = 0x8080808080808080ULL;

    while (i + 8u <= len) {
        size_t iters = (len - i) / 8u;
        if (iters > 255u) {
            iters = 255u;
        }
        uint64_t acc = 0;
        for (size_t k = 0; k < iters; ++k) {
            uint64_t w;
            memcpy(&w, buf + i, sizeof(w));
            uint64_t x = w ^ NL_MASK;
            // Borrow-free per-byte zero detector (avoids false positives on "\n\v")
            uint64_t inv = ~x;
            uint64_t m = (((inv & MASK_7F) + LO_BITS) & inv & HI_BITS) >> 7;
            acc += m;
            i += 8u;
        }
        // Safe 16-bit widening horizontal sum (max 8 * 255 = 2040, never overflows 8 bits)
        acc = (acc & 0x00FF00FF00FF00FFULL) + ((acc >> 8) & 0x00FF00FF00FF00FFULL);
        acc = (acc & 0x0000FFFF0000FFFFULL) + ((acc >> 16) & 0x0000FFFF0000FFFFULL);
        total += (acc + (acc >> 32)) & 0xFFFFULL;
    }
    for (; i < len; ++i) {
        total += (uint64_t)(buf[i] == '\n');
    }
    return total;
}

static uint64_t count_chars_swar(const uint8_t *buf, size_t len) {
    uint64_t total = 0;
    size_t i = 0;
    constexpr uint64_t HI_BITS = 0x8080808080808080ULL;

    while (i + 64u <= len) {
        size_t blk = len - i;
        if (blk > 4096u) {
            blk = 4096u;
        }
        blk &= ~(size_t)7u;
        uint64_t or_all = 0;
        for (size_t k = 0; k < blk; k += 8u) {
            uint64_t w;
            memcpy(&w, buf + i + k, sizeof(w));
            or_all |= w;
        }
        if ((or_all & HI_BITS) == 0u) {
            total += (uint64_t)blk;
            i += blk;
        } else {
            size_t back = simd_utf8_trailing_incomplete(buf + i, blk);
            if (back > 0u && back < blk && i + blk < len) {
                blk -= back;
            }
            total += count_chars_utf8_scalar(buf + i, blk);
            i += blk;
        }
    }
    if (i < len) {
        total += count_chars_utf8_scalar(buf + i, len - i);
    }
    return total;
}
#endif

// ---------------------------------------------------------------------------
// Kernel 1: cwc_count_lines (-l)
// ---------------------------------------------------------------------------

#if defined(CWC_USE_X86)
#if defined(CWC_X86_DISPATCH)
static uint64_t count_lines_sse2(const uint8_t *buf, size_t len) {
    uint64_t total = 0;
    size_t i = 0;
    const __m128i v_nl = _mm_set1_epi8('\n');
    const __m128i zero = _mm_setzero_si128();
    __m128i sum64 = zero;

    while (i + 64u <= len) {
        size_t iters = (len - i) / 64u;
        if (iters > 255u) {
            iters = 255u;
        }
        __m128i acc0 = zero;
        __m128i acc1 = zero;
        __m128i acc2 = zero;
        __m128i acc3 = zero;
        for (size_t k = 0; k < iters; ++k) {
            __m128i v0 = _mm_loadu_si128((const __m128i *)(const void *)(buf + i));
            __m128i v1 = _mm_loadu_si128((const __m128i *)(const void *)(buf + i + 16u));
            __m128i v2 = _mm_loadu_si128((const __m128i *)(const void *)(buf + i + 32u));
            __m128i v3 = _mm_loadu_si128((const __m128i *)(const void *)(buf + i + 48u));
            acc0 = _mm_sub_epi8(acc0, _mm_cmpeq_epi8(v0, v_nl));
            acc1 = _mm_sub_epi8(acc1, _mm_cmpeq_epi8(v1, v_nl));
            acc2 = _mm_sub_epi8(acc2, _mm_cmpeq_epi8(v2, v_nl));
            acc3 = _mm_sub_epi8(acc3, _mm_cmpeq_epi8(v3, v_nl));
            i += 64u;
        }
        sum64 = _mm_add_epi64(sum64, _mm_sad_epu8(acc0, zero));
        sum64 = _mm_add_epi64(sum64, _mm_sad_epu8(acc1, zero));
        sum64 = _mm_add_epi64(sum64, _mm_sad_epu8(acc2, zero));
        sum64 = _mm_add_epi64(sum64, _mm_sad_epu8(acc3, zero));
    }
    if (i + 16u <= len) {
        __m128i acc = zero;
        while (i + 16u <= len) {
            __m128i v = _mm_loadu_si128((const __m128i *)(const void *)(buf + i));
            acc = _mm_sub_epi8(acc, _mm_cmpeq_epi8(v, v_nl));
            i += 16u;
        }
        sum64 = _mm_add_epi64(sum64, _mm_sad_epu8(acc, zero));
    }
    uint64_t lanes[2];
    _mm_storeu_si128((__m128i *)(void *)lanes, sum64);
    total = lanes[0] + lanes[1];
    for (; i < len; ++i) {
        total += (uint64_t)(buf[i] == '\n');
    }
    return total;
}
#endif

#if defined(CWC_X86_DISPATCH) || defined(CWC_X86_STATIC_AVX2)
CWC_TARGET_AVX2 static uint64_t count_lines_avx2(const uint8_t *buf, size_t len) {
    uint64_t total = 0;
    size_t i = 0;
    const __m256i v_nl = _mm256_set1_epi8('\n');
    const __m256i zero = _mm256_setzero_si256();
    __m256i sum64 = zero;

    while (i + 128u <= len) {
        size_t iters = (len - i) / 128u;
        if (iters > 255u) {
            iters = 255u;
        }
        __m256i acc0 = zero;
        __m256i acc1 = zero;
        __m256i acc2 = zero;
        __m256i acc3 = zero;
        for (size_t k = 0; k < iters; ++k) {
            __m256i v0 = _mm256_loadu_si256((const __m256i *)(const void *)(buf + i));
            __m256i v1 = _mm256_loadu_si256((const __m256i *)(const void *)(buf + i + 32u));
            __m256i v2 = _mm256_loadu_si256((const __m256i *)(const void *)(buf + i + 64u));
            __m256i v3 = _mm256_loadu_si256((const __m256i *)(const void *)(buf + i + 96u));
            acc0 = _mm256_sub_epi8(acc0, _mm256_cmpeq_epi8(v0, v_nl));
            acc1 = _mm256_sub_epi8(acc1, _mm256_cmpeq_epi8(v1, v_nl));
            acc2 = _mm256_sub_epi8(acc2, _mm256_cmpeq_epi8(v2, v_nl));
            acc3 = _mm256_sub_epi8(acc3, _mm256_cmpeq_epi8(v3, v_nl));
            i += 128u;
        }
        sum64 = _mm256_add_epi64(sum64, _mm256_sad_epu8(acc0, zero));
        sum64 = _mm256_add_epi64(sum64, _mm256_sad_epu8(acc1, zero));
        sum64 = _mm256_add_epi64(sum64, _mm256_sad_epu8(acc2, zero));
        sum64 = _mm256_add_epi64(sum64, _mm256_sad_epu8(acc3, zero));
    }
    if (i + 32u <= len) {
        __m256i acc = zero;
        while (i + 32u <= len) {
            __m256i v = _mm256_loadu_si256((const __m256i *)(const void *)(buf + i));
            acc = _mm256_sub_epi8(acc, _mm256_cmpeq_epi8(v, v_nl));
            i += 32u;
        }
        sum64 = _mm256_add_epi64(sum64, _mm256_sad_epu8(acc, zero));
    }
    uint64_t lanes[4];
    _mm256_storeu_si256((__m256i *)(void *)lanes, sum64);
    total = lanes[0] + lanes[1] + lanes[2] + lanes[3];
    for (; i < len; ++i) {
        total += (uint64_t)(buf[i] == '\n');
    }
    return total;
}
#endif

#if defined(CWC_X86_DISPATCH) || defined(CWC_X86_STATIC_AVX512)
CWC_TARGET_AVX512 static uint64_t count_lines_avx512(const uint8_t *buf, size_t len) {
    uint64_t total = 0;
    size_t i = 0;
    const __m512i v_nl = _mm512_set1_epi8('\n');

    while (i + 256u <= len) {
        uint64_t m0 =
            (uint64_t)_mm512_cmpeq_epi8_mask(_mm512_loadu_si512((const void *)(buf + i)), v_nl);
        uint64_t m1 = (uint64_t)_mm512_cmpeq_epi8_mask(
            _mm512_loadu_si512((const void *)(buf + i + 64u)), v_nl);
        uint64_t m2 = (uint64_t)_mm512_cmpeq_epi8_mask(
            _mm512_loadu_si512((const void *)(buf + i + 128u)), v_nl);
        uint64_t m3 = (uint64_t)_mm512_cmpeq_epi8_mask(
            _mm512_loadu_si512((const void *)(buf + i + 192u)), v_nl);
        total += (uint64_t)__builtin_popcountll(m0) + (uint64_t)__builtin_popcountll(m1) +
                 (uint64_t)__builtin_popcountll(m2) + (uint64_t)__builtin_popcountll(m3);
        i += 256u;
    }
    while (i + 64u <= len) {
        uint64_t m =
            (uint64_t)_mm512_cmpeq_epi8_mask(_mm512_loadu_si512((const void *)(buf + i)), v_nl);
        total += (uint64_t)__builtin_popcountll(m);
        i += 64u;
    }
    for (; i < len; ++i) {
        total += (uint64_t)(buf[i] == '\n');
    }
    return total;
}
#endif
#endif // CWC_USE_X86

uint64_t cwc_count_lines(const uint8_t *buf, size_t len) {
#if defined(CWC_USE_NEON)
    uint64_t total = 0;
    size_t i = 0;
    const uint8x16_t v_nl = vdupq_n_u8('\n');

    while (i + 64u <= len) {
        size_t iters = (len - i) / 64u;
        if (iters > 255u) {
            iters = 255u;
        }
        uint8x16_t acc0 = vdupq_n_u8(0);
        uint8x16_t acc1 = vdupq_n_u8(0);
        uint8x16_t acc2 = vdupq_n_u8(0);
        uint8x16_t acc3 = vdupq_n_u8(0);
        for (size_t k = 0; k < iters; ++k) {
            uint8x16_t v0 = vld1q_u8(buf + i);
            uint8x16_t v1 = vld1q_u8(buf + i + 16u);
            uint8x16_t v2 = vld1q_u8(buf + i + 32u);
            uint8x16_t v3 = vld1q_u8(buf + i + 48u);
            acc0 = vsubq_u8(acc0, vceqq_u8(v0, v_nl));
            acc1 = vsubq_u8(acc1, vceqq_u8(v1, v_nl));
            acc2 = vsubq_u8(acc2, vceqq_u8(v2, v_nl));
            acc3 = vsubq_u8(acc3, vceqq_u8(v3, v_nl));
            i += 64u;
        }
        uint16x8_t s16 = vpaddlq_u8(acc0);
        s16 = vpadalq_u8(s16, acc1);
        s16 = vpadalq_u8(s16, acc2);
        s16 = vpadalq_u8(s16, acc3);
        total += (uint64_t)vaddlvq_u16(s16);
    }
    if (i + 16u <= len) {
        uint8x16_t acc = vdupq_n_u8(0);
        while (i + 16u <= len) {
            acc = vsubq_u8(acc, vceqq_u8(vld1q_u8(buf + i), v_nl));
            i += 16u;
        }
        total += (uint64_t)vaddlvq_u8(acc);
    }
    for (; i < len; ++i) {
        total += (uint64_t)(buf[i] == '\n');
    }
    return total;

#elif defined(CWC_USE_X86)
#if defined(CWC_X86_STATIC_AVX512)
    return count_lines_avx512(buf, len);
#elif defined(CWC_X86_STATIC_AVX2)
    return count_lines_avx2(buf, len);
#else
    uint32_t caps = cwc_x86_detect_caps();
    if (len >= 64u && (caps & CWC_X86_AVX512BW) != 0u) {
        return count_lines_avx512(buf, len);
    }
    if ((caps & CWC_X86_AVX2) != 0u) {
        return count_lines_avx2(buf, len);
    }
    return count_lines_sse2(buf, len);
#endif

#else
    return count_lines_swar(buf, len);
#endif
}

// ---------------------------------------------------------------------------
// Kernel 2: cwc_count_chars (-m) — ASCII fast-path + exact UTF-8 SIMD counter
// ---------------------------------------------------------------------------

#if defined(CWC_USE_X86)
#if defined(CWC_X86_DISPATCH)
static uint64_t count_chars_sse2(const uint8_t *buf, size_t len) {
    uint64_t total = 0;
    size_t i = 0;

    while (i + 64u <= len) {
        size_t blk = len - i;
        if (blk > 4096u) {
            blk = 4096u;
        }
        blk &= ~(size_t)63u;

        __m128i or0 = _mm_setzero_si128();
        __m128i or1 = _mm_setzero_si128();
        for (size_t k = 0; k < blk; k += 64u) {
            __m128i v0 = _mm_loadu_si128((const __m128i *)(const void *)(buf + i + k));
            __m128i v1 = _mm_loadu_si128((const __m128i *)(const void *)(buf + i + k + 16u));
            __m128i v2 = _mm_loadu_si128((const __m128i *)(const void *)(buf + i + k + 32u));
            __m128i v3 = _mm_loadu_si128((const __m128i *)(const void *)(buf + i + k + 48u));
            or0 = _mm_or_si128(or0, _mm_or_si128(v0, v1));
            or1 = _mm_or_si128(or1, _mm_or_si128(v2, v3));
        }
        if (AG_LIKELY(_mm_movemask_epi8(_mm_or_si128(or0, or1)) == 0)) {
            total += (uint64_t)blk;
            i += blk;
        } else {
            size_t sub = blk;
            if (i + sub < len) {
                size_t back = simd_utf8_trailing_incomplete(buf + i, sub);
                if (back > 0u && back < sub) {
                    sub -= back;
                }
            }
            total += count_chars_utf8_scalar(buf + i, sub);
            i += sub;
        }
    }
    if (i < len) {
        total += count_chars_utf8_scalar(buf + i, len - i);
    }
    return total;
}
#endif

#if defined(CWC_X86_DISPATCH) || defined(CWC_X86_STATIC_AVX2)
CWC_TARGET_AVX2 static uint64_t count_chars_avx2(const uint8_t *buf, size_t len) {
    uint64_t total = 0;
    size_t i = 0;

    while (i + 128u <= len) {
        size_t blk = len - i;
        if (blk > 4096u) {
            blk = 4096u;
        }
        blk &= ~(size_t)127u;

        __m256i or0 = _mm256_setzero_si256();
        __m256i or1 = _mm256_setzero_si256();
        for (size_t k = 0; k < blk; k += 128u) {
            __m256i v0 = _mm256_loadu_si256((const __m256i *)(const void *)(buf + i + k));
            __m256i v1 = _mm256_loadu_si256((const __m256i *)(const void *)(buf + i + k + 32u));
            __m256i v2 = _mm256_loadu_si256((const __m256i *)(const void *)(buf + i + k + 64u));
            __m256i v3 = _mm256_loadu_si256((const __m256i *)(const void *)(buf + i + k + 96u));
            or0 = _mm256_or_si256(or0, _mm256_or_si256(v0, v1));
            or1 = _mm256_or_si256(or1, _mm256_or_si256(v2, v3));
        }
        if (AG_LIKELY(_mm256_movemask_epi8(_mm256_or_si256(or0, or1)) == 0)) {
            total += (uint64_t)blk;
            i += blk;
        } else {
            size_t sub = blk;
            if (i + sub < len) {
                size_t back = simd_utf8_trailing_incomplete(buf + i, sub);
                if (back > 0u && back < sub) {
                    sub -= back;
                }
            }
            total += count_chars_utf8_scalar(buf + i, sub);
            i += sub;
        }
    }
    if (i < len) {
        total += count_chars_utf8_scalar(buf + i, len - i);
    }
    return total;
}
#endif

#if defined(CWC_X86_DISPATCH) || defined(CWC_X86_STATIC_AVX512)
CWC_TARGET_AVX512 static uint64_t count_chars_avx512(const uint8_t *buf, size_t len) {
    uint64_t total = 0;
    size_t i = 0;

    while (i + 256u <= len) {
        size_t blk = len - i;
        if (blk > 4096u) {
            blk = 4096u;
        }
        blk &= ~(size_t)255u;

        __m512i or0 = _mm512_setzero_si512();
        __m512i or1 = _mm512_setzero_si512();
        for (size_t k = 0; k < blk; k += 256u) {
            __m512i v0 = _mm512_loadu_si512((const void *)(buf + i + k));
            __m512i v1 = _mm512_loadu_si512((const void *)(buf + i + k + 64u));
            __m512i v2 = _mm512_loadu_si512((const void *)(buf + i + k + 128u));
            __m512i v3 = _mm512_loadu_si512((const void *)(buf + i + k + 192u));
            or0 = _mm512_or_si512(or0, _mm512_or_si512(v0, v1));
            or1 = _mm512_or_si512(or1, _mm512_or_si512(v2, v3));
        }
        if (AG_LIKELY(_mm512_movepi8_mask(_mm512_or_si512(or0, or1)) == 0ULL)) {
            total += (uint64_t)blk;
            i += blk;
        } else {
            size_t sub = blk;
            if (i + sub < len) {
                size_t back = simd_utf8_trailing_incomplete(buf + i, sub);
                if (back > 0u && back < sub) {
                    sub -= back;
                }
            }
            total += count_chars_utf8_scalar(buf + i, sub);
            i += sub;
        }
    }
    if (i < len) {
        total += count_chars_utf8_scalar(buf + i, len - i);
    }
    return total;
}
#endif
#endif // CWC_USE_X86

uint64_t cwc_count_chars(const uint8_t *buf, size_t len) {
#if defined(CWC_USE_NEON)
    uint64_t total = 0;
    size_t i = 0;

    while (i + 64u <= len) {
        size_t blk = len - i;
        if (blk > 4096u) {
            blk = 4096u;
        }
        blk &= ~(size_t)63u;

        uint8x16_t or0 = vdupq_n_u8(0);
        uint8x16_t or1 = vdupq_n_u8(0);
        for (size_t k = 0; k < blk; k += 64u) {
            uint8x16_t v0 = vld1q_u8(buf + i + k);
            uint8x16_t v1 = vld1q_u8(buf + i + k + 16u);
            uint8x16_t v2 = vld1q_u8(buf + i + k + 32u);
            uint8x16_t v3 = vld1q_u8(buf + i + k + 48u);
            or0 = vorrq_u8(or0, vorrq_u8(v0, v1));
            or1 = vorrq_u8(or1, vorrq_u8(v2, v3));
        }
        if (AG_LIKELY(vmaxvq_u8(vorrq_u8(or0, or1)) < 0x80u)) {
            total += (uint64_t)blk;
            i += blk;
        } else {
            size_t sub = blk;
            if (i + sub < len) {
                size_t back = simd_utf8_trailing_incomplete(buf + i, sub);
                if (back > 0u && back < sub) {
                    sub -= back;
                }
            }
            uint64_t sub_chars = 0;
            if (AG_LIKELY(neon_validate_and_count_utf8(buf + i, sub, &sub_chars))) {
                total += sub_chars;
            } else {
                total += count_chars_utf8_scalar(buf + i, sub);
            }
            i += sub;
        }
    }
    if (i < len) {
        total += count_chars_utf8_scalar(buf + i, len - i);
    }
    return total;

#elif defined(CWC_USE_X86)
#if defined(CWC_X86_STATIC_AVX512)
    return count_chars_avx512(buf, len);
#elif defined(CWC_X86_STATIC_AVX2)
    return count_chars_avx2(buf, len);
#else
    uint32_t caps = cwc_x86_detect_caps();
    if (len >= 256u && (caps & CWC_X86_AVX512BW) != 0u) {
        return count_chars_avx512(buf, len);
    }
    if ((caps & CWC_X86_AVX2) != 0u) {
        return count_chars_avx2(buf, len);
    }
    return count_chars_sse2(buf, len);
#endif

#else
    return count_chars_swar(buf, len);
#endif
}

// ---------------------------------------------------------------------------
// Kernel 3: cwc_count_lines_chars (-l -m combined single-pass)
// ---------------------------------------------------------------------------

#if defined(CWC_USE_X86)
#if defined(CWC_X86_DISPATCH)
static void count_lines_chars_sse2(const uint8_t *buf, size_t len, uint64_t *out_lines,
                                   uint64_t *out_chars) {
    uint64_t lines = 0;
    uint64_t chars = 0;
    size_t i = 0;
    const __m128i v_nl = _mm_set1_epi8('\n');
    const __m128i zero = _mm_setzero_si128();

    while (i + 64u <= len) {
        size_t blk = len - i;
        if (blk > 4096u) {
            blk = 4096u;
        }
        blk &= ~(size_t)63u;

        __m128i a0 = zero;
        __m128i a1 = zero;
        __m128i a2 = zero;
        __m128i a3 = zero;
        __m128i or0 = zero;
        __m128i or1 = zero;
        for (size_t k = 0; k < blk; k += 64u) {
            __m128i v0 = _mm_loadu_si128((const __m128i *)(const void *)(buf + i + k));
            __m128i v1 = _mm_loadu_si128((const __m128i *)(const void *)(buf + i + k + 16u));
            __m128i v2 = _mm_loadu_si128((const __m128i *)(const void *)(buf + i + k + 32u));
            __m128i v3 = _mm_loadu_si128((const __m128i *)(const void *)(buf + i + k + 48u));
            a0 = _mm_sub_epi8(a0, _mm_cmpeq_epi8(v0, v_nl));
            a1 = _mm_sub_epi8(a1, _mm_cmpeq_epi8(v1, v_nl));
            a2 = _mm_sub_epi8(a2, _mm_cmpeq_epi8(v2, v_nl));
            a3 = _mm_sub_epi8(a3, _mm_cmpeq_epi8(v3, v_nl));
            or0 = _mm_or_si128(or0, _mm_or_si128(v0, v1));
            or1 = _mm_or_si128(or1, _mm_or_si128(v2, v3));
        }
        if (AG_LIKELY(_mm_movemask_epi8(_mm_or_si128(or0, or1)) == 0)) {
            __m128i s = _mm_add_epi64(_mm_add_epi64(_mm_sad_epu8(a0, zero), _mm_sad_epu8(a1, zero)),
                                      _mm_add_epi64(_mm_sad_epu8(a2, zero), _mm_sad_epu8(a3, zero)));
            uint64_t lanes[2];
            _mm_storeu_si128((__m128i *)(void *)lanes, s);
            lines += lanes[0] + lanes[1];
            chars += (uint64_t)blk;
            i += blk;
        } else {
            size_t sub = blk;
            if (i + sub < len) {
                size_t back = simd_utf8_trailing_incomplete(buf + i, sub);
                if (back > 0u && back < sub) {
                    sub -= back;
                }
            }
            lines += count_lines_sse2(buf + i, sub);
            chars += count_chars_utf8_scalar(buf + i, sub);
            i += sub;
        }
    }
    if (i < len) {
        for (size_t k = i; k < len; ++k) {
            lines += (uint64_t)(buf[k] == '\n');
        }
        chars += count_chars_utf8_scalar(buf + i, len - i);
    }
    *out_lines = lines;
    *out_chars = chars;
}
#endif

#if defined(CWC_X86_DISPATCH) || defined(CWC_X86_STATIC_AVX2)
CWC_TARGET_AVX2 static void count_lines_chars_avx2(const uint8_t *buf, size_t len,
                                                   uint64_t *out_lines, uint64_t *out_chars) {
    uint64_t lines = 0;
    uint64_t chars = 0;
    size_t i = 0;
    const __m256i v_nl = _mm256_set1_epi8('\n');
    const __m256i zero = _mm256_setzero_si256();

    while (i + 128u <= len) {
        size_t blk = len - i;
        if (blk > 4096u) {
            blk = 4096u;
        }
        blk &= ~(size_t)127u;

        __m256i a0 = zero;
        __m256i a1 = zero;
        __m256i a2 = zero;
        __m256i a3 = zero;
        __m256i or0 = zero;
        __m256i or1 = zero;
        for (size_t k = 0; k < blk; k += 128u) {
            __m256i v0 = _mm256_loadu_si256((const __m256i *)(const void *)(buf + i + k));
            __m256i v1 = _mm256_loadu_si256((const __m256i *)(const void *)(buf + i + k + 32u));
            __m256i v2 = _mm256_loadu_si256((const __m256i *)(const void *)(buf + i + k + 64u));
            __m256i v3 = _mm256_loadu_si256((const __m256i *)(const void *)(buf + i + k + 96u));
            a0 = _mm256_sub_epi8(a0, _mm256_cmpeq_epi8(v0, v_nl));
            a1 = _mm256_sub_epi8(a1, _mm256_cmpeq_epi8(v1, v_nl));
            a2 = _mm256_sub_epi8(a2, _mm256_cmpeq_epi8(v2, v_nl));
            a3 = _mm256_sub_epi8(a3, _mm256_cmpeq_epi8(v3, v_nl));
            or0 = _mm256_or_si256(or0, _mm256_or_si256(v0, v1));
            or1 = _mm256_or_si256(or1, _mm256_or_si256(v2, v3));
        }
        if (AG_LIKELY(_mm256_movemask_epi8(_mm256_or_si256(or0, or1)) == 0)) {
            __m256i s = _mm256_add_epi64(
                _mm256_add_epi64(_mm256_sad_epu8(a0, zero), _mm256_sad_epu8(a1, zero)),
                _mm256_add_epi64(_mm256_sad_epu8(a2, zero), _mm256_sad_epu8(a3, zero)));
            uint64_t lanes[4];
            _mm256_storeu_si256((__m256i *)(void *)lanes, s);
            lines += lanes[0] + lanes[1] + lanes[2] + lanes[3];
            chars += (uint64_t)blk;
            i += blk;
        } else {
            size_t sub = blk;
            if (i + sub < len) {
                size_t back = simd_utf8_trailing_incomplete(buf + i, sub);
                if (back > 0u && back < sub) {
                    sub -= back;
                }
            }
            lines += count_lines_avx2(buf + i, sub);
            chars += count_chars_utf8_scalar(buf + i, sub);
            i += sub;
        }
    }
    if (i < len) {
        for (size_t k = i; k < len; ++k) {
            lines += (uint64_t)(buf[k] == '\n');
        }
        chars += count_chars_utf8_scalar(buf + i, len - i);
    }
    *out_lines = lines;
    *out_chars = chars;
}
#endif

#if defined(CWC_X86_DISPATCH) || defined(CWC_X86_STATIC_AVX512)
CWC_TARGET_AVX512 static void count_lines_chars_avx512(const uint8_t *buf, size_t len,
                                                       uint64_t *out_lines, uint64_t *out_chars) {
    uint64_t lines = 0;
    uint64_t chars = 0;
    size_t i = 0;
    const __m512i v_nl = _mm512_set1_epi8('\n');

    while (i + 256u <= len) {
        size_t blk = len - i;
        if (blk > 4096u) {
            blk = 4096u;
        }
        blk &= ~(size_t)255u;

        uint64_t blk_lines = 0;
        __m512i or0 = _mm512_setzero_si512();
        __m512i or1 = _mm512_setzero_si512();
        for (size_t k = 0; k < blk; k += 256u) {
            __m512i v0 = _mm512_loadu_si512((const void *)(buf + i + k));
            __m512i v1 = _mm512_loadu_si512((const void *)(buf + i + k + 64u));
            __m512i v2 = _mm512_loadu_si512((const void *)(buf + i + k + 128u));
            __m512i v3 = _mm512_loadu_si512((const void *)(buf + i + k + 192u));
            blk_lines += (uint64_t)__builtin_popcountll((uint64_t)_mm512_cmpeq_epi8_mask(v0, v_nl)) +
                         (uint64_t)__builtin_popcountll((uint64_t)_mm512_cmpeq_epi8_mask(v1, v_nl)) +
                         (uint64_t)__builtin_popcountll((uint64_t)_mm512_cmpeq_epi8_mask(v2, v_nl)) +
                         (uint64_t)__builtin_popcountll((uint64_t)_mm512_cmpeq_epi8_mask(v3, v_nl));
            or0 = _mm512_or_si512(or0, _mm512_or_si512(v0, v1));
            or1 = _mm512_or_si512(or1, _mm512_or_si512(v2, v3));
        }
        if (AG_LIKELY(_mm512_movepi8_mask(_mm512_or_si512(or0, or1)) == 0ULL)) {
            lines += blk_lines;
            chars += (uint64_t)blk;
            i += blk;
        } else {
            size_t sub = blk;
            if (i + sub < len) {
                size_t back = simd_utf8_trailing_incomplete(buf + i, sub);
                if (back > 0u && back < sub) {
                    sub -= back;
                }
            }
            lines += (sub == blk) ? blk_lines : count_lines_avx512(buf + i, sub);
            chars += count_chars_utf8_scalar(buf + i, sub);
            i += sub;
        }
    }
    if (i < len) {
        for (size_t k = i; k < len; ++k) {
            lines += (uint64_t)(buf[k] == '\n');
        }
        chars += count_chars_utf8_scalar(buf + i, len - i);
    }
    *out_lines = lines;
    *out_chars = chars;
}
#endif
#endif // CWC_USE_X86

void cwc_count_lines_chars(const uint8_t *buf, size_t len, uint64_t *out_lines,
                           uint64_t *out_chars) {
#if defined(CWC_USE_NEON)
    uint64_t lines = 0;
    uint64_t chars = 0;
    size_t i = 0;
    const uint8x16_t v_nl = vdupq_n_u8('\n');

    while (i + 64u <= len) {
        size_t blk = len - i;
        if (blk > 4096u) {
            blk = 4096u;
        }
        blk &= ~(size_t)63u;

        uint8x16_t lacc0 = vdupq_n_u8(0);
        uint8x16_t lacc1 = vdupq_n_u8(0);
        uint8x16_t or_all = vdupq_n_u8(0);
        for (size_t k = 0; k < blk; k += 64u) {
            uint8x16_t v0 = vld1q_u8(buf + i + k);
            uint8x16_t v1 = vld1q_u8(buf + i + k + 16u);
            uint8x16_t v2 = vld1q_u8(buf + i + k + 32u);
            uint8x16_t v3 = vld1q_u8(buf + i + k + 48u);
            lacc0 = vsubq_u8(lacc0, vceqq_u8(v0, v_nl));
            lacc1 = vsubq_u8(lacc1, vceqq_u8(v1, v_nl));
            lacc0 = vsubq_u8(lacc0, vceqq_u8(v2, v_nl));
            lacc1 = vsubq_u8(lacc1, vceqq_u8(v3, v_nl));
            or_all = vorrq_u8(or_all, vorrq_u8(vorrq_u8(v0, v1), vorrq_u8(v2, v3)));
        }
        if (AG_LIKELY(vmaxvq_u8(or_all) < 0x80u)) {
            lines += (uint64_t)vaddlvq_u16(vpadalq_u8(vpaddlq_u8(lacc0), lacc1));
            chars += (uint64_t)blk;
            i += blk;
        } else {
            size_t sub = blk;
            if (i + sub < len) {
                size_t back = simd_utf8_trailing_incomplete(buf + i, sub);
                if (back > 0u && back < sub) {
                    sub -= back;
                }
            }
            lines += cwc_count_lines(buf + i, sub);
            uint64_t sub_chars = 0;
            if (AG_LIKELY(neon_validate_and_count_utf8(buf + i, sub, &sub_chars))) {
                chars += sub_chars;
            } else {
                chars += count_chars_utf8_scalar(buf + i, sub);
            }
            i += sub;
        }
    }
    if (i < len) {
        for (size_t k = i; k < len; ++k) {
            lines += (uint64_t)(buf[k] == '\n');
        }
        chars += count_chars_utf8_scalar(buf + i, len - i);
    }
    *out_lines = lines;
    *out_chars = chars;
#elif defined(CWC_USE_X86)
#if defined(CWC_X86_STATIC_AVX512)
    count_lines_chars_avx512(buf, len, out_lines, out_chars);
#elif defined(CWC_X86_STATIC_AVX2)
    count_lines_chars_avx2(buf, len, out_lines, out_chars);
#else
    uint32_t caps = cwc_x86_detect_caps();
    if (len >= 256u && (caps & CWC_X86_AVX512BW) != 0u) {
        count_lines_chars_avx512(buf, len, out_lines, out_chars);
        return;
    }
    if ((caps & CWC_X86_AVX2) != 0u) {
        count_lines_chars_avx2(buf, len, out_lines, out_chars);
        return;
    }
    count_lines_chars_sse2(buf, len, out_lines, out_chars);
#endif
#else
    *out_lines = cwc_count_lines(buf, len);
    *out_chars = cwc_count_chars(buf, len);
#endif
}

// ---------------------------------------------------------------------------
// Kernel 3b: cwc_count_words_only (-w alone, skips newline comparison)
// ---------------------------------------------------------------------------

#if defined(CWC_USE_X86)
#if defined(CWC_X86_DISPATCH)
static uint64_t count_words_only_sse2(const uint8_t *buf, size_t len) {
    uint64_t words = 0;
    size_t i = 0;
    const __m128i v_space = _mm_set1_epi8(' ');
    const __m128i v_sub137 = _mm_set1_epi8((char)(9u + 128u));
    const __m128i v_m123 = _mm_set1_epi8(-123);
    uint32_t prev_bit = 1u;

    while (i + 16u <= len) {
        __m128i v = _mm_loadu_si128((const __m128i *)(const void *)(buf + i));
        __m128i ws = _mm_or_si128(_mm_cmpeq_epi8(v, v_space),
                                  _mm_cmpgt_epi8(v_m123, _mm_sub_epi8(v, v_sub137)));
        uint32_t m = (uint32_t)_mm_movemask_epi8(ws);
        uint32_t prev_m = ((m << 1) | prev_bit) & 0xFFFFu;
        prev_bit = (m >> 15) & 1u;
        words += (uint64_t)__builtin_popcount(prev_m & ~m & 0xFFFFu);
        i += 16u;
    }
    uint8_t prev_ws = (uint8_t)prev_bit;
    for (; i < len; ++i) {
        uint8_t w = CWC_WS_LUT[buf[i]];
        words += (uint64_t)(prev_ws & (w ^ 1u));
        prev_ws = w;
    }
    return words;
}
#endif

#if defined(CWC_X86_DISPATCH) || defined(CWC_X86_STATIC_AVX2)
CWC_TARGET_AVX2 static uint64_t count_words_only_avx2(const uint8_t *buf, size_t len) {
    uint64_t words = 0;
    size_t i = 0;
    const __m256i v_space = _mm256_set1_epi8(' ');
    const __m256i v_sub137 = _mm256_set1_epi8((char)(9u + 128u));
    const __m256i v_m123 = _mm256_set1_epi8(-123);
    uint64_t prev_bit = 1ULL;

    while (i + 64u <= len) {
        __m256i v0 = _mm256_loadu_si256((const __m256i *)(const void *)(buf + i));
        __m256i v1 = _mm256_loadu_si256((const __m256i *)(const void *)(buf + i + 32u));
        __m256i ws0 = _mm256_or_si256(_mm256_cmpeq_epi8(v0, v_space),
                                      _mm256_cmpgt_epi8(v_m123, _mm256_sub_epi8(v0, v_sub137)));
        __m256i ws1 = _mm256_or_si256(_mm256_cmpeq_epi8(v1, v_space),
                                      _mm256_cmpgt_epi8(v_m123, _mm256_sub_epi8(v1, v_sub137)));
        uint64_t m0 = (uint64_t)(uint32_t)_mm256_movemask_epi8(ws0);
        uint64_t m1 = (uint64_t)(uint32_t)_mm256_movemask_epi8(ws1);
        uint64_t m = m0 | (m1 << 32);
        uint64_t prev_m = (m << 1) | prev_bit;
        prev_bit = m >> 63;
        words += (uint64_t)__builtin_popcountll(prev_m & ~m);
        i += 64u;
    }
    while (i + 32u <= len) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(const void *)(buf + i));
        __m256i ws = _mm256_or_si256(_mm256_cmpeq_epi8(v, v_space),
                                     _mm256_cmpgt_epi8(v_m123, _mm256_sub_epi8(v, v_sub137)));
        uint32_t m = (uint32_t)_mm256_movemask_epi8(ws);
        uint32_t prev_m = (m << 1) | (uint32_t)prev_bit;
        prev_bit = (uint64_t)(m >> 31);
        words += (uint64_t)__builtin_popcount(prev_m & ~m);
        i += 32u;
    }
    uint8_t prev_ws = (uint8_t)prev_bit;
    for (; i < len; ++i) {
        uint8_t w = CWC_WS_LUT[buf[i]];
        words += (uint64_t)(prev_ws & (w ^ 1u));
        prev_ws = w;
    }
    return words;
}
#endif

#if defined(CWC_X86_DISPATCH) || defined(CWC_X86_STATIC_AVX512)
CWC_TARGET_AVX512 static uint64_t count_words_only_avx512(const uint8_t *buf, size_t len) {
    uint64_t words = 0;
    size_t i = 0;
    const __m512i v_space = _mm512_set1_epi8(' ');
    const __m512i v_nine = _mm512_set1_epi8(9);
    const __m512i v_four = _mm512_set1_epi8(4);
    uint64_t prev_bit = 1ULL;

    while (i + 64u <= len) {
        __m512i v = _mm512_loadu_si512((const void *)(buf + i));
        uint64_t m = (uint64_t)_mm512_cmpeq_epi8_mask(v, v_space) |
                     (uint64_t)_mm512_cmple_epu8_mask(_mm512_sub_epi8(v, v_nine), v_four);
        uint64_t prev_m = (m << 1) | prev_bit;
        prev_bit = m >> 63;
        words += (uint64_t)__builtin_popcountll(prev_m & ~m);
        i += 64u;
    }
    uint8_t prev_ws = (uint8_t)prev_bit;
    for (; i < len; ++i) {
        uint8_t w = CWC_WS_LUT[buf[i]];
        words += (uint64_t)(prev_ws & (w ^ 1u));
        prev_ws = w;
    }
    return words;
}
#endif
#endif // CWC_USE_X86

void cwc_count_words_only(const uint8_t *buf, size_t len, cwc_chunk_res_t *out) {
    out->bytes = (uint64_t)len;
    if (len == 0u) {
        out->words = 0u;
        out->first_is_ws = true;
        out->last_is_ws = true;
        return;
    }

    out->first_is_ws = cwc_is_ws_byte(buf[0]);
    out->last_is_ws = cwc_is_ws_byte(buf[len - 1u]);

#if defined(CWC_USE_X86)
#if defined(CWC_X86_STATIC_AVX512)
    out->words = count_words_only_avx512(buf, len);
#elif defined(CWC_X86_STATIC_AVX2)
    out->words = count_words_only_avx2(buf, len);
#else
    uint32_t caps = cwc_x86_detect_caps();
    if (len >= 64u && (caps & CWC_X86_AVX512BW) != 0u) {
        out->words = count_words_only_avx512(buf, len);
    } else if ((caps & CWC_X86_AVX2) != 0u) {
        out->words = count_words_only_avx2(buf, len);
    } else {
        out->words = count_words_only_sse2(buf, len);
    }
#endif
    return;
#else
    uint64_t words = 0;
    size_t i = 0;
    uint8_t prev_ws_scalar = 1u;

#if defined(CWC_USE_NEON)
    const uint8x16_t v_space = vdupq_n_u8(' ');
    const uint8x16_t v_nine = vdupq_n_u8(9u);
    const uint8x16_t v_four = vdupq_n_u8(4u);
    uint8x16_t prev_ws = vdupq_n_u8(0xFFu);

    while (i + 64u <= len) {
        size_t iters = (len - i) / 64u;
        if (iters > 255u) {
            iters = 255u;
        }
        uint8x16_t wacc0 = vdupq_n_u8(0);
        uint8x16_t wacc1 = vdupq_n_u8(0);
        uint8x16_t wacc2 = vdupq_n_u8(0);
        uint8x16_t wacc3 = vdupq_n_u8(0);

        for (size_t k = 0; k < iters; ++k) {
            uint8x16_t v0 = vld1q_u8(buf + i);
            uint8x16_t v1 = vld1q_u8(buf + i + 16u);
            uint8x16_t v2 = vld1q_u8(buf + i + 32u);
            uint8x16_t v3 = vld1q_u8(buf + i + 48u);

            uint8x16_t ws0 =
                vorrq_u8(vceqq_u8(v0, v_space), vcleq_u8(vsubq_u8(v0, v_nine), v_four));
            uint8x16_t ws1 =
                vorrq_u8(vceqq_u8(v1, v_space), vcleq_u8(vsubq_u8(v1, v_nine), v_four));
            uint8x16_t ws2 =
                vorrq_u8(vceqq_u8(v2, v_space), vcleq_u8(vsubq_u8(v2, v_nine), v_four));
            uint8x16_t ws3 =
                vorrq_u8(vceqq_u8(v3, v_space), vcleq_u8(vsubq_u8(v3, v_nine), v_four));

            uint8x16_t p0 = vextq_u8(prev_ws, ws0, 15);
            uint8x16_t p1 = vextq_u8(ws0, ws1, 15);
            uint8x16_t p2 = vextq_u8(ws1, ws2, 15);
            uint8x16_t p3 = vextq_u8(ws2, ws3, 15);
            prev_ws = ws3;

            wacc0 = vsubq_u8(wacc0, vbicq_u8(p0, ws0));
            wacc1 = vsubq_u8(wacc1, vbicq_u8(p1, ws1));
            wacc2 = vsubq_u8(wacc2, vbicq_u8(p2, ws2));
            wacc3 = vsubq_u8(wacc3, vbicq_u8(p3, ws3));

            i += 64u;
        }
        uint16x8_t s16 = vpaddlq_u8(wacc0);
        s16 = vpadalq_u8(s16, wacc1);
        s16 = vpadalq_u8(s16, wacc2);
        s16 = vpadalq_u8(s16, wacc3);
        words += (uint64_t)vaddlvq_u16(s16);
    }
    if (i + 16u <= len) {
        uint8x16_t wacc = vdupq_n_u8(0);
        while (i + 16u <= len) {
            uint8x16_t v = vld1q_u8(buf + i);
            uint8x16_t ws = vorrq_u8(vceqq_u8(v, v_space), vcleq_u8(vsubq_u8(v, v_nine), v_four));
            uint8x16_t p = vextq_u8(prev_ws, ws, 15);
            prev_ws = ws;
            wacc = vsubq_u8(wacc, vbicq_u8(p, ws));
            i += 16u;
        }
        words += (uint64_t)vaddlvq_u8(wacc);
    }
    prev_ws_scalar = (uint8_t)(vgetq_lane_u8(prev_ws, 15) & 1u);
#endif

    for (; i < len; ++i) {
        uint8_t w = CWC_WS_LUT[buf[i]];
        words += (uint64_t)(prev_ws_scalar & (w ^ 1u));
        prev_ws_scalar = w;
    }
    out->words = words;
#endif
}

// ---------------------------------------------------------------------------
// Kernel 4: cwc_count_words_lines (-w and default -l -w -c combined!)
// ---------------------------------------------------------------------------

#if defined(CWC_USE_X86)
#if defined(CWC_X86_DISPATCH)
static void count_words_lines_sse2(const uint8_t *buf, size_t len, uint64_t *out_lines,
                                   uint64_t *out_words) {
    uint64_t lines = 0;
    uint64_t words = 0;
    size_t i = 0;
    const __m128i v_space = _mm_set1_epi8(' ');
    const __m128i v_sub137 = _mm_set1_epi8((char)(9u + 128u));
    const __m128i v_m123 = _mm_set1_epi8(-123);
    const __m128i v_nl = _mm_set1_epi8('\n');
    uint32_t prev_bit = 1u;

    while (i + 16u <= len) {
        __m128i v = _mm_loadu_si128((const __m128i *)(const void *)(buf + i));
        __m128i ws = _mm_or_si128(_mm_cmpeq_epi8(v, v_space),
                                  _mm_cmpgt_epi8(v_m123, _mm_sub_epi8(v, v_sub137)));
        uint32_t m = (uint32_t)_mm_movemask_epi8(ws);
        uint32_t prev_m = ((m << 1) | prev_bit) & 0xFFFFu;
        prev_bit = (m >> 15) & 1u;
        words += (uint64_t)__builtin_popcount(prev_m & ~m & 0xFFFFu);
        lines += (uint64_t)__builtin_popcount((uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(v, v_nl)));
        i += 16u;
    }
    uint8_t prev_ws = (uint8_t)prev_bit;
    for (; i < len; ++i) {
        uint8_t b = buf[i];
        uint8_t w = CWC_WS_LUT[b];
        words += (uint64_t)(prev_ws & (w ^ 1u));
        lines += (uint64_t)(b == '\n');
        prev_ws = w;
    }
    *out_lines = lines;
    *out_words = words;
}
#endif

#if defined(CWC_X86_DISPATCH) || defined(CWC_X86_STATIC_AVX2)
CWC_TARGET_AVX2 static void count_words_lines_avx2(const uint8_t *buf, size_t len,
                                                   uint64_t *out_lines, uint64_t *out_words) {
    uint64_t lines = 0;
    uint64_t words = 0;
    size_t i = 0;
    const __m256i v_space = _mm256_set1_epi8(' ');
    const __m256i v_sub137 = _mm256_set1_epi8((char)(9u + 128u));
    const __m256i v_m123 = _mm256_set1_epi8(-123);
    const __m256i v_nl = _mm256_set1_epi8('\n');
    uint64_t prev_bit = 1ULL;

    while (i + 64u <= len) {
        __m256i v0 = _mm256_loadu_si256((const __m256i *)(const void *)(buf + i));
        __m256i v1 = _mm256_loadu_si256((const __m256i *)(const void *)(buf + i + 32u));

        __m256i ws0 = _mm256_or_si256(_mm256_cmpeq_epi8(v0, v_space),
                                      _mm256_cmpgt_epi8(v_m123, _mm256_sub_epi8(v0, v_sub137)));
        __m256i ws1 = _mm256_or_si256(_mm256_cmpeq_epi8(v1, v_space),
                                      _mm256_cmpgt_epi8(v_m123, _mm256_sub_epi8(v1, v_sub137)));

        uint64_t m0 = (uint64_t)(uint32_t)_mm256_movemask_epi8(ws0);
        uint64_t m1 = (uint64_t)(uint32_t)_mm256_movemask_epi8(ws1);
        uint64_t m = m0 | (m1 << 32);
        uint64_t prev_m = (m << 1) | prev_bit;
        prev_bit = m >> 63;
        words += (uint64_t)__builtin_popcountll(prev_m & ~m);

        uint64_t nl0 = (uint64_t)(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v0, v_nl));
        uint64_t nl1 = (uint64_t)(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v1, v_nl));
        lines += (uint64_t)__builtin_popcountll(nl0 | (nl1 << 32));
        i += 64u;
    }
    while (i + 32u <= len) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(const void *)(buf + i));
        __m256i ws = _mm256_or_si256(_mm256_cmpeq_epi8(v, v_space),
                                     _mm256_cmpgt_epi8(v_m123, _mm256_sub_epi8(v, v_sub137)));
        uint32_t m = (uint32_t)_mm256_movemask_epi8(ws);
        uint32_t prev_m = (m << 1) | (uint32_t)prev_bit;
        prev_bit = (uint64_t)(m >> 31);
        words += (uint64_t)__builtin_popcount(prev_m & ~m);
        lines +=
            (uint64_t)__builtin_popcount((uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, v_nl)));
        i += 32u;
    }
    uint8_t prev_ws = (uint8_t)prev_bit;
    for (; i < len; ++i) {
        uint8_t b = buf[i];
        uint8_t w = CWC_WS_LUT[b];
        words += (uint64_t)(prev_ws & (w ^ 1u));
        lines += (uint64_t)(b == '\n');
        prev_ws = w;
    }
    *out_lines = lines;
    *out_words = words;
}
#endif

#if defined(CWC_X86_DISPATCH) || defined(CWC_X86_STATIC_AVX512)
CWC_TARGET_AVX512 static void count_words_lines_avx512(const uint8_t *buf, size_t len,
                                                       uint64_t *out_lines, uint64_t *out_words) {
    uint64_t lines = 0;
    uint64_t words = 0;
    size_t i = 0;
    const __m512i v_space = _mm512_set1_epi8(' ');
    const __m512i v_nine = _mm512_set1_epi8(9);
    const __m512i v_four = _mm512_set1_epi8(4);
    const __m512i v_nl = _mm512_set1_epi8('\n');
    uint64_t prev_bit = 1ULL;

    while (i + 64u <= len) {
        __m512i v = _mm512_loadu_si512((const void *)(buf + i));
        uint64_t m = (uint64_t)_mm512_cmpeq_epi8_mask(v, v_space) |
                     (uint64_t)_mm512_cmple_epu8_mask(_mm512_sub_epi8(v, v_nine), v_four);
        uint64_t prev_m = (m << 1) | prev_bit;
        prev_bit = m >> 63;
        words += (uint64_t)__builtin_popcountll(prev_m & ~m);
        lines += (uint64_t)__builtin_popcountll((uint64_t)_mm512_cmpeq_epi8_mask(v, v_nl));
        i += 64u;
    }
    uint8_t prev_ws = (uint8_t)prev_bit;
    for (; i < len; ++i) {
        uint8_t b = buf[i];
        uint8_t w = CWC_WS_LUT[b];
        words += (uint64_t)(prev_ws & (w ^ 1u));
        lines += (uint64_t)(b == '\n');
        prev_ws = w;
    }
    *out_lines = lines;
    *out_words = words;
}
#endif
#endif // CWC_USE_X86

void cwc_count_words_lines(const uint8_t *buf, size_t len, cwc_chunk_res_t *out) {
    out->bytes = (uint64_t)len;
    if (len == 0) {
        out->lines = 0;
        out->words = 0;
        out->first_is_ws = true;
        out->last_is_ws = true;
        return;
    }

    out->first_is_ws = cwc_is_ws_byte(buf[0]);
    out->last_is_ws = cwc_is_ws_byte(buf[len - 1u]);

#if defined(CWC_USE_X86)
#if defined(CWC_X86_STATIC_AVX512)
    count_words_lines_avx512(buf, len, &out->lines, &out->words);
#elif defined(CWC_X86_STATIC_AVX2)
    count_words_lines_avx2(buf, len, &out->lines, &out->words);
#else
    uint32_t caps = cwc_x86_detect_caps();
    if (len >= 64u && (caps & CWC_X86_AVX512BW) != 0u) {
        count_words_lines_avx512(buf, len, &out->lines, &out->words);
    } else if ((caps & CWC_X86_AVX2) != 0u) {
        count_words_lines_avx2(buf, len, &out->lines, &out->words);
    } else {
        count_words_lines_sse2(buf, len, &out->lines, &out->words);
    }
#endif
    return;
#else
    uint64_t lines = 0;
    uint64_t words = 0;
    size_t i = 0;
    uint8_t prev_ws_scalar = 1u; // Assume whitespace before chunk start; caller adjusts on join

#if defined(CWC_USE_NEON)
    const uint8x16_t v_space = vdupq_n_u8(' ');
    const uint8x16_t v_nine = vdupq_n_u8(9u);
    const uint8x16_t v_four = vdupq_n_u8(4u);
    const uint8x16_t v_nl = vdupq_n_u8('\n');
    uint8x16_t prev_ws = vdupq_n_u8(0xFFu);

    while (i + 64u <= len) {
        size_t iters = (len - i) / 64u;
        if (iters > 127u) {
            iters = 127u;
        }
        uint8x16_t wacc0 = vdupq_n_u8(0);
        uint8x16_t wacc1 = vdupq_n_u8(0);
        uint8x16_t lacc0 = vdupq_n_u8(0);
        uint8x16_t lacc1 = vdupq_n_u8(0);

        for (size_t k = 0; k < iters; ++k) {
            uint8x16_t v0 = vld1q_u8(buf + i);
            uint8x16_t v1 = vld1q_u8(buf + i + 16u);
            uint8x16_t v2 = vld1q_u8(buf + i + 32u);
            uint8x16_t v3 = vld1q_u8(buf + i + 48u);

            uint8x16_t ws0 =
                vorrq_u8(vceqq_u8(v0, v_space), vcleq_u8(vsubq_u8(v0, v_nine), v_four));
            uint8x16_t ws1 =
                vorrq_u8(vceqq_u8(v1, v_space), vcleq_u8(vsubq_u8(v1, v_nine), v_four));
            uint8x16_t ws2 =
                vorrq_u8(vceqq_u8(v2, v_space), vcleq_u8(vsubq_u8(v2, v_nine), v_four));
            uint8x16_t ws3 =
                vorrq_u8(vceqq_u8(v3, v_space), vcleq_u8(vsubq_u8(v3, v_nine), v_four));

            uint8x16_t p0 = vextq_u8(prev_ws, ws0, 15);
            uint8x16_t p1 = vextq_u8(ws0, ws1, 15);
            uint8x16_t p2 = vextq_u8(ws1, ws2, 15);
            uint8x16_t p3 = vextq_u8(ws2, ws3, 15);
            prev_ws = ws3;

            wacc0 = vsubq_u8(wacc0, vbicq_u8(p0, ws0));
            wacc1 = vsubq_u8(wacc1, vbicq_u8(p1, ws1));
            wacc0 = vsubq_u8(wacc0, vbicq_u8(p2, ws2));
            wacc1 = vsubq_u8(wacc1, vbicq_u8(p3, ws3));

            lacc0 = vsubq_u8(lacc0, vceqq_u8(v0, v_nl));
            lacc1 = vsubq_u8(lacc1, vceqq_u8(v1, v_nl));
            lacc0 = vsubq_u8(lacc0, vceqq_u8(v2, v_nl));
            lacc1 = vsubq_u8(lacc1, vceqq_u8(v3, v_nl));

            i += 64u;
        }

        words += (uint64_t)vaddlvq_u16(vpadalq_u8(vpaddlq_u8(wacc0), wacc1));
        lines += (uint64_t)vaddlvq_u16(vpadalq_u8(vpaddlq_u8(lacc0), lacc1));
    }

    if (i + 16u <= len) {
        uint8x16_t wacc = vdupq_n_u8(0);
        uint8x16_t lacc = vdupq_n_u8(0);
        while (i + 16u <= len) {
            uint8x16_t v = vld1q_u8(buf + i);
            uint8x16_t ws = vorrq_u8(vceqq_u8(v, v_space), vcleq_u8(vsubq_u8(v, v_nine), v_four));
            uint8x16_t p = vextq_u8(prev_ws, ws, 15);
            prev_ws = ws;
            wacc = vsubq_u8(wacc, vbicq_u8(p, ws));
            lacc = vsubq_u8(lacc, vceqq_u8(v, v_nl));
            i += 16u;
        }
        words += (uint64_t)vaddlvq_u8(wacc);
        lines += (uint64_t)vaddlvq_u8(lacc);
    }

    prev_ws_scalar = (uint8_t)(vgetq_lane_u8(prev_ws, 15) & 1u);
#endif

    // Branchless scalar tail (also serves as portable fallback)
    for (; i < len; ++i) {
        uint8_t b = buf[i];
        uint8_t w = CWC_WS_LUT[b];
        words += (uint64_t)(prev_ws_scalar & (w ^ 1u));
        lines += (uint64_t)(b == '\n');
        prev_ws_scalar = w;
    }

    out->lines = lines;
    out->words = words;
#endif
}

// ---------------------------------------------------------------------------
// Kernel 5: cwc_count_words_lines_chars (-w -m / -l -w -m single pass)
// ---------------------------------------------------------------------------

void cwc_count_words_lines_chars(const uint8_t *buf, size_t len, cwc_chunk_res_t *out) {
    out->bytes = (uint64_t)len;
    if (len == 0u) {
        out->lines = 0;
        out->words = 0;
        out->chars = 0;
        out->first_is_ws = true;
        out->last_is_ws = true;
        return;
    }

    out->first_is_ws = cwc_is_ws_byte(buf[0]);
    out->last_is_ws = cwc_is_ws_byte(buf[len - 1u]);

    uint64_t lines = 0;
    uint64_t words = 0;
    uint64_t chars = 0;
    size_t i = 0;
    uint8_t prev_ws_scalar = 1u;

#if defined(CWC_USE_NEON)
    const uint8x16_t v_space = vdupq_n_u8(' ');
    const uint8x16_t v_nine = vdupq_n_u8(9u);
    const uint8x16_t v_four = vdupq_n_u8(4u);
    const uint8x16_t v_nl = vdupq_n_u8('\n');
    uint8x16_t prev_ws = vdupq_n_u8(0xFFu);

    while (i + 64u <= len) {
        size_t blk = len - i;
        if (blk > 4096u) {
            blk = 4096u;
        }
        blk &= ~(size_t)63u;

        uint8x16_t wacc0 = vdupq_n_u8(0);
        uint8x16_t wacc1 = vdupq_n_u8(0);
        uint8x16_t lacc0 = vdupq_n_u8(0);
        uint8x16_t lacc1 = vdupq_n_u8(0);
        uint8x16_t or_all = vdupq_n_u8(0);
        uint8x16_t saved_prev_ws = prev_ws;

        for (size_t k = 0; k < blk; k += 64u) {
            uint8x16_t v0 = vld1q_u8(buf + i + k);
            uint8x16_t v1 = vld1q_u8(buf + i + k + 16u);
            uint8x16_t v2 = vld1q_u8(buf + i + k + 32u);
            uint8x16_t v3 = vld1q_u8(buf + i + k + 48u);

            uint8x16_t ws0 =
                vorrq_u8(vceqq_u8(v0, v_space), vcleq_u8(vsubq_u8(v0, v_nine), v_four));
            uint8x16_t ws1 =
                vorrq_u8(vceqq_u8(v1, v_space), vcleq_u8(vsubq_u8(v1, v_nine), v_four));
            uint8x16_t ws2 =
                vorrq_u8(vceqq_u8(v2, v_space), vcleq_u8(vsubq_u8(v2, v_nine), v_four));
            uint8x16_t ws3 =
                vorrq_u8(vceqq_u8(v3, v_space), vcleq_u8(vsubq_u8(v3, v_nine), v_four));

            uint8x16_t p0 = vextq_u8(prev_ws, ws0, 15);
            uint8x16_t p1 = vextq_u8(ws0, ws1, 15);
            uint8x16_t p2 = vextq_u8(ws1, ws2, 15);
            uint8x16_t p3 = vextq_u8(ws2, ws3, 15);
            prev_ws = ws3;

            wacc0 = vsubq_u8(wacc0, vbicq_u8(p0, ws0));
            wacc1 = vsubq_u8(wacc1, vbicq_u8(p1, ws1));
            wacc0 = vsubq_u8(wacc0, vbicq_u8(p2, ws2));
            wacc1 = vsubq_u8(wacc1, vbicq_u8(p3, ws3));

            lacc0 = vsubq_u8(lacc0, vceqq_u8(v0, v_nl));
            lacc1 = vsubq_u8(lacc1, vceqq_u8(v1, v_nl));
            lacc0 = vsubq_u8(lacc0, vceqq_u8(v2, v_nl));
            lacc1 = vsubq_u8(lacc1, vceqq_u8(v3, v_nl));

            or_all = vorrq_u8(or_all, vorrq_u8(vorrq_u8(v0, v1), vorrq_u8(v2, v3)));
        }

        if (AG_LIKELY(vmaxvq_u8(or_all) < 0x80u)) {
            words += (uint64_t)vaddlvq_u16(vpadalq_u8(vpaddlq_u8(wacc0), wacc1));
            lines += (uint64_t)vaddlvq_u16(vpadalq_u8(vpaddlq_u8(lacc0), lacc1));
            chars += (uint64_t)blk;
            i += blk;
        } else {
            size_t sub = blk;
            if (i + sub < len) {
                size_t back = simd_utf8_trailing_incomplete(buf + i, sub);
                if (back > 0u && back < sub) {
                    sub -= back;
                }
            }
            if (sub == blk) {
                words += (uint64_t)vaddlvq_u16(vpadalq_u8(vpaddlq_u8(wacc0), wacc1));
                lines += (uint64_t)vaddlvq_u16(vpadalq_u8(vpaddlq_u8(lacc0), lacc1));
            } else {
                // Recompute words/lines for shortened sub-block to keep exact boundary state
                uint8_t pws = (uint8_t)(vgetq_lane_u8(saved_prev_ws, 15) & 1u);
                cwc_chunk_res_t tmp;
                cwc_count_words_lines(buf + i, sub, &tmp);
                words += tmp.words;
                if (pws == 0u && !tmp.first_is_ws) {
                    words -= 1u;
                }
                lines += tmp.lines;
                prev_ws = vdupq_n_u8(tmp.last_is_ws ? 0xFFu : 0u);
            }
            uint64_t sub_chars = 0;
            if (AG_LIKELY(neon_validate_and_count_utf8(buf + i, sub, &sub_chars))) {
                chars += sub_chars;
            } else {
                chars += count_chars_utf8_scalar(buf + i, sub);
            }
            i += sub;
        }
    }
    prev_ws_scalar = (uint8_t)(vgetq_lane_u8(prev_ws, 15) & 1u);

    if (i < len) {
        for (size_t k = i; k < len; ++k) {
            uint8_t b = buf[k];
            uint8_t w = CWC_WS_LUT[b];
            words += (uint64_t)(prev_ws_scalar & (w ^ 1u));
            lines += (uint64_t)(b == '\n');
            prev_ws_scalar = w;
        }
        chars += count_chars_utf8_scalar(buf + i, len - i);
    }

    out->lines = lines;
    out->words = words;
    out->chars = chars;
#else
    cwc_count_words_lines(buf, len, out);
    out->chars = cwc_count_chars(buf, len);
    (void)lines;
    (void)words;
    (void)chars;
    (void)i;
    (void)prev_ws_scalar;
#endif
}

// ---------------------------------------------------------------------------
// Kernel 6: cwc_scan_max_line (-L) — associative SIMD max display width
// ---------------------------------------------------------------------------

typedef struct {
    bool has_reset;
    bool prefix_has_tab;
    uint64_t prefix_before_tab;
    uint64_t prefix_after_tab;
    uint64_t inner_max;
    uint64_t cur_col;
} cwc_ml_state_t;

#define CWC_ML_ON_RESET(st)                                                                        \
    do {                                                                                           \
        if (!(st)->has_reset) {                                                                    \
            (st)->has_reset = true;                                                                \
            if ((st)->prefix_has_tab) {                                                            \
                (st)->prefix_after_tab = (st)->cur_col;                                            \
            } else {                                                                               \
                (st)->prefix_before_tab = (st)->cur_col;                                           \
            }                                                                                      \
        } else if ((st)->cur_col > (st)->inner_max) {                                              \
            (st)->inner_max = (st)->cur_col;                                                       \
        }                                                                                          \
        (st)->cur_col = 0;                                                                         \
    } while (0)

static inline void ml_on_reset(cwc_ml_state_t *st) {
    CWC_ML_ON_RESET(st);
}

static inline void ml_on_tab(cwc_ml_state_t *st) {
    if (!st->has_reset && !st->prefix_has_tab) {
        st->prefix_has_tab = true;
        st->prefix_before_tab = st->cur_col;
        st->cur_col = 0;
    } else {
        st->cur_col = (st->cur_col & ~7ULL) + 8ULL;
    }
}

static const uint8_t *ml_scan_scalar_range(cwc_ml_state_t *st, const uint8_t *p,
                                           const uint8_t *stop, const uint8_t *end,
                                           bool c_locale) {
    while (p < stop) {
        uint8_t b = *p;
        if (AG_LIKELY(b >= 0x20u && b <= 0x7Eu)) {
            st->cur_col += 1u;
            p++;
        } else if (b == '\n' || b == '\r' || b == '\f') {
            ml_on_reset(st);
            p++;
        } else if (b == '\t') {
            ml_on_tab(st);
            p++;
        } else if (b < 0x80u || c_locale) {
            // Non-printable ASCII control char (or non-ASCII byte in C locale): width 0
            p++;
        } else {
            uint32_t w = 0;
            size_t step = cwc_decode_utf8_width(p, end, &w);
            st->cur_col += w;
            p += step;
        }
    }
    return p;
}

#if defined(CWC_USE_X86)
#if defined(CWC_X86_DISPATCH)
static const uint8_t *scan_max_line_sse2(cwc_ml_state_t *st, const uint8_t *p, const uint8_t *end,
                                         bool c_locale) {
    const __m128i v_sub_a0 = _mm_set1_epi8((char)0xA0u);
    const __m128i v_m34 = _mm_set1_epi8(-34);
    const __m128i v_nl = _mm_set1_epi8('\n');

    while (p + 16u <= end) {
        __m128i v = _mm_loadu_si128((const __m128i *)(const void *)p);
        __m128i is_spec = _mm_cmpgt_epi8(_mm_sub_epi8(v, v_sub_a0), v_m34);
        uint32_t spec_mask = (uint32_t)_mm_movemask_epi8(is_spec);
        if (spec_mask == 0u) {
            st->cur_col += 16u;
            p += 16u;
            continue;
        }
        uint32_t nl_mask = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(v, v_nl));
        if (AG_LIKELY((spec_mask & ~nl_mask) == 0u)) {
            uint32_t prev_pos = 0;
            while (nl_mask != 0u) {
                uint32_t pos = (uint32_t)__builtin_ctz(nl_mask);
                st->cur_col += (uint64_t)(pos - prev_pos);
                CWC_ML_ON_RESET(st);
                prev_pos = pos + 1u;
                nl_mask &= nl_mask - 1u;
            }
            st->cur_col += (uint64_t)(16u - prev_pos);
            p += 16u;
        } else {
            p = ml_scan_scalar_range(st, p, p + 16u, end, c_locale);
        }
    }
    return p;
}
#endif

#if defined(CWC_X86_DISPATCH) || defined(CWC_X86_STATIC_AVX2)
CWC_TARGET_AVX2 static const uint8_t *scan_max_line_avx2(cwc_ml_state_t *st, const uint8_t *p,
                                                         const uint8_t *end, bool c_locale) {
    const __m256i v_sub_a0 = _mm256_set1_epi8((char)0xA0u);
    const __m256i v_m34 = _mm256_set1_epi8(-34);
    const __m256i v_nl = _mm256_set1_epi8('\n');

    while (p + 32u <= end) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(const void *)p);
        __m256i is_spec = _mm256_cmpgt_epi8(_mm256_sub_epi8(v, v_sub_a0), v_m34);
        uint32_t spec_mask = (uint32_t)_mm256_movemask_epi8(is_spec);
        if (spec_mask == 0u) {
            st->cur_col += 32u;
            p += 32u;
            continue;
        }
        uint32_t nl_mask = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, v_nl));
        if (AG_LIKELY((spec_mask & ~nl_mask) == 0u)) {
            uint32_t prev_pos = 0;
            while (nl_mask != 0u) {
                uint32_t pos = (uint32_t)__builtin_ctz(nl_mask);
                st->cur_col += (uint64_t)(pos - prev_pos);
                CWC_ML_ON_RESET(st);
                prev_pos = pos + 1u;
                nl_mask &= nl_mask - 1u;
            }
            st->cur_col += (uint64_t)(32u - prev_pos);
            p += 32u;
        } else {
            p = ml_scan_scalar_range(st, p, p + 32u, end, c_locale);
        }
    }
    return p;
}
#endif

#if defined(CWC_X86_DISPATCH) || defined(CWC_X86_STATIC_AVX512)
CWC_TARGET_AVX512 static const uint8_t *scan_max_line_avx512(cwc_ml_state_t *st, const uint8_t *p,
                                                             const uint8_t *end, bool c_locale) {
    const __m512i v_sub_a0 = _mm512_set1_epi8((char)0xA0u);
    const __m512i v_m34 = _mm512_set1_epi8(-34);
    const __m512i v_nl = _mm512_set1_epi8('\n');

    while (p + 64u <= end) {
        __m512i v = _mm512_loadu_si512((const void *)p);
        uint64_t spec_mask =
            (uint64_t)_mm512_cmpgt_epi8_mask(_mm512_sub_epi8(v, v_sub_a0), v_m34);
        if (spec_mask == 0ULL) {
            st->cur_col += 64u;
            p += 64u;
            continue;
        }
        uint64_t nl_mask = (uint64_t)_mm512_cmpeq_epi8_mask(v, v_nl);
        if (AG_LIKELY((spec_mask & ~nl_mask) == 0ULL)) {
            uint32_t prev_pos = 0;
            while (nl_mask != 0ULL) {
                uint32_t pos = (uint32_t)__builtin_ctzll(nl_mask);
                st->cur_col += (uint64_t)(pos - prev_pos);
                CWC_ML_ON_RESET(st);
                prev_pos = pos + 1u;
                nl_mask &= nl_mask - 1ULL;
            }
            st->cur_col += (uint64_t)(64u - prev_pos);
            p += 64u;
        } else {
            p = ml_scan_scalar_range(st, p, p + 64u, end, c_locale);
        }
    }
    return p;
}
#endif
#endif // CWC_USE_X86

void cwc_scan_max_line_ex(const uint8_t *buf, size_t len, bool c_locale, cwc_chunk_res_t *out) {
    cwc_ml_state_t st = {
        .has_reset = false,
        .prefix_has_tab = false,
        .prefix_before_tab = 0,
        .prefix_after_tab = 0,
        .inner_max = 0,
        .cur_col = 0,
    };

    const uint8_t *p = buf;
    const uint8_t *end = buf + len;

#if defined(CWC_USE_NEON)
    static const uint8_t k_bitmask[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
    const uint8x16_t v_0x20 = vdupq_n_u8(0x20u);
    const uint8x16_t v_0x5E = vdupq_n_u8(0x5Eu);
    const uint8x16_t v_nl = vdupq_n_u8('\n');
    const uint8x16_t v_bits = vld1q_u8(k_bitmask);

    // 64-byte NEON movemask fast path for printable ASCII + '\n'
    while (p + 64u <= end) {
        uint8x16_t v0 = vld1q_u8(p);
        uint8x16_t v1 = vld1q_u8(p + 16u);
        uint8x16_t v2 = vld1q_u8(p + 32u);
        uint8x16_t v3 = vld1q_u8(p + 48u);

        uint8x16_t s0 = vcgtq_u8(vsubq_u8(v0, v_0x20), v_0x5E);
        uint8x16_t s1 = vcgtq_u8(vsubq_u8(v1, v_0x20), v_0x5E);
        uint8x16_t s2 = vcgtq_u8(vsubq_u8(v2, v_0x20), v_0x5E);
        uint8x16_t s3 = vcgtq_u8(vsubq_u8(v3, v_0x20), v_0x5E);

        uint8x16_t nl0 = vceqq_u8(v0, v_nl);
        uint8x16_t nl1 = vceqq_u8(v1, v_nl);
        uint8x16_t nl2 = vceqq_u8(v2, v_nl);
        uint8x16_t nl3 = vceqq_u8(v3, v_nl);

        uint8x16_t non_nl = vorrq_u8(vorrq_u8(vbicq_u8(s0, nl0), vbicq_u8(s1, nl1)),
                                     vorrq_u8(vbicq_u8(s2, nl2), vbicq_u8(s3, nl3)));
        if (AG_LIKELY(vmaxvq_u8(non_nl) == 0u)) {
            uint8x16_t p0 = vpaddq_u8(vandq_u8(nl0, v_bits), vandq_u8(nl1, v_bits));
            uint8x16_t p1 = vpaddq_u8(vandq_u8(nl2, v_bits), vandq_u8(nl3, v_bits));
            uint8x16_t q0 = vpaddq_u8(p0, p1);
            uint8x8_t r0 = vpadd_u8(vget_low_u8(q0), vget_high_u8(q0));
            uint64_t nl_mask = vget_lane_u64(vreinterpret_u64_u8(r0), 0);
            if (nl_mask == 0ULL) {
                st.cur_col += 64u;
            } else {
                uint32_t prev_pos = 0;
                do {
                    uint32_t pos = (uint32_t)__builtin_ctzll(nl_mask);
                    st.cur_col += (uint64_t)(pos - prev_pos);
                    ml_on_reset(&st);
                    prev_pos = pos + 1u;
                    nl_mask &= nl_mask - 1ULL;
                } while (nl_mask != 0ULL);
                st.cur_col += (uint64_t)(64u - prev_pos);
            }
            p += 64u;
        } else {
            p = ml_scan_scalar_range(&st, p, p + 64u, end, c_locale);
        }
    }

    while (p + 16u <= end) {
        uint8x16_t v = vld1q_u8(p);
        uint8x16_t is_spec = vcgtq_u8(vsubq_u8(v, v_0x20), v_0x5E);
        if (vmaxvq_u8(is_spec) == 0u) {
            st.cur_col += 16u;
            p += 16u;
            continue;
        }

        uint8x16_t is_nl = vceqq_u8(v, v_nl);
        uint8x16_t non_nl_spec = vbicq_u8(is_spec, is_nl);
        if (AG_LIKELY(vmaxvq_u8(non_nl_spec) == 0u)) {
            uint8x8_t nib = vshrn_n_u16(vreinterpretq_u16_u8(is_nl), 4);
            uint64_t nl_bits = vget_lane_u64(vreinterpret_u64_u8(nib), 0);
            uint32_t prev_pos = 0;
            while (nl_bits != 0ULL) {
                uint32_t pos = (uint32_t)__builtin_ctzll(nl_bits) >> 2;
                st.cur_col += (uint64_t)(pos - prev_pos);
                ml_on_reset(&st);
                prev_pos = pos + 1u;
                nl_bits ^= (0xFULL << (pos << 2));
            }
            st.cur_col += (uint64_t)(16u - prev_pos);
            p += 16u;
        } else {
            p = ml_scan_scalar_range(&st, p, p + 16u, end, c_locale);
        }
    }

#elif defined(CWC_USE_X86)
#if defined(CWC_X86_STATIC_AVX512)
    p = scan_max_line_avx512(&st, p, end, c_locale);
#elif defined(CWC_X86_STATIC_AVX2)
    p = scan_max_line_avx2(&st, p, end, c_locale);
#else
    uint32_t caps = cwc_x86_detect_caps();
    if (len >= 64u && (caps & CWC_X86_AVX512BW) != 0u) {
        p = scan_max_line_avx512(&st, p, end, c_locale);
    } else if ((caps & CWC_X86_AVX2) != 0u) {
        p = scan_max_line_avx2(&st, p, end, c_locale);
    } else {
        p = scan_max_line_sse2(&st, p, end, c_locale);
    }
#endif
#endif

    (void)ml_scan_scalar_range(&st, p, end, end, c_locale);

    out->has_reset = st.has_reset;
    out->prefix_has_tab = st.prefix_has_tab;
    if (!st.has_reset) {
        if (st.prefix_has_tab) {
            out->prefix_before_tab = st.prefix_before_tab;
            out->prefix_after_tab = st.cur_col;
        } else {
            out->prefix_before_tab = st.cur_col;
            out->prefix_after_tab = 0;
        }
        out->suffix_len = 0;
    } else {
        out->prefix_before_tab = st.prefix_before_tab;
        out->prefix_after_tab = st.prefix_after_tab;
        out->suffix_len = st.cur_col;
    }
    out->inner_max = st.inner_max;
}

void cwc_scan_max_line(const uint8_t *buf, size_t len, cwc_chunk_res_t *out) {
    cwc_scan_max_line_ex(buf, len, false, out);
}

// ---------------------------------------------------------------------------
// Unified chunk dispatcher (picks fastest single-pass kernel combination)
// ---------------------------------------------------------------------------

void cwc_scan_chunk(const uint8_t *buf, size_t len, uint32_t flags, cwc_chunk_res_t *out) {
    memset(out, 0, sizeof(*out));
    out->bytes = (uint64_t)len;
    if (len == 0u) {
        out->first_is_ws = true;
        out->last_is_ws = true;
        return;
    }

    bool c_locale = (flags & CWC_FLAG_C_LOCALE) != 0u;
    bool need_l = (flags & CWC_FLAG_LINES) != 0u;
    bool need_w = (flags & CWC_FLAG_WORDS) != 0u;
    bool need_m = (flags & CWC_FLAG_CHARS) != 0u;
    bool need_L = (flags & CWC_FLAG_MAX_LINE) != 0u;

    if (c_locale && need_m) {
        out->chars = (uint64_t)len;
        need_m = false;
    }

    if (need_w) {
        if (need_m) {
            cwc_count_words_lines_chars(buf, len, out);
        } else if (need_l) {
            cwc_count_words_lines(buf, len, out);
        } else {
            cwc_count_words_only(buf, len, out);
        }
    } else if (need_l && need_m) {
        cwc_count_lines_chars(buf, len, &out->lines, &out->chars);
    } else if (need_l) {
        out->lines = cwc_count_lines(buf, len);
    } else if (need_m) {
        out->chars = cwc_count_chars(buf, len);
    }

    if (need_L) {
        cwc_scan_max_line_ex(buf, len, c_locale, out);
    }
}

// ---------------------------------------------------------------------------
// Portable scalar reference implementation (for unit parity tests)
// ---------------------------------------------------------------------------

void cwc_scan_chunk_scalar(const uint8_t *buf, size_t len, uint32_t flags, cwc_chunk_res_t *out) {
    memset(out, 0, sizeof(*out));
    out->bytes = (uint64_t)len;
    if (len == 0u) {
        out->first_is_ws = true;
        out->last_is_ws = true;
        return;
    }

    out->first_is_ws = cwc_is_ws_byte(buf[0]);
    out->last_is_ws = cwc_is_ws_byte(buf[len - 1u]);

    bool c_locale = (flags & CWC_FLAG_C_LOCALE) != 0u;
    uint64_t lines = 0;
    uint64_t words = 0;
    uint8_t prev_ws = 1u;

    for (size_t i = 0; i < len; ++i) {
        uint8_t b = buf[i];
        lines += (uint64_t)(b == '\n');
        uint8_t w = CWC_WS_LUT[b];
        words += (uint64_t)(prev_ws & (w ^ 1u));
        prev_ws = w;
    }

    if ((flags & CWC_FLAG_LINES) != 0u) {
        out->lines = lines;
    }
    if ((flags & CWC_FLAG_WORDS) != 0u) {
        out->words = words;
    }
    if ((flags & CWC_FLAG_CHARS) != 0u) {
        out->chars = c_locale ? (uint64_t)len : count_chars_utf8_scalar(buf, len);
    }

    if ((flags & CWC_FLAG_MAX_LINE) != 0u) {
        cwc_ml_state_t st = {0};
        (void)ml_scan_scalar_range(&st, buf, buf + len, buf + len, c_locale);
        out->has_reset = st.has_reset;
        out->prefix_has_tab = st.prefix_has_tab;
        if (!st.has_reset) {
            if (st.prefix_has_tab) {
                out->prefix_before_tab = st.prefix_before_tab;
                out->prefix_after_tab = st.cur_col;
            } else {
                out->prefix_before_tab = st.cur_col;
                out->prefix_after_tab = 0;
            }
            out->suffix_len = 0;
        } else {
            out->prefix_before_tab = st.prefix_before_tab;
            out->prefix_after_tab = st.prefix_after_tab;
            out->suffix_len = st.cur_col;
        }
        out->inner_max = st.inner_max;
    }
}
