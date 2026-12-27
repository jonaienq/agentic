#include "simd.h"

#if defined(__aarch64__)
#include <arm_neon.h>
#if defined(__ARM_FEATURE_SVE2)
#include <arm_sve.h>
#define CAWK_HAVE_SVE2_STATIC 1
#define CAWK_HAVE_SVE2_RUNTIME 0
#elif defined(__linux__) && defined(__has_include)
#if __has_include(<arm_sve.h>) && __has_include(<sys/auxv.h>) &&                                    \
    (defined(__clang__) || (defined(__GNUC__) && __GNUC__ >= 12))
#include <arm_sve.h>
#include <sys/auxv.h>
#define CAWK_HAVE_SVE2_STATIC 0
#define CAWK_HAVE_SVE2_RUNTIME 1
#ifndef CAWK_HWCAP2_SVE2
#define CAWK_HWCAP2_SVE2 (1UL << 1)
#endif
#else
#define CAWK_HAVE_SVE2_STATIC 0
#define CAWK_HAVE_SVE2_RUNTIME 0
#endif
#else
#define CAWK_HAVE_SVE2_STATIC 0
#define CAWK_HAVE_SVE2_RUNTIME 0
#endif
#elif defined(__x86_64__)
#include <immintrin.h>
#elif defined(__riscv) && defined(__riscv_v)
#include <riscv_vector.h>
#endif

// ============================================================================
// Byte frequency ranking table (lower = rarer) for 2-byte SIMD literal filter
// ============================================================================

static const uint8_t CAWK_BYTE_FREQ[256] = {
    // 0x00 - 0x0F (control chars: very rare, except \t=0x09, \n=0x0A, \r=0x0D)
    4,   2,   2,   2,   2,   2,   2,   2,   2,   215, 218, 3,   3,   160, 2,   2,
    // 0x10 - 0x1F
    2,   2,   2,   2,   2,   2,   2,   2,   2,   2,   2,   4,   2,   2,   2,   2,
    // 0x20 - 0x2F (' ' .. '/')
    255, 45,  140, 60,  55,  50,  52,  90,  110, 110, 75,  65,  202, 216, 222, 224,
    // 0x30 - 0x3F ('0' .. '?')
    234, 214, 210, 195, 190, 188, 184, 180, 182, 186, 200, 120, 85,  130, 85,  60,
    // 0x40 - 0x4F ('@' .. 'O')
    58,  138, 108, 132, 126, 144, 112, 106, 114, 134, 70,  86,  122, 120, 128, 130,
    // 0x50 - 0x5F ('P' .. '_')
    118, 56,  128, 136, 140, 104, 88,  102, 72,  90,  62,  100, 78,  100, 48,  175,
    // 0x60 - 0x6F ('`' .. 'o')
    40,  245, 170, 210, 225, 250, 185, 178, 228, 241, 68,  148, 226, 206, 239, 243,
    // 0x70 - 0x7F ('p' .. DEL)
    204, 54,  235, 237, 248, 208, 156, 172, 82,  176, 64,  76,  74,  76,  42,  2,
    // 0x80 - 0xFF (non-ASCII bytes: rare in ASCII/UTF-8 logs)
    16,  16,  16,  16,  16,  16,  16,  16,  16,  16,  16,  16,  16,  16,  16,  16,
    16,  16,  16,  16,  16,  16,  16,  16,  16,  16,  16,  16,  16,  16,  16,  16,
    16,  16,  16,  16,  16,  16,  16,  16,  16,  16,  16,  16,  16,  16,  16,  16,
    16,  16,  16,  16,  16,  16,  16,  16,  16,  16,  16,  16,  16,  16,  16,  16,
    24,  24,  24,  24,  24,  24,  24,  24,  24,  24,  24,  24,  24,  24,  24,  24,
    24,  24,  24,  24,  24,  24,  24,  24,  24,  24,  24,  24,  24,  24,  24,  24,
    20,  20,  20,  20,  20,  20,  20,  20,  20,  20,  20,  20,  20,  20,  20,  20,
    18,  18,  18,  18,  18,  18,  18,  18,  18,  18,  18,  18,  18,  18,  18,  18,
};

void cawk_lit_finder_init(cawk_lit_finder_t *f, const char *needle, size_t len) {
    f->needle = needle;
    f->len = len;
    if (len == 0) {
        f->off0 = 0;
        f->off1 = 0;
        f->b0 = 0;
        f->b1 = 0;
        return;
    }
    if (len == 1) {
        f->off0 = 0;
        f->off1 = 0;
        f->b0 = (uint8_t)needle[0];
        f->b1 = (uint8_t)needle[0];
        return;
    }

    size_t best0 = 0;
    uint8_t rank0 = CAWK_BYTE_FREQ[(uint8_t)needle[0]];
    for (size_t i = 1; i < len; ++i) {
        uint8_t r = CAWK_BYTE_FREQ[(uint8_t)needle[i]];
        if (r < rank0) {
            rank0 = r;
            best0 = i;
        }
    }

    uint8_t b0 = (uint8_t)needle[best0];
    size_t best1 = (best0 == 0) ? (len - 1) : 0;
    uint8_t rank1 = 255;
    bool found_diff = false;
    for (size_t i = 0; i < len; ++i) {
        if (i == best0) {
            continue;
        }
        uint8_t b = (uint8_t)needle[i];
        uint8_t r = CAWK_BYTE_FREQ[b];
        if (b != b0) {
            if (!found_diff || r < rank1) {
                found_diff = true;
                rank1 = r;
                best1 = i;
            }
        }
    }

    f->off0 = best0;
    f->off1 = best1;
    f->b0 = b0;
    f->b1 = (uint8_t)needle[best1];
}

// ============================================================================
// ARM64: NEON + SVE2 (compile-time & Linux getauxval(AT_HWCAP2) runtime)
// ============================================================================

#if defined(__aarch64__)

static const uint8_t NEON_BITMASK_16[16] = {
    1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128,
};

CAWK_INLINE uint64_t neon_movemask4(uint8x16_t v) {
    uint8x8_t nib = vshrn_n_u16(vreinterpretq_u16_u8(v), 4);
    return vget_lane_u64(vreinterpret_u64_u8(nib), 0);
}

// Pack two 16-bit byte-equality masks into a single uint32_t:
// low 16 bits = mask(a), high 16 bits = mask(b).
CAWK_INLINE uint32_t neon_movemask16_pair(uint8x16_t a, uint8x16_t b, uint8x16_t vbm) {
    uint8x16_t ma = vandq_u8(a, vbm);
    uint8x16_t mb = vandq_u8(b, vbm);
    uint8x16_t p1 = vpaddq_u8(ma, mb);
    uint8x16_t p2 = vpaddq_u8(p1, p1);
    uint8x16_t p3 = vpaddq_u8(p2, p2);
    return vgetq_lane_u32(vreinterpretq_u32_u8(p3), 0);
}

static const char *memchr_neon(const char *buf, uint8_t needle, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    const uint8_t *end = p + len;
    uint8x16_t vn = vdupq_n_u8(needle);

    while (p + 64 <= end) {
        uint8x16_t c0 = vceqq_u8(vld1q_u8(p), vn);
        uint8x16_t c1 = vceqq_u8(vld1q_u8(p + 16), vn);
        uint8x16_t c2 = vceqq_u8(vld1q_u8(p + 32), vn);
        uint8x16_t c3 = vceqq_u8(vld1q_u8(p + 48), vn);
        uint8x16_t any = vorrq_u8(vorrq_u8(c0, c1), vorrq_u8(c2, c3));
        if (CAWK_UNLIKELY(vmaxvq_u8(any) != 0)) {
            uint64_t m = neon_movemask4(c0);
            if (m != 0) {
                return (const char *)(p + ((unsigned)__builtin_ctzll(m) >> 2));
            }
            m = neon_movemask4(c1);
            if (m != 0) {
                return (const char *)(p + 16 + ((unsigned)__builtin_ctzll(m) >> 2));
            }
            m = neon_movemask4(c2);
            if (m != 0) {
                return (const char *)(p + 32 + ((unsigned)__builtin_ctzll(m) >> 2));
            }
            m = neon_movemask4(c3);
            return (const char *)(p + 48 + ((unsigned)__builtin_ctzll(m) >> 2));
        }
        p += 64;
    }

    while (p + 16 <= end) {
        uint8x16_t c = vceqq_u8(vld1q_u8(p), vn);
        uint64_t m = neon_movemask4(c);
        if (m != 0) {
            return (const char *)(p + ((unsigned)__builtin_ctzll(m) >> 2));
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

static const char *memrchr_neon(const char *buf, uint8_t needle, size_t len) {
    const uint8_t *start = (const uint8_t *)buf;
    const uint8_t *p = start + len;
    uint8x16_t vn = vdupq_n_u8(needle);

    while (p - start >= 64) {
        p -= 64;
        uint8x16_t c3 = vceqq_u8(vld1q_u8(p + 48), vn);
        uint8x16_t c2 = vceqq_u8(vld1q_u8(p + 32), vn);
        uint8x16_t c1 = vceqq_u8(vld1q_u8(p + 16), vn);
        uint8x16_t c0 = vceqq_u8(vld1q_u8(p), vn);
        uint8x16_t any = vorrq_u8(vorrq_u8(c0, c1), vorrq_u8(c2, c3));
        if (CAWK_UNLIKELY(vmaxvq_u8(any) != 0)) {
            uint64_t m = neon_movemask4(c3);
            if (m != 0) {
                return (const char *)(p + 48 + (15u - ((unsigned)__builtin_clzll(m) >> 2)));
            }
            m = neon_movemask4(c2);
            if (m != 0) {
                return (const char *)(p + 32 + (15u - ((unsigned)__builtin_clzll(m) >> 2)));
            }
            m = neon_movemask4(c1);
            if (m != 0) {
                return (const char *)(p + 16 + (15u - ((unsigned)__builtin_clzll(m) >> 2)));
            }
            m = neon_movemask4(c0);
            return (const char *)(p + (15u - ((unsigned)__builtin_clzll(m) >> 2)));
        }
    }

    while (p - start >= 16) {
        p -= 16;
        uint8x16_t c = vceqq_u8(vld1q_u8(p), vn);
        uint64_t m = neon_movemask4(c);
        if (m != 0) {
            return (const char *)(p + (15u - ((unsigned)__builtin_clzll(m) >> 2)));
        }
    }

    while (p > start) {
        --p;
        if (*p == needle) {
            return (const char *)p;
        }
    }
    return nullptr;
}

static const char *skip_sp_tab_neon(const char *p, const char *end) {
    uint8x16_t vsp = vdupq_n_u8(' ');
    uint8x16_t vtab = vdupq_n_u8('\t');
    const uint8_t *cur = (const uint8_t *)p;
    const uint8_t *e = (const uint8_t *)end;

    while (cur + 16 <= e) {
        uint8x16_t v = vld1q_u8(cur);
        uint8x16_t is_ws = vorrq_u8(vceqq_u8(v, vsp), vceqq_u8(v, vtab));
        uint64_t m = neon_movemask4(vmvnq_u8(is_ws));
        if (m != 0) {
            return (const char *)(cur + ((unsigned)__builtin_ctzll(m) >> 2));
        }
        cur += 16;
    }

    while (cur < e && (*cur == ' ' || *cur == '\t')) {
        ++cur;
    }
    return (const char *)cur;
}

static const char *find_sp_tab_neon(const char *p, const char *end) {
    uint8x16_t vsp = vdupq_n_u8(' ');
    uint8x16_t vtab = vdupq_n_u8('\t');
    const uint8_t *cur = (const uint8_t *)p;
    const uint8_t *e = (const uint8_t *)end;

    while (cur + 16 <= e) {
        uint8x16_t v = vld1q_u8(cur);
        uint8x16_t is_ws = vorrq_u8(vceqq_u8(v, vsp), vceqq_u8(v, vtab));
        uint64_t m = neon_movemask4(is_ws);
        if (m != 0) {
            return (const char *)(cur + ((unsigned)__builtin_ctzll(m) >> 2));
        }
        cur += 16;
    }

    while (cur < e && *cur != ' ' && *cur != '\t') {
        ++cur;
    }
    return (const char *)cur;
}

static size_t count_nl_neon(const char *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    const uint8_t *end = p + len;
    uint8x16_t vnl = vdupq_n_u8('\n');
    size_t total = 0;

    while (p + 64 <= end) {
        size_t chunks = (size_t)(end - p) / 64;
        if (chunks > 255) {
            chunks = 255;
        }
        uint8x16_t a0 = vdupq_n_u8(0);
        uint8x16_t a1 = vdupq_n_u8(0);
        uint8x16_t a2 = vdupq_n_u8(0);
        uint8x16_t a3 = vdupq_n_u8(0);
        for (size_t i = 0; i < chunks; ++i) {
            a0 = vsubq_u8(a0, vceqq_u8(vld1q_u8(p), vnl));
            a1 = vsubq_u8(a1, vceqq_u8(vld1q_u8(p + 16), vnl));
            a2 = vsubq_u8(a2, vceqq_u8(vld1q_u8(p + 32), vnl));
            a3 = vsubq_u8(a3, vceqq_u8(vld1q_u8(p + 48), vnl));
            p += 64;
        }
        uint16x8_t sum16 = vaddq_u16(vpaddlq_u8(a0), vpaddlq_u8(a1));
        sum16 = vaddq_u16(sum16, vaddq_u16(vpaddlq_u8(a2), vpaddlq_u8(a3)));
        total += (size_t)vaddlvq_u16(sum16);
    }

    if (p + 16 <= end) {
        uint8x16_t a = vdupq_n_u8(0);
        while (p + 16 <= end) {
            a = vsubq_u8(a, vceqq_u8(vld1q_u8(p), vnl));
            p += 16;
        }
        total += (size_t)vaddlvq_u8(a);
    }

    while (p < end) {
        total += (*p == '\n');
        ++p;
    }
    return total;
}

CAWK_INLINE bool lit_eq_short(const char *hay, const char *needle, size_t nlen) {
    if (CAWK_LIKELY(nlen <= 4u)) {
        if (nlen == 4u) {
            uint32_t a = 0, b = 0;
            memcpy(&a, hay, 4);
            memcpy(&b, needle, 4);
            return a == b;
        }
        if (nlen == 3u) {
            return hay[0] == needle[0] && hay[1] == needle[1] && hay[2] == needle[2];
        }
        return hay[0] == needle[0] && hay[1] == needle[1];
    }
    return memcmp(hay, needle, nlen) == 0;
}

static const char *find_lit_neon(const cawk_lit_finder_t *f, const char *hay, size_t len) {
    const size_t nlen = f->len;
    const size_t off0 = f->off0;
    const size_t off1 = f->off1;
    const uint8_t b0 = f->b0;
    const uint8_t b1 = f->b1;
    const uint8_t *h = (const uint8_t *)hay;
    const size_t max_pos = len - nlen;

    uint8x16_t vb0 = vdupq_n_u8(b0);
    uint8x16_t vb1 = vdupq_n_u8(b1);

    size_t i = 0;
    while (i + 64 <= max_pos + 1) {
        uint8x16_t e0 = vandq_u8(vceqq_u8(vld1q_u8(h + i + off0), vb0),
                                 vceqq_u8(vld1q_u8(h + i + off1), vb1));
        uint8x16_t e1 = vandq_u8(vceqq_u8(vld1q_u8(h + i + 16 + off0), vb0),
                                 vceqq_u8(vld1q_u8(h + i + 16 + off1), vb1));
        uint8x16_t e2 = vandq_u8(vceqq_u8(vld1q_u8(h + i + 32 + off0), vb0),
                                 vceqq_u8(vld1q_u8(h + i + 32 + off1), vb1));
        uint8x16_t e3 = vandq_u8(vceqq_u8(vld1q_u8(h + i + 48 + off0), vb0),
                                 vceqq_u8(vld1q_u8(h + i + 48 + off1), vb1));
        uint8x16_t any = vorrq_u8(vorrq_u8(e0, e1), vorrq_u8(e2, e3));
        if (CAWK_UNLIKELY(vmaxvq_u8(any) != 0)) {
            uint64_t m = neon_movemask4(e0);
            while (m != 0) {
                unsigned lane = (unsigned)__builtin_ctzll(m) >> 2;
                if (lit_eq_short(hay + i + lane, f->needle, nlen)) {
                    return hay + i + lane;
                }
                m &= ~(0xFULL << (lane * 4u));
            }
            m = neon_movemask4(e1);
            while (m != 0) {
                unsigned lane = (unsigned)__builtin_ctzll(m) >> 2;
                if (lit_eq_short(hay + i + 16 + lane, f->needle, nlen)) {
                    return hay + i + 16 + lane;
                }
                m &= ~(0xFULL << (lane * 4u));
            }
            m = neon_movemask4(e2);
            while (m != 0) {
                unsigned lane = (unsigned)__builtin_ctzll(m) >> 2;
                if (lit_eq_short(hay + i + 32 + lane, f->needle, nlen)) {
                    return hay + i + 32 + lane;
                }
                m &= ~(0xFULL << (lane * 4u));
            }
            m = neon_movemask4(e3);
            while (m != 0) {
                unsigned lane = (unsigned)__builtin_ctzll(m) >> 2;
                if (lit_eq_short(hay + i + 48 + lane, f->needle, nlen)) {
                    return hay + i + 48 + lane;
                }
                m &= ~(0xFULL << (lane * 4u));
            }
        }
        i += 64;
    }

    while (i + 16 <= max_pos + 1) {
        uint8x16_t v0 = vld1q_u8(h + i + off0);
        uint8x16_t v1 = vld1q_u8(h + i + off1);
        uint8x16_t eq = vandq_u8(vceqq_u8(v0, vb0), vceqq_u8(v1, vb1));
        uint64_t m = neon_movemask4(eq);
        while (m != 0) {
            unsigned lane = (unsigned)__builtin_ctzll(m) >> 2;
            if (lit_eq_short(hay + i + lane, f->needle, nlen)) {
                return hay + i + lane;
            }
            m &= ~(0xFULL << (lane * 4u));
        }
        i += 16;
    }

    for (; i <= max_pos; ++i) {
        if (h[i + off0] == b0 && h[i + off1] == b1 && lit_eq_short(hay + i, f->needle, nlen)) {
            return hay + i;
        }
    }
    return nullptr;
}

#if CAWK_HAVE_SVE2_STATIC || CAWK_HAVE_SVE2_RUNTIME

#if CAWK_HAVE_SVE2_RUNTIME
#define CAWK_SVE2_ATTR __attribute__((target("+sve2")))
#else
#define CAWK_SVE2_ATTR
#endif

CAWK_SVE2_ATTR static const char *memchr_sve2(const char *buf, uint8_t needle, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t i = 0;
    svuint8_t vn = svdup_n_u8(needle);
    while (i < len) {
        svbool_t pg = svwhilelt_b8(i, len);
        svuint8_t v = svld1_u8(pg, p + i);
        svbool_t eq = svcmpeq_u8(pg, v, vn);
        if (svptest_any(pg, eq)) {
            svbool_t before = svbrkb_b_z(pg, eq);
            return (const char *)(p + i + svcntp_b8(pg, before));
        }
        i += svcntb();
    }
    return nullptr;
}

CAWK_SVE2_ATTR static const char *skip_sp_tab_sve2(const char *p, const char *end) {
    const uint8_t *cur = (const uint8_t *)p;
    size_t len = (size_t)(end - p);
    size_t i = 0;
    svuint8_t vsp = svdup_n_u8(' ');
    svuint8_t vtab = svdup_n_u8('\t');
    while (i < len) {
        svbool_t pg = svwhilelt_b8(i, len);
        svuint8_t v = svld1_u8(pg, cur + i);
        svbool_t is_ws = svorr_b_z(pg, svcmpeq_u8(pg, v, vsp), svcmpeq_u8(pg, v, vtab));
        svbool_t not_ws = svnot_b_z(pg, is_ws);
        if (svptest_any(pg, not_ws)) {
            svbool_t before = svbrkb_b_z(pg, not_ws);
            return (const char *)(cur + i + svcntp_b8(pg, before));
        }
        i += svcntb();
    }
    return end;
}

CAWK_SVE2_ATTR static const char *find_sp_tab_sve2(const char *p, const char *end) {
    const uint8_t *cur = (const uint8_t *)p;
    size_t len = (size_t)(end - p);
    size_t i = 0;
    svuint8_t vsp = svdup_n_u8(' ');
    svuint8_t vtab = svdup_n_u8('\t');
    while (i < len) {
        svbool_t pg = svwhilelt_b8(i, len);
        svuint8_t v = svld1_u8(pg, cur + i);
        svbool_t is_ws = svorr_b_z(pg, svcmpeq_u8(pg, v, vsp), svcmpeq_u8(pg, v, vtab));
        if (svptest_any(pg, is_ws)) {
            svbool_t before = svbrkb_b_z(pg, is_ws);
            return (const char *)(cur + i + svcntp_b8(pg, before));
        }
        i += svcntb();
    }
    return end;
}

CAWK_SVE2_ATTR static size_t count_nl_sve2(const char *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t vl = svcntb();
    size_t i = 0;
    size_t total = 0;
    svuint8_t vnl = svdup_n_u8('\n');
    svbool_t ptrue = svptrue_b8();

    while (i + vl <= len) {
        size_t chunks = (len - i) / vl;
        if (chunks > 255) {
            chunks = 255;
        }
        svuint8_t acc = svdup_n_u8(0);
        for (size_t c = 0; c < chunks; ++c) {
            svuint8_t v = svld1_u8(ptrue, p + i);
            svbool_t eq = svcmpeq_u8(ptrue, v, vnl);
            acc = svadd_u8_m(eq, acc, svdup_n_u8(1));
            i += vl;
        }
        total += (size_t)svaddv_u8(ptrue, acc);
    }

    if (i < len) {
        svbool_t pg = svwhilelt_b8(i, len);
        svuint8_t v = svld1_u8(pg, p + i);
        svbool_t eq = svcmpeq_u8(pg, v, vnl);
        total += (size_t)svcntp_b8(pg, eq);
    }
    return total;
}

CAWK_SVE2_ATTR static const char *find_lit_sve2(const cawk_lit_finder_t *f, const char *hay,
                                                size_t len) {
    const size_t nlen = f->len;
    const size_t off0 = f->off0;
    const size_t off1 = f->off1;
    const uint8_t *h = (const uint8_t *)hay;
    const size_t count = len - nlen + 1;
    const size_t vl = svcntb();
    svuint8_t vb0 = svdup_n_u8(f->b0);
    svuint8_t vb1 = svdup_n_u8(f->b1);

    size_t i = 0;
    while (i < count) {
        svbool_t pg = svwhilelt_b8(i, count);
        svuint8_t v0 = svld1_u8(pg, h + i + off0);
        svuint8_t v1 = svld1_u8(pg, h + i + off1);
        svbool_t eq = svand_b_z(pg, svcmpeq_u8(pg, v0, vb0), svcmpeq_u8(pg, v1, vb1));
        if (svptest_any(pg, eq)) {
            size_t rem = count - i;
            if (rem > vl) {
                rem = vl;
            }
            for (size_t k = 0; k < rem; ++k) {
                if (h[i + k + off0] == f->b0 && h[i + k + off1] == f->b1 &&
                    memcmp(hay + i + k, f->needle, nlen) == 0) {
                    return hay + i + k;
                }
            }
        }
        i += vl;
    }
    return nullptr;
}

#if CAWK_HAVE_SVE2_RUNTIME
static _Atomic uint32_t g_arm_sve2_state = 0; // 0=unknown, 1=no, 2=yes

static bool arm_has_sve2(void) {
    uint32_t s = atomic_load_explicit(&g_arm_sve2_state, memory_order_relaxed);
    if (CAWK_LIKELY(s != 0)) {
        return s == 2;
    }
    unsigned long hwcap2 = getauxval(AT_HWCAP2);
    s = (hwcap2 & CAWK_HWCAP2_SVE2) ? 2u : 1u;
    atomic_store_explicit(&g_arm_sve2_state, s, memory_order_relaxed);
    return s == 2;
}
#endif

#endif // CAWK_HAVE_SVE2_STATIC || CAWK_HAVE_SVE2_RUNTIME

const char *cawk_simd_memchr(const char *buf, uint8_t needle, size_t len) {
#if CAWK_HAVE_SVE2_STATIC
    return memchr_sve2(buf, needle, len);
#elif CAWK_HAVE_SVE2_RUNTIME
    if (CAWK_UNLIKELY(len >= 64 && arm_has_sve2())) {
        return memchr_sve2(buf, needle, len);
    }
    return memchr_neon(buf, needle, len);
#else
    return memchr_neon(buf, needle, len);
#endif
}

const char *cawk_simd_memrchr(const char *buf, uint8_t needle, size_t len) {
    return memrchr_neon(buf, needle, len);
}

const char *cawk_simd_skip_sp_tab(const char *p, const char *end) {
#if CAWK_HAVE_SVE2_STATIC
    return skip_sp_tab_sve2(p, end);
#elif CAWK_HAVE_SVE2_RUNTIME
    if (CAWK_UNLIKELY((size_t)(end - p) >= 64 && arm_has_sve2())) {
        return skip_sp_tab_sve2(p, end);
    }
    return skip_sp_tab_neon(p, end);
#else
    return skip_sp_tab_neon(p, end);
#endif
}

const char *cawk_simd_find_sp_tab(const char *p, const char *end) {
#if CAWK_HAVE_SVE2_STATIC
    return find_sp_tab_sve2(p, end);
#elif CAWK_HAVE_SVE2_RUNTIME
    if (CAWK_UNLIKELY((size_t)(end - p) >= 64 && arm_has_sve2())) {
        return find_sp_tab_sve2(p, end);
    }
    return find_sp_tab_neon(p, end);
#else
    return find_sp_tab_neon(p, end);
#endif
}

size_t cawk_simd_count_nl(const char *buf, size_t len) {
#if CAWK_HAVE_SVE2_STATIC
    return count_nl_sve2(buf, len);
#elif CAWK_HAVE_SVE2_RUNTIME
    if (CAWK_UNLIKELY(len >= 64 && arm_has_sve2())) {
        return count_nl_sve2(buf, len);
    }
    return count_nl_neon(buf, len);
#else
    return count_nl_neon(buf, len);
#endif
}

const char *cawk_simd_find_lit(const cawk_lit_finder_t *f, const char *hay, size_t len) {
    if (CAWK_UNLIKELY(f->len == 0)) {
        return hay;
    }
    if (CAWK_UNLIKELY(len < f->len)) {
        return nullptr;
    }
    if (f->len == 1) {
        return cawk_simd_memchr(hay, f->b0, len);
    }
#if CAWK_HAVE_SVE2_STATIC
    return find_lit_sve2(f, hay, len);
#elif CAWK_HAVE_SVE2_RUNTIME
    if (CAWK_UNLIKELY(len >= 64 && arm_has_sve2())) {
        return find_lit_sve2(f, hay, len);
    }
    return find_lit_neon(f, hay, len);
#else
    return find_lit_neon(f, hay, len);
#endif
}

const char *cawk_simd_ws_field_range(const char *p, const char *end, uint32_t k,
                                     const char **out_fs, const char **out_fe) {
    const uint8_t *cur = (const uint8_t *)p;
    const uint8_t *e = (const uint8_t *)end;
    const uint8x16_t vsp = vdupq_n_u8(' ');
    const uint8x16_t vtab = vdupq_n_u8('\t');
    const uint8x16_t vnl = vdupq_n_u8('\n');
    const uint8x16_t vbm = vld1q_u8(NEON_BITMASK_16);

    uint32_t rem = k;
    uint32_t prev_ws = 1u;

    while (cur + 16 <= e) {
        uint8x16_t v = vld1q_u8(cur);
        uint8x16_t eq_ws = vorrq_u8(vceqq_u8(v, vsp), vceqq_u8(v, vtab));
        uint8x16_t eq_nl = vceqq_u8(v, vnl);
        uint32_t both = neon_movemask16_pair(eq_ws, eq_nl, vbm);
        uint32_t ws_mask = both & 0xFFFFu;
        uint32_t nl_mask = both >> 16;

        if (CAWK_LIKELY(nl_mask == 0)) {
            uint32_t starts = (~ws_mask & 0xFFFFu) & ((ws_mask << 1) | prev_ws);
            uint32_t cnt = (uint32_t)__builtin_popcount(starts);
            if (cnt < rem) {
                rem -= cnt;
                prev_ws = (ws_mask >> 15) & 1u;
                cur += 16;
                continue;
            }
            while (rem > 1u) {
                starts &= starts - 1u;
                --rem;
            }
            unsigned s_off = (unsigned)__builtin_ctz(starts);
            *out_fs = (const char *)(cur + s_off);
            uint32_t after = ws_mask & (~0u << s_off);
            if (CAWK_LIKELY(after != 0)) {
                *out_fe = (const char *)(cur + (unsigned)__builtin_ctz(after));
                cur += 16;
                goto find_nl;
            }
            cur += 16;
            goto find_fe;
        } else {
            unsigned nl_pos = (unsigned)__builtin_ctz(nl_mask);
            const char *next_line = (const char *)(cur + nl_pos + 1u);
            uint32_t line_mask = (1u << nl_pos) - 1u;
            uint32_t ws = ws_mask & line_mask;
            uint32_t starts = (~ws_mask & line_mask) & ((ws << 1) | prev_ws);
            uint32_t cnt = (uint32_t)__builtin_popcount(starts);
            if (CAWK_UNLIKELY(cnt < rem)) {
                *out_fs = (const char *)(cur + nl_pos);
                *out_fe = (const char *)(cur + nl_pos);
                return next_line;
            }
            while (rem > 1u) {
                starts &= starts - 1u;
                --rem;
            }
            unsigned s_off = (unsigned)__builtin_ctz(starts);
            *out_fs = (const char *)(cur + s_off);
            uint32_t after = (ws_mask | nl_mask) & (~0u << s_off);
            *out_fe = (const char *)(cur + (unsigned)__builtin_ctz(after));
            return next_line;
        }
    }

    // Scalar tail for final <16 bytes of sentinel-terminated buffer
    if (!prev_ws) {
        while (*cur != ' ' && *cur != '\t' && *cur != '\n') {
            ++cur;
        }
    }
    for (;;) {
        while (*cur == ' ' || *cur == '\t') {
            ++cur;
        }
        if (*cur == '\n') {
            *out_fs = (const char *)cur;
            *out_fe = (const char *)cur;
            return (const char *)(cur + 1);
        }
        if (rem == 1u) {
            *out_fs = (const char *)cur;
            while (*cur != ' ' && *cur != '\t' && *cur != '\n') {
                ++cur;
            }
            *out_fe = (const char *)cur;
            while (*cur != '\n') {
                ++cur;
            }
            return (const char *)(cur + 1);
        }
        --rem;
        while (*cur != ' ' && *cur != '\t' && *cur != '\n') {
            ++cur;
        }
    }

find_fe:
    while (cur + 16 <= e) {
        uint8x16_t v = vld1q_u8(cur);
        uint8x16_t eq_ws = vorrq_u8(vceqq_u8(v, vsp), vceqq_u8(v, vtab));
        uint8x16_t eq_nl = vceqq_u8(v, vnl);
        uint32_t both = neon_movemask16_pair(eq_ws, eq_nl, vbm);
        uint32_t stop = (both & 0xFFFFu) | (both >> 16);
        if (stop != 0) {
            *out_fe = (const char *)(cur + (unsigned)__builtin_ctz(stop));
            uint32_t nl_mask = both >> 16;
            if (nl_mask != 0) {
                return (const char *)(cur + (unsigned)__builtin_ctz(nl_mask) + 1u);
            }
            cur += 16;
            goto find_nl;
        }
        cur += 16;
    }
    while (*cur != ' ' && *cur != '\t' && *cur != '\n') {
        ++cur;
    }
    *out_fe = (const char *)cur;
    while (*cur != '\n') {
        ++cur;
    }
    return (const char *)(cur + 1);

find_nl:
    while (cur + 16 <= e) {
        uint64_t m = neon_movemask4(vceqq_u8(vld1q_u8(cur), vnl));
        if (m != 0) {
            return (const char *)(cur + ((unsigned)__builtin_ctzll(m) >> 2) + 1u);
        }
        cur += 16;
    }
    while (*cur != '\n') {
        ++cur;
    }
    return (const char *)(cur + 1);
}

const char *cawk_simd_char_field_range(const char *p, const char *end, char sep, uint32_t k,
                                       const char **out_fs, const char **out_fe) {
    const uint8_t *cur = (const uint8_t *)p;
    const uint8_t *e = (const uint8_t *)end;
    const uint8_t u_sep = (uint8_t)sep;
    const uint8x16_t vsep = vdupq_n_u8(u_sep);
    const uint8x16_t vnl = vdupq_n_u8('\n');
    const uint8x16_t vbm = vld1q_u8(NEON_BITMASK_16);

    if (k == 1u) {
        *out_fs = p;
        goto find_fe;
    }

    uint32_t rem = k - 1u;
    while (cur + 16 <= e) {
        uint8x16_t v = vld1q_u8(cur);
        uint8x16_t eq_sep = vceqq_u8(v, vsep);
        uint8x16_t eq_nl = vceqq_u8(v, vnl);
        uint32_t both = neon_movemask16_pair(eq_sep, eq_nl, vbm);
        uint32_t sep_mask = both & 0xFFFFu;
        uint32_t nl_mask = both >> 16;

        if (CAWK_LIKELY(nl_mask == 0)) {
            uint32_t cnt = (uint32_t)__builtin_popcount(sep_mask);
            if (cnt < rem) {
                rem -= cnt;
                cur += 16;
                continue;
            }
            while (rem > 1u) {
                sep_mask &= sep_mask - 1u;
                --rem;
            }
            unsigned d_off = (unsigned)__builtin_ctz(sep_mask);
            *out_fs = (const char *)(cur + d_off + 1u);
            uint32_t after = sep_mask & (sep_mask - 1u);
            if (CAWK_LIKELY(after != 0)) {
                *out_fe = (const char *)(cur + (unsigned)__builtin_ctz(after));
                cur += 16;
                goto find_nl;
            }
            cur += 16;
            goto find_fe;
        } else {
            unsigned nl_pos = (unsigned)__builtin_ctz(nl_mask);
            const char *next_line = (const char *)(cur + nl_pos + 1u);
            uint32_t line_mask = (1u << nl_pos) - 1u;
            uint32_t seps = sep_mask & line_mask;
            uint32_t cnt = (uint32_t)__builtin_popcount(seps);
            if (CAWK_UNLIKELY(cnt < rem)) {
                *out_fs = (const char *)(cur + nl_pos);
                *out_fe = (const char *)(cur + nl_pos);
                return next_line;
            }
            while (rem > 1u) {
                seps &= seps - 1u;
                --rem;
            }
            unsigned d_off = (unsigned)__builtin_ctz(seps);
            *out_fs = (const char *)(cur + d_off + 1u);
            uint32_t after = (seps & (seps - 1u)) | nl_mask;
            *out_fe = (const char *)(cur + (unsigned)__builtin_ctz(after));
            return next_line;
        }
    }

    for (; rem > 0u; --rem) {
        while (*cur != u_sep && *cur != '\n') {
            ++cur;
        }
        if (*cur == '\n') {
            *out_fs = (const char *)cur;
            *out_fe = (const char *)cur;
            return (const char *)(cur + 1);
        }
        ++cur;
    }
    *out_fs = (const char *)cur;

find_fe:
    while (cur + 16 <= e) {
        uint8x16_t v = vld1q_u8(cur);
        uint8x16_t eq_sep = vceqq_u8(v, vsep);
        uint8x16_t eq_nl = vceqq_u8(v, vnl);
        uint32_t both = neon_movemask16_pair(eq_sep, eq_nl, vbm);
        uint32_t stop = (both & 0xFFFFu) | (both >> 16);
        if (stop != 0) {
            *out_fe = (const char *)(cur + (unsigned)__builtin_ctz(stop));
            uint32_t nl_mask = both >> 16;
            if (nl_mask != 0) {
                return (const char *)(cur + (unsigned)__builtin_ctz(nl_mask) + 1u);
            }
            cur += 16;
            goto find_nl;
        }
        cur += 16;
    }
    while (*cur != u_sep && *cur != '\n') {
        ++cur;
    }
    *out_fe = (const char *)cur;
    while (*cur != '\n') {
        ++cur;
    }
    return (const char *)(cur + 1);

find_nl:
    while (cur + 16 <= e) {
        uint64_t m = neon_movemask4(vceqq_u8(vld1q_u8(cur), vnl));
        if (m != 0) {
            return (const char *)(cur + ((unsigned)__builtin_ctzll(m) >> 2) + 1u);
        }
        cur += 16;
    }
    while (*cur != '\n') {
        ++cur;
    }
    return (const char *)(cur + 1);
}

void cawk_simd_count_ws_words(const char *buf, size_t len, uint8_t *io_prev_delim,
                              uint64_t *out_words, uint64_t *out_lines) {
    const uint8_t *p = (const uint8_t *)buf;
    const uint8_t *end = p + len;
    const uint8x16_t vsp = vdupq_n_u8(' ');
    const uint8x16_t vtab = vdupq_n_u8('\t');
    const uint8x16_t vnl = vdupq_n_u8('\n');

    uint8_t prev_d = *io_prev_delim ? 0xFFu : 0x00u;
    uint8x16_t vprev = vdupq_n_u8(prev_d);
    uint64_t words = 0;
    uint64_t lines = 0;

    while (p + 64 <= end) {
        size_t chunks = (size_t)(end - p) / 64;
        if (chunks > 255) {
            chunks = 255;
        }
        uint8x16_t w0 = vdupq_n_u8(0), w1 = vdupq_n_u8(0), w2 = vdupq_n_u8(0), w3 = vdupq_n_u8(0);
        uint8x16_t l0 = vdupq_n_u8(0), l1 = vdupq_n_u8(0), l2 = vdupq_n_u8(0), l3 = vdupq_n_u8(0);
        for (size_t i = 0; i < chunks; ++i) {
            uint8x16_t v0 = vld1q_u8(p);
            uint8x16_t v1 = vld1q_u8(p + 16);
            uint8x16_t v2 = vld1q_u8(p + 32);
            uint8x16_t v3 = vld1q_u8(p + 48);

            uint8x16_t nl0 = vceqq_u8(v0, vnl);
            uint8x16_t nl1 = vceqq_u8(v1, vnl);
            uint8x16_t nl2 = vceqq_u8(v2, vnl);
            uint8x16_t nl3 = vceqq_u8(v3, vnl);

            uint8x16_t d0 = vorrq_u8(vorrq_u8(vceqq_u8(v0, vsp), vceqq_u8(v0, vtab)), nl0);
            uint8x16_t d1 = vorrq_u8(vorrq_u8(vceqq_u8(v1, vsp), vceqq_u8(v1, vtab)), nl1);
            uint8x16_t d2 = vorrq_u8(vorrq_u8(vceqq_u8(v2, vsp), vceqq_u8(v2, vtab)), nl2);
            uint8x16_t d3 = vorrq_u8(vorrq_u8(vceqq_u8(v3, vsp), vceqq_u8(v3, vtab)), nl3);

            uint8x16_t s0 = vbicq_u8(vextq_u8(vprev, d0, 15), d0);
            uint8x16_t s1 = vbicq_u8(vextq_u8(d0, d1, 15), d1);
            uint8x16_t s2 = vbicq_u8(vextq_u8(d1, d2, 15), d2);
            uint8x16_t s3 = vbicq_u8(vextq_u8(d2, d3, 15), d3);
            vprev = d3;

            w0 = vsubq_u8(w0, s0);
            w1 = vsubq_u8(w1, s1);
            w2 = vsubq_u8(w2, s2);
            w3 = vsubq_u8(w3, s3);

            l0 = vsubq_u8(l0, nl0);
            l1 = vsubq_u8(l1, nl1);
            l2 = vsubq_u8(l2, nl2);
            l3 = vsubq_u8(l3, nl3);
            p += 64;
        }
        uint16x8_t sw = vaddq_u16(vaddq_u16(vpaddlq_u8(w0), vpaddlq_u8(w1)),
                                  vaddq_u16(vpaddlq_u8(w2), vpaddlq_u8(w3)));
        uint16x8_t sl = vaddq_u16(vaddq_u16(vpaddlq_u8(l0), vpaddlq_u8(l1)),
                                  vaddq_u16(vpaddlq_u8(l2), vpaddlq_u8(l3)));
        words += (uint64_t)vaddlvq_u16(sw);
        lines += (uint64_t)vaddlvq_u16(sl);
    }

    if (p + 16 <= end) {
        uint8x16_t w = vdupq_n_u8(0);
        uint8x16_t l = vdupq_n_u8(0);
        while (p + 16 <= end) {
            uint8x16_t v = vld1q_u8(p);
            uint8x16_t nl = vceqq_u8(v, vnl);
            uint8x16_t d = vorrq_u8(vorrq_u8(vceqq_u8(v, vsp), vceqq_u8(v, vtab)), nl);
            uint8x16_t s = vbicq_u8(vextq_u8(vprev, d, 15), d);
            vprev = d;
            w = vsubq_u8(w, s);
            l = vsubq_u8(l, nl);
            p += 16;
        }
        words += (uint64_t)vaddlvq_u8(w);
        lines += (uint64_t)vaddlvq_u8(l);
    }

    prev_d = vgetq_lane_u8(vprev, 15);
    while (p < end) {
        uint8_t c = *p++;
        uint8_t is_nl = (c == '\n');
        uint8_t is_d = (c == ' ' || c == '\t' || is_nl) ? 0xFFu : 0x00u;
        if (prev_d && !is_d) {
            words++;
        }
        lines += is_nl;
        prev_d = is_d;
    }

    *io_prev_delim = prev_d ? 1u : 0u;
    *out_words = words;
    *out_lines = lines;
}

void cawk_simd_count_char_nf(const char *buf, size_t len, char sep, uint8_t *io_prev_nl,
                             uint64_t *out_nf, uint64_t *out_lines) {
    const uint8_t *p = (const uint8_t *)buf;
    const uint8_t *end = p + len;
    const uint8_t u_sep = (uint8_t)sep;
    const uint8x16_t vsep = vdupq_n_u8(u_sep);
    const uint8x16_t vnl = vdupq_n_u8('\n');

    uint8_t prev_nl = *io_prev_nl ? 0xFFu : 0x00u;
    uint8x16_t vprev = vdupq_n_u8(prev_nl);
    uint64_t nf = 0;
    uint64_t lines = 0;

    while (p + 64 <= end) {
        size_t chunks = (size_t)(end - p) / 64;
        if (chunks > 127) {
            chunks = 127; // Up to +2 per lane per iter (sep + non-empty line start) -> max 254
        }
        uint8x16_t f0 = vdupq_n_u8(0), f1 = vdupq_n_u8(0), f2 = vdupq_n_u8(0), f3 = vdupq_n_u8(0);
        uint8x16_t l0 = vdupq_n_u8(0), l1 = vdupq_n_u8(0), l2 = vdupq_n_u8(0), l3 = vdupq_n_u8(0);
        for (size_t i = 0; i < chunks; ++i) {
            uint8x16_t v0 = vld1q_u8(p);
            uint8x16_t v1 = vld1q_u8(p + 16);
            uint8x16_t v2 = vld1q_u8(p + 32);
            uint8x16_t v3 = vld1q_u8(p + 48);

            uint8x16_t nl0 = vceqq_u8(v0, vnl);
            uint8x16_t nl1 = vceqq_u8(v1, vnl);
            uint8x16_t nl2 = vceqq_u8(v2, vnl);
            uint8x16_t nl3 = vceqq_u8(v3, vnl);

            uint8x16_t s0 = vbicq_u8(vextq_u8(vprev, nl0, 15), nl0);
            uint8x16_t s1 = vbicq_u8(vextq_u8(nl0, nl1, 15), nl1);
            uint8x16_t s2 = vbicq_u8(vextq_u8(nl1, nl2, 15), nl2);
            uint8x16_t s3 = vbicq_u8(vextq_u8(nl2, nl3, 15), nl3);
            vprev = nl3;

            f0 = vsubq_u8(vsubq_u8(f0, vceqq_u8(v0, vsep)), s0);
            f1 = vsubq_u8(vsubq_u8(f1, vceqq_u8(v1, vsep)), s1);
            f2 = vsubq_u8(vsubq_u8(f2, vceqq_u8(v2, vsep)), s2);
            f3 = vsubq_u8(vsubq_u8(f3, vceqq_u8(v3, vsep)), s3);

            l0 = vsubq_u8(l0, nl0);
            l1 = vsubq_u8(l1, nl1);
            l2 = vsubq_u8(l2, nl2);
            l3 = vsubq_u8(l3, nl3);
            p += 64;
        }
        uint16x8_t sf = vaddq_u16(vaddq_u16(vpaddlq_u8(f0), vpaddlq_u8(f1)),
                                  vaddq_u16(vpaddlq_u8(f2), vpaddlq_u8(f3)));
        uint16x8_t sl = vaddq_u16(vaddq_u16(vpaddlq_u8(l0), vpaddlq_u8(l1)),
                                  vaddq_u16(vpaddlq_u8(l2), vpaddlq_u8(l3)));
        nf += (uint64_t)vaddlvq_u16(sf);
        lines += (uint64_t)vaddlvq_u16(sl);
    }

    if (p + 16 <= end) {
        uint8x16_t f = vdupq_n_u8(0);
        uint8x16_t l = vdupq_n_u8(0);
        while (p + 16 <= end) {
            uint8x16_t v = vld1q_u8(p);
            uint8x16_t nl = vceqq_u8(v, vnl);
            uint8x16_t s = vbicq_u8(vextq_u8(vprev, nl, 15), nl);
            vprev = nl;
            f = vsubq_u8(vsubq_u8(f, vceqq_u8(v, vsep)), s);
            l = vsubq_u8(l, nl);
            p += 16;
        }
        nf += (uint64_t)vaddlvq_u8(f);
        lines += (uint64_t)vaddlvq_u8(l);
    }

    prev_nl = vgetq_lane_u8(vprev, 15);
    while (p < end) {
        uint8_t c = *p++;
        if (c == '\n') {
            lines++;
            prev_nl = 0xFFu;
        } else {
            if (prev_nl) {
                nf++;
            }
            if (c == u_sep) {
                nf++;
            }
            prev_nl = 0x00u;
        }
    }

    *io_prev_nl = prev_nl ? 1u : 0u;
    *out_nf = nf;
    *out_lines = lines;
}

// ============================================================================
// x86-64: AVX-512BW / AVX2 / SSE2 (compile-time + glibc/musl-safe CPUID)
// ============================================================================

#elif defined(__x86_64__)

#if defined(__AVX512F__) && defined(__AVX512BW__)
#define CAWK_X86_STATIC_AVX512 1
#define CAWK_TARGET_AVX512
#elif defined(__AVX2__)
#define CAWK_X86_STATIC_AVX2 1
#define CAWK_TARGET_AVX2
#else
#define CAWK_X86_DISPATCH 1
#define CAWK_TARGET_AVX2 __attribute__((target("avx2,popcnt"), noinline))
#define CAWK_TARGET_AVX512 __attribute__((target("avx512f,avx512bw,popcnt"), noinline))

enum : uint32_t {
    CAWK_X86_INIT = 1u << 0,
    CAWK_X86_AVX2 = 1u << 1,
    CAWK_X86_AVX512BW = 1u << 2,
};

static _Atomic uint32_t g_x86_caps = 0;

static inline void cawk_cpuid(uint32_t leaf, uint32_t subleaf, uint32_t *eax, uint32_t *ebx,
                              uint32_t *ecx, uint32_t *edx) {
    __asm__ volatile("cpuid"
                     : "=a"(*eax), "=b"(*ebx), "=c"(*ecx), "=d"(*edx)
                     : "a"(leaf), "c"(subleaf));
}

static inline uint64_t cawk_xgetbv0(void) {
    uint32_t eax = 0;
    uint32_t edx = 0;
    __asm__ volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0u));
    return ((uint64_t)edx << 32) | eax;
}

static uint32_t x86_detect_caps(void) {
    uint32_t c = atomic_load_explicit(&g_x86_caps, memory_order_relaxed);
    if (CAWK_LIKELY(c != 0)) {
        return c;
    }
    uint32_t caps = CAWK_X86_INIT;
    uint32_t eax = 0, ebx = 0, ecx = 0, edx = 0;
    cawk_cpuid(0, 0, &eax, &ebx, &ecx, &edx);
    if (eax >= 7) {
        cawk_cpuid(1, 0, &eax, &ebx, &ecx, &edx);
        bool popcnt = (ecx & (1u << 23)) != 0;
        bool osxsave = (ecx & (1u << 27)) != 0;
        bool avx = (ecx & (1u << 28)) != 0;
        if (popcnt && osxsave && avx) {
            uint64_t xcr0 = cawk_xgetbv0();
            bool ymm_ok = (xcr0 & 0x6ULL) == 0x6ULL;
            bool zmm_ok = (xcr0 & 0xE6ULL) == 0xE6ULL;
            cawk_cpuid(7, 0, &eax, &ebx, &ecx, &edx);
            if (ymm_ok && (ebx & (1u << 5))) {
                caps |= CAWK_X86_AVX2;
            }
            if (zmm_ok && (ebx & (1u << 16)) && (ebx & (1u << 30))) {
                caps |= CAWK_X86_AVX512BW;
            }
        }
    }
    atomic_store_explicit(&g_x86_caps, caps, memory_order_relaxed);
    return caps;
}
#endif

// --- SSE2 kernels (baseline x86-64) ---
#if defined(CAWK_X86_DISPATCH)

static const char *memchr_sse2(const char *buf, uint8_t needle, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    const uint8_t *end = p + len;
    __m128i vn = _mm_set1_epi8((char)needle);

    while (p + 16 <= end) {
        __m128i v = _mm_loadu_si128((const __m128i *)p);
        uint32_t m = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(v, vn));
        if (m != 0) {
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

static const char *memrchr_sse2(const char *buf, uint8_t needle, size_t len) {
    const uint8_t *start = (const uint8_t *)buf;
    const uint8_t *p = start + len;
    __m128i vn = _mm_set1_epi8((char)needle);

    while (p - start >= 16) {
        p -= 16;
        __m128i v = _mm_loadu_si128((const __m128i *)p);
        uint32_t m = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(v, vn));
        if (m != 0) {
            return (const char *)(p + (31u - (unsigned)__builtin_clz(m)));
        }
    }
    while (p > start) {
        --p;
        if (*p == needle) {
            return (const char *)p;
        }
    }
    return nullptr;
}

static const char *skip_sp_tab_sse2(const char *p, const char *end) {
    __m128i vsp = _mm_set1_epi8(' ');
    __m128i vtab = _mm_set1_epi8('\t');
    const uint8_t *cur = (const uint8_t *)p;
    const uint8_t *e = (const uint8_t *)end;

    while (cur + 16 <= e) {
        __m128i v = _mm_loadu_si128((const __m128i *)cur);
        __m128i ws = _mm_or_si128(_mm_cmpeq_epi8(v, vsp), _mm_cmpeq_epi8(v, vtab));
        uint32_t m = (uint32_t)_mm_movemask_epi8(ws) ^ 0xFFFFu;
        if (m != 0) {
            return (const char *)(cur + (unsigned)__builtin_ctz(m));
        }
        cur += 16;
    }
    while (cur < e && (*cur == ' ' || *cur == '\t')) {
        ++cur;
    }
    return (const char *)cur;
}

static const char *find_sp_tab_sse2(const char *p, const char *end) {
    __m128i vsp = _mm_set1_epi8(' ');
    __m128i vtab = _mm_set1_epi8('\t');
    const uint8_t *cur = (const uint8_t *)p;
    const uint8_t *e = (const uint8_t *)end;

    while (cur + 16 <= e) {
        __m128i v = _mm_loadu_si128((const __m128i *)cur);
        __m128i ws = _mm_or_si128(_mm_cmpeq_epi8(v, vsp), _mm_cmpeq_epi8(v, vtab));
        uint32_t m = (uint32_t)_mm_movemask_epi8(ws);
        if (m != 0) {
            return (const char *)(cur + (unsigned)__builtin_ctz(m));
        }
        cur += 16;
    }
    while (cur < e && *cur != ' ' && *cur != '\t') {
        ++cur;
    }
    return (const char *)cur;
}

static size_t count_nl_sse2(const char *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    const uint8_t *end = p + len;
    __m128i vnl = _mm_set1_epi8('\n');
    __m128i zero = _mm_setzero_si128();
    size_t total = 0;

    while (p + 64 <= end) {
        size_t chunks = (size_t)(end - p) / 64;
        if (chunks > 255) {
            chunks = 255;
        }
        __m128i a0 = zero, a1 = zero, a2 = zero, a3 = zero;
        for (size_t i = 0; i < chunks; ++i) {
            a0 = _mm_sub_epi8(a0, _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)p), vnl));
            a1 = _mm_sub_epi8(a1, _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)(p + 16)), vnl));
            a2 = _mm_sub_epi8(a2, _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)(p + 32)), vnl));
            a3 = _mm_sub_epi8(a3, _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)(p + 48)), vnl));
            p += 64;
        }
        __m128i s = _mm_add_epi64(_mm_add_epi64(_mm_sad_epu8(a0, zero), _mm_sad_epu8(a1, zero)),
                                  _mm_add_epi64(_mm_sad_epu8(a2, zero), _mm_sad_epu8(a3, zero)));
        total += (size_t)_mm_cvtsi128_si64(s) + (size_t)_mm_cvtsi128_si64(_mm_srli_si128(s, 8));
    }

    while (p < end) {
        total += (*p == '\n');
        ++p;
    }
    return total;
}

static const char *find_lit_sse2(const cawk_lit_finder_t *f, const char *hay, size_t len) {
    const size_t nlen = f->len;
    const size_t off0 = f->off0;
    const size_t off1 = f->off1;
    const uint8_t b0 = f->b0;
    const uint8_t b1 = f->b1;
    const uint8_t *h = (const uint8_t *)hay;
    const size_t max_pos = len - nlen;
    __m128i vb0 = _mm_set1_epi8((char)b0);
    __m128i vb1 = _mm_set1_epi8((char)b1);

    size_t i = 0;
    while (i + 16 <= max_pos + 1) {
        __m128i v0 = _mm_loadu_si128((const __m128i *)(h + i + off0));
        __m128i v1 = _mm_loadu_si128((const __m128i *)(h + i + off1));
        __m128i eq = _mm_and_si128(_mm_cmpeq_epi8(v0, vb0), _mm_cmpeq_epi8(v1, vb1));
        uint32_t m = (uint32_t)_mm_movemask_epi8(eq);
        while (m != 0) {
            unsigned lane = (unsigned)__builtin_ctz(m);
            if (memcmp(hay + i + lane, f->needle, nlen) == 0) {
                return hay + i + lane;
            }
            m &= m - 1u;
        }
        i += 16;
    }
    for (; i <= max_pos; ++i) {
        if (h[i + off0] == b0 && h[i + off1] == b1 && memcmp(hay + i, f->needle, nlen) == 0) {
            return hay + i;
        }
    }
    return nullptr;
}

#endif // SSE2 fallback

// --- AVX2 kernels ---
#if defined(CAWK_X86_DISPATCH) || defined(CAWK_X86_STATIC_AVX2)

CAWK_TARGET_AVX2 static const char *memchr_avx2(const char *buf, uint8_t needle, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    const uint8_t *end = p + len;
    __m256i vn = _mm256_set1_epi8((char)needle);

    while (p + 32 <= end) {
        __m256i v = _mm256_loadu_si256((const __m256i *)p);
        uint32_t m = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, vn));
        if (m != 0) {
            return (const char *)(p + (unsigned)__builtin_ctz(m));
        }
        p += 32;
    }
    while (p < end) {
        if (*p == needle) {
            return (const char *)p;
        }
        ++p;
    }
    return nullptr;
}

CAWK_TARGET_AVX2 static const char *memrchr_avx2(const char *buf, uint8_t needle, size_t len) {
    const uint8_t *start = (const uint8_t *)buf;
    const uint8_t *p = start + len;
    __m256i vn = _mm256_set1_epi8((char)needle);

    while (p - start >= 32) {
        p -= 32;
        __m256i v = _mm256_loadu_si256((const __m256i *)p);
        uint32_t m = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, vn));
        if (m != 0) {
            return (const char *)(p + (31u - (unsigned)__builtin_clz(m)));
        }
    }
    while (p > start) {
        --p;
        if (*p == needle) {
            return (const char *)p;
        }
    }
    return nullptr;
}

CAWK_TARGET_AVX2 static const char *skip_sp_tab_avx2(const char *p, const char *end) {
    __m256i vsp = _mm256_set1_epi8(' ');
    __m256i vtab = _mm256_set1_epi8('\t');
    const uint8_t *cur = (const uint8_t *)p;
    const uint8_t *e = (const uint8_t *)end;

    while (cur + 32 <= e) {
        __m256i v = _mm256_loadu_si256((const __m256i *)cur);
        __m256i ws = _mm256_or_si256(_mm256_cmpeq_epi8(v, vsp), _mm256_cmpeq_epi8(v, vtab));
        uint32_t m = ~(uint32_t)_mm256_movemask_epi8(ws);
        if (m != 0) {
            return (const char *)(cur + (unsigned)__builtin_ctz(m));
        }
        cur += 32;
    }
    while (cur < e && (*cur == ' ' || *cur == '\t')) {
        ++cur;
    }
    return (const char *)cur;
}

CAWK_TARGET_AVX2 static const char *find_sp_tab_avx2(const char *p, const char *end) {
    __m256i vsp = _mm256_set1_epi8(' ');
    __m256i vtab = _mm256_set1_epi8('\t');
    const uint8_t *cur = (const uint8_t *)p;
    const uint8_t *e = (const uint8_t *)end;

    while (cur + 32 <= e) {
        __m256i v = _mm256_loadu_si256((const __m256i *)cur);
        __m256i ws = _mm256_or_si256(_mm256_cmpeq_epi8(v, vsp), _mm256_cmpeq_epi8(v, vtab));
        uint32_t m = (uint32_t)_mm256_movemask_epi8(ws);
        if (m != 0) {
            return (const char *)(cur + (unsigned)__builtin_ctz(m));
        }
        cur += 32;
    }
    while (cur < e && *cur != ' ' && *cur != '\t') {
        ++cur;
    }
    return (const char *)cur;
}

CAWK_TARGET_AVX2 static size_t count_nl_avx2(const char *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    const uint8_t *end = p + len;
    __m256i vnl = _mm256_set1_epi8('\n');
    __m256i zero = _mm256_setzero_si256();
    size_t total = 0;

    while (p + 128 <= end) {
        size_t chunks = (size_t)(end - p) / 128;
        if (chunks > 255) {
            chunks = 255;
        }
        __m256i a0 = zero, a1 = zero, a2 = zero, a3 = zero;
        for (size_t i = 0; i < chunks; ++i) {
            a0 = _mm256_sub_epi8(a0, _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)p), vnl));
            a1 = _mm256_sub_epi8(
                a1, _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(p + 32)), vnl));
            a2 = _mm256_sub_epi8(
                a2, _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(p + 64)), vnl));
            a3 = _mm256_sub_epi8(
                a3, _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(p + 96)), vnl));
            p += 128;
        }
        __m256i s = _mm256_add_epi64(
            _mm256_add_epi64(_mm256_sad_epu8(a0, zero), _mm256_sad_epu8(a1, zero)),
            _mm256_add_epi64(_mm256_sad_epu8(a2, zero), _mm256_sad_epu8(a3, zero)));
        __m128i lo = _mm256_castsi256_si128(s);
        __m128i hi = _mm256_extracti128_si256(s, 1);
        __m128i s2 = _mm_add_epi64(lo, hi);
        total += (size_t)_mm_cvtsi128_si64(s2) + (size_t)_mm_cvtsi128_si64(_mm_srli_si128(s2, 8));
    }

    while (p < end) {
        total += (*p == '\n');
        ++p;
    }
    return total;
}

CAWK_TARGET_AVX2 static const char *find_lit_avx2(const cawk_lit_finder_t *f, const char *hay,
                                                  size_t len) {
    const size_t nlen = f->len;
    const size_t off0 = f->off0;
    const size_t off1 = f->off1;
    const uint8_t b0 = f->b0;
    const uint8_t b1 = f->b1;
    const uint8_t *h = (const uint8_t *)hay;
    const size_t max_pos = len - nlen;
    __m256i vb0 = _mm256_set1_epi8((char)b0);
    __m256i vb1 = _mm256_set1_epi8((char)b1);

    size_t i = 0;
    while (i + 32 <= max_pos + 1) {
        __m256i v0 = _mm256_loadu_si256((const __m256i *)(h + i + off0));
        __m256i v1 = _mm256_loadu_si256((const __m256i *)(h + i + off1));
        __m256i eq = _mm256_and_si256(_mm256_cmpeq_epi8(v0, vb0), _mm256_cmpeq_epi8(v1, vb1));
        uint32_t m = (uint32_t)_mm256_movemask_epi8(eq);
        while (m != 0) {
            unsigned lane = (unsigned)__builtin_ctz(m);
            if (memcmp(hay + i + lane, f->needle, nlen) == 0) {
                return hay + i + lane;
            }
            m &= m - 1u;
        }
        i += 32;
    }
    for (; i <= max_pos; ++i) {
        if (h[i + off0] == b0 && h[i + off1] == b1 && memcmp(hay + i, f->needle, nlen) == 0) {
            return hay + i;
        }
    }
    return nullptr;
}

#endif // AVX2

// --- AVX-512BW kernels ---
#if defined(CAWK_X86_DISPATCH) || defined(CAWK_X86_STATIC_AVX512)
CAWK_TARGET_AVX512 static const char *memchr_avx512(const char *buf, uint8_t needle, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    const uint8_t *end = p + len;
    __m512i vn = _mm512_set1_epi8((char)needle);

    while (p + 64 <= end) {
        __m512i v = _mm512_loadu_si512((const void *)p);
        uint64_t m = (uint64_t)_mm512_cmpeq_epi8_mask(v, vn);
        if (m != 0) {
            return (const char *)(p + (unsigned)__builtin_ctzll(m));
        }
        p += 64;
    }
    while (p < end) {
        if (*p == needle) {
            return (const char *)p;
        }
        ++p;
    }
    return nullptr;
}

CAWK_TARGET_AVX512 static const char *memrchr_avx512(const char *buf, uint8_t needle, size_t len) {
    const uint8_t *start = (const uint8_t *)buf;
    const uint8_t *p = start + len;
    __m512i vn = _mm512_set1_epi8((char)needle);

    while (p - start >= 64) {
        p -= 64;
        __m512i v = _mm512_loadu_si512((const void *)p);
        uint64_t m = (uint64_t)_mm512_cmpeq_epi8_mask(v, vn);
        if (m != 0) {
            return (const char *)(p + (63u - (unsigned)__builtin_clzll(m)));
        }
    }
    while (p > start) {
        --p;
        if (*p == needle) {
            return (const char *)p;
        }
    }
    return nullptr;
}

CAWK_TARGET_AVX512 static const char *skip_sp_tab_avx512(const char *p, const char *end) {
    __m512i vsp = _mm512_set1_epi8(' ');
    __m512i vtab = _mm512_set1_epi8('\t');
    const uint8_t *cur = (const uint8_t *)p;
    const uint8_t *e = (const uint8_t *)end;

    while (cur + 64 <= e) {
        __m512i v = _mm512_loadu_si512((const void *)cur);
        uint64_t ws = (uint64_t)_mm512_cmpeq_epi8_mask(v, vsp) |
                      (uint64_t)_mm512_cmpeq_epi8_mask(v, vtab);
        uint64_t not_ws = ~ws;
        if (not_ws != 0) {
            return (const char *)(cur + (unsigned)__builtin_ctzll(not_ws));
        }
        cur += 64;
    }
    while (cur < e && (*cur == ' ' || *cur == '\t')) {
        ++cur;
    }
    return (const char *)cur;
}

CAWK_TARGET_AVX512 static const char *find_sp_tab_avx512(const char *p, const char *end) {
    __m512i vsp = _mm512_set1_epi8(' ');
    __m512i vtab = _mm512_set1_epi8('\t');
    const uint8_t *cur = (const uint8_t *)p;
    const uint8_t *e = (const uint8_t *)end;

    while (cur + 64 <= e) {
        __m512i v = _mm512_loadu_si512((const void *)cur);
        uint64_t ws = (uint64_t)_mm512_cmpeq_epi8_mask(v, vsp) |
                      (uint64_t)_mm512_cmpeq_epi8_mask(v, vtab);
        if (ws != 0) {
            return (const char *)(cur + (unsigned)__builtin_ctzll(ws));
        }
        cur += 64;
    }
    while (cur < e && *cur != ' ' && *cur != '\t') {
        ++cur;
    }
    return (const char *)cur;
}

CAWK_TARGET_AVX512 static size_t count_nl_avx512(const char *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    const uint8_t *end = p + len;
    __m512i vnl = _mm512_set1_epi8('\n');
    size_t total = 0;

    while (p + 256 <= end) {
        uint64_t m0 = (uint64_t)_mm512_cmpeq_epi8_mask(_mm512_loadu_si512((const void *)p), vnl);
        uint64_t m1 =
            (uint64_t)_mm512_cmpeq_epi8_mask(_mm512_loadu_si512((const void *)(p + 64)), vnl);
        uint64_t m2 =
            (uint64_t)_mm512_cmpeq_epi8_mask(_mm512_loadu_si512((const void *)(p + 128)), vnl);
        uint64_t m3 =
            (uint64_t)_mm512_cmpeq_epi8_mask(_mm512_loadu_si512((const void *)(p + 192)), vnl);
        total += (size_t)__builtin_popcountll(m0) + (size_t)__builtin_popcountll(m1) +
                 (size_t)__builtin_popcountll(m2) + (size_t)__builtin_popcountll(m3);
        p += 256;
    }
    while (p + 64 <= end) {
        uint64_t m = (uint64_t)_mm512_cmpeq_epi8_mask(_mm512_loadu_si512((const void *)p), vnl);
        total += (size_t)__builtin_popcountll(m);
        p += 64;
    }
    while (p < end) {
        total += (*p == '\n');
        ++p;
    }
    return total;
}

CAWK_TARGET_AVX512 static const char *find_lit_avx512(const cawk_lit_finder_t *f, const char *hay,
                                                      size_t len) {
    const size_t nlen = f->len;
    const size_t off0 = f->off0;
    const size_t off1 = f->off1;
    const uint8_t b0 = f->b0;
    const uint8_t b1 = f->b1;
    const uint8_t *h = (const uint8_t *)hay;
    const size_t max_pos = len - nlen;
    __m512i vb0 = _mm512_set1_epi8((char)b0);
    __m512i vb1 = _mm512_set1_epi8((char)b1);

    size_t i = 0;
    while (i + 64 <= max_pos + 1) {
        __m512i v0 = _mm512_loadu_si512((const void *)(h + i + off0));
        __m512i v1 = _mm512_loadu_si512((const void *)(h + i + off1));
        uint64_t m = (uint64_t)_mm512_cmpeq_epi8_mask(v0, vb0) &
                     (uint64_t)_mm512_cmpeq_epi8_mask(v1, vb1);
        while (m != 0) {
            unsigned lane = (unsigned)__builtin_ctzll(m);
            if (memcmp(hay + i + lane, f->needle, nlen) == 0) {
                return hay + i + lane;
            }
            m &= m - 1ULL;
        }
        i += 64;
    }
    for (; i <= max_pos; ++i) {
        if (h[i + off0] == b0 && h[i + off1] == b1 && memcmp(hay + i, f->needle, nlen) == 0) {
            return hay + i;
        }
    }
    return nullptr;
}
#endif // AVX-512BW

const char *cawk_simd_memchr(const char *buf, uint8_t needle, size_t len) {
#if defined(CAWK_X86_STATIC_AVX512)
    return memchr_avx512(buf, needle, len);
#elif defined(CAWK_X86_STATIC_AVX2)
    return memchr_avx2(buf, needle, len);
#else
    uint32_t caps = x86_detect_caps();
    if (len >= 64 && (caps & CAWK_X86_AVX512BW)) {
        return memchr_avx512(buf, needle, len);
    }
    if (caps & CAWK_X86_AVX2) {
        return memchr_avx2(buf, needle, len);
    }
    return memchr_sse2(buf, needle, len);
#endif
}

const char *cawk_simd_memrchr(const char *buf, uint8_t needle, size_t len) {
#if defined(CAWK_X86_STATIC_AVX512)
    return memrchr_avx512(buf, needle, len);
#elif defined(CAWK_X86_STATIC_AVX2)
    return memrchr_avx2(buf, needle, len);
#else
    uint32_t caps = x86_detect_caps();
    if (len >= 64 && (caps & CAWK_X86_AVX512BW)) {
        return memrchr_avx512(buf, needle, len);
    }
    if (caps & CAWK_X86_AVX2) {
        return memrchr_avx2(buf, needle, len);
    }
    return memrchr_sse2(buf, needle, len);
#endif
}

const char *cawk_simd_skip_sp_tab(const char *p, const char *end) {
#if defined(CAWK_X86_STATIC_AVX512)
    return skip_sp_tab_avx512(p, end);
#elif defined(CAWK_X86_STATIC_AVX2)
    return skip_sp_tab_avx2(p, end);
#else
    uint32_t caps = x86_detect_caps();
    if ((size_t)(end - p) >= 64 && (caps & CAWK_X86_AVX512BW)) {
        return skip_sp_tab_avx512(p, end);
    }
    if (caps & CAWK_X86_AVX2) {
        return skip_sp_tab_avx2(p, end);
    }
    return skip_sp_tab_sse2(p, end);
#endif
}

const char *cawk_simd_find_sp_tab(const char *p, const char *end) {
#if defined(CAWK_X86_STATIC_AVX512)
    return find_sp_tab_avx512(p, end);
#elif defined(CAWK_X86_STATIC_AVX2)
    return find_sp_tab_avx2(p, end);
#else
    uint32_t caps = x86_detect_caps();
    if ((size_t)(end - p) >= 64 && (caps & CAWK_X86_AVX512BW)) {
        return find_sp_tab_avx512(p, end);
    }
    if (caps & CAWK_X86_AVX2) {
        return find_sp_tab_avx2(p, end);
    }
    return find_sp_tab_sse2(p, end);
#endif
}

size_t cawk_simd_count_nl(const char *buf, size_t len) {
#if defined(CAWK_X86_STATIC_AVX512)
    return count_nl_avx512(buf, len);
#elif defined(CAWK_X86_STATIC_AVX2)
    return count_nl_avx2(buf, len);
#else
    uint32_t caps = x86_detect_caps();
    if (len >= 64 && (caps & CAWK_X86_AVX512BW)) {
        return count_nl_avx512(buf, len);
    }
    if (caps & CAWK_X86_AVX2) {
        return count_nl_avx2(buf, len);
    }
    return count_nl_sse2(buf, len);
#endif
}

const char *cawk_simd_find_lit(const cawk_lit_finder_t *f, const char *hay, size_t len) {
    if (CAWK_UNLIKELY(f->len == 0)) {
        return hay;
    }
    if (CAWK_UNLIKELY(len < f->len)) {
        return nullptr;
    }
    if (f->len == 1) {
        return cawk_simd_memchr(hay, f->b0, len);
    }
#if defined(CAWK_X86_STATIC_AVX512)
    return find_lit_avx512(f, hay, len);
#elif defined(CAWK_X86_STATIC_AVX2)
    return find_lit_avx2(f, hay, len);
#else
    uint32_t caps = x86_detect_caps();
    if (len >= 64 && (caps & CAWK_X86_AVX512BW)) {
        return find_lit_avx512(f, hay, len);
    }
    if (caps & CAWK_X86_AVX2) {
        return find_lit_avx2(f, hay, len);
    }
    return find_lit_sse2(f, hay, len);
#endif
}

#if defined(CAWK_X86_DISPATCH)
static const char *ws_field_range_sse2(const char *p, const char *end, uint32_t k,
                                       const char **out_fs, const char **out_fe) {
    const uint8_t *cur = (const uint8_t *)p;
    const uint8_t *e = (const uint8_t *)end;
    const __m128i vsp = _mm_set1_epi8(' ');
    const __m128i vtab = _mm_set1_epi8('\t');
    const __m128i vnl = _mm_set1_epi8('\n');

    uint32_t rem = k;
    uint32_t prev_ws = 1u;

    while (cur + 16 <= e) {
        __m128i v = _mm_loadu_si128((const __m128i *)cur);
        __m128i eq_ws = _mm_or_si128(_mm_cmpeq_epi8(v, vsp), _mm_cmpeq_epi8(v, vtab));
        __m128i eq_nl = _mm_cmpeq_epi8(v, vnl);
        uint32_t ws_mask = (uint32_t)_mm_movemask_epi8(eq_ws);
        uint32_t nl_mask = (uint32_t)_mm_movemask_epi8(eq_nl);

        if (CAWK_LIKELY(nl_mask == 0)) {
            uint32_t starts = (~ws_mask & 0xFFFFu) & ((ws_mask << 1) | prev_ws);
            uint32_t cnt = (uint32_t)__builtin_popcount(starts);
            if (cnt < rem) {
                rem -= cnt;
                prev_ws = (ws_mask >> 15) & 1u;
                cur += 16;
                continue;
            }
            while (rem > 1u) {
                starts &= starts - 1u;
                --rem;
            }
            unsigned s_off = (unsigned)__builtin_ctz(starts);
            *out_fs = (const char *)(cur + s_off);
            uint32_t after = ws_mask & (~0u << s_off);
            if (CAWK_LIKELY(after != 0)) {
                *out_fe = (const char *)(cur + (unsigned)__builtin_ctz(after));
                cur += 16;
                goto find_nl;
            }
            cur += 16;
            goto find_fe;
        } else {
            unsigned nl_pos = (unsigned)__builtin_ctz(nl_mask);
            const char *next_line = (const char *)(cur + nl_pos + 1u);
            uint32_t line_mask = (1u << nl_pos) - 1u;
            uint32_t ws = ws_mask & line_mask;
            uint32_t starts = (~ws_mask & line_mask) & ((ws << 1) | prev_ws);
            uint32_t cnt = (uint32_t)__builtin_popcount(starts);
            if (CAWK_UNLIKELY(cnt < rem)) {
                *out_fs = (const char *)(cur + nl_pos);
                *out_fe = (const char *)(cur + nl_pos);
                return next_line;
            }
            while (rem > 1u) {
                starts &= starts - 1u;
                --rem;
            }
            unsigned s_off = (unsigned)__builtin_ctz(starts);
            *out_fs = (const char *)(cur + s_off);
            uint32_t after = (ws_mask | nl_mask) & (~0u << s_off);
            *out_fe = (const char *)(cur + (unsigned)__builtin_ctz(after));
            return next_line;
        }
    }

    if (!prev_ws) {
        while (*cur != ' ' && *cur != '\t' && *cur != '\n') {
            ++cur;
        }
    }
    for (;;) {
        while (*cur == ' ' || *cur == '\t') {
            ++cur;
        }
        if (*cur == '\n') {
            *out_fs = (const char *)cur;
            *out_fe = (const char *)cur;
            return (const char *)(cur + 1);
        }
        if (rem == 1u) {
            *out_fs = (const char *)cur;
            while (*cur != ' ' && *cur != '\t' && *cur != '\n') {
                ++cur;
            }
            *out_fe = (const char *)cur;
            while (*cur != '\n') {
                ++cur;
            }
            return (const char *)(cur + 1);
        }
        --rem;
        while (*cur != ' ' && *cur != '\t' && *cur != '\n') {
            ++cur;
        }
    }

find_fe:
    while (cur + 16 <= e) {
        __m128i v = _mm_loadu_si128((const __m128i *)cur);
        uint32_t ws_mask =
            (uint32_t)_mm_movemask_epi8(_mm_or_si128(_mm_cmpeq_epi8(v, vsp), _mm_cmpeq_epi8(v, vtab)));
        uint32_t nl_mask = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(v, vnl));
        uint32_t stop = ws_mask | nl_mask;
        if (stop != 0) {
            *out_fe = (const char *)(cur + (unsigned)__builtin_ctz(stop));
            if (nl_mask != 0) {
                return (const char *)(cur + (unsigned)__builtin_ctz(nl_mask) + 1u);
            }
            cur += 16;
            goto find_nl;
        }
        cur += 16;
    }
    while (*cur != ' ' && *cur != '\t' && *cur != '\n') {
        ++cur;
    }
    *out_fe = (const char *)cur;
    while (*cur != '\n') {
        ++cur;
    }
    return (const char *)(cur + 1);

find_nl:
    while (cur + 16 <= e) {
        uint32_t m = (uint32_t)_mm_movemask_epi8(
            _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)cur), vnl));
        if (m != 0) {
            return (const char *)(cur + (unsigned)__builtin_ctz(m) + 1u);
        }
        cur += 16;
    }
    while (*cur != '\n') {
        ++cur;
    }
    return (const char *)(cur + 1);
}

#endif // ws_field_range_sse2

#if defined(CAWK_X86_DISPATCH) || defined(CAWK_X86_STATIC_AVX2)
CAWK_TARGET_AVX2 static const char *ws_field_range_avx2(const char *p, const char *end, uint32_t k,
                                                        const char **out_fs, const char **out_fe) {
    const uint8_t *cur = (const uint8_t *)p;
    const uint8_t *e = (const uint8_t *)end;
    const __m256i vsp = _mm256_set1_epi8(' ');
    const __m256i vtab = _mm256_set1_epi8('\t');
    const __m256i vnl = _mm256_set1_epi8('\n');

    uint32_t rem = k;
    uint32_t prev_ws = 1u;

    while (cur + 32 <= e) {
        __m256i v = _mm256_loadu_si256((const __m256i *)cur);
        __m256i eq_ws = _mm256_or_si256(_mm256_cmpeq_epi8(v, vsp), _mm256_cmpeq_epi8(v, vtab));
        __m256i eq_nl = _mm256_cmpeq_epi8(v, vnl);
        uint32_t ws_mask = (uint32_t)_mm256_movemask_epi8(eq_ws);
        uint32_t nl_mask = (uint32_t)_mm256_movemask_epi8(eq_nl);

        if (CAWK_LIKELY(nl_mask == 0)) {
            uint32_t starts = (~ws_mask) & ((ws_mask << 1) | prev_ws);
            uint32_t cnt = (uint32_t)__builtin_popcount(starts);
            if (cnt < rem) {
                rem -= cnt;
                prev_ws = (ws_mask >> 31) & 1u;
                cur += 32;
                continue;
            }
            while (rem > 1u) {
                starts &= starts - 1u;
                --rem;
            }
            unsigned s_off = (unsigned)__builtin_ctz(starts);
            *out_fs = (const char *)(cur + s_off);
            uint32_t after = ws_mask & (~0u << s_off);
            if (CAWK_LIKELY(after != 0)) {
                *out_fe = (const char *)(cur + (unsigned)__builtin_ctz(after));
                cur += 32;
                goto find_nl;
            }
            cur += 32;
            goto find_fe;
        } else {
            unsigned nl_pos = (unsigned)__builtin_ctz(nl_mask);
            const char *next_line = (const char *)(cur + nl_pos + 1u);
            uint32_t line_mask = (uint32_t)((1ULL << nl_pos) - 1ULL);
            uint32_t ws = ws_mask & line_mask;
            uint32_t starts = (~ws_mask & line_mask) & ((ws << 1) | prev_ws);
            uint32_t cnt = (uint32_t)__builtin_popcount(starts);
            if (CAWK_UNLIKELY(cnt < rem)) {
                *out_fs = (const char *)(cur + nl_pos);
                *out_fe = (const char *)(cur + nl_pos);
                return next_line;
            }
            while (rem > 1u) {
                starts &= starts - 1u;
                --rem;
            }
            unsigned s_off = (unsigned)__builtin_ctz(starts);
            *out_fs = (const char *)(cur + s_off);
            uint32_t after = (ws_mask | nl_mask) & (~0u << s_off);
            *out_fe = (const char *)(cur + (unsigned)__builtin_ctz(after));
            return next_line;
        }
    }

    if (!prev_ws) {
        while (*cur != ' ' && *cur != '\t' && *cur != '\n') {
            ++cur;
        }
    }
    for (;;) {
        while (*cur == ' ' || *cur == '\t') {
            ++cur;
        }
        if (*cur == '\n') {
            *out_fs = (const char *)cur;
            *out_fe = (const char *)cur;
            return (const char *)(cur + 1);
        }
        if (rem == 1u) {
            *out_fs = (const char *)cur;
            while (*cur != ' ' && *cur != '\t' && *cur != '\n') {
                ++cur;
            }
            *out_fe = (const char *)cur;
            while (*cur != '\n') {
                ++cur;
            }
            return (const char *)(cur + 1);
        }
        --rem;
        while (*cur != ' ' && *cur != '\t' && *cur != '\n') {
            ++cur;
        }
    }

find_fe:
    while (cur + 32 <= e) {
        __m256i v = _mm256_loadu_si256((const __m256i *)cur);
        uint32_t ws_mask = (uint32_t)_mm256_movemask_epi8(
            _mm256_or_si256(_mm256_cmpeq_epi8(v, vsp), _mm256_cmpeq_epi8(v, vtab)));
        uint32_t nl_mask = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, vnl));
        uint32_t stop = ws_mask | nl_mask;
        if (stop != 0) {
            *out_fe = (const char *)(cur + (unsigned)__builtin_ctz(stop));
            if (nl_mask != 0) {
                return (const char *)(cur + (unsigned)__builtin_ctz(nl_mask) + 1u);
            }
            cur += 32;
            goto find_nl;
        }
        cur += 32;
    }
    while (*cur != ' ' && *cur != '\t' && *cur != '\n') {
        ++cur;
    }
    *out_fe = (const char *)cur;
    while (*cur != '\n') {
        ++cur;
    }
    return (const char *)(cur + 1);

find_nl:
    while (cur + 32 <= e) {
        uint32_t m = (uint32_t)_mm256_movemask_epi8(
            _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)cur), vnl));
        if (m != 0) {
            return (const char *)(cur + (unsigned)__builtin_ctz(m) + 1u);
        }
        cur += 32;
    }
    while (*cur != '\n') {
        ++cur;
    }
    return (const char *)(cur + 1);
}

#endif // ws_field_range_avx2

#if defined(CAWK_X86_DISPATCH) || defined(CAWK_X86_STATIC_AVX512)
CAWK_TARGET_AVX512 static const char *ws_field_range_avx512(const char *p, const char *end,
                                                            uint32_t k, const char **out_fs,
                                                            const char **out_fe) {
    const uint8_t *cur = (const uint8_t *)p;
    const uint8_t *e = (const uint8_t *)end;
    const __m512i vsp = _mm512_set1_epi8(' ');
    const __m512i vtab = _mm512_set1_epi8('\t');
    const __m512i vnl = _mm512_set1_epi8('\n');

    uint32_t rem = k;
    uint64_t prev_ws = 1ULL;

    while (cur + 64 <= e) {
        __m512i v = _mm512_loadu_si512((const void *)cur);
        uint64_t ws_mask = (uint64_t)_mm512_cmpeq_epi8_mask(v, vsp) |
                           (uint64_t)_mm512_cmpeq_epi8_mask(v, vtab);
        uint64_t nl_mask = (uint64_t)_mm512_cmpeq_epi8_mask(v, vnl);

        if (CAWK_LIKELY(nl_mask == 0ULL)) {
            uint64_t starts = (~ws_mask) & ((ws_mask << 1) | prev_ws);
            uint32_t cnt = (uint32_t)__builtin_popcountll(starts);
            if (cnt < rem) {
                rem -= cnt;
                prev_ws = ws_mask >> 63;
                cur += 64;
                continue;
            }
            while (rem > 1u) {
                starts &= starts - 1ULL;
                --rem;
            }
            unsigned s_off = (unsigned)__builtin_ctzll(starts);
            *out_fs = (const char *)(cur + s_off);
            uint64_t after = ws_mask & (~0ULL << s_off);
            if (CAWK_LIKELY(after != 0ULL)) {
                *out_fe = (const char *)(cur + (unsigned)__builtin_ctzll(after));
                cur += 64;
                goto find_nl;
            }
            cur += 64;
            goto find_fe;
        } else {
            unsigned nl_pos = (unsigned)__builtin_ctzll(nl_mask);
            const char *next_line = (const char *)(cur + nl_pos + 1u);
            uint64_t line_mask = (1ULL << nl_pos) - 1ULL;
            uint64_t ws = ws_mask & line_mask;
            uint64_t starts = (~ws_mask & line_mask) & ((ws << 1) | prev_ws);
            uint32_t cnt = (uint32_t)__builtin_popcountll(starts);
            if (CAWK_UNLIKELY(cnt < rem)) {
                *out_fs = (const char *)(cur + nl_pos);
                *out_fe = (const char *)(cur + nl_pos);
                return next_line;
            }
            while (rem > 1u) {
                starts &= starts - 1ULL;
                --rem;
            }
            unsigned s_off = (unsigned)__builtin_ctzll(starts);
            *out_fs = (const char *)(cur + s_off);
            uint64_t after = (ws_mask | nl_mask) & (~0ULL << s_off);
            *out_fe = (const char *)(cur + (unsigned)__builtin_ctzll(after));
            return next_line;
        }
    }

    if (!prev_ws) {
        while (*cur != ' ' && *cur != '\t' && *cur != '\n') {
            ++cur;
        }
    }
    for (;;) {
        while (*cur == ' ' || *cur == '\t') {
            ++cur;
        }
        if (*cur == '\n') {
            *out_fs = (const char *)cur;
            *out_fe = (const char *)cur;
            return (const char *)(cur + 1);
        }
        if (rem == 1u) {
            *out_fs = (const char *)cur;
            while (*cur != ' ' && *cur != '\t' && *cur != '\n') {
                ++cur;
            }
            *out_fe = (const char *)cur;
            while (*cur != '\n') {
                ++cur;
            }
            return (const char *)(cur + 1);
        }
        --rem;
        while (*cur != ' ' && *cur != '\t' && *cur != '\n') {
            ++cur;
        }
    }

find_fe:
    while (cur + 64 <= e) {
        __m512i v = _mm512_loadu_si512((const void *)cur);
        uint64_t ws_mask = (uint64_t)_mm512_cmpeq_epi8_mask(v, vsp) |
                           (uint64_t)_mm512_cmpeq_epi8_mask(v, vtab);
        uint64_t nl_mask = (uint64_t)_mm512_cmpeq_epi8_mask(v, vnl);
        uint64_t stop = ws_mask | nl_mask;
        if (stop != 0ULL) {
            *out_fe = (const char *)(cur + (unsigned)__builtin_ctzll(stop));
            if (nl_mask != 0ULL) {
                return (const char *)(cur + (unsigned)__builtin_ctzll(nl_mask) + 1u);
            }
            cur += 64;
            goto find_nl;
        }
        cur += 64;
    }
    while (*cur != ' ' && *cur != '\t' && *cur != '\n') {
        ++cur;
    }
    *out_fe = (const char *)cur;
    while (*cur != '\n') {
        ++cur;
    }
    return (const char *)(cur + 1);

find_nl:
    while (cur + 64 <= e) {
        uint64_t m =
            (uint64_t)_mm512_cmpeq_epi8_mask(_mm512_loadu_si512((const void *)cur), vnl);
        if (m != 0ULL) {
            return (const char *)(cur + (unsigned)__builtin_ctzll(m) + 1u);
        }
        cur += 64;
    }
    while (*cur != '\n') {
        ++cur;
    }
    return (const char *)(cur + 1);
}
#endif // ws_field_range_avx512

#if defined(CAWK_X86_DISPATCH)
static const char *char_field_range_sse2(const char *p, const char *end, char sep, uint32_t k,
                                         const char **out_fs, const char **out_fe) {
    const uint8_t *cur = (const uint8_t *)p;
    const uint8_t *e = (const uint8_t *)end;
    const uint8_t u_sep = (uint8_t)sep;
    const __m128i vsep = _mm_set1_epi8(sep);
    const __m128i vnl = _mm_set1_epi8('\n');

    if (k == 1u) {
        *out_fs = p;
        goto find_fe;
    }
    uint32_t rem = k - 1u;
    while (cur + 16 <= e) {
        __m128i v = _mm_loadu_si128((const __m128i *)cur);
        uint32_t sep_mask = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(v, vsep));
        uint32_t nl_mask = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(v, vnl));
        if (CAWK_LIKELY(nl_mask == 0)) {
            uint32_t cnt = (uint32_t)__builtin_popcount(sep_mask);
            if (cnt < rem) {
                rem -= cnt;
                cur += 16;
                continue;
            }
            while (rem > 1u) {
                sep_mask &= sep_mask - 1u;
                --rem;
            }
            unsigned d_off = (unsigned)__builtin_ctz(sep_mask);
            *out_fs = (const char *)(cur + d_off + 1u);
            uint32_t after = sep_mask & (sep_mask - 1u);
            if (CAWK_LIKELY(after != 0)) {
                *out_fe = (const char *)(cur + (unsigned)__builtin_ctz(after));
                cur += 16;
                goto find_nl;
            }
            cur += 16;
            goto find_fe;
        } else {
            unsigned nl_pos = (unsigned)__builtin_ctz(nl_mask);
            const char *next_line = (const char *)(cur + nl_pos + 1u);
            uint32_t seps = sep_mask & ((1u << nl_pos) - 1u);
            uint32_t cnt = (uint32_t)__builtin_popcount(seps);
            if (CAWK_UNLIKELY(cnt < rem)) {
                *out_fs = (const char *)(cur + nl_pos);
                *out_fe = (const char *)(cur + nl_pos);
                return next_line;
            }
            while (rem > 1u) {
                seps &= seps - 1u;
                --rem;
            }
            unsigned d_off = (unsigned)__builtin_ctz(seps);
            *out_fs = (const char *)(cur + d_off + 1u);
            uint32_t after = (seps & (seps - 1u)) | nl_mask;
            *out_fe = (const char *)(cur + (unsigned)__builtin_ctz(after));
            return next_line;
        }
    }
    for (; rem > 0u; --rem) {
        while (*cur != u_sep && *cur != '\n') {
            ++cur;
        }
        if (*cur == '\n') {
            *out_fs = (const char *)cur;
            *out_fe = (const char *)cur;
            return (const char *)(cur + 1);
        }
        ++cur;
    }
    *out_fs = (const char *)cur;

find_fe:
    while (cur + 16 <= e) {
        __m128i v = _mm_loadu_si128((const __m128i *)cur);
        uint32_t sep_mask = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(v, vsep));
        uint32_t nl_mask = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(v, vnl));
        uint32_t stop = sep_mask | nl_mask;
        if (stop != 0) {
            *out_fe = (const char *)(cur + (unsigned)__builtin_ctz(stop));
            if (nl_mask != 0) {
                return (const char *)(cur + (unsigned)__builtin_ctz(nl_mask) + 1u);
            }
            cur += 16;
            goto find_nl;
        }
        cur += 16;
    }
    while (*cur != u_sep && *cur != '\n') {
        ++cur;
    }
    *out_fe = (const char *)cur;
    while (*cur != '\n') {
        ++cur;
    }
    return (const char *)(cur + 1);

find_nl:
    while (cur + 16 <= e) {
        uint32_t m = (uint32_t)_mm_movemask_epi8(
            _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)cur), vnl));
        if (m != 0) {
            return (const char *)(cur + (unsigned)__builtin_ctz(m) + 1u);
        }
        cur += 16;
    }
    while (*cur != '\n') {
        ++cur;
    }
    return (const char *)(cur + 1);
}

#endif // char_field_range_sse2

#if defined(CAWK_X86_DISPATCH) || defined(CAWK_X86_STATIC_AVX2)
CAWK_TARGET_AVX2 static const char *char_field_range_avx2(const char *p, const char *end, char sep,
                                                          uint32_t k, const char **out_fs,
                                                          const char **out_fe) {
    const uint8_t *cur = (const uint8_t *)p;
    const uint8_t *e = (const uint8_t *)end;
    const uint8_t u_sep = (uint8_t)sep;
    const __m256i vsep = _mm256_set1_epi8(sep);
    const __m256i vnl = _mm256_set1_epi8('\n');

    if (k == 1u) {
        *out_fs = p;
        goto find_fe;
    }
    uint32_t rem = k - 1u;
    while (cur + 32 <= e) {
        __m256i v = _mm256_loadu_si256((const __m256i *)cur);
        uint32_t sep_mask = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, vsep));
        uint32_t nl_mask = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, vnl));
        if (CAWK_LIKELY(nl_mask == 0)) {
            uint32_t cnt = (uint32_t)__builtin_popcount(sep_mask);
            if (cnt < rem) {
                rem -= cnt;
                cur += 32;
                continue;
            }
            while (rem > 1u) {
                sep_mask &= sep_mask - 1u;
                --rem;
            }
            unsigned d_off = (unsigned)__builtin_ctz(sep_mask);
            *out_fs = (const char *)(cur + d_off + 1u);
            uint32_t after = sep_mask & (sep_mask - 1u);
            if (CAWK_LIKELY(after != 0)) {
                *out_fe = (const char *)(cur + (unsigned)__builtin_ctz(after));
                cur += 32;
                goto find_nl;
            }
            cur += 32;
            goto find_fe;
        } else {
            unsigned nl_pos = (unsigned)__builtin_ctz(nl_mask);
            const char *next_line = (const char *)(cur + nl_pos + 1u);
            uint32_t seps = sep_mask & (uint32_t)((1ULL << nl_pos) - 1ULL);
            uint32_t cnt = (uint32_t)__builtin_popcount(seps);
            if (CAWK_UNLIKELY(cnt < rem)) {
                *out_fs = (const char *)(cur + nl_pos);
                *out_fe = (const char *)(cur + nl_pos);
                return next_line;
            }
            while (rem > 1u) {
                seps &= seps - 1u;
                --rem;
            }
            unsigned d_off = (unsigned)__builtin_ctz(seps);
            *out_fs = (const char *)(cur + d_off + 1u);
            uint32_t after = (seps & (seps - 1u)) | nl_mask;
            *out_fe = (const char *)(cur + (unsigned)__builtin_ctz(after));
            return next_line;
        }
    }
    for (; rem > 0u; --rem) {
        while (*cur != u_sep && *cur != '\n') {
            ++cur;
        }
        if (*cur == '\n') {
            *out_fs = (const char *)cur;
            *out_fe = (const char *)cur;
            return (const char *)(cur + 1);
        }
        ++cur;
    }
    *out_fs = (const char *)cur;

find_fe:
    while (cur + 32 <= e) {
        __m256i v = _mm256_loadu_si256((const __m256i *)cur);
        uint32_t sep_mask = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, vsep));
        uint32_t nl_mask = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, vnl));
        uint32_t stop = sep_mask | nl_mask;
        if (stop != 0) {
            *out_fe = (const char *)(cur + (unsigned)__builtin_ctz(stop));
            if (nl_mask != 0) {
                return (const char *)(cur + (unsigned)__builtin_ctz(nl_mask) + 1u);
            }
            cur += 32;
            goto find_nl;
        }
        cur += 32;
    }
    while (*cur != u_sep && *cur != '\n') {
        ++cur;
    }
    *out_fe = (const char *)cur;
    while (*cur != '\n') {
        ++cur;
    }
    return (const char *)(cur + 1);

find_nl:
    while (cur + 32 <= e) {
        uint32_t m = (uint32_t)_mm256_movemask_epi8(
            _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)cur), vnl));
        if (m != 0) {
            return (const char *)(cur + (unsigned)__builtin_ctz(m) + 1u);
        }
        cur += 32;
    }
    while (*cur != '\n') {
        ++cur;
    }
    return (const char *)(cur + 1);
}

#endif // char_field_range_avx2

#if defined(CAWK_X86_DISPATCH) || defined(CAWK_X86_STATIC_AVX512)
CAWK_TARGET_AVX512 static const char *char_field_range_avx512(const char *p, const char *end,
                                                              char sep, uint32_t k,
                                                              const char **out_fs,
                                                              const char **out_fe) {
    const uint8_t *cur = (const uint8_t *)p;
    const uint8_t *e = (const uint8_t *)end;
    const uint8_t u_sep = (uint8_t)sep;
    const __m512i vsep = _mm512_set1_epi8(sep);
    const __m512i vnl = _mm512_set1_epi8('\n');

    if (k == 1u) {
        *out_fs = p;
        goto find_fe;
    }
    uint32_t rem = k - 1u;
    while (cur + 64 <= e) {
        __m512i v = _mm512_loadu_si512((const void *)cur);
        uint64_t sep_mask = (uint64_t)_mm512_cmpeq_epi8_mask(v, vsep);
        uint64_t nl_mask = (uint64_t)_mm512_cmpeq_epi8_mask(v, vnl);
        if (CAWK_LIKELY(nl_mask == 0ULL)) {
            uint32_t cnt = (uint32_t)__builtin_popcountll(sep_mask);
            if (cnt < rem) {
                rem -= cnt;
                cur += 64;
                continue;
            }
            while (rem > 1u) {
                sep_mask &= sep_mask - 1ULL;
                --rem;
            }
            unsigned d_off = (unsigned)__builtin_ctzll(sep_mask);
            *out_fs = (const char *)(cur + d_off + 1u);
            uint64_t after = sep_mask & (sep_mask - 1ULL);
            if (CAWK_LIKELY(after != 0ULL)) {
                *out_fe = (const char *)(cur + (unsigned)__builtin_ctzll(after));
                cur += 64;
                goto find_nl;
            }
            cur += 64;
            goto find_fe;
        } else {
            unsigned nl_pos = (unsigned)__builtin_ctzll(nl_mask);
            const char *next_line = (const char *)(cur + nl_pos + 1u);
            uint64_t seps = sep_mask & ((1ULL << nl_pos) - 1ULL);
            uint32_t cnt = (uint32_t)__builtin_popcountll(seps);
            if (CAWK_UNLIKELY(cnt < rem)) {
                *out_fs = (const char *)(cur + nl_pos);
                *out_fe = (const char *)(cur + nl_pos);
                return next_line;
            }
            while (rem > 1u) {
                seps &= seps - 1ULL;
                --rem;
            }
            unsigned d_off = (unsigned)__builtin_ctzll(seps);
            *out_fs = (const char *)(cur + d_off + 1u);
            uint64_t after = (seps & (seps - 1ULL)) | nl_mask;
            *out_fe = (const char *)(cur + (unsigned)__builtin_ctzll(after));
            return next_line;
        }
    }
    for (; rem > 0u; --rem) {
        while (*cur != u_sep && *cur != '\n') {
            ++cur;
        }
        if (*cur == '\n') {
            *out_fs = (const char *)cur;
            *out_fe = (const char *)cur;
            return (const char *)(cur + 1);
        }
        ++cur;
    }
    *out_fs = (const char *)cur;

find_fe:
    while (cur + 64 <= e) {
        __m512i v = _mm512_loadu_si512((const void *)cur);
        uint64_t sep_mask = (uint64_t)_mm512_cmpeq_epi8_mask(v, vsep);
        uint64_t nl_mask = (uint64_t)_mm512_cmpeq_epi8_mask(v, vnl);
        uint64_t stop = sep_mask | nl_mask;
        if (stop != 0ULL) {
            *out_fe = (const char *)(cur + (unsigned)__builtin_ctzll(stop));
            if (nl_mask != 0ULL) {
                return (const char *)(cur + (unsigned)__builtin_ctzll(nl_mask) + 1u);
            }
            cur += 64;
            goto find_nl;
        }
        cur += 64;
    }
    while (*cur != u_sep && *cur != '\n') {
        ++cur;
    }
    *out_fe = (const char *)cur;
    while (*cur != '\n') {
        ++cur;
    }
    return (const char *)(cur + 1);

find_nl:
    while (cur + 64 <= e) {
        uint64_t m =
            (uint64_t)_mm512_cmpeq_epi8_mask(_mm512_loadu_si512((const void *)cur), vnl);
        if (m != 0ULL) {
            return (const char *)(cur + (unsigned)__builtin_ctzll(m) + 1u);
        }
        cur += 64;
    }
    while (*cur != '\n') {
        ++cur;
    }
    return (const char *)(cur + 1);
}
#endif // char_field_range_avx512

#if defined(CAWK_X86_DISPATCH)
static void count_ws_words_sse2(const char *buf, size_t len, uint8_t *io_prev_delim,
                                uint64_t *out_words, uint64_t *out_lines) {
    const uint8_t *p = (const uint8_t *)buf;
    const uint8_t *end = p + len;
    const __m128i vsp = _mm_set1_epi8(' ');
    const __m128i vtab = _mm_set1_epi8('\t');
    const __m128i vnl = _mm_set1_epi8('\n');
    uint32_t prev_d = *io_prev_delim ? 1u : 0u;
    uint64_t words = 0;
    uint64_t lines = 0;

    while (p + 16 <= end) {
        __m128i v = _mm_loadu_si128((const __m128i *)p);
        __m128i nl = _mm_cmpeq_epi8(v, vnl);
        __m128i d = _mm_or_si128(_mm_or_si128(_mm_cmpeq_epi8(v, vsp), _mm_cmpeq_epi8(v, vtab)), nl);
        uint32_t d_mask = (uint32_t)_mm_movemask_epi8(d);
        uint32_t nl_mask = (uint32_t)_mm_movemask_epi8(nl);
        uint32_t starts = (~d_mask & 0xFFFFu) & ((d_mask << 1) | prev_d);
        words += (uint64_t)__builtin_popcount(starts);
        lines += (uint64_t)__builtin_popcount(nl_mask);
        prev_d = (d_mask >> 15) & 1u;
        p += 16;
    }
    while (p < end) {
        uint8_t c = *p++;
        uint32_t is_nl = (c == '\n');
        uint32_t is_d = (c == ' ' || c == '\t' || is_nl);
        if (prev_d && !is_d) {
            words++;
        }
        lines += is_nl;
        prev_d = is_d;
    }
    *io_prev_delim = (uint8_t)prev_d;
    *out_words = words;
    *out_lines = lines;
}

#endif // count_ws_words_sse2

#if defined(CAWK_X86_DISPATCH) || defined(CAWK_X86_STATIC_AVX2)
CAWK_TARGET_AVX2 static void count_ws_words_avx2(const char *buf, size_t len,
                                                 uint8_t *io_prev_delim, uint64_t *out_words,
                                                 uint64_t *out_lines) {
    const uint8_t *p = (const uint8_t *)buf;
    const uint8_t *end = p + len;
    const __m256i vsp = _mm256_set1_epi8(' ');
    const __m256i vtab = _mm256_set1_epi8('\t');
    const __m256i vnl = _mm256_set1_epi8('\n');
    uint32_t prev_d = *io_prev_delim ? 1u : 0u;
    uint64_t words = 0;
    uint64_t lines = 0;

    while (p + 32 <= end) {
        __m256i v = _mm256_loadu_si256((const __m256i *)p);
        __m256i nl = _mm256_cmpeq_epi8(v, vnl);
        __m256i d =
            _mm256_or_si256(_mm256_or_si256(_mm256_cmpeq_epi8(v, vsp), _mm256_cmpeq_epi8(v, vtab)),
                            nl);
        uint32_t d_mask = (uint32_t)_mm256_movemask_epi8(d);
        uint32_t nl_mask = (uint32_t)_mm256_movemask_epi8(nl);
        uint32_t starts = (~d_mask) & ((d_mask << 1) | prev_d);
        words += (uint64_t)__builtin_popcount(starts);
        lines += (uint64_t)__builtin_popcount(nl_mask);
        prev_d = (d_mask >> 31) & 1u;
        p += 32;
    }
    while (p < end) {
        uint8_t c = *p++;
        uint32_t is_nl = (c == '\n');
        uint32_t is_d = (c == ' ' || c == '\t' || is_nl);
        if (prev_d && !is_d) {
            words++;
        }
        lines += is_nl;
        prev_d = is_d;
    }
    *io_prev_delim = (uint8_t)prev_d;
    *out_words = words;
    *out_lines = lines;
}

#endif // count_ws_words_avx2

#if defined(CAWK_X86_DISPATCH) || defined(CAWK_X86_STATIC_AVX512)
CAWK_TARGET_AVX512 static void count_ws_words_avx512(const char *buf, size_t len,
                                                     uint8_t *io_prev_delim, uint64_t *out_words,
                                                     uint64_t *out_lines) {
    const uint8_t *p = (const uint8_t *)buf;
    const uint8_t *end = p + len;
    const __m512i vsp = _mm512_set1_epi8(' ');
    const __m512i vtab = _mm512_set1_epi8('\t');
    const __m512i vnl = _mm512_set1_epi8('\n');
    uint64_t prev_d = *io_prev_delim ? 1ULL : 0ULL;
    uint64_t words = 0;
    uint64_t lines = 0;

    while (p + 64 <= end) {
        __m512i v = _mm512_loadu_si512((const void *)p);
        uint64_t nl_mask = (uint64_t)_mm512_cmpeq_epi8_mask(v, vnl);
        uint64_t d_mask = (uint64_t)_mm512_cmpeq_epi8_mask(v, vsp) |
                          (uint64_t)_mm512_cmpeq_epi8_mask(v, vtab) | nl_mask;
        uint64_t starts = (~d_mask) & ((d_mask << 1) | prev_d);
        words += (uint64_t)__builtin_popcountll(starts);
        lines += (uint64_t)__builtin_popcountll(nl_mask);
        prev_d = d_mask >> 63;
        p += 64;
    }
    while (p < end) {
        uint8_t c = *p++;
        uint64_t is_nl = (c == '\n');
        uint64_t is_d = (c == ' ' || c == '\t' || is_nl);
        if (prev_d && !is_d) {
            words++;
        }
        lines += is_nl;
        prev_d = is_d;
    }
    *io_prev_delim = (uint8_t)prev_d;
    *out_words = words;
    *out_lines = lines;
}
#endif // count_ws_words_avx512

#if defined(CAWK_X86_DISPATCH)
static void count_char_nf_sse2(const char *buf, size_t len, char sep, uint8_t *io_prev_nl,
                               uint64_t *out_nf, uint64_t *out_lines) {
    const uint8_t *p = (const uint8_t *)buf;
    const uint8_t *end = p + len;
    const uint8_t u_sep = (uint8_t)sep;
    const __m128i vsep = _mm_set1_epi8(sep);
    const __m128i vnl = _mm_set1_epi8('\n');
    uint32_t prev_nl = *io_prev_nl ? 1u : 0u;
    uint64_t nf = 0;
    uint64_t lines = 0;

    while (p + 16 <= end) {
        __m128i v = _mm_loadu_si128((const __m128i *)p);
        uint32_t sep_mask = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(v, vsep));
        uint32_t nl_mask = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(v, vnl));
        uint32_t starts = (~nl_mask & 0xFFFFu) & ((nl_mask << 1) | prev_nl);
        nf += (uint64_t)__builtin_popcount(sep_mask) + (uint64_t)__builtin_popcount(starts);
        lines += (uint64_t)__builtin_popcount(nl_mask);
        prev_nl = (nl_mask >> 15) & 1u;
        p += 16;
    }
    while (p < end) {
        uint8_t c = *p++;
        if (c == '\n') {
            lines++;
            prev_nl = 1u;
        } else {
            if (prev_nl) {
                nf++;
            }
            if (c == u_sep) {
                nf++;
            }
            prev_nl = 0u;
        }
    }
    *io_prev_nl = (uint8_t)prev_nl;
    *out_nf = nf;
    *out_lines = lines;
}

#endif // count_char_nf_sse2

#if defined(CAWK_X86_DISPATCH) || defined(CAWK_X86_STATIC_AVX2)
CAWK_TARGET_AVX2 static void count_char_nf_avx2(const char *buf, size_t len, char sep,
                                                uint8_t *io_prev_nl, uint64_t *out_nf,
                                                uint64_t *out_lines) {
    const uint8_t *p = (const uint8_t *)buf;
    const uint8_t *end = p + len;
    const uint8_t u_sep = (uint8_t)sep;
    const __m256i vsep = _mm256_set1_epi8(sep);
    const __m256i vnl = _mm256_set1_epi8('\n');
    uint32_t prev_nl = *io_prev_nl ? 1u : 0u;
    uint64_t nf = 0;
    uint64_t lines = 0;

    while (p + 32 <= end) {
        __m256i v = _mm256_loadu_si256((const __m256i *)p);
        uint32_t sep_mask = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, vsep));
        uint32_t nl_mask = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, vnl));
        uint32_t starts = (~nl_mask) & ((nl_mask << 1) | prev_nl);
        nf += (uint64_t)__builtin_popcount(sep_mask) + (uint64_t)__builtin_popcount(starts);
        lines += (uint64_t)__builtin_popcount(nl_mask);
        prev_nl = (nl_mask >> 31) & 1u;
        p += 32;
    }
    while (p < end) {
        uint8_t c = *p++;
        if (c == '\n') {
            lines++;
            prev_nl = 1u;
        } else {
            if (prev_nl) {
                nf++;
            }
            if (c == u_sep) {
                nf++;
            }
            prev_nl = 0u;
        }
    }
    *io_prev_nl = (uint8_t)prev_nl;
    *out_nf = nf;
    *out_lines = lines;
}
#endif // count_char_nf_avx2

#if defined(CAWK_X86_DISPATCH) || defined(CAWK_X86_STATIC_AVX512)
CAWK_TARGET_AVX512 static void count_char_nf_avx512(const char *buf, size_t len, char sep,
                                                    uint8_t *io_prev_nl, uint64_t *out_nf,
                                                    uint64_t *out_lines) {
    const uint8_t *p = (const uint8_t *)buf;
    const uint8_t *end = p + len;
    const uint8_t u_sep = (uint8_t)sep;
    const __m512i vsep = _mm512_set1_epi8(sep);
    const __m512i vnl = _mm512_set1_epi8('\n');
    uint64_t prev_nl = *io_prev_nl ? 1ULL : 0ULL;
    uint64_t nf = 0;
    uint64_t lines = 0;

    while (p + 64 <= end) {
        __m512i v = _mm512_loadu_si512((const void *)p);
        uint64_t sep_mask = (uint64_t)_mm512_cmpeq_epi8_mask(v, vsep);
        uint64_t nl_mask = (uint64_t)_mm512_cmpeq_epi8_mask(v, vnl);
        uint64_t starts = (~nl_mask) & ((nl_mask << 1) | prev_nl);
        nf += (uint64_t)__builtin_popcountll(sep_mask) + (uint64_t)__builtin_popcountll(starts);
        lines += (uint64_t)__builtin_popcountll(nl_mask);
        prev_nl = nl_mask >> 63;
        p += 64;
    }
    while (p < end) {
        uint8_t c = *p++;
        if (c == '\n') {
            lines++;
            prev_nl = 1ULL;
        } else {
            if (prev_nl) {
                nf++;
            }
            if (c == u_sep) {
                nf++;
            }
            prev_nl = 0ULL;
        }
    }
    *io_prev_nl = (uint8_t)prev_nl;
    *out_nf = nf;
    *out_lines = lines;
}
#endif // count_char_nf_avx512

const char *cawk_simd_ws_field_range(const char *p, const char *end, uint32_t k,
                                     const char **out_fs, const char **out_fe) {
#if defined(CAWK_X86_STATIC_AVX512)
    return ws_field_range_avx512(p, end, k, out_fs, out_fe);
#elif defined(CAWK_X86_STATIC_AVX2)
    return ws_field_range_avx2(p, end, k, out_fs, out_fe);
#else
    uint32_t caps = x86_detect_caps();
    if ((size_t)(end - p) >= 64 && (caps & CAWK_X86_AVX512BW)) {
        return ws_field_range_avx512(p, end, k, out_fs, out_fe);
    }
    if (caps & CAWK_X86_AVX2) {
        return ws_field_range_avx2(p, end, k, out_fs, out_fe);
    }
    return ws_field_range_sse2(p, end, k, out_fs, out_fe);
#endif
}

const char *cawk_simd_char_field_range(const char *p, const char *end, char sep, uint32_t k,
                                       const char **out_fs, const char **out_fe) {
#if defined(CAWK_X86_STATIC_AVX512)
    return char_field_range_avx512(p, end, sep, k, out_fs, out_fe);
#elif defined(CAWK_X86_STATIC_AVX2)
    return char_field_range_avx2(p, end, sep, k, out_fs, out_fe);
#else
    uint32_t caps = x86_detect_caps();
    if ((size_t)(end - p) >= 64 && (caps & CAWK_X86_AVX512BW)) {
        return char_field_range_avx512(p, end, sep, k, out_fs, out_fe);
    }
    if (caps & CAWK_X86_AVX2) {
        return char_field_range_avx2(p, end, sep, k, out_fs, out_fe);
    }
    return char_field_range_sse2(p, end, sep, k, out_fs, out_fe);
#endif
}

void cawk_simd_count_ws_words(const char *buf, size_t len, uint8_t *io_prev_delim,
                              uint64_t *out_words, uint64_t *out_lines) {
#if defined(CAWK_X86_STATIC_AVX512)
    count_ws_words_avx512(buf, len, io_prev_delim, out_words, out_lines);
#elif defined(CAWK_X86_STATIC_AVX2)
    count_ws_words_avx2(buf, len, io_prev_delim, out_words, out_lines);
#else
    uint32_t caps = x86_detect_caps();
    if (len >= 64 && (caps & CAWK_X86_AVX512BW)) {
        count_ws_words_avx512(buf, len, io_prev_delim, out_words, out_lines);
        return;
    }
    if (caps & CAWK_X86_AVX2) {
        count_ws_words_avx2(buf, len, io_prev_delim, out_words, out_lines);
        return;
    }
    count_ws_words_sse2(buf, len, io_prev_delim, out_words, out_lines);
#endif
}

void cawk_simd_count_char_nf(const char *buf, size_t len, char sep, uint8_t *io_prev_nl,
                             uint64_t *out_nf, uint64_t *out_lines) {
#if defined(CAWK_X86_STATIC_AVX512)
    count_char_nf_avx512(buf, len, sep, io_prev_nl, out_nf, out_lines);
#elif defined(CAWK_X86_STATIC_AVX2)
    count_char_nf_avx2(buf, len, sep, io_prev_nl, out_nf, out_lines);
#else
    uint32_t caps = x86_detect_caps();
    if (len >= 64 && (caps & CAWK_X86_AVX512BW)) {
        count_char_nf_avx512(buf, len, sep, io_prev_nl, out_nf, out_lines);
        return;
    }
    if (caps & CAWK_X86_AVX2) {
        count_char_nf_avx2(buf, len, sep, io_prev_nl, out_nf, out_lines);
        return;
    }
    count_char_nf_sse2(buf, len, sep, io_prev_nl, out_nf, out_lines);
#endif
}

// ============================================================================
// RISC-V RVV 1.0
// ============================================================================

#elif defined(__riscv) && defined(__riscv_v)

const char *cawk_simd_memchr(const char *buf, uint8_t needle, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t i = 0;
    while (i < len) {
        size_t vl = __riscv_vsetvl_e8m8(len - i);
        vuint8m8_t v = __riscv_vle8_v_u8m8(p + i, vl);
        vbool1_t eq = __riscv_vmseq_vx_u8m8_b1(v, needle, vl);
        long first = __riscv_vfirst_m_b1(eq, vl);
        if (first >= 0) {
            return (const char *)(p + i + (size_t)first);
        }
        i += vl;
    }
    return nullptr;
}

const char *cawk_simd_memrchr(const char *buf, uint8_t needle, size_t len) {
    const uint8_t *start = (const uint8_t *)buf;
    const uint8_t *p = start + len;
    while (p > start) {
        --p;
        if (*p == needle) {
            return (const char *)p;
        }
    }
    return nullptr;
}

const char *cawk_simd_skip_sp_tab(const char *p, const char *end) {
    const uint8_t *cur = (const uint8_t *)p;
    size_t len = (size_t)(end - p);
    size_t i = 0;
    while (i < len) {
        size_t vl = __riscv_vsetvl_e8m4(len - i);
        vuint8m4_t v = __riscv_vle8_v_u8m4(cur + i, vl);
        vbool2_t ws = __riscv_vmor_mm_b2(__riscv_vmseq_vx_u8m4_b2(v, ' ', vl),
                                         __riscv_vmseq_vx_u8m4_b2(v, '\t', vl), vl);
        vbool2_t non_ws = __riscv_vmnot_m_b2(ws, vl);
        long first = __riscv_vfirst_m_b2(non_ws, vl);
        if (first >= 0) {
            return (const char *)(cur + i + (size_t)first);
        }
        i += vl;
    }
    return end;
}

const char *cawk_simd_find_sp_tab(const char *p, const char *end) {
    const uint8_t *cur = (const uint8_t *)p;
    size_t len = (size_t)(end - p);
    size_t i = 0;
    while (i < len) {
        size_t vl = __riscv_vsetvl_e8m4(len - i);
        vuint8m4_t v = __riscv_vle8_v_u8m4(cur + i, vl);
        vbool2_t ws = __riscv_vmor_mm_b2(__riscv_vmseq_vx_u8m4_b2(v, ' ', vl),
                                         __riscv_vmseq_vx_u8m4_b2(v, '\t', vl), vl);
        long first = __riscv_vfirst_m_b2(ws, vl);
        if (first >= 0) {
            return (const char *)(cur + i + (size_t)first);
        }
        i += vl;
    }
    return end;
}

size_t cawk_simd_count_nl(const char *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t i = 0;
    size_t total = 0;
    while (i < len) {
        size_t vl = __riscv_vsetvl_e8m8(len - i);
        vuint8m8_t v = __riscv_vle8_v_u8m8(p + i, vl);
        vbool1_t eq = __riscv_vmseq_vx_u8m8_b1(v, '\n', vl);
        total += (size_t)__riscv_vcpop_m_b1(eq, vl);
        i += vl;
    }
    return total;
}

const char *cawk_simd_find_lit(const cawk_lit_finder_t *f, const char *hay, size_t len) {
    if (CAWK_UNLIKELY(f->len == 0)) {
        return hay;
    }
    if (CAWK_UNLIKELY(len < f->len)) {
        return nullptr;
    }
    if (f->len == 1) {
        return cawk_simd_memchr(hay, f->b0, len);
    }
    const uint8_t *h = (const uint8_t *)hay;
    const size_t nlen = f->len;
    const size_t off0 = f->off0;
    const size_t off1 = f->off1;
    const size_t count = len - nlen + 1;
    size_t i = 0;
    while (i < count) {
        size_t vl = __riscv_vsetvl_e8m4(count - i);
        vuint8m4_t v0 = __riscv_vle8_v_u8m4(h + i + off0, vl);
        vuint8m4_t v1 = __riscv_vle8_v_u8m4(h + i + off1, vl);
        vbool2_t eq = __riscv_vmand_mm_b2(__riscv_vmseq_vx_u8m4_b2(v0, f->b0, vl),
                                          __riscv_vmseq_vx_u8m4_b2(v1, f->b1, vl), vl);
        long first = __riscv_vfirst_m_b2(eq, vl);
        if (first >= 0) {
            for (size_t k = (size_t)first; k < vl; ++k) {
                if (h[i + k + off0] == f->b0 && h[i + k + off1] == f->b1 &&
                    memcmp(hay + i + k, f->needle, nlen) == 0) {
                    return hay + i + k;
                }
            }
        }
        i += vl;
    }
    return nullptr;
}

// ============================================================================
// Portable Scalar Fallback
// ============================================================================

#else

const char *cawk_simd_memchr(const char *buf, uint8_t needle, size_t len) {
    if (len == 0) {
        return nullptr;
    }
    return (const char *)memchr(buf, (int)needle, len);
}

const char *cawk_simd_memrchr(const char *buf, uint8_t needle, size_t len) {
    const uint8_t *p = (const uint8_t *)buf + len;
    const uint8_t *start = (const uint8_t *)buf;
    while (p > start) {
        --p;
        if (*p == needle) {
            return (const char *)p;
        }
    }
    return nullptr;
}

const char *cawk_simd_skip_sp_tab(const char *p, const char *end) {
    while (p < end && (*p == ' ' || *p == '\t')) {
        ++p;
    }
    return p;
}

const char *cawk_simd_find_sp_tab(const char *p, const char *end) {
    while (p < end && *p != ' ' && *p != '\t') {
        ++p;
    }
    return p;
}

size_t cawk_simd_count_nl(const char *buf, size_t len) {
    size_t total = 0;
    for (size_t i = 0; i < len; ++i) {
        total += (buf[i] == '\n');
    }
    return total;
}

const char *cawk_simd_find_lit(const cawk_lit_finder_t *f, const char *hay, size_t len) {
    if (CAWK_UNLIKELY(f->len == 0)) {
        return hay;
    }
    if (CAWK_UNLIKELY(len < f->len)) {
        return nullptr;
    }
    if (f->len == 1) {
        return cawk_simd_memchr(hay, f->b0, len);
    }
    const size_t nlen = f->len;
    const size_t off0 = f->off0;
    const size_t off1 = f->off1;
    const uint8_t b0 = f->b0;
    const uint8_t b1 = f->b1;
    const uint8_t *h = (const uint8_t *)hay;
    const size_t max_pos = len - nlen;

    for (size_t i = 0; i <= max_pos; ++i) {
        if (h[i + off0] == b0 && h[i + off1] == b1 && memcmp(hay + i, f->needle, nlen) == 0) {
            return hay + i;
        }
    }
    return nullptr;
}

#endif

#if !defined(__aarch64__) && !defined(__x86_64__)

const char *cawk_simd_ws_field_range(const char *p, const char *end, uint32_t k,
                                     const char **out_fs, const char **out_fe) {
    (void)end;
    while (*p == ' ' || *p == '\t') {
        ++p;
    }
    for (uint32_t f = 1; f < k; ++f) {
        if (*p == '\n') {
            *out_fs = p;
            *out_fe = p;
            return p + 1;
        }
        while (*p != ' ' && *p != '\t' && *p != '\n') {
            ++p;
        }
        while (*p == ' ' || *p == '\t') {
            ++p;
        }
    }
    *out_fs = p;
    while (*p != ' ' && *p != '\t' && *p != '\n') {
        ++p;
    }
    *out_fe = p;
    while (*p != '\n') {
        ++p;
    }
    return p + 1;
}

const char *cawk_simd_char_field_range(const char *p, const char *end, char sep, uint32_t k,
                                       const char **out_fs, const char **out_fe) {
    (void)end;
    for (uint32_t f = 1; f < k; ++f) {
        while (*p != sep && *p != '\n') {
            ++p;
        }
        if (*p == '\n') {
            *out_fs = p;
            *out_fe = p;
            return p + 1;
        }
        ++p;
    }
    *out_fs = p;
    while (*p != sep && *p != '\n') {
        ++p;
    }
    *out_fe = p;
    while (*p != '\n') {
        ++p;
    }
    return p + 1;
}

void cawk_simd_count_ws_words(const char *buf, size_t len, uint8_t *io_prev_delim,
                              uint64_t *out_words, uint64_t *out_lines) {
    uint8_t prev_d = *io_prev_delim ? 1u : 0u;
    uint64_t words = 0;
    uint64_t lines = 0;
    for (size_t i = 0; i < len; ++i) {
        unsigned char c = (unsigned char)buf[i];
        uint8_t is_nl = (c == '\n');
        uint8_t is_d = (c == ' ' || c == '\t' || is_nl);
        if (prev_d && !is_d) {
            words++;
        }
        lines += is_nl;
        prev_d = is_d;
    }
    *io_prev_delim = prev_d;
    *out_words = words;
    *out_lines = lines;
}

void cawk_simd_count_char_nf(const char *buf, size_t len, char sep, uint8_t *io_prev_nl,
                             uint64_t *out_nf, uint64_t *out_lines) {
    uint8_t prev_nl = *io_prev_nl ? 1u : 0u;
    uint64_t nf = 0;
    uint64_t lines = 0;
    for (size_t i = 0; i < len; ++i) {
        char c = buf[i];
        if (c == '\n') {
            lines++;
            prev_nl = 1u;
        } else {
            if (prev_nl) {
                nf++;
            }
            if (c == sep) {
                nf++;
            }
            prev_nl = 0u;
        }
    }
    *io_prev_nl = prev_nl;
    *out_nf = nf;
    *out_lines = lines;
}

#endif

// ============================================================================
// Dual-field SIMD extractors (single-pass for $1+$m and adjacent $k+$(k+1))
// ============================================================================

const char *cawk_simd_ws_fields_2(const char *p, const char *end, uint32_t k, uint32_t m,
                                  const char **out_ks, const char **out_ke,
                                  const char **out_ms, const char **out_me) {
    if (k == m) {
        const char *next = cawk_simd_ws_field_range(p, end, k, out_ks, out_ke);
        *out_ms = *out_ks;
        *out_me = *out_ke;
        return next;
    }
    uint32_t f1 = k < m ? k : m;
    uint32_t f2 = k < m ? m : k;
    const char *s1 = nullptr;
    const char *e1 = nullptr;
    const char *s2 = nullptr;
    const char *e2 = nullptr;
    const char *next = nullptr;

    if (f1 == 1u) {
        const char *q = p;
        while (*q == ' ' || *q == '\t') {
            ++q;
        }
        if (CAWK_UNLIKELY(*q == '\n')) {
            s1 = e1 = s2 = e2 = q;
            next = q + 1;
        } else {
            s1 = q;
            while (*q != ' ' && *q != '\t' && *q != '\n') {
                ++q;
            }
            e1 = q;
            if (CAWK_UNLIKELY(*q == '\n')) {
                s2 = e2 = q;
                next = q + 1;
            } else {
                next = cawk_simd_ws_field_range(q, end, f2 - 1u, &s2, &e2);
            }
        }
    } else {
        next = cawk_simd_ws_field_range(p, end, f1, &s1, &e1);
        s2 = e2 = next - 1;
        if (CAWK_LIKELY(e1 < next - 1)) {
            if (f2 == f1 + 1u) {
                const char *q = e1;
                while (*q == ' ' || *q == '\t') {
                    ++q;
                }
                s2 = q;
                while (*q != ' ' && *q != '\t' && *q != '\n') {
                    ++q;
                }
                e2 = q;
            } else {
                (void)cawk_simd_ws_field_range(e1, next, f2 - f1, &s2, &e2);
            }
        }
    }

    if (k < m) {
        *out_ks = s1;
        *out_ke = e1;
        *out_ms = s2;
        *out_me = e2;
    } else {
        *out_ks = s2;
        *out_ke = e2;
        *out_ms = s1;
        *out_me = e1;
    }
    return next;
}

const char *cawk_simd_char_fields_2(const char *p, const char *end, char sep, uint32_t k,
                                    uint32_t m, const char **out_ks, const char **out_ke,
                                    const char **out_ms, const char **out_me) {
    if (k == m) {
        const char *next = cawk_simd_char_field_range(p, end, sep, k, out_ks, out_ke);
        *out_ms = *out_ks;
        *out_me = *out_ke;
        return next;
    }
    uint32_t f1 = k < m ? k : m;
    uint32_t f2 = k < m ? m : k;
    const char *s1 = nullptr;
    const char *e1 = nullptr;
    const char *s2 = nullptr;
    const char *e2 = nullptr;
    const char *next = nullptr;

#if defined(__aarch64__)
    // Single-pass NEON dual-field extractor: touches every byte of the line at most once!
    {
        const uint8_t *cur = (const uint8_t *)p;
        const uint8_t *e = (const uint8_t *)end;
        const uint8_t u_sep = (uint8_t)sep;
        const uint8x16_t vsep = vdupq_n_u8(u_sep);
        const uint8x16_t vnl = vdupq_n_u8('\n');
        const uint8x16_t vbm = vld1q_u8(NEON_BITMASK_16);

        uint32_t seen = 0; // 1-based index of delimiters seen so far on this line
        if (f1 == 1u) {
            s1 = p;
        }
        // Scan 16B chunks until we locate e2 (delimiter f2) or hit '\n'
        while (cur + 16 <= e) {
            uint8x16_t v = vld1q_u8(cur);
            uint32_t both = neon_movemask16_pair(vceqq_u8(v, vsep), vceqq_u8(v, vnl), vbm);
            uint32_t sep_mask = both & 0xFFFFu;
            uint32_t nl_mask = both >> 16;

            if (CAWK_LIKELY(nl_mask == 0)) {
                while (sep_mask != 0) {
                    unsigned off = (unsigned)__builtin_ctz(sep_mask);
                    sep_mask &= sep_mask - 1u;
                    seen++;
                    if (seen == f1 - 1u) {
                        s1 = (const char *)(cur + off + 1u);
                    } else if (seen == f1) {
                        e1 = (const char *)(cur + off);
                        if (f2 == f1 + 1u) {
                            s2 = (const char *)(cur + off + 1u);
                        }
                    } else if (seen == f2 - 1u) {
                        s2 = (const char *)(cur + off + 1u);
                    } else if (seen == f2) {
                        e2 = (const char *)(cur + off);
                        cur += 16;
                        goto neon2_find_nl;
                    }
                }
                cur += 16;
            } else {
                unsigned nl_pos = (unsigned)__builtin_ctz(nl_mask);
                const char *nl_ptr = (const char *)(cur + nl_pos);
                next = nl_ptr + 1;
                uint32_t seps = sep_mask & ((1u << nl_pos) - 1u);
                while (seps != 0) {
                    unsigned off = (unsigned)__builtin_ctz(seps);
                    seps &= seps - 1u;
                    seen++;
                    if (seen == f1 - 1u) {
                        s1 = (const char *)(cur + off + 1u);
                    } else if (seen == f1) {
                        e1 = (const char *)(cur + off);
                        if (f2 == f1 + 1u) {
                            s2 = (const char *)(cur + off + 1u);
                        }
                    } else if (seen == f2 - 1u) {
                        s2 = (const char *)(cur + off + 1u);
                    } else if (seen == f2) {
                        e2 = (const char *)(cur + off);
                        goto char2_done;
                    }
                }
                if (s1 == nullptr) s1 = nl_ptr;
                if (e1 == nullptr) e1 = nl_ptr;
                if (s2 == nullptr) s2 = nl_ptr;
                if (e2 == nullptr) e2 = nl_ptr;
                goto char2_done;
            }
        }
        // Scalar tail for final <16 bytes of sentinel-terminated buffer
        for (;;) {
            uint8_t c = *cur;
            if (c == '\n') {
                const char *nl_ptr = (const char *)cur;
                next = nl_ptr + 1;
                if (s1 == nullptr) s1 = nl_ptr;
                if (e1 == nullptr) e1 = nl_ptr;
                if (s2 == nullptr) s2 = nl_ptr;
                if (e2 == nullptr) e2 = nl_ptr;
                goto char2_done;
            }
            if (c == u_sep) {
                seen++;
                if (seen == f1 - 1u) {
                    s1 = (const char *)(cur + 1);
                } else if (seen == f1) {
                    e1 = (const char *)cur;
                    if (f2 == f1 + 1u) {
                        s2 = (const char *)(cur + 1);
                    }
                } else if (seen == f2 - 1u) {
                    s2 = (const char *)(cur + 1);
                } else if (seen == f2) {
                    e2 = (const char *)cur;
                    ++cur;
                    goto neon2_find_nl;
                }
            }
            ++cur;
        }

    neon2_find_nl:
        while (cur + 16 <= e) {
            uint64_t nm = neon_movemask4(vceqq_u8(vld1q_u8(cur), vnl));
            if (nm != 0) {
                next = (const char *)(cur + ((unsigned)__builtin_ctzll(nm) >> 2) + 1u);
                goto char2_done;
            }
            cur += 16;
        }
        while (*cur != '\n') {
            ++cur;
        }
        next = (const char *)(cur + 1);
    }
#else
    if (f1 == 1u) {
        const char *q = p;
        s1 = q;
        while (*q != sep && *q != '\n') {
            ++q;
        }
        e1 = q;
        if (CAWK_UNLIKELY(*q == '\n')) {
            s2 = e2 = q;
            next = q + 1;
        } else {
            next = cawk_simd_char_field_range(q + 1, end, sep, f2 - 1u, &s2, &e2);
        }
    } else {
        next = cawk_simd_char_field_range(p, end, sep, f1, &s1, &e1);
        s2 = e2 = next - 1;
        if (CAWK_LIKELY(e1 < next - 1)) {
            const char *q = e1 + 1;
            if (f2 == f1 + 1u) {
                s2 = q;
                while (*q != sep && *q != '\n') {
                    ++q;
                }
                e2 = q;
            } else {
                (void)cawk_simd_char_field_range(q, next, sep, f2 - f1, &s2, &e2);
            }
        }
    }
#endif
#if defined(__aarch64__) || defined(_M_ARM64)
char2_done:
#endif

    if (k < m) {
        *out_ks = s1;
        *out_ke = e1;
        *out_ms = s2;
        *out_me = e2;
    } else {
        *out_ks = s2;
        *out_ke = e2;
        *out_ms = s1;
        *out_me = e1;
    }
    return next;
}

// ============================================================================
// One-shot exact literal substring search
// ============================================================================

const char *cawk_simd_find_exact(const char *hay, size_t hlen, const char *needle, size_t nlen) {
    if (CAWK_UNLIKELY(nlen == 0)) {
        return hay;
    }
    if (CAWK_UNLIKELY(hlen < nlen)) {
        return nullptr;
    }
    if (nlen == 1) {
        return cawk_simd_memchr(hay, (uint8_t)needle[0], hlen);
    }
    cawk_lit_finder_t f;
    if (hlen < 64 && nlen > 16) {
        f.needle = needle;
        f.len = nlen;
        f.off0 = 0;
        f.off1 = nlen - 1;
        f.b0 = (uint8_t)needle[0];
        f.b1 = (uint8_t)needle[nlen - 1];
    } else {
        cawk_lit_finder_init(&f, needle, nlen);
    }
    return cawk_simd_find_lit(&f, hay, hlen);
}
