#include "simd.h"

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#if defined(__ARM_FEATURE_SVE2)
#include <arm_sve.h>
#define CJQ_HAVE_COMPILE_SVE2 1
#elif defined(__linux__) && defined(__has_include)
#if __has_include(<arm_sve.h>) && __has_include(<sys/auxv.h>) &&                                   \
    ((defined(__clang__) && __clang_major__ >= 16) ||                                              \
     (!defined(__clang__) && defined(__GNUC__) && __GNUC__ >= 10))
#include <arm_sve.h>
#include <sys/auxv.h>
#ifndef AT_HWCAP2
#define AT_HWCAP2 26
#endif
#ifndef HWCAP2_SVE2
#define HWCAP2_SVE2 (1UL << 1)
#endif
#define CJQ_HAVE_RUNTIME_SVE2 1
#if defined(__clang__)
#define CJQ_TARGET_SVE2 __attribute__((target("+sve2")))
#else
#define CJQ_TARGET_SVE2 __attribute__((target("arch=armv8-a+sve2")))
#endif
#endif
#endif
#elif defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#elif defined(__riscv) && defined(__riscv_vector)
#include <riscv_vector.h>
#endif

// ---------------------------------------------------------------------------
// Scalar helpers (also used for tails and fallback architectures)
// ---------------------------------------------------------------------------

static inline bool cjq_is_ws_u8(uint8_t c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

static inline bool cjq_is_str_special_u8(uint8_t c) {
    return c < 0x20u || c == '"' || c == '\\';
}

static inline bool cjq_is_str_esc_u8(uint8_t c) {
    return c < 0x20u || c == '"' || c == '\\' || c == 0x7Fu;
}

static inline bool cjq_is_struct_u8(uint8_t c) {
    return c == '"' || (c | 0x20u) == 0x7Bu || (c | 0x20u) == 0x7Du;
}

static inline bool cjq_is_hex_u8(uint8_t c) {
    return (c >= '0' && c <= '9') || ((c | 0x20u) >= 'a' && (c | 0x20u) <= 'f');
}

static inline bool cjq_is_ident_u8(uint8_t c) {
    return (c >= '0' && c <= '9') || ((c | 0x20u) >= 'a' && (c | 0x20u) <= 'z') || c == '_';
}

[[maybe_unused]] static inline const char *cjq_skip_ws_scalar(const char *p, const char *end) {
    while (p < end && cjq_is_ws_u8((uint8_t)*p)) {
        p++;
    }
    return p;
}

[[maybe_unused]] static inline const char *cjq_scan_str_scalar(const char *p, const char *end) {
    while (p < end && !cjq_is_str_special_u8((uint8_t)*p)) {
        p++;
    }
    return p;
}

[[maybe_unused]] static inline const char *cjq_scan_str_esc_scalar(const char *p,
                                                                   const char *end) {
    while (p < end && !cjq_is_str_esc_u8((uint8_t)*p)) {
        p++;
    }
    return p;
}

[[maybe_unused]] static inline const char *cjq_scan_struct_scalar(const char *p, const char *end) {
    while (p < end && !cjq_is_struct_u8((uint8_t)*p)) {
        p++;
    }
    return p;
}

[[maybe_unused]] static inline const char *cjq_memchr_scalar(const char *buf, uint8_t needle,
                                                             size_t len) {
    for (size_t i = 0; i < len; ++i) {
        if ((uint8_t)buf[i] == needle) {
            return buf + i;
        }
    }
    return nullptr;
}

[[maybe_unused]] static inline const char *cjq_memrchr_scalar(const char *buf, uint8_t needle,
                                                              size_t len) {
    for (size_t i = len; i > 0; --i) {
        if ((uint8_t)buf[i - 1] == needle) {
            return buf + (i - 1);
        }
    }
    return nullptr;
}

[[maybe_unused]] static inline const char *cjq_find_exact_tail(const char *hay, size_t hlen,
                                                               const char *needle, size_t nlen,
                                                               size_t start) {
    size_t limit = hlen - nlen + 1;
    uint8_t first = (uint8_t)needle[0];
    uint8_t last = (uint8_t)needle[nlen - 1];
    size_t i = start;
    while (i < limit) {
        const char *hit = cjq_simd_memchr(hay + i, first, limit - i);
        if (hit == nullptr) {
            return nullptr;
        }
        if ((uint8_t)hit[nlen - 1] == last &&
            (nlen <= 2 || memcmp(hit + 1, needle + 1, nlen - 2) == 0)) {
            return hit;
        }
        i = (size_t)(hit - hay) + 1;
    }
    return nullptr;
}

// ---------------------------------------------------------------------------
// Architecture-specific SIMD backends
// ---------------------------------------------------------------------------

#if defined(__aarch64__) || defined(_M_ARM64)

#if !defined(CJQ_HAVE_COMPILE_SVE2)

CJQ_INLINE uint64_t cjq_neon_movemask4(uint8x16_t mask) {
    uint8x8_t narrowed = vshrn_n_u16(vreinterpretq_u16_u8(mask), 4);
    return vget_lane_u64(vreinterpret_u64_u8(narrowed), 0);
}

static const char *cjq_skip_ws_neon(const char *p, const char *end) {
    if (p >= end || !cjq_is_ws_u8((uint8_t)*p)) {
        return p;
    }
    p++;
    if (p >= end || !cjq_is_ws_u8((uint8_t)*p)) {
        return p;
    }
    p++;
    if ((size_t)(end - p) >= 16) {
        static const uint8_t ws_tbl_arr[16] = {
            ' ', 0, 0, 0, 0, 0, 0, 0, 0, '\t', '\n', 0, 0, '\r', 0, 0,
        };
        const uint8x16_t ws_tbl = vld1q_u8(ws_tbl_arr);
        const uint8x16_t lo_mask = vdupq_n_u8(0x0F);
        while ((size_t)(end - p) >= 16) {
            uint8x16_t v = vld1q_u8((const uint8_t *)p);
            uint8x16_t is_ws = vceqq_u8(v, vqtbl1q_u8(ws_tbl, vandq_u8(v, lo_mask)));
            uint64_t bits = cjq_neon_movemask4(vmvnq_u8(is_ws));
            if (bits != 0) {
                return p + ((unsigned)__builtin_ctzll(bits) >> 2);
            }
            p += 16;
        }
    }
    return cjq_skip_ws_scalar(p, end);
}

static const char *cjq_scan_str_neon(const char *p, const char *end) {
    if ((size_t)(end - p) >= 16) {
        const uint8x16_t v_quote = vdupq_n_u8('"');
        const uint8x16_t v_bslash = vdupq_n_u8('\\');
        const uint8x16_t v_ctrl = vdupq_n_u8(0x20);
        // Fast 16-byte probe first for short JSON keys/strings (< 16 bytes)
        {
            uint8x16_t v = vld1q_u8((const uint8_t *)p);
            uint8x16_t m = vorrq_u8(vorrq_u8(vceqq_u8(v, v_quote), vceqq_u8(v, v_bslash)),
                                    vcltq_u8(v, v_ctrl));
            uint64_t bits = cjq_neon_movemask4(m);
            if (CJQ_LIKELY(bits != 0)) {
                return p + ((unsigned)__builtin_ctzll(bits) >> 2);
            }
            p += 16;
        }
        while ((size_t)(end - p) >= 32) {
            uint8x16_t v0 = vld1q_u8((const uint8_t *)p);
            uint8x16_t v1 = vld1q_u8((const uint8_t *)(p + 16));
            uint8x16_t m0 = vorrq_u8(vorrq_u8(vceqq_u8(v0, v_quote), vceqq_u8(v0, v_bslash)),
                                     vcltq_u8(v0, v_ctrl));
            uint8x16_t m1 = vorrq_u8(vorrq_u8(vceqq_u8(v1, v_quote), vceqq_u8(v1, v_bslash)),
                                     vcltq_u8(v1, v_ctrl));
            uint64_t b0 = cjq_neon_movemask4(m0);
            if (b0 != 0) {
                return p + ((unsigned)__builtin_ctzll(b0) >> 2);
            }
            uint64_t b1 = cjq_neon_movemask4(m1);
            if (b1 != 0) {
                return p + 16 + ((unsigned)__builtin_ctzll(b1) >> 2);
            }
            p += 32;
        }
        while ((size_t)(end - p) >= 16) {
            uint8x16_t v = vld1q_u8((const uint8_t *)p);
            uint8x16_t m = vorrq_u8(vorrq_u8(vceqq_u8(v, v_quote), vceqq_u8(v, v_bslash)),
                                    vcltq_u8(v, v_ctrl));
            uint64_t bits = cjq_neon_movemask4(m);
            if (bits != 0) {
                return p + ((unsigned)__builtin_ctzll(bits) >> 2);
            }
            p += 16;
        }
    }
    return cjq_scan_str_scalar(p, end);
}

static const char *cjq_scan_str_esc_neon(const char *p, const char *end) {
    if ((size_t)(end - p) >= 16) {
        const uint8x16_t v_quote = vdupq_n_u8('"');
        const uint8x16_t v_bslash = vdupq_n_u8('\\');
        const uint8x16_t v_ctrl = vdupq_n_u8(0x20);
        const uint8x16_t v_del = vdupq_n_u8(0x7F);
        // Fast 16-byte probe first for short JSON keys/strings (< 16 bytes)
        {
            uint8x16_t v = vld1q_u8((const uint8_t *)p);
            uint8x16_t m = vorrq_u8(vorrq_u8(vceqq_u8(v, v_quote), vceqq_u8(v, v_bslash)),
                                    vorrq_u8(vcltq_u8(v, v_ctrl), vceqq_u8(v, v_del)));
            uint64_t bits = cjq_neon_movemask4(m);
            if (CJQ_LIKELY(bits != 0)) {
                return p + ((unsigned)__builtin_ctzll(bits) >> 2);
            }
            p += 16;
        }
        while ((size_t)(end - p) >= 32) {
            uint8x16_t v0 = vld1q_u8((const uint8_t *)p);
            uint8x16_t v1 = vld1q_u8((const uint8_t *)(p + 16));
            uint8x16_t m0 = vorrq_u8(vorrq_u8(vceqq_u8(v0, v_quote), vceqq_u8(v0, v_bslash)),
                                     vorrq_u8(vcltq_u8(v0, v_ctrl), vceqq_u8(v0, v_del)));
            uint8x16_t m1 = vorrq_u8(vorrq_u8(vceqq_u8(v1, v_quote), vceqq_u8(v1, v_bslash)),
                                     vorrq_u8(vcltq_u8(v1, v_ctrl), vceqq_u8(v1, v_del)));
            uint64_t b0 = cjq_neon_movemask4(m0);
            if (b0 != 0) {
                return p + ((unsigned)__builtin_ctzll(b0) >> 2);
            }
            uint64_t b1 = cjq_neon_movemask4(m1);
            if (b1 != 0) {
                return p + 16 + ((unsigned)__builtin_ctzll(b1) >> 2);
            }
            p += 32;
        }
        while ((size_t)(end - p) >= 16) {
            uint8x16_t v = vld1q_u8((const uint8_t *)p);
            uint8x16_t m = vorrq_u8(vorrq_u8(vceqq_u8(v, v_quote), vceqq_u8(v, v_bslash)),
                                    vorrq_u8(vcltq_u8(v, v_ctrl), vceqq_u8(v, v_del)));
            uint64_t bits = cjq_neon_movemask4(m);
            if (bits != 0) {
                return p + ((unsigned)__builtin_ctzll(bits) >> 2);
            }
            p += 16;
        }
    }
    return cjq_scan_str_esc_scalar(p, end);
}

static const char *cjq_scan_struct_neon(const char *p, const char *end) {
    if ((size_t)(end - p) >= 16) {
        const uint8x16_t v_quote = vdupq_n_u8('"');
        const uint8x16_t v_bit20 = vdupq_n_u8(0x20);
        const uint8x16_t v_open = vdupq_n_u8(0x7B);
        const uint8x16_t v_close = vdupq_n_u8(0x7D);
        // Fast 16-byte probe first for compact nested objects
        {
            uint8x16_t v = vld1q_u8((const uint8_t *)p);
            uint8x16_t o = vorrq_u8(v, v_bit20);
            uint8x16_t m = vorrq_u8(vceqq_u8(v, v_quote),
                                    vorrq_u8(vceqq_u8(o, v_open), vceqq_u8(o, v_close)));
            uint64_t bits = cjq_neon_movemask4(m);
            if (CJQ_LIKELY(bits != 0)) {
                return p + ((unsigned)__builtin_ctzll(bits) >> 2);
            }
            p += 16;
        }
        while ((size_t)(end - p) >= 32) {
            uint8x16_t v0 = vld1q_u8((const uint8_t *)p);
            uint8x16_t v1 = vld1q_u8((const uint8_t *)(p + 16));
            uint8x16_t o0 = vorrq_u8(v0, v_bit20);
            uint8x16_t o1 = vorrq_u8(v1, v_bit20);
            uint8x16_t m0 = vorrq_u8(vceqq_u8(v0, v_quote),
                                     vorrq_u8(vceqq_u8(o0, v_open), vceqq_u8(o0, v_close)));
            uint8x16_t m1 = vorrq_u8(vceqq_u8(v1, v_quote),
                                     vorrq_u8(vceqq_u8(o1, v_open), vceqq_u8(o1, v_close)));
            uint64_t b0 = cjq_neon_movemask4(m0);
            if (b0 != 0) {
                return p + ((unsigned)__builtin_ctzll(b0) >> 2);
            }
            uint64_t b1 = cjq_neon_movemask4(m1);
            if (b1 != 0) {
                return p + 16 + ((unsigned)__builtin_ctzll(b1) >> 2);
            }
            p += 32;
        }
        while ((size_t)(end - p) >= 16) {
            uint8x16_t v = vld1q_u8((const uint8_t *)p);
            uint8x16_t o = vorrq_u8(v, v_bit20);
            uint8x16_t m = vorrq_u8(vceqq_u8(v, v_quote),
                                    vorrq_u8(vceqq_u8(o, v_open), vceqq_u8(o, v_close)));
            uint64_t bits = cjq_neon_movemask4(m);
            if (bits != 0) {
                return p + ((unsigned)__builtin_ctzll(bits) >> 2);
            }
            p += 16;
        }
    }
    return cjq_scan_struct_scalar(p, end);
}

static const char *cjq_memchr_neon(const char *buf, uint8_t needle, size_t len) {
    const char *p = buf;
    const char *end = buf + len;
    if (len >= 16) {
        const uint8x16_t vn = vdupq_n_u8(needle);
        while ((size_t)(end - p) >= 32) {
            uint8x16_t m0 = vceqq_u8(vld1q_u8((const uint8_t *)p), vn);
            uint8x16_t m1 = vceqq_u8(vld1q_u8((const uint8_t *)(p + 16)), vn);
            uint64_t b0 = cjq_neon_movemask4(m0);
            if (b0 != 0) {
                return p + ((unsigned)__builtin_ctzll(b0) >> 2);
            }
            uint64_t b1 = cjq_neon_movemask4(m1);
            if (b1 != 0) {
                return p + 16 + ((unsigned)__builtin_ctzll(b1) >> 2);
            }
            p += 32;
        }
        while ((size_t)(end - p) >= 16) {
            uint8x16_t m = vceqq_u8(vld1q_u8((const uint8_t *)p), vn);
            uint64_t bits = cjq_neon_movemask4(m);
            if (bits != 0) {
                return p + ((unsigned)__builtin_ctzll(bits) >> 2);
            }
            p += 16;
        }
    }
    return cjq_memchr_scalar(p, needle, (size_t)(end - p));
}

static const char *cjq_memrchr_neon(const char *buf, uint8_t needle, size_t len) {
    size_t rem = len;
    if (rem >= 16) {
        const uint8x16_t vn = vdupq_n_u8(needle);
        while (rem >= 16) {
            rem -= 16;
            uint8x16_t m = vceqq_u8(vld1q_u8((const uint8_t *)(buf + rem)), vn);
            uint64_t bits = cjq_neon_movemask4(m);
            if (bits != 0) {
                return buf + rem + (15u - ((unsigned)__builtin_clzll(bits) >> 2));
            }
        }
    }
    return cjq_memrchr_scalar(buf, needle, rem);
}

static const char *cjq_find_exact_neon(const char *hay, size_t hlen, const char *needle,
                                       size_t nlen) {
    size_t limit = hlen - nlen + 1;
    size_t i = 0;
    if (limit >= 16) {
        const uint8x16_t v_first = vdupq_n_u8((uint8_t)needle[0]);
        const uint8x16_t v_last = vdupq_n_u8((uint8_t)needle[nlen - 1]);
        while (i + 16 <= limit) {
            uint8x16_t a = vld1q_u8((const uint8_t *)(hay + i));
            uint8x16_t b = vld1q_u8((const uint8_t *)(hay + i + nlen - 1));
            uint64_t bits = cjq_neon_movemask4(vandq_u8(vceqq_u8(a, v_first), vceqq_u8(b, v_last)));
            while (bits != 0) {
                unsigned idx = (unsigned)__builtin_ctzll(bits) >> 2;
                if (nlen <= 2 || memcmp(hay + i + idx + 1, needle + 1, nlen - 2) == 0) {
                    return hay + i + idx;
                }
                bits &= ~(0xFULL << (idx * 4u));
            }
            i += 16;
        }
    }
    return cjq_find_exact_tail(hay, hlen, needle, nlen, i);
}

#endif // !CJQ_HAVE_COMPILE_SVE2

#if defined(CJQ_HAVE_COMPILE_SVE2) || defined(CJQ_HAVE_RUNTIME_SVE2)
#if !defined(CJQ_TARGET_SVE2)
#define CJQ_TARGET_SVE2
#endif

CJQ_TARGET_SVE2 static const char *cjq_skip_ws_sve2(const char *p, const char *end) {
    if (p >= end || !cjq_is_ws_u8((uint8_t)*p)) {
        return p;
    }
    p++;
    size_t n = (size_t)(end - p);
    size_t i = 0;
    uint64_t vl = svcntb();
    while (i < n) {
        svbool_t pg = svwhilelt_b8_u64((uint64_t)i, (uint64_t)n);
        svuint8_t v = svld1_u8(pg, (const uint8_t *)(p + i));
        svbool_t ws =
            svorr_b_z(pg, svorr_b_z(pg, svcmpeq_n_u8(pg, v, ' '), svcmpeq_n_u8(pg, v, '\t')),
                      svorr_b_z(pg, svcmpeq_n_u8(pg, v, '\n'), svcmpeq_n_u8(pg, v, '\r')));
        svbool_t non_ws = svbic_b_z(pg, pg, ws);
        if (svptest_any(pg, non_ws)) {
            return p + i + svcntp_b8(pg, svbrkb_z(pg, non_ws));
        }
        i += vl;
    }
    return end;
}

CJQ_TARGET_SVE2 static const char *cjq_scan_str_sve2(const char *p, const char *end) {
    size_t n = (size_t)(end - p);
    size_t i = 0;
    uint64_t vl = svcntb();
    while (i < n) {
        svbool_t pg = svwhilelt_b8_u64((uint64_t)i, (uint64_t)n);
        svuint8_t v = svld1_u8(pg, (const uint8_t *)(p + i));
        svbool_t m =
            svorr_b_z(pg, svorr_b_z(pg, svcmpeq_n_u8(pg, v, '"'), svcmpeq_n_u8(pg, v, '\\')),
                      svcmplt_n_u8(pg, v, 0x20));
        if (svptest_any(pg, m)) {
            return p + i + svcntp_b8(pg, svbrkb_z(pg, m));
        }
        i += vl;
    }
    return end;
}

CJQ_TARGET_SVE2 static const char *cjq_scan_str_esc_sve2(const char *p, const char *end) {
    size_t n = (size_t)(end - p);
    size_t i = 0;
    uint64_t vl = svcntb();
    while (i < n) {
        svbool_t pg = svwhilelt_b8_u64((uint64_t)i, (uint64_t)n);
        svuint8_t v = svld1_u8(pg, (const uint8_t *)(p + i));
        svbool_t m = svorr_b_z(
            pg, svorr_b_z(pg, svcmpeq_n_u8(pg, v, '"'), svcmpeq_n_u8(pg, v, '\\')),
            svorr_b_z(pg, svcmplt_n_u8(pg, v, 0x20), svcmpeq_n_u8(pg, v, 0x7F)));
        if (svptest_any(pg, m)) {
            return p + i + svcntp_b8(pg, svbrkb_z(pg, m));
        }
        i += vl;
    }
    return end;
}

CJQ_TARGET_SVE2 static const char *cjq_scan_struct_sve2(const char *p, const char *end) {
    size_t n = (size_t)(end - p);
    size_t i = 0;
    uint64_t vl = svcntb();
    while (i < n) {
        svbool_t pg = svwhilelt_b8_u64((uint64_t)i, (uint64_t)n);
        svuint8_t v = svld1_u8(pg, (const uint8_t *)(p + i));
        svuint8_t o = svorr_n_u8_x(pg, v, 0x20);
        svbool_t m = svorr_b_z(pg, svcmpeq_n_u8(pg, v, '"'),
                               svorr_b_z(pg, svcmpeq_n_u8(pg, o, 0x7B), svcmpeq_n_u8(pg, o, 0x7D)));
        if (svptest_any(pg, m)) {
            return p + i + svcntp_b8(pg, svbrkb_z(pg, m));
        }
        i += vl;
    }
    return end;
}

CJQ_TARGET_SVE2 static const char *cjq_memchr_sve2(const char *buf, uint8_t needle, size_t len) {
    size_t i = 0;
    uint64_t vl = svcntb();
    while (i < len) {
        svbool_t pg = svwhilelt_b8_u64((uint64_t)i, (uint64_t)len);
        svuint8_t v = svld1_u8(pg, (const uint8_t *)(buf + i));
        svbool_t m = svcmpeq_n_u8(pg, v, needle);
        if (svptest_any(pg, m)) {
            return buf + i + svcntp_b8(pg, svbrkb_z(pg, m));
        }
        i += vl;
    }
    return nullptr;
}

CJQ_TARGET_SVE2 static const char *cjq_memrchr_sve2(const char *buf, uint8_t needle, size_t len) {
    size_t rem = len;
    uint64_t vl = svcntb();
    svbool_t pt = svptrue_b8();
    while (rem >= vl) {
        rem -= vl;
        svuint8_t v = svld1_u8(pt, (const uint8_t *)(buf + rem));
        svbool_t m = svcmpeq_n_u8(pt, v, needle);
        if (svptest_any(pt, m)) {
            svbool_t rev_m = svrev_b8(m);
            uint64_t from_end = svcntp_b8(pt, svbrkb_z(pt, rev_m));
            return buf + rem + (vl - 1u - from_end);
        }
    }
    return cjq_memrchr_scalar(buf, needle, rem);
}

CJQ_TARGET_SVE2 static const char *cjq_find_exact_sve2(const char *hay, size_t hlen,
                                                       const char *needle, size_t nlen) {
    size_t limit = hlen - nlen + 1;
    uint8_t first = (uint8_t)needle[0];
    uint8_t last = (uint8_t)needle[nlen - 1];
    size_t i = 0;
    uint64_t vl = svcntb();
    while (i < limit) {
        svbool_t pg = svwhilelt_b8_u64((uint64_t)i, (uint64_t)limit);
        svuint8_t a = svld1_u8(pg, (const uint8_t *)(hay + i));
        svuint8_t b = svld1_u8(pg, (const uint8_t *)(hay + i + nlen - 1));
        svbool_t m = svand_b_z(pg, svcmpeq_n_u8(pg, a, first), svcmpeq_n_u8(pg, b, last));
        if (svptest_any(pg, m)) {
            size_t chunk = (limit - i < vl) ? (limit - i) : (size_t)vl;
            size_t off = svcntp_b8(pg, svbrkb_z(pg, m));
            for (size_t k = off; k < chunk; ++k) {
                if ((uint8_t)hay[i + k] == first && (uint8_t)hay[i + k + nlen - 1] == last &&
                    (nlen <= 2 || memcmp(hay + i + k + 1, needle + 1, nlen - 2) == 0)) {
                    return hay + i + k;
                }
            }
        }
        i += vl;
    }
    return nullptr;
}
#endif

#if defined(CJQ_HAVE_RUNTIME_SVE2)
static _Atomic int cjq_arm_sve2_state = 0; // 0=uninit, 1=NEON, 2=SVE2

static inline bool cjq_has_sve2(void) {
    int st = atomic_load_explicit(&cjq_arm_sve2_state, memory_order_relaxed);
    if (CJQ_UNLIKELY(st == 0)) {
        unsigned long hw2 = getauxval(AT_HWCAP2);
        st = (hw2 & HWCAP2_SVE2) ? 2 : 1;
        atomic_store_explicit(&cjq_arm_sve2_state, st, memory_order_relaxed);
    }
    return st == 2;
}
#endif

static const char *cjq_simd_scan_struct(const char *p, const char *end) {
#if defined(CJQ_HAVE_COMPILE_SVE2)
    return cjq_scan_struct_sve2(p, end);
#elif defined(CJQ_HAVE_RUNTIME_SVE2)
    if (cjq_has_sve2()) {
        return cjq_scan_struct_sve2(p, end);
    }
    return cjq_scan_struct_neon(p, end);
#else
    return cjq_scan_struct_neon(p, end);
#endif
}

const char *cjq_simd_skip_ws(const char *p, const char *end) {
#if defined(CJQ_HAVE_COMPILE_SVE2)
    return cjq_skip_ws_sve2(p, end);
#elif defined(CJQ_HAVE_RUNTIME_SVE2)
    if (cjq_has_sve2()) {
        return cjq_skip_ws_sve2(p, end);
    }
    return cjq_skip_ws_neon(p, end);
#else
    return cjq_skip_ws_neon(p, end);
#endif
}

const char *cjq_simd_scan_str(const char *p, const char *end) {
#if defined(CJQ_HAVE_COMPILE_SVE2)
    return cjq_scan_str_sve2(p, end);
#elif defined(CJQ_HAVE_RUNTIME_SVE2)
    if (cjq_has_sve2()) {
        return cjq_scan_str_sve2(p, end);
    }
    return cjq_scan_str_neon(p, end);
#else
    return cjq_scan_str_neon(p, end);
#endif
}

const char *cjq_simd_scan_str_esc(const char *p, const char *end) {
#if defined(CJQ_HAVE_COMPILE_SVE2)
    return cjq_scan_str_esc_sve2(p, end);
#elif defined(CJQ_HAVE_RUNTIME_SVE2)
    if (cjq_has_sve2()) {
        return cjq_scan_str_esc_sve2(p, end);
    }
    return cjq_scan_str_esc_neon(p, end);
#else
    return cjq_scan_str_esc_neon(p, end);
#endif
}

const char *cjq_simd_memchr(const char *buf, uint8_t needle, size_t len) {
    if (len == 0) {
        return nullptr;
    }
#if defined(CJQ_HAVE_COMPILE_SVE2)
    return cjq_memchr_sve2(buf, needle, len);
#elif defined(CJQ_HAVE_RUNTIME_SVE2)
    if (cjq_has_sve2()) {
        return cjq_memchr_sve2(buf, needle, len);
    }
    return cjq_memchr_neon(buf, needle, len);
#else
    return cjq_memchr_neon(buf, needle, len);
#endif
}

const char *cjq_simd_memrchr(const char *buf, uint8_t needle, size_t len) {
    if (len == 0) {
        return nullptr;
    }
#if defined(CJQ_HAVE_COMPILE_SVE2)
    return cjq_memrchr_sve2(buf, needle, len);
#elif defined(CJQ_HAVE_RUNTIME_SVE2)
    if (cjq_has_sve2()) {
        return cjq_memrchr_sve2(buf, needle, len);
    }
    return cjq_memrchr_neon(buf, needle, len);
#else
    return cjq_memrchr_neon(buf, needle, len);
#endif
}

const char *cjq_simd_find_exact(const char *hay, size_t hlen, const char *needle, size_t nlen) {
    if (nlen == 0) {
        return hay;
    }
    if (nlen > hlen) {
        return nullptr;
    }
    if (nlen == 1) {
        return cjq_simd_memchr(hay, (uint8_t)needle[0], hlen);
    }
#if defined(CJQ_HAVE_COMPILE_SVE2)
    return cjq_find_exact_sve2(hay, hlen, needle, nlen);
#elif defined(CJQ_HAVE_RUNTIME_SVE2)
    if (cjq_has_sve2()) {
        return cjq_find_exact_sve2(hay, hlen, needle, nlen);
    }
    return cjq_find_exact_neon(hay, hlen, needle, nlen);
#else
    return cjq_find_exact_neon(hay, hlen, needle, nlen);
#endif
}

#elif defined(__x86_64__) || defined(_M_X64)

#if defined(__AVX512F__) && defined(__AVX512BW__)
#define CJQ_X86_STATIC_AVX512 1
#define CJQ_TARGET_AVX512
#elif defined(__AVX2__)
#define CJQ_X86_STATIC_AVX2 1
#define CJQ_TARGET_AVX2
#else
#define CJQ_X86_DISPATCH 1
#define CJQ_TARGET_AVX2 __attribute__((target("avx2,popcnt"), noinline))
#define CJQ_TARGET_AVX512 __attribute__((target("avx512f,avx512bw,popcnt"), noinline))

enum : uint32_t {
    CJQ_X86_INIT = 1u << 0,
    CJQ_X86_AVX2 = 1u << 1,
    CJQ_X86_AVX512BW = 1u << 2,
};

static _Atomic uint32_t g_cjq_x86_caps = 0;

static inline void cjq_cpuid(uint32_t leaf, uint32_t subleaf, uint32_t *eax, uint32_t *ebx,
                             uint32_t *ecx, uint32_t *edx) {
    __asm__ volatile("cpuid"
                     : "=a"(*eax), "=b"(*ebx), "=c"(*ecx), "=d"(*edx)
                     : "a"(leaf), "c"(subleaf));
}

static inline uint64_t cjq_xgetbv0(void) {
    uint32_t eax = 0;
    uint32_t edx = 0;
    __asm__ volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0u));
    return ((uint64_t)edx << 32) | eax;
}

static uint32_t cjq_x86_detect_caps(void) {
    uint32_t c = atomic_load_explicit(&g_cjq_x86_caps, memory_order_relaxed);
    if (CJQ_LIKELY(c != 0u)) {
        return c;
    }
    uint32_t caps = CJQ_X86_INIT;
    uint32_t eax = 0, ebx = 0, ecx = 0, edx = 0;
    cjq_cpuid(0u, 0u, &eax, &ebx, &ecx, &edx);
    if (eax >= 7u) {
        cjq_cpuid(1u, 0u, &eax, &ebx, &ecx, &edx);
        bool popcnt = (ecx & (1u << 23)) != 0u;
        bool osxsave = (ecx & (1u << 27)) != 0u;
        bool avx = (ecx & (1u << 28)) != 0u;
        if (popcnt && osxsave && avx) {
            uint64_t xcr0 = cjq_xgetbv0();
            bool ymm_ok = (xcr0 & 0x6ULL) == 0x6ULL;
            bool zmm_ok = (xcr0 & 0xE6ULL) == 0xE6ULL;
            cjq_cpuid(7u, 0u, &eax, &ebx, &ecx, &edx);
            if (ymm_ok && (ebx & (1u << 5)) != 0u) {
                caps |= CJQ_X86_AVX2;
            }
            if (zmm_ok && (ebx & (1u << 16)) != 0u && (ebx & (1u << 30)) != 0u) {
                caps |= CJQ_X86_AVX512BW;
            }
        }
    }
    atomic_store_explicit(&g_cjq_x86_caps, caps, memory_order_relaxed);
    return caps;
}
#endif

// --- SSE2 baseline ---
#if defined(CJQ_X86_DISPATCH)

static const char *cjq_skip_ws_sse2(const char *p, const char *end) {
    if (p >= end || !cjq_is_ws_u8((uint8_t)*p)) {
        return p;
    }
    p++;
    if (p >= end || !cjq_is_ws_u8((uint8_t)*p)) {
        return p;
    }
    p++;
    if ((size_t)(end - p) >= 16u) {
        const __m128i v_sp = _mm_set1_epi8(' ');
        const __m128i v_tb = _mm_set1_epi8('\t');
        const __m128i v_nl = _mm_set1_epi8('\n');
        const __m128i v_cr = _mm_set1_epi8('\r');
        while ((size_t)(end - p) >= 16u) {
            __m128i v = _mm_loadu_si128((const __m128i *)(const void *)p);
            __m128i ws = _mm_or_si128(_mm_or_si128(_mm_cmpeq_epi8(v, v_sp), _mm_cmpeq_epi8(v, v_tb)),
                                      _mm_or_si128(_mm_cmpeq_epi8(v, v_nl), _mm_cmpeq_epi8(v, v_cr)));
            uint32_t non_ws = (uint32_t)(~_mm_movemask_epi8(ws)) & 0xFFFFu;
            if (non_ws != 0u) {
                return p + __builtin_ctz(non_ws);
            }
            p += 16u;
        }
    }
    return cjq_skip_ws_scalar(p, end);
}

static const char *cjq_scan_str_sse2(const char *p, const char *end) {
    if ((size_t)(end - p) >= 16u) {
        const __m128i v_quote = _mm_set1_epi8('"');
        const __m128i v_bslash = _mm_set1_epi8('\\');
        const __m128i v_1f = _mm_set1_epi8(0x1F);
        while ((size_t)(end - p) >= 16u) {
            __m128i v = _mm_loadu_si128((const __m128i *)(const void *)p);
            __m128i lt20 = _mm_cmpeq_epi8(_mm_max_epu8(v, v_1f), v_1f);
            __m128i m = _mm_or_si128(_mm_or_si128(_mm_cmpeq_epi8(v, v_quote),
                                                  _mm_cmpeq_epi8(v, v_bslash)),
                                     lt20);
            uint32_t mask = (uint32_t)_mm_movemask_epi8(m);
            if (mask != 0u) {
                return p + __builtin_ctz(mask);
            }
            p += 16u;
        }
    }
    return cjq_scan_str_scalar(p, end);
}

static const char *cjq_scan_str_esc_sse2(const char *p, const char *end) {
    if ((size_t)(end - p) >= 16u) {
        const __m128i v_quote = _mm_set1_epi8('"');
        const __m128i v_bslash = _mm_set1_epi8('\\');
        const __m128i v_1f = _mm_set1_epi8(0x1F);
        const __m128i v_del = _mm_set1_epi8(0x7F);
        while ((size_t)(end - p) >= 16u) {
            __m128i v = _mm_loadu_si128((const __m128i *)(const void *)p);
            __m128i lt20 = _mm_cmpeq_epi8(_mm_max_epu8(v, v_1f), v_1f);
            __m128i m = _mm_or_si128(
                _mm_or_si128(_mm_cmpeq_epi8(v, v_quote), _mm_cmpeq_epi8(v, v_bslash)),
                _mm_or_si128(lt20, _mm_cmpeq_epi8(v, v_del)));
            uint32_t mask = (uint32_t)_mm_movemask_epi8(m);
            if (mask != 0u) {
                return p + __builtin_ctz(mask);
            }
            p += 16u;
        }
    }
    return cjq_scan_str_esc_scalar(p, end);
}

static const char *cjq_scan_struct_sse2(const char *p, const char *end) {
    if ((size_t)(end - p) >= 16u) {
        const __m128i v_quote = _mm_set1_epi8('"');
        const __m128i v_bit20 = _mm_set1_epi8(0x20);
        const __m128i v_open = _mm_set1_epi8(0x7B);
        const __m128i v_close = _mm_set1_epi8(0x7D);
        while ((size_t)(end - p) >= 16u) {
            __m128i v = _mm_loadu_si128((const __m128i *)(const void *)p);
            __m128i o = _mm_or_si128(v, v_bit20);
            __m128i m = _mm_or_si128(_mm_cmpeq_epi8(v, v_quote),
                                     _mm_or_si128(_mm_cmpeq_epi8(o, v_open),
                                                  _mm_cmpeq_epi8(o, v_close)));
            uint32_t mask = (uint32_t)_mm_movemask_epi8(m);
            if (mask != 0u) {
                return p + __builtin_ctz(mask);
            }
            p += 16u;
        }
    }
    return cjq_scan_struct_scalar(p, end);
}

static const char *cjq_memchr_sse2(const char *buf, uint8_t needle, size_t len) {
    const char *p = buf;
    const char *end = buf + len;
    if (len >= 16u) {
        const __m128i vn = _mm_set1_epi8((char)needle);
        while ((size_t)(end - p) >= 16u) {
            uint32_t mask = (uint32_t)_mm_movemask_epi8(
                _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)(const void *)p), vn));
            if (mask != 0u) {
                return p + __builtin_ctz(mask);
            }
            p += 16u;
        }
    }
    return cjq_memchr_scalar(p, needle, (size_t)(end - p));
}

static const char *cjq_memrchr_sse2(const char *buf, uint8_t needle, size_t len) {
    size_t rem = len;
    if (rem >= 16u) {
        const __m128i vn = _mm_set1_epi8((char)needle);
        while (rem >= 16u) {
            rem -= 16u;
            uint32_t mask = (uint32_t)_mm_movemask_epi8(
                _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)(const void *)(buf + rem)), vn));
            if (mask != 0u) {
                return buf + rem + (31u - (unsigned)__builtin_clz(mask));
            }
        }
    }
    return cjq_memrchr_scalar(buf, needle, rem);
}

static const char *cjq_find_exact_sse2(const char *hay, size_t hlen, const char *needle,
                                       size_t nlen) {
    size_t limit = hlen - nlen + 1u;
    size_t i = 0;
    if (limit >= 16u) {
        const __m128i v_first = _mm_set1_epi8(needle[0]);
        const __m128i v_last = _mm_set1_epi8(needle[nlen - 1u]);
        while (i + 16u <= limit) {
            __m128i a = _mm_loadu_si128((const __m128i *)(const void *)(hay + i));
            __m128i b = _mm_loadu_si128((const __m128i *)(const void *)(hay + i + nlen - 1u));
            uint32_t mask = (uint32_t)_mm_movemask_epi8(
                _mm_and_si128(_mm_cmpeq_epi8(a, v_first), _mm_cmpeq_epi8(b, v_last)));
            while (mask != 0u) {
                unsigned idx = (unsigned)__builtin_ctz(mask);
                if (nlen <= 2u || memcmp(hay + i + idx + 1u, needle + 1u, nlen - 2u) == 0) {
                    return hay + i + idx;
                }
                mask &= mask - 1u;
            }
            i += 16u;
        }
    }
    return cjq_find_exact_tail(hay, hlen, needle, nlen, i);
}

#endif // CJQ_X86_DISPATCH

// --- AVX2 ---
#if defined(CJQ_X86_DISPATCH) || defined(CJQ_X86_STATIC_AVX2)

CJQ_TARGET_AVX2 static const char *cjq_skip_ws_avx2(const char *p, const char *end) {
    if (p >= end || !cjq_is_ws_u8((uint8_t)*p)) {
        return p;
    }
    p++;
    if (p >= end || !cjq_is_ws_u8((uint8_t)*p)) {
        return p;
    }
    p++;
    if ((size_t)(end - p) >= 32u) {
        const __m256i ws_tbl = _mm256_setr_epi8(
            ' ', 0, 0, 0, 0, 0, 0, 0, 0, '\t', '\n', 0, 0, '\r', 0, 0,
            ' ', 0, 0, 0, 0, 0, 0, 0, 0, '\t', '\n', 0, 0, '\r', 0, 0);
        const __m256i lo_mask = _mm256_set1_epi8(0x0F);
        while ((size_t)(end - p) >= 32u) {
            __m256i v = _mm256_loadu_si256((const __m256i *)(const void *)p);
            __m256i is_ws =
                _mm256_cmpeq_epi8(v, _mm256_shuffle_epi8(ws_tbl, _mm256_and_si256(v, lo_mask)));
            uint32_t non_ws = ~(uint32_t)_mm256_movemask_epi8(is_ws);
            if (non_ws != 0u) {
                return p + __builtin_ctz(non_ws);
            }
            p += 32u;
        }
    }
    if ((size_t)(end - p) >= 16u) {
        const __m128i v_sp = _mm_set1_epi8(' ');
        const __m128i v_tb = _mm_set1_epi8('\t');
        const __m128i v_nl = _mm_set1_epi8('\n');
        const __m128i v_cr = _mm_set1_epi8('\r');
        __m128i v = _mm_loadu_si128((const __m128i *)(const void *)p);
        __m128i ws = _mm_or_si128(_mm_or_si128(_mm_cmpeq_epi8(v, v_sp), _mm_cmpeq_epi8(v, v_tb)),
                                  _mm_or_si128(_mm_cmpeq_epi8(v, v_nl), _mm_cmpeq_epi8(v, v_cr)));
        uint32_t non_ws = (uint32_t)(~_mm_movemask_epi8(ws)) & 0xFFFFu;
        if (non_ws != 0u) {
            return p + __builtin_ctz(non_ws);
        }
        p += 16u;
    }
    return cjq_skip_ws_scalar(p, end);
}

CJQ_TARGET_AVX2 static const char *cjq_scan_str_avx2(const char *p, const char *end) {
    if ((size_t)(end - p) >= 32u) {
        const __m256i v_quote = _mm256_set1_epi8('"');
        const __m256i v_bslash = _mm256_set1_epi8('\\');
        const __m256i v_1f = _mm256_set1_epi8(0x1F);
        while ((size_t)(end - p) >= 32u) {
            __m256i v = _mm256_loadu_si256((const __m256i *)(const void *)p);
            __m256i lt20 = _mm256_cmpeq_epi8(_mm256_max_epu8(v, v_1f), v_1f);
            __m256i m = _mm256_or_si256(
                _mm256_or_si256(_mm256_cmpeq_epi8(v, v_quote), _mm256_cmpeq_epi8(v, v_bslash)),
                lt20);
            uint32_t mask = (uint32_t)_mm256_movemask_epi8(m);
            if (mask != 0u) {
                return p + __builtin_ctz(mask);
            }
            p += 32u;
        }
    }
    if ((size_t)(end - p) >= 16u) {
        const __m128i v_quote = _mm_set1_epi8('"');
        const __m128i v_bslash = _mm_set1_epi8('\\');
        const __m128i v_1f = _mm_set1_epi8(0x1F);
        __m128i v = _mm_loadu_si128((const __m128i *)(const void *)p);
        __m128i lt20 = _mm_cmpeq_epi8(_mm_max_epu8(v, v_1f), v_1f);
        __m128i m = _mm_or_si128(
            _mm_or_si128(_mm_cmpeq_epi8(v, v_quote), _mm_cmpeq_epi8(v, v_bslash)), lt20);
        uint32_t mask = (uint32_t)_mm_movemask_epi8(m);
        if (mask != 0u) {
            return p + __builtin_ctz(mask);
        }
        p += 16u;
    }
    return cjq_scan_str_scalar(p, end);
}

CJQ_TARGET_AVX2 static const char *cjq_scan_str_esc_avx2(const char *p, const char *end) {
    if ((size_t)(end - p) >= 32u) {
        const __m256i v_quote = _mm256_set1_epi8('"');
        const __m256i v_bslash = _mm256_set1_epi8('\\');
        const __m256i v_1f = _mm256_set1_epi8(0x1F);
        const __m256i v_del = _mm256_set1_epi8(0x7F);
        while ((size_t)(end - p) >= 32u) {
            __m256i v = _mm256_loadu_si256((const __m256i *)(const void *)p);
            __m256i lt20 = _mm256_cmpeq_epi8(_mm256_max_epu8(v, v_1f), v_1f);
            __m256i m = _mm256_or_si256(
                _mm256_or_si256(_mm256_cmpeq_epi8(v, v_quote), _mm256_cmpeq_epi8(v, v_bslash)),
                _mm256_or_si256(lt20, _mm256_cmpeq_epi8(v, v_del)));
            uint32_t mask = (uint32_t)_mm256_movemask_epi8(m);
            if (mask != 0u) {
                return p + __builtin_ctz(mask);
            }
            p += 32u;
        }
    }
    if ((size_t)(end - p) >= 16u) {
        const __m128i v_quote = _mm_set1_epi8('"');
        const __m128i v_bslash = _mm_set1_epi8('\\');
        const __m128i v_1f = _mm_set1_epi8(0x1F);
        const __m128i v_del = _mm_set1_epi8(0x7F);
        __m128i v = _mm_loadu_si128((const __m128i *)(const void *)p);
        __m128i lt20 = _mm_cmpeq_epi8(_mm_max_epu8(v, v_1f), v_1f);
        __m128i m = _mm_or_si128(
            _mm_or_si128(_mm_cmpeq_epi8(v, v_quote), _mm_cmpeq_epi8(v, v_bslash)),
            _mm_or_si128(lt20, _mm_cmpeq_epi8(v, v_del)));
        uint32_t mask = (uint32_t)_mm_movemask_epi8(m);
        if (mask != 0u) {
            return p + __builtin_ctz(mask);
        }
        p += 16u;
    }
    return cjq_scan_str_esc_scalar(p, end);
}

CJQ_TARGET_AVX2 static const char *cjq_scan_struct_avx2(const char *p, const char *end) {
    if ((size_t)(end - p) >= 32u) {
        const __m256i v_quote = _mm256_set1_epi8('"');
        const __m256i v_bit20 = _mm256_set1_epi8(0x20);
        const __m256i v_open = _mm256_set1_epi8(0x7B);
        const __m256i v_close = _mm256_set1_epi8(0x7D);
        while ((size_t)(end - p) >= 32u) {
            __m256i v = _mm256_loadu_si256((const __m256i *)(const void *)p);
            __m256i o = _mm256_or_si256(v, v_bit20);
            __m256i m = _mm256_or_si256(
                _mm256_cmpeq_epi8(v, v_quote),
                _mm256_or_si256(_mm256_cmpeq_epi8(o, v_open), _mm256_cmpeq_epi8(o, v_close)));
            uint32_t mask = (uint32_t)_mm256_movemask_epi8(m);
            if (mask != 0u) {
                return p + __builtin_ctz(mask);
            }
            p += 32u;
        }
    }
    if ((size_t)(end - p) >= 16u) {
        const __m128i v_quote = _mm_set1_epi8('"');
        const __m128i v_bit20 = _mm_set1_epi8(0x20);
        const __m128i v_open = _mm_set1_epi8(0x7B);
        const __m128i v_close = _mm_set1_epi8(0x7D);
        __m128i v = _mm_loadu_si128((const __m128i *)(const void *)p);
        __m128i o = _mm_or_si128(v, v_bit20);
        __m128i m = _mm_or_si128(
            _mm_cmpeq_epi8(v, v_quote),
            _mm_or_si128(_mm_cmpeq_epi8(o, v_open), _mm_cmpeq_epi8(o, v_close)));
        uint32_t mask = (uint32_t)_mm_movemask_epi8(m);
        if (mask != 0u) {
            return p + __builtin_ctz(mask);
        }
        p += 16u;
    }
    return cjq_scan_struct_scalar(p, end);
}

CJQ_TARGET_AVX2 static const char *cjq_memchr_avx2(const char *buf, uint8_t needle, size_t len) {
    const char *p = buf;
    const char *end = buf + len;
    if (len >= 32u) {
        const __m256i vn = _mm256_set1_epi8((char)needle);
        while ((size_t)(end - p) >= 32u) {
            uint32_t mask = (uint32_t)_mm256_movemask_epi8(
                _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(const void *)p), vn));
            if (mask != 0u) {
                return p + __builtin_ctz(mask);
            }
            p += 32u;
        }
    }
    if ((size_t)(end - p) >= 16u) {
        const __m128i vn = _mm_set1_epi8((char)needle);
        uint32_t mask = (uint32_t)_mm_movemask_epi8(
            _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)(const void *)p), vn));
        if (mask != 0u) {
            return p + __builtin_ctz(mask);
        }
        p += 16u;
    }
    return cjq_memchr_scalar(p, needle, (size_t)(end - p));
}

CJQ_TARGET_AVX2 static const char *cjq_memrchr_avx2(const char *buf, uint8_t needle, size_t len) {
    size_t rem = len;
    if (rem >= 32u) {
        const __m256i vn = _mm256_set1_epi8((char)needle);
        while (rem >= 32u) {
            rem -= 32u;
            uint32_t mask = (uint32_t)_mm256_movemask_epi8(
                _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(const void *)(buf + rem)),
                                  vn));
            if (mask != 0u) {
                return buf + rem + (31u - (unsigned)__builtin_clz(mask));
            }
        }
    }
    if (rem >= 16u) {
        rem -= 16u;
        const __m128i vn = _mm_set1_epi8((char)needle);
        uint32_t mask = (uint32_t)_mm_movemask_epi8(
            _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)(const void *)(buf + rem)), vn));
        if (mask != 0u) {
            return buf + rem + (31u - (unsigned)__builtin_clz(mask));
        }
    }
    return cjq_memrchr_scalar(buf, needle, rem);
}

CJQ_TARGET_AVX2 static const char *cjq_find_exact_avx2(const char *hay, size_t hlen,
                                                       const char *needle, size_t nlen) {
    size_t limit = hlen - nlen + 1u;
    size_t i = 0;
    if (limit >= 32u) {
        const __m256i v_first = _mm256_set1_epi8(needle[0]);
        const __m256i v_last = _mm256_set1_epi8(needle[nlen - 1u]);
        while (i + 32u <= limit) {
            __m256i a = _mm256_loadu_si256((const __m256i *)(const void *)(hay + i));
            __m256i b = _mm256_loadu_si256((const __m256i *)(const void *)(hay + i + nlen - 1u));
            uint32_t mask = (uint32_t)_mm256_movemask_epi8(
                _mm256_and_si256(_mm256_cmpeq_epi8(a, v_first), _mm256_cmpeq_epi8(b, v_last)));
            while (mask != 0u) {
                unsigned idx = (unsigned)__builtin_ctz(mask);
                if (nlen <= 2u || memcmp(hay + i + idx + 1u, needle + 1u, nlen - 2u) == 0) {
                    return hay + i + idx;
                }
                mask &= mask - 1u;
            }
            i += 32u;
        }
    }
    if (i + 16u <= limit) {
        const __m128i v_first = _mm_set1_epi8(needle[0]);
        const __m128i v_last = _mm_set1_epi8(needle[nlen - 1u]);
        __m128i a = _mm_loadu_si128((const __m128i *)(const void *)(hay + i));
        __m128i b = _mm_loadu_si128((const __m128i *)(const void *)(hay + i + nlen - 1u));
        uint32_t mask = (uint32_t)_mm_movemask_epi8(
            _mm_and_si128(_mm_cmpeq_epi8(a, v_first), _mm_cmpeq_epi8(b, v_last)));
        while (mask != 0u) {
            unsigned idx = (unsigned)__builtin_ctz(mask);
            if (nlen <= 2u || memcmp(hay + i + idx + 1u, needle + 1u, nlen - 2u) == 0) {
                return hay + i + idx;
            }
            mask &= mask - 1u;
        }
        i += 16u;
    }
    return cjq_find_exact_tail(hay, hlen, needle, nlen, i);
}

#endif // CJQ_X86_DISPATCH || CJQ_X86_STATIC_AVX2

// --- AVX-512BW ---
#if defined(CJQ_X86_DISPATCH) || defined(CJQ_X86_STATIC_AVX512)

CJQ_TARGET_AVX512 static const char *cjq_skip_ws_avx512(const char *p, const char *end) {
    if (p >= end || !cjq_is_ws_u8((uint8_t)*p)) {
        return p;
    }
    p++;
    if (p >= end || !cjq_is_ws_u8((uint8_t)*p)) {
        return p;
    }
    p++;
    if ((size_t)(end - p) >= 64u) {
        const __m512i v_sp = _mm512_set1_epi8(' ');
        const __m512i v_tb = _mm512_set1_epi8('\t');
        const __m512i v_nl = _mm512_set1_epi8('\n');
        const __m512i v_cr = _mm512_set1_epi8('\r');
        while ((size_t)(end - p) >= 64u) {
            __m512i v = _mm512_loadu_si512((const void *)p);
            __mmask64 ws = _mm512_cmpeq_epi8_mask(v, v_sp) | _mm512_cmpeq_epi8_mask(v, v_tb) |
                           _mm512_cmpeq_epi8_mask(v, v_nl) | _mm512_cmpeq_epi8_mask(v, v_cr);
            uint64_t non_ws = ~(uint64_t)ws;
            if (non_ws != 0u) {
                return p + __builtin_ctzll(non_ws);
            }
            p += 64u;
        }
    }
    if ((size_t)(end - p) >= 32u) {
        const __m256i ws_tbl = _mm256_setr_epi8(
            ' ', 0, 0, 0, 0, 0, 0, 0, 0, '\t', '\n', 0, 0, '\r', 0, 0,
            ' ', 0, 0, 0, 0, 0, 0, 0, 0, '\t', '\n', 0, 0, '\r', 0, 0);
        const __m256i lo_mask = _mm256_set1_epi8(0x0F);
        __m256i v = _mm256_loadu_si256((const __m256i *)(const void *)p);
        __m256i is_ws =
            _mm256_cmpeq_epi8(v, _mm256_shuffle_epi8(ws_tbl, _mm256_and_si256(v, lo_mask)));
        uint32_t non_ws = ~(uint32_t)_mm256_movemask_epi8(is_ws);
        if (non_ws != 0u) {
            return p + __builtin_ctz(non_ws);
        }
        p += 32u;
    }
    if ((size_t)(end - p) >= 16u) {
        const __m128i v_sp = _mm_set1_epi8(' ');
        const __m128i v_tb = _mm_set1_epi8('\t');
        const __m128i v_nl = _mm_set1_epi8('\n');
        const __m128i v_cr = _mm_set1_epi8('\r');
        __m128i v = _mm_loadu_si128((const __m128i *)(const void *)p);
        __m128i ws = _mm_or_si128(_mm_or_si128(_mm_cmpeq_epi8(v, v_sp), _mm_cmpeq_epi8(v, v_tb)),
                                  _mm_or_si128(_mm_cmpeq_epi8(v, v_nl), _mm_cmpeq_epi8(v, v_cr)));
        uint32_t non_ws = (uint32_t)(~_mm_movemask_epi8(ws)) & 0xFFFFu;
        if (non_ws != 0u) {
            return p + __builtin_ctz(non_ws);
        }
        p += 16u;
    }
    return cjq_skip_ws_scalar(p, end);
}

CJQ_TARGET_AVX512 static const char *cjq_scan_str_avx512(const char *p, const char *end) {
    if ((size_t)(end - p) >= 64u) {
        const __m512i v_quote = _mm512_set1_epi8('"');
        const __m512i v_bslash = _mm512_set1_epi8('\\');
        const __m512i v_ctrl = _mm512_set1_epi8(0x20);
        while ((size_t)(end - p) >= 64u) {
            __m512i v = _mm512_loadu_si512((const void *)p);
            uint64_t mask = (uint64_t)(_mm512_cmpeq_epi8_mask(v, v_quote) |
                                       _mm512_cmpeq_epi8_mask(v, v_bslash) |
                                       _mm512_cmplt_epu8_mask(v, v_ctrl));
            if (mask != 0u) {
                return p + __builtin_ctzll(mask);
            }
            p += 64u;
        }
    }
    if ((size_t)(end - p) >= 32u) {
        const __m256i v_quote = _mm256_set1_epi8('"');
        const __m256i v_bslash = _mm256_set1_epi8('\\');
        const __m256i v_1f = _mm256_set1_epi8(0x1F);
        __m256i v = _mm256_loadu_si256((const __m256i *)(const void *)p);
        __m256i lt20 = _mm256_cmpeq_epi8(_mm256_max_epu8(v, v_1f), v_1f);
        __m256i m = _mm256_or_si256(
            _mm256_or_si256(_mm256_cmpeq_epi8(v, v_quote), _mm256_cmpeq_epi8(v, v_bslash)), lt20);
        uint32_t mask = (uint32_t)_mm256_movemask_epi8(m);
        if (mask != 0u) {
            return p + __builtin_ctz(mask);
        }
        p += 32u;
    }
    if ((size_t)(end - p) >= 16u) {
        const __m128i v_quote = _mm_set1_epi8('"');
        const __m128i v_bslash = _mm_set1_epi8('\\');
        const __m128i v_1f = _mm_set1_epi8(0x1F);
        __m128i v = _mm_loadu_si128((const __m128i *)(const void *)p);
        __m128i lt20 = _mm_cmpeq_epi8(_mm_max_epu8(v, v_1f), v_1f);
        __m128i m = _mm_or_si128(
            _mm_or_si128(_mm_cmpeq_epi8(v, v_quote), _mm_cmpeq_epi8(v, v_bslash)), lt20);
        uint32_t mask = (uint32_t)_mm_movemask_epi8(m);
        if (mask != 0u) {
            return p + __builtin_ctz(mask);
        }
        p += 16u;
    }
    return cjq_scan_str_scalar(p, end);
}

CJQ_TARGET_AVX512 static const char *cjq_scan_str_esc_avx512(const char *p, const char *end) {
    if ((size_t)(end - p) >= 64u) {
        const __m512i v_quote = _mm512_set1_epi8('"');
        const __m512i v_bslash = _mm512_set1_epi8('\\');
        const __m512i v_ctrl = _mm512_set1_epi8(0x20);
        const __m512i v_del = _mm512_set1_epi8(0x7F);
        while ((size_t)(end - p) >= 64u) {
            __m512i v = _mm512_loadu_si512((const void *)p);
            uint64_t mask = (uint64_t)(_mm512_cmpeq_epi8_mask(v, v_quote) |
                                       _mm512_cmpeq_epi8_mask(v, v_bslash) |
                                       _mm512_cmplt_epu8_mask(v, v_ctrl) |
                                       _mm512_cmpeq_epi8_mask(v, v_del));
            if (mask != 0u) {
                return p + __builtin_ctzll(mask);
            }
            p += 64u;
        }
    }
    if ((size_t)(end - p) >= 32u) {
        const __m256i v_quote = _mm256_set1_epi8('"');
        const __m256i v_bslash = _mm256_set1_epi8('\\');
        const __m256i v_1f = _mm256_set1_epi8(0x1F);
        const __m256i v_del = _mm256_set1_epi8(0x7F);
        __m256i v = _mm256_loadu_si256((const __m256i *)(const void *)p);
        __m256i lt20 = _mm256_cmpeq_epi8(_mm256_max_epu8(v, v_1f), v_1f);
        __m256i m = _mm256_or_si256(
            _mm256_or_si256(_mm256_cmpeq_epi8(v, v_quote), _mm256_cmpeq_epi8(v, v_bslash)),
            _mm256_or_si256(lt20, _mm256_cmpeq_epi8(v, v_del)));
        uint32_t mask = (uint32_t)_mm256_movemask_epi8(m);
        if (mask != 0u) {
            return p + __builtin_ctz(mask);
        }
        p += 32u;
    }
    if ((size_t)(end - p) >= 16u) {
        const __m128i v_quote = _mm_set1_epi8('"');
        const __m128i v_bslash = _mm_set1_epi8('\\');
        const __m128i v_1f = _mm_set1_epi8(0x1F);
        const __m128i v_del = _mm_set1_epi8(0x7F);
        __m128i v = _mm_loadu_si128((const __m128i *)(const void *)p);
        __m128i lt20 = _mm_cmpeq_epi8(_mm_max_epu8(v, v_1f), v_1f);
        __m128i m = _mm_or_si128(
            _mm_or_si128(_mm_cmpeq_epi8(v, v_quote), _mm_cmpeq_epi8(v, v_bslash)),
            _mm_or_si128(lt20, _mm_cmpeq_epi8(v, v_del)));
        uint32_t mask = (uint32_t)_mm_movemask_epi8(m);
        if (mask != 0u) {
            return p + __builtin_ctz(mask);
        }
        p += 16u;
    }
    return cjq_scan_str_esc_scalar(p, end);
}

CJQ_TARGET_AVX512 static const char *cjq_scan_struct_avx512(const char *p, const char *end) {
    if ((size_t)(end - p) >= 64u) {
        const __m512i v_quote = _mm512_set1_epi8('"');
        const __m512i v_bit20 = _mm512_set1_epi8(0x20);
        const __m512i v_open = _mm512_set1_epi8(0x7B);
        const __m512i v_close = _mm512_set1_epi8(0x7D);
        while ((size_t)(end - p) >= 64u) {
            __m512i v = _mm512_loadu_si512((const void *)p);
            __m512i o = _mm512_or_si512(v, v_bit20);
            uint64_t mask = (uint64_t)(_mm512_cmpeq_epi8_mask(v, v_quote) |
                                       _mm512_cmpeq_epi8_mask(o, v_open) |
                                       _mm512_cmpeq_epi8_mask(o, v_close));
            if (mask != 0u) {
                return p + __builtin_ctzll(mask);
            }
            p += 64u;
        }
    }
    if ((size_t)(end - p) >= 32u) {
        const __m256i v_quote = _mm256_set1_epi8('"');
        const __m256i v_bit20 = _mm256_set1_epi8(0x20);
        const __m256i v_open = _mm256_set1_epi8(0x7B);
        const __m256i v_close = _mm256_set1_epi8(0x7D);
        __m256i v = _mm256_loadu_si256((const __m256i *)(const void *)p);
        __m256i o = _mm256_or_si256(v, v_bit20);
        __m256i m = _mm256_or_si256(
            _mm256_cmpeq_epi8(v, v_quote),
            _mm256_or_si256(_mm256_cmpeq_epi8(o, v_open), _mm256_cmpeq_epi8(o, v_close)));
        uint32_t mask = (uint32_t)_mm256_movemask_epi8(m);
        if (mask != 0u) {
            return p + __builtin_ctz(mask);
        }
        p += 32u;
    }
    if ((size_t)(end - p) >= 16u) {
        const __m128i v_quote = _mm_set1_epi8('"');
        const __m128i v_bit20 = _mm_set1_epi8(0x20);
        const __m128i v_open = _mm_set1_epi8(0x7B);
        const __m128i v_close = _mm_set1_epi8(0x7D);
        __m128i v = _mm_loadu_si128((const __m128i *)(const void *)p);
        __m128i o = _mm_or_si128(v, v_bit20);
        __m128i m = _mm_or_si128(
            _mm_cmpeq_epi8(v, v_quote),
            _mm_or_si128(_mm_cmpeq_epi8(o, v_open), _mm_cmpeq_epi8(o, v_close)));
        uint32_t mask = (uint32_t)_mm_movemask_epi8(m);
        if (mask != 0u) {
            return p + __builtin_ctz(mask);
        }
        p += 16u;
    }
    return cjq_scan_struct_scalar(p, end);
}

CJQ_TARGET_AVX512 static const char *cjq_memchr_avx512(const char *buf, uint8_t needle,
                                                       size_t len) {
    const char *p = buf;
    const char *end = buf + len;
    if (len >= 64u) {
        const __m512i vn = _mm512_set1_epi8((char)needle);
        while ((size_t)(end - p) >= 64u) {
            uint64_t mask =
                (uint64_t)_mm512_cmpeq_epi8_mask(_mm512_loadu_si512((const void *)p), vn);
            if (mask != 0u) {
                return p + __builtin_ctzll(mask);
            }
            p += 64u;
        }
    }
    if ((size_t)(end - p) >= 32u) {
        const __m256i vn = _mm256_set1_epi8((char)needle);
        uint32_t mask = (uint32_t)_mm256_movemask_epi8(
            _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(const void *)p), vn));
        if (mask != 0u) {
            return p + __builtin_ctz(mask);
        }
        p += 32u;
    }
    if ((size_t)(end - p) >= 16u) {
        const __m128i vn = _mm_set1_epi8((char)needle);
        uint32_t mask = (uint32_t)_mm_movemask_epi8(
            _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)(const void *)p), vn));
        if (mask != 0u) {
            return p + __builtin_ctz(mask);
        }
        p += 16u;
    }
    return cjq_memchr_scalar(p, needle, (size_t)(end - p));
}

CJQ_TARGET_AVX512 static const char *cjq_memrchr_avx512(const char *buf, uint8_t needle,
                                                        size_t len) {
    size_t rem = len;
    if (rem >= 64u) {
        const __m512i vn = _mm512_set1_epi8((char)needle);
        while (rem >= 64u) {
            rem -= 64u;
            uint64_t mask = (uint64_t)_mm512_cmpeq_epi8_mask(
                _mm512_loadu_si512((const void *)(buf + rem)), vn);
            if (mask != 0u) {
                return buf + rem + (63u - (unsigned)__builtin_clzll(mask));
            }
        }
    }
    if (rem >= 32u) {
        rem -= 32u;
        const __m256i vn = _mm256_set1_epi8((char)needle);
        uint32_t mask = (uint32_t)_mm256_movemask_epi8(
            _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(const void *)(buf + rem)), vn));
        if (mask != 0u) {
            return buf + rem + (31u - (unsigned)__builtin_clz(mask));
        }
    }
    if (rem >= 16u) {
        rem -= 16u;
        const __m128i vn = _mm_set1_epi8((char)needle);
        uint32_t mask = (uint32_t)_mm_movemask_epi8(
            _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)(const void *)(buf + rem)), vn));
        if (mask != 0u) {
            return buf + rem + (31u - (unsigned)__builtin_clz(mask));
        }
    }
    return cjq_memrchr_scalar(buf, needle, rem);
}

CJQ_TARGET_AVX512 static const char *cjq_find_exact_avx512(const char *hay, size_t hlen,
                                                           const char *needle, size_t nlen) {
    size_t limit = hlen - nlen + 1u;
    size_t i = 0;
    if (limit >= 64u) {
        const __m512i v_first = _mm512_set1_epi8(needle[0]);
        const __m512i v_last = _mm512_set1_epi8(needle[nlen - 1u]);
        while (i + 64u <= limit) {
            __m512i a = _mm512_loadu_si512((const void *)(hay + i));
            __m512i b = _mm512_loadu_si512((const void *)(hay + i + nlen - 1u));
            uint64_t mask =
                (uint64_t)(_mm512_cmpeq_epi8_mask(a, v_first) & _mm512_cmpeq_epi8_mask(b, v_last));
            while (mask != 0u) {
                unsigned idx = (unsigned)__builtin_ctzll(mask);
                if (nlen <= 2u || memcmp(hay + i + idx + 1u, needle + 1u, nlen - 2u) == 0) {
                    return hay + i + idx;
                }
                mask &= mask - 1ULL;
            }
            i += 64u;
        }
    }
    if (i + 32u <= limit) {
        const __m256i v_first = _mm256_set1_epi8(needle[0]);
        const __m256i v_last = _mm256_set1_epi8(needle[nlen - 1u]);
        __m256i a = _mm256_loadu_si256((const __m256i *)(const void *)(hay + i));
        __m256i b = _mm256_loadu_si256((const __m256i *)(const void *)(hay + i + nlen - 1u));
        uint32_t mask = (uint32_t)_mm256_movemask_epi8(
            _mm256_and_si256(_mm256_cmpeq_epi8(a, v_first), _mm256_cmpeq_epi8(b, v_last)));
        while (mask != 0u) {
            unsigned idx = (unsigned)__builtin_ctz(mask);
            if (nlen <= 2u || memcmp(hay + i + idx + 1u, needle + 1u, nlen - 2u) == 0) {
                return hay + i + idx;
            }
            mask &= mask - 1u;
        }
        i += 32u;
    }
    if (i + 16u <= limit) {
        const __m128i v_first = _mm_set1_epi8(needle[0]);
        const __m128i v_last = _mm_set1_epi8(needle[nlen - 1u]);
        __m128i a = _mm_loadu_si128((const __m128i *)(const void *)(hay + i));
        __m128i b = _mm_loadu_si128((const __m128i *)(const void *)(hay + i + nlen - 1u));
        uint32_t mask = (uint32_t)_mm_movemask_epi8(
            _mm_and_si128(_mm_cmpeq_epi8(a, v_first), _mm_cmpeq_epi8(b, v_last)));
        while (mask != 0u) {
            unsigned idx = (unsigned)__builtin_ctz(mask);
            if (nlen <= 2u || memcmp(hay + i + idx + 1u, needle + 1u, nlen - 2u) == 0) {
                return hay + i + idx;
            }
            mask &= mask - 1u;
        }
        i += 16u;
    }
    return cjq_find_exact_tail(hay, hlen, needle, nlen, i);
}

#endif // CJQ_X86_DISPATCH || CJQ_X86_STATIC_AVX512

static const char *cjq_simd_scan_struct(const char *p, const char *end) {
#if defined(CJQ_X86_STATIC_AVX512)
    return cjq_scan_struct_avx512(p, end);
#elif defined(CJQ_X86_STATIC_AVX2)
    return cjq_scan_struct_avx2(p, end);
#else
    uint32_t caps = cjq_x86_detect_caps();
    if ((size_t)(end - p) >= 64u && (caps & CJQ_X86_AVX512BW) != 0u) {
        return cjq_scan_struct_avx512(p, end);
    }
    if ((caps & CJQ_X86_AVX2) != 0u) {
        return cjq_scan_struct_avx2(p, end);
    }
    return cjq_scan_struct_sse2(p, end);
#endif
}

const char *cjq_simd_skip_ws(const char *p, const char *end) {
#if defined(CJQ_X86_STATIC_AVX512)
    return cjq_skip_ws_avx512(p, end);
#elif defined(CJQ_X86_STATIC_AVX2)
    return cjq_skip_ws_avx2(p, end);
#else
    uint32_t caps = cjq_x86_detect_caps();
    if ((size_t)(end - p) >= 64u && (caps & CJQ_X86_AVX512BW) != 0u) {
        return cjq_skip_ws_avx512(p, end);
    }
    if ((caps & CJQ_X86_AVX2) != 0u) {
        return cjq_skip_ws_avx2(p, end);
    }
    return cjq_skip_ws_sse2(p, end);
#endif
}

const char *cjq_simd_scan_str(const char *p, const char *end) {
#if defined(CJQ_X86_STATIC_AVX512)
    return cjq_scan_str_avx512(p, end);
#elif defined(CJQ_X86_STATIC_AVX2)
    return cjq_scan_str_avx2(p, end);
#else
    uint32_t caps = cjq_x86_detect_caps();
    if ((size_t)(end - p) >= 64u && (caps & CJQ_X86_AVX512BW) != 0u) {
        return cjq_scan_str_avx512(p, end);
    }
    if ((caps & CJQ_X86_AVX2) != 0u) {
        return cjq_scan_str_avx2(p, end);
    }
    return cjq_scan_str_sse2(p, end);
#endif
}

const char *cjq_simd_scan_str_esc(const char *p, const char *end) {
#if defined(CJQ_X86_STATIC_AVX512)
    return cjq_scan_str_esc_avx512(p, end);
#elif defined(CJQ_X86_STATIC_AVX2)
    return cjq_scan_str_esc_avx2(p, end);
#else
    uint32_t caps = cjq_x86_detect_caps();
    if ((size_t)(end - p) >= 64u && (caps & CJQ_X86_AVX512BW) != 0u) {
        return cjq_scan_str_esc_avx512(p, end);
    }
    if ((caps & CJQ_X86_AVX2) != 0u) {
        return cjq_scan_str_esc_avx2(p, end);
    }
    return cjq_scan_str_esc_sse2(p, end);
#endif
}

const char *cjq_simd_memchr(const char *buf, uint8_t needle, size_t len) {
    if (len == 0u) {
        return nullptr;
    }
#if defined(CJQ_X86_STATIC_AVX512)
    return cjq_memchr_avx512(buf, needle, len);
#elif defined(CJQ_X86_STATIC_AVX2)
    return cjq_memchr_avx2(buf, needle, len);
#else
    uint32_t caps = cjq_x86_detect_caps();
    if (len >= 64u && (caps & CJQ_X86_AVX512BW) != 0u) {
        return cjq_memchr_avx512(buf, needle, len);
    }
    if ((caps & CJQ_X86_AVX2) != 0u) {
        return cjq_memchr_avx2(buf, needle, len);
    }
    return cjq_memchr_sse2(buf, needle, len);
#endif
}

const char *cjq_simd_memrchr(const char *buf, uint8_t needle, size_t len) {
    if (len == 0u) {
        return nullptr;
    }
#if defined(CJQ_X86_STATIC_AVX512)
    return cjq_memrchr_avx512(buf, needle, len);
#elif defined(CJQ_X86_STATIC_AVX2)
    return cjq_memrchr_avx2(buf, needle, len);
#else
    uint32_t caps = cjq_x86_detect_caps();
    if (len >= 64u && (caps & CJQ_X86_AVX512BW) != 0u) {
        return cjq_memrchr_avx512(buf, needle, len);
    }
    if ((caps & CJQ_X86_AVX2) != 0u) {
        return cjq_memrchr_avx2(buf, needle, len);
    }
    return cjq_memrchr_sse2(buf, needle, len);
#endif
}

const char *cjq_simd_find_exact(const char *hay, size_t hlen, const char *needle, size_t nlen) {
    if (nlen == 0u) {
        return hay;
    }
    if (nlen > hlen) {
        return nullptr;
    }
    if (nlen == 1u) {
        return cjq_simd_memchr(hay, (uint8_t)needle[0], hlen);
    }
#if defined(CJQ_X86_STATIC_AVX512)
    return cjq_find_exact_avx512(hay, hlen, needle, nlen);
#elif defined(CJQ_X86_STATIC_AVX2)
    return cjq_find_exact_avx2(hay, hlen, needle, nlen);
#else
    uint32_t caps = cjq_x86_detect_caps();
    if (hlen >= 64u && (caps & CJQ_X86_AVX512BW) != 0u) {
        return cjq_find_exact_avx512(hay, hlen, needle, nlen);
    }
    if ((caps & CJQ_X86_AVX2) != 0u) {
        return cjq_find_exact_avx2(hay, hlen, needle, nlen);
    }
    return cjq_find_exact_sse2(hay, hlen, needle, nlen);
#endif
}

#elif defined(__riscv) && defined(__riscv_vector)

// --- RISC-V RVV 1.0 ---

const char *cjq_simd_skip_ws(const char *p, const char *end) {
    if (p >= end || !cjq_is_ws_u8((uint8_t)*p)) {
        return p;
    }
    p++;
    size_t rem = (size_t)(end - p);
    while (rem > 0) {
        size_t vl = __riscv_vsetvl_e8m4(rem);
        vuint8m4_t v = __riscv_vle8_v_u8m4((const uint8_t *)p, vl);
        vbool2_t ws = __riscv_vmor_mm_b2(
            __riscv_vmor_mm_b2(__riscv_vmseq_vx_u8m4_b2(v, ' ', vl),
                               __riscv_vmseq_vx_u8m4_b2(v, '\t', vl), vl),
            __riscv_vmor_mm_b2(__riscv_vmseq_vx_u8m4_b2(v, '\n', vl),
                               __riscv_vmseq_vx_u8m4_b2(v, '\r', vl), vl),
            vl);
        long idx = __riscv_vfirst_m_b2(__riscv_vmnot_m_b2(ws, vl), vl);
        if (idx >= 0) {
            return p + idx;
        }
        p += vl;
        rem -= vl;
    }
    return end;
}

const char *cjq_simd_scan_str(const char *p, const char *end) {
    size_t rem = (size_t)(end - p);
    while (rem > 0) {
        size_t vl = __riscv_vsetvl_e8m4(rem);
        vuint8m4_t v = __riscv_vle8_v_u8m4((const uint8_t *)p, vl);
        vbool2_t m = __riscv_vmor_mm_b2(
            __riscv_vmor_mm_b2(__riscv_vmseq_vx_u8m4_b2(v, '"', vl),
                               __riscv_vmseq_vx_u8m4_b2(v, '\\', vl), vl),
            __riscv_vmsltu_vx_u8m4_b2(v, 0x20, vl), vl);
        long idx = __riscv_vfirst_m_b2(m, vl);
        if (idx >= 0) {
            return p + idx;
        }
        p += vl;
        rem -= vl;
    }
    return end;
}

const char *cjq_simd_scan_str_esc(const char *p, const char *end) {
    size_t rem = (size_t)(end - p);
    while (rem > 0) {
        size_t vl = __riscv_vsetvl_e8m4(rem);
        vuint8m4_t v = __riscv_vle8_v_u8m4((const uint8_t *)p, vl);
        vbool2_t m = __riscv_vmor_mm_b2(
            __riscv_vmor_mm_b2(__riscv_vmseq_vx_u8m4_b2(v, '"', vl),
                               __riscv_vmseq_vx_u8m4_b2(v, '\\', vl), vl),
            __riscv_vmor_mm_b2(__riscv_vmsltu_vx_u8m4_b2(v, 0x20, vl),
                               __riscv_vmseq_vx_u8m4_b2(v, 0x7F, vl), vl),
            vl);
        long idx = __riscv_vfirst_m_b2(m, vl);
        if (idx >= 0) {
            return p + idx;
        }
        p += vl;
        rem -= vl;
    }
    return end;
}

static const char *cjq_simd_scan_struct(const char *p, const char *end) {
    size_t rem = (size_t)(end - p);
    while (rem > 0) {
        size_t vl = __riscv_vsetvl_e8m4(rem);
        vuint8m4_t v = __riscv_vle8_v_u8m4((const uint8_t *)p, vl);
        vuint8m4_t o = __riscv_vor_vx_u8m4(v, 0x20, vl);
        vbool2_t m = __riscv_vmor_mm_b2(
            __riscv_vmseq_vx_u8m4_b2(v, '"', vl),
            __riscv_vmor_mm_b2(__riscv_vmseq_vx_u8m4_b2(o, 0x7B, vl),
                               __riscv_vmseq_vx_u8m4_b2(o, 0x7D, vl), vl),
            vl);
        long idx = __riscv_vfirst_m_b2(m, vl);
        if (idx >= 0) {
            return p + idx;
        }
        p += vl;
        rem -= vl;
    }
    return end;
}

const char *cjq_simd_memchr(const char *buf, uint8_t needle, size_t len) {
    const char *p = buf;
    size_t rem = len;
    while (rem > 0) {
        size_t vl = __riscv_vsetvl_e8m4(rem);
        vuint8m4_t v = __riscv_vle8_v_u8m4((const uint8_t *)p, vl);
        long idx = __riscv_vfirst_m_b2(__riscv_vmseq_vx_u8m4_b2(v, needle, vl), vl);
        if (idx >= 0) {
            return p + idx;
        }
        p += vl;
        rem -= vl;
    }
    return nullptr;
}

const char *cjq_simd_memrchr(const char *buf, uint8_t needle, size_t len) {
    size_t rem = len;
    while (rem > 0) {
        size_t vl = __riscv_vsetvl_e8m4(rem);
        rem -= vl;
        vuint8m4_t v = __riscv_vle8_v_u8m4((const uint8_t *)(buf + rem), vl);
        vbool2_t m = __riscv_vmseq_vx_u8m4_b2(v, needle, vl);
        if (__riscv_vfirst_m_b2(m, vl) >= 0) {
            return cjq_memrchr_scalar(buf + rem, needle, vl);
        }
    }
    return nullptr;
}

const char *cjq_simd_find_exact(const char *hay, size_t hlen, const char *needle, size_t nlen) {
    if (nlen == 0) {
        return hay;
    }
    if (nlen > hlen) {
        return nullptr;
    }
    if (nlen == 1) {
        return cjq_simd_memchr(hay, (uint8_t)needle[0], hlen);
    }
    size_t limit = hlen - nlen + 1;
    uint8_t first = (uint8_t)needle[0];
    uint8_t last = (uint8_t)needle[nlen - 1];
    size_t i = 0;
    while (i < limit) {
        size_t vl = __riscv_vsetvl_e8m4(limit - i);
        vuint8m4_t a = __riscv_vle8_v_u8m4((const uint8_t *)(hay + i), vl);
        vuint8m4_t b = __riscv_vle8_v_u8m4((const uint8_t *)(hay + i + nlen - 1), vl);
        vbool2_t m = __riscv_vmand_mm_b2(__riscv_vmseq_vx_u8m4_b2(a, first, vl),
                                         __riscv_vmseq_vx_u8m4_b2(b, last, vl), vl);
        long idx = __riscv_vfirst_m_b2(m, vl);
        if (idx >= 0) {
            for (size_t k = (size_t)idx; k < vl; ++k) {
                if ((uint8_t)hay[i + k] == first && (uint8_t)hay[i + k + nlen - 1] == last &&
                    (nlen <= 2 || memcmp(hay + i + k + 1, needle + 1, nlen - 2) == 0)) {
                    return hay + i + k;
                }
            }
        }
        i += vl;
    }
    return nullptr;
}

#else

// --- Portable scalar fallback ---

static const char *cjq_simd_scan_struct(const char *p, const char *end) {
    return cjq_scan_struct_scalar(p, end);
}

const char *cjq_simd_skip_ws(const char *p, const char *end) {
    return cjq_skip_ws_scalar(p, end);
}

const char *cjq_simd_scan_str(const char *p, const char *end) {
    return cjq_scan_str_scalar(p, end);
}

const char *cjq_simd_scan_str_esc(const char *p, const char *end) {
    return cjq_scan_str_esc_scalar(p, end);
}

const char *cjq_simd_memchr(const char *buf, uint8_t needle, size_t len) {
    return cjq_memchr_scalar(buf, needle, len);
}

const char *cjq_simd_memrchr(const char *buf, uint8_t needle, size_t len) {
    return cjq_memrchr_scalar(buf, needle, len);
}

const char *cjq_simd_find_exact(const char *hay, size_t hlen, const char *needle, size_t nlen) {
    if (nlen == 0) {
        return hay;
    }
    if (nlen > hlen) {
        return nullptr;
    }
    if (nlen == 1) {
        return cjq_memchr_scalar(hay, (uint8_t)needle[0], hlen);
    }
    return cjq_find_exact_tail(hay, hlen, needle, nlen, 0);
}

#endif

// ---------------------------------------------------------------------------
// Zero-allocation SIMD JSON value skipper & 64-byte structural array counter
// ---------------------------------------------------------------------------

CJQ_INLINE uint64_t cjq_find_escaped64(uint64_t bs, uint64_t *prev_esc) {
    uint64_t pe = *prev_esc;
    if (CJQ_LIKELY((bs | pe) == 0)) {
        return 0;
    }
    constexpr uint64_t EVEN_BITS = 0x5555555555555555ULL;
    constexpr uint64_t ODD_BITS = 0xAAAAAAAAAAAAAAAAULL;
    uint64_t bs_ne = bs & ~pe;
    uint64_t starts = bs_ne & ~(bs_ne << 1);
    uint64_t even_span = (bs_ne + (starts & EVEN_BITS)) ^ bs_ne;
    uint64_t odd_span = (bs_ne + (starts & ODD_BITS)) ^ bs_ne;
    uint64_t esc = pe | (even_span & ODD_BITS) | (odd_span & EVEN_BITS);
    *prev_esc = ((bs & ~esc) >> 63);
    return esc;
}

CJQ_INLINE uint64_t cjq_prefix_xor64(uint64_t bitmask) {
#if (defined(__aarch64__) || defined(_M_ARM64)) && defined(__ARM_FEATURE_CRYPTO)
    return (uint64_t)vmull_p64((poly64_t)bitmask, (poly64_t)(~0ULL));
#elif (defined(__x86_64__) || defined(_M_X64)) && defined(__PCLMUL__)
    return (uint64_t)_mm_cvtsi128_si64(
        _mm_clmulepi64_si128(_mm_set_epi64x(0, (long long)bitmask), _mm_set1_epi8(-1), 0));
#else
    bitmask ^= bitmask << 1;
    bitmask ^= bitmask << 2;
    bitmask ^= bitmask << 4;
    bitmask ^= bitmask << 8;
    bitmask ^= bitmask << 16;
    bitmask ^= bitmask << 32;
    return bitmask;
#endif
}

#if defined(__aarch64__) || defined(_M_ARM64)
CJQ_INLINE uint64_t cjq_neon_movemask64(uint8x16_t m0, uint8x16_t m1, uint8x16_t m2,
                                        uint8x16_t m3) {
    static const uint8_t bit_mask_arr[16] = {
        0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
        0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
    };
    const uint8x16_t bit_mask = vld1q_u8(bit_mask_arr);
    uint8x16_t t0 = vandq_u8(m0, bit_mask);
    uint8x16_t t1 = vandq_u8(m1, bit_mask);
    uint8x16_t t2 = vandq_u8(m2, bit_mask);
    uint8x16_t t3 = vandq_u8(m3, bit_mask);
    uint8x16_t sum0 = vpaddq_u8(t0, t1);
    uint8x16_t sum1 = vpaddq_u8(t2, t3);
    sum0 = vpaddq_u8(sum0, sum1);
    sum0 = vpaddq_u8(sum0, sum0);
    return vgetq_lane_u64(vreinterpretq_u64_u8(sum0), 0);
}
#endif

#if defined(__aarch64__) || defined(_M_ARM64) || defined(__x86_64__) || defined(_M_X64)
#define CJQ_HAVE_SIMD64_STRUCT 1

#if defined(__x86_64__) || defined(_M_X64)

#if defined(CJQ_X86_DISPATCH)
static void cjq_simd64_classify_sse2(const char *p, uint64_t *bs_mask, uint64_t *quote_mask,
                                     uint64_t *open_mask, uint64_t *close_mask,
                                     uint64_t *comma_mask, uint64_t *ctrl_mask) {
    __m128i v0 = _mm_loadu_si128((const __m128i *)(const void *)p);
    __m128i v1 = _mm_loadu_si128((const __m128i *)(const void *)(p + 16));
    __m128i v2 = _mm_loadu_si128((const __m128i *)(const void *)(p + 32));
    __m128i v3 = _mm_loadu_si128((const __m128i *)(const void *)(p + 48));

    const __m128i v_bs = _mm_set1_epi8('\\');
    const __m128i v_qt = _mm_set1_epi8('"');
    const __m128i v_20 = _mm_set1_epi8(0x20);
    const __m128i v_op = _mm_set1_epi8(0x7B);
    const __m128i v_cl = _mm_set1_epi8(0x7D);
    const __m128i v_00 = _mm_setzero_si128();
    const __m128i v_1f = _mm_set1_epi8(0x1F);

#define CJQ_X86_MASK64(e0, e1, e2, e3)                                                             \
    ((uint64_t)(uint16_t)_mm_movemask_epi8(e0) | ((uint64_t)(uint16_t)_mm_movemask_epi8(e1) << 16) | \
     ((uint64_t)(uint16_t)_mm_movemask_epi8(e2) << 32) |                                           \
     ((uint64_t)(uint16_t)_mm_movemask_epi8(e3) << 48))

    *bs_mask = CJQ_X86_MASK64(_mm_cmpeq_epi8(v0, v_bs), _mm_cmpeq_epi8(v1, v_bs),
                              _mm_cmpeq_epi8(v2, v_bs), _mm_cmpeq_epi8(v3, v_bs));
    *quote_mask = CJQ_X86_MASK64(_mm_cmpeq_epi8(v0, v_qt), _mm_cmpeq_epi8(v1, v_qt),
                                 _mm_cmpeq_epi8(v2, v_qt), _mm_cmpeq_epi8(v3, v_qt));

    __m128i o0 = _mm_or_si128(v0, v_20);
    __m128i o1 = _mm_or_si128(v1, v_20);
    __m128i o2 = _mm_or_si128(v2, v_20);
    __m128i o3 = _mm_or_si128(v3, v_20);
    *open_mask = CJQ_X86_MASK64(_mm_cmpeq_epi8(o0, v_op), _mm_cmpeq_epi8(o1, v_op),
                                _mm_cmpeq_epi8(o2, v_op), _mm_cmpeq_epi8(o3, v_op));
    *close_mask = CJQ_X86_MASK64(_mm_cmpeq_epi8(o0, v_cl), _mm_cmpeq_epi8(o1, v_cl),
                                 _mm_cmpeq_epi8(o2, v_cl), _mm_cmpeq_epi8(o3, v_cl));
    if (comma_mask != nullptr) {
        const __m128i v_cm = _mm_set1_epi8(',');
        *comma_mask = CJQ_X86_MASK64(_mm_cmpeq_epi8(v0, v_cm), _mm_cmpeq_epi8(v1, v_cm),
                                     _mm_cmpeq_epi8(v2, v_cm), _mm_cmpeq_epi8(v3, v_cm));
    }
    *ctrl_mask = CJQ_X86_MASK64(_mm_cmpeq_epi8(_mm_subs_epu8(v0, v_1f), v_00),
                                _mm_cmpeq_epi8(_mm_subs_epu8(v1, v_1f), v_00),
                                _mm_cmpeq_epi8(_mm_subs_epu8(v2, v_1f), v_00),
                                _mm_cmpeq_epi8(_mm_subs_epu8(v3, v_1f), v_00));
#undef CJQ_X86_MASK64
}
#endif

#if defined(CJQ_X86_DISPATCH) || defined(CJQ_X86_STATIC_AVX2)
CJQ_TARGET_AVX2 static void cjq_simd64_classify_avx2(const char *p, uint64_t *bs_mask,
                                                     uint64_t *quote_mask, uint64_t *open_mask,
                                                     uint64_t *close_mask, uint64_t *comma_mask,
                                                     uint64_t *ctrl_mask) {
    __m256i v0 = _mm256_loadu_si256((const __m256i *)(const void *)p);
    __m256i v1 = _mm256_loadu_si256((const __m256i *)(const void *)(p + 32));

    const __m256i v_bs = _mm256_set1_epi8('\\');
    const __m256i v_qt = _mm256_set1_epi8('"');
    const __m256i v_20 = _mm256_set1_epi8(0x20);
    const __m256i v_op = _mm256_set1_epi8(0x7B);
    const __m256i v_cl = _mm256_set1_epi8(0x7D);
    const __m256i v_00 = _mm256_setzero_si256();
    const __m256i v_1f = _mm256_set1_epi8(0x1F);

#define CJQ_AVX2_MASK64(e0, e1)                                                                    \
    ((uint64_t)(uint32_t)_mm256_movemask_epi8(e0) |                                                \
     ((uint64_t)(uint32_t)_mm256_movemask_epi8(e1) << 32))

    *bs_mask = CJQ_AVX2_MASK64(_mm256_cmpeq_epi8(v0, v_bs), _mm256_cmpeq_epi8(v1, v_bs));
    *quote_mask = CJQ_AVX2_MASK64(_mm256_cmpeq_epi8(v0, v_qt), _mm256_cmpeq_epi8(v1, v_qt));

    __m256i o0 = _mm256_or_si256(v0, v_20);
    __m256i o1 = _mm256_or_si256(v1, v_20);
    *open_mask = CJQ_AVX2_MASK64(_mm256_cmpeq_epi8(o0, v_op), _mm256_cmpeq_epi8(o1, v_op));
    *close_mask = CJQ_AVX2_MASK64(_mm256_cmpeq_epi8(o0, v_cl), _mm256_cmpeq_epi8(o1, v_cl));
    if (comma_mask != nullptr) {
        const __m256i v_cm = _mm256_set1_epi8(',');
        *comma_mask = CJQ_AVX2_MASK64(_mm256_cmpeq_epi8(v0, v_cm), _mm256_cmpeq_epi8(v1, v_cm));
    }
    *ctrl_mask = CJQ_AVX2_MASK64(_mm256_cmpeq_epi8(_mm256_subs_epu8(v0, v_1f), v_00),
                                 _mm256_cmpeq_epi8(_mm256_subs_epu8(v1, v_1f), v_00));
#undef CJQ_AVX2_MASK64
}
#endif

#if defined(CJQ_X86_DISPATCH) || defined(CJQ_X86_STATIC_AVX512)
CJQ_TARGET_AVX512 static void cjq_simd64_classify_avx512(const char *p, uint64_t *bs_mask,
                                                         uint64_t *quote_mask, uint64_t *open_mask,
                                                         uint64_t *close_mask, uint64_t *comma_mask,
                                                         uint64_t *ctrl_mask) {
    __m512i v = _mm512_loadu_si512((const void *)p);
    __m512i o = _mm512_or_si512(v, _mm512_set1_epi8(0x20));
    *bs_mask = (uint64_t)_mm512_cmpeq_epi8_mask(v, _mm512_set1_epi8('\\'));
    *quote_mask = (uint64_t)_mm512_cmpeq_epi8_mask(v, _mm512_set1_epi8('"'));
    *open_mask = (uint64_t)_mm512_cmpeq_epi8_mask(o, _mm512_set1_epi8(0x7B));
    *close_mask = (uint64_t)_mm512_cmpeq_epi8_mask(o, _mm512_set1_epi8(0x7D));
    if (comma_mask != nullptr) {
        *comma_mask = (uint64_t)_mm512_cmpeq_epi8_mask(v, _mm512_set1_epi8(','));
    }
    *ctrl_mask = (uint64_t)_mm512_cmplt_epu8_mask(v, _mm512_set1_epi8(0x20));
}
#endif

#endif // __x86_64__ || _M_X64

CJQ_INLINE void cjq_simd64_classify(const char *p, uint64_t *bs_mask, uint64_t *quote_mask,
                                    uint64_t *open_mask, uint64_t *close_mask, uint64_t *comma_mask,
                                    uint64_t *ctrl_mask) {
#if defined(__aarch64__) || defined(_M_ARM64)
    uint8x16_t v0 = vld1q_u8((const uint8_t *)p);
    uint8x16_t v1 = vld1q_u8((const uint8_t *)(p + 16));
    uint8x16_t v2 = vld1q_u8((const uint8_t *)(p + 32));
    uint8x16_t v3 = vld1q_u8((const uint8_t *)(p + 48));

    const uint8x16_t v_bs = vdupq_n_u8('\\');
    const uint8x16_t v_qt = vdupq_n_u8('"');
    const uint8x16_t v_20 = vdupq_n_u8(0x20);
    const uint8x16_t v_op = vdupq_n_u8(0x7B);
    const uint8x16_t v_cl = vdupq_n_u8(0x7D);

    *bs_mask = cjq_neon_movemask64(vceqq_u8(v0, v_bs), vceqq_u8(v1, v_bs), vceqq_u8(v2, v_bs),
                                   vceqq_u8(v3, v_bs));
    *quote_mask = cjq_neon_movemask64(vceqq_u8(v0, v_qt), vceqq_u8(v1, v_qt), vceqq_u8(v2, v_qt),
                                      vceqq_u8(v3, v_qt));

    uint8x16_t o0 = vorrq_u8(v0, v_20);
    uint8x16_t o1 = vorrq_u8(v1, v_20);
    uint8x16_t o2 = vorrq_u8(v2, v_20);
    uint8x16_t o3 = vorrq_u8(v3, v_20);
    *open_mask = cjq_neon_movemask64(vceqq_u8(o0, v_op), vceqq_u8(o1, v_op), vceqq_u8(o2, v_op),
                                     vceqq_u8(o3, v_op));
    *close_mask = cjq_neon_movemask64(vceqq_u8(o0, v_cl), vceqq_u8(o1, v_cl), vceqq_u8(o2, v_cl),
                                      vceqq_u8(o3, v_cl));
    if (comma_mask != nullptr) {
        const uint8x16_t v_cm = vdupq_n_u8(',');
        *comma_mask = cjq_neon_movemask64(vceqq_u8(v0, v_cm), vceqq_u8(v1, v_cm),
                                          vceqq_u8(v2, v_cm), vceqq_u8(v3, v_cm));
    }
    *ctrl_mask = cjq_neon_movemask64(vcltq_u8(v0, v_20), vcltq_u8(v1, v_20), vcltq_u8(v2, v_20),
                                     vcltq_u8(v3, v_20));
#elif defined(CJQ_X86_STATIC_AVX512)
    cjq_simd64_classify_avx512(p, bs_mask, quote_mask, open_mask, close_mask, comma_mask,
                               ctrl_mask);
#elif defined(CJQ_X86_STATIC_AVX2)
    cjq_simd64_classify_avx2(p, bs_mask, quote_mask, open_mask, close_mask, comma_mask, ctrl_mask);
#else
    uint32_t caps = cjq_x86_detect_caps();
    if ((caps & CJQ_X86_AVX512BW) != 0u) {
        cjq_simd64_classify_avx512(p, bs_mask, quote_mask, open_mask, close_mask, comma_mask,
                                   ctrl_mask);
    } else if ((caps & CJQ_X86_AVX2) != 0u) {
        cjq_simd64_classify_avx2(p, bs_mask, quote_mask, open_mask, close_mask, comma_mask,
                                 ctrl_mask);
    } else {
        cjq_simd64_classify_sse2(p, bs_mask, quote_mask, open_mask, close_mask, comma_mask,
                                 ctrl_mask);
    }
#endif
}
#endif

static inline const char *cjq_skip_json_string(const char *p, const char *end) {
    // Caller guarantees p < end && *p == '"'
    p++;
    for (;;) {
        p = cjq_simd_scan_str(p, end);
        if (CJQ_UNLIKELY(p >= end)) {
            return nullptr;
        }
        uint8_t c = (uint8_t)*p;
        if (CJQ_LIKELY(c == '"')) {
            return p + 1;
        }
        if (CJQ_UNLIKELY(c < 0x20u)) {
            return nullptr;
        }
        // Backslash escape
        p++;
        if (CJQ_UNLIKELY(p >= end)) {
            return nullptr;
        }
        switch (*p) {
        case '"':
        case '\\':
        case '/':
        case 'b':
        case 'f':
        case 'n':
        case 'r':
        case 't':
            p++;
            break;
        case 'u':
            if (CJQ_UNLIKELY((size_t)(end - p) < 5)) {
                return nullptr;
            }
            if (CJQ_UNLIKELY(!cjq_is_hex_u8((uint8_t)p[1]) || !cjq_is_hex_u8((uint8_t)p[2]) ||
                             !cjq_is_hex_u8((uint8_t)p[3]) || !cjq_is_hex_u8((uint8_t)p[4]))) {
                return nullptr;
            }
            p += 5;
            break;
        default:
            return nullptr;
        }
    }
}

static inline const char *cjq_skip_json_number(const char *p, const char *end) {
    if (*p == '-') {
        p++;
        if (CJQ_UNLIKELY(p >= end)) {
            return nullptr;
        }
    }
    if (*p == '0') {
        p++;
        if (p < end && *p >= '0' && *p <= '9') {
            return nullptr; // leading zero
        }
    } else if (*p >= '1' && *p <= '9') {
        p++;
        while (p < end && *p >= '0' && *p <= '9') {
            p++;
        }
    } else {
        return nullptr;
    }

    if (p < end && *p == '.') {
        p++;
        if (CJQ_UNLIKELY(p >= end || *p < '0' || *p > '9')) {
            return nullptr;
        }
        p++;
        while (p < end && *p >= '0' && *p <= '9') {
            p++;
        }
    }

    if (p < end && (*p == 'e' || *p == 'E')) {
        p++;
        if (p < end && (*p == '+' || *p == '-')) {
            p++;
        }
        if (CJQ_UNLIKELY(p >= end || *p < '0' || *p > '9')) {
            return nullptr;
        }
        p++;
        while (p < end && *p >= '0' && *p <= '9') {
            p++;
        }
    }
    return p;
}

const char *cjq_simd_skip_value(const char *p, const char *end) {
    p = cjq_simd_skip_ws(p, end);
    if (CJQ_UNLIKELY(p >= end)) {
        return nullptr;
    }

    char c = *p;
    if (c == '"') {
        return cjq_skip_json_string(p, end);
    }

    if (c == '{' || c == '[') {
        uint8_t stack[1024];
        size_t depth = 1;
        stack[0] = (uint8_t)(c + 2); // '{'+2=='}', '['+2==']'
        p++;

        // Handle small nested containers (<= 4 structural tokens, e.g. {"latency_ms":12.5,"cpu":0.4})
        // cheaply before paying 64-byte PMULL setup; large containers seamlessly enter the 64-byte SIMD loop!
        uint32_t quick_iters = 0;
        while (depth > 0 && quick_iters < 8) {
            p = cjq_simd_scan_struct(p, end);
            if (CJQ_UNLIKELY(p >= end)) {
                return nullptr;
            }
            char s = *p;
            if (s == '"') {
                p = cjq_skip_json_string(p, end);
                if (CJQ_UNLIKELY(p == nullptr)) {
                    return nullptr;
                }
            } else if (s == '{' || s == '[') {
                if (CJQ_UNLIKELY(depth >= sizeof(stack))) {
                    return nullptr;
                }
                stack[depth++] = (uint8_t)((uint8_t)s + 2u);
                p++;
            } else {
                if (CJQ_UNLIKELY(stack[depth - 1] != (uint8_t)s)) {
                    return nullptr;
                }
                depth--;
                p++;
            }
            quick_iters++;
        }
        if (depth == 0) {
            return p;
        }

#if defined(CJQ_HAVE_SIMD64_STRUCT)
        if ((size_t)(end - p) >= 128) {
            uint64_t prev_in_str = 0;
            uint64_t prev_esc = 0;

            while ((size_t)(end - p) >= 64) {
                uint64_t bs_mask = 0, quote_mask = 0, open_mask = 0, close_mask = 0, ctrl_mask = 0;
                cjq_simd64_classify(p, &bs_mask, &quote_mask, &open_mask, &close_mask, nullptr,
                                    &ctrl_mask);
                uint64_t esc = cjq_find_escaped64(bs_mask, &prev_esc);
                uint64_t uq = quote_mask & ~esc;
                uint64_t in_str = cjq_prefix_xor64(uq) ^ prev_in_str;
                prev_in_str = (uint64_t)((int64_t)in_str >> 63);

                uint64_t open_out = open_mask & ~in_str;
                uint64_t close_out = close_mask & ~in_str;
                uint64_t br = open_out | close_out;

                if (CJQ_LIKELY(br == 0)) {
                    if (CJQ_UNLIKELY(((ctrl_mask & in_str) | (bs_mask & ~in_str)) != 0)) {
                        return nullptr;
                    }
                    p += 64;
                    continue;
                }

                uint64_t bad_mask = (ctrl_mask & in_str) | (bs_mask & ~in_str);
                while (br != 0) {
                    unsigned pos = (unsigned)__builtin_ctzll(br);
                    uint64_t bit = 1ULL << pos;
                    if (CJQ_UNLIKELY((bad_mask & (bit - 1ULL)) != 0)) {
                        return nullptr;
                    }
                    if (open_out & bit) {
                        if (CJQ_UNLIKELY(depth >= sizeof(stack))) {
                            return nullptr;
                        }
                        stack[depth++] = (uint8_t)((uint8_t)p[pos] + 2u);
                    } else {
                        if (CJQ_UNLIKELY(stack[depth - 1] != (uint8_t)p[pos])) {
                            return nullptr;
                        }
                        depth--;
                        if (depth == 0) {
                            return p + pos + 1;
                        }
                    }
                    br &= br - 1ULL;
                }
                if (CJQ_UNLIKELY(bad_mask != 0)) {
                    return nullptr;
                }
                p += 64;
            }

            // Scalar tail (< 64 bytes remaining) preserving exact in_str / esc / stack state
            bool in_str = (prev_in_str != 0);
            bool esc = (prev_esc != 0);
            while (p < end) {
                uint8_t ch = (uint8_t)*p;
                if (in_str) {
                    if (esc) {
                        esc = false;
                    } else if (CJQ_UNLIKELY(ch < 0x20u)) {
                        return nullptr;
                    } else if (ch == '\\') {
                        esc = true;
                    } else if (ch == '"') {
                        in_str = false;
                    }
                    p++;
                    continue;
                }
                if (ch == '"') {
                    in_str = true;
                } else if (ch == '{' || ch == '[') {
                    if (CJQ_UNLIKELY(depth >= sizeof(stack))) {
                        return nullptr;
                    }
                    stack[depth++] = (uint8_t)(ch + 2u);
                } else if (ch == '}' || ch == ']') {
                    if (CJQ_UNLIKELY(stack[depth - 1] != ch)) {
                        return nullptr;
                    }
                    depth--;
                    if (depth == 0) {
                        return p + 1;
                    }
                } else if (CJQ_UNLIKELY(ch == '\\')) {
                    return nullptr;
                }
                p++;
            }
            return nullptr;
        }
#endif

        while (depth > 0) {
            p = cjq_simd_scan_struct(p, end);
            if (CJQ_UNLIKELY(p >= end)) {
                return nullptr;
            }
            char s = *p;
            if (s == '"') {
                p = cjq_skip_json_string(p, end);
                if (CJQ_UNLIKELY(p == nullptr)) {
                    return nullptr;
                }
            } else if (s == '{' || s == '[') {
                if (CJQ_UNLIKELY(depth >= sizeof(stack))) {
                    return nullptr;
                }
                stack[depth++] = (uint8_t)((uint8_t)s + 2u);
                p++;
            } else {
                // '}' or ']'
                if (CJQ_UNLIKELY(stack[depth - 1] != (uint8_t)s)) {
                    return nullptr;
                }
                depth--;
                p++;
            }
        }
        return p;
    }

    if (c == 't') {
        if ((size_t)(end - p) < 4 || memcmp(p, "true", 4) != 0) {
            return nullptr;
        }
        p += 4;
        if (p < end && cjq_is_ident_u8((uint8_t)*p)) {
            return nullptr;
        }
        return p;
    }
    if (c == 'f') {
        if ((size_t)(end - p) < 5 || memcmp(p, "false", 5) != 0) {
            return nullptr;
        }
        p += 5;
        if (p < end && cjq_is_ident_u8((uint8_t)*p)) {
            return nullptr;
        }
        return p;
    }
    if (c == 'n') {
        if ((size_t)(end - p) < 4 || memcmp(p, "null", 4) != 0) {
            return nullptr;
        }
        p += 4;
        if (p < end && cjq_is_ident_u8((uint8_t)*p)) {
            return nullptr;
        }
        return p;
    }
    if (c == '-' || (c >= '0' && c <= '9')) {
        return cjq_skip_json_number(p, end);
    }
    return nullptr;
}

CJQ_INLINE bool cjq_check_after_comma(const char *after_comma, const char *end) {
    const char *q = after_comma;
    while (q < end && cjq_is_ws_u8((uint8_t)*q)) {
        q++;
    }
    return q < end && *q != ',' && *q != ']';
}

bool cjq_simd_count_array(const char *p, const char *end, int64_t *out_count,
                          const char **out_end) {
    if (CJQ_UNLIKELY(p >= end || *p != '[')) {
        return false;
    }
    p = cjq_simd_skip_ws(p + 1, end);
    if (CJQ_UNLIKELY(p >= end)) {
        return false;
    }
    if (*p == ']') {
        *out_count = 0;
        *out_end = p + 1;
        return true;
    }
    if (CJQ_UNLIKELY(*p == ',')) {
        return false;
    }

#if defined(CJQ_HAVE_SIMD64_STRUCT)
    if ((size_t)(end - p) >= 256) {
        uint8_t stack[1024];
        size_t depth = 1;
        stack[0] = ']';
        int64_t count = 1;
        bool need_comma = false;
        uint64_t prev_in_str = 0;
        uint64_t prev_esc = 0;

        while ((size_t)(end - p) >= 64) {
            uint64_t bs_mask = 0, quote_mask = 0, open_mask = 0, close_mask = 0, comma_mask = 0,
                     ctrl_mask = 0;
            cjq_simd64_classify(p, &bs_mask, &quote_mask, &open_mask, &close_mask, &comma_mask,
                                &ctrl_mask);
            uint64_t esc = cjq_find_escaped64(bs_mask, &prev_esc);
            uint64_t uq = quote_mask & ~esc;
            uint64_t in_str = cjq_prefix_xor64(uq) ^ prev_in_str;
            prev_in_str = (uint64_t)((int64_t)in_str >> 63);

            uint64_t open_out = open_mask & ~in_str;
            uint64_t close_out = close_mask & ~in_str;
            uint64_t comma_out = comma_mask & ~in_str;
            uint64_t br = open_out | close_out;
            uint64_t bad_mask = (ctrl_mask & in_str) | (bs_mask & ~in_str);

            if (CJQ_LIKELY(br == 0)) {
                if (CJQ_UNLIKELY(bad_mask != 0)) {
                    return false;
                }
                if (depth == 1 && comma_out != 0) {
                    uint64_t cm = comma_out;
                    while (cm != 0) {
                        unsigned cpos = (unsigned)__builtin_ctzll(cm);
                        if (CJQ_UNLIKELY(!cjq_check_after_comma(p + cpos + 1, end))) {
                            return false;
                        }
                        count++;
                        cm &= cm - 1ULL;
                    }
                    need_comma = false;
                }
                p += 64;
                continue;
            }

            unsigned prev_pos = 0;
            while (br != 0) {
                unsigned pos = (unsigned)__builtin_ctzll(br);
                uint64_t bit = 1ULL << pos;
                if (CJQ_UNLIKELY((bad_mask & (bit - 1ULL)) != 0)) {
                    return false;
                }
                if (depth == 1) {
                    uint64_t range = (bit - 1ULL) & (~0ULL << prev_pos);
                    uint64_t cm = comma_out & range;
                    if (cm != 0) {
                        while (cm != 0) {
                            unsigned cpos = (unsigned)__builtin_ctzll(cm);
                            if (CJQ_UNLIKELY(!cjq_check_after_comma(p + cpos + 1, end))) {
                                return false;
                            }
                            count++;
                            cm &= cm - 1ULL;
                        }
                        need_comma = false;
                    }
                }
                if (open_out & bit) {
                    if (depth == 1 && CJQ_UNLIKELY(need_comma)) {
                        return false;
                    }
                    if (CJQ_UNLIKELY(depth >= sizeof(stack))) {
                        return false;
                    }
                    stack[depth++] = (uint8_t)((uint8_t)p[pos] + 2u);
                } else {
                    if (CJQ_UNLIKELY(stack[depth - 1] != (uint8_t)p[pos])) {
                        return false;
                    }
                    depth--;
                    if (depth == 0) {
                        *out_count = count;
                        *out_end = p + pos + 1;
                        return true;
                    }
                    if (depth == 1) {
                        need_comma = true;
                    }
                }
                prev_pos = pos + 1;
                br &= br - 1ULL;
            }

            if (CJQ_UNLIKELY(bad_mask != 0)) {
                return false;
            }
            if (depth == 1 && prev_pos < 64) {
                uint64_t cm = comma_out & (~0ULL << prev_pos);
                if (cm != 0) {
                    while (cm != 0) {
                        unsigned cpos = (unsigned)__builtin_ctzll(cm);
                        if (CJQ_UNLIKELY(!cjq_check_after_comma(p + cpos + 1, end))) {
                            return false;
                        }
                        count++;
                        cm &= cm - 1ULL;
                    }
                    need_comma = false;
                }
            }
            p += 64;
        }

        // Scalar tail (< 64 bytes remaining)
        bool in_str = (prev_in_str != 0);
        bool esc = (prev_esc != 0);
        while (p < end) {
            uint8_t ch = (uint8_t)*p;
            if (in_str) {
                if (esc) {
                    esc = false;
                } else if (CJQ_UNLIKELY(ch < 0x20u)) {
                    return false;
                } else if (ch == '\\') {
                    esc = true;
                } else if (ch == '"') {
                    in_str = false;
                }
                p++;
                continue;
            }
            if (ch == '"') {
                in_str = true;
            } else if (ch == '{' || ch == '[') {
                if (depth == 1 && CJQ_UNLIKELY(need_comma)) {
                    return false;
                }
                if (CJQ_UNLIKELY(depth >= sizeof(stack))) {
                    return false;
                }
                stack[depth++] = (uint8_t)(ch + 2u);
            } else if (ch == '}' || ch == ']') {
                if (CJQ_UNLIKELY(stack[depth - 1] != ch)) {
                    return false;
                }
                depth--;
                if (depth == 0) {
                    *out_count = count;
                    *out_end = p + 1;
                    return true;
                }
                if (depth == 1) {
                    need_comma = true;
                }
            } else if (ch == ',' && depth == 1) {
                if (CJQ_UNLIKELY(!cjq_check_after_comma(p + 1, end))) {
                    return false;
                }
                count++;
                need_comma = false;
            } else if (CJQ_UNLIKELY(ch == '\\')) {
                return false;
            }
            p++;
        }
        return false;
    }
#endif

    // Small array (< 256 bytes) or non-SIMD architecture: strict per-element validation
    int64_t count = 0;
    for (;;) {
        const char *ee = cjq_simd_skip_value(p, end);
        if (CJQ_UNLIKELY(ee == nullptr)) {
            return false;
        }
        count++;
        p = cjq_simd_skip_ws(ee, end);
        if (CJQ_UNLIKELY(p >= end)) {
            return false;
        }
        if (*p == ',') {
            p = cjq_simd_skip_ws(p + 1, end);
            continue;
        }
        if (*p == ']') {
            *out_count = count;
            *out_end = p + 1;
            return true;
        }
        return false;
    }
}

bool cjq_simd_find_arr_indices(const char *p, const char *end, cjq_arr_idx_req_t *reqs,
                               uint32_t req_count, const char **out_arr_end) {
    if (CJQ_UNLIKELY(p == nullptr || p >= end || *p != '[' || reqs == nullptr || req_count == 0 ||
                     req_count > 16)) {
        return false;
    }
    int64_t max_pos_idx = -1;
    bool need_tail = false;
    for (uint32_t r = 0; r < req_count; ++r) {
        reqs[r].elem_s = nullptr;
        reqs[r].elem_e = nullptr;
        reqs[r].found = false;
        if (reqs[r].idx >= 0) {
            if (reqs[r].idx > max_pos_idx) {
                max_pos_idx = reqs[r].idx;
            }
        } else {
            if (reqs[r].idx < -16) {
                return false;
            }
            need_tail = true;
        }
    }

    p = cjq_simd_skip_ws(p + 1, end);
    if (CJQ_UNLIKELY(p >= end)) {
        return false;
    }
    if (*p == ']') {
        *out_arr_end = p + 1;
        return true;
    }
    if (CJQ_UNLIKELY(*p == ',')) {
        return false;
    }

    const char *pos_starts[16] = {};
    const char *tail_ring[16] = {};
    for (uint32_t r = 0; r < req_count; ++r) {
        if (reqs[r].idx == 0) {
            pos_starts[r] = p;
        }
    }
    tail_ring[0] = p;

#if defined(CJQ_HAVE_SIMD64_STRUCT)
    if ((size_t)(end - p) >= 256) {
        uint8_t stack[1024];
        size_t depth = 1;
        stack[0] = ']';
        int64_t elem_idx = 0;
        bool need_comma = false;
        uint64_t prev_in_str = 0;
        uint64_t prev_esc = 0;
        const char *close_p = nullptr;

        while ((size_t)(end - p) >= 64) {
            uint64_t bs_mask = 0, quote_mask = 0, open_mask = 0, close_mask = 0, comma_mask = 0,
                     ctrl_mask = 0;
            cjq_simd64_classify(p, &bs_mask, &quote_mask, &open_mask, &close_mask, &comma_mask,
                                &ctrl_mask);
            uint64_t esc = cjq_find_escaped64(bs_mask, &prev_esc);
            uint64_t uq = quote_mask & ~esc;
            uint64_t in_str = cjq_prefix_xor64(uq) ^ prev_in_str;
            prev_in_str = (uint64_t)((int64_t)in_str >> 63);

            uint64_t open_out = open_mask & ~in_str;
            uint64_t close_out = close_mask & ~in_str;
            uint64_t comma_out = comma_mask & ~in_str;
            uint64_t br = open_out | close_out;
            uint64_t bad_mask = (ctrl_mask & in_str) | (bs_mask & ~in_str);

            if (CJQ_LIKELY(br == 0)) {
                if (CJQ_UNLIKELY(bad_mask != 0)) {
                    return false;
                }
                if (depth == 1 && comma_out != 0) {
                    uint64_t cm = comma_out;
                    while (cm != 0) {
                        unsigned cpos = (unsigned)__builtin_ctzll(cm);
                        const char *ns = p + cpos + 1;
                        if (CJQ_UNLIKELY(!cjq_check_after_comma(ns, end))) {
                            return false;
                        }
                        elem_idx++;
                        if (need_tail) {
                            tail_ring[(uint64_t)elem_idx & 15u] = ns;
                        }
                        if (CJQ_UNLIKELY(elem_idx <= max_pos_idx)) {
                            for (uint32_t r = 0; r < req_count; ++r) {
                                if (reqs[r].idx == elem_idx) {
                                    pos_starts[r] = ns;
                                }
                            }
                        }
                        cm &= cm - 1ULL;
                    }
                    need_comma = false;
                }
                p += 64;
                continue;
            }

            unsigned prev_pos = 0;
            while (br != 0) {
                unsigned pos = (unsigned)__builtin_ctzll(br);
                uint64_t bit = 1ULL << pos;
                if (CJQ_UNLIKELY((bad_mask & (bit - 1ULL)) != 0)) {
                    return false;
                }
                if (depth == 1) {
                    uint64_t range = (bit - 1ULL) & (~0ULL << prev_pos);
                    uint64_t cm = comma_out & range;
                    if (cm != 0) {
                        while (cm != 0) {
                            unsigned cpos = (unsigned)__builtin_ctzll(cm);
                            const char *ns = p + cpos + 1;
                            if (CJQ_UNLIKELY(!cjq_check_after_comma(ns, end))) {
                                return false;
                            }
                            elem_idx++;
                            if (need_tail) {
                                tail_ring[(uint64_t)elem_idx & 15u] = ns;
                            }
                            if (CJQ_UNLIKELY(elem_idx <= max_pos_idx)) {
                                for (uint32_t r = 0; r < req_count; ++r) {
                                    if (reqs[r].idx == elem_idx) {
                                        pos_starts[r] = ns;
                                    }
                                }
                            }
                            cm &= cm - 1ULL;
                        }
                        need_comma = false;
                    }
                }
                if (open_out & bit) {
                    if (depth == 1 && CJQ_UNLIKELY(need_comma)) {
                        return false;
                    }
                    if (CJQ_UNLIKELY(depth >= sizeof(stack))) {
                        return false;
                    }
                    stack[depth++] = (uint8_t)((uint8_t)p[pos] + 2u);
                } else {
                    if (CJQ_UNLIKELY(stack[depth - 1] != (uint8_t)p[pos])) {
                        return false;
                    }
                    depth--;
                    if (depth == 0) {
                        close_p = p + pos;
                        goto simd_arr_found_end;
                    }
                    if (depth == 1) {
                        need_comma = true;
                    }
                }
                prev_pos = pos + 1;
                br &= br - 1ULL;
            }

            if (CJQ_UNLIKELY(bad_mask != 0)) {
                return false;
            }
            if (depth == 1 && prev_pos < 64) {
                uint64_t cm = comma_out & (~0ULL << prev_pos);
                if (cm != 0) {
                    while (cm != 0) {
                        unsigned cpos = (unsigned)__builtin_ctzll(cm);
                        const char *ns = p + cpos + 1;
                        if (CJQ_UNLIKELY(!cjq_check_after_comma(ns, end))) {
                            return false;
                        }
                        elem_idx++;
                        if (need_tail) {
                            tail_ring[(uint64_t)elem_idx & 15u] = ns;
                        }
                        if (CJQ_UNLIKELY(elem_idx <= max_pos_idx)) {
                            for (uint32_t r = 0; r < req_count; ++r) {
                                if (reqs[r].idx == elem_idx) {
                                    pos_starts[r] = ns;
                                }
                            }
                        }
                        cm &= cm - 1ULL;
                    }
                    need_comma = false;
                }
            }
            p += 64;
        }

        // Scalar tail (< 64 bytes remaining)
        bool in_str = (prev_in_str != 0);
        bool esc = (prev_esc != 0);
        while (p < end) {
            uint8_t ch = (uint8_t)*p;
            if (in_str) {
                if (esc) {
                    esc = false;
                } else if (CJQ_UNLIKELY(ch < 0x20u)) {
                    return false;
                } else if (ch == '\\') {
                    esc = true;
                } else if (ch == '"') {
                    in_str = false;
                }
                p++;
                continue;
            }
            if (ch == '"') {
                in_str = true;
            } else if (ch == '{' || ch == '[') {
                if (depth == 1 && CJQ_UNLIKELY(need_comma)) {
                    return false;
                }
                if (CJQ_UNLIKELY(depth >= sizeof(stack))) {
                    return false;
                }
                stack[depth++] = (uint8_t)(ch + 2u);
            } else if (ch == '}' || ch == ']') {
                if (CJQ_UNLIKELY(stack[depth - 1] != ch)) {
                    return false;
                }
                depth--;
                if (depth == 0) {
                    close_p = p;
                    goto simd_arr_found_end;
                }
                if (depth == 1) {
                    need_comma = true;
                }
            } else if (ch == ',' && depth == 1) {
                const char *ns = p + 1;
                if (CJQ_UNLIKELY(!cjq_check_after_comma(ns, end))) {
                    return false;
                }
                elem_idx++;
                if (need_tail) {
                    tail_ring[(uint64_t)elem_idx & 15u] = ns;
                }
                if (CJQ_UNLIKELY(elem_idx <= max_pos_idx)) {
                    for (uint32_t r = 0; r < req_count; ++r) {
                        if (reqs[r].idx == elem_idx) {
                            pos_starts[r] = ns;
                        }
                    }
                }
                need_comma = false;
            } else if (CJQ_UNLIKELY(ch == '\\')) {
                return false;
            }
            p++;
        }
        return false;

    simd_arr_found_end: {
        int64_t total_count = elem_idx + 1;
        *out_arr_end = close_p + 1;
        for (uint32_t r = 0; r < req_count; ++r) {
            int64_t target = reqs[r].idx >= 0 ? reqs[r].idx : (total_count + reqs[r].idx);
            if (target < 0 || target >= total_count) {
                reqs[r].found = false;
                continue;
            }
            const char *raw_s =
                (reqs[r].idx >= 0) ? pos_starts[r] : tail_ring[(uint64_t)target & 15u];
            if (CJQ_UNLIKELY(raw_s == nullptr)) {
                return false;
            }
            const char *es = cjq_simd_skip_ws(raw_s, close_p);
            const char *ee = cjq_simd_skip_value(es, close_p);
            if (CJQ_UNLIKELY(ee == nullptr)) {
                return false;
            }
            const char *after = cjq_simd_skip_ws(ee, close_p + 1);
            char expected = (target + 1 < total_count) ? ',' : ']';
            if (CJQ_UNLIKELY(after > close_p || *after != expected)) {
                return false;
            }
            reqs[r].elem_s = es;
            reqs[r].elem_e = ee;
            reqs[r].found = true;
        }
        return true;
    }
    }
#endif

    // Small array (< 256 bytes) or non-SIMD architecture: strict per-element validation
    int64_t idx = 0;
    const char *tail_e[16] = {};
    const char *pos_e[16] = {};
    for (;;) {
        const char *es = p;
        const char *ee = cjq_simd_skip_value(p, end);
        if (CJQ_UNLIKELY(ee == nullptr)) {
            return false;
        }
        if (need_tail) {
            tail_ring[(uint64_t)idx & 15u] = es;
            tail_e[(uint64_t)idx & 15u] = ee;
        }
        if (idx <= max_pos_idx) {
            for (uint32_t r = 0; r < req_count; ++r) {
                if (reqs[r].idx == idx) {
                    pos_starts[r] = es;
                    pos_e[r] = ee;
                }
            }
        }
        idx++;
        p = cjq_simd_skip_ws(ee, end);
        if (CJQ_UNLIKELY(p >= end)) {
            return false;
        }
        if (*p == ',') {
            p = cjq_simd_skip_ws(p + 1, end);
            continue;
        }
        if (*p == ']') {
            *out_arr_end = p + 1;
            int64_t total_count = idx;
            for (uint32_t r = 0; r < req_count; ++r) {
                int64_t target = reqs[r].idx >= 0 ? reqs[r].idx : (total_count + reqs[r].idx);
                if (target < 0 || target >= total_count) {
                    reqs[r].found = false;
                    continue;
                }
                if (reqs[r].idx >= 0) {
                    reqs[r].elem_s = pos_starts[r];
                    reqs[r].elem_e = pos_e[r];
                } else {
                    reqs[r].elem_s = tail_ring[(uint64_t)target & 15u];
                    reqs[r].elem_e = tail_e[(uint64_t)target & 15u];
                }
                reqs[r].found = true;
            }
            return true;
        }
        return false;
    }
}

bool cjq_simd_filter_array_objs(const char *p, const char *end, const char *needle, size_t nlen,
                                cjq_arr_obj_cb cb, void *udata, const char **out_end) {
#if defined(CJQ_HAVE_SIMD64_STRUCT)
    if (CJQ_UNLIKELY(p >= end || *p != '[' || needle == nullptr || nlen == 0)) {
        return false;
    }
    p = cjq_simd_skip_ws(p + 1, end);
    if (CJQ_UNLIKELY(p >= end)) {
        return false;
    }
    if (*p == ']') {
        *out_end = p + 1;
        return true;
    }
    if (CJQ_UNLIKELY(*p != '{')) {
        return false;
    }

    uint8_t stack[1024];
    size_t depth = 1;
    stack[0] = ']';
    bool need_comma = false;
    const char *elem_start = nullptr;
    bool elem_has_bs = false;
    const char *next_hit = cjq_simd_find_exact(p, (size_t)(end - p), needle, nlen);

    uint64_t prev_in_str = 0;
    uint64_t prev_esc = 0;

    while ((size_t)(end - p) >= 64) {
        uint64_t bs_mask = 0, quote_mask = 0, open_mask = 0, close_mask = 0, comma_mask = 0,
                 ctrl_mask = 0;
        cjq_simd64_classify(p, &bs_mask, &quote_mask, &open_mask, &close_mask, &comma_mask,
                            &ctrl_mask);
        uint64_t esc = cjq_find_escaped64(bs_mask, &prev_esc);
        uint64_t uq = quote_mask & ~esc;
        uint64_t in_str = cjq_prefix_xor64(uq) ^ prev_in_str;
        prev_in_str = (uint64_t)((int64_t)in_str >> 63);

        uint64_t open_out = open_mask & ~in_str;
        uint64_t close_out = close_mask & ~in_str;
        uint64_t comma_out = comma_mask & ~in_str;
        uint64_t br = open_out | close_out;
        uint64_t bad_mask = (ctrl_mask & in_str) | (bs_mask & ~in_str);

        if (CJQ_UNLIKELY(bad_mask != 0 && br == 0)) {
            return false;
        }
        if (CJQ_LIKELY(br == 0)) {
            if (depth > 1 && bs_mask != 0) {
                elem_has_bs = true;
            }
            if (depth == 1 && comma_out != 0) {
                // Only one comma allowed between adjacent objects at depth 1
                if (CJQ_UNLIKELY(!need_comma || (comma_out & (comma_out - 1ULL)) != 0)) {
                    return false;
                }
                need_comma = false;
            }
            p += 64;
            continue;
        }

        unsigned prev_pos = 0;
        while (br != 0) {
            unsigned pos = (unsigned)__builtin_ctzll(br);
            uint64_t bit = 1ULL << pos;
            if (CJQ_UNLIKELY((bad_mask & (bit - 1ULL)) != 0)) {
                return false;
            }
            uint64_t range = (bit - 1ULL) & (~0ULL << prev_pos);
            if (depth > 1 && (bs_mask & range) != 0) {
                elem_has_bs = true;
            }
            if (depth == 1) {
                uint64_t cm = comma_out & range;
                if (cm != 0) {
                    if (CJQ_UNLIKELY(!need_comma || (cm & (cm - 1ULL)) != 0)) {
                        return false;
                    }
                    need_comma = false;
                }
            }

            if (open_out & bit) {
                uint8_t ch = (uint8_t)p[pos];
                if (depth == 1) {
                    if (CJQ_UNLIKELY(need_comma || ch != '{')) {
                        return false;
                    }
                    elem_start = p + pos;
                    elem_has_bs = false;
                }
                if (CJQ_UNLIKELY(depth >= sizeof(stack))) {
                    return false;
                }
                stack[depth++] = (uint8_t)(ch + 2u);
            } else {
                if (CJQ_UNLIKELY(stack[depth - 1] != (uint8_t)p[pos])) {
                    return false;
                }
                depth--;
                if (depth == 0) {
                    if (CJQ_UNLIKELY(!need_comma)) {
                        return false; // trailing comma before ']'
                    }
                    *out_end = p + pos + 1;
                    return true;
                }
                if (depth == 1) {
                    const char *elem_end = p + pos + 1;
                    need_comma = true;
                    bool candidate = elem_has_bs || (next_hit != nullptr && next_hit < elem_end);
                    if (CJQ_UNLIKELY(candidate)) {
                        if (!cb(elem_start, elem_end, udata)) {
                            return false;
                        }
                        if (next_hit != nullptr && next_hit < elem_end) {
                            next_hit =
                                cjq_simd_find_exact(elem_end, (size_t)(end - elem_end), needle, nlen);
                        }
                    }
                    elem_start = nullptr;
                    elem_has_bs = false;
                }
            }
            prev_pos = pos + 1;
            br &= br - 1ULL;
        }

        if (CJQ_UNLIKELY(bad_mask != 0)) {
            return false;
        }
        if (prev_pos < 64) {
            uint64_t tail_range = ~0ULL << prev_pos;
            if (depth > 1 && (bs_mask & tail_range) != 0) {
                elem_has_bs = true;
            }
            if (depth == 1) {
                uint64_t cm = comma_out & tail_range;
                if (cm != 0) {
                    if (CJQ_UNLIKELY(!need_comma || (cm & (cm - 1ULL)) != 0)) {
                        return false;
                    }
                    need_comma = false;
                }
            }
        }
        p += 64;
    }

    // Scalar tail (< 64 bytes remaining)
    bool in_str = (prev_in_str != 0);
    bool esc = (prev_esc != 0);
    while (p < end) {
        uint8_t ch = (uint8_t)*p;
        if (in_str) {
            if (esc) {
                esc = false;
            } else if (CJQ_UNLIKELY(ch < 0x20u)) {
                return false;
            } else if (ch == '\\') {
                esc = true;
                if (depth > 1) elem_has_bs = true;
            } else if (ch == '"') {
                in_str = false;
            }
            p++;
            continue;
        }
        if (ch == '"') {
            in_str = true;
        } else if (ch == '{' || ch == '[') {
            if (depth == 1) {
                if (CJQ_UNLIKELY(need_comma || ch != '{')) {
                    return false;
                }
                elem_start = p;
                elem_has_bs = false;
            }
            if (CJQ_UNLIKELY(depth >= sizeof(stack))) {
                return false;
            }
            stack[depth++] = (uint8_t)(ch + 2u);
        } else if (ch == '}' || ch == ']') {
            if (CJQ_UNLIKELY(stack[depth - 1] != ch)) {
                return false;
            }
            depth--;
            if (depth == 0) {
                if (CJQ_UNLIKELY(!need_comma)) {
                    return false;
                }
                *out_end = p + 1;
                return true;
            }
            if (depth == 1) {
                const char *elem_end = p + 1;
                need_comma = true;
                bool candidate = elem_has_bs || (next_hit != nullptr && next_hit < elem_end);
                if (CJQ_UNLIKELY(candidate)) {
                    if (!cb(elem_start, elem_end, udata)) {
                        return false;
                    }
                    if (next_hit != nullptr && next_hit < elem_end) {
                        next_hit =
                            cjq_simd_find_exact(elem_end, (size_t)(end - elem_end), needle, nlen);
                    }
                }
                elem_start = nullptr;
                elem_has_bs = false;
            }
        } else if (ch == ',' && depth == 1) {
            if (CJQ_UNLIKELY(!need_comma)) {
                return false;
            }
            need_comma = false;
        } else if (depth == 1 && !cjq_is_ws_u8(ch)) {
            return false; // non-object primitive in array -> fall back!
        } else if (CJQ_UNLIKELY(ch == '\\')) {
            return false;
        }
        p++;
    }
    return false;
#else
    (void)p;
    (void)end;
    (void)needle;
    (void)nlen;
    (void)cb;
    (void)udata;
    (void)out_end;
    return false;
#endif
}

// ---------------------------------------------------------------------------
// Stage-1 64-byte SIMD JSON Structural Bitmask Indexer (chunked, L1-resident)
// ---------------------------------------------------------------------------

#if defined(__aarch64__) || defined(_M_ARM64) || defined(__x86_64__) || defined(_M_X64)
// 4 KiB L1-resident byte-to-bit-indices LUT for branchless SIMD bitmask flattening (5.5x vs CTZ)
static const uint16_t CJQ_S1_BIT_LUT16[256][8] = {
    {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0}, {1,0,0,0,0,0,0,0}, {0,1,0,0,0,0,0,0},
    {2,0,0,0,0,0,0,0}, {0,2,0,0,0,0,0,0}, {1,2,0,0,0,0,0,0}, {0,1,2,0,0,0,0,0},
    {3,0,0,0,0,0,0,0}, {0,3,0,0,0,0,0,0}, {1,3,0,0,0,0,0,0}, {0,1,3,0,0,0,0,0},
    {2,3,0,0,0,0,0,0}, {0,2,3,0,0,0,0,0}, {1,2,3,0,0,0,0,0}, {0,1,2,3,0,0,0,0},
    {4,0,0,0,0,0,0,0}, {0,4,0,0,0,0,0,0}, {1,4,0,0,0,0,0,0}, {0,1,4,0,0,0,0,0},
    {2,4,0,0,0,0,0,0}, {0,2,4,0,0,0,0,0}, {1,2,4,0,0,0,0,0}, {0,1,2,4,0,0,0,0},
    {3,4,0,0,0,0,0,0}, {0,3,4,0,0,0,0,0}, {1,3,4,0,0,0,0,0}, {0,1,3,4,0,0,0,0},
    {2,3,4,0,0,0,0,0}, {0,2,3,4,0,0,0,0}, {1,2,3,4,0,0,0,0}, {0,1,2,3,4,0,0,0},
    {5,0,0,0,0,0,0,0}, {0,5,0,0,0,0,0,0}, {1,5,0,0,0,0,0,0}, {0,1,5,0,0,0,0,0},
    {2,5,0,0,0,0,0,0}, {0,2,5,0,0,0,0,0}, {1,2,5,0,0,0,0,0}, {0,1,2,5,0,0,0,0},
    {3,5,0,0,0,0,0,0}, {0,3,5,0,0,0,0,0}, {1,3,5,0,0,0,0,0}, {0,1,3,5,0,0,0,0},
    {2,3,5,0,0,0,0,0}, {0,2,3,5,0,0,0,0}, {1,2,3,5,0,0,0,0}, {0,1,2,3,5,0,0,0},
    {4,5,0,0,0,0,0,0}, {0,4,5,0,0,0,0,0}, {1,4,5,0,0,0,0,0}, {0,1,4,5,0,0,0,0},
    {2,4,5,0,0,0,0,0}, {0,2,4,5,0,0,0,0}, {1,2,4,5,0,0,0,0}, {0,1,2,4,5,0,0,0},
    {3,4,5,0,0,0,0,0}, {0,3,4,5,0,0,0,0}, {1,3,4,5,0,0,0,0}, {0,1,3,4,5,0,0,0},
    {2,3,4,5,0,0,0,0}, {0,2,3,4,5,0,0,0}, {1,2,3,4,5,0,0,0}, {0,1,2,3,4,5,0,0},
    {6,0,0,0,0,0,0,0}, {0,6,0,0,0,0,0,0}, {1,6,0,0,0,0,0,0}, {0,1,6,0,0,0,0,0},
    {2,6,0,0,0,0,0,0}, {0,2,6,0,0,0,0,0}, {1,2,6,0,0,0,0,0}, {0,1,2,6,0,0,0,0},
    {3,6,0,0,0,0,0,0}, {0,3,6,0,0,0,0,0}, {1,3,6,0,0,0,0,0}, {0,1,3,6,0,0,0,0},
    {2,3,6,0,0,0,0,0}, {0,2,3,6,0,0,0,0}, {1,2,3,6,0,0,0,0}, {0,1,2,3,6,0,0,0},
    {4,6,0,0,0,0,0,0}, {0,4,6,0,0,0,0,0}, {1,4,6,0,0,0,0,0}, {0,1,4,6,0,0,0,0},
    {2,4,6,0,0,0,0,0}, {0,2,4,6,0,0,0,0}, {1,2,4,6,0,0,0,0}, {0,1,2,4,6,0,0,0},
    {3,4,6,0,0,0,0,0}, {0,3,4,6,0,0,0,0}, {1,3,4,6,0,0,0,0}, {0,1,3,4,6,0,0,0},
    {2,3,4,6,0,0,0,0}, {0,2,3,4,6,0,0,0}, {1,2,3,4,6,0,0,0}, {0,1,2,3,4,6,0,0},
    {5,6,0,0,0,0,0,0}, {0,5,6,0,0,0,0,0}, {1,5,6,0,0,0,0,0}, {0,1,5,6,0,0,0,0},
    {2,5,6,0,0,0,0,0}, {0,2,5,6,0,0,0,0}, {1,2,5,6,0,0,0,0}, {0,1,2,5,6,0,0,0},
    {3,5,6,0,0,0,0,0}, {0,3,5,6,0,0,0,0}, {1,3,5,6,0,0,0,0}, {0,1,3,5,6,0,0,0},
    {2,3,5,6,0,0,0,0}, {0,2,3,5,6,0,0,0}, {1,2,3,5,6,0,0,0}, {0,1,2,3,5,6,0,0},
    {4,5,6,0,0,0,0,0}, {0,4,5,6,0,0,0,0}, {1,4,5,6,0,0,0,0}, {0,1,4,5,6,0,0,0},
    {2,4,5,6,0,0,0,0}, {0,2,4,5,6,0,0,0}, {1,2,4,5,6,0,0,0}, {0,1,2,4,5,6,0,0},
    {3,4,5,6,0,0,0,0}, {0,3,4,5,6,0,0,0}, {1,3,4,5,6,0,0,0}, {0,1,3,4,5,6,0,0},
    {2,3,4,5,6,0,0,0}, {0,2,3,4,5,6,0,0}, {1,2,3,4,5,6,0,0}, {0,1,2,3,4,5,6,0},
    {7,0,0,0,0,0,0,0}, {0,7,0,0,0,0,0,0}, {1,7,0,0,0,0,0,0}, {0,1,7,0,0,0,0,0},
    {2,7,0,0,0,0,0,0}, {0,2,7,0,0,0,0,0}, {1,2,7,0,0,0,0,0}, {0,1,2,7,0,0,0,0},
    {3,7,0,0,0,0,0,0}, {0,3,7,0,0,0,0,0}, {1,3,7,0,0,0,0,0}, {0,1,3,7,0,0,0,0},
    {2,3,7,0,0,0,0,0}, {0,2,3,7,0,0,0,0}, {1,2,3,7,0,0,0,0}, {0,1,2,3,7,0,0,0},
    {4,7,0,0,0,0,0,0}, {0,4,7,0,0,0,0,0}, {1,4,7,0,0,0,0,0}, {0,1,4,7,0,0,0,0},
    {2,4,7,0,0,0,0,0}, {0,2,4,7,0,0,0,0}, {1,2,4,7,0,0,0,0}, {0,1,2,4,7,0,0,0},
    {3,4,7,0,0,0,0,0}, {0,3,4,7,0,0,0,0}, {1,3,4,7,0,0,0,0}, {0,1,3,4,7,0,0,0},
    {2,3,4,7,0,0,0,0}, {0,2,3,4,7,0,0,0}, {1,2,3,4,7,0,0,0}, {0,1,2,3,4,7,0,0},
    {5,7,0,0,0,0,0,0}, {0,5,7,0,0,0,0,0}, {1,5,7,0,0,0,0,0}, {0,1,5,7,0,0,0,0},
    {2,5,7,0,0,0,0,0}, {0,2,5,7,0,0,0,0}, {1,2,5,7,0,0,0,0}, {0,1,2,5,7,0,0,0},
    {3,5,7,0,0,0,0,0}, {0,3,5,7,0,0,0,0}, {1,3,5,7,0,0,0,0}, {0,1,3,5,7,0,0,0},
    {2,3,5,7,0,0,0,0}, {0,2,3,5,7,0,0,0}, {1,2,3,5,7,0,0,0}, {0,1,2,3,5,7,0,0},
    {4,5,7,0,0,0,0,0}, {0,4,5,7,0,0,0,0}, {1,4,5,7,0,0,0,0}, {0,1,4,5,7,0,0,0},
    {2,4,5,7,0,0,0,0}, {0,2,4,5,7,0,0,0}, {1,2,4,5,7,0,0,0}, {0,1,2,4,5,7,0,0},
    {3,4,5,7,0,0,0,0}, {0,3,4,5,7,0,0,0}, {1,3,4,5,7,0,0,0}, {0,1,3,4,5,7,0,0},
    {2,3,4,5,7,0,0,0}, {0,2,3,4,5,7,0,0}, {1,2,3,4,5,7,0,0}, {0,1,2,3,4,5,7,0},
    {6,7,0,0,0,0,0,0}, {0,6,7,0,0,0,0,0}, {1,6,7,0,0,0,0,0}, {0,1,6,7,0,0,0,0},
    {2,6,7,0,0,0,0,0}, {0,2,6,7,0,0,0,0}, {1,2,6,7,0,0,0,0}, {0,1,2,6,7,0,0,0},
    {3,6,7,0,0,0,0,0}, {0,3,6,7,0,0,0,0}, {1,3,6,7,0,0,0,0}, {0,1,3,6,7,0,0,0},
    {2,3,6,7,0,0,0,0}, {0,2,3,6,7,0,0,0}, {1,2,3,6,7,0,0,0}, {0,1,2,3,6,7,0,0},
    {4,6,7,0,0,0,0,0}, {0,4,6,7,0,0,0,0}, {1,4,6,7,0,0,0,0}, {0,1,4,6,7,0,0,0},
    {2,4,6,7,0,0,0,0}, {0,2,4,6,7,0,0,0}, {1,2,4,6,7,0,0,0}, {0,1,2,4,6,7,0,0},
    {3,4,6,7,0,0,0,0}, {0,3,4,6,7,0,0,0}, {1,3,4,6,7,0,0,0}, {0,1,3,4,6,7,0,0},
    {2,3,4,6,7,0,0,0}, {0,2,3,4,6,7,0,0}, {1,2,3,4,6,7,0,0}, {0,1,2,3,4,6,7,0},
    {5,6,7,0,0,0,0,0}, {0,5,6,7,0,0,0,0}, {1,5,6,7,0,0,0,0}, {0,1,5,6,7,0,0,0},
    {2,5,6,7,0,0,0,0}, {0,2,5,6,7,0,0,0}, {1,2,5,6,7,0,0,0}, {0,1,2,5,6,7,0,0},
    {3,5,6,7,0,0,0,0}, {0,3,5,6,7,0,0,0}, {1,3,5,6,7,0,0,0}, {0,1,3,5,6,7,0,0},
    {2,3,5,6,7,0,0,0}, {0,2,3,5,6,7,0,0}, {1,2,3,5,6,7,0,0}, {0,1,2,3,5,6,7,0},
    {4,5,6,7,0,0,0,0}, {0,4,5,6,7,0,0,0}, {1,4,5,6,7,0,0,0}, {0,1,4,5,6,7,0,0},
    {2,4,5,6,7,0,0,0}, {0,2,4,5,6,7,0,0}, {1,2,4,5,6,7,0,0}, {0,1,2,4,5,6,7,0},
    {3,4,5,6,7,0,0,0}, {0,3,4,5,6,7,0,0}, {1,3,4,5,6,7,0,0}, {0,1,3,4,5,6,7,0},
    {2,3,4,5,6,7,0,0}, {0,2,3,4,5,6,7,0}, {1,2,3,4,5,6,7,0}, {0,1,2,3,4,5,6,7},
};

static const uint8_t CJQ_S1_POP8[256] = {
    0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
    1, 2, 2, 3, 2, 3, 3, 4, 2, 3, 3, 4, 3, 4, 4, 5,
    1, 2, 2, 3, 2, 3, 3, 4, 2, 3, 3, 4, 3, 4, 4, 5,
    2, 3, 3, 4, 3, 4, 4, 5, 3, 4, 4, 5, 4, 5, 5, 6,
    1, 2, 2, 3, 2, 3, 3, 4, 2, 3, 3, 4, 3, 4, 4, 5,
    2, 3, 3, 4, 3, 4, 4, 5, 3, 4, 4, 5, 4, 5, 5, 6,
    2, 3, 3, 4, 3, 4, 4, 5, 3, 4, 4, 5, 4, 5, 5, 6,
    3, 4, 4, 5, 4, 5, 5, 6, 4, 5, 5, 6, 5, 6, 6, 7,
    1, 2, 2, 3, 2, 3, 3, 4, 2, 3, 3, 4, 3, 4, 4, 5,
    2, 3, 3, 4, 3, 4, 4, 5, 3, 4, 4, 5, 4, 5, 5, 6,
    2, 3, 3, 4, 3, 4, 4, 5, 3, 4, 4, 5, 4, 5, 5, 6,
    3, 4, 4, 5, 4, 5, 5, 6, 4, 5, 5, 6, 5, 6, 6, 7,
    2, 3, 3, 4, 3, 4, 4, 5, 3, 4, 4, 5, 4, 5, 5, 6,
    3, 4, 4, 5, 4, 5, 5, 6, 4, 5, 5, 6, 5, 6, 6, 7,
    3, 4, 4, 5, 4, 5, 5, 6, 4, 5, 5, 6, 5, 6, 6, 7,
    4, 5, 5, 6, 5, 6, 6, 7, 5, 6, 6, 7, 6, 7, 7, 8,
};
#endif

CJQ_INLINE uint32_t cjq_s1_flatten_bits64(uint64_t bits, uint32_t base_off, uint16_t *out,
                                          uint32_t cnt) {
    if (CJQ_UNLIKELY(bits == 0)) {
        return cnt;
    }
    uint32_t lo = (uint32_t)bits;
    uint32_t hi = (uint32_t)(bits >> 32);
    uint32_t n_lo = (uint32_t)__builtin_popcount(lo);
    uint32_t n_hi = (uint32_t)__builtin_popcount(hi);
    uint16_t *dlo = out + cnt;
    uint16_t *dhi = dlo + n_lo;
#if defined(__aarch64__) || defined(_M_ARM64)
    const uint16x8_t v8 = vdupq_n_u16(8);
    if (lo != 0) {
        uint16x8_t vb = vdupq_n_u16((uint16_t)base_off);
        uint8_t b0 = (uint8_t)lo;
        vst1q_u16(dlo, vaddq_u16(vld1q_u16(CJQ_S1_BIT_LUT16[b0]), vb));
        dlo += CJQ_S1_POP8[b0];
        vb = vaddq_u16(vb, v8);
        uint8_t b1 = (uint8_t)(lo >> 8);
        vst1q_u16(dlo, vaddq_u16(vld1q_u16(CJQ_S1_BIT_LUT16[b1]), vb));
        dlo += CJQ_S1_POP8[b1];
        vb = vaddq_u16(vb, v8);
        uint8_t b2 = (uint8_t)(lo >> 16);
        vst1q_u16(dlo, vaddq_u16(vld1q_u16(CJQ_S1_BIT_LUT16[b2]), vb));
        dlo += CJQ_S1_POP8[b2];
        vb = vaddq_u16(vb, v8);
        uint8_t b3 = (uint8_t)(lo >> 24);
        vst1q_u16(dlo, vaddq_u16(vld1q_u16(CJQ_S1_BIT_LUT16[b3]), vb));
    }
    if (hi != 0) {
        uint16x8_t vb = vdupq_n_u16((uint16_t)(base_off + 32u));
        uint8_t b4 = (uint8_t)hi;
        vst1q_u16(dhi, vaddq_u16(vld1q_u16(CJQ_S1_BIT_LUT16[b4]), vb));
        dhi += CJQ_S1_POP8[b4];
        vb = vaddq_u16(vb, v8);
        uint8_t b5 = (uint8_t)(hi >> 8);
        vst1q_u16(dhi, vaddq_u16(vld1q_u16(CJQ_S1_BIT_LUT16[b5]), vb));
        dhi += CJQ_S1_POP8[b5];
        vb = vaddq_u16(vb, v8);
        uint8_t b6 = (uint8_t)(hi >> 16);
        vst1q_u16(dhi, vaddq_u16(vld1q_u16(CJQ_S1_BIT_LUT16[b6]), vb));
        dhi += CJQ_S1_POP8[b6];
        vb = vaddq_u16(vb, v8);
        uint8_t b7 = (uint8_t)(hi >> 24);
        vst1q_u16(dhi, vaddq_u16(vld1q_u16(CJQ_S1_BIT_LUT16[b7]), vb));
    }
#elif defined(__x86_64__) || defined(_M_X64)
    const __m128i v8 = _mm_set1_epi16(8);
    if (lo != 0) {
        __m128i vb = _mm_set1_epi16((short)(uint16_t)base_off);
        uint8_t b0 = (uint8_t)lo;
        _mm_storeu_si128((__m128i *)(void *)dlo,
                         _mm_add_epi16(_mm_loadu_si128((const __m128i *)(const void *)CJQ_S1_BIT_LUT16[b0]), vb));
        dlo += CJQ_S1_POP8[b0];
        vb = _mm_add_epi16(vb, v8);
        uint8_t b1 = (uint8_t)(lo >> 8);
        _mm_storeu_si128((__m128i *)(void *)dlo,
                         _mm_add_epi16(_mm_loadu_si128((const __m128i *)(const void *)CJQ_S1_BIT_LUT16[b1]), vb));
        dlo += CJQ_S1_POP8[b1];
        vb = _mm_add_epi16(vb, v8);
        uint8_t b2 = (uint8_t)(lo >> 16);
        _mm_storeu_si128((__m128i *)(void *)dlo,
                         _mm_add_epi16(_mm_loadu_si128((const __m128i *)(const void *)CJQ_S1_BIT_LUT16[b2]), vb));
        dlo += CJQ_S1_POP8[b2];
        vb = _mm_add_epi16(vb, v8);
        uint8_t b3 = (uint8_t)(lo >> 24);
        _mm_storeu_si128((__m128i *)(void *)dlo,
                         _mm_add_epi16(_mm_loadu_si128((const __m128i *)(const void *)CJQ_S1_BIT_LUT16[b3]), vb));
    }
    if (hi != 0) {
        __m128i vb = _mm_set1_epi16((short)(uint16_t)(base_off + 32u));
        uint8_t b4 = (uint8_t)hi;
        _mm_storeu_si128((__m128i *)(void *)dhi,
                         _mm_add_epi16(_mm_loadu_si128((const __m128i *)(const void *)CJQ_S1_BIT_LUT16[b4]), vb));
        dhi += CJQ_S1_POP8[b4];
        vb = _mm_add_epi16(vb, v8);
        uint8_t b5 = (uint8_t)(hi >> 8);
        _mm_storeu_si128((__m128i *)(void *)dhi,
                         _mm_add_epi16(_mm_loadu_si128((const __m128i *)(const void *)CJQ_S1_BIT_LUT16[b5]), vb));
        dhi += CJQ_S1_POP8[b5];
        vb = _mm_add_epi16(vb, v8);
        uint8_t b6 = (uint8_t)(hi >> 16);
        _mm_storeu_si128((__m128i *)(void *)dhi,
                         _mm_add_epi16(_mm_loadu_si128((const __m128i *)(const void *)CJQ_S1_BIT_LUT16[b6]), vb));
        dhi += CJQ_S1_POP8[b6];
        vb = _mm_add_epi16(vb, v8);
        uint8_t b7 = (uint8_t)(hi >> 24);
        _mm_storeu_si128((__m128i *)(void *)dhi,
                         _mm_add_epi16(_mm_loadu_si128((const __m128i *)(const void *)CJQ_S1_BIT_LUT16[b7]), vb));
    }
#else
    uint32_t base_hi = base_off + 32u;
    constexpr uint32_t SAFE32 = 1u << 31;
    while (lo != 0) {
        dlo[0] = (uint16_t)(base_off + (uint32_t)__builtin_ctz(lo));
        lo &= lo - 1u;
        dlo[1] = (uint16_t)(base_off + (uint32_t)__builtin_ctz(lo | SAFE32));
        lo &= lo - 1u;
        dlo[2] = (uint16_t)(base_off + (uint32_t)__builtin_ctz(lo | SAFE32));
        lo &= lo - 1u;
        dlo[3] = (uint16_t)(base_off + (uint32_t)__builtin_ctz(lo | SAFE32));
        lo &= lo - 1u;
        dlo += 4;
    }
    while (hi != 0) {
        dhi[0] = (uint16_t)(base_hi + (uint32_t)__builtin_ctz(hi));
        hi &= hi - 1u;
        dhi[1] = (uint16_t)(base_hi + (uint32_t)__builtin_ctz(hi | SAFE32));
        hi &= hi - 1u;
        dhi[2] = (uint16_t)(base_hi + (uint32_t)__builtin_ctz(hi | SAFE32));
        hi &= hi - 1u;
        dhi[3] = (uint16_t)(base_hi + (uint32_t)__builtin_ctz(hi | SAFE32));
        hi &= hi - 1u;
        dhi += 4;
    }
#endif
    return cnt + n_lo + n_hi;
}

CJQ_INLINE uint32_t cjq_s1_emit_slow(uint64_t structural, uint64_t open_quotes,
                                     uint64_t close_quotes, uint64_t str_special,
                                     uint32_t base_off, uint16_t *out_toks, uint32_t cnt,
                                     cjq_s1_state_t *st) {
    bool cur_sp = st->cur_str_special;
    uint32_t open_bit = 0;
    uint64_t m = structural;
    while (m != 0) {
        uint32_t pos = (uint32_t)__builtin_ctzll(m);
        uint64_t bit = 1ULL << pos;
        uint16_t tok = (uint16_t)(base_off + pos);
        if (open_quotes & bit) {
            open_bit = pos;
            cur_sp = false;
        } else if (close_quotes & bit) {
            uint64_t span_mask = (bit - 1ULL) & ~((1ULL << open_bit) - 1ULL);
            if (cur_sp || (str_special & span_mask) != 0) {
                tok |= CJQ_S1_TOK_STR_SPECIAL;
            }
            cur_sp = false;
        }
        out_toks[cnt++] = tok;
        m &= m - 1ULL;
    }
    if (st->prev_in_str != 0) {
        uint64_t tail_mask = ~((1ULL << open_bit) - 1ULL);
        st->cur_str_special = cur_sp || ((str_special & tail_mask) != 0);
    } else {
        st->cur_str_special = false;
    }
    return cnt;
}

CJQ_INLINE uint32_t cjq_s1_process_block64(uint64_t bs_mask, uint64_t quote_mask, uint64_t op_mask,
                                           uint64_t ws_mask, uint64_t ctrl_mask, uint32_t base_off,
                                           uint16_t *out_toks, uint32_t cnt, cjq_s1_state_t *st) {
    uint64_t esc = cjq_find_escaped64(bs_mask, &st->prev_esc);
    uint64_t uq = quote_mask & ~esc;
    uint64_t in_str = cjq_prefix_xor64(uq) ^ st->prev_in_str;
    st->prev_in_str = 0ULL - (in_str >> 63);

    uint64_t not_in_str = ~in_str;
    uint64_t op_out = op_mask & not_in_str;
    uint64_t delim_out = (ws_mask | op_mask | uq) & not_in_str;
    uint64_t prev_is_delim = (delim_out << 1) | st->prev_delim;
    st->prev_delim = delim_out >> 63;

    uint64_t scalar_chars = ~(ws_mask | op_mask | in_str | uq);
    uint64_t scalar_starts = scalar_chars & prev_is_delim;
    uint64_t structural = op_out | uq | scalar_starts;

    uint64_t str_special = (bs_mask | ctrl_mask) & in_str;
    if (CJQ_LIKELY(str_special == 0 && !st->cur_str_special)) {
        return cjq_s1_flatten_bits64(structural, base_off, out_toks, cnt);
    }
    return cjq_s1_emit_slow(structural, uq & in_str, uq & not_in_str, str_special, base_off,
                            out_toks, cnt, st);
}

CJQ_INLINE uint32_t cjq_s1_process_tail(uint64_t bs_mask, uint64_t quote_mask, uint64_t op_mask,
                                        uint64_t ws_mask, uint64_t ctrl_mask, uint32_t base_off,
                                        uint32_t rem, uint16_t *out_toks, uint32_t cnt,
                                        cjq_s1_state_t *st) {
    // Caller guarantees 1 <= rem <= 63 and tail bytes [rem..63] were padded with ' ' (0x20).
    uint64_t valid_mask = (1ULL << rem) - 1ULL;
    bs_mask &= valid_mask;
    quote_mask &= valid_mask;
    op_mask &= valid_mask;
    ws_mask &= valid_mask;
    ctrl_mask &= valid_mask;

    uint64_t tmp_pe = st->prev_esc;
    uint64_t esc = cjq_find_escaped64(bs_mask, &tmp_pe);
    st->prev_esc = ((bs_mask & ~esc) >> (rem - 1u)) & 1ULL;

    uint64_t uq = quote_mask & ~esc;
    uint64_t in_str = cjq_prefix_xor64(uq) ^ st->prev_in_str;
    st->prev_in_str = 0ULL - ((in_str >> (rem - 1u)) & 1ULL);

    uint64_t not_in_str = ~in_str;
    uint64_t op_out = op_mask & not_in_str;
    uint64_t delim_out = (ws_mask | op_mask | uq) & not_in_str;
    uint64_t prev_is_delim = (delim_out << 1) | st->prev_delim;
    st->prev_delim = (delim_out >> (rem - 1u)) & 1ULL;

    uint64_t scalar_chars = ~(ws_mask | op_mask | in_str | uq);
    uint64_t scalar_starts = scalar_chars & prev_is_delim;
    uint64_t structural = (op_out | uq | scalar_starts) & valid_mask;

    uint64_t str_special = (bs_mask | ctrl_mask) & in_str & valid_mask;
    if (CJQ_LIKELY(str_special == 0 && !st->cur_str_special)) {
        return cjq_s1_flatten_bits64(structural, base_off, out_toks, cnt);
    }
    return cjq_s1_emit_slow(structural, uq & in_str & valid_mask, uq & not_in_str & valid_mask,
                            str_special, base_off, out_toks, cnt, st);
}

#if defined(__aarch64__) || defined(_M_ARM64)

CJQ_INLINE void cjq_neon_movemask64_pair(uint8x16_t a0, uint8x16_t a1, uint8x16_t a2, uint8x16_t a3,
                                         uint8x16_t b0, uint8x16_t b1, uint8x16_t b2, uint8x16_t b3,
                                         uint8x16_t bit_mask, uint64_t *out_a, uint64_t *out_b) {
    uint8x16_t as0 = vpaddq_u8(vandq_u8(a0, bit_mask), vandq_u8(a1, bit_mask));
    uint8x16_t as1 = vpaddq_u8(vandq_u8(a2, bit_mask), vandq_u8(a3, bit_mask));
    uint8x16_t bs0 = vpaddq_u8(vandq_u8(b0, bit_mask), vandq_u8(b1, bit_mask));
    uint8x16_t bs1 = vpaddq_u8(vandq_u8(b2, bit_mask), vandq_u8(b3, bit_mask));
    uint8x16_t ab = vpaddq_u8(vpaddq_u8(as0, as1), vpaddq_u8(bs0, bs1));
    uint64x2_t ab64 = vreinterpretq_u64_u8(ab);
    *out_a = vgetq_lane_u64(ab64, 0);
    *out_b = vgetq_lane_u64(ab64, 1);
}

static uint32_t cjq_s1_index_chunk_neon(const char *buf, size_t len, uint16_t *out_toks,
                                        cjq_s1_state_t *st) {
    static const uint8_t bit_mask_arr[16] = {
        0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
        0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
    };
    static const uint8_t lo_tbl_arr[16] = {
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x02, 0x0A, 0x10, 0x04, 0x12, 0x00, 0x00,
    };
    static const uint8_t hi_tbl_arr[16] = {
        0x02, 0x00, 0x05, 0x08, 0x00, 0x10, 0x00, 0x10,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    };
    const uint8x16_t bit_mask = vld1q_u8(bit_mask_arr);
    const uint8x16_t lo_tbl = vld1q_u8(lo_tbl_arr);
    const uint8x16_t hi_tbl = vld1q_u8(hi_tbl_arr);
    const uint8x16_t v_0f = vdupq_n_u8(0x0F);
    const uint8x16_t v_bs = vdupq_n_u8('\\');
    const uint8x16_t v_qt = vdupq_n_u8('"');
    const uint8x16_t v_20 = vdupq_n_u8(0x20);
    const uint8x16_t v_03 = vdupq_n_u8(0x03);
    const uint8x16_t v_1c = vdupq_n_u8(0x1C);

    uint32_t cnt = 0;
    size_t off = 0;

    while (off + 64u <= len) {
        const uint8_t *p = (const uint8_t *)(buf + off);
        uint8x16_t v0 = vld1q_u8(p);
        uint8x16_t v1 = vld1q_u8(p + 16);
        uint8x16_t v2 = vld1q_u8(p + 32);
        uint8x16_t v3 = vld1q_u8(p + 48);

        uint8x16_t cls0 = vandq_u8(vqtbl1q_u8(lo_tbl, vandq_u8(v0, v_0f)),
                                   vqtbl1q_u8(hi_tbl, vshrq_n_u8(v0, 4)));
        uint8x16_t cls1 = vandq_u8(vqtbl1q_u8(lo_tbl, vandq_u8(v1, v_0f)),
                                   vqtbl1q_u8(hi_tbl, vshrq_n_u8(v1, 4)));
        uint8x16_t cls2 = vandq_u8(vqtbl1q_u8(lo_tbl, vandq_u8(v2, v_0f)),
                                   vqtbl1q_u8(hi_tbl, vshrq_n_u8(v2, 4)));
        uint8x16_t cls3 = vandq_u8(vqtbl1q_u8(lo_tbl, vandq_u8(v3, v_0f)),
                                   vqtbl1q_u8(hi_tbl, vshrq_n_u8(v3, 4)));

        uint8x16_t bs0 = vceqq_u8(v0, v_bs);
        uint8x16_t bs1 = vceqq_u8(v1, v_bs);
        uint8x16_t bs2 = vceqq_u8(v2, v_bs);
        uint8x16_t bs3 = vceqq_u8(v3, v_bs);
        uint8x16_t bs_any = vorrq_u8(vorrq_u8(bs0, bs1), vorrq_u8(bs2, bs3));
        uint64_t bs_mask = 0;
        if (CJQ_UNLIKELY(vmaxvq_u32(vreinterpretq_u32_u8(bs_any)) != 0u)) {
            bs_mask = cjq_neon_movemask64(bs0, bs1, bs2, bs3);
        }

        uint64_t quote_mask = 0;
        uint64_t ctrl_mask = 0;
        cjq_neon_movemask64_pair(vceqq_u8(v0, v_qt), vceqq_u8(v1, v_qt), vceqq_u8(v2, v_qt),
                                 vceqq_u8(v3, v_qt), vcltq_u8(v0, v_20), vcltq_u8(v1, v_20),
                                 vcltq_u8(v2, v_20), vcltq_u8(v3, v_20), bit_mask, &quote_mask,
                                 &ctrl_mask);

        uint64_t op_mask = 0;
        uint64_t ws_mask = 0;
        cjq_neon_movemask64_pair(vtstq_u8(cls0, v_1c), vtstq_u8(cls1, v_1c), vtstq_u8(cls2, v_1c),
                                 vtstq_u8(cls3, v_1c), vtstq_u8(cls0, v_03), vtstq_u8(cls1, v_03),
                                 vtstq_u8(cls2, v_03), vtstq_u8(cls3, v_03), bit_mask, &op_mask,
                                 &ws_mask);

        cnt = cjq_s1_process_block64(bs_mask, quote_mask, op_mask, ws_mask, ctrl_mask,
                                     (uint32_t)off, out_toks, cnt, st);
        off += 64u;
    }

    if (off < len) {
        uint32_t rem = (uint32_t)(len - off);
        uint8_t tail[64];
        memcpy(tail, buf + off, rem);
        memset(tail + rem, ' ', 64u - rem);

        uint8x16_t v0 = vld1q_u8(tail);
        uint8x16_t v1 = vld1q_u8(tail + 16);
        uint8x16_t v2 = vld1q_u8(tail + 32);
        uint8x16_t v3 = vld1q_u8(tail + 48);

        uint8x16_t cls0 = vandq_u8(vqtbl1q_u8(lo_tbl, vandq_u8(v0, v_0f)),
                                   vqtbl1q_u8(hi_tbl, vshrq_n_u8(v0, 4)));
        uint8x16_t cls1 = vandq_u8(vqtbl1q_u8(lo_tbl, vandq_u8(v1, v_0f)),
                                   vqtbl1q_u8(hi_tbl, vshrq_n_u8(v1, 4)));
        uint8x16_t cls2 = vandq_u8(vqtbl1q_u8(lo_tbl, vandq_u8(v2, v_0f)),
                                   vqtbl1q_u8(hi_tbl, vshrq_n_u8(v2, 4)));
        uint8x16_t cls3 = vandq_u8(vqtbl1q_u8(lo_tbl, vandq_u8(v3, v_0f)),
                                   vqtbl1q_u8(hi_tbl, vshrq_n_u8(v3, 4)));

        uint8x16_t bs0 = vceqq_u8(v0, v_bs);
        uint8x16_t bs1 = vceqq_u8(v1, v_bs);
        uint8x16_t bs2 = vceqq_u8(v2, v_bs);
        uint8x16_t bs3 = vceqq_u8(v3, v_bs);
        uint8x16_t bs_any = vorrq_u8(vorrq_u8(bs0, bs1), vorrq_u8(bs2, bs3));
        uint64_t bs_mask = 0;
        if (CJQ_UNLIKELY(vmaxvq_u32(vreinterpretq_u32_u8(bs_any)) != 0u)) {
            bs_mask = cjq_neon_movemask64(bs0, bs1, bs2, bs3);
        }

        uint64_t quote_mask = 0;
        uint64_t ctrl_mask = 0;
        cjq_neon_movemask64_pair(vceqq_u8(v0, v_qt), vceqq_u8(v1, v_qt), vceqq_u8(v2, v_qt),
                                 vceqq_u8(v3, v_qt), vcltq_u8(v0, v_20), vcltq_u8(v1, v_20),
                                 vcltq_u8(v2, v_20), vcltq_u8(v3, v_20), bit_mask, &quote_mask,
                                 &ctrl_mask);

        uint64_t op_mask = 0;
        uint64_t ws_mask = 0;
        cjq_neon_movemask64_pair(vtstq_u8(cls0, v_1c), vtstq_u8(cls1, v_1c), vtstq_u8(cls2, v_1c),
                                 vtstq_u8(cls3, v_1c), vtstq_u8(cls0, v_03), vtstq_u8(cls1, v_03),
                                 vtstq_u8(cls2, v_03), vtstq_u8(cls3, v_03), bit_mask, &op_mask,
                                 &ws_mask);

        cnt = cjq_s1_process_tail(bs_mask, quote_mask, op_mask, ws_mask, ctrl_mask, (uint32_t)off,
                                  rem, out_toks, cnt, st);
    }

    return cnt;
}

#elif defined(__x86_64__) || defined(_M_X64)

#if defined(CJQ_X86_DISPATCH)
static void cjq_s1_classify_sse2(const char *p, uint64_t *bs_mask, uint64_t *quote_mask,
                                 uint64_t *op_mask, uint64_t *ws_mask, uint64_t *ctrl_mask) {
    __m128i v0 = _mm_loadu_si128((const __m128i *)(const void *)p);
    __m128i v1 = _mm_loadu_si128((const __m128i *)(const void *)(p + 16));
    __m128i v2 = _mm_loadu_si128((const __m128i *)(const void *)(p + 32));
    __m128i v3 = _mm_loadu_si128((const __m128i *)(const void *)(p + 48));

    const __m128i v_bs = _mm_set1_epi8('\\');
    const __m128i v_qt = _mm_set1_epi8('"');
    const __m128i v_20 = _mm_set1_epi8(0x20);
    const __m128i v_op = _mm_set1_epi8(0x7B);
    const __m128i v_cl = _mm_set1_epi8(0x7D);
    const __m128i v_cm = _mm_set1_epi8(',');
    const __m128i v_co = _mm_set1_epi8(':');
    const __m128i v_tb = _mm_set1_epi8('\t');
    const __m128i v_nl = _mm_set1_epi8('\n');
    const __m128i v_cr = _mm_set1_epi8('\r');
    const __m128i v_00 = _mm_setzero_si128();
    const __m128i v_1f = _mm_set1_epi8(0x1F);

#define CJQ_S1_X86_M64(e0, e1, e2, e3)                                                             \
    ((uint64_t)(uint16_t)_mm_movemask_epi8(e0) | ((uint64_t)(uint16_t)_mm_movemask_epi8(e1) << 16) | \
     ((uint64_t)(uint16_t)_mm_movemask_epi8(e2) << 32) |                                           \
     ((uint64_t)(uint16_t)_mm_movemask_epi8(e3) << 48))

    *bs_mask = CJQ_S1_X86_M64(_mm_cmpeq_epi8(v0, v_bs), _mm_cmpeq_epi8(v1, v_bs),
                              _mm_cmpeq_epi8(v2, v_bs), _mm_cmpeq_epi8(v3, v_bs));
    *quote_mask = CJQ_S1_X86_M64(_mm_cmpeq_epi8(v0, v_qt), _mm_cmpeq_epi8(v1, v_qt),
                                 _mm_cmpeq_epi8(v2, v_qt), _mm_cmpeq_epi8(v3, v_qt));

    __m128i o0 = _mm_or_si128(v0, v_20);
    __m128i o1 = _mm_or_si128(v1, v_20);
    __m128i o2 = _mm_or_si128(v2, v_20);
    __m128i o3 = _mm_or_si128(v3, v_20);
    __m128i op0 = _mm_or_si128(_mm_or_si128(_mm_cmpeq_epi8(o0, v_op), _mm_cmpeq_epi8(o0, v_cl)),
                               _mm_or_si128(_mm_cmpeq_epi8(v0, v_cm), _mm_cmpeq_epi8(v0, v_co)));
    __m128i op1 = _mm_or_si128(_mm_or_si128(_mm_cmpeq_epi8(o1, v_op), _mm_cmpeq_epi8(o1, v_cl)),
                               _mm_or_si128(_mm_cmpeq_epi8(v1, v_cm), _mm_cmpeq_epi8(v1, v_co)));
    __m128i op2 = _mm_or_si128(_mm_or_si128(_mm_cmpeq_epi8(o2, v_op), _mm_cmpeq_epi8(o2, v_cl)),
                               _mm_or_si128(_mm_cmpeq_epi8(v2, v_cm), _mm_cmpeq_epi8(v2, v_co)));
    __m128i op3 = _mm_or_si128(_mm_or_si128(_mm_cmpeq_epi8(o3, v_op), _mm_cmpeq_epi8(o3, v_cl)),
                               _mm_or_si128(_mm_cmpeq_epi8(v3, v_cm), _mm_cmpeq_epi8(v3, v_co)));
    *op_mask = CJQ_S1_X86_M64(op0, op1, op2, op3);

    __m128i ws0 = _mm_or_si128(_mm_or_si128(_mm_cmpeq_epi8(v0, v_20), _mm_cmpeq_epi8(v0, v_tb)),
                               _mm_or_si128(_mm_cmpeq_epi8(v0, v_nl), _mm_cmpeq_epi8(v0, v_cr)));
    __m128i ws1 = _mm_or_si128(_mm_or_si128(_mm_cmpeq_epi8(v1, v_20), _mm_cmpeq_epi8(v1, v_tb)),
                               _mm_or_si128(_mm_cmpeq_epi8(v1, v_nl), _mm_cmpeq_epi8(v1, v_cr)));
    __m128i ws2 = _mm_or_si128(_mm_or_si128(_mm_cmpeq_epi8(v2, v_20), _mm_cmpeq_epi8(v2, v_tb)),
                               _mm_or_si128(_mm_cmpeq_epi8(v2, v_nl), _mm_cmpeq_epi8(v2, v_cr)));
    __m128i ws3 = _mm_or_si128(_mm_or_si128(_mm_cmpeq_epi8(v3, v_20), _mm_cmpeq_epi8(v3, v_tb)),
                               _mm_or_si128(_mm_cmpeq_epi8(v3, v_nl), _mm_cmpeq_epi8(v3, v_cr)));
    *ws_mask = CJQ_S1_X86_M64(ws0, ws1, ws2, ws3);

    *ctrl_mask = CJQ_S1_X86_M64(_mm_cmpeq_epi8(_mm_subs_epu8(v0, v_1f), v_00),
                                _mm_cmpeq_epi8(_mm_subs_epu8(v1, v_1f), v_00),
                                _mm_cmpeq_epi8(_mm_subs_epu8(v2, v_1f), v_00),
                                _mm_cmpeq_epi8(_mm_subs_epu8(v3, v_1f), v_00));
#undef CJQ_S1_X86_M64
}

static uint32_t cjq_s1_index_chunk_sse2(const char *buf, size_t len, uint16_t *out_toks,
                                        cjq_s1_state_t *st) {
    uint32_t cnt = 0;
    size_t off = 0;
    while (off + 64u <= len) {
        uint64_t bs_mask = 0, quote_mask = 0, op_mask = 0, ws_mask = 0, ctrl_mask = 0;
        cjq_s1_classify_sse2(buf + off, &bs_mask, &quote_mask, &op_mask, &ws_mask, &ctrl_mask);
        cnt = cjq_s1_process_block64(bs_mask, quote_mask, op_mask, ws_mask, ctrl_mask,
                                     (uint32_t)off, out_toks, cnt, st);
        off += 64u;
    }
    if (off < len) {
        uint32_t rem = (uint32_t)(len - off);
        char tail[64];
        memcpy(tail, buf + off, rem);
        memset(tail + rem, ' ', 64u - rem);
        uint64_t bs_mask = 0, quote_mask = 0, op_mask = 0, ws_mask = 0, ctrl_mask = 0;
        cjq_s1_classify_sse2(tail, &bs_mask, &quote_mask, &op_mask, &ws_mask, &ctrl_mask);
        cnt = cjq_s1_process_tail(bs_mask, quote_mask, op_mask, ws_mask, ctrl_mask, (uint32_t)off,
                                  rem, out_toks, cnt, st);
    }
    return cnt;
}
#endif

#if defined(CJQ_X86_DISPATCH) || defined(CJQ_X86_STATIC_AVX2)
CJQ_TARGET_AVX2 static uint32_t cjq_s1_index_chunk_avx2(const char *buf, size_t len,
                                                        uint16_t *out_toks, cjq_s1_state_t *st) {
    const __m256i lo_tbl = _mm256_setr_epi8(
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x0A, 0x10, 0x04, 0x12, 0x00,
        0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x0A, 0x10, 0x04, 0x12,
        0x00, 0x00);
    const __m256i hi_tbl = _mm256_setr_epi8(
        0x02, 0x00, 0x05, 0x08, 0x00, 0x10, 0x00, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x02, 0x00, 0x05, 0x08, 0x00, 0x10, 0x00, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00);
    const __m256i v_0f = _mm256_set1_epi8(0x0F);
    const __m256i v_bs = _mm256_set1_epi8('\\');
    const __m256i v_qt = _mm256_set1_epi8('"');
    const __m256i v_00 = _mm256_setzero_si256();
    const __m256i v_03 = _mm256_set1_epi8(0x03);
    const __m256i v_1f = _mm256_set1_epi8(0x1F);

#define CJQ_S1_AVX2_M64(e0, e1)                                                                    \
    ((uint64_t)(uint32_t)_mm256_movemask_epi8(e0) |                                                \
     ((uint64_t)(uint32_t)_mm256_movemask_epi8(e1) << 32))

    uint32_t cnt = 0;
    size_t off = 0;
    while (off + 64u <= len) {
        __m256i v0 = _mm256_loadu_si256((const __m256i *)(const void *)(buf + off));
        __m256i v1 = _mm256_loadu_si256((const __m256i *)(const void *)(buf + off + 32));

        __m256i cls0 = _mm256_and_si256(
            _mm256_shuffle_epi8(lo_tbl, _mm256_and_si256(v0, v_0f)),
            _mm256_shuffle_epi8(hi_tbl, _mm256_and_si256(_mm256_srli_epi16(v0, 4), v_0f)));
        __m256i cls1 = _mm256_and_si256(
            _mm256_shuffle_epi8(lo_tbl, _mm256_and_si256(v1, v_0f)),
            _mm256_shuffle_epi8(hi_tbl, _mm256_and_si256(_mm256_srli_epi16(v1, 4), v_0f)));

        uint64_t bs_mask =
            CJQ_S1_AVX2_M64(_mm256_cmpeq_epi8(v0, v_bs), _mm256_cmpeq_epi8(v1, v_bs));
        uint64_t quote_mask =
            CJQ_S1_AVX2_M64(_mm256_cmpeq_epi8(v0, v_qt), _mm256_cmpeq_epi8(v1, v_qt));
        uint64_t op_mask =
            CJQ_S1_AVX2_M64(_mm256_cmpgt_epi8(cls0, v_03), _mm256_cmpgt_epi8(cls1, v_03));
        uint64_t ws_or_op =
            CJQ_S1_AVX2_M64(_mm256_cmpgt_epi8(cls0, v_00), _mm256_cmpgt_epi8(cls1, v_00));
        uint64_t ws_mask = ws_or_op & ~op_mask;
        uint64_t ctrl_mask =
            CJQ_S1_AVX2_M64(_mm256_cmpeq_epi8(_mm256_subs_epu8(v0, v_1f), v_00),
                            _mm256_cmpeq_epi8(_mm256_subs_epu8(v1, v_1f), v_00));

        cnt = cjq_s1_process_block64(bs_mask, quote_mask, op_mask, ws_mask, ctrl_mask,
                                     (uint32_t)off, out_toks, cnt, st);
        off += 64u;
    }

    if (off < len) {
        uint32_t rem = (uint32_t)(len - off);
        char tail[64];
        memcpy(tail, buf + off, rem);
        memset(tail + rem, ' ', 64u - rem);

        __m256i v0 = _mm256_loadu_si256((const __m256i *)(const void *)tail);
        __m256i v1 = _mm256_loadu_si256((const __m256i *)(const void *)(tail + 32));

        __m256i cls0 = _mm256_and_si256(
            _mm256_shuffle_epi8(lo_tbl, _mm256_and_si256(v0, v_0f)),
            _mm256_shuffle_epi8(hi_tbl, _mm256_and_si256(_mm256_srli_epi16(v0, 4), v_0f)));
        __m256i cls1 = _mm256_and_si256(
            _mm256_shuffle_epi8(lo_tbl, _mm256_and_si256(v1, v_0f)),
            _mm256_shuffle_epi8(hi_tbl, _mm256_and_si256(_mm256_srli_epi16(v1, 4), v_0f)));

        uint64_t bs_mask =
            CJQ_S1_AVX2_M64(_mm256_cmpeq_epi8(v0, v_bs), _mm256_cmpeq_epi8(v1, v_bs));
        uint64_t quote_mask =
            CJQ_S1_AVX2_M64(_mm256_cmpeq_epi8(v0, v_qt), _mm256_cmpeq_epi8(v1, v_qt));
        uint64_t op_mask =
            CJQ_S1_AVX2_M64(_mm256_cmpgt_epi8(cls0, v_03), _mm256_cmpgt_epi8(cls1, v_03));
        uint64_t ws_or_op =
            CJQ_S1_AVX2_M64(_mm256_cmpgt_epi8(cls0, v_00), _mm256_cmpgt_epi8(cls1, v_00));
        uint64_t ws_mask = ws_or_op & ~op_mask;
        uint64_t ctrl_mask =
            CJQ_S1_AVX2_M64(_mm256_cmpeq_epi8(_mm256_subs_epu8(v0, v_1f), v_00),
                            _mm256_cmpeq_epi8(_mm256_subs_epu8(v1, v_1f), v_00));

        cnt = cjq_s1_process_tail(bs_mask, quote_mask, op_mask, ws_mask, ctrl_mask, (uint32_t)off,
                                  rem, out_toks, cnt, st);
    }
#undef CJQ_S1_AVX2_M64
    return cnt;
}
#endif

#if defined(CJQ_X86_DISPATCH) || defined(CJQ_X86_STATIC_AVX512)
CJQ_TARGET_AVX512 static uint32_t cjq_s1_index_chunk_avx512(const char *buf, size_t len,
                                                            uint16_t *out_toks,
                                                            cjq_s1_state_t *st) {
    const __m128i lo128 = _mm_setr_epi8(0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02,
                                        0x0A, 0x10, 0x04, 0x12, 0x00, 0x00);
    const __m128i hi128 = _mm_setr_epi8(0x02, 0x00, 0x05, 0x08, 0x00, 0x10, 0x00, 0x10, 0x00, 0x00,
                                        0x00, 0x00, 0x00, 0x00, 0x00, 0x00);
    const __m512i lo_tbl = _mm512_broadcast_i32x4(lo128);
    const __m512i hi_tbl = _mm512_broadcast_i32x4(hi128);
    const __m512i v_0f = _mm512_set1_epi8(0x0F);
    const __m512i v_bs = _mm512_set1_epi8('\\');
    const __m512i v_qt = _mm512_set1_epi8('"');
    const __m512i v_00 = _mm512_setzero_si512();
    const __m512i v_03 = _mm512_set1_epi8(0x03);
    const __m512i v_20 = _mm512_set1_epi8(0x20);

    uint32_t cnt = 0;
    size_t off = 0;
    while (off + 64u <= len) {
        __m512i v = _mm512_loadu_si512((const void *)(buf + off));
        __m512i cls = _mm512_and_si512(
            _mm512_shuffle_epi8(lo_tbl, _mm512_and_si512(v, v_0f)),
            _mm512_shuffle_epi8(hi_tbl, _mm512_and_si512(_mm512_srli_epi16(v, 4), v_0f)));
        uint64_t bs_mask = (uint64_t)_mm512_cmpeq_epi8_mask(v, v_bs);
        uint64_t quote_mask = (uint64_t)_mm512_cmpeq_epi8_mask(v, v_qt);
        uint64_t op_mask = (uint64_t)_mm512_cmpgt_epi8_mask(cls, v_03);
        uint64_t ws_mask = ((uint64_t)_mm512_cmpgt_epi8_mask(cls, v_00)) & ~op_mask;
        uint64_t ctrl_mask = (uint64_t)_mm512_cmplt_epu8_mask(v, v_20);

        cnt = cjq_s1_process_block64(bs_mask, quote_mask, op_mask, ws_mask, ctrl_mask,
                                     (uint32_t)off, out_toks, cnt, st);
        off += 64u;
    }

    if (off < len) {
        uint32_t rem = (uint32_t)(len - off);
        char tail[64];
        memcpy(tail, buf + off, rem);
        memset(tail + rem, ' ', 64u - rem);

        __m512i v = _mm512_loadu_si512((const void *)tail);
        __m512i cls = _mm512_and_si512(
            _mm512_shuffle_epi8(lo_tbl, _mm512_and_si512(v, v_0f)),
            _mm512_shuffle_epi8(hi_tbl, _mm512_and_si512(_mm512_srli_epi16(v, 4), v_0f)));
        uint64_t bs_mask = (uint64_t)_mm512_cmpeq_epi8_mask(v, v_bs);
        uint64_t quote_mask = (uint64_t)_mm512_cmpeq_epi8_mask(v, v_qt);
        uint64_t op_mask = (uint64_t)_mm512_cmpgt_epi8_mask(cls, v_03);
        uint64_t ws_mask = ((uint64_t)_mm512_cmpgt_epi8_mask(cls, v_00)) & ~op_mask;
        uint64_t ctrl_mask = (uint64_t)_mm512_cmplt_epu8_mask(v, v_20);

        cnt = cjq_s1_process_tail(bs_mask, quote_mask, op_mask, ws_mask, ctrl_mask, (uint32_t)off,
                                  rem, out_toks, cnt, st);
    }
    return cnt;
}
#endif

#else

static void cjq_s1_classify_scalar(const char *p, uint32_t n, uint64_t *bs_mask,
                                   uint64_t *quote_mask, uint64_t *op_mask, uint64_t *ws_mask,
                                   uint64_t *ctrl_mask) {
    uint64_t bs = 0, qt = 0, op = 0, ws = 0, ct = 0;
    for (uint32_t i = 0; i < n; ++i) {
        uint8_t c = (uint8_t)p[i];
        uint64_t bit = 1ULL << i;
        if (c == '\\') {
            bs |= bit;
        } else if (c == '"') {
            qt |= bit;
        } else if (c == '{' || c == '}' || c == '[' || c == ']' || c == ':' || c == ',') {
            op |= bit;
        } else if (cjq_is_ws_u8(c)) {
            ws |= bit;
        }
        if (c < 0x20u) {
            ct |= bit;
        }
    }
    *bs_mask = bs;
    *quote_mask = qt;
    *op_mask = op;
    *ws_mask = ws;
    *ctrl_mask = ct;
}

static uint32_t cjq_s1_index_chunk_scalar(const char *buf, size_t len, uint16_t *out_toks,
                                          cjq_s1_state_t *st) {
    uint32_t cnt = 0;
    size_t off = 0;
    while (off + 64u <= len) {
        uint64_t bs_mask = 0, quote_mask = 0, op_mask = 0, ws_mask = 0, ctrl_mask = 0;
        cjq_s1_classify_scalar(buf + off, 64u, &bs_mask, &quote_mask, &op_mask, &ws_mask,
                               &ctrl_mask);
        cnt = cjq_s1_process_block64(bs_mask, quote_mask, op_mask, ws_mask, ctrl_mask,
                                     (uint32_t)off, out_toks, cnt, st);
        off += 64u;
    }
    if (off < len) {
        uint32_t rem = (uint32_t)(len - off);
        uint64_t bs_mask = 0, quote_mask = 0, op_mask = 0, ws_mask = 0, ctrl_mask = 0;
        cjq_s1_classify_scalar(buf + off, rem, &bs_mask, &quote_mask, &op_mask, &ws_mask,
                               &ctrl_mask);
        cnt = cjq_s1_process_tail(bs_mask, quote_mask, op_mask, ws_mask, ctrl_mask, (uint32_t)off,
                                  rem, out_toks, cnt, st);
    }
    return cnt;
}

#endif

uint32_t cjq_simd_index_chunk(const char *buf, size_t len, uint16_t *out_toks, cjq_s1_state_t *st) {
    if (len == 0) {
        return 0;
    }
#if defined(__aarch64__) || defined(_M_ARM64)
    return cjq_s1_index_chunk_neon(buf, len, out_toks, st);
#elif defined(__x86_64__) || defined(_M_X64)
#if defined(CJQ_X86_STATIC_AVX512)
    return cjq_s1_index_chunk_avx512(buf, len, out_toks, st);
#elif defined(CJQ_X86_STATIC_AVX2)
    return cjq_s1_index_chunk_avx2(buf, len, out_toks, st);
#else
    uint32_t caps = cjq_x86_detect_caps();
    if ((caps & CJQ_X86_AVX512BW) != 0u) {
        return cjq_s1_index_chunk_avx512(buf, len, out_toks, st);
    }
    if ((caps & CJQ_X86_AVX2) != 0u) {
        return cjq_s1_index_chunk_avx2(buf, len, out_toks, st);
    }
    return cjq_s1_index_chunk_sse2(buf, len, out_toks, st);
#endif
#else
    return cjq_s1_index_chunk_scalar(buf, len, out_toks, st);
#endif
}
