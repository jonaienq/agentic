#include "common.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__aarch64__) && (!defined(__BYTE_ORDER__) || __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
#define AG_COMMON_USE_NEON 1
#include <arm_neon.h>
#elif defined(__x86_64__)
#define AG_COMMON_USE_X86 1
#include <immintrin.h>
#endif

void ag_arena_init(ag_arena_t *a, size_t block_size) {
    a->head = nullptr;
    a->default_block_size = block_size < 4096 ? 4096 : block_size;
}

void ag_arena_destroy(ag_arena_t *a) {
    ag_arena_block_t *b = a->head;
    while (b != nullptr) {
        ag_arena_block_t *prev = b->prev;
        free(b);
        b = prev;
    }
    a->head = nullptr;
}

void *ag_arena_alloc_aligned(ag_arena_t *a, size_t size, size_t align) {
    if (align < 8) {
        align = 8;
    }
    ag_arena_block_t *b = a->head;
    size_t aligned_used = 0;
    if (b != nullptr) {
        aligned_used = (b->used + (align - 1)) & ~(align - 1);
    }
    size_t end_off = 0;
    if (b == nullptr || ckd_add(&end_off, aligned_used, size) || end_off > b->cap) {
        size_t need = 0;
        if (ckd_add(&need, size, align)) {
            return nullptr;
        }
        size_t cap = a->default_block_size;
        if (need > cap) {
            size_t rounded = 0;
            if (ckd_add(&rounded, need, (size_t)AG_PAGE_SIZE - 1)) {
                return nullptr;
            }
            cap = rounded & ~((size_t)AG_PAGE_SIZE - 1);
        }
        size_t alloc_sz = 0;
        if (ckd_add(&alloc_sz, sizeof(ag_arena_block_t), cap)) {
            return nullptr;
        }
        ag_arena_block_t *nb = (ag_arena_block_t *)malloc(alloc_sz);
        if (AG_UNLIKELY(nb == nullptr)) {
            return nullptr;
        }
        nb->prev = b;
        nb->cap = cap;
        nb->used = 0;
        a->head = nb;
        b = nb;
        aligned_used = 0;
        end_off = size;
    }
    void *ptr = b->data + aligned_used;
    b->used = end_off;
    return ptr;
}

void *ag_arena_alloc(ag_arena_t *a, size_t size) {
    return ag_arena_alloc_aligned(a, size, 8);
}

char *ag_arena_strndup(ag_arena_t *a, const char *s, size_t len) {
    size_t alloc_len = 0;
    if (ckd_add(&alloc_len, len, (size_t)1u)) {
        return nullptr;
    }
    char *dst = (char *)ag_arena_alloc_aligned(a, alloc_len, 1);
    if (AG_UNLIKELY(dst == nullptr)) {
        return nullptr;
    }
    if (len > 0) {
        memcpy(dst, s, len);
    }
    dst[len] = '\0';
    return dst;
}

bool ag_buf_reserve(ag_buf_t *b, size_t extra) {
    size_t need = 0;
    if (ckd_add(&need, b->len, extra) || ckd_add(&need, need, 1)) {
        return false;
    }
    if (b->data != nullptr && need <= b->cap) {
        return true;
    }
    size_t ncap = b->cap == 0 ? 256 : b->cap;
    while (ncap < need) {
        size_t doubled = 0;
        if (ckd_mul(&doubled, ncap, 2)) {
            ncap = need;
            break;
        }
        ncap = doubled;
    }
    char *nd = (char *)realloc(b->data, ncap);
    if (AG_UNLIKELY(nd == nullptr)) {
        return false;
    }
    b->data = nd;
    b->cap = ncap;
    return true;
}

bool ag_buf_append(ag_buf_t *b, const char *s, size_t n) {
    if (n == 0) {
        return true;
    }
    if (!ag_buf_reserve(b, n)) {
        return false;
    }
    memcpy(b->data + b->len, s, n);
    b->len += n;
    b->data[b->len] = '\0';
    return true;
}

bool ag_buf_append_ch(ag_buf_t *b, char c) {
    if (!ag_buf_reserve(b, 1)) {
        return false;
    }
    b->data[b->len++] = c;
    b->data[b->len] = '\0';
    return true;
}

bool ag_buf_append_str(ag_buf_t *b, const char *s) {
    return ag_buf_append(b, s, strlen(s));
}

bool ag_buf_append_u64(ag_buf_t *b, uint64_t v) {
    char tmp[32];
    char *p = tmp + sizeof(tmp);
    do {
        *--p = (char)('0' + (v % 10));
        v /= 10;
    } while (v != 0);
    return ag_buf_append(b, p, (size_t)(tmp + sizeof(tmp) - p));
}

bool ag_buf_append_i64(ag_buf_t *b, int64_t v) {
    if (v < 0) {
        if (!ag_buf_append_ch(b, '-')) {
            return false;
        }
        uint64_t uv = (uint64_t)(-(v + 1)) + 1ULL;
        return ag_buf_append_u64(b, uv);
    }
    return ag_buf_append_u64(b, (uint64_t)v);
}

bool ag_buf_append_json_str(ag_buf_t *b, const char *s, size_t len) {
    if (!ag_buf_append_ch(b, '"')) {
        return false;
    }
    static const char hex[] = "0123456789abcdef";
    size_t start = 0;
    for (size_t i = 0; i < len; ++i) {
        unsigned char c = (unsigned char)s[i];
        if (c == '"' || c == '\\' || c < 0x20 || c == 0x7f) {
            if (i > start && !ag_buf_append(b, s + start, i - start)) {
                return false;
            }
            if (c == '"') {
                if (!ag_buf_append(b, "\\\"", 2)) return false;
            } else if (c == '\\') {
                if (!ag_buf_append(b, "\\\\", 2)) return false;
            } else if (c == '\b') {
                if (!ag_buf_append(b, "\\b", 2)) return false;
            } else if (c == '\f') {
                if (!ag_buf_append(b, "\\f", 2)) return false;
            } else if (c == '\n') {
                if (!ag_buf_append(b, "\\n", 2)) return false;
            } else if (c == '\r') {
                if (!ag_buf_append(b, "\\r", 2)) return false;
            } else if (c == '\t') {
                if (!ag_buf_append(b, "\\t", 2)) return false;
            } else {
                char esc[6] = {'\\', 'u', '0', '0', hex[c >> 4], hex[c & 0xf]};
                if (!ag_buf_append(b, esc, 6)) return false;
            }
            start = i + 1;
        }
    }
    if (len > start && !ag_buf_append(b, s + start, len - start)) {
        return false;
    }
    return ag_buf_append_ch(b, '"');
}

bool ag_read_all_fd(int fd, ag_buf_t *out) {
    struct stat st;
    if (fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0) {
        (void)ag_buf_reserve(out, (size_t)st.st_size);
    }
    char chunk[65536];
    for (;;) {
        ssize_t n = read(fd, chunk, sizeof(chunk));
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) break;
        if (!ag_buf_append(out, chunk, (size_t)n)) {
            return false;
        }
    }
    if (out->data == nullptr) {
        if (!ag_buf_reserve(out, 1)) return false;
        out->data[0] = '\0';
    }
    return true;
}

bool ag_read_file(const char *path, ag_buf_t *out) {
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return false;
    }
    bool ok = ag_read_all_fd(fd, out);
    int saved = errno;
    close(fd);
    errno = saved;
    return ok;
}

bool ag_write_all_fd(int fd, const char *data, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t n = write(fd, data + off, len - off);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        off += (size_t)n;
    }
    return true;
}

bool ag_glob_match(const char *pat, size_t plen, const char *str, size_t slen) {
    size_t pi = 0, si = 0;
    size_t star_pi = SIZE_MAX, star_si = 0;
    while (si < slen) {
        if (pi < plen && pat[pi] == '*') {
            star_pi = pi++;
            star_si = si;
        } else if (pi < plen && pat[pi] == '?') {
            pi++;
            si++;
        } else if (pi < plen && pat[pi] == '[') {
            size_t q = pi + 1;
            bool neg = false;
            if (q < plen && (pat[q] == '!' || pat[q] == '^')) {
                neg = true;
                q++;
            }
            bool matched = false;
            unsigned char ch = (unsigned char)str[si];
            size_t start = q;
            while (q < plen && (pat[q] != ']' || q == start)) {
                unsigned char c1 = (unsigned char)pat[q];
                if (q + 2 < plen && pat[q + 1] == '-' && pat[q + 2] != ']') {
                    unsigned char c2 = (unsigned char)pat[q + 2];
                    if (ch >= c1 && ch <= c2) matched = true;
                    q += 3;
                } else {
                    if (ch == c1) matched = true;
                    q++;
                }
            }
            if (q < plen && pat[q] == ']') {
                if (neg) matched = !matched;
                if (matched) {
                    pi = q + 1;
                    si++;
                    continue;
                }
            } else if (pat[pi] == str[si]) {
                pi++;
                si++;
                continue;
            }
            if (star_pi != SIZE_MAX) {
                pi = star_pi + 1;
                si = ++star_si;
            } else {
                return false;
            }
        } else if (pi < plen && pat[pi] == str[si]) {
            pi++;
            si++;
        } else if (star_pi != SIZE_MAX) {
            pi = star_pi + 1;
            si = ++star_si;
        } else {
            return false;
        }
    }
    while (pi < plen && pat[pi] == '*') {
        pi++;
    }
    return pi == plen;
}

#if defined(AG_COMMON_USE_NEON)

AG_INLINE uint64_t ag_neon_movemask_64(uint8x16_t m) {
    uint8x8_t narrowed = vshrn_n_u16(vreinterpretq_u16_u8(m), 4);
    return vget_lane_u64(vreinterpret_u64_u8(narrowed), 0) & 0x8888888888888888ULL;
}

const char *ag_simd_memchr(const char *buf, uint8_t needle, size_t len) {
    if (len == 0) {
        return nullptr;
    }
    const uint8_t *p = (const uint8_t *)buf;
    size_t i = 0;
    if (len >= 16) {
        uint8x16_t vn = vdupq_n_u8(needle);
        for (; i + 64 <= len; i += 64) {
            uint8x16_t e0 = vceqq_u8(vld1q_u8(p + i), vn);
            uint8x16_t e1 = vceqq_u8(vld1q_u8(p + i + 16), vn);
            uint8x16_t e2 = vceqq_u8(vld1q_u8(p + i + 32), vn);
            uint8x16_t e3 = vceqq_u8(vld1q_u8(p + i + 48), vn);
            uint8x16_t any = vorrq_u8(vorrq_u8(e0, e1), vorrq_u8(e2, e3));
            if (AG_UNLIKELY(vmaxvq_u8(any) != 0)) {
                uint64_t m = ag_neon_movemask_64(e0);
                if (m != 0) return (const char *)(p + i + ((unsigned)__builtin_ctzll(m) >> 2));
                m = ag_neon_movemask_64(e1);
                if (m != 0) return (const char *)(p + i + 16 + ((unsigned)__builtin_ctzll(m) >> 2));
                m = ag_neon_movemask_64(e2);
                if (m != 0) return (const char *)(p + i + 32 + ((unsigned)__builtin_ctzll(m) >> 2));
                m = ag_neon_movemask_64(e3);
                return (const char *)(p + i + 48 + ((unsigned)__builtin_ctzll(m) >> 2));
            }
        }
        for (; i + 16 <= len; i += 16) {
            uint8x16_t e = vceqq_u8(vld1q_u8(p + i), vn);
            if (AG_UNLIKELY(vmaxvq_u8(e) != 0)) {
                uint64_t m = ag_neon_movemask_64(e);
                return (const char *)(p + i + ((unsigned)__builtin_ctzll(m) >> 2));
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

const char *ag_simd_find_lit(const char *hay, size_t hlen, const char *needle, size_t nlen) {
    if (nlen == 0) return hay;
    if (nlen > hlen) return nullptr;
    if (nlen == 1) return ag_simd_memchr(hay, (uint8_t)needle[0], hlen);

    uint8_t first = (uint8_t)needle[0];
    uint8_t last = (uint8_t)needle[nlen - 1];
    size_t limit = hlen - nlen + 1;
    size_t i = 0;

    if (limit >= 16) {
        uint8x16_t vfirst = vdupq_n_u8(first);
        uint8x16_t vlast = vdupq_n_u8(last);
        const uint8_t *p = (const uint8_t *)hay;
        const uint8_t *q = (const uint8_t *)(hay + nlen - 1);
        for (; i + 64 <= limit; i += 64) {
            uint8x16_t eq0 = vandq_u8(vceqq_u8(vld1q_u8(p + i), vfirst),
                                      vceqq_u8(vld1q_u8(q + i), vlast));
            uint8x16_t eq1 = vandq_u8(vceqq_u8(vld1q_u8(p + i + 16), vfirst),
                                      vceqq_u8(vld1q_u8(q + i + 16), vlast));
            uint8x16_t eq2 = vandq_u8(vceqq_u8(vld1q_u8(p + i + 32), vfirst),
                                      vceqq_u8(vld1q_u8(q + i + 32), vlast));
            uint8x16_t eq3 = vandq_u8(vceqq_u8(vld1q_u8(p + i + 48), vfirst),
                                      vceqq_u8(vld1q_u8(q + i + 48), vlast));
            uint8x16_t any = vorrq_u8(vorrq_u8(eq0, eq1), vorrq_u8(eq2, eq3));
            if (AG_UNLIKELY(vmaxvq_u8(any) != 0)) {
                uint8x16_t eqs[4] = {eq0, eq1, eq2, eq3};
                for (size_t k = 0; k < 4; ++k) {
                    uint64_t m = ag_neon_movemask_64(eqs[k]);
                    while (m != 0) {
                        size_t pos = i + k * 16 + ((unsigned)__builtin_ctzll(m) >> 2);
                        if (nlen <= 2 || memcmp(hay + pos + 1, needle + 1, nlen - 2) == 0) {
                            return hay + pos;
                        }
                        m &= m - 1;
                    }
                }
            }
        }
        for (; i + 16 <= limit; i += 16) {
            uint8x16_t eq = vandq_u8(vceqq_u8(vld1q_u8(p + i), vfirst),
                                     vceqq_u8(vld1q_u8(q + i), vlast));
            if (AG_UNLIKELY(vmaxvq_u8(eq) != 0)) {
                uint64_t m = ag_neon_movemask_64(eq);
                while (m != 0) {
                    size_t pos = i + ((unsigned)__builtin_ctzll(m) >> 2);
                    if (nlen <= 2 || memcmp(hay + pos + 1, needle + 1, nlen - 2) == 0) {
                        return hay + pos;
                    }
                    m &= m - 1;
                }
            }
        }
    }

    while (i < limit) {
        const char *p = (const char *)memchr(hay + i, first, limit - i);
        if (p == nullptr) return nullptr;
        if ((uint8_t)p[nlen - 1] == last &&
            (nlen <= 2 || memcmp(p + 1, needle + 1, nlen - 2) == 0)) {
            return p;
        }
        i = (size_t)(p - hay) + 1;
    }
    return nullptr;
}

size_t ag_simd_count_nl(const char *buf, size_t len) {
    size_t count = 0;
    size_t i = 0;
    const uint8_t *p = (const uint8_t *)buf;
    if (len >= 16) {
        uint8x16_t vnl = vdupq_n_u8('\n');
        while (i + 64 <= len) {
            uint8x16_t a0 = vdupq_n_u8(0), a1 = vdupq_n_u8(0),
                       a2 = vdupq_n_u8(0), a3 = vdupq_n_u8(0);
            size_t chunk_end = i + 64 * 255;
            if (chunk_end > len) chunk_end = len - ((len - i) & 63u);
            for (; i < chunk_end; i += 64) {
                a0 = vsubq_u8(a0, vceqq_u8(vld1q_u8(p + i), vnl));
                a1 = vsubq_u8(a1, vceqq_u8(vld1q_u8(p + i + 16), vnl));
                a2 = vsubq_u8(a2, vceqq_u8(vld1q_u8(p + i + 32), vnl));
                a3 = vsubq_u8(a3, vceqq_u8(vld1q_u8(p + i + 48), vnl));
            }
            count += (size_t)vaddlvq_u8(a0) + (size_t)vaddlvq_u8(a1) +
                     (size_t)vaddlvq_u8(a2) + (size_t)vaddlvq_u8(a3);
        }
        uint8x16_t tail_acc = vdupq_n_u8(0);
        for (; i + 16 <= len; i += 16) {
            tail_acc = vsubq_u8(tail_acc, vceqq_u8(vld1q_u8(p + i), vnl));
        }
        count += (size_t)vaddlvq_u8(tail_acc);
    }
    for (; i < len; ++i) {
        if (p[i] == '\n') count++;
    }
    return count;
}

#elif defined(AG_COMMON_USE_X86)

#if defined(__AVX512F__) && defined(__AVX512BW__)
#define AG_X86_STATIC_AVX512 1
#define AG_X86_STATIC_AVX2 0
#define AG_X86_DISPATCH 0
#define AG_TARGET_AVX512
#elif defined(__AVX2__)
#define AG_X86_STATIC_AVX512 0
#define AG_X86_STATIC_AVX2 1
#define AG_X86_DISPATCH 0
#define AG_TARGET_AVX2
#else
#define AG_X86_STATIC_AVX512 0
#define AG_X86_STATIC_AVX2 0
#define AG_X86_DISPATCH 1
#define AG_TARGET_AVX2 __attribute__((target("avx2,popcnt"), noinline))
#define AG_TARGET_AVX512 __attribute__((target("avx512f,avx512bw,popcnt"), noinline))

enum : uint32_t {
    AG_X86_INIT = 1u << 0,
    AG_X86_AVX2 = 1u << 1,
    AG_X86_AVX512BW = 1u << 2,
};

static _Atomic uint32_t g_ag_x86_caps = 0;

static inline void ag_cpuid(uint32_t leaf, uint32_t subleaf, uint32_t *eax, uint32_t *ebx,
                            uint32_t *ecx, uint32_t *edx) {
    __asm__ volatile("cpuid"
                     : "=a"(*eax), "=b"(*ebx), "=c"(*ecx), "=d"(*edx)
                     : "a"(leaf), "c"(subleaf));
}

static inline uint64_t ag_xgetbv0(void) {
    uint32_t eax = 0;
    uint32_t edx = 0;
    __asm__ volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0u));
    return ((uint64_t)edx << 32) | eax;
}

static uint32_t ag_x86_detect_caps(void) {
    uint32_t c = atomic_load_explicit(&g_ag_x86_caps, memory_order_relaxed);
    if (AG_LIKELY(c != 0u)) {
        return c;
    }
    uint32_t caps = AG_X86_INIT;
    uint32_t eax = 0, ebx = 0, ecx = 0, edx = 0;
    ag_cpuid(0u, 0u, &eax, &ebx, &ecx, &edx);
    if (eax >= 7u) {
        ag_cpuid(1u, 0u, &eax, &ebx, &ecx, &edx);
        bool popcnt = (ecx & (1u << 23)) != 0u;
        bool osxsave = (ecx & (1u << 27)) != 0u;
        bool avx = (ecx & (1u << 28)) != 0u;
        if (popcnt && osxsave && avx) {
            uint64_t xcr0 = ag_xgetbv0();
            bool ymm_ok = (xcr0 & 0x6ULL) == 0x6ULL;
            bool zmm_ok = (xcr0 & 0xE6ULL) == 0xE6ULL;
            ag_cpuid(7u, 0u, &eax, &ebx, &ecx, &edx);
            if (ymm_ok && (ebx & (1u << 5)) != 0u) {
                caps |= AG_X86_AVX2;
            }
            if (zmm_ok && (ebx & (1u << 16)) != 0u && (ebx & (1u << 30)) != 0u) {
                caps |= AG_X86_AVX512BW;
            }
        }
    }
    atomic_store_explicit(&g_ag_x86_caps, caps, memory_order_relaxed);
    return caps;
}
#endif

// --- AVX-512BW implementations ---
#if AG_X86_STATIC_AVX512 || AG_X86_DISPATCH

static AG_TARGET_AVX512 const char *ag_simd_memchr_avx512(const char *buf, uint8_t needle,
                                                          size_t len) {
    const unsigned char *p = (const unsigned char *)buf;
    size_t i = 0;
    if (len >= 64) {
        __m512i vn = _mm512_set1_epi8((char)needle);
        for (; i + 64 <= len; i += 64) {
            uint64_t mask = (uint64_t)_mm512_cmpeq_epi8_mask(
                _mm512_loadu_si512((const void *)(p + i)), vn);
            if (AG_UNLIKELY(mask != 0)) {
                return (const char *)(p + i + (size_t)__builtin_ctzll((unsigned long long)mask));
            }
        }
    }
    if (i + 32 <= len) {
        __m256i vn = _mm256_set1_epi8((char)needle);
        uint32_t mask = (uint32_t)_mm256_movemask_epi8(
            _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(const void *)(p + i)), vn));
        if (mask != 0) {
            return (const char *)(p + i + (size_t)__builtin_ctz(mask));
        }
        i += 32;
    }
    if (i + 16 <= len) {
        __m128i vn = _mm_set1_epi8((char)needle);
        uint32_t mask = (uint32_t)_mm_movemask_epi8(
            _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)(const void *)(p + i)), vn));
        if (mask != 0) {
            return (const char *)(p + i + (size_t)__builtin_ctz(mask));
        }
        i += 16;
    }
    for (; i < len; ++i) {
        if (p[i] == needle) return (const char *)(p + i);
    }
    return nullptr;
}

static AG_TARGET_AVX512 const char *ag_simd_find_lit_avx512(const char *hay, size_t hlen,
                                                            const char *needle, size_t nlen) {
    uint8_t first = (uint8_t)needle[0];
    uint8_t last = (uint8_t)needle[nlen - 1];
    size_t limit = hlen - nlen + 1;
    size_t i = 0;

    if (limit >= 64) {
        __m512i vfirst = _mm512_set1_epi8((char)first);
        __m512i vlast = _mm512_set1_epi8((char)last);
        for (; i + 64 <= limit; i += 64) {
            __m512i h0 = _mm512_loadu_si512((const void *)(hay + i));
            __m512i h1 = _mm512_loadu_si512((const void *)(hay + i + nlen - 1));
            uint64_t mask = (uint64_t)(_mm512_cmpeq_epi8_mask(h0, vfirst) &
                                       _mm512_cmpeq_epi8_mask(h1, vlast));
            while (AG_UNLIKELY(mask != 0)) {
                size_t bit = (size_t)__builtin_ctzll((unsigned long long)mask);
                if (nlen <= 2 || memcmp(hay + i + bit + 1, needle + 1, nlen - 2) == 0) {
                    return hay + i + bit;
                }
                mask &= mask - 1;
            }
        }
    }
    if (i + 32 <= limit) {
        __m256i vfirst = _mm256_set1_epi8((char)first);
        __m256i vlast = _mm256_set1_epi8((char)last);
        __m256i h0 = _mm256_loadu_si256((const __m256i *)(const void *)(hay + i));
        __m256i h1 = _mm256_loadu_si256((const __m256i *)(const void *)(hay + i + nlen - 1));
        uint32_t mask = (uint32_t)_mm256_movemask_epi8(
            _mm256_and_si256(_mm256_cmpeq_epi8(h0, vfirst), _mm256_cmpeq_epi8(h1, vlast)));
        while (mask != 0) {
            size_t bit = (size_t)__builtin_ctz(mask);
            if (nlen <= 2 || memcmp(hay + i + bit + 1, needle + 1, nlen - 2) == 0) {
                return hay + i + bit;
            }
            mask &= mask - 1;
        }
        i += 32;
    }
    if (i + 16 <= limit) {
        __m128i vfirst = _mm_set1_epi8((char)first);
        __m128i vlast = _mm_set1_epi8((char)last);
        __m128i h0 = _mm_loadu_si128((const __m128i *)(const void *)(hay + i));
        __m128i h1 = _mm_loadu_si128((const __m128i *)(const void *)(hay + i + nlen - 1));
        uint32_t mask = (uint32_t)_mm_movemask_epi8(
            _mm_and_si128(_mm_cmpeq_epi8(h0, vfirst), _mm_cmpeq_epi8(h1, vlast)));
        while (mask != 0) {
            size_t bit = (size_t)__builtin_ctz(mask);
            if (nlen <= 2 || memcmp(hay + i + bit + 1, needle + 1, nlen - 2) == 0) {
                return hay + i + bit;
            }
            mask &= mask - 1;
        }
        i += 16;
    }
    while (i < limit) {
        const char *p = (const char *)memchr(hay + i, first, limit - i);
        if (p == nullptr) return nullptr;
        if ((uint8_t)p[nlen - 1] == last &&
            (nlen <= 2 || memcmp(p + 1, needle + 1, nlen - 2) == 0)) {
            return p;
        }
        i = (size_t)(p - hay) + 1;
    }
    return nullptr;
}

static AG_TARGET_AVX512 size_t ag_simd_count_nl_avx512(const char *buf, size_t len) {
    const unsigned char *p = (const unsigned char *)buf;
    size_t count = 0;
    size_t i = 0;
    if (len >= 64) {
        __m512i vnl = _mm512_set1_epi8('\n');
        for (; i + 256 <= len; i += 256) {
            uint64_t m0 = (uint64_t)_mm512_cmpeq_epi8_mask(
                _mm512_loadu_si512((const void *)(p + i)), vnl);
            uint64_t m1 = (uint64_t)_mm512_cmpeq_epi8_mask(
                _mm512_loadu_si512((const void *)(p + i + 64)), vnl);
            uint64_t m2 = (uint64_t)_mm512_cmpeq_epi8_mask(
                _mm512_loadu_si512((const void *)(p + i + 128)), vnl);
            uint64_t m3 = (uint64_t)_mm512_cmpeq_epi8_mask(
                _mm512_loadu_si512((const void *)(p + i + 192)), vnl);
            count += (size_t)__builtin_popcountll((unsigned long long)m0) +
                     (size_t)__builtin_popcountll((unsigned long long)m1) +
                     (size_t)__builtin_popcountll((unsigned long long)m2) +
                     (size_t)__builtin_popcountll((unsigned long long)m3);
        }
        for (; i + 64 <= len; i += 64) {
            uint64_t m0 = (uint64_t)_mm512_cmpeq_epi8_mask(
                _mm512_loadu_si512((const void *)(p + i)), vnl);
            count += (size_t)__builtin_popcountll((unsigned long long)m0);
        }
    }
    if (i + 32 <= len) {
        __m256i vnl = _mm256_set1_epi8('\n');
        uint32_t m = (uint32_t)_mm256_movemask_epi8(
            _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(const void *)(p + i)), vnl));
        count += (size_t)__builtin_popcount(m);
        i += 32;
    }
    if (i + 16 <= len) {
        __m128i vnl = _mm_set1_epi8('\n');
        uint32_t m = (uint32_t)_mm_movemask_epi8(
            _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)(const void *)(p + i)), vnl));
        count += (size_t)__builtin_popcount(m);
        i += 16;
    }
    for (; i < len; ++i) {
        if (p[i] == '\n') count++;
    }
    return count;
}
#endif

// --- AVX2 implementations ---
#if AG_X86_STATIC_AVX2 || AG_X86_DISPATCH

static AG_TARGET_AVX2 const char *ag_simd_memchr_avx2(const char *buf, uint8_t needle, size_t len) {
    const unsigned char *p = (const unsigned char *)buf;
    size_t i = 0;
    if (len >= 32) {
        __m256i vn = _mm256_set1_epi8((char)needle);
        for (; i + 64 <= len; i += 64) {
            __m256i e0 = _mm256_cmpeq_epi8(
                _mm256_loadu_si256((const __m256i *)(const void *)(p + i)), vn);
            __m256i e1 = _mm256_cmpeq_epi8(
                _mm256_loadu_si256((const __m256i *)(const void *)(p + i + 32)), vn);
            if (AG_UNLIKELY(_mm256_movemask_epi8(_mm256_or_si256(e0, e1)) != 0)) {
                uint32_t m0 = (uint32_t)_mm256_movemask_epi8(e0);
                if (m0 != 0) return (const char *)(p + i + (size_t)__builtin_ctz(m0));
                uint32_t m1 = (uint32_t)_mm256_movemask_epi8(e1);
                return (const char *)(p + i + 32 + (size_t)__builtin_ctz(m1));
            }
        }
        if (i + 32 <= len) {
            uint32_t mask = (uint32_t)_mm256_movemask_epi8(
                _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(const void *)(p + i)), vn));
            if (mask != 0) return (const char *)(p + i + (size_t)__builtin_ctz(mask));
            i += 32;
        }
    }
    if (i + 16 <= len) {
        __m128i vn = _mm_set1_epi8((char)needle);
        uint32_t mask = (uint32_t)_mm_movemask_epi8(
            _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)(const void *)(p + i)), vn));
        if (mask != 0) return (const char *)(p + i + (size_t)__builtin_ctz(mask));
        i += 16;
    }
    for (; i < len; ++i) {
        if (p[i] == needle) return (const char *)(p + i);
    }
    return nullptr;
}

static AG_TARGET_AVX2 const char *ag_simd_find_lit_avx2(const char *hay, size_t hlen,
                                                        const char *needle, size_t nlen) {
    uint8_t first = (uint8_t)needle[0];
    uint8_t last = (uint8_t)needle[nlen - 1];
    size_t limit = hlen - nlen + 1;
    size_t i = 0;

    if (limit >= 32) {
        __m256i vfirst = _mm256_set1_epi8((char)first);
        __m256i vlast = _mm256_set1_epi8((char)last);
        for (; i + 32 <= limit; i += 32) {
            __m256i h0 = _mm256_loadu_si256((const __m256i *)(const void *)(hay + i));
            __m256i h1 = _mm256_loadu_si256((const __m256i *)(const void *)(hay + i + nlen - 1));
            uint32_t mask = (uint32_t)_mm256_movemask_epi8(
                _mm256_and_si256(_mm256_cmpeq_epi8(h0, vfirst), _mm256_cmpeq_epi8(h1, vlast)));
            while (AG_UNLIKELY(mask != 0)) {
                size_t bit = (size_t)__builtin_ctz(mask);
                if (nlen <= 2 || memcmp(hay + i + bit + 1, needle + 1, nlen - 2) == 0) {
                    return hay + i + bit;
                }
                mask &= mask - 1;
            }
        }
    }
    if (i + 16 <= limit) {
        __m128i vfirst = _mm_set1_epi8((char)first);
        __m128i vlast = _mm_set1_epi8((char)last);
        __m128i h0 = _mm_loadu_si128((const __m128i *)(const void *)(hay + i));
        __m128i h1 = _mm_loadu_si128((const __m128i *)(const void *)(hay + i + nlen - 1));
        uint32_t mask = (uint32_t)_mm_movemask_epi8(
            _mm_and_si128(_mm_cmpeq_epi8(h0, vfirst), _mm_cmpeq_epi8(h1, vlast)));
        while (mask != 0) {
            size_t bit = (size_t)__builtin_ctz(mask);
            if (nlen <= 2 || memcmp(hay + i + bit + 1, needle + 1, nlen - 2) == 0) {
                return hay + i + bit;
            }
            mask &= mask - 1;
        }
        i += 16;
    }
    while (i < limit) {
        const char *p = (const char *)memchr(hay + i, first, limit - i);
        if (p == nullptr) return nullptr;
        if ((uint8_t)p[nlen - 1] == last &&
            (nlen <= 2 || memcmp(p + 1, needle + 1, nlen - 2) == 0)) {
            return p;
        }
        i = (size_t)(p - hay) + 1;
    }
    return nullptr;
}

static AG_TARGET_AVX2 size_t ag_simd_count_nl_avx2(const char *buf, size_t len) {
    const unsigned char *p = (const unsigned char *)buf;
    size_t count = 0;
    size_t i = 0;
    if (len >= 32) {
        __m256i vnl = _mm256_set1_epi8('\n');
        __m256i vzero = _mm256_setzero_si256();
        while (i + 128 <= len) {
            __m256i a0 = vzero, a1 = vzero, a2 = vzero, a3 = vzero;
            size_t chunk_end = i + 128 * 255;
            if (chunk_end > len) chunk_end = len - ((len - i) & 127u);
            for (; i < chunk_end; i += 128) {
                a0 = _mm256_sub_epi8(
                    a0, _mm256_cmpeq_epi8(
                            _mm256_loadu_si256((const __m256i *)(const void *)(p + i)), vnl));
                a1 = _mm256_sub_epi8(
                    a1, _mm256_cmpeq_epi8(
                            _mm256_loadu_si256((const __m256i *)(const void *)(p + i + 32)), vnl));
                a2 = _mm256_sub_epi8(
                    a2, _mm256_cmpeq_epi8(
                            _mm256_loadu_si256((const __m256i *)(const void *)(p + i + 64)), vnl));
                a3 = _mm256_sub_epi8(
                    a3, _mm256_cmpeq_epi8(
                            _mm256_loadu_si256((const __m256i *)(const void *)(p + i + 96)), vnl));
            }
            __m256i s01 = _mm256_add_epi64(_mm256_sad_epu8(a0, vzero), _mm256_sad_epu8(a1, vzero));
            __m256i s23 = _mm256_add_epi64(_mm256_sad_epu8(a2, vzero), _mm256_sad_epu8(a3, vzero));
            __m256i sum = _mm256_add_epi64(s01, s23);
            __m128i tot = _mm_add_epi64(_mm256_castsi256_si128(sum),
                                        _mm256_extracti128_si256(sum, 1));
            count += (size_t)_mm_cvtsi128_si64(tot) +
                     (size_t)_mm_cvtsi128_si64(_mm_srli_si128(tot, 8));
        }
        for (; i + 32 <= len; i += 32) {
            uint32_t m = (uint32_t)_mm256_movemask_epi8(
                _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(const void *)(p + i)), vnl));
            count += (size_t)__builtin_popcount(m);
        }
    }
    if (i + 16 <= len) {
        __m128i vnl = _mm_set1_epi8('\n');
        uint32_t m = (uint32_t)_mm_movemask_epi8(
            _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)(const void *)(p + i)), vnl));
        count += (size_t)__builtin_popcount(m);
        i += 16;
    }
    for (; i < len; ++i) {
        if (p[i] == '\n') count++;
    }
    return count;
}
#endif

// --- Baseline SSE2 implementations (only needed when runtime dispatching) ---
#if AG_X86_DISPATCH

static const char *ag_simd_memchr_sse2(const char *buf, uint8_t needle, size_t len) {
    const unsigned char *p = (const unsigned char *)buf;
    size_t i = 0;
    if (len >= 16) {
        __m128i vn = _mm_set1_epi8((char)needle);
        for (; i + 32 <= len; i += 32) {
            __m128i e0 = _mm_cmpeq_epi8(
                _mm_loadu_si128((const __m128i *)(const void *)(p + i)), vn);
            __m128i e1 = _mm_cmpeq_epi8(
                _mm_loadu_si128((const __m128i *)(const void *)(p + i + 16)), vn);
            if (AG_UNLIKELY(_mm_movemask_epi8(_mm_or_si128(e0, e1)) != 0)) {
                uint32_t m0 = (uint32_t)_mm_movemask_epi8(e0);
                if (m0 != 0) return (const char *)(p + i + (size_t)__builtin_ctz(m0));
                uint32_t m1 = (uint32_t)_mm_movemask_epi8(e1);
                return (const char *)(p + i + 16 + (size_t)__builtin_ctz(m1));
            }
        }
        if (i + 16 <= len) {
            uint32_t mask = (uint32_t)_mm_movemask_epi8(
                _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)(const void *)(p + i)), vn));
            if (mask != 0) return (const char *)(p + i + (size_t)__builtin_ctz(mask));
            i += 16;
        }
    }
    for (; i < len; ++i) {
        if (p[i] == needle) return (const char *)(p + i);
    }
    return nullptr;
}

static const char *ag_simd_find_lit_sse2(const char *hay, size_t hlen,
                                         const char *needle, size_t nlen) {
    uint8_t first = (uint8_t)needle[0];
    uint8_t last = (uint8_t)needle[nlen - 1];
    size_t limit = hlen - nlen + 1;
    size_t i = 0;

    if (limit >= 16) {
        __m128i vfirst = _mm_set1_epi8((char)first);
        __m128i vlast = _mm_set1_epi8((char)last);
        for (; i + 16 <= limit; i += 16) {
            __m128i h0 = _mm_loadu_si128((const __m128i *)(const void *)(hay + i));
            __m128i h1 = _mm_loadu_si128((const __m128i *)(const void *)(hay + i + nlen - 1));
            uint32_t mask = (uint32_t)_mm_movemask_epi8(
                _mm_and_si128(_mm_cmpeq_epi8(h0, vfirst), _mm_cmpeq_epi8(h1, vlast)));
            while (AG_UNLIKELY(mask != 0)) {
                size_t bit = (size_t)__builtin_ctz(mask);
                if (nlen <= 2 || memcmp(hay + i + bit + 1, needle + 1, nlen - 2) == 0) {
                    return hay + i + bit;
                }
                mask &= mask - 1;
            }
        }
    }
    while (i < limit) {
        const char *p = (const char *)memchr(hay + i, first, limit - i);
        if (p == nullptr) return nullptr;
        if ((uint8_t)p[nlen - 1] == last &&
            (nlen <= 2 || memcmp(p + 1, needle + 1, nlen - 2) == 0)) {
            return p;
        }
        i = (size_t)(p - hay) + 1;
    }
    return nullptr;
}

static size_t ag_simd_count_nl_sse2(const char *buf, size_t len) {
    const unsigned char *p = (const unsigned char *)buf;
    size_t count = 0;
    size_t i = 0;
    if (len >= 16) {
        __m128i vnl = _mm_set1_epi8('\n');
        __m128i vzero = _mm_setzero_si128();
        while (i + 64 <= len) {
            __m128i a0 = vzero, a1 = vzero, a2 = vzero, a3 = vzero;
            size_t chunk_end = i + 64 * 255;
            if (chunk_end > len) chunk_end = len - ((len - i) & 63u);
            for (; i < chunk_end; i += 64) {
                a0 = _mm_sub_epi8(
                    a0, _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)(const void *)(p + i)),
                                       vnl));
                a1 = _mm_sub_epi8(
                    a1, _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)(const void *)(p + i + 16)),
                                       vnl));
                a2 = _mm_sub_epi8(
                    a2, _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)(const void *)(p + i + 32)),
                                       vnl));
                a3 = _mm_sub_epi8(
                    a3, _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)(const void *)(p + i + 48)),
                                       vnl));
            }
            __m128i sum = _mm_add_epi64(
                _mm_add_epi64(_mm_sad_epu8(a0, vzero), _mm_sad_epu8(a1, vzero)),
                _mm_add_epi64(_mm_sad_epu8(a2, vzero), _mm_sad_epu8(a3, vzero)));
            count += (size_t)_mm_cvtsi128_si64(sum) +
                     (size_t)_mm_cvtsi128_si64(_mm_srli_si128(sum, 8));
        }
        __m128i tail_acc = vzero;
        for (; i + 16 <= len; i += 16) {
            tail_acc = _mm_sub_epi8(
                tail_acc,
                _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)(const void *)(p + i)), vnl));
        }
        __m128i ts = _mm_sad_epu8(tail_acc, vzero);
        count += (size_t)_mm_cvtsi128_si64(ts) +
                 (size_t)_mm_cvtsi128_si64(_mm_srli_si128(ts, 8));
    }
    for (; i < len; ++i) {
        if (p[i] == '\n') count++;
    }
    return count;
}
#endif

// --- Public x86_64 entry points ---

const char *ag_simd_memchr(const char *buf, uint8_t needle, size_t len) {
    if (len == 0) return nullptr;
#if AG_X86_STATIC_AVX512
    return ag_simd_memchr_avx512(buf, needle, len);
#elif AG_X86_STATIC_AVX2
    return ag_simd_memchr_avx2(buf, needle, len);
#else
    if (len < 16) {
        const unsigned char *p = (const unsigned char *)buf;
        for (size_t i = 0; i < len; ++i) {
            if (p[i] == needle) return (const char *)(p + i);
        }
        return nullptr;
    }
    uint32_t caps = ag_x86_detect_caps();
    if ((caps & AG_X86_AVX512BW) != 0u) {
        return ag_simd_memchr_avx512(buf, needle, len);
    }
    if ((caps & AG_X86_AVX2) != 0u) {
        return ag_simd_memchr_avx2(buf, needle, len);
    }
    return ag_simd_memchr_sse2(buf, needle, len);
#endif
}

const char *ag_simd_find_lit(const char *hay, size_t hlen, const char *needle, size_t nlen) {
    if (nlen == 0) return hay;
    if (nlen > hlen) return nullptr;
    if (nlen == 1) return ag_simd_memchr(hay, (uint8_t)needle[0], hlen);
#if AG_X86_STATIC_AVX512
    return ag_simd_find_lit_avx512(hay, hlen, needle, nlen);
#elif AG_X86_STATIC_AVX2
    return ag_simd_find_lit_avx2(hay, hlen, needle, nlen);
#else
    uint32_t caps = ag_x86_detect_caps();
    if ((caps & AG_X86_AVX512BW) != 0u) {
        return ag_simd_find_lit_avx512(hay, hlen, needle, nlen);
    }
    if ((caps & AG_X86_AVX2) != 0u) {
        return ag_simd_find_lit_avx2(hay, hlen, needle, nlen);
    }
    return ag_simd_find_lit_sse2(hay, hlen, needle, nlen);
#endif
}

size_t ag_simd_count_nl(const char *buf, size_t len) {
    if (len == 0) return 0;
#if AG_X86_STATIC_AVX512
    return ag_simd_count_nl_avx512(buf, len);
#elif AG_X86_STATIC_AVX2
    return ag_simd_count_nl_avx2(buf, len);
#else
    if (len < 16) {
        size_t count = 0;
        for (size_t i = 0; i < len; ++i) {
            if (buf[i] == '\n') count++;
        }
        return count;
    }
    uint32_t caps = ag_x86_detect_caps();
    if ((caps & AG_X86_AVX512BW) != 0u) {
        return ag_simd_count_nl_avx512(buf, len);
    }
    if ((caps & AG_X86_AVX2) != 0u) {
        return ag_simd_count_nl_avx2(buf, len);
    }
    return ag_simd_count_nl_sse2(buf, len);
#endif
}

#else

// Portable scalar fallback
const char *ag_simd_memchr(const char *buf, uint8_t needle, size_t len) {
    if (len == 0) return nullptr;
    return (const char *)memchr(buf, needle, len);
}

const char *ag_simd_find_lit(const char *hay, size_t hlen, const char *needle, size_t nlen) {
    if (nlen == 0) return hay;
    if (nlen > hlen) return nullptr;
    if (nlen == 1) return ag_simd_memchr(hay, (uint8_t)needle[0], hlen);
    uint8_t first = (uint8_t)needle[0];
    uint8_t last = (uint8_t)needle[nlen - 1];
    size_t limit = hlen - nlen + 1;
    size_t i = 0;
    while (i < limit) {
        const char *p = (const char *)memchr(hay + i, first, limit - i);
        if (p == nullptr) return nullptr;
        if ((uint8_t)p[nlen - 1] == last &&
            (nlen <= 2 || memcmp(p + 1, needle + 1, nlen - 2) == 0)) {
            return p;
        }
        i = (size_t)(p - hay) + 1;
    }
    return nullptr;
}

size_t ag_simd_count_nl(const char *buf, size_t len) {
    size_t count = 0;
    for (size_t i = 0; i < len; ++i) {
        if (buf[i] == '\n') count++;
    }
    return count;
}

#endif

void ag_linux_widen_stdout_pipe(void) {
#if defined(__linux__) && defined(F_SETPIPE_SZ)
    (void)fcntl(STDOUT_FILENO, F_SETPIPE_SZ, 1024 * 1024);
#endif
}
