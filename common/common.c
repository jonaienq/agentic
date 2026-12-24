#include "common.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__x86_64__)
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
    char *dst = (char *)ag_arena_alloc_aligned(a, len + 1, 1);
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
    if (need <= b->cap) {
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

#if defined(__aarch64__)
    uint8x16_t vfirst = vdupq_n_u8(first);
    uint8x16_t vlast = vdupq_n_u8(last);
    static const uint8_t k_bits[16] = {1, 2, 4, 8, 16, 32, 64, 128,
                                       1, 2, 4, 8, 16, 32, 64, 128};
    uint8x16_t vbits = vld1q_u8(k_bits);
    while (i + 16 <= limit) {
        uint8x16_t h0 = vld1q_u8((const uint8_t *)(hay + i));
        uint8x16_t h1 = vld1q_u8((const uint8_t *)(hay + i + nlen - 1));
        uint8x16_t eq = vandq_u8(vceqq_u8(h0, vfirst), vceqq_u8(h1, vlast));
        if (vmaxvq_u8(eq) != 0) {
            uint8x16_t masked = vandq_u8(eq, vbits);
            uint8x16_t p1 = vpaddq_u8(masked, masked);
            uint8x16_t p2 = vpaddq_u8(p1, p1);
            uint8x16_t p3 = vpaddq_u8(p2, p2);
            uint16_t mask = vgetq_lane_u16(vreinterpretq_u16_u8(p3), 0);
            while (mask != 0) {
                int bit = __builtin_ctz(mask);
                if (nlen <= 2 || memcmp(hay + i + (size_t)bit + 1, needle + 1, nlen - 2) == 0) {
                    return hay + i + (size_t)bit;
                }
                mask &= (uint16_t)(mask - 1);
            }
        }
        i += 16;
    }
#elif defined(__x86_64__) && defined(__SSE2__)
    __m128i vfirst = _mm_set1_epi8((char)first);
    __m128i vlast = _mm_set1_epi8((char)last);
    while (i + 16 <= limit) {
        __m128i h0 = _mm_loadu_si128((const __m128i *)(hay + i));
        __m128i h1 = _mm_loadu_si128((const __m128i *)(hay + i + nlen - 1));
        int mask = _mm_movemask_epi8(
            _mm_and_si128(_mm_cmpeq_epi8(h0, vfirst), _mm_cmpeq_epi8(h1, vlast)));
        while (mask != 0) {
            int bit = __builtin_ctz((unsigned)mask);
            if (nlen <= 2 || memcmp(hay + i + (size_t)bit + 1, needle + 1, nlen - 2) == 0) {
                return hay + i + (size_t)bit;
            }
            mask &= mask - 1;
        }
        i += 16;
    }
#endif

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
#if defined(__aarch64__)
    uint8x16_t vnl = vdupq_n_u8('\n');
    while (i + 64 <= len) {
        uint8x16_t a0 = vdupq_n_u8(0), a1 = vdupq_n_u8(0), a2 = vdupq_n_u8(0), a3 = vdupq_n_u8(0);
        size_t chunk_end = i + 64 * 255;
        if (chunk_end > len) chunk_end = len - ((len - i) & 63u);
        for (; i < chunk_end; i += 64) {
            a0 = vsubq_u8(a0, vceqq_u8(vld1q_u8((const uint8_t *)(buf + i)), vnl));
            a1 = vsubq_u8(a1, vceqq_u8(vld1q_u8((const uint8_t *)(buf + i + 16)), vnl));
            a2 = vsubq_u8(a2, vceqq_u8(vld1q_u8((const uint8_t *)(buf + i + 32)), vnl));
            a3 = vsubq_u8(a3, vceqq_u8(vld1q_u8((const uint8_t *)(buf + i + 48)), vnl));
        }
        count += (size_t)vaddlvq_u8(a0) + (size_t)vaddlvq_u8(a1) +
                 (size_t)vaddlvq_u8(a2) + (size_t)vaddlvq_u8(a3);
    }
#elif defined(__x86_64__) && defined(__SSE2__)
    __m128i vnl = _mm_set1_epi8('\n');
    while (i + 16 <= len) {
        __m128i v = _mm_loadu_si128((const __m128i *)(buf + i));
        count += (size_t)__builtin_popcount((unsigned)_mm_movemask_epi8(_mm_cmpeq_epi8(v, vnl)));
        i += 16;
    }
#endif
    for (; i < len; ++i) {
        if (buf[i] == '\n') count++;
    }
    return count;
}
