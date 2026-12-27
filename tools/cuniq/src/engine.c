#include "cuniq.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <pthread/qos.h>
#endif

#define CUNIQ_IO_BUF_SIZE (256u * 1024u)
static constexpr size_t CUNIQ_MT_THRESHOLD = 4u * 1024u * 1024u;
static constexpr size_t CUNIQ_WAVE_SLICE_SIZE = 256u * 1024u;
static constexpr size_t CUNIQ_WAVE_OVERLAP = 4096u;
static constexpr size_t CUNIQ_ZC_SPAN_MIN = 1024u;
static constexpr uint32_t CUNIQ_MAX_RING_WORKERS = 4u;
static constexpr size_t CUNIQ_RING_SLOTS = 8u;
static constexpr size_t CUNIQ_RING_MASK = CUNIQ_RING_SLOTS - 1u;
static constexpr uint32_t CUNIQ_RING_SPIN_ITERS = 4096u;
static constexpr size_t CUNIQ_WAVE_SHRINK_LIMIT = 1024u * 1024u;

AG_INLINE void cuniq_cpu_pause(void) {
#if defined(__aarch64__)
    __asm__ volatile("yield" ::: "memory");
#elif defined(__x86_64__)
    __asm__ volatile("pause" ::: "memory");
#else
    (void)0;
#endif
}

static const char k_digits200[201] =
    "0001020304050607080910111213141516171819"
    "2021222324252627282930313233343536373839"
    "4041424344454647484950515253545556575859"
    "6061626364656667686970717273747576777879"
    "8081828384858687888990919293949596979899";

// Formats count matching POSIX/GNU "%7llu " without printf overhead.
size_t cuniq_fmt_count(char dst[static 24], uint64_t count) {
    char tmp[24];
    char *end = tmp + 23;
    *end = ' ';
    char *p = end;
    uint64_t v = count;

    while (v >= 100u) {
        uint64_t q = v / 100u;
        size_t r = (size_t)(v - q * 100u) * 2u;
        *--p = k_digits200[r + 1u];
        *--p = k_digits200[r];
        v = q;
    }
    if (v >= 10u) {
        size_t r = (size_t)v * 2u;
        *--p = k_digits200[r + 1u];
        *--p = k_digits200[r];
    } else {
        *--p = (char)('0' + v);
    }

    while ((size_t)(end - p) < 7u) {
        *--p = ' ';
    }

    size_t len = (size_t)((tmp + 24) - p);
    memcpy(dst, p, len);
    return len;
}

AG_INLINE size_t fmt_count_inline(char dst[static 24], uint64_t count) {
    if (AG_LIKELY(count < 10u)) {
        memcpy(dst, "      0 ", 8u);
        dst[6] = (char)('0' + count);
        return 8u;
    }
    if (AG_LIKELY(count < 100u)) {
        memcpy(dst, "        ", 8u);
        size_t r = (size_t)count * 2u;
        dst[5] = k_digits200[r];
        dst[6] = k_digits200[r + 1u];
        return 8u;
    }
    return cuniq_fmt_count(dst, count);
}

typedef struct {
    int fd;
    char *buf;
    size_t pos;
    size_t cap;
    bool io_err;
    bool epipe;
} cuniq_out_t;

static bool out_init(cuniq_out_t *out, int fd) {
    out->fd = fd;
    size_t cap = CUNIQ_IO_BUF_SIZE;
    void *raw = nullptr;
    if (posix_memalign(&raw, AG_PAGE_SIZE, cap) != 0) {
        raw = nullptr;
    }
    out->buf = (char *)raw;
    out->pos = 0;
    out->cap = (out->buf != nullptr) ? cap : 0u;
    out->io_err = false;
    out->epipe = false;
    return out->buf != nullptr;
}

static void out_destroy(cuniq_out_t *out) {
    free(out->buf);
    out->buf = nullptr;
    out->pos = 0;
    out->cap = 0;
}

static bool out_flush(cuniq_out_t *out) {
    if (out->pos == 0u) {
        return !out->io_err;
    }
    if (!ag_write_all_fd(out->fd, out->buf, out->pos)) {
        if (errno == EPIPE) {
            out->epipe = true;
        }
        out->io_err = true;
        out->pos = 0;
        return false;
    }
    out->pos = 0;
    return true;
}

static bool writev_pair_all(int fd, const char *a, size_t alen, const char *b, size_t blen) {
    struct iovec iov[2];
    iov[0].iov_base = (void *)(uintptr_t)a;
    iov[0].iov_len = alen;
    iov[1].iov_base = (void *)(uintptr_t)b;
    iov[1].iov_len = blen;
    int idx = 0;
    while (idx < 2) {
        ssize_t n = 0;
        do {
            n = writev(fd, &iov[idx], 2 - idx);
        } while (n < 0 && errno == EINTR);
        if (n < 0) {
            return false;
        }
        if (n == 0) {
            errno = EIO;
            return false;
        }
        size_t rem = (size_t)n;
        while (idx < 2 && rem >= iov[idx].iov_len) {
            rem -= iov[idx].iov_len;
            idx++;
        }
        if (idx < 2 && rem > 0u) {
            iov[idx].iov_base = (char *)iov[idx].iov_base + rem;
            iov[idx].iov_len -= rem;
        }
    }
    return true;
}

// Page/buffer-aligned writer: every write() before final out_flush() is an exact
// power-of-two multiple of out->cap, using writev() to avoid copying large spans.
static bool out_write_bytes(cuniq_out_t *out, const char *data, size_t len) {
    if (len == 0u) {
        return true;
    }
    if (AG_UNLIKELY(out->io_err)) {
        return false;
    }
    size_t space = out->cap - out->pos;
    if (AG_LIKELY(len < space)) {
        memcpy(out->buf + out->pos, data, len);
        out->pos += len;
        return true;
    }
    if (out->pos > 0u) {
        size_t extra_blocks = (len - space) & ~(out->cap - 1u);
        size_t take = space + extra_blocks;
        if (take >= 32u * 1024u) {
            if (!writev_pair_all(out->fd, out->buf, out->pos, data, take)) {
                if (errno == EPIPE) {
                    out->epipe = true;
                }
                out->io_err = true;
                out->pos = 0;
                return false;
            }
            out->pos = 0;
            data += take;
            len -= take;
        } else {
            memcpy(out->buf + out->pos, data, space);
            if (!ag_write_all_fd(out->fd, out->buf, out->cap)) {
                if (errno == EPIPE) {
                    out->epipe = true;
                }
                out->io_err = true;
                out->pos = 0;
                return false;
            }
            out->pos = 0;
            data += space;
            len -= space;
        }
    }
    if (len >= out->cap) {
        size_t aligned_len = len & ~(out->cap - 1u);
        if (!ag_write_all_fd(out->fd, data, aligned_len)) {
            if (errno == EPIPE) {
                out->epipe = true;
            }
            out->io_err = true;
            return false;
        }
        data += aligned_len;
        len -= aligned_len;
    }
    if (len > 0u) {
        memcpy(out->buf, data, len);
        out->pos = len;
    }
    return true;
}

AG_INLINE bool out_write_byte(cuniq_out_t *out, uint8_t ch) {
    if (AG_UNLIKELY(out->io_err)) {
        return false;
    }
    if (AG_UNLIKELY(out->pos == out->cap)) {
        if (!out_flush(out)) {
            return false;
        }
    }
    out->buf[out->pos++] = (char)ch;
    return true;
}

AG_INLINE bool out_emit_line(cuniq_out_t *out, const char *line, size_t len, uint8_t delim,
                             bool show_count, uint64_t count) {
    if (AG_UNLIKELY(out->io_err)) {
        return false;
    }
    // Fast path: entire formatted line fits in remaining output buffer
    if (AG_LIKELY(len <= out->cap - out->pos && (out->cap - out->pos) - len >= 25u)) {
        char *dst = out->buf + out->pos;
        if (show_count) {
            dst += fmt_count_inline(dst, count);
        }
        if (len > 0u) {
            memcpy(dst, line, len);
            dst += len;
        }
        *dst++ = (char)delim;
        out->pos = (size_t)(dst - out->buf);
        return true;
    }
    if (show_count) {
        char cbuf[24];
        size_t clen = fmt_count_inline(cbuf, count);
        if (!out_write_bytes(out, cbuf, clen)) {
            return false;
        }
    }
    if (!out_write_bytes(out, line, len)) {
        return false;
    }
    return out_write_byte(out, delim);
}

AG_INLINE bool should_emit_group(const cuniq_cfg_t *cfg, uint64_t count) {
    if (!cfg->repeated && !cfg->unique) {
        return true;
    }
    if (cfg->repeated && !cfg->unique) {
        return count > 1u;
    }
    if (!cfg->repeated && cfg->unique) {
        return count == 1u;
    }
    return false;
}

// Suffix-first fast byte equality: rejects sorted lines sharing a long common prefix in 1-2 cycles.
AG_INLINE bool fast_bytes_eq(const char *a, const char *b, size_t len) {
    if (len == 0u) {
        return true;
    }
    if (a[len - 1u] != b[len - 1u]) {
        return false;
    }
    if (len == 1u) {
        return true;
    }
    if (a[0] != b[0]) {
        return false;
    }
    if (len <= 16u) {
        if (len >= 8u) {
            uint64_t ta = 0, tb = 0, fa = 0, fb = 0;
            memcpy(&ta, a + len - 8u, 8u);
            memcpy(&tb, b + len - 8u, 8u);
            if (ta != tb) {
                return false;
            }
            memcpy(&fa, a, 8u);
            memcpy(&fb, b, 8u);
            return fa == fb;
        }
        if (len >= 4u) {
            uint32_t ta = 0, tb = 0, fa = 0, fb = 0;
            memcpy(&ta, a + len - 4u, 4u);
            memcpy(&tb, b + len - 4u, 4u);
            if (ta != tb) {
                return false;
            }
            memcpy(&fa, a, 4u);
            memcpy(&fb, b, 4u);
            return fa == fb;
        }
        return len == 2u || a[1] == b[1];
    }
    uint64_t ta = 0;
    uint64_t tb = 0;
    memcpy(&ta, a + len - 8u, 8u);
    memcpy(&tb, b + len - 8u, 8u);
    if (ta != tb) {
        return false;
    }
    return cuniq_bytes_eq(a, b, len);
}

AG_INLINE uint8_t ascii_lo_u8(uint8_t c) {
    return (uint8_t)(c + ((uint8_t)((uint8_t)(c - (uint8_t)'A') <= 25u) << 5));
}

AG_INLINE bool fast_icase_eq(const char *a, const char *b, size_t len) {
    if (len == 0u) {
        return true;
    }
    uint8_t la = (uint8_t)a[len - 1u];
    uint8_t lb = (uint8_t)b[len - 1u];
    if (la != lb && ascii_lo_u8(la) != ascii_lo_u8(lb)) {
        return false;
    }
    if (len == 1u) {
        return true;
    }
    uint8_t fa = (uint8_t)a[0];
    uint8_t fb = (uint8_t)b[0];
    if (fa != fb && ascii_lo_u8(fa) != ascii_lo_u8(fb)) {
        return false;
    }
    return cuniq_eq_icase(a, b, len);
}

AG_INLINE bool keys_equal(const char *a, size_t alen, const char *b, size_t blen,
                          bool ignore_case) {
    if (alen != blen) {
        return false;
    }
    if (alen == 0u) {
        return true;
    }
    return ignore_case ? fast_icase_eq(a, b, alen) : fast_bytes_eq(a, b, alen);
}

// ---------------------------------------------------------------------------
// Bounded-memory wave-parallel pread() adjacent dedup with O(1) line carry
// ---------------------------------------------------------------------------

typedef struct {
    size_t mid_buf_off;
    const char *ptr;
    size_t len;
} cuniq_zc_span_t;

typedef struct {
    alignas(AG_CACHE_LINE) _Atomic size_t ready_idx;
    alignas(AG_CACHE_LINE) _Atomic size_t free_idx;
    alignas(AG_CACHE_LINE) _Atomic uint32_t space_waiters;
    pthread_cond_t cv_space;
    alignas(AG_CACHE_LINE) const cuniq_cfg_t *cfg;
    int fd;
    size_t fsize;
    size_t raw_start;
    size_t raw_end;
    uint8_t delim;

    // Reusable per-worker read buffer (~256 KiB, grows only for lines > 256 KiB)
    char *in_buf;
    size_t in_cap;
    const char *base;
    size_t len;

    bool empty;
    bool single_group;
    bool oom;
    bool io_err;
    int err_no;

    // First group
    const char *first_line;
    size_t first_len;
    const char *first_key;
    size_t first_klen;
    uint64_t first_count;
    const char *first_end;

    // Middle groups (100% self-contained within this 256 KiB slice)
    ag_buf_t mid_buf;
    cuniq_zc_span_t *mid_spans;
    size_t mid_span_len;
    size_t mid_span_cap;
    bool mid_has_dup_group;

    // Last group (valid when !empty && !single_group)
    const char *last_line;
    size_t last_len;
    const char *last_key;
    size_t last_klen;
    uint64_t last_count;
    const char *last_start;
    const char *last_end;
} cuniq_chunk_t;

static uint32_t cuniq_detect_threads(void) {
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n <= 1) {
        return 1u;
    }
    if ((uint64_t)n > (uint64_t)CUNIQ_MAX_RING_WORKERS) {
        return CUNIQ_MAX_RING_WORKERS;
    }
    return (uint32_t)n;
}

static bool chunk_record_span(cuniq_chunk_t *c, const char *ptr, size_t len) {
    if (len == 0u) {
        return true;
    }
    if (len < CUNIQ_ZC_SPAN_MIN) {
        return ag_buf_append(&c->mid_buf, ptr, len);
    }
    if (c->mid_span_len == c->mid_span_cap) {
        size_t ncap = (c->mid_span_cap == 0u) ? 16u : 0u;
        if (ncap == 0u && ckd_mul(&ncap, c->mid_span_cap, 2u)) {
            return false;
        }
        size_t bytes = 0;
        if (ckd_mul(&bytes, ncap, sizeof(cuniq_zc_span_t))) {
            return false;
        }
        cuniq_zc_span_t *ns = (cuniq_zc_span_t *)realloc(c->mid_spans, bytes);
        if (ns == nullptr) {
            return false;
        }
        c->mid_spans = ns;
        c->mid_span_cap = ncap;
    }
    c->mid_spans[c->mid_span_len++] = (cuniq_zc_span_t){
        .mid_buf_off = c->mid_buf.len,
        .ptr = ptr,
        .len = len,
    };
    return true;
}

AG_INLINE bool chunk_emit_mid_span(cuniq_chunk_t *c, const char **span_start,
                                   const char **span_end, const char *s, const char *e) {
    if (*span_end == s) {
        *span_end = e;
        return true;
    }
    if (*span_start != nullptr &&
        !chunk_record_span(c, *span_start, (size_t)(*span_end - *span_start))) {
        return false;
    }
    *span_start = s;
    *span_end = e;
    return true;
}

static bool chunk_buf_reserve_hint(ag_buf_t *b, size_t need, size_t hint_cap) {
    if (AG_LIKELY(b->cap >= b->len && b->cap - b->len >= need)) {
        return true;
    }
    if (b->cap == 0u && hint_cap > need) {
        char *nd = (char *)malloc(hint_cap);
        if (nd != nullptr) {
            b->data = nd;
            b->cap = hint_cap;
            return true;
        }
    }
    if (b->cap >= 256u * 1024u) {
        size_t total = 0u;
        if (!ckd_add(&total, b->len, need) && !ckd_add(&total, total, 64u * 1024u)) {
            size_t ncap = (total + 65535u) & ~(size_t)65535u;
            char *nd = (char *)realloc(b->data, ncap);
            if (nd != nullptr) {
                b->data = nd;
                b->cap = ncap;
                return true;
            }
        }
    }
    return ag_buf_reserve(b, need);
}

AG_INLINE bool buf_emit_delim_line(ag_buf_t *b, const char *line, size_t len, bool show_count,
                                   uint64_t count, size_t hint_cap) {
    size_t need = len + 25u;
    if (AG_UNLIKELY(b->cap - b->len < need)) {
        if (!chunk_buf_reserve_hint(b, need, hint_cap)) {
            return false;
        }
    }
    char *dst = b->data + b->len;
    if (show_count) {
        dst += fmt_count_inline(dst, count);
    }
    memcpy(dst, line, len + 1u);
    b->len = (size_t)((dst + len + 1u) - b->data);
    return true;
}

static size_t chunk_mid_hint_cap(const cuniq_chunk_t *c, bool show_count, bool repeated) {
    if (!show_count || repeated) {
        return 0u;
    }
    size_t extra = (c->len >> 2) + 4096u;
    size_t hint = 0u;
    if (ckd_add(&hint, c->len, extra)) {
        return 0u;
    }
    return (hint <= CUNIQ_WAVE_SHRINK_LIMIT) ? hint : 0u;
}

static void chunk_worker_fast(cuniq_chunk_t *c) {
    const cuniq_cfg_t *cfg = c->cfg;
    uint8_t delim = c->delim;
    bool show_count = cfg->count;
    bool plain_dedup = (!cfg->count && !cfg->repeated && !cfg->unique);
    bool unique_only = (!cfg->count && !cfg->repeated && cfg->unique);
    bool span_mode = (plain_dedup || unique_only);
    size_t mid_hint = chunk_mid_hint_cap(c, show_count, cfg->repeated);

    const char *p = c->base;
    const char *end = c->base + c->len;

    const char *nl = cuniq_find_delim(p, end, delim);
    const char *prev = p;
    size_t prev_len = (nl != nullptr) ? (size_t)(nl - p) : (size_t)(end - p);
    uint64_t count = 1u;
    p = (nl != nullptr) ? (nl + 1) : end;

    // 1. Scan G_first
    const char *next_line = nullptr;
    size_t next_len = 0;
    const char *next_after = end;
    bool found_second = false;

    while (p < end) {
        if (AG_LIKELY((size_t)(end - p) > prev_len)) {
            if ((uint8_t)p[prev_len] == delim) {
                if (fast_bytes_eq(p, prev, prev_len)) {
                    count++;
                    p += prev_len + 1u;
                    continue;
                }
            }
            nl = cuniq_find_delim(p, end, delim);
            next_line = p;
            next_len = (nl != nullptr) ? (size_t)(nl - p) : (size_t)(end - p);
            next_after = (nl != nullptr) ? (nl + 1) : end;
            found_second = true;
            break;
        }
        nl = cuniq_find_delim(p, end, delim);
        size_t len = (nl != nullptr) ? (size_t)(nl - p) : (size_t)(end - p);
        if (len == prev_len && fast_bytes_eq(p, prev, len)) {
            count++;
            p = (nl != nullptr) ? (nl + 1) : end;
        } else {
            next_line = p;
            next_len = len;
            next_after = (nl != nullptr) ? (nl + 1) : end;
            found_second = true;
            break;
        }
    }

    c->first_line = prev;
    c->first_len = prev_len;
    c->first_key = prev;
    c->first_klen = prev_len;
    c->first_count = count;
    c->first_end = found_second ? next_line : end;

    if (!found_second) {
        c->single_group = true;
        return;
    }

    // 2. Scan middle groups and identify G_last
    prev = next_line;
    prev_len = next_len;
    count = 1u;
    p = next_after;

    const char *span_start = nullptr;
    const char *span_end = nullptr;

    while (p < end) {
        if (AG_LIKELY((size_t)(end - p) > prev_len)) {
            if ((uint8_t)p[prev_len] == delim) {
                if (fast_bytes_eq(p, prev, prev_len)) {
                    count++;
                    p += prev_len + 1u;
                    continue;
                }
            }
            nl = cuniq_find_delim(p, end, delim);
            size_t len = (nl != nullptr) ? (size_t)(nl - p) : (size_t)(end - p);

            // prev group is a complete middle group (guaranteed delimited by delim)
            if (span_mode) {
                if (plain_dedup || count == 1u) {
                    if (!chunk_emit_mid_span(c, &span_start, &span_end, prev,
                                             prev + prev_len + 1u)) {
                        c->oom = true;
                        return;
                    }
                }
            } else if (should_emit_group(cfg, count)) {
                if (!buf_emit_delim_line(&c->mid_buf, prev, prev_len, show_count, count,
                                         mid_hint)) {
                    c->oom = true;
                    return;
                }
            }

            prev = p;
            prev_len = len;
            count = 1u;
            p = (nl != nullptr) ? (nl + 1) : end;
            continue;
        }

        // EOF tail
        nl = cuniq_find_delim(p, end, delim);
        size_t len = (nl != nullptr) ? (size_t)(nl - p) : (size_t)(end - p);
        if (len == prev_len && fast_bytes_eq(p, prev, len)) {
            count++;
        } else {
            if (span_mode) {
                if (plain_dedup || count == 1u) {
                    if (!chunk_emit_mid_span(c, &span_start, &span_end, prev,
                                             prev + prev_len + 1u)) {
                        c->oom = true;
                        return;
                    }
                }
            } else if (should_emit_group(cfg, count)) {
                if (!buf_emit_delim_line(&c->mid_buf, prev, prev_len, show_count, count,
                                         mid_hint)) {
                    c->oom = true;
                    return;
                }
            }
            prev = p;
            prev_len = len;
            count = 1u;
        }
        p = (nl != nullptr) ? (nl + 1) : end;
    }

    if (span_mode && span_start != nullptr) {
        if (!chunk_record_span(c, span_start, (size_t)(span_end - span_start))) {
            c->oom = true;
            return;
        }
    }

    c->single_group = false;
    c->last_line = prev;
    c->last_len = prev_len;
    c->last_key = prev;
    c->last_klen = prev_len;
    c->last_count = count;
    c->last_start = prev;
    c->last_end = end;
}

static void chunk_worker_general(cuniq_chunk_t *c) {
    const cuniq_cfg_t *cfg = c->cfg;
    uint8_t delim = c->delim;
    bool fast_key = (cfg->skip_fields == 0u && cfg->skip_chars == 0u && !cfg->has_check_chars);
    bool icase = cfg->ignore_case;
    bool all_dup = cfg->all_repeated;
    bool show_count = cfg->count;
    bool plain_dedup = (!all_dup && !show_count && !cfg->repeated && !cfg->unique);
    bool unique_only = (!all_dup && !show_count && !cfg->repeated && cfg->unique);
    bool all_dup_plain = (all_dup && cfg->all_dup_mode == CUNIQ_ALL_DUP_NONE && !cfg->unique);
    bool span_mode = (plain_dedup || unique_only || all_dup_plain);
    size_t mid_hint = (!all_dup) ? chunk_mid_hint_cap(c, show_count, cfg->repeated) : 0u;

    const char *p = c->base;
    const char *end = c->base + c->len;

    const char *nl = cuniq_find_delim(p, end, delim);
    const char *group_start = p;
    const char *prev = p;
    size_t prev_len = (nl != nullptr) ? (size_t)(nl - p) : (size_t)(end - p);
    const char *prev_key = prev;
    size_t prev_klen = prev_len;
    if (!fast_key) {
        cuniq_extract_key(cfg, prev, prev_len, &prev_key, &prev_klen);
    }
    uint64_t count = 1u;
    p = (nl != nullptr) ? (nl + 1) : end;

    bool in_first = true;
    const char *span_start = nullptr;
    const char *span_end = nullptr;

    while (p < end) {
        if (fast_key && !all_dup && (size_t)(end - p) > prev_len) {
            if ((uint8_t)p[prev_len] == delim) {
                if (prev_len == 0u ||
                    (icase ? fast_icase_eq(p, prev, prev_len) : fast_bytes_eq(p, prev, prev_len))) {
                    count++;
                    p += prev_len + 1u;
                    continue;
                }
            }
            nl = cuniq_find_delim(p, end, delim);
            size_t len = (nl != nullptr) ? (size_t)(nl - p) : (size_t)(end - p);
            if (in_first) {
                c->first_line = prev;
                c->first_len = prev_len;
                c->first_key = prev_key;
                c->first_klen = prev_klen;
                c->first_count = count;
                c->first_end = p;
                in_first = false;
            } else if (plain_dedup || unique_only) {
                if (plain_dedup || count == 1u) {
                    if (!chunk_emit_mid_span(c, &span_start, &span_end, prev,
                                             prev + prev_len + 1u)) {
                        c->oom = true;
                        return;
                    }
                }
            } else if (should_emit_group(cfg, count)) {
                if (!buf_emit_delim_line(&c->mid_buf, prev, prev_len, show_count, count,
                                         mid_hint)) {
                    c->oom = true;
                    return;
                }
            }
            group_start = p;
            prev = p;
            prev_len = len;
            prev_key = p;
            prev_klen = len;
            count = 1u;
            p = (nl != nullptr) ? (nl + 1) : end;
            continue;
        }

        nl = cuniq_find_delim(p, end, delim);
        size_t len = (nl != nullptr) ? (size_t)(nl - p) : (size_t)(end - p);
        const char *key = p;
        size_t klen = len;
        if (!fast_key) {
            cuniq_extract_key(cfg, p, len, &key, &klen);
        }

        if (keys_equal(key, klen, prev_key, prev_klen, icase)) {
            count++;
        } else {
            if (in_first) {
                c->first_line = prev;
                c->first_len = prev_len;
                c->first_key = prev_key;
                c->first_klen = prev_klen;
                c->first_count = count;
                c->first_end = p;
                in_first = false;
            } else if (!all_dup) {
                if (plain_dedup || unique_only) {
                    if (plain_dedup || count == 1u) {
                        if (!chunk_emit_mid_span(c, &span_start, &span_end, prev,
                                                 prev + prev_len + 1u)) {
                            c->oom = true;
                            return;
                        }
                    }
                } else if (should_emit_group(cfg, count)) {
                    if (!buf_emit_delim_line(&c->mid_buf, prev, prev_len, show_count, count,
                                             mid_hint)) {
                        c->oom = true;
                        return;
                    }
                }
            } else if (count >= 2u) {
                c->mid_has_dup_group = true;
                if (all_dup_plain) {
                    if (!chunk_emit_mid_span(c, &span_start, &span_end, group_start, p)) {
                        c->oom = true;
                        return;
                    }
                } else {
                    if (cfg->all_dup_mode == CUNIQ_ALL_DUP_PREPEND ||
                        (cfg->all_dup_mode == CUNIQ_ALL_DUP_SEPARATE && c->mid_buf.len > 0u)) {
                        if (!ag_buf_append_ch(&c->mid_buf, (char)delim)) {
                            c->oom = true;
                            return;
                        }
                    }
                    const char *emit_start =
                        cfg->unique ? (group_start + prev_len + 1u) : group_start;
                    if (!ag_buf_append(&c->mid_buf, emit_start, (size_t)(p - emit_start))) {
                        c->oom = true;
                        return;
                    }
                }
            }

            group_start = p;
            prev = p;
            prev_len = len;
            prev_key = key;
            prev_klen = klen;
            count = 1u;
        }
        p = (nl != nullptr) ? (nl + 1) : end;
    }

    if (span_mode && span_start != nullptr) {
        if (!chunk_record_span(c, span_start, (size_t)(span_end - span_start))) {
            c->oom = true;
            return;
        }
    }

    if (in_first) {
        c->first_line = prev;
        c->first_len = prev_len;
        c->first_key = prev_key;
        c->first_klen = prev_klen;
        c->first_count = count;
        c->first_end = end;
        c->single_group = true;
    } else {
        c->single_group = false;
        c->last_line = prev;
        c->last_len = prev_len;
        c->last_key = prev_key;
        c->last_klen = prev_klen;
        c->last_count = count;
        c->last_start = group_start;
        c->last_end = end;
    }
}

static bool pread_exact(int fd, char *buf, size_t len, off_t off, size_t *got_out, int *err_out) {
    size_t got = 0;
    while (got < len) {
        ssize_t n = 0;
        do {
            n = pread(fd, buf + got, len - got, off + (off_t)got);
        } while (n < 0 && errno == EINTR);
        if (n < 0) {
            *err_out = errno;
            return false;
        }
        if (n == 0) {
            break;
        }
        got += (size_t)n;
    }
    *got_out = got;
    return true;
}

static void chunk_worker_pread(cuniq_chunk_t *c) {
    c->single_group = false;
    c->oom = false;
    c->io_err = false;
    c->err_no = 0;
    c->mid_buf.len = 0;
    c->mid_span_len = 0;
    c->mid_has_dup_group = false;

    if (c->empty || c->raw_start >= c->raw_end) {
        c->empty = true;
        return;
    }

    size_t read_from = (c->raw_start > 0u) ? (c->raw_start - 1u) : 0u;
    size_t extra = 0u;
    if (c->raw_end < c->fsize) {
        size_t rem_file = c->fsize - c->raw_end;
        extra = (rem_file < CUNIQ_WAVE_OVERLAP) ? rem_file : CUNIQ_WAVE_OVERLAP;
    }
    size_t init_want = (c->raw_end - read_from) + extra;

    if (c->in_cap < init_want) {
        size_t min_cap = CUNIQ_WAVE_SLICE_SIZE + CUNIQ_WAVE_OVERLAP + 1u;
        size_t ncap = (init_want < min_cap) ? min_cap : init_want;
        free(c->in_buf);
        c->in_buf = (char *)malloc(ncap);
        if (c->in_buf == nullptr) {
            c->in_cap = 0;
            c->oom = true;
            return;
        }
        c->in_cap = ncap;
    }

    size_t got = 0;
    if (!pread_exact(c->fd, c->in_buf, init_want, (off_t)read_from, &got, &c->err_no)) {
        c->io_err = true;
        return;
    }
    if (got == 0u) {
        c->empty = true;
        return;
    }

    // 1. Line-aligned start: boundary(raw_start) - read_from.
    //    For raw_start > 0, this slice is non-empty iff a delim exists in
    //    file[raw_start - 1 .. raw_end - 2], i.e. in_buf[0 .. raw_end - raw_start).
    size_t start_off = 0u;
    if (c->raw_start > 0u) {
        size_t scan_lim = c->raw_end - c->raw_start;
        if (scan_lim > got) {
            scan_lim = got;
        }
        const char *nl = cuniq_find_delim(c->in_buf, c->in_buf + scan_lim, c->delim);
        if (nl == nullptr) {
            c->empty = true;
            return;
        }
        start_off = (size_t)(nl - c->in_buf) + 1u;
    }

    // 2. Line-aligned end: boundary(raw_end) - read_from.
    size_t end_off = got;
    if (c->raw_end < c->fsize) {
        size_t tail_probe = (c->raw_end - 1u) - read_from;
        if (tail_probe < got) {
            const char *nl = cuniq_find_delim(c->in_buf + tail_probe, c->in_buf + got, c->delim);
            if (nl != nullptr) {
                end_off = (size_t)(nl - c->in_buf) + 1u;
            } else {
                // Rare: line crossing raw_end exceeds CUNIQ_WAVE_OVERLAP; extend until delim/EOF.
                size_t file_pos = read_from + got;
                size_t search_from = got;
                bool found = false;
                while (file_pos < c->fsize && !found) {
                    size_t step = c->fsize - file_pos;
                    if (step > 64u * 1024u) {
                        step = 64u * 1024u;
                    }
                    if (got + step > c->in_cap) {
                        size_t ncap = 0;
                        if (ckd_mul(&ncap, c->in_cap, 2u)) {
                            c->oom = true;
                            return;
                        }
                        if (ncap < got + step) {
                            ncap = got + step;
                        }
                        char *nb = (char *)realloc(c->in_buf, ncap);
                        if (nb == nullptr) {
                            c->oom = true;
                            return;
                        }
                        c->in_buf = nb;
                        c->in_cap = ncap;
                    }
                    size_t got2 = 0;
                    if (!pread_exact(c->fd, c->in_buf + got, step, (off_t)file_pos, &got2,
                                     &c->err_no)) {
                        c->io_err = true;
                        return;
                    }
                    if (got2 == 0u) {
                        break;
                    }
                    got += got2;
                    file_pos += got2;
                    const char *nl2 =
                        cuniq_find_delim(c->in_buf + search_from, c->in_buf + got, c->delim);
                    if (nl2 != nullptr) {
                        end_off = (size_t)(nl2 - c->in_buf) + 1u;
                        found = true;
                    } else {
                        search_from = got;
                    }
                }
                if (!found) {
                    end_off = got;
                }
            }
        }
    }

    if (end_off <= start_off) {
        c->empty = true;
        return;
    }

    c->base = c->in_buf + start_off;
    c->len = end_off - start_off;

    const cuniq_cfg_t *cfg = c->cfg;
    if (!cfg->ignore_case && cfg->skip_fields == 0u && cfg->skip_chars == 0u &&
        !cfg->has_check_chars && !cfg->all_repeated) {
        chunk_worker_fast(c);
    } else {
        chunk_worker_general(c);
    }
}

typedef struct {
    alignas(AG_CACHE_LINE) _Atomic size_t next_idx;
    alignas(AG_CACHE_LINE) _Atomic bool abort_flag;
    alignas(AG_CACHE_LINE) _Atomic bool ready_waiter;
    alignas(AG_CACHE_LINE) pthread_mutex_t wait_mu;
    pthread_cond_t cv_ready;
    size_t total_slices;
    size_t fsize;
    cuniq_chunk_t slots[CUNIQ_RING_SLOTS];
} cuniq_ring_ctx_t;

static void *ring_worker_main(void *arg) {
    cuniq_ring_ctx_t *ctx = (cuniq_ring_ctx_t *)arg;
    for (;;) {
        if (atomic_load_explicit(&ctx->abort_flag, memory_order_acquire)) {
            break;
        }
        size_t idx = atomic_fetch_add_explicit(&ctx->next_idx, 1u, memory_order_relaxed);
        if (idx >= ctx->total_slices) {
            break;
        }

        cuniq_chunk_t *c = &ctx->slots[idx & CUNIQ_RING_MASK];
        bool slot_free = false;
        for (uint32_t s = 0u; s < CUNIQ_RING_SPIN_ITERS; ++s) {
            if (atomic_load_explicit(&c->free_idx, memory_order_acquire) >= idx) {
                slot_free = true;
                break;
            }
            if (atomic_load_explicit(&ctx->abort_flag, memory_order_acquire)) {
                return nullptr;
            }
            cuniq_cpu_pause();
        }
        if (!slot_free) {
            (void)pthread_mutex_lock(&ctx->wait_mu);
            atomic_fetch_add_explicit(&c->space_waiters, 1u, memory_order_seq_cst);
            while (atomic_load_explicit(&c->free_idx, memory_order_seq_cst) < idx &&
                   !atomic_load_explicit(&ctx->abort_flag, memory_order_seq_cst)) {
                (void)pthread_cond_wait(&c->cv_space, &ctx->wait_mu);
            }
            atomic_fetch_sub_explicit(&c->space_waiters, 1u, memory_order_release);
            (void)pthread_mutex_unlock(&ctx->wait_mu);
        }
        if (atomic_load_explicit(&ctx->abort_flag, memory_order_acquire)) {
            break;
        }

        size_t r_start = idx * CUNIQ_WAVE_SLICE_SIZE;
        size_t r_end = (ctx->fsize - r_start > CUNIQ_WAVE_SLICE_SIZE)
                           ? (r_start + CUNIQ_WAVE_SLICE_SIZE)
                           : ctx->fsize;
        c->raw_start = r_start;
        c->raw_end = r_end;
        c->empty = (r_start >= r_end);

        chunk_worker_pread(c);
        atomic_store_explicit(&c->ready_idx, idx + 1u, memory_order_seq_cst);
        if (AG_UNLIKELY(atomic_load_explicit(&ctx->ready_waiter, memory_order_seq_cst))) {
            (void)pthread_mutex_lock(&ctx->wait_mu);
            (void)pthread_cond_signal(&ctx->cv_ready);
            (void)pthread_mutex_unlock(&ctx->wait_mu);
        }
    }
    return nullptr;
}

typedef struct {
    bool active;
    bool all_dup_emitted;
    ag_buf_t line_buf;
    size_t key_off;
    size_t key_len;
    uint64_t count;
} cuniq_wave_pend_t;

static bool emit_raw_slice_delim(cuniq_out_t *out, const char *start, const char *end,
                                 uint8_t delim) {
    if (end <= start) {
        return true;
    }
    if (!out_write_bytes(out, start, (size_t)(end - start))) {
        return false;
    }
    if ((uint8_t)end[-1] != delim) {
        return out_write_byte(out, delim);
    }
    return true;
}

static bool wave_pend_set(cuniq_wave_pend_t *p, const char *line, size_t len, const char *key,
                          size_t klen, uint64_t count, bool emitted) {
    p->line_buf.len = 0;
    if (len > 0u && !ag_buf_append(&p->line_buf, line, len)) {
        return false;
    }
    p->active = true;
    p->all_dup_emitted = emitted;
    p->key_off = (size_t)(key - line);
    p->key_len = klen;
    p->count = count;
    return true;
}

static bool wave_pend_finish(cuniq_out_t *out, const cuniq_cfg_t *cfg, uint8_t delim,
                             cuniq_wave_pend_t *p) {
    if (!p->active) {
        return true;
    }
    p->active = false;
    if (cfg->all_repeated) {
        return true;
    }
    if (!should_emit_group(cfg, p->count)) {
        return true;
    }
    const char *pline = (p->line_buf.len > 0u) ? p->line_buf.data : "";
    return out_emit_line(out, pline, p->line_buf.len, delim, cfg->count, p->count);
}

static bool wave_pend_start_from_group(cuniq_out_t *out, const cuniq_cfg_t *cfg, uint8_t delim,
                                       cuniq_wave_pend_t *p, bool *any_dup_group, const char *line,
                                       size_t len, const char *key, size_t klen, uint64_t count,
                                       const char *slice_start, const char *slice_end,
                                       bool *oom_out) {
    bool emitted = false;
    if (cfg->all_repeated && count >= 2u) {
        if (cfg->all_dup_mode == CUNIQ_ALL_DUP_PREPEND ||
            (cfg->all_dup_mode == CUNIQ_ALL_DUP_SEPARATE && *any_dup_group)) {
            if (!out_write_byte(out, delim)) {
                return false;
            }
        }
        *any_dup_group = true;
        const char *es = cfg->unique ? (slice_start + len + 1u) : slice_start;
        if (!emit_raw_slice_delim(out, es, slice_end, delim)) {
            return false;
        }
        emitted = true;
    }
    if (!wave_pend_set(p, line, len, key, klen, count, emitted)) {
        *oom_out = true;
        return false;
    }
    return true;
}

static bool emit_chunk_middle(cuniq_out_t *out, const cuniq_cfg_t *cfg, uint8_t delim,
                              const cuniq_chunk_t *c, bool *any_dup_group) {
    if (cfg->all_repeated) {
        if (c->mid_has_dup_group) {
            if (cfg->all_dup_mode == CUNIQ_ALL_DUP_SEPARATE && *any_dup_group) {
                if (!out_write_byte(out, delim)) {
                    return false;
                }
            }
            *any_dup_group = true;
        }
    }

    size_t buf_pos = 0;
    for (size_t i = 0; i < c->mid_span_len; ++i) {
        const cuniq_zc_span_t *sp = &c->mid_spans[i];
        if (sp->mid_buf_off > buf_pos) {
            if (!out_write_bytes(out, c->mid_buf.data + buf_pos, sp->mid_buf_off - buf_pos)) {
                return false;
            }
            buf_pos = sp->mid_buf_off;
        }
        if (!out_write_bytes(out, sp->ptr, sp->len)) {
            return false;
        }
    }
    if (c->mid_buf.len > buf_pos) {
        if (!out_write_bytes(out, c->mid_buf.data + buf_pos, c->mid_buf.len - buf_pos)) {
            return false;
        }
    }
    return true;
}

static int run_adjacent_stream(const cuniq_cfg_t *cfg, int in_fd, cuniq_out_t *out);

static int run_adjacent_pread_parallel(const cuniq_cfg_t *cfg, int in_fd, size_t fsize,
                                       cuniq_out_t *out) {
    uint32_t threads = cuniq_detect_threads();
    if (threads < 2u) {
        return run_adjacent_stream(cfg, in_fd, out);
    }

    size_t total_slices = (fsize > 0u) ? ((fsize - 1u) / CUNIQ_WAVE_SLICE_SIZE + 1u) : 0u;
    if (total_slices < 2u) {
        return run_adjacent_stream(cfg, in_fd, out);
    }

    void *ctx_raw = nullptr;
    if (posix_memalign(&ctx_raw, AG_CACHE_LINE, sizeof(cuniq_ring_ctx_t)) != 0 ||
        ctx_raw == nullptr) {
        fprintf(stderr, "cuniq: out of memory\n");
        return 1;
    }
    cuniq_ring_ctx_t *ctx = (cuniq_ring_ctx_t *)ctx_raw;
    memset(ctx, 0, sizeof(*ctx));

    uint8_t delim = cfg->zero_terminated ? 0u : (uint8_t)'\n';
    atomic_init(&ctx->next_idx, 0u);
    atomic_init(&ctx->abort_flag, false);
    atomic_init(&ctx->ready_waiter, false);
    (void)pthread_mutex_init(&ctx->wait_mu, nullptr);
    (void)pthread_cond_init(&ctx->cv_ready, nullptr);
    ctx->total_slices = total_slices;
    ctx->fsize = fsize;

    for (size_t s = 0; s < CUNIQ_RING_SLOTS; ++s) {
        cuniq_chunk_t *c = &ctx->slots[s];
        atomic_init(&c->ready_idx, 0u);
        atomic_init(&c->free_idx, s);
        atomic_init(&c->space_waiters, 0u);
        (void)pthread_cond_init(&c->cv_space, nullptr);
        c->cfg = cfg;
        c->fd = in_fd;
        c->fsize = fsize;
        c->delim = delim;
        ag_buf_init(&c->mid_buf);
    }

    uint32_t want_workers = threads;
    if ((size_t)want_workers > total_slices) {
        want_workers = (uint32_t)total_slices;
    }

    pthread_attr_t attr;
    bool have_attr = (pthread_attr_init(&attr) == 0);
#if defined(__APPLE__)
    if (have_attr) {
        (void)pthread_attr_set_qos_class_np(&attr, QOS_CLASS_USER_INITIATED, 0);
    }
#endif
    const pthread_attr_t *attr_ptr = have_attr ? &attr : nullptr;

    pthread_t tids[CUNIQ_MAX_RING_WORKERS];
    uint32_t n_workers = 0;
    for (uint32_t k = 0; k < want_workers; ++k) {
        if (pthread_create(&tids[k], attr_ptr, ring_worker_main, ctx) == 0) {
            n_workers++;
        } else {
            break;
        }
    }
    if (have_attr) {
        (void)pthread_attr_destroy(&attr);
    }

    if (n_workers == 0u) {
        for (size_t s = 0; s < CUNIQ_RING_SLOTS; ++s) {
            (void)pthread_cond_destroy(&ctx->slots[s].cv_space);
        }
        (void)pthread_cond_destroy(&ctx->cv_ready);
        (void)pthread_mutex_destroy(&ctx->wait_mu);
        free(ctx);
        return run_adjacent_stream(cfg, in_fd, out);
    }

    cuniq_wave_pend_t pend;
    memset(&pend, 0, sizeof(pend));
    ag_buf_init(&pend.line_buf);
    bool any_dup_group = false;

    int rc = 0;
    bool ok = true;

    for (size_t idx = 0; idx < total_slices && ok; ++idx) {
        cuniq_chunk_t *c = &ctx->slots[idx & CUNIQ_RING_MASK];

        bool slot_ready = false;
        for (uint32_t s = 0u; s < CUNIQ_RING_SPIN_ITERS; ++s) {
            if (atomic_load_explicit(&c->ready_idx, memory_order_acquire) >= idx + 1u) {
                slot_ready = true;
                break;
            }
            cuniq_cpu_pause();
        }
        if (!slot_ready) {
            (void)pthread_mutex_lock(&ctx->wait_mu);
            atomic_store_explicit(&ctx->ready_waiter, true, memory_order_seq_cst);
            while (atomic_load_explicit(&c->ready_idx, memory_order_seq_cst) < idx + 1u) {
                (void)pthread_cond_wait(&ctx->cv_ready, &ctx->wait_mu);
            }
            atomic_store_explicit(&ctx->ready_waiter, false, memory_order_release);
            (void)pthread_mutex_unlock(&ctx->wait_mu);
        }

        if (c->oom) {
            fprintf(stderr, "cuniq: out of memory\n");
            rc = 1;
            ok = false;
            break;
        }
        if (c->io_err) {
            fprintf(stderr, "cuniq: read error: %s\n", strerror(c->err_no));
            rc = 1;
            ok = false;
            break;
        }

        if (!c->empty) {
            bool merged = false;
            if (pend.active) {
                const char *pline = (pend.line_buf.len > 0u) ? pend.line_buf.data : "";
                const char *pkey = pline + pend.key_off;
                merged =
                    keys_equal(pkey, pend.key_len, c->first_key, c->first_klen, cfg->ignore_case);
            }

            if (merged) {
                pend.count += c->first_count;
                if (cfg->all_repeated) {
                    if (!pend.all_dup_emitted) {
                        if (cfg->all_dup_mode == CUNIQ_ALL_DUP_PREPEND ||
                            (cfg->all_dup_mode == CUNIQ_ALL_DUP_SEPARATE && any_dup_group)) {
                            if (!out_write_byte(out, delim)) {
                                rc = out->epipe ? 0 : 1;
                                ok = false;
                            }
                        }
                        if (ok) {
                            any_dup_group = true;
                            pend.all_dup_emitted = true;
                            if (!cfg->unique) {
                                const char *pline =
                                    (pend.line_buf.len > 0u) ? pend.line_buf.data : "";
                                if (!out_emit_line(out, pline, pend.line_buf.len, delim, false,
                                                   0u)) {
                                    rc = out->epipe ? 0 : 1;
                                    ok = false;
                                }
                            }
                        }
                    }
                    if (ok && !emit_raw_slice_delim(out, c->base, c->first_end, delim)) {
                        rc = out->epipe ? 0 : 1;
                        ok = false;
                    }
                }
                if (ok && !c->single_group) {
                    if (!wave_pend_finish(out, cfg, delim, &pend) ||
                        !emit_chunk_middle(out, cfg, delim, c, &any_dup_group)) {
                        rc = out->epipe ? 0 : 1;
                        ok = false;
                    } else {
                        bool oom = false;
                        if (!wave_pend_start_from_group(out, cfg, delim, &pend, &any_dup_group,
                                                        c->last_line, c->last_len, c->last_key,
                                                        c->last_klen, c->last_count, c->last_start,
                                                        c->last_end, &oom)) {
                            if (oom) {
                                fprintf(stderr, "cuniq: out of memory\n");
                                rc = 1;
                            } else {
                                rc = out->epipe ? 0 : 1;
                            }
                            ok = false;
                        }
                    }
                }
            } else {
                if (!wave_pend_finish(out, cfg, delim, &pend)) {
                    rc = out->epipe ? 0 : 1;
                    ok = false;
                } else if (c->single_group) {
                    bool oom = false;
                    if (!wave_pend_start_from_group(out, cfg, delim, &pend, &any_dup_group,
                                                    c->first_line, c->first_len, c->first_key,
                                                    c->first_klen, c->first_count, c->base,
                                                    c->first_end, &oom)) {
                        if (oom) {
                            fprintf(stderr, "cuniq: out of memory\n");
                            rc = 1;
                        } else {
                            rc = out->epipe ? 0 : 1;
                        }
                        ok = false;
                    }
                } else {
                    // Complete first group: emit directly without copying to pend
                    if (!cfg->all_repeated) {
                        if (should_emit_group(cfg, c->first_count)) {
                            if (!out_emit_line(out, c->first_line, c->first_len, delim, cfg->count,
                                               c->first_count)) {
                                rc = out->epipe ? 0 : 1;
                                ok = false;
                            }
                        }
                    } else if (c->first_count >= 2u) {
                        if (cfg->all_dup_mode == CUNIQ_ALL_DUP_PREPEND ||
                            (cfg->all_dup_mode == CUNIQ_ALL_DUP_SEPARATE && any_dup_group)) {
                            if (!out_write_byte(out, delim)) {
                                rc = out->epipe ? 0 : 1;
                                ok = false;
                            }
                        }
                        if (ok) {
                            any_dup_group = true;
                            const char *es = cfg->unique ? (c->base + c->first_len + 1u) : c->base;
                            if (!emit_raw_slice_delim(out, es, c->first_end, delim)) {
                                rc = out->epipe ? 0 : 1;
                                ok = false;
                            }
                        }
                    }
                    if (ok && !emit_chunk_middle(out, cfg, delim, c, &any_dup_group)) {
                        rc = out->epipe ? 0 : 1;
                        ok = false;
                    }
                    if (ok) {
                        bool oom = false;
                        if (!wave_pend_start_from_group(out, cfg, delim, &pend, &any_dup_group,
                                                        c->last_line, c->last_len, c->last_key,
                                                        c->last_klen, c->last_count, c->last_start,
                                                        c->last_end, &oom)) {
                            if (oom) {
                                fprintf(stderr, "cuniq: out of memory\n");
                                rc = 1;
                            } else {
                                rc = out->epipe ? 0 : 1;
                            }
                            ok = false;
                        }
                    }
                }
            }
        }

        if (!ok) {
            break;
        }

        // Release oversized transient buffers (e.g. after a giant >1 MiB line)
        if (c->in_cap > CUNIQ_WAVE_SHRINK_LIMIT) {
            free(c->in_buf);
            c->in_buf = nullptr;
            c->in_cap = 0;
        }
        if (c->mid_buf.cap > CUNIQ_WAVE_SHRINK_LIMIT) {
            ag_buf_destroy(&c->mid_buf);
        }

        // Release ring slot for slice (idx + CUNIQ_RING_SLOTS)
        atomic_store_explicit(&c->free_idx, idx + CUNIQ_RING_SLOTS, memory_order_seq_cst);
        if (AG_UNLIKELY(atomic_load_explicit(&c->space_waiters, memory_order_seq_cst) > 0u)) {
            (void)pthread_mutex_lock(&ctx->wait_mu);
            (void)pthread_cond_broadcast(&c->cv_space);
            (void)pthread_mutex_unlock(&ctx->wait_mu);
        }
    }

    if (!ok) {
        atomic_store_explicit(&ctx->abort_flag, true, memory_order_seq_cst);
        (void)pthread_mutex_lock(&ctx->wait_mu);
        for (size_t s = 0; s < CUNIQ_RING_SLOTS; ++s) {
            (void)pthread_cond_broadcast(&ctx->slots[s].cv_space);
        }
        (void)pthread_mutex_unlock(&ctx->wait_mu);
    } else if (pend.active) {
        if (!wave_pend_finish(out, cfg, delim, &pend)) {
            rc = out->epipe ? 0 : 1;
        }
    }

    for (uint32_t k = 0; k < n_workers; ++k) {
        (void)pthread_join(tids[k], nullptr);
    }

    ag_buf_destroy(&pend.line_buf);
    for (size_t s = 0; s < CUNIQ_RING_SLOTS; ++s) {
        free(ctx->slots[s].in_buf);
        ag_buf_destroy(&ctx->slots[s].mid_buf);
        free(ctx->slots[s].mid_spans);
        (void)pthread_cond_destroy(&ctx->slots[s].cv_space);
    }
    (void)pthread_cond_destroy(&ctx->cv_ready);
    (void)pthread_mutex_destroy(&ctx->wait_mu);
    free(ctx);
    return rc;
}

typedef struct {
    bool has_prev;
    bool prev_in_rbuf;
    const char *prev_ptr;
    size_t prev_len;
    size_t prev_key_off;
    size_t prev_key_len;
    uint64_t count;
    bool any_dup_group;
    ag_buf_t prev_buf;
} stream_adj_state_t;

static bool stream_evacuate_prev(stream_adj_state_t *st) {
    if (!st->has_prev || !st->prev_in_rbuf) {
        return true;
    }
    if (st->prev_len == 0u) {
        st->prev_ptr = "";
        st->prev_in_rbuf = false;
        return true;
    }
    st->prev_buf.len = 0;
    if (!ag_buf_append(&st->prev_buf, st->prev_ptr, st->prev_len)) {
        return false;
    }
    st->prev_ptr = st->prev_buf.data;
    st->prev_in_rbuf = false;
    return true;
}

static bool stream_adj_process_line(const cuniq_cfg_t *cfg, stream_adj_state_t *st,
                                    const char *line, size_t len, bool fast_key, uint8_t delim,
                                    cuniq_out_t *out) {
    const char *key = line;
    size_t klen = len;
    if (!fast_key) {
        cuniq_extract_key(cfg, line, len, &key, &klen);
    }
    size_t koff = (size_t)(key - line);

    if (cfg->group_mode != CUNIQ_GROUP_NONE) {
        if (!st->has_prev) {
            if (cfg->group_mode == CUNIQ_GROUP_PREPEND || cfg->group_mode == CUNIQ_GROUP_BOTH) {
                if (!out_write_byte(out, delim)) {
                    return false;
                }
            }
            if (!out_emit_line(out, line, len, delim, false, 0u)) {
                return false;
            }
            st->has_prev = true;
            st->prev_in_rbuf = true;
            st->prev_ptr = line;
            st->prev_len = len;
            st->prev_key_off = koff;
            st->prev_key_len = klen;
            st->count = 1u;
            return true;
        }

        const char *prev_key = st->prev_ptr + st->prev_key_off;
        if (keys_equal(key, klen, prev_key, st->prev_key_len, cfg->ignore_case)) {
            st->count++;
            return out_emit_line(out, line, len, delim, false, 0u);
        }

        if (!out_write_byte(out, delim)) {
            return false;
        }
        if (!out_emit_line(out, line, len, delim, false, 0u)) {
            return false;
        }
        st->prev_in_rbuf = true;
        st->prev_ptr = line;
        st->prev_len = len;
        st->prev_key_off = koff;
        st->prev_key_len = klen;
        st->count = 1u;
        return true;
    }

    if (!st->has_prev) {
        st->has_prev = true;
        st->prev_in_rbuf = true;
        st->prev_ptr = line;
        st->prev_len = len;
        st->prev_key_off = koff;
        st->prev_key_len = klen;
        st->count = 1u;
        return true;
    }

    const char *prev_key = st->prev_ptr + st->prev_key_off;
    if (keys_equal(key, klen, prev_key, st->prev_key_len, cfg->ignore_case)) {
        st->count++;
        if (cfg->all_repeated) {
            if (st->count == 2u) {
                if (cfg->all_dup_mode == CUNIQ_ALL_DUP_PREPEND ||
                    (cfg->all_dup_mode == CUNIQ_ALL_DUP_SEPARATE && st->any_dup_group)) {
                    if (!out_write_byte(out, delim)) {
                        return false;
                    }
                }
                st->any_dup_group = true;
                if (!cfg->unique) {
                    if (!out_emit_line(out, st->prev_ptr, st->prev_len, delim, false, 0u)) {
                        return false;
                    }
                }
            }
            if (!out_emit_line(out, line, len, delim, false, 0u)) {
                return false;
            }
        }
        return true;
    }

    if (!cfg->all_repeated && should_emit_group(cfg, st->count)) {
        if (!out_emit_line(out, st->prev_ptr, st->prev_len, delim, cfg->count, st->count)) {
            return false;
        }
    }
    st->prev_in_rbuf = true;
    st->prev_ptr = line;
    st->prev_len = len;
    st->prev_key_off = koff;
    st->prev_key_len = klen;
    st->count = 1u;
    return true;
}

// Fast 256 KiB chunked streaming adjacent path: full-line key, case-sensitive, no -D.
// Uses suffix-first equality, bounded delimiter scans, and zero-copy span coalescing inside rbuf.
static int run_adjacent_stream_fast(const cuniq_cfg_t *cfg, int in_fd, cuniq_out_t *out) {
    uint8_t delim = cfg->zero_terminated ? 0u : (uint8_t)'\n';
    bool show_count = cfg->count;
    bool plain_dedup = (!cfg->count && !cfg->repeated && !cfg->unique);
    bool unique_only = (!cfg->count && !cfg->repeated && cfg->unique);
    bool span_mode = (plain_dedup || unique_only);

    size_t rcap = CUNIQ_IO_BUF_SIZE;
    char *rbuf = (char *)malloc(rcap);
    if (rbuf == nullptr) {
        fprintf(stderr, "cuniq: out of memory\n");
        return 1;
    }

    stream_adj_state_t st;
    memset(&st, 0, sizeof(st));
    ag_buf_init(&st.prev_buf);

    size_t fill = 0;
    bool eof = false;
    int rc = 0;

    for (;;) {
        size_t complete_end = 0;
        if (eof) {
            complete_end = fill;
        } else if (fill > 0u) {
            size_t scan = fill;
            while (scan > 0u && (uint8_t)rbuf[scan - 1u] != delim) {
                scan--;
            }
            complete_end = scan;
        }

        const char *p = rbuf;
        const char *end = rbuf + complete_end;
        const char *span_start = nullptr;
        const char *span_end = nullptr;

        if (!st.has_prev && p < end) {
            const char *nl = cuniq_find_delim(p, end, delim);
            st.has_prev = true;
            st.prev_in_rbuf = true;
            st.prev_ptr = p;
            st.prev_len = (nl != nullptr) ? (size_t)(nl - p) : (size_t)(end - p);
            st.count = 1u;
            p = (nl != nullptr) ? (nl + 1) : end;
        }

        while (p < end) {
            if (AG_LIKELY((size_t)(end - p) > st.prev_len)) {
                if ((uint8_t)p[st.prev_len] == delim) {
                    if (fast_bytes_eq(p, st.prev_ptr, st.prev_len)) {
                        st.count++;
                        p += st.prev_len + 1u;
                        continue;
                    }
                }
                const char *nl = cuniq_find_delim(p, end, delim);
                size_t len = (nl != nullptr) ? (size_t)(nl - p) : (size_t)(end - p);
                if (span_mode) {
                    if (plain_dedup || st.count == 1u) {
                        if (st.prev_in_rbuf) {
                            if (span_end == st.prev_ptr) {
                                span_end = st.prev_ptr + st.prev_len + 1u;
                            } else {
                                if (span_start != nullptr &&
                                    !out_write_bytes(out, span_start,
                                                     (size_t)(span_end - span_start))) {
                                    rc = out->epipe ? 0 : 1;
                                    goto cleanup;
                                }
                                span_start = st.prev_ptr;
                                span_end = st.prev_ptr + st.prev_len + 1u;
                            }
                        } else {
                            if (!out_emit_line(out, st.prev_ptr, st.prev_len, delim, false, 0u)) {
                                rc = out->epipe ? 0 : 1;
                                goto cleanup;
                            }
                        }
                    }
                } else if (should_emit_group(cfg, st.count)) {
                    if (!out_emit_line(out, st.prev_ptr, st.prev_len, delim, show_count,
                                       st.count)) {
                        rc = out->epipe ? 0 : 1;
                        goto cleanup;
                    }
                }
                st.prev_ptr = p;
                st.prev_len = len;
                st.prev_in_rbuf = true;
                st.count = 1u;
                p = (nl != nullptr) ? (nl + 1) : end;
                continue;
            }

            // Tail inside current buffer: remaining bytes <= st.prev_len
            const char *nl = cuniq_find_delim(p, end, delim);
            size_t len = (nl != nullptr) ? (size_t)(nl - p) : (size_t)(end - p);
            if (len == st.prev_len && fast_bytes_eq(p, st.prev_ptr, len)) {
                st.count++;
            } else {
                if (span_mode) {
                    if (plain_dedup || st.count == 1u) {
                        if (span_start != nullptr) {
                            if (!out_write_bytes(out, span_start,
                                                 (size_t)(span_end - span_start))) {
                                rc = out->epipe ? 0 : 1;
                                goto cleanup;
                            }
                            span_start = nullptr;
                            span_end = nullptr;
                        }
                        if (!out_emit_line(out, st.prev_ptr, st.prev_len, delim, false, 0u)) {
                            rc = out->epipe ? 0 : 1;
                            goto cleanup;
                        }
                    }
                } else if (should_emit_group(cfg, st.count)) {
                    if (!out_emit_line(out, st.prev_ptr, st.prev_len, delim, show_count,
                                       st.count)) {
                        rc = out->epipe ? 0 : 1;
                        goto cleanup;
                    }
                }
                st.prev_ptr = p;
                st.prev_len = len;
                st.prev_in_rbuf = true;
                st.count = 1u;
            }
            p = (nl != nullptr) ? (nl + 1) : end;
        }

        if (span_mode && span_start != nullptr) {
            if (!out_write_bytes(out, span_start, (size_t)(span_end - span_start))) {
                rc = out->epipe ? 0 : 1;
                goto cleanup;
            }
        }

        if (eof) {
            break;
        }

        if (!stream_evacuate_prev(&st)) {
            fprintf(stderr, "cuniq: out of memory\n");
            rc = 1;
            goto cleanup;
        }

        size_t rem = fill - complete_end;
        if (rem > 0u && complete_end > 0u) {
            memmove(rbuf, rbuf + complete_end, rem);
        }
        fill = rem;

        if (fill == rcap) {
            size_t ncap = 0;
            if (ckd_mul(&ncap, rcap, 2u)) {
                fprintf(stderr, "cuniq: line too long\n");
                rc = 1;
                goto cleanup;
            }
            char *nb = (char *)realloc(rbuf, ncap);
            if (nb == nullptr) {
                fprintf(stderr, "cuniq: out of memory\n");
                rc = 1;
                goto cleanup;
            }
            rbuf = nb;
            rcap = ncap;
        }

        ssize_t n = 0;
        do {
            n = read(in_fd, rbuf + fill, rcap - fill);
        } while (n < 0 && errno == EINTR);

        if (n < 0) {
            fprintf(stderr, "cuniq: read error: %s\n", strerror(errno));
            rc = 1;
            goto cleanup;
        }
        if (n == 0) {
            eof = true;
        } else {
            fill += (size_t)n;
        }
    }

    if (st.has_prev && (plain_dedup || should_emit_group(cfg, st.count))) {
        if (!out_emit_line(out, st.prev_ptr, st.prev_len, delim, show_count, st.count)) {
            rc = out->epipe ? 0 : 1;
        }
    }

cleanup:
    ag_buf_destroy(&st.prev_buf);
    free(rbuf);
    return rc;
}

static int run_adjacent_stream(const cuniq_cfg_t *cfg, int in_fd, cuniq_out_t *out) {
    bool fast_key = (cfg->skip_fields == 0u && cfg->skip_chars == 0u && !cfg->has_check_chars);
    if (fast_key && !cfg->ignore_case && !cfg->all_repeated &&
        cfg->group_mode == CUNIQ_GROUP_NONE) {
        return run_adjacent_stream_fast(cfg, in_fd, out);
    }

    uint8_t delim = cfg->zero_terminated ? 0u : (uint8_t)'\n';
    bool icase = cfg->ignore_case;
    bool all_dup = cfg->all_repeated;
    bool no_group = (cfg->group_mode == CUNIQ_GROUP_NONE);

    size_t rcap = CUNIQ_IO_BUF_SIZE;
    char *rbuf = (char *)malloc(rcap);
    if (rbuf == nullptr) {
        fprintf(stderr, "cuniq: out of memory\n");
        return 1;
    }

    stream_adj_state_t st;
    memset(&st, 0, sizeof(st));
    ag_buf_init(&st.prev_buf);

    size_t fill = 0;
    bool eof = false;
    int rc = 0;

    for (;;) {
        size_t pos = 0;
        const char *end = rbuf + fill;

        while (pos < fill) {
            const char *p = rbuf + pos;
            if (fast_key && !all_dup && no_group && st.has_prev &&
                (size_t)(end - p) > st.prev_len && (uint8_t)p[st.prev_len] == delim &&
                (st.prev_len == 0u ||
                 (icase ? fast_icase_eq(p, st.prev_ptr, st.prev_len)
                        : fast_bytes_eq(p, st.prev_ptr, st.prev_len)))) {
                st.count++;
                pos += st.prev_len + 1u;
                continue;
            }
            const char *nl = cuniq_find_delim(p, end, delim);
            if (nl == nullptr) {
                break;
            }
            size_t len = (size_t)(nl - p);
            if (!stream_adj_process_line(cfg, &st, p, len, fast_key, delim, out)) {
                rc = out->epipe ? 0 : 1;
                goto cleanup;
            }
            pos = (size_t)(nl - rbuf) + 1u;
        }

        if (eof) {
            if (pos < fill) {
                if (!stream_adj_process_line(cfg, &st, rbuf + pos, fill - pos, fast_key, delim,
                                             out)) {
                    rc = out->epipe ? 0 : 1;
                    goto cleanup;
                }
            }
            break;
        }

        if (!stream_evacuate_prev(&st)) {
            fprintf(stderr, "cuniq: out of memory\n");
            rc = 1;
            goto cleanup;
        }

        size_t rem = fill - pos;
        if (rem > 0u && pos > 0u) {
            memmove(rbuf, rbuf + pos, rem);
        }
        fill = rem;

        if (fill == rcap) {
            size_t ncap = 0;
            if (ckd_mul(&ncap, rcap, 2u)) {
                fprintf(stderr, "cuniq: line too long\n");
                rc = 1;
                goto cleanup;
            }
            char *nb = (char *)realloc(rbuf, ncap);
            if (nb == nullptr) {
                fprintf(stderr, "cuniq: out of memory\n");
                rc = 1;
                goto cleanup;
            }
            rbuf = nb;
            rcap = ncap;
        }

        ssize_t n = 0;
        do {
            n = read(in_fd, rbuf + fill, rcap - fill);
        } while (n < 0 && errno == EINTR);

        if (n < 0) {
            fprintf(stderr, "cuniq: read error: %s\n", strerror(errno));
            rc = 1;
            goto cleanup;
        }
        if (n == 0) {
            eof = true;
        } else {
            fill += (size_t)n;
        }
    }

    if (cfg->group_mode != CUNIQ_GROUP_NONE) {
        if (st.has_prev &&
            (cfg->group_mode == CUNIQ_GROUP_APPEND || cfg->group_mode == CUNIQ_GROUP_BOTH)) {
            if (!out_write_byte(out, delim)) {
                rc = out->epipe ? 0 : 1;
            }
        }
    } else if (st.has_prev && !cfg->all_repeated && should_emit_group(cfg, st.count)) {
        if (!out_emit_line(out, st.prev_ptr, st.prev_len, delim, cfg->count, st.count)) {
            rc = out->epipe ? 0 : 1;
        }
    }

cleanup:
    ag_buf_destroy(&st.prev_buf);
    free(rbuf);
    return rc;
}

static bool emit_unsorted_table(const cuniq_cfg_t *cfg, const cuniq_table_t *tbl, uint8_t delim,
                                cuniq_out_t *out) {
    if (cfg->has_top) {
        uint32_t *top_idx = nullptr;
        size_t top_cnt = 0;
        if (!cuniq_table_top_n(tbl, cfg->top_n, cfg->repeated, cfg->unique, &top_idx, &top_cnt)) {
            fprintf(stderr, "cuniq: out of memory\n");
            return false;
        }
        bool ok = true;
        for (size_t i = 0; i < top_cnt; ++i) {
            const cuniq_entry_t *e = &tbl->entries[top_idx[i]];
            if (!out_emit_line(out, e->line, e->line_len, delim, cfg->count, e->count)) {
                ok = false;
                break;
            }
        }
        free(top_idx);
        return ok;
    }

    if (cfg->group_mode != CUNIQ_GROUP_NONE) {
        if (tbl->entry_len == 0u) {
            return true;
        }
        if (cfg->group_mode == CUNIQ_GROUP_PREPEND || cfg->group_mode == CUNIQ_GROUP_BOTH) {
            if (!out_write_byte(out, delim)) {
                return false;
            }
        }
        for (size_t i = 0; i < tbl->entry_len; ++i) {
            if (i > 0u && !out_write_byte(out, delim)) {
                return false;
            }
            uint32_t oid = tbl->entries[i].occ_head;
            while (oid != CUNIQ_EMPTY_SLOT) {
                const cuniq_occ_t *occ = &tbl->occs[oid];
                if (!out_emit_line(out, occ->line, occ->line_len, delim, false, 0u)) {
                    return false;
                }
                oid = occ->next;
            }
        }
        if (cfg->group_mode == CUNIQ_GROUP_APPEND || cfg->group_mode == CUNIQ_GROUP_BOTH) {
            if (!out_write_byte(out, delim)) {
                return false;
            }
        }
        return true;
    }

    if (cfg->all_repeated) {
        bool any_dup_group = false;
        for (size_t i = 0; i < tbl->entry_len; ++i) {
            const cuniq_entry_t *e = &tbl->entries[i];
            if (e->count <= 1u) {
                continue;
            }
            if (cfg->all_dup_mode == CUNIQ_ALL_DUP_PREPEND ||
                (cfg->all_dup_mode == CUNIQ_ALL_DUP_SEPARATE && any_dup_group)) {
                if (!out_write_byte(out, delim)) {
                    return false;
                }
            }
            any_dup_group = true;
            uint32_t oid = e->occ_head;
            if (cfg->unique && oid != CUNIQ_EMPTY_SLOT) {
                oid = tbl->occs[oid].next;
            }
            while (oid != CUNIQ_EMPTY_SLOT) {
                const cuniq_occ_t *occ = &tbl->occs[oid];
                if (!out_emit_line(out, occ->line, occ->line_len, delim, false, 0u)) {
                    return false;
                }
                oid = occ->next;
            }
        }
        return true;
    }

    for (size_t i = 0; i < tbl->entry_len; ++i) {
        const cuniq_entry_t *e = &tbl->entries[i];
        if (should_emit_group(cfg, e->count)) {
            if (!out_emit_line(out, e->line, e->line_len, delim, cfg->count, e->count)) {
                return false;
            }
        }
    }
    return true;
}

static bool unsorted_feed_line(const cuniq_cfg_t *cfg, cuniq_table_t *tbl, const char *line,
                               size_t len, bool fast_key, bool stream_emit_only, uint8_t delim,
                               cuniq_out_t *out) {
    const char *key = line;
    size_t klen = len;
    if (!fast_key) {
        cuniq_extract_key(cfg, line, len, &key, &klen);
    }

    bool is_new = false;
    bool ok = false;
    if (stream_emit_only) {
        // Pure streaming -U only needs the key stored in the hash table
        ok = cuniq_table_insert(tbl, key, klen, 0u, klen, &is_new);
    } else {
        size_t koff = (size_t)(key - line);
        ok = cuniq_table_insert(tbl, line, len, koff, klen, &is_new);
    }
    if (!ok) {
        fprintf(stderr, "cuniq: out of memory\n");
        return false;
    }
    if (stream_emit_only && is_new) {
        if (!out_emit_line(out, line, len, delim, false, 0u)) {
            return false;
        }
    }
    return true;
}

static int run_unsorted_mmap(const cuniq_cfg_t *cfg, const char *data, size_t size,
                             cuniq_out_t *out) {
    uint8_t delim = cfg->zero_terminated ? 0u : (uint8_t)'\n';
    bool fast_key = (cfg->skip_fields == 0u && cfg->skip_chars == 0u && !cfg->has_check_chars);
    bool stream_emit_only = (!cfg->has_top && !cfg->count && !cfg->repeated && !cfg->unique &&
                             !cfg->all_repeated && cfg->group_mode == CUNIQ_GROUP_NONE);
    bool track_all = (cfg->all_repeated || cfg->group_mode != CUNIQ_GROUP_NONE);

    cuniq_table_t tbl;
    if (!cuniq_table_init(&tbl, 16384u, cfg->ignore_case, false, track_all)) {
        fprintf(stderr, "cuniq: out of memory\n");
        return 1;
    }

    int rc = 0;
    const char *p = data;
    const char *end = data + size;

    while (p < end) {
        const char *nl = cuniq_find_delim(p, end, delim);
        size_t len = (nl != nullptr) ? (size_t)(nl - p) : (size_t)(end - p);
        if (!unsorted_feed_line(cfg, &tbl, p, len, fast_key, stream_emit_only, delim, out)) {
            rc = out->epipe ? 0 : 1;
            goto cleanup;
        }
        p = (nl != nullptr) ? (nl + 1) : end;
    }

    if (!stream_emit_only) {
        if (!emit_unsorted_table(cfg, &tbl, delim, out)) {
            rc = out->epipe ? 0 : 1;
        }
    }

cleanup:
    cuniq_table_destroy(&tbl);
    return rc;
}

static int run_unsorted_stream(const cuniq_cfg_t *cfg, int in_fd, cuniq_out_t *out) {
    uint8_t delim = cfg->zero_terminated ? 0u : (uint8_t)'\n';
    bool fast_key = (cfg->skip_fields == 0u && cfg->skip_chars == 0u && !cfg->has_check_chars);
    bool stream_emit_only = (!cfg->has_top && !cfg->count && !cfg->repeated && !cfg->unique &&
                             !cfg->all_repeated && cfg->group_mode == CUNIQ_GROUP_NONE);
    bool track_all = (cfg->all_repeated || cfg->group_mode != CUNIQ_GROUP_NONE);

    cuniq_table_t tbl;
    if (!cuniq_table_init(&tbl, 1024u, cfg->ignore_case, true, track_all)) {
        fprintf(stderr, "cuniq: out of memory\n");
        return 1;
    }

    size_t rcap = CUNIQ_IO_BUF_SIZE;
    char *rbuf = (char *)malloc(rcap);
    if (rbuf == nullptr) {
        fprintf(stderr, "cuniq: out of memory\n");
        cuniq_table_destroy(&tbl);
        return 1;
    }

    size_t fill = 0;
    bool eof = false;
    int rc = 0;

    for (;;) {
        size_t pos = 0;
        const char *end = rbuf + fill;
        while (pos < fill) {
            const char *p = rbuf + pos;
            const char *nl = cuniq_find_delim(p, end, delim);
            if (nl == nullptr) {
                break;
            }
            size_t len = (size_t)(nl - p);
            if (!unsorted_feed_line(cfg, &tbl, p, len, fast_key, stream_emit_only, delim, out)) {
                rc = out->epipe ? 0 : 1;
                goto cleanup;
            }
            pos = (size_t)(nl - rbuf) + 1u;
        }

        if (eof) {
            if (pos < fill) {
                if (!unsorted_feed_line(cfg, &tbl, rbuf + pos, fill - pos, fast_key,
                                        stream_emit_only, delim, out)) {
                    rc = out->epipe ? 0 : 1;
                    goto cleanup;
                }
            }
            break;
        }

        size_t rem = fill - pos;
        if (rem > 0u && pos > 0u) {
            memmove(rbuf, rbuf + pos, rem);
        }
        fill = rem;

        if (fill == rcap) {
            size_t ncap = 0;
            if (ckd_mul(&ncap, rcap, 2u)) {
                fprintf(stderr, "cuniq: line too long\n");
                rc = 1;
                goto cleanup;
            }
            char *nb = (char *)realloc(rbuf, ncap);
            if (nb == nullptr) {
                fprintf(stderr, "cuniq: out of memory\n");
                rc = 1;
                goto cleanup;
            }
            rbuf = nb;
            rcap = ncap;
        }

        ssize_t n = 0;
        do {
            n = read(in_fd, rbuf + fill, rcap - fill);
        } while (n < 0 && errno == EINTR);

        if (n < 0) {
            fprintf(stderr, "cuniq: read error: %s\n", strerror(errno));
            rc = 1;
            goto cleanup;
        }
        if (n == 0) {
            eof = true;
        } else {
            fill += (size_t)n;
        }
    }

    if (!stream_emit_only) {
        if (!emit_unsorted_table(cfg, &tbl, delim, out)) {
            rc = out->epipe ? 0 : 1;
        }
    }

cleanup:
    free(rbuf);
    cuniq_table_destroy(&tbl);
    return rc;
}

int cuniq_run_fd(const cuniq_cfg_t *cfg, int in_fd, int out_fd) {
    // -d and -u together without -D can never match any group
    if (cfg->repeated && cfg->unique && !cfg->all_repeated) {
        return 0;
    }

    cuniq_out_t out;
    if (!out_init(&out, out_fd)) {
        fprintf(stderr, "cuniq: out of memory\n");
        return 1;
    }

    int rc = 0;
    struct stat st;
    bool handled = false;

    if (fstat(in_fd, &st) == 0 && S_ISREG(st.st_mode)) {
        if (st.st_size == 0) {
            out_destroy(&out);
            return 0;
        }
        // Only use random-access pread / mmap if file offset is at 0 (not pre-seeked fds)
        off_t cur_off = lseek(in_fd, 0, SEEK_CUR);
        if (cur_off == 0) {
            size_t fsize = (size_t)st.st_size;
            if (cfg->unsorted) {
                void *mapped = mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, in_fd, 0);
                if (mapped != MAP_FAILED) {
                    handled = true;
#if defined(MADV_SEQUENTIAL)
                    (void)madvise(mapped, fsize, MADV_SEQUENTIAL);
#endif
                    rc = run_unsorted_mmap(cfg, (const char *)mapped, fsize, &out);
                    (void)munmap(mapped, fsize);
                }
            } else {
#if defined(__linux__) && defined(POSIX_FADV_SEQUENTIAL)
                (void)posix_fadvise(in_fd, 0, 0, POSIX_FADV_SEQUENTIAL);
#endif
                if (cfg->group_mode == CUNIQ_GROUP_NONE && fsize >= CUNIQ_MT_THRESHOLD &&
                    cuniq_detect_threads() > 1u) {
                    handled = true;
                    rc = run_adjacent_pread_parallel(cfg, in_fd, fsize, &out);
                }
            }
        }
    }

    if (!handled) {
        if (cfg->unsorted) {
            rc = run_unsorted_stream(cfg, in_fd, &out);
        } else {
            rc = run_adjacent_stream(cfg, in_fd, &out);
        }
    }

    if (rc == 0 && !out_flush(&out)) {
        if (!out.epipe) {
            fprintf(stderr, "cuniq: write error: %s\n", strerror(errno));
            rc = 1;
        }
    } else if (rc != 0 && out.io_err && !out.epipe) {
        fprintf(stderr, "cuniq: write error: %s\n", strerror(errno));
    }

    out_destroy(&out);
    return rc;
}

static bool build_temp_sibling(const char *out_path, char **tmp_out) {
    const char *slash = strrchr(out_path, '/');
    size_t dir_len = (slash != nullptr) ? (size_t)(slash - out_path + 1) : 0u;
    static const char k_suffix[] = ".cuniq_tmp_XXXXXX";
    size_t total = 0;
    if (ckd_add(&total, dir_len, sizeof(k_suffix))) {
        return false;
    }
    char *buf = (char *)malloc(total);
    if (buf == nullptr) {
        return false;
    }
    if (dir_len > 0u) {
        memcpy(buf, out_path, dir_len);
    }
    memcpy(buf + dir_len, k_suffix, sizeof(k_suffix));
    *tmp_out = buf;
    return true;
}

int cuniq_run_paths(const cuniq_cfg_t *cfg, const char *in_path, const char *out_path) {
    int in_fd = STDIN_FILENO;
    bool close_in = false;
    if (in_path != nullptr && strcmp(in_path, "-") != 0) {
        in_fd = open(in_path, O_RDONLY | O_CLOEXEC);
        if (in_fd < 0) {
            fprintf(stderr, "cuniq: %s: %s\n", in_path, strerror(errno));
            return 1;
        }
        close_in = true;
    }

    int out_fd = STDOUT_FILENO;
    bool close_out = false;
    char *tmp_path = nullptr;
    mode_t orig_mode = 0644;
    bool same_file = false;

    if (out_path != nullptr && strcmp(out_path, "-") != 0) {
        struct stat st_in;
        struct stat st_out;
        if (close_in && fstat(in_fd, &st_in) == 0 && stat(out_path, &st_out) == 0 &&
            st_in.st_dev == st_out.st_dev && st_in.st_ino == st_out.st_ino) {
            same_file = true;
            orig_mode = st_out.st_mode & 0777;
            if (!build_temp_sibling(out_path, &tmp_path)) {
                fprintf(stderr, "cuniq: out of memory\n");
                close(in_fd);
                return 1;
            }
            out_fd = mkstemp(tmp_path);
            if (out_fd < 0) {
                fprintf(stderr, "cuniq: %s: %s\n", out_path, strerror(errno));
                free(tmp_path);
                close(in_fd);
                return 1;
            }
            (void)fcntl(out_fd, F_SETFD, FD_CLOEXEC);
            close_out = true;
        } else {
            out_fd = open(out_path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0666);
            if (out_fd < 0) {
                fprintf(stderr, "cuniq: %s: %s\n", out_path, strerror(errno));
                if (close_in) {
                    close(in_fd);
                }
                return 1;
            }
            close_out = true;
        }
    }

    int rc = cuniq_run_fd(cfg, in_fd, out_fd);

    if (close_in) {
        close(in_fd);
    }

    if (same_file) {
        if (rc == 0) {
            (void)fchmod(out_fd, orig_mode);
            if (close(out_fd) != 0) {
                fprintf(stderr, "cuniq: %s: %s\n", out_path, strerror(errno));
                (void)unlink(tmp_path);
                rc = 1;
            } else if (rename(tmp_path, out_path) != 0) {
                fprintf(stderr, "cuniq: %s: %s\n", out_path, strerror(errno));
                (void)unlink(tmp_path);
                rc = 1;
            }
        } else {
            close(out_fd);
            (void)unlink(tmp_path);
        }
        free(tmp_path);
    } else if (close_out) {
        if (close(out_fd) != 0 && rc == 0) {
            fprintf(stderr, "cuniq: %s: %s\n", out_path, strerror(errno));
            rc = 1;
        }
    }

    return rc;
}
