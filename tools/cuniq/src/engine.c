#include "cuniq.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <pthread/qos.h>
#endif

#define CUNIQ_IO_BUF_SIZE (256u * 1024u)
static constexpr size_t CUNIQ_MT_THRESHOLD = 4u * 1024u * 1024u;
static constexpr size_t CUNIQ_MIN_CHUNK_SIZE = 1u * 1024u * 1024u;
static constexpr size_t CUNIQ_ZC_SPAN_MIN = 64u * 1024u;
static constexpr uint32_t CUNIQ_MAX_AUTO_THREADS = 12u;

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
    out->buf = (char *)malloc(CUNIQ_IO_BUF_SIZE);
    out->pos = 0;
    out->cap = (out->buf != nullptr) ? CUNIQ_IO_BUF_SIZE : 0u;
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

static bool out_write_bytes(cuniq_out_t *out, const char *data, size_t len) {
    if (len == 0u) {
        return true;
    }
    if (AG_UNLIKELY(out->io_err)) {
        return false;
    }
    if (AG_LIKELY(len <= out->cap - out->pos)) {
        memcpy(out->buf + out->pos, data, len);
        out->pos += len;
        return true;
    }
    if (!out_flush(out)) {
        return false;
    }
    if (len >= out->cap) {
        if (!ag_write_all_fd(out->fd, data, len)) {
            if (errno == EPIPE) {
                out->epipe = true;
            }
            out->io_err = true;
            return false;
        }
        return true;
    }
    memcpy(out->buf, data, len);
    out->pos = len;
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
            char cbuf[24];
            size_t clen = cuniq_fmt_count(cbuf, count);
            memcpy(dst, cbuf, clen);
            dst += clen;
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
        size_t clen = cuniq_fmt_count(cbuf, count);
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
    if (len >= 8u) {
        uint64_t ta = 0;
        uint64_t tb = 0;
        memcpy(&ta, a + len - 8u, 8u);
        memcpy(&tb, b + len - 8u, 8u);
        if (ta != tb) {
            return false;
        }
        if (len == 8u) {
            return true;
        }
    }
    return memcmp(a, b, len) == 0;
}

AG_INLINE bool keys_equal(const char *a, size_t alen, const char *b, size_t blen,
                          bool ignore_case) {
    if (alen != blen) {
        return false;
    }
    if (alen == 0u) {
        return true;
    }
    return ignore_case ? cuniq_eq_icase(a, b, alen) : fast_bytes_eq(a, b, alen);
}

// Fast mmap adjacent path: full-line key, case-sensitive, no -D.
// Eliminates double-memcmp on same-length non-duplicates and uses zero-copy span emission for plain dedup.
static bool run_adjacent_mmap_fast(const cuniq_cfg_t *cfg, const char *data, size_t size,
                                   cuniq_out_t *out) {
    uint8_t delim = cfg->zero_terminated ? 0u : (uint8_t)'\n';
    bool show_count = cfg->count;
    bool plain_dedup = (!cfg->count && !cfg->repeated && !cfg->unique);
    const char *p = data;
    const char *end = data + size;

    const char *nl = cuniq_find_delim(p, end, delim);
    const char *prev = p;
    size_t prev_len = (nl != nullptr) ? (size_t)(nl - p) : (size_t)(end - p);
    uint64_t count = 1u;
    p = (nl != nullptr) ? (nl + 1) : end;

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
                // Guaranteed != prev: search bounded [p, p + prev_len) for an earlier delim
                nl = cuniq_find_delim(p, p + prev_len, delim);
                if (nl == nullptr) {
                    nl = p + prev_len;
                }
            } else {
                // p[prev_len] != delim and (end - p) > prev_len => guaranteed len != prev_len
                nl = cuniq_find_delim(p, end, delim);
            }
            size_t len = (nl != nullptr) ? (size_t)(nl - p) : (size_t)(end - p);
            if (plain_dedup) {
                if (count == 1u) {
                    if (span_end == prev) {
                        span_end = prev + prev_len + 1u;
                    } else {
                        if (span_start != nullptr &&
                            !out_write_bytes(out, span_start, (size_t)(span_end - span_start))) {
                            return false;
                        }
                        span_start = prev;
                        span_end = prev + prev_len + 1u;
                    }
                } else {
                    if (span_end == prev) {
                        span_end = prev + prev_len + 1u;
                    } else {
                        if (span_start != nullptr &&
                            !out_write_bytes(out, span_start, (size_t)(span_end - span_start))) {
                            return false;
                        }
                        span_start = prev;
                        span_end = prev + prev_len + 1u;
                    }
                    if (!out_write_bytes(out, span_start, (size_t)(span_end - span_start))) {
                        return false;
                    }
                    span_start = nullptr;
                    span_end = nullptr;
                }
            } else if (should_emit_group(cfg, count)) {
                if (!out_emit_line(out, prev, prev_len, delim, show_count, count)) {
                    return false;
                }
            }
            prev = p;
            prev_len = len;
            count = 1u;
            p = (nl != nullptr) ? (nl + 1) : end;
            continue;
        }

        // EOF tail: remaining bytes <= prev_len
        nl = cuniq_find_delim(p, end, delim);
        size_t len = (nl != nullptr) ? (size_t)(nl - p) : (size_t)(end - p);
        if (len == prev_len && fast_bytes_eq(p, prev, len)) {
            count++;
        } else {
            if (plain_dedup) {
                if (span_start != nullptr) {
                    if (!out_write_bytes(out, span_start, (size_t)(span_end - span_start))) {
                        return false;
                    }
                    span_start = nullptr;
                    span_end = nullptr;
                }
                if (!out_emit_line(out, prev, prev_len, delim, false, 0u)) {
                    return false;
                }
            } else if (should_emit_group(cfg, count)) {
                if (!out_emit_line(out, prev, prev_len, delim, show_count, count)) {
                    return false;
                }
            }
            prev = p;
            prev_len = len;
            count = 1u;
        }
        p = (nl != nullptr) ? (nl + 1) : end;
    }

    if (plain_dedup) {
        if (span_start != nullptr &&
            !out_write_bytes(out, span_start, (size_t)(span_end - span_start))) {
            return false;
        }
        if (!out_emit_line(out, prev, prev_len, delim, false, 0u)) {
            return false;
        }
    } else if (should_emit_group(cfg, count)) {
        if (!out_emit_line(out, prev, prev_len, delim, show_count, count)) {
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Parallel multi-threaded single-file chunked dedup with exact O(T) stitching
// ---------------------------------------------------------------------------

typedef struct {
    size_t mid_buf_off;
    const char *ptr;
    size_t len;
} cuniq_zc_span_t;

typedef struct {
    alignas(AG_CACHE_LINE) const cuniq_cfg_t *cfg;
    const char *base;
    size_t len;
    uint8_t delim;

    bool empty;
    bool single_group;
    bool oom;

    // First group
    const char *first_line;
    size_t first_len;
    const char *first_key;
    size_t first_klen;
    uint64_t first_count;
    const char *first_end;

    // Middle groups (100% self-contained)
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
    if ((uint64_t)n > (uint64_t)CUNIQ_MAX_AUTO_THREADS) {
        return CUNIQ_MAX_AUTO_THREADS;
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

AG_INLINE bool buf_emit_line(ag_buf_t *b, const char *line, size_t len, uint8_t delim,
                             bool show_count, uint64_t count) {
    size_t need = len + 25u;
    if (AG_UNLIKELY(b->cap - b->len < need)) {
        if (!ag_buf_reserve(b, need)) {
            return false;
        }
    }
    char *dst = b->data + b->len;
    if (show_count) {
        char cbuf[24];
        size_t clen = cuniq_fmt_count(cbuf, count);
        memcpy(dst, cbuf, clen);
        dst += clen;
    }
    if (len > 0u) {
        memcpy(dst, line, len);
        dst += len;
    }
    *dst++ = (char)delim;
    b->len = (size_t)(dst - b->data);
    return true;
}

static void chunk_worker_fast(cuniq_chunk_t *c) {
    const cuniq_cfg_t *cfg = c->cfg;
    uint8_t delim = c->delim;
    bool show_count = cfg->count;
    bool plain_dedup = (!cfg->count && !cfg->repeated && !cfg->unique);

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
                nl = cuniq_find_delim(p, p + prev_len, delim);
                if (nl == nullptr) {
                    nl = p + prev_len;
                }
            } else {
                nl = cuniq_find_delim(p, end, delim);
            }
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
                nl = cuniq_find_delim(p, p + prev_len, delim);
                if (nl == nullptr) {
                    nl = p + prev_len;
                }
            } else {
                nl = cuniq_find_delim(p, end, delim);
            }
            size_t len = (nl != nullptr) ? (size_t)(nl - p) : (size_t)(end - p);

            // prev group is a complete middle group (guaranteed delimited by delim)
            if (plain_dedup) {
                if (count == 1u) {
                    if (span_end == prev) {
                        span_end = prev + prev_len + 1u;
                    } else {
                        if (span_start != nullptr &&
                            !chunk_record_span(c, span_start, (size_t)(span_end - span_start))) {
                            c->oom = true;
                            return;
                        }
                        span_start = prev;
                        span_end = prev + prev_len + 1u;
                    }
                } else {
                    if (span_end == prev) {
                        span_end = prev + prev_len + 1u;
                    } else {
                        if (span_start != nullptr &&
                            !chunk_record_span(c, span_start, (size_t)(span_end - span_start))) {
                            c->oom = true;
                            return;
                        }
                        span_start = prev;
                        span_end = prev + prev_len + 1u;
                    }
                    if (!chunk_record_span(c, span_start, (size_t)(span_end - span_start))) {
                        c->oom = true;
                        return;
                    }
                    span_start = nullptr;
                    span_end = nullptr;
                }
            } else if (should_emit_group(cfg, count)) {
                if (!buf_emit_line(&c->mid_buf, prev, prev_len, delim, show_count, count)) {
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
            if (plain_dedup) {
                if (span_end == prev) {
                    span_end = prev + prev_len + 1u;
                } else {
                    if (span_start != nullptr &&
                        !chunk_record_span(c, span_start, (size_t)(span_end - span_start))) {
                        c->oom = true;
                        return;
                    }
                    span_start = prev;
                    span_end = prev + prev_len + 1u;
                }
            } else if (should_emit_group(cfg, count)) {
                if (!buf_emit_line(&c->mid_buf, prev, prev_len, delim, show_count, count)) {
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

    if (plain_dedup && span_start != nullptr) {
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

    while (p < end) {
        if (fast_key && !all_dup && (size_t)(end - p) > prev_len &&
            (uint8_t)p[prev_len] == delim &&
            (prev_len == 0u ||
             (icase ? cuniq_eq_icase(p, prev, prev_len) : fast_bytes_eq(p, prev, prev_len)))) {
            count++;
            p += prev_len + 1u;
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
                if (should_emit_group(cfg, count)) {
                    if (!buf_emit_line(&c->mid_buf, prev, prev_len, delim, show_count, count)) {
                        c->oom = true;
                        return;
                    }
                }
            } else if (count >= 2u) {
                if (cfg->all_dup_mode == CUNIQ_ALL_DUP_PREPEND ||
                    (cfg->all_dup_mode == CUNIQ_ALL_DUP_SEPARATE && c->mid_has_dup_group)) {
                    if (!ag_buf_append_ch(&c->mid_buf, (char)delim)) {
                        c->oom = true;
                        return;
                    }
                }
                c->mid_has_dup_group = true;
                const char *emit_start = cfg->unique ? (group_start + prev_len + 1u) : group_start;
                if (!ag_buf_append(&c->mid_buf, emit_start, (size_t)(p - emit_start))) {
                    c->oom = true;
                    return;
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

static void *chunk_worker_entry(void *arg) {
    cuniq_chunk_t *c = (cuniq_chunk_t *)arg;
    if (c->empty) {
        return nullptr;
    }
    const cuniq_cfg_t *cfg = c->cfg;
    if (!cfg->ignore_case && cfg->skip_fields == 0u && cfg->skip_chars == 0u &&
        !cfg->has_check_chars && !cfg->all_repeated) {
        chunk_worker_fast(c);
    } else {
        chunk_worker_general(c);
    }
    return nullptr;
}

typedef struct {
    bool active;
    const char *line;
    size_t len;
    const char *key;
    size_t klen;
    uint64_t count;
    const char *slice_start;
    const char *slice_end;
} cuniq_pending_t;

static bool emit_pending_group(cuniq_out_t *out, const cuniq_cfg_t *cfg, uint8_t delim,
                               const cuniq_pending_t *pend, bool *any_dup_group) {
    if (!pend->active) {
        return true;
    }
    if (!cfg->all_repeated) {
        if (!should_emit_group(cfg, pend->count)) {
            return true;
        }
        return out_emit_line(out, pend->line, pend->len, delim, cfg->count, pend->count);
    }
    if (pend->count < 2u) {
        return true;
    }
    if (cfg->all_dup_mode == CUNIQ_ALL_DUP_PREPEND ||
        (cfg->all_dup_mode == CUNIQ_ALL_DUP_SEPARATE && *any_dup_group)) {
        if (!out_write_byte(out, delim)) {
            return false;
        }
    }
    *any_dup_group = true;
    const char *emit_start =
        cfg->unique ? (pend->slice_start + pend->len + 1u) : pend->slice_start;
    size_t emit_len = (size_t)(pend->slice_end - emit_start);
    if (emit_len > 0u) {
        if (!out_write_bytes(out, emit_start, emit_len)) {
            return false;
        }
        if ((uint8_t)pend->slice_end[-1] != delim) {
            if (!out_write_byte(out, delim)) {
                return false;
            }
        }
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

static bool run_adjacent_mmap_general(const cuniq_cfg_t *cfg, const char *data, size_t size,
                                      cuniq_out_t *out);

static bool run_adjacent_mmap_parallel(const cuniq_cfg_t *cfg, const char *data, size_t size,
                                       cuniq_out_t *out) {
    uint32_t threads = cuniq_detect_threads();
    uint32_t max_chunks = (uint32_t)(size / CUNIQ_MIN_CHUNK_SIZE);
    if (max_chunks < 2u || threads < 2u) {
        if (!cfg->ignore_case && cfg->skip_fields == 0u && cfg->skip_chars == 0u &&
            !cfg->has_check_chars && !cfg->all_repeated) {
            return run_adjacent_mmap_fast(cfg, data, size, out);
        }
        return run_adjacent_mmap_general(cfg, data, size, out);
    }

    uint32_t n_chunks = (threads < max_chunks) ? threads : max_chunks;
    if (n_chunks > 32u) {
        n_chunks = 32u;
    }

    uint8_t delim = cfg->zero_terminated ? 0u : (uint8_t)'\n';
    const char *end = data + size;

    size_t offsets[33];
    offsets[0] = 0u;
    offsets[n_chunks] = size;

    for (uint32_t k = 1u; k < n_chunks; ++k) {
        size_t target = (size / (size_t)n_chunks) * (size_t)k;
        if (target < offsets[k - 1u]) {
            target = offsets[k - 1u];
        }
        if (target >= size) {
            offsets[k] = size;
            continue;
        }
        const char *nl = cuniq_find_delim(data + target, end, delim);
        offsets[k] = (nl != nullptr) ? (size_t)((nl + 1) - data) : size;
    }

    cuniq_chunk_t chunks[32];
    pthread_t tids[32];
    bool has_tid[32];

    for (uint32_t k = 0; k < n_chunks; ++k) {
        memset(&chunks[k], 0, sizeof(chunks[k]));
        chunks[k].cfg = cfg;
        chunks[k].base = data + offsets[k];
        chunks[k].len = offsets[k + 1u] - offsets[k];
        chunks[k].delim = delim;
        chunks[k].empty = (chunks[k].len == 0u);
        ag_buf_init(&chunks[k].mid_buf);
        has_tid[k] = false;
    }

    pthread_attr_t attr;
    bool have_attr = (pthread_attr_init(&attr) == 0);
#if defined(__APPLE__)
    if (have_attr) {
        (void)pthread_attr_set_qos_class_np(&attr, QOS_CLASS_USER_INITIATED, 0);
    }
#endif
    const pthread_attr_t *attr_ptr = have_attr ? &attr : nullptr;

    for (uint32_t k = 1u; k < n_chunks; ++k) {
        if (chunks[k].empty) {
            continue;
        }
        if (pthread_create(&tids[k], attr_ptr, chunk_worker_entry, &chunks[k]) == 0) {
            has_tid[k] = true;
        } else {
            (void)chunk_worker_entry(&chunks[k]);
        }
    }

    (void)chunk_worker_entry(&chunks[0]);

    for (uint32_t k = 1u; k < n_chunks; ++k) {
        if (has_tid[k]) {
            (void)pthread_join(tids[k], nullptr);
        }
    }
    if (have_attr) {
        (void)pthread_attr_destroy(&attr);
    }

    bool ok = true;
    for (uint32_t k = 0; k < n_chunks; ++k) {
        if (chunks[k].oom) {
            fprintf(stderr, "cuniq: out of memory\n");
            ok = false;
            break;
        }
    }

    if (ok) {
        cuniq_pending_t pend = {0};
        bool any_dup_group = false;

        for (uint32_t k = 0; k < n_chunks && ok; ++k) {
            const cuniq_chunk_t *c = &chunks[k];
            if (c->empty) {
                continue;
            }

            if (!pend.active) {
                pend = (cuniq_pending_t){
                    .active = true,
                    .line = c->first_line,
                    .len = c->first_len,
                    .key = c->first_key,
                    .klen = c->first_klen,
                    .count = c->first_count,
                    .slice_start = c->base,
                    .slice_end = c->first_end,
                };
                if (c->single_group) {
                    continue;
                }
                if (!emit_pending_group(out, cfg, delim, &pend, &any_dup_group) ||
                    !emit_chunk_middle(out, cfg, delim, c, &any_dup_group)) {
                    ok = false;
                    break;
                }
                pend = (cuniq_pending_t){
                    .active = true,
                    .line = c->last_line,
                    .len = c->last_len,
                    .key = c->last_key,
                    .klen = c->last_klen,
                    .count = c->last_count,
                    .slice_start = c->last_start,
                    .slice_end = c->last_end,
                };
            } else if (keys_equal(pend.key, pend.klen, c->first_key, c->first_klen,
                                  cfg->ignore_case)) {
                pend.count += c->first_count;
                pend.slice_end = c->first_end;
                if (c->single_group) {
                    continue;
                }
                if (!emit_pending_group(out, cfg, delim, &pend, &any_dup_group) ||
                    !emit_chunk_middle(out, cfg, delim, c, &any_dup_group)) {
                    ok = false;
                    break;
                }
                pend = (cuniq_pending_t){
                    .active = true,
                    .line = c->last_line,
                    .len = c->last_len,
                    .key = c->last_key,
                    .klen = c->last_klen,
                    .count = c->last_count,
                    .slice_start = c->last_start,
                    .slice_end = c->last_end,
                };
            } else {
                if (!emit_pending_group(out, cfg, delim, &pend, &any_dup_group)) {
                    ok = false;
                    break;
                }
                pend = (cuniq_pending_t){
                    .active = true,
                    .line = c->first_line,
                    .len = c->first_len,
                    .key = c->first_key,
                    .klen = c->first_klen,
                    .count = c->first_count,
                    .slice_start = c->base,
                    .slice_end = c->first_end,
                };
                if (c->single_group) {
                    continue;
                }
                if (!emit_pending_group(out, cfg, delim, &pend, &any_dup_group) ||
                    !emit_chunk_middle(out, cfg, delim, c, &any_dup_group)) {
                    ok = false;
                    break;
                }
                pend = (cuniq_pending_t){
                    .active = true,
                    .line = c->last_line,
                    .len = c->last_len,
                    .key = c->last_key,
                    .klen = c->last_klen,
                    .count = c->last_count,
                    .slice_start = c->last_start,
                    .slice_end = c->last_end,
                };
            }
        }

        if (ok && pend.active) {
            ok = emit_pending_group(out, cfg, delim, &pend, &any_dup_group);
        }
    }

    for (uint32_t k = 0; k < n_chunks; ++k) {
        ag_buf_destroy(&chunks[k].mid_buf);
        free(chunks[k].mid_spans);
    }
    return ok;
}

// General mmap adjacent path: handles -i, -f, -s, -w, -D (all modes)
static bool run_adjacent_mmap_general(const cuniq_cfg_t *cfg, const char *data, size_t size,
                                      cuniq_out_t *out) {
    uint8_t delim = cfg->zero_terminated ? 0u : (uint8_t)'\n';
    bool fast_key = (cfg->skip_fields == 0u && cfg->skip_chars == 0u && !cfg->has_check_chars);
    bool icase = cfg->ignore_case;
    bool all_dup = cfg->all_repeated;
    bool show_count = cfg->count;
    bool any_dup_group = false;

    const char *p = data;
    const char *end = data + size;

    const char *nl = cuniq_find_delim(p, end, delim);
    const char *prev = p;
    size_t prev_len = (nl != nullptr) ? (size_t)(nl - p) : (size_t)(end - p);
    const char *prev_key = prev;
    size_t prev_klen = prev_len;
    if (!fast_key) {
        cuniq_extract_key(cfg, prev, prev_len, &prev_key, &prev_klen);
    }
    uint64_t count = 1u;
    p = (nl != nullptr) ? (nl + 1) : end;

    while (p < end) {
        if (fast_key && !all_dup && (size_t)(end - p) > prev_len &&
            (uint8_t)p[prev_len] == delim &&
            (prev_len == 0u ||
             (icase ? cuniq_eq_icase(p, prev, prev_len) : (memcmp(p, prev, prev_len) == 0)))) {
            count++;
            p += prev_len + 1u;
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
            if (all_dup) {
                if (count == 2u) {
                    if (cfg->all_dup_mode == CUNIQ_ALL_DUP_PREPEND ||
                        (cfg->all_dup_mode == CUNIQ_ALL_DUP_SEPARATE && any_dup_group)) {
                        if (!out_write_byte(out, delim)) {
                            return false;
                        }
                    }
                    any_dup_group = true;
                    if (!cfg->unique) {
                        if (!out_emit_line(out, prev, prev_len, delim, false, 0u)) {
                            return false;
                        }
                    }
                }
                if (!out_emit_line(out, p, len, delim, false, 0u)) {
                    return false;
                }
            }
        } else {
            if (!all_dup && should_emit_group(cfg, count)) {
                if (!out_emit_line(out, prev, prev_len, delim, show_count, count)) {
                    return false;
                }
            }
            prev = p;
            prev_len = len;
            prev_key = key;
            prev_klen = klen;
            count = 1u;
        }
        p = (nl != nullptr) ? (nl + 1) : end;
    }

    if (!all_dup && should_emit_group(cfg, count)) {
        if (!out_emit_line(out, prev, prev_len, delim, show_count, count)) {
            return false;
        }
    }
    return true;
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

static int run_adjacent_stream(const cuniq_cfg_t *cfg, int in_fd, cuniq_out_t *out) {
    uint8_t delim = cfg->zero_terminated ? 0u : (uint8_t)'\n';
    bool fast_key = (cfg->skip_fields == 0u && cfg->skip_chars == 0u && !cfg->has_check_chars);
    bool ultra_fast = (fast_key && !cfg->ignore_case && !cfg->all_repeated);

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

        if (ultra_fast) {
            while (pos < fill) {
                const char *p = rbuf + pos;
                if (st.has_prev && (size_t)(end - p) > st.prev_len &&
                    (uint8_t)p[st.prev_len] == delim &&
                    (st.prev_len == 0u || memcmp(p, st.prev_ptr, st.prev_len) == 0)) {
                    st.count++;
                    pos += st.prev_len + 1u;
                    continue;
                }
                const char *nl = cuniq_find_delim(p, end, delim);
                if (nl == nullptr) {
                    break;
                }
                size_t len = (size_t)(nl - p);
                if (!stream_adj_process_line(cfg, &st, p, len, true, delim, out)) {
                    rc = out->epipe ? 0 : 1;
                    goto cleanup;
                }
                pos = (size_t)(nl - rbuf) + 1u;
            }
        } else {
            while (pos < fill) {
                const char *p = rbuf + pos;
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

    if (st.has_prev && !cfg->all_repeated && should_emit_group(cfg, st.count)) {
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
    bool stream_emit_only =
        (!cfg->has_top && !cfg->count && !cfg->repeated && !cfg->unique && !cfg->all_repeated);

    cuniq_table_t tbl;
    if (!cuniq_table_init(&tbl, 16384u, cfg->ignore_case, false, cfg->all_repeated)) {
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
    bool stream_emit_only =
        (!cfg->has_top && !cfg->count && !cfg->repeated && !cfg->unique && !cfg->all_repeated);

    cuniq_table_t tbl;
    if (!cuniq_table_init(&tbl, 1024u, cfg->ignore_case, true, cfg->all_repeated)) {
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
    bool used_mmap = false;

    if (fstat(in_fd, &st) == 0 && S_ISREG(st.st_mode)) {
        if (st.st_size == 0) {
            out_destroy(&out);
            return 0;
        }
        // Only mmap if file offset is at 0 (normal files, not pre-seeked fds)
        off_t cur_off = lseek(in_fd, 0, SEEK_CUR);
        if (cur_off == 0) {
            size_t fsize = (size_t)st.st_size;
            void *mapped = mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, in_fd, 0);
            if (mapped != MAP_FAILED) {
                used_mmap = true;
#if defined(MADV_SEQUENTIAL)
                (void)madvise(mapped, fsize, MADV_SEQUENTIAL);
#endif
                if (cfg->unsorted) {
                    rc = run_unsorted_mmap(cfg, (const char *)mapped, fsize, &out);
                } else if (fsize >= CUNIQ_MT_THRESHOLD && cuniq_detect_threads() > 1u) {
                    if (!run_adjacent_mmap_parallel(cfg, (const char *)mapped, fsize, &out)) {
                        rc = out.epipe ? 0 : 1;
                    }
                } else if (!cfg->ignore_case && cfg->skip_fields == 0u && cfg->skip_chars == 0u &&
                           !cfg->has_check_chars && !cfg->all_repeated) {
                    if (!run_adjacent_mmap_fast(cfg, (const char *)mapped, fsize, &out)) {
                        rc = out.epipe ? 0 : 1;
                    }
                } else {
                    if (!run_adjacent_mmap_general(cfg, (const char *)mapped, fsize, &out)) {
                        rc = out.epipe ? 0 : 1;
                    }
                }
                (void)munmap(mapped, fsize);
            }
        }
    }

    if (!used_mmap) {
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
            orig_mode = st_out.st_mode & 07777;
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
