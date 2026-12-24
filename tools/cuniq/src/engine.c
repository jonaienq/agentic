#include "cuniq.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define CUNIQ_IO_BUF_SIZE (256u * 1024u)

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

AG_INLINE bool keys_equal(const char *a, size_t alen, const char *b, size_t blen,
                          bool ignore_case) {
    if (alen != blen) {
        return false;
    }
    if (alen == 0u) {
        return true;
    }
    return ignore_case ? cuniq_eq_icase(a, b, alen) : (memcmp(a, b, alen) == 0);
}

// Fast mmap adjacent path: full-line key, case-sensitive, no -D
static bool run_adjacent_mmap_fast(const cuniq_cfg_t *cfg, const char *data, size_t size,
                                   cuniq_out_t *out) {
    uint8_t delim = cfg->zero_terminated ? 0u : (uint8_t)'\n';
    bool show_count = cfg->count;
    const char *p = data;
    const char *end = data + size;

    const char *nl = cuniq_find_delim(p, end, delim);
    const char *prev = p;
    size_t prev_len = (nl != nullptr) ? (size_t)(nl - p) : (size_t)(end - p);
    uint64_t count = 1u;
    p = (nl != nullptr) ? (nl + 1) : end;

    while (p < end) {
        // Speculative consecutive-duplicate check: skips delimiter scan on matching runs
        if ((size_t)(end - p) > prev_len && (uint8_t)p[prev_len] == delim &&
            (prev_len == 0u || memcmp(p, prev, prev_len) == 0)) {
            count++;
            p += prev_len + 1u;
            continue;
        }

        nl = cuniq_find_delim(p, end, delim);
        size_t len = (nl != nullptr) ? (size_t)(nl - p) : (size_t)(end - p);
        if (len == prev_len && (len == 0u || memcmp(p, prev, len) == 0)) {
            count++;
        } else {
            if (should_emit_group(cfg, count)) {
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

    if (should_emit_group(cfg, count)) {
        if (!out_emit_line(out, prev, prev_len, delim, show_count, count)) {
            return false;
        }
    }
    return true;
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
    if (!cuniq_table_init(&tbl, 4096u, cfg->ignore_case, false, cfg->all_repeated)) {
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
