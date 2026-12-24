#include "cjsonl.h"

#include <errno.h>
#include <fcntl.h>
#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <pthread/qos.h>
#endif

// ---------------------------------------------------------------------------
// Configuration Lifecycle & Thread Count Detection
// ---------------------------------------------------------------------------

void cjsonl_cfg_init(cjsonl_cfg_t *cfg) {
    memset(cfg, 0, sizeof(*cfg));
    cjsonl_plan_init(&cfg->plan);
    cfg->ts_slot = CJSONL_INVALID_SLOT;
    cfg->stats_slot = CJSONL_INVALID_SLOT;
    cfg->group_slot = CJSONL_INVALID_SLOT;
}

void cjsonl_cfg_destroy(cjsonl_cfg_t *cfg) {
    cjsonl_plan_destroy(&cfg->plan);
}

size_t cjsonl_default_threads(void) {
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n <= 1) return 1u;
    size_t nt = (size_t)n;
    if (nt > 16u) nt = 16u;
    return nt;
}

static size_t effective_threads(const cjsonl_cfg_t *cfg) {
    size_t nt = (cfg->threads == 0) ? cjsonl_default_threads() : cfg->threads;
    if (nt < 1u) nt = 1u;
    if (nt > CJSONL_MAX_THREADS) nt = CJSONL_MAX_THREADS;
    return nt;
}

// ---------------------------------------------------------------------------
// Helper: Group Key Extraction & Projected Line Formatting
// ---------------------------------------------------------------------------

static const char *extract_group_key(const cjsonl_val_t *v, char *stack_buf, size_t stack_cap,
                                     char **heap_out, size_t *out_len) {
    *heap_out = nullptr;
    if (v->kind == CJSONL_VAL_MISSING || v->kind == CJSONL_VAL_NULL) {
        *out_len = 4u;
        return "null";
    }
    if (v->kind == CJSONL_VAL_STRING) {
        if (v->raw_len < 2u) {
            *out_len = 0;
            return "";
        }
        const char *s = v->raw + 1;
        size_t slen = v->raw_len - 2u;
        if (AG_LIKELY(!v->has_escapes)) {
            *out_len = slen;
            return s;
        }
        char *dst = stack_buf;
        size_t cap = stack_cap;
        if (slen > cap) {
            dst = (char *)malloc(slen);
            if (dst == nullptr) {
                *out_len = 0;
                return "";
            }
            *heap_out = dst;
            cap = slen;
        }
        *out_len = cjsonl_unescape_json_str(s, slen, dst, cap);
        return dst;
    }
    *out_len = v->raw_len;
    return v->raw;
}

static bool append_unescaped_str(ag_buf_t *out, const cjsonl_val_t *v) {
    if (v->raw_len < 2u) return true;
    const char *s = v->raw + 1;
    size_t slen = v->raw_len - 2u;
    if (AG_LIKELY(!v->has_escapes)) {
        return ag_buf_append(out, s, slen);
    }
    char sbuf[1024];
    char *dst = sbuf;
    char *heap = nullptr;
    size_t cap = sizeof(sbuf);
    if (slen > cap) {
        heap = (char *)malloc(slen);
        if (heap == nullptr) return false;
        dst = heap;
        cap = slen;
    }
    size_t ulen = cjsonl_unescape_json_str(s, slen, dst, cap);
    bool ok = ag_buf_append(out, dst, ulen);
    free(heap);
    return ok;
}

typedef struct {
    ag_buf_t storage;
    size_t pfx_off[CJSONL_MAX_FIELDS];
    size_t pfx_len[CJSONL_MAX_FIELDS];
    bool valid;
} proj_cache_t;

static void proj_cache_init(proj_cache_t *pc, const cjsonl_cfg_t *cfg) {
    memset(pc, 0, sizeof(*pc));
    ag_buf_init(&pc->storage);
    if (cfg->field_count == 0 || cfg->out_fmt != CJSONL_OUT_JSONL) return;
    for (size_t i = 0; i < cfg->field_count; ++i) {
        pc->pfx_off[i] = pc->storage.len;
        const char *fname = cfg->field_names[i];
        if (!ag_buf_append_ch(&pc->storage, i == 0 ? '{' : ',') ||
            !ag_buf_append_json_str(&pc->storage, fname, strlen(fname)) ||
            !ag_buf_append_ch(&pc->storage, ':')) {
            ag_buf_destroy(&pc->storage);
            return;
        }
        pc->pfx_len[i] = pc->storage.len - pc->pfx_off[i];
    }
    pc->valid = true;
}

static void proj_cache_destroy(proj_cache_t *pc) {
    ag_buf_destroy(&pc->storage);
    pc->valid = false;
}

static bool format_projected_line_cached(const cjsonl_cfg_t *cfg, const proj_cache_t *pc,
                                         const cjsonl_row_t *row, const char *raw_line,
                                         size_t raw_len, ag_buf_t *out) {
    if (cfg->field_count == 0) {
        return ag_buf_append(out, raw_line, raw_len) && ag_buf_append_ch(out, '\n');
    }

    if (cfg->out_fmt == CJSONL_OUT_JSONL) {
        if (AG_LIKELY(pc != nullptr && pc->valid)) {
            for (size_t i = 0; i < cfg->field_count; ++i) {
                if (!ag_buf_append(out, pc->storage.data + pc->pfx_off[i], pc->pfx_len[i])) {
                    return false;
                }
                const cjsonl_val_t *v = &row->vals[cfg->field_slots[i]];
                if (v->kind == CJSONL_VAL_MISSING) {
                    if (!ag_buf_append(out, "null", 4u)) return false;
                } else {
                    if (!ag_buf_append(out, v->raw, v->raw_len)) return false;
                }
            }
            return ag_buf_append(out, "}\n", 2u);
        }
        if (!ag_buf_append_ch(out, '{')) return false;
        for (size_t i = 0; i < cfg->field_count; ++i) {
            if (i > 0 && !ag_buf_append_ch(out, ',')) return false;
            const char *fname = cfg->field_names[i];
            if (!ag_buf_append_json_str(out, fname, strlen(fname)) ||
                !ag_buf_append_ch(out, ':')) {
                return false;
            }
            const cjsonl_val_t *v = &row->vals[cfg->field_slots[i]];
            if (v->kind == CJSONL_VAL_MISSING) {
                if (!ag_buf_append(out, "null", 4u)) return false;
            } else {
                if (!ag_buf_append(out, v->raw, v->raw_len)) return false;
            }
        }
        return ag_buf_append(out, "}\n", 2u);
    }

    // TSV or raw output
    for (size_t i = 0; i < cfg->field_count; ++i) {
        if (i > 0 && !ag_buf_append_ch(out, '\t')) return false;
        const cjsonl_val_t *v = &row->vals[cfg->field_slots[i]];
        if (v->kind == CJSONL_VAL_MISSING) {
            continue;
        }
        if (v->kind == CJSONL_VAL_NULL) {
            if (cfg->out_fmt == CJSONL_OUT_RAW) {
                if (!ag_buf_append(out, "null", 4u)) return false;
            }
            continue;
        }
        if (v->kind == CJSONL_VAL_STRING) {
            if (!append_unescaped_str(out, v)) return false;
        } else {
            if (!ag_buf_append(out, v->raw, v->raw_len)) return false;
        }
    }
    return ag_buf_append_ch(out, '\n');
}

bool cjsonl_format_projected_line(const cjsonl_cfg_t *cfg, const cjsonl_row_t *row,
                                  const char *raw_line, size_t raw_len, ag_buf_t *out) {
    return format_projected_line_cached(cfg, nullptr, row, raw_line, raw_len, out);
}

// ---------------------------------------------------------------------------
// O(N) Circular Ring Buffer for --tail N
// ---------------------------------------------------------------------------

typedef struct {
    ag_buf_t *slots;
    size_t cap;
    size_t start;
    size_t count;
} tail_ring_t;

static bool tail_ring_init(tail_ring_t *r, size_t n) {
    r->slots = nullptr;
    r->cap = n;
    r->start = 0;
    r->count = 0;
    if (n == 0) return true;
    r->slots = (ag_buf_t *)calloc(n, sizeof(ag_buf_t));
    return r->slots != nullptr;
}

static void tail_ring_destroy(tail_ring_t *r) {
    if (r->slots != nullptr) {
        for (size_t i = 0; i < r->cap; ++i) {
            ag_buf_destroy(&r->slots[i]);
        }
        free(r->slots);
        r->slots = nullptr;
    }
    r->cap = 0;
    r->start = 0;
    r->count = 0;
}

static bool tail_ring_push(tail_ring_t *r, const char *data, size_t len) {
    if (r->cap == 0) return true;
    size_t idx;
    if (r->count < r->cap) {
        idx = (r->start + r->count) % r->cap;
        r->count++;
    } else {
        idx = r->start;
        r->start = (r->start + 1u) % r->cap;
    }
    ag_buf_t *slot = &r->slots[idx];
    slot->len = 0;
    return ag_buf_append(slot, data, len);
}

static bool tail_ring_flush(const tail_ring_t *r, int out_fd) {
    ag_buf_t batch;
    ag_buf_init(&batch);
    bool ok = true;
    for (size_t i = 0; i < r->count; ++i) {
        const ag_buf_t *slot = &r->slots[(r->start + i) % r->cap];
        if (!ag_buf_append(&batch, slot->data, slot->len)) {
            ok = false;
            break;
        }
        if (batch.len >= CJSONL_STREAM_BUF_SIZE) {
            if (!ag_write_all_fd(out_fd, batch.data, batch.len)) {
                ok = false;
                break;
            }
            batch.len = 0;
        }
    }
    if (ok && batch.len > 0) {
        ok = ag_write_all_fd(out_fd, batch.data, batch.len);
    }
    ag_buf_destroy(&batch);
    return ok;
}

// ---------------------------------------------------------------------------
// Aggregator State (used both per-thread and globally)
// ---------------------------------------------------------------------------

typedef struct {
    uint64_t count;
    cjsonl_dvec_t samples;
    double sum;
    double min_v;
    double max_v;
    cjsonl_ht_t ht;
    bool has_ht;
} agg_state_t;

static void agg_init(agg_state_t *a, const cjsonl_cfg_t *cfg) {
    a->count = 0;
    cjsonl_dvec_init(&a->samples);
    a->sum = 0.0;
    a->min_v = DBL_MAX;
    a->max_v = -DBL_MAX;
    a->has_ht = (cfg->group_field != nullptr);
    if (a->has_ht) {
        cjsonl_ht_init(&a->ht, cfg->mode == CJSONL_MODE_STATS);
    }
}

static void agg_destroy(agg_state_t *a) {
    cjsonl_dvec_destroy(&a->samples);
    if (a->has_ht) {
        cjsonl_ht_destroy(&a->ht);
    }
}

// ---------------------------------------------------------------------------
// Core Line Processing Helpers
// ---------------------------------------------------------------------------

AG_INLINE bool trim_and_check_line(const char *line, size_t *len_io) {
    size_t len = *len_io;
    while (len > 0 && line[len - 1u] == '\r') {
        len--;
    }
    *len_io = len;
    if (len == 0) return false;
    if (AG_LIKELY((unsigned char)line[0] > ' ')) return true;
    for (size_t i = 0; i < len; ++i) {
        if ((unsigned char)line[i] > ' ') return true;
    }
    return false;
}

static bool process_line_agg(const cjsonl_cfg_t *cfg, agg_state_t *agg, const char *line,
                             size_t len) {
    if (!trim_and_check_line(line, &len)) return true;

    // Fast path: pure ungrouped --count with no filters
    if (cfg->mode == CJSONL_MODE_COUNT && !agg->has_ht && cfg->pred_count == 0 &&
        !cfg->has_since && !cfg->has_until) {
        agg->count++;
        return true;
    }

    if (cfg->pred_count > 0 && !cjsonl_line_prefilter(cfg, line, len)) {
        return true;
    }

    cjsonl_row_t row;
    if (!cjsonl_extract_and_filter(cfg, line, len, &row)) return true;

    if (cfg->mode == CJSONL_MODE_COUNT) {
        agg->count++;
        if (agg->has_ht) {
            char kbuf[256];
            char *heap = nullptr;
            size_t klen = 0;
            const char *k = extract_group_key(&row.vals[cfg->group_slot], kbuf, sizeof(kbuf),
                                              &heap, &klen);
            bool ok = cjsonl_ht_add_count(&agg->ht, k, klen, 1u);
            free(heap);
            return ok;
        }
        return true;
    }

    // CJSONL_MODE_STATS
    const cjsonl_val_t *sv = &row.vals[cfg->stats_slot];
    if (sv->kind != CJSONL_VAL_NUMBER) return true;
    double dv = 0.0;
    if (!cjsonl_parse_double(sv->raw, sv->raw_len, &dv)) return true;

    if (agg->has_ht) {
        char kbuf[256];
        char *heap = nullptr;
        size_t klen = 0;
        const char *k =
            extract_group_key(&row.vals[cfg->group_slot], kbuf, sizeof(kbuf), &heap, &klen);
        bool ok = cjsonl_ht_add_sample(&agg->ht, k, klen, dv);
        free(heap);
        return ok;
    }

    if (!cjsonl_dvec_push(&agg->samples, dv)) return false;
    agg->count++;
    agg->sum += dv;
    if (dv < agg->min_v) agg->min_v = dv;
    if (dv > agg->max_v) agg->max_v = dv;
    return true;
}

static bool process_line_slice_to_buf(const cjsonl_cfg_t *cfg, const proj_cache_t *pc,
                                      const char *line, size_t len, ag_buf_t *out,
                                      uint64_t *match_count) {
    if (!trim_and_check_line(line, &len)) return true;

    if (cfg->pred_count > 0 && !cjsonl_line_prefilter(cfg, line, len)) {
        return true;
    }

    bool need_extract =
        (cfg->pred_count > 0 || cfg->has_since || cfg->has_until || cfg->field_count > 0);
    cjsonl_row_t row;
    if (need_extract) {
        if (!cjsonl_extract_and_filter(cfg, line, len, &row)) return true;
    }

    (*match_count)++;
    return format_projected_line_cached(cfg, pc, &row, line, len, out);
}

// ---------------------------------------------------------------------------
// Slice Emitter (handles direct flush, --head N, and --tail N)
// ---------------------------------------------------------------------------

typedef struct {
    int out_fd;
    bool has_head;
    bool has_tail;
    uint64_t head_n;
    uint64_t seen;
    bool stopped;
    bool io_err;
    ag_buf_t out_buf;
    ag_buf_t line_tmp;
    tail_ring_t ring;
} slice_sink_t;

static bool slice_sink_init(slice_sink_t *s, const cjsonl_cfg_t *cfg, int out_fd) {
    memset(s, 0, sizeof(*s));
    s->out_fd = out_fd;
    s->has_head = cfg->has_head;
    s->has_tail = cfg->has_tail;
    s->head_n = cfg->head_n;
    s->stopped = (cfg->has_head && cfg->head_n == 0);
    ag_buf_init(&s->out_buf);
    ag_buf_init(&s->line_tmp);
    if (cfg->has_tail) {
        if (!tail_ring_init(&s->ring, (size_t)cfg->tail_n)) return false;
    }
    return true;
}

static void slice_sink_destroy(slice_sink_t *s) {
    ag_buf_destroy(&s->out_buf);
    ag_buf_destroy(&s->line_tmp);
    tail_ring_destroy(&s->ring);
}

static bool slice_sink_emit_formatted_line(slice_sink_t *s, const char *data, size_t len) {
    if (s->stopped) return true;
    if (s->has_head && s->seen >= s->head_n) {
        s->stopped = true;
        return true;
    }
    s->seen++;
    if (s->has_head && s->seen >= s->head_n) {
        s->stopped = true;
    }

    if (s->has_tail) {
        return tail_ring_push(&s->ring, data, len);
    }

    if (!ag_buf_append(&s->out_buf, data, len)) return false;
    if (s->out_buf.len >= CJSONL_STREAM_BUF_SIZE) {
        if (!ag_write_all_fd(s->out_fd, s->out_buf.data, s->out_buf.len)) {
            s->io_err = true;
            s->stopped = true;
            return false;
        }
        s->out_buf.len = 0;
    }
    return true;
}

static bool slice_sink_emit_chunk_buf(slice_sink_t *s, const char *data, size_t len) {
    if (len == 0 || s->stopped) return true;
    if (!s->has_head && !s->has_tail) {
        if (s->out_buf.len > 0) {
            if (!ag_write_all_fd(s->out_fd, s->out_buf.data, s->out_buf.len)) {
                s->io_err = true;
                s->stopped = true;
                return false;
            }
            s->out_buf.len = 0;
        }
        if (!ag_write_all_fd(s->out_fd, data, len)) {
            s->io_err = true;
            s->stopped = true;
            return false;
        }
        return true;
    }

    // Split formatted lines and feed head/tail state
    const char *p = data;
    const char *end = data + len;
    while (p < end && !s->stopped) {
        const char *nl = (const char *)memchr(p, '\n', (size_t)(end - p));
        size_t llen = (nl != nullptr) ? (size_t)(nl - p + 1) : (size_t)(end - p);
        if (!slice_sink_emit_formatted_line(s, p, llen)) return false;
        p += llen;
    }
    return true;
}

static bool slice_sink_finish(slice_sink_t *s) {
    if (s->io_err) return false;
    if (s->has_tail) {
        return tail_ring_flush(&s->ring, s->out_fd);
    }
    if (s->out_buf.len > 0) {
        if (!ag_write_all_fd(s->out_fd, s->out_buf.data, s->out_buf.len)) {
            s->io_err = true;
            return false;
        }
        s->out_buf.len = 0;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Single-Threaded 256 KiB Streaming Engine
// ---------------------------------------------------------------------------

static bool stream_fd_agg(int fd, const cjsonl_cfg_t *cfg, agg_state_t *agg) {
    size_t cap = CJSONL_STREAM_BUF_SIZE;
    char *buf = (char *)malloc(cap);
    if (buf == nullptr) return false;

    size_t carry = 0;
    bool ok = true;

    for (;;) {
        if (carry == cap) {
            size_t ncap = 0;
            if (ckd_mul(&ncap, cap, 2u)) {
                ok = false;
                break;
            }
            char *nb = (char *)realloc(buf, ncap);
            if (nb == nullptr) {
                ok = false;
                break;
            }
            buf = nb;
            cap = ncap;
        }
        ssize_t n = read(fd, buf + carry, cap - carry);
        if (n < 0) {
            if (errno == EINTR) continue;
            ok = false;
            break;
        }
        if (n == 0) break;

        size_t total = carry + (size_t)n;
        const char *p = buf;
        const char *end = buf + total;
        while (p < end) {
            const char *nl = (const char *)memchr(p, '\n', (size_t)(end - p));
            if (nl == nullptr) break;
            if (!process_line_agg(cfg, agg, p, (size_t)(nl - p))) {
                ok = false;
                break;
            }
            p = nl + 1;
        }
        if (!ok) break;

        carry = (size_t)(end - p);
        if (carry > 0 && p != buf) {
            memmove(buf, p, carry);
        }
    }

    if (ok && carry > 0) {
        ok = process_line_agg(cfg, agg, buf, carry);
    }

    free(buf);
    return ok;
}

static bool stream_fd_slice(int fd, const cjsonl_cfg_t *cfg, const proj_cache_t *pc,
                            slice_sink_t *sink) {
    if (sink->stopped) return true;
    size_t cap = CJSONL_STREAM_BUF_SIZE;
    char *buf = (char *)malloc(cap);
    if (buf == nullptr) return false;

    size_t carry = 0;
    bool ok = true;

    for (;;) {
        if (sink->stopped) break;
        if (carry == cap) {
            size_t ncap = 0;
            if (ckd_mul(&ncap, cap, 2u)) {
                ok = false;
                break;
            }
            char *nb = (char *)realloc(buf, ncap);
            if (nb == nullptr) {
                ok = false;
                break;
            }
            buf = nb;
            cap = ncap;
        }
        ssize_t n = read(fd, buf + carry, cap - carry);
        if (n < 0) {
            if (errno == EINTR) continue;
            ok = false;
            break;
        }
        if (n == 0) break;

        size_t total = carry + (size_t)n;
        const char *p = buf;
        const char *end = buf + total;
        while (p < end && !sink->stopped) {
            const char *nl = (const char *)memchr(p, '\n', (size_t)(end - p));
            if (nl == nullptr) break;
            sink->line_tmp.len = 0;
            uint64_t m = 0;
            if (!process_line_slice_to_buf(cfg, pc, p, (size_t)(nl - p), &sink->line_tmp, &m)) {
                ok = false;
                break;
            }
            if (m > 0) {
                if (!slice_sink_emit_formatted_line(sink, sink->line_tmp.data, sink->line_tmp.len)) {
                    ok = false;
                    break;
                }
            }
            p = nl + 1;
        }
        if (!ok || sink->stopped) break;

        carry = (size_t)(end - p);
        if (carry > 0 && p != buf) {
            memmove(buf, p, carry);
        }
    }

    if (ok && !sink->stopped && carry > 0) {
        sink->line_tmp.len = 0;
        uint64_t m = 0;
        if (process_line_slice_to_buf(cfg, pc, buf, carry, &sink->line_tmp, &m)) {
            if (m > 0) {
                ok = slice_sink_emit_formatted_line(sink, sink->line_tmp.data, sink->line_tmp.len);
            }
        } else {
            ok = false;
        }
    }

    free(buf);
    return ok;
}

// ---------------------------------------------------------------------------
// Parallel pread() Boundary Alignment Helper
// ---------------------------------------------------------------------------

// Finds byte offset immediately after the first '\n' at or after `from`, or `fsize` if none.
static off_t find_next_line_start(int fd, off_t from, off_t fsize) {
    if (from <= 0) return 0;
    if (from >= fsize) return fsize;

    char probe[4096];
    off_t off = from;
    while (off < fsize) {
        size_t want = sizeof(probe);
        if ((off_t)want > fsize - off) want = (size_t)(fsize - off);
        ssize_t n = pread(fd, probe, want, off);
        if (n < 0) {
            if (errno == EINTR) continue;
            return fsize;
        }
        if (n == 0) return fsize;
        const char *nl = (const char *)memchr(probe, '\n', (size_t)n);
        if (nl != nullptr) {
            return off + (off_t)(nl - probe) + 1;
        }
        off += n;
    }
    return fsize;
}

// ---------------------------------------------------------------------------
// Parallel pread() Aggregation Engine (--count, --stats, --group-by)
// ---------------------------------------------------------------------------

typedef struct {
    alignas(AG_CACHE_LINE) int fd;
    off_t start;
    off_t end;
    const cjsonl_cfg_t *cfg;
    agg_state_t agg;
    bool ok;
} agg_worker_t;

static void run_agg_range(agg_worker_t *w) {
    w->ok = true;
    if (w->start >= w->end) return;

    size_t cap = CJSONL_STREAM_BUF_SIZE;
    char *buf = (char *)malloc(cap);
    if (buf == nullptr) {
        w->ok = false;
        return;
    }

    off_t pos = w->start;
    size_t carry = 0;

    while (pos < w->end) {
        if (carry == cap) {
            size_t ncap = 0;
            if (ckd_mul(&ncap, cap, 2u)) {
                w->ok = false;
                break;
            }
            char *nb = (char *)realloc(buf, ncap);
            if (nb == nullptr) {
                w->ok = false;
                break;
            }
            buf = nb;
            cap = ncap;
        }
        size_t want = cap - carry;
        off_t rem = w->end - pos;
        if ((off_t)want > rem) want = (size_t)rem;

        ssize_t n = pread(w->fd, buf + carry, want, pos);
        if (n < 0) {
            if (errno == EINTR) continue;
            w->ok = false;
            break;
        }
        if (n == 0) break;
        pos += n;

        size_t total = carry + (size_t)n;
        const char *p = buf;
        const char *end = buf + total;
        while (p < end) {
            const char *nl = (const char *)memchr(p, '\n', (size_t)(end - p));
            if (nl == nullptr) break;
            if (!process_line_agg(w->cfg, &w->agg, p, (size_t)(nl - p))) {
                w->ok = false;
                break;
            }
            p = nl + 1;
        }
        if (!w->ok) break;

        carry = (size_t)(end - p);
        if (carry > 0 && p != buf) {
            memmove(buf, p, carry);
        }
    }

    if (w->ok && carry > 0) {
        w->ok = process_line_agg(w->cfg, &w->agg, buf, carry);
    }

    free(buf);
}

static void *agg_worker_thread(void *arg) {
#if defined(__APPLE__)
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif
    run_agg_range((agg_worker_t *)arg);
    return nullptr;
}

static bool parallel_fd_agg(int fd, off_t fsize, const cjsonl_cfg_t *cfg, agg_state_t *global_agg,
                            size_t nt) {
    size_t max_chunks = (size_t)(fsize / (off_t)(1024 * 1024));
    if (max_chunks < 2u) return stream_fd_agg(fd, cfg, global_agg);
    if (nt > max_chunks) nt = max_chunks;
    if (nt > CJSONL_MAX_THREADS) nt = CJSONL_MAX_THREADS;

    agg_worker_t *workers = (agg_worker_t *)aligned_alloc(
        AG_CACHE_LINE, ((nt * sizeof(agg_worker_t) + AG_CACHE_LINE - 1u) / AG_CACHE_LINE) *
                           AG_CACHE_LINE);
    if (workers == nullptr) return stream_fd_agg(fd, cfg, global_agg);

    // Compute exact newline-aligned byte ranges
    off_t prev_end = 0;
    for (size_t t = 0; t < nt; ++t) {
        workers[t].fd = fd;
        workers[t].cfg = cfg;
        workers[t].ok = true;
        agg_init(&workers[t].agg, cfg);
        workers[t].start = prev_end;
        if (t + 1u == nt) {
            workers[t].end = fsize;
        } else {
            off_t approx = (off_t)(((uint64_t)fsize * (uint64_t)(t + 1u)) / (uint64_t)nt);
            off_t aligned = (approx > prev_end) ? find_next_line_start(fd, approx, fsize) : prev_end;
            workers[t].end = aligned;
            prev_end = aligned;
        }
    }

    pthread_attr_t attr;
    bool has_attr = (pthread_attr_init(&attr) == 0);
#if defined(__APPLE__)
    if (has_attr) {
        (void)pthread_attr_set_qos_class_np(&attr, QOS_CLASS_USER_INITIATED, 0);
    }
#endif

    pthread_t tids[CJSONL_MAX_THREADS];
    bool thread_started[CJSONL_MAX_THREADS] = {};
    for (size_t t = 1u; t < nt; ++t) {
        if (pthread_create(&tids[t], has_attr ? &attr : nullptr, agg_worker_thread, &workers[t]) ==
            0) {
            thread_started[t] = true;
        } else {
            // Fallback: run on main thread if pthread_create fails
            run_agg_range(&workers[t]);
        }
    }
    if (has_attr) {
        pthread_attr_destroy(&attr);
    }

    // Worker 0 executes on main thread
    run_agg_range(&workers[0]);

    for (size_t t = 1u; t < nt; ++t) {
        if (thread_started[t]) {
            pthread_join(tids[t], nullptr);
        }
    }

    // Merge worker results into global_agg
    bool ok = true;
    size_t total_new_samples = 0;
    size_t total_ht_keys = 0;
    for (size_t t = 0; t < nt; ++t) {
        if (!workers[t].ok) ok = false;
        total_new_samples += workers[t].agg.samples.len;
        total_ht_keys += workers[t].agg.ht.len;
    }

    if (ok && cfg->mode == CJSONL_MODE_STATS && !global_agg->has_ht && total_new_samples > 0) {
        ok = cjsonl_dvec_reserve(&global_agg->samples, total_new_samples);
    }
    if (ok && global_agg->has_ht && total_ht_keys > 0 && global_agg->ht.len > 0) {
        ok = cjsonl_ht_reserve(&global_agg->ht, global_agg->ht.len + total_ht_keys);
    }

    for (size_t t = 0; ok && t < nt; ++t) {
        agg_state_t *wa = &workers[t].agg;
        global_agg->count += wa->count;
        if (global_agg->has_ht) {
            bool was_empty = (global_agg->ht.len == 0);
            ok = cjsonl_ht_merge(&global_agg->ht, &wa->ht);
            if (ok && was_empty && nt > 1u && total_ht_keys > global_agg->ht.len) {
                // Pre-size merged table once after zero-copy takeover of first worker
                size_t est = total_ht_keys;
                // For low-cardinality groups (like service names), cap reserve to avoid over-alloc
                if (global_agg->ht.len <= 1024u && est > global_agg->ht.len * 4u) {
                    est = global_agg->ht.len * 4u;
                }
                ok = cjsonl_ht_reserve(&global_agg->ht, est);
            }
        } else if (cfg->mode == CJSONL_MODE_STATS && wa->samples.len > 0) {
            ok = cjsonl_dvec_append(&global_agg->samples, &wa->samples);
            global_agg->sum += wa->sum;
            if (wa->min_v < global_agg->min_v) global_agg->min_v = wa->min_v;
            if (wa->max_v > global_agg->max_v) global_agg->max_v = wa->max_v;
        }
    }

    for (size_t t = 0; t < nt; ++t) {
        agg_destroy(&workers[t].agg);
    }
    free(workers);
    return ok;
}

// ---------------------------------------------------------------------------
// Parallel Order-Preserving Wave pread() Engine (Slice / Project)
// ---------------------------------------------------------------------------

typedef struct {
    alignas(AG_CACHE_LINE) off_t start;
    off_t end;
    ag_buf_t out;
    char *read_buf;
    size_t read_cap;
    uint64_t match_count;
    bool ok;
} slice_worker_t;

typedef struct {
    int fd;
    const cjsonl_cfg_t *cfg;
    const proj_cache_t *pc;
    slice_worker_t *workers;
    size_t nt;

    pthread_mutex_t mu;
    pthread_cond_t start_cv;
    pthread_cond_t done_cv;
    uint64_t wave_gen;
    size_t active_chunks;
    size_t workers_done;
    bool shutdown;
} wave_pool_t;

static void run_slice_range(int fd, const cjsonl_cfg_t *cfg, const proj_cache_t *pc,
                            slice_worker_t *w) {
    w->out.len = 0;
    w->match_count = 0;
    w->ok = true;
    if (w->start >= w->end) return;

    off_t pos = w->start;
    size_t carry = 0;

    while (pos < w->end) {
        if (carry == w->read_cap) {
            size_t ncap = 0;
            if (ckd_mul(&ncap, w->read_cap, 2u)) {
                w->ok = false;
                break;
            }
            char *nb = (char *)realloc(w->read_buf, ncap);
            if (nb == nullptr) {
                w->ok = false;
                break;
            }
            w->read_buf = nb;
            w->read_cap = ncap;
        }
        size_t want = w->read_cap - carry;
        off_t rem = w->end - pos;
        if ((off_t)want > rem) want = (size_t)rem;

        ssize_t n = pread(fd, w->read_buf + carry, want, pos);
        if (n < 0) {
            if (errno == EINTR) continue;
            w->ok = false;
            break;
        }
        if (n == 0) break;
        pos += n;

        size_t total = carry + (size_t)n;
        const char *p = w->read_buf;
        const char *end = w->read_buf + total;
        while (p < end) {
            const char *nl = (const char *)memchr(p, '\n', (size_t)(end - p));
            if (nl == nullptr) break;
            if (!process_line_slice_to_buf(cfg, pc, p, (size_t)(nl - p), &w->out,
                                           &w->match_count)) {
                w->ok = false;
                break;
            }
            p = nl + 1;
        }
        if (!w->ok) break;

        carry = (size_t)(end - p);
        if (carry > 0 && p != w->read_buf) {
            memmove(w->read_buf, p, carry);
        }
    }

    if (w->ok && carry > 0) {
        w->ok = process_line_slice_to_buf(cfg, pc, w->read_buf, carry, &w->out, &w->match_count);
    }
}

typedef struct {
    wave_pool_t *pool;
    size_t tid;
} wave_arg_t;

static void *wave_worker_fn(void *arg) {
#if defined(__APPLE__)
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif
    wave_arg_t *wa = (wave_arg_t *)arg;
    wave_pool_t *pool = wa->pool;
    size_t tid = wa->tid;
    uint64_t my_gen = 0;

    for (;;) {
        pthread_mutex_lock(&pool->mu);
        while (!pool->shutdown && pool->wave_gen == my_gen) {
            pthread_cond_wait(&pool->start_cv, &pool->mu);
        }
        if (pool->shutdown) {
            pthread_mutex_unlock(&pool->mu);
            break;
        }
        my_gen = pool->wave_gen;
        size_t active = pool->active_chunks;
        pthread_mutex_unlock(&pool->mu);

        if (tid < active) {
            run_slice_range(pool->fd, pool->cfg, pool->pc, &pool->workers[tid]);
        }

        pthread_mutex_lock(&pool->mu);
        pool->workers_done++;
        if (pool->workers_done == pool->nt - 1u) {
            pthread_cond_signal(&pool->done_cv);
        }
        pthread_mutex_unlock(&pool->mu);
    }
    return nullptr;
}

static bool parallel_fd_slice(int fd, off_t fsize, const cjsonl_cfg_t *cfg, const proj_cache_t *pc,
                              slice_sink_t *sink, size_t nt) {
    if (sink->stopped) return true;
    // If --head N with small N and no filters, streaming finishes in microseconds
    if (cfg->has_head && cfg->head_n <= 1024u && cfg->pred_count == 0 && !cfg->has_since &&
        !cfg->has_until) {
        return stream_fd_slice(fd, cfg, pc, sink);
    }

    if (nt > CJSONL_MAX_THREADS) nt = CJSONL_MAX_THREADS;
    if (nt < 2u) return stream_fd_slice(fd, cfg, pc, sink);

    slice_worker_t *workers = (slice_worker_t *)aligned_alloc(
        AG_CACHE_LINE, ((nt * sizeof(slice_worker_t) + AG_CACHE_LINE - 1u) / AG_CACHE_LINE) *
                           AG_CACHE_LINE);
    if (workers == nullptr) return stream_fd_slice(fd, cfg, pc, sink);

    bool init_ok = true;
    for (size_t t = 0; t < nt; ++t) {
        memset(&workers[t], 0, sizeof(workers[t]));
        ag_buf_init(&workers[t].out);
        workers[t].read_cap = CJSONL_STREAM_BUF_SIZE;
        workers[t].read_buf = (char *)malloc(workers[t].read_cap);
        if (workers[t].read_buf == nullptr) {
            init_ok = false;
        }
    }
    if (!init_ok) {
        for (size_t t = 0; t < nt; ++t) {
            free(workers[t].read_buf);
            ag_buf_destroy(&workers[t].out);
        }
        free(workers);
        return stream_fd_slice(fd, cfg, pc, sink);
    }

    wave_pool_t pool;
    memset(&pool, 0, sizeof(pool));
    pool.fd = fd;
    pool.cfg = cfg;
    pool.pc = pc;
    pool.workers = workers;
    pool.nt = nt;
    pthread_mutex_init(&pool.mu, nullptr);
    pthread_cond_init(&pool.start_cv, nullptr);
    pthread_cond_init(&pool.done_cv, nullptr);

    pthread_attr_t attr;
    bool has_attr = (pthread_attr_init(&attr) == 0);
#if defined(__APPLE__)
    if (has_attr) {
        (void)pthread_attr_set_qos_class_np(&attr, QOS_CLASS_USER_INITIATED, 0);
    }
#endif

    pthread_t tids[CJSONL_MAX_THREADS];
    wave_arg_t wargs[CJSONL_MAX_THREADS];
    size_t spawned = 0;
    for (size_t t = 1u; t < nt; ++t) {
        wargs[t] = (wave_arg_t){.pool = &pool, .tid = t};
        if (pthread_create(&tids[t], has_attr ? &attr : nullptr, wave_worker_fn, &wargs[t]) == 0) {
            spawned++;
        } else {
            break;
        }
    }
    if (has_attr) {
        pthread_attr_destroy(&attr);
    }
    if (spawned < nt - 1u) {
        // Cleanly shut down partial pool and fall back to streaming
        pthread_mutex_lock(&pool.mu);
        pool.shutdown = true;
        pthread_cond_broadcast(&pool.start_cv);
        pthread_mutex_unlock(&pool.mu);
        for (size_t t = 1u; t <= spawned; ++t) {
            pthread_join(tids[t], nullptr);
        }
        pthread_cond_destroy(&pool.done_cv);
        pthread_cond_destroy(&pool.start_cv);
        pthread_mutex_destroy(&pool.mu);
        for (size_t t = 0; t < nt; ++t) {
            free(workers[t].read_buf);
            ag_buf_destroy(&workers[t].out);
        }
        free(workers);
        return stream_fd_slice(fd, cfg, pc, sink);
    }

    // Choose wave chunk size: larger chunks reduce barrier stalls when not early-stopping via --head
    off_t wave_chunk = (off_t)CJSONL_WAVE_CHUNK_SIZE;
    if (!cfg->has_head && (cfg->pred_count > 0 || cfg->has_since || cfg->has_until)) {
        off_t per_worker = (fsize + (off_t)nt - 1) / (off_t)nt;
        if (per_worker > wave_chunk) {
            wave_chunk = (per_worker <= (off_t)(8u * 1024u * 1024u))
                             ? per_worker
                             : (off_t)(8u * 1024u * 1024u);
        }
    }

    off_t cursor = 0;
    bool ok = true;

    while (cursor < fsize && !sink->stopped && ok) {
        size_t active = 0;
        for (size_t t = 0; t < nt && cursor < fsize; ++t) {
            off_t start = cursor;
            off_t approx_end = start + wave_chunk;
            off_t end =
                (approx_end >= fsize) ? fsize : find_next_line_start(fd, approx_end, fsize);
            workers[t].start = start;
            workers[t].end = end;
            cursor = end;
            active++;
        }

        // Dispatch wave to worker threads 1..nt-1
        pthread_mutex_lock(&pool.mu);
        pool.active_chunks = active;
        pool.workers_done = 0;
        pool.wave_gen++;
        pthread_cond_broadcast(&pool.start_cv);
        pthread_mutex_unlock(&pool.mu);

        // Main thread processes chunk 0
        if (active > 0) {
            run_slice_range(fd, cfg, pc, &workers[0]);
        }

        // Wait for all worker threads to finish this wave
        pthread_mutex_lock(&pool.mu);
        while (pool.workers_done < nt - 1u) {
            pthread_cond_wait(&pool.done_cv, &pool.mu);
        }
        pthread_mutex_unlock(&pool.mu);

        // Emit results in strict sequential order 0..active-1
        for (size_t t = 0; t < active; ++t) {
            if (!workers[t].ok) {
                ok = false;
                break;
            }
            if (workers[t].out.len > 0) {
                if (!slice_sink_emit_chunk_buf(sink, workers[t].out.data, workers[t].out.len)) {
                    ok = false;
                    break;
                }
            }
            if (sink->stopped) break;
        }
    }

    // Shutdown worker pool cleanly
    pthread_mutex_lock(&pool.mu);
    pool.shutdown = true;
    pthread_cond_broadcast(&pool.start_cv);
    pthread_mutex_unlock(&pool.mu);

    for (size_t t = 1u; t < nt; ++t) {
        pthread_join(tids[t], nullptr);
    }

    pthread_cond_destroy(&pool.done_cv);
    pthread_cond_destroy(&pool.start_cv);
    pthread_mutex_destroy(&pool.mu);
    for (size_t t = 0; t < nt; ++t) {
        free(workers[t].read_buf);
        ag_buf_destroy(&workers[t].out);
    }
    free(workers);
    return ok;
}

// ---------------------------------------------------------------------------
// Top-Level Runner
// ---------------------------------------------------------------------------

int cjsonl_run(const cjsonl_cfg_t *cfg, const char *const *paths, size_t path_count, int out_fd) {
    size_t nt = effective_threads(cfg);

    const char *stdin_only[1] = {"-"};
    if (path_count == 0) {
        paths = stdin_only;
        path_count = 1u;
    }

    if (cfg->mode == CJSONL_MODE_SLICE) {
        proj_cache_t pc;
        proj_cache_init(&pc, cfg);
        slice_sink_t sink;
        if (!slice_sink_init(&sink, cfg, out_fd)) {
            proj_cache_destroy(&pc);
            fprintf(stderr, "cjsonl: out of memory\n");
            return 1;
        }

        int rc = 0;
        for (size_t i = 0; i < path_count && !sink.stopped; ++i) {
            const char *path = paths[i];
            int fd = STDIN_FILENO;
            bool close_fd = false;
            if (strcmp(path, "-") != 0) {
                fd = open(path, O_RDONLY | O_CLOEXEC);
                if (fd < 0) {
                    fprintf(stderr, "cjsonl: %s: %s\n", path, strerror(errno));
                    rc = 1;
                    continue;
                }
                close_fd = true;
            }

            struct stat st;
            bool ok;
            if (nt > 1u && fstat(fd, &st) == 0 && S_ISREG(st.st_mode) &&
                st.st_size >= (off_t)CJSONL_PARALLEL_THRESHOLD) {
                ok = parallel_fd_slice(fd, st.st_size, cfg, &pc, &sink, nt);
            } else {
                ok = stream_fd_slice(fd, cfg, &pc, &sink);
            }

            if (close_fd) close(fd);
            if (!ok) {
                if (sink.io_err && errno == EPIPE) {
                    break;
                }
                if (!sink.io_err) {
                    fprintf(stderr, "cjsonl: error reading %s: %s\n", path, strerror(errno));
                }
                rc = 1;
                break;
            }
        }

        if (!slice_sink_finish(&sink)) {
            if (errno != EPIPE) rc = 1;
        }
        slice_sink_destroy(&sink);
        proj_cache_destroy(&pc);
        return rc;
    }

    // Aggregation mode: CJSONL_MODE_COUNT or CJSONL_MODE_STATS
    agg_state_t agg;
    agg_init(&agg, cfg);
    int rc = 0;

    for (size_t i = 0; i < path_count; ++i) {
        const char *path = paths[i];
        int fd = STDIN_FILENO;
        bool close_fd = false;
        if (strcmp(path, "-") != 0) {
            fd = open(path, O_RDONLY | O_CLOEXEC);
            if (fd < 0) {
                fprintf(stderr, "cjsonl: %s: %s\n", path, strerror(errno));
                rc = 1;
                continue;
            }
            close_fd = true;
        }

        struct stat st;
        bool ok;
        if (nt > 1u && fstat(fd, &st) == 0 && S_ISREG(st.st_mode) &&
            st.st_size >= (off_t)CJSONL_PARALLEL_THRESHOLD) {
            ok = parallel_fd_agg(fd, st.st_size, cfg, &agg, nt);
        } else {
            ok = stream_fd_agg(fd, cfg, &agg);
        }

        if (close_fd) close(fd);
        if (!ok) {
            fprintf(stderr, "cjsonl: error reading %s: %s\n", path, strerror(errno));
            rc = 1;
            break;
        }
    }

    ag_buf_t out;
    ag_buf_init(&out);
    bool fmt_ok = true;

    if (agg.has_ht) {
        bool has_stats = (cfg->mode == CJSONL_MODE_STATS);
        size_t ngroups = 0;
        cjsonl_group_result_t *rows = cjsonl_ht_finalize(&agg.ht, has_stats, &ngroups);
        if (agg.ht.len > 0 && rows == nullptr) {
            fmt_ok = false;
        } else {
            fmt_ok = cjsonl_format_groups(&out, cfg->group_field, cfg->stats_field, rows, ngroups,
                                          has_stats, cfg->json_output);
        }
        free(rows);
    } else if (cfg->mode == CJSONL_MODE_COUNT) {
        fmt_ok = cjsonl_format_count(&out, agg.count, cfg->json_output);
    } else {
        cjsonl_stats_t st;
        cjsonl_compute_stats_with_bounds(agg.samples.data, agg.samples.len, agg.sum, agg.min_v,
                                         agg.max_v, &st);
        fmt_ok = cjsonl_format_stats(&out, cfg->stats_field, &st, cfg->json_output);
    }

    if (!fmt_ok) {
        fprintf(stderr, "cjsonl: out of memory formatting output\n");
        rc = 1;
    } else if (out.len > 0) {
        if (!ag_write_all_fd(out_fd, out.data, out.len)) {
            if (errno != EPIPE) rc = 1;
        }
    }

    ag_buf_destroy(&out);
    agg_destroy(&agg);
    return rc;
}
