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
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <pthread/qos.h>
#include <sys/sysctl.h>
#endif

#if defined(__x86_64__)
#include <immintrin.h>
#endif

AG_INLINE void cjsonl_cpu_pause(void) {
#if defined(__aarch64__)
    __asm__ volatile("yield" ::: "memory");
#elif defined(__x86_64__)
    _mm_pause();
#endif
}

// ---------------------------------------------------------------------------
// Configuration Lifecycle & Thread Count Detection
// ---------------------------------------------------------------------------

void cjsonl_cfg_init(cjsonl_cfg_t *cfg) {
    memset(cfg, 0, sizeof(*cfg));
    cjsonl_plan_init(&cfg->plan);
    cfg->ts_slot = CJSONL_INVALID_SLOT;
    cfg->stats_slot = CJSONL_INVALID_SLOT;
    cfg->group_slot = CJSONL_INVALID_SLOT;
    cfg->distinct_slot = CJSONL_INVALID_SLOT;
}

void cjsonl_cfg_destroy(cjsonl_cfg_t *cfg) {
    cjsonl_free_pred_regexes(cfg);
    cjsonl_plan_destroy(&cfg->plan);
}

size_t cjsonl_default_threads(void) {
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n <= 1) return 1u;
    size_t nt = (size_t)n;
    if (nt > 16u) nt = 16u;
    return nt;
}

static size_t cjsonl_perf_cores(void) {
#if defined(__APPLE__)
    int32_t pcores = 0;
    size_t sz = sizeof(pcores);
    if (sysctlbyname("hw.perflevel0.physicalcpu", &pcores, &sz, nullptr, 0) == 0 && pcores > 0) {
        return (size_t)pcores;
    }
#endif
    return cjsonl_default_threads();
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

static bool append_tsv_escaped(ag_buf_t *out, const char *s, size_t len, bool escape_backslash) {
    size_t start = 0;
    for (size_t i = 0; i < len; ++i) {
        const char *esc = nullptr;
        switch (s[i]) {
        case '\t':
            esc = "\\t";
            break;
        case '\n':
            esc = "\\n";
            break;
        case '\r':
            esc = "\\r";
            break;
        case '\0':
            esc = "\\0";
            break;
        case '\\':
            if (!escape_backslash) continue;
            esc = "\\\\";
            break;
        default:
            continue;
        }
        if (i > start && !ag_buf_append(out, s + start, i - start)) return false;
        if (!ag_buf_append(out, esc, 2u)) return false;
        start = i + 1u;
    }
    if (start < len) {
        return ag_buf_append(out, s + start, len - start);
    }
    return true;
}

static bool append_tsv_str(ag_buf_t *out, const cjsonl_val_t *v) {
    if (v->raw_len < 2u) return true;
    const char *s = v->raw + 1;
    size_t slen = v->raw_len - 2u;
    if (AG_LIKELY(!v->has_escapes)) {
        return append_tsv_escaped(out, s, slen, true);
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
    bool ok = append_tsv_escaped(out, dst, ulen, true);
    free(heap);
    return ok;
}

static bool append_csv_field(ag_buf_t *out, const char *s, size_t len) {
    bool needs_quote = false;
    for (size_t i = 0; i < len; ++i) {
        char c = s[i];
        if (c == ',' || c == '"' || c == '\n' || c == '\r') {
            needs_quote = true;
            break;
        }
    }
    if (!needs_quote) {
        return ag_buf_append(out, s, len);
    }
    if (!ag_buf_append_ch(out, '"')) return false;
    size_t start = 0;
    for (size_t i = 0; i < len; ++i) {
        if (s[i] == '"') {
            if (i > start && !ag_buf_append(out, s + start, i - start)) return false;
            if (!ag_buf_append(out, "\"\"", 2u)) return false;
            start = i + 1u;
        }
    }
    if (start < len && !ag_buf_append(out, s + start, len - start)) return false;
    return ag_buf_append_ch(out, '"');
}

static bool append_csv_str(ag_buf_t *out, const cjsonl_val_t *v) {
    if (v->raw_len < 2u) return true;
    const char *s = v->raw + 1;
    size_t slen = v->raw_len - 2u;
    if (AG_LIKELY(!v->has_escapes)) {
        return append_csv_field(out, s, slen);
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
    bool ok = append_csv_field(out, dst, ulen);
    free(heap);
    return ok;
}

bool cjsonl_format_csv_header(const cjsonl_cfg_t *cfg, ag_buf_t *out) {
    for (size_t i = 0; i < cfg->field_count; ++i) {
        if (i > 0 && !ag_buf_append_ch(out, ',')) return false;
        const char *fname = cfg->field_names[i];
        if (!append_csv_field(out, fname, strlen(fname))) return false;
    }
    return ag_buf_append_ch(out, '\n');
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
        size_t need = raw_len + 1u;
        if (AG_UNLIKELY(out->cap - out->len < need)) {
            if (!ag_buf_reserve(out, need)) return false;
        }
        memcpy(out->data + out->len, raw_line, raw_len);
        out->data[out->len + raw_len] = '\n';
        out->len += need;
        return true;
    }

    if (cfg->out_fmt == CJSONL_OUT_JSONL) {
        if (AG_LIKELY(pc != nullptr && pc->valid && pc->storage.data != nullptr)) {
            size_t nfields = cfg->field_count;
            size_t need = 2u;  // "}\n"
            for (size_t i = 0; i < nfields; ++i) {
                const cjsonl_val_t *v = &row->vals[cfg->field_slots[i]];
                need += pc->pfx_len[i] +
                        ((v->kind == CJSONL_VAL_MISSING) ? 4u : (size_t)v->raw_len);
            }
            if (AG_UNLIKELY(out->cap - out->len < need)) {
                if (!ag_buf_reserve(out, need)) return false;
            }
            char *dst = out->data + out->len;
            const char *pfx_base = pc->storage.data;
            for (size_t i = 0; i < nfields; ++i) {
                size_t plen = pc->pfx_len[i];
                memcpy(dst, pfx_base + pc->pfx_off[i], plen);
                dst += plen;
                const cjsonl_val_t *v = &row->vals[cfg->field_slots[i]];
                if (AG_UNLIKELY(v->kind == CJSONL_VAL_MISSING)) {
                    memcpy(dst, "null", 4u);
                    dst += 4u;
                } else {
                    size_t vlen = v->raw_len;
                    memcpy(dst, v->raw, vlen);
                    dst += vlen;
                }
            }
            dst[0] = '}';
            dst[1] = '\n';
            out->len += need;
            return true;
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

    if (cfg->out_fmt == CJSONL_OUT_CSV) {
        for (size_t i = 0; i < cfg->field_count; ++i) {
            if (i > 0 && !ag_buf_append_ch(out, ',')) return false;
            const cjsonl_val_t *v = &row->vals[cfg->field_slots[i]];
            if (v->kind == CJSONL_VAL_MISSING || v->kind == CJSONL_VAL_NULL) {
                continue;
            }
            if (v->kind == CJSONL_VAL_STRING) {
                if (!append_csv_str(out, v)) return false;
            } else {
                if (!append_csv_field(out, v->raw, v->raw_len)) return false;
            }
        }
        return ag_buf_append_ch(out, '\n');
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
            if (cfg->out_fmt == CJSONL_OUT_TSV) {
                if (!append_tsv_str(out, v)) return false;
            } else {
                if (!append_unescaped_str(out, v)) return false;
            }
        } else {
            if (cfg->out_fmt == CJSONL_OUT_TSV) {
                if (!append_tsv_escaped(out, v->raw, v->raw_len, false)) return false;
            } else {
                if (!ag_buf_append(out, v->raw, v->raw_len)) return false;
            }
        }
    }
    return ag_buf_append_ch(out, '\n');
}

bool cjsonl_format_projected_line(const cjsonl_cfg_t *cfg, const cjsonl_row_t *row,
                                  const char *raw_line, size_t raw_len, ag_buf_t *out) {
    return format_projected_line_cached(cfg, nullptr, row, raw_line, raw_len, out);
}

// ---------------------------------------------------------------------------
// O(min(matches, N)) Lazily-Growing Circular Ring Buffer for --tail N
// ---------------------------------------------------------------------------

typedef struct {
    ag_buf_t *slots;
    size_t max_n;  // Requested --tail N cap (may be up to SIZE_MAX)
    size_t cap;    // Currently allocated slot count (0 <= cap <= max_n)
    size_t start;
    size_t count;
} tail_ring_t;

static bool tail_ring_init(tail_ring_t *r, uint64_t n) {
    r->slots = nullptr;
    r->max_n = (n > (uint64_t)SIZE_MAX) ? SIZE_MAX : (size_t)n;
    r->cap = 0;
    r->start = 0;
    r->count = 0;
    return true;
}

static void tail_ring_destroy(tail_ring_t *r) {
    if (r->slots != nullptr) {
        for (size_t i = 0; i < r->cap; ++i) {
            ag_buf_destroy(&r->slots[i]);
        }
        free(r->slots);
        r->slots = nullptr;
    }
    r->max_n = 0;
    r->cap = 0;
    r->start = 0;
    r->count = 0;
}

static bool tail_ring_push(tail_ring_t *r, const char *data, size_t len) {
    if (r->max_n == 0) return true;
    size_t idx;
    if (r->count < r->max_n) {
        if (r->count == r->cap) {
            size_t new_cap = 16u;
            if (r->cap > 0u) {
                if (ckd_mul(&new_cap, r->cap, 2u)) {
                    new_cap = r->max_n;
                }
            }
            if (new_cap > r->max_n) {
                new_cap = r->max_n;
            }
            size_t bytes = 0;
            if (ckd_mul(&bytes, new_cap, sizeof(ag_buf_t))) {
                return false;
            }
            ag_buf_t *ns = (ag_buf_t *)realloc(r->slots, bytes);
            if (ns == nullptr) {
                return false;
            }
            memset(ns + r->cap, 0, (new_cap - r->cap) * sizeof(ag_buf_t));
            r->slots = ns;
            r->cap = new_cap;
        }
        idx = r->count++;
    } else {
        idx = r->start;
        r->start = (r->start + 1u) % r->cap;
    }
    ag_buf_t *slot = &r->slots[idx];
    slot->len = 0;
    return ag_buf_append(slot, data, len);
}

static bool tail_ring_flush(const tail_ring_t *r, int out_fd) {
    if (r->count == 0u) return true;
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
    uint64_t nulls;
    uint64_t missing;
    cjsonl_dvec_t samples;
    double sum;
    double min_v;
    double max_v;
    cjsonl_ht_t ht;
    bool has_ht;
    cjsonl_schema_t *schema;
} agg_state_t;

static void agg_init(agg_state_t *a, const cjsonl_cfg_t *cfg) {
    a->count = 0;
    a->nulls = 0;
    a->missing = 0;
    cjsonl_dvec_init(&a->samples);
    a->sum = 0.0;
    a->min_v = DBL_MAX;
    a->max_v = -DBL_MAX;
    a->has_ht = (cfg->group_field != nullptr) ||
                (cfg->distinct_mode && cfg->mode == CJSONL_MODE_COUNT);
    if (a->has_ht) {
        cjsonl_ht_init(&a->ht, cfg->mode == CJSONL_MODE_STATS);
    }
    a->schema = (cfg->mode == CJSONL_MODE_SCHEMA) ? cjsonl_schema_create() : nullptr;
}

static void agg_destroy(agg_state_t *a) {
    cjsonl_dvec_destroy(&a->samples);
    if (a->has_ht) {
        cjsonl_ht_destroy(&a->ht);
    }
    cjsonl_schema_destroy(a->schema);
    a->schema = nullptr;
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

    // Schema inference mode (supports optional -w / --since / --until filters)
    if (cfg->mode == CJSONL_MODE_SCHEMA) {
        if (agg->schema == nullptr) return false;
        if (cfg->pred_count > 0 || cfg->has_since || cfg->has_until) {
            if (cfg->has_prefilter && !cjsonl_line_prefilter(cfg, line, len)) {
                return true;
            }
            cjsonl_row_t row;
            if (!cjsonl_extract_and_filter(cfg, line, len, &row)) return true;
        }
        return cjsonl_schema_ingest_line(agg->schema, line, len);
    }

    // Fast path: pure ungrouped --count with no filters
    if (cfg->mode == CJSONL_MODE_COUNT && !agg->has_ht && cfg->pred_count == 0 &&
        !cfg->has_since && !cfg->has_until) {
        agg->count++;
        return true;
    }

    // Fast path: ungrouped --stats FIELD with no filters (1-pass SIMD key + inline double parse)
    if (cfg->mode == CJSONL_MODE_STATS && !agg->has_ht && cfg->pred_count == 0 &&
        !cfg->has_since && !cfg->has_until) {
        double dv = 0.0;
        if (AG_LIKELY(cjsonl_extract_single_number(cfg, cfg->stats_slot, line, len, &dv))) {
            if (!cjsonl_dvec_push(&agg->samples, dv)) return false;
            agg->count++;
            agg->sum += dv;
            if (dv < agg->min_v) agg->min_v = dv;
            if (dv > agg->max_v) agg->max_v = dv;
            return true;
        }
        cjsonl_row_t row;
        cjsonl_extract_line(&cfg->plan, line, len, &row);
        const cjsonl_val_t *sv = &row.vals[cfg->stats_slot];
        if (sv->kind == CJSONL_VAL_NULL) {
            agg->nulls++;
        } else if (sv->kind == CJSONL_VAL_MISSING) {
            const char *s = line;
            while (s < line + len && (unsigned char)*s <= ' ') s++;
            if (s < line + len && *s == '{') agg->missing++;
        }
        return true;
    }

    if (cfg->has_prefilter && !cjsonl_line_prefilter(cfg, line, len)) {
        return true;
    }

    cjsonl_row_t row;
    bool need_extract = (cfg->pred_count > 0 || cfg->has_since || cfg->has_until ||
                         cfg->group_field != nullptr || cfg->stats_field != nullptr ||
                         cfg->distinct_field != nullptr || cfg->field_count > 0);
    if (need_extract) {
        if (!cjsonl_extract_and_filter(cfg, line, len, &row)) return true;
    }

    if (cfg->mode == CJSONL_MODE_COUNT) {
        agg->count++;
        if (agg->has_ht) {
            if (cfg->group_field != nullptr) {
                char kbuf[256];
                char *heap = nullptr;
                size_t klen = 0;
                const char *k = extract_group_key(&row.vals[cfg->group_slot], kbuf, sizeof(kbuf),
                                                  &heap, &klen);
                bool ok = cjsonl_ht_add_count(&agg->ht, k, klen, 1u);
                free(heap);
                return ok;
            }
            if (cfg->distinct_field != nullptr) {
                char kbuf[256];
                char *heap = nullptr;
                size_t klen = 0;
                const char *k = extract_group_key(&row.vals[cfg->distinct_slot], kbuf, sizeof(kbuf),
                                                  &heap, &klen);
                bool ok = cjsonl_ht_add_count(&agg->ht, k, klen, 1u);
                free(heap);
                return ok;
            }
            if (cfg->field_count > 0) {
                ag_buf_t tmp;
                ag_buf_init(&tmp);
                bool ok = format_projected_line_cached(cfg, nullptr, &row, line, len, &tmp);
                if (ok) {
                    size_t kl = tmp.len;
                    if (kl > 0 && tmp.data[kl - 1u] == '\n') kl--;
                    ok = cjsonl_ht_add_count(&agg->ht, tmp.data, kl, 1u);
                }
                ag_buf_destroy(&tmp);
                return ok;
            }
            return cjsonl_ht_add_count(&agg->ht, line, len, 1u);
        }
        return true;
    }

    // CJSONL_MODE_STATS
    const cjsonl_val_t *sv = &row.vals[cfg->stats_slot];
    if (sv->kind != CJSONL_VAL_NUMBER) {
        if (sv->kind == CJSONL_VAL_NULL) {
            agg->nulls++;
        } else if (sv->kind == CJSONL_VAL_MISSING) {
            const char *s = line;
            while (s < line + len && (unsigned char)*s <= ' ') s++;
            if (s < line + len && *s == '{') agg->missing++;
        }
        return true;
    }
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
                                      cjsonl_ht_t *distinct_ht, const char *line, size_t len,
                                      ag_buf_t *out, uint64_t *match_count) {
    if (!trim_and_check_line(line, &len)) return true;

    if (cfg->has_prefilter && !cjsonl_line_prefilter(cfg, line, len)) {
        return true;
    }

    bool need_extract = (cfg->pred_count > 0 || cfg->has_since || cfg->has_until ||
                         cfg->field_count > 0 || cfg->distinct_field != nullptr);
    cjsonl_row_t row;
    if (need_extract) {
        if (!cjsonl_extract_and_filter(cfg, line, len, &row)) return true;
    }

    if (distinct_ht != nullptr) {
        bool is_new = false;
        if (cfg->distinct_field != nullptr) {
            char kbuf[256];
            char *heap = nullptr;
            size_t klen = 0;
            const char *k = extract_group_key(&row.vals[cfg->distinct_slot], kbuf, sizeof(kbuf),
                                              &heap, &klen);
            bool ok = cjsonl_ht_insert_if_absent(distinct_ht, k, klen, &is_new);
            free(heap);
            if (!ok) return false;
            if (!is_new) return true;
        } else if (cfg->field_count > 0) {
            size_t prev_len = out->len;
            if (!format_projected_line_cached(cfg, pc, &row, line, len, out)) return false;
            size_t added = out->len - prev_len;
            size_t klen = (added > 0 && out->data[out->len - 1u] == '\n') ? (added - 1u) : added;
            if (!cjsonl_ht_insert_if_absent(distinct_ht, out->data + prev_len, klen, &is_new)) {
                return false;
            }
            if (!is_new) {
                out->len = prev_len;
                return true;
            }
            (*match_count)++;
            return true;
        } else {
            if (!cjsonl_ht_insert_if_absent(distinct_ht, line, len, &is_new)) return false;
            if (!is_new) return true;
        }
    }

    (*match_count)++;
    return format_projected_line_cached(cfg, pc, &row, line, len, out);
}

// ---------------------------------------------------------------------------
// Page-Aligned 256 KiB writev() Output Writer & Slice Emitter
// ---------------------------------------------------------------------------

typedef struct {
    int fd;
    char *buf;
    size_t pos;
    size_t cap;
    bool io_err;
    bool epipe;
} slice_out_t;

static bool slice_out_init(slice_out_t *o, int fd) {
    o->fd = fd;
    o->pos = 0;
    o->cap = CJSONL_STREAM_BUF_SIZE;
    o->io_err = false;
    o->epipe = false;
    void *raw = nullptr;
    if (posix_memalign(&raw, AG_PAGE_SIZE, o->cap) != 0 || raw == nullptr) {
        o->buf = nullptr;
        o->cap = 0;
        return false;
    }
    o->buf = (char *)raw;
    return true;
}

static void slice_out_destroy(slice_out_t *o) {
    free(o->buf);
    o->buf = nullptr;
    o->pos = 0;
    o->cap = 0;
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
        if (n < 0) return false;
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

static bool slice_out_write_bytes(slice_out_t *o, const char *data, size_t len) {
    if (len == 0u) return true;
    if (AG_UNLIKELY(o->io_err)) return false;

    size_t space = o->cap - o->pos;
    if (AG_LIKELY(len < space)) {
        memcpy(o->buf + o->pos, data, len);
        o->pos += len;
        return true;
    }

    if (o->pos > 0u) {
        size_t extra_blocks = (len - space) & ~(o->cap - 1u);
        size_t take = space + extra_blocks;
        if (take >= 32u * 1024u) {
            if (!writev_pair_all(o->fd, o->buf, o->pos, data, take)) {
                if (errno == EPIPE) o->epipe = true;
                o->io_err = true;
                o->pos = 0;
                return false;
            }
            o->pos = 0;
            data += take;
            len -= take;
        } else {
            memcpy(o->buf + o->pos, data, space);
            if (!ag_write_all_fd(o->fd, o->buf, o->cap)) {
                if (errno == EPIPE) o->epipe = true;
                o->io_err = true;
                o->pos = 0;
                return false;
            }
            o->pos = 0;
            data += space;
            len -= space;
        }
    }

    if (len >= o->cap) {
        size_t aligned_len = len & ~(o->cap - 1u);
        if (!ag_write_all_fd(o->fd, data, aligned_len)) {
            if (errno == EPIPE) o->epipe = true;
            o->io_err = true;
            return false;
        }
        data += aligned_len;
        len -= aligned_len;
    }

    if (len > 0u) {
        memcpy(o->buf, data, len);
        o->pos = len;
    }
    return true;
}

static bool slice_out_flush(slice_out_t *o) {
    if (o->pos == 0u) return !o->io_err;
    if (!ag_write_all_fd(o->fd, o->buf, o->pos)) {
        if (errno == EPIPE) o->epipe = true;
        o->io_err = true;
        o->pos = 0;
        return false;
    }
    o->pos = 0;
    return true;
}

typedef struct {
    int out_fd;
    bool has_head;
    bool has_tail;
    uint64_t head_n;
    uint64_t seen;
    bool stopped;
    bool io_err;
    bool epipe;
    slice_out_t writer;
    ag_buf_t line_tmp;
    tail_ring_t ring;
    cjsonl_ht_t distinct_ht;
    bool has_distinct;
} slice_sink_t;

static bool slice_sink_init(slice_sink_t *s, const cjsonl_cfg_t *cfg, int out_fd) {
    memset(s, 0, sizeof(*s));
    s->out_fd = out_fd;
    s->has_head = cfg->has_head;
    s->has_tail = cfg->has_tail;
    s->head_n = cfg->head_n;
    s->stopped = (cfg->has_head && cfg->head_n == 0);
    ag_buf_init(&s->line_tmp);
    s->has_distinct = cfg->distinct_mode;
    if (s->has_distinct) {
        cjsonl_ht_init(&s->distinct_ht, false);
    }
    if (!cfg->has_tail) {
        if (!slice_out_init(&s->writer, out_fd)) {
            if (s->has_distinct) cjsonl_ht_destroy(&s->distinct_ht);
            return false;
        }
    } else {
        if (!tail_ring_init(&s->ring, cfg->tail_n)) {
            if (s->has_distinct) cjsonl_ht_destroy(&s->distinct_ht);
            return false;
        }
    }
    return true;
}

static void slice_sink_destroy(slice_sink_t *s) {
    slice_out_destroy(&s->writer);
    ag_buf_destroy(&s->line_tmp);
    tail_ring_destroy(&s->ring);
    if (s->has_distinct) {
        cjsonl_ht_destroy(&s->distinct_ht);
        s->has_distinct = false;
    }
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

    if (!slice_out_write_bytes(&s->writer, data, len)) {
        s->io_err = true;
        s->epipe = s->writer.epipe;
        s->stopped = true;
        return false;
    }
    return true;
}

static bool slice_sink_emit_chunk_buf(slice_sink_t *s, const char *data, size_t len) {
    if (len == 0 || s->stopped) return true;
    if (!s->has_head && !s->has_tail) {
        if (!slice_out_write_bytes(&s->writer, data, len)) {
            s->io_err = true;
            s->epipe = s->writer.epipe;
            s->stopped = true;
            return false;
        }
        return true;
    }

    // Split formatted lines and feed head/tail state
    const char *p = data;
    const char *end = data + len;
    while (p < end && !s->stopped) {
        const char *nl = cjsonl_find_byte(p, (size_t)(end - p), '\n');
        size_t llen = (nl != nullptr) ? (size_t)(nl - p + 1) : (size_t)(end - p);
        if (!slice_sink_emit_formatted_line(s, p, llen)) return false;
        p += llen;
    }
    return true;
}

static bool slice_sink_finish(slice_sink_t *s) {
    if (s->io_err) return false;
    if (s->has_tail) {
        if (!tail_ring_flush(&s->ring, s->out_fd)) {
            s->io_err = true;
            if (errno == EPIPE) s->epipe = true;
            return false;
        }
        return true;
    }
    if (!slice_out_flush(&s->writer)) {
        s->io_err = true;
        s->epipe = s->writer.epipe;
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Single-Threaded 256 KiB Streaming Engine
// ---------------------------------------------------------------------------

static bool stream_io_agg(int fd, cjsonl_reader_t *reader, const cjsonl_cfg_t *cfg,
                          agg_state_t *agg, char *err_buf, size_t err_cap) {
    size_t cap = CJSONL_STREAM_BUF_SIZE;
    char *buf = (char *)malloc(cap);
    if (buf == nullptr) {
        if (err_buf != nullptr && err_cap > 0) snprintf(err_buf, err_cap, "out of memory");
        return false;
    }

    size_t carry = 0;
    bool ok = true;

    const bool fast_count_num =
        (cfg->mode == CJSONL_MODE_COUNT && !agg->has_ht && cjsonl_can_fast_flat_count_num(cfg));
    const bool fast_stats = cjsonl_can_fast_flat_stats(cfg);
    const bool fast_groupby_stats = cjsonl_can_fast_flat_groupby_stats(cfg);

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
        ssize_t n;
        if (reader != nullptr) {
            n = cjsonl_reader_read(reader, buf + carry, cap - carry, err_buf, err_cap);
            if (n < 0) {
                ok = false;
                break;
            }
        } else {
            n = read(fd, buf + carry, cap - carry);
            if (n < 0) {
                if (errno == EINTR) continue;
                if (err_buf != nullptr && err_cap > 0) {
                    snprintf(err_buf, err_cap, "%s", strerror(errno));
                }
                ok = false;
                break;
            }
        }
        if (n == 0) break;

        size_t total = carry + (size_t)n;
        const char *p = buf;
        const char *end = buf + total;

        if (fast_count_num || fast_stats || fast_groupby_stats) {
            // Find last newline in buffer so we feed complete lines in one pass
            const char *last_nl = end;
            while (last_nl > p && last_nl[-1] != '\n') last_nl--;
            size_t full_len = (size_t)(last_nl - p);
            if (full_len > 0u) {
                if (fast_count_num) {
                    agg->count += cjsonl_scan_buf_count_flat_num(cfg, p, full_len);
                } else if (fast_stats) {
                    if (!cjsonl_scan_buf_stats_flat_ex(cfg, p, full_len, &agg->samples,
                                                       &agg->count, &agg->nulls, &agg->missing,
                                                       &agg->sum, &agg->min_v, &agg->max_v)) {
                        ok = false;
                        break;
                    }
                } else {
                    if (!cjsonl_scan_buf_groupby_stats_flat(cfg, p, full_len, &agg->ht,
                                                            &agg->count)) {
                        ok = false;
                        break;
                    }
                }
                p = last_nl;
            }
        } else {
            while (p < end) {
                const char *nl = cjsonl_find_byte(p, (size_t)(end - p), '\n');
                if (nl == nullptr) break;
                if (!process_line_agg(cfg, agg, p, (size_t)(nl - p))) {
                    ok = false;
                    break;
                }
                p = nl + 1;
            }
            if (!ok) break;
        }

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

static bool stream_fd_agg(int fd, const cjsonl_cfg_t *cfg, agg_state_t *agg) {
    char dummy[128];
    dummy[0] = '\0';
    return stream_io_agg(fd, nullptr, cfg, agg, dummy, sizeof(dummy));
}

static bool stream_io_slice(int fd, cjsonl_reader_t *reader, const cjsonl_cfg_t *cfg,
                            const proj_cache_t *pc, slice_sink_t *sink, char *err_buf,
                            size_t err_cap) {
    if (sink->stopped) return true;
    size_t cap = CJSONL_STREAM_BUF_SIZE;
    char *buf = (char *)malloc(cap);
    if (buf == nullptr) {
        if (err_buf != nullptr && err_cap > 0) snprintf(err_buf, err_cap, "out of memory");
        return false;
    }

    cjsonl_ht_t *dht = sink->has_distinct ? &sink->distinct_ht : nullptr;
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
        ssize_t n;
        if (reader != nullptr) {
            n = cjsonl_reader_read(reader, buf + carry, cap - carry, err_buf, err_cap);
            if (n < 0) {
                ok = false;
                break;
            }
        } else {
            n = read(fd, buf + carry, cap - carry);
            if (n < 0) {
                if (errno == EINTR) continue;
                if (err_buf != nullptr && err_cap > 0) {
                    snprintf(err_buf, err_cap, "%s", strerror(errno));
                }
                ok = false;
                break;
            }
        }
        if (n == 0) break;

        size_t total = carry + (size_t)n;
        const char *p = buf;
        const char *end = buf + total;
        while (p < end && !sink->stopped) {
            const char *nl = cjsonl_find_byte(p, (size_t)(end - p), '\n');
            if (nl == nullptr) break;
            sink->line_tmp.len = 0;
            uint64_t m = 0;
            if (!process_line_slice_to_buf(cfg, pc, dht, p, (size_t)(nl - p), &sink->line_tmp,
                                           &m)) {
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
        if (process_line_slice_to_buf(cfg, pc, dht, buf, carry, &sink->line_tmp, &m)) {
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

static bool stream_fd_slice(int fd, const cjsonl_cfg_t *cfg, const proj_cache_t *pc,
                            slice_sink_t *sink) {
    char dummy[128];
    dummy[0] = '\0';
    return stream_io_slice(fd, nullptr, cfg, pc, sink, dummy, sizeof(dummy));
}

// ---------------------------------------------------------------------------
// Parallel Dynamic Work-Stealing pread() Aggregation Engine (--count, --stats, --group-by)
// ---------------------------------------------------------------------------

constexpr size_t CJSONL_AGG_SLICE_SIZE = 256u * 1024u;
constexpr size_t CJSONL_SLICE_LOOKAHEAD = 4096u;

static bool pread_exact(int fd, char *dst, size_t want, off_t off, size_t *got_out, int *err_out) {
    size_t got = 0;
    while (got < want) {
        ssize_t n = pread(fd, dst + got, want - got, off + (off_t)got);
        if (n < 0) {
            if (errno == EINTR) continue;
            *err_out = errno;
            return false;
        }
        if (n == 0) break;
        got += (size_t)n;
    }
    *got_out = got;
    return true;
}

static bool buf_ensure_cap(char **buf_io, size_t *cap_io, size_t need, size_t min_cap) {
    if (AG_LIKELY(need <= *cap_io)) return true;
    size_t ncap = (*cap_io == 0u) ? min_cap : *cap_io;
    while (ncap < need) {
        size_t doubled = 0;
        if (ckd_mul(&doubled, ncap, 2u)) {
            ncap = need;
            break;
        }
        ncap = doubled;
    }
    char *nb = (char *)realloc(*buf_io, ncap);
    if (AG_UNLIKELY(nb == nullptr)) return false;
    *buf_io = nb;
    *cap_io = ncap;
    return true;
}

// Reads newline-aligned slice `idx` of `slice_size` bytes into *buf_io (growing if needed).
// Sets *start_off_out and *end_off_out to the exact byte range of lines starting in [r_start, r_end).
// Returns false on OOM (*oom_out=true) or I/O error (*io_err_out=true, *err_no_out=errno).
static bool pread_aligned_slice(int fd, off_t fsize, size_t idx, size_t slice_size, char **buf_io,
                                size_t *cap_io, size_t *start_off_out, size_t *end_off_out,
                                bool *oom_out, bool *io_err_out, int *err_no_out) {
    *start_off_out = 0;
    *end_off_out = 0;

    off_t r_start = (off_t)(idx * slice_size);
    off_t r_end =
        ((fsize - r_start) > (off_t)slice_size) ? (r_start + (off_t)slice_size) : fsize;
    if (r_start >= r_end) return true;

    off_t read_off = (idx > 0u) ? (r_start - 1) : 0;
    size_t lead = (idx > 0u) ? 1u : 0u;
    size_t core_len = (size_t)(r_end - r_start);
    off_t max_avail = fsize - read_off;
    size_t init_want = lead + core_len;
    if (r_end < fsize) {
        size_t extra = CJSONL_SLICE_LOOKAHEAD;
        if ((off_t)(init_want + extra) > max_avail) {
            extra = (size_t)(max_avail - (off_t)init_want);
        }
        init_want += extra;
    }

    if (!buf_ensure_cap(buf_io, cap_io, init_want, slice_size + CJSONL_SLICE_LOOKAHEAD + 64u)) {
        *oom_out = true;
        return false;
    }

    char *buf = *buf_io;
    size_t got = 0;
    if (!pread_exact(fd, buf, init_want, read_off, &got, err_no_out)) {
        *io_err_out = true;
        return false;
    }
    if (got <= lead) return true;

    size_t core_end_off = lead + core_len;
    if (core_end_off > got) core_end_off = got;
    size_t start_off = lead;
    if (idx > 0u && buf[0] != '\n') {
        const char *nl = cjsonl_find_byte(buf + lead, core_end_off - lead, '\n');
        if (nl == nullptr) {
            return true;  // Entire slice falls inside a giant line owned by an earlier slice
        }
        start_off = (size_t)(nl - buf) + 1u;
        if (start_off >= core_end_off) {
            return true;  // First newline was the very last byte of [r_start, r_end)
        }
    }

    size_t end_off = core_end_off;
    if (r_end < fsize && buf[core_end_off - 1u] != '\n') {
        const char *nl = (got > core_end_off)
                             ? cjsonl_find_byte(buf + core_end_off, got - core_end_off, '\n')
                             : nullptr;
        if (nl != nullptr) {
            end_off = (size_t)(nl - buf) + 1u;
        } else {
            size_t scan_from = got;
            off_t file_pos = read_off + (off_t)got;
            while (file_pos < fsize) {
                size_t chunk = 65536u;
                if ((off_t)chunk > fsize - file_pos) chunk = (size_t)(fsize - file_pos);
                if (!buf_ensure_cap(buf_io, cap_io, got + chunk,
                                    slice_size + CJSONL_SLICE_LOOKAHEAD + 64u)) {
                    *oom_out = true;
                    return false;
                }
                buf = *buf_io;
                size_t got2 = 0;
                if (!pread_exact(fd, buf + got, chunk, file_pos, &got2, err_no_out)) {
                    *io_err_out = true;
                    return false;
                }
                if (got2 == 0u) break;
                got += got2;
                file_pos += (off_t)got2;
                nl = cjsonl_find_byte(buf + scan_from, got - scan_from, '\n');
                if (nl != nullptr) {
                    end_off = (size_t)(nl - buf) + 1u;
                    break;
                }
                scan_from = got;
            }
            if (nl == nullptr) {
                end_off = got;
            }
        }
    }

    *start_off_out = start_off;
    *end_off_out = end_off;
    return true;
}

typedef struct agg_pool agg_pool_t;

typedef struct {
    alignas(AG_CACHE_LINE) agg_pool_t *pool;
    agg_state_t agg;
    bool ok;
} agg_worker_t;

struct agg_pool {
    alignas(AG_CACHE_LINE) _Atomic size_t next_slice;
    alignas(AG_CACHE_LINE) int fd;
    off_t fsize;
    size_t total_slices;
    const cjsonl_cfg_t *cfg;
};

static void run_agg_worker(agg_worker_t *w) {
    agg_pool_t *pool = w->pool;
    const cjsonl_cfg_t *cfg = pool->cfg;
    w->ok = true;

    const bool fast_count_num =
        (cfg->mode == CJSONL_MODE_COUNT && !w->agg.has_ht && cjsonl_can_fast_flat_count_num(cfg));
    const bool fast_stats = cjsonl_can_fast_flat_stats(cfg);
    const bool fast_groupby_stats = cjsonl_can_fast_flat_groupby_stats(cfg);

    char *buf = nullptr;
    size_t cap = 0;

    for (;;) {
        size_t idx = atomic_fetch_add_explicit(&pool->next_slice, 1u, memory_order_relaxed);
        if (idx >= pool->total_slices) break;

        size_t start_off = 0, end_off = 0;
        bool oom = false, io_err = false;
        int err_no = 0;
        if (!pread_aligned_slice(pool->fd, pool->fsize, idx, CJSONL_AGG_SLICE_SIZE, &buf, &cap,
                                 &start_off, &end_off, &oom, &io_err, &err_no)) {
            w->ok = false;
            break;
        }
        if (start_off >= end_off) continue;

        const char *p = buf + start_off;
        size_t slen = end_off - start_off;
        if (w->agg.schema != nullptr) {
            cjsonl_schema_set_slice(w->agg.schema, (uint64_t)idx);
        }
        if (fast_count_num) {
            w->agg.count += cjsonl_scan_buf_count_flat_num(cfg, p, slen);
        } else if (fast_stats) {
            if (!cjsonl_scan_buf_stats_flat_ex(cfg, p, slen, &w->agg.samples, &w->agg.count,
                                               &w->agg.nulls, &w->agg.missing, &w->agg.sum,
                                               &w->agg.min_v, &w->agg.max_v)) {
                w->ok = false;
                break;
            }
        } else if (fast_groupby_stats) {
            if (!cjsonl_scan_buf_groupby_stats_flat(cfg, p, slen, &w->agg.ht, &w->agg.count)) {
                w->ok = false;
                break;
            }
        } else {
            const char *end = buf + end_off;
            while (p < end) {
                const char *nl = cjsonl_find_byte(p, (size_t)(end - p), '\n');
                size_t llen = (nl != nullptr) ? (size_t)(nl - p) : (size_t)(end - p);
                if (!process_line_agg(cfg, &w->agg, p, llen)) {
                    w->ok = false;
                    break;
                }
                p = (nl != nullptr) ? (nl + 1) : end;
            }
            if (!w->ok) break;
        }

        if (cap > 2u * 1024u * 1024u) {
            free(buf);
            buf = nullptr;
            cap = 0;
        }
    }

    free(buf);
}

static void *agg_worker_thread(void *arg) {
#if defined(__APPLE__)
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif
    run_agg_worker((agg_worker_t *)arg);
    return nullptr;
}

static bool parallel_fd_agg(int fd, off_t fsize, const cjsonl_cfg_t *cfg, agg_state_t *global_agg,
                            size_t nt) {
    size_t total_slices =
        ((size_t)fsize + CJSONL_AGG_SLICE_SIZE - 1u) / CJSONL_AGG_SLICE_SIZE;
    if (total_slices < 2u) return stream_fd_agg(fd, cfg, global_agg);
    if (nt > total_slices) nt = total_slices;
    if (nt > CJSONL_MAX_THREADS) nt = CJSONL_MAX_THREADS;

    void *pool_raw = nullptr;
    if (posix_memalign(&pool_raw, AG_CACHE_LINE, sizeof(agg_pool_t)) != 0 ||
        pool_raw == nullptr) {
        return stream_fd_agg(fd, cfg, global_agg);
    }
    agg_pool_t *pool = (agg_pool_t *)pool_raw;
    memset(pool, 0, sizeof(*pool));
    atomic_init(&pool->next_slice, 0u);
    pool->fd = fd;
    pool->fsize = fsize;
    pool->total_slices = total_slices;
    pool->cfg = cfg;

    size_t wbytes =
        ((nt * sizeof(agg_worker_t) + AG_CACHE_LINE - 1u) / AG_CACHE_LINE) * AG_CACHE_LINE;
    void *workers_raw = nullptr;
    if (posix_memalign(&workers_raw, AG_CACHE_LINE, wbytes) != 0 || workers_raw == nullptr) {
        free(pool);
        return stream_fd_agg(fd, cfg, global_agg);
    }
    agg_worker_t *workers = (agg_worker_t *)workers_raw;

    for (size_t t = 0; t < nt; ++t) {
        workers[t].pool = pool;
        workers[t].ok = true;
        agg_init(&workers[t].agg, cfg);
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
        }
    }
    if (has_attr) {
        pthread_attr_destroy(&attr);
    }

    // Worker 0 executes on main thread
    run_agg_worker(&workers[0]);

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
        // Zero-copy takeover of the largest worker's samples buffer if global_agg is empty
        if (global_agg->samples.len == 0u) {
            size_t best_t = 0;
            for (size_t t = 1u; t < nt; ++t) {
                if (workers[t].agg.samples.len > workers[best_t].agg.samples.len) {
                    best_t = t;
                }
            }
            if (workers[best_t].agg.samples.len > 0u) {
                cjsonl_dvec_destroy(&global_agg->samples);
                global_agg->samples = workers[best_t].agg.samples;
                workers[best_t].agg.samples = (cjsonl_dvec_t){nullptr, 0, 0};
                global_agg->sum += workers[best_t].agg.sum;
                if (workers[best_t].agg.min_v < global_agg->min_v) {
                    global_agg->min_v = workers[best_t].agg.min_v;
                }
                if (workers[best_t].agg.max_v > global_agg->max_v) {
                    global_agg->max_v = workers[best_t].agg.max_v;
                }
                total_new_samples -= global_agg->samples.len;
            }
        }
        if (total_new_samples > 0u) {
            ok = cjsonl_dvec_reserve_exact(&global_agg->samples, total_new_samples);
        }
    }
    if (ok && global_agg->has_ht && total_ht_keys > 0 && global_agg->ht.len > 0) {
        ok = cjsonl_ht_reserve(&global_agg->ht, global_agg->ht.len + total_ht_keys);
    }

    for (size_t t = 0; ok && t < nt; ++t) {
        agg_state_t *wa = &workers[t].agg;
        global_agg->count += wa->count;
        global_agg->nulls += wa->nulls;
        global_agg->missing += wa->missing;
        if (cfg->mode == CJSONL_MODE_SCHEMA) {
            ok = cjsonl_schema_merge(global_agg->schema, wa->schema);
            cjsonl_schema_destroy(wa->schema);
            wa->schema = nullptr;
        } else if (global_agg->has_ht) {
            bool was_empty = (global_agg->ht.len == 0);
            ok = cjsonl_ht_merge(&global_agg->ht, &wa->ht);
            if (ok && was_empty && nt > 1u && total_ht_keys > global_agg->ht.len) {
                size_t est = total_ht_keys;
                if (global_agg->ht.len <= 1024u && est > global_agg->ht.len * 4u) {
                    est = global_agg->ht.len * 4u;
                }
                ok = cjsonl_ht_reserve(&global_agg->ht, est);
            }
            cjsonl_ht_destroy(&wa->ht);
            wa->has_ht = false;
        } else if (cfg->mode == CJSONL_MODE_STATS && wa->samples.len > 0) {
            ok = cjsonl_dvec_append(&global_agg->samples, &wa->samples);
            cjsonl_dvec_destroy(&wa->samples);
            global_agg->sum += wa->sum;
            if (wa->min_v < global_agg->min_v) global_agg->min_v = wa->min_v;
            if (wa->max_v > global_agg->max_v) global_agg->max_v = wa->max_v;
        }
    }

    for (size_t t = 0; t < nt; ++t) {
        agg_destroy(&workers[t].agg);
    }
    free(workers);
    free(pool);
    return ok;
}

// ---------------------------------------------------------------------------
// Parallel Overlapping 8-Slot Lock-Free 256 KiB pread() Ring (Slice / Project)
// ---------------------------------------------------------------------------

constexpr size_t CJSONL_RING_SLOTS = 8u;
constexpr size_t CJSONL_RING_MASK = CJSONL_RING_SLOTS - 1u;
constexpr size_t CJSONL_RING_SLICE_SIZE = 256u * 1024u;
constexpr size_t CJSONL_RING_SHRINK_LIMIT = 1024u * 1024u;
constexpr uint32_t CJSONL_RING_SPIN_ITERS = 4096u;

typedef struct {
    const char *ptr;
    size_t len;
} cjsonl_zc_span_t;

typedef struct {
    alignas(AG_CACHE_LINE) _Atomic size_t ready_idx;
    alignas(AG_CACHE_LINE) _Atomic size_t free_idx;
    alignas(AG_CACHE_LINE) _Atomic uint32_t space_waiters;
    pthread_cond_t cv_space;

    alignas(AG_CACHE_LINE) char *in_buf;
    size_t in_cap;
    ag_buf_t out;
    cjsonl_zc_span_t *spans;
    size_t span_len;
    size_t span_cap;
    size_t span_bytes;
    bool use_spans;
    bool oom;
    bool io_err;
    int err_no;
} cjsonl_ring_slot_t;

typedef struct {
    alignas(AG_CACHE_LINE) _Atomic size_t next_idx;
    alignas(AG_CACHE_LINE) _Atomic bool abort_flag;
    alignas(AG_CACHE_LINE) _Atomic bool ready_waiter;
    alignas(AG_CACHE_LINE) pthread_mutex_t wait_mu;
    pthread_cond_t cv_ready;

    int fd;
    off_t fsize;
    size_t total_slices;
    const cjsonl_cfg_t *cfg;
    const proj_cache_t *pc;
    cjsonl_ring_slot_t slots[CJSONL_RING_SLOTS];
} cjsonl_ring_ctx_t;

static bool slot_materialize_spans(cjsonl_ring_slot_t *slot) {
    if (slot->span_bytes > 0u && !ag_buf_reserve(&slot->out, slot->span_bytes)) {
        return false;
    }
    char *dst = slot->out.data + slot->out.len;
    for (size_t i = 0; i < slot->span_len; ++i) {
        size_t slen = slot->spans[i].len;
        memcpy(dst, slot->spans[i].ptr, slen);
        dst += slen;
    }
    slot->out.len += slot->span_bytes;
    slot->span_len = 0;
    slot->span_bytes = 0;
    slot->use_spans = false;
    return true;
}

static bool slot_record_zc_span(cjsonl_ring_slot_t *slot, const char *ptr, size_t len) {
    if (len == 0u) return true;
    if (slot->span_len > 0u) {
        cjsonl_zc_span_t *prev = &slot->spans[slot->span_len - 1u];
        if (prev->ptr + prev->len == ptr) {
            prev->len += len;
            slot->span_bytes += len;
            return true;
        }
    }
    // If matches are highly scattered (many tiny spans, avg < 1 KiB), pack in parallel
    // inside this worker's slot->out so the single consumer writes 1 contiguous writev()!
    if (AG_UNLIKELY(slot->span_len >= 64u && slot->span_bytes < slot->span_len * 1024u)) {
        if (!slot_materialize_spans(slot)) return false;
        if (AG_UNLIKELY(slot->out.cap - slot->out.len < len)) {
            if (!ag_buf_reserve(&slot->out, len)) return false;
        }
        memcpy(slot->out.data + slot->out.len, ptr, len);
        slot->out.len += len;
        return true;
    }
    if (AG_UNLIKELY(slot->span_len == slot->span_cap)) {
        size_t ncap = (slot->span_cap == 0u) ? 128u : (slot->span_cap * 2u);
        size_t bytes = 0;
        if (ckd_mul(&bytes, ncap, sizeof(cjsonl_zc_span_t))) return false;
        cjsonl_zc_span_t *ns = (cjsonl_zc_span_t *)realloc(slot->spans, bytes);
        if (AG_UNLIKELY(ns == nullptr)) return false;
        slot->spans = ns;
        slot->span_cap = ncap;
    }
    slot->spans[slot->span_len++] = (cjsonl_zc_span_t){.ptr = ptr, .len = len};
    slot->span_bytes += len;
    return true;
}

static void process_ring_slice(const cjsonl_ring_ctx_t *ctx, cjsonl_ring_slot_t *slot, size_t idx) {
    slot->out.len = 0;
    slot->span_len = 0;
    slot->span_bytes = 0;
    slot->use_spans = (ctx->cfg->field_count == 0u);
    slot->oom = false;
    slot->io_err = false;
    slot->err_no = 0;

    size_t start_off = 0, end_off = 0;
    if (!pread_aligned_slice(ctx->fd, ctx->fsize, idx, CJSONL_RING_SLICE_SIZE, &slot->in_buf,
                             &slot->in_cap, &start_off, &end_off, &slot->oom, &slot->io_err,
                             &slot->err_no)) {
        return;
    }
    if (start_off >= end_off) return;

    const cjsonl_cfg_t *cfg = ctx->cfg;
    const proj_cache_t *pc = ctx->pc;
    const bool need_extract =
        (cfg->pred_count > 0u || cfg->has_since || cfg->has_until || cfg->field_count > 0u);
    const bool has_prefilter = cfg->has_prefilter;

    const char *p = slot->in_buf + start_off;
    const char *end = slot->in_buf + end_off;

    // Fast single-pass raw filter slice for 1-pred flat numeric filter (e.g. -w 'status>=500')
    if (cfg->field_count == 0u && cjsonl_can_fast_flat_count_num(cfg)) {
        while (p < end) {
            const char *nl = nullptr;
            bool match = cjsonl_filter_flat_num_line_in_buf(cfg, p, end, &nl);
            bool has_nl = (nl != nullptr);
            const char *next_p = has_nl ? (nl + 1) : end;
            if (match) {
                size_t raw_len = has_nl ? (size_t)(nl - p) : (size_t)(end - p);
                bool had_cr = (raw_len > 0u && p[raw_len - 1u] == '\r');
                if (slot->use_spans && AG_LIKELY(has_nl && !had_cr)) {
                    if (!slot_record_zc_span(slot, p, raw_len + 1u)) {
                        slot->oom = true;
                        return;
                    }
                } else {
                    size_t trim_len = raw_len;
                    while (trim_len > 0u && p[trim_len - 1u] == '\r') trim_len--;
                    if (slot->use_spans && !slot_materialize_spans(slot)) {
                        slot->oom = true;
                        return;
                    }
                    if (!format_projected_line_cached(cfg, pc, nullptr, p, trim_len, &slot->out)) {
                        slot->oom = true;
                        return;
                    }
                }
            }
            p = next_p;
        }
        return;
    }

    // Fast single-pass filter + project for 1-pred flat numeric filter (e.g. -w 'ms>=40' -f service,ms)
    if (cjsonl_can_fast_flat_filter_proj(cfg)) {
        while (p < end) {
            const char *nl = nullptr;
            cjsonl_row_t row;
            bool match = cjsonl_filter_flat_proj_line_in_buf(cfg, p, end, &row, &nl);
            const char *next_p = (nl != nullptr) ? (nl + 1) : end;
            if (match) {
                if (!format_projected_line_cached(cfg, pc, &row, p, 0u, &slot->out)) {
                    slot->oom = true;
                    return;
                }
            }
            p = next_p;
        }
        return;
    }

    while (p < end) {
        const char *nl = cjsonl_find_byte(p, (size_t)(end - p), '\n');
        bool has_nl = (nl != nullptr);
        size_t raw_len = has_nl ? (size_t)(nl - p) : (size_t)(end - p);
        const char *next_p = has_nl ? (nl + 1) : end;

        size_t trim_len = raw_len;
        bool had_cr = (trim_len > 0u && p[trim_len - 1u] == '\r');
        if (!trim_and_check_line(p, &trim_len)) {
            p = next_p;
            continue;
        }

        if (has_prefilter && !cjsonl_line_prefilter(cfg, p, trim_len)) {
            p = next_p;
            continue;
        }

        cjsonl_row_t row;
        if (need_extract && !cjsonl_extract_and_filter(cfg, p, trim_len, &row)) {
            p = next_p;
            continue;
        }

        if (slot->use_spans) {
            if (AG_LIKELY(has_nl && !had_cr)) {
                if (!slot_record_zc_span(slot, p, raw_len + 1u)) {
                    slot->oom = true;
                    return;
                }
            } else {
                if (!slot_materialize_spans(slot) ||
                    !format_projected_line_cached(cfg, pc, &row, p, trim_len, &slot->out)) {
                    slot->oom = true;
                    return;
                }
            }
        } else {
            if (!format_projected_line_cached(cfg, pc, &row, p, trim_len, &slot->out)) {
                slot->oom = true;
                return;
            }
        }
        p = next_p;
    }
}

static void *slice_ring_worker(void *arg) {
#if defined(__APPLE__)
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif
    cjsonl_ring_ctx_t *ctx = (cjsonl_ring_ctx_t *)arg;

    for (;;) {
        if (atomic_load_explicit(&ctx->abort_flag, memory_order_acquire)) {
            break;
        }
        size_t idx = atomic_fetch_add_explicit(&ctx->next_idx, 1u, memory_order_relaxed);
        if (idx >= ctx->total_slices) {
            break;
        }

        cjsonl_ring_slot_t *slot = &ctx->slots[idx & CJSONL_RING_MASK];
        bool slot_free = false;
        for (uint32_t s = 0u; s < CJSONL_RING_SPIN_ITERS; ++s) {
            if (atomic_load_explicit(&slot->free_idx, memory_order_acquire) >= idx) {
                slot_free = true;
                break;
            }
            if (atomic_load_explicit(&ctx->abort_flag, memory_order_acquire)) {
                return nullptr;
            }
            cjsonl_cpu_pause();
        }
        if (!slot_free) {
            (void)pthread_mutex_lock(&ctx->wait_mu);
            atomic_fetch_add_explicit(&slot->space_waiters, 1u, memory_order_seq_cst);
            while (atomic_load_explicit(&slot->free_idx, memory_order_seq_cst) < idx &&
                   !atomic_load_explicit(&ctx->abort_flag, memory_order_seq_cst)) {
                (void)pthread_cond_wait(&slot->cv_space, &ctx->wait_mu);
            }
            atomic_fetch_sub_explicit(&slot->space_waiters, 1u, memory_order_release);
            (void)pthread_mutex_unlock(&ctx->wait_mu);
        }
        if (atomic_load_explicit(&ctx->abort_flag, memory_order_acquire)) {
            break;
        }

        process_ring_slice(ctx, slot, idx);

        atomic_store_explicit(&slot->ready_idx, idx + 1u, memory_order_seq_cst);
        if (AG_UNLIKELY(atomic_load_explicit(&ctx->ready_waiter, memory_order_seq_cst))) {
            (void)pthread_mutex_lock(&ctx->wait_mu);
            (void)pthread_cond_signal(&ctx->cv_ready);
            (void)pthread_mutex_unlock(&ctx->wait_mu);
        }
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

    size_t total_slices =
        ((size_t)fsize + CJSONL_RING_SLICE_SIZE - 1u) / CJSONL_RING_SLICE_SIZE;
    if (nt < 2u || total_slices < 2u) {
        return stream_fd_slice(fd, cfg, pc, sink);
    }

    size_t want_workers = (cfg->threads == 0u) ? cjsonl_perf_cores() : nt;
    if (cfg->threads == 0u && want_workers > 6u) want_workers = 6u;
    if (want_workers > CJSONL_RING_SLOTS) want_workers = CJSONL_RING_SLOTS;
    if (want_workers > total_slices) want_workers = total_slices;
    if (want_workers < 2u) want_workers = 2u;

    void *ctx_raw = nullptr;
    if (posix_memalign(&ctx_raw, AG_CACHE_LINE, sizeof(cjsonl_ring_ctx_t)) != 0 ||
        ctx_raw == nullptr) {
        return stream_fd_slice(fd, cfg, pc, sink);
    }
    cjsonl_ring_ctx_t *ctx = (cjsonl_ring_ctx_t *)ctx_raw;
    memset(ctx, 0, sizeof(*ctx));

    atomic_init(&ctx->next_idx, 0u);
    atomic_init(&ctx->abort_flag, false);
    atomic_init(&ctx->ready_waiter, false);
    (void)pthread_mutex_init(&ctx->wait_mu, nullptr);
    (void)pthread_cond_init(&ctx->cv_ready, nullptr);
    ctx->fd = fd;
    ctx->fsize = fsize;
    ctx->total_slices = total_slices;
    ctx->cfg = cfg;
    ctx->pc = pc;

    for (size_t s = 0; s < CJSONL_RING_SLOTS; ++s) {
        cjsonl_ring_slot_t *slot = &ctx->slots[s];
        atomic_init(&slot->ready_idx, 0u);
        atomic_init(&slot->free_idx, s);
        atomic_init(&slot->space_waiters, 0u);
        (void)pthread_cond_init(&slot->cv_space, nullptr);
        ag_buf_init(&slot->out);
    }

    pthread_attr_t attr;
    bool has_attr = (pthread_attr_init(&attr) == 0);
#if defined(__APPLE__)
    if (has_attr) {
        (void)pthread_attr_set_qos_class_np(&attr, QOS_CLASS_USER_INITIATED, 0);
    }
#endif

    pthread_t tids[CJSONL_RING_SLOTS];
    size_t spawned = 0;
    for (size_t k = 0; k < want_workers; ++k) {
        if (pthread_create(&tids[k], has_attr ? &attr : nullptr, slice_ring_worker, ctx) == 0) {
            spawned++;
        } else {
            break;
        }
    }
    if (has_attr) {
        pthread_attr_destroy(&attr);
    }

    if (spawned == 0u) {
        for (size_t s = 0; s < CJSONL_RING_SLOTS; ++s) {
            (void)pthread_cond_destroy(&ctx->slots[s].cv_space);
        }
        (void)pthread_cond_destroy(&ctx->cv_ready);
        (void)pthread_mutex_destroy(&ctx->wait_mu);
        free(ctx);
        return stream_fd_slice(fd, cfg, pc, sink);
    }

    bool ok = true;
    for (size_t idx = 0; idx < total_slices && !sink->stopped && ok; ++idx) {
        cjsonl_ring_slot_t *slot = &ctx->slots[idx & CJSONL_RING_MASK];

        bool slot_ready = false;
        for (uint32_t s = 0u; s < CJSONL_RING_SPIN_ITERS; ++s) {
            if (atomic_load_explicit(&slot->ready_idx, memory_order_acquire) >= idx + 1u) {
                slot_ready = true;
                break;
            }
            cjsonl_cpu_pause();
        }
        if (!slot_ready) {
            (void)pthread_mutex_lock(&ctx->wait_mu);
            atomic_store_explicit(&ctx->ready_waiter, true, memory_order_seq_cst);
            while (atomic_load_explicit(&slot->ready_idx, memory_order_seq_cst) < idx + 1u) {
                (void)pthread_cond_wait(&ctx->cv_ready, &ctx->wait_mu);
            }
            atomic_store_explicit(&ctx->ready_waiter, false, memory_order_release);
            (void)pthread_mutex_unlock(&ctx->wait_mu);
        }

        if (slot->oom) {
            errno = ENOMEM;
            ok = false;
            break;
        }
        if (slot->io_err) {
            errno = slot->err_no;
            ok = false;
            break;
        }

        if (slot->use_spans) {
            for (size_t i = 0; i < slot->span_len && !sink->stopped; ++i) {
                if (!slice_sink_emit_chunk_buf(sink, slot->spans[i].ptr, slot->spans[i].len)) {
                    ok = false;
                    break;
                }
            }
        } else if (slot->out.len > 0u) {
            if (!slice_sink_emit_chunk_buf(sink, slot->out.data, slot->out.len)) {
                ok = false;
            }
        }

        if (!ok || sink->stopped) {
            break;
        }

        // Release oversized transient buffers after giant >1 MiB lines
        if (slot->in_cap > CJSONL_RING_SHRINK_LIMIT) {
            free(slot->in_buf);
            slot->in_buf = nullptr;
            slot->in_cap = 0;
        }
        if (slot->out.cap > CJSONL_RING_SHRINK_LIMIT) {
            ag_buf_destroy(&slot->out);
        }

        // Release ring slot for slice (idx + CJSONL_RING_SLOTS)
        atomic_store_explicit(&slot->free_idx, idx + CJSONL_RING_SLOTS, memory_order_seq_cst);
        if (AG_UNLIKELY(atomic_load_explicit(&slot->space_waiters, memory_order_seq_cst) > 0u)) {
            (void)pthread_mutex_lock(&ctx->wait_mu);
            (void)pthread_cond_broadcast(&slot->cv_space);
            (void)pthread_mutex_unlock(&ctx->wait_mu);
        }
    }

    if (!ok || sink->stopped) {
        atomic_store_explicit(&ctx->abort_flag, true, memory_order_seq_cst);
        (void)pthread_mutex_lock(&ctx->wait_mu);
        for (size_t s = 0; s < CJSONL_RING_SLOTS; ++s) {
            (void)pthread_cond_broadcast(&ctx->slots[s].cv_space);
        }
        (void)pthread_mutex_unlock(&ctx->wait_mu);
    }

    for (size_t k = 0; k < spawned; ++k) {
        (void)pthread_join(tids[k], nullptr);
    }

    for (size_t s = 0; s < CJSONL_RING_SLOTS; ++s) {
        free(ctx->slots[s].in_buf);
        ag_buf_destroy(&ctx->slots[s].out);
        free(ctx->slots[s].spans);
        (void)pthread_cond_destroy(&ctx->slots[s].cv_space);
    }
    (void)pthread_cond_destroy(&ctx->cv_ready);
    (void)pthread_mutex_destroy(&ctx->wait_mu);
    free(ctx);
    return ok;
}

// ---------------------------------------------------------------------------
// Reverse EOF Seek Fast Paths (--tail N and --last-ts on regular files)
// ---------------------------------------------------------------------------

static bool pread_full(int fd, char *buf, size_t len, off_t off) {
    size_t done = 0;
    while (done < len) {
        ssize_t n = pread(fd, buf + done, len - done, off + (off_t)done);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) break;
        done += (size_t)n;
    }
    return done == len;
}

static const char *find_last_nl(const char *buf, size_t len) {
    while (len > 0) {
        if (buf[len - 1u] == '\n') return buf + (len - 1u);
        len--;
    }
    return nullptr;
}

typedef bool (*rev_line_cb_t)(const char *line, size_t len, void *ctx, bool *stop_out);

// Scans a regular uncompressed file backwards from EOF in growing chunks (64 KiB -> 1 MiB).
// Calls `cb(line, len, ctx, &stop)` for each line in reverse order; stops immediately when `stop`
// becomes true. Handles arbitrarily long lines cleanly in O(bytes read) time.
static bool reverse_scan_fd_lines(int fd, off_t file_size, rev_line_cb_t cb, void *ctx) {
    if (file_size <= 0) return true;

    size_t chunk_sz = 65536u;
    constexpr size_t k_max_chunk = 1048576u;

    char *carry = nullptr;
    size_t carry_len = 0;
    size_t carry_cap = 0;

    char *win = nullptr;
    size_t win_cap = 0;

    off_t pos = file_size;
    bool ok = true;
    bool stop = false;

    while (pos > 0 && !stop) {
        size_t rlen = ((uint64_t)pos < (uint64_t)chunk_sz) ? (size_t)pos : chunk_sz;
        off_t roff = pos - (off_t)rlen;

        size_t need_win = 0;
        if (ckd_add(&need_win, rlen, carry_len)) {
            ok = false;
            break;
        }
        if (need_win > win_cap) {
            size_t ncap = win_cap == 0 ? 131072u : win_cap;
            while (ncap < need_win) {
                if (ncap > (SIZE_MAX >> 1)) {
                    ok = false;
                    break;
                }
                ncap <<= 1;
            }
            if (!ok) break;
            char *nw = (char *)realloc(win, ncap);
            if (nw == nullptr) {
                ok = false;
                break;
            }
            win = nw;
            win_cap = ncap;
        }

        if (!pread_full(fd, win, rlen, roff)) {
            ok = false;
            break;
        }
        if (carry_len > 0) {
            memcpy(win + rlen, carry, carry_len);
        }

        size_t total_len = rlen + carry_len;
        // Carry is guaranteed to contain no '\n', so search for '\n' only in [0, rlen).
        const char *nl = find_last_nl(win, rlen);
        if (nl == nullptr) {
            if (roff == 0) {
                // Entire window is the very first line of the file
                if (!cb(win, total_len, ctx, &stop)) {
                    ok = false;
                    break;
                }
                carry_len = 0;
            } else {
                // Prepend chunk onto carry without re-scanning carry
                if (total_len > carry_cap) {
                    size_t ncap = carry_cap == 0 ? 131072u : carry_cap;
                    while (ncap < total_len) {
                        if (ncap > (SIZE_MAX >> 1)) {
                            ok = false;
                            break;
                        }
                        ncap <<= 1;
                    }
                    if (!ok) break;
                    char *nc = (char *)realloc(carry, ncap);
                    if (nc == nullptr) {
                        ok = false;
                        break;
                    }
                    carry = nc;
                    carry_cap = ncap;
                }
                memcpy(carry, win, total_len);
                carry_len = total_len;
            }
        } else {
            size_t line_end = total_len;
            size_t search_end = rlen;
            while (nl != nullptr) {
                size_t nl_off = (size_t)(nl - win);
                size_t ls = nl_off + 1u;
                size_t llen = line_end - ls;
                if (llen > 0) {
                    if (!cb(win + ls, llen, ctx, &stop)) {
                        ok = false;
                        break;
                    }
                    if (stop) break;
                }
                line_end = nl_off;
                search_end = nl_off;
                nl = find_last_nl(win, search_end);
            }
            if (!ok || stop) break;

            if (roff == 0) {
                if (line_end > 0) {
                    if (!cb(win, line_end, ctx, &stop)) {
                        ok = false;
                        break;
                    }
                }
                carry_len = 0;
            } else {
                // Remainder [0, line_end) is the suffix of the line continuing before roff
                if (line_end > carry_cap) {
                    size_t ncap = carry_cap == 0 ? 65536u : carry_cap;
                    while (ncap < line_end) {
                        if (ncap > (SIZE_MAX >> 1)) {
                            ok = false;
                            break;
                        }
                        ncap <<= 1;
                    }
                    if (!ok) break;
                    char *nc = (char *)realloc(carry, ncap);
                    if (nc == nullptr) {
                        ok = false;
                        break;
                    }
                    carry = nc;
                    carry_cap = ncap;
                }
                if (line_end > 0) {
                    memcpy(carry, win, line_end);
                }
                carry_len = line_end;
            }
        }

        pos = roff;
        if (chunk_sz < k_max_chunk) {
            chunk_sz <<= 1;
            if (chunk_sz > k_max_chunk) chunk_sz = k_max_chunk;
        }
    }

    free(win);
    free(carry);
    return ok;
}

typedef struct {
    const cjsonl_cfg_t *cfg;
    const proj_cache_t *pc;
    ag_buf_t scratch;
    char **lines;
    size_t *lens;
    size_t count;
    size_t cap;
    uint64_t need;
} rev_tail_ctx_t;

static bool rev_tail_cb(const char *line, size_t len, void *vctx, bool *stop_out) {
    rev_tail_ctx_t *ctx = (rev_tail_ctx_t *)vctx;
    ctx->scratch.len = 0;
    uint64_t matched = 0;
    if (!process_line_slice_to_buf(ctx->cfg, ctx->pc, nullptr, line, len, &ctx->scratch,
                                   &matched)) {
        return false;
    }
    if (matched == 0 || ctx->scratch.len == 0) {
        return true;
    }
    if (ctx->count == ctx->cap) {
        size_t ncap = ctx->cap == 0 ? (ctx->need < 256u ? (size_t)ctx->need : 256u) : ctx->cap * 2u;
        if (ncap < 16u) ncap = 16u;
        char **nl = (char **)realloc(ctx->lines, ncap * sizeof(char *));
        if (nl == nullptr) return false;
        ctx->lines = nl;
        size_t *ns = (size_t *)realloc(ctx->lens, ncap * sizeof(size_t));
        if (ns == nullptr) return false;
        ctx->lens = ns;
        ctx->cap = ncap;
    }
    char *copy = (char *)malloc(ctx->scratch.len);
    if (copy == nullptr) return false;
    memcpy(copy, ctx->scratch.data, ctx->scratch.len);
    ctx->lines[ctx->count] = copy;
    ctx->lens[ctx->count] = ctx->scratch.len;
    ctx->count++;
    if (ctx->count >= ctx->need) {
        *stop_out = true;
    }
    return true;
}

static bool can_reverse_tail_all(const char *const *paths, size_t path_count, int *fds_out,
                                 off_t *sizes_out) {
    for (size_t i = 0; i < path_count; ++i) {
        fds_out[i] = -1;
        sizes_out[i] = 0;
    }
    for (size_t i = 0; i < path_count; ++i) {
        if (strcmp(paths[i], "-") == 0) goto no_fast;
        int fd = open(paths[i], O_RDONLY | O_CLOEXEC);
        if (fd < 0) goto no_fast;
        struct stat st;
        if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
            close(fd);
            goto no_fast;
        }
        cjsonl_comp_t comp = cjsonl_detect_magic_fd(fd);
        if (comp != CJSONL_COMP_NONE) {
            close(fd);
            goto no_fast;
        }
        fds_out[i] = fd;
        sizes_out[i] = st.st_size;
    }
    return true;

no_fast:
    for (size_t i = 0; i < path_count; ++i) {
        if (fds_out[i] >= 0) {
            close(fds_out[i]);
            fds_out[i] = -1;
        }
    }
    return false;
}

static int run_reverse_tail(const cjsonl_cfg_t *cfg, const proj_cache_t *pc,
                            const char *const *paths, size_t path_count, int out_fd,
                            bool *handled_out) {
    *handled_out = false;
    if (!cfg->has_tail || cfg->has_head || cfg->distinct_mode) {
        return 0;
    }
    if (cfg->tail_n == 0) {
        *handled_out = true;
        if (cfg->out_fmt == CJSONL_OUT_CSV && cfg->field_count > 0) {
            ag_buf_t hdr;
            ag_buf_init(&hdr);
            bool hok = cjsonl_format_csv_header(cfg, &hdr) &&
                       ag_write_all_fd(out_fd, hdr.data, hdr.len);
            ag_buf_destroy(&hdr);
            if (!hok && errno != EPIPE) return 1;
        }
        return 0;
    }

    int *fds = (int *)malloc(path_count * sizeof(int));
    off_t *sizes = (off_t *)malloc(path_count * sizeof(off_t));
    if (fds == nullptr || sizes == nullptr) {
        free(fds);
        free(sizes);
        return 0;
    }
    if (!can_reverse_tail_all(paths, path_count, fds, sizes)) {
        free(fds);
        free(sizes);
        return 0;
    }
    *handled_out = true;

    rev_tail_ctx_t ctx = {
        .cfg = cfg,
        .pc = pc,
        .lines = nullptr,
        .lens = nullptr,
        .count = 0,
        .cap = 0,
        .need = cfg->tail_n,
    };
    ag_buf_init(&ctx.scratch);

    int rc = 0;
    for (size_t idx = path_count; idx > 0 && ctx.count < cfg->tail_n; --idx) {
        size_t i = idx - 1u;
        if (!reverse_scan_fd_lines(fds[i], sizes[i], rev_tail_cb, &ctx)) {
            fprintf(stderr, "cjsonl: error reading %s: %s\n", paths[i], strerror(errno));
            rc = 1;
            break;
        }
    }

    for (size_t i = 0; i < path_count; ++i) {
        if (fds[i] >= 0) close(fds[i]);
    }
    free(fds);
    free(sizes);

    if (rc == 0) {
        ag_buf_t out;
        ag_buf_init(&out);
        bool ok = true;
        if (cfg->out_fmt == CJSONL_OUT_CSV && cfg->field_count > 0) {
            ok = cjsonl_format_csv_header(cfg, &out);
        }
        for (size_t idx = ctx.count; idx > 0 && ok; --idx) {
            ok = ag_buf_append(&out, ctx.lines[idx - 1u], ctx.lens[idx - 1u]);
        }
        if (ok && out.len > 0 && !ag_write_all_fd(out_fd, out.data, out.len)) {
            if (errno != EPIPE) rc = 1;
        } else if (!ok) {
            rc = 1;
        }
        ag_buf_destroy(&out);
    }

    for (size_t i = 0; i < ctx.count; ++i) {
        free(ctx.lines[i]);
    }
    free(ctx.lines);
    free(ctx.lens);
    ag_buf_destroy(&ctx.scratch);
    return rc;
}

typedef struct {
    const cjsonl_cfg_t *cfg;
    bool found;
    int64_t ts_ns;
    char raw_ts[128];
    size_t raw_len;
} last_ts_ctx_t;

static bool last_ts_check_line(const char *line, size_t len, last_ts_ctx_t *ctx) {
    if (!trim_and_check_line(line, &len)) return false;
    if (ctx->cfg->has_prefilter && !cjsonl_line_prefilter(ctx->cfg, line, len)) {
        return false;
    }
    cjsonl_row_t row;
    if (!cjsonl_extract_and_filter(ctx->cfg, line, len, &row)) {
        return false;
    }
    const char *raw = nullptr;
    size_t rlen = 0;
    int64_t ts_ns = 0;
    if (!cjsonl_extract_ts_raw_and_ns(ctx->cfg, &row, &raw, &rlen, &ts_ns)) {
        return false;
    }
    if (rlen >= sizeof(ctx->raw_ts)) rlen = sizeof(ctx->raw_ts) - 1u;
    memcpy(ctx->raw_ts, raw, rlen);
    ctx->raw_ts[rlen] = '\0';
    ctx->raw_len = rlen;
    ctx->ts_ns = ts_ns;
    ctx->found = true;
    return true;
}

static bool rev_last_ts_cb(const char *line, size_t len, void *vctx, bool *stop_out) {
    last_ts_ctx_t *ctx = (last_ts_ctx_t *)vctx;
    if (last_ts_check_line(line, len, ctx)) {
        *stop_out = true;
    }
    return true;
}

static bool stream_last_ts_reader(cjsonl_reader_t *reader, last_ts_ctx_t *ctx, char *err_buf,
                                  size_t err_cap) {
    size_t buf_cap = 131072u;
    char *buf = (char *)malloc(buf_cap);
    if (buf == nullptr) return false;
    size_t len = 0;
    bool ok = true;

    for (;;) {
        if (buf_cap - len < 32768u) {
            if (buf_cap > (SIZE_MAX >> 1)) {
                ok = false;
                break;
            }
            size_t ncap = buf_cap << 1;
            char *nb = (char *)realloc(buf, ncap);
            if (nb == nullptr) {
                ok = false;
                break;
            }
            buf = nb;
            buf_cap = ncap;
        }
        ssize_t n = cjsonl_reader_read(reader, buf + len, buf_cap - len, err_buf, err_cap);
        if (n < 0) {
            ok = false;
            break;
        }
        if (n == 0) {
            if (len > 0) (void)last_ts_check_line(buf, len, ctx);
            break;
        }
        len += (size_t)n;
        const char *p = buf;
        const char *end = buf + len;
        while (p < end) {
            const char *nl = cjsonl_find_byte(p, (size_t)(end - p), '\n');
            if (nl == nullptr) break;
            (void)last_ts_check_line(p, (size_t)(nl - p), ctx);
            p = nl + 1;
        }
        size_t rem = (size_t)(end - p);
        if (rem > 0 && p != buf) memmove(buf, p, rem);
        len = rem;
    }
    free(buf);
    return ok;
}

static int run_last_ts(const cjsonl_cfg_t *cfg, const char *const *paths, size_t path_count,
                       int out_fd) {
    ag_buf_t out;
    ag_buf_init(&out);
    int64_t now_s = (int64_t)time(nullptr);
    int rc = 0;
    bool any_found = false;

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

        last_ts_ctx_t lctx = {.cfg = cfg, .found = false, .ts_ns = 0, .raw_len = 0};
        lctx.raw_ts[0] = '\0';

        struct stat st;
        bool is_reg = (fstat(fd, &st) == 0 && S_ISREG(st.st_mode));
        char rerr[256];
        rerr[0] = '\0';
        bool ok = false;

        if (is_reg && cjsonl_detect_magic_fd(fd) == CJSONL_COMP_NONE) {
            ok = reverse_scan_fd_lines(fd, st.st_size, rev_last_ts_cb, &lctx);
        } else {
            cjsonl_reader_t *reader = cjsonl_reader_create(fd, rerr, sizeof(rerr));
            if (reader != nullptr) {
                ok = stream_last_ts_reader(reader, &lctx, rerr, sizeof(rerr));
                cjsonl_reader_destroy(reader);
            }
        }
        if (close_fd) close(fd);

        if (!ok) {
            fprintf(stderr, "cjsonl: error reading %s: %s\n", path,
                    rerr[0] != '\0' ? rerr : strerror(errno));
            rc = 1;
            continue;
        }

        if (lctx.found) any_found = true;

        if (cfg->json_output) {
            if (!ag_buf_append_ch(&out, '{')) {
                rc = 1;
                break;
            }
            if (path_count > 1u) {
                if (!ag_buf_append_str(&out, "\"file\":") ||
                    !ag_buf_append_json_str(&out, path, strlen(path)) ||
                    !ag_buf_append_ch(&out, ',')) {
                    rc = 1;
                    break;
                }
            }
            if (lctx.found) {
                int64_t epoch_ms = lctx.ts_ns / 1000000LL;
                int64_t epoch_s = lctx.ts_ns / 1000000000LL;
                int64_t age_s = (now_s >= epoch_s) ? (now_s - epoch_s) : 0;
                if (!ag_buf_append_str(&out, "\"ts\":") ||
                    !ag_buf_append_json_str(&out, lctx.raw_ts, lctx.raw_len) ||
                    !ag_buf_append_str(&out, ",\"epoch_ms\":") ||
                    !ag_buf_append_i64(&out, epoch_ms) ||
                    !ag_buf_append_str(&out, ",\"epoch_ns\":") ||
                    !ag_buf_append_i64(&out, lctx.ts_ns) ||
                    !ag_buf_append_str(&out, ",\"age_s\":") ||
                    !ag_buf_append_i64(&out, age_s) || !ag_buf_append_str(&out, "}\n")) {
                    rc = 1;
                    break;
                }
            } else {
                if (!ag_buf_append_str(&out, "\"ts\":null}\n")) {
                    rc = 1;
                    break;
                }
            }
        } else {
            if (path_count > 1u) {
                if (!ag_buf_append_str(&out, path) || !ag_buf_append_ch(&out, '\t') ||
                    !ag_buf_append_str(&out, lctx.found ? lctx.raw_ts : "-") ||
                    !ag_buf_append_ch(&out, '\n')) {
                    rc = 1;
                    break;
                }
            } else if (lctx.found) {
                if (!ag_buf_append(&out, lctx.raw_ts, lctx.raw_len) ||
                    !ag_buf_append_ch(&out, '\n')) {
                    rc = 1;
                    break;
                }
            }
        }
    }

    if (out.len > 0 && !ag_write_all_fd(out_fd, out.data, out.len)) {
        if (errno != EPIPE) rc = 1;
    }
    ag_buf_destroy(&out);
    if (rc == 0 && !any_found) return 1;
    return rc;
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

    if (cfg->mode == CJSONL_MODE_LAST_TS) {
        return run_last_ts(cfg, paths, path_count, out_fd);
    }

    if (cfg->mode == CJSONL_MODE_SLICE) {
        proj_cache_t pc;
        proj_cache_init(&pc, cfg);

        // Reverse EOF seek fast path for --tail N on uncompressed regular file(s)
        bool tail_handled = false;
        int tail_rc = run_reverse_tail(cfg, &pc, paths, path_count, out_fd, &tail_handled);
        if (tail_handled) {
            proj_cache_destroy(&pc);
            return tail_rc;
        }

        slice_sink_t sink;
        if (!slice_sink_init(&sink, cfg, out_fd)) {
            proj_cache_destroy(&pc);
            fprintf(stderr, "cjsonl: out of memory\n");
            return 1;
        }

        // Emit RFC-4180 CSV header row once before data rows
        bool csv_header_deferred = false;
        if (cfg->out_fmt == CJSONL_OUT_CSV && cfg->field_count > 0) {
            if (cfg->has_tail) {
                csv_header_deferred = true;
            } else {
                ag_buf_t hdr;
                ag_buf_init(&hdr);
                bool hok = cjsonl_format_csv_header(cfg, &hdr) &&
                           slice_out_write_bytes(&sink.writer, hdr.data, hdr.len);
                ag_buf_destroy(&hdr);
                if (!hok) {
                    int rc_hdr = sink.writer.epipe ? 0 : 1;
                    slice_sink_destroy(&sink);
                    proj_cache_destroy(&pc);
                    return rc_hdr;
                }
            }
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
            bool is_reg = (fstat(fd, &st) == 0 && S_ISREG(st.st_mode));
            char rerr[256];
            rerr[0] = '\0';
            bool ok = false;

            if (is_reg) {
                cjsonl_comp_t comp = cjsonl_detect_magic_fd(fd);
                if (comp == CJSONL_COMP_NONE) {
                    if (nt > 1u && !cfg->distinct_mode &&
                        st.st_size >= (off_t)CJSONL_PARALLEL_THRESHOLD) {
                        ok = parallel_fd_slice(fd, st.st_size, cfg, &pc, &sink, nt);
                    } else {
                        ok = stream_fd_slice(fd, cfg, &pc, &sink);
                    }
                } else {
                    cjsonl_reader_t *reader = cjsonl_reader_create(fd, rerr, sizeof(rerr));
                    if (reader != nullptr) {
                        ok = stream_io_slice(fd, reader, cfg, &pc, &sink, rerr, sizeof(rerr));
                        cjsonl_reader_destroy(reader);
                    }
                }
            } else {
                cjsonl_reader_t *reader = cjsonl_reader_create(fd, rerr, sizeof(rerr));
                if (reader != nullptr) {
                    ok = stream_io_slice(fd, reader, cfg, &pc, &sink, rerr, sizeof(rerr));
                    cjsonl_reader_destroy(reader);
                }
            }

            if (close_fd) close(fd);
            if (!ok) {
                if (sink.io_err && sink.epipe) {
                    break;
                }
                if (!sink.io_err) {
                    fprintf(stderr, "cjsonl: error reading %s: %s\n", path,
                            rerr[0] != '\0' ? rerr : strerror(errno));
                }
                rc = 1;
                break;
            }
        }

        if (rc == 0 && csv_header_deferred) {
            ag_buf_t hdr;
            ag_buf_init(&hdr);
            if (!cjsonl_format_csv_header(cfg, &hdr) ||
                !ag_write_all_fd(out_fd, hdr.data, hdr.len)) {
                if (errno != EPIPE) rc = 1;
            }
            ag_buf_destroy(&hdr);
        }

        if (!slice_sink_finish(&sink)) {
            if (!sink.epipe) rc = 1;
        }
        slice_sink_destroy(&sink);
        proj_cache_destroy(&pc);
        return rc;
    }

    // Aggregation mode: CJSONL_MODE_COUNT, CJSONL_MODE_STATS, or CJSONL_MODE_SCHEMA
    agg_state_t agg;
    agg_init(&agg, cfg);
    if (cfg->mode == CJSONL_MODE_SCHEMA && agg.schema == nullptr) {
        fprintf(stderr, "cjsonl: out of memory\n");
        agg_destroy(&agg);
        return 1;
    }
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
        bool is_reg = (fstat(fd, &st) == 0 && S_ISREG(st.st_mode));
        char rerr[256];
        rerr[0] = '\0';
        bool ok = false;

        if (is_reg) {
            cjsonl_comp_t comp = cjsonl_detect_magic_fd(fd);
            if (comp == CJSONL_COMP_NONE) {
                if (nt > 1u && st.st_size >= (off_t)CJSONL_PARALLEL_THRESHOLD) {
                    ok = parallel_fd_agg(fd, st.st_size, cfg, &agg, nt);
                } else {
                    ok = stream_fd_agg(fd, cfg, &agg);
                }
            } else {
                cjsonl_reader_t *reader = cjsonl_reader_create(fd, rerr, sizeof(rerr));
                if (reader != nullptr) {
                    ok = stream_io_agg(fd, reader, cfg, &agg, rerr, sizeof(rerr));
                    cjsonl_reader_destroy(reader);
                }
            }
        } else {
            cjsonl_reader_t *reader = cjsonl_reader_create(fd, rerr, sizeof(rerr));
            if (reader != nullptr) {
                ok = stream_io_agg(fd, reader, cfg, &agg, rerr, sizeof(rerr));
                cjsonl_reader_destroy(reader);
            }
        }

        if (close_fd) close(fd);
        if (!ok) {
            fprintf(stderr, "cjsonl: error reading %s: %s\n", path,
                    rerr[0] != '\0' ? rerr : strerror(errno));
            rc = 1;
            break;
        }
    }

    ag_buf_t out;
    ag_buf_init(&out);
    bool fmt_ok = true;

    if (rc != 0) {
        ag_buf_destroy(&out);
        agg_destroy(&agg);
        return rc;
    }

    if (cfg->mode == CJSONL_MODE_SCHEMA) {
        fmt_ok = cjsonl_schema_format(agg.schema, cfg->json_output, &out);
    } else if (agg.has_ht) {
        if (cfg->distinct_mode && !cfg->has_top && cfg->group_field == nullptr) {
            // `cjsonl --distinct -c` -> distinct cardinality count
            fmt_ok = cjsonl_format_count(&out, (uint64_t)agg.ht.len, cfg->json_output);
        } else {
            bool has_stats = (cfg->mode == CJSONL_MODE_STATS);
            bool sort_by_p99 = (has_stats && !cfg->has_top);
            size_t ngroups = 0;
            cjsonl_group_result_t *rows = cjsonl_ht_finalize(&agg.ht, sort_by_p99, &ngroups);
            if (agg.ht.len > 0 && rows == nullptr) {
                fmt_ok = false;
            } else {
                if (cfg->has_top && ngroups > cfg->top_n) {
                    ngroups = (size_t)cfg->top_n;
                }
                const char *ghdr = (cfg->group_field != nullptr)
                                       ? cfg->group_field
                                       : ((cfg->distinct_field != nullptr) ? cfg->distinct_field
                                                                           : "value");
                fmt_ok = cjsonl_format_groups(&out, ghdr, cfg->stats_field, rows, ngroups,
                                              has_stats, cfg->json_output);
            }
            free(rows);
        }
    } else if (cfg->mode == CJSONL_MODE_COUNT) {
        fmt_ok = cjsonl_format_count(&out, agg.count, cfg->json_output);
    } else {
        cjsonl_stats_t st;
        cjsonl_compute_stats_with_bounds(agg.samples.data, agg.samples.len, agg.sum, agg.min_v,
                                         agg.max_v, &st);
        st.nulls = agg.nulls;
        st.missing = agg.missing;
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
