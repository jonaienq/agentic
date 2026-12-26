#include "report.h"

#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

constexpr size_t CDU_OUT_FLUSH_THRESHOLD = 65536;

// ---------------------------------------------------------------------------
// Buffered 64 KiB stdout writer (zero-churn raw write(2) emission)
// ---------------------------------------------------------------------------

typedef struct {
    cdu_buf_t buf;
    int fd;
    bool err;
} cdu_writer_t;

static void writer_init(cdu_writer_t *w, int fd) {
    cdu_buf_init(&w->buf);
    w->fd = fd;
    w->err = false;
    (void)cdu_buf_reserve(&w->buf, CDU_OUT_FLUSH_THRESHOLD + 4096);
}

static bool writer_flush(cdu_writer_t *w) {
    if (w->err) {
        w->buf.len = 0;
        return false;
    }
    size_t off = 0;
    while (off < w->buf.len) {
        ssize_t n = write(w->fd, w->buf.data + off, w->buf.len - off);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            w->err = true;
            w->buf.len = 0;
            return false;
        }
        if (n == 0) {
            w->err = true;
            w->buf.len = 0;
            return false;
        }
        off += (size_t)n;
    }
    w->buf.len = 0;
    return true;
}

static inline void writer_maybe_flush(cdu_writer_t *w) {
    if (CDU_UNLIKELY(w->buf.len >= CDU_OUT_FLUSH_THRESHOLD)) {
        (void)writer_flush(w);
    }
}

static int writer_finish(cdu_writer_t *w) {
    (void)writer_flush(w);
    cdu_buf_destroy(&w->buf);
    return w->err ? 1 : 0;
}

// ---------------------------------------------------------------------------
// Saturating arithmetic, scaling, and predicate helpers
// ---------------------------------------------------------------------------

static inline uint64_t add_sat_u64(uint64_t a, uint64_t b) {
    uint64_t out = 0;
    if (ckd_add(&out, a, b)) {
        return UINT64_MAX;
    }
    return out;
}

static uint64_t scale_ratio(uint64_t part, uint64_t total, uint64_t scale, bool round_half) {
    if (total == 0 || scale == 0 || part == 0) {
        return 0;
    }
    uint64_t lim = (UINT64_MAX / 2ULL) / scale;
    uint64_t p = part;
    uint64_t t = total;
    while (p > lim || t > UINT64_MAX / 2ULL) {
        p >>= 1U;
        t = (t > 1ULL) ? (t >> 1U) : 1ULL;
    }
    uint64_t num = p * scale;
    if (round_half) {
        num += t / 2ULL;
    }
    return num / t;
}

static inline bool size_passes(const cdu_config_t *cfg, uint64_t val) {
    if (cfg->has_min_bytes && val < cfg->min_bytes) {
        return false;
    }
    if (cfg->has_threshold) {
        if (cfg->threshold >= 0) {
            if (val < (uint64_t)cfg->threshold) {
                return false;
            }
        } else {
            uint64_t lim = (cfg->threshold == INT64_MIN)
                               ? ((uint64_t)INT64_MAX + 1ULL)
                               : (uint64_t)(-(cfg->threshold));
            if (val > lim) {
                return false;
            }
        }
    }
    return true;
}

static inline bool depth_passes(const cdu_config_t *cfg, uint32_t depth) {
    if (!cfg->has_max_depth || cfg->max_depth < 0) {
        return true;
    }
    return depth <= (uint32_t)cfg->max_depth;
}

static inline uint64_t node_disk_size(const cdu_node_t *n) {
    if (n->kind == CDU_NODE_DIR) {
        return n->sub_disk_bytes;
    }
    return (n->flags & CDU_NF_DUP_ZERO) ? 0ULL : n->disk_bytes;
}

static inline uint64_t node_apparent_size(const cdu_node_t *n) {
    if (n->kind == CDU_NODE_DIR) {
        return n->sub_apparent_bytes;
    }
    return (n->flags & CDU_NF_DUP_ZERO) ? 0ULL : n->apparent_bytes;
}

static inline uint64_t node_size(const cdu_node_t *n, bool apparent) {
    return apparent ? node_apparent_size(n) : node_disk_size(n);
}

static inline uint64_t node_items(const cdu_node_t *n) {
    if (n->kind == CDU_NODE_DIR) {
        return add_sat_u64(n->sub_files, n->sub_dirs);
    }
    return 1ULL;
}

static inline bool node_root_stat_failed(const cdu_node_t *n) {
    return (n->flags & CDU_NF_ERROR) != 0 && n->err_no != 0 && n->ino == 0 &&
           n->disk_bytes == 0 && n->apparent_bytes == 0 && n->mtime == 0 &&
           n->first_child == CDU_NO_NODE;
}

static inline size_t effective_top_limit(const cdu_config_t *cfg, size_t default_limit) {
    if (cfg->has_top) {
        return (size_t)cfg->top_n;
    }
    return default_limit;
}

// ---------------------------------------------------------------------------
// UTF-8 validation, sanitization, JSON encoding, bars, percentages
// ---------------------------------------------------------------------------

static size_t utf8_step(const unsigned char *s, size_t len) {
    if (len == 0) {
        return 0;
    }
    unsigned char b0 = s[0];
    if (b0 < 0x80U) {
        return 1;
    }
    if (b0 >= 0xC2U && b0 <= 0xDFU) {
        if (len >= 2 && (s[1] & 0xC0U) == 0x80U) {
            return 2;
        }
        return 0;
    }
    if (b0 >= 0xE0U && b0 <= 0xEFU) {
        if (len < 3) {
            return 0;
        }
        unsigned char b1 = s[1];
        unsigned char b2 = s[2];
        if ((b1 & 0xC0U) != 0x80U || (b2 & 0xC0U) != 0x80U) {
            return 0;
        }
        if (b0 == 0xE0U && b1 < 0xA0U) {
            return 0; // overlong
        }
        if (b0 == 0xEDU && b1 >= 0xA0U) {
            return 0; // UTF-16 surrogate
        }
        return 3;
    }
    if (b0 >= 0xF0U && b0 <= 0xF4U) {
        if (len < 4) {
            return 0;
        }
        unsigned char b1 = s[1];
        unsigned char b2 = s[2];
        unsigned char b3 = s[3];
        if ((b1 & 0xC0U) != 0x80U || (b2 & 0xC0U) != 0x80U || (b3 & 0xC0U) != 0x80U) {
            return 0;
        }
        if (b0 == 0xF0U && b1 < 0x90U) {
            return 0; // overlong
        }
        if (b0 == 0xF4U && b1 >= 0x90U) {
            return 0; // > U+10FFFF
        }
        return 4;
    }
    return 0;
}

static bool is_valid_utf8(const char *s, size_t len) {
    const unsigned char *p = (const unsigned char *)s;
    size_t i = 0;
    while (i < len) {
        if (p[i] < 0x80U) {
            i++;
            continue;
        }
        size_t step = utf8_step(p + i, len - i);
        if (step == 0) {
            return false;
        }
        i += step;
    }
    return true;
}

static const char HEX_LOWER[16] = {'0', '1', '2', '3', '4', '5', '6', '7',
                                   '8', '9', 'a', 'b', 'c', 'd', 'e', 'f'};

static void append_ctrl_escape(cdu_buf_t *b, unsigned char c) {
    if (c == '\n') {
        (void)cdu_buf_append(b, "\\n", 2);
    } else if (c == '\r') {
        (void)cdu_buf_append(b, "\\r", 2);
    } else if (c == '\t') {
        (void)cdu_buf_append(b, "\\t", 2);
    } else {
        char esc[4] = {'\\', 'x', HEX_LOWER[c >> 4U], HEX_LOWER[c & 0x0FU]};
        (void)cdu_buf_append(b, esc, 4);
    }
}

static void append_human_sanitized(cdu_buf_t *b, const char *s, size_t len) {
    const unsigned char *p = (const unsigned char *)s;
    // Fast path: printable ASCII
    bool fast = true;
    for (size_t i = 0; i < len; ++i) {
        if (p[i] < 0x20U || p[i] >= 0x7FU) {
            fast = false;
            break;
        }
    }
    if (fast) {
        (void)cdu_buf_append(b, s, len);
        return;
    }

    size_t i = 0;
    while (i < len) {
        unsigned char c = p[i];
        if (c < 0x20U || c == 0x7FU) {
            append_ctrl_escape(b, c);
            i++;
            continue;
        }
        size_t step = utf8_step(p + i, len - i);
        if (step == 2 && c == 0xC2U && p[i + 1] >= 0x80U && p[i + 1] <= 0x9FU) {
            append_ctrl_escape(b, p[i + 1]);
            i += 2;
        } else if (step > 0) {
            (void)cdu_buf_append(b, (const char *)(p + i), step);
            i += step;
        } else {
            static const char FFFD[3] = {(char)0xEF, (char)0xBF, (char)0xBD};
            (void)cdu_buf_append(b, FFFD, 3);
            i++;
        }
    }
}

static void append_json_utf8_str(cdu_buf_t *b, const char *s, size_t len) {
    const unsigned char *p = (const unsigned char *)s;
    (void)cdu_buf_reserve(b, len + 8);
    (void)cdu_buf_append_ch(b, '"');
    size_t i = 0;
    while (i < len) {
        unsigned char c = p[i];
        if (c == '"') {
            (void)cdu_buf_append(b, "\\\"", 2);
            i++;
        } else if (c == '\\') {
            (void)cdu_buf_append(b, "\\\\", 2);
            i++;
        } else if (c == '\b') {
            (void)cdu_buf_append(b, "\\b", 2);
            i++;
        } else if (c == '\f') {
            (void)cdu_buf_append(b, "\\f", 2);
            i++;
        } else if (c == '\n') {
            (void)cdu_buf_append(b, "\\n", 2);
            i++;
        } else if (c == '\r') {
            (void)cdu_buf_append(b, "\\r", 2);
            i++;
        } else if (c == '\t') {
            (void)cdu_buf_append(b, "\\t", 2);
            i++;
        } else if (c < 0x20U) {
            char uesc[6] = {'\\', 'u', '0', '0', HEX_LOWER[c >> 4U], HEX_LOWER[c & 0x0FU]};
            (void)cdu_buf_append(b, uesc, 6);
            i++;
        } else if (c < 0x80U) {
            (void)cdu_buf_append_ch(b, (char)c);
            i++;
        } else {
            size_t step = utf8_step(p + i, len - i);
            if (step > 0) {
                (void)cdu_buf_append(b, (const char *)(p + i), step);
                i += step;
            } else {
                static const char FFFD[3] = {(char)0xEF, (char)0xBF, (char)0xBD};
                (void)cdu_buf_append(b, FFFD, 3);
                i++;
            }
        }
    }
    (void)cdu_buf_append_ch(b, '"');
}

static void append_hex_quoted(cdu_buf_t *b, const char *s, size_t len) {
    const unsigned char *p = (const unsigned char *)s;
    (void)cdu_buf_reserve(b, len * 2 + 2);
    (void)cdu_buf_append_ch(b, '"');
    for (size_t i = 0; i < len; ++i) {
        char pair[2] = {HEX_LOWER[p[i] >> 4U], HEX_LOWER[p[i] & 0x0FU]};
        (void)cdu_buf_append(b, pair, 2);
    }
    (void)cdu_buf_append_ch(b, '"');
}

static void append_raw_hex_if_non_utf8(cdu_buf_t *b, const char *key, const char *raw, size_t len) {
    if (is_valid_utf8(raw, len)) {
        return;
    }
    (void)cdu_buf_append(b, ",\"", 2);
    (void)cdu_buf_append_str(b, key);
    (void)cdu_buf_append(b, "\":", 2);
    append_hex_quoted(b, raw, len);
}

static void append_pad_left(cdu_buf_t *b, const char *text, size_t text_len, size_t width) {
    if (text_len < width) {
        static const char SPACES[] = "                ";
        size_t pad = width - text_len;
        while (pad > 0) {
            size_t chunk = pad > (sizeof(SPACES) - 1) ? (sizeof(SPACES) - 1) : pad;
            (void)cdu_buf_append(b, SPACES, chunk);
            pad -= chunk;
        }
    }
    (void)cdu_buf_append(b, text, text_len);
}

static void append_pct(cdu_buf_t *b, uint64_t part, uint64_t total) {
    if (part == 0 || total == 0) {
        (void)cdu_buf_append(b, "  0.0%", 6);
        return;
    }
    uint64_t tenths = scale_ratio(part, total, 1000ULL, true);
    if (tenths == 0) {
        (void)cdu_buf_append(b, "  0.0%", 6);
        return;
    }
    if (tenths > 1000ULL) {
        tenths = 1000ULL;
    }
    uint64_t whole = tenths / 10ULL;
    uint64_t frac = tenths % 10ULL;
    if (whole < 10ULL) {
        (void)cdu_buf_append(b, "  ", 2);
    } else if (whole < 100ULL) {
        (void)cdu_buf_append_ch(b, ' ');
    }
    (void)cdu_buf_append_u64(b, whole);
    (void)cdu_buf_append_ch(b, '.');
    (void)cdu_buf_append_u64(b, frac);
    (void)cdu_buf_append_ch(b, '%');
}

static void append_subcell_bar(cdu_buf_t *b, uint64_t part, uint64_t total, uint32_t width) {
    uint64_t milli = scale_ratio(part, total, 1000ULL, false);
    if (milli > 1000ULL) {
        milli = 1000ULL;
    }
    uint64_t eighths = (milli * (uint64_t)width * 8ULL + 500ULL) / 1000ULL;
    uint64_t full = eighths / 8ULL;
    uint64_t rem = eighths % 8ULL;
    (void)cdu_buf_reserve(b, (size_t)width * 3);
    for (uint32_t i = 0; i < width; ++i) {
        if ((uint64_t)i < full) {
            static const char FULL_BLK[3] = {(char)0xE2, (char)0x96, (char)0x88};
            (void)cdu_buf_append(b, FULL_BLK, 3);
        } else if ((uint64_t)i == full && rem > 0) {
            // U+258F (▏) = 0x8F for 1/8 ... U+2589 (▉) = 0x89 for 7/8
            char part_blk[3] = {(char)0xE2, (char)0x96, (char)(0x90U - (unsigned)rem)};
            (void)cdu_buf_append(b, part_blk, 3);
        } else {
            (void)cdu_buf_append_ch(b, ' ');
        }
    }
}

static void append_ranked_prefix(cdu_buf_t *b, uint64_t sz, uint64_t total, bool si) {
    char sbuf[32];
    cdu_fmt_size(sbuf, sizeof(sbuf), sz, si, false);
    append_pad_left(b, sbuf, strlen(sbuf), 10);
    (void)cdu_buf_append(b, "  ", 2);
    append_pct(b, sz, total);
    (void)cdu_buf_append(b, "  [", 3);
    append_subcell_bar(b, sz, total, 12);
    (void)cdu_buf_append(b, "]  ", 3);
}

// ---------------------------------------------------------------------------
// GNU du metric and line formatting
// ---------------------------------------------------------------------------

static void append_du_metric(cdu_buf_t *b, const cdu_config_t *cfg, uint64_t val) {
    if (cfg->inodes) {
        if (cfg->human || cfg->si) {
            char tmp[32];
            cdu_fmt_count(tmp, sizeof(tmp), val, cfg->si);
            (void)cdu_buf_append_str(b, tmp);
        } else {
            (void)cdu_buf_append_u64(b, val);
        }
        return;
    }

    if (cfg->human || (cfg->si && !cfg->has_block_size)) {
        char tmp[32];
        cdu_fmt_size(tmp, sizeof(tmp), val, cfg->si, true);
        (void)cdu_buf_append_str(b, tmp);
        return;
    }

    uint64_t bs = (cfg->has_block_size && cfg->block_size > 0) ? cfg->block_size : 1024ULL;
    uint64_t blocks = (val == 0) ? 0ULL : ((val - 1ULL) / bs + 1ULL);
    (void)cdu_buf_append_u64(b, blocks);
    if (cfg->block_size_suffix != '\0') {
        (void)cdu_buf_append_ch(b, cfg->block_size_suffix);
    }
}

static void append_du_line(cdu_buf_t *b, const cdu_config_t *cfg, uint64_t val, int64_t mtime,
                           const char *path, size_t path_len) {
    append_du_metric(b, cfg, val);
    (void)cdu_buf_append_ch(b, '\t');
    if (cfg->show_time) {
        char tbuf[32];
        cdu_fmt_time(tbuf, sizeof(tbuf), mtime);
        (void)cdu_buf_append_str(b, tbuf);
        (void)cdu_buf_append_ch(b, '\t');
    }
    (void)cdu_buf_append(b, path, path_len);
    (void)cdu_buf_append_ch(b, '\n');
}

// ---------------------------------------------------------------------------
// Fast-path sum report (`cdu_report_sum_fast`)
// ---------------------------------------------------------------------------

int cdu_report_sum_fast(const cdu_config_t *cfg, const cdu_sum_result_t *res) {
    cdu_writer_t w;
    writer_init(&w, STDOUT_FILENO);

    uint64_t grand = 0;
    int64_t grand_mtime = 0;
    bool has_mtime = false;

    for (size_t i = 0; i < res->root_count; ++i) {
        const cdu_root_sum_t *r = &res->roots[i];
        if (!r->ok) {
            continue;
        }
        uint64_t val = cfg->inodes ? r->inodes
                                   : (cfg->apparent ? r->apparent_bytes : r->disk_bytes);
        grand = add_sat_u64(grand, val);
        if (!has_mtime || r->max_mtime > grand_mtime) {
            has_mtime = true;
            grand_mtime = r->max_mtime;
        }
        if (size_passes(cfg, val)) {
            const char *rp = r->path != nullptr ? r->path : "";
            append_du_line(&w.buf, cfg, val, r->max_mtime, rp, strlen(rp));
            writer_maybe_flush(&w);
        }
    }

    if (cfg->total) {
        append_du_line(&w.buf, cfg, grand, has_mtime ? grand_mtime : 0, "total", 5);
    }

    return writer_finish(&w);
}

// ---------------------------------------------------------------------------
// Portable, context-aware sorting for forest node indices
// ---------------------------------------------------------------------------

typedef struct {
    uint32_t idx;
    uint64_t primary;
    uint32_t path_off;
    uint32_t path_len;
} sort_item_t;

typedef struct {
    const cdu_forest_t *f;
    const char *path_arena;
    cdu_sort_key_t key;
    bool apparent;
    bool has_paths;
    cdu_buf_t scratch_a;
    cdu_buf_t scratch_b;
} sort_ctx_t;

static int cmp_bytes_lex(const char *a, size_t alen, const char *b, size_t blen) {
    size_t m = alen < blen ? alen : blen;
    if (m > 0) {
        int c = memcmp(a, b, m);
        if (c != 0) {
            return c;
        }
    }
    if (alen < blen) {
        return -1;
    }
    if (alen > blen) {
        return 1;
    }
    return 0;
}

static int cmp_sort_items(const sort_item_t *a, const sort_item_t *b, sort_ctx_t *ctx) {
    if (a->idx == b->idx) {
        return 0;
    }
    if (ctx->key == CDU_SORT_NAME) {
        if (ctx->has_paths) {
            int pc = cmp_bytes_lex(ctx->path_arena + a->path_off, a->path_len,
                                   ctx->path_arena + b->path_off, b->path_len);
            if (pc != 0) {
                return pc;
            }
        } else {
            cdu_forest_build_path(ctx->f, a->idx, &ctx->scratch_a);
            cdu_forest_build_path(ctx->f, b->idx, &ctx->scratch_b);
            int pc = cmp_bytes_lex(ctx->scratch_a.data, ctx->scratch_a.len,
                                   ctx->scratch_b.data, ctx->scratch_b.len);
            if (pc != 0) {
                return pc;
            }
        }
        return a->idx < b->idx ? -1 : 1;
    }

    if (a->primary != b->primary) {
        return a->primary > b->primary ? -1 : 1;
    }

    const cdu_node_t *na = &ctx->f->nodes[a->idx];
    const cdu_node_t *nb = &ctx->f->nodes[b->idx];
    if (ctx->key == CDU_SORT_COUNT) {
        uint64_t sa = node_size(na, ctx->apparent);
        uint64_t sb = node_size(nb, ctx->apparent);
        if (sa != sb) {
            return sa > sb ? -1 : 1;
        }
    }

    int nc = cmp_bytes_lex(ctx->f->names + na->name_off, na->name_len,
                           ctx->f->names + nb->name_off, nb->name_len);
    if (nc != 0) {
        return nc;
    }

    cdu_forest_build_path(ctx->f, a->idx, &ctx->scratch_a);
    cdu_forest_build_path(ctx->f, b->idx, &ctx->scratch_b);
    int pc = cmp_bytes_lex(ctx->scratch_a.data, ctx->scratch_a.len,
                           ctx->scratch_b.data, ctx->scratch_b.len);
    if (pc != 0) {
        return pc;
    }
    return a->idx < b->idx ? -1 : 1;
}

static void sift_down_items(sort_item_t *arr, size_t start, size_t end, sort_ctx_t *ctx) {
    size_t root = start;
    while (root * 2 + 1 <= end) {
        size_t child = root * 2 + 1;
        size_t swap_idx = root;
        if (cmp_sort_items(&arr[swap_idx], &arr[child], ctx) < 0) {
            swap_idx = child;
        }
        if (child + 1 <= end && cmp_sort_items(&arr[swap_idx], &arr[child + 1], ctx) < 0) {
            swap_idx = child + 1;
        }
        if (swap_idx == root) {
            return;
        }
        sort_item_t tmp = arr[root];
        arr[root] = arr[swap_idx];
        arr[swap_idx] = tmp;
        root = swap_idx;
    }
}

static void heapsort_items(sort_item_t *arr, size_t n, sort_ctx_t *ctx) {
    if (n < 2) {
        return;
    }
    for (size_t i = n / 2; i > 0; --i) {
        sift_down_items(arr, i - 1, n - 1, ctx);
    }
    for (size_t end = n - 1; end > 0; --end) {
        sort_item_t tmp = arr[end];
        arr[end] = arr[0];
        arr[0] = tmp;
        sift_down_items(arr, 0, end - 1, ctx);
    }
}

static void insertion_sort_items(sort_item_t *arr, size_t n, sort_ctx_t *ctx) {
    for (size_t i = 1; i < n; ++i) {
        sort_item_t key = arr[i];
        size_t j = i;
        while (j > 0 && cmp_sort_items(&key, &arr[j - 1], ctx) < 0) {
            arr[j] = arr[j - 1];
            j--;
        }
        arr[j] = key;
    }
}

static void introsort_items(sort_item_t *arr, size_t n, sort_ctx_t *ctx) {
    typedef struct {
        size_t lo;
        size_t hi;
        uint32_t depth_limit;
    } range_t;

    if (n < 2) {
        return;
    }
    uint32_t max_depth = 0;
    for (size_t t = n; t > 1; t >>= 1U) {
        max_depth++;
    }
    max_depth *= 2;

    range_t stack[128];
    size_t sp = 0;
    stack[sp++] = (range_t){0, n, max_depth};

    while (sp > 0) {
        range_t r = stack[--sp];
        size_t len = r.hi - r.lo;
        if (len <= 24) {
            insertion_sort_items(arr + r.lo, len, ctx);
            continue;
        }
        if (r.depth_limit == 0) {
            heapsort_items(arr + r.lo, len, ctx);
            continue;
        }

        // Median-of-three pivot
        size_t mid = r.lo + len / 2;
        size_t last = r.hi - 1;
        if (cmp_sort_items(&arr[mid], &arr[r.lo], ctx) < 0) {
            sort_item_t t = arr[mid];
            arr[mid] = arr[r.lo];
            arr[r.lo] = t;
        }
        if (cmp_sort_items(&arr[last], &arr[r.lo], ctx) < 0) {
            sort_item_t t = arr[last];
            arr[last] = arr[r.lo];
            arr[r.lo] = t;
        }
        if (cmp_sort_items(&arr[last], &arr[mid], ctx) < 0) {
            sort_item_t t = arr[last];
            arr[last] = arr[mid];
            arr[mid] = t;
        }
        sort_item_t pivot = arr[mid];

        size_t i = r.lo;
        size_t j = last;
        for (;;) {
            while (cmp_sort_items(&arr[i], &pivot, ctx) < 0) {
                i++;
            }
            while (cmp_sort_items(&pivot, &arr[j], ctx) < 0) {
                j--;
            }
            if (i >= j) {
                break;
            }
            sort_item_t t = arr[i];
            arr[i] = arr[j];
            arr[j] = t;
            i++;
            j--;
        }

        size_t split = j + 1;
        uint32_t next_d = r.depth_limit - 1;
        size_t left_len = split - r.lo;
        size_t right_len = r.hi - split;
        // Push larger partition first to keep stack O(log N)
        if (left_len > right_len) {
            if (left_len > 1 && sp < 128) {
                stack[sp++] = (range_t){r.lo, split, next_d};
            }
            if (right_len > 1 && sp < 128) {
                stack[sp++] = (range_t){split, r.hi, next_d};
            }
        } else {
            if (right_len > 1 && sp < 128) {
                stack[sp++] = (range_t){split, r.hi, next_d};
            }
            if (left_len > 1 && sp < 128) {
                stack[sp++] = (range_t){r.lo, split, next_d};
            }
        }
    }
}

static void sort_node_ids_top(uint32_t *ids, size_t n, size_t limit, const cdu_forest_t *f,
                              cdu_sort_key_t key, bool apparent) {
    if (n < 2 || limit == 0) {
        return;
    }

    // Zero-heap fast path: stack Top-K selection when only top <= 256 rows are needed!
    if (key == CDU_SORT_SIZE && limit <= 256 && limit < n && n > limit * 4) {
        sort_item_t top[256];
        size_t tlen = 0;
        sort_ctx_t ctx = {
            .f = f,
            .path_arena = nullptr,
            .key = key,
            .apparent = apparent,
            .has_paths = false,
        };
        cdu_buf_init(&ctx.scratch_a);
        cdu_buf_init(&ctx.scratch_b);

        for (size_t i = 0; i < n; ++i) {
            uint32_t idx = ids[i];
            uint64_t pri = node_size(&f->nodes[idx], apparent);
            if (CDU_LIKELY(tlen == limit && pri < top[limit - 1].primary)) {
                continue;
            }
            sort_item_t cand = {.idx = idx, .primary = pri, .path_off = 0, .path_len = 0};
            if (tlen == limit && cmp_sort_items(&cand, &top[limit - 1], &ctx) >= 0) {
                continue;
            }
            size_t pos = (tlen == limit) ? (limit - 1) : tlen++;
            while (pos > 0 && cmp_sort_items(&cand, &top[pos - 1], &ctx) < 0) {
                top[pos] = top[pos - 1];
                pos--;
            }
            top[pos] = cand;
        }
        for (size_t i = 0; i < tlen; ++i) {
            ids[i] = top[i].idx;
        }
        cdu_buf_destroy(&ctx.scratch_a);
        cdu_buf_destroy(&ctx.scratch_b);
        return;
    }

    sort_item_t *items = malloc(n * sizeof(sort_item_t));
    if (items == nullptr) {
        return;
    }

    cdu_buf_t path_arena;
    cdu_buf_init(&path_arena);
    cdu_buf_t ptmp;
    cdu_buf_init(&ptmp);
    bool materialized = false;

    if (key == CDU_SORT_NAME && n <= (1U << 20)) {
        (void)cdu_buf_reserve(&path_arena, n * 32);
        materialized = true;
    }

    for (size_t i = 0; i < n; ++i) {
        uint32_t idx = ids[i];
        const cdu_node_t *nd = &f->nodes[idx];
        uint64_t pri = (key == CDU_SORT_COUNT) ? node_items(nd) : node_size(nd, apparent);
        uint32_t poff = 0;
        uint32_t plen = 0;
        if (materialized) {
            cdu_forest_build_path(f, idx, &ptmp);
            if (path_arena.len + ptmp.len <= UINT32_MAX) {
                poff = (uint32_t)path_arena.len;
                plen = (uint32_t)ptmp.len;
                if (!cdu_buf_append(&path_arena, ptmp.data, ptmp.len)) {
                    materialized = false;
                }
            } else {
                materialized = false;
            }
        }
        items[i] = (sort_item_t){
            .idx = idx,
            .primary = pri,
            .path_off = poff,
            .path_len = plen,
        };
    }

    sort_ctx_t ctx = {
        .f = f,
        .path_arena = path_arena.data,
        .key = key,
        .apparent = apparent,
        .has_paths = materialized,
    };
    cdu_buf_init(&ctx.scratch_a);
    cdu_buf_init(&ctx.scratch_b);

    introsort_items(items, n, &ctx);

    for (size_t i = 0; i < n; ++i) {
        ids[i] = items[i].idx;
    }

    cdu_buf_destroy(&ctx.scratch_a);
    cdu_buf_destroy(&ctx.scratch_b);
    cdu_buf_destroy(&ptmp);
    cdu_buf_destroy(&path_arena);
    free(items);
}

static void sort_node_ids(uint32_t *ids, size_t n, const cdu_forest_t *f, cdu_sort_key_t key,
                          bool apparent) {
    sort_node_ids_top(ids, n, n, f, key, apparent);
}

// ---------------------------------------------------------------------------
// Extension aggregation table (open-addressing hash table)
// ---------------------------------------------------------------------------

typedef struct {
    uint32_t ext_off;
    uint32_t ext_len;
    uint64_t bytes;
    uint64_t count;
} ext_entry_t;

typedef struct {
    ext_entry_t *entries;
    size_t count;
    size_t cap;
    uint32_t *slots;
    size_t slot_cap;
    cdu_buf_t arena;
} ext_table_t;

static void ext_table_init(ext_table_t *t) {
    t->entries = nullptr;
    t->count = 0;
    t->cap = 0;
    t->slots = nullptr;
    t->slot_cap = 0;
    cdu_buf_init(&t->arena);
}

static void ext_table_destroy(ext_table_t *t) {
    free(t->entries);
    free(t->slots);
    cdu_buf_destroy(&t->arena);
    t->entries = nullptr;
    t->slots = nullptr;
    t->count = 0;
    t->cap = 0;
    t->slot_cap = 0;
}

static bool ext_table_rehash(ext_table_t *t, size_t new_cap) {
    uint32_t *ns = calloc(new_cap, sizeof(uint32_t));
    if (ns == nullptr) {
        return false;
    }
    size_t mask = new_cap - 1;
    for (size_t i = 0; i < t->count; ++i) {
        const ext_entry_t *e = &t->entries[i];
        uint64_t h = cdu_hash_bytes(t->arena.data + e->ext_off, e->ext_len);
        size_t pos = (size_t)h & mask;
        while (ns[pos] != 0) {
            pos = (pos + 1) & mask;
        }
        ns[pos] = (uint32_t)(i + 1);
    }
    free(t->slots);
    t->slots = ns;
    t->slot_cap = new_cap;
    return true;
}

static void ext_table_add_n(ext_table_t *t, const char *ext, size_t ext_len, uint64_t bytes,
                            uint64_t count) {
    if (t->slot_cap == 0 || (t->count + 1) * 10 >= t->slot_cap * 7) {
        size_t nc = t->slot_cap == 0 ? 64 : t->slot_cap * 2;
        if (!ext_table_rehash(t, nc)) {
            return;
        }
    }
    size_t mask = t->slot_cap - 1;
    size_t pos = (size_t)cdu_hash_bytes(ext, ext_len) & mask;
    for (;;) {
        uint32_t v = t->slots[pos];
        if (v == 0) {
            if (t->count == t->cap) {
                size_t nc = t->cap == 0 ? 32 : t->cap * 2;
                ext_entry_t *ne = realloc(t->entries, nc * sizeof(ext_entry_t));
                if (ne == nullptr) {
                    return;
                }
                t->entries = ne;
                t->cap = nc;
            }
            if (t->arena.len + ext_len > UINT32_MAX) {
                return;
            }
            uint32_t off = (uint32_t)t->arena.len;
            if (!cdu_buf_append(&t->arena, ext, ext_len)) {
                return;
            }
            t->entries[t->count] = (ext_entry_t){
                .ext_off = off,
                .ext_len = (uint32_t)ext_len,
                .bytes = bytes,
                .count = count,
            };
            t->count++;
            t->slots[pos] = (uint32_t)t->count;
            return;
        }
        ext_entry_t *e = &t->entries[v - 1];
        if (e->ext_len == ext_len && memcmp(t->arena.data + e->ext_off, ext, ext_len) == 0) {
            e->bytes = add_sat_u64(e->bytes, bytes);
            e->count = add_sat_u64(e->count, count);
            return;
        }
        pos = (pos + 1) & mask;
    }
}

static void ext_table_add(ext_table_t *t, const char *ext, size_t ext_len, uint64_t bytes) {
    ext_table_add_n(t, ext, ext_len, bytes, 1ULL);
}

typedef struct {
    const ext_table_t *t;
} ext_sort_ctx_t;

static int cmp_ext_entry(const ext_entry_t *a, const ext_entry_t *b, const ext_table_t *t) {
    if (a->bytes != b->bytes) {
        return a->bytes > b->bytes ? -1 : 1;
    }
    return cmp_bytes_lex(t->arena.data + a->ext_off, a->ext_len,
                         t->arena.data + b->ext_off, b->ext_len);
}

static void sort_ext_table(ext_table_t *t) {
    if (t->count < 2) {
        return;
    }
    // Heapsort (O(N log N) worst-case, simple and zero extra allocation)
    ext_entry_t *arr = t->entries;
    size_t n = t->count;
    for (size_t i = n / 2; i > 0; --i) {
        size_t root = i - 1;
        while (root * 2 + 1 < n) {
            size_t child = root * 2 + 1;
            size_t sw = root;
            if (cmp_ext_entry(&arr[sw], &arr[child], t) < 0) {
                sw = child;
            }
            if (child + 1 < n && cmp_ext_entry(&arr[sw], &arr[child + 1], t) < 0) {
                sw = child + 1;
            }
            if (sw == root) {
                break;
            }
            ext_entry_t tmp = arr[root];
            arr[root] = arr[sw];
            arr[sw] = tmp;
            root = sw;
        }
    }
    for (size_t end = n - 1; end > 0; --end) {
        ext_entry_t tmp = arr[end];
        arr[end] = arr[0];
        arr[0] = tmp;
        size_t root = 0;
        while (root * 2 + 1 < end) {
            size_t child = root * 2 + 1;
            size_t sw = root;
            if (cmp_ext_entry(&arr[sw], &arr[child], t) < 0) {
                sw = child;
            }
            if (child + 1 < end && cmp_ext_entry(&arr[sw], &arr[child + 1], t) < 0) {
                sw = child + 1;
            }
            if (sw == root) {
                break;
            }
            ext_entry_t tmp2 = arr[root];
            arr[root] = arr[sw];
            arr[sw] = tmp2;
            root = sw;
        }
    }
}

static void collect_ext_for_root(const cdu_forest_t *f, uint32_t root_idx, bool apparent,
                                 ext_table_t *tab) {
    if (root_idx >= f->node_count) {
        return;
    }
    // If stream_summary pre-aggregated all nlink==1 files into f->pre_exts, seed from it
    // and only walk CDU_NF_HARDLINK non-duplicate nodes from the forest.
    if (f->has_pre_exts) {
        for (size_t i = 0; i < f->pre_ext_count; ++i) {
            ext_table_add_n(tab, f->pre_exts[i].ext, f->pre_exts[i].ext_len, f->pre_exts[i].bytes,
                            f->pre_exts[i].count);
        }
    }

    // Iterative DFS over root's subtree
    size_t sp = 0;
    size_t cap = 64;
    uint32_t *stack = malloc(cap * sizeof(uint32_t));
    if (stack == nullptr) {
        return;
    }
    stack[sp++] = root_idx;
    char extbuf[256];

    while (sp > 0) {
        uint32_t idx = stack[--sp];
        const cdu_node_t *nd = &f->nodes[idx];
        if (nd->flags & CDU_NF_EXCLUDED) {
            continue;
        }
        if (nd->kind == CDU_NODE_DIR) {
            for (uint32_t c = nd->first_child; c != CDU_NO_NODE; c = f->nodes[c].next_sibling) {
                if (sp == cap) {
                    size_t nc = cap * 2;
                    uint32_t *ns = realloc(stack, nc * sizeof(uint32_t));
                    if (ns == nullptr) {
                        free(stack);
                        return;
                    }
                    stack = ns;
                    cap = nc;
                }
                stack[sp++] = c;
            }
        } else {
            if (nd->flags & CDU_NF_DUP_ZERO) {
                continue;
            }
            if (f->has_pre_exts && (nd->flags & CDU_NF_HARDLINK) == 0) {
                continue;
            }
            bool is_root = (idx == root_idx);
            size_t elen = cdu_extract_ext_lower(f->names + nd->name_off, nd->name_len, is_root,
                                                extbuf, sizeof(extbuf));
            ext_table_add(tab, extbuf, elen, node_size(nd, apparent));
        }
    }
    free(stack);
}

static void emit_by_ext_table(cdu_writer_t *w, const cdu_config_t *cfg, const ext_table_t *tab,
                              uint64_t total, size_t limit) {
    (void)cdu_buf_append_str(&w->buf, "\nBy extension:\n");
    size_t emitted = 0;
    char sbuf[32];
    char cbuf[32];
    for (size_t i = 0; i < tab->count; ++i) {
        const ext_entry_t *e = &tab->entries[i];
        if (!size_passes(cfg, e->bytes)) {
            continue;
        }
        cdu_fmt_size(sbuf, sizeof(sbuf), e->bytes, cfg->si, false);
        append_pad_left(&w->buf, sbuf, strlen(sbuf), 10);
        (void)cdu_buf_append(&w->buf, "  ", 2);
        append_pct(&w->buf, e->bytes, total);
        (void)cdu_buf_append(&w->buf, "  ", 2);
        int clen = snprintf(cbuf, sizeof(cbuf), "%llu", (unsigned long long)e->count);
        if (clen > 0) {
            append_pad_left(&w->buf, cbuf, (size_t)clen, 7);
        }
        (void)cdu_buf_append(&w->buf, "  ", 2);
        append_human_sanitized(&w->buf, tab->arena.data + e->ext_off, e->ext_len);
        (void)cdu_buf_append_ch(&w->buf, '\n');
        writer_maybe_flush(w);
        emitted++;
        if (emitted >= limit) {
            break;
        }
    }
}

// ---------------------------------------------------------------------------
// Forest node collector for a single root
// ---------------------------------------------------------------------------

typedef struct {
    uint32_t *data;
    size_t len;
    size_t cap;
} u32_vec_t;

static void u32_vec_init(u32_vec_t *v) {
    v->data = nullptr;
    v->len = 0;
    v->cap = 0;
}

static void u32_vec_destroy(u32_vec_t *v) {
    free(v->data);
    v->data = nullptr;
    v->len = 0;
    v->cap = 0;
}

static bool u32_vec_push(u32_vec_t *v, uint32_t val) {
    if (v->len == v->cap) {
        size_t nc = v->cap == 0 ? 64 : v->cap * 2;
        uint32_t *nd = realloc(v->data, nc * sizeof(uint32_t));
        if (nd == nullptr) {
            return false;
        }
        v->data = nd;
        v->cap = nc;
    }
    v->data[v->len++] = val;
    return true;
}

static void collect_root_nodes(const cdu_forest_t *f, uint32_t root_idx, const cdu_config_t *cfg,
                               bool include_dirs, bool include_files, bool include_hl_dups,
                               u32_vec_t *out) {
    if (root_idx >= f->node_count) {
        return;
    }
    const cdu_node_t *rn = &f->nodes[root_idx];
    if (rn->flags & CDU_NF_EXCLUDED) {
        return;
    }
    if (rn->kind != CDU_NODE_DIR) {
        if (include_files && depth_passes(cfg, rn->depth) &&
            size_passes(cfg, node_size(rn, cfg->apparent))) {
            (void)u32_vec_push(out, root_idx);
        }
        return;
    }

    u32_vec_t stack;
    u32_vec_init(&stack);
    for (uint32_t c = rn->first_child; c != CDU_NO_NODE; c = f->nodes[c].next_sibling) {
        (void)u32_vec_push(&stack, c);
    }

    while (stack.len > 0) {
        uint32_t idx = stack.data[--stack.len];
        const cdu_node_t *nd = &f->nodes[idx];
        if (nd->flags & (CDU_NF_EXCLUDED | CDU_NF_COLLAPSED_HL)) {
            continue;
        }
        bool is_dir = (nd->kind == CDU_NODE_DIR);
        if (is_dir) {
            if (!cfg->has_max_depth || cfg->max_depth < 0 ||
                nd->depth < (uint32_t)cfg->max_depth) {
                for (uint32_t c = nd->first_child; c != CDU_NO_NODE; c = f->nodes[c].next_sibling) {
                    (void)u32_vec_push(&stack, c);
                }
            }
            if (!include_dirs) {
                continue;
            }
        } else {
            if (!include_files) {
                continue;
            }
            if (!include_hl_dups && (nd->flags & CDU_NF_DUP_ZERO)) {
                continue;
            }
        }
        if (!depth_passes(cfg, nd->depth)) {
            continue;
        }
        if (!size_passes(cfg, node_size(nd, cfg->apparent))) {
            continue;
        }
        (void)u32_vec_push(out, idx);
    }
    u32_vec_destroy(&stack);
}

// ---------------------------------------------------------------------------
// Mode: CDU_MODE_DU_LINES
// ---------------------------------------------------------------------------

typedef struct {
    uint32_t idx;
    uint32_t next_child;
} du_frame_t;

static int report_du_lines(const cdu_config_t *cfg, const cdu_forest_t *f) {
    cdu_writer_t w;
    writer_init(&w, STDOUT_FILENO);
    cdu_buf_t pbuf;
    cdu_buf_init(&pbuf);

    uint64_t grand = 0;
    int64_t grand_mtime = 0;
    bool has_mtime = false;

    size_t stack_cap = 128;
    du_frame_t *stack = malloc(stack_cap * sizeof(du_frame_t));

    for (uint32_t r = 0; r < f->root_count; ++r) {
        uint32_t root_idx = f->roots[r];
        if (root_idx >= f->node_count) {
            continue;
        }
        const cdu_node_t *root = &f->nodes[root_idx];
        if (node_root_stat_failed(root)) {
            continue;
        }
        if (root->flags & CDU_NF_EXCLUDED) {
            continue;
        }

        if (root->kind != CDU_NODE_DIR) {
            uint64_t val = cfg->inodes
                               ? ((root->flags & CDU_NF_DUP_ZERO) ? 0ULL : 1ULL)
                               : node_size(root, cfg->apparent);
            int64_t mt = root->mtime;
            grand = add_sat_u64(grand, val);
            if (!has_mtime || mt > grand_mtime) {
                has_mtime = true;
                grand_mtime = mt;
            }
            if (size_passes(cfg, val)) {
                cdu_forest_build_path(f, root_idx, &pbuf);
                append_du_line(&w.buf, cfg, val, mt, pbuf.data, pbuf.len);
                writer_maybe_flush(&w);
            }
            continue;
        }

        if (stack == nullptr) {
            continue;
        }
        size_t sp = 0;
        stack[sp++] = (du_frame_t){.idx = root_idx, .next_child = root->first_child};

        while (sp > 0) {
            du_frame_t *fr = &stack[sp - 1];
            uint32_t child = fr->next_child;
            // Advance to next live directory child
            while (child != CDU_NO_NODE) {
                const cdu_node_t *cn = &f->nodes[child];
                fr->next_child = cn->next_sibling;
                if (!(cn->flags & CDU_NF_EXCLUDED) && cn->kind == CDU_NODE_DIR) {
                    if (sp == stack_cap) {
                        size_t nc = stack_cap * 2;
                        du_frame_t *ns = realloc(stack, nc * sizeof(du_frame_t));
                        if (ns == nullptr) {
                            break;
                        }
                        stack = ns;
                        stack_cap = nc;
                    }
                    stack[sp++] = (du_frame_t){.idx = child, .next_child = cn->first_child};
                    goto next_iter;
                }
                child = fr->next_child;
            }

            // Post-order visit of directory `idx`
            {
                uint32_t idx = fr->idx;
                sp--;
                const cdu_node_t *nd = &f->nodes[idx];
                bool emit = cfg->summarize ? (idx == root_idx)
                                           : (idx == root_idx || depth_passes(cfg, nd->depth));
                if (!emit) {
                    continue;
                }

                uint64_t shown_val = 0;
                int64_t shown_mt = nd->sub_mtime;
                if (cfg->separate_dirs) {
                    shown_val = cfg->inodes
                                    ? 1ULL
                                    : (cfg->apparent ? nd->apparent_bytes : nd->disk_bytes);
                    shown_mt = nd->mtime;
                    for (uint32_t c = nd->first_child; c != CDU_NO_NODE;
                         c = f->nodes[c].next_sibling) {
                        const cdu_node_t *cn = &f->nodes[c];
                        if ((cn->flags & CDU_NF_EXCLUDED) || cn->kind == CDU_NODE_DIR) {
                            continue;
                        }
                        if (cfg->inodes) {
                            if (!(cn->flags & CDU_NF_DUP_ZERO)) {
                                shown_val = add_sat_u64(shown_val, 1ULL);
                            }
                        } else {
                            shown_val = add_sat_u64(shown_val, node_size(cn, cfg->apparent));
                        }
                        if (cfg->show_time && !(cn->flags & CDU_NF_DUP_ZERO) &&
                            cn->mtime > shown_mt) {
                            shown_mt = cn->mtime;
                        }
                    }
                } else {
                    shown_val = cfg->inodes
                                    ? nd->sub_inodes
                                    : (cfg->apparent ? nd->sub_apparent_bytes : nd->sub_disk_bytes);
                }

                if (size_passes(cfg, shown_val)) {
                    cdu_forest_build_path(f, idx, &pbuf);
                    append_du_line(&w.buf, cfg, shown_val, shown_mt, pbuf.data, pbuf.len);
                    writer_maybe_flush(&w);
                }
            }
        next_iter:;
        }

        // Grand total always covers full subtree (even with -S)
        uint64_t root_tot = cfg->inodes
                                ? root->sub_inodes
                                : (cfg->apparent ? root->sub_apparent_bytes : root->sub_disk_bytes);
        grand = add_sat_u64(grand, root_tot);
        if (!has_mtime || root->sub_mtime > grand_mtime) {
            has_mtime = true;
            grand_mtime = root->sub_mtime;
        }
    }

    if (cfg->total) {
        append_du_line(&w.buf, cfg, grand, has_mtime ? grand_mtime : 0, "total", 5);
    }

    free(stack);
    cdu_buf_destroy(&pbuf);
    return writer_finish(&w);
}

// ---------------------------------------------------------------------------
// Human header & ranked row emission
// ---------------------------------------------------------------------------

static void emit_human_header(cdu_writer_t *w, const cdu_config_t *cfg, const cdu_forest_t *f,
                              uint32_t root_idx) {
    const cdu_node_t *rn = &f->nodes[root_idx];
    uint64_t dsize = node_disk_size(rn);
    uint64_t asize = node_apparent_size(rn);
    uint64_t files = (rn->kind == CDU_NODE_DIR) ? rn->sub_files : 1ULL;
    uint64_t dirs = (rn->kind == CDU_NODE_DIR) ? rn->sub_dirs : 0ULL;

    char dstr[32];
    char astr[32];
    cdu_fmt_size(dstr, sizeof(dstr), dsize, cfg->si, false);
    cdu_fmt_size(astr, sizeof(astr), asize, cfg->si, false);

    (void)cdu_buf_append_str(&w->buf, "cdu: ");
    append_human_sanitized(&w->buf, f->names + rn->name_off, rn->name_len);
    (void)cdu_buf_append_str(&w->buf, "  total=");
    if (cfg->apparent) {
        (void)cdu_buf_append_str(&w->buf, astr);
        (void)cdu_buf_append_str(&w->buf, " (apparent; disk=");
        (void)cdu_buf_append_str(&w->buf, dstr);
    } else {
        (void)cdu_buf_append_str(&w->buf, dstr);
        (void)cdu_buf_append_str(&w->buf, " (disk; apparent=");
        (void)cdu_buf_append_str(&w->buf, astr);
    }
    (void)cdu_buf_append_str(&w->buf, ")  files=");
    (void)cdu_buf_append_u64(&w->buf, files);
    (void)cdu_buf_append_str(&w->buf, " dirs=");
    (void)cdu_buf_append_u64(&w->buf, dirs);
    (void)cdu_buf_append_str(&w->buf, " errors=");
    (void)cdu_buf_append_u64(&w->buf, f->total_errors);
    (void)cdu_buf_append_ch(&w->buf, '\n');
    writer_maybe_flush(w);
}

static void emit_ranked_rows(cdu_writer_t *w, const cdu_config_t *cfg, const cdu_forest_t *f,
                             const uint32_t *ids, size_t count, size_t limit, uint64_t total,
                             cdu_buf_t *pbuf) {
    size_t n = count < limit ? count : limit;
    for (size_t i = 0; i < n; ++i) {
        const cdu_node_t *nd = &f->nodes[ids[i]];
        uint64_t sz = node_size(nd, cfg->apparent);
        append_ranked_prefix(&w->buf, sz, total, cfg->si);
        cdu_forest_build_path(f, ids[i], pbuf);
        append_human_sanitized(&w->buf, pbuf->data, pbuf->len);
        if (nd->kind == CDU_NODE_DIR) {
            (void)cdu_buf_append_str(&w->buf, "/ (");
            (void)cdu_buf_append_u64(&w->buf, node_items(nd));
            (void)cdu_buf_append_ch(&w->buf, ')');
        }
        (void)cdu_buf_append_ch(&w->buf, '\n');
        writer_maybe_flush(w);
    }
}

// ---------------------------------------------------------------------------
// Mode: CDU_MODE_SUMMARY & CDU_MODE_FLAT
// ---------------------------------------------------------------------------

static int report_summary_or_flat(const cdu_config_t *cfg, const cdu_forest_t *f, bool flat) {
    cdu_writer_t w;
    writer_init(&w, STDOUT_FILENO);
    cdu_buf_t pbuf;
    cdu_buf_init(&pbuf);

    size_t limit = effective_top_limit(cfg, 20);

    for (uint32_t r = 0; r < f->root_count; ++r) {
        uint32_t root_idx = f->roots[r];
        if (root_idx >= f->node_count) {
            continue;
        }
        const cdu_node_t *rn = &f->nodes[root_idx];
        if (node_root_stat_failed(rn)) {
            continue;
        }
        if (r > 0) {
            (void)cdu_buf_append_ch(&w.buf, '\n');
        }
        emit_human_header(&w, cfg, f, root_idx);
        uint64_t total = node_size(rn, cfg->apparent);

        if (flat) {
            u32_vec_t all;
            u32_vec_init(&all);
            collect_root_nodes(f, root_idx, cfg, true, true, true, &all);
            sort_node_ids_top(all.data, all.len, limit, f, cfg->sort_key, cfg->apparent);
            if (all.len > 0) {
                (void)cdu_buf_append_str(&w.buf, "\nTop entries:\n");
                emit_ranked_rows(&w, cfg, f, all.data, all.len, limit, total, &pbuf);
            }
            u32_vec_destroy(&all);
        } else {
            u32_vec_t dirs;
            u32_vec_t files;
            u32_vec_t syms;
            u32_vec_init(&dirs);
            u32_vec_init(&files);
            u32_vec_init(&syms);

            collect_root_nodes(f, root_idx, cfg, true, false, false, &dirs);
            sort_node_ids_top(dirs.data, dirs.len, limit, f, cfg->sort_key, cfg->apparent);
            if (dirs.len > 0) {
                (void)cdu_buf_append_str(&w.buf, "\nLargest directories:\n");
                emit_ranked_rows(&w, cfg, f, dirs.data, dirs.len, limit, total, &pbuf);
            }

            u32_vec_t non_dirs;
            u32_vec_init(&non_dirs);
            collect_root_nodes(f, root_idx, cfg, false, true, false, &non_dirs);
            for (size_t i = 0; i < non_dirs.len; ++i) {
                if (f->nodes[non_dirs.data[i]].kind == CDU_NODE_SYMLINK) {
                    (void)u32_vec_push(&syms, non_dirs.data[i]);
                } else {
                    (void)u32_vec_push(&files, non_dirs.data[i]);
                }
            }
            sort_node_ids_top(files.data, files.len, limit, f, cfg->sort_key, cfg->apparent);
            sort_node_ids_top(syms.data, syms.len, limit, f, cfg->sort_key, cfg->apparent);
            if (files.len > 0) {
                (void)cdu_buf_append_str(&w.buf, "\nLargest files:\n");
                emit_ranked_rows(&w, cfg, f, files.data, files.len, limit, total, &pbuf);
            }
            if (syms.len > 0) {
                (void)cdu_buf_append_str(&w.buf, "\nLargest symlinks:\n");
                emit_ranked_rows(&w, cfg, f, syms.data, syms.len, limit, total, &pbuf);
            }

            u32_vec_destroy(&non_dirs);
            u32_vec_destroy(&dirs);
            u32_vec_destroy(&files);
            u32_vec_destroy(&syms);
        }

        if (cfg->by_ext) {
            ext_table_t tab;
            ext_table_init(&tab);
            collect_ext_for_root(f, root_idx, cfg->apparent, &tab);
            sort_ext_table(&tab);
            emit_by_ext_table(&w, cfg, &tab, total, limit);
            ext_table_destroy(&tab);
        }
    }

    cdu_buf_destroy(&pbuf);
    return writer_finish(&w);
}

// ---------------------------------------------------------------------------
// Mode: CDU_MODE_BY_EXT
// ---------------------------------------------------------------------------

static int report_by_ext(const cdu_config_t *cfg, const cdu_forest_t *f) {
    cdu_writer_t w;
    writer_init(&w, STDOUT_FILENO);
    size_t limit = effective_top_limit(cfg, 20);

    for (uint32_t r = 0; r < f->root_count; ++r) {
        uint32_t root_idx = f->roots[r];
        if (root_idx >= f->node_count) {
            continue;
        }
        const cdu_node_t *rn = &f->nodes[root_idx];
        if (node_root_stat_failed(rn)) {
            continue;
        }
        if (r > 0) {
            (void)cdu_buf_append_ch(&w.buf, '\n');
        }
        emit_human_header(&w, cfg, f, root_idx);
        uint64_t total = node_size(rn, cfg->apparent);

        ext_table_t tab;
        ext_table_init(&tab);
        collect_ext_for_root(f, root_idx, cfg->apparent, &tab);
        sort_ext_table(&tab);
        emit_by_ext_table(&w, cfg, &tab, total, limit);
        ext_table_destroy(&tab);
    }

    return writer_finish(&w);
}

// ---------------------------------------------------------------------------
// Mode: CDU_MODE_TREE (Unicode box-drawing + subcell horizontal bar graph)
// ---------------------------------------------------------------------------

typedef struct {
    uint32_t idx;
    uint32_t depth;
    bool is_last;
} tree_frame_t;

static int report_tree(const cdu_config_t *cfg, const cdu_forest_t *f) {
    cdu_writer_t w;
    writer_init(&w, STDOUT_FILENO);

    size_t limit = effective_top_limit(cfg, SIZE_MAX);
    size_t frame_cap = 256;
    tree_frame_t *stack = malloc(frame_cap * sizeof(tree_frame_t));
    size_t anc_cap = 256;
    bool *anc_cont = calloc(anc_cap, sizeof(bool));
    u32_vec_t kids;
    u32_vec_init(&kids);

    for (uint32_t r = 0; r < f->root_count; ++r) {
        uint32_t root_idx = f->roots[r];
        if (root_idx >= f->node_count) {
            continue;
        }
        const cdu_node_t *rn = &f->nodes[root_idx];
        if (node_root_stat_failed(rn)) {
            continue;
        }
        if (r > 0) {
            (void)cdu_buf_append_ch(&w.buf, '\n');
        }
        emit_human_header(&w, cfg, f, root_idx);
        (void)cdu_buf_append_ch(&w.buf, '\n');

        uint64_t total = node_size(rn, cfg->apparent);
        size_t shown = 0;

        if (stack != nullptr && anc_cont != nullptr) {
            size_t sp = 0;
            stack[sp++] = (tree_frame_t){.idx = root_idx, .depth = 0, .is_last = true};

            while (sp > 0 && shown < limit) {
                tree_frame_t fr = stack[--sp];
                const cdu_node_t *nd = &f->nodes[fr.idx];
                if (nd->flags & CDU_NF_EXCLUDED) {
                    continue;
                }
                uint64_t sz = node_size(nd, cfg->apparent);
                // Always keep root visible even if filtered by --min-bytes / -t
                if (fr.depth > 0 && !size_passes(cfg, sz)) {
                    continue;
                }

                if (fr.depth >= anc_cap) {
                    size_t nc = (size_t)fr.depth + 64;
                    bool *na = realloc(anc_cont, nc * sizeof(bool));
                    if (na != nullptr) {
                        memset(na + anc_cap, 0, (nc - anc_cap) * sizeof(bool));
                        anc_cont = na;
                        anc_cap = nc;
                    }
                }
                if (fr.depth > 0 && fr.depth < anc_cap) {
                    anc_cont[fr.depth - 1] = !fr.is_last;
                }

                append_ranked_prefix(&w.buf, sz, total, cfg->si);
                if (fr.depth > 0) {
                    for (uint32_t d = 0; d + 1 < fr.depth; ++d) {
                        bool cont = (d < anc_cap) && anc_cont[d];
                        (void)cdu_buf_append_str(&w.buf, cont ? "\xE2\x94\x82   " : "    ");
                    }
                    (void)cdu_buf_append_str(&w.buf, fr.is_last ? "\xE2\x94\x94\xE2\x94\x80\xE2\x94\x80 "
                                                                : "\xE2\x94\x9C\xE2\x94\x80\xE2\x94\x80 ");
                }

                append_human_sanitized(&w.buf, f->names + nd->name_off, nd->name_len);
                if (fr.depth > 0 && nd->kind == CDU_NODE_DIR) {
                    (void)cdu_buf_append_ch(&w.buf, '/');
                }
                (void)cdu_buf_append_ch(&w.buf, '\n');
                writer_maybe_flush(&w);
                shown++;

                if (nd->kind == CDU_NODE_DIR && depth_passes(cfg, fr.depth + 1)) {
                    kids.len = 0;
                    for (uint32_t c = nd->first_child; c != CDU_NO_NODE;
                         c = f->nodes[c].next_sibling) {
                        const cdu_node_t *cn = &f->nodes[c];
                        if (cn->flags & CDU_NF_EXCLUDED) {
                            continue;
                        }
                        if (!size_passes(cfg, node_size(cn, cfg->apparent))) {
                            continue;
                        }
                        (void)u32_vec_push(&kids, c);
                    }
                    if (kids.len > 1) {
                        sort_node_ids(kids.data, kids.len, f, cfg->sort_key, cfg->apparent);
                    }
                    if (sp + kids.len > frame_cap) {
                        size_t nc = frame_cap * 2;
                        while (nc < sp + kids.len) {
                            nc *= 2;
                        }
                        tree_frame_t *ns = realloc(stack, nc * sizeof(tree_frame_t));
                        if (ns != nullptr) {
                            stack = ns;
                            frame_cap = nc;
                        }
                    }
                    if (sp + kids.len <= frame_cap) {
                        for (size_t k = kids.len; k > 0; --k) {
                            stack[sp++] = (tree_frame_t){
                                .idx = kids.data[k - 1],
                                .depth = fr.depth + 1,
                                .is_last = (k == kids.len),
                            };
                        }
                    }
                }
            }
        }

        if (cfg->by_ext) {
            ext_table_t tab;
            ext_table_init(&tab);
            collect_ext_for_root(f, root_idx, cfg->apparent, &tab);
            sort_ext_table(&tab);
            emit_by_ext_table(&w, cfg, &tab, total, effective_top_limit(cfg, 20));
            ext_table_destroy(&tab);
        }
    }

    u32_vec_destroy(&kids);
    free(anc_cont);
    free(stack);
    return writer_finish(&w);
}

// ---------------------------------------------------------------------------
// Mode: CDU_MODE_PATHS_ONLY (and -0 / --print0)
// ---------------------------------------------------------------------------

static int report_paths_only(const cdu_config_t *cfg, const cdu_forest_t *f) {
    cdu_writer_t w;
    writer_init(&w, STDOUT_FILENO);
    cdu_buf_t pbuf;
    cdu_buf_init(&pbuf);

    size_t limit = effective_top_limit(cfg, SIZE_MAX);
    char delim = cfg->print0 ? '\0' : '\n';

    u32_vec_t all;
    u32_vec_init(&all);
    for (uint32_t r = 0; r < f->root_count; ++r) {
        uint32_t root_idx = f->roots[r];
        if (root_idx >= f->node_count || node_root_stat_failed(&f->nodes[root_idx])) {
            continue;
        }
        collect_root_nodes(f, root_idx, cfg, true, true, true, &all);
    }

    sort_node_ids_top(all.data, all.len, limit, f, cfg->sort_key, cfg->apparent);
    size_t take = all.len < limit ? all.len : limit;
    for (size_t i = 0; i < take; ++i) {
        cdu_forest_build_path(f, all.data[i], &pbuf);
        (void)cdu_buf_append(&w.buf, pbuf.data, pbuf.len);
        (void)cdu_buf_append_ch(&w.buf, delim);
        writer_maybe_flush(&w);
    }

    u32_vec_destroy(&all);
    cdu_buf_destroy(&pbuf);
    return writer_finish(&w);
}

// ---------------------------------------------------------------------------
// Mode: CDU_MODE_JSON (strict single compact RFC 8259 UTF-8 document)
// ---------------------------------------------------------------------------

static const char *node_kind_str(cdu_node_kind_t k) {
    switch (k) {
    case CDU_NODE_FILE:
        return "file";
    case CDU_NODE_DIR:
        return "dir";
    case CDU_NODE_SYMLINK:
        return "symlink";
    case CDU_NODE_OTHER:
    default:
        return "other";
    }
}

static int report_json(const cdu_config_t *cfg, const cdu_forest_t *f) {
    cdu_writer_t w;
    writer_init(&w, STDOUT_FILENO);

    const char *fallback_root = (cfg->path_count > 0 && cfg->paths[0] != nullptr) ? cfg->paths[0]
                                                                                  : ".";
    // Fatal root error case: emit ONE valid JSON document with "error" and zero counts
    if (f->root_count == 0 ||
        (f->root_count == 1 && f->roots[0] < f->node_count &&
         node_root_stat_failed(&f->nodes[f->roots[0]]))) {
        const char *rraw = fallback_root;
        size_t rlen = strlen(rraw);
        int err_code = EIO;
        if (f->root_count == 1 && f->roots[0] < f->node_count) {
            const cdu_node_t *rn = &f->nodes[f->roots[0]];
            rraw = f->names + rn->name_off;
            rlen = rn->name_len;
            if (rn->err_no != 0) {
                err_code = rn->err_no;
            }
        }
        const char *errmsg = strerror(err_code);
        if (errmsg == nullptr) {
            errmsg = "cannot open root";
        }
        (void)cdu_buf_append_str(&w.buf, "{\"root\":");
        append_json_utf8_str(&w.buf, rraw, rlen);
        append_raw_hex_if_non_utf8(&w.buf, "root_raw_hex", rraw, rlen);
        (void)cdu_buf_append_str(&w.buf, ",\"error\":");
        append_json_utf8_str(&w.buf, errmsg, strlen(errmsg));
        (void)cdu_buf_append_str(&w.buf,
                                 ",\"disk_bytes\":0,\"apparent_bytes\":0,\"files\":0,\"dirs\":0,"
                                 "\"errors\":1,\"total_entries\":0,\"truncated\":false,"
                                 "\"entries\":[]");
        if (cfg->by_ext) {
            (void)cdu_buf_append_str(&w.buf, ",\"by_ext\":[]");
        }
        (void)cdu_buf_append_str(&w.buf, "}\n");
        return writer_finish(&w);
    }

    // Aggregate top-level metadata across roots (usually 1 root)
    uint64_t total_disk = 0;
    uint64_t total_apparent = 0;
    uint64_t total_files = 0;
    uint64_t total_dirs = 0;

    u32_vec_t all;
    u32_vec_init(&all);

    for (uint32_t r = 0; r < f->root_count; ++r) {
        uint32_t ridx = f->roots[r];
        if (ridx >= f->node_count) {
            continue;
        }
        const cdu_node_t *rn = &f->nodes[ridx];
        if (node_root_stat_failed(rn)) {
            continue;
        }
        total_disk = add_sat_u64(total_disk, node_disk_size(rn));
        total_apparent = add_sat_u64(total_apparent, node_apparent_size(rn));
        if (rn->kind == CDU_NODE_DIR) {
            total_files = add_sat_u64(total_files, rn->sub_files);
            total_dirs = add_sat_u64(total_dirs, rn->sub_dirs);
        } else {
            total_files = add_sat_u64(total_files, 1ULL);
        }
        collect_root_nodes(f, ridx, cfg, true, true, false, &all);
    }

    size_t limit = effective_top_limit(cfg, cfg->tree ? SIZE_MAX : 20);
    if (limit > 0) {
        sort_node_ids_top(all.data, all.len, limit, f, cfg->sort_key, cfg->apparent);
    }

    uint64_t total_entries = add_sat_u64((uint64_t)all.len, f->summary_extra_file_rows);
    size_t emit_count = all.len < limit ? all.len : limit;
    bool truncated = total_entries > (uint64_t)emit_count;

    const char *rraw = fallback_root;
    size_t rlen = strlen(rraw);
    if (f->root_count > 0 && f->roots[0] < f->node_count) {
        const cdu_node_t *first_root = &f->nodes[f->roots[0]];
        rraw = f->names + first_root->name_off;
        rlen = first_root->name_len;
    }

    (void)cdu_buf_append_str(&w.buf, "{\"root\":");
    append_json_utf8_str(&w.buf, rraw, rlen);
    append_raw_hex_if_non_utf8(&w.buf, "root_raw_hex", rraw, rlen);
    (void)cdu_buf_append_str(&w.buf, ",\"disk_bytes\":");
    (void)cdu_buf_append_u64(&w.buf, total_disk);
    (void)cdu_buf_append_str(&w.buf, ",\"apparent_bytes\":");
    (void)cdu_buf_append_u64(&w.buf, total_apparent);
    (void)cdu_buf_append_str(&w.buf, ",\"files\":");
    (void)cdu_buf_append_u64(&w.buf, total_files);
    (void)cdu_buf_append_str(&w.buf, ",\"dirs\":");
    (void)cdu_buf_append_u64(&w.buf, total_dirs);
    (void)cdu_buf_append_str(&w.buf, ",\"errors\":");
    (void)cdu_buf_append_u64(&w.buf, f->total_errors);
    (void)cdu_buf_append_str(&w.buf, ",\"total_entries\":");
    (void)cdu_buf_append_u64(&w.buf, (uint64_t)total_entries);
    (void)cdu_buf_append_str(&w.buf, truncated ? ",\"truncated\":true,\"entries\":["
                                               : ",\"truncated\":false,\"entries\":[");

    cdu_buf_t pbuf;
    cdu_buf_init(&pbuf);
    for (size_t i = 0; i < emit_count; ++i) {
        if (i > 0) {
            (void)cdu_buf_append_ch(&w.buf, ',');
        }
        uint32_t idx = all.data[i];
        const cdu_node_t *nd = &f->nodes[idx];
        const char *nraw = f->names + nd->name_off;
        size_t nlen = nd->name_len;
        cdu_forest_build_path(f, idx, &pbuf);

        (void)cdu_buf_append_str(&w.buf, "{\"name\":");
        append_json_utf8_str(&w.buf, nraw, nlen);
        append_raw_hex_if_non_utf8(&w.buf, "name_raw_hex", nraw, nlen);
        (void)cdu_buf_append_str(&w.buf, ",\"path\":");
        append_json_utf8_str(&w.buf, pbuf.data, pbuf.len);
        append_raw_hex_if_non_utf8(&w.buf, "path_raw_hex", pbuf.data, pbuf.len);
        (void)cdu_buf_append_str(&w.buf, ",\"kind\":\"");
        (void)cdu_buf_append_str(&w.buf, node_kind_str(nd->kind));
        (void)cdu_buf_append_str(&w.buf, "\",\"disk_bytes\":");
        (void)cdu_buf_append_u64(&w.buf, node_disk_size(nd));
        (void)cdu_buf_append_str(&w.buf, ",\"apparent_bytes\":");
        (void)cdu_buf_append_u64(&w.buf, node_apparent_size(nd));
        (void)cdu_buf_append_str(&w.buf, ",\"files\":");
        (void)cdu_buf_append_u64(&w.buf, nd->kind == CDU_NODE_DIR ? nd->sub_files : 1ULL);
        (void)cdu_buf_append_str(&w.buf, ",\"dirs\":");
        (void)cdu_buf_append_u64(&w.buf, nd->kind == CDU_NODE_DIR ? nd->sub_dirs : 0ULL);
        (void)cdu_buf_append_ch(&w.buf, '}');
        writer_maybe_flush(&w);
    }
    (void)cdu_buf_append_ch(&w.buf, ']');
    cdu_buf_destroy(&pbuf);
    u32_vec_destroy(&all);

    if (cfg->by_ext) {
        ext_table_t tab;
        ext_table_init(&tab);
        for (uint32_t r = 0; r < f->root_count; ++r) {
            collect_ext_for_root(f, f->roots[r], cfg->apparent, &tab);
        }
        sort_ext_table(&tab);
        (void)cdu_buf_append_str(&w.buf, ",\"by_ext\":[");
        size_t emitted = 0;
        for (size_t i = 0; i < tab.count; ++i) {
            const ext_entry_t *e = &tab.entries[i];
            if (!size_passes(cfg, e->bytes)) {
                continue;
            }
            if (emitted > 0) {
                (void)cdu_buf_append_ch(&w.buf, ',');
            }
            (void)cdu_buf_append_str(&w.buf, "{\"ext\":");
            append_json_utf8_str(&w.buf, tab.arena.data + e->ext_off, e->ext_len);
            (void)cdu_buf_append_str(&w.buf, ",\"bytes\":");
            (void)cdu_buf_append_u64(&w.buf, e->bytes);
            (void)cdu_buf_append_str(&w.buf, ",\"count\":");
            (void)cdu_buf_append_u64(&w.buf, e->count);
            (void)cdu_buf_append_ch(&w.buf, '}');
            writer_maybe_flush(&w);
            emitted++;
            if (emitted >= limit) {
                break;
            }
        }
        (void)cdu_buf_append_ch(&w.buf, ']');
        ext_table_destroy(&tab);
    }

    (void)cdu_buf_append_str(&w.buf, "}\n");
    return writer_finish(&w);
}

// ---------------------------------------------------------------------------
// Forest report dispatcher (`cdu_report_forest`)
// ---------------------------------------------------------------------------

int cdu_report_forest(const cdu_config_t *cfg, const cdu_forest_t *f) {
    switch (cfg->mode) {
    case CDU_MODE_DU_LINES:
        return report_du_lines(cfg, f);
    case CDU_MODE_FLAT:
        return report_summary_or_flat(cfg, f, true);
    case CDU_MODE_TREE:
        return report_tree(cfg, f);
    case CDU_MODE_BY_EXT:
        return report_by_ext(cfg, f);
    case CDU_MODE_PATHS_ONLY:
        return report_paths_only(cfg, f);
    case CDU_MODE_JSON:
        return report_json(cfg, f);
    case CDU_MODE_SUMMARY:
    case CDU_MODE_AUTO:
    case CDU_MODE_TUI:
    case CDU_MODE_EXPORT_NCDU:
    default:
        return report_summary_or_flat(cfg, f, false);
    }
}
