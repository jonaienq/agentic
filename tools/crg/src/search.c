#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include "search.h"

#include "decompress.h"
#include "simd.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <pthread/qos.h>
#include <sys/sysctl.h>
#endif

constexpr size_t CRG_READ_INIT_CAP = 65536;                 // 64 KiB zero-fstat fast read buffer
constexpr size_t CRG_READ_MAX_PERSISTENT_CAP = 256 * 1024;  // 256 KiB cap on persistent worker read_buf
constexpr size_t CRG_MMAP_THRESHOLD = 256 * 1024;           // 256 KiB auto-mmap threshold
constexpr size_t CRG_HUGE_FILE_THRESHOLD = 4 * 1024 * 1024; // 4 MiB parallel single-file threshold
constexpr size_t CRG_HUGE_CHUNK_TARGET = 2 * 1024 * 1024;   // 2 MiB target chunk size for thread scaling
constexpr size_t CRG_HUGE_SLICE_SIZE = 128 * 1024;          // 128 KiB ordered sub-slice size
constexpr size_t CRG_HUGE_PREAD_BUF = 160 * 1024;           // 160 KiB per-thread pread buffer (128 KiB + 32 KiB tail)
constexpr uint32_t CRG_HUGE_RING_SLOTS = 16;                // bounded ordered output ring slots (power of 2)
constexpr size_t CRG_HUGE_SLOT_MAX_CAP = 256 * 1024;        // cap persistent per-slot output buffer RSS
constexpr uint32_t CRG_HUGE_MAX_THREADS = 12;               // max threads for parallel single-file (optimal BW/RSS)
constexpr size_t CRG_BINARY_CHECK_LEN = 8192;              // 8 KiB SIMD NUL scan prefix (fast skip)
constexpr size_t CRG_BINARY_CHUNK_SIZE = 65536;            // 64 KiB chunk matching ripgrep buffer
constexpr size_t CRG_STREAM_FLUSH_SIZE = 4 * 1024 * 1024;  // 4 MiB streaming threshold for pipes

// -----------------------------------------------------------------------------
// Worker lifecycle & reusable page-aligned read buffer
// -----------------------------------------------------------------------------

bool crg_search_worker_init(crg_search_worker_t *sw, const crg_pattern_t *pat) {
    sw->read_buf = nullptr;
    sw->read_cap = 0;
    crg_buf_init(&sw->out_buf);
    crg_buf_init(&sw->batch_out);
    crg_buf_init(&sw->repl_buf);
    sw->pat_scratch = (pat != nullptr) ? crg_pat_scratch_new(pat) : nullptr;
    sw->use_batch_out = false;
    return true;
}

void crg_search_worker_destroy(crg_search_worker_t *sw) {
    free(sw->read_buf);
    sw->read_buf = nullptr;
    sw->read_cap = 0;
    crg_buf_destroy(&sw->out_buf);
    crg_buf_destroy(&sw->batch_out);
    crg_buf_destroy(&sw->repl_buf);
    if (sw->pat_scratch != nullptr) {
        crg_pat_scratch_free(sw->pat_scratch);
        sw->pat_scratch = nullptr;
    }
    sw->use_batch_out = false;
}

void crg_search_worker_flush(crg_search_worker_t *sw, crg_output_t *out) {
    if (sw == nullptr || out == nullptr) {
        return;
    }
    crg_output_flush_buf(out, &sw->batch_out, false);
}

CRG_INLINE void emit_path_line_batched(crg_search_worker_t *sw, const crg_config_t *cfg,
                                       crg_output_t *out, const char *display_path,
                                       size_t display_len) {
    if (sw->use_batch_out) {
        crg_fmt_path_line(&sw->batch_out, cfg, display_path, display_len);
        if (CRG_UNLIKELY(sw->batch_out.len >= CRG_BATCH_OUT_THRESHOLD)) {
            crg_output_flush_buf(out, &sw->batch_out, false);
        }
    } else {
        crg_buf_reset(&sw->out_buf);
        crg_fmt_path_line(&sw->out_buf, cfg, display_path, display_len);
        crg_output_flush_file(out, sw->out_buf.data, sw->out_buf.len, false);
    }
}

CRG_INLINE void emit_count_line_batched(crg_search_worker_t *sw, const crg_config_t *cfg,
                                        crg_output_t *out, const char *display_path,
                                        size_t display_len, uint64_t count) {
    if (sw->use_batch_out) {
        crg_fmt_count_line(&sw->batch_out, cfg, display_path, display_len, count);
        if (CRG_UNLIKELY(sw->batch_out.len >= CRG_BATCH_OUT_THRESHOLD)) {
            crg_output_flush_buf(out, &sw->batch_out, false);
        }
    } else {
        crg_buf_reset(&sw->out_buf);
        crg_fmt_count_line(&sw->out_buf, cfg, display_path, display_len, count);
        crg_output_flush_file(out, sw->out_buf.data, sw->out_buf.len, false);
    }
}

CRG_COLD static bool grow_read_buf_slow(crg_search_worker_t *sw, size_t need, size_t keep_len) {
    size_t cap = (sw->read_cap == 0) ? CRG_READ_INIT_CAP : sw->read_cap;
    while (cap < need) {
        if (ckd_mul(&cap, cap, (size_t)2)) {
            cap = need;
            break;
        }
    }
    size_t rem = cap & (size_t)(CRG_PAGE_SIZE - 1);
    if (rem != 0) {
        size_t add = (size_t)CRG_PAGE_SIZE - rem;
        (void)ckd_add(&cap, cap, add);
    }
    void *ptr = nullptr;
    if (posix_memalign(&ptr, CRG_PAGE_SIZE, cap) != 0 || ptr == nullptr) {
        return false;
    }
    if (keep_len > 0 && sw->read_buf != nullptr) {
        memcpy(ptr, sw->read_buf, keep_len);
    }
    free(sw->read_buf);
    sw->read_buf = (char *)ptr;
    sw->read_cap = cap;
    return true;
}

CRG_INLINE bool ensure_read_buf(crg_search_worker_t *sw, size_t need, size_t keep_len) {
    if (CRG_LIKELY(sw->read_buf != nullptr && sw->read_cap >= need)) {
        return true;
    }
    return grow_read_buf_slow(sw, need, keep_len);
}

// -----------------------------------------------------------------------------
// Binary file notice formatting & early binary handling
// -----------------------------------------------------------------------------

static void append_binary_notice_line(crg_buf_t *b, const crg_config_t *cfg,
                                      const char *display_path, size_t display_len, size_t nul_off,
                                      bool is_warning_after_match, bool heading_already_emitted) {
    bool is_heading = cfg->heading && cfg->show_filename && !cfg->json_output;
    if (is_heading) {
        if (!heading_already_emitted) {
            crg_fmt_file_heading(b, cfg, display_path, display_len);
        }
    } else if (cfg->show_filename && display_path != nullptr && display_len > 0) {
        crg_buf_append_path(b, cfg, display_path, display_len);
        (void)crg_buf_append(b, ": ", 2);
    }
    if (is_warning_after_match) {
        static constexpr char wmsg[] =
            "WARNING: stopped searching binary file after match (found \"\\0\" byte around offset ";
        (void)crg_buf_append(b, wmsg, sizeof(wmsg) - 1);
    } else {
        static constexpr char bmsg[] = "binary file matches (found \"\\0\" byte around offset ";
        (void)crg_buf_append(b, bmsg, sizeof(bmsg) - 1);
    }
    (void)crg_buf_append_u64(b, (uint64_t)nul_off);
    (void)crg_buf_append(b, ")\n", 2);
}

static void emit_binary_match_notice(crg_search_worker_t *sw, const crg_config_t *cfg,
                                     crg_output_t *out, const char *display_path,
                                     size_t display_len, size_t nul_off) {
    crg_buf_reset(&sw->out_buf);
    bool is_heading = cfg->heading && cfg->show_filename && !cfg->json_output;
    append_binary_notice_line(&sw->out_buf, cfg, display_path, display_len, nul_off, false, false);
    crg_output_flush_file(out, sw->out_buf.data, sw->out_buf.len, is_heading);
}

static size_t compute_binary_safe_prefix(const char *buf, size_t nul_off) {
    size_t c_end = 0;
    while (c_end + CRG_BINARY_CHUNK_SIZE <= nul_off) {
        const char *lnl = crg_simd_memrchr(buf + c_end, '\n', CRG_BINARY_CHUNK_SIZE);
        if (lnl != nullptr) {
            c_end = (size_t)(lnl - buf) + 1;
        } else {
            c_end += CRG_BINARY_CHUNK_SIZE;
        }
    }
    return c_end;
}

static bool handle_binary_buffer_from_start(const crg_config_t *cfg, const crg_pattern_t *pat,
                                            crg_output_t *out, crg_search_worker_t *sw,
                                            const char *buf, size_t len, const char *display_path,
                                            size_t display_len, bool is_explicit, size_t nul_off,
                                            bool track_stats, _Atomic uint8_t *stop_flag) {
    if (cfg->binary_mode == CRG_BINARY_AUTO && !is_explicit) {
        // Silently skip binary files during recursive traversal (matches rg)
        return true;
    }

    bool effective_count_matches = cfg->count_matches || (cfg->count_only && cfg->only_matching);

    bool and_ok = (crg_pattern_and_count(pat) == 0) ||
                  crg_pattern_and_check(pat, sw->pat_scratch, buf, len, cfg->crlf);

    if (cfg->count_only || effective_count_matches) {
        // Count matches in explicit/--binary file (treating '\0' and '\n' as line breaks)
        uint64_t matched_lines = 0;
        uint64_t total_matches = 0;
        size_t pos = and_ok ? 0 : len;
        while (pos < len) {
            const char *sep = crg_simd_memchr2(buf + pos, '\n', '\0', len - pos);
            size_t raw_end = (sep != nullptr) ? (size_t)(sep - buf) : len;
            size_t next_pos = (sep != nullptr) ? (raw_end + 1) : len;
            size_t llen = raw_end - pos;
            if (llen > 0 && buf[pos + llen - 1] == '\r') {
                llen--;
            }
            crg_match_span_t sp;
            bool m = crg_pattern_find_in_line_ex(pat, sw->pat_scratch, buf + pos, llen, 0,
                                                 cfg->crlf, false, &sp);
            bool is_m = cfg->invert_match ? !m : m;
            if (is_m) {
                matched_lines++;
                if (effective_count_matches && !cfg->invert_match) {
                    total_matches++;
                    size_t nf = (sp.end > sp.start) ? sp.end : (sp.end + 1);
                    while (nf <= llen &&
                           crg_pattern_find_in_line_ex(pat, sw->pat_scratch, buf + pos, llen, nf,
                                                       cfg->crlf, false, &sp)) {
                        total_matches++;
                        nf = (sp.end > sp.start) ? sp.end : (sp.end + 1);
                    }
                } else {
                    total_matches++;
                }
                if (cfg->max_count > 0 && matched_lines >= cfg->max_count) {
                    break;
                }
            }
            pos = next_pos;
        }
        if (track_stats) {
            atomic_fetch_add_explicit(&out->searched_bytes, (uint64_t)len, memory_order_relaxed);
        }
        if (matched_lines > 0) {
            atomic_store_explicit(&out->found_any, 1, memory_order_relaxed);
            if (track_stats) {
                atomic_fetch_add_explicit(&out->matched_files, 1, memory_order_relaxed);
                atomic_fetch_add_explicit(&out->matched_lines, matched_lines, memory_order_relaxed);
                atomic_fetch_add_explicit(&out->total_matches, total_matches, memory_order_relaxed);
            }
            if (!cfg->quiet) {
                uint64_t c = effective_count_matches ? total_matches : matched_lines;
                emit_count_line_batched(sw, cfg, out, display_path, display_len, c);
            }
        } else if (cfg->include_zero && !cfg->quiet) {
            emit_count_line_batched(sw, cfg, out, display_path, display_len, 0);
        }
        return true;
    }

    // Explicit binary file (AUTO) or --binary mode: check whether a match exists
    crg_match_span_t sp;
    bool has_match =
        and_ok && crg_pattern_find_next_ex(pat, sw->pat_scratch, buf, len, 0, cfg->crlf, false,
                                           &sp);
    if (cfg->invert_match && and_ok) {
        has_match = !has_match;
    }

    if (track_stats) {
        atomic_fetch_add_explicit(&out->searched_bytes, (uint64_t)len, memory_order_relaxed);
    }

    if (has_match) {
        if (!cfg->files_without_match) {
            atomic_store_explicit(&out->found_any, 1, memory_order_relaxed);
        }
        if (track_stats) {
            atomic_fetch_add_explicit(&out->matched_files, 1, memory_order_relaxed);
        }
        if (cfg->quiet && !cfg->files_without_match) {
            if (!cfg->stats) {
                atomic_store_explicit(stop_flag, 1, memory_order_relaxed);
            }
        } else if (cfg->files_with_matches) {
            emit_path_line_batched(sw, cfg, out, display_path, display_len);
        } else if (!cfg->files_without_match) {
            if (cfg->json_output) {
                crg_buf_reset(&sw->out_buf);
                crg_fmt_json_begin(&sw->out_buf, cfg, display_path, display_len);
                uint64_t bp = (uint64_t)sw->out_buf.len;
                atomic_fetch_add_explicit(&out->bytes_printed, bp, memory_order_relaxed);
                crg_fmt_json_end_ex(&sw->out_buf, cfg, display_path, display_len, true,
                                    (uint64_t)nul_off, 0, 0, (uint64_t)len, bp);
                crg_output_flush_file(out, sw->out_buf.data, sw->out_buf.len, false);
            } else {
                emit_binary_match_notice(sw, cfg, out, display_path, display_len, nul_off);
            }
        }
    } else if (cfg->files_without_match) {
        atomic_store_explicit(&out->found_any, 1, memory_order_relaxed);
        if (cfg->quiet) {
            if (!cfg->stats) {
                atomic_store_explicit(stop_flag, 1, memory_order_relaxed);
            }
        } else {
            emit_path_line_batched(sw, cfg, out, display_path, display_len);
        }
    }
    return true;
}

// -----------------------------------------------------------------------------
// Context emission & matched-line formatting helpers
// -----------------------------------------------------------------------------

typedef struct {
    bool emit_lines;
    bool emit_heading;
    bool heading_emitted;
    bool has_emitted_any;
    bool has_context;
    size_t last_emitted_end; // byte offset right after delimiter of last emitted line
    size_t after_pos;        // byte offset where pending after-context starts
    uint64_t after_line_no;  // 1-based line number of line at after_pos
    uint32_t pending_after;  // remaining after-context lines to emit
    uint64_t base_byte_off;
    const char *display_path;
    size_t display_len;
    size_t repl_len;
    uint8_t line_delim;
} crg_emit_state_t;

CRG_INLINE void ensure_file_header(crg_emit_state_t *st, crg_search_worker_t *sw,
                                   const crg_config_t *cfg) {
    if (CRG_UNLIKELY(!st->heading_emitted)) {
        st->heading_emitted = true;
        if (cfg->json_output) {
            crg_fmt_json_begin(&sw->out_buf, cfg, st->display_path, st->display_len);
        } else if (st->emit_heading) {
            crg_fmt_file_heading(&sw->out_buf, cfg, st->display_path, st->display_len);
        }
    }
}

static void flush_after_context(crg_emit_state_t *st, crg_search_worker_t *sw,
                                const crg_config_t *cfg, const char *buf, size_t len,
                                size_t stop_before) {
    if (st->pending_after == 0) {
        return;
    }
    size_t pos = st->after_pos;
    uint64_t line_no = st->after_line_no;
    while (st->pending_after > 0 && pos < stop_before && pos < len) {
        const char *nl = crg_simd_memchr(buf + pos, st->line_delim, len - pos);
        size_t raw_end = (nl != nullptr) ? (size_t)(nl - buf) : len;
        size_t next_pos = (nl != nullptr) ? (raw_end + 1) : len;
        size_t line_len = raw_end - pos;
        if (!cfg->null_data && line_len > 0 && buf[pos + line_len - 1] == '\r') {
            line_len--;
        }
        if (st->emit_lines) {
            ensure_file_header(st, sw, cfg);
            if (cfg->json_output) {
                crg_fmt_json_context(&sw->out_buf, cfg, st->display_path, st->display_len, line_no,
                                     st->base_byte_off + (uint64_t)pos, buf + pos, next_pos - pos);
            } else {
                crg_fmt_context_line(&sw->out_buf, cfg, st->display_path, st->display_len, line_no,
                                     st->base_byte_off + (uint64_t)pos, buf + pos, line_len);
            }
        }
        st->last_emitted_end = next_pos;
        st->has_emitted_any = true;
        pos = next_pos;
        line_no++;
        st->pending_after--;
    }
    st->after_pos = pos;
    st->after_line_no = line_no;
    if (pos >= stop_before) {
        st->pending_after = 0;
    }
}

static void emit_before_context_and_sep(crg_emit_state_t *st, crg_search_worker_t *sw,
                                        const crg_config_t *cfg, const char *buf, size_t line_start,
                                        uint64_t cur_line_no) {
    if (!st->emit_lines) {
        return;
    }

    size_t ctx_start = line_start;
    uint64_t ctx_lines = 0;
    size_t floor_pos = st->has_emitted_any ? st->last_emitted_end : 0;

    if (cfg->before_ctx > 0 && line_start > floor_pos) {
        size_t scan = line_start;
        while (ctx_lines < cfg->before_ctx && scan > floor_pos) {
            size_t search_end = (scan > floor_pos) ? (scan - 1) : floor_pos;
            if (search_end <= floor_pos) {
                scan = floor_pos;
                ctx_lines++;
                break;
            }
            const char *prev_nl =
                crg_simd_memrchr(buf + floor_pos, st->line_delim, search_end - floor_pos);
            if (prev_nl != nullptr) {
                scan = (size_t)(prev_nl - buf) + 1;
            } else {
                scan = floor_pos;
            }
            ctx_lines++;
        }
        ctx_start = scan;
    }

    if (st->has_emitted_any && st->has_context && !cfg->json_output &&
        !cfg->no_context_separator && ctx_start > st->last_emitted_end) {
        const char *sep = (cfg->context_separator != nullptr) ? cfg->context_separator : "--";
        size_t sep_len = strlen(sep);
        if (sep_len > 0) {
            (void)crg_buf_append(&sw->out_buf, sep, sep_len);
        }
        (void)crg_buf_append_ch(&sw->out_buf, '\n');
    }

    ensure_file_header(st, sw, cfg);

    if (ctx_start < line_start) {
        size_t pos = ctx_start;
        uint64_t lno = (cur_line_no > ctx_lines) ? (cur_line_no - ctx_lines) : 1;
        while (pos < line_start) {
            const char *nl = crg_simd_memchr(buf + pos, st->line_delim, line_start - pos);
            size_t raw_end = (nl != nullptr) ? (size_t)(nl - buf) : line_start;
            size_t next_pos = (nl != nullptr) ? (raw_end + 1) : line_start;
            size_t llen = raw_end - pos;
            if (!cfg->null_data && llen > 0 && buf[pos + llen - 1] == '\r') {
                llen--;
            }
            if (cfg->json_output) {
                crg_fmt_json_context(&sw->out_buf, cfg, st->display_path, st->display_len, lno,
                                     st->base_byte_off + (uint64_t)pos, buf + pos, next_pos - pos);
            } else {
                crg_fmt_context_line(&sw->out_buf, cfg, st->display_path, st->display_len, lno,
                                     st->base_byte_off + (uint64_t)pos, buf + pos, llen);
            }
            st->last_emitted_end = next_pos;
            st->has_emitted_any = true;
            pos = next_pos;
            lno++;
        }
    }
}

static void emit_json_match_with_repl(crg_emit_state_t *st, crg_search_worker_t *sw,
                                      const crg_config_t *cfg, const crg_pattern_t *pat,
                                      uint64_t cur_line_no, uint64_t byte_off, const char *raw_line,
                                      size_t raw_len, const char *match_subj, size_t match_subj_len,
                                      size_t subj_base_off, const crg_match_span_t *spans,
                                      size_t span_count) {
    if (cfg->replacement == nullptr || cfg->invert_match || span_count == 0) {
        crg_fmt_json_match_ex(&sw->out_buf, cfg, st->display_path, st->display_len, cur_line_no,
                              byte_off, raw_line, raw_len, spans, nullptr, nullptr, span_count);
        return;
    }

    // Build all per-submatch replacement strings into sw->repl_buf, recording offsets & lengths
    sw->repl_buf.len = 0;
    size_t stack_offs[64];
    size_t stack_lens[64];
    size_t *offs = stack_offs;
    size_t *lens = stack_lens;
    const char *stack_ptrs[64];
    const char **ptrs = stack_ptrs;

    if (span_count > 64) {
        offs = (size_t *)malloc(span_count * sizeof(size_t));
        lens = (size_t *)malloc(span_count * sizeof(size_t));
        ptrs = (const char **)malloc(span_count * sizeof(const char *));
        if (offs == nullptr || lens == nullptr || ptrs == nullptr) {
            free(offs);
            free(lens);
            free(ptrs);
            crg_fmt_json_match_ex(&sw->out_buf, cfg, st->display_path, st->display_len, cur_line_no,
                                  byte_off, raw_line, raw_len, spans, nullptr, nullptr, span_count);
            return;
        }
    }

    for (size_t i = 0; i < span_count; ++i) {
        offs[i] = sw->repl_buf.len;
        crg_match_span_t subj_sp = {
            .start = subj_base_off + spans[i].start,
            .end = subj_base_off + spans[i].end,
        };
        (void)crg_pattern_replace_match_ex(pat, sw->pat_scratch, match_subj, match_subj_len,
                                           subj_sp, cfg->replacement, st->repl_len, cfg->crlf,
                                           &sw->repl_buf.data, &sw->repl_buf.len,
                                           &sw->repl_buf.cap);
        lens[i] = sw->repl_buf.len - offs[i];
    }
    for (size_t i = 0; i < span_count; ++i) {
        ptrs[i] = (sw->repl_buf.data != nullptr) ? (sw->repl_buf.data + offs[i]) : "";
    }

    crg_fmt_json_match_ex(&sw->out_buf, cfg, st->display_path, st->display_len, cur_line_no,
                          byte_off, raw_line, raw_len, spans, ptrs, lens, span_count);

    if (span_count > 64) {
        free(offs);
        free(lens);
        free(ptrs);
    }
}

static void emit_matched_single_line(crg_emit_state_t *st, crg_search_worker_t *sw,
                                     const crg_config_t *cfg, const crg_pattern_t *pat,
                                     uint64_t cur_line_no, size_t line_start, const char *raw_line,
                                     size_t raw_len, size_t line_len, const crg_match_span_t *spans,
                                     size_t span_count) {
    if (!st->emit_lines) {
        return;
    }
    ensure_file_header(st, sw, cfg);

    uint64_t byte_off = st->base_byte_off + (uint64_t)line_start;
    if (cfg->json_output) {
        emit_json_match_with_repl(st, sw, cfg, pat, cur_line_no, byte_off, raw_line, raw_len,
                                  raw_line, line_len, 0, spans, span_count);
        return;
    }

    if (CRG_UNLIKELY(cfg->replacement != nullptr && !cfg->invert_match)) {
        if (cfg->only_matching && span_count > 0) {
            for (size_t i = 0; i < span_count; ++i) {
                sw->repl_buf.len = 0;
                if (crg_pattern_replace_match_ex(pat, sw->pat_scratch, raw_line, line_len, spans[i],
                                                 cfg->replacement, st->repl_len, cfg->crlf,
                                                 &sw->repl_buf.data, &sw->repl_buf.len,
                                                 &sw->repl_buf.cap)) {
                    crg_match_span_t one = {0, sw->repl_buf.len};
                    crg_fmt_match_line_col(&sw->out_buf, cfg, st->display_path, st->display_len,
                                           cur_line_no, (uint64_t)spans[i].start + 1,
                                           byte_off + (uint64_t)spans[i].start,
                                           sw->repl_buf.data != nullptr ? sw->repl_buf.data : "",
                                           sw->repl_buf.len, &one, 1, 1);
                }
            }
            return;
        }
        sw->repl_buf.len = 0;
        crg_match_span_t repl_spans[64];
        size_t repl_span_cnt = 0;
        if (crg_pattern_replace_line_spans(pat, sw->pat_scratch, raw_line, line_len,
                                           cfg->replacement, st->repl_len, cfg->crlf,
                                           &sw->repl_buf.data, &sw->repl_buf.len, &sw->repl_buf.cap,
                                           repl_spans, 64, &repl_span_cnt)) {
            size_t stored = (repl_span_cnt < 64) ? repl_span_cnt : 64;
            uint64_t col = (spans != nullptr && span_count > 0) ? ((uint64_t)spans[0].start + 1) : 1;
            crg_fmt_match_line_col(&sw->out_buf, cfg, st->display_path, st->display_len,
                                   cur_line_no, col, byte_off,
                                   sw->repl_buf.data != nullptr ? sw->repl_buf.data : "",
                                   sw->repl_buf.len, stored > 0 ? repl_spans : nullptr, stored,
                                   repl_span_cnt);
            return;
        }
    }

    if (CRG_UNLIKELY(cfg->only_matching && !cfg->invert_match && span_count > 0)) {
        for (size_t i = 0; i < span_count; ++i) {
            size_t mlen = spans[i].end - spans[i].start;
            crg_match_span_t one = {0, mlen};
            crg_fmt_match_line_col(&sw->out_buf, cfg, st->display_path, st->display_len,
                                   cur_line_no, (uint64_t)spans[i].start + 1,
                                   byte_off + (uint64_t)spans[i].start, raw_line + spans[i].start,
                                   mlen, &one, 1, 1);
        }
        return;
    }

    crg_fmt_match_line(&sw->out_buf, cfg, st->display_path, st->display_len, cur_line_no, byte_off,
                       raw_line, line_len, spans, span_count);
}

static inline size_t step_one_utf8_byte(const char *s, size_t len, size_t pos) {
    if (pos >= len) {
        return len;
    }
    pos++;
    while (pos < len && (((unsigned char)s[pos] & 0xC0u) == 0x80u)) {
        pos++;
    }
    return pos;
}

// Collect all non-overlapping match spans on a single line, starting from first_span.
// Returns count; if heap_spans is non-null, caller must free(*heap_spans).
static size_t collect_line_spans(const crg_pattern_t *pat, crg_pat_scratch_t *scratch,
                                 const char *line, size_t line_len, bool crlf,
                                 crg_match_span_t first_span, crg_match_span_t stack_spans[64],
                                 crg_match_span_t **heap_spans) {
    *heap_spans = nullptr;
    crg_match_span_t *arr = stack_spans;
    size_t cap = 64;
    size_t count = 0;

    if (first_span.end > line_len) {
        first_span.end = line_len;
    }
    if (first_span.start > first_span.end) {
        first_span.start = first_span.end;
    }
    arr[count++] = first_span;

    size_t prev_end = first_span.end;
    size_t next_from = first_span.end;

    while (next_from <= line_len) {
        crg_match_span_t sp;
        bool notempty = (next_from == prev_end);
        bool matched =
            crg_pattern_find_in_line_ex(pat, scratch, line, line_len, next_from, crlf, notempty, &sp);
        if (!matched && notempty) {
            if (next_from >= line_len) {
                break;
            }
            next_from = step_one_utf8_byte(line, line_len, next_from);
            matched = crg_pattern_find_in_line_ex(pat, scratch, line, line_len, next_from, crlf,
                                                  false, &sp);
        }
        if (!matched) {
            break;
        }
        if (sp.end > line_len) {
            sp.end = line_len;
        }
        if (sp.start > sp.end) {
            sp.start = sp.end;
        }
        if (CRG_UNLIKELY(count == cap)) {
            size_t ncap = cap * 2;
            crg_match_span_t *narr = (crg_match_span_t *)malloc(ncap * sizeof(crg_match_span_t));
            if (narr == nullptr) {
                break;
            }
            memcpy(narr, arr, count * sizeof(crg_match_span_t));
            free(*heap_spans);
            *heap_spans = narr;
            arr = narr;
            cap = ncap;
        }
        arr[count++] = sp;
        prev_end = sp.end;
        next_from = sp.end;
    }
    return count;
}

// -----------------------------------------------------------------------------
// Post-search result finalizer (shared across single-line, line-by-line, multiline)
// -----------------------------------------------------------------------------

static void finalize_search_result(const crg_config_t *cfg, const crg_pattern_t *pat,
                                   crg_output_t *out, crg_search_worker_t *sw, const char *buf,
                                   size_t full_len, size_t bytes_searched,
                                   const char *display_path, size_t display_len, bool emit_heading,
                                   bool is_streaming_chunk, bool track_stats, bool has_later_nul,
                                   size_t later_nul_off, size_t safe_prefix_end, bool binary_quit,
                                   uint64_t matched_lines, uint64_t total_matches,
                                   bool heading_emitted, _Atomic uint8_t *stop_flag) {
    bool effective_count_matches = cfg->count_matches || (cfg->count_only && cfg->only_matching);

    if (track_stats) {
        atomic_fetch_add_explicit(&out->searched_bytes, (uint64_t)bytes_searched,
                                  memory_order_relaxed);
    }

    if (matched_lines > 0) {
        if (has_later_nul && binary_quit && (cfg->count_only || effective_count_matches)) {
            // Implicit -c suppresses output when binary NUL encountered later in file
            return;
        }

        if (!cfg->files_without_match) {
            atomic_store_explicit(&out->found_any, 1, memory_order_relaxed);
        }
        if (track_stats) {
            atomic_fetch_add_explicit(&out->matched_files, 1, memory_order_relaxed);
            atomic_fetch_add_explicit(&out->matched_lines, matched_lines, memory_order_relaxed);
            atomic_fetch_add_explicit(&out->total_matches, total_matches, memory_order_relaxed);
        }
        if (cfg->quiet && !cfg->files_without_match) {
            if (!cfg->stats) {
                atomic_store_explicit(stop_flag, 1, memory_order_relaxed);
            }
        } else if (cfg->files_with_matches) {
            emit_path_line_batched(sw, cfg, out, display_path, display_len);
        } else if (cfg->files_without_match) {
            // Matched -> suppress output
        } else if (cfg->count_only || effective_count_matches) {
            uint64_t c = effective_count_matches ? total_matches : matched_lines;
            emit_count_line_batched(sw, cfg, out, display_path, display_len, c);
        } else if (sw->out_buf.len > 0) {
            if (cfg->json_output) {
                uint64_t bp = (uint64_t)sw->out_buf.len;
                atomic_fetch_add_explicit(&out->bytes_printed, bp, memory_order_relaxed);
                crg_fmt_json_end_ex(&sw->out_buf, cfg, display_path, display_len, has_later_nul,
                                    (uint64_t)later_nul_off, matched_lines, total_matches,
                                    (uint64_t)bytes_searched, bp);
            } else if (has_later_nul) {
                append_binary_notice_line(&sw->out_buf, cfg, display_path, display_len,
                                          later_nul_off, binary_quit, heading_emitted);
            }
            if (sw->use_batch_out && !emit_heading && !cfg->json_output && !is_streaming_chunk) {
                if (sw->out_buf.len >= CRG_BATCH_OUT_THRESHOLD) {
                    if (sw->batch_out.len > 0) {
                        crg_output_flush_buf(out, &sw->batch_out, false);
                    }
                    crg_output_flush_file(out, sw->out_buf.data, sw->out_buf.len, false);
                } else {
                    (void)crg_buf_append(&sw->batch_out, sw->out_buf.data, sw->out_buf.len);
                    if (sw->batch_out.len >= CRG_BATCH_OUT_THRESHOLD) {
                        crg_output_flush_buf(out, &sw->batch_out, false);
                    }
                }
            } else {
                crg_output_flush_file(out, sw->out_buf.data, sw->out_buf.len, emit_heading);
            }
        }
        return;
    }

    // matched_lines == 0 in [0..safe_prefix_end)
    if (has_later_nul) {
        if (binary_quit) {
            // Implicit binary file with no matches before binary chunk -> silently quit
            return;
        }
        // Explicit / --binary: check if there's any match in [safe_prefix_end .. full_len)
        crg_match_span_t tail_sp;
        bool tail_match = crg_pattern_find_next_ex(pat, sw->pat_scratch, buf, full_len,
                                                   safe_prefix_end, cfg->crlf, false, &tail_sp);
        if (cfg->invert_match) {
            tail_match = !tail_match;
        }
        if (tail_match) {
            if (!cfg->files_without_match) {
                atomic_store_explicit(&out->found_any, 1, memory_order_relaxed);
            }
            if (track_stats) {
                atomic_fetch_add_explicit(&out->matched_files, 1, memory_order_relaxed);
            }
            if (cfg->quiet && !cfg->files_without_match) {
                if (!cfg->stats) {
                    atomic_store_explicit(stop_flag, 1, memory_order_relaxed);
                }
            } else if (cfg->files_with_matches) {
                emit_path_line_batched(sw, cfg, out, display_path, display_len);
            } else if (!cfg->files_without_match) {
                if (cfg->json_output) {
                    crg_buf_reset(&sw->out_buf);
                    crg_fmt_json_begin(&sw->out_buf, cfg, display_path, display_len);
                    uint64_t bp = (uint64_t)sw->out_buf.len;
                    atomic_fetch_add_explicit(&out->bytes_printed, bp, memory_order_relaxed);
                    crg_fmt_json_end_ex(&sw->out_buf, cfg, display_path, display_len, true,
                                        (uint64_t)later_nul_off, 0, 0, (uint64_t)bytes_searched,
                                        bp);
                    crg_output_flush_file(out, sw->out_buf.data, sw->out_buf.len, false);
                } else {
                    emit_binary_match_notice(sw, cfg, out, display_path, display_len,
                                             later_nul_off);
                }
            }
            return;
        }
    }

    if (cfg->files_without_match && !is_streaming_chunk) {
        atomic_store_explicit(&out->found_any, 1, memory_order_relaxed);
        if (cfg->quiet) {
            if (!cfg->stats) {
                atomic_store_explicit(stop_flag, 1, memory_order_relaxed);
            }
        } else {
            emit_path_line_batched(sw, cfg, out, display_path, display_len);
        }
    } else if ((cfg->count_only || effective_count_matches) && cfg->include_zero &&
               !is_streaming_chunk && !cfg->quiet) {
        emit_count_line_batched(sw, cfg, out, display_path, display_len, 0);
    } else if (cfg->passthru && sw->out_buf.len > 0 && !cfg->quiet) {
        crg_output_flush_file(out, sw->out_buf.data, sw->out_buf.len, emit_heading);
    }
}

// -----------------------------------------------------------------------------
// Line-by-line search for -v (--invert-match), --passthru, and --null-data
// -----------------------------------------------------------------------------

static void search_buffer_line_by_line(const crg_config_t *cfg, const crg_pattern_t *pat,
                                       crg_output_t *out, crg_search_worker_t *sw, const char *buf,
                                       size_t search_len, size_t full_len, const char *display_path,
                                       size_t display_len, uint64_t base_line_no,
                                       uint64_t base_byte_off, bool is_streaming_chunk,
                                       bool track_stats, bool has_later_nul, size_t later_nul_off,
                                       bool binary_quit, _Atomic uint8_t *stop_flag) {
    bool effective_count_matches = cfg->count_matches || (cfg->count_only && cfg->only_matching);
    bool emit_lines = !cfg->quiet && !cfg->files_with_matches && !cfg->files_without_match &&
                      !cfg->count_only && !effective_count_matches;
    bool emit_heading = emit_lines && cfg->heading && cfg->show_filename && !cfg->vimgrep &&
                        !cfg->json_output && !is_streaming_chunk;
    bool need_all_spans = !cfg->invert_match &&
                          (cfg->use_color || cfg->only_matching || cfg->vimgrep ||
                           cfg->json_output || effective_count_matches || track_stats);
    uint8_t delim = cfg->null_data ? '\0' : '\n';

    crg_emit_state_t st = {
        .emit_lines = emit_lines,
        .emit_heading = emit_heading,
        .heading_emitted = false,
        .has_emitted_any = false,
        .has_context = (cfg->before_ctx > 0 || cfg->after_ctx > 0) && !cfg->passthru,
        .last_emitted_end = 0,
        .after_pos = 0,
        .after_line_no = base_line_no,
        .pending_after = 0,
        .base_byte_off = base_byte_off,
        .display_path = display_path,
        .display_len = display_len,
        .repl_len = (cfg->replacement != nullptr) ? strlen(cfg->replacement) : 0,
        .line_delim = delim,
    };

    crg_buf_reset(&sw->out_buf);
    uint64_t matched_lines = 0;
    uint64_t total_matches = 0;
    uint64_t cur_line_no = base_line_no;
    size_t pos = 0;

    while (pos < search_len) {
        if (CRG_UNLIKELY(atomic_load_explicit(stop_flag, memory_order_relaxed) != 0)) {
            return;
        }
        const char *nl = crg_simd_memchr(buf + pos, delim, search_len - pos);
        size_t raw_end = (nl != nullptr) ? (size_t)(nl - buf) : search_len;
        size_t next_pos = (nl != nullptr) ? (raw_end + 1) : search_len;
        size_t raw_len = next_pos - pos;
        size_t line_len = raw_end - pos;
        if (!cfg->null_data && line_len > 0 && buf[pos + line_len - 1] == '\r') {
            line_len--;
        }

        crg_match_span_t first_sp = {0, 0};
        bool pat_matched = crg_pattern_find_in_line_ex(pat, sw->pat_scratch, buf + pos, line_len, 0,
                                                       cfg->crlf, false, &first_sp);
        bool is_match = cfg->invert_match ? !pat_matched : pat_matched;

        if (cfg->stop_on_nonmatch && matched_lines > 0 && !is_match) {
            pos = next_pos;
            break;
        }

        if (is_match && (cfg->max_count == 0 || matched_lines < cfg->max_count)) {
            matched_lines++;

            if (cfg->quiet && !cfg->files_without_match && !track_stats) {
                atomic_store_explicit(&out->found_any, 1, memory_order_relaxed);
                atomic_store_explicit(stop_flag, 1, memory_order_relaxed);
                return;
            }
            if (cfg->files_with_matches && !track_stats) {
                atomic_store_explicit(&out->found_any, 1, memory_order_relaxed);
                emit_path_line_batched(sw, cfg, out, display_path, display_len);
                return;
            }
            if (cfg->files_without_match && !track_stats) {
                return;
            }

            crg_match_span_t stack_spans[64];
            crg_match_span_t *heap_spans = nullptr;
            const crg_match_span_t *spans_ptr = nullptr;
            size_t span_count = 0;

            if (cfg->invert_match) {
                total_matches++;
            } else if (need_all_spans) {
                span_count = collect_line_spans(pat, sw->pat_scratch, buf + pos, line_len,
                                                cfg->crlf, first_sp, stack_spans, &heap_spans);
                spans_ptr = (heap_spans != nullptr) ? heap_spans : stack_spans;
                total_matches += span_count;
            } else {
                stack_spans[0] = first_sp;
                spans_ptr = stack_spans;
                span_count = 1;
                total_matches++;
            }

            if (emit_lines) {
                if (!cfg->passthru) {
                    flush_after_context(&st, sw, cfg, buf, search_len, pos);
                    emit_before_context_and_sep(&st, sw, cfg, buf, pos, cur_line_no);
                }
                emit_matched_single_line(&st, sw, cfg, pat, cur_line_no, pos, buf + pos, raw_len,
                                         line_len, spans_ptr, span_count);
                st.last_emitted_end = next_pos;
                st.has_emitted_any = true;
                st.after_pos = next_pos;
                st.after_line_no = cur_line_no + 1;
                st.pending_after = cfg->passthru ? 0 : cfg->after_ctx;
            }

            free(heap_spans);

            if (cfg->max_count > 0 && matched_lines >= cfg->max_count && !cfg->passthru) {
                pos = next_pos;
                cur_line_no++;
                break;
            }
        } else if (cfg->passthru && emit_lines && !cfg->json_output) {
            ensure_file_header(&st, sw, cfg);
            crg_fmt_context_line(&sw->out_buf, cfg, display_path, display_len, cur_line_no,
                                 base_byte_off + (uint64_t)pos, buf + pos, line_len);
            st.last_emitted_end = next_pos;
            st.has_emitted_any = true;
        }

        pos = next_pos;
        cur_line_no++;
    }

    if (emit_lines && !cfg->passthru) {
        flush_after_context(&st, sw, cfg, buf, search_len, search_len);
    }

    finalize_search_result(cfg, pat, out, sw, buf, full_len, pos, display_path, display_len,
                           emit_heading, is_streaming_chunk, track_stats, has_later_nul,
                           later_nul_off, search_len, binary_quit, matched_lines, total_matches,
                           st.heading_emitted, stop_flag);
}

// -----------------------------------------------------------------------------
// Unified multiline (-U) searcher
// -----------------------------------------------------------------------------

typedef struct {
    crg_match_span_t *items;
    size_t count;
    size_t cap;
} crg_span_vec_t;

static bool span_vec_push(crg_span_vec_t *v, crg_match_span_t sp) {
    if (v->count == v->cap) {
        size_t ncap = (v->cap == 0) ? 16 : (v->cap * 2);
        crg_match_span_t *ni = (crg_match_span_t *)realloc(v->items, ncap * sizeof(*ni));
        if (ni == nullptr) {
            return false;
        }
        v->items = ni;
        v->cap = ncap;
    }
    v->items[v->count++] = sp;
    return true;
}

static size_t find_line_start(const char *buf, size_t floor_pos, size_t offset) {
    if (offset <= floor_pos) {
        return floor_pos;
    }
    const char *prev_nl = crg_simd_memrchr(buf + floor_pos, '\n', offset - floor_pos);
    return (prev_nl != nullptr) ? ((size_t)(prev_nl - buf) + 1) : floor_pos;
}

static size_t find_match_block_end(const char *buf, size_t len, crg_match_span_t sp,
                                   bool extend_replaced_nl) {
    if (sp.end > sp.start && buf[sp.end - 1] == '\n') {
        if (extend_replaced_nl && sp.end < len) {
            const char *nl2 = crg_simd_memchr(buf + sp.end, '\n', len - sp.end);
            return (nl2 != nullptr) ? ((size_t)(nl2 - buf) + 1) : len;
        }
        return sp.end;
    }
    const char *nl = crg_simd_memchr(buf + sp.end, '\n', len - sp.end);
    return (nl != nullptr) ? ((size_t)(nl - buf) + 1) : len;
}

static void emit_multiline_split_lines(crg_emit_state_t *st, crg_search_worker_t *sw,
                                       const crg_config_t *cfg, const char *text, size_t text_len,
                                       uint64_t start_line_no, uint64_t first_col_1based,
                                       uint64_t start_byte_off, bool is_only_matching) {
    size_t pos = 0;
    uint64_t lno = start_line_no;
    bool first = true;
    for (;;) {
        const char *nl = (pos < text_len) ? crg_simd_memchr(text + pos, '\n', text_len - pos)
                                          : nullptr;
        size_t seg_end = (nl != nullptr) ? (size_t)(nl - text) : text_len;
        size_t seg_len = seg_end - pos;
        if (cfg->crlf && seg_len > 0 && text[pos + seg_len - 1] == '\r') {
            seg_len--;
        }
        uint64_t col = first ? first_col_1based : 1;
        crg_match_span_t one = {0, seg_len};
        crg_fmt_match_line_col(&sw->out_buf, cfg, st->display_path, st->display_len, lno, col,
                               start_byte_off + (uint64_t)pos, text + pos, seg_len,
                               is_only_matching ? &one : nullptr, is_only_matching ? 1 : 0,
                               is_only_matching ? 1 : 0);
        first = false;
        if (nl == nullptr) {
            break;
        }
        pos = seg_end + 1;
        lno++;
    }
}

static void search_buffer_multiline(const crg_config_t *cfg, const crg_pattern_t *pat,
                                    crg_output_t *out, crg_search_worker_t *sw, const char *buf,
                                    size_t search_len, size_t full_len, const char *display_path,
                                    size_t display_len, uint64_t base_line_no,
                                    uint64_t base_byte_off, bool is_streaming_chunk,
                                    bool track_stats, bool has_later_nul, size_t later_nul_off,
                                    bool binary_quit, _Atomic uint8_t *stop_flag) {
    bool effective_count_matches = cfg->count_matches || (cfg->count_only && cfg->only_matching);
    bool emit_lines = !cfg->quiet && !cfg->files_with_matches && !cfg->files_without_match &&
                      !cfg->count_only && !effective_count_matches;
    bool emit_heading = emit_lines && cfg->heading && cfg->show_filename && !cfg->vimgrep &&
                        !cfg->json_output && !is_streaming_chunk;
    bool need_line_no = emit_lines && (cfg->show_line_number || cfg->vimgrep || cfg->json_output);

    crg_emit_state_t st = {
        .emit_lines = emit_lines,
        .emit_heading = emit_heading,
        .heading_emitted = false,
        .has_emitted_any = false,
        .has_context = (cfg->before_ctx > 0 || cfg->after_ctx > 0),
        .last_emitted_end = 0,
        .after_pos = 0,
        .after_line_no = base_line_no,
        .pending_after = 0,
        .base_byte_off = base_byte_off,
        .display_path = display_path,
        .display_len = display_len,
        .repl_len = (cfg->replacement != nullptr) ? strlen(cfg->replacement) : 0,
        .line_delim = '\n',
    };

    crg_buf_reset(&sw->out_buf);

    // Collect matches iteratively, grouping into merged line blocks as we go.
    size_t scan_pos = 0;
    bool has_prev = false;
    size_t prev_end = 0;
    size_t last_counted_pos = 0;
    uint64_t cur_line_no = base_line_no;
    uint64_t matched_lines = 0;
    uint64_t total_matches = 0;
    size_t bytes_searched = search_len;

    // For --vimgrep or --only-matching (without --json), emit per-match directly!
    if (emit_lines && !cfg->json_output && (cfg->vimgrep || cfg->only_matching)) {
        while (scan_pos <= search_len) {
            if (CRG_UNLIKELY(atomic_load_explicit(stop_flag, memory_order_relaxed) != 0)) {
                return;
            }
            crg_match_span_t sp;
            bool notempty = has_prev && (scan_pos == prev_end);
            bool found = crg_pattern_find_next_ex(pat, sw->pat_scratch, buf, search_len, scan_pos,
                                                  cfg->crlf, notempty, &sp);
            if (!found && notempty) {
                if (scan_pos >= search_len) {
                    break;
                }
                scan_pos = step_one_utf8_byte(buf, search_len, scan_pos);
                found = crg_pattern_find_next_ex(pat, sw->pat_scratch, buf, search_len, scan_pos,
                                                 cfg->crlf, false, &sp);
            }
            if (!found) {
                break;
            }

            size_t m_line_start = find_line_start(buf, last_counted_pos, sp.start);
            if (need_line_no && m_line_start > last_counted_pos) {
                cur_line_no +=
                    crg_simd_count_nl(buf + last_counted_pos, m_line_start - last_counted_pos);
            }
            last_counted_pos = m_line_start;

            total_matches++;
            matched_lines++;
            ensure_file_header(&st, sw, cfg);

            if (cfg->vimgrep) {
                // vimgrep prints ONLY the first line of each match!
                const char *first_nl =
                    crg_simd_memchr(buf + m_line_start, '\n', search_len - m_line_start);
                size_t first_end = (first_nl != nullptr) ? (size_t)(first_nl - buf) : search_len;
                size_t first_len = first_end - m_line_start;
                if (first_len > 0 && buf[m_line_start + first_len - 1] == '\r') {
                    first_len--;
                }
                size_t rel_s = sp.start - m_line_start;
                size_t rel_e = (sp.end < m_line_start + first_len) ? (sp.end - m_line_start)
                                                                   : first_len;
                if (rel_e < rel_s) {
                    rel_e = rel_s;
                }
                crg_match_span_t one = {rel_s, rel_e};
                crg_fmt_match_line_col(&sw->out_buf, cfg, display_path, display_len, cur_line_no,
                                       (uint64_t)rel_s + 1, base_byte_off + (uint64_t)m_line_start,
                                       buf + m_line_start, first_len, &one, 1, 1);
            } else {
                // --only-matching in multiline mode (with optional --replace)
                uint64_t col1 = (uint64_t)(sp.start - m_line_start) + 1;
                if (cfg->replacement != nullptr) {
                    sw->repl_buf.len = 0;
                    if (crg_pattern_replace_match_ex(pat, sw->pat_scratch, buf, search_len, sp,
                                                     cfg->replacement, st.repl_len, cfg->crlf,
                                                     &sw->repl_buf.data, &sw->repl_buf.len,
                                                     &sw->repl_buf.cap)) {
                        const char *rtxt = (sw->repl_buf.data != nullptr) ? sw->repl_buf.data : "";
                        emit_multiline_split_lines(&st, sw, cfg, rtxt, sw->repl_buf.len,
                                                   cur_line_no, col1,
                                                   base_byte_off + (uint64_t)sp.start, true);
                    }
                } else {
                    size_t mlen = sp.end - sp.start;
                    if (mlen > 0 && buf[sp.start + mlen - 1] == '\n') {
                        mlen--;
                    }
                    emit_multiline_split_lines(&st, sw, cfg, buf + sp.start, mlen, cur_line_no,
                                               col1, base_byte_off + (uint64_t)sp.start, true);
                }
            }

            has_prev = true;
            prev_end = sp.end;
            scan_pos = sp.end;

            if (cfg->max_count > 0 && matched_lines >= cfg->max_count) {
                bytes_searched = find_match_block_end(buf, search_len, sp, false);
                break;
            }
        }

        finalize_search_result(cfg, pat, out, sw, buf, full_len, bytes_searched, display_path,
                               display_len, emit_heading, is_streaming_chunk, track_stats,
                               has_later_nul, later_nul_off, search_len, binary_quit, matched_lines,
                               total_matches, st.heading_emitted, stop_flag);
        return;
    }

    // Standard multiline block-merging loop (handles overlap, context, replace, json, count, color)
    crg_span_vec_t block_spans = {0};
    bool has_block = false;
    size_t block_start = 0;
    size_t block_end = 0;
    uint64_t block_line_no = base_line_no;
    bool extend_repl_nl = (cfg->replacement != nullptr);
    size_t prev_block_end_for_stop = 0;

    for (;;) {
        crg_match_span_t sp = {0, 0};
        bool found = false;
        if (scan_pos <= search_len) {
            if (CRG_UNLIKELY(atomic_load_explicit(stop_flag, memory_order_relaxed) != 0)) {
                free(block_spans.items);
                return;
            }
            bool notempty = has_prev && (scan_pos == prev_end);
            found = crg_pattern_find_next_ex(pat, sw->pat_scratch, buf, search_len, scan_pos,
                                             cfg->crlf, notempty, &sp);
            if (!found && notempty && scan_pos < search_len) {
                scan_pos = step_one_utf8_byte(buf, search_len, scan_pos);
                found = crg_pattern_find_next_ex(pat, sw->pat_scratch, buf, search_len, scan_pos,
                                                 cfg->crlf, false, &sp);
            }
        }

        size_t m_line_start = 0;
        size_t m_block_end = 0;
        if (found) {
            m_line_start = find_line_start(buf, has_block ? block_start : last_counted_pos,
                                           sp.start);
            m_block_end = find_match_block_end(buf, search_len, sp, extend_repl_nl);

            // Check if this match merges into the currently open block
            bool merges = false;
            if (has_block) {
                if (m_line_start < block_end) {
                    merges = true;
                } else if (cfg->json_output && sp.start == block_end) {
                    merges = true;
                }
            }
            if (merges) {
                if (m_block_end > block_end) {
                    block_end = m_block_end;
                }
                (void)span_vec_push(&block_spans, sp);
                has_prev = true;
                prev_end = sp.end;
                scan_pos = sp.end;
                continue;
            }
        }

        // Flush currently open block (if any)
        if (has_block) {
            if (cfg->stop_on_nonmatch && matched_lines > 0 &&
                block_start > prev_block_end_for_stop) {
                bytes_searched = prev_block_end_for_stop;
                break;
            }

            if (need_line_no && block_start > last_counted_pos) {
                cur_line_no +=
                    crg_simd_count_nl(buf + last_counted_pos, block_start - last_counted_pos);
            }
            last_counted_pos = block_start;
            block_line_no = cur_line_no;

            size_t b_lines = 0;
            {
                size_t nl_cnt = crg_simd_count_nl(buf + block_start, block_end - block_start);
                if (block_end > block_start && buf[block_end - 1] == '\n') {
                    b_lines = nl_cnt;
                } else {
                    b_lines = nl_cnt + 1;
                }
                if (b_lines == 0) {
                    b_lines = 1;
                }
            }

            matched_lines += b_lines;
            total_matches += block_spans.count;

            if (emit_lines) {
                flush_after_context(&st, sw, cfg, buf, search_len, block_start);
                emit_before_context_and_sep(&st, sw, cfg, buf, block_start, block_line_no);
                ensure_file_header(&st, sw, cfg);

                if (cfg->json_output) {
                    crg_match_span_t stack_rel[64];
                    crg_match_span_t *rel = stack_rel;
                    if (block_spans.count > 64) {
                        rel = (crg_match_span_t *)malloc(block_spans.count * sizeof(*rel));
                    }
                    if (rel != nullptr) {
                        for (size_t i = 0; i < block_spans.count; ++i) {
                            rel[i].start = block_spans.items[i].start - block_start;
                            rel[i].end = block_spans.items[i].end - block_start;
                        }
                        emit_json_match_with_repl(&st, sw, cfg, pat, block_line_no,
                                                  base_byte_off + (uint64_t)block_start,
                                                  buf + block_start, block_end - block_start, buf,
                                                  search_len, block_start, rel, block_spans.count);
                        if (rel != stack_rel) {
                            free(rel);
                        }
                    }
                } else if (cfg->replacement != nullptr) {
                    sw->repl_buf.len = 0;
                    size_t copy_from = block_start;
                    bool last_replaced_trailing_nl = false;
                    for (size_t i = 0; i < block_spans.count; ++i) {
                        crg_match_span_t bsp = block_spans.items[i];
                        if (bsp.start > copy_from) {
                            (void)crg_buf_append(&sw->repl_buf, buf + copy_from,
                                                 bsp.start - copy_from);
                        }
                        (void)crg_pattern_replace_match_ex(pat, sw->pat_scratch, buf, search_len,
                                                           bsp, cfg->replacement, st.repl_len,
                                                           cfg->crlf, &sw->repl_buf.data,
                                                           &sw->repl_buf.len, &sw->repl_buf.cap);
                        copy_from = bsp.end;
                        if (bsp.end == block_end && bsp.end > bsp.start &&
                            buf[bsp.end - 1] == '\n') {
                            last_replaced_trailing_nl = true;
                        }
                    }
                    if (copy_from < block_end) {
                        (void)crg_buf_append(&sw->repl_buf, buf + copy_from, block_end - copy_from);
                    }
                    size_t out_len = sw->repl_buf.len;
                    const char *out_txt = (sw->repl_buf.data != nullptr) ? sw->repl_buf.data : "";
                    if (!last_replaced_trailing_nl && out_len > 0 && out_txt[out_len - 1] == '\n') {
                        out_len--;
                        if (cfg->crlf && out_len > 0 && out_txt[out_len - 1] == '\r') {
                            out_len--;
                        }
                    }
                    emit_multiline_split_lines(&st, sw, cfg, out_txt, out_len, block_line_no, 1,
                                               base_byte_off + (uint64_t)block_start, false);
                } else {
                    // Emit each line in [block_start .. block_end) with intersecting match spans
                    size_t sub_pos = block_start;
                    uint64_t sub_lno = block_line_no;
                    size_t content_end = block_end;
                    if (content_end > block_start && buf[content_end - 1] == '\n') {
                        content_end--;
                    }
                    for (;;) {
                        const char *snl =
                            (sub_pos < content_end)
                                ? crg_simd_memchr(buf + sub_pos, '\n', content_end - sub_pos)
                                : nullptr;
                        size_t sub_raw_end = (snl != nullptr) ? (size_t)(snl - buf) : content_end;
                        size_t sub_len = sub_raw_end - sub_pos;
                        if (sub_len > 0 && buf[sub_pos + sub_len - 1] == '\r') {
                            sub_len--;
                        }

                        crg_match_span_t line_sps[64];
                        size_t lsp_cnt = 0;
                        for (size_t i = 0; i < block_spans.count && lsp_cnt < 64; ++i) {
                            crg_match_span_t bsp = block_spans.items[i];
                            if (bsp.end <= sub_pos && !(bsp.start == sub_pos && bsp.end == sub_pos)) {
                                continue;
                            }
                            if (bsp.start > sub_pos + sub_len) {
                                break;
                            }
                            size_t ov_s = (bsp.start > sub_pos) ? (bsp.start - sub_pos) : 0;
                            size_t ov_e = (bsp.end < sub_pos + sub_len) ? (bsp.end - sub_pos)
                                                                        : sub_len;
                            if (ov_e < ov_s) {
                                ov_e = ov_s;
                            }
                            line_sps[lsp_cnt].start = ov_s;
                            line_sps[lsp_cnt].end = ov_e;
                            lsp_cnt++;
                        }

                        crg_fmt_match_line(&sw->out_buf, cfg, display_path, display_len, sub_lno,
                                           base_byte_off + (uint64_t)sub_pos, buf + sub_pos,
                                           sub_len, lsp_cnt > 0 ? line_sps : nullptr, lsp_cnt);

                        if (snl == nullptr) {
                            break;
                        }
                        sub_pos = sub_raw_end + 1;
                        sub_lno++;
                    }
                }

                st.last_emitted_end = block_end;
                st.has_emitted_any = true;
                st.after_pos = block_end;
                st.after_line_no = block_line_no + b_lines;
                st.pending_after = cfg->after_ctx;
            }

            prev_block_end_for_stop = block_end;
            cur_line_no = block_line_no + b_lines;
            last_counted_pos = block_end;
            block_spans.count = 0;
            has_block = false;

            if (cfg->max_count > 0 && matched_lines >= cfg->max_count) {
                bytes_searched = block_end;
                break;
            }
        }

        if (!found) {
            break;
        }

        // Open new block with `sp`
        has_block = true;
        block_start = m_line_start;
        block_end = m_block_end;
        block_spans.count = 0;
        (void)span_vec_push(&block_spans, sp);
        has_prev = true;
        prev_end = sp.end;
        scan_pos = sp.end;
    }

    free(block_spans.items);

    if (emit_lines) {
        flush_after_context(&st, sw, cfg, buf, search_len, search_len);
    }

    finalize_search_result(cfg, pat, out, sw, buf, full_len, bytes_searched, display_path,
                           display_len, emit_heading, is_streaming_chunk, track_stats,
                           has_later_nul, later_nul_off, search_len, binary_quit, matched_lines,
                           total_matches, st.heading_emitted, stop_flag);
}

// -----------------------------------------------------------------------------
// Core buffer search implementation
// -----------------------------------------------------------------------------

static void search_buffer_impl(const crg_config_t *cfg, const crg_pattern_t *pat, crg_output_t *out,
                               crg_search_worker_t *sw, const char *buf, size_t len,
                               const char *display_path, size_t display_len, bool is_explicit,
                               uint64_t base_line_no, uint64_t base_byte_off, bool count_file_stat,
                               bool check_binary, bool is_streaming_chunk, bool allow_bom,
                               _Atomic uint8_t *stop_flag) {
    if (CRG_UNLIKELY(atomic_load_explicit(stop_flag, memory_order_relaxed) != 0)) {
        return;
    }

    // -m 0: match nothing immediately
    if (CRG_UNLIKELY(cfg->has_max_count && cfg->max_count == 0)) {
        return;
    }

    // Refuse patterns that can match NUL when binary detection is active (r1838)
    if (CRG_UNLIKELY(cfg->binary_mode != CRG_BINARY_TEXT && !cfg->null_data &&
                     crg_pattern_may_match_nul(pat))) {
        if (atomic_exchange_explicit(&out->had_error, 1, memory_order_relaxed) == 0 &&
            !cfg->no_messages) {
            fprintf(stderr,
                    "crg: pattern can match NUL byte while binary detection is enabled (use -a/--text)\n");
        }
        atomic_store_explicit(stop_flag, 1, memory_order_relaxed);
        return;
    }

    const bool track_stats = cfg->stats || cfg->json_output;
    const bool effective_count_matches =
        cfg->count_matches || (cfg->count_only && cfg->only_matching);

    if (CRG_UNLIKELY(track_stats && count_file_stat)) {
        atomic_fetch_add_explicit(&out->searched_files, 1, memory_order_relaxed);
    }

    // Strip UTF-8 BOM at start of file (matches rg: r1163, r1638)
    if (CRG_UNLIKELY(allow_bom && base_byte_off == 0 && !cfg->null_data && len >= 3 &&
                     (unsigned char)buf[0] == 0xEFu && (unsigned char)buf[1] == 0xBBu &&
                     (unsigned char)buf[2] == 0xBFu)) {
        buf += 3;
        len -= 3;
    }

    // Empty file: 0 lines, cannot match any pattern
    if (CRG_UNLIKELY(len == 0)) {
        if (cfg->files_without_match && !is_streaming_chunk) {
            atomic_store_explicit(&out->found_any, 1, memory_order_relaxed);
            if (cfg->quiet) {
                if (!cfg->stats) {
                    atomic_store_explicit(stop_flag, 1, memory_order_relaxed);
                }
            } else {
                emit_path_line_batched(sw, cfg, out, display_path, display_len);
            }
        } else if ((cfg->count_only || effective_count_matches) && cfg->include_zero &&
                   !is_streaming_chunk && !cfg->quiet) {
            emit_count_line_batched(sw, cfg, out, display_path, display_len, 0);
        }
        return;
    }

    // Binary detection (unless -a/--text or --null-data)
    bool binary_quit = (cfg->binary_mode == CRG_BINARY_AUTO && !is_explicit);
    bool has_later_nul = false;
    size_t later_nul_off = 0;
    size_t search_len = len;
    bool has_probe_sp = false;
    crg_match_span_t probe_sp = {0, 0};

    if (check_binary && cfg->binary_mode != CRG_BINARY_TEXT && !cfg->null_data) {
        // Fast 8 KiB prefix NUL check (rejects 99.9% of binaries in ~150 ns).
        size_t fast_chk = (len < CRG_BINARY_CHECK_LEN) ? len : CRG_BINARY_CHECK_LEN;
        const char *nul_fast = crg_simd_memchr(buf, 0, fast_chk);
        if (CRG_UNLIKELY(nul_fast != nullptr)) {
            (void)handle_binary_buffer_from_start(cfg, pat, out, sw, buf, len, display_path,
                                                  display_len, is_explicit,
                                                  (size_t)(nul_fast - buf), track_stats, stop_flag);
            return;
        }

        // For >8 KiB files in normal positive-match modes, probe for a match BEFORE scanning
        // [8 KiB .. len) for NUL bytes. On the ~99% of files with no match, this eliminates a
        // redundant full-file memory-bandwidth pass while preserving 100% binary semantics on hits!
        if (len > CRG_BINARY_CHECK_LEN && !cfg->invert_match && !cfg->passthru &&
            !cfg->files_without_match && !cfg->include_zero && !track_stats) {
            if (!crg_pattern_find_next_ex(pat, sw->pat_scratch, buf, len, 0, cfg->crlf, false,
                                          &probe_sp)) {
                return;
            }
            has_probe_sp = true;
            // Match exists: now check [8 KiB .. 64 KiB) for chunk-0 NUL
            size_t check0 = (len < CRG_BINARY_CHUNK_SIZE) ? len : CRG_BINARY_CHUNK_SIZE;
            if (check0 > CRG_BINARY_CHECK_LEN) {
                const char *nul0 =
                    crg_simd_memchr(buf + CRG_BINARY_CHECK_LEN, 0, check0 - CRG_BINARY_CHECK_LEN);
                if (CRG_UNLIKELY(nul0 != nullptr)) {
                    (void)handle_binary_buffer_from_start(cfg, pat, out, sw, buf, len, display_path,
                                                          display_len, is_explicit,
                                                          (size_t)(nul0 - buf), track_stats,
                                                          stop_flag);
                    return;
                }
            }
            // Fast paths for -l and -q: we already have probe_sp!
            if (crg_pattern_and_count(pat) == 0 &&
                ((cfg->quiet && !cfg->files_without_match) || cfg->files_with_matches)) {
                if (probe_sp.start >= CRG_BINARY_CHUNK_SIZE) {
                    size_t chk_end =
                        ((probe_sp.start / CRG_BINARY_CHUNK_SIZE) + 1) * CRG_BINARY_CHUNK_SIZE;
                    if (chk_end > len) {
                        chk_end = len;
                    }
                    const char *nul_mid = crg_simd_memchr(buf + CRG_BINARY_CHUNK_SIZE, 0,
                                                          chk_end - CRG_BINARY_CHUNK_SIZE);
                    if (nul_mid != nullptr && binary_quit) {
                        return;
                    }
                }
                atomic_store_explicit(&out->found_any, 1, memory_order_relaxed);
                if (cfg->quiet) {
                    atomic_store_explicit(stop_flag, 1, memory_order_relaxed);
                } else {
                    emit_path_line_batched(sw, cfg, out, display_path, display_len);
                }
                return;
            }
            if (len > CRG_BINARY_CHUNK_SIZE) {
                const char *nul_rest =
                    crg_simd_memchr(buf + CRG_BINARY_CHUNK_SIZE, 0, len - CRG_BINARY_CHUNK_SIZE);
                if (CRG_UNLIKELY(nul_rest != nullptr)) {
                    has_later_nul = true;
                    later_nul_off = (size_t)(nul_rest - buf);
                    search_len = compute_binary_safe_prefix(buf, later_nul_off);
                    if (probe_sp.end > search_len) {
                        has_probe_sp = false;
                    }
                    if (binary_quit && (cfg->count_only || effective_count_matches)) {
                        return;
                    }
                }
            }
        } else if (len > CRG_BINARY_CHECK_LEN) {
            size_t check0 = (len < CRG_BINARY_CHUNK_SIZE) ? len : CRG_BINARY_CHUNK_SIZE;
            const char *nul0 =
                crg_simd_memchr(buf + CRG_BINARY_CHECK_LEN, 0, check0 - CRG_BINARY_CHECK_LEN);
            if (CRG_UNLIKELY(nul0 != nullptr)) {
                (void)handle_binary_buffer_from_start(cfg, pat, out, sw, buf, len, display_path,
                                                      display_len, is_explicit,
                                                      (size_t)(nul0 - buf), track_stats, stop_flag);
                return;
            }
            if (len > CRG_BINARY_CHUNK_SIZE) {
                const char *nul_rest =
                    crg_simd_memchr(buf + CRG_BINARY_CHUNK_SIZE, 0, len - CRG_BINARY_CHUNK_SIZE);
                if (CRG_UNLIKELY(nul_rest != nullptr)) {
                    has_later_nul = true;
                    later_nul_off = (size_t)(nul_rest - buf);
                    search_len = compute_binary_safe_prefix(buf, later_nul_off);
                    if (binary_quit && (cfg->count_only || effective_count_matches)) {
                        if (track_stats) {
                            atomic_fetch_add_explicit(&out->searched_bytes, (uint64_t)search_len,
                                                      memory_order_relaxed);
                        }
                        return;
                    }
                }
            }
        }
    }

    // File-level boolean AND pre-check (--and): short-circuit on first missing pattern
    if (CRG_UNLIKELY(crg_pattern_and_count(pat) > 0 &&
                     !crg_pattern_and_check(pat, sw->pat_scratch, buf, search_len, cfg->crlf))) {
        crg_buf_reset(&sw->out_buf);
        finalize_search_result(cfg, pat, out, sw, buf, len, search_len, display_path, display_len,
                               false, is_streaming_chunk, track_stats, false, 0, search_len,
                               binary_quit, 0, 0, false, stop_flag);
        return;
    }

    // Line-by-line path for -v (--invert-match), --passthru, and --null-data
    if (CRG_UNLIKELY(cfg->invert_match || cfg->passthru || cfg->null_data)) {
        search_buffer_line_by_line(cfg, pat, out, sw, buf, search_len, len, display_path,
                                   display_len, base_line_no, base_byte_off, is_streaming_chunk,
                                   track_stats, has_later_nul, later_nul_off, binary_quit,
                                   stop_flag);
        return;
    }

    const bool is_multiline = cfg->multiline || crg_pattern_is_multiline(pat);

    // Unified multiline path
    if (CRG_UNLIKELY(is_multiline)) {
        search_buffer_multiline(cfg, pat, out, sw, buf, search_len, len, display_path, display_len,
                                base_line_no, base_byte_off, is_streaming_chunk, track_stats,
                                has_later_nul, later_nul_off, binary_quit, stop_flag);
        return;
    }

    // -------------------------------------------------------------------------
    // Ultra-fast paths (no invert_match, no passthru, no stats, no later NUL)
    // -------------------------------------------------------------------------
    if (CRG_LIKELY(!track_stats && !has_later_nul)) {
        // Fast path 1: -q (--quiet) without --files-without-match
        if (CRG_UNLIKELY(cfg->quiet && !cfg->files_without_match)) {
            crg_match_span_t sp;
            if (crg_pattern_find_next_ex(pat, sw->pat_scratch, buf, search_len, 0, cfg->crlf, false,
                                         &sp)) {
                atomic_store_explicit(&out->found_any, 1, memory_order_relaxed);
                atomic_store_explicit(stop_flag, 1, memory_order_relaxed);
            }
            return;
        }

        // Fast path 2: -l (--files-with-matches)
        if (CRG_UNLIKELY(cfg->files_with_matches)) {
            crg_match_span_t sp;
            if (crg_pattern_find_next_ex(pat, sw->pat_scratch, buf, search_len, 0, cfg->crlf, false,
                                         &sp)) {
                atomic_store_explicit(&out->found_any, 1, memory_order_relaxed);
                emit_path_line_batched(sw, cfg, out, display_path, display_len);
            }
            return;
        }

        // Fast path 3: --files-without-match
        if (CRG_UNLIKELY(cfg->files_without_match)) {
            crg_match_span_t sp;
            if (!crg_pattern_find_next_ex(pat, sw->pat_scratch, buf, search_len, 0, cfg->crlf,
                                          false, &sp)) {
                atomic_store_explicit(&out->found_any, 1, memory_order_relaxed);
                if (cfg->quiet) {
                    atomic_store_explicit(stop_flag, 1, memory_order_relaxed);
                } else {
                    emit_path_line_batched(sw, cfg, out, display_path, display_len);
                }
            }
            return;
        }

        // Fast path 4: -c (--count) without --count-matches / -o / --max-count / --stop-on-nonmatch
        if (CRG_UNLIKELY(cfg->count_only && !effective_count_matches && cfg->max_count == 0 &&
                         !cfg->stop_on_nonmatch)) {
            uint64_t count = 0;
            size_t pos = 0;
            const crg_lit_finder_t *dlit = crg_pattern_direct_lit(pat);
            if (CRG_LIKELY(dlit != nullptr)) {
                const size_t nlen = dlit->len;
                bool use_probe = has_probe_sp;
                while (pos < search_len) {
                    size_t m_end;
                    if (use_probe) {
                        m_end = probe_sp.end;
                        use_probe = false;
                    } else {
                        const char *hit = crg_simd_find_lit(dlit, buf + pos, search_len - pos);
                        if (hit == nullptr) {
                            break;
                        }
                        m_end = (size_t)(hit - buf) + nlen;
                    }
                    count++;
                    const char *nl = crg_simd_memchr(buf + m_end, '\n', search_len - m_end);
                    if (nl == nullptr) {
                        break;
                    }
                    pos = (size_t)(nl - buf) + 1;
                }
            } else {
                crg_match_span_t sp;
                bool use_probe = has_probe_sp;
                while (pos < search_len) {
                    if (use_probe) {
                        sp = probe_sp;
                        use_probe = false;
                    } else if (!crg_pattern_find_next_ex(pat, sw->pat_scratch, buf, search_len, pos,
                                                         cfg->crlf, false, &sp)) {
                        break;
                    }
                    count++;
                    const char *nl = crg_simd_memchr(buf + sp.end, '\n', search_len - sp.end);
                    if (nl == nullptr) {
                        break;
                    }
                    pos = (size_t)(nl - buf) + 1;
                }
            }
            if (count > 0) {
                atomic_store_explicit(&out->found_any, 1, memory_order_relaxed);
                emit_count_line_batched(sw, cfg, out, display_path, display_len, count);
            } else if (cfg->include_zero && !is_streaming_chunk && !cfg->quiet) {
                emit_count_line_batched(sw, cfg, out, display_path, display_len, 0);
            }
            return;
        }
    }

    // -------------------------------------------------------------------------
    // Standard SIMD-jumping single-line match loop with lazy line counting
    // -------------------------------------------------------------------------
    const bool emit_lines = !cfg->quiet && !cfg->files_with_matches && !cfg->files_without_match &&
                            !cfg->count_only && !effective_count_matches;
    const bool emit_heading = emit_lines && cfg->heading && cfg->show_filename && !cfg->vimgrep &&
                              !cfg->json_output && !is_streaming_chunk;
    const bool need_line_no =
        emit_lines && (cfg->show_line_number || cfg->vimgrep || cfg->json_output);
    const bool need_all_spans = cfg->use_color || cfg->only_matching || cfg->vimgrep ||
                                cfg->json_output || effective_count_matches || track_stats;

    crg_emit_state_t st = {
        .emit_lines = emit_lines,
        .emit_heading = emit_heading,
        .heading_emitted = false,
        .has_emitted_any = false,
        .has_context = (cfg->before_ctx > 0 || cfg->after_ctx > 0),
        .last_emitted_end = 0,
        .after_pos = 0,
        .after_line_no = base_line_no,
        .pending_after = 0,
        .base_byte_off = base_byte_off,
        .display_path = display_path,
        .display_len = display_len,
        .repl_len = (cfg->replacement != nullptr) ? strlen(cfg->replacement) : 0,
        .line_delim = '\n',
    };

    crg_buf_reset(&sw->out_buf);

    size_t pos = 0;
    size_t last_counted_pos = 0; // invariant: always at a line start (0 or right after '\n')
    size_t prev_match_next_pos = 0;
    uint64_t cur_line_no = base_line_no;
    uint64_t matched_lines = 0;
    uint64_t total_matches = 0;
    size_t bytes_searched = search_len;
    crg_match_span_t sp;

    const crg_lit_finder_t *dlit = crg_pattern_direct_lit(pat);
    bool use_probe = has_probe_sp;
    while (pos < search_len) {
        if (use_probe) {
            sp = probe_sp;
            use_probe = false;
        } else if (dlit != nullptr) {
            const char *hit = crg_simd_find_lit(dlit, buf + pos, search_len - pos);
            if (hit == nullptr) {
                break;
            }
            sp.start = (size_t)(hit - buf);
            sp.end = sp.start + dlit->len;
        } else if (!crg_pattern_find_next_ex(pat, sw->pat_scratch, buf, search_len, pos, cfg->crlf,
                                             false, &sp)) {
            break;
        }
        if (CRG_UNLIKELY(atomic_load_explicit(stop_flag, memory_order_relaxed) != 0)) {
            return;
        }

        // Locate start of line containing sp.start (bounded by last_counted_pos)
        size_t line_start = last_counted_pos;
        if (sp.start > last_counted_pos) {
            const char *prev_nl =
                crg_simd_memrchr(buf + last_counted_pos, '\n', sp.start - last_counted_pos);
            if (prev_nl != nullptr) {
                line_start = (size_t)(prev_nl - buf) + 1;
            }
        }

        // --stop-on-nonmatch: if we skipped at least one non-matching line after a match, stop!
        if (CRG_UNLIKELY(cfg->stop_on_nonmatch && matched_lines > 0 &&
                         line_start > prev_match_next_pos)) {
            bytes_searched = prev_match_next_pos;
            break;
        }

        // Lazy SIMD newline count only when line numbers are needed
        if (need_line_no && line_start > last_counted_pos) {
            cur_line_no += crg_simd_count_nl(buf + last_counted_pos, line_start - last_counted_pos);
        }
        last_counted_pos = line_start;

        // Single-line bounds
        const char *nl = crg_simd_memchr(buf + sp.end, '\n', search_len - sp.end);
        size_t raw_end = (nl != nullptr) ? (size_t)(nl - buf) : search_len;
        size_t next_pos = (nl != nullptr) ? (raw_end + 1) : search_len;
        size_t raw_len = next_pos - line_start;
        size_t line_len = raw_end - line_start;
        if (line_len > 0 && buf[line_start + line_len - 1] == '\r') {
            line_len--;
        }

        crg_match_span_t first_rel = {
            .start = sp.start - line_start,
            .end = sp.end - line_start,
        };
        if (first_rel.end > line_len) {
            first_rel.end = line_len;
        }
        if (first_rel.start > first_rel.end) {
            first_rel.start = first_rel.end;
        }

        crg_match_span_t stack_spans[64];
        crg_match_span_t *heap_spans = nullptr;
        const crg_match_span_t *spans_ptr = stack_spans;
        size_t span_count = 1;

        if (need_all_spans) {
            span_count = collect_line_spans(pat, sw->pat_scratch, buf + line_start, line_len,
                                            cfg->crlf, first_rel, stack_spans, &heap_spans);
            spans_ptr = (heap_spans != nullptr) ? heap_spans : stack_spans;
        } else {
            stack_spans[0] = first_rel;
        }

        matched_lines++;
        total_matches += span_count;

        if (emit_lines) {
            flush_after_context(&st, sw, cfg, buf, search_len, line_start);
            emit_before_context_and_sep(&st, sw, cfg, buf, line_start, cur_line_no);
            emit_matched_single_line(&st, sw, cfg, pat, cur_line_no, line_start, buf + line_start,
                                     raw_len, line_len, spans_ptr, span_count);
            st.last_emitted_end = next_pos;
            st.has_emitted_any = true;
            st.after_pos = next_pos;
            st.after_line_no = cur_line_no + 1;
            st.pending_after = cfg->after_ctx;
        }

        free(heap_spans);

        prev_match_next_pos = next_pos;
        cur_line_no++;
        last_counted_pos = next_pos;
        pos = next_pos;

        if (cfg->max_count > 0 && matched_lines >= cfg->max_count) {
            bytes_searched = pos;
            break;
        }
    }

    if (emit_lines) {
        flush_after_context(&st, sw, cfg, buf, search_len, search_len);
    }

    finalize_search_result(cfg, pat, out, sw, buf, len, bytes_searched, display_path, display_len,
                           emit_heading, is_streaming_chunk, track_stats, has_later_nul,
                           later_nul_off, search_len, binary_quit, matched_lines, total_matches,
                           st.heading_emitted, stop_flag);
}

void crg_search_buffer(const crg_config_t *cfg, const crg_pattern_t *pat, crg_output_t *out,
                       crg_search_worker_t *sw, const char *buf, size_t len,
                       const char *display_path, size_t display_len, bool is_explicit,
                       _Atomic uint8_t *stop_flag) {
    if (CRG_UNLIKELY(cfg->has_max_bytes && (uint64_t)len > cfg->max_bytes)) {
        len = (size_t)cfg->max_bytes;
    }
    search_buffer_impl(cfg, pat, out, sw, buf, len, display_path, display_len, is_explicit, 1, 0,
                       true, true, false, true, stop_flag);
}

// -----------------------------------------------------------------------------
// Compressed stream / file decompression helper (-z / --search-zip)
// -----------------------------------------------------------------------------

constexpr size_t CRG_COMP_MAX_IN = 256ULL * 1024ULL * 1024ULL; // 256 MiB compressed input cap

static void search_compressed_fd(const crg_config_t *cfg, const crg_pattern_t *pat,
                                 crg_output_t *out, crg_search_worker_t *sw, int fd,
                                 size_t already_read, const char *display_path, size_t display_len,
                                 bool is_explicit, crg_comp_kind_t kind,
                                 _Atomic uint8_t *stop_flag) {
    size_t max_in = CRG_COMP_MAX_IN;
    if (cfg->max_filesize > 0 && cfg->max_filesize < (uint64_t)max_in) {
        max_in = (size_t)cfg->max_filesize;
    }

    size_t cap = (already_read > 4096u) ? already_read : 4096u;
    if (cap > max_in) {
        cap = max_in;
    }
    uint8_t *comp = (uint8_t *)malloc(cap);
    if (CRG_UNLIKELY(comp == nullptr)) {
        if (!cfg->no_messages && (is_explicit || cfg->show_errors)) {
            fprintf(stderr, "crg: %s: out of memory\n", display_path);
        }
        if (is_explicit) {
            atomic_store_explicit(&out->had_error, 1, memory_order_relaxed);
        }
        return;
    }

    size_t comp_len = already_read;
    if (comp_len > cap) {
        free(comp);
        if (!cfg->no_messages && (is_explicit || cfg->show_errors)) {
            fprintf(stderr, "crg: %s: compressed input exceeded size limit\n", display_path);
        }
        if (is_explicit) {
            atomic_store_explicit(&out->had_error, 1, memory_order_relaxed);
        }
        return;
    }
    if (already_read > 0 && sw->read_buf != nullptr) {
        memcpy(comp, sw->read_buf, already_read);
    }

    for (;;) {
        if (CRG_UNLIKELY(atomic_load_explicit(stop_flag, memory_order_relaxed) != 0)) {
            free(comp);
            return;
        }
        if (comp_len == cap) {
            if (cap >= max_in) {
                uint8_t extra_probe = 0;
                ssize_t pn = read(fd, &extra_probe, 1);
                if (pn > 0) {
                    free(comp);
                    if (!cfg->no_messages && (is_explicit || cfg->show_errors)) {
                        fprintf(stderr, "crg: %s: compressed input exceeded size limit\n",
                                display_path);
                    }
                    if (is_explicit) {
                        atomic_store_explicit(&out->had_error, 1, memory_order_relaxed);
                    }
                    return;
                }
                break;
            }
            size_t ncap = 0;
            if (ckd_mul(&ncap, cap, (size_t)2) || ncap > max_in) {
                ncap = max_in;
            }
            uint8_t *nc = (uint8_t *)realloc(comp, ncap);
            if (CRG_UNLIKELY(nc == nullptr)) {
                free(comp);
                if (!cfg->no_messages && (is_explicit || cfg->show_errors)) {
                    fprintf(stderr, "crg: %s: out of memory\n", display_path);
                }
                if (is_explicit) {
                    atomic_store_explicit(&out->had_error, 1, memory_order_relaxed);
                }
                return;
            }
            comp = nc;
            cap = ncap;
        }

        ssize_t n = read(fd, comp + comp_len, cap - comp_len);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            int saved = errno;
            free(comp);
            if (!cfg->no_messages && (is_explicit || cfg->show_errors)) {
                fprintf(stderr, "crg: %s: %s\n", display_path, strerror(saved));
            }
            if (is_explicit) {
                atomic_store_explicit(&out->had_error, 1, memory_order_relaxed);
            }
            return;
        }
        if (n == 0) {
            break;
        }
        comp_len += (size_t)n;
    }

    crg_decomp_opts_t dopts = {
        .max_output = CRG_DECOMP_DEFAULT_MAX_OUT,
        .max_ratio = CRG_DECOMP_DEFAULT_MAX_RATIO,
        .ratio_grace = CRG_DECOMP_DEFAULT_RATIO_GRACE,
        .has_stop_after = cfg->has_max_bytes,
        .stop_after = (cfg->max_bytes > (uint64_t)SIZE_MAX) ? SIZE_MAX : (size_t)cfg->max_bytes,
    };

    uint8_t *decomp = nullptr;
    size_t decomp_len = 0;
    crg_decomp_status_t st = crg_decompress(kind, comp, comp_len, &dopts, &decomp, &decomp_len);
    free(comp);

    if (CRG_UNLIKELY(st != CRG_DECOMP_OK)) {
        if (!cfg->no_messages && (is_explicit || cfg->show_errors)) {
            fprintf(stderr, "crg: %s: %s\n", display_path, crg_decomp_strerror(st));
        }
        if (is_explicit) {
            atomic_store_explicit(&out->had_error, 1, memory_order_relaxed);
        }
        return;
    }

    const char *text = (decomp != nullptr) ? (const char *)decomp : "";
    crg_search_buffer(cfg, pat, out, sw, text, decomp_len, display_path, display_len, is_explicit,
                      stop_flag);
    free(decomp);
}

// -----------------------------------------------------------------------------
// Stream / pipe / fd search (crg_search_fd)
// -----------------------------------------------------------------------------

static void search_fd_with_prefix(const crg_config_t *cfg, const crg_pattern_t *pat,
                                  crg_output_t *out, crg_search_worker_t *sw, int fd,
                                  size_t already_read, const char *display_path, size_t display_len,
                                  bool is_explicit, _Atomic uint8_t *stop_flag) {
    if (!ensure_read_buf(sw, CRG_READ_INIT_CAP, already_read)) {
        return;
    }

    size_t total = already_read;

    // -z / --search-zip: sniff magic bytes on stdin / pipes before applying --max-bytes or streaming
    if (CRG_UNLIKELY(cfg->search_zip)) {
        while (total < 4u) {
            ssize_t n = read(fd, sw->read_buf + total, CRG_READ_INIT_CAP - total);
            if (n < 0) {
                if (errno == EINTR) {
                    continue;
                }
                if (!cfg->no_messages && (is_explicit || cfg->show_errors)) {
                    fprintf(stderr, "crg: %s: %s\n", display_path, strerror(errno));
                }
                if (is_explicit) {
                    atomic_store_explicit(&out->had_error, 1, memory_order_relaxed);
                }
                return;
            }
            if (n == 0) {
                break;
            }
            total += (size_t)n;
        }
        crg_comp_kind_t ckind = crg_detect_compression(sw->read_buf, total);
        if (ckind != CRG_COMP_NONE) {
            search_compressed_fd(cfg, pat, out, sw, fd, total, display_path, display_len,
                                 is_explicit, ckind, stop_flag);
            return;
        }
    }

    const bool is_multiline = cfg->multiline || crg_pattern_is_multiline(pat);
    const bool can_stream = !is_multiline && !cfg->count_only && !cfg->count_matches &&
                            !cfg->files_with_matches && !cfg->files_without_match &&
                            !cfg->json_output && !cfg->heading && cfg->before_ctx == 0 &&
                            cfg->after_ctx == 0 && cfg->max_count == 0 && !cfg->stop_on_nonmatch &&
                            !cfg->null_data && crg_pattern_and_count(pat) == 0;

    uint64_t total_read = (uint64_t)total;
    if (CRG_UNLIKELY(cfg->has_max_bytes && total_read >= cfg->max_bytes)) {
        total = (size_t)cfg->max_bytes;
        search_buffer_impl(cfg, pat, out, sw, sw->read_buf, total, display_path, display_len,
                           is_explicit, 1, 0, true, true, false, true, stop_flag);
        return;
    }

    uint64_t base_line_no = 1;
    uint64_t base_byte_off = 0;
    bool first_chunk = true;
    bool streamed_any = false;

    for (;;) {
        if (CRG_UNLIKELY(atomic_load_explicit(stop_flag, memory_order_relaxed) != 0)) {
            return;
        }
        if (CRG_UNLIKELY(cfg->has_max_bytes && total_read >= cfg->max_bytes)) {
            break;
        }
        if (total == sw->read_cap) {
            if (!ensure_read_buf(sw, sw->read_cap + CRG_READ_INIT_CAP, total)) {
                return;
            }
        }
        size_t to_read = sw->read_cap - total;
        if (CRG_UNLIKELY(cfg->has_max_bytes)) {
            uint64_t rem_bytes = cfg->max_bytes - total_read;
            if ((uint64_t)to_read > rem_bytes) {
                to_read = (size_t)rem_bytes;
            }
        }
        ssize_t n = read(fd, sw->read_buf + total, to_read);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            if (!cfg->no_messages && (is_explicit || cfg->show_errors)) {
                fprintf(stderr, "crg: %s: %s\n", display_path, strerror(errno));
            }
            if (is_explicit) {
                atomic_store_explicit(&out->had_error, 1, memory_order_relaxed);
            }
            return;
        }
        if (n == 0) {
            break;
        }
        total += (size_t)n;
        total_read += (uint64_t)n;

        if (can_stream && total >= CRG_STREAM_FLUSH_SIZE) {
            const char *last_nl = crg_simd_memrchr(sw->read_buf, '\n', total);
            if (last_nl != nullptr) {
                size_t cut = (size_t)(last_nl - sw->read_buf) + 1;
                if (first_chunk && cfg->binary_mode != CRG_BINARY_TEXT) {
                    size_t check_len = (cut < CRG_BINARY_CHECK_LEN) ? cut : CRG_BINARY_CHECK_LEN;
                    const char *nul = crg_simd_memchr(sw->read_buf, 0, check_len);
                    if (CRG_UNLIKELY(nul != nullptr)) {
                        (void)handle_binary_buffer_from_start(
                            cfg, pat, out, sw, sw->read_buf, cut, display_path, display_len,
                            is_explicit, (size_t)(nul - sw->read_buf),
                            cfg->stats || cfg->json_output, stop_flag);
                        return;
                    }
                }
                search_buffer_impl(cfg, pat, out, sw, sw->read_buf, cut, display_path, display_len,
                                   is_explicit, base_line_no, base_byte_off, first_chunk, false,
                                   true, first_chunk, stop_flag);
                if (cfg->show_line_number || cfg->vimgrep || cfg->json_output) {
                    base_line_no += crg_simd_count_nl(sw->read_buf, cut);
                }
                base_byte_off += (uint64_t)cut;
                size_t rem = total - cut;
                if (rem > 0) {
                    memmove(sw->read_buf, sw->read_buf + cut, rem);
                }
                total = rem;
                first_chunk = false;
                streamed_any = true;
            }
        }
    }

    if (streamed_any && total == 0) {
        return;
    }

    search_buffer_impl(cfg, pat, out, sw, sw->read_buf, total, display_path, display_len,
                       is_explicit, base_line_no, base_byte_off, first_chunk, first_chunk,
                       streamed_any, first_chunk, stop_flag);

    if (CRG_UNLIKELY(sw->read_cap > CRG_READ_MAX_PERSISTENT_CAP)) {
        free(sw->read_buf);
        sw->read_buf = nullptr;
        sw->read_cap = 0;
    }
}

void crg_search_fd(const crg_config_t *cfg, const crg_pattern_t *pat, crg_output_t *out,
                   crg_search_worker_t *sw, int fd, const char *display_path, size_t display_len,
                   bool is_explicit, _Atomic uint8_t *stop_flag) {
    search_fd_with_prefix(cfg, pat, out, sw, fd, 0, display_path, display_len, is_explicit,
                          stop_flag);
}

// -----------------------------------------------------------------------------
// Parallel single-huge-file pread() search (>= 4 MiB explicit regular file)
// Bounded ordered sliding-window ring flush: <= ~5-7 MiB peak RSS even when
// 100% of lines match, while keeping all cores saturated and preserving exact
// line ordering and -n line numbers!
// -----------------------------------------------------------------------------

typedef struct crg_huge_ctx crg_huge_ctx_t;

typedef struct {
    size_t eff_start;
    size_t eff_end;
    uint64_t base_line_no; // stores nl_count during Phase 1, then prefix-summed 1-based line no
} crg_huge_slice_meta_t;

typedef struct {
    alignas(CRG_CACHE_LINE) crg_buf_t out_buf;
    uint64_t matched_lines;
    uint64_t total_matches;
    bool ready;
} crg_huge_slot_t;

typedef struct {
    alignas(CRG_CACHE_LINE) uint32_t idx;
    uint32_t phase1_start;
    uint32_t phase1_end;
    uint64_t matched_lines;
    uint64_t total_matches;
    bool io_error;
    int io_errno;
    crg_search_worker_t own_sw;
    crg_huge_ctx_t *hctx;
} crg_huge_worker_t;

struct crg_huge_ctx {
    const crg_config_t *cfg;
    const crg_pattern_t *pat;
    int fd;
    size_t fsize;
    size_t data_offset; // 3 if UTF-8 BOM skipped, else 0
    const char *display_path;
    size_t display_len;
    uint32_t num_workers;
    uint32_t num_slices;
    bool need_line_no;
    bool effective_count_matches;
    bool emit_lines;
    bool stop_on_first_match;
    _Atomic uint8_t *ext_stop;
    alignas(CRG_CACHE_LINE) _Atomic uint8_t local_stop;
    alignas(CRG_CACHE_LINE) _Atomic uint32_t agg_next_seq;

    crg_huge_slice_meta_t *slices; // allocated only when need_line_no == true

    // Phase 1 barrier (only when need_line_no == true)
    pthread_mutex_t bar_mu;
    pthread_cond_t bar_main_cv;
    pthread_cond_t bar_workers_cv;
    uint32_t phase1_done;
    bool phase2_ready;

    // Bounded ordered output ring (only when emit_lines == true)
    alignas(CRG_CACHE_LINE) pthread_mutex_t ring_mu;
    pthread_cond_t space_cv;
    pthread_cond_t ready_cv;
    uint32_t next_seq;
    uint32_t flush_seq;
    uint32_t active_workers;
    bool workers_done;
    crg_huge_slot_t slots[CRG_HUGE_RING_SLOTS];

    crg_huge_worker_t workers[CRG_HUGE_MAX_THREADS];
};

static bool can_parallel_huge_file(const crg_config_t *cfg, const crg_pattern_t *pat, size_t fsize,
                                   bool is_explicit) {
    return is_explicit && cfg->path_count == 1 && cfg->threads != 1 &&
           fsize >= CRG_HUGE_FILE_THRESHOLD && cfg->mmap_mode != CRG_MMAP_ALWAYS &&
           !cfg->multiline && !crg_pattern_is_multiline(pat) && !cfg->has_max_count &&
           cfg->max_count == 0 && !cfg->stop_on_nonmatch && !cfg->null_data && !cfg->json_output &&
           cfg->before_ctx == 0 && cfg->after_ctx == 0 && !cfg->files_without_match &&
           !cfg->heading && cfg->binary_mode != CRG_BINARY_SEARCH &&
           crg_pattern_and_count(pat) == 0;
}

static uint32_t huge_file_thread_count(const crg_config_t *cfg, size_t len) {
    uint32_t max_t = CRG_HUGE_MAX_THREADS;
    if (cfg->threads > 0) {
        if (cfg->threads < max_t) {
            max_t = cfg->threads;
        }
    } else {
        long ncpu = 1;
#if defined(__APPLE__)
        int32_t logical_cpu = 0;
        size_t sz = sizeof(logical_cpu);
        if (sysctlbyname("hw.logicalcpu", &logical_cpu, &sz, nullptr, 0) == 0 && logical_cpu > 0) {
            ncpu = (long)logical_cpu;
        } else {
            ncpu = sysconf(_SC_NPROCESSORS_ONLN);
        }
#else
        ncpu = sysconf(_SC_NPROCESSORS_ONLN);
#endif
        if (ncpu < 1) {
            ncpu = 1;
        }
        if ((uint64_t)ncpu < (uint64_t)max_t) {
            max_t = (uint32_t)ncpu;
        }
    }
    if (max_t < 2) {
        return 1;
    }
    size_t by_size = len / CRG_HUGE_CHUNK_TARGET;
    if (by_size < 2) {
        by_size = 2;
    }
    if (by_size > (size_t)max_t) {
        by_size = (size_t)max_t;
    }
    return (uint32_t)by_size;
}

static ssize_t pread_all_at(int fd, char *buf, size_t want, size_t off) {
    size_t got = 0;
    while (got < want) {
        ssize_t n = pread(fd, buf + got, want - got, (off_t)(off + got));
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return -1;
        }
        if (n == 0) {
            break;
        }
        got += (size_t)n;
    }
    return (ssize_t)got;
}

static void search_block_line_by_line(const crg_config_t *cfg, const crg_pattern_t *pat,
                                      crg_search_worker_t *sw, const char *buf, size_t len,
                                      const char *display_path, size_t display_len,
                                      uint64_t *cur_line_no_io, uint64_t base_byte_off,
                                      bool emit_lines, bool effective_count_matches,
                                      bool track_stats, _Atomic uint8_t *local_stop,
                                      uint64_t *io_matched_lines, uint64_t *io_total_matches) {
    const bool need_all_spans = !cfg->invert_match &&
                                (cfg->use_color || cfg->only_matching || cfg->vimgrep ||
                                 effective_count_matches || track_stats);
    uint64_t cur_line_no = *cur_line_no_io;
    crg_emit_state_t st = {
        .emit_lines = emit_lines,
        .emit_heading = false,
        .heading_emitted = true,
        .has_emitted_any = false,
        .has_context = false,
        .last_emitted_end = 0,
        .after_pos = 0,
        .after_line_no = cur_line_no,
        .pending_after = 0,
        .base_byte_off = base_byte_off,
        .display_path = display_path,
        .display_len = display_len,
        .repl_len = (cfg->replacement != nullptr) ? strlen(cfg->replacement) : 0,
        .line_delim = '\n',
    };

    uint64_t matched_lines = 0;
    uint64_t total_matches = 0;
    size_t pos = 0;

    while (pos < len) {
        if (CRG_UNLIKELY(atomic_load_explicit(local_stop, memory_order_relaxed) != 0)) {
            break;
        }
        const char *nl = crg_simd_memchr(buf + pos, '\n', len - pos);
        size_t raw_end = (nl != nullptr) ? (size_t)(nl - buf) : len;
        size_t next_pos = (nl != nullptr) ? (raw_end + 1) : len;
        size_t raw_len = next_pos - pos;
        size_t line_len = raw_end - pos;
        if (line_len > 0 && buf[pos + line_len - 1] == '\r') {
            line_len--;
        }

        crg_match_span_t first_sp = {0, 0};
        bool pat_matched = crg_pattern_find_in_line_ex(pat, sw->pat_scratch, buf + pos, line_len, 0,
                                                       cfg->crlf, false, &first_sp);
        bool is_match = cfg->invert_match ? !pat_matched : pat_matched;

        if (is_match) {
            matched_lines++;

            crg_match_span_t stack_spans[64];
            crg_match_span_t *heap_spans = nullptr;
            const crg_match_span_t *spans_ptr = nullptr;
            size_t span_count = 0;

            if (cfg->invert_match) {
                total_matches++;
            } else if (need_all_spans) {
                span_count = collect_line_spans(pat, sw->pat_scratch, buf + pos, line_len,
                                                cfg->crlf, first_sp, stack_spans, &heap_spans);
                spans_ptr = (heap_spans != nullptr) ? heap_spans : stack_spans;
                total_matches += span_count;
            } else {
                stack_spans[0] = first_sp;
                spans_ptr = stack_spans;
                span_count = 1;
                total_matches++;
            }

            if (emit_lines) {
                emit_matched_single_line(&st, sw, cfg, pat, cur_line_no, pos, buf + pos, raw_len,
                                         line_len, spans_ptr, span_count);
            }
            free(heap_spans);
        } else if (cfg->passthru && emit_lines) {
            crg_fmt_context_line(&sw->out_buf, cfg, display_path, display_len, cur_line_no,
                                 base_byte_off + (uint64_t)pos, buf + pos, line_len);
        }

        pos = next_pos;
        cur_line_no++;
    }

    *cur_line_no_io = cur_line_no;
    *io_matched_lines += matched_lines;
    *io_total_matches += total_matches;
}

static void search_block_single_line(const crg_config_t *cfg, const crg_pattern_t *pat,
                                     crg_search_worker_t *sw, const char *buf, size_t len,
                                     const char *display_path, size_t display_len,
                                     uint64_t *cur_line_no_io, uint64_t base_byte_off,
                                     bool emit_lines, bool need_line_no,
                                     bool effective_count_matches, bool track_stats,
                                     _Atomic uint8_t *local_stop, uint64_t *io_matched_lines,
                                     uint64_t *io_total_matches) {
    const bool need_all_spans = cfg->use_color || cfg->only_matching || cfg->vimgrep ||
                                effective_count_matches || track_stats;
    uint64_t cur_line_no = *cur_line_no_io;

    crg_emit_state_t st = {
        .emit_lines = emit_lines,
        .emit_heading = false,
        .heading_emitted = true,
        .has_emitted_any = false,
        .has_context = false,
        .last_emitted_end = 0,
        .after_pos = 0,
        .after_line_no = cur_line_no,
        .pending_after = 0,
        .base_byte_off = base_byte_off,
        .display_path = display_path,
        .display_len = display_len,
        .repl_len = (cfg->replacement != nullptr) ? strlen(cfg->replacement) : 0,
        .line_delim = '\n',
    };

    size_t pos = 0;
    size_t last_counted_pos = 0;
    uint64_t matched_lines = 0;
    uint64_t total_matches = 0;
    crg_match_span_t sp;

    while (pos < len &&
           crg_pattern_find_next_ex(pat, sw->pat_scratch, buf, len, pos, cfg->crlf, false, &sp)) {
        if (CRG_UNLIKELY(atomic_load_explicit(local_stop, memory_order_relaxed) != 0)) {
            break;
        }

        size_t line_start = last_counted_pos;
        if (sp.start > last_counted_pos) {
            const char *prev_nl =
                crg_simd_memrchr(buf + last_counted_pos, '\n', sp.start - last_counted_pos);
            if (prev_nl != nullptr) {
                line_start = (size_t)(prev_nl - buf) + 1;
            }
        }

        if (need_line_no && line_start > last_counted_pos) {
            cur_line_no += crg_simd_count_nl(buf + last_counted_pos, line_start - last_counted_pos);
        }
        last_counted_pos = line_start;

        const char *nl = crg_simd_memchr(buf + sp.end, '\n', len - sp.end);
        size_t raw_end = (nl != nullptr) ? (size_t)(nl - buf) : len;
        size_t next_pos = (nl != nullptr) ? (raw_end + 1) : len;
        size_t raw_len = next_pos - line_start;
        size_t line_len = raw_end - line_start;
        if (line_len > 0 && buf[line_start + line_len - 1] == '\r') {
            line_len--;
        }

        crg_match_span_t first_rel = {
            .start = sp.start - line_start,
            .end = sp.end - line_start,
        };
        if (first_rel.end > line_len) {
            first_rel.end = line_len;
        }
        if (first_rel.start > first_rel.end) {
            first_rel.start = first_rel.end;
        }

        crg_match_span_t stack_spans[64];
        crg_match_span_t *heap_spans = nullptr;
        const crg_match_span_t *spans_ptr = stack_spans;
        size_t span_count = 1;

        if (need_all_spans) {
            span_count = collect_line_spans(pat, sw->pat_scratch, buf + line_start, line_len,
                                            cfg->crlf, first_rel, stack_spans, &heap_spans);
            spans_ptr = (heap_spans != nullptr) ? heap_spans : stack_spans;
        } else {
            stack_spans[0] = first_rel;
        }

        matched_lines++;
        total_matches += span_count;

        if (emit_lines) {
            emit_matched_single_line(&st, sw, cfg, pat, cur_line_no, line_start, buf + line_start,
                                     raw_len, line_len, spans_ptr, span_count);
        }

        free(heap_spans);

        cur_line_no++;
        last_counted_pos = next_pos;
        pos = next_pos;
    }

    if (need_line_no && last_counted_pos < len) {
        cur_line_no += crg_simd_count_nl(buf + last_counted_pos, len - last_counted_pos);
    }

    *cur_line_no_io = cur_line_no;
    *io_matched_lines += matched_lines;
    *io_total_matches += total_matches;
}

static void huge_process_block(crg_huge_ctx_t *hctx, crg_search_worker_t *sw, const char *block,
                               size_t block_len, size_t block_file_off, uint64_t *cur_line_no_io,
                               uint64_t *io_matched_lines, uint64_t *io_total_matches) {
    const crg_config_t *cfg = hctx->cfg;
    const crg_pattern_t *pat = hctx->pat;

    if (block_len == 0) {
        return;
    }

    if (hctx->stop_on_first_match) {
        if (cfg->invert_match) {
            size_t pos = 0;
            while (pos < block_len) {
                if (CRG_UNLIKELY(atomic_load_explicit(&hctx->local_stop, memory_order_relaxed) !=
                                 0)) {
                    return;
                }
                const char *nl = crg_simd_memchr(block + pos, '\n', block_len - pos);
                size_t raw_end = (nl != nullptr) ? (size_t)(nl - block) : block_len;
                size_t next_pos = (nl != nullptr) ? (raw_end + 1) : block_len;
                size_t line_len = raw_end - pos;
                if (line_len > 0 && block[pos + line_len - 1] == '\r') {
                    line_len--;
                }
                crg_match_span_t sp;
                if (!crg_pattern_find_in_line_ex(pat, sw->pat_scratch, block + pos, line_len, 0,
                                                 cfg->crlf, false, &sp)) {
                    *io_matched_lines = 1;
                    *io_total_matches = 1;
                    atomic_store_explicit(&hctx->local_stop, 1, memory_order_relaxed);
                    return;
                }
                pos = next_pos;
            }
        } else {
            crg_match_span_t sp;
            if (crg_pattern_find_next_ex(pat, sw->pat_scratch, block, block_len, 0, cfg->crlf,
                                         false, &sp)) {
                *io_matched_lines = 1;
                *io_total_matches = 1;
                atomic_store_explicit(&hctx->local_stop, 1, memory_order_relaxed);
            }
        }
        return;
    }

    if (cfg->count_only && !hctx->effective_count_matches && !cfg->invert_match && !cfg->stats) {
        uint64_t count = 0;
        size_t pos = 0;
        crg_match_span_t sp;
        while (pos < block_len &&
               crg_pattern_find_next_ex(pat, sw->pat_scratch, block, block_len, pos, cfg->crlf,
                                        false, &sp)) {
            count++;
            const char *nl = crg_simd_memchr(block + sp.end, '\n', block_len - sp.end);
            if (nl == nullptr) {
                break;
            }
            pos = (size_t)(nl - block) + 1;
        }
        *io_matched_lines += count;
        *io_total_matches += count;
        return;
    }

    uint64_t base_byte_off = (uint64_t)(block_file_off - hctx->data_offset);

    if (cfg->invert_match || cfg->passthru) {
        search_block_line_by_line(cfg, pat, sw, block, block_len, hctx->display_path,
                                  hctx->display_len, cur_line_no_io, base_byte_off,
                                  hctx->emit_lines, hctx->effective_count_matches, cfg->stats,
                                  &hctx->local_stop, io_matched_lines, io_total_matches);
        return;
    }

    search_block_single_line(cfg, pat, sw, block, block_len, hctx->display_path, hctx->display_len,
                             cur_line_no_io, base_byte_off, hctx->emit_lines, hctx->need_line_no,
                             hctx->effective_count_matches, cfg->stats, &hctx->local_stop,
                             io_matched_lines, io_total_matches);
}

// Grow per-thread streaming buffer when a single line exceeds current capacity.
static bool huge_grow_pbuf(char **buf_io, size_t *cap_io) {
    size_t ncap = 0;
    if (ckd_mul(&ncap, *cap_io, (size_t)2)) {
        return false;
    }
    char *nb = (char *)realloc(*buf_io, ncap);
    if (CRG_UNLIKELY(nb == nullptr)) {
        return false;
    }
    *buf_io = nb;
    *cap_io = ncap;
    return true;
}

CRG_INLINE size_t huge_slice_raw_start(const crg_huge_ctx_t *hctx, uint32_t seq) {
    return hctx->data_offset + (size_t)seq * CRG_HUGE_SLICE_SIZE;
}

CRG_INLINE size_t huge_slice_raw_end(const crg_huge_ctx_t *hctx, uint32_t seq) {
    if (seq + 1u >= hctx->num_slices) {
        return hctx->fsize;
    }
    size_t end = hctx->data_offset + (size_t)(seq + 1u) * CRG_HUGE_SLICE_SIZE;
    return (end < hctx->fsize) ? end : hctx->fsize;
}

// Phase 1 (only when -n / --vimgrep needs line numbers): compute exact newline-aligned
// [eff_start, eff_end) and newline count for contiguous slice range [range_start, range_end)
// in a single sequential pread() sweep with zero overlapping boundary reads.
static void huge_phase1_range(crg_huge_worker_t *w, char *pbuf, size_t pbuf_cap) {
    crg_huge_ctx_t *hctx = w->hctx;
    const uint32_t range_start = w->phase1_start;
    const uint32_t range_end = w->phase1_end;
    if (range_start >= range_end) {
        return;
    }

    const int fd = hctx->fd;
    const size_t fsize = hctx->fsize;
    const uint32_t num_slices = hctx->num_slices;

    // 1. Determine eff_start of range_start
    size_t eff_start = hctx->data_offset;
    size_t buf_len = 0;
    size_t file_pos = hctx->data_offset;
    if (range_start > 0) {
        size_t scan = huge_slice_raw_start(hctx, range_start) - 1u;
        eff_start = fsize;
        while (scan < fsize) {
            size_t want = fsize - scan;
            if (want > pbuf_cap) {
                want = pbuf_cap;
            }
            ssize_t got = pread_all_at(fd, pbuf, want, scan);
            if (got <= 0) {
                if (got < 0) {
                    w->io_error = true;
                    w->io_errno = errno;
                }
                break;
            }
            const char *nl = crg_simd_memchr(pbuf, '\n', (size_t)got);
            if (nl != nullptr) {
                size_t nl_off = (size_t)(nl - pbuf);
                eff_start = scan + nl_off + 1u;
                buf_len = (size_t)got - (nl_off + 1u);
                if (buf_len > 0) {
                    memmove(pbuf, pbuf + nl_off + 1u, buf_len);
                }
                file_pos = scan + (size_t)got;
                break;
            }
            scan += (size_t)got;
        }
    }

    // 2. Skip any leading slices completely covered by a huge preceding line
    uint32_t cur_s = range_start;
    while (cur_s < range_end && cur_s + 1u < num_slices &&
           eff_start >= huge_slice_raw_end(hctx, cur_s)) {
        hctx->slices[cur_s].eff_start = eff_start;
        hctx->slices[cur_s].eff_end = eff_start;
        hctx->slices[cur_s].base_line_no = 0;
        cur_s++;
    }
    if (cur_s >= range_end || eff_start >= fsize) {
        while (cur_s < range_end) {
            hctx->slices[cur_s].eff_start = eff_start;
            hctx->slices[cur_s].eff_end = eff_start;
            hctx->slices[cur_s].base_line_no = 0;
            cur_s++;
        }
        return;
    }

    // 3. Stream sequentially through [eff_start .. eff_end(range_end - 1))
    size_t block_off = eff_start;
    size_t slice_start = eff_start;
    uint64_t slice_nl = 0;

    while (cur_s < range_end) {
        if (buf_len == 0) {
            if (file_pos >= fsize) {
                hctx->slices[cur_s].eff_start = slice_start;
                hctx->slices[cur_s].eff_end = fsize;
                hctx->slices[cur_s].base_line_no = slice_nl;
                cur_s++;
                while (cur_s < range_end) {
                    hctx->slices[cur_s].eff_start = fsize;
                    hctx->slices[cur_s].eff_end = fsize;
                    hctx->slices[cur_s].base_line_no = 0;
                    cur_s++;
                }
                return;
            }
            size_t want = fsize - file_pos;
            if (want > pbuf_cap) {
                want = pbuf_cap;
            }
            ssize_t got = pread_all_at(fd, pbuf, want, file_pos);
            if (got <= 0) {
                if (got < 0) {
                    w->io_error = true;
                    w->io_errno = errno;
                }
                hctx->slices[cur_s].eff_start = slice_start;
                hctx->slices[cur_s].eff_end = file_pos;
                hctx->slices[cur_s].base_line_no = slice_nl;
                cur_s++;
                while (cur_s < range_end) {
                    hctx->slices[cur_s].eff_start = file_pos;
                    hctx->slices[cur_s].eff_end = file_pos;
                    hctx->slices[cur_s].base_line_no = 0;
                    cur_s++;
                }
                return;
            }
            buf_len = (size_t)got;
            file_pos += (size_t)got;
        }

        while (cur_s < range_end && buf_len > 0) {
            bool is_last = (cur_s + 1u >= num_slices);
            if (is_last) {
                slice_nl += crg_simd_count_nl(pbuf, buf_len);
                block_off += buf_len;
                buf_len = 0;
                if (file_pos >= fsize) {
                    hctx->slices[cur_s].eff_start = slice_start;
                    hctx->slices[cur_s].eff_end = fsize;
                    hctx->slices[cur_s].base_line_no = slice_nl;
                    cur_s++;
                }
                break;
            }

            size_t target = huge_slice_raw_end(hctx, cur_s);
            if (block_off + buf_len < target) {
                slice_nl += crg_simd_count_nl(pbuf, buf_len);
                block_off += buf_len;
                buf_len = 0;
                break;
            }

            size_t cut_min = (block_off < target) ? ((target - 1u) - block_off) : 0u;
            const char *nl = crg_simd_memchr(pbuf + cut_min, '\n', buf_len - cut_min);
            if (nl != nullptr) {
                size_t proc_len = (size_t)(nl - pbuf) + 1u;
                slice_nl += crg_simd_count_nl(pbuf, proc_len);
                size_t end_off = block_off + proc_len;
                hctx->slices[cur_s].eff_start = slice_start;
                hctx->slices[cur_s].eff_end = end_off;
                hctx->slices[cur_s].base_line_no = slice_nl;
                cur_s++;

                size_t rem = buf_len - proc_len;
                if (rem > 0) {
                    memmove(pbuf, pbuf + proc_len, rem);
                }
                block_off = end_off;
                buf_len = rem;

                while (cur_s < range_end && cur_s + 1u < num_slices &&
                       end_off >= huge_slice_raw_end(hctx, cur_s)) {
                    hctx->slices[cur_s].eff_start = end_off;
                    hctx->slices[cur_s].eff_end = end_off;
                    hctx->slices[cur_s].base_line_no = 0;
                    cur_s++;
                }
                slice_start = end_off;
                slice_nl = 0;
                if (end_off >= fsize) {
                    while (cur_s < range_end) {
                        hctx->slices[cur_s].eff_start = fsize;
                        hctx->slices[cur_s].eff_end = fsize;
                        hctx->slices[cur_s].base_line_no = 0;
                        cur_s++;
                    }
                    return;
                }
            } else {
                slice_nl += crg_simd_count_nl(pbuf, buf_len);
                block_off += buf_len;
                buf_len = 0;
                if (file_pos >= fsize) {
                    hctx->slices[cur_s].eff_start = slice_start;
                    hctx->slices[cur_s].eff_end = fsize;
                    hctx->slices[cur_s].base_line_no = slice_nl;
                    cur_s++;
                    while (cur_s < range_end) {
                        hctx->slices[cur_s].eff_start = fsize;
                        hctx->slices[cur_s].eff_end = fsize;
                        hctx->slices[cur_s].base_line_no = 0;
                        cur_s++;
                    }
                    return;
                }
                break;
            }
        }
    }
}

// Search a single 128 KiB slice `seq`. Fast path completes in ONE pread() + ZERO memmove().
static void huge_search_slice(crg_huge_worker_t *w, uint32_t seq, char **pbuf_io,
                              size_t *pbuf_cap_io, uint64_t *out_ml, uint64_t *out_tm) {
    crg_huge_ctx_t *hctx = w->hctx;
    const int fd = hctx->fd;
    const size_t fsize = hctx->fsize;
    const bool is_last = (seq + 1u >= hctx->num_slices);
    const bool have_eff_bounds = hctx->need_line_no;

    if (CRG_UNLIKELY(atomic_load_explicit(&hctx->local_stop, memory_order_relaxed) != 0 ||
                     atomic_load_explicit(hctx->ext_stop, memory_order_relaxed) != 0)) {
        return;
    }

    uint64_t cur_line_no = 1;
    size_t block_off = 0;
    size_t file_pos = 0;
    size_t buf_len = 0;

    if (have_eff_bounds) {
        size_t eff_start = hctx->slices[seq].eff_start;
        size_t eff_end = hctx->slices[seq].eff_end;
        cur_line_no = hctx->slices[seq].base_line_no;
        if (eff_start >= eff_end) {
            return;
        }
        size_t span = eff_end - eff_start;
        // Fast path: entire slice fits in a single pread()
        if (CRG_LIKELY(span <= *pbuf_cap_io)) {
            ssize_t got = pread_all_at(fd, *pbuf_io, span, eff_start);
            if (CRG_UNLIKELY(got < 0)) {
                w->io_error = true;
                w->io_errno = errno;
                return;
            }
            if (got > 0) {
                huge_process_block(hctx, &w->own_sw, *pbuf_io, (size_t)got, eff_start, &cur_line_no,
                                   out_ml, out_tm);
            }
            return;
        }
        // Long-line fallback: stream [eff_start, eff_end)
        block_off = eff_start;
        file_pos = eff_start;
        for (;;) {
            if (CRG_UNLIKELY(atomic_load_explicit(&hctx->local_stop, memory_order_relaxed) != 0 ||
                             atomic_load_explicit(hctx->ext_stop, memory_order_relaxed) != 0)) {
                return;
            }
            if (file_pos < eff_end && buf_len < *pbuf_cap_io) {
                size_t want = *pbuf_cap_io - buf_len;
                if (want > eff_end - file_pos) {
                    want = eff_end - file_pos;
                }
                ssize_t got = pread_all_at(fd, *pbuf_io + buf_len, want, file_pos);
                if (got < 0) {
                    w->io_error = true;
                    w->io_errno = errno;
                    return;
                }
                buf_len += (size_t)got;
                file_pos += (size_t)got;
                if (got == 0) {
                    file_pos = eff_end;
                }
            }
            if (buf_len == 0) {
                return;
            }
            if (file_pos >= eff_end) {
                huge_process_block(hctx, &w->own_sw, *pbuf_io, buf_len, block_off, &cur_line_no,
                                   out_ml, out_tm);
                return;
            }
            const char *last_nl = crg_simd_memrchr(*pbuf_io, '\n', buf_len);
            if (last_nl != nullptr) {
                size_t proc_len = (size_t)(last_nl - *pbuf_io) + 1u;
                huge_process_block(hctx, &w->own_sw, *pbuf_io, proc_len, block_off, &cur_line_no,
                                   out_ml, out_tm);
                size_t rem = buf_len - proc_len;
                if (rem > 0) {
                    memmove(*pbuf_io, *pbuf_io + proc_len, rem);
                }
                block_off += proc_len;
                buf_len = rem;
            } else if (CRG_UNLIKELY(!huge_grow_pbuf(pbuf_io, pbuf_cap_io))) {
                w->io_error = true;
                w->io_errno = ENOMEM;
                return;
            }
        }
    }

    // Single-pass path (!need_line_no): 1 pread of 160 KiB covers 128 KiB slice + 32 KiB tail!
    const size_t raw_start = huge_slice_raw_start(hctx, seq);
    const size_t raw_end = huge_slice_raw_end(hctx, seq);
    size_t read_from = (seq == 0) ? hctx->data_offset : (raw_start - 1u);
    if (read_from >= fsize) {
        return;
    }

    size_t init_want = fsize - read_from;
    if (init_want > *pbuf_cap_io) {
        init_want = *pbuf_cap_io;
    }
    ssize_t init_got = pread_all_at(fd, *pbuf_io, init_want, read_from);
    if (CRG_UNLIKELY(init_got <= 0)) {
        if (init_got < 0) {
            w->io_error = true;
            w->io_errno = errno;
        }
        return;
    }

    size_t got_u = (size_t)init_got;
    size_t start_in_buf = 0;
    if (seq == 0) {
        block_off = hctx->data_offset;
        file_pos = read_from + got_u;
    } else {
        const char *nl = crg_simd_memchr(*pbuf_io, '\n', got_u);
        if (CRG_LIKELY(nl != nullptr)) {
            start_in_buf = (size_t)(nl - *pbuf_io) + 1u;
            block_off = read_from + start_in_buf;
            file_pos = read_from + got_u;
        } else {
            // Crossing line at raw_start is longer than 160 KiB: scan forward for its '\n'
            size_t scan = read_from + got_u;
            bool found = false;
            while (scan < fsize) {
                if (CRG_UNLIKELY(
                        atomic_load_explicit(&hctx->local_stop, memory_order_relaxed) != 0 ||
                        atomic_load_explicit(hctx->ext_stop, memory_order_relaxed) != 0)) {
                    return;
                }
                size_t want = fsize - scan;
                if (want > *pbuf_cap_io) {
                    want = *pbuf_cap_io;
                }
                ssize_t n = pread_all_at(fd, *pbuf_io, want, scan);
                if (n <= 0) {
                    if (n < 0) {
                        w->io_error = true;
                        w->io_errno = errno;
                    }
                    return;
                }
                const char *nl2 = crg_simd_memchr(*pbuf_io, '\n', (size_t)n);
                if (nl2 != nullptr) {
                    start_in_buf = (size_t)(nl2 - *pbuf_io) + 1u;
                    block_off = scan + start_in_buf;
                    got_u = (size_t)n;
                    file_pos = scan + got_u;
                    found = true;
                    break;
                }
                scan += (size_t)n;
            }
            if (!found) {
                return;
            }
        }
    }

    if ((!is_last && block_off >= raw_end) || block_off >= fsize) {
        return;
    }

    // Ultra-fast 1-pread, 0-memmove completion check
    if (is_last && file_pos >= fsize) {
        if (got_u > start_in_buf) {
            huge_process_block(hctx, &w->own_sw, *pbuf_io + start_in_buf, got_u - start_in_buf,
                               block_off, &cur_line_no, out_ml, out_tm);
        }
        return;
    }

    if (!is_last && file_pos >= raw_end) {
        size_t cut_min = (block_off < raw_end) ? (start_in_buf + ((raw_end - 1u) - block_off))
                                               : start_in_buf;
        if (cut_min < got_u) {
            const char *nl_end = crg_simd_memchr(*pbuf_io + cut_min, '\n', got_u - cut_min);
            if (CRG_LIKELY(nl_end != nullptr)) {
                size_t proc_len = (size_t)(nl_end - (*pbuf_io + start_in_buf)) + 1u;
                huge_process_block(hctx, &w->own_sw, *pbuf_io + start_in_buf, proc_len, block_off,
                                   &cur_line_no, out_ml, out_tm);
                return;
            }
        }
        if (file_pos >= fsize) {
            if (got_u > start_in_buf) {
                huge_process_block(hctx, &w->own_sw, *pbuf_io + start_in_buf, got_u - start_in_buf,
                                   block_off, &cur_line_no, out_ml, out_tm);
            }
            return;
        }
    }

    // Fallback when a line crossing raw_end exceeds the 32 KiB tail in pbuf
    buf_len = got_u - start_in_buf;
    if (start_in_buf > 0 && buf_len > 0) {
        memmove(*pbuf_io, *pbuf_io + start_in_buf, buf_len);
    }

    for (;;) {
        if (CRG_UNLIKELY(atomic_load_explicit(&hctx->local_stop, memory_order_relaxed) != 0 ||
                         atomic_load_explicit(hctx->ext_stop, memory_order_relaxed) != 0)) {
            return;
        }

        if (file_pos < fsize && buf_len < *pbuf_cap_io) {
            size_t want = *pbuf_cap_io - buf_len;
            if (want > fsize - file_pos) {
                want = fsize - file_pos;
            }
            ssize_t got = pread_all_at(fd, *pbuf_io + buf_len, want, file_pos);
            if (got < 0) {
                w->io_error = true;
                w->io_errno = errno;
                return;
            }
            buf_len += (size_t)got;
            file_pos += (size_t)got;
            if (got == 0) {
                file_pos = fsize;
            }
        }

        if (buf_len == 0) {
            return;
        }

        if (!is_last && block_off + buf_len >= raw_end) {
            size_t cut_min = (block_off < raw_end) ? ((raw_end - 1u) - block_off) : 0u;
            const char *nl = crg_simd_memchr(*pbuf_io + cut_min, '\n', buf_len - cut_min);
            if (nl != nullptr) {
                size_t proc_len = (size_t)(nl - *pbuf_io) + 1u;
                huge_process_block(hctx, &w->own_sw, *pbuf_io, proc_len, block_off, &cur_line_no,
                                   out_ml, out_tm);
                return;
            }
            if (file_pos >= fsize) {
                huge_process_block(hctx, &w->own_sw, *pbuf_io, buf_len, block_off, &cur_line_no,
                                   out_ml, out_tm);
                return;
            }
            const char *prev_nl =
                (cut_min > 0) ? crg_simd_memrchr(*pbuf_io, '\n', cut_min) : nullptr;
            if (prev_nl != nullptr) {
                size_t proc_len = (size_t)(prev_nl - *pbuf_io) + 1u;
                huge_process_block(hctx, &w->own_sw, *pbuf_io, proc_len, block_off, &cur_line_no,
                                   out_ml, out_tm);
                size_t rem = buf_len - proc_len;
                if (rem > 0) {
                    memmove(*pbuf_io, *pbuf_io + proc_len, rem);
                }
                block_off += proc_len;
                buf_len = rem;
            } else if (buf_len >= *pbuf_cap_io) {
                if (CRG_UNLIKELY(!huge_grow_pbuf(pbuf_io, pbuf_cap_io))) {
                    w->io_error = true;
                    w->io_errno = ENOMEM;
                    return;
                }
            }
            continue;
        }

        if (file_pos >= fsize) {
            huge_process_block(hctx, &w->own_sw, *pbuf_io, buf_len, block_off, &cur_line_no,
                               out_ml, out_tm);
            return;
        }

        const char *last_nl = crg_simd_memrchr(*pbuf_io, '\n', buf_len);
        if (last_nl != nullptr) {
            size_t proc_len = (size_t)(last_nl - *pbuf_io) + 1u;
            huge_process_block(hctx, &w->own_sw, *pbuf_io, proc_len, block_off, &cur_line_no,
                               out_ml, out_tm);
            size_t rem = buf_len - proc_len;
            if (rem > 0) {
                memmove(*pbuf_io, *pbuf_io + proc_len, rem);
            }
            block_off += proc_len;
            buf_len = rem;
        } else if (CRG_UNLIKELY(!huge_grow_pbuf(pbuf_io, pbuf_cap_io))) {
            w->io_error = true;
            w->io_errno = ENOMEM;
            return;
        }
    }
}

static void *huge_worker_thread(void *arg) {
    crg_huge_worker_t *w = (crg_huge_worker_t *)arg;
    crg_huge_ctx_t *hctx = w->hctx;

#if defined(__APPLE__)
    (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif

    void *raw_pbuf = nullptr;
    size_t pbuf_cap = CRG_HUGE_PREAD_BUF;
    if (posix_memalign(&raw_pbuf, CRG_PAGE_SIZE, pbuf_cap) != 0 || raw_pbuf == nullptr) {
        w->io_error = true;
        w->io_errno = ENOMEM;
        atomic_store_explicit(&hctx->local_stop, 1, memory_order_relaxed);
        if (hctx->need_line_no) {
            pthread_mutex_lock(&hctx->bar_mu);
            hctx->phase1_done++;
            if (hctx->phase1_done == hctx->num_workers) {
                pthread_cond_signal(&hctx->bar_main_cv);
            }
            while (!hctx->phase2_ready) {
                pthread_cond_wait(&hctx->bar_workers_cv, &hctx->bar_mu);
            }
            pthread_mutex_unlock(&hctx->bar_mu);
        }
        if (hctx->emit_lines) {
            pthread_mutex_lock(&hctx->ring_mu);
            if (hctx->active_workers > 0) {
                hctx->active_workers--;
            }
            if (hctx->active_workers == 0) {
                hctx->workers_done = true;
            }
            pthread_cond_broadcast(&hctx->ready_cv);
            pthread_cond_broadcast(&hctx->space_cv);
            pthread_mutex_unlock(&hctx->ring_mu);
        }
        return nullptr;
    }
    char *pbuf = (char *)raw_pbuf;

    if (hctx->need_line_no) {
        huge_phase1_range(w, pbuf, pbuf_cap);
        pthread_mutex_lock(&hctx->bar_mu);
        hctx->phase1_done++;
        if (hctx->phase1_done == hctx->num_workers) {
            pthread_cond_signal(&hctx->bar_main_cv);
        }
        while (!hctx->phase2_ready) {
            pthread_cond_wait(&hctx->bar_workers_cv, &hctx->bar_mu);
        }
        pthread_mutex_unlock(&hctx->bar_mu);
    }

    if (hctx->emit_lines) {
        constexpr uint32_t slot_mask = CRG_HUGE_RING_SLOTS - 1u;
        for (;;) {
            pthread_mutex_lock(&hctx->ring_mu);
            while (hctx->next_seq < hctx->num_slices &&
                   (hctx->next_seq - hctx->flush_seq) >= CRG_HUGE_RING_SLOTS &&
                   atomic_load_explicit(&hctx->local_stop, memory_order_relaxed) == 0 &&
                   atomic_load_explicit(hctx->ext_stop, memory_order_relaxed) == 0) {
                pthread_cond_wait(&hctx->space_cv, &hctx->ring_mu);
            }
            if (hctx->next_seq >= hctx->num_slices ||
                atomic_load_explicit(&hctx->local_stop, memory_order_relaxed) != 0 ||
                atomic_load_explicit(hctx->ext_stop, memory_order_relaxed) != 0) {
                pthread_mutex_unlock(&hctx->ring_mu);
                break;
            }
            uint32_t seq = hctx->next_seq++;
            pthread_mutex_unlock(&hctx->ring_mu);

            crg_huge_slot_t *slot = &hctx->slots[seq & slot_mask];
            crg_buf_reset(&slot->out_buf);
            slot->matched_lines = 0;
            slot->total_matches = 0;

            // Redirect worker's formatting buffer directly into the exclusively owned ring slot
            crg_buf_t saved_out = w->own_sw.out_buf;
            w->own_sw.out_buf = slot->out_buf;

            uint64_t slice_ml = 0;
            uint64_t slice_tm = 0;
            huge_search_slice(w, seq, &pbuf, &pbuf_cap, &slice_ml, &slice_tm);

            slot->out_buf = w->own_sw.out_buf;
            w->own_sw.out_buf = saved_out;
            slot->matched_lines = slice_ml;
            slot->total_matches = slice_tm;

            if (CRG_UNLIKELY(w->io_error)) {
                atomic_store_explicit(&hctx->local_stop, 1, memory_order_relaxed);
            }

            pthread_mutex_lock(&hctx->ring_mu);
            slot->ready = true;
            if (seq == hctx->flush_seq) {
                pthread_cond_signal(&hctx->ready_cv);
            }
            pthread_mutex_unlock(&hctx->ring_mu);
        }

        pthread_mutex_lock(&hctx->ring_mu);
        if (hctx->active_workers > 0) {
            hctx->active_workers--;
        }
        if (hctx->active_workers == 0) {
            hctx->workers_done = true;
            pthread_cond_broadcast(&hctx->ready_cv);
        }
        pthread_mutex_unlock(&hctx->ring_mu);
    } else {
        // Aggregate modes (-c, -l, -q): lock-free dynamic slice stealing, zero output buffering!
        for (;;) {
            if (CRG_UNLIKELY(atomic_load_explicit(&hctx->local_stop, memory_order_relaxed) != 0 ||
                             atomic_load_explicit(hctx->ext_stop, memory_order_relaxed) != 0)) {
                break;
            }
            uint32_t seq = atomic_fetch_add_explicit(&hctx->agg_next_seq, 1u, memory_order_relaxed);
            if (seq >= hctx->num_slices) {
                break;
            }
            huge_search_slice(w, seq, &pbuf, &pbuf_cap, &w->matched_lines, &w->total_matches);
            if (CRG_UNLIKELY(w->io_error)) {
                atomic_store_explicit(&hctx->local_stop, 1, memory_order_relaxed);
                break;
            }
        }
    }

    free(pbuf);
    return nullptr;
}

static bool search_huge_file_parallel(const crg_config_t *cfg, const crg_pattern_t *pat,
                                      crg_output_t *out, crg_search_worker_t *sw, int fd,
                                      size_t fsize, size_t already_read, const char *display_path,
                                      size_t display_len, bool is_explicit,
                                      _Atomic uint8_t *stop_flag) {
    (void)is_explicit;
    if (CRG_UNLIKELY(cfg->binary_mode != CRG_BINARY_TEXT && crg_pattern_may_match_nul(pat))) {
        return false;
    }

    // Reuse already_read prefix (or 1 small pread) for UTF-8 BOM + 8 KiB binary NUL check
    char probe_stack[CRG_BINARY_CHECK_LEN];
    const char *probe = nullptr;
    size_t probe_len = (fsize < CRG_BINARY_CHECK_LEN) ? fsize : CRG_BINARY_CHECK_LEN;
    if (already_read >= probe_len && sw->read_buf != nullptr) {
        probe = sw->read_buf;
    } else {
        ssize_t n = pread_all_at(fd, probe_stack, probe_len, 0);
        if (n < 0) {
            return false;
        }
        probe = probe_stack;
        probe_len = (size_t)n;
    }

    size_t data_offset = 0;
    if (probe_len >= 3 && (unsigned char)probe[0] == 0xEFu &&
        (unsigned char)probe[1] == 0xBBu && (unsigned char)probe[2] == 0xBFu) {
        data_offset = 3;
    }

    if (cfg->binary_mode != CRG_BINARY_TEXT && probe_len > data_offset) {
        if (CRG_UNLIKELY(crg_simd_memchr(probe + data_offset, 0, probe_len - data_offset) !=
                         nullptr)) {
            return false;
        }
    }

    size_t search_len = fsize - data_offset;
    uint32_t actual_n = huge_file_thread_count(cfg, search_len);
    if (actual_n < 2) {
        return false;
    }

    size_t nslices_sz = (search_len + CRG_HUGE_SLICE_SIZE - 1u) / CRG_HUGE_SLICE_SIZE;
    if (nslices_sz < 2 || nslices_sz > (size_t)(UINT32_MAX / 2u)) {
        return false;
    }
    uint32_t num_slices = (uint32_t)nslices_sz;

    crg_huge_ctx_t *hctx = nullptr;
    if (posix_memalign((void **)&hctx, CRG_CACHE_LINE, sizeof(crg_huge_ctx_t)) != 0 ||
        hctx == nullptr) {
        return false;
    }
    memset(hctx, 0, sizeof(*hctx));

    bool effective_count_matches = cfg->count_matches || (cfg->count_only && cfg->only_matching);
    bool emit_lines = !cfg->quiet && !cfg->files_with_matches && !cfg->count_only &&
                      !effective_count_matches;
    bool need_line_no = emit_lines && (cfg->show_line_number || cfg->vimgrep);
    bool stop_on_first = (cfg->quiet || cfg->files_with_matches) && !cfg->stats;

    if (need_line_no) {
        hctx->slices = (crg_huge_slice_meta_t *)calloc(num_slices, sizeof(crg_huge_slice_meta_t));
        if (hctx->slices == nullptr) {
            free(hctx);
            return false;
        }
    }

    hctx->cfg = cfg;
    hctx->pat = pat;
    hctx->fd = fd;
    hctx->fsize = fsize;
    hctx->data_offset = data_offset;
    hctx->display_path = display_path;
    hctx->display_len = display_len;
    hctx->num_workers = actual_n;
    hctx->num_slices = num_slices;
    hctx->need_line_no = need_line_no;
    hctx->effective_count_matches = effective_count_matches;
    hctx->emit_lines = emit_lines;
    hctx->stop_on_first_match = stop_on_first;
    hctx->ext_stop = stop_flag;
    atomic_init(&hctx->local_stop, 0);
    atomic_init(&hctx->agg_next_seq, 0);
    pthread_mutex_init(&hctx->bar_mu, nullptr);
    pthread_cond_init(&hctx->bar_main_cv, nullptr);
    pthread_cond_init(&hctx->bar_workers_cv, nullptr);
    pthread_mutex_init(&hctx->ring_mu, nullptr);
    pthread_cond_init(&hctx->space_cv, nullptr);
    pthread_cond_init(&hctx->ready_cv, nullptr);
    hctx->active_workers = actual_n;

    for (uint32_t s = 0; s < CRG_HUGE_RING_SLOTS; ++s) {
        crg_buf_init(&hctx->slots[s].out_buf);
    }

    for (uint32_t i = 0; i < actual_n; ++i) {
        hctx->workers[i].idx = i;
        hctx->workers[i].hctx = hctx;
        hctx->workers[i].phase1_start = (uint32_t)(((uint64_t)num_slices * i) / actual_n);
        hctx->workers[i].phase1_end = (uint32_t)(((uint64_t)num_slices * (i + 1u)) / actual_n);
        (void)crg_search_worker_init(&hctx->workers[i].own_sw, pat);
    }

    pthread_t tids[CRG_HUGE_MAX_THREADS];
    uint32_t spawned = 0;
#if defined(__APPLE__)
    pthread_attr_t attr;
    bool has_attr = (pthread_attr_init(&attr) == 0);
    if (has_attr) {
        (void)pthread_attr_set_qos_class_np(&attr, QOS_CLASS_USER_INITIATED, 0);
    }
    const pthread_attr_t *attr_ptr = has_attr ? &attr : nullptr;
#else
    const pthread_attr_t *attr_ptr = nullptr;
#endif

    for (uint32_t i = 0; i < actual_n; ++i) {
        if (pthread_create(&tids[i], attr_ptr, huge_worker_thread, &hctx->workers[i]) != 0) {
            break;
        }
        spawned++;
    }
#if defined(__APPLE__)
    if (has_attr) {
        pthread_attr_destroy(&attr);
    }
#endif

    if (CRG_UNLIKELY(spawned < actual_n)) {
        atomic_store_explicit(&hctx->local_stop, 1, memory_order_relaxed);
        if (need_line_no) {
            pthread_mutex_lock(&hctx->bar_mu);
            hctx->phase2_ready = true;
            pthread_cond_broadcast(&hctx->bar_workers_cv);
            pthread_mutex_unlock(&hctx->bar_mu);
        }
        pthread_mutex_lock(&hctx->ring_mu);
        pthread_cond_broadcast(&hctx->space_cv);
        pthread_mutex_unlock(&hctx->ring_mu);
        for (uint32_t i = 0; i < spawned; ++i) {
            pthread_join(tids[i], nullptr);
        }
        for (uint32_t i = 0; i < actual_n; ++i) {
            crg_search_worker_destroy(&hctx->workers[i].own_sw);
        }
        for (uint32_t s = 0; s < CRG_HUGE_RING_SLOTS; ++s) {
            crg_buf_destroy(&hctx->slots[s].out_buf);
        }
        pthread_cond_destroy(&hctx->ready_cv);
        pthread_cond_destroy(&hctx->space_cv);
        pthread_mutex_destroy(&hctx->ring_mu);
        pthread_cond_destroy(&hctx->bar_workers_cv);
        pthread_cond_destroy(&hctx->bar_main_cv);
        pthread_mutex_destroy(&hctx->bar_mu);
        free(hctx->slices);
        free(hctx);
        return false;
    }

    // Phase 1 coordination: compute exact 1-based line numbers across all slices
    if (need_line_no) {
        pthread_mutex_lock(&hctx->bar_mu);
        while (hctx->phase1_done < actual_n) {
            pthread_cond_wait(&hctx->bar_main_cv, &hctx->bar_mu);
        }
        uint64_t lno = 1;
        for (uint32_t s = 0; s < num_slices; ++s) {
            uint64_t cnt = hctx->slices[s].base_line_no;
            hctx->slices[s].base_line_no = lno;
            lno += cnt;
        }
        hctx->phase2_ready = true;
        pthread_cond_broadcast(&hctx->bar_workers_cv);
        pthread_mutex_unlock(&hctx->bar_mu);
    }

    uint64_t total_matched_lines = 0;
    uint64_t total_matches = 0;
    bool flushed_any = false;

    // Main thread acts as dedicated ordered ring flusher while workers scan in parallel
    if (emit_lines) {
        constexpr uint32_t slot_mask = CRG_HUGE_RING_SLOTS - 1u;
        for (;;) {
            pthread_mutex_lock(&hctx->ring_mu);
            while (hctx->flush_seq < num_slices &&
                   !hctx->slots[hctx->flush_seq & slot_mask].ready && !hctx->workers_done) {
                pthread_cond_wait(&hctx->ready_cv, &hctx->ring_mu);
            }
            if (hctx->flush_seq >= num_slices ||
                !hctx->slots[hctx->flush_seq & slot_mask].ready) {
                pthread_mutex_unlock(&hctx->ring_mu);
                break;
            }
            uint32_t seq = hctx->flush_seq;
            crg_huge_slot_t *slot = &hctx->slots[seq & slot_mask];
            pthread_mutex_unlock(&hctx->ring_mu);

            total_matched_lines += slot->matched_lines;
            total_matches += slot->total_matches;
            if (slot->out_buf.len > 0) {
                crg_output_flush_file(out, slot->out_buf.data, slot->out_buf.len, false);
                flushed_any = true;
            }
            if (CRG_UNLIKELY(slot->out_buf.cap > CRG_HUGE_SLOT_MAX_CAP)) {
                crg_buf_destroy(&slot->out_buf);
            } else {
                crg_buf_reset(&slot->out_buf);
            }
            slot->matched_lines = 0;
            slot->total_matches = 0;

            pthread_mutex_lock(&hctx->ring_mu);
            slot->ready = false;
            hctx->flush_seq++;
            pthread_cond_broadcast(&hctx->space_cv);
            pthread_mutex_unlock(&hctx->ring_mu);
        }
    }

    for (uint32_t i = 0; i < actual_n; ++i) {
        pthread_join(tids[i], nullptr);
    }

    bool any_io_err = false;
    int first_errno = 0;
    for (uint32_t i = 0; i < actual_n; ++i) {
        if (CRG_UNLIKELY(hctx->workers[i].io_error)) {
            any_io_err = true;
            if (first_errno == 0) {
                first_errno = hctx->workers[i].io_errno;
            }
        }
        if (!emit_lines) {
            total_matched_lines += hctx->workers[i].matched_lines;
            total_matches += hctx->workers[i].total_matches;
        }
    }

    for (uint32_t i = 0; i < actual_n; ++i) {
        crg_search_worker_destroy(&hctx->workers[i].own_sw);
    }
    for (uint32_t s = 0; s < CRG_HUGE_RING_SLOTS; ++s) {
        crg_buf_destroy(&hctx->slots[s].out_buf);
    }
    pthread_cond_destroy(&hctx->ready_cv);
    pthread_cond_destroy(&hctx->space_cv);
    pthread_mutex_destroy(&hctx->ring_mu);
    pthread_cond_destroy(&hctx->bar_workers_cv);
    pthread_cond_destroy(&hctx->bar_main_cv);
    pthread_mutex_destroy(&hctx->bar_mu);
    free(hctx->slices);
    free(hctx);

    if (CRG_UNLIKELY(any_io_err)) {
        if (!flushed_any) {
            // Safe to fall back cleanly to regular read path since nothing was written yet
            return false;
        }
        if (!cfg->no_messages) {
            fprintf(stderr, "crg: %s: %s\n", display_path, strerror(first_errno));
        }
        atomic_store_explicit(&out->had_error, 1, memory_order_relaxed);
        close(fd);
        return true;
    }

    close(fd);

    if (cfg->stats) {
        atomic_fetch_add_explicit(&out->searched_files, 1, memory_order_relaxed);
        atomic_fetch_add_explicit(&out->searched_bytes, (uint64_t)search_len, memory_order_relaxed);
    }

    if (total_matched_lines > 0) {
        atomic_store_explicit(&out->found_any, 1, memory_order_relaxed);
        if (cfg->stats) {
            atomic_fetch_add_explicit(&out->matched_files, 1, memory_order_relaxed);
            atomic_fetch_add_explicit(&out->matched_lines, total_matched_lines,
                                      memory_order_relaxed);
            atomic_fetch_add_explicit(&out->total_matches, total_matches, memory_order_relaxed);
        }
        if (cfg->quiet) {
            if (!cfg->stats) {
                atomic_store_explicit(stop_flag, 1, memory_order_relaxed);
            }
        } else if (cfg->files_with_matches) {
            emit_path_line_batched(sw, cfg, out, display_path, display_len);
        } else if (cfg->count_only || effective_count_matches) {
            uint64_t cval = effective_count_matches ? total_matches : total_matched_lines;
            emit_count_line_batched(sw, cfg, out, display_path, display_len, cval);
        }
    } else if ((cfg->count_only || effective_count_matches) && cfg->include_zero && !cfg->quiet) {
        emit_count_line_batched(sw, cfg, out, display_path, display_len, 0);
    }

    return true;
}

// -----------------------------------------------------------------------------
// Single-thread 256 KiB streaming read() for large regular files (>= 256 KiB)
// Keeps RSS <= ~3.5 MiB even on multi-GB files under -j1 / --no-mmap and avoids
// mmap/munmap page-table churn across worker threads.
// -----------------------------------------------------------------------------

static bool can_stream_large_file(const crg_config_t *cfg, const crg_pattern_t *pat, size_t fsize) {
    if (fsize < CRG_MMAP_THRESHOLD || cfg->mmap_mode == CRG_MMAP_ALWAYS) {
        return false;
    }
    if (cfg->multiline || crg_pattern_is_multiline(pat) || cfg->null_data || cfg->json_output ||
        cfg->before_ctx > 0 || cfg->after_ctx > 0 || cfg->stop_on_nonmatch || cfg->heading ||
        cfg->has_max_count || cfg->max_count > 0 || cfg->stats || cfg->passthru ||
        cfg->binary_mode == CRG_BINARY_SEARCH || crg_pattern_and_count(pat) > 0) {
        return false;
    }
    if (cfg->binary_mode != CRG_BINARY_TEXT && crg_pattern_may_match_nul(pat)) {
        return false;
    }
    bool effective_count_matches = cfg->count_matches || (cfg->count_only && cfg->only_matching);
    bool is_agg_mode = cfg->quiet || cfg->files_with_matches || cfg->files_without_match ||
                       cfg->count_only || effective_count_matches;
    if (is_agg_mode && cfg->invert_match) {
        return false;
    }
    return true;
}

static uint64_t stream_count_chunk(const crg_config_t *cfg, const crg_pattern_t *pat,
                                   crg_search_worker_t *sw, const char *buf, size_t len,
                                   bool count_matches) {
    uint64_t count = 0;
    size_t pos = 0;
    crg_match_span_t sp;
    while (pos < len &&
           crg_pattern_find_next_ex(pat, sw->pat_scratch, buf, len, pos, cfg->crlf, false, &sp)) {
        const char *nl = crg_simd_memchr(buf + sp.end, '\n', len - sp.end);
        size_t raw_end = (nl != nullptr) ? (size_t)(nl - buf) : len;
        size_t next_pos = (nl != nullptr) ? (raw_end + 1) : len;
        if (!count_matches) {
            count++;
        } else {
            size_t line_start = pos;
            if (sp.start > pos) {
                const char *prev_nl = crg_simd_memrchr(buf + pos, '\n', sp.start - pos);
                if (prev_nl != nullptr) {
                    line_start = (size_t)(prev_nl - buf) + 1;
                }
            }
            size_t line_len = raw_end - line_start;
            if (line_len > 0 && buf[line_start + line_len - 1] == '\r') {
                line_len--;
            }
            crg_match_span_t first_rel = {
                .start = sp.start - line_start,
                .end = sp.end - line_start,
            };
            if (first_rel.end > line_len) {
                first_rel.end = line_len;
            }
            if (first_rel.start > first_rel.end) {
                first_rel.start = first_rel.end;
            }
            crg_match_span_t stack_spans[64];
            crg_match_span_t *heap_spans = nullptr;
            size_t n_spans = collect_line_spans(pat, sw->pat_scratch, buf + line_start, line_len,
                                                cfg->crlf, first_rel, stack_spans, &heap_spans);
            free(heap_spans);
            count += (uint64_t)n_spans;
        }
        pos = next_pos;
    }
    return count;
}

static bool search_large_file_stream(const crg_config_t *cfg, const crg_pattern_t *pat,
                                     crg_output_t *out, crg_search_worker_t *sw, int fd,
                                     size_t *already_read_io, size_t byte_limit,
                                     const char *display_path, size_t display_len, bool is_explicit,
                                     _Atomic uint8_t *stop_flag) {
    size_t total = *already_read_io;
    size_t fd_read_total = total;
    const bool has_limit = cfg->has_max_bytes;
    if (CRG_UNLIKELY(!ensure_read_buf(sw, CRG_READ_MAX_PERSISTENT_CAP, total))) {
        return false;
    }

#if defined(__linux__)
    (void)posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
#endif

    const bool effective_count_matches =
        cfg->count_matches || (cfg->count_only && cfg->only_matching);
    const bool is_count_mode = cfg->count_only || effective_count_matches;
    const bool is_bool_mode =
        !is_count_mode && (cfg->quiet || cfg->files_with_matches || cfg->files_without_match);
    const bool emit_lines = !is_count_mode && !is_bool_mode;
    const bool check_nul = (cfg->binary_mode != CRG_BINARY_TEXT);
    const bool binary_quit = (cfg->binary_mode == CRG_BINARY_AUTO && !is_explicit);
    const bool need_line_no = emit_lines && (cfg->show_line_number || cfg->vimgrep);

    uint64_t base_line_no = 1;
    uint64_t base_byte_off = 0;
    uint64_t total_count = 0;
    bool any_matched = false;
    bool first_chunk = true;
    bool eof = (has_limit && fd_read_total >= byte_limit);

    for (;;) {
        if (CRG_UNLIKELY(atomic_load_explicit(stop_flag, memory_order_relaxed) != 0)) {
            goto done_close;
        }

        // Fill buffer up to current capacity (or until EOF / byte_limit)
        while (total < sw->read_cap && !eof) {
            size_t want = sw->read_cap - total;
            if (CRG_UNLIKELY(has_limit)) {
                if (fd_read_total >= byte_limit) {
                    eof = true;
                    break;
                }
                size_t rem_lim = byte_limit - fd_read_total;
                if (want > rem_lim) {
                    want = rem_lim;
                }
            }
            ssize_t n = read(fd, sw->read_buf + total, want);
            if (n < 0) {
                if (errno == EINTR) {
                    continue;
                }
                int saved = errno;
                if (!cfg->no_messages && (is_explicit || cfg->show_errors)) {
                    fprintf(stderr, "crg: %s: %s\n", display_path, strerror(saved));
                }
                if (is_explicit) {
                    atomic_store_explicit(&out->had_error, 1, memory_order_relaxed);
                }
                goto done_close;
            }
            if (n == 0) {
                eof = true;
                break;
            }
            total += (size_t)n;
            fd_read_total += (size_t)n;
            if (CRG_UNLIKELY(has_limit && fd_read_total >= byte_limit)) {
                eof = true;
                break;
            }
        }

        if (first_chunk) {
            // Strip UTF-8 BOM once at start of file (matches rg: r1163, r1638)
            if (total >= 3 && (unsigned char)sw->read_buf[0] == 0xEFu &&
                (unsigned char)sw->read_buf[1] == 0xBBu &&
                (unsigned char)sw->read_buf[2] == 0xBFu) {
                total -= 3;
                if (total > 0) {
                    memmove(sw->read_buf, sw->read_buf + 3, total);
                }
            }
            if (total == 0 && eof) {
                break;
            }
            // Chunk-0 binary NUL check ([0 .. min(total, 64 KiB)))
            if (check_nul && total > 0) {
                size_t chk0 = (total < CRG_BINARY_CHUNK_SIZE) ? total : CRG_BINARY_CHUNK_SIZE;
                if (CRG_UNLIKELY(crg_simd_memchr(sw->read_buf, 0, chk0) != nullptr)) {
                    if (binary_quit) {
                        goto done_close;
                    }
                    // Explicit binary file: rewind cleanly and fall back to exact binary handler
                    if (lseek(fd, 0, SEEK_SET) == 0) {
                        *already_read_io = 0;
                        if (CRG_UNLIKELY(sw->read_cap > CRG_READ_MAX_PERSISTENT_CAP)) {
                            free(sw->read_buf);
                            sw->read_buf = nullptr;
                            sw->read_cap = 0;
                        }
                        return false;
                    }
                    goto done_close;
                }
            }
        }

        if (total == 0) {
            break;
        }

        // Find last newline boundary when not at EOF
        size_t cut = total;
        if (!eof) {
            const char *last_nl = crg_simd_memrchr(sw->read_buf, '\n', total);
            if (last_nl == nullptr) {
                // Single line exceeds current buffer -> grow by 256 KiB and keep reading
                size_t ncap = 0;
                if (ckd_add(&ncap, sw->read_cap, CRG_READ_MAX_PERSISTENT_CAP) ||
                    !ensure_read_buf(sw, ncap, total)) {
                    goto done_close;
                }
                first_chunk = false;
                continue;
            }
            cut = (size_t)(last_nl - sw->read_buf) + 1;
        }

        // Check for late NUL byte inside [chk_from .. cut)
        bool hit_later_nul = false;
        size_t abs_nul_off = 0;
        size_t proc_len = cut;
        if (check_nul) {
            size_t chk_from = (first_chunk && cut > CRG_BINARY_CHUNK_SIZE) ? CRG_BINARY_CHUNK_SIZE
                                                                           : 0;
            if (!first_chunk || cut > CRG_BINARY_CHUNK_SIZE) {
                const char *nul = crg_simd_memchr(sw->read_buf + chk_from, 0, cut - chk_from);
                if (CRG_UNLIKELY(nul != nullptr)) {
                    hit_later_nul = true;
                    size_t nul_in_chunk = (size_t)(nul - sw->read_buf);
                    abs_nul_off = (size_t)base_byte_off + nul_in_chunk;
                    proc_len = compute_binary_safe_prefix(sw->read_buf, nul_in_chunk);
                    if (binary_quit && is_count_mode) {
                        goto done_close;
                    }
                }
            }
        }

        if (proc_len > 0) {
            if (is_bool_mode) {
                crg_match_span_t sp;
                if (crg_pattern_find_next_ex(pat, sw->pat_scratch, sw->read_buf, proc_len, 0,
                                             cfg->crlf, false, &sp)) {
                    any_matched = true;
                    if (cfg->files_without_match) {
                        goto done_close;
                    }
                    atomic_store_explicit(&out->found_any, 1, memory_order_relaxed);
                    if (cfg->quiet) {
                        atomic_store_explicit(stop_flag, 1, memory_order_relaxed);
                    } else if (cfg->files_with_matches) {
                        emit_path_line_batched(sw, cfg, out, display_path, display_len);
                    }
                    goto done_close;
                }
            } else if (is_count_mode) {
                uint64_t c = stream_count_chunk(cfg, pat, sw, sw->read_buf, proc_len,
                                                effective_count_matches);
                if (c > 0) {
                    total_count += c;
                    any_matched = true;
                }
            } else {
                search_buffer_impl(cfg, pat, out, sw, sw->read_buf, proc_len, display_path,
                                   display_len, is_explicit, base_line_no, base_byte_off, false,
                                   false, true, false, stop_flag);
                if (sw->out_buf.len > 0) {
                    any_matched = true;
                }
            }
        }

        if (CRG_UNLIKELY(hit_later_nul)) {
            if (any_matched) {
                if (emit_lines) {
                    crg_buf_reset(&sw->out_buf);
                    append_binary_notice_line(&sw->out_buf, cfg, display_path, display_len,
                                              abs_nul_off, binary_quit, false);
                    crg_output_flush_file(out, sw->out_buf.data, sw->out_buf.len, false);
                } else if (is_count_mode && !binary_quit) {
                    atomic_store_explicit(&out->found_any, 1, memory_order_relaxed);
                    emit_count_line_batched(sw, cfg, out, display_path, display_len, total_count);
                }
                goto done_close;
            }
            if (binary_quit) {
                goto done_close;
            }
            // Explicit file with no match before late NUL: rewind and let exact binary handler check tail
            if (lseek(fd, 0, SEEK_SET) == 0) {
                *already_read_io = 0;
                if (CRG_UNLIKELY(sw->read_cap > CRG_READ_MAX_PERSISTENT_CAP)) {
                    free(sw->read_buf);
                    sw->read_buf = nullptr;
                    sw->read_cap = 0;
                }
                return false;
            }
            goto done_close;
        }

        if (need_line_no) {
            base_line_no += crg_simd_count_nl(sw->read_buf, cut);
        }
        base_byte_off += (uint64_t)cut;
        size_t rem = total - cut;
        if (rem > 0) {
            memmove(sw->read_buf, sw->read_buf + cut, rem);
        }
        total = rem;
        first_chunk = false;
        if (eof && total == 0) {
            break;
        }
    }

    // Finalize aggregate modes at EOF
    if (is_bool_mode && !any_matched && cfg->files_without_match) {
        atomic_store_explicit(&out->found_any, 1, memory_order_relaxed);
        if (cfg->quiet) {
            atomic_store_explicit(stop_flag, 1, memory_order_relaxed);
        } else {
            emit_path_line_batched(sw, cfg, out, display_path, display_len);
        }
    } else if (is_count_mode) {
        if (total_count > 0) {
            atomic_store_explicit(&out->found_any, 1, memory_order_relaxed);
            emit_count_line_batched(sw, cfg, out, display_path, display_len, total_count);
        } else if (cfg->include_zero && !cfg->quiet) {
            emit_count_line_batched(sw, cfg, out, display_path, display_len, 0);
        }
    }

done_close:
    close(fd);
    if (CRG_UNLIKELY(sw->read_cap > CRG_READ_MAX_PERSISTENT_CAP)) {
        free(sw->read_buf);
        sw->read_buf = nullptr;
        sw->read_cap = 0;
    }
    return true;
}

// -----------------------------------------------------------------------------
// Zero-fstat small-file fast path + adaptive mmap/read (crg_search_file_at)
// -----------------------------------------------------------------------------

static int open_file_fast(int dirfd, const char *name) {
    int flags = O_RDONLY | O_CLOEXEC;
#if defined(__linux__) && defined(O_NOATIME)
    int fd = openat(dirfd, name, flags | O_NOATIME);
    if (fd >= 0 || errno != EPERM) {
        return fd;
    }
#endif
    return openat(dirfd, name, flags);
}

void crg_search_file_at_sized(const crg_config_t *cfg, const crg_pattern_t *pat, crg_output_t *out,
                              crg_search_worker_t *sw, int dirfd, const char *open_name,
                              const char *display_path, size_t display_len, bool is_explicit,
                              uint64_t known_size, bool has_known_size,
                              _Atomic uint8_t *stop_flag) {
    if (CRG_UNLIKELY(atomic_load_explicit(stop_flag, memory_order_relaxed) != 0)) {
        return;
    }

    if (CRG_UNLIKELY(cfg->has_max_count && cfg->max_count == 0)) {
        return;
    }

    if (has_known_size) {
        if (cfg->max_filesize > 0 && known_size > cfg->max_filesize) {
            return;
        }
        if (known_size == 0 || (cfg->has_max_bytes && cfg->max_bytes == 0)) {
            crg_search_buffer(cfg, pat, out, sw, "", 0, display_path, display_len, is_explicit,
                              stop_flag);
            return;
        }
    }

    int fd = open_file_fast(dirfd, open_name);
    if (CRG_UNLIKELY(fd < 0)) {
        if (!cfg->no_messages && (is_explicit || cfg->show_errors)) {
            fprintf(stderr, "crg: %s: %s\n", display_path, strerror(errno));
        }
        if (is_explicit) {
            atomic_store_explicit(&out->had_error, 1, memory_order_relaxed);
        }
        return;
    }

    if (CRG_UNLIKELY(cfg->has_max_bytes && cfg->max_bytes == 0)) {
        if (cfg->max_filesize > 0 && !has_known_size) {
            struct stat st0;
            if (fstat(fd, &st0) == 0 && S_ISREG(st0.st_mode) && st0.st_size >= 0 &&
                (uint64_t)st0.st_size > cfg->max_filesize) {
                close(fd);
                return;
            }
        }
        close(fd);
        crg_search_buffer(cfg, pat, out, sw, "", 0, display_path, display_len, is_explicit,
                          stop_flag);
        return;
    }

    size_t already_read = 0;

    // Fast path: zero fstat() for ~95% of source files (< 64 KiB)
    bool try_small_fast_read =
        (cfg->mmap_mode != CRG_MMAP_ALWAYS || cfg->search_zip) &&
        ((!has_known_size && cfg->max_filesize == 0) ||
         (has_known_size && known_size < CRG_READ_INIT_CAP) || cfg->search_zip);

    if (CRG_LIKELY(try_small_fast_read)) {
        if (CRG_UNLIKELY(!ensure_read_buf(sw, CRG_READ_INIT_CAP, 0))) {
            close(fd);
            return;
        }
        size_t want_init = CRG_READ_INIT_CAP;
        if (CRG_UNLIKELY(!cfg->search_zip && cfg->has_max_bytes &&
                         cfg->max_bytes < (uint64_t)CRG_READ_INIT_CAP)) {
            want_init = (size_t)cfg->max_bytes;
        }
        ssize_t n;
        do {
            n = read(fd, sw->read_buf, want_init);
        } while (n < 0 && errno == EINTR);

        if (CRG_UNLIKELY(n < 0)) {
            int saved = errno;
            close(fd);
            if (!cfg->no_messages && (is_explicit || (cfg->show_errors && saved != EISDIR))) {
                fprintf(stderr, "crg: %s: %s\n", display_path, strerror(saved));
            }
            if (is_explicit) {
                atomic_store_explicit(&out->had_error, 1, memory_order_relaxed);
            }
            return;
        }

        if (CRG_UNLIKELY(cfg->search_zip)) {
            crg_comp_kind_t ckind = crg_detect_compression(sw->read_buf, (size_t)n);
            if (ckind != CRG_COMP_NONE) {
                if (cfg->max_filesize > 0 && !has_known_size) {
                    struct stat stz;
                    if (fstat(fd, &stz) == 0 && S_ISREG(stz.st_mode) && stz.st_size >= 0 &&
                        (uint64_t)stz.st_size > cfg->max_filesize) {
                        close(fd);
                        return;
                    }
                }
                search_compressed_fd(cfg, pat, out, sw, fd, (size_t)n, display_path, display_len,
                                     is_explicit, ckind, stop_flag);
                close(fd);
                return;
            }
        }

        if (CRG_UNLIKELY(!cfg->search_zip && cfg->has_max_bytes &&
                         cfg->max_bytes < (uint64_t)CRG_READ_INIT_CAP)) {
            size_t got = (size_t)n;
            while (got < want_init && n > 0) {
                do {
                    n = read(fd, sw->read_buf + got, want_init - got);
                } while (n < 0 && errno == EINTR);
                if (n <= 0) {
                    break;
                }
                got += (size_t)n;
            }
            close(fd);
            crg_search_buffer(cfg, pat, out, sw, sw->read_buf, got, display_path, display_len,
                              is_explicit, stop_flag);
            return;
        }

        if (CRG_LIKELY((size_t)n < CRG_READ_INIT_CAP)) {
            // Entire file fit in a single 64 KiB read -> close immediately, zero fstat!
            if (cfg->max_filesize > 0 && !has_known_size && (uint64_t)n > cfg->max_filesize) {
                close(fd);
                return;
            }
            close(fd);
            size_t search_n = (size_t)n;
            if (CRG_UNLIKELY(cfg->has_max_bytes && (uint64_t)search_n > cfg->max_bytes)) {
                search_n = (size_t)cfg->max_bytes;
            }
            crg_search_buffer(cfg, pat, out, sw, sw->read_buf, search_n, display_path, display_len,
                              is_explicit, stop_flag);
            return;
        }
        already_read = (size_t)n;

        // Early 8 KiB SIMD binary rejection BEFORE fstat() / mmap() / reading remaining bytes!
        // Saves reading or mapping huge binary blobs (.rlib, .o, .pack, etc.) under -uu.
        if (cfg->binary_mode == CRG_BINARY_AUTO && !is_explicit && !cfg->null_data) {
            if (CRG_UNLIKELY(crg_simd_memchr(sw->read_buf, 0, CRG_BINARY_CHECK_LEN) != nullptr)) {
                close(fd);
                return;
            }
        }

        // Early -l / -q short-circuit on the first 64 KiB chunk (zero fstat & zero remaining reads!)
        if (CRG_UNLIKELY((cfg->files_with_matches || cfg->quiet) && !cfg->invert_match &&
                         !cfg->files_without_match && !cfg->stats && !cfg->json_output &&
                         !cfg->multiline && !crg_pattern_is_multiline(pat) &&
                         crg_pattern_and_count(pat) == 0 && cfg->max_filesize == 0 &&
                         !cfg->has_max_bytes && !cfg->null_data &&
                         !(cfg->has_max_count && cfg->max_count == 0) &&
                         !crg_pattern_may_match_nul(pat))) {
            const char *chunk_buf = sw->read_buf;
            size_t chunk_len = already_read;
            if (chunk_len >= 3 && (unsigned char)chunk_buf[0] == 0xEFu &&
                (unsigned char)chunk_buf[1] == 0xBBu && (unsigned char)chunk_buf[2] == 0xBFu) {
                chunk_buf += 3;
                chunk_len -= 3;
            }
            bool chunk_binary = (cfg->binary_mode != CRG_BINARY_TEXT) &&
                                (crg_simd_memchr(chunk_buf, 0, chunk_len) != nullptr);
            if (!chunk_binary) {
                const char *last_nl = crg_simd_memrchr(chunk_buf, '\n', chunk_len);
                size_t complete_len = (last_nl != nullptr) ? (size_t)(last_nl - chunk_buf) + 1u : 0;
                crg_match_span_t early_sp;
                if (complete_len > 0 &&
                    crg_pattern_find_next_ex(pat, sw->pat_scratch, chunk_buf, complete_len, 0,
                                             cfg->crlf, false, &early_sp)) {
                    close(fd);
                    atomic_store_explicit(&out->found_any, 1, memory_order_relaxed);
                    if (cfg->quiet) {
                        atomic_store_explicit(stop_flag, 1, memory_order_relaxed);
                    } else {
                        emit_path_line_batched(sw, cfg, out, display_path, display_len);
                    }
                    return;
                }
            }
        }
    }

    uint64_t fsize_u64 = 0;
    if (has_known_size) {
        fsize_u64 = known_size;
    } else {
        // Large file (>= 64 KiB), --max-filesize set, or --mmap forced: fstat once
        struct stat st;
        if (CRG_UNLIKELY(fstat(fd, &st) != 0)) {
            int saved = errno;
            close(fd);
            if (!cfg->no_messages && (is_explicit || cfg->show_errors)) {
                fprintf(stderr, "crg: %s: %s\n", display_path, strerror(saved));
            }
            if (is_explicit) {
                atomic_store_explicit(&out->had_error, 1, memory_order_relaxed);
            }
            return;
        }

        if (CRG_UNLIKELY(!S_ISREG(st.st_mode))) {
            if (is_explicit && (S_ISFIFO(st.st_mode) || S_ISCHR(st.st_mode))) {
                search_fd_with_prefix(cfg, pat, out, sw, fd, already_read, display_path,
                                      display_len, is_explicit, stop_flag);
            }
            close(fd);
            return;
        }

        if (st.st_size < 0) {
            close(fd);
            return;
        }

        fsize_u64 = (uint64_t)st.st_size;
        if (cfg->max_filesize > 0 && fsize_u64 > cfg->max_filesize) {
            close(fd);
            return;
        }

        if (fsize_u64 == 0) {
            close(fd);
            crg_search_buffer(cfg, pat, out, sw, "", 0, display_path, display_len, is_explicit,
                              stop_flag);
            return;
        }
    }

    if (CRG_UNLIKELY(cfg->has_max_bytes && fsize_u64 > cfg->max_bytes)) {
        fsize_u64 = cfg->max_bytes;
    }

    size_t fsize = (size_t)fsize_u64;
    if (CRG_UNLIKELY(already_read >= fsize)) {
        close(fd);
        crg_search_buffer(cfg, pat, out, sw, sw->read_buf, fsize, display_path, display_len,
                          is_explicit, stop_flag);
        return;
    }

    // Parallel single-huge-file pread() search (>= 4 MiB explicit single file)
    if (CRG_UNLIKELY(can_parallel_huge_file(cfg, pat, fsize, is_explicit))) {
        if (search_huge_file_parallel(cfg, pat, out, sw, fd, fsize, already_read, display_path,
                                      display_len, is_explicit, stop_flag)) {
            return;
        }
        // Fall through to streaming/mmap/read path on binary file or pread fallback
    }

    // Single-thread 256 KiB streaming read() for large regular files (>= 256 KiB):
    // keeps peak RSS ~3.5 MiB (even on multi-GB files under -j1 / --no-mmap) and avoids
    // mmap/munmap page-table churn.
    if (can_stream_large_file(cfg, pat, fsize)) {
        if (search_large_file_stream(cfg, pat, out, sw, fd, &already_read, fsize, display_path,
                                     display_len, is_explicit, stop_flag)) {
            return;
        }
        // Fall through to mmap/read path on explicit binary file or allocation fallback
    }

    bool want_mmap = (cfg->mmap_mode != CRG_MMAP_NEVER) &&
                     (fsize >= CRG_MMAP_THRESHOLD || cfg->mmap_mode == CRG_MMAP_ALWAYS);
    if (want_mmap) {
        void *mapped = mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
        if (CRG_LIKELY(mapped != MAP_FAILED)) {
            (void)madvise(mapped, fsize, MADV_SEQUENTIAL);
#if defined(__linux__) && defined(MADV_HUGEPAGE)
            if (fsize >= 2 * 1024 * 1024) {
                (void)madvise(mapped, fsize, MADV_HUGEPAGE);
            }
#endif
            close(fd);
            crg_search_buffer(cfg, pat, out, sw, (const char *)mapped, fsize, display_path,
                              display_len, is_explicit, stop_flag);
            munmap(mapped, fsize);
            return;
        }
        // Fall through to read path on mmap failure
    }

    // If we skipped the initial 64 KiB read (e.g. has_known_size >= 64 KiB), still do an early
    // 8 KiB binary check before allocating a large temporary buffer on implicit files!
    if (already_read == 0 && fsize > CRG_READ_MAX_PERSISTENT_CAP &&
        cfg->binary_mode == CRG_BINARY_AUTO && !is_explicit && !cfg->null_data) {
        if (CRG_LIKELY(ensure_read_buf(sw, CRG_READ_INIT_CAP, 0))) {
            ssize_t n;
            do {
                n = read(fd, sw->read_buf, CRG_READ_INIT_CAP);
            } while (n < 0 && errno == EINTR);
            if (n < 0) {
                int saved = errno;
                close(fd);
                if (!cfg->no_messages && cfg->show_errors && saved != EISDIR) {
                    fprintf(stderr, "crg: %s: %s\n", display_path, strerror(saved));
                }
                return;
            }
            if ((size_t)n < CRG_READ_INIT_CAP) {
                close(fd);
                crg_search_buffer(cfg, pat, out, sw, sw->read_buf, (size_t)n, display_path,
                                  display_len, is_explicit, stop_flag);
                return;
            }
            already_read = (size_t)n;
            if (CRG_UNLIKELY(crg_simd_memchr(sw->read_buf, 0, CRG_BINARY_CHECK_LEN) != nullptr)) {
                close(fd);
                return;
            }
        }
    }

    // Keep persistent sw->read_buf bounded at CRG_READ_MAX_PERSISTENT_CAP (256 KiB):
    // use a temporary malloc+free buffer for files > 256 KiB (e.g. macOS 256 KiB..4 MiB / --no-mmap).
    size_t target_cap = (fsize > already_read) ? fsize : already_read;
    if (target_cap > CRG_READ_MAX_PERSISTENT_CAP) {
        size_t tmp_cap = target_cap;
        char *tmp_buf = (char *)malloc(tmp_cap);
        if (CRG_UNLIKELY(tmp_buf == nullptr)) {
            close(fd);
            return;
        }
        if (already_read > 0 && sw->read_buf != nullptr) {
            memcpy(tmp_buf, sw->read_buf, already_read);
        }
        size_t total = already_read;
        for (;;) {
            if (CRG_UNLIKELY(cfg->has_max_bytes && total >= fsize)) {
                break;
            }
            if (total == tmp_cap) {
                if (cfg->max_filesize > 0 && (uint64_t)total >= cfg->max_filesize) {
                    break;
                }
                size_t ncap = 0;
                if (ckd_add(&ncap, tmp_cap, CRG_READ_INIT_CAP)) {
                    free(tmp_buf);
                    close(fd);
                    return;
                }
                char *nb = (char *)realloc(tmp_buf, ncap);
                if (CRG_UNLIKELY(nb == nullptr)) {
                    free(tmp_buf);
                    close(fd);
                    return;
                }
                tmp_buf = nb;
                tmp_cap = ncap;
            }
            size_t want = tmp_cap - total;
            if (CRG_UNLIKELY(cfg->has_max_bytes && want > fsize - total)) {
                want = fsize - total;
            }
            ssize_t n = read(fd, tmp_buf + total, want);
            if (n < 0) {
                if (errno == EINTR) {
                    continue;
                }
                int saved = errno;
                free(tmp_buf);
                close(fd);
                if (!cfg->no_messages && (is_explicit || cfg->show_errors)) {
                    fprintf(stderr, "crg: %s: %s\n", display_path, strerror(saved));
                }
                if (is_explicit) {
                    atomic_store_explicit(&out->had_error, 1, memory_order_relaxed);
                }
                return;
            }
            if (n == 0) {
                break;
            }
            total += (size_t)n;
        }
        close(fd);
        crg_search_buffer(cfg, pat, out, sw, tmp_buf, total, display_path, display_len, is_explicit,
                          stop_flag);
        free(tmp_buf);
        return;
    }

    // Grow persistent read_buf up to target_cap (<= 256 KiB) and read remaining bytes
    if (CRG_UNLIKELY(!ensure_read_buf(sw, target_cap, already_read))) {
        close(fd);
        return;
    }

    size_t total = already_read;
    for (;;) {
        if (CRG_UNLIKELY(cfg->has_max_bytes && total >= fsize)) {
            break;
        }
        if (total == sw->read_cap) {
            if (cfg->max_filesize > 0 && (uint64_t)total >= cfg->max_filesize) {
                break;
            }
            if (!ensure_read_buf(sw, sw->read_cap + CRG_READ_INIT_CAP, total)) {
                close(fd);
                return;
            }
        }
        size_t want = sw->read_cap - total;
        if (CRG_UNLIKELY(cfg->has_max_bytes && want > fsize - total)) {
            want = fsize - total;
        }
        ssize_t n = read(fd, sw->read_buf + total, want);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            int saved = errno;
            close(fd);
            if (!cfg->no_messages && (is_explicit || cfg->show_errors)) {
                fprintf(stderr, "crg: %s: %s\n", display_path, strerror(saved));
            }
            if (is_explicit) {
                atomic_store_explicit(&out->had_error, 1, memory_order_relaxed);
            }
            return;
        }
        if (n == 0) {
            break;
        }
        total += (size_t)n;
    }
    close(fd);

    crg_search_buffer(cfg, pat, out, sw, sw->read_buf, total, display_path, display_len,
                      is_explicit, stop_flag);

    if (CRG_UNLIKELY(sw->read_cap > CRG_READ_MAX_PERSISTENT_CAP)) {
        free(sw->read_buf);
        sw->read_buf = nullptr;
        sw->read_cap = 0;
    }
}

void crg_search_file_at(const crg_config_t *cfg, const crg_pattern_t *pat, crg_output_t *out,
                        crg_search_worker_t *sw, int dirfd, const char *open_name,
                        const char *display_path, size_t display_len, bool is_explicit,
                        _Atomic uint8_t *stop_flag) {
    crg_search_file_at_sized(cfg, pat, out, sw, dirfd, open_name, display_path, display_len,
                             is_explicit, 0, false, stop_flag);
}
