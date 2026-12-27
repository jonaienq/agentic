#pragma once

#include "common.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

// Metric selection bitmask
enum : uint32_t {
    CWC_FLAG_LINES    = 1u << 0,
    CWC_FLAG_WORDS    = 1u << 1,
    CWC_FLAG_BYTES    = 1u << 2,
    CWC_FLAG_CHARS    = 1u << 3,
    CWC_FLAG_MAX_LINE = 1u << 4,
    CWC_FLAG_C_LOCALE = 1u << 5,
    CWC_FLAG_DEFAULT  = CWC_FLAG_LINES | CWC_FLAG_WORDS | CWC_FLAG_BYTES,
    CWC_FLAG_METRICS  = CWC_FLAG_LINES | CWC_FLAG_WORDS | CWC_FLAG_BYTES | CWC_FLAG_CHARS |
                        CWC_FLAG_MAX_LINE,
};

typedef enum {
    CWC_TOTAL_AUTO = 0,
    CWC_TOTAL_ALWAYS,
    CWC_TOTAL_ONLY,
    CWC_TOTAL_NEVER,
} cwc_total_mode_t;

// Associative per-chunk scan result.
// Can be folded left-to-right across arbitrary mmap chunks or read() buffers
// while preserving exact word boundaries and exact tab-stop max line lengths.
typedef struct {
    uint64_t lines;
    uint64_t words;
    uint64_t bytes;
    uint64_t chars;

    // Word boundary metadata (valid when bytes > 0 and CWC_FLAG_WORDS is set)
    bool first_is_ws;
    bool last_is_ws;

    // Associative -L (max display line width) metadata
    bool has_reset;          // true if chunk contains '\n', '\r', or '\f'
    bool prefix_has_tab;     // true if prefix before first reset contains '\t'
    uint64_t prefix_before_tab;
    uint64_t prefix_after_tab;
    uint64_t inner_max;
    uint64_t suffix_len;
} cwc_chunk_res_t;

// Final counts for a single input or total
typedef struct {
    uint64_t lines;
    uint64_t words;
    uint64_t bytes;
    uint64_t chars;
    uint64_t max_line_len;
} cwc_counts_t;

// Running left-to-right fold state across chunks
typedef struct {
    cwc_counts_t counts;
    bool prev_ended_in_word;
    uint64_t cur_col;
} cwc_fold_t;

typedef struct {
    uint32_t flags;
    cwc_total_mode_t total_mode;
    uint32_t threads; // 0 = auto
    const char *files0_from;
    bool c_locale;
    bool json_output;
} cwc_cfg_t;

// Initialize a running fold state
static inline void cwc_fold_init(cwc_fold_t *f) {
    f->counts = (cwc_counts_t){0, 0, 0, 0, 0};
    f->prev_ended_in_word = false;
    f->cur_col = 0;
}

// Fold one chunk result into the running state (exact left-to-right associativity)
static inline void cwc_fold_merge(cwc_fold_t *f, const cwc_chunk_res_t *c, uint32_t flags) {
    if (c->bytes == 0) {
        return;
    }
    f->counts.bytes += c->bytes;
    f->counts.lines += c->lines;
    f->counts.chars += c->chars;

    if ((flags & CWC_FLAG_WORDS) != 0) {
        f->counts.words += c->words;
        if (f->prev_ended_in_word && !c->first_is_ws) {
            f->counts.words -= 1u;
        }
        f->prev_ended_in_word = !c->last_is_ws;
    }

    if ((flags & CWC_FLAG_MAX_LINE) != 0) {
        uint64_t joined;
        if (!c->prefix_has_tab) {
            joined = f->cur_col + c->prefix_before_tab;
        } else {
            joined = ((f->cur_col + c->prefix_before_tab) & ~7ULL) + 8ULL + c->prefix_after_tab;
        }
        if (joined > f->counts.max_line_len) {
            f->counts.max_line_len = joined;
        }
        if (c->inner_max > f->counts.max_line_len) {
            f->counts.max_line_len = c->inner_max;
        }
        if (c->has_reset) {
            f->cur_col = c->suffix_len;
            if (f->cur_col > f->counts.max_line_len) {
                f->counts.max_line_len = f->cur_col;
            }
        } else {
            f->cur_col = joined;
        }
    }
}

// Associatively combine two chunk results: dst = dst ++ src
static inline void cwc_chunk_combine(cwc_chunk_res_t *dst, const cwc_chunk_res_t *src,
                                     uint32_t flags) {
    if (src->bytes == 0u) {
        return;
    }
    if (dst->bytes == 0u) {
        *dst = *src;
        return;
    }
    dst->bytes += src->bytes;
    dst->lines += src->lines;
    dst->chars += src->chars;

    if ((flags & CWC_FLAG_WORDS) != 0u) {
        dst->words += src->words;
        if (!dst->last_is_ws && !src->first_is_ws) {
            dst->words -= 1u;
        }
        dst->last_is_ws = src->last_is_ws;
    }

    if ((flags & CWC_FLAG_MAX_LINE) != 0u) {
        if (!dst->has_reset) {
            if (!dst->prefix_has_tab) {
                if (!src->prefix_has_tab) {
                    dst->prefix_before_tab += src->prefix_before_tab;
                } else {
                    dst->prefix_has_tab = true;
                    dst->prefix_before_tab += src->prefix_before_tab;
                    dst->prefix_after_tab = src->prefix_after_tab;
                }
            } else {
                if (!src->prefix_has_tab) {
                    dst->prefix_after_tab += src->prefix_before_tab;
                } else {
                    dst->prefix_after_tab = ((dst->prefix_after_tab + src->prefix_before_tab) &
                                             ~7ULL) +
                                            8ULL + src->prefix_after_tab;
                }
            }
            if (src->has_reset) {
                dst->has_reset = true;
                if (src->inner_max > dst->inner_max) {
                    dst->inner_max = src->inner_max;
                }
                dst->suffix_len = src->suffix_len;
            }
        } else {
            uint64_t joined;
            if (!src->prefix_has_tab) {
                joined = dst->suffix_len + src->prefix_before_tab;
            } else {
                joined = ((dst->suffix_len + src->prefix_before_tab) & ~7ULL) + 8ULL +
                         src->prefix_after_tab;
            }
            if (src->has_reset) {
                if (joined > dst->inner_max) {
                    dst->inner_max = joined;
                }
                if (src->inner_max > dst->inner_max) {
                    dst->inner_max = src->inner_max;
                }
                dst->suffix_len = src->suffix_len;
            } else {
                dst->suffix_len = joined;
            }
        }
    }
}

// Finalize fold into cwc_counts_t
static inline cwc_counts_t cwc_fold_finish(const cwc_fold_t *f) {
    cwc_counts_t out = f->counts;
    if (f->cur_col > out.max_line_len) {
        out.max_line_len = f->cur_col;
    }
    return out;
}

// SIMD + scalar kernels (simd_wc.c)
[[nodiscard]] uint64_t cwc_count_lines(const uint8_t *buf, size_t len);
[[nodiscard]] uint64_t cwc_count_chars(const uint8_t *buf, size_t len);
void cwc_count_lines_chars(const uint8_t *buf, size_t len, uint64_t *out_lines,
                           uint64_t *out_chars);
void cwc_count_words_only(const uint8_t *buf, size_t len, cwc_chunk_res_t *out);
void cwc_count_words_lines(const uint8_t *buf, size_t len, cwc_chunk_res_t *out);
void cwc_count_words_lines_chars(const uint8_t *buf, size_t len, cwc_chunk_res_t *out);
void cwc_scan_max_line(const uint8_t *buf, size_t len, cwc_chunk_res_t *out);
void cwc_scan_max_line_ex(const uint8_t *buf, size_t len, bool c_locale, cwc_chunk_res_t *out);
void cwc_scan_chunk(const uint8_t *buf, size_t len, uint32_t flags, cwc_chunk_res_t *out);

// Display width of a single Unicode scalar value (0, 1, or 2)
[[nodiscard]] uint32_t cwc_utf8_display_width(uint32_t cp);

// Portable scalar reference kernels (exposed for parity testing)
void cwc_scan_chunk_scalar(const uint8_t *buf, size_t len, uint32_t flags, cwc_chunk_res_t *out);

// Engine entry points (engine.c)
[[nodiscard]] uint32_t cwc_detect_threads(void);
[[nodiscard]] int cwc_count_fd(int fd, uint32_t flags, uint32_t threads, cwc_counts_t *out,
                               bool *out_is_regular, int *out_errno);
[[nodiscard]] int cwc_count_file(const char *path, uint32_t flags, uint32_t threads,
                                 cwc_counts_t *out, bool *out_is_regular, bool *out_is_dir,
                                 int *out_errno);
[[nodiscard]] int cwc_run(const cwc_cfg_t *cfg, const char *const *paths, size_t path_count,
                          int out_fd, int err_fd);
