#pragma once

#include "common.h"

#include <sys/types.h>

// Regex / matching flags (-f / --flags)
enum : uint32_t {
    CSD_FLAG_ICASE = 1u << 0,     // i: case-insensitive
    CSD_FLAG_MULTILINE = 1u << 1, // m: ^ and $ match line boundaries
    CSD_FLAG_DOTALL = 1u << 2,    // s: . matches newline
    CSD_FLAG_WORD = 1u << 3,      // w: whole-word boundary match
};

typedef enum {
    CSD_MODE_LITERAL_CS = 0, // Pure SIMD ag_simd_find_lit (zero dlopen)
    CSD_MODE_LITERAL_CI,     // Fast ASCII case-insensitive literal (zero dlopen)
    CSD_MODE_LITERAL_WORD,   // Literal with word boundaries (CS or CI, zero dlopen)
    CSD_MODE_PCRE2,          // PCRE2 JIT regex engine
    CSD_MODE_POSIX,          // POSIX ERE fallback (<regex.h>)
} csd_mode_t;

typedef struct {
    bool fixed_strings;      // -F / --fixed-strings
    uint32_t flags;          // bitmask of CSD_FLAG_*
    size_t max_replacements; // -n / --max-replacements (0 = unlimited)
    bool across;             // -A / --across (force whole-input matching)
} csd_compile_opts_t;

typedef enum {
    CSD_SEG_LIT = 0,
    CSD_SEG_GROUP_NUM,
    CSD_SEG_UPPER_ONE, // \u
    CSD_SEG_LOWER_ONE, // \l
    CSD_SEG_UPPER_ALL, // \U
    CSD_SEG_LOWER_ALL, // \L
    CSD_SEG_CASE_END,  // \E
} csd_repl_seg_kind_t;

typedef struct {
    csd_repl_seg_kind_t kind;
    size_t off;   // offset into repl_lit_buf (for CSD_SEG_LIT)
    size_t len;   // length in repl_lit_buf (for CSD_SEG_LIT)
    uint32_t grp; // capture group index (for CSD_SEG_GROUP_NUM; 0 = full match)
} csd_repl_seg_t;

typedef struct {
    csd_mode_t mode;
    uint32_t flags;
    size_t max_replacements;
    bool across;

    // Pattern storage (for literal modes)
    char *lit_find;
    char *lit_find_lower;
    size_t lit_find_len;

    // Mandatory literal prefilter (for regex modes)
    char *prefilter;
    char *prefilter_lower;
    size_t prefilter_len;
    bool prefilter_is_prefix;
    bool prefilter_ci;

    // Structural properties (for streaming stdin & parallel single-file chunking)
    bool can_match_newline;
    bool has_bol_anchor;
    bool has_eol_anchor;
    bool has_subject_anchor;
    bool can_stream_lines;
    bool can_parallel_chunks;

    // Compiled replacement template
    char *repl_lit_buf;
    size_t repl_lit_len;
    csd_repl_seg_t *repl_segs;
    size_t repl_seg_count;
    bool repl_is_plain;
    bool repl_has_case;

    // Regex backend opaque handles (PCRE2 or POSIX regex_t)
    void *re_pcre2;
    bool pcre2_jit;
    bool pcre2_utf;
    void *posix_re;
    uint32_t capture_count;
} csd_engine_t;

// Per-thread reusable scratch context (avoids per-file allocations in workers)
typedef struct {
    void *re_match_data;
} csd_worker_ctx_t;

// Parse -f / --flags string into flags bitmask (accumulates; 'c' clears ICASE).
bool csd_parse_flags(const char *flag_str, uint32_t *flags_io, char *bad_flag_out);

// Compile find/replace engine. Thread-safe read-only once compiled.
[[nodiscard]] bool csd_engine_compile(csd_engine_t *eng,
                                      const char *find,
                                      size_t find_len,
                                      const char *repl,
                                      size_t repl_len,
                                      csd_compile_opts_t opts,
                                      char *err_buf,
                                      size_t err_cap);

void csd_engine_destroy(csd_engine_t *eng);

// Initialize / destroy per-thread worker context for an engine.
void csd_worker_ctx_init(csd_worker_ctx_t *wctx, const csd_engine_t *eng);
void csd_worker_ctx_destroy(csd_worker_ctx_t *wctx);

// Execute replacement on an input buffer with explicit max replacement limit (0 = unlimited).
// Fast path: if *out_replacements == 0, `out` is untouched (zero copy / zero alloc).
// Otherwise `out->len` is reset to 0 and populated with the transformed output.
[[nodiscard]] bool csd_engine_replace_limit(const csd_engine_t *eng,
                                            csd_worker_ctx_t *wctx,
                                            const char *input,
                                            size_t input_len,
                                            size_t max_repl,
                                            ag_buf_t *out,
                                            size_t *out_replacements);

// Execute replacement on an input buffer using eng->max_replacements.
[[nodiscard]] bool csd_engine_replace(const csd_engine_t *eng,
                                      csd_worker_ctx_t *wctx,
                                      const char *input,
                                      size_t input_len,
                                      ag_buf_t *out,
                                      size_t *out_replacements);

// Execute sequential multi-expression replacement on an input buffer.
// Fast path: if *out_replacements == 0, `out` is untouched (zero copy / zero alloc).
[[nodiscard]] bool csd_engines_replace(const csd_engine_t *engines,
                                       size_t engine_count,
                                       csd_worker_ctx_t *wctxs,
                                       const char *input,
                                       size_t input_len,
                                       ag_buf_t *out,
                                       ag_buf_t *scratch,
                                       size_t *out_replacements);

// Stream replacement directly from in_fd to out_fd using 256 KiB chunks when safe
// (O(1) memory for literal and line-based regex stdin pipelines).
[[nodiscard]] bool csd_engine_stream_fd(const csd_engine_t *eng,
                                        int in_fd,
                                        int out_fd,
                                        size_t *out_replacements,
                                        char *err_buf,
                                        size_t err_cap);

// Stream sequential multi-expression replacement from in_fd to out_fd.
[[nodiscard]] bool csd_engines_stream_fd(const csd_engine_t *engines,
                                         size_t engine_count,
                                         int in_fd,
                                         int out_fd,
                                         size_t *out_replacements,
                                         char *err_buf,
                                         size_t err_cap);

// Validate backup suffix (non-empty and contains no '/').
bool csd_validate_backup_suffix(const char *suffix);

typedef enum {
    CSD_FAST_IN_PLACE = 0,
    CSD_FAST_STDOUT,
    CSD_FAST_CHECK,
} csd_fast_mode_t;

// High-speed single-file processor using bounded 256 KiB streaming for large (>= 256 KiB)
// line-safe inputs (O(1) RSS for stdout, lazy-open atomic in-place, and check modes),
// falling back cleanly to mmap/read for small files or cross-line/across patterns.
[[nodiscard]] bool csd_process_file_fast(const csd_engine_t *eng,
                                         const char *path,
                                         csd_fast_mode_t mode,
                                         bool skip_binary,
                                         int out_fd,
                                         size_t threads,
                                         size_t *out_replacements,
                                         bool *out_skipped_binary,
                                         char *err_buf,
                                         size_t err_cap);

// Same as csd_process_file_fast with optional backup suffix (nullptr = no backup).
[[nodiscard]] bool csd_process_file_fast_ex(const csd_engine_t *eng,
                                            const char *path,
                                            csd_fast_mode_t mode,
                                            bool skip_binary,
                                            int out_fd,
                                            size_t threads,
                                            const char *backup_suffix,
                                            size_t *out_replacements,
                                            bool *out_skipped_binary,
                                            char *err_buf,
                                            size_t err_cap);

// Multi-expression single-file processor with optional backup suffix (nullptr = no backup).
[[nodiscard]] bool csd_process_file_multi(const csd_engine_t *engines,
                                          size_t engine_count,
                                          csd_worker_ctx_t *wctxs,
                                          const char *path,
                                          csd_fast_mode_t mode,
                                          bool skip_binary,
                                          int out_fd,
                                          const char *backup_suffix,
                                          ag_buf_t *in_buf,
                                          ag_buf_t *out_buf,
                                          ag_buf_t *scratch_buf,
                                          size_t *out_replacements,
                                          bool *out_skipped_binary,
                                          char *err_buf,
                                          size_t err_cap);

// Binary file detection: returns true if a NUL byte exists in the first 8 KiB.
bool csd_is_binary(const char *data, size_t len);

// Atomically write `data[0..len)` to `path` via same-dir mkstemp + fchmod + rename.
[[nodiscard]] bool csd_atomic_write_file(const char *path,
                                         const char *data,
                                         size_t len,
                                         mode_t mode,
                                         char *err_buf,
                                         size_t err_cap);

// Process a single file in-place atomically (skips write if 0 replacements, skips binary if requested).
[[nodiscard]] bool csd_process_file_in_place(const csd_engine_t *eng,
                                             csd_worker_ctx_t *wctx,
                                             const char *path,
                                             bool skip_binary,
                                             ag_buf_t *in_buf,
                                             ag_buf_t *out_buf,
                                             size_t *out_replacements,
                                             bool *out_skipped_binary,
                                             char *err_buf,
                                             size_t err_cap);

// Same as csd_process_file_in_place with optional backup suffix (nullptr = no backup).
[[nodiscard]] bool csd_process_file_in_place_ex(const csd_engine_t *eng,
                                                csd_worker_ctx_t *wctx,
                                                const char *path,
                                                bool skip_binary,
                                                const char *backup_suffix,
                                                ag_buf_t *in_buf,
                                                ag_buf_t *out_buf,
                                                size_t *out_replacements,
                                                bool *out_skipped_binary,
                                                char *err_buf,
                                                size_t err_cap);

// Generate standard unified diff with `context_lines` context and optional ANSI color.
[[nodiscard]] bool csd_unified_diff(const char *path,
                                    const char *old_data,
                                    size_t old_len,
                                    const char *new_data,
                                    size_t new_len,
                                    size_t context_lines,
                                    bool use_color,
                                    ag_buf_t *out);
