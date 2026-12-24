#pragma once

#include "ast.h"
#include "common.h"
#include "jq_eval.h"
#include "val.h"

// Zero-DOM / On-Demand SIMD Direct Path + Parallel NDJSON Engine.

typedef struct cjq_fast_plan cjq_fast_plan_t;

// Analyze `ast` to see if it qualifies for the zero-DOM SIMD fast path
// (field/index chains, .[] | .field, select(.k == "v") | .field, length, passthrough).
// Returns nullptr if general DOM evaluator should be used.
cjq_fast_plan_t *cjq_fast_plan_compile(const cjq_ast_t *ast, const cjq_fmt_opts_t *fmt_opts,
                                       bool has_globals);
void cjq_fast_plan_destroy(cjq_fast_plan_t *plan);

typedef struct {
    bool ok;
    bool emitted_any;
    bool last_truthy;
    char err_msg[256];
} cjq_fast_result_t;

// Execute a compiled fast plan over a contiguous input buffer [buf, buf+len) writing directly
// to `out_fd` (with automatic parallel NDJSON splitting when buf >= 2 MiB and NDJSON detected!).
// Returns true if handled completely by fast path, false if caller should fall back to general VM.
bool cjq_fast_exec_buffer(const cjq_fast_plan_t *plan, const char *buf, size_t len, int out_fd,
                          const char *line_term, size_t line_term_len, bool unbuffered,
                          uint32_t threads, cjq_fast_result_t *res);

// Stream a file descriptor in 256 KiB read() chunks (low ~2-3 MiB RSS, L2-hot, zero mmap page faults)
// through a compiled fast plan.
// Returns true if handled completely (check res->ok / res->err_msg).
// Returns false ONLY when nothing has been written to out_fd yet (e.g. non-NDJSON multi-line JSON
// array, or an error before first flush requiring general VM fallback).
// On false return:
// - If `is_reg` is true, caller may lseek(fd, 0, SEEK_SET) and mmap/read normally.
// - If `is_reg` is false and `unconsumed` is non-null, any already-read bytes are moved into
//   `unconsumed` so non-seekable streams (stdin/pipes) lose zero bytes.
bool cjq_fast_exec_stream_fd(const cjq_fast_plan_t *plan, int fd, bool is_reg, int out_fd,
                             const char *line_term, size_t line_term_len, bool unbuffered,
                             cjq_buf_t *unconsumed, cjq_fast_result_t *res);

// Parallel pread()-based NDJSON fast-path execution over a regular file descriptor `fd` of size
// `file_size` (>= 2 MiB). Each worker reads its newline-aligned slice in 256 KiB chunks via pread(),
// keeping multi-threaded RSS low without whole-file mmap page faults.
// Returns true if handled completely, false if non-NDJSON or fallback needed (nothing written yet).
bool cjq_fast_exec_parallel_fd(const cjq_fast_plan_t *plan, int fd, size_t file_size, int out_fd,
                               const char *line_term, size_t line_term_len, uint32_t threads,
                               cjq_fast_result_t *res);

// Parallel general-VM NDJSON runner for large NDJSON buffers (>= 2 MiB) when fast path doesn't apply!
// Runs per-thread isolated bump arenas + cjq_eval over newline-aligned chunks with ordered output.
bool cjq_parallel_ndjson_eval(const cjq_ast_t *ast, const char *buf, size_t len,
                              const cjq_fmt_opts_t *fmt_opts, cjq_var_bind_t *globals,
                              int out_fd, const char *line_term, size_t line_term_len,
                              uint32_t threads, cjq_fast_result_t *res);
