#pragma once

#include "ast.h"
#include "common.h"
#include "val.h"

typedef enum : uint8_t {
    CJQ_PARSE_OK = 0,
    CJQ_PARSE_EOF = 1,
    CJQ_PARSE_ERR = 2,
    CJQ_PARSE_STOPPED = 3,
} cjq_parse_status_t;

// Callback invoked for each `--stream` event (`[path, leaf]` or closing `[path]`).
// Return false to stop streaming early (causes cjq_json_stream_parse_one to return
// CJQ_PARSE_STOPPED).
typedef bool (*cjq_stream_event_fn)(cjq_val_t event, void *udata);

// Parse a single JSON value from [*pos, end) into *out using arena `a`.
// Advances *pos past the parsed value (and skips leading whitespace).
// Supports strict RFC 8259 JSON, zero-copy unescaped strings, exact int64 fast path,
// UTF-16 surrogate pairs, and clean error reporting in err_buf.
cjq_parse_status_t cjq_json_parse_one(cjq_arena_t *a, const char **pos, const char *end,
                                      cjq_val_t *out, char *err_buf, size_t err_cap);

// Extended variant supporting opt-in JSONC mode (`jsonc == true`):
// allows `// ...` single-line comments, `/* ... */` multi-line block comments (rejecting
// unterminated `/*`), and trailing commas before `]` and `}`.
// When `jsonc == false`, behavior and performance match strict `cjq_json_parse_one`.
cjq_parse_status_t cjq_json_parse_one_ex(cjq_arena_t *a, const char **pos, const char *end,
                                         bool jsonc, cjq_val_t *out, char *err_buf,
                                         size_t err_cap);

// Stream-parse a single JSON value from [*pos, end) in O(depth) memory, emitting jq `--stream`
// events (`[path, leaf]` and closing `[path]`) into `ev_arena` and invoking `on_event` for each.
// The callback may reset `ev_arena` between events; active object keys on the path stack are kept
// independent of `ev_arena`.
cjq_parse_status_t cjq_json_stream_parse_one(cjq_arena_t *ev_arena, const char **pos,
                                             const char *end, cjq_stream_event_fn on_event,
                                             void *udata, char *err_buf, size_t err_cap);

// Stream-parse all concatenated JSON values from file descriptor `fd` in bounded `chunk_size`
// read() chunks (0 defaults to 256 KiB), emitting jq `--stream` events in O(depth) memory.
// Automatically strips an optional leading UTF-8 BOM.
// Event string/number views are valid for the duration of `on_event` (the callback may reset
// `ev_arena` between events and must not retain pointers into `event` after returning).
// On read() failure, sets `*is_read_err = true` (if non-null) and returns CJQ_PARSE_ERR.
cjq_parse_status_t cjq_json_stream_parse_fd_ex(int fd, size_t chunk_size, cjq_arena_t *ev_arena,
                                               cjq_stream_event_fn on_event, void *udata,
                                               char *err_buf, size_t err_cap, bool *is_read_err);

cjq_parse_status_t cjq_json_stream_parse_fd(int fd, cjq_arena_t *ev_arena,
                                            cjq_stream_event_fn on_event, void *udata,
                                            char *err_buf, size_t err_cap, bool *is_read_err);

// ============================================================================
// Fused Zero-Allocation `--stream` Direct Fast Path
// ============================================================================

typedef enum : uint8_t {
    CJQ_SPROJ_IDENTITY = 0, // .    -> [path, leaf] / [path]
    CJQ_SPROJ_LEAF = 1,     // .[1] -> leaf / null
    CJQ_SPROJ_PATH = 2,     // .[0] -> path
} cjq_stream_proj_t;

typedef enum : uint8_t {
    CJQ_SPRED_LEN_EQ_2 = 0,  // length == 2 (or != 1)
    CJQ_SPRED_LEN_EQ_1 = 1,  // length == 1 (or != 2)
    CJQ_SPRED_PATH_STR = 2,  // .[0][idx] == "str" (or !=)
    CJQ_SPRED_PATH_INT = 3,  // .[0][idx] == N (or !=)
    CJQ_SPRED_PATH_LEN = 4,  // (.[0] | length) == N (or !=)
    CJQ_SPRED_LEAF_TYPE = 5, // (.[1] | type) == "t" (or !=)
} cjq_stream_pred_kind_t;

enum : uint32_t { CJQ_STREAM_MAX_PREDS = 8u };

typedef struct {
    cjq_stream_pred_kind_t kind;
    bool negated;
    cjq_kind_t target_kind;
    int64_t path_idx;
    int64_t int_val;
    const char *str;
    uint32_t str_len;
} cjq_stream_pred_t;

typedef struct {
    cjq_stream_proj_t proj;
    uint32_t pred_count;
    cjq_stream_pred_t preds[CJQ_STREAM_MAX_PREDS];
    bool needs_path_keys;
    bool needs_path_fmt;
    bool inc_path_fmt;
    bool can_skip_close;
    bool skip_all_leaves;
    bool only_last_key_eq;
    bool has_leaf_type_pred;
} cjq_stream_fast_plan_t;

typedef struct {
    cjq_buf_t *out; // caller-owned staging/output buffer
    int out_fd;     // >= 0 to flush automatically to fd; < 0 to only append to `out`
    const char *line_term;
    size_t line_term_len;
    bool raw_output;
    bool raw_output0;
    bool unbuffered;
    bool emitted_any;
    bool last_truthy;
    bool pipe_broken;
    bool had_error;
    char err_msg[256];
} cjq_stream_fast_out_t;

// Analyze a jq filter AST for the zero-allocation `--stream` fast path.
// Returns true and populates *out_plan when the filter + formatting options qualify.
bool cjq_stream_fast_plan_compile(const cjq_ast_t *ast, const cjq_fmt_opts_t *fmt_opts,
                                  cjq_stream_fast_plan_t *out_plan);

// Execute a compiled `--stream` fast plan directly over fd in bounded `chunk_size` read() chunks.
cjq_parse_status_t cjq_json_stream_fast_fd_ex(int fd, size_t chunk_size,
                                              const cjq_stream_fast_plan_t *plan,
                                              cjq_stream_fast_out_t *out, char *err_buf,
                                              size_t err_cap, bool *is_read_err);

cjq_parse_status_t cjq_json_stream_fast_fd(int fd, const cjq_stream_fast_plan_t *plan,
                                           cjq_stream_fast_out_t *out, char *err_buf,
                                           size_t err_cap, bool *is_read_err);
