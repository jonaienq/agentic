#pragma once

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
