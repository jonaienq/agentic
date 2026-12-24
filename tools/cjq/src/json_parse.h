#pragma once

#include "common.h"
#include "val.h"

typedef enum : uint8_t {
    CJQ_PARSE_OK = 0,
    CJQ_PARSE_EOF = 1,
    CJQ_PARSE_ERR = 2,
} cjq_parse_status_t;

// Parse a single JSON value from [*pos, end) into *out using arena `a`.
// Advances *pos past the parsed value (and skips leading whitespace).
// Supports strict RFC 8259 JSON, zero-copy unescaped strings, exact int64 fast path,
// UTF-16 surrogate pairs, and clean error reporting in err_buf.
cjq_parse_status_t cjq_json_parse_one(cjq_arena_t *a, const char **pos, const char *end,
                                      cjq_val_t *out, char *err_buf, size_t err_cap);
