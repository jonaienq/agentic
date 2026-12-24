#pragma once

#include "ast.h"
#include "common.h"
#include "val.h"

typedef struct cjq_var_bind {
    const char *name;
    uint32_t len;
    cjq_val_t val;
    struct cjq_var_bind *prev;
} cjq_var_bind_t;

// Callback invoked for each output value emitted by a jq filter.
// Return false to abort evaluation early (e.g. `first`, `limit`, `break`, error).
typedef bool (*cjq_emit_fn)(cjq_val_t val, void *udata);

typedef struct {
    cjq_arena_t *arena;        // per-document evaluation arena
    cjq_var_bind_t *globals;   // --arg / --argjson / --slurpfile / --rawfile / $ARGS / $ENV
    cjq_val_t *inputs;         // optional remaining input stream for `input` / `inputs`
    size_t input_idx;
    size_t input_count;
    bool has_error;
    bool is_halted;
    int halt_code;
    cjq_val_t error_val;       // active uncaught error value
    char err_msg[512];
} cjq_eval_ctx_t;

void cjq_eval_ctx_init(cjq_eval_ctx_t *ctx, cjq_arena_t *arena, cjq_var_bind_t *globals);

// Evaluate `ast` on `input`, invoking `emit(out_val, udata)` for every yielded value.
// Returns true on normal completion, false on uncaught runtime error (message in ctx->err_msg).
bool cjq_eval(cjq_eval_ctx_t *ctx, const cjq_ast_t *ast, cjq_val_t input, cjq_emit_fn emit,
              void *udata);
