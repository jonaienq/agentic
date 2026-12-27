#include "fast_path.h"

#include "json_parse.h"
#include "simd.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <unistd.h>

#ifdef __APPLE__
#include <pthread/qos.h>
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#elif defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

constexpr uint32_t CJQ_FAST_MAX_STEPS = 32;
constexpr uint32_t CJQ_FAST_MAX_PRED_PATH = 16;
constexpr uint32_t CJQ_FAST_MAX_PROJ_FIELDS = 16;
constexpr uint32_t CJQ_FAST_MAX_WATCH = 20;
constexpr uint32_t CJQ_FAST_MAX_FUSED_PREDS = 4;
constexpr uint32_t CJQ_FAST_MAX_COMMA_BRANCHES = 16;
constexpr size_t CJQ_PARALLEL_MIN_BYTES = 2ULL * 1024ULL * 1024ULL;
constexpr size_t CJQ_PARALLEL_CHUNK_TARGET = 512ULL * 1024ULL;
constexpr uint32_t CJQ_PARALLEL_MAX_THREADS = 12;
constexpr size_t CJQ_OUT_FLUSH_THRESHOLD = 65536;
constexpr size_t CJQ_STREAM_BUF_SIZE = 256ULL * 1024ULL;

static const char k_null_lit[4] = {'n', 'u', 'l', 'l'};

typedef enum : uint8_t {
    FAST_STEP_FIELD = 0,
    FAST_STEP_INDEX = 1,
    FAST_STEP_ITER = 2,
    FAST_STEP_SELECT = 3,
    FAST_STEP_LENGTH = 4,
    FAST_STEP_MAP_ADD = 5,
    FAST_STEP_OBJ_PROJ = 6,
} fast_step_kind_t;

typedef enum : uint8_t {
    VTAG_OTHER = 0,
    VTAG_SIMPLE_STR = 1, // "..." with NO '\\' and NO <0x20
    VTAG_SIMPLE_NUM = 2, // integer or simple decimal, NO 'e'/'E', <= 18 chars, not -0
    VTAG_LIT = 3,        // exact "true", "false", or "null"
} fast_val_tag_t;

typedef enum : uint8_t {
    PRED_SEG_FIELD = 0,
    PRED_SEG_INDEX = 1,
} pred_seg_kind_t;

typedef struct {
    pred_seg_kind_t kind;
    bool optional;
    const char *key;
    size_t key_len;
    bool key_simple;
    uint32_t index;
} pred_seg_t;

typedef enum : uint8_t {
    PRED_OP_TRUTHY = 0,
    PRED_OP_EQ,
    PRED_OP_NE,
    PRED_OP_LT,
    PRED_OP_LE,
    PRED_OP_GT,
    PRED_OP_GE,
} pred_op_t;

typedef enum : uint8_t {
    PRED_LIT_NULL = 0,
    PRED_LIT_FALSE,
    PRED_LIT_TRUE,
    PRED_LIT_INT,
    PRED_LIT_NUM,
    PRED_LIT_STR,
} pred_lit_kind_t;

typedef struct {
    pred_seg_t path[CJQ_FAST_MAX_PRED_PATH];
    uint32_t path_len;
    pred_op_t op;
    pred_lit_kind_t lit_kind;
    int64_t lit_i64;
    double lit_num;
    const char *lit_str;
    size_t lit_str_len;
} fast_select_t;

typedef enum : uint8_t {
    PROJ_VAL_PATH = 0,
    PROJ_VAL_LIT = 1,
    PROJ_VAL_PRED = 2,
} proj_val_kind_t;

typedef struct {
    const char *out_key;
    size_t out_key_len;
    const char *prefix; // pre-formatted '{"k":' (i==0) or ',"k":' (i>0)
    size_t prefix_len;
    proj_val_kind_t kind;
    int8_t watch_slot; // top-level watch slot index, or -1 if literal / self / index root
    union {
        struct {
            pred_seg_t segs[CJQ_FAST_MAX_PRED_PATH];
            uint32_t seg_count;
        } path;
        struct {
            const char *json;
            size_t json_len;
        } lit;
        fast_select_t pred;
    } u;
} fast_proj_field_t;

typedef struct {
    const char *key;
    size_t key_len;
    uint8_t first_byte;
    bool simple;
} fast_watch_key_t;

typedef struct {
    fast_watch_key_t keys[CJQ_FAST_MAX_WATCH];
    uint32_t count;
    uint64_t fb_lo; // ASCII 0..63 first-byte mask
    uint64_t fb_hi; // ASCII 64..127 first-byte mask
    bool has_non_ascii_first;
    int8_t fb_slot[128]; // -1 = none, >=0 = unique slot, -2 = multiple keys share first byte
} fast_watch_t;

typedef struct {
    fast_proj_field_t *fields;
    uint32_t field_count;
    fast_watch_t watch;
    bool needs_obj_root; // true if at least one field/pred accesses a top-level object field
} fast_obj_proj_t;

typedef enum : uint8_t {
    FUSE_NONE = 0,
    FUSE_FIELD1 = 1,       // .k0
    FUSE_FIELD2 = 2,       // .k0.k1
    FUSE_SELECT_FIELD = 3, // select(...) x 1..4 | .k0 [.k1 ...]
    FUSE_SELECT_PROJ = 4,  // select(...) x 0..4 | { ... }
} fast_fuse_kind_t;

typedef struct {
    fast_fuse_kind_t kind;
    uint32_t start_step; // 0 for root, 1 for right after leading FAST_STEP_ITER
    uint32_t pred_count;
    const fast_select_t *preds[CJQ_FAST_MAX_FUSED_PREDS];
    int8_t pred_watch_slot[CJQ_FAST_MAX_FUSED_PREDS];
    uint32_t pred_watch_mask; // bitmask of watch slots needed for predicates
    fast_watch_t watch;
    // For FUSE_FIELD1 / FUSE_FIELD2 / FUSE_SELECT_FIELD:
    int8_t out_watch_slot;
    uint32_t tail_step_start; // first step index after the fused root key(s)
    // For FUSE_SELECT_PROJ:
    const fast_obj_proj_t *proj;
    int8_t proj_watch_slot[CJQ_FAST_MAX_PROJ_FIELDS];
} fast_fused_t;

typedef struct fast_step fast_step_t;

struct fast_step {
    fast_step_kind_t kind;
    bool optional;
    union {
        struct {
            const char *key;
            size_t key_len;
            bool key_simple;
        } field;
        struct {
            int64_t index;
        } idx;
        fast_select_t sel;
        struct {
            fast_step_t *sub_steps;
            uint32_t sub_count;
            bool fuse_select_field;
        } map_add;
        fast_obj_proj_t proj;
    } u;
};

typedef enum : uint8_t {
    COMMA_NONE = 0,
    COMMA_MULTI_FIELD = 1, // e.g. `.name, .lockfileVersion` or `.a, .b.c`
    COMMA_SHARED_ARR = 2,  // e.g. `.items[0], .items[-1]` or `.[0], .[-1]`
} fast_comma_kind_t;

typedef struct {
    cjq_fast_plan_t *sub_plan; // owns tail steps (step_count >= 1)
    int8_t watch_slot;         // for COMMA_MULTI_FIELD
    int64_t arr_idx;           // for COMMA_SHARED_ARR
    uint32_t tail_step_start;  // first step to execute on extracted slice
} fast_comma_branch_t;

typedef struct {
    fast_comma_kind_t kind;
    uint32_t branch_count;
    fast_comma_branch_t branches[CJQ_FAST_MAX_COMMA_BRANCHES];
    fast_watch_t watch; // for COMMA_MULTI_FIELD
    // For COMMA_SHARED_ARR: shared leading field prefix steps (0..4)
    fast_step_t prefix_fields[4];
    uint32_t prefix_count;
    bool arr_optional;
} fast_comma_t;

typedef enum : uint8_t {
    AF_NONE = 0,
    AF_ARR_COUNT = 1,    // `[<prefix>[] | select(...) [| .field]] | length`
    AF_ARR_COLLECT = 2,  // `[<prefix>[] | select(...) [| .field]]`
    AF_OBJ_TE_COUNT = 3, // `[<prefix> | to_entries[] | select(.value.<pred>) [| .key|.value|.value.<f>]] | length`
} fast_arr_filter_kind_t;

typedef struct {
    fast_arr_filter_kind_t kind;
    fast_step_t prefix_fields[2];
    uint32_t prefix_count;
    fast_select_t sel; // predicate evaluated directly on each element (or object value for to_entries)
    bool has_proj_field;
    const char *proj_key;
    size_t proj_key_len;
    bool proj_key_simple;
    bool proj_same_as_sel; // true if proj_key == sel.path[0].key
} fast_arr_filter_t;

struct cjq_fast_plan {
    cjq_arena_t arena;
    cjq_fmt_opts_t fmt;
    fast_step_t steps[CJQ_FAST_MAX_STEPS];
    uint32_t step_count;
    fast_fused_t root_fuse;       // fused plan starting at step 0
    fast_fused_t iter_fuse;       // fused plan starting at step 1 (when step 0 is FAST_STEP_ITER)
    fast_comma_t comma;           // multi-branch comma plan (when comma.kind != COMMA_NONE)
    fast_arr_filter_t arr_filter; // zero-DOM array/to_entries filter+count/collect plan
};

// ============================================================================
// Pattern Compilation (AST -> Flat Zero-DOM Step Plan)
// ============================================================================

static bool extract_literal(const cjq_ast_t *node, cjq_arena_t *arena, pred_lit_kind_t *out_kind,
                            int64_t *out_i64, double *out_num, const char **out_str,
                            size_t *out_str_len) {
    if (node == nullptr || node->optional) {
        return false;
    }
    if (node->kind == CJQ_AST_UNOP && node->u.unop.arg != nullptr &&
        node->u.unop.arg->kind == CJQ_AST_LIT && !node->u.unop.arg->optional) {
        cjq_val_t v = node->u.unop.arg->u.lit;
        if (v.kind == CJQ_INT && v.u.i64 != INT64_MIN) {
            *out_kind = PRED_LIT_INT;
            *out_i64 = -v.u.i64;
            *out_num = -(double)v.u.i64;
            return true;
        }
        if (v.kind == CJQ_NUM && v.u.num != nullptr) {
            *out_kind = PRED_LIT_NUM;
            *out_num = -v.u.num->d;
            return true;
        }
        return false;
    }
    if (node->kind != CJQ_AST_LIT) {
        return false;
    }
    cjq_val_t v = node->u.lit;
    switch (v.kind) {
    case CJQ_NULL:
        *out_kind = PRED_LIT_NULL;
        return true;
    case CJQ_FALSE:
        *out_kind = PRED_LIT_FALSE;
        return true;
    case CJQ_TRUE:
        *out_kind = PRED_LIT_TRUE;
        return true;
    case CJQ_INT:
        *out_kind = PRED_LIT_INT;
        *out_i64 = v.u.i64;
        *out_num = (double)v.u.i64;
        return true;
    case CJQ_NUM:
        if (v.u.num == nullptr) {
            return false;
        }
        *out_kind = PRED_LIT_NUM;
        *out_num = v.u.num->d;
        return true;
    case CJQ_STR: {
        if (v.u.str == nullptr) {
            return false;
        }
        char *copy = cjq_arena_strndup(arena, v.u.str->ptr, v.u.str->len);
        if (copy == nullptr) {
            return false;
        }
        *out_kind = PRED_LIT_STR;
        *out_str = copy;
        *out_str_len = v.u.str->len;
        return true;
    }
    default:
        return false;
    }
}

static bool is_simple_json_str(const char *s, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        unsigned char c = (unsigned char)s[i];
        if (c < 0x20u || c == '"' || c == '\\') {
            return false;
        }
    }
    return true;
}

static int8_t watch_add_key(fast_watch_t *w, const char *key, size_t key_len, bool simple) {
    if (w->count == 0) {
        memset(w->fb_slot, -1, sizeof(w->fb_slot));
    }
    for (uint32_t i = 0; i < w->count; ++i) {
        if (w->keys[i].key_len == key_len &&
            (key_len == 0 || memcmp(w->keys[i].key, key, key_len) == 0)) {
            return (int8_t)i;
        }
    }
    if (w->count >= CJQ_FAST_MAX_WATCH) {
        return -1;
    }
    uint8_t fb = key_len > 0 ? (uint8_t)key[0] : (uint8_t)'"';
    uint32_t slot = w->count++;
    if (fb < 64u) {
        w->fb_lo |= (1ULL << fb);
    } else if (fb < 128u) {
        w->fb_hi |= (1ULL << (fb - 64u));
    } else {
        w->has_non_ascii_first = true;
    }
    if (fb < 128u && simple) {
        if (w->fb_slot[fb] == -1) {
            w->fb_slot[fb] = (int8_t)slot;
        } else {
            w->fb_slot[fb] = -2;
        }
    } else if (fb < 128u) {
        w->fb_slot[fb] = -2;
    }
    w->keys[slot] = (fast_watch_key_t){
        .key = key,
        .key_len = key_len,
        .first_byte = fb,
        .simple = simple,
    };
    return (int8_t)slot;
}

static bool compile_pred_path(const cjq_ast_t *node, cjq_arena_t *arena, pred_seg_t *segs,
                              uint32_t *count) {
    if (node == nullptr) {
        return true;
    }
    switch (node->kind) {
    case CJQ_AST_IDENTITY:
        return !node->optional;
    case CJQ_AST_PIPE:
        if (node->optional) {
            return false;
        }
        return compile_pred_path(node->u.pair.lhs, arena, segs, count) &&
               compile_pred_path(node->u.pair.rhs, arena, segs, count);
    case CJQ_AST_FIELD: {
        if (!compile_pred_path(node->u.field.base, arena, segs, count)) {
            return false;
        }
        if (*count >= CJQ_FAST_MAX_PRED_PATH) {
            return false;
        }
        char *kcopy = cjq_arena_strndup(arena, node->u.field.name, node->u.field.len);
        if (kcopy == nullptr) {
            return false;
        }
        segs[*count] = (pred_seg_t){
            .kind = PRED_SEG_FIELD,
            .optional = node->optional,
            .key = kcopy,
            .key_len = node->u.field.len,
            .key_simple = is_simple_json_str(kcopy, node->u.field.len),
            .index = 0,
        };
        (*count)++;
        return true;
    }
    case CJQ_AST_INDEX: {
        if (!compile_pred_path(node->u.index.base, arena, segs, count)) {
            return false;
        }
        if (*count >= CJQ_FAST_MAX_PRED_PATH || node->u.index.idx == nullptr ||
            node->u.index.idx->kind != CJQ_AST_LIT || node->u.index.idx->optional) {
            return false;
        }
        cjq_val_t iv = node->u.index.idx->u.lit;
        if (iv.kind == CJQ_INT && iv.u.i64 >= 0 && iv.u.i64 <= UINT32_MAX) {
            segs[*count] = (pred_seg_t){
                .kind = PRED_SEG_INDEX,
                .optional = node->optional,
                .key = nullptr,
                .key_len = 0,
                .key_simple = false,
                .index = (uint32_t)iv.u.i64,
            };
            (*count)++;
            return true;
        }
        if (iv.kind == CJQ_STR && iv.u.str != nullptr) {
            char *kcopy = cjq_arena_strndup(arena, iv.u.str->ptr, iv.u.str->len);
            if (kcopy == nullptr) {
                return false;
            }
            segs[*count] = (pred_seg_t){
                .kind = PRED_SEG_FIELD,
                .optional = node->optional,
                .key = kcopy,
                .key_len = iv.u.str->len,
                .key_simple = is_simple_json_str(kcopy, iv.u.str->len),
                .index = 0,
            };
            (*count)++;
            return true;
        }
        return false;
    }
    default:
        return false;
    }
}

static bool map_binop_to_pred(cjq_binop_t bop, bool flipped, pred_op_t *out_op) {
    switch (bop) {
    case CJQ_OP_EQ:
        *out_op = PRED_OP_EQ;
        return true;
    case CJQ_OP_NE:
        *out_op = PRED_OP_NE;
        return true;
    case CJQ_OP_LT:
        *out_op = flipped ? PRED_OP_GT : PRED_OP_LT;
        return true;
    case CJQ_OP_LE:
        *out_op = flipped ? PRED_OP_GE : PRED_OP_LE;
        return true;
    case CJQ_OP_GT:
        *out_op = flipped ? PRED_OP_LT : PRED_OP_GT;
        return true;
    case CJQ_OP_GE:
        *out_op = flipped ? PRED_OP_LE : PRED_OP_GE;
        return true;
    default:
        return false;
    }
}

static bool compile_cmp_expr(cjq_arena_t *arena, const cjq_ast_t *cond, fast_select_t *out_sel) {
    if (cond == nullptr || cond->optional || cond->kind != CJQ_AST_BINOP) {
        return false;
    }
    pred_op_t pop;
    // Try path <op> lit
    if (map_binop_to_pred(cond->u.binop.op, false, &pop)) {
        uint32_t plen = 0;
        *out_sel = (fast_select_t){};
        if (extract_literal(cond->u.binop.rhs, arena, &out_sel->lit_kind, &out_sel->lit_i64,
                            &out_sel->lit_num, &out_sel->lit_str, &out_sel->lit_str_len) &&
            compile_pred_path(cond->u.binop.lhs, arena, out_sel->path, &plen)) {
            out_sel->path_len = plen;
            out_sel->op = pop;
            return true;
        }
    }
    // Try lit <op> path
    if (map_binop_to_pred(cond->u.binop.op, true, &pop)) {
        uint32_t plen = 0;
        *out_sel = (fast_select_t){};
        if (extract_literal(cond->u.binop.lhs, arena, &out_sel->lit_kind, &out_sel->lit_i64,
                            &out_sel->lit_num, &out_sel->lit_str, &out_sel->lit_str_len) &&
            compile_pred_path(cond->u.binop.rhs, arena, out_sel->path, &plen)) {
            out_sel->path_len = plen;
            out_sel->op = pop;
            return true;
        }
    }
    return false;
}

static bool compile_select_cond(cjq_fast_plan_t *plan, const cjq_ast_t *cond) {
    if (cond == nullptr || cond->optional) {
        return false;
    }
    // Support `select(A and B)` as two sequential `select(A) | select(B)` steps
    if (cond->kind == CJQ_AST_BINOP && cond->u.binop.op == CJQ_OP_AND) {
        return compile_select_cond(plan, cond->u.binop.lhs) &&
               compile_select_cond(plan, cond->u.binop.rhs);
    }
    if (plan->step_count >= CJQ_FAST_MAX_STEPS) {
        return false;
    }
    fast_step_t step = {};
    step.kind = FAST_STEP_SELECT;

    if (cond->kind == CJQ_AST_BINOP) {
        if (compile_cmp_expr(&plan->arena, cond, &step.u.sel)) {
            plan->steps[plan->step_count++] = step;
            return true;
        }
        return false;
    }

    // Truthiness check: select(.a.b)
    uint32_t plen = 0;
    if (compile_pred_path(cond, &plan->arena, step.u.sel.path, &plen)) {
        step.u.sel.path_len = plen;
        step.u.sel.op = PRED_OP_TRUTHY;
        plan->steps[plan->step_count++] = step;
        return true;
    }
    return false;
}

static bool format_lit_to_arena(cjq_arena_t *arena, pred_lit_kind_t lk, int64_t li64, double lnum,
                                const char *lstr, size_t lstr_len, const char **out_json,
                                size_t *out_len) {
    cjq_buf_t b;
    cjq_buf_init(&b);
    bool ok = false;
    switch (lk) {
    case PRED_LIT_NULL:
        ok = cjq_buf_append(&b, "null", 4);
        break;
    case PRED_LIT_FALSE:
        ok = cjq_buf_append(&b, "false", 5);
        break;
    case PRED_LIT_TRUE:
        ok = cjq_buf_append(&b, "true", 4);
        break;
    case PRED_LIT_INT:
        ok = cjq_buf_append_i64(&b, li64);
        break;
    case PRED_LIT_NUM:
        ok = cjq_buf_append_double(&b, lnum);
        break;
    case PRED_LIT_STR:
        ok = cjq_buf_append_json_str(&b, lstr, lstr_len);
        break;
    }
    if (!ok) {
        cjq_buf_destroy(&b);
        return false;
    }
    char *copy = cjq_arena_strndup(arena, b.data ? b.data : "", b.len);
    size_t n = b.len;
    cjq_buf_destroy(&b);
    if (copy == nullptr) {
        return false;
    }
    *out_json = copy;
    *out_len = n;
    return true;
}

static bool compile_obj_proj_step(cjq_fast_plan_t *plan, const cjq_ast_t *node) {
    // Only compile compact non-colored object projections (pretty/color use general DOM VM)
    if (!plan->fmt.compact || plan->fmt.use_color || node->optional) {
        return false;
    }
    if (plan->step_count >= CJQ_FAST_MAX_STEPS || node->u.obj.count > CJQ_FAST_MAX_PROJ_FIELDS) {
        return false;
    }
    uint32_t n = node->u.obj.count;
    fast_proj_field_t *fields = nullptr;
    if (n > 0) {
        fields = (fast_proj_field_t *)cjq_arena_alloc_aligned(
            &plan->arena, (size_t)n * sizeof(fast_proj_field_t), alignof(fast_proj_field_t));
        if (fields == nullptr) {
            return false;
        }
        memset(fields, 0, (size_t)n * sizeof(fast_proj_field_t));
    }

    for (uint32_t i = 0; i < n; ++i) {
        const cjq_obj_entry_t *ent = &node->u.obj.entries[i];
        if (ent->key_is_var || ent->key == nullptr || ent->key->optional ||
            ent->key->kind != CJQ_AST_LIT || ent->key->u.lit.kind != CJQ_STR ||
            ent->key->u.lit.u.str == nullptr) {
            return false;
        }
        const char *kptr = ent->key->u.lit.u.str->ptr;
        size_t klen = ent->key->u.lit.u.str->len;
        // Reject duplicate output keys in projection (let general VM handle last-key overwrite)
        for (uint32_t j = 0; j < i; ++j) {
            if (fields[j].out_key_len == klen &&
                (klen == 0 || memcmp(fields[j].out_key, kptr, klen) == 0)) {
                return false;
            }
        }
        char *kcopy = cjq_arena_strndup(&plan->arena, kptr, klen);
        if (kcopy == nullptr) {
            return false;
        }
        fields[i].out_key = kcopy;
        fields[i].out_key_len = klen;
        fields[i].watch_slot = -1;

        if (ent->val == nullptr) {
            // Shorthand `{id}` -> `.id`
            fields[i].kind = PROJ_VAL_PATH;
            fields[i].u.path.seg_count = 1;
            fields[i].u.path.segs[0] = (pred_seg_t){
                .kind = PRED_SEG_FIELD,
                .optional = false,
                .key = kcopy,
                .key_len = klen,
                .key_simple = is_simple_json_str(kcopy, klen),
                .index = 0,
            };
        } else {
            pred_lit_kind_t lk = PRED_LIT_NULL;
            int64_t li64 = 0;
            double lnum = 0.0;
            const char *lstr = nullptr;
            size_t lstr_len = 0;
            if (extract_literal(ent->val, &plan->arena, &lk, &li64, &lnum, &lstr, &lstr_len)) {
                fields[i].kind = PROJ_VAL_LIT;
                if (!format_lit_to_arena(&plan->arena, lk, li64, lnum, lstr, lstr_len,
                                         &fields[i].u.lit.json, &fields[i].u.lit.json_len)) {
                    return false;
                }
            } else {
                uint32_t plen = 0;
                if (compile_pred_path(ent->val, &plan->arena, fields[i].u.path.segs, &plen)) {
                    fields[i].kind = PROJ_VAL_PATH;
                    fields[i].u.path.seg_count = plen;
                } else if (compile_cmp_expr(&plan->arena, ent->val, &fields[i].u.pred)) {
                    fields[i].kind = PROJ_VAL_PRED;
                } else {
                    return false;
                }
            }
        }
    }

    // Honor -S (--sort-keys) by pre-sorting projected keys at compile time!
    if (plan->fmt.sort_keys && n > 1) {
        for (uint32_t i = 1; i < n; ++i) {
            fast_proj_field_t cur = fields[i];
            uint32_t j = i;
            while (j > 0) {
                size_t ml = fields[j - 1].out_key_len < cur.out_key_len
                                ? fields[j - 1].out_key_len
                                : cur.out_key_len;
                int c = ml > 0 ? memcmp(fields[j - 1].out_key, cur.out_key, ml) : 0;
                if (c == 0) {
                    c = (fields[j - 1].out_key_len > cur.out_key_len)
                            ? 1
                            : (fields[j - 1].out_key_len < cur.out_key_len ? -1 : 0);
                }
                if (c <= 0) {
                    break;
                }
                fields[j] = fields[j - 1];
                j--;
            }
            fields[j] = cur;
        }
    }

    // Pre-format '{"key":' / ',"key":' prefixes & build top-level watch list
    fast_watch_t watch = {};
    bool needs_obj_root = false;
    cjq_buf_t pb;
    cjq_buf_init(&pb);
    for (uint32_t i = 0; i < n; ++i) {
        pb.len = 0;
        if (!cjq_buf_append_ch(&pb, i == 0 ? '{' : ',') ||
            !cjq_buf_append_json_str(&pb, fields[i].out_key, fields[i].out_key_len) ||
            !cjq_buf_append_ch(&pb, ':')) {
            cjq_buf_destroy(&pb);
            return false;
        }
        char *pcopy = cjq_arena_strndup(&plan->arena, pb.data, pb.len);
        if (pcopy == nullptr) {
            cjq_buf_destroy(&pb);
            return false;
        }
        fields[i].prefix = pcopy;
        fields[i].prefix_len = pb.len;

        if (fields[i].kind == PROJ_VAL_PATH && fields[i].u.path.seg_count >= 1 &&
            fields[i].u.path.segs[0].kind == PRED_SEG_FIELD) {
            int8_t slot = watch_add_key(&watch, fields[i].u.path.segs[0].key,
                                        fields[i].u.path.segs[0].key_len,
                                        fields[i].u.path.segs[0].key_simple);
            if (slot < 0) {
                cjq_buf_destroy(&pb);
                return false;
            }
            fields[i].watch_slot = slot;
            if (!fields[i].u.path.segs[0].optional) {
                needs_obj_root = true;
            }
        } else if (fields[i].kind == PROJ_VAL_PRED && fields[i].u.pred.path_len >= 1 &&
                   fields[i].u.pred.path[0].kind == PRED_SEG_FIELD) {
            int8_t slot = watch_add_key(&watch, fields[i].u.pred.path[0].key,
                                        fields[i].u.pred.path[0].key_len,
                                        fields[i].u.pred.path[0].key_simple);
            if (slot < 0) {
                cjq_buf_destroy(&pb);
                return false;
            }
            fields[i].watch_slot = slot;
            if (!fields[i].u.pred.path[0].optional) {
                needs_obj_root = true;
            }
        }
    }
    cjq_buf_destroy(&pb);

    fast_step_t step = {};
    step.kind = FAST_STEP_OBJ_PROJ;
    step.u.proj.fields = fields;
    step.u.proj.field_count = n;
    step.u.proj.watch = watch;
    step.u.proj.needs_obj_root = needs_obj_root;
    plan->steps[plan->step_count++] = step;
    return true;
}

static bool is_add_call(const cjq_ast_t *node) {
    return node != nullptr && node->kind == CJQ_AST_CALL && !node->optional &&
           node->u.call.arg_count == 0 && node->u.call.name_len == 3 &&
           memcmp(node->u.call.name, "add", 3) == 0;
}

static bool is_map_call(const cjq_ast_t *node) {
    return node != nullptr && node->kind == CJQ_AST_CALL && !node->optional &&
           node->u.call.arg_count == 1 && node->u.call.name_len == 3 &&
           memcmp(node->u.call.name, "map", 3) == 0;
}

static bool compile_ast_steps(cjq_fast_plan_t *plan, const cjq_ast_t *node);

static bool append_map_add_step(cjq_fast_plan_t *plan, const cjq_ast_t *elem_expr,
                                bool expect_leading_iter) {
    if (plan->step_count >= CJQ_FAST_MAX_STEPS) {
        return false;
    }
    cjq_fast_plan_t sub = {};
    sub.arena = plan->arena;
    sub.fmt = plan->fmt;
    if (elem_expr != nullptr && !compile_ast_steps(&sub, elem_expr)) {
        plan->arena = sub.arena;
        return false;
    }
    plan->arena = sub.arena;

    uint32_t start = 0;
    if (expect_leading_iter) {
        if (sub.step_count == 0 || sub.steps[0].kind != FAST_STEP_ITER || sub.steps[0].optional) {
            return false;
        }
        start = 1;
    }

    uint32_t sub_count = sub.step_count - start;
    // Allow only per-element SELECT / FIELD / INDEX steps (no nested ITER/LENGTH/MAP_ADD/OBJ_PROJ)
    for (uint32_t i = start; i < sub.step_count; ++i) {
        fast_step_kind_t k = sub.steps[i].kind;
        if (k != FAST_STEP_SELECT && k != FAST_STEP_FIELD && k != FAST_STEP_INDEX) {
            return false;
        }
    }

    fast_step_t *copied = nullptr;
    if (sub_count > 0) {
        copied = (fast_step_t *)cjq_arena_alloc_aligned(
            &plan->arena, (size_t)sub_count * sizeof(fast_step_t), alignof(fast_step_t));
        if (copied == nullptr) {
            return false;
        }
        memcpy(copied, &sub.steps[start], (size_t)sub_count * sizeof(fast_step_t));
    }

    bool fuse = (sub_count >= 2 && copied[0].kind == FAST_STEP_SELECT &&
                 copied[0].u.sel.path_len >= 1 &&
                 copied[0].u.sel.path[0].kind == PRED_SEG_FIELD &&
                 copied[0].u.sel.path[0].key_simple &&
                 copied[1].kind == FAST_STEP_FIELD && copied[1].u.field.key_simple);

    fast_step_t step = {};
    step.kind = FAST_STEP_MAP_ADD;
    step.u.map_add.sub_steps = copied;
    step.u.map_add.sub_count = sub_count;
    step.u.map_add.fuse_select_field = fuse;
    plan->steps[plan->step_count++] = step;
    return true;
}

static bool compile_ast_steps(cjq_fast_plan_t *plan, const cjq_ast_t *node) {
    if (node == nullptr) {
        return true;
    }
    // Nothing may follow a terminal LENGTH, MAP_ADD, or OBJ_PROJ step in this zero-DOM plan
    if (plan->step_count > 0) {
        fast_step_kind_t pk = plan->steps[plan->step_count - 1].kind;
        if (pk == FAST_STEP_LENGTH || pk == FAST_STEP_MAP_ADD || pk == FAST_STEP_OBJ_PROJ) {
            return false;
        }
    }
    switch (node->kind) {
    case CJQ_AST_IDENTITY:
        return !node->optional;
    case CJQ_AST_PIPE:
        if (node->optional) {
            return false;
        }
        if (is_add_call(node->u.pair.rhs)) {
            const cjq_ast_t *lhs = node->u.pair.lhs;
            if (is_map_call(lhs)) {
                return append_map_add_step(plan, lhs->u.call.args[0], false);
            }
            if (lhs != nullptr && lhs->kind == CJQ_AST_ARR && !lhs->optional &&
                lhs->u.arr.inner != nullptr) {
                return append_map_add_step(plan, lhs->u.arr.inner, true);
            }
        }
        return compile_ast_steps(plan, node->u.pair.lhs) &&
               compile_ast_steps(plan, node->u.pair.rhs);
    case CJQ_AST_FIELD: {
        if (!compile_ast_steps(plan, node->u.field.base)) {
            return false;
        }
        if (plan->step_count >= CJQ_FAST_MAX_STEPS) {
            return false;
        }
        char *kcopy = cjq_arena_strndup(&plan->arena, node->u.field.name, node->u.field.len);
        if (kcopy == nullptr) {
            return false;
        }
        fast_step_t step = {};
        step.kind = FAST_STEP_FIELD;
        step.optional = node->optional;
        step.u.field.key = kcopy;
        step.u.field.key_len = node->u.field.len;
        step.u.field.key_simple = is_simple_json_str(kcopy, node->u.field.len);
        plan->steps[plan->step_count++] = step;
        return true;
    }
    case CJQ_AST_INDEX: {
        if (!compile_ast_steps(plan, node->u.index.base)) {
            return false;
        }
        if (plan->step_count >= CJQ_FAST_MAX_STEPS || node->u.index.idx == nullptr ||
            node->u.index.idx->optional) {
            return false;
        }
        const cjq_ast_t *idx_node = node->u.index.idx;
        if (idx_node->kind == CJQ_AST_UNOP && idx_node->u.unop.arg != nullptr &&
            idx_node->u.unop.arg->kind == CJQ_AST_LIT && !idx_node->u.unop.arg->optional &&
            idx_node->u.unop.arg->u.lit.kind == CJQ_INT) {
            int64_t pos_v = idx_node->u.unop.arg->u.lit.u.i64;
            if (pos_v >= 1 && pos_v <= 16) {
                fast_step_t step = {};
                step.kind = FAST_STEP_INDEX;
                step.optional = node->optional;
                step.u.idx.index = -pos_v;
                plan->steps[plan->step_count++] = step;
                return true;
            }
            return false;
        }
        if (idx_node->kind != CJQ_AST_LIT) {
            return false;
        }
        cjq_val_t iv = idx_node->u.lit;
        if (iv.kind == CJQ_INT && iv.u.i64 >= -16 && iv.u.i64 <= (int64_t)UINT32_MAX) {
            fast_step_t step = {};
            step.kind = FAST_STEP_INDEX;
            step.optional = node->optional;
            step.u.idx.index = iv.u.i64;
            plan->steps[plan->step_count++] = step;
            return true;
        }
        if (iv.kind == CJQ_STR && iv.u.str != nullptr) {
            char *kcopy = cjq_arena_strndup(&plan->arena, iv.u.str->ptr, iv.u.str->len);
            if (kcopy == nullptr) {
                return false;
            }
            fast_step_t step = {};
            step.kind = FAST_STEP_FIELD;
            step.optional = node->optional;
            step.u.field.key = kcopy;
            step.u.field.key_len = iv.u.str->len;
            step.u.field.key_simple = is_simple_json_str(kcopy, iv.u.str->len);
            plan->steps[plan->step_count++] = step;
            return true;
        }
        return false;
    }
    case CJQ_AST_ITER: {
        if (!compile_ast_steps(plan, node->u.iter.base)) {
            return false;
        }
        if (plan->step_count >= CJQ_FAST_MAX_STEPS) {
            return false;
        }
        fast_step_t step = {};
        step.kind = FAST_STEP_ITER;
        step.optional = node->optional;
        plan->steps[plan->step_count++] = step;
        return true;
    }
    case CJQ_AST_OBJ:
        return compile_obj_proj_step(plan, node);
    case CJQ_AST_CALL: {
        if (node->optional) {
            return false;
        }
        if (node->u.call.arg_count == 0 && node->u.call.name_len == 6 &&
            memcmp(node->u.call.name, "length", 6) == 0) {
            if (plan->step_count >= CJQ_FAST_MAX_STEPS) {
                return false;
            }
            fast_step_t step = {};
            step.kind = FAST_STEP_LENGTH;
            plan->steps[plan->step_count++] = step;
            return true;
        }
        if (node->u.call.arg_count == 1 && node->u.call.name_len == 6 &&
            memcmp(node->u.call.name, "select", 6) == 0) {
            return compile_select_cond(plan, node->u.call.args[0]);
        }
        if (is_add_call(node)) {
            return append_map_add_step(plan, nullptr, false);
        }
        return false;
    }
    default:
        return false;
    }
}

static void build_fused_plan(const cjq_fast_plan_t *plan, uint32_t start_step, fast_fused_t *out) {
    *out = (fast_fused_t){.kind = FUSE_NONE, .start_step = start_step, .out_watch_slot = -1};
    if (start_step >= plan->step_count) {
        return;
    }

    // 1. Collect leading SELECT steps whose path[0] is PRED_SEG_FIELD
    uint32_t idx = start_step;
    uint32_t pcnt = 0;
    fast_watch_t watch = {};
    const fast_select_t *preds[CJQ_FAST_MAX_FUSED_PREDS] = {};
    int8_t pslots[CJQ_FAST_MAX_FUSED_PREDS] = {};
    uint32_t pmask = 0;

    while (idx < plan->step_count && plan->steps[idx].kind == FAST_STEP_SELECT &&
           pcnt < CJQ_FAST_MAX_FUSED_PREDS) {
        const fast_select_t *sel = &plan->steps[idx].u.sel;
        if (sel->path_len < 1 || sel->path[0].kind != PRED_SEG_FIELD) {
            return;
        }
        int8_t slot =
            watch_add_key(&watch, sel->path[0].key, sel->path[0].key_len, sel->path[0].key_simple);
        if (slot < 0) {
            return;
        }
        preds[pcnt] = sel;
        pslots[pcnt] = slot;
        pmask |= (1u << (unsigned)slot);
        pcnt++;
        idx++;
    }

    if (idx >= plan->step_count) {
        return;
    }

    // 2. Check what follows: OBJ_PROJ or FIELD(s)
    if (plan->steps[idx].kind == FAST_STEP_OBJ_PROJ && idx + 1 == plan->step_count) {
        const fast_obj_proj_t *proj = &plan->steps[idx].u.proj;
        int8_t fslots[CJQ_FAST_MAX_PROJ_FIELDS];
        for (uint32_t i = 0; i < proj->field_count; ++i) {
            fslots[i] = -1;
            const fast_proj_field_t *f = &proj->fields[i];
            if (f->kind == PROJ_VAL_PATH && f->u.path.seg_count >= 1 &&
                f->u.path.segs[0].kind == PRED_SEG_FIELD) {
                int8_t slot = watch_add_key(&watch, f->u.path.segs[0].key,
                                            f->u.path.segs[0].key_len,
                                            f->u.path.segs[0].key_simple);
                if (slot < 0) {
                    return;
                }
                fslots[i] = slot;
            } else if (f->kind == PROJ_VAL_PRED && f->u.pred.path_len >= 1 &&
                       f->u.pred.path[0].kind == PRED_SEG_FIELD) {
                int8_t slot = watch_add_key(&watch, f->u.pred.path[0].key,
                                            f->u.pred.path[0].key_len,
                                            f->u.pred.path[0].key_simple);
                if (slot < 0) {
                    return;
                }
                fslots[i] = slot;
            }
        }
        if (watch.count == 0) {
            return;
        }
        out->kind = FUSE_SELECT_PROJ;
        out->pred_count = pcnt;
        for (uint32_t i = 0; i < pcnt; ++i) {
            out->preds[i] = preds[i];
            out->pred_watch_slot[i] = pslots[i];
        }
        out->pred_watch_mask = pmask;
        out->watch = watch;
        out->proj = proj;
        for (uint32_t i = 0; i < proj->field_count; ++i) {
            out->proj_watch_slot[i] = fslots[i];
        }
        return;
    }

    if (plan->steps[idx].kind == FAST_STEP_FIELD) {
        if (pcnt == 0) {
            if (idx + 1 == plan->step_count) {
                out->kind = FUSE_FIELD1;
                out->tail_step_start = idx + 1;
                return;
            }
            if (idx + 2 == plan->step_count && plan->steps[idx + 1].kind == FAST_STEP_FIELD) {
                out->kind = FUSE_FIELD2;
                out->tail_step_start = idx + 2;
                return;
            }
            return;
        }
        int8_t oslot = watch_add_key(&watch, plan->steps[idx].u.field.key,
                                     plan->steps[idx].u.field.key_len,
                                     plan->steps[idx].u.field.key_simple);
        if (oslot < 0) {
            return;
        }
        out->kind = FUSE_SELECT_FIELD;
        out->pred_count = pcnt;
        for (uint32_t i = 0; i < pcnt; ++i) {
            out->preds[i] = preds[i];
            out->pred_watch_slot[i] = pslots[i];
        }
        out->pred_watch_mask = pmask;
        out->watch = watch;
        out->out_watch_slot = oslot;
        out->tail_step_start = idx + 1;
    }
}

static bool flatten_comma_ast(const cjq_ast_t *node, const cjq_ast_t **out, uint32_t *count) {
    if (node == nullptr || node->optional) {
        return false;
    }
    if (node->kind == CJQ_AST_COMMA) {
        return flatten_comma_ast(node->u.pair.lhs, out, count) &&
               flatten_comma_ast(node->u.pair.rhs, out, count);
    }
    if (*count >= CJQ_FAST_MAX_COMMA_BRANCHES) {
        return false;
    }
    out[(*count)++] = node;
    return true;
}

static cjq_fast_plan_t *compile_comma_plan(const cjq_ast_t *ast, const cjq_fmt_opts_t *fmt_opts) {
    const cjq_ast_t *branches[CJQ_FAST_MAX_COMMA_BRANCHES];
    uint32_t bcount = 0;
    if (!flatten_comma_ast(ast, branches, &bcount) || bcount < 2) {
        return nullptr;
    }

    cjq_fast_plan_t *plan = (cjq_fast_plan_t *)calloc(1, sizeof(cjq_fast_plan_t));
    if (plan == nullptr) {
        return nullptr;
    }
    cjq_arena_init(&plan->arena, 4096);
    plan->fmt = *fmt_opts;
    plan->comma.branch_count = bcount;

    for (uint32_t i = 0; i < bcount; ++i) {
        cjq_fast_plan_t *sub = (cjq_fast_plan_t *)calloc(1, sizeof(cjq_fast_plan_t));
        if (sub == nullptr) {
            cjq_fast_plan_destroy(plan);
            return nullptr;
        }
        cjq_arena_init(&sub->arena, 1024);
        sub->fmt = *fmt_opts;
        if (!compile_ast_steps(sub, branches[i]) || sub->step_count == 0) {
            cjq_fast_plan_destroy(sub);
            cjq_fast_plan_destroy(plan);
            return nullptr;
        }
        plan->comma.branches[i].sub_plan = sub;
        plan->comma.branches[i].watch_slot = -1;
    }

    // 1. Check COMMA_SHARED_ARR: all branches share P (0..4) identical non-optional FIELD steps,
    //    immediately followed by a FAST_STEP_INDEX (with -16 <= idx <= UINT32_MAX)!
    const cjq_fast_plan_t *b0 = plan->comma.branches[0].sub_plan;
    uint32_t pcnt = 0;
    while (pcnt < b0->step_count && pcnt < 4 && b0->steps[pcnt].kind == FAST_STEP_FIELD &&
           !b0->steps[pcnt].optional) {
        pcnt++;
    }
    if (pcnt < b0->step_count && b0->steps[pcnt].kind == FAST_STEP_INDEX &&
        b0->steps[pcnt].u.idx.index >= -16) {
        bool shared_arr = true;
        bool arr_opt = b0->steps[pcnt].optional;
        for (uint32_t bi = 1; bi < bcount && shared_arr; ++bi) {
            const cjq_fast_plan_t *sb = plan->comma.branches[bi].sub_plan;
            if (sb->step_count <= pcnt || sb->steps[pcnt].kind != FAST_STEP_INDEX ||
                sb->steps[pcnt].u.idx.index < -16 || sb->steps[pcnt].optional != arr_opt) {
                shared_arr = false;
                break;
            }
            for (uint32_t pi = 0; pi < pcnt; ++pi) {
                if (sb->steps[pi].kind != FAST_STEP_FIELD || sb->steps[pi].optional ||
                    sb->steps[pi].u.field.key_len != b0->steps[pi].u.field.key_len ||
                    memcmp(sb->steps[pi].u.field.key, b0->steps[pi].u.field.key,
                           b0->steps[pi].u.field.key_len) != 0) {
                    shared_arr = false;
                    break;
                }
            }
        }
        if (shared_arr) {
            plan->comma.kind = COMMA_SHARED_ARR;
            plan->comma.prefix_count = pcnt;
            plan->comma.arr_optional = arr_opt;
            for (uint32_t pi = 0; pi < pcnt; ++pi) {
                plan->comma.prefix_fields[pi] = b0->steps[pi];
            }
            for (uint32_t bi = 0; bi < bcount; ++bi) {
                const cjq_fast_plan_t *sb = plan->comma.branches[bi].sub_plan;
                plan->comma.branches[bi].arr_idx = sb->steps[pcnt].u.idx.index;
                plan->comma.branches[bi].tail_step_start = pcnt + 1u;
            }
            return plan;
        }
    }

    // 2. Check COMMA_MULTI_FIELD: all branches start with a non-optional FAST_STEP_FIELD!
    fast_watch_t watch = {};
    bool all_fields = true;
    for (uint32_t bi = 0; bi < bcount; ++bi) {
        const cjq_fast_plan_t *sb = plan->comma.branches[bi].sub_plan;
        if (sb->steps[0].kind != FAST_STEP_FIELD || sb->steps[0].optional) {
            all_fields = false;
            break;
        }
        int8_t slot = watch_add_key(&watch, sb->steps[0].u.field.key, sb->steps[0].u.field.key_len,
                                    sb->steps[0].u.field.key_simple);
        if (slot < 0) {
            all_fields = false;
            break;
        }
        plan->comma.branches[bi].watch_slot = slot;
        plan->comma.branches[bi].tail_step_start = 1u;
    }
    if (all_fields && watch.count > 0) {
        plan->comma.kind = COMMA_MULTI_FIELD;
        plan->comma.watch = watch;
        return plan;
    }

    cjq_fast_plan_destroy(plan);
    return nullptr;
}

static bool is_length_call_ast(const cjq_ast_t *node) {
    return node != nullptr && node->kind == CJQ_AST_CALL && !node->optional &&
           node->u.call.arg_count == 0 && node->u.call.name_len == 6 &&
           memcmp(node->u.call.name, "length", 6) == 0;
}

static bool is_to_entries_call_ast(const cjq_ast_t *node) {
    return node != nullptr && node->kind == CJQ_AST_CALL && !node->optional &&
           node->u.call.arg_count == 0 && node->u.call.name_len == 10 &&
           memcmp(node->u.call.name, "to_entries", 10) == 0;
}

static bool flatten_pipe_ast_fast(const cjq_ast_t *node, const cjq_ast_t **out, uint32_t *count,
                                  uint32_t max_nodes) {
    if (node == nullptr) {
        return false;
    }
    if (node->kind == CJQ_AST_PIPE && !node->optional) {
        return flatten_pipe_ast_fast(node->u.pair.lhs, out, count, max_nodes) &&
               flatten_pipe_ast_fast(node->u.pair.rhs, out, count, max_nodes);
    }
    if (*count >= max_nodes) {
        return false;
    }
    out[(*count)++] = node;
    return true;
}

// Compile `[ <prefix>[] | select(...) [| .field] ] (| length)?` or
// `[ <prefix> | to_entries[] | select(.value.<pred>) [| .key|.value|.value.<f>] ] | length`
// into a zero-DOM single-pass plan.
static cjq_fast_plan_t *compile_arr_filter_plan(const cjq_ast_t *inner, bool is_count,
                                                const cjq_fmt_opts_t *fmt_opts) {
    if (inner == nullptr) {
        return nullptr;
    }
    if (!is_count && (fmt_opts->use_color || fmt_opts->sort_keys)) {
        return nullptr;
    }

    const cjq_ast_t *nodes[12];
    uint32_t ncnt = 0;
    if (!flatten_pipe_ast_fast(inner, nodes, &ncnt, 12) || ncnt < 2) {
        return nullptr;
    }

    // Locate the single CJQ_AST_ITER node
    int32_t iter_idx = -1;
    for (uint32_t i = 0; i < ncnt; ++i) {
        if (nodes[i]->kind == CJQ_AST_ITER) {
            if (iter_idx >= 0) {
                return nullptr; // nested iterators -> fall back to DOM
            }
            iter_idx = (int32_t)i;
        }
    }
    if (iter_idx < 0 || nodes[iter_idx]->optional) {
        return nullptr;
    }
    uint32_t tail = ncnt - (uint32_t)iter_idx - 1u;
    if (tail < 1u || tail > 2u) {
        return nullptr;
    }

    bool is_to_entries = is_to_entries_call_ast(nodes[iter_idx]->u.iter.base);
    if (is_to_entries && !is_count) {
        return nullptr; // collect mode on to_entries[] uses jq_eval fast loop (dup-key order)
    }

    // Stage right after iter MUST be `select(cond)` compiling to a single fast_select_t
    const cjq_ast_t *sel_node = nodes[(uint32_t)iter_idx + 1u];
    if (sel_node->kind != CJQ_AST_CALL || sel_node->optional || sel_node->u.call.arg_count != 1 ||
        sel_node->u.call.name_len != 6 || memcmp(sel_node->u.call.name, "select", 6) != 0) {
        return nullptr;
    }

    cjq_fast_plan_t *plan = (cjq_fast_plan_t *)calloc(1, sizeof(cjq_fast_plan_t));
    if (plan == nullptr) {
        return nullptr;
    }
    cjq_arena_init(&plan->arena, 4096);
    plan->fmt = *fmt_opts;

    // Compile prefix (nodes[0..iter_idx-1] plus iter->base if not to_entries)
    cjq_fast_plan_t psub = {};
    psub.arena = plan->arena;
    psub.fmt = *fmt_opts;
    for (uint32_t i = 0; i < (uint32_t)iter_idx; ++i) {
        if (!compile_ast_steps(&psub, nodes[i])) {
            plan->arena = psub.arena;
            cjq_fast_plan_destroy(plan);
            return nullptr;
        }
    }
    if (!is_to_entries && nodes[iter_idx]->u.iter.base != nullptr) {
        if (!compile_ast_steps(&psub, nodes[iter_idx]->u.iter.base)) {
            plan->arena = psub.arena;
            cjq_fast_plan_destroy(plan);
            return nullptr;
        }
    }
    plan->arena = psub.arena;
    if (psub.step_count > 2u) {
        cjq_fast_plan_destroy(plan);
        return nullptr;
    }
    for (uint32_t i = 0; i < psub.step_count; ++i) {
        if (psub.steps[i].kind != FAST_STEP_FIELD || psub.steps[i].optional) {
            cjq_fast_plan_destroy(plan);
            return nullptr;
        }
        plan->arr_filter.prefix_fields[i] = psub.steps[i];
    }
    plan->arr_filter.prefix_count = psub.step_count;

    // Compile select predicate (must be a single FAST_STEP_SELECT with leading PRED_SEG_FIELD)
    cjq_fast_plan_t ssub = {};
    ssub.arena = plan->arena;
    ssub.fmt = *fmt_opts;
    if (!compile_select_cond(&ssub, sel_node->u.call.args[0]) || ssub.step_count != 1u ||
        ssub.steps[0].kind != FAST_STEP_SELECT) {
        plan->arena = ssub.arena;
        cjq_fast_plan_destroy(plan);
        return nullptr;
    }
    plan->arena = ssub.arena;
    fast_select_t sel = ssub.steps[0].u.sel;

    if (is_to_entries) {
        // Require `.value.<field>...` so we can strip `.value` and evaluate directly on obj values!
        if (sel.path_len < 2u || sel.path[0].kind != PRED_SEG_FIELD || sel.path[0].optional ||
            sel.path[0].key_len != 5u || memcmp(sel.path[0].key, "value", 5) != 0 ||
            sel.path[1].kind != PRED_SEG_FIELD || sel.path[1].optional) {
            cjq_fast_plan_destroy(plan);
            return nullptr;
        }
        for (uint32_t i = 1; i < sel.path_len; ++i) {
            sel.path[i - 1u] = sel.path[i];
        }
        sel.path_len -= 1u;

        // Optional trailing stage: `.key` or `.value` (always valid on any entry object -> count++)
        if (tail == 2u) {
            const cjq_ast_t *pn = nodes[(uint32_t)iter_idx + 2u];
            if (pn->kind != CJQ_AST_FIELD || pn->optional ||
                (pn->u.field.base != nullptr && pn->u.field.base->kind != CJQ_AST_IDENTITY)) {
                cjq_fast_plan_destroy(plan);
                return nullptr;
            }
            bool ok_field = (pn->u.field.len == 3 && memcmp(pn->u.field.name, "key", 3) == 0) ||
                            (pn->u.field.len == 5 && memcmp(pn->u.field.name, "value", 5) == 0);
            if (!ok_field) {
                cjq_fast_plan_destroy(plan);
                return nullptr;
            }
        }
        plan->arr_filter.kind = AF_OBJ_TE_COUNT;
        plan->arr_filter.sel = sel;
        return plan;
    }

    // Standard array filter (`!is_to_entries`)
    if (sel.path_len < 1u || sel.path[0].kind != PRED_SEG_FIELD || sel.path[0].optional) {
        cjq_fast_plan_destroy(plan);
        return nullptr;
    }
    plan->arr_filter.sel = sel;

    if (tail == 2u) {
        const cjq_ast_t *pn = nodes[(uint32_t)iter_idx + 2u];
        if (pn->kind != CJQ_AST_FIELD || pn->optional ||
            (pn->u.field.base != nullptr && pn->u.field.base->kind != CJQ_AST_IDENTITY)) {
            cjq_fast_plan_destroy(plan);
            return nullptr;
        }
        char *pk = cjq_arena_strndup(&plan->arena, pn->u.field.name, pn->u.field.len);
        if (pk == nullptr) {
            cjq_fast_plan_destroy(plan);
            return nullptr;
        }
        plan->arr_filter.has_proj_field = true;
        plan->arr_filter.proj_key = pk;
        plan->arr_filter.proj_key_len = pn->u.field.len;
        plan->arr_filter.proj_key_simple = is_simple_json_str(pk, pn->u.field.len);
        plan->arr_filter.proj_same_as_sel =
            (pn->u.field.len == sel.path[0].key_len &&
             (pn->u.field.len == 0 || memcmp(pk, sel.path[0].key, pn->u.field.len) == 0));
    }
    plan->arr_filter.kind = is_count ? AF_ARR_COUNT : AF_ARR_COLLECT;
    return plan;
}

cjq_fast_plan_t *cjq_fast_plan_compile(const cjq_ast_t *ast, const cjq_fmt_opts_t *fmt_opts,
                                       bool has_globals) {
    if (ast == nullptr || fmt_opts == nullptr || has_globals) {
        return nullptr;
    }
    if (ast->kind == CJQ_AST_COMMA && !ast->optional) {
        return compile_comma_plan(ast, fmt_opts);
    }
    if (ast->kind == CJQ_AST_PIPE && !ast->optional && is_length_call_ast(ast->u.pair.rhs) &&
        ast->u.pair.lhs != nullptr && ast->u.pair.lhs->kind == CJQ_AST_ARR &&
        !ast->u.pair.lhs->optional) {
        cjq_fast_plan_t *afp = compile_arr_filter_plan(ast->u.pair.lhs->u.arr.inner, true, fmt_opts);
        if (afp != nullptr) {
            return afp;
        }
    }
    if (ast->kind == CJQ_AST_ARR && !ast->optional && ast->u.arr.inner != nullptr) {
        cjq_fast_plan_t *afp = compile_arr_filter_plan(ast->u.arr.inner, false, fmt_opts);
        if (afp != nullptr) {
            return afp;
        }
    }
    cjq_fast_plan_t *plan = (cjq_fast_plan_t *)calloc(1, sizeof(cjq_fast_plan_t));
    if (plan == nullptr) {
        return nullptr;
    }
    cjq_arena_init(&plan->arena, 4096);
    plan->fmt = *fmt_opts;

    if (!compile_ast_steps(plan, ast)) {
        cjq_fast_plan_destroy(plan);
        return nullptr;
    }
    // Pure identity `.` only uses fast path under compact mode without sort/color
    // (non-compact identity on >= 2 MiB NDJSON still uses cjq_parallel_ndjson_eval!).
    if (plan->step_count == 0 &&
        (!fmt_opts->compact || fmt_opts->sort_keys || fmt_opts->use_color)) {
        cjq_fast_plan_destroy(plan);
        return nullptr;
    }
    build_fused_plan(plan, 0, &plan->root_fuse);
    if (plan->step_count >= 2 && plan->steps[0].kind == FAST_STEP_ITER) {
        build_fused_plan(plan, 1, &plan->iter_fuse);
    }
    return plan;
}

void cjq_fast_plan_destroy(cjq_fast_plan_t *plan) {
    if (plan == nullptr) {
        return;
    }
    for (uint32_t i = 0; i < plan->comma.branch_count; ++i) {
        if (plan->comma.branches[i].sub_plan != nullptr) {
            cjq_fast_plan_destroy(plan->comma.branches[i].sub_plan);
        }
    }
    cjq_arena_destroy(&plan->arena);
    free(plan);
}

// ============================================================================
// Low-level POSIX I/O + Zero-DOM JSON Helpers
// ============================================================================

typedef struct {
    cjq_buf_t out;
    cjq_arena_t leaf_arena;
    int out_fd; // >= 0 for streaming flush, -1 for in-memory parallel chunk
    const char *line_term;
    size_t line_term_len;
    bool unbuffered;
    bool raw_output0;
    bool emitted_any;
    bool last_truthy;
    bool flushed_any;
    bool had_error;
    bool pipe_broken;
    char err_msg[256];
} fast_exec_state_t;

static bool write_all_fd(int fd, const char *data, size_t len, bool *pipe_broken) {
    size_t off = 0;
    while (off < len) {
        ssize_t n = write(fd, data + off, len - off);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            if (errno == EPIPE) {
                if (pipe_broken != nullptr) {
                    *pipe_broken = true;
                }
                return true;
            }
            return false;
        }
        off += (size_t)n;
    }
    return true;
}

static bool flush_state_out(fast_exec_state_t *st) {
    if (st->out_fd < 0 || st->out.len == 0) {
        return true;
    }
    st->flushed_any = true;
    if (!write_all_fd(st->out_fd, st->out.data, st->out.len, &st->pipe_broken)) {
        snprintf(st->err_msg, sizeof(st->err_msg), "write error: %s", strerror(errno));
        st->had_error = true;
        return false;
    }
    st->out.len = 0;
    return !st->pipe_broken;
}

static bool finish_emitted_value(fast_exec_state_t *st, bool truthy) {
    size_t tlen = st->line_term_len;
    if (tlen > 0) {
        if (CJQ_UNLIKELY(st->out.len + tlen > st->out.cap)) {
            if (!cjq_buf_reserve(&st->out, tlen)) {
                snprintf(st->err_msg, sizeof(st->err_msg), "out of memory");
                st->had_error = true;
                return false;
            }
        }
        if (CJQ_LIKELY(tlen == 1)) {
            st->out.data[st->out.len++] = st->line_term[0];
        } else {
            memcpy(st->out.data + st->out.len, st->line_term, tlen);
            st->out.len += tlen;
        }
    }
    st->emitted_any = true;
    st->last_truthy = truthy;
    if (CJQ_UNLIKELY(st->out_fd >= 0 &&
                     (st->unbuffered || st->out.len >= CJQ_OUT_FLUSH_THRESHOLD))) {
        return flush_state_out(st);
    }
    return true;
}

CJQ_INLINE bool fast_out_append(fast_exec_state_t *st, const char *src, size_t n) {
    if (CJQ_UNLIKELY(st->out.len + n > st->out.cap)) {
        if (!cjq_buf_reserve(&st->out, n)) {
            snprintf(st->err_msg, sizeof(st->err_msg), "out of memory");
            st->had_error = true;
            return false;
        }
    }
    if (n > 0) {
        memcpy(st->out.data + st->out.len, src, n);
        st->out.len += n;
    }
    return true;
}

CJQ_INLINE bool fast_out_ch(fast_exec_state_t *st, char ch) {
    if (CJQ_UNLIKELY(st->out.len >= st->out.cap)) {
        if (!cjq_buf_reserve(&st->out, 1)) {
            snprintf(st->err_msg, sizeof(st->err_msg), "out of memory");
            st->had_error = true;
            return false;
        }
    }
    st->out.data[st->out.len++] = ch;
    return true;
}

CJQ_INLINE bool fast_out_append_line(fast_exec_state_t *st, const char *src, size_t n,
                                     bool truthy) {
    size_t tlen = st->line_term_len;
    size_t need = n + tlen;
    if (CJQ_UNLIKELY(st->out.len + need > st->out.cap)) {
        if (!cjq_buf_reserve(&st->out, need)) {
            snprintf(st->err_msg, sizeof(st->err_msg), "out of memory");
            st->had_error = true;
            return false;
        }
    }
    char *dst = st->out.data + st->out.len;
    if (n > 0) {
        memcpy(dst, src, n);
    }
    if (CJQ_LIKELY(tlen == 1)) {
        dst[n] = st->line_term[0];
    } else if (tlen > 1) {
        memcpy(dst + n, st->line_term, tlen);
    }
    st->out.len += need;
    st->emitted_any = true;
    st->last_truthy = truthy;
    if (CJQ_UNLIKELY(st->out_fd >= 0 &&
                     (st->unbuffered || st->out.len >= CJQ_OUT_FLUSH_THRESHOLD))) {
        return flush_state_out(st);
    }
    return true;
}

CJQ_INLINE bool is_json_delim(unsigned char c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == ',' || c == ']' || c == '}' ||
           c == ':' || c == '{' || c == '[' || c == '"';
}

CJQ_INLINE bool is_json_value_start(unsigned char c) {
    return c == '{' || c == '[' || c == '"' || c == '-' || (c >= '0' && c <= '9') || c == 't' ||
           c == 'f' || c == 'n';
}

CJQ_INLINE bool fast_str_has_del(const char *p, size_t len) {
    if (CJQ_LIKELY(len <= 16)) {
        for (size_t i = 0; i < len; ++i) {
            if (CJQ_UNLIKELY((unsigned char)p[i] == 0x7Fu)) {
                return true;
            }
        }
        return false;
    }
    return cjq_simd_memchr(p, 0x7Fu, len) != nullptr;
}

// Parse simple signed integer slice (no '.', no 'e'/'E', <= 18 digits) in ~3ns.
static bool parse_simple_i64(const char *s, size_t len, int64_t *out, bool *is_neg_zero) {
    if (len == 0) {
        return false;
    }
    size_t i = 0;
    bool neg = false;
    if (s[0] == '-') {
        neg = true;
        i = 1;
        if (len == 1) {
            return false;
        }
    }
    size_t digits = len - i;
    if (digits == 0 || digits > 18) {
        return false;
    }
    if (s[i] == '0') {
        if (digits != 1) {
            return false;
        }
        if (is_neg_zero != nullptr) {
            *is_neg_zero = neg;
        }
        *out = 0;
        return true;
    }
    if (s[i] < '1' || s[i] > '9') {
        return false;
    }
    uint64_t acc = 0;
    for (; i < len; ++i) {
        unsigned char c = (unsigned char)s[i];
        if (c < '0' || c > '9') {
            return false;
        }
        acc = acc * 10ULL + (uint64_t)(c - '0');
    }
    if (is_neg_zero != nullptr) {
        *is_neg_zero = false;
    }
    *out = neg ? -(int64_t)acc : (int64_t)acc;
    return true;
}

// Validate a JSON literal/primitive token starting at p and return pointer past it, or nullptr.
static const char *match_literal_token(const char *p, const char *end, const char *tok,
                                       size_t tlen) {
    if ((size_t)(end - p) < tlen || memcmp(p, tok, tlen) != 0) {
        return nullptr;
    }
    const char *q = p + tlen;
    if (q < end && !is_json_delim((unsigned char)*q)) {
        return nullptr;
    }
    return q;
}

CJQ_INLINE const char *fast_skip_ws_inline(const char *p, const char *end) {
    if (CJQ_LIKELY(p < end && (unsigned char)*p > ' ')) {
        return p;
    }
    return cjq_simd_skip_ws(p, end);
}

// Inline 16-byte SIMD string scanner (handles 99%+ of JSON keys/short values in ~4 cycles!)
CJQ_INLINE const char *fast_scan_str_inline(const char *p, const char *end) {
#if defined(__aarch64__) || defined(_M_ARM64)
    if (CJQ_LIKELY((size_t)(end - p) >= 16)) {
        uint8x16_t v = vld1q_u8((const uint8_t *)p);
        uint8x16_t m = vorrq_u8(vorrq_u8(vceqq_u8(v, vdupq_n_u8('"')), vceqq_u8(v, vdupq_n_u8('\\'))),
                                vcltq_u8(v, vdupq_n_u8(0x20)));
        uint8x8_t narrowed = vshrn_n_u16(vreinterpretq_u16_u8(m), 4);
        uint64_t bits = vget_lane_u64(vreinterpret_u64_u8(narrowed), 0);
        if (CJQ_LIKELY(bits != 0)) {
            return p + ((unsigned)__builtin_ctzll(bits) >> 2);
        }
        return cjq_simd_scan_str(p + 16, end);
    }
#elif defined(__x86_64__) || defined(_M_X64)
    if (CJQ_LIKELY((size_t)(end - p) >= 16)) {
        __m128i v = _mm_loadu_si128((const __m128i *)p);
        const __m128i v_1f = _mm_set1_epi8(0x1F);
        __m128i m = _mm_or_si128(
            _mm_or_si128(_mm_cmpeq_epi8(v, _mm_set1_epi8('"')),
                         _mm_cmpeq_epi8(v, _mm_set1_epi8('\\'))),
            _mm_cmpeq_epi8(_mm_max_epu8(v, v_1f), v_1f));
        uint32_t mask = (uint32_t)_mm_movemask_epi8(m);
        if (CJQ_LIKELY(mask != 0)) {
            return p + __builtin_ctz(mask);
        }
        return cjq_simd_scan_str(p + 16, end);
    }
#endif
    return cjq_simd_scan_str(p, end);
}

#if defined(__aarch64__) || defined(_M_ARM64)
CJQ_INLINE uint64_t fast_neon_movemask64(uint8x16_t m0, uint8x16_t m1, uint8x16_t m2,
                                         uint8x16_t m3) {
    static const uint8_t bit_mask_arr[16] = {
        0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
        0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
    };
    const uint8x16_t bit_mask = vld1q_u8(bit_mask_arr);
    uint8x16_t sum0 = vpaddq_u8(vandq_u8(m0, bit_mask), vandq_u8(m1, bit_mask));
    uint8x16_t sum1 = vpaddq_u8(vandq_u8(m2, bit_mask), vandq_u8(m3, bit_mask));
    sum0 = vpaddq_u8(sum0, sum1);
    sum0 = vpaddq_u8(sum0, sum0);
    return vgetq_lane_u64(vreinterpretq_u64_u8(sum0), 0);
}
#endif

[[maybe_unused]] CJQ_INLINE uint64_t fast_prefix_xor64(uint64_t bitmask) {
#if (defined(__aarch64__) || defined(_M_ARM64)) && defined(__ARM_FEATURE_CRYPTO)
    return (uint64_t)vmull_p64((poly64_t)bitmask, (poly64_t)(~0ULL));
#elif (defined(__x86_64__) || defined(_M_X64)) && defined(__PCLMUL__)
    return (uint64_t)_mm_cvtsi128_si64(
        _mm_clmulepi64_si128(_mm_set_epi64x(0, (long long)bitmask), _mm_set1_epi8(-1), 0));
#else
    bitmask ^= bitmask << 1;
    bitmask ^= bitmask << 2;
    bitmask ^= bitmask << 4;
    bitmask ^= bitmask << 8;
    bitmask ^= bitmask << 16;
    bitmask ^= bitmask << 32;
    return bitmask;
#endif
}

// Fast inline 64-byte SIMD skip for nested '{...}' / '[...]' containers (e.g. {"id":0,"name":"alice_0"}).
// Handles <=64-byte escape-free containers in ~12 cycles; falls back to cjq_simd_skip_value otherwise!
CJQ_INLINE const char *fast_skip_container_inline(const char *p, const char *end) {
#if defined(__aarch64__) || defined(_M_ARM64)
    if (CJQ_LIKELY((size_t)(end - p) >= 64)) {
        uint8x16_t v0 = vld1q_u8((const uint8_t *)p);
        uint8x16_t v1 = vld1q_u8((const uint8_t *)(p + 16));
        uint8x16_t v2 = vld1q_u8((const uint8_t *)(p + 32));
        uint8x16_t v3 = vld1q_u8((const uint8_t *)(p + 48));
        const uint8x16_t v_bs = vdupq_n_u8('\\');
        uint64_t bs_mask = fast_neon_movemask64(vceqq_u8(v0, v_bs), vceqq_u8(v1, v_bs),
                                                vceqq_u8(v2, v_bs), vceqq_u8(v3, v_bs));
        if (CJQ_LIKELY(bs_mask == 0)) {
            const uint8x16_t v_qt = vdupq_n_u8('"');
            const uint8x16_t v_20 = vdupq_n_u8(0x20);
            const uint8x16_t v_op = vdupq_n_u8(0x7B);
            const uint8x16_t v_cl = vdupq_n_u8(0x7D);
            uint64_t qt_mask = fast_neon_movemask64(vceqq_u8(v0, v_qt), vceqq_u8(v1, v_qt),
                                                    vceqq_u8(v2, v_qt), vceqq_u8(v3, v_qt));
            uint64_t in_str = fast_prefix_xor64(qt_mask);
            uint8x16_t o0 = vorrq_u8(v0, v_20);
            uint8x16_t o1 = vorrq_u8(v1, v_20);
            uint8x16_t o2 = vorrq_u8(v2, v_20);
            uint8x16_t o3 = vorrq_u8(v3, v_20);
            uint64_t open_out = fast_neon_movemask64(vceqq_u8(o0, v_op), vceqq_u8(o1, v_op),
                                                     vceqq_u8(o2, v_op), vceqq_u8(o3, v_op)) &
                                ~in_str;
            uint64_t close_out = fast_neon_movemask64(vceqq_u8(o0, v_cl), vceqq_u8(o1, v_cl),
                                                      vceqq_u8(o2, v_cl), vceqq_u8(o3, v_cl)) &
                                 ~in_str;
            uint64_t ctrl_in = fast_neon_movemask64(vcltq_u8(v0, v_20), vcltq_u8(v1, v_20),
                                                    vcltq_u8(v2, v_20), vcltq_u8(v3, v_20)) &
                               in_str;
            uint64_t br = open_out | close_out;
            uint8_t stack[16];
            size_t depth = 0;
            while (br != 0) {
                unsigned pos = (unsigned)__builtin_ctzll(br);
                uint64_t bit = 1ULL << pos;
                if (CJQ_UNLIKELY((ctrl_in & (bit - 1ULL)) != 0)) {
                    return nullptr;
                }
                if (open_out & bit) {
                    if (CJQ_UNLIKELY(depth >= sizeof(stack))) {
                        break;
                    }
                    stack[depth++] = (uint8_t)((uint8_t)p[pos] + 2u);
                } else {
                    if (CJQ_UNLIKELY(depth == 0 || stack[depth - 1] != (uint8_t)p[pos])) {
                        return nullptr;
                    }
                    depth--;
                    if (depth == 0) {
                        return p + pos + 1;
                    }
                }
                br &= br - 1ULL;
            }
        }
    }
#endif
    return cjq_simd_skip_value(p, end);
}

CJQ_INLINE const char *fast_skip_value_tagged(const char *p, const char *end, uint8_t *out_tag) {
    unsigned char c = (unsigned char)*p;
    if (c == '"') {
        const char *q = fast_scan_str_inline(p + 1, end);
        if (CJQ_LIKELY(q < end && *q == '"')) {
            if (out_tag != nullptr) {
                *out_tag = VTAG_SIMPLE_STR;
            }
            return q + 1;
        }
        if (out_tag != nullptr) {
            *out_tag = VTAG_OTHER;
        }
        return cjq_simd_skip_value(p, end);
    }
    if ((c >= '0' && c <= '9') || c == '-') {
        const char *q = p;
        bool neg = false;
        if (*q == '-') {
            neg = true;
            q++;
            if (CJQ_UNLIKELY(q >= end)) return nullptr;
        }
        bool is_zero_int = false;
        if (*q == '0') {
            is_zero_int = true;
            q++;
            if (CJQ_UNLIKELY(q < end && (unsigned)(*q - '0') <= 9u)) return nullptr;
        } else if ((unsigned)(*q - '1') <= 8u) {
            q++;
            while (q < end && (unsigned)(*q - '0') <= 9u) q++;
        } else {
            return nullptr;
        }
        bool has_dot = false;
        if (q < end && *q == '.') {
            has_dot = true;
            q++;
            if (CJQ_UNLIKELY(q >= end || (unsigned)(*q - '0') > 9u)) return nullptr;
            q++;
            while (q < end && (unsigned)(*q - '0') <= 9u) q++;
        }
        if (CJQ_UNLIKELY(q < end && (*q == 'e' || *q == 'E'))) {
            if (out_tag != nullptr) {
                *out_tag = VTAG_OTHER;
            }
            return cjq_simd_skip_value(p, end);
        }
        if (out_tag != nullptr) {
            size_t nlen = (size_t)(q - p);
            *out_tag = (nlen <= 18 && !(neg && is_zero_int && !has_dot)) ? VTAG_SIMPLE_NUM
                                                                         : VTAG_OTHER;
        }
        return q;
    }
    if (c == 't' && (size_t)(end - p) >= 4 && memcmp(p, "true", 4) == 0 &&
        (p + 4 == end || is_json_delim((unsigned char)p[4]))) {
        if (out_tag != nullptr) {
            *out_tag = VTAG_LIT;
        }
        return p + 4;
    }
    if (c == 'f' && (size_t)(end - p) >= 5 && memcmp(p, "false", 5) == 0 &&
        (p + 5 == end || is_json_delim((unsigned char)p[5]))) {
        if (out_tag != nullptr) {
            *out_tag = VTAG_LIT;
        }
        return p + 5;
    }
    if (c == 'n' && (size_t)(end - p) >= 4 && memcmp(p, "null", 4) == 0 &&
        (p + 4 == end || is_json_delim((unsigned char)p[4]))) {
        if (out_tag != nullptr) {
            *out_tag = VTAG_LIT;
        }
        return p + 4;
    }
    if (out_tag != nullptr) {
        *out_tag = VTAG_OTHER;
    }
    if (c == '{' || c == '[') {
        return fast_skip_container_inline(p, end);
    }
    return cjq_simd_skip_value(p, end);
}

CJQ_INLINE const char *fast_skip_value_inline(const char *p, const char *end) {
    return fast_skip_value_tagged(p, end, nullptr);
}

// Single-pass scan of JSON object at p ('{') extracting up to TWO fields simultaneously.
// Preserves exact duplicate-key semantics (last value wins) and validates object structure.
static bool find_two_obj_fields(const char *p, const char *end, const char *k0, size_t k0_len,
                                const char *k1, size_t k1_len, cjq_arena_t *tmp_arena,
                                const char **out_v0s, const char **out_v0e, bool *out_found0,
                                const char **out_v1s, const char **out_v1e, bool *out_found1,
                                const char **out_obj_end) {
    *out_found0 = false;
    *out_v0s = nullptr;
    *out_v0e = nullptr;
    *out_found1 = false;
    *out_v1s = nullptr;
    *out_v1e = nullptr;

    p = fast_skip_ws_inline(p + 1, end);
    if (CJQ_UNLIKELY(p >= end)) {
        return false;
    }
    if (*p == '}') {
        *out_obj_end = p + 1;
        return true;
    }
    for (;;) {
        if (CJQ_UNLIKELY(p >= end || *p != '"')) {
            return false;
        }
        const char *ks = p + 1;
        bool m0 = false;
        bool m1 = false;
        if (CJQ_LIKELY((size_t)(end - ks) > k0_len && ks[k0_len] == '"' &&
                       (k0_len == 0 || (ks[0] == k0[0] && memcmp(ks, k0, k0_len) == 0)))) {
            m0 = true;
            if (k0_len == k1_len && (k0_len == 0 || memcmp(k0, k1, k0_len) == 0)) {
                m1 = true;
            }
            p = ks + k0_len + 1;
        } else if (CJQ_LIKELY((size_t)(end - ks) > k1_len && ks[k1_len] == '"' &&
                              (k1_len == 0 || (ks[0] == k1[0] && memcmp(ks, k1, k1_len) == 0)))) {
            m1 = true;
            p = ks + k1_len + 1;
        } else {
            const char *kq = fast_scan_str_inline(ks, end);
            if (CJQ_UNLIKELY(kq >= end)) {
                return false;
            }
            if (CJQ_LIKELY(*kq == '"')) {
                p = kq + 1;
            } else if (*kq == '\\') {
                cjq_val_t kval;
                const char *kp = p;
                char err[64];
                if (cjq_json_parse_one(tmp_arena, &kp, end, &kval, err, sizeof(err)) !=
                        CJQ_PARSE_OK ||
                    kval.kind != CJQ_STR) {
                    cjq_arena_reset(tmp_arena);
                    return false;
                }
                if (kval.u.str->len == k0_len &&
                    (k0_len == 0 || memcmp(kval.u.str->ptr, k0, k0_len) == 0)) {
                    m0 = true;
                }
                if (kval.u.str->len == k1_len &&
                    (k1_len == 0 || memcmp(kval.u.str->ptr, k1, k1_len) == 0)) {
                    m1 = true;
                }
                cjq_arena_reset(tmp_arena);
                p = kp;
            } else {
                return false;
            }
        }

        p = fast_skip_ws_inline(p, end);
        if (CJQ_UNLIKELY(p >= end || *p != ':')) {
            return false;
        }
        p = fast_skip_ws_inline(p + 1, end);
        if (CJQ_UNLIKELY(p >= end)) {
            return false;
        }
        const char *vs = p;
        const char *ve = fast_skip_value_inline(p, end);
        if (CJQ_UNLIKELY(ve == nullptr)) {
            return false;
        }
        if (m0) {
            *out_found0 = true;
            *out_v0s = vs;
            *out_v0e = ve;
        }
        if (m1) {
            *out_found1 = true;
            *out_v1s = vs;
            *out_v1e = ve;
        }
        p = fast_skip_ws_inline(ve, end);
        if (CJQ_UNLIKELY(p >= end)) {
            return false;
        }
        if (*p == ',') {
            p = fast_skip_ws_inline(p + 1, end);
            continue;
        }
        if (*p == '}') {
            *out_obj_end = p + 1;
            return true;
        }
        return false;
    }
}

#if defined(__aarch64__) || defined(_M_ARM64)
// Exact 2-table NEON nibble classifier for bytes invalid outside JSON strings (~in_str).
CJQ_INLINE uint64_t fast_neon_bad_outside64(uint8x16_t v0, uint8x16_t v1, uint8x16_t v2,
                                            uint8x16_t v3, uint64_t in_str) {
    static const uint8_t k_lo_tbl[16] = {
        0x06, 0x24, 0x46, 0x44, 0x44, 0x6C, 0x24, 0x04,
        0x04, 0x05, 0x05, 0x52, 0x22, 0x53, 0x22, 0x00,
    };
    static const uint8_t k_hi_tbl[16] = {
        0x01, 0x00, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    };
    const uint8x16_t lo_tbl = vld1q_u8(k_lo_tbl);
    const uint8x16_t hi_tbl = vld1q_u8(k_hi_tbl);
    const uint8x16_t lo_mask = vdupq_n_u8(0x0F);

    uint8x16_t ok0 = vtstq_u8(vqtbl1q_u8(lo_tbl, vandq_u8(v0, lo_mask)),
                              vqtbl1q_u8(hi_tbl, vshrq_n_u8(v0, 4)));
    uint8x16_t ok1 = vtstq_u8(vqtbl1q_u8(lo_tbl, vandq_u8(v1, lo_mask)),
                              vqtbl1q_u8(hi_tbl, vshrq_n_u8(v1, 4)));
    uint8x16_t ok2 = vtstq_u8(vqtbl1q_u8(lo_tbl, vandq_u8(v2, lo_mask)),
                              vqtbl1q_u8(hi_tbl, vshrq_n_u8(v2, 4)));
    uint8x16_t ok3 = vtstq_u8(vqtbl1q_u8(lo_tbl, vandq_u8(v3, lo_mask)),
                              vqtbl1q_u8(hi_tbl, vshrq_n_u8(v3, 4)));
    uint64_t valid = fast_neon_movemask64(ok0, ok1, ok2, ok3);
    return (~valid) & ~in_str;
}

// 64-byte NEON+PMULL single-key jump scanner over a JSON object starting at p ('{').
// Jumps 64 bytes per iteration (~10 cycles!), landing ONLY on depth-1 keys starting with target[0]
// and structural braces. 100% duplicate-key safe (scans to outer '}', last key wins);
// returns false to cleanly fall back to exact per-token parser on escapes/malformed/tail.
static bool fast_simd64_find_one_field(const char *p, const char *end, const char *target,
                                       size_t target_len, const char **out_vs, const char **out_ve,
                                       uint8_t *out_tag, bool *out_found,
                                       const char **out_obj_end) {
    const uint8x16_t v_bs = vdupq_n_u8('\\');
    const uint8x16_t v_qt = vdupq_n_u8('"');
    const uint8x16_t v_20 = vdupq_n_u8(0x20);
    const uint8x16_t v_op = vdupq_n_u8(0x7B);
    const uint8x16_t v_cl = vdupq_n_u8(0x7D);
    const uint8x16_t v_fb = vdupq_n_u8((uint8_t)target[0]);

    const char *q = p;
    uint64_t prev_in_str = 0;
    uint64_t prev_qt_hi = 0;
    uint8_t stack[16];
    size_t depth = 0;

    bool found = false;
    const char *vs = nullptr;
    const char *ve = nullptr;
    uint8_t vtag = VTAG_OTHER;

    while ((size_t)(end - q) >= 64) {
        uint8x16_t v0 = vld1q_u8((const uint8_t *)q);
        uint8x16_t v1 = vld1q_u8((const uint8_t *)(q + 16));
        uint8x16_t v2 = vld1q_u8((const uint8_t *)(q + 32));
        uint8x16_t v3 = vld1q_u8((const uint8_t *)(q + 48));

        uint8x16_t any_bs = vorrq_u8(vorrq_u8(vceqq_u8(v0, v_bs), vceqq_u8(v1, v_bs)),
                                     vorrq_u8(vceqq_u8(v2, v_bs), vceqq_u8(v3, v_bs)));
        if (CJQ_UNLIKELY(vmaxvq_u8(any_bs) != 0)) {
            return false;
        }
        uint64_t qt_mask = fast_neon_movemask64(vceqq_u8(v0, v_qt), vceqq_u8(v1, v_qt),
                                                vceqq_u8(v2, v_qt), vceqq_u8(v3, v_qt));
        uint64_t in_str = fast_prefix_xor64(qt_mask) ^ prev_in_str;
        prev_in_str = (uint64_t)((int64_t)in_str >> 63);

        uint8x16_t o0 = vorrq_u8(v0, v_20);
        uint8x16_t o1 = vorrq_u8(v1, v_20);
        uint8x16_t o2 = vorrq_u8(v2, v_20);
        uint8x16_t o3 = vorrq_u8(v3, v_20);
        uint64_t br_out =
            fast_neon_movemask64(vorrq_u8(vceqq_u8(o0, v_op), vceqq_u8(o0, v_cl)),
                                 vorrq_u8(vceqq_u8(o1, v_op), vceqq_u8(o1, v_cl)),
                                 vorrq_u8(vceqq_u8(o2, v_op), vceqq_u8(o2, v_cl)),
                                 vorrq_u8(vceqq_u8(o3, v_op), vceqq_u8(o3, v_cl))) &
            ~in_str;

        uint8x16_t c0 = vcltq_u8(v0, v_20);
        uint8x16_t c1 = vcltq_u8(v1, v_20);
        uint8x16_t c2 = vcltq_u8(v2, v_20);
        uint8x16_t c3 = vcltq_u8(v3, v_20);
        uint64_t ctrl_in = 0;
        if (vmaxvq_u8(vorrq_u8(vorrq_u8(c0, c1), vorrq_u8(c2, c3))) != 0) {
            ctrl_in = fast_neon_movemask64(c0, c1, c2, c3) & in_str;
        }
        uint64_t bad_mask = ctrl_in | fast_neon_bad_outside64(v0, v1, v2, v3, in_str);

        uint8x16_t f0 = vceqq_u8(v0, v_fb);
        uint8x16_t f1 = vceqq_u8(v1, v_fb);
        uint8x16_t f2 = vceqq_u8(v2, v_fb);
        uint8x16_t f3 = vceqq_u8(v3, v_fb);
        uint64_t cand_mask = 0;
        if (vmaxvq_u8(vorrq_u8(vorrq_u8(f0, f1), vorrq_u8(f2, f3))) != 0) {
            uint64_t fb_mask = fast_neon_movemask64(f0, f1, f2, f3);
            cand_mask = ((qt_mask << 1) | prev_qt_hi) & fb_mask & in_str;
        }
        prev_qt_hi = qt_mask >> 63;

        uint64_t ev = br_out | cand_mask;
        while (ev != 0) {
            unsigned pos = (unsigned)__builtin_ctzll(ev);
            uint64_t bit = 1ULL << pos;
            if (br_out & bit) {
                uint8_t ch = (uint8_t)q[pos];
                if (ch & 2u) {
                    // '{' (0x7B) or '[' (0x5B)
                    if (CJQ_UNLIKELY(depth >= sizeof(stack))) {
                        return false;
                    }
                    stack[depth++] = (uint8_t)(ch + 2u);
                } else {
                    // '}' (0x7D) or ']' (0x5D)
                    if (CJQ_UNLIKELY(depth == 0 || stack[depth - 1] != ch)) {
                        return false;
                    }
                    const char *b = q + pos - 1;
                    while (b > p && (unsigned char)*b <= ' ') {
                        b--;
                    }
                    if (CJQ_UNLIKELY(*b == ',' || *b == ':')) {
                        return false;
                    }
                    depth--;
                    if (depth == 0) {
                        if (CJQ_UNLIKELY((bad_mask & (bit - 1ULL)) != 0)) {
                            return false;
                        }
                        const char *obj_end = q + pos + 1;
                        if (found && ve == nullptr) {
                            ve = obj_end;
                        }
                        *out_found = found;
                        *out_vs = vs;
                        *out_ve = ve;
                        if (out_tag != nullptr) {
                            *out_tag = vtag;
                        }
                        *out_obj_end = obj_end;
                        return true;
                    }
                }
            } else if (depth == 1) {
                const char *ks = q + pos;
                if ((size_t)(end - ks) > target_len && ks[target_len] == '"' &&
                    (target_len <= 1 || memcmp(ks, target, target_len) == 0)) {
                    const char *b = ks - 2;
                    while (b > p && (unsigned char)*b <= ' ') {
                        b--;
                    }
                    if (*b == '{' || *b == ',') {
                        const char *cp = fast_skip_ws_inline(ks + target_len + 1, end);
                        if (CJQ_LIKELY(cp < end && *cp == ':')) {
                            const char *val_p = fast_skip_ws_inline(cp + 1, end);
                            if (CJQ_UNLIKELY(val_p >= end)) {
                                return false;
                            }
                            found = true;
                            vs = val_p;
                            if (*val_p == '{' || *val_p == '[') {
                                ve = nullptr; // deferred: bounded by obj_end
                                vtag = VTAG_OTHER;
                            } else {
                                ve = fast_skip_value_tagged(val_p, end, &vtag);
                                if (CJQ_UNLIKELY(ve == nullptr)) {
                                    return false;
                                }
                            }
                        }
                    }
                }
            }
            ev &= ev - 1ULL;
        }
        if (CJQ_UNLIKELY(bad_mask != 0)) {
            return false;
        }
        q += 64;
    }
    return false;
}

// Single-pass 64-byte NEON object scanner extracting TWO simple keys (k0 and k1) simultaneously!
static bool fast_simd64_find_two_fields(const char *p, const char *end, const char *k0,
                                        size_t k0_len, const char *k1, size_t k1_len,
                                        const char **out_v0s, const char **out_v0e,
                                        uint8_t *out_tag0, bool *out_found0,
                                        const char **out_v1s, const char **out_v1e,
                                        uint8_t *out_tag1, bool *out_found1,
                                        const char **out_obj_end) {
    const uint8x16_t v_bs = vdupq_n_u8('\\');
    const uint8x16_t v_qt = vdupq_n_u8('"');
    const uint8x16_t v_20 = vdupq_n_u8(0x20);
    const uint8x16_t v_op = vdupq_n_u8(0x7B);
    const uint8x16_t v_cl = vdupq_n_u8(0x7D);
    const uint8x16_t v_fb0 = vdupq_n_u8((uint8_t)k0[0]);
    const uint8x16_t v_fb1 = vdupq_n_u8((uint8_t)k1[0]);

    const char *q = p;
    uint64_t prev_in_str = 0;
    uint64_t prev_qt_hi = 0;
    uint8_t stack[16];
    size_t depth = 0;

    bool found0 = false, found1 = false;
    const char *v0s = nullptr, *v0e = nullptr;
    const char *v1s = nullptr, *v1e = nullptr;
    uint8_t tag0 = VTAG_OTHER, tag1 = VTAG_OTHER;

    while ((size_t)(end - q) >= 64) {
        uint8x16_t v0 = vld1q_u8((const uint8_t *)q);
        uint8x16_t v1 = vld1q_u8((const uint8_t *)(q + 16));
        uint8x16_t v2 = vld1q_u8((const uint8_t *)(q + 32));
        uint8x16_t v3 = vld1q_u8((const uint8_t *)(q + 48));

        uint8x16_t any_bs = vorrq_u8(vorrq_u8(vceqq_u8(v0, v_bs), vceqq_u8(v1, v_bs)),
                                     vorrq_u8(vceqq_u8(v2, v_bs), vceqq_u8(v3, v_bs)));
        if (CJQ_UNLIKELY(vmaxvq_u8(any_bs) != 0)) {
            return false;
        }
        uint64_t qt_mask = fast_neon_movemask64(vceqq_u8(v0, v_qt), vceqq_u8(v1, v_qt),
                                                vceqq_u8(v2, v_qt), vceqq_u8(v3, v_qt));
        uint64_t in_str = fast_prefix_xor64(qt_mask) ^ prev_in_str;
        prev_in_str = (uint64_t)((int64_t)in_str >> 63);

        uint8x16_t o0 = vorrq_u8(v0, v_20);
        uint8x16_t o1 = vorrq_u8(v1, v_20);
        uint8x16_t o2 = vorrq_u8(v2, v_20);
        uint8x16_t o3 = vorrq_u8(v3, v_20);
        uint64_t br_out =
            fast_neon_movemask64(vorrq_u8(vceqq_u8(o0, v_op), vceqq_u8(o0, v_cl)),
                                 vorrq_u8(vceqq_u8(o1, v_op), vceqq_u8(o1, v_cl)),
                                 vorrq_u8(vceqq_u8(o2, v_op), vceqq_u8(o2, v_cl)),
                                 vorrq_u8(vceqq_u8(o3, v_op), vceqq_u8(o3, v_cl))) &
            ~in_str;

        uint8x16_t c0 = vcltq_u8(v0, v_20);
        uint8x16_t c1 = vcltq_u8(v1, v_20);
        uint8x16_t c2 = vcltq_u8(v2, v_20);
        uint8x16_t c3 = vcltq_u8(v3, v_20);
        uint64_t ctrl_in = 0;
        if (vmaxvq_u8(vorrq_u8(vorrq_u8(c0, c1), vorrq_u8(c2, c3))) != 0) {
            ctrl_in = fast_neon_movemask64(c0, c1, c2, c3) & in_str;
        }
        uint64_t bad_mask = ctrl_in | fast_neon_bad_outside64(v0, v1, v2, v3, in_str);

        uint8x16_t f0 = vorrq_u8(vceqq_u8(v0, v_fb0), vceqq_u8(v0, v_fb1));
        uint8x16_t f1 = vorrq_u8(vceqq_u8(v1, v_fb0), vceqq_u8(v1, v_fb1));
        uint8x16_t f2 = vorrq_u8(vceqq_u8(v2, v_fb0), vceqq_u8(v2, v_fb1));
        uint8x16_t f3 = vorrq_u8(vceqq_u8(v3, v_fb0), vceqq_u8(v3, v_fb1));
        uint64_t cand_mask = 0;
        if (vmaxvq_u8(vorrq_u8(vorrq_u8(f0, f1), vorrq_u8(f2, f3))) != 0) {
            uint64_t fb_mask = fast_neon_movemask64(f0, f1, f2, f3);
            cand_mask = ((qt_mask << 1) | prev_qt_hi) & fb_mask & in_str;
        }
        prev_qt_hi = qt_mask >> 63;

        uint64_t ev = br_out | cand_mask;
        while (ev != 0) {
            unsigned pos = (unsigned)__builtin_ctzll(ev);
            uint64_t bit = 1ULL << pos;
            if (br_out & bit) {
                uint8_t ch = (uint8_t)q[pos];
                if (ch & 2u) {
                    if (CJQ_UNLIKELY(depth >= sizeof(stack))) {
                        return false;
                    }
                    stack[depth++] = (uint8_t)(ch + 2u);
                } else {
                    if (CJQ_UNLIKELY(depth == 0 || stack[depth - 1] != ch)) {
                        return false;
                    }
                    const char *b = q + pos - 1;
                    while (b > p && (unsigned char)*b <= ' ') {
                        b--;
                    }
                    if (CJQ_UNLIKELY(*b == ',' || *b == ':')) {
                        return false;
                    }
                    depth--;
                    if (depth == 0) {
                        if (CJQ_UNLIKELY((bad_mask & (bit - 1ULL)) != 0)) {
                            return false;
                        }
                        const char *obj_end = q + pos + 1;
                        if (found0 && v0e == nullptr) v0e = obj_end;
                        if (found1 && v1e == nullptr) v1e = obj_end;
                        *out_found0 = found0;
                        *out_v0s = v0s;
                        *out_v0e = v0e;
                        *out_tag0 = tag0;
                        *out_found1 = found1;
                        *out_v1s = v1s;
                        *out_v1e = v1e;
                        *out_tag1 = tag1;
                        *out_obj_end = obj_end;
                        return true;
                    }
                }
            } else if (depth == 1) {
                const char *ks = q + pos;
                size_t rem = (size_t)(end - ks);
                bool m0 = (rem > k0_len && ks[k0_len] == '"' && ks[0] == k0[0] &&
                           (k0_len <= 1 || memcmp(ks, k0, k0_len) == 0));
                bool m1 = (!m0 && rem > k1_len && ks[k1_len] == '"' && ks[0] == k1[0] &&
                           (k1_len <= 1 || memcmp(ks, k1, k1_len) == 0));
                if (m0 || m1) {
                    size_t mlen = m0 ? k0_len : k1_len;
                    const char *b = ks - 2;
                    while (b > p && (unsigned char)*b <= ' ') {
                        b--;
                    }
                    if (*b == '{' || *b == ',') {
                        const char *cp = fast_skip_ws_inline(ks + mlen + 1, end);
                        if (CJQ_LIKELY(cp < end && *cp == ':')) {
                            const char *val_p = fast_skip_ws_inline(cp + 1, end);
                            if (CJQ_UNLIKELY(val_p >= end)) {
                                return false;
                            }
                            const char *ve = nullptr;
                            uint8_t vt = VTAG_OTHER;
                            if (*val_p != '{' && *val_p != '[') {
                                ve = fast_skip_value_tagged(val_p, end, &vt);
                                if (CJQ_UNLIKELY(ve == nullptr)) {
                                    return false;
                                }
                            }
                            if (m0) {
                                found0 = true;
                                v0s = val_p;
                                v0e = ve;
                                tag0 = vt;
                            } else {
                                found1 = true;
                                v1s = val_p;
                                v1e = ve;
                                tag1 = vt;
                            }
                        }
                    }
                }
            }
            ev &= ev - 1ULL;
        }
        if (CJQ_UNLIKELY(bad_mask != 0)) {
            return false;
        }
        q += 64;
    }
    return false;
}
#endif

// Single-pass scan of JSON object at p ('{') extracting up to CJQ_FAST_MAX_WATCH watched keys.
// Uses O(1) first-byte direct slot table + inline 16B NEON scanning + fast container skip!
static bool find_multi_obj_fields(const char *p, const char *end, const fast_watch_t *watch,
                                  cjq_arena_t *tmp_arena, const char **out_vs, const char **out_ve,
                                  uint8_t *out_tags, uint32_t *out_found_mask,
                                  const char **out_obj_end) {
    uint32_t fmask = 0;
    p = fast_skip_ws_inline(p + 1, end);
    if (CJQ_UNLIKELY(p >= end)) {
        return false;
    }
    if (*p == '}') {
        *out_found_mask = 0;
        *out_obj_end = p + 1;
        return true;
    }

    const bool has_non_ascii = watch->has_non_ascii_first;
    const uint32_t wcount = watch->count;

    for (;;) {
        if (CJQ_UNLIKELY(p >= end || *p != '"')) {
            return false;
        }
        const char *ks = p + 1;
        int matched_slot = -1;

        if (CJQ_LIKELY(ks < end)) {
            unsigned char fc = (unsigned char)*ks;
            if (CJQ_LIKELY(fc < 128u)) {
                int8_t s = watch->fb_slot[fc];
                if (s >= 0) {
                    const fast_watch_key_t *wk = &watch->keys[s];
                    if ((size_t)(end - ks) > wk->key_len && ks[wk->key_len] == '"' &&
                        (wk->key_len <= 1 || memcmp(ks, wk->key, wk->key_len) == 0)) {
                        matched_slot = s;
                        p = ks + wk->key_len + 1;
                    }
                } else if (CJQ_UNLIKELY(s == -2)) {
                    size_t rem = (size_t)(end - ks);
                    for (uint32_t i = 0; i < wcount; ++i) {
                        const fast_watch_key_t *wk = &watch->keys[i];
                        if (wk->simple && wk->first_byte == fc && rem > wk->key_len &&
                            ks[wk->key_len] == '"' &&
                            (wk->key_len <= 1 || memcmp(ks, wk->key, wk->key_len) == 0)) {
                            matched_slot = (int)i;
                            p = ks + wk->key_len + 1;
                            break;
                        }
                    }
                }
            } else if (CJQ_UNLIKELY(has_non_ascii)) {
                size_t rem = (size_t)(end - ks);
                for (uint32_t i = 0; i < wcount; ++i) {
                    const fast_watch_key_t *wk = &watch->keys[i];
                    if (wk->simple && wk->first_byte == fc && rem > wk->key_len &&
                        ks[wk->key_len] == '"' &&
                        (wk->key_len <= 1 || memcmp(ks, wk->key, wk->key_len) == 0)) {
                        matched_slot = (int)i;
                        p = ks + wk->key_len + 1;
                        break;
                    }
                }
            }
        }

        if (matched_slot < 0) {
            const char *kq = fast_scan_str_inline(ks, end);
            if (CJQ_UNLIKELY(kq >= end)) {
                return false;
            }
            if (CJQ_LIKELY(*kq == '"')) {
                p = kq + 1;
            } else if (*kq == '\\') {
                cjq_val_t kval;
                const char *kp = p;
                char err[64];
                if (cjq_json_parse_one(tmp_arena, &kp, end, &kval, err, sizeof(err)) !=
                        CJQ_PARSE_OK ||
                    kval.kind != CJQ_STR) {
                    cjq_arena_reset(tmp_arena);
                    return false;
                }
                for (uint32_t i = 0; i < wcount; ++i) {
                    if (watch->keys[i].key_len == kval.u.str->len &&
                        (kval.u.str->len == 0 ||
                         memcmp(watch->keys[i].key, kval.u.str->ptr, kval.u.str->len) == 0)) {
                        matched_slot = (int)i;
                        break;
                    }
                }
                cjq_arena_reset(tmp_arena);
                p = kp;
            } else {
                return false;
            }
        }

        p = fast_skip_ws_inline(p, end);
        if (CJQ_UNLIKELY(p >= end || *p != ':')) {
            return false;
        }
        p = fast_skip_ws_inline(p + 1, end);
        if (CJQ_UNLIKELY(p >= end)) {
            return false;
        }
        const char *vs = p;
        uint8_t vtag = VTAG_OTHER;
        const char *ve =
            fast_skip_value_tagged(p, end, matched_slot >= 0 ? &vtag : nullptr);
        if (CJQ_UNLIKELY(ve == nullptr)) {
            return false;
        }
        if (matched_slot >= 0) {
            uint32_t s = (uint32_t)matched_slot;
            out_vs[s] = vs;
            out_ve[s] = ve;
            out_tags[s] = vtag;
            fmask |= (1u << s);
        }
        p = fast_skip_ws_inline(ve, end);
        if (CJQ_UNLIKELY(p >= end)) {
            return false;
        }
        if (*p == ',') {
            p = fast_skip_ws_inline(p + 1, end);
            continue;
        }
        if (*p == '}') {
            *out_found_mask = fmask;
            *out_obj_end = p + 1;
            return true;
        }
        return false;
    }
}

// Scan JSON object at p ('{') to its closing '}', recording the LAST matching key's value slice.
// Uses direct key matching when target is simple + inline 16B NEON scanning + fast container skip!
static bool find_obj_field_tagged(const char *p, const char *end, const char *target,
                                  size_t target_len, bool target_simple, cjq_arena_t *tmp_arena,
                                  const char **out_vs, const char **out_ve, uint8_t *out_tag,
                                  bool *out_found, const char **out_obj_end) {
#if defined(__aarch64__) || defined(_M_ARM64)
    if (CJQ_LIKELY(target_simple && target_len > 0 && (size_t)(end - p) >= 64)) {
        if (CJQ_LIKELY(fast_simd64_find_one_field(p, end, target, target_len, out_vs, out_ve,
                                                  out_tag, out_found, out_obj_end))) {
            return true;
        }
    }
#endif
    *out_found = false;
    *out_vs = nullptr;
    *out_ve = nullptr;
    if (out_tag != nullptr) {
        *out_tag = VTAG_OTHER;
    }
    p = fast_skip_ws_inline(p + 1, end);
    if (CJQ_UNLIKELY(p >= end)) {
        return false;
    }
    if (*p == '}') {
        *out_obj_end = p + 1;
        return true;
    }
    const char t0 = target_len > 0 ? target[0] : '"';
    for (;;) {
        if (CJQ_UNLIKELY(p >= end || *p != '"')) {
            return false;
        }
        const char *ks = p + 1;
        bool matched = false;
        if (CJQ_LIKELY(target_simple && (size_t)(end - ks) > target_len &&
                       ks[target_len] == '"' &&
                       (target_len == 0 || (ks[0] == t0 && memcmp(ks, target, target_len) == 0)))) {
            matched = true;
            p = ks + target_len + 1;
        } else {
            const char *kq = fast_scan_str_inline(ks, end);
            if (CJQ_UNLIKELY(kq >= end)) {
                return false;
            }
            if (CJQ_LIKELY(*kq == '"')) {
                if (CJQ_UNLIKELY(!target_simple)) {
                    size_t klen = (size_t)(kq - ks);
                    if (klen == target_len &&
                        (klen == 0 || (ks[0] == target[0] && memcmp(ks, target, klen) == 0))) {
                        matched = true;
                    }
                }
                p = kq + 1;
            } else if (*kq == '\\') {
                cjq_val_t kval;
                const char *kp = p;
                char err[64];
                if (cjq_json_parse_one(tmp_arena, &kp, end, &kval, err, sizeof(err)) !=
                        CJQ_PARSE_OK ||
                    kval.kind != CJQ_STR) {
                    cjq_arena_reset(tmp_arena);
                    return false;
                }
                if (kval.u.str->len == target_len &&
                    (target_len == 0 || memcmp(kval.u.str->ptr, target, target_len) == 0)) {
                    matched = true;
                }
                cjq_arena_reset(tmp_arena);
                p = kp;
            } else {
                return false;
            }
        }

        p = fast_skip_ws_inline(p, end);
        if (CJQ_UNLIKELY(p >= end || *p != ':')) {
            return false;
        }
        p = fast_skip_ws_inline(p + 1, end);
        if (CJQ_UNLIKELY(p >= end)) {
            return false;
        }
        const char *vs = p;
        uint8_t vtag = VTAG_OTHER;
        const char *ve = fast_skip_value_tagged(p, end, matched ? &vtag : nullptr);
        if (CJQ_UNLIKELY(ve == nullptr)) {
            return false;
        }
        if (matched) {
            *out_found = true;
            *out_vs = vs;
            *out_ve = ve;
            if (out_tag != nullptr) {
                *out_tag = vtag;
            }
        }
        p = fast_skip_ws_inline(ve, end);
        if (CJQ_UNLIKELY(p >= end)) {
            return false;
        }
        if (*p == ',') {
            p = fast_skip_ws_inline(p + 1, end);
            continue;
        }
        if (*p == '}') {
            *out_obj_end = p + 1;
            return true;
        }
        return false;
    }
}

static bool find_obj_field(const char *p, const char *end, const char *target, size_t target_len,
                           cjq_arena_t *tmp_arena, const char **out_vs, const char **out_ve,
                           bool *out_found, const char **out_obj_end) {
    return find_obj_field_tagged(p, end, target, target_len, is_simple_json_str(target, target_len),
                                 tmp_arena, out_vs, out_ve, nullptr, out_found, out_obj_end);
}

// Single-pass on-the-fly nested field extraction for `.k0.k1` (e.g. `.user.name`)!
// Scans the nested object of `k0` ONCE instead of skipping it and re-scanning!
// out_state: 0 = found (check out_vs/out_ve/out_tag), 1 = missing/null -> emit null,
//            2 = k0 is non-object/non-null (type error unless k1 optional)
static bool find_nested_obj_field(const char *p, const char *end, const char *k0, size_t k0_len,
                                  bool k0_simple, const char *k1, size_t k1_len, bool k1_simple,
                                  cjq_arena_t *tmp_arena, const char **out_vs, const char **out_ve,
                                  uint8_t *out_tag, int *out_state, const char **out_obj_end) {
#if defined(__aarch64__) || defined(_M_ARM64)
    if (CJQ_LIKELY(k0_simple && k0_len > 0 && (size_t)(end - p) >= 64)) {
        const char *mid_vs = nullptr;
        const char *mid_ve = nullptr;
        uint8_t mid_tag = VTAG_OTHER;
        bool mid_found = false;
        const char *obj_end = nullptr;
        if (CJQ_LIKELY(fast_simd64_find_one_field(p, end, k0, k0_len, &mid_vs, &mid_ve, &mid_tag,
                                                  &mid_found, &obj_end))) {
            *out_obj_end = obj_end;
            if (!mid_found) {
                *out_state = 1;
                *out_vs = k_null_lit;
                *out_ve = k_null_lit + 4;
                *out_tag = VTAG_LIT;
                return true;
            }
            if (CJQ_LIKELY(*mid_vs == '{')) {
                const char *nvs = nullptr;
                const char *nve = nullptr;
                uint8_t ntag = VTAG_OTHER;
                bool nfound = false;
                const char *noe = nullptr;
                if (CJQ_LIKELY(find_obj_field_tagged(mid_vs, mid_ve, k1, k1_len, k1_simple,
                                                     tmp_arena, &nvs, &nve, &ntag, &nfound,
                                                     &noe))) {
                    if (nfound) {
                        *out_state = 0;
                        *out_vs = nvs;
                        *out_ve = nve;
                        *out_tag = ntag;
                    } else {
                        *out_state = 1;
                        *out_vs = k_null_lit;
                        *out_ve = k_null_lit + 4;
                        *out_tag = VTAG_LIT;
                    }
                    return true;
                }
                return false;
            }
            if (*mid_vs == 'n') {
                *out_state = 1;
                *out_vs = k_null_lit;
                *out_ve = k_null_lit + 4;
                *out_tag = VTAG_LIT;
                return true;
            }
            *out_state = 2;
            return true;
        }
    }
#endif
    *out_state = 1; // default: missing -> null
    *out_vs = k_null_lit;
    *out_ve = k_null_lit + 4;
    *out_tag = VTAG_LIT;

    p = fast_skip_ws_inline(p + 1, end);
    if (CJQ_UNLIKELY(p >= end)) {
        return false;
    }
    if (*p == '}') {
        *out_obj_end = p + 1;
        return true;
    }
    const char t0 = k0_len > 0 ? k0[0] : '"';
    for (;;) {
        if (CJQ_UNLIKELY(p >= end || *p != '"')) {
            return false;
        }
        const char *ks = p + 1;
        bool matched = false;
        if (CJQ_LIKELY(k0_simple && (size_t)(end - ks) > k0_len && ks[k0_len] == '"' &&
                       (k0_len == 0 || (ks[0] == t0 && memcmp(ks, k0, k0_len) == 0)))) {
            matched = true;
            p = ks + k0_len + 1;
        } else {
            const char *kq = fast_scan_str_inline(ks, end);
            if (CJQ_UNLIKELY(kq >= end)) {
                return false;
            }
            if (CJQ_LIKELY(*kq == '"')) {
                if (CJQ_UNLIKELY(!k0_simple)) {
                    size_t klen = (size_t)(kq - ks);
                    if (klen == k0_len &&
                        (klen == 0 || (ks[0] == k0[0] && memcmp(ks, k0, klen) == 0))) {
                        matched = true;
                    }
                }
                p = kq + 1;
            } else if (*kq == '\\') {
                cjq_val_t kval;
                const char *kp = p;
                char err[64];
                if (cjq_json_parse_one(tmp_arena, &kp, end, &kval, err, sizeof(err)) !=
                        CJQ_PARSE_OK ||
                    kval.kind != CJQ_STR) {
                    cjq_arena_reset(tmp_arena);
                    return false;
                }
                if (kval.u.str->len == k0_len &&
                    (k0_len == 0 || memcmp(kval.u.str->ptr, k0, k0_len) == 0)) {
                    matched = true;
                }
                cjq_arena_reset(tmp_arena);
                p = kp;
            } else {
                return false;
            }
        }

        p = fast_skip_ws_inline(p, end);
        if (CJQ_UNLIKELY(p >= end || *p != ':')) {
            return false;
        }
        p = fast_skip_ws_inline(p + 1, end);
        if (CJQ_UNLIKELY(p >= end)) {
            return false;
        }
        const char *ve = nullptr;
        if (matched) {
            if (CJQ_LIKELY(*p == '{')) {
                const char *nvs = nullptr;
                const char *nve = nullptr;
                uint8_t ntag = VTAG_OTHER;
                bool nfound = false;
                if (CJQ_UNLIKELY(!find_obj_field_tagged(p, end, k1, k1_len, k1_simple, tmp_arena,
                                                        &nvs, &nve, &ntag, &nfound, &ve))) {
                    return false;
                }
                if (nfound) {
                    *out_state = 0;
                    *out_vs = nvs;
                    *out_ve = nve;
                    *out_tag = ntag;
                } else {
                    *out_state = 1;
                    *out_vs = k_null_lit;
                    *out_ve = k_null_lit + 4;
                    *out_tag = VTAG_LIT;
                }
            } else if (*p == 'n') {
                ve = match_literal_token(p, end, "null", 4);
                if (CJQ_UNLIKELY(ve == nullptr)) {
                    return false;
                }
                *out_state = 1;
                *out_vs = k_null_lit;
                *out_ve = k_null_lit + 4;
                *out_tag = VTAG_LIT;
            } else {
                ve = fast_skip_value_inline(p, end);
                if (CJQ_UNLIKELY(ve == nullptr)) {
                    return false;
                }
                *out_state = 2;
            }
        } else {
            ve = fast_skip_value_inline(p, end);
            if (CJQ_UNLIKELY(ve == nullptr)) {
                return false;
            }
        }
        p = fast_skip_ws_inline(ve, end);
        if (CJQ_UNLIKELY(p >= end)) {
            return false;
        }
        if (*p == ',') {
            p = fast_skip_ws_inline(p + 1, end);
            continue;
        }
        if (*p == '}') {
            *out_obj_end = p + 1;
            return true;
        }
        return false;
    }
}

// Scan JSON array at p ('[') to its closing ']', capturing element `target_idx` slice
// (supports both non-negative and -16..-1 negative indices in ONE 64-byte SIMD pass!).
static bool find_arr_elem(const char *p, const char *end, int64_t target_idx,
                          const char **out_es, const char **out_ee, bool *out_found,
                          const char **out_arr_end) {
    cjq_arr_idx_req_t req = {.idx = target_idx};
    if (CJQ_UNLIKELY(!cjq_simd_find_arr_indices(p, end, &req, 1, out_arr_end))) {
        return false;
    }
    *out_found = req.found;
    *out_es = req.elem_s;
    *out_ee = req.elem_e;
    return true;
}

// Single-pass scan of JSON object at p ('{') for key `k0` whose value is an array `[...]`,
// extracting all `reqs[0..req_count-1]` in-place during the SAME SIMD scan (zero double-scan!).
// Sets `*out_state`: 0 = found array (reqs populated), 1 = missing or null, 2 = non-array/non-null.
static bool find_obj_field_arr_indices(const char *p, const char *end, const char *k0,
                                       size_t k0_len, bool k0_simple, cjq_arena_t *tmp_arena,
                                       cjq_arr_idx_req_t *reqs, uint32_t req_count, int *out_state,
                                       const char **out_obj_end) {
    *out_state = 1; // missing => null
    p = fast_skip_ws_inline(p + 1, end);
    if (CJQ_UNLIKELY(p >= end)) {
        return false;
    }
    if (*p == '}') {
        *out_obj_end = p + 1;
        return true;
    }

    for (;;) {
        if (CJQ_UNLIKELY(p >= end || *p != '"')) {
            return false;
        }
        const char *ks = p + 1;
        bool matched = false;
        if (CJQ_LIKELY(k0_simple && (size_t)(end - ks) > k0_len && ks[k0_len] == '"' &&
                       (k0_len == 0 || (ks[0] == k0[0] && memcmp(ks, k0, k0_len) == 0)))) {
            matched = true;
            p = ks + k0_len + 1;
        } else {
            const char *kq = fast_scan_str_inline(ks, end);
            if (CJQ_UNLIKELY(kq >= end)) {
                return false;
            }
            if (CJQ_LIKELY(*kq == '"')) {
                if (CJQ_UNLIKELY(!k0_simple)) {
                    size_t klen = (size_t)(kq - ks);
                    if (klen == k0_len &&
                        (klen == 0 || (ks[0] == k0[0] && memcmp(ks, k0, klen) == 0))) {
                        matched = true;
                    }
                }
                p = kq + 1;
            } else if (*kq == '\\') {
                cjq_val_t kval;
                const char *kp = p;
                char err[64];
                if (cjq_json_parse_one(tmp_arena, &kp, end, &kval, err, sizeof(err)) !=
                        CJQ_PARSE_OK ||
                    kval.kind != CJQ_STR) {
                    cjq_arena_reset(tmp_arena);
                    return false;
                }
                if (kval.u.str->len == k0_len &&
                    (k0_len == 0 || memcmp(kval.u.str->ptr, k0, k0_len) == 0)) {
                    matched = true;
                }
                cjq_arena_reset(tmp_arena);
                p = kp;
            } else {
                return false;
            }
        }

        p = fast_skip_ws_inline(p, end);
        if (CJQ_UNLIKELY(p >= end || *p != ':')) {
            return false;
        }
        p = fast_skip_ws_inline(p + 1, end);
        if (CJQ_UNLIKELY(p >= end)) {
            return false;
        }

        const char *ve = nullptr;
        if (matched) {
            if (CJQ_LIKELY(*p == '[')) {
                if (CJQ_UNLIKELY(!cjq_simd_find_arr_indices(p, end, reqs, req_count, &ve))) {
                    return false;
                }
                *out_state = 0;
            } else if (*p == 'n') {
                ve = match_literal_token(p, end, "null", 4);
                if (CJQ_UNLIKELY(ve == nullptr)) {
                    return false;
                }
                *out_state = 1;
            } else {
                ve = fast_skip_value_inline(p, end);
                if (CJQ_UNLIKELY(ve == nullptr)) {
                    return false;
                }
                *out_state = 2;
            }
        } else {
            ve = fast_skip_value_inline(p, end);
            if (CJQ_UNLIKELY(ve == nullptr)) {
                return false;
            }
        }

        p = fast_skip_ws_inline(ve, end);
        if (CJQ_UNLIKELY(p >= end)) {
            return false;
        }
        if (*p == ',') {
            p = fast_skip_ws_inline(p + 1, end);
            continue;
        }
        if (*p == '}') {
            *out_obj_end = p + 1;
            return true;
        }
        return false;
    }
}

// ============================================================================
// Predicate Evaluation for `select(...)`
// ============================================================================

typedef enum : uint8_t {
    PRED_RES_FALSE = 0,
    PRED_RES_TRUE = 1,
    PRED_RES_ERR = 2,
} pred_res_t;

CJQ_INLINE int json_first_byte_rank(unsigned char c) {
    switch (c) {
    case 'n':
        return 0; // null
    case 'f':
        return 1; // false
    case 't':
        return 2; // true
    case '"':
        return 4; // string
    case '[':
        return 5; // array
    case '{':
        return 6; // object
    default:
        return 3; // number
    }
}

CJQ_INLINE int pred_lit_rank(pred_lit_kind_t k) {
    switch (k) {
    case PRED_LIT_NULL:
        return 0;
    case PRED_LIT_FALSE:
        return 1;
    case PRED_LIT_TRUE:
        return 2;
    case PRED_LIT_INT:
    case PRED_LIT_NUM:
        return 3;
    case PRED_LIT_STR:
        return 4;
    }
    return 0;
}

static bool apply_cmp_op(pred_op_t op, int cmp) {
    switch (op) {
    case PRED_OP_EQ:
        return cmp == 0;
    case PRED_OP_NE:
        return cmp != 0;
    case PRED_OP_LT:
        return cmp < 0;
    case PRED_OP_LE:
        return cmp <= 0;
    case PRED_OP_GT:
        return cmp > 0;
    case PRED_OP_GE:
        return cmp >= 0;
    case PRED_OP_TRUTHY:
        return cmp != 0;
    }
    return false;
}

static pred_res_t compare_slice_to_lit(const char *vs, const char *ve, const fast_select_t *sel,
                                       cjq_arena_t *tmp_arena) {
    vs = cjq_simd_skip_ws(vs, ve);
    if (CJQ_UNLIKELY(vs >= ve)) {
        return PRED_RES_ERR;
    }
    unsigned char c = (unsigned char)*vs;

    if (sel->op == PRED_OP_TRUTHY) {
        return (c != 'n' && c != 'f') ? PRED_RES_TRUE : PRED_RES_FALSE;
    }

    int vr = json_first_byte_rank(c);
    int lr = pred_lit_rank(sel->lit_kind);
    if (vr != lr) {
        return apply_cmp_op(sel->op, vr < lr ? -1 : 1) ? PRED_RES_TRUE : PRED_RES_FALSE;
    }

    // Same type rank!
    if (vr <= 2) {
        // null, false, or true — exact match
        return apply_cmp_op(sel->op, 0) ? PRED_RES_TRUE : PRED_RES_FALSE;
    }

    if (vr == 4) {
        // Both strings
        const char *q = cjq_simd_scan_str(vs + 1, ve);
        if (CJQ_UNLIKELY(q >= ve)) {
            return PRED_RES_ERR;
        }
        const char *sptr = nullptr;
        size_t slen = 0;
        bool used_arena = false;
        if (CJQ_LIKELY(*q == '"')) {
            sptr = vs + 1;
            slen = (size_t)(q - sptr);
        } else if (*q == '\\') {
            cjq_val_t sv;
            const char *sp = vs;
            char err[64];
            if (cjq_json_parse_one(tmp_arena, &sp, ve, &sv, err, sizeof(err)) != CJQ_PARSE_OK ||
                sv.kind != CJQ_STR) {
                cjq_arena_reset(tmp_arena);
                return PRED_RES_ERR;
            }
            sptr = sv.u.str->ptr;
            slen = sv.u.str->len;
            used_arena = true;
        } else {
            return PRED_RES_ERR;
        }
        int cmp = 0;
        if (sel->op == PRED_OP_EQ || sel->op == PRED_OP_NE) {
            bool eq = (slen == sel->lit_str_len) &&
                      (slen == 0 || memcmp(sptr, sel->lit_str, slen) == 0);
            if (used_arena) {
                cjq_arena_reset(tmp_arena);
            }
            return ((sel->op == PRED_OP_EQ) ? eq : !eq) ? PRED_RES_TRUE : PRED_RES_FALSE;
        }
        size_t min_len = slen < sel->lit_str_len ? slen : sel->lit_str_len;
        if (min_len > 0) {
            cmp = memcmp(sptr, sel->lit_str, min_len);
        }
        if (cmp == 0) {
            cmp = (slen < sel->lit_str_len) ? -1 : (slen > sel->lit_str_len ? 1 : 0);
        }
        if (used_arena) {
            cjq_arena_reset(tmp_arena);
        }
        return apply_cmp_op(sel->op, cmp) ? PRED_RES_TRUE : PRED_RES_FALSE;
    }

    // Both numbers (vr == 3)
    const char *ne = ve;
    while (ne > vs && (ne[-1] == ' ' || ne[-1] == '\t' || ne[-1] == '\r' || ne[-1] == '\n')) {
        ne--;
    }
    int64_t vi64 = 0;
    if (sel->lit_kind == PRED_LIT_INT && parse_simple_i64(vs, (size_t)(ne - vs), &vi64, nullptr)) {
        int cmp = (vi64 < sel->lit_i64) ? -1 : (vi64 > sel->lit_i64 ? 1 : 0);
        return apply_cmp_op(sel->op, cmp) ? PRED_RES_TRUE : PRED_RES_FALSE;
    }
    // General numeric comparison via exact JSON number parse
    cjq_val_t nv;
    const char *np = vs;
    char err[64];
    if (cjq_json_parse_one(tmp_arena, &np, ve, &nv, err, sizeof(err)) != CJQ_PARSE_OK ||
        !cjq_val_is_num(nv)) {
        cjq_arena_reset(tmp_arena);
        return PRED_RES_ERR;
    }
    int cmp = 0;
    if (nv.kind == CJQ_INT && sel->lit_kind == PRED_LIT_INT) {
        cmp = (nv.u.i64 < sel->lit_i64) ? -1 : (nv.u.i64 > sel->lit_i64 ? 1 : 0);
    } else {
        double a = cjq_val_as_double(nv);
        double b = sel->lit_num;
        cmp = (a < b) ? -1 : (a > b ? 1 : 0);
    }
    cjq_arena_reset(tmp_arena);
    return apply_cmp_op(sel->op, cmp) ? PRED_RES_TRUE : PRED_RES_FALSE;
}

// Evaluate select step on value starting at p, setting *out_val_end to end of the outer value.
static pred_res_t eval_select_step(const fast_select_t *sel, const char *p, const char *end,
                                   cjq_arena_t *tmp_arena, const char **out_val_end) {
    const char *cur_s = p;
    const char *cur_e = nullptr;
    uint32_t seg_start = 0;

    // Single-pass fast path: if segment 0 matches container type at p, scan container ONCE
    // to simultaneously extract segment 0 AND locate outer *out_val_end!
    if (sel->path_len > 0) {
        const pred_seg_t *s0 = &sel->path[0];
        if (s0->kind == PRED_SEG_FIELD && *p == '{') {
            bool found = false;
            const char *vs = nullptr;
            const char *ve = nullptr;
            const char *obj_end = nullptr;
            if (CJQ_UNLIKELY(!find_obj_field(p, end, s0->key, s0->key_len, tmp_arena, &vs, &ve,
                                             &found, &obj_end))) {
                return PRED_RES_ERR;
            }
            *out_val_end = obj_end;
            if (found) {
                cur_s = vs;
                cur_e = ve;
            } else {
                cur_s = k_null_lit;
                cur_e = k_null_lit + 4;
            }
            seg_start = 1;
        } else if (s0->kind == PRED_SEG_INDEX && *p == '[') {
            bool found = false;
            const char *es = nullptr;
            const char *ee = nullptr;
            const char *arr_end = nullptr;
            if (CJQ_UNLIKELY(!find_arr_elem(p, end, s0->index, &es, &ee, &found, &arr_end))) {
                return PRED_RES_ERR;
            }
            *out_val_end = arr_end;
            if (found) {
                cur_s = es;
                cur_e = ee;
            } else {
                cur_s = k_null_lit;
                cur_e = k_null_lit + 4;
            }
            seg_start = 1;
        }
    }

    if (cur_e == nullptr) {
        const char *ve = cjq_simd_skip_value(p, end);
        if (CJQ_UNLIKELY(ve == nullptr)) {
            return PRED_RES_ERR;
        }
        *out_val_end = ve;
        cur_e = ve;
    }

    for (uint32_t i = seg_start; i < sel->path_len; ++i) {
        const pred_seg_t *seg = &sel->path[i];
        cur_s = cjq_simd_skip_ws(cur_s, cur_e);
        if (CJQ_UNLIKELY(cur_s >= cur_e)) {
            return PRED_RES_ERR;
        }
        if (*cur_s == 'n') {
            if (match_literal_token(cur_s, cur_e, "null", 4) == nullptr) {
                return PRED_RES_ERR;
            }
            cur_s = k_null_lit;
            cur_e = k_null_lit + 4;
            continue;
        }
        if (seg->kind == PRED_SEG_FIELD) {
            if (*cur_s != '{') {
                return seg->optional ? PRED_RES_FALSE : PRED_RES_ERR;
            }
            bool found = false;
            const char *vs = nullptr;
            const char *ve = nullptr;
            const char *obj_end = nullptr;
            if (!find_obj_field(cur_s, cur_e, seg->key, seg->key_len, tmp_arena, &vs, &ve, &found,
                                &obj_end)) {
                return PRED_RES_ERR;
            }
            if (found) {
                cur_s = vs;
                cur_e = ve;
            } else {
                cur_s = k_null_lit;
                cur_e = k_null_lit + 4;
            }
        } else {
            if (*cur_s != '[') {
                return seg->optional ? PRED_RES_FALSE : PRED_RES_ERR;
            }
            bool found = false;
            const char *es = nullptr;
            const char *ee = nullptr;
            const char *arr_end = nullptr;
            if (!find_arr_elem(cur_s, cur_e, seg->index, &es, &ee, &found, &arr_end)) {
                return PRED_RES_ERR;
            }
            if (found) {
                cur_s = es;
                cur_e = ee;
            } else {
                cur_s = k_null_lit;
                cur_e = k_null_lit + 4;
            }
        }
    }

    return compare_slice_to_lit(cur_s, cur_e, sel, tmp_arena);
}

// ============================================================================
// Zero-DOM Leaf Emission + `length` Execution
// ============================================================================

static bool emit_leaf_slow(const cjq_fast_plan_t *plan, const char *p, const char *end,
                           fast_exec_state_t *st, const char **out_val_end) {
    const char *cur = p;
    cjq_val_t v;
    char perr[256] = {};
    if (cjq_json_parse_one(&st->leaf_arena, &cur, end, &v, perr, sizeof(perr)) != CJQ_PARSE_OK) {
        snprintf(st->err_msg, sizeof(st->err_msg), "%s", perr[0] ? perr : "invalid JSON");
        st->had_error = true;
        cjq_arena_reset(&st->leaf_arena);
        return false;
    }
    *out_val_end = cur;
    if (st->raw_output0 && v.kind == CJQ_STR &&
        memchr(v.u.str->ptr, '\0', v.u.str->len) != nullptr) {
        snprintf(st->err_msg, sizeof(st->err_msg),
                 "Cannot dump a string containing NUL with --raw-output0");
        st->had_error = true;
        cjq_arena_reset(&st->leaf_arena);
        return false;
    }
    if (CJQ_UNLIKELY(!cjq_val_fmt(&st->out, v, &plan->fmt))) {
        snprintf(st->err_msg, sizeof(st->err_msg), "out of memory");
        st->had_error = true;
        cjq_arena_reset(&st->leaf_arena);
        return false;
    }
    bool truthy = cjq_val_truthy(v);
    cjq_arena_reset(&st->leaf_arena);
    return finish_emitted_value(st, truthy);
}

static bool emit_leaf_value(const cjq_fast_plan_t *plan, const char *p, const char *end,
                            fast_exec_state_t *st, const char **out_val_end) {
    unsigned char c = (unsigned char)*p;

    // Fast path 1: `-r` raw unescaped string — zero-copy memcpy straight to output buffer!
    if (c == '"' && !plan->fmt.use_color) {
        const char *q = fast_scan_str_inline(p + 1, end);
        if (CJQ_LIKELY(q < end && *q == '"') &&
            (plan->fmt.raw_output || CJQ_LIKELY(!fast_str_has_del(p + 1, (size_t)(q - (p + 1)))))) {
            *out_val_end = q + 1;
            const char *src = plan->fmt.raw_output ? (p + 1) : p;
            size_t slen = plan->fmt.raw_output ? (size_t)(q - (p + 1)) : (size_t)((q + 1) - p);
            return fast_out_append_line(st, src, slen, true);
        }
        return emit_leaf_slow(plan, p, end, st, out_val_end);
    }

    // Fast path 2: uncolored primitives (`null`, `true`, `false`, simple integers)
    if (!plan->fmt.use_color) {
        if (c == 'n') {
            const char *ve = match_literal_token(p, end, "null", 4);
            if (CJQ_LIKELY(ve != nullptr)) {
                *out_val_end = ve;
                return fast_out_append_line(st, "null", 4, false);
            }
            return emit_leaf_slow(plan, p, end, st, out_val_end);
        }
        if (c == 't') {
            const char *ve = match_literal_token(p, end, "true", 4);
            if (CJQ_LIKELY(ve != nullptr)) {
                *out_val_end = ve;
                return fast_out_append_line(st, "true", 4, true);
            }
            return emit_leaf_slow(plan, p, end, st, out_val_end);
        }
        if (c == 'f') {
            const char *ve = match_literal_token(p, end, "false", 5);
            if (CJQ_LIKELY(ve != nullptr)) {
                *out_val_end = ve;
                return fast_out_append_line(st, "false", 5, false);
            }
            return emit_leaf_slow(plan, p, end, st, out_val_end);
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            const char *q = p;
            if (*q == '-') {
                q++;
            }
            while (q < end && *q >= '0' && *q <= '9') {
                q++;
            }
            if (q == end || is_json_delim((unsigned char)*q)) {
                int64_t dummy = 0;
                bool is_neg_zero = false;
                if (parse_simple_i64(p, (size_t)(q - p), &dummy, &is_neg_zero) && !is_neg_zero) {
                    *out_val_end = q;
                    return fast_out_append_line(st, p, (size_t)(q - p), true);
                }
            }
            return emit_leaf_slow(plan, p, end, st, out_val_end);
        }
    }

    return emit_leaf_slow(plan, p, end, st, out_val_end);
}

// Ultra-fast zero-rescan leaf emission using pre-validated value tag from object scanner!
CJQ_INLINE bool emit_leaf_tagged(const cjq_fast_plan_t *plan, const char *vs, const char *ve,
                                 uint8_t tag, fast_exec_state_t *st) {
    if (CJQ_LIKELY(!plan->fmt.use_color)) {
        if (CJQ_LIKELY(tag == VTAG_SIMPLE_STR)) {
            if (plan->fmt.raw_output) {
                // VTAG_SIMPLE_STR guarantees no '\\' and no < 0x20 (including NUL for --raw-output0)
                return fast_out_append_line(st, vs + 1, (size_t)(ve - vs - 2), true);
            }
            if (CJQ_LIKELY(!fast_str_has_del(vs + 1, (size_t)(ve - vs - 2)))) {
                return fast_out_append_line(st, vs, (size_t)(ve - vs), true);
            }
        } else if (tag == VTAG_SIMPLE_NUM) {
            return fast_out_append_line(st, vs, (size_t)(ve - vs), true);
        } else if (tag == VTAG_LIT) {
            bool truthy = (*vs == 't');
            return fast_out_append_line(st, vs, (size_t)(ve - vs), truthy);
        }
    }
    const char *dummy = nullptr;
    return emit_leaf_slow(plan, vs, ve, st, &dummy);
}

// Emit a single JSON value inside compact object projection `{"k":<val>,...}` (NO trailing newline).
// Preserves exact jq/cjq formatting: 0x7F DEL escaping, unicode normalization, -S nested sorting.
CJQ_INLINE bool emit_compact_json_val_tagged(const cjq_fast_plan_t *plan, const char *vs,
                                             const char *ve, uint8_t tag, fast_exec_state_t *st) {
    if (CJQ_LIKELY(tag == VTAG_SIMPLE_NUM || tag == VTAG_LIT)) {
        return fast_out_append(st, vs, (size_t)(ve - vs));
    }
    if (CJQ_LIKELY(tag == VTAG_SIMPLE_STR)) {
        if (CJQ_LIKELY(!fast_str_has_del(vs + 1, (size_t)(ve - vs - 2)))) {
            return fast_out_append(st, vs, (size_t)(ve - vs));
        }
    }
    // Slow path: escaped string, 0x7F, exponent/huge number, or nested object/array
    const char *cur = vs;
    cjq_val_t v;
    char perr[256] = {};
    if (cjq_json_parse_one(&st->leaf_arena, &cur, ve, &v, perr, sizeof(perr)) != CJQ_PARSE_OK) {
        snprintf(st->err_msg, sizeof(st->err_msg), "%s", perr[0] ? perr : "invalid JSON");
        st->had_error = true;
        cjq_arena_reset(&st->leaf_arena);
        return false;
    }
    cjq_fmt_opts_t sub_fmt = plan->fmt;
    sub_fmt.raw_output = false; // values inside JSON object are always JSON-encoded!
    bool ok = cjq_val_fmt(&st->out, v, &sub_fmt);
    cjq_arena_reset(&st->leaf_arena);
    if (CJQ_UNLIKELY(!ok)) {
        snprintf(st->err_msg, sizeof(st->err_msg), "out of memory");
        st->had_error = true;
        return false;
    }
    return true;
}

static size_t count_utf8_codepoints(const char *s, size_t len) {
    size_t count = 0;
    for (size_t i = 0; i < len; ++i) {
        if (((unsigned char)s[i] & 0xC0U) != 0x80U) {
            count++;
        }
    }
    return count;
}

static bool emit_length_i64(const cjq_fast_plan_t *plan, int64_t n, fast_exec_state_t *st) {
    if (plan->fmt.use_color) {
        if (CJQ_UNLIKELY(!cjq_val_fmt(&st->out, cjq_int(n), &plan->fmt))) {
            st->had_error = true;
            return false;
        }
    } else {
        if (CJQ_UNLIKELY(!cjq_buf_append_i64(&st->out, n))) {
            st->had_error = true;
            return false;
        }
    }
    return finish_emitted_value(st, true);
}

static bool exec_length_step(const cjq_fast_plan_t *plan, const char *p, const char *end,
                             fast_exec_state_t *st, const char **out_val_end) {
    unsigned char c = (unsigned char)*p;

    // 1. Array: count elements with 64-byte SIMD bitmask scanner (ZERO allocations!)
    if (c == '[') {
        int64_t count = 0;
        const char *arr_end = nullptr;
        if (CJQ_UNLIKELY(!cjq_simd_count_array(p, end, &count, &arr_end))) {
            st->had_error = true;
            return false;
        }
        *out_val_end = arr_end;
        return emit_length_i64(plan, count, st);
    }

    // 2. Object: count unique keys with cjq_simd_skip_value (stack dedup for <= 64 keys)
    if (c == '{') {
        const char *q = cjq_simd_skip_ws(p + 1, end);
        if (CJQ_UNLIKELY(q >= end)) {
            st->had_error = true;
            return false;
        }
        if (*q == '}') {
            *out_val_end = q + 1;
            return emit_length_i64(plan, 0, st);
        }
        struct {
            const char *ptr;
            size_t len;
            uint64_t hash;
        } stack_keys[64];
        size_t nkeys = 0;
        bool need_fallback = false;
        const char *scan = q;
        for (;;) {
            if (CJQ_UNLIKELY(scan >= end || *scan != '"')) {
                st->had_error = true;
                return false;
            }
            const char *ks = scan + 1;
            const char *kq = cjq_simd_scan_str(ks, end);
            if (CJQ_UNLIKELY(kq >= end)) {
                st->had_error = true;
                return false;
            }
            if (CJQ_UNLIKELY(*kq != '"')) {
                need_fallback = true;
                break;
            }
            size_t klen = (size_t)(kq - ks);
            uint64_t kh = cjq_hash_bytes(ks, klen);
            bool dup = false;
            for (size_t i = 0; i < nkeys; ++i) {
                if (stack_keys[i].hash == kh && stack_keys[i].len == klen &&
                    (klen == 0 || memcmp(stack_keys[i].ptr, ks, klen) == 0)) {
                    dup = true;
                    break;
                }
            }
            if (!dup) {
                if (nkeys < 64) {
                    stack_keys[nkeys].ptr = ks;
                    stack_keys[nkeys].len = klen;
                    stack_keys[nkeys].hash = kh;
                    nkeys++;
                } else {
                    need_fallback = true;
                    break;
                }
            }
            scan = cjq_simd_skip_ws(kq + 1, end);
            if (CJQ_UNLIKELY(scan >= end || *scan != ':')) {
                st->had_error = true;
                return false;
            }
            scan = cjq_simd_skip_ws(scan + 1, end);
            if (CJQ_UNLIKELY(scan >= end)) {
                st->had_error = true;
                return false;
            }
            const char *ve = cjq_simd_skip_value(scan, end);
            if (CJQ_UNLIKELY(ve == nullptr)) {
                st->had_error = true;
                return false;
            }
            scan = cjq_simd_skip_ws(ve, end);
            if (CJQ_UNLIKELY(scan >= end)) {
                st->had_error = true;
                return false;
            }
            if (*scan == ',') {
                scan = cjq_simd_skip_ws(scan + 1, end);
                continue;
            }
            if (*scan == '}') {
                *out_val_end = scan + 1;
                return emit_length_i64(plan, (int64_t)nkeys, st);
            }
            st->had_error = true;
            return false;
        }
        if (need_fallback) {
            const char *cur = p;
            cjq_val_t ov;
            char perr[128] = {};
            if (cjq_json_parse_one(&st->leaf_arena, &cur, end, &ov, perr, sizeof(perr)) !=
                    CJQ_PARSE_OK ||
                ov.kind != CJQ_OBJ) {
                st->had_error = true;
                cjq_arena_reset(&st->leaf_arena);
                return false;
            }
            int64_t obj_len = (int64_t)ov.u.obj->len;
            *out_val_end = cur;
            cjq_arena_reset(&st->leaf_arena);
            return emit_length_i64(plan, obj_len, st);
        }
    }

    // 3. null -> 0
    if (c == 'n') {
        const char *ve = match_literal_token(p, end, "null", 4);
        if (CJQ_UNLIKELY(ve == nullptr)) {
            st->had_error = true;
            return false;
        }
        *out_val_end = ve;
        return emit_length_i64(plan, 0, st);
    }

    // 4. String -> UTF-8 codepoint count
    if (c == '"') {
        const char *q = cjq_simd_scan_str(p + 1, end);
        if (CJQ_LIKELY(q < end && *q == '"')) {
            *out_val_end = q + 1;
            size_t cp = count_utf8_codepoints(p + 1, (size_t)(q - (p + 1)));
            return emit_length_i64(plan, (int64_t)cp, st);
        }
        const char *cur = p;
        cjq_val_t sv;
        char perr[128] = {};
        if (cjq_json_parse_one(&st->leaf_arena, &cur, end, &sv, perr, sizeof(perr)) !=
                CJQ_PARSE_OK ||
            sv.kind != CJQ_STR) {
            st->had_error = true;
            cjq_arena_reset(&st->leaf_arena);
            return false;
        }
        size_t cp = count_utf8_codepoints(sv.u.str->ptr, sv.u.str->len);
        *out_val_end = cur;
        cjq_arena_reset(&st->leaf_arena);
        return emit_length_i64(plan, (int64_t)cp, st);
    }

    // 5. Number -> abs(n) in jq
    if (c == '-' || (c >= '0' && c <= '9')) {
        const char *cur = p;
        cjq_val_t nv;
        char perr[128] = {};
        if (cjq_json_parse_one(&st->leaf_arena, &cur, end, &nv, perr, sizeof(perr)) !=
                CJQ_PARSE_OK ||
            !cjq_val_is_num(nv)) {
            st->had_error = true;
            cjq_arena_reset(&st->leaf_arena);
            return false;
        }
        *out_val_end = cur;
        cjq_val_t abs_v;
        if (nv.kind == CJQ_INT) {
            if (nv.u.i64 == INT64_MIN) {
                abs_v = cjq_num(&st->leaf_arena, fabs((double)nv.u.i64));
            } else {
                abs_v = cjq_int(nv.u.i64 < 0 ? -nv.u.i64 : nv.u.i64);
            }
        } else {
            abs_v = cjq_num(&st->leaf_arena, fabs(nv.u.num->d));
        }
        bool ok = cjq_val_fmt(&st->out, abs_v, &plan->fmt);
        cjq_arena_reset(&st->leaf_arena);
        if (!ok) {
            st->had_error = true;
            return false;
        }
        return finish_emitted_value(st, true);
    }

    // Boolean has no length in jq -> runtime error
    snprintf(st->err_msg, sizeof(st->err_msg), "boolean (%s) has no length",
             c == 't' ? "true" : "false");
    st->had_error = true;
    return false;
}

// ============================================================================
// Recursive Single-Pass Step Executor
// ============================================================================

typedef struct {
    const char *key;
    size_t key_len;
    uint64_t key_hash;
    const char *val_s;
    const char *val_e;
} iter_obj_entry_t;

// Fast inline JSON number parser for streaming numeric `add`:
// - Exact int64 fast path (up to 18 digits, no -0)
// - Exact IEEE-754 decimal double fast path (<= 15 significant digits, no exponent)
// - Fallback to cjq_json_parse_one for exponents / high precision
static bool parse_fast_add_num(const char *vs, const char *ve, cjq_arena_t *tmp_arena,
                               bool *out_is_int, int64_t *out_i64, double *out_f64) {
    static const double k_pow10[16] = {
        1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15,
    };
    const char *p = vs;
    if (CJQ_UNLIKELY(p >= ve)) return false;

    bool neg = false;
    if (*p == '-') {
        neg = true;
        p++;
        if (CJQ_UNLIKELY(p >= ve)) return false;
    }

    uint64_t mant = 0;
    uint32_t digits = 0;
    if (*p == '0') {
        p++;
        if (CJQ_UNLIKELY(p < ve && *p >= '0' && *p <= '9')) return false; // leading zero
    } else if (*p >= '1' && *p <= '9') {
        while (p < ve && *p >= '0' && *p <= '9') {
            if (digits < 18) {
                mant = mant * 10ULL + (uint64_t)(*p - '0');
            }
            digits++;
            p++;
        }
    } else {
        return false;
    }

    if (p == ve) {
        if (neg && mant == 0) {
            *out_is_int = false;
            *out_f64 = -0.0;
            return true;
        }
        if (digits <= 18) {
            *out_is_int = true;
            *out_i64 = neg ? -(int64_t)mant : (int64_t)mant;
            return true;
        }
        // > 18 digits: fall back to exact JSON parser
        const char *cur = vs;
        cjq_val_t nv;
        char err[64];
        if (cjq_json_parse_one(tmp_arena, &cur, ve, &nv, err, sizeof(err)) != CJQ_PARSE_OK ||
            cur != ve || !cjq_val_is_num(nv)) {
            cjq_arena_reset(tmp_arena);
            return false;
        }
        if (nv.kind == CJQ_INT) {
            *out_is_int = true;
            *out_i64 = nv.u.i64;
        } else {
            *out_is_int = false;
            *out_f64 = nv.u.num->d;
        }
        cjq_arena_reset(tmp_arena);
        return true;
    }

    if (*p == '.') {
        p++;
        if (CJQ_UNLIKELY(p >= ve || *p < '0' || *p > '9')) return false;
        uint32_t frac_digits = 0;
        uint32_t sig_digits = (mant == 0) ? 0 : digits;
        while (p < ve && *p >= '0' && *p <= '9') {
            uint64_t d = (uint64_t)(*p - '0');
            if (sig_digits > 0 || d != 0) {
                sig_digits++;
            }
            if (sig_digits <= 15 && frac_digits < 15) {
                mant = mant * 10ULL + d;
            }
            frac_digits++;
            p++;
        }
        if (CJQ_LIKELY(p == ve && sig_digits <= 15 && frac_digits <= 15)) {
            double v = (double)mant / k_pow10[frac_digits];
            *out_is_int = false;
            *out_f64 = neg ? -v : v;
            return true;
        }
    }

    // Exponent or > 15 significant digits: use exact JSON number parser
    const char *cur = vs;
    cjq_val_t nv;
    char err[64];
    if (cjq_json_parse_one(tmp_arena, &cur, ve, &nv, err, sizeof(err)) != CJQ_PARSE_OK ||
        cur != ve || !cjq_val_is_num(nv)) {
        cjq_arena_reset(tmp_arena);
        return false;
    }
    if (nv.kind == CJQ_INT) {
        *out_is_int = true;
        *out_i64 = nv.u.i64;
    } else {
        *out_is_int = false;
        *out_f64 = nv.u.num->d;
    }
    cjq_arena_reset(tmp_arena);
    return true;
}

// Evaluate remaining segments (from seg_start) of a select predicate on slice [cur_s, cur_e)
static pred_res_t eval_select_tail(const fast_select_t *sel, uint32_t seg_start, const char *cur_s,
                                   const char *cur_e, cjq_arena_t *tmp_arena) {
    for (uint32_t i = seg_start; i < sel->path_len; ++i) {
        const pred_seg_t *seg = &sel->path[i];
        cur_s = fast_skip_ws_inline(cur_s, cur_e);
        if (CJQ_UNLIKELY(cur_s >= cur_e)) {
            return PRED_RES_ERR;
        }
        if (*cur_s == 'n') {
            if (match_literal_token(cur_s, cur_e, "null", 4) == nullptr) {
                return PRED_RES_ERR;
            }
            cur_s = k_null_lit;
            cur_e = k_null_lit + 4;
            continue;
        }
        if (seg->kind == PRED_SEG_FIELD) {
            if (*cur_s != '{') {
                return seg->optional ? PRED_RES_FALSE : PRED_RES_ERR;
            }
            bool found = false;
            const char *vs = nullptr;
            const char *ve = nullptr;
            const char *obj_end = nullptr;
            if (!find_obj_field(cur_s, cur_e, seg->key, seg->key_len, tmp_arena, &vs, &ve, &found,
                                &obj_end)) {
                return PRED_RES_ERR;
            }
            cur_s = found ? vs : k_null_lit;
            cur_e = found ? ve : k_null_lit + 4;
        } else {
            if (*cur_s != '[') {
                return seg->optional ? PRED_RES_FALSE : PRED_RES_ERR;
            }
            bool found = false;
            const char *es = nullptr;
            const char *ee = nullptr;
            const char *arr_end = nullptr;
            if (!find_arr_elem(cur_s, cur_e, seg->index, &es, &ee, &found, &arr_end)) {
                return PRED_RES_ERR;
            }
            cur_s = found ? es : k_null_lit;
            cur_e = found ? ee : k_null_lit + 4;
        }
    }
    return compare_slice_to_lit(cur_s, cur_e, sel, tmp_arena);
}

typedef struct {
    const fast_step_t *subs;
    uint32_t sub_count;
    bool fuse_sf;
    fast_exec_state_t *st;
    bool has_val;
    bool is_double;
    int64_t sum_i64;
    double sum_f64;
} map_add_acc_t;

static bool map_add_process_elem(map_add_acc_t *acc, const char *q, const char *end,
                                 const char **out_elem_end) {
    if (CJQ_UNLIKELY(q >= end)) {
        return false;
    }
    const fast_step_t *subs = acc->subs;
    uint32_t sub_count = acc->sub_count;
    fast_exec_state_t *st = acc->st;
    const char *cur_s = q;
    const char *cur_e = nullptr;
    const char *elem_end = nullptr;
    uint32_t si = 0;
    bool keep = true;

    if (acc->fuse_sf && *q == '{') {
        const fast_select_t *sel = &subs[0].u.sel;
        const char *k0 = sel->path[0].key;
        size_t k0_len = sel->path[0].key_len;
        const char *k1 = subs[1].u.field.key;
        size_t k1_len = subs[1].u.field.key_len;
        const char *v0s = nullptr, *v0e = nullptr, *v1s = nullptr, *v1e = nullptr;
        bool f0 = false, f1 = false;
        if (CJQ_UNLIKELY(!find_two_obj_fields(q, end, k0, k0_len, k1, k1_len, &st->leaf_arena, &v0s,
                                              &v0e, &f0, &v1s, &v1e, &f1, &elem_end))) {
            return false;
        }
        const char *p0s = f0 ? v0s : k_null_lit;
        const char *p0e = f0 ? v0e : k_null_lit + 4;
        pred_res_t pr = (sel->path_len == 1)
                            ? compare_slice_to_lit(p0s, p0e, sel, &st->leaf_arena)
                            : eval_select_tail(sel, 1, p0s, p0e, &st->leaf_arena);
        if (CJQ_UNLIKELY(pr == PRED_RES_ERR)) {
            return false;
        }
        if (pr == PRED_RES_FALSE) {
            keep = false;
        } else {
            cur_s = f1 ? v1s : k_null_lit;
            cur_e = f1 ? v1e : k_null_lit + 4;
            si = 2;
        }
    } else if (sub_count > 0 && subs[0].kind == FAST_STEP_FIELD && *q == '{') {
        const char *vs = nullptr, *ve = nullptr;
        bool found = false;
        if (CJQ_UNLIKELY(!find_obj_field(q, end, subs[0].u.field.key, subs[0].u.field.key_len,
                                         &st->leaf_arena, &vs, &ve, &found, &elem_end))) {
            return false;
        }
        cur_s = found ? vs : k_null_lit;
        cur_e = found ? ve : k_null_lit + 4;
        si = 1;
    } else if (sub_count > 0 && subs[0].kind == FAST_STEP_SELECT) {
        pred_res_t pr = eval_select_step(&subs[0].u.sel, q, end, &st->leaf_arena, &elem_end);
        if (CJQ_UNLIKELY(pr == PRED_RES_ERR)) {
            return false;
        }
        if (pr == PRED_RES_FALSE) {
            keep = false;
        } else {
            cur_s = q;
            cur_e = elem_end;
            si = 1;
        }
    } else {
        elem_end = fast_skip_value_inline(q, end);
        if (CJQ_UNLIKELY(elem_end == nullptr)) {
            return false;
        }
        cur_s = q;
        cur_e = elem_end;
        si = 0;
    }

    if (out_elem_end != nullptr) {
        *out_elem_end = elem_end;
    }

    while (keep && si < sub_count) {
        const fast_step_t *ss = &subs[si++];
        cur_s = fast_skip_ws_inline(cur_s, cur_e);
        if (CJQ_UNLIKELY(cur_s >= cur_e)) {
            return false;
        }
        if (ss->kind == FAST_STEP_FIELD) {
            if (*cur_s == 'n') {
                if (match_literal_token(cur_s, cur_e, "null", 4) == nullptr) return false;
                cur_s = k_null_lit;
                cur_e = k_null_lit + 4;
            } else if (*cur_s == '{') {
                const char *vs = nullptr, *ve = nullptr, *oe = nullptr;
                bool found = false;
                if (CJQ_UNLIKELY(!find_obj_field(cur_s, cur_e, ss->u.field.key, ss->u.field.key_len,
                                                 &st->leaf_arena, &vs, &ve, &found, &oe))) {
                    return false;
                }
                cur_s = found ? vs : k_null_lit;
                cur_e = found ? ve : k_null_lit + 4;
            } else if (ss->optional) {
                keep = false;
            } else {
                return false;
            }
        } else if (ss->kind == FAST_STEP_INDEX) {
            if (*cur_s == 'n') {
                if (match_literal_token(cur_s, cur_e, "null", 4) == nullptr) return false;
                cur_s = k_null_lit;
                cur_e = k_null_lit + 4;
            } else if (*cur_s == '[') {
                const char *es = nullptr, *ee = nullptr, *ae = nullptr;
                bool found = false;
                if (CJQ_UNLIKELY(!find_arr_elem(cur_s, cur_e, ss->u.idx.index, &es, &ee, &found,
                                                &ae))) {
                    return false;
                }
                cur_s = found ? es : k_null_lit;
                cur_e = found ? ee : k_null_lit + 4;
            } else if (ss->optional) {
                keep = false;
            } else {
                return false;
            }
        } else if (ss->kind == FAST_STEP_SELECT) {
            const char *ve = nullptr;
            pred_res_t pr = eval_select_step(&ss->u.sel, cur_s, cur_e, &st->leaf_arena, &ve);
            if (CJQ_UNLIKELY(pr == PRED_RES_ERR)) return false;
            if (pr == PRED_RES_FALSE) keep = false;
        }
    }

    if (keep) {
        cur_s = fast_skip_ws_inline(cur_s, cur_e);
        if (CJQ_UNLIKELY(cur_s >= cur_e)) return false;
        unsigned char vc = (unsigned char)*cur_s;
        if (vc == 'n') {
            if (CJQ_UNLIKELY(match_literal_token(cur_s, cur_e, "null", 4) == nullptr)) return false;
        } else if ((vc >= '0' && vc <= '9') || vc == '-') {
            const char *ne = cur_e;
            while (ne > cur_s && ((unsigned char)ne[-1] <= ' ')) ne--;
            bool is_int = false;
            int64_t iv = 0;
            double dv = 0.0;
            if (CJQ_UNLIKELY(
                    !parse_fast_add_num(cur_s, ne, &st->leaf_arena, &is_int, &iv, &dv))) {
                return false;
            }
            if (is_int) {
                if (!acc->has_val) {
                    acc->sum_i64 = iv;
                    acc->has_val = true;
                } else if (!acc->is_double) {
                    int64_t nxt = 0;
                    if (CJQ_UNLIKELY(ckd_add(&nxt, acc->sum_i64, iv))) {
                        acc->is_double = true;
                        acc->sum_f64 = (double)acc->sum_i64 + (double)iv;
                    } else {
                        acc->sum_i64 = nxt;
                    }
                } else {
                    acc->sum_f64 += (double)iv;
                }
            } else {
                if (!acc->has_val) {
                    acc->is_double = true;
                    acc->sum_f64 = dv;
                    acc->has_val = true;
                } else if (!acc->is_double) {
                    acc->is_double = true;
                    acc->sum_f64 = (double)acc->sum_i64 + dv;
                } else {
                    acc->sum_f64 += dv;
                }
            }
        } else {
            return false;
        }
    }
    return true;
}

static bool map_add_candidate_cb(const char *elem_s, const char *elem_e, void *udata) {
    map_add_acc_t *acc = (map_add_acc_t *)udata;
    const char *parsed_end = nullptr;
    if (!map_add_process_elem(acc, elem_s, elem_e, &parsed_end)) {
        return false;
    }
    return parsed_end == elem_e;
}

// Streaming zero-DOM numeric `add` over a JSON array:
//   add, map(<fast>) | add, [.[] | <fast>] | add
// Bails out cleanly (returns false before flushing) on non-array input, non-numeric values,
// or malformed JSON so the general DOM VM handles string/array/object concat & exact errors.
static bool exec_map_add_step(const cjq_fast_plan_t *plan, const fast_step_t *step, const char *p,
                              const char *end, fast_exec_state_t *st, const char **out_val_end) {
    if (CJQ_UNLIKELY(*p != '[')) {
        st->had_error = true;
        return false;
    }

    map_add_acc_t acc = {
        .subs = step->u.map_add.sub_steps,
        .sub_count = step->u.map_add.sub_count,
        .fuse_sf = step->u.map_add.fuse_select_field,
        .st = st,
        .has_val = false,
        .is_double = false,
        .sum_i64 = 0,
        .sum_f64 = 0.0,
    };

    // Ultra-fast 64-byte SIMD pre-filter for large arrays with `select(.field == "simple_lit")`:
    // skips 90%+ non-matching objects at >6 GB/s via NEON+PMULL without parsing their fields!
    bool simd_done = false;
    if ((size_t)(end - p) >= 1024 && acc.sub_count >= 1 &&
        acc.subs[0].kind == FAST_STEP_SELECT && acc.subs[0].u.sel.op == PRED_OP_EQ &&
        acc.subs[0].u.sel.lit_kind == PRED_LIT_STR && acc.subs[0].u.sel.lit_str_len > 0 &&
        acc.subs[0].u.sel.lit_str_len <= 60 && acc.subs[0].u.sel.path_len >= 1 &&
        acc.subs[0].u.sel.path[0].kind == PRED_SEG_FIELD) {
        const char *ls = acc.subs[0].u.sel.lit_str;
        size_t ll = acc.subs[0].u.sel.lit_str_len;
        bool simple_lit = true;
        for (size_t i = 0; i < ll; ++i) {
            unsigned char c = (unsigned char)ls[i];
            if (c < 0x20u || c == '"' || c == '\\') {
                simple_lit = false;
                break;
            }
        }
        if (simple_lit) {
            char needle[64];
            needle[0] = '"';
            memcpy(needle + 1, ls, ll);
            needle[ll + 1] = '"';
            const char *arr_end = nullptr;
            if (cjq_simd_filter_array_objs(p, end, needle, ll + 2, map_add_candidate_cb, &acc,
                                           &arr_end)) {
                *out_val_end = arr_end;
                simd_done = true;
            } else {
                // Reset accumulator and fall through to standard per-element loop (handles non-object elements)
                acc.has_val = false;
                acc.is_double = false;
                acc.sum_i64 = 0;
                acc.sum_f64 = 0.0;
            }
        }
    }

    if (!simd_done) {
        const char *q = fast_skip_ws_inline(p + 1, end);
        if (CJQ_UNLIKELY(q >= end)) {
            st->had_error = true;
            return false;
        }
        if (*q == ']') {
            *out_val_end = q + 1;
        } else {
            for (;;) {
                const char *elem_end = nullptr;
                if (CJQ_UNLIKELY(!map_add_process_elem(&acc, q, end, &elem_end))) {
                    st->had_error = true;
                    return false;
                }
                q = fast_skip_ws_inline(elem_end, end);
                if (CJQ_UNLIKELY(q >= end)) {
                    st->had_error = true;
                    return false;
                }
                if (*q == ',') {
                    q = fast_skip_ws_inline(q + 1, end);
                    if (CJQ_UNLIKELY(q >= end)) {
                        snprintf(st->err_msg, sizeof(st->err_msg), "unterminated JSON array");
                        st->had_error = true;
                        return false;
                    }
                    continue;
                }
                if (*q == ']') {
                    *out_val_end = q + 1;
                    break;
                }
                st->had_error = true;
                return false;
            }
        }
    }

    if (!acc.has_val) {
        if (plan->fmt.use_color) {
            if (!cjq_val_fmt(&st->out, cjq_null(), &plan->fmt)) {
                st->had_error = true;
                return false;
            }
        } else if (!cjq_buf_append(&st->out, "null", 4)) {
            st->had_error = true;
            return false;
        }
        return finish_emitted_value(st, false);
    }
    if (!acc.is_double) {
        return emit_length_i64(plan, acc.sum_i64, st);
    }
    if (plan->fmt.use_color) {
        cjq_val_t nv = cjq_num(&st->leaf_arena, acc.sum_f64);
        bool ok = cjq_val_fmt(&st->out, nv, &plan->fmt);
        cjq_arena_reset(&st->leaf_arena);
        if (!ok) {
            st->had_error = true;
            return false;
        }
    } else if (!cjq_buf_append_double(&st->out, acc.sum_f64)) {
        st->had_error = true;
        return false;
    }
    return finish_emitted_value(st, true);
}

// Navigate remaining path segments [seg_start..seg_count-1] on slice [cur_s, cur_e).
// Returns 0 on value resolved (updating *out_vs, *out_ve, *out_tag),
//         1 on optional non-container miss (only used when caller allows skip),
//        -1 on error (malformed JSON or non-optional type error).
static int resolve_path_tail(const pred_seg_t *segs, uint32_t seg_start, uint32_t seg_count,
                             const char *cur_s, const char *cur_e, uint8_t cur_tag,
                             cjq_arena_t *tmp_arena, const char **out_vs, const char **out_ve,
                             uint8_t *out_tag) {
    uint8_t tag = cur_tag;
    for (uint32_t i = seg_start; i < seg_count; ++i) {
        const pred_seg_t *seg = &segs[i];
        cur_s = fast_skip_ws_inline(cur_s, cur_e);
        if (CJQ_UNLIKELY(cur_s >= cur_e)) {
            return -1;
        }
        if (*cur_s == 'n') {
            if (match_literal_token(cur_s, cur_e, "null", 4) == nullptr) {
                return -1;
            }
            cur_s = k_null_lit;
            cur_e = k_null_lit + 4;
            tag = VTAG_LIT;
            continue;
        }
        if (seg->kind == PRED_SEG_FIELD) {
            if (*cur_s != '{') {
                return seg->optional ? 1 : -1;
            }
            bool found = false;
            const char *vs = nullptr;
            const char *ve = nullptr;
            const char *oe = nullptr;
            uint8_t ntag = VTAG_OTHER;
            if (CJQ_UNLIKELY(!find_obj_field_tagged(cur_s, cur_e, seg->key, seg->key_len,
                                                    seg->key_simple, tmp_arena, &vs, &ve, &ntag,
                                                    &found, &oe))) {
                return -1;
            }
            if (found) {
                cur_s = vs;
                cur_e = ve;
                tag = ntag;
            } else {
                cur_s = k_null_lit;
                cur_e = k_null_lit + 4;
                tag = VTAG_LIT;
            }
        } else {
            if (*cur_s != '[') {
                return seg->optional ? 1 : -1;
            }
            bool found = false;
            const char *es = nullptr;
            const char *ee = nullptr;
            const char *ae = nullptr;
            if (CJQ_UNLIKELY(!find_arr_elem(cur_s, cur_e, seg->index, &es, &ee, &found, &ae))) {
                return -1;
            }
            if (found) {
                cur_s = es;
                cur_e = ee;
                tag = VTAG_OTHER;
            } else {
                cur_s = k_null_lit;
                cur_e = k_null_lit + 4;
                tag = VTAG_LIT;
            }
        }
    }
    *out_vs = cur_s;
    *out_ve = cur_e;
    *out_tag = tag;
    return 0;
}

static bool emit_proj_from_slots(const cjq_fast_plan_t *plan, const fast_obj_proj_t *proj,
                                 const int8_t *slot_map, const char *obj_s, const char *obj_e,
                                 const char *const *slot_vs, const char *const *slot_ve,
                                 const uint8_t *slot_tags, uint32_t found_mask, bool is_null_input,
                                 fast_exec_state_t *st) {
    uint32_t n = proj->field_count;
    if (CJQ_UNLIKELY(n == 0)) {
        return fast_out_append_line(st, "{}", 2, true);
    }

    size_t saved_len = st->out.len;
    for (uint32_t i = 0; i < n; ++i) {
        const fast_proj_field_t *f = &proj->fields[i];
        if (CJQ_UNLIKELY(!fast_out_append(st, f->prefix, f->prefix_len))) {
            return false;
        }
        if (f->kind == PROJ_VAL_LIT) {
            if (CJQ_UNLIKELY(!fast_out_append(st, f->u.lit.json, f->u.lit.json_len))) {
                return false;
            }
            continue;
        }
        if (f->kind == PROJ_VAL_PRED) {
            const fast_select_t *sel = &f->u.pred;
            pred_res_t pr;
            int8_t s = slot_map != nullptr ? slot_map[i] : f->watch_slot;
            if (is_null_input) {
                pr = compare_slice_to_lit(k_null_lit, k_null_lit + 4, sel, &st->leaf_arena);
            } else if (s >= 0) {
                bool found = (found_mask & (1u << (unsigned)s)) != 0;
                const char *rs = found ? slot_vs[s] : k_null_lit;
                const char *re = found ? slot_ve[s] : k_null_lit + 4;
                pr = (sel->path_len == 1)
                         ? compare_slice_to_lit(rs, re, sel, &st->leaf_arena)
                         : eval_select_tail(sel, 1, rs, re, &st->leaf_arena);
            } else {
                const char *dummy = nullptr;
                pr = eval_select_step(sel, obj_s, obj_e, &st->leaf_arena, &dummy);
            }
            if (CJQ_UNLIKELY(pr == PRED_RES_ERR)) {
                st->out.len = saved_len;
                st->had_error = true;
                return false;
            }
            if (pr == PRED_RES_TRUE) {
                if (CJQ_UNLIKELY(!fast_out_append(st, "true", 4))) return false;
            } else {
                if (CJQ_UNLIKELY(!fast_out_append(st, "false", 5))) return false;
            }
            continue;
        }

        // PROJ_VAL_PATH
        const char *vs = k_null_lit;
        const char *ve = k_null_lit + 4;
        uint8_t vtag = VTAG_LIT;
        if (!is_null_input) {
            if (f->u.path.seg_count == 0) {
                vs = obj_s;
                ve = obj_e;
                vtag = VTAG_OTHER;
            } else {
                int8_t s = slot_map != nullptr ? slot_map[i] : f->watch_slot;
                if (s >= 0) {
                    bool found = (found_mask & (1u << (unsigned)s)) != 0;
                    if (found) {
                        vs = slot_vs[s];
                        ve = slot_ve[s];
                        vtag = slot_tags[s];
                    }
                    if (f->u.path.seg_count > 1) {
                        int rr = resolve_path_tail(f->u.path.segs, 1, f->u.path.seg_count, vs, ve,
                                                   vtag, &st->leaf_arena, &vs, &ve, &vtag);
                        if (CJQ_UNLIKELY(rr != 0)) {
                            st->out.len = saved_len;
                            if (rr > 0) {
                                // Optional field produced empty -> jq produces no object for this input
                                return true;
                            }
                            st->had_error = true;
                            return false;
                        }
                    }
                } else {
                    int rr = resolve_path_tail(f->u.path.segs, 0, f->u.path.seg_count, obj_s, obj_e,
                                               VTAG_OTHER, &st->leaf_arena, &vs, &ve, &vtag);
                    if (CJQ_UNLIKELY(rr != 0)) {
                        st->out.len = saved_len;
                        if (rr > 0) {
                            return true;
                        }
                        st->had_error = true;
                        return false;
                    }
                }
            }
        }
        if (CJQ_UNLIKELY(!emit_compact_json_val_tagged(plan, vs, ve, vtag, st))) {
            st->out.len = saved_len;
            return false;
        }
    }

    if (CJQ_UNLIKELY(!fast_out_ch(st, '}'))) {
        return false;
    }
    return finish_emitted_value(st, true);
}

static bool exec_obj_proj_step(const cjq_fast_plan_t *plan, const fast_obj_proj_t *proj,
                               const char *p, const char *end, fast_exec_state_t *st,
                               const char **out_val_end) {
    unsigned char c = (unsigned char)*p;
    if (CJQ_LIKELY(c == '{')) {
        const char *slot_vs[CJQ_FAST_MAX_WATCH];
        const char *slot_ve[CJQ_FAST_MAX_WATCH];
        uint8_t slot_tags[CJQ_FAST_MAX_WATCH];
        uint32_t found_mask = 0;
        const char *obj_end = nullptr;
        if (proj->watch.count > 0) {
            if (CJQ_UNLIKELY(!find_multi_obj_fields(p, end, &proj->watch, &st->leaf_arena, slot_vs,
                                                    slot_ve, slot_tags, &found_mask, &obj_end))) {
                snprintf(st->err_msg, sizeof(st->err_msg), "invalid JSON object");
                st->had_error = true;
                return false;
            }
        } else {
            obj_end = fast_skip_value_inline(p, end);
            if (CJQ_UNLIKELY(obj_end == nullptr)) {
                snprintf(st->err_msg, sizeof(st->err_msg), "invalid JSON object");
                st->had_error = true;
                return false;
            }
        }
        *out_val_end = obj_end;
        return emit_proj_from_slots(plan, proj, nullptr, p, obj_end, slot_vs, slot_ve, slot_tags,
                                    found_mask, false, st);
    }
    if (c == 'n') {
        const char *ve = match_literal_token(p, end, "null", 4);
        if (CJQ_UNLIKELY(ve == nullptr)) {
            snprintf(st->err_msg, sizeof(st->err_msg), "invalid JSON literal");
            st->had_error = true;
            return false;
        }
        *out_val_end = ve;
        return emit_proj_from_slots(plan, proj, nullptr, p, ve, nullptr, nullptr, nullptr, 0, true,
                                    st);
    }
    // Non-object / non-null input
    const char *ve = fast_skip_value_inline(p, end);
    if (CJQ_UNLIKELY(ve == nullptr)) {
        snprintf(st->err_msg, sizeof(st->err_msg), "invalid JSON");
        st->had_error = true;
        return false;
    }
    *out_val_end = ve;
    if (proj->needs_obj_root) {
        snprintf(st->err_msg, sizeof(st->err_msg), "Cannot index non-object with string");
        st->had_error = true;
        return false;
    }
    return emit_proj_from_slots(plan, proj, nullptr, p, ve, nullptr, nullptr, nullptr, 0, false,
                                st);
}

static bool exec_fast_step(const cjq_fast_plan_t *plan, uint32_t step_idx, const char *p,
                           const char *end, fast_exec_state_t *st, const char **out_val_end);

// Single-pass fused executor for hot root / post-ITER object patterns:
//   - FUSE_FIELD1:       .k0
//   - FUSE_FIELD2:       .k0.k1  (on-the-fly nested extraction!)
//   - FUSE_SELECT_FIELD: select(...) | .k0 [.k1 ...]
//   - FUSE_SELECT_PROJ:  [select(...) |] {k1, k2: .a.b, ...}
static bool exec_fused_obj(const cjq_fast_plan_t *plan, const fast_fused_t *fuse, const char *p,
                           const char *end, fast_exec_state_t *st, const char **out_val_end) {
    if (CJQ_UNLIKELY(p >= end || *p != '{')) {
        return exec_fast_step(plan, fuse->start_step, p, end, st, out_val_end);
    }

    switch (fuse->kind) {
    case FUSE_FIELD1: {
        const fast_step_t *s0 = &plan->steps[fuse->start_step];
        const char *vs = nullptr;
        const char *ve = nullptr;
        uint8_t vtag = VTAG_OTHER;
        bool found = false;
        const char *obj_end = nullptr;
        if (CJQ_UNLIKELY(!find_obj_field_tagged(p, end, s0->u.field.key, s0->u.field.key_len,
                                                s0->u.field.key_simple, &st->leaf_arena, &vs, &ve,
                                                &vtag, &found, &obj_end))) {
            snprintf(st->err_msg, sizeof(st->err_msg), "invalid JSON object");
            st->had_error = true;
            return false;
        }
        *out_val_end = obj_end;
        if (CJQ_LIKELY(found)) {
            return emit_leaf_tagged(plan, vs, ve, vtag, st);
        }
        return emit_leaf_tagged(plan, k_null_lit, k_null_lit + 4, VTAG_LIT, st);
    }

    case FUSE_FIELD2: {
        const fast_step_t *s0 = &plan->steps[fuse->start_step];
        const fast_step_t *s1 = &plan->steps[fuse->start_step + 1];
        const char *vs = nullptr;
        const char *ve = nullptr;
        uint8_t vtag = VTAG_OTHER;
        int state = 1;
        const char *obj_end = nullptr;
        if (CJQ_UNLIKELY(!find_nested_obj_field(p, end, s0->u.field.key, s0->u.field.key_len,
                                                s0->u.field.key_simple, s1->u.field.key,
                                                s1->u.field.key_len, s1->u.field.key_simple,
                                                &st->leaf_arena, &vs, &ve, &vtag, &state,
                                                &obj_end))) {
            snprintf(st->err_msg, sizeof(st->err_msg), "invalid JSON object");
            st->had_error = true;
            return false;
        }
        *out_val_end = obj_end;
        if (CJQ_UNLIKELY(state == 2)) {
            if (s1->optional) {
                return true;
            }
            snprintf(st->err_msg, sizeof(st->err_msg),
                     "Cannot index non-object with string \"%.*s\"", (int)s1->u.field.key_len,
                     s1->u.field.key);
            st->had_error = true;
            return false;
        }
        return emit_leaf_tagged(plan, vs, ve, vtag, st);
    }

    case FUSE_SELECT_FIELD: {
#if defined(__aarch64__) || defined(_M_ARM64)
        // Two-stage on-demand SIMD64 predicate filter: scan ONLY for preds[0]'s root key at >2 GB/s,
        // skipping 70-90% non-matching lines before ever touching the output field!
        if (CJQ_LIKELY(fuse->pred_count == 1 && (size_t)(end - p) >= 64)) {
            const fast_select_t *sel0 = fuse->preds[0];
            const pred_seg_t *ps0 = &sel0->path[0];
            if (CJQ_LIKELY(ps0->key_simple && ps0->key_len > 0)) {
                const char *pvs = nullptr;
                const char *pve = nullptr;
                uint8_t ptag = VTAG_OTHER;
                bool pfound = false;
                const char *obj_end = nullptr;
                if (CJQ_LIKELY(fast_simd64_find_one_field(p, end, ps0->key, ps0->key_len, &pvs,
                                                          &pve, &ptag, &pfound, &obj_end))) {
                    *out_val_end = obj_end;
                    const char *cs = pfound ? pvs : k_null_lit;
                    const char *ce = pfound ? pve : k_null_lit + 4;
                    pred_res_t pr = (sel0->path_len == 1)
                                        ? compare_slice_to_lit(cs, ce, sel0, &st->leaf_arena)
                                        : eval_select_tail(sel0, 1, cs, ce, &st->leaf_arena);
                    if (CJQ_UNLIKELY(pr == PRED_RES_ERR)) {
                        snprintf(st->err_msg, sizeof(st->err_msg),
                                 "invalid value in select predicate");
                        st->had_error = true;
                        return false;
                    }
                    if (pr == PRED_RES_FALSE) {
                        return true;
                    }
                    // Matched! Object [p, obj_end) is already hot in L1d cache.
                    const fast_step_t *ofs = &plan->steps[fuse->tail_step_start - 1];
                    const char *ovs = nullptr;
                    const char *ove = nullptr;
                    uint8_t otag = VTAG_OTHER;
                    bool ofound = false;
                    if (fuse->out_watch_slot == fuse->pred_watch_slot[0]) {
                        ofound = pfound;
                        ovs = pvs;
                        ove = pve;
                        otag = ptag;
                    } else if (fuse->tail_step_start + 1 == plan->step_count &&
                               plan->steps[fuse->tail_step_start].kind == FAST_STEP_FIELD) {
                        // Direct `.k0.k1` extraction on the matching object!
                        const fast_step_t *ts = &plan->steps[fuse->tail_step_start];
                        const char *nvs = nullptr, *nve = nullptr, *noe = nullptr;
                        uint8_t ntag = VTAG_OTHER;
                        int state = 1;
                        if (CJQ_UNLIKELY(!find_nested_obj_field(
                                p, end, ofs->u.field.key, ofs->u.field.key_len,
                                ofs->u.field.key_simple, ts->u.field.key, ts->u.field.key_len,
                                ts->u.field.key_simple, &st->leaf_arena, &nvs, &nve, &ntag, &state,
                                &noe))) {
                            snprintf(st->err_msg, sizeof(st->err_msg), "invalid JSON object");
                            st->had_error = true;
                            return false;
                        }
                        if (CJQ_UNLIKELY(state == 2)) {
                            if (ts->optional) return true;
                            snprintf(st->err_msg, sizeof(st->err_msg),
                                     "Cannot index non-object with string \"%.*s\"",
                                     (int)ts->u.field.key_len, ts->u.field.key);
                            st->had_error = true;
                            return false;
                        }
                        return emit_leaf_tagged(plan, nvs, nve, ntag, st);
                    } else {
                        const char *oend = nullptr;
                        if (CJQ_UNLIKELY(!find_obj_field_tagged(
                                p, obj_end, ofs->u.field.key, ofs->u.field.key_len,
                                ofs->u.field.key_simple, &st->leaf_arena, &ovs, &ove, &otag,
                                &ofound, &oend))) {
                            snprintf(st->err_msg, sizeof(st->err_msg), "invalid JSON object");
                            st->had_error = true;
                            return false;
                        }
                    }
                    if (!ofound) {
                        ovs = k_null_lit;
                        ove = k_null_lit + 4;
                        otag = VTAG_LIT;
                    }
                    if (fuse->tail_step_start == plan->step_count) {
                        return emit_leaf_tagged(plan, ovs, ove, otag, st);
                    }
                    const char *dummy_end = nullptr;
                    return exec_fast_step(plan, fuse->tail_step_start, ovs, ove, st, &dummy_end);
                }
            }
        }
#endif
        const char *slot_vs[CJQ_FAST_MAX_WATCH];
        const char *slot_ve[CJQ_FAST_MAX_WATCH];
        uint8_t slot_tags[CJQ_FAST_MAX_WATCH];
        uint32_t found_mask = 0;
        const char *obj_end = nullptr;
        if (CJQ_UNLIKELY(!find_multi_obj_fields(p, end, &fuse->watch, &st->leaf_arena, slot_vs,
                                                slot_ve, slot_tags, &found_mask, &obj_end))) {
            snprintf(st->err_msg, sizeof(st->err_msg), "invalid JSON object");
            st->had_error = true;
            return false;
        }
        *out_val_end = obj_end;

        // Evaluate all fused select predicates first (skip immediately on false!)
        for (uint32_t i = 0; i < fuse->pred_count; ++i) {
            int8_t ps = fuse->pred_watch_slot[i];
            bool pfound = (found_mask & (1u << (unsigned)ps)) != 0;
            const char *pvs = pfound ? slot_vs[ps] : k_null_lit;
            const char *pve = pfound ? slot_ve[ps] : k_null_lit + 4;
            const fast_select_t *sel = fuse->preds[i];
            pred_res_t pr = (sel->path_len == 1)
                                ? compare_slice_to_lit(pvs, pve, sel, &st->leaf_arena)
                                : eval_select_tail(sel, 1, pvs, pve, &st->leaf_arena);
            if (CJQ_UNLIKELY(pr == PRED_RES_ERR)) {
                snprintf(st->err_msg, sizeof(st->err_msg), "invalid value in select predicate");
                st->had_error = true;
                return false;
            }
            if (pr == PRED_RES_FALSE) {
                return true;
            }
        }

        int8_t os = fuse->out_watch_slot;
        bool ofound = (found_mask & (1u << (unsigned)os)) != 0;
        const char *ovs = ofound ? slot_vs[os] : k_null_lit;
        const char *ove = ofound ? slot_ve[os] : k_null_lit + 4;
        uint8_t otag = ofound ? slot_tags[os] : VTAG_LIT;

        if (fuse->tail_step_start == plan->step_count) {
            return emit_leaf_tagged(plan, ovs, ove, otag, st);
        }
        // Fast path for 1 remaining FIELD step (e.g. `select(.status == 500) | .user.name`)
        if (fuse->tail_step_start + 1 == plan->step_count &&
            plan->steps[fuse->tail_step_start].kind == FAST_STEP_FIELD) {
            const fast_step_t *ts = &plan->steps[fuse->tail_step_start];
            if (CJQ_LIKELY(*ovs == '{')) {
                const char *nvs = nullptr;
                const char *nve = nullptr;
                uint8_t ntag = VTAG_OTHER;
                bool nfound = false;
                const char *noe = nullptr;
                if (CJQ_UNLIKELY(!find_obj_field_tagged(ovs, ove, ts->u.field.key,
                                                        ts->u.field.key_len, ts->u.field.key_simple,
                                                        &st->leaf_arena, &nvs, &nve, &ntag, &nfound,
                                                        &noe))) {
                    snprintf(st->err_msg, sizeof(st->err_msg), "invalid JSON object");
                    st->had_error = true;
                    return false;
                }
                return nfound ? emit_leaf_tagged(plan, nvs, nve, ntag, st)
                              : emit_leaf_tagged(plan, k_null_lit, k_null_lit + 4, VTAG_LIT, st);
            }
        }
        const char *dummy_end = nullptr;
        return exec_fast_step(plan, fuse->tail_step_start, ovs, ove, st, &dummy_end);
    }

    case FUSE_SELECT_PROJ: {
#if defined(__aarch64__) || defined(_M_ARM64)
        // Two-stage on-demand SIMD64 predicate filter for `select(.status >= 400) | {id, level, ms}`:
        // Stage 1 blasts through 70-90% non-matching lines checking ONLY preds[0] at >2 GB/s;
        // Stage 2 extracts projected fields from the L1-hot object ONLY when predicate passes!
        if (CJQ_LIKELY(fuse->pred_count == 1 && (size_t)(end - p) >= 64)) {
            const fast_select_t *sel0 = fuse->preds[0];
            const pred_seg_t *ps0 = &sel0->path[0];
            if (CJQ_LIKELY(ps0->key_simple && ps0->key_len > 0)) {
                const char *pvs = nullptr;
                const char *pve = nullptr;
                uint8_t ptag = VTAG_OTHER;
                bool pfound = false;
                const char *obj_end = nullptr;
                if (CJQ_LIKELY(fast_simd64_find_one_field(p, end, ps0->key, ps0->key_len, &pvs,
                                                          &pve, &ptag, &pfound, &obj_end))) {
                    *out_val_end = obj_end;
                    const char *cs = pfound ? pvs : k_null_lit;
                    const char *ce = pfound ? pve : k_null_lit + 4;
                    pred_res_t pr = (sel0->path_len == 1)
                                        ? compare_slice_to_lit(cs, ce, sel0, &st->leaf_arena)
                                        : eval_select_tail(sel0, 1, cs, ce, &st->leaf_arena);
                    if (CJQ_UNLIKELY(pr == PRED_RES_ERR)) {
                        snprintf(st->err_msg, sizeof(st->err_msg),
                                 "invalid value in select predicate");
                        st->had_error = true;
                        return false;
                    }
                    if (pr == PRED_RES_FALSE) {
                        return true;
                    }
                    // Passed predicate! Extract ONLY projected fields from L1-hot [p, obj_end).
                    const char *slot_vs[CJQ_FAST_MAX_WATCH];
                    const char *slot_ve[CJQ_FAST_MAX_WATCH];
                    uint8_t slot_tags[CJQ_FAST_MAX_WATCH];
                    uint32_t found_mask = 0;
                    const char *pe = nullptr;
                    if (fuse->proj->watch.count > 0) {
                        if (CJQ_UNLIKELY(!find_multi_obj_fields(p, end, &fuse->proj->watch,
                                                                &st->leaf_arena, slot_vs, slot_ve,
                                                                slot_tags, &found_mask, &pe))) {
                            snprintf(st->err_msg, sizeof(st->err_msg), "invalid JSON object");
                            st->had_error = true;
                            return false;
                        }
                    }
                    return emit_proj_from_slots(plan, fuse->proj, nullptr, p, obj_end, slot_vs,
                                                slot_ve, slot_tags, found_mask, false, st);
                }
            }
        }
#endif
        const char *slot_vs[CJQ_FAST_MAX_WATCH];
        const char *slot_ve[CJQ_FAST_MAX_WATCH];
        uint8_t slot_tags[CJQ_FAST_MAX_WATCH];
        uint32_t found_mask = 0;
        const char *obj_end = nullptr;
        if (CJQ_UNLIKELY(!find_multi_obj_fields(p, end, &fuse->watch, &st->leaf_arena, slot_vs,
                                                slot_ve, slot_tags, &found_mask, &obj_end))) {
            snprintf(st->err_msg, sizeof(st->err_msg), "invalid JSON object");
            st->had_error = true;
            return false;
        }
        *out_val_end = obj_end;

        for (uint32_t i = 0; i < fuse->pred_count; ++i) {
            int8_t ps = fuse->pred_watch_slot[i];
            bool pfound = (found_mask & (1u << (unsigned)ps)) != 0;
            const char *pvs = pfound ? slot_vs[ps] : k_null_lit;
            const char *pve = pfound ? slot_ve[ps] : k_null_lit + 4;
            const fast_select_t *sel = fuse->preds[i];
            pred_res_t pr = (sel->path_len == 1)
                                ? compare_slice_to_lit(pvs, pve, sel, &st->leaf_arena)
                                : eval_select_tail(sel, 1, pvs, pve, &st->leaf_arena);
            if (CJQ_UNLIKELY(pr == PRED_RES_ERR)) {
                snprintf(st->err_msg, sizeof(st->err_msg), "invalid value in select predicate");
                st->had_error = true;
                return false;
            }
            if (pr == PRED_RES_FALSE) {
                return true;
            }
        }

        return emit_proj_from_slots(plan, fuse->proj, fuse->proj_watch_slot, p, obj_end, slot_vs,
                                    slot_ve, slot_tags, found_mask, false, st);
    }

    case FUSE_NONE:
        break;
    }
    return exec_fast_step(plan, fuse->start_step, p, end, st, out_val_end);
}

static bool exec_fast_step(const cjq_fast_plan_t *plan, uint32_t step_idx, const char *p,
                           const char *end, fast_exec_state_t *st, const char **out_val_end) {
    if (st->pipe_broken) {
        return false;
    }
    p = fast_skip_ws_inline(p, end);
    if (CJQ_UNLIKELY(p >= end)) {
        snprintf(st->err_msg, sizeof(st->err_msg), "unexpected end of JSON input");
        st->had_error = true;
        return false;
    }

    if (step_idx == plan->step_count) {
        return emit_leaf_value(plan, p, end, st, out_val_end);
    }

    const fast_step_t *step = &plan->steps[step_idx];
    unsigned char c = (unsigned char)*p;

    switch (step->kind) {
    case FAST_STEP_FIELD: {
        if (c == 'n') {
            const char *ve = match_literal_token(p, end, "null", 4);
            if (CJQ_UNLIKELY(ve == nullptr)) {
                snprintf(st->err_msg, sizeof(st->err_msg), "invalid JSON literal");
                st->had_error = true;
                return false;
            }
            *out_val_end = ve;
            const char *dummy_end = nullptr;
            return exec_fast_step(plan, step_idx + 1, k_null_lit, k_null_lit + 4, st, &dummy_end);
        }
        if (c != '{') {
            const char *ve = cjq_simd_skip_value(p, end);
            if (CJQ_UNLIKELY(ve == nullptr)) {
                snprintf(st->err_msg, sizeof(st->err_msg), "invalid JSON");
                st->had_error = true;
                return false;
            }
            *out_val_end = ve;
            if (step->optional) {
                return true;
            }
            snprintf(st->err_msg, sizeof(st->err_msg), "Cannot index non-object with string \"%.*s\"",
                     (int)step->u.field.key_len, step->u.field.key);
            st->had_error = true;
            return false;
        }
        // Single-pass fusion for `.field[idx]` (avoids scanning large arrays twice!)
        if (step_idx + 1 < plan->step_count && plan->steps[step_idx + 1].kind == FAST_STEP_INDEX) {
            const fast_step_t *istep = &plan->steps[step_idx + 1];
            cjq_arr_idx_req_t req = {.idx = istep->u.idx.index};
            int arr_state = 1;
            const char *obj_end = nullptr;
            if (CJQ_UNLIKELY(!find_obj_field_arr_indices(
                    p, end, step->u.field.key, step->u.field.key_len, step->u.field.key_simple,
                    &st->leaf_arena, &req, 1, &arr_state, &obj_end))) {
                snprintf(st->err_msg, sizeof(st->err_msg), "invalid JSON object");
                st->had_error = true;
                return false;
            }
            *out_val_end = obj_end;
            if (arr_state == 2) {
                if (istep->optional) {
                    return true;
                }
                snprintf(st->err_msg, sizeof(st->err_msg), "Cannot index non-array with number");
                st->had_error = true;
                return false;
            }
            const char *dummy_end = nullptr;
            if (arr_state == 0 && req.found) {
                return exec_fast_step(plan, step_idx + 2, req.elem_s, req.elem_e, st, &dummy_end);
            }
            return exec_fast_step(plan, step_idx + 2, k_null_lit, k_null_lit + 4, st, &dummy_end);
        }
        bool found = false;
        const char *vs = nullptr;
        const char *ve = nullptr;
        uint8_t vtag = VTAG_OTHER;
        const char *obj_end = nullptr;
        if (CJQ_UNLIKELY(!find_obj_field_tagged(p, end, step->u.field.key, step->u.field.key_len,
                                                step->u.field.key_simple, &st->leaf_arena, &vs, &ve,
                                                &vtag, &found, &obj_end))) {
            snprintf(st->err_msg, sizeof(st->err_msg), "invalid JSON object");
            st->had_error = true;
            return false;
        }
        *out_val_end = obj_end;
        if (step_idx + 1 == plan->step_count) {
            return found ? emit_leaf_tagged(plan, vs, ve, vtag, st)
                         : emit_leaf_tagged(plan, k_null_lit, k_null_lit + 4, VTAG_LIT, st);
        }
        const char *dummy_end = nullptr;
        if (found) {
            return exec_fast_step(plan, step_idx + 1, vs, ve, st, &dummy_end);
        }
        return exec_fast_step(plan, step_idx + 1, k_null_lit, k_null_lit + 4, st, &dummy_end);
    }

    case FAST_STEP_INDEX: {
        if (c == 'n') {
            const char *ve = match_literal_token(p, end, "null", 4);
            if (CJQ_UNLIKELY(ve == nullptr)) {
                snprintf(st->err_msg, sizeof(st->err_msg), "invalid JSON literal");
                st->had_error = true;
                return false;
            }
            *out_val_end = ve;
            const char *dummy_end = nullptr;
            return exec_fast_step(plan, step_idx + 1, k_null_lit, k_null_lit + 4, st, &dummy_end);
        }
        if (c != '[') {
            const char *ve = cjq_simd_skip_value(p, end);
            if (CJQ_UNLIKELY(ve == nullptr)) {
                snprintf(st->err_msg, sizeof(st->err_msg), "invalid JSON");
                st->had_error = true;
                return false;
            }
            *out_val_end = ve;
            if (step->optional) {
                return true;
            }
            snprintf(st->err_msg, sizeof(st->err_msg), "Cannot index non-array with number");
            st->had_error = true;
            return false;
        }
        bool found = false;
        const char *es = nullptr;
        const char *ee = nullptr;
        const char *arr_end = nullptr;
        if (CJQ_UNLIKELY(!find_arr_elem(p, end, step->u.idx.index, &es, &ee, &found, &arr_end))) {
            snprintf(st->err_msg, sizeof(st->err_msg), "invalid JSON array");
            st->had_error = true;
            return false;
        }
        *out_val_end = arr_end;
        const char *dummy_end = nullptr;
        if (found) {
            return exec_fast_step(plan, step_idx + 1, es, ee, st, &dummy_end);
        }
        return exec_fast_step(plan, step_idx + 1, k_null_lit, k_null_lit + 4, st, &dummy_end);
    }

    case FAST_STEP_ITER: {
        if (c == '[') {
            const char *q = fast_skip_ws_inline(p + 1, end);
            if (CJQ_UNLIKELY(q >= end)) {
                snprintf(st->err_msg, sizeof(st->err_msg), "unterminated JSON array");
                st->had_error = true;
                return false;
            }
            if (*q == ']') {
                *out_val_end = q + 1;
                return true;
            }
            const bool use_iter_fuse = (step_idx == 0 && plan->iter_fuse.kind != FUSE_NONE);
            for (;;) {
                const char *ee = nullptr;
                bool ok = use_iter_fuse ? exec_fused_obj(plan, &plan->iter_fuse, q, end, st, &ee)
                                        : exec_fast_step(plan, step_idx + 1, q, end, st, &ee);
                if (!ok) {
                    return false;
                }
                q = fast_skip_ws_inline(ee, end);
                if (CJQ_UNLIKELY(q >= end)) {
                    snprintf(st->err_msg, sizeof(st->err_msg), "unterminated JSON array");
                    st->had_error = true;
                    return false;
                }
                if (*q == ',') {
                    q = fast_skip_ws_inline(q + 1, end);
                    if (CJQ_UNLIKELY(q >= end)) {
                        snprintf(st->err_msg, sizeof(st->err_msg), "unterminated JSON array");
                        st->had_error = true;
                        return false;
                    }
                    continue;
                }
                if (*q == ']') {
                    *out_val_end = q + 1;
                    return true;
                }
                snprintf(st->err_msg, sizeof(st->err_msg), "expected ',' or ']' in array");
                st->had_error = true;
                return false;
            }
        }
        if (c == '{') {
            const char *q = cjq_simd_skip_ws(p + 1, end);
            if (CJQ_UNLIKELY(q >= end)) {
                snprintf(st->err_msg, sizeof(st->err_msg), "unterminated JSON object");
                st->had_error = true;
                return false;
            }
            if (*q == '}') {
                *out_val_end = q + 1;
                return true;
            }
            // Collect key->value slices with exact duplicate-key deduplication (zero-DOM values!)
            iter_obj_entry_t stack_entries[64];
            iter_obj_entry_t *entries = stack_entries;
            size_t cap = 64;
            size_t count = 0;
            bool heap_alloc = false;
            cjq_arena_t key_arena;
            bool key_arena_init = false;

            const char *scan = q;
            for (;;) {
                if (CJQ_UNLIKELY(scan >= end || *scan != '"')) {
                    if (heap_alloc) {
                        free(entries);
                    }
                    if (key_arena_init) {
                        cjq_arena_destroy(&key_arena);
                    }
                    snprintf(st->err_msg, sizeof(st->err_msg), "expected object key");
                    st->had_error = true;
                    return false;
                }
                const char *ks = scan + 1;
                const char *kq = cjq_simd_scan_str(ks, end);
                if (CJQ_UNLIKELY(kq >= end)) {
                    if (heap_alloc) {
                        free(entries);
                    }
                    if (key_arena_init) {
                        cjq_arena_destroy(&key_arena);
                    }
                    st->had_error = true;
                    return false;
                }
                const char *kptr = nullptr;
                size_t klen = 0;
                if (CJQ_LIKELY(*kq == '"')) {
                    kptr = ks;
                    klen = (size_t)(kq - ks);
                    scan = kq + 1;
                } else if (*kq == '\\') {
                    if (!key_arena_init) {
                        cjq_arena_init(&key_arena, 4096);
                        key_arena_init = true;
                    }
                    cjq_val_t kval;
                    const char *kp = scan;
                    char perr[64];
                    if (cjq_json_parse_one(&key_arena, &kp, end, &kval, perr, sizeof(perr)) !=
                            CJQ_PARSE_OK ||
                        kval.kind != CJQ_STR) {
                        if (heap_alloc) {
                            free(entries);
                        }
                        cjq_arena_destroy(&key_arena);
                        st->had_error = true;
                        return false;
                    }
                    kptr = kval.u.str->ptr;
                    klen = kval.u.str->len;
                    scan = kp;
                } else {
                    if (heap_alloc) {
                        free(entries);
                    }
                    if (key_arena_init) {
                        cjq_arena_destroy(&key_arena);
                    }
                    st->had_error = true;
                    return false;
                }
                uint64_t kh = cjq_hash_bytes(kptr, klen);
                scan = cjq_simd_skip_ws(scan, end);
                if (CJQ_UNLIKELY(scan >= end || *scan != ':')) {
                    if (heap_alloc) {
                        free(entries);
                    }
                    if (key_arena_init) {
                        cjq_arena_destroy(&key_arena);
                    }
                    st->had_error = true;
                    return false;
                }
                scan = cjq_simd_skip_ws(scan + 1, end);
                if (CJQ_UNLIKELY(scan >= end)) {
                    if (heap_alloc) {
                        free(entries);
                    }
                    if (key_arena_init) {
                        cjq_arena_destroy(&key_arena);
                    }
                    st->had_error = true;
                    return false;
                }
                const char *vs = scan;
                const char *ve = cjq_simd_skip_value(scan, end);
                if (CJQ_UNLIKELY(ve == nullptr)) {
                    if (heap_alloc) {
                        free(entries);
                    }
                    if (key_arena_init) {
                        cjq_arena_destroy(&key_arena);
                    }
                    st->had_error = true;
                    return false;
                }
                bool dup = false;
                for (size_t i = 0; i < count; ++i) {
                    if (entries[i].key_hash == kh && entries[i].key_len == klen &&
                        (klen == 0 || memcmp(entries[i].key, kptr, klen) == 0)) {
                        entries[i].val_s = vs;
                        entries[i].val_e = ve;
                        dup = true;
                        break;
                    }
                }
                if (!dup) {
                    if (count == cap) {
                        size_t new_cap = cap * 2;
                        iter_obj_entry_t *ne =
                            (iter_obj_entry_t *)malloc(new_cap * sizeof(iter_obj_entry_t));
                        if (ne == nullptr) {
                            if (heap_alloc) {
                                free(entries);
                            }
                            if (key_arena_init) {
                                cjq_arena_destroy(&key_arena);
                            }
                            st->had_error = true;
                            return false;
                        }
                        memcpy(ne, entries, count * sizeof(iter_obj_entry_t));
                        if (heap_alloc) {
                            free(entries);
                        }
                        entries = ne;
                        cap = new_cap;
                        heap_alloc = true;
                    }
                    entries[count++] = (iter_obj_entry_t){
                        .key = kptr,
                        .key_len = klen,
                        .key_hash = kh,
                        .val_s = vs,
                        .val_e = ve,
                    };
                }
                scan = cjq_simd_skip_ws(ve, end);
                if (CJQ_UNLIKELY(scan >= end)) {
                    if (heap_alloc) {
                        free(entries);
                    }
                    if (key_arena_init) {
                        cjq_arena_destroy(&key_arena);
                    }
                    st->had_error = true;
                    return false;
                }
                if (*scan == ',') {
                    scan = cjq_simd_skip_ws(scan + 1, end);
                    continue;
                }
                if (*scan == '}') {
                    *out_val_end = scan + 1;
                    break;
                }
                if (heap_alloc) {
                    free(entries);
                }
                if (key_arena_init) {
                    cjq_arena_destroy(&key_arena);
                }
                st->had_error = true;
                return false;
            }
            bool ok = true;
            for (size_t i = 0; i < count; ++i) {
                const char *dummy_end = nullptr;
                if (!exec_fast_step(plan, step_idx + 1, entries[i].val_s, entries[i].val_e, st,
                                    &dummy_end)) {
                    ok = false;
                    break;
                }
            }
            if (heap_alloc) {
                free(entries);
            }
            if (key_arena_init) {
                cjq_arena_destroy(&key_arena);
            }
            return ok;
        }
        // Non-iterable value
        const char *ve = cjq_simd_skip_value(p, end);
        if (CJQ_UNLIKELY(ve == nullptr)) {
            st->had_error = true;
            return false;
        }
        *out_val_end = ve;
        if (step->optional) {
            return true;
        }
        snprintf(st->err_msg, sizeof(st->err_msg), "Cannot iterate over non-container");
        st->had_error = true;
        return false;
    }

    case FAST_STEP_SELECT: {
        const char *ve = nullptr;
        pred_res_t pr = eval_select_step(&step->u.sel, p, end, &st->leaf_arena, &ve);
        if (CJQ_UNLIKELY(pr == PRED_RES_ERR)) {
            snprintf(st->err_msg, sizeof(st->err_msg), "invalid value in select predicate");
            st->had_error = true;
            return false;
        }
        *out_val_end = ve;
        if (pr == PRED_RES_FALSE) {
            return true;
        }
        const char *dummy_end = nullptr;
        return exec_fast_step(plan, step_idx + 1, p, ve, st, &dummy_end);
    }

    case FAST_STEP_LENGTH:
        return exec_length_step(plan, p, end, st, out_val_end);

    case FAST_STEP_MAP_ADD:
        return exec_map_add_step(plan, step, p, end, st, out_val_end);

    case FAST_STEP_OBJ_PROJ:
        return exec_obj_proj_step(plan, &step->u.proj, p, end, st, out_val_end);
    }
    return false;
}

static bool exec_comma_plan(const cjq_fast_plan_t *plan, const char *p, const char *end,
                            fast_exec_state_t *st, const char **out_val_end) {
    const fast_comma_t *cm = &plan->comma;
    unsigned char c = (unsigned char)*p;

    if (cm->kind == COMMA_MULTI_FIELD) {
        if (c == '{') {
            const char *vs[CJQ_FAST_MAX_WATCH];
            const char *ve[CJQ_FAST_MAX_WATCH];
            uint8_t tags[CJQ_FAST_MAX_WATCH];
            uint32_t fmask = 0;
            const char *obj_end = nullptr;
            if (CJQ_UNLIKELY(!find_multi_obj_fields(p, end, &cm->watch, &st->leaf_arena, vs, ve,
                                                    tags, &fmask, &obj_end))) {
                snprintf(st->err_msg, sizeof(st->err_msg), "invalid JSON object");
                st->had_error = true;
                return false;
            }
            *out_val_end = obj_end;
            for (uint32_t bi = 0; bi < cm->branch_count; ++bi) {
                const fast_comma_branch_t *br = &cm->branches[bi];
                uint32_t slot = (uint32_t)br->watch_slot;
                bool found = (fmask & (1u << slot)) != 0;
                if (br->tail_step_start >= br->sub_plan->step_count) {
                    if (found) {
                        if (!emit_leaf_tagged(plan, vs[slot], ve[slot], tags[slot], st)) {
                            return false;
                        }
                    } else {
                        if (!emit_leaf_tagged(plan, k_null_lit, k_null_lit + 4, VTAG_LIT, st)) {
                            return false;
                        }
                    }
                } else {
                    const char *dummy_end = nullptr;
                    const char *bs = found ? vs[slot] : k_null_lit;
                    const char *be = found ? ve[slot] : (k_null_lit + 4);
                    if (!exec_fast_step(br->sub_plan, br->tail_step_start, bs, be, st,
                                        &dummy_end)) {
                        return false;
                    }
                }
            }
            return true;
        }
        if (c == 'n') {
            const char *ve = match_literal_token(p, end, "null", 4);
            if (CJQ_UNLIKELY(ve == nullptr)) {
                st->had_error = true;
                return false;
            }
            *out_val_end = ve;
            for (uint32_t bi = 0; bi < cm->branch_count; ++bi) {
                const fast_comma_branch_t *br = &cm->branches[bi];
                const char *dummy_end = nullptr;
                if (!exec_fast_step(br->sub_plan, br->tail_step_start, k_null_lit, k_null_lit + 4,
                                    st, &dummy_end)) {
                    return false;
                }
            }
            return true;
        }
        st->had_error = true;
        return false;
    }

    // COMMA_SHARED_ARR: shared prefix fields (0..4) + single-pass multi-index SIMD array scan!
    cjq_arr_idx_req_t reqs[CJQ_FAST_MAX_COMMA_BRANCHES];
    for (uint32_t bi = 0; bi < cm->branch_count; ++bi) {
        reqs[bi] = (cjq_arr_idx_req_t){.idx = cm->branches[bi].arr_idx};
    }

    int arr_state = 1; // 0 = array, 1 = null/missing, 2 = non-array
    const char *cur_s = p;
    const char *cur_e = end;
    const char *top_end = nullptr;

    if (cm->prefix_count == 0) {
        if (c == '[') {
            if (CJQ_UNLIKELY(
                    !cjq_simd_find_arr_indices(p, end, reqs, cm->branch_count, &top_end))) {
                st->had_error = true;
                return false;
            }
            arr_state = 0;
        } else if (c == 'n') {
            top_end = match_literal_token(p, end, "null", 4);
            if (CJQ_UNLIKELY(top_end == nullptr)) {
                st->had_error = true;
                return false;
            }
            arr_state = 1;
        } else if (cm->arr_optional) {
            top_end = fast_skip_value_inline(p, end);
            if (CJQ_UNLIKELY(top_end == nullptr)) {
                st->had_error = true;
                return false;
            }
            arr_state = 2;
        } else {
            st->had_error = true;
            return false;
        }
    } else {
        // Walk prefix_fields[0 .. prefix_count - 2], then fuse last prefix field + array scan!
        bool null_prefix = false;
        for (uint32_t pi = 0; pi + 1u < cm->prefix_count; ++pi) {
            unsigned char pc = (unsigned char)*cur_s;
            if (pc == 'n') {
                const char *ve = match_literal_token(cur_s, cur_e, "null", 4);
                if (CJQ_UNLIKELY(ve == nullptr)) {
                    st->had_error = true;
                    return false;
                }
                if (pi == 0) top_end = ve;
                null_prefix = true;
                break;
            }
            if (pc != '{') {
                st->had_error = true;
                return false;
            }
            const fast_step_t *fs = &cm->prefix_fields[pi];
            bool found = false;
            const char *vs = nullptr, *ve = nullptr, *oe = nullptr;
            uint8_t vtag = VTAG_OTHER;
            if (CJQ_UNLIKELY(!find_obj_field_tagged(cur_s, cur_e, fs->u.field.key,
                                                    fs->u.field.key_len, fs->u.field.key_simple,
                                                    &st->leaf_arena, &vs, &ve, &vtag, &found,
                                                    &oe))) {
                st->had_error = true;
                return false;
            }
            if (pi == 0) top_end = oe;
            if (!found) {
                null_prefix = true;
                break;
            }
            cur_s = vs;
            cur_e = ve;
        }
        if (null_prefix) {
            arr_state = 1;
        } else {
            const fast_step_t *last_fs = &cm->prefix_fields[cm->prefix_count - 1u];
            unsigned char pc = (unsigned char)*cur_s;
            if (pc == 'n') {
                const char *ve = match_literal_token(cur_s, cur_e, "null", 4);
                if (CJQ_UNLIKELY(ve == nullptr)) {
                    st->had_error = true;
                    return false;
                }
                if (cm->prefix_count == 1u) top_end = ve;
                arr_state = 1;
            } else if (pc == '{') {
                const char *oe = nullptr;
                if (CJQ_UNLIKELY(!find_obj_field_arr_indices(
                        cur_s, cur_e, last_fs->u.field.key, last_fs->u.field.key_len,
                        last_fs->u.field.key_simple, &st->leaf_arena, reqs, cm->branch_count,
                        &arr_state, &oe))) {
                    st->had_error = true;
                    return false;
                }
                if (cm->prefix_count == 1u) top_end = oe;
            } else {
                st->had_error = true;
                return false;
            }
        }
    }

    *out_val_end = top_end;
    if (arr_state == 2) {
        if (cm->arr_optional) {
            return true;
        }
        st->had_error = true;
        return false;
    }

    for (uint32_t bi = 0; bi < cm->branch_count; ++bi) {
        const fast_comma_branch_t *br = &cm->branches[bi];
        const char *dummy_end = nullptr;
        const char *bs = (arr_state == 0 && reqs[bi].found) ? reqs[bi].elem_s : k_null_lit;
        const char *be = (arr_state == 0 && reqs[bi].found) ? reqs[bi].elem_e : (k_null_lit + 4);
        if (!exec_fast_step(br->sub_plan, br->tail_step_start, bs, be, st, &dummy_end)) {
            return false;
        }
    }
    return true;
}

// ============================================================================
// Zero-DOM Array & `to_entries[]` Filter+Count / Filter+Collect Executor
// ============================================================================

typedef struct {
    const char *key;
    uint32_t key_len;
    uint32_t hash;
    uint8_t matched;
    bool occupied;
} te_dedup_slot_t;

typedef struct {
    te_dedup_slot_t *slots;
    uint32_t cap; // power of 2
    uint32_t len;
    cjq_arena_t key_arena; // only used if a key has escapes
    bool key_arena_init;
} te_dedup_tbl_t;

static void te_dedup_destroy(te_dedup_tbl_t *t) {
    free(t->slots);
    t->slots = nullptr;
    t->cap = 0;
    t->len = 0;
    if (t->key_arena_init) {
        cjq_arena_destroy(&t->key_arena);
        t->key_arena_init = false;
    }
}

static bool te_dedup_grow(te_dedup_tbl_t *t, uint32_t new_cap) {
    te_dedup_slot_t *ns = (te_dedup_slot_t *)calloc(new_cap, sizeof(te_dedup_slot_t));
    if (ns == nullptr) {
        return false;
    }
    uint32_t mask = new_cap - 1u;
    for (uint32_t i = 0; i < t->cap; ++i) {
        if (!t->slots[i].occupied) continue;
        uint32_t pos = t->slots[i].hash & mask;
        while (ns[pos].occupied) {
            pos = (pos + 1u) & mask;
        }
        ns[pos] = t->slots[i];
    }
    free(t->slots);
    t->slots = ns;
    t->cap = new_cap;
    return true;
}

static bool te_dedup_upsert(te_dedup_tbl_t *t, const char *key, uint32_t klen, uint8_t matched,
                            int64_t *count) {
    if (CJQ_UNLIKELY(t->len * 2u >= t->cap)) {
        uint32_t nc = (t->cap == 0) ? 256u : (t->cap * 2u);
        if (CJQ_UNLIKELY(nc <= t->cap || !te_dedup_grow(t, nc))) {
            return false;
        }
    }
    uint32_t h = cjq_key_hash32(key, klen);
    uint32_t mask = t->cap - 1u;
    uint32_t pos = h & mask;
    for (;;) {
        te_dedup_slot_t *sl = &t->slots[pos];
        if (!sl->occupied) {
            sl->key = key;
            sl->key_len = klen;
            sl->hash = h;
            sl->matched = matched;
            sl->occupied = true;
            t->len++;
            *count += matched;
            return true;
        }
        if (CJQ_UNLIKELY(sl->hash == h && sl->key_len == klen &&
                         (klen == 0 || memcmp(sl->key, key, klen) == 0))) {
            *count += (int64_t)matched - (int64_t)sl->matched;
            sl->matched = matched;
            return true;
        }
        pos = (pos + 1u) & mask;
    }
}

// Single-pass scan of JSON object `{ "k": {...}, ... }` for `AF_OBJ_TE_COUNT`.
static bool exec_af_obj_te_count(const fast_arr_filter_t *af, const char *p, const char *end,
                                 cjq_arena_t *tmp_arena, int64_t *out_count,
                                 const char **out_obj_end) {
    p = fast_skip_ws_inline(p + 1, end);
    if (CJQ_UNLIKELY(p >= end)) {
        return false;
    }
    if (*p == '}') {
        *out_count = 0;
        *out_obj_end = p + 1;
        return true;
    }

    const fast_select_t *sel = &af->sel;
    const pred_seg_t *ps0 = &sel->path[0];
    te_dedup_tbl_t dedup = {};
    int64_t count = 0;

    for (;;) {
        if (CJQ_UNLIKELY(p >= end || *p != '"')) {
            te_dedup_destroy(&dedup);
            return false;
        }
        const char *ks = p + 1;
        const char *kq = fast_scan_str_inline(ks, end);
        if (CJQ_UNLIKELY(kq >= end)) {
            te_dedup_destroy(&dedup);
            return false;
        }
        const char *kptr = nullptr;
        uint32_t klen = 0;
        if (CJQ_LIKELY(*kq == '"')) {
            kptr = ks;
            klen = (uint32_t)(kq - ks);
            p = kq + 1;
        } else if (*kq == '\\') {
            if (!dedup.key_arena_init) {
                cjq_arena_init(&dedup.key_arena, 4096);
                dedup.key_arena_init = true;
            }
            cjq_val_t kval;
            const char *kp = p;
            char err[64];
            if (cjq_json_parse_one(&dedup.key_arena, &kp, end, &kval, err, sizeof(err)) !=
                    CJQ_PARSE_OK ||
                kval.kind != CJQ_STR) {
                te_dedup_destroy(&dedup);
                return false;
            }
            kptr = kval.u.str->ptr;
            klen = kval.u.str->len;
            p = kp;
        } else {
            te_dedup_destroy(&dedup);
            return false;
        }

        p = fast_skip_ws_inline(p, end);
        if (CJQ_UNLIKELY(p >= end || *p != ':')) {
            te_dedup_destroy(&dedup);
            return false;
        }
        p = fast_skip_ws_inline(p + 1, end);
        if (CJQ_UNLIKELY(p >= end)) {
            te_dedup_destroy(&dedup);
            return false;
        }

        const char *ve = nullptr;
        pred_res_t pr = PRED_RES_FALSE;
        if (CJQ_LIKELY(*p == '{')) {
            const char *pvs = nullptr, *pve = nullptr;
            uint8_t ptag = VTAG_OTHER;
            bool pfound = false;
            if (CJQ_UNLIKELY(!find_obj_field_tagged(p, end, ps0->key, ps0->key_len, ps0->key_simple,
                                                    tmp_arena, &pvs, &pve, &ptag, &pfound, &ve))) {
                te_dedup_destroy(&dedup);
                return false;
            }
            const char *cs = pfound ? pvs : k_null_lit;
            const char *ce = pfound ? pve : (k_null_lit + 4);
            pr = (sel->path_len == 1u) ? compare_slice_to_lit(cs, ce, sel, tmp_arena)
                                       : eval_select_tail(sel, 1u, cs, ce, tmp_arena);
        } else if (*p == 'n') {
            ve = match_literal_token(p, end, "null", 4);
            if (CJQ_UNLIKELY(ve == nullptr)) {
                te_dedup_destroy(&dedup);
                return false;
            }
            pr = (sel->path_len == 1u)
                     ? compare_slice_to_lit(k_null_lit, k_null_lit + 4, sel, tmp_arena)
                     : eval_select_tail(sel, 1u, k_null_lit, k_null_lit + 4, tmp_arena);
        } else {
            te_dedup_destroy(&dedup);
            return false;
        }

        if (CJQ_UNLIKELY(pr == PRED_RES_ERR)) {
            te_dedup_destroy(&dedup);
            return false;
        }
        if (CJQ_UNLIKELY(!te_dedup_upsert(&dedup, kptr, klen, pr == PRED_RES_TRUE ? 1u : 0u,
                                          &count))) {
            te_dedup_destroy(&dedup);
            return false;
        }

        p = fast_skip_ws_inline(ve, end);
        if (CJQ_UNLIKELY(p >= end)) {
            te_dedup_destroy(&dedup);
            return false;
        }
        if (*p == ',') {
            p = fast_skip_ws_inline(p + 1, end);
            continue;
        }
        if (*p == '}') {
            te_dedup_destroy(&dedup);
            *out_count = count;
            *out_obj_end = p + 1;
            return true;
        }
        te_dedup_destroy(&dedup);
        return false;
    }
}

// Single-pass scan of JSON array `[ {...}, ... ]` for `AF_ARR_COUNT` or `AF_ARR_COLLECT`.
static bool exec_af_arr_scan(const cjq_fast_plan_t *plan, const fast_arr_filter_t *af,
                             const char *p, const char *end, fast_exec_state_t *st,
                             int64_t *out_count, const char **out_arr_end) {
    bool is_count = (af->kind == AF_ARR_COUNT);
    bool compact = plan->fmt.compact;
    size_t ind_n = compact ? 0 : (plan->fmt.use_tab ? 1u : (size_t)plan->fmt.indent);
    char ind_buf[64];
    if (!compact && ind_n > 0) {
        if (ind_n > sizeof(ind_buf)) {
            return false;
        }
        memset(ind_buf, plan->fmt.use_tab ? '\t' : ' ', ind_n);
    }

    p = fast_skip_ws_inline(p + 1, end);
    if (CJQ_UNLIKELY(p >= end)) {
        return false;
    }
    if (*p == ']') {
        if (is_count) {
            *out_count = 0;
        } else {
            if (!fast_out_append(st, "[]", 2)) return false;
        }
        *out_arr_end = p + 1;
        return true;
    }

    const fast_select_t *sel = &af->sel;
    const pred_seg_t *ps0 = &sel->path[0];
    int64_t count = 0;
    size_t open_pos = st->out.len;
    bool emitted_elem = false;

    if (!is_count) {
        if (compact) {
            if (!fast_out_ch(st, '[')) return false;
        } else {
            if (!fast_out_append(st, "[\n", 2)) return false;
        }
    }

    for (;;) {
        if (CJQ_UNLIKELY(p >= end)) {
            return false;
        }
        const char *el = p;
        const char *el_end = nullptr;
        const char *pvs = nullptr, *pve = nullptr;
        uint8_t ptag = VTAG_OTHER;
        bool pfound = false;
        const char *ovs_pre = nullptr, *ove_pre = nullptr;
        uint8_t otag_pre = VTAG_OTHER;
        bool ofound_pre = false;
        bool have_pre_proj = false;
        pred_res_t pr = PRED_RES_FALSE;
        bool el_is_null = false;

        if (CJQ_LIKELY(*el == '{')) {
#if defined(__aarch64__) || defined(_M_ARM64)
            if (!is_count && af->has_proj_field && !af->proj_same_as_sel && ps0->key_simple &&
                ps0->key_len > 0 && af->proj_key_simple && af->proj_key_len > 0 &&
                (size_t)(end - el) >= 64) {
                if (CJQ_LIKELY(fast_simd64_find_two_fields(
                        el, end, ps0->key, ps0->key_len, af->proj_key, af->proj_key_len, &pvs, &pve,
                        &ptag, &pfound, &ovs_pre, &ove_pre, &otag_pre, &ofound_pre, &el_end))) {
                    have_pre_proj = true;
                }
            }
#endif
            if (!have_pre_proj) {
                if (CJQ_UNLIKELY(!find_obj_field_tagged(el, end, ps0->key, ps0->key_len,
                                                        ps0->key_simple, &st->leaf_arena, &pvs,
                                                        &pve, &ptag, &pfound, &el_end))) {
                    return false;
                }
            }
            const char *cs = pfound ? pvs : k_null_lit;
            const char *ce = pfound ? pve : (k_null_lit + 4);
            pr = (sel->path_len == 1u) ? compare_slice_to_lit(cs, ce, sel, &st->leaf_arena)
                                       : eval_select_tail(sel, 1u, cs, ce, &st->leaf_arena);
        } else if (*el == 'n') {
            el_end = match_literal_token(el, end, "null", 4);
            if (CJQ_UNLIKELY(el_end == nullptr)) {
                return false;
            }
            el_is_null = true;
            pr = (sel->path_len == 1u)
                     ? compare_slice_to_lit(k_null_lit, k_null_lit + 4, sel, &st->leaf_arena)
                     : eval_select_tail(sel, 1u, k_null_lit, k_null_lit + 4, &st->leaf_arena);
        } else {
            return false;
        }

        if (CJQ_UNLIKELY(pr == PRED_RES_ERR)) {
            return false;
        }

        if (pr == PRED_RES_TRUE) {
            if (is_count) {
                count++;
            } else {
                const char *ovs = k_null_lit;
                const char *ove = k_null_lit + 4;
                uint8_t otag = VTAG_LIT;
                if (!af->has_proj_field) {
                    ovs = el;
                    ove = el_end;
                    otag = el_is_null ? VTAG_LIT : VTAG_OTHER;
                } else if (!el_is_null) {
                    if (have_pre_proj) {
                        if (ofound_pre) {
                            ovs = ovs_pre;
                            ove = ove_pre;
                            otag = otag_pre;
                        }
                    } else if (af->proj_same_as_sel) {
                        if (pfound) {
                            ovs = pvs;
                            ove = pve;
                            otag = ptag;
                        }
                    } else {
                        const char *tmp_oe = nullptr;
                        bool ofound = false;
                        if (CJQ_UNLIKELY(!find_obj_field_tagged(
                                el, el_end, af->proj_key, af->proj_key_len, af->proj_key_simple,
                                &st->leaf_arena, &ovs, &ove, &otag, &ofound, &tmp_oe))) {
                            return false;
                        }
                        if (!ofound) {
                            ovs = k_null_lit;
                            ove = k_null_lit + 4;
                            otag = VTAG_LIT;
                        }
                    }
                }

                if (CJQ_LIKELY(otag != VTAG_OTHER &&
                               (otag != VTAG_SIMPLE_STR ||
                                !fast_str_has_del(ovs + 1, (size_t)(ove - ovs - 2))))) {
                    size_t vlen = (size_t)(ove - ovs);
                    size_t need = vlen + ind_n + 4u;
                    if (CJQ_UNLIKELY(st->out.len + need > st->out.cap)) {
                        if (!cjq_buf_reserve(&st->out, need)) {
                            return false;
                        }
                    }
                    char *w = st->out.data + st->out.len;
                    if (emitted_elem) {
                        *w++ = ',';
                        if (!compact) *w++ = '\n';
                    }
                    if (!compact && ind_n > 0) {
                        memcpy(w, ind_buf, ind_n);
                        w += ind_n;
                    }
                    memcpy(w, ovs, vlen);
                    w += vlen;
                    st->out.len = (size_t)(w - st->out.data);
                } else {
                    if (!compact && (*ovs == '{' || *ovs == '[')) {
                        return false; // nested pretty container -> clean DOM fallback!
                    }
                    if (emitted_elem) {
                        if (compact) {
                            if (!fast_out_ch(st, ',')) return false;
                        } else {
                            if (!fast_out_append(st, ",\n", 2)) return false;
                        }
                    }
                    if (!compact && ind_n > 0) {
                        if (!fast_out_append(st, ind_buf, ind_n)) return false;
                    }
                    const char *vp = ovs;
                    cjq_val_t val;
                    char err[64];
                    if (cjq_json_parse_one(&st->leaf_arena, &vp, ove, &val, err, sizeof(err)) !=
                        CJQ_PARSE_OK) {
                        cjq_arena_reset(&st->leaf_arena);
                        return false;
                    }
                    cjq_fmt_opts_t elem_fmt = plan->fmt;
                    elem_fmt.raw_output = false;
                    bool ok = cjq_val_fmt(&st->out, val, &elem_fmt);
                    cjq_arena_reset(&st->leaf_arena);
                    if (!ok) {
                        return false;
                    }
                }
                emitted_elem = true;
            }
        }

        p = fast_skip_ws_inline(el_end, end);
        if (CJQ_UNLIKELY(p >= end)) {
            return false;
        }
        if (*p == ',') {
            p = fast_skip_ws_inline(p + 1, end);
            continue;
        }
        if (*p == ']') {
            *out_arr_end = p + 1;
            if (is_count) {
                *out_count = count;
            } else {
                if (!emitted_elem) {
                    st->out.len = open_pos;
                    if (!fast_out_append(st, "[]", 2)) return false;
                } else if (compact) {
                    if (!fast_out_ch(st, ']')) return false;
                } else {
                    if (!fast_out_append(st, "\n]", 2)) return false;
                }
            }
            return true;
        }
        return false;
    }
}

// Single-pass scan of outer `{...}` for key `k0` fusing inner array/to_entries filter in place!
static bool find_obj_field_exec_af(const cjq_fast_plan_t *plan, const fast_arr_filter_t *af,
                                   const char *p, const char *end, const char *k0, size_t k0_len,
                                   bool k0_simple, fast_exec_state_t *st, int64_t *out_count,
                                   bool *out_found, const char **out_obj_end) {
    *out_found = false;
    *out_count = 0;
    size_t saved_out_len = st->out.len;

    p = fast_skip_ws_inline(p + 1, end);
    if (CJQ_UNLIKELY(p >= end)) {
        return false;
    }
    if (*p == '}') {
        *out_obj_end = p + 1;
        return true;
    }

    bool expect_obj = (af->kind == AF_OBJ_TE_COUNT);
    for (;;) {
        if (CJQ_UNLIKELY(p >= end || *p != '"')) {
            return false;
        }
        const char *ks = p + 1;
        bool matched = false;
        if (CJQ_LIKELY(k0_simple && (size_t)(end - ks) > k0_len && ks[k0_len] == '"' &&
                       (k0_len == 0 || (ks[0] == k0[0] && memcmp(ks, k0, k0_len) == 0)))) {
            matched = true;
            p = ks + k0_len + 1;
        } else {
            const char *kq = fast_scan_str_inline(ks, end);
            if (CJQ_UNLIKELY(kq >= end)) {
                return false;
            }
            if (CJQ_LIKELY(*kq == '"')) {
                if (CJQ_UNLIKELY(!k0_simple)) {
                    size_t klen = (size_t)(kq - ks);
                    if (klen == k0_len &&
                        (klen == 0 || (ks[0] == k0[0] && memcmp(ks, k0, klen) == 0))) {
                        matched = true;
                    }
                }
                p = kq + 1;
            } else if (*kq == '\\') {
                cjq_val_t kval;
                const char *kp = p;
                char err[64];
                if (cjq_json_parse_one(&st->leaf_arena, &kp, end, &kval, err, sizeof(err)) !=
                        CJQ_PARSE_OK ||
                    kval.kind != CJQ_STR) {
                    cjq_arena_reset(&st->leaf_arena);
                    return false;
                }
                if (kval.u.str->len == k0_len &&
                    (k0_len == 0 || memcmp(kval.u.str->ptr, k0, k0_len) == 0)) {
                    matched = true;
                }
                cjq_arena_reset(&st->leaf_arena);
                p = kp;
            } else {
                return false;
            }
        }

        p = fast_skip_ws_inline(p, end);
        if (CJQ_UNLIKELY(p >= end || *p != ':')) {
            return false;
        }
        p = fast_skip_ws_inline(p + 1, end);
        if (CJQ_UNLIKELY(p >= end)) {
            return false;
        }

        const char *ve = nullptr;
        if (matched) {
            st->out.len = saved_out_len;
            if (expect_obj) {
                if (CJQ_UNLIKELY(*p != '{')) {
                    return false;
                }
                if (CJQ_UNLIKELY(
                        !exec_af_obj_te_count(af, p, end, &st->leaf_arena, out_count, &ve))) {
                    return false;
                }
            } else {
                if (CJQ_UNLIKELY(*p != '[')) {
                    return false;
                }
                if (CJQ_UNLIKELY(!exec_af_arr_scan(plan, af, p, end, st, out_count, &ve))) {
                    return false;
                }
            }
            *out_found = true;
        } else {
            ve = fast_skip_value_inline(p, end);
            if (CJQ_UNLIKELY(ve == nullptr)) {
                return false;
            }
        }

        p = fast_skip_ws_inline(ve, end);
        if (CJQ_UNLIKELY(p >= end)) {
            return false;
        }
        if (*p == ',') {
            p = fast_skip_ws_inline(p + 1, end);
            continue;
        }
        if (*p == '}') {
            *out_obj_end = p + 1;
            return true;
        }
        return false;
    }
}

static bool exec_arr_filter_plan(const cjq_fast_plan_t *plan, const char *p, const char *end,
                                 fast_exec_state_t *st, const char **out_val_end) {
    const fast_arr_filter_t *af = &plan->arr_filter;
    bool is_count = (af->kind != AF_ARR_COLLECT);
    bool expect_obj = (af->kind == AF_OBJ_TE_COUNT);
    int64_t count = 0;
    size_t saved_out_len = st->out.len;

    if (af->prefix_count == 0) {
        if (expect_obj) {
            if (*p != '{' ||
                !exec_af_obj_te_count(af, p, end, &st->leaf_arena, &count, out_val_end)) {
                st->out.len = saved_out_len;
                st->had_error = true;
                return false;
            }
        } else {
            if (*p != '[' || !exec_af_arr_scan(plan, af, p, end, st, &count, out_val_end)) {
                st->out.len = saved_out_len;
                st->had_error = true;
                return false;
            }
        }
    } else {
        const char *cur_s = p;
        const char *cur_e = end;
        const char *top_end = nullptr;
        for (uint32_t pi = 0; pi + 1u < af->prefix_count; ++pi) {
            if (*cur_s != '{') {
                st->out.len = saved_out_len;
                st->had_error = true;
                return false;
            }
            const fast_step_t *fs = &af->prefix_fields[pi];
            bool found = false;
            const char *vs = nullptr, *ve = nullptr, *oe = nullptr;
            uint8_t vtag = VTAG_OTHER;
            if (!find_obj_field_tagged(cur_s, cur_e, fs->u.field.key, fs->u.field.key_len,
                                       fs->u.field.key_simple, &st->leaf_arena, &vs, &ve, &vtag,
                                       &found, &oe) ||
                !found) {
                st->out.len = saved_out_len;
                st->had_error = true;
                return false;
            }
            if (pi == 0) top_end = oe;
            cur_s = vs;
            cur_e = ve;
        }
        const fast_step_t *last_fs = &af->prefix_fields[af->prefix_count - 1u];
        bool found = false;
        const char *oe = nullptr;
        if (*cur_s != '{' ||
            !find_obj_field_exec_af(plan, af, cur_s, cur_e, last_fs->u.field.key,
                                    last_fs->u.field.key_len, last_fs->u.field.key_simple, st,
                                    &count, &found, &oe) ||
            !found) {
            st->out.len = saved_out_len;
            st->had_error = true;
            return false;
        }
        *out_val_end = (af->prefix_count == 1u) ? oe : top_end;
    }

    if (is_count) {
        return emit_length_i64(plan, count, st);
    }
    return finish_emitted_value(st, true);
}

CJQ_INLINE bool exec_fast_top(const cjq_fast_plan_t *plan, const char *p, const char *end,
                              fast_exec_state_t *st, const char **out_val_end) {
    if (CJQ_UNLIKELY(plan->arr_filter.kind != AF_NONE)) {
        return exec_arr_filter_plan(plan, p, end, st, out_val_end);
    }
    if (CJQ_UNLIKELY(plan->comma.kind != COMMA_NONE)) {
        return exec_comma_plan(plan, p, end, st, out_val_end);
    }
    if (CJQ_LIKELY(plan->root_fuse.kind != FUSE_NONE)) {
        return exec_fused_obj(plan, &plan->root_fuse, p, end, st, out_val_end);
    }
    return exec_fast_step(plan, 0, p, end, st, out_val_end);
}

static bool exec_fast_range(const cjq_fast_plan_t *plan, const char *buf, size_t len,
                            fast_exec_state_t *st) {
    const char *p = fast_skip_ws_inline(buf, buf + len);
    const char *end = buf + len;
    while (p < end) {
        const char *val_end = nullptr;
        if (CJQ_UNLIKELY(!exec_fast_top(plan, p, end, st, &val_end))) {
            return st->pipe_broken;
        }
        p = fast_skip_ws_inline(val_end, end);
    }
    return true;
}

// ============================================================================
// Parallel NDJSON Splitting & Worker Engine
// ============================================================================

static uint32_t detect_num_workers(size_t len, uint32_t req_threads) {
    if (req_threads == 1 || len < CJQ_PARALLEL_MIN_BYTES) {
        return 1;
    }
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    uint32_t max_t = (ncpu > 1) ? (uint32_t)ncpu : 1;
    if (max_t > CJQ_PARALLEL_MAX_THREADS) {
        max_t = CJQ_PARALLEL_MAX_THREADS;
    }
    if (req_threads > 0) {
        max_t = req_threads > 32 ? 32 : req_threads;
    }
    size_t by_size = len / CJQ_PARALLEL_CHUNK_TARGET;
    if (by_size < 2) {
        by_size = 2;
    }
    uint32_t n = (by_size > max_t) ? max_t : (uint32_t)by_size;
    return n < 2 ? 1 : n;
}

// Verify that [line_start, line_end) contains one or more COMPLETE JSON values (or only ws).
// Rejects pretty-printed multi-line objects/arrays in O(first-line) time!
static bool line_is_complete_json(const char *line_start, const char *line_end,
                                  bool *out_non_empty) {
    const char *p = cjq_simd_skip_ws(line_start, line_end);
    if (p >= line_end) {
        if (out_non_empty != nullptr) {
            *out_non_empty = false;
        }
        return true;
    }
    if (out_non_empty != nullptr) {
        *out_non_empty = true;
    }
    if (!is_json_value_start((unsigned char)*p)) {
        return false;
    }
    while (p < line_end) {
        const char *ve = cjq_simd_skip_value(p, line_end);
        if (ve == nullptr) {
            return false;
        }
        p = cjq_simd_skip_ws(ve, line_end);
    }
    return true;
}

// Check if buffer looks like NDJSON and compute N newline-aligned chunks.
// Returns number of chunks (>= 2) if safe for parallel execution, else 0.
static uint32_t split_ndjson_chunks(const char *buf, size_t len, uint32_t target_chunks,
                                    const char **chunk_starts, size_t *chunk_lens) {
    const char *end = buf + len;
    const char *p = cjq_simd_skip_ws(buf, end);
    if (p >= end || !is_json_value_start((unsigned char)*p)) {
        return 0;
    }
    // Check first line completes a valid JSON value before '\n' (cap probe at 1 MiB so huge
    // single-line JSON documents don't pay a full-file memchr scan just to decline NDJSON!)
    size_t first_probe = (size_t)(end - p);
    if (first_probe > 1048576u) {
        first_probe = 1048576u;
    }
    const char *nl1 = cjq_simd_memchr(p, '\n', first_probe);
    if (nl1 == nullptr) {
        return 0;
    }
    bool non_empty1 = false;
    if (!line_is_complete_json(p, nl1, &non_empty1) || !non_empty1) {
        return 0;
    }
    // Check there is a second JSON value after nl1 and its line is also complete
    const char *p2 = cjq_simd_skip_ws(nl1 + 1, end);
    if (p2 >= end) {
        return 0;
    }
    const char *nl2 = cjq_simd_memchr(p2, '\n', (size_t)(end - p2));
    const char *line2_end = (nl2 != nullptr) ? nl2 : end;
    bool non_empty2 = false;
    if (!line_is_complete_json(p2, line2_end, &non_empty2) || !non_empty2) {
        return 0;
    }

    // Build newline-aligned chunk boundaries
    uint32_t count = 0;
    const char *cur = buf;
    for (uint32_t i = 0; i < target_chunks && cur < end; ++i) {
        const char *next_start = end;
        if (i + 1 < target_chunks) {
            size_t target_off = (len * (size_t)(i + 1)) / (size_t)target_chunks;
            const char *probe = buf + target_off;
            if (probe <= cur) {
                probe = cur;
            }
            if (probe < end) {
                const char *nl = cjq_simd_memchr(probe, '\n', (size_t)(end - probe));
                if (nl != nullptr && nl + 1 < end) {
                    next_start = nl + 1;
                }
            }
        }
        // Verify chunk boundary starts on a complete NDJSON line!
        if (count > 0) {
            const char *cs = cjq_simd_skip_ws(cur, next_start);
            if (cs < next_start) {
                const char *cnl = cjq_simd_memchr(cs, '\n', (size_t)(next_start - cs));
                const char *clend = (cnl != nullptr) ? cnl : next_start;
                if (!line_is_complete_json(cs, clend, nullptr)) {
                    return 0;
                }
            }
        }
        chunk_starts[count] = cur;
        chunk_lens[count] = (size_t)(next_start - cur);
        count++;
        cur = next_start;
    }
    return count >= 2 ? count : 0;
}

// --- Parallel Fast-Path Worker ---

typedef struct {
    alignas(CJQ_CACHE_LINE) const cjq_fast_plan_t *plan;
    const char *chunk;
    size_t chunk_len;
    const char *line_term;
    size_t line_term_len;
    bool raw_output0;
    fast_exec_state_t st;
} fast_worker_t;

static void *fast_worker_entry(void *arg) {
    fast_worker_t *w = (fast_worker_t *)arg;
    cjq_buf_init(&w->st.out);
    (void)cjq_buf_reserve(&w->st.out, 65536);
    cjq_arena_init(&w->st.leaf_arena, 16384);
    w->st.out_fd = -1;
    w->st.line_term = w->line_term;
    w->st.line_term_len = w->line_term_len;
    w->st.unbuffered = false;
    w->st.raw_output0 = w->raw_output0;

    (void)exec_fast_range(w->plan, w->chunk, w->chunk_len, &w->st);
    cjq_arena_destroy(&w->st.leaf_arena);
    return nullptr;
}

static bool spawn_worker(pthread_t *tid, void *(*fn)(void *), void *arg) {
    pthread_attr_t attr;
    if (pthread_attr_init(&attr) != 0) {
        return false;
    }
    (void)pthread_attr_setstacksize(&attr, 8u * 1024u * 1024u);
#ifdef __APPLE__
    (void)pthread_attr_set_qos_class_np(&attr, QOS_CLASS_USER_INTERACTIVE, 0);
#endif
    int rc = pthread_create(tid, &attr, fn, arg);
    (void)pthread_attr_destroy(&attr);
    return rc == 0;
}

bool cjq_fast_exec_buffer(const cjq_fast_plan_t *plan, const char *buf, size_t len, int out_fd,
                          const char *line_term, size_t line_term_len, bool unbuffered,
                          uint32_t threads, cjq_fast_result_t *res) {
    if (plan == nullptr || res == nullptr) {
        return false;
    }
    *res = (cjq_fast_result_t){.ok = true, .emitted_any = false, .last_truthy = false};
    if (len == 0) {
        return true;
    }
    bool raw_output0 = (line_term_len == 1 && line_term != nullptr && line_term[0] == '\0');

    // Parallel NDJSON path for large buffers (>= 2 MiB)
    uint32_t nworkers = unbuffered ? 1 : detect_num_workers(len, threads);
    if (nworkers >= 2) {
        const char *cstarts[32];
        size_t clens[32];
        uint32_t nchunks = split_ndjson_chunks(buf, len, nworkers, cstarts, clens);
        if (nchunks >= 2) {
            fast_worker_t *workers =
                (fast_worker_t *)aligned_alloc(CJQ_CACHE_LINE,
                                               ((nchunks * sizeof(fast_worker_t) +
                                                 CJQ_CACHE_LINE - 1) &
                                                ~(size_t)(CJQ_CACHE_LINE - 1)));
            if (workers != nullptr) {
                memset(workers, 0, nchunks * sizeof(fast_worker_t));
                pthread_t tids[32];
                bool spawned[32] = {};
                bool spawn_ok = true;
                for (uint32_t i = 0; i < nchunks; ++i) {
                    workers[i].plan = plan;
                    workers[i].chunk = cstarts[i];
                    workers[i].chunk_len = clens[i];
                    workers[i].line_term = line_term;
                    workers[i].line_term_len = line_term_len;
                    workers[i].raw_output0 = raw_output0;
                }
                for (uint32_t i = 1; i < nchunks; ++i) {
                    if (spawn_worker(&tids[i], fast_worker_entry, &workers[i])) {
                        spawned[i] = true;
                    } else {
                        spawn_ok = false;
                        break;
                    }
                }
                if (spawn_ok) {
                    (void)fast_worker_entry(&workers[0]);
                }
                for (uint32_t i = 1; i < nchunks; ++i) {
                    if (spawned[i]) {
                        (void)pthread_join(tids[i], nullptr);
                    }
                }
                bool all_ok = spawn_ok;
                for (uint32_t i = 0; i < nchunks; ++i) {
                    if (workers[i].st.had_error) {
                        all_ok = false;
                        break;
                    }
                }
                if (all_ok) {
                    bool pipe_broken = false;
                    for (uint32_t i = 0; i < nchunks; ++i) {
                        if (workers[i].st.out.len > 0 && !pipe_broken) {
                            if (!write_all_fd(out_fd, workers[i].st.out.data,
                                              workers[i].st.out.len, &pipe_broken)) {
                                res->ok = false;
                                snprintf(res->err_msg, sizeof(res->err_msg), "write error: %s",
                                         strerror(errno));
                                break;
                            }
                        }
                        if (workers[i].st.emitted_any) {
                            res->emitted_any = true;
                            res->last_truthy = workers[i].st.last_truthy;
                        }
                    }
                    for (uint32_t i = 0; i < nchunks; ++i) {
                        cjq_buf_destroy(&workers[i].st.out);
                    }
                    free(workers);
                    return true;
                }
                // Any worker failed before anything was written to out_fd -> clean fallback!
                for (uint32_t i = 0; i < nchunks; ++i) {
                    cjq_buf_destroy(&workers[i].st.out);
                }
                free(workers);
                return false;
            }
        }
    }

    // Single-threaded zero-DOM execution
    fast_exec_state_t st = {};
    cjq_buf_init(&st.out);
    if (!cjq_buf_reserve(&st.out, CJQ_OUT_FLUSH_THRESHOLD + 8192)) {
        return false;
    }
    cjq_arena_init(&st.leaf_arena, 16384);
    st.out_fd = out_fd;
    st.line_term = line_term;
    st.line_term_len = line_term_len;
    st.unbuffered = unbuffered;
    st.raw_output0 = raw_output0;

    const char *p = fast_skip_ws_inline(buf, buf + len);
    const char *end = buf + len;
    while (p < end) {
        const char *val_end = nullptr;
        if (CJQ_UNLIKELY(!exec_fast_top(plan, p, end, &st, &val_end))) {
            if (st.pipe_broken) {
                break;
            }
            // If nothing has been written to out_fd yet, fall back to general VM for exact errors!
            if (!st.flushed_any) {
                cjq_buf_destroy(&st.out);
                cjq_arena_destroy(&st.leaf_arena);
                return false;
            }
            (void)flush_state_out(&st);
            res->ok = false;
            res->emitted_any = st.emitted_any;
            res->last_truthy = st.last_truthy;
            snprintf(res->err_msg, sizeof(res->err_msg), "%s",
                     st.err_msg[0] ? st.err_msg : "runtime error");
            cjq_buf_destroy(&st.out);
            cjq_arena_destroy(&st.leaf_arena);
            return true;
        }
        p = fast_skip_ws_inline(val_end, end);
    }
    if (!st.pipe_broken && !flush_state_out(&st)) {
        if (!st.pipe_broken) {
            res->ok = false;
            snprintf(res->err_msg, sizeof(res->err_msg), "%s", st.err_msg);
        }
    }
    res->emitted_any = st.emitted_any;
    res->last_truthy = st.last_truthy;
    cjq_buf_destroy(&st.out);
    cjq_arena_destroy(&st.leaf_arena);
    return true;
}

// ============================================================================
// 256 KiB Chunked Streaming read() + Parallel pread() NDJSON Engines
// ============================================================================

static ssize_t read_some_fd(int fd, char *dst, size_t max_bytes) {
    for (;;) {
        ssize_t n = read(fd, dst, max_bytes);
        if (n < 0 && errno == EINTR) {
            continue;
        }
        return n;
    }
}

static ssize_t pread_all_fd(int fd, char *dst, size_t want, off_t off) {
    size_t got = 0;
    while (got < want) {
        ssize_t n = pread(fd, dst + got, want - got, off + (off_t)got);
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

// Cold-path check: determine whether [p, end) looks like a valid JSON prefix truncated at `end`
// (e.g. a multi-line JSON object/array crossing a 256 KiB chunk boundary) vs a true syntax error.
CJQ_COLD static bool is_truncated_json_at_end(const char *p, const char *end) {
    const char *cur = p;
    cjq_arena_t tmp;
    cjq_arena_init(&tmp, 4096);
    cjq_val_t v;
    char err[128] = {};
    cjq_parse_status_t pst = cjq_json_parse_one(&tmp, &cur, end, &v, err, sizeof(err));
    cjq_arena_destroy(&tmp);
    if (pst == CJQ_PARSE_OK) {
        return false; // complete JSON value (error was a runtime error, not truncation)
    }
    // Truncated if parser hit end-of-buffer before finding a syntax violation
    return cur >= end;
}

bool cjq_fast_exec_stream_fd(const cjq_fast_plan_t *plan, int fd, bool is_reg, int out_fd,
                             const char *line_term, size_t line_term_len, bool unbuffered,
                             cjq_buf_t *unconsumed, cjq_fast_result_t *res) {
    if (plan == nullptr || res == nullptr) {
        return false;
    }
    *res = (cjq_fast_result_t){.ok = true, .emitted_any = false, .last_truthy = false};

    if (is_reg) {
#ifdef __APPLE__
        (void)fcntl(fd, F_RDAHEAD, 1);
#elif defined(__linux__)
        (void)posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
#endif
    }

    size_t cap = CJQ_STREAM_BUF_SIZE;
    char *buf = (char *)malloc(cap + 64);
    if (buf == nullptr) {
        return false;
    }
    size_t filled = 0;
    bool eof = false;

    // Initial read: for regular files, one read() grabs 256 KiB; for pipes, read until a newline
    // or >= 4 KiB or EOF so we can classify NDJSON cleanly.
    while (filled < cap) {
        ssize_t n = read_some_fd(fd, buf + filled, cap - filled);
        if (n < 0) {
            free(buf);
            if (is_reg) {
                (void)lseek(fd, 0, SEEK_SET);
            }
            return false;
        }
        if (n == 0) {
            eof = true;
            break;
        }
        filled += (size_t)n;
        if (is_reg || filled >= 65536 || cjq_simd_memchr(buf, '\n', filled) != nullptr) {
            break;
        }
    }

    if (filled == 0 && eof) {
        free(buf);
        return true;
    }

    // Strip a single leading UTF-8 BOM at byte 0 of the stream
    size_t start_off = 0;
    if (filled >= 3 && (uint8_t)buf[0] == 0xEF && (uint8_t)buf[1] == 0xBB &&
        (uint8_t)buf[2] == 0xBF) {
        start_off = 3;
    }

    // If more data remains after the first chunk, verify the stream starts with complete single-line
    // JSON (NDJSON). For multi-line single documents (e.g. a 24 MiB JSON array `[\n...\n]`),
    // bail out cleanly BEFORE writing anything so caller can mmap/use whole-buffer SIMD!
    if (!eof) {
        const char *first_p = cjq_simd_skip_ws(buf + start_off, buf + filled);
        if (first_p < buf + filled) {
            const char *nl = cjq_simd_memchr(first_p, '\n', (size_t)((buf + filled) - first_p));
            if (nl != nullptr) {
                bool non_empty = false;
                if (!line_is_complete_json(first_p, nl, &non_empty) || !non_empty) {
                    if (is_reg) {
                        (void)lseek(fd, 0, SEEK_SET);
                        free(buf);
                    } else if (unconsumed != nullptr) {
                        unconsumed->data = buf;
                        unconsumed->len = filled;
                        unconsumed->cap = cap + 64;
                    } else {
                        free(buf);
                    }
                    return false;
                }
            }
        }
    }

    bool raw_output0 = (line_term_len == 1 && line_term != nullptr && line_term[0] == '\0');
    fast_exec_state_t st = {};
    cjq_buf_init(&st.out);
    if (!cjq_buf_reserve(&st.out, CJQ_OUT_FLUSH_THRESHOLD + 8192)) {
        if (is_reg) {
            (void)lseek(fd, 0, SEEK_SET);
            free(buf);
        } else if (unconsumed != nullptr) {
            unconsumed->data = buf;
            unconsumed->len = filled;
            unconsumed->cap = cap + 64;
        } else {
            free(buf);
        }
        return false;
    }
    cjq_arena_init(&st.leaf_arena, 16384);
    st.out_fd = out_fd;
    st.line_term = line_term;
    st.line_term_len = line_term_len;
    st.unbuffered = unbuffered;
    st.raw_output0 = raw_output0;

    size_t total_consumed = 0;

    for (;;) {
        // Zero 64 bytes of SIMD safety tail padding
        memset(buf + filled, 0, 64);

        const char *chunk_start = buf + start_off;
        const char *chunk_end = nullptr;
        if (eof) {
            chunk_end = buf + filled;
        } else {
            const char *last_nl = cjq_simd_memrchr(chunk_start, '\n', filled - start_off);
            if (CJQ_LIKELY(last_nl != nullptr)) {
                chunk_end = last_nl + 1;
            } else {
                // Single line exceeds current chunk buffer -> grow dynamically!
                if (filled == cap) {
                    size_t new_cap = cap * 2;
                    if (new_cap < cap) {
                        snprintf(res->err_msg, sizeof(res->err_msg), "input line too large");
                        res->ok = false;
                        break;
                    }
                    char *nb = (char *)realloc(buf, new_cap + 64);
                    if (nb == nullptr) {
                        snprintf(res->err_msg, sizeof(res->err_msg), "out of memory");
                        res->ok = false;
                        break;
                    }
                    buf = nb;
                    cap = new_cap;
                }
                ssize_t n = read_some_fd(fd, buf + filled, cap - filled);
                if (n < 0) {
                    snprintf(res->err_msg, sizeof(res->err_msg), "read error: %s", strerror(errno));
                    res->ok = false;
                    break;
                }
                if (n == 0) {
                    eof = true;
                } else {
                    filled += (size_t)n;
                }
                continue;
            }
        }

        const char *p = fast_skip_ws_inline(chunk_start, chunk_end);
        bool carry_partial = false;
        while (p < chunk_end) {
            const char *val_start = p;
            size_t out_len_before = st.out.len;
            const char *val_end = nullptr;
            if (CJQ_UNLIKELY(!exec_fast_top(plan, p, chunk_end, &st, &val_end))) {
                if (st.pipe_broken) {
                    break;
                }
                if (!eof && is_truncated_json_at_end(val_start, chunk_end)) {
                    // Multi-line JSON value spans across chunk_end: carry it into next read()!
                    st.out.len = out_len_before;
                    st.had_error = false;
                    st.err_msg[0] = '\0';
                    p = val_start;
                    carry_partial = true;
                    break;
                }
                // Genuine error: if nothing flushed yet and we can rewind/hand back, fall back to VM
                if (!st.flushed_any && (is_reg || total_consumed == 0)) {
                    cjq_buf_destroy(&st.out);
                    cjq_arena_destroy(&st.leaf_arena);
                    if (is_reg) {
                        (void)lseek(fd, 0, SEEK_SET);
                        free(buf);
                    } else if (unconsumed != nullptr) {
                        unconsumed->data = buf;
                        unconsumed->len = filled;
                        unconsumed->cap = cap + 64;
                    } else {
                        free(buf);
                    }
                    return false;
                }
                (void)flush_state_out(&st);
                res->ok = false;
                res->emitted_any = st.emitted_any;
                res->last_truthy = st.last_truthy;
                snprintf(res->err_msg, sizeof(res->err_msg), "%s",
                         st.err_msg[0] ? st.err_msg : "runtime error");
                cjq_buf_destroy(&st.out);
                cjq_arena_destroy(&st.leaf_arena);
                free(buf);
                return true;
            }
            p = fast_skip_ws_inline(val_end, chunk_end);
        }

        if (st.pipe_broken) {
            break;
        }

        size_t consumed = (size_t)(p - buf);
        if (consumed > 0) {
            size_t rem = filled - consumed;
            if (rem > 0) {
                memmove(buf, buf + consumed, rem);
            }
            filled = rem;
            total_consumed += consumed;
            start_off = 0;
        } else if (carry_partial && filled == cap) {
            size_t new_cap = cap * 2;
            if (new_cap < cap) {
                snprintf(res->err_msg, sizeof(res->err_msg), "input value too large");
                res->ok = false;
                break;
            }
            char *nb = (char *)realloc(buf, new_cap + 64);
            if (nb == nullptr) {
                snprintf(res->err_msg, sizeof(res->err_msg), "out of memory");
                res->ok = false;
                break;
            }
            buf = nb;
            cap = new_cap;
        }

        if (eof && !carry_partial) {
            break;
        }

        ssize_t n = read_some_fd(fd, buf + filled, cap - filled);
        if (n < 0) {
            snprintf(res->err_msg, sizeof(res->err_msg), "read error: %s", strerror(errno));
            res->ok = false;
            break;
        }
        if (n == 0) {
            eof = true;
        } else {
            filled += (size_t)n;
        }
    }

    if (res->ok && !st.pipe_broken && !flush_state_out(&st)) {
        if (!st.pipe_broken) {
            res->ok = false;
            snprintf(res->err_msg, sizeof(res->err_msg), "%s", st.err_msg);
        }
    }
    res->emitted_any = st.emitted_any;
    res->last_truthy = st.last_truthy;
    cjq_buf_destroy(&st.out);
    cjq_arena_destroy(&st.leaf_arena);
    free(buf);
    return true;
}

// --- Parallel pread() Fast-Path Worker (low RSS + zero whole-file mmap faults) ---

typedef struct {
    alignas(CJQ_CACHE_LINE) const cjq_fast_plan_t *plan;
    int fd;
    size_t off_start;
    size_t off_end;
    const char *line_term;
    size_t line_term_len;
    bool raw_output0;
    fast_exec_state_t st;
} fast_pread_worker_t;

static void *fast_pread_worker_entry(void *arg) {
    fast_pread_worker_t *w = (fast_pread_worker_t *)arg;
    cjq_buf_init(&w->st.out);
    (void)cjq_buf_reserve(&w->st.out, 65536);
    cjq_arena_init(&w->st.leaf_arena, 16384);
    w->st.out_fd = -1;
    w->st.line_term = w->line_term;
    w->st.line_term_len = w->line_term_len;
    w->st.unbuffered = false;
    w->st.raw_output0 = w->raw_output0;

    size_t cap = CJQ_STREAM_BUF_SIZE;
    char *buf = (char *)malloc(cap + 64);
    if (buf == nullptr) {
        w->st.had_error = true;
        cjq_arena_destroy(&w->st.leaf_arena);
        return nullptr;
    }

    size_t cur_off = w->off_start;
    size_t filled = 0;
    while (cur_off < w->off_end || filled > 0) {
        if (cur_off < w->off_end) {
            size_t avail = cap - filled;
            size_t rem_file = w->off_end - cur_off;
            size_t want = avail < rem_file ? avail : rem_file;
            if (want > 0) {
                ssize_t n = pread_all_fd(w->fd, buf + filled, want, (off_t)cur_off);
                if (n < 0) {
                    w->st.had_error = true;
                    break;
                }
                filled += (size_t)n;
                cur_off += (size_t)n;
            }
        }

        bool at_end = (cur_off >= w->off_end);
        memset(buf + filled, 0, 64);

        const char *chunk_end = nullptr;
        if (at_end) {
            chunk_end = buf + filled;
        } else {
            const char *last_nl = cjq_simd_memrchr(buf, '\n', filled);
            if (CJQ_LIKELY(last_nl != nullptr)) {
                chunk_end = last_nl + 1;
            } else {
                // Single line > cap: grow buffer
                size_t new_cap = cap * 2;
                char *nb = (char *)realloc(buf, new_cap + 64);
                if (nb == nullptr) {
                    w->st.had_error = true;
                    break;
                }
                buf = nb;
                cap = new_cap;
                continue;
            }
        }

        if (!exec_fast_range(w->plan, buf, (size_t)(chunk_end - buf), &w->st)) {
            w->st.had_error = true;
            break;
        }

        size_t consumed = (size_t)(chunk_end - buf);
        size_t rem = filled - consumed;
        if (rem > 0) {
            memmove(buf, buf + consumed, rem);
        }
        filled = rem;
        if (at_end && filled == 0) {
            break;
        }
    }

    free(buf);
    cjq_arena_destroy(&w->st.leaf_arena);
    return nullptr;
}

bool cjq_fast_exec_parallel_fd(const cjq_fast_plan_t *plan, int fd, size_t file_size, int out_fd,
                               const char *line_term, size_t line_term_len, uint32_t threads,
                               cjq_fast_result_t *res) {
    if (plan == nullptr || res == nullptr || file_size < CJQ_PARALLEL_MIN_BYTES) {
        return false;
    }
    uint32_t nworkers = detect_num_workers(file_size, threads);
    if (nworkers < 2) {
        return false;
    }

    // Probe head of file to check BOM + verify NDJSON (first 2 lines complete JSON)
    char probe[8192];
    size_t probe_want = file_size < sizeof(probe) ? file_size : sizeof(probe);
    ssize_t pn = pread_all_fd(fd, probe, probe_want, 0);
    if (pn <= 0) {
        return false;
    }
    size_t plen = (size_t)pn;
    size_t bom_off = 0;
    if (plen >= 3 && (uint8_t)probe[0] == 0xEF && (uint8_t)probe[1] == 0xBB &&
        (uint8_t)probe[2] == 0xBF) {
        bom_off = 3;
    }

    const char *pend = probe + plen;
    const char *p1 = cjq_simd_skip_ws(probe + bom_off, pend);
    if (p1 >= pend || !is_json_value_start((unsigned char)*p1)) {
        return false;
    }
    const char *nl1 = cjq_simd_memchr(p1, '\n', (size_t)(pend - p1));
    if (nl1 == nullptr) {
        return false;
    }
    bool ne1 = false;
    if (!line_is_complete_json(p1, nl1, &ne1) || !ne1) {
        return false;
    }
    const char *p2 = cjq_simd_skip_ws(nl1 + 1, pend);
    if (p2 >= pend) {
        return false;
    }
    const char *nl2 = cjq_simd_memchr(p2, '\n', (size_t)(pend - p2));
    if (nl2 == nullptr) {
        return false;
    }
    bool ne2 = false;
    if (!line_is_complete_json(p2, nl2, &ne2) || !ne2) {
        return false;
    }

    // Compute newline-aligned file offset ranges [starts[i], ends[i]) via tiny pread() windows
    size_t starts[32];
    size_t ends[32];
    uint32_t nchunks = 0;
    size_t cur = bom_off;
    size_t payload = file_size - bom_off;
    char win[8192];

    for (uint32_t i = 0; i < nworkers && cur < file_size; ++i) {
        size_t next_off = file_size;
        if (i + 1 < nworkers) {
            size_t target = bom_off + (payload * (size_t)(i + 1)) / (size_t)nworkers;
            if (target <= cur) {
                target = cur;
            }
            if (target < file_size) {
                size_t wwant = (file_size - target) < sizeof(win) ? (file_size - target) : sizeof(win);
                ssize_t wn = pread_all_fd(fd, win, wwant, (off_t)target);
                if (wn <= 0) {
                    return false;
                }
                const char *nl = cjq_simd_memchr(win, '\n', (size_t)wn);
                if (nl == nullptr) {
                    return false; // very long line at split point -> fall back to mmap/stream
                }
                size_t after_nl = (size_t)((nl + 1) - win);
                if (target + after_nl < file_size) {
                    next_off = target + after_nl;
                    // Verify line starting at next_off is complete JSON!
                    const char *cs = cjq_simd_skip_ws(win + after_nl, win + (size_t)wn);
                    if (cs < win + (size_t)wn) {
                        const char *cnl = cjq_simd_memchr(cs, '\n', (size_t)((win + (size_t)wn) - cs));
                        if (cnl != nullptr && !line_is_complete_json(cs, cnl, nullptr)) {
                            return false;
                        }
                    }
                }
            }
        }
        starts[nchunks] = cur;
        ends[nchunks] = next_off;
        nchunks++;
        cur = next_off;
    }
    if (nchunks < 2) {
        return false;
    }

    size_t alloc_sz = ((nchunks * sizeof(fast_pread_worker_t) + CJQ_CACHE_LINE - 1) &
                       ~(size_t)(CJQ_CACHE_LINE - 1));
    fast_pread_worker_t *workers = (fast_pread_worker_t *)aligned_alloc(CJQ_CACHE_LINE, alloc_sz);
    if (workers == nullptr) {
        return false;
    }
    memset(workers, 0, nchunks * sizeof(fast_pread_worker_t));

    bool raw_output0 = (line_term_len == 1 && line_term != nullptr && line_term[0] == '\0');
    pthread_t tids[32];
    bool spawned[32] = {};
    bool spawn_ok = true;

    for (uint32_t i = 0; i < nchunks; ++i) {
        workers[i].plan = plan;
        workers[i].fd = fd;
        workers[i].off_start = starts[i];
        workers[i].off_end = ends[i];
        workers[i].line_term = line_term;
        workers[i].line_term_len = line_term_len;
        workers[i].raw_output0 = raw_output0;
    }
    for (uint32_t i = 1; i < nchunks; ++i) {
        if (spawn_worker(&tids[i], fast_pread_worker_entry, &workers[i])) {
            spawned[i] = true;
        } else {
            spawn_ok = false;
            break;
        }
    }
    if (spawn_ok) {
        (void)fast_pread_worker_entry(&workers[0]);
    }
    for (uint32_t i = 1; i < nchunks; ++i) {
        if (spawned[i]) {
            (void)pthread_join(tids[i], nullptr);
        }
    }

    bool all_ok = spawn_ok;
    for (uint32_t i = 0; i < nchunks; ++i) {
        if (workers[i].st.had_error) {
            all_ok = false;
            break;
        }
    }

    if (all_ok) {
        *res = (cjq_fast_result_t){.ok = true, .emitted_any = false, .last_truthy = false};
        bool pipe_broken = false;
        for (uint32_t i = 0; i < nchunks; ++i) {
            if (workers[i].st.out.len > 0 && !pipe_broken) {
                if (!write_all_fd(out_fd, workers[i].st.out.data, workers[i].st.out.len,
                                  &pipe_broken)) {
                    res->ok = false;
                    snprintf(res->err_msg, sizeof(res->err_msg), "write error: %s", strerror(errno));
                    break;
                }
            }
            if (workers[i].st.emitted_any) {
                res->emitted_any = true;
                res->last_truthy = workers[i].st.last_truthy;
            }
        }
    }

    for (uint32_t i = 0; i < nchunks; ++i) {
        cjq_buf_destroy(&workers[i].st.out);
    }
    free(workers);
    return all_ok;
}

// ============================================================================
// Parallel General-VM NDJSON Evaluator (`cjq_parallel_ndjson_eval`)
// ============================================================================

typedef struct {
    bool uses_unsafe_io; // input, inputs, halt, halt_error, debug, stderr
    bool uses_var;       // $x, $ENV, $ARGS
} ast_scan_info_t;

static void scan_ast_for_parallel(const cjq_ast_t *node, ast_scan_info_t *info) {
    if (node == nullptr || info->uses_unsafe_io) {
        return;
    }
    switch (node->kind) {
    case CJQ_AST_IDENTITY:
    case CJQ_AST_RECURSE:
    case CJQ_AST_LIT:
        return;
    case CJQ_AST_VAR:
        info->uses_var = true;
        return;
    case CJQ_AST_PIPE:
    case CJQ_AST_COMMA:
        scan_ast_for_parallel(node->u.pair.lhs, info);
        scan_ast_for_parallel(node->u.pair.rhs, info);
        return;
    case CJQ_AST_FIELD:
        scan_ast_for_parallel(node->u.field.base, info);
        return;
    case CJQ_AST_INDEX:
        scan_ast_for_parallel(node->u.index.base, info);
        scan_ast_for_parallel(node->u.index.idx, info);
        return;
    case CJQ_AST_SLICE:
        scan_ast_for_parallel(node->u.slice.base, info);
        scan_ast_for_parallel(node->u.slice.start, info);
        scan_ast_for_parallel(node->u.slice.end, info);
        return;
    case CJQ_AST_ITER:
        scan_ast_for_parallel(node->u.iter.base, info);
        return;
    case CJQ_AST_ARR:
        scan_ast_for_parallel(node->u.arr.inner, info);
        return;
    case CJQ_AST_OBJ:
        for (uint32_t i = 0; i < node->u.obj.count; ++i) {
            if (node->u.obj.entries[i].key_is_var) {
                info->uses_var = true;
            }
            scan_ast_for_parallel(node->u.obj.entries[i].key, info);
            scan_ast_for_parallel(node->u.obj.entries[i].val, info);
        }
        return;
    case CJQ_AST_UNOP:
        scan_ast_for_parallel(node->u.unop.arg, info);
        return;
    case CJQ_AST_BINOP:
        scan_ast_for_parallel(node->u.binop.lhs, info);
        scan_ast_for_parallel(node->u.binop.rhs, info);
        return;
    case CJQ_AST_ASSIGN:
        scan_ast_for_parallel(node->u.assign.path, info);
        scan_ast_for_parallel(node->u.assign.rhs, info);
        return;
    case CJQ_AST_IF:
        scan_ast_for_parallel(node->u.if_expr.cond, info);
        scan_ast_for_parallel(node->u.if_expr.then_br, info);
        scan_ast_for_parallel(node->u.if_expr.else_br, info);
        return;
    case CJQ_AST_TRY:
        scan_ast_for_parallel(node->u.try_expr.body, info);
        scan_ast_for_parallel(node->u.try_expr.handler, info);
        return;
    case CJQ_AST_AS:
        info->uses_var = true;
        scan_ast_for_parallel(node->u.as_expr.expr, info);
        scan_ast_for_parallel(node->u.as_expr.body, info);
        return;
    case CJQ_AST_REDUCE:
        info->uses_var = true;
        scan_ast_for_parallel(node->u.reduce.expr, info);
        scan_ast_for_parallel(node->u.reduce.init, info);
        scan_ast_for_parallel(node->u.reduce.update, info);
        return;
    case CJQ_AST_FOREACH:
        info->uses_var = true;
        scan_ast_for_parallel(node->u.foreach_e.expr, info);
        scan_ast_for_parallel(node->u.foreach_e.init, info);
        scan_ast_for_parallel(node->u.foreach_e.update, info);
        scan_ast_for_parallel(node->u.foreach_e.extract, info);
        return;
    case CJQ_AST_DEF:
        scan_ast_for_parallel(node->u.def.body, info);
        scan_ast_for_parallel(node->u.def.rest, info);
        return;
    case CJQ_AST_CALL: {
        const char *nm = node->u.call.name;
        uint32_t nl = node->u.call.name_len;
        if ((nl == 5 && memcmp(nm, "input", 5) == 0) ||
            (nl == 6 && memcmp(nm, "inputs", 6) == 0) ||
            (nl == 4 && memcmp(nm, "halt", 4) == 0) ||
            (nl == 10 && memcmp(nm, "halt_error", 10) == 0) ||
            (nl == 5 && memcmp(nm, "debug", 5) == 0) ||
            (nl == 6 && memcmp(nm, "stderr", 6) == 0) ||
            (nl == 14 && memcmp(nm, "input_filename", 14) == 0) ||
            (nl == 17 && memcmp(nm, "input_line_number", 17) == 0)) {
            info->uses_unsafe_io = true;
            return;
        }
        for (uint32_t i = 0; i < node->u.call.arg_count; ++i) {
            scan_ast_for_parallel(node->u.call.args[i], info);
        }
        return;
    }
    case CJQ_AST_STR_INTERP:
        for (uint32_t i = 0; i < node->u.interp.count; ++i) {
            scan_ast_for_parallel(node->u.interp.parts[i], info);
        }
        return;
    case CJQ_AST_FORMAT:
        scan_ast_for_parallel(node->u.fmt.str, info);
        return;
    case CJQ_AST_LABEL:
        scan_ast_for_parallel(node->u.label.body, info);
        return;
    case CJQ_AST_BREAK:
        return;
    }
}

static cjq_var_bind_t *clone_globals_into_arena(cjq_arena_t *a, const cjq_var_bind_t *src) {
    if (src == nullptr) {
        return nullptr;
    }
    cjq_var_bind_t *prev_copy = clone_globals_into_arena(a, src->prev);
    cjq_var_bind_t *node = (cjq_var_bind_t *)cjq_arena_alloc(a, sizeof(cjq_var_bind_t));
    if (node == nullptr) {
        return nullptr;
    }
    char *ncopy = cjq_arena_strndup(a, src->name, src->len);
    if (ncopy == nullptr) {
        return nullptr;
    }
    node->name = ncopy;
    node->len = src->len;
    node->val = cjq_val_clone(a, src->val);
    node->prev = prev_copy;
    return node;
}

typedef struct {
    alignas(CJQ_CACHE_LINE) const cjq_ast_t *ast;
    const cjq_fmt_opts_t *fmt_opts;
    cjq_var_bind_t *globals; // pre-cloned per-worker (or nullptr) — 100% TSan-clean!
    cjq_arena_t globals_arena;
    const char *chunk;
    size_t chunk_len;
    const char *line_term;
    size_t line_term_len;
    bool raw_output0;

    cjq_buf_t out;
    bool ok;
    bool emitted_any;
    bool last_truthy;
} vm_worker_t;

static bool vm_worker_emit(cjq_val_t val, void *udata) {
    vm_worker_t *w = (vm_worker_t *)udata;
    if (w->raw_output0 && val.kind == CJQ_STR &&
        memchr(val.u.str->ptr, '\0', val.u.str->len) != nullptr) {
        w->ok = false;
        return false;
    }
    if (!cjq_val_fmt(&w->out, val, w->fmt_opts)) {
        w->ok = false;
        return false;
    }
    if (w->line_term_len > 0 && !cjq_buf_append(&w->out, w->line_term, w->line_term_len)) {
        w->ok = false;
        return false;
    }
    w->emitted_any = true;
    w->last_truthy = cjq_val_truthy(val);
    return true;
}

static void *vm_worker_entry(void *arg) {
    vm_worker_t *w = (vm_worker_t *)arg;
    cjq_buf_init(&w->out);
    (void)cjq_buf_reserve(&w->out, 65536);
    w->ok = true;

    cjq_arena_t doc_arena;
    cjq_arena_init(&doc_arena, 65536);

    const char *p = w->chunk;
    const char *end = w->chunk + w->chunk_len;
    char perr[128] = {};
    while (p < end) {
        cjq_val_t doc;
        cjq_parse_status_t pst = cjq_json_parse_one(&doc_arena, &p, end, &doc, perr, sizeof(perr));
        if (pst == CJQ_PARSE_EOF) {
            break;
        }
        if (pst == CJQ_PARSE_ERR) {
            w->ok = false;
            break;
        }
        cjq_eval_ctx_t ctx;
        cjq_eval_ctx_init(&ctx, &doc_arena, w->globals);
        if (!cjq_eval(&ctx, w->ast, doc, vm_worker_emit, w) || ctx.has_error || ctx.is_halted ||
            !w->ok) {
            w->ok = false;
            break;
        }
        cjq_arena_reset(&doc_arena);
    }

    cjq_arena_destroy(&doc_arena);
    return nullptr;
}

bool cjq_parallel_ndjson_eval(const cjq_ast_t *ast, const char *buf, size_t len,
                              const cjq_fmt_opts_t *fmt_opts, cjq_var_bind_t *globals, int out_fd,
                              const char *line_term, size_t line_term_len, uint32_t threads,
                              cjq_fast_result_t *res) {
    if (ast == nullptr || buf == nullptr || fmt_opts == nullptr || res == nullptr) {
        return false;
    }
    uint32_t nworkers = detect_num_workers(len, threads);
    if (nworkers < 2) {
        return false;
    }
    ast_scan_info_t info = {};
    scan_ast_for_parallel(ast, &info);
    if (info.uses_unsafe_io) {
        return false;
    }

    const char *cstarts[32];
    size_t clens[32];
    uint32_t nchunks = split_ndjson_chunks(buf, len, nworkers, cstarts, clens);
    if (nchunks < 2) {
        return false;
    }

    size_t alloc_sz =
        ((nchunks * sizeof(vm_worker_t) + CJQ_CACHE_LINE - 1) & ~(size_t)(CJQ_CACHE_LINE - 1));
    vm_worker_t *workers = (vm_worker_t *)aligned_alloc(CJQ_CACHE_LINE, alloc_sz);
    if (workers == nullptr) {
        return false;
    }
    memset(workers, 0, nchunks * sizeof(vm_worker_t));

    bool raw_output0 = (line_term_len == 1 && line_term != nullptr && line_term[0] == '\0');
    bool prep_ok = true;
    for (uint32_t i = 0; i < nchunks; ++i) {
        workers[i].ast = ast;
        workers[i].fmt_opts = fmt_opts;
        workers[i].chunk = cstarts[i];
        workers[i].chunk_len = clens[i];
        workers[i].line_term = line_term;
        workers[i].line_term_len = line_term_len;
        workers[i].raw_output0 = raw_output0;
        cjq_arena_init(&workers[i].globals_arena, 4096);
        if (info.uses_var && globals != nullptr) {
            workers[i].globals = clone_globals_into_arena(&workers[i].globals_arena, globals);
            if (workers[i].globals == nullptr) {
                prep_ok = false;
                break;
            }
        }
    }

    pthread_t tids[32];
    bool spawned[32] = {};
    bool spawn_ok = prep_ok;
    if (spawn_ok) {
        for (uint32_t i = 1; i < nchunks; ++i) {
            if (spawn_worker(&tids[i], vm_worker_entry, &workers[i])) {
                spawned[i] = true;
            } else {
                spawn_ok = false;
                break;
            }
        }
        if (spawn_ok) {
            (void)vm_worker_entry(&workers[0]);
        }
        for (uint32_t i = 1; i < nchunks; ++i) {
            if (spawned[i]) {
                (void)pthread_join(tids[i], nullptr);
            }
        }
    }

    bool all_ok = spawn_ok;
    for (uint32_t i = 0; i < nchunks; ++i) {
        if (!workers[i].ok) {
            all_ok = false;
            break;
        }
    }

    if (all_ok) {
        *res = (cjq_fast_result_t){.ok = true, .emitted_any = false, .last_truthy = false};
        bool pipe_broken = false;
        for (uint32_t i = 0; i < nchunks; ++i) {
            if (workers[i].out.len > 0 && !pipe_broken) {
                if (!write_all_fd(out_fd, workers[i].out.data, workers[i].out.len, &pipe_broken)) {
                    res->ok = false;
                    snprintf(res->err_msg, sizeof(res->err_msg), "write error: %s", strerror(errno));
                    break;
                }
            }
            if (workers[i].emitted_any) {
                res->emitted_any = true;
                res->last_truthy = workers[i].last_truthy;
            }
        }
    }

    for (uint32_t i = 0; i < nchunks; ++i) {
        cjq_buf_destroy(&workers[i].out);
        cjq_arena_destroy(&workers[i].globals_arena);
    }
    free(workers);
    return all_ok;
}
