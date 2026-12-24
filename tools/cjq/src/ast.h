#pragma once

#include "common.h"
#include "val.h"

typedef enum : uint8_t {
    CJQ_AST_IDENTITY = 0,     // .
    CJQ_AST_RECURSE,          // ..
    CJQ_AST_LIT,              // null, bool, number, string
    CJQ_AST_VAR,              // $x
    CJQ_AST_PIPE,             // a | b
    CJQ_AST_COMMA,            // a, b
    CJQ_AST_FIELD,            // .foo (or base.foo)
    CJQ_AST_INDEX,            // base[idx]
    CJQ_AST_SLICE,            // base[start:end]
    CJQ_AST_ITER,             // base[]
    CJQ_AST_ARR,              // [expr]
    CJQ_AST_OBJ,              // {k: v, ...}
    CJQ_AST_UNOP,             // -a
    CJQ_AST_BINOP,            // + - * / % == != < <= > >= and or //
    CJQ_AST_ASSIGN,           // = |= += -= *= /= %= //=
    CJQ_AST_IF,               // if C then T else E end
    CJQ_AST_TRY,              // try E catch H
    CJQ_AST_AS,               // E as PAT | BODY
    CJQ_AST_REDUCE,           // reduce E as PAT (INIT; UPDATE)
    CJQ_AST_FOREACH,          // foreach E as PAT (INIT; UPDATE [; EXTRACT])
    CJQ_AST_DEF,              // def name(params): body; rest
    CJQ_AST_CALL,             // func or func(arg1; arg2)
    CJQ_AST_STR_INTERP,       // "a \(expr) b"
    CJQ_AST_FORMAT,           // @text, @json, @uri, @csv, @tsv, @html, @sh, @base64, @base64d
    CJQ_AST_LABEL,            // label $x | body
    CJQ_AST_BREAK,            // break $x
} cjq_ast_kind_t;

typedef enum : uint8_t {
    CJQ_OP_ADD = 0,
    CJQ_OP_SUB,
    CJQ_OP_MUL,
    CJQ_OP_DIV,
    CJQ_OP_MOD,
    CJQ_OP_EQ,
    CJQ_OP_NE,
    CJQ_OP_LT,
    CJQ_OP_LE,
    CJQ_OP_GT,
    CJQ_OP_GE,
    CJQ_OP_AND,
    CJQ_OP_OR,
    CJQ_OP_ALT, // //
} cjq_binop_t;

typedef enum : uint8_t {
    CJQ_ASSIGN_SET = 0, // =
    CJQ_ASSIGN_UPDATE,  // |=
    CJQ_ASSIGN_ADD,     // +=
    CJQ_ASSIGN_SUB,     // -=
    CJQ_ASSIGN_MUL,     // *=
    CJQ_ASSIGN_DIV,     // /=
    CJQ_ASSIGN_MOD,     // %=
    CJQ_ASSIGN_ALT,     // //=
} cjq_assign_op_t;

typedef struct cjq_ast cjq_ast_t;

// Destructuring pattern for `as` / `reduce` / `foreach`
typedef enum : uint8_t {
    CJQ_PAT_VAR = 0,
    CJQ_PAT_ARR,
    CJQ_PAT_OBJ,
} cjq_pat_kind_t;

typedef struct cjq_pat cjq_pat_t;

typedef struct {
    const char *key;
    uint32_t key_len;
    cjq_ast_t *key_expr; // non-null for computed {(expr): $v}
    cjq_pat_t *val_pat;
    const char *bind_var; // shorthand {$a} binds key "a" to $a
    uint32_t bind_var_len;
} cjq_pat_obj_entry_t;

struct cjq_pat {
    cjq_pat_kind_t kind;
    union {
        struct { const char *name; uint32_t len; } var;
        struct { cjq_pat_t **elems; uint32_t count; } arr;
        struct { cjq_pat_obj_entry_t *entries; uint32_t count; } obj;
    } u;
};

typedef struct {
    cjq_ast_t *key; // literal string, identifier, or computed (expr)
    cjq_ast_t *val; // nullptr for shorthand {a} or {$a}
    bool key_is_var;
} cjq_obj_entry_t;

typedef struct {
    const char *name;
    uint32_t len;
    bool is_var; // $param vs filter param
} cjq_param_t;

struct cjq_ast {
    cjq_ast_kind_t kind;
    bool optional; // trailing '?'
    union {
        cjq_val_t lit;
        struct { const char *name; uint32_t len; } var;
        struct { cjq_ast_t *lhs; cjq_ast_t *rhs; } pair;
        struct { cjq_ast_t *base; const char *name; uint32_t len; } field;
        struct { cjq_ast_t *base; cjq_ast_t *idx; } index;
        struct { cjq_ast_t *base; cjq_ast_t *start; cjq_ast_t *end; } slice;
        struct { cjq_ast_t *base; } iter;
        struct { cjq_ast_t *inner; } arr;
        struct { cjq_obj_entry_t *entries; uint32_t count; } obj;
        struct { cjq_ast_t *arg; } unop;
        struct { cjq_binop_t op; cjq_ast_t *lhs; cjq_ast_t *rhs; } binop;
        struct { cjq_assign_op_t op; cjq_ast_t *path; cjq_ast_t *rhs; } assign;
        struct { cjq_ast_t *cond; cjq_ast_t *then_br; cjq_ast_t *else_br; } if_expr;
        struct { cjq_ast_t *body; cjq_ast_t *handler; } try_expr;
        struct { cjq_ast_t *expr; cjq_pat_t *pat; cjq_ast_t *body; } as_expr;
        struct { cjq_ast_t *expr; cjq_pat_t *pat; cjq_ast_t *init; cjq_ast_t *update; } reduce;
        struct { cjq_ast_t *expr; cjq_pat_t *pat; cjq_ast_t *init; cjq_ast_t *update; cjq_ast_t *extract; } foreach_e;
        struct {
            const char *name;
            uint32_t name_len;
            cjq_param_t *params;
            uint32_t param_count;
            cjq_ast_t *body;
            cjq_ast_t *rest;
        } def;
        struct {
            const char *name;
            uint32_t name_len;
            cjq_ast_t **args;
            uint32_t arg_count;
        } call;
        struct { cjq_ast_t **parts; uint32_t count; } interp;
        struct { const char *name; uint32_t len; cjq_ast_t *str; } fmt;
        struct { const char *name; uint32_t len; cjq_ast_t *body; } label;
    } u;
};

// Parse a jq filter program into an AST allocated in `a`.
// Returns nullptr and writes message to err_buf on syntax error.
cjq_ast_t *cjq_filter_parse(cjq_arena_t *a, const char *src, size_t len, char *err_buf,
                            size_t err_cap);
