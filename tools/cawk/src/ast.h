#pragma once

#include "common.h"

typedef enum : uint8_t {
    CAWK_EXPR_NUM = 0,
    CAWK_EXPR_STR,
    CAWK_EXPR_REGEX,     // /re/ (evaluates as $0 ~ /re/ in expression context)
    CAWK_EXPR_VAR,       // scalar variable
    CAWK_EXPR_FIELD,     // $expr
    CAWK_EXPR_ARR_ELEM,  // arr[idx_expr]
    CAWK_EXPR_IN,        // idx_expr in arr
    CAWK_EXPR_UNOP,      // ! + -
    CAWK_EXPR_INCDEC,    // ++x --x x++ x--
    CAWK_EXPR_BINOP,     // + - * / % ^ == != < <= > >= ~ !~ && || concat
    CAWK_EXPR_TERNARY,   // c ? t : f
    CAWK_EXPR_ASSIGN,    // = += -= *= /= %= ^=
    CAWK_EXPR_CALL,      // builtin or user function call
    CAWK_EXPR_GETLINE,   // getline [var] [< file | cmd | getline]
} cawk_expr_kind_t;

typedef enum : uint8_t {
    CAWK_OP_ADD = 0,
    CAWK_OP_SUB,
    CAWK_OP_MUL,
    CAWK_OP_DIV,
    CAWK_OP_MOD,
    CAWK_OP_POW,
    CAWK_OP_EQ,
    CAWK_OP_NE,
    CAWK_OP_LT,
    CAWK_OP_LE,
    CAWK_OP_GT,
    CAWK_OP_GE,
    CAWK_OP_MATCH,
    CAWK_OP_NMATCH,
    CAWK_OP_AND,
    CAWK_OP_OR,
    CAWK_OP_CONCAT,
    CAWK_OP_NOT,
    CAWK_OP_NEG,
    CAWK_OP_POS,
} cawk_op_t;

typedef enum : uint8_t {
    CAWK_REDIR_NONE = 0,
    CAWK_REDIR_TRUNC,  // >
    CAWK_REDIR_APPEND, // >>
    CAWK_REDIR_PIPE,   // |
    CAWK_REDIR_INFILE, // < (getline)
    CAWK_REDIR_INPIPE, // cmd | getline
} cawk_redir_t;

typedef struct cawk_expr cawk_expr_t;
typedef struct cawk_stmt cawk_stmt_t;

struct cawk_expr {
    cawk_expr_kind_t kind;
    bool paren; // true if explicitly wrapped in parentheses `(expr)`
    union {
        double num;
        struct { const char *ptr; uint32_t len; } str;
        struct { const char *name; uint32_t len; } var;
        struct { cawk_expr_t *idx; } field;
        struct { const char *arr; uint32_t arr_len; cawk_expr_t **keys; uint32_t key_count; } arr_elem;
        struct { cawk_op_t op; cawk_expr_t *arg; } unop;
        struct { cawk_expr_t *target; bool is_inc; bool is_post; } incdec;
        struct { cawk_op_t op; cawk_expr_t *lhs; cawk_expr_t *rhs; } binop;
        struct { cawk_expr_t *cond; cawk_expr_t *t; cawk_expr_t *f; } ternary;
        struct { cawk_op_t op; bool compound; cawk_expr_t *lhs; cawk_expr_t *rhs; } assign;
        struct { const char *name; uint32_t len; cawk_expr_t **args; uint32_t arg_count; } call;
        struct { cawk_expr_t *target; cawk_expr_t *source; cawk_redir_t redir; } getline;
    } u;
};

typedef enum : uint8_t {
    CAWK_STMT_EMPTY = 0,
    CAWK_STMT_BLOCK,
    CAWK_STMT_EXPR,
    CAWK_STMT_PRINT,
    CAWK_STMT_PRINTF,
    CAWK_STMT_IF,
    CAWK_STMT_WHILE,
    CAWK_STMT_DO_WHILE,
    CAWK_STMT_FOR,
    CAWK_STMT_FOR_IN,
    CAWK_STMT_BREAK,
    CAWK_STMT_CONTINUE,
    CAWK_STMT_NEXT,
    CAWK_STMT_NEXTFILE,
    CAWK_STMT_EXIT,
    CAWK_STMT_RETURN,
    CAWK_STMT_DELETE,
} cawk_stmt_kind_t;

struct cawk_stmt {
    cawk_stmt_kind_t kind;
    union {
        struct { cawk_stmt_t **stmts; uint32_t count; } block;
        struct { cawk_expr_t *expr; } expr;
        struct {
            cawk_expr_t **args;
            uint32_t arg_count;
            cawk_redir_t redir;
            cawk_expr_t *redir_target;
        } print;
        struct { cawk_expr_t *cond; cawk_stmt_t *then_s; cawk_stmt_t *else_s; } if_s;
        struct { cawk_expr_t *cond; cawk_stmt_t *body; } loop;
        struct { cawk_stmt_t *init; cawk_expr_t *cond; cawk_stmt_t *post; cawk_stmt_t *body; } for_s;
        struct {
            const char *var;
            uint32_t var_len;
            const char *arr;
            uint32_t arr_len;
            cawk_stmt_t *body;
        } for_in;
        struct {
            const char *arr;
            uint32_t arr_len;
            cawk_expr_t **keys;
            uint32_t key_count; // 0 = delete whole array
        } del;
    } u;
};

typedef enum : uint8_t {
    CAWK_RULE_BEGIN = 0,
    CAWK_RULE_END,
    CAWK_RULE_PATTERN, // optional pat1 (and optional pat2 for range pat1, pat2)
} cawk_rule_kind_t;

typedef struct {
    cawk_rule_kind_t kind;
    cawk_expr_t *pat1;
    cawk_expr_t *pat2; // non-null for range pattern
    cawk_stmt_t *action; // nullptr means default `{ print $0 }`
} cawk_rule_t;

typedef struct {
    const char *name;
    uint32_t name_len;
    const char **params;
    uint32_t *param_lens;
    uint32_t param_count;
    cawk_stmt_t *body;
} cawk_func_def_t;

typedef struct {
    cawk_rule_t *rules;
    uint32_t rule_count;
    cawk_func_def_t *funcs;
    uint32_t func_count;
} cawk_ast_prog_t;

// Parse an AWK source program into AST allocated in `a`.
bool cawk_parse(cawk_arena_t *a, const char *src, size_t len, cawk_ast_prog_t *out, char *err_buf,
                size_t err_cap);
