#include "cyq.h"

#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <regex.h>
#include <stdlib.h>

// ---------- AST Definitions ----------

typedef enum : uint8_t {
    EX_IDENT,      // .
    EX_LITERAL,    // null, bool, int, float, str
    EX_VAR,        // $name
    EX_FIELD,      // base.key (optional ?)
    EX_INDEX,      // base[idx_expr] (optional ?)
    EX_SLICE,      // base[start:end] (optional ?)
    EX_ITER,       // base[] (optional ?)
    EX_OPTIONAL,   // expr?
    EX_PIPE,       // a | b
    EX_COMMA,      // a , b
    EX_UNARY,      // -a, not a
    EX_BINOP,      // + - * / % == != < <= > >= and or //
    EX_ASSIGN,     // path = rhs, +=, -=, *=, /=, //=, |=
    EX_ARRAY,      // [ expr ]
    EX_OBJECT,     // { k: v, ... }
    EX_IF,         // if c then t else e end
    EX_CALL,       // builtin(args...)
} ex_kind_t;

typedef enum : uint8_t {
    OP_ADD,
    OP_SUB,
    OP_MUL,
    OP_DIV,
    OP_MOD,
    OP_EQ,
    OP_NE,
    OP_LT,
    OP_LE,
    OP_GT,
    OP_GE,
    OP_AND,
    OP_OR,
    OP_ALT,
    OP_NEG,
    OP_NOT,
    OP_SET,
    OP_UPDATE,
    OP_ADD_EQ,
    OP_SUB_EQ,
    OP_MUL_EQ,
    OP_DIV_EQ,
    OP_ALT_EQ,
} ex_op_t;

typedef struct {
    cyq_expr_t *key_expr; // nullptr if literal key
    const char *key;
    size_t key_len;
    cyq_expr_t *val_expr;
} ex_obj_pair_t;

struct cyq_expr {
    ex_kind_t kind;
    ex_op_t op;
    bool optional;
    union {
        cyq_val_t *lit;
        struct {
            const char *name;
            size_t len;
        } var;
        struct {
            cyq_expr_t *base;
            const char *name;
            size_t len;
        } field;
        struct {
            cyq_expr_t *base;
            cyq_expr_t *idx;
        } index;
        struct {
            cyq_expr_t *base;
            cyq_expr_t *start;
            cyq_expr_t *end;
        } slice;
        struct {
            cyq_expr_t *base;
        } iter;
        struct {
            cyq_expr_t *lhs;
            cyq_expr_t *rhs;
        } bin;
        struct {
            cyq_expr_t *arg;
        } un;
        struct {
            cyq_expr_t *inner; // nullptr for []
        } arr;
        struct {
            ex_obj_pair_t *pairs;
            size_t len;
        } obj;
        struct {
            cyq_expr_t *cond;
            cyq_expr_t *then_br;
            cyq_expr_t *else_br;
        } if_ex;
        struct {
            const char *name;
            size_t name_len;
            cyq_expr_t **args;
            size_t nargs;
        } call;
    } u;
};

// ---------- Lexer ----------

typedef enum : uint8_t {
    TK_EOF = 0,
    TK_DOT,
    TK_LBRACKET,
    TK_RBRACKET,
    TK_LBRACE,
    TK_RBRACE,
    TK_LPAREN,
    TK_RPAREN,
    TK_PIPE,
    TK_COMMA,
    TK_COLON,
    TK_SEMI,
    TK_QUESTION,
    TK_EQ,
    TK_EQEQ,
    TK_NE,
    TK_LT,
    TK_LE,
    TK_GT,
    TK_GE,
    TK_PLUS,
    TK_MINUS,
    TK_STAR,
    TK_SLASH,
    TK_SLASHSLASH,
    TK_PERCENT,
    TK_PIPE_EQ,
    TK_PLUS_EQ,
    TK_MINUS_EQ,
    TK_STAR_EQ,
    TK_SLASH_EQ,
    TK_ALT_EQ,
    TK_IDENT,
    TK_VAR,
    TK_INT,
    TK_FLOAT,
    TK_STRING,
} tok_kind_t;

typedef struct {
    tok_kind_t kind;
    const char *ptr;
    size_t len;
    int64_t ival;
    double fval;
    size_t pos;
} tok_t;

typedef struct {
    const char *src;
    size_t len;
    size_t pos;
    ag_arena_t *arena;
    cyq_err_t *err;
    tok_t cur;
    bool has_cur;
} q_parser_t;

static bool is_ident_start(char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '_';
}

static bool is_ident_cont(char c) {
    return is_ident_start(c) || (c >= '0' && c <= '9');
}

static void qp_skip_ws(q_parser_t *p) {
    while (p->pos < p->len) {
        char c = p->src[p->pos];
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
            p->pos++;
        } else if (c == '#') {
            while (p->pos < p->len && p->src[p->pos] != '\n') p->pos++;
        } else {
            break;
        }
    }
}

static int qhex(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

static bool qp_lex_string(q_parser_t *p, char quote, tok_t *out) {
    p->pos++; // skip quote
    ag_buf_t buf;
    ag_buf_init(&buf);
    while (p->pos < p->len) {
        char c = p->src[p->pos++];
        if (c == quote) {
            char *s = ag_arena_strndup(p->arena, buf.data != nullptr ? buf.data : "", buf.len);
            size_t slen = buf.len;
            ag_buf_destroy(&buf);
            if (s == nullptr) return false;
            out->kind = TK_STRING;
            out->ptr = s;
            out->len = slen;
            return true;
        }
        if (c == '\\' && quote == '"') {
            if (p->pos >= p->len) {
                ag_buf_destroy(&buf);
                cyq_err_set(p->err, 1, p->pos, "query: unterminated string escape");
                return false;
            }
            char e = p->src[p->pos++];
            char ch = 0;
            bool simple = true;
            switch (e) {
            case '"': ch = '"'; break;
            case '\\': ch = '\\'; break;
            case '/': ch = '/'; break;
            case 'b': ch = '\b'; break;
            case 'f': ch = '\f'; break;
            case 'n': ch = '\n'; break;
            case 'r': ch = '\r'; break;
            case 't': ch = '\t'; break;
            case 'u': {
                simple = false;
                if (p->pos + 4 > p->len) {
                    ag_buf_destroy(&buf);
                    cyq_err_set(p->err, 1, p->pos, "query: truncated \\u escape");
                    return false;
                }
                uint32_t cp = 0;
                for (int i = 0; i < 4; ++i) {
                    int d = qhex(p->src[p->pos + (size_t)i]);
                    if (d < 0) {
                        ag_buf_destroy(&buf);
                        cyq_err_set(p->err, 1, p->pos, "query: invalid \\u escape");
                        return false;
                    }
                    cp = (cp << 4) | (uint32_t)d;
                }
                p->pos += 4;
                char u8[4];
                size_t ul = cyq_encode_utf8(cp, u8);
                if (!ag_buf_append(&buf, u8, ul)) {
                    ag_buf_destroy(&buf);
                    return false;
                }
                break;
            }
            default:
                ch = e;
                break;
            }
            if (simple && !ag_buf_append_ch(&buf, ch)) {
                ag_buf_destroy(&buf);
                return false;
            }
        } else {
            if (!ag_buf_append_ch(&buf, c)) {
                ag_buf_destroy(&buf);
                return false;
            }
        }
    }
    ag_buf_destroy(&buf);
    cyq_err_set(p->err, 1, p->pos, "query: unterminated string literal");
    return false;
}

static bool qp_next_tok(q_parser_t *p, tok_t *out) {
    qp_skip_ws(p);
    memset(out, 0, sizeof(*out));
    out->pos = p->pos;
    if (p->pos >= p->len) {
        out->kind = TK_EOF;
        return true;
    }

    char c = p->src[p->pos];
    char c2 = (p->pos + 1 < p->len) ? p->src[p->pos + 1] : '\0';
    char c3 = (p->pos + 2 < p->len) ? p->src[p->pos + 2] : '\0';

    if (c == '/' && c2 == '/' && c3 == '=') { p->pos += 3; out->kind = TK_ALT_EQ; return true; }
    if (c == '/' && c2 == '/') { p->pos += 2; out->kind = TK_SLASHSLASH; return true; }
    if (c == '=' && c2 == '=') { p->pos += 2; out->kind = TK_EQEQ; return true; }
    if (c == '!' && c2 == '=') { p->pos += 2; out->kind = TK_NE; return true; }
    if (c == '<' && c2 == '=') { p->pos += 2; out->kind = TK_LE; return true; }
    if (c == '>' && c2 == '=') { p->pos += 2; out->kind = TK_GE; return true; }
    if (c == '|' && c2 == '=') { p->pos += 2; out->kind = TK_PIPE_EQ; return true; }
    if (c == '+' && c2 == '=') { p->pos += 2; out->kind = TK_PLUS_EQ; return true; }
    if (c == '-' && c2 == '=') { p->pos += 2; out->kind = TK_MINUS_EQ; return true; }
    if (c == '*' && c2 == '=') { p->pos += 2; out->kind = TK_STAR_EQ; return true; }
    if (c == '/' && c2 == '=') { p->pos += 2; out->kind = TK_SLASH_EQ; return true; }

    switch (c) {
    case '.': p->pos++; out->kind = TK_DOT; return true;
    case '[': p->pos++; out->kind = TK_LBRACKET; return true;
    case ']': p->pos++; out->kind = TK_RBRACKET; return true;
    case '{': p->pos++; out->kind = TK_LBRACE; return true;
    case '}': p->pos++; out->kind = TK_RBRACE; return true;
    case '(': p->pos++; out->kind = TK_LPAREN; return true;
    case ')': p->pos++; out->kind = TK_RPAREN; return true;
    case '|': p->pos++; out->kind = TK_PIPE; return true;
    case ',': p->pos++; out->kind = TK_COMMA; return true;
    case ':': p->pos++; out->kind = TK_COLON; return true;
    case ';': p->pos++; out->kind = TK_SEMI; return true;
    case '?': p->pos++; out->kind = TK_QUESTION; return true;
    case '=': p->pos++; out->kind = TK_EQ; return true;
    case '<': p->pos++; out->kind = TK_LT; return true;
    case '>': p->pos++; out->kind = TK_GT; return true;
    case '+': p->pos++; out->kind = TK_PLUS; return true;
    case '-': p->pos++; out->kind = TK_MINUS; return true;
    case '*': p->pos++; out->kind = TK_STAR; return true;
    case '/': p->pos++; out->kind = TK_SLASH; return true;
    case '%': p->pos++; out->kind = TK_PERCENT; return true;
    case '"':
    case '\'':
        return qp_lex_string(p, c, out);
    default:
        break;
    }

    if (c >= '0' && c <= '9') {
        size_t start = p->pos;
        bool is_flt = false;
        while (p->pos < p->len && p->src[p->pos] >= '0' && p->src[p->pos] <= '9') p->pos++;
        if (p->pos < p->len && p->src[p->pos] == '.' && p->pos + 1 < p->len &&
            p->src[p->pos + 1] >= '0' && p->src[p->pos + 1] <= '9') {
            is_flt = true;
            p->pos++;
            while (p->pos < p->len && p->src[p->pos] >= '0' && p->src[p->pos] <= '9') p->pos++;
        }
        if (p->pos < p->len && (p->src[p->pos] == 'e' || p->src[p->pos] == 'E')) {
            is_flt = true;
            p->pos++;
            if (p->pos < p->len && (p->src[p->pos] == '+' || p->src[p->pos] == '-')) p->pos++;
            while (p->pos < p->len && p->src[p->pos] >= '0' && p->src[p->pos] <= '9') p->pos++;
        }
        size_t nlen = p->pos - start;
        char tmp[128];
        if (nlen >= sizeof(tmp)) {
            cyq_err_set(p->err, 1, start + 1, "query: number literal too long");
            return false;
        }
        memcpy(tmp, p->src + start, nlen);
        tmp[nlen] = '\0';
        if (!is_flt) {
            errno = 0;
            char *ep = nullptr;
            long long iv = strtoll(tmp, &ep, 10);
            if (errno == 0 && ep == tmp + nlen) {
                out->kind = TK_INT;
                out->ival = (int64_t)iv;
                return true;
            }
        }
        char *ep = nullptr;
        out->kind = TK_FLOAT;
        out->fval = strtod(tmp, &ep);
        return true;
    }

    if (c == '$') {
        size_t dollar_pos = p->pos;
        p->pos++;
        if (p->pos >= p->len || !is_ident_start(p->src[p->pos])) {
            cyq_err_set(p->err, 1, dollar_pos + 1, "query: expected variable name after '$'");
            return false;
        }
        size_t start = p->pos;
        while (p->pos < p->len && is_ident_cont(p->src[p->pos])) p->pos++;
        out->kind = TK_VAR;
        out->ptr = p->src + start;
        out->len = p->pos - start;
        return true;
    }

    if (is_ident_start(c)) {
        size_t start = p->pos;
        while (p->pos < p->len && is_ident_cont(p->src[p->pos])) p->pos++;
        out->kind = TK_IDENT;
        out->ptr = p->src + start;
        out->len = p->pos - start;
        return true;
    }

    cyq_err_set(p->err, 1, p->pos + 1, "query: unexpected character '%c'", c);
    return false;
}

static bool qp_peek(q_parser_t *p, tok_t *out) {
    if (!p->has_cur) {
        if (!qp_next_tok(p, &p->cur)) return false;
        p->has_cur = true;
    }
    *out = p->cur;
    return true;
}

static bool qp_consume(q_parser_t *p, tok_t *out) {
    if (!qp_peek(p, out)) return false;
    p->has_cur = false;
    return true;
}

static bool tok_is_kw(const tok_t *t, const char *kw) {
    size_t n = strlen(kw);
    return t->kind == TK_IDENT && t->len == n && memcmp(t->ptr, kw, n) == 0;
}

static cyq_expr_t *ex_alloc(ag_arena_t *a, ex_kind_t kind) {
    cyq_expr_t *e = (cyq_expr_t *)ag_arena_alloc_aligned(a, sizeof(cyq_expr_t), alignof(cyq_expr_t));
    if (e == nullptr) return nullptr;
    memset(e, 0, sizeof(*e));
    e->kind = kind;
    return e;
}

// ---------- Parser ----------

static cyq_expr_t *qp_parse_pipe(q_parser_t *p, int depth);
static cyq_expr_t *qp_parse_assign(q_parser_t *p, int depth);

static cyq_expr_t *qp_parse_postfix_chain(q_parser_t *p, cyq_expr_t *base, int depth);

static cyq_expr_t *qp_parse_field_after_dot(q_parser_t *p, cyq_expr_t *base) {
    // Allow field access immediately after '.' without whitespace, or after whitespace for `."k"`
    tok_t t;
    if (!qp_peek(p, &t)) return nullptr;

    if (t.kind == TK_IDENT) {
        // Also support hyphenated field identifiers when immediately adjacent (e.g. .extend-words)
        (void)qp_consume(p, &t);
        cyq_expr_t *e = ex_alloc(p->arena, EX_FIELD);
        if (e == nullptr) return nullptr;
        e->u.field.base = base;
        e->u.field.name = ag_arena_strndup(p->arena, t.ptr, t.len);
        if (e->u.field.name == nullptr) {
            cyq_err_set(p->err, 1, t.pos + 1, "query: out of memory");
            return nullptr;
        }
        e->u.field.len = t.len;
        return e;
    }
    if (t.kind == TK_STRING) {
        (void)qp_consume(p, &t);
        cyq_expr_t *e = ex_alloc(p->arena, EX_FIELD);
        if (e == nullptr) return nullptr;
        e->u.field.base = base;
        e->u.field.name = t.ptr;
        e->u.field.len = t.len;
        return e;
    }
    return base;
}

static cyq_expr_t *qp_parse_object(q_parser_t *p, int depth) {
    tok_t t;
    if (!qp_peek(p, &t)) return nullptr;
    cyq_expr_t *obj = ex_alloc(p->arena, EX_OBJECT);
    if (obj == nullptr) return nullptr;
    if (t.kind == TK_RBRACE) {
        (void)qp_consume(p, &t);
        return obj;
    }

    ex_obj_pair_t *pairs = nullptr;
    size_t len = 0, cap = 0;

    for (;;) {
        if (!qp_peek(p, &t)) { free(pairs); return nullptr; }
        ex_obj_pair_t pair = {};

        if (t.kind == TK_LPAREN) {
            (void)qp_consume(p, &t);
            pair.key_expr = qp_parse_pipe(p, depth + 1);
            if (pair.key_expr == nullptr) { free(pairs); return nullptr; }
            if (!qp_consume(p, &t)) { free(pairs); return nullptr; }
            if (t.kind != TK_RPAREN) {
                free(pairs);
                cyq_err_set(p->err, 1, t.pos + 1, "query: expected ')' after dynamic object key");
                return nullptr;
            }
            if (!qp_consume(p, &t)) { free(pairs); return nullptr; }
            if (t.kind != TK_COLON) {
                free(pairs);
                cyq_err_set(p->err, 1, t.pos + 1, "query: expected ':' after dynamic object key");
                return nullptr;
            }
            pair.val_expr = qp_parse_assign(p, depth + 1);
            if (pair.val_expr == nullptr) { free(pairs); return nullptr; }
        } else if (t.kind == TK_VAR) {
            (void)qp_consume(p, &t);
            pair.key = ag_arena_strndup(p->arena, t.ptr, t.len);
            if (pair.key == nullptr) {
                free(pairs);
                cyq_err_set(p->err, 1, t.pos + 1, "query: out of memory");
                return nullptr;
            }
            pair.key_len = t.len;
            cyq_expr_t *ve = ex_alloc(p->arena, EX_VAR);
            if (ve == nullptr) { free(pairs); return nullptr; }
            ve->u.var.name = pair.key;
            ve->u.var.len = pair.key_len;
            pair.val_expr = ve;
        } else if (t.kind == TK_IDENT || t.kind == TK_STRING) {
            (void)qp_consume(p, &t);
            pair.key = ag_arena_strndup(p->arena, t.ptr, t.len);
            if (pair.key == nullptr) {
                free(pairs);
                cyq_err_set(p->err, 1, t.pos + 1, "query: out of memory");
                return nullptr;
            }
            pair.key_len = t.len;
            tok_t next;
            if (!qp_peek(p, &next)) { free(pairs); return nullptr; }
            if (next.kind == TK_COLON) {
                (void)qp_consume(p, &next);
                pair.val_expr = qp_parse_assign(p, depth + 1);
                if (pair.val_expr == nullptr) { free(pairs); return nullptr; }
            } else {
                // Shorthand: {a} -> {"a": .a}
                cyq_expr_t *id = ex_alloc(p->arena, EX_IDENT);
                cyq_expr_t *fld = ex_alloc(p->arena, EX_FIELD);
                if (id == nullptr || fld == nullptr) { free(pairs); return nullptr; }
                fld->u.field.base = id;
                fld->u.field.name = pair.key;
                fld->u.field.len = pair.key_len;
                pair.val_expr = fld;
            }
        } else {
            free(pairs);
            cyq_err_set(p->err, 1, t.pos + 1, "query: expected object key");
            return nullptr;
        }

        if (len == cap) {
            size_t ncap = cap == 0 ? 8 : cap * 2;
            ex_obj_pair_t *np = (ex_obj_pair_t *)realloc(pairs, ncap * sizeof(ex_obj_pair_t));
            if (np == nullptr) { free(pairs); return nullptr; }
            pairs = np;
            cap = ncap;
        }
        pairs[len++] = pair;

        if (!qp_peek(p, &t)) { free(pairs); return nullptr; }
        if (t.kind == TK_COMMA) {
            (void)qp_consume(p, &t);
            if (!qp_peek(p, &t)) { free(pairs); return nullptr; }
            if (t.kind == TK_RBRACE) {
                (void)qp_consume(p, &t);
                break;
            }
            continue;
        }
        if (t.kind == TK_RBRACE) {
            (void)qp_consume(p, &t);
            break;
        }
        free(pairs);
        cyq_err_set(p->err, 1, t.pos + 1, "query: expected ',' or '}' in object constructor");
        return nullptr;
    }

    if (len > 0) {
        ex_obj_pair_t *ap = (ex_obj_pair_t *)ag_arena_alloc_aligned(
            p->arena, len * sizeof(ex_obj_pair_t), alignof(ex_obj_pair_t));
        if (ap == nullptr) { free(pairs); return nullptr; }
        memcpy(ap, pairs, len * sizeof(ex_obj_pair_t));
        obj->u.obj.pairs = ap;
        obj->u.obj.len = len;
    }
    free(pairs);
    return obj;
}

static cyq_expr_t *qp_parse_if(q_parser_t *p, int depth) {
    cyq_expr_t *cond = qp_parse_pipe(p, depth + 1);
    if (cond == nullptr) return nullptr;
    tok_t t;
    if (!qp_consume(p, &t)) return nullptr;
    if (!tok_is_kw(&t, "then")) {
        cyq_err_set(p->err, 1, t.pos + 1, "query: expected 'then'");
        return nullptr;
    }
    cyq_expr_t *then_br = qp_parse_pipe(p, depth + 1);
    if (then_br == nullptr) return nullptr;
    if (!qp_peek(p, &t)) return nullptr;

    cyq_expr_t *else_br = nullptr;
    if (tok_is_kw(&t, "elif")) {
        (void)qp_consume(p, &t);
        else_br = qp_parse_if(p, depth + 1);
        if (else_br == nullptr) return nullptr;
    } else if (tok_is_kw(&t, "else")) {
        (void)qp_consume(p, &t);
        else_br = qp_parse_pipe(p, depth + 1);
        if (else_br == nullptr) return nullptr;
        if (!qp_consume(p, &t)) return nullptr;
        if (!tok_is_kw(&t, "end")) {
            cyq_err_set(p->err, 1, t.pos + 1, "query: expected 'end'");
            return nullptr;
        }
    } else if (tok_is_kw(&t, "end")) {
        (void)qp_consume(p, &t);
        else_br = ex_alloc(p->arena, EX_IDENT);
    } else {
        cyq_err_set(p->err, 1, t.pos + 1, "query: expected 'elif', 'else', or 'end'");
        return nullptr;
    }

    cyq_expr_t *e = ex_alloc(p->arena, EX_IF);
    if (e == nullptr) return nullptr;
    e->u.if_ex.cond = cond;
    e->u.if_ex.then_br = then_br;
    e->u.if_ex.else_br = else_br;
    return e;
}

static cyq_expr_t *qp_parse_primary(q_parser_t *p, int depth) {
    if (depth > CYQ_MAX_DEPTH) {
        cyq_err_set(p->err, 1, p->pos + 1, "query: expression too deeply nested");
        return nullptr;
    }
    tok_t t;
    if (!qp_consume(p, &t)) return nullptr;

    if (t.kind == TK_DOT) {
        cyq_expr_t *base = ex_alloc(p->arena, EX_IDENT);
        if (base == nullptr) return nullptr;
        // Check if immediately followed by identifier or quoted key (e.g. .a or ."a.b")
        // Do not eat keywords if separated by whitespace, e.g. `. and true` or `. or false`!
        if (p->pos < p->len && !p->has_cur) {
            char next_c = p->src[p->pos];
            if (is_ident_start(next_c) || next_c == '"' || next_c == '\'') {
                base = qp_parse_field_after_dot(p, base);
                if (base == nullptr) return nullptr;
            }
        }
        return qp_parse_postfix_chain(p, base, depth + 1);
    }

    if (t.kind == TK_INT) {
        cyq_expr_t *e = ex_alloc(p->arena, EX_LITERAL);
        if (e == nullptr) return nullptr;
        e->u.lit = cyq_val_int(p->arena, t.ival);
        return qp_parse_postfix_chain(p, e, depth + 1);
    }
    if (t.kind == TK_FLOAT) {
        cyq_expr_t *e = ex_alloc(p->arena, EX_LITERAL);
        if (e == nullptr) return nullptr;
        e->u.lit = cyq_val_float(p->arena, t.fval);
        return qp_parse_postfix_chain(p, e, depth + 1);
    }
    if (t.kind == TK_STRING) {
        cyq_expr_t *e = ex_alloc(p->arena, EX_LITERAL);
        if (e == nullptr) return nullptr;
        e->u.lit = cyq_val_str_owned(p->arena, t.ptr, t.len);
        return qp_parse_postfix_chain(p, e, depth + 1);
    }
    if (t.kind == TK_VAR) {
        cyq_expr_t *e = ex_alloc(p->arena, EX_VAR);
        if (e == nullptr) return nullptr;
        e->u.var.name = ag_arena_strndup(p->arena, t.ptr, t.len);
        if (e->u.var.name == nullptr) {
            cyq_err_set(p->err, 1, t.pos + 1, "query: out of memory");
            return nullptr;
        }
        e->u.var.len = t.len;
        return qp_parse_postfix_chain(p, e, depth + 1);
    }
    if (t.kind == TK_LPAREN) {
        cyq_expr_t *inner = qp_parse_pipe(p, depth + 1);
        if (inner == nullptr) return nullptr;
        if (!qp_consume(p, &t)) return nullptr;
        if (t.kind != TK_RPAREN) {
            cyq_err_set(p->err, 1, t.pos + 1, "query: expected ')'");
            return nullptr;
        }
        return qp_parse_postfix_chain(p, inner, depth + 1);
    }
    if (t.kind == TK_LBRACKET) {
        cyq_expr_t *arr = ex_alloc(p->arena, EX_ARRAY);
        if (arr == nullptr) return nullptr;
        tok_t next;
        if (!qp_peek(p, &next)) return nullptr;
        if (next.kind == TK_RBRACKET) {
            (void)qp_consume(p, &next);
        } else {
            arr->u.arr.inner = qp_parse_pipe(p, depth + 1);
            if (arr->u.arr.inner == nullptr) return nullptr;
            if (!qp_consume(p, &next)) return nullptr;
            if (next.kind != TK_RBRACKET) {
                cyq_err_set(p->err, 1, next.pos + 1, "query: expected ']'");
                return nullptr;
            }
        }
        return qp_parse_postfix_chain(p, arr, depth + 1);
    }
    if (t.kind == TK_LBRACE) {
        cyq_expr_t *obj = qp_parse_object(p, depth + 1);
        if (obj == nullptr) return nullptr;
        return qp_parse_postfix_chain(p, obj, depth + 1);
    }
    if (t.kind == TK_IDENT) {
        if (tok_is_kw(&t, "null")) {
            cyq_expr_t *e = ex_alloc(p->arena, EX_LITERAL);
            if (e != nullptr) e->u.lit = cyq_val_null(p->arena);
            return e;
        }
        if (tok_is_kw(&t, "true")) {
            cyq_expr_t *e = ex_alloc(p->arena, EX_LITERAL);
            if (e != nullptr) e->u.lit = cyq_val_bool(p->arena, true);
            return e;
        }
        if (tok_is_kw(&t, "false")) {
            cyq_expr_t *e = ex_alloc(p->arena, EX_LITERAL);
            if (e != nullptr) e->u.lit = cyq_val_bool(p->arena, false);
            return e;
        }
        if (tok_is_kw(&t, "if")) {
            return qp_parse_if(p, depth + 1);
        }

        // Builtin call with optional (arg1; arg2...)
        cyq_expr_t *call = ex_alloc(p->arena, EX_CALL);
        if (call == nullptr) return nullptr;
        call->u.call.name = ag_arena_strndup(p->arena, t.ptr, t.len);
        if (call->u.call.name == nullptr) {
            cyq_err_set(p->err, 1, t.pos + 1, "query: out of memory");
            return nullptr;
        }
        call->u.call.name_len = t.len;

        tok_t next;
        if (!qp_peek(p, &next)) return nullptr;
        if (next.kind == TK_LPAREN) {
            (void)qp_consume(p, &next);
            cyq_expr_t *args_buf[8];
            size_t nargs = 0;
            if (!qp_peek(p, &next)) return nullptr;
            if (next.kind != TK_RPAREN) {
                for (;;) {
                    if (nargs >= 8) {
                        cyq_err_set(p->err, 1, next.pos + 1, "query: too many function arguments");
                        return nullptr;
                    }
                    args_buf[nargs] = qp_parse_pipe(p, depth + 1);
                    if (args_buf[nargs] == nullptr) return nullptr;
                    nargs++;
                    if (!qp_peek(p, &next)) return nullptr;
                    if (next.kind == TK_SEMI) {
                        (void)qp_consume(p, &next);
                        continue;
                    }
                    break;
                }
            }
            if (!qp_consume(p, &next)) return nullptr;
            if (next.kind != TK_RPAREN) {
                cyq_err_set(p->err, 1, next.pos + 1, "query: expected ')' after arguments");
                return nullptr;
            }
            if (nargs > 0) {
                call->u.call.args = (cyq_expr_t **)ag_arena_alloc_aligned(
                    p->arena, nargs * sizeof(cyq_expr_t *), alignof(cyq_expr_t *));
                if (call->u.call.args == nullptr) return nullptr;
                memcpy(call->u.call.args, args_buf, nargs * sizeof(cyq_expr_t *));
                call->u.call.nargs = nargs;
            }
        }
        return qp_parse_postfix_chain(p, call, depth + 1);
    }

    cyq_err_set(p->err, 1, t.pos + 1, "query: unexpected token");
    return nullptr;
}

static cyq_expr_t *qp_parse_postfix_chain(q_parser_t *p, cyq_expr_t *base, int depth) {
    for (;;) {
        tok_t t;
        if (!qp_peek(p, &t)) return nullptr;

        if (t.kind == TK_DOT) {
            (void)qp_consume(p, &t);
            tok_t fn;
            if (!qp_consume(p, &fn)) return nullptr;
            if (fn.kind != TK_IDENT && fn.kind != TK_STRING) {
                cyq_err_set(p->err, 1, fn.pos + 1, "query: expected field name after '.'");
                return nullptr;
            }
            cyq_expr_t *e = ex_alloc(p->arena, EX_FIELD);
            if (e == nullptr) return nullptr;
            e->u.field.base = base;
            e->u.field.name = ag_arena_strndup(p->arena, fn.ptr, fn.len);
            if (e->u.field.name == nullptr) {
                cyq_err_set(p->err, 1, fn.pos + 1, "query: out of memory");
                return nullptr;
            }
            e->u.field.len = fn.len;
            base = e;
            continue;
        }
        if (t.kind == TK_LBRACKET) {
            (void)qp_consume(p, &t);
            tok_t next;
            if (!qp_peek(p, &next)) return nullptr;
            if (next.kind == TK_RBRACKET) {
                (void)qp_consume(p, &next);
                cyq_expr_t *e = ex_alloc(p->arena, EX_ITER);
                if (e == nullptr) return nullptr;
                e->u.iter.base = base;
                base = e;
                continue;
            }
            if (next.kind == TK_COLON) {
                // [:end]
                (void)qp_consume(p, &next);
                cyq_expr_t *end_ex = nullptr;
                if (!qp_peek(p, &next)) return nullptr;
                if (next.kind != TK_RBRACKET) {
                    end_ex = qp_parse_pipe(p, depth + 1);
                    if (end_ex == nullptr) return nullptr;
                }
                if (!qp_consume(p, &next)) return nullptr;
                if (next.kind != TK_RBRACKET) {
                    cyq_err_set(p->err, 1, next.pos + 1, "query: expected ']' after slice");
                    return nullptr;
                }
                cyq_expr_t *e = ex_alloc(p->arena, EX_SLICE);
                if (e == nullptr) return nullptr;
                e->u.slice.base = base;
                e->u.slice.start = nullptr;
                e->u.slice.end = end_ex;
                base = e;
                continue;
            }
            cyq_expr_t *first = qp_parse_pipe(p, depth + 1);
            if (first == nullptr) return nullptr;
            if (!qp_peek(p, &next)) return nullptr;
            if (next.kind == TK_COLON) {
                (void)qp_consume(p, &next);
                cyq_expr_t *end_ex = nullptr;
                if (!qp_peek(p, &next)) return nullptr;
                if (next.kind != TK_RBRACKET) {
                    end_ex = qp_parse_pipe(p, depth + 1);
                    if (end_ex == nullptr) return nullptr;
                }
                if (!qp_consume(p, &next)) return nullptr;
                if (next.kind != TK_RBRACKET) {
                    cyq_err_set(p->err, 1, next.pos + 1, "query: expected ']' after slice");
                    return nullptr;
                }
                cyq_expr_t *e = ex_alloc(p->arena, EX_SLICE);
                if (e == nullptr) return nullptr;
                e->u.slice.base = base;
                e->u.slice.start = first;
                e->u.slice.end = end_ex;
                base = e;
                continue;
            }
            if (!qp_consume(p, &next)) return nullptr;
            if (next.kind != TK_RBRACKET) {
                cyq_err_set(p->err, 1, next.pos + 1, "query: expected ']'");
                return nullptr;
            }
            cyq_expr_t *e = ex_alloc(p->arena, EX_INDEX);
            if (e == nullptr) return nullptr;
            e->u.index.base = base;
            e->u.index.idx = first;
            base = e;
            continue;
        }
        if (t.kind == TK_QUESTION) {
            (void)qp_consume(p, &t);
            if (base->kind == EX_FIELD || base->kind == EX_INDEX || base->kind == EX_SLICE ||
                base->kind == EX_ITER) {
                base->optional = true;
            } else {
                cyq_expr_t *opt = ex_alloc(p->arena, EX_OPTIONAL);
                if (opt == nullptr) return nullptr;
                opt->u.un.arg = base;
                base = opt;
            }
            continue;
        }
        break;
    }
    return base;
}

static cyq_expr_t *qp_parse_unary(q_parser_t *p, int depth) {
    tok_t t;
    if (!qp_peek(p, &t)) return nullptr;
    if (t.kind == TK_MINUS) {
        (void)qp_consume(p, &t);
        cyq_expr_t *arg = qp_parse_unary(p, depth + 1);
        if (arg == nullptr) return nullptr;
        cyq_expr_t *e = ex_alloc(p->arena, EX_UNARY);
        if (e == nullptr) return nullptr;
        e->op = OP_NEG;
        e->u.un.arg = arg;
        return e;
    }
    if (tok_is_kw(&t, "not")) {
        // Support BOTH `not <expr>` prefix AND zero-arg `not` filter (e.g. `.a | not`)!
        (void)qp_consume(p, &t);
        tok_t next;
        if (!qp_peek(p, &next)) return nullptr;
        bool is_standalone = (next.kind == TK_EOF || next.kind == TK_PIPE || next.kind == TK_COMMA ||
                              next.kind == TK_RPAREN || next.kind == TK_RBRACKET ||
                              next.kind == TK_RBRACE || next.kind == TK_SEMI ||
                              tok_is_kw(&next, "then") || tok_is_kw(&next, "else") ||
                              tok_is_kw(&next, "elif") || tok_is_kw(&next, "end") ||
                              tok_is_kw(&next, "and") || tok_is_kw(&next, "or"));
        if (is_standalone) {
            cyq_expr_t *call = ex_alloc(p->arena, EX_CALL);
            if (call == nullptr) return nullptr;
            call->u.call.name = "not";
            call->u.call.name_len = 3;
            return call;
        }
        cyq_expr_t *arg = qp_parse_unary(p, depth + 1);
        if (arg == nullptr) return nullptr;
        cyq_expr_t *e = ex_alloc(p->arena, EX_UNARY);
        if (e == nullptr) return nullptr;
        e->op = OP_NOT;
        e->u.un.arg = arg;
        return e;
    }
    return qp_parse_primary(p, depth + 1);
}

static cyq_expr_t *qp_parse_mul(q_parser_t *p, int depth) {
    cyq_expr_t *lhs = qp_parse_unary(p, depth + 1);
    if (lhs == nullptr) return nullptr;
    for (;;) {
        tok_t t;
        if (!qp_peek(p, &t)) return nullptr;
        ex_op_t op;
        if (t.kind == TK_STAR) op = OP_MUL;
        else if (t.kind == TK_SLASH) op = OP_DIV;
        else if (t.kind == TK_PERCENT) op = OP_MOD;
        else break;
        (void)qp_consume(p, &t);
        cyq_expr_t *rhs = qp_parse_unary(p, depth + 1);
        if (rhs == nullptr) return nullptr;
        cyq_expr_t *b = ex_alloc(p->arena, EX_BINOP);
        if (b == nullptr) return nullptr;
        b->op = op;
        b->u.bin.lhs = lhs;
        b->u.bin.rhs = rhs;
        lhs = b;
    }
    return lhs;
}

static cyq_expr_t *qp_parse_add(q_parser_t *p, int depth) {
    cyq_expr_t *lhs = qp_parse_mul(p, depth + 1);
    if (lhs == nullptr) return nullptr;
    for (;;) {
        tok_t t;
        if (!qp_peek(p, &t)) return nullptr;
        ex_op_t op;
        if (t.kind == TK_PLUS) op = OP_ADD;
        else if (t.kind == TK_MINUS) op = OP_SUB;
        else break;
        (void)qp_consume(p, &t);
        cyq_expr_t *rhs = qp_parse_mul(p, depth + 1);
        if (rhs == nullptr) return nullptr;
        cyq_expr_t *b = ex_alloc(p->arena, EX_BINOP);
        if (b == nullptr) return nullptr;
        b->op = op;
        b->u.bin.lhs = lhs;
        b->u.bin.rhs = rhs;
        lhs = b;
    }
    return lhs;
}

static cyq_expr_t *qp_parse_cmp(q_parser_t *p, int depth) {
    cyq_expr_t *lhs = qp_parse_add(p, depth + 1);
    if (lhs == nullptr) return nullptr;
    for (;;) {
        tok_t t;
        if (!qp_peek(p, &t)) return nullptr;
        ex_op_t op;
        if (t.kind == TK_EQEQ) op = OP_EQ;
        else if (t.kind == TK_NE) op = OP_NE;
        else if (t.kind == TK_LT) op = OP_LT;
        else if (t.kind == TK_LE) op = OP_LE;
        else if (t.kind == TK_GT) op = OP_GT;
        else if (t.kind == TK_GE) op = OP_GE;
        else break;
        (void)qp_consume(p, &t);
        cyq_expr_t *rhs = qp_parse_add(p, depth + 1);
        if (rhs == nullptr) return nullptr;
        cyq_expr_t *b = ex_alloc(p->arena, EX_BINOP);
        if (b == nullptr) return nullptr;
        b->op = op;
        b->u.bin.lhs = lhs;
        b->u.bin.rhs = rhs;
        lhs = b;
    }
    return lhs;
}

static cyq_expr_t *qp_parse_and(q_parser_t *p, int depth) {
    cyq_expr_t *lhs = qp_parse_cmp(p, depth + 1);
    if (lhs == nullptr) return nullptr;
    for (;;) {
        tok_t t;
        if (!qp_peek(p, &t)) return nullptr;
        if (!tok_is_kw(&t, "and")) break;
        (void)qp_consume(p, &t);
        cyq_expr_t *rhs = qp_parse_cmp(p, depth + 1);
        if (rhs == nullptr) return nullptr;
        cyq_expr_t *b = ex_alloc(p->arena, EX_BINOP);
        if (b == nullptr) return nullptr;
        b->op = OP_AND;
        b->u.bin.lhs = lhs;
        b->u.bin.rhs = rhs;
        lhs = b;
    }
    return lhs;
}

static cyq_expr_t *qp_parse_or(q_parser_t *p, int depth) {
    cyq_expr_t *lhs = qp_parse_and(p, depth + 1);
    if (lhs == nullptr) return nullptr;
    for (;;) {
        tok_t t;
        if (!qp_peek(p, &t)) return nullptr;
        if (!tok_is_kw(&t, "or")) break;
        (void)qp_consume(p, &t);
        cyq_expr_t *rhs = qp_parse_and(p, depth + 1);
        if (rhs == nullptr) return nullptr;
        cyq_expr_t *b = ex_alloc(p->arena, EX_BINOP);
        if (b == nullptr) return nullptr;
        b->op = OP_OR;
        b->u.bin.lhs = lhs;
        b->u.bin.rhs = rhs;
        lhs = b;
    }
    return lhs;
}

static cyq_expr_t *qp_parse_alt(q_parser_t *p, int depth) {
    cyq_expr_t *lhs = qp_parse_or(p, depth + 1);
    if (lhs == nullptr) return nullptr;
    for (;;) {
        tok_t t;
        if (!qp_peek(p, &t)) return nullptr;
        if (t.kind != TK_SLASHSLASH) break;
        (void)qp_consume(p, &t);
        cyq_expr_t *rhs = qp_parse_or(p, depth + 1);
        if (rhs == nullptr) return nullptr;
        cyq_expr_t *b = ex_alloc(p->arena, EX_BINOP);
        if (b == nullptr) return nullptr;
        b->op = OP_ALT;
        b->u.bin.lhs = lhs;
        b->u.bin.rhs = rhs;
        lhs = b;
    }
    return lhs;
}

static cyq_expr_t *qp_parse_assign(q_parser_t *p, int depth) {
    cyq_expr_t *lhs = qp_parse_alt(p, depth + 1);
    if (lhs == nullptr) return nullptr;
    tok_t t;
    if (!qp_peek(p, &t)) return nullptr;
    ex_op_t op;
    if (t.kind == TK_EQ) op = OP_SET;
    else if (t.kind == TK_PIPE_EQ) op = OP_UPDATE;
    else if (t.kind == TK_PLUS_EQ) op = OP_ADD_EQ;
    else if (t.kind == TK_MINUS_EQ) op = OP_SUB_EQ;
    else if (t.kind == TK_STAR_EQ) op = OP_MUL_EQ;
    else if (t.kind == TK_SLASH_EQ) op = OP_DIV_EQ;
    else if (t.kind == TK_ALT_EQ) op = OP_ALT_EQ;
    else return lhs;

    (void)qp_consume(p, &t);
    cyq_expr_t *rhs = qp_parse_assign(p, depth + 1);
    if (rhs == nullptr) return nullptr;
    cyq_expr_t *a = ex_alloc(p->arena, EX_ASSIGN);
    if (a == nullptr) return nullptr;
    a->op = op;
    a->u.bin.lhs = lhs;
    a->u.bin.rhs = rhs;
    return a;
}

static cyq_expr_t *qp_parse_comma(q_parser_t *p, int depth) {
    cyq_expr_t *lhs = qp_parse_assign(p, depth + 1);
    if (lhs == nullptr) return nullptr;
    for (;;) {
        tok_t t;
        if (!qp_peek(p, &t)) return nullptr;
        if (t.kind != TK_COMMA) break;
        (void)qp_consume(p, &t);
        cyq_expr_t *rhs = qp_parse_assign(p, depth + 1);
        if (rhs == nullptr) return nullptr;
        cyq_expr_t *c = ex_alloc(p->arena, EX_COMMA);
        if (c == nullptr) return nullptr;
        c->u.bin.lhs = lhs;
        c->u.bin.rhs = rhs;
        lhs = c;
    }
    return lhs;
}

static cyq_expr_t *qp_parse_pipe(q_parser_t *p, int depth) {
    cyq_expr_t *lhs = qp_parse_comma(p, depth + 1);
    if (lhs == nullptr) return nullptr;
    for (;;) {
        tok_t t;
        if (!qp_peek(p, &t)) return nullptr;
        if (t.kind != TK_PIPE) break;
        (void)qp_consume(p, &t);
        cyq_expr_t *rhs = qp_parse_comma(p, depth + 1);
        if (rhs == nullptr) return nullptr;
        cyq_expr_t *pi = ex_alloc(p->arena, EX_PIPE);
        if (pi == nullptr) return nullptr;
        pi->u.bin.lhs = lhs;
        pi->u.bin.rhs = rhs;
        lhs = pi;
    }
    return lhs;
}

cyq_expr_t *cyq_query_compile(ag_arena_t *a, const char *src, size_t len, cyq_err_t *err) {
    q_parser_t p = {
        .src = src,
        .len = len,
        .pos = 0,
        .arena = a,
        .err = err,
        .has_cur = false,
    };
    tok_t first;
    if (!qp_peek(&p, &first)) return nullptr;
    if (first.kind == TK_EOF) {
        return ex_alloc(a, EX_IDENT);
    }
    cyq_expr_t *root = qp_parse_pipe(&p, 0);
    if (root == nullptr) return nullptr;
    tok_t end_t;
    if (!qp_peek(&p, &end_t)) return nullptr;
    if (end_t.kind != TK_EOF) {
        cyq_err_set(err, 1, end_t.pos + 1, "query: unexpected trailing token");
        return nullptr;
    }
    return root;
}

// ---------- Evaluator ----------

typedef struct {
    ag_arena_t *arena;
    cyq_err_t *err;
    const cyq_var_t *vars;
    size_t nvars;
} q_eval_t;

static cyq_val_t *lookup_var(const cyq_var_t *vars, size_t nvars, const char *name,
                             size_t name_len) {
    for (size_t i = nvars; i > 0; --i) {
        if (vars[i - 1].name_len == name_len &&
            memcmp(vars[i - 1].name, name, name_len) == 0) {
            return vars[i - 1].val;
        }
    }
    return nullptr;
}

static bool eval_expr(q_eval_t *ev, const cyq_expr_t *e, cyq_val_t *in, cyq_val_list_t *out,
                      int depth);

static bool is_num(const cyq_val_t *v) {
    return v != nullptr && (v->type == CYQ_INT || v->type == CYQ_FLOAT);
}

static bool is_str_like(const cyq_val_t *v) {
    return v != nullptr && (v->type == CYQ_STR || v->type == CYQ_DATETIME);
}

static double as_double(const cyq_val_t *v) {
    return v->type == CYQ_INT ? (double)v->u.i : v->u.f;
}

static cyq_val_t *eval_add_vals(q_eval_t *ev, const cyq_val_t *a, const cyq_val_t *b,
                                bool allow_arr_append) {
    if (a == nullptr || a->type == CYQ_NULL) return cyq_val_clone(ev->arena, b);
    if (b == nullptr || b->type == CYQ_NULL) return cyq_val_clone(ev->arena, a);

    if (a->type == CYQ_INT && b->type == CYQ_INT) {
        int64_t sum = 0;
        if (!ckd_add(&sum, a->u.i, b->u.i)) {
            return cyq_val_int(ev->arena, sum);
        }
        return cyq_val_float(ev->arena, (double)a->u.i + (double)b->u.i);
    }
    if (is_num(a) && is_num(b)) {
        return cyq_val_float(ev->arena, as_double(a) + as_double(b));
    }
    if (is_str_like(a) && is_str_like(b)) {
        size_t total = 0;
        if (ckd_add(&total, a->u.s.len, b->u.s.len) || total > (16u << 20)) {
            cyq_err_set(ev->err, 0, 0, "query: string concatenation too large");
            return nullptr;
        }
        char *buf = (char *)ag_arena_alloc_aligned(ev->arena, total + 1, 1);
        if (buf == nullptr) return nullptr;
        if (a->u.s.len > 0) memcpy(buf, a->u.s.ptr, a->u.s.len);
        if (b->u.s.len > 0) memcpy(buf + a->u.s.len, b->u.s.ptr, b->u.s.len);
        buf[total] = '\0';
        return cyq_val_str_owned(ev->arena, buf, total);
    }
    if (a->type == CYQ_ARRAY && b->type == CYQ_ARRAY) {
        size_t total = 0;
        if (ckd_add(&total, (size_t)a->u.arr.len, (size_t)b->u.arr.len) || total > 1000000u) {
            cyq_err_set(ev->err, 0, 0, "query: array concatenation too large");
            return nullptr;
        }
        cyq_val_t *res = cyq_val_array(ev->arena);
        if (res == nullptr) return nullptr;
        for (size_t i = 0; i < a->u.arr.len; ++i) {
            cyq_val_t *c = cyq_val_clone(ev->arena, a->u.arr.items[i]);
            if (c == nullptr || !cyq_arr_push(ev->arena, res, c)) return nullptr;
        }
        for (size_t i = 0; i < b->u.arr.len; ++i) {
            cyq_val_t *c = cyq_val_clone(ev->arena, b->u.arr.items[i]);
            if (c == nullptr || !cyq_arr_push(ev->arena, res, c)) return nullptr;
        }
        return res;
    }
    if (allow_arr_append && a->type == CYQ_ARRAY) {
        cyq_val_t *res = cyq_val_clone(ev->arena, a);
        cyq_val_t *item = cyq_val_clone(ev->arena, b);
        if (res == nullptr || item == nullptr || !cyq_arr_push(ev->arena, res, item)) {
            return nullptr;
        }
        return res;
    }
    if (a->type == CYQ_MAP && b->type == CYQ_MAP) {
        cyq_val_t *res = cyq_val_clone(ev->arena, a);
        if (res == nullptr) return nullptr;
        for (size_t i = 0; i < b->map_len; ++i) {
            const cyq_kv_t *kv = &b->u.map.entries[i];
            cyq_val_t *v = cyq_val_clone(ev->arena, kv->val);
            if (v == nullptr || !cyq_map_set(ev->arena, res, kv->key, kv->key_len, v)) {
                return nullptr;
            }
        }
        return res;
    }
    cyq_err_set(ev->err, 0, 0, "query: cannot add %s and %s", cyq_type_name(a->type),
                cyq_type_name(b->type));
    return nullptr;
}

static cyq_val_t *eval_sub_vals(q_eval_t *ev, const cyq_val_t *a, const cyq_val_t *b) {
    if (a->type == CYQ_INT && b->type == CYQ_INT) {
        int64_t diff = 0;
        if (!ckd_sub(&diff, a->u.i, b->u.i)) {
            return cyq_val_int(ev->arena, diff);
        }
        return cyq_val_float(ev->arena, (double)a->u.i - (double)b->u.i);
    }
    if (is_num(a) && is_num(b)) {
        return cyq_val_float(ev->arena, as_double(a) - as_double(b));
    }
    if (a->type == CYQ_ARRAY && b->type == CYQ_ARRAY) {
        cyq_val_t *res = cyq_val_array(ev->arena);
        if (res == nullptr) return nullptr;
        for (size_t i = 0; i < a->u.arr.len; ++i) {
            bool found = false;
            for (size_t j = 0; j < b->u.arr.len; ++j) {
                if (cyq_val_equal(a->u.arr.items[i], b->u.arr.items[j])) {
                    found = true;
                    break;
                }
            }
            if (!found) {
                cyq_val_t *c = cyq_val_clone(ev->arena, a->u.arr.items[i]);
                if (c == nullptr || !cyq_arr_push(ev->arena, res, c)) return nullptr;
            }
        }
        return res;
    }
    cyq_err_set(ev->err, 0, 0, "query: cannot subtract %s and %s", cyq_type_name(a->type),
                cyq_type_name(b->type));
    return nullptr;
}

static cyq_val_t *eval_mul_vals_rec(q_eval_t *ev, const cyq_val_t *a, const cyq_val_t *b,
                                    int depth) {
    if (depth > CYQ_MAX_DEPTH) {
        cyq_err_set(ev->err, 0, 0, "query: object merge too deep");
        return nullptr;
    }
    if (a->type == CYQ_INT && b->type == CYQ_INT) {
        int64_t prod = 0;
        if (!ckd_mul(&prod, a->u.i, b->u.i)) {
            return cyq_val_int(ev->arena, prod);
        }
        return cyq_val_float(ev->arena, (double)a->u.i * (double)b->u.i);
    }
    if (is_num(a) && is_num(b)) {
        return cyq_val_float(ev->arena, as_double(a) * as_double(b));
    }
    if (is_str_like(a) && b->type == CYQ_INT) {
        if (b->u.i <= 0) return cyq_val_null(ev->arena);
        if (a->u.s.len == 0) return cyq_val_str(ev->arena, "", 0);
        size_t total = 0;
        if (ckd_mul(&total, a->u.s.len, (size_t)b->u.i) || total > (16u << 20)) {
            cyq_err_set(ev->err, 0, 0, "query: string repetition too large");
            return nullptr;
        }
        char *buf = (char *)ag_arena_alloc_aligned(ev->arena, total + 1, 1);
        if (buf == nullptr) return nullptr;
        for (int64_t i = 0; i < b->u.i; ++i) {
            if (a->u.s.len > 0) memcpy(buf + (size_t)i * a->u.s.len, a->u.s.ptr, a->u.s.len);
        }
        buf[total] = '\0';
        return cyq_val_str_owned(ev->arena, buf, total);
    }
    if (a->type == CYQ_MAP && b->type == CYQ_MAP) {
        // Recursive object merge
        cyq_val_t *res = cyq_val_clone(ev->arena, a);
        if (res == nullptr) return nullptr;
        for (size_t i = 0; i < b->map_len; ++i) {
            const cyq_kv_t *kv = &b->u.map.entries[i];
            cyq_val_t *existing = cyq_map_get(res, kv->key, kv->key_len);
            cyq_val_t *merged = nullptr;
            if (existing != nullptr && existing->type == CYQ_MAP && kv->val != nullptr &&
                kv->val->type == CYQ_MAP) {
                merged = eval_mul_vals_rec(ev, existing, kv->val, depth + 1);
            } else {
                merged = cyq_val_clone(ev->arena, kv->val);
            }
            if (merged == nullptr || !cyq_map_set(ev->arena, res, kv->key, kv->key_len, merged)) {
                return nullptr;
            }
        }
        return res;
    }
    cyq_err_set(ev->err, 0, 0, "query: cannot multiply %s and %s", cyq_type_name(a->type),
                cyq_type_name(b->type));
    return nullptr;
}

static cyq_val_t *eval_mul_vals(q_eval_t *ev, const cyq_val_t *a, const cyq_val_t *b) {
    return eval_mul_vals_rec(ev, a, b, 0);
}

static cyq_val_t *eval_div_vals(q_eval_t *ev, const cyq_val_t *a, const cyq_val_t *b) {
    if (is_num(a) && is_num(b)) {
        double bd = as_double(b);
        if (bd == 0.0) {
            cyq_err_set(ev->err, 0, 0, "query: division by zero");
            return nullptr;
        }
        return cyq_val_float(ev->arena, as_double(a) / bd);
    }
    if (is_str_like(a) && is_str_like(b)) {
        cyq_val_t *arr = cyq_val_array(ev->arena);
        if (arr == nullptr) return nullptr;
        if (b->u.s.len == 0) {
            for (size_t i = 0; i < a->u.s.len; ++i) {
                cyq_val_t *ch = cyq_val_str(ev->arena, a->u.s.ptr + i, 1);
                if (ch == nullptr || !cyq_arr_push(ev->arena, arr, ch)) return nullptr;
            }
            return arr;
        }
        size_t pos = 0;
        while (pos <= a->u.s.len) {
            const char *hit =
                ag_simd_find_lit(a->u.s.ptr + pos, a->u.s.len - pos, b->u.s.ptr, b->u.s.len);
            if (hit == nullptr) {
                cyq_val_t *part = cyq_val_str(ev->arena, a->u.s.ptr + pos, a->u.s.len - pos);
                if (part == nullptr || !cyq_arr_push(ev->arena, arr, part)) return nullptr;
                break;
            }
            size_t plen = (size_t)(hit - (a->u.s.ptr + pos));
            cyq_val_t *part = cyq_val_str(ev->arena, a->u.s.ptr + pos, plen);
            if (part == nullptr || !cyq_arr_push(ev->arena, arr, part)) return nullptr;
            pos += plen + b->u.s.len;
        }
        return arr;
    }
    cyq_err_set(ev->err, 0, 0, "query: cannot divide %s and %s", cyq_type_name(a->type),
                cyq_type_name(b->type));
    return nullptr;
}

// ---------- Path Mutation & Deletion Engine ----------

typedef enum : uint8_t {
    PS_FIELD,
    PS_INDEX,
    PS_ITER,
    PS_SELECT,
} pstep_kind_t;

typedef struct {
    pstep_kind_t kind;
    const char *field;
    size_t field_len;
    const cyq_expr_t *expr; // index expr or select cond expr
} pstep_t;

static bool flatten_path_steps(const cyq_expr_t *e, pstep_t *steps, size_t max_steps, size_t *n) {
    if (e == nullptr) return false;
    switch (e->kind) {
    case EX_IDENT:
        return true;
    case EX_FIELD:
        if (!flatten_path_steps(e->u.field.base, steps, max_steps, n)) return false;
        if (*n >= max_steps) return false;
        steps[(*n)++] = (pstep_t){
            .kind = PS_FIELD,
            .field = e->u.field.name,
            .field_len = e->u.field.len,
        };
        return true;
    case EX_INDEX:
        if (!flatten_path_steps(e->u.index.base, steps, max_steps, n)) return false;
        if (*n >= max_steps) return false;
        steps[(*n)++] = (pstep_t){
            .kind = PS_INDEX,
            .expr = e->u.index.idx,
        };
        return true;
    case EX_ITER:
        if (!flatten_path_steps(e->u.iter.base, steps, max_steps, n)) return false;
        if (*n >= max_steps) return false;
        steps[(*n)++] = (pstep_t){.kind = PS_ITER};
        return true;
    case EX_PIPE:
        return flatten_path_steps(e->u.bin.lhs, steps, max_steps, n) &&
               flatten_path_steps(e->u.bin.rhs, steps, max_steps, n);
    case EX_CALL:
        if (e->u.call.name_len == 6 && memcmp(e->u.call.name, "select", 6) == 0 &&
            e->u.call.nargs == 1) {
            if (*n >= max_steps) return false;
            steps[(*n)++] = (pstep_t){.kind = PS_SELECT, .expr = e->u.call.args[0]};
            return true;
        }
        return false;
    default:
        return false;
    }
}

static bool eval_single_val(q_eval_t *ev, const cyq_expr_t *e, cyq_val_t *in, cyq_val_t **out_v,
                            bool *out_empty, int depth) {
    cyq_val_list_t list;
    cyq_list_init(&list);
    bool ok = eval_expr(ev, e, in, &list, depth + 1);
    if (!ok) {
        cyq_list_destroy(&list);
        return false;
    }
    if (list.len == 0) {
        *out_v = nullptr;
        if (out_empty != nullptr) *out_empty = true;
    } else {
        *out_v = list.items[0];
        if (out_empty != nullptr) *out_empty = false;
    }
    cyq_list_destroy(&list);
    return true;
}

static bool apply_leaf_mutation(q_eval_t *ev, cyq_val_t *root, cyq_val_t *cur, ex_op_t op,
                                const cyq_expr_t *rhs_expr, cyq_val_t **out_val, bool *out_delete,
                                int depth) {
    *out_delete = false;
    if (op == OP_UPDATE) {
        bool is_empty = false;
        cyq_val_t *nv = nullptr;
        if (!eval_single_val(ev, rhs_expr, cur != nullptr ? cur : cyq_val_null(ev->arena), &nv,
                             &is_empty, depth + 1)) {
            return false;
        }
        if (is_empty) {
            *out_delete = true;
            *out_val = nullptr;
            return true;
        }
        *out_val = cyq_val_clone(ev->arena, nv);
        return *out_val != nullptr;
    }

    bool is_empty = false;
    cyq_val_t *rhs = nullptr;
    if (!eval_single_val(ev, rhs_expr, root, &rhs, &is_empty, depth + 1)) {
        return false;
    }
    if (is_empty) {
        *out_delete = true;
        *out_val = nullptr;
        return true;
    }

    cyq_val_t *c = cur != nullptr ? cur : cyq_val_null(ev->arena);
    switch (op) {
    case OP_SET:
        *out_val = cyq_val_clone(ev->arena, rhs);
        return *out_val != nullptr;
    case OP_ADD_EQ:
        *out_val = eval_add_vals(ev, c, rhs, true);
        return *out_val != nullptr;
    case OP_SUB_EQ:
        *out_val = eval_sub_vals(ev, c, rhs);
        return *out_val != nullptr;
    case OP_MUL_EQ:
        *out_val = eval_mul_vals(ev, c, rhs);
        return *out_val != nullptr;
    case OP_DIV_EQ:
        *out_val = eval_div_vals(ev, c, rhs);
        return *out_val != nullptr;
    case OP_ALT_EQ:
        *out_val = cyq_val_truthy(c) ? c : cyq_val_clone(ev->arena, rhs);
        return *out_val != nullptr;
    default:
        return false;
    }
}

static bool mutate_at_steps(q_eval_t *ev, cyq_val_t *root, cyq_val_t **slot, const pstep_t *steps,
                            size_t nsteps, size_t idx, bool is_del, ex_op_t op,
                            const cyq_expr_t *rhs, bool *deleted, int depth) {
    *deleted = false;
    if (depth > CYQ_MAX_DEPTH) {
        cyq_err_set(ev->err, 0, 0, "query: maximum mutation depth exceeded");
        return false;
    }
    if (idx == nsteps) {
        if (is_del) {
            *deleted = true;
            return true;
        }
        cyq_val_t *nv = nullptr;
        if (!apply_leaf_mutation(ev, root, *slot, op, rhs, &nv, deleted, depth + 1)) {
            return false;
        }
        if (!*deleted) {
            *slot = nv;
        }
        return true;
    }

    const pstep_t *st = &steps[idx];
    if (st->kind == PS_SELECT) {
        cyq_val_t *cond_v = nullptr;
        bool is_empty = false;
        if (!eval_single_val(ev, st->expr, *slot != nullptr ? *slot : cyq_val_null(ev->arena),
                             &cond_v, &is_empty, depth + 1)) {
            return false;
        }
        if (is_empty || !cyq_val_truthy(cond_v)) {
            return true; // predicate false: leave untouched
        }
        return mutate_at_steps(ev, root, slot, steps, nsteps, idx + 1, is_del, op, rhs, deleted,
                               depth + 1);
    }

    if (st->kind == PS_FIELD) {
        if (*slot == nullptr || (*slot)->type == CYQ_NULL) {
            if (is_del) return true;
            // Auto-vivify missing intermediate map!
            *slot = cyq_val_map(ev->arena);
            if (*slot == nullptr) return false;
        }
        if ((*slot)->type != CYQ_MAP) {
            if (is_del) return true;
            cyq_err_set(ev->err, 0, 0, "query: cannot set field '%.*s' on %s", (int)st->field_len,
                        st->field, cyq_type_name((*slot)->type));
            return false;
        }
        cyq_kv_t *kv = cyq_map_find(*slot, st->field, st->field_len);
        cyq_val_t *child = kv != nullptr ? kv->val : nullptr;
        bool child_del = false;
        if (!mutate_at_steps(ev, root, &child, steps, nsteps, idx + 1, is_del, op, rhs, &child_del,
                             depth + 1)) {
            return false;
        }
        if (child_del) {
            (void)cyq_map_del(ev->arena, *slot, st->field, st->field_len);
        } else if (child != nullptr) {
            if (!cyq_map_set(ev->arena, *slot, st->field, st->field_len, child)) return false;
        }
        return true;
    }

    if (st->kind == PS_INDEX) {
        cyq_val_t *iv = nullptr;
        bool is_empty = false;
        if (!eval_single_val(ev, st->expr, root, &iv, &is_empty, depth + 1)) return false;
        if (is_empty || iv == nullptr) return true;

        if (is_str_like(iv)) {
            // Dynamic map key: .["foo"] = 1
            if (*slot == nullptr || (*slot)->type == CYQ_NULL) {
                if (is_del) return true;
                *slot = cyq_val_map(ev->arena);
                if (*slot == nullptr) return false;
            }
            if ((*slot)->type != CYQ_MAP) {
                if (is_del) return true;
                cyq_err_set(ev->err, 0, 0, "query: cannot index %s with string",
                            cyq_type_name((*slot)->type));
                return false;
            }
            cyq_kv_t *kv = cyq_map_find(*slot, iv->u.s.ptr, iv->u.s.len);
            cyq_val_t *child = kv != nullptr ? kv->val : nullptr;
            bool child_del = false;
            if (!mutate_at_steps(ev, root, &child, steps, nsteps, idx + 1, is_del, op, rhs,
                                 &child_del, depth + 1)) {
                return false;
            }
            if (child_del) {
                (void)cyq_map_del(ev->arena, *slot, iv->u.s.ptr, iv->u.s.len);
            } else if (child != nullptr) {
                if (!cyq_map_set(ev->arena, *slot, iv->u.s.ptr, iv->u.s.len, child)) return false;
            }
            return true;
        }

        if (iv->type != CYQ_INT) {
            cyq_err_set(ev->err, 0, 0, "query: index must be integer or string");
            return false;
        }
        if (*slot == nullptr || (*slot)->type == CYQ_NULL) {
            if (is_del) return true;
            *slot = cyq_val_array(ev->arena);
            if (*slot == nullptr) return false;
        }
        if ((*slot)->type != CYQ_ARRAY) {
            if (is_del) return true;
            cyq_err_set(ev->err, 0, 0, "query: cannot index %s with integer",
                        cyq_type_name((*slot)->type));
            return false;
        }
        int64_t pos = iv->u.i;
        if (pos < 0) pos += (int64_t)(*slot)->u.arr.len;
        if (pos < 0) {
            if (is_del) return true;
            cyq_err_set(ev->err, 0, 0, "query: negative array index out of bounds");
            return false;
        }
        if ((size_t)pos >= (*slot)->u.arr.len) {
            if (is_del) return true;
            if (pos > 1000000) {
                cyq_err_set(ev->err, 0, 0, "query: array index out of bounds");
                return false;
            }
            while ((*slot)->u.arr.len <= (size_t)pos) {
                if (!cyq_arr_push(ev->arena, *slot, cyq_val_null(ev->arena))) return false;
            }
        }
        cyq_val_t *child = (*slot)->u.arr.items[(size_t)pos];
        bool child_del = false;
        if (!mutate_at_steps(ev, root, &child, steps, nsteps, idx + 1, is_del, op, rhs, &child_del,
                             depth + 1)) {
            return false;
        }
        if (child_del) {
            (void)cyq_arr_del(*slot, (size_t)pos);
        } else {
            (*slot)->u.arr.items[(size_t)pos] = child;
        }
        return true;
    }

    if (st->kind == PS_ITER) {
        if (*slot == nullptr || (*slot)->type == CYQ_NULL) return true;
        if ((*slot)->type == CYQ_ARRAY) {
            // Iterate backwards if deleting so indices remain valid, or rebuild
            cyq_val_t *arr = *slot;
            uint32_t write_i = 0;
            for (uint32_t i = 0; i < arr->u.arr.len; ++i) {
                cyq_val_t *child = arr->u.arr.items[i];
                bool child_del = false;
                if (!mutate_at_steps(ev, root, &child, steps, nsteps, idx + 1, is_del, op, rhs,
                                     &child_del, depth + 1)) {
                    return false;
                }
                if (!child_del) {
                    arr->u.arr.items[write_i++] = child;
                }
            }
            arr->u.arr.len = write_i;
            return true;
        }
        if ((*slot)->type == CYQ_MAP) {
            cyq_val_t *map = *slot;
            for (size_t i = 0; i < map->map_len;) {
                cyq_val_t *child = map->u.map.entries[i].val;
                bool child_del = false;
                if (!mutate_at_steps(ev, root, &child, steps, nsteps, idx + 1, is_del, op, rhs,
                                     &child_del, depth + 1)) {
                    return false;
                }
                if (child_del) {
                    (void)cyq_map_del(ev->arena, map, map->u.map.entries[i].key,
                                      map->u.map.entries[i].key_len);
                } else {
                    map->u.map.entries[i].val = child;
                    i++;
                }
            }
            return true;
        }
        return true;
    }
    return false;
}

// ---------- Sorting Helpers ----------

static int qsort_val_cmp(const void *a, const void *b) {
    const cyq_val_t *va = *(const cyq_val_t *const *)a;
    const cyq_val_t *vb = *(const cyq_val_t *const *)b;
    return cyq_val_compare(va, vb);
}

static int qsort_str_val_cmp(const void *a, const void *b) {
    const cyq_val_t *va = *(const cyq_val_t *const *)a;
    const cyq_val_t *vb = *(const cyq_val_t *const *)b;
    size_t la = va->u.s.len;
    size_t lb = vb->u.s.len;
    size_t ml = la < lb ? la : lb;
    if (ml > 0) {
        int c = memcmp(va->u.s.ptr, vb->u.s.ptr, ml);
        if (c != 0) return c;
    }
    return la < lb ? -1 : (la > lb ? 1 : 0);
}

typedef struct {
    cyq_val_t *key;
    cyq_val_t *val;
    size_t orig_idx;
} sort_pair_t;

static int qsort_pair_cmp(const void *a, const void *b) {
    const sort_pair_t *pa = (const sort_pair_t *)a;
    const sort_pair_t *pb = (const sort_pair_t *)b;
    int c = cyq_val_compare(pa->key, pb->key);
    if (c != 0) return c;
    return pa->orig_idx < pb->orig_idx ? -1 : (pa->orig_idx > pb->orig_idx ? 1 : 0);
}

static size_t utf8_codepoint_len(const char *s, size_t nbytes) {
    size_t count = 0;
    for (size_t i = 0; i < nbytes; ++i) {
        if (((unsigned char)s[i] & 0xC0u) != 0x80u) {
            count++;
        }
    }
    return count;
}

// Length in bytes of the next valid UTF-8 codepoint at s[0..rem-1], or 1 for invalid raw bytes.
static inline size_t utf8_next_seq_len(const uint8_t *s, size_t rem) {
    uint8_t b0 = s[0];
    if (b0 < 0x80u) {
        return 1;
    }
    if (b0 >= 0xC2u && b0 <= 0xDFu) {
        if (rem >= 2 && (s[1] & 0xC0u) == 0x80u) {
            return 2;
        }
        return 1;
    }
    if (b0 >= 0xE0u && b0 <= 0xEFu) {
        if (rem >= 3 && (s[1] & 0xC0u) == 0x80u && (s[2] & 0xC0u) == 0x80u) {
            uint32_t cp = ((uint32_t)(b0 & 0x0Fu) << 12) | ((uint32_t)(s[1] & 0x3Fu) << 6) |
                          (uint32_t)(s[2] & 0x3Fu);
            if (cp >= 0x800u && !(cp >= 0xD800u && cp <= 0xDFFFu)) {
                return 3;
            }
        }
        return 1;
    }
    if (b0 >= 0xF0u && b0 <= 0xF4u) {
        if (rem >= 4 && (s[1] & 0xC0u) == 0x80u && (s[2] & 0xC0u) == 0x80u &&
            (s[3] & 0xC0u) == 0x80u) {
            uint32_t cp = ((uint32_t)(b0 & 0x07u) << 18) | ((uint32_t)(s[1] & 0x3Fu) << 12) |
                          ((uint32_t)(s[2] & 0x3Fu) << 6) | (uint32_t)(s[3] & 0x3Fu);
            if (cp >= 0x10000u && cp <= 0x10FFFFu) {
                return 4;
            }
        }
        return 1;
    }
    return 1;
}

// ---------- Builtin Evaluation ----------

static bool eq_name(const char *name, size_t len, const char *lit) {
    size_t n = strlen(lit);
    return len == n && memcmp(name, lit, n) == 0;
}

static bool eval_builtin(q_eval_t *ev, const cyq_expr_t *e, cyq_val_t *in, cyq_val_list_t *out,
                         int depth) {
    const char *nm = e->u.call.name;
    size_t nl = e->u.call.name_len;
    size_t na = e->u.call.nargs;

    if (eq_name(nm, nl, "empty") && na == 0) {
        return true;
    }
    if (eq_name(nm, nl, "not") && na == 0) {
        return cyq_list_push(out, cyq_val_bool(ev->arena, !cyq_val_truthy(in)));
    }
    if (eq_name(nm, nl, "type") && na == 0) {
        const char *tn = cyq_type_name(in != nullptr ? in->type : CYQ_NULL);
        return cyq_list_push(out, cyq_val_str_cstr(ev->arena, tn));
    }
    if (eq_name(nm, nl, "length") && na == 0) {
        if (in == nullptr || in->type == CYQ_NULL) {
            return cyq_list_push(out, cyq_val_int(ev->arena, 0));
        }
        if (is_str_like(in)) {
            return cyq_list_push(out, cyq_val_int(ev->arena,
                                                  (int64_t)utf8_codepoint_len(in->u.s.ptr,
                                                                              in->u.s.len)));
        }
        if (in->type == CYQ_ARRAY) {
            return cyq_list_push(out, cyq_val_int(ev->arena, (int64_t)in->u.arr.len));
        }
        if (in->type == CYQ_MAP) {
            return cyq_list_push(out, cyq_val_int(ev->arena, (int64_t)in->map_len));
        }
        if (in->type == CYQ_INT) {
            if (in->u.i == INT64_MIN) {
                return cyq_list_push(out, cyq_val_float(ev->arena, -(double)INT64_MIN));
            }
            int64_t v = in->u.i < 0 ? -in->u.i : in->u.i;
            return cyq_list_push(out, cyq_val_int(ev->arena, v));
        }
        if (in->type == CYQ_FLOAT) {
            return cyq_list_push(out, cyq_val_float(ev->arena, fabs(in->u.f)));
        }
        cyq_err_set(ev->err, 0, 0, "query: %s has no length", cyq_type_name(in->type));
        return false;
    }
    if ((eq_name(nm, nl, "keys") || eq_name(nm, nl, "keys_unsorted")) && na == 0) {
        bool do_sort = eq_name(nm, nl, "keys");
        cyq_val_t *arr = cyq_val_array(ev->arena);
        if (arr == nullptr) return false;
        if (in != nullptr && in->type == CYQ_MAP) {
            uint32_t n = in->map_len;
            if (n > 0) {
                cyq_val_t **items = (cyq_val_t **)ag_arena_alloc_aligned(
                    ev->arena, (size_t)n * sizeof(cyq_val_t *), alignof(cyq_val_t *));
                if (items == nullptr) return false;
                for (uint32_t i = 0; i < n; ++i) {
                    cyq_val_t *k = cyq_val_str_owned(ev->arena, in->u.map.entries[i].key,
                                                     in->u.map.entries[i].key_len);
                    if (k == nullptr) return false;
                    items[i] = k;
                }
                arr->u.arr.items = items;
                arr->u.arr.len = n;
                arr->u.arr.cap = n;
                if (do_sort && n > 1) {
                    qsort(arr->u.arr.items, n, sizeof(cyq_val_t *), qsort_str_val_cmp);
                }
            }
            return cyq_list_push(out, arr);
        }
        if (in != nullptr && in->type == CYQ_ARRAY) {
            for (size_t i = 0; i < in->u.arr.len; ++i) {
                if (!cyq_arr_push(ev->arena, arr, cyq_val_int(ev->arena, (int64_t)i))) return false;
            }
            return cyq_list_push(out, arr);
        }
        cyq_err_set(ev->err, 0, 0, "query: %s has no keys",
                    cyq_type_name(in != nullptr ? in->type : CYQ_NULL));
        return false;
    }
    if (eq_name(nm, nl, "values") && na == 0) {
        if (in == nullptr || in->type == CYQ_NULL) {
            return true; // empty
        }
        if (in->type == CYQ_MAP) {
            cyq_val_t *arr = cyq_val_array(ev->arena);
            if (arr == nullptr) return false;
            for (size_t i = 0; i < in->map_len; ++i) {
                if (!cyq_arr_push(ev->arena, arr, in->u.map.entries[i].val)) return false;
            }
            return cyq_list_push(out, arr);
        }
        return cyq_list_push(out, in);
    }
    if (eq_name(nm, nl, "select") && na == 1) {
        cyq_val_list_t conds;
        cyq_list_init(&conds);
        bool ok = eval_expr(ev, e->u.call.args[0], in, &conds, depth + 1);
        if (ok) {
            for (size_t i = 0; i < conds.len; ++i) {
                if (cyq_val_truthy(conds.items[i])) {
                    ok = cyq_list_push(out, in);
                    break;
                }
            }
        }
        cyq_list_destroy(&conds);
        return ok;
    }
    if (eq_name(nm, nl, "has") && na == 1) {
        cyq_val_t *arg = nullptr;
        bool is_empty = false;
        if (!eval_single_val(ev, e->u.call.args[0], in, &arg, &is_empty, depth + 1)) return false;
        if (is_empty || arg == nullptr) return true;
        bool found = false;
        if (in != nullptr && in->type == CYQ_MAP && is_str_like(arg)) {
            found = cyq_map_find(in, arg->u.s.ptr, arg->u.s.len) != nullptr;
        } else if (in != nullptr && in->type == CYQ_ARRAY && arg->type == CYQ_INT) {
            found = arg->u.i >= 0 && (size_t)arg->u.i < in->u.arr.len;
        }
        return cyq_list_push(out, cyq_val_bool(ev->arena, found));
    }
    if (eq_name(nm, nl, "contains") && na == 1) {
        cyq_val_t *arg = nullptr;
        bool is_empty = false;
        if (!eval_single_val(ev, e->u.call.args[0], in, &arg, &is_empty, depth + 1)) return false;
        if (is_empty || arg == nullptr) return true;
        return cyq_list_push(out, cyq_val_bool(ev->arena, cyq_val_contains(in, arg)));
    }
    if ((eq_name(nm, nl, "startswith") || eq_name(nm, nl, "endswith")) && na == 1) {
        bool is_start = eq_name(nm, nl, "startswith");
        cyq_val_t *arg = nullptr;
        bool is_empty = false;
        if (!eval_single_val(ev, e->u.call.args[0], in, &arg, &is_empty, depth + 1)) return false;
        if (is_empty || arg == nullptr) return true;
        if (!is_str_like(in) || !is_str_like(arg)) {
            return cyq_list_push(out, cyq_val_bool(ev->arena, false));
        }
        bool matched = false;
        if (arg->u.s.len <= in->u.s.len) {
            if (is_start) {
                matched = (arg->u.s.len == 0 || memcmp(in->u.s.ptr, arg->u.s.ptr, arg->u.s.len) == 0);
            } else {
                size_t off = in->u.s.len - arg->u.s.len;
                matched =
                    (arg->u.s.len == 0 || memcmp(in->u.s.ptr + off, arg->u.s.ptr, arg->u.s.len) == 0);
            }
        }
        return cyq_list_push(out, cyq_val_bool(ev->arena, matched));
    }
    if (eq_name(nm, nl, "test") && (na == 1 || na == 2)) {
        cyq_val_t *pat = nullptr;
        bool is_empty = false;
        if (!eval_single_val(ev, e->u.call.args[0], in, &pat, &is_empty, depth + 1)) return false;
        if (is_empty || pat == nullptr) return true;
        if (!is_str_like(in) || !is_str_like(pat)) {
            return cyq_list_push(out, cyq_val_bool(ev->arena, false));
        }
        int cflags = REG_EXTENDED | REG_NOSUB;
        if (na == 2) {
            cyq_val_t *flg = nullptr;
            if (!eval_single_val(ev, e->u.call.args[1], in, &flg, &is_empty, depth + 1)) {
                return false;
            }
            if (flg != nullptr && is_str_like(flg)) {
                for (size_t i = 0; i < flg->u.s.len; ++i) {
                    if (flg->u.s.ptr[i] == 'i') cflags |= REG_ICASE;
                }
            }
        }
        char pat_stack[256];
        char *pat_heap = nullptr;
        const char *pat_cstr = pat_stack;
        if (pat->u.s.len < sizeof(pat_stack)) {
            if (pat->u.s.len > 0) memcpy(pat_stack, pat->u.s.ptr, pat->u.s.len);
            pat_stack[pat->u.s.len] = '\0';
        } else {
            pat_heap = (char *)malloc(pat->u.s.len + 1);
            if (pat_heap == nullptr) return false;
            memcpy(pat_heap, pat->u.s.ptr, pat->u.s.len);
            pat_heap[pat->u.s.len] = '\0';
            pat_cstr = pat_heap;
        }
        regex_t re;
        int rc = regcomp(&re, pat_cstr, cflags);
        free(pat_heap);
        if (rc != 0) {
            // Fallback to glob/literal check if pattern isn't valid ERE
            bool gm = ag_glob_match(pat->u.s.ptr, pat->u.s.len, in->u.s.ptr, in->u.s.len);
            return cyq_list_push(out, cyq_val_bool(ev->arena, gm));
        }
        char in_stack[256];
        char *in_heap = nullptr;
        const char *in_cstr = in_stack;
        if (in->u.s.len < sizeof(in_stack)) {
            if (in->u.s.len > 0) memcpy(in_stack, in->u.s.ptr, in->u.s.len);
            in_stack[in->u.s.len] = '\0';
        } else {
            in_heap = (char *)malloc(in->u.s.len + 1);
            if (in_heap == nullptr) {
                regfree(&re);
                return false;
            }
            memcpy(in_heap, in->u.s.ptr, in->u.s.len);
            in_heap[in->u.s.len] = '\0';
            in_cstr = in_heap;
        }
        bool matched = (regexec(&re, in_cstr, 0, nullptr, 0) == 0);
        free(in_heap);
        regfree(&re);
        return cyq_list_push(out, cyq_val_bool(ev->arena, matched));
    }
    if (eq_name(nm, nl, "map") && na == 1) {
        if (in == nullptr || (in->type != CYQ_ARRAY && in->type != CYQ_MAP)) {
            cyq_err_set(ev->err, 0, 0, "query: cannot map over %s",
                        cyq_type_name(in != nullptr ? in->type : CYQ_NULL));
            return false;
        }
        cyq_val_t *res = cyq_val_array(ev->arena);
        if (res == nullptr) return false;
        cyq_val_list_t tmp;
        cyq_list_init(&tmp);
        bool ok = true;
        if (in->type == CYQ_ARRAY) {
            for (size_t i = 0; ok && i < in->u.arr.len; ++i) {
                tmp.len = 0;
                ok = eval_expr(ev, e->u.call.args[0], in->u.arr.items[i], &tmp, depth + 1);
                for (size_t j = 0; ok && j < tmp.len; ++j) {
                    ok = cyq_arr_push(ev->arena, res, tmp.items[j]);
                }
            }
        } else {
            for (size_t i = 0; ok && i < in->map_len; ++i) {
                tmp.len = 0;
                ok = eval_expr(ev, e->u.call.args[0], in->u.map.entries[i].val, &tmp, depth + 1);
                for (size_t j = 0; ok && j < tmp.len; ++j) {
                    ok = cyq_arr_push(ev->arena, res, tmp.items[j]);
                }
            }
        }
        cyq_list_destroy(&tmp);
        if (!ok) return false;
        return cyq_list_push(out, res);
    }
    if (eq_name(nm, nl, "add") && na == 0) {
        if (in == nullptr || in->type != CYQ_ARRAY) {
            cyq_err_set(ev->err, 0, 0, "query: add requires an array");
            return false;
        }
        if (in->u.arr.len == 0) {
            return cyq_list_push(out, cyq_val_null(ev->arena));
        }
        cyq_val_t *acc = cyq_val_clone(ev->arena, in->u.arr.items[0]);
        for (size_t i = 1; i < in->u.arr.len; ++i) {
            acc = eval_add_vals(ev, acc, in->u.arr.items[i], false);
            if (acc == nullptr) return false;
        }
        return cyq_list_push(out, acc);
    }
    if (eq_name(nm, nl, "sort") && na == 0) {
        if (in == nullptr || in->type != CYQ_ARRAY) {
            cyq_err_set(ev->err, 0, 0, "query: sort requires an array");
            return false;
        }
        cyq_val_t *res = cyq_val_clone(ev->arena, in);
        if (res == nullptr) return false;
        if (res->u.arr.len > 1) {
            qsort(res->u.arr.items, res->u.arr.len, sizeof(cyq_val_t *), qsort_val_cmp);
        }
        return cyq_list_push(out, res);
    }
    if ((eq_name(nm, nl, "sort_by") || eq_name(nm, nl, "unique_by")) && na == 1) {
        bool dedup = eq_name(nm, nl, "unique_by");
        if (in == nullptr || in->type != CYQ_ARRAY) {
            cyq_err_set(ev->err, 0, 0, "query: %s requires an array", nm);
            return false;
        }
        size_t n = in->u.arr.len;
        cyq_val_t *res = cyq_val_array(ev->arena);
        if (res == nullptr) return false;
        if (n == 0) return cyq_list_push(out, res);

        sort_pair_t *pairs = (sort_pair_t *)malloc(n * sizeof(sort_pair_t));
        if (pairs == nullptr) return false;
        bool ok = true;
        for (size_t i = 0; i < n; ++i) {
            cyq_val_t *kv = nullptr;
            bool is_empty = false;
            ok = eval_single_val(ev, e->u.call.args[0], in->u.arr.items[i], &kv, &is_empty,
                                 depth + 1);
            if (!ok) break;
            pairs[i] = (sort_pair_t){
                .key = kv != nullptr ? kv : cyq_val_null(ev->arena),
                .val = in->u.arr.items[i],
                .orig_idx = i,
            };
        }
        if (ok) {
            qsort(pairs, n, sizeof(sort_pair_t), qsort_pair_cmp);
            for (size_t i = 0; ok && i < n; ++i) {
                if (dedup && i > 0 && cyq_val_equal(pairs[i].key, pairs[i - 1].key)) continue;
                ok = cyq_arr_push(ev->arena, res, pairs[i].val);
            }
        }
        free(pairs);
        return ok && cyq_list_push(out, res);
    }
    if (eq_name(nm, nl, "unique") && na == 0) {
        if (in == nullptr || in->type != CYQ_ARRAY) {
            cyq_err_set(ev->err, 0, 0, "query: unique requires an array");
            return false;
        }
        cyq_val_t *sorted = cyq_val_clone(ev->arena, in);
        if (sorted == nullptr) return false;
        if (sorted->u.arr.len > 1) {
            qsort(sorted->u.arr.items, sorted->u.arr.len, sizeof(cyq_val_t *), qsort_val_cmp);
        }
        cyq_val_t *res = cyq_val_array(ev->arena);
        if (res == nullptr) return false;
        for (size_t i = 0; i < sorted->u.arr.len; ++i) {
            if (i == 0 || !cyq_val_equal(sorted->u.arr.items[i], sorted->u.arr.items[i - 1])) {
                if (!cyq_arr_push(ev->arena, res, sorted->u.arr.items[i])) return false;
            }
        }
        return cyq_list_push(out, res);
    }
    if (eq_name(nm, nl, "reverse") && na == 0) {
        if (in != nullptr && in->type == CYQ_ARRAY) {
            cyq_val_t *res = cyq_val_array(ev->arena);
            if (res == nullptr) return false;
            for (size_t i = in->u.arr.len; i > 0; --i) {
                if (!cyq_arr_push(ev->arena, res, in->u.arr.items[i - 1])) return false;
            }
            return cyq_list_push(out, res);
        }
        if (is_str_like(in)) {
            size_t slen = in->u.s.len;
            char *buf = (char *)ag_arena_alloc_aligned(ev->arena, slen + 1, 1);
            if (buf == nullptr) return false;
            const uint8_t *src = (const uint8_t *)in->u.s.ptr;
            size_t pos = 0;
            size_t dst = slen;
            while (pos < slen) {
                size_t clen = utf8_next_seq_len(src + pos, slen - pos);
                dst -= clen;
                memcpy(buf + dst, src + pos, clen);
                pos += clen;
            }
            buf[slen] = '\0';
            return cyq_list_push(out, cyq_val_str_owned(ev->arena, buf, slen));
        }
        cyq_err_set(ev->err, 0, 0, "query: reverse requires array or string");
        return false;
    }
    if (eq_name(nm, nl, "first")) {
        if (na == 0) {
            if (in != nullptr && in->type == CYQ_ARRAY) {
                cyq_val_t *v = in->u.arr.len > 0 ? in->u.arr.items[0] : cyq_val_null(ev->arena);
                return cyq_list_push(out, v);
            }
            cyq_err_set(ev->err, 0, 0, "query: first requires an array");
            return false;
        }
        if (na == 1) {
            cyq_val_list_t tmp;
            cyq_list_init(&tmp);
            bool ok = eval_expr(ev, e->u.call.args[0], in, &tmp, depth + 1);
            if (ok && tmp.len > 0) ok = cyq_list_push(out, tmp.items[0]);
            cyq_list_destroy(&tmp);
            return ok;
        }
    }
    if (eq_name(nm, nl, "last")) {
        if (na == 0) {
            if (in != nullptr && in->type == CYQ_ARRAY) {
                cyq_val_t *v = in->u.arr.len > 0 ? in->u.arr.items[in->u.arr.len - 1]
                                                 : cyq_val_null(ev->arena);
                return cyq_list_push(out, v);
            }
            cyq_err_set(ev->err, 0, 0, "query: last requires an array");
            return false;
        }
        if (na == 1) {
            cyq_val_list_t tmp;
            cyq_list_init(&tmp);
            bool ok = eval_expr(ev, e->u.call.args[0], in, &tmp, depth + 1);
            if (ok && tmp.len > 0) ok = cyq_list_push(out, tmp.items[tmp.len - 1]);
            cyq_list_destroy(&tmp);
            return ok;
        }
    }
    if (eq_name(nm, nl, "tostring") && na == 0) {
        if (is_str_like(in)) {
            return cyq_list_push(out, cyq_val_str(ev->arena, in->u.s.ptr, in->u.s.len));
        }
        ag_buf_t b;
        ag_buf_init(&b);
        cyq_emit_opts_t eo = {.format = CYQ_FMT_JSON, .compact = true};
        bool ok = cyq_emit_val(in, &eo, &b, ev->err);
        if (ok && b.len > 0 && b.data[b.len - 1] == '\n') b.len--;
        cyq_val_t *sv = ok ? cyq_val_str(ev->arena, b.data != nullptr ? b.data : "", b.len) : nullptr;
        ag_buf_destroy(&b);
        return sv != nullptr && cyq_list_push(out, sv);
    }
    if (eq_name(nm, nl, "tonumber") && na == 0) {
        if (is_num(in)) return cyq_list_push(out, in);
        if (is_str_like(in) && in->u.s.len > 0 && in->u.s.len < 256) {
            char tmp[256];
            memcpy(tmp, in->u.s.ptr, in->u.s.len);
            tmp[in->u.s.len] = '\0';
            char *ep = nullptr;
            errno = 0;
            long long iv = strtoll(tmp, &ep, 10);
            if (errno == 0 && ep == tmp + in->u.s.len) {
                return cyq_list_push(out, cyq_val_int(ev->arena, (int64_t)iv));
            }
            errno = 0;
            double dv = strtod(tmp, &ep);
            if (errno == 0 && ep == tmp + in->u.s.len) {
                return cyq_list_push(out, cyq_val_float(ev->arena, dv));
            }
        }
        cyq_err_set(ev->err, 0, 0, "query: cannot convert value to number");
        return false;
    }
    if (eq_name(nm, nl, "to_entries") && na == 0) {
        cyq_val_t *arr = cyq_val_array(ev->arena);
        if (arr == nullptr) return false;
        if (in != nullptr && in->type == CYQ_MAP) {
            for (size_t i = 0; i < in->map_len; ++i) {
                const cyq_kv_t *kv = &in->u.map.entries[i];
                cyq_val_t *entry = cyq_val_map(ev->arena);
                if (entry == nullptr) return false;
                if (!cyq_map_set_owned(ev->arena, entry, "key", 3,
                                       cyq_val_str_owned(ev->arena, kv->key, kv->key_len)) ||
                    !cyq_map_set_owned(ev->arena, entry, "value", 5, kv->val) ||
                    !cyq_arr_push(ev->arena, arr, entry)) {
                    return false;
                }
            }
            return cyq_list_push(out, arr);
        }
        if (in != nullptr && in->type == CYQ_ARRAY) {
            for (size_t i = 0; i < in->u.arr.len; ++i) {
                cyq_val_t *entry = cyq_val_map(ev->arena);
                if (entry == nullptr) return false;
                if (!cyq_map_set(ev->arena, entry, "key", 3, cyq_val_int(ev->arena, (int64_t)i)) ||
                    !cyq_map_set(ev->arena, entry, "value", 5, in->u.arr.items[i]) ||
                    !cyq_arr_push(ev->arena, arr, entry)) {
                    return false;
                }
            }
            return cyq_list_push(out, arr);
        }
        cyq_err_set(ev->err, 0, 0, "query: to_entries requires object or array");
        return false;
    }
    if (eq_name(nm, nl, "from_entries") && na == 0) {
        if (in == nullptr || in->type != CYQ_ARRAY) {
            cyq_err_set(ev->err, 0, 0, "query: from_entries requires an array");
            return false;
        }
        cyq_val_t *map = cyq_val_map(ev->arena);
        if (map == nullptr) return false;
        for (size_t i = 0; i < in->u.arr.len; ++i) {
            cyq_val_t *item = in->u.arr.items[i];
            if (item == nullptr || item->type != CYQ_MAP) {
                cyq_err_set(ev->err, 0, 0, "query: from_entries elements must be objects");
                return false;
            }
            cyq_val_t *kv = cyq_map_get(item, "key", 3);
            if (kv == nullptr) kv = cyq_map_get(item, "Key", 3);
            if (kv == nullptr) kv = cyq_map_get(item, "name", 4);
            if (kv == nullptr) kv = cyq_map_get(item, "Name", 4);
            if (kv == nullptr || !is_str_like(kv)) {
                cyq_err_set(ev->err, 0, 0, "query: from_entries entry missing string key");
                return false;
            }
            cyq_val_t *vv = cyq_map_get(item, "value", 5);
            if (vv == nullptr) vv = cyq_map_get(item, "Value", 5);
            if (vv == nullptr) vv = cyq_val_null(ev->arena);
            if (!cyq_map_set(ev->arena, map, kv->u.s.ptr, kv->u.s.len, vv)) return false;
        }
        return cyq_list_push(out, map);
    }
    if (eq_name(nm, nl, "env") && na == 1) {
        cyq_val_t *arg = nullptr;
        bool is_empty = false;
        if (!eval_single_val(ev, e->u.call.args[0], in, &arg, &is_empty, depth + 1)) return false;
        if (is_empty || arg == nullptr || !is_str_like(arg)) {
            return cyq_list_push(out, cyq_val_null(ev->arena));
        }
        char env_stack[256];
        char *env_heap = nullptr;
        const char *env_name = env_stack;
        if (arg->u.s.len < sizeof(env_stack)) {
            if (arg->u.s.len > 0) memcpy(env_stack, arg->u.s.ptr, arg->u.s.len);
            env_stack[arg->u.s.len] = '\0';
        } else {
            env_heap = (char *)malloc(arg->u.s.len + 1);
            if (env_heap == nullptr) return false;
            memcpy(env_heap, arg->u.s.ptr, arg->u.s.len);
            env_heap[arg->u.s.len] = '\0';
            env_name = env_heap;
        }
        const char *val = getenv(env_name);
        free(env_heap);
        if (val == nullptr) {
            return cyq_list_push(out, cyq_val_null(ev->arena));
        }
        return cyq_list_push(out, cyq_val_str_cstr(ev->arena, val));
    }
    if (eq_name(nm, nl, "del") && na == 1) {
        cyq_val_t *cloned = cyq_val_clone(ev->arena, in);
        if (cloned == nullptr) return false;
        // Support comma-separated paths in del(.a, .b)
        const cyq_expr_t *stack[32];
        size_t sp = 0;
        stack[sp++] = e->u.call.args[0];
        while (sp > 0) {
            const cyq_expr_t *cur_ex = stack[--sp];
            if (cur_ex->kind == EX_COMMA) {
                if (sp + 2 > 32) {
                    cyq_err_set(ev->err, 0, 0, "query: too many paths in del(...)");
                    return false;
                }
                stack[sp++] = cur_ex->u.bin.rhs;
                stack[sp++] = cur_ex->u.bin.lhs;
                continue;
            }
            pstep_t steps[64];
            size_t nsteps = 0;
            if (!flatten_path_steps(cur_ex, steps, 64, &nsteps)) {
                cyq_err_set(ev->err, 0, 0, "query: invalid path expression in del(...)");
                return false;
            }
            bool deleted = false;
            if (!mutate_at_steps(ev, cloned, &cloned, steps, nsteps, 0, true, OP_SET, nullptr,
                                 &deleted, depth + 1)) {
                return false;
            }
            if (deleted) {
                cloned = cyq_val_null(ev->arena);
            }
        }
        return cyq_list_push(out, cloned);
    }
    if ((eq_name(nm, nl, "ascii_downcase") || eq_name(nm, nl, "ascii_upcase")) && na == 0) {
        bool down = eq_name(nm, nl, "ascii_downcase");
        if (!is_str_like(in)) {
            cyq_err_set(ev->err, 0, 0, "query: %s requires string", nm);
            return false;
        }
        char *buf = (char *)ag_arena_alloc_aligned(ev->arena, in->u.s.len + 1, 1);
        if (buf == nullptr) return false;
        for (size_t i = 0; i < in->u.s.len; ++i) {
            unsigned char c = (unsigned char)in->u.s.ptr[i];
            buf[i] = (char)(down ? tolower(c) : toupper(c));
        }
        buf[in->u.s.len] = '\0';
        return cyq_list_push(out, cyq_val_str_owned(ev->arena, buf, in->u.s.len));
    }

    cyq_err_set(ev->err, 0, 0, "query: unknown function '%.*s/%zu'", (int)nl, nm, na);
    return false;
}

static bool eval_expr(q_eval_t *ev, const cyq_expr_t *e, cyq_val_t *in, cyq_val_list_t *out,
                      int depth) {
    if (depth > CYQ_MAX_DEPTH) {
        cyq_err_set(ev->err, 0, 0, "query: maximum evaluation depth exceeded");
        return false;
    }

    switch (e->kind) {
    case EX_IDENT:
        return cyq_list_push(out, in != nullptr ? in : cyq_val_null(ev->arena));
    case EX_LITERAL:
        return cyq_list_push(out, e->u.lit);
    case EX_VAR: {
        cyq_val_t *v = lookup_var(ev->vars, ev->nvars, e->u.var.name, e->u.var.len);
        if (v == nullptr) {
            cyq_err_set(ev->err, 0, 0, "query: undefined variable '$%.*s'", (int)e->u.var.len,
                        e->u.var.name);
            return false;
        }
        return cyq_list_push(out, v);
    }
    case EX_OPTIONAL: {
        cyq_err_t saved_err = {};
        cyq_err_t *orig_err = ev->err;
        ev->err = &saved_err;
        cyq_val_list_t tmp;
        cyq_list_init(&tmp);
        bool ok = eval_expr(ev, e->u.un.arg, in, &tmp, depth + 1);
        ev->err = orig_err;
        if (ok) {
            for (size_t i = 0; i < tmp.len; ++i) {
                if (!cyq_list_push(out, tmp.items[i])) {
                    cyq_list_destroy(&tmp);
                    return false;
                }
            }
        }
        cyq_list_destroy(&tmp);
        return true;
    }
    case EX_FIELD: {
        cyq_val_list_t bases;
        cyq_list_init(&bases);
        bool ok = eval_expr(ev, e->u.field.base, in, &bases, depth + 1);
        for (size_t i = 0; ok && i < bases.len; ++i) {
            cyq_val_t *b = bases.items[i];
            if (b == nullptr || b->type == CYQ_NULL) {
                ok = cyq_list_push(out, cyq_val_null(ev->arena));
            } else if (b->type == CYQ_MAP) {
                cyq_val_t *v = cyq_map_get(b, e->u.field.name, e->u.field.len);
                ok = cyq_list_push(out, v != nullptr ? v : cyq_val_null(ev->arena));
            } else if (e->optional) {
                // optional suppresses error and emits nothing
            } else {
                cyq_err_set(ev->err, 0, 0, "query: cannot index %s with string '%.*s'",
                            cyq_type_name(b->type), (int)e->u.field.len, e->u.field.name);
                ok = false;
            }
        }
        cyq_list_destroy(&bases);
        return ok;
    }
    case EX_INDEX: {
        cyq_val_list_t bases, idxs;
        cyq_list_init(&bases);
        cyq_list_init(&idxs);
        bool ok = eval_expr(ev, e->u.index.base, in, &bases, depth + 1) &&
                  eval_expr(ev, e->u.index.idx, in, &idxs, depth + 1);
        for (size_t i = 0; ok && i < bases.len; ++i) {
            cyq_val_t *b = bases.items[i];
            for (size_t j = 0; ok && j < idxs.len; ++j) {
                cyq_val_t *ix = idxs.items[j];
                if (b == nullptr || b->type == CYQ_NULL) {
                    ok = cyq_list_push(out, cyq_val_null(ev->arena));
                } else if (b->type == CYQ_ARRAY && ix->type == CYQ_INT) {
                    int64_t pos = ix->u.i;
                    if (pos < 0) pos += (int64_t)b->u.arr.len;
                    if (pos >= 0 && (size_t)pos < b->u.arr.len) {
                        ok = cyq_list_push(out, b->u.arr.items[(size_t)pos]);
                    } else {
                        ok = cyq_list_push(out, cyq_val_null(ev->arena));
                    }
                } else if (b->type == CYQ_MAP && is_str_like(ix)) {
                    cyq_val_t *v = cyq_map_get(b, ix->u.s.ptr, ix->u.s.len);
                    ok = cyq_list_push(out, v != nullptr ? v : cyq_val_null(ev->arena));
                } else if (e->optional) {
                    // suppress
                } else {
                    cyq_err_set(ev->err, 0, 0, "query: cannot index %s with %s",
                                cyq_type_name(b->type), cyq_type_name(ix->type));
                    ok = false;
                }
            }
        }
        cyq_list_destroy(&bases);
        cyq_list_destroy(&idxs);
        return ok;
    }
    case EX_SLICE: {
        cyq_val_list_t bases;
        cyq_list_init(&bases);
        bool ok = eval_expr(ev, e->u.slice.base, in, &bases, depth + 1);
        cyq_val_t *sv = nullptr, *evv = nullptr;
        bool se = false, ee = false;
        if (ok && e->u.slice.start != nullptr) {
            ok = eval_single_val(ev, e->u.slice.start, in, &sv, &se, depth + 1);
        }
        if (ok && e->u.slice.end != nullptr) {
            ok = eval_single_val(ev, e->u.slice.end, in, &evv, &ee, depth + 1);
        }
        for (size_t i = 0; ok && i < bases.len; ++i) {
            cyq_val_t *b = bases.items[i];
            if (b == nullptr || b->type == CYQ_NULL) {
                ok = cyq_list_push(out, cyq_val_null(ev->arena));
                continue;
            }
            int64_t len = 0;
            if (b->type == CYQ_ARRAY) len = (int64_t)b->u.arr.len;
            else if (is_str_like(b)) len = (int64_t)b->u.s.len;
            else if (e->optional) continue;
            else {
                cyq_err_set(ev->err, 0, 0, "query: cannot slice %s", cyq_type_name(b->type));
                ok = false;
                break;
            }
            int64_t s = 0, en = len;
            if (sv != nullptr && sv->type == CYQ_INT) s = sv->u.i;
            if (evv != nullptr && evv->type == CYQ_INT) en = evv->u.i;
            if (s < 0) s += len;
            if (en < 0) en += len;
            if (s < 0) s = 0;
            if (s > len) s = len;
            if (en < 0) en = 0;
            if (en > len) en = len;
            if (en < s) en = s;

            if (b->type == CYQ_ARRAY) {
                cyq_val_t *res = cyq_val_array(ev->arena);
                if (res == nullptr) { ok = false; break; }
                for (int64_t k = s; k < en; ++k) {
                    if (!cyq_arr_push(ev->arena, res, b->u.arr.items[(size_t)k])) {
                        ok = false;
                        break;
                    }
                }
                if (ok) ok = cyq_list_push(out, res);
            } else {
                cyq_val_t *res = cyq_val_str(ev->arena, b->u.s.ptr + s, (size_t)(en - s));
                ok = res != nullptr && cyq_list_push(out, res);
            }
        }
        cyq_list_destroy(&bases);
        return ok;
    }
    case EX_ITER: {
        cyq_val_list_t bases;
        cyq_list_init(&bases);
        bool ok = eval_expr(ev, e->u.iter.base, in, &bases, depth + 1);
        for (size_t i = 0; ok && i < bases.len; ++i) {
            cyq_val_t *b = bases.items[i];
            if (b != nullptr && b->type == CYQ_ARRAY) {
                for (size_t j = 0; ok && j < b->u.arr.len; ++j) {
                    ok = cyq_list_push(out, b->u.arr.items[j]);
                }
            } else if (b != nullptr && b->type == CYQ_MAP) {
                for (size_t j = 0; ok && j < b->map_len; ++j) {
                    ok = cyq_list_push(out, b->u.map.entries[j].val);
                }
            } else if (e->optional) {
                // suppress
            } else {
                cyq_err_set(ev->err, 0, 0, "query: cannot iterate over %s",
                            cyq_type_name(b != nullptr ? b->type : CYQ_NULL));
                ok = false;
            }
        }
        cyq_list_destroy(&bases);
        return ok;
    }
    case EX_PIPE: {
        cyq_val_list_t mid;
        cyq_list_init(&mid);
        bool ok = eval_expr(ev, e->u.bin.lhs, in, &mid, depth + 1);
        for (size_t i = 0; ok && i < mid.len; ++i) {
            ok = eval_expr(ev, e->u.bin.rhs, mid.items[i], out, depth + 1);
        }
        cyq_list_destroy(&mid);
        return ok;
    }
    case EX_COMMA:
        return eval_expr(ev, e->u.bin.lhs, in, out, depth + 1) &&
               eval_expr(ev, e->u.bin.rhs, in, out, depth + 1);
    case EX_UNARY: {
        cyq_val_list_t args;
        cyq_list_init(&args);
        bool ok = eval_expr(ev, e->u.un.arg, in, &args, depth + 1);
        for (size_t i = 0; ok && i < args.len; ++i) {
            cyq_val_t *v = args.items[i];
            if (e->op == OP_NOT) {
                ok = cyq_list_push(out, cyq_val_bool(ev->arena, !cyq_val_truthy(v)));
            } else if (e->op == OP_NEG) {
                if (v->type == CYQ_INT) {
                    if (v->u.i == INT64_MIN) {
                        ok = cyq_list_push(out, cyq_val_float(ev->arena, -(double)v->u.i));
                    } else {
                        ok = cyq_list_push(out, cyq_val_int(ev->arena, -v->u.i));
                    }
                } else if (v->type == CYQ_FLOAT) {
                    ok = cyq_list_push(out, cyq_val_float(ev->arena, -v->u.f));
                } else {
                    cyq_err_set(ev->err, 0, 0, "query: cannot negate %s", cyq_type_name(v->type));
                    ok = false;
                }
            }
        }
        cyq_list_destroy(&args);
        return ok;
    }
    case EX_BINOP: {
        if (e->op == OP_ALT) {
            cyq_val_list_t lhs;
            cyq_list_init(&lhs);
            bool ok = eval_expr(ev, e->u.bin.lhs, in, &lhs, depth + 1);
            if (!ok) {
                cyq_list_destroy(&lhs);
                return false;
            }
            bool any_truthy = false;
            for (size_t i = 0; ok && i < lhs.len; ++i) {
                if (cyq_val_truthy(lhs.items[i])) {
                    any_truthy = true;
                    ok = cyq_list_push(out, lhs.items[i]);
                }
            }
            cyq_list_destroy(&lhs);
            if (!ok) return false;
            if (!any_truthy) {
                return eval_expr(ev, e->u.bin.rhs, in, out, depth + 1);
            }
            return true;
        }
        if (e->op == OP_AND || e->op == OP_OR) {
            cyq_val_list_t lhs;
            cyq_list_init(&lhs);
            bool ok = eval_expr(ev, e->u.bin.lhs, in, &lhs, depth + 1);
            for (size_t i = 0; ok && i < lhs.len; ++i) {
                bool lt = cyq_val_truthy(lhs.items[i]);
                if (e->op == OP_AND && !lt) {
                    ok = cyq_list_push(out, cyq_val_bool(ev->arena, false));
                } else if (e->op == OP_OR && lt) {
                    ok = cyq_list_push(out, cyq_val_bool(ev->arena, true));
                } else {
                    cyq_val_list_t rhs;
                    cyq_list_init(&rhs);
                    ok = eval_expr(ev, e->u.bin.rhs, in, &rhs, depth + 1);
                    for (size_t j = 0; ok && j < rhs.len; ++j) {
                        ok = cyq_list_push(out, cyq_val_bool(ev->arena, cyq_val_truthy(rhs.items[j])));
                    }
                    cyq_list_destroy(&rhs);
                }
            }
            cyq_list_destroy(&lhs);
            return ok;
        }

        cyq_val_list_t lhs, rhs;
        cyq_list_init(&lhs);
        cyq_list_init(&rhs);
        bool ok = eval_expr(ev, e->u.bin.lhs, in, &lhs, depth + 1) &&
                  eval_expr(ev, e->u.bin.rhs, in, &rhs, depth + 1);
        for (size_t i = 0; ok && i < lhs.len; ++i) {
            for (size_t j = 0; ok && j < rhs.len; ++j) {
                const cyq_val_t *a = lhs.items[i];
                const cyq_val_t *b = rhs.items[j];
                cyq_val_t *res = nullptr;
                switch (e->op) {
                case OP_ADD: res = eval_add_vals(ev, a, b, false); break;
                case OP_SUB: res = eval_sub_vals(ev, a, b); break;
                case OP_MUL: res = eval_mul_vals(ev, a, b); break;
                case OP_DIV: res = eval_div_vals(ev, a, b); break;
                case OP_MOD:
                    if (a->type == CYQ_INT && b->type == CYQ_INT) {
                        if (b->u.i == 0) {
                            cyq_err_set(ev->err, 0, 0, "query: modulo by zero");
                        } else if (a->u.i == INT64_MIN && b->u.i == -1) {
                            res = cyq_val_int(ev->arena, 0);
                        } else {
                            res = cyq_val_int(ev->arena, a->u.i % b->u.i);
                        }
                    } else {
                        cyq_err_set(ev->err, 0, 0, "query: modulo requires integers");
                    }
                    break;
                case OP_EQ: res = cyq_val_bool(ev->arena, cyq_val_equal(a, b)); break;
                case OP_NE: res = cyq_val_bool(ev->arena, !cyq_val_equal(a, b)); break;
                case OP_LT: res = cyq_val_bool(ev->arena, cyq_val_compare(a, b) < 0); break;
                case OP_LE: res = cyq_val_bool(ev->arena, cyq_val_compare(a, b) <= 0); break;
                case OP_GT: res = cyq_val_bool(ev->arena, cyq_val_compare(a, b) > 0); break;
                case OP_GE: res = cyq_val_bool(ev->arena, cyq_val_compare(a, b) >= 0); break;
                default: break;
                }
                if (res == nullptr) {
                    ok = false;
                } else {
                    ok = cyq_list_push(out, res);
                }
            }
        }
        cyq_list_destroy(&lhs);
        cyq_list_destroy(&rhs);
        return ok;
    }
    case EX_ASSIGN: {
        pstep_t steps[64];
        size_t nsteps = 0;
        if (!flatten_path_steps(e->u.bin.lhs, steps, 64, &nsteps)) {
            cyq_err_set(ev->err, 0, 0, "query: invalid assignment target path");
            return false;
        }
        cyq_val_t *cloned = cyq_val_clone(ev->arena, in);
        if (cloned == nullptr) return false;
        bool deleted = false;
        if (!mutate_at_steps(ev, cloned, &cloned, steps, nsteps, 0, false, e->op, e->u.bin.rhs,
                             &deleted, depth + 1)) {
            return false;
        }
        return cyq_list_push(out, deleted ? cyq_val_null(ev->arena) : cloned);
    }
    case EX_ARRAY: {
        cyq_val_t *arr = cyq_val_array(ev->arena);
        if (arr == nullptr) return false;
        if (e->u.arr.inner != nullptr) {
            cyq_val_list_t items;
            cyq_list_init(&items);
            bool ok = eval_expr(ev, e->u.arr.inner, in, &items, depth + 1);
            for (size_t i = 0; ok && i < items.len; ++i) {
                ok = cyq_arr_push(ev->arena, arr, items.items[i]);
            }
            cyq_list_destroy(&items);
            if (!ok) return false;
        }
        return cyq_list_push(out, arr);
    }
    case EX_OBJECT: {
        cyq_val_t *map = cyq_val_map(ev->arena);
        if (map == nullptr) return false;
        for (size_t i = 0; i < e->u.obj.len; ++i) {
            const ex_obj_pair_t *pr = &e->u.obj.pairs[i];
            const char *kptr = pr->key;
            size_t klen = pr->key_len;
            if (pr->key_expr != nullptr) {
                cyq_val_t *kv = nullptr;
                bool ke = false;
                if (!eval_single_val(ev, pr->key_expr, in, &kv, &ke, depth + 1)) return false;
                if (ke || kv == nullptr || !is_str_like(kv)) {
                    cyq_err_set(ev->err, 0, 0, "query: object key expression must evaluate to string");
                    return false;
                }
                kptr = kv->u.s.ptr;
                klen = kv->u.s.len;
            }
            cyq_val_t *vv = nullptr;
            bool ve = false;
            if (!eval_single_val(ev, pr->val_expr, in, &vv, &ve, depth + 1)) return false;
            if (!ve) {
                if (!cyq_map_set(ev->arena, map, kptr, klen,
                                 vv != nullptr ? vv : cyq_val_null(ev->arena))) {
                    return false;
                }
            }
        }
        return cyq_list_push(out, map);
    }
    case EX_IF: {
        cyq_val_list_t conds;
        cyq_list_init(&conds);
        bool ok = eval_expr(ev, e->u.if_ex.cond, in, &conds, depth + 1);
        for (size_t i = 0; ok && i < conds.len; ++i) {
            const cyq_expr_t *br =
                cyq_val_truthy(conds.items[i]) ? e->u.if_ex.then_br : e->u.if_ex.else_br;
            ok = eval_expr(ev, br, in, out, depth + 1);
        }
        cyq_list_destroy(&conds);
        return ok;
    }
    case EX_CALL:
        return eval_builtin(ev, e, in, out, depth + 1);
    }
    return false;
}

bool cyq_query_eval_vars(ag_arena_t *a, const cyq_expr_t *expr, cyq_val_t *input,
                         const cyq_var_t *vars, size_t nvars, cyq_val_list_t *out, cyq_err_t *err) {
    q_eval_t ev = {
        .arena = a,
        .err = err,
        .vars = vars,
        .nvars = nvars,
    };
    return eval_expr(&ev, expr, input, out, 0);
}

bool cyq_query_eval(ag_arena_t *a, const cyq_expr_t *expr, cyq_val_t *input, cyq_val_list_t *out,
                    cyq_err_t *err) {
    return cyq_query_eval_vars(a, expr, input, nullptr, 0, out, err);
}

bool cyq_query_extract_dotted_path(const cyq_expr_t *expr, cyq_path_seg_t *segs, size_t max_segs,
                                   size_t *out_n) {
    if (expr == nullptr || segs == nullptr || max_segs == 0 || out_n == nullptr) {
        return false;
    }
    cyq_path_seg_t rev[32];
    size_t cap = max_segs < 32 ? max_segs : 32;
    size_t n = 0;
    const cyq_expr_t *cur = expr;
    while (cur != nullptr && cur->kind == EX_FIELD) {
        if (cur->optional || n >= cap) {
            return false;
        }
        rev[n].ptr = cur->u.field.name;
        rev[n].len = cur->u.field.len;
        n++;
        cur = cur->u.field.base;
    }
    if (cur == nullptr || cur->kind != EX_IDENT || n == 0) {
        return false;
    }
    for (size_t i = 0; i < n; ++i) {
        segs[i] = rev[n - 1 - i];
    }
    *out_n = n;
    return true;
}

static bool extract_edit_path(const cyq_expr_t *expr, const cyq_var_t *vars, size_t nvars,
                              cyq_path_seg_t *segs, size_t max_segs, size_t *out_n) {
    if (expr == nullptr || segs == nullptr || max_segs == 0 || out_n == nullptr) {
        return false;
    }
    cyq_path_seg_t rev[16];
    size_t cap = max_segs < 16 ? max_segs : 16;
    size_t n = 0;
    const cyq_expr_t *cur = expr;
    while (cur != nullptr) {
        if (cur->kind == EX_FIELD) {
            if (cur->optional || n >= cap) return false;
            rev[n].ptr = cur->u.field.name;
            rev[n].len = cur->u.field.len;
            n++;
            cur = cur->u.field.base;
        } else if (cur->kind == EX_INDEX) {
            if (cur->optional || n >= cap) return false;
            const cyq_expr_t *idx = cur->u.index.idx;
            if (idx == nullptr) return false;
            const cyq_val_t *kv = nullptr;
            if (idx->kind == EX_LITERAL) {
                kv = idx->u.lit;
            } else if (idx->kind == EX_VAR) {
                kv = lookup_var(vars, nvars, idx->u.var.name, idx->u.var.len);
            }
            if (kv == nullptr || (kv->type != CYQ_STR && kv->type != CYQ_DATETIME)) {
                return false;
            }
            rev[n].ptr = kv->u.s.ptr;
            rev[n].len = kv->u.s.len;
            n++;
            cur = cur->u.index.base;
        } else {
            break;
        }
    }
    if (cur == nullptr || cur->kind != EX_IDENT || n == 0) {
        return false;
    }
    for (size_t i = 0; i < n; ++i) {
        segs[i] = rev[n - 1 - i];
    }
    *out_n = n;
    return true;
}

bool cyq_query_extract_simple_edit(ag_arena_t *a, const cyq_expr_t *expr, const cyq_var_t *vars,
                                   size_t nvars, cyq_simple_edit_t *out) {
    if (expr == nullptr || out == nullptr) {
        return false;
    }
    memset(out, 0, sizeof(*out));

    if (expr->kind == EX_ASSIGN && expr->op == OP_SET) {
        if (!extract_edit_path(expr->u.bin.lhs, vars, nvars, out->segs, 16, &out->nsegs)) {
            return false;
        }
        const cyq_expr_t *rhs = expr->u.bin.rhs;
        if (rhs == nullptr) return false;
        cyq_val_t *val = nullptr;
        if (rhs->kind == EX_LITERAL) {
            val = rhs->u.lit;
        } else if (rhs->kind == EX_UNARY && rhs->op == OP_NEG && rhs->u.un.arg != nullptr &&
                   rhs->u.un.arg->kind == EX_LITERAL) {
            const cyq_val_t *lit = rhs->u.un.arg->u.lit;
            if (lit == nullptr) return false;
            if (lit->type == CYQ_INT) {
                if (lit->u.i == INT64_MIN) {
                    val = cyq_val_float(a, -(double)lit->u.i);
                } else {
                    val = cyq_val_int(a, -lit->u.i);
                }
            } else if (lit->type == CYQ_FLOAT) {
                val = cyq_val_float(a, -lit->u.f);
            } else {
                return false;
            }
        } else if (rhs->kind == EX_VAR) {
            val = lookup_var(vars, nvars, rhs->u.var.name, rhs->u.var.len);
        } else {
            return false;
        }
        if (val == nullptr || val->type == CYQ_ARRAY || val->type == CYQ_MAP) {
            return false;
        }
        if (val->type == CYQ_STR || val->type == CYQ_DATETIME) {
            // Multiline strings need block-scalar formatting -> fall back to full DOM emit
            if (memchr(val->u.s.ptr, '\n', val->u.s.len) != nullptr ||
                memchr(val->u.s.ptr, '\r', val->u.s.len) != nullptr) {
                return false;
            }
        }
        out->kind = CYQ_EDIT_SET_SCALAR;
        out->val = val;
        return true;
    }

    if (expr->kind == EX_CALL && expr->u.call.name_len == 3 &&
        memcmp(expr->u.call.name, "del", 3) == 0 && expr->u.call.nargs == 1) {
        if (!extract_edit_path(expr->u.call.args[0], vars, nvars, out->segs, 16, &out->nsegs)) {
            return false;
        }
        out->kind = CYQ_EDIT_DEL_KEY;
        out->val = nullptr;
        return true;
    }

    return false;
}
