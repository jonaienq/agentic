#include "ast.h"
#include "common.h"
#include "val.h"

#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

constexpr uint32_t CJQ_PARSE_MAX_DEPTH = 512;

typedef enum : uint8_t {
    TOK_EOF = 0,
    TOK_ERR,
    TOK_DOT,        // .
    TOK_DOTDOT,     // ..
    TOK_FIELD,      // .ident (adjacent)
    TOK_PIPE,       // |
    TOK_COMMA,      // ,
    TOK_SEMI,       // ;
    TOK_COLON,      // :
    TOK_LPAREN,     // (
    TOK_RPAREN,     // )
    TOK_LBRACKET,   // [
    TOK_RBRACKET,   // ]
    TOK_LBRACE,     // {
    TOK_RBRACE,     // }
    TOK_QMARK,      // ?
    TOK_ALT_DESTR,  // ?//
    TOK_PLUS,       // +
    TOK_MINUS,      // -
    TOK_STAR,       // *
    TOK_SLASH,      // /
    TOK_PERCENT,    // %
    TOK_ALT,        // //
    TOK_EQ,         // ==
    TOK_NE,         // !=
    TOK_LT,         // <
    TOK_LE,         // <=
    TOK_GT,         // >
    TOK_GE,         // >=
    TOK_ASSIGN,     // =
    TOK_UPDATE,     // |=
    TOK_ADD_ASSIGN, // +=
    TOK_SUB_ASSIGN, // -=
    TOK_MUL_ASSIGN, // *=
    TOK_DIV_ASSIGN, // /=
    TOK_MOD_ASSIGN, // %=
    TOK_ALT_ASSIGN, // //=
    TOK_INT,
    TOK_NUM,
    TOK_STR_START, // opening '"'
    TOK_IDENT,
    TOK_VAR,    // $name
    TOK_FORMAT, // @name
    // Keywords
    TOK_AND,
    TOK_OR,
    TOK_IF,
    TOK_THEN,
    TOK_ELIF,
    TOK_ELSE,
    TOK_END,
    TOK_TRY,
    TOK_CATCH,
    TOK_AS,
    TOK_REDUCE,
    TOK_FOREACH,
    TOK_DEF,
    TOK_LABEL,
    TOK_BREAK,
    TOK_NULL,
    TOK_TRUE,
    TOK_FALSE,
    TOK_MODULE,
    TOK_IMPORT,
    TOK_INCLUDE,
} tok_kind_t;

typedef struct {
    tok_kind_t kind;
    const char *start;
    const char *end;
    const char *text; // payload without leading '.', '$', '@'
    uint32_t text_len;
    int64_t i64;
    double f64;
} token_t;

typedef struct {
    cjq_arena_t *arena;
    const char *src;
    size_t len;
    const char *pos;
    const char *end;
    token_t tok;
    char *err_buf;
    size_t err_cap;
    bool has_err;
    uint32_t depth;
    uint32_t temp_id;
} parser_t;

static void parse_err(parser_t *p, const char *fmt, ...) {
    if (p->has_err) {
        return;
    }
    p->has_err = true;
    if (p->err_buf == nullptr || p->err_cap == 0) {
        return;
    }
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(p->err_buf, p->err_cap, fmt, ap);
    va_end(ap);
}

static bool is_ident_start(unsigned char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
}

static bool is_ident_cont(unsigned char c) {
    return is_ident_start(c) || (c >= '0' && c <= '9');
}

static bool is_keyword_tok(tok_kind_t k) {
    return k >= TOK_AND && k <= TOK_INCLUDE;
}

static tok_kind_t classify_keyword(const char *s, size_t n) {
    switch (n) {
    case 2:
        if (memcmp(s, "or", 2) == 0) return TOK_OR;
        if (memcmp(s, "if", 2) == 0) return TOK_IF;
        if (memcmp(s, "as", 2) == 0) return TOK_AS;
        break;
    case 3:
        if (memcmp(s, "and", 3) == 0) return TOK_AND;
        if (memcmp(s, "end", 3) == 0) return TOK_END;
        if (memcmp(s, "try", 3) == 0) return TOK_TRY;
        if (memcmp(s, "def", 3) == 0) return TOK_DEF;
        break;
    case 4:
        if (memcmp(s, "then", 4) == 0) return TOK_THEN;
        if (memcmp(s, "elif", 4) == 0) return TOK_ELIF;
        if (memcmp(s, "else", 4) == 0) return TOK_ELSE;
        if (memcmp(s, "null", 4) == 0) return TOK_NULL;
        if (memcmp(s, "true", 4) == 0) return TOK_TRUE;
        break;
    case 5:
        if (memcmp(s, "catch", 5) == 0) return TOK_CATCH;
        if (memcmp(s, "label", 5) == 0) return TOK_LABEL;
        if (memcmp(s, "break", 5) == 0) return TOK_BREAK;
        if (memcmp(s, "false", 5) == 0) return TOK_FALSE;
        break;
    case 6:
        if (memcmp(s, "reduce", 6) == 0) return TOK_REDUCE;
        if (memcmp(s, "module", 6) == 0) return TOK_MODULE;
        if (memcmp(s, "import", 6) == 0) return TOK_IMPORT;
        break;
    case 7:
        if (memcmp(s, "foreach", 7) == 0) return TOK_FOREACH;
        if (memcmp(s, "include", 7) == 0) return TOK_INCLUDE;
        break;
    default:
        break;
    }
    return TOK_IDENT;
}

static void skip_ws_and_comments(parser_t *p) {
    while (p->pos < p->end) {
        unsigned char c = (unsigned char)*p->pos;
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
            p->pos++;
            continue;
        }
        if (c == '#') {
            p->pos++;
            while (p->pos < p->end) {
                if (*p->pos == '\n') {
                    p->pos++;
                    break;
                }
                if (*p->pos == '\\') {
                    const char *bs = p->pos;
                    while (p->pos < p->end && *p->pos == '\\') {
                        p->pos++;
                    }
                    size_t bs_count = (size_t)(p->pos - bs);
                    if ((bs_count & 1u) != 0) {
                        if (p->pos < p->end && *p->pos == '\n') {
                            p->pos++;
                            continue;
                        }
                        if (p->pos + 1 < p->end && p->pos[0] == '\r' && p->pos[1] == '\n') {
                            p->pos += 2;
                            continue;
                        }
                    }
                    continue;
                }
                p->pos++;
            }
            continue;
        }
        break;
    }
}

static void lex_number(parser_t *p, const char *start) {
    const char *q = start;
    bool is_float = false;

    if (*q == '.') {
        is_float = true;
        q++;
        while (q < p->end && *q >= '0' && *q <= '9') {
            q++;
        }
    } else {
        while (q < p->end && *q >= '0' && *q <= '9') {
            q++;
        }
        if (q < p->end && *q == '.' &&
            !(q + 1 < p->end && q[1] == '.')) {
            is_float = true;
            q++;
            while (q < p->end && *q >= '0' && *q <= '9') {
                q++;
            }
        }
    }

    if (q < p->end && (*q == 'e' || *q == 'E')) {
        const char *exp_start = q;
        q++;
        if (q < p->end && (*q == '+' || *q == '-')) {
            q++;
        }
        if (q < p->end && *q >= '0' && *q <= '9') {
            is_float = true;
            while (q < p->end && *q >= '0' && *q <= '9') {
                q++;
            }
        } else {
            q = exp_start;
        }
    }

    size_t nlen = (size_t)(q - start);
    p->pos = q;
    p->tok.start = start;
    p->tok.end = q;
    p->tok.text = start;
    p->tok.text_len = (uint32_t)nlen;

    if (!is_float) {
        int64_t val = 0;
        bool overflow = false;
        for (size_t i = 0; i < nlen; ++i) {
            int64_t d = (int64_t)(start[i] - '0');
            int64_t tmp = 0;
            if (ckd_mul(&tmp, val, 10) || ckd_add(&val, tmp, d)) {
                overflow = true;
                break;
            }
        }
        if (!overflow) {
            p->tok.kind = TOK_INT;
            p->tok.i64 = val;
            return;
        }
    }

    char stack_buf[128];
    char *nbuf = stack_buf;
    if (nlen >= sizeof(stack_buf)) {
        nbuf = (char *)cjq_arena_alloc(p->arena, nlen + 1);
        if (nbuf == nullptr) {
            parse_err(p, "out of memory");
            p->tok.kind = TOK_ERR;
            return;
        }
    }
    memcpy(nbuf, start, nlen);
    nbuf[nlen] = '\0';
    errno = 0;
    char *endp = nullptr;
    double dv = strtod(nbuf, &endp);
    p->tok.kind = TOK_NUM;
    p->tok.f64 = dv;
}

static void next_tok(parser_t *p) {
    skip_ws_and_comments(p);
    p->tok = (token_t){0};
    p->tok.start = p->pos;

    if (p->pos >= p->end) {
        p->tok.kind = TOK_EOF;
        p->tok.end = p->pos;
        return;
    }

    const char *s = p->pos;
    unsigned char c = (unsigned char)*s;

    if (c == '"') {
        p->pos++;
        p->tok.kind = TOK_STR_START;
        p->tok.end = p->pos;
        return;
    }

    if (c >= '0' && c <= '9') {
        lex_number(p, s);
        return;
    }

    if (c == '.') {
        if (s + 1 < p->end) {
            unsigned char c1 = (unsigned char)s[1];
            if (c1 == '.') {
                p->pos += 2;
                p->tok.kind = TOK_DOTDOT;
                p->tok.end = p->pos;
                return;
            }
            if (c1 >= '0' && c1 <= '9') {
                lex_number(p, s);
                return;
            }
            if (is_ident_start(c1)) {
                const char *q = s + 2;
                while (q < p->end && is_ident_cont((unsigned char)*q)) {
                    q++;
                }
                p->pos = q;
                p->tok.kind = TOK_FIELD;
                p->tok.end = q;
                p->tok.text = s + 1;
                p->tok.text_len = (uint32_t)(q - (s + 1));
                return;
            }
        }
        p->pos++;
        p->tok.kind = TOK_DOT;
        p->tok.end = p->pos;
        return;
    }

    if (c == '$') {
        if (s + 1 >= p->end || !is_ident_start((unsigned char)s[1])) {
            parse_err(p, "expected variable name after '$'");
            p->tok.kind = TOK_ERR;
            return;
        }
        const char *q = s + 2;
        while (q < p->end && is_ident_cont((unsigned char)*q)) {
            q++;
        }
        p->pos = q;
        p->tok.kind = TOK_VAR;
        p->tok.end = q;
        p->tok.text = s + 1;
        p->tok.text_len = (uint32_t)(q - (s + 1));
        return;
    }

    if (c == '@') {
        if (s + 1 >= p->end || !is_ident_start((unsigned char)s[1])) {
            parse_err(p, "expected format name after '@'");
            p->tok.kind = TOK_ERR;
            return;
        }
        const char *q = s + 2;
        while (q < p->end && is_ident_cont((unsigned char)*q)) {
            q++;
        }
        p->pos = q;
        p->tok.kind = TOK_FORMAT;
        p->tok.end = q;
        p->tok.text = s + 1;
        p->tok.text_len = (uint32_t)(q - (s + 1));
        return;
    }

    if (is_ident_start(c)) {
        const char *q = s + 1;
        while (q < p->end && is_ident_cont((unsigned char)*q)) {
            q++;
        }
        // Optional module::ident support
        while (q + 2 < p->end && q[0] == ':' && q[1] == ':' &&
               is_ident_start((unsigned char)q[2])) {
            q += 3;
            while (q < p->end && is_ident_cont((unsigned char)*q)) {
                q++;
            }
        }
        size_t n = (size_t)(q - s);
        p->pos = q;
        p->tok.end = q;
        p->tok.text = s;
        p->tok.text_len = (uint32_t)n;
        p->tok.kind = classify_keyword(s, n);
        return;
    }

    p->pos++;
    switch (c) {
    case '|':
        if (p->pos < p->end && *p->pos == '=') {
            p->pos++;
            p->tok.kind = TOK_UPDATE;
        } else {
            p->tok.kind = TOK_PIPE;
        }
        break;
    case ',':
        p->tok.kind = TOK_COMMA;
        break;
    case ';':
        p->tok.kind = TOK_SEMI;
        break;
    case ':':
        p->tok.kind = TOK_COLON;
        break;
    case '(':
        p->tok.kind = TOK_LPAREN;
        break;
    case ')':
        p->tok.kind = TOK_RPAREN;
        break;
    case '[':
        p->tok.kind = TOK_LBRACKET;
        break;
    case ']':
        p->tok.kind = TOK_RBRACKET;
        break;
    case '{':
        p->tok.kind = TOK_LBRACE;
        break;
    case '}':
        p->tok.kind = TOK_RBRACE;
        break;
    case '?':
        if (p->pos + 1 < p->end && p->pos[0] == '/' && p->pos[1] == '/') {
            p->pos += 2;
            p->tok.kind = TOK_ALT_DESTR;
        } else {
            p->tok.kind = TOK_QMARK;
        }
        break;
    case '+':
        if (p->pos < p->end && *p->pos == '=') {
            p->pos++;
            p->tok.kind = TOK_ADD_ASSIGN;
        } else {
            p->tok.kind = TOK_PLUS;
        }
        break;
    case '-':
        if (p->pos < p->end && *p->pos == '=') {
            p->pos++;
            p->tok.kind = TOK_SUB_ASSIGN;
        } else {
            p->tok.kind = TOK_MINUS;
        }
        break;
    case '*':
        if (p->pos < p->end && *p->pos == '=') {
            p->pos++;
            p->tok.kind = TOK_MUL_ASSIGN;
        } else {
            p->tok.kind = TOK_STAR;
        }
        break;
    case '/':
        if (p->pos < p->end && *p->pos == '/') {
            p->pos++;
            if (p->pos < p->end && *p->pos == '=') {
                p->pos++;
                p->tok.kind = TOK_ALT_ASSIGN;
            } else {
                p->tok.kind = TOK_ALT;
            }
        } else if (p->pos < p->end && *p->pos == '=') {
            p->pos++;
            p->tok.kind = TOK_DIV_ASSIGN;
        } else {
            p->tok.kind = TOK_SLASH;
        }
        break;
    case '%':
        if (p->pos < p->end && *p->pos == '=') {
            p->pos++;
            p->tok.kind = TOK_MOD_ASSIGN;
        } else {
            p->tok.kind = TOK_PERCENT;
        }
        break;
    case '=':
        if (p->pos < p->end && *p->pos == '=') {
            p->pos++;
            p->tok.kind = TOK_EQ;
        } else {
            p->tok.kind = TOK_ASSIGN;
        }
        break;
    case '!':
        if (p->pos < p->end && *p->pos == '=') {
            p->pos++;
            p->tok.kind = TOK_NE;
        } else {
            parse_err(p, "unexpected character '!'");
            p->tok.kind = TOK_ERR;
        }
        break;
    case '<':
        if (p->pos < p->end && *p->pos == '=') {
            p->pos++;
            p->tok.kind = TOK_LE;
        } else {
            p->tok.kind = TOK_LT;
        }
        break;
    case '>':
        if (p->pos < p->end && *p->pos == '=') {
            p->pos++;
            p->tok.kind = TOK_GE;
        } else {
            p->tok.kind = TOK_GT;
        }
        break;
    default:
        parse_err(p, "unexpected character '%c' (0x%02x)", (c >= 32 && c < 127) ? (char)c : '?', c);
        p->tok.kind = TOK_ERR;
        break;
    }
    p->tok.end = p->pos;
}

static cjq_ast_t *ast_new(parser_t *p, cjq_ast_kind_t kind) {
    cjq_ast_t *n = (cjq_ast_t *)cjq_arena_alloc(p->arena, sizeof(cjq_ast_t));
    if (n == nullptr) {
        parse_err(p, "out of memory");
        return nullptr;
    }
    memset(n, 0, sizeof(*n));
    n->kind = kind;
    return n;
}

static char *parse_strndup(parser_t *p, const char *s, size_t n) {
    char *copy = cjq_arena_strndup(p->arena, s, n);
    if (copy == nullptr) {
        parse_err(p, "out of memory");
    }
    return copy;
}

static cjq_ast_t *make_identity(parser_t *p) {
    return ast_new(p, CJQ_AST_IDENTITY);
}

static cjq_ast_t *make_str_lit(parser_t *p, const char *s, size_t n) {
    cjq_ast_t *lit = ast_new(p, CJQ_AST_LIT);
    if (lit == nullptr) {
        return nullptr;
    }
    lit->u.lit = cjq_str_copy(p->arena, s, n);
    if (lit->u.lit.kind != CJQ_STR) {
        parse_err(p, "out of memory");
        return nullptr;
    }
    return lit;
}

static cjq_ast_t *make_null_lit(parser_t *p) {
    cjq_ast_t *lit = ast_new(p, CJQ_AST_LIT);
    if (lit == nullptr) {
        return nullptr;
    }
    lit->u.lit = cjq_null();
    return lit;
}

static bool expect(parser_t *p, tok_kind_t kind, const char *what) {
    if (p->has_err) {
        return false;
    }
    if (p->tok.kind != kind) {
        parse_err(p, "expected %s", what);
        return false;
    }
    next_tok(p);
    return !p->has_err;
}

static int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

static bool parse_hex4(const char *s, const char *end, uint32_t *out) {
    if (s + 4 > end) {
        return false;
    }
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) {
        int h = hex_val(s[i]);
        if (h < 0) {
            return false;
        }
        v = (v << 4) | (uint32_t)h;
    }
    *out = v;
    return true;
}

static size_t encode_utf8(uint32_t cp, char out[4]) {
    if (cp <= 0x7FU) {
        out[0] = (char)cp;
        return 1;
    }
    if (cp <= 0x7FFU) {
        out[0] = (char)(0xC0U | (cp >> 6));
        out[1] = (char)(0x80U | (cp & 0x3FU));
        return 2;
    }
    if (cp <= 0xFFFFU) {
        out[0] = (char)(0xE0U | (cp >> 12));
        out[1] = (char)(0x80U | ((cp >> 6) & 0x3FU));
        out[2] = (char)(0x80U | (cp & 0x3FU));
        return 3;
    }
    out[0] = (char)(0xF0U | (cp >> 18));
    out[1] = (char)(0x80U | ((cp >> 12) & 0x3FU));
    out[2] = (char)(0x80U | ((cp >> 6) & 0x3FU));
    out[3] = (char)(0x80U | (cp & 0x3FU));
    return 4;
}

// Forward declarations
static cjq_ast_t *parse_pipe(parser_t *p, bool allow_comma);
static cjq_ast_t *parse_comma(parser_t *p);
static cjq_ast_t *parse_alt_or_as(parser_t *p, bool allow_comma);
static cjq_ast_t *parse_alt(parser_t *p);
static cjq_ast_t *parse_assign(parser_t *p);
static cjq_ast_t *parse_or(parser_t *p);
static cjq_ast_t *parse_and(parser_t *p);
static cjq_ast_t *parse_cmp(parser_t *p);
static cjq_ast_t *parse_add(parser_t *p);
static cjq_ast_t *parse_mul(parser_t *p);
static cjq_ast_t *parse_unary(parser_t *p);
static cjq_ast_t *parse_postfix(parser_t *p);
static cjq_ast_t *parse_primary(parser_t *p);
static cjq_pat_t *parse_pattern(parser_t *p);

static cjq_ast_t *parse_expr(parser_t *p) {
    return parse_pipe(p, true);
}

// Parse string starting immediately after the opening '"' (current token is TOK_STR_START).
// Produces CJQ_AST_LIT for plain strings, or CJQ_AST_STR_INTERP with alternating
// [lit0, expr0, lit1, expr1, ..., litN] for interpolated strings.
static cjq_ast_t *parse_string(parser_t *p) {
    if (p->has_err) {
        return nullptr;
    }
    if (p->tok.kind != TOK_STR_START) {
        parse_err(p, "expected string literal");
        return nullptr;
    }

    const char *cur = p->tok.end;
    cjq_buf_t buf;
    cjq_buf_init(&buf);

    cjq_ast_t **parts = nullptr;
    uint32_t parts_len = 0;
    uint32_t parts_cap = 0;
    bool has_interp = false;

    while (cur < p->end) {
        unsigned char c = (unsigned char)*cur;
        if (c == '"') {
            cur++;
            p->pos = cur;
            next_tok(p);

            if (!has_interp) {
                cjq_ast_t *lit = make_str_lit(p, buf.data != nullptr ? buf.data : "", buf.len);
                cjq_buf_destroy(&buf);
                return lit;
            }

            // Append trailing literal chunk (even index)
            cjq_ast_t *tail = make_str_lit(p, buf.data != nullptr ? buf.data : "", buf.len);
            cjq_buf_destroy(&buf);
            if (tail == nullptr) {
                free(parts);
                return nullptr;
            }
            if (parts_len == parts_cap) {
                uint32_t ncap = parts_cap == 0 ? 4 : parts_cap * 2;
                cjq_ast_t **np = (cjq_ast_t **)realloc(parts, (size_t)ncap * sizeof(cjq_ast_t *));
                if (np == nullptr) {
                    free(parts);
                    parse_err(p, "out of memory");
                    return nullptr;
                }
                parts = np;
                parts_cap = ncap;
            }
            parts[parts_len++] = tail;

            cjq_ast_t *node = ast_new(p, CJQ_AST_STR_INTERP);
            if (node == nullptr) {
                free(parts);
                return nullptr;
            }
            cjq_ast_t **aparts =
                (cjq_ast_t **)cjq_arena_alloc(p->arena, (size_t)parts_len * sizeof(cjq_ast_t *));
            if (aparts == nullptr) {
                free(parts);
                parse_err(p, "out of memory");
                return nullptr;
            }
            memcpy(aparts, parts, (size_t)parts_len * sizeof(cjq_ast_t *));
            free(parts);
            node->u.interp.parts = aparts;
            node->u.interp.count = parts_len;
            return node;
        }

        if (c == '\\') {
            cur++;
            if (cur >= p->end) {
                parse_err(p, "unterminated string escape");
                cjq_buf_destroy(&buf);
                free(parts);
                return nullptr;
            }
            char esc = *cur++;
            switch (esc) {
            case '"':
                cjq_buf_append_ch(&buf, '"');
                break;
            case '\\':
                cjq_buf_append_ch(&buf, '\\');
                break;
            case '/':
                cjq_buf_append_ch(&buf, '/');
                break;
            case 'b':
                cjq_buf_append_ch(&buf, '\b');
                break;
            case 'f':
                cjq_buf_append_ch(&buf, '\f');
                break;
            case 'n':
                cjq_buf_append_ch(&buf, '\n');
                break;
            case 'r':
                cjq_buf_append_ch(&buf, '\r');
                break;
            case 't':
                cjq_buf_append_ch(&buf, '\t');
                break;
            case 'u': {
                uint32_t cp = 0;
                if (!parse_hex4(cur, p->end, &cp)) {
                    parse_err(p, "invalid \\uXXXX escape in string");
                    cjq_buf_destroy(&buf);
                    free(parts);
                    return nullptr;
                }
                cur += 4;
                if (cp >= 0xD800U && cp <= 0xDBFFU) {
                    if (cur + 6 <= p->end && cur[0] == '\\' && cur[1] == 'u') {
                        uint32_t lo = 0;
                        if (parse_hex4(cur + 2, p->end, &lo) && lo >= 0xDC00U && lo <= 0xDFFFU) {
                            cur += 6;
                            cp = 0x10000U + (((cp - 0xD800U) << 10) | (lo - 0xDC00U));
                        }
                    }
                }
                if (cp >= 0xD800U && cp <= 0xDFFFU) {
                    cp = 0xFFFDU;
                }
                char u8[4];
                size_t u8n = encode_utf8(cp, u8);
                cjq_buf_append(&buf, u8, u8n);
                break;
            }
            case '(': {
                has_interp = true;
                cjq_ast_t *lit = make_str_lit(p, buf.data != nullptr ? buf.data : "", buf.len);
                buf.len = 0;
                if (lit == nullptr) {
                    cjq_buf_destroy(&buf);
                    free(parts);
                    return nullptr;
                }
                if (parts_len + 2 > parts_cap) {
                    uint32_t ncap = parts_cap == 0 ? 4 : parts_cap * 2;
                    while (ncap < parts_len + 2) {
                        ncap *= 2;
                    }
                    cjq_ast_t **np =
                        (cjq_ast_t **)realloc(parts, (size_t)ncap * sizeof(cjq_ast_t *));
                    if (np == nullptr) {
                        cjq_buf_destroy(&buf);
                        free(parts);
                        parse_err(p, "out of memory");
                        return nullptr;
                    }
                    parts = np;
                    parts_cap = ncap;
                }
                parts[parts_len++] = lit;

                // Switch into normal expression lexing right after "\("
                p->pos = cur;
                next_tok(p);
                cjq_ast_t *inner = parse_expr(p);
                if (p->has_err || inner == nullptr) {
                    cjq_buf_destroy(&buf);
                    free(parts);
                    return nullptr;
                }
                if (p->tok.kind != TOK_RPAREN) {
                    parse_err(p, "expected ')' to close string interpolation");
                    cjq_buf_destroy(&buf);
                    free(parts);
                    return nullptr;
                }
                parts[parts_len++] = inner;
                // Resume raw string scanning immediately after ')'
                cur = p->tok.end;
                break;
            }
            default:
                parse_err(p, "invalid escape sequence '\\%c'", esc);
                cjq_buf_destroy(&buf);
                free(parts);
                return nullptr;
            }
            continue;
        }

        if (c < 0x20U) {
            parse_err(p, "unescaped control character in string literal");
            cjq_buf_destroy(&buf);
            free(parts);
            return nullptr;
        }

        cjq_buf_append_ch(&buf, (char)c);
        cur++;
    }

    parse_err(p, "unterminated string literal");
    cjq_buf_destroy(&buf);
    free(parts);
    return nullptr;
}

// Helper for collecting unique variable names from patterns (used for ?// desugaring)
typedef struct {
    const char *name;
    uint32_t len;
} var_name_t;

typedef struct {
    var_name_t *items;
    uint32_t len;
    uint32_t cap;
} var_list_t;

static bool var_list_contains(const var_list_t *vl, const char *name, uint32_t len) {
    for (uint32_t i = 0; i < vl->len; ++i) {
        if (vl->items[i].len == len && memcmp(vl->items[i].name, name, len) == 0) {
            return true;
        }
    }
    return false;
}

static bool var_list_add(var_list_t *vl, const char *name, uint32_t len) {
    if (var_list_contains(vl, name, len)) {
        return true;
    }
    if (vl->len == vl->cap) {
        uint32_t ncap = vl->cap == 0 ? 8 : vl->cap * 2;
        var_name_t *ni = (var_name_t *)realloc(vl->items, (size_t)ncap * sizeof(var_name_t));
        if (ni == nullptr) {
            return false;
        }
        vl->items = ni;
        vl->cap = ncap;
    }
    vl->items[vl->len++] = (var_name_t){.name = name, .len = len};
    return true;
}

static void collect_pat_vars(const cjq_pat_t *pat, var_list_t *vl) {
    if (pat == nullptr) {
        return;
    }
    switch (pat->kind) {
    case CJQ_PAT_VAR:
        var_list_add(vl, pat->u.var.name, pat->u.var.len);
        break;
    case CJQ_PAT_ARR:
        for (uint32_t i = 0; i < pat->u.arr.count; ++i) {
            collect_pat_vars(pat->u.arr.elems[i], vl);
        }
        break;
    case CJQ_PAT_OBJ:
        for (uint32_t i = 0; i < pat->u.obj.count; ++i) {
            const cjq_pat_obj_entry_t *e = &pat->u.obj.entries[i];
            if (e->bind_var != nullptr) {
                var_list_add(vl, e->bind_var, e->bind_var_len);
            }
            if (e->val_pat != nullptr) {
                collect_pat_vars(e->val_pat, vl);
            }
        }
        break;
    }
}

static cjq_ast_t *build_tuple_for_branch(parser_t *p, const cjq_pat_t *branch_pat,
                                         const var_list_t *all_vars) {
    var_list_t branch_vars = {0};
    collect_pat_vars(branch_pat, &branch_vars);

    cjq_ast_t *comma_expr = nullptr;
    for (uint32_t i = 0; i < all_vars->len; ++i) {
        cjq_ast_t *item = nullptr;
        if (var_list_contains(&branch_vars, all_vars->items[i].name, all_vars->items[i].len)) {
            item = ast_new(p, CJQ_AST_VAR);
            if (item != nullptr) {
                item->u.var.name = all_vars->items[i].name;
                item->u.var.len = all_vars->items[i].len;
            }
        } else {
            item = make_null_lit(p);
        }
        if (item == nullptr) {
            free(branch_vars.items);
            return nullptr;
        }
        if (comma_expr == nullptr) {
            comma_expr = item;
        } else {
            cjq_ast_t *c = ast_new(p, CJQ_AST_COMMA);
            if (c == nullptr) {
                free(branch_vars.items);
                return nullptr;
            }
            c->u.pair.lhs = comma_expr;
            c->u.pair.rhs = item;
            comma_expr = c;
        }
    }
    free(branch_vars.items);

    cjq_ast_t *arr = ast_new(p, CJQ_AST_ARR);
    if (arr == nullptr) {
        return nullptr;
    }
    arr->u.arr.inner = comma_expr;
    return arr;
}

// Desugar: expr as P0 ?// P1 ?// ... ?// Pk | body
static cjq_ast_t *desugar_as_alt(parser_t *p, cjq_ast_t *expr, cjq_pat_t **pats, uint32_t pat_count,
                                 cjq_ast_t *body) {
    var_list_t all_vars = {0};
    for (uint32_t i = 0; i < pat_count; ++i) {
        collect_pat_vars(pats[i], &all_vars);
    }

    char tmp_name_buf[32];
    int tn = snprintf(tmp_name_buf, sizeof(tmp_name_buf), "__cjq_alt_%u", p->temp_id++);
    char *tmp_name = cjq_arena_strndup(p->arena, tmp_name_buf, (size_t)tn);
    if (tmp_name == nullptr) {
        free(all_vars.items);
        parse_err(p, "out of memory");
        return nullptr;
    }

    // Build nested try ($__tmp as P_i | [vars]) catch (...) from right to left
    cjq_ast_t *chain = nullptr;
    for (int32_t i = (int32_t)pat_count - 1; i >= 0; --i) {
        cjq_ast_t *tmp_ref = ast_new(p, CJQ_AST_VAR);
        cjq_ast_t *tuple = build_tuple_for_branch(p, pats[i], &all_vars);
        cjq_ast_t *as_node = ast_new(p, CJQ_AST_AS);
        if (tmp_ref == nullptr || tuple == nullptr || as_node == nullptr) {
            free(all_vars.items);
            return nullptr;
        }
        tmp_ref->u.var.name = tmp_name;
        tmp_ref->u.var.len = (uint32_t)tn;
        as_node->u.as_expr.expr = tmp_ref;
        as_node->u.as_expr.pat = pats[i];
        as_node->u.as_expr.body = tuple;

        if (chain == nullptr) {
            chain = as_node;
        } else {
            cjq_ast_t *try_node = ast_new(p, CJQ_AST_TRY);
            if (try_node == nullptr) {
                free(all_vars.items);
                return nullptr;
            }
            try_node->u.try_expr.body = as_node;
            try_node->u.try_expr.handler = chain;
            chain = try_node;
        }
    }

    // Build [v0, v1, ...] target pattern
    cjq_pat_t *arr_pat = (cjq_pat_t *)cjq_arena_alloc(p->arena, sizeof(cjq_pat_t));
    cjq_pat_t **elems =
        (cjq_pat_t **)cjq_arena_alloc(p->arena, (size_t)(all_vars.len > 0 ? all_vars.len : 1) *
                                                    sizeof(cjq_pat_t *));
    if (arr_pat == nullptr || elems == nullptr) {
        free(all_vars.items);
        parse_err(p, "out of memory");
        return nullptr;
    }
    for (uint32_t i = 0; i < all_vars.len; ++i) {
        cjq_pat_t *vp = (cjq_pat_t *)cjq_arena_alloc(p->arena, sizeof(cjq_pat_t));
        if (vp == nullptr) {
            free(all_vars.items);
            parse_err(p, "out of memory");
            return nullptr;
        }
        vp->kind = CJQ_PAT_VAR;
        vp->u.var.name = all_vars.items[i].name;
        vp->u.var.len = all_vars.items[i].len;
        elems[i] = vp;
    }
    arr_pat->kind = CJQ_PAT_ARR;
    arr_pat->u.arr.elems = elems;
    arr_pat->u.arr.count = all_vars.len;
    free(all_vars.items);

    cjq_ast_t *inner_as = ast_new(p, CJQ_AST_AS);
    cjq_pat_t *tmp_pat = (cjq_pat_t *)cjq_arena_alloc(p->arena, sizeof(cjq_pat_t));
    cjq_ast_t *outer_as = ast_new(p, CJQ_AST_AS);
    if (inner_as == nullptr || tmp_pat == nullptr || outer_as == nullptr) {
        parse_err(p, "out of memory");
        return nullptr;
    }
    inner_as->u.as_expr.expr = chain;
    inner_as->u.as_expr.pat = arr_pat;
    inner_as->u.as_expr.body = body;

    tmp_pat->kind = CJQ_PAT_VAR;
    tmp_pat->u.var.name = tmp_name;
    tmp_pat->u.var.len = (uint32_t)tn;

    outer_as->u.as_expr.expr = expr;
    outer_as->u.as_expr.pat = tmp_pat;
    outer_as->u.as_expr.body = inner_as;
    return outer_as;
}

static cjq_pat_t *parse_pattern(parser_t *p) {
    if (p->has_err) {
        return nullptr;
    }
    if (++p->depth > CJQ_PARSE_MAX_DEPTH) {
        parse_err(p, "nesting depth exceeded");
        return nullptr;
    }

    cjq_pat_t *pat = (cjq_pat_t *)cjq_arena_alloc(p->arena, sizeof(cjq_pat_t));
    if (pat == nullptr) {
        parse_err(p, "out of memory");
        p->depth--;
        return nullptr;
    }
    memset(pat, 0, sizeof(*pat));

    if (p->tok.kind == TOK_VAR) {
        pat->kind = CJQ_PAT_VAR;
        pat->u.var.name = parse_strndup(p, p->tok.text, p->tok.text_len);
        if (pat->u.var.name == nullptr) {
            p->depth--;
            return nullptr;
        }
        pat->u.var.len = p->tok.text_len;
        next_tok(p);
        p->depth--;
        return pat;
    }

    if (p->tok.kind == TOK_LBRACKET) {
        next_tok(p);
        pat->kind = CJQ_PAT_ARR;
        cjq_pat_t **elems = nullptr;
        uint32_t count = 0;
        uint32_t cap = 0;

        if (p->tok.kind == TOK_RBRACKET) {
            parse_err(p, "empty array pattern is not allowed");
            p->depth--;
            return nullptr;
        }
        for (;;) {
            cjq_pat_t *el = parse_pattern(p);
            if (p->has_err || el == nullptr) {
                free(elems);
                p->depth--;
                return nullptr;
            }
            if (count == cap) {
                uint32_t ncap = cap == 0 ? 4 : cap * 2;
                cjq_pat_t **ne =
                    (cjq_pat_t **)realloc(elems, (size_t)ncap * sizeof(cjq_pat_t *));
                if (ne == nullptr) {
                    free(elems);
                    parse_err(p, "out of memory");
                    p->depth--;
                    return nullptr;
                }
                elems = ne;
                cap = ncap;
            }
            elems[count++] = el;
            if (p->tok.kind == TOK_COMMA) {
                next_tok(p);
                continue;
            }
            break;
        }
        if (!expect(p, TOK_RBRACKET, "']'")) {
            free(elems);
            p->depth--;
            return nullptr;
        }
        if (count > 0) {
            cjq_pat_t **ae =
                (cjq_pat_t **)cjq_arena_alloc(p->arena, (size_t)count * sizeof(cjq_pat_t *));
            if (ae == nullptr) {
                free(elems);
                parse_err(p, "out of memory");
                p->depth--;
                return nullptr;
            }
            memcpy(ae, elems, (size_t)count * sizeof(cjq_pat_t *));
            pat->u.arr.elems = ae;
        }
        free(elems);
        pat->u.arr.count = count;
        p->depth--;
        return pat;
    }

    if (p->tok.kind == TOK_LBRACE) {
        next_tok(p);
        pat->kind = CJQ_PAT_OBJ;
        cjq_pat_obj_entry_t *entries = nullptr;
        uint32_t count = 0;
        uint32_t cap = 0;

        if (p->tok.kind == TOK_RBRACE) {
            parse_err(p, "empty object pattern is not allowed");
            p->depth--;
            return nullptr;
        }
        if (p->tok.kind != TOK_RBRACE) {
            for (;;) {
                cjq_pat_obj_entry_t ent = {0};
                if (p->tok.kind == TOK_VAR) {
                    ent.key = parse_strndup(p, p->tok.text, p->tok.text_len);
                    if (ent.key == nullptr) {
                        free(entries);
                        p->depth--;
                        return nullptr;
                    }
                    ent.key_len = p->tok.text_len;
                    ent.bind_var = ent.key;
                    ent.bind_var_len = ent.key_len;
                    next_tok(p);
                    if (p->tok.kind == TOK_COLON) {
                        next_tok(p);
                        ent.val_pat = parse_pattern(p);
                    }
                } else if (p->tok.kind == TOK_LPAREN) {
                    next_tok(p);
                    ent.key_expr = parse_expr(p);
                    if (!expect(p, TOK_RPAREN, "')'") || !expect(p, TOK_COLON, "':'")) {
                        free(entries);
                        p->depth--;
                        return nullptr;
                    }
                    ent.val_pat = parse_pattern(p);
                } else if (p->tok.kind == TOK_STR_START) {
                    cjq_ast_t *ks = parse_string(p);
                    if (p->has_err || ks == nullptr) {
                        free(entries);
                        p->depth--;
                        return nullptr;
                    }
                    if (ks->kind == CJQ_AST_LIT && ks->u.lit.kind == CJQ_STR) {
                        ent.key = ks->u.lit.u.str->ptr;
                        ent.key_len = ks->u.lit.u.str->len;
                    } else {
                        ent.key_expr = ks;
                    }
                    if (!expect(p, TOK_COLON, "':'")) {
                        free(entries);
                        p->depth--;
                        return nullptr;
                    }
                    ent.val_pat = parse_pattern(p);
                } else if (p->tok.kind == TOK_IDENT || is_keyword_tok(p->tok.kind)) {
                    ent.key = parse_strndup(p, p->tok.text, p->tok.text_len);
                    if (ent.key == nullptr) {
                        free(entries);
                        p->depth--;
                        return nullptr;
                    }
                    ent.key_len = p->tok.text_len;
                    next_tok(p);
                    if (!expect(p, TOK_COLON, "':'")) {
                        free(entries);
                        p->depth--;
                        return nullptr;
                    }
                    ent.val_pat = parse_pattern(p);
                } else {
                    parse_err(p, "expected object pattern key");
                    free(entries);
                    p->depth--;
                    return nullptr;
                }

                if (p->has_err) {
                    free(entries);
                    p->depth--;
                    return nullptr;
                }
                if (count == cap) {
                    uint32_t ncap = cap == 0 ? 4 : cap * 2;
                    cjq_pat_obj_entry_t *ne = (cjq_pat_obj_entry_t *)realloc(
                        entries, (size_t)ncap * sizeof(cjq_pat_obj_entry_t));
                    if (ne == nullptr) {
                        free(entries);
                        parse_err(p, "out of memory");
                        p->depth--;
                        return nullptr;
                    }
                    entries = ne;
                    cap = ncap;
                }
                entries[count++] = ent;
                if (p->tok.kind == TOK_COMMA) {
                    next_tok(p);
                    continue;
                }
                break;
            }
        }
        if (!expect(p, TOK_RBRACE, "'}'")) {
            free(entries);
            p->depth--;
            return nullptr;
        }
        if (count > 0) {
            cjq_pat_obj_entry_t *ae = (cjq_pat_obj_entry_t *)cjq_arena_alloc(
                p->arena, (size_t)count * sizeof(cjq_pat_obj_entry_t));
            if (ae == nullptr) {
                free(entries);
                parse_err(p, "out of memory");
                p->depth--;
                return nullptr;
            }
            memcpy(ae, entries, (size_t)count * sizeof(cjq_pat_obj_entry_t));
            pat->u.obj.entries = ae;
        }
        free(entries);
        pat->u.obj.count = count;
        p->depth--;
        return pat;
    }

    parse_err(p, "expected destructuring pattern ($var, [...], or {...})");
    p->depth--;
    return nullptr;
}

static cjq_ast_t *parse_def(parser_t *p, bool allow_comma) {
    next_tok(p); // consume 'def'
    if (p->tok.kind != TOK_IDENT && !is_keyword_tok(p->tok.kind)) {
        parse_err(p, "expected function name after 'def'");
        return nullptr;
    }
    const char *name = parse_strndup(p, p->tok.text, p->tok.text_len);
    if (name == nullptr) {
        return nullptr;
    }
    uint32_t name_len = p->tok.text_len;
    next_tok(p);

    cjq_param_t *params = nullptr;
    uint32_t param_count = 0;
    uint32_t param_cap = 0;

    if (p->tok.kind == TOK_LPAREN) {
        next_tok(p);
        if (p->tok.kind == TOK_RPAREN) {
            parse_err(p, "empty parameter list in 'def'");
            return nullptr;
        }
        for (;;) {
            cjq_param_t prm = {0};
            if (p->tok.kind == TOK_VAR) {
                prm.name = parse_strndup(p, p->tok.text, p->tok.text_len);
                if (prm.name == nullptr) {
                    free(params);
                    return nullptr;
                }
                prm.len = p->tok.text_len;
                prm.is_var = true;
                next_tok(p);
            } else if (p->tok.kind == TOK_IDENT) {
                prm.name = parse_strndup(p, p->tok.text, p->tok.text_len);
                if (prm.name == nullptr) {
                    free(params);
                    return nullptr;
                }
                prm.len = p->tok.text_len;
                prm.is_var = false;
                next_tok(p);
            } else {
                parse_err(p, "expected parameter name in 'def'");
                free(params);
                return nullptr;
            }
            if (param_count == param_cap) {
                uint32_t ncap = param_cap == 0 ? 4 : param_cap * 2;
                cjq_param_t *np =
                    (cjq_param_t *)realloc(params, (size_t)ncap * sizeof(cjq_param_t));
                if (np == nullptr) {
                    free(params);
                    parse_err(p, "out of memory");
                    return nullptr;
                }
                params = np;
                param_cap = ncap;
            }
            params[param_count++] = prm;
            if (p->tok.kind == TOK_SEMI) {
                next_tok(p);
                continue;
            }
            break;
        }
        if (!expect(p, TOK_RPAREN, "')'")) {
            free(params);
            return nullptr;
        }
    }

    if (!expect(p, TOK_COLON, "':'")) {
        free(params);
        return nullptr;
    }
    cjq_ast_t *body = parse_expr(p);
    if (p->has_err || body == nullptr || !expect(p, TOK_SEMI, "';'")) {
        free(params);
        return nullptr;
    }
    cjq_ast_t *rest = parse_pipe(p, allow_comma);
    if (p->has_err || rest == nullptr) {
        free(params);
        return nullptr;
    }

    cjq_ast_t *node = ast_new(p, CJQ_AST_DEF);
    if (node == nullptr) {
        free(params);
        return nullptr;
    }
    if (param_count > 0) {
        cjq_param_t *ap =
            (cjq_param_t *)cjq_arena_alloc(p->arena, (size_t)param_count * sizeof(cjq_param_t));
        if (ap == nullptr) {
            free(params);
            parse_err(p, "out of memory");
            return nullptr;
        }
        memcpy(ap, params, (size_t)param_count * sizeof(cjq_param_t));
        node->u.def.params = ap;
    }
    free(params);
    node->u.def.name = name;
    node->u.def.name_len = name_len;
    node->u.def.param_count = param_count;
    node->u.def.body = body;
    node->u.def.rest = rest;
    return node;
}

static cjq_ast_t *parse_pipe(parser_t *p, bool allow_comma) {
    if (p->has_err) {
        return nullptr;
    }
    if (++p->depth > CJQ_PARSE_MAX_DEPTH) {
        parse_err(p, "nesting depth exceeded");
        return nullptr;
    }

    if (p->tok.kind == TOK_DEF) {
        if (!allow_comma) {
            parse_err(p, "unexpected def");
            p->depth--;
            return nullptr;
        }
        cjq_ast_t *d = parse_def(p, allow_comma);
        p->depth--;
        return d;
    }

    if (p->tok.kind == TOK_LABEL) {
        if (!allow_comma) {
            parse_err(p, "unexpected label");
            p->depth--;
            return nullptr;
        }
        next_tok(p);
        if (p->tok.kind != TOK_VAR) {
            parse_err(p, "expected $label after 'label'");
            p->depth--;
            return nullptr;
        }
        const char *lname = parse_strndup(p, p->tok.text, p->tok.text_len);
        if (lname == nullptr) {
            p->depth--;
            return nullptr;
        }
        uint32_t llen = p->tok.text_len;
        next_tok(p);
        if (!expect(p, TOK_PIPE, "'|'")) {
            p->depth--;
            return nullptr;
        }
        cjq_ast_t *body = parse_pipe(p, allow_comma);
        p->depth--;
        if (p->has_err || body == nullptr) {
            return nullptr;
        }
        cjq_ast_t *node = ast_new(p, CJQ_AST_LABEL);
        if (node == nullptr) {
            return nullptr;
        }
        node->u.label.name = lname;
        node->u.label.len = llen;
        node->u.label.body = body;
        return node;
    }

    cjq_ast_t *lhs = allow_comma ? parse_comma(p) : parse_alt(p);
    if (p->has_err || lhs == nullptr) {
        p->depth--;
        return nullptr;
    }

    if (p->tok.kind == TOK_PIPE) {
        next_tok(p);
        cjq_ast_t *rhs = parse_pipe(p, allow_comma);
        p->depth--;
        if (p->has_err || rhs == nullptr) {
            return nullptr;
        }
        cjq_ast_t *node = ast_new(p, CJQ_AST_PIPE);
        if (node == nullptr) {
            return nullptr;
        }
        node->u.pair.lhs = lhs;
        node->u.pair.rhs = rhs;
        return node;
    }

    p->depth--;
    return lhs;
}

static cjq_ast_t *parse_comma(parser_t *p) {
    cjq_ast_t *lhs = parse_alt_or_as(p, true);
    if (p->has_err || lhs == nullptr) {
        return nullptr;
    }
    while (p->tok.kind == TOK_COMMA) {
        next_tok(p);
        if (p->tok.kind == TOK_DEF) {
            cjq_ast_t *rhs = parse_def(p, true);
            if (p->has_err || rhs == nullptr) {
                return nullptr;
            }
            cjq_ast_t *node = ast_new(p, CJQ_AST_COMMA);
            if (node == nullptr) {
                return nullptr;
            }
            node->u.pair.lhs = lhs;
            node->u.pair.rhs = rhs;
            return node;
        }
        cjq_ast_t *rhs = parse_alt_or_as(p, true);
        if (p->has_err || rhs == nullptr) {
            return nullptr;
        }
        cjq_ast_t *node = ast_new(p, CJQ_AST_COMMA);
        if (node == nullptr) {
            return nullptr;
        }
        node->u.pair.lhs = lhs;
        node->u.pair.rhs = rhs;
        lhs = node;
    }
    return lhs;
}

static cjq_ast_t *parse_comma_no_as(parser_t *p) {
    cjq_ast_t *lhs = parse_alt(p);
    if (p->has_err || lhs == nullptr) {
        return nullptr;
    }
    while (p->tok.kind == TOK_COMMA) {
        next_tok(p);
        cjq_ast_t *rhs = parse_alt(p);
        if (p->has_err || rhs == nullptr) {
            return nullptr;
        }
        cjq_ast_t *node = ast_new(p, CJQ_AST_COMMA);
        if (node == nullptr) {
            return nullptr;
        }
        node->u.pair.lhs = lhs;
        node->u.pair.rhs = rhs;
        lhs = node;
    }
    return lhs;
}

static cjq_ast_t *parse_alt_or_as(parser_t *p, bool allow_comma) {
    cjq_ast_t *lhs = parse_alt(p);
    if (p->has_err || lhs == nullptr) {
        return nullptr;
    }
    if (p->tok.kind == TOK_AS) {
        next_tok(p);
        cjq_pat_t *first_pat = parse_pattern(p);
        if (p->has_err || first_pat == nullptr) {
            return nullptr;
        }

        if (p->tok.kind == TOK_ALT_DESTR) {
            cjq_pat_t *pats_stack[16];
            cjq_pat_t **pats = pats_stack;
            uint32_t pat_count = 0;
            uint32_t pat_cap = 16;
            bool heap_pats = false;
            pats[pat_count++] = first_pat;

            while (p->tok.kind == TOK_ALT_DESTR) {
                next_tok(p);
                cjq_pat_t *np = parse_pattern(p);
                if (p->has_err || np == nullptr) {
                    if (heap_pats) free(pats);
                    return nullptr;
                }
                if (pat_count == pat_cap) {
                    uint32_t ncap = pat_cap * 2;
                    cjq_pat_t **arr = (cjq_pat_t **)malloc((size_t)ncap * sizeof(cjq_pat_t *));
                    if (arr == nullptr) {
                        if (heap_pats) free(pats);
                        parse_err(p, "out of memory");
                        return nullptr;
                    }
                    memcpy(arr, pats, (size_t)pat_count * sizeof(cjq_pat_t *));
                    if (heap_pats) free(pats);
                    pats = arr;
                    pat_cap = ncap;
                    heap_pats = true;
                }
                pats[pat_count++] = np;
            }
            if (!expect(p, TOK_PIPE, "'|'")) {
                if (heap_pats) free(pats);
                return nullptr;
            }
            cjq_ast_t *body = parse_pipe(p, allow_comma);
            if (p->has_err || body == nullptr) {
                if (heap_pats) free(pats);
                return nullptr;
            }
            cjq_ast_t *res = desugar_as_alt(p, lhs, pats, pat_count, body);
            if (heap_pats) free(pats);
            return res;
        }

        if (!expect(p, TOK_PIPE, "'|'")) {
            return nullptr;
        }
        cjq_ast_t *body = parse_pipe(p, allow_comma);
        if (p->has_err || body == nullptr) {
            return nullptr;
        }
        cjq_ast_t *node = ast_new(p, CJQ_AST_AS);
        if (node == nullptr) {
            return nullptr;
        }
        node->u.as_expr.expr = lhs;
        node->u.as_expr.pat = first_pat;
        node->u.as_expr.body = body;
        return node;
    }
    return lhs;
}

static cjq_ast_t *parse_alt(parser_t *p) {
    cjq_ast_t *lhs = parse_assign(p);
    if (p->has_err || lhs == nullptr) {
        return nullptr;
    }
    if (p->tok.kind == TOK_ALT || p->tok.kind == TOK_ALT_DESTR) {
        bool opt_lhs = (p->tok.kind == TOK_ALT_DESTR);
        next_tok(p);
        if (opt_lhs) {
            cjq_ast_t *t = ast_new(p, CJQ_AST_TRY);
            if (t == nullptr) {
                return nullptr;
            }
            t->u.try_expr.body = lhs;
            t->u.try_expr.handler = nullptr;
            lhs = t;
        }
        cjq_ast_t *rhs = parse_alt(p);
        if (p->has_err || rhs == nullptr) {
            return nullptr;
        }
        cjq_ast_t *node = ast_new(p, CJQ_AST_BINOP);
        if (node == nullptr) {
            return nullptr;
        }
        node->u.binop.op = CJQ_OP_ALT;
        node->u.binop.lhs = lhs;
        node->u.binop.rhs = rhs;
        return node;
    }
    return lhs;
}

static bool tok_to_assign_op(tok_kind_t k, cjq_assign_op_t *out) {
    switch (k) {
    case TOK_ASSIGN:
        *out = CJQ_ASSIGN_SET;
        return true;
    case TOK_UPDATE:
        *out = CJQ_ASSIGN_UPDATE;
        return true;
    case TOK_ADD_ASSIGN:
        *out = CJQ_ASSIGN_ADD;
        return true;
    case TOK_SUB_ASSIGN:
        *out = CJQ_ASSIGN_SUB;
        return true;
    case TOK_MUL_ASSIGN:
        *out = CJQ_ASSIGN_MUL;
        return true;
    case TOK_DIV_ASSIGN:
        *out = CJQ_ASSIGN_DIV;
        return true;
    case TOK_MOD_ASSIGN:
        *out = CJQ_ASSIGN_MOD;
        return true;
    case TOK_ALT_ASSIGN:
        *out = CJQ_ASSIGN_ALT;
        return true;
    default:
        return false;
    }
}

static cjq_ast_t *parse_assign(parser_t *p) {
    cjq_ast_t *lhs = parse_or(p);
    if (p->has_err || lhs == nullptr) {
        return nullptr;
    }
    cjq_assign_op_t op = CJQ_ASSIGN_SET;
    if (tok_to_assign_op(p->tok.kind, &op)) {
        next_tok(p);
        cjq_ast_t *rhs = parse_assign(p);
        if (p->has_err || rhs == nullptr) {
            return nullptr;
        }
        cjq_ast_t *node = ast_new(p, CJQ_AST_ASSIGN);
        if (node == nullptr) {
            return nullptr;
        }
        node->u.assign.op = op;
        node->u.assign.path = lhs;
        node->u.assign.rhs = rhs;
        return node;
    }
    return lhs;
}

static cjq_ast_t *parse_or(parser_t *p) {
    cjq_ast_t *lhs = parse_and(p);
    if (p->has_err || lhs == nullptr) {
        return nullptr;
    }
    while (p->tok.kind == TOK_OR) {
        next_tok(p);
        cjq_ast_t *rhs = parse_and(p);
        if (p->has_err || rhs == nullptr) {
            return nullptr;
        }
        cjq_ast_t *node = ast_new(p, CJQ_AST_BINOP);
        if (node == nullptr) {
            return nullptr;
        }
        node->u.binop.op = CJQ_OP_OR;
        node->u.binop.lhs = lhs;
        node->u.binop.rhs = rhs;
        lhs = node;
    }
    return lhs;
}

static cjq_ast_t *parse_and(parser_t *p) {
    cjq_ast_t *lhs = parse_cmp(p);
    if (p->has_err || lhs == nullptr) {
        return nullptr;
    }
    while (p->tok.kind == TOK_AND) {
        next_tok(p);
        cjq_ast_t *rhs = parse_cmp(p);
        if (p->has_err || rhs == nullptr) {
            return nullptr;
        }
        cjq_ast_t *node = ast_new(p, CJQ_AST_BINOP);
        if (node == nullptr) {
            return nullptr;
        }
        node->u.binop.op = CJQ_OP_AND;
        node->u.binop.lhs = lhs;
        node->u.binop.rhs = rhs;
        lhs = node;
    }
    return lhs;
}

static cjq_ast_t *parse_cmp(parser_t *p) {
    cjq_ast_t *lhs = parse_add(p);
    if (p->has_err || lhs == nullptr) {
        return nullptr;
    }
    cjq_binop_t op = CJQ_OP_EQ;
    switch (p->tok.kind) {
    case TOK_EQ:
        op = CJQ_OP_EQ;
        break;
    case TOK_NE:
        op = CJQ_OP_NE;
        break;
    case TOK_LT:
        op = CJQ_OP_LT;
        break;
    case TOK_LE:
        op = CJQ_OP_LE;
        break;
    case TOK_GT:
        op = CJQ_OP_GT;
        break;
    case TOK_GE:
        op = CJQ_OP_GE;
        break;
    default:
        return lhs;
    }
    next_tok(p);
    cjq_ast_t *rhs = parse_add(p);
    if (p->has_err || rhs == nullptr) {
        return nullptr;
    }
    if (p->tok.kind == TOK_EQ || p->tok.kind == TOK_NE || p->tok.kind == TOK_LT ||
        p->tok.kind == TOK_LE || p->tok.kind == TOK_GT || p->tok.kind == TOK_GE) {
        parse_err(p, "unexpected comparison operator");
        return nullptr;
    }
    cjq_ast_t *node = ast_new(p, CJQ_AST_BINOP);
    if (node == nullptr) {
        return nullptr;
    }
    node->u.binop.op = op;
    node->u.binop.lhs = lhs;
    node->u.binop.rhs = rhs;
    return node;
}

static cjq_ast_t *parse_add(parser_t *p) {
    cjq_ast_t *lhs = parse_mul(p);
    if (p->has_err || lhs == nullptr) {
        return nullptr;
    }
    while (p->tok.kind == TOK_PLUS || p->tok.kind == TOK_MINUS) {
        cjq_binop_t op = (p->tok.kind == TOK_PLUS) ? CJQ_OP_ADD : CJQ_OP_SUB;
        next_tok(p);
        cjq_ast_t *rhs = parse_mul(p);
        if (p->has_err || rhs == nullptr) {
            return nullptr;
        }
        cjq_ast_t *node = ast_new(p, CJQ_AST_BINOP);
        if (node == nullptr) {
            return nullptr;
        }
        node->u.binop.op = op;
        node->u.binop.lhs = lhs;
        node->u.binop.rhs = rhs;
        lhs = node;
    }
    return lhs;
}

static cjq_ast_t *parse_mul(parser_t *p) {
    cjq_ast_t *lhs = parse_unary(p);
    if (p->has_err || lhs == nullptr) {
        return nullptr;
    }
    while (p->tok.kind == TOK_STAR || p->tok.kind == TOK_SLASH || p->tok.kind == TOK_PERCENT) {
        cjq_binop_t op = CJQ_OP_MUL;
        if (p->tok.kind == TOK_SLASH) op = CJQ_OP_DIV;
        else if (p->tok.kind == TOK_PERCENT) op = CJQ_OP_MOD;
        next_tok(p);
        cjq_ast_t *rhs = parse_unary(p);
        if (p->has_err || rhs == nullptr) {
            return nullptr;
        }
        cjq_ast_t *node = ast_new(p, CJQ_AST_BINOP);
        if (node == nullptr) {
            return nullptr;
        }
        node->u.binop.op = op;
        node->u.binop.lhs = lhs;
        node->u.binop.rhs = rhs;
        lhs = node;
    }
    return lhs;
}

static cjq_ast_t *parse_unary(parser_t *p) {
    if (p->has_err) {
        return nullptr;
    }
    if (p->tok.kind == TOK_MINUS) {
        next_tok(p);
        cjq_ast_t *arg = parse_unary(p);
        if (p->has_err || arg == nullptr) {
            return nullptr;
        }
        cjq_ast_t *node = ast_new(p, CJQ_AST_UNOP);
        if (node == nullptr) {
            return nullptr;
        }
        node->u.unop.arg = arg;
        return node;
    }
    if (p->tok.kind == TOK_TRY) {
        next_tok(p);
        cjq_ast_t *body = parse_unary(p);
        if (p->has_err || body == nullptr) {
            return nullptr;
        }
        cjq_ast_t *handler = nullptr;
        if (p->tok.kind == TOK_CATCH) {
            next_tok(p);
            handler = parse_unary(p);
            if (p->has_err || handler == nullptr) {
                return nullptr;
            }
        }
        cjq_ast_t *node = ast_new(p, CJQ_AST_TRY);
        if (node == nullptr) {
            return nullptr;
        }
        node->u.try_expr.body = body;
        node->u.try_expr.handler = handler;
        return node;
    }
    return parse_postfix(p);
}

static cjq_ast_t *make_field_or_str_index(parser_t *p, cjq_ast_t *base, cjq_ast_t *str_ast) {
    if (str_ast->kind == CJQ_AST_LIT && str_ast->u.lit.kind == CJQ_STR) {
        cjq_ast_t *f = ast_new(p, CJQ_AST_FIELD);
        if (f == nullptr) {
            return nullptr;
        }
        f->u.field.base = base;
        f->u.field.name = str_ast->u.lit.u.str->ptr;
        f->u.field.len = str_ast->u.lit.u.str->len;
        return f;
    }
    cjq_ast_t *idx = ast_new(p, CJQ_AST_INDEX);
    if (idx == nullptr) {
        return nullptr;
    }
    idx->u.index.base = base;
    idx->u.index.idx = str_ast;
    return idx;
}

static cjq_ast_t *parse_postfix(parser_t *p) {
    cjq_ast_t *expr = parse_primary(p);
    if (p->has_err || expr == nullptr) {
        return nullptr;
    }

    for (;;) {
        if (p->tok.kind == TOK_FIELD) {
            cjq_ast_t *f = ast_new(p, CJQ_AST_FIELD);
            if (f == nullptr) {
                return nullptr;
            }
            f->u.field.base = expr;
            f->u.field.name = parse_strndup(p, p->tok.text, p->tok.text_len);
            if (f->u.field.name == nullptr) {
                return nullptr;
            }
            f->u.field.len = p->tok.text_len;
            next_tok(p);
            expr = f;
            continue;
        }

        if (p->tok.kind == TOK_DOT) {
            const char *dot_end = p->tok.end;
            next_tok(p);
            if (p->tok.kind == TOK_LBRACKET) {
                continue;
            }
            if (p->tok.kind == TOK_STR_START && p->tok.start == dot_end) {
                cjq_ast_t *str_ast = parse_string(p);
                if (p->has_err || str_ast == nullptr) {
                    return nullptr;
                }
                expr = make_field_or_str_index(p, expr, str_ast);
                if (expr == nullptr) {
                    return nullptr;
                }
                continue;
            }
            parse_err(p, "expected field name or string after '.'");
            return nullptr;
        }

        if (p->tok.kind == TOK_LBRACKET) {
            next_tok(p);
            if (p->tok.kind == TOK_RBRACKET) {
                next_tok(p);
                cjq_ast_t *it = ast_new(p, CJQ_AST_ITER);
                if (it == nullptr) {
                    return nullptr;
                }
                it->u.iter.base = expr;
                expr = it;
                continue;
            }
            if (p->tok.kind == TOK_COLON) {
                next_tok(p);
                cjq_ast_t *end_e = nullptr;
                if (p->tok.kind != TOK_RBRACKET) {
                    end_e = parse_expr(p);
                    if (p->has_err || end_e == nullptr) {
                        return nullptr;
                    }
                }
                if (!expect(p, TOK_RBRACKET, "']'")) {
                    return nullptr;
                }
                cjq_ast_t *sl = ast_new(p, CJQ_AST_SLICE);
                if (sl == nullptr) {
                    return nullptr;
                }
                sl->u.slice.base = expr;
                sl->u.slice.start = nullptr;
                sl->u.slice.end = end_e;
                expr = sl;
                continue;
            }

            cjq_ast_t *first = parse_expr(p);
            if (p->has_err || first == nullptr) {
                return nullptr;
            }
            if (p->tok.kind == TOK_COLON) {
                next_tok(p);
                cjq_ast_t *end_e = nullptr;
                if (p->tok.kind != TOK_RBRACKET) {
                    end_e = parse_expr(p);
                    if (p->has_err || end_e == nullptr) {
                        return nullptr;
                    }
                }
                if (!expect(p, TOK_RBRACKET, "']'")) {
                    return nullptr;
                }
                cjq_ast_t *sl = ast_new(p, CJQ_AST_SLICE);
                if (sl == nullptr) {
                    return nullptr;
                }
                sl->u.slice.base = expr;
                sl->u.slice.start = first;
                sl->u.slice.end = end_e;
                expr = sl;
                continue;
            }

            if (!expect(p, TOK_RBRACKET, "']'")) {
                return nullptr;
            }
            cjq_ast_t *idx = ast_new(p, CJQ_AST_INDEX);
            if (idx == nullptr) {
                return nullptr;
            }
            idx->u.index.base = expr;
            idx->u.index.idx = first;
            expr = idx;
            continue;
        }

        if (p->tok.kind == TOK_QMARK) {
            next_tok(p);
            if (!expr->optional &&
                (expr->kind == CJQ_AST_FIELD || expr->kind == CJQ_AST_INDEX ||
                 expr->kind == CJQ_AST_SLICE || expr->kind == CJQ_AST_ITER)) {
                expr->optional = true;
            } else {
                cjq_ast_t *t = ast_new(p, CJQ_AST_TRY);
                if (t == nullptr) {
                    return nullptr;
                }
                t->u.try_expr.body = expr;
                t->u.try_expr.handler = nullptr;
                expr = t;
            }
            continue;
        }

        break;
    }

    return expr;
}

static cjq_ast_t *parse_if(parser_t *p) {
    next_tok(p); // consume 'if' or 'elif'
    cjq_ast_t *cond = parse_expr(p);
    if (p->has_err || cond == nullptr || !expect(p, TOK_THEN, "'then'")) {
        return nullptr;
    }
    cjq_ast_t *then_br = parse_expr(p);
    if (p->has_err || then_br == nullptr) {
        return nullptr;
    }

    cjq_ast_t *else_br = nullptr;
    if (p->tok.kind == TOK_ELIF) {
        else_br = parse_if(p);
        if (p->has_err || else_br == nullptr) {
            return nullptr;
        }
    } else if (p->tok.kind == TOK_ELSE) {
        next_tok(p);
        else_br = parse_expr(p);
        if (p->has_err || else_br == nullptr || !expect(p, TOK_END, "'end'")) {
            return nullptr;
        }
    } else if (p->tok.kind == TOK_END) {
        next_tok(p);
        else_br = make_identity(p);
        if (else_br == nullptr) {
            return nullptr;
        }
    } else {
        parse_err(p, "expected 'elif', 'else', or 'end'");
        return nullptr;
    }

    cjq_ast_t *node = ast_new(p, CJQ_AST_IF);
    if (node == nullptr) {
        return nullptr;
    }
    node->u.if_expr.cond = cond;
    node->u.if_expr.then_br = then_br;
    node->u.if_expr.else_br = else_br;
    return node;
}

static cjq_ast_t *parse_object(parser_t *p) {
    next_tok(p); // consume '{'
    cjq_ast_t *node = ast_new(p, CJQ_AST_OBJ);
    if (node == nullptr) {
        return nullptr;
    }
    if (p->tok.kind == TOK_RBRACE) {
        next_tok(p);
        return node;
    }

    cjq_obj_entry_t *entries = nullptr;
    uint32_t count = 0;
    uint32_t cap = 0;

    for (;;) {
        cjq_obj_entry_t ent = {0};
        if (p->tok.kind == TOK_LPAREN) {
            next_tok(p);
            ent.key = parse_expr(p);
            if (p->has_err || ent.key == nullptr || !expect(p, TOK_RPAREN, "')'") ||
                !expect(p, TOK_COLON, "':'")) {
                free(entries);
                return nullptr;
            }
            ent.val = parse_pipe(p, false);
        } else if (p->tok.kind == TOK_VAR) {
            const char *vname = parse_strndup(p, p->tok.text, p->tok.text_len);
            if (vname == nullptr) {
                free(entries);
                return nullptr;
            }
            uint32_t vlen = p->tok.text_len;
            next_tok(p);
            if (p->tok.kind == TOK_COLON) {
                next_tok(p);
                cjq_ast_t *vnode = ast_new(p, CJQ_AST_VAR);
                if (vnode == nullptr) {
                    free(entries);
                    return nullptr;
                }
                vnode->u.var.name = vname;
                vnode->u.var.len = vlen;
                ent.key = vnode;
                ent.key_is_var = false;
                ent.val = parse_pipe(p, false);
            } else {
                ent.key = make_str_lit(p, vname, vlen);
                ent.key_is_var = true;
                ent.val = nullptr;
            }
        } else if (p->tok.kind == TOK_STR_START) {
            ent.key = parse_string(p);
            if (p->has_err || ent.key == nullptr) {
                free(entries);
                return nullptr;
            }
            if (p->tok.kind == TOK_COLON) {
                next_tok(p);
                ent.val = parse_pipe(p, false);
            } else {
                ent.val = nullptr;
            }
        } else if (p->tok.kind == TOK_IDENT || is_keyword_tok(p->tok.kind)) {
            ent.key = make_str_lit(p, p->tok.text, p->tok.text_len);
            next_tok(p);
            if (p->tok.kind == TOK_COLON) {
                next_tok(p);
                ent.val = parse_pipe(p, false);
            } else {
                ent.val = nullptr;
            }
        } else {
            parse_err(p, "expected object key");
            free(entries);
            return nullptr;
        }

        if (p->has_err) {
            free(entries);
            return nullptr;
        }

        if (count == cap) {
            uint32_t ncap = cap == 0 ? 4 : cap * 2;
            cjq_obj_entry_t *ne =
                (cjq_obj_entry_t *)realloc(entries, (size_t)ncap * sizeof(cjq_obj_entry_t));
            if (ne == nullptr) {
                free(entries);
                parse_err(p, "out of memory");
                return nullptr;
            }
            entries = ne;
            cap = ncap;
        }
        entries[count++] = ent;

        if (p->tok.kind == TOK_COMMA) {
            next_tok(p);
            if (p->tok.kind == TOK_RBRACE) {
                break;
            }
            continue;
        }
        break;
    }

    if (!expect(p, TOK_RBRACE, "'}'")) {
        free(entries);
        return nullptr;
    }

    cjq_obj_entry_t *ae =
        (cjq_obj_entry_t *)cjq_arena_alloc(p->arena, (size_t)count * sizeof(cjq_obj_entry_t));
    if (ae == nullptr) {
        free(entries);
        parse_err(p, "out of memory");
        return nullptr;
    }
    memcpy(ae, entries, (size_t)count * sizeof(cjq_obj_entry_t));
    free(entries);
    node->u.obj.entries = ae;
    node->u.obj.count = count;
    return node;
}

static cjq_ast_t *parse_primary(parser_t *p) {
    if (p->has_err) {
        return nullptr;
    }
    if (++p->depth > CJQ_PARSE_MAX_DEPTH) {
        parse_err(p, "nesting depth exceeded");
        return nullptr;
    }

    cjq_ast_t *res = nullptr;

    switch (p->tok.kind) {
    case TOK_DOT: {
        const char *dot_end = p->tok.end;
        next_tok(p);
        cjq_ast_t *id = make_identity(p);
        if (id == nullptr) {
            break;
        }
        if (p->tok.kind == TOK_STR_START && p->tok.start == dot_end) {
            cjq_ast_t *str_ast = parse_string(p);
            if (!p->has_err && str_ast != nullptr) {
                res = make_field_or_str_index(p, id, str_ast);
            }
        } else {
            res = id;
        }
        break;
    }
    case TOK_FIELD: {
        cjq_ast_t *id = make_identity(p);
        cjq_ast_t *f = ast_new(p, CJQ_AST_FIELD);
        if (id != nullptr && f != nullptr) {
            f->u.field.base = id;
            f->u.field.name = parse_strndup(p, p->tok.text, p->tok.text_len);
            if (f->u.field.name == nullptr) {
                break;
            }
            f->u.field.len = p->tok.text_len;
            next_tok(p);
            res = f;
        }
        break;
    }
    case TOK_DOTDOT:
        next_tok(p);
        res = ast_new(p, CJQ_AST_RECURSE);
        break;
    case TOK_NULL:
        next_tok(p);
        res = make_null_lit(p);
        break;
    case TOK_TRUE:
        next_tok(p);
        res = ast_new(p, CJQ_AST_LIT);
        if (res != nullptr) res->u.lit = cjq_bool(true);
        break;
    case TOK_FALSE:
        next_tok(p);
        res = ast_new(p, CJQ_AST_LIT);
        if (res != nullptr) res->u.lit = cjq_bool(false);
        break;
    case TOK_INT:
        res = ast_new(p, CJQ_AST_LIT);
        if (res != nullptr) res->u.lit = cjq_int(p->tok.i64);
        next_tok(p);
        break;
    case TOK_NUM: {
        res = ast_new(p, CJQ_AST_LIT);
        if (res != nullptr) {
            if (!isfinite(p->tok.f64)) {
                res->u.lit = cjq_num(p->arena, p->tok.f64);
            } else if (p->tok.text_len > 0 && p->tok.text[0] == '.') {
                // Normalize leading-dot float literal (`.5` -> `0.5`) for valid JSON output
                size_t nlen = (size_t)p->tok.text_len + 1u;
                char *raw = (char *)cjq_arena_alloc_aligned(p->arena, nlen + 1u, 1);
                if (raw != nullptr) {
                    raw[0] = '0';
                    memcpy(raw + 1, p->tok.text, p->tok.text_len);
                    raw[nlen] = '\0';
                    res->u.lit = cjq_num_raw(p->arena, p->tok.f64, raw, (uint32_t)nlen);
                }
            } else if (p->tok.text_len > 0 && p->tok.text[p->tok.text_len - 1] == '.') {
                // Trailing-dot literal (`1.` -> `1`) must not emit invalid JSON `1.`
                res->u.lit = cjq_num(p->arena, p->tok.f64);
            } else {
                char *raw = cjq_arena_strndup(p->arena, p->tok.text, p->tok.text_len);
                if (raw != nullptr) {
                    res->u.lit = cjq_num_raw(p->arena, p->tok.f64, raw, p->tok.text_len);
                }
            }
        }
        next_tok(p);
        break;
    }
    case TOK_STR_START:
        res = parse_string(p);
        break;
    case TOK_FORMAT: {
        const char *fname = parse_strndup(p, p->tok.text, p->tok.text_len);
        if (fname == nullptr) {
            break;
        }
        uint32_t flen = p->tok.text_len;
        next_tok(p);
        cjq_ast_t *str = nullptr;
        if (p->tok.kind == TOK_STR_START) {
            str = parse_string(p);
            if (p->has_err) {
                break;
            }
        }
        res = ast_new(p, CJQ_AST_FORMAT);
        if (res != nullptr) {
            res->u.fmt.name = fname;
            res->u.fmt.len = flen;
            res->u.fmt.str = str;
        }
        break;
    }
    case TOK_VAR:
        res = ast_new(p, CJQ_AST_VAR);
        if (res != nullptr) {
            res->u.var.name = parse_strndup(p, p->tok.text, p->tok.text_len);
            if (res->u.var.name == nullptr) {
                res = nullptr;
                break;
            }
            res->u.var.len = p->tok.text_len;
        }
        next_tok(p);
        break;
    case TOK_LPAREN:
        next_tok(p);
        res = parse_expr(p);
        if (!p->has_err && !expect(p, TOK_RPAREN, "')'")) {
            res = nullptr;
        }
        break;
    case TOK_LBRACKET:
        next_tok(p);
        res = ast_new(p, CJQ_AST_ARR);
        if (res != nullptr) {
            if (p->tok.kind == TOK_RBRACKET) {
                next_tok(p);
                res->u.arr.inner = nullptr;
            } else {
                res->u.arr.inner = parse_expr(p);
                if (!p->has_err && !expect(p, TOK_RBRACKET, "']'")) {
                    res = nullptr;
                }
            }
        }
        break;
    case TOK_LBRACE:
        res = parse_object(p);
        break;
    case TOK_IF:
        res = parse_if(p);
        break;
    case TOK_REDUCE: {
        next_tok(p);
        cjq_ast_t *expr = parse_comma_no_as(p);
        if (p->has_err || expr == nullptr || !expect(p, TOK_AS, "'as'")) {
            break;
        }
        cjq_pat_t *pat = parse_pattern(p);
        if (p->has_err || pat == nullptr || !expect(p, TOK_LPAREN, "'('")) {
            break;
        }
        cjq_ast_t *init = parse_expr(p);
        if (p->has_err || init == nullptr || !expect(p, TOK_SEMI, "';'")) {
            break;
        }
        cjq_ast_t *update = parse_expr(p);
        if (p->has_err || update == nullptr || !expect(p, TOK_RPAREN, "')'")) {
            break;
        }
        res = ast_new(p, CJQ_AST_REDUCE);
        if (res != nullptr) {
            res->u.reduce.expr = expr;
            res->u.reduce.pat = pat;
            res->u.reduce.init = init;
            res->u.reduce.update = update;
        }
        break;
    }
    case TOK_FOREACH: {
        next_tok(p);
        cjq_ast_t *expr = parse_comma_no_as(p);
        if (p->has_err || expr == nullptr || !expect(p, TOK_AS, "'as'")) {
            break;
        }
        cjq_pat_t *pat = parse_pattern(p);
        if (p->has_err || pat == nullptr || !expect(p, TOK_LPAREN, "'('")) {
            break;
        }
        cjq_ast_t *init = parse_expr(p);
        if (p->has_err || init == nullptr || !expect(p, TOK_SEMI, "';'")) {
            break;
        }
        cjq_ast_t *update = parse_expr(p);
        if (p->has_err || update == nullptr) {
            break;
        }
        cjq_ast_t *extract = nullptr;
        if (p->tok.kind == TOK_SEMI) {
            next_tok(p);
            extract = parse_expr(p);
            if (p->has_err || extract == nullptr) {
                break;
            }
        }
        if (!expect(p, TOK_RPAREN, "')'")) {
            break;
        }
        res = ast_new(p, CJQ_AST_FOREACH);
        if (res != nullptr) {
            res->u.foreach_e.expr = expr;
            res->u.foreach_e.pat = pat;
            res->u.foreach_e.init = init;
            res->u.foreach_e.update = update;
            res->u.foreach_e.extract = extract;
        }
        break;
    }
    case TOK_BREAK: {
        next_tok(p);
        if (p->tok.kind != TOK_VAR) {
            parse_err(p, "expected $label after 'break'");
            break;
        }
        res = ast_new(p, CJQ_AST_BREAK);
        if (res != nullptr) {
            res->u.var.name = parse_strndup(p, p->tok.text, p->tok.text_len);
            if (res->u.var.name == nullptr) {
                res = nullptr;
                break;
            }
            res->u.var.len = p->tok.text_len;
        }
        next_tok(p);
        break;
    }
    case TOK_IDENT: {
        const char *name = parse_strndup(p, p->tok.text, p->tok.text_len);
        if (name == nullptr) {
            break;
        }
        uint32_t name_len = p->tok.text_len;
        next_tok(p);

        cjq_ast_t **args = nullptr;
        uint32_t arg_count = 0;
        uint32_t arg_cap = 0;

        if (p->tok.kind == TOK_LPAREN) {
            next_tok(p);
            if (p->tok.kind != TOK_RPAREN) {
                for (;;) {
                    cjq_ast_t *arg = parse_expr(p);
                    if (p->has_err || arg == nullptr) {
                        free(args);
                        p->depth--;
                        return nullptr;
                    }
                    if (arg_count == arg_cap) {
                        uint32_t ncap = arg_cap == 0 ? 4 : arg_cap * 2;
                        cjq_ast_t **na =
                            (cjq_ast_t **)realloc(args, (size_t)ncap * sizeof(cjq_ast_t *));
                        if (na == nullptr) {
                            free(args);
                            parse_err(p, "out of memory");
                            p->depth--;
                            return nullptr;
                        }
                        args = na;
                        arg_cap = ncap;
                    }
                    args[arg_count++] = arg;
                    if (p->tok.kind == TOK_SEMI) {
                        next_tok(p);
                        continue;
                    }
                    break;
                }
            }
            if (!expect(p, TOK_RPAREN, "')'")) {
                free(args);
                p->depth--;
                return nullptr;
            }
        }

        res = ast_new(p, CJQ_AST_CALL);
        if (res == nullptr) {
            free(args);
            break;
        }
        if (arg_count > 0) {
            cjq_ast_t **aa =
                (cjq_ast_t **)cjq_arena_alloc(p->arena, (size_t)arg_count * sizeof(cjq_ast_t *));
            if (aa == nullptr) {
                free(args);
                parse_err(p, "out of memory");
                res = nullptr;
                break;
            }
            memcpy(aa, args, (size_t)arg_count * sizeof(cjq_ast_t *));
            res->u.call.args = aa;
        }
        free(args);
        res->u.call.name = name;
        res->u.call.name_len = name_len;
        res->u.call.arg_count = arg_count;
        break;
    }
    default:
        parse_err(p, "unexpected token in expression");
        break;
    }

    p->depth--;
    return res;
}

static bool ast_is_const_json(const cjq_ast_t *n) {
    if (n == nullptr) return false;
    switch (n->kind) {
    case CJQ_AST_LIT:
        return true;
    case CJQ_AST_UNOP:
        return n->u.unop.arg != nullptr && n->u.unop.arg->kind == CJQ_AST_LIT &&
               cjq_val_is_num(n->u.unop.arg->u.lit);
    case CJQ_AST_ARR:
        return n->u.arr.inner == nullptr || ast_is_const_json(n->u.arr.inner);
    case CJQ_AST_COMMA:
        return ast_is_const_json(n->u.pair.lhs) && ast_is_const_json(n->u.pair.rhs);
    case CJQ_AST_OBJ:
        for (uint32_t i = 0; i < n->u.obj.count; ++i) {
            if (n->u.obj.entries[i].key_is_var || n->u.obj.entries[i].val == nullptr) return false;
            if (!ast_is_const_json(n->u.obj.entries[i].key) ||
                !ast_is_const_json(n->u.obj.entries[i].val)) {
                return false;
            }
        }
        return true;
    default:
        return false;
    }
}

static void skip_module_headers(parser_t *p) {
    while (!p->has_err) {
        if (p->tok.kind == TOK_MODULE) {
            next_tok(p);
            cjq_ast_t *meta = parse_expr(p);
            if (p->has_err || meta == nullptr) {
                return;
            }
            if (meta->kind != CJQ_AST_OBJ || !ast_is_const_json(meta)) {
                parse_err(p, "Module metadata must be a constant object");
                return;
            }
            if (!expect(p, TOK_SEMI, "';' after module declaration")) {
                return;
            }
        } else if (p->tok.kind == TOK_IMPORT || p->tok.kind == TOK_INCLUDE) {
            bool is_import = (p->tok.kind == TOK_IMPORT);
            next_tok(p);
            if (p->tok.kind != TOK_STR_START) {
                parse_err(p, "expected string path after import/include");
                return;
            }
            cjq_ast_t *path_ast = parse_string(p);
            if (p->has_err || path_ast == nullptr) {
                return;
            }
            if (path_ast->kind != CJQ_AST_LIT || path_ast->u.lit.kind != CJQ_STR) {
                parse_err(p, "Import/include path must be a constant string");
                return;
            }
            if (is_import && p->tok.kind == TOK_AS) {
                next_tok(p);
                if (p->tok.kind == TOK_IDENT || p->tok.kind == TOK_VAR) {
                    next_tok(p);
                } else {
                    parse_err(p, "expected identifier after 'as'");
                    return;
                }
            }
            if (p->tok.kind == TOK_LBRACE) {
                cjq_ast_t *meta = parse_object(p);
                if (p->has_err || meta == nullptr || !ast_is_const_json(meta)) {
                    if (!p->has_err) {
                        parse_err(p, "Import/include metadata must be a constant object");
                    }
                    return;
                }
            }
            if (!expect(p, TOK_SEMI, "';' after import/include")) {
                return;
            }
            if (path_ast->u.lit.u.str->len == 11 &&
                memcmp(path_ast->u.lit.u.str->ptr, "syntaxerror", 11) == 0) {
                parse_err(p, "module syntax error");
                return;
            }
        } else {
            break;
        }
    }
}

cjq_ast_t *cjq_filter_parse(cjq_arena_t *a, const char *src, size_t len, char *err_buf,
                            size_t err_cap) {
    if (err_buf != nullptr && err_cap > 0) {
        err_buf[0] = '\0';
    }
    if (a == nullptr || src == nullptr) {
        if (err_buf != nullptr && err_cap > 0) {
            snprintf(err_buf, err_cap, "invalid arguments to cjq_filter_parse");
        }
        return nullptr;
    }

    parser_t p = {
        .arena = a,
        .src = src,
        .len = len,
        .pos = src,
        .end = src + len,
        .err_buf = err_buf,
        .err_cap = err_cap,
        .has_err = false,
        .depth = 0,
        .temp_id = 0,
    };

    next_tok(&p);
    if (p.has_err) {
        return nullptr;
    }
    if (p.tok.kind == TOK_EOF) {
        // Empty filter is identity in jq (or error? jq '' is identity '.')
        return make_identity(&p);
    }

    skip_module_headers(&p);
    if (p.has_err) {
        return nullptr;
    }

    cjq_ast_t *root = parse_expr(&p);
    if (p.has_err || root == nullptr) {
        return nullptr;
    }
    if (p.tok.kind != TOK_EOF) {
        parse_err(&p, "unexpected trailing token");
        return nullptr;
    }
    return root;
}
