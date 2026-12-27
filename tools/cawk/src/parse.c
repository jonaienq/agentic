#include "ast.h"

#include <ctype.h>
#include <errno.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum : uint32_t {
    CAWK_MAX_PARSE_DEPTH = 512,
};

typedef enum : uint8_t {
    TOK_EOF = 0,
    TOK_ERROR,
    TOK_NL,

    // Literals & identifiers
    TOK_NUM,
    TOK_STR,
    TOK_IDENT,

    // Keywords
    TOK_BEGIN,
    TOK_END,
    TOK_BREAK,
    TOK_CONTINUE,
    TOK_DELETE,
    TOK_DO,
    TOK_ELSE,
    TOK_EXIT,
    TOK_FOR,
    TOK_FUNCTION,
    TOK_GETLINE,
    TOK_IF,
    TOK_IN,
    TOK_NEXT,
    TOK_NEXTFILE,
    TOK_PRINT,
    TOK_PRINTF,
    TOK_RETURN,
    TOK_WHILE,

    // Operators & punctuation
    TOK_PLUS,
    TOK_MINUS,
    TOK_STAR,
    TOK_SLASH,
    TOK_PERCENT,
    TOK_CARET,
    TOK_ASSIGN,
    TOK_ADD_ASSIGN,
    TOK_SUB_ASSIGN,
    TOK_MUL_ASSIGN,
    TOK_DIV_ASSIGN,
    TOK_MOD_ASSIGN,
    TOK_POW_ASSIGN,
    TOK_EQ,
    TOK_NE,
    TOK_LT,
    TOK_LE,
    TOK_GT,
    TOK_GE,
    TOK_APPEND,
    TOK_MATCH,
    TOK_NMATCH,
    TOK_AND,
    TOK_OR,
    TOK_NOT,
    TOK_INC,
    TOK_DEC,
    TOK_QUESTION,
    TOK_COLON,
    TOK_COMMA,
    TOK_SEMI,
    TOK_LPAREN,
    TOK_RPAREN,
    TOK_LBRACKET,
    TOK_RBRACKET,
    TOK_LBRACE,
    TOK_RBRACE,
    TOK_DOLLAR,
    TOK_PIPE,
} cawk_tok_kind_t;

typedef struct {
    cawk_tok_kind_t kind;
    size_t pos;       // byte offset in src where token starts
    size_t end_pos;   // byte offset in src right after token
    uint32_t line;
    double num;
    const char *str;  // arena-allocated for TOK_STR; points into src for TOK_IDENT
    uint32_t str_len;
} cawk_tok_t;

typedef struct {
    size_t pos;
    uint32_t line;
    cawk_tok_t cur;
} cawk_lexer_state_t;

typedef struct {
    cawk_arena_t *arena;
    const char *src;
    size_t len;
    size_t pos;
    uint32_t line;
    cawk_tok_t cur;
    bool has_err;
    char *err_buf;
    size_t err_cap;
    uint32_t depth;
} cawk_parser_t;

// Small stack-backed pointer vector to avoid heap allocations for common small lists.
typedef struct {
    void *inline_buf[16];
    void **data;
    uint32_t len;
    uint32_t cap;
} cawk_ptr_vec_t;

static inline void ptr_vec_init(cawk_ptr_vec_t *v) {
    v->data = v->inline_buf;
    v->len = 0;
    v->cap = 16;
}

static inline void ptr_vec_destroy(cawk_ptr_vec_t *v) {
    if (v->data != v->inline_buf) {
        free(v->data);
    }
    v->data = v->inline_buf;
    v->len = 0;
    v->cap = 16;
}

static bool ptr_vec_push(cawk_ptr_vec_t *v, void *item) {
    if (v->len == v->cap) {
        uint32_t new_cap = v->cap * 2;
        if (new_cap < v->cap) {
            return false;
        }
        void **next;
        if (v->data == v->inline_buf) {
            next = (void **)malloc((size_t)new_cap * sizeof(void *));
            if (next == nullptr) {
                return false;
            }
            memcpy(next, v->inline_buf, (size_t)v->len * sizeof(void *));
        } else {
            next = (void **)realloc(v->data, (size_t)new_cap * sizeof(void *));
            if (next == nullptr) {
                return false;
            }
        }
        v->data = next;
        v->cap = new_cap;
    }
    v->data[v->len++] = item;
    return true;
}

static void parse_error(cawk_parser_t *p, uint32_t line, const char *fmt, ...)
    __attribute__((format(printf, 3, 4)));

static void parse_error(cawk_parser_t *p, uint32_t line, const char *fmt, ...) {
    if (p->has_err) {
        return;
    }
    p->has_err = true;
    if (p->err_buf == nullptr || p->err_cap == 0) {
        return;
    }
    int prefix = snprintf(p->err_buf, p->err_cap, "syntax error at source line %u: ", line);
    if (prefix < 0) {
        p->err_buf[0] = '\0';
        return;
    }
    size_t off = (size_t)prefix;
    if (off >= p->err_cap) {
        p->err_buf[p->err_cap - 1] = '\0';
        return;
    }
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(p->err_buf + off, p->err_cap - off, fmt, ap);
    va_end(ap);
}

static inline cawk_lexer_state_t save_state(const cawk_parser_t *p) {
    return (cawk_lexer_state_t){
        .pos = p->pos,
        .line = p->line,
        .cur = p->cur,
    };
}

static inline void restore_state(cawk_parser_t *p, cawk_lexer_state_t st) {
    p->pos = st.pos;
    p->line = st.line;
    p->cur = st.cur;
}

static inline int hex_val(unsigned char c) {
    if (c >= '0' && c <= '9') {
        return c - '0';
    }
    if (c >= 'a' && c <= 'f') {
        return 10 + (c - 'a');
    }
    if (c >= 'A' && c <= 'F') {
        return 10 + (c - 'A');
    }
    return -1;
}

static inline bool is_ident_start(unsigned char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
}

static inline bool is_ident_cont(unsigned char c) {
    return is_ident_start(c) || (c >= '0' && c <= '9');
}

static inline bool is_digit_ch(unsigned char c) { return c >= '0' && c <= '9'; }

static inline bool is_octal_ch(unsigned char c) { return c >= '0' && c <= '7'; }

static bool is_builtin_func(const char *name, uint32_t len) {
    switch (len) {
    case 3:
        return memcmp(name, "cos", 3) == 0 || memcmp(name, "exp", 3) == 0 ||
               memcmp(name, "int", 3) == 0 || memcmp(name, "log", 3) == 0 ||
               memcmp(name, "sin", 3) == 0 || memcmp(name, "sub", 3) == 0;
    case 4:
        return memcmp(name, "gsub", 4) == 0 || memcmp(name, "rand", 4) == 0 ||
               memcmp(name, "sqrt", 4) == 0;
    case 5:
        return memcmp(name, "atan2", 5) == 0 || memcmp(name, "close", 5) == 0 ||
               memcmp(name, "index", 5) == 0 || memcmp(name, "match", 5) == 0 ||
               memcmp(name, "split", 5) == 0 || memcmp(name, "srand", 5) == 0;
    case 6:
        return memcmp(name, "fflush", 6) == 0 || memcmp(name, "length", 6) == 0 ||
               memcmp(name, "mktime", 6) == 0 || memcmp(name, "substr", 6) == 0 ||
               memcmp(name, "system", 6) == 0;
    case 7:
        return memcmp(name, "sprintf", 7) == 0 || memcmp(name, "systime", 7) == 0 ||
               memcmp(name, "tolower", 7) == 0 || memcmp(name, "toupper", 7) == 0;
    case 8:
        return memcmp(name, "strftime", 8) == 0;
    default:
        return false;
    }
}

static bool is_special_scalar_var(const char *name, uint32_t len) {
    switch (len) {
    case 2:
        return memcmp(name, "FS", 2) == 0 || memcmp(name, "RS", 2) == 0 ||
               memcmp(name, "NR", 2) == 0 || memcmp(name, "NF", 2) == 0;
    case 3:
        return memcmp(name, "OFS", 3) == 0 || memcmp(name, "ORS", 3) == 0 ||
               memcmp(name, "FNR", 3) == 0;
    case 4:
        return memcmp(name, "OFMT", 4) == 0 || memcmp(name, "ARGC", 4) == 0;
    case 6:
        return memcmp(name, "SUBSEP", 6) == 0 || memcmp(name, "RSTART", 6) == 0;
    case 7:
        return memcmp(name, "CONVFMT", 7) == 0 || memcmp(name, "RLENGTH", 7) == 0;
    case 8:
        return memcmp(name, "FILENAME", 8) == 0;
    default:
        return false;
    }
}

static bool is_special_array_var(const char *name, uint32_t len) {
    return (len == 4 && memcmp(name, "ARGV", 4) == 0) ||
           (len == 7 && memcmp(name, "ENVIRON", 7) == 0);
}

static cawk_tok_kind_t classify_keyword(const char *s, size_t len) {
    switch (len) {
    case 2:
        if (memcmp(s, "if", 2) == 0) {
            return TOK_IF;
        }
        if (memcmp(s, "in", 2) == 0) {
            return TOK_IN;
        }
        if (memcmp(s, "do", 2) == 0) {
            return TOK_DO;
        }
        break;
    case 3:
        if (memcmp(s, "for", 3) == 0) {
            return TOK_FOR;
        }
        if (memcmp(s, "END", 3) == 0) {
            return TOK_END;
        }
        break;
    case 4:
        if (memcmp(s, "else", 4) == 0) {
            return TOK_ELSE;
        }
        if (memcmp(s, "exit", 4) == 0) {
            return TOK_EXIT;
        }
        if (memcmp(s, "next", 4) == 0) {
            return TOK_NEXT;
        }
        if (memcmp(s, "func", 4) == 0) {
            return TOK_FUNCTION;
        }
        break;
    case 5:
        if (memcmp(s, "BEGIN", 5) == 0) {
            return TOK_BEGIN;
        }
        if (memcmp(s, "print", 5) == 0) {
            return TOK_PRINT;
        }
        if (memcmp(s, "while", 5) == 0) {
            return TOK_WHILE;
        }
        if (memcmp(s, "break", 5) == 0) {
            return TOK_BREAK;
        }
        break;
    case 6:
        if (memcmp(s, "printf", 6) == 0) {
            return TOK_PRINTF;
        }
        if (memcmp(s, "return", 6) == 0) {
            return TOK_RETURN;
        }
        if (memcmp(s, "delete", 6) == 0) {
            return TOK_DELETE;
        }
        break;
    case 7:
        if (memcmp(s, "getline", 7) == 0) {
            return TOK_GETLINE;
        }
        break;
    case 8:
        if (memcmp(s, "continue", 8) == 0) {
            return TOK_CONTINUE;
        }
        if (memcmp(s, "function", 8) == 0) {
            return TOK_FUNCTION;
        }
        if (memcmp(s, "nextfile", 8) == 0) {
            return TOK_NEXTFILE;
        }
        break;
    default:
        break;
    }
    return TOK_IDENT;
}

static bool tmp_buf_push(char **buf, size_t *len, size_t *cap, char *inline_buf, size_t inline_cap,
                         char ch) {
    if (*len + 1 >= *cap) {
        size_t new_cap = (*cap) * 2;
        if (new_cap < *cap) {
            return false;
        }
        char *nb;
        if (*buf == inline_buf) {
            nb = (char *)malloc(new_cap);
            if (nb == nullptr) {
                return false;
            }
            memcpy(nb, inline_buf, *len);
        } else {
            nb = (char *)realloc(*buf, new_cap);
            if (nb == nullptr) {
                return false;
            }
        }
        *buf = nb;
        *cap = new_cap;
    }
    (void)inline_cap;
    (*buf)[(*len)++] = ch;
    return true;
}

static bool scan_string_literal(cawk_parser_t *p, cawk_tok_t *tok) {
    uint32_t start_line = p->line;
    size_t start_pos = p->pos;
    p->pos++; // skip opening '"'

    char inline_buf[128];
    char *buf = inline_buf;
    size_t blen = 0;
    size_t bcap = sizeof(inline_buf);

    while (p->pos < p->len) {
        unsigned char c = (unsigned char)p->src[p->pos];
        if (c == '"') {
            p->pos++;
            char *dst = cawk_arena_strndup(p->arena, buf, blen);
            if (buf != inline_buf) {
                free(buf);
            }
            if (dst == nullptr) {
                parse_error(p, start_line, "out of memory");
                return false;
            }
            tok->kind = TOK_STR;
            tok->pos = start_pos;
            tok->end_pos = p->pos;
            tok->line = start_line;
            tok->str = dst;
            tok->str_len = (uint32_t)blen;
            return true;
        }
        if (c == '\n') {
            if (buf != inline_buf) {
                free(buf);
            }
            parse_error(p, start_line, "non-terminated string");
            return false;
        }
        if (c == '\\') {
            p->pos++;
            if (p->pos >= p->len) {
                if (buf != inline_buf) {
                    free(buf);
                }
                parse_error(p, start_line, "non-terminated string");
                return false;
            }
            unsigned char esc = (unsigned char)p->src[p->pos++];
            if (esc == '\n') {
                p->line++;
                continue;
            }
            if (esc == '\r' && p->pos < p->len && p->src[p->pos] == '\n') {
                p->pos++;
                p->line++;
                continue;
            }
            char out_ch;
            switch (esc) {
            case 'n': out_ch = '\n'; break;
            case 't': out_ch = '\t'; break;
            case 'r': out_ch = '\r'; break;
            case 'b': out_ch = '\b'; break;
            case 'f': out_ch = '\f'; break;
            case 'a': out_ch = '\a'; break;
            case 'v': out_ch = '\v'; break;
            case '"': out_ch = '"'; break;
            case '\\': out_ch = '\\'; break;
            case '/': out_ch = '/'; break;
            case 'x': {
                int h1 = (p->pos < p->len) ? hex_val((unsigned char)p->src[p->pos]) : -1;
                if (h1 >= 0) {
                    p->pos++;
                    int val = h1;
                    int h2 = (p->pos < p->len) ? hex_val((unsigned char)p->src[p->pos]) : -1;
                    if (h2 >= 0) {
                        p->pos++;
                        val = (val << 4) | h2;
                    }
                    out_ch = (char)(unsigned char)val;
                } else {
                    out_ch = 'x';
                }
                break;
            }
            default:
                if (is_octal_ch(esc)) {
                    int val = esc - '0';
                    if (p->pos < p->len && is_octal_ch((unsigned char)p->src[p->pos])) {
                        val = (val << 3) | (p->src[p->pos++] - '0');
                        if (p->pos < p->len && is_octal_ch((unsigned char)p->src[p->pos])) {
                            val = (val << 3) | (p->src[p->pos++] - '0');
                        }
                    }
                    out_ch = (char)(unsigned char)(val & 0xFF);
                } else {
                    out_ch = (char)esc;
                }
                break;
            }
            if (!tmp_buf_push(&buf, &blen, &bcap, inline_buf, sizeof(inline_buf), out_ch)) {
                if (buf != inline_buf) {
                    free(buf);
                }
                parse_error(p, start_line, "out of memory");
                return false;
            }
        } else {
            p->pos++;
            if (!tmp_buf_push(&buf, &blen, &bcap, inline_buf, sizeof(inline_buf), (char)c)) {
                if (buf != inline_buf) {
                    free(buf);
                }
                parse_error(p, start_line, "out of memory");
                return false;
            }
        }
    }

    if (buf != inline_buf) {
        free(buf);
    }
    parse_error(p, start_line, "non-terminated string");
    return false;
}

static bool scan_number_literal(cawk_parser_t *p, cawk_tok_t *tok) {
    size_t start_pos = p->pos;
    uint32_t start_line = p->line;

    while (p->pos < p->len && is_digit_ch((unsigned char)p->src[p->pos])) {
        p->pos++;
    }
    if (p->pos < p->len && p->src[p->pos] == '.') {
        p->pos++;
        while (p->pos < p->len && is_digit_ch((unsigned char)p->src[p->pos])) {
            p->pos++;
        }
    }
    if (p->pos < p->len && (p->src[p->pos] == 'e' || p->src[p->pos] == 'E')) {
        size_t exp_pos = p->pos + 1;
        if (exp_pos < p->len && (p->src[exp_pos] == '+' || p->src[exp_pos] == '-')) {
            exp_pos++;
        }
        if (exp_pos < p->len && is_digit_ch((unsigned char)p->src[exp_pos])) {
            p->pos = exp_pos;
            while (p->pos < p->len && is_digit_ch((unsigned char)p->src[p->pos])) {
                p->pos++;
            }
        }
    }

    size_t nlen = p->pos - start_pos;
    char stack_num[128];
    char *num_buf = stack_num;
    if (nlen >= sizeof(stack_num)) {
        num_buf = (char *)malloc(nlen + 1);
        if (num_buf == nullptr) {
            parse_error(p, start_line, "out of memory");
            return false;
        }
    }
    memcpy(num_buf, p->src + start_pos, nlen);
    num_buf[nlen] = '\0';
    errno = 0;
    double val = strtod(num_buf, nullptr);
    if (num_buf != stack_num) {
        free(num_buf);
    }

    tok->kind = TOK_NUM;
    tok->pos = start_pos;
    tok->end_pos = p->pos;
    tok->line = start_line;
    tok->num = val;
    tok->str = nullptr;
    tok->str_len = 0;
    return true;
}

static void next_token(cawk_parser_t *p) {
    cawk_tok_t tok = {.kind = TOK_EOF, .pos = p->pos, .end_pos = p->pos, .line = p->line};

    while (p->pos < p->len) {
        unsigned char c = (unsigned char)p->src[p->pos];

        // Horizontal whitespace
        if (c == ' ' || c == '\t' || c == '\v' || c == '\f' || c == '\r') {
            p->pos++;
            continue;
        }

        // Line continuation: backslash followed immediately by \n or \r\n
        if (c == '\\') {
            if (p->pos + 1 < p->len && p->src[p->pos + 1] == '\n') {
                p->pos += 2;
                p->line++;
                continue;
            }
            if (p->pos + 2 < p->len && p->src[p->pos + 1] == '\r' && p->src[p->pos + 2] == '\n') {
                p->pos += 3;
                p->line++;
                continue;
            }
            tok.kind = TOK_ERROR;
            tok.pos = p->pos;
            tok.end_pos = p->pos + 1;
            tok.line = p->line;
            parse_error(p, p->line, "unexpected backslash");
            p->cur = tok;
            return;
        }

        // Comment: '#' to end of line (leave '\n' for statement termination)
        if (c == '#') {
            while (p->pos < p->len && p->src[p->pos] != '\n') {
                p->pos++;
            }
            continue;
        }

        // Newline
        if (c == '\n') {
            tok.kind = TOK_NL;
            tok.pos = p->pos;
            tok.line = p->line;
            p->pos++;
            p->line++;
            tok.end_pos = p->pos;
            p->cur = tok;
            return;
        }

        // String literal
        if (c == '"') {
            if (!scan_string_literal(p, &tok)) {
                tok.kind = TOK_ERROR;
            }
            p->cur = tok;
            return;
        }

        // Number literal
        if (is_digit_ch(c) ||
            (c == '.' && p->pos + 1 < p->len && is_digit_ch((unsigned char)p->src[p->pos + 1]))) {
            if (!scan_number_literal(p, &tok)) {
                tok.kind = TOK_ERROR;
            }
            p->cur = tok;
            return;
        }

        // Identifier or keyword
        if (is_ident_start(c)) {
            size_t start = p->pos;
            uint32_t start_line = p->line;
            p->pos++;
            while (p->pos < p->len && is_ident_cont((unsigned char)p->src[p->pos])) {
                p->pos++;
            }
            size_t id_len = p->pos - start;
            tok.kind = classify_keyword(p->src + start, id_len);
            tok.pos = start;
            tok.end_pos = p->pos;
            tok.line = start_line;
            tok.str = p->src + start;
            tok.str_len = (uint32_t)id_len;
            p->cur = tok;
            return;
        }

        // Operators and punctuation
        size_t start = p->pos;
        uint32_t start_line = p->line;
        unsigned char n = (p->pos + 1 < p->len) ? (unsigned char)p->src[p->pos + 1] : 0;
        p->pos++;

        switch (c) {
        case '+':
            if (n == '+') { p->pos++; tok.kind = TOK_INC; }
            else if (n == '=') { p->pos++; tok.kind = TOK_ADD_ASSIGN; }
            else { tok.kind = TOK_PLUS; }
            break;
        case '-':
            if (n == '-') { p->pos++; tok.kind = TOK_DEC; }
            else if (n == '=') { p->pos++; tok.kind = TOK_SUB_ASSIGN; }
            else { tok.kind = TOK_MINUS; }
            break;
        case '*':
            if (n == '*') {
                p->pos++;
                if (p->pos < p->len && p->src[p->pos] == '=') {
                    p->pos++;
                    tok.kind = TOK_POW_ASSIGN;
                } else {
                    tok.kind = TOK_CARET;
                }
            } else if (n == '=') {
                p->pos++;
                tok.kind = TOK_MUL_ASSIGN;
            } else {
                tok.kind = TOK_STAR;
            }
            break;
        case '/':
            if (n == '=') { p->pos++; tok.kind = TOK_DIV_ASSIGN; }
            else { tok.kind = TOK_SLASH; }
            break;
        case '%':
            if (n == '=') { p->pos++; tok.kind = TOK_MOD_ASSIGN; }
            else { tok.kind = TOK_PERCENT; }
            break;
        case '^':
            if (n == '=') { p->pos++; tok.kind = TOK_POW_ASSIGN; }
            else { tok.kind = TOK_CARET; }
            break;
        case '=':
            if (n == '=') { p->pos++; tok.kind = TOK_EQ; }
            else { tok.kind = TOK_ASSIGN; }
            break;
        case '!':
            if (n == '=') { p->pos++; tok.kind = TOK_NE; }
            else if (n == '~') { p->pos++; tok.kind = TOK_NMATCH; }
            else { tok.kind = TOK_NOT; }
            break;
        case '<':
            if (n == '=') { p->pos++; tok.kind = TOK_LE; }
            else { tok.kind = TOK_LT; }
            break;
        case '>':
            if (n == '=') { p->pos++; tok.kind = TOK_GE; }
            else if (n == '>') { p->pos++; tok.kind = TOK_APPEND; }
            else { tok.kind = TOK_GT; }
            break;
        case '&':
            if (n == '&') { p->pos++; tok.kind = TOK_AND; }
            else {
                tok.kind = TOK_ERROR;
                parse_error(p, start_line, "unexpected '&' (did you mean '&&'?)");
            }
            break;
        case '|':
            if (n == '|') { p->pos++; tok.kind = TOK_OR; }
            else { tok.kind = TOK_PIPE; }
            break;
        case '~': tok.kind = TOK_MATCH; break;
        case '?': tok.kind = TOK_QUESTION; break;
        case ':': tok.kind = TOK_COLON; break;
        case ',': tok.kind = TOK_COMMA; break;
        case ';': tok.kind = TOK_SEMI; break;
        case '(': tok.kind = TOK_LPAREN; break;
        case ')': tok.kind = TOK_RPAREN; break;
        case '[': tok.kind = TOK_LBRACKET; break;
        case ']': tok.kind = TOK_RBRACKET; break;
        case '{': tok.kind = TOK_LBRACE; break;
        case '}': tok.kind = TOK_RBRACE; break;
        case '$': tok.kind = TOK_DOLLAR; break;
        default:
            tok.kind = TOK_ERROR;
            parse_error(p, start_line, "unexpected character 0x%02x", (unsigned)c);
            break;
        }

        tok.pos = start;
        tok.end_pos = p->pos;
        tok.line = start_line;
        p->cur = tok;
        return;
    }

    tok.kind = TOK_EOF;
    tok.pos = p->pos;
    tok.end_pos = p->pos;
    tok.line = p->line;
    p->cur = tok;
}

// Context-sensitive regex literal scanner invoked when '/' or '/=' appears at primary start.
static cawk_expr_t *scan_regex_literal(cawk_parser_t *p) {
    size_t slash_pos = p->cur.pos;
    uint32_t start_line = p->cur.line;
    p->pos = slash_pos + 1;
    p->line = start_line;

    char inline_buf[128];
    char *buf = inline_buf;
    size_t blen = 0;
    size_t bcap = sizeof(inline_buf);

    bool in_bracket = false;
    bool bracket_first = false;
    bool bracket_negated = false;

    while (p->pos < p->len) {
        unsigned char c = (unsigned char)p->src[p->pos];

        if (c == '\n') {
            if (buf != inline_buf) {
                free(buf);
            }
            parse_error(p, start_line, "non-terminated regular expression");
            return nullptr;
        }

        if (c == '/') {
            if (in_bracket) {
                if (buf != inline_buf) {
                    free(buf);
                }
                parse_error(p, start_line, "nonterminated character class");
                return nullptr;
            }
            p->pos++;
            char *pat = cawk_arena_strndup(p->arena, buf, blen);
            if (buf != inline_buf) {
                free(buf);
            }
            if (pat == nullptr) {
                parse_error(p, start_line, "out of memory");
                return nullptr;
            }
            cawk_expr_t *e = (cawk_expr_t *)cawk_arena_alloc(p->arena, sizeof(cawk_expr_t));
            if (e == nullptr) {
                parse_error(p, start_line, "out of memory");
                return nullptr;
            }
            memset(e, 0, sizeof(*e));
            e->kind = CAWK_EXPR_REGEX;
            e->u.str.ptr = pat;
            e->u.str.len = (uint32_t)blen;
            next_token(p);
            return e;
        }

        if (c == '\\') {
            p->pos++;
            if (p->pos >= p->len) {
                if (buf != inline_buf) {
                    free(buf);
                }
                parse_error(p, start_line, "non-terminated regular expression");
                return nullptr;
            }
            unsigned char esc = (unsigned char)p->src[p->pos++];
            if (esc == '\n') {
                p->line++;
                continue;
            }
            if (esc == '\r' && p->pos < p->len && p->src[p->pos] == '\n') {
                p->pos++;
                p->line++;
                continue;
            }
            if (in_bracket) {
                bracket_first = false;
                bracket_negated = false;
            }

            // Only unescape '\/' (regex delimiter); preserve all other escapes
            // (\52, \x2a, \n, \t, \., \\, etc.) verbatim so regex.c decodes them
            // identically for both regex literals and dynamic regex strings.
            if (esc == '/') {
                if (!tmp_buf_push(&buf, &blen, &bcap, inline_buf, sizeof(inline_buf), '/')) {
                    if (buf != inline_buf) {
                        free(buf);
                    }
                    parse_error(p, start_line, "out of memory");
                    return nullptr;
                }
            } else {
                if (!tmp_buf_push(&buf, &blen, &bcap, inline_buf, sizeof(inline_buf), '\\') ||
                    !tmp_buf_push(&buf, &blen, &bcap, inline_buf, sizeof(inline_buf), (char)esc)) {
                    if (buf != inline_buf) {
                        free(buf);
                    }
                    parse_error(p, start_line, "out of memory");
                    return nullptr;
                }
            }
            continue;
        }

        if (!in_bracket) {
            if (c == '[') {
                in_bracket = true;
                bracket_first = true;
                bracket_negated = false;
            }
            p->pos++;
            if (!tmp_buf_push(&buf, &blen, &bcap, inline_buf, sizeof(inline_buf), (char)c)) {
                if (buf != inline_buf) {
                    free(buf);
                }
                parse_error(p, start_line, "out of memory");
                return nullptr;
            }
        } else {
            // Inside [...] character class
            if (c == '^' && bracket_first && !bracket_negated) {
                bracket_negated = true;
                p->pos++;
                if (!tmp_buf_push(&buf, &blen, &bcap, inline_buf, sizeof(inline_buf), '^')) {
                    if (buf != inline_buf) {
                        free(buf);
                    }
                    parse_error(p, start_line, "out of memory");
                    return nullptr;
                }
                continue;
            }

            // POSIX character class [:...:], collating symbol [. ... .], equiv class [=...=]
            if (c == '[' && p->pos + 1 < p->len) {
                char delim = p->src[p->pos + 1];
                if (delim == ':' || delim == '.' || delim == '=') {
                    bracket_first = false;
                    bracket_negated = false;
                    if (!tmp_buf_push(&buf, &blen, &bcap, inline_buf, sizeof(inline_buf), '[') ||
                        !tmp_buf_push(&buf, &blen, &bcap, inline_buf, sizeof(inline_buf), delim)) {
                        if (buf != inline_buf) {
                            free(buf);
                        }
                        parse_error(p, start_line, "out of memory");
                        return nullptr;
                    }
                    p->pos += 2;
                    bool closed = false;
                    while (p->pos < p->len) {
                        unsigned char ic = (unsigned char)p->src[p->pos];
                        if (ic == '\n') {
                            break;
                        }
                        if (ic == (unsigned char)delim && p->pos + 1 < p->len &&
                            p->src[p->pos + 1] == ']') {
                            if (!tmp_buf_push(&buf, &blen, &bcap, inline_buf, sizeof(inline_buf),
                                              delim) ||
                                !tmp_buf_push(&buf, &blen, &bcap, inline_buf, sizeof(inline_buf),
                                              ']')) {
                                if (buf != inline_buf) {
                                    free(buf);
                                }
                                parse_error(p, start_line, "out of memory");
                                return nullptr;
                            }
                            p->pos += 2;
                            closed = true;
                            break;
                        }
                        if (!tmp_buf_push(&buf, &blen, &bcap, inline_buf, sizeof(inline_buf),
                                          (char)ic)) {
                            if (buf != inline_buf) {
                                free(buf);
                            }
                            parse_error(p, start_line, "out of memory");
                            return nullptr;
                        }
                        p->pos++;
                    }
                    if (!closed) {
                        if (buf != inline_buf) {
                            free(buf);
                        }
                        parse_error(p, start_line, "nonterminated character class");
                        return nullptr;
                    }
                    continue;
                }
            }

            if (c == ']' && !bracket_first) {
                in_bracket = false;
            } else {
                bracket_first = false;
                bracket_negated = false;
            }

            p->pos++;
            if (!tmp_buf_push(&buf, &blen, &bcap, inline_buf, sizeof(inline_buf), (char)c)) {
                if (buf != inline_buf) {
                    free(buf);
                }
                parse_error(p, start_line, "out of memory");
                return nullptr;
            }
        }
    }

    if (buf != inline_buf) {
        free(buf);
    }
    parse_error(p, start_line, in_bracket ? "nonterminated character class" : "non-terminated regular expression");
    return nullptr;
}

static inline void skip_newlines(cawk_parser_t *p) {
    while (p->cur.kind == TOK_NL) {
        next_token(p);
    }
}

static inline bool expect_tok(cawk_parser_t *p, cawk_tok_kind_t k, const char *what) {
    if (p->cur.kind != k) {
        parse_error(p, p->cur.line, "expected %s", what);
        return false;
    }
    next_token(p);
    return true;
}

static inline cawk_expr_t *alloc_expr(cawk_parser_t *p, cawk_expr_kind_t kind) {
    cawk_expr_t *e = (cawk_expr_t *)cawk_arena_alloc(p->arena, sizeof(cawk_expr_t));
    if (e == nullptr) {
        parse_error(p, p->cur.line, "out of memory");
        return nullptr;
    }
    memset(e, 0, sizeof(*e));
    e->kind = kind;
    return e;
}

static inline cawk_stmt_t *alloc_stmt(cawk_parser_t *p, cawk_stmt_kind_t kind) {
    cawk_stmt_t *s = (cawk_stmt_t *)cawk_arena_alloc(p->arena, sizeof(cawk_stmt_t));
    if (s == nullptr) {
        parse_error(p, p->cur.line, "out of memory");
        return nullptr;
    }
    memset(s, 0, sizeof(*s));
    s->kind = kind;
    return s;
}

static inline bool is_lvalue(const cawk_expr_t *e) {
    return e != nullptr && !e->paren &&
           (e->kind == CAWK_EXPR_VAR || e->kind == CAWK_EXPR_FIELD ||
            e->kind == CAWK_EXPR_ARR_ELEM);
}

static inline bool is_assign_tok(cawk_tok_kind_t k, cawk_op_t *out_op, bool *out_compound) {
    switch (k) {
    case TOK_ASSIGN:     *out_op = CAWK_OP_ADD; *out_compound = false; return true;
    case TOK_ADD_ASSIGN: *out_op = CAWK_OP_ADD; *out_compound = true;  return true;
    case TOK_SUB_ASSIGN: *out_op = CAWK_OP_SUB; *out_compound = true;  return true;
    case TOK_MUL_ASSIGN: *out_op = CAWK_OP_MUL; *out_compound = true;  return true;
    case TOK_DIV_ASSIGN: *out_op = CAWK_OP_DIV; *out_compound = true;  return true;
    case TOK_MOD_ASSIGN: *out_op = CAWK_OP_MOD; *out_compound = true;  return true;
    case TOK_POW_ASSIGN: *out_op = CAWK_OP_POW; *out_compound = true;  return true;
    default: return false;
    }
}

static inline bool is_stmt_term(cawk_tok_kind_t k) {
    return k == TOK_SEMI || k == TOK_NL || k == TOK_RBRACE || k == TOK_EOF;
}

static inline bool can_start_concat(cawk_tok_kind_t k) {
    switch (k) {
    case TOK_NUM:
    case TOK_STR:
    case TOK_IDENT:
    case TOK_LPAREN:
    case TOK_DOLLAR:
    case TOK_NOT:
    case TOK_INC:
    case TOK_DEC:
    case TOK_GETLINE:
        return true;
    default:
        return false;
    }
}

// Operator precedence levels (POSIX AWK)
enum : int {
    PREC_ASSIGN = 1,
    PREC_TERNARY = 2,
    PREC_OR = 3,
    PREC_AND = 4,
    PREC_IN = 5,
    PREC_MATCH = 6,
    PREC_REL = 7,
    PREC_PIPE_GETLINE = 8,
    PREC_CONCAT = 9,
    PREC_ADD = 10,
    PREC_MUL = 11,
    PREC_POW = 13,
};

static cawk_expr_t *parse_expr(cawk_parser_t *p, bool in_print);
static cawk_expr_t *parse_expr_climb(cawk_parser_t *p, cawk_expr_t *lhs, int min_prec,
                                     bool in_print);
static cawk_expr_t *parse_unary(cawk_parser_t *p);
static cawk_expr_t *parse_field_arg(cawk_parser_t *p);
static cawk_stmt_t *parse_stmt(cawk_parser_t *p);
static cawk_stmt_t *parse_block(cawk_parser_t *p);

static bool enter_depth(cawk_parser_t *p) {
    if (p->depth >= CAWK_MAX_PARSE_DEPTH) {
        parse_error(p, p->cur.line, "nesting depth limit exceeded");
        return false;
    }
    p->depth++;
    return true;
}

static inline void leave_depth(cawk_parser_t *p) {
    if (p->depth > 0) {
        p->depth--;
    }
}

static cawk_expr_t **copy_expr_vec(cawk_parser_t *p, const cawk_ptr_vec_t *v) {
    if (v->len == 0) {
        return nullptr;
    }
    cawk_expr_t **arr =
        (cawk_expr_t **)cawk_arena_alloc(p->arena, (size_t)v->len * sizeof(cawk_expr_t *));
    if (arr == nullptr) {
        parse_error(p, p->cur.line, "out of memory");
        return nullptr;
    }
    memcpy(arr, v->data, (size_t)v->len * sizeof(cawk_expr_t *));
    return arr;
}

static cawk_stmt_t **copy_stmt_vec(cawk_parser_t *p, const cawk_ptr_vec_t *v) {
    if (v->len == 0) {
        return nullptr;
    }
    cawk_stmt_t **arr =
        (cawk_stmt_t **)cawk_arena_alloc(p->arena, (size_t)v->len * sizeof(cawk_stmt_t *));
    if (arr == nullptr) {
        parse_error(p, p->cur.line, "out of memory");
        return nullptr;
    }
    memcpy(arr, v->data, (size_t)v->len * sizeof(cawk_stmt_t *));
    return arr;
}

// Parse `[k1, k2, ...]` after consuming array name (cur must be TOK_LBRACKET).
static bool parse_subscript_keys(cawk_parser_t *p, cawk_expr_t ***out_keys, uint32_t *out_count) {
    if (!expect_tok(p, TOK_LBRACKET, "'['")) {
        return false;
    }
    cawk_ptr_vec_t keys;
    ptr_vec_init(&keys);

    for (;;) {
        cawk_expr_t *k = parse_expr(p, false);
        if (k == nullptr) {
            ptr_vec_destroy(&keys);
            return false;
        }
        if (!ptr_vec_push(&keys, k)) {
            ptr_vec_destroy(&keys);
            parse_error(p, p->cur.line, "out of memory");
            return false;
        }
        if (p->cur.kind == TOK_COMMA) {
            next_token(p);
            skip_newlines(p);
            continue;
        }
        break;
    }

    if (!expect_tok(p, TOK_RBRACKET, "']'")) {
        ptr_vec_destroy(&keys);
        return false;
    }

    cawk_expr_t **arena_keys = copy_expr_vec(p, &keys);
    uint32_t cnt = keys.len;
    ptr_vec_destroy(&keys);
    if (arena_keys == nullptr) {
        return false;
    }
    *out_keys = arena_keys;
    *out_count = cnt;
    return true;
}

// Parse optional lvalue target after `getline` (var, arr[idx], or $field).
static cawk_expr_t *parse_getline_target(cawk_parser_t *p) {
    if (p->cur.kind == TOK_DOLLAR) {
        next_token(p);
        cawk_expr_t *idx = parse_field_arg(p);
        if (idx == nullptr) {
            return nullptr;
        }
        cawk_expr_t *f = alloc_expr(p, CAWK_EXPR_FIELD);
        if (f == nullptr) {
            return nullptr;
        }
        f->u.field.idx = idx;
        return f;
    }

    if (p->cur.kind == TOK_IDENT) {
        // `length` without parens is a builtin call, not a variable target.
        if (p->cur.str_len == 6 && memcmp(p->cur.str, "length", 6) == 0) {
            return nullptr;
        }
        cawk_lexer_state_t saved = save_state(p);
        const char *name = p->cur.str;
        uint32_t name_len = p->cur.str_len;
        size_t name_end = p->cur.end_pos;
        next_token(p);

        // If followed by `(` as a function call, this is NOT a getline target lvalue.
        if (p->cur.kind == TOK_LPAREN &&
            (p->cur.pos == name_end || is_builtin_func(name, name_len))) {
            restore_state(p, saved);
            return nullptr;
        }

        const char *arena_name = cawk_arena_strndup(p->arena, name, name_len);
        if (arena_name == nullptr) {
            parse_error(p, p->cur.line, "out of memory");
            return nullptr;
        }

        if (p->cur.kind == TOK_LBRACKET) {
            cawk_expr_t **keys = nullptr;
            uint32_t key_count = 0;
            if (!parse_subscript_keys(p, &keys, &key_count)) {
                return nullptr;
            }
            cawk_expr_t *ae = alloc_expr(p, CAWK_EXPR_ARR_ELEM);
            if (ae == nullptr) {
                return nullptr;
            }
            ae->u.arr_elem.arr = arena_name;
            ae->u.arr_elem.arr_len = name_len;
            ae->u.arr_elem.keys = keys;
            ae->u.arr_elem.key_count = key_count;
            return ae;
        }

        cawk_expr_t *v = alloc_expr(p, CAWK_EXPR_VAR);
        if (v == nullptr) {
            return nullptr;
        }
        v->u.var.name = arena_name;
        v->u.var.len = name_len;
        return v;
    }

    return nullptr;
}

static cawk_expr_t *parse_primary(cawk_parser_t *p) {
    if (!enter_depth(p)) {
        return nullptr;
    }
    cawk_expr_t *res = nullptr;

    switch (p->cur.kind) {
    case TOK_NUM: {
        res = alloc_expr(p, CAWK_EXPR_NUM);
        if (res != nullptr) {
            res->u.num = p->cur.num;
            next_token(p);
        }
        break;
    }

    case TOK_STR: {
        res = alloc_expr(p, CAWK_EXPR_STR);
        if (res != nullptr) {
            res->u.str.ptr = p->cur.str;
            res->u.str.len = p->cur.str_len;
            next_token(p);
        }
        break;
    }

    case TOK_SLASH:
    case TOK_DIV_ASSIGN: {
        res = scan_regex_literal(p);
        break;
    }

    case TOK_IDENT: {
        const char *name = p->cur.str;
        uint32_t name_len = p->cur.str_len;
        size_t name_end = p->cur.end_pos;
        const char *arena_name = cawk_arena_strndup(p->arena, name, name_len);
        if (arena_name == nullptr) {
            parse_error(p, p->cur.line, "out of memory");
            break;
        }
        next_token(p);

        // Function call: user funcs forbid whitespace before '('; builtins allow it.
        if (p->cur.kind == TOK_LPAREN &&
            (p->cur.pos == name_end || is_builtin_func(name, name_len))) {
            next_token(p); // consume '('
            cawk_ptr_vec_t args;
            ptr_vec_init(&args);
            if (p->cur.kind != TOK_RPAREN) {
                for (;;) {
                    cawk_expr_t *arg = parse_expr(p, false);
                    if (arg == nullptr) {
                        ptr_vec_destroy(&args);
                        leave_depth(p);
                        return nullptr;
                    }
                    if (!ptr_vec_push(&args, arg)) {
                        ptr_vec_destroy(&args);
                        parse_error(p, p->cur.line, "out of memory");
                        leave_depth(p);
                        return nullptr;
                    }
                    if (p->cur.kind == TOK_COMMA) {
                        next_token(p);
                        skip_newlines(p);
                        continue;
                    }
                    break;
                }
            }
            if (!expect_tok(p, TOK_RPAREN, "')'")) {
                ptr_vec_destroy(&args);
                break;
            }
            cawk_expr_t **arena_args = copy_expr_vec(p, &args);
            uint32_t arg_count = args.len;
            ptr_vec_destroy(&args);
            if (arg_count > 0 && arena_args == nullptr) {
                break;
            }
            res = alloc_expr(p, CAWK_EXPR_CALL);
            if (res != nullptr) {
                res->u.call.name = arena_name;
                res->u.call.len = name_len;
                res->u.call.args = arena_args;
                res->u.call.arg_count = arg_count;
            }
            break;
        }

        // Bare `length` without parentheses is a 0-arg call to length().
        if (name_len == 6 && memcmp(name, "length", 6) == 0 && p->cur.kind != TOK_LBRACKET) {
            res = alloc_expr(p, CAWK_EXPR_CALL);
            if (res != nullptr) {
                res->u.call.name = arena_name;
                res->u.call.len = name_len;
                res->u.call.args = nullptr;
                res->u.call.arg_count = 0;
            }
            break;
        }

        // Array subscript: arr[k1, k2, ...]
        if (p->cur.kind == TOK_LBRACKET) {
            cawk_expr_t **keys = nullptr;
            uint32_t key_count = 0;
            if (!parse_subscript_keys(p, &keys, &key_count)) {
                break;
            }
            res = alloc_expr(p, CAWK_EXPR_ARR_ELEM);
            if (res != nullptr) {
                res->u.arr_elem.arr = arena_name;
                res->u.arr_elem.arr_len = name_len;
                res->u.arr_elem.keys = keys;
                res->u.arr_elem.key_count = key_count;
            }
            break;
        }

        // Plain scalar variable
        res = alloc_expr(p, CAWK_EXPR_VAR);
        if (res != nullptr) {
            res->u.var.name = arena_name;
            res->u.var.len = name_len;
        }
        break;
    }

    case TOK_LPAREN: {
        next_token(p); // consume '('
        cawk_expr_t *first = parse_expr(p, false);
        if (first == nullptr) {
            break;
        }
        if (p->cur.kind == TOK_COMMA) {
            // Multi-dim membership: (e1, e2, ...) in arr
            cawk_ptr_vec_t keys;
            ptr_vec_init(&keys);
            if (!ptr_vec_push(&keys, first)) {
                ptr_vec_destroy(&keys);
                parse_error(p, p->cur.line, "out of memory");
                break;
            }
            while (p->cur.kind == TOK_COMMA) {
                next_token(p);
                skip_newlines(p);
                cawk_expr_t *k = parse_expr(p, false);
                if (k == nullptr) {
                    ptr_vec_destroy(&keys);
                    leave_depth(p);
                    return nullptr;
                }
                if (!ptr_vec_push(&keys, k)) {
                    ptr_vec_destroy(&keys);
                    parse_error(p, p->cur.line, "out of memory");
                    leave_depth(p);
                    return nullptr;
                }
            }
            if (!expect_tok(p, TOK_RPAREN, "')'")) {
                ptr_vec_destroy(&keys);
                break;
            }
            if (!expect_tok(p, TOK_IN, "'in' after parenthesized expression list")) {
                ptr_vec_destroy(&keys);
                break;
            }
            if (p->cur.kind != TOK_IDENT) {
                ptr_vec_destroy(&keys);
                parse_error(p, p->cur.line, "expected array name after 'in'");
                break;
            }
            const char *arr_name = cawk_arena_strndup(p->arena, p->cur.str, p->cur.str_len);
            uint32_t arr_len = p->cur.str_len;
            next_token(p);
            cawk_expr_t **arena_keys = copy_expr_vec(p, &keys);
            uint32_t key_count = keys.len;
            ptr_vec_destroy(&keys);
            if (arr_name == nullptr || arena_keys == nullptr) {
                parse_error(p, p->cur.line, "out of memory");
                break;
            }
            res = alloc_expr(p, CAWK_EXPR_IN);
            if (res != nullptr) {
                res->u.arr_elem.arr = arr_name;
                res->u.arr_elem.arr_len = arr_len;
                res->u.arr_elem.keys = arena_keys;
                res->u.arr_elem.key_count = key_count;
            }
            break;
        }
        if (!expect_tok(p, TOK_RPAREN, "')'")) {
            break;
        }
        first->paren = true;
        res = first;
        break;
    }

    case TOK_GETLINE: {
        next_token(p); // consume 'getline'
        cawk_expr_t *target = parse_getline_target(p);
        if (p->has_err) {
            break;
        }
        cawk_expr_t *source = nullptr;
        cawk_redir_t redir = CAWK_REDIR_NONE;
        if (p->cur.kind == TOK_LT) {
            next_token(p);
            cawk_expr_t *src_first = parse_unary(p);
            if (src_first == nullptr) {
                break;
            }
            source = parse_expr_climb(p, src_first, PREC_CONCAT, false);
            if (source == nullptr) {
                break;
            }
            redir = CAWK_REDIR_INFILE;
        }
        res = alloc_expr(p, CAWK_EXPR_GETLINE);
        if (res != nullptr) {
            res->u.getline.target = target;
            res->u.getline.source = source;
            res->u.getline.redir = redir;
        }
        break;
    }

    default:
        parse_error(p, p->cur.line, "unexpected token; illegal statement or expected expression");
        break;
    }

    leave_depth(p);
    return res;
}

static cawk_expr_t *parse_field_arg(cawk_parser_t *p) {
    if (!enter_depth(p)) {
        return nullptr;
    }
    cawk_expr_t *res = nullptr;

    if (p->cur.kind == TOK_DOLLAR) {
        next_token(p);
        cawk_expr_t *inner = parse_field_arg(p);
        if (inner != nullptr) {
            res = alloc_expr(p, CAWK_EXPR_FIELD);
            if (res != nullptr) {
                res->u.field.idx = inner;
            }
        }
    } else if (p->cur.kind == TOK_INC || p->cur.kind == TOK_DEC) {
        bool is_inc = (p->cur.kind == TOK_INC);
        uint32_t op_line = p->cur.line;
        next_token(p);
        cawk_expr_t *target = parse_field_arg(p);
        if (target != nullptr) {
            if (!is_lvalue(target)) {
                parse_error(p, op_line, "operand of '%s' must be an lvalue",
                            is_inc ? "++" : "--");
            } else {
                res = alloc_expr(p, CAWK_EXPR_INCDEC);
                if (res != nullptr) {
                    res->u.incdec.target = target;
                    res->u.incdec.is_inc = is_inc;
                    res->u.incdec.is_post = false;
                }
            }
        }
    } else if (p->cur.kind == TOK_PLUS || p->cur.kind == TOK_MINUS || p->cur.kind == TOK_NOT) {
        cawk_op_t op = (p->cur.kind == TOK_PLUS)  ? CAWK_OP_POS
                       : (p->cur.kind == TOK_MINUS) ? CAWK_OP_NEG
                                                    : CAWK_OP_NOT;
        next_token(p);
        cawk_expr_t *arg = parse_field_arg(p);
        if (arg != nullptr) {
            res = alloc_expr(p, CAWK_EXPR_UNOP);
            if (res != nullptr) {
                res->u.unop.op = op;
                res->u.unop.arg = arg;
            }
        }
    } else {
        res = parse_primary(p);
        // POSIX/onetrueawk grammar: $f[1]++ parses as $(f[1]++), whereas $f++ parses as ($f)++.
        if (res != nullptr && res->kind == CAWK_EXPR_ARR_ELEM &&
            (p->cur.kind == TOK_INC || p->cur.kind == TOK_DEC)) {
            bool is_inc = (p->cur.kind == TOK_INC);
            next_token(p);
            cawk_expr_t *inc = alloc_expr(p, CAWK_EXPR_INCDEC);
            if (inc == nullptr) {
                leave_depth(p);
                return nullptr;
            }
            inc->u.incdec.target = res;
            inc->u.incdec.is_inc = is_inc;
            inc->u.incdec.is_post = true;
            res = inc;
        }
    }

    leave_depth(p);
    return res;
}

static cawk_expr_t *parse_lvalue_base(cawk_parser_t *p) {
    if (p->cur.kind == TOK_DOLLAR) {
        next_token(p);
        cawk_expr_t *idx = parse_field_arg(p);
        if (idx == nullptr) {
            return nullptr;
        }
        cawk_expr_t *f = alloc_expr(p, CAWK_EXPR_FIELD);
        if (f == nullptr) {
            return nullptr;
        }
        f->u.field.idx = idx;
        return f;
    }
    return parse_primary(p);
}

static cawk_expr_t *parse_postfix(cawk_parser_t *p) {
    cawk_expr_t *e = parse_lvalue_base(p);
    if (e == nullptr) {
        return nullptr;
    }
    if ((p->cur.kind == TOK_INC || p->cur.kind == TOK_DEC) && is_lvalue(e)) {
        bool is_inc = (p->cur.kind == TOK_INC);
        next_token(p);
        cawk_expr_t *inc = alloc_expr(p, CAWK_EXPR_INCDEC);
        if (inc == nullptr) {
            return nullptr;
        }
        inc->u.incdec.target = e;
        inc->u.incdec.is_inc = is_inc;
        inc->u.incdec.is_post = true;
        return inc;
    }
    return e;
}

static cawk_expr_t *parse_prefix(cawk_parser_t *p) {
    if (p->cur.kind == TOK_INC || p->cur.kind == TOK_DEC) {
        bool is_inc = (p->cur.kind == TOK_INC);
        uint32_t op_line = p->cur.line;
        next_token(p);
        cawk_expr_t *target = parse_lvalue_base(p);
        if (target == nullptr) {
            return nullptr;
        }
        if (!is_lvalue(target)) {
            parse_error(p, op_line, "operand of '%s' must be an lvalue", is_inc ? "++" : "--");
            return nullptr;
        }
        cawk_expr_t *inc = alloc_expr(p, CAWK_EXPR_INCDEC);
        if (inc == nullptr) {
            return nullptr;
        }
        inc->u.incdec.target = target;
        inc->u.incdec.is_inc = is_inc;
        inc->u.incdec.is_post = false;
        return inc;
    }
    return parse_postfix(p);
}

static cawk_expr_t *parse_pow(cawk_parser_t *p) {
    cawk_expr_t *lhs = parse_prefix(p);
    if (lhs == nullptr) {
        return nullptr;
    }
    if (p->cur.kind == TOK_CARET) {
        next_token(p);
        // RHS of '^' parses at unary level so 2^-3 == 0.125 and 2^3^2 == 512.
        cawk_expr_t *rhs = parse_unary(p);
        if (rhs == nullptr) {
            return nullptr;
        }
        cawk_expr_t *b = alloc_expr(p, CAWK_EXPR_BINOP);
        if (b == nullptr) {
            return nullptr;
        }
        b->u.binop.op = CAWK_OP_POW;
        b->u.binop.lhs = lhs;
        b->u.binop.rhs = rhs;
        return b;
    }
    return lhs;
}

static cawk_expr_t *parse_unary(cawk_parser_t *p) {
    if (!enter_depth(p)) {
        return nullptr;
    }
    cawk_expr_t *res = nullptr;

    if (p->cur.kind == TOK_PLUS || p->cur.kind == TOK_MINUS || p->cur.kind == TOK_NOT) {
        cawk_op_t op = (p->cur.kind == TOK_PLUS)  ? CAWK_OP_POS
                       : (p->cur.kind == TOK_MINUS) ? CAWK_OP_NEG
                                                    : CAWK_OP_NOT;
        next_token(p);
        // Unary binds looser than '^' so -2^2 == -(2^2) == -4.
        cawk_expr_t *arg = parse_unary(p);
        if (arg != nullptr) {
            res = alloc_expr(p, CAWK_EXPR_UNOP);
            if (res != nullptr) {
                res->u.unop.op = op;
                res->u.unop.arg = arg;
            }
        }
    } else {
        res = parse_pow(p);
    }

    leave_depth(p);
    return res;
}

static int binop_info(cawk_tok_kind_t k, bool in_print, cawk_op_t *out_op) {
    switch (k) {
    case TOK_CARET:   *out_op = CAWK_OP_POW;    return PREC_POW;
    case TOK_STAR:    *out_op = CAWK_OP_MUL;    return PREC_MUL;
    case TOK_SLASH:   *out_op = CAWK_OP_DIV;    return PREC_MUL;
    case TOK_PERCENT: *out_op = CAWK_OP_MOD;    return PREC_MUL;
    case TOK_PLUS:    *out_op = CAWK_OP_ADD;    return PREC_ADD;
    case TOK_MINUS:   *out_op = CAWK_OP_SUB;    return PREC_ADD;
    case TOK_LT:      *out_op = CAWK_OP_LT;     return PREC_REL;
    case TOK_LE:      *out_op = CAWK_OP_LE;     return PREC_REL;
    case TOK_EQ:      *out_op = CAWK_OP_EQ;     return PREC_REL;
    case TOK_NE:      *out_op = CAWK_OP_NE;     return PREC_REL;
    case TOK_GE:      *out_op = CAWK_OP_GE;     return PREC_REL;
    case TOK_GT:
        if (in_print) {
            return 0;
        }
        *out_op = CAWK_OP_GT;
        return PREC_REL;
    case TOK_MATCH:   *out_op = CAWK_OP_MATCH;  return PREC_MATCH;
    case TOK_NMATCH:  *out_op = CAWK_OP_NMATCH; return PREC_MATCH;
    case TOK_AND:     *out_op = CAWK_OP_AND;    return PREC_AND;
    case TOK_OR:      *out_op = CAWK_OP_OR;     return PREC_OR;
    default:
        return 0;
    }
}

static cawk_expr_t *parse_expr_climb(cawk_parser_t *p, cawk_expr_t *lhs, int min_prec,
                                     bool in_print) {
    if (!enter_depth(p)) {
        return nullptr;
    }

    while (lhs != nullptr && !p->has_err) {
        cawk_tok_kind_t k = p->cur.kind;

        // 1. Assignment (=, +=, -=, *=, /=, %=, ^=), right-associative
        cawk_op_t assign_op = CAWK_OP_ADD;
        bool compound = false;
        if (is_assign_tok(k, &assign_op, &compound)) {
            if (PREC_ASSIGN < min_prec) {
                break;
            }
            if (!is_lvalue(lhs)) {
                parse_error(p, p->cur.line, "left-hand side of assignment is not assignable");
                lhs = nullptr;
                break;
            }
            next_token(p);
            cawk_expr_t *rhs = parse_expr(p, in_print);
            if (rhs == nullptr) {
                lhs = nullptr;
                break;
            }
            cawk_expr_t *asgn = alloc_expr(p, CAWK_EXPR_ASSIGN);
            if (asgn == nullptr) {
                lhs = nullptr;
                break;
            }
            asgn->u.assign.op = assign_op;
            asgn->u.assign.compound = compound;
            asgn->u.assign.lhs = lhs;
            asgn->u.assign.rhs = rhs;
            lhs = asgn;
            continue;
        }

        // 2. Ternary (? :), right-associative
        if (k == TOK_QUESTION) {
            if (PREC_TERNARY < min_prec) {
                break;
            }
            next_token(p);
            skip_newlines(p);
            cawk_expr_t *t_expr = parse_expr(p, in_print);
            if (t_expr == nullptr) {
                lhs = nullptr;
                break;
            }
            if (!expect_tok(p, TOK_COLON, "':' in conditional expression")) {
                lhs = nullptr;
                break;
            }
            skip_newlines(p);
            cawk_expr_t *f_expr = parse_expr(p, in_print);
            if (f_expr == nullptr) {
                lhs = nullptr;
                break;
            }
            cawk_expr_t *tern = alloc_expr(p, CAWK_EXPR_TERNARY);
            if (tern == nullptr) {
                lhs = nullptr;
                break;
            }
            tern->u.ternary.cond = lhs;
            tern->u.ternary.t = t_expr;
            tern->u.ternary.f = f_expr;
            lhs = tern;
            continue;
        }

        // 3. Array membership: expr in arr
        if (k == TOK_IN) {
            if (PREC_IN < min_prec) {
                break;
            }
            next_token(p);
            if (p->cur.kind != TOK_IDENT) {
                parse_error(p, p->cur.line, "expected array name after 'in'");
                lhs = nullptr;
                break;
            }
            const char *arr_name = cawk_arena_strndup(p->arena, p->cur.str, p->cur.str_len);
            uint32_t arr_len = p->cur.str_len;
            next_token(p);
            cawk_expr_t **keys = (cawk_expr_t **)cawk_arena_alloc(p->arena, sizeof(cawk_expr_t *));
            if (arr_name == nullptr || keys == nullptr) {
                parse_error(p, p->cur.line, "out of memory");
                lhs = nullptr;
                break;
            }
            keys[0] = lhs;
            cawk_expr_t *in_e = alloc_expr(p, CAWK_EXPR_IN);
            if (in_e == nullptr) {
                lhs = nullptr;
                break;
            }
            in_e->u.arr_elem.arr = arr_name;
            in_e->u.arr_elem.arr_len = arr_len;
            in_e->u.arr_elem.keys = keys;
            in_e->u.arr_elem.key_count = 1;
            lhs = in_e;
            continue;
        }

        // 4. Pipe input: cmd | getline [lvalue] (disabled in unparenthesized print args)
        if (k == TOK_PIPE && !in_print) {
            if (PREC_PIPE_GETLINE < min_prec) {
                break;
            }
            next_token(p);
            if (!expect_tok(p, TOK_GETLINE, "'getline' after '|'")) {
                lhs = nullptr;
                break;
            }
            cawk_expr_t *target = parse_getline_target(p);
            if (p->has_err) {
                lhs = nullptr;
                break;
            }
            cawk_expr_t *gl = alloc_expr(p, CAWK_EXPR_GETLINE);
            if (gl == nullptr) {
                lhs = nullptr;
                break;
            }
            gl->u.getline.target = target;
            gl->u.getline.source = lhs;
            gl->u.getline.redir = CAWK_REDIR_INPIPE;
            lhs = gl;
            continue;
        }

        // 5. Standard binary operators (^, *, /, %, +, -, rel, ~, !~, &&, ||)
        cawk_op_t op = CAWK_OP_ADD;
        int prec = binop_info(k, in_print, &op);
        if (prec > 0) {
            if (prec < min_prec) {
                break;
            }
            next_token(p);
            if (op == CAWK_OP_AND || op == CAWK_OP_OR) {
                skip_newlines(p);
            }
            cawk_expr_t *rhs = nullptr;
            if (op == CAWK_OP_POW) {
                // Right-associative and allows unary on RHS (e.g., (a) ^ -3)
                rhs = parse_unary(p);
            } else if ((op == CAWK_OP_MATCH || op == CAWK_OP_NMATCH) &&
                       (p->cur.kind == TOK_SLASH || p->cur.kind == TOK_DIV_ASSIGN)) {
                // Regex literal RHS of ~ / !~ does not climb into concatenation:
                // `$1 ~ /abc/ !$2` parses as `($1 ~ /abc/) (!$2)`.
                rhs = scan_regex_literal(p);
            } else {
                cawk_expr_t *rhs_base = parse_unary(p);
                if (rhs_base == nullptr) {
                    lhs = nullptr;
                    break;
                }
                // POSIX AWK idiom: assignment on RHS of relop, match, &&, or ||
                // e.g. `a == b = 1`, `cond && x = val`, `cond || x = val`
                cawk_op_t dummy_op = CAWK_OP_ADD;
                bool dummy_comp = false;
                int next_min = prec + 1;
                if ((prec == PREC_REL || prec == PREC_MATCH || op == CAWK_OP_AND ||
                     op == CAWK_OP_OR) &&
                    is_lvalue(rhs_base) && is_assign_tok(p->cur.kind, &dummy_op, &dummy_comp)) {
                    next_min = PREC_ASSIGN;
                }
                rhs = parse_expr_climb(p, rhs_base, next_min, in_print);
            }
            if (rhs == nullptr) {
                lhs = nullptr;
                break;
            }
            cawk_expr_t *bin = alloc_expr(p, CAWK_EXPR_BINOP);
            if (bin == nullptr) {
                lhs = nullptr;
                break;
            }
            bin->u.binop.op = op;
            bin->u.binop.lhs = lhs;
            bin->u.binop.rhs = rhs;
            lhs = bin;
            continue;
        }

        // 6. String concatenation (juxtaposition)
        if (can_start_concat(k)) {
            if (PREC_CONCAT < min_prec) {
                break;
            }
            cawk_expr_t *rhs_base = parse_unary(p);
            if (rhs_base == nullptr) {
                lhs = nullptr;
                break;
            }
            cawk_expr_t *rhs = parse_expr_climb(p, rhs_base, PREC_CONCAT + 1, in_print);
            if (rhs == nullptr) {
                lhs = nullptr;
                break;
            }
            cawk_expr_t *cat = alloc_expr(p, CAWK_EXPR_BINOP);
            if (cat == nullptr) {
                lhs = nullptr;
                break;
            }
            cat->u.binop.op = CAWK_OP_CONCAT;
            cat->u.binop.lhs = lhs;
            cat->u.binop.rhs = rhs;
            lhs = cat;
            continue;
        }

        break;
    }

    leave_depth(p);
    return lhs;
}

static cawk_expr_t *parse_expr(cawk_parser_t *p, bool in_print) {
    cawk_expr_t *lhs = parse_unary(p);
    if (lhs == nullptr) {
        return nullptr;
    }
    return parse_expr_climb(p, lhs, PREC_ASSIGN, in_print);
}

static bool is_print_redir_tok(cawk_tok_kind_t k) {
    return k == TOK_GT || k == TOK_APPEND || k == TOK_PIPE;
}

static bool parse_print_redir(cawk_parser_t *p, cawk_redir_t *out_redir,
                              cawk_expr_t **out_target) {
    *out_redir = CAWK_REDIR_NONE;
    *out_target = nullptr;
    if (p->cur.kind == TOK_GT) {
        *out_redir = CAWK_REDIR_TRUNC;
        next_token(p);
    } else if (p->cur.kind == TOK_APPEND) {
        *out_redir = CAWK_REDIR_APPEND;
        next_token(p);
    } else if (p->cur.kind == TOK_PIPE) {
        *out_redir = CAWK_REDIR_PIPE;
        next_token(p);
    } else {
        return true;
    }
    cawk_expr_t *target = parse_expr(p, false);
    if (target == nullptr) {
        return false;
    }
    *out_target = target;
    return true;
}

static cawk_stmt_t *parse_print_stmt(cawk_parser_t *p, bool is_printf) {
    uint32_t kw_line = p->cur.line;
    next_token(p); // consume 'print' or 'printf'

    cawk_ptr_vec_t args;
    ptr_vec_init(&args);

    bool parse_more_args = false;

    if (!is_stmt_term(p->cur.kind) && !is_print_redir_tok(p->cur.kind) &&
        p->cur.kind != TOK_RPAREN) {
        if (p->cur.kind == TOK_LPAREN) {
            next_token(p); // consume '('
            if (p->cur.kind == TOK_RPAREN) {
                parse_error(p, p->cur.line, "empty parentheses in %s statement",
                            is_printf ? "printf" : "print");
                ptr_vec_destroy(&args);
                return nullptr;
            } else {
                cawk_expr_t *e0 = parse_expr(p, false);
                if (e0 == nullptr) {
                    ptr_vec_destroy(&args);
                    return nullptr;
                }
                if (p->cur.kind == TOK_COMMA) {
                    // Either `print(a, b)` OR `print (a, b) in arr`
                    cawk_ptr_vec_t list;
                    ptr_vec_init(&list);
                    if (!ptr_vec_push(&list, e0)) {
                        ptr_vec_destroy(&list);
                        ptr_vec_destroy(&args);
                        parse_error(p, p->cur.line, "out of memory");
                        return nullptr;
                    }
                    while (p->cur.kind == TOK_COMMA) {
                        next_token(p);
                        skip_newlines(p);
                        cawk_expr_t *ei = parse_expr(p, false);
                        if (ei == nullptr) {
                            ptr_vec_destroy(&list);
                            ptr_vec_destroy(&args);
                            return nullptr;
                        }
                        if (!ptr_vec_push(&list, ei)) {
                            ptr_vec_destroy(&list);
                            ptr_vec_destroy(&args);
                            parse_error(p, p->cur.line, "out of memory");
                            return nullptr;
                        }
                    }
                    if (!expect_tok(p, TOK_RPAREN, "')'")) {
                        ptr_vec_destroy(&list);
                        ptr_vec_destroy(&args);
                        return nullptr;
                    }

                    if (p->cur.kind == TOK_IN) {
                        // `(e0, e1, ...) in arr` followed by optional operators/more print args
                        next_token(p);
                        if (p->cur.kind != TOK_IDENT) {
                            ptr_vec_destroy(&list);
                            ptr_vec_destroy(&args);
                            parse_error(p, p->cur.line, "expected array name after 'in'");
                            return nullptr;
                        }
                        const char *arr_name =
                            cawk_arena_strndup(p->arena, p->cur.str, p->cur.str_len);
                        uint32_t arr_len = p->cur.str_len;
                        next_token(p);
                        cawk_expr_t **arena_keys = copy_expr_vec(p, &list);
                        uint32_t key_count = list.len;
                        ptr_vec_destroy(&list);
                        if (arr_name == nullptr || arena_keys == nullptr) {
                            ptr_vec_destroy(&args);
                            parse_error(p, p->cur.line, "out of memory");
                            return nullptr;
                        }
                        cawk_expr_t *in_e = alloc_expr(p, CAWK_EXPR_IN);
                        if (in_e == nullptr) {
                            ptr_vec_destroy(&args);
                            return nullptr;
                        }
                        in_e->u.arr_elem.arr = arr_name;
                        in_e->u.arr_elem.arr_len = arr_len;
                        in_e->u.arr_elem.keys = arena_keys;
                        in_e->u.arr_elem.key_count = key_count;

                        cawk_expr_t *full0 = parse_expr_climb(p, in_e, PREC_TERNARY, true);
                        if (full0 == nullptr || !ptr_vec_push(&args, full0)) {
                            ptr_vec_destroy(&args);
                            return nullptr;
                        }
                        parse_more_args = true;
                    } else {
                        // Parenthesized print/printf argument list: `print(a, b)`
                        for (uint32_t i = 0; i < list.len; ++i) {
                            if (!ptr_vec_push(&args, list.data[i])) {
                                ptr_vec_destroy(&list);
                                ptr_vec_destroy(&args);
                                parse_error(p, p->cur.line, "out of memory");
                                return nullptr;
                            }
                        }
                        ptr_vec_destroy(&list);
                        parse_more_args = false;
                    }
                } else {
                    // Single expression in parens: `print(a)`, `print (a), b`, `print (a) + 1`
                    if (!expect_tok(p, TOK_RPAREN, "')'")) {
                        ptr_vec_destroy(&args);
                        return nullptr;
                    }
                    if (is_stmt_term(p->cur.kind) || is_print_redir_tok(p->cur.kind) ||
                        p->cur.kind == TOK_RPAREN) {
                        if (!ptr_vec_push(&args, e0)) {
                            ptr_vec_destroy(&args);
                            parse_error(p, p->cur.line, "out of memory");
                            return nullptr;
                        }
                    } else if (p->cur.kind == TOK_COMMA) {
                        // `print (a), b`
                        if (!ptr_vec_push(&args, e0)) {
                            ptr_vec_destroy(&args);
                            parse_error(p, p->cur.line, "out of memory");
                            return nullptr;
                        }
                        parse_more_args = true;
                    } else {
                        // `print (a) + 1, b` or `print (a) "x"` or `print (a) in arr`
                        cawk_expr_t *full0 = parse_expr_climb(p, e0, PREC_TERNARY, true);
                        if (full0 == nullptr || !ptr_vec_push(&args, full0)) {
                            ptr_vec_destroy(&args);
                            return nullptr;
                        }
                        parse_more_args = true;
                    }
                }
            }
        } else {
            // Unparenthesized first argument
            cawk_expr_t *e0 = parse_expr(p, true);
            if (e0 == nullptr) {
                ptr_vec_destroy(&args);
                return nullptr;
            }
            if (!ptr_vec_push(&args, e0)) {
                ptr_vec_destroy(&args);
                parse_error(p, p->cur.line, "out of memory");
                return nullptr;
            }
            parse_more_args = true;
        }

        if (parse_more_args) {
            while (p->cur.kind == TOK_COMMA) {
                next_token(p);
                skip_newlines(p);
                cawk_expr_t *arg = parse_expr(p, true);
                if (arg == nullptr) {
                    ptr_vec_destroy(&args);
                    return nullptr;
                }
                if (!ptr_vec_push(&args, arg)) {
                    ptr_vec_destroy(&args);
                    parse_error(p, p->cur.line, "out of memory");
                    return nullptr;
                }
            }
        }
    }

    if (is_printf && args.len == 0) {
        ptr_vec_destroy(&args);
        parse_error(p, kw_line, "printf requires a format argument");
        return nullptr;
    }

    cawk_redir_t redir = CAWK_REDIR_NONE;
    cawk_expr_t *redir_target = nullptr;
    if (!parse_print_redir(p, &redir, &redir_target)) {
        ptr_vec_destroy(&args);
        return nullptr;
    }

    cawk_expr_t **arena_args = copy_expr_vec(p, &args);
    uint32_t arg_count = args.len;
    ptr_vec_destroy(&args);
    if (arg_count > 0 && arena_args == nullptr) {
        return nullptr;
    }

    cawk_stmt_t *s = alloc_stmt(p, is_printf ? CAWK_STMT_PRINTF : CAWK_STMT_PRINT);
    if (s == nullptr) {
        return nullptr;
    }
    s->u.print.args = arena_args;
    s->u.print.arg_count = arg_count;
    s->u.print.redir = redir;
    s->u.print.redir_target = redir_target;
    return s;
}

static cawk_stmt_t *parse_delete_stmt(cawk_parser_t *p) {
    next_token(p); // consume 'delete'
    if (p->cur.kind != TOK_IDENT) {
        parse_error(p, p->cur.line, "expected array name after 'delete'");
        return nullptr;
    }
    const char *arr_name = cawk_arena_strndup(p->arena, p->cur.str, p->cur.str_len);
    uint32_t arr_len = p->cur.str_len;
    if (arr_name == nullptr) {
        parse_error(p, p->cur.line, "out of memory");
        return nullptr;
    }
    next_token(p);

    cawk_expr_t **keys = nullptr;
    uint32_t key_count = 0;
    if (p->cur.kind == TOK_LBRACKET) {
        if (!parse_subscript_keys(p, &keys, &key_count)) {
            return nullptr;
        }
    }

    cawk_stmt_t *s = alloc_stmt(p, CAWK_STMT_DELETE);
    if (s == nullptr) {
        return nullptr;
    }
    s->u.del.arr = arr_name;
    s->u.del.arr_len = arr_len;
    s->u.del.keys = keys;
    s->u.del.key_count = key_count;
    return s;
}

// Parse a simple statement (used both in `parse_stmt` and in `for (init; cond; post)`).
static cawk_stmt_t *parse_simple_stmt(cawk_parser_t *p) {
    if (p->cur.kind == TOK_PRINT) {
        return parse_print_stmt(p, false);
    }
    if (p->cur.kind == TOK_PRINTF) {
        return parse_print_stmt(p, true);
    }
    if (p->cur.kind == TOK_DELETE) {
        return parse_delete_stmt(p);
    }
    cawk_expr_t *e = parse_expr(p, false);
    if (e == nullptr) {
        return nullptr;
    }
    if (e->kind == CAWK_EXPR_STR) {
        parse_error(p, p->cur.line, "illegal statement");
        return nullptr;
    }
    cawk_stmt_t *s = alloc_stmt(p, CAWK_STMT_EXPR);
    if (s == nullptr) {
        return nullptr;
    }
    s->u.expr.expr = e;
    return s;
}

static cawk_stmt_t *parse_if_stmt(cawk_parser_t *p) {
    next_token(p); // consume 'if'
    if (!expect_tok(p, TOK_LPAREN, "'(' after 'if'")) {
        return nullptr;
    }
    cawk_expr_t *cond = parse_expr(p, false);
    if (cond == nullptr) {
        return nullptr;
    }
    if (!expect_tok(p, TOK_RPAREN, "')' after 'if' condition")) {
        return nullptr;
    }
    skip_newlines(p);
    cawk_stmt_t *then_s = parse_stmt(p);
    if (then_s == nullptr) {
        return nullptr;
    }

    cawk_stmt_t *else_s = nullptr;
    cawk_lexer_state_t saved = save_state(p);
    if (then_s->kind != CAWK_STMT_BLOCK && then_s->kind != CAWK_STMT_EMPTY &&
        p->cur.kind == TOK_SEMI) {
        next_token(p);
    }
    skip_newlines(p);
    if (p->cur.kind == TOK_ELSE) {
        next_token(p);
        skip_newlines(p);
        else_s = parse_stmt(p);
        if (else_s == nullptr) {
            return nullptr;
        }
    } else {
        restore_state(p, saved);
    }

    cawk_stmt_t *s = alloc_stmt(p, CAWK_STMT_IF);
    if (s == nullptr) {
        return nullptr;
    }
    s->u.if_s.cond = cond;
    s->u.if_s.then_s = then_s;
    s->u.if_s.else_s = else_s;
    return s;
}

static cawk_stmt_t *parse_while_stmt(cawk_parser_t *p) {
    next_token(p); // consume 'while'
    if (!expect_tok(p, TOK_LPAREN, "'(' after 'while'")) {
        return nullptr;
    }
    cawk_expr_t *cond = parse_expr(p, false);
    if (cond == nullptr) {
        return nullptr;
    }
    if (!expect_tok(p, TOK_RPAREN, "')' after 'while' condition")) {
        return nullptr;
    }
    skip_newlines(p);
    cawk_stmt_t *body = parse_stmt(p);
    if (body == nullptr) {
        return nullptr;
    }
    cawk_stmt_t *s = alloc_stmt(p, CAWK_STMT_WHILE);
    if (s == nullptr) {
        return nullptr;
    }
    s->u.loop.cond = cond;
    s->u.loop.body = body;
    return s;
}

static cawk_stmt_t *parse_do_while_stmt(cawk_parser_t *p) {
    next_token(p); // consume 'do'
    skip_newlines(p);
    cawk_stmt_t *body = parse_stmt(p);
    if (body == nullptr) {
        return nullptr;
    }
    if (body->kind != CAWK_STMT_BLOCK && body->kind != CAWK_STMT_EMPTY &&
        p->cur.kind == TOK_SEMI) {
        next_token(p);
    }
    skip_newlines(p);
    if (!expect_tok(p, TOK_WHILE, "'while' after 'do' body")) {
        return nullptr;
    }
    if (!expect_tok(p, TOK_LPAREN, "'(' after 'while'")) {
        return nullptr;
    }
    cawk_expr_t *cond = parse_expr(p, false);
    if (cond == nullptr) {
        return nullptr;
    }
    if (!expect_tok(p, TOK_RPAREN, "')' after 'while' condition")) {
        return nullptr;
    }
    cawk_stmt_t *s = alloc_stmt(p, CAWK_STMT_DO_WHILE);
    if (s == nullptr) {
        return nullptr;
    }
    s->u.loop.cond = cond;
    s->u.loop.body = body;
    return s;
}

static cawk_stmt_t *parse_for_stmt(cawk_parser_t *p) {
    next_token(p); // consume 'for'
    if (!expect_tok(p, TOK_LPAREN, "'(' after 'for'")) {
        return nullptr;
    }

    // Check for `for (var in arr)`
    if (p->cur.kind == TOK_IDENT) {
        cawk_lexer_state_t saved = save_state(p);
        const char *var_src = p->cur.str;
        uint32_t var_len = p->cur.str_len;
        next_token(p);
        if (p->cur.kind == TOK_IN) {
            next_token(p);
            if (p->cur.kind == TOK_IDENT) {
                const char *arr_src = p->cur.str;
                uint32_t arr_len = p->cur.str_len;
                next_token(p);
                if (p->cur.kind == TOK_RPAREN) {
                    next_token(p);
                    skip_newlines(p);
                    const char *var_name = cawk_arena_strndup(p->arena, var_src, var_len);
                    const char *arr_name = cawk_arena_strndup(p->arena, arr_src, arr_len);
                    if (var_name == nullptr || arr_name == nullptr) {
                        parse_error(p, p->cur.line, "out of memory");
                        return nullptr;
                    }
                    cawk_stmt_t *body = parse_stmt(p);
                    if (body == nullptr) {
                        return nullptr;
                    }
                    cawk_stmt_t *s = alloc_stmt(p, CAWK_STMT_FOR_IN);
                    if (s == nullptr) {
                        return nullptr;
                    }
                    s->u.for_in.var = var_name;
                    s->u.for_in.var_len = var_len;
                    s->u.for_in.arr = arr_name;
                    s->u.for_in.arr_len = arr_len;
                    s->u.for_in.body = body;
                    return s;
                }
            }
        }
        restore_state(p, saved);
    }

    // Standard 3-clause `for (init; cond; post) body`
    cawk_stmt_t *init = nullptr;
    if (p->cur.kind != TOK_SEMI) {
        init = parse_simple_stmt(p);
        if (init == nullptr) {
            return nullptr;
        }
    }
    if (!expect_tok(p, TOK_SEMI, "';' in 'for' header")) {
        return nullptr;
    }
    skip_newlines(p);

    cawk_expr_t *cond = nullptr;
    if (p->cur.kind != TOK_SEMI) {
        cond = parse_expr(p, false);
        if (cond == nullptr) {
            return nullptr;
        }
    }
    if (!expect_tok(p, TOK_SEMI, "';' in 'for' header")) {
        return nullptr;
    }
    skip_newlines(p);

    cawk_stmt_t *post = nullptr;
    if (p->cur.kind != TOK_RPAREN) {
        post = parse_simple_stmt(p);
        if (post == nullptr) {
            return nullptr;
        }
    }
    if (!expect_tok(p, TOK_RPAREN, "')' after 'for' header")) {
        return nullptr;
    }
    skip_newlines(p);

    cawk_stmt_t *body = parse_stmt(p);
    if (body == nullptr) {
        return nullptr;
    }
    cawk_stmt_t *s = alloc_stmt(p, CAWK_STMT_FOR);
    if (s == nullptr) {
        return nullptr;
    }
    s->u.for_s.init = init;
    s->u.for_s.cond = cond;
    s->u.for_s.post = post;
    s->u.for_s.body = body;
    return s;
}

static cawk_stmt_t *parse_block(cawk_parser_t *p) {
    if (!enter_depth(p)) {
        return nullptr;
    }
    if (!expect_tok(p, TOK_LBRACE, "'{'")) {
        leave_depth(p);
        return nullptr;
    }

    cawk_ptr_vec_t stmts;
    ptr_vec_init(&stmts);

    for (;;) {
        while (p->cur.kind == TOK_NL || p->cur.kind == TOK_SEMI) {
            next_token(p);
        }
        if (p->cur.kind == TOK_RBRACE || p->cur.kind == TOK_EOF) {
            break;
        }
        cawk_stmt_t *st = parse_stmt(p);
        if (st == nullptr) {
            ptr_vec_destroy(&stmts);
            leave_depth(p);
            return nullptr;
        }
        if (st->kind != CAWK_STMT_EMPTY) {
            if (!ptr_vec_push(&stmts, st)) {
                ptr_vec_destroy(&stmts);
                parse_error(p, p->cur.line, "out of memory");
                leave_depth(p);
                return nullptr;
            }
        }
    }

    if (!expect_tok(p, TOK_RBRACE, "'}'")) {
        ptr_vec_destroy(&stmts);
        leave_depth(p);
        return nullptr;
    }

    cawk_stmt_t **arena_stmts = copy_stmt_vec(p, &stmts);
    uint32_t count = stmts.len;
    ptr_vec_destroy(&stmts);
    if (count > 0 && arena_stmts == nullptr) {
        leave_depth(p);
        return nullptr;
    }

    cawk_stmt_t *blk = alloc_stmt(p, CAWK_STMT_BLOCK);
    leave_depth(p);
    if (blk == nullptr) {
        return nullptr;
    }
    blk->u.block.stmts = arena_stmts;
    blk->u.block.count = count;
    return blk;
}

static cawk_stmt_t *parse_stmt(cawk_parser_t *p) {
    if (!enter_depth(p)) {
        return nullptr;
    }
    cawk_stmt_t *s = nullptr;
    bool needs_term = false;

    switch (p->cur.kind) {
    case TOK_LBRACE:
        s = parse_block(p);
        break;
    case TOK_SEMI:
        next_token(p);
        s = alloc_stmt(p, CAWK_STMT_EMPTY);
        break;
    case TOK_IF:
        s = parse_if_stmt(p);
        break;
    case TOK_WHILE:
        s = parse_while_stmt(p);
        break;
    case TOK_DO:
        s = parse_do_while_stmt(p);
        needs_term = true;
        break;
    case TOK_FOR:
        s = parse_for_stmt(p);
        break;
    case TOK_BREAK:
        next_token(p);
        s = alloc_stmt(p, CAWK_STMT_BREAK);
        needs_term = true;
        break;
    case TOK_CONTINUE:
        next_token(p);
        s = alloc_stmt(p, CAWK_STMT_CONTINUE);
        needs_term = true;
        break;
    case TOK_NEXT:
        next_token(p);
        s = alloc_stmt(p, CAWK_STMT_NEXT);
        needs_term = true;
        break;
    case TOK_NEXTFILE:
        next_token(p);
        s = alloc_stmt(p, CAWK_STMT_NEXTFILE);
        needs_term = true;
        break;
    case TOK_EXIT:
    case TOK_RETURN: {
        cawk_stmt_kind_t sk = (p->cur.kind == TOK_EXIT) ? CAWK_STMT_EXIT : CAWK_STMT_RETURN;
        next_token(p);
        cawk_expr_t *val = nullptr;
        if (!is_stmt_term(p->cur.kind)) {
            val = parse_expr(p, false);
            if (val == nullptr) {
                leave_depth(p);
                return nullptr;
            }
        }
        s = alloc_stmt(p, sk);
        if (s != nullptr) {
            s->u.expr.expr = val;
        }
        needs_term = true;
        break;
    }
    default:
        s = parse_simple_stmt(p);
        needs_term = true;
        break;
    }

    if (s != nullptr && needs_term && !is_stmt_term(p->cur.kind)) {
        parse_error(p, p->cur.line, "illegal statement (expected ';' or newline)");
        leave_depth(p);
        return nullptr;
    }

    leave_depth(p);
    return s;
}

static bool parse_func_def(cawk_parser_t *p, cawk_func_def_t *out_fn) {
    next_token(p); // consume 'function' or 'func'
    if (p->cur.kind != TOK_IDENT) {
        parse_error(p, p->cur.line, "expected function name");
        return false;
    }
    if (is_builtin_func(p->cur.str, p->cur.str_len) ||
        is_special_scalar_var(p->cur.str, p->cur.str_len) ||
        is_special_array_var(p->cur.str, p->cur.str_len)) {
        parse_error(p, p->cur.line, "cannot use built-in name '%.*s' as function name",
                    (int)p->cur.str_len, p->cur.str);
        return false;
    }
    const char *fn_name = cawk_arena_strndup(p->arena, p->cur.str, p->cur.str_len);
    uint32_t fn_len = p->cur.str_len;
    if (fn_name == nullptr) {
        parse_error(p, p->cur.line, "out of memory");
        return false;
    }
    next_token(p);

    if (!expect_tok(p, TOK_LPAREN, "'(' after function name")) {
        return false;
    }

    cawk_ptr_vec_t param_ptrs;
    ptr_vec_init(&param_ptrs);
    uint32_t inline_lens[16];
    uint32_t *lens = inline_lens;
    uint32_t lens_cap = 16;

    if (p->cur.kind != TOK_RPAREN) {
        for (;;) {
            skip_newlines(p);
            if (p->cur.kind != TOK_IDENT) {
                parse_error(p, p->cur.line, "expected parameter name");
                goto fail;
            }
            if ((p->cur.str_len == fn_len && memcmp(p->cur.str, fn_name, fn_len) == 0) ||
                is_builtin_func(p->cur.str, p->cur.str_len) ||
                is_special_scalar_var(p->cur.str, p->cur.str_len)) {
                parse_error(p, p->cur.line, "invalid parameter name '%.*s'", (int)p->cur.str_len,
                            p->cur.str);
                goto fail;
            }
            const char *pname = cawk_arena_strndup(p->arena, p->cur.str, p->cur.str_len);
            uint32_t plen = p->cur.str_len;
            if (pname == nullptr) {
                parse_error(p, p->cur.line, "out of memory");
                goto fail;
            }
            for (uint32_t i = 0; i < param_ptrs.len; ++i) {
                if (lens[i] == plen && memcmp(param_ptrs.data[i], pname, plen) == 0) {
                    parse_error(p, p->cur.line, "duplicate parameter '%.*s'", (int)plen, pname);
                    goto fail;
                }
            }
            if (param_ptrs.len == lens_cap) {
                uint32_t new_cap = lens_cap * 2;
                uint32_t *nl;
                if (lens == inline_lens) {
                    nl = (uint32_t *)malloc((size_t)new_cap * sizeof(uint32_t));
                    if (nl == nullptr) {
                        parse_error(p, p->cur.line, "out of memory");
                        goto fail;
                    }
                    memcpy(nl, inline_lens, (size_t)param_ptrs.len * sizeof(uint32_t));
                } else {
                    nl = (uint32_t *)realloc(lens, (size_t)new_cap * sizeof(uint32_t));
                    if (nl == nullptr) {
                        parse_error(p, p->cur.line, "out of memory");
                        goto fail;
                    }
                }
                lens = nl;
                lens_cap = new_cap;
            }
            lens[param_ptrs.len] = plen;
            if (!ptr_vec_push(&param_ptrs, (void *)(uintptr_t)pname)) {
                parse_error(p, p->cur.line, "out of memory");
                goto fail;
            }
            next_token(p);
            if (p->cur.kind == TOK_COMMA) {
                next_token(p);
                skip_newlines(p);
                continue;
            }
            break;
        }
    }

    if (!expect_tok(p, TOK_RPAREN, "')' after parameter list")) {
        goto fail;
    }
    skip_newlines(p);

    cawk_stmt_t *body = parse_block(p);
    if (body == nullptr) {
        goto fail;
    }

    const char **arena_params = nullptr;
    uint32_t *arena_lens = nullptr;
    if (param_ptrs.len > 0) {
        arena_params = (const char **)cawk_arena_alloc(
            p->arena, (size_t)param_ptrs.len * sizeof(const char *));
        arena_lens =
            (uint32_t *)cawk_arena_alloc(p->arena, (size_t)param_ptrs.len * sizeof(uint32_t));
        if (arena_params == nullptr || arena_lens == nullptr) {
            parse_error(p, p->cur.line, "out of memory");
            goto fail;
        }
        memcpy(arena_params, param_ptrs.data, (size_t)param_ptrs.len * sizeof(const char *));
        memcpy(arena_lens, lens, (size_t)param_ptrs.len * sizeof(uint32_t));
    }

    out_fn->name = fn_name;
    out_fn->name_len = fn_len;
    out_fn->params = arena_params;
    out_fn->param_lens = arena_lens;
    out_fn->param_count = param_ptrs.len;
    out_fn->body = body;

    if (lens != inline_lens) {
        free(lens);
    }
    ptr_vec_destroy(&param_ptrs);
    return true;

fail:
    if (lens != inline_lens) {
        free(lens);
    }
    ptr_vec_destroy(&param_ptrs);
    return false;
}

bool cawk_parse(cawk_arena_t *a, const char *src, size_t len, cawk_ast_prog_t *out, char *err_buf,
                size_t err_cap) {
    if (out != nullptr) {
        memset(out, 0, sizeof(*out));
    }
    if (err_buf != nullptr && err_cap > 0) {
        err_buf[0] = '\0';
    }
    if (a == nullptr || out == nullptr || (src == nullptr && len > 0)) {
        if (err_buf != nullptr && err_cap > 0) {
            snprintf(err_buf, err_cap, "invalid arguments to cawk_parse");
        }
        return false;
    }

    cawk_parser_t parser = {
        .arena = a,
        .src = src != nullptr ? src : "",
        .len = len,
        .pos = 0,
        .line = 1,
        .cur = {0},
        .has_err = false,
        .err_buf = err_buf,
        .err_cap = err_cap,
        .depth = 0,
    };

    cawk_rule_t inline_rules[16];
    cawk_rule_t *rules = inline_rules;
    uint32_t rule_count = 0;
    uint32_t rule_cap = 16;

    cawk_func_def_t inline_funcs[8];
    cawk_func_def_t *funcs = inline_funcs;
    uint32_t func_count = 0;
    uint32_t func_cap = 8;

    next_token(&parser);

    while (!parser.has_err) {
        while (parser.cur.kind == TOK_NL || parser.cur.kind == TOK_SEMI) {
            next_token(&parser);
        }
        if (parser.cur.kind == TOK_EOF) {
            break;
        }
        if (parser.cur.kind == TOK_ERROR) {
            goto fail;
        }

        if (parser.cur.kind == TOK_FUNCTION) {
            cawk_func_def_t fn = {0};
            if (!parse_func_def(&parser, &fn)) {
                goto fail;
            }
            if (func_count == func_cap) {
                uint32_t new_cap = func_cap * 2;
                cawk_func_def_t *nf;
                if (funcs == inline_funcs) {
                    nf = (cawk_func_def_t *)malloc((size_t)new_cap * sizeof(cawk_func_def_t));
                    if (nf == nullptr) {
                        parse_error(&parser, parser.cur.line, "out of memory");
                        goto fail;
                    }
                    memcpy(nf, inline_funcs, (size_t)func_count * sizeof(cawk_func_def_t));
                } else {
                    nf = (cawk_func_def_t *)realloc(funcs,
                                                    (size_t)new_cap * sizeof(cawk_func_def_t));
                    if (nf == nullptr) {
                        parse_error(&parser, parser.cur.line, "out of memory");
                        goto fail;
                    }
                }
                funcs = nf;
                func_cap = new_cap;
            }
            funcs[func_count++] = fn;
            continue;
        }

        cawk_rule_t rule = {0};
        if (parser.cur.kind == TOK_BEGIN || parser.cur.kind == TOK_END) {
            rule.kind = (parser.cur.kind == TOK_BEGIN) ? CAWK_RULE_BEGIN : CAWK_RULE_END;
            next_token(&parser);
            rule.action = parse_block(&parser);
            if (rule.action == nullptr) {
                goto fail;
            }
        } else if (parser.cur.kind == TOK_LBRACE) {
            rule.kind = CAWK_RULE_PATTERN;
            rule.action = parse_block(&parser);
            if (rule.action == nullptr) {
                goto fail;
            }
        } else {
            rule.kind = CAWK_RULE_PATTERN;
            rule.pat1 = parse_expr(&parser, false);
            if (rule.pat1 == nullptr) {
                goto fail;
            }
            if (parser.cur.kind == TOK_COMMA) {
                next_token(&parser);
                skip_newlines(&parser);
                rule.pat2 = parse_expr(&parser, false);
                if (rule.pat2 == nullptr) {
                    goto fail;
                }
            }
            if (parser.cur.kind == TOK_LBRACE) {
                rule.action = parse_block(&parser);
                if (rule.action == nullptr) {
                    goto fail;
                }
            } else if (parser.cur.kind == TOK_NL || parser.cur.kind == TOK_SEMI ||
                       parser.cur.kind == TOK_EOF) {
                rule.action = nullptr; // default { print $0 }
            } else {
                parse_error(&parser, parser.cur.line, "expected '{', ';' or newline after pattern");
                goto fail;
            }
        }

        if (rule_count == rule_cap) {
            uint32_t new_cap = rule_cap * 2;
            cawk_rule_t *nr;
            if (rules == inline_rules) {
                nr = (cawk_rule_t *)malloc((size_t)new_cap * sizeof(cawk_rule_t));
                if (nr == nullptr) {
                    parse_error(&parser, parser.cur.line, "out of memory");
                    goto fail;
                }
                memcpy(nr, inline_rules, (size_t)rule_count * sizeof(cawk_rule_t));
            } else {
                nr = (cawk_rule_t *)realloc(rules, (size_t)new_cap * sizeof(cawk_rule_t));
                if (nr == nullptr) {
                    parse_error(&parser, parser.cur.line, "out of memory");
                    goto fail;
                }
            }
            rules = nr;
            rule_cap = new_cap;
        }
        rules[rule_count++] = rule;
    }

    if (parser.has_err) {
        goto fail;
    }

    if (rule_count > 0) {
        out->rules =
            (cawk_rule_t *)cawk_arena_alloc(a, (size_t)rule_count * sizeof(cawk_rule_t));
        if (out->rules == nullptr) {
            parse_error(&parser, parser.cur.line, "out of memory");
            goto fail;
        }
        memcpy(out->rules, rules, (size_t)rule_count * sizeof(cawk_rule_t));
        out->rule_count = rule_count;
    }

    if (func_count > 0) {
        out->funcs = (cawk_func_def_t *)cawk_arena_alloc(
            a, (size_t)func_count * sizeof(cawk_func_def_t));
        if (out->funcs == nullptr) {
            parse_error(&parser, parser.cur.line, "out of memory");
            goto fail;
        }
        memcpy(out->funcs, funcs, (size_t)func_count * sizeof(cawk_func_def_t));
        out->func_count = func_count;
    }

    if (rules != inline_rules) {
        free(rules);
    }
    if (funcs != inline_funcs) {
        free(funcs);
    }
    return true;

fail:
    if (rules != inline_rules) {
        free(rules);
    }
    if (funcs != inline_funcs) {
        free(funcs);
    }
    memset(out, 0, sizeof(*out));
    return false;
}
