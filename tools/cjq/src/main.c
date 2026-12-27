#include "ast.h"
#include "cli.h"
#include "common.h"
#include "fast_path.h"
#include "jq_eval.h"
#include "json_parse.h"
#include "simd.h"
#include "val.h"

#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#if defined(__linux__)
#include <sys/random.h>
#endif

extern char **environ;

constexpr size_t CJQ_STDOUT_BUF_SIZE = 65536;
constexpr size_t CJQ_MMAP_MADVISE_MIN = 4ULL * 1024ULL * 1024ULL;
constexpr size_t CJQ_PARALLEL_THRESHOLD = 2ULL * 1024ULL * 1024ULL;

// ============================================================================
// Buffered Output Emitter (stdout or in-place temp file)
// ============================================================================

typedef struct {
    cjq_buf_t out;
    const cjq_fmt_opts_t *fmt;
    const char *line_term;
    size_t line_term_len;
    int out_fd;
    bool unbuffered;
    bool raw_output0;
    bool quiet;
    bool emitted_any;
    bool last_truthy;
    bool pipe_broken;
    bool had_error;
    char err_msg[256];
} emit_state_t;

static void print_parse_error(const char *path, const char *perr) {
    const char *msg = (perr != nullptr && perr[0] != '\0') ? perr : "invalid JSON";
    if (path != nullptr && strcmp(path, "-") != 0) {
        fprintf(stderr, "cjq: parse error in %s: %s\n", path, msg);
    } else {
        fprintf(stderr, "cjq: parse error: %s\n", msg);
    }
}

static bool write_all_fd(int fd, const char *data, size_t len, bool *pipe_broken) {
    size_t off = 0;
    while (off < len) {
        ssize_t n = write(fd, data + off, len - off);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            if (errno == EPIPE && pipe_broken != nullptr) {
                *pipe_broken = true;
                return true;
            }
            return false;
        }
        off += (size_t)n;
    }
    return true;
}

static bool emit_flush(emit_state_t *es) {
    if (es->quiet) {
        es->out.len = 0;
        return true;
    }
    if (es->out.len == 0) {
        return !es->pipe_broken;
    }
    bool *pb = (es->out_fd == STDOUT_FILENO) ? &es->pipe_broken : nullptr;
    if (!write_all_fd(es->out_fd, es->out.data, es->out.len, pb)) {
        snprintf(es->err_msg, sizeof(es->err_msg), "write error: %s", strerror(errno));
        es->had_error = true;
        return false;
    }
    es->out.len = 0;
    if (CJQ_UNLIKELY(es->out.cap > CJQ_STDOUT_BUF_SIZE * 4)) {
        cjq_buf_destroy(&es->out);
        (void)cjq_buf_reserve(&es->out, CJQ_STDOUT_BUF_SIZE);
    }
    return !es->pipe_broken;
}

static bool emit_callback(cjq_val_t val, void *udata) {
    emit_state_t *es = (emit_state_t *)udata;
    if (es->pipe_broken) {
        return false;
    }
    if (es->raw_output0 && val.kind == CJQ_STR &&
        memchr(val.u.str->ptr, '\0', val.u.str->len) != nullptr) {
        snprintf(es->err_msg, sizeof(es->err_msg),
                 "Cannot dump a string containing NUL with --raw-output0");
        es->had_error = true;
        return false;
    }
    if (es->quiet) {
        es->emitted_any = true;
        es->last_truthy = cjq_val_truthy(val);
        return true;
    }
    if (!cjq_val_fmt(&es->out, val, es->fmt)) {
        snprintf(es->err_msg, sizeof(es->err_msg), "out of memory");
        es->had_error = true;
        return false;
    }
    if (es->line_term_len > 0) {
        if (!cjq_buf_append(&es->out, es->line_term, es->line_term_len)) {
            snprintf(es->err_msg, sizeof(es->err_msg), "out of memory");
            es->had_error = true;
            return false;
        }
    }
    es->emitted_any = true;
    es->last_truthy = cjq_val_truthy(val);
    if (es->unbuffered || es->out.len >= CJQ_STDOUT_BUF_SIZE) {
        return emit_flush(es);
    }
    return true;
}

// ============================================================================
// AST Helper: Detect `input` / `inputs` Builtin Usage
// ============================================================================

static bool ast_uses_input_builtin(const cjq_ast_t *node) {
    if (node == nullptr) {
        return false;
    }
    switch (node->kind) {
    case CJQ_AST_IDENTITY:
    case CJQ_AST_RECURSE:
    case CJQ_AST_LIT:
    case CJQ_AST_VAR:
    case CJQ_AST_BREAK:
        return false;
    case CJQ_AST_PIPE:
    case CJQ_AST_COMMA:
        return ast_uses_input_builtin(node->u.pair.lhs) ||
               ast_uses_input_builtin(node->u.pair.rhs);
    case CJQ_AST_FIELD:
        return ast_uses_input_builtin(node->u.field.base);
    case CJQ_AST_INDEX:
        return ast_uses_input_builtin(node->u.index.base) ||
               ast_uses_input_builtin(node->u.index.idx);
    case CJQ_AST_SLICE:
        return ast_uses_input_builtin(node->u.slice.base) ||
               ast_uses_input_builtin(node->u.slice.start) ||
               ast_uses_input_builtin(node->u.slice.end);
    case CJQ_AST_ITER:
        return ast_uses_input_builtin(node->u.iter.base);
    case CJQ_AST_ARR:
        return ast_uses_input_builtin(node->u.arr.inner);
    case CJQ_AST_OBJ:
        for (uint32_t i = 0; i < node->u.obj.count; ++i) {
            if (ast_uses_input_builtin(node->u.obj.entries[i].key) ||
                ast_uses_input_builtin(node->u.obj.entries[i].val)) {
                return true;
            }
        }
        return false;
    case CJQ_AST_UNOP:
        return ast_uses_input_builtin(node->u.unop.arg);
    case CJQ_AST_BINOP:
        return ast_uses_input_builtin(node->u.binop.lhs) ||
               ast_uses_input_builtin(node->u.binop.rhs);
    case CJQ_AST_ASSIGN:
        return ast_uses_input_builtin(node->u.assign.path) ||
               ast_uses_input_builtin(node->u.assign.rhs);
    case CJQ_AST_IF:
        return ast_uses_input_builtin(node->u.if_expr.cond) ||
               ast_uses_input_builtin(node->u.if_expr.then_br) ||
               ast_uses_input_builtin(node->u.if_expr.else_br);
    case CJQ_AST_TRY:
        return ast_uses_input_builtin(node->u.try_expr.body) ||
               ast_uses_input_builtin(node->u.try_expr.handler);
    case CJQ_AST_AS:
        return ast_uses_input_builtin(node->u.as_expr.expr) ||
               ast_uses_input_builtin(node->u.as_expr.body);
    case CJQ_AST_REDUCE:
        return ast_uses_input_builtin(node->u.reduce.expr) ||
               ast_uses_input_builtin(node->u.reduce.init) ||
               ast_uses_input_builtin(node->u.reduce.update);
    case CJQ_AST_FOREACH:
        return ast_uses_input_builtin(node->u.foreach_e.expr) ||
               ast_uses_input_builtin(node->u.foreach_e.init) ||
               ast_uses_input_builtin(node->u.foreach_e.update) ||
               ast_uses_input_builtin(node->u.foreach_e.extract);
    case CJQ_AST_DEF:
        return ast_uses_input_builtin(node->u.def.body) ||
               ast_uses_input_builtin(node->u.def.rest);
    case CJQ_AST_CALL:
        if ((node->u.call.name_len == 5 && memcmp(node->u.call.name, "input", 5) == 0) ||
            (node->u.call.name_len == 6 && memcmp(node->u.call.name, "inputs", 6) == 0)) {
            return true;
        }
        for (uint32_t i = 0; i < node->u.call.arg_count; ++i) {
            if (ast_uses_input_builtin(node->u.call.args[i])) {
                return true;
            }
        }
        return false;
    case CJQ_AST_STR_INTERP:
        for (uint32_t i = 0; i < node->u.interp.count; ++i) {
            if (ast_uses_input_builtin(node->u.interp.parts[i])) {
                return true;
            }
        }
        return false;
    case CJQ_AST_FORMAT:
        return ast_uses_input_builtin(node->u.fmt.str);
    case CJQ_AST_LABEL:
        return ast_uses_input_builtin(node->u.label.body);
    }
    return false;
}

// ============================================================================
// File / Stream Loading (mmap for regular files, growable read for pipes)
// ============================================================================

typedef struct {
    const char *data;
    size_t len;
    bool is_mmap;
    void *owned_ptr;
    size_t mmap_len;
} input_buf_t;

static void input_buf_destroy(input_buf_t *ib) {
    if (ib->is_mmap && ib->owned_ptr != nullptr) {
        (void)munmap(ib->owned_ptr, ib->mmap_len);
    } else if (!ib->is_mmap && ib->owned_ptr != nullptr) {
        free(ib->owned_ptr);
    }
    *ib = (input_buf_t){};
}

static bool read_fd_all(int fd, input_buf_t *out) {
    *out = (input_buf_t){};
    size_t cap = 65536;
    char *buf = (char *)malloc(cap);
    if (buf == nullptr) {
        fprintf(stderr, "cjq: out of memory\n");
        return false;
    }
    size_t len = 0;
    for (;;) {
        if (cap - len < 32768) {
            size_t new_cap = cap * 2;
            if (new_cap < cap) {
                free(buf);
                fprintf(stderr, "cjq: input too large\n");
                return false;
            }
            char *nb = (char *)realloc(buf, new_cap);
            if (nb == nullptr) {
                free(buf);
                fprintf(stderr, "cjq: out of memory\n");
                return false;
            }
            buf = nb;
            cap = new_cap;
        }
        ssize_t n = read(fd, buf + len, cap - len);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            fprintf(stderr, "cjq: read error: %s\n", strerror(errno));
            free(buf);
            return false;
        }
        if (n == 0) {
            break;
        }
        len += (size_t)n;
    }
    out->data = buf;
    out->len = len;
    out->is_mmap = false;
    out->owned_ptr = buf;
    return true;
}

static bool read_fd_rest(int fd, cjq_buf_t *prefix, input_buf_t *out) {
    *out = (input_buf_t){};
    char *buf = prefix->data;
    size_t len = prefix->len;
    size_t cap = prefix->cap;
    *prefix = (cjq_buf_t){};
    if (buf == nullptr) {
        cap = 65536;
        buf = (char *)malloc(cap);
        if (buf == nullptr) {
            fprintf(stderr, "cjq: out of memory\n");
            return false;
        }
        len = 0;
    }
    for (;;) {
        if (cap - len < 32768) {
            size_t new_cap = cap * 2;
            if (new_cap < cap) {
                free(buf);
                fprintf(stderr, "cjq: input too large\n");
                return false;
            }
            char *nb = (char *)realloc(buf, new_cap);
            if (nb == nullptr) {
                free(buf);
                fprintf(stderr, "cjq: out of memory\n");
                return false;
            }
            buf = nb;
            cap = new_cap;
        }
        ssize_t n = read(fd, buf + len, cap - len);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            fprintf(stderr, "cjq: read error: %s\n", strerror(errno));
            free(buf);
            return false;
        }
        if (n == 0) {
            break;
        }
        len += (size_t)n;
    }
    out->data = buf;
    out->len = len;
    out->is_mmap = false;
    out->owned_ptr = buf;
    return true;
}

static bool load_input_fd(int fd, const char *label, input_buf_t *out, int *err_code) {
    *out = (input_buf_t){};
    struct stat st;
    if (fstat(fd, &st) == 0 && S_ISREG(st.st_mode)) {
        if (st.st_size == 0) {
            return true;
        }
        size_t sz = (size_t)st.st_size;
        void *addr = mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
        if (addr == MAP_FAILED) {
            bool ok = read_fd_all(fd, out);
            if (!ok) {
                fprintf(stderr, "cjq: Could not read %s\n", label ? label : "-");
                *err_code = 2;
            }
            return ok;
        }
        if (sz >= CJQ_MMAP_MADVISE_MIN) {
            (void)madvise(addr, sz, MADV_SEQUENTIAL);
#ifdef __APPLE__
            (void)madvise(addr, sz, MADV_WILLNEED);
#elif defined(__linux__) && defined(MADV_HUGEPAGE)
            (void)madvise(addr, sz, MADV_HUGEPAGE);
#endif
        }
        out->data = (const char *)addr;
        out->len = sz;
        out->is_mmap = true;
        out->owned_ptr = addr;
        out->mmap_len = sz;
        return true;
    }

    bool ok = read_fd_all(fd, out);
    if (!ok) {
        *err_code = 2;
    }
    return ok;
}

static bool load_input_path(const char *path, input_buf_t *out, int *err_code) {
    *out = (input_buf_t){};
    int fd = -1;
    bool close_fd = false;

    if (path == nullptr || strcmp(path, "-") == 0) {
        fd = STDIN_FILENO;
    } else {
        fd = open(path, O_RDONLY);
        if (fd < 0) {
            fprintf(stderr, "cjq: Could not open %s: %s\n", path, strerror(errno));
            *err_code = 2;
            return false;
        }
        close_fd = true;
    }

    bool ok = load_input_fd(fd, path, out, err_code);
    if (close_fd) {
        close(fd);
    }
    return ok;
}

// ============================================================================
// Global Variable Bindings (--arg, --argjson, --slurpfile, --rawfile, $ARGS, $ENV)
// ============================================================================

static bool push_global_var(cjq_arena_t *a, cjq_var_bind_t **head, const char *name, size_t nlen,
                            cjq_val_t val) {
    cjq_var_bind_t *node = (cjq_var_bind_t *)cjq_arena_alloc(a, sizeof(cjq_var_bind_t));
    if (node == nullptr) {
        return false;
    }
    node->name = name;
    node->len = (uint32_t)nlen;
    node->val = val;
    node->prev = *head;
    *head = node;
    return true;
}

static bool read_file_into_arena(cjq_arena_t *a, const char *path, char **out_ptr,
                                 size_t *out_len) {
    int err_code = 0;
    input_buf_t ib = {};
    if (!load_input_path(path, &ib, &err_code)) {
        return false;
    }
    char *dst = cjq_arena_strndup(a, ib.data ? ib.data : "", ib.len);
    size_t len = ib.len;
    input_buf_destroy(&ib);
    if (dst == nullptr) {
        fprintf(stderr, "cjq: out of memory\n");
        return false;
    }
    *out_ptr = dst;
    *out_len = len;
    return true;
}

static void strip_leading_bom(const char **p, size_t *len) {
    if (*len >= 3 && (uint8_t)(*p)[0] == 0xEF && (uint8_t)(*p)[1] == 0xBB &&
        (uint8_t)(*p)[2] == 0xBF) {
        *p += 3;
        *len -= 3;
    }
}

static size_t utf8_valid_seq_len(const uint8_t *s, size_t rem) {
    uint8_t b0 = s[0];
    if (b0 < 0x80u) {
        return 1;
    }
    if (b0 >= 0xC2u && b0 <= 0xDFu) {
        if (rem >= 2 && (s[1] & 0xC0u) == 0x80u) {
            return 2;
        }
        return 0;
    }
    if (b0 >= 0xE0u && b0 <= 0xEFu) {
        if (rem >= 3 && (s[1] & 0xC0u) == 0x80u && (s[2] & 0xC0u) == 0x80u) {
            uint32_t cp = ((uint32_t)(b0 & 0x0Fu) << 12) | ((uint32_t)(s[1] & 0x3Fu) << 6) |
                          (uint32_t)(s[2] & 0x3Fu);
            if (cp >= 0x800u && !(cp >= 0xD800u && cp <= 0xDFFFu)) {
                return 3;
            }
        }
        return 0;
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
        return 0;
    }
    return 0;
}

static cjq_val_t make_raw_str_val(cjq_arena_t *a, const char *p, size_t len) {
    const uint8_t *u = (const uint8_t *)p;
    size_t i = 0;
    while (i < len) {
        if (u[i] < 0x80u) {
            i++;
            continue;
        }
        size_t sl = utf8_valid_seq_len(u + i, len - i);
        if (sl == 0) {
            break;
        }
        i += sl;
    }
    if (i == len) {
        return cjq_str_view(a, p, len);
    }
    // Slow path: replace invalid UTF-8 bytes with U+FFFD (EF BF BD)
    cjq_buf_t tmp;
    cjq_buf_init(&tmp);
    if (!cjq_buf_reserve(&tmp, len + 16)) {
        return cjq_str_view(a, p, len);
    }
    if (i > 0) {
        (void)cjq_buf_append(&tmp, p, i);
    }
    while (i < len) {
        size_t sl = utf8_valid_seq_len(u + i, len - i);
        if (sl > 0) {
            (void)cjq_buf_append(&tmp, p + i, sl);
            i += sl;
        } else {
            (void)cjq_buf_append(&tmp, "\xEF\xBF\xBD", 3);
            i += 1;
        }
    }
    char *copy = cjq_arena_strndup(a, tmp.data, tmp.len);
    size_t out_len = tmp.len;
    cjq_buf_destroy(&tmp);
    if (copy == nullptr) {
        return cjq_str_view(a, p, len);
    }
    return cjq_str_view(a, copy, out_len);
}

static bool build_globals(cjq_arena_t *a, const cjq_config_t *cfg, cjq_var_bind_t **out_globals) {
    cjq_var_bind_t *head = nullptr;

    // 1. $ENV object from environ
    cjq_val_t env_obj = cjq_obj_new(a, 64);
    if (environ != nullptr) {
        for (char **ep = environ; *ep != nullptr; ++ep) {
            const char *entry = *ep;
            const char *eq = strchr(entry, '=');
            if (eq == nullptr) {
                continue;
            }
            size_t klen = (size_t)(eq - entry);
            const char *val_s = eq + 1;
            cjq_val_t sv = cjq_str_view(a, val_s, strlen(val_s));
            (void)cjq_obj_set(a, env_obj, entry, klen, sv);
        }
    }
    if (!push_global_var(a, &head, "ENV", 3, env_obj)) {
        return false;
    }

    // 2. Named args (--arg / --argjson / --slurpfile / --rawfile) + $ARGS.named
    // In jq, when the same variable name is bound multiple times, the FIRST binding wins.
    cjq_val_t named_obj = cjq_obj_new(a, (uint32_t)(cfg->arg_count > 4 ? cfg->arg_count : 4));
    for (size_t i = 0; i < cfg->arg_count; ++i) {
        const cjq_arg_def_t *ad = &cfg->args[i];
        size_t nlen = strlen(ad->name);
        if (cjq_obj_has(named_obj, ad->name, nlen)) {
            continue;
        }
        cjq_val_t v = cjq_null();

        switch (ad->kind) {
        case CJQ_ARG_STR:
            v = cjq_str_view(a, ad->value, strlen(ad->value));
            if (CJQ_UNLIKELY(v.kind != CJQ_STR)) {
                fprintf(stderr, "cjq: --arg %s: value too large or out of memory\n", ad->name);
                return false;
            }
            break;
        case CJQ_ARG_JSON: {
            const char *p = ad->value;
            size_t plen = strlen(p);
            strip_leading_bom(&p, &plen);
            const char *end = p + plen;
            char perr[256] = {};
            cjq_parse_status_t pst =
                cjq_json_parse_one_ex(a, &p, end, cfg->jsonc, &v, perr, sizeof(perr));
            if (pst != CJQ_PARSE_OK) {
                fprintf(stderr, "cjq: invalid JSON text passed to --argjson: %s\n",
                        perr[0] ? perr : "parse error");
                return false;
            }
            if (cfg->jsonc) {
                cjq_val_t extra;
                cjq_parse_status_t tail =
                    cjq_json_parse_one_ex(a, &p, end, true, &extra, perr, sizeof(perr));
                if (tail != CJQ_PARSE_EOF) {
                    fprintf(stderr, "cjq: invalid JSON text passed to --argjson: %s\n",
                            (tail == CJQ_PARSE_ERR && perr[0]) ? perr : "trailing data");
                    return false;
                }
            } else {
                p = cjq_simd_skip_ws(p, end);
                if (p < end) {
                    fprintf(stderr, "cjq: invalid JSON text passed to --argjson: trailing data\n");
                    return false;
                }
            }
            break;
        }
        case CJQ_ARG_RAWFILE: {
            char *fbuf = nullptr;
            size_t flen = 0;
            if (!read_file_into_arena(a, ad->value, &fbuf, &flen)) {
                return false;
            }
            v = cjq_str_view(a, fbuf, flen);
            if (CJQ_UNLIKELY(v.kind != CJQ_STR)) {
                fprintf(stderr, "cjq: --rawfile %s: file too large or out of memory\n", ad->value);
                return false;
            }
            break;
        }
        case CJQ_ARG_SLURPFILE: {
            char *fbuf = nullptr;
            size_t flen = 0;
            if (!read_file_into_arena(a, ad->value, &fbuf, &flen)) {
                return false;
            }
            v = cjq_arr_new(a, 16);
            const char *p = fbuf;
            size_t plen = flen;
            strip_leading_bom(&p, &plen);
            const char *end = p + plen;
            char perr[256] = {};
            while (p < end) {
                cjq_val_t elem;
                cjq_parse_status_t pst =
                    cjq_json_parse_one_ex(a, &p, end, cfg->jsonc, &elem, perr, sizeof(perr));
                if (pst == CJQ_PARSE_EOF) {
                    break;
                }
                if (pst == CJQ_PARSE_ERR) {
                    fprintf(stderr, "cjq: parse error in --slurpfile %s: %s\n", ad->value,
                            perr[0] ? perr : "invalid JSON");
                    return false;
                }
                if (!cjq_arr_push(a, v, elem)) {
                    fprintf(stderr, "cjq: out of memory\n");
                    return false;
                }
            }
            break;
        }
        }

        if (!push_global_var(a, &head, ad->name, nlen, v)) {
            return false;
        }
        (void)cjq_obj_set(a, named_obj, ad->name, nlen, v);
    }

    // 3. Positional args (--args / --jsonargs) -> $ARGS.positional
    cjq_val_t pos_arr =
        cjq_arr_new(a, (uint32_t)(cfg->pos_arg_count > 4 ? cfg->pos_arg_count : 4));
    for (size_t i = 0; i < cfg->pos_arg_count; ++i) {
        const char *s = cfg->pos_args[i];
        cjq_val_t v;
        if (cfg->pos_args_json) {
            const char *p = s;
            size_t plen = strlen(p);
            strip_leading_bom(&p, &plen);
            const char *end = p + plen;
            char perr[256] = {};
            cjq_parse_status_t pst =
                cjq_json_parse_one_ex(a, &p, end, cfg->jsonc, &v, perr, sizeof(perr));
            if (pst != CJQ_PARSE_OK) {
                fprintf(stderr, "cjq: invalid JSON text passed to --jsonargs: %s\n",
                        perr[0] ? perr : "parse error");
                return false;
            }
            if (cfg->jsonc) {
                cjq_val_t extra;
                cjq_parse_status_t tail =
                    cjq_json_parse_one_ex(a, &p, end, true, &extra, perr, sizeof(perr));
                if (tail != CJQ_PARSE_EOF) {
                    fprintf(stderr, "cjq: invalid JSON text passed to --jsonargs: %s\n",
                            (tail == CJQ_PARSE_ERR && perr[0]) ? perr : "trailing data");
                    return false;
                }
            } else {
                p = cjq_simd_skip_ws(p, end);
                if (p < end) {
                    fprintf(stderr,
                            "cjq: invalid JSON text passed to --jsonargs: trailing data\n");
                    return false;
                }
            }
        } else {
            v = cjq_str_view(a, s, strlen(s));
        }
        if (!cjq_arr_push(a, pos_arr, v)) {
            return false;
        }
    }

    cjq_val_t args_obj = cjq_obj_new(a, 2);
    (void)cjq_obj_set(a, args_obj, "positional", 10, pos_arr);
    (void)cjq_obj_set(a, args_obj, "named", 5, named_obj);
    if (!push_global_var(a, &head, "ARGS", 4, args_obj)) {
        return false;
    }

    *out_globals = head;
    return true;
}

// ============================================================================
// Evaluation Runners
// ============================================================================

static int run_eval_one(const cjq_ast_t *ast, cjq_arena_t *arena, cjq_var_bind_t *globals,
                        cjq_val_t input, cjq_val_t *extra_inputs, size_t *extra_idx,
                        size_t extra_count, emit_state_t *es, bool *halted_out,
                        int *halt_code_out) {
    cjq_eval_ctx_t ctx;
    cjq_eval_ctx_init(&ctx, arena, globals);
    if (extra_inputs != nullptr && extra_idx != nullptr) {
        ctx.inputs = extra_inputs;
        ctx.input_idx = *extra_idx;
        ctx.input_count = extra_count;
    }

    bool ok = cjq_eval(&ctx, ast, input, emit_callback, es);
    if (extra_idx != nullptr) {
        *extra_idx = ctx.input_idx;
    }
    if (ctx.is_halted) {
        (void)emit_flush(es);
        *halted_out = true;
        *halt_code_out = ctx.halt_code;
        return 0;
    }
    if (es->pipe_broken) {
        return 0;
    }
    if (es->had_error) {
        (void)emit_flush(es);
        fprintf(stderr, "cjq: error: %s\n", es->err_msg[0] ? es->err_msg : "output error");
        return 5;
    }
    if (!ok || ctx.has_error) {
        (void)emit_flush(es);
        fprintf(stderr, "cjq: error: %s\n", ctx.err_msg[0] ? ctx.err_msg : "runtime error");
        return 5;
    }
    return 0;
}

static int run_raw_lines_buf(const cjq_ast_t *ast, const char *buf, size_t len,
                             cjq_buf_t *carry, cjq_arena_t *doc_arena, cjq_var_bind_t *globals,
                             emit_state_t *es, bool *halted, int *halt_code, int *last_doc_rc) {
    const char *p = buf;
    const char *end = buf + len;
    while (p < end) {
        const char *nl = cjq_simd_memchr(p, '\n', (size_t)(end - p));
        if (nl == nullptr) {
            if (carry != nullptr) {
                if (!cjq_buf_append(carry, p, (size_t)(end - p))) {
                    fprintf(stderr, "cjq: out of memory\n");
                    return 5;
                }
                return 0;
            }
        }
        const char *line_start = p;
        size_t llen = (nl != nullptr) ? (size_t)(nl - p) : (size_t)(end - p);
        const char *next = (nl != nullptr) ? (nl + 1) : end;
        if (carry != nullptr && carry->len > 0) {
            if (!cjq_buf_append(carry, p, llen)) {
                fprintf(stderr, "cjq: out of memory\n");
                return 5;
            }
            line_start = carry->data;
            llen = carry->len;
        }
        cjq_val_t line_val = make_raw_str_val(doc_arena, line_start, llen);
        if (carry != nullptr) {
            carry->len = 0;
        }
        bool prev_emitted = es->emitted_any;
        bool prev_truthy = es->last_truthy;
        int rc = run_eval_one(ast, doc_arena, globals, line_val, nullptr, nullptr, 0, es, halted,
                              halt_code);
        cjq_arena_reset(doc_arena);
        if (*halted || es->pipe_broken) {
            return rc;
        }
        if (rc != 0) {
            es->emitted_any = prev_emitted;
            es->last_truthy = prev_truthy;
            *last_doc_rc = rc;
        } else {
            *last_doc_rc = 0;
        }
        p = next;
    }
    return 0;
}

typedef struct {
    const cjq_ast_t *ast;
    cjq_arena_t *doc_arena;
    cjq_var_bind_t *globals;
    emit_state_t *es;
    bool *halted;
    int *halt_code;
    int *last_doc_rc;
    int fatal_rc;
    bool stop_on_err;
} stream_eval_cb_ctx_t;

static bool stream_eval_cb(cjq_val_t ev, void *udata) {
    stream_eval_cb_ctx_t *sc = (stream_eval_cb_ctx_t *)udata;
    bool prev_emitted = sc->es->emitted_any;
    bool prev_truthy = sc->es->last_truthy;
    int rc = run_eval_one(sc->ast, sc->doc_arena, sc->globals, ev, nullptr, nullptr, 0, sc->es,
                          sc->halted, sc->halt_code);
    cjq_arena_reset(sc->doc_arena);
    if (*sc->halted || sc->es->pipe_broken) {
        return false;
    }
    if (sc->es->had_error || (rc != 0 && sc->stop_on_err)) {
        sc->fatal_rc = (rc != 0) ? rc : 5;
        return false;
    }
    if (rc != 0) {
        sc->es->emitted_any = prev_emitted;
        sc->es->last_truthy = prev_truthy;
        *sc->last_doc_rc = rc;
    } else {
        *sc->last_doc_rc = 0;
    }
    return true;
}

typedef struct {
    cjq_arena_t *arena;
    cjq_val_t arr;
    bool oom;
} stream_collect_ctx_t;

static bool stream_collect_cb(cjq_val_t ev, void *udata) {
    stream_collect_ctx_t *sc = (stream_collect_ctx_t *)udata;
    if (!cjq_arr_push(sc->arena, sc->arr, ev)) {
        sc->oom = true;
        return false;
    }
    return true;
}

static int run_json_stream_buf(const cjq_ast_t *ast, const cjq_fast_plan_t *fast_plan,
                               const cjq_config_t *cfg, const char *filename, const char *buf,
                               size_t len, cjq_arena_t *doc_arena, cjq_var_bind_t *globals,
                               emit_state_t *es, bool *halted, int *halt_code, int *last_doc_rc) {
    strip_leading_bom(&buf, &len);
    if (len == 0) {
        return 0;
    }

    // 0. Streaming JSON event mode (`--stream`): O(depth) memory, exact jq 1.8.2 parity
    if (cfg->stream) {
        const char *p = buf;
        const char *end = buf + len;
        char perr[256] = {};
        stream_eval_cb_ctx_t sctx = {
            .ast = ast,
            .doc_arena = doc_arena,
            .globals = globals,
            .es = es,
            .halted = halted,
            .halt_code = halt_code,
            .last_doc_rc = last_doc_rc,
            .fatal_rc = 0,
        };
        while (p < end && !(*halted) && !es->pipe_broken) {
            cjq_parse_status_t pst = cjq_json_stream_parse_one(
                doc_arena, &p, end, stream_eval_cb, &sctx, perr, sizeof(perr));
            if (pst == CJQ_PARSE_EOF) {
                break;
            }
            if (pst == CJQ_PARSE_STOPPED) {
                cjq_arena_reset(doc_arena);
                return sctx.fatal_rc;
            }
            if (pst == CJQ_PARSE_ERR) {
                cjq_arena_reset(doc_arena);
                (void)emit_flush(es);
                print_parse_error(filename, perr);
                return 5;
            }
        }
        return 0;
    }

    // 1. Zero-DOM SIMD Fast Path (handles both sequential and parallel NDJSON!)
    if (fast_plan != nullptr) {
        if (!emit_flush(es)) {
            return es->had_error ? 5 : 0;
        }
        cjq_fast_result_t fres = {};
        if (cjq_fast_exec_buffer(fast_plan, buf, len, STDOUT_FILENO, es->line_term,
                                 es->line_term_len, cfg->unbuffered, cfg->threads, &fres)) {
            if (fres.emitted_any) {
                es->emitted_any = true;
                es->last_truthy = fres.last_truthy;
            }
            if (!fres.ok) {
                if (filename != nullptr && strcmp(filename, "-") != 0) {
                    fprintf(stderr, "cjq: error in %s: %s\n", filename,
                            fres.err_msg[0] ? fres.err_msg : "runtime error");
                } else {
                    fprintf(stderr, "cjq: error: %s\n",
                            fres.err_msg[0] ? fres.err_msg : "runtime error");
                }
                *last_doc_rc = 5;
                return 0;
            }
            *last_doc_rc = 0;
            return 0;
        }
    }

    // 2. Parallel General-VM NDJSON Path for >= 2 MiB NDJSON
    if (!cfg->unbuffered && !cfg->quiet && !cfg->jsonc && !cfg->inplace && cfg->threads != 1 &&
        len >= CJQ_PARALLEL_THRESHOLD) {
        if (!emit_flush(es)) {
            return es->had_error ? 5 : 0;
        }
        cjq_fast_result_t pres = {};
        if (cjq_parallel_ndjson_eval(ast, buf, len, &cfg->fmt, globals, STDOUT_FILENO,
                                     es->line_term, es->line_term_len, cfg->threads, &pres)) {
            if (pres.emitted_any) {
                es->emitted_any = true;
                es->last_truthy = pres.last_truthy;
            }
            if (!pres.ok) {
                if (filename != nullptr && strcmp(filename, "-") != 0) {
                    fprintf(stderr, "cjq: error in %s: %s\n", filename,
                            pres.err_msg[0] ? pres.err_msg : "runtime error");
                } else {
                    fprintf(stderr, "cjq: error: %s\n",
                            pres.err_msg[0] ? pres.err_msg : "runtime error");
                }
                *last_doc_rc = 5;
                return 0;
            }
            *last_doc_rc = 0;
            return 0;
        }
    }

    // 3. Sequential Streaming General VM (O(1) arena reset between documents)
    const char *p = buf;
    const char *end = buf + len;
    char perr[256] = {};
    bool need_reset = false;
    while (p < end) {
        if (need_reset) {
            cjq_arena_reset(doc_arena);
            need_reset = false;
        }
        cjq_val_t doc;
        cjq_parse_status_t pst =
            cjq_json_parse_one_ex(doc_arena, &p, end, cfg->jsonc, &doc, perr, sizeof(perr));
        if (pst == CJQ_PARSE_EOF) {
            break;
        }
        if (pst == CJQ_PARSE_ERR) {
            (void)emit_flush(es);
            print_parse_error(filename, perr);
            return 5;
        }
        bool prev_emitted = es->emitted_any;
        bool prev_truthy = es->last_truthy;
        int rc =
            run_eval_one(ast, doc_arena, globals, doc, nullptr, nullptr, 0, es, halted, halt_code);
        need_reset = true;
        if (*halted || es->pipe_broken) {
            cjq_arena_reset(doc_arena);
            return rc;
        }
        if (rc != 0) {
            es->emitted_any = prev_emitted;
            es->last_truthy = prev_truthy;
            *last_doc_rc = rc;
        } else {
            *last_doc_rc = 0;
        }
        p = cjq_simd_skip_ws(p, end);
    }
    return 0;
}

static int run_json_stream_fd(int fd, bool is_reg, const char *filename, const cjq_ast_t *ast,
                              const cjq_stream_fast_plan_t *stream_plan, cjq_arena_t *doc_arena,
                              cjq_var_bind_t *globals, emit_state_t *es, bool *halted,
                              int *halt_code, int *last_doc_rc, bool *had_read_err) {
    if (is_reg) {
#ifdef __APPLE__
        (void)fcntl(fd, F_RDAHEAD, 1);
#elif defined(__linux__)
        (void)posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
#endif
    }
    char perr[256] = {};
    bool is_read_err = false;

    if (stream_plan != nullptr) {
        cjq_stream_fast_out_t fout = {
            .out = &es->out,
            .out_fd = STDOUT_FILENO,
            .line_term = es->line_term,
            .line_term_len = es->line_term_len,
            .raw_output = es->fmt->raw_output,
            .raw_output0 = es->raw_output0,
            .unbuffered = es->unbuffered,
            .emitted_any = es->emitted_any,
            .last_truthy = es->last_truthy,
            .pipe_broken = es->pipe_broken,
            .had_error = false,
        };
        cjq_parse_status_t pst = cjq_json_stream_fast_fd(
            fd, stream_plan, &fout, perr, sizeof(perr), &is_read_err);
        es->emitted_any = fout.emitted_any;
        es->last_truthy = fout.last_truthy;
        es->pipe_broken = fout.pipe_broken;
        if (pst == CJQ_PARSE_STOPPED) {
            if (fout.pipe_broken) {
                return 0;
            }
            if (fout.had_error) {
                (void)emit_flush(es);
                fprintf(stderr, "cjq: error: %s\n",
                        fout.err_msg[0] ? fout.err_msg : "output error");
                return 5;
            }
            return 0;
        }
        if (pst == CJQ_PARSE_ERR) {
            (void)emit_flush(es);
            if (is_read_err) {
                fprintf(stderr, "cjq: read error: %s\n", perr[0] ? perr : "I/O error");
                if (had_read_err != nullptr) {
                    *had_read_err = true;
                }
                return 0;
            }
            print_parse_error(filename, perr);
            return 5;
        }
        *last_doc_rc = 0;
        return 0;
    }

    stream_eval_cb_ctx_t sctx = {
        .ast = ast,
        .doc_arena = doc_arena,
        .globals = globals,
        .es = es,
        .halted = halted,
        .halt_code = halt_code,
        .last_doc_rc = last_doc_rc,
        .fatal_rc = 0,
    };
    cjq_parse_status_t pst = cjq_json_stream_parse_fd(
        fd, doc_arena, stream_eval_cb, &sctx, perr, sizeof(perr), &is_read_err);
    cjq_arena_reset(doc_arena);
    if (pst == CJQ_PARSE_STOPPED) {
        return sctx.fatal_rc;
    }
    if (pst == CJQ_PARSE_ERR) {
        (void)emit_flush(es);
        if (is_read_err) {
            fprintf(stderr, "cjq: read error: %s\n", perr[0] ? perr : "I/O error");
            if (had_read_err != nullptr) {
                *had_read_err = true;
            }
            return 0;
        }
        print_parse_error(filename, perr);
        return 5;
    }
    return 0;
}

// Incremental unbuffered pipe streaming for `--unbuffered` on stdin/FIFOs
static int run_unbuffered_stream_fd(int fd, const char *filename, const cjq_ast_t *ast,
                                    const cjq_config_t *cfg, cjq_arena_t *doc_arena,
                                    cjq_var_bind_t *globals, emit_state_t *es, bool *halted,
                                    int *halt_code) {
    cjq_buf_t staging;
    cjq_buf_init(&staging);
    (void)cjq_buf_reserve(&staging, 16384);
    char tmp[8192];
    int rc = 0;
    bool bom_checked = false;

    for (;;) {
        ssize_t n = read(fd, tmp, sizeof(tmp));
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            fprintf(stderr, "cjq: read error: %s\n", strerror(errno));
            rc = 2;
            break;
        }
        bool eof = (n == 0);
        if (n > 0) {
            if (!cjq_buf_append(&staging, tmp, (size_t)n)) {
                fprintf(stderr, "cjq: out of memory\n");
                rc = 5;
                break;
            }
        }

        if (!cfg->raw_input && !bom_checked && (staging.len >= 3 || eof)) {
            bom_checked = true;
            if (staging.len >= 3 && (uint8_t)staging.data[0] == 0xEF &&
                (uint8_t)staging.data[1] == 0xBB && (uint8_t)staging.data[2] == 0xBF) {
                staging.len -= 3;
                if (staging.len > 0) {
                    memmove(staging.data, staging.data + 3, staging.len);
                }
            }
        }

        if (cfg->raw_input) {
            size_t consumed = 0;
            for (;;) {
                const char *nl =
                    cjq_simd_memchr(staging.data + consumed, '\n', staging.len - consumed);
                if (nl == nullptr) {
                    if (eof && consumed < staging.len) {
                        size_t llen = staging.len - consumed;
                        cjq_val_t lv = make_raw_str_val(doc_arena, staging.data + consumed, llen);
                        rc = run_eval_one(ast, doc_arena, globals, lv, nullptr, nullptr, 0, es,
                                          halted, halt_code);
                        cjq_arena_reset(doc_arena);
                        consumed = staging.len;
                    }
                    break;
                }
                size_t llen = (size_t)(nl - (staging.data + consumed));
                cjq_val_t lv = make_raw_str_val(doc_arena, staging.data + consumed, llen);
                rc = run_eval_one(ast, doc_arena, globals, lv, nullptr, nullptr, 0, es, halted,
                                  halt_code);
                cjq_arena_reset(doc_arena);
                consumed = (size_t)((nl + 1) - staging.data);
                if (rc != 0 || *halted || es->pipe_broken) {
                    break;
                }
            }
            if (consumed > 0) {
                size_t rem = staging.len - consumed;
                if (rem > 0) {
                    memmove(staging.data, staging.data + consumed, rem);
                }
                staging.len = rem;
            }
        } else {
            // JSON unbuffered streaming: attempt parsing whenever newline seen or at EOF
            bool has_nl = (staging.len > 0 &&
                           cjq_simd_memchr(staging.data, '\n', staging.len) != nullptr);
            if (has_nl || eof) {
                const char *p = staging.data;
                const char *end = staging.data + staging.len;
                char perr[256] = {};
                while (p < end) {
                    const char *ws_p = cjq_simd_skip_ws(p, end);
                    if (ws_p >= end) {
                        p = end;
                        break;
                    }
                    // If not EOF and remaining data has no newline, wait for more bytes
                    if (!eof && cjq_simd_memchr(ws_p, '\n', (size_t)(end - ws_p)) == nullptr) {
                        break;
                    }
                    const char *try_p = ws_p;
                    cjq_val_t doc;
                    cjq_parse_status_t pst = cjq_json_parse_one_ex(
                        doc_arena, &try_p, end, cfg->jsonc, &doc, perr, sizeof(perr));
                    if (pst == CJQ_PARSE_EOF) {
                        p = end;
                        break;
                    }
                    if (pst == CJQ_PARSE_ERR) {
                        cjq_arena_reset(doc_arena);
                        if (!eof) {
                            // Likely an incomplete multi-line JSON value — wait for more input
                            break;
                        }
                        (void)emit_flush(es);
                        print_parse_error(filename, perr);
                        rc = 5;
                        break;
                    }
                    p = try_p;
                    rc = run_eval_one(ast, doc_arena, globals, doc, nullptr, nullptr, 0, es,
                                      halted, halt_code);
                    cjq_arena_reset(doc_arena);
                    if (rc != 0 || *halted || es->pipe_broken) {
                        break;
                    }
                }
                size_t consumed = (size_t)(p - staging.data);
                if (consumed > 0) {
                    size_t rem = staging.len - consumed;
                    if (rem > 0) {
                        memmove(staging.data, staging.data + consumed, rem);
                    }
                    staging.len = rem;
                }
            }
        }

        if (rc != 0 || *halted || es->pipe_broken || eof) {
            break;
        }
    }

    cjq_buf_destroy(&staging);
    return rc;
}

// ============================================================================
// Atomic In-Place File Editing (`-i` / `--inplace`)
// ============================================================================

static uint64_t cjq_tmp_nonce(void) {
    uint64_t nonce = 0;
#if defined(__APPLE__) || defined(__FreeBSD__) || defined(__OpenBSD__) || defined(__NetBSD__)
    arc4random_buf(&nonce, sizeof(nonce));
#else
    bool ok = false;
#if defined(__linux__)
    if (getrandom(&nonce, sizeof(nonce), 0) == (ssize_t)sizeof(nonce)) {
        ok = true;
    }
#endif
    if (!ok) {
        int fd = open("/dev/urandom", O_RDONLY | O_CLOEXEC);
        if (fd >= 0) {
            if (read(fd, &nonce, sizeof(nonce)) == (ssize_t)sizeof(nonce)) {
                ok = true;
            }
            close(fd);
        }
    }
    if (!ok) {
        static _Atomic uint64_t s_counter = 0;
        uint64_t c = atomic_fetch_add_explicit(&s_counter, 1, memory_order_relaxed);
        nonce = ((uint64_t)getpid() << 32) ^ (uint64_t)time(nullptr) ^
                (c * 0x9e3779b97f4a7c15ULL);
    }
#endif
    return nonce;
}

static bool open_inplace_input(const char *path, struct stat *st_out, int *fd_out) {
    *fd_out = -1;
    if (lstat(path, st_out) != 0) {
        fprintf(stderr, "cjq: Could not stat %s: %s\n", path, strerror(errno));
        return false;
    }
    if (S_ISLNK(st_out->st_mode)) {
        fprintf(stderr, "cjq: refusing to edit symlink '%s' in-place\n", path);
        return false;
    }
    if (!S_ISREG(st_out->st_mode)) {
        fprintf(stderr, "cjq: cannot edit non-regular file '%s' in-place\n", path);
        return false;
    }

    int fd = open(path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) {
        if (errno == ELOOP) {
            fprintf(stderr, "cjq: refusing to edit symlink '%s' in-place\n", path);
        } else {
            fprintf(stderr, "cjq: Could not open %s: %s\n", path, strerror(errno));
        }
        return false;
    }

    struct stat fst;
    if (fstat(fd, &fst) != 0) {
        fprintf(stderr, "cjq: Could not fstat %s: %s\n", path, strerror(errno));
        close(fd);
        return false;
    }
    if (!S_ISREG(fst.st_mode) || fst.st_dev != st_out->st_dev || fst.st_ino != st_out->st_ino) {
        fprintf(stderr, "cjq: target file '%s' changed during open\n", path);
        close(fd);
        return false;
    }

    *fd_out = fd;
    return true;
}

static bool create_inplace_temp(const char *path, char **tmp_path_out, int *tmp_fd_out) {
    *tmp_path_out = nullptr;
    *tmp_fd_out = -1;

    const char *slash = strrchr(path, '/');
    size_t dir_len = (slash != nullptr) ? (size_t)(slash - path + 1) : 0;
    unsigned long pid = (unsigned long)getpid();

    for (int attempt = 0; attempt < 32; ++attempt) {
        uint64_t nonce = cjq_tmp_nonce();
        char suffix[64];
        int sn = snprintf(suffix, sizeof(suffix), ".cjq.tmp.%lu.%016llx", pid,
                          (unsigned long long)nonce);
        if (sn <= 0 || (size_t)sn >= sizeof(suffix)) {
            fprintf(stderr, "cjq: failed to format temp path for '%s'\n", path);
            return false;
        }
        size_t tmp_cap = 0;
        size_t suffix_sz = (size_t)sn + 1u;
        if (ckd_add(&tmp_cap, dir_len, suffix_sz)) {
            fprintf(stderr, "cjq: temp path too long for '%s'\n", path);
            return false;
        }
        char *tmp_path = (char *)malloc(tmp_cap);
        if (tmp_path == nullptr) {
            fprintf(stderr, "cjq: out of memory\n");
            return false;
        }
        if (dir_len > 0) {
            memcpy(tmp_path, path, dir_len);
        }
        memcpy(tmp_path + dir_len, suffix, suffix_sz);

        int fd = open(tmp_path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
        if (fd >= 0) {
            *tmp_path_out = tmp_path;
            *tmp_fd_out = fd;
            return true;
        }
        int saved = errno;
        free(tmp_path);
        if (saved != EEXIST) {
            fprintf(stderr, "cjq: Could not create temp file for '%s': %s\n", path,
                    strerror(saved));
            return false;
        }
    }
    fprintf(stderr, "cjq: Could not create unique temp file for '%s'\n", path);
    return false;
}

static int commit_inplace_temp(const char *path, const struct stat *orig_st, char *tmp_path,
                               int *tmp_fd) {
    int fd = *tmp_fd;
    *tmp_fd = -1;

    // Best-effort ownership preservation (may fail with EPERM for non-root)
    (void)fchown(fd, orig_st->st_uid, orig_st->st_gid);

    // Deferred fchmod: strip SUID/SGID/sticky bits (07000), preserve rwxrwxrwx (0777)
    mode_t safe_mode = orig_st->st_mode & (mode_t)0777u;
    if (fchmod(fd, safe_mode) != 0) {
        int saved = errno;
        (void)close(fd);
        (void)unlink(tmp_path);
        fprintf(stderr, "cjq: chmod failed for '%s': %s\n", path, strerror(saved));
        return 2;
    }
    if (close(fd) != 0) {
        int saved = errno;
        (void)unlink(tmp_path);
        fprintf(stderr, "cjq: close failed for '%s': %s\n", path, strerror(saved));
        return 5;
    }

    // Re-verify target (st_dev, st_ino) right before rename to narrow TOCTOU window
    struct stat post_st;
    if (lstat(path, &post_st) != 0 || !S_ISREG(post_st.st_mode) ||
        post_st.st_dev != orig_st->st_dev || post_st.st_ino != orig_st->st_ino) {
        (void)unlink(tmp_path);
        fprintf(stderr, "cjq: refusing to replace '%s': target changed during edit\n", path);
        return 2;
    }
    if (rename(tmp_path, path) != 0) {
        int saved = errno;
        (void)unlink(tmp_path);
        fprintf(stderr, "cjq: rename failed for '%s': %s\n", path, strerror(saved));
        return 2;
    }
    return 0;
}

static int run_inplace_file(const char *path, const cjq_ast_t *ast, const cjq_config_t *cfg,
                            bool uses_inputs, cjq_arena_t *doc_arena, cjq_var_bind_t *globals,
                            emit_state_t *es, bool *halted, int *halt_code, bool *had_open_err) {
    struct stat orig_st = {};
    int in_fd = -1;
    if (!open_inplace_input(path, &orig_st, &in_fd)) {
        *had_open_err = true;
        return 0;
    }

    input_buf_t ib = {};
    if (!(cfg->null_input && !uses_inputs)) {
        int open_rc = 0;
        bool ok = load_input_fd(in_fd, path, &ib, &open_rc);
        close(in_fd);
        if (!ok) {
            *had_open_err = true;
            return 0;
        }
    } else {
        close(in_fd);
    }

    char *tmp_path = nullptr;
    int tmp_fd = -1;
    if (!create_inplace_temp(path, &tmp_path, &tmp_fd)) {
        input_buf_destroy(&ib);
        *had_open_err = true;
        return 0;
    }

    es->out_fd = tmp_fd;
    es->out.len = 0;
    es->had_error = false;
    es->pipe_broken = false;

    int file_rc = 0;
    int file_last_doc_rc = 0;

    if (cfg->null_input && !uses_inputs) {
        file_rc = run_eval_one(ast, doc_arena, globals, cjq_null(), nullptr, nullptr, 0, es,
                               halted, halt_code);
        cjq_arena_reset(doc_arena);
    } else if (cfg->raw_input && cfg->slurp) {
        cjq_val_t whole = make_raw_str_val(doc_arena, ib.data ? ib.data : "", ib.len);
        file_rc =
            run_eval_one(ast, doc_arena, globals, whole, nullptr, nullptr, 0, es, halted, halt_code);
        cjq_arena_reset(doc_arena);
    } else if (cfg->slurp || uses_inputs) {
        cjq_val_t all = cjq_arr_new(doc_arena, 64);
        bool parse_ok = true;
        char perr[256] = {};
        const char *p = ib.data;
        size_t slen = ib.len;
        if (p != nullptr && slen > 0) {
            if (!cfg->raw_input) {
                strip_leading_bom(&p, &slen);
            }
            const char *end = p + slen;
            if (cfg->raw_input) {
                while (p < end) {
                    const char *nl = cjq_simd_memchr(p, '\n', (size_t)(end - p));
                    size_t llen = (nl != nullptr) ? (size_t)(nl - p) : (size_t)(end - p);
                    if (!cjq_arr_push(doc_arena, all, make_raw_str_val(doc_arena, p, llen))) {
                        parse_ok = false;
                        file_rc = 5;
                        break;
                    }
                    p = (nl != nullptr) ? (nl + 1) : end;
                }
            } else if (cfg->stream) {
                stream_collect_ctx_t cctx = {
                    .arena = doc_arena,
                    .arr = all,
                    .oom = false,
                };
                while (p < end) {
                    cjq_parse_status_t pst = cjq_json_stream_parse_one(
                        doc_arena, &p, end, stream_collect_cb, &cctx, perr, sizeof(perr));
                    if (pst == CJQ_PARSE_EOF) {
                        break;
                    }
                    if (pst == CJQ_PARSE_STOPPED || cctx.oom) {
                        fprintf(stderr, "cjq: out of memory\n");
                        parse_ok = false;
                        file_rc = 5;
                        break;
                    }
                    if (pst == CJQ_PARSE_ERR) {
                        print_parse_error(path, perr);
                        parse_ok = false;
                        file_rc = 5;
                        break;
                    }
                }
            } else {
                while (p < end) {
                    cjq_val_t doc;
                    cjq_parse_status_t pst = cjq_json_parse_one_ex(
                        doc_arena, &p, end, cfg->jsonc, &doc, perr, sizeof(perr));
                    if (pst == CJQ_PARSE_EOF) {
                        break;
                    }
                    if (pst == CJQ_PARSE_ERR) {
                        print_parse_error(path, perr);
                        parse_ok = false;
                        file_rc = 5;
                        break;
                    }
                    if (!cjq_arr_push(doc_arena, all, doc)) {
                        fprintf(stderr, "cjq: out of memory\n");
                        parse_ok = false;
                        file_rc = 5;
                        break;
                    }
                }
            }
        }
        if (parse_ok) {
            if (cfg->slurp) {
                file_rc = run_eval_one(ast, doc_arena, globals, all, nullptr, nullptr, 0, es,
                                       halted, halt_code);
            } else if (cfg->null_input) {
                size_t idx = 0;
                file_rc = run_eval_one(ast, doc_arena, globals, cjq_null(), all.u.arr->items, &idx,
                                       all.u.arr->len, es, halted, halt_code);
            } else {
                size_t idx = 0;
                while (idx < all.u.arr->len && !(*halted) && file_rc == 0) {
                    cjq_val_t cur = all.u.arr->items[idx++];
                    file_rc = run_eval_one(ast, doc_arena, globals, cur, all.u.arr->items, &idx,
                                           all.u.arr->len, es, halted, halt_code);
                }
            }
        }
        cjq_arena_reset(doc_arena);
    } else if (cfg->raw_input) {
        const char *p = ib.data;
        if (p != nullptr && ib.len > 0) {
            const char *end = p + ib.len;
            while (p < end && file_rc == 0 && !(*halted)) {
                const char *nl = cjq_simd_memchr(p, '\n', (size_t)(end - p));
                size_t llen = (nl != nullptr) ? (size_t)(nl - p) : (size_t)(end - p);
                cjq_val_t lv = make_raw_str_val(doc_arena, p, llen);
                file_rc = run_eval_one(ast, doc_arena, globals, lv, nullptr, nullptr, 0, es, halted,
                                       halt_code);
                cjq_arena_reset(doc_arena);
                p = (nl != nullptr) ? (nl + 1) : end;
            }
        }
    } else if (cfg->stream) {
        const char *p = ib.data;
        size_t slen = ib.len;
        if (p != nullptr && slen > 0) {
            strip_leading_bom(&p, &slen);
            const char *end = p + slen;
            char perr[256] = {};
            stream_eval_cb_ctx_t sctx = {
                .ast = ast,
                .doc_arena = doc_arena,
                .globals = globals,
                .es = es,
                .halted = halted,
                .halt_code = halt_code,
                .last_doc_rc = &file_last_doc_rc,
                .fatal_rc = 0,
                .stop_on_err = true,
            };
            while (p < end && !(*halted)) {
                cjq_parse_status_t pst = cjq_json_stream_parse_one(
                    doc_arena, &p, end, stream_eval_cb, &sctx, perr, sizeof(perr));
                if (pst == CJQ_PARSE_EOF) {
                    break;
                }
                if (pst == CJQ_PARSE_STOPPED) {
                    file_rc = sctx.fatal_rc;
                    break;
                }
                if (pst == CJQ_PARSE_ERR) {
                    print_parse_error(path, perr);
                    file_rc = 5;
                    break;
                }
            }
            cjq_arena_reset(doc_arena);
        }
    } else {
        const char *p = ib.data;
        size_t slen = ib.len;
        if (p != nullptr && slen > 0) {
            strip_leading_bom(&p, &slen);
            const char *end = p + slen;
            char perr[256] = {};
            while (p < end && file_rc == 0 && !(*halted)) {
                cjq_val_t doc;
                cjq_parse_status_t pst = cjq_json_parse_one_ex(
                    doc_arena, &p, end, cfg->jsonc, &doc, perr, sizeof(perr));
                if (pst == CJQ_PARSE_EOF) {
                    break;
                }
                if (pst == CJQ_PARSE_ERR) {
                    print_parse_error(path, perr);
                    file_rc = 5;
                    break;
                }
                file_rc = run_eval_one(ast, doc_arena, globals, doc, nullptr, nullptr, 0, es,
                                       halted, halt_code);
                cjq_arena_reset(doc_arena);
                p = cjq_simd_skip_ws(p, end);
            }
        }
    }

    input_buf_destroy(&ib);

    bool ok_to_commit = (file_rc == 0 && file_last_doc_rc == 0 && !es->had_error &&
                         !(*halted && *halt_code != 0));
    if (ok_to_commit) {
        if (!emit_flush(es)) {
            fprintf(stderr, "cjq: error: %s\n", es->err_msg[0] ? es->err_msg : "write error");
            ok_to_commit = false;
            file_rc = 5;
        }
    } else {
        es->out.len = 0;
    }

    if (ok_to_commit) {
        int crc = commit_inplace_temp(path, &orig_st, tmp_path, &tmp_fd);
        free(tmp_path);
        es->out_fd = STDOUT_FILENO;
        if (crc == 2) {
            *had_open_err = true;
            return 0;
        }
        return crc;
    }

    if (tmp_fd >= 0) {
        (void)close(tmp_fd);
    }
    (void)unlink(tmp_path);
    free(tmp_path);
    es->out_fd = STDOUT_FILENO;
    if (file_rc == 0 && file_last_doc_rc != 0) {
        file_rc = file_last_doc_rc;
    }
    if (file_rc == 0 && es->had_error) {
        file_rc = 5;
    }
    return file_rc;
}

// ============================================================================
// Main Entry Point
// ============================================================================

int main(int argc, char **argv) {
    (void)signal(SIGPIPE, SIG_IGN);
#if defined(__linux__) && defined(F_SETPIPE_SZ)
    (void)fcntl(STDOUT_FILENO, F_SETPIPE_SZ, 1024 * 1024);
#endif

    cjq_config_t cfg = {};
    int cli_rc = cjq_cli_parse(argc, argv, &cfg);
    if (cli_rc != 0) {
        cjq_config_destroy(&cfg);
        return cli_rc;
    }
    if (cfg.show_help || cfg.show_version) {
        // Validate any --argjson / --slurpfile / --rawfile / --jsonargs passed BEFORE -h/-V
        if (cfg.arg_count > 0 || (cfg.pos_args_json && cfg.pos_arg_count > 0)) {
            cjq_arena_t tmp_arena;
            cjq_arena_init(&tmp_arena, 4096);
            cjq_var_bind_t *tmp_globals = nullptr;
            bool ok = build_globals(&tmp_arena, &cfg, &tmp_globals);
            cjq_arena_destroy(&tmp_arena);
            if (!ok) {
                cjq_config_destroy(&cfg);
                return 2;
            }
        }
        if (cfg.show_help) {
            cjq_cli_print_help();
        } else {
            cjq_cli_print_version();
        }
        cjq_config_destroy(&cfg);
        return 0;
    }

    int exit_code = 0;
    bool had_open_err = false;
    int last_doc_rc = 0;
    bool halted = false;
    int halt_code = 0;

    cjq_arena_t globals_arena;
    cjq_arena_t ast_arena;
    cjq_arena_t doc_arena;
    cjq_arena_init(&globals_arena, 16384);
    cjq_arena_init(&ast_arena, 16384);
    cjq_arena_init(&doc_arena, 65536);

    cjq_fast_plan_t *fast_plan = nullptr;
    cjq_stream_fast_plan_t stream_fast_plan = {};
    const cjq_stream_fast_plan_t *stream_plan_ptr = nullptr;

    emit_state_t es = {};
    cjq_buf_init(&es.out);
    (void)cjq_buf_reserve(&es.out, CJQ_STDOUT_BUF_SIZE);
    es.fmt = &cfg.fmt;
    es.out_fd = STDOUT_FILENO;
    es.unbuffered = cfg.unbuffered;
    es.raw_output0 = cfg.raw_output0;
    es.quiet = cfg.quiet && !cfg.inplace;
    if (cfg.raw_output0) {
        es.line_term = "\0";
        es.line_term_len = 1;
    } else if (cfg.join_output) {
        es.line_term = "";
        es.line_term_len = 0;
    } else {
        es.line_term = "\n";
        es.line_term_len = 1;
    }

    // 1. Build global variable bindings ($ENV, $ARGS, --arg, --argjson, --slurpfile, --rawfile)
    cjq_var_bind_t *globals = nullptr;
    if (!build_globals(&globals_arena, &cfg, &globals)) {
        exit_code = 2;
        goto cleanup;
    }

    // 2. Parse jq filter AST (exit 3 on compile error)
    char compile_err[512] = {};
    cjq_ast_t *ast =
        cjq_filter_parse(&ast_arena, cfg.filter, cfg.filter_len, compile_err, sizeof(compile_err));
    if (ast == nullptr) {
        fprintf(stderr, "cjq: compile error: %s\n",
                compile_err[0] ? compile_err : "syntax error");
        exit_code = 3;
        goto cleanup;
    }

    bool uses_inputs = ast_uses_input_builtin(ast);

    // 3. Compile Zero-DOM SIMD Fast Plan when applicable
    if (!cfg.inplace && !cfg.quiet && !cfg.jsonc && !cfg.slurp && !cfg.raw_input &&
        !cfg.null_input && !cfg.stream && !uses_inputs) {
        bool has_user_globals = (cfg.arg_count > 0 || cfg.pos_arg_count > 0);
        fast_plan = cjq_fast_plan_compile(ast, &cfg.fmt, has_user_globals);
    } else if (!cfg.inplace && !cfg.quiet && !cfg.jsonc && cfg.stream && !cfg.slurp &&
               !cfg.raw_input && !cfg.null_input && !uses_inputs) {
        if (cjq_stream_fast_plan_compile(ast, &cfg.fmt, &stream_fast_plan)) {
            stream_plan_ptr = &stream_fast_plan;
        }
    }

    // 4. Execute according to input mode
    if (cfg.inplace) {
        for (size_t i = 0; i < cfg.file_count && exit_code == 0 && !halted; ++i) {
            exit_code = run_inplace_file(cfg.files[i], ast, &cfg, uses_inputs, &doc_arena, globals,
                                         &es, &halted, &halt_code, &had_open_err);
        }
    } else if (cfg.null_input && !uses_inputs) {
        exit_code = run_eval_one(ast, &doc_arena, globals, cjq_null(), nullptr, nullptr, 0, &es,
                                 &halted, &halt_code);
    } else if (cfg.slurp || uses_inputs) {
        // Slurp mode (-s / -Rs) or `input`/`inputs` stream mode
        size_t nfiles = (cfg.file_count == 0) ? 1 : cfg.file_count;
        input_buf_t *srcs = (input_buf_t *)calloc(nfiles, sizeof(input_buf_t));
        if (srcs == nullptr) {
            fprintf(stderr, "cjq: out of memory\n");
            exit_code = 5;
            goto cleanup;
        }
        for (size_t i = 0; i < nfiles; ++i) {
            const char *path = (cfg.file_count == 0) ? "-" : cfg.files[i];
            int open_rc = 0;
            if (!load_input_path(path, &srcs[i], &open_rc)) {
                had_open_err = true;
            }
        }
        {
            if (cfg.raw_input && cfg.slurp) {
                // -Rs: concatenate all inputs into a single string
                size_t total = 0;
                for (size_t i = 0; i < nfiles; ++i) {
                    total += srcs[i].len;
                }
                cjq_val_t whole;
                if (nfiles == 1) {
                    whole = make_raw_str_val(&doc_arena, srcs[0].data ? srcs[0].data : "",
                                             srcs[0].len);
                } else {
                    char *joined = (char *)cjq_arena_alloc_aligned(&doc_arena, total + 1, 1);
                    if (joined == nullptr) {
                        fprintf(stderr, "cjq: out of memory\n");
                        exit_code = 5;
                        goto slurp_cleanup;
                    }
                    size_t pos = 0;
                    for (size_t i = 0; i < nfiles; ++i) {
                        if (srcs[i].len > 0) {
                            memcpy(joined + pos, srcs[i].data, srcs[i].len);
                            pos += srcs[i].len;
                        }
                    }
                    joined[total] = '\0';
                    whole = make_raw_str_val(&doc_arena, joined, total);
                }
                exit_code = run_eval_one(ast, &doc_arena, globals, whole, nullptr, nullptr, 0, &es,
                                         &halted, &halt_code);
            } else {
                // Parse all values (JSON docs or raw lines) into a contiguous cjq_val_t array
                cjq_val_t all = cjq_arr_new(&doc_arena, 64);
                bool parse_ok = true;
                char perr[256] = {};
                cjq_buf_t slurp_carry;
                cjq_buf_init(&slurp_carry);
                for (size_t i = 0; i < nfiles && parse_ok; ++i) {
                    const char *path = (cfg.file_count == 0) ? "-" : cfg.files[i];
                    const char *p = srcs[i].data;
                    size_t slen = srcs[i].len;
                    if (p == nullptr || slen == 0) {
                        continue;
                    }
                    if (!cfg.raw_input) {
                        strip_leading_bom(&p, &slen);
                    }
                    const char *end = p + slen;
                    if (cfg.raw_input) {
                        while (p < end) {
                            const char *nl = cjq_simd_memchr(p, '\n', (size_t)(end - p));
                            if (nl == nullptr) {
                                (void)cjq_buf_append(&slurp_carry, p, (size_t)(end - p));
                                break;
                            }
                            const char *ls = p;
                            size_t llen = (size_t)(nl - p);
                            if (slurp_carry.len > 0) {
                                (void)cjq_buf_append(&slurp_carry, p, llen);
                                ls = slurp_carry.data;
                                llen = slurp_carry.len;
                            }
                            if (!cjq_arr_push(&doc_arena, all,
                                              make_raw_str_val(&doc_arena, ls, llen))) {
                                parse_ok = false;
                                exit_code = 5;
                                break;
                            }
                            slurp_carry.len = 0;
                            p = nl + 1;
                        }
                    } else if (cfg.stream) {
                        stream_collect_ctx_t cctx = {
                            .arena = &doc_arena,
                            .arr = all,
                            .oom = false,
                        };
                        while (p < end) {
                            cjq_parse_status_t pst = cjq_json_stream_parse_one(
                                &doc_arena, &p, end, stream_collect_cb, &cctx, perr, sizeof(perr));
                            if (pst == CJQ_PARSE_EOF) {
                                break;
                            }
                            if (pst == CJQ_PARSE_STOPPED || cctx.oom) {
                                fprintf(stderr, "cjq: out of memory\n");
                                parse_ok = false;
                                exit_code = 5;
                                break;
                            }
                            if (pst == CJQ_PARSE_ERR) {
                                print_parse_error(path, perr);
                                parse_ok = false;
                                exit_code = 5;
                                break;
                            }
                        }
                    } else {
                        while (p < end) {
                            cjq_val_t doc;
                            cjq_parse_status_t pst = cjq_json_parse_one_ex(
                                &doc_arena, &p, end, cfg.jsonc, &doc, perr, sizeof(perr));
                            if (pst == CJQ_PARSE_EOF) {
                                break;
                            }
                            if (pst == CJQ_PARSE_ERR) {
                                print_parse_error(path, perr);
                                parse_ok = false;
                                exit_code = 5;
                                break;
                            }
                            if (!cjq_arr_push(&doc_arena, all, doc)) {
                                parse_ok = false;
                                exit_code = 5;
                                break;
                            }
                        }
                    }
                }
                if (parse_ok && cfg.raw_input && slurp_carry.len > 0) {
                    if (!cjq_arr_push(
                            &doc_arena, all,
                            make_raw_str_val(&doc_arena, slurp_carry.data, slurp_carry.len))) {
                        parse_ok = false;
                        exit_code = 5;
                    }
                }
                cjq_buf_destroy(&slurp_carry);
                if (parse_ok) {
                    if (cfg.slurp) {
                        exit_code = run_eval_one(ast, &doc_arena, globals, all, nullptr, nullptr, 0,
                                                 &es, &halted, &halt_code);
                    } else if (cfg.null_input) {
                        size_t idx = 0;
                        exit_code = run_eval_one(ast, &doc_arena, globals, cjq_null(),
                                                 all.u.arr->items, &idx, all.u.arr->len, &es,
                                                 &halted, &halt_code);
                    } else {
                        size_t idx = 0;
                        while (idx < all.u.arr->len && !halted && !es.pipe_broken &&
                               exit_code == 0) {
                            cjq_val_t cur = all.u.arr->items[idx++];
                            exit_code =
                                run_eval_one(ast, &doc_arena, globals, cur, all.u.arr->items, &idx,
                                             all.u.arr->len, &es, &halted, &halt_code);
                        }
                    }
                }
            }
        }
    slurp_cleanup:
        for (size_t i = 0; i < nfiles; ++i) {
            input_buf_destroy(&srcs[i]);
        }
        free(srcs);
    } else {
        // Streaming mode across 1 or more inputs (stdin if file_count == 0)
        size_t nfiles = (cfg.file_count == 0) ? 1 : cfg.file_count;
        cjq_buf_t raw_carry;
        cjq_buf_init(&raw_carry);
        for (size_t i = 0; i < nfiles && exit_code == 0 && !halted && !es.pipe_broken; ++i) {
            const char *path = (cfg.file_count == 0) ? "-" : cfg.files[i];
            int fd = -1;
            bool close_fd = false;
            if (strcmp(path, "-") == 0) {
                fd = STDIN_FILENO;
            } else {
                fd = open(path, O_RDONLY);
                if (fd < 0) {
                    fprintf(stderr, "cjq: Could not open %s: %s\n", path, strerror(errno));
                    had_open_err = true;
                    continue;
                }
                close_fd = true;
            }

            // True incremental line/doc streaming for `--stream` (bounded 256 KiB read() chunks
            // for both regular files and pipes/stdin, O(depth) memory!)
            struct stat st;
            bool is_reg = (fstat(fd, &st) == 0 && S_ISREG(st.st_mode));
            size_t file_size = is_reg && st.st_size > 0 ? (size_t)st.st_size : 0;
            if (cfg.stream && !cfg.raw_input) {
                if (!is_reg || file_size > 0) {
                    exit_code = run_json_stream_fd(fd, is_reg, path, ast, stream_plan_ptr,
                                                   &doc_arena, globals, &es, &halted, &halt_code,
                                                   &last_doc_rc, &had_open_err);
                }
                if (close_fd) {
                    close(fd);
                }
                continue;
            }
            if (cfg.unbuffered && !is_reg) {
                exit_code = run_unbuffered_stream_fd(fd, path, ast, &cfg, &doc_arena, globals, &es,
                                                     &halted, &halt_code);
                if (close_fd) {
                    close(fd);
                }
                continue;
            }

            // Fast-path direct fd streaming (256 KiB read() chunks for 1-thread/pipes/small files;
            // parallel pread() 256 KiB chunks per worker for >= 2 MiB NDJSON regular files!)
            cjq_buf_t unconsumed = {};
            if (!cfg.raw_input && fast_plan != nullptr) {
                if (!emit_flush(&es)) {
                    if (close_fd) {
                        close(fd);
                    }
                    if (es.had_error) {
                        exit_code = 5;
                    }
                    break;
                }
                bool handled = false;
                cjq_fast_result_t fres = {};
                if (is_reg && file_size == 0) {
                    handled = true;
                    fres.ok = true;
                } else if (is_reg && file_size >= CJQ_PARALLEL_THRESHOLD && cfg.threads != 1 &&
                           !cfg.unbuffered) {
                    handled = cjq_fast_exec_parallel_fd(fast_plan, fd, file_size, STDOUT_FILENO,
                                                        es.line_term, es.line_term_len, cfg.threads,
                                                        &fres);
                } else {
                    handled = cjq_fast_exec_stream_fd(fast_plan, fd, is_reg, STDOUT_FILENO,
                                                      es.line_term, es.line_term_len,
                                                      cfg.unbuffered, &unconsumed, &fres);
                }
                if (handled) {
                    if (close_fd) {
                        close(fd);
                    }
                    if (fres.emitted_any) {
                        es.emitted_any = true;
                        es.last_truthy = fres.last_truthy;
                    }
                    if (!fres.ok) {
                        if (path != nullptr && strcmp(path, "-") != 0) {
                            fprintf(stderr, "cjq: error in %s: %s\n", path,
                                    fres.err_msg[0] ? fres.err_msg : "runtime error");
                        } else {
                            fprintf(stderr, "cjq: error: %s\n",
                                    fres.err_msg[0] ? fres.err_msg : "runtime error");
                        }
                        last_doc_rc = 5;
                    } else {
                        last_doc_rc = 0;
                    }
                    continue;
                }
            }

            // Single-threaded general VM 256 KiB streaming read() for large regular NDJSON files
            // (keeps single-threaded RSS ~3 MiB even when filter uses full VM!)
            if (!cfg.raw_input && !cfg.stream && !cfg.jsonc && fast_plan == nullptr && is_reg &&
                file_size > 262144 && cfg.threads == 1) {
#ifdef __APPLE__
                (void)fcntl(fd, F_RDAHEAD, 1);
#elif defined(__linux__)
                (void)posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
#endif
                size_t cap = 262144;
                char *sbuf = (char *)malloc(cap);
                if (sbuf != nullptr) {
                    size_t filled = 0;
                    bool eof = false;
                    ssize_t r0 = -1;
                    do {
                        r0 = read(fd, sbuf, cap);
                    } while (r0 < 0 && errno == EINTR);
                    if (r0 > 0) {
                        filled = (size_t)r0;
                    } else if (r0 == 0) {
                        eof = true;
                    }
                    size_t start_off = 0;
                    if (filled >= 3 && (uint8_t)sbuf[0] == 0xEF && (uint8_t)sbuf[1] == 0xBB &&
                        (uint8_t)sbuf[2] == 0xBF) {
                        start_off = 3;
                    }
                    bool use_vm_stream = (r0 >= 0);
                    if (use_vm_stream && !eof) {
                        const char *fp = cjq_simd_skip_ws(sbuf + start_off, sbuf + filled);
                        const char *nl =
                            (fp < sbuf + filled)
                                ? cjq_simd_memchr(fp, '\n', (size_t)((sbuf + filled) - fp))
                                : nullptr;
                        if (nl == nullptr) {
                            use_vm_stream = false;
                        } else {
                            const char *ve = cjq_simd_skip_value(fp, nl);
                            if (ve == nullptr || cjq_simd_skip_ws(ve, nl) < nl) {
                                use_vm_stream = false;
                            }
                        }
                    }
                    if (use_vm_stream) {
                        char perr[256] = {};
                        for (;;) {
                            const char *cstart = sbuf + start_off;
                            const char *cend = nullptr;
                            if (eof) {
                                cend = sbuf + filled;
                            } else {
                                const char *lnl =
                                    cjq_simd_memrchr(cstart, '\n', filled - start_off);
                                if (lnl != nullptr) {
                                    cend = lnl + 1;
                                } else {
                                    if (filled == cap) {
                                        size_t ncap = cap * 2;
                                        char *nb = (char *)realloc(sbuf, ncap);
                                        if (nb == nullptr) {
                                            fprintf(stderr, "cjq: out of memory\n");
                                            exit_code = 5;
                                            break;
                                        }
                                        sbuf = nb;
                                        cap = ncap;
                                    }
                                    ssize_t rn = -1;
                                    do {
                                        rn = read(fd, sbuf + filled, cap - filled);
                                    } while (rn < 0 && errno == EINTR);
                                    if (rn <= 0) {
                                        eof = true;
                                    } else {
                                        filled += (size_t)rn;
                                    }
                                    continue;
                                }
                            }
                            const char *p = cstart;
                            bool carry = false;
                            while (p < cend) {
                                const char *vs = cjq_simd_skip_ws(p, cend);
                                if (vs >= cend) {
                                    p = cend;
                                    break;
                                }
                                const char *try_p = vs;
                                cjq_val_t doc;
                                cjq_parse_status_t pst = cjq_json_parse_one(
                                    &doc_arena, &try_p, cend, &doc, perr, sizeof(perr));
                                if (pst == CJQ_PARSE_EOF) {
                                    p = cend;
                                    break;
                                }
                                if (pst == CJQ_PARSE_ERR) {
                                    cjq_arena_reset(&doc_arena);
                                    if (!eof && try_p >= cend) {
                                        p = vs;
                                        carry = true;
                                        break;
                                    }
                                    (void)emit_flush(&es);
                                    print_parse_error(path, perr);
                                    exit_code = 5;
                                    break;
                                }
                                p = try_p;
                                bool prev_emitted = es.emitted_any;
                                bool prev_truthy = es.last_truthy;
                                int rc = run_eval_one(ast, &doc_arena, globals, doc, nullptr,
                                                      nullptr, 0, &es, &halted, &halt_code);
                                cjq_arena_reset(&doc_arena);
                                if (halted || es.pipe_broken) {
                                    exit_code = rc;
                                    break;
                                }
                                if (rc != 0) {
                                    es.emitted_any = prev_emitted;
                                    es.last_truthy = prev_truthy;
                                    last_doc_rc = rc;
                                } else {
                                    last_doc_rc = 0;
                                }
                            }
                            if (exit_code != 0 || halted || es.pipe_broken) {
                                break;
                            }
                            size_t consumed = (size_t)(p - sbuf);
                            if (consumed > 0) {
                                size_t rem = filled - consumed;
                                if (rem > 0) {
                                    memmove(sbuf, sbuf + consumed, rem);
                                }
                                filled = rem;
                                start_off = 0;
                            } else if (carry && filled == cap) {
                                size_t ncap = cap * 2;
                                char *nb = (char *)realloc(sbuf, ncap);
                                if (nb == nullptr) {
                                    fprintf(stderr, "cjq: out of memory\n");
                                    exit_code = 5;
                                    break;
                                }
                                sbuf = nb;
                                cap = ncap;
                            }
                            if (eof && !carry) {
                                break;
                            }
                            ssize_t rn = -1;
                            do {
                                rn = read(fd, sbuf + filled, cap - filled);
                            } while (rn < 0 && errno == EINTR);
                            if (rn < 0) {
                                fprintf(stderr, "cjq: read error: %s\n", strerror(errno));
                                exit_code = 2;
                                break;
                            }
                            if (rn == 0) {
                                eof = true;
                            } else {
                                filled += (size_t)rn;
                            }
                        }
                        free(sbuf);
                        if (close_fd) {
                            close(fd);
                        }
                        continue;
                    }
                    free(sbuf);
                    (void)lseek(fd, 0, SEEK_SET);
                }
            }

            input_buf_t ib = {};
            int open_rc = 0;
            bool ok = (unconsumed.data != nullptr) ? read_fd_rest(fd, &unconsumed, &ib)
                                                   : load_input_fd(fd, path, &ib, &open_rc);
            if (close_fd) {
                close(fd);
            }
            if (!ok) {
                had_open_err = true;
                continue;
            }
            if (cfg.raw_input) {
                exit_code = run_raw_lines_buf(ast, ib.data, ib.len, &raw_carry, &doc_arena, globals,
                                              &es, &halted, &halt_code, &last_doc_rc);
            } else {
                if (i > 0) {
                    cjq_arena_reset(&doc_arena);
                }
                exit_code = run_json_stream_buf(ast, fast_plan, &cfg, path, ib.data, ib.len,
                                                &doc_arena, globals, &es, &halted, &halt_code,
                                                &last_doc_rc);
            }
#if CJQ_FAST_EXIT_ALLOWED
            if (nfiles > 1 || cfg.raw_input) {
                input_buf_destroy(&ib);
            }
#else
            input_buf_destroy(&ib);
#endif
        }
        if (exit_code == 0 && cfg.raw_input && raw_carry.len > 0 && !halted && !es.pipe_broken) {
            cjq_val_t line_val = make_raw_str_val(&doc_arena, raw_carry.data, raw_carry.len);
            bool prev_emitted = es.emitted_any;
            bool prev_truthy = es.last_truthy;
            int rc = run_eval_one(ast, &doc_arena, globals, line_val, nullptr, nullptr, 0, &es,
                                  &halted, &halt_code);
            cjq_arena_reset(&doc_arena);
            if (rc != 0) {
                es.emitted_any = prev_emitted;
                es.last_truthy = prev_truthy;
                last_doc_rc = rc;
            } else {
                last_doc_rc = 0;
            }
        }
        cjq_buf_destroy(&raw_carry);
    }

    // Flush remaining buffered output
    if (!es.pipe_broken) {
        if (!emit_flush(&es) && es.had_error) {
            fprintf(stderr, "cjq: error: %s\n", es.err_msg[0] ? es.err_msg : "write error");
            exit_code = 5;
        }
    }

    // Determine final exit code
    if (halted) {
        exit_code = halt_code;
    } else if (had_open_err) {
        exit_code = 2;
    } else if (exit_code == 0 && last_doc_rc != 0) {
        exit_code = last_doc_rc;
    } else if (exit_code == 0 && cfg.exit_status) {
        if (!es.emitted_any) {
            exit_code = 4;
        } else if (es.last_truthy) {
            exit_code = 0;
        } else {
            exit_code = 1;
        }
    }

cleanup:
    (void)fflush(stdout);
    (void)fflush(stderr);

#if CJQ_FAST_EXIT_ALLOWED
#ifdef CJQ_ENABLE_BOLT
    if (getenv("CJQ_BOLT_INSTR") == nullptr) {
        _exit(exit_code);
    }
#else
    _exit(exit_code);
#endif
#endif

    cjq_fast_plan_destroy(fast_plan);
    cjq_buf_destroy(&es.out);
    cjq_arena_destroy(&doc_arena);
    cjq_arena_destroy(&ast_arena);
    cjq_arena_destroy(&globals_arena);
    cjq_config_destroy(&cfg);
    return exit_code;
}
