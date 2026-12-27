#include "bytecode.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *const k_builtin_globals[CAWK_SLOT_BUILTIN_COUNT] = {
    [CAWK_SLOT_FS] = "FS",
    [CAWK_SLOT_RS] = "RS",
    [CAWK_SLOT_OFS] = "OFS",
    [CAWK_SLOT_ORS] = "ORS",
    [CAWK_SLOT_OFMT] = "OFMT",
    [CAWK_SLOT_CONVFMT] = "CONVFMT",
    [CAWK_SLOT_SUBSEP] = "SUBSEP",
    [CAWK_SLOT_NR] = "NR",
    [CAWK_SLOT_FNR] = "FNR",
    [CAWK_SLOT_NF] = "NF",
    [CAWK_SLOT_FILENAME] = "FILENAME",
    [CAWK_SLOT_ARGC] = "ARGC",
    [CAWK_SLOT_RSTART] = "RSTART",
    [CAWK_SLOT_RLENGTH] = "RLENGTH",
    [CAWK_SLOT_ARGV] = "ARGV",
    [CAWK_SLOT_ENVIRON] = "ENVIRON",
};

typedef struct {
    uint32_t *breaks;
    uint32_t break_count;
    uint32_t break_cap;

    uint32_t *continues;
    uint32_t cont_count;
    uint32_t cont_cap;

    bool is_for_in;
} loop_ctx_t;

typedef struct {
    cawk_prog_t *prog;
    const cawk_ast_prog_t *ast;
    const cawk_func_def_t *cur_func;

    loop_ctx_t *loops;
    uint32_t loop_depth;
    uint32_t loop_cap;

    char *err_buf;
    size_t err_cap;
    bool had_error;
} compiler_t;

static void comp_error(compiler_t *cc, const char *fmt, ...) {
    if (cc->had_error) {
        return;
    }
    cc->had_error = true;
    if (cc->err_buf != nullptr && cc->err_cap > 0) {
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(cc->err_buf, cc->err_cap, fmt, ap);
        va_end(ap);
    }
}

int32_t cawk_prog_find_global(const cawk_prog_t *prog, const char *name, size_t len) {
    uint64_t h = cawk_hash_bytes(name, len);
    for (uint32_t i = 0; i < prog->global_count; ++i) {
        if (prog->globals[i].hash == h && prog->globals[i].len == len &&
            memcmp(prog->globals[i].name, name, len) == 0) {
            return (int32_t)i;
        }
    }
    return -1;
}

static uint16_t intern_global(compiler_t *cc, const char *name, size_t len) {
    cawk_prog_t *p = cc->prog;
    int32_t existing = cawk_prog_find_global(p, name, len);
    if (existing >= 0) {
        if (existing == CAWK_SLOT_ENVIRON) {
            p->uses_environ = true;
        }
        return (uint16_t)existing;
    }
    if (p->global_count >= UINT16_MAX) {
        comp_error(cc, "too many global variables");
        return 0;
    }
    if (p->global_count == p->global_cap) {
        uint32_t ncap = p->global_cap == 0 ? 64 : p->global_cap * 2;
        cawk_global_sym_t *ng =
            (cawk_global_sym_t *)realloc(p->globals, (size_t)ncap * sizeof(cawk_global_sym_t));
        if (ng == nullptr) {
            comp_error(cc, "out of memory");
            return 0;
        }
        p->globals = ng;
        p->global_cap = ncap;
    }
    char *copy = cawk_arena_strndup(&p->arena, name, len);
    if (copy == nullptr) {
        comp_error(cc, "out of memory");
        return 0;
    }
    uint16_t slot = (uint16_t)p->global_count++;
    p->globals[slot] = (cawk_global_sym_t){
        .name = copy,
        .len = (uint32_t)len,
        .hash = cawk_hash_bytes(name, len),
    };
    return slot;
}

static int32_t find_local_param(const cawk_func_def_t *fn, const char *name, size_t len) {
    if (fn == nullptr) {
        return -1;
    }
    for (uint32_t i = 0; i < fn->param_count; ++i) {
        if (fn->param_lens[i] == len && memcmp(fn->params[i], name, len) == 0) {
            return (int32_t)i;
        }
    }
    return -1;
}

static bool is_user_func_name(const cawk_ast_prog_t *ast, const char *name, size_t len) {
    if (ast == nullptr) {
        return false;
    }
    for (uint32_t i = 0; i < ast->func_count; ++i) {
        if (ast->funcs[i].name_len == len && memcmp(ast->funcs[i].name, name, len) == 0) {
            return true;
        }
    }
    return false;
}

static uint16_t resolve_var(compiler_t *cc, const char *name, size_t len, bool *out_is_local) {
    int32_t loc = find_local_param(cc->cur_func, name, len);
    if (loc >= 0) {
        *out_is_local = true;
        return (uint16_t)loc;
    }
    if (is_user_func_name(cc->ast, name, len)) {
        comp_error(cc, "can't use function %.*s as variable/array (context is %.*s)", (int)len,
                   name, (int)len, name);
        *out_is_local = false;
        return 0;
    }
    *out_is_local = false;
    return intern_global(cc, name, len);
}

static uint32_t emit(compiler_t *cc, uint8_t op, uint8_t flags, uint16_t a, uint32_t b) {
    cawk_prog_t *p = cc->prog;
    if (p->code_len == p->code_cap) {
        uint32_t ncap = p->code_cap == 0 ? 256 : p->code_cap * 2;
        cawk_ins_t *nc = (cawk_ins_t *)realloc(p->code, (size_t)ncap * sizeof(cawk_ins_t));
        if (nc == nullptr) {
            comp_error(cc, "out of memory");
            return 0;
        }
        p->code = nc;
        p->code_cap = ncap;
    }
    uint32_t ip = p->code_len++;
    p->code[ip] = (cawk_ins_t){.op = op, .flags = flags, .a = a, .b = b};
    return ip;
}

static void patch_jump(compiler_t *cc, uint32_t jmp_ip, uint32_t target_ip) {
    if (jmp_ip < cc->prog->code_len) {
        cc->prog->code[jmp_ip].b = target_ip;
    }
}

static uint32_t add_num_const(compiler_t *cc, double d) {
    cawk_prog_t *p = cc->prog;
    // Deduplicate identical bit-pattern numbers (preserving -0.0 vs +0.0)
    uint64_t bits = 0;
    memcpy(&bits, &d, sizeof(bits));
    for (uint32_t i = 0; i < p->num_count; ++i) {
        uint64_t ebits = 0;
        memcpy(&ebits, &p->nums[i], sizeof(ebits));
        if (ebits == bits) {
            return i;
        }
    }
    if (p->num_count == p->num_cap) {
        uint32_t ncap = p->num_cap == 0 ? 32 : p->num_cap * 2;
        double *nn = (double *)realloc(p->nums, (size_t)ncap * sizeof(double));
        if (nn == nullptr) {
            comp_error(cc, "out of memory");
            return 0;
        }
        p->nums = nn;
        p->num_cap = ncap;
    }
    uint32_t idx = p->num_count++;
    p->nums[idx] = d;
    return idx;
}

static uint32_t add_str_const(compiler_t *cc, const char *s, size_t len) {
    cawk_prog_t *p = cc->prog;
    uint64_t h = cawk_hash_bytes(s, len);
    for (uint32_t i = 0; i < p->str_count; ++i) {
        cawk_str_t *es = p->strs[i];
        if (es->hash == h && es->len == len && (len == 0 || memcmp(es->data, s, len) == 0)) {
            return i;
        }
    }
    if (p->str_count == p->str_cap) {
        uint32_t ncap = p->str_cap == 0 ? 32 : p->str_cap * 2;
        cawk_str_t **ns = (cawk_str_t **)realloc(p->strs, (size_t)ncap * sizeof(cawk_str_t *));
        if (ns == nullptr) {
            comp_error(cc, "out of memory");
            return 0;
        }
        p->strs = ns;
        p->str_cap = ncap;
    }
    cawk_str_t *cs = (len == 0) ? cawk_str_empty() : cawk_str_new(s, len);
    if (cs == nullptr) {
        comp_error(cc, "out of memory");
        return 0;
    }
    if (len > 0) {
        cs->refcnt = UINT32_MAX; // Immortal constant pool string (zero refcount traffic in VM)
    }
    uint32_t idx = p->str_count++;
    p->strs[idx] = cs;
    return idx;
}

static uint32_t add_regex_const(compiler_t *cc, const char *pat, size_t len) {
    cawk_prog_t *p = cc->prog;
    if (p->regex_count == p->regex_cap) {
        uint32_t ncap = p->regex_cap == 0 ? 16 : p->regex_cap * 2;
        cawk_regex_t **nr =
            (cawk_regex_t **)realloc(p->regexes, (size_t)ncap * sizeof(cawk_regex_t *));
        if (nr == nullptr) {
            comp_error(cc, "out of memory");
            return 0;
        }
        p->regexes = nr;
        p->regex_cap = ncap;
    }
    char re_err[256] = {0};
    cawk_regex_t *re = cawk_regex_compile(pat, len, re_err, sizeof(re_err));
    if (re == nullptr) {
        comp_error(cc, "invalid regex /%.*s/: %s", (int)len, pat, re_err);
        return 0;
    }
    uint32_t idx = p->regex_count++;
    p->regexes[idx] = re;
    return idx;
}

static bool is_const_field(const cawk_expr_t *e, uint32_t *out_idx) {
    if (e == nullptr || e->kind != CAWK_EXPR_FIELD) {
        return false;
    }
    const cawk_expr_t *idx = e->u.field.idx;
    if (idx == nullptr || idx->kind != CAWK_EXPR_NUM) {
        return false;
    }
    double d = idx->u.num;
    if (d < 0.0 || d > 1000000.0 || floor(d) != d) {
        return false;
    }
    *out_idx = (uint32_t)d;
    return true;
}

static uint8_t map_compound_op(cawk_op_t op) {
    switch (op) {
    case CAWK_OP_ADD:
        return CAWK_CO_ADD;
    case CAWK_OP_SUB:
        return CAWK_CO_SUB;
    case CAWK_OP_MUL:
        return CAWK_CO_MUL;
    case CAWK_OP_DIV:
        return CAWK_CO_DIV;
    case CAWK_OP_MOD:
        return CAWK_CO_MOD;
    case CAWK_OP_POW:
        return CAWK_CO_POW;
    default:
        return CAWK_CO_ADD;
    }
}

// ============================================================================
// Static Analysis Pass: field-splitting hints, max_const_field, NR-only check
// ============================================================================

typedef struct {
    bool needs_fields;
    uint32_t max_const_field;
    bool observes_record; // touches $0, $k, NF, bare print, 0-arg length, 2-arg sub, /re/, getline,
                          // or calls user func
    bool uses_environ;
    bool uses_nr_fnr;
    bool has_main_getline;
} analysis_t;

static void analyze_stmt(const cawk_stmt_t *s, const cawk_func_def_t *fn, analysis_t *an);
static void analyze_expr(const cawk_expr_t *e, const cawk_func_def_t *fn, bool is_write,
                         analysis_t *an);

static bool is_name_eq(const char *name, uint32_t len, const char *lit) {
    size_t l = strlen(lit);
    return len == l && memcmp(name, lit, l) == 0;
}

static void record_field_access(const cawk_expr_t *field_expr, const cawk_func_def_t *fn,
                                bool is_write, analysis_t *an) {
    an->observes_record = true;
    uint32_t k = 0;
    if (is_const_field(field_expr, &k)) {
        if (k == 0) {
            return;
        }
        an->needs_fields = true;
        if (is_write) {
            // Mutating $k (k >= 1) requires rebuilding $0 from all fields $1..$NF
            an->max_const_field = UINT32_MAX;
        } else if (an->max_const_field != UINT32_MAX && k > an->max_const_field) {
            an->max_const_field = k;
        }
    } else {
        an->needs_fields = true;
        an->max_const_field = UINT32_MAX;
        analyze_expr(field_expr->u.field.idx, fn, false, an);
    }
}

static void analyze_expr(const cawk_expr_t *e, const cawk_func_def_t *fn, bool is_write,
                         analysis_t *an) {
    if (e == nullptr) {
        return;
    }
    switch (e->kind) {
    case CAWK_EXPR_NUM:
    case CAWK_EXPR_STR:
        break;
    case CAWK_EXPR_REGEX:
        // Bare /regex/ matches against $0
        an->observes_record = true;
        break;
    case CAWK_EXPR_VAR:
        if (find_local_param(fn, e->u.var.name, e->u.var.len) < 0) {
            if (is_name_eq(e->u.var.name, e->u.var.len, "NF")) {
                an->needs_fields = true;
                an->max_const_field = UINT32_MAX;
                an->observes_record = true;
            } else if (is_name_eq(e->u.var.name, e->u.var.len, "ENVIRON")) {
                an->uses_environ = true;
            } else if (is_name_eq(e->u.var.name, e->u.var.len, "NR") ||
                       is_name_eq(e->u.var.name, e->u.var.len, "FNR")) {
                an->uses_nr_fnr = true;
            }
        }
        break;
    case CAWK_EXPR_FIELD:
        record_field_access(e, fn, is_write, an);
        break;
    case CAWK_EXPR_ARR_ELEM:
    case CAWK_EXPR_IN:
        if (find_local_param(fn, e->u.arr_elem.arr, e->u.arr_elem.arr_len) < 0 &&
            is_name_eq(e->u.arr_elem.arr, e->u.arr_elem.arr_len, "ENVIRON")) {
            an->uses_environ = true;
        }
        for (uint32_t i = 0; i < e->u.arr_elem.key_count; ++i) {
            analyze_expr(e->u.arr_elem.keys[i], fn, false, an);
        }
        break;
    case CAWK_EXPR_UNOP:
        analyze_expr(e->u.unop.arg, fn, false, an);
        break;
    case CAWK_EXPR_INCDEC:
        analyze_expr(e->u.incdec.target, fn, true, an);
        break;
    case CAWK_EXPR_BINOP:
        analyze_expr(e->u.binop.lhs, fn, false, an);
        if ((e->u.binop.op == CAWK_OP_MATCH || e->u.binop.op == CAWK_OP_NMATCH) &&
            e->u.binop.rhs != nullptr && e->u.binop.rhs->kind == CAWK_EXPR_REGEX) {
            // rhs is regex pattern, does not match $0
        } else {
            analyze_expr(e->u.binop.rhs, fn, false, an);
        }
        break;
    case CAWK_EXPR_TERNARY:
        analyze_expr(e->u.ternary.cond, fn, false, an);
        analyze_expr(e->u.ternary.t, fn, false, an);
        analyze_expr(e->u.ternary.f, fn, false, an);
        break;
    case CAWK_EXPR_ASSIGN:
        analyze_expr(e->u.assign.lhs, fn, true, an);
        analyze_expr(e->u.assign.rhs, fn, false, an);
        break;
    case CAWK_EXPR_CALL: {
        const char *nm = e->u.call.name;
        uint32_t nl = e->u.call.len;
        if (is_name_eq(nm, nl, "length")) {
            if (e->u.call.arg_count == 0) {
                an->observes_record = true;
            } else {
                analyze_expr(e->u.call.args[0], fn, false, an);
            }
        } else if (is_name_eq(nm, nl, "sub") || is_name_eq(nm, nl, "gsub")) {
            if (e->u.call.arg_count >= 1 && e->u.call.args[0]->kind != CAWK_EXPR_REGEX) {
                analyze_expr(e->u.call.args[0], fn, false, an);
            }
            if (e->u.call.arg_count >= 2) {
                analyze_expr(e->u.call.args[1], fn, false, an);
            }
            if (e->u.call.arg_count >= 3) {
                analyze_expr(e->u.call.args[2], fn, true, an);
            } else {
                an->observes_record = true;
            }
        } else if (is_name_eq(nm, nl, "match")) {
            if (e->u.call.arg_count >= 1) {
                analyze_expr(e->u.call.args[0], fn, false, an);
            }
            if (e->u.call.arg_count >= 2 && e->u.call.args[1]->kind != CAWK_EXPR_REGEX) {
                analyze_expr(e->u.call.args[1], fn, false, an);
            }
        } else if (is_name_eq(nm, nl, "split")) {
            if (e->u.call.arg_count >= 1) {
                analyze_expr(e->u.call.args[0], fn, false, an);
            }
            if (e->u.call.arg_count >= 3 && e->u.call.args[2]->kind != CAWK_EXPR_REGEX) {
                analyze_expr(e->u.call.args[2], fn, false, an);
            }
        } else {
            bool is_bi = is_name_eq(nm, nl, "substr") || is_name_eq(nm, nl, "index") ||
                         is_name_eq(nm, nl, "sprintf") || is_name_eq(nm, nl, "tolower") ||
                         is_name_eq(nm, nl, "toupper") || is_name_eq(nm, nl, "sin") ||
                         is_name_eq(nm, nl, "cos") || is_name_eq(nm, nl, "atan2") ||
                         is_name_eq(nm, nl, "exp") || is_name_eq(nm, nl, "log") ||
                         is_name_eq(nm, nl, "sqrt") || is_name_eq(nm, nl, "int") ||
                         is_name_eq(nm, nl, "rand") || is_name_eq(nm, nl, "srand") ||
                         is_name_eq(nm, nl, "system") || is_name_eq(nm, nl, "close") ||
                         is_name_eq(nm, nl, "fflush") || is_name_eq(nm, nl, "systime") ||
                         is_name_eq(nm, nl, "mktime") || is_name_eq(nm, nl, "strftime");
            if (!is_bi) {
                // Conservative: user function might observe $0/$k/NF/NR or call getline
                an->observes_record = true;
                an->uses_nr_fnr = true;
                an->has_main_getline = true;
            }
            for (uint32_t i = 0; i < e->u.call.arg_count; ++i) {
                analyze_expr(e->u.call.args[i], fn, false, an);
            }
        }
        break;
    }
    case CAWK_EXPR_GETLINE:
        an->observes_record = true;
        if (e->u.getline.redir == CAWK_REDIR_NONE) {
            an->has_main_getline = true;
            an->uses_nr_fnr = true;
        }
        if (e->u.getline.target != nullptr) {
            analyze_expr(e->u.getline.target, fn, true, an);
        }
        if (e->u.getline.source != nullptr) {
            analyze_expr(e->u.getline.source, fn, false, an);
        }
        break;
    }
}

static void analyze_stmt(const cawk_stmt_t *s, const cawk_func_def_t *fn, analysis_t *an) {
    if (s == nullptr) {
        return;
    }
    switch (s->kind) {
    case CAWK_STMT_EMPTY:
    case CAWK_STMT_BREAK:
    case CAWK_STMT_CONTINUE:
    case CAWK_STMT_NEXT:
    case CAWK_STMT_NEXTFILE:
        break;
    case CAWK_STMT_BLOCK:
        for (uint32_t i = 0; i < s->u.block.count; ++i) {
            analyze_stmt(s->u.block.stmts[i], fn, an);
        }
        break;
    case CAWK_STMT_EXPR:
    case CAWK_STMT_EXIT:
    case CAWK_STMT_RETURN:
        analyze_expr(s->u.expr.expr, fn, false, an);
        break;
    case CAWK_STMT_PRINT:
        if (s->u.print.arg_count == 0) {
            an->observes_record = true;
        }
        for (uint32_t i = 0; i < s->u.print.arg_count; ++i) {
            analyze_expr(s->u.print.args[i], fn, false, an);
        }
        analyze_expr(s->u.print.redir_target, fn, false, an);
        break;
    case CAWK_STMT_PRINTF:
        for (uint32_t i = 0; i < s->u.print.arg_count; ++i) {
            analyze_expr(s->u.print.args[i], fn, false, an);
        }
        analyze_expr(s->u.print.redir_target, fn, false, an);
        break;
    case CAWK_STMT_IF:
        analyze_expr(s->u.if_s.cond, fn, false, an);
        analyze_stmt(s->u.if_s.then_s, fn, an);
        analyze_stmt(s->u.if_s.else_s, fn, an);
        break;
    case CAWK_STMT_WHILE:
    case CAWK_STMT_DO_WHILE:
        analyze_expr(s->u.loop.cond, fn, false, an);
        analyze_stmt(s->u.loop.body, fn, an);
        break;
    case CAWK_STMT_FOR:
        analyze_stmt(s->u.for_s.init, fn, an);
        analyze_expr(s->u.for_s.cond, fn, false, an);
        analyze_stmt(s->u.for_s.post, fn, an);
        analyze_stmt(s->u.for_s.body, fn, an);
        break;
    case CAWK_STMT_FOR_IN:
        if (find_local_param(fn, s->u.for_in.arr, s->u.for_in.arr_len) < 0 &&
            is_name_eq(s->u.for_in.arr, s->u.for_in.arr_len, "ENVIRON")) {
            an->uses_environ = true;
        }
        analyze_stmt(s->u.for_in.body, fn, an);
        break;
    case CAWK_STMT_DELETE:
        if (find_local_param(fn, s->u.del.arr, s->u.del.arr_len) < 0 &&
            is_name_eq(s->u.del.arr, s->u.del.arr_len, "ENVIRON")) {
            an->uses_environ = true;
        }
        for (uint32_t i = 0; i < s->u.del.key_count; ++i) {
            analyze_expr(s->u.del.keys[i], fn, false, an);
        }
        break;
    }
}

// ============================================================================
// Loop Break / Continue Context Helpers
// ============================================================================

static bool push_loop(compiler_t *cc, bool is_for_in) {
    if (cc->loop_depth == cc->loop_cap) {
        uint32_t ncap = cc->loop_cap == 0 ? 16 : cc->loop_cap * 2;
        loop_ctx_t *nl = (loop_ctx_t *)realloc(cc->loops, (size_t)ncap * sizeof(loop_ctx_t));
        if (nl == nullptr) {
            comp_error(cc, "out of memory");
            return false;
        }
        cc->loops = nl;
        cc->loop_cap = ncap;
    }
    cc->loops[cc->loop_depth++] = (loop_ctx_t){.is_for_in = is_for_in};
    return true;
}

static void add_patch(compiler_t *cc, uint32_t **arr, uint32_t *count, uint32_t *cap, uint32_t ip) {
    if (*count == *cap) {
        uint32_t ncap = *cap == 0 ? 8 : (*cap) * 2;
        uint32_t *na = (uint32_t *)realloc(*arr, (size_t)ncap * sizeof(uint32_t));
        if (na == nullptr) {
            comp_error(cc, "out of memory");
            return;
        }
        *arr = na;
        *cap = ncap;
    }
    (*arr)[(*count)++] = ip;
}

static void pop_loop(compiler_t *cc, uint32_t cont_target, uint32_t break_target) {
    loop_ctx_t *ctx = &cc->loops[--cc->loop_depth];
    for (uint32_t i = 0; i < ctx->cont_count; ++i) {
        patch_jump(cc, ctx->continues[i], cont_target);
    }
    for (uint32_t i = 0; i < ctx->break_count; ++i) {
        patch_jump(cc, ctx->breaks[i], break_target);
    }
    free(ctx->breaks);
    free(ctx->continues);
}

// ============================================================================
// Expression & Statement Code Generation
// ============================================================================

static void compile_expr(compiler_t *cc, const cawk_expr_t *e, bool discard);
static void compile_stmt(compiler_t *cc, const cawk_stmt_t *s);

static void compile_arr_key(compiler_t *cc, cawk_expr_t *const *keys, uint32_t key_count) {
    for (uint32_t i = 0; i < key_count; ++i) {
        compile_expr(cc, keys[i], false);
    }
    if (key_count > 1) {
        if (key_count > UINT16_MAX) {
            comp_error(cc, "too many array subscripts");
            return;
        }
        emit(cc, OP_JOIN_KEYS, 0, (uint16_t)key_count, 0);
    }
}

static void flatten_concat(const cawk_expr_t *e, const cawk_expr_t **out, uint32_t *count,
                           uint32_t max_n) {
    if (e->kind == CAWK_EXPR_BINOP && e->u.binop.op == CAWK_OP_CONCAT && *count + 1 < max_n) {
        flatten_concat(e->u.binop.lhs, out, count, max_n - 1);
        flatten_concat(e->u.binop.rhs, out, count, max_n);
    } else {
        out[(*count)++] = e;
    }
}

static uint32_t add_call_site(compiler_t *cc, const cawk_expr_t *call_expr) {
    cawk_prog_t *p = cc->prog;
    uint32_t argc = call_expr->u.call.arg_count;
    if (argc > UINT16_MAX) {
        comp_error(cc, "too many function arguments");
        return 0;
    }
    if (p->call_site_count == p->call_site_cap) {
        uint32_t ncap = p->call_site_cap == 0 ? 16 : p->call_site_cap * 2;
        cawk_call_site_t *ncs =
            (cawk_call_site_t *)realloc(p->call_sites, (size_t)ncap * sizeof(cawk_call_site_t));
        if (ncs == nullptr) {
            comp_error(cc, "out of memory");
            return 0;
        }
        p->call_sites = ncs;
        p->call_site_cap = ncap;
    }
    uint32_t desc_off = p->arg_desc_count;
    if (p->arg_desc_count + argc > p->arg_desc_cap) {
        uint32_t ncap = p->arg_desc_cap == 0 ? 32 : p->arg_desc_cap * 2;
        while (ncap < p->arg_desc_count + argc) {
            ncap *= 2;
        }
        cawk_arg_desc_t *nad =
            (cawk_arg_desc_t *)realloc(p->arg_descs, (size_t)ncap * sizeof(cawk_arg_desc_t));
        if (nad == nullptr) {
            comp_error(cc, "out of memory");
            return 0;
        }
        p->arg_descs = nad;
        p->arg_desc_cap = ncap;
    }

    for (uint32_t i = 0; i < argc; ++i) {
        const cawk_expr_t *arg = call_expr->u.call.args[i];
        cawk_arg_desc_t desc = {.kind = CAWK_ARG_EXPR, .slot = 0};
        if (arg->kind == CAWK_EXPR_VAR && !arg->paren) {
            bool is_local = false;
            uint16_t slot = resolve_var(cc, arg->u.var.name, arg->u.var.len, &is_local);
            desc.kind = is_local ? CAWK_ARG_LOCAL : CAWK_ARG_GLOBAL;
            desc.slot = slot;
        }
        p->arg_descs[p->arg_desc_count++] = desc;
    }

    uint32_t cs_id = p->call_site_count++;
    p->call_sites[cs_id] = (cawk_call_site_t){
        .desc_offset = desc_off,
        .arg_count = (uint16_t)argc,
    };
    return cs_id;
}

static bool compile_builtin_call(compiler_t *cc, const cawk_expr_t *e) {
    const char *nm = e->u.call.name;
    uint32_t nl = e->u.call.len;
    uint32_t argc = e->u.call.arg_count;
    cawk_expr_t *const *args = e->u.call.args;

    if (is_name_eq(nm, nl, "length")) {
        if (argc == 0) {
            emit(cc, OP_LENGTH, CAWK_LEN_DOLLAR0, 0, 0);
        } else if (argc == 1) {
            if (args[0]->kind == CAWK_EXPR_VAR) {
                bool is_local = false;
                uint16_t slot =
                    resolve_var(cc, args[0]->u.var.name, args[0]->u.var.len, &is_local);
                emit(cc, OP_LENGTH, is_local ? CAWK_LEN_LOCAL : CAWK_LEN_GLOBAL, slot, 0);
            } else {
                compile_expr(cc, args[0], false);
                emit(cc, OP_LENGTH, CAWK_LEN_EXPR, 0, 0);
            }
        } else {
            comp_error(cc, "length() too many arguments");
        }
        return true;
    }

    if (is_name_eq(nm, nl, "split")) {
        if (argc < 2 || argc > 3) {
            comp_error(cc, "split() expects 2 or 3 arguments");
            return true;
        }
        if (args[1]->kind != CAWK_EXPR_VAR || args[1]->paren) {
            comp_error(cc, "split() second argument must be an array variable");
            return true;
        }
        bool is_local = false;
        uint16_t arr_slot = resolve_var(cc, args[1]->u.var.name, args[1]->u.var.len, &is_local);
        compile_expr(cc, args[0], false);
        uint8_t flags = is_local ? CAWK_SPL_LOCAL : 0;
        uint32_t re_idx = 0;
        if (argc == 3) {
            flags |= CAWK_SPL_HAS_SEP;
            if (args[2]->kind == CAWK_EXPR_REGEX) {
                flags |= CAWK_SPL_CONST_RE;
                re_idx = add_regex_const(cc, args[2]->u.str.ptr, args[2]->u.str.len);
            } else {
                compile_expr(cc, args[2], false);
            }
        }
        emit(cc, OP_SPLIT, flags, arr_slot, re_idx);
        return true;
    }

    if (is_name_eq(nm, nl, "sub") || is_name_eq(nm, nl, "gsub")) {
        if (argc < 2 || argc > 3) {
            comp_error(cc, "%.*s() expects 2 or 3 arguments", (int)nl, nm);
            return true;
        }
        uint8_t flags = is_name_eq(nm, nl, "gsub") ? CAWK_SUB_GLOBAL : 0;
        uint32_t re_idx = 0;
        if (args[0]->kind == CAWK_EXPR_REGEX) {
            flags |= CAWK_SUB_CONST_RE;
            re_idx = add_regex_const(cc, args[0]->u.str.ptr, args[0]->u.str.len);
        } else {
            compile_expr(cc, args[0], false);
        }
        compile_expr(cc, args[1], false);

        uint16_t slot = 0;
        if (argc == 2) {
            flags |= CAWK_TGT_DOLLAR0;
        } else {
            const cawk_expr_t *tgt = args[2];
            if (tgt->kind == CAWK_EXPR_VAR) {
                bool is_local = false;
                slot = resolve_var(cc, tgt->u.var.name, tgt->u.var.len, &is_local);
                flags |= is_local ? CAWK_TGT_LOCAL : CAWK_TGT_GLOBAL;
            } else if (tgt->kind == CAWK_EXPR_FIELD) {
                uint32_t k = 0;
                if (is_const_field(tgt, &k) && k == 0) {
                    flags |= CAWK_TGT_DOLLAR0;
                } else {
                    compile_expr(cc, tgt->u.field.idx, false);
                    flags |= CAWK_TGT_FIELD;
                }
            } else if (tgt->kind == CAWK_EXPR_ARR_ELEM) {
                bool is_local = false;
                slot = resolve_var(cc, tgt->u.arr_elem.arr, tgt->u.arr_elem.arr_len, &is_local);
                compile_arr_key(cc, tgt->u.arr_elem.keys, tgt->u.arr_elem.key_count);
                flags |= is_local ? CAWK_TGT_ARR_LOCAL : CAWK_TGT_ARR_GLOBAL;
            } else {
                comp_error(cc,
                           "syntax error: %.*s() target must be a variable, field, or array element",
                           (int)nl, nm);
                return true;
            }
        }
        emit(cc, OP_SUB_GSUB, flags, slot, re_idx);
        return true;
    }

    if (is_name_eq(nm, nl, "match")) {
        if (argc != 2) {
            comp_error(cc, "match() expects 2 arguments");
            return true;
        }
        compile_expr(cc, args[0], false);
        if (args[1]->kind == CAWK_EXPR_REGEX) {
            uint32_t re_idx = add_regex_const(cc, args[1]->u.str.ptr, args[1]->u.str.len);
            emit(cc, OP_BUILTIN, 0, CAWK_BI_MATCH_CONST, re_idx);
        } else {
            compile_expr(cc, args[1], false);
            emit(cc, OP_BUILTIN, 0, CAWK_BI_MATCH_DYN, 2);
        }
        return true;
    }

    typedef struct {
        const char *name;
        cawk_builtin_id_t id;
        uint8_t min_args;
        uint8_t max_args;
    } bi_desc_t;

    static const bi_desc_t k_builtins[] = {
        {"substr", CAWK_BI_SUBSTR, 2, 3},   {"index", CAWK_BI_INDEX, 2, 2},
        {"sprintf", CAWK_BI_SPRINTF, 1, 255}, {"tolower", CAWK_BI_TOLOWER, 1, 1},
        {"toupper", CAWK_BI_TOUPPER, 1, 1}, {"sin", CAWK_BI_SIN, 1, 1},
        {"cos", CAWK_BI_COS, 1, 1},         {"atan2", CAWK_BI_ATAN2, 2, 2},
        {"exp", CAWK_BI_EXP, 1, 1},         {"log", CAWK_BI_LOG, 1, 1},
        {"sqrt", CAWK_BI_SQRT, 1, 1},       {"int", CAWK_BI_INT, 1, 1},
        {"rand", CAWK_BI_RAND, 0, 0},       {"srand", CAWK_BI_SRAND, 0, 1},
        {"system", CAWK_BI_SYSTEM, 1, 1},   {"close", CAWK_BI_CLOSE, 1, 1},
        {"fflush", CAWK_BI_FFLUSH, 0, 1},   {"systime", CAWK_BI_SYSTIME, 0, 0},
        {"mktime", CAWK_BI_MKTIME, 1, 2},   {"strftime", CAWK_BI_STRFTIME, 0, 3},
    };

    for (size_t i = 0; i < sizeof(k_builtins) / sizeof(k_builtins[0]); ++i) {
        if (is_name_eq(nm, nl, k_builtins[i].name)) {
            if (argc < k_builtins[i].min_args ||
                (k_builtins[i].max_args != 255 && argc > k_builtins[i].max_args)) {
                if (k_builtins[i].id == CAWK_BI_ATAN2) {
                    comp_error(cc, "atan2() requires two arguments");
                } else {
                    comp_error(cc, "%s() wrong number of arguments (%u)", k_builtins[i].name,
                               argc);
                }
                return true;
            }
            for (uint32_t j = 0; j < argc; ++j) {
                compile_expr(cc, args[j], false);
            }
            emit(cc, OP_BUILTIN, 0, (uint16_t)k_builtins[i].id, argc);
            return true;
        }
    }

    return false;
}

static bool try_emit_super_expr(compiler_t *cc, const cawk_expr_t *e) {
    // Only emit super-instructions when statement result is discarded and outside local shadowing.
    if (e->kind == CAWK_EXPR_ASSIGN && e->u.assign.compound &&
        (e->u.assign.op == CAWK_OP_ADD || e->u.assign.op == CAWK_OP_SUB)) {
        uint8_t sub_flag = (e->u.assign.op == CAWK_OP_SUB) ? CAWK_F_SUB : 0;
        const cawk_expr_t *lhs = e->u.assign.lhs;
        const cawk_expr_t *rhs = e->u.assign.rhs;
        uint32_t vf = 0;
        if (!is_const_field(rhs, &vf) || vf < 1) {
            return false;
        }

        // Pattern 1: sum += $3 (user global scalar)
        if (lhs->kind == CAWK_EXPR_VAR) {
            bool is_local = false;
            uint16_t slot = resolve_var(cc, lhs->u.var.name, lhs->u.var.len, &is_local);
            if (!is_local && slot >= CAWK_SLOT_BUILTIN_COUNT) {
                emit(cc, OP_ADD_FIELD_TO_VAR, sub_flag, slot, vf);
                return true;
            }
        }

        // Pattern 3: sum[$1] += $3 (user global array, single const field key)
        if (lhs->kind == CAWK_EXPR_ARR_ELEM && lhs->u.arr_elem.key_count == 1 && vf < 65536) {
            uint32_t kf = 0;
            if (is_const_field(lhs->u.arr_elem.keys[0], &kf) && kf < 65536) {
                bool is_local = false;
                uint16_t slot =
                    resolve_var(cc, lhs->u.arr_elem.arr, lhs->u.arr_elem.arr_len, &is_local);
                if (!is_local && slot >= CAWK_SLOT_BUILTIN_COUNT) {
                    emit(cc, OP_ARR_ADD_FIELD, sub_flag, slot, (kf << 16) | vf);
                    return true;
                }
            }
        }
    }

    // Pattern 2: count[$1]++ / count[$1]-- (user global array, single const field key)
    if (e->kind == CAWK_EXPR_INCDEC && e->u.incdec.target->kind == CAWK_EXPR_ARR_ELEM) {
        const cawk_expr_t *tgt = e->u.incdec.target;
        if (tgt->u.arr_elem.key_count == 1) {
            uint32_t kf = 0;
            if (is_const_field(tgt->u.arr_elem.keys[0], &kf)) {
                bool is_local = false;
                uint16_t slot =
                    resolve_var(cc, tgt->u.arr_elem.arr, tgt->u.arr_elem.arr_len, &is_local);
                if (!is_local && slot >= CAWK_SLOT_BUILTIN_COUNT) {
                    uint8_t flags = e->u.incdec.is_inc ? CAWK_F_INC : 0;
                    emit(cc, OP_ARR_INC_FIELD, flags, slot, kf);
                    return true;
                }
            }
        }
    }

    return false;
}

static void compile_expr(compiler_t *cc, const cawk_expr_t *e, bool discard) {
    if (cc->had_error || e == nullptr) {
        return;
    }

    if (discard && try_emit_super_expr(cc, e)) {
        return;
    }

    switch (e->kind) {
    case CAWK_EXPR_NUM:
        if (!discard) {
            uint32_t idx = add_num_const(cc, e->u.num);
            emit(cc, OP_PUSH_NUM, 0, 0, idx);
        }
        return;

    case CAWK_EXPR_STR:
        if (!discard) {
            uint32_t idx = add_str_const(cc, e->u.str.ptr, e->u.str.len);
            emit(cc, OP_PUSH_STR, 0, 0, idx);
        }
        return;

    case CAWK_EXPR_REGEX:
        if (!discard) {
            uint32_t idx = add_regex_const(cc, e->u.str.ptr, e->u.str.len);
            emit(cc, OP_MATCH_DOLLAR0, 0, 0, idx);
        }
        return;

    case CAWK_EXPR_VAR:
        if (!discard) {
            bool is_local = false;
            uint16_t slot = resolve_var(cc, e->u.var.name, e->u.var.len, &is_local);
            emit(cc, is_local ? OP_LOAD_LOCAL : OP_LOAD_GLOBAL, 0, slot, 0);
        }
        return;

    case CAWK_EXPR_FIELD: {
        uint32_t k = 0;
        if (is_const_field(e, &k)) {
            if (!discard) {
                if (k == 0) {
                    emit(cc, OP_LOAD_FIELD0, 0, 0, 0);
                } else {
                    emit(cc, OP_LOAD_FIELD_CONST, 0, 0, k);
                }
            }
        } else {
            compile_expr(cc, e->u.field.idx, discard);
            if (!discard) {
                emit(cc, OP_LOAD_FIELD, 0, 0, 0);
            }
        }
        return;
    }

    case CAWK_EXPR_ARR_ELEM: {
        // NOTE: In POSIX AWK, evaluating a[k] even when discarded MUST create a[k] if absent!
        bool is_local = false;
        uint16_t slot = resolve_var(cc, e->u.arr_elem.arr, e->u.arr_elem.arr_len, &is_local);
        compile_arr_key(cc, e->u.arr_elem.keys, e->u.arr_elem.key_count);
        emit(cc, OP_ARR_GET, is_local ? CAWK_F_LOCAL : 0, slot, 0);
        if (discard) {
            emit(cc, OP_POP, 0, 0, 0);
        }
        return;
    }

    case CAWK_EXPR_IN: {
        bool is_local = false;
        uint16_t slot = resolve_var(cc, e->u.arr_elem.arr, e->u.arr_elem.arr_len, &is_local);
        compile_arr_key(cc, e->u.arr_elem.keys, e->u.arr_elem.key_count);
        emit(cc, OP_ARR_IN, is_local ? CAWK_F_LOCAL : 0, slot, 0);
        if (discard) {
            emit(cc, OP_POP, 0, 0, 0);
        }
        return;
    }

    case CAWK_EXPR_UNOP:
        if (e->u.unop.op == CAWK_OP_NOT && e->u.unop.arg->kind == CAWK_EXPR_REGEX) {
            if (!discard) {
                uint32_t idx =
                    add_regex_const(cc, e->u.unop.arg->u.str.ptr, e->u.unop.arg->u.str.len);
                emit(cc, OP_MATCH_DOLLAR0, CAWK_F_NEGATE, 0, idx);
            }
            return;
        }
        compile_expr(cc, e->u.unop.arg, discard);
        if (!discard) {
            if (e->u.unop.op == CAWK_OP_NOT) {
                emit(cc, OP_NOT, 0, 0, 0);
            } else if (e->u.unop.op == CAWK_OP_NEG) {
                emit(cc, OP_NEG, 0, 0, 0);
            } else {
                emit(cc, OP_POS, 0, 0, 0);
            }
        }
        return;

    case CAWK_EXPR_INCDEC: {
        uint8_t flags = (e->u.incdec.is_inc ? CAWK_F_INC : 0) |
                        (e->u.incdec.is_post ? CAWK_F_POST : 0) | (discard ? CAWK_F_POP : 0);
        const cawk_expr_t *tgt = e->u.incdec.target;
        if (tgt->kind == CAWK_EXPR_VAR) {
            bool is_local = false;
            uint16_t slot = resolve_var(cc, tgt->u.var.name, tgt->u.var.len, &is_local);
            emit(cc, is_local ? OP_INCDEC_LOCAL : OP_INCDEC_GLOBAL, flags, slot, 0);
        } else if (tgt->kind == CAWK_EXPR_FIELD) {
            compile_expr(cc, tgt->u.field.idx, false);
            emit(cc, OP_INCDEC_FIELD, flags, 0, 0);
        } else if (tgt->kind == CAWK_EXPR_ARR_ELEM) {
            bool is_local = false;
            uint16_t slot =
                resolve_var(cc, tgt->u.arr_elem.arr, tgt->u.arr_elem.arr_len, &is_local);
            compile_arr_key(cc, tgt->u.arr_elem.keys, tgt->u.arr_elem.key_count);
            emit(cc, OP_INCDEC_ARR, (uint8_t)(flags | (is_local ? CAWK_F_LOCAL : 0)), slot, 0);
        } else {
            comp_error(cc, "invalid increment/decrement target");
        }
        return;
    }

    case CAWK_EXPR_BINOP: {
        cawk_op_t op = e->u.binop.op;
        if (op == CAWK_OP_AND) {
            compile_expr(cc, e->u.binop.lhs, false);
            uint32_t j_short = emit(cc, OP_AND_SHORT, 0, 0, 0);
            compile_expr(cc, e->u.binop.rhs, false);
            emit(cc, OP_TO_BOOL, 0, 0, 0);
            patch_jump(cc, j_short, cc->prog->code_len);
            if (discard) {
                emit(cc, OP_POP, 0, 0, 0);
            }
            return;
        }
        if (op == CAWK_OP_OR) {
            compile_expr(cc, e->u.binop.lhs, false);
            uint32_t j_short = emit(cc, OP_OR_SHORT, 0, 0, 0);
            compile_expr(cc, e->u.binop.rhs, false);
            emit(cc, OP_TO_BOOL, 0, 0, 0);
            patch_jump(cc, j_short, cc->prog->code_len);
            if (discard) {
                emit(cc, OP_POP, 0, 0, 0);
            }
            return;
        }
        if (op == CAWK_OP_MATCH || op == CAWK_OP_NMATCH) {
            uint8_t neg = (op == CAWK_OP_NMATCH) ? CAWK_F_NEGATE : 0;
            compile_expr(cc, e->u.binop.lhs, false);
            if (e->u.binop.rhs->kind == CAWK_EXPR_REGEX) {
                uint32_t re_idx =
                    add_regex_const(cc, e->u.binop.rhs->u.str.ptr, e->u.binop.rhs->u.str.len);
                emit(cc, OP_MATCH_CONST, neg, 0, re_idx);
            } else {
                compile_expr(cc, e->u.binop.rhs, false);
                emit(cc, OP_MATCH_DYN, neg, 0, 0);
            }
            if (discard) {
                emit(cc, OP_POP, 0, 0, 0);
            }
            return;
        }
        if (op == CAWK_OP_CONCAT) {
            const cawk_expr_t *parts[64];
            uint32_t n = 0;
            flatten_concat(e, parts, &n, 64);
            for (uint32_t i = 0; i < n; ++i) {
                compile_expr(cc, parts[i], false);
            }
            if (n == 2) {
                emit(cc, OP_CONCAT, 0, 0, 0);
            } else if (n > 2) {
                emit(cc, OP_CONCAT_N, 0, (uint16_t)n, 0);
            }
            if (discard) {
                emit(cc, OP_POP, 0, 0, 0);
            }
            return;
        }

        compile_expr(cc, e->u.binop.lhs, false);
        compile_expr(cc, e->u.binop.rhs, false);
        uint8_t bc = OP_ADD;
        switch (op) {
        case CAWK_OP_ADD: bc = OP_ADD; break;
        case CAWK_OP_SUB: bc = OP_SUB; break;
        case CAWK_OP_MUL: bc = OP_MUL; break;
        case CAWK_OP_DIV: bc = OP_DIV; break;
        case CAWK_OP_MOD: bc = OP_MOD; break;
        case CAWK_OP_POW: bc = OP_POW; break;
        case CAWK_OP_EQ:  bc = OP_EQ;  break;
        case CAWK_OP_NE:  bc = OP_NE;  break;
        case CAWK_OP_LT:  bc = OP_LT;  break;
        case CAWK_OP_LE:  bc = OP_LE;  break;
        case CAWK_OP_GT:  bc = OP_GT;  break;
        case CAWK_OP_GE:  bc = OP_GE;  break;
        default:
            comp_error(cc, "unsupported binary operator");
            return;
        }
        emit(cc, bc, 0, 0, 0);
        if (discard) {
            emit(cc, OP_POP, 0, 0, 0);
        }
        return;
    }

    case CAWK_EXPR_TERNARY: {
        compile_expr(cc, e->u.ternary.cond, false);
        uint32_t j_false = emit(cc, OP_JMP_IF_FALSE, 0, 0, 0);
        compile_expr(cc, e->u.ternary.t, discard);
        uint32_t j_end = emit(cc, OP_JMP, 0, 0, 0);
        patch_jump(cc, j_false, cc->prog->code_len);
        compile_expr(cc, e->u.ternary.f, discard);
        patch_jump(cc, j_end, cc->prog->code_len);
        return;
    }

    case CAWK_EXPR_ASSIGN: {
        const cawk_expr_t *lhs = e->u.assign.lhs;
        const cawk_expr_t *rhs = e->u.assign.rhs;
        if (!e->u.assign.compound) {
            uint8_t pop_f = discard ? CAWK_F_POP : 0;
            if (lhs->kind == CAWK_EXPR_VAR) {
                bool is_local = false;
                uint16_t slot = resolve_var(cc, lhs->u.var.name, lhs->u.var.len, &is_local);
                compile_expr(cc, rhs, false);
                emit(cc, is_local ? OP_STORE_LOCAL : OP_STORE_GLOBAL, pop_f, slot, 0);
            } else if (lhs->kind == CAWK_EXPR_FIELD) {
                uint32_t k = 0;
                if (is_const_field(lhs, &k) && k == 0) {
                    compile_expr(cc, rhs, false);
                    emit(cc, OP_STORE_FIELD0, pop_f, 0, 0);
                } else {
                    compile_expr(cc, lhs->u.field.idx, false);
                    compile_expr(cc, rhs, false);
                    emit(cc, OP_STORE_FIELD, pop_f, 0, 0);
                }
            } else if (lhs->kind == CAWK_EXPR_ARR_ELEM) {
                bool is_local = false;
                uint16_t slot =
                    resolve_var(cc, lhs->u.arr_elem.arr, lhs->u.arr_elem.arr_len, &is_local);
                compile_arr_key(cc, lhs->u.arr_elem.keys, lhs->u.arr_elem.key_count);
                compile_expr(cc, rhs, false);
                emit(cc, OP_ARR_SET, (uint8_t)(pop_f | (is_local ? CAWK_F_LOCAL : 0)), slot, 0);
            } else {
                comp_error(cc, "invalid assignment target");
            }
        } else {
            uint8_t cflags = (uint8_t)(map_compound_op(e->u.assign.op) |
                                       (discard ? CAWK_CF_POP : 0));
            if (lhs->kind == CAWK_EXPR_VAR) {
                bool is_local = false;
                uint16_t slot = resolve_var(cc, lhs->u.var.name, lhs->u.var.len, &is_local);
                compile_expr(cc, rhs, false);
                emit(cc, is_local ? OP_COMPOUND_LOCAL : OP_COMPOUND_GLOBAL, cflags, slot, 0);
            } else if (lhs->kind == CAWK_EXPR_FIELD) {
                compile_expr(cc, lhs->u.field.idx, false);
                compile_expr(cc, rhs, false);
                emit(cc, OP_COMPOUND_FIELD, cflags, 0, 0);
            } else if (lhs->kind == CAWK_EXPR_ARR_ELEM) {
                bool is_local = false;
                uint16_t slot =
                    resolve_var(cc, lhs->u.arr_elem.arr, lhs->u.arr_elem.arr_len, &is_local);
                compile_arr_key(cc, lhs->u.arr_elem.keys, lhs->u.arr_elem.key_count);
                compile_expr(cc, rhs, false);
                emit(cc, OP_COMPOUND_ARR, (uint8_t)(cflags | (is_local ? CAWK_CF_LOCAL : 0)), slot,
                     0);
            } else {
                comp_error(cc, "invalid compound assignment target");
            }
        }
        return;
    }

    case CAWK_EXPR_CALL: {
        if (compile_builtin_call(cc, e)) {
            if (discard) {
                emit(cc, OP_POP, 0, 0, 0);
            }
            return;
        }
        // User-defined function lookup
        int32_t fn_id = -1;
        for (uint32_t i = 0; i < cc->prog->func_count; ++i) {
            if (cc->prog->funcs[i].name_len == e->u.call.len &&
                memcmp(cc->prog->funcs[i].name, e->u.call.name, e->u.call.len) == 0) {
                fn_id = (int32_t)i;
                break;
            }
        }
        if (fn_id < 0) {
            comp_error(cc, "calling undefined function %.*s", (int)e->u.call.len, e->u.call.name);
            return;
        }
        uint32_t cs_id = add_call_site(cc, e);
        for (uint32_t i = 0; i < e->u.call.arg_count; ++i) {
            const cawk_expr_t *arg = e->u.call.args[i];
            if (arg->kind == CAWK_EXPR_VAR && !arg->paren) {
                bool is_local = false;
                uint16_t slot = resolve_var(cc, arg->u.var.name, arg->u.var.len, &is_local);
                emit(cc, is_local ? OP_LOAD_LOCAL : OP_LOAD_GLOBAL, CAWK_F_ALLOW_ARR, slot, 0);
            } else {
                compile_expr(cc, arg, false);
            }
        }
        emit(cc, OP_CALL_USER, 0, (uint16_t)fn_id, cs_id);
        if (discard) {
            emit(cc, OP_POP, 0, 0, 0);
        }
        return;
    }

    case CAWK_EXPR_GETLINE: {
        uint8_t flags = (uint8_t)((e->u.getline.redir & 0x07) << 3);
        uint16_t slot = 0;
        const cawk_expr_t *tgt = e->u.getline.target;
        if (tgt == nullptr) {
            flags |= CAWK_TGT_DOLLAR0;
        } else if (tgt->kind == CAWK_EXPR_VAR) {
            bool is_local = false;
            slot = resolve_var(cc, tgt->u.var.name, tgt->u.var.len, &is_local);
            flags |= is_local ? CAWK_TGT_LOCAL : CAWK_TGT_GLOBAL;
        } else if (tgt->kind == CAWK_EXPR_FIELD) {
            uint32_t k = 0;
            if (is_const_field(tgt, &k) && k == 0) {
                flags |= CAWK_TGT_DOLLAR0;
            } else {
                compile_expr(cc, tgt->u.field.idx, false);
                flags |= CAWK_TGT_FIELD;
            }
        } else if (tgt->kind == CAWK_EXPR_ARR_ELEM) {
            bool is_local = false;
            slot = resolve_var(cc, tgt->u.arr_elem.arr, tgt->u.arr_elem.arr_len, &is_local);
            compile_arr_key(cc, tgt->u.arr_elem.keys, tgt->u.arr_elem.key_count);
            flags |= is_local ? CAWK_TGT_ARR_LOCAL : CAWK_TGT_ARR_GLOBAL;
        } else {
            comp_error(cc, "invalid getline target");
            return;
        }
        if (e->u.getline.redir == CAWK_REDIR_INFILE || e->u.getline.redir == CAWK_REDIR_INPIPE) {
            compile_expr(cc, e->u.getline.source, false);
        }
        emit(cc, OP_GETLINE, flags, slot, 0);
        if (discard) {
            emit(cc, OP_POP, 0, 0, 0);
        }
        return;
    }
    }
}

static void compile_stmt(compiler_t *cc, const cawk_stmt_t *s) {
    if (cc->had_error || s == nullptr) {
        return;
    }

    switch (s->kind) {
    case CAWK_STMT_EMPTY:
        return;

    case CAWK_STMT_BLOCK:
        for (uint32_t i = 0; i < s->u.block.count; ++i) {
            compile_stmt(cc, s->u.block.stmts[i]);
        }
        return;

    case CAWK_STMT_EXPR:
        compile_expr(cc, s->u.expr.expr, true);
        return;

    case CAWK_STMT_PRINT: {
        uint32_t argc = s->u.print.arg_count;
        if (s->u.print.redir == CAWK_REDIR_NONE) {
            uint32_t k = 0;
            if (argc == 0 || (argc == 1 && is_const_field(s->u.print.args[0], &k) && k == 0)) {
                emit(cc, OP_PRINT_DOLLAR0, 0, 0, 0);
                return;
            }
        }
        if (argc > UINT16_MAX) {
            comp_error(cc, "too many print arguments");
            return;
        }
        for (uint32_t i = 0; i < argc; ++i) {
            compile_expr(cc, s->u.print.args[i], false);
        }
        if (s->u.print.redir != CAWK_REDIR_NONE) {
            compile_expr(cc, s->u.print.redir_target, false);
        }
        emit(cc, OP_PRINT, (uint8_t)s->u.print.redir, (uint16_t)argc, 0);
        return;
    }

    case CAWK_STMT_PRINTF: {
        uint32_t argc = s->u.print.arg_count;
        if (argc == 0 || argc > UINT16_MAX) {
            comp_error(cc, "printf requires format string");
            return;
        }
        for (uint32_t i = 0; i < argc; ++i) {
            compile_expr(cc, s->u.print.args[i], false);
        }
        if (s->u.print.redir != CAWK_REDIR_NONE) {
            compile_expr(cc, s->u.print.redir_target, false);
        }
        emit(cc, OP_PRINTF, (uint8_t)s->u.print.redir, (uint16_t)argc, 0);
        return;
    }

    case CAWK_STMT_IF: {
        compile_expr(cc, s->u.if_s.cond, false);
        uint32_t j_false = emit(cc, OP_JMP_IF_FALSE, 0, 0, 0);
        compile_stmt(cc, s->u.if_s.then_s);
        if (s->u.if_s.else_s != nullptr) {
            uint32_t j_end = emit(cc, OP_JMP, 0, 0, 0);
            patch_jump(cc, j_false, cc->prog->code_len);
            compile_stmt(cc, s->u.if_s.else_s);
            patch_jump(cc, j_end, cc->prog->code_len);
        } else {
            patch_jump(cc, j_false, cc->prog->code_len);
        }
        return;
    }

    case CAWK_STMT_WHILE: {
        if (!push_loop(cc, false)) {
            return;
        }
        uint32_t loop_start = cc->prog->code_len;
        compile_expr(cc, s->u.loop.cond, false);
        uint32_t j_exit = emit(cc, OP_JMP_IF_FALSE, 0, 0, 0);
        compile_stmt(cc, s->u.loop.body);
        emit(cc, OP_JMP, 0, 0, loop_start);
        uint32_t loop_end = cc->prog->code_len;
        patch_jump(cc, j_exit, loop_end);
        pop_loop(cc, loop_start, loop_end);
        return;
    }

    case CAWK_STMT_DO_WHILE: {
        if (!push_loop(cc, false)) {
            return;
        }
        uint32_t body_start = cc->prog->code_len;
        compile_stmt(cc, s->u.loop.body);
        uint32_t cond_start = cc->prog->code_len;
        compile_expr(cc, s->u.loop.cond, false);
        emit(cc, OP_JMP_IF_TRUE, 0, 0, body_start);
        uint32_t loop_end = cc->prog->code_len;
        pop_loop(cc, cond_start, loop_end);
        return;
    }

    case CAWK_STMT_FOR: {
        compile_stmt(cc, s->u.for_s.init);
        if (!push_loop(cc, false)) {
            return;
        }
        uint32_t cond_start = cc->prog->code_len;
        uint32_t j_exit = UINT32_MAX;
        if (s->u.for_s.cond != nullptr) {
            compile_expr(cc, s->u.for_s.cond, false);
            j_exit = emit(cc, OP_JMP_IF_FALSE, 0, 0, 0);
        }
        compile_stmt(cc, s->u.for_s.body);
        uint32_t post_start = cc->prog->code_len;
        compile_stmt(cc, s->u.for_s.post);
        emit(cc, OP_JMP, 0, 0, cond_start);
        uint32_t loop_end = cc->prog->code_len;
        if (j_exit != UINT32_MAX) {
            patch_jump(cc, j_exit, loop_end);
        }
        pop_loop(cc, post_start, loop_end);
        return;
    }

    case CAWK_STMT_FOR_IN: {
        bool var_local = false;
        uint16_t var_slot = resolve_var(cc, s->u.for_in.var, s->u.for_in.var_len, &var_local);
        bool arr_local = false;
        uint16_t arr_slot = resolve_var(cc, s->u.for_in.arr, s->u.for_in.arr_len, &arr_local);

        uint32_t j_empty =
            emit(cc, OP_FOR_IN_INIT, arr_local ? CAWK_F_LOCAL : 0, arr_slot, 0);
        if (!push_loop(cc, true)) {
            return;
        }
        uint32_t next_ip =
            emit(cc, OP_FOR_IN_NEXT, var_local ? CAWK_F_LOCAL : 0, var_slot, 0);
        compile_stmt(cc, s->u.for_in.body);
        emit(cc, OP_JMP, 0, 0, next_ip);
        uint32_t loop_end = cc->prog->code_len;
        patch_jump(cc, j_empty, loop_end);
        patch_jump(cc, next_ip, loop_end);
        pop_loop(cc, next_ip, loop_end);
        return;
    }

    case CAWK_STMT_BREAK: {
        if (cc->loop_depth == 0) {
            comp_error(cc, "break outside of loop");
            return;
        }
        loop_ctx_t *ctx = &cc->loops[cc->loop_depth - 1];
        if (ctx->is_for_in) {
            emit(cc, OP_FOR_IN_POP, 0, 0, 0);
        }
        uint32_t j = emit(cc, OP_JMP, 0, 0, 0);
        add_patch(cc, &ctx->breaks, &ctx->break_count, &ctx->break_cap, j);
        return;
    }

    case CAWK_STMT_CONTINUE: {
        if (cc->loop_depth == 0) {
            comp_error(cc, "continue outside of loop");
            return;
        }
        loop_ctx_t *ctx = &cc->loops[cc->loop_depth - 1];
        uint32_t j = emit(cc, OP_JMP, 0, 0, 0);
        add_patch(cc, &ctx->continues, &ctx->cont_count, &ctx->cont_cap, j);
        return;
    }

    case CAWK_STMT_NEXT:
        emit(cc, OP_NEXT, 0, 0, 0);
        return;

    case CAWK_STMT_NEXTFILE:
        emit(cc, OP_NEXTFILE, 0, 0, 0);
        return;

    case CAWK_STMT_EXIT:
        if (s->u.expr.expr != nullptr) {
            compile_expr(cc, s->u.expr.expr, false);
            emit(cc, OP_EXIT, CAWK_F_HAS_VAL, 0, 0);
        } else {
            emit(cc, OP_EXIT, 0, 0, 0);
        }
        return;

    case CAWK_STMT_RETURN:
        if (cc->cur_func == nullptr) {
            comp_error(cc, "return outside of function");
            return;
        }
        if (s->u.expr.expr != nullptr) {
            compile_expr(cc, s->u.expr.expr, false);
            emit(cc, OP_RETURN, CAWK_F_HAS_VAL, 0, 0);
        } else {
            emit(cc, OP_RETURN, 0, 0, 0);
        }
        return;

    case CAWK_STMT_DELETE: {
        bool is_local = false;
        uint16_t slot = resolve_var(cc, s->u.del.arr, s->u.del.arr_len, &is_local);
        if (s->u.del.key_count == 0) {
            emit(cc, OP_ARR_CLEAR, is_local ? CAWK_F_LOCAL : 0, slot, 0);
        } else {
            compile_arr_key(cc, s->u.del.keys, s->u.del.key_count);
            emit(cc, OP_ARR_DEL, is_local ? CAWK_F_LOCAL : 0, slot, 0);
        }
        return;
    }
    }
}

static void compile_action(compiler_t *cc, const cawk_stmt_t *action) {
    if (action == nullptr) {
        emit(cc, OP_PRINT_DOLLAR0, 0, 0, 0);
    } else {
        compile_stmt(cc, action);
    }
}

static void compile_pattern_rule(compiler_t *cc, const cawk_rule_t *r) {
    if (r->pat1 == nullptr && r->pat2 == nullptr) {
        compile_action(cc, r->action);
        return;
    }

    if (r->pat2 == nullptr) {
        // Single pattern: optimize /regex/ and !/regex/ directly into OP_MATCH_DOLLAR0_JZ
        uint32_t j_skip = 0;
        if (r->pat1->kind == CAWK_EXPR_REGEX) {
            uint32_t re_idx = add_regex_const(cc, r->pat1->u.str.ptr, r->pat1->u.str.len);
            if (re_idx <= UINT16_MAX) {
                j_skip = emit(cc, OP_MATCH_DOLLAR0_JZ, 0, (uint16_t)re_idx, 0);
            } else {
                emit(cc, OP_MATCH_DOLLAR0, 0, 0, re_idx);
                j_skip = emit(cc, OP_JMP_IF_FALSE, 0, 0, 0);
            }
        } else if (r->pat1->kind == CAWK_EXPR_UNOP && r->pat1->u.unop.op == CAWK_OP_NOT &&
                   r->pat1->u.unop.arg->kind == CAWK_EXPR_REGEX) {
            const cawk_expr_t *re_e = r->pat1->u.unop.arg;
            uint32_t re_idx = add_regex_const(cc, re_e->u.str.ptr, re_e->u.str.len);
            if (re_idx <= UINT16_MAX) {
                j_skip = emit(cc, OP_MATCH_DOLLAR0_JZ, CAWK_F_NEGATE, (uint16_t)re_idx, 0);
            } else {
                emit(cc, OP_MATCH_DOLLAR0, CAWK_F_NEGATE, 0, re_idx);
                j_skip = emit(cc, OP_JMP_IF_FALSE, 0, 0, 0);
            }
        } else {
            compile_expr(cc, r->pat1, false);
            j_skip = emit(cc, OP_JMP_IF_FALSE, 0, 0, 0);
        }
        compile_action(cc, r->action);
        patch_jump(cc, j_skip, cc->prog->code_len);
        return;
    }

    // Range pattern: pat1, pat2
    if (cc->prog->range_count >= UINT16_MAX) {
        comp_error(cc, "too many range patterns");
        return;
    }
    uint16_t rid = (uint16_t)cc->prog->range_count++;
    uint32_t j_active = emit(cc, OP_RANGE_CHECK, 0, rid, 0);
    compile_expr(cc, r->pat1, false);
    uint32_t j_skip = emit(cc, OP_JMP_IF_FALSE, 0, 0, 0);
    emit(cc, OP_RANGE_SET, 1, rid, 0);
    patch_jump(cc, j_active, cc->prog->code_len);
    compile_expr(cc, r->pat2, false);
    emit(cc, OP_RANGE_END_CHECK, 0, rid, 0);
    compile_action(cc, r->action);
    patch_jump(cc, j_skip, cc->prog->code_len);
}

static const cawk_stmt_t *unwrap_single_stmt(const cawk_stmt_t *s) {
    while (s != nullptr && s->kind == CAWK_STMT_BLOCK && s->u.block.count == 1) {
        s = s->u.block.stmts[0];
    }
    return s;
}

static bool match_var_incdec_one(const cawk_prog_t *prog, const cawk_expr_t *e, uint16_t *out_slot,
                                 bool *out_neg) {
    if (e == nullptr) {
        return false;
    }
    if (e->kind == CAWK_EXPR_INCDEC && e->u.incdec.target != nullptr &&
        e->u.incdec.target->kind == CAWK_EXPR_VAR) {
        int32_t slot =
            cawk_prog_find_global(prog, e->u.incdec.target->u.var.name, e->u.incdec.target->u.var.len);
        if (slot >= CAWK_SLOT_BUILTIN_COUNT) {
            *out_slot = (uint16_t)slot;
            *out_neg = !e->u.incdec.is_inc;
            return true;
        }
    }
    if (e->kind == CAWK_EXPR_ASSIGN && e->u.assign.compound &&
        (e->u.assign.op == CAWK_OP_ADD || e->u.assign.op == CAWK_OP_SUB) &&
        e->u.assign.lhs != nullptr && e->u.assign.lhs->kind == CAWK_EXPR_VAR &&
        e->u.assign.rhs != nullptr && e->u.assign.rhs->kind == CAWK_EXPR_NUM &&
        e->u.assign.rhs->u.num == 1.0) {
        int32_t slot =
            cawk_prog_find_global(prog, e->u.assign.lhs->u.var.name, e->u.assign.lhs->u.var.len);
        if (slot >= CAWK_SLOT_BUILTIN_COUNT) {
            *out_slot = (uint16_t)slot;
            *out_neg = (e->u.assign.op == CAWK_OP_SUB);
            return true;
        }
    }
    return false;
}

static bool match_num_const(const cawk_expr_t *e, double *out) {
    if (e == nullptr) {
        return false;
    }
    if (e->kind == CAWK_EXPR_NUM) {
        *out = e->u.num;
        return isfinite(*out);
    }
    if (e->kind == CAWK_EXPR_UNOP && e->u.unop.arg != nullptr &&
        e->u.unop.arg->kind == CAWK_EXPR_NUM) {
        if (e->u.unop.op == CAWK_OP_NEG) {
            *out = -e->u.unop.arg->u.num;
            return isfinite(*out);
        }
        if (e->u.unop.op == CAWK_OP_POS) {
            *out = e->u.unop.arg->u.num;
            return isfinite(*out);
        }
    }
    return false;
}

static bool ast_op_to_cmp(cawk_op_t op, bool flip, cawk_cmp_op_t *out) {
    switch (op) {
    case CAWK_OP_EQ:
        *out = CAWK_CMP_EQ;
        return true;
    case CAWK_OP_NE:
        *out = CAWK_CMP_NE;
        return true;
    case CAWK_OP_LT:
        *out = flip ? CAWK_CMP_GT : CAWK_CMP_LT;
        return true;
    case CAWK_OP_LE:
        *out = flip ? CAWK_CMP_GE : CAWK_CMP_LE;
        return true;
    case CAWK_OP_GT:
        *out = flip ? CAWK_CMP_LT : CAWK_CMP_GT;
        return true;
    case CAWK_OP_GE:
        *out = flip ? CAWK_CMP_LE : CAWK_CMP_GE;
        return true;
    default:
        return false;
    }
}

static bool is_builtin_var(const cawk_expr_t *e, const char *name, size_t len) {
    return e != nullptr && e->kind == CAWK_EXPR_VAR && e->u.var.len == len &&
           memcmp(e->u.var.name, name, len) == 0;
}

static bool match_nr_cmp(const cawk_expr_t *e, cawk_cmp_op_t *out_op, double *out_val) {
    if (e == nullptr || e->kind != CAWK_EXPR_BINOP) {
        return false;
    }
    double val = 0.0;
    if (is_builtin_var(e->u.binop.lhs, "NR", 2) && match_num_const(e->u.binop.rhs, &val)) {
        if (ast_op_to_cmp(e->u.binop.op, false, out_op)) {
            *out_val = val;
            return true;
        }
    }
    if (match_num_const(e->u.binop.lhs, &val) && is_builtin_var(e->u.binop.rhs, "NR", 2)) {
        if (ast_op_to_cmp(e->u.binop.op, true, out_op)) {
            *out_val = val;
            return true;
        }
    }
    return false;
}

static bool match_field_cmp(const cawk_expr_t *e, uint32_t *out_field, cawk_cmp_op_t *out_op,
                            double *out_val) {
    if (e == nullptr || e->kind != CAWK_EXPR_BINOP) {
        return false;
    }
    uint32_t k = 0;
    double val = 0.0;
    if (is_const_field(e->u.binop.lhs, &k) && k >= 1 && match_num_const(e->u.binop.rhs, &val)) {
        if (ast_op_to_cmp(e->u.binop.op, false, out_op)) {
            *out_field = k;
            *out_val = val;
            return true;
        }
    }
    if (match_num_const(e->u.binop.lhs, &val) && is_const_field(e->u.binop.rhs, &k) && k >= 1) {
        if (ast_op_to_cmp(e->u.binop.op, true, out_op)) {
            *out_field = k;
            *out_val = val;
            return true;
        }
    }
    return false;
}

static bool match_pred_expr(const cawk_expr_t *pat, bool *has_nr, cawk_cmp_op_t *nr_op,
                            double *nr_val, bool *has_field, uint32_t *field_idx,
                            cawk_cmp_op_t *field_op, double *field_val) {
    *has_nr = false;
    *has_field = false;
    if (pat == nullptr) {
        return false;
    }
    if (match_field_cmp(pat, field_idx, field_op, field_val)) {
        *has_field = true;
        return true;
    }
    if (match_nr_cmp(pat, nr_op, nr_val)) {
        *has_nr = true;
        return true;
    }
    if (pat->kind == CAWK_EXPR_BINOP && pat->u.binop.op == CAWK_OP_AND) {
        if (match_nr_cmp(pat->u.binop.lhs, nr_op, nr_val) &&
            match_field_cmp(pat->u.binop.rhs, field_idx, field_op, field_val)) {
            *has_nr = true;
            *has_field = true;
            return true;
        }
        if (match_field_cmp(pat->u.binop.lhs, field_idx, field_op, field_val) &&
            match_nr_cmp(pat->u.binop.rhs, nr_op, nr_val)) {
            *has_nr = true;
            *has_field = true;
            return true;
        }
    }
    return false;
}

static bool collect_pred_actions(const cawk_prog_t *prog, const cawk_stmt_t *st,
                                 cawk_pred_act_t acts[CAWK_PRED_MAX_ACTS], uint8_t *count) {
    if (st == nullptr || st->kind == CAWK_STMT_EMPTY) {
        return true;
    }
    if (st->kind == CAWK_STMT_BLOCK) {
        for (uint32_t i = 0; i < st->u.block.count; ++i) {
            if (!collect_pred_actions(prog, st->u.block.stmts[i], acts, count)) {
                return false;
            }
        }
        return true;
    }
    if (st->kind != CAWK_STMT_EXPR || st->u.expr.expr == nullptr) {
        return false;
    }
    if (*count >= CAWK_PRED_MAX_ACTS) {
        return false;
    }
    const cawk_expr_t *e = st->u.expr.expr;
    cawk_pred_act_t act = {0};

    if (e->kind == CAWK_EXPR_INCDEC && e->u.incdec.target != nullptr &&
        e->u.incdec.target->kind == CAWK_EXPR_VAR) {
        int32_t slot =
            cawk_prog_find_global(prog, e->u.incdec.target->u.var.name, e->u.incdec.target->u.var.len);
        if (slot < CAWK_SLOT_BUILTIN_COUNT) {
            return false;
        }
        act.kind = CAWK_PACT_CONST;
        act.slot = (uint16_t)slot;
        act.const_val = e->u.incdec.is_inc ? 1.0 : -1.0;
    } else if (e->kind == CAWK_EXPR_ASSIGN && e->u.assign.compound &&
               (e->u.assign.op == CAWK_OP_ADD || e->u.assign.op == CAWK_OP_SUB) &&
               e->u.assign.lhs != nullptr && e->u.assign.lhs->kind == CAWK_EXPR_VAR &&
               e->u.assign.rhs != nullptr) {
        int32_t slot =
            cawk_prog_find_global(prog, e->u.assign.lhs->u.var.name, e->u.assign.lhs->u.var.len);
        if (slot < CAWK_SLOT_BUILTIN_COUNT) {
            return false;
        }
        bool is_sub = (e->u.assign.op == CAWK_OP_SUB);
        double cval = 0.0;
        uint32_t mf = 0;
        if (match_num_const(e->u.assign.rhs, &cval)) {
            act.kind = CAWK_PACT_CONST;
            act.slot = (uint16_t)slot;
            act.const_val = is_sub ? -cval : cval;
        } else if (is_const_field(e->u.assign.rhs, &mf) && mf >= 1) {
            act.kind = CAWK_PACT_FIELD;
            act.neg = is_sub;
            act.slot = (uint16_t)slot;
            act.field = mf;
        } else {
            return false;
        }
    } else {
        return false;
    }

    // Disallow duplicate target slots to keep per-action register accumulators alias-free
    for (uint8_t i = 0; i < *count; ++i) {
        if (acts[i].slot == act.slot) {
            return false;
        }
    }
    acts[*count] = act;
    (*count)++;
    return true;
}

static void detect_fast_path(cawk_prog_t *prog, const cawk_ast_prog_t *ast,
                             const analysis_t *main_an, const analysis_t *end_an) {
    prog->fast_kind = CAWK_FAST_NONE;
    prog->end_uses_nr = end_an->uses_nr_fnr;
    prog->main_uses_nr = main_an->uses_nr_fnr;

    if (end_an->observes_record) {
        // END observes $0/$k/NF: must preserve last record in normal streaming loop.
        return;
    }

    if (prog->nr_only) {
        prog->fast_kind = CAWK_FAST_NR_ONLY;
        return;
    }

    if (prog->main_rule_count != 1) {
        return;
    }

    const cawk_rule_t *r = nullptr;
    for (uint32_t i = 0; i < ast->rule_count; ++i) {
        if (ast->rules[i].kind == CAWK_RULE_PATTERN) {
            r = &ast->rules[i];
            break;
        }
    }
    if (r == nullptr || r->pat2 != nullptr) {
        return;
    }

    // Unguarded single-rule fused loops: sum += $k, sum += NF, arr[$k]++, arr[$k] += $m
    if (r->pat1 == nullptr) {
        const cawk_stmt_t *st = unwrap_single_stmt(r->action);
        if (st != nullptr && st->kind == CAWK_STMT_EXPR && st->u.expr.expr != nullptr) {
            const cawk_expr_t *e = st->u.expr.expr;

            // Fast Path B / D / C / G: compound += / -=
            if (e->kind == CAWK_EXPR_ASSIGN && e->u.assign.compound &&
                (e->u.assign.op == CAWK_OP_ADD || e->u.assign.op == CAWK_OP_SUB) &&
                e->u.assign.lhs != nullptr && e->u.assign.rhs != nullptr) {
                uint32_t vf = 0;
                if (is_const_field(e->u.assign.rhs, &vf) && vf >= 1) {
                    if (e->u.assign.lhs->kind == CAWK_EXPR_VAR) {
                        int32_t slot = cawk_prog_find_global(prog, e->u.assign.lhs->u.var.name,
                                                             e->u.assign.lhs->u.var.len);
                        if (slot >= CAWK_SLOT_BUILTIN_COUNT) {
                            prog->fast_kind = CAWK_FAST_SUM_FIELD;
                            prog->fast_slot = (uint16_t)slot;
                            prog->fast_field1 = vf;
                            prog->fast_neg = (e->u.assign.op == CAWK_OP_SUB);
                            return;
                        }
                    }
                    // Fast Path D: { arr[$k] += $m } / { arr[$k] -= $m } (k >= 1, m >= 1)
                    if (e->u.assign.lhs->kind == CAWK_EXPR_ARR_ELEM &&
                        e->u.assign.lhs->u.arr_elem.key_count == 1) {
                        uint32_t kf = 0;
                        if (is_const_field(e->u.assign.lhs->u.arr_elem.keys[0], &kf) && kf >= 1) {
                            int32_t slot =
                                cawk_prog_find_global(prog, e->u.assign.lhs->u.arr_elem.arr,
                                                      e->u.assign.lhs->u.arr_elem.arr_len);
                            if (slot >= CAWK_SLOT_BUILTIN_COUNT) {
                                prog->fast_kind = CAWK_FAST_ARR_ADD_FIELD;
                                prog->fast_slot = (uint16_t)slot;
                                prog->fast_field1 = kf;
                                prog->fast_field2 = vf;
                                prog->fast_neg = (e->u.assign.op == CAWK_OP_SUB);
                                return;
                            }
                        }
                    }
                }
                // Fast Path G: { var += NF } / { var -= NF }
                if (e->u.assign.lhs->kind == CAWK_EXPR_VAR &&
                    is_builtin_var(e->u.assign.rhs, "NF", 2)) {
                    int32_t slot = cawk_prog_find_global(prog, e->u.assign.lhs->u.var.name,
                                                         e->u.assign.lhs->u.var.len);
                    if (slot >= CAWK_SLOT_BUILTIN_COUNT) {
                        prog->fast_kind = CAWK_FAST_SUM_NF;
                        prog->fast_slot = (uint16_t)slot;
                        prog->fast_neg = (e->u.assign.op == CAWK_OP_SUB);
                        return;
                    }
                }
                // Also handle { arr[$k] += 1 } / { arr[$k] -= 1 } as Fast Path C!
                if (e->u.assign.lhs->kind == CAWK_EXPR_ARR_ELEM &&
                    e->u.assign.lhs->u.arr_elem.key_count == 1 &&
                    e->u.assign.rhs->kind == CAWK_EXPR_NUM && e->u.assign.rhs->u.num == 1.0) {
                    uint32_t kf = 0;
                    if (is_const_field(e->u.assign.lhs->u.arr_elem.keys[0], &kf) && kf >= 1) {
                        int32_t slot = cawk_prog_find_global(prog, e->u.assign.lhs->u.arr_elem.arr,
                                                             e->u.assign.lhs->u.arr_elem.arr_len);
                        if (slot >= CAWK_SLOT_BUILTIN_COUNT) {
                            prog->fast_kind = CAWK_FAST_ARR_INC_FIELD;
                            prog->fast_slot = (uint16_t)slot;
                            prog->fast_field1 = kf;
                            prog->fast_neg = (e->u.assign.op == CAWK_OP_SUB);
                            return;
                        }
                    }
                }
            }

            // Fast Path C: { arr[$k]++ } / { arr[$k]-- } (k >= 1)
            if (e->kind == CAWK_EXPR_INCDEC && e->u.incdec.target != nullptr &&
                e->u.incdec.target->kind == CAWK_EXPR_ARR_ELEM &&
                e->u.incdec.target->u.arr_elem.key_count == 1) {
                uint32_t kf = 0;
                if (is_const_field(e->u.incdec.target->u.arr_elem.keys[0], &kf) && kf >= 1) {
                    int32_t slot = cawk_prog_find_global(prog, e->u.incdec.target->u.arr_elem.arr,
                                                         e->u.incdec.target->u.arr_elem.arr_len);
                    if (slot >= CAWK_SLOT_BUILTIN_COUNT) {
                        prog->fast_kind = CAWK_FAST_ARR_INC_FIELD;
                        prog->fast_slot = (uint16_t)slot;
                        prog->fast_field1 = kf;
                        prog->fast_neg = !e->u.incdec.is_inc;
                        return;
                    }
                }
            }
        }

        // Unguarded multi-scalar accumulation: e.g. { n++; s += $7 }
        if (r->action != nullptr) {
            cawk_pred_act_t acts[CAWK_PRED_MAX_ACTS];
            uint8_t act_count = 0;
            if (collect_pred_actions(prog, r->action, acts, &act_count) && act_count >= 1) {
                prog->fast_kind = CAWK_FAST_PRED_AGG;
                prog->pred_has_nr = false;
                prog->pred_has_field = false;
                prog->pred_act_count = act_count;
                memcpy(prog->pred_acts, acts, act_count * sizeof(cawk_pred_act_t));
                return;
            }
        }
        return;
    }

    // Literal-regex gated single rule: /literal/ { ... } or !/literal/ { ... }
    bool is_pos_lit_pat =
        (r->pat1->kind == CAWK_EXPR_REGEX && prog->main_ip != UINT32_MAX &&
         prog->code[prog->main_ip].op == OP_MATCH_DOLLAR0_JZ &&
         prog->code[prog->main_ip].flags == 0);
    bool is_neg_lit_pat =
        (r->pat1->kind == CAWK_EXPR_UNOP && r->pat1->u.unop.op == CAWK_OP_NOT &&
         r->pat1->u.unop.arg != nullptr && r->pat1->u.unop.arg->kind == CAWK_EXPR_REGEX &&
         prog->main_ip != UINT32_MAX &&
         prog->code[prog->main_ip].op == OP_MATCH_DOLLAR0_JZ &&
         prog->code[prog->main_ip].flags == CAWK_F_NEGATE);
    if (is_pos_lit_pat || is_neg_lit_pat) {
        uint32_t re_idx = prog->code[prog->main_ip].a;
        const cawk_lit_finder_t *lit = nullptr;
        if (re_idx < prog->regex_count && cawk_regex_is_literal(prog->regexes[re_idx], &lit) &&
            lit != nullptr && lit->len > 0 && memchr(lit->needle, '\n', lit->len) == nullptr) {
            // Fast Path E: /literal/ { var++ } / { var-- } / { var += 1 }
            const cawk_stmt_t *st = unwrap_single_stmt(r->action);
            uint16_t vslot = 0;
            bool neg = false;
            if (is_pos_lit_pat && st != nullptr && st->kind == CAWK_STMT_EXPR &&
                match_var_incdec_one(prog, st->u.expr.expr, &vslot, &neg)) {
                prog->fast_kind = CAWK_FAST_LIT_COUNT;
                prog->fast_slot = vslot;
                prog->fast_regex_idx = re_idx;
                prog->fast_neg = neg;
                return;
            }
            // Fast Path H (literal variant): /literal/ or !/literal/ { 1..4 scalar accumulations }
            if (r->action != nullptr) {
                cawk_pred_act_t acts[CAWK_PRED_MAX_ACTS];
                uint8_t act_count = 0;
                if (collect_pred_actions(prog, r->action, acts, &act_count) && act_count >= 1) {
                    prog->fast_kind = CAWK_FAST_PRED_AGG;
                    prog->pred_has_nr = false;
                    prog->pred_has_field = false;
                    prog->pred_has_lit = true;
                    prog->pred_lit_neg = is_neg_lit_pat;
                    prog->pred_lit_regex_idx = re_idx;
                    prog->pred_act_count = act_count;
                    memcpy(prog->pred_acts, acts, act_count * sizeof(cawk_pred_act_t));
                    return;
                }
            }
            // Fast Path F: /literal/ or !/literal/ { default print or general action without getline }
            if (!main_an->has_main_getline) {
                bool print_only = (r->action == nullptr);
                if (!print_only && st != nullptr && st->kind == CAWK_STMT_PRINT &&
                    st->u.print.redir == CAWK_REDIR_NONE) {
                    uint32_t pf = 0;
                    if (st->u.print.arg_count == 0 ||
                        (st->u.print.arg_count == 1 &&
                         is_const_field(st->u.print.args[0], &pf) && pf == 0)) {
                        print_only = true;
                    }
                }
                prog->fast_kind = CAWK_FAST_LIT_FILTER;
                prog->fast_neg = is_neg_lit_pat;
                prog->fast_lit_print_only = print_only;
                prog->fast_regex_idx = re_idx;
                prog->fast_action_ip = prog->main_ip + 1;
                return;
            }
        }
    }

    // Fast Path H: Predicated numeric aggregation:
    // [NR <op> C] [&&] [$k <op> C] { 1..4 scalar accumulations }
    if (r->action != nullptr) {
        bool has_nr = false;
        bool has_field = false;
        cawk_cmp_op_t nr_op = CAWK_CMP_EQ;
        cawk_cmp_op_t field_op = CAWK_CMP_EQ;
        double nr_val = 0.0;
        double field_val = 0.0;
        uint32_t field_idx = 0;
        cawk_pred_act_t acts[CAWK_PRED_MAX_ACTS];
        uint8_t act_count = 0;

        if (match_pred_expr(r->pat1, &has_nr, &nr_op, &nr_val, &has_field, &field_idx, &field_op,
                            &field_val) &&
            collect_pred_actions(prog, r->action, acts, &act_count) && act_count >= 1) {
            prog->fast_kind = CAWK_FAST_PRED_AGG;
            prog->pred_has_nr = has_nr;
            prog->pred_has_field = has_field;
            prog->pred_nr_op = nr_op;
            prog->pred_field_op = field_op;
            prog->pred_nr_val = nr_val;
            prog->pred_field_val = field_val;
            prog->pred_field_idx = field_idx;
            prog->pred_act_count = act_count;
            memcpy(prog->pred_acts, acts, act_count * sizeof(cawk_pred_act_t));
            return;
        }
    }
}

cawk_prog_t *cawk_compile(const cawk_ast_prog_t *ast, char *err_buf, size_t err_cap) {
    if (ast == nullptr) {
        if (err_buf != nullptr && err_cap > 0) {
            snprintf(err_buf, err_cap, "null AST");
        }
        return nullptr;
    }

    cawk_prog_t *prog = (cawk_prog_t *)calloc(1, sizeof(cawk_prog_t));
    if (prog == nullptr) {
        if (err_buf != nullptr && err_cap > 0) {
            snprintf(err_buf, err_cap, "out of memory");
        }
        return nullptr;
    }
    cawk_arena_init(&prog->arena, 16384);
    prog->begin_ip = UINT32_MAX;
    prog->main_ip = UINT32_MAX;
    prog->end_ip = UINT32_MAX;

    compiler_t cc = {
        .prog = prog,
        .ast = ast,
        .cur_func = nullptr,
        .err_buf = err_buf,
        .err_cap = err_cap,
    };

    // Pre-populate built-in global slots 0..15 in exact enum order
    for (uint16_t i = 0; i < CAWK_SLOT_BUILTIN_COUNT; ++i) {
        uint16_t slot = intern_global(&cc, k_builtin_globals[i], strlen(k_builtin_globals[i]));
        if (slot != i) {
            comp_error(&cc, "internal error initializing builtin slots");
            goto fail;
        }
    }
    prog->uses_environ = false; // Reset after pre-populating slot table

    // Static analysis over rules and functions
    analysis_t all_an = {0};
    analysis_t main_an = {0};
    analysis_t end_an = {0};

    for (uint32_t i = 0; i < ast->func_count; ++i) {
        analyze_stmt(ast->funcs[i].body, &ast->funcs[i], &all_an);
    }
    for (uint32_t i = 0; i < ast->rule_count; ++i) {
        const cawk_rule_t *r = &ast->rules[i];
        if (r->kind == CAWK_RULE_BEGIN) {
            prog->begin_rule_count++;
            analyze_stmt(r->action, nullptr, &all_an);
        } else if (r->kind == CAWK_RULE_END) {
            prog->end_rule_count++;
            analyze_stmt(r->action, nullptr, &all_an);
            analyze_stmt(r->action, nullptr, &end_an);
        } else {
            prog->main_rule_count++;
            analyze_expr(r->pat1, nullptr, false, &all_an);
            analyze_expr(r->pat2, nullptr, false, &all_an);
            analyze_expr(r->pat1, nullptr, false, &main_an);
            analyze_expr(r->pat2, nullptr, false, &main_an);
            if (r->action != nullptr) {
                analyze_stmt(r->action, nullptr, &all_an);
                analyze_stmt(r->action, nullptr, &main_an);
            } else {
                all_an.observes_record = true;
                main_an.observes_record = true;
            }
        }
    }

    prog->needs_fields = all_an.needs_fields;
    prog->max_const_field = all_an.max_const_field;
    prog->uses_environ = all_an.uses_environ;
    prog->nr_only = (prog->main_rule_count == 0) && !end_an.observes_record;

    // Pre-register user function signatures (so mutual/forward recursion resolves!)
    if (ast->func_count > 0) {
        if (ast->func_count > UINT16_MAX) {
            comp_error(&cc, "too many user functions");
            goto fail;
        }
        prog->funcs =
            (cawk_func_bc_t *)calloc(ast->func_count, sizeof(cawk_func_bc_t));
        if (prog->funcs == nullptr) {
            comp_error(&cc, "out of memory");
            goto fail;
        }
        prog->func_count = ast->func_count;
        for (uint32_t i = 0; i < ast->func_count; ++i) {
            const cawk_func_def_t *f = &ast->funcs[i];
            if (f->param_count > UINT16_MAX) {
                comp_error(&cc, "too many function parameters");
                goto fail;
            }
            for (uint32_t j = 0; j < i; ++j) {
                if (prog->funcs[j].name_len == f->name_len &&
                    memcmp(prog->funcs[j].name, f->name, f->name_len) == 0) {
                    comp_error(&cc, "duplicate function '%.*s'", (int)f->name_len, f->name);
                    goto fail;
                }
            }
            char *fn_copy = cawk_arena_strndup(&prog->arena, f->name, f->name_len);
            if (fn_copy == nullptr) {
                comp_error(&cc, "out of memory");
                goto fail;
            }
            prog->funcs[i] = (cawk_func_bc_t){
                .name = fn_copy,
                .name_len = f->name_len,
                .entry_ip = 0,
                .param_count = (uint16_t)f->param_count,
            };
        }
    }

    // 1. Compile BEGIN section
    if (prog->begin_rule_count > 0) {
        prog->begin_ip = prog->code_len;
        for (uint32_t i = 0; i < ast->rule_count && !cc.had_error; ++i) {
            if (ast->rules[i].kind == CAWK_RULE_BEGIN) {
                compile_stmt(&cc, ast->rules[i].action);
            }
        }
        emit(&cc, OP_HALT, 0, 0, 0);
    }

    // 2. Compile main pattern-action section
    if (prog->main_rule_count > 0) {
        prog->main_ip = prog->code_len;
        for (uint32_t i = 0; i < ast->rule_count && !cc.had_error; ++i) {
            if (ast->rules[i].kind == CAWK_RULE_PATTERN) {
                compile_pattern_rule(&cc, &ast->rules[i]);
            }
        }
        emit(&cc, OP_HALT, 0, 0, 0);
    }

    // 3. Compile END section
    if (prog->end_rule_count > 0) {
        prog->end_ip = prog->code_len;
        for (uint32_t i = 0; i < ast->rule_count && !cc.had_error; ++i) {
            if (ast->rules[i].kind == CAWK_RULE_END) {
                compile_stmt(&cc, ast->rules[i].action);
            }
        }
        emit(&cc, OP_HALT, 0, 0, 0);
    }

    // 4. Compile user-defined functions
    for (uint32_t i = 0; i < ast->func_count && !cc.had_error; ++i) {
        cc.cur_func = &ast->funcs[i];
        prog->funcs[i].entry_ip = prog->code_len;
        compile_stmt(&cc, ast->funcs[i].body);
        emit(&cc, OP_RETURN, 0, 0, 0); // Implicit return "" / 0
        cc.cur_func = nullptr;
    }

    if (cc.had_error) {
        goto fail;
    }

    detect_fast_path(prog, ast, &main_an, &end_an);

    free(cc.loops);
    return prog;

fail:
    for (uint32_t i = 0; i < cc.loop_depth; ++i) {
        free(cc.loops[i].breaks);
        free(cc.loops[i].continues);
    }
    free(cc.loops);
    cawk_prog_destroy(prog);
    return nullptr;
}

void cawk_prog_destroy(cawk_prog_t *prog) {
    if (prog == nullptr) {
        return;
    }
    free(prog->code);
    free(prog->nums);
    if (prog->strs != nullptr) {
        cawk_str_t *empty = cawk_str_empty();
        for (uint32_t i = 0; i < prog->str_count; ++i) {
            if (prog->strs[i] != nullptr && prog->strs[i] != empty) {
                free(prog->strs[i]);
            }
        }
        free(prog->strs);
    }
    if (prog->regexes != nullptr) {
        for (uint32_t i = 0; i < prog->regex_count; ++i) {
            cawk_regex_destroy(prog->regexes[i]);
        }
        free(prog->regexes);
    }
    free(prog->funcs);
    free(prog->call_sites);
    free(prog->arg_descs);
    free(prog->globals);
    cawk_arena_destroy(&prog->arena);
    free(prog);
}

bool cawk_prog_needs_fields(const cawk_prog_t *prog) {
    return prog != nullptr ? prog->needs_fields : false;
}

uint32_t cawk_prog_max_const_field(const cawk_prog_t *prog) {
    return prog != nullptr ? prog->max_const_field : 0;
}
