#include "ast.h"
#include "common.h"
#include "jq_eval.h"
#include "json_parse.h"
#include "simd.h"
#include "val.h"

#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <regex.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#if defined(CJQ_HAVE_PCRE2) && CJQ_HAVE_PCRE2
#ifndef PCRE2_CODE_UNIT_WIDTH
#define PCRE2_CODE_UNIT_WIDTH 8
#endif
#include <pcre2.h>
#if defined(CJQ_PCRE2_DLOPEN) && CJQ_PCRE2_DLOPEN
#include <dlfcn.h>
#endif
#endif

extern char **environ;

#if defined(__SANITIZE_ADDRESS__) || CJQ_HAS_ASAN_FEAT
constexpr uint32_t CJQ_EVAL_MAX_DEPTH = 192;
constexpr uint32_t CJQ_PATH_REC_MAX_DEPTH = 1024;
#else
constexpr uint32_t CJQ_EVAL_MAX_DEPTH = 384;
constexpr uint32_t CJQ_PATH_REC_MAX_DEPTH = 4096;
#endif
constexpr uint32_t CJQ_DATA_MAX_DEPTH = 10000;
constexpr int64_t CJQ_MAX_COMBINATIONS_K = 65536LL;
constexpr size_t CJQ_MAX_STR_REPEAT = 256ULL * 1024ULL * 1024ULL;
constexpr int64_t CJQ_MAX_ARRAY_EXPAND = 10000000LL;
constexpr uint32_t CJQ_RE_CACHE_SIZE = 4;

static thread_local bool g_cjq_cmp_too_deep = false;

// ============================================================================
// Lazy dlopen PCRE2 JIT + POSIX <regex.h> fallback
// ============================================================================

#if defined(CJQ_HAVE_PCRE2) && CJQ_HAVE_PCRE2 && defined(CJQ_PCRE2_DLOPEN) && CJQ_PCRE2_DLOPEN
typedef pcre2_code *(*fn_pcre2_compile_t)(PCRE2_SPTR, PCRE2_SIZE, uint32_t, int *, PCRE2_SIZE *,
                                          pcre2_compile_context *);
typedef int (*fn_pcre2_jit_compile_t)(pcre2_code *, uint32_t);
typedef pcre2_match_data *(*fn_pcre2_md_create_t)(const pcre2_code *, pcre2_general_context *);
typedef int (*fn_pcre2_match_t)(const pcre2_code *, PCRE2_SPTR, PCRE2_SIZE, PCRE2_SIZE, uint32_t,
                                pcre2_match_data *, pcre2_match_context *);
typedef PCRE2_SIZE *(*fn_pcre2_get_ovector_t)(pcre2_match_data *);
typedef uint32_t (*fn_pcre2_get_ovector_cnt_t)(pcre2_match_data *);
typedef int (*fn_pcre2_pattern_info_t)(const pcre2_code *, uint32_t, void *);
typedef void (*fn_pcre2_md_free_t)(pcre2_match_data *);
typedef void (*fn_pcre2_code_free_t)(pcre2_code *);
typedef int (*fn_pcre2_get_err_t)(int, PCRE2_UCHAR *, PCRE2_SIZE);

typedef struct {
    bool available;
    fn_pcre2_compile_t compile;
    fn_pcre2_jit_compile_t jit_compile;
    fn_pcre2_md_create_t md_create;
    fn_pcre2_match_t match;
    fn_pcre2_get_ovector_t get_ovector;
    fn_pcre2_get_ovector_cnt_t get_ovector_cnt;
    fn_pcre2_pattern_info_t pattern_info;
    fn_pcre2_md_free_t md_free;
    fn_pcre2_code_free_t code_free;
    fn_pcre2_get_err_t get_err;
} pcre2_api_t;

static pcre2_api_t g_pcre2 = {0};
static pthread_once_t g_pcre2_once = PTHREAD_ONCE_INIT;

static bool load_sym(void *handle, const char *name, void *dst_fn_ptr) {
    void *sym = dlsym(handle, name);
    if (sym == nullptr) {
        return false;
    }
    memcpy(dst_fn_ptr, &sym, sizeof(void *));
    return true;
}

static void init_pcre2_once(void) {
    static const char *const candidates[] = {
#ifdef CJQ_PCRE2_LIB_PATH
        CJQ_PCRE2_LIB_PATH,
#endif
        "libpcre2-8.dylib",
        "/opt/homebrew/lib/libpcre2-8.dylib",
        "/usr/local/lib/libpcre2-8.dylib",
        "libpcre2-8.so.0",
        "libpcre2-8.so",
    };

    void *handle = nullptr;
    for (size_t i = 0; i < sizeof(candidates) / sizeof(candidates[0]); ++i) {
        handle = dlopen(candidates[i], RTLD_LAZY | RTLD_LOCAL);
        if (handle != nullptr) {
            break;
        }
    }
    if (handle == nullptr) {
        return;
    }

    pcre2_api_t api = {0};
    bool ok = load_sym(handle, "pcre2_compile_8", &api.compile) &&
              load_sym(handle, "pcre2_match_data_create_from_pattern_8", &api.md_create) &&
              load_sym(handle, "pcre2_match_8", &api.match) &&
              load_sym(handle, "pcre2_get_ovector_pointer_8", &api.get_ovector) &&
              load_sym(handle, "pcre2_get_ovector_count_8", &api.get_ovector_cnt) &&
              load_sym(handle, "pcre2_pattern_info_8", &api.pattern_info) &&
              load_sym(handle, "pcre2_match_data_free_8", &api.md_free) &&
              load_sym(handle, "pcre2_code_free_8", &api.code_free) &&
              load_sym(handle, "pcre2_get_error_message_8", &api.get_err);
    if (!ok) {
        dlclose(handle);
        return;
    }
    (void)load_sym(handle, "pcre2_jit_compile_8", &api.jit_compile);
    api.available = true;
    g_pcre2 = api;
}

static const pcre2_api_t *get_pcre2_api(void) {
    pthread_once(&g_pcre2_once, init_pcre2_once);
    return g_pcre2.available ? &g_pcre2 : nullptr;
}
#endif

typedef struct {
    bool is_pcre2;
    bool global;
    bool ignore_empty;
    char *pattern_copy;
    size_t pattern_len;
    uint32_t flag_bits;
#if defined(CJQ_HAVE_PCRE2) && CJQ_HAVE_PCRE2
    pcre2_code *pcode;
    pcre2_match_data *pmd;
#endif
    regex_t posix_re;
    bool posix_valid;
} compiled_re_t;

static void compiled_re_destroy(compiled_re_t *re) {
    if (re == nullptr) {
        return;
    }
    free(re->pattern_copy);
    re->pattern_copy = nullptr;
    re->pattern_len = 0;
#if defined(CJQ_HAVE_PCRE2) && CJQ_HAVE_PCRE2
    if (re->is_pcre2) {
#if defined(CJQ_PCRE2_DLOPEN) && CJQ_PCRE2_DLOPEN
        const pcre2_api_t *api = get_pcre2_api();
        if (api != nullptr) {
            if (re->pmd != nullptr) api->md_free(re->pmd);
            if (re->pcode != nullptr) api->code_free(re->pcode);
        }
#else
        if (re->pmd != nullptr) pcre2_match_data_free_8(re->pmd);
        if (re->pcode != nullptr) pcre2_code_free_8(re->pcode);
#endif
        re->pmd = nullptr;
        re->pcode = nullptr;
    }
#endif
    if (re->posix_valid) {
        regfree(&re->posix_re);
        re->posix_valid = false;
    }
    re->is_pcre2 = false;
}

// ============================================================================
// Evaluator Core Structures
// ============================================================================

typedef struct cjq_fn_bind cjq_fn_bind_t;

typedef struct {
    const cjq_ast_t *ast;
    cjq_var_bind_t *vars;
    cjq_fn_bind_t *fns;
} cjq_closure_t;

struct cjq_fn_bind {
    const char *name;
    uint32_t name_len;
    const cjq_param_t *params;
    uint32_t param_count;
    const cjq_ast_t *body;
    const cjq_closure_t *filter_arg;
    cjq_var_bind_t *captured_vars;
    cjq_fn_bind_t *captured_fns;
    cjq_fn_bind_t *prev;
};

typedef struct {
    cjq_var_bind_t *vars;
    cjq_fn_bind_t *fns;
} eval_env_t;

typedef struct {
    cjq_eval_ctx_t *ctx;
    bool breaking;
    bool re_cache_init;
    const char *break_label;
    uint32_t break_label_len;
    uint32_t depth;
    uint32_t re_cache_next;
    compiled_re_t re_cache[CJQ_RE_CACHE_SIZE];
} eval_state_t;

CJQ_INLINE cjq_emit_fn cjq_opaque_emit(cjq_emit_fn fn) {
    __asm__("" : "+r"(fn));
    return fn;
}

CJQ_NOINLINE static bool eval_node_impl(eval_state_t *st, eval_env_t env, const cjq_ast_t *ast,
                                        cjq_val_t input, cjq_emit_fn emit, void *udata);

CJQ_INLINE bool eval_node(eval_state_t *st, eval_env_t env, const cjq_ast_t *ast, cjq_val_t input,
                          cjq_emit_fn emit, void *udata) {
    return eval_node_impl(st, env, ast, input, cjq_opaque_emit(emit), udata);
}

static bool st_aborted(const eval_state_t *st) {
    return st->ctx->has_error || st->ctx->is_halted || st->breaking;
}

static bool val_to_compact_json(cjq_buf_t *dst, cjq_val_t v) {
    static const cjq_fmt_opts_t opts = {
        .compact = true,
        .raw_output = false,
        .sort_keys = false,
        .use_color = false,
        .use_tab = false,
        .indent = 0,
    };
    return cjq_val_fmt(dst, v, &opts);
}

static bool val_to_text_buf(cjq_buf_t *dst, cjq_val_t v) {
    if (v.kind == CJQ_STR) {
        return cjq_buf_append(dst, v.u.str->ptr, v.u.str->len);
    }
    return val_to_compact_json(dst, v);
}

// Match jq's jv_dump_string_trunc(v, buf, 30) + "%s (%s)" formatting for error messages
static void fmt_val_trunc(cjq_val_t v, char *buf, size_t cap) {
    if (cap == 0) return;
    cjq_buf_t tmp;
    cjq_buf_init(&tmp);
    if (!val_to_compact_json(&tmp, v) || tmp.data == nullptr) {
        buf[0] = '\0';
        cjq_buf_destroy(&tmp);
        return;
    }
    size_t max_len = (cap > 30 ? 29 : cap - 1);
    if (tmp.len <= max_len) {
        memcpy(buf, tmp.data, tmp.len);
        buf[tmp.len] = '\0';
    } else if (v.kind == CJQ_STR && max_len >= 5) {
        size_t cut = max_len - 4; // room for "..." + closing '"'
        while (cut > 1 && ((unsigned char)tmp.data[cut] & 0xC0u) == 0x80u) {
            cut--;
        }
        memcpy(buf, tmp.data, cut);
        memcpy(buf + cut, "...\"", 4);
        buf[cut + 4] = '\0';
    } else if (max_len >= 4) {
        size_t cut = max_len - 3; // room for "..."
        while (cut > 0 && ((unsigned char)tmp.data[cut] & 0xC0u) == 0x80u) {
            cut--;
        }
        memcpy(buf, tmp.data, cut);
        memcpy(buf + cut, "...", 3);
        buf[cut + 3] = '\0';
    } else {
        memcpy(buf, tmp.data, max_len);
        buf[max_len] = '\0';
    }
    cjq_buf_destroy(&tmp);
}

static void fmt_type_val(cjq_val_t v, char *buf, size_t cap) {
    char tv[32];
    fmt_val_trunc(v, tv, sizeof(tv));
    snprintf(buf, cap, "%s (%s)", cjq_val_type_name(v), tv);
}

// Replace invalid UTF-8 byte sequences with U+FFFD (matching jq's jv_string_sized / base64d)
static bool append_sanitized_utf8(cjq_buf_t *dst, const unsigned char *in, size_t len) {
    static const char k_fffd[3] = {(char)0xEF, (char)0xBF, (char)0xBD};
    size_t i = 0;
    while (i < len) {
        unsigned char b = in[i];
        if (b < 0x80u) {
            if (!cjq_buf_append_ch(dst, (char)b)) return false;
            i++;
        } else if ((b & 0xE0u) == 0xC0u) {
            if (i + 1 < len && (in[i + 1] & 0xC0u) == 0x80u) {
                if (b >= 0xC2u) {
                    if (!cjq_buf_append(dst, (const char *)(in + i), 2)) return false;
                } else {
                    if (!cjq_buf_append(dst, k_fffd, 3)) return false;
                }
                i += 2;
            } else {
                if (!cjq_buf_append(dst, k_fffd, 3)) return false;
                i++;
            }
        } else if ((b & 0xF0u) == 0xE0u) {
            size_t cont = 0;
            if (i + 1 < len && (in[i + 1] & 0xC0u) == 0x80u) {
                cont = 1;
                if (i + 2 < len && (in[i + 2] & 0xC0u) == 0x80u) cont = 2;
            }
            if (cont == 2) {
                uint32_t cp = ((uint32_t)(b & 0x0Fu) << 12) |
                              ((uint32_t)(in[i + 1] & 0x3Fu) << 6) |
                              (uint32_t)(in[i + 2] & 0x3Fu);
                if (cp >= 0x800u && !(cp >= 0xD800u && cp <= 0xDFFFu)) {
                    if (!cjq_buf_append(dst, (const char *)(in + i), 3)) return false;
                } else {
                    if (!cjq_buf_append(dst, k_fffd, 3)) return false;
                }
                i += 3;
            } else {
                if (!cjq_buf_append(dst, k_fffd, 3)) return false;
                i += 1 + cont;
            }
        } else if ((b & 0xF8u) == 0xF0u) {
            size_t cont = 0;
            while (cont < 3 && i + 1 + cont < len && (in[i + 1 + cont] & 0xC0u) == 0x80u) {
                cont++;
            }
            if (cont == 3) {
                uint32_t cp = ((uint32_t)(b & 0x07u) << 18) |
                              ((uint32_t)(in[i + 1] & 0x3Fu) << 12) |
                              ((uint32_t)(in[i + 2] & 0x3Fu) << 6) |
                              (uint32_t)(in[i + 3] & 0x3Fu);
                if (cp >= 0x10000u && cp <= 0x10FFFFu) {
                    if (!cjq_buf_append(dst, (const char *)(in + i), 4)) return false;
                } else {
                    if (!cjq_buf_append(dst, k_fffd, 3)) return false;
                }
                i += 4;
            } else {
                if (!cjq_buf_append(dst, k_fffd, 3)) return false;
                i += 1 + cont;
            }
        } else {
            if (!cjq_buf_append(dst, k_fffd, 3)) return false;
            i++;
        }
    }
    return true;
}

static bool raise_err_val(eval_state_t *st, cjq_val_t err_val) {
    if (st->ctx->has_error || st->ctx->is_halted) {
        return false;
    }
    st->ctx->has_error = true;
    st->ctx->error_val = err_val;
    if (err_val.kind == CJQ_STR) {
        size_t n = err_val.u.str->len;
        if (n >= sizeof(st->ctx->err_msg)) {
            n = sizeof(st->ctx->err_msg) - 1;
        }
        memcpy(st->ctx->err_msg, err_val.u.str->ptr, n);
        st->ctx->err_msg[n] = '\0';
    } else {
        cjq_buf_t b;
        cjq_buf_init(&b);
        if (val_to_compact_json(&b, err_val) && b.data != nullptr) {
            size_t n = b.len;
            if (n >= sizeof(st->ctx->err_msg)) {
                n = sizeof(st->ctx->err_msg) - 1;
            }
            memcpy(st->ctx->err_msg, b.data, n);
            st->ctx->err_msg[n] = '\0';
        } else {
            st->ctx->err_msg[0] = '\0';
        }
        cjq_buf_destroy(&b);
    }
    return false;
}

static bool raise_err(eval_state_t *st, const char *fmt, ...) {
    if (st->ctx->has_error || st->ctx->is_halted) {
        return false;
    }
    char msg[512];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(msg, sizeof(msg), fmt, ap);
    va_end(ap);
    size_t len = (n < 0) ? 0 : ((size_t)n >= sizeof(msg) ? sizeof(msg) - 1 : (size_t)n);
    cjq_val_t sv = cjq_str_copy(st->ctx->arena, msg, len);
    return raise_err_val(st, sv);
}

// ============================================================================
// UTF-8 Utilities
// ============================================================================

static uint32_t utf8_decode_one(const char *s, size_t len, size_t *pos) {
    size_t i = *pos;
    if (i >= len) {
        return 0;
    }
    unsigned char b0 = (unsigned char)s[i];
    if (b0 < 0x80U) {
        *pos = i + 1;
        return b0;
    }
    if ((b0 & 0xE0U) == 0xC0U && i + 1 < len) {
        unsigned char b1 = (unsigned char)s[i + 1];
        if ((b1 & 0xC0U) == 0x80U) {
            *pos = i + 2;
            return ((uint32_t)(b0 & 0x1FU) << 6) | (uint32_t)(b1 & 0x3FU);
        }
    } else if ((b0 & 0xF0U) == 0xE0U && i + 2 < len) {
        unsigned char b1 = (unsigned char)s[i + 1];
        unsigned char b2 = (unsigned char)s[i + 2];
        if ((b1 & 0xC0U) == 0x80U && (b2 & 0xC0U) == 0x80U) {
            *pos = i + 3;
            return ((uint32_t)(b0 & 0x0FU) << 12) | ((uint32_t)(b1 & 0x3FU) << 6) |
                   (uint32_t)(b2 & 0x3FU);
        }
    } else if ((b0 & 0xF8U) == 0xF0U && i + 3 < len) {
        unsigned char b1 = (unsigned char)s[i + 1];
        unsigned char b2 = (unsigned char)s[i + 2];
        unsigned char b3 = (unsigned char)s[i + 3];
        if ((b1 & 0xC0U) == 0x80U && (b2 & 0xC0U) == 0x80U && (b3 & 0xC0U) == 0x80U) {
            *pos = i + 4;
            return ((uint32_t)(b0 & 0x07U) << 18) | ((uint32_t)(b1 & 0x3FU) << 12) |
                   ((uint32_t)(b2 & 0x3FU) << 6) | (uint32_t)(b3 & 0x3FU);
        }
    }
    *pos = i + 1;
    return 0xFFFDU;
}

static size_t utf8_encode_one(uint32_t cp, char out[4]) {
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
    if (cp <= 0x10FFFFU) {
        out[0] = (char)(0xF0U | (cp >> 18));
        out[1] = (char)(0x80U | ((cp >> 12) & 0x3FU));
        out[2] = (char)(0x80U | ((cp >> 6) & 0x3FU));
        out[3] = (char)(0x80U | (cp & 0x3FU));
        return 4;
    }
    out[0] = (char)0xEF;
    out[1] = (char)0xBF;
    out[2] = (char)0xBD;
    return 3;
}

static size_t utf8_cp_count(const char *s, size_t len) {
    size_t count = 0;
    for (size_t i = 0; i < len; ++i) {
        if (((unsigned char)s[i] & 0xC0U) != 0x80U) {
            count++;
        }
    }
    return count;
}

static size_t utf8_byte_offset(const char *s, size_t len, size_t cp_idx) {
    size_t pos = 0;
    size_t cp = 0;
    while (pos < len && cp < cp_idx) {
        (void)utf8_decode_one(s, len, &pos);
        cp++;
    }
    return pos;
}

static size_t utf8_cp_offset(const char *s, size_t byte_off) {
    return utf8_cp_count(s, byte_off);
}

static bool is_unicode_ws(uint32_t cp) {
    if (cp <= 0x20U) {
        return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f';
    }
    if (cp == 0x0085U || cp == 0x00A0U || cp == 0x1680U || cp == 0x2028U || cp == 0x2029U ||
        cp == 0x202FU || cp == 0x205FU || cp == 0x3000U) {
        return true;
    }
    return cp >= 0x2000U && cp <= 0x200AU;
}

// ============================================================================
// Value & Collection Helpers
// ============================================================================

static cjq_val_t obj_shallow_clone(cjq_arena_t *a, cjq_val_t obj) {
    if (obj.kind != CJQ_OBJ) {
        return cjq_obj_new(a, 4);
    }
    uint32_t n = obj.u.obj->len;
    cjq_val_t dst = cjq_obj_new(a, n > 4 ? n : 4);
    for (uint32_t i = 0; i < n; ++i) {
        const cjq_kv_t *kv = &obj.u.obj->pairs[i];
        cjq_obj_set(a, dst, kv->key, kv->key_len, kv->val);
    }
    return dst;
}

static cjq_val_t arr_shallow_clone(cjq_arena_t *a, cjq_val_t arr) {
    if (arr.kind != CJQ_ARR) {
        return cjq_arr_new(a, 4);
    }
    uint32_t n = arr.u.arr->len;
    cjq_val_t dst = cjq_arr_new(a, n > 4 ? n : 4);
    for (uint32_t i = 0; i < n; ++i) {
        cjq_arr_push(a, dst, arr.u.arr->items[i]);
    }
    return dst;
}

static cjq_val_t num_from_double(cjq_arena_t *a, double d) {
    return cjq_num(a, d);
}

static cjq_val_t int_or_double_round(cjq_arena_t *a, double d) {
    if (isfinite(d) && d >= -9007199254740992.0 && d <= 9007199254740992.0 && trunc(d) == d) {
        return cjq_int((int64_t)d);
    }
    return cjq_num(a, d);
}

static bool val_to_i64_ceil(cjq_val_t v, int64_t *out) {
    if (v.kind == CJQ_INT) {
        *out = v.u.i64;
        return true;
    }
    if (v.kind == CJQ_NUM) {
        double d = v.u.num->d;
        if (isnan(d)) {
            return false;
        }
        if (d <= (double)INT64_MIN) {
            *out = INT64_MIN;
            return true;
        }
        if (d >= (double)INT64_MAX) {
            *out = INT64_MAX;
            return true;
        }
        *out = (int64_t)ceil(d);
        return true;
    }
    return false;
}

static bool val_to_i64_floor(cjq_val_t v, int64_t *out) {
    if (v.kind == CJQ_INT) {
        *out = v.u.i64;
        return true;
    }
    if (v.kind == CJQ_NUM) {
        double d = v.u.num->d;
        if (isnan(d)) {
            return false;
        }
        if (d <= (double)INT64_MIN) {
            *out = INT64_MIN;
            return true;
        }
        if (d >= (double)INT64_MAX) {
            *out = INT64_MAX;
            return true;
        }
        *out = (int64_t)floor(d);
        return true;
    }
    return false;
}

static bool val_to_i64_trunc(cjq_val_t v, int64_t *out) {
    if (v.kind == CJQ_INT) {
        *out = v.u.i64;
        return true;
    }
    if (v.kind == CJQ_NUM) {
        double d = v.u.num->d;
        if (!isfinite(d)) {
            return false;
        }
        if (d <= (double)INT64_MIN) {
            *out = INT64_MIN;
            return true;
        }
        if (d >= (double)INT64_MAX) {
            *out = INT64_MAX;
            return true;
        }
        *out = (int64_t)d;
        return true;
    }
    return false;
}

static void resolve_slice_bounds(int64_t len, bool has_start, int64_t start, bool has_end,
                                 int64_t end, int64_t *out_s, int64_t *out_e) {
    int64_t s = has_start ? start : 0;
    int64_t e = has_end ? end : len;
    if (s < 0) s += len;
    if (e < 0) e += len;
    if (s < 0) s = 0;
    if (s > len) s = len;
    if (e < 0) e = 0;
    if (e > len) e = len;
    if (e < s) e = s;
    *out_s = s;
    *out_e = e;
}

static bool deep_merge_objs_rec(eval_state_t *st, cjq_val_t lhs, cjq_val_t rhs, uint32_t depth,
                                cjq_val_t *out) {
    if (CJQ_UNLIKELY(depth > CJQ_DATA_MAX_DEPTH)) {
        return raise_err(st, "Object merge too deep");
    }
    cjq_arena_t *a = st->ctx->arena;
    cjq_val_t res = obj_shallow_clone(a, lhs);
    for (uint32_t i = 0; i < rhs.u.obj->len; ++i) {
        const cjq_kv_t *kv = &rhs.u.obj->pairs[i];
        cjq_val_t existing = cjq_null();
        if (cjq_obj_get(res, kv->key, kv->key_len, &existing) && existing.kind == CJQ_OBJ &&
            kv->val.kind == CJQ_OBJ) {
            cjq_val_t merged = cjq_null();
            if (!deep_merge_objs_rec(st, existing, kv->val, depth + 1u, &merged)) {
                return false;
            }
            cjq_obj_set(a, res, kv->key, kv->key_len, merged);
        } else {
            cjq_obj_set(a, res, kv->key, kv->key_len, kv->val);
        }
    }
    *out = res;
    return true;
}

static cjq_val_t str_split_literal(cjq_arena_t *a, const char *s, size_t slen, const char *sep,
                                   size_t seplen) {
    cjq_val_t arr = cjq_arr_new(a, 8);
    if (seplen == 0) {
        size_t pos = 0;
        while (pos < slen) {
            size_t start = pos;
            (void)utf8_decode_one(s, slen, &pos);
            cjq_arr_push(a, arr, cjq_str_copy(a, s + start, pos - start));
        }
        return arr;
    }
    if (slen == 0) {
        return arr;
    }
    const char *cur = s;
    const char *end = s + slen;
    for (;;) {
        const char *hit = cjq_simd_find_exact(cur, (size_t)(end - cur), sep, seplen);
        if (hit == nullptr) {
            cjq_arr_push(a, arr, cjq_str_copy(a, cur, (size_t)(end - cur)));
            break;
        }
        cjq_arr_push(a, arr, cjq_str_copy(a, cur, (size_t)(hit - cur)));
        cur = hit + seplen;
    }
    return arr;
}

static bool apply_binop_values(eval_state_t *st, cjq_binop_t op, cjq_val_t lv, cjq_val_t rv,
                               cjq_val_t *out) {
    cjq_arena_t *a = st->ctx->arena;

    switch (op) {
    case CJQ_OP_EQ: {
        bool td = false;
        bool eq = cjq_val_eq_checked(lv, rv, &td);
        if (CJQ_UNLIKELY(td)) return raise_err(st, "Equality check too deep");
        *out = cjq_bool(eq);
        return true;
    }
    case CJQ_OP_NE: {
        bool td = false;
        bool eq = cjq_val_eq_checked(lv, rv, &td);
        if (CJQ_UNLIKELY(td)) return raise_err(st, "Equality check too deep");
        *out = cjq_bool(!eq);
        return true;
    }
    case CJQ_OP_LT: {
        bool td = false;
        int c = cjq_val_cmp_checked(lv, rv, &td);
        if (CJQ_UNLIKELY(td)) return raise_err(st, "Comparison too deep");
        *out = cjq_bool(c < 0);
        return true;
    }
    case CJQ_OP_LE: {
        bool td = false;
        int c = cjq_val_cmp_checked(lv, rv, &td);
        if (CJQ_UNLIKELY(td)) return raise_err(st, "Comparison too deep");
        *out = cjq_bool(c <= 0);
        return true;
    }
    case CJQ_OP_GT: {
        bool td = false;
        int c = cjq_val_cmp_checked(lv, rv, &td);
        if (CJQ_UNLIKELY(td)) return raise_err(st, "Comparison too deep");
        *out = cjq_bool(c > 0);
        return true;
    }
    case CJQ_OP_GE: {
        bool td = false;
        int c = cjq_val_cmp_checked(lv, rv, &td);
        if (CJQ_UNLIKELY(td)) return raise_err(st, "Comparison too deep");
        *out = cjq_bool(c >= 0);
        return true;
    }

    case CJQ_OP_ADD:
        if (lv.kind == CJQ_NULL) {
            *out = rv;
            return true;
        }
        if (rv.kind == CJQ_NULL) {
            *out = lv;
            return true;
        }
        if (lv.kind == CJQ_INT && rv.kind == CJQ_INT) {
            int64_t r = 0;
            if (!ckd_add(&r, lv.u.i64, rv.u.i64)) {
                *out = cjq_int(r);
                return true;
            }
            *out = num_from_double(a, (double)lv.u.i64 + (double)rv.u.i64);
            return true;
        }
        if (cjq_val_is_num(lv) && cjq_val_is_num(rv)) {
            *out = num_from_double(a, cjq_val_as_double(lv) + cjq_val_as_double(rv));
            return true;
        }
        if (lv.kind == CJQ_STR && rv.kind == CJQ_STR) {
            size_t total = 0;
            if (ckd_add(&total, (size_t)lv.u.str->len, (size_t)rv.u.str->len) ||
                total > CJQ_MAX_STR_REPEAT) {
                return raise_err(st, "String too long");
            }
            char *dst = (char *)cjq_arena_alloc_aligned(a, total + 1, 1);
            if (dst == nullptr) {
                return raise_err(st, "out of memory");
            }
            if (lv.u.str->len > 0) memcpy(dst, lv.u.str->ptr, lv.u.str->len);
            if (rv.u.str->len > 0) memcpy(dst + lv.u.str->len, rv.u.str->ptr, rv.u.str->len);
            dst[total] = '\0';
            *out = cjq_str_view(a, dst, total);
            return true;
        }
        if (lv.kind == CJQ_ARR && rv.kind == CJQ_ARR) {
            size_t total_sz = (size_t)lv.u.arr->len + (size_t)rv.u.arr->len;
            if (total_sz > (size_t)CJQ_MAX_ARRAY_EXPAND) {
                return raise_err(st, "Array too large");
            }
            uint32_t total = (uint32_t)total_sz;
            cjq_val_t arr = cjq_arr_new(a, total > 4 ? total : 4);
            if (arr.kind != CJQ_ARR) {
                return raise_err(st, "out of memory");
            }
            for (uint32_t i = 0; i < lv.u.arr->len; ++i) {
                if (!cjq_arr_push(a, arr, lv.u.arr->items[i])) {
                    return raise_err(st, "out of memory");
                }
            }
            for (uint32_t i = 0; i < rv.u.arr->len; ++i) {
                if (!cjq_arr_push(a, arr, rv.u.arr->items[i])) {
                    return raise_err(st, "out of memory");
                }
            }
            *out = arr;
            return true;
        }
        if (lv.kind == CJQ_OBJ && rv.kind == CJQ_OBJ) {
            cjq_val_t obj = obj_shallow_clone(a, lv);
            for (uint32_t i = 0; i < rv.u.obj->len; ++i) {
                const cjq_kv_t *kv = &rv.u.obj->pairs[i];
                cjq_obj_set(a, obj, kv->key, kv->key_len, kv->val);
            }
            *out = obj;
            return true;
        }
        {
            char t1[64], t2[64];
            fmt_type_val(lv, t1, sizeof(t1));
            fmt_type_val(rv, t2, sizeof(t2));
            return raise_err(st, "%s and %s cannot be added", t1, t2);
        }

    case CJQ_OP_SUB:
        if (lv.kind == CJQ_INT && rv.kind == CJQ_INT) {
            int64_t r = 0;
            if (!ckd_sub(&r, lv.u.i64, rv.u.i64)) {
                *out = cjq_int(r);
                return true;
            }
            *out = num_from_double(a, (double)lv.u.i64 - (double)rv.u.i64);
            return true;
        }
        if (cjq_val_is_num(lv) && cjq_val_is_num(rv)) {
            *out = num_from_double(a, cjq_val_as_double(lv) - cjq_val_as_double(rv));
            return true;
        }
        if (lv.kind == CJQ_ARR && rv.kind == CJQ_ARR) {
            cjq_val_t arr = cjq_arr_new(a, lv.u.arr->len > 4 ? lv.u.arr->len : 4);
            for (uint32_t i = 0; i < lv.u.arr->len; ++i) {
                bool found = false;
                for (uint32_t j = 0; j < rv.u.arr->len; ++j) {
                    if (cjq_val_eq(lv.u.arr->items[i], rv.u.arr->items[j])) {
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    cjq_arr_push(a, arr, lv.u.arr->items[i]);
                }
            }
            *out = arr;
            return true;
        }
        {
            char t1[64], t2[64];
            fmt_type_val(lv, t1, sizeof(t1));
            fmt_type_val(rv, t2, sizeof(t2));
            return raise_err(st, "%s and %s cannot be subtracted", t1, t2);
        }

    case CJQ_OP_MUL:
        if (lv.kind == CJQ_INT && rv.kind == CJQ_INT) {
            int64_t r = 0;
            if (!ckd_mul(&r, lv.u.i64, rv.u.i64)) {
                *out = cjq_int(r);
                return true;
            }
            *out = num_from_double(a, (double)lv.u.i64 * (double)rv.u.i64);
            return true;
        }
        if (cjq_val_is_num(lv) && cjq_val_is_num(rv)) {
            *out = num_from_double(a, cjq_val_as_double(lv) * cjq_val_as_double(rv));
            return true;
        }
        if ((lv.kind == CJQ_STR && cjq_val_is_num(rv)) ||
            (cjq_val_is_num(lv) && rv.kind == CJQ_STR)) {
            cjq_val_t sv = (lv.kind == CJQ_STR) ? lv : rv;
            cjq_val_t nv = (lv.kind == CJQ_STR) ? rv : lv;
            double dn = cjq_val_as_double(nv);
            if (isnan(dn) || dn < 0.0) {
                *out = cjq_null();
                return true;
            }
            if (dn == 0.0 || sv.u.str->len == 0) {
                *out = cjq_str_view(a, "", 0);
                return true;
            }
            if (!isfinite(dn) || dn > (double)CJQ_MAX_STR_REPEAT) {
                return raise_err(st, "Repeat string result too long");
            }
            size_t reps = (size_t)dn;
            size_t total = 0;
            if (ckd_mul(&total, reps, (size_t)sv.u.str->len) || total > CJQ_MAX_STR_REPEAT) {
                return raise_err(st, "Repeat string result too long");
            }
            char *dst = (char *)cjq_arena_alloc_aligned(a, total + 1, 1);
            if (dst == nullptr) {
                return raise_err(st, "out of memory");
            }
            size_t unit = sv.u.str->len;
            for (size_t i = 0; i < reps; ++i) {
                memcpy(dst + i * unit, sv.u.str->ptr, unit);
            }
            dst[total] = '\0';
            *out = cjq_str_view(a, dst, total);
            return true;
        }
        if (lv.kind == CJQ_OBJ && rv.kind == CJQ_OBJ) {
            return deep_merge_objs_rec(st, lv, rv, 0, out);
        }
        return raise_err(st, "%s and %s cannot be multiplied", cjq_val_type_name(lv),
                         cjq_val_type_name(rv));

    case CJQ_OP_DIV:
        if (cjq_val_is_num(lv) && cjq_val_is_num(rv)) {
            double dr = cjq_val_as_double(rv);
            if (dr == 0.0) {
                char t1[64], t2[64];
                fmt_type_val(lv, t1, sizeof(t1));
                fmt_type_val(rv, t2, sizeof(t2));
                return raise_err(st, "%s and %s cannot be divided because the divisor is zero", t1,
                                 t2);
            }
            if (lv.kind == CJQ_INT && rv.kind == CJQ_INT &&
                !(lv.u.i64 == INT64_MIN && rv.u.i64 == -1) && (lv.u.i64 % rv.u.i64 == 0)) {
                *out = cjq_int(lv.u.i64 / rv.u.i64);
                return true;
            }
            *out = num_from_double(a, cjq_val_as_double(lv) / dr);
            return true;
        }
        if (lv.kind == CJQ_STR && rv.kind == CJQ_STR) {
            *out = str_split_literal(a, lv.u.str->ptr, lv.u.str->len, rv.u.str->ptr, rv.u.str->len);
            return true;
        }
        {
            char t1[64], t2[64];
            fmt_type_val(lv, t1, sizeof(t1));
            fmt_type_val(rv, t2, sizeof(t2));
            return raise_err(st, "%s and %s cannot be divided", t1, t2);
        }

    case CJQ_OP_MOD:
        if (cjq_val_is_num(lv) && cjq_val_is_num(rv)) {
            double dl = cjq_val_as_double(lv);
            double dr = cjq_val_as_double(rv);
            if (isnan(dl) || isnan(dr)) {
                *out = num_from_double(a, (double)NAN);
                return true;
            }
            int64_t li = 0;
            int64_t ri = 0;
            if (lv.kind == CJQ_INT) {
                li = lv.u.i64;
            } else if (dl >= (double)INT64_MAX) {
                li = INT64_MAX;
            } else if (dl <= (double)INT64_MIN) {
                li = INT64_MIN;
            } else {
                li = (int64_t)dl;
            }
            if (rv.kind == CJQ_INT) {
                ri = rv.u.i64;
            } else if (dr >= (double)INT64_MAX) {
                ri = INT64_MAX;
            } else if (dr <= (double)INT64_MIN) {
                ri = INT64_MIN;
            } else {
                ri = (int64_t)dr;
            }
            if (ri == 0) {
                char t1[64], t2[64];
                fmt_type_val(lv, t1, sizeof(t1));
                fmt_type_val(rv, t2, sizeof(t2));
                return raise_err(
                    st, "%s and %s cannot be divided (remainder) because the divisor is zero", t1,
                    t2);
            }
            if (li == INT64_MIN && ri == -1) {
                *out = cjq_int(0);
                return true;
            }
            *out = cjq_int(li % ri);
            return true;
        }
        {
            char t1[64], t2[64];
            fmt_type_val(lv, t1, sizeof(t1));
            fmt_type_val(rv, t2, sizeof(t2));
            return raise_err(st, "%s and %s cannot be divided (remainder)", t1, t2);
        }

    default:
        return raise_err(st, "invalid binary operator");
    }
}

static bool val_same_jq_type(cjq_val_t a, cjq_val_t b) {
    if (a.kind == b.kind) return true;
    if (cjq_val_is_num(a) && cjq_val_is_num(b)) return true;
    if ((a.kind == CJQ_TRUE || a.kind == CJQ_FALSE) &&
        (b.kind == CJQ_TRUE || b.kind == CJQ_FALSE)) {
        return true;
    }
    return false;
}

static bool val_contains_rec(eval_state_t *st, cjq_val_t a, cjq_val_t b, uint32_t depth,
                             bool *out) {
    if (CJQ_UNLIKELY(depth > CJQ_DATA_MAX_DEPTH)) {
        return raise_err(st, "Containment check too deep");
    }
    if (!val_same_jq_type(a, b)) {
        if (depth > 0) {
            *out = false;
            return true;
        }
        return raise_err(st, "%s and %s cannot have their containment checked",
                         cjq_val_type_name(a), cjq_val_type_name(b));
    }
    if (a.kind == CJQ_STR) {
        if (b.u.str->len == 0) {
            *out = true;
            return true;
        }
        *out = cjq_simd_find_exact(a.u.str->ptr, a.u.str->len, b.u.str->ptr, b.u.str->len) !=
               nullptr;
        return true;
    }
    if (a.kind == CJQ_ARR) {
        for (uint32_t j = 0; j < b.u.arr->len; ++j) {
            bool matched = false;
            for (uint32_t i = 0; i < a.u.arr->len; ++i) {
                bool sub = false;
                if (a.u.arr->items[i].kind == b.u.arr->items[j].kind ||
                    (cjq_val_is_num(a.u.arr->items[i]) && cjq_val_is_num(b.u.arr->items[j]))) {
                    if (!val_contains_rec(st, a.u.arr->items[i], b.u.arr->items[j], depth + 1u,
                                          &sub)) {
                        return false;
                    }
                    if (sub) {
                        matched = true;
                        break;
                    }
                }
            }
            if (!matched) {
                *out = false;
                return true;
            }
        }
        *out = true;
        return true;
    }
    if (a.kind == CJQ_OBJ) {
        for (uint32_t j = 0; j < b.u.obj->len; ++j) {
            const cjq_kv_t *bkv = &b.u.obj->pairs[j];
            cjq_val_t av = cjq_null();
            if (!cjq_obj_get(a, bkv->key, bkv->key_len, &av)) {
                *out = false;
                return true;
            }
            bool sub = false;
            if (!val_contains_rec(st, av, bkv->val, depth + 1u, &sub)) {
                return false;
            }
            if (!sub) {
                *out = false;
                return true;
            }
        }
        *out = true;
        return true;
    }
    *out = cjq_val_eq(a, b);
    return true;
}

static bool val_contains(eval_state_t *st, cjq_val_t a, cjq_val_t b, bool *out) {
    return val_contains_rec(st, a, b, 0, out);
}

// ============================================================================
// Format Strings (@text, @json, @html, @uri, @csv, @tsv, @sh, @base64, @base64d)
// ============================================================================

static bool append_base64(cjq_buf_t *dst, const unsigned char *in, size_t len) {
    static const char tbl[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    size_t i = 0;
    while (i + 3 <= len) {
        uint32_t v = ((uint32_t)in[i] << 16) | ((uint32_t)in[i + 1] << 8) | (uint32_t)in[i + 2];
        char out[4] = {tbl[(v >> 18) & 63], tbl[(v >> 12) & 63], tbl[(v >> 6) & 63], tbl[v & 63]};
        if (!cjq_buf_append(dst, out, 4)) return false;
        i += 3;
    }
    size_t rem = len - i;
    if (rem == 1) {
        uint32_t v = (uint32_t)in[i] << 16;
        char out[4] = {tbl[(v >> 18) & 63], tbl[(v >> 12) & 63], '=', '='};
        if (!cjq_buf_append(dst, out, 4)) return false;
    } else if (rem == 2) {
        uint32_t v = ((uint32_t)in[i] << 16) | ((uint32_t)in[i + 1] << 8);
        char out[4] = {tbl[(v >> 18) & 63], tbl[(v >> 12) & 63], tbl[(v >> 6) & 63], '='};
        if (!cjq_buf_append(dst, out, 4)) return false;
    }
    return true;
}

static int b64_dec_char(unsigned char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return 26 + (c - 'a');
    if (c >= '0' && c <= '9') return 52 + (c - '0');
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

// Returns 0 on success, 1 on invalid base64 char/padding, 2 on trailing base64 byte
static int decode_base64_strict(cjq_buf_t *dst, const char *in, size_t len) {
    size_t data_len = 0;
    bool seen_pad = false;
    for (size_t i = 0; i < len; ++i) {
        unsigned char c = (unsigned char)in[i];
        if (c == '=') {
            seen_pad = true;
            continue;
        }
        if (seen_pad) {
            return 1;
        }
        if (b64_dec_char(c) < 0) {
            return 1;
        }
        data_len++;
    }
    if ((data_len & 3u) == 1u) {
        return 2;
    }
    cjq_buf_t raw;
    cjq_buf_init(&raw);
    uint32_t acc = 0;
    int bits = 0;
    for (size_t i = 0; i < data_len; ++i) {
        int v = b64_dec_char((unsigned char)in[i]);
        acc = (acc << 6) | (uint32_t)v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            cjq_buf_append_ch(&raw, (char)((acc >> bits) & 0xFFU));
        }
    }
    if (raw.len > 0) {
        append_sanitized_utf8(dst, (const unsigned char *)raw.data, raw.len);
    }
    cjq_buf_destroy(&raw);
    return 0;
}

static int hex_val_ch(unsigned char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

static bool append_sh_scalar(eval_state_t *st, cjq_buf_t *dst, cjq_val_t v) {
    if (v.kind == CJQ_ARR || v.kind == CJQ_OBJ) {
        return raise_err(st, "%s cannot be escaped for shell", cjq_val_type_name(v));
    }
    if (v.kind == CJQ_STR) {
        cjq_buf_append_ch(dst, '\'');
        for (uint32_t i = 0; i < v.u.str->len; ++i) {
            char c = v.u.str->ptr[i];
            if (c == '\'') {
                cjq_buf_append(dst, "'\\''", 4);
            } else {
                cjq_buf_append_ch(dst, c);
            }
        }
        cjq_buf_append_ch(dst, '\'');
        return true;
    }
    return val_to_compact_json(dst, v);
}

static bool apply_format(eval_state_t *st, const char *name, size_t name_len, cjq_val_t v,
                         cjq_val_t *out) {
    cjq_arena_t *a = st->ctx->arena;
    cjq_buf_t dst;
    cjq_buf_init(&dst);

    if (name_len == 4 && memcmp(name, "text", 4) == 0) {
        if (v.kind == CJQ_STR) {
            *out = v;
            cjq_buf_destroy(&dst);
            return true;
        }
        val_to_compact_json(&dst, v);
        *out = cjq_str_copy(a, dst.data != nullptr ? dst.data : "", dst.len);
        cjq_buf_destroy(&dst);
        return true;
    }
    if (name_len == 4 && memcmp(name, "json", 4) == 0) {
        val_to_compact_json(&dst, v);
        *out = cjq_str_copy(a, dst.data != nullptr ? dst.data : "", dst.len);
        cjq_buf_destroy(&dst);
        return true;
    }
    if (name_len == 4 && memcmp(name, "html", 4) == 0) {
        cjq_buf_t tmp;
        cjq_buf_init(&tmp);
        val_to_text_buf(&tmp, v);
        for (size_t i = 0; i < tmp.len; ++i) {
            switch (tmp.data[i]) {
            case '<': cjq_buf_append(&dst, "&lt;", 4); break;
            case '>': cjq_buf_append(&dst, "&gt;", 4); break;
            case '\'': cjq_buf_append(&dst, "&apos;", 6); break;
            case '"': cjq_buf_append(&dst, "&quot;", 6); break;
            case '&': cjq_buf_append(&dst, "&amp;", 5); break;
            default: cjq_buf_append_ch(&dst, tmp.data[i]); break;
            }
        }
        cjq_buf_destroy(&tmp);
        *out = cjq_str_copy(a, dst.data != nullptr ? dst.data : "", dst.len);
        cjq_buf_destroy(&dst);
        return true;
    }
    if (name_len == 3 && memcmp(name, "uri", 3) == 0) {
        static const char hex[] = "0123456789ABCDEF";
        cjq_buf_t tmp;
        cjq_buf_init(&tmp);
        val_to_text_buf(&tmp, v);
        for (size_t i = 0; i < tmp.len; ++i) {
            unsigned char c = (unsigned char)tmp.data[i];
            if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') ||
                c == '-' || c == '_' || c == '.' || c == '~') {
                cjq_buf_append_ch(&dst, (char)c);
            } else {
                char enc[3] = {'%', hex[c >> 4], hex[c & 15]};
                cjq_buf_append(&dst, enc, 3);
            }
        }
        cjq_buf_destroy(&tmp);
        *out = cjq_str_copy(a, dst.data != nullptr ? dst.data : "", dst.len);
        cjq_buf_destroy(&dst);
        return true;
    }
    if (name_len == 4 && memcmp(name, "urid", 4) == 0) {
        cjq_buf_t tmp;
        cjq_buf_init(&tmp);
        val_to_text_buf(&tmp, v);
        cjq_buf_t raw;
        cjq_buf_init(&raw);
        for (size_t i = 0; i < tmp.len; ++i) {
            if (tmp.data[i] == '%') {
                if (i + 2 >= tmp.len) {
                    cjq_buf_destroy(&raw);
                    cjq_buf_destroy(&tmp);
                    cjq_buf_destroy(&dst);
                    char tv[64];
                    fmt_type_val(v, tv, sizeof(tv));
                    return raise_err(st, "%s is not a valid uri encoding", tv);
                }
                int h1 = hex_val_ch((unsigned char)tmp.data[i + 1]);
                int h2 = hex_val_ch((unsigned char)tmp.data[i + 2]);
                if (h1 < 0 || h2 < 0) {
                    cjq_buf_destroy(&raw);
                    cjq_buf_destroy(&tmp);
                    cjq_buf_destroy(&dst);
                    char tv[64];
                    fmt_type_val(v, tv, sizeof(tv));
                    return raise_err(st, "%s is not a valid uri encoding", tv);
                }
                cjq_buf_append_ch(&raw, (char)((h1 << 4) | h2));
                i += 2;
            } else {
                cjq_buf_append_ch(&raw, tmp.data[i]);
            }
        }
        if (raw.len > 0) {
            append_sanitized_utf8(&dst, (const unsigned char *)raw.data, raw.len);
        }
        cjq_buf_destroy(&raw);
        cjq_buf_destroy(&tmp);
        *out = cjq_str_copy(a, dst.data != nullptr ? dst.data : "", dst.len);
        cjq_buf_destroy(&dst);
        return true;
    }
    if (name_len == 3 && memcmp(name, "csv", 3) == 0) {
        if (v.kind != CJQ_ARR) {
            cjq_buf_destroy(&dst);
            return raise_err(st, "%s cannot be csv-formatted, only array", cjq_val_type_name(v));
        }
        for (uint32_t i = 0; i < v.u.arr->len; ++i) {
            if (i > 0) cjq_buf_append_ch(&dst, ',');
            cjq_val_t el = v.u.arr->items[i];
            if (el.kind == CJQ_NULL) {
                continue;
            }
            if (el.kind == CJQ_STR) {
                cjq_buf_append_ch(&dst, '"');
                for (uint32_t j = 0; j < el.u.str->len; ++j) {
                    char c = el.u.str->ptr[j];
                    if (c == '"') cjq_buf_append(&dst, "\"\"", 2);
                    else cjq_buf_append_ch(&dst, c);
                }
                cjq_buf_append_ch(&dst, '"');
            } else if (el.kind == CJQ_ARR || el.kind == CJQ_OBJ) {
                cjq_buf_destroy(&dst);
                return raise_err(st, "%s is not valid in a csv row", cjq_val_type_name(el));
            } else {
                val_to_compact_json(&dst, el);
            }
        }
        *out = cjq_str_copy(a, dst.data != nullptr ? dst.data : "", dst.len);
        cjq_buf_destroy(&dst);
        return true;
    }
    if (name_len == 3 && memcmp(name, "tsv", 3) == 0) {
        if (v.kind != CJQ_ARR) {
            cjq_buf_destroy(&dst);
            return raise_err(st, "%s cannot be tsv-formatted, only array", cjq_val_type_name(v));
        }
        for (uint32_t i = 0; i < v.u.arr->len; ++i) {
            if (i > 0) cjq_buf_append_ch(&dst, '\t');
            cjq_val_t el = v.u.arr->items[i];
            if (el.kind == CJQ_NULL) {
                continue;
            }
            if (el.kind == CJQ_STR) {
                for (uint32_t j = 0; j < el.u.str->len; ++j) {
                    char c = el.u.str->ptr[j];
                    switch (c) {
                    case '\t': cjq_buf_append(&dst, "\\t", 2); break;
                    case '\r': cjq_buf_append(&dst, "\\r", 2); break;
                    case '\n': cjq_buf_append(&dst, "\\n", 2); break;
                    case '\\': cjq_buf_append(&dst, "\\\\", 2); break;
                    default: cjq_buf_append_ch(&dst, c); break;
                    }
                }
            } else if (el.kind == CJQ_ARR || el.kind == CJQ_OBJ) {
                cjq_buf_destroy(&dst);
                return raise_err(st, "%s is not valid in a tsv row", cjq_val_type_name(el));
            } else {
                val_to_compact_json(&dst, el);
            }
        }
        *out = cjq_str_copy(a, dst.data != nullptr ? dst.data : "", dst.len);
        cjq_buf_destroy(&dst);
        return true;
    }
    if (name_len == 2 && memcmp(name, "sh", 2) == 0) {
        if (v.kind == CJQ_ARR) {
            for (uint32_t i = 0; i < v.u.arr->len; ++i) {
                if (i > 0) cjq_buf_append_ch(&dst, ' ');
                if (!append_sh_scalar(st, &dst, v.u.arr->items[i])) {
                    cjq_buf_destroy(&dst);
                    return false;
                }
            }
        } else {
            if (!append_sh_scalar(st, &dst, v)) {
                cjq_buf_destroy(&dst);
                return false;
            }
        }
        *out = cjq_str_copy(a, dst.data != nullptr ? dst.data : "", dst.len);
        cjq_buf_destroy(&dst);
        return true;
    }
    if (name_len == 6 && memcmp(name, "base64", 6) == 0) {
        cjq_buf_t tmp;
        cjq_buf_init(&tmp);
        val_to_text_buf(&tmp, v);
        append_base64(&dst, (const unsigned char *)(tmp.data != nullptr ? tmp.data : ""), tmp.len);
        cjq_buf_destroy(&tmp);
        *out = cjq_str_copy(a, dst.data != nullptr ? dst.data : "", dst.len);
        cjq_buf_destroy(&dst);
        return true;
    }
    if (name_len == 7 && memcmp(name, "base64d", 7) == 0) {
        if (v.kind != CJQ_STR) {
            cjq_buf_destroy(&dst);
            char tv[64];
            fmt_type_val(v, tv, sizeof(tv));
            return raise_err(st, "%s cannot be base64-decoded, only string", tv);
        }
        int brc = decode_base64_strict(&dst, v.u.str->ptr, v.u.str->len);
        if (brc != 0) {
            cjq_buf_destroy(&dst);
            char tv[64];
            fmt_type_val(v, tv, sizeof(tv));
            if (brc == 2) {
                return raise_err(st, "%s trailing base64 byte found", tv);
            }
            return raise_err(st, "%s is not valid base64 data", tv);
        }
        *out = cjq_str_copy(a, dst.data != nullptr ? dst.data : "", dst.len);
        cjq_buf_destroy(&dst);
        return true;
    }

    cjq_buf_destroy(&dst);
    return raise_err(st, "unknown format @%.*s", (int)name_len, name);
}

// ============================================================================
// Collecting Helper (collect emitted values into a cjq_val_t array)
// ============================================================================

typedef struct {
    cjq_arena_t *arena;
    cjq_val_t arr;
} collect_ctx_t;

static bool collect_emit_cb(cjq_val_t v, void *udata) {
    collect_ctx_t *cc = (collect_ctx_t *)udata;
    return cjq_arr_push(cc->arena, cc->arr, v);
}

static bool eval_collect(eval_state_t *st, eval_env_t env, const cjq_ast_t *ast, cjq_val_t input,
                         cjq_val_t *out_arr) {
    collect_ctx_t cc = {
        .arena = st->ctx->arena,
        .arr = cjq_arr_new(st->ctx->arena, 4),
    };
    bool ok = eval_node(st, env, ast, input, collect_emit_cb, &cc);
    if (!ok) {
        return false;
    }
    *out_arr = cc.arr;
    return true;
}

// ============================================================================
// Path Engine: getpath, setpath, delpaths, eval_path_expr
// ============================================================================

static bool is_slice_seg(cjq_val_t seg, bool *has_s, int64_t *s_out, bool *has_e, int64_t *e_out) {
    if (seg.kind != CJQ_OBJ) {
        return false;
    }
    cjq_val_t sv = cjq_null();
    cjq_val_t ev = cjq_null();
    bool hs = cjq_obj_get(seg, "start", 5, &sv) && sv.kind != CJQ_NULL;
    bool he = cjq_obj_get(seg, "end", 3, &ev) && ev.kind != CJQ_NULL;
    if (!hs && !he) {
        // Could be {"start": null, "end": null}
        if (!cjq_obj_has(seg, "start", 5) && !cjq_obj_has(seg, "end", 3)) {
            return false;
        }
    }
    int64_t si = 0;
    int64_t ei = 0;
    if (hs && !val_to_i64_floor(sv, &si)) return false;
    if (he && !val_to_i64_ceil(ev, &ei)) return false;
    *has_s = hs;
    *s_out = si;
    *has_e = he;
    *e_out = ei;
    return true;
}

static bool getpath_impl(eval_state_t *st, cjq_val_t val, cjq_val_t path_arr, cjq_val_t *out) {
    if (path_arr.kind != CJQ_ARR) {
        return raise_err(st, "path must be specified as an array");
    }
    if (CJQ_UNLIKELY(path_arr.u.arr->len > CJQ_DATA_MAX_DEPTH)) {
        return raise_err(st, "Path too deep");
    }
    cjq_val_t cur = val;
    for (uint32_t i = 0; i < path_arr.u.arr->len; ++i) {
        cjq_val_t seg = path_arr.u.arr->items[i];
        if (cur.kind == CJQ_NULL) {
            cur = cjq_null();
            continue;
        }
        if (seg.kind == CJQ_STR) {
            if (cur.kind != CJQ_OBJ) {
                char ts[64];
                fmt_type_val(seg, ts, sizeof(ts));
                return raise_err(st, "Cannot index %s with %s", cjq_val_type_name(cur), ts);
            }
            cjq_val_t found = cjq_null();
            if (cjq_obj_get(cur, seg.u.str->ptr, seg.u.str->len, &found)) {
                cur = found;
            } else {
                cur = cjq_null();
            }
        } else if (cjq_val_is_num(seg)) {
            if (cur.kind != CJQ_ARR) {
                char ts[64];
                fmt_type_val(seg, ts, sizeof(ts));
                return raise_err(st, "Cannot index %s with %s", cjq_val_type_name(cur), ts);
            }
            int64_t idx = 0;
            if (!val_to_i64_floor(seg, &idx)) {
                cur = cjq_null();
                continue;
            }
            int64_t len = (int64_t)cur.u.arr->len;
            if (idx < 0) idx += len;
            if (idx >= 0 && idx < len) {
                cur = cur.u.arr->items[idx];
            } else {
                cur = cjq_null();
            }
        } else {
            bool hs = false;
            bool he = false;
            int64_t si = 0;
            int64_t ei = 0;
            if (is_slice_seg(seg, &hs, &si, &he, &ei)) {
                if (cur.kind == CJQ_ARR) {
                    int64_t s = 0;
                    int64_t e = 0;
                    resolve_slice_bounds((int64_t)cur.u.arr->len, hs, si, he, ei, &s, &e);
                    cjq_val_t sub = cjq_arr_new(st->ctx->arena, (uint32_t)(e - s));
                    for (int64_t k = s; k < e; ++k) {
                        cjq_arr_push(st->ctx->arena, sub, cur.u.arr->items[k]);
                    }
                    cur = sub;
                } else if (cur.kind == CJQ_STR) {
                    size_t cp_len = utf8_cp_count(cur.u.str->ptr, cur.u.str->len);
                    int64_t s = 0;
                    int64_t e = 0;
                    resolve_slice_bounds((int64_t)cp_len, hs, si, he, ei, &s, &e);
                    size_t bs = utf8_byte_offset(cur.u.str->ptr, cur.u.str->len, (size_t)s);
                    size_t be = utf8_byte_offset(cur.u.str->ptr, cur.u.str->len, (size_t)e);
                    cur = cjq_str_copy(st->ctx->arena, cur.u.str->ptr + bs, be - bs);
                } else {
                    return raise_err(st, "Cannot slice %s", cjq_val_type_name(cur));
                }
            } else {
                return raise_err(st, "invalid path segment of type %s", cjq_val_type_name(seg));
            }
        }
    }
    *out = cur;
    return true;
}

static bool setpath_rec(eval_state_t *st, cjq_val_t val, const cjq_arr_t *path, uint32_t seg_idx,
                        cjq_val_t new_val, cjq_val_t *out) {
    if (CJQ_UNLIKELY(seg_idx == 0 && path->len > CJQ_DATA_MAX_DEPTH)) {
        return raise_err(st, "Path too deep");
    }
    cjq_arena_t *a = st->ctx->arena;
    if (seg_idx >= path->len) {
        *out = new_val;
        return true;
    }

    cjq_val_t seg = path->items[seg_idx];
    if (seg.kind == CJQ_STR) {
        cjq_val_t obj;
        if (val.kind == CJQ_NULL) {
            obj = cjq_obj_new(a, 4);
        } else if (val.kind == CJQ_OBJ) {
            obj = obj_shallow_clone(a, val);
        } else {
            char ts[64];
            fmt_type_val(seg, ts, sizeof(ts));
            return raise_err(st, "Cannot index %s with %s", cjq_val_type_name(val), ts);
        }
        cjq_val_t cur = cjq_null();
        (void)cjq_obj_get(obj, seg.u.str->ptr, seg.u.str->len, &cur);
        cjq_val_t updated = cjq_null();
        if (!setpath_rec(st, cur, path, seg_idx + 1, new_val, &updated)) {
            return false;
        }
        cjq_obj_set(a, obj, seg.u.str->ptr, seg.u.str->len, updated);
        *out = obj;
        return true;
    }

    if (cjq_val_is_num(seg)) {
        int64_t idx = 0;
        if (!val_to_i64_floor(seg, &idx)) {
            return raise_err(st, "Cannot set array element at NaN index");
        }
        cjq_val_t arr;
        if (val.kind == CJQ_NULL) {
            arr = cjq_arr_new(a, 4);
        } else if (val.kind == CJQ_ARR) {
            arr = arr_shallow_clone(a, val);
        } else {
            char ts[64];
            fmt_type_val(seg, ts, sizeof(ts));
            return raise_err(st, "Cannot index %s with %s", cjq_val_type_name(val), ts);
        }
        int64_t len = (int64_t)arr.u.arr->len;
        if (idx < 0) {
            idx += len;
        }
        if (idx < 0) {
            return raise_err(st, "Out of bounds negative array index");
        }
        if (idx > CJQ_MAX_ARRAY_EXPAND) {
            return raise_err(st, "Array index too large");
        }
        while ((int64_t)arr.u.arr->len <= idx) {
            cjq_arr_push(a, arr, cjq_null());
        }
        cjq_val_t updated = cjq_null();
        if (!setpath_rec(st, arr.u.arr->items[idx], path, seg_idx + 1, new_val, &updated)) {
            return false;
        }
        arr.u.arr->items[idx] = updated;
        *out = arr;
        return true;
    }

    bool hs = false;
    bool he = false;
    int64_t si = 0;
    int64_t ei = 0;
    if (is_slice_seg(seg, &hs, &si, &he, &ei) && seg_idx + 1 == path->len) {
        if (val.kind == CJQ_NULL) {
            *out = new_val;
            return true;
        }
        if (val.kind == CJQ_STR) {
            return raise_err(st, "Cannot update string slices");
        }
        if (val.kind != CJQ_ARR) {
            return raise_err(st, "Cannot slice-assign %s", cjq_val_type_name(val));
        }
        if (new_val.kind != CJQ_ARR) {
            return raise_err(st, "A slice of an array can only be assigned another array");
        }
        int64_t s = 0;
        int64_t e = 0;
        resolve_slice_bounds((int64_t)val.u.arr->len, hs, si, he, ei, &s, &e);
        uint32_t new_len =
            (uint32_t)s + new_val.u.arr->len + (val.u.arr->len - (uint32_t)e);
        cjq_val_t res = cjq_arr_new(a, new_len > 4 ? new_len : 4);
        for (int64_t i = 0; i < s; ++i) {
            cjq_arr_push(a, res, val.u.arr->items[i]);
        }
        for (uint32_t i = 0; i < new_val.u.arr->len; ++i) {
            cjq_arr_push(a, res, new_val.u.arr->items[i]);
        }
        for (uint32_t i = (uint32_t)e; i < val.u.arr->len; ++i) {
            cjq_arr_push(a, res, val.u.arr->items[i]);
        }
        *out = res;
        return true;
    }

    return raise_err(st, "Cannot update field at %s index of %s", cjq_val_type_name(seg),
                     cjq_val_type_name(val));
}

static bool delpath_rec(eval_state_t *st, cjq_val_t val, const cjq_arr_t *path, uint32_t seg_idx,
                        cjq_val_t *out) {
    cjq_arena_t *a = st->ctx->arena;
    if (seg_idx >= path->len) {
        *out = cjq_null();
        return true;
    }
    if (val.kind == CJQ_NULL) {
        *out = cjq_null();
        return true;
    }
    cjq_val_t seg = path->items[seg_idx];
    bool is_last = (seg_idx + 1 == path->len);

    if (seg.kind == CJQ_STR) {
        if (val.kind != CJQ_OBJ) {
            return raise_err(st, "Cannot delete string key from %s", cjq_val_type_name(val));
        }
        if (!cjq_obj_has(val, seg.u.str->ptr, seg.u.str->len)) {
            *out = val;
            return true;
        }
        if (is_last) {
            *out = cjq_obj_del(a, val, seg.u.str->ptr, seg.u.str->len);
            return true;
        }
        cjq_val_t obj = obj_shallow_clone(a, val);
        cjq_val_t cur = cjq_null();
        (void)cjq_obj_get(obj, seg.u.str->ptr, seg.u.str->len, &cur);
        cjq_val_t updated = cjq_null();
        if (!delpath_rec(st, cur, path, seg_idx + 1, &updated)) {
            return false;
        }
        cjq_obj_set(a, obj, seg.u.str->ptr, seg.u.str->len, updated);
        *out = obj;
        return true;
    }

    if (cjq_val_is_num(seg)) {
        if (val.kind != CJQ_ARR) {
            return raise_err(st, "Cannot delete array index from %s", cjq_val_type_name(val));
        }
        int64_t idx = 0;
        if (!val_to_i64_floor(seg, &idx)) {
            *out = val;
            return true;
        }
        int64_t len = (int64_t)val.u.arr->len;
        if (idx < 0) idx += len;
        if (idx < 0 || idx >= len) {
            *out = val;
            return true;
        }
        if (is_last) {
            cjq_val_t res = cjq_arr_new(a, (uint32_t)(len > 1 ? len - 1 : 1));
            for (int64_t i = 0; i < len; ++i) {
                if (i != idx) {
                    cjq_arr_push(a, res, val.u.arr->items[i]);
                }
            }
            *out = res;
            return true;
        }
        cjq_val_t arr = arr_shallow_clone(a, val);
        cjq_val_t updated = cjq_null();
        if (!delpath_rec(st, arr.u.arr->items[idx], path, seg_idx + 1, &updated)) {
            return false;
        }
        arr.u.arr->items[idx] = updated;
        *out = arr;
        return true;
    }

    bool hs = false;
    bool he = false;
    int64_t si = 0;
    int64_t ei = 0;
    if (is_slice_seg(seg, &hs, &si, &he, &ei) && is_last) {
        if (val.kind != CJQ_ARR) {
            return raise_err(st, "Cannot delete slice from %s", cjq_val_type_name(val));
        }
        int64_t s = 0;
        int64_t e = 0;
        resolve_slice_bounds((int64_t)val.u.arr->len, hs, si, he, ei, &s, &e);
        cjq_val_t res = cjq_arr_new(a, val.u.arr->len);
        for (int64_t i = 0; i < s; ++i) {
            cjq_arr_push(a, res, val.u.arr->items[i]);
        }
        for (uint32_t i = (uint32_t)e; i < val.u.arr->len; ++i) {
            cjq_arr_push(a, res, val.u.arr->items[i]);
        }
        *out = res;
        return true;
    }

    return raise_err(st, "invalid path segment in delpaths");
}

static int cmp_val_desc(const void *pa, const void *pb) {
    const cjq_val_t *a = (const cjq_val_t *)pa;
    const cjq_val_t *b = (const cjq_val_t *)pb;
    bool td = false;
    int r = cjq_val_cmp_checked(*b, *a, &td);
    if (td) g_cjq_cmp_too_deep = true;
    return r;
}

// Normalize & expand slice/negative array segments in a path against `val` for delpaths
static bool delpaths_expand_one(eval_state_t *st, cjq_val_t val, const cjq_arr_t *path,
                                uint32_t seg_idx, cjq_val_t acc_path, cjq_val_t out_list) {
    cjq_arena_t *a = st->ctx->arena;
    if (seg_idx >= path->len) {
        return cjq_arr_push(a, out_list, acc_path);
    }
    if (val.kind == CJQ_NULL) {
        return true; // deleting inside null is a no-op
    }
    cjq_val_t seg = path->items[seg_idx];
    if (seg.kind == CJQ_STR) {
        if (val.kind != CJQ_OBJ) {
            return raise_err(st, "Cannot delete string key from %s", cjq_val_type_name(val));
        }
        cjq_val_t next_v = cjq_null();
        if (!cjq_obj_get(val, seg.u.str->ptr, seg.u.str->len, &next_v)) {
            return true;
        }
        cjq_val_t np = cjq_arr_new(a, acc_path.u.arr->len + 1);
        for (uint32_t i = 0; i < acc_path.u.arr->len; ++i)
            cjq_arr_push(a, np, acc_path.u.arr->items[i]);
        cjq_arr_push(a, np, seg);
        return delpaths_expand_one(st, next_v, path, seg_idx + 1, np, out_list);
    }
    if (cjq_val_is_num(seg)) {
        if (val.kind != CJQ_ARR) {
            return raise_err(st, "Cannot delete array index from %s", cjq_val_type_name(val));
        }
        int64_t idx = 0;
        if (!val_to_i64_floor(seg, &idx)) {
            return true; // NaN index -> no-op
        }
        int64_t len = (int64_t)val.u.arr->len;
        if (idx < 0) idx += len;
        if (idx < 0 || idx >= len) {
            return true;
        }
        cjq_val_t np = cjq_arr_new(a, acc_path.u.arr->len + 1);
        for (uint32_t i = 0; i < acc_path.u.arr->len; ++i)
            cjq_arr_push(a, np, acc_path.u.arr->items[i]);
        cjq_arr_push(a, np, cjq_int(idx));
        return delpaths_expand_one(st, val.u.arr->items[idx], path, seg_idx + 1, np, out_list);
    }
    bool hs = false, he = false;
    int64_t si = 0, ei = 0;
    if (is_slice_seg(seg, &hs, &si, &he, &ei)) {
        if (val.kind != CJQ_ARR) {
            return raise_err(st, "Cannot delete slice from %s", cjq_val_type_name(val));
        }
        int64_t s = 0, e = 0;
        resolve_slice_bounds((int64_t)val.u.arr->len, hs, si, he, ei, &s, &e);
        if (seg_idx + 1 == path->len) {
            // Terminal slice: expand to individual indices [s..e) so overlapping slices deduplicate!
            for (int64_t k = s; k < e; ++k) {
                cjq_val_t np = cjq_arr_new(a, acc_path.u.arr->len + 1);
                for (uint32_t i = 0; i < acc_path.u.arr->len; ++i)
                    cjq_arr_push(a, np, acc_path.u.arr->items[i]);
                cjq_arr_push(a, np, cjq_int(k));
                if (!cjq_arr_push(a, out_list, np)) return false;
            }
            return true;
        }
        // Non-terminal slice followed by integer index (e.g. .[0:1][0][1])
        cjq_val_t nxt = path->items[seg_idx + 1];
        if (cjq_val_is_num(nxt)) {
            int64_t sub_idx = 0;
            if (!val_to_i64_floor(nxt, &sub_idx)) return true;
            int64_t slen = e - s;
            if (sub_idx < 0) sub_idx += slen;
            if (sub_idx < 0 || sub_idx >= slen) return true;
            int64_t real_idx = s + sub_idx;
            cjq_val_t np = cjq_arr_new(a, acc_path.u.arr->len + 1);
            for (uint32_t i = 0; i < acc_path.u.arr->len; ++i)
                cjq_arr_push(a, np, acc_path.u.arr->items[i]);
            cjq_arr_push(a, np, cjq_int(real_idx));
            return delpaths_expand_one(st, val.u.arr->items[real_idx], path, seg_idx + 2, np,
                                       out_list);
        }
        return raise_err(st, "invalid path segment in delpaths");
    }
    return raise_err(st, "invalid path segment in delpaths");
}

static bool delpaths_impl(eval_state_t *st, cjq_val_t val, cjq_val_t paths_arr, cjq_val_t *out) {
    if (paths_arr.kind != CJQ_ARR) {
        return raise_err(st, "Paths must be specified as an array");
    }
    uint32_t n = paths_arr.u.arr->len;
    if (n == 0) {
        *out = val;
        return true;
    }
    for (uint32_t i = 0; i < n; ++i) {
        if (paths_arr.u.arr->items[i].kind != CJQ_ARR) {
            return raise_err(st, "Path must be specified as an array");
        }
        if (CJQ_UNLIKELY(paths_arr.u.arr->items[i].u.arr->len > CJQ_DATA_MAX_DEPTH)) {
            return raise_err(st, "Path too deep");
        }
    }

    // Validate comparator depth on original paths (catches delpaths([[$deep], [$deep]]))
    if (n > 1) {
        bool td = false;
        for (uint32_t i = 1; i < n; ++i) {
            (void)cjq_val_cmp_checked(paths_arr.u.arr->items[i - 1], paths_arr.u.arr->items[i],
                                      &td);
            if (CJQ_UNLIKELY(td)) {
                return raise_err(st, "Comparison too deep");
            }
        }
    }

    cjq_arena_t *a = st->ctx->arena;
    cjq_val_t expanded = cjq_arr_new(a, n > 4 ? n : 4);
    cjq_val_t empty_p = cjq_arr_new(a, 0);
    for (uint32_t i = 0; i < n; ++i) {
        const cjq_arr_t *pi = paths_arr.u.arr->items[i].u.arr;
        bool covered = false;
        for (uint32_t j = 0; j < n; ++j) {
            if (j == i) continue;
            const cjq_arr_t *pj = paths_arr.u.arr->items[j].u.arr;
            if (pj->len < pi->len) {
                bool is_pref = true;
                for (uint32_t k = 0; k < pj->len; ++k) {
                    if (!cjq_val_eq(pj->items[k], pi->items[k])) {
                        is_pref = false;
                        break;
                    }
                }
                if (is_pref) {
                    covered = true;
                    break;
                }
            }
        }
        if (covered) continue;
        if (!delpaths_expand_one(st, val, pi, 0, empty_p, expanded)) {
            return false;
        }
    }

    uint32_t en = expanded.u.arr->len;
    if (en == 0) {
        *out = val;
        return true;
    }

    // Sort paths descending so higher array indices are deleted before lower indices
    cjq_val_t *sorted = (cjq_val_t *)malloc((size_t)en * sizeof(cjq_val_t));
    if (sorted == nullptr) {
        return raise_err(st, "out of memory");
    }
    memcpy(sorted, expanded.u.arr->items, (size_t)en * sizeof(cjq_val_t));
    g_cjq_cmp_too_deep = false;
    qsort(sorted, en, sizeof(cjq_val_t), cmp_val_desc);
    if (CJQ_UNLIKELY(g_cjq_cmp_too_deep)) {
        free(sorted);
        return raise_err(st, "Comparison too deep");
    }

    cjq_val_t cur = val;
    for (uint32_t i = 0; i < en; ++i) {
        if (i > 0 && cjq_val_eq(sorted[i], sorted[i - 1])) {
            continue;
        }
        cjq_val_t next_v = cjq_null();
        if (!delpath_rec(st, cur, sorted[i].u.arr, 0, &next_v)) {
            free(sorted);
            return false;
        }
        cur = next_v;
    }
    free(sorted);
    *out = cur;
    return true;
}

typedef bool (*path_emit_fn)(cjq_val_t path_arr, cjq_val_t cur_val, void *udata);

static cjq_val_t path_append_seg(cjq_arena_t *a, cjq_val_t prefix, cjq_val_t seg) {
    uint32_t n = prefix.u.arr->len;
    cjq_val_t next = cjq_arr_new(a, n + 1);
    for (uint32_t i = 0; i < n; ++i) {
        cjq_arr_push(a, next, prefix.u.arr->items[i]);
    }
    cjq_arr_push(a, next, seg);
    return next;
}

typedef bool (*pat_action_fn)(eval_env_t bound_env, void *udata);
static bool bind_pattern_cb(eval_state_t *st, eval_env_t env, const cjq_pat_t *pat,
                            cjq_val_t bound_val, cjq_val_t orig_input, pat_action_fn action,
                            void *udata);

CJQ_INLINE path_emit_fn cjq_opaque_path_emit(path_emit_fn fn) {
    __asm__("" : "+r"(fn));
    return fn;
}

CJQ_NOINLINE static bool eval_path_expr_impl(eval_state_t *st, eval_env_t env, const cjq_ast_t *ast,
                                             cjq_val_t val, cjq_val_t prefix,
                                             path_emit_fn emit_path, void *udata);

CJQ_INLINE bool eval_path_expr(eval_state_t *st, eval_env_t env, const cjq_ast_t *ast,
                               cjq_val_t val, cjq_val_t prefix, path_emit_fn emit_path,
                               void *udata) {
    return eval_path_expr_impl(st, env, ast, val, prefix, cjq_opaque_path_emit(emit_path), udata);
}

typedef struct {
    eval_state_t *st;
    eval_env_t env;
    const cjq_ast_t *rhs;
    path_emit_fn emit_path;
    void *udata;
} path_pipe_ctx_t;

static bool path_pipe_cb(cjq_val_t path_arr, cjq_val_t subval, void *udata) {
    path_pipe_ctx_t *pc = (path_pipe_ctx_t *)udata;
    return eval_path_expr(pc->st, pc->env, pc->rhs, subval, path_arr, pc->emit_path, pc->udata);
}

typedef struct {
    eval_state_t *st;
    const char *name;
    uint32_t len;
    bool optional;
    path_emit_fn emit_path;
    void *udata;
} path_field_ctx_t;

static bool path_field_cb(cjq_val_t path_arr, cjq_val_t subval, void *udata) {
    path_field_ctx_t *fc = (path_field_ctx_t *)udata;
    cjq_arena_t *a = fc->st->ctx->arena;
    if (path_arr.kind == CJQ_NULL) {
        char tv[32];
        fmt_val_trunc(subval, tv, sizeof(tv));
        return raise_err(fc->st,
                         "Invalid path expression near attempt to access element \"%.*s\" of %s",
                         (int)fc->len, fc->name, tv);
    }
    if (subval.kind == CJQ_OBJ || subval.kind == CJQ_NULL) {
        cjq_val_t next_v = cjq_null();
        if (subval.kind == CJQ_OBJ) {
            (void)cjq_obj_get(subval, fc->name, fc->len, &next_v);
        }
        cjq_val_t next_p = path_append_seg(a, path_arr, cjq_str_copy(a, fc->name, fc->len));
        return fc->emit_path(next_p, next_v, fc->udata);
    }
    if (fc->optional) {
        return true;
    }
    return raise_err(fc->st, "Cannot index %s with string (\"%.*s\")", cjq_val_type_name(subval),
                     (int)fc->len, fc->name);
}

typedef struct {
    eval_state_t *st;
    eval_env_t env;
    const cjq_ast_t *idx_ast;
    cjq_val_t orig_val;
    bool optional;
    path_emit_fn emit_path;
    void *udata;
} path_index_ctx_t;

typedef struct {
    path_index_ctx_t *ic;
    cjq_val_t path_arr;
    cjq_val_t subval;
} path_index_inner_t;

static bool path_index_val_cb(cjq_val_t iv, void *udata) {
    path_index_inner_t *in = (path_index_inner_t *)udata;
    path_index_ctx_t *ic = in->ic;
    cjq_arena_t *a = ic->st->ctx->arena;
    cjq_val_t subval = in->subval;

    if (in->path_arr.kind == CJQ_NULL) {
        char ik[32], sv[32];
        fmt_val_trunc(iv, ik, sizeof(ik));
        fmt_val_trunc(subval, sv, sizeof(sv));
        return raise_err(ic->st, "Invalid path expression near attempt to access element %s of %s",
                         ik, sv);
    }

    if (iv.kind == CJQ_STR) {
        if (subval.kind == CJQ_OBJ || subval.kind == CJQ_NULL) {
            cjq_val_t nv = cjq_null();
            if (subval.kind == CJQ_OBJ) {
                (void)cjq_obj_get(subval, iv.u.str->ptr, iv.u.str->len, &nv);
            }
            cjq_val_t np = path_append_seg(a, in->path_arr, iv);
            return ic->emit_path(np, nv, ic->udata);
        }
        if (ic->optional) return true;
        char ts[64];
        fmt_type_val(iv, ts, sizeof(ts));
        return raise_err(ic->st, "Cannot index %s with %s", cjq_val_type_name(subval), ts);
    }
    if (cjq_val_is_num(iv)) {
        if (subval.kind == CJQ_ARR || subval.kind == CJQ_NULL) {
            int64_t idx = 0;
            if (!val_to_i64_floor(iv, &idx)) {
                // NaN index in path: emit [..., nan] so del(.[nan]) is no-op and .[nan]=x errors cleanly
                cjq_val_t np = path_append_seg(a, in->path_arr, iv);
                return ic->emit_path(np, cjq_null(), ic->udata);
            }
            int64_t orig_idx = idx;
            cjq_val_t nv = cjq_null();
            if (subval.kind == CJQ_ARR) {
                int64_t len = (int64_t)subval.u.arr->len;
                int64_t ridx = idx < 0 ? idx + len : idx;
                if (ridx >= 0 && ridx < len) {
                    nv = subval.u.arr->items[ridx];
                }
            }
            cjq_val_t np = path_append_seg(a, in->path_arr, cjq_int(orig_idx));
            return ic->emit_path(np, nv, ic->udata);
        }
        if (ic->optional) return true;
        char ts[64];
        fmt_type_val(iv, ts, sizeof(ts));
        return raise_err(ic->st, "Cannot index %s with %s", cjq_val_type_name(subval), ts);
    }
    if (ic->optional) return true;
    char ts[64];
    fmt_type_val(iv, ts, sizeof(ts));
    return raise_err(ic->st, "Cannot index %s with %s", cjq_val_type_name(subval), ts);
}

static bool path_index_base_cb(cjq_val_t path_arr, cjq_val_t subval, void *udata) {
    path_index_ctx_t *ic = (path_index_ctx_t *)udata;
    path_index_inner_t inner = {.ic = ic, .path_arr = path_arr, .subval = subval};
    return eval_node(ic->st, ic->env, ic->idx_ast, ic->orig_val, path_index_val_cb, &inner);
}

typedef struct {
    eval_state_t *st;
    bool optional;
    path_emit_fn emit_path;
    void *udata;
} path_iter_ctx_t;

static bool path_iter_cb(cjq_val_t path_arr, cjq_val_t subval, void *udata) {
    path_iter_ctx_t *ic = (path_iter_ctx_t *)udata;
    cjq_arena_t *a = ic->st->ctx->arena;
    if (path_arr.kind == CJQ_NULL) {
        char sv[32];
        fmt_val_trunc(subval, sv, sizeof(sv));
        return raise_err(ic->st, "Invalid path expression near attempt to iterate through %s", sv);
    }
    if (subval.kind == CJQ_ARR) {
        for (uint32_t i = 0; i < subval.u.arr->len; ++i) {
            cjq_val_t np = path_append_seg(a, path_arr, cjq_int((int64_t)i));
            if (!ic->emit_path(np, subval.u.arr->items[i], ic->udata)) {
                return false;
            }
        }
        return true;
    }
    if (subval.kind == CJQ_OBJ) {
        for (uint32_t i = 0; i < subval.u.obj->len; ++i) {
            const cjq_kv_t *kv = &subval.u.obj->pairs[i];
            cjq_val_t np = path_append_seg(a, path_arr, cjq_str_copy(a, kv->key, kv->key_len));
            if (!ic->emit_path(np, kv->val, ic->udata)) {
                return false;
            }
        }
        return true;
    }
    if (ic->optional) {
        return true;
    }
    return raise_err(ic->st, "Cannot iterate over %s", cjq_val_type_name(subval));
}

typedef struct {
    eval_state_t *st;
    eval_env_t env;
    const cjq_ast_t *start_ast;
    const cjq_ast_t *end_ast;
    cjq_val_t orig_val;
    bool optional;
    path_emit_fn emit_path;
    void *udata;
} path_slice_ctx_t;

static bool path_slice_base_cb(cjq_val_t path_arr, cjq_val_t subval, void *udata) {
    path_slice_ctx_t *sc = (path_slice_ctx_t *)udata;
    cjq_arena_t *a = sc->st->ctx->arena;
    cjq_val_t starts = cjq_arr_new(a, 1);
    cjq_val_t ends = cjq_arr_new(a, 1);
    if (sc->start_ast != nullptr) {
        if (!eval_collect(sc->st, sc->env, sc->start_ast, sc->orig_val, &starts)) return false;
    } else {
        cjq_arr_push(a, starts, cjq_null());
    }
    if (sc->end_ast != nullptr) {
        if (!eval_collect(sc->st, sc->env, sc->end_ast, sc->orig_val, &ends)) return false;
    } else {
        cjq_arr_push(a, ends, cjq_null());
    }

    for (uint32_t j = 0; j < ends.u.arr->len; ++j) {
        for (uint32_t i = 0; i < starts.u.arr->len; ++i) {
            cjq_val_t sv = starts.u.arr->items[i];
            cjq_val_t ev = ends.u.arr->items[j];
            bool hs = (sv.kind != CJQ_NULL);
            bool he = (ev.kind != CJQ_NULL);
            int64_t si = 0;
            int64_t ei = 0;
            if (hs && sv.kind == CJQ_NUM && isnan(sv.u.num->d)) {
                hs = false;
            }
            if (he && ev.kind == CJQ_NUM && isnan(ev.u.num->d)) {
                he = false;
            }
            if ((hs && !val_to_i64_floor(sv, &si)) || (he && !val_to_i64_ceil(ev, &ei))) {
                if (sc->optional) continue;
                return raise_err(sc->st, "Start and end indices of an array slice must be numbers");
            }
            int64_t len = 0;
            if (subval.kind == CJQ_ARR) len = (int64_t)subval.u.arr->len;
            else if (subval.kind == CJQ_STR) len = (int64_t)utf8_cp_count(subval.u.str->ptr, subval.u.str->len);
            else if (subval.kind == CJQ_NULL) len = 0;
            else {
                if (sc->optional) continue;
                return raise_err(sc->st, "Cannot slice %s", cjq_val_type_name(subval));
            }
            int64_t s = 0;
            int64_t e = 0;
            resolve_slice_bounds(len, hs, si, he, ei, &s, &e);
            cjq_val_t seg = cjq_obj_new(a, 2);
            cjq_obj_set(a, seg, "start", 5, cjq_int(s));
            cjq_obj_set(a, seg, "end", 3, cjq_int(e));
            cjq_val_t np = path_append_seg(a, path_arr, seg);
            cjq_val_t sliced = cjq_null();
            if (subval.kind == CJQ_ARR) {
                sliced = cjq_arr_new(a, (uint32_t)(e - s));
                for (int64_t k = s; k < e; ++k) {
                    cjq_arr_push(a, sliced, subval.u.arr->items[k]);
                }
            } else if (subval.kind == CJQ_STR) {
                size_t bs = utf8_byte_offset(subval.u.str->ptr, subval.u.str->len, (size_t)s);
                size_t be = utf8_byte_offset(subval.u.str->ptr, subval.u.str->len, (size_t)e);
                sliced = cjq_str_copy(a, subval.u.str->ptr + bs, be - bs);
            }
            if (!sc->emit_path(np, sliced, sc->udata)) return false;
        }
    }
    return true;
}

static bool path_recurse_walk(eval_state_t *st, cjq_val_t val, cjq_val_t prefix,
                              path_emit_fn emit_path, void *udata) {
    if (!emit_path(prefix, val, udata)) {
        return false;
    }
    cjq_arena_t *a = st->ctx->arena;
    if (val.kind == CJQ_ARR) {
        for (uint32_t i = 0; i < val.u.arr->len; ++i) {
            cjq_val_t np = path_append_seg(a, prefix, cjq_int((int64_t)i));
            if (!path_recurse_walk(st, val.u.arr->items[i], np, emit_path, udata)) return false;
        }
    } else if (val.kind == CJQ_OBJ) {
        for (uint32_t i = 0; i < val.u.obj->len; ++i) {
            const cjq_kv_t *kv = &val.u.obj->pairs[i];
            cjq_val_t np = path_append_seg(a, prefix, cjq_str_copy(a, kv->key, kv->key_len));
            if (!path_recurse_walk(st, kv->val, np, emit_path, udata)) return false;
        }
    }
    return true;
}

typedef struct {
    eval_state_t *st;
    cjq_val_t prefix;
    cjq_val_t val;
    path_emit_fn emit_path;
    void *udata;
} path_select_ctx_t;

static bool path_select_cb(cjq_val_t cond_v, void *udata) {
    path_select_ctx_t *sc = (path_select_ctx_t *)udata;
    if (cjq_val_truthy(cond_v)) {
        return sc->emit_path(sc->prefix, sc->val, sc->udata);
    }
    return true;
}

typedef struct {
    eval_state_t *st;
    eval_env_t env;
    const cjq_ast_t *then_br;
    const cjq_ast_t *else_br;
    cjq_val_t val;
    cjq_val_t prefix;
    path_emit_fn emit_path;
    void *udata;
} path_if_ctx_t;

static bool path_if_cb(cjq_val_t cond_v, void *udata) {
    path_if_ctx_t *ic = (path_if_ctx_t *)udata;
    const cjq_ast_t *br = cjq_val_truthy(cond_v) ? ic->then_br : ic->else_br;
    return eval_path_expr(ic->st, ic->env, br, ic->val, ic->prefix, ic->emit_path, ic->udata);
}

typedef struct {
    int64_t remaining;
    path_emit_fn emit_path;
    void *udata;
} path_limit_ctx_t;

static bool path_limit_cb(cjq_val_t p, cjq_val_t v, void *udata) {
    path_limit_ctx_t *lc = (path_limit_ctx_t *)udata;
    if (lc->remaining <= 0) return false;
    lc->remaining--;
    if (!lc->emit_path(p, v, lc->udata)) return false;
    return lc->remaining > 0;
}

typedef struct {
    eval_state_t *st;
    eval_env_t env;
    const cjq_pat_t *pat;
    cjq_val_t val;
    cjq_val_t prefix;
    const cjq_ast_t *body;
    path_emit_fn emit_path;
    void *udata;
} path_as_ctx_t;

static bool path_as_action_cb(eval_env_t bound_env, void *udata) {
    path_as_ctx_t *ac = (path_as_ctx_t *)udata;
    return eval_path_expr(ac->st, bound_env, ac->body, ac->val, ac->prefix, ac->emit_path,
                          ac->udata);
}

static bool path_as_val_cb(cjq_val_t bound_val, void *udata) {
    path_as_ctx_t *ac = (path_as_ctx_t *)udata;
    return bind_pattern_cb(ac->st, ac->env, ac->pat, bound_val, ac->val, path_as_action_cb, ac);
}

typedef struct {
    path_emit_fn emit_path;
    void *udata;
} path_invalid_emit_ctx_t;

static bool path_invalid_emit_cb(cjq_val_t v, void *udata) {
    path_invalid_emit_ctx_t *ic = (path_invalid_emit_ctx_t *)udata;
    return ic->emit_path(cjq_null(), v, ic->udata);
}

static bool eval_collect_paths(eval_state_t *st, eval_env_t env, const cjq_ast_t *path_ast,
                               cjq_val_t val, cjq_val_t *out_paths);

CJQ_NOINLINE static bool eval_path_expr_impl(eval_state_t *st, eval_env_t env, const cjq_ast_t *ast,
                                             cjq_val_t val, cjq_val_t prefix,
                                             path_emit_fn emit_path, void *udata) {
    if (ast == nullptr || st_aborted(st)) {
        return false;
    }
    if (++st->depth > CJQ_EVAL_MAX_DEPTH) {
        st->depth--;
        return raise_err(st, "maximum recursion depth exceeded");
    }

    bool ok = true;
    switch (ast->kind) {
    case CJQ_AST_IDENTITY:
        ok = emit_path(prefix, val, udata);
        break;
    case CJQ_AST_RECURSE:
        ok = path_recurse_walk(st, val, prefix, emit_path, udata);
        break;
    case CJQ_AST_COMMA:
        ok = eval_path_expr(st, env, ast->u.pair.lhs, val, prefix, emit_path, udata);
        if (ok && !st_aborted(st)) {
            ok = eval_path_expr(st, env, ast->u.pair.rhs, val, prefix, emit_path, udata);
        }
        break;
    case CJQ_AST_PIPE: {
        path_pipe_ctx_t pc = {
            .st = st, .env = env, .rhs = ast->u.pair.rhs, .emit_path = emit_path, .udata = udata};
        ok = eval_path_expr(st, env, ast->u.pair.lhs, val, prefix, path_pipe_cb, &pc);
        break;
    }
    case CJQ_AST_FIELD: {
        path_field_ctx_t fc = {.st = st,
                               .name = ast->u.field.name,
                               .len = ast->u.field.len,
                               .optional = ast->optional,
                               .emit_path = emit_path,
                               .udata = udata};
        if (ast->u.field.base == nullptr || ast->u.field.base->kind == CJQ_AST_IDENTITY) {
            ok = path_field_cb(prefix, val, &fc);
        } else {
            ok = eval_path_expr(st, env, ast->u.field.base, val, prefix, path_field_cb, &fc);
        }
        break;
    }
    case CJQ_AST_INDEX: {
        path_index_ctx_t ic = {.st = st,
                               .env = env,
                               .idx_ast = ast->u.index.idx,
                               .orig_val = val,
                               .optional = ast->optional,
                               .emit_path = emit_path,
                               .udata = udata};
        if (ast->u.index.base == nullptr || ast->u.index.base->kind == CJQ_AST_IDENTITY) {
            ok = path_index_base_cb(prefix, val, &ic);
        } else {
            ok = eval_path_expr(st, env, ast->u.index.base, val, prefix, path_index_base_cb, &ic);
        }
        break;
    }
    case CJQ_AST_SLICE: {
        path_slice_ctx_t sc = {.st = st,
                               .env = env,
                               .start_ast = ast->u.slice.start,
                               .end_ast = ast->u.slice.end,
                               .orig_val = val,
                               .optional = ast->optional,
                               .emit_path = emit_path,
                               .udata = udata};
        if (ast->u.slice.base == nullptr || ast->u.slice.base->kind == CJQ_AST_IDENTITY) {
            ok = path_slice_base_cb(prefix, val, &sc);
        } else {
            ok = eval_path_expr(st, env, ast->u.slice.base, val, prefix, path_slice_base_cb, &sc);
        }
        break;
    }
    case CJQ_AST_ITER: {
        path_iter_ctx_t ic = {
            .st = st, .optional = ast->optional, .emit_path = emit_path, .udata = udata};
        if (ast->u.iter.base == nullptr || ast->u.iter.base->kind == CJQ_AST_IDENTITY) {
            ok = path_iter_cb(prefix, val, &ic);
        } else {
            ok = eval_path_expr(st, env, ast->u.iter.base, val, prefix, path_iter_cb, &ic);
        }
        break;
    }
    case CJQ_AST_IF: {
        path_if_ctx_t ic = {.st = st,
                            .env = env,
                            .then_br = ast->u.if_expr.then_br,
                            .else_br = ast->u.if_expr.else_br,
                            .val = val,
                            .prefix = prefix,
                            .emit_path = emit_path,
                            .udata = udata};
        ok = eval_node(st, env, ast->u.if_expr.cond, val, path_if_cb, &ic);
        break;
    }
    case CJQ_AST_AS: {
        path_as_ctx_t ac = {.st = st,
                            .env = env,
                            .pat = ast->u.as_expr.pat,
                            .val = val,
                            .prefix = prefix,
                            .body = ast->u.as_expr.body,
                            .emit_path = emit_path,
                            .udata = udata};
        ok = eval_node(st, env, ast->u.as_expr.expr, val, path_as_val_cb, &ac);
        break;
    }
    case CJQ_AST_TRY: {
        ok = eval_path_expr(st, env, ast->u.try_expr.body, val, prefix, emit_path, udata);
        if (!ok && st->ctx->has_error && !st->breaking && !st->ctx->is_halted) {
            cjq_val_t err_v = st->ctx->error_val;
            st->ctx->has_error = false;
            st->ctx->err_msg[0] = '\0';
            st->ctx->error_val = cjq_null();
            if (ast->u.try_expr.handler != nullptr) {
                ok = eval_path_expr(st, env, ast->u.try_expr.handler, err_v, prefix, emit_path,
                                    udata);
            } else {
                ok = true;
            }
        }
        break;
    }
    case CJQ_AST_CALL: {
        const char *name = ast->u.call.name;
        uint32_t nlen = ast->u.call.name_len;
        uint32_t argc = ast->u.call.arg_count;
        if (argc == 1 && nlen == 6 && memcmp(name, "select", 6) == 0) {
            path_select_ctx_t sc = {
                .st = st, .prefix = prefix, .val = val, .emit_path = emit_path, .udata = udata};
            ok = eval_node(st, env, ast->u.call.args[0], val, path_select_cb, &sc);
            break;
        }
        if (argc == 0 && nlen == 5 && memcmp(name, "empty", 5) == 0) {
            ok = true;
            break;
        }
        if (argc == 0 && nlen == 6 && memcmp(name, "values", 6) == 0) {
            if (val.kind != CJQ_NULL) ok = emit_path(prefix, val, udata);
            break;
        }
        if (argc == 0 && nlen == 6 && memcmp(name, "arrays", 6) == 0) {
            if (val.kind == CJQ_ARR) ok = emit_path(prefix, val, udata);
            break;
        }
        if (argc == 0 && nlen == 7 && memcmp(name, "objects", 7) == 0) {
            if (val.kind == CJQ_OBJ) ok = emit_path(prefix, val, udata);
            break;
        }
        if (argc == 0 && nlen == 7 && memcmp(name, "strings", 7) == 0) {
            if (val.kind == CJQ_STR) ok = emit_path(prefix, val, udata);
            break;
        }
        if (argc == 0 && nlen == 7 && memcmp(name, "numbers", 7) == 0) {
            if (cjq_val_is_num(val)) ok = emit_path(prefix, val, udata);
            break;
        }
        if (argc == 0 && nlen == 8 && memcmp(name, "booleans", 8) == 0) {
            if (val.kind == CJQ_TRUE || val.kind == CJQ_FALSE) ok = emit_path(prefix, val, udata);
            break;
        }
        if (argc == 0 && nlen == 5 && memcmp(name, "nulls", 5) == 0) {
            if (val.kind == CJQ_NULL) ok = emit_path(prefix, val, udata);
            break;
        }
        if (argc == 0 && nlen == 9 && memcmp(name, "iterables", 9) == 0) {
            if (val.kind == CJQ_ARR || val.kind == CJQ_OBJ) ok = emit_path(prefix, val, udata);
            break;
        }
        if (argc == 0 && nlen == 7 && memcmp(name, "scalars", 7) == 0) {
            if (val.kind != CJQ_ARR && val.kind != CJQ_OBJ) ok = emit_path(prefix, val, udata);
            break;
        }
        if (argc == 0 && nlen == 6 && memcmp(name, "stderr", 6) == 0) {
            cjq_buf_t sb;
            cjq_buf_init(&sb);
            if (val.kind == CJQ_STR) {
                cjq_buf_append(&sb, val.u.str->ptr, val.u.str->len);
            } else {
                val_to_compact_json(&sb, val);
            }
            if (sb.data != nullptr && sb.len > 0) (void)fwrite(sb.data, 1, sb.len, stderr);
            cjq_buf_destroy(&sb);
            ok = emit_path(prefix, val, udata);
            break;
        }
        if (argc == 0 && nlen == 7 && memcmp(name, "recurse", 7) == 0) {
            ok = path_recurse_walk(st, val, prefix, emit_path, udata);
            break;
        }
        if (argc == 0 && nlen == 5 && memcmp(name, "first", 5) == 0) {
            cjq_arena_t *a = st->ctx->arena;
            if (prefix.kind == CJQ_NULL) {
                char sv[32];
                fmt_val_trunc(val, sv, sizeof(sv));
                ok = raise_err(st, "Invalid path expression near attempt to access element 0 of %s",
                               sv);
                break;
            }
            if (val.kind == CJQ_ARR || val.kind == CJQ_NULL) {
                cjq_val_t nv = (val.kind == CJQ_ARR && val.u.arr->len > 0) ? val.u.arr->items[0]
                                                                           : cjq_null();
                ok = emit_path(path_append_seg(a, prefix, cjq_int(0)), nv, udata);
            } else {
                ok = raise_err(st, "Cannot index %s with number (0)", cjq_val_type_name(val));
            }
            break;
        }
        if (argc == 0 && nlen == 4 && memcmp(name, "last", 4) == 0) {
            cjq_arena_t *a = st->ctx->arena;
            if (prefix.kind == CJQ_NULL) {
                char sv[32];
                fmt_val_trunc(val, sv, sizeof(sv));
                ok = raise_err(st,
                               "Invalid path expression near attempt to access element -1 of %s",
                               sv);
                break;
            }
            if (val.kind == CJQ_ARR || val.kind == CJQ_NULL) {
                cjq_val_t nv = (val.kind == CJQ_ARR && val.u.arr->len > 0)
                                   ? val.u.arr->items[val.u.arr->len - 1]
                                   : cjq_null();
                ok = emit_path(path_append_seg(a, prefix, cjq_int(-1)), nv, udata);
            } else {
                ok = raise_err(st, "Cannot index %s with number (-1)", cjq_val_type_name(val));
            }
            break;
        }
        if (argc == 1 && nlen == 7 && memcmp(name, "getpath", 7) == 0) {
            cjq_arena_t *a = st->ctx->arena;
            cjq_val_t ps = cjq_null();
            if (!eval_collect(st, env, ast->u.call.args[0], val, &ps)) {
                ok = false;
                break;
            }
            for (uint32_t pi = 0; pi < ps.u.arr->len && ok; ++pi) {
                cjq_val_t par = ps.u.arr->items[pi];
                if (par.kind != CJQ_ARR) {
                    ok = raise_err(st, "Path must be specified as an array");
                    break;
                }
                cjq_val_t cur_v = val;
                cjq_val_t cur_p = prefix;
                for (uint32_t si = 0; si < par.u.arr->len && ok; ++si) {
                    cjq_val_t seg = par.u.arr->items[si];
                    if (cur_p.kind == CJQ_NULL) {
                        char ik[32], sv[32];
                        fmt_val_trunc(seg, ik, sizeof(ik));
                        fmt_val_trunc(cur_v, sv, sizeof(sv));
                        ok = raise_err(
                            st, "Invalid path expression near attempt to access element %s of %s",
                            ik, sv);
                        break;
                    }
                    if (seg.kind == CJQ_STR) {
                        if (cur_v.kind == CJQ_OBJ || cur_v.kind == CJQ_NULL) {
                            cjq_val_t nv = cjq_null();
                            if (cur_v.kind == CJQ_OBJ) {
                                (void)cjq_obj_get(cur_v, seg.u.str->ptr, seg.u.str->len, &nv);
                            }
                            cur_v = nv;
                            cur_p = path_append_seg(a, cur_p, seg);
                        } else {
                            char ts[64];
                            fmt_type_val(seg, ts, sizeof(ts));
                            ok = raise_err(st, "Cannot index %s with %s", cjq_val_type_name(cur_v),
                                           ts);
                        }
                    } else if (cjq_val_is_num(seg)) {
                        if (cur_v.kind == CJQ_ARR || cur_v.kind == CJQ_NULL) {
                            int64_t idx = 0;
                            cjq_val_t nv = cjq_null();
                            if (val_to_i64_floor(seg, &idx)) {
                                if (cur_v.kind == CJQ_ARR) {
                                    int64_t len = (int64_t)cur_v.u.arr->len;
                                    if (idx < 0) idx += len;
                                    if (idx >= 0 && idx < len) nv = cur_v.u.arr->items[idx];
                                }
                                cur_p = path_append_seg(a, cur_p, cjq_int(idx));
                            } else {
                                cur_p = path_append_seg(a, cur_p, seg);
                            }
                            cur_v = nv;
                        } else {
                            char ts[64];
                            fmt_type_val(seg, ts, sizeof(ts));
                            ok = raise_err(st, "Cannot index %s with %s", cjq_val_type_name(cur_v),
                                           ts);
                        }
                    } else {
                        ok = raise_err(st, "invalid path segment of type %s",
                                       cjq_val_type_name(seg));
                    }
                }
                if (ok) {
                    ok = emit_path(cur_p, cur_v, udata);
                }
            }
            break;
        }
        if (argc == 1 && nlen == 5 && memcmp(name, "first", 5) == 0) {
            path_limit_ctx_t lc = {.remaining = 1, .emit_path = emit_path, .udata = udata};
            (void)eval_path_expr(st, env, ast->u.call.args[0], val, prefix, path_limit_cb, &lc);
            ok = !st_aborted(st);
            break;
        }
        if (argc == 2 && nlen == 5 && memcmp(name, "limit", 5) == 0) {
            cjq_val_t ns = cjq_null();
            if (!eval_collect(st, env, ast->u.call.args[0], val, &ns)) {
                ok = false;
                break;
            }
            for (uint32_t i = 0; i < ns.u.arr->len && ok; ++i) {
                cjq_val_t nv = ns.u.arr->items[i];
                int64_t nlim = 0;
                if (nv.kind == CJQ_INT) {
                    nlim = nv.u.i64;
                } else if (nv.kind == CJQ_NUM) {
                    double d = nv.u.num->d;
                    if (isnan(d) || d < 0.0 || signbit(d)) {
                        ok = raise_err(st, "limit doesn't support negative count");
                        break;
                    }
                    nlim = (isinf(d) || d >= (double)INT64_MAX) ? INT64_MAX : (int64_t)ceil(d);
                } else {
                    ok = raise_err(st, "limit count must be a non-negative number");
                    break;
                }
                if (nlim < 0) {
                    ok = raise_err(st, "limit doesn't support negative count");
                    break;
                }
                if (nlim == 0) continue;
                path_limit_ctx_t lc = {.remaining = nlim, .emit_path = emit_path, .udata = udata};
                (void)eval_path_expr(st, env, ast->u.call.args[1], val, prefix, path_limit_cb,
                                     &lc);
                if (st_aborted(st)) ok = false;
            }
            break;
        }
        if (argc == 2 && (nlen == 4 && memcmp(name, "skip", 4) == 0)) {
            cjq_val_t ns = cjq_null();
            if (!eval_collect(st, env, ast->u.call.args[0], val, &ns)) {
                ok = false;
                break;
            }
            for (uint32_t i = 0; i < ns.u.arr->len && ok; ++i) {
                cjq_val_t nv = ns.u.arr->items[i];
                int64_t nskip = 0;
                if (nv.kind == CJQ_INT) {
                    nskip = nv.u.i64;
                } else if (nv.kind == CJQ_NUM) {
                    double d = nv.u.num->d;
                    if (isnan(d) || d < 0.0) {
                        ok = raise_err(st, "skip doesn't support negative count");
                        break;
                    }
                    nskip = (isinf(d) || d >= (double)INT64_MAX) ? INT64_MAX : (int64_t)trunc(d);
                } else {
                    ok = raise_err(st, "skip count must be a number");
                    break;
                }
                if (nskip < 0) {
                    ok = raise_err(st, "skip doesn't support negative count");
                    break;
                }
                // Collect paths from inner expression and skip first nskip
                if (nskip == INT64_MAX) continue;
                cjq_val_t ps = cjq_null();
                if (!eval_collect_paths(st, env, ast->u.call.args[1], val, &ps)) {
                    ok = false;
                    break;
                }
                for (uint32_t pi = (uint32_t)nskip; pi < ps.u.arr->len && ok; ++pi) {
                    cjq_val_t sub = cjq_null();
                    if (!getpath_impl(st, val, ps.u.arr->items[pi], &sub)) {
                        ok = false;
                        break;
                    }
                    cjq_val_t full = prefix;
                    const cjq_arr_t *pa = ps.u.arr->items[pi].u.arr;
                    for (uint32_t k = 0; k < pa->len; ++k) {
                        full = path_append_seg(st->ctx->arena, full, pa->items[k]);
                    }
                    ok = emit_path(full, sub, udata);
                }
            }
            break;
        }
        if (argc == 2 && (nlen == 3 && memcmp(name, "nth", 3) == 0)) {
            cjq_val_t ns = cjq_null();
            if (!eval_collect(st, env, ast->u.call.args[0], val, &ns)) {
                ok = false;
                break;
            }
            for (uint32_t i = 0; i < ns.u.arr->len && ok; ++i) {
                cjq_val_t nv = ns.u.arr->items[i];
                int64_t idx = 0;
                if (nv.kind == CJQ_INT) {
                    idx = nv.u.i64;
                } else if (nv.kind == CJQ_NUM) {
                    double d = nv.u.num->d;
                    if (isnan(d) || d < 0.0) {
                        ok = raise_err(st, "nth doesn't support negative indices");
                        break;
                    }
                    if (isinf(d) || d >= (double)INT64_MAX) continue;
                    idx = (int64_t)trunc(d);
                } else {
                    ok = raise_err(st, "nth index must be a number");
                    break;
                }
                if (idx < 0) {
                    ok = raise_err(st, "nth doesn't support negative indices");
                    break;
                }
                cjq_val_t ps = cjq_null();
                if (!eval_collect_paths(st, env, ast->u.call.args[1], val, &ps)) {
                    ok = false;
                    break;
                }
                if ((uint64_t)idx < (uint64_t)ps.u.arr->len) {
                    cjq_val_t p = ps.u.arr->items[idx];
                    cjq_val_t sub = cjq_null();
                    if (!getpath_impl(st, val, p, &sub)) {
                        ok = false;
                        break;
                    }
                    cjq_val_t full = prefix;
                    const cjq_arr_t *pa = p.u.arr;
                    for (uint32_t k = 0; k < pa->len; ++k) {
                        full = path_append_seg(st->ctx->arena, full, pa->items[k]);
                    }
                    ok = emit_path(full, sub, udata);
                }
            }
            break;
        }
        // Check user-defined functions (0-arg and parameterized) & filter parameters in path mode
        for (cjq_fn_bind_t *f = env.fns; f != nullptr; f = f->prev) {
            if (f->name_len == nlen && f->param_count == argc &&
                memcmp(f->name, name, nlen) == 0) {
                if (f->filter_arg != nullptr) {
                    eval_env_t fenv = {.vars = f->filter_arg->vars, .fns = f->filter_arg->fns};
                    ok = eval_path_expr(st, fenv, f->filter_arg->ast, val, prefix, emit_path,
                                        udata);
                    goto done;
                }
                if (argc == 0) {
                    eval_env_t fenv = {.vars = f->captured_vars, .fns = f};
                    ok = eval_path_expr(st, fenv, f->body, val, prefix, emit_path, udata);
                    goto done;
                }
                // Bind filter and value parameters for parameterized user defs in path mode
                {
                    cjq_fn_bind_t fbinds[16];
                    cjq_closure_t fargs[16];
                    cjq_var_bind_t vbinds[16];
                    cjq_val_t vlists[16];
                    uint32_t vcounts[16] = {0};
                    uint32_t vidxs[16] = {0};
                    bool simple_ok = (argc <= 16);
                    eval_env_t base_env = {.vars = f->captured_vars, .fns = f};
                    for (uint32_t pi = 0; pi < argc && simple_ok; ++pi) {
                        const cjq_param_t *pm = &f->params[pi];
                        if (pm->is_var) {
                            vlists[pi] = cjq_null();
                            if (!eval_collect(st, env, ast->u.call.args[pi], val, &vlists[pi])) {
                                ok = false;
                                goto done;
                            }
                            vcounts[pi] = vlists[pi].u.arr->len;
                            if (vcounts[pi] == 0) {
                                ok = true;
                                goto done;
                            }
                        } else {
                            fargs[pi] = (cjq_closure_t){
                                .ast = ast->u.call.args[pi], .vars = env.vars, .fns = env.fns};
                            fbinds[pi] = (cjq_fn_bind_t){.name = pm->name,
                                                         .name_len = pm->len,
                                                         .param_count = 0,
                                                         .filter_arg = &fargs[pi],
                                                         .prev = base_env.fns};
                            base_env.fns = &fbinds[pi];
                        }
                    }
                    if (simple_ok) {
                        for (;;) {
                            eval_env_t run_env = base_env;
                            for (uint32_t pi = 0; pi < argc; ++pi) {
                                const cjq_param_t *pm = &f->params[pi];
                                if (pm->is_var) {
                                    vbinds[pi] = (cjq_var_bind_t){
                                        .name = pm->name,
                                        .len = pm->len,
                                        .val = vlists[pi].u.arr->items[vidxs[pi]],
                                        .prev = run_env.vars};
                                    run_env.vars = &vbinds[pi];
                                }
                            }
                            ok = eval_path_expr(st, run_env, f->body, val, prefix, emit_path,
                                                udata);
                            if (!ok) break;
                            // Advance odometer over value parameters (right-to-left)
                            bool advanced = false;
                            for (int pi = (int)argc - 1; pi >= 0; --pi) {
                                if (f->params[pi].is_var) {
                                    if (vidxs[pi] + 1 < vcounts[pi]) {
                                        vidxs[pi]++;
                                        advanced = true;
                                        break;
                                    }
                                    vidxs[pi] = 0;
                                }
                            }
                            if (!advanced) break;
                        }
                        goto done;
                    }
                }
            }
        }
        // Non-path-preserving call: evaluate normally and emit with INVALID_PATH sentinel (null)
        {
            path_invalid_emit_ctx_t ic = {.emit_path = emit_path, .udata = udata};
            ok = eval_node(st, env, ast, val, path_invalid_emit_cb, &ic);
        }
        break;
    }
    default: {
        path_invalid_emit_ctx_t ic = {.emit_path = emit_path, .udata = udata};
        ok = eval_node(st, env, ast, val, path_invalid_emit_cb, &ic);
        break;
    }
    }

done:
    st->depth--;
    return ok;
}

typedef struct {
    eval_state_t *st;
    cjq_arena_t *arena;
    cjq_val_t paths;
} collect_paths_ctx_t;

static bool collect_paths_cb(cjq_val_t path_arr, cjq_val_t cur_val, void *udata) {
    collect_paths_ctx_t *cc = (collect_paths_ctx_t *)udata;
    if (path_arr.kind == CJQ_NULL) {
        char tv[32];
        fmt_val_trunc(cur_val, tv, sizeof(tv));
        return raise_err(cc->st, "Invalid path expression with result %s", tv);
    }
    return cjq_arr_push(cc->arena, cc->paths, path_arr);
}

static bool eval_collect_paths(eval_state_t *st, eval_env_t env, const cjq_ast_t *path_ast,
                               cjq_val_t val, cjq_val_t *out_paths) {
    cjq_arena_t *a = st->ctx->arena;
    collect_paths_ctx_t cc = {.st = st, .arena = a, .paths = cjq_arr_new(a, 4)};
    cjq_val_t empty_prefix = cjq_arr_new(a, 0);
    if (!eval_path_expr(st, env, path_ast, val, empty_prefix, collect_paths_cb, &cc)) {
        return false;
    }
    *out_paths = cc.paths;
    return true;
}

typedef struct {
    eval_state_t *st;
    cjq_emit_fn emit;
    void *udata;
} stream_paths_ctx_t;

static bool stream_paths_cb(cjq_val_t path_arr, cjq_val_t cur_val, void *udata) {
    stream_paths_ctx_t *sc = (stream_paths_ctx_t *)udata;
    if (path_arr.kind == CJQ_NULL) {
        char tv[32];
        fmt_val_trunc(cur_val, tv, sizeof(tv));
        return raise_err(sc->st, "Invalid path expression with result %s", tv);
    }
    return sc->emit(path_arr, sc->udata);
}

static bool eval_stream_paths(eval_state_t *st, eval_env_t env, const cjq_ast_t *path_ast,
                              cjq_val_t val, cjq_emit_fn emit, void *udata) {
    cjq_arena_t *a = st->ctx->arena;
    stream_paths_ctx_t sc = {.st = st, .emit = emit, .udata = udata};
    cjq_val_t empty_prefix = cjq_arr_new(a, 0);
    return eval_path_expr(st, env, path_ast, val, empty_prefix, stream_paths_cb, &sc);
}

// ============================================================================
// Regex Engine (PCRE2 JIT + POSIX fallback)
// ============================================================================

static bool parse_regex_flags(eval_state_t *st, const char *flags, size_t flen, uint32_t *out_bits,
                              bool *out_global, bool *out_ignore_empty) {
    uint32_t bits = 0;
    bool global = false;
    bool ign_empty = false;
    for (size_t i = 0; i < flen; ++i) {
        switch (flags[i]) {
        case 'g': global = true; break;
        case 'i': bits |= 1U; break; // caseless
        case 'm':
        case 'p': bits |= 2U; break; // dotall (jq Oniguruma 'm' & 'p' make '.' match '\n')
        case 's': break;             // single-line (default in PCRE2 without PCRE2_MULTILINE)
        case 'x': bits |= 4U; break; // extended
        case 'n': ign_empty = true; break;
        case 'l': break; // longest match (accepted)
        default:
            return raise_err(st, "unsupported regex flag '%c'", flags[i]);
        }
    }
    *out_bits = bits;
    *out_global = global;
    *out_ignore_empty = ign_empty;
    return true;
}

static compiled_re_t *get_compiled_regex(eval_state_t *st, const char *pat, size_t plen,
                                         const char *flags, size_t flen) {
    uint32_t flag_bits = 0;
    bool global = false;
    bool ign_empty = false;
    if (!parse_regex_flags(st, flags, flen, &flag_bits, &global, &ign_empty)) {
        return nullptr;
    }

    if (CJQ_UNLIKELY(!st->re_cache_init)) {
        memset(st->re_cache, 0, sizeof(st->re_cache));
        st->re_cache_init = true;
    }

    // Check 4-slot per-eval cache
    for (uint32_t i = 0; i < CJQ_RE_CACHE_SIZE; ++i) {
        compiled_re_t *c = &st->re_cache[i];
        if (c->pattern_copy != nullptr && c->pattern_len == plen && c->flag_bits == flag_bits &&
            memcmp(c->pattern_copy, pat, plen) == 0) {
            c->global = global;
            c->ignore_empty = ign_empty;
            return c;
        }
    }

    compiled_re_t *slot = &st->re_cache[st->re_cache_next % CJQ_RE_CACHE_SIZE];
    st->re_cache_next++;
    compiled_re_destroy(slot);

    slot->pattern_copy = (char *)malloc(plen + 1);
    if (slot->pattern_copy == nullptr) {
        raise_err(st, "out of memory");
        return nullptr;
    }
    if (plen > 0) memcpy(slot->pattern_copy, pat, plen);
    slot->pattern_copy[plen] = '\0';
    slot->pattern_len = plen;
    slot->flag_bits = flag_bits;
    slot->global = global;
    slot->ignore_empty = ign_empty;

#if defined(CJQ_HAVE_PCRE2) && CJQ_HAVE_PCRE2
    {
#if defined(CJQ_PCRE2_DLOPEN) && CJQ_PCRE2_DLOPEN
        const pcre2_api_t *api = get_pcre2_api();
        if (api != nullptr) {
            uint32_t opts = PCRE2_UTF | PCRE2_UCP | PCRE2_DUPNAMES;
            if (flag_bits & 1U) opts |= PCRE2_CASELESS;
            if (flag_bits & 2U) opts |= PCRE2_DOTALL;
            if (flag_bits & 4U) opts |= PCRE2_EXTENDED;
            int errcode = 0;
            PCRE2_SIZE erroff = 0;
            pcre2_code *code =
                api->compile((PCRE2_SPTR)pat, plen, opts, &errcode, &erroff, nullptr);
            if (code == nullptr) {
                PCRE2_UCHAR ebuf[128];
                api->get_err(errcode, ebuf, sizeof(ebuf));
                compiled_re_destroy(slot);
                raise_err(st, "regex compile error: %s", (const char *)ebuf);
                return nullptr;
            }
            if (api->jit_compile != nullptr) {
                (void)api->jit_compile(code, PCRE2_JIT_COMPLETE);
            }
            pcre2_match_data *md = api->md_create(code, nullptr);
            if (md == nullptr) {
                api->code_free(code);
                compiled_re_destroy(slot);
                raise_err(st, "out of memory");
                return nullptr;
            }
            slot->is_pcre2 = true;
            slot->pcode = code;
            slot->pmd = md;
            return slot;
        }
#else
        uint32_t opts = PCRE2_UTF | PCRE2_UCP | PCRE2_DUPNAMES;
        if (flag_bits & 1U) opts |= PCRE2_CASELESS;
        if (flag_bits & 2U) opts |= PCRE2_DOTALL;
        if (flag_bits & 4U) opts |= PCRE2_EXTENDED;
        int errcode = 0;
        PCRE2_SIZE erroff = 0;
        pcre2_code *code =
            pcre2_compile_8((PCRE2_SPTR)pat, plen, opts, &errcode, &erroff, nullptr);
        if (code == nullptr) {
            PCRE2_UCHAR ebuf[128];
            pcre2_get_error_message_8(errcode, ebuf, sizeof(ebuf));
            compiled_re_destroy(slot);
            raise_err(st, "regex compile error: %s", (const char *)ebuf);
            return nullptr;
        }
        (void)pcre2_jit_compile_8(code, PCRE2_JIT_COMPLETE);
        pcre2_match_data *md = pcre2_match_data_create_from_pattern_8(code, nullptr);
        if (md == nullptr) {
            pcre2_code_free_8(code);
            compiled_re_destroy(slot);
            raise_err(st, "out of memory");
            return nullptr;
        }
        slot->is_pcre2 = true;
        slot->pcode = code;
        slot->pmd = md;
        return slot;
#endif
    }
#endif

    // POSIX <regex.h> fallback
    int cflags = REG_EXTENDED;
    if (flag_bits & 1U) cflags |= REG_ICASE;
    if (!(flag_bits & 2U)) cflags |= REG_NEWLINE;
    int rc = regcomp(&slot->posix_re, slot->pattern_copy, cflags);
    if (rc != 0) {
        char ebuf[128];
        regerror(rc, &slot->posix_re, ebuf, sizeof(ebuf));
        compiled_re_destroy(slot);
        raise_err(st, "regex compile error: %s", ebuf);
        return nullptr;
    }
    slot->is_pcre2 = false;
    slot->posix_valid = true;
    return slot;
}

typedef struct {
    int64_t start; // byte offset, or -1 if unmatched
    int64_t end;   // byte offset
    const char *name;
    uint32_t name_len;
} re_group_t;

typedef struct {
    size_t match_start;
    size_t match_end;
    re_group_t *groups; // captures 1..group_count
    uint32_t group_count;
} re_match_t;

static void re_match_free(re_match_t *m) {
    free(m->groups);
    m->groups = nullptr;
    m->group_count = 0;
}

// Returns 1 on match, 0 on no match, -1 on error
static int re_exec_next(eval_state_t *st, compiled_re_t *re, const char *subj, size_t slen,
                        size_t start_off, re_match_t *out) {
    memset(out, 0, sizeof(*out));
    if (start_off > slen) {
        return 0;
    }

#if defined(CJQ_HAVE_PCRE2) && CJQ_HAVE_PCRE2
    if (re->is_pcre2) {
        int rc = 0;
        PCRE2_SIZE *ov = nullptr;
        uint32_t cap_count = 0;
        uint32_t name_count = 0;
        uint32_t name_entry_size = 0;
        PCRE2_SPTR name_table = nullptr;
#if defined(CJQ_PCRE2_DLOPEN) && CJQ_PCRE2_DLOPEN
        const pcre2_api_t *api = get_pcre2_api();
        if (api == nullptr) {
            raise_err(st, "PCRE2 unavailable");
            return -1;
        }
        uint32_t mopts = re->ignore_empty ? PCRE2_NOTEMPTY : 0;
        rc = api->match(re->pcode, (PCRE2_SPTR)subj, slen, start_off, mopts, re->pmd, nullptr);
        if (rc == PCRE2_ERROR_NOMATCH) return 0;
        if (rc < 0) {
            raise_err(st, "regex match error (%d)", rc);
            return -1;
        }
        ov = api->get_ovector(re->pmd);
        (void)api->pattern_info(re->pcode, PCRE2_INFO_CAPTURECOUNT, &cap_count);
        (void)api->pattern_info(re->pcode, PCRE2_INFO_NAMECOUNT, &name_count);
        (void)api->pattern_info(re->pcode, PCRE2_INFO_NAMEENTRYSIZE, &name_entry_size);
        (void)api->pattern_info(re->pcode, PCRE2_INFO_NAMETABLE, &name_table);
#else
        uint32_t mopts = re->ignore_empty ? PCRE2_NOTEMPTY : 0;
        rc = pcre2_match_8(re->pcode, (PCRE2_SPTR)subj, slen, start_off, mopts, re->pmd, nullptr);
        if (rc == PCRE2_ERROR_NOMATCH) return 0;
        if (rc < 0) {
            raise_err(st, "regex match error (%d)", rc);
            return -1;
        }
        ov = pcre2_get_ovector_pointer_8(re->pmd);
        (void)pcre2_pattern_info_8(re->pcode, PCRE2_INFO_CAPTURECOUNT, &cap_count);
        (void)pcre2_pattern_info_8(re->pcode, PCRE2_INFO_NAMECOUNT, &name_count);
        (void)pcre2_pattern_info_8(re->pcode, PCRE2_INFO_NAMEENTRYSIZE, &name_entry_size);
        (void)pcre2_pattern_info_8(re->pcode, PCRE2_INFO_NAMETABLE, &name_table);
#endif
        out->match_start = ov[0];
        out->match_end = ov[1];
        out->group_count = cap_count;
        if (cap_count > 0) {
            out->groups = (re_group_t *)calloc(cap_count, sizeof(re_group_t));
            if (out->groups == nullptr) {
                raise_err(st, "out of memory");
                return -1;
            }
            for (uint32_t g = 1; g <= cap_count; ++g) {
                if ((int)g < rc && ov[2 * g] != PCRE2_UNSET && ov[2 * g + 1] != PCRE2_UNSET) {
                    out->groups[g - 1].start = (int64_t)ov[2 * g];
                    out->groups[g - 1].end = (int64_t)ov[2 * g + 1];
                } else {
                    out->groups[g - 1].start = -1;
                    out->groups[g - 1].end = -1;
                }
            }
            if (name_count > 0 && name_table != nullptr && name_entry_size > 2) {
                const unsigned char *ent = (const unsigned char *)name_table;
                for (uint32_t k = 0; k < name_count; ++k) {
                    uint32_t gnum = ((uint32_t)ent[0] << 8) | (uint32_t)ent[1];
                    const char *gname = (const char *)(ent + 2);
                    if (gnum >= 1 && gnum <= cap_count) {
                        out->groups[gnum - 1].name = gname;
                        out->groups[gnum - 1].name_len = (uint32_t)strlen(gname);
                    }
                    ent += name_entry_size;
                }
            }
        }
        return 1;
    }
#endif

    // POSIX <regex.h>
    size_t nmatch = re->posix_re.re_nsub + 1;
    regmatch_t *pm = (regmatch_t *)malloc(nmatch * sizeof(regmatch_t));
    if (pm == nullptr) {
        raise_err(st, "out of memory");
        return -1;
    }
    int eflags = (start_off > 0) ? REG_NOTBOL : 0;
    // Ensure NUL-terminated subject slice
    char *tmp_subj = (char *)malloc(slen - start_off + 1);
    if (tmp_subj == nullptr) {
        free(pm);
        raise_err(st, "out of memory");
        return -1;
    }
    if (slen > start_off) memcpy(tmp_subj, subj + start_off, slen - start_off);
    tmp_subj[slen - start_off] = '\0';

    int rc = regexec(&re->posix_re, tmp_subj, nmatch, pm, eflags);
    free(tmp_subj);
    if (rc == REG_NOMATCH) {
        free(pm);
        return 0;
    }
    if (rc != 0) {
        free(pm);
        raise_err(st, "regex match error");
        return -1;
    }
    out->match_start = start_off + (size_t)pm[0].rm_so;
    out->match_end = start_off + (size_t)pm[0].rm_eo;
    out->group_count = (uint32_t)re->posix_re.re_nsub;
    if (out->group_count > 0) {
        out->groups = (re_group_t *)calloc(out->group_count, sizeof(re_group_t));
        if (out->groups == nullptr) {
            free(pm);
            raise_err(st, "out of memory");
            return -1;
        }
        for (uint32_t g = 1; g <= out->group_count; ++g) {
            if (pm[g].rm_so >= 0 && pm[g].rm_eo >= 0) {
                out->groups[g - 1].start = (int64_t)(start_off + (size_t)pm[g].rm_so);
                out->groups[g - 1].end = (int64_t)(start_off + (size_t)pm[g].rm_eo);
            } else {
                out->groups[g - 1].start = -1;
                out->groups[g - 1].end = -1;
            }
        }
    }
    free(pm);
    return 1;
}

static size_t advance_one_cp(const char *s, size_t len, size_t off) {
    if (off >= len) return len + 1;
    size_t pos = off;
    (void)utf8_decode_one(s, len, &pos);
    return pos > off ? pos : off + 1;
}

static cjq_val_t build_match_obj(cjq_arena_t *a, const char *s, const re_match_t *m) {
    cjq_val_t obj = cjq_obj_new(a, 4);
    size_t cp_off = utf8_cp_offset(s, m->match_start);
    size_t cp_len = utf8_cp_count(s + m->match_start, m->match_end - m->match_start);
    cjq_obj_set(a, obj, "offset", 6, cjq_int((int64_t)cp_off));
    cjq_obj_set(a, obj, "length", 6, cjq_int((int64_t)cp_len));
    cjq_obj_set(a, obj, "string", 6,
                cjq_str_copy(a, s + m->match_start, m->match_end - m->match_start));

    cjq_val_t caps = cjq_arr_new(a, m->group_count);
    for (uint32_t i = 0; i < m->group_count; ++i) {
        const re_group_t *g = &m->groups[i];
        cjq_val_t co = cjq_obj_new(a, 4);
        if (g->start >= 0 && g->end >= g->start) {
            size_t g_off = utf8_cp_offset(s, (size_t)g->start);
            size_t g_len = utf8_cp_count(s + g->start, (size_t)(g->end - g->start));
            cjq_obj_set(a, co, "offset", 6, cjq_int((int64_t)g_off));
            cjq_obj_set(a, co, "length", 6, cjq_int((int64_t)g_len));
            cjq_obj_set(a, co, "string", 6,
                        cjq_str_copy(a, s + g->start, (size_t)(g->end - g->start)));
        } else {
            cjq_obj_set(a, co, "offset", 6, cjq_int(-1));
            cjq_obj_set(a, co, "length", 6, cjq_int(0));
            cjq_obj_set(a, co, "string", 6, cjq_null());
        }
        if (g->name != nullptr) {
            cjq_obj_set(a, co, "name", 4, cjq_str_copy(a, g->name, g->name_len));
        } else {
            cjq_obj_set(a, co, "name", 4, cjq_null());
        }
        cjq_arr_push(a, caps, co);
    }
    cjq_obj_set(a, obj, "captures", 8, caps);
    return obj;
}

static cjq_val_t build_capture_obj(cjq_arena_t *a, const char *s, const re_match_t *m) {
    cjq_val_t obj = cjq_obj_new(a, m->group_count > 4 ? m->group_count : 4);
    for (uint32_t i = 0; i < m->group_count; ++i) {
        const re_group_t *g = &m->groups[i];
        if (g->name == nullptr) continue;
        if (g->start >= 0 && g->end >= g->start) {
            cjq_obj_set(a, obj, g->name, g->name_len,
                        cjq_str_copy(a, s + g->start, (size_t)(g->end - g->start)));
        } else if (!cjq_obj_has(obj, g->name, g->name_len)) {
            cjq_obj_set(a, obj, g->name, g->name_len, cjq_null());
        }
    }
    return obj;
}

static bool builtin_regex_sub(eval_state_t *st, eval_env_t env, cjq_val_t input,
                              const cjq_ast_t *re_ast, const cjq_ast_t *to_ast,
                              const cjq_ast_t *flags_ast, bool force_global, cjq_emit_fn emit,
                              void *udata) {
    if (input.kind != CJQ_STR) {
        return raise_err(st, "sub/gsub requires a string input, got %s", cjq_val_type_name(input));
    }
    cjq_arena_t *a = st->ctx->arena;
    cjq_val_t pats = cjq_null();
    if (!eval_collect(st, env, re_ast, input, &pats)) return false;
    cjq_val_t flag_vals = cjq_arr_new(a, 1);
    if (flags_ast != nullptr) {
        if (!eval_collect(st, env, flags_ast, input, &flag_vals)) return false;
    } else {
        cjq_arr_push(a, flag_vals, cjq_str_view(a, "", 0));
    }

    const char *s = input.u.str->ptr;
    size_t slen = input.u.str->len;

    for (uint32_t fi = 0; fi < flag_vals.u.arr->len; ++fi) {
        cjq_val_t fv = flag_vals.u.arr->items[fi];
        const char *fstr = "";
        size_t flen = 0;
        if (fv.kind == CJQ_STR) {
            fstr = fv.u.str->ptr;
            flen = fv.u.str->len;
        } else if (fv.kind != CJQ_NULL) {
            return raise_err(st, "regex flags must be a string");
        }
        for (uint32_t pi = 0; pi < pats.u.arr->len; ++pi) {
            cjq_val_t pv = pats.u.arr->items[pi];
            if (pv.kind != CJQ_STR) {
                return raise_err(st, "regex pattern must be a string");
            }
            compiled_re_t *re =
                get_compiled_regex(st, pv.u.str->ptr, pv.u.str->len, fstr, flen);
            if (re == nullptr) return false;
            bool do_global = force_global || re->global;

            cjq_buf_t *outs = nullptr;
            size_t out_len = 0;
            size_t out_cap = 0;
            size_t off = 0;
            size_t prev_end = 0;
            bool ok = true;

            while (off <= slen) {
                re_match_t m;
                int rc = re_exec_next(st, re, s, slen, off, &m);
                if (rc < 0) {
                    ok = false;
                    break;
                }
                if (rc == 0) break;

                cjq_val_t cap_obj = build_capture_obj(a, s, &m);
                cjq_val_t repls = cjq_null();
                if (!eval_collect(st, env, to_ast, cap_obj, &repls)) {
                    re_match_free(&m);
                    ok = false;
                    break;
                }

                size_t mstart = m.match_start;
                size_t mend = m.match_end;
                re_match_free(&m);

                for (uint32_t j = 0; j < repls.u.arr->len; ++j) {
                    cjq_val_t rv = repls.u.arr->items[j];
                    if (rv.kind != CJQ_STR) {
                        ok = raise_err(st, "sub replacement must be a string, got %s",
                                       cjq_val_type_name(rv));
                        break;
                    }
                    if (j >= out_len) {
                        if (j >= out_cap) {
                            size_t ncap = out_cap == 0 ? 4 : out_cap * 2;
                            while (ncap <= j) ncap *= 2;
                            cjq_buf_t *no = (cjq_buf_t *)realloc(outs, ncap * sizeof(cjq_buf_t));
                            if (no == nullptr) {
                                ok = raise_err(st, "out of memory");
                                break;
                            }
                            outs = no;
                            out_cap = ncap;
                        }
                        while (out_len <= j) {
                            cjq_buf_init(&outs[out_len++]);
                        }
                    }
                    size_t add_pre = (mstart > prev_end) ? (mstart - prev_end) : 0;
                    size_t new_len = 0;
                    if (ckd_add(&new_len, outs[j].len, add_pre) ||
                        ckd_add(&new_len, new_len, (size_t)rv.u.str->len) ||
                        new_len > CJQ_MAX_STR_REPEAT) {
                        ok = raise_err(st, "Replacement result too long");
                        break;
                    }
                    if (add_pre > 0 && !cjq_buf_append(&outs[j], s + prev_end, add_pre)) {
                        ok = raise_err(st, "out of memory");
                        break;
                    }
                    if (rv.u.str->len > 0 &&
                        !cjq_buf_append(&outs[j], rv.u.str->ptr, rv.u.str->len)) {
                        ok = raise_err(st, "out of memory");
                        break;
                    }
                }
                if (!ok) break;
                prev_end = mend;
                if (!do_global) break;
                off = (mend > mstart) ? mend : advance_one_cp(s, slen, mend);
            }

            if (ok) {
                if (out_len == 0) {
                    ok = emit(input, udata);
                } else {
                    for (size_t j = 0; j < out_len; ++j) {
                        if (prev_end < slen) {
                            cjq_buf_append(&outs[j], s + prev_end, slen - prev_end);
                        }
                        cjq_val_t res = cjq_str_copy(a, outs[j].data != nullptr ? outs[j].data : "",
                                                     outs[j].len);
                        if (!emit(res, udata)) {
                            ok = false;
                            break;
                        }
                    }
                }
            }
            for (size_t j = 0; j < out_len; ++j) {
                cjq_buf_destroy(&outs[j]);
            }
            free(outs);
            if (!ok) return false;
        }
    }
    return true;
}

// ============================================================================
// Destructuring Pattern Binding
// ============================================================================

// Clean, general continuation chain for arbitrary nested destructuring patterns
typedef struct pat_frame {
    const cjq_pat_t *pat;
    uint32_t idx;
    cjq_val_t bound_val;
    const struct pat_frame *next;
} pat_frame_t;

typedef struct {
    eval_state_t *st;
    cjq_val_t orig_input;
    const cjq_ast_t *body;
    cjq_emit_fn emit;
    void *udata;
} pat_final_t;

static bool pat_exec_chain(eval_env_t env, const pat_frame_t *frame, const pat_final_t *fin);

static bool pat_bind_one(eval_env_t env, const cjq_pat_t *pat, cjq_val_t val,
                         const pat_frame_t *next_frame, const pat_final_t *fin) {
    if (pat == nullptr) {
        return pat_exec_chain(env, next_frame, fin);
    }
    if (pat->kind == CJQ_PAT_VAR) {
        cjq_var_bind_t vb = {
            .name = pat->u.var.name, .len = pat->u.var.len, .val = val, .prev = env.vars};
        eval_env_t nenv = {.vars = &vb, .fns = env.fns};
        return pat_exec_chain(nenv, next_frame, fin);
    }
    if (pat->kind == CJQ_PAT_ARR) {
        if (val.kind != CJQ_ARR && val.kind != CJQ_NULL) {
            return raise_err(fin->st, "Cannot index %s with number", cjq_val_type_name(val));
        }
        pat_frame_t f = {.pat = pat, .idx = 0, .bound_val = val, .next = next_frame};
        return pat_exec_chain(env, &f, fin);
    }
    if (pat->kind == CJQ_PAT_OBJ) {
        if (val.kind != CJQ_OBJ && val.kind != CJQ_NULL) {
            return raise_err(fin->st, "Cannot index %s with string", cjq_val_type_name(val));
        }
        pat_frame_t f = {.pat = pat, .idx = 0, .bound_val = val, .next = next_frame};
        return pat_exec_chain(env, &f, fin);
    }
    return false;
}

typedef struct {
    eval_env_t env;
    const cjq_pat_obj_entry_t *ent;
    cjq_val_t bound_val;
    const pat_frame_t *rest_frame;
    const pat_final_t *fin;
} pat_key_cb_ctx_t;

static bool pat_computed_key_cb(cjq_val_t kv, void *udata) {
    pat_key_cb_ctx_t *kc = (pat_key_cb_ctx_t *)udata;
    if (kv.kind != CJQ_STR) {
        return raise_err(kc->fin->st, "Cannot use %s as object pattern key", cjq_val_type_name(kv));
    }
    cjq_val_t field_val = cjq_null();
    if (kc->bound_val.kind == CJQ_OBJ) {
        (void)cjq_obj_get(kc->bound_val, kv.u.str->ptr, kv.u.str->len, &field_val);
    }
    return pat_bind_one(kc->env, kc->ent->val_pat, field_val, kc->rest_frame, kc->fin);
}

static bool pat_exec_chain(eval_env_t env, const pat_frame_t *frame, const pat_final_t *fin) {
    if (frame == nullptr) {
        return eval_node(fin->st, env, fin->body, fin->orig_input, fin->emit, fin->udata);
    }
    const cjq_pat_t *pat = frame->pat;
    if (pat->kind == CJQ_PAT_ARR) {
        if (frame->idx >= pat->u.arr.count) {
            return pat_exec_chain(env, frame->next, fin);
        }
        cjq_val_t elem = (frame->bound_val.kind == CJQ_ARR &&
                          frame->idx < frame->bound_val.u.arr->len)
                             ? frame->bound_val.u.arr->items[frame->idx]
                             : cjq_null();
        pat_frame_t rest = {.pat = pat,
                            .idx = frame->idx + 1,
                            .bound_val = frame->bound_val,
                            .next = frame->next};
        return pat_bind_one(env, pat->u.arr.elems[frame->idx], elem, &rest, fin);
    }
    if (pat->kind == CJQ_PAT_OBJ) {
        if (frame->idx >= pat->u.obj.count) {
            return pat_exec_chain(env, frame->next, fin);
        }
        const cjq_pat_obj_entry_t *ent = &pat->u.obj.entries[frame->idx];
        pat_frame_t rest = {.pat = pat,
                            .idx = frame->idx + 1,
                            .bound_val = frame->bound_val,
                            .next = frame->next};
        if (ent->key_expr != nullptr) {
            pat_key_cb_ctx_t kc = {.env = env,
                                   .ent = ent,
                                   .bound_val = frame->bound_val,
                                   .rest_frame = &rest,
                                   .fin = fin};
            return eval_node(fin->st, env, ent->key_expr, fin->orig_input, pat_computed_key_cb,
                             &kc);
        }
        cjq_val_t field_val = cjq_null();
        if (frame->bound_val.kind == CJQ_OBJ) {
            (void)cjq_obj_get(frame->bound_val, ent->key, ent->key_len, &field_val);
        }
        if (ent->bind_var != nullptr) {
            cjq_var_bind_t vb = {.name = ent->bind_var,
                                 .len = ent->bind_var_len,
                                 .val = field_val,
                                 .prev = env.vars};
            eval_env_t nenv = {.vars = &vb, .fns = env.fns};
            return pat_bind_one(nenv, ent->val_pat, field_val, &rest, fin);
        }
        return pat_bind_one(env, ent->val_pat, field_val, &rest, fin);
    }
    return false;
}

static bool bind_pattern_and_eval(eval_state_t *st, eval_env_t env, const cjq_pat_t *pat,
                                  cjq_val_t bound_val, cjq_val_t orig_input, const cjq_ast_t *body,
                                  cjq_emit_fn emit, void *udata) {
    pat_final_t fin = {
        .st = st, .orig_input = orig_input, .body = body, .emit = emit, .udata = udata};
    return pat_bind_one(env, pat, bound_val, nullptr, &fin);
}

// Also a callback-based variant for reduce/foreach where the action is a C callback rather than AST
typedef struct {
    eval_state_t *st;
    cjq_val_t orig_input;
    pat_action_fn action;
    void *udata;
} pat_cb_final_t;

static bool pat_exec_chain_cb(eval_env_t env, const pat_frame_t *frame, const pat_cb_final_t *fin);

static bool pat_bind_one_cb(eval_env_t env, const cjq_pat_t *pat, cjq_val_t val,
                            const pat_frame_t *next_frame, const pat_cb_final_t *fin) {
    if (pat == nullptr) {
        return pat_exec_chain_cb(env, next_frame, fin);
    }
    if (pat->kind == CJQ_PAT_VAR) {
        cjq_var_bind_t vb = {
            .name = pat->u.var.name, .len = pat->u.var.len, .val = val, .prev = env.vars};
        eval_env_t nenv = {.vars = &vb, .fns = env.fns};
        return pat_exec_chain_cb(nenv, next_frame, fin);
    }
    if (pat->kind == CJQ_PAT_ARR) {
        if (val.kind != CJQ_ARR && val.kind != CJQ_NULL) {
            return raise_err(fin->st, "Cannot index %s with number", cjq_val_type_name(val));
        }
        pat_frame_t f = {.pat = pat, .idx = 0, .bound_val = val, .next = next_frame};
        return pat_exec_chain_cb(env, &f, fin);
    }
    if (pat->kind == CJQ_PAT_OBJ) {
        if (val.kind != CJQ_OBJ && val.kind != CJQ_NULL) {
            return raise_err(fin->st, "Cannot index %s with string", cjq_val_type_name(val));
        }
        pat_frame_t f = {.pat = pat, .idx = 0, .bound_val = val, .next = next_frame};
        return pat_exec_chain_cb(env, &f, fin);
    }
    return false;
}

typedef struct {
    eval_env_t env;
    const cjq_pat_obj_entry_t *ent;
    cjq_val_t bound_val;
    const pat_frame_t *rest_frame;
    const pat_cb_final_t *fin;
} pat_key_cb2_ctx_t;

static bool pat_computed_key_cb2(cjq_val_t kv, void *udata) {
    pat_key_cb2_ctx_t *kc = (pat_key_cb2_ctx_t *)udata;
    if (kv.kind != CJQ_STR) {
        return raise_err(kc->fin->st, "Cannot use %s as object pattern key", cjq_val_type_name(kv));
    }
    cjq_val_t field_val = cjq_null();
    if (kc->bound_val.kind == CJQ_OBJ) {
        (void)cjq_obj_get(kc->bound_val, kv.u.str->ptr, kv.u.str->len, &field_val);
    }
    return pat_bind_one_cb(kc->env, kc->ent->val_pat, field_val, kc->rest_frame, kc->fin);
}

static bool pat_exec_chain_cb(eval_env_t env, const pat_frame_t *frame, const pat_cb_final_t *fin) {
    if (frame == nullptr) {
        return fin->action(env, fin->udata);
    }
    const cjq_pat_t *pat = frame->pat;
    if (pat->kind == CJQ_PAT_ARR) {
        if (frame->idx >= pat->u.arr.count) {
            return pat_exec_chain_cb(env, frame->next, fin);
        }
        cjq_val_t elem = (frame->bound_val.kind == CJQ_ARR &&
                          frame->idx < frame->bound_val.u.arr->len)
                             ? frame->bound_val.u.arr->items[frame->idx]
                             : cjq_null();
        pat_frame_t rest = {.pat = pat,
                            .idx = frame->idx + 1,
                            .bound_val = frame->bound_val,
                            .next = frame->next};
        return pat_bind_one_cb(env, pat->u.arr.elems[frame->idx], elem, &rest, fin);
    }
    if (pat->kind == CJQ_PAT_OBJ) {
        if (frame->idx >= pat->u.obj.count) {
            return pat_exec_chain_cb(env, frame->next, fin);
        }
        const cjq_pat_obj_entry_t *ent = &pat->u.obj.entries[frame->idx];
        pat_frame_t rest = {.pat = pat,
                            .idx = frame->idx + 1,
                            .bound_val = frame->bound_val,
                            .next = frame->next};
        if (ent->key_expr != nullptr) {
            pat_key_cb2_ctx_t kc = {.env = env,
                                    .ent = ent,
                                    .bound_val = frame->bound_val,
                                    .rest_frame = &rest,
                                    .fin = fin};
            return eval_node(fin->st, env, ent->key_expr, fin->orig_input, pat_computed_key_cb2,
                             &kc);
        }
        cjq_val_t field_val = cjq_null();
        if (frame->bound_val.kind == CJQ_OBJ) {
            (void)cjq_obj_get(frame->bound_val, ent->key, ent->key_len, &field_val);
        }
        if (ent->bind_var != nullptr) {
            cjq_var_bind_t vb = {.name = ent->bind_var,
                                 .len = ent->bind_var_len,
                                 .val = field_val,
                                 .prev = env.vars};
            eval_env_t nenv = {.vars = &vb, .fns = env.fns};
            return pat_bind_one_cb(nenv, ent->val_pat, field_val, &rest, fin);
        }
        return pat_bind_one_cb(env, ent->val_pat, field_val, &rest, fin);
    }
    return false;
}

static bool bind_pattern_cb(eval_state_t *st, eval_env_t env, const cjq_pat_t *pat,
                            cjq_val_t bound_val, cjq_val_t orig_input, pat_action_fn action,
                            void *udata) {
    pat_cb_final_t fin = {
        .st = st, .orig_input = orig_input, .action = action, .udata = udata};
    return pat_bind_one_cb(env, pat, bound_val, nullptr, &fin);
}

// ============================================================================
// Sorting Helpers (Stable sort via original index tie-breaker)
// ============================================================================

typedef struct {
    cjq_val_t elem;
    cjq_val_t key;
    uint32_t orig_idx;
} sort_item_t;

static int cmp_sort_item(const void *pa, const void *pb) {
    const sort_item_t *a = (const sort_item_t *)pa;
    const sort_item_t *b = (const sort_item_t *)pb;
    bool td = false;
    int c = cjq_val_cmp_checked(a->key, b->key, &td);
    if (td) g_cjq_cmp_too_deep = true;
    if (c != 0) return c;
    return (a->orig_idx < b->orig_idx) ? -1 : (a->orig_idx > b->orig_idx ? 1 : 0);
}

static int cmp_str_kv(const void *pa, const void *pb) {
    const cjq_val_t *a = (const cjq_val_t *)pa;
    const cjq_val_t *b = (const cjq_val_t *)pb;
    return cjq_val_cmp(*a, *b);
}

// ============================================================================
// Built-in Helpers & Implementations
// ============================================================================

static cjq_val_t build_env_obj(cjq_arena_t *a) {
    cjq_val_t obj = cjq_obj_new(a, 32);
    if (environ == nullptr) {
        return obj;
    }
    for (char **ep = environ; *ep != nullptr; ++ep) {
        const char *entry = *ep;
        const char *eq = strchr(entry, '=');
        if (eq == nullptr) continue;
        size_t klen = (size_t)(eq - entry);
        const char *v = eq + 1;
        size_t vlen = strlen(v);
        cjq_obj_set(a, obj, entry, klen, cjq_str_copy(a, v, vlen));
    }
    return obj;
}

static bool emit_recurse_default(cjq_val_t root, cjq_emit_fn emit, void *udata) {
    typedef struct {
        cjq_val_t val;
        uint32_t idx;
    } rec_frame_t;

    if (!emit(root, udata)) return false;
    if (root.kind != CJQ_ARR && root.kind != CJQ_OBJ) return true;

    size_t cap = 64;
    size_t sp = 0;
    rec_frame_t *stk = (rec_frame_t *)malloc(cap * sizeof(rec_frame_t));
    if (stk == nullptr) return false;
    stk[sp++] = (rec_frame_t){.val = root, .idx = 0};

    bool ok = true;
    while (sp > 0) {
        rec_frame_t *top = &stk[sp - 1];
        uint32_t n = (top->val.kind == CJQ_ARR) ? top->val.u.arr->len : top->val.u.obj->len;
        if (top->idx >= n) {
            sp--;
            continue;
        }
        cjq_val_t child = (top->val.kind == CJQ_ARR) ? top->val.u.arr->items[top->idx++]
                                                     : top->val.u.obj->pairs[top->idx++].val;
        if (!emit(child, udata)) {
            ok = false;
            break;
        }
        if (child.kind == CJQ_ARR || child.kind == CJQ_OBJ) {
            if (sp == cap) {
                size_t ncap = cap * 2;
                rec_frame_t *nstk = (rec_frame_t *)realloc(stk, ncap * sizeof(rec_frame_t));
                if (nstk == nullptr) {
                    ok = false;
                    break;
                }
                stk = nstk;
                cap = ncap;
            }
            stk[sp++] = (rec_frame_t){.val = child, .idx = 0};
        }
    }
    free(stk);
    return ok;
}

typedef struct {
    eval_state_t *st;
    eval_env_t env;
    const cjq_ast_t *f_ast;
    const cjq_ast_t *cond_ast;
    cjq_emit_fn emit;
    void *udata;
} recurse_ctx_t;

static bool eval_recurse_fn(recurse_ctx_t *rc, cjq_val_t cur);

static bool recurse_child_cb(cjq_val_t child, void *udata) {
    recurse_ctx_t *rc = (recurse_ctx_t *)udata;
    if (rc->cond_ast != nullptr) {
        cjq_val_t conds = cjq_null();
        if (!eval_collect(rc->st, rc->env, rc->cond_ast, child, &conds)) return false;
        for (uint32_t i = 0; i < conds.u.arr->len; ++i) {
            if (cjq_val_truthy(conds.u.arr->items[i])) {
                if (!eval_recurse_fn(rc, child)) return false;
            }
        }
        return true;
    }
    return eval_recurse_fn(rc, child);
}

static bool eval_recurse_fn(recurse_ctx_t *rc, cjq_val_t cur) {
    if (++rc->st->depth > CJQ_EVAL_MAX_DEPTH) {
        rc->st->depth--;
        return raise_err(rc->st, "maximum recursion depth exceeded");
    }
    if (!rc->emit(cur, rc->udata)) {
        rc->st->depth--;
        return false;
    }
    bool ok = eval_node(rc->st, rc->env, rc->f_ast, cur, recurse_child_cb, rc);
    if (!ok && rc->cond_ast == nullptr && rc->st->ctx->has_error && !rc->st->breaking &&
        !rc->st->ctx->is_halted) {
        // recurse(f) suppresses errors from f (same as recurse(f; . != null) / try f)
        rc->st->ctx->has_error = false;
        rc->st->ctx->err_msg[0] = '\0';
        rc->st->ctx->error_val = cjq_null();
        ok = true;
    }
    rc->st->depth--;
    return ok;
}

static bool eval_while_fn(eval_state_t *st, eval_env_t env, const cjq_ast_t *cond_ast,
                          const cjq_ast_t *upd_ast, cjq_val_t cur, cjq_emit_fn emit, void *udata) {
    if (++st->depth > CJQ_EVAL_MAX_DEPTH) {
        st->depth--;
        return raise_err(st, "maximum recursion depth exceeded");
    }
    bool ok = true;
    for (;;) {
        cjq_val_t conds = cjq_null();
        if (!eval_collect(st, env, cond_ast, cur, &conds)) {
            ok = false;
            break;
        }
        if (conds.u.arr->len == 1) {
            if (!cjq_val_truthy(conds.u.arr->items[0])) break;
            if (!emit(cur, udata)) {
                ok = false;
                break;
            }
            cjq_val_t nexts = cjq_null();
            if (!eval_collect(st, env, upd_ast, cur, &nexts)) {
                ok = false;
                break;
            }
            if (nexts.u.arr->len == 0) break;
            if (nexts.u.arr->len == 1) {
                cur = nexts.u.arr->items[0];
                continue;
            }
            for (uint32_t j = 0; j < nexts.u.arr->len && ok; ++j) {
                ok = eval_while_fn(st, env, cond_ast, upd_ast, nexts.u.arr->items[j], emit, udata);
            }
            break;
        }
        for (uint32_t i = 0; i < conds.u.arr->len && ok; ++i) {
            if (!cjq_val_truthy(conds.u.arr->items[i])) continue;
            if (!emit(cur, udata)) {
                ok = false;
                break;
            }
            cjq_val_t nexts = cjq_null();
            if (!eval_collect(st, env, upd_ast, cur, &nexts)) {
                ok = false;
                break;
            }
            for (uint32_t j = 0; j < nexts.u.arr->len && ok; ++j) {
                ok = eval_while_fn(st, env, cond_ast, upd_ast, nexts.u.arr->items[j], emit, udata);
            }
        }
        break;
    }
    st->depth--;
    return ok;
}

static bool eval_until_fn(eval_state_t *st, eval_env_t env, const cjq_ast_t *cond_ast,
                          const cjq_ast_t *upd_ast, cjq_val_t cur, cjq_emit_fn emit, void *udata) {
    if (++st->depth > CJQ_EVAL_MAX_DEPTH) {
        st->depth--;
        return raise_err(st, "maximum recursion depth exceeded");
    }
    bool ok = true;
    for (;;) {
        cjq_val_t conds = cjq_null();
        if (!eval_collect(st, env, cond_ast, cur, &conds)) {
            ok = false;
            break;
        }
        if (conds.u.arr->len == 1) {
            if (cjq_val_truthy(conds.u.arr->items[0])) {
                ok = emit(cur, udata);
                break;
            }
            cjq_val_t nexts = cjq_null();
            if (!eval_collect(st, env, upd_ast, cur, &nexts)) {
                ok = false;
                break;
            }
            if (nexts.u.arr->len == 0) break;
            if (nexts.u.arr->len == 1) {
                cur = nexts.u.arr->items[0];
                continue;
            }
            for (uint32_t j = 0; j < nexts.u.arr->len && ok; ++j) {
                ok = eval_until_fn(st, env, cond_ast, upd_ast, nexts.u.arr->items[j], emit, udata);
            }
            break;
        }
        for (uint32_t i = 0; i < conds.u.arr->len && ok; ++i) {
            if (cjq_val_truthy(conds.u.arr->items[i])) {
                if (!emit(cur, udata)) {
                    ok = false;
                    break;
                }
            } else {
                cjq_val_t nexts = cjq_null();
                if (!eval_collect(st, env, upd_ast, cur, &nexts)) {
                    ok = false;
                    break;
                }
                for (uint32_t j = 0; j < nexts.u.arr->len && ok; ++j) {
                    ok = eval_until_fn(st, env, cond_ast, upd_ast, nexts.u.arr->items[j], emit,
                                       udata);
                }
            }
        }
        break;
    }
    st->depth--;
    return ok;
}

static bool eval_repeat_fn(eval_state_t *st, eval_env_t env, const cjq_ast_t *f_ast, cjq_val_t cur,
                           cjq_emit_fn emit, void *udata) {
    for (;;) {
        bool ok = eval_node(st, env, f_ast, cur, emit, udata);
        if (!ok) {
            if (st->ctx->has_error && !st->breaking && !st->ctx->is_halted) {
                st->ctx->has_error = false;
                st->ctx->err_msg[0] = '\0';
                st->ctx->error_val = cjq_null();
                return true;
            }
            return false;
        }
    }
}

static bool eval_walk_fn(eval_state_t *st, eval_env_t env, const cjq_ast_t *f_ast, cjq_val_t val,
                         cjq_emit_fn emit, void *udata) {
    cjq_arena_t *a = st->ctx->arena;
    if (++st->depth > CJQ_EVAL_MAX_DEPTH) {
        st->depth--;
        return raise_err(st, "maximum recursion depth exceeded");
    }
    cjq_val_t transformed = val;
    if (val.kind == CJQ_ARR) {
        cjq_val_t narr = cjq_arr_new(a, val.u.arr->len);
        for (uint32_t i = 0; i < val.u.arr->len; ++i) {
            collect_ctx_t cc = {.arena = a, .arr = cjq_arr_new(a, 1)};
            if (!eval_walk_fn(st, env, f_ast, val.u.arr->items[i], collect_emit_cb, &cc)) {
                st->depth--;
                return false;
            }
            for (uint32_t j = 0; j < cc.arr.u.arr->len; ++j) {
                cjq_arr_push(a, narr, cc.arr.u.arr->items[j]);
            }
        }
        transformed = narr;
    } else if (val.kind == CJQ_OBJ) {
        cjq_val_t nobj = cjq_obj_new(a, val.u.obj->len);
        for (uint32_t i = 0; i < val.u.obj->len; ++i) {
            const cjq_kv_t *kv = &val.u.obj->pairs[i];
            collect_ctx_t cc = {.arena = a, .arr = cjq_arr_new(a, 1)};
            if (!eval_walk_fn(st, env, f_ast, kv->val, collect_emit_cb, &cc)) {
                st->depth--;
                return false;
            }
            if (cc.arr.u.arr->len > 0) {
                cjq_obj_set(a, nobj, kv->key, kv->key_len, cc.arr.u.arr->items[0]);
            }
        }
        transformed = nobj;
    }
    bool ok = eval_node(st, env, f_ast, transformed, emit, udata);
    st->depth--;
    return ok;
}

static bool flatten_iter(cjq_arena_t *a, cjq_val_t root, double depth, bool unbounded,
                         cjq_val_t dst) {
    typedef struct {
        cjq_val_t val;
        uint32_t idx;
        double rem_depth;
    } flat_frame_t;

    size_t cap = 64;
    size_t sp = 0;
    flat_frame_t *stk = (flat_frame_t *)malloc(cap * sizeof(flat_frame_t));
    if (stk == nullptr) return false;
    stk[sp++] = (flat_frame_t){.val = root, .idx = 0, .rem_depth = depth};

    bool ok = true;
    while (sp > 0) {
        flat_frame_t *top = &stk[sp - 1];
        uint32_t n = (top->val.kind == CJQ_ARR) ? top->val.u.arr->len : top->val.u.obj->len;
        if (top->idx >= n) {
            sp--;
            continue;
        }
        cjq_val_t el = (top->val.kind == CJQ_ARR) ? top->val.u.arr->items[top->idx++]
                                                  : top->val.u.obj->pairs[top->idx++].val;
        if (el.kind == CJQ_ARR && (unbounded || top->rem_depth > 0.0)) {
            double next_d = unbounded ? 0.0 : top->rem_depth - 1.0;
            if (sp == cap) {
                size_t ncap = cap * 2;
                flat_frame_t *nstk = (flat_frame_t *)realloc(stk, ncap * sizeof(flat_frame_t));
                if (nstk == nullptr) {
                    ok = false;
                    break;
                }
                stk = nstk;
                cap = ncap;
            }
            stk[sp++] = (flat_frame_t){.val = el, .idx = 0, .rem_depth = next_d};
        } else {
            if (!cjq_arr_push(a, dst, el)) {
                ok = false;
                break;
            }
        }
    }
    free(stk);
    return ok;
}

static bool emit_combinations_iter(cjq_arena_t *a, const cjq_arr_t *outer, cjq_emit_fn emit,
                                   void *udata) {
    uint32_t n = outer->len;
    if (n == 0) {
        return emit(cjq_arr_new(a, 0), udata);
    }
    uint32_t *pos = (uint32_t *)calloc(n, sizeof(uint32_t));
    if (pos == nullptr) return false;

    bool ok = true;
    for (;;) {
        cjq_val_t tuple = cjq_arr_new(a, n);
        if (tuple.kind != CJQ_ARR) {
            ok = false;
            break;
        }
        for (uint32_t i = 0; i < n; ++i) {
            if (!cjq_arr_push(a, tuple, outer->items[i].u.arr->items[pos[i]])) {
                ok = false;
                break;
            }
        }
        if (!ok || !emit(tuple, udata)) {
            ok = false;
            break;
        }
        uint32_t d = n;
        while (d > 0) {
            d--;
            pos[d]++;
            if (pos[d] < outer->items[d].u.arr->len) {
                break;
            }
            pos[d] = 0;
            if (d == 0) {
                free(pos);
                return true;
            }
        }
    }
    free(pos);
    return ok;
}

static bool emit_paths_rec(eval_state_t *st, eval_env_t env, const cjq_ast_t *pred_ast,
                           cjq_val_t val, cjq_val_t prefix, uint32_t rec_depth, cjq_emit_fn emit,
                           void *udata) {
    if (CJQ_UNLIKELY(rec_depth > CJQ_PATH_REC_MAX_DEPTH)) {
        return raise_err(st, "maximum recursion depth exceeded");
    }
    cjq_arena_t *a = st->ctx->arena;
    if (prefix.u.arr->len > 0) {
        if (pred_ast == nullptr) {
            if (!emit(prefix, udata)) return false;
        } else {
            cjq_val_t res = cjq_null();
            if (!eval_collect(st, env, pred_ast, val, &res)) return false;
            for (uint32_t i = 0; i < res.u.arr->len; ++i) {
                if (cjq_val_truthy(res.u.arr->items[i])) {
                    if (!emit(prefix, udata)) return false;
                }
            }
        }
    }
    if (val.kind == CJQ_ARR) {
        for (uint32_t i = 0; i < val.u.arr->len; ++i) {
            cjq_val_t np = path_append_seg(a, prefix, cjq_int((int64_t)i));
            if (!emit_paths_rec(st, env, pred_ast, val.u.arr->items[i], np, rec_depth + 1u, emit,
                                udata)) {
                return false;
            }
        }
    } else if (val.kind == CJQ_OBJ) {
        for (uint32_t i = 0; i < val.u.obj->len; ++i) {
            const cjq_kv_t *kv = &val.u.obj->pairs[i];
            cjq_val_t np = path_append_seg(a, prefix, cjq_str_copy(a, kv->key, kv->key_len));
            if (!emit_paths_rec(st, env, pred_ast, kv->val, np, rec_depth + 1u, emit, udata)) {
                return false;
            }
        }
    }
    return true;
}

static bool emit_leaf_paths_rec(eval_state_t *st, cjq_val_t val, cjq_val_t prefix,
                                uint32_t rec_depth, cjq_emit_fn emit, void *udata) {
    if (CJQ_UNLIKELY(rec_depth > CJQ_PATH_REC_MAX_DEPTH)) {
        return raise_err(st, "maximum recursion depth exceeded");
    }
    cjq_arena_t *a = st->ctx->arena;
    if (val.kind == CJQ_ARR) {
        if (val.u.arr->len == 0 && prefix.u.arr->len > 0) {
            return true;
        }
        for (uint32_t i = 0; i < val.u.arr->len; ++i) {
            cjq_val_t np = path_append_seg(a, prefix, cjq_int((int64_t)i));
            if (!emit_leaf_paths_rec(st, val.u.arr->items[i], np, rec_depth + 1u, emit, udata)) {
                return false;
            }
        }
        return true;
    }
    if (val.kind == CJQ_OBJ) {
        for (uint32_t i = 0; i < val.u.obj->len; ++i) {
            const cjq_kv_t *kv = &val.u.obj->pairs[i];
            cjq_val_t np = path_append_seg(a, prefix, cjq_str_copy(a, kv->key, kv->key_len));
            if (!emit_leaf_paths_rec(st, kv->val, np, rec_depth + 1u, emit, udata)) return false;
        }
        return true;
    }
    if (prefix.u.arr->len > 0) {
        return emit(prefix, udata);
    }
    return true;
}

static bool compute_indices(eval_state_t *st, cjq_val_t hay, cjq_val_t needle, cjq_val_t *out_arr) {
    cjq_arena_t *a = st->ctx->arena;
    cjq_val_t res = cjq_arr_new(a, 4);

    if (hay.kind == CJQ_NULL) {
        *out_arr = res;
        return true;
    }
    if (hay.kind == CJQ_STR) {
        if (needle.kind != CJQ_STR) {
            return raise_err(st, "Cannot search string for %s", cjq_val_type_name(needle));
        }
        if (needle.u.str->len == 0) {
            *out_arr = res;
            return true;
        }
        const char *s = hay.u.str->ptr;
        size_t slen = hay.u.str->len;
        const char *sub = needle.u.str->ptr;
        size_t sublen = needle.u.str->len;
        size_t pos = 0;
        size_t cp_idx = 0;
        while (pos + sublen <= slen) {
            if (memcmp(s + pos, sub, sublen) == 0) {
                cjq_arr_push(a, res, cjq_int((int64_t)cp_idx));
            }
            (void)utf8_decode_one(s, slen, &pos);
            cp_idx++;
        }
        *out_arr = res;
        return true;
    }
    if (hay.kind == CJQ_ARR) {
        if (needle.kind == CJQ_ARR) {
            uint32_t nlen = needle.u.arr->len;
            if (nlen == 0) {
                *out_arr = res;
                return true;
            }
            for (uint32_t i = 0; i + nlen <= hay.u.arr->len; ++i) {
                bool match = true;
                for (uint32_t j = 0; j < nlen; ++j) {
                    if (!cjq_val_eq(hay.u.arr->items[i + j], needle.u.arr->items[j])) {
                        match = false;
                        break;
                    }
                }
                if (match) cjq_arr_push(a, res, cjq_int((int64_t)i));
            }
        } else {
            for (uint32_t i = 0; i < hay.u.arr->len; ++i) {
                if (cjq_val_eq(hay.u.arr->items[i], needle)) {
                    cjq_arr_push(a, res, cjq_int((int64_t)i));
                }
            }
        }
        *out_arr = res;
        return true;
    }
    return raise_err(st, "Cannot index/search %s", cjq_val_type_name(hay));
}

// Stream short-circuiting callback helpers for first/last/nth/limit/skip/isempty/any/all
typedef struct {
    bool found;
    cjq_val_t val;
} first_ctx_t;

static bool first_cb(cjq_val_t v, void *udata) {
    first_ctx_t *fc = (first_ctx_t *)udata;
    fc->found = true;
    fc->val = v;
    return false;
}

static bool last_cb(cjq_val_t v, void *udata) {
    first_ctx_t *fc = (first_ctx_t *)udata;
    fc->found = true;
    fc->val = v;
    return true;
}

typedef struct {
    int64_t target;
    int64_t cur;
    bool found;
    cjq_val_t val;
} nth_ctx_t;

static bool nth_cb(cjq_val_t v, void *udata) {
    nth_ctx_t *nc = (nth_ctx_t *)udata;
    if (nc->cur == nc->target) {
        nc->found = true;
        nc->val = v;
        return false;
    }
    nc->cur++;
    return true;
}

typedef struct {
    int64_t remaining;
    bool hit_limit;
    cjq_emit_fn emit;
    void *udata;
} limit_ctx_t;

static bool limit_cb(cjq_val_t v, void *udata) {
    limit_ctx_t *lc = (limit_ctx_t *)udata;
    if (lc->remaining <= 0) {
        lc->hit_limit = true;
        return false;
    }
    lc->remaining--;
    if (!lc->emit(v, lc->udata)) {
        return false;
    }
    if (lc->remaining == 0) {
        lc->hit_limit = true;
        return false;
    }
    return true;
}

typedef struct {
    int64_t to_skip;
    cjq_emit_fn emit;
    void *udata;
} skip_ctx_t;

static bool skip_cb(cjq_val_t v, void *udata) {
    skip_ctx_t *sc = (skip_ctx_t *)udata;
    if (sc->to_skip > 0) {
        sc->to_skip--;
        return true;
    }
    return sc->emit(v, sc->udata);
}

typedef struct {
    eval_state_t *st;
    eval_env_t env;
    const cjq_ast_t *cond_ast;
    bool is_all;
    bool result;
    bool decided;
} any_all_ctx_t;

static bool any_all_cond_cb(cjq_val_t cv, void *udata) {
    any_all_ctx_t *ac = (any_all_ctx_t *)udata;
    bool t = cjq_val_truthy(cv);
    if (!ac->is_all && t) {
        ac->result = true;
        ac->decided = true;
        return false;
    }
    if (ac->is_all && !t) {
        ac->result = false;
        ac->decided = true;
        return false;
    }
    return true;
}

static bool any_all_gen_cb(cjq_val_t v, void *udata) {
    any_all_ctx_t *ac = (any_all_ctx_t *)udata;
    bool ok = eval_node(ac->st, ac->env, ac->cond_ast, v, any_all_cond_cb, ac);
    if (ac->decided) return false;
    return ok;
}

typedef struct {
    eval_state_t *st;
    cjq_val_t orig_input;
    cjq_emit_fn emit;
    void *udata;
} select_ctx_t;

static bool select_cb(cjq_val_t cv, void *udata) {
    select_ctx_t *sc = (select_ctx_t *)udata;
    if (cjq_val_truthy(cv)) {
        return sc->emit(sc->orig_input, sc->udata);
    }
    return true;
}

// ============================================================================
// User-defined Function Invocation (with recursive $var param binding)
// ============================================================================

typedef struct {
    eval_state_t *st;
    eval_env_t caller_env;
    const cjq_fn_bind_t *fn;
    cjq_ast_t *const *args;
    cjq_val_t input;
    cjq_emit_fn emit;
    void *udata;
} fn_call_ctx_t;

static bool bind_fn_params_rec(const fn_call_ctx_t *fc, eval_env_t body_env, uint32_t idx);

typedef struct {
    const fn_call_ctx_t *fc;
    eval_env_t body_env;
    uint32_t idx;
} fn_var_param_ctx_t;

static bool fn_var_param_cb(cjq_val_t v, void *udata) {
    fn_var_param_ctx_t *vc = (fn_var_param_ctx_t *)udata;
    const cjq_param_t *prm = &vc->fc->fn->params[vc->idx];
    cjq_var_bind_t vb = {
        .name = prm->name, .len = prm->len, .val = v, .prev = vc->body_env.vars};
    eval_env_t nenv = {.vars = &vb, .fns = vc->body_env.fns};
    return bind_fn_params_rec(vc->fc, nenv, vc->idx + 1);
}

static bool bind_fn_params_rec(const fn_call_ctx_t *fc, eval_env_t body_env, uint32_t idx) {
    if (idx >= fc->fn->param_count) {
        return eval_node(fc->st, body_env, fc->fn->body, fc->input, fc->emit, fc->udata);
    }
    const cjq_param_t *prm = &fc->fn->params[idx];
    if (prm->is_var) {
        fn_var_param_ctx_t vc = {.fc = fc, .body_env = body_env, .idx = idx};
        return eval_node(fc->st, fc->caller_env, fc->args[idx], fc->input, fn_var_param_cb, &vc);
    }
    cjq_closure_t clos = {
        .ast = fc->args[idx], .vars = fc->caller_env.vars, .fns = fc->caller_env.fns};
    cjq_fn_bind_t fb = {
        .name = prm->name,
        .name_len = prm->len,
        .params = nullptr,
        .param_count = 0,
        .body = nullptr,
        .filter_arg = &clos,
        .captured_vars = nullptr,
        .captured_fns = nullptr,
        .prev = body_env.fns,
    };
    eval_env_t nenv = {.vars = body_env.vars, .fns = &fb};
    return bind_fn_params_rec(fc, nenv, idx + 1);
}

// ============================================================================
// Built-in Function Dispatch
// ============================================================================

static bool name_eq(const char *s, uint32_t len, const char *lit) {
    size_t n = strlen(lit);
    return len == n && memcmp(s, lit, n) == 0;
}

static bool is_leap_year64(int64_t y) {
    return (y % 4 == 0) && ((y % 100 != 0) || (y % 400 == 0));
}

// Howard Hinnant's exact civil-to-days (days since 1970-01-01), works for any 64-bit year
static int64_t cjq_days_from_civil(int64_t y, int m, int d) {
    y -= (m <= 2) ? 1 : 0;
    int64_t era = (y >= 0 ? y : y - 399) / 400;
    uint64_t yoe = (uint64_t)(y - era * 400);                                     // [0, 399]
    uint64_t doy = (153ULL * (uint64_t)(m + (m > 2 ? -3 : 9)) + 2ULL) / 5ULL + (uint64_t)d - 1ULL;
    uint64_t doe = yoe * 365ULL + yoe / 4ULL - yoe / 100ULL + doy;                // [0, 146096]
    return era * 146097LL + (int64_t)doe - 719468LL;
}

static void cjq_civil_from_days(int64_t z, int64_t *out_y, int *out_m, int *out_d, int *out_wday,
                                int *out_yday) {
    int64_t zz = z + 719468LL;
    int64_t era = (zz >= 0 ? zz : zz - 146096LL) / 146097LL;
    uint64_t doe = (uint64_t)(zz - era * 146097LL);
    uint64_t yoe = (doe - doe / 1460ULL + doe / 36524ULL - doe / 146096ULL) / 365ULL;
    int64_t y = (int64_t)yoe + era * 400LL;
    uint64_t doy = doe - (365ULL * yoe + yoe / 4ULL - yoe / 100ULL);
    uint64_t mp = (5ULL * doy + 2ULL) / 153ULL;
    int d = (int)(doy - (153ULL * mp + 2ULL) / 5ULL + 1ULL);
    int m = (int)(mp < 10ULL ? mp + 3ULL : mp - 9ULL);
    y += (m <= 2) ? 1 : 0;

    int wday = (int)((z + 4LL) % 7LL);
    if (wday < 0) wday += 7;
    int yday = (int)(z - cjq_days_from_civil(y, 1, 1));

    *out_y = y;
    *out_m = m;
    *out_d = d;
    *out_wday = wday;
    *out_yday = yday;
}

static int iso_weeks_in_year(int64_t y) {
    int64_t jan1 = cjq_days_from_civil(y, 1, 1);
    int w = (int)((jan1 + 4LL) % 7LL);
    if (w < 0) w += 7;
    // ISO year has 53 weeks if Jan 1 is Thursday (4), or Wednesday (3) in a leap year
    if (w == 4 || (w == 3 && is_leap_year64(y))) return 53;
    return 52;
}

static int days_in_month64(int64_t y, int m) {
    static const int k_dim[12] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    if (m == 2 && is_leap_year64(y)) return 29;
    return (m >= 1 && m <= 12) ? k_dim[m - 1] : 0;
}

typedef struct {
    int64_t year;
    int mon;  // 0..11
    int mday; // 1..31
    int hour; // 0..23
    int min;  // 0..59
    int sec;  // 0..59
    double frac;
    int wday; // 0..6 (Sun=0)
    int yday; // 0..365
} cjq_dt_t;

// Check that epoch timestamp fits comfortably in civil/struct tm range
static bool cjq_epoch_in_range(double d) {
    // INT32_MAX years ~ 6.77e16 seconds; reject >= 2^55 (~3.6e16) or non-finite
    return isfinite(d) && d >= -67768040609740800.0 && d < 67768036191676800.0;
}

static bool cjq_epoch_to_dt(double d, bool is_local, cjq_dt_t *dt) {
    if (!cjq_epoch_in_range(d)) return false;
    double fl = floor(d);
    double frac = d - fl;
    if (frac >= 1.0) {
        fl += 1.0;
        frac = 0.0;
    } else if (frac < 0.0) {
        frac = 0.0;
    }
    int64_t t = (int64_t)fl;
    if (is_local) {
        time_t tt = (time_t)t;
        if ((int64_t)tt != t) return false;
        struct tm ltm;
        if (localtime_r(&tt, &ltm) == nullptr) return false;
        dt->year = (int64_t)ltm.tm_year + 1900LL;
        dt->mon = ltm.tm_mon;
        dt->mday = ltm.tm_mday;
        dt->hour = ltm.tm_hour;
        dt->min = ltm.tm_min;
        dt->sec = ltm.tm_sec;
        dt->frac = frac;
        dt->wday = ltm.tm_wday;
        dt->yday = ltm.tm_yday;
        return true;
    }
    int64_t days = (t >= 0) ? (t / 86400LL) : ((t - 86399LL) / 86400LL);
    int64_t rem = t - days * 86400LL;
    int m = 1, day = 1, wday = 0, yday = 0;
    cjq_civil_from_days(days, &dt->year, &m, &day, &wday, &yday);
    dt->mon = m - 1;
    dt->mday = day;
    dt->hour = (int)(rem / 3600LL);
    dt->min = (int)((rem % 3600LL) / 60LL);
    dt->sec = (int)(rem % 60LL);
    dt->frac = frac;
    dt->wday = wday;
    dt->yday = yday;
    return true;
}

static cjq_val_t cjq_dt_to_val(cjq_arena_t *a, const cjq_dt_t *dt) {
    cjq_val_t arr = cjq_arr_new(a, 8);
    cjq_arr_push(a, arr, cjq_int(dt->year));
    cjq_arr_push(a, arr, cjq_int(dt->mon));
    cjq_arr_push(a, arr, cjq_int(dt->mday));
    cjq_arr_push(a, arr, cjq_int(dt->hour));
    cjq_arr_push(a, arr, cjq_int(dt->min));
    if (dt->frac == 0.0) {
        cjq_arr_push(a, arr, cjq_int(dt->sec));
    } else {
        cjq_arr_push(a, arr, cjq_num(a, (double)dt->sec + dt->frac));
    }
    cjq_arr_push(a, arr, cjq_int(dt->wday));
    cjq_arr_push(a, arr, cjq_int(dt->yday));
    return arr;
}

// Parse jq datetime array [Y, M, D, H, Min, S, wday, yday] (1..8 elements) and normalize carries
static bool cjq_parse_dt_arr(cjq_val_t v, cjq_dt_t *out_dt, double *out_epoch,
                             bool *out_epoch_exact_int, int64_t *out_epoch_i64) {
    if (v.kind != CJQ_ARR || v.u.arr->len == 0 || v.u.arr->len > 8) {
        return false;
    }
    double f[8] = {0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    for (uint32_t i = 0; i < v.u.arr->len; ++i) {
        cjq_val_t el = v.u.arr->items[i];
        if (!cjq_val_is_num(el)) return false;
        double d = cjq_val_as_double(el);
        if (!isfinite(d)) return false;
        f[i] = d;
    }
    // Year must fit in signed 32-bit int (matches jq #3731)
    if (f[0] < (double)INT_MIN || f[0] > (double)INT_MAX) {
        return false;
    }
    int64_t y = (int64_t)trunc(f[0]);
    double m_d = trunc(f[1]);
    double d_d = trunc(f[2]);
    double h_d = trunc(f[3]);
    double mi_d = trunc(f[4]);
    double s_floor = floor(f[5]);
    double s_frac = f[5] - s_floor;
    if (fabs(m_d) > 1e15 || fabs(d_d) > 1e15 || fabs(h_d) > 1e15 || fabs(mi_d) > 1e15 ||
        fabs(s_floor) > 1e15) {
        return false;
    }
    int64_t m = (int64_t)m_d;
    int64_t y_carry = (m >= 0) ? (m / 12LL) : ((m - 11LL) / 12LL);
    if (ckd_add(&y, y, y_carry) || y < -250000000000LL || y > 250000000000LL) {
        return false;
    }
    int mon = (int)(m - y_carry * 12LL); // 0..11

    int64_t h_sec = 0;
    int64_t mi_sec = 0;
    int64_t total_sec = 0;
    if (ckd_mul(&h_sec, (int64_t)h_d, 3600LL) || ckd_mul(&mi_sec, (int64_t)mi_d, 60LL) ||
        ckd_add(&total_sec, h_sec, mi_sec) || ckd_add(&total_sec, total_sec, (int64_t)s_floor)) {
        return false;
    }
    int64_t extra_days =
        (total_sec >= 0) ? (total_sec / 86400LL) : ((total_sec - 86399LL) / 86400LL);
    int64_t rem_sec = total_sec - extra_days * 86400LL;

    int64_t days = cjq_days_from_civil(y, mon + 1, 1);
    int64_t d_off = 0;
    if (ckd_sub(&d_off, (int64_t)d_d, 1LL) || ckd_add(&days, days, d_off) ||
        ckd_add(&days, days, extra_days)) {
        return false;
    }
    int64_t epoch_sec = 0;
    if (ckd_mul(&epoch_sec, days, 86400LL) || ckd_add(&epoch_sec, epoch_sec, rem_sec)) {
        return false;
    }
    if (!cjq_epoch_in_range((double)epoch_sec)) {
        return false;
    }

    int64_t norm_year = 0;
    int cm = 1, cd = 1, cw = 0, cy = 0;
    cjq_civil_from_days(days, &norm_year, &cm, &cd, &cw, &cy);
    if (norm_year < (int64_t)INT_MIN + 1900LL || norm_year > (int64_t)INT_MAX) {
        return false;
    }
    if (out_dt != nullptr) {
        out_dt->year = norm_year;
        out_dt->mon = cm - 1;
        out_dt->mday = cd;
        out_dt->hour = (int)(rem_sec / 3600LL);
        out_dt->min = (int)((rem_sec % 3600LL) / 60LL);
        out_dt->sec = (int)(rem_sec % 60LL);
        out_dt->frac = s_frac;
        out_dt->wday = cw;
        out_dt->yday = cy;
    }
    if (out_epoch != nullptr) {
        *out_epoch = (double)epoch_sec + s_frac;
    }
    if (out_epoch_exact_int != nullptr) {
        *out_epoch_exact_int = (s_frac == 0.0);
    }
    if (out_epoch_i64 != nullptr) {
        *out_epoch_i64 = epoch_sec;
    }
    return true;
}

static bool parse_digits_n(const char *s, size_t slen, size_t *pos, size_t n, int64_t *out) {
    if (*pos + n > slen) return false;
    int64_t v = 0;
    for (size_t i = 0; i < n; ++i) {
        unsigned char c = (unsigned char)s[*pos + i];
        if (c < '0' || c > '9') return false;
        v = v * 10 + (c - '0');
    }
    *pos += n;
    *out = v;
    return true;
}

// Full ISO 8601 datetime parser matching jq's fromdateiso8601
static bool cjq_parse_iso8601(const char *s, size_t slen, double *out_epoch, bool *out_is_int,
                              int64_t *out_i64) {
    if (slen < 7) return false;
    size_t pos = 0;
    int64_t year = 0;
    if (s[pos] == '+' || s[pos] == '-') {
        int sign = (s[pos] == '-') ? -1 : 1;
        pos++;
        // Expanded years carry a sign and EXACTLY 6 digits
        if (!parse_digits_n(s, slen, &pos, 6, &year)) return false;
        year *= sign;
    } else {
        if (!parse_digits_n(s, slen, &pos, 4, &year)) return false;
    }

    if (pos >= slen) return false;
    bool extended = false;
    if (s[pos] == '-') {
        extended = true;
        pos++;
    }

    int64_t days = 0;
    if (pos < slen && (s[pos] == 'W' || s[pos] == 'w')) {
        // ISO Week date: YYYY-Www-D or YYYYWwwD
        pos++;
        int64_t week = 0, dow = 0;
        if (!parse_digits_n(s, slen, &pos, 2, &week)) return false;
        if (extended) {
            if (pos >= slen || s[pos] != '-') return false;
            pos++;
        }
        if (!parse_digits_n(s, slen, &pos, 1, &dow)) return false;
        if (week < 1 || week > iso_weeks_in_year(year) || dow < 1 || dow > 7) return false;
        int64_t jan4 = cjq_days_from_civil(year, 1, 4);
        int jan4_w = (int)((jan4 + 4LL) % 7LL);
        if (jan4_w < 0) jan4_w += 7;
        int jan4_iso = (jan4_w == 0) ? 7 : jan4_w; // Mon=1..Sun=7
        int64_t week1_mon = jan4 - (jan4_iso - 1);
        days = week1_mon + (week - 1) * 7LL + (dow - 1);
    } else {
        // Count consecutive digits to distinguish ordinal (3) vs calendar (2+2 or 4)
        size_t dstart = pos;
        while (pos < slen && s[pos] >= '0' && s[pos] <= '9') pos++;
        size_t dlen = pos - dstart;
        pos = dstart;
        if (dlen == 3) {
            // Ordinal date: YYYY-DDD or YYYYDDD
            int64_t ord = 0;
            if (!parse_digits_n(s, slen, &pos, 3, &ord)) return false;
            int max_ord = is_leap_year64(year) ? 366 : 365;
            if (ord < 1 || ord > max_ord) return false;
            days = cjq_days_from_civil(year, 1, 1) + (ord - 1);
        } else if (extended && dlen == 2) {
            int64_t mon = 0, mday = 0;
            if (!parse_digits_n(s, slen, &pos, 2, &mon)) return false;
            if (pos >= slen || s[pos] != '-') return false;
            pos++;
            if (!parse_digits_n(s, slen, &pos, 2, &mday)) return false;
            if (mon < 1 || mon > 12 || mday < 1 || mday > days_in_month64(year, (int)mon)) {
                return false;
            }
            days = cjq_days_from_civil(year, (int)mon, (int)mday);
        } else if (!extended && dlen == 4) {
            int64_t mon = 0, mday = 0;
            if (!parse_digits_n(s, slen, &pos, 2, &mon)) return false;
            if (!parse_digits_n(s, slen, &pos, 2, &mday)) return false;
            if (mon < 1 || mon > 12 || mday < 1 || mday > days_in_month64(year, (int)mon)) {
                return false;
            }
            days = cjq_days_from_civil(year, (int)mon, (int)mday);
        } else {
            return false;
        }
    }

    // Bare date (midnight UTC, no timezone allowed)
    if (pos == slen) {
        int64_t epoch_sec = days * 86400LL;
        *out_epoch = (double)epoch_sec;
        *out_is_int = true;
        *out_i64 = epoch_sec;
        return true;
    }

    // Must have date/time separator 'T', 't', or ' '
    if (s[pos] != 'T' && s[pos] != 't' && s[pos] != ' ') return false;
    pos++;
    if (pos >= slen) return false;

    int64_t hour = 0, minute = 0, second = 0;
    bool has_min = false, has_sec = false;
    if (!parse_digits_n(s, slen, &pos, 2, &hour)) return false;
    if (hour < 0 || hour > 24) return false;

    if (pos < slen && ((extended && s[pos] == ':') || (!extended && s[pos] >= '0' && s[pos] <= '9'))) {
        if (extended) pos++;
        if (!parse_digits_n(s, slen, &pos, 2, &minute)) return false;
        if (minute < 0 || minute > 59) return false;
        has_min = true;

        if (pos < slen &&
            ((extended && s[pos] == ':') || (!extended && s[pos] >= '0' && s[pos] <= '9'))) {
            if (extended) pos++;
            if (!parse_digits_n(s, slen, &pos, 2, &second)) return false;
            if (second < 0 || second > 60) return false;
            has_sec = true;
        }
    }

    // Optional fractional part on the lowest time component present
    double frac_val = 0.0;
    if (pos < slen && (s[pos] == '.' || s[pos] == ',')) {
        pos++;
        if (pos >= slen || s[pos] < '0' || s[pos] > '9') return false;
        double scale = 0.1;
        while (pos < slen && s[pos] >= '0' && s[pos] <= '9') {
            frac_val += (double)(s[pos] - '0') * scale;
            scale *= 0.1;
            pos++;
        }
    }

    // Validate 24:00:00 (must be exact midnight)
    if (hour == 24) {
        if (minute != 0 || second != 0 || frac_val != 0.0) return false;
        days += 1;
        hour = 0;
    }
    // Drop leap second (clamp 60 -> 59)
    if (second == 60) {
        second = 59;
    }

    // Convert fractional part according to lowest component present
    double frac_secs = 0.0;
    if (frac_val != 0.0) {
        if (has_sec) frac_secs = frac_val;
        else if (has_min) frac_secs = frac_val * 60.0;
        else frac_secs = frac_val * 3600.0;
    }

    // Optional timezone designator
    int64_t tz_off_sec = 0;
    if (pos < slen) {
        if (s[pos] == 'Z' || s[pos] == 'z') {
            pos++;
        } else if (s[pos] == '+' || s[pos] == '-') {
            int tz_sign = (s[pos] == '-') ? -1 : 1;
            pos++;
            int64_t tz_h = 0, tz_m = 0;
            if (!parse_digits_n(s, slen, &pos, 2, &tz_h)) return false;
            if (tz_h < 0 || tz_h > 23) return false;
            if (pos < slen) {
                if (s[pos] == ':') {
                    pos++;
                    if (!parse_digits_n(s, slen, &pos, 2, &tz_m)) return false;
                } else {
                    if (!parse_digits_n(s, slen, &pos, 2, &tz_m)) return false;
                }
                if (tz_m < 0 || tz_m > 59) return false;
            }
            tz_off_sec = tz_sign * (tz_h * 3600LL + tz_m * 60LL);
        } else {
            return false;
        }
    }

    if (pos != slen) return false;

    int64_t base_sec = days * 86400LL + hour * 3600LL + minute * 60LL + second - tz_off_sec;
    double fl_frac = floor(frac_secs);
    double rem_frac = frac_secs - fl_frac;
    base_sec += (int64_t)fl_frac;

    *out_epoch = (double)base_sec + rem_frac;
    *out_is_int = (rem_frac == 0.0);
    *out_i64 = base_sec;
    return true;
}

static bool cjq_do_strftime(eval_state_t *st, eval_env_t env, cjq_val_t input,
                            const cjq_ast_t *fmt_ast, bool is_local, cjq_emit_fn emit,
                            void *udata) {
    const char *fn_name = is_local ? "strflocaltime/1" : "strftime/1";
    cjq_arena_t *a = st->ctx->arena;

    cjq_val_t fmts = cjq_null();
    if (!eval_collect(st, env, fmt_ast, input, &fmts)) return false;
    if (fmts.u.arr->len == 0) return true;

    // Validate format arguments first (matches oss-fuzz #67403 test)
    for (uint32_t i = 0; i < fmts.u.arr->len; ++i) {
        if (fmts.u.arr->items[i].kind != CJQ_STR) {
            return raise_err(st, "%s requires a string format", fn_name);
        }
    }

    cjq_dt_t dt = {0};
    if (cjq_val_is_num(input)) {
        if (!cjq_epoch_to_dt(cjq_val_as_double(input), is_local, &dt)) {
            return raise_err(st, "error converting number of seconds since epoch to datetime");
        }
    } else if (input.kind == CJQ_ARR) {
        if (!cjq_parse_dt_arr(input, &dt, nullptr, nullptr, nullptr)) {
            return raise_err(st, "%s requires parsed datetime inputs", fn_name);
        }
    } else {
        return raise_err(st, "%s requires parsed datetime inputs", fn_name);
    }

    if (dt.year - 1900LL < (int64_t)INT_MIN || dt.year - 1900LL > (int64_t)INT_MAX) {
        return raise_err(st, "%s requires parsed datetime inputs", fn_name);
    }
    struct tm tm_val;
    memset(&tm_val, 0, sizeof(tm_val));
    tm_val.tm_year = (int)(dt.year - 1900LL);
    tm_val.tm_mon = dt.mon;
    tm_val.tm_mday = dt.mday;
    tm_val.tm_hour = dt.hour;
    tm_val.tm_min = dt.min;
    tm_val.tm_sec = dt.sec;
    tm_val.tm_wday = dt.wday;
    tm_val.tm_yday = dt.yday;
    tm_val.tm_isdst = is_local ? -1 : 0;

    for (uint32_t i = 0; i < fmts.u.arr->len; ++i) {
        cjq_val_t fv = fmts.u.arr->items[i];
        size_t flen = fv.u.str->len;
        if (flen == 0) {
            if (!emit(cjq_str_view(a, "", 0), udata)) return false;
            continue;
        }
        char *fcopy = (char *)malloc(flen + 1);
        if (fcopy == nullptr) return raise_err(st, "out of memory");
        memcpy(fcopy, fv.u.str->ptr, flen);
        fcopy[flen] = '\0';

        // Match jq's strftime buffer limit (flen + 100) so "%c"*10 triggers "result too long"
        size_t buf_cap = flen + 100;
        char *outbuf = (char *)malloc(buf_cap);
        if (outbuf == nullptr) {
            free(fcopy);
            return raise_err(st, "out of memory");
        }
        size_t n = strftime(outbuf, buf_cap, fcopy, &tm_val);
        free(fcopy);
        if (n == 0) {
            free(outbuf);
            return raise_err(st, "%s: result too long", fn_name);
        }
        cjq_val_t sv = cjq_str_copy(a, outbuf, n);
        free(outbuf);
        if (!emit(sv, udata)) return false;
    }
    return true;
}

// Sorted list of built-in function names/arities for `builtins/0` (no leading '_')
static const char *const k_cjq_builtins[] = {
    "IN/1", "IN/2", "INDEX/1", "INDEX/2", "JOIN/2", "JOIN/3", "JOIN/4",
    "abs/0", "acos/0", "acosh/0", "add/0", "all/0", "all/1", "all/2",
    "any/0", "any/1", "any/2", "arrays/0", "ascii_downcase/0", "ascii_upcase/0",
    "asin/0", "asinh/0", "atan/0", "atan2/2", "atanh/0", "booleans/0",
    "bsearch/1", "builtins/0", "capture/1", "capture/2", "cbrt/0", "ceil/0",
    "combinations/0", "combinations/1", "contains/1", "copysign/2", "cos/0",
    "cosh/0", "debug/0", "debug/1", "del/1", "delpaths/1", "empty/0",
    "endswith/1", "env/0", "error/0", "error/1", "exp/0", "exp10/0", "exp2/0",
    "explode/0", "expm1/0", "fabs/0", "fdim/2", "finites/0", "first/0", "first/1",
    "flatten/0", "flatten/1", "floor/0", "fma/3", "fmax/2", "fmin/2", "fmod/2",
    "format/1", "from_entries/0", "fromdate/0", "fromdateiso8601/0", "fromjson/0",
    "getpath/1", "gmtime/0", "group_by/1", "gsub/2", "gsub/3", "halt/0",
    "halt_error/0", "halt_error/1", "has/1", "have_decnum/0",
    "have_literal_numbers/0", "hypot/2", "implode/0", "in/1", "index/1",
    "indices/1", "infinite/0", "input/0", "inputs/0", "inside/1", "isempty/1",
    "isfinite/0", "isinfinite/0", "isnan/0", "isnormal/0", "iterables/0",
    "join/1", "keys/0", "keys_unsorted/0", "last/0", "last/1", "leaf_paths/0",
    "length/0", "limit/2", "localtime/0", "log/0", "log10/0", "log1p/0", "log2/0",
    "ltrim/0", "ltrimstr/1", "map/1", "map_values/1", "match/1", "match/2",
    "max/0", "max_by/1", "min/0", "min_by/1", "mktime/0", "nan/0", "normals/0",
    "not/0", "now/0", "nth/1", "nth/2", "nulls/0", "numbers/0", "objects/0",
    "path/1", "paths/0", "paths/1", "pick/1", "pow/2", "range/1", "range/2",
    "range/3", "recurse/0", "recurse/1", "recurse/2", "remainder/2", "repeat/1",
    "reverse/0", "rindex/1", "round/0", "rtrim/0", "rtrimstr/1", "scalars/0",
    "scalars_or_empty/0", "scan/1", "scan/2", "select/1", "setpath/2", "sin/0",
    "sinh/0", "skip/2", "sort/0", "sort_by/1", "split/1", "split/2", "splits/1",
    "splits/2", "sqrt/0", "startswith/1", "stderr/0", "strflocaltime/1",
    "strftime/1", "strings/0", "strptime/1", "sub/2", "sub/3", "tan/0", "tanh/0",
    "test/1", "test/2", "to_entries/0", "toboolean/0", "todate/0",
    "todateiso8601/0", "tojson/0", "tonumber/0", "tostring/0", "transpose/0",
    "trim/0", "trimstr/1", "trunc/0", "type/0", "unique/0", "unique_by/1",
    "until/2", "utf8bytelength/0", "values/0", "walk/1", "while/2",
    "with_entries/1",
};

typedef struct {
    cjq_val_t target;
    bool found;
} in_search_ctx_t;

static bool in_search_cb(cjq_val_t v, void *udata) {
    in_search_ctx_t *ic = (in_search_ctx_t *)udata;
    if (cjq_val_eq(ic->target, v)) {
        ic->found = true;
        return false; // short-circuit!
    }
    return true;
}

typedef struct {
    eval_state_t *st;
    eval_env_t env;
    const cjq_ast_t *s_ast;
    cjq_val_t orig_input;
    bool found;
} in2_ctx_t;

static bool in2_src_cb(cjq_val_t s_val, void *udata) {
    in2_ctx_t *c = (in2_ctx_t *)udata;
    in_search_ctx_t ic = {.target = s_val, .found = false};
    (void)eval_node(c->st, c->env, c->s_ast, c->orig_input, in_search_cb, &ic);
    if (st_aborted(c->st)) return false;
    if (ic.found) {
        c->found = true;
        return false;
    }
    return true;
}

typedef struct {
    eval_state_t *st;
    eval_env_t env;
    const cjq_ast_t *idx_ast;
    cjq_val_t dict;
} index_stream_ctx_t;

static bool index_stream_cb(cjq_val_t row, void *udata) {
    index_stream_ctx_t *ic = (index_stream_ctx_t *)udata;
    cjq_val_t keys = cjq_null();
    if (!eval_collect(ic->st, ic->env, ic->idx_ast, row, &keys)) return false;
    cjq_arena_t *a = ic->st->ctx->arena;
    for (uint32_t i = 0; i < keys.u.arr->len; ++i) {
        cjq_buf_t kb;
        cjq_buf_init(&kb);
        val_to_text_buf(&kb, keys.u.arr->items[i]);
        char *kc = cjq_arena_strndup(a, kb.data != nullptr ? kb.data : "", kb.len);
        if (CJQ_UNLIKELY(kc == nullptr)) {
            cjq_buf_destroy(&kb);
            return raise_err(ic->st, "out of memory");
        }
        if (!cjq_obj_set(a, ic->dict, kc, kb.len, row)) {
            cjq_buf_destroy(&kb);
            return raise_err(ic->st, "out of memory");
        }
        cjq_buf_destroy(&kb);
    }
    return true;
}

static bool parse_jq_tonumber_str(cjq_arena_t *a, const char *s, size_t len, cjq_val_t *out) {
    if (len == 0) return false;
    // Reject embedded NUL or leading/trailing whitespace
    for (size_t i = 0; i < len; ++i) {
        if (s[i] == '\0') return false;
    }
    if (s[0] == ' ' || s[0] == '\t' || s[0] == '\r' || s[0] == '\n') return false;
    if (s[len - 1] == ' ' || s[len - 1] == '\t' || s[len - 1] == '\r' || s[len - 1] == '\n') {
        return false;
    }
    // Strip optional leading '+' for jq compatibility (e.g. "+5.43")
    const char *p = s;
    size_t rem = len;
    if (p[0] == '+') {
        p++;
        rem--;
        if (rem == 0 || p[0] == '+' || p[0] == '-' || p[0] == ' ' || p[0] == '\t') return false;
    }
    // Normalize jq-accepted number spellings: leading zeros ("01"), leading dot (".5"),
    // and trailing dot ("1.") so strict JSON parser accepts them.
    bool neg = false;
    if (rem > 0 && p[0] == '-') {
        neg = true;
        p++;
        rem--;
        if (rem == 0) return false;
    }
    while (rem > 1 && p[0] == '0' && p[1] >= '0' && p[1] <= '9') {
        p++;
        rem--;
    }
    bool need_lead_zero = (rem > 0 && p[0] == '.');
    bool strip_trail_dot = (rem > 1 && p[rem - 1] == '.');
    size_t body_len = strip_trail_dot ? (rem - 1) : rem;
    const char *parse_s = p;
    size_t parse_len = body_len;
    if (neg || need_lead_zero || strip_trail_dot) {
        size_t alloc_len = (neg ? 1u : 0u) + (need_lead_zero ? 1u : 0u) + body_len;
        char *dst = (char *)cjq_arena_alloc(a, alloc_len + 1);
        if (dst == nullptr) return false;
        size_t pos = 0;
        if (neg) dst[pos++] = '-';
        if (need_lead_zero) dst[pos++] = '0';
        memcpy(dst + pos, p, body_len);
        pos += body_len;
        dst[pos] = '\0';
        parse_s = dst;
        parse_len = pos;
    }
    const char *cur = parse_s;
    const char *end = parse_s + parse_len;
    char eb[64] = {0};
    bool ok = (cjq_json_parse_one(a, &cur, end, out, eb, sizeof(eb)) == CJQ_PARSE_OK) &&
              cjq_val_is_num(*out) && cur == end;
    return ok;
}

static bool entry_get_key_val(cjq_val_t el, cjq_val_t *out_k, cjq_val_t *out_v) {
    cjq_val_t kv = cjq_null();
    if (!cjq_obj_get(el, "key", 3, &kv) || !cjq_val_truthy(kv)) {
        if (!cjq_obj_get(el, "Key", 3, &kv) || !cjq_val_truthy(kv)) {
            if (!cjq_obj_get(el, "name", 4, &kv) || !cjq_val_truthy(kv)) {
                if (!cjq_obj_get(el, "Name", 4, &kv)) {
                    kv = cjq_null();
                }
            }
        }
    }
    *out_k = kv;
    cjq_val_t vv = cjq_null();
    if (!cjq_obj_get(el, "value", 5, &vv)) {
        (void)cjq_obj_get(el, "Value", 5, &vv);
    }
    *out_v = vv;
    return kv.kind == CJQ_STR;
}

typedef struct {
    eval_state_t *st;
    cjq_val_t input;
    int mode; // 0=sw, 1=ew, 2=lt, 3=rt, 4=tr
    cjq_emit_fn emit;
    void *udata;
} str_pred_cb_ctx_t;

static bool str_pred_cb(cjq_val_t p, void *udata) {
    str_pred_cb_ctx_t *sc = (str_pred_cb_ctx_t *)udata;
    cjq_arena_t *a = sc->st->ctx->arena;
    cjq_val_t input = sc->input;
    if (input.kind != CJQ_STR || p.kind != CJQ_STR) {
        if (sc->mode == 0 || sc->mode == 2 || sc->mode == 4) {
            return raise_err(sc->st, "startswith() requires string inputs");
        }
        return raise_err(sc->st, "endswith() requires string inputs");
    }
    const char *s = input.u.str->ptr;
    size_t slen = input.u.str->len;
    const char *pat = p.u.str->ptr;
    size_t plen = p.u.str->len;
    if (sc->mode == 0) {
        return sc->emit(cjq_bool(plen <= slen && memcmp(s, pat, plen) == 0), sc->udata);
    }
    if (sc->mode == 1) {
        return sc->emit(cjq_bool(plen <= slen && memcmp(s + slen - plen, pat, plen) == 0),
                        sc->udata);
    }
    if (sc->mode == 2) {
        if (plen <= slen && memcmp(s, pat, plen) == 0) {
            return sc->emit(cjq_str_copy(a, s + plen, slen - plen), sc->udata);
        }
        return sc->emit(input, sc->udata);
    }
    if (sc->mode == 3) {
        if (plen <= slen && memcmp(s + slen - plen, pat, plen) == 0) {
            return sc->emit(cjq_str_copy(a, s, slen - plen), sc->udata);
        }
        return sc->emit(input, sc->udata);
    }
    const char *cs = s;
    size_t clen = slen;
    if (plen > 0 && plen <= clen && memcmp(cs, pat, plen) == 0) {
        cs += plen;
        clen -= plen;
    }
    if (plen > 0 && plen <= clen && memcmp(cs + clen - plen, pat, plen) == 0) {
        clen -= plen;
    }
    return sc->emit(cjq_str_copy(a, cs, clen), sc->udata);
}

typedef struct {
    eval_state_t *st;
    eval_env_t env;
    const cjq_ast_t *expr_ast;
    cjq_val_t input;
    cjq_emit_fn emit;
    void *udata;
} skip_count_ctx_t;

static bool skip_count_cb(cjq_val_t nv, void *udata) {
    skip_count_ctx_t *sc = (skip_count_ctx_t *)udata;
    int64_t nskip = 0;
    if (nv.kind == CJQ_INT) {
        nskip = nv.u.i64;
    } else if (nv.kind == CJQ_NUM) {
        double d = nv.u.num->d;
        if (isnan(d) || d < 0.0) {
            return raise_err(sc->st, "skip doesn't support negative count");
        }
        if (isinf(d) || d >= (double)INT64_MAX) {
            // skip(infinite; expr): evaluate expr for side-effects? jq drains until count==0
            nskip = INT64_MAX;
        } else {
            nskip = (int64_t)trunc(d);
        }
    } else {
        // Check if expr is empty or non-number: jq evaluates `if $n < 0 then error ...`
        if (nv.kind == CJQ_NULL || nv.kind == CJQ_FALSE || nv.kind == CJQ_TRUE) {
            return raise_err(sc->st, "skip doesn't support negative count");
        }
        // For string/array/object: jq only errors on `$n - 1` when expr produces a value!
        cjq_val_t probe = cjq_null();
        if (!eval_collect(sc->st, sc->env, sc->expr_ast, sc->input, &probe)) return false;
        if (probe.u.arr->len == 0) return true;
        char t1[64];
        fmt_type_val(nv, t1, sizeof(t1));
        return raise_err(sc->st, "%s and number (1) cannot be subtracted", t1);
    }
    if (nskip < 0) return raise_err(sc->st, "skip doesn't support negative count");
    skip_ctx_t inner = {.to_skip = nskip, .emit = sc->emit, .udata = sc->udata};
    return eval_node(sc->st, sc->env, sc->expr_ast, sc->input, skip_cb, &inner);
}

typedef struct {
    eval_state_t *st;
    eval_env_t env;
    const cjq_ast_t *rhs_ast;
    cjq_val_t input;
    const char *name;
    uint32_t nlen;
    cjq_emit_fn emit;
    void *udata;
    double x;
} math2_cb_ctx_t;

static bool math2_rhs_cb(cjq_val_t bv, void *udata) {
    math2_cb_ctx_t *mc = (math2_cb_ctx_t *)udata;
    if (!cjq_val_is_num(bv)) {
        return raise_err(mc->st, "%s requires numeric arguments", mc->name);
    }
    double x = mc->x;
    double y = cjq_val_as_double(bv);
    double r = 0.0;
    const char *name = mc->name;
    uint32_t nlen = mc->nlen;
    if (name_eq(name, nlen, "pow")) r = pow(x, y);
    else if (name_eq(name, nlen, "atan2")) r = atan2(x, y);
    else if (name_eq(name, nlen, "hypot")) r = hypot(x, y);
    else if (name_eq(name, nlen, "fmod")) r = fmod(x, y);
    else if (name_eq(name, nlen, "fmax")) r = fmax(x, y);
    else if (name_eq(name, nlen, "fmin")) r = fmin(x, y);
    else if (name_eq(name, nlen, "copysign")) r = copysign(x, y);
    else if (name_eq(name, nlen, "fdim")) r = fdim(x, y);
    else if (name_eq(name, nlen, "remainder") || name_eq(name, nlen, "drem")) r = remainder(x, y);
    else if (name_eq(name, nlen, "nextafter") || name_eq(name, nlen, "nexttoward"))
        r = nextafter(x, y);
    else if (name_eq(name, nlen, "ldexp")) {
        if (isnan(y)) r = (double)NAN;
        else if (y >= 10000.0) r = ldexp(x, 10000);
        else if (y <= -10000.0) r = ldexp(x, -10000);
        else r = ldexp(x, (int)y);
    } else if (name_eq(name, nlen, "scalbln")) {
        if (isnan(y)) r = (double)NAN;
        else if (y >= 10000.0) r = scalbln(x, 10000L);
        else if (y <= -10000.0) r = scalbln(x, -10000L);
        else r = scalbln(x, (long)y);
    } else if (name_eq(name, nlen, "jn")) {
        if (isnan(x) || isnan(y)) r = (double)NAN;
        else if (!isfinite(x)) r = isinf(y) ? (double)NAN : 0.0;
        else if (fabs(x) > 100000.0) return raise_err(mc->st, "jn order out of range");
        else r = jn((int)x, y);
    } else if (name_eq(name, nlen, "yn")) {
        if (isnan(x) || isnan(y)) r = (double)NAN;
        else if (!isfinite(x)) r = (double)NAN;
        else if (fabs(x) > 100000.0) return raise_err(mc->st, "yn order out of range");
        else r = yn((int)x, y);
    }
    return mc->emit(num_from_double(mc->st->ctx->arena, r), mc->udata);
}

static bool math2_lhs_cb(cjq_val_t av, void *udata) {
    math2_cb_ctx_t *mc = (math2_cb_ctx_t *)udata;
    if (!cjq_val_is_num(av)) {
        return raise_err(mc->st, "%s requires numeric arguments", mc->name);
    }
    mc->x = cjq_val_as_double(av);
    return eval_node(mc->st, mc->env, mc->rhs_ast, mc->input, math2_rhs_cb, mc);
}

typedef struct {
    eval_state_t *st;
    cjq_val_t n_val;
    cjq_emit_fn emit;
    void *udata;
} trunc_stream_ctx_t;

static bool trunc_stream_cb(cjq_val_t ev, void *udata) {
    trunc_stream_ctx_t *tc = (trunc_stream_ctx_t *)udata;
    cjq_arena_t *a = tc->st->ctx->arena;

    // jq definition:
    //   . as $n | null | stream | . as $input |
    //   if (.[0]|length) > $n then setpath([0]; $input[0][$n:]) else empty end
    cjq_val_t ev0 = cjq_null();
    if (ev.kind == CJQ_NULL) {
        ev0 = cjq_null();
    } else if (ev.kind == CJQ_ARR) {
        ev0 = (ev.u.arr->len > 0) ? ev.u.arr->items[0] : cjq_null();
    } else {
        return raise_err(tc->st, "Cannot index %s with number (0)", cjq_val_type_name(ev));
    }

    cjq_val_t len_val = cjq_int(0);
    switch (ev0.kind) {
    case CJQ_NULL:
        len_val = cjq_int(0);
        break;
    case CJQ_ARR:
        len_val = cjq_int((int64_t)ev0.u.arr->len);
        break;
    case CJQ_STR:
        len_val = cjq_int((int64_t)utf8_cp_count(ev0.u.str->ptr, ev0.u.str->len));
        break;
    case CJQ_OBJ:
        len_val = cjq_int((int64_t)ev0.u.obj->len);
        break;
    case CJQ_INT:
        len_val = (ev0.u.i64 == INT64_MIN) ? num_from_double(a, -(double)INT64_MIN)
                                           : cjq_int(ev0.u.i64 < 0 ? -ev0.u.i64 : ev0.u.i64);
        break;
    case CJQ_NUM:
        len_val = num_from_double(a, fabs(ev0.u.num->d));
        break;
    case CJQ_FALSE:
    case CJQ_TRUE:
        return raise_err(tc->st, "boolean (%s) has no length",
                         ev0.kind == CJQ_TRUE ? "true" : "false");
    }

    if (cjq_val_cmp(len_val, tc->n_val) <= 0) {
        return true;
    }

    // Slice ev0[$n:]
    cjq_val_t sv = tc->n_val;
    bool hs = (sv.kind != CJQ_NULL);
    if (hs && sv.kind == CJQ_NUM && isnan(sv.u.num->d)) {
        hs = false;
    }
    if (hs && !cjq_val_is_num(sv)) {
        return raise_err(tc->st, "Array/string slice indices must be integers");
    }

    cjq_val_t sliced = cjq_null();
    if (ev0.kind == CJQ_NULL) {
        sliced = cjq_null();
    } else if (ev0.kind == CJQ_ARR || ev0.kind == CJQ_STR) {
        int64_t len = (ev0.kind == CJQ_ARR)
                          ? (int64_t)ev0.u.arr->len
                          : (int64_t)utf8_cp_count(ev0.u.str->ptr, ev0.u.str->len);
        int64_t s = 0;
        if (hs) {
            if (sv.kind == CJQ_INT) {
                s = sv.u.i64 < 0 ? sv.u.i64 + len : sv.u.i64;
            } else {
                double sd = sv.u.num->d;
                if (sd < 0.0) {
                    sd += (double)len;
                }
                if (sd <= 0.0) {
                    s = 0;
                } else if (sd >= (double)len) {
                    s = len;
                } else {
                    s = (int64_t)floor(sd);
                }
            }
        }
        if (s < 0) s = 0;
        if (s > len) s = len;
        if (ev0.kind == CJQ_ARR) {
            sliced = cjq_arr_new(a, (uint32_t)(len - s));
            for (int64_t k = s; k < len; ++k) {
                cjq_arr_push(a, sliced, ev0.u.arr->items[k]);
            }
        } else {
            size_t bs = utf8_byte_offset(ev0.u.str->ptr, ev0.u.str->len, (size_t)s);
            sliced = cjq_str_copy(a, ev0.u.str->ptr + bs, ev0.u.str->len - bs);
        }
    } else {
        return raise_err(tc->st, "Cannot slice %s", cjq_val_type_name(ev0));
    }

    // setpath([0]; sliced)
    uint32_t out_len = (ev.kind == CJQ_ARR && ev.u.arr->len > 0) ? ev.u.arr->len : 1;
    cjq_val_t out = cjq_arr_new(a, out_len);
    cjq_arr_push(a, out, sliced);
    if (ev.kind == CJQ_ARR) {
        for (uint32_t i = 1; i < ev.u.arr->len; ++i) {
            cjq_arr_push(a, out, ev.u.arr->items[i]);
        }
    }
    return tc->emit(out, tc->udata);
}

typedef struct {
    eval_state_t *st;
    cjq_val_t acc;
    bool has_val;
    cjq_emit_fn emit;
    void *udata;
} fromstream_ctx_t;

static bool fromstream_cb(cjq_val_t ev, void *udata) {
    fromstream_ctx_t *fc = (fromstream_ctx_t *)udata;
    if (ev.kind != CJQ_ARR || ev.u.arr->len == 0 || ev.u.arr->items[0].kind != CJQ_ARR) {
        return raise_err(fc->st, "fromstream expects stream events");
    }
    cjq_val_t p = ev.u.arr->items[0];
    if (ev.u.arr->len == 2) {
        cjq_val_t v = ev.u.arr->items[1];
        if (p.u.arr->len == 0) {
            return fc->emit(v, fc->udata);
        }
        cjq_val_t nxt = cjq_null();
        if (!setpath_rec(fc->st, fc->has_val ? fc->acc : cjq_null(), p.u.arr, 0, v, &nxt)) {
            return false;
        }
        fc->acc = nxt;
        fc->has_val = true;
        return true;
    }
    if (ev.u.arr->len == 1) {
        if (p.u.arr->len == 1 && fc->has_val) {
            cjq_val_t out = fc->acc;
            fc->acc = cjq_null();
            fc->has_val = false;
            return fc->emit(out, fc->udata);
        }
        return true;
    }
    return true;
}

typedef struct {
    eval_state_t *st;
    cjq_val_t acc;
    bool has_any;
} add1_stream_ctx_t;

static bool add1_stream_cb(cjq_val_t v, void *udata) {
    add1_stream_ctx_t *ac = (add1_stream_ctx_t *)udata;
    if (!ac->has_any) {
        ac->acc = v;
        ac->has_any = true;
        return true;
    }
    cjq_val_t nxt = cjq_null();
    if (!apply_binop_values(ac->st, CJQ_OP_ADD, ac->acc, v, &nxt)) {
        return false;
    }
    ac->acc = nxt;
    return true;
}

CJQ_NOINLINE static bool eval_call(eval_state_t *st, eval_env_t env, const cjq_ast_t *ast, cjq_val_t input,
                      cjq_emit_fn emit, void *udata) {
    const char *name = ast->u.call.name;
    uint32_t nlen = ast->u.call.name_len;
    uint32_t argc = ast->u.call.arg_count;
    cjq_ast_t *const *args = ast->u.call.args;
    cjq_arena_t *a = st->ctx->arena;

    // 1. Check lexical user-defined functions & filter parameter closures first!
    for (cjq_fn_bind_t *f = env.fns; f != nullptr; f = f->prev) {
        if (f->name_len == nlen && f->param_count == argc && memcmp(f->name, name, nlen) == 0) {
            if (f->filter_arg != nullptr) {
                eval_env_t fenv = {.vars = f->filter_arg->vars, .fns = f->filter_arg->fns};
                return eval_node(st, fenv, f->filter_arg->ast, input, emit, udata);
            }
            fn_call_ctx_t fc = {.st = st,
                                .caller_env = env,
                                .fn = f,
                                .args = args,
                                .input = input,
                                .emit = emit,
                                .udata = udata};
            eval_env_t body_env = {.vars = f->captured_vars, .fns = f};
            return bind_fn_params_rec(&fc, body_env, 0);
        }
    }

    // 2. Built-in functions
    // --- Core ---
    if (argc == 0) {
        if (name_eq(name, nlen, "empty")) {
            return true;
        }
        if (name_eq(name, nlen, "not")) {
            return emit(cjq_bool(!cjq_val_truthy(input)), udata);
        }
        if (name_eq(name, nlen, "null")) {
            return emit(cjq_null(), udata);
        }
        if (name_eq(name, nlen, "true")) {
            return emit(cjq_bool(true), udata);
        }
        if (name_eq(name, nlen, "false")) {
            return emit(cjq_bool(false), udata);
        }
        if (name_eq(name, nlen, "error")) {
            return raise_err_val(st, input);
        }
        if (name_eq(name, nlen, "type")) {
            const char *tn = cjq_val_type_name(input);
            return emit(cjq_str_view(a, tn, strlen(tn)), udata);
        }
        if (name_eq(name, nlen, "length")) {
            switch (input.kind) {
            case CJQ_NULL: return emit(cjq_int(0), udata);
            case CJQ_STR: return emit(cjq_int((int64_t)utf8_cp_count(input.u.str->ptr, input.u.str->len)), udata);
            case CJQ_ARR: return emit(cjq_int((int64_t)input.u.arr->len), udata);
            case CJQ_OBJ: return emit(cjq_int((int64_t)input.u.obj->len), udata);
            case CJQ_INT:
                if (input.u.i64 == INT64_MIN) return emit(num_from_double(a, -(double)INT64_MIN), udata);
                return emit(cjq_int(input.u.i64 < 0 ? -input.u.i64 : input.u.i64), udata);
            case CJQ_NUM: return emit(num_from_double(a, fabs(input.u.num->d)), udata);
            default: return raise_err(st, "%s has no length", cjq_val_type_name(input));
            }
        }
        if (name_eq(name, nlen, "utf8bytelength")) {
            if (input.kind != CJQ_STR) {
                char tv[64];
                fmt_type_val(input, tv, sizeof(tv));
                return raise_err(st, "%s only strings have UTF-8 byte length", tv);
            }
            return emit(cjq_int((int64_t)input.u.str->len), udata);
        }
        if (name_eq(name, nlen, "keys") || name_eq(name, nlen, "keys_unsorted")) {
            bool sorted = (nlen == 4);
            if (input.kind == CJQ_ARR) {
                cjq_val_t arr = cjq_arr_new(a, input.u.arr->len);
                for (uint32_t i = 0; i < input.u.arr->len; ++i) {
                    cjq_arr_push(a, arr, cjq_int((int64_t)i));
                }
                return emit(arr, udata);
            }
            if (input.kind == CJQ_OBJ) {
                uint32_t n = input.u.obj->len;
                cjq_val_t arr = cjq_arr_new(a, n);
                for (uint32_t i = 0; i < n; ++i) {
                    const cjq_kv_t *kv = &input.u.obj->pairs[i];
                    cjq_arr_push(a, arr, cjq_str_copy(a, kv->key, kv->key_len));
                }
                if (sorted && n > 1) {
                    qsort(arr.u.arr->items, n, sizeof(cjq_val_t), cmp_str_kv);
                }
                return emit(arr, udata);
            }
            return raise_err(st, "%s has no keys", cjq_val_type_name(input));
        }
        if (name_eq(name, nlen, "values")) {
            if (input.kind != CJQ_NULL) return emit(input, udata);
            return true;
        }
        if (name_eq(name, nlen, "add")) {
            if (input.kind == CJQ_ARR) {
                if (input.u.arr->len == 0) {
                    return emit(cjq_null(), udata);
                }
                cjq_val_t acc = input.u.arr->items[0];
                for (uint32_t i = 1; i < input.u.arr->len; ++i) {
                    cjq_val_t nxt = cjq_null();
                    if (!apply_binop_values(st, CJQ_OP_ADD, acc, input.u.arr->items[i], &nxt)) {
                        return false;
                    }
                    acc = nxt;
                }
                return emit(acc, udata);
            }
            if (input.kind == CJQ_OBJ) {
                if (input.u.obj->len == 0) {
                    return emit(cjq_null(), udata);
                }
                cjq_val_t acc = input.u.obj->pairs[0].val;
                for (uint32_t i = 1; i < input.u.obj->len; ++i) {
                    cjq_val_t nxt = cjq_null();
                    if (!apply_binop_values(st, CJQ_OP_ADD, acc, input.u.obj->pairs[i].val,
                                            &nxt)) {
                        return false;
                    }
                    acc = nxt;
                }
                return emit(acc, udata);
            }
            return raise_err(st, "Cannot iterate over %s", cjq_val_type_name(input));
        }
        if (name_eq(name, nlen, "any")) {
            if (input.kind == CJQ_ARR) {
                bool res = false;
                for (uint32_t i = 0; i < input.u.arr->len; ++i) {
                    if (cjq_val_truthy(input.u.arr->items[i])) {
                        res = true;
                        break;
                    }
                }
                return emit(cjq_bool(res), udata);
            }
            if (input.kind == CJQ_OBJ) {
                bool res = false;
                for (uint32_t i = 0; i < input.u.obj->len; ++i) {
                    if (cjq_val_truthy(input.u.obj->pairs[i].val)) {
                        res = true;
                        break;
                    }
                }
                return emit(cjq_bool(res), udata);
            }
            return raise_err(st, "Cannot iterate over %s", cjq_val_type_name(input));
        }
        if (name_eq(name, nlen, "all")) {
            if (input.kind == CJQ_ARR) {
                bool res = true;
                for (uint32_t i = 0; i < input.u.arr->len; ++i) {
                    if (!cjq_val_truthy(input.u.arr->items[i])) {
                        res = false;
                        break;
                    }
                }
                return emit(cjq_bool(res), udata);
            }
            if (input.kind == CJQ_OBJ) {
                bool res = true;
                for (uint32_t i = 0; i < input.u.obj->len; ++i) {
                    if (!cjq_val_truthy(input.u.obj->pairs[i].val)) {
                        res = false;
                        break;
                    }
                }
                return emit(cjq_bool(res), udata);
            }
            return raise_err(st, "Cannot iterate over %s", cjq_val_type_name(input));
        }
        if (name_eq(name, nlen, "first")) {
            if (input.kind == CJQ_NULL) return emit(cjq_null(), udata);
            if (input.kind != CJQ_ARR) {
                return raise_err(st, "Cannot index %s with number", cjq_val_type_name(input));
            }
            return emit(input.u.arr->len > 0 ? input.u.arr->items[0] : cjq_null(), udata);
        }
        if (name_eq(name, nlen, "last")) {
            if (input.kind == CJQ_NULL) return emit(cjq_null(), udata);
            if (input.kind != CJQ_ARR) {
                return raise_err(st, "Cannot index %s with number", cjq_val_type_name(input));
            }
            return emit(input.u.arr->len > 0 ? input.u.arr->items[input.u.arr->len - 1]
                                             : cjq_null(),
                        udata);
        }
        if (name_eq(name, nlen, "recurse")) {
            return emit_recurse_default(input, emit, udata);
        }
        // --- Collections (0-arg) ---
        if (name_eq(name, nlen, "sort")) {
            if (input.kind != CJQ_ARR) {
                return raise_err(st, "%s cannot be sorted, as it is not an array",
                                 cjq_val_type_name(input));
            }
            uint32_t n = input.u.arr->len;
            cjq_val_t out = cjq_arr_new(a, n);
            if (n > 0) {
                sort_item_t *items = (sort_item_t *)malloc((size_t)n * sizeof(sort_item_t));
                if (items == nullptr) return raise_err(st, "out of memory");
                for (uint32_t i = 0; i < n; ++i) {
                    items[i] = (sort_item_t){
                        .elem = input.u.arr->items[i], .key = input.u.arr->items[i], .orig_idx = i};
                }
                g_cjq_cmp_too_deep = false;
                qsort(items, n, sizeof(sort_item_t), cmp_sort_item);
                if (CJQ_UNLIKELY(g_cjq_cmp_too_deep)) {
                    free(items);
                    return raise_err(st, "Comparison too deep");
                }
                for (uint32_t i = 0; i < n; ++i) {
                    cjq_arr_push(a, out, items[i].elem);
                }
                free(items);
            }
            return emit(out, udata);
        }
        if (name_eq(name, nlen, "unique")) {
            if (input.kind != CJQ_ARR) {
                return raise_err(st, "%s cannot be sorted, as it is not an array",
                                 cjq_val_type_name(input));
            }
            uint32_t n = input.u.arr->len;
            cjq_val_t out = cjq_arr_new(a, n);
            if (n > 0) {
                sort_item_t *items = (sort_item_t *)malloc((size_t)n * sizeof(sort_item_t));
                if (items == nullptr) return raise_err(st, "out of memory");
                for (uint32_t i = 0; i < n; ++i) {
                    items[i] = (sort_item_t){
                        .elem = input.u.arr->items[i], .key = input.u.arr->items[i], .orig_idx = i};
                }
                g_cjq_cmp_too_deep = false;
                qsort(items, n, sizeof(sort_item_t), cmp_sort_item);
                if (CJQ_UNLIKELY(g_cjq_cmp_too_deep)) {
                    free(items);
                    return raise_err(st, "Comparison too deep");
                }
                for (uint32_t i = 0; i < n; ++i) {
                    if (i == 0 || !cjq_val_eq(items[i].key, items[i - 1].key)) {
                        cjq_arr_push(a, out, items[i].elem);
                    }
                }
                free(items);
            }
            return emit(out, udata);
        }
        if (name_eq(name, nlen, "min") || name_eq(name, nlen, "max")) {
            bool is_max = (name[1] == 'a');
            if (input.kind != CJQ_ARR) {
                return raise_err(st, "%s cannot be sorted, as it is not an array",
                                 cjq_val_type_name(input));
            }
            if (input.u.arr->len == 0) return emit(cjq_null(), udata);
            cjq_val_t best = input.u.arr->items[0];
            for (uint32_t i = 1; i < input.u.arr->len; ++i) {
                int c = cjq_val_cmp(input.u.arr->items[i], best);
                if ((!is_max && c < 0) || (is_max && c > 0)) {
                    best = input.u.arr->items[i];
                }
            }
            return emit(best, udata);
        }
        if (name_eq(name, nlen, "reverse")) {
            if (input.kind != CJQ_ARR) {
                return raise_err(st, "Cannot reverse %s", cjq_val_type_name(input));
            }
            uint32_t n = input.u.arr->len;
            cjq_val_t out = cjq_arr_new(a, n);
            for (uint32_t i = 0; i < n; ++i) {
                cjq_arr_push(a, out, input.u.arr->items[n - 1 - i]);
            }
            return emit(out, udata);
        }
        if (name_eq(name, nlen, "flatten")) {
            if (input.kind != CJQ_ARR && input.kind != CJQ_OBJ) {
                return raise_err(st, "Cannot flatten %s", cjq_val_type_name(input));
            }
            uint32_t cap = (input.kind == CJQ_ARR) ? input.u.arr->len : input.u.obj->len;
            cjq_val_t out = cjq_arr_new(a, cap);
            if (!flatten_iter(a, input, 0.0, true, out)) {
                return raise_err(st, "out of memory");
            }
            return emit(out, udata);
        }
        if (name_eq(name, nlen, "transpose")) {
            if (input.kind != CJQ_ARR) {
                return raise_err(st, "Cannot transpose %s", cjq_val_type_name(input));
            }
            uint32_t rows = input.u.arr->len;
            uint32_t max_cols = 0;
            for (uint32_t r = 0; r < rows; ++r) {
                if (input.u.arr->items[r].kind != CJQ_ARR) {
                    return raise_err(st, "transpose requires an array of arrays");
                }
                if (input.u.arr->items[r].u.arr->len > max_cols) {
                    max_cols = input.u.arr->items[r].u.arr->len;
                }
            }
            cjq_val_t out = cjq_arr_new(a, max_cols);
            for (uint32_t c = 0; c < max_cols; ++c) {
                cjq_val_t col = cjq_arr_new(a, rows);
                for (uint32_t r = 0; r < rows; ++r) {
                    const cjq_arr_t *row = input.u.arr->items[r].u.arr;
                    cjq_arr_push(a, col, c < row->len ? row->items[c] : cjq_null());
                }
                cjq_arr_push(a, out, col);
            }
            return emit(out, udata);
        }
        if (name_eq(name, nlen, "combinations")) {
            if (input.kind != CJQ_ARR) {
                return raise_err(st, "combinations requires an array of arrays");
            }
            uint32_t n = input.u.arr->len;
            for (uint32_t i = 0; i < n; ++i) {
                if (input.u.arr->items[i].kind != CJQ_ARR) {
                    return raise_err(st, "combinations requires an array of arrays");
                }
                if (input.u.arr->items[i].u.arr->len == 0) {
                    return true;
                }
            }
            if (n == 0) {
                return emit(cjq_arr_new(a, 0), udata);
            }
            return emit_combinations_iter(a, input.u.arr, emit, udata);
        }
        if (name_eq(name, nlen, "to_entries")) {
            if (input.kind == CJQ_OBJ) {
                uint32_t n = input.u.obj->len;
                cjq_val_t out = cjq_arr_new(a, n);
                if (n == 0) {
                    return emit(out, udata);
                }
                const cjq_kv_t *src = input.u.obj->pairs;
                typedef struct {
                    cjq_obj_t obj;
                    cjq_kv_t pairs[2];
                    cjq_str_t kstr;
                } entry_block_t;
                size_t bytes = 0;
                if (CJQ_UNLIKELY(ckd_mul(&bytes, (size_t)n, sizeof(entry_block_t)))) {
                    return raise_err(st, "out of memory");
                }
                entry_block_t *blks =
                    (entry_block_t *)cjq_arena_alloc_aligned(a, bytes, alignof(entry_block_t));
                if (CJQ_UNLIKELY(blks == nullptr)) {
                    return raise_err(st, "out of memory");
                }
                cjq_val_t *items = out.u.arr->items;
                for (uint32_t i = 0; i < n; ++i) {
                    entry_block_t *eb = &blks[i];
                    eb->kstr.ptr = src[i].key != nullptr ? src[i].key : "";
                    eb->kstr.len = src[i].key_len;
                    eb->kstr.hash = src[i].key_hash;
                    eb->pairs[0] = (cjq_kv_t){
                        .key = "key",
                        .key_len = 3,
                        .key_hash = 0,
                        .val = (cjq_val_t){.kind = CJQ_STR, .u.str = &eb->kstr},
                    };
                    eb->pairs[1] = (cjq_kv_t){
                        .key = "value",
                        .key_len = 5,
                        .key_hash = 0,
                        .val = src[i].val,
                    };
                    eb->obj = (cjq_obj_t){
                        .pairs = eb->pairs,
                        .len = 2,
                        .cap = 2,
                        .index = nullptr,
                        .index_mask = 0,
                    };
                    items[i] = (cjq_val_t){.kind = CJQ_OBJ, .u.obj = &eb->obj};
                }
                out.u.arr->len = n;
                return emit(out, udata);
            }
            if (input.kind == CJQ_ARR) {
                uint32_t n = input.u.arr->len;
                cjq_val_t out = cjq_arr_new(a, n);
                if (n == 0) {
                    return emit(out, udata);
                }
                const cjq_val_t *src = input.u.arr->items;
                typedef struct {
                    cjq_obj_t obj;
                    cjq_kv_t pairs[2];
                } arr_entry_block_t;
                size_t bytes = 0;
                if (CJQ_UNLIKELY(ckd_mul(&bytes, (size_t)n, sizeof(arr_entry_block_t)))) {
                    return raise_err(st, "out of memory");
                }
                arr_entry_block_t *blks = (arr_entry_block_t *)cjq_arena_alloc_aligned(
                    a, bytes, alignof(arr_entry_block_t));
                if (CJQ_UNLIKELY(blks == nullptr)) {
                    return raise_err(st, "out of memory");
                }
                cjq_val_t *items = out.u.arr->items;
                for (uint32_t i = 0; i < n; ++i) {
                    arr_entry_block_t *eb = &blks[i];
                    eb->pairs[0] = (cjq_kv_t){
                        .key = "key",
                        .key_len = 3,
                        .key_hash = 0,
                        .val = cjq_int((int64_t)i),
                    };
                    eb->pairs[1] = (cjq_kv_t){
                        .key = "value",
                        .key_len = 5,
                        .key_hash = 0,
                        .val = src[i],
                    };
                    eb->obj = (cjq_obj_t){
                        .pairs = eb->pairs,
                        .len = 2,
                        .cap = 2,
                        .index = nullptr,
                        .index_mask = 0,
                    };
                    items[i] = (cjq_val_t){.kind = CJQ_OBJ, .u.obj = &eb->obj};
                }
                out.u.arr->len = n;
                return emit(out, udata);
            }
            return raise_err(st, "%s has no keys", cjq_val_type_name(input));
        }
        if (name_eq(name, nlen, "from_entries")) {
            if (input.kind != CJQ_ARR && input.kind != CJQ_OBJ) {
                return raise_err(st, "Cannot iterate over %s", cjq_val_type_name(input));
            }
            uint32_t n = (input.kind == CJQ_ARR) ? input.u.arr->len : input.u.obj->len;
            cjq_val_t obj = cjq_obj_new(a, n > 4 ? n : 4);
            for (uint32_t i = 0; i < n; ++i) {
                cjq_val_t el =
                    (input.kind == CJQ_ARR) ? input.u.arr->items[i] : input.u.obj->pairs[i].val;
                if (el.kind != CJQ_OBJ) {
                    if (el.kind == CJQ_NULL) {
                        return raise_err(st, "Cannot use null (null) as object key");
                    }
                    return raise_err(st, "Cannot index %s with string (\"key\")",
                                     cjq_val_type_name(el));
                }
                cjq_val_t kv = cjq_null();
                cjq_val_t vv = cjq_null();
                if (!entry_get_key_val(el, &kv, &vv)) {
                    char tv[64];
                    fmt_type_val(kv, tv, sizeof(tv));
                    return raise_err(st, "Cannot use %s as object key", tv);
                }
                cjq_obj_set(a, obj, kv.u.str->ptr, kv.u.str->len, vv);
            }
            return emit(obj, udata);
        }
        if (name_eq(name, nlen, "paths")) {
            cjq_val_t p0 = cjq_arr_new(a, 0);
            return emit_paths_rec(st, env, nullptr, input, p0, 0, emit, udata);
        }
        if (name_eq(name, nlen, "leaf_paths")) {
            cjq_val_t p0 = cjq_arr_new(a, 0);
            return emit_leaf_paths_rec(st, input, p0, 0, emit, udata);
        }
        // --- Type filters ---
        if (name_eq(name, nlen, "arrays")) return input.kind == CJQ_ARR ? emit(input, udata) : true;
        if (name_eq(name, nlen, "objects")) return input.kind == CJQ_OBJ ? emit(input, udata) : true;
        if (name_eq(name, nlen, "iterables")) {
            return (input.kind == CJQ_ARR || input.kind == CJQ_OBJ) ? emit(input, udata) : true;
        }
        if (name_eq(name, nlen, "booleans")) {
            return (input.kind == CJQ_TRUE || input.kind == CJQ_FALSE) ? emit(input, udata) : true;
        }
        if (name_eq(name, nlen, "numbers")) return cjq_val_is_num(input) ? emit(input, udata) : true;
        if (name_eq(name, nlen, "normals")) {
            bool ok_n = (input.kind == CJQ_INT && input.u.i64 != 0) ||
                        (input.kind == CJQ_NUM && isnormal(input.u.num->d));
            return ok_n ? emit(input, udata) : true;
        }
        if (name_eq(name, nlen, "finites")) {
            bool ok_f = (input.kind == CJQ_INT) ||
                        (input.kind == CJQ_NUM && isfinite(input.u.num->d));
            return ok_f ? emit(input, udata) : true;
        }
        if (name_eq(name, nlen, "strings")) return input.kind == CJQ_STR ? emit(input, udata) : true;
        if (name_eq(name, nlen, "nulls")) return input.kind == CJQ_NULL ? emit(input, udata) : true;
        if (name_eq(name, nlen, "scalars")) {
            return (input.kind != CJQ_ARR && input.kind != CJQ_OBJ) ? emit(input, udata) : true;
        }
        // --- Strings & Conversions (0-arg) ---
        if (name_eq(name, nlen, "tostring")) {
            cjq_val_t out = cjq_null();
            if (!apply_format(st, "text", 4, input, &out)) return false;
            return emit(out, udata);
        }
        if (name_eq(name, nlen, "tojson")) {
            cjq_val_t out = cjq_null();
            if (!apply_format(st, "json", 4, input, &out)) return false;
            return emit(out, udata);
        }
        if (name_eq(name, nlen, "tonumber")) {
            if (cjq_val_is_num(input)) return emit(input, udata);
            if (input.kind != CJQ_STR) {
                char tv[64];
                fmt_type_val(input, tv, sizeof(tv));
                return raise_err(st, "%s cannot be parsed as a number", tv);
            }
            cjq_val_t parsed = cjq_null();
            if (!parse_jq_tonumber_str(a, input.u.str->ptr, input.u.str->len, &parsed)) {
                char tv[64];
                fmt_type_val(input, tv, sizeof(tv));
                return raise_err(st, "%s cannot be parsed as a number", tv);
            }
            return emit(parsed, udata);
        }
        if (name_eq(name, nlen, "toboolean")) {
            if (input.kind == CJQ_TRUE || input.kind == CJQ_FALSE) {
                return emit(input, udata);
            }
            if (input.kind == CJQ_STR) {
                if (input.u.str->len == 4 && memcmp(input.u.str->ptr, "true", 4) == 0) {
                    return emit(cjq_bool(true), udata);
                }
                if (input.u.str->len == 5 && memcmp(input.u.str->ptr, "false", 5) == 0) {
                    return emit(cjq_bool(false), udata);
                }
            }
            char tv[64];
            fmt_type_val(input, tv, sizeof(tv));
            return raise_err(st, "%s cannot be parsed as a boolean", tv);
        }
        if (name_eq(name, nlen, "scalars_or_empty")) {
            if (input.kind == CJQ_ARR || input.kind == CJQ_OBJ) return true;
            return emit(input, udata);
        }
        if (name_eq(name, nlen, "have_decnum") || name_eq(name, nlen, "have_literal_numbers")) {
            return emit(cjq_bool(false), udata);
        }
        if (name_eq(name, nlen, "builtins")) {
            size_t cnt = sizeof(k_cjq_builtins) / sizeof(k_cjq_builtins[0]);
            cjq_val_t arr = cjq_arr_new(a, (uint32_t)cnt);
            for (size_t i = 0; i < cnt; ++i) {
                cjq_arr_push(a, arr,
                             cjq_str_view(a, k_cjq_builtins[i], strlen(k_cjq_builtins[i])));
            }
            return emit(arr, udata);
        }
        // --- Date / Time (0-arg) ---
        if (name_eq(name, nlen, "now")) {
            struct timespec ts;
            clock_gettime(CLOCK_REALTIME, &ts);
            double now_s = (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
            return emit(cjq_num(a, now_s), udata);
        }
        if (name_eq(name, nlen, "gmtime") || name_eq(name, nlen, "localtime")) {
            bool is_local = (name[0] == 'l');
            if (!cjq_val_is_num(input)) {
                return raise_err(st, "%s requires numeric inputs",
                                 is_local ? "localtime" : "gmtime");
            }
            cjq_dt_t dt = {0};
            if (!cjq_epoch_to_dt(cjq_val_as_double(input), is_local, &dt)) {
                return raise_err(st,
                                 "error converting number of seconds since epoch to datetime");
            }
            return emit(cjq_dt_to_val(a, &dt), udata);
        }
        if (name_eq(name, nlen, "mktime")) {
            double ep = 0.0;
            bool exact_int = false;
            int64_t ep_i64 = 0;
            if (!cjq_parse_dt_arr(input, nullptr, &ep, &exact_int, &ep_i64)) {
                return raise_err(st, "mktime requires parsed datetime inputs");
            }
            return emit(exact_int ? cjq_int(ep_i64) : cjq_num(a, ep), udata);
        }
        if (name_eq(name, nlen, "todateiso8601") || name_eq(name, nlen, "todate")) {
            cjq_dt_t dt = {0};
            if (cjq_val_is_num(input)) {
                if (!cjq_epoch_to_dt(cjq_val_as_double(input), false, &dt)) {
                    return raise_err(st,
                                     "error converting number of seconds since epoch to datetime");
                }
            } else if (input.kind == CJQ_ARR) {
                if (!cjq_parse_dt_arr(input, &dt, nullptr, nullptr, nullptr)) {
                    return raise_err(st, "todateiso8601 requires parsed datetime inputs");
                }
            } else {
                return raise_err(st, "todateiso8601 requires parsed datetime inputs");
            }
            char dbuf[64];
            int dn = 0;
            if (dt.year >= 0 && dt.year <= 9999) {
                dn = snprintf(dbuf, sizeof(dbuf), "%04lld-%02d-%02dT%02d:%02d:%02dZ",
                              (long long)dt.year, dt.mon + 1, dt.mday, dt.hour, dt.min, dt.sec);
            } else if (dt.year >= 10000) {
                dn = snprintf(dbuf, sizeof(dbuf), "+%06lld-%02d-%02dT%02d:%02d:%02dZ",
                              (long long)dt.year, dt.mon + 1, dt.mday, dt.hour, dt.min, dt.sec);
            } else {
                dn = snprintf(dbuf, sizeof(dbuf), "-%06lld-%02d-%02dT%02d:%02d:%02dZ",
                              (long long)(-dt.year), dt.mon + 1, dt.mday, dt.hour, dt.min, dt.sec);
            }
            return emit(cjq_str_copy(a, dbuf, (size_t)dn), udata);
        }
        if (name_eq(name, nlen, "fromdateiso8601") || name_eq(name, nlen, "fromdate")) {
            if (input.kind != CJQ_STR) {
                return raise_err(st, "fromdateiso8601 requires string inputs");
            }
            double ep = 0.0;
            bool is_int = false;
            int64_t ep_i64 = 0;
            if (!cjq_parse_iso8601(input.u.str->ptr, input.u.str->len, &ep, &is_int, &ep_i64)) {
                return raise_err(st, "date \"%.*s\" is not a valid ISO 8601 datetime",
                                 (int)input.u.str->len, input.u.str->ptr);
            }
            return emit(is_int ? cjq_int(ep_i64) : cjq_num(a, ep), udata);
        }
        if (name_eq(name, nlen, "fromjson")) {
            if (input.kind != CJQ_STR) {
                return raise_err(st, "%s cannot be parsed as JSON", cjq_val_type_name(input));
            }
            const char *pos = input.u.str->ptr;
            const char *end = pos + input.u.str->len;
            cjq_val_t parsed = cjq_null();
            char eb[256] = {0};
            if (cjq_json_parse_one(a, &pos, end, &parsed, eb, sizeof(eb)) != CJQ_PARSE_OK ||
                cjq_simd_skip_ws(pos, end) != end) {
                if (strncmp(eb, "Invalid ", 8) == 0 || strncmp(eb, "Exceeds ", 8) == 0) {
                    return raise_err(st, "%s", eb);
                }
                return raise_err(st, "invalid JSON in fromjson: %s",
                                 eb[0] != '\0' ? eb : "parse error");
            }
            return emit(parsed, udata);
        }
        if (name_eq(name, nlen, "ascii_downcase") || name_eq(name, nlen, "ascii_upcase")) {
            bool up = (name[6] == 'u');
            if (input.kind != CJQ_STR) {
                return raise_err(st, "%s input must be a string",
                                 up ? "ascii_upcase" : "ascii_downcase");
            }
            uint32_t sl = input.u.str->len;
            char *dst = (char *)cjq_arena_alloc_aligned(a, (size_t)sl + 1, 1);
            if (dst == nullptr) return raise_err(st, "out of memory");
            for (uint32_t i = 0; i < sl; ++i) {
                unsigned char c = (unsigned char)input.u.str->ptr[i];
                if (!up && c >= 'A' && c <= 'Z') c = (unsigned char)(c + ('a' - 'A'));
                else if (up && c >= 'a' && c <= 'z') c = (unsigned char)(c - ('a' - 'A'));
                dst[i] = (char)c;
            }
            dst[sl] = '\0';
            return emit(cjq_str_view(a, dst, sl), udata);
        }
        if (name_eq(name, nlen, "trim") || name_eq(name, nlen, "ltrim") ||
            name_eq(name, nlen, "rtrim")) {
            if (input.kind != CJQ_STR) {
                return raise_err(st, "trim input must be a string");
            }
            const char *s = input.u.str->ptr;
            size_t slen = input.u.str->len;
            size_t start = 0;
            size_t end_off = slen;
            if (name[0] == 't' || name[0] == 'l') {
                size_t pos = 0;
                while (pos < slen) {
                    size_t next_p = pos;
                    uint32_t cp = utf8_decode_one(s, slen, &next_p);
                    if (!is_unicode_ws(cp)) break;
                    pos = next_p;
                }
                start = pos;
            }
            if (name[0] == 't' || name[0] == 'r') {
                size_t last_non_ws = start;
                size_t pos = start;
                while (pos < slen) {
                    size_t next_p = pos;
                    uint32_t cp = utf8_decode_one(s, slen, &next_p);
                    if (!is_unicode_ws(cp)) last_non_ws = next_p;
                    pos = next_p;
                }
                end_off = last_non_ws;
            }
            return emit(cjq_str_copy(a, s + start, end_off - start), udata);
        }
        if (name_eq(name, nlen, "explode")) {
            if (input.kind != CJQ_STR) {
                return raise_err(st, "explode input must be a string");
            }
            const char *s = input.u.str->ptr;
            size_t slen = input.u.str->len;
            cjq_val_t arr = cjq_arr_new(a, (uint32_t)(slen > 4 ? slen : 4));
            size_t pos = 0;
            while (pos < slen) {
                uint32_t cp = utf8_decode_one(s, slen, &pos);
                cjq_arr_push(a, arr, cjq_int((int64_t)cp));
            }
            return emit(arr, udata);
        }
        if (name_eq(name, nlen, "implode")) {
            if (input.kind != CJQ_ARR) {
                return raise_err(st, "implode input must be an array");
            }
            cjq_buf_t dst;
            cjq_buf_init(&dst);
            for (uint32_t i = 0; i < input.u.arr->len; ++i) {
                cjq_val_t el = input.u.arr->items[i];
                int64_t cp = 0;
                if (!val_to_i64_trunc(el, &cp)) {
                    cjq_buf_destroy(&dst);
                    char tv[64];
                    fmt_type_val(el, tv, sizeof(tv));
                    return raise_err(st, "%s can't be imploded, unicode codepoint needs to be numeric",
                                     tv);
                }
                uint32_t ucp = (cp < 0 || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF))
                                   ? 0xFFFDU
                                   : (uint32_t)cp;
                char u8[4];
                size_t n = utf8_encode_one(ucp, u8);
                if (CJQ_UNLIKELY(!cjq_buf_append(&dst, u8, n))) {
                    cjq_buf_destroy(&dst);
                    return raise_err(st, "out of memory");
                }
            }
            cjq_val_t sv = cjq_str_copy(a, dst.data != nullptr ? dst.data : "", dst.len);
            cjq_buf_destroy(&dst);
            if (CJQ_UNLIKELY(sv.kind != CJQ_STR)) {
                return raise_err(st, "out of memory");
            }
            return emit(sv, udata);
        }
        // --- Math (0-arg) ---
        if (name_eq(name, nlen, "nan")) return emit(num_from_double(a, (double)NAN), udata);
        if (name_eq(name, nlen, "infinite")) {
            return emit(num_from_double(a, (double)INFINITY), udata);
        }
        if (name_eq(name, nlen, "isnan")) {
            return emit(cjq_bool(input.kind == CJQ_NUM && isnan(input.u.num->d)), udata);
        }
        if (name_eq(name, nlen, "isinfinite")) {
            return emit(cjq_bool(input.kind == CJQ_NUM && isinf(input.u.num->d)), udata);
        }
        if (name_eq(name, nlen, "isfinite")) {
            bool f = (input.kind == CJQ_INT) || (input.kind == CJQ_NUM && isfinite(input.u.num->d));
            return emit(cjq_bool(f), udata);
        }
        if (name_eq(name, nlen, "stderr")) {
            cjq_buf_t sb;
            cjq_buf_init(&sb);
            if (input.kind == CJQ_STR) {
                cjq_buf_append(&sb, input.u.str->ptr, input.u.str->len);
            } else {
                val_to_compact_json(&sb, input);
            }
            if (sb.data != nullptr && sb.len > 0) (void)fwrite(sb.data, 1, sb.len, stderr);
            cjq_buf_destroy(&sb);
            return emit(input, udata);
        }
        if (name_eq(name, nlen, "isnormal")) {
            bool n = (input.kind == CJQ_INT && input.u.i64 != 0) ||
                     (input.kind == CJQ_NUM && isnormal(input.u.num->d));
            return emit(cjq_bool(n), udata);
        }
        if (name_eq(name, nlen, "abs")) {
            if (input.kind == CJQ_INT) {
                if (input.u.i64 == INT64_MIN) return emit(num_from_double(a, -(double)INT64_MIN), udata);
                return emit(cjq_int(input.u.i64 < 0 ? -input.u.i64 : input.u.i64), udata);
            }
            if (input.kind == CJQ_NUM) return emit(num_from_double(a, fabs(input.u.num->d)), udata);
            return emit(input, udata);
        }
        if (name_eq(name, nlen, "floor") || name_eq(name, nlen, "ceil") ||
            name_eq(name, nlen, "round") || name_eq(name, nlen, "trunc") ||
            name_eq(name, nlen, "fabs") || name_eq(name, nlen, "sqrt") ||
            name_eq(name, nlen, "cbrt") || name_eq(name, nlen, "exp") ||
            name_eq(name, nlen, "exp2") || name_eq(name, nlen, "exp10") ||
            name_eq(name, nlen, "expm1") || name_eq(name, nlen, "log") ||
            name_eq(name, nlen, "log1p") || name_eq(name, nlen, "log2") ||
            name_eq(name, nlen, "log10") || name_eq(name, nlen, "logb") ||
            name_eq(name, nlen, "sin") || name_eq(name, nlen, "cos") ||
            name_eq(name, nlen, "tan") || name_eq(name, nlen, "asin") ||
            name_eq(name, nlen, "acos") || name_eq(name, nlen, "atan") ||
            name_eq(name, nlen, "sinh") || name_eq(name, nlen, "cosh") ||
            name_eq(name, nlen, "tanh") || name_eq(name, nlen, "asinh") ||
            name_eq(name, nlen, "acosh") || name_eq(name, nlen, "atanh") ||
            name_eq(name, nlen, "erf") || name_eq(name, nlen, "erfc") ||
            name_eq(name, nlen, "nearbyint") || name_eq(name, nlen, "rint") ||
            name_eq(name, nlen, "lgamma") || name_eq(name, nlen, "tgamma") ||
            name_eq(name, nlen, "j0") || name_eq(name, nlen, "j1") ||
            name_eq(name, nlen, "y0") || name_eq(name, nlen, "y1")) {
            if (!cjq_val_is_num(input)) {
                return raise_err(st, "%s: expected number, got %s", name,
                                 cjq_val_type_name(input));
            }
            double x = cjq_val_as_double(input);
            if (name_eq(name, nlen, "floor")) return emit(int_or_double_round(a, floor(x)), udata);
            if (name_eq(name, nlen, "ceil")) return emit(int_or_double_round(a, ceil(x)), udata);
            if (name_eq(name, nlen, "round")) return emit(int_or_double_round(a, round(x)), udata);
            if (name_eq(name, nlen, "trunc")) return emit(num_from_double(a, trunc(x)), udata);
            if (name_eq(name, nlen, "fabs")) return emit(num_from_double(a, fabs(x)), udata);
            if (name_eq(name, nlen, "sqrt")) return emit(num_from_double(a, sqrt(x)), udata);
            if (name_eq(name, nlen, "cbrt")) return emit(num_from_double(a, cbrt(x)), udata);
            if (name_eq(name, nlen, "exp")) return emit(num_from_double(a, exp(x)), udata);
            if (name_eq(name, nlen, "exp2")) return emit(num_from_double(a, exp2(x)), udata);
            if (name_eq(name, nlen, "exp10")) return emit(num_from_double(a, pow(10.0, x)), udata);
            if (name_eq(name, nlen, "expm1")) return emit(num_from_double(a, expm1(x)), udata);
            if (name_eq(name, nlen, "log")) return emit(num_from_double(a, log(x)), udata);
            if (name_eq(name, nlen, "log1p")) return emit(num_from_double(a, log1p(x)), udata);
            if (name_eq(name, nlen, "log2")) return emit(num_from_double(a, log2(x)), udata);
            if (name_eq(name, nlen, "log10")) return emit(num_from_double(a, log10(x)), udata);
            if (name_eq(name, nlen, "logb")) return emit(num_from_double(a, logb(x)), udata);
            if (name_eq(name, nlen, "sin")) return emit(num_from_double(a, sin(x)), udata);
            if (name_eq(name, nlen, "cos")) return emit(num_from_double(a, cos(x)), udata);
            if (name_eq(name, nlen, "tan")) return emit(num_from_double(a, tan(x)), udata);
            if (name_eq(name, nlen, "asin")) return emit(num_from_double(a, asin(x)), udata);
            if (name_eq(name, nlen, "acos")) return emit(num_from_double(a, acos(x)), udata);
            if (name_eq(name, nlen, "atan")) return emit(num_from_double(a, atan(x)), udata);
            if (name_eq(name, nlen, "sinh")) return emit(num_from_double(a, sinh(x)), udata);
            if (name_eq(name, nlen, "cosh")) return emit(num_from_double(a, cosh(x)), udata);
            if (name_eq(name, nlen, "tanh")) return emit(num_from_double(a, tanh(x)), udata);
            if (name_eq(name, nlen, "asinh")) return emit(num_from_double(a, asinh(x)), udata);
            if (name_eq(name, nlen, "acosh")) return emit(num_from_double(a, acosh(x)), udata);
            if (name_eq(name, nlen, "atanh")) return emit(num_from_double(a, atanh(x)), udata);
            if (name_eq(name, nlen, "erf")) return emit(num_from_double(a, erf(x)), udata);
            if (name_eq(name, nlen, "erfc")) return emit(num_from_double(a, erfc(x)), udata);
            if (name_eq(name, nlen, "nearbyint"))
                return emit(num_from_double(a, nearbyint(x)), udata);
            if (name_eq(name, nlen, "rint")) return emit(num_from_double(a, rint(x)), udata);
            if (name_eq(name, nlen, "lgamma")) return emit(num_from_double(a, lgamma(x)), udata);
            if (name_eq(name, nlen, "tgamma")) return emit(num_from_double(a, tgamma(x)), udata);
            if (name_eq(name, nlen, "j0")) return emit(num_from_double(a, j0(x)), udata);
            if (name_eq(name, nlen, "j1")) return emit(num_from_double(a, j1(x)), udata);
            if (name_eq(name, nlen, "y0")) return emit(num_from_double(a, y0(x)), udata);
            if (name_eq(name, nlen, "y1")) return emit(num_from_double(a, y1(x)), udata);
        }
        // --- I/O & Env (0-arg) ---
        if (name_eq(name, nlen, "env")) {
            for (cjq_var_bind_t *vb = env.vars; vb != nullptr; vb = vb->prev) {
                if (vb->len == 3 && memcmp(vb->name, "ENV", 3) == 0) {
                    return emit(vb->val, udata);
                }
            }
            return emit(build_env_obj(a), udata);
        }
        if (name_eq(name, nlen, "input")) {
            if (st->ctx->inputs != nullptr && st->ctx->input_idx < st->ctx->input_count) {
                return emit(st->ctx->inputs[st->ctx->input_idx++], udata);
            }
            return raise_err(st, "break");
        }
        if (name_eq(name, nlen, "inputs")) {
            while (st->ctx->inputs != nullptr && st->ctx->input_idx < st->ctx->input_count) {
                if (!emit(st->ctx->inputs[st->ctx->input_idx++], udata)) return false;
            }
            return true;
        }
        if (name_eq(name, nlen, "debug")) {
            cjq_buf_t db;
            cjq_buf_init(&db);
            cjq_buf_append(&db, "[\"DEBUG:\",", 10);
            val_to_compact_json(&db, input);
            cjq_buf_append(&db, "]\n", 2);
            if (db.data != nullptr) (void)fwrite(db.data, 1, db.len, stderr);
            cjq_buf_destroy(&db);
            return emit(input, udata);
        }
        if (name_eq(name, nlen, "halt")) {
            st->ctx->is_halted = true;
            st->ctx->halt_code = 0;
            return false;
        }
        if (name_eq(name, nlen, "halt_error")) {
            if (input.kind != CJQ_NULL) {
                cjq_buf_t hb;
                cjq_buf_init(&hb);
                val_to_text_buf(&hb, input);
                if (hb.data != nullptr) (void)fwrite(hb.data, 1, hb.len, stderr);
                cjq_buf_destroy(&hb);
            }
            st->ctx->is_halted = true;
            st->ctx->halt_code = 5;
            return false;
        }
    }

    // --- 1-argument Built-ins ---
    if (argc == 1) {
        if (name_eq(name, nlen, "error")) {
            cjq_val_t msgs = cjq_null();
            if (!eval_collect(st, env, args[0], input, &msgs)) return false;
            if (msgs.u.arr->len == 0) return true;
            return raise_err_val(st, msgs.u.arr->items[0]);
        }
        if (name_eq(name, nlen, "select")) {
            select_ctx_t sc = {.st = st, .orig_input = input, .emit = emit, .udata = udata};
            return eval_node(st, env, args[0], input, select_cb, &sc);
        }
        if (name_eq(name, nlen, "map")) {
            if (input.kind == CJQ_ARR) {
                cjq_val_t out = cjq_arr_new(a, input.u.arr->len);
                collect_ctx_t cc = {.arena = a, .arr = out};
                for (uint32_t i = 0; i < input.u.arr->len; ++i) {
                    if (!eval_node(st, env, args[0], input.u.arr->items[i], collect_emit_cb, &cc)) {
                        return false;
                    }
                }
                return emit(cc.arr, udata);
            }
            if (input.kind == CJQ_OBJ) {
                cjq_val_t out = cjq_arr_new(a, input.u.obj->len);
                collect_ctx_t cc = {.arena = a, .arr = out};
                for (uint32_t i = 0; i < input.u.obj->len; ++i) {
                    if (!eval_node(st, env, args[0], input.u.obj->pairs[i].val, collect_emit_cb,
                                   &cc)) {
                        return false;
                    }
                }
                return emit(cc.arr, udata);
            }
            return raise_err(st, "Cannot iterate over %s", cjq_val_type_name(input));
        }
        if (name_eq(name, nlen, "map_values")) {
            if (input.kind == CJQ_ARR) {
                cjq_val_t out = cjq_arr_new(a, input.u.arr->len);
                for (uint32_t i = 0; i < input.u.arr->len; ++i) {
                    first_ctx_t fc = {0};
                    (void)eval_node(st, env, args[0], input.u.arr->items[i], first_cb, &fc);
                    if (st_aborted(st)) return false;
                    if (fc.found) cjq_arr_push(a, out, fc.val);
                }
                return emit(out, udata);
            }
            if (input.kind == CJQ_OBJ) {
                cjq_val_t out = cjq_obj_new(a, input.u.obj->len);
                for (uint32_t i = 0; i < input.u.obj->len; ++i) {
                    const cjq_kv_t *kv = &input.u.obj->pairs[i];
                    first_ctx_t fc = {0};
                    (void)eval_node(st, env, args[0], kv->val, first_cb, &fc);
                    if (st_aborted(st)) return false;
                    if (fc.found) cjq_obj_set(a, out, kv->key, kv->key_len, fc.val);
                }
                return emit(out, udata);
            }
            return raise_err(st, "Cannot iterate over %s", cjq_val_type_name(input));
        }
        if (name_eq(name, nlen, "add")) {
            add1_stream_ctx_t ac = {.st = st, .acc = cjq_null(), .has_any = false};
            if (!eval_node(st, env, args[0], input, add1_stream_cb, &ac)) return false;
            return emit(ac.has_any ? ac.acc : cjq_null(), udata);
        }
        if (name_eq(name, nlen, "has")) {
            cjq_val_t ks = cjq_null();
            if (!eval_collect(st, env, args[0], input, &ks)) return false;
            for (uint32_t i = 0; i < ks.u.arr->len; ++i) {
                cjq_val_t k = ks.u.arr->items[i];
                bool res = false;
                if (input.kind == CJQ_OBJ && k.kind == CJQ_STR) {
                    res = cjq_obj_has(input, k.u.str->ptr, k.u.str->len);
                } else if (input.kind == CJQ_ARR && cjq_val_is_num(k)) {
                    int64_t idx = 0;
                    if (val_to_i64_trunc(k, &idx)) {
                        res = (idx >= 0 && idx < (int64_t)input.u.arr->len);
                    }
                } else {
                    return raise_err(st, "Cannot check whether %s has a %s key",
                                     cjq_val_type_name(input), cjq_val_type_name(k));
                }
                if (!emit(cjq_bool(res), udata)) return false;
            }
            return true;
        }
        if (name_eq(name, nlen, "in")) {
            cjq_val_t os = cjq_null();
            if (!eval_collect(st, env, args[0], input, &os)) return false;
            for (uint32_t i = 0; i < os.u.arr->len; ++i) {
                cjq_val_t o = os.u.arr->items[i];
                bool res = false;
                if (o.kind == CJQ_OBJ && input.kind == CJQ_STR) {
                    res = cjq_obj_has(o, input.u.str->ptr, input.u.str->len);
                } else if (o.kind == CJQ_ARR && cjq_val_is_num(input)) {
                    int64_t idx = 0;
                    if (val_to_i64_trunc(input, &idx)) {
                        res = (idx >= 0 && idx < (int64_t)o.u.arr->len);
                    }
                } else {
                    return raise_err(st, "Cannot check whether %s has a %s key",
                                     cjq_val_type_name(o), cjq_val_type_name(input));
                }
                if (!emit(cjq_bool(res), udata)) return false;
            }
            return true;
        }
        if (name_eq(name, nlen, "any") || name_eq(name, nlen, "all")) {
            bool is_all = (name[1] == 'l');
            if (input.kind != CJQ_ARR) {
                return raise_err(st, "Cannot iterate over %s", cjq_val_type_name(input));
            }
            any_all_ctx_t ac = {.st = st,
                                .env = env,
                                .cond_ast = args[0],
                                .is_all = is_all,
                                .result = is_all,
                                .decided = false};
            for (uint32_t i = 0; i < input.u.arr->len; ++i) {
                (void)eval_node(st, env, args[0], input.u.arr->items[i], any_all_cond_cb, &ac);
                if (st_aborted(st)) return false;
                if (ac.decided) break;
            }
            return emit(cjq_bool(ac.result), udata);
        }
        if (name_eq(name, nlen, "isempty")) {
            first_ctx_t fc = {0};
            (void)eval_node(st, env, args[0], input, first_cb, &fc);
            if (st_aborted(st)) return false;
            return emit(cjq_bool(!fc.found), udata);
        }
        if (name_eq(name, nlen, "first")) {
            first_ctx_t fc = {0};
            (void)eval_node(st, env, args[0], input, first_cb, &fc);
            if (st_aborted(st)) return false;
            return fc.found ? emit(fc.val, udata) : true;
        }
        if (name_eq(name, nlen, "last")) {
            first_ctx_t fc = {0};
            if (!eval_node(st, env, args[0], input, last_cb, &fc)) return false;
            return fc.found ? emit(fc.val, udata) : true;
        }
        if (name_eq(name, nlen, "nth")) {
            cjq_val_t ns = cjq_null();
            if (!eval_collect(st, env, args[0], input, &ns)) return false;
            for (uint32_t i = 0; i < ns.u.arr->len; ++i) {
                int64_t idx = 0;
                if (!val_to_i64_floor(ns.u.arr->items[i], &idx)) {
                    return raise_err(st, "nth requires numeric index");
                }
                if (input.kind == CJQ_NULL) {
                    if (!emit(cjq_null(), udata)) return false;
                } else if (input.kind == CJQ_ARR) {
                    int64_t len = (int64_t)input.u.arr->len;
                    if (idx < 0) idx += len;
                    cjq_val_t v = (idx >= 0 && idx < len) ? input.u.arr->items[idx] : cjq_null();
                    if (!emit(v, udata)) return false;
                } else {
                    return raise_err(st, "Cannot index %s with number", cjq_val_type_name(input));
                }
            }
            return true;
        }
        if (name_eq(name, nlen, "range")) {
            cjq_val_t ns = cjq_null();
            if (!eval_collect(st, env, args[0], input, &ns)) return false;
            for (uint32_t i = 0; i < ns.u.arr->len; ++i) {
                cjq_val_t nv = ns.u.arr->items[i];
                if (!cjq_val_is_num(nv)) {
                    return raise_err(st, "Range bounds and step must be numeric");
                }
                if (nv.kind == CJQ_INT) {
                    for (int64_t k = 0; k < nv.u.i64; ++k) {
                        if (!emit(cjq_int(k), udata)) return false;
                    }
                } else {
                    double lim = nv.u.num->d;
                    for (double k = 0.0; k < lim;) {
                        if (!emit(int_or_double_round(a, k), udata)) return false;
                        double nxt = k + 1.0;
                        if (nxt == k) break;
                        k = nxt;
                    }
                }
            }
            return true;
        }
        if (name_eq(name, nlen, "repeat")) {
            return eval_repeat_fn(st, env, args[0], input, emit, udata);
        }
        if (name_eq(name, nlen, "recurse")) {
            recurse_ctx_t rc = {.st = st,
                                .env = env,
                                .f_ast = args[0],
                                .cond_ast = nullptr,
                                .emit = emit,
                                .udata = udata};
            return eval_recurse_fn(&rc, input);
        }
        if (name_eq(name, nlen, "walk")) {
            return eval_walk_fn(st, env, args[0], input, emit, udata);
        }
        if (name_eq(name, nlen, "del")) {
            cjq_val_t paths = cjq_null();
            if (!eval_collect_paths(st, env, args[0], input, &paths)) return false;
            cjq_val_t out = cjq_null();
            if (!delpaths_impl(st, input, paths, &out)) return false;
            return emit(out, udata);
        }
        if (name_eq(name, nlen, "path")) {
            return eval_stream_paths(st, env, args[0], input, emit, udata);
        }
        if (name_eq(name, nlen, "truncate_stream")) {
            trunc_stream_ctx_t tc = {.st = st, .n_val = input, .emit = emit, .udata = udata};
            return eval_node(st, env, args[0], cjq_null(), trunc_stream_cb, &tc);
        }
        if (name_eq(name, nlen, "fromstream")) {
            fromstream_ctx_t fc = {
                .st = st, .acc = cjq_null(), .has_val = false, .emit = emit, .udata = udata};
            return eval_node(st, env, args[0], input, fromstream_cb, &fc);
        }
        if (name_eq(name, nlen, "pick")) {
            cjq_val_t paths = cjq_null();
            if (!eval_collect_paths(st, env, args[0], input, &paths)) return false;
            cjq_val_t acc = cjq_null();
            for (uint32_t i = 0; i < paths.u.arr->len; ++i) {
                cjq_val_t p = paths.u.arr->items[i];
                cjq_val_t v = cjq_null();
                if (!getpath_impl(st, input, p, &v)) return false;
                cjq_val_t nxt = cjq_null();
                if (!setpath_rec(st, acc, p.u.arr, 0, v, &nxt)) return false;
                acc = nxt;
            }
            return emit(acc, udata);
        }
        if (name_eq(name, nlen, "sort_by") || name_eq(name, nlen, "group_by") ||
            name_eq(name, nlen, "unique_by") || name_eq(name, nlen, "min_by") ||
            name_eq(name, nlen, "max_by")) {
            if (input.kind != CJQ_ARR) {
                return raise_err(st, "%s requires an array input, got %s", name,
                                 cjq_val_type_name(input));
            }
            uint32_t n = input.u.arr->len;
            if (n == 0) {
                if (name_eq(name, nlen, "min_by") || name_eq(name, nlen, "max_by")) {
                    return emit(cjq_null(), udata);
                }
                return emit(cjq_arr_new(a, 0), udata);
            }
            sort_item_t *items = (sort_item_t *)malloc((size_t)n * sizeof(sort_item_t));
            if (items == nullptr) return raise_err(st, "out of memory");
            for (uint32_t i = 0; i < n; ++i) {
                cjq_val_t keys = cjq_null();
                if (!eval_collect(st, env, args[0], input.u.arr->items[i], &keys)) {
                    free(items);
                    return false;
                }
                items[i] = (sort_item_t){
                    .elem = input.u.arr->items[i], .key = keys, .orig_idx = i};
            }
            if (name_eq(name, nlen, "min_by") || name_eq(name, nlen, "max_by")) {
                bool is_max = (name[1] == 'a');
                uint32_t best = 0;
                for (uint32_t i = 1; i < n; ++i) {
                    int c = cjq_val_cmp(items[i].key, items[best].key);
                    if ((!is_max && c < 0) || (is_max && c >= 0)) best = i;
                }
                cjq_val_t res = items[best].elem;
                free(items);
                return emit(res, udata);
            }
            qsort(items, n, sizeof(sort_item_t), cmp_sort_item);
            cjq_val_t out = cjq_arr_new(a, n);
            if (name_eq(name, nlen, "sort_by")) {
                for (uint32_t i = 0; i < n; ++i) cjq_arr_push(a, out, items[i].elem);
            } else if (name_eq(name, nlen, "unique_by")) {
                for (uint32_t i = 0; i < n; ++i) {
                    if (i == 0 || !cjq_val_eq(items[i].key, items[i - 1].key)) {
                        cjq_arr_push(a, out, items[i].elem);
                    }
                }
            } else {
                // group_by
                cjq_val_t grp = cjq_arr_new(a, 4);
                cjq_arr_push(a, grp, items[0].elem);
                for (uint32_t i = 1; i < n; ++i) {
                    if (cjq_val_eq(items[i].key, items[i - 1].key)) {
                        cjq_arr_push(a, grp, items[i].elem);
                    } else {
                        cjq_arr_push(a, out, grp);
                        grp = cjq_arr_new(a, 4);
                        cjq_arr_push(a, grp, items[i].elem);
                    }
                }
                cjq_arr_push(a, out, grp);
            }
            free(items);
            return emit(out, udata);
        }
        if (name_eq(name, nlen, "flatten")) {
            if (input.kind != CJQ_ARR && input.kind != CJQ_OBJ) {
                return raise_err(st, "Cannot flatten %s", cjq_val_type_name(input));
            }
            cjq_val_t ds = cjq_null();
            if (!eval_collect(st, env, args[0], input, &ds)) return false;
            uint32_t cap = (input.kind == CJQ_ARR) ? input.u.arr->len : input.u.obj->len;
            for (uint32_t i = 0; i < ds.u.arr->len; ++i) {
                cjq_val_t dv = ds.u.arr->items[i];
                if (!cjq_val_is_num(dv)) {
                    return raise_err(st, "flatten depth must be a number");
                }
                double d = cjq_val_as_double(dv);
                if (isnan(d) || d < 0.0) {
                    return raise_err(st, "flatten depth must not be negative");
                }
                bool unbounded = isinf(d);
                cjq_val_t out = cjq_arr_new(a, cap);
                if (!flatten_iter(a, input, d, unbounded, out)) {
                    return raise_err(st, "out of memory");
                }
                if (!emit(out, udata)) return false;
            }
            return true;
        }
        if (name_eq(name, nlen, "combinations")) {
            if (input.kind != CJQ_ARR) {
                return raise_err(st, "combinations requires an array");
            }
            cjq_val_t ns = cjq_null();
            if (!eval_collect(st, env, args[0], input, &ns)) return false;
            for (uint32_t i = 0; i < ns.u.arr->len; ++i) {
                int64_t k = 0;
                if (!val_to_i64_trunc(ns.u.arr->items[i], &k) || k < 0) {
                    return raise_err(st, "combinations count must be a non-negative integer");
                }
                if (k == 0) {
                    if (!emit(cjq_arr_new(a, 0), udata)) return false;
                    continue;
                }
                if (input.u.arr->len == 0) continue;
                if (k > CJQ_MAX_COMBINATIONS_K) {
                    return raise_err(st, "combinations count too large");
                }
                cjq_val_t outer = cjq_arr_new(a, (uint32_t)k);
                if (outer.kind != CJQ_ARR) {
                    return raise_err(st, "out of memory");
                }
                for (int64_t j = 0; j < k; ++j) {
                    if (!cjq_arr_push(a, outer, input)) {
                        return raise_err(st, "out of memory");
                    }
                }
                if (!emit_combinations_iter(a, outer.u.arr, emit, udata)) return false;
            }
            return true;
        }
        if (name_eq(name, nlen, "with_entries")) {
            if (input.kind != CJQ_OBJ) {
                return raise_err(st, "%s has no keys", cjq_val_type_name(input));
            }
            // Match jq `to_entries | map(f) | from_entries`: map ALL entries first, then build object
            cjq_val_t all_mapped = cjq_arr_new(a, input.u.obj->len > 4 ? input.u.obj->len : 4);
            for (uint32_t i = 0; i < input.u.obj->len; ++i) {
                const cjq_kv_t *kv = &input.u.obj->pairs[i];
                cjq_val_t e = cjq_obj_new(a, 2);
                cjq_obj_set(a, e, "key", 3, cjq_str_copy(a, kv->key, kv->key_len));
                cjq_obj_set(a, e, "value", 5, kv->val);
                cjq_val_t mapped = cjq_null();
                if (!eval_collect(st, env, args[0], e, &mapped)) return false;
                for (uint32_t j = 0; j < mapped.u.arr->len; ++j) {
                    cjq_arr_push(a, all_mapped, mapped.u.arr->items[j]);
                }
            }
            cjq_val_t out = cjq_obj_new(a, all_mapped.u.arr->len > 4 ? all_mapped.u.arr->len : 4);
            for (uint32_t j = 0; j < all_mapped.u.arr->len; ++j) {
                cjq_val_t me = all_mapped.u.arr->items[j];
                if (me.kind != CJQ_OBJ) {
                    if (me.kind == CJQ_NULL) {
                        return raise_err(st, "Cannot use null (null) as object key");
                    }
                    return raise_err(st, "Cannot index %s with string (\"key\")",
                                     cjq_val_type_name(me));
                }
                cjq_val_t mk = cjq_null();
                cjq_val_t mv = cjq_null();
                if (!entry_get_key_val(me, &mk, &mv)) {
                    char tv[64];
                    fmt_type_val(mk, tv, sizeof(tv));
                    return raise_err(st, "Cannot use %s as object key", tv);
                }
                cjq_obj_set(a, out, mk.u.str->ptr, mk.u.str->len, mv);
            }
            return emit(out, udata);
        }
        if (name_eq(name, nlen, "paths")) {
            cjq_val_t p0 = cjq_arr_new(a, 0);
            return emit_paths_rec(st, env, args[0], input, p0, 0, emit, udata);
        }
        if (name_eq(name, nlen, "getpath")) {
            cjq_val_t ps = cjq_null();
            if (!eval_collect(st, env, args[0], input, &ps)) return false;
            for (uint32_t i = 0; i < ps.u.arr->len; ++i) {
                cjq_val_t v = cjq_null();
                if (!getpath_impl(st, input, ps.u.arr->items[i], &v)) return false;
                if (!emit(v, udata)) return false;
            }
            return true;
        }
        if (name_eq(name, nlen, "delpaths")) {
            cjq_val_t ps = cjq_null();
            if (!eval_collect(st, env, args[0], input, &ps)) return false;
            for (uint32_t i = 0; i < ps.u.arr->len; ++i) {
                cjq_val_t out = cjq_null();
                if (!delpaths_impl(st, input, ps.u.arr->items[i], &out)) return false;
                if (!emit(out, udata)) return false;
            }
            return true;
        }
        if (name_eq(name, nlen, "contains") || name_eq(name, nlen, "inside")) {
            bool is_inside = (name[0] == 'i');
            cjq_val_t bs = cjq_null();
            if (!eval_collect(st, env, args[0], input, &bs)) return false;
            for (uint32_t i = 0; i < bs.u.arr->len; ++i) {
                bool res = false;
                cjq_val_t lhs = is_inside ? bs.u.arr->items[i] : input;
                cjq_val_t rhs = is_inside ? input : bs.u.arr->items[i];
                if (!val_contains(st, lhs, rhs, &res)) return false;
                if (!emit(cjq_bool(res), udata)) return false;
            }
            return true;
        }
        if (name_eq(name, nlen, "index") || name_eq(name, nlen, "rindex") ||
            name_eq(name, nlen, "indices")) {
            cjq_val_t needles = cjq_null();
            if (!eval_collect(st, env, args[0], input, &needles)) return false;
            for (uint32_t i = 0; i < needles.u.arr->len; ++i) {
                cjq_val_t idxs = cjq_null();
                if (!compute_indices(st, input, needles.u.arr->items[i], &idxs)) return false;
                if (name_eq(name, nlen, "indices")) {
                    if (!emit(idxs, udata)) return false;
                } else if (name_eq(name, nlen, "index")) {
                    cjq_val_t r = idxs.u.arr->len > 0 ? idxs.u.arr->items[0] : cjq_null();
                    if (!emit(r, udata)) return false;
                } else {
                    cjq_val_t r = idxs.u.arr->len > 0
                                      ? idxs.u.arr->items[idxs.u.arr->len - 1]
                                      : cjq_null();
                    if (!emit(r, udata)) return false;
                }
            }
            return true;
        }
        if (name_eq(name, nlen, "strftime") || name_eq(name, nlen, "strflocaltime")) {
            return cjq_do_strftime(st, env, input, args[0], name[4] == 'l', emit, udata);
        }
        if (name_eq(name, nlen, "strptime")) {
            if (input.kind != CJQ_STR) {
                return raise_err(st, "strptime/1 requires string inputs and arguments");
            }
            cjq_val_t fmts = cjq_null();
            if (!eval_collect(st, env, args[0], input, &fmts)) return false;
            bool input_has_nul = (input.u.str->len > 0 &&
                                  memchr(input.u.str->ptr, '\0', input.u.str->len) != nullptr);
            char *scopy = (char *)malloc((size_t)input.u.str->len + 1);
            if (scopy == nullptr) return raise_err(st, "out of memory");
            if (input.u.str->len > 0) memcpy(scopy, input.u.str->ptr, input.u.str->len);
            scopy[input.u.str->len] = '\0';
            for (uint32_t i = 0; i < fmts.u.arr->len; ++i) {
                cjq_val_t fv = fmts.u.arr->items[i];
                if (fv.kind != CJQ_STR) {
                    free(scopy);
                    return raise_err(st, "strptime/1 requires string inputs and arguments");
                }
                if (CJQ_UNLIKELY(input_has_nul ||
                                 (fv.u.str->len > 0 &&
                                  memchr(fv.u.str->ptr, '\0', fv.u.str->len) != nullptr))) {
                    free(scopy);
                    return raise_err(st, "strptime/1 does not support embedded NUL bytes");
                }
                char *fcopy = (char *)malloc((size_t)fv.u.str->len + 1);
                if (fcopy == nullptr) {
                    free(scopy);
                    return raise_err(st, "out of memory");
                }
                if (fv.u.str->len > 0) memcpy(fcopy, fv.u.str->ptr, fv.u.str->len);
                fcopy[fv.u.str->len] = '\0';
                struct tm tm_val;
                memset(&tm_val, 0, sizeof(tm_val));
                tm_val.tm_mday = 1;
                const char *endp = strptime(scopy, fcopy, &tm_val);
                if (endp == nullptr || (size_t)(endp - scopy) != input.u.str->len) {
                    raise_err(st, "date \"%.*s\" does not match format \"%.*s\"",
                              (int)input.u.str->len, scopy, (int)fv.u.str->len, fcopy);
                    free(fcopy);
                    free(scopy);
                    return false;
                }
                free(fcopy);
                int64_t yr = (int64_t)tm_val.tm_year + 1900LL;
                int64_t d = cjq_days_from_civil(yr, tm_val.tm_mon + 1, tm_val.tm_mday);
                int wday = (int)((d + 4LL) % 7LL);
                if (wday < 0) wday += 7;
                int yday = (int)(d - cjq_days_from_civil(yr, 1, 1));
                cjq_dt_t dt = {
                    .year = yr,
                    .mon = tm_val.tm_mon,
                    .mday = tm_val.tm_mday,
                    .hour = tm_val.tm_hour,
                    .min = tm_val.tm_min,
                    .sec = tm_val.tm_sec,
                    .frac = 0.0,
                    .wday = wday,
                    .yday = yday,
                };
                if (!emit(cjq_dt_to_val(a, &dt), udata)) {
                    free(scopy);
                    return false;
                }
            }
            free(scopy);
            return true;
        }
        if (name_eq(name, nlen, "IN")) {
            in_search_ctx_t ic = {.target = input, .found = false};
            (void)eval_node(st, env, args[0], input, in_search_cb, &ic);
            if (st_aborted(st)) return false;
            return emit(cjq_bool(ic.found), udata);
        }
        if (name_eq(name, nlen, "INDEX")) {
            index_stream_ctx_t ic = {
                .st = st, .env = env, .idx_ast = args[0], .dict = cjq_obj_new(a, 8)};
            if (input.kind == CJQ_ARR) {
                for (uint32_t i = 0; i < input.u.arr->len; ++i) {
                    if (!index_stream_cb(input.u.arr->items[i], &ic)) return false;
                }
            } else if (input.kind == CJQ_OBJ) {
                for (uint32_t i = 0; i < input.u.obj->len; ++i) {
                    if (!index_stream_cb(input.u.obj->pairs[i].val, &ic)) return false;
                }
            } else {
                char tv[64];
                fmt_type_val(input, tv, sizeof(tv));
                return raise_err(st, "Cannot iterate over %s", tv);
            }
            return emit(ic.dict, udata);
        }
        if (name_eq(name, nlen, "_strindices")) {
            if (input.kind != CJQ_STR) {
                char tv[64];
                fmt_type_val(input, tv, sizeof(tv));
                return raise_err(st, "%s cannot be searched, as it is not a string", tv);
            }
            cjq_val_t ns = cjq_null();
            if (!eval_collect(st, env, args[0], input, &ns)) return false;
            for (uint32_t i = 0; i < ns.u.arr->len; ++i) {
                cjq_val_t n = ns.u.arr->items[i];
                if (n.kind != CJQ_STR) {
                    char tv[64];
                    fmt_type_val(n, tv, sizeof(tv));
                    return raise_err(st, "%s is not a string", tv);
                }
                cjq_val_t res = cjq_null();
                if (!compute_indices(st, input, n, &res)) return false;
                if (!emit(res, udata)) return false;
            }
            return true;
        }
        if (name_eq(name, nlen, "bsearch")) {
            if (input.kind != CJQ_ARR) {
                char tv[64];
                fmt_type_val(input, tv, sizeof(tv));
                return raise_err(st, "%s cannot be searched from", tv);
            }
            cjq_val_t targets = cjq_null();
            if (!eval_collect(st, env, args[0], input, &targets)) return false;
            for (uint32_t i = 0; i < targets.u.arr->len; ++i) {
                cjq_val_t t = targets.u.arr->items[i];
                size_t lo = 0;
                size_t hi = input.u.arr->len;
                int64_t found = -1;
                while (lo < hi) {
                    size_t mid = lo + (hi - lo) / 2;
                    int c = cjq_val_cmp(input.u.arr->items[mid], t);
                    if (c == 0) {
                        found = (int64_t)mid;
                        break;
                    }
                    if (c < 0) lo = mid + 1;
                    else hi = mid;
                }
                int64_t res = (found >= 0) ? found : (-1 - (int64_t)lo);
                if (!emit(cjq_int(res), udata)) return false;
            }
            return true;
        }
        if (name_eq(name, nlen, "startswith") || name_eq(name, nlen, "endswith") ||
            name_eq(name, nlen, "ltrimstr") || name_eq(name, nlen, "rtrimstr") ||
            name_eq(name, nlen, "trimstr")) {
            int mode = 4;
            if (name_eq(name, nlen, "startswith")) mode = 0;
            else if (name_eq(name, nlen, "endswith")) mode = 1;
            else if (name_eq(name, nlen, "ltrimstr")) mode = 2;
            else if (name_eq(name, nlen, "rtrimstr")) mode = 3;
            str_pred_cb_ctx_t sc = {
                .st = st, .input = input, .mode = mode, .emit = emit, .udata = udata};
            return eval_node(st, env, args[0], input, str_pred_cb, &sc);
        }
        if (name_eq(name, nlen, "split")) {
            cjq_val_t seps = cjq_null();
            if (!eval_collect(st, env, args[0], input, &seps)) return false;
            if (seps.u.arr->len == 0) return true;
            if (input.kind != CJQ_STR) {
                return raise_err(st, "split input must be a string");
            }
            for (uint32_t i = 0; i < seps.u.arr->len; ++i) {
                cjq_val_t sep = seps.u.arr->items[i];
                if (sep.kind != CJQ_STR) {
                    return raise_err(st, "split separator must be a string");
                }
                cjq_val_t out = str_split_literal(a, input.u.str->ptr, input.u.str->len,
                                                  sep.u.str->ptr, sep.u.str->len);
                if (!emit(out, udata)) return false;
            }
            return true;
        }
        if (name_eq(name, nlen, "join")) {
            cjq_val_t seps = cjq_null();
            if (!eval_collect(st, env, args[0], input, &seps)) return false;
            if (seps.u.arr->len == 0) return true;
            if (input.kind != CJQ_ARR && input.kind != CJQ_OBJ) {
                char tv[64];
                fmt_type_val(input, tv, sizeof(tv));
                return raise_err(st, "Cannot iterate over %s", tv);
            }
            uint32_t cnt = (input.kind == CJQ_ARR) ? input.u.arr->len : input.u.obj->len;
            for (uint32_t i = 0; i < seps.u.arr->len; ++i) {
                cjq_val_t sep = seps.u.arr->items[i];
                cjq_buf_t dst;
                cjq_buf_init(&dst);
                bool has_any = false;
                for (uint32_t j = 0; j < cnt; ++j) {
                    cjq_val_t el =
                        (input.kind == CJQ_ARR) ? input.u.arr->items[j] : input.u.obj->pairs[j].val;
                    if (has_any) {
                        if (sep.kind == CJQ_STR) {
                            if (sep.u.str->len > 0) {
                                size_t nlen_j = 0;
                                if (ckd_add(&nlen_j, dst.len, (size_t)sep.u.str->len) ||
                                    nlen_j > CJQ_MAX_STR_REPEAT) {
                                    cjq_buf_destroy(&dst);
                                    return raise_err(st, "String too long");
                                }
                                if (!cjq_buf_append(&dst, sep.u.str->ptr, sep.u.str->len)) {
                                    cjq_buf_destroy(&dst);
                                    return raise_err(st, "out of memory");
                                }
                            }
                        } else if (sep.kind != CJQ_NULL) {
                            cjq_val_t cur_s = cjq_str_copy(a, dst.data != nullptr ? dst.data : "",
                                                           dst.len);
                            cjq_buf_destroy(&dst);
                            char t1[64], t2[64];
                            fmt_type_val(cur_s, t1, sizeof(t1));
                            fmt_type_val(sep, t2, sizeof(t2));
                            return raise_err(st, "%s and %s cannot be added", t1, t2);
                        }
                    }
                    has_any = true;
                    if (el.kind == CJQ_NULL) continue;
                    if (el.kind == CJQ_ARR || el.kind == CJQ_OBJ) {
                        cjq_val_t cur_s =
                            cjq_str_copy(a, dst.data != nullptr ? dst.data : "", dst.len);
                        cjq_buf_destroy(&dst);
                        char t1[64], t2[64];
                        fmt_type_val(cur_s, t1, sizeof(t1));
                        fmt_type_val(el, t2, sizeof(t2));
                        return raise_err(st, "%s and %s cannot be added", t1, t2);
                    }
                    if (!val_to_text_buf(&dst, el)) {
                        cjq_buf_destroy(&dst);
                        return raise_err(st, "out of memory");
                    }
                    if (dst.len > CJQ_MAX_STR_REPEAT) {
                        cjq_buf_destroy(&dst);
                        return raise_err(st, "String too long");
                    }
                }
                cjq_val_t sv = cjq_str_copy(a, dst.data != nullptr ? dst.data : "", dst.len);
                cjq_buf_destroy(&dst);
                if (!emit(sv, udata)) return false;
            }
            return true;
        }
        if (name_eq(name, nlen, "format")) {
            cjq_val_t fmts = cjq_null();
            if (!eval_collect(st, env, args[0], input, &fmts)) return false;
            for (uint32_t i = 0; i < fmts.u.arr->len; ++i) {
                cjq_val_t fv = fmts.u.arr->items[i];
                if (fv.kind != CJQ_STR) return raise_err(st, "format name must be a string");
                cjq_val_t out = cjq_null();
                if (!apply_format(st, fv.u.str->ptr, fv.u.str->len, input, &out)) return false;
                if (!emit(out, udata)) return false;
            }
            return true;
        }
        if (name_eq(name, nlen, "debug")) {
            cjq_val_t msgs = cjq_null();
            if (!eval_collect(st, env, args[0], input, &msgs)) return false;
            for (uint32_t i = 0; i < msgs.u.arr->len; ++i) {
                cjq_buf_t db;
                cjq_buf_init(&db);
                cjq_buf_append(&db, "[\"DEBUG:\",", 10);
                val_to_compact_json(&db, msgs.u.arr->items[i]);
                cjq_buf_append(&db, "]\n", 2);
                if (db.data != nullptr) (void)fwrite(db.data, 1, db.len, stderr);
                cjq_buf_destroy(&db);
            }
            return emit(input, udata);
        }
        if (name_eq(name, nlen, "halt_error")) {
            cjq_val_t codes = cjq_null();
            if (!eval_collect(st, env, args[0], input, &codes)) return false;
            int64_t code = 5;
            if (codes.u.arr->len > 0) (void)val_to_i64_trunc(codes.u.arr->items[0], &code);
            if (input.kind != CJQ_NULL) {
                cjq_buf_t hb;
                cjq_buf_init(&hb);
                val_to_text_buf(&hb, input);
                if (hb.data != nullptr) (void)fwrite(hb.data, 1, hb.len, stderr);
                cjq_buf_destroy(&hb);
            }
            st->ctx->is_halted = true;
            st->ctx->halt_code = (int)code;
            return false;
        }
        // --- Regex 1-arg ---
        if (name_eq(name, nlen, "test") || name_eq(name, nlen, "match") ||
            name_eq(name, nlen, "capture") || name_eq(name, nlen, "scan") ||
            name_eq(name, nlen, "splits")) {
            if (input.kind != CJQ_STR) {
                return raise_err(st, "%s requires string input, got %s", name,
                                 cjq_val_type_name(input));
            }
            cjq_val_t pats = cjq_null();
            if (!eval_collect(st, env, args[0], input, &pats)) return false;
            const char *s = input.u.str->ptr;
            size_t slen = input.u.str->len;
            for (uint32_t i = 0; i < pats.u.arr->len; ++i) {
                cjq_val_t pv = pats.u.arr->items[i];
                const char *pstr = nullptr;
                size_t plen = 0;
                const char *fstr = "";
                size_t flen = 0;
                if (pv.kind == CJQ_STR) {
                    pstr = pv.u.str->ptr;
                    plen = pv.u.str->len;
                } else if (pv.kind == CJQ_ARR && pv.u.arr->len >= 1 &&
                           pv.u.arr->items[0].kind == CJQ_STR) {
                    pstr = pv.u.arr->items[0].u.str->ptr;
                    plen = pv.u.arr->items[0].u.str->len;
                    if (pv.u.arr->len >= 2 && pv.u.arr->items[1].kind == CJQ_STR) {
                        fstr = pv.u.arr->items[1].u.str->ptr;
                        flen = pv.u.arr->items[1].u.str->len;
                    }
                } else {
                    return raise_err(st, "regex pattern must be a string");
                }
                compiled_re_t *re = get_compiled_regex(st, pstr, plen, fstr, flen);
                if (re == nullptr) return false;
                if (name_eq(name, nlen, "test")) {
                    re_match_t m;
                    int rc = re_exec_next(st, re, s, slen, 0, &m);
                    re_match_free(&m);
                    if (rc < 0) return false;
                    if (!emit(cjq_bool(rc > 0), udata)) return false;
                } else if (name_eq(name, nlen, "match") || name_eq(name, nlen, "capture")) {
                    bool is_cap = (name[0] == 'c');
                    size_t off = 0;
                    while (off <= slen) {
                        re_match_t m;
                        int rc = re_exec_next(st, re, s, slen, off, &m);
                        if (rc < 0) return false;
                        if (rc == 0) break;
                        cjq_val_t out =
                            is_cap ? build_capture_obj(a, s, &m) : build_match_obj(a, s, &m);
                        size_t ms = m.match_start;
                        size_t me = m.match_end;
                        re_match_free(&m);
                        if (!emit(out, udata)) return false;
                        if (!re->global) break;
                        off = (me > ms) ? me : advance_one_cp(s, slen, me);
                    }
                } else if (name_eq(name, nlen, "scan")) {
                    size_t off = 0;
                    while (off <= slen) {
                        re_match_t m;
                        int rc = re_exec_next(st, re, s, slen, off, &m);
                        if (rc < 0) return false;
                        if (rc == 0) break;
                        cjq_val_t out;
                        if (m.group_count == 0) {
                            out = cjq_str_copy(a, s + m.match_start, m.match_end - m.match_start);
                        } else {
                            out = cjq_arr_new(a, m.group_count);
                            for (uint32_t g = 0; g < m.group_count; ++g) {
                                if (m.groups[g].start >= 0) {
                                    cjq_arr_push(
                                        a, out,
                                        cjq_str_copy(a, s + m.groups[g].start,
                                                     (size_t)(m.groups[g].end - m.groups[g].start)));
                                } else {
                                    cjq_arr_push(a, out, cjq_null());
                                }
                            }
                        }
                        size_t ms = m.match_start;
                        size_t me = m.match_end;
                        re_match_free(&m);
                        if (!emit(out, udata)) return false;
                        off = (me > ms) ? me : advance_one_cp(s, slen, me);
                    }
                } else {
                    // splits/1
                    size_t off = 0;
                    size_t last = 0;
                    while (off <= slen) {
                        re_match_t m;
                        int rc = re_exec_next(st, re, s, slen, off, &m);
                        if (rc < 0) return false;
                        if (rc == 0) break;
                        size_t ms = m.match_start;
                        size_t me = m.match_end;
                        re_match_free(&m);
                        if (!emit(cjq_str_copy(a, s + last, ms - last), udata)) return false;
                        last = me;
                        off = (me > ms) ? me : advance_one_cp(s, slen, me);
                    }
                    if (!emit(cjq_str_copy(a, s + last, slen - last), udata)) return false;
                }
            }
            return true;
        }
    }

    // --- 2-argument Built-ins ---
    if (argc == 2) {
        if (name_eq(name, nlen, "IN")) {
            // Evaluate `s` outer and `src` inner (matching jq's `any(src == s; .)`)
            in2_ctx_t c = {
                .st = st, .env = env, .s_ast = args[0], .orig_input = input, .found = false};
            (void)eval_node(st, env, args[1], input, in2_src_cb, &c);
            if (st_aborted(st)) return false;
            return emit(cjq_bool(c.found), udata);
        }
        if (name_eq(name, nlen, "INDEX")) {
            index_stream_ctx_t ic = {
                .st = st, .env = env, .idx_ast = args[1], .dict = cjq_obj_new(a, 8)};
            if (!eval_node(st, env, args[0], input, index_stream_cb, &ic)) return false;
            return emit(ic.dict, udata);
        }
        if (name_eq(name, nlen, "JOIN")) {
            cjq_val_t idxs = cjq_null();
            if (!eval_collect(st, env, args[0], input, &idxs)) return false;
            if (idxs.u.arr->len == 0) return true;
            if (input.kind != CJQ_ARR && input.kind != CJQ_OBJ) {
                char tv[64];
                fmt_type_val(input, tv, sizeof(tv));
                return raise_err(st, "Cannot iterate over %s", tv);
            }
            uint32_t cnt = (input.kind == CJQ_ARR) ? input.u.arr->len : input.u.obj->len;
            for (uint32_t ii = 0; ii < idxs.u.arr->len; ++ii) {
                cjq_val_t idx_obj = idxs.u.arr->items[ii];
                cjq_val_t out = cjq_arr_new(a, cnt > 4 ? cnt : 4);
                for (uint32_t j = 0; j < cnt; ++j) {
                    cjq_val_t row =
                        (input.kind == CJQ_ARR) ? input.u.arr->items[j] : input.u.obj->pairs[j].val;
                    cjq_val_t keys = cjq_null();
                    if (!eval_collect(st, env, args[1], row, &keys)) return false;
                    for (uint32_t k = 0; k < keys.u.arr->len; ++k) {
                        cjq_val_t kv = keys.u.arr->items[k];
                        cjq_val_t matched = cjq_null();
                        if (idx_obj.kind == CJQ_OBJ && kv.kind == CJQ_STR) {
                            (void)cjq_obj_get(idx_obj, kv.u.str->ptr, kv.u.str->len, &matched);
                        }
                        cjq_val_t pair = cjq_arr_new(a, 2);
                        cjq_arr_push(a, pair, row);
                        cjq_arr_push(a, pair, matched);
                        cjq_arr_push(a, out, pair);
                    }
                }
                if (!emit(out, udata)) return false;
            }
            return true;
        }
        if (name_eq(name, nlen, "any") || name_eq(name, nlen, "all")) {
            bool is_all = (name[1] == 'l');
            any_all_ctx_t ac = {.st = st,
                                .env = env,
                                .cond_ast = args[1],
                                .is_all = is_all,
                                .result = is_all,
                                .decided = false};
            (void)eval_node(st, env, args[0], input, any_all_gen_cb, &ac);
            if (st_aborted(st)) return false;
            return emit(cjq_bool(ac.result), udata);
        }
        if (name_eq(name, nlen, "nth")) {
            cjq_val_t ns = cjq_null();
            if (!eval_collect(st, env, args[0], input, &ns)) return false;
            for (uint32_t i = 0; i < ns.u.arr->len; ++i) {
                cjq_val_t nv = ns.u.arr->items[i];
                int64_t idx = 0;
                if (nv.kind == CJQ_INT) {
                    idx = nv.u.i64;
                } else if (nv.kind == CJQ_NUM) {
                    double d = nv.u.num->d;
                    if (isnan(d) || d < 0.0) {
                        return raise_err(st, "nth doesn't support negative indices");
                    }
                    if (isinf(d) || d >= (double)INT64_MAX) continue;
                    idx = (int64_t)trunc(d);
                } else {
                    return raise_err(st, "nth index must be a number");
                }
                if (idx < 0) return raise_err(st, "nth doesn't support negative indices");
                nth_ctx_t nc = {.target = idx, .cur = 0, .found = false};
                (void)eval_node(st, env, args[1], input, nth_cb, &nc);
                if (st_aborted(st)) return false;
                if (nc.found && !emit(nc.val, udata)) return false;
            }
            return true;
        }
        if (name_eq(name, nlen, "limit")) {
            cjq_val_t ns = cjq_null();
            if (!eval_collect(st, env, args[0], input, &ns)) return false;
            for (uint32_t i = 0; i < ns.u.arr->len; ++i) {
                cjq_val_t nv = ns.u.arr->items[i];
                int64_t nlim = 0;
                if (nv.kind == CJQ_INT) {
                    nlim = nv.u.i64;
                } else if (nv.kind == CJQ_NUM) {
                    double d = nv.u.num->d;
                    if (isnan(d) || d < 0.0 || signbit(d)) {
                        return raise_err(st, "limit doesn't support negative count");
                    }
                    nlim = (isinf(d) || d >= (double)INT64_MAX) ? INT64_MAX : (int64_t)ceil(d);
                } else {
                    return raise_err(st, "limit count must be a number");
                }
                if (nlim < 0) return raise_err(st, "limit doesn't support negative count");
                if (nlim == 0) continue;
                limit_ctx_t lc = {
                    .remaining = nlim, .hit_limit = false, .emit = emit, .udata = udata};
                bool ok = eval_node(st, env, args[1], input, limit_cb, &lc);
                if (st_aborted(st)) return false;
                if (!ok && !lc.hit_limit) return false;
            }
            return true;
        }
        if (name_eq(name, nlen, "skip")) {
            skip_count_ctx_t scc = {.st = st,
                                    .env = env,
                                    .expr_ast = args[1],
                                    .input = input,
                                    .emit = emit,
                                    .udata = udata};
            return eval_node(st, env, args[0], input, skip_count_cb, &scc);
        }
        if (name_eq(name, nlen, "range")) {
            cjq_val_t as = cjq_null();
            if (!eval_collect(st, env, args[0], input, &as)) return false;
            if (as.u.arr->len == 0) return true;
            cjq_val_t bs = cjq_null();
            if (!eval_collect(st, env, args[1], input, &bs)) return false;
            for (uint32_t i = 0; i < as.u.arr->len; ++i) {
                for (uint32_t j = 0; j < bs.u.arr->len; ++j) {
                    cjq_val_t av = as.u.arr->items[i];
                    cjq_val_t bv = bs.u.arr->items[j];
                    if (!cjq_val_is_num(av) || !cjq_val_is_num(bv)) {
                        return raise_err(st, "Range bounds and step must be numeric");
                    }
                    if (av.kind == CJQ_INT && bv.kind == CJQ_INT) {
                        for (int64_t k = av.u.i64; k < bv.u.i64; ++k) {
                            if (!emit(cjq_int(k), udata)) return false;
                        }
                    } else {
                        double lo = cjq_val_as_double(av);
                        double hi = cjq_val_as_double(bv);
                        for (double k = lo; k < hi;) {
                            if (!emit(int_or_double_round(a, k), udata)) return false;
                            double nxt = k + 1.0;
                            if (nxt == k) break;
                            k = nxt;
                        }
                    }
                }
            }
            return true;
        }
        if (name_eq(name, nlen, "while")) {
            return eval_while_fn(st, env, args[0], args[1], input, emit, udata);
        }
        if (name_eq(name, nlen, "until")) {
            return eval_until_fn(st, env, args[0], args[1], input, emit, udata);
        }
        if (name_eq(name, nlen, "recurse")) {
            recurse_ctx_t rc = {.st = st,
                                .env = env,
                                .f_ast = args[0],
                                .cond_ast = args[1],
                                .emit = emit,
                                .udata = udata};
            return eval_recurse_fn(&rc, input);
        }
        if (name_eq(name, nlen, "setpath")) {
            cjq_val_t ps = cjq_null();
            cjq_val_t vs = cjq_null();
            if (!eval_collect(st, env, args[0], input, &ps)) return false;
            if (ps.u.arr->len == 0) return true;
            if (!eval_collect(st, env, args[1], input, &vs)) return false;
            if (vs.u.arr->len == 0) return true;
            for (uint32_t i = 0; i < ps.u.arr->len; ++i) {
                if (ps.u.arr->items[i].kind != CJQ_ARR) {
                    return raise_err(st, "path must be specified as an array");
                }
                for (uint32_t j = 0; j < vs.u.arr->len; ++j) {
                    cjq_val_t out = cjq_null();
                    if (!setpath_rec(st, input, ps.u.arr->items[i].u.arr, 0, vs.u.arr->items[j],
                                     &out)) {
                        return false;
                    }
                    if (!emit(out, udata)) return false;
                }
            }
            return true;
        }
        if (name_eq(name, nlen, "pow") || name_eq(name, nlen, "atan2") ||
            name_eq(name, nlen, "hypot") || name_eq(name, nlen, "fmod") ||
            name_eq(name, nlen, "fmax") || name_eq(name, nlen, "fmin") ||
            name_eq(name, nlen, "copysign") || name_eq(name, nlen, "fdim") ||
            name_eq(name, nlen, "remainder") || name_eq(name, nlen, "drem") ||
            name_eq(name, nlen, "nextafter") || name_eq(name, nlen, "nexttoward") ||
            name_eq(name, nlen, "ldexp") || name_eq(name, nlen, "scalbln") ||
            name_eq(name, nlen, "jn") || name_eq(name, nlen, "yn")) {
            math2_cb_ctx_t mc = {.st = st,
                                 .env = env,
                                 .rhs_ast = args[1],
                                 .input = input,
                                 .name = name,
                                 .nlen = nlen,
                                 .emit = emit,
                                 .udata = udata,
                                 .x = 0.0};
            return eval_node(st, env, args[0], input, math2_lhs_cb, &mc);
        }
        if (name_eq(name, nlen, "fma")) {
            cjq_val_t xs = cjq_null();
            cjq_val_t ys = cjq_null();
            cjq_val_t zs = cjq_null();
            if (!eval_collect(st, env, args[0], input, &xs)) return false;
            if (!eval_collect(st, env, args[1], input, &ys)) return false;
            if (!eval_collect(st, env, args[2], input, &zs)) return false;
            for (uint32_t i = 0; i < xs.u.arr->len; ++i) {
                for (uint32_t j = 0; j < ys.u.arr->len; ++j) {
                    for (uint32_t k = 0; k < zs.u.arr->len; ++k) {
                        cjq_val_t xv = xs.u.arr->items[i];
                        cjq_val_t yv = ys.u.arr->items[j];
                        cjq_val_t zv = zs.u.arr->items[k];
                        if (!cjq_val_is_num(xv) || !cjq_val_is_num(yv) || !cjq_val_is_num(zv)) {
                            return raise_err(st, "fma requires numeric arguments");
                        }
                        double r = fma(cjq_val_as_double(xv), cjq_val_as_double(yv),
                                       cjq_val_as_double(zv));
                        if (!emit(num_from_double(a, r), udata)) return false;
                    }
                }
            }
            return true;
        }
        if (name_eq(name, nlen, "sub") || name_eq(name, nlen, "gsub")) {
            return builtin_regex_sub(st, env, input, args[0], args[1], nullptr, name[0] == 'g',
                                     emit, udata);
        }
        if (name_eq(name, nlen, "test") || name_eq(name, nlen, "match") ||
            name_eq(name, nlen, "capture") || name_eq(name, nlen, "scan") ||
            name_eq(name, nlen, "split") || name_eq(name, nlen, "splits")) {
            if (input.kind != CJQ_STR) {
                return raise_err(st, "%s requires string input, got %s", name,
                                 cjq_val_type_name(input));
            }
            cjq_val_t pats = cjq_null();
            cjq_val_t flgs = cjq_null();
            if (!eval_collect(st, env, args[0], input, &pats)) return false;
            if (!eval_collect(st, env, args[1], input, &flgs)) return false;
            const char *s = input.u.str->ptr;
            size_t slen = input.u.str->len;
            for (uint32_t fi = 0; fi < flgs.u.arr->len; ++fi) {
                cjq_val_t fv = flgs.u.arr->items[fi];
                const char *fstr = "";
                size_t flen = 0;
                if (fv.kind == CJQ_STR) {
                    fstr = fv.u.str->ptr;
                    flen = fv.u.str->len;
                } else if (fv.kind != CJQ_NULL) {
                    return raise_err(st, "regex flags must be a string");
                }
                for (uint32_t pi = 0; pi < pats.u.arr->len; ++pi) {
                    cjq_val_t pv = pats.u.arr->items[pi];
                    if (pv.kind != CJQ_STR) return raise_err(st, "regex pattern must be a string");
                    compiled_re_t *re =
                        get_compiled_regex(st, pv.u.str->ptr, pv.u.str->len, fstr, flen);
                    if (re == nullptr) return false;
                    if (name_eq(name, nlen, "test")) {
                        re_match_t m;
                        int rc = re_exec_next(st, re, s, slen, 0, &m);
                        re_match_free(&m);
                        if (rc < 0) return false;
                        if (!emit(cjq_bool(rc > 0), udata)) return false;
                    } else if (name_eq(name, nlen, "match") || name_eq(name, nlen, "capture")) {
                        bool is_cap = (name[0] == 'c');
                        size_t off = 0;
                        while (off <= slen) {
                            re_match_t m;
                            int rc = re_exec_next(st, re, s, slen, off, &m);
                            if (rc < 0) return false;
                            if (rc == 0) break;
                            cjq_val_t out =
                                is_cap ? build_capture_obj(a, s, &m) : build_match_obj(a, s, &m);
                            size_t ms = m.match_start;
                            size_t me = m.match_end;
                            re_match_free(&m);
                            if (!emit(out, udata)) return false;
                            if (!re->global) break;
                            off = (me > ms) ? me : advance_one_cp(s, slen, me);
                        }
                    } else if (name_eq(name, nlen, "scan")) {
                        size_t off = 0;
                        while (off <= slen) {
                            re_match_t m;
                            int rc = re_exec_next(st, re, s, slen, off, &m);
                            if (rc < 0) return false;
                            if (rc == 0) break;
                            cjq_val_t out;
                            if (m.group_count == 0) {
                                out =
                                    cjq_str_copy(a, s + m.match_start, m.match_end - m.match_start);
                            } else {
                                out = cjq_arr_new(a, m.group_count);
                                for (uint32_t g = 0; g < m.group_count; ++g) {
                                    if (m.groups[g].start >= 0) {
                                        cjq_arr_push(
                                            a, out,
                                            cjq_str_copy(a, s + m.groups[g].start,
                                                         (size_t)(m.groups[g].end -
                                                                  m.groups[g].start)));
                                    } else {
                                        cjq_arr_push(a, out, cjq_null());
                                    }
                                }
                            }
                            size_t ms = m.match_start;
                            size_t me = m.match_end;
                            re_match_free(&m);
                            if (!emit(out, udata)) return false;
                            off = (me > ms) ? me : advance_one_cp(s, slen, me);
                        }
                    } else {
                        // split/2 or splits/2
                        bool is_arr = (nlen == 5);
                        cjq_val_t arr = is_arr ? cjq_arr_new(a, 8) : cjq_null();
                        size_t off = 0;
                        size_t last = 0;
                        while (off <= slen) {
                            re_match_t m;
                            int rc = re_exec_next(st, re, s, slen, off, &m);
                            if (rc < 0) return false;
                            if (rc == 0) break;
                            size_t ms = m.match_start;
                            size_t me = m.match_end;
                            re_match_free(&m);
                            cjq_val_t piece = cjq_str_copy(a, s + last, ms - last);
                            if (is_arr) cjq_arr_push(a, arr, piece);
                            else if (!emit(piece, udata)) return false;
                            last = me;
                            off = (me > ms) ? me : advance_one_cp(s, slen, me);
                        }
                        cjq_val_t tail = cjq_str_copy(a, s + last, slen - last);
                        if (is_arr) {
                            cjq_arr_push(a, arr, tail);
                            if (!emit(arr, udata)) return false;
                        } else {
                            if (!emit(tail, udata)) return false;
                        }
                    }
                }
            }
            return true;
        }
    }

    // --- 3-argument Built-ins ---
    if (argc == 3) {
        if (name_eq(name, nlen, "range")) {
            cjq_val_t as = cjq_null();
            cjq_val_t bs = cjq_null();
            cjq_val_t ss = cjq_null();
            if (!eval_collect(st, env, args[0], input, &as)) return false;
            if (!eval_collect(st, env, args[1], input, &bs)) return false;
            if (!eval_collect(st, env, args[2], input, &ss)) return false;
            for (uint32_t i = 0; i < as.u.arr->len; ++i) {
                for (uint32_t j = 0; j < bs.u.arr->len; ++j) {
                    for (uint32_t k = 0; k < ss.u.arr->len; ++k) {
                        cjq_val_t av = as.u.arr->items[i];
                        cjq_val_t bv = bs.u.arr->items[j];
                        cjq_val_t sv = ss.u.arr->items[k];
                        if (!cjq_val_is_num(av) || !cjq_val_is_num(bv) || !cjq_val_is_num(sv)) {
                            return raise_err(st, "Range bounds and step must be numeric");
                        }
                        if (av.kind == CJQ_INT && bv.kind == CJQ_INT && sv.kind == CJQ_INT) {
                            int64_t cur = av.u.i64;
                            int64_t lim = bv.u.i64;
                            int64_t step = sv.u.i64;
                            if (step == 0) continue;
                            while ((step > 0 && cur < lim) || (step < 0 && cur > lim)) {
                                if (!emit(cjq_int(cur), udata)) return false;
                                int64_t nxt = 0;
                                if (ckd_add(&nxt, cur, step)) break;
                                cur = nxt;
                            }
                        } else {
                            double cur = cjq_val_as_double(av);
                            double lim = cjq_val_as_double(bv);
                            double step = cjq_val_as_double(sv);
                            if (step == 0.0 || isnan(step)) continue;
                            while ((step > 0.0 && cur < lim) || (step < 0.0 && cur > lim)) {
                                if (!emit(int_or_double_round(a, cur), udata)) return false;
                                double nxt = cur + step;
                                if (nxt == cur) break;
                                cur = nxt;
                            }
                        }
                    }
                }
            }
            return true;
        }
        if (name_eq(name, nlen, "fma")) {
            cjq_val_t xs = cjq_null();
            cjq_val_t ys = cjq_null();
            cjq_val_t zs = cjq_null();
            if (!eval_collect(st, env, args[0], input, &xs)) return false;
            if (!eval_collect(st, env, args[1], input, &ys)) return false;
            if (!eval_collect(st, env, args[2], input, &zs)) return false;
            for (uint32_t i = 0; i < xs.u.arr->len; ++i) {
                for (uint32_t j = 0; j < ys.u.arr->len; ++j) {
                    for (uint32_t k = 0; k < zs.u.arr->len; ++k) {
                        cjq_val_t xv = xs.u.arr->items[i];
                        cjq_val_t yv = ys.u.arr->items[j];
                        cjq_val_t zv = zs.u.arr->items[k];
                        if (!cjq_val_is_num(xv) || !cjq_val_is_num(yv) || !cjq_val_is_num(zv)) {
                            return raise_err(st, "fma requires numeric arguments");
                        }
                        double r = fma(cjq_val_as_double(xv), cjq_val_as_double(yv),
                                       cjq_val_as_double(zv));
                        if (!emit(num_from_double(a, r), udata)) return false;
                    }
                }
            }
            return true;
        }
        if (name_eq(name, nlen, "sub") || name_eq(name, nlen, "gsub")) {
            return builtin_regex_sub(st, env, input, args[0], args[1], args[2], name[0] == 'g',
                                     emit, udata);
        }
        if (name_eq(name, nlen, "JOIN")) {
            cjq_val_t idxs = cjq_null();
            if (!eval_collect(st, env, args[0], input, &idxs)) return false;
            if (idxs.u.arr->len == 0) return true;
            cjq_val_t rows = cjq_null();
            if (!eval_collect(st, env, args[1], input, &rows)) return false;
            for (uint32_t ii = 0; ii < idxs.u.arr->len; ++ii) {
                cjq_val_t idx_obj = idxs.u.arr->items[ii];
                for (uint32_t j = 0; j < rows.u.arr->len; ++j) {
                    cjq_val_t row = rows.u.arr->items[j];
                    cjq_val_t keys = cjq_null();
                    if (!eval_collect(st, env, args[2], row, &keys)) return false;
                    for (uint32_t k = 0; k < keys.u.arr->len; ++k) {
                        cjq_val_t kv = keys.u.arr->items[k];
                        cjq_val_t matched = cjq_null();
                        if (idx_obj.kind == CJQ_OBJ && kv.kind == CJQ_STR) {
                            (void)cjq_obj_get(idx_obj, kv.u.str->ptr, kv.u.str->len, &matched);
                        }
                        cjq_val_t pair = cjq_arr_new(a, 2);
                        cjq_arr_push(a, pair, row);
                        cjq_arr_push(a, pair, matched);
                        if (!emit(pair, udata)) return false;
                    }
                }
            }
            return true;
        }
    }

    // --- 4-argument Built-ins ---
    if (argc == 4) {
        if (name_eq(name, nlen, "JOIN")) {
            cjq_val_t idxs = cjq_null();
            if (!eval_collect(st, env, args[0], input, &idxs)) return false;
            if (idxs.u.arr->len == 0) return true;
            cjq_val_t rows = cjq_null();
            if (!eval_collect(st, env, args[1], input, &rows)) return false;
            for (uint32_t ii = 0; ii < idxs.u.arr->len; ++ii) {
                cjq_val_t idx_obj = idxs.u.arr->items[ii];
                for (uint32_t j = 0; j < rows.u.arr->len; ++j) {
                    cjq_val_t row = rows.u.arr->items[j];
                    cjq_val_t keys = cjq_null();
                    if (!eval_collect(st, env, args[2], row, &keys)) return false;
                    for (uint32_t k = 0; k < keys.u.arr->len; ++k) {
                        cjq_val_t kv = keys.u.arr->items[k];
                        cjq_val_t matched = cjq_null();
                        if (idx_obj.kind == CJQ_OBJ && kv.kind == CJQ_STR) {
                            (void)cjq_obj_get(idx_obj, kv.u.str->ptr, kv.u.str->len, &matched);
                        }
                        cjq_val_t pair = cjq_arr_new(a, 2);
                        cjq_arr_push(a, pair, row);
                        cjq_arr_push(a, pair, matched);
                        if (!eval_node(st, env, args[3], pair, emit, udata)) return false;
                    }
                }
            }
            return true;
        }
    }

    return raise_err(st, "unknown function %.*s/%u", (int)nlen, name, argc);
}

// ============================================================================
// Core AST Node Evaluation Callbacks
// ============================================================================

typedef struct {
    eval_state_t *st;
    eval_env_t env;
    const cjq_ast_t *rhs;
    cjq_emit_fn emit;
    void *udata;
} pipe_cb_ctx_t;

static bool pipe_cb(cjq_val_t v, void *udata) {
    pipe_cb_ctx_t *pc = (pipe_cb_ctx_t *)udata;
    return eval_node(pc->st, pc->env, pc->rhs, v, pc->emit, pc->udata);
}

typedef struct {
    eval_state_t *st;
    const char *name;
    uint32_t len;
    bool optional;
    cjq_emit_fn emit;
    void *udata;
} field_cb_ctx_t;

static bool field_cb(cjq_val_t base_v, void *udata) {
    field_cb_ctx_t *fc = (field_cb_ctx_t *)udata;
    if (base_v.kind == CJQ_NULL) {
        return fc->emit(cjq_null(), fc->udata);
    }
    if (base_v.kind == CJQ_OBJ) {
        cjq_val_t out = cjq_null();
        (void)cjq_obj_get(base_v, fc->name, fc->len, &out);
        return fc->emit(out, fc->udata);
    }
    if (fc->optional) {
        return true;
    }
    return raise_err(fc->st, "Cannot index %s with string (\"%.*s\")", cjq_val_type_name(base_v),
                     (int)fc->len, fc->name);
}

typedef struct {
    eval_state_t *st;
    eval_env_t env;
    const cjq_ast_t *idx_ast;
    cjq_val_t orig_input;
    bool optional;
    cjq_emit_fn emit;
    void *udata;
} index_cb_ctx_t;

typedef struct {
    index_cb_ctx_t *ic;
    cjq_val_t base_v;
} index_inner_ctx_t;

static bool index_val_cb(cjq_val_t iv, void *udata) {
    index_inner_ctx_t *in = (index_inner_ctx_t *)udata;
    index_cb_ctx_t *ic = in->ic;
    cjq_val_t bv = in->base_v;

    if (bv.kind == CJQ_NULL) {
        if (iv.kind == CJQ_STR || cjq_val_is_num(iv)) {
            return ic->emit(cjq_null(), ic->udata);
        }
        if (ic->optional) return true;
        char ts[64];
        fmt_type_val(iv, ts, sizeof(ts));
        return raise_err(ic->st, "Cannot index null with %s", ts);
    }
    if (bv.kind == CJQ_OBJ) {
        if (iv.kind != CJQ_STR) {
            if (ic->optional) return true;
            char ts[64];
            fmt_type_val(iv, ts, sizeof(ts));
            return raise_err(ic->st, "Cannot index object with %s", ts);
        }
        cjq_val_t out = cjq_null();
        (void)cjq_obj_get(bv, iv.u.str->ptr, iv.u.str->len, &out);
        return ic->emit(out, ic->udata);
    }
    if (bv.kind == CJQ_ARR) {
        if (!cjq_val_is_num(iv)) {
            if (ic->optional) return true;
            char ts[64];
            fmt_type_val(iv, ts, sizeof(ts));
            return raise_err(ic->st, "Cannot index array with %s", ts);
        }
        int64_t idx = 0;
        if (!val_to_i64_floor(iv, &idx)) {
            return ic->emit(cjq_null(), ic->udata);
        }
        int64_t len = (int64_t)bv.u.arr->len;
        if (idx < 0) idx += len;
        cjq_val_t out = (idx >= 0 && idx < len) ? bv.u.arr->items[idx] : cjq_null();
        return ic->emit(out, ic->udata);
    }
    if (ic->optional) return true;
    char ts[64];
    fmt_type_val(iv, ts, sizeof(ts));
    return raise_err(ic->st, "Cannot index %s with %s", cjq_val_type_name(bv), ts);
}

static bool index_base_cb(cjq_val_t bv, void *udata) {
    index_cb_ctx_t *ic = (index_cb_ctx_t *)udata;
    index_inner_ctx_t inner = {.ic = ic, .base_v = bv};
    const cjq_ast_t *ia = ic->idx_ast;
    if (CJQ_LIKELY(ia != nullptr)) {
        if (ia->kind == CJQ_AST_LIT) {
            return index_val_cb(ia->u.lit, &inner);
        }
        if (ia->kind == CJQ_AST_UNOP && ia->u.unop.arg != nullptr &&
            ia->u.unop.arg->kind == CJQ_AST_LIT && ia->u.unop.arg->u.lit.kind == CJQ_INT &&
            ia->u.unop.arg->u.lit.u.i64 > 0) {
            return index_val_cb(cjq_int(-ia->u.unop.arg->u.lit.u.i64), &inner);
        }
    }
    return eval_node(ic->st, ic->env, ia, ic->orig_input, index_val_cb, &inner);
}

typedef struct {
    eval_state_t *st;
    eval_env_t env;
    const cjq_ast_t *start_ast;
    const cjq_ast_t *end_ast;
    cjq_val_t orig_input;
    bool optional;
    cjq_emit_fn emit;
    void *udata;
} slice_cb_ctx_t;

static bool slice_base_cb(cjq_val_t bv, void *udata) {
    slice_cb_ctx_t *sc = (slice_cb_ctx_t *)udata;
    cjq_arena_t *a = sc->st->ctx->arena;

    cjq_val_t starts = cjq_arr_new(a, 1);
    cjq_val_t ends = cjq_arr_new(a, 1);
    if (sc->start_ast != nullptr) {
        if (!eval_collect(sc->st, sc->env, sc->start_ast, sc->orig_input, &starts)) return false;
    } else {
        cjq_arr_push(a, starts, cjq_null());
    }
    if (sc->end_ast != nullptr) {
        if (!eval_collect(sc->st, sc->env, sc->end_ast, sc->orig_input, &ends)) return false;
    } else {
        cjq_arr_push(a, ends, cjq_null());
    }

    for (uint32_t j = 0; j < ends.u.arr->len; ++j) {
        for (uint32_t i = 0; i < starts.u.arr->len; ++i) {
            cjq_val_t sv = starts.u.arr->items[i];
            cjq_val_t ev = ends.u.arr->items[j];
            bool hs = (sv.kind != CJQ_NULL);
            bool he = (ev.kind != CJQ_NULL);
            if (hs && sv.kind == CJQ_NUM && isnan(sv.u.num->d)) {
                hs = false;
            }
            if (he && ev.kind == CJQ_NUM && isnan(ev.u.num->d)) {
                he = false;
            }
            if ((hs && !cjq_val_is_num(sv)) || (he && !cjq_val_is_num(ev))) {
                if (sc->optional) continue;
                return raise_err(sc->st, "Start and end indices of a slice must be numbers");
            }
            if (bv.kind == CJQ_NULL) {
                if (!sc->emit(cjq_null(), sc->udata)) return false;
            } else if (bv.kind == CJQ_ARR || bv.kind == CJQ_STR) {
                int64_t len = (bv.kind == CJQ_ARR)
                                  ? (int64_t)bv.u.arr->len
                                  : (int64_t)utf8_cp_count(bv.u.str->ptr, bv.u.str->len);
                int64_t s = 0;
                int64_t e = len;
                if (hs) {
                    if (sv.kind == CJQ_INT) {
                        s = sv.u.i64 < 0 ? sv.u.i64 + len : sv.u.i64;
                    } else {
                        double sd = sv.u.num->d;
                        if (sd < 0.0) sd += (double)len;
                        if (sd <= 0.0) s = 0;
                        else if (sd >= (double)len) s = len;
                        else s = (int64_t)floor(sd);
                    }
                }
                if (he) {
                    if (ev.kind == CJQ_INT) {
                        e = ev.u.i64 < 0 ? ev.u.i64 + len : ev.u.i64;
                    } else {
                        double ed = ev.u.num->d;
                        if (ed < 0.0) ed += (double)len;
                        if (ed <= 0.0) e = 0;
                        else if (ed >= (double)len) e = len;
                        else e = (int64_t)ceil(ed);
                    }
                }
                if (s < 0) s = 0;
                if (s > len) s = len;
                if (e < 0) e = 0;
                if (e > len) e = len;
                if (e < s) e = s;
                if (bv.kind == CJQ_ARR) {
                    cjq_val_t sub = cjq_arr_new(a, (uint32_t)(e - s));
                    for (int64_t k = s; k < e; ++k) {
                        cjq_arr_push(a, sub, bv.u.arr->items[k]);
                    }
                    if (!sc->emit(sub, sc->udata)) return false;
                } else {
                    size_t bs = utf8_byte_offset(bv.u.str->ptr, bv.u.str->len, (size_t)s);
                    size_t be = utf8_byte_offset(bv.u.str->ptr, bv.u.str->len, (size_t)e);
                    if (!sc->emit(cjq_str_copy(a, bv.u.str->ptr + bs, be - bs), sc->udata)) {
                        return false;
                    }
                }
            } else {
                if (sc->optional) continue;
                return raise_err(sc->st, "Cannot slice %s", cjq_val_type_name(bv));
            }
        }
    }
    return true;
}

typedef struct {
    eval_state_t *st;
    bool optional;
    cjq_emit_fn emit;
    void *udata;
} iter_cb_ctx_t;

static bool iter_cb(cjq_val_t bv, void *udata) {
    iter_cb_ctx_t *ic = (iter_cb_ctx_t *)udata;
    if (bv.kind == CJQ_ARR) {
        for (uint32_t i = 0; i < bv.u.arr->len; ++i) {
            if (!ic->emit(bv.u.arr->items[i], ic->udata)) return false;
        }
        return true;
    }
    if (bv.kind == CJQ_OBJ) {
        for (uint32_t i = 0; i < bv.u.obj->len; ++i) {
            if (!ic->emit(bv.u.obj->pairs[i].val, ic->udata)) return false;
        }
        return true;
    }
    if (ic->optional) return true;
    char tv[64];
    fmt_type_val(bv, tv, sizeof(tv));
    return raise_err(ic->st, "Cannot iterate over %s", tv);
}

// Object constructor Cartesian product (lazy streaming for both key and value!)
static bool eval_obj_entries_rec(eval_state_t *st, eval_env_t env, const cjq_obj_entry_t *entries,
                                 uint32_t count, uint32_t idx, cjq_val_t input, cjq_val_t cur_obj,
                                 cjq_emit_fn emit, void *udata);

typedef struct {
    eval_state_t *st;
    eval_env_t env;
    const cjq_obj_entry_t *entries;
    uint32_t count;
    uint32_t idx;
    cjq_val_t input;
    cjq_val_t cur_obj;
    cjq_val_t cur_key;
    cjq_emit_fn emit;
    void *udata;
} obj_entry_stream_ctx_t;

static bool obj_entry_val_cb(cjq_val_t vv, void *udata) {
    obj_entry_stream_ctx_t *oc = (obj_entry_stream_ctx_t *)udata;
    cjq_val_t kv = oc->cur_key;
    if (kv.kind != CJQ_STR) {
        return raise_err(oc->st, "Cannot use %s as object key", cjq_val_type_name(kv));
    }
    cjq_arena_t *a = oc->st->ctx->arena;
    cjq_val_t next_obj = obj_shallow_clone(a, oc->cur_obj);
    cjq_obj_set(a, next_obj, kv.u.str->ptr, kv.u.str->len, vv);
    return eval_obj_entries_rec(oc->st, oc->env, oc->entries, oc->count, oc->idx + 1, oc->input,
                                next_obj, oc->emit, oc->udata);
}

static bool obj_entry_key_cb(cjq_val_t kv, void *udata) {
    obj_entry_stream_ctx_t *oc = (obj_entry_stream_ctx_t *)udata;
    const cjq_obj_entry_t *ent = &oc->entries[oc->idx];
    if (ent->val == nullptr) {
        if (kv.kind != CJQ_STR) {
            return raise_err(oc->st, "Cannot use %s as object key", cjq_val_type_name(kv));
        }
        cjq_val_t vv = cjq_null();
        if (oc->input.kind == CJQ_OBJ) {
            (void)cjq_obj_get(oc->input, kv.u.str->ptr, kv.u.str->len, &vv);
        } else if (oc->input.kind != CJQ_NULL) {
            return raise_err(oc->st, "Cannot index %s with string \"%.*s\"",
                             cjq_val_type_name(oc->input), (int)kv.u.str->len, kv.u.str->ptr);
        }
        cjq_arena_t *a = oc->st->ctx->arena;
        cjq_val_t next_obj = obj_shallow_clone(a, oc->cur_obj);
        cjq_obj_set(a, next_obj, kv.u.str->ptr, kv.u.str->len, vv);
        return eval_obj_entries_rec(oc->st, oc->env, oc->entries, oc->count, oc->idx + 1,
                                    oc->input, next_obj, oc->emit, oc->udata);
    }
    oc->cur_key = kv;
    return eval_node(oc->st, oc->env, ent->val, oc->input, obj_entry_val_cb, oc);
}

static bool eval_obj_entries_rec(eval_state_t *st, eval_env_t env, const cjq_obj_entry_t *entries,
                                 uint32_t count, uint32_t idx, cjq_val_t input, cjq_val_t cur_obj,
                                 cjq_emit_fn emit, void *udata) {
    cjq_arena_t *a = st->ctx->arena;
    if (idx >= count) {
        return emit(cur_obj, udata);
    }

    const cjq_obj_entry_t *ent = &entries[idx];
    if (ent->key_is_var) {
        // {$a} -> key is "a", value is $a
        const char *k = ent->key->u.lit.u.str->ptr;
        uint32_t klen = ent->key->u.lit.u.str->len;
        cjq_val_t v = cjq_null();
        bool found = false;
        for (cjq_var_bind_t *vb = env.vars; vb != nullptr; vb = vb->prev) {
            if (vb->len == klen && memcmp(vb->name, k, klen) == 0) {
                v = vb->val;
                found = true;
                break;
            }
        }
        if (!found && klen == 7 && memcmp(k, "__loc__", 7) == 0) {
            v = cjq_obj_new(a, 2);
            cjq_obj_set(a, v, "file", 4, cjq_str_view(a, "<top-level>", 11));
            cjq_obj_set(a, v, "line", 4, cjq_int(1));
            found = true;
        }
        if (!found) {
            if (klen == 3 && memcmp(k, "ENV", 3) == 0) {
                v = build_env_obj(a);
            } else {
                return raise_err(st, "$%.*s is not defined", (int)klen, k);
            }
        }
        cjq_val_t next_obj = obj_shallow_clone(a, cur_obj);
        cjq_obj_set(a, next_obj, k, klen, v);
        return eval_obj_entries_rec(st, env, entries, count, idx + 1, input, next_obj, emit, udata);
    }

    obj_entry_stream_ctx_t oc = {.st = st,
                                 .env = env,
                                 .entries = entries,
                                 .count = count,
                                 .idx = idx,
                                 .input = input,
                                 .cur_obj = cur_obj,
                                 .cur_key = cjq_null(),
                                 .emit = emit,
                                 .udata = udata};
    return eval_node(st, env, ent->key, input, obj_entry_key_cb, &oc);
}

// String interpolation Cartesian product
static bool eval_interp_rec(eval_state_t *st, eval_env_t env, cjq_ast_t *const *parts,
                            uint32_t count, uint32_t idx, cjq_val_t input, const char *fmt_name,
                            size_t fmt_len, cjq_buf_t *acc, cjq_emit_fn emit, void *udata) {
    if (idx >= count) {
        cjq_val_t sv =
            cjq_str_copy(st->ctx->arena, acc->data != nullptr ? acc->data : "", acc->len);
        return emit(sv, udata);
    }

    size_t saved = acc->len;
    // Even indices are literal string chunks (unformatted); odd indices are interpolated exprs
    if ((idx & 1U) == 0 && parts[idx]->kind == CJQ_AST_LIT && parts[idx]->u.lit.kind == CJQ_STR) {
        if (parts[idx]->u.lit.u.str->len > 0) {
            cjq_buf_append(acc, parts[idx]->u.lit.u.str->ptr, parts[idx]->u.lit.u.str->len);
        }
        bool ok = eval_interp_rec(st, env, parts, count, idx + 1, input, fmt_name, fmt_len, acc,
                                  emit, udata);
        acc->len = saved;
        return ok;
    }

    cjq_val_t vals = cjq_null();
    if (!eval_collect(st, env, parts[idx], input, &vals)) return false;

    for (uint32_t i = 0; i < vals.u.arr->len; ++i) {
        cjq_val_t formatted = cjq_null();
        if (!apply_format(st, fmt_name, fmt_len, vals.u.arr->items[i], &formatted)) {
            acc->len = saved;
            return false;
        }
        acc->len = saved;
        if (formatted.kind == CJQ_STR && formatted.u.str->len > 0) {
            cjq_buf_append(acc, formatted.u.str->ptr, formatted.u.str->len);
        }
        if (!eval_interp_rec(st, env, parts, count, idx + 1, input, fmt_name, fmt_len, acc, emit,
                             udata)) {
            acc->len = saved;
            return false;
        }
    }
    acc->len = saved;
    return true;
}

typedef struct {
    eval_state_t *st;
    eval_env_t env;
    const cjq_ast_t *rhs;
    cjq_val_t orig_input;
    bool is_or;
    cjq_emit_fn emit;
    void *udata;
} logic_cb_ctx_t;

static bool logic_rhs_cb(cjq_val_t rv, void *udata) {
    logic_cb_ctx_t *lc = (logic_cb_ctx_t *)udata;
    return lc->emit(cjq_bool(cjq_val_truthy(rv)), lc->udata);
}

static bool logic_lhs_cb(cjq_val_t lv, void *udata) {
    logic_cb_ctx_t *lc = (logic_cb_ctx_t *)udata;
    bool t = cjq_val_truthy(lv);
    if (!lc->is_or && !t) {
        return lc->emit(cjq_bool(false), lc->udata);
    }
    if (lc->is_or && t) {
        return lc->emit(cjq_bool(true), lc->udata);
    }
    return eval_node(lc->st, lc->env, lc->rhs, lc->orig_input, logic_rhs_cb, lc);
}

typedef struct {
    bool emitted_truthy;
    cjq_emit_fn emit;
    void *udata;
} alt_cb_ctx_t;

static bool alt_lhs_cb(cjq_val_t lv, void *udata) {
    alt_cb_ctx_t *ac = (alt_cb_ctx_t *)udata;
    if (cjq_val_truthy(lv)) {
        ac->emitted_truthy = true;
        return ac->emit(lv, ac->udata);
    }
    return true;
}

typedef struct {
    eval_state_t *st;
    eval_env_t env;
    const cjq_ast_t *then_br;
    const cjq_ast_t *else_br;
    cjq_val_t orig_input;
    cjq_emit_fn emit;
    void *udata;
} if_cb_ctx_t;

static bool if_cond_cb(cjq_val_t cv, void *udata) {
    if_cb_ctx_t *ic = (if_cb_ctx_t *)udata;
    const cjq_ast_t *br = cjq_val_truthy(cv) ? ic->then_br : ic->else_br;
    return eval_node(ic->st, ic->env, br, ic->orig_input, ic->emit, ic->udata);
}

typedef struct {
    eval_state_t *st;
    eval_env_t env;
    const cjq_pat_t *pat;
    cjq_val_t orig_input;
    const cjq_ast_t *body;
    cjq_emit_fn emit;
    void *udata;
} as_cb_ctx_t;

typedef struct {
    cjq_emit_fn emit;
    void *udata;
    bool downstream_failed;
} try_emit_ctx_t;

static bool try_body_emit_cb(cjq_val_t v, void *udata) {
    try_emit_ctx_t *tc = (try_emit_ctx_t *)udata;
    if (!tc->emit(v, tc->udata)) {
        tc->downstream_failed = true;
        return false;
    }
    return true;
}

static bool as_expr_cb(cjq_val_t v, void *udata) {
    as_cb_ctx_t *ac = (as_cb_ctx_t *)udata;
    return bind_pattern_and_eval(ac->st, ac->env, ac->pat, v, ac->orig_input, ac->body, ac->emit,
                                 ac->udata);
}

typedef struct {
    eval_state_t *st;
    const cjq_ast_t *update_ast;
    cjq_val_t acc;
    bool updated;
} reduce_step_ctx_t;

static bool reduce_update_cb(cjq_val_t nv, void *udata) {
    reduce_step_ctx_t *rs = (reduce_step_ctx_t *)udata;
    rs->acc = nv;
    rs->updated = true;
    return true;
}

static bool reduce_pat_action(eval_env_t bound_env, void *udata) {
    reduce_step_ctx_t *rs = (reduce_step_ctx_t *)udata;
    rs->updated = false;
    bool ok = eval_node(rs->st, bound_env, rs->update_ast, rs->acc, reduce_update_cb, rs);
    if (ok && !rs->updated) {
        rs->acc = cjq_null();
    }
    return ok;
}

typedef struct {
    eval_state_t *st;
    eval_env_t env;
    const cjq_pat_t *pat;
    cjq_val_t orig_input;
    reduce_step_ctx_t *step;
} reduce_item_ctx_t;

static bool reduce_item_cb(cjq_val_t item, void *udata) {
    reduce_item_ctx_t *ri = (reduce_item_ctx_t *)udata;
    return bind_pattern_cb(ri->st, ri->env, ri->pat, item, ri->orig_input, reduce_pat_action,
                           ri->step);
}

typedef struct {
    eval_state_t *st;
    const cjq_ast_t *update_ast;
    const cjq_ast_t *extract_ast;
    cjq_val_t acc;
    bool updated;
    eval_env_t cur_bound_env;
    cjq_emit_fn emit;
    void *udata;
} foreach_step_ctx_t;

static bool foreach_update_cb(cjq_val_t nv, void *udata) {
    foreach_step_ctx_t *fs = (foreach_step_ctx_t *)udata;
    fs->acc = nv;
    fs->updated = true;
    if (fs->extract_ast != nullptr) {
        return eval_node(fs->st, fs->cur_bound_env, fs->extract_ast, nv, fs->emit, fs->udata);
    }
    return fs->emit(nv, fs->udata);
}

static bool foreach_pat_action(eval_env_t bound_env, void *udata) {
    foreach_step_ctx_t *fs = (foreach_step_ctx_t *)udata;
    fs->cur_bound_env = bound_env;
    fs->updated = false;
    bool ok = eval_node(fs->st, bound_env, fs->update_ast, fs->acc, foreach_update_cb, fs);
    if (ok && !fs->updated) {
        fs->acc = cjq_null();
    }
    return ok;
}

typedef struct {
    eval_state_t *st;
    eval_env_t env;
    const cjq_pat_t *pat;
    cjq_val_t orig_input;
    foreach_step_ctx_t *step;
} foreach_item_ctx_t;

static bool foreach_item_cb(cjq_val_t item, void *udata) {
    foreach_item_ctx_t *fi = (foreach_item_ctx_t *)udata;
    return bind_pattern_cb(fi->st, fi->env, fi->pat, item, fi->orig_input, foreach_pat_action,
                           fi->step);
}

static bool eval_assign(eval_state_t *st, eval_env_t env, const cjq_ast_t *ast, cjq_val_t input,
                        cjq_emit_fn emit, void *udata) {
    cjq_arena_t *a = st->ctx->arena;
    cjq_assign_op_t op = ast->u.assign.op;

    if (op == CJQ_ASSIGN_UPDATE) {
        // O(n) fast path for `.[] |= rhs` (avoids O(n^2) shallow cloning per element!)
        const cjq_ast_t *pa = ast->u.assign.path;
        if (pa->kind == CJQ_AST_ITER &&
            (pa->u.iter.base == nullptr || pa->u.iter.base->kind == CJQ_AST_IDENTITY)) {
            if (input.kind == CJQ_ARR) {
                uint32_t n = input.u.arr->len;
                cjq_val_t out = cjq_arr_new(a, n > 4 ? n : 4);
                for (uint32_t i = 0; i < n; ++i) {
                    first_ctx_t fc = {0};
                    (void)eval_node(st, env, ast->u.assign.rhs, input.u.arr->items[i], first_cb,
                                    &fc);
                    if (st_aborted(st)) return false;
                    if (fc.found) {
                        cjq_arr_push(a, out, fc.val);
                    }
                }
                return emit(out, udata);
            }
            if (input.kind == CJQ_OBJ) {
                uint32_t n = input.u.obj->len;
                cjq_val_t out = cjq_obj_new(a, n > 4 ? n : 4);
                for (uint32_t i = 0; i < n; ++i) {
                    const cjq_kv_t *kv = &input.u.obj->pairs[i];
                    first_ctx_t fc = {0};
                    (void)eval_node(st, env, ast->u.assign.rhs, kv->val, first_cb, &fc);
                    if (st_aborted(st)) return false;
                    if (fc.found) {
                        cjq_obj_set(a, out, kv->key, kv->key_len, fc.val);
                    }
                }
                return emit(out, udata);
            }
        }

        cjq_val_t paths = cjq_null();
        if (!eval_collect_paths(st, env, ast->u.assign.path, input, &paths)) return false;

        cjq_val_t cur = input;
        cjq_val_t to_delete = cjq_arr_new(a, 4);

        for (uint32_t i = 0; i < paths.u.arr->len; ++i) {
            cjq_val_t p = paths.u.arr->items[i];
            cjq_val_t old_v = cjq_null();
            if (!getpath_impl(st, cur, p, &old_v)) return false;
            first_ctx_t fc = {0};
            (void)eval_node(st, env, ast->u.assign.rhs, old_v, first_cb, &fc);
            if (st_aborted(st)) return false;
            if (!fc.found) {
                cjq_arr_push(a, to_delete, p);
            } else {
                cjq_val_t nxt = cjq_null();
                if (!setpath_rec(st, cur, p.u.arr, 0, fc.val, &nxt)) return false;
                cur = nxt;
            }
        }
        if (to_delete.u.arr->len > 0) {
            cjq_val_t nxt = cjq_null();
            if (!delpaths_impl(st, cur, to_delete, &nxt)) return false;
            cur = nxt;
        }
        return emit(cur, udata);
    }

    // SET (=) and compound (+=, -=, *=, /=, %=, //=) evaluate rhs on original input first
    cjq_val_t rvals = cjq_null();
    if (!eval_collect(st, env, ast->u.assign.rhs, input, &rvals)) return false;
    if (rvals.u.arr->len == 0) return true;
    cjq_val_t paths = cjq_null();
    if (!eval_collect_paths(st, env, ast->u.assign.path, input, &paths)) return false;

    for (uint32_t ri = 0; ri < rvals.u.arr->len; ++ri) {
        cjq_val_t rv = rvals.u.arr->items[ri];
        cjq_val_t cur = input;
        for (uint32_t pi = 0; pi < paths.u.arr->len; ++pi) {
            cjq_val_t p = paths.u.arr->items[pi];
            cjq_val_t new_v = rv;
            if (op != CJQ_ASSIGN_SET) {
                cjq_val_t old_v = cjq_null();
                if (!getpath_impl(st, cur, p, &old_v)) return false;
                if (op == CJQ_ASSIGN_ALT) {
                    new_v = cjq_val_truthy(old_v) ? old_v : rv;
                } else {
                    cjq_binop_t bop = CJQ_OP_ADD;
                    if (op == CJQ_ASSIGN_SUB) bop = CJQ_OP_SUB;
                    else if (op == CJQ_ASSIGN_MUL) bop = CJQ_OP_MUL;
                    else if (op == CJQ_ASSIGN_DIV) bop = CJQ_OP_DIV;
                    else if (op == CJQ_ASSIGN_MOD) bop = CJQ_OP_MOD;
                    if (!apply_binop_values(st, bop, old_v, rv, &new_v)) return false;
                }
            }
            cjq_val_t nxt = cjq_null();
            if (!setpath_rec(st, cur, p.u.arr, 0, new_v, &nxt)) return false;
            cur = nxt;
        }
        if (!emit(cur, udata)) return false;
    }
    return true;
}

typedef struct {
    eval_state_t *st;
    eval_env_t env;
    cjq_binop_t op;
    const cjq_ast_t *lhs_ast;
    cjq_val_t orig_input;
    cjq_val_t rv;
    cjq_emit_fn emit;
    void *udata;
} binop_stream_ctx_t;

static bool binop_lhs_cb(cjq_val_t lv, void *udata) {
    binop_stream_ctx_t *bc = (binop_stream_ctx_t *)udata;
    cjq_val_t res = cjq_null();
    if (!apply_binop_values(bc->st, bc->op, lv, bc->rv, &res)) {
        return false;
    }
    return bc->emit(res, bc->udata);
}

static bool binop_rhs_cb(cjq_val_t rv, void *udata) {
    binop_stream_ctx_t *bc = (binop_stream_ctx_t *)udata;
    bc->rv = rv;
    return eval_node(bc->st, bc->env, bc->lhs_ast, bc->orig_input, binop_lhs_cb, bc);
}

// ============================================================================
// Hot-Path Evaluator Fusions:
//   - `[expr] | length` and `map(f) | length` zero-allocation streaming count
//   - Fused `to_entries[]` streaming (zero outer array, zero per-entry alloc on filter)
//   - Monomorphic shape-cached field lookup & inline fast pipeline loop
// ============================================================================

CJQ_INLINE bool has_user_fn(const cjq_fn_bind_t *fns, const char *name, uint32_t nlen,
                            uint32_t argc) {
    if (CJQ_LIKELY(fns == nullptr)) {
        return false;
    }
    for (const cjq_fn_bind_t *f = fns; f != nullptr; f = f->prev) {
        if (f->name_len == nlen && f->param_count == argc && memcmp(f->name, name, nlen) == 0) {
            return true;
        }
    }
    return false;
}

CJQ_INLINE bool is_builtin_call(const cjq_ast_t *node, const cjq_fn_bind_t *fns, const char *name,
                                uint32_t nlen, uint32_t argc) {
    return node != nullptr && node->kind == CJQ_AST_CALL && !node->optional &&
           node->u.call.arg_count == argc && node->u.call.name_len == nlen &&
           memcmp(node->u.call.name, name, nlen) == 0 && !has_user_fn(fns, name, nlen, argc);
}

static bool count_emit_cb(cjq_val_t v, void *udata) {
    (void)v;
    (*(uint64_t *)udata)++;
    return true;
}

// Fast inline byte equality avoiding libc memcmp call overhead for short JSON keys.
CJQ_INLINE bool cjq_key_eq_fast(const char *a, const char *b, uint32_t len) {
    if (len == 0) return true;
    if (len == 1) return a[0] == b[0];
    if (len == 2) {
        uint16_t x, y;
        memcpy(&x, a, 2);
        memcpy(&y, b, 2);
        return x == y;
    }
    if (len == 3) {
        uint16_t x, y;
        memcpy(&x, a, 2);
        memcpy(&y, b, 2);
        return x == y && a[2] == b[2];
    }
    if (len <= 8) {
        uint32_t x0, y0, x1, y1;
        memcpy(&x0, a, 4);
        memcpy(&y0, b, 4);
        memcpy(&x1, a + len - 4, 4);
        memcpy(&y1, b + len - 4, 4);
        return x0 == y0 && x1 == y1;
    }
    return memcmp(a, b, len) == 0;
}

// Monomorphic inline-cached object field lookup: checks last-seen pair index first.
CJQ_INLINE bool obj_get_hinted(const cjq_obj_t *o, const char *key, uint32_t klen, uint32_t *hint,
                               cjq_val_t *out) {
    uint32_t len = o->len;
    if (CJQ_UNLIKELY(len == 0)) {
        *out = cjq_null();
        return false;
    }
    uint32_t h = *hint;
    if (CJQ_LIKELY(h < len)) {
        const cjq_kv_t *kv = &o->pairs[h];
        if (CJQ_LIKELY(kv->key_len == klen && cjq_key_eq_fast(kv->key, key, klen))) {
            *out = kv->val;
            return true;
        }
    }
    if (o->index != nullptr) {
        cjq_val_t obj_v = {.kind = CJQ_OBJ, .u.obj = (cjq_obj_t *)o};
        if (cjq_obj_get(obj_v, key, klen, out)) {
            return true;
        }
        *out = cjq_null();
        return false;
    }
    for (uint32_t i = 0; i < len; ++i) {
        const cjq_kv_t *kv = &o->pairs[i];
        if (kv->key_len == klen && cjq_key_eq_fast(kv->key, key, klen)) {
            *hint = i;
            *out = kv->val;
            return true;
        }
    }
    *out = cjq_null();
    return false;
}

// Returns true iff `ast` is a pure at-most-1-output expression eligible for direct inline eval.
static bool is_fast_single_expr(const cjq_ast_t *ast, const cjq_fn_bind_t *fns, uint32_t depth) {
    if (ast == nullptr || depth > 12) {
        return false;
    }
    switch (ast->kind) {
    case CJQ_AST_IDENTITY:
    case CJQ_AST_LIT:
        return !ast->optional;
    case CJQ_AST_FIELD:
        return ast->u.field.base == nullptr ||
               is_fast_single_expr(ast->u.field.base, fns, depth + 1);
    case CJQ_AST_INDEX:
        if (ast->u.index.idx == nullptr || ast->u.index.idx->kind != CJQ_AST_LIT ||
            ast->u.index.idx->optional) {
            return false;
        }
        if (ast->u.index.idx->u.lit.kind != CJQ_INT && ast->u.index.idx->u.lit.kind != CJQ_STR) {
            return false;
        }
        return ast->u.index.base == nullptr ||
               is_fast_single_expr(ast->u.index.base, fns, depth + 1);
    case CJQ_AST_BINOP:
        return !ast->optional && is_fast_single_expr(ast->u.binop.lhs, fns, depth + 1) &&
               is_fast_single_expr(ast->u.binop.rhs, fns, depth + 1);
    case CJQ_AST_CALL:
        return is_builtin_call(ast, fns, "not", 3, 0) ||
               is_builtin_call(ast, fns, "length", 6, 0) ||
               is_builtin_call(ast, fns, "type", 4, 0);
    default:
        return false;
    }
}

// Inline single-value evaluator with per-stage shape hints.
// Returns false on runtime error; sets `*emitted = false` if suppressed by `?`.
static bool eval_fast_single(eval_state_t *st, const cjq_ast_t *ast, cjq_val_t input,
                             uint32_t *hints, uint32_t slot, cjq_val_t *out, bool *emitted) {
    switch (ast->kind) {
    case CJQ_AST_IDENTITY:
        *out = input;
        *emitted = true;
        return true;

    case CJQ_AST_LIT:
        *out = ast->u.lit;
        *emitted = true;
        return true;

    case CJQ_AST_FIELD: {
        cjq_val_t base = input;
        if (ast->u.field.base != nullptr && ast->u.field.base->kind != CJQ_AST_IDENTITY) {
            bool base_em = false;
            if (!eval_fast_single(st, ast->u.field.base, input, hints, (slot + 1u) & 7u, &base,
                                  &base_em)) {
                return false;
            }
            if (CJQ_UNLIKELY(!base_em)) {
                *emitted = false;
                return true;
            }
        }
        if (CJQ_LIKELY(base.kind == CJQ_OBJ)) {
            (void)obj_get_hinted(base.u.obj, ast->u.field.name, ast->u.field.len, &hints[slot & 7u],
                                 out);
            *emitted = true;
            return true;
        }
        if (base.kind == CJQ_NULL) {
            *out = cjq_null();
            *emitted = true;
            return true;
        }
        if (ast->optional) {
            *emitted = false;
            return true;
        }
        return raise_err(st, "Cannot index %s with string (\"%.*s\")", cjq_val_type_name(base),
                         (int)ast->u.field.len, ast->u.field.name);
    }

    case CJQ_AST_INDEX: {
        cjq_val_t base = input;
        if (ast->u.index.base != nullptr && ast->u.index.base->kind != CJQ_AST_IDENTITY) {
            bool base_em = false;
            if (!eval_fast_single(st, ast->u.index.base, input, hints, (slot + 1u) & 7u, &base,
                                  &base_em)) {
                return false;
            }
            if (CJQ_UNLIKELY(!base_em)) {
                *emitted = false;
                return true;
            }
        }
        cjq_val_t iv = ast->u.index.idx->u.lit;
        if (iv.kind == CJQ_INT) {
            if (base.kind == CJQ_ARR) {
                int64_t idx = iv.u.i64;
                int64_t n = (int64_t)base.u.arr->len;
                if (idx < 0) idx += n;
                *out = (idx >= 0 && idx < n) ? base.u.arr->items[idx] : cjq_null();
                *emitted = true;
                return true;
            }
            if (base.kind == CJQ_NULL) {
                *out = cjq_null();
                *emitted = true;
                return true;
            }
            if (ast->optional) {
                *emitted = false;
                return true;
            }
            return raise_err(st, "Cannot index %s with number", cjq_val_type_name(base));
        }
        // CJQ_STR index
        if (base.kind == CJQ_OBJ) {
            (void)obj_get_hinted(base.u.obj, iv.u.str->ptr, iv.u.str->len, &hints[slot & 7u], out);
            *emitted = true;
            return true;
        }
        if (base.kind == CJQ_NULL) {
            *out = cjq_null();
            *emitted = true;
            return true;
        }
        if (ast->optional) {
            *emitted = false;
            return true;
        }
        return raise_err(st, "Cannot index %s with string (\"%.*s\")", cjq_val_type_name(base),
                         (int)iv.u.str->len, iv.u.str->ptr);
    }

    case CJQ_AST_BINOP: {
        cjq_binop_t op = ast->u.binop.op;
        if (op == CJQ_OP_AND || op == CJQ_OP_OR) {
            cjq_val_t lv = cjq_null();
            bool lem = false;
            if (!eval_fast_single(st, ast->u.binop.lhs, input, hints, slot, &lv, &lem)) {
                return false;
            }
            if (CJQ_UNLIKELY(!lem)) {
                *emitted = false;
                return true;
            }
            bool lt = cjq_val_truthy(lv);
            if ((op == CJQ_OP_AND && !lt) || (op == CJQ_OP_OR && lt)) {
                *out = cjq_bool(lt);
                *emitted = true;
                return true;
            }
            cjq_val_t rv = cjq_null();
            bool rem = false;
            if (!eval_fast_single(st, ast->u.binop.rhs, input, hints, (slot + 4u) & 7u, &rv,
                                  &rem)) {
                return false;
            }
            if (CJQ_UNLIKELY(!rem)) {
                *emitted = false;
                return true;
            }
            *out = cjq_bool(cjq_val_truthy(rv));
            *emitted = true;
            return true;
        }
        if (op == CJQ_OP_ALT) {
            cjq_val_t lv = cjq_null();
            bool lem = false;
            if (!eval_fast_single(st, ast->u.binop.lhs, input, hints, slot, &lv, &lem)) {
                return false;
            }
            if (lem && cjq_val_truthy(lv)) {
                *out = lv;
                *emitted = true;
                return true;
            }
            return eval_fast_single(st, ast->u.binop.rhs, input, hints, (slot + 4u) & 7u, out,
                                    emitted);
        }

        // Standard binop: evaluate RHS first (matching jq), fast-pathing literal RHS
        cjq_val_t rv = cjq_null();
        if (CJQ_LIKELY(ast->u.binop.rhs->kind == CJQ_AST_LIT)) {
            rv = ast->u.binop.rhs->u.lit;
        } else {
            bool rem = false;
            if (!eval_fast_single(st, ast->u.binop.rhs, input, hints, (slot + 4u) & 7u, &rv,
                                  &rem)) {
                return false;
            }
            if (CJQ_UNLIKELY(!rem)) {
                *emitted = false;
                return true;
            }
        }

        cjq_val_t lv = cjq_null();
        bool lem = false;
        if (!eval_fast_single(st, ast->u.binop.lhs, input, hints, slot, &lv, &lem)) {
            return false;
        }
        if (CJQ_UNLIKELY(!lem)) {
            *emitted = false;
            return true;
        }

        // Ultra-hot inline comparisons for int64, bool, null, and string equality
        if (CJQ_LIKELY(lv.kind == CJQ_INT && rv.kind == CJQ_INT)) {
            int64_t a = lv.u.i64;
            int64_t b = rv.u.i64;
            switch (op) {
            case CJQ_OP_GT: *out = cjq_bool(a > b); *emitted = true; return true;
            case CJQ_OP_GE: *out = cjq_bool(a >= b); *emitted = true; return true;
            case CJQ_OP_LT: *out = cjq_bool(a < b); *emitted = true; return true;
            case CJQ_OP_LE: *out = cjq_bool(a <= b); *emitted = true; return true;
            case CJQ_OP_EQ: *out = cjq_bool(a == b); *emitted = true; return true;
            case CJQ_OP_NE: *out = cjq_bool(a != b); *emitted = true; return true;
            default: break;
            }
        } else if (op == CJQ_OP_EQ || op == CJQ_OP_NE) {
            bool eq = false;
            if (lv.kind == rv.kind) {
                if (lv.kind == CJQ_TRUE || lv.kind == CJQ_FALSE || lv.kind == CJQ_NULL) {
                    eq = true;
                    *out = cjq_bool(op == CJQ_OP_EQ ? eq : !eq);
                    *emitted = true;
                    return true;
                }
                if (lv.kind == CJQ_STR) {
                    eq = (lv.u.str->len == rv.u.str->len &&
                          (lv.u.str->len == 0 ||
                           memcmp(lv.u.str->ptr, rv.u.str->ptr, lv.u.str->len) == 0));
                    *out = cjq_bool(op == CJQ_OP_EQ ? eq : !eq);
                    *emitted = true;
                    return true;
                }
            } else if (!cjq_val_is_num(lv) || !cjq_val_is_num(rv)) {
                *out = cjq_bool(op == CJQ_OP_NE);
                *emitted = true;
                return true;
            }
        }

        if (!apply_binop_values(st, op, lv, rv, out)) {
            return false;
        }
        *emitted = true;
        return true;
    }

    case CJQ_AST_CALL: {
        const char *name = ast->u.call.name;
        uint32_t nlen = ast->u.call.name_len;
        if (nlen == 3 && memcmp(name, "not", 3) == 0) {
            *out = cjq_bool(!cjq_val_truthy(input));
            *emitted = true;
            return true;
        }
        if (nlen == 4 && memcmp(name, "type", 4) == 0) {
            const char *tn = cjq_val_type_name(input);
            *out = cjq_str_view(st->ctx->arena, tn, strlen(tn));
            *emitted = true;
            return true;
        }
        // length
        switch (input.kind) {
        case CJQ_NULL: *out = cjq_int(0); break;
        case CJQ_STR:
            *out = cjq_int((int64_t)utf8_cp_count(input.u.str->ptr, input.u.str->len));
            break;
        case CJQ_ARR: *out = cjq_int((int64_t)input.u.arr->len); break;
        case CJQ_OBJ: *out = cjq_int((int64_t)input.u.obj->len); break;
        case CJQ_INT:
            *out = (input.u.i64 == INT64_MIN)
                       ? num_from_double(st->ctx->arena, -(double)INT64_MIN)
                       : cjq_int(input.u.i64 < 0 ? -input.u.i64 : input.u.i64);
            break;
        case CJQ_NUM: *out = num_from_double(st->ctx->arena, fabs(input.u.num->d)); break;
        default: return raise_err(st, "%s has no length", cjq_val_type_name(input));
        }
        *emitted = true;
        return true;
    }

    default:
        return false;
    }
}

typedef enum : uint8_t {
    FAST_STAGE_SELECT = 0,
    FAST_STAGE_EXPR = 1,
} fast_stage_kind_t;

typedef struct {
    fast_stage_kind_t kind;
    bool simple_field_only; // true if non-optional single `.field` with identity/null base
    const cjq_ast_t *ast;   // select arg for SELECT, expr node for EXPR
    uint32_t hints[8];
} fast_stage_t;

typedef enum : uint8_t {
    FAST_SINK_COUNT = 0,
    FAST_SINK_COLLECT = 1,
    FAST_SINK_EMIT = 2,
} fast_sink_kind_t;

static constexpr uint32_t CJQ_FAST_PIPE_MAX_NODES = 32;
static constexpr uint32_t CJQ_FAST_PIPE_MAX_STAGES = 16;

static bool flatten_pipe_nodes(const cjq_ast_t *node, const cjq_ast_t **out, uint32_t *count) {
    if (node == nullptr) {
        return false;
    }
    if (node->kind == CJQ_AST_PIPE && !node->optional) {
        return flatten_pipe_nodes(node->u.pair.lhs, out, count) &&
               flatten_pipe_nodes(node->u.pair.rhs, out, count);
    }
    if (*count >= CJQ_FAST_PIPE_MAX_NODES) {
        return false;
    }
    out[(*count)++] = node;
    return true;
}

typedef struct {
    eval_state_t *st;
    eval_env_t env;
    const cjq_ast_t **prefix_nodes;
    uint32_t prefix_count;
    const cjq_ast_t *iter_base; // non-null if iter has non-identity base (and !is_to_entries)
    bool is_to_entries;
    bool iter_optional;
    fast_stage_t stages[CJQ_FAST_PIPE_MAX_STAGES];
    uint32_t stage_count;
    fast_sink_kind_t sink;
    uint64_t count;
    cjq_val_t collect_arr;
    bool collect_inited;
    cjq_emit_fn emit;
    void *udata;
} fast_iter_pipe_ctx_t;

static bool fast_iter_run_stages(fast_iter_pipe_ctx_t *fc, cjq_val_t cur, bool *passed,
                                 cjq_val_t *out) {
    uint32_t nstages = fc->stage_count;
    for (uint32_t si = 0; si < nstages; ++si) {
        fast_stage_t *sg = &fc->stages[si];
        if (sg->kind == FAST_STAGE_SELECT) {
            cjq_val_t cv = cjq_null();
            bool em = false;
            if (CJQ_UNLIKELY(!eval_fast_single(fc->st, sg->ast, cur, sg->hints, 0, &cv, &em))) {
                return false;
            }
            if (!em || !cjq_val_truthy(cv)) {
                *passed = false;
                return true;
            }
        } else {
            // In COUNT mode, a trailing simple non-optional `.field` on an object/null
            // always succeeds and produces 1 value — skip the lookup completely!
            if (fc->sink == FAST_SINK_COUNT && si + 1u == nstages && sg->simple_field_only &&
                (cur.kind == CJQ_OBJ || cur.kind == CJQ_NULL)) {
                *passed = true;
                *out = cur;
                return true;
            }
            cjq_val_t nv = cjq_null();
            bool em = false;
            if (CJQ_UNLIKELY(!eval_fast_single(fc->st, sg->ast, cur, sg->hints, 0, &nv, &em))) {
                return false;
            }
            if (CJQ_UNLIKELY(!em)) {
                *passed = false;
                return true;
            }
            cur = nv;
        }
    }
    *passed = true;
    *out = cur;
    return true;
}

static bool fast_iter_sink_val(fast_iter_pipe_ctx_t *fc, cjq_val_t v, uint32_t src_len) {
    if (fc->sink == FAST_SINK_COUNT) {
        fc->count++;
        return true;
    }
    if (fc->sink == FAST_SINK_COLLECT) {
        cjq_arena_t *a = fc->st->ctx->arena;
        if (CJQ_UNLIKELY(!fc->collect_inited)) {
            uint32_t init_cap = src_len < 16u ? 16u : (src_len > 1024u ? 1024u : src_len);
            fc->collect_arr = cjq_arr_new(a, init_cap);
            if (CJQ_UNLIKELY(fc->collect_arr.kind != CJQ_ARR)) {
                return raise_err(fc->st, "out of memory");
            }
            fc->collect_inited = true;
        }
        cjq_arr_t *ar = fc->collect_arr.u.arr;
        if (CJQ_LIKELY(ar->len < ar->cap)) {
            ar->items[ar->len++] = v;
            return true;
        }
        return cjq_arr_push(a, fc->collect_arr, v);
    }
    return fc->emit(v, fc->udata);
}

// Helper: extract simple `.field OP lit` (or `.value.field OP lit` when `strip_value_prefix`).
typedef struct {
    const char *key;
    uint32_t key_len;
    bool key_optional;
    cjq_binop_t op;
    cjq_val_t rhs_lit;
} fast_simple_pred_t;

static bool match_simple_pred(const cjq_ast_t *pred, bool strip_value_prefix,
                              fast_simple_pred_t *out) {
    if (pred == nullptr || pred->kind != CJQ_AST_BINOP || pred->optional) {
        return false;
    }
    cjq_binop_t op = pred->u.binop.op;
    if (op != CJQ_OP_EQ && op != CJQ_OP_NE && op != CJQ_OP_LT && op != CJQ_OP_LE &&
        op != CJQ_OP_GT && op != CJQ_OP_GE) {
        return false;
    }
    const cjq_ast_t *lhs = pred->u.binop.lhs;
    const cjq_ast_t *rhs = pred->u.binop.rhs;
    if (lhs == nullptr || rhs == nullptr || rhs->kind != CJQ_AST_LIT || rhs->optional) {
        return false;
    }
    if (lhs->kind != CJQ_AST_FIELD) {
        return false;
    }
    const cjq_ast_t *base = lhs->u.field.base;
    if (strip_value_prefix) {
        if (base == nullptr || base->kind != CJQ_AST_FIELD || base->optional ||
            base->u.field.len != 5 || memcmp(base->u.field.name, "value", 5) != 0) {
            return false;
        }
        const cjq_ast_t *b2 = base->u.field.base;
        if (b2 != nullptr && b2->kind != CJQ_AST_IDENTITY) {
            return false;
        }
    } else {
        if (base != nullptr && base->kind != CJQ_AST_IDENTITY) {
            return false;
        }
    }
    out->key = lhs->u.field.name;
    out->key_len = lhs->u.field.len;
    out->key_optional = lhs->optional;
    out->op = op;
    out->rhs_lit = rhs->u.lit;
    return true;
}

CJQ_INLINE bool eval_simple_cmp_fast(eval_state_t *st, cjq_binop_t op, cjq_val_t lv, cjq_val_t rv,
                                     bool *res_out) {
    if (CJQ_LIKELY(lv.kind == CJQ_INT && rv.kind == CJQ_INT)) {
        int64_t a = lv.u.i64;
        int64_t b = rv.u.i64;
        switch (op) {
        case CJQ_OP_GT: *res_out = (a > b); return true;
        case CJQ_OP_GE: *res_out = (a >= b); return true;
        case CJQ_OP_LT: *res_out = (a < b); return true;
        case CJQ_OP_LE: *res_out = (a <= b); return true;
        case CJQ_OP_EQ: *res_out = (a == b); return true;
        case CJQ_OP_NE: *res_out = (a != b); return true;
        default: break;
        }
    }
    if (op == CJQ_OP_EQ || op == CJQ_OP_NE) {
        if (lv.kind == rv.kind) {
            if (lv.kind == CJQ_TRUE || lv.kind == CJQ_FALSE || lv.kind == CJQ_NULL) {
                *res_out = (op == CJQ_OP_EQ);
                return true;
            }
            if (lv.kind == CJQ_STR) {
                bool eq = (lv.u.str->len == rv.u.str->len &&
                           cjq_key_eq_fast(lv.u.str->ptr, rv.u.str->ptr, lv.u.str->len));
                *res_out = (op == CJQ_OP_EQ) ? eq : !eq;
                return true;
            }
        } else if (!cjq_val_is_num(lv) || !cjq_val_is_num(rv)) {
            *res_out = (op == CJQ_OP_NE);
            return true;
        }
    }
    cjq_val_t out_v = cjq_null();
    if (!apply_binop_values(st, op, lv, rv, &out_v)) {
        return false;
    }
    *res_out = cjq_val_truthy(out_v);
    return true;
}

static bool fast_expr_may_wrap_val(const cjq_ast_t *ast) {
    if (ast == nullptr) {
        return false;
    }
    if (ast->kind == CJQ_AST_BINOP) {
        cjq_binop_t op = ast->u.binop.op;
        if (op == CJQ_OP_ADD || op == CJQ_OP_MUL) {
            return true;
        }
        return fast_expr_may_wrap_val(ast->u.binop.lhs) ||
               fast_expr_may_wrap_val(ast->u.binop.rhs);
    }
    if (ast->kind == CJQ_AST_FIELD) {
        return fast_expr_may_wrap_val(ast->u.field.base);
    }
    if (ast->kind == CJQ_AST_INDEX) {
        return fast_expr_may_wrap_val(ast->u.index.base);
    }
    return false;
}

static bool fast_iter_exec_container(cjq_val_t container, void *udata) {
    fast_iter_pipe_ctx_t *fc = (fast_iter_pipe_ctx_t *)udata;
    cjq_arena_t *a = fc->st->ctx->arena;

    if (fc->is_to_entries) {
        if (container.kind == CJQ_OBJ) {
            const cjq_obj_t *o = container.u.obj;
            uint32_t n = o->len;
            const cjq_kv_t *pairs = o->pairs;

            // Ultra-hot specialized loop: `to_entries[] | select(.value.f OP lit) [| .key]`
            fast_simple_pred_t sp = {};
            if (fc->stage_count >= 1 && fc->stage_count <= 2 &&
                fc->stages[0].kind == FAST_STAGE_SELECT &&
                match_simple_pred(fc->stages[0].ast, true, &sp)) {
                bool proj_key = false;
                bool proj_ok = (fc->stage_count == 1 && fc->sink == FAST_SINK_COUNT);
                if (fc->stage_count == 2 && fc->stages[1].kind == FAST_STAGE_EXPR &&
                    fc->stages[1].simple_field_only &&
                    fc->stages[1].ast->u.field.len == 3 &&
                    memcmp(fc->stages[1].ast->u.field.name, "key", 3) == 0) {
                    proj_key = true;
                    proj_ok = true;
                }
                if (proj_ok) {
                    uint32_t hint = fc->stages[0].hints[0];
                    uint64_t local_cnt = 0;
                    for (uint32_t i = 0; i < n; ++i) {
                        if (i + 8u < n && pairs[i + 8u].val.kind == CJQ_OBJ) {
                            const cjq_obj_t *po = pairs[i + 8u].val.u.obj;
                            __builtin_prefetch(po, 0, 1);
                            __builtin_prefetch((const char *)po + 128, 0, 1);
                        }
                        if (i + 4u < n && pairs[i + 4u].val.kind == CJQ_OBJ) {
                            const cjq_obj_t *po = pairs[i + 4u].val.u.obj;
                            if (hint < po->len) {
                                __builtin_prefetch(po->pairs[hint].key, 0, 1);
                            }
                        }
                        cjq_val_t v = pairs[i].val;
                        cjq_val_t fv = cjq_null();
                        if (CJQ_LIKELY(v.kind == CJQ_OBJ)) {
                            (void)obj_get_hinted(v.u.obj, sp.key, sp.key_len, &hint, &fv);
                        } else if (v.kind != CJQ_NULL) {
                            if (sp.key_optional) continue;
                            return raise_err(fc->st, "Cannot index %s with string (\"%.*s\")",
                                             cjq_val_type_name(v), (int)sp.key_len, sp.key);
                        }
                        bool matched = false;
                        if (CJQ_UNLIKELY(
                                !eval_simple_cmp_fast(fc->st, sp.op, fv, sp.rhs_lit, &matched))) {
                            return false;
                        }
                        if (!matched) continue;
                        if (fc->sink == FAST_SINK_COUNT) {
                            local_cnt++;
                        } else if (proj_key) {
                            cjq_val_t kv_str = cjq_str_view(a, pairs[i].key, pairs[i].key_len);
                            if (CJQ_UNLIKELY(kv_str.kind != CJQ_STR)) {
                                return raise_err(fc->st, "out of memory");
                            }
                            kv_str.u.str->hash = pairs[i].key_hash;
                            if (CJQ_UNLIKELY(!fast_iter_sink_val(fc, kv_str, n))) return false;
                        }
                    }
                    fc->stages[0].hints[0] = hint;
                    fc->count += local_cnt;
                    return true;
                }
            }

            typedef struct {
                cjq_obj_t obj;
                cjq_kv_t pairs[2];
                cjq_str_t kstr;
            } entry_block_t;

            bool may_wrap = false;
            if (fc->sink != FAST_SINK_COUNT) {
                for (uint32_t si = 0; si < fc->stage_count; ++si) {
                    if (fc->stages[si].kind == FAST_STAGE_EXPR &&
                        fast_expr_may_wrap_val(fc->stages[si].ast)) {
                        may_wrap = true;
                        break;
                    }
                }
            }

            cjq_str_t tmp_kstr = {};
            cjq_kv_t tmp_pairs[2] = {
                {.key = "key", .key_len = 3, .key_hash = 0, .val = {.kind = CJQ_STR, .u.str = &tmp_kstr}},
                {.key = "value", .key_len = 5, .key_hash = 0, .val = cjq_null()},
            };
            cjq_obj_t tmp_obj = {
                .pairs = tmp_pairs,
                .len = 2,
                .cap = 2,
                .index = nullptr,
                .index_mask = 0,
            };
            cjq_val_t entry_val = {.kind = CJQ_OBJ, .u.obj = &tmp_obj};

            for (uint32_t i = 0; i < n; ++i) {
                cjq_val_t cur_entry = entry_val;
                if (CJQ_UNLIKELY(may_wrap)) {
                    entry_block_t *eb = (entry_block_t *)cjq_arena_alloc_aligned(
                        a, sizeof(entry_block_t), alignof(entry_block_t));
                    if (CJQ_UNLIKELY(eb == nullptr)) {
                        return raise_err(fc->st, "out of memory");
                    }
                    eb->kstr.ptr = pairs[i].key != nullptr ? pairs[i].key : "";
                    eb->kstr.len = pairs[i].key_len;
                    eb->kstr.hash = pairs[i].key_hash;
                    eb->pairs[0] = (cjq_kv_t){
                        .key = "key",
                        .key_len = 3,
                        .key_hash = 0,
                        .val = {.kind = CJQ_STR, .u.str = &eb->kstr},
                    };
                    eb->pairs[1] = (cjq_kv_t){
                        .key = "value",
                        .key_len = 5,
                        .key_hash = 0,
                        .val = pairs[i].val,
                    };
                    eb->obj = (cjq_obj_t){
                        .pairs = eb->pairs, .len = 2, .cap = 2, .index = nullptr, .index_mask = 0};
                    cur_entry = (cjq_val_t){.kind = CJQ_OBJ, .u.obj = &eb->obj};
                } else {
                    tmp_kstr.ptr = pairs[i].key != nullptr ? pairs[i].key : "";
                    tmp_kstr.len = pairs[i].key_len;
                    tmp_kstr.hash = pairs[i].key_hash;
                    tmp_pairs[1].val = pairs[i].val;
                }

                bool passed = false;
                cjq_val_t res = cjq_null();
                if (CJQ_UNLIKELY(!fast_iter_run_stages(fc, cur_entry, &passed, &res))) {
                    return false;
                }
                if (!passed) {
                    continue;
                }
                if (fc->sink != FAST_SINK_COUNT && !may_wrap) {
                    // Materialize stack-local virtual entry or key string only if escaping!
                    if (CJQ_UNLIKELY(res.kind == CJQ_OBJ && res.u.obj == &tmp_obj)) {
                        entry_block_t *eb = (entry_block_t *)cjq_arena_alloc_aligned(
                            a, sizeof(entry_block_t), alignof(entry_block_t));
                        if (CJQ_UNLIKELY(eb == nullptr)) {
                            return raise_err(fc->st, "out of memory");
                        }
                        eb->kstr = tmp_kstr;
                        eb->pairs[0] = (cjq_kv_t){
                            .key = "key",
                            .key_len = 3,
                            .key_hash = 0,
                            .val = {.kind = CJQ_STR, .u.str = &eb->kstr},
                        };
                        eb->pairs[1] = tmp_pairs[1];
                        eb->obj = (cjq_obj_t){
                            .pairs = eb->pairs, .len = 2, .cap = 2, .index = nullptr, .index_mask = 0};
                        res = (cjq_val_t){.kind = CJQ_OBJ, .u.obj = &eb->obj};
                    } else if (res.kind == CJQ_STR && res.u.str == &tmp_kstr) {
                        res = cjq_str_view(a, tmp_kstr.ptr, tmp_kstr.len);
                        if (CJQ_UNLIKELY(res.kind != CJQ_STR)) {
                            return raise_err(fc->st, "out of memory");
                        }
                        res.u.str->hash = tmp_kstr.hash;
                    }
                }
                if (CJQ_UNLIKELY(!fast_iter_sink_val(fc, res, n))) {
                    return false;
                }
            }
            return true;
        }
        if (container.kind == CJQ_ARR) {
            const cjq_arr_t *ar = container.u.arr;
            uint32_t n = ar->len;
            const cjq_val_t *items = ar->items;
            cjq_kv_t tmp_pairs[2] = {
                {.key = "key", .key_len = 3, .key_hash = 0, .val = cjq_int(0)},
                {.key = "value", .key_len = 5, .key_hash = 0, .val = cjq_null()},
            };
            cjq_obj_t tmp_obj = {
                .pairs = tmp_pairs,
                .len = 2,
                .cap = 2,
                .index = nullptr,
                .index_mask = 0,
            };
            cjq_val_t entry_val = {.kind = CJQ_OBJ, .u.obj = &tmp_obj};

            for (uint32_t i = 0; i < n; ++i) {
                tmp_pairs[0].val = cjq_int((int64_t)i);
                tmp_pairs[1].val = items[i];

                bool passed = false;
                cjq_val_t res = cjq_null();
                if (CJQ_UNLIKELY(!fast_iter_run_stages(fc, entry_val, &passed, &res))) {
                    return false;
                }
                if (!passed) {
                    continue;
                }
                if (fc->sink != FAST_SINK_COUNT && res.kind == CJQ_OBJ && res.u.obj == &tmp_obj) {
                    typedef struct {
                        cjq_obj_t obj;
                        cjq_kv_t pairs[2];
                    } arr_entry_block_t;
                    arr_entry_block_t *eb = (arr_entry_block_t *)cjq_arena_alloc_aligned(
                        a, sizeof(arr_entry_block_t), alignof(arr_entry_block_t));
                    if (CJQ_UNLIKELY(eb == nullptr)) {
                        return raise_err(fc->st, "out of memory");
                    }
                    eb->pairs[0] = tmp_pairs[0];
                    eb->pairs[1] = tmp_pairs[1];
                    eb->obj = (cjq_obj_t){
                        .pairs = eb->pairs, .len = 2, .cap = 2, .index = nullptr, .index_mask = 0};
                    res = (cjq_val_t){.kind = CJQ_OBJ, .u.obj = &eb->obj};
                }
                if (CJQ_UNLIKELY(!fast_iter_sink_val(fc, res, n))) {
                    return false;
                }
            }
            return true;
        }
        return raise_err(fc->st, "%s has no keys", cjq_val_type_name(container));
    }

    // Standard `.[]` iteration over array or object
    if (container.kind == CJQ_ARR) {
        const cjq_arr_t *ar = container.u.arr;
        uint32_t n = ar->len;
        const cjq_val_t *items = ar->items;

        // Ultra-hot specialized loop: `.arr[] | select(.f OP lit) [| .f2]` with 2-stage prefetch!
        fast_simple_pred_t sp = {};
        if (fc->stage_count >= 1 && fc->stage_count <= 2 &&
            fc->stages[0].kind == FAST_STAGE_SELECT &&
            match_simple_pred(fc->stages[0].ast, false, &sp)) {
            bool has_proj = (fc->stage_count == 2);
            bool proj_is_simple = has_proj && fc->stages[1].kind == FAST_STAGE_EXPR &&
                                  fc->stages[1].simple_field_only;
            if (!has_proj || proj_is_simple) {
                const char *pk = proj_is_simple ? fc->stages[1].ast->u.field.name : nullptr;
                uint32_t pk_len = proj_is_simple ? fc->stages[1].ast->u.field.len : 0;
                uint32_t hint = fc->stages[0].hints[0];
                uint32_t phint = proj_is_simple ? fc->stages[1].hints[0] : 0;
                uint64_t local_cnt = 0;

                for (uint32_t i = 0; i < n; ++i) {
                    if (i + 8u < n && items[i + 8u].kind == CJQ_OBJ) {
                        const cjq_obj_t *po = items[i + 8u].u.obj;
                        __builtin_prefetch(po, 0, 1);
                        __builtin_prefetch((const char *)po + 128, 0, 1);
                    }
                    if (i + 4u < n && items[i + 4u].kind == CJQ_OBJ) {
                        const cjq_obj_t *po = items[i + 4u].u.obj;
                        if (hint < po->len) {
                            __builtin_prefetch(po->pairs[hint].key, 0, 1);
                        }
                    }
                    cjq_val_t it = items[i];
                    cjq_val_t fv = cjq_null();
                    if (CJQ_LIKELY(it.kind == CJQ_OBJ)) {
                        (void)obj_get_hinted(it.u.obj, sp.key, sp.key_len, &hint, &fv);
                    } else if (it.kind != CJQ_NULL) {
                        if (sp.key_optional) continue;
                        return raise_err(fc->st, "Cannot index %s with string (\"%.*s\")",
                                         cjq_val_type_name(it), (int)sp.key_len, sp.key);
                    }
                    bool matched = false;
                    if (CJQ_UNLIKELY(
                            !eval_simple_cmp_fast(fc->st, sp.op, fv, sp.rhs_lit, &matched))) {
                        return false;
                    }
                    if (!matched) continue;
                    if (fc->sink == FAST_SINK_COUNT) {
                        if (!proj_is_simple || it.kind == CJQ_OBJ || it.kind == CJQ_NULL) {
                            local_cnt++;
                            continue;
                        }
                    }
                    cjq_val_t res = it;
                    if (proj_is_simple) {
                        if (CJQ_LIKELY(it.kind == CJQ_OBJ)) {
                            (void)obj_get_hinted(it.u.obj, pk, pk_len, &phint, &res);
                        } else if (it.kind == CJQ_NULL) {
                            res = cjq_null();
                        } else {
                            return raise_err(fc->st, "Cannot index %s with string (\"%.*s\")",
                                             cjq_val_type_name(it), (int)pk_len, pk);
                        }
                    }
                    if (CJQ_UNLIKELY(!fast_iter_sink_val(fc, res, n))) return false;
                }
                fc->stages[0].hints[0] = hint;
                if (proj_is_simple) fc->stages[1].hints[0] = phint;
                fc->count += local_cnt;
                return true;
            }
        }

        for (uint32_t i = 0; i < n; ++i) {
            bool passed = false;
            cjq_val_t res = cjq_null();
            if (CJQ_UNLIKELY(!fast_iter_run_stages(fc, items[i], &passed, &res))) {
                return false;
            }
            if (!passed) {
                continue;
            }
            if (CJQ_UNLIKELY(!fast_iter_sink_val(fc, res, n))) {
                return false;
            }
        }
        return true;
    }
    if (container.kind == CJQ_OBJ) {
        const cjq_obj_t *o = container.u.obj;
        uint32_t n = o->len;
        const cjq_kv_t *pairs = o->pairs;
        for (uint32_t i = 0; i < n; ++i) {
            bool passed = false;
            cjq_val_t res = cjq_null();
            if (CJQ_UNLIKELY(!fast_iter_run_stages(fc, pairs[i].val, &passed, &res))) {
                return false;
            }
            if (!passed) {
                continue;
            }
            if (CJQ_UNLIKELY(!fast_iter_sink_val(fc, res, n))) {
                return false;
            }
        }
        return true;
    }
    if (fc->iter_optional) {
        return true;
    }
    char tv[64];
    fmt_type_val(container, tv, sizeof(tv));
    return raise_err(fc->st, "Cannot iterate over %s", tv);
}

typedef struct {
    fast_iter_pipe_ctx_t *fc;
    uint32_t idx;
} fast_prefix_step_t;

static bool fast_prefix_step_cb(cjq_val_t v, void *udata);

static bool fast_prefix_eval_from(fast_iter_pipe_ctx_t *fc, uint32_t idx, cjq_val_t v) {
    if (idx < fc->prefix_count) {
        fast_prefix_step_t next = {.fc = fc, .idx = idx + 1u};
        return eval_node(fc->st, fc->env, fc->prefix_nodes[idx], v, fast_prefix_step_cb, &next);
    }
    if (fc->iter_base != nullptr) {
        return eval_node(fc->st, fc->env, fc->iter_base, v, fast_iter_exec_container, fc);
    }
    return fast_iter_exec_container(v, fc);
}

static bool fast_prefix_step_cb(cjq_val_t v, void *udata) {
    fast_prefix_step_t *ps = (fast_prefix_step_t *)udata;
    return fast_prefix_eval_from(ps->fc, ps->idx, v);
}

// Attempt to compile and run `ast` as a fused fast iteration pipeline.
// Returns true if handled (check `*ok_out`), false if caller should fall back to general eval.
static bool try_eval_fast_iter_pipeline(eval_state_t *st, eval_env_t env, const cjq_ast_t *ast,
                                        cjq_val_t input, fast_sink_kind_t sink, uint64_t *count_out,
                                        cjq_val_t *arr_out, cjq_emit_fn emit, void *udata,
                                        bool *ok_out) {
    const cjq_ast_t *nodes[CJQ_FAST_PIPE_MAX_NODES];
    uint32_t node_count = 0;
    if (!flatten_pipe_nodes(ast, nodes, &node_count) || node_count == 0) {
        return false;
    }

    // Find the last CJQ_AST_ITER node whose trailing stages are all fast stages
    int32_t iter_idx = -1;
    for (int32_t i = (int32_t)node_count - 1; i >= 0; --i) {
        if (nodes[i]->kind == CJQ_AST_ITER) {
            iter_idx = i;
            break;
        }
    }
    if (iter_idx < 0) {
        return false;
    }
    uint32_t tail_count = node_count - (uint32_t)iter_idx - 1u;
    if (tail_count > CJQ_FAST_PIPE_MAX_STAGES) {
        return false;
    }
    // Require either at least 1 trailing stage OR to_entries[] OR count/collect sink
    const cjq_ast_t *iter_node = nodes[iter_idx];
    bool is_to_entries =
        !iter_node->optional &&
        is_builtin_call(iter_node->u.iter.base, env.fns, "to_entries", 10, 0);
    if (tail_count == 0 && !is_to_entries && sink == FAST_SINK_EMIT) {
        return false;
    }

    fast_iter_pipe_ctx_t fc = {};
    fc.st = st;
    fc.env = env;
    fc.prefix_nodes = nodes;
    fc.prefix_count = (uint32_t)iter_idx;
    fc.is_to_entries = is_to_entries;
    fc.iter_optional = iter_node->optional;
    if (!is_to_entries && iter_node->u.iter.base != nullptr &&
        iter_node->u.iter.base->kind != CJQ_AST_IDENTITY) {
        fc.iter_base = iter_node->u.iter.base;
    }
    fc.sink = sink;
    fc.emit = emit;
    fc.udata = udata;

    for (uint32_t i = 0; i < tail_count; ++i) {
        const cjq_ast_t *sn = nodes[(uint32_t)iter_idx + 1u + i];
        fast_stage_t *sg = &fc.stages[i];
        if (is_builtin_call(sn, env.fns, "select", 6, 1) &&
            is_fast_single_expr(sn->u.call.args[0], env.fns, 0)) {
            sg->kind = FAST_STAGE_SELECT;
            sg->ast = sn->u.call.args[0];
        } else if (is_fast_single_expr(sn, env.fns, 0)) {
            sg->kind = FAST_STAGE_EXPR;
            sg->ast = sn;
            sg->simple_field_only =
                (sn->kind == CJQ_AST_FIELD && !sn->optional &&
                 (sn->u.field.base == nullptr || sn->u.field.base->kind == CJQ_AST_IDENTITY));
        } else {
            return false;
        }
    }
    fc.stage_count = tail_count;

    bool ok = fast_prefix_eval_from(&fc, 0, input);
    *ok_out = ok;
    if (ok) {
        if (sink == FAST_SINK_COUNT && count_out != nullptr) {
            *count_out = fc.count;
        } else if (sink == FAST_SINK_COLLECT && arr_out != nullptr) {
            *arr_out = fc.collect_inited ? fc.collect_arr : cjq_arr_new(st->ctx->arena, 0);
        }
    }
    return true;
}

CJQ_NOINLINE static bool eval_node_impl(eval_state_t *st, eval_env_t env, const cjq_ast_t *ast,
                                        cjq_val_t input, cjq_emit_fn emit, void *udata) {
    if (ast == nullptr || st_aborted(st)) {
        return false;
    }
    if (++st->depth > CJQ_EVAL_MAX_DEPTH) {
        st->depth--;
        return raise_err(st, "maximum recursion depth exceeded");
    }

    cjq_arena_t *a = st->ctx->arena;
    bool ok = true;

    switch (ast->kind) {
    case CJQ_AST_IDENTITY:
        ok = emit(input, udata);
        break;

    case CJQ_AST_RECURSE:
        ok = emit_recurse_default(input, emit, udata);
        break;

    case CJQ_AST_LIT:
        ok = emit(ast->u.lit, udata);
        break;

    case CJQ_AST_VAR: {
        const char *vn = ast->u.var.name;
        uint32_t vl = ast->u.var.len;
        bool found = false;
        cjq_val_t val = cjq_null();
        for (cjq_var_bind_t *vb = env.vars; vb != nullptr; vb = vb->prev) {
            if (vb->len == vl && memcmp(vb->name, vn, vl) == 0) {
                val = vb->val;
                found = true;
                break;
            }
        }
        if (!found) {
            if (vl == 3 && memcmp(vn, "ENV", 3) == 0) {
                val = build_env_obj(a);
                found = true;
            } else if (vl == 7 && memcmp(vn, "__loc__", 7) == 0) {
                val = cjq_obj_new(a, 2);
                cjq_obj_set(a, val, "file", 4, cjq_str_view(a, "<top-level>", 11));
                cjq_obj_set(a, val, "line", 4, cjq_int(1));
                found = true;
            }
        }
        if (!found) {
            ok = raise_err(st, "$%.*s is not defined", (int)vl, vn);
        } else {
            ok = emit(val, udata);
        }
        break;
    }

    case CJQ_AST_PIPE: {
        const cjq_ast_t *lhs = ast->u.pair.lhs;
        const cjq_ast_t *rhs = ast->u.pair.rhs;

        // 1. Zero-allocation `[expr] | length` and `map(f) | length` streaming count fusion!
        if (is_builtin_call(rhs, env.fns, "length", 6, 0)) {
            if (lhs != nullptr && lhs->kind == CJQ_AST_ARR && !lhs->optional) {
                if (lhs->u.arr.inner == nullptr) {
                    ok = emit(cjq_int(0), udata);
                    break;
                }
                uint64_t cnt = 0;
                bool handled_ok = false;
                if (try_eval_fast_iter_pipeline(st, env, lhs->u.arr.inner, input, FAST_SINK_COUNT,
                                                &cnt, nullptr, nullptr, nullptr, &handled_ok)) {
                    ok = handled_ok ? emit(cjq_int((int64_t)cnt), udata) : false;
                    break;
                }
                ok = eval_node(st, env, lhs->u.arr.inner, input, count_emit_cb, &cnt);
                if (ok) {
                    ok = emit(cjq_int((int64_t)cnt), udata);
                }
                break;
            }
            if (is_builtin_call(lhs, env.fns, "map", 3, 1)) {
                if (input.kind != CJQ_ARR && input.kind != CJQ_OBJ) {
                    ok = raise_err(st, "Cannot iterate over %s", cjq_val_type_name(input));
                    break;
                }
                uint64_t cnt = 0;
                const cjq_ast_t *f_ast = lhs->u.call.args[0];
                if (input.kind == CJQ_ARR) {
                    const cjq_arr_t *ar = input.u.arr;
                    for (uint32_t i = 0; i < ar->len; ++i) {
                        if (!eval_node(st, env, f_ast, ar->items[i], count_emit_cb, &cnt)) {
                            ok = false;
                            break;
                        }
                    }
                } else {
                    const cjq_obj_t *o = input.u.obj;
                    for (uint32_t i = 0; i < o->len; ++i) {
                        if (!eval_node(st, env, f_ast, o->pairs[i].val, count_emit_cb, &cnt)) {
                            ok = false;
                            break;
                        }
                    }
                }
                if (ok) {
                    ok = emit(cjq_int((int64_t)cnt), udata);
                }
                break;
            }
        }

        // 2. Fused fast iterable pipeline (`base[] | select(...) | .field`, `to_entries[] | ...`)
        {
            bool handled_ok = false;
            if (try_eval_fast_iter_pipeline(st, env, ast, input, FAST_SINK_EMIT, nullptr, nullptr,
                                            emit, udata, &handled_ok)) {
                ok = handled_ok;
                break;
            }
        }

        pipe_cb_ctx_t pc = {
            .st = st, .env = env, .rhs = rhs, .emit = emit, .udata = udata};
        ok = eval_node(st, env, lhs, input, pipe_cb, &pc);
        break;
    }

    case CJQ_AST_COMMA:
        ok = eval_node(st, env, ast->u.pair.lhs, input, emit, udata);
        if (ok && !st_aborted(st)) {
            ok = eval_node(st, env, ast->u.pair.rhs, input, emit, udata);
        }
        break;

    case CJQ_AST_FIELD: {
        field_cb_ctx_t fc = {.st = st,
                             .name = ast->u.field.name,
                             .len = ast->u.field.len,
                             .optional = ast->optional,
                             .emit = emit,
                             .udata = udata};
        if (ast->u.field.base == nullptr || ast->u.field.base->kind == CJQ_AST_IDENTITY) {
            ok = field_cb(input, &fc);
        } else {
            ok = eval_node(st, env, ast->u.field.base, input, field_cb, &fc);
        }
        break;
    }

    case CJQ_AST_INDEX: {
        index_cb_ctx_t ic = {.st = st,
                             .env = env,
                             .idx_ast = ast->u.index.idx,
                             .orig_input = input,
                             .optional = ast->optional,
                             .emit = emit,
                             .udata = udata};
        if (ast->u.index.base == nullptr || ast->u.index.base->kind == CJQ_AST_IDENTITY) {
            ok = index_base_cb(input, &ic);
        } else {
            ok = eval_node(st, env, ast->u.index.base, input, index_base_cb, &ic);
        }
        break;
    }

    case CJQ_AST_SLICE: {
        slice_cb_ctx_t sc = {.st = st,
                             .env = env,
                             .start_ast = ast->u.slice.start,
                             .end_ast = ast->u.slice.end,
                             .orig_input = input,
                             .optional = ast->optional,
                             .emit = emit,
                             .udata = udata};
        if (ast->u.slice.base == nullptr || ast->u.slice.base->kind == CJQ_AST_IDENTITY) {
            ok = slice_base_cb(input, &sc);
        } else {
            ok = eval_node(st, env, ast->u.slice.base, input, slice_base_cb, &sc);
        }
        break;
    }

    case CJQ_AST_ITER: {
        if (!ast->optional &&
            is_builtin_call(ast->u.iter.base, env.fns, "to_entries", 10, 0)) {
            if (input.kind == CJQ_OBJ) {
                const cjq_obj_t *o = input.u.obj;
                const cjq_kv_t *src = o->pairs;
                typedef struct {
                    cjq_obj_t obj;
                    cjq_kv_t pairs[2];
                    cjq_str_t kstr;
                } entry_block_t;
                for (uint32_t i = 0; i < o->len; ++i) {
                    entry_block_t *eb = (entry_block_t *)cjq_arena_alloc_aligned(
                        a, sizeof(entry_block_t), alignof(entry_block_t));
                    if (CJQ_UNLIKELY(eb == nullptr)) {
                        ok = raise_err(st, "out of memory");
                        break;
                    }
                    eb->kstr.ptr = src[i].key != nullptr ? src[i].key : "";
                    eb->kstr.len = src[i].key_len;
                    eb->kstr.hash = src[i].key_hash;
                    eb->pairs[0] = (cjq_kv_t){
                        .key = "key",
                        .key_len = 3,
                        .key_hash = 0,
                        .val = {.kind = CJQ_STR, .u.str = &eb->kstr},
                    };
                    eb->pairs[1] = (cjq_kv_t){
                        .key = "value",
                        .key_len = 5,
                        .key_hash = 0,
                        .val = src[i].val,
                    };
                    eb->obj = (cjq_obj_t){
                        .pairs = eb->pairs, .len = 2, .cap = 2, .index = nullptr, .index_mask = 0};
                    if (!emit((cjq_val_t){.kind = CJQ_OBJ, .u.obj = &eb->obj}, udata)) {
                        ok = false;
                        break;
                    }
                }
                break;
            }
            if (input.kind == CJQ_ARR) {
                const cjq_arr_t *ar = input.u.arr;
                typedef struct {
                    cjq_obj_t obj;
                    cjq_kv_t pairs[2];
                } arr_entry_block_t;
                for (uint32_t i = 0; i < ar->len; ++i) {
                    arr_entry_block_t *eb = (arr_entry_block_t *)cjq_arena_alloc_aligned(
                        a, sizeof(arr_entry_block_t), alignof(arr_entry_block_t));
                    if (CJQ_UNLIKELY(eb == nullptr)) {
                        ok = raise_err(st, "out of memory");
                        break;
                    }
                    eb->pairs[0] = (cjq_kv_t){
                        .key = "key", .key_len = 3, .key_hash = 0, .val = cjq_int((int64_t)i)};
                    eb->pairs[1] = (cjq_kv_t){
                        .key = "value", .key_len = 5, .key_hash = 0, .val = ar->items[i]};
                    eb->obj = (cjq_obj_t){
                        .pairs = eb->pairs, .len = 2, .cap = 2, .index = nullptr, .index_mask = 0};
                    if (!emit((cjq_val_t){.kind = CJQ_OBJ, .u.obj = &eb->obj}, udata)) {
                        ok = false;
                        break;
                    }
                }
                break;
            }
            ok = raise_err(st, "%s has no keys", cjq_val_type_name(input));
            break;
        }
        iter_cb_ctx_t ic = {
            .st = st, .optional = ast->optional, .emit = emit, .udata = udata};
        if (ast->u.iter.base == nullptr || ast->u.iter.base->kind == CJQ_AST_IDENTITY) {
            ok = iter_cb(input, &ic);
        } else {
            ok = eval_node(st, env, ast->u.iter.base, input, iter_cb, &ic);
        }
        break;
    }

    case CJQ_AST_ARR: {
        if (ast->u.arr.inner == nullptr) {
            ok = emit(cjq_arr_new(a, 0), udata);
        } else {
            cjq_val_t arr = cjq_null();
            bool handled_ok = false;
            if (try_eval_fast_iter_pipeline(st, env, ast->u.arr.inner, input, FAST_SINK_COLLECT,
                                            nullptr, &arr, nullptr, nullptr, &handled_ok)) {
                ok = handled_ok ? emit(arr, udata) : false;
            } else if (!eval_collect(st, env, ast->u.arr.inner, input, &arr)) {
                ok = false;
            } else {
                ok = emit(arr, udata);
            }
        }
        break;
    }

    case CJQ_AST_OBJ: {
        cjq_val_t empty = cjq_obj_new(a, ast->u.obj.count > 4 ? ast->u.obj.count : 4);
        ok = eval_obj_entries_rec(st, env, ast->u.obj.entries, ast->u.obj.count, 0, input, empty,
                                  emit, udata);
        break;
    }

    case CJQ_AST_UNOP: {
        if (ast->u.unop.arg != nullptr && ast->u.unop.arg->kind == CJQ_AST_LIT) {
            cjq_val_t v = ast->u.unop.arg->u.lit;
            if (v.kind == CJQ_INT) {
                if (v.u.i64 == 0) {
                    ok = emit(num_from_double(a, -0.0), udata);
                } else if (v.u.i64 == INT64_MIN) {
                    ok = emit(num_from_double(a, -(double)INT64_MIN), udata);
                } else {
                    ok = emit(cjq_int(-v.u.i64), udata);
                }
                break;
            }
            if (v.kind == CJQ_NUM) {
                ok = emit(num_from_double(a, -v.u.num->d), udata);
                break;
            }
        }
        cjq_val_t vals = cjq_null();
        if (!eval_collect(st, env, ast->u.unop.arg, input, &vals)) {
            ok = false;
            break;
        }
        for (uint32_t i = 0; i < vals.u.arr->len && ok; ++i) {
            cjq_val_t v = vals.u.arr->items[i];
            if (v.kind == CJQ_INT) {
                if (v.u.i64 == 0) {
                    ok = emit(num_from_double(a, -0.0), udata);
                } else if (v.u.i64 == INT64_MIN) {
                    ok = emit(num_from_double(a, -(double)INT64_MIN), udata);
                } else {
                    ok = emit(cjq_int(-v.u.i64), udata);
                }
            } else if (v.kind == CJQ_NUM) {
                ok = emit(num_from_double(a, -v.u.num->d), udata);
            } else {
                char tv[64];
                fmt_type_val(v, tv, sizeof(tv));
                ok = raise_err(st, "%s cannot be negated", tv);
            }
        }
        break;
    }

    case CJQ_AST_BINOP: {
        cjq_binop_t op = ast->u.binop.op;
        if (op == CJQ_OP_AND || op == CJQ_OP_OR) {
            logic_cb_ctx_t lc = {.st = st,
                                 .env = env,
                                 .rhs = ast->u.binop.rhs,
                                 .orig_input = input,
                                 .is_or = (op == CJQ_OP_OR),
                                 .emit = emit,
                                 .udata = udata};
            ok = eval_node(st, env, ast->u.binop.lhs, input, logic_lhs_cb, &lc);
            break;
        }
        if (op == CJQ_OP_ALT) {
            alt_cb_ctx_t ac = {.emitted_truthy = false, .emit = emit, .udata = udata};
            ok = eval_node(st, env, ast->u.binop.lhs, input, alt_lhs_cb, &ac);
            if (ok && !ac.emitted_truthy && !st_aborted(st)) {
                ok = eval_node(st, env, ast->u.binop.rhs, input, emit, udata);
            }
            break;
        }
        // Standard binary op: stream RHS outer, LHS inner (matches jq)
        binop_stream_ctx_t bc = {.st = st,
                                 .env = env,
                                 .op = op,
                                 .lhs_ast = ast->u.binop.lhs,
                                 .orig_input = input,
                                 .rv = cjq_null(),
                                 .emit = emit,
                                 .udata = udata};
        if (ast->u.binop.rhs != nullptr && ast->u.binop.rhs->kind == CJQ_AST_LIT) {
            bc.rv = ast->u.binop.rhs->u.lit;
            ok = eval_node(st, env, ast->u.binop.lhs, input, binop_lhs_cb, &bc);
        } else {
            ok = eval_node(st, env, ast->u.binop.rhs, input, binop_rhs_cb, &bc);
        }
        break;
    }

    case CJQ_AST_ASSIGN:
        ok = eval_assign(st, env, ast, input, emit, udata);
        break;

    case CJQ_AST_IF: {
        if_cb_ctx_t ic = {.st = st,
                          .env = env,
                          .then_br = ast->u.if_expr.then_br,
                          .else_br = ast->u.if_expr.else_br,
                          .orig_input = input,
                          .emit = emit,
                          .udata = udata};
        ok = eval_node(st, env, ast->u.if_expr.cond, input, if_cond_cb, &ic);
        break;
    }

    case CJQ_AST_TRY: {
        try_emit_ctx_t tc = {.emit = emit, .udata = udata, .downstream_failed = false};
        ok = eval_node(st, env, ast->u.try_expr.body, input, try_body_emit_cb, &tc);
        if (!ok && !tc.downstream_failed && st->ctx->has_error && !st->breaking &&
            !st->ctx->is_halted) {
            cjq_val_t err_v = st->ctx->error_val;
            st->ctx->has_error = false;
            st->ctx->err_msg[0] = '\0';
            st->ctx->error_val = cjq_null();
            if (ast->u.try_expr.handler != nullptr) {
                ok = eval_node(st, env, ast->u.try_expr.handler, err_v, emit, udata);
            } else {
                ok = true;
            }
        }
        break;
    }

    case CJQ_AST_AS: {
        as_cb_ctx_t ac = {.st = st,
                          .env = env,
                          .pat = ast->u.as_expr.pat,
                          .orig_input = input,
                          .body = ast->u.as_expr.body,
                          .emit = emit,
                          .udata = udata};
        ok = eval_node(st, env, ast->u.as_expr.expr, input, as_expr_cb, &ac);
        break;
    }

    case CJQ_AST_REDUCE: {
        cjq_val_t inits = cjq_null();
        if (!eval_collect(st, env, ast->u.reduce.init, input, &inits)) {
            ok = false;
            break;
        }
        for (uint32_t i = 0; i < inits.u.arr->len && ok; ++i) {
            reduce_step_ctx_t step = {
                .st = st, .update_ast = ast->u.reduce.update, .acc = inits.u.arr->items[i]};
            reduce_item_ctx_t ritem = {.st = st,
                                       .env = env,
                                       .pat = ast->u.reduce.pat,
                                       .orig_input = input,
                                       .step = &step};
            ok = eval_node(st, env, ast->u.reduce.expr, input, reduce_item_cb, &ritem);
            if (ok && !st_aborted(st)) {
                ok = emit(step.acc, udata);
            }
        }
        break;
    }

    case CJQ_AST_FOREACH: {
        cjq_val_t inits = cjq_null();
        if (!eval_collect(st, env, ast->u.foreach_e.init, input, &inits)) {
            ok = false;
            break;
        }
        for (uint32_t i = 0; i < inits.u.arr->len && ok; ++i) {
            foreach_step_ctx_t step = {.st = st,
                                       .update_ast = ast->u.foreach_e.update,
                                       .extract_ast = ast->u.foreach_e.extract,
                                       .acc = inits.u.arr->items[i],
                                       .cur_bound_env = env,
                                       .emit = emit,
                                       .udata = udata};
            foreach_item_ctx_t fitem = {.st = st,
                                        .env = env,
                                        .pat = ast->u.foreach_e.pat,
                                        .orig_input = input,
                                        .step = &step};
            ok = eval_node(st, env, ast->u.foreach_e.expr, input, foreach_item_cb, &fitem);
        }
        break;
    }

    case CJQ_AST_DEF: {
        cjq_fn_bind_t fb = {
            .name = ast->u.def.name,
            .name_len = ast->u.def.name_len,
            .params = ast->u.def.params,
            .param_count = ast->u.def.param_count,
            .body = ast->u.def.body,
            .filter_arg = nullptr,
            .captured_vars = env.vars,
            .captured_fns = env.fns,
            .prev = env.fns,
        };
        eval_env_t nenv = {.vars = env.vars, .fns = &fb};
        ok = eval_node(st, nenv, ast->u.def.rest, input, emit, udata);
        break;
    }

    case CJQ_AST_CALL:
        ok = eval_call(st, env, ast, input, cjq_opaque_emit(emit), udata);
        break;

    case CJQ_AST_STR_INTERP: {
        cjq_buf_t acc;
        cjq_buf_init(&acc);
        ok = eval_interp_rec(st, env, ast->u.interp.parts, ast->u.interp.count, 0, input, "text", 4,
                             &acc, emit, udata);
        cjq_buf_destroy(&acc);
        break;
    }

    case CJQ_AST_FORMAT: {
        if (ast->u.fmt.str == nullptr) {
            cjq_val_t out = cjq_null();
            if (!apply_format(st, ast->u.fmt.name, ast->u.fmt.len, input, &out)) {
                ok = false;
            } else {
                ok = emit(out, udata);
            }
        } else if (ast->u.fmt.str->kind == CJQ_AST_STR_INTERP) {
            cjq_buf_t acc;
            cjq_buf_init(&acc);
            ok = eval_interp_rec(st, env, ast->u.fmt.str->u.interp.parts,
                                 ast->u.fmt.str->u.interp.count, 0, input, ast->u.fmt.name,
                                 ast->u.fmt.len, &acc, emit, udata);
            cjq_buf_destroy(&acc);
        } else {
            // Plain literal string after @fmt (e.g. @uri "literal"): literal text is untouched
            ok = eval_node(st, env, ast->u.fmt.str, input, emit, udata);
        }
        break;
    }

    case CJQ_AST_LABEL: {
        ok = eval_node(st, env, ast->u.label.body, input, emit, udata);
        if (!ok && st->breaking && st->break_label_len == ast->u.label.len &&
            memcmp(st->break_label, ast->u.label.name, ast->u.label.len) == 0) {
            st->breaking = false;
            st->break_label = nullptr;
            st->break_label_len = 0;
            ok = true;
        }
        break;
    }

    case CJQ_AST_BREAK:
        st->breaking = true;
        st->break_label = ast->u.var.name;
        st->break_label_len = ast->u.var.len;
        ok = false;
        break;
    }

    st->depth--;
    return ok;
}

// ============================================================================
// Public Entry Points
// ============================================================================

void cjq_eval_ctx_init(cjq_eval_ctx_t *ctx, cjq_arena_t *arena, cjq_var_bind_t *globals) {
    ctx->arena = arena;
    ctx->globals = globals;
    ctx->inputs = nullptr;
    ctx->input_idx = 0;
    ctx->input_count = 0;
    ctx->has_error = false;
    ctx->is_halted = false;
    ctx->halt_code = 0;
    ctx->error_val = cjq_null();
    ctx->err_msg[0] = '\0';
}

bool cjq_eval(cjq_eval_ctx_t *ctx, const cjq_ast_t *ast, cjq_val_t input, cjq_emit_fn emit,
              void *udata) {
    if (ctx == nullptr || ast == nullptr || emit == nullptr) {
        return false;
    }

    eval_state_t st;
    st.ctx = ctx;
    st.breaking = false;
    st.re_cache_init = false;
    st.break_label = nullptr;
    st.break_label_len = 0;
    st.depth = 0;
    st.re_cache_next = 0;

    eval_env_t env = {
        .vars = ctx->globals,
        .fns = nullptr,
    };

    bool ok = eval_node(&st, env, ast, input, emit, udata);

    if (CJQ_UNLIKELY(st.re_cache_init)) {
        for (uint32_t i = 0; i < CJQ_RE_CACHE_SIZE; ++i) {
            compiled_re_destroy(&st.re_cache[i]);
        }
    }

    if (st.breaking) {
        (void)raise_err(&st, "break $%.*s outside of label", (int)st.break_label_len,
                        st.break_label != nullptr ? st.break_label : "");
        return false;
    }

    if (ctx->has_error) {
        return false;
    }
    if (ctx->is_halted) {
        return true;
    }
    (void)ok;
    return true;
}
