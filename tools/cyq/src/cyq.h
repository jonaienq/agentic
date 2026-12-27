#pragma once

#include "common.h"

#include <stddef.h>
#include <stdint.h>

constexpr int CYQ_MAX_DEPTH = 512;

typedef enum : uint8_t {
    CYQ_NULL = 0,
    CYQ_BOOL,
    CYQ_INT,
    CYQ_FLOAT,
    CYQ_STR,
    CYQ_DATETIME,
    CYQ_ARRAY,
    CYQ_MAP,
} cyq_type_t;

typedef enum : uint8_t {
    CYQ_FMT_AUTO = 0,
    CYQ_FMT_YAML,
    CYQ_FMT_TOML,
    CYQ_FMT_JSON,
    CYQ_FMT_PROPS,
} cyq_fmt_t;

enum : uint8_t {
    CYQ_FLAG_NONE = 0,
    CYQ_FLAG_TOML_EXPLICIT = 1u << 0,
    CYQ_FLAG_TOML_INLINE = 1u << 1,
    CYQ_FLAG_TOML_AOT = 1u << 2,
    CYQ_FLAG_TOML_DOTTED = 1u << 3,
    CYQ_FLAG_STR_QUOTED = 1u << 4,
};

typedef struct cyq_val cyq_val_t;

typedef struct {
    const char *key;
    cyq_val_t *val;
    uint32_t key_len;
    uint32_t hash;
} cyq_kv_t;

typedef struct {
    cyq_kv_t *entries;
    uint32_t *buckets;
} cyq_map_t;

typedef struct {
    cyq_val_t **items;
    uint32_t len;
    uint32_t cap;
} cyq_arr_t;

struct cyq_val {
    cyq_type_t type;
    uint8_t flags;
    uint8_t map_bkt_log2;
    uint8_t map_cap_log2;
    uint32_t map_len;
    union {
        bool b;
        int64_t i;
        double f;
        struct {
            const char *ptr;
            size_t len;
        } s;
        cyq_arr_t arr;
        cyq_map_t map;
    } u;
};
static_assert(sizeof(cyq_val_t) == 24, "cyq_val_t must stay compact at 24 bytes");

typedef struct {
    cyq_val_t **items;
    size_t len;
    size_t cap;
} cyq_val_list_t;

typedef struct {
    char msg[256];
    size_t line;
    size_t col;
} cyq_err_t;

typedef struct {
    cyq_fmt_t format;
    bool raw_output;
    bool compact;
    bool sort_keys;
    int indent;
} cyq_emit_opts_t;

// Error helper
void cyq_err_set(cyq_err_t *err, size_t line, size_t col, const char *fmt, ...)
    __attribute__((format(printf, 4, 5)));

// Value constructors & operations (val.c)
[[nodiscard]] cyq_val_t *cyq_val_null(ag_arena_t *a);
[[nodiscard]] cyq_val_t *cyq_val_bool(ag_arena_t *a, bool b);
[[nodiscard]] cyq_val_t *cyq_val_int(ag_arena_t *a, int64_t i);
[[nodiscard]] cyq_val_t *cyq_val_float(ag_arena_t *a, double f);
[[nodiscard]] cyq_val_t *cyq_val_str(ag_arena_t *a, const char *s, size_t len);
[[nodiscard]] cyq_val_t *cyq_val_str_cstr(ag_arena_t *a, const char *s);
[[nodiscard]] cyq_val_t *cyq_val_str_owned(ag_arena_t *a, const char *arena_s, size_t len);
[[nodiscard]] cyq_val_t *cyq_val_datetime(ag_arena_t *a, const char *s, size_t len);
[[nodiscard]] cyq_val_t *cyq_val_datetime_owned(ag_arena_t *a, const char *s, size_t len);
[[nodiscard]] cyq_val_t *cyq_val_array(ag_arena_t *a);
[[nodiscard]] cyq_val_t *cyq_val_map(ag_arena_t *a);
[[nodiscard]] cyq_val_t *cyq_val_map_cap(ag_arena_t *a, uint32_t initial_cap);
[[nodiscard]] cyq_val_t *cyq_val_map_from_kvs(ag_arena_t *a, const cyq_kv_t *kvs, uint32_t n);

// Per-process CSPRNG hash seed (initialized once before main() in val.c; 0-overhead relaxed load)
extern _Atomic uint64_t g_cyq_hash_seed;

// Ultra-fast key hash (shared by val.c and stack-staged map builders)
AG_INLINE uint32_t cyq_hash32(const char *key, size_t len) {
    const unsigned char *p = (const unsigned char *)key;
    uint64_t seed = atomic_load_explicit(&g_cyq_hash_seed, memory_order_relaxed);
    if (AG_LIKELY(len <= 8)) {
        uint64_t w = 0;
        if (len >= 4) {
            uint32_t lo = 0, hi = 0;
            memcpy(&lo, p, 4);
            memcpy(&hi, p + len - 4, 4);
            w = (uint64_t)lo | ((uint64_t)hi << 32);
        } else if (len > 0) {
            w = ((uint64_t)p[0]) | ((uint64_t)p[len >> 1] << 8) | ((uint64_t)p[len - 1] << 16);
        }
        w ^= seed ^ ((uint64_t)len * 0x9E3779B185EBCA87ULL);
        w *= 0xBF58476D1CE4E5B9ULL;
        return (uint32_t)(w ^ (w >> 32));
    }
    uint64_t h = ((uint64_t)len * 0x9E3779B185EBCA87ULL) ^ seed;
    size_t rem = len;
    while (rem >= 8) {
        uint64_t w = 0;
        memcpy(&w, p, 8);
        h ^= w * 0xE7037ED1A0B428DBULL;
        h = (h << 31) | (h >> 33);
        h *= 0x9E3779B185EBCA87ULL;
        p += 8;
        rem -= 8;
    }
    if (rem > 0) {
        uint64_t w = 0;
        memcpy(&w, key + len - 8, 8);
        h ^= w * 0xE7037ED1A0B428DBULL;
    }
    h ^= h >> 33;
    h *= 0xFF51AFD7ED558CCDULL;
    h ^= h >> 33;
    return (uint32_t)h;
}

bool cyq_arr_push(ag_arena_t *a, cyq_val_t *arr, cyq_val_t *item);
bool cyq_arr_del(cyq_val_t *arr, size_t idx);

cyq_kv_t *cyq_map_find(const cyq_val_t *map, const char *key, size_t key_len);
cyq_val_t *cyq_map_get(const cyq_val_t *map, const char *key, size_t key_len);
bool cyq_map_set(ag_arena_t *a, cyq_val_t *map, const char *key, size_t key_len, cyq_val_t *val);
bool cyq_map_set_owned(ag_arena_t *a, cyq_val_t *map, const char *key, size_t key_len,
                       cyq_val_t *val);
bool cyq_map_insert_unique_owned(ag_arena_t *a, cyq_val_t *map, const char *key, size_t key_len,
                                 cyq_val_t *val, bool *out_dup);
bool cyq_map_del(ag_arena_t *a, cyq_val_t *map, const char *key, size_t key_len);

[[nodiscard]] cyq_val_t *cyq_val_clone(ag_arena_t *a, const cyq_val_t *v);
[[nodiscard]] cyq_val_t *cyq_val_clone_budget(ag_arena_t *a, const cyq_val_t *v, size_t *budget);
bool cyq_val_equal(const cyq_val_t *a, const cyq_val_t *b);
int cyq_val_compare(const cyq_val_t *a, const cyq_val_t *b);
bool cyq_val_truthy(const cyq_val_t *v);
bool cyq_val_contains(const cyq_val_t *hay, const cyq_val_t *needle);
const char *cyq_type_name(cyq_type_t t);

void cyq_list_init(cyq_val_list_t *list);
void cyq_list_destroy(cyq_val_list_t *list);
bool cyq_list_push(cyq_val_list_t *list, cyq_val_t *v);

// Arena reset helper for streaming multi-doc evaluation (keeps first block warm)
void cyq_arena_reset(ag_arena_t *a);

// UTF-8 helper
size_t cyq_encode_utf8(uint32_t cp, char out[4]);

// Parsers
[[nodiscard]] cyq_val_t *cyq_parse_json(ag_arena_t *a, const char *src, size_t len, cyq_err_t *err);
bool cyq_parse_json_docs(ag_arena_t *a, const char *src, size_t len, cyq_val_list_t *docs,
                         cyq_err_t *err);
[[nodiscard]] cyq_val_t *cyq_parse_toml(ag_arena_t *a, const char *src, size_t len, cyq_err_t *err);
bool cyq_parse_yaml(ag_arena_t *a, const char *src, size_t len, cyq_val_list_t *docs,
                    cyq_err_t *err);

// Single-pass streaming YAML doc-by-doc callback parser (zero pre-scan, low RSS)
typedef bool (*cyq_yaml_doc_cb_t)(cyq_val_t *doc, int64_t doc_idx, void *ctx);
bool cyq_parse_yaml_stream(ag_arena_t *a, const char *src, size_t len, int64_t target_doc,
                           cyq_yaml_doc_cb_t cb, void *ctx, cyq_err_t *err);

// Stack-allocated YAML 1.2 plain scalar resolver (zero arena allocation, borrows s for CYQ_STR)
void cyq_yaml_resolve_plain_into(const char *s, size_t len, cyq_val_t *out);

// Format detection
cyq_fmt_t cyq_detect_fmt_path(const char *path);
cyq_fmt_t cyq_detect_fmt_content(const char *src, size_t len);

// Emitters (emit.c)
typedef enum : uint8_t {
    CYQ_QUOTE_PLAIN = 0,
    CYQ_QUOTE_DOUBLE,
    CYQ_QUOTE_SINGLE,
} cyq_quote_style_t;

bool cyq_emit_val(const cyq_val_t *v, const cyq_emit_opts_t *opts, ag_buf_t *out, cyq_err_t *err);
bool cyq_emit_docs(const cyq_val_list_t *docs, const cyq_emit_opts_t *opts, ag_buf_t *out,
                   cyq_err_t *err);
bool cyq_emit_yaml_scalar_styled(const cyq_val_t *v, cyq_quote_style_t style, ag_buf_t *out);

// Query & Update engine (query.c)
typedef struct cyq_expr cyq_expr_t;

typedef struct {
    const char *ptr;
    size_t len;
} cyq_path_seg_t;

typedef struct {
    const char *name;
    size_t name_len;
    cyq_val_t *val;
} cyq_var_t;

typedef enum : uint8_t {
    CYQ_EDIT_NONE = 0,
    CYQ_EDIT_SET_SCALAR,
    CYQ_EDIT_DEL_KEY,
} cyq_edit_kind_t;

typedef struct {
    cyq_edit_kind_t kind;
    cyq_path_seg_t segs[16];
    size_t nsegs;
    cyq_val_t *val;
} cyq_simple_edit_t;

[[nodiscard]] cyq_expr_t *cyq_query_compile(ag_arena_t *a, const char *src, size_t len,
                                            cyq_err_t *err);
bool cyq_query_eval(ag_arena_t *a, const cyq_expr_t *expr, cyq_val_t *input, cyq_val_list_t *out,
                    cyq_err_t *err);
bool cyq_query_eval_vars(ag_arena_t *a, const cyq_expr_t *expr, cyq_val_t *input,
                         const cyq_var_t *vars, size_t nvars, cyq_val_list_t *out, cyq_err_t *err);
bool cyq_query_extract_dotted_path(const cyq_expr_t *expr, cyq_path_seg_t *segs, size_t max_segs,
                                   size_t *out_n);
bool cyq_query_extract_simple_edit(ag_arena_t *a, const cyq_expr_t *expr, const cyq_var_t *vars,
                                   size_t nvars, cyq_simple_edit_t *out);

// Zero-DOM streaming fast paths (fast_path.c)
typedef enum : uint8_t {
    CYQ_FP_HANDLED = 0,
    CYQ_FP_FALLBACK = 1,
    CYQ_FP_ERROR = 2,
} cyq_fp_status_t;

cyq_fp_status_t cyq_fast_path_yaml(const char *src, size_t len, const cyq_expr_t *expr,
                                   const cyq_path_seg_t *segs, size_t nsegs, int64_t doc_idx,
                                   const cyq_emit_opts_t *eo, ag_buf_t *out, bool *any_emitted,
                                   bool *last_truthy, cyq_err_t *err);

cyq_fp_status_t cyq_fast_path_yaml_inplace_patch(const char *src, size_t len,
                                                 const cyq_simple_edit_t *edit, int64_t doc_idx,
                                                 ag_buf_t *out, cyq_err_t *err);

cyq_fp_status_t cyq_fast_path_toml(const char *src, size_t len, const cyq_path_seg_t *segs,
                                   size_t nsegs, const cyq_emit_opts_t *eo, ag_buf_t *out,
                                   bool *any_emitted, bool *last_truthy, cyq_err_t *err);

// Streaming doc-by-doc YAML evaluator for non-slurp full-DOM queries (low RSS)
bool cyq_stream_yaml_eval(const char *src, size_t len, const cyq_expr_t *expr, int64_t doc_idx,
                          const cyq_emit_opts_t *eo, ag_buf_t *out, bool *any_emitted,
                          bool *last_truthy, cyq_err_t *err);
bool cyq_stream_yaml_eval_vars(const char *src, size_t len, const cyq_expr_t *expr,
                               const cyq_var_t *vars, size_t nvars, int64_t doc_idx,
                               const cyq_emit_opts_t *eo, ag_buf_t *out, bool *any_emitted,
                               bool *last_truthy, cyq_err_t *err);
