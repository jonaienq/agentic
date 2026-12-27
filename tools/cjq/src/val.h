#pragma once

#include "common.h"

typedef enum : uint8_t {
    CJQ_NULL = 0,
    CJQ_FALSE = 1,
    CJQ_TRUE = 2,
    CJQ_INT = 3,    // exact int64_t fast path
    CJQ_NUM = 4,    // IEEE-754 double (with optional original raw text slice)
    CJQ_STR = 5,    // UTF-8 string (zero-copy into input or arena-allocated)
    CJQ_ARR = 6,    // array of cjq_val_t
    CJQ_OBJ = 7,    // ordered key-value pairs with lazy hash index for >= 16 keys
} cjq_kind_t;

typedef struct cjq_val cjq_val_t;

typedef struct {
    const char *ptr;
    uint32_t len;
    uint32_t hash; // cached 32-bit hash (0 = uncomputed)
} cjq_str_t;

typedef struct {
    double d;
    const char *raw; // optional original JSON number text (for exact jq formatting)
    uint32_t raw_len;
} cjq_num_t;

typedef struct {
    cjq_val_t *items;
    uint32_t len;
    uint32_t cap;
} cjq_arr_t;

typedef struct {
    const char *key;
    uint32_t key_len;
    uint32_t key_hash;
    cjq_val_t *val_unused; // keep struct aligned; actual value inline below
} cjq_kv_key_t;

typedef struct cjq_kv cjq_kv_t;

typedef struct {
    cjq_kv_t *pairs;
    uint32_t len;
    uint32_t cap;
    int32_t *index;     // lazy open-addressed hash table (size = index_mask + 1), nullptr if len < 16
    uint32_t index_mask;
} cjq_obj_t;

struct cjq_val {
    cjq_kind_t kind;
    union {
        int64_t i64;
        cjq_num_t *num;
        cjq_str_t *str;
        cjq_arr_t *arr;
        cjq_obj_t *obj;
    } u;
};

struct cjq_kv {
    const char *key;
    uint32_t key_len;
    uint32_t key_hash;
    cjq_val_t val;
};

// Constructors
CJQ_INLINE uint32_t cjq_key_hash32(const char *key, size_t klen) {
    uint64_t h = cjq_hash_bytes(key != nullptr ? key : "", klen);
    uint32_t h32 = (uint32_t)(h ^ (h >> 32));
    return h32 == 0u ? 1u : h32;
}
CJQ_INLINE cjq_val_t cjq_null(void) { return (cjq_val_t){.kind = CJQ_NULL}; }
CJQ_INLINE cjq_val_t cjq_bool(bool b) { return (cjq_val_t){.kind = b ? CJQ_TRUE : CJQ_FALSE}; }
CJQ_INLINE cjq_val_t cjq_int(int64_t v) { return (cjq_val_t){.kind = CJQ_INT, .u.i64 = v}; }

cjq_val_t cjq_num(cjq_arena_t *a, double d);
cjq_val_t cjq_num_raw(cjq_arena_t *a, double d, const char *raw, uint32_t raw_len);
cjq_val_t cjq_str_view(cjq_arena_t *a, const char *s, size_t len);
cjq_val_t cjq_str_copy(cjq_arena_t *a, const char *s, size_t len);
cjq_val_t cjq_arr_new(cjq_arena_t *a, uint32_t init_cap);
cjq_val_t cjq_obj_new(cjq_arena_t *a, uint32_t init_cap);

bool cjq_arr_push(cjq_arena_t *a, cjq_val_t arr, cjq_val_t elem);
bool cjq_obj_set(cjq_arena_t *a, cjq_val_t obj, const char *key, size_t klen, cjq_val_t val);
bool cjq_obj_get(cjq_val_t obj, const char *key, size_t klen, cjq_val_t *out);
bool cjq_obj_has(cjq_val_t obj, const char *key, size_t klen);
cjq_val_t cjq_obj_del(cjq_arena_t *a, cjq_val_t obj, const char *key, size_t klen);
cjq_val_t cjq_val_clone(cjq_arena_t *a, cjq_val_t v);
cjq_val_t cjq_val_clone_checked(cjq_arena_t *a, cjq_val_t v, bool *too_deep);

// Value semantics
CJQ_INLINE bool cjq_val_truthy(cjq_val_t v) {
    return v.kind != CJQ_NULL && v.kind != CJQ_FALSE;
}
CJQ_INLINE bool cjq_val_is_num(cjq_val_t v) {
    return v.kind == CJQ_INT || v.kind == CJQ_NUM;
}
CJQ_INLINE double cjq_val_as_double(cjq_val_t v) {
    return v.kind == CJQ_INT ? (double)v.u.i64 : (v.kind == CJQ_NUM ? v.u.num->d : 0.0);
}

const char *cjq_val_type_name(cjq_val_t v);
bool cjq_val_eq(cjq_val_t a, cjq_val_t b);
int cjq_val_cmp(cjq_val_t a, cjq_val_t b);
bool cjq_val_eq_checked(cjq_val_t a, cjq_val_t b, bool *too_deep);
int cjq_val_cmp_checked(cjq_val_t a, cjq_val_t b, bool *too_deep);

// Serialization options & formatter
typedef struct {
    bool compact;     // -c
    bool raw_output;  // -r / -j / --raw-output0
    bool sort_keys;   // -S
    bool use_color;   // TTY auto / -C (off when -M)
    bool use_tab;     // --tab
    uint8_t indent;   // default 2
} cjq_fmt_opts_t;

bool cjq_val_fmt(cjq_buf_t *dst, cjq_val_t v, const cjq_fmt_opts_t *opts);
