#pragma once

#include "common.h"

// Refcounted immutable string object (with cached hash)
typedef struct {
    uint32_t refcnt;
    uint32_t len;
    uint64_t hash;
    char data[]; // NUL-terminated
} cawk_str_t;

// AWK value type flags (POSIX AWK dual string/number semantics!)
enum : uint8_t {
    CAWK_V_UNINIT = 0,          // uninitialized: "" as string, 0 as number
    CAWK_V_NUM = 1u << 0,       // has valid double `num`
    CAWK_V_STR = 1u << 1,       // has valid string (either owned `str` or borrowed `slice`)
    CAWK_V_STRNUM = 1u << 2,    // numeric string from input/field/split (POSIX numeric comparison)
    CAWK_V_BORROWED = 1u << 3,  // string is a zero-copy slice (ptr/len) into current $0 record!
};

typedef struct {
    uint8_t flags;
    uint32_t slice_len; // valid when CAWK_V_BORROWED is set
    union {
        cawk_str_t *str;
        const char *slice_ptr;
    } s;
    double num;
} cawk_val_t;

// Open-addressed Robin-Hood associative array (string keys -> cawk_val_t)
typedef struct {
    cawk_str_t *key; // nullptr = empty slot
    uint64_t hash;
    uint32_t dist;
    cawk_val_t val;
} cawk_arr_slot_t;

typedef struct {
    cawk_arr_slot_t *slots;
    uint32_t cap;  // power of 2 (0 if empty)
    uint32_t len;  // active entries
    uint32_t mask;
} cawk_array_t;

// String lifecycle
cawk_str_t *cawk_str_new(const char *data, size_t len);
cawk_str_t *cawk_str_empty(void);
CAWK_INLINE cawk_str_t *cawk_str_retain(cawk_str_t *s) {
    if (s != nullptr && s->refcnt != UINT32_MAX) {
        s->refcnt++;
    }
    return s;
}
CAWK_INLINE void cawk_str_release(cawk_str_t *s) {
    if (s != nullptr && s->refcnt != UINT32_MAX && --s->refcnt == 0) {
        free(s);
    }
}

// Value constructors & lifecycle
CAWK_INLINE cawk_val_t cawk_val_uninit(void) { return (cawk_val_t){.flags = CAWK_V_UNINIT}; }
CAWK_INLINE cawk_val_t cawk_val_num(double d) {
    return (cawk_val_t){.flags = CAWK_V_NUM, .num = d};
}
CAWK_INLINE cawk_val_t cawk_val_str_owned(cawk_str_t *s) {
    return (cawk_val_t){.flags = CAWK_V_STR, .s.str = s};
}
CAWK_INLINE cawk_val_t cawk_val_slice(const char *ptr, size_t len, bool is_strnum) {
    return (cawk_val_t){
        .flags = (uint8_t)(CAWK_V_STR | CAWK_V_BORROWED | (is_strnum ? CAWK_V_STRNUM : 0)),
        .slice_len = (uint32_t)len,
        .s.slice_ptr = ptr,
    };
}
CAWK_INLINE void cawk_val_release(cawk_val_t *v) {
    if ((v->flags & CAWK_V_STR) && !(v->flags & CAWK_V_BORROWED)) {
        cawk_str_release(v->s.str);
    }
    v->flags = CAWK_V_UNINIT;
    v->s.str = nullptr;
    v->num = 0.0;
}
cawk_val_t cawk_val_copy_owned(const cawk_val_t *v);

// Fast conversions & POSIX comparison
bool cawk_str_is_numeric(const char *s, size_t len, double *out_num);
double cawk_fast_strtod(const char *s, size_t len, bool *out_full_match);
double cawk_val_to_num(const cawk_val_t *v);
const char *cawk_val_to_str_view(const cawk_val_t *v, const char *convfmt, cawk_buf_t *tmp,
                                 size_t *out_len);
cawk_str_t *cawk_val_to_str_owned(const cawk_val_t *v, const char *convfmt);
bool cawk_val_truthy(const cawk_val_t *v);
int cawk_val_cmp(const cawk_val_t *a, const cawk_val_t *b, const char *convfmt);
void cawk_fmt_num(cawk_buf_t *dst, double d, const char *fmt);

// Associative array operations (zero-copy lookup on existing keys!)
void cawk_array_init(cawk_array_t *a);
void cawk_array_clear(cawk_array_t *a);
void cawk_array_destroy(cawk_array_t *a);
bool cawk_array_has(const cawk_array_t *a, const char *key, size_t klen);
cawk_val_t *cawk_array_get_existing(cawk_array_t *a, const char *key, size_t klen);
cawk_val_t *cawk_array_get_or_insert(cawk_array_t *a, const char *key, size_t klen);
void cawk_array_delete(cawk_array_t *a, const char *key, size_t klen);
