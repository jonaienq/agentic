#include "cyq.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>

constexpr size_t CYQ_MAP_HASH_THRESHOLD = 24;

void cyq_err_set(cyq_err_t *err, size_t line, size_t col, const char *fmt, ...) {
    if (err == nullptr) {
        return;
    }
    err->line = line;
    err->col = col;
    va_list ap;
    va_start(ap, fmt);
    (void)vsnprintf(err->msg, sizeof(err->msg), fmt, ap);
    va_end(ap);
}

static cyq_val_t *val_alloc(ag_arena_t *a, cyq_type_t type) {
    cyq_val_t *v = (cyq_val_t *)ag_arena_alloc_aligned(a, sizeof(cyq_val_t), alignof(cyq_val_t));
    if (AG_UNLIKELY(v == nullptr)) {
        return nullptr;
    }
    memset(v, 0, sizeof(*v));
    v->type = type;
    return v;
}

cyq_val_t *cyq_val_null(ag_arena_t *a) {
    return val_alloc(a, CYQ_NULL);
}

cyq_val_t *cyq_val_bool(ag_arena_t *a, bool b) {
    cyq_val_t *v = val_alloc(a, CYQ_BOOL);
    if (v != nullptr) {
        v->u.b = b;
    }
    return v;
}

cyq_val_t *cyq_val_int(ag_arena_t *a, int64_t i) {
    cyq_val_t *v = val_alloc(a, CYQ_INT);
    if (v != nullptr) {
        v->u.i = i;
    }
    return v;
}

cyq_val_t *cyq_val_float(ag_arena_t *a, double f) {
    cyq_val_t *v = val_alloc(a, CYQ_FLOAT);
    if (v != nullptr) {
        v->u.f = f;
    }
    return v;
}

cyq_val_t *cyq_val_str(ag_arena_t *a, const char *s, size_t len) {
    cyq_val_t *v = val_alloc(a, CYQ_STR);
    if (AG_UNLIKELY(v == nullptr)) {
        return nullptr;
    }
    char *copy = ag_arena_strndup(a, s != nullptr ? s : "", len);
    if (AG_UNLIKELY(copy == nullptr)) {
        return nullptr;
    }
    v->u.s.ptr = copy;
    v->u.s.len = len;
    return v;
}

cyq_val_t *cyq_val_str_cstr(ag_arena_t *a, const char *s) {
    return cyq_val_str(a, s, s != nullptr ? strlen(s) : 0);
}

cyq_val_t *cyq_val_str_owned(ag_arena_t *a, const char *arena_s, size_t len) {
    cyq_val_t *v = val_alloc(a, CYQ_STR);
    if (AG_UNLIKELY(v == nullptr)) {
        return nullptr;
    }
    v->u.s.ptr = arena_s;
    v->u.s.len = len;
    return v;
}

cyq_val_t *cyq_val_datetime(ag_arena_t *a, const char *s, size_t len) {
    cyq_val_t *v = val_alloc(a, CYQ_DATETIME);
    if (AG_UNLIKELY(v == nullptr)) {
        return nullptr;
    }
    char *copy = ag_arena_strndup(a, s != nullptr ? s : "", len);
    if (AG_UNLIKELY(copy == nullptr)) {
        return nullptr;
    }
    v->u.s.ptr = copy;
    v->u.s.len = len;
    return v;
}

cyq_val_t *cyq_val_array(ag_arena_t *a) {
    return val_alloc(a, CYQ_ARRAY);
}

cyq_val_t *cyq_val_map(ag_arena_t *a) {
    return val_alloc(a, CYQ_MAP);
}

void cyq_arena_reset(ag_arena_t *a) {
    if (a == nullptr || a->head == nullptr) {
        return;
    }
    // Keep the oldest block warm and free any overflow blocks allocated on top of it
    while (a->head->prev != nullptr) {
        ag_arena_block_t *top = a->head;
        a->head = top->prev;
        free(top);
    }
    a->head->used = 0;
}

static inline uint32_t cyq_hash32(const char *key, size_t len) {
    uint64_t h = ag_hash_bytes(key, len);
    return (uint32_t)(h ^ (h >> 32));
}

bool cyq_arr_push(ag_arena_t *a, cyq_val_t *arr, cyq_val_t *item) {
    if (AG_UNLIKELY(arr == nullptr || arr->type != CYQ_ARRAY)) {
        return false;
    }
    if (arr->u.arr.len == arr->u.arr.cap) {
        size_t ncap = arr->u.arr.cap == 0 ? 4 : (size_t)arr->u.arr.cap * 2;
        if (ncap > UINT32_MAX) {
            return false;
        }
        size_t bytes = 0;
        if (ckd_mul(&bytes, ncap, sizeof(cyq_val_t *))) {
            return false;
        }
        cyq_val_t **ni = (cyq_val_t **)ag_arena_alloc_aligned(a, bytes, alignof(cyq_val_t *));
        if (AG_UNLIKELY(ni == nullptr)) {
            return false;
        }
        if (arr->u.arr.len > 0) {
            memcpy(ni, arr->u.arr.items, (size_t)arr->u.arr.len * sizeof(cyq_val_t *));
        }
        arr->u.arr.items = ni;
        arr->u.arr.cap = (uint32_t)ncap;
    }
    arr->u.arr.items[arr->u.arr.len++] = item;
    return true;
}

bool cyq_arr_del(cyq_val_t *arr, size_t idx) {
    if (arr == nullptr || arr->type != CYQ_ARRAY || idx >= arr->u.arr.len) {
        return false;
    }
    size_t tail = arr->u.arr.len - idx - 1;
    if (tail > 0) {
        memmove(&arr->u.arr.items[idx], &arr->u.arr.items[idx + 1], tail * sizeof(cyq_val_t *));
    }
    arr->u.arr.len--;
    return true;
}

static bool map_rebuild_buckets(ag_arena_t *a, cyq_map_t *m, size_t min_cap) {
    size_t bcap = 64;
    while (bcap < min_cap * 2) {
        if (ckd_mul(&bcap, bcap, 2) || bcap > UINT32_MAX) {
            return false;
        }
    }
    size_t bytes = 0;
    if (ckd_mul(&bytes, bcap, sizeof(uint32_t))) {
        return false;
    }
    uint32_t *buckets = (uint32_t *)ag_arena_alloc_aligned(a, bytes, alignof(uint32_t));
    if (AG_UNLIKELY(buckets == nullptr)) {
        return false;
    }
    memset(buckets, 0, bytes);
    size_t mask = bcap - 1;
    for (uint32_t i = 0; i < m->len; ++i) {
        size_t slot = (size_t)m->entries[i].hash & mask;
        while (buckets[slot] != 0) {
            slot = (slot + 1) & mask;
        }
        buckets[slot] = i + 1;
    }
    m->buckets = buckets;
    m->bucket_cap = (uint32_t)bcap;
    return true;
}

static cyq_kv_t *map_find_hashed(const cyq_map_t *m, const char *key, size_t key_len, uint32_t h) {
    if (m->buckets != nullptr && m->bucket_cap > 0) {
        size_t mask = (size_t)m->bucket_cap - 1;
        size_t slot = (size_t)h & mask;
        while (true) {
            uint32_t idx1 = m->buckets[slot];
            if (idx1 == 0) {
                return nullptr;
            }
            cyq_kv_t *e = &m->entries[idx1 - 1];
            if (e->hash == h && e->key_len == key_len &&
                (key_len == 0 || memcmp(e->key, key, key_len) == 0)) {
                return e;
            }
            slot = (slot + 1) & mask;
        }
    }
    for (uint32_t i = 0; i < m->len; ++i) {
        cyq_kv_t *e = &m->entries[i];
        if (e->hash == h && e->key_len == key_len &&
            (key_len == 0 || memcmp(e->key, key, key_len) == 0)) {
            return e;
        }
    }
    return nullptr;
}

cyq_kv_t *cyq_map_find(const cyq_val_t *map, const char *key, size_t key_len) {
    if (map == nullptr || map->type != CYQ_MAP || map->u.map.len == 0) {
        return nullptr;
    }
    uint32_t h = cyq_hash32(key, key_len);
    return map_find_hashed(&map->u.map, key, key_len, h);
}

cyq_val_t *cyq_map_get(const cyq_val_t *map, const char *key, size_t key_len) {
    cyq_kv_t *kv = cyq_map_find(map, key, key_len);
    return kv != nullptr ? kv->val : nullptr;
}

bool cyq_map_set(ag_arena_t *a, cyq_val_t *map, const char *key, size_t key_len, cyq_val_t *val) {
    if (AG_UNLIKELY(map == nullptr || map->type != CYQ_MAP || key_len > UINT32_MAX)) {
        return false;
    }
    cyq_map_t *m = &map->u.map;
    uint32_t h = cyq_hash32(key, key_len);
    cyq_kv_t *existing = map_find_hashed(m, key, key_len, h);
    if (existing != nullptr) {
        existing->val = val;
        return true;
    }
    if (m->len == m->cap) {
        size_t ncap = m->cap == 0 ? 4 : (size_t)m->cap * 2;
        if (ncap > UINT32_MAX) {
            return false;
        }
        size_t bytes = 0;
        if (ckd_mul(&bytes, ncap, sizeof(cyq_kv_t))) {
            return false;
        }
        cyq_kv_t *ne = (cyq_kv_t *)ag_arena_alloc_aligned(a, bytes, alignof(cyq_kv_t));
        if (AG_UNLIKELY(ne == nullptr)) {
            return false;
        }
        if (m->len > 0) {
            memcpy(ne, m->entries, (size_t)m->len * sizeof(cyq_kv_t));
        }
        m->entries = ne;
        m->cap = (uint32_t)ncap;
    }
    char *kcopy = ag_arena_strndup(a, key != nullptr ? key : "", key_len);
    if (AG_UNLIKELY(kcopy == nullptr)) {
        return false;
    }
    uint32_t idx = m->len++;
    m->entries[idx].key = kcopy;
    m->entries[idx].val = val;
    m->entries[idx].key_len = (uint32_t)key_len;
    m->entries[idx].hash = h;

    if (m->buckets == nullptr) {
        if (m->len >= CYQ_MAP_HASH_THRESHOLD) {
            if (!map_rebuild_buckets(a, m, m->len)) {
                return false;
            }
        }
    } else if ((size_t)m->len * 2 >= m->bucket_cap) {
        if (!map_rebuild_buckets(a, m, m->len)) {
            return false;
        }
    } else {
        size_t mask = (size_t)m->bucket_cap - 1;
        size_t slot = (size_t)h & mask;
        while (m->buckets[slot] != 0) {
            slot = (slot + 1) & mask;
        }
        m->buckets[slot] = idx + 1;
    }
    return true;
}

bool cyq_map_del(ag_arena_t *a, cyq_val_t *map, const char *key, size_t key_len) {
    if (map == nullptr || map->type != CYQ_MAP || map->u.map.len == 0) {
        return false;
    }
    cyq_map_t *m = &map->u.map;
    uint32_t h = cyq_hash32(key, key_len);
    cyq_kv_t *kv = map_find_hashed(m, key, key_len, h);
    if (kv == nullptr) {
        return false;
    }
    size_t idx = (size_t)(kv - m->entries);
    size_t tail = m->len - idx - 1;
    if (tail > 0) {
        memmove(&m->entries[idx], &m->entries[idx + 1], tail * sizeof(cyq_kv_t));
    }
    m->len--;
    if (m->buckets != nullptr) {
        if (m->len < CYQ_MAP_HASH_THRESHOLD) {
            m->buckets = nullptr;
            m->bucket_cap = 0;
        } else {
            (void)map_rebuild_buckets(a, m, m->len);
        }
    }
    return true;
}

static cyq_val_t *val_clone_rec(ag_arena_t *a, const cyq_val_t *v, int depth, size_t *budget) {
    if (budget != nullptr) {
        if (*budget == 0) {
            return nullptr;
        }
        (*budget)--;
    }
    if (v == nullptr) {
        return cyq_val_null(a);
    }
    if (depth > CYQ_MAX_DEPTH) {
        return nullptr;
    }
    switch (v->type) {
    case CYQ_NULL:
        return cyq_val_null(a);
    case CYQ_BOOL:
        return cyq_val_bool(a, v->u.b);
    case CYQ_INT:
        return cyq_val_int(a, v->u.i);
    case CYQ_FLOAT:
        return cyq_val_float(a, v->u.f);
    case CYQ_STR: {
        cyq_val_t *c = cyq_val_str(a, v->u.s.ptr, v->u.s.len);
        if (c != nullptr) c->flags = v->flags;
        return c;
    }
    case CYQ_DATETIME:
        return cyq_val_datetime(a, v->u.s.ptr, v->u.s.len);
    case CYQ_ARRAY: {
        cyq_val_t *arr = cyq_val_array(a);
        if (arr == nullptr) return nullptr;
        arr->flags = v->flags;
        for (size_t i = 0; i < v->u.arr.len; ++i) {
            cyq_val_t *item = val_clone_rec(a, v->u.arr.items[i], depth + 1, budget);
            if (item == nullptr || !cyq_arr_push(a, arr, item)) return nullptr;
        }
        return arr;
    }
    case CYQ_MAP: {
        cyq_val_t *map = cyq_val_map(a);
        if (map == nullptr) return nullptr;
        map->flags = v->flags;
        for (size_t i = 0; i < v->u.map.len; ++i) {
            const cyq_kv_t *e = &v->u.map.entries[i];
            cyq_val_t *val = val_clone_rec(a, e->val, depth + 1, budget);
            if (val == nullptr || !cyq_map_set(a, map, e->key, e->key_len, val)) return nullptr;
        }
        return map;
    }
    }
    return nullptr;
}

cyq_val_t *cyq_val_clone(ag_arena_t *a, const cyq_val_t *v) {
    return val_clone_rec(a, v, 0, nullptr);
}

cyq_val_t *cyq_val_clone_budget(ag_arena_t *a, const cyq_val_t *v, size_t *budget) {
    return val_clone_rec(a, v, 0, budget);
}

static int type_rank(cyq_type_t t) {
    switch (t) {
    case CYQ_NULL:
        return 0;
    case CYQ_BOOL:
        return 1;
    case CYQ_INT:
    case CYQ_FLOAT:
        return 2;
    case CYQ_STR:
    case CYQ_DATETIME:
        return 3;
    case CYQ_ARRAY:
        return 4;
    case CYQ_MAP:
        return 5;
    }
    return 0;
}

static int cmp_double(double a, double b) {
    bool na = isnan(a);
    bool nb = isnan(b);
    if (na && nb) return 0;
    if (na) return -1;
    if (nb) return 1;
    if (a < b) return -1;
    if (a > b) return 1;
    return 0;
}

static int cmp_int_double(int64_t i, double d) {
    if (isnan(d)) return 1;
    if (d < -9223372036854775808.0) return 1;
    if (d >= 9223372036854775808.0) return -1;
    double di = (double)i;
    if (di < d) return -1;
    if (di > d) return 1;
    // Handle exact boundary near 2^53..2^63 when d is integral
    int64_t trunc_d = (int64_t)d;
    if ((double)trunc_d == d) {
        if (i < trunc_d) return -1;
        if (i > trunc_d) return 1;
        return 0;
    }
    return 0;
}

static int val_cmp_rec(const cyq_val_t *a, const cyq_val_t *b, int depth) {
    if (a == b) return 0;
    if (a == nullptr) return b == nullptr ? 0 : -1;
    if (b == nullptr) return 1;
    if (depth > CYQ_MAX_DEPTH) return 0;

    int ra = type_rank(a->type);
    int rb = type_rank(b->type);
    if (ra != rb) {
        return ra < rb ? -1 : 1;
    }
    switch (ra) {
    case 0:
        return 0;
    case 1:
        return (int)a->u.b - (int)b->u.b;
    case 2:
        if (a->type == CYQ_INT && b->type == CYQ_INT) {
            return a->u.i < b->u.i ? -1 : (a->u.i > b->u.i ? 1 : 0);
        }
        if (a->type == CYQ_INT && b->type == CYQ_FLOAT) {
            return cmp_int_double(a->u.i, b->u.f);
        }
        if (a->type == CYQ_FLOAT && b->type == CYQ_INT) {
            return -cmp_int_double(b->u.i, a->u.f);
        }
        return cmp_double(a->u.f, b->u.f);
    case 3: {
        size_t min_len = a->u.s.len < b->u.s.len ? a->u.s.len : b->u.s.len;
        if (min_len > 0) {
            int c = memcmp(a->u.s.ptr, b->u.s.ptr, min_len);
            if (c != 0) return c < 0 ? -1 : 1;
        }
        return a->u.s.len < b->u.s.len ? -1 : (a->u.s.len > b->u.s.len ? 1 : 0);
    }
    case 4: {
        size_t min_len = a->u.arr.len < b->u.arr.len ? a->u.arr.len : b->u.arr.len;
        for (size_t i = 0; i < min_len; ++i) {
            int c = val_cmp_rec(a->u.arr.items[i], b->u.arr.items[i], depth + 1);
            if (c != 0) return c;
        }
        return a->u.arr.len < b->u.arr.len ? -1 : (a->u.arr.len > b->u.arr.len ? 1 : 0);
    }
    case 5: {
        size_t la = a->u.map.len;
        size_t lb = b->u.map.len;
        if (la != lb) {
            return la < lb ? -1 : 1;
        }
        // Compare keys in sorted order, then values (matches jq semantics)
        size_t min_len = la;
        for (size_t i = 0; i < min_len; ++i) {
            const cyq_kv_t *ea = &a->u.map.entries[i];
            const cyq_val_t *vb = cyq_map_get(b, ea->key, ea->key_len);
            if (vb == nullptr) {
                const cyq_kv_t *eb = &b->u.map.entries[i];
                size_t kl = ea->key_len < eb->key_len ? ea->key_len : eb->key_len;
                int kc = kl > 0 ? memcmp(ea->key, eb->key, kl) : 0;
                if (kc != 0) return kc < 0 ? -1 : 1;
                return ea->key_len < eb->key_len ? -1 : 1;
            }
            int vc = val_cmp_rec(ea->val, vb, depth + 1);
            if (vc != 0) return vc;
        }
        return 0;
    }
    }
    return 0;
}

int cyq_val_compare(const cyq_val_t *a, const cyq_val_t *b) {
    return val_cmp_rec(a, b, 0);
}

static bool val_eq_rec(const cyq_val_t *a, const cyq_val_t *b, int depth) {
    if (a == b) {
        if (a != nullptr && a->type == CYQ_FLOAT && isnan(a->u.f)) {
            return false;
        }
        return true;
    }
    if (a == nullptr || b == nullptr) return false;
    if (depth > CYQ_MAX_DEPTH) return false;

    int ra = type_rank(a->type);
    int rb = type_rank(b->type);
    if (ra != rb) return false;

    switch (ra) {
    case 0:
        return true;
    case 1:
        return a->u.b == b->u.b;
    case 2:
        if (a->type == CYQ_INT && b->type == CYQ_INT) return a->u.i == b->u.i;
        if (a->type == CYQ_FLOAT && b->type == CYQ_FLOAT) return a->u.f == b->u.f;
        if (a->type == CYQ_INT) return !isnan(b->u.f) && cmp_int_double(a->u.i, b->u.f) == 0;
        return !isnan(a->u.f) && cmp_int_double(b->u.i, a->u.f) == 0;
    case 3:
        return a->u.s.len == b->u.s.len &&
               (a->u.s.len == 0 || memcmp(a->u.s.ptr, b->u.s.ptr, a->u.s.len) == 0);
    case 4:
        if (a->u.arr.len != b->u.arr.len) return false;
        for (size_t i = 0; i < a->u.arr.len; ++i) {
            if (!val_eq_rec(a->u.arr.items[i], b->u.arr.items[i], depth + 1)) return false;
        }
        return true;
    case 5:
        if (a->u.map.len != b->u.map.len) return false;
        for (size_t i = 0; i < a->u.map.len; ++i) {
            const cyq_kv_t *e = &a->u.map.entries[i];
            const cyq_val_t *bv = cyq_map_get(b, e->key, e->key_len);
            if (bv == nullptr || !val_eq_rec(e->val, bv, depth + 1)) return false;
        }
        return true;
    }
    return false;
}

bool cyq_val_equal(const cyq_val_t *a, const cyq_val_t *b) {
    return val_eq_rec(a, b, 0);
}

bool cyq_val_truthy(const cyq_val_t *v) {
    if (v == nullptr || v->type == CYQ_NULL) return false;
    if (v->type == CYQ_BOOL) return v->u.b;
    return true;
}

static bool val_contains_rec(const cyq_val_t *hay, const cyq_val_t *needle, int depth) {
    if (hay == nullptr || needle == nullptr || depth > CYQ_MAX_DEPTH) return false;
    if ((hay->type == CYQ_STR || hay->type == CYQ_DATETIME) &&
        (needle->type == CYQ_STR || needle->type == CYQ_DATETIME)) {
        if (needle->u.s.len == 0) return true;
        return ag_simd_find_lit(hay->u.s.ptr, hay->u.s.len, needle->u.s.ptr, needle->u.s.len) !=
               nullptr;
    }
    if (hay->type == CYQ_ARRAY && needle->type == CYQ_ARRAY) {
        for (size_t i = 0; i < needle->u.arr.len; ++i) {
            bool found = false;
            for (size_t j = 0; j < hay->u.arr.len; ++j) {
                if (val_contains_rec(hay->u.arr.items[j], needle->u.arr.items[i], depth + 1)) {
                    found = true;
                    break;
                }
            }
            if (!found) return false;
        }
        return true;
    }
    if (hay->type == CYQ_ARRAY && needle->type != CYQ_ARRAY) {
        // Convenience: array contains element
        for (size_t j = 0; j < hay->u.arr.len; ++j) {
            if (val_eq_rec(hay->u.arr.items[j], needle, depth + 1)) return true;
        }
        return false;
    }
    if (hay->type == CYQ_MAP && needle->type == CYQ_MAP) {
        for (size_t i = 0; i < needle->u.map.len; ++i) {
            const cyq_kv_t *ne = &needle->u.map.entries[i];
            const cyq_val_t *hv = cyq_map_get(hay, ne->key, ne->key_len);
            if (hv == nullptr || !val_contains_rec(hv, ne->val, depth + 1)) return false;
        }
        return true;
    }
    return val_eq_rec(hay, needle, depth + 1);
}

bool cyq_val_contains(const cyq_val_t *hay, const cyq_val_t *needle) {
    return val_contains_rec(hay, needle, 0);
}

const char *cyq_type_name(cyq_type_t t) {
    switch (t) {
    case CYQ_NULL:
        return "null";
    case CYQ_BOOL:
        return "boolean";
    case CYQ_INT:
    case CYQ_FLOAT:
        return "number";
    case CYQ_STR:
    case CYQ_DATETIME:
        return "string";
    case CYQ_ARRAY:
        return "array";
    case CYQ_MAP:
        return "object";
    }
    return "null";
}

void cyq_list_init(cyq_val_list_t *list) {
    list->items = nullptr;
    list->len = 0;
    list->cap = 0;
}

void cyq_list_destroy(cyq_val_list_t *list) {
    free(list->items);
    list->items = nullptr;
    list->len = 0;
    list->cap = 0;
}

bool cyq_list_push(cyq_val_list_t *list, cyq_val_t *v) {
    if (list->len == list->cap) {
        size_t ncap = list->cap == 0 ? 16 : list->cap * 2;
        size_t bytes = 0;
        if (ckd_mul(&bytes, ncap, sizeof(cyq_val_t *))) {
            return false;
        }
        cyq_val_t **ni = (cyq_val_t **)realloc(list->items, bytes);
        if (AG_UNLIKELY(ni == nullptr)) {
            return false;
        }
        list->items = ni;
        list->cap = ncap;
    }
    list->items[list->len++] = v;
    return true;
}

size_t cyq_encode_utf8(uint32_t cp, char out[4]) {
    if (cp <= 0x7Fu) {
        out[0] = (char)cp;
        return 1;
    }
    if (cp <= 0x7FFu) {
        out[0] = (char)(0xC0u | (cp >> 6));
        out[1] = (char)(0x80u | (cp & 0x3Fu));
        return 2;
    }
    if (cp <= 0xFFFFu) {
        out[0] = (char)(0xE0u | (cp >> 12));
        out[1] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        out[2] = (char)(0x80u | (cp & 0x3Fu));
        return 3;
    }
    if (cp <= 0x10FFFFu) {
        out[0] = (char)(0xF0u | (cp >> 18));
        out[1] = (char)(0x80u | ((cp >> 12) & 0x3Fu));
        out[2] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        out[3] = (char)(0x80u | (cp & 0x3Fu));
        return 4;
    }
    // Replacement character U+FFFD
    out[0] = (char)0xEFu;
    out[1] = (char)0xBFu;
    out[2] = (char)0xBDu;
    return 3;
}
