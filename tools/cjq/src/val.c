#include "val.h"

#include "simd.h"

#include <math.h>
#include <stdio.h>
#include <time.h>
#include <unistd.h>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/random.h>
#elif !defined(__APPLE__) && !defined(__FreeBSD__) && !defined(__OpenBSD__) && !defined(__NetBSD__)
#include <fcntl.h>
#endif

_Atomic uint64_t g_cjq_hash_seed = 0x9e3779b97f4a7c15ULL;

__attribute__((constructor)) static void cjq_init_hash_seed(void) {
    uint64_t seed = 0;
#if defined(__APPLE__) || defined(__FreeBSD__) || defined(__OpenBSD__) || defined(__NetBSD__)
    arc4random_buf(&seed, sizeof(seed));
#else
    bool ok = false;
#if defined(__linux__)
    if (getrandom(&seed, sizeof(seed), 0) == (ssize_t)sizeof(seed)) {
        ok = true;
    }
#endif
    if (!ok) {
        int fd = open("/dev/urandom", O_RDONLY | O_CLOEXEC);
        if (fd >= 0) {
            if (read(fd, &seed, sizeof(seed)) == (ssize_t)sizeof(seed)) {
                ok = true;
            }
            close(fd);
        }
    }
    if (!ok) {
        seed = ((uint64_t)getpid() << 32) ^ (uint64_t)(uintptr_t)&seed ^ (uint64_t)time(nullptr);
    }
#endif
    seed ^= 0x9e3779b97f4a7c15ULL;
    seed = (seed ^ (seed >> 30)) * 0xbf58476d1ce4e5b9ULL;
    seed = (seed ^ (seed >> 27)) * 0x94d049bb133111ebULL;
    seed ^= seed >> 31;
    if (seed == 0) {
        seed = 0x9e3779b97f4a7c15ULL;
    }
    atomic_store_explicit(&g_cjq_hash_seed, seed, memory_order_relaxed);
}

static constexpr uint32_t CJQ_VAL_MAX_DEPTH = 10000;

// ---------------------------------------------------------------------------
// Growable byte buffer helpers (declared in common.h)
// ---------------------------------------------------------------------------

bool cjq_buf_reserve(cjq_buf_t *b, size_t extra) {
    size_t need = 0;
    if (CJQ_UNLIKELY(ckd_add(&need, b->len, extra))) {
        return false;
    }
    if (CJQ_LIKELY(need <= b->cap)) {
        return true;
    }
    size_t new_cap = b->cap == 0 ? 256u : b->cap;
    while (new_cap < need) {
        size_t doubled = 0;
        if (CJQ_UNLIKELY(ckd_mul(&doubled, new_cap, (size_t)2))) {
            new_cap = need;
            break;
        }
        new_cap = doubled;
    }
    char *nd = (char *)realloc(b->data, new_cap);
    if (CJQ_UNLIKELY(nd == nullptr)) {
        return false;
    }
    b->data = nd;
    b->cap = new_cap;
    return true;
}

bool cjq_buf_append(cjq_buf_t *b, const char *s, size_t n) {
    if (n == 0) {
        return true;
    }
    if (CJQ_UNLIKELY(!cjq_buf_reserve(b, n))) {
        return false;
    }
    memcpy(b->data + b->len, s, n);
    b->len += n;
    return true;
}

bool cjq_buf_append_ch(cjq_buf_t *b, char c) {
    if (CJQ_UNLIKELY(b->len == b->cap)) {
        if (!cjq_buf_reserve(b, 1)) {
            return false;
        }
    }
    b->data[b->len++] = c;
    return true;
}

static const char CJQ_DIGIT_PAIRS[200] = {
    '0', '0', '0', '1', '0', '2', '0', '3', '0', '4', '0', '5', '0', '6', '0', '7', '0', '8', '0',
    '9', '1', '0', '1', '1', '1', '2', '1', '3', '1', '4', '1', '5', '1', '6', '1', '7', '1', '8',
    '1', '9', '2', '0', '2', '1', '2', '2', '2', '3', '2', '4', '2', '5', '2', '6', '2', '7', '2',
    '8', '2', '9', '3', '0', '3', '1', '3', '2', '3', '3', '3', '4', '3', '5', '3', '6', '3', '7',
    '3', '8', '3', '9', '4', '0', '4', '1', '4', '2', '4', '3', '4', '4', '4', '5', '4', '6', '4',
    '7', '4', '8', '4', '9', '5', '0', '5', '1', '5', '2', '5', '3', '5', '4', '5', '5', '5', '6',
    '5', '7', '5', '8', '5', '9', '6', '0', '6', '1', '6', '2', '6', '3', '6', '4', '6', '5', '6',
    '6', '6', '7', '6', '8', '6', '9', '7', '0', '7', '1', '7', '2', '7', '3', '7', '4', '7', '5',
    '7', '6', '7', '7', '7', '8', '7', '9', '8', '0', '8', '1', '8', '2', '8', '3', '8', '4', '8',
    '5', '8', '6', '8', '7', '8', '8', '8', '9', '9', '0', '9', '1', '9', '2', '9', '3', '9', '4',
    '9', '5', '9', '6', '9', '7', '9', '8', '9', '9',
};

bool cjq_buf_append_i64(cjq_buf_t *b, int64_t v) {
    char tmp[24];
    char *p = tmp + sizeof(tmp);
    bool neg = v < 0;
    uint64_t uv = neg ? ((uint64_t)(-(v + 1)) + 1ULL) : (uint64_t)v;

    while (uv >= 100ULL) {
        uint64_t q = uv / 100ULL;
        uint64_t r = (uv - q * 100ULL) * 2ULL;
        uv = q;
        p -= 2;
        p[0] = CJQ_DIGIT_PAIRS[r];
        p[1] = CJQ_DIGIT_PAIRS[r + 1];
    }
    if (uv >= 10ULL) {
        uint64_t r = uv * 2ULL;
        p -= 2;
        p[0] = CJQ_DIGIT_PAIRS[r];
        p[1] = CJQ_DIGIT_PAIRS[r + 1];
    } else {
        *--p = (char)('0' + uv);
    }
    if (neg) {
        *--p = '-';
    }
    return cjq_buf_append(b, p, (size_t)((tmp + sizeof(tmp)) - p));
}

bool cjq_buf_append_double(cjq_buf_t *b, double v) {
    if (CJQ_UNLIKELY(isnan(v))) {
        return cjq_buf_append(b, "null", 4);
    }
    if (CJQ_UNLIKELY(isinf(v))) {
        if (v < 0.0) {
            return cjq_buf_append(b, "-1.7976931348623157e+308", 24);
        }
        return cjq_buf_append(b, "1.7976931348623157e+308", 23);
    }
    if (v == 0.0) {
        if (signbit(v)) {
            return cjq_buf_append(b, "-0", 2);
        }
        return cjq_buf_append_ch(b, '0');
    }
    // Fast exact integer formatting within jq's non-scientific range (|v| < 1e16)
    if (fabs(v) < 1e16) {
        int64_t iv = (int64_t)v;
        if ((double)iv == v) {
            return cjq_buf_append_i64(b, iv);
        }
    }

    char tmp[48];
    int n = snprintf(tmp, sizeof(tmp), "%.15g", v);
    if (n > 0 && (size_t)n < sizeof(tmp) && strtod(tmp, nullptr) == v) {
        return cjq_buf_append(b, tmp, (size_t)n);
    }
    n = snprintf(tmp, sizeof(tmp), "%.16g", v);
    if (n > 0 && (size_t)n < sizeof(tmp) && strtod(tmp, nullptr) == v) {
        return cjq_buf_append(b, tmp, (size_t)n);
    }
    n = snprintf(tmp, sizeof(tmp), "%.17g", v);
    if (CJQ_UNLIKELY(n <= 0 || (size_t)n >= sizeof(tmp))) {
        return false;
    }
    return cjq_buf_append(b, tmp, (size_t)n);
}

static const char CJQ_HEX_LOWER[] = "0123456789abcdef";

bool cjq_buf_append_json_str(cjq_buf_t *b, const char *s, size_t n) {
    if (CJQ_UNLIKELY(!cjq_buf_ensure_inline(b, n + 2))) {
        return false;
    }
    b->data[b->len++] = '"';
    if (n > 0 && s != nullptr) {
        const char *p = s;
        const char *end = s + n;
        const char *hit = cjq_simd_scan_str_esc(p, end);
        if (CJQ_LIKELY(hit == end)) {
            memcpy(b->data + b->len, p, n);
            b->len += n;
            b->data[b->len++] = '"';
            return true;
        }
        while (p < end) {
            if (hit > p) {
                if (CJQ_UNLIKELY(!cjq_buf_append(b, p, (size_t)(hit - p)))) {
                    return false;
                }
            }
            if (hit == end) {
                break;
            }
            uint8_t c = (uint8_t)*hit;
            switch (c) {
            case '"':
                if (!cjq_buf_append(b, "\\\"", 2)) {
                    return false;
                }
                break;
            case '\\':
                if (!cjq_buf_append(b, "\\\\", 2)) {
                    return false;
                }
                break;
            case '\b':
                if (!cjq_buf_append(b, "\\b", 2)) {
                    return false;
                }
                break;
            case '\f':
                if (!cjq_buf_append(b, "\\f", 2)) {
                    return false;
                }
                break;
            case '\n':
                if (!cjq_buf_append(b, "\\n", 2)) {
                    return false;
                }
                break;
            case '\r':
                if (!cjq_buf_append(b, "\\r", 2)) {
                    return false;
                }
                break;
            case '\t':
                if (!cjq_buf_append(b, "\\t", 2)) {
                    return false;
                }
                break;
            default: {
                char esc[6] = {'\\', 'u', '0', '0', CJQ_HEX_LOWER[c >> 4], CJQ_HEX_LOWER[c & 0x0Fu]};
                if (!cjq_buf_append(b, esc, 6)) {
                    return false;
                }
                break;
            }
            }
            p = hit + 1;
            if (p < end) {
                hit = cjq_simd_scan_str_esc(p, end);
            }
        }
    }
    return cjq_buf_append_ch(b, '"');
}

// ---------------------------------------------------------------------------
// Value constructors & container operations
// ---------------------------------------------------------------------------

cjq_val_t cjq_num(cjq_arena_t *a, double d) {
    cjq_num_t *num = (cjq_num_t *)cjq_arena_alloc_aligned(a, sizeof(cjq_num_t), alignof(cjq_num_t));
    if (CJQ_UNLIKELY(num == nullptr)) {
        return cjq_null();
    }
    num->d = d;
    num->raw = nullptr;
    num->raw_len = 0;
    return (cjq_val_t){.kind = CJQ_NUM, .u.num = num};
}

cjq_val_t cjq_num_raw(cjq_arena_t *a, double d, const char *raw, uint32_t raw_len) {
    cjq_num_t *num = (cjq_num_t *)cjq_arena_alloc_aligned(a, sizeof(cjq_num_t), alignof(cjq_num_t));
    if (CJQ_UNLIKELY(num == nullptr)) {
        return cjq_null();
    }
    num->d = d;
    num->raw = raw;
    num->raw_len = raw_len;
    return (cjq_val_t){.kind = CJQ_NUM, .u.num = num};
}

cjq_val_t cjq_str_view(cjq_arena_t *a, const char *s, size_t len) {
    if (CJQ_UNLIKELY(len > UINT32_MAX)) {
        return cjq_null();
    }
    cjq_str_t *st = (cjq_str_t *)cjq_arena_alloc_aligned(a, sizeof(cjq_str_t), alignof(cjq_str_t));
    if (CJQ_UNLIKELY(st == nullptr)) {
        return cjq_null();
    }
    st->ptr = (s != nullptr) ? s : "";
    st->len = (uint32_t)len;
    st->hash = 0;
    return (cjq_val_t){.kind = CJQ_STR, .u.str = st};
}

cjq_val_t cjq_str_copy(cjq_arena_t *a, const char *s, size_t len) {
    if (CJQ_UNLIKELY(len > UINT32_MAX)) {
        return cjq_null();
    }
    cjq_str_t *st = (cjq_str_t *)cjq_arena_alloc_aligned(a, sizeof(cjq_str_t), alignof(cjq_str_t));
    if (CJQ_UNLIKELY(st == nullptr)) {
        return cjq_null();
    }
    char *copy = cjq_arena_strndup(a, s != nullptr ? s : "", len);
    if (CJQ_UNLIKELY(copy == nullptr)) {
        return cjq_null();
    }
    st->ptr = copy;
    st->len = (uint32_t)len;
    st->hash = 0;
    return (cjq_val_t){.kind = CJQ_STR, .u.str = st};
}

cjq_val_t cjq_arr_new(cjq_arena_t *a, uint32_t init_cap) {
    cjq_arr_t *arr = (cjq_arr_t *)cjq_arena_alloc_aligned(a, sizeof(cjq_arr_t), alignof(cjq_arr_t));
    if (CJQ_UNLIKELY(arr == nullptr)) {
        return cjq_null();
    }
    arr->len = 0;
    arr->cap = 0;
    arr->items = nullptr;
    if (init_cap > 0) {
        size_t bytes = 0;
        if (CJQ_UNLIKELY(ckd_mul(&bytes, (size_t)init_cap, sizeof(cjq_val_t)))) {
            return cjq_null();
        }
        cjq_val_t *items = (cjq_val_t *)cjq_arena_alloc_aligned(a, bytes, alignof(cjq_val_t));
        if (CJQ_UNLIKELY(items == nullptr)) {
            return cjq_null();
        }
        arr->items = items;
        arr->cap = init_cap;
    }
    return (cjq_val_t){.kind = CJQ_ARR, .u.arr = arr};
}

cjq_val_t cjq_obj_new(cjq_arena_t *a, uint32_t init_cap) {
    cjq_obj_t *obj = (cjq_obj_t *)cjq_arena_alloc_aligned(a, sizeof(cjq_obj_t), alignof(cjq_obj_t));
    if (CJQ_UNLIKELY(obj == nullptr)) {
        return cjq_null();
    }
    obj->len = 0;
    obj->cap = 0;
    obj->pairs = nullptr;
    obj->index = nullptr;
    obj->index_mask = 0;
    if (init_cap > 0) {
        size_t bytes = 0;
        if (CJQ_UNLIKELY(ckd_mul(&bytes, (size_t)init_cap, sizeof(cjq_kv_t)))) {
            return cjq_null();
        }
        cjq_kv_t *pairs = (cjq_kv_t *)cjq_arena_alloc_aligned(a, bytes, alignof(cjq_kv_t));
        if (CJQ_UNLIKELY(pairs == nullptr)) {
            return cjq_null();
        }
        obj->pairs = pairs;
        obj->cap = init_cap;
    }
    return (cjq_val_t){.kind = CJQ_OBJ, .u.obj = obj};
}

bool cjq_arr_push(cjq_arena_t *a, cjq_val_t arr, cjq_val_t elem) {
    if (CJQ_UNLIKELY(arr.kind != CJQ_ARR || arr.u.arr == nullptr)) {
        return false;
    }
    cjq_arr_t *ar = arr.u.arr;
    if (CJQ_UNLIKELY(ar->len == ar->cap)) {
        uint32_t new_cap = ar->cap == 0 ? 8u : ar->cap * 2u;
        if (CJQ_UNLIKELY(new_cap <= ar->cap)) {
            return false;
        }
        size_t bytes = 0;
        if (CJQ_UNLIKELY(ckd_mul(&bytes, (size_t)new_cap, sizeof(cjq_val_t)))) {
            return false;
        }
        cjq_val_t *ni = (cjq_val_t *)cjq_arena_alloc_aligned(a, bytes, alignof(cjq_val_t));
        if (CJQ_UNLIKELY(ni == nullptr)) {
            return false;
        }
        if (ar->len > 0) {
            memcpy(ni, ar->items, (size_t)ar->len * sizeof(cjq_val_t));
        }
        ar->items = ni;
        ar->cap = new_cap;
    }
    ar->items[ar->len++] = elem;
    return true;
}

static bool cjq_obj_rebuild_index(cjq_arena_t *a, cjq_obj_t *o, uint32_t table_size) {
    size_t bytes = 0;
    if (CJQ_UNLIKELY(ckd_mul(&bytes, (size_t)table_size, sizeof(int32_t)))) {
        return false;
    }
    int32_t *idx = (int32_t *)cjq_arena_alloc_aligned(a, bytes, alignof(int32_t));
    if (CJQ_UNLIKELY(idx == nullptr)) {
        return false;
    }
    memset(idx, 0xFF, bytes); // fill with -1
    uint32_t mask = table_size - 1u;
    for (uint32_t i = 0; i < o->len; ++i) {
        if (o->pairs[i].key_hash == 0u) {
            o->pairs[i].key_hash = cjq_key_hash32(o->pairs[i].key, o->pairs[i].key_len);
        }
        uint32_t slot = o->pairs[i].key_hash & mask;
        while (idx[slot] >= 0) {
            slot = (slot + 1u) & mask;
        }
        idx[slot] = (int32_t)i;
    }
    o->index = idx;
    o->index_mask = mask;
    return true;
}

static inline int32_t cjq_obj_find_linear(const cjq_obj_t *o, const char *key, size_t klen) {
    for (uint32_t i = 0; i < o->len; ++i) {
        const cjq_kv_t *kv = &o->pairs[i];
        if (kv->key_len == klen && (klen == 0 || memcmp(kv->key, key, klen) == 0)) {
            return (int32_t)i;
        }
    }
    return -1;
}

static inline int32_t cjq_obj_find_indexed(const cjq_obj_t *o, const char *key, size_t klen,
                                           uint32_t kh, uint32_t *empty_slot_out) {
    uint32_t mask = o->index_mask;
    uint32_t slot = kh & mask;
    for (;;) {
        int32_t pi = o->index[slot];
        if (pi < 0) {
            if (empty_slot_out != nullptr) {
                *empty_slot_out = slot;
            }
            return -1;
        }
        const cjq_kv_t *kv = &o->pairs[(uint32_t)pi];
        if (kv->key_len == klen && kv->key_hash == kh &&
            (klen == 0 || memcmp(kv->key, key, klen) == 0)) {
            return pi;
        }
        slot = (slot + 1u) & mask;
    }
}

bool cjq_obj_set(cjq_arena_t *a, cjq_val_t obj, const char *key, size_t klen, cjq_val_t val) {
    if (CJQ_UNLIKELY(obj.kind != CJQ_OBJ || obj.u.obj == nullptr || klen > UINT32_MAX)) {
        return false;
    }
    cjq_obj_t *o = obj.u.obj;
    const char *kptr = key != nullptr ? key : "";
    uint32_t kh = 0;
    uint32_t empty_slot = 0;
    int32_t pos = -1;
    if (o->index != nullptr) {
        kh = cjq_key_hash32(kptr, klen);
        pos = cjq_obj_find_indexed(o, kptr, klen, kh, &empty_slot);
    } else {
        pos = cjq_obj_find_linear(o, kptr, klen);
    }
    if (pos >= 0) {
        o->pairs[(uint32_t)pos].val = val;
        return true;
    }

    if (CJQ_UNLIKELY(o->len == o->cap)) {
        uint32_t new_cap = o->cap == 0 ? 8u : o->cap * 2u;
        if (CJQ_UNLIKELY(new_cap <= o->cap)) {
            return false;
        }
        size_t bytes = 0;
        if (CJQ_UNLIKELY(ckd_mul(&bytes, (size_t)new_cap, sizeof(cjq_kv_t)))) {
            return false;
        }
        cjq_kv_t *np = (cjq_kv_t *)cjq_arena_alloc_aligned(a, bytes, alignof(cjq_kv_t));
        if (CJQ_UNLIKELY(np == nullptr)) {
            return false;
        }
        if (o->len > 0) {
            memcpy(np, o->pairs, (size_t)o->len * sizeof(cjq_kv_t));
        }
        o->pairs = np;
        o->cap = new_cap;
    }

    uint32_t new_idx = o->len;
    o->pairs[new_idx] = (cjq_kv_t){
        .key = kptr,
        .key_len = (uint32_t)klen,
        .key_hash = kh,
        .val = val,
    };
    o->len = new_idx + 1u;

    if (o->index == nullptr) {
        if (o->len >= 16u) {
            if (CJQ_UNLIKELY(o->len > (UINT32_MAX / 4u))) {
                return false;
            }
            uint32_t sz = 32u;
            while (sz < o->len * 2u) {
                sz *= 2u;
            }
            if (CJQ_UNLIKELY(!cjq_obj_rebuild_index(a, o, sz))) {
                return false;
            }
        }
    } else {
        uint32_t table_size = o->index_mask + 1u;
        if (o->len > (table_size / 2u)) {
            uint32_t new_sz = table_size * 2u;
            if (CJQ_UNLIKELY(new_sz <= table_size || !cjq_obj_rebuild_index(a, o, new_sz))) {
                return false;
            }
        } else {
            o->index[empty_slot] = (int32_t)new_idx;
        }
    }
    return true;
}

bool cjq_obj_get(cjq_val_t obj, const char *key, size_t klen, cjq_val_t *out) {
    if (CJQ_UNLIKELY(obj.kind != CJQ_OBJ || obj.u.obj == nullptr)) {
        return false;
    }
    const cjq_obj_t *o = obj.u.obj;
    if (o->len == 0) {
        return false;
    }
    const char *kptr = key != nullptr ? key : "";
    int32_t pos = (o->index != nullptr)
                      ? cjq_obj_find_indexed(o, kptr, klen, cjq_key_hash32(kptr, klen), nullptr)
                      : cjq_obj_find_linear(o, kptr, klen);
    if (pos < 0) {
        return false;
    }
    if (out != nullptr) {
        *out = o->pairs[(uint32_t)pos].val;
    }
    return true;
}

bool cjq_obj_has(cjq_val_t obj, const char *key, size_t klen) {
    return cjq_obj_get(obj, key, klen, nullptr);
}

cjq_val_t cjq_obj_del(cjq_arena_t *a, cjq_val_t obj, const char *key, size_t klen) {
    if (CJQ_UNLIKELY(obj.kind != CJQ_OBJ || obj.u.obj == nullptr)) {
        return obj;
    }
    const cjq_obj_t *o = obj.u.obj;
    const char *kptr = key != nullptr ? key : "";
    int32_t drop = (o->index != nullptr)
                       ? cjq_obj_find_indexed(o, kptr, klen, cjq_key_hash32(kptr, klen), nullptr)
                       : cjq_obj_find_linear(o, kptr, klen);
    uint32_t new_len = (drop >= 0) ? (o->len - 1u) : o->len;
    cjq_val_t res = cjq_obj_new(a, new_len);
    if (CJQ_UNLIKELY(res.kind != CJQ_OBJ)) {
        return cjq_null();
    }
    cjq_obj_t *no = res.u.obj;
    uint32_t dst_i = 0;
    for (uint32_t i = 0; i < o->len; ++i) {
        if ((int32_t)i == drop) {
            continue;
        }
        no->pairs[dst_i++] = o->pairs[i];
    }
    no->len = dst_i;
    if (no->len >= 16u) {
        uint32_t sz = 32u;
        while (sz < no->len * 2u) {
            sz *= 2u;
        }
        if (CJQ_UNLIKELY(!cjq_obj_rebuild_index(a, no, sz))) {
            return cjq_null();
        }
    }
    return res;
}

static cjq_val_t cjq_val_clone_rec(cjq_arena_t *a, cjq_val_t v, uint32_t depth, bool *too_deep) {
    if (CJQ_UNLIKELY(depth > CJQ_VAL_MAX_DEPTH)) {
        if (too_deep != nullptr) *too_deep = true;
        return cjq_null();
    }
    switch (v.kind) {
    case CJQ_NULL:
    case CJQ_FALSE:
    case CJQ_TRUE:
    case CJQ_INT:
        return v;
    case CJQ_NUM: {
        const char *raw = nullptr;
        uint32_t raw_len = 0;
        if (v.u.num->raw != nullptr && v.u.num->raw_len > 0) {
            raw = cjq_arena_strndup(a, v.u.num->raw, v.u.num->raw_len);
            if (CJQ_UNLIKELY(raw == nullptr)) {
                return cjq_null();
            }
            raw_len = v.u.num->raw_len;
        }
        return cjq_num_raw(a, v.u.num->d, raw, raw_len);
    }
    case CJQ_STR: {
        cjq_val_t s = cjq_str_copy(a, v.u.str->ptr, v.u.str->len);
        if (CJQ_LIKELY(s.kind == CJQ_STR)) {
            s.u.str->hash = v.u.str->hash;
        }
        return s;
    }
    case CJQ_ARR: {
        const cjq_arr_t *src = v.u.arr;
        cjq_val_t dst = cjq_arr_new(a, src->len);
        if (CJQ_UNLIKELY(dst.kind != CJQ_ARR)) {
            return cjq_null();
        }
        for (uint32_t i = 0; i < src->len; ++i) {
            dst.u.arr->items[i] = cjq_val_clone_rec(a, src->items[i], depth + 1u, too_deep);
            if (CJQ_UNLIKELY(too_deep != nullptr && *too_deep)) {
                return cjq_null();
            }
        }
        dst.u.arr->len = src->len;
        return dst;
    }
    case CJQ_OBJ: {
        const cjq_obj_t *src = v.u.obj;
        cjq_val_t dst = cjq_obj_new(a, src->len);
        if (CJQ_UNLIKELY(dst.kind != CJQ_OBJ)) {
            return cjq_null();
        }
        cjq_obj_t *no = dst.u.obj;
        for (uint32_t i = 0; i < src->len; ++i) {
            char *kcopy = cjq_arena_strndup(a, src->pairs[i].key, src->pairs[i].key_len);
            if (CJQ_UNLIKELY(kcopy == nullptr)) {
                return cjq_null();
            }
            cjq_val_t vc = cjq_val_clone_rec(a, src->pairs[i].val, depth + 1u, too_deep);
            if (CJQ_UNLIKELY(too_deep != nullptr && *too_deep)) {
                return cjq_null();
            }
            no->pairs[i] = (cjq_kv_t){
                .key = kcopy,
                .key_len = src->pairs[i].key_len,
                .key_hash = src->pairs[i].key_hash,
                .val = vc,
            };
        }
        no->len = src->len;
        if (no->len >= 16u) {
            uint32_t sz = 32u;
            while (sz < no->len * 2u) {
                sz *= 2u;
            }
            if (CJQ_UNLIKELY(!cjq_obj_rebuild_index(a, no, sz))) {
                return cjq_null();
            }
        }
        return dst;
    }
    }
    return cjq_null();
}

cjq_val_t cjq_val_clone(cjq_arena_t *a, cjq_val_t v) {
    return cjq_val_clone_rec(a, v, 0, nullptr);
}

cjq_val_t cjq_val_clone_checked(cjq_arena_t *a, cjq_val_t v, bool *too_deep) {
    if (too_deep != nullptr) *too_deep = false;
    return cjq_val_clone_rec(a, v, 0, too_deep);
}

// ---------------------------------------------------------------------------
// Type names, equality, ordering
// ---------------------------------------------------------------------------

const char *cjq_val_type_name(cjq_val_t v) {
    switch (v.kind) {
    case CJQ_NULL:
        return "null";
    case CJQ_FALSE:
    case CJQ_TRUE:
        return "boolean";
    case CJQ_INT:
    case CJQ_NUM:
        return "number";
    case CJQ_STR:
        return "string";
    case CJQ_ARR:
        return "array";
    case CJQ_OBJ:
        return "object";
    }
    return "null";
}

// Exact total comparison between int64_t and IEEE-754 double (NaN sorts before all numbers).
static inline int cjq_cmp_i64_double(int64_t i, double d) {
    if (CJQ_UNLIKELY(isnan(d))) {
        return 1; // NaN < any int64
    }
    if (d < -9223372036854775808.0) { // -2^63 (exact in IEEE-754)
        return 1;
    }
    if (d >= 9223372036854775808.0) { // +2^63 (exact in IEEE-754)
        return -1;
    }
    double t = trunc(d);
    int64_t di = (int64_t)t;
    if (i < di) {
        return -1;
    }
    if (i > di) {
        return 1;
    }
    if (d > t) {
        return -1;
    }
    if (d < t) {
        return 1;
    }
    return 0;
}

static inline int cjq_kv_key_cmp(const cjq_kv_t *a, const cjq_kv_t *b) {
    uint32_t min_len = a->key_len < b->key_len ? a->key_len : b->key_len;
    if (min_len > 0) {
        int c = memcmp(a->key, b->key, min_len);
        if (c != 0) {
            return c < 0 ? -1 : 1;
        }
    }
    return (a->key_len > b->key_len) - (a->key_len < b->key_len);
}

// Iterative insertion sort (<= 16) + heapsort (> 16) for key indices: zero recursion stack overhead.
static void cjq_sort_key_order(uint32_t *order, uint32_t n, const cjq_kv_t *pairs) {
    for (uint32_t i = 0; i < n; ++i) {
        order[i] = i;
    }
    if (n <= 1) {
        return;
    }
    if (n <= 16) {
        for (uint32_t i = 1; i < n; ++i) {
            uint32_t key_idx = order[i];
            uint32_t j = i;
            while (j > 0 && cjq_kv_key_cmp(&pairs[order[j - 1]], &pairs[key_idx]) > 0) {
                order[j] = order[j - 1];
                j--;
            }
            order[j] = key_idx;
        }
        return;
    }
    // Build max-heap
    for (uint32_t start = n / 2u; start > 0; --start) {
        uint32_t root = start - 1u;
        for (;;) {
            uint32_t child = root * 2u + 1u;
            if (child >= n) {
                break;
            }
            if (child + 1u < n && cjq_kv_key_cmp(&pairs[order[child]], &pairs[order[child + 1u]]) < 0) {
                child++;
            }
            if (cjq_kv_key_cmp(&pairs[order[root]], &pairs[order[child]]) < 0) {
                uint32_t tmp = order[root];
                order[root] = order[child];
                order[child] = tmp;
                root = child;
            } else {
                break;
            }
        }
    }
    // Extract elements
    for (uint32_t end = n - 1u; end > 0; --end) {
        uint32_t tmp = order[0];
        order[0] = order[end];
        order[end] = tmp;
        uint32_t root = 0;
        for (;;) {
            uint32_t child = root * 2u + 1u;
            if (child >= end) {
                break;
            }
            if (child + 1u < end &&
                cjq_kv_key_cmp(&pairs[order[child]], &pairs[order[child + 1u]]) < 0) {
                child++;
            }
            if (cjq_kv_key_cmp(&pairs[order[root]], &pairs[order[child]]) < 0) {
                uint32_t sw = order[root];
                order[root] = order[child];
                order[child] = sw;
                root = child;
            } else {
                break;
            }
        }
    }
}

static bool cjq_val_eq_rec(cjq_val_t a, cjq_val_t b, uint32_t depth, bool *too_deep) {
    if (CJQ_UNLIKELY(depth > CJQ_VAL_MAX_DEPTH)) {
        if (too_deep != nullptr) *too_deep = true;
        return false;
    }
    if (cjq_val_is_num(a) && cjq_val_is_num(b)) {
        if (a.kind == CJQ_INT && b.kind == CJQ_INT) {
            return a.u.i64 == b.u.i64;
        }
        if (a.kind == CJQ_NUM && b.kind == CJQ_NUM) {
            return a.u.num->d == b.u.num->d; // NaN != NaN, -0.0 == 0.0
        }
        if (a.kind == CJQ_INT) {
            return !isnan(b.u.num->d) && cjq_cmp_i64_double(a.u.i64, b.u.num->d) == 0;
        }
        return !isnan(a.u.num->d) && cjq_cmp_i64_double(b.u.i64, a.u.num->d) == 0;
    }
    if (a.kind != b.kind) {
        return false;
    }
    switch (a.kind) {
    case CJQ_NULL:
    case CJQ_FALSE:
    case CJQ_TRUE:
        return true;
    case CJQ_INT:
    case CJQ_NUM:
        return false; // handled above
    case CJQ_STR:
        return a.u.str->len == b.u.str->len &&
               (a.u.str->len == 0 || memcmp(a.u.str->ptr, b.u.str->ptr, a.u.str->len) == 0);
    case CJQ_ARR: {
        const cjq_arr_t *aa = a.u.arr;
        const cjq_arr_t *ba = b.u.arr;
        if (aa == ba) {
            return true;
        }
        if (aa->len != ba->len) {
            return false;
        }
        for (uint32_t i = 0; i < aa->len; ++i) {
            if (!cjq_val_eq_rec(aa->items[i], ba->items[i], depth + 1u, too_deep)) {
                return false;
            }
        }
        return true;
    }
    case CJQ_OBJ: {
        const cjq_obj_t *ao = a.u.obj;
        const cjq_obj_t *bo = b.u.obj;
        if (ao == bo) {
            return true;
        }
        if (ao->len != bo->len) {
            return false;
        }
        for (uint32_t i = 0; i < ao->len; ++i) {
            cjq_val_t bv;
            if (!cjq_obj_get(b, ao->pairs[i].key, ao->pairs[i].key_len, &bv)) {
                return false;
            }
            if (!cjq_val_eq_rec(ao->pairs[i].val, bv, depth + 1u, too_deep)) {
                return false;
            }
        }
        return true;
    }
    }
    return false;
}

bool cjq_val_eq(cjq_val_t a, cjq_val_t b) {
    return cjq_val_eq_rec(a, b, 0, nullptr);
}

bool cjq_val_eq_checked(cjq_val_t a, cjq_val_t b, bool *too_deep) {
    if (too_deep != nullptr) *too_deep = false;
    return cjq_val_eq_rec(a, b, 0, too_deep);
}

CJQ_INLINE int cjq_kind_rank(cjq_kind_t k) {
    switch (k) {
    case CJQ_NULL:
        return 0;
    case CJQ_FALSE:
        return 1;
    case CJQ_TRUE:
        return 2;
    case CJQ_INT:
    case CJQ_NUM:
        return 3;
    case CJQ_STR:
        return 4;
    case CJQ_ARR:
        return 5;
    case CJQ_OBJ:
        return 6;
    }
    return 0;
}

static int cjq_val_cmp_rec(cjq_val_t a, cjq_val_t b, uint32_t depth, bool *too_deep) {
    if (CJQ_UNLIKELY(depth > CJQ_VAL_MAX_DEPTH)) {
        if (too_deep != nullptr) *too_deep = true;
        return 0;
    }
    int ra = cjq_kind_rank(a.kind);
    int rb = cjq_kind_rank(b.kind);
    if (ra != rb) {
        return ra < rb ? -1 : 1;
    }
    switch (ra) {
    case 0:
    case 1:
    case 2:
        return 0;
    case 3:
        if (a.kind == CJQ_INT && b.kind == CJQ_INT) {
            return (a.u.i64 > b.u.i64) - (a.u.i64 < b.u.i64);
        }
        if (a.kind == CJQ_INT) {
            return cjq_cmp_i64_double(a.u.i64, b.u.num->d);
        }
        if (b.kind == CJQ_INT) {
            return -cjq_cmp_i64_double(b.u.i64, a.u.num->d);
        }
        {
            double da = a.u.num->d;
            double db = b.u.num->d;
            bool na = isnan(da);
            bool nb = isnan(db);
            if (na || nb) {
                return (na == nb) ? 0 : (na ? -1 : 1);
            }
            return (da > db) - (da < db);
        }
    case 4: {
        const cjq_str_t *sa = a.u.str;
        const cjq_str_t *sb = b.u.str;
        uint32_t min_len = sa->len < sb->len ? sa->len : sb->len;
        if (min_len > 0) {
            int c = memcmp(sa->ptr, sb->ptr, min_len);
            if (c != 0) {
                return c < 0 ? -1 : 1;
            }
        }
        return (sa->len > sb->len) - (sa->len < sb->len);
    }
    case 5: {
        const cjq_arr_t *aa = a.u.arr;
        const cjq_arr_t *ba = b.u.arr;
        uint32_t min_len = aa->len < ba->len ? aa->len : ba->len;
        for (uint32_t i = 0; i < min_len; ++i) {
            int c = cjq_val_cmp_rec(aa->items[i], ba->items[i], depth + 1u, too_deep);
            if (too_deep != nullptr && *too_deep) return 0;
            if (c != 0) {
                return c;
            }
        }
        return (aa->len > ba->len) - (aa->len < ba->len);
    }
    case 6: {
        const cjq_obj_t *oa = a.u.obj;
        const cjq_obj_t *ob = b.u.obj;
        if (oa->len == 0 && ob->len == 0) {
            return 0;
        }
        if (oa->len == 1 && ob->len == 1) {
            int kr = cjq_kv_key_cmp(&oa->pairs[0], &ob->pairs[0]);
            if (kr != 0) return kr;
            return cjq_val_cmp_rec(oa->pairs[0].val, ob->pairs[0].val, depth + 1u, too_deep);
        }
        uint32_t *ia = oa->len > 0 ? (uint32_t *)malloc((size_t)oa->len * sizeof(uint32_t)) : nullptr;
        uint32_t *ib = ob->len > 0 ? (uint32_t *)malloc((size_t)ob->len * sizeof(uint32_t)) : nullptr;
        if (CJQ_UNLIKELY((oa->len > 0 && ia == nullptr) || (ob->len > 0 && ib == nullptr))) {
            free(ia);
            free(ib);
            return 0;
        }
        if (oa->len > 0) cjq_sort_key_order(ia, oa->len, oa->pairs);
        if (ob->len > 0) cjq_sort_key_order(ib, ob->len, ob->pairs);

        int res = 0;
        uint32_t min_len = oa->len < ob->len ? oa->len : ob->len;
        for (uint32_t i = 0; i < min_len; ++i) {
            res = cjq_kv_key_cmp(&oa->pairs[ia[i]], &ob->pairs[ib[i]]);
            if (res != 0) {
                break;
            }
        }
        if (res == 0 && oa->len != ob->len) {
            res = oa->len < ob->len ? -1 : 1;
        }
        if (res == 0) {
            for (uint32_t i = 0; i < oa->len; ++i) {
                res = cjq_val_cmp_rec(oa->pairs[ia[i]].val, ob->pairs[ib[i]].val, depth + 1u,
                                      too_deep);
                if ((too_deep != nullptr && *too_deep) || res != 0) {
                    break;
                }
            }
        }
        free(ia);
        free(ib);
        return res;
    }
    }
    return 0;
}

int cjq_val_cmp(cjq_val_t a, cjq_val_t b) {
    return cjq_val_cmp_rec(a, b, 0, nullptr);
}

int cjq_val_cmp_checked(cjq_val_t a, cjq_val_t b, bool *too_deep) {
    if (too_deep != nullptr) *too_deep = false;
    return cjq_val_cmp_rec(a, b, 0, too_deep);
}

// ---------------------------------------------------------------------------
// JSON Formatter (compact, pretty, raw, sorted keys, ANSI color)
// ---------------------------------------------------------------------------

static const char CJQ_SPACES[] =
    "                                                                ";
static const char CJQ_TABS[] = "\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t";

static inline bool cjq_fmt_indent(cjq_buf_t *dst, uint32_t depth, const cjq_fmt_opts_t *opts) {
    if (opts->use_tab) {
        size_t rem = depth;
        while (rem > 0) {
            size_t chunk = rem < (sizeof(CJQ_TABS) - 1) ? rem : (sizeof(CJQ_TABS) - 1);
            if (!cjq_buf_append(dst, CJQ_TABS, chunk)) {
                return false;
            }
            rem -= chunk;
        }
        return true;
    }
    size_t rem = (size_t)depth * (size_t)opts->indent;
    while (rem > 0) {
        size_t chunk = rem < (sizeof(CJQ_SPACES) - 1) ? rem : (sizeof(CJQ_SPACES) - 1);
        if (!cjq_buf_append(dst, CJQ_SPACES, chunk)) {
            return false;
        }
        rem -= chunk;
    }
    return true;
}

#define CJQ_CLR_NULL "\x1b[1;30m"
#define CJQ_CLR_BOOL "\x1b[0;39m"
#define CJQ_CLR_NUM "\x1b[0;39m"
#define CJQ_CLR_STR "\x1b[0;32m"
#define CJQ_CLR_KEY "\x1b[1;34m"
#define CJQ_CLR_BRKT "\x1b[1;39m"
#define CJQ_CLR_RST "\x1b[0m"

static inline bool cjq_fmt_punct(cjq_buf_t *dst, const char *s, size_t n, bool color) {
    if (color) {
        return cjq_buf_append(dst, CJQ_CLR_BRKT, sizeof(CJQ_CLR_BRKT) - 1) &&
               cjq_buf_append(dst, s, n) &&
               cjq_buf_append(dst, CJQ_CLR_RST, sizeof(CJQ_CLR_RST) - 1);
    }
    return cjq_buf_append(dst, s, n);
}

static bool cjq_val_fmt_rec(cjq_buf_t *dst, cjq_val_t v, const cjq_fmt_opts_t *opts, uint32_t depth) {
    if (CJQ_UNLIKELY(depth > CJQ_VAL_MAX_DEPTH)) {
        return cjq_buf_append(dst, "<skipped: too deep>", 19);
    }
    bool color = opts->use_color;
    switch (v.kind) {
    case CJQ_NULL:
        if (color) {
            return cjq_buf_append(dst, CJQ_CLR_NULL "null" CJQ_CLR_RST,
                                  (sizeof(CJQ_CLR_NULL) - 1) + 4 + (sizeof(CJQ_CLR_RST) - 1));
        }
        return cjq_buf_append(dst, "null", 4);
    case CJQ_FALSE:
        if (color) {
            return cjq_buf_append(dst, CJQ_CLR_BOOL "false" CJQ_CLR_RST,
                                  (sizeof(CJQ_CLR_BOOL) - 1) + 5 + (sizeof(CJQ_CLR_RST) - 1));
        }
        return cjq_buf_append(dst, "false", 5);
    case CJQ_TRUE:
        if (color) {
            return cjq_buf_append(dst, CJQ_CLR_BOOL "true" CJQ_CLR_RST,
                                  (sizeof(CJQ_CLR_BOOL) - 1) + 4 + (sizeof(CJQ_CLR_RST) - 1));
        }
        return cjq_buf_append(dst, "true", 4);
    case CJQ_INT:
        if (color) {
            return cjq_buf_append(dst, CJQ_CLR_NUM, sizeof(CJQ_CLR_NUM) - 1) &&
                   cjq_buf_append_i64(dst, v.u.i64) &&
                   cjq_buf_append(dst, CJQ_CLR_RST, sizeof(CJQ_CLR_RST) - 1);
        }
        return cjq_buf_append_i64(dst, v.u.i64);
    case CJQ_NUM: {
        bool has_raw = v.u.num->raw != nullptr && v.u.num->raw_len > 0;
        if (color) {
            if (!has_raw && isnan(v.u.num->d)) {
                return cjq_buf_append(dst, CJQ_CLR_NULL "null" CJQ_CLR_RST,
                                      (sizeof(CJQ_CLR_NULL) - 1) + 4 + (sizeof(CJQ_CLR_RST) - 1));
            }
            if (!cjq_buf_append(dst, CJQ_CLR_NUM, sizeof(CJQ_CLR_NUM) - 1)) {
                return false;
            }
            bool ok = has_raw ? cjq_buf_append(dst, v.u.num->raw, v.u.num->raw_len)
                              : cjq_buf_append_double(dst, v.u.num->d);
            return ok && cjq_buf_append(dst, CJQ_CLR_RST, sizeof(CJQ_CLR_RST) - 1);
        }
        return has_raw ? cjq_buf_append(dst, v.u.num->raw, v.u.num->raw_len)
                       : cjq_buf_append_double(dst, v.u.num->d);
    }
    case CJQ_STR:
        if (depth == 0 && opts->raw_output) {
            return cjq_buf_append(dst, v.u.str->ptr, v.u.str->len);
        }
        if (color) {
            return cjq_buf_append(dst, CJQ_CLR_STR, sizeof(CJQ_CLR_STR) - 1) &&
                   cjq_buf_append_json_str(dst, v.u.str->ptr, v.u.str->len) &&
                   cjq_buf_append(dst, CJQ_CLR_RST, sizeof(CJQ_CLR_RST) - 1);
        }
        return cjq_buf_append_json_str(dst, v.u.str->ptr, v.u.str->len);
    case CJQ_ARR: {
        const cjq_arr_t *ar = v.u.arr;
        if (ar->len == 0) {
            return cjq_fmt_punct(dst, "[]", 2, color);
        }
        if (!cjq_fmt_punct(dst, "[", 1, color)) {
            return false;
        }
        if (opts->compact) {
            for (uint32_t i = 0; i < ar->len; ++i) {
                if (i > 0 && !cjq_fmt_punct(dst, ",", 1, color)) {
                    return false;
                }
                if (!cjq_val_fmt_rec(dst, ar->items[i], opts, depth + 1u)) {
                    return false;
                }
            }
            return cjq_fmt_punct(dst, "]", 1, color);
        }
        if (!cjq_buf_append_ch(dst, '\n')) {
            return false;
        }
        size_t ind_n = (size_t)(depth + 1u) * (size_t)opts->indent;
        if (!color && !opts->use_tab && ind_n <= sizeof(CJQ_SPACES) - 1) {
            if (ar->len >= 64u) {
                size_t est = 0;
                if (!ckd_mul(&est, (size_t)ar->len, ind_n + 14u) && est <= 64ULL * 1024ULL * 1024ULL) {
                    (void)cjq_buf_ensure_inline(dst, est);
                }
            }
            const cjq_val_t *items = ar->items;
            uint32_t n = ar->len;
            for (uint32_t i = 0; i < n; ++i) {
                cjq_val_t ev = items[i];
                if (CJQ_LIKELY(ev.kind == CJQ_STR)) {
                    const char *sp = ev.u.str->ptr;
                    uint32_t sl = ev.u.str->len;
                    bool plain_str = (sl == 0);
                    if (!plain_str && sp != nullptr) {
                        const char *hit = cjq_simd_scan_str_esc(sp, sp + sl);
                        plain_str = (hit == sp + sl);
                    }
                    if (CJQ_LIKELY(plain_str)) {
                        if (CJQ_UNLIKELY(!cjq_buf_ensure_inline(dst, ind_n + (size_t)sl + 4u))) {
                            return false;
                        }
                        char *w = dst->data + dst->len;
                        if (ind_n > 0) {
                            memcpy(w, CJQ_SPACES, ind_n);
                            w += ind_n;
                        }
                        *w++ = '"';
                        if (sl > 0) {
                            memcpy(w, sp, sl);
                            w += sl;
                        }
                        *w++ = '"';
                        if (i + 1u < n) {
                            *w++ = ',';
                        }
                        *w++ = '\n';
                        dst->len = (size_t)(w - dst->data);
                        continue;
                    }
                }
                if (CJQ_UNLIKELY(!cjq_buf_ensure_inline(dst, ind_n + 4u))) {
                    return false;
                }
                if (ind_n > 0) {
                    memcpy(dst->data + dst->len, CJQ_SPACES, ind_n);
                    dst->len += ind_n;
                }
                if (!cjq_val_fmt_rec(dst, ev, opts, depth + 1u)) {
                    return false;
                }
                if (CJQ_UNLIKELY(!cjq_buf_ensure_inline(dst, 2u))) {
                    return false;
                }
                if (i + 1u < n) {
                    dst->data[dst->len++] = ',';
                }
                dst->data[dst->len++] = '\n';
            }
            return cjq_fmt_indent(dst, depth, opts) && cjq_buf_append_ch(dst, ']');
        }
        for (uint32_t i = 0; i < ar->len; ++i) {
            if (!cjq_fmt_indent(dst, depth + 1u, opts) ||
                !cjq_val_fmt_rec(dst, ar->items[i], opts, depth + 1u)) {
                return false;
            }
            if (i + 1u < ar->len && !cjq_fmt_punct(dst, ",", 1, color)) {
                return false;
            }
            if (!cjq_buf_append_ch(dst, '\n')) {
                return false;
            }
        }
        return cjq_fmt_indent(dst, depth, opts) && cjq_fmt_punct(dst, "]", 1, color);
    }
    case CJQ_OBJ: {
        const cjq_obj_t *o = v.u.obj;
        if (o->len == 0) {
            return cjq_fmt_punct(dst, "{}", 2, color);
        }
        uint32_t stack_ord[16];
        uint32_t *ord = nullptr;
        if (opts->sort_keys && o->len > 1u) {
            ord = o->len <= 16u ? stack_ord
                                : (uint32_t *)malloc((size_t)o->len * sizeof(uint32_t));
            if (CJQ_UNLIKELY(ord == nullptr)) {
                return false;
            }
            cjq_sort_key_order(ord, o->len, o->pairs);
        }

        bool ok = cjq_fmt_punct(dst, "{", 1, color);
        if (ok && !opts->compact) {
            ok = cjq_buf_append_ch(dst, '\n');
        }
        for (uint32_t i = 0; ok && i < o->len; ++i) {
            uint32_t idx = (ord != nullptr) ? ord[i] : i;
            const cjq_kv_t *kv = &o->pairs[idx];
            if (opts->compact) {
                if (i > 0) {
                    ok = cjq_fmt_punct(dst, ",", 1, color);
                }
            } else {
                ok = cjq_fmt_indent(dst, depth + 1u, opts);
            }
            if (ok) {
                if (color) {
                    ok = cjq_buf_append(dst, CJQ_CLR_KEY, sizeof(CJQ_CLR_KEY) - 1) &&
                         cjq_buf_append_json_str(dst, kv->key, kv->key_len) &&
                         cjq_buf_append(dst, CJQ_CLR_RST, sizeof(CJQ_CLR_RST) - 1);
                } else {
                    ok = cjq_buf_append_json_str(dst, kv->key, kv->key_len);
                }
            }
            if (ok) {
                ok = cjq_fmt_punct(dst, ":", 1, color);
            }
            if (ok && !opts->compact) {
                ok = cjq_buf_append_ch(dst, ' ');
            }
            if (ok) {
                ok = cjq_val_fmt_rec(dst, kv->val, opts, depth + 1u);
            }
            if (ok && !opts->compact) {
                if (i + 1u < o->len) {
                    ok = cjq_fmt_punct(dst, ",", 1, color);
                }
                if (ok) {
                    ok = cjq_buf_append_ch(dst, '\n');
                }
            }
        }
        if (ok) {
            if (!opts->compact) {
                ok = cjq_fmt_indent(dst, depth, opts);
            }
            if (ok) {
                ok = cjq_fmt_punct(dst, "}", 1, color);
            }
        }
        if (ord != nullptr && ord != stack_ord) {
            free(ord);
        }
        return ok;
    }
    }
    return false;
}

static bool cjq_val_fmt_compact_plain(cjq_buf_t *dst, cjq_val_t v, uint32_t depth) {
    if (CJQ_UNLIKELY(depth > CJQ_VAL_MAX_DEPTH)) {
        return cjq_buf_append(dst, "<skipped: too deep>", 19);
    }
    switch (v.kind) {
    case CJQ_NULL:
        return cjq_buf_append(dst, "null", 4);
    case CJQ_FALSE:
        return cjq_buf_append(dst, "false", 5);
    case CJQ_TRUE:
        return cjq_buf_append(dst, "true", 4);
    case CJQ_INT:
        return cjq_buf_append_i64(dst, v.u.i64);
    case CJQ_NUM:
        if (v.u.num->raw != nullptr && v.u.num->raw_len > 0) {
            return cjq_buf_append(dst, v.u.num->raw, v.u.num->raw_len);
        }
        return cjq_buf_append_double(dst, v.u.num->d);
    case CJQ_STR:
        return cjq_buf_append_json_str(dst, v.u.str->ptr, v.u.str->len);
    case CJQ_ARR: {
        const cjq_arr_t *ar = v.u.arr;
        if (ar->len == 0) {
            return cjq_buf_append(dst, "[]", 2);
        }
        if (CJQ_UNLIKELY(!cjq_buf_append_ch(dst, '['))) {
            return false;
        }
        for (uint32_t i = 0; i < ar->len; ++i) {
            if (i > 0 && CJQ_UNLIKELY(!cjq_buf_append_ch(dst, ','))) {
                return false;
            }
            if (CJQ_UNLIKELY(!cjq_val_fmt_compact_plain(dst, ar->items[i], depth + 1u))) {
                return false;
            }
        }
        return cjq_buf_append_ch(dst, ']');
    }
    case CJQ_OBJ: {
        const cjq_obj_t *o = v.u.obj;
        if (o->len == 0) {
            return cjq_buf_append(dst, "{}", 2);
        }
        if (CJQ_UNLIKELY(!cjq_buf_append_ch(dst, '{'))) {
            return false;
        }
        for (uint32_t i = 0; i < o->len; ++i) {
            if (i > 0 && CJQ_UNLIKELY(!cjq_buf_append_ch(dst, ','))) {
                return false;
            }
            const cjq_kv_t *kv = &o->pairs[i];
            if (CJQ_UNLIKELY(!cjq_buf_append_json_str(dst, kv->key, kv->key_len) ||
                             !cjq_buf_append_ch(dst, ':') ||
                             !cjq_val_fmt_compact_plain(dst, kv->val, depth + 1u))) {
                return false;
            }
        }
        return cjq_buf_append_ch(dst, '}');
    }
    }
    return false;
}

CJQ_NOINLINE bool cjq_val_fmt(cjq_buf_t *dst, cjq_val_t v, const cjq_fmt_opts_t *opts) {
    static const cjq_fmt_opts_t default_opts = {
        .compact = false,
        .raw_output = false,
        .sort_keys = false,
        .use_color = false,
        .use_tab = false,
        .indent = 2,
    };
    const cjq_fmt_opts_t *o = opts != nullptr ? opts : &default_opts;
    if (CJQ_LIKELY(o->compact && !o->use_color && !o->sort_keys)) {
        if (o->raw_output && v.kind == CJQ_STR) {
            return cjq_buf_append(dst, v.u.str->ptr, v.u.str->len);
        }
        return cjq_val_fmt_compact_plain(dst, v, 0);
    }
    return cjq_val_fmt_rec(dst, v, o, 0);
}
