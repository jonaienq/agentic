#include "cuniq.h"

#include <stdlib.h>
#include <string.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__x86_64__) && (defined(__AVX2__) || defined(__SSE2__))
#include <immintrin.h>
#endif

static const uint64_t k_wy0 = 0xa0761d6478bd642fULL;
static const uint64_t k_wy1 = 0xe7037ed1a0b428dbULL;
static const uint64_t k_wy2 = 0x8ebc6af09c88c6e3ULL;
static const uint64_t k_wy3 = 0x589965cc75374cc3ULL;

AG_INLINE uint64_t wy_mix(uint64_t a, uint64_t b) {
#if defined(__SIZEOF_INT128__)
    __extension__ typedef unsigned __int128 cuniq_u128_t;
    cuniq_u128_t r = (cuniq_u128_t)a * (cuniq_u128_t)b;
    return (uint64_t)r ^ (uint64_t)(r >> 64);
#else
    uint64_t a0 = a & 0xffffffffULL;
    uint64_t a1 = a >> 32;
    uint64_t b0 = b & 0xffffffffULL;
    uint64_t b1 = b >> 32;
    uint64_t p00 = a0 * b0;
    uint64_t p01 = a0 * b1;
    uint64_t p10 = a1 * b0;
    uint64_t p11 = a1 * b1;
    uint64_t mid = (p00 >> 32) + (p01 & 0xffffffffULL) + (p10 & 0xffffffffULL);
    uint64_t lo = (p00 & 0xffffffffULL) | (mid << 32);
    uint64_t hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
    return lo ^ hi;
#endif
}

AG_INLINE uint64_t rd8(const unsigned char *p) {
    uint64_t v = 0;
    memcpy(&v, p, 8);
    return v;
}

AG_INLINE uint64_t rd4(const unsigned char *p) {
    uint32_t v = 0;
    memcpy(&v, p, 4);
    return (uint64_t)v;
}

AG_INLINE uint8_t ascii_lower_u8(uint8_t c) {
    return (uint8_t)(c + ((uint8_t)((uint8_t)(c - (uint8_t)'A') <= 25u) << 5));
}

// Branchless 8-byte SWAR ASCII lowercaser ('A'..'Z' -> 'a'..'z', all other bytes unchanged).
AG_INLINE uint64_t swar_lower8(uint64_t w) {
    uint64_t lo = w & 0x7f7f7f7f7f7f7f7fULL;
    uint64_t ge_a = (lo + 0x3f3f3f3f3f3f3f3fULL) & 0x8080808080808080ULL;
    uint64_t gt_z = (lo + 0x2525252525252525ULL) & 0x8080808080808080ULL;
    uint64_t upper_hi = (~w) & ge_a & (~gt_z) & 0x8080808080808080ULL;
    return w | (upper_hi >> 2);
}

AG_INLINE uint64_t rd8_lower(const unsigned char *p) {
    return swar_lower8(rd8(p));
}

AG_INLINE uint64_t rd4_lower(const unsigned char *p) {
    return swar_lower8(rd4(p));
}

uint64_t cuniq_hash_bytes(const char *data, size_t len) {
    const unsigned char *p = (const unsigned char *)data;
    uint64_t seed = k_wy0 ^ wy_mix(k_wy0, k_wy1);
    uint64_t a = 0;
    uint64_t b = 0;

    if (AG_LIKELY(len <= 16u)) {
        if (len >= 4u) {
            size_t shift = (len >> 3) << 2;
            a = (rd4(p) << 32) | rd4(p + shift);
            b = (rd4(p + len - 4u) << 32) | rd4(p + len - 4u - shift);
        } else if (len > 0u) {
            a = ((uint64_t)p[0] << 16) | ((uint64_t)p[len >> 1] << 8) | (uint64_t)p[len - 1u];
            b = 0;
        }
    } else {
        size_t rem = len;
        if (rem > 48u) {
            uint64_t see1 = seed;
            uint64_t see2 = seed;
            do {
                seed = wy_mix(rd8(p) ^ k_wy1, rd8(p + 8) ^ seed);
                see1 = wy_mix(rd8(p + 16) ^ k_wy2, rd8(p + 24) ^ see1);
                see2 = wy_mix(rd8(p + 32) ^ k_wy3, rd8(p + 40) ^ see2);
                p += 48;
                rem -= 48;
            } while (rem > 48u);
            seed ^= see1 ^ see2;
        }
        while (rem > 16u) {
            seed = wy_mix(rd8(p) ^ k_wy1, rd8(p + 8) ^ seed);
            p += 16;
            rem -= 16;
        }
        a = rd8(p + rem - 16u);
        b = rd8(p + rem - 8u);
    }

    return wy_mix(k_wy1 ^ (uint64_t)len, wy_mix(a ^ k_wy1, b ^ seed));
}

uint64_t cuniq_hash_bytes_icase(const char *data, size_t len) {
    const unsigned char *p = (const unsigned char *)data;
    uint64_t seed = k_wy0 ^ wy_mix(k_wy0, k_wy1);
    uint64_t a = 0;
    uint64_t b = 0;

    if (AG_LIKELY(len <= 16u)) {
        if (len >= 4u) {
            size_t shift = (len >> 3) << 2;
            a = (rd4_lower(p) << 32) | rd4_lower(p + shift);
            b = (rd4_lower(p + len - 4u) << 32) | rd4_lower(p + len - 4u - shift);
        } else if (len > 0u) {
            a = ((uint64_t)ascii_lower_u8(p[0]) << 16) |
                ((uint64_t)ascii_lower_u8(p[len >> 1]) << 8) |
                (uint64_t)ascii_lower_u8(p[len - 1u]);
            b = 0;
        }
    } else {
        size_t rem = len;
        if (rem > 48u) {
            uint64_t see1 = seed;
            uint64_t see2 = seed;
            do {
                seed = wy_mix(rd8_lower(p) ^ k_wy1, rd8_lower(p + 8) ^ seed);
                see1 = wy_mix(rd8_lower(p + 16) ^ k_wy2, rd8_lower(p + 24) ^ see1);
                see2 = wy_mix(rd8_lower(p + 32) ^ k_wy3, rd8_lower(p + 40) ^ see2);
                p += 48;
                rem -= 48;
            } while (rem > 48u);
            seed ^= see1 ^ see2;
        }
        while (rem > 16u) {
            seed = wy_mix(rd8_lower(p) ^ k_wy1, rd8_lower(p + 8) ^ seed);
            p += 16;
            rem -= 16;
        }
        a = rd8_lower(p + rem - 16u);
        b = rd8_lower(p + rem - 8u);
    }

    return wy_mix(k_wy1 ^ (uint64_t)len, wy_mix(a ^ k_wy1, b ^ seed));
}

bool cuniq_eq_icase(const char *a, const char *b, size_t len) {
    const unsigned char *pa = (const unsigned char *)a;
    const unsigned char *pb = (const unsigned char *)b;
    size_t i = 0;

#if defined(__aarch64__)
    if (len >= 16u) {
        uint8x16_t vA = vdupq_n_u8((uint8_t)'A');
        uint8x16_t v25 = vdupq_n_u8(25u);
        uint8x16_t v20 = vdupq_n_u8(0x20u);
        for (; i + 16u <= len; i += 16u) {
            uint8x16_t va = vld1q_u8(pa + i);
            uint8x16_t vb = vld1q_u8(pb + i);
            uint8x16_t diff = veorq_u8(va, vb);
            if (vmaxvq_u8(diff) == 0u) {
                continue;
            }
            uint8x16_t ma = vcleq_u8(vsubq_u8(va, vA), v25);
            uint8x16_t mb = vcleq_u8(vsubq_u8(vb, vA), v25);
            uint8x16_t la = vorrq_u8(va, vandq_u8(ma, v20));
            uint8x16_t lb = vorrq_u8(vb, vandq_u8(mb, v20));
            if (vminvq_u8(vceqq_u8(la, lb)) != 0xffu) {
                return false;
            }
        }
    }
#elif defined(__x86_64__) && defined(__AVX2__)
    if (len >= 32u) {
        __m256i v63 = _mm256_set1_epi8(63);
        __m256i vm102 = _mm256_set1_epi8(-102);
        __m256i v20 = _mm256_set1_epi8(0x20);
        for (; i + 32u <= len; i += 32u) {
            __m256i va = _mm256_loadu_si256((const __m256i *)(const void *)(pa + i));
            __m256i vb = _mm256_loadu_si256((const __m256i *)(const void *)(pb + i));
            if (_mm256_movemask_epi8(_mm256_cmpeq_epi8(va, vb)) == -1) {
                continue;
            }
            __m256i ma = _mm256_cmpgt_epi8(vm102, _mm256_add_epi8(va, v63));
            __m256i mb = _mm256_cmpgt_epi8(vm102, _mm256_add_epi8(vb, v63));
            __m256i la = _mm256_or_si256(va, _mm256_and_si256(ma, v20));
            __m256i lb = _mm256_or_si256(vb, _mm256_and_si256(mb, v20));
            if (_mm256_movemask_epi8(_mm256_cmpeq_epi8(la, lb)) != -1) {
                return false;
            }
        }
    }
#elif defined(__x86_64__) && defined(__SSE2__)
    if (len >= 16u) {
        __m128i v63 = _mm_set1_epi8(63);
        __m128i vm102 = _mm_set1_epi8(-102);
        __m128i v20 = _mm_set1_epi8(0x20);
        for (; i + 16u <= len; i += 16u) {
            __m128i va = _mm_loadu_si128((const __m128i *)(const void *)(pa + i));
            __m128i vb = _mm_loadu_si128((const __m128i *)(const void *)(pb + i));
            if (_mm_movemask_epi8(_mm_cmpeq_epi8(va, vb)) == 0xffff) {
                continue;
            }
            __m128i ma = _mm_cmpgt_epi8(vm102, _mm_add_epi8(va, v63));
            __m128i mb = _mm_cmpgt_epi8(vm102, _mm_add_epi8(vb, v63));
            __m128i la = _mm_or_si128(va, _mm_and_si128(ma, v20));
            __m128i lb = _mm_or_si128(vb, _mm_and_si128(mb, v20));
            if (_mm_movemask_epi8(_mm_cmpeq_epi8(la, lb)) != 0xffff) {
                return false;
            }
        }
    }
#endif

    for (; i + 8u <= len; i += 8u) {
        uint64_t wa = rd8(pa + i);
        uint64_t wb = rd8(pb + i);
        if (wa != wb && swar_lower8(wa) != swar_lower8(wb)) {
            return false;
        }
    }

    for (; i < len; ++i) {
        if (pa[i] != pb[i] && ascii_lower_u8(pa[i]) != ascii_lower_u8(pb[i])) {
            return false;
        }
    }
    return true;
}

const char *cuniq_find_delim(const char *buf, const char *end, uint8_t delim) {
    const char *p = buf;
#if defined(__aarch64__)
    uint8x16_t vdelim = vdupq_n_u8(delim);
    while ((size_t)(end - p) >= 16u) {
        uint8x16_t v = vld1q_u8((const uint8_t *)p);
        uint8x16_t eq = vceqq_u8(v, vdelim);
        uint8x8_t nib = vshrn_n_u16(vreinterpretq_u16_u8(eq), 4);
        uint64_t mask = vget_lane_u64(vreinterpret_u64_u8(nib), 0);
        if (mask != 0u) {
            return p + ((size_t)__builtin_ctzll(mask) >> 2);
        }
        p += 16;
    }
#elif defined(__x86_64__) && defined(__AVX2__)
    __m256i vdelim = _mm256_set1_epi8((char)delim);
    while ((size_t)(end - p) >= 32u) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(const void *)p);
        int mask = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, vdelim));
        if (mask != 0) {
            return p + (size_t)__builtin_ctz((unsigned)mask);
        }
        p += 32;
    }
#elif defined(__x86_64__) && defined(__SSE2__)
    __m128i vdelim = _mm_set1_epi8((char)delim);
    while ((size_t)(end - p) >= 16u) {
        __m128i v = _mm_loadu_si128((const __m128i *)(const void *)p);
        int mask = _mm_movemask_epi8(_mm_cmpeq_epi8(v, vdelim));
        if (mask != 0) {
            return p + (size_t)__builtin_ctz((unsigned)mask);
        }
        p += 16;
    }
#endif
    size_t rem = (size_t)(end - p);
    if (rem == 0u) {
        return nullptr;
    }
    return ag_simd_memchr(p, delim, rem);
}

void cuniq_extract_key(const cuniq_cfg_t *cfg, const char *line, size_t len, const char **key_out,
                       size_t *klen_out) {
    size_t off = 0;
    if (cfg->skip_fields > 0u) {
        for (size_t f = 0; f < cfg->skip_fields && off < len; ++f) {
            while (off < len && (line[off] == ' ' || line[off] == '\t')) {
                off++;
            }
            while (off < len && line[off] != ' ' && line[off] != '\t') {
                off++;
            }
        }
    }
    if (cfg->skip_chars > 0u) {
        if (cfg->skip_chars >= len - off) {
            off = len;
        } else {
            off += cfg->skip_chars;
        }
    }
    size_t rem = len - off;
    if (cfg->has_check_chars && rem > cfg->check_chars) {
        rem = cfg->check_chars;
    }
    *key_out = line + off;
    *klen_out = rem;
}

static size_t next_pow2(size_t n) {
    if (n <= 64u) {
        return 64u;
    }
    size_t p = 64u;
    while (p < n) {
        size_t doubled = 0;
        if (ckd_mul(&doubled, p, 2u)) {
            return 0;
        }
        p = doubled;
    }
    return p;
}

bool cuniq_table_init(cuniq_table_t *t, size_t initial_cap, bool ignore_case, bool copy_lines,
                      bool track_all_dups) {
    memset(t, 0, sizeof(*t));
    size_t scap = next_pow2(initial_cap);
    if (scap == 0u) {
        return false;
    }
    size_t slot_bytes = 0;
    if (ckd_mul(&slot_bytes, scap, sizeof(cuniq_slot_t))) {
        return false;
    }
    t->slots = (cuniq_slot_t *)malloc(slot_bytes);
    if (t->slots == nullptr) {
        return false;
    }
    for (size_t i = 0; i < scap; ++i) {
        t->slots[i].entry_idx = CUNIQ_EMPTY_SLOT;
        t->slots[i].tag = 0;
    }

    size_t ecap = scap / 2u;
    if (ecap < 64u) {
        ecap = 64u;
    }
    size_t entry_bytes = 0;
    if (ckd_mul(&entry_bytes, ecap, sizeof(cuniq_entry_t))) {
        free(t->slots);
        t->slots = nullptr;
        return false;
    }
    t->entries = (cuniq_entry_t *)malloc(entry_bytes);
    if (t->entries == nullptr) {
        free(t->slots);
        t->slots = nullptr;
        return false;
    }

    t->slot_cap = scap;
    t->entry_cap = ecap;
    t->entry_len = 0;
    t->ignore_case = ignore_case;
    t->copy_lines = copy_lines;
    t->track_all_dups = track_all_dups;
    ag_arena_init(&t->arena, 1024u * 1024u);
    return true;
}

void cuniq_table_destroy(cuniq_table_t *t) {
    free(t->slots);
    free(t->entries);
    free(t->occs);
    ag_arena_destroy(&t->arena);
    memset(t, 0, sizeof(*t));
}

static bool table_rehash(cuniq_table_t *t, size_t new_cap) {
    size_t bytes = 0;
    if (ckd_mul(&bytes, new_cap, sizeof(cuniq_slot_t))) {
        return false;
    }
    cuniq_slot_t *ns = (cuniq_slot_t *)malloc(bytes);
    if (ns == nullptr) {
        return false;
    }
    for (size_t i = 0; i < new_cap; ++i) {
        ns[i].entry_idx = CUNIQ_EMPTY_SLOT;
        ns[i].tag = 0;
    }

    size_t mask = new_cap - 1u;
    for (size_t i = 0; i < t->entry_len; ++i) {
        uint64_t h = t->entries[i].hash;
        uint32_t tag = (uint32_t)(h >> 32);
        size_t pos = (size_t)(h & (uint64_t)mask);
        while (ns[pos].entry_idx != CUNIQ_EMPTY_SLOT) {
            pos = (pos + 1u) & mask;
        }
        ns[pos].entry_idx = (uint32_t)i;
        ns[pos].tag = tag;
    }

    free(t->slots);
    t->slots = ns;
    t->slot_cap = new_cap;
    return true;
}

static bool table_append_occ(cuniq_table_t *t, cuniq_entry_t *e, const char *stored_line,
                             size_t line_len) {
    if (t->occ_len >= (size_t)(UINT32_MAX - 1u)) {
        return false;
    }
    if (t->occ_len == t->occ_cap) {
        size_t ncap = (t->occ_cap == 0u) ? 256u : 0u;
        if (ncap == 0u && ckd_mul(&ncap, t->occ_cap, 2u)) {
            return false;
        }
        size_t bytes = 0;
        if (ckd_mul(&bytes, ncap, sizeof(cuniq_occ_t))) {
            return false;
        }
        cuniq_occ_t *no = (cuniq_occ_t *)realloc(t->occs, bytes);
        if (no == nullptr) {
            return false;
        }
        t->occs = no;
        t->occ_cap = ncap;
    }
    uint32_t oid = (uint32_t)t->occ_len++;
    t->occs[oid].line = stored_line;
    t->occs[oid].line_len = line_len;
    t->occs[oid].next = CUNIQ_EMPTY_SLOT;
    if (e->occ_head == CUNIQ_EMPTY_SLOT) {
        e->occ_head = oid;
        e->occ_tail = oid;
    } else {
        t->occs[e->occ_tail].next = oid;
        e->occ_tail = oid;
    }
    return true;
}

static const char *table_store_line(cuniq_table_t *t, const char *line, size_t line_len) {
    if (!t->copy_lines) {
        return line;
    }
    if (line_len == 0u) {
        return "";
    }
    char *dst = (char *)ag_arena_alloc_aligned(&t->arena, line_len, 1u);
    if (AG_UNLIKELY(dst == nullptr)) {
        return nullptr;
    }
    memcpy(dst, line, line_len);
    return dst;
}

bool cuniq_table_insert(cuniq_table_t *t, const char *line, size_t line_len, size_t key_off,
                        size_t key_len, bool *is_new_out) {
    const char *key = line + key_off;
    uint64_t h = t->ignore_case ? cuniq_hash_bytes_icase(key, key_len)
                                : cuniq_hash_bytes(key, key_len);
    uint32_t tag = (uint32_t)(h >> 32);

    // Keep load factor <= 60%
    if (AG_UNLIKELY((t->entry_len + 1u) * 10u >= t->slot_cap * 6u)) {
        size_t ncap = 0;
        if (ckd_mul(&ncap, t->slot_cap, 2u) || !table_rehash(t, ncap)) {
            return false;
        }
    }

    size_t mask = t->slot_cap - 1u;
    size_t pos = (size_t)(h & (uint64_t)mask);

    for (;;) {
        cuniq_slot_t slot = t->slots[pos];
        if (slot.entry_idx == CUNIQ_EMPTY_SLOT) {
            break;
        }
        if (slot.tag == tag) {
            cuniq_entry_t *e = &t->entries[slot.entry_idx];
            if (e->key_len == key_len) {
                const char *ekey = e->line + e->key_off;
                bool eq = t->ignore_case
                              ? cuniq_eq_icase(ekey, key, key_len)
                              : (key_len == 0u || memcmp(ekey, key, key_len) == 0);
                if (eq) {
                    e->count++;
                    if (t->track_all_dups) {
                        const char *stored = table_store_line(t, line, line_len);
                        if (stored == nullptr) {
                            return false;
                        }
                        if (!table_append_occ(t, e, stored, line_len)) {
                            return false;
                        }
                    }
                    if (is_new_out != nullptr) {
                        *is_new_out = false;
                    }
                    return true;
                }
            }
        }
        pos = (pos + 1u) & mask;
    }

    if (AG_UNLIKELY(t->entry_len >= (size_t)(UINT32_MAX - 1u))) {
        return false;
    }
    if (AG_UNLIKELY(t->entry_len == t->entry_cap)) {
        size_t ncap = 0;
        size_t bytes = 0;
        if (ckd_mul(&ncap, t->entry_cap, 2u) || ckd_mul(&bytes, ncap, sizeof(cuniq_entry_t))) {
            return false;
        }
        cuniq_entry_t *ne = (cuniq_entry_t *)realloc(t->entries, bytes);
        if (ne == nullptr) {
            return false;
        }
        t->entries = ne;
        t->entry_cap = ncap;
    }

    const char *stored = table_store_line(t, line, line_len);
    if (AG_UNLIKELY(stored == nullptr)) {
        return false;
    }

    uint32_t idx = (uint32_t)t->entry_len++;
    cuniq_entry_t *e = &t->entries[idx];
    e->hash = h;
    e->count = 1u;
    e->line = stored;
    e->line_len = line_len;
    e->key_off = key_off;
    e->key_len = key_len;
    e->occ_head = CUNIQ_EMPTY_SLOT;
    e->occ_tail = CUNIQ_EMPTY_SLOT;

    if (t->track_all_dups) {
        if (!table_append_occ(t, e, stored, line_len)) {
            t->entry_len--;
            return false;
        }
    }

    t->slots[pos].entry_idx = idx;
    t->slots[pos].tag = tag;

    if (is_new_out != nullptr) {
        *is_new_out = true;
    }
    return true;
}

AG_INLINE bool entry_better(const cuniq_entry_t *entries, uint32_t a, uint32_t b) {
    uint64_t ca = entries[a].count;
    uint64_t cb = entries[b].count;
    if (ca != cb) {
        return ca > cb;
    }
    return a < b;
}

static void heap_sift_up(const cuniq_entry_t *entries, uint32_t *heap, size_t pos) {
    while (pos > 0u) {
        size_t parent = (pos - 1u) >> 1;
        // Min-heap by rank: worse element rises to root (parent better than child => swap)
        if (entry_better(entries, heap[parent], heap[pos])) {
            uint32_t tmp = heap[parent];
            heap[parent] = heap[pos];
            heap[pos] = tmp;
            pos = parent;
        } else {
            break;
        }
    }
}

static void heap_sift_down(const cuniq_entry_t *entries, uint32_t *heap, size_t hsize, size_t pos) {
    for (;;) {
        size_t left = (pos << 1) + 1u;
        if (left >= hsize) {
            break;
        }
        size_t right = left + 1u;
        size_t worst = left;
        if (right < hsize && entry_better(entries, heap[left], heap[right])) {
            worst = right;
        }
        if (entry_better(entries, heap[pos], heap[worst])) {
            uint32_t tmp = heap[pos];
            heap[pos] = heap[worst];
            heap[worst] = tmp;
            pos = worst;
        } else {
            break;
        }
    }
}

bool cuniq_table_top_n(const cuniq_table_t *t, uint64_t top_n, bool only_repeated, bool only_unique,
                       uint32_t **indices_out, size_t *count_out) {
    *indices_out = nullptr;
    *count_out = 0;

    if (top_n == 0u || t->entry_len == 0u || (only_repeated && only_unique)) {
        return true;
    }

    size_t cap = (top_n < (uint64_t)t->entry_len) ? (size_t)top_n : t->entry_len;
    size_t bytes = 0;
    if (ckd_mul(&bytes, cap, sizeof(uint32_t))) {
        return false;
    }
    uint32_t *heap = (uint32_t *)malloc(bytes);
    if (heap == nullptr) {
        return false;
    }

    size_t hsize = 0;
    const cuniq_entry_t *entries = t->entries;
    for (size_t i = 0; i < t->entry_len; ++i) {
        uint64_t cnt = entries[i].count;
        if (only_repeated && cnt <= 1u) {
            continue;
        }
        if (only_unique && cnt != 1u) {
            continue;
        }
        uint32_t idx = (uint32_t)i;
        if (hsize < cap) {
            heap[hsize] = idx;
            heap_sift_up(entries, heap, hsize);
            hsize++;
        } else if (entry_better(entries, idx, heap[0])) {
            heap[0] = idx;
            heap_sift_down(entries, heap, hsize, 0u);
        }
    }

    if (hsize == 0u) {
        free(heap);
        return true;
    }

    // In-place heap sort: pop worst elements to the end -> [0..hsize-1] becomes best-to-worst
    for (size_t rem = hsize; rem > 1u; --rem) {
        uint32_t worst = heap[0];
        heap[0] = heap[rem - 1u];
        heap[rem - 1u] = worst;
        heap_sift_down(entries, heap, rem - 1u, 0u);
    }

    *indices_out = heap;
    *count_out = hsize;
    return true;
}
