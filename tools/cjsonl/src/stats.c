#include "cjsonl.h"

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/random.h>
#elif !defined(__APPLE__) && !defined(__FreeBSD__) && !defined(__OpenBSD__) && !defined(__NetBSD__)
#include <fcntl.h>
#endif

_Atomic uint64_t g_cjsonl_hash_seed = 0x9e3779b97f4a7c15ULL;

__attribute__((constructor)) static void cjsonl_init_hash_seed(void) {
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
    atomic_store_explicit(&g_cjsonl_hash_seed, seed, memory_order_relaxed);
}

#if defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__x86_64__)
#include <immintrin.h>
#endif

#if defined(__x86_64__)
#if defined(__AVX2__)
#define CJSONL_HT_STATIC_AVX2 1
#define CJSONL_HT_TARGET_AVX2
#else
#define CJSONL_HT_DISPATCH 1
#define CJSONL_HT_TARGET_AVX2 __attribute__((target("avx2,popcnt"), noinline))

enum : uint32_t {
    CJSONL_HT_X86_INIT = 1u << 0,
    CJSONL_HT_X86_AVX2 = 1u << 1,
};

static _Atomic uint32_t g_cjsonl_ht_x86_caps = 0;

static inline void cjsonl_ht_cpuid(uint32_t leaf, uint32_t subleaf, uint32_t *eax, uint32_t *ebx,
                                   uint32_t *ecx, uint32_t *edx) {
    __asm__ volatile("cpuid"
                     : "=a"(*eax), "=b"(*ebx), "=c"(*ecx), "=d"(*edx)
                     : "a"(leaf), "c"(subleaf));
}

static inline uint64_t cjsonl_ht_xgetbv0(void) {
    uint32_t eax = 0;
    uint32_t edx = 0;
    __asm__ volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0u));
    return ((uint64_t)edx << 32) | eax;
}

static uint32_t cjsonl_ht_x86_caps(void) {
    uint32_t c = atomic_load_explicit(&g_cjsonl_ht_x86_caps, memory_order_relaxed);
    if (AG_LIKELY(c != 0u)) {
        return c;
    }
    uint32_t caps = CJSONL_HT_X86_INIT;
    uint32_t eax = 0, ebx = 0, ecx = 0, edx = 0;
    cjsonl_ht_cpuid(0u, 0u, &eax, &ebx, &ecx, &edx);
    if (eax >= 7u) {
        cjsonl_ht_cpuid(1u, 0u, &eax, &ebx, &ecx, &edx);
        bool popcnt = (ecx & (1u << 23)) != 0u;
        bool osxsave = (ecx & (1u << 27)) != 0u;
        bool avx = (ecx & (1u << 28)) != 0u;
        if (popcnt && osxsave && avx) {
            uint64_t xcr0 = cjsonl_ht_xgetbv0();
            bool ymm_ok = (xcr0 & 0x6ULL) == 0x6ULL;
            cjsonl_ht_cpuid(7u, 0u, &eax, &ebx, &ecx, &edx);
            if (ymm_ok && (ebx & (1u << 5)) != 0u) {
                caps |= CJSONL_HT_X86_AVX2;
            }
        }
    }
    atomic_store_explicit(&g_cjsonl_ht_x86_caps, caps, memory_order_relaxed);
    return caps;
}
#endif
#endif

// ---------------------------------------------------------------------------
// Contiguous double[] vector
// ---------------------------------------------------------------------------

void cjsonl_dvec_init(cjsonl_dvec_t *v) {
    v->data = nullptr;
    v->len = 0;
    v->cap = 0;
}

void cjsonl_dvec_destroy(cjsonl_dvec_t *v) {
    free(v->data);
    v->data = nullptr;
    v->len = 0;
    v->cap = 0;
}

bool cjsonl_dvec_reserve(cjsonl_dvec_t *v, size_t extra) {
    size_t need = 0;
    if (ckd_add(&need, v->len, extra)) return false;
    if (need <= v->cap) return true;
    size_t ncap = (v->cap == 0) ? 256u : v->cap;
    while (ncap < need) {
        size_t doubled = 0;
        if (ckd_mul(&doubled, ncap, 2u)) {
            ncap = need;
            break;
        }
        ncap = doubled;
    }
    size_t bytes = 0;
    if (ckd_mul(&bytes, ncap, sizeof(double))) return false;
    double *nd = (double *)realloc(v->data, bytes);
    if (AG_UNLIKELY(nd == nullptr)) return false;
    v->data = nd;
    v->cap = ncap;
    return true;
}

bool cjsonl_dvec_reserve_exact(cjsonl_dvec_t *v, size_t extra) {
    size_t need = 0;
    if (ckd_add(&need, v->len, extra)) return false;
    if (need <= v->cap) return true;
    size_t bytes = 0;
    if (ckd_mul(&bytes, need, sizeof(double))) return false;
    double *nd = (double *)realloc(v->data, bytes);
    if (AG_UNLIKELY(nd == nullptr)) return false;
    v->data = nd;
    v->cap = need;
    return true;
}

bool cjsonl_dvec_push_slow(cjsonl_dvec_t *v, double val) {
    if (!cjsonl_dvec_reserve(v, 1u)) return false;
    v->data[v->len++] = val;
    return true;
}

bool cjsonl_dvec_append(cjsonl_dvec_t *dst, const cjsonl_dvec_t *src) {
    if (src->len == 0) return true;
    if (!cjsonl_dvec_reserve(dst, src->len)) return false;
    memcpy(dst->data + dst->len, src->data, src->len * sizeof(double));
    dst->len += src->len;
    return true;
}

// ---------------------------------------------------------------------------
// Exact Percentiles via Branchless Block-Hoare Multi-Introselect
// ---------------------------------------------------------------------------

AG_INLINE void dswap(double *a, double *b) {
    double t = *a;
    *a = *b;
    *b = t;
}

static void insertion_sort(double *a, size_t lo, size_t hi) {
    for (size_t i = lo + 1u; i <= hi; ++i) {
        double key = a[i];
        size_t j = i;
        while (j > lo && a[j - 1u] > key) {
            a[j] = a[j - 1u];
            j--;
        }
        a[j] = key;
    }
}

static void sift_down(double *a, size_t root, size_t count) {
    while (true) {
        size_t child = root * 2u + 1u;
        if (child >= count) break;
        if (child + 1u < count && a[child] < a[child + 1u]) {
            child++;
        }
        if (a[root] < a[child]) {
            dswap(&a[root], &a[child]);
            root = child;
        } else {
            break;
        }
    }
}

static void heapsort_range(double *a, size_t lo, size_t hi) {
    size_t n = hi - lo + 1u;
    if (n <= 1u) return;
    double *base = a + lo;
    for (size_t i = n / 2u; i > 0; --i) {
        sift_down(base, i - 1u, n);
    }
    for (size_t end = n - 1u; end > 0; --end) {
        dswap(&base[0], &base[end]);
        sift_down(base, 0, end);
    }
}

AG_INLINE void sort3_idx(double *a, size_t i, size_t j, size_t k) {
    if (a[j] < a[i]) dswap(&a[i], &a[j]);
    if (a[k] < a[j]) {
        dswap(&a[j], &a[k]);
        if (a[j] < a[i]) dswap(&a[i], &a[j]);
    }
}

// Branchless Block-Hoare partition on a[lo..hi] with sentinels a[lo] <= pivot <= a[hi].
// Returns j such that lo <= j < hi, a[lo..j] <= pivot, and a[j+1..hi] >= pivot.
static size_t block_hoare_partition(double *restrict a, size_t lo, size_t hi, double pivot) {
    constexpr size_t B = 64u;
    uint8_t off_l[B];
    uint8_t off_r[B];
    size_t start_l = 0, num_l = 0;
    size_t start_r = 0, num_r = 0;

    size_t l = lo + 1u;
    size_t r = hi - 1u;

    while (r >= l && (r - l + 1u) >= 2u * B) {
        if (num_l == 0u) {
            start_l = 0;
            size_t cnt = 0;
            for (size_t t = 0; t < B; ++t) {
                off_l[cnt] = (uint8_t)t;
                cnt += (size_t)(a[l + t] >= pivot);
            }
            num_l = cnt;
        }
        if (num_r == 0u) {
            start_r = 0;
            size_t cnt = 0;
            for (size_t t = 0; t < B; ++t) {
                off_r[cnt] = (uint8_t)t;
                cnt += (size_t)(a[r - t] <= pivot);
            }
            num_r = cnt;
        }

        size_t m = (num_l < num_r) ? num_l : num_r;
        for (size_t k = 0; k < m; ++k) {
            size_t il = l + off_l[start_l + k];
            size_t ir = r - off_r[start_r + k];
            double tmp = a[il];
            a[il] = a[ir];
            a[ir] = tmp;
        }
        num_l -= m;
        num_r -= m;
        start_l += m;
        start_r += m;
        if (num_l == 0u) l += B;
        if (num_r == 0u) r -= B;
    }

    // Reconcile any unconsumed buffered block offsets before scalar Hoare finish
    if (num_l > 0u) {
        // Elements before l are <= pivot; elements in [l..l+B-1] not in off_l are < pivot.
        // Simply let scalar Hoare start from l (already a valid partition boundary!).
    }
    if (num_r > 0u) {
        // Same: r + 1..hi are already >= pivot; scalar Hoare starts from r.
    }

    // Scalar Hoare cleanup on remaining elements (guaranteed sentinels: a[l-1] <= pivot <= a[r+1])
    size_t i = l - 1u;
    size_t j = r + 1u;
    for (;;) {
        do {
            i++;
        } while (a[i] < pivot);
        do {
            j--;
        } while (a[j] > pivot);
        if (i >= j) return j;
        double tmp = a[i];
        a[i] = a[j];
        a[j] = tmp;
    }
}

// Simultaneously places every target index in targets[0..nt-1] (strictly ascending,
// all within [lo..hi]) at its exact sorted position in a[lo..hi].
static void multi_introselect(double *a, size_t lo, size_t hi, const size_t *targets, size_t nt,
                              unsigned depth_limit) {
    while (nt > 0u && lo < hi) {
        if (hi - lo <= 32u) {
            insertion_sort(a, lo, hi);
            return;
        }
        if (nt == 1u) {
            size_t k = targets[0];
            if (k == lo) {
                size_t best = lo;
                double bv = a[lo];
                for (size_t i = lo + 1u; i <= hi; ++i) {
                    if (a[i] < bv) {
                        bv = a[i];
                        best = i;
                    }
                }
                dswap(&a[best], &a[lo]);
                return;
            }
            if (k == hi) {
                size_t best = lo;
                double bv = a[lo];
                for (size_t i = lo + 1u; i <= hi; ++i) {
                    if (a[i] > bv) {
                        bv = a[i];
                        best = i;
                    }
                }
                dswap(&a[best], &a[hi]);
                return;
            }
        }

        if (depth_limit == 0u) {
            heapsort_range(a, lo, hi);
            return;
        }
        depth_limit--;

        // Median-of-3 / ninther pivot with in-place sentinels a[lo] <= pivot <= a[hi]
        size_t mid = lo + ((hi - lo) >> 1);
        if (hi - lo >= 256u) {
            size_t step = (hi - lo) >> 3;
            sort3_idx(a, lo, lo + step, lo + 2u * step);
            sort3_idx(a, mid - step, mid, mid + step);
            sort3_idx(a, hi - 2u * step, hi - step, hi);
            sort3_idx(a, lo + step, mid, hi - step);
            // Place sentinels at lo and hi without disturbing mid
            if (a[lo] > a[mid]) dswap(&a[lo], &a[mid]);
            if (a[hi] < a[mid]) dswap(&a[hi], &a[mid]);
            if (a[lo] > a[mid]) dswap(&a[lo], &a[mid]);
        } else {
            sort3_idx(a, lo, mid, hi);
        }
        double pivot = a[mid];

        size_t j = block_hoare_partition(a, lo, hi, pivot);

        // Split targets into left (<= j) and right (> j)
        size_t split = 0;
        while (split < nt && targets[split] <= j) {
            split++;
        }

        size_t left_n = split;
        size_t right_n = nt - split;
        if (left_n == 0u) {
            lo = j + 1u;
        } else if (right_n == 0u) {
            hi = j;
        } else {
            // Recurse on smaller range, tail-iterate on larger range to bound stack depth O(log N)
            if (j - lo < hi - (j + 1u)) {
                multi_introselect(a, lo, j, targets, left_n, depth_limit);
                lo = j + 1u;
                targets += left_n;
                nt = right_n;
            } else {
                multi_introselect(a, j + 1u, hi, targets + left_n, right_n, depth_limit);
                hi = j;
                nt = left_n;
            }
        }
    }
}

AG_INLINE double interp_r7(const double *vals, size_t n, double p) {
    double pos = p * (double)(n - 1u);
    size_t lo_idx = (size_t)pos;
    size_t hi_idx = (pos > (double)lo_idx && lo_idx + 1u < n) ? (lo_idx + 1u) : lo_idx;
    double v_lo = vals[lo_idx];
    if (lo_idx == hi_idx) return v_lo;
    double v_hi = vals[hi_idx];
    double t = pos - (double)lo_idx;
    double interp = v_lo + t * (v_hi - v_lo);
    if (AG_UNLIKELY(!isfinite(interp))) {
        interp = (1.0 - t) * v_lo + t * v_hi;
    }
    return interp;
}

void cjsonl_compute_stats_with_bounds(double *vals, size_t n, double sum, double min_v,
                                      double max_v, cjsonl_stats_t *out) {
    memset(out, 0, sizeof(*out));
    if (n == 0) return;

    double mean = sum / (double)n;
    double sq0 = 0.0, sq1 = 0.0, sq2 = 0.0, sq3 = 0.0;
    const double *restrict ptr = vals;
    size_t i = 0;
    for (; i + 4u <= n; i += 4u) {
        double d0 = ptr[i] - mean;
        double d1 = ptr[i + 1u] - mean;
        double d2 = ptr[i + 2u] - mean;
        double d3 = ptr[i + 3u] - mean;
        sq0 += d0 * d0;
        sq1 += d1 * d1;
        sq2 += d2 * d2;
        sq3 += d3 * d3;
    }
    double sq_sum = (sq0 + sq1) + (sq2 + sq3);
    for (; i < n; ++i) {
        double d = ptr[i] - mean;
        sq_sum += d * d;
    }
    double stddev = sqrt(sq_sum / (double)n);

    out->count = (uint64_t)n;
    out->sum = sum;
    out->min = min_v;
    out->mean = mean;
    out->stddev = stddev;
    out->max = max_v;

    if (n == 1u) {
        out->p50 = out->p90 = out->p95 = out->p99 = out->p999 = vals[0];
        return;
    }

    // Collect all unique sorted target indices for p50, p90, p95, p99, p999
    static const double k_pcts[5] = {0.50, 0.90, 0.95, 0.99, 0.999};
    size_t targets[10];
    size_t nt = 0;
    for (size_t k = 0; k < 5u; ++k) {
        double pos = k_pcts[k] * (double)(n - 1u);
        size_t lo_idx = (size_t)pos;
        size_t hi_idx = (pos > (double)lo_idx && lo_idx + 1u < n) ? (lo_idx + 1u) : lo_idx;
        if (nt == 0u || targets[nt - 1u] < lo_idx) {
            targets[nt++] = lo_idx;
        }
        if (hi_idx > lo_idx && targets[nt - 1u] < hi_idx) {
            targets[nt++] = hi_idx;
        }
    }

    unsigned depth_limit = 2u * (64u - (unsigned)__builtin_clzll(n));
    multi_introselect(vals, 0, n - 1u, targets, nt, depth_limit);

    out->p50 = interp_r7(vals, n, 0.50);
    out->p90 = interp_r7(vals, n, 0.90);
    out->p95 = interp_r7(vals, n, 0.95);
    out->p99 = interp_r7(vals, n, 0.99);
    out->p999 = interp_r7(vals, n, 0.999);
}

void cjsonl_compute_stats(double *vals, size_t n, cjsonl_stats_t *out) {
    if (n == 0) {
        memset(out, 0, sizeof(*out));
        return;
    }
    double sum = 0.0;
    double min_v = vals[0];
    double max_v = vals[0];
    const double *restrict ptr = vals;
    for (size_t i = 0; i < n; ++i) {
        double v = ptr[i];
        sum += v;
        if (v < min_v) min_v = v;
        if (v > max_v) max_v = v;
    }
    cjsonl_compute_stats_with_bounds(vals, n, sum, min_v, max_v, out);
}

// ---------------------------------------------------------------------------
// SwissTable 16-Byte SIMD Control-Byte Hash Table for --group-by
// ---------------------------------------------------------------------------

AG_INLINE uint8_t swisstable_h2(uint64_t h) {
    return (uint8_t)((h >> 57) & 0x7Fu);
}

AG_INLINE void swisstable_set_ctrl(uint8_t *ctrl, size_t cap, size_t idx, uint8_t h2) {
    ctrl[idx] = h2;
    if (idx < 32u) {
        ctrl[idx + cap] = h2;
    }
}

void cjsonl_ht_init(cjsonl_ht_t *ht, bool track_samples) {
    ht->ctrl = nullptr;
    ht->slots = nullptr;
    ht->cap = 0;
    ht->len = 0;
    ht->track_samples = track_samples;
    ag_arena_init(&ht->arena, 65536u);
}

void cjsonl_ht_destroy(cjsonl_ht_t *ht) {
    if (ht->slots != nullptr) {
        if (ht->track_samples && ht->ctrl != nullptr) {
            for (size_t i = 0; i < ht->cap; ++i) {
                if (ht->ctrl[i] != CJSONL_HT_CTRL_EMPTY) {
                    cjsonl_dvec_destroy(&ht->slots[i].samples);
                }
            }
        }
        free(ht->slots);
        ht->slots = nullptr;
    }
    free(ht->ctrl);
    ht->ctrl = nullptr;
    ht->cap = 0;
    ht->len = 0;
    ag_arena_destroy(&ht->arena);
}

#if defined(__x86_64__)
#if defined(CJSONL_HT_DISPATCH)
static void ht_insert_unique_slot_sse2(uint8_t *ctrl, cjsonl_ht_slot_t *slots, size_t cap,
                                       const cjsonl_ht_slot_t *src, uint8_t h2) {
    size_t mask = cap - 1u;
    size_t pos = (size_t)src->hash & mask;
    size_t step = 0;
    const __m128i vempty = _mm_set1_epi8((char)CJSONL_HT_CTRL_EMPTY);
    for (;;) {
        __m128i grp = _mm_loadu_si128((const __m128i *)(const void *)(ctrl + pos));
        uint32_t em = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(grp, vempty));
        if (AG_LIKELY(em != 0u)) {
            size_t off = (size_t)__builtin_ctz(em);
            size_t idx = (pos + off) & mask;
            ctrl[idx] = h2;
            if (idx < 32u) ctrl[idx + cap] = h2;
            slots[idx] = *src;
            return;
        }
        step += 16u;
        pos = (pos + step) & mask;
    }
}
#endif

CJSONL_HT_TARGET_AVX2 static void ht_insert_unique_slot_avx2(uint8_t *ctrl, cjsonl_ht_slot_t *slots,
                                                             size_t cap,
                                                             const cjsonl_ht_slot_t *src,
                                                             uint8_t h2) {
    size_t mask = cap - 1u;
    size_t pos = (size_t)src->hash & mask;
    size_t step = 0;
    const __m256i vempty = _mm256_set1_epi8((char)CJSONL_HT_CTRL_EMPTY);
    for (;;) {
        __m256i grp = _mm256_loadu_si256((const __m256i *)(const void *)(ctrl + pos));
        uint32_t em = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(grp, vempty));
        if (AG_LIKELY(em != 0u)) {
            size_t off = (size_t)__builtin_ctz(em);
            size_t idx = (pos + off) & mask;
            ctrl[idx] = h2;
            if (idx < 32u) ctrl[idx + cap] = h2;
            slots[idx] = *src;
            return;
        }
        step += 32u;
        pos = (pos + step) & mask;
    }
}
#endif

static void ht_insert_unique_slot(uint8_t *ctrl, cjsonl_ht_slot_t *slots, size_t cap,
                                  const cjsonl_ht_slot_t *src) {
    uint8_t h2 = swisstable_h2(src->hash);

#if defined(__x86_64__)
#if defined(CJSONL_HT_STATIC_AVX2)
    ht_insert_unique_slot_avx2(ctrl, slots, cap, src, h2);
#else
    if ((cjsonl_ht_x86_caps() & CJSONL_HT_X86_AVX2) != 0u) {
        ht_insert_unique_slot_avx2(ctrl, slots, cap, src, h2);
    } else {
        ht_insert_unique_slot_sse2(ctrl, slots, cap, src, h2);
    }
#endif
#elif defined(__aarch64__)
    size_t mask = cap - 1u;
    size_t pos = (size_t)src->hash & mask;
    size_t step = 0;
    const uint8x16_t vempty = vdupq_n_u8(CJSONL_HT_CTRL_EMPTY);
    for (;;) {
        uint8x16_t grp = vld1q_u8(ctrl + pos);
        uint8x16_t eq_e = vceqq_u8(grp, vempty);
        uint8x8_t ne = vshrn_n_u16(vreinterpretq_u16_u8(eq_e), 4);
        uint64_t em = vget_lane_u64(vreinterpret_u64_u8(ne), 0);
        if (AG_LIKELY(em != 0)) {
            size_t off = (size_t)__builtin_ctzll(em) >> 2;
            size_t idx = (pos + off) & mask;
            swisstable_set_ctrl(ctrl, cap, idx, h2);
            slots[idx] = *src;
            return;
        }
        step += 16u;
        pos = (pos + step) & mask;
    }
#else
    size_t mask = cap - 1u;
    size_t pos = (size_t)src->hash & mask;
    size_t step = 0;
    for (;;) {
        for (size_t b = 0; b < 16u; ++b) {
            if (ctrl[pos + b] == CJSONL_HT_CTRL_EMPTY) {
                size_t idx = (pos + b) & mask;
                swisstable_set_ctrl(ctrl, cap, idx, h2);
                slots[idx] = *src;
                return;
            }
        }
        step += 16u;
        pos = (pos + step) & mask;
    }
#endif
}

static bool ht_grow(cjsonl_ht_t *ht, size_t new_cap) {
    if (new_cap < 32u) new_cap = 32u;
    size_t ctrl_bytes = 0;
    size_t slot_bytes = 0;
    if (ckd_add(&ctrl_bytes, new_cap, 32u) ||
        ckd_mul(&slot_bytes, new_cap, sizeof(cjsonl_ht_slot_t))) {
        return false;
    }

    uint8_t *nctrl = (uint8_t *)malloc(ctrl_bytes);
    if (AG_UNLIKELY(nctrl == nullptr)) return false;
    cjsonl_ht_slot_t *nslots = (cjsonl_ht_slot_t *)malloc(slot_bytes);
    if (AG_UNLIKELY(nslots == nullptr)) {
        free(nctrl);
        return false;
    }

    memset(nctrl, CJSONL_HT_CTRL_EMPTY, ctrl_bytes);
    if (ht->ctrl != nullptr && ht->len > 0) {
        for (size_t i = 0; i < ht->cap; ++i) {
            if (ht->ctrl[i] != CJSONL_HT_CTRL_EMPTY) {
                ht_insert_unique_slot(nctrl, nslots, new_cap, &ht->slots[i]);
            }
        }
    }

    free(ht->ctrl);
    free(ht->slots);
    ht->ctrl = nctrl;
    ht->slots = nslots;
    ht->cap = new_cap;
    return true;
}

bool cjsonl_ht_reserve(cjsonl_ht_t *ht, size_t expected_items) {
    if (expected_items == 0) return true;
    size_t target = 0;
    if (ckd_mul(&target, expected_items, 8u)) return false;
    size_t need = 32u;
    for (;;) {
        size_t scaled = 0;
        if (ckd_mul(&scaled, need, 7u)) return false;
        if (scaled >= target) break;
        size_t doubled = 0;
        if (ckd_mul(&doubled, need, 2u)) return false;
        need = doubled;
    }
    if (need <= ht->cap) return true;
    return ht_grow(ht, need);
}

#if defined(__x86_64__)
#if defined(CJSONL_HT_DISPATCH)
static cjsonl_ht_slot_t *ht_probe_sse2(const uint8_t *ctrl, cjsonl_ht_slot_t *slots, size_t cap,
                                       uint64_t h, uint8_t h2, const char *key, size_t key_len,
                                       size_t *ins_idx_out) {
    size_t mask = cap - 1u;
    size_t pos = (size_t)h & mask;
    size_t step = 0;
    const __m128i vh2 = _mm_set1_epi8((char)h2);
    const __m128i vempty = _mm_set1_epi8((char)CJSONL_HT_CTRL_EMPTY);

    for (;;) {
        __m128i grp = _mm_loadu_si128((const __m128i *)(const void *)(ctrl + pos));
        uint32_t mm = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(grp, vh2));
        while (mm != 0u) {
            size_t off = (size_t)__builtin_ctz(mm);
            size_t idx = (pos + off) & mask;
            cjsonl_ht_slot_t *s = &slots[idx];
            if (AG_LIKELY(s->hash == h && s->key_len == key_len &&
                          (key_len == 0 || memcmp(s->key, key, key_len) == 0))) {
                return s;
            }
            mm &= mm - 1u;
        }
        uint32_t em = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(grp, vempty));
        if (AG_LIKELY(em != 0u)) {
            *ins_idx_out = (pos + (size_t)__builtin_ctz(em)) & mask;
            return nullptr;
        }
        step += 16u;
        pos = (pos + step) & mask;
    }
}
#endif

CJSONL_HT_TARGET_AVX2 static cjsonl_ht_slot_t *ht_probe_avx2(const uint8_t *ctrl,
                                                             cjsonl_ht_slot_t *slots, size_t cap,
                                                             uint64_t h, uint8_t h2,
                                                             const char *key, size_t key_len,
                                                             size_t *ins_idx_out) {
    size_t mask = cap - 1u;
    size_t pos = (size_t)h & mask;
    size_t step = 0;
    const __m256i vh2 = _mm256_set1_epi8((char)h2);
    const __m256i vempty = _mm256_set1_epi8((char)CJSONL_HT_CTRL_EMPTY);

    for (;;) {
        __m256i grp = _mm256_loadu_si256((const __m256i *)(const void *)(ctrl + pos));
        uint32_t mm = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(grp, vh2));
        while (mm != 0u) {
            size_t off = (size_t)__builtin_ctz(mm);
            size_t idx = (pos + off) & mask;
            cjsonl_ht_slot_t *s = &slots[idx];
            if (AG_LIKELY(s->hash == h && s->key_len == key_len &&
                          (key_len == 0 || memcmp(s->key, key, key_len) == 0))) {
                return s;
            }
            mm &= mm - 1u;
        }
        uint32_t em = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(grp, vempty));
        if (AG_LIKELY(em != 0u)) {
            *ins_idx_out = (pos + (size_t)__builtin_ctz(em)) & mask;
            return nullptr;
        }
        step += 32u;
        pos = (pos + step) & mask;
    }
}
#endif

AG_INLINE uint64_t cjsonl_hash_key(const char *data, size_t len) {
    uint64_t seed = atomic_load_explicit(&g_cjsonl_hash_seed, memory_order_relaxed);
    uint64_t h = seed ^ ((uint64_t)len * 0x9e3779b97f4a7c15ULL);
    if (AG_LIKELY(len <= 16u)) {
        if (len >= 8u) {
            uint64_t a = 0, b = 0;
            memcpy(&a, data, 8u);
            memcpy(&b, data + len - 8u, 8u);
            h ^= a * 0xbf58476d1ce4e5b9ULL;
            h = (h ^ (h >> 30)) * 0x94d049bb133111ebULL;
            h ^= b * 0xff51afd7ed558ccdULL;
        } else if (len >= 4u) {
            uint32_t a = 0, b = 0;
            memcpy(&a, data, 4u);
            memcpy(&b, data + len - 4u, 4u);
            h ^= ((uint64_t)a << 32) | (uint64_t)b;
        } else if (len > 0u) {
            uint64_t v = ((uint64_t)(uint8_t)data[0] << 16) |
                         ((uint64_t)(uint8_t)data[len >> 1] << 8) |
                         (uint64_t)(uint8_t)data[len - 1u];
            h ^= v;
        }
        h ^= h >> 33;
        h *= 0xff51afd7ed558ccdULL;
        h ^= h >> 33;
        h *= 0xc4ceb9fe1a85ec53ULL;
        h ^= h >> 33;
        return h;
    }
    const char *p = data;
    size_t rem = len;
    while (rem >= 8u) {
        uint64_t w = 0;
        memcpy(&w, p, 8u);
        h ^= w * 0xbf58476d1ce4e5b9ULL;
        h = (h ^ (h >> 30)) * 0x94d049bb133111ebULL;
        p += 8;
        rem -= 8u;
    }
    if (rem > 0u) {
        uint64_t tail = 0;
        memcpy(&tail, data + len - 8u, 8u);
        h ^= tail;
    }
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    return h;
}

uint64_t cjsonl_hash_key_public(const char *data, size_t len) {
    return cjsonl_hash_key(data, len);
}

static cjsonl_ht_slot_t *ht_find_or_insert(cjsonl_ht_t *ht, const char *key, size_t key_len,
                                           bool *is_new) {
    if (AG_UNLIKELY(ht->cap == 0 || (ht->len + 1u) * 8u >= ht->cap * 7u)) {
        size_t ncap = (ht->cap == 0) ? 32u : (ht->cap * 2u);
        if (!ht_grow(ht, ncap)) return nullptr;
    }

    uint64_t h = cjsonl_hash_key(key, key_len);
    uint8_t h2 = swisstable_h2(h);
    size_t cap = ht->cap;
    uint8_t *ctrl = ht->ctrl;
    cjsonl_ht_slot_t *slots = ht->slots;
    size_t ins_idx = 0;

#if defined(__x86_64__)
    cjsonl_ht_slot_t *found = nullptr;
#if defined(CJSONL_HT_STATIC_AVX2)
    found = ht_probe_avx2(ctrl, slots, cap, h, h2, key, key_len, &ins_idx);
#else
    if ((cjsonl_ht_x86_caps() & CJSONL_HT_X86_AVX2) != 0u) {
        found = ht_probe_avx2(ctrl, slots, cap, h, h2, key, key_len, &ins_idx);
    } else {
        found = ht_probe_sse2(ctrl, slots, cap, h, h2, key, key_len, &ins_idx);
    }
#endif
    if (found != nullptr) {
        *is_new = false;
        return found;
    }
#elif defined(__aarch64__)
    size_t mask = cap - 1u;
    size_t pos = (size_t)h & mask;
    size_t step = 0;
    const uint8x16_t vh2 = vdupq_n_u8(h2);
    const uint8x16_t vempty = vdupq_n_u8(CJSONL_HT_CTRL_EMPTY);
    for (;;) {
        uint8x16_t grp = vld1q_u8(ctrl + pos);
        uint8x16_t eq_h2 = vceqq_u8(grp, vh2);
        uint8x8_t nh2 = vshrn_n_u16(vreinterpretq_u16_u8(eq_h2), 4);
        uint64_t mm = vget_lane_u64(vreinterpret_u64_u8(nh2), 0) & 0x1111111111111111ULL;
        while (mm != 0) {
            size_t off = (size_t)__builtin_ctzll(mm) >> 2;
            size_t idx = (pos + off) & mask;
            cjsonl_ht_slot_t *s = &slots[idx];
            if (AG_LIKELY(s->hash == h && s->key_len == key_len &&
                          (key_len == 0 || memcmp(s->key, key, key_len) == 0))) {
                *is_new = false;
                return s;
            }
            mm &= mm - 1u;
        }
        uint8x16_t eq_e = vceqq_u8(grp, vempty);
        uint8x8_t ne = vshrn_n_u16(vreinterpretq_u16_u8(eq_e), 4);
        uint64_t em = vget_lane_u64(vreinterpret_u64_u8(ne), 0);
        if (AG_LIKELY(em != 0)) {
            size_t off = (size_t)__builtin_ctzll(em) >> 2;
            ins_idx = (pos + off) & mask;
            break;
        }
        step += 16u;
        pos = (pos + step) & mask;
    }
#else
    size_t mask = cap - 1u;
    size_t pos = (size_t)h & mask;
    size_t step = 0;
    for (;;) {
        size_t first_empty = 16u;
        for (size_t b = 0; b < 16u; ++b) {
            uint8_t c = ctrl[pos + b];
            if (c == h2) {
                size_t idx = (pos + b) & mask;
                cjsonl_ht_slot_t *s = &slots[idx];
                if (AG_LIKELY(s->hash == h && s->key_len == key_len &&
                              (key_len == 0 || memcmp(s->key, key, key_len) == 0))) {
                    *is_new = false;
                    return s;
                }
            } else if (c == CJSONL_HT_CTRL_EMPTY && first_empty == 16u) {
                first_empty = b;
            }
        }
        if (AG_LIKELY(first_empty < 16u)) {
            ins_idx = (pos + first_empty) & mask;
            break;
        }
        step += 16u;
        pos = (pos + step) & mask;
    }
#endif

    if (AG_UNLIKELY(key_len > UINT32_MAX)) return nullptr;
    char *kcopy = ag_arena_strndup(&ht->arena, key, key_len);
    if (AG_UNLIKELY(kcopy == nullptr)) return nullptr;
    swisstable_set_ctrl(ctrl, cap, ins_idx, h2);
    cjsonl_ht_slot_t *s = &slots[ins_idx];
    *s = (cjsonl_ht_slot_t){
        .hash = h,
        .key = kcopy,
        .key_len = (uint32_t)key_len,
        ._pad = 0,
        .count = 0,
        .nulls = 0,
        .missing = 0,
        .samples = {nullptr, 0, 0},
        .sum = 0.0,
        .min = DBL_MAX,
        .max = -DBL_MAX,
    };
    ht->len++;
    *is_new = true;
    return s;
}

bool cjsonl_ht_insert_if_absent(cjsonl_ht_t *ht, const char *key, size_t key_len,
                                bool *inserted_out) {
    bool is_new = false;
    cjsonl_ht_slot_t *s = ht_find_or_insert(ht, key, key_len, &is_new);
    if (AG_UNLIKELY(s == nullptr)) return false;
    s->count++;
    if (inserted_out != nullptr) *inserted_out = is_new;
    return true;
}

bool cjsonl_ht_add_count(cjsonl_ht_t *ht, const char *key, size_t key_len, uint64_t delta) {
    bool is_new = false;
    cjsonl_ht_slot_t *s = ht_find_or_insert(ht, key, key_len, &is_new);
    if (AG_UNLIKELY(s == nullptr)) return false;
    s->count += delta;
    return true;
}

bool cjsonl_ht_add_sample(cjsonl_ht_t *ht, const char *key, size_t key_len, double val) {
    bool is_new = false;
    cjsonl_ht_slot_t *s = ht_find_or_insert(ht, key, key_len, &is_new);
    if (AG_UNLIKELY(s == nullptr)) return false;
    if (!cjsonl_dvec_push(&s->samples, val)) return false;
    s->count++;
    s->sum += val;
    if (val < s->min) s->min = val;
    if (val > s->max) s->max = val;
    return true;
}

bool cjsonl_ht_merge(cjsonl_ht_t *dst, cjsonl_ht_t *src) {
    if (src->len == 0) return true;

    // Zero-copy transfer when dst is completely empty
    if (dst->len == 0 && dst->track_samples == src->track_samples && dst->arena.head == nullptr) {
        free(dst->ctrl);
        free(dst->slots);
        dst->ctrl = src->ctrl;
        dst->slots = src->slots;
        dst->cap = src->cap;
        dst->len = src->len;
        dst->arena = src->arena;
        src->ctrl = nullptr;
        src->slots = nullptr;
        src->cap = 0;
        src->len = 0;
        ag_arena_init(&src->arena, 65536u);
        return true;
    }

    for (size_t i = 0; i < src->cap; ++i) {
        if (src->ctrl[i] == CJSONL_HT_CTRL_EMPTY) continue;
        cjsonl_ht_slot_t *ss = &src->slots[i];
        bool is_new = false;
        cjsonl_ht_slot_t *ds = ht_find_or_insert(dst, ss->key, ss->key_len, &is_new);
        if (AG_UNLIKELY(ds == nullptr)) return false;
        ds->count += ss->count;
        ds->nulls += ss->nulls;
        ds->missing += ss->missing;
        if (dst->track_samples && ss->samples.len > 0) {
            if (is_new) {
                // Transfer ownership of src's contiguous double[] buffer (zero copy!)
                ds->samples = ss->samples;
                ss->samples = (cjsonl_dvec_t){nullptr, 0, 0};
                ds->sum = ss->sum;
                ds->min = ss->min;
                ds->max = ss->max;
            } else {
                if (!cjsonl_dvec_append(&ds->samples, &ss->samples)) return false;
                ds->sum += ss->sum;
                if (ss->min < ds->min) ds->min = ss->min;
                if (ss->max > ds->max) ds->max = ss->max;
            }
        }
    }
    return true;
}

static int cmp_group_by_count(const void *pa, const void *pb) {
    const cjsonl_group_result_t *a = (const cjsonl_group_result_t *)pa;
    const cjsonl_group_result_t *b = (const cjsonl_group_result_t *)pb;
    if (a->count != b->count) return (a->count > b->count) ? -1 : 1;
    size_t min_len = (a->group_len < b->group_len) ? a->group_len : b->group_len;
    int c = memcmp(a->group, b->group, min_len);
    if (c != 0) return c;
    if (a->group_len != b->group_len) return (a->group_len < b->group_len) ? -1 : 1;
    return 0;
}

static int cmp_group_by_p99(const void *pa, const void *pb) {
    const cjsonl_group_result_t *a = (const cjsonl_group_result_t *)pa;
    const cjsonl_group_result_t *b = (const cjsonl_group_result_t *)pb;
    bool a_nan = isnan(a->stats.p99);
    bool b_nan = isnan(b->stats.p99);
    if (a_nan != b_nan) return a_nan ? 1 : -1;
    if (!a_nan && a->stats.p99 != b->stats.p99) return (a->stats.p99 > b->stats.p99) ? -1 : 1;
    return cmp_group_by_count(pa, pb);
}

cjsonl_group_result_t *cjsonl_ht_finalize(cjsonl_ht_t *ht, bool sort_by_p99, size_t *out_count) {
    *out_count = ht->len;
    if (ht->len == 0) return nullptr;
    cjsonl_group_result_t *res =
        (cjsonl_group_result_t *)malloc(ht->len * sizeof(cjsonl_group_result_t));
    if (res == nullptr) return nullptr;

    size_t j = 0;
    for (size_t i = 0; i < ht->cap; ++i) {
        if (ht->ctrl[i] == CJSONL_HT_CTRL_EMPTY) continue;
        cjsonl_ht_slot_t *s = &ht->slots[i];
        res[j].group = s->key;
        res[j].group_len = s->key_len;
        res[j].count = s->count;
        if (ht->track_samples) {
            cjsonl_compute_stats_with_bounds(s->samples.data, s->samples.len, s->sum, s->min,
                                             s->max, &res[j].stats);
            res[j].stats.nulls = s->nulls;
            res[j].stats.missing = s->missing;
        } else {
            memset(&res[j].stats, 0, sizeof(res[j].stats));
        }
        j++;
    }

    qsort(res, j, sizeof(cjsonl_group_result_t),
          sort_by_p99 ? cmp_group_by_p99 : cmp_group_by_count);
    *out_count = j;
    return res;
}

// ---------------------------------------------------------------------------
// Formatting Helpers (Compact JSON & Crisp Aligned Tables)
// ---------------------------------------------------------------------------

size_t cjsonl_fmt_double(char *buf, size_t cap, double v) {
    if (cap == 0u) return 0u;
    if (!isfinite(v) || v == 0.0) {
        int n = snprintf(buf, cap, "0");
        if (n <= 0) return 0u;
        return ((size_t)n >= cap) ? (cap - 1u) : (size_t)n;
    }
    double av = fabs(v);
    if (av >= 1e12 || av < 1e-4) {
        int n = snprintf(buf, cap, "%.6g", v);
        if (n <= 0) return 0u;
        return ((size_t)n >= cap) ? (cap - 1u) : (size_t)n;
    }
    int n = snprintf(buf, cap, "%.6f", v);
    if (n <= 0) return 0;
    size_t len = (size_t)n;
    if (len >= cap) len = cap - 1u;
    // Trim trailing zeros after decimal point
    char *dot = memchr(buf, '.', len);
    if (dot != nullptr) {
        while (len > 0 && buf[len - 1u] == '0') {
            len--;
        }
        if (len > 0 && buf[len - 1u] == '.') {
            len--;
        }
        buf[len] = '\0';
    }
    return len;
}

static bool append_spaces(ag_buf_t *out, size_t n) {
    static const char k_sp[] = "                                ";
    constexpr size_t k_sp_len = sizeof(k_sp) - 1u;
    while (n > 0) {
        size_t chunk = (n > k_sp_len) ? k_sp_len : n;
        if (!ag_buf_append(out, k_sp, chunk)) return false;
        n -= chunk;
    }
    return true;
}

static bool append_json_double(ag_buf_t *out, double v) {
    char tmp[64];
    size_t len = cjsonl_fmt_double(tmp, sizeof(tmp), v);
    return ag_buf_append(out, tmp, len);
}

bool cjsonl_format_count(ag_buf_t *out, uint64_t count, bool json_mode) {
    if (json_mode) {
        return ag_buf_append_str(out, "{\"count\":") && ag_buf_append_u64(out, count) &&
               ag_buf_append_str(out, "}\n");
    }
    return ag_buf_append_u64(out, count) && ag_buf_append_ch(out, '\n');
}

bool cjsonl_format_stats(ag_buf_t *out, const char *field, const cjsonl_stats_t *st,
                         bool json_mode) {
    if (json_mode) {
        return ag_buf_append_str(out, "{\"field\":") &&
               ag_buf_append_json_str(out, field, strlen(field)) &&
               ag_buf_append_str(out, ",\"count\":") && ag_buf_append_u64(out, st->count) &&
               ag_buf_append_str(out, ",\"nulls\":") && ag_buf_append_u64(out, st->nulls) &&
               ag_buf_append_str(out, ",\"missing\":") && ag_buf_append_u64(out, st->missing) &&
               ag_buf_append_str(out, ",\"sum\":") && append_json_double(out, st->sum) &&
               ag_buf_append_str(out, ",\"min\":") && append_json_double(out, st->min) &&
               ag_buf_append_str(out, ",\"mean\":") && append_json_double(out, st->mean) &&
               ag_buf_append_str(out, ",\"stddev\":") && append_json_double(out, st->stddev) &&
               ag_buf_append_str(out, ",\"p50\":") && append_json_double(out, st->p50) &&
               ag_buf_append_str(out, ",\"p90\":") && append_json_double(out, st->p90) &&
               ag_buf_append_str(out, ",\"p95\":") && append_json_double(out, st->p95) &&
               ag_buf_append_str(out, ",\"p99\":") && append_json_double(out, st->p99) &&
               ag_buf_append_str(out, ",\"p999\":") && append_json_double(out, st->p999) &&
               ag_buf_append_str(out, ",\"max\":") && append_json_double(out, st->max) &&
               ag_buf_append_str(out, "}\n");
    }

    char vals[13][64];
    snprintf(vals[0], sizeof(vals[0]), "%llu", (unsigned long long)st->count);
    snprintf(vals[1], sizeof(vals[1]), "%llu", (unsigned long long)st->nulls);
    snprintf(vals[2], sizeof(vals[2]), "%llu", (unsigned long long)st->missing);
    cjsonl_fmt_double(vals[3], sizeof(vals[3]), st->sum);
    cjsonl_fmt_double(vals[4], sizeof(vals[4]), st->min);
    cjsonl_fmt_double(vals[5], sizeof(vals[5]), st->mean);
    cjsonl_fmt_double(vals[6], sizeof(vals[6]), st->stddev);
    cjsonl_fmt_double(vals[7], sizeof(vals[7]), st->p50);
    cjsonl_fmt_double(vals[8], sizeof(vals[8]), st->p90);
    cjsonl_fmt_double(vals[9], sizeof(vals[9]), st->p95);
    cjsonl_fmt_double(vals[10], sizeof(vals[10]), st->p99);
    cjsonl_fmt_double(vals[11], sizeof(vals[11]), st->p999);
    cjsonl_fmt_double(vals[12], sizeof(vals[12]), st->max);

    static const char *const k_labels[13] = {
        "count", "nulls", "missing", "sum", "min", "mean", "stddev",
        "p50",   "p90",   "p95",     "p99", "p999", "max",
    };

    size_t max_w = 0;
    for (size_t i = 0; i < 13u; ++i) {
        size_t l = strlen(vals[i]);
        if (l > max_w) max_w = l;
    }

    if (!ag_buf_append_str(out, "field    ") || !ag_buf_append_str(out, field) ||
        !ag_buf_append_ch(out, '\n')) {
        return false;
    }
    for (size_t i = 0; i < 13u; ++i) {
        size_t ll = strlen(k_labels[i]);
        size_t vl = strlen(vals[i]);
        if (!ag_buf_append(out, k_labels[i], ll) || !append_spaces(out, 9u - ll + (max_w - vl)) ||
            !ag_buf_append(out, vals[i], vl) || !ag_buf_append_ch(out, '\n')) {
            return false;
        }
    }
    return true;
}

bool cjsonl_format_groups(ag_buf_t *out, const char *group_field, const char *stats_field,
                          const cjsonl_group_result_t *rows, size_t n, bool has_stats,
                          bool json_mode) {
    if (json_mode) {
        if (!ag_buf_append_ch(out, '[')) return false;
        for (size_t i = 0; i < n; ++i) {
            if (i > 0 && !ag_buf_append_ch(out, ',')) return false;
            const cjsonl_group_result_t *r = &rows[i];
            if (!ag_buf_append_str(out, "{\"group\":") ||
                !ag_buf_append_json_str(out, r->group, r->group_len) ||
                !ag_buf_append_str(out, ",\"count\":") || !ag_buf_append_u64(out, r->count)) {
                return false;
            }
            if (has_stats) {
                const cjsonl_stats_t *st = &r->stats;
                if (!ag_buf_append_str(out, ",\"sum\":") || !append_json_double(out, st->sum) ||
                    !ag_buf_append_str(out, ",\"min\":") || !append_json_double(out, st->min) ||
                    !ag_buf_append_str(out, ",\"mean\":") || !append_json_double(out, st->mean) ||
                    !ag_buf_append_str(out, ",\"stddev\":") ||
                    !append_json_double(out, st->stddev) || !ag_buf_append_str(out, ",\"p50\":") ||
                    !append_json_double(out, st->p50) || !ag_buf_append_str(out, ",\"p90\":") ||
                    !append_json_double(out, st->p90) || !ag_buf_append_str(out, ",\"p95\":") ||
                    !append_json_double(out, st->p95) || !ag_buf_append_str(out, ",\"p99\":") ||
                    !append_json_double(out, st->p99) || !ag_buf_append_str(out, ",\"p999\":") ||
                    !append_json_double(out, st->p999) || !ag_buf_append_str(out, ",\"max\":") ||
                    !append_json_double(out, st->max)) {
                    return false;
                }
            }
            if (!ag_buf_append_ch(out, '}')) return false;
        }
        return ag_buf_append_str(out, "]\n");
    }

    (void)stats_field;
    const char *ghdr = (group_field != nullptr && *group_field != '\0') ? group_field : "group";
    size_t gw = strlen(ghdr);
    for (size_t i = 0; i < n; ++i) {
        if (rows[i].group_len > gw) gw = rows[i].group_len;
    }

    if (!has_stats) {
        size_t cw = 5u;  // "count"
        for (size_t i = 0; i < n; ++i) {
            char tmp[32];
            int l = snprintf(tmp, sizeof(tmp), "%llu", (unsigned long long)rows[i].count);
            if (l > 0 && (size_t)l > cw) cw = (size_t)l;
        }
        if (!ag_buf_append_str(out, ghdr) || !append_spaces(out, gw - strlen(ghdr) + 2u) ||
            !append_spaces(out, cw - 5u) || !ag_buf_append_str(out, "count\n")) {
            return false;
        }
        for (size_t i = 0; i < n; ++i) {
            char tmp[32];
            int l = snprintf(tmp, sizeof(tmp), "%llu", (unsigned long long)rows[i].count);
            size_t cl = (l > 0) ? (size_t)l : 0;
            if (!ag_buf_append(out, rows[i].group, rows[i].group_len) ||
                !append_spaces(out, gw - rows[i].group_len + 2u + (cw - cl)) ||
                !ag_buf_append(out, tmp, cl) || !ag_buf_append_ch(out, '\n')) {
                return false;
            }
        }
        return true;
    }

    // Grouped stats table: group, count, min, mean, p50, p90, p95, p99, p999, max
    static const char *const k_hdrs[9] = {
        "count", "min", "mean", "p50", "p90", "p95", "p99", "p999", "max",
    };
    size_t w[9];
    for (size_t c = 0; c < 9u; ++c) w[c] = strlen(k_hdrs[c]);

    // Pre-format all cells to compute exact column widths
    typedef struct {
        char cell[9][40];
        uint8_t len[9];
    } fmt_row_t;

    fmt_row_t *frows = (n > 0) ? (fmt_row_t *)malloc(n * sizeof(fmt_row_t)) : nullptr;
    if (n > 0 && frows == nullptr) return false;

    for (size_t i = 0; i < n; ++i) {
        const cjsonl_stats_t *st = &rows[i].stats;
        int l0 = snprintf(frows[i].cell[0], sizeof(frows[i].cell[0]), "%llu",
                          (unsigned long long)rows[i].count);
        frows[i].len[0] = (l0 > 0) ? (uint8_t)l0 : 0;
        frows[i].len[1] = (uint8_t)cjsonl_fmt_double(frows[i].cell[1], sizeof(frows[i].cell[1]), st->min);
        frows[i].len[2] = (uint8_t)cjsonl_fmt_double(frows[i].cell[2], sizeof(frows[i].cell[2]), st->mean);
        frows[i].len[3] = (uint8_t)cjsonl_fmt_double(frows[i].cell[3], sizeof(frows[i].cell[3]), st->p50);
        frows[i].len[4] = (uint8_t)cjsonl_fmt_double(frows[i].cell[4], sizeof(frows[i].cell[4]), st->p90);
        frows[i].len[5] = (uint8_t)cjsonl_fmt_double(frows[i].cell[5], sizeof(frows[i].cell[5]), st->p95);
        frows[i].len[6] = (uint8_t)cjsonl_fmt_double(frows[i].cell[6], sizeof(frows[i].cell[6]), st->p99);
        frows[i].len[7] = (uint8_t)cjsonl_fmt_double(frows[i].cell[7], sizeof(frows[i].cell[7]), st->p999);
        frows[i].len[8] = (uint8_t)cjsonl_fmt_double(frows[i].cell[8], sizeof(frows[i].cell[8]), st->max);
        for (size_t c = 0; c < 9u; ++c) {
            if (frows[i].len[c] > w[c]) w[c] = frows[i].len[c];
        }
    }

    bool ok = ag_buf_append_str(out, ghdr) && append_spaces(out, gw - strlen(ghdr));
    for (size_t c = 0; ok && c < 9u; ++c) {
        ok = append_spaces(out, 2u + w[c] - strlen(k_hdrs[c])) && ag_buf_append_str(out, k_hdrs[c]);
    }
    if (ok) ok = ag_buf_append_ch(out, '\n');

    for (size_t i = 0; ok && i < n; ++i) {
        ok = ag_buf_append(out, rows[i].group, rows[i].group_len) &&
             append_spaces(out, gw - rows[i].group_len);
        for (size_t c = 0; ok && c < 9u; ++c) {
            ok = append_spaces(out, 2u + w[c] - frows[i].len[c]) &&
                 ag_buf_append(out, frows[i].cell[c], frows[i].len[c]);
        }
        if (ok) ok = ag_buf_append_ch(out, '\n');
    }

    free(frows);
    return ok;
}

// ---------------------------------------------------------------------------
// Streaming NDJSON Schema Inference (--schema)
// ---------------------------------------------------------------------------

enum : uint8_t {
    SCHEMA_T_STRING = 1u << 0,
    SCHEMA_T_INTEGER = 1u << 1,
    SCHEMA_T_NUMBER = 1u << 2,
    SCHEMA_T_BOOLEAN = 1u << 3,
    SCHEMA_T_NULL = 1u << 4,
    SCHEMA_T_ARRAY = 1u << 5,
    SCHEMA_T_OBJECT = 1u << 6,
};

constexpr size_t SCHEMA_MAX_SAMPLE = 64u;
constexpr size_t SCHEMA_MAX_PATH_LEN = 1024u;

typedef struct {
    uint64_t hash;
    const char *path;
    uint32_t path_len;
    uint8_t type_mask;
    bool has_nonnull_sample;
    uint64_t present;
    uint64_t nulls;
    uint64_t last_rec_id;
    uint64_t sample_slice_idx;
    char sample[SCHEMA_MAX_SAMPLE + 1u];
    uint16_t sample_len;
} schema_slot_t;

struct cjsonl_schema {
    schema_slot_t *slots;
    size_t cap;
    size_t len;
    uint64_t records;
    uint64_t cur_slice_idx;
    ag_arena_t arena;
};

cjsonl_schema_t *cjsonl_schema_create(void) {
    cjsonl_schema_t *s = (cjsonl_schema_t *)calloc(1, sizeof(cjsonl_schema_t));
    if (s == nullptr) return nullptr;
    ag_arena_init(&s->arena, 32768u);
    return s;
}

void cjsonl_schema_set_slice(cjsonl_schema_t *s, uint64_t slice_idx) {
    if (s != nullptr) s->cur_slice_idx = slice_idx;
}

void cjsonl_schema_destroy(cjsonl_schema_t *s) {
    if (s == nullptr) return;
    free(s->slots);
    ag_arena_destroy(&s->arena);
    free(s);
}

static bool schema_grow(cjsonl_schema_t *s, size_t new_cap) {
    if (new_cap < 32u) new_cap = 32u;
    schema_slot_t *ns = (schema_slot_t *)calloc(new_cap, sizeof(schema_slot_t));
    if (ns == nullptr) return false;
    size_t mask = new_cap - 1u;
    for (size_t i = 0; i < s->cap; ++i) {
        if (s->slots[i].path == nullptr) continue;
        size_t pos = (size_t)s->slots[i].hash & mask;
        while (ns[pos].path != nullptr) pos = (pos + 1u) & mask;
        ns[pos] = s->slots[i];
    }
    free(s->slots);
    s->slots = ns;
    s->cap = new_cap;
    return true;
}

static schema_slot_t *schema_find_or_insert(cjsonl_schema_t *s, const char *path, size_t path_len) {
    if (s->cap == 0u || (s->len + 1u) * 4u >= s->cap * 3u) {
        size_t ncap = (s->cap == 0u) ? 64u : (s->cap * 2u);
        if (!schema_grow(s, ncap)) return nullptr;
    }
    uint64_t h = cjsonl_hash_key(path, path_len);
    size_t mask = s->cap - 1u;
    size_t pos = (size_t)h & mask;
    for (;;) {
        schema_slot_t *sl = &s->slots[pos];
        if (sl->path == nullptr) {
            char *pcopy = ag_arena_strndup(&s->arena, path, path_len);
            if (pcopy == nullptr) return nullptr;
            sl->hash = h;
            sl->path = pcopy;
            sl->path_len = (uint32_t)path_len;
            s->len++;
            return sl;
        }
        if (sl->hash == h && sl->path_len == path_len && memcmp(sl->path, path, path_len) == 0) {
            return sl;
        }
        pos = (pos + 1u) & mask;
    }
}

static void schema_store_sample(schema_slot_t *sl, const char *val, size_t vlen, bool is_null,
                                uint64_t slice_idx) {
    if (sl->has_nonnull_sample) return;
    if (is_null && sl->sample_len > 0u) return;
    size_t n = (vlen > SCHEMA_MAX_SAMPLE) ? SCHEMA_MAX_SAMPLE : vlen;
    size_t w = 0;
    for (size_t i = 0; i < n; ++i) {
        unsigned char c = (unsigned char)val[i];
        sl->sample[w++] = (c < 0x20u || c == 0x7Fu) ? ' ' : (char)c;
    }
    sl->sample[w] = '\0';
    sl->sample_len = (uint16_t)w;
    sl->sample_slice_idx = slice_idx;
    if (!is_null) sl->has_nonnull_sample = true;
}

static const char *schema_skip_ws(const char *p, const char *end) {
    while (p < end && (unsigned char)*p <= ' ') p++;
    return p;
}

static const char *schema_skip_string(const char *p, const char *end, bool *has_esc) {
    bool esc = false;
    while (p < end) {
        char c = *p++;
        if (c == '"') {
            *has_esc = esc;
            return p;
        }
        if (c == '\\') {
            esc = true;
            if (p < end) p++;
        }
    }
    *has_esc = esc;
    return end;
}

static const char *schema_skip_compound(const char *p, const char *end, char open_c, char close_c) {
    size_t depth = 1u;
    while (p < end && depth > 0u) {
        char c = *p++;
        if (c == '"') {
            bool dummy = false;
            p = schema_skip_string(p, end, &dummy);
        } else if (c == open_c) {
            depth++;
        } else if (c == close_c) {
            depth--;
        }
    }
    return p;
}

static const char *schema_walk_object(cjsonl_schema_t *s, const char *p, const char *end,
                                      char *path_buf, size_t prefix_len, uint32_t depth,
                                      bool *oom_out) {
    // p points right after '{'
    while (p < end) {
        p = schema_skip_ws(p, end);
        if (p >= end) return end;
        if (*p == '}') return p + 1;
        if (*p == ',') {
            p++;
            continue;
        }
        if (*p != '"') return end;

        const char *kstart = p + 1;
        bool k_esc = false;
        const char *kafter = schema_skip_string(kstart, end, &k_esc);
        if (kafter <= kstart || kafter[-1] != '"') return end;
        size_t klen = (size_t)(kafter - kstart - 1);

        p = schema_skip_ws(kafter, end);
        if (p >= end || *p != ':') return end;
        p = schema_skip_ws(p + 1, end);
        if (p >= end) return end;

        char kbuf[256];
        const char *kptr = kstart;
        if (k_esc) {
            klen = cjsonl_unescape_json_str(kstart, klen, kbuf, sizeof(kbuf));
            kptr = kbuf;
        }

        size_t full_len = prefix_len;
        bool path_fits = false;
        if (klen > 0u) {
            size_t need = prefix_len + (prefix_len > 0u ? 1u : 0u) + klen;
            if (need <= SCHEMA_MAX_PATH_LEN) {
                if (prefix_len > 0u) path_buf[full_len++] = '.';
                memcpy(path_buf + full_len, kptr, klen);
                full_len += klen;
                path_buf[full_len] = '\0';
                path_fits = true;
            }
        }

        char c = *p;
        uint8_t tbit = 0u;
        const char *sample_ptr = nullptr;
        size_t sample_len = 0u;
        char ubuf[SCHEMA_MAX_SAMPLE + 4u];
        bool is_null = false;
        const char *val_start = p;

        if (c == '"') {
            bool v_esc = false;
            const char *q = schema_skip_string(p + 1, end, &v_esc);
            tbit = SCHEMA_T_STRING;
            size_t inner = (q >= p + 2 && q[-1] == '"') ? (size_t)(q - p - 2) : 0u;
            if (!v_esc) {
                sample_ptr = p + 1;
                sample_len = inner;
            } else {
                sample_len = cjsonl_unescape_json_str(p + 1, inner, ubuf, SCHEMA_MAX_SAMPLE);
                sample_ptr = ubuf;
            }
            p = q;
        } else if (c == '{') {
            tbit = SCHEMA_T_OBJECT;
            sample_ptr = "{...}";
            sample_len = 5u;
            if (depth + 1u < CJSONL_MAX_DEPTH && path_fits) {
                p = schema_walk_object(s, p + 1, end, path_buf, full_len, depth + 1u, oom_out);
                if (*oom_out) return end;
            } else {
                p = schema_skip_compound(p + 1, end, '{', '}');
            }
        } else if (c == '[') {
            const char *q = schema_skip_compound(p + 1, end, '[', ']');
            tbit = SCHEMA_T_ARRAY;
            sample_ptr = val_start;
            sample_len = (size_t)(q - val_start);
            p = q;
        } else {
            const char *q = p;
            while (q < end && (unsigned char)*q > ' ' && *q != ',' && *q != '}' && *q != ']') {
                q++;
            }
            size_t vlen = (size_t)(q - val_start);
            if ((c >= '0' && c <= '9') || c == '-') {
                bool is_float = false;
                for (size_t i = 0; i < vlen; ++i) {
                    if (val_start[i] == '.' || val_start[i] == 'e' || val_start[i] == 'E') {
                        is_float = true;
                        break;
                    }
                }
                tbit = is_float ? SCHEMA_T_NUMBER : SCHEMA_T_INTEGER;
            } else if ((vlen == 4u && memcmp(val_start, "true", 4u) == 0) ||
                       (vlen == 5u && memcmp(val_start, "false", 5u) == 0)) {
                tbit = SCHEMA_T_BOOLEAN;
            } else if (vlen == 4u && memcmp(val_start, "null", 4u) == 0) {
                tbit = SCHEMA_T_NULL;
                is_null = true;
            }
            sample_ptr = val_start;
            sample_len = vlen;
            p = q;
        }

        if (path_fits && tbit != 0u) {
            schema_slot_t *sl = schema_find_or_insert(s, path_buf, full_len);
            if (sl == nullptr) {
                *oom_out = true;
                return end;
            }
            sl->type_mask |= tbit;
            if (sl->last_rec_id != s->records) {
                sl->last_rec_id = s->records;
                sl->present++;
                if (is_null) sl->nulls++;
            }
            if (sample_ptr != nullptr) {
                schema_store_sample(sl, sample_ptr, sample_len, is_null, s->cur_slice_idx);
            }
        }
    }
    return end;
}

bool cjsonl_schema_ingest_line(cjsonl_schema_t *s, const char *line, size_t len) {
    const char *end = line + len;
    const char *p = schema_skip_ws(line, end);
    if (p >= end || *p != '{') return true; // skip non-object / blank lines

    s->records++;
    char path_buf[SCHEMA_MAX_PATH_LEN + 1u];
    bool oom = false;
    (void)schema_walk_object(s, p + 1, end, path_buf, 0u, 0u, &oom);
    return !oom;
}

bool cjsonl_schema_merge(cjsonl_schema_t *dst, cjsonl_schema_t *src) {
    if (src == nullptr || src->records == 0u) return true;
    dst->records += src->records;
    for (size_t i = 0; i < src->cap; ++i) {
        const schema_slot_t *ss = &src->slots[i];
        if (ss->path == nullptr) continue;
        schema_slot_t *ds = schema_find_or_insert(dst, ss->path, ss->path_len);
        if (ds == nullptr) return false;
        ds->type_mask |= ss->type_mask;
        ds->present += ss->present;
        ds->nulls += ss->nulls;
        if (ss->has_nonnull_sample) {
            if (!ds->has_nonnull_sample || ss->sample_slice_idx < ds->sample_slice_idx) {
                memcpy(ds->sample, ss->sample, (size_t)ss->sample_len + 1u);
                ds->sample_len = ss->sample_len;
                ds->sample_slice_idx = ss->sample_slice_idx;
                ds->has_nonnull_sample = true;
            }
        } else if (!ds->has_nonnull_sample && ss->sample_len > 0u &&
                   (ds->sample_len == 0u || ss->sample_slice_idx < ds->sample_slice_idx)) {
            memcpy(ds->sample, ss->sample, (size_t)ss->sample_len + 1u);
            ds->sample_len = ss->sample_len;
            ds->sample_slice_idx = ss->sample_slice_idx;
        }
    }
    return true;
}

static int cmp_schema_slot_ptr(const void *pa, const void *pb) {
    const schema_slot_t *a = *(const schema_slot_t *const *)pa;
    const schema_slot_t *b = *(const schema_slot_t *const *)pb;
    size_t ml = (a->path_len < b->path_len) ? a->path_len : b->path_len;
    int c = memcmp(a->path, b->path, ml);
    if (c != 0) return c;
    if (a->path_len != b->path_len) return (a->path_len < b->path_len) ? -1 : 1;
    return 0;
}

static void fmt_schema_types_str(uint8_t mask, char *buf, size_t cap) {
    static const struct {
        uint8_t bit;
        const char *name;
    } k_types[7] = {
        {SCHEMA_T_STRING, "string"},   {SCHEMA_T_INTEGER, "integer"},
        {SCHEMA_T_NUMBER, "number"},   {SCHEMA_T_BOOLEAN, "boolean"},
        {SCHEMA_T_NULL, "null"},       {SCHEMA_T_ARRAY, "array"},
        {SCHEMA_T_OBJECT, "object"},
    };
    size_t pos = 0;
    buf[0] = '\0';
    for (size_t i = 0; i < 7u; ++i) {
        if ((mask & k_types[i].bit) != 0u) {
            int n = snprintf(buf + pos, cap - pos, "%s%s", pos > 0 ? "|" : "", k_types[i].name);
            if (n > 0 && pos + (size_t)n < cap) pos += (size_t)n;
        }
    }
}

bool cjsonl_schema_format(const cjsonl_schema_t *s, bool json_mode, ag_buf_t *out) {
    const schema_slot_t **ordered = nullptr;
    size_t n = 0;
    if (s->len > 0u) {
        ordered = (const schema_slot_t **)malloc(s->len * sizeof(const schema_slot_t *));
        if (ordered == nullptr) return false;
        for (size_t i = 0; i < s->cap; ++i) {
            if (s->slots[i].path != nullptr) ordered[n++] = &s->slots[i];
        }
        qsort(ordered, n, sizeof(const schema_slot_t *), cmp_schema_slot_ptr);
    }

    bool ok = true;
    if (json_mode) {
        static const struct {
            uint8_t bit;
            const char *name;
        } k_types[7] = {
            {SCHEMA_T_STRING, "string"},   {SCHEMA_T_INTEGER, "integer"},
            {SCHEMA_T_NUMBER, "number"},   {SCHEMA_T_BOOLEAN, "boolean"},
            {SCHEMA_T_NULL, "null"},       {SCHEMA_T_ARRAY, "array"},
            {SCHEMA_T_OBJECT, "object"},
        };
        ok = ag_buf_append_str(out, "{\"records\":") && ag_buf_append_u64(out, s->records) &&
             ag_buf_append_str(out, ",\"fields\":[");
        for (size_t i = 0; ok && i < n; ++i) {
            const schema_slot_t *sl = ordered[i];
            uint64_t missing = (s->records >= sl->present) ? (s->records - sl->present) : 0u;
            if (i > 0u) ok = ag_buf_append_ch(out, ',');
            ok = ok && ag_buf_append_str(out, "{\"path\":") &&
                 ag_buf_append_json_str(out, sl->path, sl->path_len) &&
                 ag_buf_append_str(out, ",\"types\":[");
            bool first_t = true;
            for (size_t t = 0; ok && t < 7u; ++t) {
                if ((sl->type_mask & k_types[t].bit) != 0u) {
                    if (!first_t) ok = ag_buf_append_ch(out, ',');
                    first_t = false;
                    ok = ok && ag_buf_append_json_str(out, k_types[t].name, strlen(k_types[t].name));
                }
            }
            ok = ok && ag_buf_append_str(out, "],\"present\":") &&
                 ag_buf_append_u64(out, sl->present) &&
                 ag_buf_append_str(out, ",\"nulls\":") && ag_buf_append_u64(out, sl->nulls) &&
                 ag_buf_append_str(out, ",\"missing\":") && ag_buf_append_u64(out, missing) &&
                 ag_buf_append_str(out, ",\"sample\":") &&
                 ag_buf_append_json_str(out, sl->sample, sl->sample_len) &&
                 ag_buf_append_ch(out, '}');
        }
        ok = ok && ag_buf_append_str(out, "]}\n");
        free(ordered);
        return ok;
    }

    // Human-readable table
    size_t w_path = 4u;    // PATH
    size_t w_types = 5u;   // TYPES
    size_t w_pres = 7u;    // PRESENT
    size_t w_nulls = 5u;   // NULLS
    size_t w_miss = 7u;    // MISSING

    char tbuf[128];
    char nbuf[32];
    for (size_t i = 0; i < n; ++i) {
        const schema_slot_t *sl = ordered[i];
        uint64_t missing = (s->records >= sl->present) ? (s->records - sl->present) : 0u;
        if (sl->path_len > w_path) w_path = sl->path_len;
        fmt_schema_types_str(sl->type_mask, tbuf, sizeof(tbuf));
        size_t tl = strlen(tbuf);
        if (tl > w_types) w_types = tl;
        int l1 = snprintf(nbuf, sizeof(nbuf), "%llu", (unsigned long long)sl->present);
        if (l1 > 0 && (size_t)l1 > w_pres) w_pres = (size_t)l1;
        int l2 = snprintf(nbuf, sizeof(nbuf), "%llu", (unsigned long long)sl->nulls);
        if (l2 > 0 && (size_t)l2 > w_nulls) w_nulls = (size_t)l2;
        int l3 = snprintf(nbuf, sizeof(nbuf), "%llu", (unsigned long long)missing);
        if (l3 > 0 && (size_t)l3 > w_miss) w_miss = (size_t)l3;
    }

    ok = ag_buf_append_str(out, "records  ") && ag_buf_append_u64(out, s->records) &&
         ag_buf_append_ch(out, '\n') && ag_buf_append_str(out, "PATH") &&
         append_spaces(out, w_path - 4u + 2u) && ag_buf_append_str(out, "TYPES") &&
         append_spaces(out, w_types - 5u + 2u) && append_spaces(out, w_pres - 7u) &&
         ag_buf_append_str(out, "PRESENT  ") && append_spaces(out, w_nulls - 5u) &&
         ag_buf_append_str(out, "NULLS  ") && append_spaces(out, w_miss - 7u) &&
         ag_buf_append_str(out, "MISSING  SAMPLE\n");

    for (size_t i = 0; ok && i < n; ++i) {
        const schema_slot_t *sl = ordered[i];
        uint64_t missing = (s->records >= sl->present) ? (s->records - sl->present) : 0u;
        fmt_schema_types_str(sl->type_mask, tbuf, sizeof(tbuf));
        size_t tl = strlen(tbuf);
        char b1[32], b2[32], b3[32];
        int l1 = snprintf(b1, sizeof(b1), "%llu", (unsigned long long)sl->present);
        int l2 = snprintf(b2, sizeof(b2), "%llu", (unsigned long long)sl->nulls);
        int l3 = snprintf(b3, sizeof(b3), "%llu", (unsigned long long)missing);
        size_t sl1 = l1 > 0 ? (size_t)l1 : 0u;
        size_t sl2 = l2 > 0 ? (size_t)l2 : 0u;
        size_t sl3 = l3 > 0 ? (size_t)l3 : 0u;

        ok = ag_buf_append(out, sl->path, sl->path_len) &&
             append_spaces(out, w_path - sl->path_len + 2u) && ag_buf_append(out, tbuf, tl) &&
             append_spaces(out, w_types - tl + 2u + (w_pres - sl1)) &&
             ag_buf_append(out, b1, sl1) && append_spaces(out, 2u + (w_nulls - sl2)) &&
             ag_buf_append(out, b2, sl2) && append_spaces(out, 2u + (w_miss - sl3)) &&
             ag_buf_append(out, b3, sl3) && ag_buf_append(out, "  ", 2u) &&
             ag_buf_append(out, sl->sample, sl->sample_len) && ag_buf_append_ch(out, '\n');
    }

    free(ordered);
    return ok;
}
