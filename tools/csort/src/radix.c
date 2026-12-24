#include "csort.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__x86_64__) && (defined(__AVX2__) || defined(__SSE2__))
#include <immintrin.h>
#endif

// ---- SIMD Delimiter Counter ----
size_t csort_simd_count_delim(const char *buf, size_t len, unsigned char delim) {
    size_t count = 0;
    size_t i = 0;

#if defined(__aarch64__)
    uint8x16_t vd = vdupq_n_u8(delim);
    while (i + 64u <= len) {
        uint8x16_t a0 = vdupq_n_u8(0);
        uint8x16_t a1 = vdupq_n_u8(0);
        uint8x16_t a2 = vdupq_n_u8(0);
        uint8x16_t a3 = vdupq_n_u8(0);
        size_t chunk_end = i + 64u * 255u;
        if (chunk_end > len) {
            chunk_end = len - ((len - i) & 63u);
        }
        for (; i < chunk_end; i += 64u) {
            a0 = vsubq_u8(a0, vceqq_u8(vld1q_u8((const uint8_t *)(buf + i)), vd));
            a1 = vsubq_u8(a1, vceqq_u8(vld1q_u8((const uint8_t *)(buf + i + 16u)), vd));
            a2 = vsubq_u8(a2, vceqq_u8(vld1q_u8((const uint8_t *)(buf + i + 32u)), vd));
            a3 = vsubq_u8(a3, vceqq_u8(vld1q_u8((const uint8_t *)(buf + i + 48u)), vd));
        }
        count += (size_t)vaddlvq_u8(a0) + (size_t)vaddlvq_u8(a1) +
                 (size_t)vaddlvq_u8(a2) + (size_t)vaddlvq_u8(a3);
    }
#elif defined(__x86_64__) && defined(__AVX2__)
    __m256i vd = _mm256_set1_epi8((char)delim);
    while (i + 32u <= len) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(buf + i));
        uint32_t m = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, vd));
        count += (size_t)__builtin_popcount(m);
        i += 32u;
    }
#elif defined(__x86_64__) && defined(__SSE2__)
    __m128i vd = _mm_set1_epi8((char)delim);
    while (i + 16u <= len) {
        __m128i v = _mm_loadu_si128((const __m128i *)(buf + i));
        uint32_t m = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(v, vd));
        count += (size_t)__builtin_popcount(m);
        i += 16u;
    }
#endif

    for (; i < len; ++i) {
        if ((unsigned char)buf[i] == delim) {
            count++;
        }
    }
    return count;
}

// ---- Record Comparator Context ----
typedef struct {
    const csort_plan_t *plan;
    const char *base;
    size_t depth;
    bool use_key_prefix;
} cmp_ctx_t;

AG_INLINE bool rec32_lt(csort_rec32_t a, csort_rec32_t b, const cmp_ctx_t *ctx) {
    if (ctx->use_key_prefix && a.key != b.key) {
        return a.key < b.key;
    }
    int c = csort_cmp_lines_tie(ctx->plan, ctx->base + a.off, a.len, ctx->base + b.off, b.len,
                                ctx->depth);
    if (c != 0) return c < 0;
    return a.off < b.off;
}

AG_INLINE bool rec64_lt(csort_rec64_t a, csort_rec64_t b, const cmp_ctx_t *ctx) {
    if (ctx->use_key_prefix && a.key != b.key) {
        return a.key < b.key;
    }
    int c = csort_cmp_lines_tie(ctx->plan, ctx->base + a.off, a.len, ctx->base + b.off, b.len,
                                ctx->depth);
    if (c != 0) return c < 0;
    return a.off < b.off;
}

// ---- Inline Introsort (32-bit offsets) ----
static void insertion_sort32(csort_rec32_t *a, size_t n, const cmp_ctx_t *ctx) {
    for (size_t i = 1u; i < n; ++i) {
        csort_rec32_t v = a[i];
        size_t j = i;
        while (j > 0u && rec32_lt(v, a[j - 1u], ctx)) {
            a[j] = a[j - 1u];
            j--;
        }
        a[j] = v;
    }
}

static void sift_down32(csort_rec32_t *a, size_t root, size_t n, const cmp_ctx_t *ctx) {
    csort_rec32_t v = a[root];
    for (;;) {
        size_t child = (root << 1) + 1u;
        if (child >= n) break;
        if (child + 1u < n && rec32_lt(a[child], a[child + 1u], ctx)) {
            child++;
        }
        if (!rec32_lt(v, a[child], ctx)) break;
        a[root] = a[child];
        root = child;
    }
    a[root] = v;
}

static void heapsort32(csort_rec32_t *a, size_t n, const cmp_ctx_t *ctx) {
    if (n < 2u) return;
    for (size_t i = n >> 1; i > 0u; --i) {
        sift_down32(a, i - 1u, n, ctx);
    }
    for (size_t end = n - 1u; end > 0u; --end) {
        csort_rec32_t tmp = a[0];
        a[0] = a[end];
        a[end] = tmp;
        sift_down32(a, 0u, end, ctx);
    }
}

static void introsort32_impl(csort_rec32_t *a, size_t n, int depth_limit, const cmp_ctx_t *ctx) {
    while (n > 24u) {
        if (depth_limit == 0) {
            heapsort32(a, n, ctx);
            return;
        }
        depth_limit--;

        // Median-of-3 with sentinel placement: a[0] <= a[mid] <= a[n - 1]
        size_t mid = n >> 1;
        if (rec32_lt(a[mid], a[0], ctx)) {
            csort_rec32_t t = a[0]; a[0] = a[mid]; a[mid] = t;
        }
        if (rec32_lt(a[n - 1u], a[0], ctx)) {
            csort_rec32_t t = a[0]; a[0] = a[n - 1u]; a[n - 1u] = t;
        }
        if (rec32_lt(a[n - 1u], a[mid], ctx)) {
            csort_rec32_t t = a[mid]; a[mid] = a[n - 1u]; a[n - 1u] = t;
        }

        // Park pivot at a[n - 2]
        csort_rec32_t pivot = a[mid];
        a[mid] = a[n - 2u];
        a[n - 2u] = pivot;

        size_t i = 0;
        size_t j = n - 2u;
        for (;;) {
            do { i++; } while (rec32_lt(a[i], pivot, ctx));
            do { j--; } while (rec32_lt(pivot, a[j], ctx));
            if (i >= j) break;
            csort_rec32_t t = a[i]; a[i] = a[j]; a[j] = t;
        }
        a[n - 2u] = a[i];
        a[i] = pivot;

        size_t left_n = i;
        size_t right_n = n - i - 1u;
        if (left_n < right_n) {
            introsort32_impl(a, left_n, depth_limit, ctx);
            a += i + 1u;
            n = right_n;
        } else {
            introsort32_impl(a + i + 1u, right_n, depth_limit, ctx);
            n = left_n;
        }
    }
    insertion_sort32(a, n, ctx);
}

static void introsort32(csort_rec32_t *a, size_t n, const cmp_ctx_t *ctx) {
    if (n < 2u) return;
    int depth_limit = 0;
    for (size_t v = n; v > 1u; v >>= 1) {
        depth_limit += 2;
    }
    introsort32_impl(a, n, depth_limit, ctx);
}

// ---- Parallel Chunked Introsort + Parallel Binary-Search Merge (32-bit) ----
typedef struct {
    alignas(AG_CACHE_LINE) csort_rec32_t *data;
    size_t count;
    const cmp_ctx_t *ctx;
} chunk_sort32_task_t;

static void *chunk_sort32_worker(void *arg) {
    chunk_sort32_task_t *t = (chunk_sort32_task_t *)arg;
    introsort32(t->data, t->count, t->ctx);
    return nullptr;
}

static size_t lower_bound32(const csort_rec32_t *a, size_t n, csort_rec32_t target,
                            const cmp_ctx_t *ctx) {
    size_t lo = 0;
    size_t hi = n;
    while (lo < hi) {
        size_t mid = lo + ((hi - lo) >> 1);
        if (rec32_lt(a[mid], target, ctx)) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return lo;
}

static void merge32_serial(const csort_rec32_t *a, size_t na, const csort_rec32_t *b, size_t nb,
                           csort_rec32_t *out, const cmp_ctx_t *ctx) {
    size_t ia = 0;
    size_t ib = 0;
    size_t o = 0;
    while (ia < na && ib < nb) {
        if (rec32_lt(b[ib], a[ia], ctx)) {
            out[o++] = b[ib++];
        } else {
            out[o++] = a[ia++];
        }
    }
    if (ia < na) {
        memcpy(out + o, a + ia, (na - ia) * sizeof(csort_rec32_t));
    } else if (ib < nb) {
        memcpy(out + o, b + ib, (nb - ib) * sizeof(csort_rec32_t));
    }
}

typedef struct {
    alignas(AG_CACHE_LINE) const csort_rec32_t *a;
    size_t na;
    const csort_rec32_t *b;
    size_t nb;
    csort_rec32_t *out;
    const cmp_ctx_t *ctx;
} merge32_task_t;

static void *merge32_worker(void *arg) {
    merge32_task_t *t = (merge32_task_t *)arg;
    merge32_serial(t->a, t->na, t->b, t->nb, t->out, t->ctx);
    return nullptr;
}

static void merge32_parallel(const csort_rec32_t *a, size_t na, const csort_rec32_t *b, size_t nb,
                             csort_rec32_t *out, size_t nthreads, const cmp_ctx_t *ctx) {
    if (nthreads <= 1u || na + nb < 32768u || na < nthreads) {
        merge32_serial(a, na, b, nb, out, ctx);
        return;
    }
    if (nthreads > 64u) nthreads = 64u;

    merge32_task_t tasks[64];
    pthread_t tids[64];
    size_t a_prev = 0;
    size_t b_prev = 0;
    size_t tcount = 0;

    for (size_t t = 0; t < nthreads; ++t) {
        size_t a_next = (t + 1u == nthreads) ? na : ((na * (t + 1u)) / nthreads);
        size_t b_next = (t + 1u == nthreads) ? nb : lower_bound32(b, nb, a[a_next], ctx);
        tasks[tcount].a = a + a_prev;
        tasks[tcount].na = a_next - a_prev;
        tasks[tcount].b = b + b_prev;
        tasks[tcount].nb = b_next - b_prev;
        tasks[tcount].out = out + a_prev + b_prev;
        tasks[tcount].ctx = ctx;
        a_prev = a_next;
        b_prev = b_next;
        tcount++;
    }

    for (size_t t = 1u; t < tcount; ++t) {
        pthread_create(&tids[t], nullptr, merge32_worker, &tasks[t]);
    }
    merge32_worker(&tasks[0]);
    for (size_t t = 1u; t < tcount; ++t) {
        pthread_join(tids[t], nullptr);
    }
}

static void parallel_chunk_sort32(csort_rec32_t *dst, csort_rec32_t *tmp, size_t n, bool in_tmp,
                                  size_t nthreads, const cmp_ctx_t *ctx) {
    csort_rec32_t *src = in_tmp ? tmp : dst;
    if (nthreads <= 1u || n < 8192u) {
        if (in_tmp) {
            memcpy(dst, tmp, n * sizeof(csort_rec32_t));
        }
        introsort32(dst, n, ctx);
        return;
    }
    if (nthreads > 64u) nthreads = 64u;

    size_t bounds[65];
    chunk_sort32_task_t tasks[64];
    pthread_t tids[64];

    for (size_t t = 0; t <= nthreads; ++t) {
        bounds[t] = (n * t) / nthreads;
    }
    for (size_t t = 0; t < nthreads; ++t) {
        tasks[t].data = src + bounds[t];
        tasks[t].count = bounds[t + 1u] - bounds[t];
        tasks[t].ctx = ctx;
    }
    for (size_t t = 1u; t < nthreads; ++t) {
        pthread_create(&tids[t], nullptr, chunk_sort32_worker, &tasks[t]);
    }
    chunk_sort32_worker(&tasks[0]);
    for (size_t t = 1u; t < nthreads; ++t) {
        pthread_join(tids[t], nullptr);
    }

    // Bottom-up pairwise merges ping-ponging between cur and other
    csort_rec32_t *cur = src;
    csort_rec32_t *other = in_tmp ? dst : tmp;
    size_t runs = nthreads;

    while (runs > 1u) {
        size_t new_bounds[65];
        size_t pairs = runs / 2u;
        size_t next_runs = 0;

        if (pairs == 1u && runs == 2u) {
            merge32_parallel(cur + bounds[0], bounds[1] - bounds[0],
                             cur + bounds[1], bounds[2] - bounds[1],
                             other, nthreads, ctx);
            new_bounds[0] = 0;
            new_bounds[1] = n;
            next_runs = 1u;
        } else {
            merge32_task_t mtasks[64];
            for (size_t p = 0; p < pairs; ++p) {
                size_t b0 = bounds[p * 2u];
                size_t b1 = bounds[p * 2u + 1u];
                size_t b2 = bounds[p * 2u + 2u];
                mtasks[p].a = cur + b0;
                mtasks[p].na = b1 - b0;
                mtasks[p].b = cur + b1;
                mtasks[p].nb = b2 - b1;
                mtasks[p].out = other + b0;
                mtasks[p].ctx = ctx;
                new_bounds[next_runs++] = b0;
            }
            if ((runs & 1u) != 0u) {
                size_t last_start = bounds[runs - 1u];
                size_t last_len = n - last_start;
                memcpy(other + last_start, cur + last_start, last_len * sizeof(csort_rec32_t));
                new_bounds[next_runs++] = last_start;
            }
            new_bounds[next_runs] = n;

            for (size_t p = 1u; p < pairs; ++p) {
                pthread_create(&tids[p], nullptr, merge32_worker, &mtasks[p]);
            }
            merge32_worker(&mtasks[0]);
            for (size_t p = 1u; p < pairs; ++p) {
                pthread_join(tids[p], nullptr);
            }
        }

        memcpy(bounds, new_bounds, (next_runs + 1u) * sizeof(size_t));
        runs = next_runs;
        csort_rec32_t *sw = cur;
        cur = other;
        other = sw;
    }

    if (cur != dst) {
        memcpy(dst, cur, n * sizeof(csort_rec32_t));
    }
}

// ---- Serial Recursive Ping-Pong MSD 8-bit Radix Sort ----
static bool bucket_all_equal_key(const csort_plan_t *plan, const char *base,
                                 const csort_rec32_t *src, size_t n, size_t key_idx) {
    const char *a0 = base + src[0].off;
    size_t l0 = src[0].len;
    for (size_t i = 1u; i < n; ++i) {
        if (csort_cmp_key_n(plan, key_idx, a0, l0, base + src[i].off, src[i].len) != 0) {
            return false;
        }
    }
    return true;
}

static void msd_sort32_serial(csort_rec32_t *dst, csort_rec32_t *tmp, size_t n, int shift,
                              size_t depth, size_t key_idx, bool in_tmp, const csort_plan_t *plan,
                              const char *base) {
    csort_rec32_t *src = in_tmp ? tmp : dst;

    if (n <= 48u) {
        if (in_tmp) {
            memcpy(dst, tmp, n * sizeof(csort_rec32_t));
        }
        cmp_ctx_t ctx = {
            .plan = plan,
            .base = base,
            .depth = depth,
            .use_key_prefix = (shift >= 0),
        };
        insertion_sort32(dst, n, &ctx);
        return;
    }

    size_t hist[256];
    while (shift >= 0) {
        memset(hist, 0, sizeof(hist));
        for (size_t i = 0; i < n; ++i) {
            unsigned b = (unsigned)((src[i].key >> shift) & 0xFFULL);
            hist[b]++;
        }
        unsigned first_b = (unsigned)((src[0].key >> shift) & 0xFFULL);
        if (hist[first_b] == n) {
            shift -= 8;
            continue;
        }

        size_t pos[256];
        size_t sum = 0;
        for (size_t b = 0; b < 256u; ++b) {
            pos[b] = sum;
            sum += hist[b];
        }

        csort_rec32_t *other = in_tmp ? dst : tmp;
        for (size_t i = 0; i < n; ++i) {
            unsigned b = (unsigned)((src[i].key >> shift) & 0xFFULL);
            other[pos[b]++] = src[i];
        }

        size_t off = 0;
        for (size_t b = 0; b < 256u; ++b) {
            size_t cnt = hist[b];
            if (cnt == 1u) {
                if (!in_tmp) {
                    dst[off] = tmp[off];
                }
            } else if (cnt > 1u) {
                msd_sort32_serial(dst + off, tmp + off, cnt, shift - 8, depth, key_idx, !in_tmp,
                                  plan, base);
            }
            off += cnt;
        }
        return;
    }

    // All 8 bytes of current key are identical across [0..n)
    csort_fast_mode_t cur_mode = csort_key_fast_mode(plan, key_idx);
    if (cur_mode == CSORT_FAST_LEX && depth < 64u && n >= 64u) {
        size_t next_depth = depth + 8u;
        bool has_more = false;
        for (size_t i = 0; i < n; ++i) {
            src[i].key = csort_pack_lex_at(plan, key_idx, base + src[i].off, src[i].len,
                                           next_depth, &has_more);
        }
        if (has_more) {
            msd_sort32_serial(dst, tmp, n, 56, next_depth, key_idx, in_tmp, plan, base);
            return;
        }
    }

    // Multi-key radix cascade: if all items tie on key_idx, pack and radix-sort key_idx + 1!
    if (key_idx + 1u < plan->cfg.key_count && n >= 64u) {
        csort_fast_mode_t next_mode = csort_key_fast_mode(plan, key_idx + 1u);
        if (next_mode != CSORT_FAST_NONE && bucket_all_equal_key(plan, base, src, n, key_idx)) {
            size_t nk = key_idx + 1u;
            for (size_t i = 0; i < n; ++i) {
                src[i].key = csort_pack_key_n(plan, nk, base + src[i].off, src[i].len);
            }
            msd_sort32_serial(dst, tmp, n, 56, 0u, nk, in_tmp, plan, base);
            return;
        }
    }

    if (in_tmp) {
        memcpy(dst, tmp, n * sizeof(csort_rec32_t));
    }
    cmp_ctx_t ctx = {
        .plan = plan,
        .base = base,
        .depth = depth + 8u,
        .use_key_prefix = false,
    };
    introsort32(dst, n, &ctx);
}

// ---- Parallel Top-Level MSD 8-bit Radix Sort ----
typedef struct {
    alignas(AG_CACHE_LINE) size_t hist[256];
    size_t write_off[256];
    const csort_rec32_t *src;
    csort_rec32_t *other;
    size_t start;
    size_t end;
    int shift;
    const csort_plan_t *plan;
    const char *base;
    size_t next_depth;
    size_t key_idx;
    bool has_more;
} par_radix_worker_t;

static void *par_hist_fn(void *arg) {
    par_radix_worker_t *w = (par_radix_worker_t *)arg;
    memset(w->hist, 0, sizeof(w->hist));
    int shift = w->shift;
    const csort_rec32_t *src = w->src;
    for (size_t i = w->start; i < w->end; ++i) {
        unsigned b = (unsigned)((src[i].key >> shift) & 0xFFULL);
        w->hist[b]++;
    }
    return nullptr;
}

static void *par_scatter_fn(void *arg) {
    par_radix_worker_t *w = (par_radix_worker_t *)arg;
    int shift = w->shift;
    const csort_rec32_t *src = w->src;
    csort_rec32_t *other = w->other;
    size_t *wo = w->write_off;
    for (size_t i = w->start; i < w->end; ++i) {
        unsigned b = (unsigned)((src[i].key >> shift) & 0xFFULL);
        other[wo[b]++] = src[i];
    }
    return nullptr;
}

static void *par_repack_fn(void *arg) {
    par_radix_worker_t *w = (par_radix_worker_t *)arg;
    csort_rec32_t *src = (csort_rec32_t *)w->other;
    bool any = false;
    for (size_t i = w->start; i < w->end; ++i) {
        src[i].key = csort_pack_lex_at(w->plan, w->key_idx, w->base + src[i].off, src[i].len,
                                       w->next_depth, &any);
    }
    w->has_more = any;
    return nullptr;
}

static void *par_pack_key_fn(void *arg) {
    par_radix_worker_t *w = (par_radix_worker_t *)arg;
    csort_rec32_t *src = (csort_rec32_t *)w->other;
    for (size_t i = w->start; i < w->end; ++i) {
        src[i].key = csort_pack_key_n(w->plan, w->key_idx, w->base + src[i].off, src[i].len);
    }
    return nullptr;
}

typedef struct {
    csort_rec32_t *dst;
    csort_rec32_t *tmp;
    const size_t *b_off;
    const size_t *b_cnt;
    size_t skip_bucket; // 256 if none
    int next_shift;
    size_t depth;
    size_t key_idx;
    bool child_in_tmp;
    const csort_plan_t *plan;
    const char *base;
    alignas(AG_CACHE_LINE) atomic_size_t next_bucket;
} bucket_pool_t;

static void *bucket_pool_worker(void *arg) {
    bucket_pool_t *pool = (bucket_pool_t *)arg;
    for (;;) {
        size_t b = atomic_fetch_add_explicit(&pool->next_bucket, 1u, memory_order_relaxed);
        if (b >= 256u) break;
        if (b == pool->skip_bucket) continue;
        size_t cnt = pool->b_cnt[b];
        if (cnt == 0u) continue;
        size_t off = pool->b_off[b];
        if (cnt == 1u) {
            if (pool->child_in_tmp) {
                pool->dst[off] = pool->tmp[off];
            }
        } else {
            msd_sort32_serial(pool->dst + off, pool->tmp + off, cnt, pool->next_shift, pool->depth,
                              pool->key_idx, pool->child_in_tmp, pool->plan, pool->base);
        }
    }
    return nullptr;
}

static void msd_sort32_parallel(csort_rec32_t *dst, csort_rec32_t *tmp, size_t n, int shift,
                                size_t depth, size_t key_idx, bool in_tmp, size_t nthreads,
                                const csort_plan_t *plan, const char *base,
                                const size_t *precomp_local_hist, const size_t *precomp_bounds,
                                size_t precomp_nt) {
    if (nthreads <= 1u || n < 16384u) {
        msd_sort32_serial(dst, tmp, n, shift, depth, key_idx, in_tmp, plan, base);
        return;
    }
    if (nthreads > 64u) nthreads = 64u;

    csort_rec32_t *src = in_tmp ? tmp : dst;
    par_radix_worker_t *workers =
        (par_radix_worker_t *)calloc(nthreads, sizeof(par_radix_worker_t));
    if (workers == nullptr) {
        msd_sort32_serial(dst, tmp, n, shift, depth, key_idx, in_tmp, plan, base);
        return;
    }

    bool use_precomp = (precomp_local_hist != nullptr && precomp_bounds != nullptr &&
                        precomp_nt == nthreads && shift == 56);

    pthread_t tids[64];
    for (size_t t = 0; t < nthreads; ++t) {
        if (use_precomp) {
            workers[t].start = precomp_bounds[t];
            workers[t].end = precomp_bounds[t + 1u];
        } else {
            workers[t].start = (n * t) / nthreads;
            workers[t].end = (n * (t + 1u)) / nthreads;
        }
        workers[t].src = src;
        workers[t].plan = plan;
        workers[t].base = base;
        workers[t].key_idx = key_idx;
    }

    size_t global_hist[256];

    while (shift >= 0) {
        if (use_precomp) {
            for (size_t t = 0; t < nthreads; ++t) {
                memcpy(workers[t].hist, precomp_local_hist + t * 256u, 256u * sizeof(size_t));
            }
            use_precomp = false;
        } else {
            for (size_t t = 0; t < nthreads; ++t) {
                workers[t].shift = shift;
            }
            for (size_t t = 1u; t < nthreads; ++t) {
                pthread_create(&tids[t], nullptr, par_hist_fn, &workers[t]);
            }
            par_hist_fn(&workers[0]);
            for (size_t t = 1u; t < nthreads; ++t) {
                pthread_join(tids[t], nullptr);
            }
        }

        memset(global_hist, 0, sizeof(global_hist));
        for (size_t t = 0; t < nthreads; ++t) {
            for (size_t b = 0; b < 256u; ++b) {
                global_hist[b] += workers[t].hist[b];
            }
        }

        unsigned first_b = (unsigned)((src[0].key >> shift) & 0xFFULL);
        if (global_hist[first_b] == n) {
            shift -= 8;
            continue;
        }

        // Compute disjoint per-thread write offsets for lock-free parallel scatter
        size_t b_off[256];
        size_t sum = 0;
        size_t giant_bucket = 256u;
        for (size_t b = 0; b < 256u; ++b) {
            b_off[b] = sum;
            size_t cur_off = sum;
            for (size_t t = 0; t < nthreads; ++t) {
                workers[t].write_off[b] = cur_off;
                cur_off += workers[t].hist[b];
            }
            if (global_hist[b] > (n >> 1) && global_hist[b] >= 65536u) {
                giant_bucket = b;
            }
            sum += global_hist[b];
        }

        csort_rec32_t *other = in_tmp ? dst : tmp;
        for (size_t t = 0; t < nthreads; ++t) {
            workers[t].shift = shift;
            workers[t].other = other;
        }
        for (size_t t = 1u; t < nthreads; ++t) {
            pthread_create(&tids[t], nullptr, par_scatter_fn, &workers[t]);
        }
        par_scatter_fn(&workers[0]);
        for (size_t t = 1u; t < nthreads; ++t) {
            pthread_join(tids[t], nullptr);
        }

        free(workers);

        // Sort all non-giant buckets in parallel via dynamic work stealing
        bucket_pool_t pool;
        pool.dst = dst;
        pool.tmp = tmp;
        pool.b_off = b_off;
        pool.b_cnt = global_hist;
        pool.skip_bucket = giant_bucket;
        pool.next_shift = shift - 8;
        pool.depth = depth;
        pool.key_idx = key_idx;
        pool.child_in_tmp = !in_tmp;
        pool.plan = plan;
        pool.base = base;
        atomic_init(&pool.next_bucket, 0u);

        for (size_t t = 1u; t < nthreads; ++t) {
            pthread_create(&tids[t], nullptr, bucket_pool_worker, &pool);
        }
        bucket_pool_worker(&pool);
        for (size_t t = 1u; t < nthreads; ++t) {
            pthread_join(tids[t], nullptr);
        }

        // If one dominant bucket held > 50% of records, recurse in parallel across all threads
        if (giant_bucket < 256u) {
            size_t goff = b_off[giant_bucket];
            size_t gcnt = global_hist[giant_bucket];
            msd_sort32_parallel(dst + goff, tmp + goff, gcnt, shift - 8, depth, key_idx, !in_tmp,
                                nthreads, plan, base, nullptr, nullptr, 0u);
        }
        return;
    }

    // All 8 bytes of current key are identical across all `n` records
    csort_fast_mode_t cur_mode = csort_key_fast_mode(plan, key_idx);
    if (cur_mode == CSORT_FAST_LEX && depth < 64u) {
        size_t next_depth = depth + 8u;
        for (size_t t = 0; t < nthreads; ++t) {
            workers[t].other = src;
            workers[t].next_depth = next_depth;
            workers[t].key_idx = key_idx;
            workers[t].has_more = false;
        }
        for (size_t t = 1u; t < nthreads; ++t) {
            pthread_create(&tids[t], nullptr, par_repack_fn, &workers[t]);
        }
        par_repack_fn(&workers[0]);
        for (size_t t = 1u; t < nthreads; ++t) {
            pthread_join(tids[t], nullptr);
        }
        bool any_more = false;
        for (size_t t = 0; t < nthreads; ++t) {
            if (workers[t].has_more) any_more = true;
        }
        if (any_more) {
            free(workers);
            msd_sort32_parallel(dst, tmp, n, 56, next_depth, key_idx, in_tmp, nthreads, plan, base,
                                nullptr, nullptr, 0u);
            return;
        }
    }

    // Multi-key parallel radix cascade to key_idx + 1
    if (key_idx + 1u < plan->cfg.key_count) {
        csort_fast_mode_t next_mode = csort_key_fast_mode(plan, key_idx + 1u);
        if (next_mode != CSORT_FAST_NONE && bucket_all_equal_key(plan, base, src, n, key_idx)) {
            size_t nk = key_idx + 1u;
            for (size_t t = 0; t < nthreads; ++t) {
                workers[t].other = src;
                workers[t].key_idx = nk;
            }
            for (size_t t = 1u; t < nthreads; ++t) {
                pthread_create(&tids[t], nullptr, par_pack_key_fn, &workers[t]);
            }
            par_pack_key_fn(&workers[0]);
            for (size_t t = 1u; t < nthreads; ++t) {
                pthread_join(tids[t], nullptr);
            }
            free(workers);
            msd_sort32_parallel(dst, tmp, n, 56, 0u, nk, in_tmp, nthreads, plan, base, nullptr,
                                nullptr, 0u);
            return;
        }
    }

    free(workers);

    cmp_ctx_t ctx = {
        .plan = plan,
        .base = base,
        .depth = depth + 8u,
        .use_key_prefix = false,
    };
    parallel_chunk_sort32(dst, tmp, n, in_tmp, nthreads, &ctx);
}

// ---- SIMD Parallel Line Indexer (32-bit offsets) ----
typedef struct {
    alignas(AG_CACHE_LINE) const char *base;
    size_t chunk_start;
    size_t chunk_end;
    size_t total_len;
    unsigned char delim;
    size_t line_count;
    csort_rec32_t *out_recs;
    size_t out_offset;
    const csort_plan_t *plan;
    size_t *local_hist; // optional 256-entry top-byte histogram
} idx32_worker_t;

static void *idx32_count_fn(void *arg) {
    idx32_worker_t *w = (idx32_worker_t *)arg;
    size_t clen = w->chunk_end - w->chunk_start;
    size_t cnt = csort_simd_count_delim(w->base + w->chunk_start, clen, w->delim);
    // Final chunk might have a trailing unterminated line
    if (w->chunk_end == w->total_len && clen > 0u &&
        (unsigned char)w->base[w->chunk_end - 1u] != w->delim) {
        cnt++;
    }
    w->line_count = cnt;
    return nullptr;
}

AG_INLINE void emit_rec32(csort_rec32_t *out, size_t *idx, const csort_plan_t *plan,
                          const char *base, size_t line_start, size_t line_len,
                          size_t *local_hist) {
    uint64_t k = (plan->fast_mode != CSORT_FAST_NONE)
                     ? csort_pack_key0(plan, base + line_start, line_len)
                     : 0ULL;
    out[*idx].key = k;
    out[*idx].off = (uint32_t)line_start;
    out[*idx].len = (uint32_t)line_len;
    (*idx)++;
    if (local_hist != nullptr) {
        local_hist[(unsigned)(k >> 56)]++;
    }
}

static void *idx32_fill_fn(void *arg) {
    idx32_worker_t *w = (idx32_worker_t *)arg;
    const char *base = w->base;
    size_t pos = w->chunk_start;
    size_t end = w->chunk_end;
    unsigned char delim = w->delim;
    csort_rec32_t *out = w->out_recs;
    size_t idx = w->out_offset;
    const csort_plan_t *plan = w->plan;
    size_t *hist = w->local_hist;
    if (hist != nullptr) {
        memset(hist, 0, 256u * sizeof(size_t));
    }

    size_t line_start = pos;

#if defined(__aarch64__) && (!defined(__BYTE_ORDER__) || __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
    uint8x16_t vd = vdupq_n_u8(delim);
    while (pos + 16u <= end) {
        uint8x16_t v = vld1q_u8((const uint8_t *)(base + pos));
        uint8x16_t eq = vceqq_u8(v, vd);
        uint8x8_t nib = vshrn_n_u16(vreinterpretq_u16_u8(eq), 4);
        uint64_t mask = vget_lane_u64(vreinterpret_u64_u8(nib), 0);
        while (mask != 0ULL) {
            unsigned bit = (unsigned)__builtin_ctzll(mask) >> 2;
            size_t dpos = pos + (size_t)bit;
            emit_rec32(out, &idx, plan, base, line_start, dpos - line_start, hist);
            line_start = dpos + 1u;
            mask &= ~(0xFULL << (bit << 2));
        }
        pos += 16u;
    }
#elif defined(__x86_64__) && defined(__AVX2__)
    __m256i vd = _mm256_set1_epi8((char)delim);
    while (pos + 32u <= end) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(base + pos));
        uint32_t mask = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, vd));
        while (mask != 0u) {
            unsigned bit = (unsigned)__builtin_ctz(mask);
            size_t dpos = pos + (size_t)bit;
            emit_rec32(out, &idx, plan, base, line_start, dpos - line_start, hist);
            line_start = dpos + 1u;
            mask &= mask - 1u;
        }
        pos += 32u;
    }
#elif defined(__x86_64__) && defined(__SSE2__)
    __m128i vd = _mm_set1_epi8((char)delim);
    while (pos + 16u <= end) {
        __m128i v = _mm_loadu_si128((const __m128i *)(base + pos));
        uint32_t mask = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(v, vd));
        while (mask != 0u) {
            unsigned bit = (unsigned)__builtin_ctz(mask);
            size_t dpos = pos + (size_t)bit;
            emit_rec32(out, &idx, plan, base, line_start, dpos - line_start, hist);
            line_start = dpos + 1u;
            mask &= mask - 1u;
        }
        pos += 16u;
    }
#endif

    // Scalar tail / portable memchr loop
    while (pos < end) {
        const char *hit = (const char *)memchr(base + pos, (int)delim, end - pos);
        if (hit == nullptr) {
            break;
        }
        size_t dpos = (size_t)(hit - base);
        emit_rec32(out, &idx, plan, base, line_start, dpos - line_start, hist);
        line_start = dpos + 1u;
        pos = line_start;
    }

    if (end == w->total_len && line_start < end) {
        emit_rec32(out, &idx, plan, base, line_start, end - line_start, hist);
    }
    return nullptr;
}

bool csort_index_and_sort32(const csort_plan_t *plan, const char *buf, size_t len,
                            csort_rec32_t **recs_out, size_t *count_out) {
    *recs_out = nullptr;
    *count_out = 0u;
    if (len == 0u) {
        return true;
    }

    size_t nt = plan->num_threads;
    if (nt > 64u) nt = 64u;
    if (len < 256u * 1024u) nt = 1u;

    // Partition buffer into `nt` chunks aligned on delimiter boundaries
    idx32_worker_t workers[64];
    pthread_t tids[64];
    size_t actual_nt = 0;
    size_t prev_end = 0;

    for (size_t t = 0; t < nt && prev_end < len; ++t) {
        size_t target = (t + 1u == nt) ? len : ((len * (t + 1u)) / nt);
        size_t cend = target;
        if (cend < len) {
            const char *hit = (const char *)memchr(buf + cend, (int)plan->cfg.delim, len - cend);
            cend = (hit != nullptr) ? ((size_t)(hit - buf) + 1u) : len;
        }
        if (cend <= prev_end) continue;
        workers[actual_nt].base = buf;
        workers[actual_nt].chunk_start = prev_end;
        workers[actual_nt].chunk_end = cend;
        workers[actual_nt].total_len = len;
        workers[actual_nt].delim = plan->cfg.delim;
        workers[actual_nt].line_count = 0;
        workers[actual_nt].out_recs = nullptr;
        workers[actual_nt].out_offset = 0;
        workers[actual_nt].plan = plan;
        workers[actual_nt].local_hist = nullptr;
        prev_end = cend;
        actual_nt++;
    }

    // Pass 1: Parallel SIMD delimiter count
    for (size_t t = 1u; t < actual_nt; ++t) {
        pthread_create(&tids[t], nullptr, idx32_count_fn, &workers[t]);
    }
    idx32_count_fn(&workers[0]);
    for (size_t t = 1u; t < actual_nt; ++t) {
        pthread_join(tids[t], nullptr);
    }

    size_t total_lines = 0;
    size_t line_bounds[65];
    for (size_t t = 0; t < actual_nt; ++t) {
        workers[t].out_offset = total_lines;
        line_bounds[t] = total_lines;
        if (ckd_add(&total_lines, total_lines, workers[t].line_count)) {
            return false;
        }
    }
    line_bounds[actual_nt] = total_lines;
    if (total_lines == 0u) {
        return true;
    }

    size_t rec_bytes = 0;
    if (ckd_mul(&rec_bytes, total_lines, sizeof(csort_rec32_t))) {
        return false;
    }
    csort_rec32_t *recs = (csort_rec32_t *)malloc(rec_bytes);
    if (recs == nullptr) {
        return false;
    }

    // Optional precomputed top-byte histograms for parallel radix sort
    bool want_precomp = (plan->fast_mode != CSORT_FAST_NONE && actual_nt > 1u &&
                         total_lines >= 16384u);
    size_t *precomp_hists = nullptr;
    if (want_precomp) {
        precomp_hists = (size_t *)calloc(actual_nt * 256u, sizeof(size_t));
    }

    // Pass 2: Parallel SIMD line indexing + inline 8-byte key packing
    for (size_t t = 0; t < actual_nt; ++t) {
        workers[t].out_recs = recs;
        workers[t].local_hist = (precomp_hists != nullptr) ? (precomp_hists + t * 256u) : nullptr;
    }
    for (size_t t = 1u; t < actual_nt; ++t) {
        pthread_create(&tids[t], nullptr, idx32_fill_fn, &workers[t]);
    }
    idx32_fill_fn(&workers[0]);
    for (size_t t = 1u; t < actual_nt; ++t) {
        pthread_join(tids[t], nullptr);
    }

    if (total_lines < 2u) {
        free(precomp_hists);
        *recs_out = recs;
        *count_out = total_lines;
        return true;
    }

    // Determine effective thread count for sorting phase
    size_t sort_nt = plan->num_threads;
    if (total_lines < 4096u) {
        sort_nt = 1u;
    } else if (total_lines < 32768u && sort_nt > 4u) {
        sort_nt = 4u;
    }
    if (precomp_hists != nullptr && sort_nt != actual_nt) {
        // Only reuse precomputed per-thread histograms if thread count matches
        free(precomp_hists);
        precomp_hists = nullptr;
    }

    csort_rec32_t *tmp = (csort_rec32_t *)malloc(rec_bytes);
    if (tmp == nullptr) {
        // Fallback to in-place introsort if auxiliary buffer cannot be allocated
        free(precomp_hists);
        cmp_ctx_t ctx = {
            .plan = plan,
            .base = buf,
            .depth = 0u,
            .use_key_prefix = (plan->fast_mode != CSORT_FAST_NONE),
        };
        introsort32(recs, total_lines, &ctx);
        *recs_out = recs;
        *count_out = total_lines;
        return true;
    }

    if (plan->fast_mode != CSORT_FAST_NONE) {
        if (sort_nt > 1u && total_lines >= 16384u) {
            msd_sort32_parallel(recs, tmp, total_lines, 56, 0u, 0u, false, sort_nt, plan, buf,
                                precomp_hists, line_bounds, actual_nt);
        } else {
            msd_sort32_serial(recs, tmp, total_lines, 56, 0u, 0u, false, plan, buf);
        }
    } else {
        cmp_ctx_t ctx = {
            .plan = plan,
            .base = buf,
            .depth = 0u,
            .use_key_prefix = false,
        };
        parallel_chunk_sort32(recs, tmp, total_lines, false, sort_nt, &ctx);
    }

    free(tmp);
    free(precomp_hists);
    *recs_out = recs;
    *count_out = total_lines;
    return true;
}

// ---- 64-bit Offset Fallback for Single Buffers > 4 GiB ----
static void insertion_sort64(csort_rec64_t *a, size_t n, const cmp_ctx_t *ctx) {
    for (size_t i = 1u; i < n; ++i) {
        csort_rec64_t v = a[i];
        size_t j = i;
        while (j > 0u && rec64_lt(v, a[j - 1u], ctx)) {
            a[j] = a[j - 1u];
            j--;
        }
        a[j] = v;
    }
}

static void sift_down64(csort_rec64_t *a, size_t root, size_t n, const cmp_ctx_t *ctx) {
    csort_rec64_t v = a[root];
    for (;;) {
        size_t child = (root << 1) + 1u;
        if (child >= n) break;
        if (child + 1u < n && rec64_lt(a[child], a[child + 1u], ctx)) {
            child++;
        }
        if (!rec64_lt(v, a[child], ctx)) break;
        a[root] = a[child];
        root = child;
    }
    a[root] = v;
}

static void heapsort64(csort_rec64_t *a, size_t n, const cmp_ctx_t *ctx) {
    if (n < 2u) return;
    for (size_t i = n >> 1; i > 0u; --i) {
        sift_down64(a, i - 1u, n, ctx);
    }
    for (size_t end = n - 1u; end > 0u; --end) {
        csort_rec64_t tmp = a[0];
        a[0] = a[end];
        a[end] = tmp;
        sift_down64(a, 0u, end, ctx);
    }
}

static void introsort64_impl(csort_rec64_t *a, size_t n, int depth_limit, const cmp_ctx_t *ctx) {
    while (n > 24u) {
        if (depth_limit == 0) {
            heapsort64(a, n, ctx);
            return;
        }
        depth_limit--;
        size_t mid = n >> 1;
        if (rec64_lt(a[mid], a[0], ctx)) {
            csort_rec64_t t = a[0]; a[0] = a[mid]; a[mid] = t;
        }
        if (rec64_lt(a[n - 1u], a[0], ctx)) {
            csort_rec64_t t = a[0]; a[0] = a[n - 1u]; a[n - 1u] = t;
        }
        if (rec64_lt(a[n - 1u], a[mid], ctx)) {
            csort_rec64_t t = a[mid]; a[mid] = a[n - 1u]; a[n - 1u] = t;
        }
        csort_rec64_t pivot = a[mid];
        a[mid] = a[n - 2u];
        a[n - 2u] = pivot;
        size_t i = 0;
        size_t j = n - 2u;
        for (;;) {
            do { i++; } while (rec64_lt(a[i], pivot, ctx));
            do { j--; } while (rec64_lt(pivot, a[j], ctx));
            if (i >= j) break;
            csort_rec64_t t = a[i]; a[i] = a[j]; a[j] = t;
        }
        a[n - 2u] = a[i];
        a[i] = pivot;
        size_t left_n = i;
        size_t right_n = n - i - 1u;
        if (left_n < right_n) {
            introsort64_impl(a, left_n, depth_limit, ctx);
            a += i + 1u;
            n = right_n;
        } else {
            introsort64_impl(a + i + 1u, right_n, depth_limit, ctx);
            n = left_n;
        }
    }
    insertion_sort64(a, n, ctx);
}

static void introsort64(csort_rec64_t *a, size_t n, const cmp_ctx_t *ctx) {
    if (n < 2u) return;
    int depth_limit = 0;
    for (size_t v = n; v > 1u; v >>= 1) {
        depth_limit += 2;
    }
    introsort64_impl(a, n, depth_limit, ctx);
}

bool csort_index_and_sort64(const csort_plan_t *plan, const char *buf, size_t len,
                            csort_rec64_t **recs_out, size_t *count_out) {
    *recs_out = nullptr;
    *count_out = 0u;
    if (len == 0u) return true;

    size_t total_lines = csort_simd_count_delim(buf, len, plan->cfg.delim);
    if ((unsigned char)buf[len - 1u] != plan->cfg.delim) {
        total_lines++;
    }
    if (total_lines == 0u) return true;

    size_t rec_bytes = 0;
    if (ckd_mul(&rec_bytes, total_lines, sizeof(csort_rec64_t))) {
        return false;
    }
    csort_rec64_t *recs = (csort_rec64_t *)malloc(rec_bytes);
    if (recs == nullptr) return false;

    size_t idx = 0;
    size_t line_start = 0;
    while (line_start < len) {
        const char *hit =
            (const char *)memchr(buf + line_start, (int)plan->cfg.delim, len - line_start);
        size_t dpos = (hit != nullptr) ? (size_t)(hit - buf) : len;
        size_t llen = dpos - line_start;
        recs[idx].key = (plan->fast_mode != CSORT_FAST_NONE)
                            ? csort_pack_key0(plan, buf + line_start, llen)
                            : 0ULL;
        recs[idx].off = (uint64_t)line_start;
        recs[idx].len = (uint64_t)llen;
        idx++;
        line_start = (hit != nullptr) ? (dpos + 1u) : len;
    }

    cmp_ctx_t ctx = {
        .plan = plan,
        .base = buf,
        .depth = 0u,
        .use_key_prefix = (plan->fast_mode != CSORT_FAST_NONE),
    };
    introsort64(recs, idx, &ctx);
    *recs_out = recs;
    *count_out = idx;
    return true;
}
