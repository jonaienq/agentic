#include "csort.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

#if defined(__APPLE__)
#include <pthread/qos.h>
#endif

#if defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__x86_64__)
#include <immintrin.h>
#endif

#if defined(__x86_64__)
#if defined(__AVX512F__) && defined(__AVX512BW__)
#define CSORT_X86_STATIC_AVX512 1
#define CSORT_TARGET_AVX512
#elif defined(__AVX2__)
#define CSORT_X86_STATIC_AVX2 1
#define CSORT_TARGET_AVX2
#else
#define CSORT_X86_DISPATCH 1
#define CSORT_TARGET_AVX2 __attribute__((target("avx2,popcnt"), noinline))
#define CSORT_TARGET_AVX512 __attribute__((target("avx512f,avx512bw,popcnt"), noinline))

enum : uint32_t {
    CSORT_X86_INIT = 1u << 0,
    CSORT_X86_AVX2 = 1u << 1,
    CSORT_X86_AVX512BW = 1u << 2,
};

static _Atomic uint32_t g_csort_x86_caps = 0;

static inline void csort_cpuid(uint32_t leaf, uint32_t subleaf, uint32_t *eax, uint32_t *ebx,
                               uint32_t *ecx, uint32_t *edx) {
    __asm__ volatile("cpuid"
                     : "=a"(*eax), "=b"(*ebx), "=c"(*ecx), "=d"(*edx)
                     : "a"(leaf), "c"(subleaf));
}

static inline uint64_t csort_xgetbv0(void) {
    uint32_t eax = 0;
    uint32_t edx = 0;
    __asm__ volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0u));
    return ((uint64_t)edx << 32) | eax;
}

static uint32_t csort_x86_detect_caps(void) {
    uint32_t c = atomic_load_explicit(&g_csort_x86_caps, memory_order_relaxed);
    if (AG_LIKELY(c != 0u)) {
        return c;
    }
    uint32_t caps = CSORT_X86_INIT;
    uint32_t eax = 0, ebx = 0, ecx = 0, edx = 0;
    csort_cpuid(0u, 0u, &eax, &ebx, &ecx, &edx);
    if (eax >= 7u) {
        csort_cpuid(1u, 0u, &eax, &ebx, &ecx, &edx);
        bool popcnt = (ecx & (1u << 23)) != 0u;
        bool osxsave = (ecx & (1u << 27)) != 0u;
        bool avx = (ecx & (1u << 28)) != 0u;
        if (popcnt && osxsave && avx) {
            uint64_t xcr0 = csort_xgetbv0();
            bool ymm_ok = (xcr0 & 0x6ULL) == 0x6ULL;
            bool zmm_ok = (xcr0 & 0xE6ULL) == 0xE6ULL;
            csort_cpuid(7u, 0u, &eax, &ebx, &ecx, &edx);
            if (ymm_ok && (ebx & (1u << 5)) != 0u) {
                caps |= CSORT_X86_AVX2;
            }
            if (zmm_ok && (ebx & (1u << 16)) != 0u && (ebx & (1u << 30)) != 0u) {
                caps |= CSORT_X86_AVX512BW;
            }
        }
    }
    atomic_store_explicit(&g_csort_x86_caps, caps, memory_order_relaxed);
    return caps;
}
#endif
#endif

AG_INLINE void cpu_relax(void) {
#if defined(__aarch64__)
    __asm__ volatile("yield" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#endif
}

// ---- Persistent Reusable Worker Pool with macOS P-Core QoS ----
struct csort_pool {
    size_t nthreads;
    pthread_t tids[64];
    pthread_mutex_t mu;
    pthread_cond_t cv_work;
    pthread_cond_t cv_done;

    csort_task_fn fn;
    void *args_base;
    size_t arg_stride;
    size_t active_count;

    alignas(AG_CACHE_LINE) atomic_uint_fast64_t gen;
    alignas(AG_CACHE_LINE) atomic_size_t remaining;
    alignas(AG_CACHE_LINE) atomic_size_t sleepers;
    alignas(AG_CACHE_LINE) atomic_bool main_sleeping;
    alignas(AG_CACHE_LINE) atomic_bool shutdown;
};

typedef struct {
    csort_pool_t *pool;
    size_t worker_id; // 1 .. nthreads-1
} pool_worker_arg_t;

static void *pool_worker_main(void *arg) {
    pool_worker_arg_t *wa = (pool_worker_arg_t *)arg;
    csort_pool_t *pool = wa->pool;
    size_t id = wa->worker_id;
    free(wa);

    uint64_t my_gen = 0;
    for (;;) {
        // Brief adaptive spin to avoid condvar syscall latency between consecutive passes
        uint64_t g = atomic_load_explicit(&pool->gen, memory_order_acquire);
        if (g == my_gen) {
            for (int spin = 0; spin < 512; ++spin) {
                cpu_relax();
                g = atomic_load_explicit(&pool->gen, memory_order_acquire);
                if (g != my_gen || atomic_load_explicit(&pool->shutdown, memory_order_acquire)) {
                    break;
                }
            }
        }
        if (g == my_gen) {
            pthread_mutex_lock(&pool->mu);
            atomic_fetch_add_explicit(&pool->sleepers, 1u, memory_order_seq_cst);
            while ((g = atomic_load_explicit(&pool->gen, memory_order_seq_cst)) == my_gen &&
                   !atomic_load_explicit(&pool->shutdown, memory_order_seq_cst)) {
                pthread_cond_wait(&pool->cv_work, &pool->mu);
            }
            atomic_fetch_sub_explicit(&pool->sleepers, 1u, memory_order_relaxed);
            pthread_mutex_unlock(&pool->mu);
        }

        if (atomic_load_explicit(&pool->shutdown, memory_order_acquire)) {
            break;
        }
        my_gen = g;

        if (id < pool->active_count) {
            pool->fn((char *)pool->args_base + id * pool->arg_stride);
        }

        if (atomic_fetch_sub_explicit(&pool->remaining, 1u, memory_order_seq_cst) == 1u) {
            if (atomic_load_explicit(&pool->main_sleeping, memory_order_seq_cst)) {
                pthread_mutex_lock(&pool->mu);
                pthread_cond_signal(&pool->cv_done);
                pthread_mutex_unlock(&pool->mu);
            }
        }
    }
    return nullptr;
}

csort_pool_t *csort_pool_create(size_t num_threads) {
    if (num_threads <= 1u) {
        return nullptr;
    }
    if (num_threads > 64u) {
        num_threads = 64u;
    }
    void *pool_raw = nullptr;
    if (posix_memalign(&pool_raw, AG_CACHE_LINE, sizeof(csort_pool_t)) != 0 ||
        pool_raw == nullptr) {
        return nullptr;
    }
    memset(pool_raw, 0, sizeof(csort_pool_t));
    csort_pool_t *pool = (csort_pool_t *)pool_raw;
    pthread_mutex_init(&pool->mu, nullptr);
    pthread_cond_init(&pool->cv_work, nullptr);
    pthread_cond_init(&pool->cv_done, nullptr);
    atomic_init(&pool->gen, 0u);
    atomic_init(&pool->remaining, 0u);
    atomic_init(&pool->sleepers, 0u);
    atomic_init(&pool->main_sleeping, false);
    atomic_init(&pool->shutdown, false);

    pthread_attr_t attr;
    pthread_attr_init(&attr);
#if defined(__APPLE__)
    (void)pthread_attr_set_qos_class_np(&attr, QOS_CLASS_USER_INITIATED, 0);
#endif

    size_t spawned = 1u;
    for (size_t t = 1u; t < num_threads; ++t) {
        pool_worker_arg_t *wa = (pool_worker_arg_t *)malloc(sizeof(pool_worker_arg_t));
        if (wa == nullptr) break;
        wa->pool = pool;
        wa->worker_id = t;
        if (pthread_create(&pool->tids[t], &attr, pool_worker_main, wa) != 0) {
            free(wa);
            break;
        }
        spawned++;
    }
    pthread_attr_destroy(&attr);
    pool->nthreads = spawned;

    if (spawned <= 1u) {
        pthread_cond_destroy(&pool->cv_done);
        pthread_cond_destroy(&pool->cv_work);
        pthread_mutex_destroy(&pool->mu);
        free(pool);
        return nullptr;
    }
    return pool;
}

void csort_pool_destroy(csort_pool_t *pool) {
    if (pool == nullptr) return;
    pthread_mutex_lock(&pool->mu);
    atomic_store_explicit(&pool->shutdown, true, memory_order_seq_cst);
    pthread_cond_broadcast(&pool->cv_work);
    pthread_mutex_unlock(&pool->mu);

    for (size_t t = 1u; t < pool->nthreads; ++t) {
        pthread_join(pool->tids[t], nullptr);
    }
    pthread_cond_destroy(&pool->cv_done);
    pthread_cond_destroy(&pool->cv_work);
    pthread_mutex_destroy(&pool->mu);
    free(pool);
}

void csort_pool_run(csort_pool_t *pool, csort_task_fn fn, void *args_base, size_t arg_stride,
                    size_t count) {
    if (count == 0u) return;
    if (pool == nullptr || count <= 1u || pool->nthreads <= 1u) {
        for (size_t t = 0; t < count; ++t) {
            fn((char *)args_base + t * arg_stride);
        }
        return;
    }

    size_t batch = (count < pool->nthreads) ? count : pool->nthreads;
    size_t nworkers = pool->nthreads - 1u;

    pool->fn = fn;
    pool->args_base = args_base;
    pool->arg_stride = arg_stride;
    pool->active_count = batch;
    atomic_store_explicit(&pool->remaining, nworkers, memory_order_release);

    uint64_t next_gen = atomic_load_explicit(&pool->gen, memory_order_relaxed) + 1u;
    atomic_store_explicit(&pool->gen, next_gen, memory_order_seq_cst);
    if (atomic_load_explicit(&pool->sleepers, memory_order_seq_cst) > 0u) {
        pthread_mutex_lock(&pool->mu);
        pthread_cond_broadcast(&pool->cv_work);
        pthread_mutex_unlock(&pool->mu);
    }

    // Caller executes task 0 (and any overflow tasks if count > nthreads)
    fn((char *)args_base);
    for (size_t t = batch; t < count; ++t) {
        fn((char *)args_base + t * arg_stride);
    }

    // Wait for all workers to finish
    if (atomic_load_explicit(&pool->remaining, memory_order_acquire) > 0u) {
        for (int spin = 0; spin < 512; ++spin) {
            cpu_relax();
            if (atomic_load_explicit(&pool->remaining, memory_order_acquire) == 0u) {
                return;
            }
        }
        pthread_mutex_lock(&pool->mu);
        atomic_store_explicit(&pool->main_sleeping, true, memory_order_seq_cst);
        while (atomic_load_explicit(&pool->remaining, memory_order_seq_cst) > 0u) {
            pthread_cond_wait(&pool->cv_done, &pool->mu);
        }
        atomic_store_explicit(&pool->main_sleeping, false, memory_order_relaxed);
        pthread_mutex_unlock(&pool->mu);
    }
}

// ---- SIMD Delimiter Counter ----
#if defined(__x86_64__)
#if defined(CSORT_X86_DISPATCH)
static size_t count_delim_sse2(const char *buf, size_t len, unsigned char delim) {
    size_t count = 0;
    size_t i = 0;
    const __m128i vd = _mm_set1_epi8((char)delim);
    const __m128i zero = _mm_setzero_si128();
    __m128i sum64 = zero;

    while (i + 64u <= len) {
        size_t iters = (len - i) / 64u;
        if (iters > 255u) {
            iters = 255u;
        }
        __m128i a0 = zero;
        __m128i a1 = zero;
        __m128i a2 = zero;
        __m128i a3 = zero;
        for (size_t k = 0; k < iters; ++k) {
            a0 = _mm_sub_epi8(
                a0, _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)(const void *)(buf + i)), vd));
            a1 = _mm_sub_epi8(
                a1,
                _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)(const void *)(buf + i + 16u)), vd));
            a2 = _mm_sub_epi8(
                a2,
                _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)(const void *)(buf + i + 32u)), vd));
            a3 = _mm_sub_epi8(
                a3,
                _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)(const void *)(buf + i + 48u)), vd));
            i += 64u;
        }
        sum64 = _mm_add_epi64(sum64, _mm_sad_epu8(a0, zero));
        sum64 = _mm_add_epi64(sum64, _mm_sad_epu8(a1, zero));
        sum64 = _mm_add_epi64(sum64, _mm_sad_epu8(a2, zero));
        sum64 = _mm_add_epi64(sum64, _mm_sad_epu8(a3, zero));
    }
    if (i + 16u <= len) {
        __m128i a = zero;
        while (i + 16u <= len) {
            a = _mm_sub_epi8(
                a, _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)(const void *)(buf + i)), vd));
            i += 16u;
        }
        sum64 = _mm_add_epi64(sum64, _mm_sad_epu8(a, zero));
    }
    uint64_t lanes[2];
    _mm_storeu_si128((__m128i *)(void *)lanes, sum64);
    count = (size_t)(lanes[0] + lanes[1]);
    for (; i < len; ++i) {
        count += (size_t)((unsigned char)buf[i] == delim);
    }
    return count;
}
#endif

#if defined(CSORT_X86_DISPATCH) || defined(CSORT_X86_STATIC_AVX2)
CSORT_TARGET_AVX2 static size_t count_delim_avx2(const char *buf, size_t len, unsigned char delim) {
    size_t count = 0;
    size_t i = 0;
    const __m256i vd = _mm256_set1_epi8((char)delim);
    const __m256i zero = _mm256_setzero_si256();
    __m256i sum64 = zero;

    while (i + 128u <= len) {
        size_t iters = (len - i) / 128u;
        if (iters > 255u) {
            iters = 255u;
        }
        __m256i a0 = zero;
        __m256i a1 = zero;
        __m256i a2 = zero;
        __m256i a3 = zero;
        for (size_t k = 0; k < iters; ++k) {
            a0 = _mm256_sub_epi8(
                a0,
                _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(const void *)(buf + i)), vd));
            a1 = _mm256_sub_epi8(
                a1, _mm256_cmpeq_epi8(
                        _mm256_loadu_si256((const __m256i *)(const void *)(buf + i + 32u)), vd));
            a2 = _mm256_sub_epi8(
                a2, _mm256_cmpeq_epi8(
                        _mm256_loadu_si256((const __m256i *)(const void *)(buf + i + 64u)), vd));
            a3 = _mm256_sub_epi8(
                a3, _mm256_cmpeq_epi8(
                        _mm256_loadu_si256((const __m256i *)(const void *)(buf + i + 96u)), vd));
            i += 128u;
        }
        sum64 = _mm256_add_epi64(sum64, _mm256_sad_epu8(a0, zero));
        sum64 = _mm256_add_epi64(sum64, _mm256_sad_epu8(a1, zero));
        sum64 = _mm256_add_epi64(sum64, _mm256_sad_epu8(a2, zero));
        sum64 = _mm256_add_epi64(sum64, _mm256_sad_epu8(a3, zero));
    }
    if (i + 32u <= len) {
        __m256i a = zero;
        while (i + 32u <= len) {
            a = _mm256_sub_epi8(
                a,
                _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(const void *)(buf + i)), vd));
            i += 32u;
        }
        sum64 = _mm256_add_epi64(sum64, _mm256_sad_epu8(a, zero));
    }
    uint64_t lanes[4];
    _mm256_storeu_si256((__m256i *)(void *)lanes, sum64);
    count = (size_t)(lanes[0] + lanes[1] + lanes[2] + lanes[3]);
    for (; i < len; ++i) {
        count += (size_t)((unsigned char)buf[i] == delim);
    }
    return count;
}
#endif

#if defined(CSORT_X86_DISPATCH) || defined(CSORT_X86_STATIC_AVX512)
CSORT_TARGET_AVX512 static size_t count_delim_avx512(const char *buf, size_t len,
                                                     unsigned char delim) {
    size_t count = 0;
    size_t i = 0;
    const __m512i vd = _mm512_set1_epi8((char)delim);

    while (i + 256u <= len) {
        uint64_t m0 =
            (uint64_t)_mm512_cmpeq_epi8_mask(_mm512_loadu_si512((const void *)(buf + i)), vd);
        uint64_t m1 = (uint64_t)_mm512_cmpeq_epi8_mask(
            _mm512_loadu_si512((const void *)(buf + i + 64u)), vd);
        uint64_t m2 = (uint64_t)_mm512_cmpeq_epi8_mask(
            _mm512_loadu_si512((const void *)(buf + i + 128u)), vd);
        uint64_t m3 = (uint64_t)_mm512_cmpeq_epi8_mask(
            _mm512_loadu_si512((const void *)(buf + i + 192u)), vd);
        count += (size_t)__builtin_popcountll(m0) + (size_t)__builtin_popcountll(m1) +
                 (size_t)__builtin_popcountll(m2) + (size_t)__builtin_popcountll(m3);
        i += 256u;
    }
    while (i + 64u <= len) {
        uint64_t m =
            (uint64_t)_mm512_cmpeq_epi8_mask(_mm512_loadu_si512((const void *)(buf + i)), vd);
        count += (size_t)__builtin_popcountll(m);
        i += 64u;
    }
    for (; i < len; ++i) {
        count += (size_t)((unsigned char)buf[i] == delim);
    }
    return count;
}
#endif
#endif

size_t csort_simd_count_delim(const char *buf, size_t len, unsigned char delim) {
#if defined(__x86_64__)
#if defined(CSORT_X86_STATIC_AVX512)
    return count_delim_avx512(buf, len, delim);
#elif defined(CSORT_X86_STATIC_AVX2)
    return count_delim_avx2(buf, len, delim);
#else
    uint32_t caps = csort_x86_detect_caps();
    if (len >= 64u && (caps & CSORT_X86_AVX512BW) != 0u) {
        return count_delim_avx512(buf, len, delim);
    }
    if ((caps & CSORT_X86_AVX2) != 0u) {
        return count_delim_avx2(buf, len, delim);
    }
    return count_delim_sse2(buf, len, delim);
#endif
#else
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
#endif

    for (; i < len; ++i) {
        if ((unsigned char)buf[i] == delim) {
            count++;
        }
    }
    return count;
#endif
}

// ---- Record Comparator Context ----
typedef struct {
    const csort_plan_t *plan;
    const char *base;
    size_t depth;
    size_t key_idx;
    bool use_key_prefix;
    bool cur_key_exact;
} cmp_ctx_t;

AG_INLINE bool rec32_lt(csort_rec32_t a, csort_rec32_t b, const cmp_ctx_t *ctx) {
    if (ctx->use_key_prefix && a.key != b.key) {
        return a.key < b.key;
    }
    int c = csort_cmp_lines_tie(ctx->plan, ctx->base + a.off, a.len, ctx->base + b.off, b.len,
                                ctx->depth, ctx->key_idx, ctx->cur_key_exact);
    if (c != 0) return c < 0;
    return a.off < b.off;
}

AG_INLINE bool rec64_lt(csort_rec64_t a, csort_rec64_t b, const cmp_ctx_t *ctx) {
    if (ctx->use_key_prefix && a.key != b.key) {
        return a.key < b.key;
    }
    int c = csort_cmp_lines_tie(ctx->plan, ctx->base + a.off, a.len, ctx->base + b.off, b.len,
                                ctx->depth, ctx->key_idx, ctx->cur_key_exact);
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

static void chunk_sort32_worker(void *arg) {
    chunk_sort32_task_t *t = (chunk_sort32_task_t *)arg;
    introsort32(t->data, t->count, t->ctx);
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

static void merge32_worker(void *arg) {
    merge32_task_t *t = (merge32_task_t *)arg;
    merge32_serial(t->a, t->na, t->b, t->nb, t->out, t->ctx);
}

static void merge32_parallel(csort_pool_t *pool, const csort_rec32_t *a, size_t na,
                             const csort_rec32_t *b, size_t nb, csort_rec32_t *out,
                             size_t nthreads, const cmp_ctx_t *ctx) {
    if (pool == nullptr || nthreads <= 1u || na + nb < 32768u || na < nthreads) {
        merge32_serial(a, na, b, nb, out, ctx);
        return;
    }
    if (nthreads > 64u) nthreads = 64u;

    merge32_task_t tasks[64];
    size_t a_prev = 0;
    size_t b_prev = 0;
    for (size_t t = 0; t < nthreads; ++t) {
        size_t a_next = (t + 1u == nthreads) ? na : ((na * (t + 1u)) / nthreads);
        size_t b_next = (t + 1u == nthreads) ? nb : lower_bound32(b, nb, a[a_next], ctx);
        tasks[t].a = a + a_prev;
        tasks[t].na = a_next - a_prev;
        tasks[t].b = b + b_prev;
        tasks[t].nb = b_next - b_prev;
        tasks[t].out = out + a_prev + b_prev;
        tasks[t].ctx = ctx;
        a_prev = a_next;
        b_prev = b_next;
    }
    csort_pool_run(pool, merge32_worker, tasks, sizeof(tasks[0]), nthreads);
}

static void parallel_chunk_sort32(csort_pool_t *pool, csort_rec32_t *dst, csort_rec32_t *tmp,
                                  size_t n, bool in_tmp, size_t nthreads, const cmp_ctx_t *ctx) {
    csort_rec32_t *src = in_tmp ? tmp : dst;
    if (pool == nullptr || nthreads <= 1u || n < 8192u) {
        if (in_tmp) {
            memcpy(dst, tmp, n * sizeof(csort_rec32_t));
        }
        introsort32(dst, n, ctx);
        return;
    }
    if (nthreads > 64u) nthreads = 64u;

    size_t bounds[65];
    chunk_sort32_task_t tasks[64];

    for (size_t t = 0; t <= nthreads; ++t) {
        bounds[t] = (n * t) / nthreads;
    }
    for (size_t t = 0; t < nthreads; ++t) {
        tasks[t].data = src + bounds[t];
        tasks[t].count = bounds[t + 1u] - bounds[t];
        tasks[t].ctx = ctx;
    }
    csort_pool_run(pool, chunk_sort32_worker, tasks, sizeof(tasks[0]), nthreads);

    csort_rec32_t *cur = src;
    csort_rec32_t *other = in_tmp ? dst : tmp;
    size_t runs = nthreads;

    while (runs > 1u) {
        size_t new_bounds[65];
        size_t pairs = runs / 2u;
        size_t next_runs = 0;

        if (pairs == 1u && runs == 2u) {
            merge32_parallel(pool, cur + bounds[0], bounds[1] - bounds[0],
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
            csort_pool_run(pool, merge32_worker, mtasks, sizeof(mtasks[0]), pairs);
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

// ---- Helper: Advance shift in O(1) using bit-difference mask ----
AG_INLINE int advance_shift_by_diff(int shift, uint64_t diff) {
    if (shift < 0) return shift;
    uint64_t mask = (shift >= 56) ? ~0ULL : ((1ULL << (shift + 8)) - 1ULL);
    uint64_t rem = diff & mask;
    if (rem == 0ULL) {
        return -8;
    }
    int first_diff_byte = __builtin_clzll(rem) >> 3; // 0..7
    int new_shift = 56 - (first_diff_byte << 3);
    return (new_shift < shift) ? new_shift : shift;
}

static bool bucket_all_equal_key(const csort_plan_t *plan, const char *base,
                                 const csort_rec32_t *src, size_t n, size_t key_idx) {
    const char *a0 = base + src[0].off;
    size_t l0 = src[0].len;
    for (size_t i = 1u; i < n; ++i) {
        if (i + 16u < n) {
            __builtin_prefetch(base + src[i + 16u].off, 0, 0);
        }
        if (csort_cmp_key_n(plan, key_idx, a0, l0, base + src[i].off, src[i].len) != 0) {
            return false;
        }
    }
    return true;
}

// ---- Serial Recursive Ping-Pong MSD 8-bit Radix Sort ----
static void msd_sort32_serial(csort_rec32_t *dst, csort_rec32_t *tmp, size_t n, int shift,
                              size_t depth, size_t key_idx, bool in_tmp, bool cur_exact,
                              uint64_t diff_mask, const csort_plan_t *plan, const char *base) {
    csort_rec32_t *src = in_tmp ? tmp : dst;

    if (n <= 48u) {
        if (in_tmp) {
            memcpy(dst, tmp, n * sizeof(csort_rec32_t));
        }
        cmp_ctx_t ctx = {
            .plan = plan,
            .base = base,
            .depth = depth,
            .key_idx = key_idx,
            .use_key_prefix = (shift >= 0),
            .cur_key_exact = cur_exact,
        };
        insertion_sort32(dst, n, &ctx);
        return;
    }

    if (diff_mask != ~0ULL) {
        shift = advance_shift_by_diff(shift, diff_mask);
    }

    size_t hist[256];
    while (shift >= 0) {
        memset(hist, 0, sizeof(hist));
        uint64_t k_or = 0ULL;
        uint64_t k_and = ~0ULL;
        for (size_t i = 0; i < n; ++i) {
            uint64_t k = src[i].key;
            k_or |= k;
            k_and &= k;
            hist[(unsigned)((k >> shift) & 0xFFULL)]++;
        }
        uint64_t actual_diff = k_or ^ k_and;
        unsigned first_b = (unsigned)((src[0].key >> shift) & 0xFFULL);
        if (hist[first_b] == n) {
            shift = advance_shift_by_diff(shift - 8, actual_diff);
            diff_mask = actual_diff;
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
                                  cur_exact, actual_diff, plan, base);
            }
            off += cnt;
        }
        return;
    }

    // All 8 bytes of current key are identical across [0..n)
    csort_fast_mode_t cur_mode = csort_key_fast_mode(plan, key_idx);

    // Fast 1-pass multi-key cascade for short LEX keys (e.g. -k2,2 -k4,4nr where k2 len <= 8):
    // verifies cur_key equality and packs key_idx+1 in a single prefetched cache-line touch!
    if (cur_mode == CSORT_FAST_LEX && key_idx + 1u < plan->cfg.key_count && n >= 64u) {
        csort_fast_mode_t next_mode = csort_key_fast_mode(plan, key_idx + 1u);
        if (next_mode != CSORT_FAST_NONE) {
            const char *ref_p = nullptr;
            size_t ref_len = 0;
            csort_extract_key(&plan->cfg, &plan->cfg.keys[key_idx], base + src[0].off, src[0].len,
                              &ref_p, &ref_len);
            if (ref_len <= depth + 8u) {
                bool all_ok = true;
                bool next_exact = true;
                uint64_t k_or = 0ULL;
                uint64_t k_and = ~0ULL;
                for (size_t i = 0; i < n; ++i) {
                    if (i + 16u < n) {
                        __builtin_prefetch(base + src[i + 16u].off, 0, 0);
                    }
                    uint64_t nk = 0;
                    bool ex = false;
                    if (AG_UNLIKELY(!csort_check_lex_and_pack_next(
                            plan, key_idx, ref_len, base + src[i].off, src[i].len, &nk, &ex))) {
                        all_ok = false;
                        break;
                    }
                    src[i].key = nk;
                    k_or |= nk;
                    k_and &= nk;
                    next_exact = next_exact && ex;
                }
                if (AG_LIKELY(all_ok)) {
                    msd_sort32_serial(dst, tmp, n, 56, 0u, key_idx + 1u, in_tmp, next_exact,
                                      k_or ^ k_and, plan, base);
                    return;
                }
                // Embedded NUL edge case: src[].key partially overwritten -> fall back cleanly
                if (in_tmp) {
                    memcpy(dst, tmp, n * sizeof(csort_rec32_t));
                }
                cmp_ctx_t ctx = {
                    .plan = plan,
                    .base = base,
                    .depth = depth,
                    .key_idx = key_idx,
                    .use_key_prefix = false,
                    .cur_key_exact = false,
                };
                introsort32(dst, n, &ctx);
                return;
            }
        }
    }

    // LEX repack next 8 bytes (depth + 8)
    if (cur_mode == CSORT_FAST_LEX && depth < 64u && n >= 64u) {
        size_t next_depth = depth + 8u;
        bool has_more = false;
        uint64_t k_or = 0ULL;
        uint64_t k_and = ~0ULL;
        if (plan->whole_line_lex && key_idx == 0u) {
            bool rev = plan->key0_reverse;
            for (size_t i = 0; i < n; ++i) {
                if (i + 16u < n) {
                    __builtin_prefetch(base + src[i + 16u].off, 0, 0);
                }
                if (src[i].len > next_depth) has_more = true;
                uint64_t k = csort_pack_whole_lex_at(base + src[i].off, src[i].len, next_depth, rev);
                src[i].key = k;
                k_or |= k;
                k_and &= k;
            }
        } else {
            for (size_t i = 0; i < n; ++i) {
                if (i + 16u < n) {
                    __builtin_prefetch(base + src[i + 16u].off, 0, 0);
                }
                uint64_t k = csort_pack_lex_at(plan, key_idx, base + src[i].off, src[i].len,
                                               next_depth, &has_more);
                src[i].key = k;
                k_or |= k;
                k_and &= k;
            }
        }
        if (has_more) {
            msd_sort32_serial(dst, tmp, n, 56, next_depth, key_idx, in_tmp, false, k_or ^ k_and,
                              plan, base);
            return;
        }
    }

    // General multi-key radix cascade (e.g. from -n / -g / -h / -d or long -k to next key)
    if (key_idx + 1u < plan->cfg.key_count && n >= 64u) {
        csort_fast_mode_t next_mode = csort_key_fast_mode(plan, key_idx + 1u);
        if (next_mode != CSORT_FAST_NONE &&
            (cur_exact || bucket_all_equal_key(plan, base, src, n, key_idx))) {
            size_t nk = key_idx + 1u;
            bool next_exact = true;
            uint64_t k_or = 0ULL;
            uint64_t k_and = ~0ULL;
            for (size_t i = 0; i < n; ++i) {
                if (i + 16u < n) {
                    __builtin_prefetch(base + src[i + 16u].off, 0, 0);
                }
                bool ex = false;
                uint64_t k = csort_pack_key_n_ex(plan, nk, base + src[i].off, src[i].len, &ex);
                src[i].key = k;
                k_or |= k;
                k_and &= k;
                next_exact = next_exact && ex;
            }
            msd_sort32_serial(dst, tmp, n, 56, 0u, nk, in_tmp, next_exact, k_or ^ k_and, plan,
                              base);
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
        .key_idx = key_idx,
        .use_key_prefix = false,
        .cur_key_exact = cur_exact,
    };
    introsort32(dst, n, &ctx);
}

// ---- Parallel BFS-Large + LPT-Leaf MSD 8-bit Radix Sort ----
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
    size_t ref_len;
    uint64_t key_or;
    uint64_t key_and;
    bool has_more;
    bool all_ok;
    bool all_exact;
} par_radix_worker_t;

static void par_hist_fn(void *arg) {
    par_radix_worker_t *w = (par_radix_worker_t *)arg;
    memset(w->hist, 0, sizeof(w->hist));
    int shift = w->shift;
    const csort_rec32_t *src = w->src;
    uint64_t k_or = 0ULL;
    uint64_t k_and = ~0ULL;
    for (size_t i = w->start; i < w->end; ++i) {
        uint64_t k = src[i].key;
        k_or |= k;
        k_and &= k;
        w->hist[(unsigned)((k >> shift) & 0xFFULL)]++;
    }
    w->key_or = k_or;
    w->key_and = k_and;
}

static void par_scatter_fn(void *arg) {
    par_radix_worker_t *w = (par_radix_worker_t *)arg;
    int shift = w->shift;
    const csort_rec32_t *src = w->src;
    csort_rec32_t *other = w->other;
    size_t *wo = w->write_off;
    for (size_t i = w->start; i < w->end; ++i) {
        unsigned b = (unsigned)((src[i].key >> shift) & 0xFFULL);
        other[wo[b]++] = src[i];
    }
}

static void par_repack_fn(void *arg) {
    par_radix_worker_t *w = (par_radix_worker_t *)arg;
    csort_rec32_t *src = w->other;
    const char *base = w->base;
    const csort_plan_t *plan = w->plan;
    size_t nd = w->next_depth;
    bool any = false;
    uint64_t k_or = 0ULL;
    uint64_t k_and = ~0ULL;
    if (plan->whole_line_lex && w->key_idx == 0u) {
        bool rev = plan->key0_reverse;
        for (size_t i = w->start; i < w->end; ++i) {
            if (i + 16u < w->end) {
                __builtin_prefetch(base + src[i + 16u].off, 0, 0);
            }
            if (src[i].len > nd) any = true;
            uint64_t k = csort_pack_whole_lex_at(base + src[i].off, src[i].len, nd, rev);
            src[i].key = k;
            k_or |= k;
            k_and &= k;
        }
    } else {
        for (size_t i = w->start; i < w->end; ++i) {
            if (i + 16u < w->end) {
                __builtin_prefetch(base + src[i + 16u].off, 0, 0);
            }
            uint64_t k =
                csort_pack_lex_at(plan, w->key_idx, base + src[i].off, src[i].len, nd, &any);
            src[i].key = k;
            k_or |= k;
            k_and &= k;
        }
    }
    w->has_more = any;
    w->key_or = k_or;
    w->key_and = k_and;
}

static void par_pack_key_fn(void *arg) {
    par_radix_worker_t *w = (par_radix_worker_t *)arg;
    csort_rec32_t *src = w->other;
    const char *base = w->base;
    uint64_t k_or = 0ULL;
    uint64_t k_and = ~0ULL;
    bool exact = true;
    for (size_t i = w->start; i < w->end; ++i) {
        if (i + 16u < w->end) {
            __builtin_prefetch(base + src[i + 16u].off, 0, 0);
        }
        bool ex = false;
        uint64_t k = csort_pack_key_n_ex(w->plan, w->key_idx, base + src[i].off, src[i].len, &ex);
        src[i].key = k;
        k_or |= k;
        k_and &= k;
        exact = exact && ex;
    }
    w->key_or = k_or;
    w->key_and = k_and;
    w->all_exact = exact;
}

static void par_check_and_pack_next_fn(void *arg) {
    par_radix_worker_t *w = (par_radix_worker_t *)arg;
    csort_rec32_t *src = w->other;
    const char *base = w->base;
    uint64_t k_or = 0ULL;
    uint64_t k_and = ~0ULL;
    bool ok = true;
    bool exact = true;
    for (size_t i = w->start; i < w->end; ++i) {
        if (i + 16u < w->end) {
            __builtin_prefetch(base + src[i + 16u].off, 0, 0);
        }
        uint64_t nk = 0;
        bool ex = false;
        if (AG_UNLIKELY(!csort_check_lex_and_pack_next(w->plan, w->key_idx, w->ref_len,
                                                       base + src[i].off, src[i].len, &nk, &ex))) {
            ok = false;
            break;
        }
        src[i].key = nk;
        k_or |= nk;
        k_and &= nk;
        exact = exact && ex;
    }
    w->all_ok = ok;
    w->all_exact = exact;
    w->key_or = k_or;
    w->key_and = k_and;
}

typedef struct {
    size_t off;
    size_t cnt;
    int shift;
    size_t depth;
    size_t key_idx;
    bool in_tmp;
    bool cur_exact;
    uint64_t diff_mask;
} radix_job_t;

typedef struct {
    radix_job_t *items;
    size_t len;
    size_t cap;
} job_vec_t;

static bool job_vec_push(job_vec_t *v, radix_job_t j) {
    if (v->len == v->cap) {
        size_t ncap = (v->cap == 0u) ? 256u : (v->cap * 2u);
        radix_job_t *ni = (radix_job_t *)realloc(v->items, ncap * sizeof(radix_job_t));
        if (ni == nullptr) return false;
        v->items = ni;
        v->cap = ncap;
    }
    v->items[v->len++] = j;
    return true;
}

// Sort leaf jobs descending by cnt (LPT scheduling: biggest buckets start first)
static void sort_jobs_desc(radix_job_t *a, size_t n) {
    for (size_t i = 1u; i < n; ++i) {
        radix_job_t v = a[i];
        size_t j = i;
        while (j > 0u && a[j - 1u].cnt < v.cnt) {
            a[j] = a[j - 1u];
            j--;
        }
        a[j] = v;
    }
}

typedef struct {
    csort_rec32_t *dst;
    csort_rec32_t *tmp;
    const radix_job_t *jobs;
    size_t job_count;
    const csort_plan_t *plan;
    const char *base;
    alignas(AG_CACHE_LINE) atomic_size_t next_job;
} leaf_pool_t;

typedef struct {
    alignas(AG_CACHE_LINE) leaf_pool_t *shared;
} leaf_worker_arg_t;

static void leaf_pool_worker(void *arg) {
    leaf_pool_t *lp = ((leaf_worker_arg_t *)arg)->shared;
    for (;;) {
        size_t idx = atomic_fetch_add_explicit(&lp->next_job, 1u, memory_order_relaxed);
        if (idx >= lp->job_count) break;
        radix_job_t j = lp->jobs[idx];
        msd_sort32_serial(lp->dst + j.off, lp->tmp + j.off, j.cnt, j.shift, j.depth, j.key_idx,
                          j.in_tmp, j.cur_exact, j.diff_mask, lp->plan, lp->base);
    }
}

static void msd_sort32_parallel(csort_pool_t *pool, csort_rec32_t *dst, csort_rec32_t *tmp,
                                size_t n, int init_shift, size_t init_depth, bool init_exact,
                                uint64_t init_diff, size_t nthreads, const csort_plan_t *plan,
                                const char *base, const size_t *precomp_local_hist,
                                const size_t *precomp_bounds, size_t precomp_nt) {
    if (pool == nullptr || nthreads <= 1u || n < 16384u) {
        msd_sort32_serial(dst, tmp, n, init_shift, init_depth, 0u, false, init_exact, init_diff,
                          plan, base);
        return;
    }
    if (nthreads > 64u) nthreads = 64u;

    size_t workers_bytes = 0;
    void *workers_raw = nullptr;
    if (ckd_mul(&workers_bytes, nthreads, sizeof(par_radix_worker_t)) ||
        posix_memalign(&workers_raw, AG_CACHE_LINE, workers_bytes) != 0 ||
        workers_raw == nullptr) {
        msd_sort32_serial(dst, tmp, n, init_shift, init_depth, 0u, false, init_exact, init_diff,
                          plan, base);
        return;
    }
    memset(workers_raw, 0, workers_bytes);
    par_radix_worker_t *workers = (par_radix_worker_t *)workers_raw;

    // Threshold separating BFS parallel-split jobs from L2-resident serial leaf jobs
    size_t par_thresh = (n * 3u) / (nthreads * 2u);
    if (par_thresh < 32768u) par_thresh = 32768u;

    job_vec_t large_q = {0};
    job_vec_t leaf_q = {0};

    radix_job_t root = {
        .off = 0u,
        .cnt = n,
        .shift = init_shift,
        .depth = init_depth,
        .key_idx = 0u,
        .in_tmp = false,
        .cur_exact = init_exact,
        .diff_mask = init_diff,
    };
    if (!job_vec_push(&large_q, root)) {
        free(workers);
        msd_sort32_serial(dst, tmp, n, init_shift, init_depth, 0u, false, init_exact, init_diff,
                          plan, base);
        return;
    }

    bool can_use_precomp = (precomp_local_hist != nullptr && precomp_bounds != nullptr &&
                            precomp_nt == nthreads && init_shift == 56);
    size_t q_head = 0;

    while (q_head < large_q.len) {
        radix_job_t j = large_q.items[q_head++];
        csort_rec32_t *j_dst = dst + j.off;
        csort_rec32_t *j_tmp = tmp + j.off;
        csort_rec32_t *src = j.in_tmp ? j_tmp : j_dst;
        size_t cnt = j.cnt;
        int shift = j.shift;

        bool use_precomp = (can_use_precomp && q_head == 1u);
        can_use_precomp = false;

        if (!use_precomp && j.diff_mask != ~0ULL) {
            shift = advance_shift_by_diff(shift, j.diff_mask);
        }

        for (size_t t = 0; t < nthreads; ++t) {
            if (use_precomp) {
                workers[t].start = precomp_bounds[t];
                workers[t].end = precomp_bounds[t + 1u];
            } else {
                workers[t].start = (cnt * t) / nthreads;
                workers[t].end = (cnt * (t + 1u)) / nthreads;
            }
            workers[t].src = src;
            workers[t].plan = plan;
            workers[t].base = base;
            workers[t].key_idx = j.key_idx;
        }

        bool split_done = false;
        size_t global_hist[256];

        while (shift >= 0) {
            uint64_t actual_diff = j.diff_mask;
            if (use_precomp) {
                for (size_t t = 0; t < nthreads; ++t) {
                    memcpy(workers[t].hist, precomp_local_hist + t * 256u, 256u * sizeof(size_t));
                }
                use_precomp = false;
            } else {
                for (size_t t = 0; t < nthreads; ++t) {
                    workers[t].shift = shift;
                }
                csort_pool_run(pool, par_hist_fn, workers, sizeof(workers[0]), nthreads);
                uint64_t k_or = 0ULL;
                uint64_t k_and = ~0ULL;
                for (size_t t = 0; t < nthreads; ++t) {
                    if (workers[t].start < workers[t].end) {
                        k_or |= workers[t].key_or;
                        k_and &= workers[t].key_and;
                    }
                }
                actual_diff = k_or ^ k_and;
            }

            memset(global_hist, 0, sizeof(global_hist));
            for (size_t t = 0; t < nthreads; ++t) {
                for (size_t b = 0; b < 256u; ++b) {
                    global_hist[b] += workers[t].hist[b];
                }
            }

            unsigned first_b = (unsigned)((src[0].key >> shift) & 0xFFULL);
            if (global_hist[first_b] == cnt) {
                shift = advance_shift_by_diff(shift - 8, actual_diff);
                j.diff_mask = actual_diff;
                continue;
            }

            size_t b_off[256];
            size_t sum = 0;
            for (size_t b = 0; b < 256u; ++b) {
                b_off[b] = sum;
                size_t cur_off = sum;
                for (size_t t = 0; t < nthreads; ++t) {
                    workers[t].write_off[b] = cur_off;
                    cur_off += workers[t].hist[b];
                }
                sum += global_hist[b];
            }

            csort_rec32_t *other = j.in_tmp ? j_dst : j_tmp;
            for (size_t t = 0; t < nthreads; ++t) {
                workers[t].shift = shift;
                workers[t].other = other;
            }
            csort_pool_run(pool, par_scatter_fn, workers, sizeof(workers[0]), nthreads);

            bool child_in_tmp = !j.in_tmp;
            for (size_t b = 0; b < 256u; ++b) {
                size_t bc = global_hist[b];
                if (bc == 0u) continue;
                size_t bo = j.off + b_off[b];
                if (bc == 1u) {
                    if (child_in_tmp) {
                        dst[bo] = tmp[bo];
                    }
                } else {
                    radix_job_t child = {
                        .off = bo,
                        .cnt = bc,
                        .shift = shift - 8,
                        .depth = j.depth,
                        .key_idx = j.key_idx,
                        .in_tmp = child_in_tmp,
                        .cur_exact = j.cur_exact,
                        .diff_mask = actual_diff,
                    };
                    if (bc >= par_thresh) {
                        if (!job_vec_push(&large_q, child)) {
                            msd_sort32_serial(dst + bo, tmp + bo, bc, child.shift, child.depth,
                                              child.key_idx, child.in_tmp, child.cur_exact,
                                              child.diff_mask, plan, base);
                        }
                    } else {
                        if (!job_vec_push(&leaf_q, child)) {
                            msd_sort32_serial(dst + bo, tmp + bo, bc, child.shift, child.depth,
                                              child.key_idx, child.in_tmp, child.cur_exact,
                                              child.diff_mask, plan, base);
                        }
                    }
                }
            }
            split_done = true;
            break;
        }

        if (split_done) continue;

        // All 8 bytes of current key are identical across this entire large bucket!
        csort_fast_mode_t cur_mode = csort_key_fast_mode(plan, j.key_idx);
        bool cascaded = false;

        // Fast 1-pass parallel cascade for short LEX key -> next key
        if (cur_mode == CSORT_FAST_LEX && j.key_idx + 1u < plan->cfg.key_count) {
            csort_fast_mode_t next_mode = csort_key_fast_mode(plan, j.key_idx + 1u);
            if (next_mode != CSORT_FAST_NONE) {
                const char *ref_p = nullptr;
                size_t ref_len = 0;
                csort_extract_key(&plan->cfg, &plan->cfg.keys[j.key_idx], base + src[0].off,
                                  src[0].len, &ref_p, &ref_len);
                if (ref_len <= j.depth + 8u) {
                    for (size_t t = 0; t < nthreads; ++t) {
                        workers[t].other = src;
                        workers[t].key_idx = j.key_idx;
                        workers[t].ref_len = ref_len;
                        workers[t].all_ok = true;
                        workers[t].all_exact = true;
                    }
                    csort_pool_run(pool, par_check_and_pack_next_fn, workers, sizeof(workers[0]),
                                   nthreads);
                    bool all_ok = true;
                    bool next_exact = true;
                    uint64_t k_or = 0ULL;
                    uint64_t k_and = ~0ULL;
                    for (size_t t = 0; t < nthreads; ++t) {
                        if (!workers[t].all_ok) all_ok = false;
                        if (!workers[t].all_exact) next_exact = false;
                        if (workers[t].start < workers[t].end) {
                            k_or |= workers[t].key_or;
                            k_and &= workers[t].key_and;
                        }
                    }
                    if (all_ok) {
                        radix_job_t next_j = {
                            .off = j.off,
                            .cnt = cnt,
                            .shift = 56,
                            .depth = 0u,
                            .key_idx = j.key_idx + 1u,
                            .in_tmp = j.in_tmp,
                            .cur_exact = next_exact,
                            .diff_mask = k_or ^ k_and,
                        };
                        (void)job_vec_push(&large_q, next_j);
                        cascaded = true;
                    } else {
                        cmp_ctx_t ctx = {
                            .plan = plan,
                            .base = base,
                            .depth = j.depth,
                            .key_idx = j.key_idx,
                            .use_key_prefix = false,
                            .cur_key_exact = false,
                        };
                        parallel_chunk_sort32(pool, j_dst, j_tmp, cnt, j.in_tmp, nthreads, &ctx);
                        cascaded = true;
                    }
                }
            }
        }
        if (cascaded) continue;

        // Parallel LEX repack (depth + 8)
        if (cur_mode == CSORT_FAST_LEX && j.depth < 64u) {
            size_t next_depth = j.depth + 8u;
            for (size_t t = 0; t < nthreads; ++t) {
                workers[t].other = src;
                workers[t].next_depth = next_depth;
                workers[t].key_idx = j.key_idx;
                workers[t].has_more = false;
            }
            csort_pool_run(pool, par_repack_fn, workers, sizeof(workers[0]), nthreads);
            bool any_more = false;
            uint64_t k_or = 0ULL;
            uint64_t k_and = ~0ULL;
            for (size_t t = 0; t < nthreads; ++t) {
                if (workers[t].has_more) any_more = true;
                if (workers[t].start < workers[t].end) {
                    k_or |= workers[t].key_or;
                    k_and &= workers[t].key_and;
                }
            }
            if (any_more) {
                radix_job_t next_j = {
                    .off = j.off,
                    .cnt = cnt,
                    .shift = 56,
                    .depth = next_depth,
                    .key_idx = j.key_idx,
                    .in_tmp = j.in_tmp,
                    .cur_exact = false,
                    .diff_mask = k_or ^ k_and,
                };
                (void)job_vec_push(&large_q, next_j);
                continue;
            }
        }

        // General parallel cascade to key_idx + 1
        if (j.key_idx + 1u < plan->cfg.key_count) {
            csort_fast_mode_t next_mode = csort_key_fast_mode(plan, j.key_idx + 1u);
            if (next_mode != CSORT_FAST_NONE &&
                (j.cur_exact || bucket_all_equal_key(plan, base, src, cnt, j.key_idx))) {
                size_t nk = j.key_idx + 1u;
                for (size_t t = 0; t < nthreads; ++t) {
                    workers[t].other = src;
                    workers[t].key_idx = nk;
                    workers[t].all_exact = true;
                }
                csort_pool_run(pool, par_pack_key_fn, workers, sizeof(workers[0]), nthreads);
                bool next_exact = true;
                uint64_t k_or = 0ULL;
                uint64_t k_and = ~0ULL;
                for (size_t t = 0; t < nthreads; ++t) {
                    if (!workers[t].all_exact) next_exact = false;
                    if (workers[t].start < workers[t].end) {
                        k_or |= workers[t].key_or;
                        k_and &= workers[t].key_and;
                    }
                }
                radix_job_t next_j = {
                    .off = j.off,
                    .cnt = cnt,
                    .shift = 56,
                    .depth = 0u,
                    .key_idx = nk,
                    .in_tmp = j.in_tmp,
                    .cur_exact = next_exact,
                    .diff_mask = k_or ^ k_and,
                };
                (void)job_vec_push(&large_q, next_j);
                continue;
            }
        }

        cmp_ctx_t ctx = {
            .plan = plan,
            .base = base,
            .depth = j.depth + 8u,
            .key_idx = j.key_idx,
            .use_key_prefix = false,
            .cur_key_exact = j.cur_exact,
        };
        parallel_chunk_sort32(pool, j_dst, j_tmp, cnt, j.in_tmp, nthreads, &ctx);
    }

    free(workers);
    free(large_q.items);

    // Dispatch ALL leaf buckets in ONE globally balanced LPT parallel wave!
    if (leaf_q.len > 0u) {
        if (leaf_q.len > 1u && leaf_q.len <= 8192u) {
            sort_jobs_desc(leaf_q.items, leaf_q.len);
        }
        leaf_pool_t lp = {
            .dst = dst,
            .tmp = tmp,
            .jobs = leaf_q.items,
            .job_count = leaf_q.len,
            .plan = plan,
            .base = base,
        };
        atomic_init(&lp.next_job, 0u);

        leaf_worker_arg_t wargs[64];
        size_t active = (leaf_q.len < nthreads) ? leaf_q.len : nthreads;
        for (size_t t = 0; t < active; ++t) {
            wargs[t].shared = &lp;
        }
        csort_pool_run(pool, leaf_pool_worker, wargs, sizeof(wargs[0]), active);
    }
    free(leaf_q.items);
}

// ---- Common Prefix Sampling for Whole-Line Lex ----
static size_t sample_common_prefix(const char *buf, size_t len, unsigned char delim,
                                   const char **ref_out) {
    // First line
    const char *nl0 = (const char *)memchr(buf, (int)delim, len);
    size_t l0 = (nl0 != nullptr) ? (size_t)(nl0 - buf) : len;
    if (l0 == 0u) return 0u;
    size_t pfx = (l0 > 128u) ? 128u : l0;
    *ref_out = buf;

    constexpr size_t k_samples = 64u;
    for (size_t s = 1u; s < k_samples && pfx > 0u; ++s) {
        size_t probe = (len * s) / k_samples;
        const char *hit = (const char *)memchr(buf + probe, (int)delim, len - probe);
        if (hit == nullptr) break;
        size_t ls = (size_t)(hit - buf) + 1u;
        if (ls >= len) break;
        const char *nl = (const char *)memchr(buf + ls, (int)delim, len - ls);
        size_t llen = (nl != nullptr) ? (size_t)(nl - (buf + ls)) : (len - ls);
        if (llen < pfx) pfx = llen;
        size_t k = 0;
        while (k < pfx && buf[k] == buf[ls + k]) {
            k++;
        }
        pfx = k;
    }
    return pfx;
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
    const char *ref_prefix;
    size_t prefix_len;
    uint64_t key_or;
    uint64_t key_and;
    bool prefix_ok;
    bool all_exact;
} idx32_worker_t;

static void idx32_count_fn(void *arg) {
    idx32_worker_t *w = (idx32_worker_t *)arg;
    size_t clen = w->chunk_end - w->chunk_start;
    size_t cnt = csort_simd_count_delim(w->base + w->chunk_start, clen, w->delim);
    if (w->chunk_end == w->total_len && clen > 0u &&
        (unsigned char)w->base[w->chunk_end - 1u] != w->delim) {
        cnt++;
    }
    w->line_count = cnt;
}

static inline void emit_rec32(csort_rec32_t *out, size_t *idx, const csort_plan_t *plan,
                              const char *base, size_t line_start, size_t line_len,
                              size_t *local_hist, const char *ref_prefix, size_t prefix_len,
                              uint64_t *k_or, uint64_t *k_and, bool *prefix_ok, bool *all_exact) {
    uint64_t k = 0ULL;
    if (prefix_len > 0u) {
        const char *lp = base + line_start;
        if (AG_LIKELY(*prefix_ok && line_len >= prefix_len &&
                      memcmp(lp, ref_prefix, prefix_len) == 0)) {
            k = csort_pack_whole_lex_at(lp, line_len, prefix_len, plan->key0_reverse);
        } else {
            *prefix_ok = false;
            k = 0ULL;
        }
    } else if (plan->fast_mode != CSORT_FAST_NONE) {
        bool ex = false;
        k = csort_pack_key0_ex(plan, base + line_start, line_len, &ex);
        if (!ex) *all_exact = false;
    }
    out[*idx].key = k;
    out[*idx].off = (uint32_t)line_start;
    out[*idx].len = (uint32_t)line_len;
    (*idx)++;
    *k_or |= k;
    *k_and &= k;
    if (local_hist != nullptr) {
        local_hist[(unsigned)(k >> 56)]++;
    }
}

#if defined(__x86_64__)
#if defined(CSORT_X86_DISPATCH)
static void idx32_fill_sse2(idx32_worker_t *w) {
    const char *base = w->base;
    size_t pos = w->chunk_start;
    size_t end = w->chunk_end;
    unsigned char delim = w->delim;
    csort_rec32_t *out = w->out_recs;
    size_t idx = w->out_offset;
    const csort_plan_t *plan = w->plan;
    size_t *hist = w->local_hist;
    const char *ref_prefix = w->ref_prefix;
    size_t prefix_len = w->prefix_len;
    if (hist != nullptr) {
        memset(hist, 0, 256u * sizeof(size_t));
    }

    uint64_t k_or = 0ULL;
    uint64_t k_and = ~0ULL;
    bool prefix_ok = true;
    bool all_exact = (plan->fast_mode == CSORT_FAST_NUM || plan->fast_mode == CSORT_FAST_GNUM);
    size_t line_start = pos;

    __m128i vd = _mm_set1_epi8((char)delim);
    while (pos + 16u <= end) {
        __m128i v = _mm_loadu_si128((const __m128i *)(const void *)(base + pos));
        uint32_t mask = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(v, vd));
        while (mask != 0u) {
            unsigned bit = (unsigned)__builtin_ctz(mask);
            size_t dpos = pos + (size_t)bit;
            emit_rec32(out, &idx, plan, base, line_start, dpos - line_start, hist, ref_prefix,
                       prefix_len, &k_or, &k_and, &prefix_ok, &all_exact);
            line_start = dpos + 1u;
            mask &= mask - 1u;
        }
        pos += 16u;
    }

    while (pos < end) {
        const char *hit = (const char *)memchr(base + pos, (int)delim, end - pos);
        if (hit == nullptr) {
            break;
        }
        size_t dpos = (size_t)(hit - base);
        emit_rec32(out, &idx, plan, base, line_start, dpos - line_start, hist, ref_prefix,
                   prefix_len, &k_or, &k_and, &prefix_ok, &all_exact);
        line_start = dpos + 1u;
        pos = line_start;
    }

    if (end == w->total_len && line_start < end) {
        emit_rec32(out, &idx, plan, base, line_start, end - line_start, hist, ref_prefix,
                   prefix_len, &k_or, &k_and, &prefix_ok, &all_exact);
    }
    w->key_or = k_or;
    w->key_and = k_and;
    w->prefix_ok = prefix_ok;
    w->all_exact = all_exact;
}
#endif

#if defined(CSORT_X86_DISPATCH) || defined(CSORT_X86_STATIC_AVX2)
CSORT_TARGET_AVX2 static void idx32_fill_avx2(idx32_worker_t *w) {
    const char *base = w->base;
    size_t pos = w->chunk_start;
    size_t end = w->chunk_end;
    unsigned char delim = w->delim;
    csort_rec32_t *out = w->out_recs;
    size_t idx = w->out_offset;
    const csort_plan_t *plan = w->plan;
    size_t *hist = w->local_hist;
    const char *ref_prefix = w->ref_prefix;
    size_t prefix_len = w->prefix_len;
    if (hist != nullptr) {
        memset(hist, 0, 256u * sizeof(size_t));
    }

    uint64_t k_or = 0ULL;
    uint64_t k_and = ~0ULL;
    bool prefix_ok = true;
    bool all_exact = (plan->fast_mode == CSORT_FAST_NUM || plan->fast_mode == CSORT_FAST_GNUM);
    size_t line_start = pos;

    __m256i vd = _mm256_set1_epi8((char)delim);
    while (pos + 32u <= end) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(const void *)(base + pos));
        uint32_t mask = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, vd));
        while (mask != 0u) {
            unsigned bit = (unsigned)__builtin_ctz(mask);
            size_t dpos = pos + (size_t)bit;
            emit_rec32(out, &idx, plan, base, line_start, dpos - line_start, hist, ref_prefix,
                       prefix_len, &k_or, &k_and, &prefix_ok, &all_exact);
            line_start = dpos + 1u;
            mask &= mask - 1u;
        }
        pos += 32u;
    }

    while (pos < end) {
        const char *hit = (const char *)memchr(base + pos, (int)delim, end - pos);
        if (hit == nullptr) {
            break;
        }
        size_t dpos = (size_t)(hit - base);
        emit_rec32(out, &idx, plan, base, line_start, dpos - line_start, hist, ref_prefix,
                   prefix_len, &k_or, &k_and, &prefix_ok, &all_exact);
        line_start = dpos + 1u;
        pos = line_start;
    }

    if (end == w->total_len && line_start < end) {
        emit_rec32(out, &idx, plan, base, line_start, end - line_start, hist, ref_prefix,
                   prefix_len, &k_or, &k_and, &prefix_ok, &all_exact);
    }
    w->key_or = k_or;
    w->key_and = k_and;
    w->prefix_ok = prefix_ok;
    w->all_exact = all_exact;
}
#endif

#if defined(CSORT_X86_DISPATCH) || defined(CSORT_X86_STATIC_AVX512)
CSORT_TARGET_AVX512 static void idx32_fill_avx512(idx32_worker_t *w) {
    const char *base = w->base;
    size_t pos = w->chunk_start;
    size_t end = w->chunk_end;
    unsigned char delim = w->delim;
    csort_rec32_t *out = w->out_recs;
    size_t idx = w->out_offset;
    const csort_plan_t *plan = w->plan;
    size_t *hist = w->local_hist;
    const char *ref_prefix = w->ref_prefix;
    size_t prefix_len = w->prefix_len;
    if (hist != nullptr) {
        memset(hist, 0, 256u * sizeof(size_t));
    }

    uint64_t k_or = 0ULL;
    uint64_t k_and = ~0ULL;
    bool prefix_ok = true;
    bool all_exact = (plan->fast_mode == CSORT_FAST_NUM || plan->fast_mode == CSORT_FAST_GNUM);
    size_t line_start = pos;

    __m512i vd = _mm512_set1_epi8((char)delim);
    while (pos + 64u <= end) {
        __m512i v = _mm512_loadu_si512((const void *)(base + pos));
        uint64_t mask = (uint64_t)_mm512_cmpeq_epi8_mask(v, vd);
        while (mask != 0ULL) {
            unsigned bit = (unsigned)__builtin_ctzll(mask);
            size_t dpos = pos + (size_t)bit;
            emit_rec32(out, &idx, plan, base, line_start, dpos - line_start, hist, ref_prefix,
                       prefix_len, &k_or, &k_and, &prefix_ok, &all_exact);
            line_start = dpos + 1u;
            mask &= mask - 1ULL;
        }
        pos += 64u;
    }

    while (pos < end) {
        const char *hit = (const char *)memchr(base + pos, (int)delim, end - pos);
        if (hit == nullptr) {
            break;
        }
        size_t dpos = (size_t)(hit - base);
        emit_rec32(out, &idx, plan, base, line_start, dpos - line_start, hist, ref_prefix,
                   prefix_len, &k_or, &k_and, &prefix_ok, &all_exact);
        line_start = dpos + 1u;
        pos = line_start;
    }

    if (end == w->total_len && line_start < end) {
        emit_rec32(out, &idx, plan, base, line_start, end - line_start, hist, ref_prefix,
                   prefix_len, &k_or, &k_and, &prefix_ok, &all_exact);
    }
    w->key_or = k_or;
    w->key_and = k_and;
    w->prefix_ok = prefix_ok;
    w->all_exact = all_exact;
}
#endif
#endif

static void idx32_fill_fn(void *arg) {
    idx32_worker_t *w = (idx32_worker_t *)arg;
#if defined(__x86_64__)
#if defined(CSORT_X86_STATIC_AVX512)
    idx32_fill_avx512(w);
#elif defined(CSORT_X86_STATIC_AVX2)
    idx32_fill_avx2(w);
#else
    uint32_t caps = csort_x86_detect_caps();
    if ((w->chunk_end - w->chunk_start) >= 64u && (caps & CSORT_X86_AVX512BW) != 0u) {
        idx32_fill_avx512(w);
    } else if ((caps & CSORT_X86_AVX2) != 0u) {
        idx32_fill_avx2(w);
    } else {
        idx32_fill_sse2(w);
    }
#endif
#else
    const char *base = w->base;
    size_t pos = w->chunk_start;
    size_t end = w->chunk_end;
    unsigned char delim = w->delim;
    csort_rec32_t *out = w->out_recs;
    size_t idx = w->out_offset;
    const csort_plan_t *plan = w->plan;
    size_t *hist = w->local_hist;
    const char *ref_prefix = w->ref_prefix;
    size_t prefix_len = w->prefix_len;
    if (hist != nullptr) {
        memset(hist, 0, 256u * sizeof(size_t));
    }

    uint64_t k_or = 0ULL;
    uint64_t k_and = ~0ULL;
    bool prefix_ok = true;
    bool all_exact = (plan->fast_mode == CSORT_FAST_NUM || plan->fast_mode == CSORT_FAST_GNUM);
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
            emit_rec32(out, &idx, plan, base, line_start, dpos - line_start, hist, ref_prefix,
                       prefix_len, &k_or, &k_and, &prefix_ok, &all_exact);
            line_start = dpos + 1u;
            mask &= ~(0xFULL << (bit << 2));
        }
        pos += 16u;
    }
#endif

    while (pos < end) {
        const char *hit = (const char *)memchr(base + pos, (int)delim, end - pos);
        if (hit == nullptr) {
            break;
        }
        size_t dpos = (size_t)(hit - base);
        emit_rec32(out, &idx, plan, base, line_start, dpos - line_start, hist, ref_prefix,
                   prefix_len, &k_or, &k_and, &prefix_ok, &all_exact);
        line_start = dpos + 1u;
        pos = line_start;
    }

    if (end == w->total_len && line_start < end) {
        emit_rec32(out, &idx, plan, base, line_start, end - line_start, hist, ref_prefix,
                   prefix_len, &k_or, &k_and, &prefix_ok, &all_exact);
    }
    w->key_or = k_or;
    w->key_and = k_and;
    w->prefix_ok = prefix_ok;
    w->all_exact = all_exact;
#endif
}

bool csort_index_and_sort32_pool(const csort_plan_t *plan, csort_pool_t *pool, const char *buf,
                                 size_t len, csort_rec32_t **recs_out, size_t *count_out) {
    *recs_out = nullptr;
    *count_out = 0u;
    if (len == 0u) {
        return true;
    }

    size_t nt = plan->num_threads;
    if (pool != nullptr && pool->nthreads < nt) nt = pool->nthreads;
    if (pool == nullptr) nt = 1u;
    if (nt > 64u) nt = 64u;
    if (len < 256u * 1024u) nt = 1u;

    idx32_worker_t workers[64];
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
        memset(&workers[actual_nt], 0, sizeof(workers[actual_nt]));
        workers[actual_nt].base = buf;
        workers[actual_nt].chunk_start = prev_end;
        workers[actual_nt].chunk_end = cend;
        workers[actual_nt].total_len = len;
        workers[actual_nt].delim = plan->cfg.delim;
        workers[actual_nt].plan = plan;
        prev_end = cend;
        actual_nt++;
    }

    // Pass 1: Parallel SIMD delimiter count
    csort_pool_run(pool, idx32_count_fn, workers, sizeof(workers[0]), actual_nt);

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

    // Sample common prefix for whole-line lex (skips identical timestamp/header prefixes in O(1)!)
    const char *ref_prefix = nullptr;
    size_t cand_prefix = 0;
    if (plan->whole_line_lex && total_lines >= 1024u) {
        cand_prefix = sample_common_prefix(buf, len, plan->cfg.delim, &ref_prefix);
    }

    bool want_precomp = (plan->fast_mode != CSORT_FAST_NONE && actual_nt > 1u &&
                         total_lines >= 16384u);
    size_t *precomp_hists = nullptr;
    if (want_precomp) {
        precomp_hists = (size_t *)calloc(actual_nt * 256u, sizeof(size_t));
    }

    // Pass 2: Parallel SIMD line indexing + inline 8-byte key packing + prefix verification
    for (size_t t = 0; t < actual_nt; ++t) {
        workers[t].out_recs = recs;
        workers[t].local_hist = (precomp_hists != nullptr) ? (precomp_hists + t * 256u) : nullptr;
        workers[t].ref_prefix = ref_prefix;
        workers[t].prefix_len = cand_prefix;
    }
    csort_pool_run(pool, idx32_fill_fn, workers, sizeof(workers[0]), actual_nt);

    if (total_lines < 2u) {
        free(precomp_hists);
        *recs_out = recs;
        *count_out = total_lines;
        return true;
    }

    bool all_prefix_ok = true;
    bool all_exact = (plan->fast_mode == CSORT_FAST_NUM || plan->fast_mode == CSORT_FAST_GNUM);
    uint64_t k_or = 0ULL;
    uint64_t k_and = ~0ULL;
    for (size_t t = 0; t < actual_nt; ++t) {
        if (!workers[t].prefix_ok) all_prefix_ok = false;
        if (!workers[t].all_exact) all_exact = false;
        if (workers[t].line_count > 0u) {
            k_or |= workers[t].key_or;
            k_and &= workers[t].key_and;
        }
    }

    size_t init_depth = cand_prefix;
    uint64_t init_diff = k_or ^ k_and;

    // Rare fallback: a non-sampled line differed before cand_prefix -> repack from depth 0 in parallel
    if (cand_prefix > 0u && !all_prefix_ok) {
        free(precomp_hists);
        precomp_hists = nullptr;
        init_depth = 0u;
        par_radix_worker_t rw[64];
        for (size_t t = 0; t < actual_nt; ++t) {
            memset(&rw[t], 0, sizeof(rw[t]));
            rw[t].other = recs;
            rw[t].start = line_bounds[t];
            rw[t].end = line_bounds[t + 1u];
            rw[t].plan = plan;
            rw[t].base = buf;
            rw[t].next_depth = 0u;
            rw[t].key_idx = 0u;
        }
        csort_pool_run(pool, par_repack_fn, rw, sizeof(rw[0]), actual_nt);
        k_or = 0ULL;
        k_and = ~0ULL;
        for (size_t t = 0; t < actual_nt; ++t) {
            if (rw[t].start < rw[t].end) {
                k_or |= rw[t].key_or;
                k_and &= rw[t].key_and;
            }
        }
        init_diff = k_or ^ k_and;
    }

    int init_shift = advance_shift_by_diff(56, init_diff);

    size_t sort_nt = (pool != nullptr) ? plan->num_threads : 1u;
    if (pool != nullptr && pool->nthreads < sort_nt) sort_nt = pool->nthreads;
    if (total_lines < 4096u) {
        sort_nt = 1u;
    } else if (total_lines < 32768u && sort_nt > 4u) {
        sort_nt = 4u;
    }
    if (precomp_hists != nullptr && (sort_nt != actual_nt || init_shift != 56)) {
        free(precomp_hists);
        precomp_hists = nullptr;
    }

    csort_rec32_t *tmp = (csort_rec32_t *)malloc(rec_bytes);
    if (tmp == nullptr) {
        free(precomp_hists);
        cmp_ctx_t ctx = {
            .plan = plan,
            .base = buf,
            .depth = init_depth,
            .key_idx = 0u,
            .use_key_prefix = (plan->fast_mode != CSORT_FAST_NONE),
            .cur_key_exact = all_exact,
        };
        introsort32(recs, total_lines, &ctx);
        *recs_out = recs;
        *count_out = total_lines;
        return true;
    }

    if (plan->fast_mode != CSORT_FAST_NONE) {
        if (sort_nt > 1u && total_lines >= 16384u) {
            msd_sort32_parallel(pool, recs, tmp, total_lines, init_shift, init_depth, all_exact,
                                init_diff, sort_nt, plan, buf, precomp_hists, line_bounds,
                                actual_nt);
        } else {
            msd_sort32_serial(recs, tmp, total_lines, init_shift, init_depth, 0u, false, all_exact,
                              init_diff, plan, buf);
        }
    } else {
        cmp_ctx_t ctx = {
            .plan = plan,
            .base = buf,
            .depth = 0u,
            .key_idx = 0u,
            .use_key_prefix = false,
            .cur_key_exact = false,
        };
        parallel_chunk_sort32(pool, recs, tmp, total_lines, false, sort_nt, &ctx);
    }

    free(tmp);
    free(precomp_hists);
    *recs_out = recs;
    *count_out = total_lines;
    return true;
}

bool csort_index_and_sort32(const csort_plan_t *plan, const char *buf, size_t len,
                            csort_rec32_t **recs_out, size_t *count_out) {
    csort_pool_t *pool = (len >= 256u * 1024u && plan->num_threads > 1u)
                             ? csort_pool_create(plan->num_threads)
                             : nullptr;
    bool ok = csort_index_and_sort32_pool(plan, pool, buf, len, recs_out, count_out);
    csort_pool_destroy(pool);
    return ok;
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
        .key_idx = 0u,
        .use_key_prefix = (plan->fast_mode != CSORT_FAST_NONE),
        .cur_key_exact = false,
    };
    introsort64(recs, idx, &ctx);
    *recs_out = recs;
    *count_out = idx;
    return true;
}
