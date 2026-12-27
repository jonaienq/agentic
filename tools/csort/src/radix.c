#include "csort.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

#if defined(__APPLE__)
#include <pthread/qos.h>
#elif defined(__linux__)
#include <sys/mman.h>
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
    size_t worker_offset; // 0 = caller runs task 0; 1 = worker id runs task (id - 1)

    void *scratch;
    size_t scratch_cap;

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

        size_t task_idx = id - pool->worker_offset;
        if (task_idx < pool->active_count) {
            pool->fn((char *)pool->args_base + task_idx * pool->arg_stride);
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
    free(pool->scratch);
    pthread_cond_destroy(&pool->cv_done);
    pthread_cond_destroy(&pool->cv_work);
    pthread_mutex_destroy(&pool->mu);
    free(pool);
}

size_t csort_pool_worker_count(const csort_pool_t *pool) {
    if (pool == nullptr || pool->nthreads <= 1u) return 0u;
    return pool->nthreads - 1u;
}

void *csort_pool_scratch(csort_pool_t *pool, size_t min_bytes) {
    if (pool == nullptr || min_bytes == 0u) return nullptr;
    if (pool->scratch_cap >= min_bytes) return pool->scratch;
    size_t ncap = (min_bytes + AG_PAGE_SIZE - 1u) & ~(size_t)(AG_PAGE_SIZE - 1u);
    void *nb = nullptr;
    if (posix_memalign(&nb, AG_PAGE_SIZE, ncap) != 0 || nb == nullptr) {
        return nullptr;
    }
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    if (ncap >= 2u * 1024u * 1024u) {
        (void)madvise(nb, ncap, MADV_HUGEPAGE);
    }
#endif
    free(pool->scratch);
    pool->scratch = nb;
    pool->scratch_cap = ncap;
    return pool->scratch;
}

void csort_pool_wait(csort_pool_t *pool) {
    if (pool == nullptr) return;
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

void csort_pool_start_workers(csort_pool_t *pool, csort_task_fn fn, void *args_base,
                              size_t arg_stride, size_t count) {
    if (pool == nullptr || count == 0u || pool->nthreads <= 1u) return;
    size_t nworkers = pool->nthreads - 1u;
    size_t batch = (count < nworkers) ? count : nworkers;

    pool->fn = fn;
    pool->args_base = args_base;
    pool->arg_stride = arg_stride;
    pool->active_count = batch;
    pool->worker_offset = 1u;
    atomic_store_explicit(&pool->remaining, nworkers, memory_order_release);

    uint64_t next_gen = atomic_load_explicit(&pool->gen, memory_order_relaxed) + 1u;
    atomic_store_explicit(&pool->gen, next_gen, memory_order_seq_cst);
    if (atomic_load_explicit(&pool->sleepers, memory_order_seq_cst) > 0u) {
        pthread_mutex_lock(&pool->mu);
        pthread_cond_broadcast(&pool->cv_work);
        pthread_mutex_unlock(&pool->mu);
    }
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
    pool->worker_offset = 0u;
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

    csort_pool_wait(pool);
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
#define CSORT_KEY_LAST_RESORT SIZE_MAX

typedef struct {
    const csort_plan_t *plan;
    const char *base;
    size_t depth;
    size_t key_idx;
    bool use_key_prefix;
    bool cur_key_exact;
    bool last_resort_only;
} cmp_ctx_t;

AG_INLINE bool rec32_lt(csort_rec32_t a, csort_rec32_t b, const cmp_ctx_t *ctx) {
    if (ctx->use_key_prefix && a.key != b.key) {
        return a.key < b.key;
    }
    if (ctx->last_resort_only) {
        int c = csort_cmp_last_resort_at(ctx->plan, ctx->base + a.off, a.len, ctx->base + b.off,
                                         b.len, ctx->depth);
        if (c != 0) return c < 0;
        return a.off < b.off;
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
static void insertion_sort32_key_only(csort_rec32_t *a, size_t n) {
    for (size_t i = 1u; i < n; ++i) {
        csort_rec32_t v = a[i];
        size_t j = i;
        while (j > 0u && v.key < a[j - 1u].key) {
            a[j] = a[j - 1u];
            j--;
        }
        a[j] = v;
    }
}

static void insertion_sort32_off_only(csort_rec32_t *a, size_t n) {
    for (size_t i = 1u; i < n; ++i) {
        csort_rec32_t v = a[i];
        size_t j = i;
        while (j > 0u && v.off < a[j - 1u].off) {
            a[j] = a[j - 1u];
            j--;
        }
        a[j] = v;
    }
}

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

static void parallel_chunk_sort32(csort_pool_t *pool, csort_rec32_t *dst, size_t n,
                                  size_t nthreads, const cmp_ctx_t *ctx) {
    if (pool == nullptr || nthreads <= 1u || n < 8192u) {
        introsort32(dst, n, ctx);
        return;
    }
    if (nthreads > 64u) nthreads = 64u;

    size_t tmp_bytes = 0;
    csort_rec32_t *tmp = nullptr;
    if (!ckd_mul(&tmp_bytes, n, sizeof(csort_rec32_t))) {
        tmp = (csort_rec32_t *)malloc(tmp_bytes);
    }
    if (tmp == nullptr) {
        introsort32(dst, n, ctx);
        return;
    }

    size_t bounds[65];
    chunk_sort32_task_t tasks[64];

    for (size_t t = 0; t <= nthreads; ++t) {
        bounds[t] = (n * t) / nthreads;
    }
    for (size_t t = 0; t < nthreads; ++t) {
        tasks[t].data = dst + bounds[t];
        tasks[t].count = bounds[t + 1u] - bounds[t];
        tasks[t].ctx = ctx;
    }
    csort_pool_run(pool, chunk_sort32_worker, tasks, sizeof(tasks[0]), nthreads);

    csort_rec32_t *cur = dst;
    csort_rec32_t *other = tmp;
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
    free(tmp);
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

// ---- Small-Bucket Key-Only Insertion Sort + Last-Resort Tie Packing ----
static void resolve_last_resort_small(csort_rec32_t *a, size_t n, const csort_plan_t *plan,
                                      const char *base, size_t lr_prefix) {
    if (n <= 1u) return;
    if (plan->no_last_resort) {
        insertion_sort32_off_only(a, n);
        return;
    }
    if (n == 2u) {
        int c = csort_cmp_last_resort_at(plan, base + a[0].off, a[0].len, base + a[1].off,
                                         a[1].len, lr_prefix);
        if (c > 0 || (c == 0 && a[0].off > a[1].off)) {
            csort_rec32_t t = a[0];
            a[0] = a[1];
            a[1] = t;
        }
        return;
    }

    // 1 DRAM touch per record instead of O(n^2) memcmp calls in insertion sort
    bool lr_rev = (plan->cfg.global_opts & CSORT_OPT_REVERSE) != 0;
    for (size_t i = 0; i < n; ++i) {
        if (i + 8u < n) {
            __builtin_prefetch(base + a[i + 8u].off, 0, 0);
        }
        a[i].key = csort_pack_whole_lex_at(base + a[i].off, a[i].len, lr_prefix, lr_rev);
    }
    insertion_sort32_key_only(a, n);

    cmp_ctx_t lr_ctx = {
        .plan = plan,
        .base = base,
        .depth = lr_prefix + 8u,
        .key_idx = CSORT_KEY_LAST_RESORT,
        .use_key_prefix = false,
        .cur_key_exact = false,
        .last_resort_only = true,
    };
    size_t i = 0;
    while (i < n) {
        size_t j = i + 1u;
        while (j < n && a[j].key == a[i].key) j++;
        if (j - i > 1u) {
            insertion_sort32(a + i, j - i, &lr_ctx);
        }
        i = j;
    }
}

static void resolve_small_bucket32(csort_rec32_t *a, size_t n, int shift, size_t matched_depth,
                                   size_t key_idx, bool cur_exact, const csort_plan_t *plan,
                                   const char *base, size_t lr_prefix) {
    if (n <= 1u) return;

    if (key_idx == CSORT_KEY_LAST_RESORT) {
        cmp_ctx_t lr_ctx = {
            .plan = plan,
            .base = base,
            .depth = matched_depth,
            .key_idx = CSORT_KEY_LAST_RESORT,
            .use_key_prefix = false,
            .cur_key_exact = false,
            .last_resort_only = true,
        };
        if (shift >= 0) {
            insertion_sort32_key_only(a, n);
            size_t i = 0;
            while (i < n) {
                size_t j = i + 1u;
                while (j < n && a[j].key == a[i].key) j++;
                if (j - i > 1u) {
                    insertion_sort32(a + i, j - i, &lr_ctx);
                }
                i = j;
            }
        } else {
            insertion_sort32(a, n, &lr_ctx);
        }
        return;
    }

    bool all_keys_done =
        cur_exact && (plan->cfg.key_count == 0u || key_idx + 1u >= plan->cfg.key_count);
    cmp_ctx_t tie_ctx = {
        .plan = plan,
        .base = base,
        .depth = matched_depth,
        .key_idx = key_idx,
        .use_key_prefix = false,
        .cur_key_exact = cur_exact,
        .last_resort_only = false,
    };

    if (shift >= 0) {
        insertion_sort32_key_only(a, n);
        size_t i = 0;
        while (i < n) {
            size_t j = i + 1u;
            while (j < n && a[j].key == a[i].key) j++;
            if (j - i > 1u) {
                if (all_keys_done) {
                    resolve_last_resort_small(a + i, j - i, plan, base, lr_prefix);
                } else {
                    insertion_sort32(a + i, j - i, &tie_ctx);
                }
            }
            i = j;
        }
        return;
    }

    if (all_keys_done) {
        resolve_last_resort_small(a, n, plan, base, lr_prefix);
    } else {
        insertion_sort32(a, n, &tie_ctx);
    }
}

// ---- In-Place Serial American Flag Scatter ----
static void serial_american_flag_scatter32(csort_rec32_t *a, int shift, const size_t hist[256],
                                           size_t b_start[256], unsigned active[256],
                                           size_t *nactive_out) {
    size_t b_cur[256];
    size_t b_end[256];
    size_t nactive = 0;
    size_t sum = 0;
    for (size_t b = 0; b < 256u; ++b) {
        if (hist[b] > 0u) {
            active[nactive++] = (unsigned)b;
            b_start[b] = sum;
            b_cur[b] = sum;
            sum += hist[b];
            b_end[b] = sum;
        }
    }

    for (size_t ai = 0; ai < nactive; ++ai) {
        unsigned b = active[ai];
        size_t lim = b_end[b];
        while (b_cur[b] < lim) {
            size_t p = b_cur[b];
            csort_rec32_t elem = a[p];
            unsigned dst_b = (unsigned)((elem.key >> shift) & 0xFFULL);
            if (dst_b == b) {
                b_cur[b] = p + 1u;
                continue;
            }
            do {
                size_t dp = b_cur[dst_b]++;
                csort_rec32_t next = a[dp];
                a[dp] = elem;
                elem = next;
                dst_b = (unsigned)((elem.key >> shift) & 0xFFULL);
            } while (dst_b != b);
            a[p] = elem;
            b_cur[b] = p + 1u;
        }
    }
    *nactive_out = nactive;
}

// Non-recursive leaf helper so the 32 KiB stack buffer never nests across recursion levels.
__attribute__((noinline)) static void stack_scatter32(csort_rec32_t *a, size_t n, int shift,
                                                      const size_t hist[256], size_t b_start[256],
                                                      unsigned active[256], size_t *nactive_out) {
    csort_rec32_t stk[2048];
    size_t pos[256];
    size_t nactive = 0;
    size_t sum = 0;
    for (size_t b = 0; b < 256u; ++b) {
        if (hist[b] > 0u) {
            active[nactive++] = (unsigned)b;
            b_start[b] = sum;
            pos[b] = sum;
            sum += hist[b];
        }
    }
    for (size_t i = 0; i < n; ++i) {
        unsigned b = (unsigned)((a[i].key >> shift) & 0xFFULL);
        stk[pos[b]++] = a[i];
    }
    memcpy(a, stk, n * sizeof(csort_rec32_t));
    *nactive_out = nactive;
}

// ---- Serial Recursive In-Place MSD 8-bit Radix Sort (Zero tmp Allocation!) ----
static void msd_sort32_serial(csort_rec32_t *a, size_t n, int shift, size_t matched_depth,
                              size_t key_idx, bool cur_exact, uint64_t diff_mask,
                              const csort_plan_t *plan, const char *base, size_t lr_prefix) {
    if (n <= 48u) {
        resolve_small_bucket32(a, n, shift, matched_depth, key_idx, cur_exact, plan, base,
                               lr_prefix);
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
            uint64_t k = a[i].key;
            k_or |= k;
            k_and &= k;
            hist[(unsigned)((k >> shift) & 0xFFULL)]++;
        }
        uint64_t actual_diff = k_or ^ k_and;
        unsigned first_b = (unsigned)((a[0].key >> shift) & 0xFFULL);
        if (hist[first_b] == n) {
            shift = advance_shift_by_diff(shift - 8, actual_diff);
            diff_mask = actual_diff;
            continue;
        }

        size_t b_start[256];
        unsigned active[256];
        size_t nactive = 0;
        if (n <= 2048u) {
            stack_scatter32(a, n, shift, hist, b_start, active, &nactive);
        } else {
            serial_american_flag_scatter32(a, shift, hist, b_start, active, &nactive);
        }

        for (size_t ai = 0; ai < nactive; ++ai) {
            unsigned b = active[ai];
            size_t cnt = hist[b];
            if (cnt > 1u) {
                msd_sort32_serial(a + b_start[b], cnt, shift - 8, matched_depth, key_idx, cur_exact,
                                  actual_diff, plan, base, lr_prefix);
            }
        }
        return;
    }

    // All 8 bytes of current key are identical across [0..n)
    if (key_idx == CSORT_KEY_LAST_RESORT) {
        if (matched_depth < 72u && n >= 64u) {
            size_t next_depth = matched_depth;
            bool lr_rev = (plan->cfg.global_opts & CSORT_OPT_REVERSE) != 0;
            bool has_more = false;
            uint64_t k_or = 0ULL;
            uint64_t k_and = ~0ULL;
            for (size_t i = 0; i < n; ++i) {
                if (i + 16u < n) {
                    __builtin_prefetch(base + a[i + 16u].off, 0, 0);
                }
                if (a[i].len > next_depth) has_more = true;
                uint64_t k = csort_pack_whole_lex_at(base + a[i].off, a[i].len, next_depth, lr_rev);
                a[i].key = k;
                k_or |= k;
                k_and &= k;
            }
            if (has_more) {
                msd_sort32_serial(a, n, 56, next_depth + 8u, CSORT_KEY_LAST_RESORT, false,
                                  k_or ^ k_and, plan, base, lr_prefix);
                return;
            }
        }
        cmp_ctx_t lr_ctx = {
            .plan = plan,
            .base = base,
            .depth = matched_depth,
            .key_idx = CSORT_KEY_LAST_RESORT,
            .use_key_prefix = false,
            .cur_key_exact = false,
            .last_resort_only = true,
        };
        introsort32(a, n, &lr_ctx);
        return;
    }

    csort_fast_mode_t cur_mode = csort_key_fast_mode(plan, key_idx);

    // Fast 1-pass multi-key cascade for short LEX keys (verifies cur_key equality and packs key+1)
    if (cur_mode == CSORT_FAST_LEX && key_idx + 1u < plan->cfg.key_count && n >= 64u) {
        csort_fast_mode_t next_mode = csort_key_fast_mode(plan, key_idx + 1u);
        if (next_mode != CSORT_FAST_NONE) {
            const char *ref_p = nullptr;
            size_t ref_len = 0;
            csort_extract_key(&plan->cfg, &plan->cfg.keys[key_idx], base + a[0].off, a[0].len,
                              &ref_p, &ref_len);
            if (ref_len <= matched_depth) {
                bool all_ok = true;
                bool next_exact = true;
                uint64_t k_or = 0ULL;
                uint64_t k_and = ~0ULL;
                for (size_t i = 0; i < n; ++i) {
                    if (i + 16u < n) {
                        __builtin_prefetch(base + a[i + 16u].off, 0, 0);
                    }
                    uint64_t nk = 0;
                    bool ex = false;
                    if (AG_UNLIKELY(!csort_check_lex_and_pack_next(
                            plan, key_idx, ref_len, base + a[i].off, a[i].len, &nk, &ex))) {
                        all_ok = false;
                        break;
                    }
                    a[i].key = nk;
                    k_or |= nk;
                    k_and &= nk;
                    next_exact = next_exact && ex;
                }
                if (AG_LIKELY(all_ok)) {
                    size_t next_matched = (next_mode == CSORT_FAST_LEX) ? 8u : 0u;
                    msd_sort32_serial(a, n, 56, next_matched, key_idx + 1u, next_exact,
                                      k_or ^ k_and, plan, base, lr_prefix);
                    return;
                }
                cmp_ctx_t ctx = {
                    .plan = plan,
                    .base = base,
                    .depth = 0u,
                    .key_idx = key_idx,
                    .use_key_prefix = false,
                    .cur_key_exact = false,
                    .last_resort_only = false,
                };
                introsort32(a, n, &ctx);
                return;
            }
        }
    }

    // LEX repack next 8 bytes (starting at matched_depth)
    if (cur_mode == CSORT_FAST_LEX && matched_depth < 72u && n >= 64u) {
        size_t next_depth = matched_depth;
        bool has_more = false;
        uint64_t k_or = 0ULL;
        uint64_t k_and = ~0ULL;
        if (plan->whole_line_lex && key_idx == 0u) {
            bool rev = plan->key0_reverse;
            for (size_t i = 0; i < n; ++i) {
                if (i + 16u < n) {
                    __builtin_prefetch(base + a[i + 16u].off, 0, 0);
                }
                if (a[i].len > next_depth) has_more = true;
                uint64_t k = csort_pack_whole_lex_at(base + a[i].off, a[i].len, next_depth, rev);
                a[i].key = k;
                k_or |= k;
                k_and &= k;
            }
        } else {
            for (size_t i = 0; i < n; ++i) {
                if (i + 16u < n) {
                    __builtin_prefetch(base + a[i + 16u].off, 0, 0);
                }
                uint64_t k = csort_pack_lex_at(plan, key_idx, base + a[i].off, a[i].len,
                                               next_depth, &has_more);
                a[i].key = k;
                k_or |= k;
                k_and &= k;
            }
        }
        if (has_more) {
            msd_sort32_serial(a, n, 56, next_depth + 8u, key_idx, false, k_or ^ k_and, plan, base,
                              lr_prefix);
            return;
        }
    }

    // General multi-key radix cascade (from -n / -g / -h / -d or long -k to next key)
    if (key_idx + 1u < plan->cfg.key_count && n >= 64u) {
        csort_fast_mode_t next_mode = csort_key_fast_mode(plan, key_idx + 1u);
        if (next_mode != CSORT_FAST_NONE &&
            (cur_exact || bucket_all_equal_key(plan, base, a, n, key_idx))) {
            size_t nk = key_idx + 1u;
            bool next_exact = true;
            uint64_t k_or = 0ULL;
            uint64_t k_and = ~0ULL;
            for (size_t i = 0; i < n; ++i) {
                if (i + 16u < n) {
                    __builtin_prefetch(base + a[i + 16u].off, 0, 0);
                }
                bool ex = false;
                uint64_t k = csort_pack_key_n_ex(plan, nk, base + a[i].off, a[i].len, &ex);
                a[i].key = k;
                k_or |= k;
                k_and &= k;
                next_exact = next_exact && ex;
            }
            size_t next_matched = (next_mode == CSORT_FAST_LEX) ? 8u : 0u;
            msd_sort32_serial(a, n, 56, next_matched, nk, next_exact, k_or ^ k_and, plan, base,
                              lr_prefix);
            return;
        }
    }

    // All configured keys exhausted & proven equal -> cascade into last-resort radix or off-only
    if (cur_exact && (plan->cfg.key_count == 0u || key_idx + 1u >= plan->cfg.key_count)) {
        if (plan->no_last_resort) {
            cmp_ctx_t ctx = {
                .plan = plan,
                .base = base,
                .depth = matched_depth,
                .key_idx = key_idx,
                .use_key_prefix = false,
                .cur_key_exact = true,
                .last_resort_only = false,
            };
            introsort32(a, n, &ctx);
            return;
        }
        bool lr_rev = (plan->cfg.global_opts & CSORT_OPT_REVERSE) != 0;
        uint64_t k_or = 0ULL;
        uint64_t k_and = ~0ULL;
        for (size_t i = 0; i < n; ++i) {
            if (i + 16u < n) {
                __builtin_prefetch(base + a[i + 16u].off, 0, 0);
            }
            uint64_t k = csort_pack_whole_lex_at(base + a[i].off, a[i].len, lr_prefix, lr_rev);
            a[i].key = k;
            k_or |= k;
            k_and &= k;
        }
        msd_sort32_serial(a, n, 56, lr_prefix + 8u, CSORT_KEY_LAST_RESORT, false, k_or ^ k_and,
                          plan, base, lr_prefix);
        return;
    }

    cmp_ctx_t ctx = {
        .plan = plan,
        .base = base,
        .depth = matched_depth,
        .key_idx = key_idx,
        .use_key_prefix = false,
        .cur_key_exact = cur_exact,
        .last_resort_only = false,
    };
    introsort32(a, n, &ctx);
}

// ---- Parallel In-Place Block Radix Partition (IPS4o-Style, Zero 16 MiB tmp!) ----
#define CSORT_BLK_EMPTY 0xFFFFu

typedef struct {
    alignas(AG_CACHE_LINE) atomic_size_t v;
} padded_atomic_size_t;

typedef struct {
    csort_rec32_t *a;
    uint16_t *blk_tag;
    const uint32_t *gap_blks;
    size_t gap_cnt;
    size_t B;
    size_t K;
    size_t pnt;
    int shift;
    uint8_t byte_to_bkt[256];
    size_t dst_beg[256];
    size_t dst_end[256];
    alignas(AG_CACHE_LINE) atomic_size_t gap_idx;
    padded_atomic_size_t write_pos[256];
} par_part_shared_t;

typedef struct {
    alignas(AG_CACHE_LINE) par_part_shared_t *st;
    size_t tid;
    size_t s_blk;
    size_t e_blk;
    csort_rec32_t *local_buf; // K * B records inside shared scratch
    uint16_t cnt[256];
    bool has_hole;
    bool has_leftover;
    uint16_t hole_bkt;
    uint16_t leftover_bkt;
    size_t hole_blk;
    csort_rec32_t leftover_blk[128];
} par_part_worker_t;

// Reusable scratch allocations across all BFS splits in one msd_sort32_parallel call
typedef struct {
    par_part_shared_t *st;
    par_part_worker_t *pworkers;
    size_t pworkers_cap;
    uint16_t *blk_tag;
    uint32_t *gap_blks;
    size_t max_blocks;
} par_part_reuse_t;

static void par_part_reuse_destroy(par_part_reuse_t *r) {
    free(r->st);
    free(r->pworkers);
    free(r->blk_tag);
    free(r->gap_blks);
    memset(r, 0, sizeof(*r));
}

static bool par_part_reuse_ensure(par_part_reuse_t *r, size_t pnt, size_t M) {
    if (r->st == nullptr) {
        void *st_raw = nullptr;
        if (posix_memalign(&st_raw, AG_CACHE_LINE, sizeof(par_part_shared_t)) != 0 ||
            st_raw == nullptr) {
            return false;
        }
        r->st = (par_part_shared_t *)st_raw;
    }
    if (pnt > r->pworkers_cap) {
        size_t pw_bytes = 0;
        void *pw_raw = nullptr;
        if (ckd_mul(&pw_bytes, pnt, sizeof(par_part_worker_t)) ||
            posix_memalign(&pw_raw, AG_CACHE_LINE, pw_bytes) != 0 || pw_raw == nullptr) {
            return false;
        }
        free(r->pworkers);
        r->pworkers = (par_part_worker_t *)pw_raw;
        r->pworkers_cap = pnt;
    }
    if (M > r->max_blocks) {
        uint16_t *nt = (uint16_t *)malloc(M * sizeof(uint16_t));
        uint32_t *ng = (uint32_t *)malloc(M * sizeof(uint32_t));
        if (nt == nullptr || ng == nullptr) {
            free(nt);
            free(ng);
            return false;
        }
        free(r->blk_tag);
        free(r->gap_blks);
        r->blk_tag = nt;
        r->gap_blks = ng;
        r->max_blocks = M;
    }
    return true;
}

static void par_part_classify_fn(void *arg) {
    par_part_worker_t *w = (par_part_worker_t *)arg;
    par_part_shared_t *st = w->st;
    csort_rec32_t *a = st->a;
    uint16_t *blk_tag = st->blk_tag;
    const uint8_t *b2k = st->byte_to_bkt;
    size_t B = st->B;
    int shift = st->shift;
    csort_rec32_t *lbuf = w->local_buf;
    uint16_t *cnt = w->cnt;
    memset(cnt, 0, st->K * sizeof(uint16_t));

    csort_rec32_t cur[128];
    size_t blk_bytes = B * sizeof(csort_rec32_t);
    size_t wp = w->s_blk;

    for (size_t r = w->s_blk; r < w->e_blk; ++r) {
        memcpy(cur, a + r * B, blk_bytes);
        for (size_t i = 0; i < B; ++i) {
            unsigned k = b2k[(unsigned)((cur[i].key >> shift) & 0xFFULL)];
            csort_rec32_t *db = lbuf + (size_t)k * B;
            size_t c = cnt[k];
            db[c++] = cur[i];
            if (c == B) {
                memcpy(a + wp * B, db, blk_bytes);
                blk_tag[wp] = (uint16_t)k;
                wp++;
                c = 0;
            }
            cnt[k] = (uint16_t)c;
        }
    }
    for (size_t q = wp; q < w->e_blk; ++q) {
        blk_tag[q] = CSORT_BLK_EMPTY;
    }
}

static void par_part_gap_fn(void *arg) {
    par_part_worker_t *w = (par_part_worker_t *)arg;
    par_part_shared_t *st = w->st;
    csort_rec32_t *a = st->a;
    uint16_t *blk_tag = st->blk_tag;
    size_t B = st->B;
    size_t blk_bytes = B * sizeof(csort_rec32_t);
    csort_rec32_t blk_x[128];
    csort_rec32_t blk_y[128];

    for (;;) {
        size_t gi = atomic_fetch_add_explicit(&st->gap_idx, 1u, memory_order_relaxed);
        if (gi >= st->gap_cnt) break;
        size_t q = st->gap_blks[gi];
        unsigned d = blk_tag[q];
        memcpy(blk_x, a + q * B, blk_bytes);
        blk_tag[q] = CSORT_BLK_EMPTY;
        for (;;) {
            size_t s = atomic_fetch_add_explicit(&st->write_pos[d].v, 1u, memory_order_relaxed);
            unsigned cur_tag = blk_tag[s];
            if (cur_tag == d) continue;
            if (cur_tag == CSORT_BLK_EMPTY) {
                memcpy(a + s * B, blk_x, blk_bytes);
                blk_tag[s] = (uint16_t)d;
                break;
            }
            memcpy(blk_y, a + s * B, blk_bytes);
            memcpy(a + s * B, blk_x, blk_bytes);
            blk_tag[s] = (uint16_t)d;
            memcpy(blk_x, blk_y, blk_bytes);
            d = cur_tag;
        }
    }
}

static void par_part_cycle_fn(void *arg) {
    par_part_worker_t *w = (par_part_worker_t *)arg;
    par_part_shared_t *st = w->st;
    csort_rec32_t *a = st->a;
    uint16_t *blk_tag = st->blk_tag;
    size_t B = st->B;
    size_t K = st->K;
    size_t blk_bytes = B * sizeof(csort_rec32_t);
    csort_rec32_t blk_x[128];
    csort_rec32_t blk_y[128];

    size_t start_k = (w->tid * K) / st->pnt;
    for (size_t step = 0; step < K; ++step) {
        unsigned k = (unsigned)((start_k + step) % K);
        size_t kend = st->dst_end[k];
        for (;;) {
            size_t s = atomic_fetch_add_explicit(&st->write_pos[k].v, 1u, memory_order_relaxed);
            if (s >= kend) break;
            unsigned cur_tag = blk_tag[s];
            if (cur_tag == k) continue;

            memcpy(blk_x, a + s * B, blk_bytes);
            unsigned d = cur_tag;
            for (;;) {
                size_t ns =
                    atomic_fetch_add_explicit(&st->write_pos[d].v, 1u, memory_order_relaxed);
                if (ns >= st->dst_end[d]) {
                    if (d == k) {
                        memcpy(a + s * B, blk_x, blk_bytes);
                        blk_tag[s] = (uint16_t)k;
                        break;
                    }
                    w->has_hole = true;
                    w->hole_bkt = (uint16_t)k;
                    w->hole_blk = s;
                    w->has_leftover = true;
                    w->leftover_bkt = (uint16_t)d;
                    memcpy(w->leftover_blk, blk_x, blk_bytes);
                    return;
                }
                unsigned nt_tag = blk_tag[ns];
                if (nt_tag == d) continue;
                memcpy(blk_y, a + ns * B, blk_bytes);
                memcpy(a + ns * B, blk_x, blk_bytes);
                blk_tag[ns] = (uint16_t)d;
                memcpy(blk_x, blk_y, blk_bytes);
                d = nt_tag;
            }
        }
    }
}

static void par_inplace_partition32(csort_pool_t *pool, par_part_reuse_t *reuse, csort_rec32_t *a,
                                    size_t n, int shift, const size_t global_hist[256], size_t nt,
                                    size_t b_off_out[256]) {
    uint8_t byte_to_bkt[256];
    size_t bkt_hist[256];
    size_t K = 0;
    size_t sum = 0;
    for (size_t b = 0; b < 256u; ++b) {
        b_off_out[b] = sum;
        if (global_hist[b] > 0u) {
            byte_to_bkt[b] = (uint8_t)K;
            bkt_hist[K] = global_hist[b];
            K++;
            sum += global_hist[b];
        }
    }
    if (K <= 1u) return;

    // Keep staging buffers <= 2.25 MiB (exact match for 2 x 1.125 MiB double-buffered output slabs!)
    constexpr size_t k_scratch_budget = 2304u * 1024u;
    size_t B = (K <= 32u) ? 128u : 64u;
    size_t per_thread_bytes = K * B * sizeof(csort_rec32_t);
    size_t max_pnt = k_scratch_budget / per_thread_bytes;
    size_t pnt = (nt < max_pnt) ? nt : max_pnt;
    size_t M = n / B;

    if (pool == nullptr || pnt <= 1u || M < pnt * 4u) {
        size_t b_start[256];
        unsigned active[256];
        size_t nactive = 0;
        serial_american_flag_scatter32(a, shift, global_hist, b_start, active, &nactive);
        return;
    }

    size_t scratch_need = pnt * per_thread_bytes;
    csort_rec32_t *scratch = (csort_rec32_t *)csort_pool_scratch(pool, scratch_need);
    if (scratch == nullptr || !par_part_reuse_ensure(reuse, pnt, M)) {
        size_t b_start[256];
        unsigned active[256];
        size_t nactive = 0;
        serial_american_flag_scatter32(a, shift, global_hist, b_start, active, &nactive);
        return;
    }

    par_part_shared_t *st = reuse->st;
    par_part_worker_t *pworkers = reuse->pworkers;
    uint16_t *blk_tag = reuse->blk_tag;
    uint32_t *gap_blks = reuse->gap_blks;

    st->a = a;
    st->blk_tag = blk_tag;
    st->gap_blks = gap_blks;
    st->B = B;
    st->K = K;
    st->pnt = pnt;
    st->shift = shift;
    memcpy(st->byte_to_bkt, byte_to_bkt, sizeof(byte_to_bkt));

    for (size_t t = 0; t < pnt; ++t) {
        pworkers[t].st = st;
        pworkers[t].tid = t;
        pworkers[t].s_blk = (M * t) / pnt;
        pworkers[t].e_blk = (M * (t + 1u)) / pnt;
        pworkers[t].local_buf = scratch + t * K * B;
        pworkers[t].has_hole = false;
        pworkers[t].has_leftover = false;
    }

    // Save < B tail elements on stack so all M aligned blocks classify without overflow
    size_t tail_n = n - M * B;
    csort_rec32_t tail_save[128];
    uint8_t tail_bkt[128];
    for (size_t i = 0; i < tail_n; ++i) {
        tail_save[i] = a[M * B + i];
        tail_bkt[i] = byte_to_bkt[(unsigned)((tail_save[i].key >> shift) & 0xFFULL)];
    }

    // Phase 1: Parallel local block classification
    csort_pool_run(pool, par_part_classify_fn, pworkers, sizeof(pworkers[0]), pnt);

    // Compute exact bucket element ranges and aligned block ownership
    size_t bkt_start[256];
    size_t bkt_end[256];
    size_t blk_begin[256];
    size_t blk_end[256];
    size_t full_blks[256];
    memset(full_blks, 0, K * sizeof(size_t));
    for (size_t q = 0; q < M; ++q) {
        uint16_t tag = blk_tag[q];
        if (tag != CSORT_BLK_EMPTY) {
            full_blks[tag]++;
        }
    }

    size_t acc = 0;
    for (size_t k = 0; k < K; ++k) {
        bkt_start[k] = acc;
        acc += bkt_hist[k];
        bkt_end[k] = acc;
        blk_begin[k] = bkt_start[k] / B;
        blk_end[k] = bkt_end[k] / B;
        st->dst_beg[k] = blk_begin[k];
        st->dst_end[k] = blk_begin[k] + full_blks[k];
        atomic_init(&st->write_pos[k].v, st->dst_beg[k]);
    }

    // Collect overflow-gap blocks (outside all [dst_beg, dst_end))
    size_t gap_cnt = 0;
    for (size_t k = 0; k < K; ++k) {
        for (size_t q = st->dst_end[k]; q < blk_end[k]; ++q) {
            if (blk_tag[q] != CSORT_BLK_EMPTY) {
                gap_blks[gap_cnt++] = (uint32_t)q;
            }
        }
    }

    size_t blk_bytes = B * sizeof(csort_rec32_t);
    if (M <= 4096u) {
        // L2-resident serial block permutation: avoids 2 thread-pool barriers on sub-512K buckets!
        csort_rec32_t blk_x[128];
        csort_rec32_t blk_y[128];
        size_t wp[256];
        for (size_t k = 0; k < K; ++k) {
            wp[k] = st->dst_beg[k];
        }
        // Drain overflow gaps into CSORT_BLK_EMPTY slots
        for (size_t gi = 0; gi < gap_cnt; ++gi) {
            size_t q = gap_blks[gi];
            unsigned d = blk_tag[q];
            memcpy(blk_x, a + q * B, blk_bytes);
            blk_tag[q] = CSORT_BLK_EMPTY;
            for (;;) {
                size_t s = wp[d]++;
                unsigned ct = blk_tag[s];
                if (ct == d) continue;
                if (ct == CSORT_BLK_EMPTY) {
                    memcpy(a + s * B, blk_x, blk_bytes);
                    blk_tag[s] = (uint16_t)d;
                    break;
                }
                memcpy(blk_y, a + s * B, blk_bytes);
                memcpy(a + s * B, blk_x, blk_bytes);
                blk_tag[s] = (uint16_t)d;
                memcpy(blk_x, blk_y, blk_bytes);
                d = ct;
            }
        }
        // Permute pure cycles
        for (size_t k = 0; k < K; ++k) {
            size_t kend = st->dst_end[k];
            while (wp[k] < kend) {
                size_t s = wp[k]++;
                unsigned ct = blk_tag[s];
                if (ct == (unsigned)k) continue;
                memcpy(blk_x, a + s * B, blk_bytes);
                unsigned d = ct;
                for (;;) {
                    if (d == (unsigned)k) {
                        memcpy(a + s * B, blk_x, blk_bytes);
                        blk_tag[s] = (uint16_t)k;
                        break;
                    }
                    size_t ns = wp[d]++;
                    unsigned nt_tag = blk_tag[ns];
                    if (nt_tag == d) continue;
                    memcpy(blk_y, a + ns * B, blk_bytes);
                    memcpy(a + ns * B, blk_x, blk_bytes);
                    blk_tag[ns] = (uint16_t)d;
                    memcpy(blk_x, blk_y, blk_bytes);
                    d = nt_tag;
                }
            }
        }
    } else {
        st->gap_cnt = gap_cnt;
        atomic_init(&st->gap_idx, 0u);

        // Phase 2a: Parallel drain of overflow-gap blocks into empty slots
        if (gap_cnt > 0u) {
            size_t gnt = (gap_cnt < pnt) ? gap_cnt : pnt;
            csort_pool_run(pool, par_part_gap_fn, pworkers, sizeof(pworkers[0]), gnt);
        }

        // Phase 2b: Parallel cycle permutation across all full-block target ranges
        for (;;) {
            bool any_rem = false;
            for (size_t k = 0; k < K; ++k) {
                if (atomic_load_explicit(&st->write_pos[k].v, memory_order_relaxed) <
                    st->dst_end[k]) {
                    any_rem = true;
                    break;
                }
            }
            if (!any_rem) break;

            for (size_t t = 0; t < pnt; ++t) {
                pworkers[t].has_hole = false;
                pworkers[t].has_leftover = false;
            }
            csort_pool_run(pool, par_part_cycle_fn, pworkers, sizeof(pworkers[0]), pnt);

            // Close any cross-thread holes (at most pnt blocks)
            for (size_t t = 0; t < pnt; ++t) {
                if (!pworkers[t].has_leftover) continue;
                uint16_t d = pworkers[t].leftover_bkt;
                for (size_t h = 0; h < pnt; ++h) {
                    if (pworkers[h].has_hole && pworkers[h].hole_bkt == d) {
                        size_t hs = pworkers[h].hole_blk;
                        memcpy(a + hs * B, pworkers[t].leftover_blk, blk_bytes);
                        blk_tag[hs] = d;
                        pworkers[h].has_hole = false;
                        pworkers[t].has_leftover = false;
                        break;
                    }
                }
            }
        }
    }

    // Phase 3: Reverse-order exact boundary & partial-buffer placement (zero extra memory!)
    for (size_t k = K; k > 0u; --k) {
        size_t bk = k - 1u;
        size_t rem_start = bkt_start[bk] - blk_begin[bk] * B;
        size_t full_elems = full_blks[bk] * B;
        if (full_elems > 0u && rem_start > 0u) {
            memcpy(a + (blk_begin[bk] + full_blks[bk]) * B, a + blk_begin[bk] * B,
                   rem_start * sizeof(csort_rec32_t));
        }
        size_t wp = bkt_start[bk] + full_elems;
        for (size_t t = 0; t < pnt; ++t) {
            size_t c = pworkers[t].cnt[bk];
            if (c > 0u) {
                memcpy(a + wp, pworkers[t].local_buf + bk * B, c * sizeof(csort_rec32_t));
                wp += c;
            }
        }
        for (size_t ti = 0; ti < tail_n; ++ti) {
            if (tail_bkt[ti] == (uint8_t)bk) {
                a[wp++] = tail_save[ti];
            }
        }
    }
}

// ---- Parallel BFS-Large + LPT-Leaf In-Place MSD 8-bit Radix Sort ----
typedef struct {
    alignas(AG_CACHE_LINE) size_t hist[256];
    csort_rec32_t *recs;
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
    const csort_rec32_t *src = w->recs;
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

static void par_repack_fn(void *arg) {
    par_radix_worker_t *w = (par_radix_worker_t *)arg;
    csort_rec32_t *src = w->recs;
    const char *base = w->base;
    const csort_plan_t *plan = w->plan;
    size_t nd = w->next_depth;
    bool any = false;
    uint64_t k_or = 0ULL;
    uint64_t k_and = ~0ULL;
    if (w->key_idx == CSORT_KEY_LAST_RESORT) {
        bool lr_rev = (plan->cfg.global_opts & CSORT_OPT_REVERSE) != 0;
        for (size_t i = w->start; i < w->end; ++i) {
            if (i + 16u < w->end) {
                __builtin_prefetch(base + src[i + 16u].off, 0, 0);
            }
            if (src[i].len > nd) any = true;
            uint64_t k = csort_pack_whole_lex_at(base + src[i].off, src[i].len, nd, lr_rev);
            src[i].key = k;
            k_or |= k;
            k_and &= k;
        }
    } else if (plan->whole_line_lex && w->key_idx == 0u) {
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
    csort_rec32_t *src = w->recs;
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
    csort_rec32_t *src = w->recs;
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
    const radix_job_t *jobs;
    size_t job_count;
    const csort_plan_t *plan;
    const char *base;
    size_t lr_prefix;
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
        msd_sort32_serial(lp->dst + j.off, j.cnt, j.shift, j.depth, j.key_idx, j.cur_exact,
                          j.diff_mask, lp->plan, lp->base, lp->lr_prefix);
    }
}

static void msd_sort32_parallel(csort_pool_t *pool, csort_rec32_t *dst, size_t n, int init_shift,
                                size_t init_depth, size_t init_key_idx, bool init_exact,
                                uint64_t init_diff, size_t nthreads, const csort_plan_t *plan,
                                const char *base, size_t lr_prefix,
                                const size_t *precomp_global_hist) {
    if (pool == nullptr || nthreads <= 1u || n < 16384u) {
        msd_sort32_serial(dst, n, init_shift, init_depth, init_key_idx, init_exact, init_diff,
                          plan, base, lr_prefix);
        return;
    }
    if (nthreads > 64u) nthreads = 64u;

    size_t workers_bytes = 0;
    void *workers_raw = nullptr;
    if (ckd_mul(&workers_bytes, nthreads, sizeof(par_radix_worker_t)) ||
        posix_memalign(&workers_raw, AG_CACHE_LINE, workers_bytes) != 0 ||
        workers_raw == nullptr) {
        msd_sort32_serial(dst, n, init_shift, init_depth, init_key_idx, init_exact, init_diff,
                          plan, base, lr_prefix);
        return;
    }
    memset(workers_raw, 0, workers_bytes);
    par_radix_worker_t *workers = (par_radix_worker_t *)workers_raw;

    // Keep buckets <= n/nthreads (min 48K) in L2-resident LPT leaf wave instead of serial BFS!
    size_t par_thresh = n / nthreads;
    if (par_thresh < 49152u) par_thresh = 49152u;

    par_part_reuse_t part_reuse = {0};
    job_vec_t large_q = {0};
    job_vec_t leaf_q = {0};

    radix_job_t root = {
        .off = 0u,
        .cnt = n,
        .shift = init_shift,
        .depth = init_depth,
        .key_idx = init_key_idx,
        .cur_exact = init_exact,
        .diff_mask = init_diff,
    };
    if (!job_vec_push(&large_q, root)) {
        free(workers);
        msd_sort32_serial(dst, n, init_shift, init_depth, init_key_idx, init_exact, init_diff,
                          plan, base, lr_prefix);
        return;
    }

    bool can_use_precomp = (precomp_global_hist != nullptr && init_shift == 56);
    size_t q_head = 0;

    while (q_head < large_q.len) {
        radix_job_t j = large_q.items[q_head++];
        csort_rec32_t *src = dst + j.off;
        size_t cnt = j.cnt;
        int shift = j.shift;

        bool use_precomp = (can_use_precomp && q_head == 1u);
        can_use_precomp = false;

        if (!use_precomp && j.diff_mask != ~0ULL) {
            shift = advance_shift_by_diff(shift, j.diff_mask);
        }

        for (size_t t = 0; t < nthreads; ++t) {
            workers[t].start = (cnt * t) / nthreads;
            workers[t].end = (cnt * (t + 1u)) / nthreads;
            workers[t].recs = src;
            workers[t].plan = plan;
            workers[t].base = base;
            workers[t].key_idx = j.key_idx;
        }

        bool split_done = false;
        size_t global_hist[256];

        while (shift >= 0) {
            uint64_t actual_diff = j.diff_mask;
            if (use_precomp) {
                memcpy(global_hist, precomp_global_hist, sizeof(global_hist));
                use_precomp = false;
            } else {
                for (size_t t = 0; t < nthreads; ++t) {
                    workers[t].shift = shift;
                }
                csort_pool_run(pool, par_hist_fn, workers, sizeof(workers[0]), nthreads);
                uint64_t k_or = 0ULL;
                uint64_t k_and = ~0ULL;
                memset(global_hist, 0, sizeof(global_hist));
                for (size_t t = 0; t < nthreads; ++t) {
                    if (workers[t].start < workers[t].end) {
                        k_or |= workers[t].key_or;
                        k_and &= workers[t].key_and;
                    }
                    for (size_t b = 0; b < 256u; ++b) {
                        global_hist[b] += workers[t].hist[b];
                    }
                }
                actual_diff = k_or ^ k_and;
            }

            unsigned first_b = (unsigned)((src[0].key >> shift) & 0xFFULL);
            if (global_hist[first_b] == cnt) {
                shift = advance_shift_by_diff(shift - 8, actual_diff);
                j.diff_mask = actual_diff;
                continue;
            }

            size_t b_off[256];
            par_inplace_partition32(pool, &part_reuse, src, cnt, shift, global_hist, nthreads,
                                    b_off);

            for (size_t b = 0; b < 256u; ++b) {
                size_t bc = global_hist[b];
                if (bc <= 1u) continue;
                size_t bo = j.off + b_off[b];
                radix_job_t child = {
                    .off = bo,
                    .cnt = bc,
                    .shift = shift - 8,
                    .depth = j.depth,
                    .key_idx = j.key_idx,
                    .cur_exact = j.cur_exact,
                    .diff_mask = actual_diff,
                };
                if (bc >= par_thresh) {
                    if (!job_vec_push(&large_q, child)) {
                        msd_sort32_serial(dst + bo, bc, child.shift, child.depth, child.key_idx,
                                          child.cur_exact, child.diff_mask, plan, base, lr_prefix);
                    }
                } else {
                    if (!job_vec_push(&leaf_q, child)) {
                        msd_sort32_serial(dst + bo, bc, child.shift, child.depth, child.key_idx,
                                          child.cur_exact, child.diff_mask, plan, base, lr_prefix);
                    }
                }
            }
            split_done = true;
            break;
        }

        if (split_done) continue;

        // All 8 bytes of current key are identical across this entire large bucket!
        if (j.key_idx == CSORT_KEY_LAST_RESORT) {
            if (j.depth < 72u) {
                size_t next_depth = j.depth;
                for (size_t t = 0; t < nthreads; ++t) {
                    workers[t].recs = src;
                    workers[t].next_depth = next_depth;
                    workers[t].key_idx = CSORT_KEY_LAST_RESORT;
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
                        .depth = next_depth + 8u,
                        .key_idx = CSORT_KEY_LAST_RESORT,
                        .cur_exact = false,
                        .diff_mask = k_or ^ k_and,
                    };
                    (void)job_vec_push(&large_q, next_j);
                    continue;
                }
            }
            cmp_ctx_t lr_ctx = {
                .plan = plan,
                .base = base,
                .depth = j.depth,
                .key_idx = CSORT_KEY_LAST_RESORT,
                .use_key_prefix = false,
                .cur_key_exact = false,
                .last_resort_only = true,
            };
            parallel_chunk_sort32(pool, src, cnt, nthreads, &lr_ctx);
            continue;
        }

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
                if (ref_len <= j.depth) {
                    for (size_t t = 0; t < nthreads; ++t) {
                        workers[t].recs = src;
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
                            .depth = (next_mode == CSORT_FAST_LEX) ? 8u : 0u,
                            .key_idx = j.key_idx + 1u,
                            .cur_exact = next_exact,
                            .diff_mask = k_or ^ k_and,
                        };
                        (void)job_vec_push(&large_q, next_j);
                        cascaded = true;
                    } else {
                        cmp_ctx_t ctx = {
                            .plan = plan,
                            .base = base,
                            .depth = 0u,
                            .key_idx = j.key_idx,
                            .use_key_prefix = false,
                            .cur_key_exact = false,
                            .last_resort_only = false,
                        };
                        parallel_chunk_sort32(pool, src, cnt, nthreads, &ctx);
                        cascaded = true;
                    }
                }
            }
        }
        if (cascaded) continue;

        // Parallel LEX repack (starting at matched_depth = j.depth)
        if (cur_mode == CSORT_FAST_LEX && j.depth < 72u) {
            size_t next_depth = j.depth;
            for (size_t t = 0; t < nthreads; ++t) {
                workers[t].recs = src;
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
                    .depth = next_depth + 8u,
                    .key_idx = j.key_idx,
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
                    workers[t].recs = src;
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
                    .depth = (next_mode == CSORT_FAST_LEX) ? 8u : 0u,
                    .key_idx = nk,
                    .cur_exact = next_exact,
                    .diff_mask = k_or ^ k_and,
                };
                (void)job_vec_push(&large_q, next_j);
                continue;
            }
        }

        // Parallel last-resort cascade when all configured keys are proven equal
        if (j.cur_exact &&
            (plan->cfg.key_count == 0u || j.key_idx + 1u >= plan->cfg.key_count) &&
            !plan->no_last_resort) {
            for (size_t t = 0; t < nthreads; ++t) {
                workers[t].recs = src;
                workers[t].next_depth = lr_prefix;
                workers[t].key_idx = CSORT_KEY_LAST_RESORT;
                workers[t].has_more = false;
            }
            csort_pool_run(pool, par_repack_fn, workers, sizeof(workers[0]), nthreads);
            uint64_t k_or = 0ULL;
            uint64_t k_and = ~0ULL;
            for (size_t t = 0; t < nthreads; ++t) {
                if (workers[t].start < workers[t].end) {
                    k_or |= workers[t].key_or;
                    k_and &= workers[t].key_and;
                }
            }
            radix_job_t next_j = {
                .off = j.off,
                .cnt = cnt,
                .shift = 56,
                .depth = lr_prefix + 8u,
                .key_idx = CSORT_KEY_LAST_RESORT,
                .cur_exact = false,
                .diff_mask = k_or ^ k_and,
            };
            (void)job_vec_push(&large_q, next_j);
            continue;
        }

        cmp_ctx_t ctx = {
            .plan = plan,
            .base = base,
            .depth = j.depth,
            .key_idx = j.key_idx,
            .use_key_prefix = false,
            .cur_key_exact = j.cur_exact,
            .last_resort_only = false,
        };
        parallel_chunk_sort32(pool, src, cnt, nthreads, &ctx);
    }

    par_part_reuse_destroy(&part_reuse);
    free(workers);
    free(large_q.items);

    // Dispatch ALL leaf buckets in ONE globally balanced LPT parallel wave!
    if (leaf_q.len > 0u) {
        if (leaf_q.len > 1u && leaf_q.len <= 8192u) {
            sort_jobs_desc(leaf_q.items, leaf_q.len);
        }
        leaf_pool_t lp = {
            .dst = dst,
            .jobs = leaf_q.items,
            .job_count = leaf_q.len,
            .plan = plan,
            .base = base,
            .lr_prefix = lr_prefix,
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

// ---- Common Prefix & Compound 2-Key Sampling ----
typedef struct {
    const char *k0_ref;
    size_t k0_prefix;
    const char *lr_ref;
    size_t lr_prefix;
    csort_compound_t compound;
} sample_info_t;

static void sample_prefixes_and_compound(const csort_plan_t *plan, const char *buf, size_t len,
                                         sample_info_t *info) {
    memset(info, 0, sizeof(*info));
    unsigned char delim = plan->cfg.delim;
    const char *lines[64];
    size_t lens[64];
    size_t nsamples = 0;

    // First line
    const char *nl0 = (const char *)memchr(buf, (int)delim, len);
    lines[0] = buf;
    lens[0] = (nl0 != nullptr) ? (size_t)(nl0 - buf) : len;
    nsamples = 1u;

    constexpr size_t k_samples = 64u;
    for (size_t s = 1u; s < k_samples; ++s) {
        size_t probe = (len * s) / k_samples;
        const char *hit = (const char *)memchr(buf + probe, (int)delim, len - probe);
        if (hit == nullptr) break;
        size_t ls = (size_t)(hit - buf) + 1u;
        if (ls >= len) break;
        const char *nl = (const char *)memchr(buf + ls, (int)delim, len - ls);
        lines[nsamples] = buf + ls;
        lens[nsamples] = (nl != nullptr) ? (size_t)(nl - (buf + ls)) : (len - ls);
        nsamples++;
    }
    if (nsamples < 2u) return;

    // Whole-line common prefix (used for whole_line_lex AND last-resort tie skip)
    if (plan->whole_line_lex || !plan->no_last_resort) {
        size_t pfx = (lens[0] > 128u) ? 128u : lens[0];
        for (size_t s = 1u; s < nsamples && pfx > 0u; ++s) {
            if (lens[s] < pfx) pfx = lens[s];
            size_t k = 0;
            while (k < pfx && lines[0][k] == lines[s][k]) k++;
            pfx = k;
        }
        info->lr_ref = lines[0];
        info->lr_prefix = pfx;
    }

    // Key0 common prefix + compound 2-key eligibility for LEX primary key (non-folded)
    if (plan->fast_mode == CSORT_FAST_LEX && !plan->key0_fold) {
        if (plan->whole_line_lex) {
            info->k0_ref = info->lr_ref;
            info->k0_prefix = info->lr_prefix;
            return;
        }

        const char *kp0 = nullptr;
        size_t kl0 = 0;
        if (!plan->whole_line_fast) {
            csort_extract_key(&plan->cfg, &plan->cfg.keys[0], lines[0], lens[0], &kp0, &kl0);
        } else {
            kp0 = lines[0];
            kl0 = lens[0];
            if (plan->key0_blanks) {
                while (kl0 > 0u && (*kp0 == ' ' || *kp0 == '\t')) {
                    kp0++;
                    kl0--;
                }
            }
        }
        size_t kpfx = (kl0 > 128u) ? 128u : kl0;
        size_t kmax = kl0;
        bool has_nul = (kl0 > 0u && memchr(kp0, '\0', kl0) != nullptr);

        for (size_t s = 1u; s < nsamples; ++s) {
            const char *kp = nullptr;
            size_t kl = 0;
            if (!plan->whole_line_fast) {
                csort_extract_key(&plan->cfg, &plan->cfg.keys[0], lines[s], lens[s], &kp, &kl);
            } else {
                kp = lines[s];
                kl = lens[s];
                if (plan->key0_blanks) {
                    while (kl > 0u && (*kp == ' ' || *kp == '\t')) {
                        kp++;
                        kl--;
                    }
                }
            }
            if (kl > kmax) kmax = kl;
            if (kl < kpfx) kpfx = kl;
            size_t k = 0;
            while (k < kpfx && kp0[k] == kp[k]) k++;
            kpfx = k;
            if (!has_nul && kl > 0u && memchr(kp, '\0', kl) != nullptr) {
                has_nul = true;
            }
        }

        info->k0_ref = kp0;
        info->k0_prefix = kpfx;

        // Compound 2-key pack when key0 suffix fits in 1..4 NUL-free bytes and key1 is NUM or LEX
        if (plan->cfg.key_count >= 2u && !has_nul && kmax >= kpfx) {
            size_t rem_max = kmax - kpfx;
            if (rem_max == 0u) rem_max = 1u;
            if (rem_max <= 4u) {
                csort_fast_mode_t k1_mode = csort_key_fast_mode(plan, 1u);
                if (k1_mode == CSORT_FAST_NUM || k1_mode == CSORT_FAST_LEX) {
                    const csort_cfg_t *cfg = &plan->cfg;
                    const csort_key_t *k0 = &cfg->keys[0];
                    const csort_key_t *k1 = &cfg->keys[1];
                    info->compound.active = true;
                    info->compound.k0_ref = kp0;
                    info->compound.k0_prefix = kpfx;
                    info->compound.k0_bytes = rem_max;
                    info->compound.k1_bits = (8u - rem_max) * 8u;
                    info->compound.k1_mode = k1_mode;
                    info->compound.k0_rev = plan->key0_reverse;
                    info->compound.k1_rev = (k1->opts & CSORT_OPT_REVERSE) != 0;
                    info->compound.k1_fold = (k1->opts & CSORT_OPT_FOLD) != 0;
                    info->compound.fast_sep_pair =
                        (cfg->has_sep && k0->end_field == k0->start_field && k0->end_char == 0u &&
                         k0->start_char == 1u && !k0->skip_blanks_start &&
                         k1->start_field > k0->end_field && k1->end_field == k1->start_field &&
                         k1->end_char == 0u && k1->start_char == 1u && !k1->skip_blanks_start);
                }
            }
        }
    }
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
    const char *lr_ref;
    size_t lr_prefix;
    const csort_compound_t *compound;
    uint64_t key_or;
    uint64_t key_and;
    bool prefix_ok;
    bool lr_prefix_ok;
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
                              const char *lr_ref, size_t lr_prefix,
                              const csort_compound_t *compound, uint64_t *k_or, uint64_t *k_and,
                              bool *prefix_ok, bool *lr_prefix_ok, bool *all_exact) {
    const char *lp = base + line_start;
    if (lr_prefix > 0u && *lr_prefix_ok) {
        if (AG_UNLIKELY(line_len < lr_prefix || memcmp(lp, lr_ref, lr_prefix) != 0)) {
            *lr_prefix_ok = false;
        }
    }

    uint64_t k = 0ULL;
    if (compound != nullptr) {
        bool ex = false;
        k = csort_pack_compound(plan, compound, lp, line_len, prefix_ok, &ex);
        if (!ex) *all_exact = false;
    } else if (prefix_len > 0u) {
        if (plan->whole_line_lex) {
            if (AG_LIKELY(*prefix_ok && line_len >= prefix_len &&
                          memcmp(lp, ref_prefix, prefix_len) == 0)) {
                k = csort_pack_whole_lex_at(lp, line_len, prefix_len, plan->key0_reverse);
            } else {
                *prefix_ok = false;
                k = 0ULL;
            }
        } else {
            k = csort_pack_key0_prefix(plan, lp, line_len, ref_prefix, prefix_len, prefix_ok);
        }
    } else if (plan->fast_mode != CSORT_FAST_NONE) {
        bool ex = false;
        k = csort_pack_key0_ex(plan, lp, line_len, &ex);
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
    const char *lr_ref = w->lr_ref;
    size_t lr_prefix = w->lr_prefix;
    const csort_compound_t *compound = w->compound;
    if (hist != nullptr) {
        memset(hist, 0, 256u * sizeof(size_t));
    }

    uint64_t k_or = 0ULL;
    uint64_t k_and = ~0ULL;
    bool prefix_ok = true;
    bool lr_prefix_ok = (lr_prefix > 0u);
    bool all_exact = (compound != nullptr)
                         ? (compound->k1_mode == CSORT_FAST_NUM)
                         : (plan->fast_mode == CSORT_FAST_NUM ||
                            plan->fast_mode == CSORT_FAST_GNUM ||
                            plan->fast_mode == CSORT_FAST_MONTH);
    size_t line_start = pos;

    __m128i vd = _mm_set1_epi8((char)delim);
    while (pos + 16u <= end) {
        __m128i v = _mm_loadu_si128((const __m128i *)(const void *)(base + pos));
        uint32_t mask = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(v, vd));
        while (mask != 0u) {
            unsigned bit = (unsigned)__builtin_ctz(mask);
            size_t dpos = pos + (size_t)bit;
            emit_rec32(out, &idx, plan, base, line_start, dpos - line_start, hist, ref_prefix,
                       prefix_len, lr_ref, lr_prefix, compound, &k_or, &k_and, &prefix_ok,
                       &lr_prefix_ok, &all_exact);
            line_start = dpos + 1u;
            mask &= mask - 1u;
        }
        pos += 16u;
    }

    while (pos < end) {
        const char *hit = (const char *)memchr(base + pos, (int)delim, end - pos);
        if (hit == nullptr) break;
        size_t dpos = (size_t)(hit - base);
        emit_rec32(out, &idx, plan, base, line_start, dpos - line_start, hist, ref_prefix,
                   prefix_len, lr_ref, lr_prefix, compound, &k_or, &k_and, &prefix_ok,
                   &lr_prefix_ok, &all_exact);
        line_start = dpos + 1u;
        pos = line_start;
    }

    if (end == w->total_len && line_start < end) {
        emit_rec32(out, &idx, plan, base, line_start, end - line_start, hist, ref_prefix,
                   prefix_len, lr_ref, lr_prefix, compound, &k_or, &k_and, &prefix_ok,
                   &lr_prefix_ok, &all_exact);
    }
    w->key_or = k_or;
    w->key_and = k_and;
    w->prefix_ok = prefix_ok;
    w->lr_prefix_ok = lr_prefix_ok;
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
    const char *lr_ref = w->lr_ref;
    size_t lr_prefix = w->lr_prefix;
    const csort_compound_t *compound = w->compound;
    if (hist != nullptr) {
        memset(hist, 0, 256u * sizeof(size_t));
    }

    uint64_t k_or = 0ULL;
    uint64_t k_and = ~0ULL;
    bool prefix_ok = true;
    bool lr_prefix_ok = (lr_prefix > 0u);
    bool all_exact = (compound != nullptr)
                         ? (compound->k1_mode == CSORT_FAST_NUM)
                         : (plan->fast_mode == CSORT_FAST_NUM ||
                            plan->fast_mode == CSORT_FAST_GNUM ||
                            plan->fast_mode == CSORT_FAST_MONTH);
    size_t line_start = pos;

    __m256i vd = _mm256_set1_epi8((char)delim);
    while (pos + 32u <= end) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(const void *)(base + pos));
        uint32_t mask = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, vd));
        while (mask != 0u) {
            unsigned bit = (unsigned)__builtin_ctz(mask);
            size_t dpos = pos + (size_t)bit;
            emit_rec32(out, &idx, plan, base, line_start, dpos - line_start, hist, ref_prefix,
                       prefix_len, lr_ref, lr_prefix, compound, &k_or, &k_and, &prefix_ok,
                       &lr_prefix_ok, &all_exact);
            line_start = dpos + 1u;
            mask &= mask - 1u;
        }
        pos += 32u;
    }

    while (pos < end) {
        const char *hit = (const char *)memchr(base + pos, (int)delim, end - pos);
        if (hit == nullptr) break;
        size_t dpos = (size_t)(hit - base);
        emit_rec32(out, &idx, plan, base, line_start, dpos - line_start, hist, ref_prefix,
                   prefix_len, lr_ref, lr_prefix, compound, &k_or, &k_and, &prefix_ok,
                   &lr_prefix_ok, &all_exact);
        line_start = dpos + 1u;
        pos = line_start;
    }

    if (end == w->total_len && line_start < end) {
        emit_rec32(out, &idx, plan, base, line_start, end - line_start, hist, ref_prefix,
                   prefix_len, lr_ref, lr_prefix, compound, &k_or, &k_and, &prefix_ok,
                   &lr_prefix_ok, &all_exact);
    }
    w->key_or = k_or;
    w->key_and = k_and;
    w->prefix_ok = prefix_ok;
    w->lr_prefix_ok = lr_prefix_ok;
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
    const char *lr_ref = w->lr_ref;
    size_t lr_prefix = w->lr_prefix;
    const csort_compound_t *compound = w->compound;
    if (hist != nullptr) {
        memset(hist, 0, 256u * sizeof(size_t));
    }

    uint64_t k_or = 0ULL;
    uint64_t k_and = ~0ULL;
    bool prefix_ok = true;
    bool lr_prefix_ok = (lr_prefix > 0u);
    bool all_exact = (compound != nullptr)
                         ? (compound->k1_mode == CSORT_FAST_NUM)
                         : (plan->fast_mode == CSORT_FAST_NUM ||
                            plan->fast_mode == CSORT_FAST_GNUM ||
                            plan->fast_mode == CSORT_FAST_MONTH);
    size_t line_start = pos;

    __m512i vd = _mm512_set1_epi8((char)delim);
    while (pos + 64u <= end) {
        __m512i v = _mm512_loadu_si512((const void *)(base + pos));
        uint64_t mask = (uint64_t)_mm512_cmpeq_epi8_mask(v, vd);
        while (mask != 0ULL) {
            unsigned bit = (unsigned)__builtin_ctzll(mask);
            size_t dpos = pos + (size_t)bit;
            emit_rec32(out, &idx, plan, base, line_start, dpos - line_start, hist, ref_prefix,
                       prefix_len, lr_ref, lr_prefix, compound, &k_or, &k_and, &prefix_ok,
                       &lr_prefix_ok, &all_exact);
            line_start = dpos + 1u;
            mask &= mask - 1ULL;
        }
        pos += 64u;
    }

    while (pos < end) {
        const char *hit = (const char *)memchr(base + pos, (int)delim, end - pos);
        if (hit == nullptr) break;
        size_t dpos = (size_t)(hit - base);
        emit_rec32(out, &idx, plan, base, line_start, dpos - line_start, hist, ref_prefix,
                   prefix_len, lr_ref, lr_prefix, compound, &k_or, &k_and, &prefix_ok,
                   &lr_prefix_ok, &all_exact);
        line_start = dpos + 1u;
        pos = line_start;
    }

    if (end == w->total_len && line_start < end) {
        emit_rec32(out, &idx, plan, base, line_start, end - line_start, hist, ref_prefix,
                   prefix_len, lr_ref, lr_prefix, compound, &k_or, &k_and, &prefix_ok,
                   &lr_prefix_ok, &all_exact);
    }
    w->key_or = k_or;
    w->key_and = k_and;
    w->prefix_ok = prefix_ok;
    w->lr_prefix_ok = lr_prefix_ok;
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
    const char *lr_ref = w->lr_ref;
    size_t lr_prefix = w->lr_prefix;
    const csort_compound_t *compound = w->compound;
    if (hist != nullptr) {
        memset(hist, 0, 256u * sizeof(size_t));
    }

    uint64_t k_or = 0ULL;
    uint64_t k_and = ~0ULL;
    bool prefix_ok = true;
    bool lr_prefix_ok = (lr_prefix > 0u);
    bool all_exact = (compound != nullptr)
                         ? (compound->k1_mode == CSORT_FAST_NUM)
                         : (plan->fast_mode == CSORT_FAST_NUM ||
                            plan->fast_mode == CSORT_FAST_GNUM ||
                            plan->fast_mode == CSORT_FAST_MONTH);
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
                       prefix_len, lr_ref, lr_prefix, compound, &k_or, &k_and, &prefix_ok,
                       &lr_prefix_ok, &all_exact);
            line_start = dpos + 1u;
            mask &= ~(0xFULL << (bit << 2));
        }
        pos += 16u;
    }
#endif

    while (pos < end) {
        const char *hit = (const char *)memchr(base + pos, (int)delim, end - pos);
        if (hit == nullptr) break;
        size_t dpos = (size_t)(hit - base);
        emit_rec32(out, &idx, plan, base, line_start, dpos - line_start, hist, ref_prefix,
                   prefix_len, lr_ref, lr_prefix, compound, &k_or, &k_and, &prefix_ok,
                   &lr_prefix_ok, &all_exact);
        line_start = dpos + 1u;
        pos = line_start;
    }

    if (end == w->total_len && line_start < end) {
        emit_rec32(out, &idx, plan, base, line_start, end - line_start, hist, ref_prefix,
                   prefix_len, lr_ref, lr_prefix, compound, &k_or, &k_and, &prefix_ok,
                   &lr_prefix_ok, &all_exact);
    }
    w->key_or = k_or;
    w->key_and = k_and;
    w->prefix_ok = prefix_ok;
    w->lr_prefix_ok = lr_prefix_ok;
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

    // Sample common prefix (whole-line & key0) + compound 2-key eligibility
    sample_info_t sinfo = {0};
    if (total_lines >= 1024u) {
        sample_prefixes_and_compound(plan, buf, len, &sinfo);
    }

    const csort_compound_t *active_compound = sinfo.compound.active ? &sinfo.compound : nullptr;
    size_t cand_prefix = active_compound ? 0u : sinfo.k0_prefix;
    const char *ref_prefix = active_compound ? nullptr : sinfo.k0_ref;
    size_t cand_lr_prefix = plan->whole_line_lex ? 0u : sinfo.lr_prefix;
    const char *cand_lr_ref = plan->whole_line_lex ? nullptr : sinfo.lr_ref;

    bool want_precomp = (plan->fast_mode != CSORT_FAST_NONE && actual_nt > 1u &&
                         total_lines >= 16384u);
    size_t *precomp_hists = nullptr;
    if (want_precomp) {
        precomp_hists = (size_t *)calloc(actual_nt * 256u, sizeof(size_t));
    }

    // Pass 2: Parallel SIMD line indexing + inline 8-byte / compound key packing
    for (size_t t = 0; t < actual_nt; ++t) {
        workers[t].out_recs = recs;
        workers[t].local_hist = (precomp_hists != nullptr) ? (precomp_hists + t * 256u) : nullptr;
        workers[t].ref_prefix = ref_prefix;
        workers[t].prefix_len = cand_prefix;
        workers[t].lr_ref = cand_lr_ref;
        workers[t].lr_prefix = cand_lr_prefix;
        workers[t].compound = active_compound;
    }
    csort_pool_run(pool, idx32_fill_fn, workers, sizeof(workers[0]), actual_nt);

    if (total_lines < 2u) {
        free(precomp_hists);
        *recs_out = recs;
        *count_out = total_lines;
        return true;
    }

    bool all_prefix_ok = true;
    bool all_lr_ok = (cand_lr_prefix > 0u);
    bool all_exact = (active_compound != nullptr)
                         ? (active_compound->k1_mode == CSORT_FAST_NUM)
                         : (plan->fast_mode == CSORT_FAST_NUM ||
                            plan->fast_mode == CSORT_FAST_GNUM ||
                            plan->fast_mode == CSORT_FAST_MONTH);
    uint64_t k_or = 0ULL;
    uint64_t k_and = ~0ULL;
    for (size_t t = 0; t < actual_nt; ++t) {
        if (!workers[t].prefix_ok) all_prefix_ok = false;
        if (!workers[t].lr_prefix_ok) all_lr_ok = false;
        if (!workers[t].all_exact) all_exact = false;
        if (workers[t].line_count > 0u) {
            k_or |= workers[t].key_or;
            k_and &= workers[t].key_and;
        }
    }

    size_t lr_prefix = all_lr_ok ? cand_lr_prefix : 0u;
    size_t init_key_idx = 0u;
    size_t init_depth = (plan->fast_mode == CSORT_FAST_LEX) ? (cand_prefix + 8u) : 0u;
    uint64_t init_diff = k_or ^ k_and;

    if (active_compound != nullptr) {
        if (all_prefix_ok) {
            init_key_idx = 1u;
            init_depth = (active_compound->k1_mode == CSORT_FAST_LEX)
                             ? (8u - active_compound->k0_bytes)
                             : 0u;
        } else {
            // Unsampled outlier violated compound assumptions -> repack key 0 from depth 0
            free(precomp_hists);
            precomp_hists = nullptr;
            init_key_idx = 0u;
            init_depth = 8u;
            all_exact = false;
            par_radix_worker_t rw[64];
            for (size_t t = 0; t < actual_nt; ++t) {
                memset(&rw[t], 0, sizeof(rw[t]));
                rw[t].recs = recs;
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
    } else if (cand_prefix > 0u && !all_prefix_ok) {
        // Rare fallback: a non-sampled line differed before cand_prefix -> repack from depth 0
        free(precomp_hists);
        precomp_hists = nullptr;
        init_depth = 8u;
        par_radix_worker_t rw[64];
        for (size_t t = 0; t < actual_nt; ++t) {
            memset(&rw[t], 0, sizeof(rw[t]));
            rw[t].recs = recs;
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

    size_t precomp_global[256];
    const size_t *precomp_ptr = nullptr;
    if (precomp_hists != nullptr && init_shift == 56) {
        memset(precomp_global, 0, sizeof(precomp_global));
        for (size_t t = 0; t < actual_nt; ++t) {
            const size_t *lh = precomp_hists + t * 256u;
            for (size_t b = 0; b < 256u; ++b) {
                precomp_global[b] += lh[b];
            }
        }
        precomp_ptr = precomp_global;
    }
    free(precomp_hists);
    precomp_hists = nullptr;

    if (plan->fast_mode != CSORT_FAST_NONE) {
        if (sort_nt > 1u && total_lines >= 16384u) {
            msd_sort32_parallel(pool, recs, total_lines, init_shift, init_depth, init_key_idx,
                                all_exact, init_diff, sort_nt, plan, buf, lr_prefix, precomp_ptr);
        } else {
            msd_sort32_serial(recs, total_lines, init_shift, init_depth, init_key_idx, all_exact,
                              init_diff, plan, buf, lr_prefix);
        }
    } else {
        cmp_ctx_t ctx = {
            .plan = plan,
            .base = buf,
            .depth = 0u,
            .key_idx = 0u,
            .use_key_prefix = false,
            .cur_key_exact = false,
            .last_resort_only = false,
        };
        parallel_chunk_sort32(pool, recs, total_lines, sort_nt, &ctx);
    }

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
