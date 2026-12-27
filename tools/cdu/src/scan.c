#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include "scan.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <pthread/qos.h>
#include <sys/attr.h>
#include <sys/mount.h>
#include <sys/sysctl.h>
#include <sys/vnode.h>
extern ssize_t __getdirentries64(int fd, void *buf, size_t bufsize, off_t *position);
// Private Darwin ulock syscalls (libSystem, stable ABI since macOS 10.12)
constexpr uint32_t CDU_UL_COMPARE_AND_WAIT = 1u;
constexpr uint32_t CDU_ULF_WAKE_ALL = 0x00000100u;
constexpr uint32_t CDU_ULF_NO_ERRNO = 0x01000000u;
extern int __ulock_wait(uint32_t operation, void *addr, uint64_t value, uint32_t timeout);
extern int __ulock_wake(uint32_t operation, void *addr, uint64_t wake_value);
#elif defined(__linux__)
#include <linux/futex.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <sys/sysmacros.h>
#include <sys/vfs.h>
#if defined(__has_include)
#if __has_include(<linux/fiemap.h>) && __has_include(<linux/fs.h>)
#include <linux/fiemap.h>
#include <linux/fs.h>
#if defined(FS_IOC_FIEMAP)
#define CDU_HAVE_FIEMAP 1
#endif
#endif
#endif
#ifndef CDU_HAVE_FIEMAP
#define CDU_HAVE_FIEMAP 0
#endif
#if defined(SYS_statx)
#if defined(STATX_TYPE)
#define CDU_HAVE_STATX 1
#elif defined(__has_include)
#if __has_include(<linux/stat.h>)
#include <linux/stat.h>
#if defined(STATX_TYPE)
#define CDU_HAVE_STATX 1
#endif
#endif
#endif
#endif
#ifndef CDU_HAVE_STATX
#define CDU_HAVE_STATX 0
#endif
#ifndef AT_STATX_DONT_SYNC
#define AT_STATX_DONT_SYNC 0x4000
#endif
#ifndef AT_EMPTY_PATH
#define AT_EMPTY_PATH 0x1000
#endif
#ifndef PROC_SUPER_MAGIC
#define PROC_SUPER_MAGIC 0x9fa0
#endif
#ifndef SYSFS_MAGIC
#define SYSFS_MAGIC 0x62656572
#endif
struct cdu_linux_dirent64 {
    uint64_t d_ino;
    int64_t d_off;
    uint16_t d_reclen;
    uint8_t d_type;
    char d_name[];
};
#endif

// -----------------------------------------------------------------------------
// Constants
// -----------------------------------------------------------------------------

constexpr size_t CDU_DIR_BUF_INIT = 32u * 1024u;
#if defined(__APPLE__)
constexpr size_t CDU_DIR_BUF_LARGE = 128u * 1024u;
#else
constexpr size_t CDU_DIR_BUF_LARGE = 128u * 1024u;
#endif
constexpr size_t CDU_INO_SHARDS = 64u;
constexpr uint32_t CDU_ANC_INLINE = 64u;
constexpr uint32_t CDU_MAX_DEPTH_HARD = 4096u;
constexpr uint32_t CDU_MAX_WORKERS = 64u;
constexpr int32_t CDU_MAX_PINNED_FDS_CAP = 2048;
constexpr uint32_t CDU_PROGRESS_FLUSH_MASK = 255u;
constexpr char CDU_CACHEDIR_SIG[] = "Signature: 8a477f597d28d172789f06886806bc55";
constexpr size_t CDU_CACHEDIR_SIG_LEN = 43u;

#if defined(__linux__)
constexpr size_t CDU_LINUX_FANOUT_THRESHOLD = 2048u;
constexpr size_t CDU_LINUX_FANOUT_BATCH = 256u;
constexpr size_t CDU_LINUX_FANOUT_COALESCE_CAP = 1024u * 1024u;
#endif

// -----------------------------------------------------------------------------
// Small arithmetic & OS primitives
// -----------------------------------------------------------------------------

CDU_INLINE uint64_t cdu_add_sat(uint64_t a, uint64_t b) {
    uint64_t res = 0;
    if (CDU_UNLIKELY(ckd_add(&res, a, b))) {
        return UINT64_MAX;
    }
    return res;
}

CDU_INLINE uint64_t blocks_to_bytes_i64(int64_t b) {
    if (b <= 0) {
        return 0;
    }
    uint64_t ub = (uint64_t)b;
    return (ub > UINT64_MAX / 512ULL) ? UINT64_MAX : ub * 512ULL;
}

#if defined(__linux__) && CDU_HAVE_STATX
CDU_INLINE uint64_t blocks_to_bytes_u64(uint64_t b) {
    return (b > UINT64_MAX / 512ULL) ? UINT64_MAX : b * 512ULL;
}
#endif

CDU_INLINE void cpu_relax(void) {
#if defined(__aarch64__) || defined(__arm64__)
    __asm__ volatile("yield" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
    __asm__ volatile("pause" ::: "memory");
#endif
}

#if defined(__APPLE__)
CDU_INLINE void futex_wait(_Atomic uint32_t *addr, uint32_t expected) {
    (void)__ulock_wait(CDU_UL_COMPARE_AND_WAIT | CDU_ULF_NO_ERRNO, (void *)addr, (uint64_t)expected,
                       0);
}

CDU_INLINE void futex_wake_one(_Atomic uint32_t *addr) {
    (void)__ulock_wake(CDU_UL_COMPARE_AND_WAIT | CDU_ULF_NO_ERRNO, (void *)addr, 0);
}

CDU_INLINE void futex_wake_all(_Atomic uint32_t *addr) {
    (void)__ulock_wake(CDU_UL_COMPARE_AND_WAIT | CDU_ULF_WAKE_ALL | CDU_ULF_NO_ERRNO, (void *)addr,
                       0);
}
#elif defined(__linux__)
CDU_INLINE void futex_wait(_Atomic uint32_t *addr, uint32_t expected) {
    (void)syscall(SYS_futex, (void *)addr, FUTEX_WAIT_PRIVATE, expected, nullptr, nullptr, 0);
}

CDU_INLINE void futex_wake_one(_Atomic uint32_t *addr) {
    (void)syscall(SYS_futex, (void *)addr, FUTEX_WAKE_PRIVATE, 1, nullptr, nullptr, 0);
}

CDU_INLINE void futex_wake_all(_Atomic uint32_t *addr) {
    (void)syscall(SYS_futex, (void *)addr, FUTEX_WAKE_PRIVATE, INT_MAX, nullptr, nullptr, 0);
}
#else
CDU_INLINE void futex_wait(_Atomic uint32_t *addr, uint32_t expected) {
    (void)addr;
    (void)expected;
    sched_yield();
}

CDU_INLINE void futex_wake_one(_Atomic uint32_t *addr) { (void)addr; }
CDU_INLINE void futex_wake_all(_Atomic uint32_t *addr) { (void)addr; }
#endif

CDU_INLINE uint32_t xorshift32(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

CDU_INLINE bool is_dot_or_dotdot(const char *name, uint32_t len) {
    return (len == 1u && name[0] == '.') || (len == 2u && name[0] == '.' && name[1] == '.');
}

CDU_INLINE cdu_node_kind_t mode_to_kind(mode_t m) {
    if (S_ISREG(m)) {
        return CDU_NODE_FILE;
    }
    if (S_ISDIR(m)) {
        return CDU_NODE_DIR;
    }
    if (S_ISLNK(m)) {
        return CDU_NODE_SYMLINK;
    }
    return CDU_NODE_OTHER;
}

CDU_INLINE cdu_node_kind_t dtype_to_kind(unsigned char dt) {
    switch (dt) {
    case DT_REG:
        return CDU_NODE_FILE;
    case DT_DIR:
        return CDU_NODE_DIR;
    case DT_LNK:
        return CDU_NODE_SYMLINK;
    default:
        return CDU_NODE_OTHER;
    }
}

#if defined(__APPLE__)
CDU_INLINE cdu_node_kind_t vtype_to_kind(fsobj_type_t vt) {
    switch (vt) {
    case VREG:
        return CDU_NODE_FILE;
    case VDIR:
        return CDU_NODE_DIR;
    case VLNK:
        return CDU_NODE_SYMLINK;
    default:
        return CDU_NODE_OTHER;
    }
}
#endif

static uint32_t detect_worker_threads(const cdu_config_t *cfg) {
    if (cfg->threads > 0) {
        return cfg->threads > CDU_MAX_WORKERS ? CDU_MAX_WORKERS : cfg->threads;
    }
#if defined(__APPLE__)
    // With ATTR_CMN_ACCESSMASK removed and RLIMIT_NOFILE raised, P-cores alone saturate XNU
    // APFS getattrlistbulk without E-core VFS lock contention (~7% faster and 30% less RSS).
    uint32_t pcores = 0;
    size_t plen = sizeof(pcores);
    if (sysctlbyname("hw.perflevel0.physicalcpu", &pcores, &plen, nullptr, 0) == 0 && pcores > 0) {
        if (pcores < 4u) {
            pcores = 4u;
        }
        if (pcores > 12u) {
            pcores = 12u;
        }
        return pcores;
    }
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n < 1) {
        return 4u;
    }
    if (n > 8) {
        return 8u;
    }
    return (uint32_t)n;
#else
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n < 1) {
        return 4u;
    }
    if (n > 32) {
        return 32u;
    }
    return (uint32_t)n;
#endif
}

static int32_t compute_max_pinned_fds(void) {
    struct rlimit rl;
    if (getrlimit(RLIMIT_NOFILE, &rl) != 0 || rl.rlim_cur == RLIM_INFINITY) {
        return CDU_MAX_PINNED_FDS_CAP;
    }
    if (rl.rlim_cur <= 64) {
        return 0;
    }
    uint64_t avail = (uint64_t)(rl.rlim_cur - 64) / 4u;
    if (avail > (uint64_t)CDU_MAX_PINNED_FDS_CAP) {
        return CDU_MAX_PINNED_FDS_CAP;
    }
    return (int32_t)avail;
}

static bool ensure_buf(char **buf, size_t *cap, size_t need) {
    if (CDU_LIKELY(need <= *cap)) {
        return true;
    }
    size_t ncap = *cap ? *cap * 2u : 1024u;
    while (ncap < need) {
        if (ckd_mul(&ncap, ncap, (size_t)2u)) {
            ncap = need;
            break;
        }
    }
    char *nb = (char *)realloc(*buf, ncap);
    if (CDU_UNLIKELY(nb == nullptr)) {
        return false;
    }
    *buf = nb;
    *cap = ncap;
    return true;
}

CDU_COLD static bool alloc_page_buf_slow(char **buf_slot, size_t *cap_slot, size_t sz) {
    void *ptr = nullptr;
    if (posix_memalign(&ptr, CDU_PAGE_SIZE, sz) != 0 || ptr == nullptr) {
        return false;
    }
    *buf_slot = (char *)ptr;
    *cap_slot = sz;
    return true;
}

CDU_INLINE bool ensure_dir_buf(char **buf_slot, size_t *cap_slot) {
    if (CDU_LIKELY(*buf_slot != nullptr)) {
        return true;
    }
    return alloc_page_buf_slow(buf_slot, cap_slot, CDU_DIR_BUF_INIT);
}

CDU_COLD static void promote_dir_buf_slow(char **buf_slot, size_t *cap_slot) {
    if (*cap_slot >= CDU_DIR_BUF_LARGE) {
        return;
    }
    void *ptr = nullptr;
    if (posix_memalign(&ptr, CDU_PAGE_SIZE, CDU_DIR_BUF_LARGE) == 0 && ptr != nullptr) {
        free(*buf_slot);
        *buf_slot = (char *)ptr;
        *cap_slot = CDU_DIR_BUF_LARGE;
    }
}

CDU_INLINE void maybe_promote_dir_buf(char **buf_slot, size_t *cap_slot) {
    if (CDU_UNLIKELY(*cap_slot < CDU_DIR_BUF_LARGE)) {
        promote_dir_buf_slow(buf_slot, cap_slot);
    }
}

// -----------------------------------------------------------------------------
// Lock-Free Chase-Lev Work-Stealing Deque (Lé et al., PPoPP 2013 weak-memory)
// -----------------------------------------------------------------------------

typedef struct cdu_deque_buf {
    int64_t cap;
    int64_t mask;
    struct cdu_deque_buf *retired_next;
    _Atomic(void *) slots[];
} cdu_deque_buf_t;

typedef struct {
    alignas(CDU_CACHE_LINE) _Atomic int64_t top;
    alignas(CDU_CACHE_LINE) _Atomic int64_t bottom;
    alignas(CDU_CACHE_LINE) _Atomic(cdu_deque_buf_t *) buf;
    cdu_deque_buf_t *retired_head;
} cdu_deque_t;

static cdu_deque_buf_t *cdu_deque_buf_new(int64_t cap) {
    size_t bytes = sizeof(cdu_deque_buf_t) + (size_t)cap * sizeof(_Atomic(void *));
    cdu_deque_buf_t *b = (cdu_deque_buf_t *)malloc(bytes);
    if (CDU_UNLIKELY(b == nullptr)) {
        return nullptr;
    }
    b->cap = cap;
    b->mask = cap - 1;
    b->retired_next = nullptr;
    for (int64_t i = 0; i < cap; ++i) {
        atomic_init(&b->slots[i], nullptr);
    }
    return b;
}

static bool cdu_deque_init(cdu_deque_t *d, int64_t initial_cap) {
    int64_t cap = 64;
    while (cap < initial_cap) {
        cap <<= 1;
    }
    cdu_deque_buf_t *b = cdu_deque_buf_new(cap);
    if (b == nullptr) {
        return false;
    }
    atomic_init(&d->top, 0);
    atomic_init(&d->bottom, 0);
    atomic_init(&d->buf, b);
    d->retired_head = nullptr;
    return true;
}

static void cdu_deque_destroy(cdu_deque_t *d) {
    cdu_deque_buf_t *cur = atomic_load_explicit(&d->buf, memory_order_relaxed);
    free(cur);
    atomic_store_explicit(&d->buf, nullptr, memory_order_relaxed);
    cdu_deque_buf_t *r = d->retired_head;
    while (r != nullptr) {
        cdu_deque_buf_t *next = r->retired_next;
        free(r);
        r = next;
    }
    d->retired_head = nullptr;
}

static bool cdu_deque_push(cdu_deque_t *d, void *item) {
    int64_t b = atomic_load_explicit(&d->bottom, memory_order_relaxed);
    int64_t t = atomic_load_explicit(&d->top, memory_order_acquire);
    cdu_deque_buf_t *arr = atomic_load_explicit(&d->buf, memory_order_relaxed);

    if (CDU_UNLIKELY(b - t >= arr->cap - 1)) {
        cdu_deque_buf_t *narr = cdu_deque_buf_new(arr->cap << 1);
        if (CDU_UNLIKELY(narr == nullptr)) {
            return false;
        }
        for (int64_t i = t; i < b; ++i) {
            void *v = atomic_load_explicit(&arr->slots[i & arr->mask], memory_order_relaxed);
            atomic_store_explicit(&narr->slots[i & narr->mask], v, memory_order_relaxed);
        }
        arr->retired_next = d->retired_head;
        d->retired_head = arr;
        atomic_store_explicit(&d->buf, narr, memory_order_release);
        arr = narr;
    }

    atomic_store_explicit(&arr->slots[b & arr->mask], item, memory_order_relaxed);
    atomic_store_explicit(&d->bottom, b + 1, memory_order_release);
    return true;
}

static void *cdu_deque_pop(cdu_deque_t *d) {
    int64_t b = atomic_load_explicit(&d->bottom, memory_order_relaxed) - 1;
    cdu_deque_buf_t *arr = atomic_load_explicit(&d->buf, memory_order_relaxed);
    atomic_store_explicit(&d->bottom, b, memory_order_relaxed);
    atomic_thread_fence(memory_order_seq_cst);
    int64_t t = atomic_load_explicit(&d->top, memory_order_relaxed);

    void *item = nullptr;
    if (t <= b) {
        item = atomic_load_explicit(&arr->slots[b & arr->mask], memory_order_relaxed);
        if (t == b) {
            int64_t expected = t;
            if (!atomic_compare_exchange_strong_explicit(
                    &d->top, &expected, t + 1, memory_order_seq_cst, memory_order_relaxed)) {
                item = nullptr;
            }
            atomic_store_explicit(&d->bottom, b + 1, memory_order_relaxed);
        }
    } else {
        atomic_store_explicit(&d->bottom, b + 1, memory_order_relaxed);
    }
    return item;
}

typedef enum : uint8_t {
    CDU_STEAL_EMPTY = 0,
    CDU_STEAL_OK = 1,
    CDU_STEAL_ABORT = 2,
} cdu_steal_res_t;

static cdu_steal_res_t cdu_deque_steal(cdu_deque_t *d, void **out_item) {
    int64_t t = atomic_load_explicit(&d->top, memory_order_acquire);
    atomic_thread_fence(memory_order_seq_cst);
    int64_t b = atomic_load_explicit(&d->bottom, memory_order_acquire);

    if (t < b) {
        cdu_deque_buf_t *arr = atomic_load_explicit(&d->buf, memory_order_acquire);
        void *item = atomic_load_explicit(&arr->slots[t & arr->mask], memory_order_relaxed);
        int64_t expected = t;
        if (!atomic_compare_exchange_strong_explicit(
                &d->top, &expected, t + 1, memory_order_seq_cst, memory_order_relaxed)) {
            return CDU_STEAL_ABORT;
        }
        *out_item = item;
        return CDU_STEAL_OK;
    }
    return CDU_STEAL_EMPTY;
}

// -----------------------------------------------------------------------------
// Sharded (dev, ino) deduplication table (lazily allocated per shard)
// -----------------------------------------------------------------------------

typedef struct {
    uint64_t ino;
    uint64_t dev;
} cdu_ino_slot_t;

typedef struct {
    alignas(CDU_CACHE_LINE) pthread_mutex_t mu;
    cdu_ino_slot_t *slots;
    size_t cap;
    size_t len;
} cdu_ino_shard_t;

typedef struct {
    cdu_ino_shard_t shards[CDU_INO_SHARDS];
    bool initialized;
} cdu_ino_table_t;

static void cdu_ino_table_init(cdu_ino_table_t *t) {
    for (size_t i = 0; i < CDU_INO_SHARDS; ++i) {
        pthread_mutex_init(&t->shards[i].mu, nullptr);
        t->shards[i].slots = nullptr;
        t->shards[i].cap = 0;
        t->shards[i].len = 0;
    }
    t->initialized = true;
}

static void cdu_ino_table_destroy(cdu_ino_table_t *t) {
    if (!t->initialized) {
        return;
    }
    for (size_t i = 0; i < CDU_INO_SHARDS; ++i) {
        free(t->shards[i].slots);
        t->shards[i].slots = nullptr;
        t->shards[i].cap = 0;
        t->shards[i].len = 0;
        pthread_mutex_destroy(&t->shards[i].mu);
    }
    t->initialized = false;
}

CDU_COLD static bool cdu_ino_shard_grow(cdu_ino_shard_t *s) {
    size_t ncap = (s->cap == 0) ? 64u : (s->cap << 1);
    cdu_ino_slot_t *ns = (cdu_ino_slot_t *)calloc(ncap, sizeof(cdu_ino_slot_t));
    if (CDU_UNLIKELY(ns == nullptr)) {
        return false;
    }
    size_t mask = ncap - 1u;
    if (s->slots != nullptr) {
        for (size_t i = 0; i < s->cap; ++i) {
            if (s->slots[i].ino == 0) {
                continue;
            }
            size_t pos = (size_t)(cdu_hash_dev_ino(s->slots[i].dev, s->slots[i].ino) >> 6) & mask;
            while (ns[pos].ino != 0) {
                pos = (pos + 1u) & mask;
            }
            ns[pos] = s->slots[i];
        }
        free(s->slots);
    }
    s->slots = ns;
    s->cap = ncap;
    return true;
}

// Returns true if (dev, ino) was ALREADY present, false if newly inserted.
static bool cdu_ino_table_take(cdu_ino_table_t *t, uint64_t dev, uint64_t ino) {
    if (CDU_UNLIKELY(ino == 0)) {
        return false;
    }
    uint64_t h = cdu_hash_dev_ino(dev, ino);
    cdu_ino_shard_t *s = &t->shards[h & (CDU_INO_SHARDS - 1u)];
    pthread_mutex_lock(&s->mu);
    if (CDU_UNLIKELY(s->cap == 0 || (s->len + 1u) * 10u >= s->cap * 7u)) {
        if (!cdu_ino_shard_grow(s)) {
            pthread_mutex_unlock(&s->mu);
            return false;
        }
    }
    size_t mask = s->cap - 1u;
    size_t pos = (size_t)(h >> 6) & mask;
    for (;;) {
        if (s->slots[pos].ino == 0) {
            s->slots[pos].ino = ino;
            s->slots[pos].dev = dev;
            s->len++;
            pthread_mutex_unlock(&s->mu);
            return false;
        }
        if (s->slots[pos].ino == ino && s->slots[pos].dev == dev) {
            pthread_mutex_unlock(&s->mu);
            return true;
        }
        pos = (pos + 1u) & mask;
    }
}

// -----------------------------------------------------------------------------
// Sharded (dev, phys_off, ext_len) table for --shared-blocks extent deduplication
// (Only initialized when --shared-blocks is active: ZERO overhead otherwise!)
// -----------------------------------------------------------------------------

typedef struct {
    uint64_t dev;
    uint64_t phys_off;
    uint64_t ext_len;   // 0 == empty slot
    uint64_t first_ino; // allows hardlinks to the same inode to defer to LCA dedup
} cdu_ext_slot_t;

typedef struct {
    alignas(CDU_CACHE_LINE) pthread_mutex_t mu;
    cdu_ext_slot_t *slots;
    size_t cap;
    size_t len;
} cdu_ext_shard_t;

typedef struct {
    cdu_ext_shard_t shards[CDU_INO_SHARDS];
    bool initialized;
} cdu_ext_table_t;

CDU_INLINE uint64_t cdu_hash_extent(uint64_t dev, uint64_t phys_off, uint64_t ext_len) {
    uint64_t h = phys_off ^ (dev * 0x9e3779b97f4a7c15ULL) ^ (ext_len * 0xbf58476d1ce4e5b9ULL);
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27;
    h *= 0x94d049bb133111ebULL;
    h ^= h >> 31;
    return h;
}

static void cdu_ext_table_init(cdu_ext_table_t *t) {
    for (size_t i = 0; i < CDU_INO_SHARDS; ++i) {
        pthread_mutex_init(&t->shards[i].mu, nullptr);
        t->shards[i].slots = nullptr;
        t->shards[i].cap = 0;
        t->shards[i].len = 0;
    }
    t->initialized = true;
}

static void cdu_ext_table_destroy(cdu_ext_table_t *t) {
    if (!t->initialized) {
        return;
    }
    for (size_t i = 0; i < CDU_INO_SHARDS; ++i) {
        free(t->shards[i].slots);
        t->shards[i].slots = nullptr;
        t->shards[i].cap = 0;
        t->shards[i].len = 0;
        pthread_mutex_destroy(&t->shards[i].mu);
    }
    t->initialized = false;
}

CDU_COLD static bool cdu_ext_shard_grow(cdu_ext_shard_t *s) {
    size_t ncap = (s->cap == 0) ? 64u : (s->cap << 1);
    cdu_ext_slot_t *ns = (cdu_ext_slot_t *)calloc(ncap, sizeof(cdu_ext_slot_t));
    if (CDU_UNLIKELY(ns == nullptr)) {
        return false;
    }
    size_t mask = ncap - 1u;
    if (s->slots != nullptr) {
        for (size_t i = 0; i < s->cap; ++i) {
            if (s->slots[i].ext_len == 0) {
                continue;
            }
            uint64_t h = cdu_hash_extent(s->slots[i].dev, s->slots[i].phys_off, s->slots[i].ext_len);
            size_t pos = (size_t)(h >> 6) & mask;
            while (ns[pos].ext_len != 0) {
                pos = (pos + 1u) & mask;
            }
            ns[pos] = s->slots[i];
        }
        free(s->slots);
    }
    s->slots = ns;
    s->cap = ncap;
    return true;
}

// Returns true iff (dev, phys_off, ext_len) was ALREADY claimed by a DIFFERENT inode.
static bool cdu_ext_table_take(cdu_ext_table_t *t, uint64_t dev, uint64_t phys_off,
                               uint64_t ext_len, uint64_t ino) {
    if (CDU_UNLIKELY(ext_len == 0 || !t->initialized)) {
        return false;
    }
    uint64_t h = cdu_hash_extent(dev, phys_off, ext_len);
    cdu_ext_shard_t *s = &t->shards[h & (CDU_INO_SHARDS - 1u)];
    pthread_mutex_lock(&s->mu);
    if (CDU_UNLIKELY(s->cap == 0 || (s->len + 1u) * 10u >= s->cap * 7u)) {
        if (!cdu_ext_shard_grow(s)) {
            pthread_mutex_unlock(&s->mu);
            return false;
        }
    }
    size_t mask = s->cap - 1u;
    size_t pos = (size_t)(h >> 6) & mask;
    for (;;) {
        if (s->slots[pos].ext_len == 0) {
            s->slots[pos].dev = dev;
            s->slots[pos].phys_off = phys_off;
            s->slots[pos].ext_len = ext_len;
            s->slots[pos].first_ino = ino;
            s->len++;
            pthread_mutex_unlock(&s->mu);
            return false;
        }
        if (s->slots[pos].phys_off == phys_off && s->slots[pos].ext_len == ext_len &&
            s->slots[pos].dev == dev) {
            bool dup_other_ino = (ino == 0 || s->slots[pos].first_ino != ino);
            pthread_mutex_unlock(&s->mu);
            return dup_other_ino;
        }
        pos = (pos + 1u) & mask;
    }
}

// -----------------------------------------------------------------------------
// Pre-compiled -E / --exclude GLOB matcher
// -----------------------------------------------------------------------------

typedef enum : uint8_t {
    CDU_EXCL_GLOB = 0,
    CDU_EXCL_EXACT = 1,
    CDU_EXCL_SUFFIX = 2, // *lit
    CDU_EXCL_PREFIX = 3, // lit*
} cdu_excl_kind_t;

typedef struct {
    const char *pat;
    size_t plen;
    const char *lit;
    size_t lit_len;
    cdu_excl_kind_t kind;
    bool dir_only;
    bool anchored;
    bool has_slash;
} cdu_excl_rule_t;

typedef struct {
    cdu_excl_rule_t *rules;
    size_t count;
    bool any_needs_rel;
} cdu_excl_set_t;

static bool has_glob_meta(const char *s, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        char c = s[i];
        if (c == '*' || c == '?' || c == '[' || c == ']' || c == '\\' || c == '/') {
            return true;
        }
    }
    return false;
}

static void excl_set_init(cdu_excl_set_t *es, const cdu_config_t *cfg) {
    es->rules = nullptr;
    es->count = 0;
    es->any_needs_rel = false;
    if (cfg->exclude_count == 0 || cfg->excludes == nullptr) {
        return;
    }
    es->rules = (cdu_excl_rule_t *)calloc(cfg->exclude_count, sizeof(cdu_excl_rule_t));
    if (es->rules == nullptr) {
        return;
    }
    for (size_t i = 0; i < cfg->exclude_count; ++i) {
        const char *raw = cfg->excludes[i];
        if (raw == nullptr) {
            continue;
        }
        size_t len = strlen(raw);
        if (len == 0) {
            continue;
        }
        cdu_excl_rule_t r = {0};
        if (len > 1 && raw[len - 1] == '/') {
            r.dir_only = true;
            while (len > 1 && raw[len - 1] == '/') {
                len--;
            }
        }
        if (raw[0] == '/') {
            r.anchored = true;
            raw++;
            len--;
        }
        if (len == 0) {
            continue;
        }
        r.pat = raw;
        r.plen = len;
        r.has_slash = (memchr(raw, '/', len) != nullptr);
        r.kind = CDU_EXCL_GLOB;

        if (!r.anchored && !r.has_slash) {
            bool lead_star = (raw[0] == '*');
            bool trail_star = (raw[len - 1] == '*');
            if (!lead_star && !trail_star && !has_glob_meta(raw, len)) {
                r.kind = CDU_EXCL_EXACT;
                r.lit = raw;
                r.lit_len = len;
            } else if (lead_star && !trail_star && len > 1 && !has_glob_meta(raw + 1, len - 1)) {
                r.kind = CDU_EXCL_SUFFIX;
                r.lit = raw + 1;
                r.lit_len = len - 1;
            } else if (!lead_star && trail_star && len > 1 && !has_glob_meta(raw, len - 1)) {
                r.kind = CDU_EXCL_PREFIX;
                r.lit = raw;
                r.lit_len = len - 1;
            } else {
                es->any_needs_rel = true;
            }
        } else {
            es->any_needs_rel = true;
        }

        es->rules[es->count++] = r;
    }
}

static void excl_set_destroy(cdu_excl_set_t *es) {
    free(es->rules);
    es->rules = nullptr;
    es->count = 0;
    es->any_needs_rel = false;
}

static bool excl_set_matches(const cdu_excl_set_t *es, const char *name, size_t nlen,
                             const char *rel_dir, size_t rel_dir_len, bool is_dir,
                             char **scratch, size_t *scratch_cap) {
    if (CDU_LIKELY(es->count == 0)) {
        return false;
    }
    const char *rel_full = nullptr;
    size_t rel_full_len = 0;

    for (size_t i = 0; i < es->count; ++i) {
        const cdu_excl_rule_t *r = &es->rules[i];
        if (r->dir_only && !is_dir) {
            continue;
        }
        switch (r->kind) {
        case CDU_EXCL_EXACT:
            if (nlen == r->lit_len && memcmp(name, r->lit, nlen) == 0) {
                return true;
            }
            continue;
        case CDU_EXCL_SUFFIX:
            if (nlen >= r->lit_len &&
                memcmp(name + (nlen - r->lit_len), r->lit, r->lit_len) == 0) {
                return true;
            }
            continue;
        case CDU_EXCL_PREFIX:
            if (nlen >= r->lit_len && memcmp(name, r->lit, r->lit_len) == 0) {
                return true;
            }
            continue;
        case CDU_EXCL_GLOB:
            if (!r->anchored && !r->has_slash) {
                if (cdu_glob_match(r->pat, r->plen, name, nlen)) {
                    return true;
                }
            }
            // Build relative path lazily once if needed
            if (rel_full == nullptr) {
                if (rel_dir_len == 0) {
                    rel_full = name;
                    rel_full_len = nlen;
                } else {
                    size_t need = rel_dir_len + 1u + nlen + 1u;
                    if (ensure_buf(scratch, scratch_cap, need)) {
                        memcpy(*scratch, rel_dir, rel_dir_len);
                        (*scratch)[rel_dir_len] = '/';
                        memcpy(*scratch + rel_dir_len + 1u, name, nlen);
                        (*scratch)[rel_dir_len + 1u + nlen] = '\0';
                        rel_full = *scratch;
                        rel_full_len = rel_dir_len + 1u + nlen;
                    } else {
                        rel_full = name;
                        rel_full_len = nlen;
                    }
                }
            }
            if (cdu_glob_match(r->pat, r->plen, rel_full, rel_full_len)) {
                return true;
            }
            break;
        }
    }
    return false;
}

// -----------------------------------------------------------------------------
// Ancestor chain & CACHEDIR.TAG / kernfs helpers
// -----------------------------------------------------------------------------

typedef struct {
    uint64_t dev;
    uint64_t ino;
} cdu_dev_ino_t;

typedef struct {
    cdu_dev_ino_t inline_buf[CDU_ANC_INLINE];
    cdu_dev_ino_t *heap_buf;
    uint32_t count;
    uint32_t cap;
} cdu_anc_vec_t;

static void anc_vec_init(cdu_anc_vec_t *v) {
    v->heap_buf = nullptr;
    v->count = 0;
    v->cap = CDU_ANC_INLINE;
}

static void anc_vec_destroy(cdu_anc_vec_t *v) {
    free(v->heap_buf);
    v->heap_buf = nullptr;
    v->count = 0;
    v->cap = CDU_ANC_INLINE;
}

CDU_INLINE const cdu_dev_ino_t *anc_vec_data(const cdu_anc_vec_t *v) {
    return (v->heap_buf != nullptr) ? v->heap_buf : v->inline_buf;
}

CDU_INLINE bool anc_has(const cdu_dev_ino_t *arr, uint32_t count, uint64_t dev, uint64_t ino) {
    if (ino == 0) {
        return false;
    }
    for (uint32_t i = 0; i < count; ++i) {
        if (arr[i].ino == ino && arr[i].dev == dev) {
            return true;
        }
    }
    return false;
}

static bool anc_vec_reserve(cdu_anc_vec_t *v, uint32_t need) {
    if (CDU_LIKELY(need <= v->cap)) {
        return true;
    }
    uint32_t ncap = v->cap * 2u;
    while (ncap < need) {
        if (ncap > UINT32_MAX / 2u) {
            ncap = need;
            break;
        }
        ncap *= 2u;
    }
    cdu_dev_ino_t *nb = (cdu_dev_ino_t *)malloc((size_t)ncap * sizeof(cdu_dev_ino_t));
    if (CDU_UNLIKELY(nb == nullptr)) {
        return false;
    }
    if (v->count > 0) {
        memcpy(nb, anc_vec_data(v), (size_t)v->count * sizeof(cdu_dev_ino_t));
    }
    free(v->heap_buf);
    v->heap_buf = nb;
    v->cap = ncap;
    return true;
}

static bool anc_vec_push(cdu_anc_vec_t *v, uint64_t dev, uint64_t ino) {
    if (ino == 0) {
        return true;
    }
    if (CDU_UNLIKELY(v->count == v->cap)) {
        if (!anc_vec_reserve(v, v->count + 1u)) {
            return false;
        }
    }
    cdu_dev_ino_t *dst = (v->heap_buf != nullptr) ? v->heap_buf : v->inline_buf;
    dst[v->count].dev = dev;
    dst[v->count].ino = ino;
    v->count++;
    return true;
}

static bool verify_cachedir_tag(int dirfd) {
    struct stat st;
    int sflags = AT_SYMLINK_NOFOLLOW;
#if defined(__APPLE__) && defined(AT_REALDEV)
    sflags |= AT_REALDEV;
#endif
    if (fstatat(dirfd, "CACHEDIR.TAG", &st, sflags) != 0) {
        return false;
    }
    if (!S_ISREG(st.st_mode)) {
        return false;
    }
#if defined(__APPLE__) && defined(SF_DATALESS)
    if ((st.st_flags & SF_DATALESS) != 0) {
        return false;
    }
#endif
    int fd = openat(dirfd, "CACHEDIR.TAG", O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) {
        return false;
    }
    char sig[CDU_CACHEDIR_SIG_LEN];
    size_t got = 0;
    while (got < CDU_CACHEDIR_SIG_LEN) {
        ssize_t n = read(fd, sig + got, CDU_CACHEDIR_SIG_LEN - got);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            close(fd);
            return false;
        }
        if (n == 0) {
            close(fd);
            return false;
        }
        got += (size_t)n;
    }
    close(fd);
    return memcmp(sig, CDU_CACHEDIR_SIG, CDU_CACHEDIR_SIG_LEN) == 0;
}

static bool is_exact_top_dir(const char *path, size_t len, const char *target, size_t tlen) {
    size_t i = 0;
    while (i < len && path[i] == '/') {
        i++;
    }
    if (i == 0) {
        return false;
    }
    size_t end = len;
    while (end > i && path[end - 1] == '/') {
        end--;
    }
    return (end - i) == tlen && memcmp(path + i, target, tlen) == 0;
}

static bool is_root_slash_only(const char *path, size_t len) {
    if (len == 0) {
        return false;
    }
    for (size_t i = 0; i < len; ++i) {
        if (path[i] != '/') {
            return false;
        }
    }
    return true;
}

static bool is_kernfs_path(const char *path, size_t len) {
    if (is_exact_top_dir(path, len, "dev", 3)) {
        return true;
    }
#if defined(__linux__)
    if (is_exact_top_dir(path, len, "proc", 4) || is_exact_top_dir(path, len, "sys", 3)) {
        return true;
    }
#endif
    return false;
}

static bool is_kernfs_child_of_root(const char *dir_path, size_t dir_len, const char *name,
                                    size_t nlen) {
    if (!is_root_slash_only(dir_path, dir_len)) {
        return false;
    }
    if (nlen == 3 && memcmp(name, "dev", 3) == 0) {
        return true;
    }
#if defined(__linux__)
    if ((nlen == 4 && memcmp(name, "proc", 4) == 0) ||
        (nlen == 3 && memcmp(name, "sys", 3) == 0)) {
        return true;
    }
#endif
    return false;
}

static bool fd_is_linux_kernfs(int dirfd) {
#if defined(__linux__)
    struct statfs sfs;
    if (fstatfs(dirfd, &sfs) == 0) {
        uint64_t magic = (uint64_t)sfs.f_type;
        if (magic == (uint64_t)PROC_SUPER_MAGIC || magic == (uint64_t)SYSFS_MAGIC) {
            return true;
        }
    }
#else
    (void)dirfd;
#endif
    return false;
}

static bool probe_dev_fs_dev(uint64_t *out_dev) {
    struct stat st_root;
    struct stat st_dev;
    int sflags = AT_SYMLINK_NOFOLLOW;
#if defined(__APPLE__) && defined(AT_REALDEV)
    sflags |= AT_REALDEV;
#endif
    if (fstatat(AT_FDCWD, "/", &st_root, sflags) == 0 &&
        fstatat(AT_FDCWD, "/dev", &st_dev, sflags) == 0 && st_dev.st_dev != st_root.st_dev) {
        *out_dev = (uint64_t)st_dev.st_dev;
        return true;
    }
    return false;
}

// -----------------------------------------------------------------------------
// Scanner internal data structures
// -----------------------------------------------------------------------------

typedef struct {
    _Atomic uint32_t refs;
    int fd;
} cdu_pinned_fd_t;

typedef enum : uint8_t {
    CDU_JOB_DIR = 0,
    CDU_JOB_STAT_SLICE = 1,
} cdu_job_kind_t;

// Compact directory job pushed onto Chase-Lev deque.
// Ancestor chain and path are packed inline after the header (1 single malloc).
typedef struct {
    cdu_job_kind_t job_kind;
    bool has_dev_ino;
    bool has_expected_entries;
    bool follow_self;
    bool deferred_own_count; // true when own bytes/dirs/inodes deferred for --exclude-caches
    uint32_t depth;
    uint32_t path_len;
    uint32_t child_name_off;
    uint32_t rel_offset;
    uint32_t anc_count;
    uint32_t expected_entries;
    uint32_t dir_id;        // forest mode ticket (CDU_NO_NODE if collapsed below keep_depth)
    uint32_t acc_dir_id;    // nearest materialized ancestor dir ticket for summary rollup
    uint32_t parent_dir_id; // forest mode parent ticket
    uint64_t root_dev;
    uint64_t dir_dev;
    uint64_t dir_ino;
    uint64_t own_disk_bytes;
    int64_t own_mtime;
    cdu_pinned_fd_t *parent_pin;
    // Trailing layout:
    //   cdu_dev_ino_t anc[anc_count] (8-byte aligned)
    //   char path[path_len + 1]
    alignas(8) unsigned char payload[];
} cdu_dir_job_t;

CDU_INLINE cdu_dev_ino_t *job_anc_ptr(cdu_dir_job_t *j) { return (cdu_dev_ino_t *)j->payload; }

CDU_INLINE char *job_path_ptr(cdu_dir_job_t *j) {
    return (char *)(j->payload + (size_t)j->anc_count * sizeof(cdu_dev_ino_t));
}

// Reusable per-directory child subdir list stored in worker scratch
typedef struct {
    uint32_t name_off;
    uint32_t name_len;
    uint32_t expected_entries;
    uint32_t dir_id;
    uint32_t acc_dir_id;
    uint64_t dev;
    uint64_t ino;
    uint64_t own_disk_bytes;
    int64_t own_mtime;
    bool has_dev_ino;
    bool has_expected_entries;
    bool follow_self;
    bool deferred_own_count;
} cdu_sub_entry_t;

// Thread-local forest node (zero contention during scan; packed to exactly 64 bytes!)
typedef struct {
    uint32_t parent_dir_id;
    uint32_t self_dir_id; // CDU_NO_NODE if non-dir or empty/leaf dir not descended
    uint32_t depth;
    uint32_t name_off;
    uint32_t name_len;
    cdu_node_kind_t kind;
    uint8_t flags;
    uint16_t err_no;
    uint64_t disk_bytes;
    uint64_t apparent_bytes;
    uint64_t dev;
    uint64_t ino;
    int64_t mtime;
} cdu_local_node_t;

typedef struct {
    uint32_t dir_id;
    uint16_t err_no;
} cdu_local_dir_err_t;

// Thread-local directory accumulator for stream_summary mode (packed to 40 bytes!)
typedef struct {
    uint32_t dir_id;
    uint32_t files;
    uint32_t dirs;
    uint32_t inodes;
    uint64_t disk_bytes;
    uint64_t apparent_bytes;
    int64_t max_mtime; // INT64_MIN sentinel when no mtime recorded
} cdu_local_dir_acc_t;

// Compact combined directory + accumulator record for stream_summary mode (exactly 56 bytes!)
// Replaces BOTH cdu_local_node_t (64B) AND cdu_local_dir_acc_t (40B) for non-root dirs!
typedef struct {
    uint32_t dir_id; // CDU_NO_NODE for empty leaf dir
    uint32_t parent_dir_id;
    uint32_t name_off; // offset into w->local_names
    uint16_t name_len;
    uint16_t depth;
    uint32_t files;  // direct non-stored nlink==1 files
    uint32_t dirs;   // collapsed child subdirs
    uint32_t inodes; // direct non-stored nlink==1 inodes + collapsed dirs
    uint16_t err_no;
    uint8_t flags;
    uint8_t pad_;
    uint64_t disk_bytes;     // own_disk + direct non-stored files
    uint64_t apparent_bytes; // direct non-stored files
    int64_t max_mtime;       // INT64_MIN if none
} cdu_sum_dir_t;

// Bounded Top-K file candidate for stream_summary mode (zero allocations on 99.9% rejected files)
typedef struct {
    uint32_t parent_dir_id;
    uint32_t depth;
    uint64_t disk_bytes;
    uint64_t apparent_bytes;
    uint64_t dev;
    uint64_t ino;
    int64_t mtime;
    cdu_node_kind_t kind;
    char *name;
    uint32_t name_len;
    char *rel_dir;
    uint32_t rel_dir_len;
} cdu_top_cand_t;

typedef struct {
    cdu_top_cand_t *items;
    uint32_t len;
    uint32_t cap;
} cdu_top_list_t;

// Per-worker extension hash table for --by-ext in stream_summary mode
typedef struct {
    uint32_t ext_off;
    uint32_t ext_len;
    uint64_t bytes;
    uint64_t count;
} cdu_wext_entry_t;

typedef struct {
    cdu_wext_entry_t *entries;
    size_t count;
    size_t cap;
    uint32_t *slots;
    size_t slot_cap;
    cdu_buf_t arena;
} cdu_wext_tab_t;

// Normalized metadata for one directory entry
typedef struct {
    uint64_t disk_bytes;
    uint64_t apparent_bytes;
    uint64_t dev;
    uint64_t ino;
    int64_t mtime;
    uint32_t nlink;
    uint32_t entry_count;
    uint32_t bsd_flags;
    cdu_node_kind_t kind;
    bool has_dev_ino;
    bool has_entry_count;
    bool dir_readable_hint;
    bool is_mountpoint;
    bool via_symlink;
    bool stat_err;
    int err_no;
} cdu_entry_info_t;

struct cdu_scan_ctx;

#if defined(__linux__)
typedef struct {
    int dirfd;
    const char *buf;
    const uint32_t *rec_offs;
    size_t n_recs;
    const char *dir_path;
    uint32_t dir_path_len;
    uint32_t rel_offset;
    uint32_t child_depth;
    uint32_t cur_dir_id;
    uint32_t cur_acc_dir_id;
    uint64_t root_dev;
    uint64_t cur_dev;
    const cdu_dev_ino_t *anc;
    uint32_t anc_count;

    alignas(CDU_CACHE_LINE) _Atomic size_t next_rec;
    alignas(CDU_CACHE_LINE) _Atomic uint32_t pending_jobs;
} cdu_linux_fanout_t;
#endif

// Cache-line-aligned per-worker state (ZERO false sharing across cores!)
typedef struct {
    alignas(CDU_CACHE_LINE) struct cdu_scan_ctx *ctx;
    uint32_t id;
    uint32_t rng_state;

    // Hot per-worker accumulators (merged once per operand — ZERO cross-core contention!)
    uint64_t acc_disk_bytes;
    uint64_t acc_apparent_bytes;
    uint64_t acc_files;
    uint64_t acc_dirs;
    uint64_t acc_inodes;
    uint64_t acc_errors;
    int64_t acc_max_mtime;
    bool acc_has_mtime;

    // Pending progress deltas (flushed every 256 entries when progress != nullptr)
    uint64_t prog_disk;
    uint64_t prog_app;
    uint64_t prog_files;
    uint64_t prog_dirs;
    uint64_t prog_errors;
    uint32_t prog_entries;

    // Lock-free Chase-Lev deque
    cdu_deque_t deque;

    // Serial LIFO job stack (when max_threads == 1)
    cdu_dir_job_t **serial_stack;
    size_t serial_len;
    size_t serial_cap;

    // Page-aligned syscall buffers (lazily allocated at 32 KiB, promoted to 128 KiB)
    char *dir_buf;
    size_t dir_buf_cap;
    char *dir_buf2;
    size_t dir_buf2_cap;
    char *big_dir_buf;
    size_t big_dir_cap;

    // Reusable inline DFS path & exclude scratch
    char *cur_path;
    size_t cur_path_cap;
    char *excl_scratch;
    size_t excl_scratch_cap;

    // Reusable inline DFS ancestor vector (64 inline + heap spill)
    cdu_anc_vec_t anc;

    // Reusable per-directory child subdir list
    cdu_sub_entry_t *subs;
    size_t subs_cap;
    size_t num_subs;
    char *sub_names;
    size_t sub_names_cap;
    size_t sub_names_len;

#if defined(__linux__)
    uint32_t *rec_offs;
    size_t rec_offs_cap;
    // Per-worker discovered subdirs during intra-directory stat fan-out
    cdu_sub_entry_t *fan_subs;
    size_t fan_subs_cap;
    size_t fan_num_subs;
    char *fan_sub_names;
    size_t fan_sub_names_cap;
    size_t fan_sub_names_len;
#endif

    // Forest-mode thread-local node & name buffers (NEVER allocated in sum_fast mode!)
    cdu_local_node_t *local_nodes;
    size_t local_nodes_len;
    size_t local_nodes_cap;
    char *local_names;
    size_t local_names_len;
    size_t local_names_cap;
    cdu_local_dir_err_t *local_errs;
    size_t local_errs_len;
    size_t local_errs_cap;
    uint32_t *local_excl_dirs;
    size_t local_excl_len;
    size_t local_excl_cap;

    // Stream-summary per-directory scalar accumulator & Top-K / extension buffers
    uint64_t cur_acc_disk;
    uint64_t cur_acc_app;
    uint64_t cur_acc_files;
    uint64_t cur_acc_dirs;
    uint64_t cur_acc_inodes;
    int64_t cur_acc_mtime;
    bool cur_acc_has_mtime;
    uint64_t acc_file_rows;

    cdu_local_dir_acc_t *local_dir_accs;
    size_t local_dir_accs_len;
    size_t local_dir_accs_cap;
    cdu_sum_dir_t *sum_dirs;
    size_t sum_dirs_len;
    size_t sum_dirs_cap;
    cdu_top_list_t top_files;
    cdu_top_list_t top_syms;
    cdu_wext_tab_t ext_tab;
} cdu_worker_t;

typedef struct cdu_scan_ctx {
    const cdu_config_t *cfg;
    cdu_progress_t *progress;
    cdu_excl_set_t excl;
    cdu_ino_table_t ino_tab;
    cdu_ext_table_t ext_tab;

    // Prior & upcoming file operands (for multi-operand dedup without touching ino_tab on nlink==1!)
    cdu_dev_ino_t *prior_file_ops;
    size_t prior_file_ops_len;
    size_t prior_file_ops_cap;
    cdu_dev_ino_t *watched_file_ops;
    size_t watched_file_ops_len;

    bool is_sum_fast;
    bool stream_summary;
    bool summary_keep_files;
    bool summary_split_syms;
    bool summary_count_file_rows;
    bool summary_collect_ext;
    uint32_t keep_depth;
    uint32_t summary_top_k;
    bool want_mtime;
    bool multi_operand;
    bool dedup_dirs;
    bool dedup_all_files;
    bool suppress_stderr;
    bool has_kern_dev;
    uint64_t kern_dev;
    int32_t max_pinned_fds;

#if defined(__APPLE__)
    struct attrlist attr_list;
    bool bulk_want_disk;
    bool bulk_want_app;
    bool bulk_want_nlink;
    bool bulk_want_dir_alloc;
    bool root_is_apfs;
#elif defined(__linux__)
    uint32_t statx_mask;
    _Atomic int use_noatime;
    _Atomic int use_statx;
    alignas(CDU_CACHE_LINE) _Atomic int fanout_busy;
    cdu_linux_fanout_t fanout;
#endif

    uint32_t max_threads;
    cdu_worker_t *workers;
    pthread_t *threads;

    alignas(CDU_CACHE_LINE) _Atomic uint32_t spawned_threads;
    alignas(CDU_CACHE_LINE) _Atomic int64_t active_jobs;
    alignas(CDU_CACHE_LINE) _Atomic int32_t pinned_fds;
    alignas(CDU_CACHE_LINE) _Atomic int done_flag;
    alignas(CDU_CACHE_LINE) _Atomic uint32_t sleeping_count;
    alignas(CDU_CACHE_LINE) _Atomic uint32_t park_seq;
    alignas(CDU_CACHE_LINE) _Atomic uint32_t next_dir_id;
    alignas(CDU_CACHE_LINE) _Atomic int had_error;

    alignas(CDU_CACHE_LINE) pthread_mutex_t spawn_mu;
    alignas(CDU_CACHE_LINE) pthread_mutex_t err_mu;
} cdu_scan_ctx_t;

// -----------------------------------------------------------------------------
// Progress, cancellation, diagnostics, and low-level syscalls
// -----------------------------------------------------------------------------

CDU_INLINE bool scan_cancelled(const cdu_scan_ctx_t *ctx) {
    return ctx->progress != nullptr &&
           CDU_UNLIKELY(atomic_load_explicit(&ctx->progress->cancel, memory_order_relaxed));
}

CDU_COLD static void worker_flush_progress_slow(cdu_scan_ctx_t *ctx, cdu_worker_t *w) {
    cdu_progress_t *p = ctx->progress;
    if (p == nullptr) {
        return;
    }
    if (w->prog_disk != 0) {
        atomic_fetch_add_explicit(&p->disk_bytes, w->prog_disk, memory_order_relaxed);
        w->prog_disk = 0;
    }
    if (w->prog_app != 0) {
        atomic_fetch_add_explicit(&p->apparent_bytes, w->prog_app, memory_order_relaxed);
        w->prog_app = 0;
    }
    if (w->prog_files != 0) {
        atomic_fetch_add_explicit(&p->files, w->prog_files, memory_order_relaxed);
        w->prog_files = 0;
    }
    if (w->prog_dirs != 0) {
        atomic_fetch_add_explicit(&p->dirs, w->prog_dirs, memory_order_relaxed);
        w->prog_dirs = 0;
    }
    if (w->prog_errors != 0) {
        atomic_fetch_add_explicit(&p->errors, w->prog_errors, memory_order_relaxed);
        w->prog_errors = 0;
    }
    w->prog_entries = 0;
}

CDU_INLINE void worker_maybe_flush_progress(cdu_scan_ctx_t *ctx, cdu_worker_t *w) {
    if (ctx->progress != nullptr && ((++w->prog_entries) & CDU_PROGRESS_FLUSH_MASK) == 0u) {
        worker_flush_progress_slow(ctx, w);
    }
}

CDU_COLD static void emit_scan_error(cdu_scan_ctx_t *ctx, const char *verb, const char *path,
                                     int err_no) {
    atomic_store_explicit(&ctx->had_error, 1, memory_order_relaxed);
    if (ctx->suppress_stderr) {
        return;
    }
    pthread_mutex_lock(&ctx->err_mu);
    fprintf(stderr, "cdu: cannot %s '%s': %s\n", verb, path, strerror(err_no));
    pthread_mutex_unlock(&ctx->err_mu);
}

CDU_COLD static void emit_child_error(cdu_scan_ctx_t *ctx, const char *verb, const char *dir_path,
                                      uint32_t dir_len, const char *name, uint32_t nlen,
                                      int err_no) {
    atomic_store_explicit(&ctx->had_error, 1, memory_order_relaxed);
    if (ctx->suppress_stderr) {
        return;
    }
    bool need_sep = (dir_len > 0 && dir_path[dir_len - 1] != '/');
    pthread_mutex_lock(&ctx->err_mu);
    fprintf(stderr, "cdu: cannot %s '%.*s%s%.*s': %s\n", verb, (int)dir_len, dir_path,
            need_sep ? "/" : "", (int)nlen, name, strerror(err_no));
    pthread_mutex_unlock(&ctx->err_mu);
}

static int open_dir_fast(cdu_scan_ctx_t *ctx, int parent_fd, const char *name, bool nofollow) {
    int flags = O_RDONLY | O_DIRECTORY | O_CLOEXEC;
    if (nofollow) {
        flags |= O_NOFOLLOW;
    }
#if defined(__linux__) && defined(O_NOATIME)
    if (atomic_load_explicit(&ctx->use_noatime, memory_order_relaxed) != 0) {
        int fd = openat(parent_fd, name, flags | O_NOATIME);
        if (fd >= 0) {
            return fd;
        }
        if (errno != EPERM) {
            return -1;
        }
        atomic_store_explicit(&ctx->use_noatime, 0, memory_order_relaxed);
    }
#else
    (void)ctx;
#endif
    return openat(parent_fd, name, flags);
}

static bool stat_entry_at(cdu_scan_ctx_t *ctx, int dirfd, const char *name, bool follow,
                          cdu_entry_info_t *out) {
    memset(out, 0, sizeof(*out));
    out->nlink = 1;
#if defined(__linux__) && CDU_HAVE_STATX
    if (atomic_load_explicit(&ctx->use_statx, memory_order_relaxed) != 0) {
        struct statx stx;
        int sx_flags = AT_STATX_DONT_SYNC | (follow ? 0 : AT_SYMLINK_NOFOLLOW);
        long rc = syscall(SYS_statx, dirfd, name, sx_flags, ctx->statx_mask, &stx);
        if (rc == 0) {
            out->kind = mode_to_kind((mode_t)stx.stx_mode);
            out->disk_bytes = blocks_to_bytes_u64((uint64_t)stx.stx_blocks);
            out->apparent_bytes = (out->kind == CDU_NODE_DIR) ? 0ULL : (uint64_t)stx.stx_size;
            out->dev = (uint64_t)makedev(stx.stx_dev_major, stx.stx_dev_minor);
            out->ino = (uint64_t)stx.stx_ino;
            out->nlink = (stx.stx_nlink == 0) ? 1u : (uint32_t)stx.stx_nlink;
            out->mtime = ctx->want_mtime ? (int64_t)stx.stx_mtime.tv_sec : 0;
            out->has_dev_ino = true;
            return true;
        }
        if (errno == ENOSYS || errno == EPERM) {
            atomic_store_explicit(&ctx->use_statx, 0, memory_order_relaxed);
        } else {
            out->stat_err = true;
            out->err_no = errno;
            return false;
        }
    }
#else
    (void)ctx;
#endif
    struct stat st;
    int sflags = follow ? 0 : AT_SYMLINK_NOFOLLOW;
#if defined(__APPLE__) && defined(AT_REALDEV)
    sflags |= AT_REALDEV;
#endif
    if (fstatat(dirfd, name, &st, sflags) != 0) {
        out->stat_err = true;
        out->err_no = errno;
        return false;
    }
    out->kind = mode_to_kind(st.st_mode);
    out->disk_bytes = blocks_to_bytes_i64((int64_t)st.st_blocks);
    out->apparent_bytes =
        (out->kind == CDU_NODE_DIR) ? 0ULL : ((st.st_size > 0) ? (uint64_t)st.st_size : 0ULL);
    out->dev = (uint64_t)st.st_dev;
    out->ino = (uint64_t)st.st_ino;
    out->nlink = (st.st_nlink == 0) ? 1u : (uint32_t)st.st_nlink;
    out->mtime = (int64_t)st.st_mtime;
    out->has_dev_ino = true;
#if defined(__APPLE__)
    out->bsd_flags = st.st_flags;
#endif
    return true;
}

static bool stat_open_dir_fd(cdu_scan_ctx_t *ctx, int dirfd, cdu_entry_info_t *out) {
    memset(out, 0, sizeof(*out));
    out->kind = CDU_NODE_DIR;
    out->nlink = 1;
#if defined(__linux__) && CDU_HAVE_STATX
    if (atomic_load_explicit(&ctx->use_statx, memory_order_relaxed) != 0) {
        struct statx stx;
        long rc = syscall(SYS_statx, dirfd, "", AT_EMPTY_PATH | AT_STATX_DONT_SYNC,
                          ctx->statx_mask, &stx);
        if (rc == 0) {
            out->kind = mode_to_kind((mode_t)stx.stx_mode);
            out->disk_bytes = blocks_to_bytes_u64((uint64_t)stx.stx_blocks);
            out->apparent_bytes = 0;
            out->dev = (uint64_t)makedev(stx.stx_dev_major, stx.stx_dev_minor);
            out->ino = (uint64_t)stx.stx_ino;
            out->mtime = ctx->want_mtime ? (int64_t)stx.stx_mtime.tv_sec : 0;
            out->has_dev_ino = true;
            return true;
        }
        if (errno == ENOSYS || errno == EPERM) {
            atomic_store_explicit(&ctx->use_statx, 0, memory_order_relaxed);
        }
    }
#else
    (void)ctx;
#endif
    struct stat st;
#if defined(__APPLE__) && defined(AT_REALDEV)
    if (fstatat(dirfd, ".", &st, AT_SYMLINK_NOFOLLOW | AT_REALDEV) != 0) {
        if (fstat(dirfd, &st) != 0) {
            out->stat_err = true;
            out->err_no = errno;
            return false;
        }
    }
#else
    if (fstat(dirfd, &st) != 0) {
        out->stat_err = true;
        out->err_no = errno;
        return false;
    }
#endif
    out->kind = mode_to_kind(st.st_mode);
    out->disk_bytes = blocks_to_bytes_i64((int64_t)st.st_blocks);
    out->apparent_bytes = 0;
    out->dev = (uint64_t)st.st_dev;
    out->ino = (uint64_t)st.st_ino;
    out->mtime = (int64_t)st.st_mtime;
    out->has_dev_ino = true;
#if defined(__APPLE__)
    out->bsd_flags = st.st_flags;
#endif
    return true;
}

// -----------------------------------------------------------------------------
// Worker local storage helpers (zero-lock during parallel scan)
// -----------------------------------------------------------------------------

static char *clean_root_dup(const char *raw, size_t *out_len, bool *out_trailing_slash);

CDU_INLINE bool watched_file_ops_has(const cdu_scan_ctx_t *ctx, uint64_t dev, uint64_t ino) {
    if (CDU_LIKELY(ctx->watched_file_ops_len == 0) || ino == 0) {
        return false;
    }
    for (size_t i = 0; i < ctx->watched_file_ops_len; ++i) {
        if (ctx->watched_file_ops[i].ino == ino && ctx->watched_file_ops[i].dev == dev) {
            return true;
        }
    }
    return false;
}

static void preprobe_watched_file_ops(cdu_scan_ctx_t *ctx, char *const *paths, size_t op_count) {
    if (op_count <= 1u || ctx->cfg->count_links) {
        return;
    }
    cdu_dev_ino_t *arr = (cdu_dev_ino_t *)malloc((op_count - 1u) * sizeof(cdu_dev_ino_t));
    if (arr == nullptr) {
        return;
    }
    size_t n = 0;
    for (size_t i = 1u; i < op_count; ++i) {
        size_t clen = 0;
        bool has_trail = false;
        char *clean = clean_root_dup(paths[i], &clen, &has_trail);
        if (clean == nullptr) {
            continue;
        }
        bool follow = has_trail || ctx->cfg->symlink_mode == CDU_SYMLINK_ARGS ||
                      ctx->cfg->symlink_mode == CDU_SYMLINK_ALL;
        cdu_entry_info_t info;
        if (stat_entry_at(ctx, AT_FDCWD, clean, follow, &info) && info.kind != CDU_NODE_DIR &&
            info.ino != 0) {
            arr[n].dev = info.dev;
            arr[n].ino = info.ino;
            n++;
        }
        free(clean);
    }
    if (n == 0) {
        free(arr);
        return;
    }
    ctx->watched_file_ops = arr;
    ctx->watched_file_ops_len = n;
}

CDU_INLINE bool prior_file_ops_has(const cdu_scan_ctx_t *ctx, uint64_t dev, uint64_t ino) {
    if (CDU_LIKELY(ctx->prior_file_ops_len == 0) || ino == 0) {
        return false;
    }
    for (size_t i = 0; i < ctx->prior_file_ops_len; ++i) {
        if (ctx->prior_file_ops[i].ino == ino && ctx->prior_file_ops[i].dev == dev) {
            return true;
        }
    }
    return false;
}

static bool prior_file_ops_add(cdu_scan_ctx_t *ctx, uint64_t dev, uint64_t ino) {
    if (ino == 0) {
        return true;
    }
    if (ctx->prior_file_ops_len == ctx->prior_file_ops_cap) {
        size_t ncap = ctx->prior_file_ops_cap ? ctx->prior_file_ops_cap * 2u : 16u;
        cdu_dev_ino_t *na =
            (cdu_dev_ino_t *)realloc(ctx->prior_file_ops, ncap * sizeof(cdu_dev_ino_t));
        if (na == nullptr) {
            return false;
        }
        ctx->prior_file_ops = na;
        ctx->prior_file_ops_cap = ncap;
    }
    ctx->prior_file_ops[ctx->prior_file_ops_len].dev = dev;
    ctx->prior_file_ops[ctx->prior_file_ops_len].ino = ino;
    ctx->prior_file_ops_len++;
    return true;
}

CDU_INLINE void worker_update_mtime(cdu_worker_t *w, int64_t mt) {
    if (!w->acc_has_mtime || mt > w->acc_max_mtime) {
        w->acc_has_mtime = true;
        w->acc_max_mtime = mt;
    }
}

CDU_COLD static bool worker_push_sub_grow(cdu_sub_entry_t **arr, size_t *cap, char **names,
                                          size_t *names_cap, size_t names_len, uint32_t nlen) {
    if (*cap == 0 || *arr == nullptr) {
        size_t ncap = 64u;
        cdu_sub_entry_t *ns = (cdu_sub_entry_t *)malloc(ncap * sizeof(cdu_sub_entry_t));
        if (ns == nullptr) {
            return false;
        }
        *arr = ns;
        *cap = ncap;
    } else {
        size_t ncap = *cap * 2u;
        cdu_sub_entry_t *ns = (cdu_sub_entry_t *)realloc(*arr, ncap * sizeof(cdu_sub_entry_t));
        if (ns == nullptr) {
            return false;
        }
        *arr = ns;
        *cap = ncap;
    }
    return ensure_buf(names, names_cap, names_len + (size_t)nlen + 1u);
}

static bool push_sub_into(cdu_sub_entry_t **arr, size_t *len, size_t *cap, char **names,
                          size_t *names_len, size_t *names_cap, const char *name, uint32_t nlen,
                          bool has_dev_ino, uint64_t dev, uint64_t ino, bool has_expected_entries,
                          uint32_t expected_entries, bool follow_self, bool deferred_own_count,
                          uint64_t own_disk_bytes, int64_t own_mtime, uint32_t dir_id,
                          uint32_t acc_dir_id) {
    if (CDU_UNLIKELY(*len == *cap)) {
        if (!worker_push_sub_grow(arr, cap, names, names_cap, *names_len, nlen)) {
            return false;
        }
    } else if (CDU_UNLIKELY(*names_len + (size_t)nlen + 1u > *names_cap)) {
        if (!ensure_buf(names, names_cap, *names_len + (size_t)nlen + 1u)) {
            return false;
        }
    }
    uint32_t off = (uint32_t)*names_len;
    memcpy(*names + off, name, nlen);
    (*names)[off + nlen] = '\0';
    *names_len += (size_t)nlen + 1u;

    cdu_sub_entry_t *e = &(*arr)[(*len)++];
    e->name_off = off;
    e->name_len = nlen;
    e->expected_entries = expected_entries;
    e->dir_id = dir_id;
    e->acc_dir_id = acc_dir_id;
    e->dev = dev;
    e->ino = ino;
    e->own_disk_bytes = own_disk_bytes;
    e->own_mtime = own_mtime;
    e->has_dev_ino = has_dev_ino;
    e->has_expected_entries = has_expected_entries;
    e->follow_self = follow_self;
    e->deferred_own_count = deferred_own_count;
    return true;
}

CDU_COLD static bool worker_grow_local_nodes(cdu_worker_t *w, uint32_t nlen) {
    if (w->local_nodes_len == w->local_nodes_cap) {
        size_t ncap = w->local_nodes_cap ? (w->local_nodes_cap + (w->local_nodes_cap >> 1) + 16u)
                                         : 64u;
        cdu_local_node_t *nn =
            (cdu_local_node_t *)realloc(w->local_nodes, ncap * sizeof(cdu_local_node_t));
        if (CDU_UNLIKELY(nn == nullptr)) {
            return false;
        }
        w->local_nodes = nn;
        w->local_nodes_cap = ncap;
    }
    size_t need = 0;
    if (ckd_add(&need, w->local_names_len, (size_t)nlen) || ckd_add(&need, need, (size_t)1) ||
        need > (size_t)UINT32_MAX) {
        return false;
    }
    return ensure_buf(&w->local_names, &w->local_names_cap, need);
}

CDU_INLINE void worker_record_node(cdu_worker_t *w, uint32_t parent_dir_id, uint32_t self_dir_id,
                                   uint32_t depth, const char *name, uint32_t nlen,
                                   uint64_t disk_bytes, uint64_t apparent_bytes, uint64_t dev,
                                   uint64_t ino, int64_t mtime, cdu_node_kind_t kind, uint8_t flags,
                                   uint16_t err_no) {
    if (CDU_UNLIKELY(w->local_nodes_len == w->local_nodes_cap ||
                     w->local_names_len + (size_t)nlen + 1u > w->local_names_cap ||
                     w->local_names_len + (size_t)nlen + 1u > (size_t)UINT32_MAX)) {
        if (!worker_grow_local_nodes(w, nlen)) {
            return;
        }
    }
    uint32_t noff = (uint32_t)w->local_names_len;
    memcpy(w->local_names + noff, name, nlen);
    w->local_names[noff + nlen] = '\0';
    w->local_names_len += (size_t)nlen + 1u;

    cdu_local_node_t *n = &w->local_nodes[w->local_nodes_len++];
    n->parent_dir_id = parent_dir_id;
    n->self_dir_id = self_dir_id;
    n->depth = depth;
    n->name_off = noff;
    n->name_len = nlen;
    n->disk_bytes = disk_bytes;
    n->apparent_bytes = apparent_bytes;
    n->dev = dev;
    n->ino = ino;
    n->mtime = mtime;
    n->kind = kind;
    n->flags = flags;
    n->err_no = err_no;
}

CDU_COLD static void worker_record_dir_err(cdu_worker_t *w, uint32_t dir_id, uint16_t err_no) {
    if (w->local_errs_len == w->local_errs_cap) {
        size_t ncap = w->local_errs_cap ? w->local_errs_cap * 2u : 16u;
        cdu_local_dir_err_t *ne =
            (cdu_local_dir_err_t *)realloc(w->local_errs, ncap * sizeof(cdu_local_dir_err_t));
        if (ne == nullptr) {
            return;
        }
        w->local_errs = ne;
        w->local_errs_cap = ncap;
    }
    w->local_errs[w->local_errs_len].dir_id = dir_id;
    w->local_errs[w->local_errs_len].err_no = err_no;
    w->local_errs_len++;
}

CDU_COLD static void worker_record_excl_dir(cdu_worker_t *w, uint32_t dir_id) {
    if (w->local_excl_len == w->local_excl_cap) {
        size_t ncap = w->local_excl_cap ? w->local_excl_cap * 2u : 16u;
        uint32_t *ne = (uint32_t *)realloc(w->local_excl_dirs, ncap * sizeof(uint32_t));
        if (ne == nullptr) {
            return;
        }
        w->local_excl_dirs = ne;
        w->local_excl_cap = ncap;
    }
    w->local_excl_dirs[w->local_excl_len++] = dir_id;
}

// -----------------------------------------------------------------------------
// Stream-summary helpers: per-dir accumulators, Top-K bounded list, ext table
// -----------------------------------------------------------------------------

CDU_INLINE bool scan_size_passes(const cdu_config_t *cfg, uint64_t val) {
    if (cfg->has_min_bytes && val < cfg->min_bytes) {
        return false;
    }
    if (cfg->has_threshold) {
        if (cfg->threshold >= 0) {
            if (val < (uint64_t)cfg->threshold) {
                return false;
            }
        } else {
            uint64_t lim = (cfg->threshold == INT64_MIN)
                               ? ((uint64_t)INT64_MAX + 1ULL)
                               : (uint64_t)(-(cfg->threshold));
            if (val > lim) {
                return false;
            }
        }
    }
    return true;
}

CDU_INLINE bool scan_depth_passes(const cdu_config_t *cfg, uint32_t depth) {
    if (!cfg->has_max_depth || cfg->max_depth < 0) {
        return true;
    }
    return depth <= (uint32_t)cfg->max_depth;
}

CDU_INLINE void worker_reset_cur_acc(cdu_worker_t *w) {
    w->cur_acc_disk = 0;
    w->cur_acc_app = 0;
    w->cur_acc_files = 0;
    w->cur_acc_dirs = 0;
    w->cur_acc_inodes = 0;
    w->cur_acc_mtime = 0;
    w->cur_acc_has_mtime = false;
}

CDU_INLINE void worker_cur_acc_mtime(cdu_worker_t *w, int64_t mt) {
    if (!w->cur_acc_has_mtime || mt > w->cur_acc_mtime) {
        w->cur_acc_has_mtime = true;
        w->cur_acc_mtime = mt;
    }
}

static void worker_push_dir_acc(cdu_worker_t *w, uint32_t dir_id, uint64_t disk, uint64_t app,
                                uint64_t files, uint64_t dirs, uint64_t inodes, int64_t mtime,
                                bool has_mtime) {
    if (dir_id == CDU_NO_NODE) {
        return;
    }
    if (disk == 0 && app == 0 && files == 0 && dirs == 0 && inodes == 0 && !has_mtime) {
        return;
    }
    int64_t mt_val = (has_mtime && mtime != INT64_MIN) ? mtime : (has_mtime ? (INT64_MIN + 1) : INT64_MIN);
    // Coalesce consecutive flushes to the same ancestor dir_id when u32 counts won't overflow
    if (w->local_dir_accs_len > 0 && files <= UINT32_MAX && dirs <= UINT32_MAX &&
        inodes <= UINT32_MAX) {
        cdu_local_dir_acc_t *prev = &w->local_dir_accs[w->local_dir_accs_len - 1u];
        if (prev->dir_id == dir_id && (uint64_t)prev->files + files <= UINT32_MAX &&
            (uint64_t)prev->dirs + dirs <= UINT32_MAX &&
            (uint64_t)prev->inodes + inodes <= UINT32_MAX) {
            prev->disk_bytes = cdu_add_sat(prev->disk_bytes, disk);
            prev->apparent_bytes = cdu_add_sat(prev->apparent_bytes, app);
            prev->files += (uint32_t)files;
            prev->dirs += (uint32_t)dirs;
            prev->inodes += (uint32_t)inodes;
            if (mt_val != INT64_MIN && (prev->max_mtime == INT64_MIN || mt_val > prev->max_mtime)) {
                prev->max_mtime = mt_val;
            }
            return;
        }
    }
    // Split across entries if any single flush exceeds UINT32_MAX (practically unreachable)
    for (;;) {
        if (CDU_UNLIKELY(w->local_dir_accs_len == w->local_dir_accs_cap)) {
            size_t ncap = w->local_dir_accs_cap
                              ? (w->local_dir_accs_cap + (w->local_dir_accs_cap >> 1) + 16u)
                              : 32u;
            cdu_local_dir_acc_t *na = (cdu_local_dir_acc_t *)realloc(
                w->local_dir_accs, ncap * sizeof(cdu_local_dir_acc_t));
            if (CDU_UNLIKELY(na == nullptr)) {
                return;
            }
            w->local_dir_accs = na;
            w->local_dir_accs_cap = ncap;
        }
        uint32_t cf = files > UINT32_MAX ? UINT32_MAX : (uint32_t)files;
        uint32_t cd = dirs > UINT32_MAX ? UINT32_MAX : (uint32_t)dirs;
        uint32_t ci = inodes > UINT32_MAX ? UINT32_MAX : (uint32_t)inodes;
        cdu_local_dir_acc_t *a = &w->local_dir_accs[w->local_dir_accs_len++];
        a->dir_id = dir_id;
        a->files = cf;
        a->dirs = cd;
        a->inodes = ci;
        a->disk_bytes = disk;
        a->apparent_bytes = app;
        a->max_mtime = mt_val;
        disk = 0;
        app = 0;
        mt_val = INT64_MIN;
        files -= cf;
        dirs -= cd;
        inodes -= ci;
        if (files == 0 && dirs == 0 && inodes == 0) {
            break;
        }
    }
}

CDU_INLINE void worker_flush_cur_acc(cdu_worker_t *w, uint32_t acc_dir_id) {
    worker_push_dir_acc(w, acc_dir_id, w->cur_acc_disk, w->cur_acc_app, w->cur_acc_files,
                        w->cur_acc_dirs, w->cur_acc_inodes, w->cur_acc_mtime, w->cur_acc_has_mtime);
    worker_reset_cur_acc(w);
}

CDU_COLD static bool worker_grow_sum_dirs(cdu_worker_t *w, uint32_t nlen) {
    if (w->sum_dirs_len == w->sum_dirs_cap) {
        size_t ncap =
            w->sum_dirs_cap ? (w->sum_dirs_cap + (w->sum_dirs_cap >> 1) + 16u) : 64u;
        cdu_sum_dir_t *ns =
            (cdu_sum_dir_t *)realloc(w->sum_dirs, ncap * sizeof(cdu_sum_dir_t));
        if (CDU_UNLIKELY(ns == nullptr)) {
            return false;
        }
        w->sum_dirs = ns;
        w->sum_dirs_cap = ncap;
    }
    size_t need = 0;
    if (ckd_add(&need, w->local_names_len, (size_t)nlen) || ckd_add(&need, need, (size_t)1) ||
        need > (size_t)UINT32_MAX) {
        return false;
    }
    return ensure_buf(&w->local_names, &w->local_names_cap, need);
}

static void worker_record_sum_dir(cdu_worker_t *w, uint32_t dir_id, uint32_t parent_dir_id,
                                  uint32_t depth, const char *name, uint32_t nlen, uint64_t disk,
                                  uint64_t app, uint64_t files, uint64_t dirs, uint64_t inodes,
                                  int64_t mtime, bool has_mtime, uint8_t flags, uint16_t err_no) {
    if (nlen > UINT16_MAX) {
        nlen = UINT16_MAX;
    }
    if (CDU_UNLIKELY(w->sum_dirs_len == w->sum_dirs_cap ||
                     w->local_names_len + (size_t)nlen + 1u > w->local_names_cap ||
                     w->local_names_len + (size_t)nlen + 1u > (size_t)UINT32_MAX)) {
        if (!worker_grow_sum_dirs(w, nlen)) {
            return;
        }
    }
    uint32_t noff = (uint32_t)w->local_names_len;
    if (nlen > 0) {
        memcpy(w->local_names + noff, name, nlen);
    }
    w->local_names[noff + nlen] = '\0';
    w->local_names_len += (size_t)nlen + 1u;

    uint32_t cf = files > UINT32_MAX ? UINT32_MAX : (uint32_t)files;
    uint32_t cd = dirs > UINT32_MAX ? UINT32_MAX : (uint32_t)dirs;
    uint32_t ci = inodes > UINT32_MAX ? UINT32_MAX : (uint32_t)inodes;

    cdu_sum_dir_t *d = &w->sum_dirs[w->sum_dirs_len++];
    d->dir_id = dir_id;
    d->parent_dir_id = parent_dir_id;
    d->name_off = noff;
    d->name_len = (uint16_t)nlen;
    d->depth = (depth > UINT16_MAX) ? UINT16_MAX : (uint16_t)depth;
    d->files = cf;
    d->dirs = cd;
    d->inodes = ci;
    d->err_no = err_no;
    d->flags = flags;
    d->pad_ = 0;
    d->disk_bytes = disk;
    d->apparent_bytes = app;
    d->max_mtime = (has_mtime && mtime != INT64_MIN) ? mtime : (has_mtime ? (INT64_MIN + 1) : INT64_MIN);

    // Spill any >UINT32_MAX overflow via local_dir_accs (practically unreachable)
    if (CDU_UNLIKELY(files > cf || dirs > cd || inodes > ci) && dir_id != CDU_NO_NODE) {
        worker_push_dir_acc(w, dir_id, 0, 0, files - cf, dirs - cd, inodes - ci, 0, false);
    }
}

static int cmp_bytes_lex_scan(const char *a, size_t alen, const char *b, size_t blen) {
    size_t m = alen < blen ? alen : blen;
    if (m > 0) {
        int c = memcmp(a, b, m);
        if (c != 0) {
            return c;
        }
    }
    return alen < blen ? -1 : (alen > blen ? 1 : 0);
}

// Compare virtual paths `(rel_a ? rel_a + '/' : "") + name_a` vs `(rel_b ? rel_b + '/' : "") + name_b`
// with zero heap allocation (matches full-path lex order in report.c bit-for-bit).
static int cmp_rel_join_name(const char *rel_a, size_t rlen_a, const char *name_a, size_t nlen_a,
                             const char *rel_b, size_t rlen_b, const char *name_b, size_t nlen_b) {
    size_t tot_a = (rlen_a > 0 ? rlen_a + 1u : 0u) + nlen_a;
    size_t tot_b = (rlen_b > 0 ? rlen_b + 1u : 0u) + nlen_b;
    size_t lim = tot_a < tot_b ? tot_a : tot_b;
    for (size_t i = 0; i < lim; ++i) {
        unsigned char ca;
        if (rlen_a > 0) {
            if (i < rlen_a) {
                ca = (unsigned char)rel_a[i];
            } else if (i == rlen_a) {
                ca = '/';
            } else {
                ca = (unsigned char)name_a[i - rlen_a - 1u];
            }
        } else {
            ca = (unsigned char)name_a[i];
        }

        unsigned char cb;
        if (rlen_b > 0) {
            if (i < rlen_b) {
                cb = (unsigned char)rel_b[i];
            } else if (i == rlen_b) {
                cb = '/';
            } else {
                cb = (unsigned char)name_b[i - rlen_b - 1u];
            }
        } else {
            cb = (unsigned char)name_b[i];
        }

        if (ca != cb) {
            return ca < cb ? -1 : 1;
        }
    }
    return tot_a < tot_b ? -1 : (tot_a > tot_b ? 1 : 0);
}

// Returns < 0 if candidate A ranks BEFORE candidate B (larger size, or smaller name, or smaller path)
static int cmp_top_cand_raw(uint64_t sz_a, const char *name_a, uint32_t nlen_a, const char *rel_a,
                            uint32_t rlen_a, const cdu_top_cand_t *b, bool apparent) {
    uint64_t sz_b = apparent ? b->apparent_bytes : b->disk_bytes;
    if (sz_a != sz_b) {
        return sz_a > sz_b ? -1 : 1;
    }
    int nc = cmp_bytes_lex_scan(name_a, nlen_a, b->name, b->name_len);
    if (nc != 0) {
        return nc;
    }
    return cmp_rel_join_name(rel_a, rlen_a, name_a, nlen_a, b->rel_dir, b->rel_dir_len, b->name,
                             b->name_len);
}

static void top_list_destroy(cdu_top_list_t *list) {
    if (list->items != nullptr) {
        for (uint32_t i = 0; i < list->len; ++i) {
            free(list->items[i].name);
            free(list->items[i].rel_dir);
        }
        free(list->items);
    }
    list->items = nullptr;
    list->len = 0;
    list->cap = 0;
}

CDU_COLD static void top_list_insert_slow(cdu_top_list_t *list, uint32_t max_k, bool apparent,
                                          uint32_t parent_dir_id, uint32_t depth, uint64_t disk,
                                          uint64_t app, uint64_t dev, uint64_t ino, int64_t mtime,
                                          cdu_node_kind_t kind, const char *name, uint32_t nlen,
                                          const char *dir_path, uint32_t dir_path_len,
                                          uint32_t rel_offset) {
    if (list->items == nullptr) {
        list->items = (cdu_top_cand_t *)calloc(max_k, sizeof(cdu_top_cand_t));
        if (list->items == nullptr) {
            return;
        }
        list->cap = max_k;
    }

    const char *rel_dir = (dir_path_len > rel_offset) ? (dir_path + rel_offset) : "";
    uint32_t rlen = (dir_path_len > rel_offset) ? (dir_path_len - rel_offset) : 0u;
    while (rlen > 0 && rel_dir[0] == '/') {
        rel_dir++;
        rlen--;
    }

    uint64_t sz = apparent ? app : disk;
    bool full = (list->len == list->cap);
    if (full && cmp_top_cand_raw(sz, name, nlen, rel_dir, rlen, &list->items[list->cap - 1u],
                                 apparent) >= 0) {
        return;
    }

    char *ncopy = (char *)malloc((size_t)nlen + 1u);
    if (ncopy == nullptr) {
        return;
    }
    memcpy(ncopy, name, nlen);
    ncopy[nlen] = '\0';

    char *rcopy = nullptr;
    if (rlen > 0) {
        rcopy = (char *)malloc((size_t)rlen + 1u);
        if (rcopy == nullptr) {
            free(ncopy);
            return;
        }
        memcpy(rcopy, rel_dir, rlen);
        rcopy[rlen] = '\0';
    }

    uint32_t pos;
    if (full) {
        pos = list->cap - 1u;
        free(list->items[pos].name);
        free(list->items[pos].rel_dir);
    } else {
        pos = list->len++;
    }

    while (pos > 0u &&
           cmp_top_cand_raw(sz, ncopy, nlen, rcopy ? rcopy : "", rlen, &list->items[pos - 1u],
                            apparent) < 0) {
        list->items[pos] = list->items[pos - 1u];
        pos--;
    }

    list->items[pos] = (cdu_top_cand_t){
        .parent_dir_id = parent_dir_id,
        .depth = depth,
        .disk_bytes = disk,
        .apparent_bytes = app,
        .dev = dev,
        .ino = ino,
        .mtime = mtime,
        .kind = kind,
        .name = ncopy,
        .name_len = nlen,
        .rel_dir = rcopy,
        .rel_dir_len = rlen,
    };
}

CDU_INLINE void top_list_consider(cdu_top_list_t *list, uint32_t max_k, bool apparent,
                                  uint32_t parent_dir_id, uint32_t depth, uint64_t disk,
                                  uint64_t app, uint64_t dev, uint64_t ino, int64_t mtime,
                                  cdu_node_kind_t kind, const char *name, uint32_t nlen,
                                  const char *dir_path, uint32_t dir_path_len,
                                  uint32_t rel_offset) {
    uint64_t sz = apparent ? app : disk;
    if (CDU_LIKELY(list->len == max_k && max_k > 0u)) {
        const cdu_top_cand_t *last = &list->items[max_k - 1u];
        uint64_t cut = apparent ? last->apparent_bytes : last->disk_bytes;
        if (CDU_LIKELY(sz < cut)) {
            return;
        }
    }
    top_list_insert_slow(list, max_k, apparent, parent_dir_id, depth, disk, app, dev, ino, mtime,
                         kind, name, nlen, dir_path, dir_path_len, rel_offset);
}

static void wext_tab_destroy(cdu_wext_tab_t *t) {
    free(t->entries);
    free(t->slots);
    cdu_buf_destroy(&t->arena);
    memset(t, 0, sizeof(*t));
}

static bool wext_tab_rehash(cdu_wext_tab_t *t, size_t new_cap) {
    uint32_t *ns = (uint32_t *)calloc(new_cap, sizeof(uint32_t));
    if (ns == nullptr) {
        return false;
    }
    size_t mask = new_cap - 1u;
    for (size_t i = 0; i < t->count; ++i) {
        const cdu_wext_entry_t *e = &t->entries[i];
        size_t pos = (size_t)cdu_hash_bytes(t->arena.data + e->ext_off, e->ext_len) & mask;
        while (ns[pos] != 0) {
            pos = (pos + 1u) & mask;
        }
        ns[pos] = (uint32_t)(i + 1u);
    }
    free(t->slots);
    t->slots = ns;
    t->slot_cap = new_cap;
    return true;
}

static void wext_tab_add_n(cdu_wext_tab_t *t, const char *ext, size_t ext_len, uint64_t bytes,
                           uint64_t cnt) {
    if (CDU_UNLIKELY(t->slot_cap == 0 || (t->count + 1u) * 10u >= t->slot_cap * 7u)) {
        size_t nc = t->slot_cap == 0 ? 64u : t->slot_cap * 2u;
        if (!wext_tab_rehash(t, nc)) {
            return;
        }
    }
    size_t mask = t->slot_cap - 1u;
    size_t pos = (size_t)cdu_hash_bytes(ext, ext_len) & mask;
    for (;;) {
        uint32_t v = t->slots[pos];
        if (v == 0) {
            if (t->count == t->cap) {
                size_t nc = t->cap == 0 ? 32u : t->cap * 2u;
                cdu_wext_entry_t *ne =
                    (cdu_wext_entry_t *)realloc(t->entries, nc * sizeof(cdu_wext_entry_t));
                if (ne == nullptr) {
                    return;
                }
                t->entries = ne;
                t->cap = nc;
            }
            if (t->arena.len + ext_len > UINT32_MAX) {
                return;
            }
            uint32_t off = (uint32_t)t->arena.len;
            if (!cdu_buf_append(&t->arena, ext, ext_len)) {
                return;
            }
            t->entries[t->count] = (cdu_wext_entry_t){
                .ext_off = off,
                .ext_len = (uint32_t)ext_len,
                .bytes = bytes,
                .count = cnt,
            };
            t->count++;
            t->slots[pos] = (uint32_t)t->count;
            return;
        }
        cdu_wext_entry_t *e = &t->entries[v - 1u];
        if (e->ext_len == ext_len && memcmp(t->arena.data + e->ext_off, ext, ext_len) == 0) {
            e->bytes = cdu_add_sat(e->bytes, bytes);
            e->count = cdu_add_sat(e->count, cnt);
            return;
        }
        pos = (pos + 1u) & mask;
    }
}

CDU_INLINE void pin_unref(cdu_scan_ctx_t *ctx, cdu_pinned_fd_t *pin) {
    if (pin == nullptr) {
        return;
    }
    if (ctx->max_threads == 1) {
        uint32_t cur = atomic_load_explicit(&pin->refs, memory_order_relaxed);
        if (cur == 1u) {
            close(pin->fd);
            free(pin);
            int32_t cp = atomic_load_explicit(&ctx->pinned_fds, memory_order_relaxed);
            atomic_store_explicit(&ctx->pinned_fds, cp - 1, memory_order_relaxed);
        } else {
            atomic_store_explicit(&pin->refs, cur - 1u, memory_order_relaxed);
        }
        return;
    }
    if (atomic_fetch_sub_explicit(&pin->refs, 1u, memory_order_acq_rel) == 1u) {
        close(pin->fd);
        free(pin);
        atomic_fetch_sub_explicit(&ctx->pinned_fds, 1, memory_order_relaxed);
    }
}

static cdu_dir_job_t *alloc_dir_job(const char *prefix, uint32_t prefix_len, const char *child,
                                    uint32_t child_len, uint32_t rel_offset, uint32_t depth,
                                    uint64_t root_dev, const cdu_dev_ino_t *anc, uint32_t anc_count,
                                    cdu_pinned_fd_t *parent_pin, bool has_dev_ino, uint64_t dev,
                                    uint64_t ino, bool has_expected_entries,
                                    uint32_t expected_entries, bool follow_self,
                                    bool deferred_own_count, uint64_t own_disk_bytes,
                                    int64_t own_mtime, uint32_t dir_id, uint32_t acc_dir_id,
                                    uint32_t parent_dir_id) {
    bool need_sep = (prefix_len > 0 && child_len > 0 && prefix[prefix_len - 1] != '/');
    uint32_t child_off = prefix_len + (need_sep ? 1u : 0u);
    uint32_t plen = child_off + child_len;
    size_t anc_bytes = (size_t)anc_count * sizeof(cdu_dev_ino_t);
    size_t total = sizeof(cdu_dir_job_t) + anc_bytes + (size_t)plen + 1u;

    cdu_dir_job_t *job = (cdu_dir_job_t *)malloc(total);
    if (CDU_UNLIKELY(job == nullptr)) {
        return nullptr;
    }
    job->job_kind = CDU_JOB_DIR;
    job->has_dev_ino = has_dev_ino;
    job->has_expected_entries = has_expected_entries;
    job->follow_self = follow_self;
    job->deferred_own_count = deferred_own_count;
    job->depth = depth;
    job->path_len = plen;
    job->child_name_off = child_off;
    job->rel_offset = rel_offset;
    job->anc_count = anc_count;
    job->expected_entries = expected_entries;
    job->dir_id = dir_id;
    job->acc_dir_id = acc_dir_id;
    job->parent_dir_id = parent_dir_id;
    job->root_dev = root_dev;
    job->dir_dev = dev;
    job->dir_ino = ino;
    job->own_disk_bytes = own_disk_bytes;
    job->own_mtime = own_mtime;
    job->parent_pin = parent_pin;

    if (anc_count > 0 && anc != nullptr) {
        memcpy(job_anc_ptr(job), anc, anc_bytes);
    }
    char *p = job_path_ptr(job);
    if (prefix_len > 0) {
        memcpy(p, prefix, prefix_len);
        p += prefix_len;
        if (need_sep) {
            *p++ = '/';
        }
    }
    if (child_len > 0) {
        memcpy(p, child, child_len);
        p += child_len;
    }
    *p = '\0';
    return job;
}

// -----------------------------------------------------------------------------
// Shared-blocks physical extent deduplication (macOS F_LOG2PHYS_EXT / Linux FIEMAP)
// -----------------------------------------------------------------------------

CDU_COLD static uint64_t dedup_file_shared_blocks(cdu_scan_ctx_t *ctx, int dirfd, const char *name,
                                                  bool follow, const cdu_entry_info_t *info) {
    if (info->kind != CDU_NODE_FILE || info->disk_bytes == 0 || !ctx->ext_tab.initialized) {
        return info->disk_bytes;
    }
#if defined(__APPLE__) && defined(F_LOG2PHYS_EXT)
#if defined(SF_DATALESS)
    if ((info->bsd_flags & SF_DATALESS) != 0) {
        return info->disk_bytes;
    }
#endif
    int oflags = O_RDONLY | O_CLOEXEC | (follow ? 0 : O_NOFOLLOW);
    int fd = openat(dirfd, name, oflags);
    if (fd < 0) {
        return info->disk_bytes;
    }

    uint64_t file_len =
        info->disk_bytes > info->apparent_bytes ? info->disk_bytes : info->apparent_bytes;
    if (file_len > (uint64_t)INT64_MAX) {
        file_len = (uint64_t)INT64_MAX;
    }
    off_t off = 0;
    uint64_t total_ext = 0;
    uint64_t unique_ext = 0;
    bool got_any = false;

    for (uint32_t iter = 0; iter < 4096u && (uint64_t)off < file_len; ++iter) {
        struct log2phys l2p;
        memset(&l2p, 0, sizeof(l2p));
        l2p.l2p_contigbytes = (off_t)(file_len - (uint64_t)off);
        l2p.l2p_devoffset = off;
        if (fcntl(fd, F_LOG2PHYS_EXT, &l2p) != 0) {
            if (!got_any) {
                close(fd);
                return info->disk_bytes;
            }
            break;
        }
        if (l2p.l2p_contigbytes <= 0) {
            break;
        }
        uint64_t clen = (uint64_t)l2p.l2p_contigbytes;
        if (l2p.l2p_devoffset >= 0) {
            got_any = true;
            total_ext = cdu_add_sat(total_ext, clen);
            if (!cdu_ext_table_take(&ctx->ext_tab, info->dev, (uint64_t)l2p.l2p_devoffset, clen,
                                    info->ino)) {
                unique_ext = cdu_add_sat(unique_ext, clen);
            }
        }
        if ((uint64_t)off >= file_len - clen) {
            break;
        }
        off += (off_t)clen;
    }
    close(fd);

    if (!got_any || unique_ext == total_ext) {
        return info->disk_bytes;
    }
    if (unique_ext == 0) {
        return 0ULL;
    }
    uint64_t rounded = (unique_ext + 4095ULL) & ~4095ULL;
    return rounded < info->disk_bytes ? rounded : info->disk_bytes;
#elif defined(__linux__) && CDU_HAVE_FIEMAP
    int oflags = O_RDONLY | O_CLOEXEC | (follow ? 0 : O_NOFOLLOW);
    int fd = openat(dirfd, name, oflags);
    if (fd < 0) {
        return info->disk_bytes;
    }

    constexpr uint32_t BATCH = 64u;
    struct {
        struct fiemap fm;
        struct fiemap_extent exts[BATCH];
    } req;

    uint64_t start = 0;
    uint64_t total_ext = 0;
    uint64_t unique_ext = 0;
    bool got_any = false;
    bool done = false;

    for (uint32_t iter = 0; iter < 64u && !done; ++iter) {
        memset(&req.fm, 0, sizeof(req.fm));
        req.fm.fm_start = start;
        req.fm.fm_length = ~0ULL;
        req.fm.fm_flags = 0;
        req.fm.fm_extent_count = BATCH;
        if (ioctl(fd, FS_IOC_FIEMAP, &req.fm) != 0) {
            if (!got_any) {
                close(fd);
                return info->disk_bytes;
            }
            break;
        }
        if (req.fm.fm_mapped_extents == 0) {
            break;
        }
        for (uint32_t i = 0; i < req.fm.fm_mapped_extents; ++i) {
            const struct fiemap_extent *e = &req.exts[i];
            if (e->fe_length > 0) {
                got_any = true;
                total_ext = cdu_add_sat(total_ext, (uint64_t)e->fe_length);
                bool unmapped = (e->fe_flags & (FIEMAP_EXTENT_UNKNOWN | FIEMAP_EXTENT_DATA_INLINE |
                                                FIEMAP_EXTENT_NOT_ALIGNED)) != 0;
                if (unmapped ||
                    !cdu_ext_table_take(&ctx->ext_tab, info->dev, (uint64_t)e->fe_physical,
                                        (uint64_t)e->fe_length, info->ino)) {
                    unique_ext = cdu_add_sat(unique_ext, (uint64_t)e->fe_length);
                }
            }
            if ((e->fe_flags & FIEMAP_EXTENT_LAST) != 0) {
                done = true;
                break;
            }
            uint64_t next = (uint64_t)e->fe_logical + (uint64_t)e->fe_length;
            if (next <= start) {
                done = true;
                break;
            }
            start = next;
        }
    }
    close(fd);

    if (!got_any || unique_ext == total_ext) {
        return info->disk_bytes;
    }
    if (unique_ext == 0) {
        return 0ULL;
    }
    uint64_t rounded = (unique_ext + 511ULL) & ~511ULL;
    return rounded < info->disk_bytes ? rounded : info->disk_bytes;
#else
    (void)dirfd;
    (void)name;
    (void)follow;
    return info->disk_bytes;
#endif
}

// -----------------------------------------------------------------------------
// Unified entry handler (called from macOS getattrlistbulk, Linux getdents64, POSIX)
// -----------------------------------------------------------------------------

static void handle_entry(cdu_scan_ctx_t *ctx, cdu_worker_t *w, int dirfd, const char *dir_path,
                         uint32_t dir_path_len, uint32_t rel_offset, uint32_t child_depth,
                         uint32_t cur_dir_id, uint32_t cur_acc_dir_id, uint64_t root_dev,
                         uint64_t cur_dev, const cdu_dev_ino_t *anc, uint32_t anc_count,
                         const char *name, uint32_t nlen, const cdu_entry_info_t *info,
                         bool use_fanout_subs) {
    const cdu_config_t *cfg = ctx->cfg;
    bool is_dir = (info->kind == CDU_NODE_DIR);

    // 1. Stat error handling
    if (CDU_UNLIKELY(info->stat_err)) {
        w->acc_errors++;
        w->prog_errors++;
        emit_child_error(ctx, "access", dir_path, dir_path_len, name, nlen, info->err_no);
        if (!ctx->is_sum_fast && !ctx->stream_summary) {
            worker_record_node(w, cur_dir_id, CDU_NO_NODE, child_depth, name, nlen, 0, 0, cur_dev,
                               0, 0, info->kind, CDU_NF_ERROR, (uint16_t)info->err_no);
        }
        worker_maybe_flush_progress(ctx, w);
        return;
    }

    // 2. -E / --exclude GLOB check (basename + relative path)
    if (CDU_UNLIKELY(ctx->excl.count > 0)) {
        const char *rel_dir = (dir_path_len > rel_offset) ? (dir_path + rel_offset) : "";
        size_t rel_dir_len = (dir_path_len > rel_offset) ? (size_t)(dir_path_len - rel_offset) : 0u;
        while (rel_dir_len > 0 && rel_dir[0] == '/') {
            rel_dir++;
            rel_dir_len--;
        }
        if (excl_set_matches(&ctx->excl, name, nlen, rel_dir, rel_dir_len, is_dir, &w->excl_scratch,
                             &w->excl_scratch_cap)) {
            return;
        }
    }

    // 3. -x / --one-file-system & macOS firmlink check (--exclude-firmlinks)
#if defined(__APPLE__) && defined(SF_FIRMLINK)
    if (CDU_UNLIKELY((cfg->one_fs || cfg->exclude_firmlinks) &&
                     (info->bsd_flags & SF_FIRMLINK) != 0)) {
        return;
    }
#endif
    if (CDU_UNLIKELY(cfg->one_fs && info->has_dev_ino && info->dev != root_dev)) {
        return;
    }

    // 4. --exclude-kernfs check (directories only)
    if (CDU_UNLIKELY(cfg->exclude_kernfs && is_dir)) {
        if (is_kernfs_child_of_root(dir_path, dir_path_len, name, nlen)) {
            return;
        }
        if (ctx->has_kern_dev && info->has_dev_ino && info->dev == ctx->kern_dev) {
            return;
        }
#if defined(__linux__)
        if (info->has_dev_ino && info->dev != cur_dev) {
            int probe_fd = open_dir_fast(ctx, dirfd, name, !info->via_symlink);
            if (probe_fd >= 0) {
                bool is_k = fd_is_linux_kernfs(probe_fd);
                close(probe_fd);
                if (is_k) {
                    return;
                }
            }
        }
#else
        (void)dirfd;
        (void)cur_dev;
#endif
    }

    // 5. Directory entry handling
    if (is_dir) {
        // Bind-mount / -L symlink ancestor cycle guard
        if (info->has_dev_ino && anc_has(anc, anc_count, info->dev, info->ino)) {
            return;
        }

        // Cross-operand / -L directory deduplication (when !count_links)
        if (CDU_UNLIKELY(ctx->dedup_dirs) && info->has_dev_ino && info->ino != 0) {
            if (cdu_ino_table_take(&ctx->ino_tab, info->dev, info->ino)) {
                return;
            }
        }

        // Empty-directory descent skip (APFS ATTR_DIR_ENTRYCOUNT == 0, readable, non-mountpoint):
        // Count the directory immediately WITHOUT calling openat/getattrlistbulk/close!
        bool can_skip_empty = info->has_entry_count && info->entry_count == 0u &&
                              info->dir_readable_hint && !info->is_mountpoint;
#if defined(__APPLE__) && defined(SF_FIRMLINK)
        if ((info->bsd_flags & SF_FIRMLINK) != 0) {
            can_skip_empty = false;
        }
#endif
        if (can_skip_empty || child_depth >= CDU_MAX_DEPTH_HARD) {
            if (ctx->stream_summary && child_depth > ctx->keep_depth) {
                w->cur_acc_disk = cdu_add_sat(w->cur_acc_disk, info->disk_bytes);
                w->cur_acc_dirs++;
                w->cur_acc_inodes++;
                if (ctx->want_mtime) {
                    worker_cur_acc_mtime(w, info->mtime);
                }
                return;
            }
            w->acc_disk_bytes = cdu_add_sat(w->acc_disk_bytes, info->disk_bytes);
            w->acc_dirs++;
            w->acc_inodes++;
            if (ctx->want_mtime) {
                worker_update_mtime(w, info->mtime);
            }
            w->prog_disk += info->disk_bytes;
            w->prog_dirs++;
            if (!ctx->is_sum_fast) {
                if (ctx->stream_summary) {
                    worker_record_sum_dir(w, CDU_NO_NODE, cur_dir_id, child_depth, name, nlen,
                                          info->disk_bytes, 0, 0, 0, 0, info->mtime,
                                          ctx->want_mtime, CDU_NF_NONE, 0);
                } else {
                    worker_record_node(w, cur_dir_id, CDU_NO_NODE, child_depth, name, nlen,
                                       info->disk_bytes, 0, info->dev, info->ino, info->mtime,
                                       CDU_NODE_DIR, CDU_NF_NONE, 0);
                }
            }
            worker_maybe_flush_progress(ctx, w);
            return;
        }

        // Non-empty directory to descend into
        bool defer_own = cfg->exclude_caches;
        bool collapsed_sub = ctx->stream_summary && (child_depth > ctx->keep_depth);
        if (!defer_own) {
            if (collapsed_sub) {
                w->cur_acc_disk = cdu_add_sat(w->cur_acc_disk, info->disk_bytes);
                w->cur_acc_dirs++;
                w->cur_acc_inodes++;
                if (ctx->want_mtime) {
                    worker_cur_acc_mtime(w, info->mtime);
                }
            } else {
                w->acc_disk_bytes = cdu_add_sat(w->acc_disk_bytes, info->disk_bytes);
                w->acc_dirs++;
                w->acc_inodes++;
                if (ctx->want_mtime) {
                    worker_update_mtime(w, info->mtime);
                }
                w->prog_disk += info->disk_bytes;
                w->prog_dirs++;
            }
        }

        uint32_t child_dir_id = CDU_NO_NODE;
        uint32_t child_acc_dir_id = cur_acc_dir_id;
        if (!ctx->is_sum_fast && !collapsed_sub) {
            child_dir_id = atomic_fetch_add_explicit(&ctx->next_dir_id, 1u, memory_order_relaxed);
            child_acc_dir_id = child_dir_id;
            // In stream_summary mode, non-empty dirs are emitted ONCE as compact cdu_sum_dir_t
            // when process_job finishes scanning them (eliminating duplicate local_node + acc!).
            if (!ctx->stream_summary) {
                worker_record_node(w, cur_dir_id, child_dir_id, child_depth, name, nlen,
                                   info->disk_bytes, 0, info->dev, info->ino, info->mtime,
                                   CDU_NODE_DIR, CDU_NF_NONE, 0);
            }
        }

        bool follow_child = (cfg->symlink_mode == CDU_SYMLINK_ALL) && info->via_symlink;
#if defined(__linux__)
        if (use_fanout_subs) {
            (void)push_sub_into(&w->fan_subs, &w->fan_num_subs, &w->fan_subs_cap, &w->fan_sub_names,
                                &w->fan_sub_names_len, &w->fan_sub_names_cap, name, nlen,
                                info->has_dev_ino, info->dev, info->ino, info->has_entry_count,
                                info->entry_count, follow_child, defer_own, info->disk_bytes,
                                info->mtime, child_dir_id, child_acc_dir_id);
        } else
#else
        (void)use_fanout_subs;
#endif
        {
            (void)push_sub_into(&w->subs, &w->num_subs, &w->subs_cap, &w->sub_names,
                                &w->sub_names_len, &w->sub_names_cap, name, nlen, info->has_dev_ino,
                                info->dev, info->ino, info->has_entry_count, info->entry_count,
                                follow_child, defer_own, info->disk_bytes, info->mtime,
                                child_dir_id, child_acc_dir_id);
        }
        worker_maybe_flush_progress(ctx, w);
        return;
    }

    // 6. Non-directory entry (file / symlink / other)
    // CRITICAL FAST PATH: 99.9% of regular files have nlink == 1 and NEVER touch any shared table!
    bool is_hl_candidate = !cfg->count_links && info->ino != 0 &&
                           (info->nlink > 1u || ctx->dedup_all_files);
    uint64_t eff_disk_bytes = info->disk_bytes;

    if (ctx->is_sum_fast) {
        bool dup = false;
        if (CDU_UNLIKELY(is_hl_candidate)) {
            dup = cdu_ino_table_take(&ctx->ino_tab, info->dev, info->ino);
        } else if (!cfg->count_links) {
            if (CDU_UNLIKELY(ctx->prior_file_ops_len > 0) &&
                prior_file_ops_has(ctx, info->dev, info->ino)) {
                dup = true;
            } else if (CDU_UNLIKELY(ctx->watched_file_ops_len > 0) &&
                       watched_file_ops_has(ctx, info->dev, info->ino)) {
                dup = cdu_ino_table_take(&ctx->ino_tab, info->dev, info->ino);
            }
        }
        w->acc_files++;
        if (ctx->want_mtime) {
            worker_update_mtime(w, info->mtime);
        }
        if (CDU_LIKELY(!dup)) {
            if (CDU_UNLIKELY(cfg->shared_blocks) && info->kind == CDU_NODE_FILE &&
                eff_disk_bytes > 0) {
                bool follow_f = (cfg->symlink_mode == CDU_SYMLINK_ALL) && info->via_symlink;
                eff_disk_bytes = dedup_file_shared_blocks(ctx, dirfd, name, follow_f, info);
            }
            w->acc_disk_bytes = cdu_add_sat(w->acc_disk_bytes, eff_disk_bytes);
            w->acc_apparent_bytes = cdu_add_sat(w->acc_apparent_bytes, info->apparent_bytes);
            w->acc_inodes++;
        }
        return;
    }

    if (CDU_UNLIKELY(cfg->shared_blocks) && info->kind == CDU_NODE_FILE && eff_disk_bytes > 0) {
        bool follow_f = (cfg->symlink_mode == CDU_SYMLINK_ALL) && info->via_symlink;
        eff_disk_bytes = dedup_file_shared_blocks(ctx, dirfd, name, follow_f, info);
    }

    // Stream-summary fast path: ZERO file nodes allocated for 99.9% nlink==1 files!
    if (ctx->stream_summary) {
        if (CDU_UNLIKELY(is_hl_candidate)) {
            // Keep rare hardlinks (<0.1% of files) as normal nodes for exact LCA dedup!
            uint8_t hflags = CDU_NF_HARDLINK;
            if (cur_dir_id == CDU_NO_NODE) {
                hflags |= CDU_NF_COLLAPSED_HL;
            }
            worker_record_node(w, cur_acc_dir_id, CDU_NO_NODE, child_depth, name, nlen,
                               eff_disk_bytes, info->apparent_bytes, info->dev, info->ino,
                               info->mtime, info->kind, hflags, 0);
            return;
        }

        w->cur_acc_disk = cdu_add_sat(w->cur_acc_disk, eff_disk_bytes);
        w->cur_acc_app = cdu_add_sat(w->cur_acc_app, info->apparent_bytes);
        w->cur_acc_files++;
        w->cur_acc_inodes++;
        if (ctx->want_mtime) {
            worker_cur_acc_mtime(w, info->mtime);
        }

        uint64_t sz = cfg->apparent ? info->apparent_bytes : eff_disk_bytes;
        if (CDU_UNLIKELY(ctx->summary_collect_ext)) {
            char extbuf[256];
            size_t elen = cdu_extract_ext_lower(name, nlen, false, extbuf, sizeof(extbuf));
            wext_tab_add_n(&w->ext_tab, extbuf, elen, sz, 1ULL);
        }

        if ((ctx->summary_keep_files || ctx->summary_count_file_rows) &&
            scan_depth_passes(cfg, child_depth) && scan_size_passes(cfg, sz)) {
            w->acc_file_rows++;
            if (ctx->summary_keep_files) {
                cdu_top_list_t *list = (ctx->summary_split_syms && info->kind == CDU_NODE_SYMLINK)
                                           ? &w->top_syms
                                           : &w->top_files;
                top_list_consider(list, ctx->summary_top_k, cfg->apparent, cur_acc_dir_id,
                                  child_depth, eff_disk_bytes, info->apparent_bytes, info->dev,
                                  info->ino, info->mtime, info->kind, name, nlen, dir_path,
                                  dir_path_len, rel_offset);
            }
        }
        return;
    }

    // Forest mode: record node cleanly into worker's thread-local buffer (zero locks!)
    uint8_t nflags = CDU_NF_NONE;
    if (CDU_UNLIKELY(is_hl_candidate)) {
        nflags |= CDU_NF_HARDLINK;
    } else if (!cfg->count_links) {
        if (CDU_UNLIKELY(ctx->prior_file_ops_len > 0) &&
            prior_file_ops_has(ctx, info->dev, info->ino)) {
            nflags |= CDU_NF_HARDLINK;
        } else if (CDU_UNLIKELY(ctx->watched_file_ops_len > 0) &&
                   watched_file_ops_has(ctx, info->dev, info->ino)) {
            (void)cdu_ino_table_take(&ctx->ino_tab, info->dev, info->ino);
            nflags |= CDU_NF_HARDLINK;
        }
    }
    w->prog_disk += eff_disk_bytes;
    w->prog_app += info->apparent_bytes;
    w->prog_files++;
    worker_record_node(w, cur_dir_id, CDU_NO_NODE, child_depth, name, nlen, eff_disk_bytes,
                       info->apparent_bytes, info->dev, info->ino, info->mtime, info->kind, nflags,
                       0);
    worker_maybe_flush_progress(ctx, w);
}

// -----------------------------------------------------------------------------
// Platform directory readers
// -----------------------------------------------------------------------------

#if defined(__APPLE__)

static size_t parse_darwin_bulk_chunk(cdu_scan_ctx_t *ctx, cdu_worker_t *w, int dirfd,
                                      const char *buf, size_t buf_cap, int count, bool prescan_only,
                                      bool *found_cachedir_tag, const char *dir_path,
                                      uint32_t dir_path_len, uint32_t rel_offset,
                                      uint32_t child_depth, uint32_t cur_dir_id,
                                      uint32_t cur_acc_dir_id, uint64_t root_dev, uint64_t cur_dev,
                                      const cdu_dev_ino_t *anc, uint32_t anc_count) {
    const char *buf_end = buf + buf_cap;
    const char *entry = buf;
    const bool follow_all = (ctx->cfg->symlink_mode == CDU_SYMLINK_ALL);
    const bool want_mtime = ctx->want_mtime;

    for (int i = 0; i < count; ++i) {
        if (CDU_UNLIKELY(entry + sizeof(uint32_t) > buf_end)) {
            break;
        }
        uint32_t entry_len = 0;
        memcpy(&entry_len, entry, sizeof(entry_len));
        if (CDU_UNLIKELY(entry_len < sizeof(uint32_t) + sizeof(attribute_set_t) ||
                         entry + entry_len > buf_end)) {
            break;
        }
        const char *next_entry = entry + entry_len;
        const char *field = entry + sizeof(uint32_t);

        attribute_set_t ret;
        memcpy(&ret, field, sizeof(ret));
        field += sizeof(ret);

        // ATTR_CMN_ERROR immediately follows ATTR_CMN_RETURNED_ATTRS
        uint32_t err_val = 0;
        if (CDU_UNLIKELY((ret.commonattr & ATTR_CMN_ERROR) != 0)) {
            if (field + sizeof(err_val) > next_entry) {
                entry = next_entry;
                continue;
            }
            memcpy(&err_val, field, sizeof(err_val));
            field += sizeof(err_val);
        }

        // ATTR_CMN_NAME
        const char *name = nullptr;
        uint32_t nlen = 0;
        if (CDU_LIKELY((ret.commonattr & ATTR_CMN_NAME) != 0)) {
            if (field + sizeof(attrreference_t) > next_entry) {
                entry = next_entry;
                continue;
            }
            attrreference_t ref;
            memcpy(&ref, field, sizeof(ref));
            if (ref.attr_dataoffset >= 0) {
                const char *np = field + ref.attr_dataoffset;
                if (np >= entry && np + ref.attr_length <= next_entry) {
                    name = np;
                    nlen = ref.attr_length;
                    while (nlen > 0 && name[nlen - 1] == '\0') {
                        nlen--;
                    }
                }
            }
            field += sizeof(ref);
        }

        if (CDU_UNLIKELY(name == nullptr || nlen == 0 || is_dot_or_dotdot(name, nlen))) {
            entry = next_entry;
            continue;
        }

        if (prescan_only) {
            if (nlen == 12u && memcmp(name, "CACHEDIR.TAG", 12u) == 0) {
                *found_cachedir_tag = true;
            }
            entry = next_entry;
            continue;
        }

        if (CDU_UNLIKELY(scan_cancelled(ctx))) {
            break;
        }

        // Decode remaining commonattr fields in exact ascending bit order
        fsobj_type_t vt = VNON;
        bool has_objtype = false;
        if (CDU_LIKELY((ret.commonattr & ATTR_CMN_OBJTYPE) != 0) &&
            field + sizeof(vt) <= next_entry) {
            memcpy(&vt, field, sizeof(vt));
            field += sizeof(vt);
            has_objtype = (vt != VNON);
        }

        int64_t mtime_sec = 0;
        bool has_mtime = false;
        if ((ret.commonattr & ATTR_CMN_MODTIME) != 0 &&
            field + sizeof(struct timespec) <= next_entry) {
            struct timespec ts;
            memcpy(&ts, field, sizeof(ts));
            field += sizeof(ts);
            mtime_sec = (int64_t)ts.tv_sec;
            has_mtime = true;
        }

        uint32_t access_mask = 0;
        bool has_access = false;
        if ((ret.commonattr & ATTR_CMN_ACCESSMASK) != 0 &&
            field + sizeof(access_mask) <= next_entry) {
            memcpy(&access_mask, field, sizeof(access_mask));
            field += sizeof(access_mask);
            has_access = true;
        }

        uint32_t bsd_flags = 0;
        if ((ret.commonattr & ATTR_CMN_FLAGS) != 0 && field + sizeof(bsd_flags) <= next_entry) {
            memcpy(&bsd_flags, field, sizeof(bsd_flags));
            field += sizeof(bsd_flags);
        }

        uint64_t file_id = 0;
        bool has_fileid = false;
        if (CDU_LIKELY((ret.commonattr & ATTR_CMN_FILEID) != 0) &&
            field + sizeof(file_id) <= next_entry) {
            memcpy(&file_id, field, sizeof(file_id));
            field += sizeof(file_id);
            has_fileid = true;
        }

        // Decode dirattr fields in ascending bit order
        uint32_t dir_entrycount = 0;
        bool has_entrycount = false;
        if ((ret.dirattr & ATTR_DIR_ENTRYCOUNT) != 0 &&
            field + sizeof(dir_entrycount) <= next_entry) {
            memcpy(&dir_entrycount, field, sizeof(dir_entrycount));
            field += sizeof(dir_entrycount);
            has_entrycount = true;
        }
        uint32_t mount_status = 0;
        if ((ret.dirattr & ATTR_DIR_MOUNTSTATUS) != 0 &&
            field + sizeof(mount_status) <= next_entry) {
            memcpy(&mount_status, field, sizeof(mount_status));
            field += sizeof(mount_status);
        }
        off_t dir_alloc = 0;
        bool has_dir_alloc = false;
        if ((ret.dirattr & ATTR_DIR_ALLOCSIZE) != 0 && field + sizeof(dir_alloc) <= next_entry) {
            memcpy(&dir_alloc, field, sizeof(dir_alloc));
            field += sizeof(dir_alloc);
            has_dir_alloc = true;
        }

        // Decode fileattr fields in ascending bit order
        uint32_t file_nlink = 1;
        bool has_file_nlink = false;
        if ((ret.fileattr & ATTR_FILE_LINKCOUNT) != 0 && field + sizeof(file_nlink) <= next_entry) {
            memcpy(&file_nlink, field, sizeof(file_nlink));
            field += sizeof(file_nlink);
            has_file_nlink = true;
        }
        off_t file_alloc = 0;
        bool has_file_alloc = false;
        if ((ret.fileattr & ATTR_FILE_ALLOCSIZE) != 0 && field + sizeof(file_alloc) <= next_entry) {
            memcpy(&file_alloc, field, sizeof(file_alloc));
            field += sizeof(file_alloc);
            has_file_alloc = true;
        }
        off_t file_datalen = 0;
        bool has_file_datalen = false;
        if ((ret.fileattr & ATTR_FILE_DATALENGTH) != 0 &&
            field + sizeof(file_datalen) <= next_entry) {
            memcpy(&file_datalen, field, sizeof(file_datalen));
            field += sizeof(file_datalen);
            has_file_datalen = true;
        }

        bool is_firmlink = false;
#if defined(SF_FIRMLINK)
        is_firmlink = ((bsd_flags & SF_FIRMLINK) != 0);
#endif
        bool is_mnt = (mount_status != 0);

        // Determine if we need fstatat fallback:
        // - per-entry error, missing type/inode/mtime
        // - -L symlink dereference on a symlink
        // - mountpoint or firmlink dir (getattrlistbulk returns underlying attrs, not target!)
        // - missing requested size/nlink attrs or special file types (FIFO/socket/dev)
        bool need_fallback =
            (err_val != 0) || !has_objtype || !has_fileid || (want_mtime && !has_mtime);
        if (!need_fallback) {
            if (vt == VDIR) {
                if (is_mnt || is_firmlink || (ctx->bulk_want_dir_alloc && !has_dir_alloc)) {
                    need_fallback = true;
                }
            } else if (vt == VREG) {
                if ((ctx->bulk_want_disk && !has_file_alloc) ||
                    (ctx->bulk_want_app && !has_file_datalen) ||
                    (ctx->bulk_want_nlink && !has_file_nlink)) {
                    need_fallback = true;
                }
            } else if (vt == VLNK) {
                if (follow_all || (ctx->bulk_want_disk && !has_file_alloc) ||
                    (ctx->bulk_want_app && !has_file_datalen) ||
                    (ctx->bulk_want_nlink && !has_file_nlink)) {
                    need_fallback = true;
                }
            } else {
                // FIFO / socket / block / char device: fall back to fstatat
                need_fallback = true;
            }
        }

        cdu_entry_info_t info;
        if (CDU_UNLIKELY(need_fallback)) {
            // Note: name inside getattrlistbulk buffer is NUL-terminated by kernel
            stat_entry_at(ctx, dirfd, name, follow_all, &info);
            info.via_symlink = (vt == VLNK);
            info.is_mountpoint = is_mnt;
#if defined(SF_FIRMLINK)
            if (is_firmlink) {
                info.bsd_flags |= SF_FIRMLINK;
            }
#endif
            if (!has_objtype && info.stat_err) {
                info.kind = CDU_NODE_OTHER;
            } else if (has_objtype && info.stat_err) {
                info.kind = vtype_to_kind(vt);
            }
        } else {
            memset(&info, 0, sizeof(info));
            info.kind = vtype_to_kind(vt);
            info.dev = cur_dev;
            info.ino = file_id;
            info.has_dev_ino = true;
            info.mtime = want_mtime ? mtime_sec : 0;
            info.bsd_flags = bsd_flags;
            info.is_mountpoint = is_mnt;
            info.via_symlink = (vt == VLNK);
            if (vt == VDIR) {
                info.disk_bytes =
                    (has_dir_alloc && dir_alloc > 0) ? (uint64_t)dir_alloc : 0ULL;
                info.apparent_bytes = 0;
                info.nlink = 1u;
                info.has_entry_count = has_entrycount && !is_mnt && !is_firmlink;
                info.entry_count = dir_entrycount;
                info.dir_readable_hint = has_access && ((access_mask & 0500u) == 0500u);
            } else {
                info.disk_bytes =
                    (has_file_alloc && file_alloc > 0) ? (uint64_t)file_alloc : 0ULL;
                info.apparent_bytes =
                    (has_file_datalen && file_datalen > 0) ? (uint64_t)file_datalen : 0ULL;
                info.nlink = (has_file_nlink && file_nlink > 0) ? file_nlink : 1u;
            }
        }

        handle_entry(ctx, w, dirfd, dir_path, dir_path_len, rel_offset, child_depth, cur_dir_id,
                     cur_acc_dir_id, root_dev, cur_dev, anc, anc_count, name, nlen, &info, false);
        entry = next_entry;
    }
    return (size_t)(entry - buf);
}

static int darwin_bulk_call(int dirfd, struct attrlist *al, void *buf, size_t cap) {
    for (;;) {
        int r = getattrlistbulk(dirfd, al, buf, cap, 0);
        if (r < 0 && errno == EINTR) {
            continue;
        }
        return r;
    }
}

// Fallback reader using __getdirentries64 + fstatat (for rare non-bulk volumes like FUSE)
static bool read_dir_darwin_dirent_fallback(cdu_scan_ctx_t *ctx, cdu_worker_t *w, int dirfd,
                                            const char *dir_path, uint32_t dir_path_len,
                                            uint32_t rel_offset, uint32_t child_depth,
                                            uint32_t cur_dir_id, uint32_t cur_acc_dir_id,
                                            uint64_t root_dev, uint64_t cur_dev,
                                            const cdu_dev_ino_t *anc, uint32_t anc_count,
                                            bool check_cache_dir) {
    if (check_cache_dir && verify_cachedir_tag(dirfd)) {
        return false;
    }
    const bool follow_all = (ctx->cfg->symlink_mode == CDU_SYMLINK_ALL);
    off_t basep = 0;
    for (;;) {
        if (CDU_UNLIKELY(scan_cancelled(ctx))) {
            return true;
        }
        ssize_t n = __getdirentries64(dirfd, w->dir_buf, w->dir_buf_cap, &basep);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            w->acc_errors++;
            w->prog_errors++;
            emit_scan_error(ctx, "read directory", dir_path, errno);
            return true;
        }
        if (n == 0) {
            break;
        }
        size_t off = 0;
        while (off + offsetof(struct dirent, d_name) <= (size_t)n) {
            struct dirent de;
            memcpy(&de, w->dir_buf + off, offsetof(struct dirent, d_name));
            if (CDU_UNLIKELY(de.d_reclen == 0 || off + de.d_reclen > (size_t)n)) {
                break;
            }
            const char *en = w->dir_buf + off + offsetof(struct dirent, d_name);
            uint32_t elen = (uint32_t)de.d_namlen;
            if (de.d_ino != 0 && de.d_type != DT_WHT && !is_dot_or_dotdot(en, elen)) {
                cdu_entry_info_t info;
                stat_entry_at(ctx, dirfd, en, follow_all, &info);
                info.via_symlink = (de.d_type == DT_LNK);
                if (info.stat_err) {
                    info.kind = dtype_to_kind(de.d_type);
                }
                handle_entry(ctx, w, dirfd, dir_path, dir_path_len, rel_offset, child_depth,
                             cur_dir_id, cur_acc_dir_id, root_dev, cur_dev, anc, anc_count, en,
                             elen, &info, false);
            }
            off += de.d_reclen;
        }
    }
    return true;
}

// Returns false ONLY if this directory was discarded as a verified CACHEDIR.TAG directory.
static bool read_dir_darwin(cdu_scan_ctx_t *ctx, cdu_worker_t *w, int dirfd, const char *dir_path,
                            uint32_t dir_path_len, uint32_t rel_offset, uint32_t child_depth,
                            uint32_t cur_dir_id, uint32_t cur_acc_dir_id, uint64_t root_dev,
                            uint64_t cur_dev, const cdu_dev_ino_t *anc, uint32_t anc_count,
                            bool has_expected_entries, uint32_t expected_entries,
                            bool check_cache_dir) {
    struct attrlist al = ctx->attr_list;

    if (!check_cache_dir) {
        // Fast single-pass streaming mode: zero copies, zero prescan!
        uint64_t total_seen = 0;
        uint32_t chunks = 0;
        for (;;) {
            if (CDU_UNLIKELY(scan_cancelled(ctx))) {
                return true;
            }
            int ret = darwin_bulk_call(dirfd, &al, w->dir_buf, w->dir_buf_cap);
            if (ret < 0) {
                if (chunks == 0 && (errno == ENOTSUP || errno == EOPNOTSUPP || errno == EINVAL)) {
                    (void)lseek(dirfd, 0, SEEK_SET);
                    return read_dir_darwin_dirent_fallback(
                        ctx, w, dirfd, dir_path, dir_path_len, rel_offset, child_depth, cur_dir_id,
                        cur_acc_dir_id, root_dev, cur_dev, anc, anc_count, false);
                }
                w->acc_errors++;
                w->prog_errors++;
                emit_scan_error(ctx, "read directory", dir_path, errno);
                return true;
            }
            if (ret == 0) {
                return true;
            }
            (void)parse_darwin_bulk_chunk(ctx, w, dirfd, w->dir_buf, w->dir_buf_cap, ret, false,
                                          nullptr, dir_path, dir_path_len, rel_offset, child_depth,
                                          cur_dir_id, cur_acc_dir_id, root_dev, cur_dev, anc,
                                          anc_count);
            chunks++;
            if (CDU_UNLIKELY(chunks == 2u)) {
                maybe_promote_dir_buf(&w->dir_buf, &w->dir_buf_cap);
            }
            total_seen += (uint64_t)ret;
            if (has_expected_entries && total_seen >= (uint64_t)expected_entries) {
                return true;
            }
        }
    }

    // --exclude-caches mode: prescan directory chunks in memory for "CACHEDIR.TAG"
    // (ZERO speculative ENOENT syscalls on the 99.99% of directories without CACHEDIR.TAG!)
    bool found_tag = false;
    int c1 = darwin_bulk_call(dirfd, &al, w->dir_buf, w->dir_buf_cap);
    if (c1 < 0) {
        if (errno == ENOTSUP || errno == EOPNOTSUPP || errno == EINVAL) {
            (void)lseek(dirfd, 0, SEEK_SET);
            return read_dir_darwin_dirent_fallback(ctx, w, dirfd, dir_path, dir_path_len,
                                                   rel_offset, child_depth, cur_dir_id,
                                                   cur_acc_dir_id, root_dev, cur_dev, anc,
                                                   anc_count, true);
        }
        w->acc_errors++;
        w->prog_errors++;
        emit_scan_error(ctx, "read directory", dir_path, errno);
        return true;
    }
    if (c1 == 0) {
        return true;
    }

    size_t b1 = parse_darwin_bulk_chunk(ctx, w, dirfd, w->dir_buf, w->dir_buf_cap, c1, true,
                                        &found_tag, nullptr, 0, 0, 0, 0, 0, 0, 0, nullptr, 0);
    if (CDU_UNLIKELY(found_tag) && verify_cachedir_tag(dirfd)) {
        return false;
    }

    const char *final_buf = w->dir_buf;
    size_t final_cap = b1;
    int total_count = c1;

    if (!(has_expected_entries && (uint32_t)c1 >= expected_entries)) {
        if (CDU_UNLIKELY(!ensure_dir_buf(&w->dir_buf2, &w->dir_buf2_cap))) {
            return true;
        }
        int c2 = darwin_bulk_call(dirfd, &al, w->dir_buf2, w->dir_buf2_cap);
        if (c2 < 0) {
            w->acc_errors++;
            w->prog_errors++;
            emit_scan_error(ctx, "read directory", dir_path, errno);
        } else if (c2 > 0) {
            size_t b2 =
                parse_darwin_bulk_chunk(ctx, w, dirfd, w->dir_buf2, w->dir_buf2_cap, c2, true,
                                        &found_tag, nullptr, 0, 0, 0, 0, 0, 0, 0, nullptr, 0);
            if (CDU_UNLIKELY(found_tag) && verify_cachedir_tag(dirfd)) {
                return false;
            }
            size_t used = b1 + b2;
            if (!ensure_buf(&w->big_dir_buf, &w->big_dir_cap, used)) {
                return true;
            }
            memcpy(w->big_dir_buf, w->dir_buf, b1);
            memcpy(w->big_dir_buf + b1, w->dir_buf2, b2);
            total_count = c1 + c2;

            while (!(has_expected_entries && (uint32_t)total_count >= expected_entries)) {
                int cn = darwin_bulk_call(dirfd, &al, w->dir_buf2, w->dir_buf2_cap);
                if (cn <= 0) {
                    if (cn < 0) {
                        w->acc_errors++;
                        w->prog_errors++;
                        emit_scan_error(ctx, "read directory", dir_path, errno);
                    }
                    break;
                }
                size_t bn =
                    parse_darwin_bulk_chunk(ctx, w, dirfd, w->dir_buf2, w->dir_buf2_cap, cn, true,
                                            &found_tag, nullptr, 0, 0, 0, 0, 0, 0, 0, nullptr, 0);
                if (CDU_UNLIKELY(found_tag) && verify_cachedir_tag(dirfd)) {
                    return false;
                }
                if (!ensure_buf(&w->big_dir_buf, &w->big_dir_cap, used + bn)) {
                    return true;
                }
                memcpy(w->big_dir_buf + used, w->dir_buf2, bn);
                used += bn;
                total_count += cn;
                maybe_promote_dir_buf(&w->dir_buf, &w->dir_buf_cap);
                maybe_promote_dir_buf(&w->dir_buf2, &w->dir_buf2_cap);
            }
            final_buf = w->big_dir_buf;
            final_cap = used;
        }
    }

    // Verified NOT a cache dir: commit deferred own dir count & process entries!
    (void)parse_darwin_bulk_chunk(ctx, w, dirfd, final_buf, final_cap, total_count, false, nullptr,
                                  dir_path, dir_path_len, rel_offset, child_depth, cur_dir_id,
                                  cur_acc_dir_id, root_dev, cur_dev, anc, anc_count);
    return true;
}

#elif defined(__linux__)

static void maybe_spawn_workers(cdu_scan_ctx_t *ctx, size_t pushed);
static void wake_workers(cdu_scan_ctx_t *ctx, size_t count);

static void linux_process_dirent_rec(cdu_scan_ctx_t *ctx, cdu_worker_t *w, int dirfd,
                                     const char *buf, uint32_t off, const char *dir_path,
                                     uint32_t dir_path_len, uint32_t rel_offset,
                                     uint32_t child_depth, uint32_t cur_dir_id,
                                     uint32_t cur_acc_dir_id, uint64_t root_dev, uint64_t cur_dev,
                                     const cdu_dev_ino_t *anc, uint32_t anc_count,
                                     bool use_fanout_subs) {
    struct cdu_linux_dirent64 de;
    memcpy(&de, buf + off, offsetof(struct cdu_linux_dirent64, d_name));
    const char *en = buf + off + offsetof(struct cdu_linux_dirent64, d_name);
    uint32_t elen = (uint32_t)strlen(en);
    if (CDU_UNLIKELY(elen == 0 || is_dot_or_dotdot(en, elen))) {
        return;
    }

    // Fast pre-stat exclude check when d_type is known
    if (CDU_UNLIKELY(ctx->excl.count > 0) && de.d_type != DT_UNKNOWN) {
        bool is_d = (de.d_type == DT_DIR);
        const char *rel_dir = (dir_path_len > rel_offset) ? (dir_path + rel_offset) : "";
        size_t rel_dir_len = (dir_path_len > rel_offset) ? (size_t)(dir_path_len - rel_offset) : 0u;
        while (rel_dir_len > 0 && rel_dir[0] == '/') {
            rel_dir++;
            rel_dir_len--;
        }
        if (excl_set_matches(&ctx->excl, en, elen, rel_dir, rel_dir_len, is_d, &w->excl_scratch,
                             &w->excl_scratch_cap)) {
            return;
        }
    }

    const bool follow_all = (ctx->cfg->symlink_mode == CDU_SYMLINK_ALL);
    cdu_entry_info_t info;
    stat_entry_at(ctx, dirfd, en, follow_all, &info);
    info.via_symlink = (de.d_type == DT_LNK);
    if (info.stat_err) {
        info.kind = dtype_to_kind(de.d_type);
    }

    handle_entry(ctx, w, dirfd, dir_path, dir_path_len, rel_offset, child_depth, cur_dir_id,
                 cur_acc_dir_id, root_dev, cur_dev, anc, anc_count, en, elen, &info,
                 use_fanout_subs);
}

static void linux_fanout_help(cdu_scan_ctx_t *ctx, cdu_worker_t *w, bool is_owner) {
    cdu_linux_fanout_t *f = &ctx->fanout;
    if (!is_owner && ctx->stream_summary) {
        worker_reset_cur_acc(w);
    }
    for (;;) {
        if (CDU_UNLIKELY(scan_cancelled(ctx))) {
            break;
        }
        size_t start =
            atomic_fetch_add_explicit(&f->next_rec, CDU_LINUX_FANOUT_BATCH, memory_order_relaxed);
        if (start >= f->n_recs) {
            break;
        }
        size_t end = start + CDU_LINUX_FANOUT_BATCH;
        if (end > f->n_recs) {
            end = f->n_recs;
        }
        for (size_t i = start; i < end; ++i) {
            linux_process_dirent_rec(ctx, w, f->dirfd, f->buf, f->rec_offs[i], f->dir_path,
                                     f->dir_path_len, f->rel_offset, f->child_depth, f->cur_dir_id,
                                     f->cur_acc_dir_id, f->root_dev, f->cur_dev, f->anc,
                                     f->anc_count, !is_owner);
        }
    }
    if (!is_owner && ctx->stream_summary) {
        worker_flush_cur_acc(w, f->cur_acc_dir_id);
    }
}

static bool linux_index_dirents(const char *buf, size_t filled, uint32_t **offs, size_t *len,
                                size_t *cap, bool check_cache, bool *found_tag) {
    size_t pos = 0;
    while (pos + offsetof(struct cdu_linux_dirent64, d_name) <= filled) {
        struct cdu_linux_dirent64 de;
        memcpy(&de, buf + pos, offsetof(struct cdu_linux_dirent64, d_name));
        if (CDU_UNLIKELY(de.d_reclen == 0 || pos + de.d_reclen > filled)) {
            break;
        }
        const char *en = buf + pos + offsetof(struct cdu_linux_dirent64, d_name);
        uint32_t elen = (uint32_t)strlen(en);
        if (elen > 0 && !is_dot_or_dotdot(en, elen)) {
            if (check_cache && elen == 12u && memcmp(en, "CACHEDIR.TAG", 12u) == 0) {
                *found_tag = true;
            }
            if (CDU_UNLIKELY(*len == *cap)) {
                size_t ncap = *cap ? *cap * 2u : 4096u;
                uint32_t *no = (uint32_t *)realloc(*offs, ncap * sizeof(uint32_t));
                if (CDU_UNLIKELY(no == nullptr)) {
                    return false;
                }
                *offs = no;
                *cap = ncap;
            }
            (*offs)[(*len)++] = (uint32_t)pos;
        }
        pos += de.d_reclen;
    }
    return true;
}

static void linux_run_fanout(cdu_scan_ctx_t *ctx, cdu_worker_t *w, int dirfd, const char *buf,
                             const uint32_t *rec_offs, size_t n_recs, const char *dir_path,
                             uint32_t dir_path_len, uint32_t rel_offset, uint32_t child_depth,
                             uint32_t cur_dir_id, uint32_t cur_acc_dir_id, uint64_t root_dev,
                             uint64_t cur_dev, const cdu_dev_ino_t *anc, uint32_t anc_count) {
    uint32_t helpers = ctx->max_threads > 8u ? 7u : (ctx->max_threads - 1u);
    if (helpers == 0u ||
        atomic_exchange_explicit(&ctx->fanout_busy, 1, memory_order_acq_rel) != 0) {
        for (size_t i = 0; i < n_recs; ++i) {
            if (CDU_UNLIKELY(scan_cancelled(ctx))) {
                break;
            }
            linux_process_dirent_rec(ctx, w, dirfd, buf, rec_offs[i], dir_path, dir_path_len,
                                     rel_offset, child_depth, cur_dir_id, cur_acc_dir_id, root_dev,
                                     cur_dev, anc, anc_count, false);
        }
        return;
    }

    cdu_linux_fanout_t *f = &ctx->fanout;
    f->dirfd = dirfd;
    f->buf = buf;
    f->rec_offs = rec_offs;
    f->n_recs = n_recs;
    f->dir_path = dir_path;
    f->dir_path_len = dir_path_len;
    f->rel_offset = rel_offset;
    f->child_depth = child_depth;
    f->cur_dir_id = cur_dir_id;
    f->cur_acc_dir_id = cur_acc_dir_id;
    f->root_dev = root_dev;
    f->cur_dev = cur_dev;
    f->anc = anc;
    f->anc_count = anc_count;
    atomic_store_explicit(&f->next_rec, 0, memory_order_relaxed);
    atomic_store_explicit(&f->pending_jobs, helpers, memory_order_release);

    uint32_t pushed = 0;
    atomic_fetch_add_explicit(&ctx->active_jobs, (int64_t)helpers, memory_order_relaxed);
    for (uint32_t h = 0; h < helpers; ++h) {
        cdu_dir_job_t *sj = (cdu_dir_job_t *)malloc(sizeof(cdu_dir_job_t));
        if (sj != nullptr) {
            memset(sj, 0, sizeof(*sj));
            sj->job_kind = CDU_JOB_STAT_SLICE;
            if (cdu_deque_push(&w->deque, sj)) {
                pushed++;
                continue;
            }
            free(sj);
        }
        atomic_fetch_sub_explicit(&f->pending_jobs, 1u, memory_order_acq_rel);
        atomic_fetch_sub_explicit(&ctx->active_jobs, 1, memory_order_relaxed);
    }
    if (pushed > 0) {
        if (atomic_load_explicit(&ctx->spawned_threads, memory_order_acquire) < ctx->max_threads) {
            maybe_spawn_workers(ctx, pushed);
        }
        wake_workers(ctx, pushed);
    }

    // Owner worker helps stat batches directly
    linux_fanout_help(ctx, w, true);

    // Drain any un-stolen slice jobs from our own deque and wait for active helpers
    while (atomic_load_explicit(&f->pending_jobs, memory_order_acquire) > 0) {
        cdu_dir_job_t *top = (cdu_dir_job_t *)cdu_deque_pop(&w->deque);
        if (top != nullptr) {
            if (top->job_kind == CDU_JOB_STAT_SLICE) {
                free(top);
                atomic_fetch_sub_explicit(&f->pending_jobs, 1u, memory_order_acq_rel);
                atomic_fetch_sub_explicit(&ctx->active_jobs, 1, memory_order_relaxed);
                continue;
            }
            // Non-slice job (should not be above slice jobs): push back and yield
            (void)cdu_deque_push(&w->deque, top);
        }
        cpu_relax();
    }

    // Harvest any subdirs discovered by helper workers
    uint32_t spawned = atomic_load_explicit(&ctx->spawned_threads, memory_order_acquire);
    for (uint32_t wi = 0; wi < spawned; ++wi) {
        if (wi == w->id) {
            continue;
        }
        cdu_worker_t *hw = &ctx->workers[wi];
        for (size_t si = 0; si < hw->fan_num_subs; ++si) {
            const cdu_sub_entry_t *se = &hw->fan_subs[si];
            (void)push_sub_into(&w->subs, &w->num_subs, &w->subs_cap, &w->sub_names,
                                &w->sub_names_len, &w->sub_names_cap,
                                hw->fan_sub_names + se->name_off, se->name_len, se->has_dev_ino,
                                se->dev, se->ino, se->has_expected_entries, se->expected_entries,
                                se->follow_self, se->deferred_own_count, se->own_disk_bytes,
                                se->own_mtime, se->dir_id, se->acc_dir_id);
        }
        hw->fan_num_subs = 0;
        hw->fan_sub_names_len = 0;
    }

    atomic_store_explicit(&ctx->fanout_busy, 0, memory_order_release);
}

static bool read_dir_linux(cdu_scan_ctx_t *ctx, cdu_worker_t *w, int dirfd, const char *dir_path,
                           uint32_t dir_path_len, uint32_t rel_offset, uint32_t child_depth,
                           uint32_t cur_dir_id, uint32_t cur_acc_dir_id, uint64_t root_dev,
                           uint64_t cur_dev, const cdu_dev_ino_t *anc, uint32_t anc_count,
                           bool check_cache_dir) {
    // Use 128 KiB buffer for getdents64
    maybe_promote_dir_buf(&w->dir_buf, &w->dir_buf_cap);

    if (check_cache_dir) {
        // Prescan all chunks for CACHEDIR.TAG before committing any entry
        size_t used = 0;
        bool found_tag = false;
        size_t n_recs = 0;
        for (;;) {
            long n = syscall(SYS_getdents64, dirfd, w->dir_buf, w->dir_buf_cap);
            if (n < 0) {
                if (errno == EINTR) {
                    continue;
                }
                w->acc_errors++;
                w->prog_errors++;
                emit_scan_error(ctx, "read directory", dir_path, errno);
                return true;
            }
            if (n == 0) {
                break;
            }
            if (!ensure_buf(&w->big_dir_buf, &w->big_dir_cap, used + (size_t)n)) {
                return true;
            }
            memcpy(w->big_dir_buf + used, w->dir_buf, (size_t)n);
            size_t base = used;
            used += (size_t)n;
            size_t prev_recs = n_recs;
            if (!linux_index_dirents(w->big_dir_buf + base, (size_t)n, &w->rec_offs, &n_recs,
                                     &w->rec_offs_cap, true, &found_tag)) {
                return true;
            }
            for (size_t k = prev_recs; k < n_recs; ++k) {
                w->rec_offs[k] += (uint32_t)base;
            }
            if (CDU_UNLIKELY(found_tag) && verify_cachedir_tag(dirfd)) {
                return false;
            }
        }
        if (n_recs >= CDU_LINUX_FANOUT_THRESHOLD && ctx->max_threads > 1u &&
            ctx->cfg->symlink_mode != CDU_SYMLINK_ALL) {
            linux_run_fanout(ctx, w, dirfd, w->big_dir_buf, w->rec_offs, n_recs, dir_path,
                             dir_path_len, rel_offset, child_depth, cur_dir_id, cur_acc_dir_id,
                             root_dev, cur_dev, anc, anc_count);
        } else {
            for (size_t i = 0; i < n_recs; ++i) {
                if (CDU_UNLIKELY(scan_cancelled(ctx))) {
                    break;
                }
                linux_process_dirent_rec(ctx, w, dirfd, w->big_dir_buf, w->rec_offs[i], dir_path,
                                         dir_path_len, rel_offset, child_depth, cur_dir_id,
                                         cur_acc_dir_id, root_dev, cur_dev, anc, anc_count, false);
            }
        }
        return true;
    }

    // Fast streaming path (+ intra-directory parallel stat fan-out when >= 2,048 entries!)
    for (;;) {
        if (CDU_UNLIKELY(scan_cancelled(ctx))) {
            return true;
        }
        long n = syscall(SYS_getdents64, dirfd, w->dir_buf, w->dir_buf_cap);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            w->acc_errors++;
            w->prog_errors++;
            emit_scan_error(ctx, "read directory", dir_path, errno);
            return true;
        }
        if (n == 0) {
            return true;
        }

        size_t n_recs = 0;
        bool dummy_tag = false;
        if (!linux_index_dirents(w->dir_buf, (size_t)n, &w->rec_offs, &n_recs, &w->rec_offs_cap,
                                 false, &dummy_tag)) {
            return true;
        }

        if (CDU_UNLIKELY(n_recs >= CDU_LINUX_FANOUT_THRESHOLD) && ctx->max_threads > 1u &&
            ctx->cfg->symlink_mode != CDU_SYMLINK_ALL) {
            // Huge flat directory! Coalesce up to 1 MiB per fan-out batch for linear scaling
            size_t used = (size_t)n;
            if (ensure_buf(&w->big_dir_buf, &w->big_dir_cap, CDU_LINUX_FANOUT_COALESCE_CAP)) {
                memcpy(w->big_dir_buf, w->dir_buf, used);
                while (used + w->dir_buf_cap <= CDU_LINUX_FANOUT_COALESCE_CAP) {
                    long m = syscall(SYS_getdents64, dirfd, w->dir_buf, w->dir_buf_cap);
                    if (m <= 0) {
                        if (m < 0 && errno == EINTR) {
                            continue;
                        }
                        break;
                    }
                    memcpy(w->big_dir_buf + used, w->dir_buf, (size_t)m);
                    size_t base = used;
                    used += (size_t)m;
                    size_t prev_recs = n_recs;
                    if (!linux_index_dirents(w->big_dir_buf + base, (size_t)m, &w->rec_offs,
                                             &n_recs, &w->rec_offs_cap, false, &dummy_tag)) {
                        break;
                    }
                    for (size_t k = prev_recs; k < n_recs; ++k) {
                        w->rec_offs[k] += (uint32_t)base;
                    }
                }
                linux_run_fanout(ctx, w, dirfd, w->big_dir_buf, w->rec_offs, n_recs, dir_path,
                                 dir_path_len, rel_offset, child_depth, cur_dir_id, cur_acc_dir_id,
                                 root_dev, cur_dev, anc, anc_count);
            } else {
                linux_run_fanout(ctx, w, dirfd, w->dir_buf, w->rec_offs, n_recs, dir_path,
                                 dir_path_len, rel_offset, child_depth, cur_dir_id, cur_acc_dir_id,
                                 root_dev, cur_dev, anc, anc_count);
            }
        } else {
            for (size_t i = 0; i < n_recs; ++i) {
                if (CDU_UNLIKELY(scan_cancelled(ctx))) {
                    return true;
                }
                linux_process_dirent_rec(ctx, w, dirfd, w->dir_buf, w->rec_offs[i], dir_path,
                                         dir_path_len, rel_offset, child_depth, cur_dir_id,
                                         cur_acc_dir_id, root_dev, cur_dev, anc, anc_count, false);
            }
        }
    }
}

#else

// Generic POSIX fallback
static bool read_dir_posix(cdu_scan_ctx_t *ctx, cdu_worker_t *w, int dirfd, const char *dir_path,
                           uint32_t dir_path_len, uint32_t rel_offset, uint32_t child_depth,
                           uint32_t cur_dir_id, uint32_t cur_acc_dir_id, uint64_t root_dev,
                           uint64_t cur_dev, const cdu_dev_ino_t *anc, uint32_t anc_count,
                           bool check_cache_dir) {
    if (check_cache_dir && verify_cachedir_tag(dirfd)) {
        return false;
    }
    int dup_fd = dup(dirfd);
    if (dup_fd < 0) {
        w->acc_errors++;
        w->prog_errors++;
        emit_scan_error(ctx, "read directory", dir_path, errno);
        return true;
    }
    DIR *d = fdopendir(dup_fd);
    if (d == nullptr) {
        close(dup_fd);
        w->acc_errors++;
        w->prog_errors++;
        emit_scan_error(ctx, "read directory", dir_path, errno);
        return true;
    }
    const bool follow_all = (ctx->cfg->symlink_mode == CDU_SYMLINK_ALL);
    struct dirent *de;
    while ((de = readdir(d)) != nullptr) {
        if (CDU_UNLIKELY(scan_cancelled(ctx))) {
            break;
        }
        uint32_t elen = (uint32_t)strlen(de->d_name);
        if (elen == 0 || is_dot_or_dotdot(de->d_name, elen)) {
            continue;
        }
        cdu_entry_info_t info;
        stat_entry_at(ctx, dirfd, de->d_name, follow_all, &info);
        handle_entry(ctx, w, dirfd, dir_path, dir_path_len, rel_offset, child_depth, cur_dir_id,
                     cur_acc_dir_id, root_dev, cur_dev, anc, anc_count, de->d_name, elen, &info,
                     false);
    }
    closedir(d);
    return true;
}

#endif

// -----------------------------------------------------------------------------
// Work-stealing scheduler, worker lifecycle & inline DFS processor
// -----------------------------------------------------------------------------

static void *worker_main(void *arg);

static bool worker_init(cdu_worker_t *w, cdu_scan_ctx_t *ctx, uint32_t id, bool parallel) {
    memset(w, 0, sizeof(*w));
    w->ctx = ctx;
    w->id = id;
    w->rng_state = 0x9e3779b9u ^ (id + 1u) * 0x85ebca6bu;
    if (w->rng_state == 0) {
        w->rng_state = 1u;
    }
    anc_vec_init(&w->anc);
    if (parallel) {
        if (!cdu_deque_init(&w->deque, 256)) {
            return false;
        }
    }
    return true;
}

static void worker_reset_accumulators(cdu_worker_t *w) {
    w->acc_disk_bytes = 0;
    w->acc_apparent_bytes = 0;
    w->acc_files = 0;
    w->acc_dirs = 0;
    w->acc_inodes = 0;
    w->acc_errors = 0;
    w->acc_max_mtime = 0;
    w->acc_has_mtime = false;
    w->num_subs = 0;
    w->sub_names_len = 0;
    w->anc.count = 0;
}

static void worker_destroy(cdu_worker_t *w, bool parallel) {
    if (parallel) {
        cdu_deque_destroy(&w->deque);
    }
    for (size_t i = 0; i < w->serial_len; ++i) {
        if (w->serial_stack[i] != nullptr) {
            pin_unref(w->ctx, w->serial_stack[i]->parent_pin);
            free(w->serial_stack[i]);
        }
    }
    free(w->serial_stack);
    free(w->dir_buf);
    free(w->dir_buf2);
    free(w->big_dir_buf);
    free(w->cur_path);
    free(w->excl_scratch);
    anc_vec_destroy(&w->anc);
    free(w->subs);
    free(w->sub_names);
#if defined(__linux__)
    free(w->rec_offs);
    free(w->fan_subs);
    free(w->fan_sub_names);
#endif
    free(w->local_nodes);
    free(w->local_names);
    free(w->local_errs);
    free(w->local_excl_dirs);
    free(w->local_dir_accs);
    free(w->sum_dirs);
    top_list_destroy(&w->top_files);
    top_list_destroy(&w->top_syms);
    wext_tab_destroy(&w->ext_tab);
    memset(w, 0, sizeof(*w));
}

static void wake_workers(cdu_scan_ctx_t *ctx, size_t count) {
    atomic_thread_fence(memory_order_seq_cst);
    uint32_t sleeping = atomic_load_explicit(&ctx->sleeping_count, memory_order_relaxed);
    if (CDU_LIKELY(sleeping == 0)) {
        return;
    }
    atomic_fetch_add_explicit(&ctx->park_seq, 1u, memory_order_release);
    if (count > 1 && sleeping > 1) {
        futex_wake_all(&ctx->park_seq);
    } else {
        futex_wake_one(&ctx->park_seq);
    }
}

CDU_COLD static void maybe_spawn_workers(cdu_scan_ctx_t *ctx, size_t pushed) {
    int64_t active = atomic_load_explicit(&ctx->active_jobs, memory_order_relaxed);
    if (active < 2 && pushed < 2) {
        return;
    }
    if (atomic_load_explicit(&ctx->done_flag, memory_order_acquire) != 0 || scan_cancelled(ctx)) {
        return;
    }

    pthread_mutex_lock(&ctx->spawn_mu);
    if (atomic_load_explicit(&ctx->done_flag, memory_order_acquire) != 0 || scan_cancelled(ctx)) {
        pthread_mutex_unlock(&ctx->spawn_mu);
        return;
    }

    uint32_t cur = atomic_load_explicit(&ctx->spawned_threads, memory_order_relaxed);
    if (cur < ctx->max_threads) {
        active = atomic_load_explicit(&ctx->active_jobs, memory_order_relaxed);
        int64_t want = active - (int64_t)cur + 1;
        if (want > 0) {
            uint32_t avail = ctx->max_threads - cur;
            uint32_t to_spawn = ((uint64_t)want < (uint64_t)avail) ? (uint32_t)want : avail;
            uint32_t new_cur = cur;
#if defined(__APPLE__)
            pthread_attr_t attr;
            bool has_attr = (pthread_attr_init(&attr) == 0);
            if (has_attr) {
                (void)pthread_attr_set_qos_class_np(&attr, QOS_CLASS_USER_INITIATED, 0);
            }
            const pthread_attr_t *attr_ptr = has_attr ? &attr : nullptr;
#else
            const pthread_attr_t *attr_ptr = nullptr;
#endif
            for (uint32_t i = 0; i < to_spawn; ++i) {
                uint32_t idx = cur + i;
                if (!worker_init(&ctx->workers[idx], ctx, idx, true)) {
                    break;
                }
                if (pthread_create(&ctx->threads[idx], attr_ptr, worker_main,
                                   &ctx->workers[idx]) != 0) {
                    worker_destroy(&ctx->workers[idx], true);
                    break;
                }
                new_cur = idx + 1u;
            }
#if defined(__APPLE__)
            if (has_attr) {
                pthread_attr_destroy(&attr);
            }
#endif
            if (new_cur > cur) {
                atomic_store_explicit(&ctx->spawned_threads, new_cur, memory_order_release);
            }
        }
    }
    pthread_mutex_unlock(&ctx->spawn_mu);
}

static void finish_job_count(cdu_scan_ctx_t *ctx) {
    if (ctx->max_threads == 1u) {
        return;
    }
    if (atomic_fetch_sub_explicit(&ctx->active_jobs, 1, memory_order_acq_rel) == 1) {
        atomic_store_explicit(&ctx->done_flag, 1, memory_order_release);
        atomic_fetch_add_explicit(&ctx->park_seq, 1u, memory_order_seq_cst);
        if (atomic_load_explicit(&ctx->sleeping_count, memory_order_relaxed) > 0) {
            futex_wake_all(&ctx->park_seq);
        }
    }
}

static cdu_dir_job_t *try_steal_once(cdu_scan_ctx_t *ctx, cdu_worker_t *w, bool *saw_abort) {
    uint32_t n = atomic_load_explicit(&ctx->spawned_threads, memory_order_acquire);
    *saw_abort = false;
    if (n <= 1u) {
        return nullptr;
    }
    uint32_t start = xorshift32(&w->rng_state) % n;
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t idx = (start + i) % n;
        if (idx == w->id) {
            continue;
        }
        void *item = nullptr;
        cdu_steal_res_t res = cdu_deque_steal(&ctx->workers[idx].deque, &item);
        if (res == CDU_STEAL_OK) {
            return (cdu_dir_job_t *)item;
        }
        if (res == CDU_STEAL_ABORT) {
            *saw_abort = true;
        }
    }
    return nullptr;
}

static void process_job(cdu_scan_ctx_t *ctx, cdu_worker_t *w, cdu_dir_job_t *job) {
#if defined(__linux__)
    if (CDU_UNLIKELY(job->job_kind == CDU_JOB_STAT_SLICE)) {
        free(job);
        linux_fanout_help(ctx, w, false);
        atomic_fetch_sub_explicit(&ctx->fanout.pending_jobs, 1u, memory_order_acq_rel);
        finish_job_count(ctx);
        return;
    }
#endif

    const cdu_config_t *cfg = ctx->cfg;
    cdu_pinned_fd_t *parent_pin = job->parent_pin;
    uint32_t child_name_off = job->child_name_off;
    uint32_t path_len = job->path_len;
    uint32_t rel_offset = job->rel_offset;
    uint32_t depth = job->depth;
    uint32_t cur_dir_id = job->dir_id;
    uint32_t cur_acc_dir_id = job->acc_dir_id;
    uint32_t cur_parent_dir_id = job->parent_dir_id;
    uint64_t root_dev = job->root_dev;
    bool has_dev_ino = job->has_dev_ino;
    uint64_t cur_dev = job->dir_dev;
    uint64_t cur_ino = job->dir_ino;
    bool has_expected_entries = job->has_expected_entries;
    uint32_t expected_entries = job->expected_entries;
    bool follow_self = job->follow_self;
    bool deferred_own_count = job->deferred_own_count;
    uint64_t own_disk_bytes = job->own_disk_bytes;
    int64_t own_mtime = job->own_mtime;

    if (CDU_UNLIKELY(!ensure_buf(&w->cur_path, &w->cur_path_cap, (size_t)path_len + 1u) ||
                     !ensure_dir_buf(&w->dir_buf, &w->dir_buf_cap) ||
                     !anc_vec_reserve(&w->anc, job->anc_count + 1u))) {
        pin_unref(ctx, parent_pin);
        free(job);
        finish_job_count(ctx);
        return;
    }
    if (path_len > 0) {
        memcpy(w->cur_path, job_path_ptr(job), path_len);
    }
    w->cur_path[path_len] = '\0';
    w->anc.count = job->anc_count;
    if (job->anc_count > 0) {
        cdu_dev_ino_t *adst = (w->anc.heap_buf != nullptr) ? w->anc.heap_buf : w->anc.inline_buf;
        memcpy(adst, job_anc_ptr(job), (size_t)job->anc_count * sizeof(cdu_dev_ino_t));
    }
    free(job);

    int dirfd = -1;

    for (;;) {
        if (CDU_UNLIKELY(scan_cancelled(ctx))) {
            if (parent_pin != nullptr) {
                pin_unref(ctx, parent_pin);
                parent_pin = nullptr;
            }
            if (dirfd >= 0) {
                close(dirfd);
            }
            break;
        }

        if (dirfd < 0) {
            bool nofollow = !follow_self;
            if (parent_pin != nullptr) {
                dirfd = open_dir_fast(ctx, parent_pin->fd, w->cur_path + child_name_off, nofollow);
                int open_err = errno;
                pin_unref(ctx, parent_pin);
                parent_pin = nullptr;
                if (dirfd < 0 && open_err == EMFILE) {
                    const char *target = (path_len == 0) ? "." : w->cur_path;
                    dirfd = open_dir_fast(ctx, AT_FDCWD, target, nofollow);
                } else if (dirfd < 0) {
                    errno = open_err;
                }
            } else {
                const char *target = (path_len == 0) ? "." : w->cur_path;
                dirfd = open_dir_fast(ctx, AT_FDCWD, target, nofollow);
            }

            if (CDU_UNLIKELY(dirfd < 0)) {
                int open_err = errno;
                // If own count was deferred for --exclude-caches, an unreadable dir is NOT a
                // verified cache dir, so count its own bytes/dir/inode and report the error.
                if (deferred_own_count) {
                    if (ctx->stream_summary && cur_dir_id == CDU_NO_NODE) {
                        worker_push_dir_acc(w, cur_acc_dir_id, own_disk_bytes, 0, 0, 1u, 1u,
                                            own_mtime, ctx->want_mtime);
                    } else {
                        w->acc_disk_bytes = cdu_add_sat(w->acc_disk_bytes, own_disk_bytes);
                        w->acc_dirs++;
                        w->acc_inodes++;
                        if (ctx->want_mtime) {
                            worker_update_mtime(w, own_mtime);
                        }
                        w->prog_disk += own_disk_bytes;
                        w->prog_dirs++;
                    }
                }
                w->acc_errors++;
                w->prog_errors++;
                const char *target = (path_len == 0) ? "." : w->cur_path;
                emit_scan_error(ctx, "read directory", target, open_err);
                if (!ctx->is_sum_fast && cur_dir_id != CDU_NO_NODE) {
                    if (ctx->stream_summary && cur_parent_dir_id != CDU_NO_NODE) {
                        uint32_t clen = (path_len >= child_name_off) ? (path_len - child_name_off)
                                                                     : 0u;
                        worker_record_sum_dir(w, cur_dir_id, cur_parent_dir_id, depth,
                                              w->cur_path + child_name_off, clen, own_disk_bytes, 0,
                                              0, 0, 0, own_mtime, ctx->want_mtime, CDU_NF_ERROR,
                                              (uint16_t)open_err);
                    } else {
                        worker_record_dir_err(w, cur_dir_id, (uint16_t)open_err);
                    }
                }
                break;
            }
        }

        // Push current directory onto ancestor vector for cycle detection
        uint32_t saved_anc_count = w->anc.count;
        if (has_dev_ino && cur_ino != 0) {
            (void)anc_vec_push(&w->anc, cur_dev, cur_ino);
        }

        uint32_t child_depth = depth + 1u;
        w->num_subs = 0;
        w->sub_names_len = 0;
        if (ctx->stream_summary) {
            worker_reset_cur_acc(w);
        }

        bool check_cache = cfg->exclude_caches && (depth > 0);
        bool keep_dir = true;

#if defined(__APPLE__)
        keep_dir = read_dir_darwin(ctx, w, dirfd, w->cur_path, path_len, rel_offset, child_depth,
                                   cur_dir_id, cur_acc_dir_id, root_dev, cur_dev,
                                   anc_vec_data(&w->anc), w->anc.count, has_expected_entries,
                                   expected_entries, check_cache);
#elif defined(__linux__)
        (void)has_expected_entries;
        (void)expected_entries;
        keep_dir = read_dir_linux(ctx, w, dirfd, w->cur_path, path_len, rel_offset, child_depth,
                                  cur_dir_id, cur_acc_dir_id, root_dev, cur_dev,
                                  anc_vec_data(&w->anc), w->anc.count, check_cache);
#else
        (void)has_expected_entries;
        (void)expected_entries;
        keep_dir = read_dir_posix(ctx, w, dirfd, w->cur_path, path_len, rel_offset, child_depth,
                                  cur_dir_id, cur_acc_dir_id, root_dev, cur_dev,
                                  anc_vec_data(&w->anc), w->anc.count, check_cache);
#endif

        if (CDU_UNLIKELY(!keep_dir)) {
            // Verified CACHEDIR.TAG directory: discard completely!
            close(dirfd);
            w->anc.count = saved_anc_count;
            if (!ctx->is_sum_fast && !ctx->stream_summary && cur_dir_id != CDU_NO_NODE) {
                worker_record_excl_dir(w, cur_dir_id);
            }
            break;
        }

        // If own count was deferred for --exclude-caches, commit it now!
        if (deferred_own_count) {
            if (ctx->stream_summary && cur_dir_id == CDU_NO_NODE) {
                w->cur_acc_disk = cdu_add_sat(w->cur_acc_disk, own_disk_bytes);
                w->cur_acc_dirs++;
                w->cur_acc_inodes++;
                if (ctx->want_mtime) {
                    worker_cur_acc_mtime(w, own_mtime);
                }
            } else {
                w->acc_disk_bytes = cdu_add_sat(w->acc_disk_bytes, own_disk_bytes);
                w->acc_dirs++;
                w->acc_inodes++;
                if (ctx->want_mtime) {
                    worker_update_mtime(w, own_mtime);
                }
                w->prog_disk += own_disk_bytes;
                w->prog_dirs++;
            }
            deferred_own_count = false;
        }

        if (ctx->stream_summary) {
            if (cur_dir_id != CDU_NO_NODE && cur_parent_dir_id != CDU_NO_NODE) {
                uint32_t clen = (path_len >= child_name_off) ? (path_len - child_name_off) : 0u;
                int64_t mt = own_mtime;
                bool has_mt = ctx->want_mtime;
                if (w->cur_acc_has_mtime && (!has_mt || w->cur_acc_mtime > mt)) {
                    mt = w->cur_acc_mtime;
                    has_mt = true;
                }
                worker_record_sum_dir(w, cur_dir_id, cur_parent_dir_id, depth,
                                      w->cur_path + child_name_off, clen,
                                      cdu_add_sat(own_disk_bytes, w->cur_acc_disk), w->cur_acc_app,
                                      w->cur_acc_files, w->cur_acc_dirs, w->cur_acc_inodes, mt,
                                      has_mt, CDU_NF_NONE, 0);
                worker_reset_cur_acc(w);
            } else {
                worker_flush_cur_acc(w, cur_acc_dir_id);
            }
        }

        if (w->num_subs == 0 || CDU_UNLIKELY(scan_cancelled(ctx))) {
            close(dirfd);
            w->anc.count = saved_anc_count;
            break;
        }

        // Pin parent dirfd & push sibling subdirectories [1 .. num_subs - 1]
        cdu_pinned_fd_t *pin = nullptr;
        size_t num_siblings = w->num_subs - 1u;
        if (num_siblings > 0) {
            if (atomic_load_explicit(&ctx->pinned_fds, memory_order_relaxed) <
                ctx->max_pinned_fds) {
                pin = (cdu_pinned_fd_t *)malloc(sizeof(cdu_pinned_fd_t));
                if (CDU_LIKELY(pin != nullptr)) {
                    // +1 ref for our own inline open_dir_fast(dirfd, sub0) below
                    atomic_init(&pin->refs, (uint32_t)w->num_subs);
                    pin->fd = dirfd;
                    if (ctx->max_threads == 1u) {
                        int32_t cp = atomic_load_explicit(&ctx->pinned_fds, memory_order_relaxed);
                        atomic_store_explicit(&ctx->pinned_fds, cp + 1, memory_order_relaxed);
                    } else {
                        atomic_fetch_add_explicit(&ctx->pinned_fds, 1, memory_order_relaxed);
                    }
                }
            }

            if (ctx->max_threads == 1u) {
                if (CDU_UNLIKELY(w->serial_len + num_siblings > w->serial_cap)) {
                    size_t ncap = w->serial_cap ? w->serial_cap * 2u : 256u;
                    while (ncap < w->serial_len + num_siblings) {
                        ncap *= 2u;
                    }
                    cdu_dir_job_t **ns = (cdu_dir_job_t **)realloc(
                        w->serial_stack, ncap * sizeof(cdu_dir_job_t *));
                    if (CDU_LIKELY(ns != nullptr)) {
                        w->serial_stack = ns;
                        w->serial_cap = ncap;
                    }
                }
                for (size_t i = w->num_subs; i > 1u; --i) {
                    const cdu_sub_entry_t *sub = &w->subs[i - 1u];
                    const char *sname = w->sub_names + sub->name_off;
                    cdu_dir_job_t *sjob = alloc_dir_job(
                        w->cur_path, path_len, sname, sub->name_len, rel_offset, child_depth,
                        root_dev, anc_vec_data(&w->anc), w->anc.count, pin, sub->has_dev_ino,
                        sub->dev, sub->ino, sub->has_expected_entries, sub->expected_entries,
                        sub->follow_self, sub->deferred_own_count, sub->own_disk_bytes,
                        sub->own_mtime, sub->dir_id, sub->acc_dir_id, cur_dir_id);
                    if (CDU_LIKELY(sjob != nullptr && w->serial_len < w->serial_cap)) {
                        w->serial_stack[w->serial_len++] = sjob;
                    } else {
                        free(sjob);
                        pin_unref(ctx, pin);
                    }
                }
            } else {
                size_t pushed = 0;
                size_t failed = 0;
                atomic_fetch_add_explicit(&ctx->active_jobs, (int64_t)num_siblings,
                                          memory_order_relaxed);
                for (size_t i = w->num_subs; i > 1u; --i) {
                    const cdu_sub_entry_t *sub = &w->subs[i - 1u];
                    const char *sname = w->sub_names + sub->name_off;
                    cdu_dir_job_t *sjob = alloc_dir_job(
                        w->cur_path, path_len, sname, sub->name_len, rel_offset, child_depth,
                        root_dev, anc_vec_data(&w->anc), w->anc.count, pin, sub->has_dev_ino,
                        sub->dev, sub->ino, sub->has_expected_entries, sub->expected_entries,
                        sub->follow_self, sub->deferred_own_count, sub->own_disk_bytes,
                        sub->own_mtime, sub->dir_id, sub->acc_dir_id, cur_dir_id);
                    if (CDU_LIKELY(sjob != nullptr && cdu_deque_push(&w->deque, sjob))) {
                        pushed++;
                    } else {
                        failed++;
                        free(sjob);
                        pin_unref(ctx, pin);
                    }
                }
                if (CDU_UNLIKELY(failed > 0)) {
                    atomic_fetch_sub_explicit(&ctx->active_jobs, (int64_t)failed,
                                              memory_order_relaxed);
                }
                if (CDU_LIKELY(pushed > 0)) {
                    if (CDU_UNLIKELY(atomic_load_explicit(&ctx->spawned_threads,
                                                          memory_order_acquire) <
                                     ctx->max_threads)) {
                        maybe_spawn_workers(ctx, pushed);
                    }
                    wake_workers(ctx, pushed);
                }
            }
        }

        // Inline DFS continuation into subs[0] BEFORE unreffing/closing dirfd
        const cdu_sub_entry_t *sub0 = &w->subs[0];
        const char *sub0_name = w->sub_names + sub0->name_off;
        uint32_t sub0_len = sub0->name_len;

        int next_fd = open_dir_fast(ctx, dirfd, sub0_name, !sub0->follow_self);
        int next_err = errno;
        if (pin != nullptr) {
            pin_unref(ctx, pin);
        } else {
            close(dirfd);
        }

        // Extend w->cur_path in place for sub0
        bool need_sep = (path_len > 0 && w->cur_path[path_len - 1] != '/');
        uint32_t new_len = path_len + (need_sep ? 1u : 0u) + sub0_len;
        if (CDU_UNLIKELY(!ensure_buf(&w->cur_path, &w->cur_path_cap, (size_t)new_len + 1u))) {
            if (next_fd >= 0) {
                close(next_fd);
            }
            break;
        }
        char *dst = w->cur_path + path_len;
        if (need_sep) {
            *dst++ = '/';
        }
        memcpy(dst, sub0_name, sub0_len);
        dst[sub0_len] = '\0';

        if (CDU_UNLIKELY(next_fd < 0)) {
            if (next_err == EMFILE) {
                next_fd = open_dir_fast(ctx, AT_FDCWD, w->cur_path, !sub0->follow_self);
                next_err = errno;
            }
            if (next_fd < 0) {
                if (sub0->deferred_own_count) {
                    if (ctx->stream_summary && sub0->dir_id == CDU_NO_NODE) {
                        worker_push_dir_acc(w, sub0->acc_dir_id, sub0->own_disk_bytes, 0, 0, 1u, 1u,
                                            sub0->own_mtime, ctx->want_mtime);
                    } else {
                        w->acc_disk_bytes = cdu_add_sat(w->acc_disk_bytes, sub0->own_disk_bytes);
                        w->acc_dirs++;
                        w->acc_inodes++;
                        if (ctx->want_mtime) {
                            worker_update_mtime(w, sub0->own_mtime);
                        }
                        w->prog_disk += sub0->own_disk_bytes;
                        w->prog_dirs++;
                    }
                }
                w->acc_errors++;
                w->prog_errors++;
                emit_scan_error(ctx, "read directory", w->cur_path, next_err);
                if (!ctx->is_sum_fast && sub0->dir_id != CDU_NO_NODE) {
                    if (ctx->stream_summary) {
                        worker_record_sum_dir(w, sub0->dir_id, cur_dir_id, child_depth, sub0_name,
                                              sub0_len, sub0->own_disk_bytes, 0, 0, 0, 0,
                                              sub0->own_mtime, ctx->want_mtime, CDU_NF_ERROR,
                                              (uint16_t)next_err);
                    } else {
                        worker_record_dir_err(w, sub0->dir_id, (uint16_t)next_err);
                    }
                }
                break;
            }
        }

        child_name_off = path_len + (need_sep ? 1u : 0u);
        cur_parent_dir_id = cur_dir_id;
        path_len = new_len;
        depth = child_depth;
        cur_dir_id = sub0->dir_id;
        cur_acc_dir_id = sub0->acc_dir_id;
        has_dev_ino = sub0->has_dev_ino;
        cur_dev = sub0->dev;
        cur_ino = sub0->ino;
        has_expected_entries = sub0->has_expected_entries;
        expected_entries = sub0->expected_entries;
        follow_self = sub0->follow_self;
        deferred_own_count = sub0->deferred_own_count;
        own_disk_bytes = sub0->own_disk_bytes;
        own_mtime = sub0->own_mtime;
        dirfd = next_fd;
    }

    finish_job_count(ctx);
}

static void *worker_main(void *arg) {
    cdu_worker_t *w = (cdu_worker_t *)arg;
    cdu_scan_ctx_t *ctx = w->ctx;

#if defined(__APPLE__)
    (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif

    for (;;) {
        if (CDU_UNLIKELY(scan_cancelled(ctx))) {
            break;
        }

        cdu_dir_job_t *job = (cdu_dir_job_t *)cdu_deque_pop(&w->deque);
        if (job != nullptr) {
            process_job(ctx, w, job);
            continue;
        }

        bool saw_abort = false;
        for (int spin = 0; spin < 16; ++spin) {
            job = try_steal_once(ctx, w, &saw_abort);
            if (job != nullptr) {
                break;
            }
            if (atomic_load_explicit(&ctx->done_flag, memory_order_acquire) != 0 ||
                scan_cancelled(ctx)) {
                break;
            }
            if (!saw_abort) {
                if (spin < 12) {
                    cpu_relax();
                } else {
                    sched_yield();
                }
            }
        }
        if (job != nullptr) {
            process_job(ctx, w, job);
            continue;
        }

        if (atomic_load_explicit(&ctx->done_flag, memory_order_acquire) != 0 ||
            scan_cancelled(ctx)) {
            break;
        }

        // Lock-free futex / Darwin __ulock_wait parking with Dekker barrier (zero lost wakeups)
        uint32_t seq = atomic_load_explicit(&ctx->park_seq, memory_order_acquire);
        atomic_fetch_add_explicit(&ctx->sleeping_count, 1u, memory_order_seq_cst);

        if (atomic_load_explicit(&ctx->done_flag, memory_order_acquire) != 0 ||
            scan_cancelled(ctx)) {
            atomic_fetch_sub_explicit(&ctx->sleeping_count, 1u, memory_order_relaxed);
            break;
        }

        cdu_dir_job_t *stolen = nullptr;
        for (;;) {
            bool ab = false;
            stolen = try_steal_once(ctx, w, &ab);
            if (stolen != nullptr || !ab) {
                break;
            }
        }
        if (stolen != nullptr) {
            atomic_fetch_sub_explicit(&ctx->sleeping_count, 1u, memory_order_relaxed);
            process_job(ctx, w, stolen);
            continue;
        }

        if (atomic_load_explicit(&ctx->done_flag, memory_order_acquire) == 0 &&
            !scan_cancelled(ctx)) {
            futex_wait(&ctx->park_seq, seq);
        }
        atomic_fetch_sub_explicit(&ctx->sleeping_count, 1u, memory_order_relaxed);
    }

    worker_flush_progress_slow(ctx, w);

    if (scan_cancelled(ctx)) {
        atomic_store_explicit(&ctx->done_flag, 1, memory_order_release);
        atomic_fetch_add_explicit(&ctx->park_seq, 1u, memory_order_seq_cst);
        futex_wake_all(&ctx->park_seq);
    }
    return nullptr;
}

// -----------------------------------------------------------------------------
// Context lifecycle & root probing
// -----------------------------------------------------------------------------

static bool scan_ctx_init(cdu_scan_ctx_t *ctx, const cdu_config_t *cfg, bool is_sum_fast,
                          size_t op_count, cdu_progress_t *progress) {
    memset(ctx, 0, sizeof(*ctx));
    ctx->cfg = cfg;
    ctx->progress = progress;
    ctx->is_sum_fast = is_sum_fast;
    ctx->keep_depth = UINT32_MAX;

    // Enable zero-file-node / depth-capped streaming summary mode whenever the report
    // does not need every individual file node in the forest!
    if (!is_sum_fast && progress == nullptr && op_count == 1u) {
        if (cfg->mode == CDU_MODE_DU_LINES && !cfg->separate_dirs) {
            ctx->stream_summary = true;
            ctx->keep_depth = (cfg->has_max_depth && cfg->max_depth >= 0)
                                  ? (uint32_t)cfg->max_depth
                                  : UINT32_MAX;
            ctx->summary_keep_files = false;
            ctx->summary_top_k = 0u;
        } else if (cfg->mode == CDU_MODE_BY_EXT) {
            ctx->stream_summary = true;
            ctx->keep_depth = 0u; // Only root node needed; all files aggregated in ext_tab!
            ctx->summary_keep_files = false;
            ctx->summary_top_k = 0u;
            ctx->summary_collect_ext = true;
        } else if (cfg->sort_key == CDU_SORT_SIZE &&
                   (cfg->mode == CDU_MODE_SUMMARY || cfg->mode == CDU_MODE_JSON ||
                    cfg->mode == CDU_MODE_FLAT)) {
            uint32_t eff_top = cfg->has_top ? cfg->top_n : 20u;
            if (eff_top <= 2048u) {
                ctx->stream_summary = true;
                ctx->keep_depth = (cfg->has_max_depth && cfg->max_depth >= 0)
                                      ? (uint32_t)cfg->max_depth
                                      : UINT32_MAX;
                ctx->summary_keep_files = (eff_top > 0u);
                ctx->summary_top_k = eff_top;
                ctx->summary_split_syms = (cfg->mode == CDU_MODE_SUMMARY);
                ctx->summary_count_file_rows = (cfg->mode == CDU_MODE_JSON);
                ctx->summary_collect_ext = cfg->by_ext;
            }
        }
    }

    ctx->want_mtime = cfg->show_time || cfg->mode == CDU_MODE_EXPORT_NCDU ||
                      cfg->mode == CDU_MODE_TUI || progress != nullptr;
    ctx->multi_operand = (op_count > 1u);
    ctx->dedup_dirs = !cfg->count_links && (ctx->multi_operand || cfg->symlink_mode == CDU_SYMLINK_ALL);
    ctx->dedup_all_files = !cfg->count_links && (cfg->symlink_mode == CDU_SYMLINK_ALL);
    ctx->suppress_stderr = (cfg->mode == CDU_MODE_JSON);
    ctx->max_pinned_fds = compute_max_pinned_fds();

    excl_set_init(&ctx->excl, cfg);
    cdu_ino_table_init(&ctx->ino_tab);
    if (cfg->shared_blocks) {
        cdu_ext_table_init(&ctx->ext_tab);
    }

    if (cfg->exclude_kernfs) {
        ctx->has_kern_dev = probe_dev_fs_dev(&ctx->kern_dev);
    }

#if defined(__APPLE__)
    bool du_only_metric = is_sum_fast || cfg->mode == CDU_MODE_DU_LINES;
    ctx->bulk_want_disk = !du_only_metric || (!cfg->inodes && !cfg->apparent);
    ctx->bulk_want_app = !du_only_metric || (!cfg->inodes && cfg->apparent) || cfg->shared_blocks;
    ctx->bulk_want_nlink = !cfg->count_links;
    ctx->bulk_want_dir_alloc = ctx->bulk_want_disk;
    ctx->root_is_apfs = false;

    memset(&ctx->attr_list, 0, sizeof(ctx->attr_list));
    ctx->attr_list.bitmapcount = ATTR_BIT_MAP_COUNT;
    // Omit ATTR_CMN_ACCESSMASK: requesting it triggers per-vnode KAuth ACL checks in XNU
    // on every file and directory.
    ctx->attr_list.commonattr = ATTR_CMN_RETURNED_ATTRS | ATTR_CMN_NAME | ATTR_CMN_OBJTYPE |
                                ATTR_CMN_FLAGS | ATTR_CMN_FILEID | ATTR_CMN_ERROR;
    if (ctx->want_mtime) {
        ctx->attr_list.commonattr |= ATTR_CMN_MODTIME;
    }
    ctx->attr_list.dirattr = ATTR_DIR_ENTRYCOUNT | ATTR_DIR_MOUNTSTATUS;
    if (ctx->bulk_want_dir_alloc) {
        ctx->attr_list.dirattr |= ATTR_DIR_ALLOCSIZE;
    }
    ctx->attr_list.fileattr = 0;
    if (ctx->bulk_want_nlink) {
        ctx->attr_list.fileattr |= ATTR_FILE_LINKCOUNT;
    }
    if (ctx->bulk_want_disk) {
        ctx->attr_list.fileattr |= ATTR_FILE_ALLOCSIZE;
    }
    if (ctx->bulk_want_app) {
        ctx->attr_list.fileattr |= ATTR_FILE_DATALENGTH;
    }
#elif defined(__linux__)
    ctx->statx_mask = 0;
#if CDU_HAVE_STATX
    ctx->statx_mask = STATX_TYPE | STATX_INO | STATX_NLINK | STATX_BLOCKS | STATX_SIZE;
    if (ctx->want_mtime) {
        ctx->statx_mask |= STATX_MTIME;
    }
    atomic_init(&ctx->use_statx, 1);
#else
    atomic_init(&ctx->use_statx, 0);
#endif
    atomic_init(&ctx->use_noatime, 1);
    atomic_init(&ctx->fanout_busy, 0);
#endif

    uint32_t threads = detect_worker_threads(cfg);
    // In forest mode under -L without -l, run serially so deterministic DFS order always
    // owns the first visited target directory cleanly without nondeterministic races.
    if (!is_sum_fast && cfg->symlink_mode == CDU_SYMLINK_ALL && !cfg->count_links) {
        threads = 1u;
    }
    ctx->max_threads = threads;

    void *wmem = nullptr;
    if (posix_memalign(&wmem, CDU_CACHE_LINE, (size_t)threads * sizeof(cdu_worker_t)) == 0 &&
        wmem != nullptr) {
        memset(wmem, 0, (size_t)threads * sizeof(cdu_worker_t));
        ctx->workers = (cdu_worker_t *)wmem;
    }
    ctx->threads = (pthread_t *)calloc(threads, sizeof(pthread_t));
    if (ctx->workers == nullptr || ctx->threads == nullptr) {
        free(ctx->workers);
        free(ctx->threads);
        ctx->workers = nullptr;
        ctx->threads = nullptr;
        excl_set_destroy(&ctx->excl);
        cdu_ino_table_destroy(&ctx->ino_tab);
        cdu_ext_table_destroy(&ctx->ext_tab);
        return false;
    }

    atomic_init(&ctx->spawned_threads, 1u);
    atomic_init(&ctx->active_jobs, 0);
    atomic_init(&ctx->pinned_fds, 0);
    atomic_init(&ctx->done_flag, 0);
    atomic_init(&ctx->sleeping_count, 0u);
    atomic_init(&ctx->park_seq, 0u);
    atomic_init(&ctx->next_dir_id, 0u);
    atomic_init(&ctx->had_error, 0);
    pthread_mutex_init(&ctx->spawn_mu, nullptr);
    pthread_mutex_init(&ctx->err_mu, nullptr);

    if (!worker_init(&ctx->workers[0], ctx, 0u, threads > 1u)) {
        pthread_mutex_destroy(&ctx->spawn_mu);
        pthread_mutex_destroy(&ctx->err_mu);
        free(ctx->workers);
        free(ctx->threads);
        ctx->workers = nullptr;
        ctx->threads = nullptr;
        excl_set_destroy(&ctx->excl);
        cdu_ino_table_destroy(&ctx->ino_tab);
        cdu_ext_table_destroy(&ctx->ext_tab);
        return false;
    }

    return true;
}

static void scan_ctx_destroy(cdu_scan_ctx_t *ctx) {
    uint32_t spawned = atomic_load_explicit(&ctx->spawned_threads, memory_order_acquire);
    bool parallel = (ctx->max_threads > 1u);
    for (uint32_t i = 0; i < spawned; ++i) {
        worker_destroy(&ctx->workers[i], parallel);
    }
    free(ctx->workers);
    free(ctx->threads);
    free(ctx->prior_file_ops);
    free(ctx->watched_file_ops);
    excl_set_destroy(&ctx->excl);
    cdu_ino_table_destroy(&ctx->ino_tab);
    cdu_ext_table_destroy(&ctx->ext_tab);
    pthread_mutex_destroy(&ctx->spawn_mu);
    pthread_mutex_destroy(&ctx->err_mu);
}

// Run one root directory job across the worker pool (joining spawned threads before return)
static void scan_run_root_job(cdu_scan_ctx_t *ctx, cdu_dir_job_t *root_job) {
    if (ctx->max_threads == 1u) {
        cdu_worker_t *w0 = &ctx->workers[0];
        process_job(ctx, w0, root_job);
        while (w0->serial_len > 0) {
            if (CDU_UNLIKELY(scan_cancelled(ctx))) {
                break;
            }
            cdu_dir_job_t *next = w0->serial_stack[--w0->serial_len];
            process_job(ctx, w0, next);
        }
        // Clean up any remaining jobs on cancel
        while (w0->serial_len > 0) {
            cdu_dir_job_t *rem = w0->serial_stack[--w0->serial_len];
            pin_unref(ctx, rem->parent_pin);
            free(rem);
        }
        worker_flush_progress_slow(ctx, w0);
        return;
    }

    // Reset pool control flags for this root operand
    atomic_store_explicit(&ctx->done_flag, 0, memory_order_release);
    atomic_store_explicit(&ctx->sleeping_count, 0u, memory_order_relaxed);
    atomic_store_explicit(&ctx->active_jobs, 1, memory_order_release);
    atomic_store_explicit(&ctx->spawned_threads, 1u, memory_order_release);

    if (!cdu_deque_push(&ctx->workers[0].deque, root_job)) {
        pin_unref(ctx, root_job->parent_pin);
        free(root_job);
        atomic_store_explicit(&ctx->active_jobs, 0, memory_order_release);
        return;
    }

    (void)worker_main(&ctx->workers[0]);

    uint32_t spawned = atomic_load_explicit(&ctx->spawned_threads, memory_order_acquire);
    for (uint32_t i = 1u; i < spawned; ++i) {
        pthread_join(ctx->threads[i], nullptr);
    }

    // Drain any remaining un-popped jobs if cancelled mid-scan
    for (uint32_t i = 0; i < spawned; ++i) {
        for (;;) {
            cdu_dir_job_t *rem = (cdu_dir_job_t *)cdu_deque_pop(&ctx->workers[i].deque);
            if (rem == nullptr) {
                break;
            }
            if (rem->job_kind == CDU_JOB_DIR) {
                pin_unref(ctx, rem->parent_pin);
            }
            free(rem);
        }
    }
}

typedef struct {
    char *clean_path;
    size_t clean_len;
    bool has_trailing_slash;
    bool follow_root;
    bool stat_ok;
    bool open_ok;
    bool skipped_root; // kernfs or CACHEDIR.TAG root
    bool dup_skipped;  // already counted in an earlier operand
    int stat_errno;
    int open_errno;
    cdu_entry_info_t info;
} cdu_root_probe_t;

static char *clean_root_dup(const char *raw, size_t *out_len, bool *out_trailing_slash) {
    size_t len = strlen(raw);
    *out_trailing_slash = (len > 1u && raw[len - 1u] == '/');
    while (len > 1u && raw[len - 1u] == '/') {
        len--;
    }
    char *copy = (char *)malloc(len + 1u);
    if (copy == nullptr) {
        return nullptr;
    }
    memcpy(copy, raw, len);
    copy[len] = '\0';
    *out_len = len;
    return copy;
}

static bool probe_root_operand(cdu_scan_ctx_t *ctx, const char *raw_path, cdu_root_probe_t *rp) {
    memset(rp, 0, sizeof(*rp));
    const cdu_config_t *cfg = ctx->cfg;
    rp->clean_path = clean_root_dup(raw_path, &rp->clean_len, &rp->has_trailing_slash);
    if (rp->clean_path == nullptr) {
        return false;
    }
    rp->follow_root = rp->has_trailing_slash || cfg->symlink_mode == CDU_SYMLINK_ARGS ||
                      cfg->symlink_mode == CDU_SYMLINK_ALL;

    const char *open_target = rp->follow_root ? raw_path : rp->clean_path;
    int rfd = open_dir_fast(ctx, AT_FDCWD, open_target, !rp->follow_root);
    if (rfd >= 0) {
        rp->open_ok = true;
        if (stat_open_dir_fd(ctx, rfd, &rp->info)) {
            rp->stat_ok = true;
            if (cfg->exclude_kernfs &&
                (fd_is_linux_kernfs(rfd) || is_kernfs_path(rp->clean_path, rp->clean_len) ||
                 (ctx->has_kern_dev && rp->info.dev == ctx->kern_dev))) {
                rp->skipped_root = true;
            }
            if (!rp->skipped_root && cfg->exclude_caches && verify_cachedir_tag(rfd)) {
                rp->skipped_root = true;
            }
        } else {
            rp->stat_errno = rp->info.err_no;
        }
        close(rfd);
    } else {
        rp->open_errno = errno;
        if (rp->has_trailing_slash && rp->open_errno != EACCES && rp->open_errno != EPERM) {
            rp->stat_errno = rp->open_errno;
        } else {
            if (stat_entry_at(ctx, AT_FDCWD, rp->clean_path, rp->follow_root, &rp->info)) {
                rp->stat_ok = true;
            } else {
                rp->stat_errno = rp->info.err_no != 0 ? rp->info.err_no : rp->open_errno;
            }
        }
    }

    if (rp->stat_ok && !rp->skipped_root && !cfg->count_links && rp->info.ino != 0) {
        if (rp->info.kind == CDU_NODE_DIR) {
            if (ctx->dedup_dirs) {
                if (cdu_ino_table_take(&ctx->ino_tab, rp->info.dev, rp->info.ino)) {
                    rp->dup_skipped = true;
                }
            }
        } else {
            // Non-dir operand: check shared table / prior file ops
            if (ctx->multi_operand || cfg->symlink_mode == CDU_SYMLINK_ALL ||
                rp->info.nlink > 1u) {
                if (cdu_ino_table_take(&ctx->ino_tab, rp->info.dev, rp->info.ino)) {
                    rp->dup_skipped = true;
                } else {
                    (void)prior_file_ops_add(ctx, rp->info.dev, rp->info.ino);
                }
            }
        }
    }

    if (rp->stat_ok && !rp->skipped_root && !rp->dup_skipped && cfg->shared_blocks &&
        rp->info.kind == CDU_NODE_FILE && rp->info.disk_bytes > 0) {
        rp->info.disk_bytes =
            dedup_file_shared_blocks(ctx, AT_FDCWD, rp->clean_path, rp->follow_root, &rp->info);
    }

    return true;
}

// -----------------------------------------------------------------------------
// Public API: cdu_can_use_sum_fast
// -----------------------------------------------------------------------------

bool cdu_can_use_sum_fast(const cdu_config_t *cfg) {
    if (cfg == nullptr || cfg->import_file != nullptr) {
        return false;
    }
    if (cfg->mode != CDU_MODE_DU_LINES || cfg->separate_dirs) {
        return false;
    }
    if (cfg->summarize) {
        return true;
    }
    if (cfg->has_max_depth && cfg->max_depth == 0) {
        return true;
    }
    return false;
}

// -----------------------------------------------------------------------------
// Public API Engine 1: Zero-Tree Ultra-Fast Parallel Accumulator
// -----------------------------------------------------------------------------

int cdu_scan_sum_fast(const cdu_config_t *cfg, cdu_sum_result_t *out) {
    if (cfg == nullptr || out == nullptr) {
        return -1;
    }
    memset(out, 0, sizeof(*out));

    const char *default_paths[1] = {"."};
    char *const *paths =
        (cfg->path_count > 0 && cfg->paths != nullptr) ? cfg->paths : (char *const *)default_paths;
    size_t op_count = (cfg->path_count > 0 && cfg->paths != nullptr) ? cfg->path_count : 1u;

    out->roots = (cdu_root_sum_t *)calloc(op_count, sizeof(cdu_root_sum_t));
    if (out->roots == nullptr) {
        return -1;
    }
    out->root_count = op_count;

    cdu_scan_ctx_t ctx;
    if (!scan_ctx_init(&ctx, cfg, true, op_count, nullptr)) {
        free(out->roots);
        out->roots = nullptr;
        out->root_count = 0;
        return -1;
    }
    preprobe_watched_file_ops(&ctx, paths, op_count);

    for (size_t i = 0; i < op_count; ++i) {
        cdu_root_sum_t *rs = &out->roots[i];
        cdu_root_probe_t rp;
        if (!probe_root_operand(&ctx, paths[i], &rp)) {
            out->had_error = true;
            out->total_errors++;
            continue;
        }
        rs->path = rp.clean_path; // transfer ownership

        if (!rp.stat_ok) {
            rs->ok = false;
            rs->err_no = rp.stat_errno != 0 ? rp.stat_errno : ENOENT;
            out->had_error = true;
            out->total_errors++;
            emit_scan_error(&ctx, "access", rs->path, rs->err_no);
            continue;
        }

        if (rp.dup_skipped) {
            // Already counted in an earlier operand (GNU du / bdu parity)
            rs->ok = false;
            continue;
        }

        if (rp.skipped_root) {
            // Excluded root (--exclude-caches or --exclude-kernfs): 0 bytes, ok
            rs->ok = true;
            continue;
        }

        if (rp.info.kind != CDU_NODE_DIR) {
            // File / symlink / special operand
            rs->ok = true;
            rs->disk_bytes = rp.info.disk_bytes;
            rs->apparent_bytes = rp.info.apparent_bytes;
            rs->files = 1u;
            rs->dirs = 0;
            rs->inodes = 1u;
            rs->max_mtime = cfg->show_time ? rp.info.mtime : 0;
            continue;
        }

        if (!rp.open_ok) {
            // Unreadable root directory: count own disk/dir/inode + record error
            rs->ok = true;
            rs->err_no = rp.open_errno != 0 ? rp.open_errno : EACCES;
            rs->disk_bytes = rp.info.disk_bytes;
            rs->apparent_bytes = 0;
            rs->files = 0;
            rs->dirs = 1u;
            rs->inodes = 1u;
            rs->max_mtime = cfg->show_time ? rp.info.mtime : 0;
            out->had_error = true;
            out->total_errors++;
            emit_scan_error(&ctx, "read directory", rs->path, rs->err_no);
            continue;
        }

        // Reset per-worker accumulators before scanning this root directory
        uint32_t prev_spawned = atomic_load_explicit(&ctx.spawned_threads, memory_order_acquire);
        for (uint32_t wi = 0; wi < prev_spawned; ++wi) {
            worker_reset_accumulators(&ctx.workers[wi]);
        }
        // Destroy any non-0 workers from a previous operand before respawning cleanly
        for (uint32_t wi = 1u; wi < prev_spawned; ++wi) {
            worker_destroy(&ctx.workers[wi], ctx.max_threads > 1u);
        }
        atomic_store_explicit(&ctx.spawned_threads, 1u, memory_order_release);

        // Seed worker 0 with root directory's own stats
        ctx.workers[0].acc_disk_bytes = rp.info.disk_bytes;
        ctx.workers[0].acc_dirs = 1u;
        ctx.workers[0].acc_inodes = 1u;
        if (cfg->show_time) {
            worker_update_mtime(&ctx.workers[0], rp.info.mtime);
        }

        const char *job_path = rp.follow_root ? paths[i] : rp.clean_path;
        uint32_t job_plen = (uint32_t)strlen(job_path);
        uint32_t rel_off = job_plen;
        cdu_dir_job_t *rjob = alloc_dir_job(
            job_path, job_plen, "", 0, rel_off, 0, rp.info.dev, nullptr, 0, nullptr, true,
            rp.info.dev, rp.info.ino, false, 0, rp.follow_root, false, 0, 0, CDU_NO_NODE,
            CDU_NO_NODE, CDU_NO_NODE);
        if (rjob == nullptr) {
            out->had_error = true;
            out->total_errors++;
            rs->ok = false;
            rs->err_no = ENOMEM;
            continue;
        }

        scan_run_root_job(&ctx, rjob);

        // Merge per-worker accumulators ONCE at root completion!
        uint32_t used_workers = atomic_load_explicit(&ctx.spawned_threads, memory_order_acquire);
        uint64_t tot_disk = 0;
        uint64_t tot_app = 0;
        uint64_t tot_files = 0;
        uint64_t tot_dirs = 0;
        uint64_t tot_inodes = 0;
        uint64_t tot_errs = 0;
        int64_t max_mt = 0;
        bool has_mt = false;

        for (uint32_t wi = 0; wi < used_workers; ++wi) {
            const cdu_worker_t *w = &ctx.workers[wi];
            tot_disk = cdu_add_sat(tot_disk, w->acc_disk_bytes);
            tot_app = cdu_add_sat(tot_app, w->acc_apparent_bytes);
            tot_files = cdu_add_sat(tot_files, w->acc_files);
            tot_dirs = cdu_add_sat(tot_dirs, w->acc_dirs);
            tot_inodes = cdu_add_sat(tot_inodes, w->acc_inodes);
            tot_errs += w->acc_errors;
            if (w->acc_has_mtime && (!has_mt || w->acc_max_mtime > max_mt)) {
                has_mt = true;
                max_mt = w->acc_max_mtime;
            }
        }

        rs->ok = true;
        rs->disk_bytes = tot_disk;
        rs->apparent_bytes = tot_app;
        rs->files = tot_files;
        rs->dirs = tot_dirs;
        rs->inodes = tot_inodes;
        rs->max_mtime = has_mt ? max_mt : 0;
        out->total_errors += tot_errs;
        if (tot_errs > 0) {
            out->had_error = true;
        }
    }

    if (atomic_load_explicit(&ctx.had_error, memory_order_relaxed) != 0) {
        out->had_error = true;
    }

    scan_ctx_destroy(&ctx);
    return 0;
}

// -----------------------------------------------------------------------------
// Public API Engine 2: Full Flat-Arena Parallel Tree Scanner
// -----------------------------------------------------------------------------

typedef struct {
    char *path;
    size_t path_len;
    uint32_t root_dir_id;
    cdu_entry_info_t info;
    uint8_t flags;
    uint16_t err_no;
    bool keep;
} cdu_forest_root_rec_t;

static int cmp_top_cand_ptr(const cdu_top_cand_t *a, const cdu_top_cand_t *b, bool apparent) {
    uint64_t sz_a = apparent ? a->apparent_bytes : a->disk_bytes;
    return cmp_top_cand_raw(sz_a, a->name, a->name_len, a->rel_dir ? a->rel_dir : "", a->rel_dir_len,
                            b, apparent);
}

static size_t collect_global_top_cands(const cdu_worker_t *workers, uint32_t used_workers,
                                       bool use_syms, uint32_t max_k, bool apparent,
                                       const cdu_top_cand_t ***out_arr) {
    *out_arr = nullptr;
    if (max_k == 0u) {
        return 0;
    }
    size_t total = 0;
    for (uint32_t wi = 0; wi < used_workers; ++wi) {
        const cdu_top_list_t *list = use_syms ? &workers[wi].top_syms : &workers[wi].top_files;
        total += list->len;
    }
    if (total == 0) {
        return 0;
    }
    const cdu_top_cand_t **arr =
        (const cdu_top_cand_t **)malloc(total * sizeof(const cdu_top_cand_t *));
    if (arr == nullptr) {
        return 0;
    }
    size_t n = 0;
    for (uint32_t wi = 0; wi < used_workers; ++wi) {
        const cdu_top_list_t *list = use_syms ? &workers[wi].top_syms : &workers[wi].top_files;
        for (uint32_t i = 0; i < list->len; ++i) {
            arr[n++] = &list->items[i];
        }
    }
    // Heapsort (O(n log n), zero extra allocation; n <= max_k * workers)
    for (size_t i = n / 2u; i > 0; --i) {
        size_t root = i - 1u;
        while (root * 2u + 1u < n) {
            size_t child = root * 2u + 1u;
            size_t sw = root;
            if (cmp_top_cand_ptr(arr[sw], arr[child], apparent) < 0) {
                sw = child;
            }
            if (child + 1u < n && cmp_top_cand_ptr(arr[sw], arr[child + 1u], apparent) < 0) {
                sw = child + 1u;
            }
            if (sw == root) {
                break;
            }
            const cdu_top_cand_t *tmp = arr[root];
            arr[root] = arr[sw];
            arr[sw] = tmp;
            root = sw;
        }
    }
    for (size_t end = n; end > 1u; --end) {
        const cdu_top_cand_t *tmp = arr[0];
        arr[0] = arr[end - 1u];
        arr[end - 1u] = tmp;
        size_t root = 0;
        while (root * 2u + 1u < end - 1u) {
            size_t child = root * 2u + 1u;
            size_t sw = root;
            if (cmp_top_cand_ptr(arr[sw], arr[child], apparent) < 0) {
                sw = child;
            }
            if (child + 1u < end - 1u &&
                cmp_top_cand_ptr(arr[sw], arr[child + 1u], apparent) < 0) {
                sw = child + 1u;
            }
            if (sw == root) {
                break;
            }
            const cdu_top_cand_t *tmp2 = arr[root];
            arr[root] = arr[sw];
            arr[sw] = tmp2;
            root = sw;
        }
    }
    *out_arr = arr;
    return n < (size_t)max_k ? n : (size_t)max_k;
}

static int merge_workers_into_forest(cdu_scan_ctx_t *ctx, const cdu_forest_root_rec_t *root_recs,
                                     size_t root_rec_count, cdu_forest_t *out) {
    uint32_t total_dir_ids = atomic_load_explicit(&ctx->next_dir_id, memory_order_relaxed);
    uint32_t used_workers = atomic_load_explicit(&ctx->spawned_threads, memory_order_acquire);

    // 1. Build dir_excluded & dir_err side tables (only allocated when needed)
    uint8_t *dir_excl = nullptr;
    uint16_t *dir_err = nullptr;
    size_t total_excl = 0;
    size_t total_derr = 0;
    size_t total_local_nodes = 0;
    size_t total_sum_dirs = 0;
    size_t total_local_names = 0;

    for (uint32_t wi = 0; wi < used_workers; ++wi) {
        const cdu_worker_t *w = &ctx->workers[wi];
        total_excl += w->local_excl_len;
        total_derr += w->local_errs_len;
        total_local_nodes += w->local_nodes_len;
        total_sum_dirs += w->sum_dirs_len;
        total_local_names += w->local_names_len;
    }

    // Collect stream_summary Top-K winning files (at most 2 * summary_top_k items)
    const cdu_top_cand_t **win_files = nullptr;
    size_t win_files_cnt = 0;
    const cdu_top_cand_t **win_syms = nullptr;
    size_t win_syms_cnt = 0;
    size_t top_name_bytes = 0;

    if (ctx->stream_summary && ctx->summary_keep_files) {
        win_files_cnt = collect_global_top_cands(ctx->workers, used_workers, false,
                                                 ctx->summary_top_k, ctx->cfg->apparent,
                                                 &win_files);
        for (size_t i = 0; i < win_files_cnt; ++i) {
            top_name_bytes += (size_t)win_files[i]->name_len + 1u;
        }
        if (ctx->summary_split_syms) {
            win_syms_cnt = collect_global_top_cands(ctx->workers, used_workers, true,
                                                    ctx->summary_top_k, ctx->cfg->apparent,
                                                    &win_syms);
            for (size_t i = 0; i < win_syms_cnt; ++i) {
                top_name_bytes += (size_t)win_syms[i]->name_len + 1u;
            }
        }
    }

    if (total_excl > 0 && total_dir_ids > 0) {
        dir_excl = (uint8_t *)calloc(total_dir_ids, 1u);
        if (dir_excl != nullptr) {
            for (uint32_t wi = 0; wi < used_workers; ++wi) {
                const cdu_worker_t *w = &ctx->workers[wi];
                for (size_t k = 0; k < w->local_excl_len; ++k) {
                    uint32_t did = w->local_excl_dirs[k];
                    if (did < total_dir_ids) {
                        dir_excl[did] = 1u;
                    }
                }
            }
        }
    }

    if (total_derr > 0 && total_dir_ids > 0) {
        dir_err = (uint16_t *)calloc(total_dir_ids, sizeof(uint16_t));
        if (dir_err != nullptr) {
            for (uint32_t wi = 0; wi < used_workers; ++wi) {
                const cdu_worker_t *w = &ctx->workers[wi];
                for (size_t k = 0; k < w->local_errs_len; ++k) {
                    uint32_t did = w->local_errs[k].dir_id;
                    if (did < total_dir_ids) {
                        dir_err[did] = w->local_errs[k].err_no;
                    }
                }
            }
        }
    }

    uint32_t *dir_to_node = nullptr;
    if (total_dir_ids > 0) {
        dir_to_node = (uint32_t *)malloc((size_t)total_dir_ids * sizeof(uint32_t));
        if (dir_to_node == nullptr) {
            free(win_files);
            free(win_syms);
            free(dir_excl);
            free(dir_err);
            return -1;
        }
        for (uint32_t i = 0; i < total_dir_ids; ++i) {
            dir_to_node[i] = CDU_NO_NODE;
        }
    }

    // 2. Pre-size out->nodes and out->names in ONE contiguous allocation!
    size_t root_name_bytes = 0;
    size_t kept_roots = 0;
    for (size_t i = 0; i < root_rec_count; ++i) {
        if (root_recs[i].keep) {
            kept_roots++;
            root_name_bytes += root_recs[i].path_len + 1u;
        }
    }

    size_t need_nodes = (size_t)out->node_count + kept_roots + total_local_nodes + total_sum_dirs +
                        win_files_cnt + win_syms_cnt;
    size_t need_names = 0;
    if (need_nodes >= (size_t)(UINT32_MAX - 1u) ||
        ckd_add(&need_names, out->names_len, root_name_bytes) ||
        ckd_add(&need_names, need_names, total_local_names) ||
        ckd_add(&need_names, need_names, top_name_bytes) || need_names > (size_t)UINT32_MAX) {
        free(win_files);
        free(win_syms);
        free(dir_to_node);
        free(dir_excl);
        free(dir_err);
        return -1;
    }

    if (need_nodes > out->node_cap) {
        size_t ncap = out->node_cap ? (size_t)out->node_cap * 2u : 256u;
        if (ncap < need_nodes) {
            ncap = need_nodes;
        }
        cdu_node_t *nn = (cdu_node_t *)realloc(out->nodes, ncap * sizeof(cdu_node_t));
        if (nn == nullptr) {
            free(win_files);
            free(win_syms);
            free(dir_to_node);
            free(dir_excl);
            free(dir_err);
            return -1;
        }
        out->nodes = nn;
        out->node_cap = (uint32_t)ncap;
    }
    if (need_names > out->names_cap) {
        size_t ncap = out->names_cap ? out->names_cap * 2u : 4096u;
        if (ncap < need_names) {
            ncap = need_names;
        }
        char *nb = (char *)realloc(out->names, ncap);
        if (nb == nullptr) {
            free(win_files);
            free(win_syms);
            free(dir_to_node);
            free(dir_excl);
            free(dir_err);
            return -1;
        }
        out->names = nb;
        out->names_cap = ncap;
    }

    // 3. Emit root nodes first in operand order
    for (size_t i = 0; i < root_rec_count; ++i) {
        const cdu_forest_root_rec_t *rr = &root_recs[i];
        if (!rr->keep) {
            continue;
        }
        uint32_t idx = out->node_count++;
        uint32_t noff = (uint32_t)out->names_len;
        memcpy(out->names + noff, rr->path, rr->path_len);
        out->names[noff + rr->path_len] = '\0';
        out->names_len += rr->path_len + 1u;

        cdu_node_t *n = &out->nodes[idx];
        memset(n, 0, sizeof(*n));
        n->parent = CDU_NO_NODE;
        n->first_child = CDU_NO_NODE;
        n->next_sibling = CDU_NO_NODE;
        n->depth = 0;
        n->name_off = noff;
        n->name_len = (uint32_t)rr->path_len;
        n->disk_bytes = rr->info.disk_bytes;
        n->apparent_bytes = rr->info.apparent_bytes;
        n->dev = rr->info.dev;
        n->ino = rr->info.ino;
        n->mtime = rr->info.mtime;
        n->kind = rr->info.kind;
        n->flags = rr->flags;
        n->err_no = rr->err_no;

        if (rr->root_dir_id != CDU_NO_NODE && dir_to_node != nullptr &&
            rr->root_dir_id < total_dir_ids) {
            dir_to_node[rr->root_dir_id] = idx;
        }
        (void)cdu_forest_add_root(out, idx);
    }

    uint32_t non_root_start = out->node_count;

    // 4. Pass 1: copy all non-excluded worker nodes & build dir_to_node map (freeing per-worker
    //    scratch immediately as each worker is consumed to minimize peak RSS!)
    for (uint32_t wi = 0; wi < used_workers; ++wi) {
        cdu_worker_t *w = &ctx->workers[wi];
        for (size_t k = 0; k < w->local_nodes_len; ++k) {
            const cdu_local_node_t *ln = &w->local_nodes[k];
            if (dir_excl != nullptr && ln->self_dir_id != CDU_NO_NODE &&
                ln->self_dir_id < total_dir_ids && dir_excl[ln->self_dir_id] != 0) {
                continue;
            }
            if (dir_excl != nullptr && ln->parent_dir_id < total_dir_ids &&
                dir_excl[ln->parent_dir_id] != 0) {
                continue;
            }

            uint32_t idx = out->node_count++;
            uint32_t noff = (uint32_t)out->names_len;
            memcpy(out->names + noff, w->local_names + ln->name_off, ln->name_len);
            out->names[noff + ln->name_len] = '\0';
            out->names_len += (size_t)ln->name_len + 1u;

            cdu_node_t *n = &out->nodes[idx];
            memset(n, 0, sizeof(*n));
            n->parent = ln->parent_dir_id; // resolved in Pass 2
            n->first_child = CDU_NO_NODE;
            n->next_sibling = CDU_NO_NODE;
            n->depth = ln->depth;
            n->name_off = noff;
            n->name_len = ln->name_len;
            n->disk_bytes = ln->disk_bytes;
            n->apparent_bytes = ln->apparent_bytes;
            n->dev = ln->dev;
            n->ino = ln->ino;
            n->mtime = ln->mtime;
            n->kind = ln->kind;
            n->flags = ln->flags;
            n->err_no = ln->err_no;

            if (ln->self_dir_id != CDU_NO_NODE && dir_to_node != nullptr &&
                ln->self_dir_id < total_dir_ids) {
                dir_to_node[ln->self_dir_id] = idx;
                if (dir_err != nullptr && dir_err[ln->self_dir_id] != 0) {
                    n->flags |= CDU_NF_ERROR;
                    n->err_no = dir_err[ln->self_dir_id];
                }
            }
        }
        free(w->local_nodes);
        w->local_nodes = nullptr;
        w->local_nodes_len = 0;
        w->local_nodes_cap = 0;

        for (size_t k = 0; k < w->sum_dirs_len; ++k) {
            const cdu_sum_dir_t *sd = &w->sum_dirs[k];
            uint32_t idx = out->node_count++;
            uint32_t noff = (uint32_t)out->names_len;
            memcpy(out->names + noff, w->local_names + sd->name_off, sd->name_len);
            out->names[noff + sd->name_len] = '\0';
            out->names_len += (size_t)sd->name_len + 1u;

            cdu_node_t *n = &out->nodes[idx];
            memset(n, 0, sizeof(*n));
            n->parent = sd->parent_dir_id; // resolved in Pass 2
            n->first_child = CDU_NO_NODE;
            n->next_sibling = CDU_NO_NODE;
            n->depth = sd->depth;
            n->name_off = noff;
            n->name_len = sd->name_len;
            n->sub_disk_bytes = sd->disk_bytes;
            n->sub_apparent_bytes = sd->apparent_bytes;
            n->sub_files = (uint64_t)sd->files;
            n->sub_dirs = (uint64_t)sd->dirs;
            n->sub_inodes = (uint64_t)sd->inodes;
            int64_t mt = (sd->max_mtime != INT64_MIN) ? sd->max_mtime : 0;
            n->mtime = mt;
            n->sub_mtime = mt;
            n->kind = CDU_NODE_DIR;
            n->flags = (uint8_t)(sd->flags | CDU_NF_SEEDED);
            n->err_no = sd->err_no;

            if (sd->dir_id != CDU_NO_NODE && dir_to_node != nullptr && sd->dir_id < total_dir_ids) {
                dir_to_node[sd->dir_id] = idx;
            }
        }
        free(w->sum_dirs);
        w->sum_dirs = nullptr;
        w->sum_dirs_len = 0;
        w->sum_dirs_cap = 0;

        free(w->local_names);
        w->local_names = nullptr;
        w->local_names_len = 0;
        w->local_names_cap = 0;
    }

    // 4b. Stream-summary merge: apply per-directory accumulators, insert Top-K winners, merge exts
    if (ctx->stream_summary && dir_to_node != nullptr) {
        uint64_t total_acc_file_rows = 0;
        for (uint32_t wi = 0; wi < used_workers; ++wi) {
            cdu_worker_t *w = &ctx->workers[wi];
            total_acc_file_rows = cdu_add_sat(total_acc_file_rows, w->acc_file_rows);
            for (size_t k = 0; k < w->local_dir_accs_len; ++k) {
                const cdu_local_dir_acc_t *a = &w->local_dir_accs[k];
                if (a->dir_id >= total_dir_ids) {
                    continue;
                }
                if (dir_excl != nullptr && dir_excl[a->dir_id] != 0) {
                    continue;
                }
                uint32_t nidx = dir_to_node[a->dir_id];
                if (nidx == CDU_NO_NODE || nidx >= out->node_count) {
                    continue;
                }
                cdu_node_t *dn = &out->nodes[nidx];
                if ((dn->flags & CDU_NF_SEEDED) == 0) {
                    dn->flags |= CDU_NF_SEEDED;
                    dn->sub_mtime = dn->mtime;
                }
                dn->sub_disk_bytes = cdu_add_sat(dn->sub_disk_bytes, a->disk_bytes);
                dn->sub_apparent_bytes = cdu_add_sat(dn->sub_apparent_bytes, a->apparent_bytes);
                dn->sub_files = cdu_add_sat(dn->sub_files, (uint64_t)a->files);
                dn->sub_dirs = cdu_add_sat(dn->sub_dirs, (uint64_t)a->dirs);
                dn->sub_inodes = cdu_add_sat(dn->sub_inodes, (uint64_t)a->inodes);
                if (a->max_mtime != INT64_MIN && a->max_mtime > dn->sub_mtime) {
                    dn->sub_mtime = a->max_mtime;
                }
            }
            free(w->local_dir_accs);
            w->local_dir_accs = nullptr;
            w->local_dir_accs_len = 0;
            w->local_dir_accs_cap = 0;
        }

        uint64_t inserted_top = 0;
        const cdu_top_cand_t **lists[2] = {win_files, win_syms};
        size_t counts[2] = {win_files_cnt, win_syms_cnt};
        for (int li = 0; li < 2; ++li) {
            for (size_t k = 0; k < counts[li]; ++k) {
                const cdu_top_cand_t *c = lists[li][k];
                if (c->parent_dir_id >= total_dir_ids) {
                    continue;
                }
                if (dir_excl != nullptr && dir_excl[c->parent_dir_id] != 0) {
                    continue;
                }
                uint32_t pnode = dir_to_node[c->parent_dir_id];
                if (pnode == CDU_NO_NODE || pnode >= out->node_count) {
                    continue;
                }

                // Subtract promoted winner from parent's seeded totals so finalize won't double-count
                cdu_node_t *pn = &out->nodes[pnode];
                if (pn->flags & CDU_NF_SEEDED) {
                    pn->sub_disk_bytes = (pn->sub_disk_bytes >= c->disk_bytes)
                                             ? (pn->sub_disk_bytes - c->disk_bytes)
                                             : 0ULL;
                    pn->sub_apparent_bytes = (pn->sub_apparent_bytes >= c->apparent_bytes)
                                                 ? (pn->sub_apparent_bytes - c->apparent_bytes)
                                                 : 0ULL;
                    if (pn->sub_files > 0) {
                        pn->sub_files--;
                    }
                    if (pn->sub_inodes > 0) {
                        pn->sub_inodes--;
                    }
                }

                uint32_t idx = out->node_count++;
                uint32_t noff = (uint32_t)out->names_len;
                memcpy(out->names + noff, c->name, c->name_len);
                out->names[noff + c->name_len] = '\0';
                out->names_len += (size_t)c->name_len + 1u;

                cdu_node_t *n = &out->nodes[idx];
                memset(n, 0, sizeof(*n));
                n->parent = c->parent_dir_id; // resolved in Pass 2
                n->first_child = CDU_NO_NODE;
                n->next_sibling = CDU_NO_NODE;
                n->depth = c->depth;
                n->name_off = noff;
                n->name_len = c->name_len;
                n->disk_bytes = c->disk_bytes;
                n->apparent_bytes = c->apparent_bytes;
                n->dev = c->dev;
                n->ino = c->ino;
                n->mtime = c->mtime;
                n->kind = c->kind;
                n->flags = CDU_NF_NONE;
                n->err_no = 0;
                inserted_top++;
            }
        }

        if (ctx->summary_count_file_rows && total_acc_file_rows >= inserted_top) {
            out->summary_extra_file_rows =
                cdu_add_sat(out->summary_extra_file_rows, total_acc_file_rows - inserted_top);
        }

        if (ctx->summary_collect_ext && root_rec_count == 1u &&
            root_recs[0].root_dir_id != CDU_NO_NODE) {
            cdu_wext_tab_t merged = {0};
            for (uint32_t wi = 0; wi < used_workers; ++wi) {
                const cdu_wext_tab_t *wt = &ctx->workers[wi].ext_tab;
                for (size_t k = 0; k < wt->count; ++k) {
                    const cdu_wext_entry_t *e = &wt->entries[k];
                    wext_tab_add_n(&merged, wt->arena.data + e->ext_off, e->ext_len, e->bytes,
                                   e->count);
                }
            }
            if (merged.count > 0) {
                cdu_ext_stat_t *arr =
                    (cdu_ext_stat_t *)calloc(merged.count, sizeof(cdu_ext_stat_t));
                if (arr != nullptr) {
                    size_t out_n = 0;
                    for (size_t k = 0; k < merged.count; ++k) {
                        const cdu_wext_entry_t *e = &merged.entries[k];
                        char *s = (char *)malloc((size_t)e->ext_len + 1u);
                        if (s == nullptr) {
                            continue;
                        }
                        memcpy(s, merged.arena.data + e->ext_off, e->ext_len);
                        s[e->ext_len] = '\0';
                        arr[out_n++] = (cdu_ext_stat_t){
                            .ext = s,
                            .ext_len = e->ext_len,
                            .bytes = e->bytes,
                            .count = e->count,
                        };
                    }
                    out->pre_exts = arr;
                    out->pre_ext_count = out_n;
                }
            }
            out->has_pre_exts = true;
            wext_tab_destroy(&merged);
        }
    }

    free(win_files);
    free(win_syms);

    // 5. Pass 2: resolve parent indices & link children (cdu_forest_finalize sorts deterministically)
    uint32_t total_nodes = out->node_count;
    for (uint32_t idx = non_root_start; idx < total_nodes; ++idx) {
        uint32_t pdid = out->nodes[idx].parent;
        uint32_t pnode = (dir_to_node != nullptr && pdid < total_dir_ids) ? dir_to_node[pdid]
                                                                          : CDU_NO_NODE;
        out->nodes[idx].parent = pnode;
        if (pnode == CDU_NO_NODE || pnode >= total_nodes) {
            continue;
        }
        out->nodes[idx].next_sibling = out->nodes[pnode].first_child;
        out->nodes[pnode].first_child = idx;
    }

    free(dir_to_node);
    free(dir_excl);
    free(dir_err);
    return 0;
}

int cdu_scan_forest(const cdu_config_t *cfg, cdu_forest_t *out, cdu_progress_t *progress) {
    if (cfg == nullptr || out == nullptr) {
        return -1;
    }

    const char *default_paths[1] = {"."};
    char *const *paths =
        (cfg->path_count > 0 && cfg->paths != nullptr) ? cfg->paths : (char *const *)default_paths;
    size_t op_count = (cfg->path_count > 0 && cfg->paths != nullptr) ? cfg->path_count : 1u;

    cdu_scan_ctx_t ctx;
    if (!scan_ctx_init(&ctx, cfg, false, op_count, progress)) {
        if (progress != nullptr) {
            atomic_store_explicit(&progress->done, true, memory_order_release);
        }
        return -1;
    }
    preprobe_watched_file_ops(&ctx, paths, op_count);

    for (size_t i = 0; i < op_count; ++i) {
        if (CDU_UNLIKELY(scan_cancelled(&ctx))) {
            break;
        }
        cdu_root_probe_t rp;
        if (!probe_root_operand(&ctx, paths[i], &rp)) {
            out->had_error = true;
            out->total_errors++;
            continue;
        }

        cdu_forest_root_rec_t rr = {0};
        rr.path = rp.clean_path;
        rr.path_len = rp.clean_len;
        rr.root_dir_id = CDU_NO_NODE;
        rr.info = rp.info;

        if (!rp.stat_ok) {
            rr.keep = true;
            rr.info.kind = CDU_NODE_OTHER;
            rr.info.disk_bytes = 0;
            rr.info.apparent_bytes = 0;
            rr.info.dev = 0;
            rr.info.ino = 0;
            rr.info.mtime = 0;
            rr.flags = CDU_NF_ROOT | CDU_NF_ERROR;
            rr.err_no = (uint16_t)(rp.stat_errno != 0 ? rp.stat_errno : ENOENT);
            out->had_error = true;
            out->total_errors++;
            if (progress != nullptr) {
                atomic_fetch_add_explicit(&progress->errors, 1u, memory_order_relaxed);
            }
            emit_scan_error(&ctx, "access", rr.path, rr.err_no);
            if (merge_workers_into_forest(&ctx, &rr, 1u, out) != 0) {
                out->had_error = true;
            }
            free(rr.path);
            continue;
        }

        if (rp.dup_skipped) {
            // Already counted in an earlier operand
            free(rr.path);
            continue;
        }

        if (rp.skipped_root) {
            rr.keep = true;
            rr.info.disk_bytes = 0;
            rr.info.apparent_bytes = 0;
            rr.flags = CDU_NF_ROOT | CDU_NF_EXCLUDED;
            if (merge_workers_into_forest(&ctx, &rr, 1u, out) != 0) {
                out->had_error = true;
            }
            free(rr.path);
            continue;
        }

        if (rp.info.kind != CDU_NODE_DIR) {
            rr.keep = true;
            rr.flags = CDU_NF_ROOT;
            if (!cfg->count_links && (ctx.multi_operand || rp.info.nlink > 1u ||
                                      cfg->symlink_mode == CDU_SYMLINK_ALL)) {
                rr.flags |= CDU_NF_HARDLINK;
            }
            if (progress != nullptr) {
                atomic_fetch_add_explicit(&progress->disk_bytes, rp.info.disk_bytes,
                                          memory_order_relaxed);
                atomic_fetch_add_explicit(&progress->apparent_bytes, rp.info.apparent_bytes,
                                          memory_order_relaxed);
                atomic_fetch_add_explicit(&progress->files, 1u, memory_order_relaxed);
            }
            if (merge_workers_into_forest(&ctx, &rr, 1u, out) != 0) {
                out->had_error = true;
            }
            free(rr.path);
            continue;
        }

        if (!rp.open_ok) {
            rr.keep = true;
            rr.flags = CDU_NF_ROOT | CDU_NF_ERROR;
            rr.err_no = (uint16_t)(rp.open_errno != 0 ? rp.open_errno : EACCES);
            out->had_error = true;
            out->total_errors++;
            if (progress != nullptr) {
                atomic_fetch_add_explicit(&progress->disk_bytes, rp.info.disk_bytes,
                                          memory_order_relaxed);
                atomic_fetch_add_explicit(&progress->dirs, 1u, memory_order_relaxed);
                atomic_fetch_add_explicit(&progress->errors, 1u, memory_order_relaxed);
            }
            emit_scan_error(&ctx, "read directory", rr.path, rr.err_no);
            if (merge_workers_into_forest(&ctx, &rr, 1u, out) != 0) {
                out->had_error = true;
            }
            free(rr.path);
            continue;
        }

        // Valid readable root directory
        uint32_t rdid = atomic_fetch_add_explicit(&ctx.next_dir_id, 1u, memory_order_relaxed);
        rr.keep = true;
        rr.root_dir_id = rdid;
        rr.flags = CDU_NF_ROOT;
        if (progress != nullptr) {
            atomic_fetch_add_explicit(&progress->disk_bytes, rp.info.disk_bytes,
                                      memory_order_relaxed);
            atomic_fetch_add_explicit(&progress->dirs, 1u, memory_order_relaxed);
        }

        const char *job_path = rp.follow_root ? paths[i] : rp.clean_path;
        uint32_t job_plen = (uint32_t)strlen(job_path);
        cdu_dir_job_t *rjob = alloc_dir_job(
            job_path, job_plen, "", 0, job_plen, 0, rp.info.dev, nullptr, 0, nullptr, true,
            rp.info.dev, rp.info.ino, false, 0, rp.follow_root, false, 0, 0, rdid, rdid,
            CDU_NO_NODE);
        if (rjob == nullptr) {
            out->had_error = true;
            out->total_errors++;
            rr.flags |= CDU_NF_ERROR;
            rr.err_no = ENOMEM;
            if (merge_workers_into_forest(&ctx, &rr, 1u, out) != 0) {
                out->had_error = true;
            }
            free(rr.path);
            continue;
        }

        scan_run_root_job(&ctx, rjob);

        uint32_t used_workers = atomic_load_explicit(&ctx.spawned_threads, memory_order_acquire);
        for (uint32_t wi = 0; wi < used_workers; ++wi) {
            cdu_worker_t *w = &ctx.workers[wi];
            out->total_errors += w->acc_errors;
            w->acc_errors = 0;
            // Free syscall & scratch buffers BEFORE merging into out->nodes to keep peak RSS low!
            free(w->dir_buf);
            w->dir_buf = nullptr;
            w->dir_buf_cap = 0;
            free(w->dir_buf2);
            w->dir_buf2 = nullptr;
            w->dir_buf2_cap = 0;
            free(w->big_dir_buf);
            w->big_dir_buf = nullptr;
            w->big_dir_cap = 0;
            free(w->subs);
            w->subs = nullptr;
            w->subs_cap = 0;
            w->num_subs = 0;
            free(w->sub_names);
            w->sub_names = nullptr;
            w->sub_names_cap = 0;
            w->sub_names_len = 0;
            free(w->cur_path);
            w->cur_path = nullptr;
            w->cur_path_cap = 0;
            free(w->excl_scratch);
            w->excl_scratch = nullptr;
            w->excl_scratch_cap = 0;
            anc_vec_destroy(&w->anc);
            if (op_count == 1u && ctx.max_threads > 1u) {
                cdu_deque_destroy(&w->deque);
            }
        }

        if (merge_workers_into_forest(&ctx, &rr, 1u, out) != 0) {
            out->had_error = true;
        }
        free(rr.path);

        // Release worker local buffers before next operand
        for (uint32_t wi = 0; wi < used_workers; ++wi) {
            cdu_worker_t *w = &ctx.workers[wi];
            w->local_nodes_len = 0;
            w->local_names_len = 0;
            w->local_errs_len = 0;
            w->local_excl_len = 0;
            if (wi > 0) {
                worker_destroy(w, ctx.max_threads > 1u);
            }
        }
        atomic_store_explicit(&ctx.spawned_threads, 1u, memory_order_release);
        atomic_store_explicit(&ctx.next_dir_id, 0u, memory_order_release);
    }

    if (atomic_load_explicit(&ctx.had_error, memory_order_relaxed) != 0 || out->total_errors > 0) {
        out->had_error = true;
    }

    bool cancelled = scan_cancelled(&ctx);
    scan_ctx_destroy(&ctx);

    if (!cancelled) {
        out->trust_hardlink_flag = (op_count == 1u);
        cdu_forest_finalize(out, cfg->count_links);
    }
    if (progress != nullptr) {
        atomic_store_explicit(&progress->done, true, memory_order_release);
    }
    return 0;
}
