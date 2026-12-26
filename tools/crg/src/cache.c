#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include "cache.h"

#include "ignore.h"
#include "search.h"
#include "simd.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <pthread/qos.h>
#include <sys/attr.h>
#include <sys/sysctl.h>
#include <sys/vnode.h>
#endif

extern crg_ign_decision_t crg_ignore_eval(const crg_ignore_ctx_t *ictx,
                                          const crg_ignore_frame_t *frame, const char *rel_path,
                                          size_t rel_len, const char *name, size_t name_len,
                                          bool is_dir);
extern bool crg_ignore_can_whitelist(const crg_ignore_ctx_t *ictx,
                                     const crg_ignore_frame_t *frame);

// -----------------------------------------------------------------------------
// Compact mmap'd Binary Trigram Index Format (CRGIDX01)
// -----------------------------------------------------------------------------

constexpr uint64_t CRG_IDX_MAGIC = 0x3130584449475243ULL;   // "CRGIDX01"
constexpr uint64_t CRG_IDX_TRAILER = 0x3130444E45475243ULL; // "CRGEND01"
constexpr uint32_t CRG_IDX_VERSION = 1u;

constexpr uint32_t CRG_IDX_F_BINARY = 1u << 0;      // NUL byte in first 8 KiB
constexpr uint32_t CRG_IDX_F_ALWAYS_SCAN = 1u << 1; // skipped trigram extraction (huge/noisy)

constexpr uint32_t CRG_IDX_MAX_FILE_TRIGRAMS = 65536u;
constexpr uint64_t CRG_IDX_MAX_INDEX_FILE_SIZE = 8ULL * 1024ULL * 1024ULL; // >8 MiB -> ALWAYS_SCAN
constexpr uint32_t CRG_IDX_MAX_WORKERS = 12u;
constexpr uint32_t CRG_IDX_EMPTY_SLOT = UINT32_MAX;

typedef struct {
    uint64_t magic;
    uint32_t version;
    uint32_t scope_flags;
    uint64_t header_checksum;
    uint64_t file_size;
    uint64_t root_hash;
    uint32_t num_files;
    uint32_t num_dirs;
    uint32_t num_ignore_files;
    uint32_t num_trigrams;
    uint32_t hash_cap; // power of 2 (>= 2 * num_files)
    uint32_t special_flags_mask; // OR of all file flags in index (fast skip when 0)
    uint64_t files_off;
    uint64_t dirs_off;
    uint64_t ignore_files_off;
    uint64_t paths_off;
    uint64_t paths_len;
    uint64_t hash_tab_off;
    uint64_t prefix_off;    // uint32_t[65537]
    uint64_t trigrams_off;  // uint32_t[num_trigrams]
    uint64_t post_offs_off; // uint64_t[num_trigrams + 1]
    uint64_t postings_off;
    uint64_t postings_len;
} crg_idx_header_t;

typedef struct {
    uint64_t size;
    int64_t mtime_sec;
    int64_t mtime_nsec;
    uint64_t ino;
    uint64_t path_hash;
    uint32_t path_off;
    uint32_t path_len;
    uint32_t name_off; // offset inside rel_path where basename begins
    uint32_t flags;
} crg_idx_file_t;

typedef struct {
    int64_t mtime_sec;
    int64_t mtime_nsec;
    uint64_t ino;
    uint32_t path_off;
    uint32_t path_len;
    uint32_t first_file;
    uint32_t file_count;
} crg_idx_dir_t;

typedef struct {
    uint64_t size;
    int64_t mtime_sec;
    int64_t mtime_nsec;
    uint64_t ino;
    uint32_t path_off;
    uint32_t path_len;
} crg_idx_ign_t;

typedef struct {
    uint64_t magic;
    uint64_t check;
} crg_idx_trailer_t;

typedef struct {
    const uint8_t *base;
    size_t size;
    const crg_idx_header_t *hdr;
    const crg_idx_file_t *files;
    const crg_idx_dir_t *dirs;
    const crg_idx_ign_t *ign_files;
    const char *paths;
    const uint32_t *hash_tab;
    const uint32_t *prefix;
    const uint32_t *trigrams;
    const uint64_t *post_offs;
    const uint8_t *postings;
} crg_idx_view_t;

static inline uint64_t align8(uint64_t v) {
    return (v + 7ULL) & ~7ULL;
}

static inline uint32_t next_pow2_u32(uint32_t v) {
    if (v <= 8u) {
        return 8u;
    }
    v--;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    return v + 1u;
}

static uint32_t cache_thread_count(const crg_config_t *cfg) {
    if (cfg->threads > 0) {
        return (cfg->threads > CRG_IDX_MAX_WORKERS) ? CRG_IDX_MAX_WORKERS : cfg->threads;
    }
    long ncpu = 1;
#if defined(__APPLE__)
    int32_t logical_cpu = 0;
    size_t sz = sizeof(logical_cpu);
    if (sysctlbyname("hw.logicalcpu", &logical_cpu, &sz, nullptr, 0) == 0 && logical_cpu > 0) {
        ncpu = (long)logical_cpu;
    } else {
        ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    }
#else
    ncpu = sysconf(_SC_NPROCESSORS_ONLN);
#endif
    if (ncpu < 1) {
        ncpu = 1;
    }
    if ((uint64_t)ncpu > (uint64_t)CRG_IDX_MAX_WORKERS) {
        return CRG_IDX_MAX_WORKERS;
    }
    return (uint32_t)ncpu;
}

static inline void stat_extract_mtime(const struct stat *st, int64_t *sec_out, int64_t *nsec_out) {
#if defined(__APPLE__)
    *sec_out = (int64_t)st->st_mtimespec.tv_sec;
    *nsec_out = (int64_t)st->st_mtimespec.tv_nsec;
#elif defined(__linux__)
    *sec_out = (int64_t)st->st_mtim.tv_sec;
    *nsec_out = (int64_t)st->st_mtim.tv_nsec;
#else
    *sec_out = (int64_t)st->st_mtime;
    *nsec_out = 0;
#endif
}

static uint64_t compute_header_checksum(const crg_idx_header_t *hdr) {
    crg_idx_header_t copy = *hdr;
    copy.header_checksum = 0;
    return crg_hash_bytes((const char *)&copy, sizeof(copy));
}

// -----------------------------------------------------------------------------
// Delta-Varint (LEB128) Posting List Codec
// -----------------------------------------------------------------------------

size_t crg_cache_encode_postings(const uint32_t *fids, size_t count, uint8_t *dst) {
    size_t w = 0;
    uint32_t prev = 0;
    for (size_t i = 0; i < count; ++i) {
        uint32_t fid = fids[i];
        uint32_t delta = (i == 0) ? fid : (fid - prev);
        prev = fid;
        while (delta >= 0x80u) {
            dst[w++] = (uint8_t)((delta & 0x7Fu) | 0x80u);
            delta >>= 7;
        }
        dst[w++] = (uint8_t)delta;
    }
    return w;
}

bool crg_cache_decode_postings(const uint8_t *src, size_t src_len, uint32_t num_files,
                               uint32_t **out_fids, size_t *out_count, size_t *out_cap) {
    size_t count = 0;
    uint32_t cur = 0;
    size_t pos = 0;
    while (pos < src_len) {
        uint32_t delta = 0;
        uint32_t shift = 0;
        bool terminated = false;
        while (pos < src_len) {
            uint8_t b = src[pos++];
            if (shift >= 32u) {
                return false;
            }
            delta |= (uint32_t)(b & 0x7Fu) << shift;
            if ((b & 0x80u) == 0) {
                terminated = true;
                break;
            }
            shift += 7u;
        }
        if (!terminated) {
            return false;
        }
        uint32_t next_fid = 0;
        if (count == 0) {
            next_fid = delta;
        } else {
            if (delta == 0 || ckd_add(&next_fid, cur, delta)) {
                return false;
            }
        }
        if (next_fid >= num_files) {
            return false;
        }
        cur = next_fid;
        if (count >= *out_cap) {
            size_t ncap = (*out_cap == 0) ? 256u : (*out_cap * 2u);
            if (ncap < count + 1u) {
                ncap = count + 1u;
            }
            uint32_t *nf = (uint32_t *)realloc(*out_fids, ncap * sizeof(uint32_t));
            if (nf == nullptr) {
                return false;
            }
            *out_fids = nf;
            *out_cap = ncap;
        }
        (*out_fids)[count++] = cur;
    }
    *out_count = count;
    return true;
}

// -----------------------------------------------------------------------------
// Validation & View Initialization
// -----------------------------------------------------------------------------

static bool check_range(uint64_t off, uint64_t len, uint64_t total) {
    uint64_t end = 0;
    return !ckd_add(&end, off, len) && end <= total;
}

static bool idx_view_init(const void *data, size_t size, uint64_t expected_root_hash,
                          uint32_t expected_scope_flags, crg_idx_view_t *v) {
    if (data == nullptr || size < sizeof(crg_idx_header_t) + sizeof(crg_idx_trailer_t)) {
        return false;
    }
    const uint8_t *base = (const uint8_t *)data;
    crg_idx_header_t hdr;
    memcpy(&hdr, base, sizeof(hdr));

    if (hdr.magic != CRG_IDX_MAGIC || hdr.version != CRG_IDX_VERSION ||
        hdr.scope_flags != expected_scope_flags || hdr.root_hash != expected_root_hash ||
        hdr.file_size != (uint64_t)size) {
        return false;
    }
    if (hdr.header_checksum != compute_header_checksum(&hdr)) {
        return false;
    }
    crg_idx_trailer_t tr;
    memcpy(&tr, base + size - sizeof(tr), sizeof(tr));
    if (tr.magic != CRG_IDX_TRAILER || tr.check != (hdr.header_checksum ^ hdr.file_size)) {
        return false;
    }

    if (hdr.hash_cap < 8u || (hdr.hash_cap & (hdr.hash_cap - 1u)) != 0 ||
        hdr.hash_cap <= hdr.num_files) {
        return false;
    }
    if ((hdr.files_off & 7ULL) != 0 || (hdr.dirs_off & 7ULL) != 0 ||
        (hdr.ignore_files_off & 7ULL) != 0 || (hdr.hash_tab_off & 3ULL) != 0 ||
        (hdr.prefix_off & 3ULL) != 0 || (hdr.trigrams_off & 3ULL) != 0 ||
        (hdr.post_offs_off & 7ULL) != 0) {
        return false;
    }

    uint64_t body_limit = (uint64_t)size - sizeof(crg_idx_trailer_t);
    if (!check_range(hdr.files_off, (uint64_t)hdr.num_files * sizeof(crg_idx_file_t), body_limit) ||
        !check_range(hdr.dirs_off, (uint64_t)hdr.num_dirs * sizeof(crg_idx_dir_t), body_limit) ||
        !check_range(hdr.ignore_files_off, (uint64_t)hdr.num_ignore_files * sizeof(crg_idx_ign_t),
                     body_limit) ||
        !check_range(hdr.paths_off, hdr.paths_len, body_limit) ||
        !check_range(hdr.hash_tab_off, (uint64_t)hdr.hash_cap * sizeof(uint32_t), body_limit) ||
        !check_range(hdr.prefix_off, 65537ULL * sizeof(uint32_t), body_limit) ||
        !check_range(hdr.trigrams_off, (uint64_t)hdr.num_trigrams * sizeof(uint32_t), body_limit) ||
        !check_range(hdr.post_offs_off, ((uint64_t)hdr.num_trigrams + 1ULL) * sizeof(uint64_t),
                     body_limit) ||
        !check_range(hdr.postings_off, hdr.postings_len, body_limit)) {
        return false;
    }

    if (hdr.paths_len > 0 && base[hdr.paths_off + hdr.paths_len - 1u] != '\0') {
        return false;
    }

    v->base = base;
    v->size = size;
    v->hdr = (const crg_idx_header_t *)base;
    v->files = (const crg_idx_file_t *)(base + hdr.files_off);
    v->dirs = (const crg_idx_dir_t *)(base + hdr.dirs_off);
    v->ign_files = (const crg_idx_ign_t *)(base + hdr.ignore_files_off);
    v->paths = (const char *)(base + hdr.paths_off);
    v->hash_tab = (const uint32_t *)(base + hdr.hash_tab_off);
    v->prefix = (const uint32_t *)(base + hdr.prefix_off);
    v->trigrams = (const uint32_t *)(base + hdr.trigrams_off);
    v->post_offs = (const uint64_t *)(base + hdr.post_offs_off);
    v->postings = base + hdr.postings_off;

    if (v->prefix[0] != 0 || v->prefix[65536] != hdr.num_trigrams) {
        return false;
    }
    if (v->post_offs[0] != 0 || v->post_offs[hdr.num_trigrams] != hdr.postings_len) {
        return false;
    }

    // Individual dir/file/ignore path offsets are bounds-checked lazily on access so warm queries
    // stay O(1) without faulting in all file table pages sequentially on thread 0.
    return true;
}

bool crg_cache_validate_blob(const void *data, size_t size, uint64_t expected_root_hash,
                             uint32_t expected_scope_flags) {
    crg_idx_view_t v;
    return idx_view_init(data, size, expected_root_hash, expected_scope_flags, &v);
}

// Lookup relative path in mmap'd open-addressing hash table -> file_id or UINT32_MAX
static uint32_t idx_lookup_file(const crg_idx_view_t *v, const char *rel_path, size_t rel_len) {
    uint64_t h = crg_hash_bytes(rel_path, rel_len);
    uint32_t mask = v->hdr->hash_cap - 1u;
    uint32_t slot = (uint32_t)h & mask;
    for (uint32_t step = 0; step < v->hdr->hash_cap; ++step) {
        uint32_t fid = v->hash_tab[slot];
        if (fid == CRG_IDX_EMPTY_SLOT) {
            return CRG_IDX_EMPTY_SLOT;
        }
        if (fid < v->hdr->num_files) {
            const crg_idx_file_t *f = &v->files[fid];
            if (f->path_hash == h && f->path_len == rel_len &&
                memcmp(v->paths + f->path_off, rel_path, rel_len) == 0) {
                return fid;
            }
        }
        slot = (slot + 1u) & mask;
    }
    return CRG_IDX_EMPTY_SLOT;
}

// Lookup exact 24-bit trigram -> index in [0..num_trigrams) or UINT32_MAX
static uint32_t idx_lookup_trigram(const crg_idx_view_t *v, uint32_t tri) {
    uint32_t pfx = tri >> 8;
    uint32_t lo = v->prefix[pfx];
    uint32_t hi = v->prefix[pfx + 1u];
    if (lo > hi || hi > v->hdr->num_trigrams) {
        return UINT32_MAX;
    }
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        uint32_t cur = v->trigrams[mid];
        if (cur == tri) {
            return mid;
        }
        if (cur < tri) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return UINT32_MAX;
}

// -----------------------------------------------------------------------------
// Cache Path Resolution & Directory Creation
// -----------------------------------------------------------------------------

static bool mkdir_p(const char *dir) {
    char tmp[PATH_MAX];
    size_t len = strlen(dir);
    if (len == 0 || len >= sizeof(tmp)) {
        return false;
    }
    memcpy(tmp, dir, len + 1u);
    while (len > 1 && tmp[len - 1] == '/') {
        tmp[--len] = '\0';
    }
    for (char *p = tmp + 1; *p != '\0'; ++p) {
        if (*p == '/') {
            *p = '\0';
            if (mkdir(tmp, 0755) != 0 && errno != EEXIST) {
                return false;
            }
            *p = '/';
        }
    }
    if (mkdir(tmp, 0755) != 0 && errno != EEXIST) {
        return false;
    }
    return true;
}

static bool resolve_cache_file_path(uint64_t root_hash, uint32_t scope_flags, char *dir_out,
                                    size_t dir_cap, char *file_out, size_t file_cap) {
    const char *env_dir = getenv("CRG_CACHE_DIR");
    if (env_dir != nullptr && env_dir[0] != '\0') {
        int n = snprintf(dir_out, dir_cap, "%s", env_dir);
        if (n <= 0 || (size_t)n >= dir_cap) {
            return false;
        }
    } else {
        const char *xdg = getenv("XDG_CACHE_HOME");
        if (xdg != nullptr && xdg[0] != '\0') {
            int n = snprintf(dir_out, dir_cap, "%s/crg", xdg);
            if (n <= 0 || (size_t)n >= dir_cap) {
                return false;
            }
        } else {
            const char *home = getenv("HOME");
            if (home == nullptr || home[0] == '\0') {
                return false;
            }
            int n = snprintf(dir_out, dir_cap, "%s/.cache/crg", home);
            if (n <= 0 || (size_t)n >= dir_cap) {
                return false;
            }
        }
    }

    int nf = snprintf(file_out, file_cap, "%s/%016llx_%08x.crgidx", dir_out,
                      (unsigned long long)root_hash, scope_flags);
    return (nf > 0 && (size_t)nf < file_cap);
}

static uint32_t compute_scope_flags(const crg_config_t *cfg) {
    uint32_t f = 0;
    if (cfg->hidden) {
        f |= 1u << 0;
    }
    if (cfg->no_ignore) {
        f |= 1u << 1;
    }
    if (cfg->no_ignore_dot) {
        f |= 1u << 2;
    }
    if (cfg->no_ignore_vcs) {
        f |= 1u << 3;
    }
    if (cfg->follow_symlinks) {
        f |= 1u << 4;
    }
    if (cfg->one_file_system) {
        f |= 1u << 5;
    }
    return f;
}

// -----------------------------------------------------------------------------
// Fast Metadata Tree Collector (Respects Ignore Rules Identically to walk.c)
// -----------------------------------------------------------------------------

typedef struct {
    char *rel_path;
    uint32_t path_len;
    uint32_t name_off;
    uint64_t size;
    int64_t mtime_sec;
    int64_t mtime_nsec;
    uint64_t ino;
} snap_file_t;

typedef struct {
    char *rel_path;
    uint32_t path_len;
    int64_t mtime_sec;
    int64_t mtime_nsec;
    uint64_t ino;
    uint32_t first_file;
    uint32_t file_count;
} snap_dir_t;

typedef struct {
    char *rel_path;
    uint32_t path_len;
    uint64_t size;
    int64_t mtime_sec;
    int64_t mtime_nsec;
    uint64_t ino;
} snap_ign_t;

typedef struct {
    snap_file_t *files;
    size_t file_count;
    size_t file_cap;
    snap_dir_t *dirs;
    size_t dir_count;
    size_t dir_cap;
    snap_ign_t *igns;
    size_t ign_count;
    size_t ign_cap;
} tree_snap_t;

static void tree_snap_destroy(tree_snap_t *s) {
    for (size_t i = 0; i < s->file_count; ++i) {
        free(s->files[i].rel_path);
    }
    free(s->files);
    for (size_t i = 0; i < s->dir_count; ++i) {
        free(s->dirs[i].rel_path);
    }
    free(s->dirs);
    for (size_t i = 0; i < s->ign_count; ++i) {
        free(s->igns[i].rel_path);
    }
    free(s->igns);
    memset(s, 0, sizeof(*s));
}

static bool snap_push_file(tree_snap_t *s, const char *rel, uint32_t rel_len, uint32_t name_off,
                           uint64_t size, int64_t m_sec, int64_t m_nsec, uint64_t ino) {
    if (s->file_count >= s->file_cap) {
        size_t ncap = (s->file_cap == 0) ? 256u : (s->file_cap * 2u);
        snap_file_t *nf = (snap_file_t *)realloc(s->files, ncap * sizeof(snap_file_t));
        if (nf == nullptr) {
            return false;
        }
        s->files = nf;
        s->file_cap = ncap;
    }
    char *copy = (char *)malloc((size_t)rel_len + 1u);
    if (copy == nullptr) {
        return false;
    }
    if (rel_len > 0) {
        memcpy(copy, rel, rel_len);
    }
    copy[rel_len] = '\0';
    s->files[s->file_count++] = (snap_file_t){
        .rel_path = copy,
        .path_len = rel_len,
        .name_off = name_off,
        .size = size,
        .mtime_sec = m_sec,
        .mtime_nsec = m_nsec,
        .ino = ino,
    };
    return true;
}

static bool snap_push_dir(tree_snap_t *s, const char *rel, uint32_t rel_len, int64_t m_sec,
                          int64_t m_nsec, uint64_t ino) {
    if (s->dir_count >= s->dir_cap) {
        size_t ncap = (s->dir_cap == 0) ? 64u : (s->dir_cap * 2u);
        snap_dir_t *nd = (snap_dir_t *)realloc(s->dirs, ncap * sizeof(snap_dir_t));
        if (nd == nullptr) {
            return false;
        }
        s->dirs = nd;
        s->dir_cap = ncap;
    }
    char *copy = (char *)malloc((size_t)rel_len + 1u);
    if (copy == nullptr) {
        return false;
    }
    if (rel_len > 0) {
        memcpy(copy, rel, rel_len);
    }
    copy[rel_len] = '\0';
    s->dirs[s->dir_count++] = (snap_dir_t){
        .rel_path = copy,
        .path_len = rel_len,
        .mtime_sec = m_sec,
        .mtime_nsec = m_nsec,
        .ino = ino,
        .first_file = 0,
        .file_count = 0,
    };
    return true;
}

static bool snap_push_ign(tree_snap_t *s, const char *rel, uint32_t rel_len, uint64_t size,
                          int64_t m_sec, int64_t m_nsec, uint64_t ino) {
    if (s->ign_count >= s->ign_cap) {
        size_t ncap = (s->ign_cap == 0) ? 16u : (s->ign_cap * 2u);
        snap_ign_t *ni = (snap_ign_t *)realloc(s->igns, ncap * sizeof(snap_ign_t));
        if (ni == nullptr) {
            return false;
        }
        s->igns = ni;
        s->ign_cap = ncap;
    }
    char *copy = (char *)malloc((size_t)rel_len + 1u);
    if (copy == nullptr) {
        return false;
    }
    if (rel_len > 0) {
        memcpy(copy, rel, rel_len);
    }
    copy[rel_len] = '\0';
    s->igns[s->ign_count++] = (snap_ign_t){
        .rel_path = copy,
        .path_len = rel_len,
        .size = size,
        .mtime_sec = m_sec,
        .mtime_nsec = m_nsec,
        .ino = ino,
    };
    return true;
}

static bool detect_git_repo_root(const char *abs_root) {
    char cur[PATH_MAX];
    size_t len = strlen(abs_root);
    if (len == 0 || len >= sizeof(cur) - 6u) {
        return false;
    }
    memcpy(cur, abs_root, len + 1u);
    for (;;) {
        char probe[PATH_MAX];
        int n = snprintf(probe, sizeof(probe), "%s/.git", cur);
        if (n > 0 && (size_t)n < sizeof(probe)) {
            struct stat st;
            if (lstat(probe, &st) == 0) {
                return true;
            }
        }
        char *slash = strrchr(cur, '/');
        if (slash == nullptr || slash == cur) {
            break;
        }
        *slash = '\0';
    }
    return false;
}

typedef struct snap_anc {
    struct snap_anc *parent;
    dev_t dev;
    ino_t ino;
} snap_anc_t;

typedef struct {
    char *rel_path;
    uint32_t rel_len;
    crg_ignore_frame_t *frame;
    snap_anc_t *anc;
    uint32_t depth;
} snap_job_t;

typedef struct {
    const crg_config_t *base_cfg;
    crg_ignore_ctx_t *ictx;
    int root_fd;
    dev_t root_dev;
    bool skip_ignore;

    pthread_mutex_t q_mu;
    pthread_cond_t q_cv;
    snap_job_t *queue;
    size_t q_len;
    size_t q_cap;
    uint32_t active_jobs;
    bool stop;

    uint32_t num_workers;
    tree_snap_t worker_snaps[CRG_IDX_MAX_WORKERS];
} snap_walk_ctx_t;

static bool snap_q_push(snap_walk_ctx_t *wctx, snap_job_t job) {
    pthread_mutex_lock(&wctx->q_mu);
    if (wctx->q_len >= wctx->q_cap) {
        size_t ncap = (wctx->q_cap == 0) ? 256u : (wctx->q_cap * 2u);
        snap_job_t *nq = (snap_job_t *)realloc(wctx->queue, ncap * sizeof(snap_job_t));
        if (nq == nullptr) {
            pthread_mutex_unlock(&wctx->q_mu);
            free(job.rel_path);
            if (job.frame != nullptr) {
                crg_ignore_frame_release(job.frame);
            }
            return false;
        }
        wctx->queue = nq;
        wctx->q_cap = ncap;
    }
    wctx->queue[wctx->q_len++] = job;
    wctx->active_jobs++;
    pthread_cond_signal(&wctx->q_cv);
    pthread_mutex_unlock(&wctx->q_mu);
    return true;
}

static bool snap_is_dot_or_dotdot(const char *name, size_t len) {
    return (len == 1 && name[0] == '.') || (len == 2 && name[0] == '.' && name[1] == '.');
}

typedef struct {
    char *name;
    uint32_t nlen;
    uint8_t kind; // 1=reg, 2=dir, 3=lnk, 0=unknown
    bool has_meta;
    uint64_t size;
    int64_t mtime_sec;
    int64_t mtime_nsec;
    uint64_t ino;
} snap_dirent_t;

static void snap_process_dir(snap_walk_ctx_t *wctx, tree_snap_t *ws, snap_job_t job) {
    const crg_config_t *cfg = wctx->base_cfg;
    int dirfd = (job.rel_len == 0)
                    ? openat(wctx->root_fd, ".", O_RDONLY | O_DIRECTORY | O_CLOEXEC)
                    : openat(wctx->root_fd, job.rel_path, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dirfd < 0) {
        goto cleanup;
    }

    struct stat dst;
    if (fstat(dirfd, &dst) != 0) {
        close(dirfd);
        goto cleanup;
    }
    if (cfg->one_file_system && dst.st_dev != wctx->root_dev) {
        close(dirfd);
        goto cleanup;
    }

    if (cfg->follow_symlinks) {
        for (snap_anc_t *a = job.anc; a != nullptr; a = a->parent) {
            if (a->dev == dst.st_dev && a->ino == dst.st_ino) {
                close(dirfd);
                goto cleanup;
            }
        }
    }

    int64_t d_msec = 0;
    int64_t d_mnsec = 0;
    stat_extract_mtime(&dst, &d_msec, &d_mnsec);
    (void)snap_push_dir(ws, job.rel_path, job.rel_len, d_msec, d_mnsec, (uint64_t)dst.st_ino);

    // Read all entries in this directory (APFS getattrlistbulk fast path on macOS, POSIX fallback)
    snap_dirent_t *ents = nullptr;
    size_t ent_count = 0;
    size_t ent_cap = 0;
    bool has_git = false;
    bool has_gitignore = false;
    bool has_ignore = false;
    bool has_rgignore = false;

    bool read_done = false;
#if defined(__APPLE__)
    {
        struct attrlist alist;
        memset(&alist, 0, sizeof(alist));
        alist.bitmapcount = ATTR_BIT_MAP_COUNT;
        alist.commonattr = ATTR_CMN_RETURNED_ATTRS | ATTR_CMN_NAME | ATTR_CMN_OBJTYPE |
                           ATTR_CMN_MODTIME | ATTR_CMN_FILEID;
        alist.fileattr = ATTR_FILE_DATALENGTH;

        char bulk_buf[32768];
        bool bulk_ok = true;
        for (;;) {
            int cnt = getattrlistbulk(dirfd, &alist, bulk_buf, sizeof(bulk_buf), 0);
            if (cnt < 0) {
                if (errno == EINTR) {
                    continue;
                }
                bulk_ok = false;
                break;
            }
            if (cnt == 0) {
                break;
            }
            size_t off = 0;
            for (int i = 0; i < cnt; ++i) {
                if (off + sizeof(uint32_t) > sizeof(bulk_buf)) {
                    break;
                }
                uint32_t elen = 0;
                memcpy(&elen, bulk_buf + off, sizeof(elen));
                if (elen < sizeof(uint32_t) || off + elen > sizeof(bulk_buf)) {
                    break;
                }
                const char *es = bulk_buf + off;
                const char *ee = es + elen;
                const char *p = es + sizeof(uint32_t);
                off += elen;

                if (p + sizeof(attribute_set_t) > ee) {
                    continue;
                }
                attribute_set_t ret;
                memcpy(&ret, p, sizeof(ret));
                p += sizeof(ret);

                const char *name = nullptr;
                uint32_t nlen = 0;
                if ((ret.commonattr & ATTR_CMN_NAME) != 0) {
                    if (p + sizeof(attrreference_t) > ee) {
                        continue;
                    }
                    const char *rp = p;
                    attrreference_t nr;
                    memcpy(&nr, p, sizeof(nr));
                    p += sizeof(nr);
                    if (nr.attr_dataoffset >= 0 && nr.attr_length > 0) {
                        const char *np = rp + nr.attr_dataoffset;
                        if (np >= es && np + nr.attr_length <= ee) {
                            name = np;
                            nlen = nr.attr_length;
                            if (nlen > 0 && name[nlen - 1] == '\0') {
                                nlen--;
                            }
                        }
                    }
                }
                if (name == nullptr || nlen == 0 || snap_is_dot_or_dotdot(name, nlen)) {
                    continue;
                }

                uint8_t kind = 0;
                if ((ret.commonattr & ATTR_CMN_OBJTYPE) != 0) {
                    if (p + sizeof(fsobj_type_t) > ee) {
                        continue;
                    }
                    fsobj_type_t ot = VNON;
                    memcpy(&ot, p, sizeof(ot));
                    p += sizeof(ot);
                    if (ot == VREG) {
                        kind = 1;
                    } else if (ot == VDIR) {
                        kind = 2;
                    } else if (ot == VLNK) {
                        kind = 3;
                    } else {
                        continue;
                    }
                }

                struct timespec mt = {0, 0};
                bool has_mt = false;
                if ((ret.commonattr & ATTR_CMN_MODTIME) != 0) {
                    if (p + sizeof(mt) > ee) {
                        continue;
                    }
                    memcpy(&mt, p, sizeof(mt));
                    p += sizeof(mt);
                    has_mt = true;
                }

                uint64_t fid_ino = 0;
                bool has_ino = false;
                if ((ret.commonattr & ATTR_CMN_FILEID) != 0) {
                    if (p + sizeof(fid_ino) > ee) {
                        continue;
                    }
                    memcpy(&fid_ino, p, sizeof(fid_ino));
                    p += sizeof(fid_ino);
                    has_ino = true;
                }

                uint64_t fsz = 0;
                bool has_sz = false;
                if ((ret.fileattr & ATTR_FILE_DATALENGTH) != 0) {
                    if (p + sizeof(off_t) > ee) {
                        continue;
                    }
                    off_t dl = 0;
                    memcpy(&dl, p, sizeof(dl));
                    p += sizeof(dl);
                    if (dl >= 0) {
                        fsz = (uint64_t)dl;
                        has_sz = true;
                    }
                }

                if (name[0] == '.') {
                    if (nlen == 4 && memcmp(name, ".git", 4) == 0) {
                        has_git = true;
                    } else if (nlen == 10 && memcmp(name, ".gitignore", 10) == 0) {
                        has_gitignore = true;
                    } else if (nlen == 7 && memcmp(name, ".ignore", 7) == 0) {
                        has_ignore = true;
                    } else if (nlen == 9 && memcmp(name, ".rgignore", 9) == 0) {
                        has_rgignore = true;
                    }
                }

                if (ent_count >= ent_cap) {
                    size_t ncap = (ent_cap == 0) ? 32u : (ent_cap * 2u);
                    snap_dirent_t *ne =
                        (snap_dirent_t *)realloc(ents, ncap * sizeof(snap_dirent_t));
                    if (ne == nullptr) {
                        continue;
                    }
                    ents = ne;
                    ent_cap = ncap;
                }
                char *ncopy = (char *)malloc((size_t)nlen + 1u);
                if (ncopy == nullptr) {
                    continue;
                }
                memcpy(ncopy, name, nlen);
                ncopy[nlen] = '\0';
                ents[ent_count++] = (snap_dirent_t){
                    .name = ncopy,
                    .nlen = nlen,
                    .kind = kind,
                    .has_meta = (kind == 1 && has_mt && has_ino && has_sz),
                    .size = fsz,
                    .mtime_sec = (int64_t)mt.tv_sec,
                    .mtime_nsec = (int64_t)mt.tv_nsec,
                    .ino = fid_ino,
                };
            }
        }
        if (bulk_ok) {
            read_done = true;
        } else {
            for (size_t i = 0; i < ent_count; ++i) {
                free(ents[i].name);
            }
            ent_count = 0;
            has_git = has_gitignore = has_ignore = has_rgignore = false;
            (void)lseek(dirfd, 0, SEEK_SET);
        }
    }
#endif

    if (!read_done) {
        int dup_fd = dup(dirfd);
        if (dup_fd >= 0) {
            DIR *d = fdopendir(dup_fd);
            if (d == nullptr) {
                close(dup_fd);
            } else {
                struct dirent *de;
                while ((de = readdir(d)) != nullptr) {
                    size_t nlen = strlen(de->d_name);
                    if (nlen == 0 || snap_is_dot_or_dotdot(de->d_name, nlen)) {
                        continue;
                    }
                    if (de->d_name[0] == '.') {
                        if (nlen == 4 && memcmp(de->d_name, ".git", 4) == 0) {
                            has_git = true;
                        } else if (nlen == 10 && memcmp(de->d_name, ".gitignore", 10) == 0) {
                            has_gitignore = true;
                        } else if (nlen == 7 && memcmp(de->d_name, ".ignore", 7) == 0) {
                            has_ignore = true;
                        } else if (nlen == 9 && memcmp(de->d_name, ".rgignore", 9) == 0) {
                            has_rgignore = true;
                        }
                    }
                    uint8_t kind = 0;
#ifdef DT_REG
                    if (de->d_type == DT_REG) {
                        kind = 1;
                    } else if (de->d_type == DT_DIR) {
                        kind = 2;
                    } else if (de->d_type == DT_LNK) {
                        kind = 3;
                    }
#endif
                    if (ent_count >= ent_cap) {
                        size_t ncap = (ent_cap == 0) ? 32u : (ent_cap * 2u);
                        snap_dirent_t *ne =
                            (snap_dirent_t *)realloc(ents, ncap * sizeof(snap_dirent_t));
                        if (ne == nullptr) {
                            continue;
                        }
                        ents = ne;
                        ent_cap = ncap;
                    }
                    char *ncopy = (char *)malloc(nlen + 1u);
                    if (ncopy == nullptr) {
                        continue;
                    }
                    memcpy(ncopy, de->d_name, nlen + 1u);
                    ents[ent_count++] = (snap_dirent_t){
                        .name = ncopy,
                        .nlen = (uint32_t)nlen,
                        .kind = kind,
                        .has_meta = false,
                        .size = 0,
                        .mtime_sec = 0,
                        .mtime_nsec = 0,
                        .ino = 0,
                    };
                }
                closedir(d);
            }
        }
    }

    // Apply ignore frame for this directory & record any active ignore files for freshness tracking
    crg_ignore_frame_t *frame = job.frame;
    if (!wctx->skip_ignore && wctx->ictx != nullptr &&
        (has_git || has_gitignore || has_ignore || has_rgignore)) {
        int rg_fd = (has_rgignore && !cfg->no_ignore_dot)
                        ? openat(dirfd, ".rgignore", O_RDONLY | O_CLOEXEC)
                        : -1;
        int ign_fd = (has_ignore && !cfg->no_ignore_dot)
                         ? openat(dirfd, ".ignore", O_RDONLY | O_CLOEXEC)
                         : -1;
        int git_fd = (has_gitignore && !cfg->no_ignore_vcs)
                         ? openat(dirfd, ".gitignore", O_RDONLY | O_CLOEXEC)
                         : -1;

        const char *ign_names[3] = {".rgignore", ".ignore", ".gitignore"};
        int ign_fds[3] = {rg_fd, ign_fd, git_fd};
        for (int k = 0; k < 3; ++k) {
            if (ign_fds[k] >= 0) {
                struct stat ist;
                if (fstat(ign_fds[k], &ist) == 0) {
                    char ipath[PATH_MAX];
                    int ilen = (job.rel_len == 0)
                                   ? snprintf(ipath, sizeof(ipath), "%s", ign_names[k])
                                   : snprintf(ipath, sizeof(ipath), "%s/%s", job.rel_path,
                                              ign_names[k]);
                    if (ilen > 0 && (size_t)ilen < sizeof(ipath)) {
                        int64_t ims = 0;
                        int64_t imns = 0;
                        stat_extract_mtime(&ist, &ims, &imns);
                        (void)snap_push_ign(ws, ipath, (uint32_t)ilen,
                                            ist.st_size >= 0 ? (uint64_t)ist.st_size : 0ULL, ims,
                                            imns, (uint64_t)ist.st_ino);
                    }
                }
            }
        }

        crg_ignore_frame_t *nf = crg_ignore_push_dir(wctx->ictx, frame, job.rel_path, job.rel_len,
                                                     rg_fd, ign_fd, git_fd, has_git);
        if (nf != nullptr && nf != frame) {
            if (frame != nullptr) {
                crg_ignore_frame_release(frame);
            }
            frame = nf;
            job.frame = nf;
        }
    }

    char path_buf[PATH_MAX];
    for (size_t i = 0; i < ent_count; ++i) {
        const snap_dirent_t *e = &ents[i];
        bool is_hidden = (!cfg->hidden && e->name[0] == '.');
        if (is_hidden &&
            (wctx->skip_ignore || wctx->ictx == nullptr ||
             !crg_ignore_can_whitelist(wctx->ictx, frame))) {
            continue;
        }

        uint8_t kind = e->kind;
        bool has_meta = e->has_meta;
        uint64_t fsz = e->size;
        int64_t msec = e->mtime_sec;
        int64_t mnsec = e->mtime_nsec;
        uint64_t fino = e->ino;

        if (kind == 3) {
            if (!cfg->follow_symlinks) {
                continue;
            }
            struct stat st;
            if (fstatat(dirfd, e->name, &st, 0) != 0) {
                continue;
            }
            if (S_ISREG(st.st_mode)) {
                kind = 1;
                fsz = st.st_size >= 0 ? (uint64_t)st.st_size : 0ULL;
                stat_extract_mtime(&st, &msec, &mnsec);
                fino = (uint64_t)st.st_ino;
                has_meta = true;
            } else if (S_ISDIR(st.st_mode)) {
                kind = 2;
            } else {
                continue;
            }
        } else if (kind == 0) {
            int flag = cfg->follow_symlinks ? 0 : AT_SYMLINK_NOFOLLOW;
            struct stat st;
            if (fstatat(dirfd, e->name, &st, flag) != 0) {
                continue;
            }
            if (S_ISREG(st.st_mode)) {
                kind = 1;
                fsz = st.st_size >= 0 ? (uint64_t)st.st_size : 0ULL;
                stat_extract_mtime(&st, &msec, &mnsec);
                fino = (uint64_t)st.st_ino;
                has_meta = true;
            } else if (S_ISDIR(st.st_mode)) {
                kind = 2;
            } else {
                continue;
            }
        }

        uint32_t rel_len = 0;
        uint32_t name_off = 0;
        if (job.rel_len == 0) {
            if (e->nlen >= sizeof(path_buf)) {
                continue;
            }
            memcpy(path_buf, e->name, e->nlen + 1u);
            rel_len = e->nlen;
            name_off = 0;
        } else {
            size_t tot = (size_t)job.rel_len + 1u + (size_t)e->nlen;
            if (tot >= sizeof(path_buf)) {
                continue;
            }
            memcpy(path_buf, job.rel_path, job.rel_len);
            path_buf[job.rel_len] = '/';
            memcpy(path_buf + job.rel_len + 1u, e->name, e->nlen + 1u);
            rel_len = (uint32_t)tot;
            name_off = job.rel_len + 1u;
        }

        bool is_dir = (kind == 2);
        if (!wctx->skip_ignore && wctx->ictx != nullptr) {
            crg_ign_decision_t dec =
                crg_ignore_eval(wctx->ictx, frame, path_buf, rel_len, e->name, e->nlen, is_dir);
            if (dec == CRG_IGN_IGNORED || (is_hidden && dec != CRG_IGN_WHITELISTED)) {
                continue;
            }
        } else if (is_hidden) {
            continue;
        }

        if (is_dir) {
            if (job.depth + 1u >= CRG_MAX_DEPTH_HARD) {
                continue;
            }
            char *sub_rel = (char *)malloc((size_t)rel_len + 1u);
            if (sub_rel == nullptr) {
                continue;
            }
            memcpy(sub_rel, path_buf, (size_t)rel_len + 1u);
            if (frame != nullptr) {
                crg_ignore_frame_retain(frame);
            }
            snap_job_t child = {
                .rel_path = sub_rel,
                .rel_len = rel_len,
                .frame = frame,
                .anc = nullptr,
                .depth = job.depth + 1u,
            };
            (void)snap_q_push(wctx, child);
        } else if (kind == 1) {
            if (!has_meta) {
                int flag = cfg->follow_symlinks ? 0 : AT_SYMLINK_NOFOLLOW;
                struct stat st;
                if (fstatat(dirfd, e->name, &st, flag) != 0) {
                    continue;
                }
                fsz = st.st_size >= 0 ? (uint64_t)st.st_size : 0ULL;
                stat_extract_mtime(&st, &msec, &mnsec);
                fino = (uint64_t)st.st_ino;
            }
            (void)snap_push_file(ws, path_buf, rel_len, name_off, fsz, msec, mnsec, fino);
        }
    }

    for (size_t i = 0; i < ent_count; ++i) {
        free(ents[i].name);
    }
    free(ents);
    close(dirfd);

cleanup:
    free(job.rel_path);
    if (job.frame != nullptr) {
        crg_ignore_frame_release(job.frame);
    }
}

typedef struct {
    snap_walk_ctx_t *wctx;
    uint32_t id;
} snap_worker_arg_t;

static void *snap_worker_main(void *arg) {
    snap_worker_arg_t *wa = (snap_worker_arg_t *)arg;
    snap_walk_ctx_t *wctx = wa->wctx;
    tree_snap_t *ws = &wctx->worker_snaps[wa->id];

#if defined(__APPLE__)
    (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif

    for (;;) {
        pthread_mutex_lock(&wctx->q_mu);
        while (wctx->q_len == 0 && !wctx->stop) {
            pthread_cond_wait(&wctx->q_cv, &wctx->q_mu);
        }
        if (wctx->q_len == 0 && wctx->stop) {
            pthread_mutex_unlock(&wctx->q_mu);
            break;
        }
        snap_job_t job = wctx->queue[--wctx->q_len];
        pthread_mutex_unlock(&wctx->q_mu);

        snap_process_dir(wctx, ws, job);

        pthread_mutex_lock(&wctx->q_mu);
        wctx->active_jobs--;
        if (wctx->active_jobs == 0 && wctx->q_len == 0) {
            wctx->stop = true;
            pthread_cond_broadcast(&wctx->q_cv);
        }
        pthread_mutex_unlock(&wctx->q_mu);
    }
    return nullptr;
}

static int cmp_snap_dir(const void *a, const void *b) {
    const snap_dir_t *da = (const snap_dir_t *)a;
    const snap_dir_t *db = (const snap_dir_t *)b;
    return strcmp(da->rel_path, db->rel_path);
}

static int cmp_snap_file_by_dir_then_name(const void *a, const void *b) {
    const snap_file_t *fa = (const snap_file_t *)a;
    const snap_file_t *fb = (const snap_file_t *)b;
    size_t dlen_a = (fa->name_off > 0) ? (size_t)(fa->name_off - 1u) : 0u;
    size_t dlen_b = (fb->name_off > 0) ? (size_t)(fb->name_off - 1u) : 0u;
    size_t min_d = (dlen_a < dlen_b) ? dlen_a : dlen_b;
    if (min_d > 0) {
        int c = memcmp(fa->rel_path, fb->rel_path, min_d);
        if (c != 0) {
            return c;
        }
    }
    if (dlen_a != dlen_b) {
        return (dlen_a < dlen_b) ? -1 : 1;
    }
    return strcmp(fa->rel_path + fa->name_off, fb->rel_path + fb->name_off);
}

static int cmp_snap_ign(const void *a, const void *b) {
    const snap_ign_t *ia = (const snap_ign_t *)a;
    const snap_ign_t *ib = (const snap_ign_t *)b;
    return strcmp(ia->rel_path, ib->rel_path);
}

// Walk root directory in parallel and produce a canonical sorted tree_snap_t
// where files are grouped contiguously by directory and sorted by basename within each dir.
static bool collect_tree_snapshot(const crg_config_t *cfg, int root_fd, const char *abs_root,
                                  tree_snap_t *out) {
    memset(out, 0, sizeof(*out));

    struct stat rst;
    if (fstat(root_fd, &rst) != 0 || !S_ISDIR(rst.st_mode)) {
        return false;
    }

    // Build a clean base_cfg with NO -g/-t/-T/--max-filesize so the index is reusable across filters
    crg_config_t base_cfg = *cfg;
    base_cfg.globs = nullptr;
    base_cfg.glob_count = 0;
    base_cfg.types = nullptr;
    base_cfg.type_count = 0;
    base_cfg.types_not = nullptr;
    base_cfg.type_not_count = 0;
    base_cfg.type_ops = nullptr;
    base_cfg.type_op_count = 0;
    base_cfg.ignore_files = nullptr;
    base_cfg.ignore_file_count = 0;
    base_cfg.max_filesize = 0;
    base_cfg.max_depth = UINT32_MAX;

    bool skip_ignore = base_cfg.no_ignore;
    crg_ignore_ctx_t *ictx = nullptr;
    crg_ignore_frame_t *root_frame = nullptr;
    if (!skip_ignore) {
        bool in_git = (!base_cfg.no_ignore_vcs) && detect_git_repo_root(abs_root);
        ictx = crg_ignore_ctx_new(&base_cfg, abs_root, in_git);
        if (ictx != nullptr) {
            root_frame = crg_ignore_root_frame(ictx);
            if (root_frame != nullptr) {
                crg_ignore_frame_retain(root_frame);
            }
        }
    }

    snap_walk_ctx_t wctx;
    memset(&wctx, 0, sizeof(wctx));
    wctx.base_cfg = &base_cfg;
    wctx.ictx = ictx;
    wctx.root_fd = root_fd;
    wctx.root_dev = rst.st_dev;
    wctx.skip_ignore = skip_ignore;
    wctx.num_workers = cache_thread_count(cfg);
    if (wctx.num_workers < 1u) {
        wctx.num_workers = 1u;
    }
    pthread_mutex_init(&wctx.q_mu, nullptr);
    pthread_cond_init(&wctx.q_cv, nullptr);

    char *root_rel = (char *)malloc(1);
    if (root_rel == nullptr) {
        if (root_frame != nullptr) {
            crg_ignore_frame_release(root_frame);
        }
        crg_ignore_ctx_destroy(ictx);
        pthread_cond_destroy(&wctx.q_cv);
        pthread_mutex_destroy(&wctx.q_mu);
        return false;
    }
    root_rel[0] = '\0';
    snap_job_t rjob = {
        .rel_path = root_rel,
        .rel_len = 0,
        .frame = root_frame,
        .anc = nullptr,
        .depth = 0,
    };
    (void)snap_q_push(&wctx, rjob);

    pthread_t tids[CRG_IDX_MAX_WORKERS];
    snap_worker_arg_t wargs[CRG_IDX_MAX_WORKERS];
    uint32_t spawned = 0;
    for (uint32_t i = 0; i < wctx.num_workers; ++i) {
        wargs[i].wctx = &wctx;
        wargs[i].id = i;
    }
    for (uint32_t i = 1; i < wctx.num_workers; ++i) {
        if (pthread_create(&tids[i], nullptr, snap_worker_main, &wargs[i]) != 0) {
            break;
        }
        spawned++;
    }
    (void)snap_worker_main(&wargs[0]);
    for (uint32_t i = 1; i <= spawned; ++i) {
        pthread_join(tids[i], nullptr);
    }

    free(wctx.queue);
    pthread_cond_destroy(&wctx.q_cv);
    pthread_mutex_destroy(&wctx.q_mu);
    crg_ignore_ctx_destroy(ictx);

    // Merge worker snapshots
    size_t tot_files = 0;
    size_t tot_dirs = 0;
    size_t tot_igns = 0;
    for (uint32_t i = 0; i < wctx.num_workers; ++i) {
        tot_files += wctx.worker_snaps[i].file_count;
        tot_dirs += wctx.worker_snaps[i].dir_count;
        tot_igns += wctx.worker_snaps[i].ign_count;
    }

    if (tot_files > 0) {
        out->files = (snap_file_t *)malloc(tot_files * sizeof(snap_file_t));
        if (out->files == nullptr) {
            for (uint32_t i = 0; i < wctx.num_workers; ++i) {
                tree_snap_destroy(&wctx.worker_snaps[i]);
            }
            return false;
        }
        size_t k = 0;
        for (uint32_t i = 0; i < wctx.num_workers; ++i) {
            size_t n = wctx.worker_snaps[i].file_count;
            if (n > 0) {
                memcpy(out->files + k, wctx.worker_snaps[i].files, n * sizeof(snap_file_t));
                k += n;
            }
            free(wctx.worker_snaps[i].files);
            wctx.worker_snaps[i].files = nullptr;
            wctx.worker_snaps[i].file_count = 0;
        }
        out->file_count = tot_files;
        out->file_cap = tot_files;
    }

    if (tot_dirs > 0) {
        out->dirs = (snap_dir_t *)malloc(tot_dirs * sizeof(snap_dir_t));
        if (out->dirs == nullptr) {
            for (uint32_t i = 0; i < wctx.num_workers; ++i) {
                tree_snap_destroy(&wctx.worker_snaps[i]);
            }
            tree_snap_destroy(out);
            return false;
        }
        size_t k = 0;
        for (uint32_t i = 0; i < wctx.num_workers; ++i) {
            size_t n = wctx.worker_snaps[i].dir_count;
            if (n > 0) {
                memcpy(out->dirs + k, wctx.worker_snaps[i].dirs, n * sizeof(snap_dir_t));
                k += n;
            }
            free(wctx.worker_snaps[i].dirs);
            wctx.worker_snaps[i].dirs = nullptr;
            wctx.worker_snaps[i].dir_count = 0;
        }
        out->dir_count = tot_dirs;
        out->dir_cap = tot_dirs;
    }

    if (tot_igns > 0) {
        out->igns = (snap_ign_t *)malloc(tot_igns * sizeof(snap_ign_t));
        if (out->igns == nullptr) {
            for (uint32_t i = 0; i < wctx.num_workers; ++i) {
                tree_snap_destroy(&wctx.worker_snaps[i]);
            }
            tree_snap_destroy(out);
            return false;
        }
        size_t k = 0;
        for (uint32_t i = 0; i < wctx.num_workers; ++i) {
            size_t n = wctx.worker_snaps[i].ign_count;
            if (n > 0) {
                memcpy(out->igns + k, wctx.worker_snaps[i].igns, n * sizeof(snap_ign_t));
                k += n;
            }
            free(wctx.worker_snaps[i].igns);
            wctx.worker_snaps[i].igns = nullptr;
            wctx.worker_snaps[i].ign_count = 0;
        }
        out->ign_count = tot_igns;
        out->ign_cap = tot_igns;
    }

    if (out->dir_count > 1) {
        qsort(out->dirs, out->dir_count, sizeof(snap_dir_t), cmp_snap_dir);
    }
    if (out->file_count > 1) {
        qsort(out->files, out->file_count, sizeof(snap_file_t), cmp_snap_file_by_dir_then_name);
    }
    if (out->ign_count > 1) {
        qsort(out->igns, out->ign_count, sizeof(snap_ign_t), cmp_snap_ign);
    }

    // Link each directory to its contiguous slice of files [first_file .. first_file + file_count)
    size_t fidx = 0;
    for (size_t d = 0; d < out->dir_count; ++d) {
        const char *dp = out->dirs[d].rel_path;
        size_t dlen = out->dirs[d].path_len;
        // Advance fidx past any files whose dir < dp (should not happen, defensive)
        while (fidx < out->file_count) {
            const snap_file_t *f = &out->files[fidx];
            size_t fdlen = (f->name_off > 0) ? (size_t)(f->name_off - 1u) : 0u;
            size_t minl = (fdlen < dlen) ? fdlen : dlen;
            int cmp = (minl > 0) ? memcmp(f->rel_path, dp, minl) : 0;
            if (cmp == 0 && fdlen != dlen) {
                cmp = (fdlen < dlen) ? -1 : 1;
            }
            if (cmp < 0) {
                fidx++;
            } else {
                break;
            }
        }
        size_t start = fidx;
        while (fidx < out->file_count) {
            const snap_file_t *f = &out->files[fidx];
            size_t fdlen = (f->name_off > 0) ? (size_t)(f->name_off - 1u) : 0u;
            if (fdlen == dlen && (dlen == 0 || memcmp(f->rel_path, dp, dlen) == 0)) {
                fidx++;
            } else {
                break;
            }
        }
        out->dirs[d].first_file = (uint32_t)start;
        out->dirs[d].file_count = (uint32_t)(fidx - start);
    }

    return true;
}

// -----------------------------------------------------------------------------
// Parallel 256-Shard Trigram Index Builder & Incremental Updater
// -----------------------------------------------------------------------------

typedef struct {
    uint32_t fid;
    uint32_t count;
} shard_run_t;

typedef struct {
    shard_run_t *runs;
    size_t run_len;
    size_t run_cap;
    uint16_t *lo16;
    size_t lo_len;
    size_t lo_cap;
} worker_shard_t;

typedef struct {
    worker_shard_t shards[256];
} extract_worker_t;

static void extract_worker_destroy(extract_worker_t *ew) {
    for (int s = 0; s < 256; ++s) {
        free(ew->shards[s].runs);
        free(ew->shards[s].lo16);
    }
}

static bool shard_append_run(worker_shard_t *sh, uint32_t fid, const uint16_t *vals,
                             uint32_t count) {
    if (sh->run_len >= sh->run_cap) {
        size_t ncap = (sh->run_cap == 0) ? 64u : (sh->run_cap * 2u);
        shard_run_t *nr = (shard_run_t *)realloc(sh->runs, ncap * sizeof(shard_run_t));
        if (nr == nullptr) {
            return false;
        }
        sh->runs = nr;
        sh->run_cap = ncap;
    }
    if (sh->lo_len + count > sh->lo_cap) {
        size_t ncap = (sh->lo_cap == 0) ? 512u : (sh->lo_cap * 2u);
        while (ncap < sh->lo_len + count) {
            ncap *= 2u;
        }
        uint16_t *nl = (uint16_t *)realloc(sh->lo16, ncap * sizeof(uint16_t));
        if (nl == nullptr) {
            return false;
        }
        sh->lo16 = nl;
        sh->lo_cap = ncap;
    }
    sh->runs[sh->run_len++] = (shard_run_t){.fid = fid, .count = count};
    memcpy(sh->lo16 + sh->lo_len, vals, (size_t)count * sizeof(uint16_t));
    sh->lo_len += count;
    return true;
}

typedef struct {
    const tree_snap_t *snap;
    int root_fd;
    const uint8_t *extract_mask; // nullptr = extract all files; else 1 = extract, 0 = reuse old
    uint32_t *file_flags;        // output flags per new_fid
    uint32_t num_workers;
    extract_worker_t workers[CRG_IDX_MAX_WORKERS];
} build_extract_ctx_t;

typedef struct {
    build_extract_ctx_t *ectx;
    uint32_t wid;
} build_extract_arg_t;

// Fast ASCII lowercase lookup table
static const uint8_t k_lower_lut[256] = {
    0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f,
    0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x1b, 0x1c, 0x1d, 0x1e, 0x1f,
    0x20, 0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x29, 0x2a, 0x2b, 0x2c, 0x2d, 0x2e, 0x2f,
    0x30, 0x31, 0x32, 0x33, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x3b, 0x3c, 0x3d, 0x3e, 0x3f,
    0x40, 'a',  'b',  'c',  'd',  'e',  'f',  'g',  'h',  'i',  'j',  'k',  'l',  'm',  'n',  'o',
    'p',  'q',  'r',  's',  't',  'u',  'v',  'w',  'x',  'y',  'z',  0x5b, 0x5c, 0x5d, 0x5e, 0x5f,
    0x60, 'a',  'b',  'c',  'd',  'e',  'f',  'g',  'h',  'i',  'j',  'k',  'l',  'm',  'n',  'o',
    'p',  'q',  'r',  's',  't',  'u',  'v',  'w',  'x',  'y',  'z',  0x7b, 0x7c, 0x7d, 0x7e, 0x7f,
    0x80, 0x81, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8a, 0x8b, 0x8c, 0x8d, 0x8e, 0x8f,
    0x90, 0x91, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0x9b, 0x9c, 0x9d, 0x9e, 0x9f,
    0xa0, 0xa1, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xab, 0xac, 0xad, 0xae, 0xaf,
    0xb0, 0xb1, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xbb, 0xbc, 0xbd, 0xbe, 0xbf,
    0xc0, 0xc1, 0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xcb, 0xcc, 0xcd, 0xce, 0xcf,
    0xd0, 0xd1, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xdb, 0xdc, 0xdd, 0xde, 0xdf,
    0xe0, 0xe1, 0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xeb, 0xec, 0xed, 0xee, 0xef,
    0xf0, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfa, 0xfb, 0xfc, 0xfd, 0xfe, 0xff,
};

static void *build_extract_worker(void *arg) {
    build_extract_arg_t *a = (build_extract_arg_t *)arg;
    build_extract_ctx_t *ectx = a->ectx;
    uint32_t wid = a->wid;
    extract_worker_t *ew = &ectx->workers[wid];
    const tree_snap_t *snap = ectx->snap;

#if defined(__APPLE__)
    (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif

    uint32_t total = (uint32_t)snap->file_count;
    uint32_t start = (uint32_t)(((uint64_t)total * wid) / ectx->num_workers);
    uint32_t end = (uint32_t)(((uint64_t)total * (wid + 1u)) / ectx->num_workers);

    // 2 MiB reusable sparse-cleared trigram bitset (cleared via touched list, zero full memset!)
    uint64_t *seen_bits = (uint64_t *)calloc(262144u, sizeof(uint64_t));
    uint32_t *file_tris = (uint32_t *)malloc((CRG_IDX_MAX_FILE_TRIGRAMS + 1u) * sizeof(uint32_t));
    uint16_t *scratch_lo = (uint16_t *)malloc((CRG_IDX_MAX_FILE_TRIGRAMS + 1u) * sizeof(uint16_t));
    size_t rbuf_cap = 131072u;
    uint8_t *rbuf = (uint8_t *)malloc(rbuf_cap);

    if (seen_bits == nullptr || file_tris == nullptr || scratch_lo == nullptr || rbuf == nullptr) {
        free(seen_bits);
        free(file_tris);
        free(scratch_lo);
        free(rbuf);
        return nullptr;
    }

    uint32_t b0_cnt[256];
    uint32_t b0_off[256];
    uint8_t touched_b0[256];

    for (uint32_t fid = start; fid < end; ++fid) {
        if (ectx->extract_mask != nullptr && ectx->extract_mask[fid] == 0) {
            continue;
        }
        const snap_file_t *f = &snap->files[fid];
        if (f->size < 3) {
            continue;
        }
        if (f->size > CRG_IDX_MAX_INDEX_FILE_SIZE) {
            ectx->file_flags[fid] |= CRG_IDX_F_ALWAYS_SCAN;
            continue;
        }

        int fd = openat(ectx->root_fd, f->rel_path, O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            ectx->file_flags[fid] |= CRG_IDX_F_ALWAYS_SCAN;
            continue;
        }

        size_t want = (size_t)f->size;
        if (want > rbuf_cap) {
            size_t ncap = rbuf_cap;
            while (ncap < want) {
                ncap *= 2u;
            }
            uint8_t *nb = (uint8_t *)realloc(rbuf, ncap);
            if (nb == nullptr) {
                close(fd);
                ectx->file_flags[fid] |= CRG_IDX_F_ALWAYS_SCAN;
                continue;
            }
            rbuf = nb;
            rbuf_cap = ncap;
        }

        size_t got = 0;
        while (got < want) {
            ssize_t n = read(fd, rbuf + got, want - got);
            if (n < 0) {
                if (errno == EINTR) {
                    continue;
                }
                got = 0;
                break;
            }
            if (n == 0) {
                break;
            }
            got += (size_t)n;
        }
        close(fd);

        if (got < 3) {
            continue;
        }

        size_t bin_chk = (got < 8192u) ? got : 8192u;
        if (crg_simd_memchr((const char *)rbuf, 0, bin_chk) != nullptr) {
            ectx->file_flags[fid] |= CRG_IDX_F_BINARY;
            continue;
        }

        uint32_t ntris = 0;
        bool overflow = false;
        uint32_t tri = ((uint32_t)k_lower_lut[rbuf[0]] << 8) | (uint32_t)k_lower_lut[rbuf[1]];
        for (size_t i = 2; i < got; ++i) {
            tri = ((tri & 0xFFFFu) << 8) | (uint32_t)k_lower_lut[rbuf[i]];
            uint32_t word = tri >> 6;
            uint64_t bit = 1ULL << (tri & 63u);
            if ((seen_bits[word] & bit) == 0) {
                seen_bits[word] |= bit;
                if (CRG_UNLIKELY(ntris >= CRG_IDX_MAX_FILE_TRIGRAMS)) {
                    overflow = true;
                    break;
                }
                file_tris[ntris++] = tri;
            }
        }

        // Sparse-clear seen_bits
        for (uint32_t k = 0; k < ntris; ++k) {
            seen_bits[file_tris[k] >> 6] = 0;
        }

        if (overflow) {
            ectx->file_flags[fid] |= CRG_IDX_F_ALWAYS_SCAN;
            continue;
        }
        if (ntris == 0) {
            continue;
        }

        // Partition this file's trigrams into active b0 shards
        uint32_t ntouched = 0;
        memset(b0_cnt, 0, sizeof(b0_cnt));
        for (uint32_t k = 0; k < ntris; ++k) {
            uint8_t b0 = (uint8_t)(file_tris[k] >> 16);
            if (b0_cnt[b0] == 0) {
                touched_b0[ntouched++] = b0;
            }
            b0_cnt[b0]++;
        }
        uint32_t acc = 0;
        for (uint32_t t = 0; t < ntouched; ++t) {
            uint8_t b0 = touched_b0[t];
            b0_off[b0] = acc;
            acc += b0_cnt[b0];
        }
        for (uint32_t k = 0; k < ntris; ++k) {
            uint32_t tr = file_tris[k];
            uint8_t b0 = (uint8_t)(tr >> 16);
            scratch_lo[b0_off[b0]++] = (uint16_t)(tr & 0xFFFFu);
        }
        acc = 0;
        for (uint32_t t = 0; t < ntouched; ++t) {
            uint8_t b0 = touched_b0[t];
            uint32_t cnt = b0_cnt[b0];
            (void)shard_append_run(&ew->shards[b0], fid, scratch_lo + acc, cnt);
            acc += cnt;
        }
    }

    free(seen_bits);
    free(file_tris);
    free(scratch_lo);
    free(rbuf);
    return nullptr;
}

typedef struct {
    uint32_t *trigrams;
    uint64_t *post_lens;
    uint32_t tri_count;
    uint8_t *postings;
    size_t post_len;
} encoded_shard_t;

typedef struct {
    const build_extract_ctx_t *ectx;
    const crg_idx_view_t *old_view; // optional: non-null for incremental merge!
    const uint32_t *old_to_new;     // old_fid -> new_fid (or UINT32_MAX if deleted/dirty)
    uint32_t new_num_files;
    _Atomic uint32_t next_b0;
    encoded_shard_t out[256];
} shard_merge_ctx_t;

static void *shard_merge_worker(void *arg) {
    shard_merge_ctx_t *mctx = (shard_merge_ctx_t *)arg;
    const build_extract_ctx_t *ectx = mctx->ectx;
    const crg_idx_view_t *old_v = mctx->old_view;
    const uint32_t *old_to_new = mctx->old_to_new;

#if defined(__APPLE__)
    (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif

    uint32_t *cnt = (uint32_t *)malloc(65536u * sizeof(uint32_t));
    uint32_t *off = (uint32_t *)malloc(65537u * sizeof(uint32_t));
    uint32_t *old_dec = nullptr;
    size_t old_dec_cap = 0;
    uint32_t *merged = nullptr;
    size_t merged_cap = 0;
    if (cnt == nullptr || off == nullptr) {
        free(cnt);
        free(off);
        return nullptr;
    }

    for (;;) {
        uint32_t b0 = atomic_fetch_add_explicit(&mctx->next_b0, 1u, memory_order_relaxed);
        if (b0 >= 256u) {
            break;
        }

        memset(cnt, 0, 65536u * sizeof(uint32_t));
        size_t total_new_pairs = 0;
        for (uint32_t w = 0; w < ectx->num_workers; ++w) {
            const worker_shard_t *sh = &ectx->workers[w].shards[b0];
            const uint16_t *lo = sh->lo16;
            size_t n = sh->lo_len;
            total_new_pairs += n;
            for (size_t i = 0; i < n; ++i) {
                cnt[lo[i]]++;
            }
        }

        uint32_t *new_fids = nullptr;
        if (total_new_pairs > 0) {
            uint32_t acc = 0;
            for (uint32_t k = 0; k < 65536u; ++k) {
                off[k] = acc;
                acc += cnt[k];
            }
            off[65536u] = acc;

            new_fids = (uint32_t *)malloc(total_new_pairs * sizeof(uint32_t));
            if (new_fids == nullptr) {
                continue;
            }
            // Scatter in ascending worker order -> strictly sorted by fid with ZERO sorting!
            for (uint32_t w = 0; w < ectx->num_workers; ++w) {
                const worker_shard_t *sh = &ectx->workers[w].shards[b0];
                size_t lpos = 0;
                for (size_t r = 0; r < sh->run_len; ++r) {
                    uint32_t fid = sh->runs[r].fid;
                    uint32_t rcnt = sh->runs[r].count;
                    for (uint32_t j = 0; j < rcnt; ++j) {
                        uint16_t lo16 = sh->lo16[lpos++];
                        new_fids[off[lo16]++] = fid;
                    }
                }
            }
            // Restore start offsets
            acc = 0;
            for (uint32_t k = 0; k < 65536u; ++k) {
                off[k] = acc;
                acc += cnt[k];
            }
        }

        // Range of old trigrams in this b0 shard (if incremental update)
        uint32_t old_idx = 0;
        uint32_t old_end = 0;
        if (old_v != nullptr) {
            old_idx = old_v->prefix[b0 << 8];
            old_end = old_v->prefix[(b0 + 1u) << 8];
        }

        if (total_new_pairs == 0 && old_idx == old_end) {
            free(new_fids);
            continue;
        }

        uint32_t tri_cap = 256u;
        uint32_t *tris = (uint32_t *)malloc(tri_cap * sizeof(uint32_t));
        uint64_t *plens = (uint64_t *)malloc(tri_cap * sizeof(uint64_t));
        size_t post_cap = 4096u;
        uint8_t *post_buf = (uint8_t *)malloc(post_cap);
        uint32_t tri_n = 0;
        size_t post_len = 0;
        if (tris == nullptr || plens == nullptr || post_buf == nullptr) {
            free(tris);
            free(plens);
            free(post_buf);
            free(new_fids);
            continue;
        }

        for (uint32_t k = 0; k < 65536u; ++k) {
            uint32_t full_tri = (b0 << 16) | k;
            bool has_new = (cnt[k] > 0);
            bool has_old = false;
            uint32_t old_ti = 0;

            while (old_idx < old_end && old_v->trigrams[old_idx] < full_tri) {
                old_idx++;
            }
            if (old_idx < old_end && old_v->trigrams[old_idx] == full_tri) {
                has_old = true;
                old_ti = old_idx++;
            }

            if (!has_new && !has_old) {
                continue;
            }

            const uint32_t *emit_fids = nullptr;
            size_t emit_cnt = 0;

            if (!has_old) {
                emit_fids = new_fids + off[k];
                emit_cnt = cnt[k];
            } else {
                // Decode + remap surviving old fids
                uint64_t po0 = old_v->post_offs[old_ti];
                uint64_t po1 = old_v->post_offs[old_ti + 1u];
                size_t ocnt = 0;
                if (po1 > po0 &&
                    crg_cache_decode_postings(old_v->postings + po0, (size_t)(po1 - po0),
                                              old_v->hdr->num_files, &old_dec, &ocnt,
                                              &old_dec_cap)) {
                    size_t kept = 0;
                    for (size_t i = 0; i < ocnt; ++i) {
                        uint32_t mapped = old_to_new[old_dec[i]];
                        if (mapped != UINT32_MAX) {
                            old_dec[kept++] = mapped;
                        }
                    }
                    ocnt = kept;
                } else {
                    ocnt = 0;
                }

                if (!has_new) {
                    emit_fids = old_dec;
                    emit_cnt = ocnt;
                } else if (ocnt == 0) {
                    emit_fids = new_fids + off[k];
                    emit_cnt = cnt[k];
                } else {
                    // Linear two-pointer merge of sorted old_dec[0..ocnt) and new_fids[off[k]..+cnt[k])
                    size_t need = ocnt + (size_t)cnt[k];
                    if (need > merged_cap) {
                        size_t ncap = (merged_cap == 0) ? 256u : merged_cap;
                        while (ncap < need) {
                            ncap *= 2u;
                        }
                        uint32_t *nm = (uint32_t *)realloc(merged, ncap * sizeof(uint32_t));
                        if (nm == nullptr) {
                            continue;
                        }
                        merged = nm;
                        merged_cap = ncap;
                    }
                    const uint32_t *nf = new_fids + off[k];
                    size_t nc = cnt[k];
                    size_t ia = 0;
                    size_t ib = 0;
                    size_t out_n = 0;
                    while (ia < ocnt && ib < nc) {
                        if (old_dec[ia] < nf[ib]) {
                            merged[out_n++] = old_dec[ia++];
                        } else if (nf[ib] < old_dec[ia]) {
                            merged[out_n++] = nf[ib++];
                        } else {
                            merged[out_n++] = old_dec[ia++];
                            ib++;
                        }
                    }
                    while (ia < ocnt) {
                        merged[out_n++] = old_dec[ia++];
                    }
                    while (ib < nc) {
                        merged[out_n++] = nf[ib++];
                    }
                    emit_fids = merged;
                    emit_cnt = out_n;
                }
            }

            if (emit_cnt == 0) {
                continue;
            }

            if (tri_n >= tri_cap) {
                tri_cap *= 2u;
                uint32_t *nt = (uint32_t *)realloc(tris, tri_cap * sizeof(uint32_t));
                uint64_t *np = (uint64_t *)realloc(plens, tri_cap * sizeof(uint64_t));
                if (nt == nullptr || np == nullptr) {
                    free(nt ? nt : tris);
                    free(np ? np : plens);
                    free(post_buf);
                    free(new_fids);
                    tris = nullptr;
                    plens = nullptr;
                    post_buf = nullptr;
                    break;
                }
                tris = nt;
                plens = np;
            }
            size_t max_bytes = emit_cnt * 5u;
            if (post_len + max_bytes > post_cap) {
                while (post_cap < post_len + max_bytes) {
                    post_cap *= 2u;
                }
                uint8_t *nb = (uint8_t *)realloc(post_buf, post_cap);
                if (nb == nullptr) {
                    free(tris);
                    free(plens);
                    free(post_buf);
                    free(new_fids);
                    tris = nullptr;
                    plens = nullptr;
                    post_buf = nullptr;
                    break;
                }
                post_buf = nb;
            }
            size_t written = crg_cache_encode_postings(emit_fids, emit_cnt, post_buf + post_len);
            tris[tri_n] = full_tri;
            plens[tri_n] = (uint64_t)written;
            tri_n++;
            post_len += written;
        }

        free(new_fids);
        if (tris != nullptr) {
            mctx->out[b0] = (encoded_shard_t){
                .trigrams = tris,
                .post_lens = plens,
                .tri_count = tri_n,
                .postings = post_buf,
                .post_len = post_len,
            };
        }
    }

    free(old_dec);
    free(merged);
    free(cnt);
    free(off);
    return nullptr;
}

static bool write_all_fd(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t off = 0;
    while (off < len) {
        ssize_t n = write(fd, p + off, len - off);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        off += (size_t)n;
    }
    return true;
}

static bool write_zero_pad(int fd, size_t count) {
    static const uint8_t zeros[16] = {0};
    while (count > 0) {
        size_t chunk = (count > sizeof(zeros)) ? sizeof(zeros) : count;
        if (!write_all_fd(fd, zeros, chunk)) {
            return false;
        }
        count -= chunk;
    }
    return true;
}

// Build (or incrementally update) and atomically persist the index file to `cache_file`.
static bool build_and_write_index(const crg_config_t *cfg, int root_fd, uint64_t root_hash,
                                  uint32_t scope_flags, const tree_snap_t *snap,
                                  const crg_idx_view_t *old_view, const uint32_t *old_to_new,
                                  const uint8_t *extract_mask, const uint32_t *inherited_flags,
                                  const char *cache_dir, const char *cache_file) {
    if (!mkdir_p(cache_dir)) {
        return false;
    }

    uint32_t nfiles = (uint32_t)snap->file_count;
    uint32_t ndirs = (uint32_t)snap->dir_count;
    uint32_t nigns = (uint32_t)snap->ign_count;

    uint32_t *file_flags = (uint32_t *)calloc(nfiles > 0 ? nfiles : 1u, sizeof(uint32_t));
    if (file_flags == nullptr) {
        return false;
    }
    if (inherited_flags != nullptr && nfiles > 0) {
        memcpy(file_flags, inherited_flags, (size_t)nfiles * sizeof(uint32_t));
    }

    build_extract_ctx_t *ectx = (build_extract_ctx_t *)calloc(1, sizeof(build_extract_ctx_t));
    if (ectx == nullptr) {
        free(file_flags);
        return false;
    }
    ectx->snap = snap;
    ectx->root_fd = root_fd;
    ectx->extract_mask = extract_mask;
    ectx->file_flags = file_flags;
    ectx->num_workers = cache_thread_count(cfg);
    if (ectx->num_workers < 1u) {
        ectx->num_workers = 1u;
    }

    pthread_t tids[CRG_IDX_MAX_WORKERS];
    build_extract_arg_t eargs[CRG_IDX_MAX_WORKERS];
    uint32_t spawned = 0;
    for (uint32_t i = 0; i < ectx->num_workers; ++i) {
        eargs[i].ectx = ectx;
        eargs[i].wid = i;
    }
    for (uint32_t i = 1; i < ectx->num_workers; ++i) {
        if (pthread_create(&tids[i], nullptr, build_extract_worker, &eargs[i]) != 0) {
            break;
        }
        spawned++;
    }
    (void)build_extract_worker(&eargs[0]);
    for (uint32_t i = 1; i <= spawned; ++i) {
        pthread_join(tids[i], nullptr);
    }

    // Phase 2: 256-shard parallel counting-scatter + delta-varint encoding
    shard_merge_ctx_t *mctx = (shard_merge_ctx_t *)calloc(1, sizeof(shard_merge_ctx_t));
    if (mctx == nullptr) {
        for (uint32_t i = 0; i < ectx->num_workers; ++i) {
            extract_worker_destroy(&ectx->workers[i]);
        }
        free(ectx);
        free(file_flags);
        return false;
    }
    mctx->ectx = ectx;
    mctx->old_view = old_view;
    mctx->old_to_new = old_to_new;
    mctx->new_num_files = nfiles;
    atomic_init(&mctx->next_b0, 0);

    uint32_t m_spawned = 0;
    for (uint32_t i = 1; i < ectx->num_workers; ++i) {
        if (pthread_create(&tids[i], nullptr, shard_merge_worker, mctx) != 0) {
            break;
        }
        m_spawned++;
    }
    (void)shard_merge_worker(mctx);
    for (uint32_t i = 1; i <= m_spawned; ++i) {
        pthread_join(tids[i], nullptr);
    }

    for (uint32_t i = 0; i < ectx->num_workers; ++i) {
        extract_worker_destroy(&ectx->workers[i]);
    }
    free(ectx);

    // Assemble metadata tables, paths blob, path hash table, prefix table, and post_offs
    uint64_t total_tris = 0;
    uint64_t total_post_bytes = 0;
    for (int b0 = 0; b0 < 256; ++b0) {
        total_tris += mctx->out[b0].tri_count;
        total_post_bytes += mctx->out[b0].post_len;
    }

    size_t paths_len = 1u; // byte 0 = "" (shared empty string for root dir)
    for (uint32_t i = 0; i < nfiles; ++i) {
        paths_len += (size_t)snap->files[i].path_len + 1u;
    }
    for (uint32_t i = 0; i < ndirs; ++i) {
        if (snap->dirs[i].path_len > 0) {
            paths_len += (size_t)snap->dirs[i].path_len + 1u;
        }
    }
    for (uint32_t i = 0; i < nigns; ++i) {
        paths_len += (size_t)snap->igns[i].path_len + 1u;
    }

    crg_idx_file_t *idx_files =
        (crg_idx_file_t *)calloc(nfiles > 0 ? nfiles : 1u, sizeof(crg_idx_file_t));
    crg_idx_dir_t *idx_dirs =
        (crg_idx_dir_t *)calloc(ndirs > 0 ? ndirs : 1u, sizeof(crg_idx_dir_t));
    crg_idx_ign_t *idx_igns =
        (crg_idx_ign_t *)calloc(nigns > 0 ? nigns : 1u, sizeof(crg_idx_ign_t));
    char *paths_blob = (char *)malloc(paths_len);

    uint32_t hash_cap = next_pow2_u32(nfiles * 2u + 8u);
    uint32_t *hash_tab = (uint32_t *)malloc((size_t)hash_cap * sizeof(uint32_t));
    uint32_t *prefix = (uint32_t *)calloc(65537u, sizeof(uint32_t));
    uint64_t *post_offs = (uint64_t *)malloc((size_t)(total_tris + 1ULL) * sizeof(uint64_t));

    bool ok = (idx_files != nullptr && idx_dirs != nullptr && idx_igns != nullptr &&
               paths_blob != nullptr && hash_tab != nullptr && prefix != nullptr &&
               post_offs != nullptr);

    if (ok) {
        memset(hash_tab, 0xFF, (size_t)hash_cap * sizeof(uint32_t)); // CRG_IDX_EMPTY_SLOT
        paths_blob[0] = '\0';
        size_t poff = 1u;
        uint32_t hmask = hash_cap - 1u;
        uint32_t special_mask = 0;

        for (uint32_t i = 0; i < nfiles; ++i) {
            const snap_file_t *sf = &snap->files[i];
            uint64_t ph = crg_hash_bytes(sf->rel_path, sf->path_len);
            special_mask |= file_flags[i];
            idx_files[i] = (crg_idx_file_t){
                .size = sf->size,
                .mtime_sec = sf->mtime_sec,
                .mtime_nsec = sf->mtime_nsec,
                .ino = sf->ino,
                .path_hash = ph,
                .path_off = (uint32_t)poff,
                .path_len = sf->path_len,
                .name_off = sf->name_off,
                .flags = file_flags[i],
            };
            memcpy(paths_blob + poff, sf->rel_path, (size_t)sf->path_len + 1u);
            poff += (size_t)sf->path_len + 1u;

            uint32_t slot = (uint32_t)ph & hmask;
            while (hash_tab[slot] != CRG_IDX_EMPTY_SLOT) {
                slot = (slot + 1u) & hmask;
            }
            hash_tab[slot] = i;
        }

        for (uint32_t i = 0; i < ndirs; ++i) {
            const snap_dir_t *sd = &snap->dirs[i];
            uint32_t dpoff = 0;
            if (sd->path_len > 0) {
                dpoff = (uint32_t)poff;
                memcpy(paths_blob + poff, sd->rel_path, (size_t)sd->path_len + 1u);
                poff += (size_t)sd->path_len + 1u;
            }
            idx_dirs[i] = (crg_idx_dir_t){
                .mtime_sec = sd->mtime_sec,
                .mtime_nsec = sd->mtime_nsec,
                .ino = sd->ino,
                .path_off = dpoff,
                .path_len = sd->path_len,
                .first_file = sd->first_file,
                .file_count = sd->file_count,
            };
        }

        for (uint32_t i = 0; i < nigns; ++i) {
            const snap_ign_t *si = &snap->igns[i];
            idx_igns[i] = (crg_idx_ign_t){
                .size = si->size,
                .mtime_sec = si->mtime_sec,
                .mtime_nsec = si->mtime_nsec,
                .ino = si->ino,
                .path_off = (uint32_t)poff,
                .path_len = si->path_len,
            };
            memcpy(paths_blob + poff, si->rel_path, (size_t)si->path_len + 1u);
            poff += (size_t)si->path_len + 1u;
        }

        // Build 65,537-entry prefix table & post_offs[]
        uint64_t ti = 0;
        uint64_t pbyte = 0;
        for (int b0 = 0; b0 < 256; ++b0) {
            const encoded_shard_t *es = &mctx->out[b0];
            for (uint32_t j = 0; j < es->tri_count; ++j) {
                uint32_t pfx = es->trigrams[j] >> 8;
                prefix[pfx + 1u]++;
                post_offs[ti++] = pbyte;
                pbyte += es->post_lens[j];
            }
        }
        post_offs[ti] = pbyte;
        for (uint32_t p = 1; p <= 65536u; ++p) {
            prefix[p] += prefix[p - 1u];
        }

        // Compute exact aligned section offsets
        crg_idx_header_t hdr;
        memset(&hdr, 0, sizeof(hdr));
        hdr.magic = CRG_IDX_MAGIC;
        hdr.version = CRG_IDX_VERSION;
        hdr.scope_flags = scope_flags;
        hdr.root_hash = root_hash;
        hdr.num_files = nfiles;
        hdr.num_dirs = ndirs;
        hdr.num_ignore_files = nigns;
        hdr.num_trigrams = (uint32_t)total_tris;
        hdr.hash_cap = hash_cap;
        hdr.special_flags_mask = special_mask;

        uint64_t cur = align8(sizeof(crg_idx_header_t));
        hdr.files_off = cur;
        cur = align8(cur + (uint64_t)nfiles * sizeof(crg_idx_file_t));
        hdr.dirs_off = cur;
        cur = align8(cur + (uint64_t)ndirs * sizeof(crg_idx_dir_t));
        hdr.ignore_files_off = cur;
        cur = align8(cur + (uint64_t)nigns * sizeof(crg_idx_ign_t));
        hdr.paths_off = cur;
        hdr.paths_len = (uint64_t)paths_len;
        cur = align8(cur + hdr.paths_len);
        hdr.hash_tab_off = cur;
        cur = align8(cur + (uint64_t)hash_cap * sizeof(uint32_t));
        hdr.prefix_off = cur;
        cur = align8(cur + 65537ULL * sizeof(uint32_t));
        hdr.trigrams_off = cur;
        cur = align8(cur + total_tris * sizeof(uint32_t));
        hdr.post_offs_off = cur;
        cur = align8(cur + (total_tris + 1ULL) * sizeof(uint64_t));
        hdr.postings_off = cur;
        hdr.postings_len = total_post_bytes;
        cur = align8(cur + total_post_bytes);
        hdr.file_size = cur + sizeof(crg_idx_trailer_t);
        hdr.header_checksum = compute_header_checksum(&hdr);

        crg_idx_trailer_t trailer = {
            .magic = CRG_IDX_TRAILER,
            .check = hdr.header_checksum ^ hdr.file_size,
        };

        // Atomic temp-file + rename() write
        char tmp_path[PATH_MAX];
        int tn = snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.%ld.%llu", cache_file,
                          (long)getpid(), (unsigned long long)hdr.header_checksum);
        if (tn <= 0 || (size_t)tn >= sizeof(tmp_path)) {
            ok = false;
        } else {
            int fd = open(tmp_path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
            if (fd < 0) {
                ok = false;
            } else {
                uint64_t wpos = 0;
                ok = write_all_fd(fd, &hdr, sizeof(hdr));
                wpos += sizeof(hdr);

                if (ok && hdr.files_off > wpos) {
                    ok = write_zero_pad(fd, (size_t)(hdr.files_off - wpos));
                    wpos = hdr.files_off;
                }
                if (ok && nfiles > 0) {
                    size_t bytes = (size_t)nfiles * sizeof(crg_idx_file_t);
                    ok = write_all_fd(fd, idx_files, bytes);
                    wpos += bytes;
                }

                if (ok && hdr.dirs_off > wpos) {
                    ok = write_zero_pad(fd, (size_t)(hdr.dirs_off - wpos));
                    wpos = hdr.dirs_off;
                }
                if (ok && ndirs > 0) {
                    size_t bytes = (size_t)ndirs * sizeof(crg_idx_dir_t);
                    ok = write_all_fd(fd, idx_dirs, bytes);
                    wpos += bytes;
                }

                if (ok && hdr.ignore_files_off > wpos) {
                    ok = write_zero_pad(fd, (size_t)(hdr.ignore_files_off - wpos));
                    wpos = hdr.ignore_files_off;
                }
                if (ok && nigns > 0) {
                    size_t bytes = (size_t)nigns * sizeof(crg_idx_ign_t);
                    ok = write_all_fd(fd, idx_igns, bytes);
                    wpos += bytes;
                }

                if (ok && hdr.paths_off > wpos) {
                    ok = write_zero_pad(fd, (size_t)(hdr.paths_off - wpos));
                    wpos = hdr.paths_off;
                }
                if (ok && paths_len > 0) {
                    ok = write_all_fd(fd, paths_blob, paths_len);
                    wpos += paths_len;
                }

                if (ok && hdr.hash_tab_off > wpos) {
                    ok = write_zero_pad(fd, (size_t)(hdr.hash_tab_off - wpos));
                    wpos = hdr.hash_tab_off;
                }
                if (ok) {
                    size_t bytes = (size_t)hash_cap * sizeof(uint32_t);
                    ok = write_all_fd(fd, hash_tab, bytes);
                    wpos += bytes;
                }

                if (ok && hdr.prefix_off > wpos) {
                    ok = write_zero_pad(fd, (size_t)(hdr.prefix_off - wpos));
                    wpos = hdr.prefix_off;
                }
                if (ok) {
                    size_t bytes = 65537u * sizeof(uint32_t);
                    ok = write_all_fd(fd, prefix, bytes);
                    wpos += bytes;
                }

                if (ok && hdr.trigrams_off > wpos) {
                    ok = write_zero_pad(fd, (size_t)(hdr.trigrams_off - wpos));
                    wpos = hdr.trigrams_off;
                }
                if (ok) {
                    for (int b0 = 0; b0 < 256 && ok; ++b0) {
                        if (mctx->out[b0].tri_count > 0) {
                            size_t bytes = (size_t)mctx->out[b0].tri_count * sizeof(uint32_t);
                            ok = write_all_fd(fd, mctx->out[b0].trigrams, bytes);
                            wpos += bytes;
                        }
                    }
                }

                if (ok && hdr.post_offs_off > wpos) {
                    ok = write_zero_pad(fd, (size_t)(hdr.post_offs_off - wpos));
                    wpos = hdr.post_offs_off;
                }
                if (ok) {
                    size_t bytes = (size_t)(total_tris + 1ULL) * sizeof(uint64_t);
                    ok = write_all_fd(fd, post_offs, bytes);
                    wpos += bytes;
                }

                if (ok && hdr.postings_off > wpos) {
                    ok = write_zero_pad(fd, (size_t)(hdr.postings_off - wpos));
                    wpos = hdr.postings_off;
                }
                if (ok) {
                    for (int b0 = 0; b0 < 256 && ok; ++b0) {
                        if (mctx->out[b0].post_len > 0) {
                            ok = write_all_fd(fd, mctx->out[b0].postings, mctx->out[b0].post_len);
                            wpos += mctx->out[b0].post_len;
                        }
                    }
                }

                uint64_t trailer_off = hdr.file_size - sizeof(crg_idx_trailer_t);
                if (ok && trailer_off > wpos) {
                    ok = write_zero_pad(fd, (size_t)(trailer_off - wpos));
                }
                if (ok) {
                    ok = write_all_fd(fd, &trailer, sizeof(trailer));
                }

                if (close(fd) != 0) {
                    ok = false;
                }
                if (ok) {
                    if (rename(tmp_path, cache_file) != 0) {
                        (void)unlink(tmp_path);
                        ok = false;
                    }
                } else {
                    (void)unlink(tmp_path);
                }
            }
        }
    }

    for (int b0 = 0; b0 < 256; ++b0) {
        free(mctx->out[b0].trigrams);
        free(mctx->out[b0].post_lens);
        free(mctx->out[b0].postings);
    }
    free(mctx);
    free(file_flags);
    free(idx_files);
    free(idx_dirs);
    free(idx_igns);
    free(paths_blob);
    free(hash_tab);
    free(prefix);
    free(post_offs);
    return ok;
}

// -----------------------------------------------------------------------------
// Query Trigram Posting Lookup, Intersection (AND) & Branch Union (OR)
// -----------------------------------------------------------------------------

typedef struct {
    uint32_t tri_idx;
    uint64_t byte_len;
} query_tri_t;

static int cmp_query_tri_by_len(const void *a, const void *b) {
    const query_tri_t *ta = (const query_tri_t *)a;
    const query_tri_t *tb = (const query_tri_t *)b;
    if (ta->byte_len != tb->byte_len) {
        return (ta->byte_len < tb->byte_len) ? -1 : 1;
    }
    return (ta->tri_idx < tb->tri_idx) ? -1 : ((ta->tri_idx > tb->tri_idx) ? 1 : 0);
}

// Intersect sorted a[0..na) with delta-varint posting stream in-place into a[]
static bool intersect_with_encoded(uint32_t *a, size_t *na_io, const uint8_t *src, size_t src_len,
                                   uint32_t num_files) {
    size_t na = *na_io;
    if (na == 0) {
        return true;
    }
    size_t ia = 0;
    size_t out_n = 0;
    uint32_t cur = 0;
    size_t pos = 0;
    bool first = true;
    uint32_t max_a = a[na - 1u];

    while (pos < src_len && ia < na) {
        uint32_t delta = 0;
        uint32_t shift = 0;
        bool term = false;
        while (pos < src_len) {
            uint8_t b = src[pos++];
            if (shift >= 32u) {
                return false;
            }
            delta |= (uint32_t)(b & 0x7Fu) << shift;
            if ((b & 0x80u) == 0) {
                term = true;
                break;
            }
            shift += 7u;
        }
        if (!term) {
            return false;
        }
        uint32_t fid = 0;
        if (first) {
            fid = delta;
            first = false;
        } else {
            if (delta == 0 || ckd_add(&fid, cur, delta)) {
                return false;
            }
        }
        if (fid >= num_files) {
            return false;
        }
        cur = fid;
        if (fid > max_a) {
            break;
        }
        while (ia < na && a[ia] < fid) {
            ia++;
        }
        if (ia < na && a[ia] == fid) {
            a[out_n++] = fid;
            ia++;
        }
    }
    *na_io = out_n;
    return true;
}

// Evaluate disjunction of literal branches against mmap'd trigram index.
// Returns sorted deduplicated candidate file_ids in *out_cands (also includes ALWAYS_SCAN
// and, if binary_as_text, BINARY files). Returns false if postings are corrupt or OOM.
static bool query_index_candidates(const crg_idx_view_t *v, const char *const *lits,
                                   const size_t *lens, size_t lit_count, bool binary_as_text,
                                   uint32_t **out_cands, size_t *out_count) {
    *out_cands = nullptr;
    *out_count = 0;

    if (lit_count == 0 || v->hdr->num_files == 0) {
        return true;
    }

    uint32_t *union_buf = nullptr;
    size_t union_len = 0;
    size_t union_cap = 0;
    uint32_t *branch_buf = nullptr;
    size_t branch_cap = 0;
    uint32_t *tmp_buf = nullptr;
    size_t tmp_cap = 0;

    for (size_t bi = 0; bi < lit_count; ++bi) {
        const uint8_t *s = (const uint8_t *)lits[bi];
        size_t slen = lens[bi];
        if (slen < 3) {
            free(union_buf);
            free(branch_buf);
            free(tmp_buf);
            return false;
        }

        size_t max_q = slen - 2u;
        query_tri_t stack_q[64];
        query_tri_t *qtris =
            (max_q <= 64u) ? stack_q : (query_tri_t *)malloc(max_q * sizeof(query_tri_t));
        if (qtris == nullptr) {
            free(union_buf);
            free(branch_buf);
            free(tmp_buf);
            return false;
        }

        size_t qn = 0;
        bool missing = false;
        for (size_t i = 0; i + 2u < slen; ++i) {
            uint32_t tri = ((uint32_t)k_lower_lut[s[i]] << 16) |
                           ((uint32_t)k_lower_lut[s[i + 1u]] << 8) |
                           (uint32_t)k_lower_lut[s[i + 2u]];
            uint32_t ti = idx_lookup_trigram(v, tri);
            if (ti == UINT32_MAX) {
                missing = true;
                break;
            }
            bool dup = false;
            for (size_t j = 0; j < qn; ++j) {
                if (qtris[j].tri_idx == ti) {
                    dup = true;
                    break;
                }
            }
            if (!dup) {
                uint64_t p0 = v->post_offs[ti];
                uint64_t p1 = v->post_offs[ti + 1u];
                if (p1 < p0 || p1 > v->hdr->postings_len) {
                    if (qtris != stack_q) {
                        free(qtris);
                    }
                    free(union_buf);
                    free(branch_buf);
                    free(tmp_buf);
                    return false;
                }
                qtris[qn++] = (query_tri_t){.tri_idx = ti, .byte_len = p1 - p0};
            }
        }

        if (missing || qn == 0) {
            if (qtris != stack_q) {
                free(qtris);
            }
            continue;
        }

        // Sort rarest trigram FIRST so initial decode is as tiny as possible
        if (qn > 1) {
            qsort(qtris, qn, sizeof(query_tri_t), cmp_query_tri_by_len);
        }

        uint32_t ti0 = qtris[0].tri_idx;
        size_t blen = 0;
        bool ok = crg_cache_decode_postings(v->postings + v->post_offs[ti0],
                                            (size_t)qtris[0].byte_len, v->hdr->num_files,
                                            &branch_buf, &blen, &branch_cap);
        for (size_t j = 1; ok && j < qn && blen > 0; ++j) {
            uint32_t tij = qtris[j].tri_idx;
            ok = intersect_with_encoded(branch_buf, &blen, v->postings + v->post_offs[tij],
                                        (size_t)qtris[j].byte_len, v->hdr->num_files);
        }

        if (qtris != stack_q) {
            free(qtris);
        }
        if (!ok) {
            free(union_buf);
            free(branch_buf);
            free(tmp_buf);
            return false;
        }
        if (blen == 0) {
            continue;
        }

        // Union branch_buf[0..blen) into union_buf[0..union_len)
        if (union_len == 0) {
            if (blen > union_cap) {
                uint32_t *nu = (uint32_t *)realloc(union_buf, blen * sizeof(uint32_t));
                if (nu == nullptr) {
                    free(union_buf);
                    free(branch_buf);
                    free(tmp_buf);
                    return false;
                }
                union_buf = nu;
                union_cap = blen;
            }
            memcpy(union_buf, branch_buf, blen * sizeof(uint32_t));
            union_len = blen;
        } else {
            size_t need = union_len + blen;
            if (need > tmp_cap) {
                uint32_t *nt = (uint32_t *)realloc(tmp_buf, need * sizeof(uint32_t));
                if (nt == nullptr) {
                    free(union_buf);
                    free(branch_buf);
                    free(tmp_buf);
                    return false;
                }
                tmp_buf = nt;
                tmp_cap = need;
            }
            size_t ia = 0;
            size_t ib = 0;
            size_t out_n = 0;
            while (ia < union_len && ib < blen) {
                if (union_buf[ia] < branch_buf[ib]) {
                    tmp_buf[out_n++] = union_buf[ia++];
                } else if (branch_buf[ib] < union_buf[ia]) {
                    tmp_buf[out_n++] = branch_buf[ib++];
                } else {
                    tmp_buf[out_n++] = union_buf[ia++];
                    ib++;
                }
            }
            while (ia < union_len) {
                tmp_buf[out_n++] = union_buf[ia++];
            }
            while (ib < blen) {
                tmp_buf[out_n++] = branch_buf[ib++];
            }
            uint32_t *swap_p = union_buf;
            size_t swap_c = union_cap;
            union_buf = tmp_buf;
            union_cap = tmp_cap;
            tmp_buf = swap_p;
            tmp_cap = swap_c;
            union_len = out_n;
        }
    }

    // Also include any CRG_IDX_F_ALWAYS_SCAN (and CRG_IDX_F_BINARY if -a/--text) files!
    uint32_t want_special = CRG_IDX_F_ALWAYS_SCAN | (binary_as_text ? CRG_IDX_F_BINARY : 0u);
    size_t extra_cnt = 0;
    if ((v->hdr->special_flags_mask & want_special) != 0) {
        for (uint32_t f = 0; f < v->hdr->num_files; ++f) {
            if ((v->files[f].flags & want_special) != 0) {
                extra_cnt++;
            }
        }
    }
    if (extra_cnt > 0) {
        size_t need = union_len + extra_cnt;
        if (need > tmp_cap) {
            uint32_t *nt = (uint32_t *)realloc(tmp_buf, need * sizeof(uint32_t));
            if (nt == nullptr) {
                free(union_buf);
                free(branch_buf);
                free(tmp_buf);
                return false;
            }
            tmp_buf = nt;
            tmp_cap = need;
        }
        size_t ia = 0;
        size_t out_n = 0;
        for (uint32_t f = 0; f < v->hdr->num_files; ++f) {
            uint32_t fl = v->files[f].flags;
            if ((fl & CRG_IDX_F_ALWAYS_SCAN) == 0 &&
                (!binary_as_text || (fl & CRG_IDX_F_BINARY) == 0)) {
                continue;
            }
            while (ia < union_len && union_buf[ia] < f) {
                tmp_buf[out_n++] = union_buf[ia++];
            }
            if (ia < union_len && union_buf[ia] == f) {
                tmp_buf[out_n++] = union_buf[ia++];
            } else {
                tmp_buf[out_n++] = f;
            }
        }
        while (ia < union_len) {
            tmp_buf[out_n++] = union_buf[ia++];
        }
        free(union_buf);
        union_buf = tmp_buf;
        tmp_buf = nullptr;
        union_len = out_n;
    }

    free(branch_buf);
    free(tmp_buf);
    *out_cands = union_buf;
    *out_count = union_len;
    return true;
}

// -----------------------------------------------------------------------------
// Ultra-Fast Parallel Freshness Verifier (100% Freshness Guarantee!)
// -----------------------------------------------------------------------------

typedef struct {
    const crg_idx_view_t *view;
    int root_fd;
    bool follow_symlinks;
    uint32_t num_workers;

    uint8_t *modified; // [num_files]: 1 if existing file's (size/mtime/ino) changed
    uint8_t *deleted;  // [num_files]: 1 if existing file disappeared
    alignas(CRG_CACHE_LINE) _Atomic uint32_t next_dir;
    _Atomic uint8_t dir_changed;
    _Atomic uint8_t corrupt;
    _Atomic uint32_t modified_count;
    _Atomic uint32_t deleted_count;
} verify_ctx_t;

typedef struct {
    verify_ctx_t *vctx;
    uint32_t wid;
} verify_arg_t;

#if defined(__APPLE__)
static uint32_t find_file_in_dir_slice(const crg_idx_view_t *v, const crg_idx_dir_t *di,
                                       const char *name, uint32_t nlen) {
    uint32_t lo = di->first_file;
    uint32_t hi = di->first_file + di->file_count;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        const crg_idx_file_t *fi = &v->files[mid];
        const char *fname = v->paths + fi->path_off + fi->name_off;
        uint32_t flen = fi->path_len - fi->name_off;
        uint32_t minl = (flen < nlen) ? flen : nlen;
        int cmp = (minl > 0) ? memcmp(fname, name, minl) : 0;
        if (cmp == 0) {
            if (flen == nlen) {
                return mid;
            }
            cmp = (flen < nlen) ? -1 : 1;
        }
        if (cmp < 0) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return UINT32_MAX;
}
#endif

static void *verify_worker(void *arg) {
    verify_arg_t *va = (verify_arg_t *)arg;
    verify_ctx_t *vctx = va->vctx;
    const crg_idx_view_t *v = vctx->view;
    uint32_t ndirs = v->hdr->num_dirs;

#if defined(__APPLE__)
    (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif

    int stat_flags = vctx->follow_symlinks ? 0 : AT_SYMLINK_NOFOLLOW;

#if defined(__APPLE__)
    uint8_t *seen_local = nullptr;
    size_t seen_cap = 0;
    struct attrlist alist;
    memset(&alist, 0, sizeof(alist));
    alist.bitmapcount = ATTR_BIT_MAP_COUNT;
    alist.commonattr = ATTR_CMN_RETURNED_ATTRS | ATTR_CMN_NAME | ATTR_CMN_OBJTYPE |
                       ATTR_CMN_MODTIME | ATTR_CMN_FILEID;
    alist.fileattr = ATTR_FILE_DATALENGTH;
    constexpr size_t BULK_CAP = 65536;
    char *bulk_buf = (char *)malloc(BULK_CAP);
#endif

    for (;;) {
        uint32_t d = atomic_fetch_add_explicit(&vctx->next_dir, 1u, memory_order_relaxed);
        if (d >= ndirs) {
            break;
        }
        const crg_idx_dir_t *di = &v->dirs[d];
        if (((uint64_t)di->path_off + (uint64_t)di->path_len >= v->hdr->paths_len &&
             v->hdr->paths_len > 0) ||
            (uint64_t)di->first_file + (uint64_t)di->file_count > (uint64_t)v->hdr->num_files) {
            atomic_store_explicit(&vctx->corrupt, 1, memory_order_relaxed);
            break;
        }
        const char *dpath = (di->path_len == 0) ? "." : (v->paths + di->path_off);
        int dirfd = openat(vctx->root_fd, dpath, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        if (dirfd < 0) {
            atomic_store_explicit(&vctx->dir_changed, 1, memory_order_relaxed);
            for (uint32_t k = 0; k < di->file_count; ++k) {
                vctx->deleted[di->first_file + k] = 1;
            }
            if (di->file_count > 0) {
                atomic_fetch_add_explicit(&vctx->deleted_count, di->file_count,
                                          memory_order_relaxed);
            }
            continue;
        }

        struct stat dst;
        if (fstat(dirfd, &dst) != 0) {
            atomic_store_explicit(&vctx->dir_changed, 1, memory_order_relaxed);
            close(dirfd);
            continue;
        }
        int64_t d_msec = 0;
        int64_t d_mnsec = 0;
        stat_extract_mtime(&dst, &d_msec, &d_mnsec);
        if (d_msec != di->mtime_sec || d_mnsec != di->mtime_nsec ||
            (uint64_t)dst.st_ino != di->ino) {
            atomic_store_explicit(&vctx->dir_changed, 1, memory_order_relaxed);
        }

        if (di->file_count == 0) {
            close(dirfd);
            continue;
        }

        bool checked_via_bulk = false;
#if defined(__APPLE__)
        if (!vctx->follow_symlinks && bulk_buf != nullptr) {
            if (di->file_count > seen_cap) {
                uint8_t *ns = (uint8_t *)realloc(seen_local, di->file_count);
                if (ns != nullptr) {
                    seen_local = ns;
                    seen_cap = di->file_count;
                }
            }
            if (seen_local != nullptr) {
                memset(seen_local, 0, di->file_count);
                bool bulk_ok = true;
                for (;;) {
                    int cnt = getattrlistbulk(dirfd, &alist, bulk_buf, BULK_CAP, 0);
                    if (cnt < 0) {
                        if (errno == EINTR) {
                            continue;
                        }
                        bulk_ok = false;
                        break;
                    }
                    if (cnt == 0) {
                        break;
                    }
                    size_t off = 0;
                    for (int i = 0; i < cnt; ++i) {
                        if (off + sizeof(uint32_t) > BULK_CAP) {
                            break;
                        }
                        uint32_t elen = 0;
                        memcpy(&elen, bulk_buf + off, sizeof(elen));
                        if (elen < sizeof(uint32_t) || off + elen > BULK_CAP) {
                            break;
                        }
                        const char *es = bulk_buf + off;
                        const char *ee = es + elen;
                        const char *p = es + sizeof(uint32_t);
                        off += elen;

                        if (p + sizeof(attribute_set_t) > ee) {
                            continue;
                        }
                        attribute_set_t ret;
                        memcpy(&ret, p, sizeof(ret));
                        p += sizeof(ret);

                        const char *name = nullptr;
                        uint32_t nlen = 0;
                        if ((ret.commonattr & ATTR_CMN_NAME) != 0) {
                            if (p + sizeof(attrreference_t) > ee) {
                                continue;
                            }
                            const char *rp = p;
                            attrreference_t nr;
                            memcpy(&nr, p, sizeof(nr));
                            p += sizeof(nr);
                            if (nr.attr_dataoffset >= 0 && nr.attr_length > 0) {
                                const char *np = rp + nr.attr_dataoffset;
                                if (np >= es && np + nr.attr_length <= ee) {
                                    name = np;
                                    nlen = nr.attr_length;
                                    if (nlen > 0 && name[nlen - 1] == '\0') {
                                        nlen--;
                                    }
                                }
                            }
                        }
                        if (name == nullptr || nlen == 0) {
                            continue;
                        }

                        fsobj_type_t ot = VNON;
                        if ((ret.commonattr & ATTR_CMN_OBJTYPE) != 0) {
                            if (p + sizeof(ot) > ee) {
                                continue;
                            }
                            memcpy(&ot, p, sizeof(ot));
                            p += sizeof(ot);
                        }
                        if (ot != VREG) {
                            continue;
                        }

                        struct timespec mt = {0, 0};
                        if ((ret.commonattr & ATTR_CMN_MODTIME) != 0) {
                            if (p + sizeof(mt) > ee) {
                                continue;
                            }
                            memcpy(&mt, p, sizeof(mt));
                            p += sizeof(mt);
                        }

                        uint64_t fino = 0;
                        if ((ret.commonattr & ATTR_CMN_FILEID) != 0) {
                            if (p + sizeof(fino) > ee) {
                                continue;
                            }
                            memcpy(&fino, p, sizeof(fino));
                            p += sizeof(fino);
                        }

                        uint64_t fsz = 0;
                        if ((ret.fileattr & ATTR_FILE_DATALENGTH) != 0) {
                            if (p + sizeof(off_t) > ee) {
                                continue;
                            }
                            off_t dl = 0;
                            memcpy(&dl, p, sizeof(dl));
                            p += sizeof(dl);
                            if (dl >= 0) {
                                fsz = (uint64_t)dl;
                            }
                        }

                        uint32_t fid = find_file_in_dir_slice(v, di, name, nlen);
                        if (fid != UINT32_MAX) {
                            seen_local[fid - di->first_file] = 1;
                            const crg_idx_file_t *fi = &v->files[fid];
                            if (fsz != fi->size || (int64_t)mt.tv_sec != fi->mtime_sec ||
                                (int64_t)mt.tv_nsec != fi->mtime_nsec || fino != fi->ino) {
                                vctx->modified[fid] = 1;
                                atomic_fetch_add_explicit(&vctx->modified_count, 1u,
                                                          memory_order_relaxed);
                            }
                        }
                    }
                }
                if (bulk_ok) {
                    checked_via_bulk = true;
                    for (uint32_t k = 0; k < di->file_count; ++k) {
                        if (seen_local[k] == 0) {
                            vctx->deleted[di->first_file + k] = 1;
                            atomic_fetch_add_explicit(&vctx->deleted_count, 1u,
                                                      memory_order_relaxed);
                        }
                    }
                }
            }
        }
#endif

        if (!checked_via_bulk) {
            for (uint32_t k = 0; k < di->file_count; ++k) {
                uint32_t fid = di->first_file + k;
                const crg_idx_file_t *fi = &v->files[fid];
                if ((uint64_t)fi->path_off + (uint64_t)fi->path_len >= v->hdr->paths_len ||
                    fi->name_off > fi->path_len) {
                    atomic_store_explicit(&vctx->corrupt, 1, memory_order_relaxed);
                    break;
                }
                const char *bname = v->paths + fi->path_off + fi->name_off;
                struct stat fst;
                if (fstatat(dirfd, bname, &fst, stat_flags) != 0 || !S_ISREG(fst.st_mode)) {
                    vctx->deleted[fid] = 1;
                    atomic_fetch_add_explicit(&vctx->deleted_count, 1u, memory_order_relaxed);
                    continue;
                }
                int64_t msec = 0;
                int64_t mnsec = 0;
                stat_extract_mtime(&fst, &msec, &mnsec);
                uint64_t fsz = (fst.st_size >= 0) ? (uint64_t)fst.st_size : 0ULL;
                if (fsz != fi->size || msec != fi->mtime_sec || mnsec != fi->mtime_nsec ||
                    (uint64_t)fst.st_ino != fi->ino) {
                    vctx->modified[fid] = 1;
                    atomic_fetch_add_explicit(&vctx->modified_count, 1u, memory_order_relaxed);
                }
            }
        }

        close(dirfd);
    }

#if defined(__APPLE__)
    free(bulk_buf);
    free(seen_local);
#endif
    return nullptr;
}

// -----------------------------------------------------------------------------
// Candidate Search Execution (Serial for <=32 files, Parallel for >32 files)
// -----------------------------------------------------------------------------

typedef struct {
    const char *rel_path;
    uint32_t rel_len;
    uint32_t name_off;
    uint64_t known_size;
    bool has_known_size;
} search_target_t;

static int cmp_target_path(const char *a, const char *b) {
    for (;;) {
        unsigned char ca = (unsigned char)*a;
        unsigned char cb = (unsigned char)*b;
        if (ca == cb) {
            if (ca == '\0') {
                return 0;
            }
            a++;
            b++;
            continue;
        }
        int va = (ca == '\0') ? -2 : (ca == '/') ? -1 : (int)ca;
        int vb = (cb == '\0') ? -2 : (cb == '/') ? -1 : (int)cb;
        return (va < vb) ? -1 : 1;
    }
}

static int cmp_search_target(const void *a, const void *b) {
    const search_target_t *ta = (const search_target_t *)a;
    const search_target_t *tb = (const search_target_t *)b;
    return cmp_target_path(ta->rel_path, tb->rel_path);
}

static int cmp_search_target_rev(const void *a, const void *b) {
    return -cmp_search_target(a, b);
}

typedef struct {
    const crg_config_t *cfg;
    const crg_pattern_t *pat;
    crg_output_t *out;
    _Atomic uint8_t *stop_flag;
    int root_fd;
    const char *disp_prefix;
    size_t disp_prefix_len;
    const search_target_t *targets;
    size_t count;
    bool use_batch_out;
    _Atomic size_t next_idx;
} cand_search_ctx_t;

static void search_one_target(const cand_search_ctx_t *sctx, crg_search_worker_t *sw,
                              const search_target_t *t, char *disp_buf, size_t disp_cap) {
    const char *disp = t->rel_path;
    size_t dlen = t->rel_len;
    if (sctx->disp_prefix_len > 0) {
        size_t need = sctx->disp_prefix_len + (size_t)t->rel_len;
        if (need < disp_cap) {
            memcpy(disp_buf, sctx->disp_prefix, sctx->disp_prefix_len);
            memcpy(disp_buf + sctx->disp_prefix_len, t->rel_path, (size_t)t->rel_len + 1u);
            disp = disp_buf;
            dlen = need;
        }
    }
    crg_search_file_at_sized(sctx->cfg, sctx->pat, sctx->out, sw, sctx->root_fd, t->rel_path, disp,
                             dlen, false, t->known_size, t->has_known_size, sctx->stop_flag);
}

static void *cand_search_worker(void *arg) {
    cand_search_ctx_t *sctx = (cand_search_ctx_t *)arg;
#if defined(__APPLE__)
    (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif

    crg_search_worker_t sw;
    (void)crg_search_worker_init(&sw, sctx->pat);
    sw.use_batch_out = sctx->use_batch_out;
    char disp_buf[PATH_MAX];

    for (;;) {
        if (CRG_UNLIKELY(atomic_load_explicit(sctx->stop_flag, memory_order_relaxed) != 0)) {
            break;
        }
        size_t start = atomic_fetch_add_explicit(&sctx->next_idx, 8u, memory_order_relaxed);
        if (start >= sctx->count) {
            break;
        }
        size_t end = start + 8u;
        if (end > sctx->count) {
            end = sctx->count;
        }
        for (size_t idx = start; idx < end; ++idx) {
            if (CRG_UNLIKELY(atomic_load_explicit(sctx->stop_flag, memory_order_relaxed) != 0)) {
                break;
            }
            search_one_target(sctx, &sw, &sctx->targets[idx], disp_buf, sizeof(disp_buf));
        }
    }

    crg_search_worker_flush(&sw, sctx->out);
    crg_search_worker_destroy(&sw);
    return nullptr;
}

static void execute_target_search(const crg_config_t *cfg, const crg_pattern_t *pat,
                                  crg_output_t *out, _Atomic uint8_t *stop_flag, int root_fd,
                                  const char *disp_prefix, size_t disp_prefix_len,
                                  search_target_t *targets, size_t count) {
    if (count == 0) {
        return;
    }

    bool do_sort = (cfg->sort_mode == CRG_SORT_PATH || cfg->sort_path);
    if (do_sort && count > 1) {
        qsort(targets, count, sizeof(search_target_t),
              cfg->sort_reverse ? cmp_search_target_rev : cmp_search_target);
    }

    bool use_batch_out = !do_sort && !cfg->heading && !cfg->json_output &&
                         (cfg->files_with_matches || cfg->count_only || cfg->count_matches);

    cand_search_ctx_t sctx = {
        .cfg = cfg,
        .pat = pat,
        .out = out,
        .stop_flag = stop_flag,
        .root_fd = root_fd,
        .disp_prefix = disp_prefix,
        .disp_prefix_len = disp_prefix_len,
        .targets = targets,
        .count = count,
        .use_batch_out = use_batch_out,
        .next_idx = 0,
    };

    uint32_t nw = cache_thread_count(cfg);
    if (do_sort || count <= 32u || nw <= 1u) {
        (void)cand_search_worker(&sctx);
        return;
    }
    if ((size_t)nw > count) {
        nw = (uint32_t)count;
    }

    pthread_t tids[CRG_IDX_MAX_WORKERS];
    uint32_t spawned = 0;
    for (uint32_t i = 1; i < nw; ++i) {
        if (pthread_create(&tids[i], nullptr, cand_search_worker, &sctx) != 0) {
            break;
        }
        spawned++;
    }
    (void)cand_search_worker(&sctx);
    for (uint32_t i = 1; i <= spawned; ++i) {
        pthread_join(tids[i], nullptr);
    }
}

static bool filter_target_allowed(const crg_config_t *cfg, crg_ignore_ctx_t *filter_ictx,
                                  const crg_ignore_frame_t *filter_frame, const char *rel_path,
                                  uint32_t rel_len, uint32_t name_off, uint64_t size,
                                  bool has_size) {
    if (cfg->max_filesize > 0 && has_size && size > cfg->max_filesize) {
        return false;
    }
    if (filter_ictx == nullptr) {
        return true;
    }
    const char *name = rel_path + name_off;
    size_t nlen = (size_t)(rel_len - name_off);
    if (cfg->glob_count > 0) {
        crg_ign_decision_t dec =
            crg_ignore_eval(filter_ictx, filter_frame, rel_path, rel_len, name, nlen, false);
        if (dec == CRG_IGN_IGNORED) {
            return false;
        }
    }
    return crg_ignore_file_allowed(filter_ictx, rel_path, rel_len, name, nlen);
}

// -----------------------------------------------------------------------------
// Public Entry Point: crg_cache_try_search()
// -----------------------------------------------------------------------------

bool crg_cache_try_search(const crg_config_t *cfg, const crg_pattern_t *pat, crg_output_t *out,
                          _Atomic uint8_t *stop_flag) {
    if (!cfg->use_cache || pat == nullptr) {
        return false;
    }

    // Check eligibility: single directory root, standard search modes
    if (cfg->search_stdin || cfg->path_count != 1 || cfg->list_files || cfg->invert_match ||
        cfg->files_without_match || cfg->passthru || cfg->include_zero || cfg->stats ||
        cfg->json_output || cfg->follow_symlinks || cfg->max_depth != UINT32_MAX ||
        cfg->ignore_file_count > 0 || cfg->no_ignore_parent || cfg->no_ignore_global ||
        cfg->no_ignore_exclude || cfg->no_ignore_files || cfg->no_require_git) {
        return false;
    }
    if (cfg->sort_mode == CRG_SORT_MODIFIED || cfg->sort_mode == CRG_SORT_ACCESSED ||
        cfg->sort_mode == CRG_SORT_CREATED) {
        return false;
    }

    const char *raw_root = cfg->paths[0];
    if (strcmp(raw_root, "-") == 0) {
        return false;
    }

    // Must extract at least one sound >=3-byte literal (or prove never_matches)
    const char *const *q_lits = nullptr;
    const size_t *q_lens = nullptr;
    size_t q_count = 0;
    if (!crg_pattern_get_index_literals(pat, &q_lits, &q_lens, &q_count)) {
        return false;
    }

    struct stat rst;
    if (stat(raw_root, &rst) != 0 || !S_ISDIR(rst.st_mode)) {
        return false;
    }

    char abs_root[PATH_MAX];
    if (realpath(raw_root, abs_root) == nullptr) {
        return false;
    }

    uint64_t root_hash = crg_hash_bytes(abs_root, strlen(abs_root));
    uint32_t scope_flags = compute_scope_flags(cfg);
    char cache_dir[PATH_MAX];
    char cache_file[PATH_MAX];
    if (!resolve_cache_file_path(root_hash, scope_flags, cache_dir, sizeof(cache_dir), cache_file,
                                 sizeof(cache_file))) {
        return false;
    }

    int root_fd = open(abs_root, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (root_fd < 0) {
        return false;
    }

    // Exact display prefix matching walk.c
    char disp_prefix[PATH_MAX];
    size_t rlen = strlen(raw_root);
    if (rlen >= sizeof(disp_prefix) - 2u) {
        close(root_fd);
        return false;
    }
    memcpy(disp_prefix, raw_root, rlen);
    disp_prefix[rlen] = '\0';
    while (rlen > 1 && disp_prefix[rlen - 1] == '/') {
        disp_prefix[--rlen] = '\0';
    }
    if (!cfg->has_explicit_paths && rlen == 1 && disp_prefix[0] == '.') {
        disp_prefix[0] = '\0';
        rlen = 0;
    } else if (rlen > 0 && disp_prefix[rlen - 1] != '/') {
        disp_prefix[rlen++] = '/';
        disp_prefix[rlen] = '\0';
    }

    // Optional query-time -g/-t/-T filter context
    crg_ignore_ctx_t *filter_ictx = nullptr;
    crg_ignore_frame_t *filter_frame = nullptr;
    if (cfg->glob_count > 0 || cfg->type_count > 0 || cfg->type_not_count > 0) {
        crg_config_t fcfg = *cfg;
        fcfg.no_ignore = true;
        fcfg.no_ignore_dot = true;
        fcfg.no_ignore_vcs = true;
        fcfg.no_ignore_global = true;
        fcfg.no_ignore_exclude = true;
        fcfg.no_ignore_files = true;
        fcfg.no_ignore_parent = true;
        filter_ictx = crg_ignore_ctx_new(&fcfg, abs_root, false);
        if (filter_ictx != nullptr) {
            filter_frame = crg_ignore_root_frame(filter_ictx);
        }
    }

    // 1. Try opening & validating existing mmap'd cache file
    void *mapped = MAP_FAILED;
    size_t map_size = 0;
    crg_idx_view_t view;
    bool have_valid_idx = false;

    int cfd = open(cache_file, O_RDONLY | O_CLOEXEC);
    if (cfd >= 0) {
        struct stat cst;
        if (fstat(cfd, &cst) == 0 && cst.st_size > 0) {
            map_size = (size_t)cst.st_size;
            mapped = mmap(nullptr, map_size, PROT_READ, MAP_PRIVATE, cfd, 0);
            if (mapped != MAP_FAILED) {
                if (idx_view_init(mapped, map_size, root_hash, scope_flags, &view)) {
                    have_valid_idx = true;
                } else {
                    munmap(mapped, map_size);
                    mapped = MAP_FAILED;
                    map_size = 0;
                }
            }
        }
        close(cfd);
    }

    bool binary_as_text = (cfg->binary_mode == CRG_BINARY_TEXT);

    // 2. COLD BUILD PATH (no cache or corrupt cache)
    if (!have_valid_idx) {
        tree_snap_t snap;
        if (!collect_tree_snapshot(cfg, root_fd, abs_root, &snap)) {
            crg_ignore_ctx_destroy(filter_ictx);
            close(root_fd);
            return false;
        }

        bool built = build_and_write_index(cfg, root_fd, root_hash, scope_flags, &snap, nullptr,
                                           nullptr, nullptr, nullptr, cache_dir, cache_file);
        if (built) {
            // Re-open the fresh index and run candidate search immediately
            int cfd2 = open(cache_file, O_RDONLY | O_CLOEXEC);
            if (cfd2 >= 0) {
                struct stat cst2;
                if (fstat(cfd2, &cst2) == 0 && cst2.st_size > 0) {
                    map_size = (size_t)cst2.st_size;
                    mapped = mmap(nullptr, map_size, PROT_READ, MAP_PRIVATE, cfd2, 0);
                    if (mapped != MAP_FAILED &&
                        idx_view_init(mapped, map_size, root_hash, scope_flags, &view)) {
                        uint32_t *cands = nullptr;
                        size_t cand_cnt = 0;
                        if (query_index_candidates(&view, q_lits, q_lens, q_count, binary_as_text,
                                                   &cands, &cand_cnt)) {
                            search_target_t *targets =
                                (cand_cnt > 0) ? (search_target_t *)malloc(
                                                     cand_cnt * sizeof(search_target_t))
                                               : nullptr;
                            size_t tcnt = 0;
                            for (size_t i = 0; i < cand_cnt && targets != nullptr; ++i) {
                                const crg_idx_file_t *fi = &view.files[cands[i]];
                                const char *rp = view.paths + fi->path_off;
                                if (filter_target_allowed(cfg, filter_ictx, filter_frame, rp,
                                                          fi->path_len, fi->name_off, fi->size,
                                                          true)) {
                                    targets[tcnt++] = (search_target_t){
                                        .rel_path = rp,
                                        .rel_len = fi->path_len,
                                        .name_off = fi->name_off,
                                        .known_size = fi->size,
                                        .has_known_size = true,
                                    };
                                }
                            }
                            execute_target_search(cfg, pat, out, stop_flag, root_fd, disp_prefix,
                                                  rlen, targets, tcnt);
                            free(targets);
                            free(cands);
                            munmap(mapped, map_size);
                            close(cfd2);
                            tree_snap_destroy(&snap);
                            crg_ignore_ctx_destroy(filter_ictx);
                            close(root_fd);
                            return true;
                        }
                        if (mapped != MAP_FAILED) {
                            munmap(mapped, map_size);
                        }
                    }
                }
                close(cfd2);
            }
        }

        // If cache dir wasn't writable, still search the snapshot we already collected or fall back
        tree_snap_destroy(&snap);
        crg_ignore_ctx_destroy(filter_ictx);
        close(root_fd);
        return false;
    }

    // 3. WARM QUERY PATH: Step 3a — Query trigram postings first (~0.2-1.0 ms)
    uint32_t *cands = nullptr;
    size_t cand_cnt = 0;
    if (!query_index_candidates(&view, q_lits, q_lens, q_count, binary_as_text, &cands,
                                &cand_cnt)) {
        // Corrupt postings detected -> unlink & rebuild cleanly
        munmap(mapped, map_size);
        (void)unlink(cache_file);
        crg_ignore_ctx_destroy(filter_ictx);
        close(root_fd);
        return false;
    }

    // Step 3b — Verify 100% freshness across ignore files, directories, and all tracked files!
    bool ign_changed = false;
    for (uint32_t g = 0; g < view.hdr->num_ignore_files; ++g) {
        const crg_idx_ign_t *ig = &view.ign_files[g];
        if ((uint64_t)ig->path_off + (uint64_t)ig->path_len >= view.hdr->paths_len) {
            munmap(mapped, map_size);
            (void)unlink(cache_file);
            free(cands);
            crg_ignore_ctx_destroy(filter_ictx);
            close(root_fd);
            return false;
        }
        struct stat ist;
        if (fstatat(root_fd, view.paths + ig->path_off, &ist, 0) != 0) {
            ign_changed = true;
            break;
        }
        int64_t ims = 0;
        int64_t imns = 0;
        stat_extract_mtime(&ist, &ims, &imns);
        uint64_t isz = (ist.st_size >= 0) ? (uint64_t)ist.st_size : 0ULL;
        if (isz != ig->size || ims != ig->mtime_sec || imns != ig->mtime_nsec ||
            (uint64_t)ist.st_ino != ig->ino) {
            ign_changed = true;
            break;
        }
    }

    uint32_t nfiles = view.hdr->num_files;
    uint8_t *modified = (uint8_t *)calloc(nfiles > 0 ? nfiles : 1u, 1);
    uint8_t *deleted = (uint8_t *)calloc(nfiles > 0 ? nfiles : 1u, 1);
    if (modified == nullptr || deleted == nullptr) {
        free(modified);
        free(deleted);
        free(cands);
        munmap(mapped, map_size);
        crg_ignore_ctx_destroy(filter_ictx);
        close(root_fd);
        return false;
    }

    bool any_dir_changed = ign_changed;
    bool verify_corrupt = false;
    uint32_t mod_cnt = 0;
    uint32_t del_cnt = 0;

    if (!ign_changed && view.hdr->num_dirs > 0) {
        verify_ctx_t vctx = {
            .view = &view,
            .root_fd = root_fd,
            .follow_symlinks = cfg->follow_symlinks,
            .num_workers = cache_thread_count(cfg),
            .modified = modified,
            .deleted = deleted,
            .next_dir = 0,
            .dir_changed = 0,
            .corrupt = 0,
            .modified_count = 0,
            .deleted_count = 0,
        };
        if (vctx.num_workers > view.hdr->num_dirs) {
            vctx.num_workers = view.hdr->num_dirs;
        }
        if (vctx.num_workers < 1u) {
            vctx.num_workers = 1u;
        }

        pthread_t tids[CRG_IDX_MAX_WORKERS];
        verify_arg_t vargs[CRG_IDX_MAX_WORKERS];
        uint32_t spawned = 0;
        for (uint32_t i = 0; i < vctx.num_workers; ++i) {
            vargs[i].vctx = &vctx;
            vargs[i].wid = i;
        }
        for (uint32_t i = 1; i < vctx.num_workers; ++i) {
            if (pthread_create(&tids[i], nullptr, verify_worker, &vargs[i]) != 0) {
                break;
            }
            spawned++;
        }
        (void)verify_worker(&vargs[0]);
        for (uint32_t i = 1; i <= spawned; ++i) {
            pthread_join(tids[i], nullptr);
        }

        any_dir_changed = (atomic_load_explicit(&vctx.dir_changed, memory_order_relaxed) != 0);
        verify_corrupt = (atomic_load_explicit(&vctx.corrupt, memory_order_relaxed) != 0);
        mod_cnt = atomic_load_explicit(&vctx.modified_count, memory_order_relaxed);
        del_cnt = atomic_load_explicit(&vctx.deleted_count, memory_order_relaxed);
    }

    if (CRG_UNLIKELY(verify_corrupt)) {
        free(modified);
        free(deleted);
        free(cands);
        munmap(mapped, map_size);
        (void)unlink(cache_file);
        crg_ignore_ctx_destroy(filter_ictx);
        close(root_fd);
        return false;
    }

    // Outcome 1 (Fastest path — 0 files added/modified/deleted, 0 dirs changed):
    if (!any_dir_changed && mod_cnt == 0 && del_cnt == 0) {
        search_target_t *targets =
            (cand_cnt > 0) ? (search_target_t *)malloc(cand_cnt * sizeof(search_target_t))
                           : nullptr;
        size_t tcnt = 0;
        for (size_t i = 0; i < cand_cnt && targets != nullptr; ++i) {
            const crg_idx_file_t *fi = &view.files[cands[i]];
            if ((uint64_t)fi->path_off + (uint64_t)fi->path_len >= view.hdr->paths_len ||
                fi->name_off > fi->path_len) {
                continue;
            }
            const char *rp = view.paths + fi->path_off;
            if (filter_target_allowed(cfg, filter_ictx, filter_frame, rp, fi->path_len,
                                      fi->name_off, fi->size, true)) {
                targets[tcnt++] = (search_target_t){
                    .rel_path = rp,
                    .rel_len = fi->path_len,
                    .name_off = fi->name_off,
                    .known_size = fi->size,
                    .has_known_size = true,
                };
            }
        }
        execute_target_search(cfg, pat, out, stop_flag, root_fd, disp_prefix, rlen, targets, tcnt);
#if CRG_FAST_EXIT_ALLOWED
        return true;
#else
        free(targets);
        free(modified);
        free(deleted);
        free(cands);
        munmap(mapped, map_size);
        crg_ignore_ctx_destroy(filter_ictx);
        close(root_fd);
        return true;
#endif
    }

    // Outcome 2 & 3 (Files edited, added, deleted, or dirs/ignore-files changed):
    // Collect fresh tree snapshot (~10-15 ms), diff against old index to identify unchanged vs dirty,
    // search (unchanged_candidates U dirty_files) immediately, then refresh cache incrementally!
    tree_snap_t snap;
    if (!collect_tree_snapshot(cfg, root_fd, abs_root, &snap)) {
        free(modified);
        free(deleted);
        free(cands);
        munmap(mapped, map_size);
        crg_ignore_ctx_destroy(filter_ictx);
        close(root_fd);
        return false;
    }

    uint32_t new_nfiles = (uint32_t)snap.file_count;
    uint32_t *old_to_new = (uint32_t *)malloc((nfiles > 0 ? nfiles : 1u) * sizeof(uint32_t));
    uint8_t *extract_mask = (uint8_t *)malloc(new_nfiles > 0 ? new_nfiles : 1u);
    uint32_t *inherited_flags = (uint32_t *)calloc(new_nfiles > 0 ? new_nfiles : 1u, sizeof(uint32_t));
    uint8_t *cand_new_bitmap = (uint8_t *)calloc(new_nfiles > 0 ? new_nfiles : 1u, 1);

    if (old_to_new == nullptr || extract_mask == nullptr || inherited_flags == nullptr ||
        cand_new_bitmap == nullptr) {
        free(old_to_new);
        free(extract_mask);
        free(inherited_flags);
        free(cand_new_bitmap);
        tree_snap_destroy(&snap);
        free(modified);
        free(deleted);
        free(cands);
        munmap(mapped, map_size);
        crg_ignore_ctx_destroy(filter_ictx);
        close(root_fd);
        return false;
    }

    for (uint32_t i = 0; i < nfiles; ++i) {
        old_to_new[i] = UINT32_MAX;
    }

    size_t dirty_new_cnt = 0;
    for (uint32_t nf = 0; nf < new_nfiles; ++nf) {
        const snap_file_t *sf = &snap.files[nf];
        uint32_t ofid = idx_lookup_file(&view, sf->rel_path, sf->path_len);
        if (ofid != CRG_IDX_EMPTY_SLOT) {
            const crg_idx_file_t *ofi = &view.files[ofid];
            if (sf->size == ofi->size && sf->mtime_sec == ofi->mtime_sec &&
                sf->mtime_nsec == ofi->mtime_nsec && sf->ino == ofi->ino) {
                old_to_new[ofid] = nf;
                extract_mask[nf] = 0;
                inherited_flags[nf] = ofi->flags;
                continue;
            }
        }
        extract_mask[nf] = 1;
        cand_new_bitmap[nf] = 1; // Always scan added/modified files!
        dirty_new_cnt++;
    }

    // Map surviving trigram candidates from old_fid -> new_fid
    for (size_t i = 0; i < cand_cnt; ++i) {
        uint32_t nf = old_to_new[cands[i]];
        if (nf != UINT32_MAX) {
            cand_new_bitmap[nf] = 1;
        }
    }

    size_t target_cnt = 0;
    for (uint32_t nf = 0; nf < new_nfiles; ++nf) {
        if (cand_new_bitmap[nf]) {
            target_cnt++;
        }
    }

    search_target_t *targets =
        (target_cnt > 0) ? (search_target_t *)malloc(target_cnt * sizeof(search_target_t)) : nullptr;
    size_t tcnt = 0;
    for (uint32_t nf = 0; nf < new_nfiles && targets != nullptr; ++nf) {
        if (!cand_new_bitmap[nf]) {
            continue;
        }
        const snap_file_t *sf = &snap.files[nf];
        if (filter_target_allowed(cfg, filter_ictx, filter_frame, sf->rel_path, sf->path_len,
                                  sf->name_off, sf->size, true)) {
            targets[tcnt++] = (search_target_t){
                .rel_path = sf->rel_path,
                .rel_len = sf->path_len,
                .name_off = sf->name_off,
                .known_size = sf->size,
                .has_known_size = true,
            };
        }
    }

    execute_target_search(cfg, pat, out, stop_flag, root_fd, disp_prefix, rlen, targets, tcnt);
    free(targets);

    // Refresh cache atomically (incremental if < 25% dirty, else full rebuild)
    bool use_incremental = (dirty_new_cnt * 4u < (size_t)new_nfiles + 1u);
    (void)build_and_write_index(cfg, root_fd, root_hash, scope_flags, &snap,
                                use_incremental ? &view : nullptr,
                                use_incremental ? old_to_new : nullptr,
                                use_incremental ? extract_mask : nullptr,
                                use_incremental ? inherited_flags : nullptr, cache_dir, cache_file);

    free(old_to_new);
    free(extract_mask);
    free(inherited_flags);
    free(cand_new_bitmap);
    tree_snap_destroy(&snap);
    free(modified);
    free(deleted);
    free(cands);
    munmap(mapped, map_size);
    crg_ignore_ctx_destroy(filter_ictx);
    close(root_fd);
    return true;
}
