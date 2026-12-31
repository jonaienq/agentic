#include "cwt.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <pthread/qos.h>
#include <sys/attr.h>
#include <sys/vnode.h>
#elif defined(__linux__)
#include <sys/syscall.h>
#endif

static inline uint16_t read_be16(const uint8_t *p) {
    uint16_t v;
    memcpy(&v, p, sizeof(v));
#if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    return __builtin_bswap16(v);
#else
    return v;
#endif
}

static inline uint32_t read_be32(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, sizeof(v));
#if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    return __builtin_bswap32(v);
#else
    return v;
#endif
}

static inline uint64_t read_be64(const uint8_t *p) {
    uint64_t v;
    memcpy(&v, p, sizeof(v));
#if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    return __builtin_bswap64(v);
#else
    return v;
#endif
}

static inline int64_t stat_mtime_sec(const struct stat *st) {
#if defined(__APPLE__)
    return (int64_t)st->st_mtimespec.tv_sec;
#else
    return (int64_t)st->st_mtim.tv_sec;
#endif
}

static inline uint32_t stat_mtime_nsec(const struct stat *st) {
#if defined(__APPLE__)
    return (uint32_t)st->st_mtimespec.tv_nsec;
#else
    return (uint32_t)st->st_mtim.tv_nsec;
#endif
}

static inline bool is_hex_str(const char *s, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        unsigned char c = (unsigned char)s[i];
        bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
        if (!ok) {
            return false;
        }
    }
    return len == 40 || len == 64;
}

static size_t trim_trailing_ws(char *s, size_t len) {
    while (len > 0) {
        char c = s[len - 1];
        if (c == '\n' || c == '\r' || c == ' ' || c == '\t') {
            len--;
        } else {
            break;
        }
    }
    s[len] = '\0';
    return len;
}

const char *cwt_state_str(cwt_state_t state) {
    switch (state) {
    case CWT_STATE_NORMAL:
        return "normal";
    case CWT_STATE_MERGE:
        return "merge";
    case CWT_STATE_REBASE:
        return "rebase";
    case CWT_STATE_CHERRY_PICK:
        return "cherry-pick";
    case CWT_STATE_REVERT:
        return "revert";
    case CWT_STATE_BISECT:
        return "bisect";
    }
    return "normal";
}

const char *cwt_upstream_str(cwt_upstream_t upstream) {
    switch (upstream) {
    case CWT_UPSTREAM_UNKNOWN:
        return "unknown";
    case CWT_UPSTREAM_NONE:
        return "none";
    case CWT_UPSTREAM_SYNCED:
        return "synced";
    case CWT_UPSTREAM_DIVERGED:
        return "diverged";
    }
    return "unknown";
}

bool cwt_path_normalize(const char *src, char *dst, size_t dst_cap) {
    if (src == nullptr || dst == nullptr || dst_cap < 2) {
        return false;
    }
    bool is_abs = (src[0] == '/');
    const char *segs[512];
    size_t seg_lens[512];
    size_t nsegs = 0;

    const char *p = src;
    while (*p != '\0') {
        while (*p == '/') {
            p++;
        }
        if (*p == '\0') {
            break;
        }
        const char *start = p;
        while (*p != '\0' && *p != '/') {
            p++;
        }
        size_t slen = (size_t)(p - start);
        if (slen == 1 && start[0] == '.') {
            continue;
        }
        if (slen == 2 && start[0] == '.' && start[1] == '.') {
            if (nsegs > 0 && !(seg_lens[nsegs - 1] == 2 && segs[nsegs - 1][0] == '.' &&
                               segs[nsegs - 1][1] == '.')) {
                nsegs--;
            } else if (!is_abs) {
                if (nsegs >= 512) {
                    return false;
                }
                segs[nsegs] = start;
                seg_lens[nsegs] = slen;
                nsegs++;
            }
            continue;
        }
        if (nsegs >= 512) {
            return false;
        }
        segs[nsegs] = start;
        seg_lens[nsegs] = slen;
        nsegs++;
    }

    size_t out_len = 0;
    if (is_abs) {
        dst[out_len++] = '/';
    }
    for (size_t i = 0; i < nsegs; ++i) {
        if (i > 0) {
            if (out_len + 1 >= dst_cap) {
                return false;
            }
            dst[out_len++] = '/';
        }
        if (out_len + seg_lens[i] >= dst_cap) {
            return false;
        }
        memcpy(dst + out_len, segs[i], seg_lens[i]);
        out_len += seg_lens[i];
    }
    if (out_len == 0) {
        dst[out_len++] = '.';
    }
    dst[out_len] = '\0';
    return true;
}

bool cwt_path_join_normalize(const char *base, const char *rel, char *dst, size_t dst_cap) {
    if (rel == nullptr || dst == nullptr || dst_cap < 2) {
        return false;
    }
    if (rel[0] == '/') {
        return cwt_path_normalize(rel, dst, dst_cap);
    }
    if (base == nullptr || base[0] == '\0') {
        return cwt_path_normalize(rel, dst, dst_cap);
    }
    char joined[CWT_MAX_PATH * 2];
    size_t blen = strlen(base);
    size_t rlen = strlen(rel);
    if (blen + 1 + rlen >= sizeof(joined)) {
        return false;
    }
    memcpy(joined, base, blen);
    joined[blen] = '/';
    memcpy(joined + blen + 1, rel, rlen + 1);
    return cwt_path_normalize(joined, dst, dst_cap);
}

static bool read_small_file_at(int dir_fd, const char *rel_path, char *buf, size_t cap,
                               size_t *len_out, int64_t *mtime_out) {
    int fd = openat(dir_fd, rel_path, O_RDONLY | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) {
        return false;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        close(fd);
        return false;
    }
    if (mtime_out != nullptr) {
        *mtime_out = stat_mtime_sec(&st);
    }
    size_t total = 0;
    while (total + 1 < cap) {
        ssize_t n = read(fd, buf + total, cap - 1 - total);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            close(fd);
            return false;
        }
        if (n == 0) {
            break;
        }
        total += (size_t)n;
    }
    close(fd);
    buf[total] = '\0';
    if (len_out != nullptr) {
        *len_out = total;
    }
    return true;
}

static bool has_regular_file_at(int dir_fd, const char *rel_path) {
    int fd = openat(dir_fd, rel_path, O_RDONLY | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) {
        return false;
    }
    struct stat st;
    bool ok = (fstat(fd, &st) == 0 && S_ISREG(st.st_mode));
    close(fd);
    return ok;
}

static bool has_dir_at(int dir_fd, const char *rel_path) {
    int fd = openat(dir_fd, rel_path, O_RDONLY | O_DIRECTORY | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) {
        return false;
    }
    close(fd);
    return true;
}

static bool has_ctl_or_nul(const char *s, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        if (s[i] == '\0' || s[i] == '\n' || s[i] == '\r') {
            return true;
        }
    }
    return false;
}

static bool resolve_dirs_keep_fds(const char *wt_path, char *git_dir_out, size_t git_dir_cap,
                                  char *common_dir_out, size_t common_dir_cap, bool *is_linked_out,
                                  int *wt_fd_out, int *git_fd_out) {
    if (wt_fd_out != nullptr) *wt_fd_out = -1;
    if (git_fd_out != nullptr) *git_fd_out = -1;
    if (wt_path == nullptr || git_dir_out == nullptr || common_dir_out == nullptr) {
        return false;
    }
    int wt_fd = open(wt_path, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (wt_fd < 0) {
        return false;
    }

    int dotgit_fd = openat(wt_fd, ".git", O_RDONLY | O_NONBLOCK | O_CLOEXEC);
    if (dotgit_fd < 0) {
        close(wt_fd);
        return false;
    }

    struct stat st;
    if (fstat(dotgit_fd, &st) != 0) {
        close(dotgit_fd);
        close(wt_fd);
        return false;
    }

    if (S_ISDIR(st.st_mode)) {
        if (!cwt_path_join_normalize(wt_path, ".git", git_dir_out, git_dir_cap)) {
            close(dotgit_fd);
            close(wt_fd);
            return false;
        }
        size_t glen = strlen(git_dir_out);
        if (glen >= common_dir_cap) {
            close(dotgit_fd);
            close(wt_fd);
            return false;
        }
        memcpy(common_dir_out, git_dir_out, glen + 1);
        if (is_linked_out != nullptr) {
            *is_linked_out = false;
        }
        if (wt_fd_out != nullptr) {
            *wt_fd_out = wt_fd;
        } else {
            close(wt_fd);
        }
        if (git_fd_out != nullptr) {
            *git_fd_out = dotgit_fd;
        } else {
            close(dotgit_fd);
        }
        return true;
    }

    if (!S_ISREG(st.st_mode)) {
        close(dotgit_fd);
        close(wt_fd);
        return false;
    }

    char buf[CWT_MAX_PATH];
    size_t blen = 0;
    while (blen + 1 < sizeof(buf)) {
        ssize_t n = read(dotgit_fd, buf + blen, sizeof(buf) - 1 - blen);
        if (n < 0) {
            if (errno == EINTR) continue;
            close(dotgit_fd);
            close(wt_fd);
            return false;
        }
        if (n == 0) break;
        blen += (size_t)n;
    }
    close(dotgit_fd);
    buf[blen] = '\0';

    blen = trim_trailing_ws(buf, blen);
    if (blen < 7 || memcmp(buf, "gitdir:", 7) != 0) {
        close(wt_fd);
        return false;
    }
    const char *raw_dir = buf + 7;
    size_t raw_rem = blen - 7;
    while (raw_rem > 0 && (*raw_dir == ' ' || *raw_dir == '\t')) {
        raw_dir++;
        raw_rem--;
    }
    if (raw_rem == 0 || has_ctl_or_nul(raw_dir, raw_rem)) {
        close(wt_fd);
        return false;
    }

    if (!cwt_path_join_normalize(wt_path, raw_dir, git_dir_out, git_dir_cap)) {
        close(wt_fd);
        return false;
    }

    if (is_linked_out != nullptr) {
        *is_linked_out = true;
    }

    int gfd = open(git_dir_out, O_RDONLY | O_DIRECTORY | O_NONBLOCK | O_CLOEXEC);
    if (gfd < 0) {
        close(wt_fd);
        return false;
    }

    // Validate redirected gitdir actually looks like a Git directory (prevents `gitdir: /etc`
    // or arbitrary non-Git directory traversal traps).
    if (!has_regular_file_at(gfd, "HEAD")) {
        close(gfd);
        close(wt_fd);
        return false;
    }

    char cbuf[CWT_MAX_PATH];
    size_t clen = 0;
    bool common_ok = false;
    if (read_small_file_at(gfd, "commondir", cbuf, sizeof(cbuf), &clen, nullptr)) {
        clen = trim_trailing_ws(cbuf, clen);
        if (clen > 0 && !has_ctl_or_nul(cbuf, clen) &&
            cwt_path_join_normalize(git_dir_out, cbuf, common_dir_out, common_dir_cap)) {
            int cfd = open(common_dir_out, O_RDONLY | O_DIRECTORY | O_NONBLOCK | O_CLOEXEC);
            if (cfd >= 0) {
                if (has_dir_at(cfd, "objects") || has_regular_file_at(cfd, "HEAD")) {
                    common_ok = true;
                }
                close(cfd);
            }
        }
    }
    if (!common_ok) {
        size_t glen = strlen(git_dir_out);
        if (glen >= common_dir_cap) {
            close(gfd);
            close(wt_fd);
            return false;
        }
        memcpy(common_dir_out, git_dir_out, glen + 1);
    }

    if (wt_fd_out != nullptr) {
        *wt_fd_out = wt_fd;
    } else {
        close(wt_fd);
    }
    if (git_fd_out != nullptr) {
        *git_fd_out = gfd;
    } else {
        close(gfd);
    }
    return true;
}

bool cwt_git_resolve_dirs(const char *wt_path, char *git_dir_out, size_t git_dir_cap,
                          char *common_dir_out, size_t common_dir_cap, bool *is_linked_out) {
    return resolve_dirs_keep_fds(wt_path, git_dir_out, git_dir_cap, common_dir_out, common_dir_cap,
                                 is_linked_out, nullptr, nullptr);
}

// ---------------------------------------------------------------------------
// Shared Read-Only Common-Dir Cache (packed-refs, config, exclude, packfiles)
// ---------------------------------------------------------------------------

typedef struct {
    char pack_name[CWT_MAX_NAME];
    const uint8_t *idx_data;
    size_t idx_len;
    _Atomic bool pack_checked;
    const uint8_t *pack_data;
    size_t pack_len;
} cwt_pack_entry_t;

constexpr size_t CWT_COMMIT_TREE_SLOTS = 256u;

typedef struct {
    uint8_t commit_oid[20];
    uint8_t tree_oid[20];
    int64_t commit_ts;
    char commit_subject[128];
    bool used;
    bool has_meta;
} cwt_commit_tree_slot_t;

typedef struct {
    char common_dir[CWT_MAX_PATH];
    size_t common_dir_len;
    uint64_t key_hash;
    int common_fd;

    // Config (loaded eagerly once per common_dir, immutable after init)
    char *config_buf;
    size_t config_len;
    bool core_filemode;

    // Lazy packed-refs cache
    pthread_mutex_t packed_refs_mu;
    _Atomic bool packed_refs_loaded;
    const char *packed_refs_data;
    size_t packed_refs_len;
    size_t packed_refs_body_off;
    void *packed_refs_map;
    char *packed_refs_buf;
    int64_t packed_refs_mtime;
    bool packed_refs_sorted;

    // Lazy info/exclude cache
    pthread_mutex_t exclude_mu;
    _Atomic bool exclude_loaded;
    char *exclude_buf;
    size_t exclude_len;

    // Lazy packfile cache (objects/pack/*.idx + *.pack)
    pthread_mutex_t pack_mu;
    _Atomic bool packs_loaded;
    int pack_dir_fd;
    cwt_pack_entry_t *packs;
    size_t pack_count;

    // Commit OID -> Tree OID cache
    pthread_mutex_t tree_mu;
    cwt_commit_tree_slot_t commit_trees[CWT_COMMIT_TREE_SLOTS];
} cwt_common_entry_t;

struct cwt_common_cache {
    pthread_mutex_t mu;
    cwt_common_entry_t **entries;
    size_t count;
    size_t cap;
};

static bool parse_config_core_filemode(const char *cfg_buf, size_t clen) {
    bool filemode = true;
    bool in_core = false;
    const char *p = cfg_buf;
    const char *end = cfg_buf + clen;
    while (p < end) {
        const char *nl = (const char *)memchr(p, '\n', (size_t)(end - p));
        const char *le = nl != nullptr ? nl : end;
        while (p < le && (*p == ' ' || *p == '\t')) p++;
        while (le > p && (le[-1] == '\r' || le[-1] == ' ' || le[-1] == '\t')) le--;
        size_t len = (size_t)(le - p);
        if (len > 0 && p[0] == '[') {
            in_core = (len == 6u && memcmp(p, "[core]", 6u) == 0);
        } else if (len > 0 && in_core && p[0] != '#' && p[0] != ';') {
            const char *eq = (const char *)memchr(p, '=', len);
            if (eq != nullptr) {
                const char *ke = eq;
                while (ke > p && (ke[-1] == ' ' || ke[-1] == '\t')) ke--;
                size_t klen = (size_t)(ke - p);
                const char *vs = eq + 1;
                while (vs < le && (*vs == ' ' || *vs == '\t')) vs++;
                size_t vlen = (size_t)(le - vs);
                if (klen == 8u && memcmp(p, "filemode", 8u) == 0) {
                    if (vlen == 5u && memcmp(vs, "false", 5u) == 0) {
                        filemode = false;
                    } else if (vlen == 4u && memcmp(vs, "true", 4u) == 0) {
                        filemode = true;
                    }
                }
            }
        }
        p = nl != nullptr ? (nl + 1) : end;
    }
    return filemode;
}

static cwt_common_entry_t *cwt_common_entry_create(const char *common_dir, size_t dlen,
                                                   uint64_t khash) {
    int cfd = open(common_dir, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (cfd < 0) {
        return nullptr;
    }
    cwt_common_entry_t *ce = (cwt_common_entry_t *)calloc(1, sizeof(cwt_common_entry_t));
    if (ce == nullptr) {
        close(cfd);
        return nullptr;
    }
    memcpy(ce->common_dir, common_dir, dlen + 1);
    ce->common_dir_len = dlen;
    ce->key_hash = khash;
    ce->common_fd = cfd;
    ce->pack_dir_fd = -1;
    ce->core_filemode = true;

    pthread_mutex_init(&ce->packed_refs_mu, nullptr);
    atomic_init(&ce->packed_refs_loaded, false);
    pthread_mutex_init(&ce->exclude_mu, nullptr);
    atomic_init(&ce->exclude_loaded, false);
    pthread_mutex_init(&ce->pack_mu, nullptr);
    atomic_init(&ce->packs_loaded, false);
    pthread_mutex_init(&ce->tree_mu, nullptr);

    // Load config once per common_dir (max 32 KiB)
    char tmp_cfg[32768];
    size_t clen = 0;
    if (read_small_file_at(cfd, "config", tmp_cfg, sizeof(tmp_cfg), &clen, nullptr) && clen > 0) {
        ce->config_buf = (char *)malloc(clen + 1);
        if (ce->config_buf != nullptr) {
            memcpy(ce->config_buf, tmp_cfg, clen + 1);
            ce->config_len = clen;
            ce->core_filemode = parse_config_core_filemode(ce->config_buf, clen);
        }
    }

    return ce;
}

static void cwt_common_entry_destroy(cwt_common_entry_t *ce) {
    if (ce == nullptr) return;
    if (ce->packed_refs_map != nullptr) {
        munmap(ce->packed_refs_map, ce->packed_refs_len);
    }
    free(ce->packed_refs_buf);
    free(ce->config_buf);
    free(ce->exclude_buf);
    if (ce->packs != nullptr) {
        for (size_t i = 0; i < ce->pack_count; ++i) {
            if (ce->packs[i].idx_data != nullptr) {
                munmap((void *)(uintptr_t)ce->packs[i].idx_data, ce->packs[i].idx_len);
            }
            if (ce->packs[i].pack_data != nullptr) {
                munmap((void *)(uintptr_t)ce->packs[i].pack_data, ce->packs[i].pack_len);
            }
        }
        free(ce->packs);
    }
    if (ce->pack_dir_fd >= 0) close(ce->pack_dir_fd);
    if (ce->common_fd >= 0) close(ce->common_fd);
    pthread_mutex_destroy(&ce->packed_refs_mu);
    pthread_mutex_destroy(&ce->exclude_mu);
    pthread_mutex_destroy(&ce->pack_mu);
    pthread_mutex_destroy(&ce->tree_mu);
    free(ce);
}

cwt_common_cache_t *cwt_common_cache_create(void) {
    cwt_common_cache_t *cache = (cwt_common_cache_t *)calloc(1, sizeof(cwt_common_cache_t));
    if (cache == nullptr) return nullptr;
    if (pthread_mutex_init(&cache->mu, nullptr) != 0) {
        free(cache);
        return nullptr;
    }
    return cache;
}

void cwt_common_cache_destroy(cwt_common_cache_t *cache) {
    if (cache == nullptr) return;
    for (size_t i = 0; i < cache->count; ++i) {
        cwt_common_entry_destroy(cache->entries[i]);
    }
    free(cache->entries);
    pthread_mutex_destroy(&cache->mu);
    free(cache);
}

static cwt_common_entry_t *cwt_common_cache_get(cwt_common_cache_t *cache, const char *common_dir) {
    if (cache == nullptr || common_dir == nullptr) return nullptr;
    size_t dlen = strlen(common_dir);
    if (dlen >= CWT_MAX_PATH) return nullptr;
    uint64_t khash = ag_hash_bytes(common_dir, dlen);

    pthread_mutex_lock(&cache->mu);
    for (size_t i = 0; i < cache->count; ++i) {
        cwt_common_entry_t *e = cache->entries[i];
        if (e->key_hash == khash && e->common_dir_len == dlen &&
            memcmp(e->common_dir, common_dir, dlen) == 0) {
            pthread_mutex_unlock(&cache->mu);
            return e;
        }
    }

    cwt_common_entry_t *ce = cwt_common_entry_create(common_dir, dlen, khash);
    if (ce != nullptr) {
        if (cache->count == cache->cap) {
            size_t ncap = cache->cap == 0 ? 8 : cache->cap * 2;
            cwt_common_entry_t **ne =
                (cwt_common_entry_t **)realloc(cache->entries, ncap * sizeof(cwt_common_entry_t *));
            if (ne == nullptr) {
                pthread_mutex_unlock(&cache->mu);
                cwt_common_entry_destroy(ce);
                return nullptr;
            }
            cache->entries = ne;
            cache->cap = ncap;
        }
        cache->entries[cache->count++] = ce;
    }
    pthread_mutex_unlock(&cache->mu);
    return ce;
}

static bool parse_packed_ref_line(const char *p, const char *end, const char **rstart_out,
                                  size_t *rlen_out, size_t *sha_len_out) {
    const char *trimmed_end = end;
    if (trimmed_end > p && trimmed_end[-1] == '\r') {
        trimmed_end--;
    }
    size_t line_len = (size_t)(trimmed_end - p);
    if (line_len <= 41 || p[0] == '#' || p[0] == '^') {
        return false;
    }
    size_t sha_len = 0;
    if (p[40] == ' ') {
        sha_len = 40;
    } else if (line_len > 65 && p[64] == ' ') {
        sha_len = 64;
    } else {
        return false;
    }
    *rstart_out = p + sha_len + 1;
    *rlen_out = (size_t)(trimmed_end - *rstart_out);
    *sha_len_out = sha_len;
    return true;
}

static int cmp_ref_name(const char *a, size_t alen, const char *b, size_t blen) {
    size_t min_len = alen < blen ? alen : blen;
    int c = memcmp(a, b, min_len);
    if (c != 0) return c;
    if (alen < blen) return -1;
    if (alen > blen) return 1;
    return 0;
}

static bool search_packed_refs_linear(const char *p, const char *end, const char *ref_name,
                                      size_t ref_len, char *sha_out, size_t sha_cap) {
    while (p < end) {
        const char *nl = (const char *)memchr(p, '\n', (size_t)(end - p));
        const char *line_end = nl != nullptr ? nl : end;
        const char *rstart = nullptr;
        size_t rlen = 0;
        size_t sha_len = 0;
        if (parse_packed_ref_line(p, line_end, &rstart, &rlen, &sha_len) && rlen == ref_len &&
            memcmp(rstart, ref_name, ref_len) == 0 && is_hex_str(p, sha_len) &&
            sha_len < sha_cap) {
            memcpy(sha_out, p, sha_len);
            sha_out[sha_len] = '\0';
            return true;
        }
        p = nl != nullptr ? (nl + 1) : end;
    }
    return false;
}

static bool search_packed_refs_sorted(const char *start, const char *end, const char *ref_name,
                                      size_t ref_len, char *sha_out, size_t sha_cap) {
    const char *lo = start;
    const char *hi = end;

    while ((size_t)(hi - lo) > 512u) {
        const char *mid = lo + ((size_t)(hi - lo) >> 1);
        const char *nl = (const char *)memchr(mid, '\n', (size_t)(hi - mid));
        if (nl == nullptr || nl + 1 >= hi) {
            break;
        }
        const char *line = nl + 1;
        // Skip peeled-tag '^<sha>' or comment lines
        while (line < hi && (line[0] == '^' || line[0] == '#')) {
            const char *nl2 = (const char *)memchr(line, '\n', (size_t)(hi - line));
            if (nl2 == nullptr || nl2 + 1 >= hi) {
                line = hi;
                break;
            }
            line = nl2 + 1;
        }
        if (line >= hi) {
            break;
        }
        const char *line_nl = (const char *)memchr(line, '\n', (size_t)(hi - line));
        const char *line_end = line_nl != nullptr ? line_nl : hi;
        const char *rstart = nullptr;
        size_t rlen = 0;
        size_t sha_len = 0;
        if (!parse_packed_ref_line(line, line_end, &rstart, &rlen, &sha_len)) {
            break;
        }
        int cmp = cmp_ref_name(rstart, rlen, ref_name, ref_len);
        if (cmp == 0) {
            if (is_hex_str(line, sha_len) && sha_len < sha_cap) {
                memcpy(sha_out, line, sha_len);
                sha_out[sha_len] = '\0';
                return true;
            }
            return false;
        }
        if (cmp < 0) {
            lo = (line_nl != nullptr) ? (line_nl + 1) : hi;
        } else {
            hi = line;
        }
    }

    return search_packed_refs_linear(lo, hi, ref_name, ref_len, sha_out, sha_cap);
}

static void ensure_packed_refs_loaded(cwt_common_entry_t *ce) {
    if (atomic_load_explicit(&ce->packed_refs_loaded, memory_order_acquire)) {
        return;
    }
    pthread_mutex_lock(&ce->packed_refs_mu);
    if (!atomic_load_explicit(&ce->packed_refs_loaded, memory_order_relaxed)) {
        int fd = openat(ce->common_fd, "packed-refs", O_RDONLY | O_NONBLOCK | O_CLOEXEC);
        if (fd >= 0) {
            struct stat st;
            if (fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0) {
                size_t fsz = (size_t)st.st_size;
                const char *data = nullptr;
                if (fsz <= 65536u) {
                    char *buf = (char *)malloc(fsz);
                    if (buf != nullptr) {
                        size_t total = 0;
                        while (total < fsz) {
                            ssize_t n = read(fd, buf + total, fsz - total);
                            if (n < 0) {
                                if (errno == EINTR) continue;
                                total = 0;
                                break;
                            }
                            if (n == 0) break;
                            total += (size_t)n;
                        }
                        if (total > 0) {
                            ce->packed_refs_buf = buf;
                            ce->packed_refs_len = total;
                            data = buf;
                        } else {
                            free(buf);
                        }
                    }
                } else {
                    void *mapped = mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
                    if (mapped != MAP_FAILED) {
                        ce->packed_refs_map = mapped;
                        ce->packed_refs_len = fsz;
                        data = (const char *)mapped;
                    }
                }
                if (data != nullptr) {
                    ce->packed_refs_data = data;
                    ce->packed_refs_mtime = stat_mtime_sec(&st);
                    const char *p = data;
                    const char *end = data + ce->packed_refs_len;
                    if (p < end && p[0] == '#') {
                        const char *nl = (const char *)memchr(p, '\n', (size_t)(end - p));
                        const char *hdr_end = nl != nullptr ? nl : end;
                        if (ag_simd_find_lit(p, (size_t)(hdr_end - p), "sorted", 6) != nullptr) {
                            ce->packed_refs_sorted = true;
                        }
                        p = (nl != nullptr) ? (nl + 1) : end;
                    }
                    ce->packed_refs_body_off = (size_t)(p - data);
                }
            }
            close(fd);
        }
        atomic_store_explicit(&ce->packed_refs_loaded, true, memory_order_release);
    }
    pthread_mutex_unlock(&ce->packed_refs_mu);
}

static bool search_packed_refs_buf(const char *body, const char *end, bool is_sorted,
                                   const char *ref_name, size_t ref_len, char *sha_out,
                                   size_t sha_cap) {
    if (body >= end) return false;
    if (is_sorted && (size_t)(end - body) > 1024u) {
        return search_packed_refs_sorted(body, end, ref_name, ref_len, sha_out, sha_cap);
    }
    return search_packed_refs_linear(body, end, ref_name, ref_len, sha_out, sha_cap);
}

static bool resolve_packed_ref(int common_fd, cwt_common_entry_t *ce, const char *ref_name,
                               size_t ref_len, char *sha_out, size_t sha_cap, int64_t *mtime_out) {
    // Shared packed-refs is rewritten whenever any branch/worktree packs refs; do not
    // pollute an individual worktree's mtime with shared packed-refs writes.
    (void)mtime_out;
    if (ce != nullptr) {
        ensure_packed_refs_loaded(ce);
        if (ce->packed_refs_data == nullptr) {
            return false;
        }
        const char *body = ce->packed_refs_data + ce->packed_refs_body_off;
        const char *end = ce->packed_refs_data + ce->packed_refs_len;
        return search_packed_refs_buf(body, end, ce->packed_refs_sorted, ref_name, ref_len,
                                      sha_out, sha_cap);
    }

    int fd = openat(common_fd, "packed-refs", O_RDONLY | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) {
        return false;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) {
        close(fd);
        return false;
    }
    size_t fsz = (size_t)st.st_size;

    char stack_buf[16384];
    void *mapped = nullptr;
    const char *data = nullptr;

    if (fsz <= sizeof(stack_buf)) {
        size_t total = 0;
        while (total < fsz) {
            ssize_t n = read(fd, stack_buf + total, fsz - total);
            if (n < 0) {
                if (errno == EINTR) continue;
                close(fd);
                return false;
            }
            if (n == 0) break;
            total += (size_t)n;
        }
        close(fd);
        fsz = total;
        data = stack_buf;
    } else {
        mapped = mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (mapped == MAP_FAILED) {
            return false;
        }
        data = (const char *)mapped;
    }

    const char *p = data;
    const char *end = data + fsz;
    bool is_sorted = false;
    if (p < end && p[0] == '#') {
        const char *nl = (const char *)memchr(p, '\n', (size_t)(end - p));
        const char *hdr_end = nl != nullptr ? nl : end;
        if (ag_simd_find_lit(p, (size_t)(hdr_end - p), "sorted", 6) != nullptr) {
            is_sorted = true;
        }
        p = (nl != nullptr) ? (nl + 1) : end;
    }

    bool found = search_packed_refs_buf(p, end, is_sorted, ref_name, ref_len, sha_out, sha_cap);

    if (mapped != nullptr) {
        munmap(mapped, (size_t)st.st_size);
    }
    return found;
}

static bool is_shared_common_ref(const char *ref_name) {
    return strncmp(ref_name, "refs/heads/", 11) == 0 ||
           strncmp(ref_name, "refs/remotes/", 13) == 0 ||
           strncmp(ref_name, "refs/tags/", 10) == 0;
}

static bool is_safe_rel_path(const char *s, size_t len) {
    if (s == nullptr || len == 0 || s[0] == '/' || s[len - 1u] == '/') {
        return false;
    }
    size_t comp_start = 0;
    for (size_t i = 0; i <= len; ++i) {
        if (i < len && s[i] == '\0') {
            return false;
        }
        if (i == len || s[i] == '/') {
            size_t clen = i - comp_start;
            if (clen == 0) {
                return false;
            }
            if ((clen == 1u && s[comp_start] == '.') ||
                (clen == 2u && s[comp_start] == '.' && s[comp_start + 1u] == '.')) {
                return false;
            }
            comp_start = i + 1u;
        }
    }
    return true;
}

static bool resolve_ref(int git_fd, int common_fd, cwt_common_entry_t *ce, const char *ref_name,
                        char *sha_out, size_t sha_cap, int64_t *mtime_out, int depth) {
    if (depth > 8 || ref_name == nullptr || !is_safe_rel_path(ref_name, strlen(ref_name))) {
        return false;
    }
    char buf[512];
    size_t blen = 0;
    int64_t ref_mtime = 0;
    bool got = false;

    if (git_fd != common_fd && !is_shared_common_ref(ref_name)) {
        got = read_small_file_at(git_fd, ref_name, buf, sizeof(buf), &blen, &ref_mtime);
    }
    if (!got) {
        got = read_small_file_at(common_fd, ref_name, buf, sizeof(buf), &blen, &ref_mtime);
    }

    if (got) {
        blen = trim_trailing_ws(buf, blen);
        if (mtime_out != nullptr && ref_mtime > *mtime_out) {
            *mtime_out = ref_mtime;
        }
        if (blen > 4 && memcmp(buf, "ref:", 4) == 0) {
            const char *target = buf + 4;
            while (*target == ' ' || *target == '\t') {
                target++;
            }
            return resolve_ref(git_fd, common_fd, ce, target, sha_out, sha_cap, mtime_out,
                               depth + 1);
        }
        if (is_hex_str(buf, blen) && blen < sha_cap) {
            memcpy(sha_out, buf, blen + 1);
            return true;
        }
        return false;
    }

    return resolve_packed_ref(common_fd, ce, ref_name, strlen(ref_name), sha_out, sha_cap,
                              mtime_out);
}

static inline void check_state_name(const char *ename, size_t elen, unsigned *mask) {
    switch (elen) {
    case 10:
        if (memcmp(ename, "MERGE_HEAD", 10) == 0) *mask |= 2u;
        else if (memcmp(ename, "BISECT_LOG", 10) == 0) *mask |= 16u;
        break;
    case 11:
        if (memcmp(ename, "REBASE_HEAD", 11) == 0) *mask |= 1u;
        else if (memcmp(ename, "REVERT_HEAD", 11) == 0) *mask |= 8u;
        break;
    case 12:
        if (memcmp(ename, "rebase-merge", 12) == 0 || memcmp(ename, "rebase-apply", 12) == 0) {
            *mask |= 1u;
        }
        break;
    case 16:
        if (memcmp(ename, "CHERRY_PICK_HEAD", 16) == 0) *mask |= 4u;
        break;
    default:
        break;
    }
}

static inline cwt_state_t state_from_mask(unsigned mask) {
    if ((mask & 1u) != 0) return CWT_STATE_REBASE;
    if ((mask & 2u) != 0) return CWT_STATE_MERGE;
    if ((mask & 4u) != 0) return CWT_STATE_CHERRY_PICK;
    if ((mask & 8u) != 0) return CWT_STATE_REVERT;
    if ((mask & 16u) != 0) return CWT_STATE_BISECT;
    return CWT_STATE_NORMAL;
}

#if defined(__linux__)
typedef struct {
    uint64_t d_ino;
    int64_t d_off;
    uint16_t d_reclen;
    uint8_t d_type;
    char d_name[];
} cwt_git_dirent64_t;
#endif

static cwt_state_t detect_git_state(int git_fd) {
#if defined(__APPLE__)
    struct attrlist al;
    memset(&al, 0, sizeof(al));
    al.bitmapcount = ATTR_BIT_MAP_COUNT;
    al.commonattr = ATTR_CMN_RETURNED_ATTRS | ATTR_CMN_NAME;

    uint8_t buf[4096];
    unsigned mask = 0;
    bool bulk_ok = true;
    for (;;) {
        int cnt = getattrlistbulk(git_fd, &al, buf, sizeof(buf), 0);
        if (cnt < 0) {
            bulk_ok = false;
            break;
        }
        if (cnt == 0) break;
        const uint8_t *p = buf;
        const uint8_t *buf_end = buf + sizeof(buf);
        for (int i = 0; i < cnt; ++i) {
            if (p + sizeof(uint32_t) > buf_end) {
                bulk_ok = false;
                break;
            }
            uint32_t elen = 0;
            memcpy(&elen, p, sizeof(elen));
            if (elen < sizeof(uint32_t) + sizeof(attribute_set_t) || p + elen > buf_end) {
                bulk_ok = false;
                break;
            }
            const uint8_t *entry_end = p + elen;
            const uint8_t *f = p + sizeof(uint32_t);
            attribute_set_t ret;
            memcpy(&ret, f, sizeof(ret));
            f += sizeof(ret);
            if ((ret.commonattr & ATTR_CMN_NAME) != 0 && f + sizeof(attrreference_t) <= entry_end) {
                attrreference_t nref;
                memcpy(&nref, f, sizeof(nref));
                if (nref.attr_dataoffset >= 0) {
                    const uint8_t *nptr = f + (size_t)nref.attr_dataoffset;
                    if (nptr >= p && nptr < entry_end &&
                        nref.attr_length <= (uint32_t)(entry_end - nptr)) {
                        const char *ename = (const char *)nptr;
                        size_t nlen = (size_t)nref.attr_length;
                        while (nlen > 0 && ename[nlen - 1] == '\0') nlen--;
                        check_state_name(ename, nlen, &mask);
                    }
                }
            }
            p = entry_end;
        }
        if (!bulk_ok) break;
    }
    if (bulk_ok) {
        return state_from_mask(mask);
    }
#elif defined(__linux__)
    uint8_t buf[4096];
    unsigned mask = 0;
    bool dents_ok = true;
    for (;;) {
        long nread = syscall(SYS_getdents64, git_fd, buf, sizeof(buf));
        if (nread < 0) {
            dents_ok = false;
            break;
        }
        if (nread == 0) break;
        size_t bpos = 0;
        while (bpos < (size_t)nread) {
            cwt_git_dirent64_t hdr;
            memcpy(&hdr, buf + bpos, sizeof(hdr));
            if (hdr.d_reclen == 0 || bpos + hdr.d_reclen > (size_t)nread) {
                dents_ok = false;
                break;
            }
            const char *ename =
                (const char *)(buf + bpos + offsetof(cwt_git_dirent64_t, d_name));
            size_t nlen = strnlen(ename, hdr.d_reclen - offsetof(cwt_git_dirent64_t, d_name));
            check_state_name(ename, nlen, &mask);
            bpos += hdr.d_reclen;
        }
        if (!dents_ok) break;
    }
    if (dents_ok) {
        return state_from_mask(mask);
    }
#endif
    if (faccessat(git_fd, "rebase-merge", F_OK, 0) == 0 ||
        faccessat(git_fd, "rebase-apply", F_OK, 0) == 0 ||
        faccessat(git_fd, "REBASE_HEAD", F_OK, 0) == 0) {
        return CWT_STATE_REBASE;
    }
    if (faccessat(git_fd, "MERGE_HEAD", F_OK, 0) == 0) {
        return CWT_STATE_MERGE;
    }
    if (faccessat(git_fd, "CHERRY_PICK_HEAD", F_OK, 0) == 0) {
        return CWT_STATE_CHERRY_PICK;
    }
    if (faccessat(git_fd, "REVERT_HEAD", F_OK, 0) == 0) {
        return CWT_STATE_REVERT;
    }
    if (faccessat(git_fd, "BISECT_LOG", F_OK, 0) == 0) {
        return CWT_STATE_BISECT;
    }
    return CWT_STATE_NORMAL;
}

// --- Open-addressed hash set for tracked paths (only used with --untracked) ---
typedef struct {
    uint64_t hash;
    const char *path;
    uint32_t len;
} tracked_slot_t;

typedef struct {
    tracked_slot_t *slots;
    size_t mask;
    size_t count;
} tracked_set_t;

static bool tracked_set_init(tracked_set_t *set, ag_arena_t *arena, size_t expected) {
    size_t cap = 64;
    size_t target = expected < 32 ? 64 : expected;
    if (expected >= 32 && ckd_mul(&target, expected, (size_t)2u)) {
        return false;
    }
    while (cap < target) {
        if (cap > (SIZE_MAX >> 1)) {
            return false;
        }
        cap <<= 1;
    }
    size_t bytes = 0;
    if (ckd_mul(&bytes, cap, sizeof(tracked_slot_t))) {
        return false;
    }
    tracked_slot_t *slots = (tracked_slot_t *)ag_arena_alloc_aligned(arena, bytes, 16);
    if (slots == nullptr) {
        return false;
    }
    memset(slots, 0, cap * sizeof(tracked_slot_t));
    set->slots = slots;
    set->mask = cap - 1;
    set->count = 0;
    return true;
}

static void tracked_set_insert(tracked_set_t *set, const char *path, size_t len) {
    if (set->slots == nullptr || len == 0 || len > UINT32_MAX) {
        return;
    }
    uint64_t h = ag_hash_bytes(path, len);
    if (h == 0) {
        h = 1;
    }
    size_t pos = (size_t)h & set->mask;
    for (;;) {
        tracked_slot_t *sl = &set->slots[pos];
        if (sl->path == nullptr) {
            sl->hash = h;
            sl->path = path;
            sl->len = (uint32_t)len;
            set->count++;
            return;
        }
        if (sl->hash == h && sl->len == (uint32_t)len && memcmp(sl->path, path, len) == 0) {
            return;
        }
        pos = (pos + 1) & set->mask;
    }
}

static bool tracked_set_contains(const tracked_set_t *set, const char *path, size_t len) {
    if (set->slots == nullptr || len == 0 || len > UINT32_MAX) {
        return false;
    }
    uint64_t h = ag_hash_bytes(path, len);
    if (h == 0) {
        h = 1;
    }
    size_t pos = (size_t)h & set->mask;
    for (;;) {
        const tracked_slot_t *sl = &set->slots[pos];
        if (sl->path == nullptr) {
            return false;
        }
        if (sl->hash == h && sl->len == (uint32_t)len && memcmp(sl->path, path, len) == 0) {
            return true;
        }
        pos = (pos + 1) & set->mask;
    }
}

// --- Lightweight .gitignore rule engine for --untracked ---
typedef struct {
    const char *pattern;
    size_t pat_len;
    const char *base_prefix;
    size_t base_len;
    bool negated;
    bool dir_only;
    bool anchored;
    bool has_slash;
} ignore_rule_t;

typedef struct {
    ignore_rule_t *rules;
    size_t count;
    size_t cap;
} ignore_list_t;

static void ignore_list_destroy(ignore_list_t *list) {
    free(list->rules);
    list->rules = nullptr;
    list->count = 0;
    list->cap = 0;
}

static bool ignore_list_push(ignore_list_t *list, ignore_rule_t rule) {
    if (list->count == list->cap) {
        size_t ncap = list->cap == 0 ? 64 : list->cap * 2;
        ignore_rule_t *nr = (ignore_rule_t *)realloc(list->rules, ncap * sizeof(ignore_rule_t));
        if (nr == nullptr) {
            return false;
        }
        list->rules = nr;
        list->cap = ncap;
    }
    list->rules[list->count++] = rule;
    return true;
}

static void parse_gitignore_buffer(const char *buf, size_t total, const char *base_prefix,
                                   size_t base_len, ag_arena_t *arena, ignore_list_t *list) {
    if (buf == nullptr || total == 0) {
        return;
    }
    const char *base_copy = base_len > 0 ? ag_arena_strndup(arena, base_prefix, base_len) : "";
    if (base_copy == nullptr) {
        return;
    }

    const char *p = buf;
    const char *end = buf + total;
    while (p < end) {
        const char *nl = (const char *)memchr(p, '\n', (size_t)(end - p));
        const char *le = nl != nullptr ? nl : end;
        while (le > p && (le[-1] == '\r' || le[-1] == ' ' || le[-1] == '\t')) {
            le--;
        }
        size_t len = (size_t)(le - p);
        if (len > 0 && p[0] != '#') {
            ignore_rule_t rule = {
                .pattern = p,
                .pat_len = len,
                .base_prefix = base_copy,
                .base_len = base_len,
                .negated = false,
                .dir_only = false,
                .anchored = false,
                .has_slash = false,
            };
            if (rule.pat_len > 0 && rule.pattern[0] == '!') {
                rule.negated = true;
                rule.pattern++;
                rule.pat_len--;
            }
            if (rule.pat_len > 0 && rule.pattern[rule.pat_len - 1] == '/') {
                rule.dir_only = true;
                rule.pat_len--;
            }
            if (rule.pat_len > 0 && rule.pattern[0] == '/') {
                rule.anchored = true;
                rule.pattern++;
                rule.pat_len--;
            }
            if (rule.pat_len > 0) {
                if (memchr(rule.pattern, '/', rule.pat_len) != nullptr) {
                    rule.has_slash = true;
                }
                (void)ignore_list_push(list, rule);
            }
        }
        p = nl != nullptr ? (nl + 1) : end;
    }
}

static void load_gitignore_file(int dir_fd, const char *filename, const char *base_prefix,
                                size_t base_len, ag_arena_t *arena, ignore_list_t *list) {
    int fd = openat(dir_fd, filename, O_RDONLY | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) {
        return;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0 ||
        st.st_size > 4 * 1024 * 1024) {
        close(fd);
        return;
    }
    size_t fsz = (size_t)st.st_size;
    char *buf = (char *)ag_arena_alloc_aligned(arena, fsz + 1, 1);
    if (buf == nullptr) {
        close(fd);
        return;
    }
    size_t total = 0;
    while (total < fsz) {
        ssize_t n = read(fd, buf + total, fsz - total);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            break;
        }
        if (n == 0) {
            break;
        }
        total += (size_t)n;
    }
    close(fd);
    buf[total] = '\0';
    parse_gitignore_buffer(buf, total, base_prefix, base_len, arena, list);
}

static void load_exclude_cached(int common_fd, cwt_common_entry_t *ce, ag_arena_t *arena,
                                ignore_list_t *list) {
    if (ce == nullptr) {
        load_gitignore_file(common_fd, "info/exclude", "", 0, arena, list);
        return;
    }
    if (!atomic_load_explicit(&ce->exclude_loaded, memory_order_acquire)) {
        pthread_mutex_lock(&ce->exclude_mu);
        if (!atomic_load_explicit(&ce->exclude_loaded, memory_order_relaxed)) {
            int fd = openat(ce->common_fd, "info/exclude", O_RDONLY | O_NONBLOCK | O_CLOEXEC);
            if (fd >= 0) {
                struct stat st;
                if (fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0 &&
                    st.st_size <= 4 * 1024 * 1024) {
                    size_t fsz = (size_t)st.st_size;
                    char *buf = (char *)malloc(fsz + 1);
                    if (buf != nullptr) {
                        size_t total = 0;
                        while (total < fsz) {
                            ssize_t n = read(fd, buf + total, fsz - total);
                            if (n < 0) {
                                if (errno == EINTR) continue;
                                break;
                            }
                            if (n == 0) break;
                            total += (size_t)n;
                        }
                        buf[total] = '\0';
                        ce->exclude_buf = buf;
                        ce->exclude_len = total;
                    }
                }
                close(fd);
            }
            atomic_store_explicit(&ce->exclude_loaded, true, memory_order_release);
        }
        pthread_mutex_unlock(&ce->exclude_mu);
    }
    if (ce->exclude_buf != nullptr && ce->exclude_len > 0) {
        parse_gitignore_buffer(ce->exclude_buf, ce->exclude_len, "", 0, arena, list);
    }
}

static bool is_ignored(const ignore_list_t *list, const char *rel_path, size_t rel_len,
                       const char *name, size_t name_len, bool is_dir) {
    bool ignored = false;
    for (size_t i = 0; i < list->count; ++i) {
        const ignore_rule_t *r = &list->rules[i];
        if (r->dir_only && !is_dir) {
            continue;
        }
        const char *sub_rel = rel_path;
        size_t sub_len = rel_len;
        if (r->base_len > 0) {
            if (rel_len <= r->base_len || memcmp(rel_path, r->base_prefix, r->base_len) != 0 ||
                rel_path[r->base_len] != '/') {
                continue;
            }
            sub_rel = rel_path + r->base_len + 1;
            sub_len = rel_len - r->base_len - 1;
        }

        bool matched = false;
        if (r->anchored || r->has_slash) {
            matched = ag_glob_match(r->pattern, r->pat_len, sub_rel, sub_len);
        } else {
            matched = ag_glob_match(r->pattern, r->pat_len, name, name_len);
        }
        if (matched) {
            ignored = !r->negated;
        }
    }
    return ignored;
}

// ---------------------------------------------------------------------------
// macOS APFS getattrlistbulk Directory Stat Cache (batches tracked-file stats
// AND is reused directly by walk_untracked to avoid re-reading directories!)
// ---------------------------------------------------------------------------

constexpr size_t CWT_WALK_IO_BUF_SZ = 65536u;

#if defined(__APPLE__)
typedef struct {
    uint64_t name_hash;
    const char *name;
    uint32_t name_len;
    int64_t mtime_sec;
    uint32_t mtime_nsec;
    uint32_t accessmask;
    uint64_t data_len;
    uint8_t obj_type; // 1=VREG, 2=VLNK, 3=VDIR, 0=other
    bool valid_stat;
} bulk_file_t;

typedef struct {
    uint64_t dir_hash;
    const char *dir_path;
    uint32_t dir_len;
    bulk_file_t *files;
    uint32_t file_count;
    uint32_t *ht_idx; // 1-based index into files[]
    uint32_t ht_mask;
    bool has_gitignore;
    bool has_dot_git;
    bool load_failed;
} bulk_dir_t;

typedef struct {
    ag_arena_t *arena;
    uint8_t *io_buf;
    bulk_file_t *tmp_files;
    size_t tmp_cap;
    bulk_dir_t **slots;
    size_t cap;
    size_t count;
    bulk_dir_t *last_dir;
    char pending_dir[CWT_MAX_PATH];
    size_t pending_len;
    uint32_t pending_hits;
} bulk_cache_t;

static void bulk_cache_init(bulk_cache_t *bc, ag_arena_t *arena, uint8_t *io_buf) {
    memset(bc, 0, sizeof(*bc));
    bc->arena = arena;
    bc->io_buf = io_buf;
}

static void bulk_cache_destroy(bulk_cache_t *bc) {
    free(bc->tmp_files);
    free(bc->slots);
    bc->tmp_files = nullptr;
    bc->slots = nullptr;
}

static inline uint64_t hash_non_zero(const char *s, size_t len) {
    uint64_t h = ag_hash_bytes(s, len);
    return h == 0 ? 1u : h;
}

static bool bulk_cache_grow_slots(bulk_cache_t *bc, size_t new_cap) {
    bulk_dir_t **ns = (bulk_dir_t **)calloc(new_cap, sizeof(bulk_dir_t *));
    if (ns == nullptr) return false;
    size_t mask = new_cap - 1u;
    for (size_t i = 0; i < bc->cap; ++i) {
        bulk_dir_t *d = bc->slots[i];
        if (d == nullptr) continue;
        size_t pos = (size_t)d->dir_hash & mask;
        while (ns[pos] != nullptr) pos = (pos + 1u) & mask;
        ns[pos] = d;
    }
    free(bc->slots);
    bc->slots = ns;
    bc->cap = new_cap;
    return true;
}

static bulk_dir_t *bulk_cache_find(bulk_cache_t *bc, const char *dir_path, size_t dir_len) {
    if (bc == nullptr) return nullptr;
    if (bc->last_dir != nullptr && bc->last_dir->dir_len == dir_len &&
        (dir_len == 0 || memcmp(bc->last_dir->dir_path, dir_path, dir_len) == 0)) {
        return bc->last_dir;
    }
    if (bc->cap == 0) return nullptr;
    uint64_t h = hash_non_zero(dir_path, dir_len);
    size_t mask = bc->cap - 1u;
    size_t pos = (size_t)h & mask;
    for (;;) {
        bulk_dir_t *d = bc->slots[pos];
        if (d == nullptr) return nullptr;
        if (d->dir_hash == h && d->dir_len == dir_len &&
            (dir_len == 0 || memcmp(d->dir_path, dir_path, dir_len) == 0)) {
            bc->last_dir = d;
            return d;
        }
        pos = (pos + 1u) & mask;
    }
}

static bulk_dir_t *bulk_cache_load(bulk_cache_t *bc, int wt_fd, const char *dir_path,
                                   size_t dir_len, bool check_filemode) {
    if (bc == nullptr || bc->io_buf == nullptr || dir_len > UINT32_MAX) return nullptr;
    if (bc->cap == 0) {
        if (!bulk_cache_grow_slots(bc, 64u)) return nullptr;
    } else if ((bc->count + 1u) * 2u >= bc->cap) {
        if (!bulk_cache_grow_slots(bc, bc->cap * 2u)) return nullptr;
    }

    bulk_dir_t *bd =
        (bulk_dir_t *)ag_arena_alloc_aligned(bc->arena, sizeof(bulk_dir_t), alignof(bulk_dir_t));
    if (bd == nullptr) return nullptr;
    memset(bd, 0, sizeof(*bd));
    bd->dir_hash = hash_non_zero(dir_path, dir_len);
    bd->dir_path = dir_len > 0 ? ag_arena_strndup(bc->arena, dir_path, dir_len) : "";
    if (bd->dir_path == nullptr) return nullptr;
    bd->dir_len = (uint32_t)dir_len;

    int dfd = openat(wt_fd, dir_len > 0 ? bd->dir_path : ".",
                     O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (dfd < 0) {
        bd->load_failed = true;
    } else {
        struct attrlist al;
        memset(&al, 0, sizeof(al));
        al.bitmapcount = ATTR_BIT_MAP_COUNT;
        al.commonattr = ATTR_CMN_RETURNED_ATTRS | ATTR_CMN_ERROR | ATTR_CMN_NAME |
                        ATTR_CMN_OBJTYPE | ATTR_CMN_MODTIME |
                        (check_filemode ? ATTR_CMN_ACCESSMASK : 0u);
        al.fileattr = ATTR_FILE_DATALENGTH;

        size_t tmp_n = 0;
        bool ok = true;
        for (;;) {
            int cnt = getattrlistbulk(dfd, &al, bc->io_buf, CWT_WALK_IO_BUF_SZ, 0);
            if (cnt < 0) {
                ok = false;
                break;
            }
            if (cnt == 0) break;

            const uint8_t *p = bc->io_buf;
            const uint8_t *buf_end = bc->io_buf + CWT_WALK_IO_BUF_SZ;
            for (int ei = 0; ei < cnt; ++ei) {
                if (p + sizeof(uint32_t) > buf_end) {
                    ok = false;
                    break;
                }
                uint32_t elen = 0;
                memcpy(&elen, p, sizeof(elen));
                if (elen < sizeof(uint32_t) + sizeof(attribute_set_t) || p + elen > buf_end) {
                    ok = false;
                    break;
                }
                const uint8_t *entry_end = p + elen;
                const uint8_t *f = p + sizeof(uint32_t);

                attribute_set_t ret;
                memcpy(&ret, f, sizeof(ret));
                f += sizeof(ret);

                uint32_t entry_err = 0;
                if ((ret.commonattr & ATTR_CMN_ERROR) != 0) {
                    if (f + sizeof(uint32_t) > entry_end) {
                        p = entry_end;
                        continue;
                    }
                    memcpy(&entry_err, f, sizeof(entry_err));
                    f += sizeof(uint32_t);
                }

                const char *ename = nullptr;
                size_t nlen = 0;
                if ((ret.commonattr & ATTR_CMN_NAME) != 0) {
                    if (f + sizeof(attrreference_t) > entry_end) {
                        p = entry_end;
                        continue;
                    }
                    attrreference_t nref;
                    memcpy(&nref, f, sizeof(nref));
                    if (nref.attr_dataoffset >= 0) {
                        const uint8_t *nptr = f + (size_t)nref.attr_dataoffset;
                        if (nptr >= p && nptr < entry_end &&
                            nref.attr_length <= (uint32_t)(entry_end - nptr)) {
                            ename = (const char *)nptr;
                            nlen = (size_t)nref.attr_length;
                            while (nlen > 0 && ename[nlen - 1] == '\0') nlen--;
                        }
                    }
                    f += sizeof(attrreference_t);
                }

                if (ename == nullptr || nlen == 0 ||
                    (nlen == 1 && ename[0] == '.') ||
                    (nlen == 2 && ename[0] == '.' && ename[1] == '.')) {
                    p = entry_end;
                    continue;
                }

                if (nlen == 10 && memcmp(ename, ".gitignore", 10) == 0) {
                    bd->has_gitignore = true;
                } else if (nlen == 4 && memcmp(ename, ".git", 4) == 0) {
                    bd->has_dot_git = true;
                }

                fsobj_type_t otype = VNON;
                bool has_otype = false;
                if ((ret.commonattr & ATTR_CMN_OBJTYPE) != 0 &&
                    f + sizeof(fsobj_type_t) <= entry_end) {
                    memcpy(&otype, f, sizeof(otype));
                    has_otype = true;
                    f += sizeof(fsobj_type_t);
                }

                struct timespec mt = {0, 0};
                bool has_mt = false;
                if ((ret.commonattr & ATTR_CMN_MODTIME) != 0 &&
                    f + sizeof(struct timespec) <= entry_end) {
                    memcpy(&mt, f, sizeof(mt));
                    has_mt = true;
                    f += sizeof(struct timespec);
                }

                uint32_t acc = 0;
                bool has_acc = !check_filemode;
                if ((ret.commonattr & ATTR_CMN_ACCESSMASK) != 0 &&
                    f + sizeof(uint32_t) <= entry_end) {
                    memcpy(&acc, f, sizeof(acc));
                    has_acc = true;
                    f += sizeof(uint32_t);
                }

                off_t dlen = 0;
                bool has_dlen = false;
                if ((ret.fileattr & ATTR_FILE_DATALENGTH) != 0 && f + sizeof(off_t) <= entry_end) {
                    memcpy(&dlen, f, sizeof(dlen));
                    has_dlen = true;
                    f += sizeof(off_t);
                }

                if (tmp_n == bc->tmp_cap) {
                    size_t ncap = bc->tmp_cap == 0 ? 128u : bc->tmp_cap * 2u;
                    bulk_file_t *nf =
                        (bulk_file_t *)realloc(bc->tmp_files, ncap * sizeof(bulk_file_t));
                    if (nf == nullptr) {
                        ok = false;
                        break;
                    }
                    bc->tmp_files = nf;
                    bc->tmp_cap = ncap;
                }

                char *name_copy = ag_arena_strndup(bc->arena, ename, nlen);
                if (name_copy == nullptr) {
                    ok = false;
                    break;
                }

                uint8_t ot = 0;
                if (has_otype) {
                    if (otype == VREG) ot = 1;
                    else if (otype == VLNK) ot = 2;
                    else if (otype == VDIR) ot = 3;
                }
                bool vstat = (entry_err == 0) && has_otype && has_mt && has_acc &&
                             (ot == 3 || (has_dlen && dlen >= 0));

                bc->tmp_files[tmp_n++] = (bulk_file_t){
                    .name_hash = hash_non_zero(name_copy, nlen),
                    .name = name_copy,
                    .name_len = (uint32_t)nlen,
                    .mtime_sec = (int64_t)mt.tv_sec,
                    .mtime_nsec = (uint32_t)mt.tv_nsec,
                    .accessmask = acc,
                    .data_len = dlen > 0 ? (uint64_t)dlen : 0ULL,
                    .obj_type = ot,
                    .valid_stat = vstat,
                };
                p = entry_end;
            }
            if (!ok) break;
        }
        close(dfd);

        if (!ok) {
            bd->load_failed = true;
        } else if (tmp_n > 0) {
            size_t fbytes = 0;
            if (tmp_n <= UINT32_MAX && !ckd_mul(&fbytes, tmp_n, sizeof(bulk_file_t))) {
                bulk_file_t *arr = (bulk_file_t *)ag_arena_alloc_aligned(bc->arena, fbytes,
                                                                         alignof(bulk_file_t));
                if (arr != nullptr) {
                    memcpy(arr, bc->tmp_files, fbytes);
                    bd->files = arr;
                    bd->file_count = (uint32_t)tmp_n;

                    size_t ht_cap = 16u;
                    size_t ht_need = tmp_n * 2u;
                    while (ht_cap < ht_need && ht_cap <= (1u << 26)) ht_cap <<= 1;
                    size_t ht_bytes = 0;
                    if (ht_cap >= ht_need && !ckd_mul(&ht_bytes, ht_cap, sizeof(uint32_t))) {
                        uint32_t *ht = (uint32_t *)ag_arena_alloc_aligned(bc->arena, ht_bytes,
                                                                          alignof(uint32_t));
                        if (ht != nullptr) {
                            memset(ht, 0, ht_bytes);
                            uint32_t hmask = (uint32_t)(ht_cap - 1u);
                            for (uint32_t fi = 0; fi < bd->file_count; ++fi) {
                                uint32_t hpos = (uint32_t)arr[fi].name_hash & hmask;
                                while (ht[hpos] != 0) hpos = (hpos + 1u) & hmask;
                                ht[hpos] = fi + 1u;
                            }
                            bd->ht_idx = ht;
                            bd->ht_mask = hmask;
                        }
                    }
                } else {
                    bd->load_failed = true;
                }
            } else {
                bd->load_failed = true;
            }
        }
    }

    size_t mask = bc->cap - 1u;
    size_t pos = (size_t)bd->dir_hash & mask;
    while (bc->slots[pos] != nullptr) pos = (pos + 1u) & mask;
    bc->slots[pos] = bd;
    bc->count++;
    bc->last_dir = bd;
    return bd;
}

// Register pre-parsed directory entries (produced by parallel intra-worktree workers) into bulk_cache
static void bulk_cache_register(bulk_cache_t *bc, const char *dir_path, size_t dir_len,
                                bulk_file_t *files, uint32_t file_count, bool has_gitignore,
                                bool has_dot_git, bool load_failed) {
    if (bc == nullptr || dir_len > UINT32_MAX) return;
    if (bc->cap == 0) {
        if (!bulk_cache_grow_slots(bc, 64u)) return;
    } else if ((bc->count + 1u) * 2u >= bc->cap) {
        if (!bulk_cache_grow_slots(bc, bc->cap * 2u)) return;
    }
    bulk_dir_t *bd =
        (bulk_dir_t *)ag_arena_alloc_aligned(bc->arena, sizeof(bulk_dir_t), alignof(bulk_dir_t));
    if (bd == nullptr) return;
    memset(bd, 0, sizeof(*bd));
    bd->dir_hash = hash_non_zero(dir_path, dir_len);
    bd->dir_path = dir_len > 0 ? ag_arena_strndup(bc->arena, dir_path, dir_len) : "";
    if (bd->dir_path == nullptr) return;
    bd->dir_len = (uint32_t)dir_len;
    bd->files = files;
    bd->file_count = file_count;
    bd->has_gitignore = has_gitignore;
    bd->has_dot_git = has_dot_git;
    bd->load_failed = load_failed;

    size_t mask = bc->cap - 1u;
    size_t pos = (size_t)bd->dir_hash & mask;
    while (bc->slots[pos] != nullptr) pos = (pos + 1u) & mask;
    bc->slots[pos] = bd;
    bc->count++;
}

// Zero-copy single-directory bulk stat reader (for !check_untracked & parallel workers):
// Reads a directory with getattrlistbulk into a reusable buffer + hash table with ZERO arena allocs
// when the directory fits in 64 KiB (99.99% of directories).
typedef struct {
    uint8_t *io_buf;
    bulk_file_t *files;
    size_t files_cap;
    uint32_t file_count;
    char *overflow_names; // only used if directory > 64 KiB (multi-batch)
    size_t overflow_len;
    size_t overflow_cap;
    uint32_t *ht_idx;
    size_t ht_cap;
    uint32_t ht_mask;
    char cur_dir[CWT_MAX_PATH];
    size_t cur_dir_len;
    bool loaded;
    bool load_failed;
    bool has_gitignore;
    bool has_dot_git;
} bulk_single_t;

static void bulk_single_init(bulk_single_t *bs, uint8_t *io_buf) {
    memset(bs, 0, sizeof(*bs));
    bs->io_buf = io_buf;
}

static void bulk_single_destroy(bulk_single_t *bs) {
    free(bs->files);
    free(bs->overflow_names);
    free(bs->ht_idx);
}

static bool bulk_single_push_overflow_name(bulk_single_t *bs, const char *s, size_t nlen,
                                           size_t *off_out) {
    size_t need = 0;
    if (ckd_add(&need, bs->overflow_len, nlen) || ckd_add(&need, need, 1u)) return false;
    if (need > bs->overflow_cap) {
        size_t ncap = bs->overflow_cap == 0 ? 4096u : bs->overflow_cap;
        while (ncap < need) {
            if (ncap > (SIZE_MAX >> 1)) return false;
            ncap <<= 1;
        }
        char *nb = (char *)realloc(bs->overflow_names, ncap);
        if (nb == nullptr) return false;
        bs->overflow_names = nb;
        bs->overflow_cap = ncap;
    }
    *off_out = bs->overflow_len;
    memcpy(bs->overflow_names + bs->overflow_len, s, nlen);
    bs->overflow_names[bs->overflow_len + nlen] = '\0';
    bs->overflow_len += nlen + 1u;
    return true;
}

static bool bulk_single_load(bulk_single_t *bs, int wt_fd, const char *dir_path, size_t dir_len,
                             bool check_filemode) {
    bs->loaded = true;
    bs->load_failed = false;
    bs->file_count = 0;
    bs->overflow_len = 0;
    bs->has_gitignore = false;
    bs->has_dot_git = false;
    bs->ht_mask = 0;
    if (dir_len >= sizeof(bs->cur_dir)) {
        bs->load_failed = true;
        return false;
    }
    if (dir_len > 0) memcpy(bs->cur_dir, dir_path, dir_len);
    bs->cur_dir[dir_len] = '\0';
    bs->cur_dir_len = dir_len;

    int dfd = openat(wt_fd, dir_len > 0 ? bs->cur_dir : ".",
                     O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (dfd < 0) {
        bs->load_failed = true;
        return false;
    }

    struct attrlist al;
    memset(&al, 0, sizeof(al));
    al.bitmapcount = ATTR_BIT_MAP_COUNT;
    al.commonattr = ATTR_CMN_RETURNED_ATTRS | ATTR_CMN_ERROR | ATTR_CMN_NAME |
                    ATTR_CMN_OBJTYPE | ATTR_CMN_MODTIME |
                    (check_filemode ? ATTR_CMN_ACCESSMASK : 0u);
    al.fileattr = ATTR_FILE_DATALENGTH;

    bool ok = true;
    bool using_overflow = false;
    size_t io_used = 0;

    for (;;) {
        size_t avail = CWT_WALK_IO_BUF_SZ - io_used;
        if (avail < 4096u) {
            // Giant directory > 64 KiB: spill existing io_buf names to overflow_names once
            if (!using_overflow) {
                for (uint32_t fi = 0; fi < bs->file_count; ++fi) {
                    size_t off = 0;
                    if (!bulk_single_push_overflow_name(bs, bs->files[fi].name,
                                                        bs->files[fi].name_len, &off)) {
                        ok = false;
                        break;
                    }
                    bs->files[fi].name = (const char *)(uintptr_t)off;
                }
                if (!ok) break;
                using_overflow = true;
            }
            io_used = 0;
            avail = CWT_WALK_IO_BUF_SZ;
        }

        uint8_t *batch = bs->io_buf + io_used;
        int cnt = getattrlistbulk(dfd, &al, batch, avail, 0);
        if (cnt < 0) {
            ok = false;
            break;
        }
        if (cnt == 0) break;

        const uint8_t *p = batch;
        const uint8_t *buf_end = batch + avail;
        for (int ei = 0; ei < cnt; ++ei) {
            if (p + sizeof(uint32_t) > buf_end) {
                ok = false;
                break;
            }
            uint32_t elen = 0;
            memcpy(&elen, p, sizeof(elen));
            if (elen < sizeof(uint32_t) + sizeof(attribute_set_t) || p + elen > buf_end) {
                ok = false;
                break;
            }
            const uint8_t *entry_end = p + elen;
            const uint8_t *f = p + sizeof(uint32_t);

            attribute_set_t ret;
            memcpy(&ret, f, sizeof(ret));
            f += sizeof(ret);

            uint32_t entry_err = 0;
            if ((ret.commonattr & ATTR_CMN_ERROR) != 0) {
                if (f + sizeof(uint32_t) > entry_end) {
                    p = entry_end;
                    continue;
                }
                memcpy(&entry_err, f, sizeof(entry_err));
                f += sizeof(uint32_t);
            }

            const char *ename = nullptr;
            size_t nlen = 0;
            if ((ret.commonattr & ATTR_CMN_NAME) != 0) {
                if (f + sizeof(attrreference_t) > entry_end) {
                    p = entry_end;
                    continue;
                }
                attrreference_t nref;
                memcpy(&nref, f, sizeof(nref));
                if (nref.attr_dataoffset >= 0) {
                    const uint8_t *nptr = f + (size_t)nref.attr_dataoffset;
                    if (nptr >= p && nptr < entry_end &&
                        nref.attr_length <= (uint32_t)(entry_end - nptr)) {
                        ename = (const char *)nptr;
                        nlen = (size_t)nref.attr_length;
                        while (nlen > 0 && ename[nlen - 1] == '\0') nlen--;
                    }
                }
                f += sizeof(attrreference_t);
            }

            if (ename == nullptr || nlen == 0 || (nlen == 1 && ename[0] == '.') ||
                (nlen == 2 && ename[0] == '.' && ename[1] == '.')) {
                p = entry_end;
                continue;
            }
            if (nlen == 10 && memcmp(ename, ".gitignore", 10) == 0) {
                bs->has_gitignore = true;
            } else if (nlen == 4 && memcmp(ename, ".git", 4) == 0) {
                bs->has_dot_git = true;
            }

            fsobj_type_t otype = VNON;
            bool has_otype = false;
            if ((ret.commonattr & ATTR_CMN_OBJTYPE) != 0 &&
                f + sizeof(fsobj_type_t) <= entry_end) {
                memcpy(&otype, f, sizeof(otype));
                has_otype = true;
                f += sizeof(fsobj_type_t);
            }
            struct timespec mt = {0, 0};
            bool has_mt = false;
            if ((ret.commonattr & ATTR_CMN_MODTIME) != 0 &&
                f + sizeof(struct timespec) <= entry_end) {
                memcpy(&mt, f, sizeof(mt));
                has_mt = true;
                f += sizeof(struct timespec);
            }
            uint32_t acc = 0;
            bool has_acc = !check_filemode;
            if ((ret.commonattr & ATTR_CMN_ACCESSMASK) != 0 && f + sizeof(uint32_t) <= entry_end) {
                memcpy(&acc, f, sizeof(acc));
                has_acc = true;
                f += sizeof(uint32_t);
            }
            off_t dlen = 0;
            bool has_dlen = false;
            if ((ret.fileattr & ATTR_FILE_DATALENGTH) != 0 && f + sizeof(off_t) <= entry_end) {
                memcpy(&dlen, f, sizeof(dlen));
                has_dlen = true;
                f += sizeof(off_t);
            }

            if (bs->file_count == bs->files_cap) {
                size_t ncap = bs->files_cap == 0 ? 128u : bs->files_cap * 2u;
                bulk_file_t *nf = (bulk_file_t *)realloc(bs->files, ncap * sizeof(bulk_file_t));
                if (nf == nullptr) {
                    ok = false;
                    break;
                }
                bs->files = nf;
                bs->files_cap = ncap;
            }

            const char *stored_name = ename;
            if (using_overflow) {
                size_t off = 0;
                if (!bulk_single_push_overflow_name(bs, ename, nlen, &off)) {
                    ok = false;
                    break;
                }
                stored_name = (const char *)(uintptr_t)off;
            }

            uint8_t ot = 0;
            if (has_otype) {
                if (otype == VREG) ot = 1;
                else if (otype == VLNK) ot = 2;
                else if (otype == VDIR) ot = 3;
            }
            bool vstat = (entry_err == 0) && has_otype && has_mt && has_acc &&
                         (ot == 3 || (has_dlen && dlen >= 0));

            bs->files[bs->file_count++] = (bulk_file_t){
                .name_hash = hash_non_zero(ename, nlen),
                .name = stored_name,
                .name_len = (uint32_t)nlen,
                .mtime_sec = (int64_t)mt.tv_sec,
                .mtime_nsec = (uint32_t)mt.tv_nsec,
                .accessmask = acc,
                .data_len = dlen > 0 ? (uint64_t)dlen : 0ULL,
                .obj_type = ot,
                .valid_stat = vstat,
            };
            p = entry_end;
        }
        if (!ok) break;
        if (!using_overflow) {
            io_used = (size_t)(p - bs->io_buf);
            io_used = (io_used + 7u) & ~(size_t)7u;
        }
    }
    close(dfd);

    if (!ok) {
        bs->load_failed = true;
        bs->file_count = 0;
        return false;
    }

    if (using_overflow) {
        for (uint32_t fi = 0; fi < bs->file_count; ++fi) {
            bs->files[fi].name = bs->overflow_names + (size_t)(uintptr_t)bs->files[fi].name;
        }
    }

    if (bs->file_count > 0) {
        size_t ht_need = (size_t)bs->file_count * 2u;
        size_t ht_cap = 32u;
        while (ht_cap < ht_need && ht_cap <= (1u << 26)) ht_cap <<= 1;
        if (ht_cap < ht_need) {
            bs->load_failed = true;
            return false;
        }
        if (ht_cap > bs->ht_cap) {
            uint32_t *nh = (uint32_t *)realloc(bs->ht_idx, ht_cap * sizeof(uint32_t));
            if (nh == nullptr) {
                bs->load_failed = true;
                return false;
            }
            bs->ht_idx = nh;
            bs->ht_cap = ht_cap;
        }
        memset(bs->ht_idx, 0, ht_cap * sizeof(uint32_t));
        uint32_t hmask = (uint32_t)(ht_cap - 1u);
        for (uint32_t fi = 0; fi < bs->file_count; ++fi) {
            uint32_t hpos = (uint32_t)bs->files[fi].name_hash & hmask;
            while (bs->ht_idx[hpos] != 0) hpos = (hpos + 1u) & hmask;
            bs->ht_idx[hpos] = fi + 1u;
        }
        bs->ht_mask = hmask;
    }
    return true;
}

static inline const bulk_file_t *bulk_single_find(const bulk_single_t *bs, const char *name,
                                                  size_t name_len) {
    if (bs == nullptr || bs->load_failed || bs->file_count == 0 || bs->ht_idx == nullptr ||
        name_len == 0) {
        return nullptr;
    }
    uint64_t h = hash_non_zero(name, name_len);
    uint32_t mask = bs->ht_mask;
    uint32_t pos = (uint32_t)h & mask;
    for (;;) {
        uint32_t idx1 = bs->ht_idx[pos];
        if (idx1 == 0) return nullptr;
        const bulk_file_t *bf = &bs->files[idx1 - 1u];
        if (bf->name_hash == h && bf->name_len == (uint32_t)name_len &&
            memcmp(bf->name, name, name_len) == 0) {
            return bf;
        }
        pos = (pos + 1u) & mask;
    }
}

static inline const bulk_file_t *bulk_dir_find(const bulk_dir_t *bd, const char *name,
                                               size_t name_len) {
    if (bd == nullptr || bd->ht_idx == nullptr || name_len == 0) return nullptr;
    uint64_t h = hash_non_zero(name, name_len);
    uint32_t mask = bd->ht_mask;
    uint32_t pos = (uint32_t)h & mask;
    for (;;) {
        uint32_t idx1 = bd->ht_idx[pos];
        if (idx1 == 0) return nullptr;
        const bulk_file_t *bf = &bd->files[idx1 - 1u];
        if (bf->name_hash == h && bf->name_len == (uint32_t)name_len &&
            memcmp(bf->name, name, name_len) == 0) {
            return bf;
        }
        pos = (pos + 1u) & mask;
    }
}
#endif

// ---------------------------------------------------------------------------
// High-speed Untracked Walker: APFS getattrlistbulk (macOS) / SYS_getdents64 (Linux)
// Zero dup(), zero fdopendir(), zero per-dir heap alloc, reuses bulk_cache_t!
// ---------------------------------------------------------------------------

typedef struct {
    int wt_fd;
    const tracked_set_t *tracked;
    ignore_list_t *ignores;
    ag_arena_t *arena;
    uint8_t *io_buf;
    char *sub_names;
    size_t sub_names_len;
    size_t sub_names_cap;
    uint32_t *sub_offs;
    uint32_t *sub_lens;
    size_t sub_count;
    size_t sub_cap;
    uint64_t untracked;
    int64_t untracked_mtime;
#if defined(__APPLE__)
    bulk_cache_t *bulk_cache;
#endif
} walk_ctx_t;

static void walk_ctx_destroy(walk_ctx_t *ctx) {
    free(ctx->sub_names);
    free(ctx->sub_offs);
    free(ctx->sub_lens);
}

static bool walk_ctx_push_sub(walk_ctx_t *ctx, const char *name, size_t nlen) {
    if (nlen == 0 || nlen > UINT32_MAX) return false;
    size_t need_str = 0;
    if (ckd_add(&need_str, ctx->sub_names_len, nlen) || ckd_add(&need_str, need_str, 1u)) {
        return false;
    }
    if (need_str > ctx->sub_names_cap) {
        size_t ncap = ctx->sub_names_cap == 0 ? 4096u : ctx->sub_names_cap;
        while (ncap < need_str) {
            if (ncap > (SIZE_MAX >> 1)) return false;
            ncap <<= 1;
        }
        char *nb = (char *)realloc(ctx->sub_names, ncap);
        if (nb == nullptr) return false;
        ctx->sub_names = nb;
        ctx->sub_names_cap = ncap;
    }
    if (ctx->sub_count == ctx->sub_cap) {
        size_t ncap = ctx->sub_cap == 0 ? 128u : ctx->sub_cap * 2u;
        uint32_t *no = (uint32_t *)realloc(ctx->sub_offs, ncap * sizeof(uint32_t));
        if (no == nullptr) return false;
        ctx->sub_offs = no;
        uint32_t *nl = (uint32_t *)realloc(ctx->sub_lens, ncap * sizeof(uint32_t));
        if (nl == nullptr) return false;
        ctx->sub_lens = nl;
        ctx->sub_cap = ncap;
    }
    uint32_t off = (uint32_t)ctx->sub_names_len;
    memcpy(ctx->sub_names + off, name, nlen);
    ctx->sub_names[off + nlen] = '\0';
    ctx->sub_names_len = (size_t)off + nlen + 1u;
    ctx->sub_offs[ctx->sub_count] = off;
    ctx->sub_lens[ctx->sub_count] = (uint32_t)nlen;
    ctx->sub_count++;
    return true;
}

static inline bool build_child_rel(const char *rel_prefix, size_t prefix_len, const char *dname,
                                   size_t nlen, char *child_rel, size_t cap, size_t *clen_out) {
    if (prefix_len > 0) {
        if (prefix_len + 1u + nlen >= cap) return false;
        memcpy(child_rel, rel_prefix, prefix_len);
        child_rel[prefix_len] = '/';
        memcpy(child_rel + prefix_len + 1u, dname, nlen);
        child_rel[prefix_len + 1u + nlen] = '\0';
        *clen_out = prefix_len + 1u + nlen;
    } else {
        if (nlen >= cap) return false;
        memcpy(child_rel, dname, nlen);
        child_rel[nlen] = '\0';
        *clen_out = nlen;
    }
    return true;
}

static inline void walk_handle_entry(walk_ctx_t *ctx, const char *rel_prefix, size_t prefix_len,
                                     const char *dname, size_t nlen, bool is_dir) {
    if (nlen == 0 || (dname[0] == '.' &&
                      (nlen == 1 || (nlen == 2 && dname[1] == '.') ||
                       (nlen == 4 && memcmp(dname, ".git", 4) == 0)))) {
        return;
    }
    char child_rel[CWT_MAX_PATH];
    size_t clen = 0;
    if (!build_child_rel(rel_prefix, prefix_len, dname, nlen, child_rel, sizeof(child_rel),
                         &clen)) {
        return;
    }
    if (!is_dir) {
        if (tracked_set_contains(ctx->tracked, child_rel, clen)) {
            return;
        }
        if (!is_ignored(ctx->ignores, child_rel, clen, dname, nlen, false)) {
            ctx->untracked++;
            struct stat ust;
            if (fstatat(ctx->wt_fd, child_rel, &ust, AT_SYMLINK_NOFOLLOW) == 0) {
                int64_t umt = stat_mtime_sec(&ust);
                if (umt > ctx->untracked_mtime) {
                    ctx->untracked_mtime = umt;
                }
            }
        }
        return;
    }
    if (is_ignored(ctx->ignores, child_rel, clen, dname, nlen, true)) {
        return;
    }
    (void)walk_ctx_push_sub(ctx, dname, nlen);
}

#if defined(__APPLE__)
static void walk_process_attrbulk_span(walk_ctx_t *ctx, const uint8_t *span_start,
                                       const uint8_t *span_end, const char *rel_prefix,
                                       size_t prefix_len) {
    const uint8_t *p = span_start;
    while (p + sizeof(uint32_t) <= span_end) {
        uint32_t elen = 0;
        memcpy(&elen, p, sizeof(elen));
        if (elen < sizeof(uint32_t) + sizeof(attribute_set_t) || p + elen > span_end) {
            break;
        }
        const uint8_t *entry_end = p + elen;
        const uint8_t *f = p + sizeof(uint32_t);
        attribute_set_t ret;
        memcpy(&ret, f, sizeof(ret));
        f += sizeof(ret);

        const char *ename = nullptr;
        size_t nlen = 0;
        if ((ret.commonattr & ATTR_CMN_NAME) != 0 && f + sizeof(attrreference_t) <= entry_end) {
            attrreference_t nref;
            memcpy(&nref, f, sizeof(nref));
            if (nref.attr_dataoffset >= 0) {
                const uint8_t *nptr = f + (size_t)nref.attr_dataoffset;
                if (nptr >= p && nptr < entry_end &&
                    nref.attr_length <= (uint32_t)(entry_end - nptr)) {
                    ename = (const char *)nptr;
                    nlen = (size_t)nref.attr_length;
                    while (nlen > 0 && ename[nlen - 1] == '\0') nlen--;
                }
            }
            f += sizeof(attrreference_t);
        }

        fsobj_type_t otype = VNON;
        if ((ret.commonattr & ATTR_CMN_OBJTYPE) != 0 && f + sizeof(fsobj_type_t) <= entry_end) {
            memcpy(&otype, f, sizeof(otype));
        }

        if (ename != nullptr && nlen > 0) {
            walk_handle_entry(ctx, rel_prefix, prefix_len, ename, nlen, otype == VDIR);
        }
        p = entry_end;
    }
}

static bool attrbulk_span_has_gitignore(const uint8_t *span_start, const uint8_t *span_end) {
    const uint8_t *p = span_start;
    while (p + sizeof(uint32_t) <= span_end) {
        uint32_t elen = 0;
        memcpy(&elen, p, sizeof(elen));
        if (elen < sizeof(uint32_t) + sizeof(attribute_set_t) || p + elen > span_end) {
            break;
        }
        const uint8_t *entry_end = p + elen;
        const uint8_t *f = p + sizeof(uint32_t);
        attribute_set_t ret;
        memcpy(&ret, f, sizeof(ret));
        f += sizeof(ret);
        if ((ret.commonattr & ATTR_CMN_NAME) != 0 && f + sizeof(attrreference_t) <= entry_end) {
            attrreference_t nref;
            memcpy(&nref, f, sizeof(nref));
            if (nref.attr_dataoffset >= 0) {
                const uint8_t *nptr = f + (size_t)nref.attr_dataoffset;
                if (nptr >= p && nptr < entry_end &&
                    nref.attr_length <= (uint32_t)(entry_end - nptr)) {
                    const char *ename = (const char *)nptr;
                    size_t nlen = (size_t)nref.attr_length;
                    while (nlen > 0 && ename[nlen - 1] == '\0') nlen--;
                    if (nlen == 10 && memcmp(ename, ".gitignore", 10) == 0) {
                        return true;
                    }
                }
            }
        }
        p = entry_end;
    }
    return false;
}

static size_t attrbulk_span_bytes(const uint8_t *buf, size_t cap, int cnt) {
    const uint8_t *p = buf;
    const uint8_t *end = buf + cap;
    for (int i = 0; i < cnt; ++i) {
        if (p + sizeof(uint32_t) > end) break;
        uint32_t elen = 0;
        memcpy(&elen, p, sizeof(elen));
        if (elen < sizeof(uint32_t) || p + elen > end) break;
        p += elen;
    }
    return (size_t)(p - buf);
}
#elif defined(__linux__)
static bool getdents_span_has_gitignore(const uint8_t *buf, size_t nbytes) {
    size_t bpos = 0;
    while (bpos + offsetof(cwt_git_dirent64_t, d_name) < nbytes) {
        cwt_git_dirent64_t hdr;
        memcpy(&hdr, buf + bpos, sizeof(hdr));
        if (hdr.d_reclen == 0 || bpos + hdr.d_reclen > nbytes) break;
        const char *ename = (const char *)(buf + bpos + offsetof(cwt_git_dirent64_t, d_name));
        size_t nlen = strnlen(ename, hdr.d_reclen - offsetof(cwt_git_dirent64_t, d_name));
        if (nlen == 10 && memcmp(ename, ".gitignore", 10) == 0) return true;
        bpos += hdr.d_reclen;
    }
    return false;
}

static void walk_process_getdents_span(walk_ctx_t *ctx, int dir_fd, const uint8_t *buf,
                                       size_t nbytes, const char *rel_prefix, size_t prefix_len) {
    size_t bpos = 0;
    while (bpos + offsetof(cwt_git_dirent64_t, d_name) < nbytes) {
        cwt_git_dirent64_t hdr;
        memcpy(&hdr, buf + bpos, sizeof(hdr));
        if (hdr.d_reclen == 0 || bpos + hdr.d_reclen > nbytes) break;
        const char *ename = (const char *)(buf + bpos + offsetof(cwt_git_dirent64_t, d_name));
        size_t nlen = strnlen(ename, hdr.d_reclen - offsetof(cwt_git_dirent64_t, d_name));
        bpos += hdr.d_reclen;

        bool is_dir = false;
        if (hdr.d_type == DT_DIR) {
            is_dir = true;
        } else if (hdr.d_type == DT_UNKNOWN) {
            struct stat st;
            if (fstatat(dir_fd, ename, &st, AT_SYMLINK_NOFOLLOW) == 0 && S_ISDIR(st.st_mode)) {
                is_dir = true;
            }
        }
        walk_handle_entry(ctx, rel_prefix, prefix_len, ename, nlen, is_dir);
    }
}
#endif

static void walk_untracked_rec(walk_ctx_t *ctx, int dir_fd, const char *rel_prefix,
                               size_t prefix_len, int depth) {
    if (depth > 48) {
        return;
    }

    size_t saved_rules = ctx->ignores->count;
    size_t saved_subs = ctx->sub_count;
    size_t saved_sub_names = ctx->sub_names_len;

#if defined(__APPLE__)
    // Fast path: reuse directory entries already fetched by getattrlistbulk in scan_git_index()!
    const bulk_dir_t *cached =
        (ctx->bulk_cache != nullptr) ? bulk_cache_find(ctx->bulk_cache, rel_prefix, prefix_len)
                                     : nullptr;
    if (cached != nullptr && !cached->load_failed) {
        if (depth > 0 && cached->has_gitignore) {
            char gi_rel[CWT_MAX_PATH];
            size_t gi_len = 0;
            if (build_child_rel(rel_prefix, prefix_len, ".gitignore", 10, gi_rel, sizeof(gi_rel),
                                &gi_len)) {
                load_gitignore_file(ctx->wt_fd, gi_rel, rel_prefix, prefix_len, ctx->arena,
                                    ctx->ignores);
            }
        }
        for (uint32_t fi = 0; fi < cached->file_count; ++fi) {
            const bulk_file_t *bf = &cached->files[fi];
            walk_handle_entry(ctx, rel_prefix, prefix_len, bf->name, bf->name_len,
                              bf->obj_type == 3);
        }
    } else
#endif
    {
        int local_fd = dir_fd;
        bool close_local = false;
        if (local_fd < 0) {
            local_fd = openat(ctx->wt_fd, prefix_len > 0 ? rel_prefix : ".",
                              O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
            if (local_fd < 0) {
                ctx->ignores->count = saved_rules;
                return;
            }
            close_local = true;
        }

#if defined(__APPLE__)
        struct attrlist al;
        memset(&al, 0, sizeof(al));
        al.bitmapcount = ATTR_BIT_MAP_COUNT;
        al.commonattr = ATTR_CMN_RETURNED_ATTRS | ATTR_CMN_NAME | ATTR_CMN_OBJTYPE;

        bool gi_checked = (depth == 0);
        size_t used = 0;
        for (;;) {
            size_t avail = CWT_WALK_IO_BUF_SZ - used;
            if (avail < 4096u) {
                // Buffer full before EOF (huge directory): check .gitignore once then flush
                if (!gi_checked) {
                    load_gitignore_file(local_fd, ".gitignore", rel_prefix, prefix_len, ctx->arena,
                                        ctx->ignores);
                    gi_checked = true;
                }
                walk_process_attrbulk_span(ctx, ctx->io_buf, ctx->io_buf + used, rel_prefix,
                                           prefix_len);
                used = 0;
                avail = CWT_WALK_IO_BUF_SZ;
            }
            int cnt = getattrlistbulk(local_fd, &al, ctx->io_buf + used, avail, 0);
            if (cnt <= 0) {
                break;
            }
            size_t got = attrbulk_span_bytes(ctx->io_buf + used, avail, cnt);
            if (got == 0) break;
            used += got;
            used = (used + 7u) & ~(size_t)7u;
        }
        if (used > 0) {
            if (!gi_checked && attrbulk_span_has_gitignore(ctx->io_buf, ctx->io_buf + used)) {
                load_gitignore_file(local_fd, ".gitignore", rel_prefix, prefix_len, ctx->arena,
                                    ctx->ignores);
            }
            walk_process_attrbulk_span(ctx, ctx->io_buf, ctx->io_buf + used, rel_prefix,
                                       prefix_len);
        }
#elif defined(__linux__)
        bool gi_checked = (depth == 0);
        size_t used = 0;
        for (;;) {
            size_t avail = CWT_WALK_IO_BUF_SZ - used;
            if (avail < 4096u) {
                if (!gi_checked) {
                    load_gitignore_file(local_fd, ".gitignore", rel_prefix, prefix_len, ctx->arena,
                                        ctx->ignores);
                    gi_checked = true;
                }
                walk_process_getdents_span(ctx, local_fd, ctx->io_buf, used, rel_prefix,
                                           prefix_len);
                used = 0;
                avail = CWT_WALK_IO_BUF_SZ;
            }
            long nread = syscall(SYS_getdents64, local_fd, ctx->io_buf + used, avail);
            if (nread <= 0) {
                break;
            }
            used += (size_t)nread;
        }
        if (used > 0) {
            if (!gi_checked && getdents_span_has_gitignore(ctx->io_buf, used)) {
                load_gitignore_file(local_fd, ".gitignore", rel_prefix, prefix_len, ctx->arena,
                                    ctx->ignores);
            }
            walk_process_getdents_span(ctx, local_fd, ctx->io_buf, used, rel_prefix, prefix_len);
        }
#else
        if (depth > 0) {
            load_gitignore_file(local_fd, ".gitignore", rel_prefix, prefix_len, ctx->arena,
                                ctx->ignores);
        }
        int dup_fd = dup(local_fd);
        if (dup_fd >= 0) {
            DIR *dp = fdopendir(dup_fd);
            if (dp != nullptr) {
                struct dirent *de;
                while ((de = readdir(dp)) != nullptr) {
                    const char *dname = de->d_name;
                    size_t nlen = strlen(dname);
                    bool is_dir = false;
#if defined(DT_DIR) && defined(DT_UNKNOWN)
                    if (de->d_type == DT_DIR) {
                        is_dir = true;
                    } else if (de->d_type == DT_UNKNOWN) {
                        struct stat st;
                        if (fstatat(local_fd, dname, &st, AT_SYMLINK_NOFOLLOW) == 0 &&
                            S_ISDIR(st.st_mode)) {
                            is_dir = true;
                        }
                    }
#else
                    struct stat st;
                    if (fstatat(local_fd, dname, &st, AT_SYMLINK_NOFOLLOW) == 0 &&
                        S_ISDIR(st.st_mode)) {
                        is_dir = true;
                    }
#endif
                    walk_handle_entry(ctx, rel_prefix, prefix_len, dname, nlen, is_dir);
                }
                closedir(dp);
            } else {
                close(dup_fd);
            }
        }
#endif
        if (close_local) {
            close(local_fd);
        }
    }

    // Now ctx->io_buf is 100% free — recurse into collected non-ignored subdirectories!
    size_t end_subs = ctx->sub_count;
    char child_rel[CWT_MAX_PATH];
    for (size_t si = saved_subs; si < end_subs; ++si) {
        const char *dname = ctx->sub_names + ctx->sub_offs[si];
        size_t nlen = ctx->sub_lens[si];
        size_t clen = 0;
        if (!build_child_rel(rel_prefix, prefix_len, dname, nlen, child_rel, sizeof(child_rel),
                             &clen)) {
            continue;
        }
#if defined(__APPLE__)
        // If child directory is already in bulk_cache, avoid openat()/close() completely!
        const bulk_dir_t *child_cached =
            (ctx->bulk_cache != nullptr) ? bulk_cache_find(ctx->bulk_cache, child_rel, clen)
                                         : nullptr;
        if (child_cached != nullptr && !child_cached->load_failed) {
            if (!child_cached->has_dot_git) {
                walk_untracked_rec(ctx, -1, child_rel, clen, depth + 1);
            }
            continue;
        }
#endif
        int open_base = (dir_fd >= 0) ? dir_fd : ctx->wt_fd;
        const char *open_rel = (dir_fd >= 0) ? dname : child_rel;
        int sub_fd = openat(open_base, open_rel, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
        if (sub_fd >= 0) {
            // Do not descend into embedded git repos (nested worktrees or submodules, #5248)
            struct stat git_st;
            if (fstatat(sub_fd, ".git", &git_st, AT_SYMLINK_NOFOLLOW) != 0) {
                walk_untracked_rec(ctx, sub_fd, child_rel, clen, depth + 1);
            }
            close(sub_fd);
        }
    }

    ctx->sub_count = saved_subs;
    ctx->sub_names_len = saved_sub_names;
    ctx->ignores->count = saved_rules;
}

static void walk_untracked(int wt_fd, const tracked_set_t *tracked, ignore_list_t *ignores,
                           ag_arena_t *arena, uint8_t *io_buf,
#if defined(__APPLE__)
                           bulk_cache_t *bulk_cache,
#endif
                           uint64_t *untracked_out, int64_t *untracked_mtime_out) {
    uint8_t *local_buf = io_buf;
    bool free_buf = false;
    if (local_buf == nullptr) {
        local_buf = (uint8_t *)malloc(CWT_WALK_IO_BUF_SZ);
        if (local_buf == nullptr) return;
        free_buf = true;
    }

    walk_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.wt_fd = wt_fd;
    ctx.tracked = tracked;
    ctx.ignores = ignores;
    ctx.arena = arena;
    ctx.io_buf = local_buf;
#if defined(__APPLE__)
    ctx.bulk_cache = bulk_cache;
#endif

    walk_untracked_rec(&ctx, -1, "", 0, 0);
    *untracked_out = ctx.untracked;
    if (untracked_mtime_out != nullptr && ctx.untracked_mtime > *untracked_mtime_out) {
        *untracked_mtime_out = ctx.untracked_mtime;
    }

    walk_ctx_destroy(&ctx);
    if (free_buf) free(local_buf);
}

// ---------------------------------------------------------------------------
// Compact Zero-Dependency SHA-1 (for verifying touched / racy-git files)
// ---------------------------------------------------------------------------

typedef struct {
    uint32_t state[5];
    uint64_t total;
    uint8_t buf[64];
    size_t buf_len;
} cwt_sha1_t;

static inline uint32_t sha1_rol(uint32_t v, unsigned n) {
    return (v << n) | (v >> (32u - n));
}

static void sha1_init(cwt_sha1_t *c) {
    c->state[0] = 0x67452301u;
    c->state[1] = 0xEFCDAB89u;
    c->state[2] = 0x98BADCFEu;
    c->state[3] = 0x10325476u;
    c->state[4] = 0xC3D2E1F0u;
    c->total = 0;
    c->buf_len = 0;
}

static void sha1_block(uint32_t st[5], const uint8_t blk[64]) {
    uint32_t w[80];
    for (int i = 0; i < 16; ++i) {
        w[i] = read_be32(blk + (size_t)i * 4u);
    }
    for (int i = 16; i < 80; ++i) {
        w[i] = sha1_rol(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);
    }
    uint32_t a = st[0], b = st[1], c = st[2], d = st[3], e = st[4];
    for (int i = 0; i < 80; ++i) {
        uint32_t f, k;
        if (i < 20) {
            f = (b & c) | ((~b) & d);
            k = 0x5A827999u;
        } else if (i < 40) {
            f = b ^ c ^ d;
            k = 0x6ED9EBA1u;
        } else if (i < 60) {
            f = (b & c) | (b & d) | (c & d);
            k = 0x8F1BBCDCu;
        } else {
            f = b ^ c ^ d;
            k = 0xCA62C1D6u;
        }
        uint32_t tmp = sha1_rol(a, 5) + f + e + k + w[i];
        e = d;
        d = c;
        c = sha1_rol(b, 30);
        b = a;
        a = tmp;
    }
    st[0] += a;
    st[1] += b;
    st[2] += c;
    st[3] += d;
    st[4] += e;
}

static void sha1_update(cwt_sha1_t *c, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    c->total += (uint64_t)len;
    if (c->buf_len > 0) {
        size_t take = 64u - c->buf_len;
        if (take > len) take = len;
        memcpy(c->buf + c->buf_len, p, take);
        c->buf_len += take;
        p += take;
        len -= take;
        if (c->buf_len == 64u) {
            sha1_block(c->state, c->buf);
            c->buf_len = 0;
        }
    }
    while (len >= 64u) {
        sha1_block(c->state, p);
        p += 64u;
        len -= 64u;
    }
    if (len > 0) {
        memcpy(c->buf, p, len);
        c->buf_len = len;
    }
}

static void sha1_final(cwt_sha1_t *c, uint8_t out[20]) {
    uint64_t bits = c->total * 8ULL;
    uint8_t pad = 0x80u;
    sha1_update(c, &pad, 1u);
    uint8_t zero = 0;
    while (c->buf_len != 56u) {
        sha1_update(c, &zero, 1u);
    }
    uint8_t len_be[8];
    for (int i = 0; i < 8; ++i) {
        len_be[i] = (uint8_t)(bits >> (56 - i * 8));
    }
    sha1_update(c, len_be, 8u);
    for (int i = 0; i < 5; ++i) {
        out[i * 4 + 0] = (uint8_t)(c->state[i] >> 24);
        out[i * 4 + 1] = (uint8_t)(c->state[i] >> 16);
        out[i * 4 + 2] = (uint8_t)(c->state[i] >> 8);
        out[i * 4 + 3] = (uint8_t)(c->state[i]);
    }
}

static bool verify_worktree_blob_sha1(int wt_fd, const char *path, bool is_symlink, uint64_t fsize,
                                      const uint8_t expected_oid[20]) {
    cwt_sha1_t ctx;
    sha1_init(&ctx);
    char hdr[64];
    int hlen = snprintf(hdr, sizeof(hdr), "blob %llu", (unsigned long long)fsize);
    if (hlen <= 0 || (size_t)hlen >= sizeof(hdr)) {
        return false;
    }
    sha1_update(&ctx, hdr, (size_t)hlen + 1u); // includes NUL byte

    if (is_symlink) {
        char link_buf[CWT_MAX_PATH];
        ssize_t n = readlinkat(wt_fd, path, link_buf, sizeof(link_buf));
        if (n < 0 || (uint64_t)n != fsize) {
            return false;
        }
        sha1_update(&ctx, link_buf, (size_t)n);
    } else {
        int fd = openat(wt_fd, path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
        if (fd < 0) {
            return false;
        }
        struct stat st;
        if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
            close(fd);
            return false;
        }
        uint8_t buf[16384];
        uint64_t total = 0;
        for (;;) {
            ssize_t n = read(fd, buf, sizeof(buf));
            if (n < 0) {
                if (errno == EINTR) continue;
                close(fd);
                return false;
            }
            if (n == 0) break;
            sha1_update(&ctx, buf, (size_t)n);
            total += (uint64_t)n;
        }
        close(fd);
        if (total != fsize) {
            return false;
        }
    }
    uint8_t digest[20];
    sha1_final(&ctx, digest);
    return memcmp(digest, expected_oid, 20u) == 0;
}

// ---------------------------------------------------------------------------
// Compact Zero-Dependency RFC 1950/1951 Zlib Inflate (for Git commits/trees)
// ---------------------------------------------------------------------------

typedef struct {
    const uint8_t *in;
    size_t in_len;
    size_t in_pos;
    uint64_t bitbuf;
    int bitcnt;
} inf_bits_t;

typedef struct {
    int count[16];
    uint16_t symbol[288];
} inf_huff_t;

static inline bool inf_fill(inf_bits_t *b, int need) {
    while (b->bitcnt < need) {
        if (b->in_pos >= b->in_len) return false;
        b->bitbuf |= (uint64_t)b->in[b->in_pos++] << b->bitcnt;
        b->bitcnt += 8;
    }
    return true;
}

static inline int inf_read_bits(inf_bits_t *b, int n) {
    if (n == 0) return 0;
    if (!inf_fill(b, n)) return -1;
    int v = (int)(b->bitbuf & ((1ULL << n) - 1ULL));
    b->bitbuf >>= n;
    b->bitcnt -= n;
    return v;
}

static bool inf_build_huff(inf_huff_t *h, const uint8_t *lengths, int nsyms) {
    if (nsyms < 0 || nsyms > 288) return false;
    memset(h->count, 0, sizeof(h->count));
    for (int i = 0; i < nsyms; ++i) {
        if (lengths[i] > 15u) return false;
        h->count[lengths[i]]++;
    }
    if (h->count[0] == nsyms) return true;
    int left = 1;
    for (int len = 1; len <= 15; ++len) {
        left <<= 1;
        left -= h->count[len];
        if (left < 0) return false;
    }
    int offs[16];
    offs[1] = 0;
    for (int len = 1; len < 15; ++len) {
        offs[len + 1] = offs[len] + h->count[len];
    }
    for (int sym = 0; sym < nsyms; ++sym) {
        if (lengths[sym] != 0) {
            h->symbol[offs[lengths[sym]]++] = (uint16_t)sym;
        }
    }
    return true;
}

static int inf_decode(inf_bits_t *b, const inf_huff_t *h) {
    int code = 0;
    int first = 0;
    int index = 0;
    for (int len = 1; len <= 15; ++len) {
        int bit = inf_read_bits(b, 1);
        if (bit < 0) return -1;
        code |= bit;
        int cnt = h->count[len];
        if (code - cnt < first) {
            return (int)h->symbol[index + (code - first)];
        }
        index += cnt;
        first = (first + cnt) << 1;
        code <<= 1;
    }
    return -1;
}

static bool decode_git_ofs_varint(const uint8_t *data, size_t end, size_t *pos_io, uint64_t *out) {
    size_t pos = *pos_io;
    if (pos >= end) {
        return false;
    }
    uint8_t c = data[pos++];
    uint64_t val = (uint64_t)(c & 0x7Fu);
    while ((c & 0x80u) != 0) {
        if (pos >= end || val > (UINT64_MAX >> 7) - 1ULL) {
            return false;
        }
        c = data[pos++];
        val = ((val + 1ULL) << 7) | (uint64_t)(c & 0x7Fu);
    }
    *pos_io = pos;
    *out = val;
    return true;
}

static bool decode_git_size_varint(const uint8_t *data, size_t end, size_t *pos_io, uint64_t *out) {
    size_t pos = *pos_io;
    uint64_t val = 0;
    unsigned shift = 0;
    for (;;) {
        if (pos >= end) {
            return false;
        }
        uint8_t c = data[pos++];
        if (shift >= 64u) {
            return false;
        }
        uint64_t chunk = (uint64_t)(c & 0x7Fu);
        if (shift == 63u && chunk > 1ULL) {
            return false;
        }
        val |= chunk << shift;
        if ((c & 0x80u) == 0) {
            *pos_io = pos;
            *out = val;
            return true;
        }
        shift += 7u;
    }
}

constexpr size_t CWT_MAX_GIT_OBJ_SIZE = 16u * 1024u * 1024u;
constexpr size_t CWT_ZLIB_BOMB_THRESHOLD = 256u * 1024u;
constexpr size_t CWT_ZLIB_MAX_RATIO = 128u;
constexpr int CWT_MAX_DELTA_DEPTH = 16;

static bool zlib_inflate_ex(const uint8_t *src, size_t src_len, uint8_t **out_data, size_t *out_len,
                            size_t max_out, bool allow_truncate) {
    const size_t limit = (max_out > 0 && max_out <= CWT_MAX_GIT_OBJ_SIZE)
                             ? max_out
                             : CWT_MAX_GIT_OBJ_SIZE;

    *out_data = nullptr;
    *out_len = 0;
    if (src_len < 6u) return false;
    uint8_t cmf = src[0];
    uint8_t flg = src[1];
    if ((cmf & 0x0Fu) != 8u || (((unsigned)cmf << 8) | flg) % 31u != 0u) {
        return false;
    }
    size_t hdr = 2u + ((flg & 0x20u) ? 4u : 0u);
    if (hdr >= src_len) return false;

    inf_bits_t b = {.in = src + hdr, .in_len = src_len - hdr, .in_pos = 0, .bitbuf = 0, .bitcnt = 0};

    size_t cap = 4096u;
    if (cap > limit) cap = limit > 0 ? limit : 1u;
    uint8_t *out = (uint8_t *)malloc(cap);
    if (out == nullptr) return false;
    size_t olen = 0;

    static const uint16_t k_len_base[29] = {
        3,  4,  5,  6,  7,  8,  9,  10, 11,  13,  15,  17,  19,  23, 27,
        31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258,
    };
    static const uint8_t k_len_extra[29] = {
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    };
    static const uint16_t k_dist_base[30] = {
        1,    2,    3,    4,    5,    7,    9,    13,    17,    25,    33,    49,    65,    97,    129,
        193,  257,  385,  513,  769,  1025, 1537, 2049,  3073,  4097,  6145,  8193,  12289, 16385, 24577,
    };
    static const uint8_t k_dist_extra[30] = {
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13,
    };
    static const uint8_t k_clen_order[19] = {
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    };

    bool ok = true;
    int bfinal = 0;
    while (!bfinal) {
        bfinal = inf_read_bits(&b, 1);
        int btype = inf_read_bits(&b, 2);
        if (bfinal < 0 || btype < 0 || btype == 3) {
            ok = false;
            break;
        }
        if (btype == 0) {
            // Uncompressed block
            b.bitbuf = 0;
            b.bitcnt = 0;
            if (b.in_pos + 4u > b.in_len) {
                ok = false;
                break;
            }
            uint16_t len = (uint16_t)(b.in[b.in_pos] | ((uint16_t)b.in[b.in_pos + 1] << 8));
            uint16_t nlen = (uint16_t)(b.in[b.in_pos + 2] | ((uint16_t)b.in[b.in_pos + 3] << 8));
            b.in_pos += 4u;
            if ((uint16_t)(len ^ nlen) != 0xFFFFu || b.in_pos + len > b.in_len) {
                ok = false;
                break;
            }
            size_t copy_n = len;
            if (copy_n > limit - olen) {
                if (allow_truncate) {
                    copy_n = limit - olen;
                } else {
                    ok = false;
                    break;
                }
            }
            if (olen + copy_n > cap) {
                size_t ncap = cap;
                while (ncap < olen + copy_n) {
                    ncap = (ncap > limit / 2u) ? limit : (ncap * 2u);
                }
                uint8_t *no = (uint8_t *)realloc(out, ncap);
                if (no == nullptr) {
                    ok = false;
                    break;
                }
                out = no;
                cap = ncap;
            }
            memcpy(out + olen, b.in + b.in_pos, copy_n);
            olen += copy_n;
            b.in_pos += len;
            if (allow_truncate && olen >= limit) break;
            continue;
        }

        inf_huff_t lit_h, dist_h;
        if (btype == 1) {
            uint8_t ll[288];
            uint8_t dl[32];
            for (int i = 0; i <= 143; ++i) ll[i] = 8;
            for (int i = 144; i <= 255; ++i) ll[i] = 9;
            for (int i = 256; i <= 279; ++i) ll[i] = 7;
            for (int i = 280; i <= 287; ++i) ll[i] = 8;
            for (int i = 0; i < 32; ++i) dl[i] = 5;
            if (!inf_build_huff(&lit_h, ll, 288) || !inf_build_huff(&dist_h, dl, 32)) {
                ok = false;
                break;
            }
        } else {
            int hlit = inf_read_bits(&b, 5);
            int hdist = inf_read_bits(&b, 5);
            int hclen = inf_read_bits(&b, 4);
            if (hlit < 0 || hdist < 0 || hclen < 0) {
                ok = false;
                break;
            }
            hlit += 257;
            hdist += 1;
            hclen += 4;
            if (hlit > 286 || hdist > 30) {
                ok = false;
                break;
            }
            uint8_t cl[19] = {};
            for (int i = 0; i < hclen; ++i) {
                int v = inf_read_bits(&b, 3);
                if (v < 0) {
                    ok = false;
                    break;
                }
                cl[k_clen_order[i]] = (uint8_t)v;
            }
            if (!ok) break;
            inf_huff_t cl_h;
            if (!inf_build_huff(&cl_h, cl, 19)) {
                ok = false;
                break;
            }
            uint8_t lengths[320];
            int total_codes = hlit + hdist;
            int idx = 0;
            while (idx < total_codes) {
                int sym = inf_decode(&b, &cl_h);
                if (sym < 0) {
                    ok = false;
                    break;
                }
                if (sym < 16) {
                    lengths[idx++] = (uint8_t)sym;
                } else {
                    uint8_t rep_val = 0;
                    int rep_cnt = 0;
                    if (sym == 16) {
                        if (idx == 0) {
                            ok = false;
                            break;
                        }
                        int ex = inf_read_bits(&b, 2);
                        if (ex < 0) {
                            ok = false;
                            break;
                        }
                        rep_val = lengths[idx - 1];
                        rep_cnt = 3 + ex;
                    } else if (sym == 17) {
                        int ex = inf_read_bits(&b, 3);
                        if (ex < 0) {
                            ok = false;
                            break;
                        }
                        rep_cnt = 3 + ex;
                    } else {
                        int ex = inf_read_bits(&b, 7);
                        if (ex < 0) {
                            ok = false;
                            break;
                        }
                        rep_cnt = 11 + ex;
                    }
                    if (idx + rep_cnt > total_codes) {
                        ok = false;
                        break;
                    }
                    memset(lengths + idx, rep_val, (size_t)rep_cnt);
                    idx += rep_cnt;
                }
            }
            if (!ok || !inf_build_huff(&lit_h, lengths, hlit) ||
                !inf_build_huff(&dist_h, lengths + hlit, hdist)) {
                ok = false;
                break;
            }
        }

        for (;;) {
            int sym = inf_decode(&b, &lit_h);
            if (sym < 0) {
                ok = false;
                break;
            }
            if (sym < 256) {
                if (olen >= limit) {
                    if (allow_truncate) {
                        bfinal = 1;
                        break;
                    }
                    ok = false;
                    break;
                }
                if (olen >= cap) {
                    size_t ncap = (cap > limit / 2u) ? limit : (cap * 2u);
                    uint8_t *no = (uint8_t *)realloc(out, ncap);
                    if (no == nullptr) {
                        ok = false;
                        break;
                    }
                    out = no;
                    cap = ncap;
                }
                out[olen++] = (uint8_t)sym;
                if (allow_truncate && olen >= limit) {
                    bfinal = 1;
                    break;
                }
            } else if (sym == 256) {
                break;
            } else {
                int lidx = sym - 257;
                if (lidx < 0 || lidx >= 29) {
                    ok = false;
                    break;
                }
                int lex = inf_read_bits(&b, k_len_extra[lidx]);
                int dsym = inf_decode(&b, &dist_h);
                if (lex < 0 || dsym < 0 || dsym >= 30) {
                    ok = false;
                    break;
                }
                int dex = inf_read_bits(&b, k_dist_extra[dsym]);
                if (dex < 0) {
                    ok = false;
                    break;
                }
                size_t mlen = (size_t)k_len_base[lidx] + (size_t)lex;
                size_t dist = (size_t)k_dist_base[dsym] + (size_t)dex;
                if (dist == 0 || dist > olen) {
                    ok = false;
                    break;
                }
                if (mlen > limit - olen) {
                    if (allow_truncate) {
                        mlen = limit - olen;
                    } else {
                        ok = false;
                        break;
                    }
                }
                // Early zip-bomb guard: reject extreme DEFLATE expansion (>128:1 above 256 KiB)
                size_t next_olen = olen + mlen;
                if (next_olen > CWT_ZLIB_BOMB_THRESHOLD &&
                    next_olen > (b.in_pos + 1u) * CWT_ZLIB_MAX_RATIO) {
                    ok = false;
                    break;
                }
                if (next_olen > cap) {
                    size_t ncap = cap;
                    while (ncap < next_olen) {
                        ncap = (ncap > limit / 2u) ? limit : (ncap * 2u);
                    }
                    uint8_t *no = (uint8_t *)realloc(out, ncap);
                    if (no == nullptr) {
                        ok = false;
                        break;
                    }
                    out = no;
                    cap = ncap;
                }
                for (size_t k = 0; k < mlen; ++k) {
                    out[olen] = out[olen - dist];
                    olen++;
                }
                if (allow_truncate && olen >= limit) {
                    bfinal = 1;
                    break;
                }
            }
        }
        if (!ok) break;
    }

    if (!ok) {
        free(out);
        return false;
    }
    *out_data = out;
    *out_len = olen;
    return true;
}

static bool zlib_inflate(const uint8_t *src, size_t src_len, uint8_t **out_data, size_t *out_len,
                         size_t max_out) {
    return zlib_inflate_ex(src, src_len, out_data, out_len, max_out, max_out > 0);
}

// ---------------------------------------------------------------------------
// Native Git Loose Object & Packfile v2 Reader (for HEAD commit/tree OIDs)
// ---------------------------------------------------------------------------

static int hex_nibble(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static bool hex_to_oid20(const char *hex, uint8_t oid[20]) {
    for (int i = 0; i < 20; ++i) {
        int hi = hex_nibble(hex[i * 2]);
        int lo = hex_nibble(hex[i * 2 + 1]);
        if (hi < 0 || lo < 0) return false;
        oid[i] = (uint8_t)((hi << 4) | lo);
    }
    return true;
}

static void oid20_to_hex(const uint8_t oid[20], char hex[41]) {
    static const char k_hex[] = "0123456789abcdef";
    for (int i = 0; i < 20; ++i) {
        hex[i * 2] = k_hex[oid[i] >> 4];
        hex[i * 2 + 1] = k_hex[oid[i] & 0xFu];
    }
    hex[40] = '\0';
}

typedef struct {
    uint8_t oids[CWT_MAX_DELTA_DEPTH + 1][20];
    int count;
} cwt_delta_stack_t;

static bool delta_stack_contains(const cwt_delta_stack_t *st, const uint8_t oid[20]) {
    if (st == nullptr) return false;
    for (int i = 0; i < st->count; ++i) {
        if (memcmp(st->oids[i], oid, 20u) == 0) return true;
    }
    return false;
}

static bool read_git_object_rec(int common_fd, cwt_common_entry_t *ce, const uint8_t oid[20],
                                uint8_t **payload_out, size_t *payload_len_out, int *type_out,
                                size_t max_out, int depth, cwt_delta_stack_t *stack);

static bool read_git_object(int common_fd, cwt_common_entry_t *ce, const uint8_t oid[20],
                            uint8_t **payload_out, size_t *payload_len_out, int *type_out,
                            size_t max_out, int depth) {
    cwt_delta_stack_t stack = {.count = 0};
    return read_git_object_rec(common_fd, ce, oid, payload_out, payload_len_out, type_out, max_out,
                               depth, &stack);
}

static bool apply_git_delta(const uint8_t *base, size_t base_len, const uint8_t *delta,
                            size_t delta_len, uint8_t **out_buf, size_t *out_len) {
    size_t pos = 0;
    uint64_t expected_base = 0;
    if (!decode_git_size_varint(delta, delta_len, &pos, &expected_base)) {
        return false;
    }
    if (expected_base != base_len) return false;

    uint64_t res_size = 0;
    if (!decode_git_size_varint(delta, delta_len, &pos, &res_size)) {
        return false;
    }
    if (res_size > CWT_MAX_GIT_OBJ_SIZE) return false;

    uint8_t *res = (uint8_t *)malloc((size_t)res_size + 1u);
    if (res == nullptr) return false;
    size_t rpos = 0;

    while (pos < delta_len) {
        uint8_t cmd = delta[pos++];
        if ((cmd & 0x80u) != 0) {
            uint32_t cp_off = 0;
            uint32_t cp_sz = 0;
            if ((cmd & 0x01u) != 0) {
                if (pos >= delta_len) { free(res); return false; }
                cp_off |= (uint32_t)delta[pos++];
            }
            if ((cmd & 0x02u) != 0) {
                if (pos >= delta_len) { free(res); return false; }
                cp_off |= (uint32_t)delta[pos++] << 8;
            }
            if ((cmd & 0x04u) != 0) {
                if (pos >= delta_len) { free(res); return false; }
                cp_off |= (uint32_t)delta[pos++] << 16;
            }
            if ((cmd & 0x08u) != 0) {
                if (pos >= delta_len) { free(res); return false; }
                cp_off |= (uint32_t)delta[pos++] << 24;
            }
            if ((cmd & 0x10u) != 0) {
                if (pos >= delta_len) { free(res); return false; }
                cp_sz |= (uint32_t)delta[pos++];
            }
            if ((cmd & 0x20u) != 0) {
                if (pos >= delta_len) { free(res); return false; }
                cp_sz |= (uint32_t)delta[pos++] << 8;
            }
            if ((cmd & 0x40u) != 0) {
                if (pos >= delta_len) { free(res); return false; }
                cp_sz |= (uint32_t)delta[pos++] << 16;
            }
            if (cp_sz == 0) cp_sz = 0x10000u;
            uint64_t cp_end = 0;
            size_t r_end = 0;
            if (ckd_add(&cp_end, (uint64_t)cp_off, (uint64_t)cp_sz) || cp_end > base_len ||
                ckd_add(&r_end, rpos, (size_t)cp_sz) || r_end > res_size) {
                free(res);
                return false;
            }
            memcpy(res + rpos, base + cp_off, cp_sz);
            rpos = r_end;
        } else if (cmd > 0) {
            size_t d_end = 0;
            size_t r_end = 0;
            if (ckd_add(&d_end, pos, (size_t)cmd) || d_end > delta_len ||
                ckd_add(&r_end, rpos, (size_t)cmd) || r_end > res_size) {
                free(res);
                return false;
            }
            memcpy(res + rpos, delta + pos, cmd);
            pos = d_end;
            rpos = r_end;
        } else {
            free(res);
            return false;
        }
    }

    if (rpos != res_size) {
        free(res);
        return false;
    }
    res[rpos] = 0;
    *out_buf = res;
    *out_len = rpos;
    return true;
}

static bool read_pack_entry_at_rec(int common_fd, cwt_common_entry_t *ce, const uint8_t *pack,
                                   size_t pack_len, uint64_t off, uint8_t **out_buf,
                                   size_t *out_len, int *type_out, size_t max_out, int depth,
                                   cwt_delta_stack_t *stack) {
    if (depth > CWT_MAX_DELTA_DEPTH || pack_len <= 12u || off < 12u || off >= pack_len) {
        return false;
    }
    if (memcmp(pack, "PACK", 4u) != 0) {
        return false;
    }
    uint32_t pver = read_be32(pack + 4u);
    if (pver != 2u && pver != 3u) {
        return false;
    }

    size_t pos = (size_t)off;
    uint8_t b = pack[pos++];
    int obj_type = (b >> 4) & 7;
    uint64_t obj_size = (uint64_t)(b & 0x0Fu);
    unsigned shift = 4u;
    while ((b & 0x80u) != 0) {
        if (pos >= pack_len || shift >= 64u) return false;
        b = pack[pos++];
        uint64_t chunk = (uint64_t)(b & 0x7Fu);
        if (shift >= 60u && chunk > (UINT64_MAX >> shift)) return false;
        obj_size |= chunk << shift;
        shift += 7u;
    }
    if (obj_size > CWT_MAX_GIT_OBJ_SIZE) {
        return false;
    }

    if (obj_type >= 1 && obj_type <= 4) {
        if (type_out != nullptr) *type_out = obj_type;
        if (max_out > 0 && max_out < (size_t)obj_size) {
            return zlib_inflate_ex(pack + pos, pack_len - pos, out_buf, out_len, max_out, true);
        }
        size_t exact_lim = (obj_size > 0) ? (size_t)obj_size : 1u;
        if (!zlib_inflate_ex(pack + pos, pack_len - pos, out_buf, out_len, exact_lim, false)) {
            return false;
        }
        if (*out_len != (size_t)obj_size) {
            free(*out_buf);
            *out_buf = nullptr;
            *out_len = 0;
            return false;
        }
        return true;
    }
    if (obj_type == 6) {
        // OBJ_OFS_DELTA
        uint64_t neg_ofs = 0;
        if (!decode_git_ofs_varint(pack, pack_len, &pos, &neg_ofs)) return false;
        if (neg_ofs == 0 || neg_ofs > off - 12u) return false;
        uint8_t *base = nullptr;
        size_t base_len = 0;
        int base_type = 0;
        if (!read_pack_entry_at_rec(common_fd, ce, pack, pack_len, off - neg_ofs, &base, &base_len,
                                    &base_type, 0, depth + 1, stack)) {
            return false;
        }
        uint8_t *delta = nullptr;
        size_t delta_len = 0;
        size_t dlim = (obj_size > 0) ? (size_t)obj_size : 1u;
        bool ok = zlib_inflate_ex(pack + pos, pack_len - pos, &delta, &delta_len, dlim, false) &&
                  delta_len == (size_t)obj_size;
        if (ok) {
            ok = apply_git_delta(base, base_len, delta, delta_len, out_buf, out_len);
            if (ok && type_out != nullptr) *type_out = base_type;
        }
        free(base);
        free(delta);
        return ok;
    }
    if (obj_type == 7) {
        // OBJ_REF_DELTA
        if (pos + 20u > pack_len) return false;
        uint8_t base_oid[20];
        memcpy(base_oid, pack + pos, 20u);
        pos += 20u;
        if (delta_stack_contains(stack, base_oid)) {
            return false;
        }
        uint8_t *base = nullptr;
        size_t base_len = 0;
        int base_type = 0;
        if (!read_git_object_rec(common_fd, ce, base_oid, &base, &base_len, &base_type, 0,
                                 depth + 1, stack)) {
            return false;
        }
        uint8_t *delta = nullptr;
        size_t delta_len = 0;
        size_t dlim = (obj_size > 0) ? (size_t)obj_size : 1u;
        bool ok = zlib_inflate_ex(pack + pos, pack_len - pos, &delta, &delta_len, dlim, false) &&
                  delta_len == (size_t)obj_size;
        if (ok) {
            ok = apply_git_delta(base, base_len, delta, delta_len, out_buf, out_len);
            if (ok && type_out != nullptr) *type_out = base_type;
        }
        free(base);
        free(delta);
        return ok;
    }
    return false;
}

static uint64_t lookup_pack_idx_v2(const uint8_t *idata, size_t isz, const uint8_t oid[20]) {
    if (isz < 1032u || idata[0] != 0xFFu || idata[1] != 't' || idata[2] != 'O' ||
        idata[3] != 'c' || read_be32(idata + 4) != 2u) {
        return UINT64_MAX;
    }
    uint32_t total = read_be32(idata + 8u + 255u * 4u);
    size_t oids_off = 8u + 1024u;
    size_t oids_sz = 0, crcs_off = 0, crcs_sz = 0, offs_off = 0, offs_sz = 0, large_off = 0;
    bool idx_bounds_ok = !ckd_mul(&oids_sz, (size_t)total, (size_t)20u) &&
                         !ckd_add(&crcs_off, oids_off, oids_sz) &&
                         !ckd_mul(&crcs_sz, (size_t)total, (size_t)4u) &&
                         !ckd_add(&offs_off, crcs_off, crcs_sz) &&
                         !ckd_mul(&offs_sz, (size_t)total, (size_t)4u) &&
                         !ckd_add(&large_off, offs_off, offs_sz) && large_off <= isz;
    if (!idx_bounds_ok) return UINT64_MAX;

    uint32_t lo = (oid[0] == 0) ? 0u : read_be32(idata + 8u + (size_t)(oid[0] - 1) * 4u);
    uint32_t hi = read_be32(idata + 8u + (size_t)oid[0] * 4u);
    if (lo > hi || hi > total) return UINT64_MAX;

    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        int c = memcmp(idata + oids_off + (size_t)mid * 20u, oid, 20u);
        if (c == 0) {
            uint32_t o32 = read_be32(idata + offs_off + (size_t)mid * 4u);
            if ((o32 & 0x80000000u) != 0) {
                uint32_t lidx = o32 & 0x7FFFFFFFu;
                size_t lbytes = 0, lend = 0;
                if (!ckd_mul(&lbytes, (size_t)lidx + 1u, (size_t)8u) &&
                    !ckd_add(&lend, large_off, lbytes) && lend <= isz) {
                    return read_be64(idata + large_off + (size_t)lidx * 8u);
                }
                return UINT64_MAX;
            }
            return (uint64_t)o32;
        }
        if (c < 0) lo = mid + 1u;
        else hi = mid;
    }
    return UINT64_MAX;
}

static void ensure_packs_loaded(cwt_common_entry_t *ce) {
    if (atomic_load_explicit(&ce->packs_loaded, memory_order_acquire)) {
        return;
    }
    pthread_mutex_lock(&ce->pack_mu);
    if (!atomic_load_explicit(&ce->packs_loaded, memory_order_relaxed)) {
        int pdir_fd = openat(ce->common_fd, "objects/pack", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        if (pdir_fd >= 0) {
            ce->pack_dir_fd = pdir_fd;
            int dup_fd = dup(pdir_fd);
            if (dup_fd >= 0) {
                DIR *dp = fdopendir(dup_fd);
                if (dp != nullptr) {
                    size_t cap = 0;
                    struct dirent *de;
                    while ((de = readdir(dp)) != nullptr) {
                        size_t nlen = strlen(de->d_name);
                        if (nlen < 5u || nlen + 2u >= CWT_MAX_NAME ||
                            memcmp(de->d_name + nlen - 4u, ".idx", 4u) != 0) {
                            continue;
                        }
                        int ifd = openat(pdir_fd, de->d_name, O_RDONLY | O_NONBLOCK | O_CLOEXEC);
                        if (ifd < 0) continue;
                        struct stat ist;
                        if (fstat(ifd, &ist) != 0 || !S_ISREG(ist.st_mode) || ist.st_size < 1032) {
                            close(ifd);
                            continue;
                        }
                        size_t isz = (size_t)ist.st_size;
                        void *imap = mmap(nullptr, isz, PROT_READ, MAP_PRIVATE, ifd, 0);
                        close(ifd);
                        if (imap == MAP_FAILED) continue;

                        if (ce->pack_count == cap) {
                            size_t ncap = cap == 0 ? 4u : cap * 2u;
                            cwt_pack_entry_t *np = (cwt_pack_entry_t *)realloc(
                                ce->packs, ncap * sizeof(cwt_pack_entry_t));
                            if (np == nullptr) {
                                munmap(imap, isz);
                                break;
                            }
                            ce->packs = np;
                            cap = ncap;
                        }
                        cwt_pack_entry_t *pk = &ce->packs[ce->pack_count++];
                        memset(pk, 0, sizeof(*pk));
                        memcpy(pk->pack_name, de->d_name, nlen - 4u);
                        memcpy(pk->pack_name + nlen - 4u, ".pack", 6u);
                        pk->idx_data = (const uint8_t *)imap;
                        pk->idx_len = isz;
                        atomic_init(&pk->pack_checked, false);
                    }
                    closedir(dp);
                } else {
                    close(dup_fd);
                }
            }
        }
        atomic_store_explicit(&ce->packs_loaded, true, memory_order_release);
    }
    pthread_mutex_unlock(&ce->pack_mu);
}

static bool read_packed_object(int common_fd, cwt_common_entry_t *ce, const uint8_t oid[20],
                               uint8_t **out_buf, size_t *out_len, int *type_out, size_t max_out,
                               int depth, cwt_delta_stack_t *stack) {
    if (depth > CWT_MAX_DELTA_DEPTH) return false;
    if (ce != nullptr) {
        ensure_packs_loaded(ce);
        for (size_t pi = 0; pi < ce->pack_count; ++pi) {
            cwt_pack_entry_t *pk = &ce->packs[pi];
            uint64_t pack_off = lookup_pack_idx_v2(pk->idx_data, pk->idx_len, oid);
            if (pack_off == UINT64_MAX) continue;

            if (!atomic_load_explicit(&pk->pack_checked, memory_order_acquire)) {
                pthread_mutex_lock(&ce->pack_mu);
                if (!atomic_load_explicit(&pk->pack_checked, memory_order_relaxed)) {
                    int pfd = openat(ce->pack_dir_fd, pk->pack_name, O_RDONLY | O_NONBLOCK | O_CLOEXEC);
                    if (pfd >= 0) {
                        struct stat pst;
                        if (fstat(pfd, &pst) == 0 && S_ISREG(pst.st_mode) && pst.st_size > 12) {
                            size_t psz = (size_t)pst.st_size;
                            void *pmap = mmap(nullptr, psz, PROT_READ, MAP_PRIVATE, pfd, 0);
                            if (pmap != MAP_FAILED) {
                                pk->pack_data = (const uint8_t *)pmap;
                                pk->pack_len = psz;
                            }
                        }
                        close(pfd);
                    }
                    atomic_store_explicit(&pk->pack_checked, true, memory_order_release);
                }
                pthread_mutex_unlock(&ce->pack_mu);
            }
            if (pk->pack_data != nullptr) {
                return read_pack_entry_at_rec(common_fd, ce, pk->pack_data, pk->pack_len, pack_off,
                                              out_buf, out_len, type_out, max_out, depth, stack);
            }
        }
        return false;
    }

    int pdir_fd = openat(common_fd, "objects/pack", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (pdir_fd < 0) return false;
    DIR *dp = fdopendir(pdir_fd);
    if (dp == nullptr) {
        close(pdir_fd);
        return false;
    }

    int pdfd = dirfd(dp);
    if (pdfd < 0) {
        closedir(dp);
        return false;
    }

    bool found = false;
    struct dirent *de;
    while (!found && (de = readdir(dp)) != nullptr) {
        size_t nlen = strlen(de->d_name);
        if (nlen < 5u || memcmp(de->d_name + nlen - 4u, ".idx", 4u) != 0) continue;

        int ifd = openat(pdfd, de->d_name, O_RDONLY | O_NONBLOCK | O_CLOEXEC);
        if (ifd < 0) continue;
        struct stat ist;
        if (fstat(ifd, &ist) != 0 || !S_ISREG(ist.st_mode) || ist.st_size < 1032) {
            close(ifd);
            continue;
        }
        size_t isz = (size_t)ist.st_size;
        void *imap = mmap(nullptr, isz, PROT_READ, MAP_PRIVATE, ifd, 0);
        close(ifd);
        if (imap == MAP_FAILED) continue;

        uint64_t pack_off = lookup_pack_idx_v2((const uint8_t *)imap, isz, oid);
        munmap(imap, isz);

        if (pack_off != UINT64_MAX && nlen + 2u < CWT_MAX_NAME) {
            char pack_name[CWT_MAX_NAME];
            memcpy(pack_name, de->d_name, nlen - 4u);
            memcpy(pack_name + nlen - 4u, ".pack", 6u);
            int pfd = openat(pdfd, pack_name, O_RDONLY | O_NONBLOCK | O_CLOEXEC);
            if (pfd >= 0) {
                struct stat pst;
                if (fstat(pfd, &pst) == 0 && S_ISREG(pst.st_mode) && pst.st_size > 12) {
                    size_t psz = (size_t)pst.st_size;
                    void *pmap = mmap(nullptr, psz, PROT_READ, MAP_PRIVATE, pfd, 0);
                    if (pmap != MAP_FAILED) {
                        found = read_pack_entry_at_rec(common_fd, nullptr, (const uint8_t *)pmap,
                                                       psz, pack_off, out_buf, out_len, type_out,
                                                       max_out, depth, stack);
                        munmap(pmap, psz);
                    }
                }
                close(pfd);
            }
        }
    }

    closedir(dp);
    return found;
}

static bool read_git_object_rec(int common_fd, cwt_common_entry_t *ce, const uint8_t oid[20],
                                uint8_t **payload_out, size_t *payload_len_out, int *type_out,
                                size_t max_out, int depth, cwt_delta_stack_t *stack) {
    if (depth > CWT_MAX_DELTA_DEPTH || common_fd < 0) return false;
    if (stack != nullptr) {
        if (delta_stack_contains(stack, oid) || stack->count > CWT_MAX_DELTA_DEPTH) {
            return false;
        }
        memcpy(stack->oids[stack->count++], oid, 20u);
    }

    bool ok_res = false;
    // Fast path: if packfiles are already loaded for this common_dir, search in-memory .idx first
    // (0 syscalls, content-addressed SHA-1 guarantees identical payload to any loose copy).
    bool tried_pack_first = false;
    if (ce != nullptr && atomic_load_explicit(&ce->packs_loaded, memory_order_acquire) &&
        ce->pack_count > 0) {
        tried_pack_first = true;
        if (read_packed_object(common_fd, ce, oid, payload_out, payload_len_out, type_out, max_out,
                               depth, stack)) {
            ok_res = true;
            goto done;
        }
    }

    {
        char hex[41];
        oid20_to_hex(oid, hex);
        char rel[64];
        snprintf(rel, sizeof(rel), "objects/%.2s/%s", hex, hex + 2);

        int fd = openat(common_fd, rel, O_RDONLY | O_NONBLOCK | O_CLOEXEC);
        if (fd >= 0) {
            struct stat st;
            if (fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0 &&
                st.st_size <= (off_t)CWT_MAX_GIT_OBJ_SIZE) {
                size_t fsz = (size_t)st.st_size;
                uint8_t *raw = (uint8_t *)malloc(fsz);
                if (raw != nullptr) {
                    size_t total = 0;
                    while (total < fsz) {
                        ssize_t n = read(fd, raw + total, fsz - total);
                        if (n < 0) {
                            if (errno == EINTR) continue;
                            break;
                        }
                        if (n == 0) break;
                        total += (size_t)n;
                    }
                    close(fd);
                    uint8_t *infl = nullptr;
                    size_t ilen = 0;
                    bool ok = (total == fsz) &&
                              zlib_inflate(raw, fsz, &infl, &ilen, max_out > 0 ? max_out + 64u : 0);
                    free(raw);
                    if (ok) {
                        const uint8_t *nul = (const uint8_t *)memchr(infl, '\0', ilen);
                        if (nul != nullptr) {
                            if (type_out != nullptr) {
                                if (ilen >= 6 && memcmp(infl, "commit", 6) == 0) *type_out = 1;
                                else if (ilen >= 4 && memcmp(infl, "tree", 4) == 0) *type_out = 2;
                                else if (ilen >= 4 && memcmp(infl, "blob", 4) == 0) *type_out = 3;
                                else *type_out = 0;
                            }
                            size_t hdr_len = (size_t)(nul - infl) + 1u;
                            size_t plen = ilen - hdr_len;
                            memmove(infl, infl + hdr_len, plen);
                            *payload_out = infl;
                            *payload_len_out = plen;
                            ok_res = true;
                            goto done;
                        }
                        free(infl);
                    }
                    goto done;
                }
            }
            close(fd);
        }
    }

    if (!tried_pack_first) {
        ok_res = read_packed_object(common_fd, ce, oid, payload_out, payload_len_out, type_out,
                                    max_out, depth, stack);
    }

done:
    if (stack != nullptr && stack->count > 0) {
        stack->count--;
    }
    return ok_res;
}

static void parse_commit_meta_buf(const uint8_t *buf, size_t len, int64_t *ts_out,
                                  char *subj_out, size_t subj_cap) {
    int64_t commit_ts = 0;
    int64_t author_ts = 0;
    const char *p = (const char *)buf;
    const char *end = p + len;
    const char *body = nullptr;

    while (p < end) {
        const char *nl = (const char *)memchr(p, '\n', (size_t)(end - p));
        const char *le = nl != nullptr ? nl : end;
        size_t llen = (size_t)(le - p);
        if (llen == 0) {
            body = (nl != nullptr) ? (nl + 1) : end;
            break;
        }
        bool is_committer = (llen > 10u && memcmp(p, "committer ", 10u) == 0);
        bool is_author = (!is_committer && llen > 7u && memcmp(p, "author ", 7u) == 0);
        if (is_committer || is_author) {
            const char *q = le;
            while (q > p && q[-1] == ' ') q--;
            while (q > p && q[-1] != ' ') q--; // tz
            while (q > p && q[-1] == ' ') q--;
            const char *ts_end = q;
            while (q > p && q[-1] >= '0' && q[-1] <= '9') q--;
            if (q < ts_end && (q == p || q[-1] == ' ')) {
                int64_t v = 0;
                for (const char *d = q; d < ts_end; ++d) {
                    if (v > (INT64_MAX - 9) / 10) break;
                    v = v * 10 + (*d - '0');
                }
                if (is_committer) commit_ts = v;
                else author_ts = v;
            }
        }
        if (nl == nullptr) break;
        p = nl + 1;
    }

    if (ts_out != nullptr) {
        *ts_out = (commit_ts > 0) ? commit_ts : author_ts;
    }
    if (subj_out != nullptr && subj_cap > 0) {
        subj_out[0] = '\0';
        if (body != nullptr && body < end) {
            while (body < end && (*body == '\n' || *body == '\r')) body++;
            const char *nl = (const char *)memchr(body, '\n', (size_t)(end - body));
            const char *le = nl != nullptr ? nl : end;
            while (le > body && (le[-1] == '\r' || le[-1] == ' ' || le[-1] == '\t')) le--;
            size_t slen = (size_t)(le - body);
            if (slen >= subj_cap) slen = subj_cap - 1u;
            // Replace control chars with space for clean single-line table/JSON display
            for (size_t i = 0; i < slen; ++i) {
                unsigned char ch = (unsigned char)body[i];
                subj_out[i] = (ch < 0x20u || ch == 0x7fu) ? ' ' : (char)ch;
            }
            subj_out[slen] = '\0';
        }
    }
}

static bool read_head_commit_meta(int common_fd, cwt_common_entry_t *ce, const char *head_sha_hex,
                                  int64_t *ts_out, char *subj_out, size_t subj_cap) {
    if (ts_out != nullptr) *ts_out = 0;
    if (subj_out != nullptr && subj_cap > 0) subj_out[0] = '\0';

    uint8_t commit_oid[20];
    if (!hex_to_oid20(head_sha_hex, commit_oid)) return false;

    size_t slot_start = 0;
    if (ce != nullptr) {
        uint64_t h = ag_hash_bytes((const char *)commit_oid, 20u);
        slot_start = (size_t)h & (CWT_COMMIT_TREE_SLOTS - 1u);
        pthread_mutex_lock(&ce->tree_mu);
        for (size_t probe = 0; probe < 16u; ++probe) {
            const cwt_commit_tree_slot_t *s =
                &ce->commit_trees[(slot_start + probe) & (CWT_COMMIT_TREE_SLOTS - 1u)];
            if (!s->used) break;
            if (memcmp(s->commit_oid, commit_oid, 20u) == 0 && s->has_meta) {
                if (ts_out != nullptr) *ts_out = s->commit_ts;
                if (subj_out != nullptr && subj_cap > 0) {
                    snprintf(subj_out, subj_cap, "%s", s->commit_subject);
                }
                pthread_mutex_unlock(&ce->tree_mu);
                return true;
            }
        }
        pthread_mutex_unlock(&ce->tree_mu);
    }

    uint8_t *buf = nullptr;
    size_t len = 0;
    int obj_type = 0;
    if (!read_git_object(common_fd, ce, commit_oid, &buf, &len, &obj_type, 2048u, 0)) {
        return false;
    }
    if (obj_type != 1) {
        free(buf);
        return false;
    }

    uint8_t tree_oid[20];
    bool has_tree = (len >= 45u && memcmp(buf, "tree ", 5u) == 0 &&
                     hex_to_oid20((const char *)(buf + 5), tree_oid));
    int64_t ts = 0;
    char subj[128];
    parse_commit_meta_buf(buf, len, &ts, subj, sizeof(subj));
    free(buf);

    if (ts_out != nullptr) *ts_out = ts;
    if (subj_out != nullptr && subj_cap > 0) {
        snprintf(subj_out, subj_cap, "%s", subj);
    }

    if (ce != nullptr && has_tree) {
        pthread_mutex_lock(&ce->tree_mu);
        for (size_t probe = 0; probe < 16u; ++probe) {
            cwt_commit_tree_slot_t *s =
                &ce->commit_trees[(slot_start + probe) & (CWT_COMMIT_TREE_SLOTS - 1u)];
            if (!s->used || memcmp(s->commit_oid, commit_oid, 20u) == 0) {
                memcpy(s->commit_oid, commit_oid, 20u);
                memcpy(s->tree_oid, tree_oid, 20u);
                s->commit_ts = ts;
                snprintf(s->commit_subject, sizeof(s->commit_subject), "%s", subj);
                s->used = true;
                s->has_meta = true;
                break;
            }
        }
        pthread_mutex_unlock(&ce->tree_mu);
    }
    return true;
}

static bool read_head_tree_oid(int common_fd, cwt_common_entry_t *ce, const char *head_sha_hex,
                               uint8_t tree_oid_out[20]) {
    uint8_t commit_oid[20];
    if (!hex_to_oid20(head_sha_hex, commit_oid)) return false;

    size_t slot_start = 0;
    if (ce != nullptr) {
        uint64_t h = ag_hash_bytes((const char *)commit_oid, 20u);
        slot_start = (size_t)h & (CWT_COMMIT_TREE_SLOTS - 1u);
        pthread_mutex_lock(&ce->tree_mu);
        for (size_t probe = 0; probe < 16u; ++probe) {
            const cwt_commit_tree_slot_t *s =
                &ce->commit_trees[(slot_start + probe) & (CWT_COMMIT_TREE_SLOTS - 1u)];
            if (!s->used) break;
            if (memcmp(s->commit_oid, commit_oid, 20u) == 0) {
                memcpy(tree_oid_out, s->tree_oid, 20u);
                pthread_mutex_unlock(&ce->tree_mu);
                return true;
            }
        }
        pthread_mutex_unlock(&ce->tree_mu);
    }

    uint8_t *buf = nullptr;
    size_t len = 0;
    int obj_type = 0;
    if (!read_git_object(common_fd, ce, commit_oid, &buf, &len, &obj_type, 256u, 0)) {
        return false;
    }
    bool ok = false;
    if (obj_type == 1 && len >= 45u && memcmp(buf, "tree ", 5u) == 0) {
        ok = hex_to_oid20((const char *)(buf + 5), tree_oid_out);
    }
    free(buf);

    if (ok && ce != nullptr) {
        pthread_mutex_lock(&ce->tree_mu);
        for (size_t probe = 0; probe < 16u; ++probe) {
            cwt_commit_tree_slot_t *s =
                &ce->commit_trees[(slot_start + probe) & (CWT_COMMIT_TREE_SLOTS - 1u)];
            if (!s->used || memcmp(s->commit_oid, commit_oid, 20u) == 0) {
                memcpy(s->commit_oid, commit_oid, 20u);
                memcpy(s->tree_oid, tree_oid_out, 20u);
                s->used = true;
                break;
            }
        }
        pthread_mutex_unlock(&ce->tree_mu);
    }
    return ok;
}

// ---------------------------------------------------------------------------
// Bounded Two-Sided Commit Graph Walk for Exact Ahead/Behind Counts
// ---------------------------------------------------------------------------

constexpr size_t CWT_AB_MAX_VISITED = 1024u;
constexpr size_t CWT_AB_HT_CAP = 2048u; // power of 2, load factor <= 0.5
constexpr size_t CWT_AB_MAX_PARENTS_PER_COMMIT = 16u;
constexpr uint8_t CWT_AB_LOCAL = 1u;
constexpr uint8_t CWT_AB_REMOTE = 2u;
constexpr uint8_t CWT_AB_COMMON = 4u;

typedef struct {
    uint8_t oid[20];
    int64_t ts;
    uint32_t parent_off;
    uint16_t nparents;
    uint8_t flags;
    uint8_t in_heap;
} cwt_ab_node_t;

typedef struct {
    int32_t ht[CWT_AB_HT_CAP];
    cwt_ab_node_t nodes[CWT_AB_MAX_VISITED];
    uint16_t heap[CWT_AB_MAX_VISITED];
    uint8_t (*parent_pool)[20];
    size_t parent_count;
    size_t parent_cap;
    size_t node_count;
    size_t heap_len;
    size_t non_common_in_heap;
    bool cap_exceeded;
} cwt_ab_ctx_t;

static bool read_commit_parents_and_time(int common_fd, cwt_common_entry_t *ce,
                                         const uint8_t oid[20],
                                         uint8_t parents_out[][20], size_t max_parents,
                                         size_t *nparents_out, int64_t *ts_out) {
    *nparents_out = 0;
    *ts_out = 0;

    uint8_t *buf = nullptr;
    size_t len = 0;
    int obj_type = 0;
    if (!read_git_object(common_fd, ce, oid, &buf, &len, &obj_type, 4096u, 0)) {
        return false;
    }
    if (obj_type != 1) {
        free(buf);
        return false;
    }

    size_t np = 0;
    int64_t ts = 0;
    const char *p = (const char *)buf;
    const char *end = p + len;
    while (p < end) {
        const char *nl = (const char *)memchr(p, '\n', (size_t)(end - p));
        const char *le = nl != nullptr ? nl : end;
        size_t llen = (size_t)(le - p);
        if (llen == 0) {
            break; // End of commit header block
        }
        if (llen == 47u && memcmp(p, "parent ", 7u) == 0) {
            if (np < max_parents && hex_to_oid20(p + 7, parents_out[np])) {
                np++;
            }
        } else if (llen > 10u && memcmp(p, "committer ", 10u) == 0) {
            // Format: "committer Name <email> <unix_ts> <tz>"
            const char *q = le;
            while (q > p && q[-1] == ' ') q--;
            while (q > p && q[-1] != ' ') q--; // skip tz
            while (q > p && q[-1] == ' ') q--;
            const char *ts_end = q;
            while (q > p && q[-1] >= '0' && q[-1] <= '9') q--;
            if (q < ts_end && (q == p || q[-1] == ' ')) {
                int64_t v = 0;
                for (const char *d = q; d < ts_end; ++d) {
                    if (v > (INT64_MAX - 9) / 10) break;
                    v = v * 10 + (*d - '0');
                }
                ts = v;
            }
        }
        if (nl == nullptr) break;
        p = nl + 1;
    }

    free(buf);
    *nparents_out = np;
    *ts_out = ts;
    return true;
}

static inline bool ab_heap_greater(const cwt_ab_ctx_t *ctx, uint16_t a, uint16_t b) {
    if (ctx->nodes[a].ts != ctx->nodes[b].ts) {
        return ctx->nodes[a].ts > ctx->nodes[b].ts;
    }
    return a < b;
}

static void ab_heap_push(cwt_ab_ctx_t *ctx, uint16_t node_idx) {
    size_t i = ctx->heap_len++;
    ctx->heap[i] = node_idx;
    while (i > 0) {
        size_t parent = (i - 1u) >> 1;
        if (!ab_heap_greater(ctx, ctx->heap[i], ctx->heap[parent])) break;
        uint16_t tmp = ctx->heap[parent];
        ctx->heap[parent] = ctx->heap[i];
        ctx->heap[i] = tmp;
        i = parent;
    }
}

static uint16_t ab_heap_pop(cwt_ab_ctx_t *ctx) {
    uint16_t top = ctx->heap[0];
    ctx->heap_len--;
    if (ctx->heap_len > 0) {
        ctx->heap[0] = ctx->heap[ctx->heap_len];
        size_t i = 0;
        for (;;) {
            size_t l = i * 2u + 1u;
            size_t r = l + 1u;
            size_t best = i;
            if (l < ctx->heap_len && ab_heap_greater(ctx, ctx->heap[l], ctx->heap[best])) {
                best = l;
            }
            if (r < ctx->heap_len && ab_heap_greater(ctx, ctx->heap[r], ctx->heap[best])) {
                best = r;
            }
            if (best == i) break;
            uint16_t tmp = ctx->heap[i];
            ctx->heap[i] = ctx->heap[best];
            ctx->heap[best] = tmp;
            i = best;
        }
    }
    return top;
}

static int32_t ab_ht_find(const cwt_ab_ctx_t *ctx, const uint8_t oid[20]) {
    uint64_t h = ag_hash_bytes((const char *)oid, 20u);
    size_t mask = CWT_AB_HT_CAP - 1u;
    size_t pos = (size_t)h & mask;
    for (;;) {
        int32_t idx = ctx->ht[pos];
        if (idx < 0) return -1;
        if (memcmp(ctx->nodes[idx].oid, oid, 20u) == 0) return idx;
        pos = (pos + 1u) & mask;
    }
}

static void ab_ht_insert(cwt_ab_ctx_t *ctx, const uint8_t oid[20], int32_t idx) {
    uint64_t h = ag_hash_bytes((const char *)oid, 20u);
    size_t mask = CWT_AB_HT_CAP - 1u;
    size_t pos = (size_t)h & mask;
    while (ctx->ht[pos] >= 0) {
        pos = (pos + 1u) & mask;
    }
    ctx->ht[pos] = idx;
}

static int32_t ab_touch_node(cwt_ab_ctx_t *ctx, int common_fd, cwt_common_entry_t *ce,
                             const uint8_t oid[20], uint8_t add_flags, bool allow_new) {
    int32_t idx = ab_ht_find(ctx, oid);
    if (idx >= 0) {
        cwt_ab_node_t *n = &ctx->nodes[idx];
        uint8_t old_f = n->flags;
        uint8_t new_f = old_f | add_flags;
        if ((new_f & (CWT_AB_LOCAL | CWT_AB_REMOTE)) == (CWT_AB_LOCAL | CWT_AB_REMOTE)) {
            new_f |= CWT_AB_COMMON;
        }
        if (new_f == old_f) return idx;

        bool was_common = (old_f & CWT_AB_COMMON) != 0;
        bool now_common = (new_f & CWT_AB_COMMON) != 0;
        n->flags = new_f;
        if (n->in_heap) {
            if (!was_common && now_common) {
                ctx->non_common_in_heap--;
            }
        } else {
            n->in_heap = 1u;
            ab_heap_push(ctx, (uint16_t)idx);
            if (!now_common) {
                ctx->non_common_in_heap++;
            }
        }
        return idx;
    }

    if (!allow_new) return -1;
    if (ctx->node_count >= CWT_AB_MAX_VISITED) {
        ctx->cap_exceeded = true;
        return -1;
    }

    uint8_t parents[CWT_AB_MAX_PARENTS_PER_COMMIT][20];
    size_t nparents = 0;
    int64_t ts = 0;
    if (!read_commit_parents_and_time(common_fd, ce, oid, parents, CWT_AB_MAX_PARENTS_PER_COMMIT,
                                      &nparents, &ts)) {
        ctx->cap_exceeded = true;
        return -1;
    }

    if (nparents > 0 && ctx->parent_count + nparents > ctx->parent_cap) {
        size_t ncap = ctx->parent_cap == 0 ? 256u : ctx->parent_cap * 2u;
        while (ncap < ctx->parent_count + nparents) ncap *= 2u;
        uint8_t (*npool)[20] = (uint8_t (*)[20])realloc(ctx->parent_pool, ncap * 20u);
        if (npool == nullptr) {
            ctx->cap_exceeded = true;
            return -1;
        }
        ctx->parent_pool = npool;
        ctx->parent_cap = ncap;
    }

    uint32_t poff = (uint32_t)ctx->parent_count;
    if (nparents > 0) {
        memcpy(ctx->parent_pool[poff], parents, nparents * 20u);
        ctx->parent_count += nparents;
    }

    int32_t new_idx = (int32_t)ctx->node_count++;
    cwt_ab_node_t *n = &ctx->nodes[new_idx];
    memcpy(n->oid, oid, 20u);
    n->ts = ts;
    n->parent_off = poff;
    n->nparents = (uint16_t)nparents;
    n->flags = add_flags;
    n->in_heap = 1u;

    ab_ht_insert(ctx, oid, new_idx);
    ab_heap_push(ctx, (uint16_t)new_idx);
    if ((add_flags & CWT_AB_COMMON) == 0) {
        ctx->non_common_in_heap++;
    }
    return new_idx;
}

static bool compute_ahead_behind(int common_fd, cwt_common_entry_t *ce, const char *head_sha_hex,
                                 const char *up_sha_hex, uint32_t *ahead_out,
                                 uint32_t *behind_out) {
    uint8_t head_oid[20];
    uint8_t up_oid[20];
    if (!hex_to_oid20(head_sha_hex, head_oid) || !hex_to_oid20(up_sha_hex, up_oid)) {
        return false;
    }
    if (memcmp(head_oid, up_oid, 20u) == 0) {
        *ahead_out = 0;
        *behind_out = 0;
        return true;
    }

    cwt_ab_ctx_t *ctx = (cwt_ab_ctx_t *)calloc(1, sizeof(cwt_ab_ctx_t));
    if (ctx == nullptr) return false;
    for (size_t i = 0; i < CWT_AB_HT_CAP; ++i) {
        ctx->ht[i] = -1;
    }

    (void)ab_touch_node(ctx, common_fd, ce, head_oid, CWT_AB_LOCAL, true);
    if (!ctx->cap_exceeded) {
        (void)ab_touch_node(ctx, common_fd, ce, up_oid, CWT_AB_REMOTE, true);
    }

    while (ctx->heap_len > 0 && ctx->non_common_in_heap > 0 && !ctx->cap_exceeded) {
        uint16_t idx = ab_heap_pop(ctx);
        cwt_ab_node_t *n = &ctx->nodes[idx];
        n->in_heap = 0;
        uint8_t f = n->flags;
        if ((f & CWT_AB_COMMON) == 0) {
            ctx->non_common_in_heap--;
        }
        uint8_t prop = (f & CWT_AB_COMMON) ? CWT_AB_COMMON : f;
        uint32_t poff = n->parent_off;
        uint16_t np = n->nparents;
        for (uint16_t pi = 0; pi < np && !ctx->cap_exceeded; ++pi) {
            uint8_t poid[20];
            memcpy(poid, ctx->parent_pool[poff + pi], 20u);
            (void)ab_touch_node(ctx, common_fd, ce, poid, prop, true);
        }
    }

    // Drain any remaining COMMON nodes into already-visited nodes (handles clock skew)
    while (ctx->heap_len > 0 && !ctx->cap_exceeded) {
        uint16_t idx = ab_heap_pop(ctx);
        cwt_ab_node_t *n = &ctx->nodes[idx];
        n->in_heap = 0;
        if ((n->flags & CWT_AB_COMMON) == 0) continue;
        uint32_t poff = n->parent_off;
        uint16_t np = n->nparents;
        for (uint16_t pi = 0; pi < np; ++pi) {
            uint8_t poid[20];
            memcpy(poid, ctx->parent_pool[poff + pi], 20u);
            (void)ab_touch_node(ctx, common_fd, ce, poid, CWT_AB_COMMON, false);
        }
    }

    bool ok = !ctx->cap_exceeded;
    if (ok) {
        uint32_t ahead = 0;
        uint32_t behind = 0;
        for (size_t i = 0; i < ctx->node_count; ++i) {
            uint8_t f = ctx->nodes[i].flags;
            if ((f & CWT_AB_COMMON) != 0) continue;
            if ((f & CWT_AB_LOCAL) != 0) {
                ahead++;
            } else if ((f & CWT_AB_REMOTE) != 0) {
                behind++;
            }
        }
        *ahead_out = ahead;
        *behind_out = behind;
    }

    free(ctx->parent_pool);
    free(ctx);
    return ok;
}

// ---------------------------------------------------------------------------
// Submodule Gitlink (0160000) HEAD-Drift Detection
// ---------------------------------------------------------------------------

static bool check_gitlink_drift(int wt_fd, const char *sub_path, const uint8_t expected_oid[20]) {
    int sub_fd = openat(wt_fd, sub_path, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (sub_fd < 0) {
        return false;
    }

    int dotgit_fd = openat(sub_fd, ".git", O_RDONLY | O_NONBLOCK | O_CLOEXEC);
    if (dotgit_fd < 0) {
        close(sub_fd);
        return false; // Uninitialized empty submodule directory -> clean
    }

    struct stat st;
    if (fstat(dotgit_fd, &st) != 0) {
        close(dotgit_fd);
        close(sub_fd);
        return false;
    }

    int sub_git_fd = -1;
    int sub_common_fd = -1;
    bool close_common = false;

    if (S_ISDIR(st.st_mode)) {
        sub_git_fd = dotgit_fd;
        sub_common_fd = dotgit_fd;
    } else if (S_ISREG(st.st_mode)) {
        char buf[CWT_MAX_PATH];
        size_t blen = 0;
        while (blen + 1 < sizeof(buf)) {
            ssize_t n = read(dotgit_fd, buf + blen, sizeof(buf) - 1 - blen);
            if (n < 0) {
                if (errno == EINTR) continue;
                blen = 0;
                break;
            }
            if (n == 0) break;
            blen += (size_t)n;
        }
        close(dotgit_fd);
        buf[blen] = '\0';
        blen = trim_trailing_ws(buf, blen);
        if (blen < 7u || memcmp(buf, "gitdir:", 7u) != 0) {
            close(sub_fd);
            return false;
        }
        const char *raw_dir = buf + 7;
        size_t raw_rem = blen - 7u;
        while (raw_rem > 0 && (*raw_dir == ' ' || *raw_dir == '\t')) {
            raw_dir++;
            raw_rem--;
        }
        if (raw_rem == 0 || has_ctl_or_nul(raw_dir, raw_rem)) {
            close(sub_fd);
            return false;
        }
        sub_git_fd = openat(sub_fd, raw_dir, O_RDONLY | O_DIRECTORY | O_NONBLOCK | O_CLOEXEC);
        if (sub_git_fd < 0) {
            close(sub_fd);
            return false;
        }
        if (!has_regular_file_at(sub_git_fd, "HEAD")) {
            close(sub_git_fd);
            close(sub_fd);
            return false;
        }
        char cbuf[CWT_MAX_PATH];
        size_t clen = 0;
        if (read_small_file_at(sub_git_fd, "commondir", cbuf, sizeof(cbuf), &clen, nullptr)) {
            clen = trim_trailing_ws(cbuf, clen);
            if (clen > 0 && !has_ctl_or_nul(cbuf, clen)) {
                int cfd = openat(sub_git_fd, cbuf, O_RDONLY | O_DIRECTORY | O_NONBLOCK | O_CLOEXEC);
                if (cfd >= 0) {
                    sub_common_fd = cfd;
                    close_common = true;
                }
            }
        }
        if (sub_common_fd < 0) {
            sub_common_fd = sub_git_fd;
        }
    } else {
        close(dotgit_fd);
        close(sub_fd);
        return false;
    }

    close(sub_fd);

    bool drifted = false;
    char head_buf[512];
    size_t head_len = 0;
    if (read_small_file_at(sub_git_fd, "HEAD", head_buf, sizeof(head_buf), &head_len, nullptr)) {
        head_len = trim_trailing_ws(head_buf, head_len);
        char sub_sha[CWT_MAX_SHA];
        sub_sha[0] = '\0';
        if (head_len > 4u && memcmp(head_buf, "ref:", 4u) == 0) {
            const char *ref_name = head_buf + 4;
            while (*ref_name == ' ' || *ref_name == '\t') ref_name++;
            (void)resolve_ref(sub_git_fd, sub_common_fd, nullptr, ref_name, sub_sha,
                              sizeof(sub_sha), nullptr, 0);
        } else if (is_hex_str(head_buf, head_len) && head_len < sizeof(sub_sha)) {
            memcpy(sub_sha, head_buf, head_len + 1);
        }
        uint8_t actual_oid[20];
        if (strlen(sub_sha) == 40u && hex_to_oid20(sub_sha, actual_oid)) {
            drifted = (memcmp(actual_oid, expected_oid, 20u) != 0);
        }
    }

    if (close_common) {
        close(sub_common_fd);
    }
    close(sub_git_fd);
    return drifted;
}

// ---------------------------------------------------------------------------
// Cache-Tree (TREE extension) Pruned HEAD-vs-Index Staged Diff
// ---------------------------------------------------------------------------

typedef struct {
    uint64_t hash;
    const char *dir_path;
    uint32_t dir_len;
    uint8_t oid[20];
    bool matched_in_head;
} cache_tree_slot_t;

typedef struct {
    cache_tree_slot_t *slots;
    size_t cap;
    size_t count;
    size_t matched_count;
} cache_tree_map_t;

static void cache_tree_map_destroy(cache_tree_map_t *m) {
    free(m->slots);
    m->slots = nullptr;
    m->cap = 0;
    m->count = 0;
    m->matched_count = 0;
}

static bool cache_tree_map_grow(cache_tree_map_t *m, size_t new_cap) {
    cache_tree_slot_t *ns = (cache_tree_slot_t *)calloc(new_cap, sizeof(cache_tree_slot_t));
    if (ns == nullptr) return false;
    size_t mask = new_cap - 1u;
    for (size_t i = 0; i < m->cap; ++i) {
        if (m->slots[i].dir_path == nullptr) continue;
        size_t pos = (size_t)m->slots[i].hash & mask;
        while (ns[pos].dir_path != nullptr) pos = (pos + 1u) & mask;
        ns[pos] = m->slots[i];
    }
    free(m->slots);
    m->slots = ns;
    m->cap = new_cap;
    return true;
}

static bool cache_tree_map_insert(cache_tree_map_t *m, ag_arena_t *arena, const char *dir_path,
                                  size_t dir_len, const uint8_t oid[20]) {
    if (dir_len == 0 || dir_len > UINT32_MAX) return true;
    if (m->cap == 0) {
        if (!cache_tree_map_grow(m, 64u)) return false;
    } else if ((m->count + 1u) * 2u >= m->cap) {
        if (!cache_tree_map_grow(m, m->cap * 2u)) return false;
    }
    const char *copy = ag_arena_strndup(arena, dir_path, dir_len);
    if (copy == nullptr) return false;
    uint64_t h = ag_hash_bytes(copy, dir_len);
    if (h == 0) h = 1u;
    size_t mask = m->cap - 1u;
    size_t pos = (size_t)h & mask;
    for (;;) {
        cache_tree_slot_t *s = &m->slots[pos];
        if (s->dir_path == nullptr) {
            s->hash = h;
            s->dir_path = copy;
            s->dir_len = (uint32_t)dir_len;
            memcpy(s->oid, oid, 20u);
            s->matched_in_head = false;
            m->count++;
            return true;
        }
        if (s->hash == h && s->dir_len == (uint32_t)dir_len &&
            memcmp(s->dir_path, copy, dir_len) == 0) {
            return true;
        }
        pos = (pos + 1u) & mask;
    }
}

static cache_tree_slot_t *cache_tree_map_find(cache_tree_map_t *m, const char *dir_path,
                                              size_t dir_len) {
    if (m == nullptr || m->slots == nullptr || dir_len == 0 || dir_len > UINT32_MAX) return nullptr;
    uint64_t h = ag_hash_bytes(dir_path, dir_len);
    if (h == 0) h = 1u;
    size_t mask = m->cap - 1u;
    size_t pos = (size_t)h & mask;
    for (;;) {
        cache_tree_slot_t *s = &m->slots[pos];
        if (s->dir_path == nullptr) return nullptr;
        if (s->hash == h && s->dir_len == (uint32_t)dir_len &&
            memcmp(s->dir_path, dir_path, dir_len) == 0) {
            return s;
        }
        pos = (pos + 1u) & mask;
    }
}

static bool parse_cache_tree_rec(const uint8_t **pp, const uint8_t *end, size_t oid_len,
                                 const char *prefix, size_t prefix_len, ag_arena_t *arena,
                                 cache_tree_map_t *ctm, int depth) {
    if (depth > 64 || *pp >= end) return false;
    const uint8_t *p = *pp;
    const uint8_t *nul = (const uint8_t *)memchr(p, '\0', (size_t)(end - p));
    if (nul == nullptr) return false;
    const char *comp = (const char *)p;
    size_t clen = (size_t)(nul - p);
    p = nul + 1u;

    const uint8_t *sp = (const uint8_t *)memchr(p, ' ', (size_t)(end - p));
    if (sp == nullptr || sp == p) return false;
    bool neg_entries = (p[0] == '-');
    const uint8_t *ep = neg_entries ? (p + 1u) : p;
    if (ep == sp) return false;
    for (const uint8_t *q = ep; q < sp; ++q) {
        if (*q < '0' || *q > '9') return false;
    }
    p = sp + 1u;

    const uint8_t *nl = (const uint8_t *)memchr(p, '\n', (size_t)(end - p));
    if (nl == nullptr || nl == p) return false;
    uint64_t subtrees = 0;
    for (const uint8_t *q = p; q < nl; ++q) {
        if (*q < '0' || *q > '9') return false;
        subtrees = subtrees * 10u + (uint64_t)(*q - '0');
        if (subtrees > 1000000u) return false;
    }
    p = nl + 1u;

    char full_path[CWT_MAX_PATH];
    size_t full_len = 0;
    if (prefix_len > 0 && clen > 0) {
        if (prefix_len + 1u + clen >= sizeof(full_path)) return false;
        memcpy(full_path, prefix, prefix_len);
        full_path[prefix_len] = '/';
        memcpy(full_path + prefix_len + 1u, comp, clen + 1u);
        full_len = prefix_len + 1u + clen;
    } else if (clen > 0) {
        if (clen >= sizeof(full_path)) return false;
        memcpy(full_path, comp, clen + 1u);
        full_len = clen;
    } else {
        full_path[0] = '\0';
        full_len = 0;
    }

    if (!neg_entries) {
        if ((size_t)(end - p) < oid_len) return false;
        if (oid_len == 20u && full_len > 0) {
            if (!cache_tree_map_insert(ctm, arena, full_path, full_len, p)) {
                return false;
            }
        }
        p += oid_len;
    }

    *pp = p;
    for (uint64_t si = 0; si < subtrees; ++si) {
        if (!parse_cache_tree_rec(pp, end, oid_len, full_path, full_len, arena, ctm, depth + 1)) {
            return false;
        }
    }
    return true;
}

// Parse TREE cache-tree extension after index entries.
// Returns 1 if root tree is valid (writes root_oid), -1 if root is invalidated, 0 if absent.
// Also optionally outputs the raw TREE extension payload [ext_out, ext_end_out) for subtree pruning.
static int parse_index_tree_ext(const uint8_t *data, size_t pos, size_t data_end, size_t oid_len,
                                uint8_t root_oid_out[32], const uint8_t **ext_out,
                                const uint8_t **ext_end_out) {
    if (ext_out != nullptr) *ext_out = nullptr;
    if (ext_end_out != nullptr) *ext_end_out = nullptr;
    while (pos + 8u <= data_end) {
        const uint8_t *sig = data + pos;
        uint32_t ext_sz = read_be32(data + pos + 4u);
        pos += 8u;
        if (ext_sz > data_end - pos) break;
        if (memcmp(sig, "TREE", 4u) == 0) {
            const uint8_t *ext = data + pos;
            const uint8_t *ext_end = ext + ext_sz;
            if (ext_out != nullptr) *ext_out = ext;
            if (ext_end_out != nullptr) *ext_end_out = ext_end;
            // Root cache-tree entry has empty path ""\0 followed by "<entry_count> <subtrees>\n"
            if (ext < ext_end && ext[0] == '\0') {
                const uint8_t *p = ext + 1u;
                const uint8_t *nl = (const uint8_t *)memchr(p, '\n', (size_t)(ext_end - p));
                if (nl == nullptr) return 0;
                if (p < nl && *p == '-') {
                    return -1; // Root cache-tree invalidated (e.g. git add / git rm)
                }
                if ((size_t)(ext_end - (nl + 1u)) >= oid_len) {
                    memcpy(root_oid_out, nl + 1u, oid_len);
                    return 1;
                }
            }
            return 0;
        }
        pos += ext_sz;
    }
    return 0;
}

typedef struct {
    uint64_t hash;
    const char *path;
    uint32_t path_len;
    uint32_t mode;
    uint8_t oid[20];
    bool seen_in_index;
} head_blob_slot_t;

typedef struct {
    head_blob_slot_t *slots;
    size_t cap;
    size_t count;
} head_blob_map_t;

static void head_blob_map_destroy(head_blob_map_t *m) {
    free(m->slots);
    m->slots = nullptr;
    m->cap = 0;
    m->count = 0;
}

static bool head_blob_map_grow(head_blob_map_t *m, size_t new_cap) {
    head_blob_slot_t *ns = (head_blob_slot_t *)calloc(new_cap, sizeof(head_blob_slot_t));
    if (ns == nullptr) return false;
    size_t mask = new_cap - 1u;
    for (size_t i = 0; i < m->cap; ++i) {
        if (m->slots[i].path == nullptr) continue;
        size_t pos = (size_t)m->slots[i].hash & mask;
        while (ns[pos].path != nullptr) pos = (pos + 1u) & mask;
        ns[pos] = m->slots[i];
    }
    free(m->slots);
    m->slots = ns;
    m->cap = new_cap;
    return true;
}

static bool head_blob_map_insert(head_blob_map_t *m, ag_arena_t *arena, const char *path,
                                 size_t len, uint32_t mode, const uint8_t oid[20]) {
    if (len == 0 || len > UINT32_MAX) return true;
    if (m->cap == 0) {
        if (!head_blob_map_grow(m, 128u)) return false;
    } else if ((m->count + 1u) * 2u >= m->cap) {
        if (!head_blob_map_grow(m, m->cap * 2u)) return false;
    }
    const char *copy = ag_arena_strndup(arena, path, len);
    if (copy == nullptr) return false;
    uint64_t h = ag_hash_bytes(copy, len);
    if (h == 0) h = 1u;
    size_t mask = m->cap - 1u;
    size_t pos = (size_t)h & mask;
    for (;;) {
        head_blob_slot_t *s = &m->slots[pos];
        if (s->path == nullptr) {
            s->hash = h;
            s->path = copy;
            s->path_len = (uint32_t)len;
            s->mode = mode;
            memcpy(s->oid, oid, 20u);
            s->seen_in_index = false;
            m->count++;
            return true;
        }
        if (s->hash == h && s->path_len == (uint32_t)len && memcmp(s->path, copy, len) == 0) {
            return true;
        }
        pos = (pos + 1u) & mask;
    }
}

static head_blob_slot_t *head_blob_map_find(head_blob_map_t *m, const char *path, size_t len) {
    if (m == nullptr || m->slots == nullptr || len == 0 || len > UINT32_MAX) return nullptr;
    uint64_t h = ag_hash_bytes(path, len);
    if (h == 0) h = 1u;
    size_t mask = m->cap - 1u;
    size_t pos = (size_t)h & mask;
    for (;;) {
        head_blob_slot_t *s = &m->slots[pos];
        if (s->path == nullptr) return nullptr;
        if (s->hash == h && s->path_len == (uint32_t)len && memcmp(s->path, path, len) == 0) {
            return s;
        }
        pos = (pos + 1u) & mask;
    }
}

constexpr size_t CWT_TREE_SEEN_SLOTS = 4096u;
constexpr size_t CWT_TREE_MAX_DUP_VISITS = 64u;
constexpr size_t CWT_TREE_MAX_READS = 65536u;

typedef struct {
    size_t tree_budget;
    size_t blob_budget;
    size_t dup_tree_visits;
    uint64_t seen_oids[CWT_TREE_SEEN_SLOTS];
} head_tree_walk_ctx_t;

static void head_tree_walk_ctx_init(head_tree_walk_ctx_t *wctx, size_t num_entries) {
    memset(wctx, 0, sizeof(*wctx));
    wctx->tree_budget = CWT_TREE_MAX_READS;
    wctx->blob_budget = num_entries * 4u;
    if (wctx->blob_budget < 250000u) {
        wctx->blob_budget = 250000u;
    }
}

static bool head_tree_walk_record_tree(head_tree_walk_ctx_t *wctx, const uint8_t tree_oid[20]) {
    if (wctx->tree_budget == 0) {
        return false;
    }
    wctx->tree_budget--;
    uint64_t h = ag_hash_bytes((const char *)tree_oid, 20u);
    if (h == 0) h = 1u;
    size_t mask = CWT_TREE_SEEN_SLOTS - 1u;
    size_t pos = (size_t)h & mask;
    for (size_t probe = 0; probe < 16u; ++probe) {
        size_t idx = (pos + probe) & mask;
        if (wctx->seen_oids[idx] == h) {
            wctx->dup_tree_visits++;
            return wctx->dup_tree_visits <= CWT_TREE_MAX_DUP_VISITS;
        }
        if (wctx->seen_oids[idx] == 0) {
            wctx->seen_oids[idx] = h;
            return true;
        }
    }
    // Table probe saturated: overwrite slot to keep bounded O(1) memory
    wctx->seen_oids[pos] = h;
    return true;
}

static bool collect_head_blobs_pruned(int common_fd, cwt_common_entry_t *ce,
                                      const uint8_t tree_oid[20], const char *prefix,
                                      size_t prefix_len, cache_tree_map_t *ctm,
                                      head_blob_map_t *hmap, ag_arena_t *arena, int depth,
                                      head_tree_walk_ctx_t *wctx) {
    if (depth > 64 || wctx == nullptr || !head_tree_walk_record_tree(wctx, tree_oid)) {
        return false;
    }
    uint8_t *tbuf = nullptr;
    size_t tlen = 0;
    int obj_type = 0;
    if (!read_git_object(common_fd, ce, tree_oid, &tbuf, &tlen, &obj_type, 0, 0)) {
        return false;
    }
    if (obj_type != 2) {
        free(tbuf);
        return false;
    }

    char child_path[CWT_MAX_PATH];
    size_t pos = 0;
    bool ok = true;
    while (pos < tlen) {
        if (wctx->blob_budget == 0) {
            ok = false;
            break;
        }
        wctx->blob_budget--;
        uint32_t mode = 0;
        size_t mode_digits = 0;
        while (pos < tlen && tbuf[pos] != ' ') {
            uint8_t d = tbuf[pos++];
            if (d < '0' || d > '7' || mode_digits >= 7u) {
                ok = false;
                break;
            }
            mode = (mode << 3) | (uint32_t)(d - '0');
            mode_digits++;
        }
        if (!ok || mode_digits == 0 || pos >= tlen || tbuf[pos] != ' ') {
            ok = false;
            break;
        }
        pos++;
        const uint8_t *nul = (const uint8_t *)memchr(tbuf + pos, '\0', tlen - pos);
        if (nul == nullptr) {
            ok = false;
            break;
        }
        const char *name = (const char *)(tbuf + pos);
        size_t nlen = (size_t)(nul - (tbuf + pos));
        pos = (size_t)(nul - tbuf) + 1u;
        if (pos + 20u > tlen) {
            ok = false;
            break;
        }
        const uint8_t *eoid = tbuf + pos;
        pos += 20u;

        size_t clen = 0;
        if (prefix_len > 0) {
            if (prefix_len + 1u + nlen >= sizeof(child_path)) continue;
            memcpy(child_path, prefix, prefix_len);
            child_path[prefix_len] = '/';
            memcpy(child_path + prefix_len + 1u, name, nlen + 1u);
            clen = prefix_len + 1u + nlen;
        } else {
            if (nlen >= sizeof(child_path)) continue;
            memcpy(child_path, name, nlen + 1u);
            clen = nlen;
        }

        if (mode == 0040000u) {
            cache_tree_slot_t *ct = cache_tree_map_find(ctm, child_path, clen);
            if (ct != nullptr && memcmp(ct->oid, eoid, 20u) == 0) {
                // O(1) subtree skip: entire subtree matches HEAD!
                if (!ct->matched_in_head) {
                    ct->matched_in_head = true;
                    ctm->matched_count++;
                }
                continue;
            }
            if (!collect_head_blobs_pruned(common_fd, ce, eoid, child_path, clen, ctm, hmap, arena,
                                           depth + 1, wctx)) {
                ok = false;
                break;
            }
        } else {
            if (!head_blob_map_insert(hmap, arena, child_path, clen, mode, eoid)) {
                ok = false;
                break;
            }
        }
    }

    free(tbuf);
    return ok;
}

// Lightweight parser for <common_dir>/config: checks core.filemode & branch.<name>.remote/merge
static void read_repo_config_hints(int common_fd, cwt_common_entry_t *ce, const char *branch,
                                   bool *filemode_out, char *upstream_ref_out,
                                   size_t upstream_ref_cap) {
    *filemode_out = true;
    if (upstream_ref_out != nullptr && upstream_ref_cap > 0) {
        upstream_ref_out[0] = '\0';
    }

    char stack_cfg[32768];
    const char *cfg_buf = nullptr;
    size_t clen = 0;
    if (ce != nullptr) {
        *filemode_out = ce->core_filemode;
        if (upstream_ref_out == nullptr || upstream_ref_cap == 0 || branch == nullptr ||
            branch[0] == '\0' || ce->config_buf == nullptr || ce->config_len == 0) {
            return;
        }
        cfg_buf = ce->config_buf;
        clen = ce->config_len;
    } else {
        if (!read_small_file_at(common_fd, "config", stack_cfg, sizeof(stack_cfg), &clen,
                                nullptr)) {
            return;
        }
        cfg_buf = stack_cfg;
    }

    char remote_name[128] = {};
    char merge_ref[CWT_MAX_BRANCH + 32] = {};
    bool in_core = false;
    bool in_branch = false;
    size_t blen = (branch != nullptr) ? strlen(branch) : 0;

    const char *p = cfg_buf;
    const char *end = cfg_buf + clen;
    while (p < end) {
        const char *nl = (const char *)memchr(p, '\n', (size_t)(end - p));
        const char *le = nl != nullptr ? nl : end;
        while (p < le && (*p == ' ' || *p == '\t')) p++;
        while (le > p && (le[-1] == '\r' || le[-1] == ' ' || le[-1] == '\t')) le--;
        size_t len = (size_t)(le - p);
        if (len > 0 && p[0] == '[') {
            in_core = (ce == nullptr) && (len == 6u && memcmp(p, "[core]", 6u) == 0);
            in_branch = false;
            if (blen > 0 && len > 10u && memcmp(p, "[branch \"", 9u) == 0 && p[len - 1u] == ']' &&
                p[len - 2u] == '"') {
                size_t sec_blen = len - 11u;
                if (sec_blen == blen && memcmp(p + 9u, branch, blen) == 0) {
                    in_branch = true;
                }
            }
        } else if (len > 0 && (in_core || in_branch) && p[0] != '#' && p[0] != ';') {
            const char *eq = (const char *)memchr(p, '=', len);
            if (eq != nullptr) {
                const char *ke = eq;
                while (ke > p && (ke[-1] == ' ' || ke[-1] == '\t')) ke--;
                size_t klen = (size_t)(ke - p);
                const char *vs = eq + 1;
                while (vs < le && (*vs == ' ' || *vs == '\t')) vs++;
                size_t vlen = (size_t)(le - vs);
                if (in_core && klen == 8u && memcmp(p, "filemode", 8u) == 0) {
                    if (vlen == 5u && memcmp(vs, "false", 5u) == 0) {
                        *filemode_out = false;
                    } else if (vlen == 4u && memcmp(vs, "true", 4u) == 0) {
                        *filemode_out = true;
                    }
                } else if (in_branch && klen == 6u && memcmp(p, "remote", 6u) == 0 &&
                           vlen < sizeof(remote_name) && memchr(vs, '\0', vlen) == nullptr) {
                    memcpy(remote_name, vs, vlen);
                    remote_name[vlen] = '\0';
                } else if (in_branch && klen == 5u && memcmp(p, "merge", 5u) == 0 &&
                           vlen < sizeof(merge_ref) && memchr(vs, '\0', vlen) == nullptr) {
                    memcpy(merge_ref, vs, vlen);
                    merge_ref[vlen] = '\0';
                }
            }
        }
        p = nl != nullptr ? (nl + 1) : end;
    }

    if (upstream_ref_out != nullptr && upstream_ref_cap > 0 && remote_name[0] != '\0' &&
        merge_ref[0] != '\0') {
        const char *short_merge = merge_ref;
        if (strncmp(merge_ref, "refs/heads/", 11u) == 0) {
            short_merge = merge_ref + 11u;
        }
        if (strcmp(remote_name, ".") == 0) {
            snprintf(upstream_ref_out, upstream_ref_cap, "%s", merge_ref);
        } else {
            snprintf(upstream_ref_out, upstream_ref_cap, "refs/remotes/%s/%s", remote_name,
                     short_merge);
        }
    }
}

static inline bool is_racy_git_mtime(int64_t f_sec, uint32_t f_nsec, uint32_t idx_entry_nsec,
                                     int64_t idx_mt_sec, uint32_t idx_mt_nsec) {
    if (f_sec > idx_mt_sec) return true;
    if (f_sec < idx_mt_sec) return false;
    return (idx_entry_nsec == 0 || idx_mt_nsec == 0 || f_nsec >= idx_mt_nsec);
}

// Check if the next v2/v3 index entry shares the exact same parent directory prefix.
[[maybe_unused]] static inline bool peek_next_v23_same_dir(const uint8_t *data, size_t next_pos,
                                                           size_t data_end, uint32_t version,
                                                           size_t oid_len, const char *dir_path,
                                                           size_t dlen) {
    size_t fh = 40u + oid_len + 2u;
    if (next_pos + fh >= data_end) return false;
    uint16_t nflags = read_be16(data + next_pos + 40u + oid_len);
    size_t nstart = next_pos + fh;
    if (version >= 3 && (nflags & 0x4000u) != 0) {
        if (nstart + 2u >= data_end) return false;
        nstart += 2u;
    }
    if (dlen == 0) {
        // Root directory: next entry is in root iff it contains no '/' before NUL
        uint16_t nlf = nflags & 0x0fffu;
        size_t max_scan = (nlf < 0x0fffu) ? (size_t)nlf : (data_end - nstart);
        if (nstart + max_scan > data_end) return false;
        const char *np = (const char *)(data + nstart);
        for (size_t k = 0; k < max_scan && np[k] != '\0'; ++k) {
            if (np[k] == '/') return false;
        }
        return true;
    }
    if (nstart + dlen + 1u >= data_end) return false;
    if (memcmp(data + nstart, dir_path, dlen) != 0 || data[nstart + dlen] != '/') {
        return false;
    }
    // Ensure there is no deeper subdirectory slash after dir_path/
    uint16_t nlf = nflags & 0x0fffu;
    size_t max_scan = (nlf < 0x0fffu) ? (size_t)nlf : (data_end - nstart);
    if (nstart + max_scan > data_end) return false;
    const char *np = (const char *)(data + nstart);
    for (size_t k = dlen + 1u; k < max_scan && np[k] != '\0'; ++k) {
        if (np[k] == '/') return false;
    }
    return true;
}

static inline void verify_entry_stat_values(int wt_fd, const char *entry_path, uint32_t obj_type,
                                            uint32_t mode, uint32_t file_size, uint32_t mtime_sec,
                                            uint32_t mtime_nsec, const uint8_t *entry_oid,
                                            size_t oid_len, bool check_filemode, int64_t idx_mt,
                                            uint32_t idx_mt_nsec, int64_t f_sec, uint32_t f_nsec,
                                            uint64_t f_size, bool f_is_reg, bool f_is_lnk,
                                            bool f_exec, uint64_t *modified_io,
                                            int64_t *max_mtime_io, int64_t *dirty_mtime_io) {
    if (f_sec > *max_mtime_io) {
        *max_mtime_io = f_sec;
    }
    bool is_mod = false;
    if (obj_type == 0100000u) {
        if (!f_is_reg) {
            is_mod = true;
        } else if (check_filemode && (((mode & 0100u) != 0) != f_exec)) {
            is_mod = true;
        }
    } else if (obj_type == 0120000u) {
        if (!f_is_lnk) {
            is_mod = true;
        }
    }
    if (!is_mod && (uint32_t)f_size != file_size) {
        is_mod = true;
    }
    if (!is_mod) {
        bool need_content_check = false;
        if (mtime_sec != 0) {
            if ((uint32_t)f_sec != mtime_sec || (mtime_nsec != 0 && f_nsec != mtime_nsec)) {
                need_content_check = true;
            } else if (f_size <= 4u * 1024u * 1024u &&
                       is_racy_git_mtime(f_sec, f_nsec, mtime_nsec, idx_mt, idx_mt_nsec)) {
                need_content_check = true;
            }
        }
        if (need_content_check) {
            if (oid_len == 20u) {
                if (!verify_worktree_blob_sha1(wt_fd, entry_path, obj_type == 0120000u, f_size,
                                               entry_oid)) {
                    is_mod = true;
                }
            } else {
                is_mod = true;
            }
        }
    }
    if (is_mod) {
        (*modified_io)++;
        if (dirty_mtime_io != nullptr && f_sec > *dirty_mtime_io) {
            *dirty_mtime_io = f_sec;
        }
    }
}

// ---------------------------------------------------------------------------
// Intra-Worktree Parallel Directory Stat Engine (used when spare cores exist,
// e.g. scanning 1 large worktree with thousands of files across P-cores!)
// ---------------------------------------------------------------------------

typedef struct {
    const char *path;
    const char *base_name;
    const uint8_t *oid;
    uint32_t path_len;
    uint32_t base_len;
    uint32_t mode;
    uint32_t file_size;
    uint32_t mtime_sec;
    uint32_t mtime_nsec;
    int32_t next_in_dir; // linked list of entries in the same directory (-1 = end)
} idx_par_entry_t;

typedef struct {
    const char *dir_path;
    uint32_t dir_len;
    uint64_t dir_hash;
    int32_t head_entry;
    uint32_t entry_count;
#if defined(__APPLE__)
    // Optional output filled by the owning worker thread when check_untracked is true
    bulk_file_t *out_files;
    char *out_names;
    uint32_t out_file_count;
    bool out_has_gitignore;
    bool out_has_dot_git;
    bool out_load_failed;
    bool out_populated;
#endif
} idx_par_dir_t;

typedef struct {
    alignas(AG_CACHE_LINE) uint64_t modified_count;
    uint64_t deleted_count;
    int64_t max_mtime;
    int64_t dirty_mtime;
} idx_par_res_t;

typedef struct {
    alignas(AG_CACHE_LINE) _Atomic size_t next_dir;
    alignas(AG_CACHE_LINE) int wt_fd;
    size_t oid_len;
    bool check_filemode;
    bool save_for_untracked;
    int64_t idx_mt;
    uint32_t idx_mt_nsec;
    const idx_par_entry_t *entries;
    idx_par_dir_t *dirs;
    size_t dir_count;
    idx_par_res_t *results;
    uint8_t *io_bufs; // nworkers * CWT_WALK_IO_BUF_SZ (nullable)
    _Atomic int next_tid;
} idx_par_pool_t;

static void *intra_stat_worker_fn(void *arg) {
#if defined(__APPLE__)
    (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif
    idx_par_pool_t *pool = (idx_par_pool_t *)arg;
    int tid = atomic_fetch_add_explicit(&pool->next_tid, 1, memory_order_relaxed);
    uint64_t local_mod = 0;
    uint64_t local_del = 0;
    int64_t local_max_mt = 0;
    int64_t local_dirty_mt = 0;

#if defined(__APPLE__)
    uint8_t *io_buf = (pool->io_bufs != nullptr)
                          ? (pool->io_bufs + (size_t)tid * CWT_WALK_IO_BUF_SZ)
                          : nullptr;
    bool free_io_buf = false;
    if (io_buf == nullptr) {
        io_buf = (uint8_t *)malloc(CWT_WALK_IO_BUF_SZ);
        free_io_buf = true;
    }
    bulk_single_t bs;
    bulk_single_init(&bs, io_buf);
#endif

    for (;;) {
        size_t di = atomic_fetch_add_explicit(&pool->next_dir, 1, memory_order_relaxed);
        if (di >= pool->dir_count) break;
        idx_par_dir_t *dg = &pool->dirs[di];

#if defined(__APPLE__)
        bool use_bulk = (io_buf != nullptr) && (dg->entry_count >= 2u || pool->save_for_untracked);
        bool bulk_loaded = false;
        if (use_bulk) {
            bulk_loaded = bulk_single_load(&bs, pool->wt_fd, dg->dir_path, dg->dir_len,
                                           pool->check_filemode);
        }
#endif

        for (int32_t ei = dg->head_entry; ei >= 0; ei = pool->entries[ei].next_in_dir) {
            const idx_par_entry_t *e = &pool->entries[ei];
            uint32_t obj_type = e->mode & 0170000u;
            bool got_stat = false;
            int64_t f_sec = 0;
            uint32_t f_nsec = 0;
            uint64_t f_size = 0;
            bool f_is_reg = false;
            bool f_is_lnk = false;
            bool f_exec = false;

#if defined(__APPLE__)
            if (bulk_loaded) {
                const bulk_file_t *bf = bulk_single_find(&bs, e->base_name, e->base_len);
                if (bf != nullptr && bf->valid_stat) {
                    got_stat = true;
                    f_sec = bf->mtime_sec;
                    f_nsec = bf->mtime_nsec;
                    f_size = bf->data_len;
                    f_is_reg = (bf->obj_type == 1);
                    f_is_lnk = (bf->obj_type == 2);
                    f_exec = (bf->accessmask & 0100u) != 0;
                }
            }
#endif
            if (!got_stat) {
                struct stat fst;
                if (fstatat(pool->wt_fd, e->path, &fst, AT_SYMLINK_NOFOLLOW) != 0) {
                    if (errno == ENOENT || errno == ENOTDIR) local_del++;
                    continue;
                }
                f_sec = stat_mtime_sec(&fst);
                f_nsec = stat_mtime_nsec(&fst);
                f_size = (uint64_t)fst.st_size;
                f_is_reg = S_ISREG(fst.st_mode);
                f_is_lnk = S_ISLNK(fst.st_mode);
                f_exec = (fst.st_mode & 0100u) != 0;
            }

            verify_entry_stat_values(pool->wt_fd, e->path, obj_type, e->mode, e->file_size,
                                     e->mtime_sec, e->mtime_nsec, e->oid, pool->oid_len,
                                     pool->check_filemode, pool->idx_mt, pool->idx_mt_nsec, f_sec,
                                     f_nsec, f_size, f_is_reg, f_is_lnk, f_exec, &local_mod,
                                     &local_max_mt, &local_dirty_mt);
        }

#if defined(__APPLE__)
        if (pool->save_for_untracked && use_bulk) {
            dg->out_load_failed = !bulk_loaded;
            dg->out_has_gitignore = bs.has_gitignore;
            dg->out_has_dot_git = bs.has_dot_git;
            dg->out_populated = true;
            if (bulk_loaded && bs.file_count > 0) {
                size_t total_name_bytes = 0;
                for (uint32_t fi = 0; fi < bs.file_count; ++fi) {
                    total_name_bytes += (size_t)bs.files[fi].name_len + 1u;
                }
                bulk_file_t *fcopy =
                    (bulk_file_t *)malloc((size_t)bs.file_count * sizeof(bulk_file_t));
                char *ncopy = (char *)malloc(total_name_bytes > 0 ? total_name_bytes : 1u);
                if (fcopy != nullptr && ncopy != nullptr) {
                    size_t noff = 0;
                    for (uint32_t fi = 0; fi < bs.file_count; ++fi) {
                        fcopy[fi] = bs.files[fi];
                        memcpy(ncopy + noff, bs.files[fi].name, bs.files[fi].name_len);
                        ncopy[noff + bs.files[fi].name_len] = '\0';
                        fcopy[fi].name = ncopy + noff;
                        noff += (size_t)bs.files[fi].name_len + 1u;
                    }
                    dg->out_files = fcopy;
                    dg->out_names = ncopy;
                    dg->out_file_count = bs.file_count;
                } else {
                    free(fcopy);
                    free(ncopy);
                    dg->out_load_failed = true;
                }
            }
        }
#endif
    }

#if defined(__APPLE__)
    bulk_single_destroy(&bs);
    if (free_io_buf) free(io_buf);
#endif

    pool->results[tid].modified_count = local_mod;
    pool->results[tid].deleted_count = local_del;
    pool->results[tid].max_mtime = local_max_mt;
    pool->results[tid].dirty_mtime = local_dirty_mt;
    return nullptr;
}

static bool is_under_matched_cache_tree(cache_tree_map_t *ctm, const char *path, size_t plen,
                                        const char **skip_pfx_io, size_t *skip_len_io) {
    if (ctm->matched_count == 0) return false;
    if (*skip_len_io > 0 && plen > *skip_len_io && path[*skip_len_io] == '/' &&
        memcmp(path, *skip_pfx_io, *skip_len_io) == 0) {
        return true;
    }
    for (size_t k = 0; k < plen; ++k) {
        if (path[k] == '/') {
            cache_tree_slot_t *ct = cache_tree_map_find(ctm, path, k);
            if (ct != nullptr && ct->matched_in_head) {
                *skip_pfx_io = ct->dir_path;
                *skip_len_io = ct->dir_len;
                return true;
            }
        }
    }
    return false;
}

// --- Native Git Index v2 / v3 / v4 Parser & Stat Comparer ---
static bool scan_git_index(int wt_fd, int git_fd, int common_fd, cwt_common_entry_t *ce,
                           const cwt_config_t *cfg, size_t oid_len, bool check_filemode,
                           cwt_entry_t *out, int64_t *max_mtime, ag_arena_t *scratch,
                           int intra_threads) {
    int idx_fd = openat(git_fd, "index", O_RDONLY | O_NONBLOCK | O_CLOEXEC);
    if (idx_fd < 0) {
        // Fresh unborn repo has no index yet; still check untracked if requested.
        if (cfg->check_untracked) {
            tracked_set_t empty_set = {nullptr, 0, 0};
            ignore_list_t ignores = {nullptr, 0, 0};
            load_exclude_cached(common_fd, ce, scratch, &ignores);
            load_gitignore_file(wt_fd, ".gitignore", "", 0, scratch, &ignores);
            uint8_t *io_buf = (uint8_t *)ag_arena_alloc_aligned(scratch, CWT_WALK_IO_BUF_SZ, 16);
            walk_untracked(wt_fd, &empty_set, &ignores, scratch, io_buf,
#if defined(__APPLE__)
                           nullptr,
#endif
                           &out->untracked_count, &out->edit_mtime);
            if (out->edit_mtime > *max_mtime) {
                *max_mtime = out->edit_mtime;
            }
            ignore_list_destroy(&ignores);
        }
        return true;
    }

    struct stat idx_st;
    if (fstat(idx_fd, &idx_st) != 0 || !S_ISREG(idx_st.st_mode)) {
        close(idx_fd);
        return false;
    }
    int64_t idx_mt = stat_mtime_sec(&idx_st);
    uint32_t idx_mt_nsec = stat_mtime_nsec(&idx_st);
    if (idx_mt > *max_mtime) {
        *max_mtime = idx_mt;
    }

    size_t fsz = (size_t)idx_st.st_size;
    if (fsz < 12u + oid_len) {
        close(idx_fd);
        return false;
    }

    // Small index fast path (<= 64 KiB): read into reusable scratch arena (zero malloc/mmap!)
    void *mapped = nullptr;
    const uint8_t *data = nullptr;
    if (fsz <= 65536u) {
        uint8_t *arena_buf = (uint8_t *)ag_arena_alloc_aligned(scratch, fsz, 8);
        if (arena_buf == nullptr) {
            close(idx_fd);
            return false;
        }
        size_t total = 0;
        while (total < fsz) {
            ssize_t n = read(idx_fd, arena_buf + total, fsz - total);
            if (n < 0) {
                if (errno == EINTR) continue;
                close(idx_fd);
                return false;
            }
            if (n == 0) break;
            total += (size_t)n;
        }
        close(idx_fd);
        if (total < 12u + oid_len) {
            return false;
        }
        fsz = total;
        data = arena_buf;
    } else {
        mapped = mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, idx_fd, 0);
        close(idx_fd);
        if (mapped == MAP_FAILED) {
            return false;
        }
#if defined(MADV_SEQUENTIAL)
        (void)madvise(mapped, fsz, MADV_SEQUENTIAL);
#endif
        data = (const uint8_t *)mapped;
    }

    const size_t data_end = fsz - oid_len;

    if (memcmp(data, "DIRC", 4) != 0) {
        if (mapped != nullptr) munmap(mapped, fsz);
        return false;
    }

    uint32_t version = read_be32(data + 4);
    uint32_t num_entries = read_be32(data + 8);
    size_t min_entry_sz = 40u + oid_len + 2u + 2u;
    if (version < 2 || version > 4 ||
        (size_t)num_entries > (data_end - 12u) / min_entry_sz) {
        if (mapped != nullptr) munmap(mapped, fsz);
        return false;
    }

    tracked_set_t tracked = {nullptr, 0, 0};
    bool build_tracked = cfg->check_untracked;
    if (build_tracked) {
        if (!tracked_set_init(&tracked, scratch, (size_t)num_entries)) {
            build_tracked = false;
        }
    }

    uint8_t *io_buf = nullptr;
    if (num_entries >= 4u || cfg->check_untracked) {
        io_buf = (uint8_t *)ag_arena_alloc_aligned(scratch, CWT_WALK_IO_BUF_SZ, 16);
    }

#if defined(__APPLE__)
    bulk_cache_t bulk_cache;
    bool use_bulk_cache = false;
    bulk_single_t bulk_single;
    bool use_bulk_single = false;
#endif

    bool use_intra_par = (intra_threads > 1 && num_entries >= 256u);
    size_t pos = 12;
    char prev_path[CWT_MAX_PATH];
    prev_path[0] = '\0';
    size_t prev_len = 0;

    char last_conflict_path[CWT_MAX_PATH];
    last_conflict_path[0] = '\0';
    size_t last_conflict_len = 0;

    uint64_t stage0_non_ita = 0;
    bool parse_ok = true;

    idx_par_dir_t *par_dirs = nullptr;
    size_t par_dir_count = 0;

    if (use_intra_par) {
        // Pass 1: Fast in-memory parse of all entries + group by unique parent directory
        size_t par_entries_bytes = 0;
        idx_par_entry_t *par_entries = nullptr;
        if (!ckd_mul(&par_entries_bytes, (size_t)num_entries, sizeof(idx_par_entry_t))) {
            par_entries = (idx_par_entry_t *)ag_arena_alloc_aligned(scratch, par_entries_bytes,
                                                                    alignof(idx_par_entry_t));
        }
        if (par_entries == nullptr) {
            use_intra_par = false;
        } else {
            size_t par_entry_count = 0;
            size_t par_dir_cap = 64u;
            par_dirs = (idx_par_dir_t *)calloc(par_dir_cap, sizeof(idx_par_dir_t));
            size_t dmap_cap = 128u;
            int32_t *dmap = (int32_t *)malloc(dmap_cap * sizeof(int32_t));
            if (par_dirs == nullptr || dmap == nullptr) {
                free(par_dirs);
                free(dmap);
                par_dirs = nullptr;
                use_intra_par = false;
            } else {
                for (size_t k = 0; k < dmap_cap; ++k) dmap[k] = -1;
                int32_t last_dg_idx = -1;

                for (uint32_t i = 0; i < num_entries; ++i) {
                    size_t entry_start = pos;
                    size_t fixed_hdr = 40 + oid_len + 2;
                    if (pos + fixed_hdr > data_end) {
                        parse_ok = false;
                        break;
                    }
                    uint32_t mtime_sec = read_be32(data + pos + 8);
                    uint32_t mtime_nsec = read_be32(data + pos + 12);
                    uint32_t mode = read_be32(data + pos + 24);
                    uint32_t file_size = read_be32(data + pos + 36);
                    const uint8_t *entry_oid = data + pos + 40;
                    uint16_t flags = read_be16(data + pos + 40 + oid_len);
                    pos += fixed_hdr;

                    uint16_t ext_flags = 0;
                    if (version >= 3 && (flags & 0x4000u) != 0) {
                        if (pos + 2 > data_end) {
                            parse_ok = false;
                            break;
                        }
                        ext_flags = read_be16(data + pos);
                        pos += 2;
                    }

                    const char *entry_path = nullptr;
                    size_t entry_path_len = 0;
                    if (version == 4) {
                        uint64_t strip_len = 0;
                        if (!decode_git_ofs_varint(data, data_end, &pos, &strip_len) ||
                            strip_len > prev_len) {
                            parse_ok = false;
                            break;
                        }
                        const uint8_t *nul =
                            (const uint8_t *)memchr(data + pos, '\0', data_end - pos);
                        if (nul == nullptr) {
                            parse_ok = false;
                            break;
                        }
                        size_t suffix_len = (size_t)(nul - (data + pos));
                        size_t keep_len = prev_len - (size_t)strip_len;
                        size_t new_len = 0;
                        if (ckd_add(&new_len, keep_len, suffix_len) ||
                            new_len >= sizeof(prev_path)) {
                            parse_ok = false;
                            break;
                        }
                        if (suffix_len > 0) memcpy(prev_path + keep_len, data + pos, suffix_len);
                        prev_len = new_len;
                        prev_path[prev_len] = '\0';
                        pos = (size_t)(nul - data) + 1;
                        entry_path = ag_arena_strndup(scratch, prev_path, prev_len);
                        if (entry_path == nullptr) {
                            parse_ok = false;
                            break;
                        }
                        entry_path_len = prev_len;
                    } else {
                        uint16_t name_len_field = flags & 0x0fffu;
                        size_t name_start = pos;
                        if (name_len_field < 0x0fffu) {
                            entry_path_len = (size_t)name_len_field;
                            if (name_start + entry_path_len >= data_end ||
                                data[name_start + entry_path_len] != '\0') {
                                parse_ok = false;
                                break;
                            }
                        } else {
                            const uint8_t *nul = (const uint8_t *)memchr(
                                data + name_start, '\0', data_end - name_start);
                            if (nul == nullptr) {
                                parse_ok = false;
                                break;
                            }
                            entry_path_len = (size_t)(nul - (data + name_start));
                        }
                        entry_path = (const char *)(data + name_start);
                        size_t raw_entry_len = (name_start - entry_start) + entry_path_len;
                        size_t padded_len = (raw_entry_len + 8u) & ~(size_t)7u;
                        if (padded_len > data_end - entry_start) {
                            parse_ok = false;
                            break;
                        }
                        pos = entry_start + padded_len;
                    }

                    bool is_sparse_dir = ((mode & 0170000u) == 0040000u);
                    size_t safe_len = (is_sparse_dir && entry_path_len > 1u &&
                                       entry_path[entry_path_len - 1u] == '/')
                                          ? (entry_path_len - 1u)
                                          : entry_path_len;
                    if (!is_safe_rel_path(entry_path, safe_len)) {
                        parse_ok = false;
                        break;
                    }

                    if (build_tracked) {
                        tracked_set_insert(&tracked, entry_path, entry_path_len);
                    }

                    uint16_t stage = (flags >> 12) & 0x3u;
                    if (stage != 0) {
                        if (entry_path_len != last_conflict_len ||
                            memcmp(entry_path, last_conflict_path, entry_path_len) != 0) {
                            out->modified_count++;
                            if (entry_path_len < sizeof(last_conflict_path)) {
                                memcpy(last_conflict_path, entry_path, entry_path_len + 1);
                                last_conflict_len = entry_path_len;
                            }
                        }
                        continue;
                    }
                    if ((ext_flags & 0x2000u) != 0) {
                        out->modified_count++;
                        continue;
                    }
                    stage0_non_ita++;
                    if ((flags & 0x8000u) != 0 || (ext_flags & 0x4000u) != 0) continue;
                    if ((mode & 0170000u) == 0160000u) {
                        if (oid_len == 20u && check_gitlink_drift(wt_fd, entry_path, entry_oid)) {
                            out->modified_count++;
                        }
                        continue;
                    }
                    if (is_sparse_dir) continue;

                    size_t dlen = 0;
                    const char *base_name = entry_path;
                    size_t base_len = entry_path_len;
                    for (size_t k = entry_path_len; k > 0; --k) {
                        if (entry_path[k - 1] == '/') {
                            dlen = k - 1;
                            base_name = entry_path + k;
                            base_len = entry_path_len - k;
                            break;
                        }
                    }

                    int32_t dg_idx = -1;
                    if (last_dg_idx >= 0 && par_dirs[last_dg_idx].dir_len == dlen &&
                        (dlen == 0 || memcmp(par_dirs[last_dg_idx].dir_path, entry_path, dlen) == 0)) {
                        dg_idx = last_dg_idx;
                    } else {
                        uint64_t dh = ag_hash_bytes(entry_path, dlen);
                        if (dh == 0) dh = 1u;
                        size_t dmask = dmap_cap - 1u;
                        size_t dpos = (size_t)dh & dmask;
                        for (;;) {
                            int32_t cand = dmap[dpos];
                            if (cand < 0) break;
                            if (par_dirs[cand].dir_hash == dh && par_dirs[cand].dir_len == dlen &&
                                (dlen == 0 || memcmp(par_dirs[cand].dir_path, entry_path, dlen) == 0)) {
                                dg_idx = cand;
                                break;
                            }
                            dpos = (dpos + 1u) & dmask;
                        }
                        if (dg_idx < 0) {
                            if (par_dir_count == par_dir_cap) {
                                size_t ncap = par_dir_cap * 2u;
                                idx_par_dir_t *nd =
                                    (idx_par_dir_t *)realloc(par_dirs, ncap * sizeof(idx_par_dir_t));
                                if (nd == nullptr) {
                                    parse_ok = false;
                                    break;
                                }
                                par_dirs = nd;
                                par_dir_cap = ncap;
                            }
                            if ((par_dir_count + 1u) * 2u >= dmap_cap) {
                                size_t ncap = dmap_cap * 2u;
                                int32_t *nm = (int32_t *)malloc(ncap * sizeof(int32_t));
                                if (nm == nullptr) {
                                    parse_ok = false;
                                    break;
                                }
                                for (size_t k = 0; k < ncap; ++k) nm[k] = -1;
                                size_t nmask = ncap - 1u;
                                for (size_t k = 0; k < par_dir_count; ++k) {
                                    size_t p2 = (size_t)par_dirs[k].dir_hash & nmask;
                                    while (nm[p2] >= 0) p2 = (p2 + 1u) & nmask;
                                    nm[p2] = (int32_t)k;
                                }
                                free(dmap);
                                dmap = nm;
                                dmap_cap = ncap;
                                dmask = nmask;
                            }
                            dg_idx = (int32_t)par_dir_count++;
                            memset(&par_dirs[dg_idx], 0, sizeof(par_dirs[dg_idx]));
                            par_dirs[dg_idx].dir_path = entry_path;
                            par_dirs[dg_idx].dir_len = (uint32_t)dlen;
                            par_dirs[dg_idx].dir_hash = dh;
                            par_dirs[dg_idx].head_entry = -1;

                            size_t ipos = (size_t)dh & dmask;
                            while (dmap[ipos] >= 0) ipos = (ipos + 1u) & dmask;
                            dmap[ipos] = dg_idx;
                        }
                        last_dg_idx = dg_idx;
                    }

                    int32_t cur_ei = (int32_t)par_entry_count++;
                    par_entries[cur_ei] = (idx_par_entry_t){
                        .path = entry_path,
                        .base_name = base_name,
                        .oid = entry_oid,
                        .path_len = (uint32_t)entry_path_len,
                        .base_len = (uint32_t)base_len,
                        .mode = mode,
                        .file_size = file_size,
                        .mtime_sec = mtime_sec,
                        .mtime_nsec = mtime_nsec,
                        .next_in_dir = par_dirs[dg_idx].head_entry,
                    };
                    par_dirs[dg_idx].head_entry = cur_ei;
                    par_dirs[dg_idx].entry_count++;
                }

                free(dmap);

                // Pass 2: Execute directory bulk stats across intra_threads workers
                if (parse_ok && par_dir_count > 0) {
                    int nworkers = intra_threads;
                    if ((size_t)nworkers > par_dir_count) nworkers = (int)par_dir_count;
                    if (nworkers > 8) nworkers = 8;
                    if (nworkers < 1) nworkers = 1;

                    idx_par_res_t res_slots[8];
                    memset(res_slots, 0, sizeof(res_slots));
                    uint8_t *par_io_bufs = nullptr;
#if defined(__APPLE__)
                    par_io_bufs = (uint8_t *)ag_arena_alloc_aligned(
                        scratch, (size_t)nworkers * CWT_WALK_IO_BUF_SZ, 16);
#endif

                    idx_par_pool_t ipool = {
                        .next_dir = 0,
                        .wt_fd = wt_fd,
                        .oid_len = oid_len,
                        .check_filemode = check_filemode,
                        .save_for_untracked = cfg->check_untracked && build_tracked,
                        .idx_mt = idx_mt,
                        .idx_mt_nsec = idx_mt_nsec,
                        .entries = par_entries,
                        .dirs = par_dirs,
                        .dir_count = par_dir_count,
                        .results = res_slots,
                        .io_bufs = par_io_bufs,
                        .next_tid = 0,
                    };

                    pthread_attr_t pattr;
                    bool has_pattr = (pthread_attr_init(&pattr) == 0);
#if defined(__APPLE__)
                    if (has_pattr) {
                        (void)pthread_attr_set_qos_class_np(&pattr, QOS_CLASS_USER_INITIATED, 0);
                    }
#endif
                    pthread_t wtids[8];
                    int wspawned = 0;
                    for (int wi = 0; wi < nworkers - 1; ++wi) {
                        if (pthread_create(&wtids[wspawned], has_pattr ? &pattr : nullptr,
                                           intra_stat_worker_fn, &ipool) == 0) {
                            wspawned++;
                        }
                    }
                    if (has_pattr) pthread_attr_destroy(&pattr);
                    (void)intra_stat_worker_fn(&ipool);
                    for (int wi = 0; wi < wspawned; ++wi) {
                        (void)pthread_join(wtids[wi], nullptr);
                    }

                    int total_ran = wspawned + 1;
                    for (int wi = 0; wi < total_ran; ++wi) {
                        out->modified_count += res_slots[wi].modified_count;
                        out->deleted_count += res_slots[wi].deleted_count;
                        if (res_slots[wi].max_mtime > *max_mtime) {
                            *max_mtime = res_slots[wi].max_mtime;
                        }
                        if (res_slots[wi].dirty_mtime > out->edit_mtime) {
                            out->edit_mtime = res_slots[wi].dirty_mtime;
                        }
                    }

#if defined(__APPLE__)
                    if (cfg->check_untracked && build_tracked && io_buf != nullptr) {
                        bulk_cache_init(&bulk_cache, scratch, io_buf);
                        use_bulk_cache = true;
                        for (size_t di = 0; di < par_dir_count; ++di) {
                            if (par_dirs[di].out_populated) {
                                bulk_cache_register(&bulk_cache, par_dirs[di].dir_path,
                                                    par_dirs[di].dir_len, par_dirs[di].out_files,
                                                    par_dirs[di].out_file_count,
                                                    par_dirs[di].out_has_gitignore,
                                                    par_dirs[di].out_has_dot_git,
                                                    par_dirs[di].out_load_failed);
                            }
                        }
                    }
#endif
                }
            }
        }
    }

    if (!use_intra_par) {
#if defined(__APPLE__)
        if (io_buf != nullptr) {
            if (cfg->check_untracked) {
                bulk_cache_init(&bulk_cache, scratch, io_buf);
                use_bulk_cache = true;
            } else if (num_entries >= 4u) {
                bulk_single_init(&bulk_single, io_buf);
                use_bulk_single = true;
            }
        }
        char v4_pending_dir[CWT_MAX_PATH];
        v4_pending_dir[0] = '\0';
        size_t v4_pending_len = 0;
        uint32_t v4_pending_hits = 0;
#elif defined(__linux__)
        int cached_dir_fd = -1;
        char cached_dir_path[CWT_MAX_PATH];
        cached_dir_path[0] = '\0';
        size_t cached_dir_len = 0;
        bool cached_dir_failed = false;
#endif

        for (uint32_t i = 0; i < num_entries; ++i) {
            size_t entry_start = pos;
            size_t fixed_hdr = 40 + oid_len + 2;
            if (pos + fixed_hdr > data_end) {
                parse_ok = false;
                break;
            }

            uint32_t mtime_sec = read_be32(data + pos + 8);
            uint32_t mtime_nsec = read_be32(data + pos + 12);
            uint32_t mode = read_be32(data + pos + 24);
            uint32_t file_size = read_be32(data + pos + 36);
            const uint8_t *entry_oid = data + pos + 40;
            uint16_t flags = read_be16(data + pos + 40 + oid_len);
            pos += fixed_hdr;

            uint16_t ext_flags = 0;
            if (version >= 3 && (flags & 0x4000u) != 0) {
                if (pos + 2 > data_end) {
                    parse_ok = false;
                    break;
                }
                ext_flags = read_be16(data + pos);
                pos += 2;
            }

            const char *entry_path = nullptr;
            size_t entry_path_len = 0;

            if (version == 4) {
                uint64_t strip_len = 0;
                if (!decode_git_ofs_varint(data, data_end, &pos, &strip_len) ||
                    strip_len > prev_len) {
                    parse_ok = false;
                    break;
                }
                const uint8_t *nul = (const uint8_t *)memchr(data + pos, '\0', data_end - pos);
                if (nul == nullptr) {
                    parse_ok = false;
                    break;
                }
                size_t suffix_len = (size_t)(nul - (data + pos));
                size_t keep_len = prev_len - (size_t)strip_len;
                size_t new_len = 0;
                if (ckd_add(&new_len, keep_len, suffix_len) || new_len >= sizeof(prev_path)) {
                    parse_ok = false;
                    break;
                }
                if (suffix_len > 0) {
                    memcpy(prev_path + keep_len, data + pos, suffix_len);
                }
                prev_len = new_len;
                prev_path[prev_len] = '\0';
                pos = (size_t)(nul - data) + 1;

                entry_path = prev_path;
                entry_path_len = prev_len;

                if (build_tracked) {
                    const char *dup_p = ag_arena_strndup(scratch, entry_path, entry_path_len);
                    if (dup_p != nullptr) {
                        tracked_set_insert(&tracked, dup_p, entry_path_len);
                    }
                }
            } else {
                uint16_t name_len_field = flags & 0x0fffu;
                size_t name_start = pos;
                if (name_len_field < 0x0fffu) {
                    entry_path_len = (size_t)name_len_field;
                    if (name_start + entry_path_len >= data_end ||
                        data[name_start + entry_path_len] != '\0') {
                        parse_ok = false;
                        break;
                    }
                } else {
                    const uint8_t *nul =
                        (const uint8_t *)memchr(data + name_start, '\0', data_end - name_start);
                    if (nul == nullptr) {
                        parse_ok = false;
                        break;
                    }
                    entry_path_len = (size_t)(nul - (data + name_start));
                }
                entry_path = (const char *)(data + name_start);

                // v2/v3 entries are padded with 1-8 NUL bytes to an 8-byte boundary.
                size_t raw_entry_len = (name_start - entry_start) + entry_path_len;
                size_t padded_len = (raw_entry_len + 8u) & ~(size_t)7u;
                if (padded_len > data_end - entry_start) {
                    parse_ok = false;
                    break;
                }
                pos = entry_start + padded_len;

                if (build_tracked) {
                    // Zero-copy: points directly into index buffer while alive.
                    tracked_set_insert(&tracked, entry_path, entry_path_len);
                }
            }

            bool is_sparse_dir = ((mode & 0170000u) == 0040000u);
            size_t safe_len = (is_sparse_dir && entry_path_len > 1u &&
                               entry_path[entry_path_len - 1u] == '/')
                                  ? (entry_path_len - 1u)
                                  : entry_path_len;
            if (!is_safe_rel_path(entry_path, safe_len)) {
                parse_ok = false;
                break;
            }

            uint16_t stage = (flags >> 12) & 0x3u;
            if (stage != 0) {
                if (entry_path_len != last_conflict_len ||
                    memcmp(entry_path, last_conflict_path, entry_path_len) != 0) {
                    out->modified_count++;
                    if (entry_path_len < sizeof(last_conflict_path)) {
                        memcpy(last_conflict_path, entry_path, entry_path_len + 1);
                        last_conflict_len = entry_path_len;
                    }
                }
                continue;
            }

            // Intent-to-add (ext 0x2000) is always unstaged dirty (not staged)
            if ((ext_flags & 0x2000u) != 0) {
                out->modified_count++;
                continue;
            }

            stage0_non_ita++;

            // Skip assume-valid (0x8000) and skip-worktree (ext 0x4000) for worktree stat
            if ((flags & 0x8000u) != 0 || (ext_flags & 0x4000u) != 0) {
                continue;
            }

            uint32_t obj_type = mode & 0170000u;
            if (obj_type == 0160000u) {
                // Gitlink / submodule (0160000): compare submodule HEAD against index OID
                if (oid_len == 20u && check_gitlink_drift(wt_fd, entry_path, entry_oid)) {
                    out->modified_count++;
                }
                continue;
            }
            if (obj_type == 0040000u) {
                // Sparse-index tree entry (0040000): don't compare file mtime/size
                continue;
            }

            bool got_stat = false;
            int64_t f_sec = 0;
            uint32_t f_nsec = 0;
            uint64_t f_size = 0;
            bool f_is_reg = false;
            bool f_is_lnk = false;
            bool f_exec = false;

#if defined(__APPLE__)
            if (use_bulk_cache || use_bulk_single) {
                size_t dlen = 0;
                const char *base_name = entry_path;
                size_t base_len = entry_path_len;
                for (size_t k = entry_path_len; k > 0; --k) {
                    if (entry_path[k - 1] == '/') {
                        dlen = k - 1;
                        base_name = entry_path + k;
                        base_len = entry_path_len - k;
                        break;
                    }
                }
                const bulk_file_t *bf = nullptr;
                if (use_bulk_cache) {
                    const bulk_dir_t *bd = bulk_cache_find(&bulk_cache, entry_path, dlen);
                    if (bd == nullptr) {
                        bd = bulk_cache_load(&bulk_cache, wt_fd, entry_path, dlen, check_filemode);
                    }
                    if (bd != nullptr && !bd->load_failed) {
                        bf = bulk_dir_find(bd, base_name, base_len);
                    }
                } else {
                    // Zero-copy single-dir path (!check_untracked) with v2/v3 next-entry peek!
                    bool matches_cur = bulk_single.loaded && bulk_single.cur_dir_len == dlen &&
                                       (dlen == 0 || memcmp(bulk_single.cur_dir, entry_path, dlen) == 0);
                    if (!matches_cur) {
                        bool should_load = false;
                        if (version < 4) {
                            should_load = (i + 1u < num_entries) &&
                                          peek_next_v23_same_dir(data, pos, data_end, version,
                                                                 oid_len, entry_path, dlen);
                        } else {
                            if (dlen == v4_pending_len &&
                                (dlen == 0 || memcmp(v4_pending_dir, entry_path, dlen) == 0)) {
                                v4_pending_hits++;
                                should_load = (v4_pending_hits >= 1u);
                            } else if (dlen < sizeof(v4_pending_dir)) {
                                if (dlen > 0) memcpy(v4_pending_dir, entry_path, dlen);
                                v4_pending_dir[dlen] = '\0';
                                v4_pending_len = dlen;
                                v4_pending_hits = 1u;
                            }
                        }
                        if (should_load) {
                            matches_cur = bulk_single_load(&bulk_single, wt_fd, entry_path, dlen,
                                                           check_filemode);
                        }
                    }
                    if (matches_cur && !bulk_single.load_failed) {
                        bf = bulk_single_find(&bulk_single, base_name, base_len);
                    }
                }
                if (bf != nullptr && bf->valid_stat) {
                    got_stat = true;
                    f_sec = bf->mtime_sec;
                    f_nsec = bf->mtime_nsec;
                    f_size = bf->data_len;
                    f_is_reg = (bf->obj_type == 1);
                    f_is_lnk = (bf->obj_type == 2);
                    f_exec = (bf->accessmask & 0100u) != 0;
                }
            }
#endif

            if (!got_stat) {
                struct stat fst;
                int stat_rc = -1;
#if defined(__linux__)
                size_t dlen = 0;
                const char *base_name = entry_path;
                for (size_t k = entry_path_len; k > 0; --k) {
                    if (entry_path[k - 1] == '/') {
                        dlen = k - 1;
                        base_name = entry_path + k;
                        break;
                    }
                }
                if (dlen > 0 && dlen < sizeof(cached_dir_path)) {
                    if (dlen != cached_dir_len || memcmp(cached_dir_path, entry_path, dlen) != 0) {
                        if (cached_dir_fd >= 0) {
                            close(cached_dir_fd);
                            cached_dir_fd = -1;
                        }
                        memcpy(cached_dir_path, entry_path, dlen);
                        cached_dir_path[dlen] = '\0';
                        cached_dir_len = dlen;
                        cached_dir_fd = openat(wt_fd, cached_dir_path,
                                               O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
                        cached_dir_failed = (cached_dir_fd < 0);
                    }
                    if (!cached_dir_failed && cached_dir_fd >= 0) {
                        stat_rc = fstatat(cached_dir_fd, base_name, &fst, AT_SYMLINK_NOFOLLOW);
                    } else {
                        stat_rc = fstatat(wt_fd, entry_path, &fst, AT_SYMLINK_NOFOLLOW);
                    }
                } else {
                    stat_rc = fstatat(wt_fd, entry_path, &fst, AT_SYMLINK_NOFOLLOW);
                }
#else
                stat_rc = fstatat(wt_fd, entry_path, &fst, AT_SYMLINK_NOFOLLOW);
#endif
                if (stat_rc != 0) {
                    if (errno == ENOENT || errno == ENOTDIR) {
                        out->deleted_count++;
                    }
                    continue;
                }
                f_sec = stat_mtime_sec(&fst);
                f_nsec = stat_mtime_nsec(&fst);
                f_size = (uint64_t)fst.st_size;
                f_is_reg = S_ISREG(fst.st_mode);
                f_is_lnk = S_ISLNK(fst.st_mode);
                f_exec = (fst.st_mode & 0100u) != 0;
            }

            verify_entry_stat_values(wt_fd, entry_path, obj_type, mode, file_size, mtime_sec,
                                     mtime_nsec, entry_oid, oid_len, check_filemode, idx_mt,
                                     idx_mt_nsec, f_sec, f_nsec, f_size, f_is_reg, f_is_lnk,
                                     f_exec, &out->modified_count, max_mtime, &out->edit_mtime);
        }

#if defined(__linux__)
        if (cached_dir_fd >= 0) {
            close(cached_dir_fd);
        }
#endif
    }

    // Native staged-change detection (index vs HEAD tree, pruned via TREE cache-tree extension!)
    if (parse_ok) {
        if (out->sha[0] == '\0') {
            // Unborn HEAD (no commit yet): any staged entries in index are staged additions
            out->staged_count = stage0_non_ita;
        } else if (oid_len == 20u) {
            uint8_t root_tree_oid[32] = {};
            const uint8_t *tree_ext_ptr = nullptr;
            const uint8_t *tree_ext_end = nullptr;
            int tree_ext = parse_index_tree_ext(data, pos, data_end, oid_len, root_tree_oid,
                                                &tree_ext_ptr, &tree_ext_end);
            uint8_t head_tree_oid[20] = {};
            bool got_head_tree = read_head_tree_oid(common_fd, ce, out->sha, head_tree_oid);

            if (got_head_tree && tree_ext == 1 &&
                memcmp(root_tree_oid, head_tree_oid, 20u) == 0) {
                // O(1) fast path: cache-tree root OID matches HEAD^{tree} -> zero staged changes!
                out->staged_count = 0;
            } else if (got_head_tree) {
                cache_tree_map_t ctm = {nullptr, 0, 0, 0};
                if (tree_ext_ptr != nullptr && tree_ext_end > tree_ext_ptr) {
                    const uint8_t *tp = tree_ext_ptr;
                    if (!parse_cache_tree_rec(&tp, tree_ext_end, oid_len, "", 0, scratch, &ctm, 0)) {
                        cache_tree_map_destroy(&ctm);
                    }
                }

                head_blob_map_t hmap = {nullptr, 0, 0};
                head_tree_walk_ctx_t *wctx = (head_tree_walk_ctx_t *)ag_arena_alloc_aligned(
                    scratch, sizeof(head_tree_walk_ctx_t), alignof(head_tree_walk_ctx_t));
                bool head_blobs_ok = false;
                if (wctx != nullptr) {
                    head_tree_walk_ctx_init(wctx, (size_t)num_entries);
                    head_blobs_ok = collect_head_blobs_pruned(common_fd, ce, head_tree_oid, "", 0,
                                                              &ctm, &hmap, scratch, 0, wctx);
                }
                if (head_blobs_ok) {
                    uint64_t staged = 0;
                    const char *skip_pfx = nullptr;
                    size_t skip_len = 0;

                    size_t p2 = 12;
                    prev_path[0] = '\0';
                    prev_len = 0;
                    for (uint32_t i = 0; i < num_entries; ++i) {
                        size_t es = p2;
                        size_t fh = 40 + oid_len + 2;
                        if (p2 + fh > data_end) break;
                        uint32_t emode = read_be32(data + p2 + 24);
                        const uint8_t *eoid = data + p2 + 40;
                        uint16_t eflags = read_be16(data + p2 + 40 + oid_len);
                        p2 += fh;
                        uint16_t eext = 0;
                        if (version >= 3 && (eflags & 0x4000u) != 0) {
                            if (p2 + 2 > data_end) break;
                            eext = read_be16(data + p2);
                            p2 += 2;
                        }
                        const char *ep = nullptr;
                        size_t eplen = 0;
                        if (version == 4) {
                            uint64_t sl = 0;
                            if (!decode_git_ofs_varint(data, data_end, &p2, &sl) ||
                                sl > prev_len) {
                                break;
                            }
                            const uint8_t *nul =
                                (const uint8_t *)memchr(data + p2, '\0', data_end - p2);
                            if (nul == nullptr) break;
                            size_t sfx = (size_t)(nul - (data + p2));
                            size_t keep = prev_len - (size_t)sl;
                            size_t new_len = 0;
                            if (ckd_add(&new_len, keep, sfx) || new_len >= sizeof(prev_path)) break;
                            if (sfx > 0) memcpy(prev_path + keep, data + p2, sfx);
                            prev_len = new_len;
                            prev_path[prev_len] = '\0';
                            p2 = (size_t)(nul - data) + 1;
                            ep = prev_path;
                            eplen = prev_len;
                        } else {
                            uint16_t nlf = eflags & 0x0fffu;
                            size_t ns = p2;
                            if (nlf < 0x0fffu) {
                                eplen = (size_t)nlf;
                                if (ns + eplen >= data_end || data[ns + eplen] != '\0') break;
                            } else {
                                const uint8_t *nul =
                                    (const uint8_t *)memchr(data + ns, '\0', data_end - ns);
                                if (nul == nullptr) break;
                                eplen = (size_t)(nul - (data + ns));
                            }
                            ep = (const char *)(data + ns);
                            size_t rl = (ns - es) + eplen;
                            size_t pl = (rl + 8u) & ~(size_t)7u;
                            if (pl > data_end - es) break;
                            p2 = es + pl;
                        }
                        uint16_t estage = (eflags >> 12) & 0x3u;
                        if (estage != 0 || (eext & 0x2000u) != 0 || ep == nullptr ||
                            (emode & 0170000u) == 0040000u) {
                            continue;
                        }
                        if (is_under_matched_cache_tree(&ctm, ep, eplen, &skip_pfx, &skip_len)) {
                            continue;
                        }
                        head_blob_slot_t *hs = head_blob_map_find(&hmap, ep, eplen);
                        if (hs == nullptr) {
                            staged++; // staged addition
                        } else {
                            hs->seen_in_index = true;
                            if (memcmp(hs->oid, eoid, 20u) != 0 || hs->mode != emode) {
                                staged++; // staged modification
                            }
                        }
                    }

                    for (size_t si = 0; si < hmap.cap; ++si) {
                        if (hmap.slots[si].path != nullptr && !hmap.slots[si].seen_in_index) {
                            staged++; // staged deletion
                        }
                    }
                    out->staged_count = staged;
                } else if (tree_ext == -1) {
                    out->staged_count = 1;
                }

                head_blob_map_destroy(&hmap);
                cache_tree_map_destroy(&ctm);
            } else if (tree_ext == -1) {
                // Fallback if HEAD commit object could not be read
                out->staged_count = 1;
            }
        }
    }

    if (cfg->check_untracked && build_tracked) {
        ignore_list_t ignores = {nullptr, 0, 0};
        load_exclude_cached(common_fd, ce, scratch, &ignores);
        load_gitignore_file(wt_fd, ".gitignore", "", 0, scratch, &ignores);
        walk_untracked(wt_fd, &tracked, &ignores, scratch, io_buf,
#if defined(__APPLE__)
                       use_bulk_cache ? &bulk_cache : nullptr,
#endif
                       &out->untracked_count, &out->edit_mtime);
        ignore_list_destroy(&ignores);
    }

    if (out->edit_mtime == 0 && (out->staged_count > 0 || out->deleted_count > 0)) {
        out->edit_mtime = idx_mt;
    }
    if (out->edit_mtime > *max_mtime) {
        *max_mtime = out->edit_mtime;
    }

#if defined(__APPLE__)
    if (par_dirs != nullptr) {
        for (size_t di = 0; di < par_dir_count; ++di) {
            free(par_dirs[di].out_files);
            free(par_dirs[di].out_names);
        }
    }
    if (use_bulk_cache) {
        bulk_cache_destroy(&bulk_cache);
    }
    if (use_bulk_single) {
        bulk_single_destroy(&bulk_single);
    }
#endif
    free(par_dirs);

    if (mapped != nullptr) {
        munmap(mapped, fsz);
    }
    return parse_ok;
}

static void extract_basename(const char *path, char *out, size_t out_cap) {
    size_t len = strlen(path);
    while (len > 1 && path[len - 1] == '/') {
        len--;
    }
    const char *slash = nullptr;
    for (size_t i = len; i > 0; --i) {
        if (path[i - 1] == '/') {
            slash = path + i - 1;
            break;
        }
    }
    const char *base = slash != nullptr ? (slash + 1) : path;
    size_t blen = (size_t)(path + len - base);
    if (blen == 0) {
        base = "/";
        blen = 1;
    }
    if (blen >= out_cap) {
        blen = out_cap - 1;
    }
    memcpy(out, base, blen);
    out[blen] = '\0';
}

static void read_lock_file_at(int git_fd, bool *locked_out, char *reason_out, size_t reason_cap) {
    char lbuf[256];
    size_t llen = 0;
    if (!read_small_file_at(git_fd, "locked", lbuf, sizeof(lbuf), &llen, nullptr)) {
        return;
    }
    *locked_out = true;
    if (reason_out == nullptr || reason_cap == 0) {
        return;
    }
    llen = trim_trailing_ws(lbuf, llen);
    size_t w = 0;
    for (size_t i = 0; i < llen && w + 1 < reason_cap; ++i) {
        unsigned char c = (unsigned char)lbuf[i];
        reason_out[w++] = (c < 0x20u || c == 0x7Fu) ? ' ' : (char)c;
    }
    reason_out[w] = '\0';
}

bool cwt_is_jj_workspace(const char *dir_path) {
    if (dir_path == nullptr || dir_path[0] == '\0') {
        return false;
    }
    int dfd = open(dir_path, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dfd < 0) {
        return false;
    }
    int jj_fd = openat(dfd, ".jj", O_RDONLY | O_DIRECTORY | O_NONBLOCK | O_CLOEXEC);
    close(dfd);
    if (jj_fd < 0) {
        return false;
    }
    struct stat st;
    bool ok = (fstatat(jj_fd, "repo", &st, 0) == 0 && (S_ISDIR(st.st_mode) || S_ISREG(st.st_mode)));
    close(jj_fd);
    return ok;
}

static bool inspect_jj_workspace(const char *wt_path, cwt_entry_t *out) {
    int wt_fd = open(wt_path, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (wt_fd < 0) {
        return false;
    }
    int jj_fd = openat(wt_fd, ".jj", O_RDONLY | O_DIRECTORY | O_NONBLOCK | O_CLOEXEC);
    if (jj_fd < 0) {
        close(wt_fd);
        return false;
    }
    struct stat repo_st;
    if (fstatat(jj_fd, "repo", &repo_st, 0) != 0 ||
        (!S_ISDIR(repo_st.st_mode) && !S_ISREG(repo_st.st_mode))) {
        close(jj_fd);
        close(wt_fd);
        return false;
    }

    bool is_linked_jj = false;
    if (S_ISREG(repo_st.st_mode)) {
        char ptr_buf[CWT_MAX_PATH];
        size_t plen = 0;
        if (!read_small_file_at(jj_fd, "repo", ptr_buf, sizeof(ptr_buf), &plen, nullptr)) {
            close(jj_fd);
            close(wt_fd);
            return false;
        }
        plen = trim_trailing_ws(ptr_buf, plen);
        if (plen == 0 || has_ctl_or_nul(ptr_buf, plen)) {
            close(jj_fd);
            close(wt_fd);
            return false;
        }
        is_linked_jj = true;
    }

    int64_t max_mtime = stat_mtime_sec(&repo_st);
    struct stat st;
    if (fstat(wt_fd, &st) == 0 && stat_mtime_sec(&st) > max_mtime) {
        max_mtime = stat_mtime_sec(&st);
    }
    if (fstat(jj_fd, &st) == 0 && stat_mtime_sec(&st) > max_mtime) {
        max_mtime = stat_mtime_sec(&st);
    }
    if (fstatat(jj_fd, "working_copy", &st, 0) == 0 && stat_mtime_sec(&st) > max_mtime) {
        max_mtime = stat_mtime_sec(&st);
    }

    close(jj_fd);
    close(wt_fd);

    out->is_jj = true;
    out->has_jj = true;
    out->is_linked = is_linked_jj;
    memcpy(out->branch, "jj", 3u);
    out->mtime = max_mtime;
    out->dirty = false;
    out->ok = true;
    return true;
}

bool cwt_git_inspect_ext(const char *wt_path, const cwt_config_t *cfg, cwt_entry_t *out,
                         ag_arena_t *scratch, cwt_common_cache_t *cache, int intra_threads) {
    if (wt_path == nullptr || cfg == nullptr || out == nullptr) {
        return false;
    }

    char *saved_path = out->path;
    const char *hint_git = out->hint_git_dir;
    const char *hint_common = out->hint_common_dir;
    bool hint_linked = out->hint_is_linked;
    bool hint_locked = out->hint_is_locked;
    bool hint_prunable = out->hint_is_prunable;
    bool hint_jj = out->hint_is_jj;
    char saved_lock_reason[sizeof(out->lock_reason)];
    memcpy(saved_lock_reason, out->lock_reason, sizeof(saved_lock_reason));

    memset(out, 0, sizeof(*out));
    out->path = saved_path;
    out->hint_git_dir = hint_git;
    out->hint_common_dir = hint_common;
    out->hint_is_linked = hint_linked;
    out->hint_is_locked = hint_locked;
    out->hint_is_prunable = hint_prunable;
    out->hint_is_jj = hint_jj;
    out->is_locked = hint_locked;
    out->is_prunable = hint_prunable;
    memcpy(out->lock_reason, saved_lock_reason, sizeof(out->lock_reason));
    out->state = CWT_STATE_NORMAL;
    out->upstream = CWT_UPSTREAM_UNKNOWN;
    extract_basename(wt_path, out->name, sizeof(out->name));

    if (hint_jj) {
        return inspect_jj_workspace(wt_path, out);
    }

    char git_dir[CWT_MAX_PATH];
    char common_dir[CWT_MAX_PATH];
    bool is_linked = false;
    int wt_fd = -1;
    int git_fd = -1;
    bool resolved_via_hint = false;

    if (hint_git != nullptr && hint_common != nullptr) {
        size_t hglen = strlen(hint_git);
        size_t hclen = strlen(hint_common);
        if (hglen < sizeof(git_dir) && hclen < sizeof(common_dir)) {
            if (!hint_prunable) {
                wt_fd = open(wt_path, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
            }
            if (wt_fd >= 0 || hint_prunable) {
                git_fd = open(hint_git, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
                if (git_fd >= 0) {
                    memcpy(git_dir, hint_git, hglen + 1);
                    memcpy(common_dir, hint_common, hclen + 1);
                    is_linked = hint_linked;
                    resolved_via_hint = true;
                } else {
                    if (wt_fd >= 0) {
                        close(wt_fd);
                        wt_fd = -1;
                    }
                }
            }
        }
    }

    if (!resolved_via_hint) {
        if (!resolve_dirs_keep_fds(wt_path, git_dir, sizeof(git_dir), common_dir,
                                   sizeof(common_dir), &is_linked, &wt_fd, &git_fd)) {
            // Fall back to pure Jujutsu (.jj) workspace inspection
            return inspect_jj_workspace(wt_path, out);
        }
    }
    out->is_linked = is_linked;
    if (wt_fd >= 0 && has_dir_at(wt_fd, ".jj")) {
        out->has_jj = true;
    }
    if (!out->is_locked) {
        read_lock_file_at(git_fd, &out->is_locked, out->lock_reason, sizeof(out->lock_reason));
    }

    cwt_common_entry_t *ce = cwt_common_cache_get(cache, common_dir);
    int common_fd = -1;
    bool close_common = false;
    if (ce != nullptr) {
        common_fd = ce->common_fd;
    } else if (strcmp(git_dir, common_dir) == 0) {
        common_fd = git_fd;
    } else {
        common_fd = open(common_dir, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        if (common_fd < 0) {
            close(git_fd);
            if (wt_fd >= 0) close(wt_fd);
            return false;
        }
        close_common = true;
    }

    int64_t max_mtime = 0;
    struct stat wt_st;
    if (wt_fd >= 0 && fstat(wt_fd, &wt_st) == 0) {
        max_mtime = stat_mtime_sec(&wt_st);
    } else if (fstat(git_fd, &wt_st) == 0) {
        max_mtime = stat_mtime_sec(&wt_st);
    }

    // Read HEAD
    char head_buf[512];
    size_t head_len = 0;
    int64_t head_mtime = 0;
    if (read_small_file_at(git_fd, "HEAD", head_buf, sizeof(head_buf), &head_len, &head_mtime)) {
        if (head_mtime > max_mtime) {
            max_mtime = head_mtime;
        }
        head_len = trim_trailing_ws(head_buf, head_len);
        if (head_len > 4 && memcmp(head_buf, "ref:", 4) == 0) {
            const char *ref_name = head_buf + 4;
            while (*ref_name == ' ' || *ref_name == '\t') {
                ref_name++;
            }
            const char *branch_src = ref_name;
            if (strncmp(ref_name, "refs/heads/", 11) == 0) {
                branch_src = ref_name + 11;
            }
            size_t blen = strlen(branch_src);
            if (blen >= sizeof(out->branch)) {
                blen = sizeof(out->branch) - 1;
            }
            memcpy(out->branch, branch_src, blen);
            out->branch[blen] = '\0';
            out->is_detached = false;

            (void)resolve_ref(git_fd, common_fd, ce, ref_name, out->sha, sizeof(out->sha),
                              &max_mtime, 0);
        } else if (is_hex_str(head_buf, head_len)) {
            out->is_detached = true;
            if (head_len < sizeof(out->sha)) {
                memcpy(out->sha, head_buf, head_len + 1);
            }
            size_t short_len = head_len >= 8 ? 8 : head_len;
            memcpy(out->branch, head_buf, short_len);
            out->branch[short_len] = '\0';
        }
    }

    // Active git state (merge / rebase / cherry-pick / revert / bisect)
    out->state = detect_git_state(git_fd);

    bool check_filemode = true;
    char configured_upstream[CWT_MAX_BRANCH + 64];
    configured_upstream[0] = '\0';
    read_repo_config_hints(common_fd, ce, out->is_detached ? nullptr : out->branch, &check_filemode,
                           cfg->check_ahead_behind ? configured_upstream : nullptr,
                           sizeof(configured_upstream));

    // Optional upstream comparison + exact bounded ahead/behind walk without spawning git
    if (cfg->check_ahead_behind) {
        if (out->is_detached || out->branch[0] == '\0' || out->sha[0] == '\0') {
            out->upstream = CWT_UPSTREAM_NONE;
        } else {
            char up_ref[CWT_MAX_BRANCH + 64];
            if (configured_upstream[0] != '\0') {
                snprintf(up_ref, sizeof(up_ref), "%s", configured_upstream);
            } else {
                snprintf(up_ref, sizeof(up_ref), "refs/remotes/origin/%s", out->branch);
            }
            char up_sha[CWT_MAX_SHA];
            up_sha[0] = '\0';
            if (resolve_ref(git_fd, common_fd, ce, up_ref, up_sha, sizeof(up_sha), nullptr, 0)) {
                if (strcmp(up_sha, out->sha) == 0) {
                    out->upstream = CWT_UPSTREAM_SYNCED;
                    out->ahead_count = 0;
                    out->behind_count = 0;
                    out->has_ahead_behind = true;
                } else {
                    out->upstream = CWT_UPSTREAM_DIVERGED;
                    uint32_t ahead = 0, behind = 0;
                    if (strlen(out->sha) == 40u && strlen(up_sha) == 40u &&
                        compute_ahead_behind(common_fd, ce, out->sha, up_sha, &ahead, &behind)) {
                        out->ahead_count = ahead;
                        out->behind_count = behind;
                        out->has_ahead_behind = true;
                    }
                }
            } else {
                out->upstream = CWT_UPSTREAM_NONE;
            }
        }
    }

    // Optional HEAD commit timestamp & subject (zero git subprocess, shared per-commit cache)
    if ((cfg->include_commit_info || cfg->pulse_mode) && strlen(out->sha) == 40u) {
        (void)read_head_commit_meta(common_fd, ce, out->sha, &out->commit_mtime,
                                    out->commit_subject, sizeof(out->commit_subject));
    }

    // Native Git index v2/v3/v4 scan for staged/modified/deleted (skip when prunable/missing)
    if (wt_fd >= 0 && !out->is_prunable) {
        size_t oid_len = (strlen(out->sha) == 64) ? 32 : 20;
        ag_arena_t local_arena;
        ag_arena_t *use_arena = scratch;
        if (use_arena == nullptr) {
            ag_arena_init(&local_arena, 131072);
            use_arena = &local_arena;
        }

        (void)scan_git_index(wt_fd, git_fd, common_fd, ce, cfg, oid_len, check_filemode, out,
                             &max_mtime, use_arena, intra_threads);

        if (scratch == nullptr) {
            ag_arena_destroy(&local_arena);
        }
    }

    out->mtime = max_mtime;
    out->dirty = (!out->is_prunable &&
                  (out->staged_count > 0 || out->modified_count > 0 || out->deleted_count > 0 ||
                   out->untracked_count > 0 || out->state != CWT_STATE_NORMAL));
    out->ok = true;

    if (close_common) {
        close(common_fd);
    }
    close(git_fd);
    if (wt_fd >= 0) {
        close(wt_fd);
    }
    return true;
}

bool cwt_git_inspect_cached(const char *wt_path, const cwt_config_t *cfg, cwt_entry_t *out,
                            ag_arena_t *scratch, cwt_common_cache_t *cache) {
    return cwt_git_inspect_ext(wt_path, cfg, out, scratch, cache, 1);
}

bool cwt_git_inspect(const char *wt_path, const cwt_config_t *cfg, cwt_entry_t *out,
                     ag_arena_t *scratch) {
    return cwt_git_inspect_ext(wt_path, cfg, out, scratch, nullptr, 1);
}
