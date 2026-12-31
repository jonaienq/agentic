#include "cwt.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <pthread/qos.h>
#include <sys/attr.h>
#include <sys/sysctl.h>
#include <sys/vnode.h>
#elif defined(__linux__)
#include <sys/syscall.h>
#endif

// --- Entry list management ---
void cwt_list_init(cwt_list_t *list) {
    list->items = nullptr;
    list->count = 0;
    list->cap = 0;
    ag_arena_init(&list->arena, 65536);
}

void cwt_list_destroy(cwt_list_t *list) {
    free(list->items);
    list->items = nullptr;
    list->count = 0;
    list->cap = 0;
    ag_arena_destroy(&list->arena);
}

static bool cwt_list_reserve(cwt_list_t *list, size_t need) {
    if (need <= list->cap) {
        return true;
    }
    size_t ncap = list->cap == 0 ? 64 : list->cap;
    while (ncap < need) {
        if (ncap > (SIZE_MAX >> 1)) {
            return false;
        }
        ncap <<= 1;
    }
    size_t alloc_sz = 0;
    if (ckd_mul(&alloc_sz, ncap, sizeof(cwt_entry_t))) {
        return false;
    }
    // aligned_alloc requires size to be a multiple of alignment (sizeof(cwt_entry_t) is aligned).
    cwt_entry_t *ni = (cwt_entry_t *)aligned_alloc(AG_CACHE_LINE, alloc_sz);
    if (ni == nullptr) {
        return false;
    }
    if (list->count > 0 && list->items != nullptr) {
        memcpy(ni, list->items, list->count * sizeof(cwt_entry_t));
    }
    free(list->items);
    list->items = ni;
    list->cap = ncap;
    return true;
}

// --- (dev, ino) deduplication hash set ---
typedef struct {
    uint64_t dev;
    uint64_t ino;
    bool used;
} dev_ino_slot_t;

typedef struct {
    dev_ino_slot_t *slots;
    size_t cap;
    size_t count;
} dev_ino_set_t;

static void dev_ino_set_init(dev_ino_set_t *s) {
    s->slots = nullptr;
    s->cap = 0;
    s->count = 0;
}

static void dev_ino_set_destroy(dev_ino_set_t *s) {
    free(s->slots);
    s->slots = nullptr;
    s->cap = 0;
    s->count = 0;
}

static inline uint64_t hash_dev_ino(uint64_t dev, uint64_t ino) {
    uint64_t h = (dev * 0x9e3779b97f4a7c15ULL) ^ ino;
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    return h;
}

static bool dev_ino_set_grow(dev_ino_set_t *s, size_t new_cap) {
    dev_ino_slot_t *ns = (dev_ino_slot_t *)calloc(new_cap, sizeof(dev_ino_slot_t));
    if (ns == nullptr) {
        return false;
    }
    size_t mask = new_cap - 1;
    for (size_t i = 0; i < s->cap; ++i) {
        if (!s->slots[i].used) {
            continue;
        }
        size_t pos = (size_t)hash_dev_ino(s->slots[i].dev, s->slots[i].ino) & mask;
        while (ns[pos].used) {
            pos = (pos + 1) & mask;
        }
        ns[pos] = s->slots[i];
    }
    free(s->slots);
    s->slots = ns;
    s->cap = new_cap;
    return true;
}

// Returns true if inserted (new), false if already present or OOM.
static bool dev_ino_set_insert(dev_ino_set_t *s, dev_t dev, ino_t ino) {
    if (s->cap == 0) {
        if (!dev_ino_set_grow(s, 128)) {
            return false;
        }
    } else if ((s->count + 1) * 2 >= s->cap) {
        if (!dev_ino_set_grow(s, s->cap * 2)) {
            return false;
        }
    }
    uint64_t d = (uint64_t)dev;
    uint64_t n = (uint64_t)ino;
    size_t mask = s->cap - 1;
    size_t pos = (size_t)hash_dev_ino(d, n) & mask;
    for (;;) {
        if (!s->slots[pos].used) {
            s->slots[pos].dev = d;
            s->slots[pos].ino = n;
            s->slots[pos].used = true;
            s->count++;
            return true;
        }
        if (s->slots[pos].dev == d && s->slots[pos].ino == n) {
            return false;
        }
        pos = (pos + 1) & mask;
    }
}

static void path_basename_view(const char *path, const char **base_out, size_t *len_out) {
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
    *base_out = base;
    *len_out = blen;
}

static bool has_dot_git(const char *dir_path) {
    char git_path[CWT_MAX_PATH];
    if (!cwt_path_join_normalize(dir_path, ".git", git_path, sizeof(git_path))) {
        return false;
    }
    struct stat st;
    return stat(git_path, &st) == 0 && (S_ISDIR(st.st_mode) || S_ISREG(st.st_mode));
}

// Detect a bare git repository with linked worktrees (regular file `HEAD` + dirs `objects/` &
// `worktrees/`), enabling `cwt -w <bare.git>` and container scans.
static bool is_bare_git_repo_at(int dfd) {
    struct stat st;
    if (fstatat(dfd, "HEAD", &st, 0) != 0 || !S_ISREG(st.st_mode)) {
        return false;
    }
    if (fstatat(dfd, "objects", &st, 0) != 0 || !S_ISDIR(st.st_mode)) {
        return false;
    }
    if (fstatat(dfd, "worktrees", &st, 0) != 0 || !S_ISDIR(st.st_mode)) {
        return false;
    }
    return true;
}

static bool is_bare_git_repo(const char *dir_path) {
    int dfd = open(dir_path, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dfd < 0) {
        return false;
    }
    bool ok = is_bare_git_repo_at(dfd);
    close(dfd);
    return ok;
}

static bool add_worktree_candidate_ex(cwt_list_t *out, dev_ino_set_t *seen, const char *raw_path,
                                      const cwt_config_t *cfg, bool apply_glob,
                                      const char *hint_git_dir, const char *hint_common_dir,
                                      bool hint_is_linked, bool allow_prunable, bool hint_is_locked,
                                      const char *lock_reason, bool hint_is_jj) {
    char norm[CWT_MAX_PATH];
    if (!cwt_path_normalize(raw_path, norm, sizeof(norm))) {
        return false;
    }

    if (apply_glob && cfg->glob_pattern != nullptr) {
        const char *base = nullptr;
        size_t blen = 0;
        path_basename_view(norm, &base, &blen);
        if (!ag_glob_match(cfg->glob_pattern, strlen(cfg->glob_pattern), base, blen)) {
            return true;
        }
    }

    bool is_prunable = false;
    struct stat st;
    if (stat(norm, &st) != 0 || !S_ISDIR(st.st_mode)) {
        if (!allow_prunable) {
            return true;
        }
        is_prunable = true;
        // Deduplicate prunable worktrees by normalized path
        for (size_t i = 0; i < out->count; ++i) {
            if (strcmp(out->items[i].path, norm) == 0) {
                return true;
            }
        }
    } else if (!dev_ino_set_insert(seen, st.st_dev, st.st_ino)) {
        return true;
    }

    if (!cwt_list_reserve(out, out->count + 1)) {
        return false;
    }
    char *stored = ag_arena_strndup(&out->arena, norm, strlen(norm));
    if (stored == nullptr) {
        return false;
    }

    const char *stored_git = nullptr;
    if (hint_git_dir != nullptr) {
        stored_git = ag_arena_strndup(&out->arena, hint_git_dir, strlen(hint_git_dir));
    }

    cwt_entry_t *e = &out->items[out->count++];
    memset(e, 0, sizeof(*e));
    e->path = stored;
    e->hint_git_dir = stored_git;
    e->hint_common_dir = hint_common_dir;
    e->hint_is_linked = hint_is_linked;
    e->hint_is_prunable = is_prunable;
    e->hint_is_locked = hint_is_locked;
    e->hint_is_jj = hint_is_jj;
    if (lock_reason != nullptr && lock_reason[0] != '\0') {
        size_t rlen = strlen(lock_reason);
        if (rlen >= sizeof(e->lock_reason)) {
            rlen = sizeof(e->lock_reason) - 1u;
        }
        memcpy(e->lock_reason, lock_reason, rlen);
        e->lock_reason[rlen] = '\0';
    }
    return true;
}

static bool add_worktree_candidate_hint(cwt_list_t *out, dev_ino_set_t *seen, const char *raw_path,
                                        const cwt_config_t *cfg, bool apply_glob,
                                        const char *hint_git_dir, const char *hint_common_dir,
                                        bool hint_is_linked) {
    return add_worktree_candidate_ex(out, seen, raw_path, cfg, apply_glob, hint_git_dir,
                                     hint_common_dir, hint_is_linked, false, false, nullptr, false);
}

static bool add_worktree_candidate(cwt_list_t *out, dev_ino_set_t *seen, const char *raw_path,
                                   const cwt_config_t *cfg, bool apply_glob) {
    return add_worktree_candidate_ex(out, seen, raw_path, cfg, apply_glob, nullptr, nullptr, false,
                                     false, false, nullptr, false);
}

static bool read_lock_reason_at(int dir_fd, const char *rel_path, char *out, size_t out_cap) {
    int fd = openat(dir_fd, rel_path, O_RDONLY | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) {
        return false;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        close(fd);
        return false;
    }
    char raw[256];
    size_t total = 0;
    while (total + 1 < sizeof(raw)) {
        ssize_t n = read(fd, raw + total, sizeof(raw) - 1 - total);
        if (n < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (n == 0) break;
        total += (size_t)n;
    }
    close(fd);
    while (total > 0 &&
           (raw[total - 1] == '\n' || raw[total - 1] == '\r' || raw[total - 1] == ' ' ||
            raw[total - 1] == '\t')) {
        total--;
    }
    if (out != nullptr && out_cap > 0) {
        size_t w = 0;
        for (size_t i = 0; i < total && w + 1 < out_cap; ++i) {
            unsigned char c = (unsigned char)raw[i];
            out[w++] = (c < 0x20u || c == 0x7Fu) ? ' ' : (char)c;
        }
        out[w] = '\0';
    }
    return true;
}

static bool read_gitdir_file_at(int dir_fd, const char *rel_path, char *out, size_t out_cap) {
    int fd = openat(dir_fd, rel_path, O_RDONLY | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) {
        return false;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        close(fd);
        return false;
    }
    size_t total = 0;
    while (total + 1 < out_cap) {
        ssize_t n = read(fd, out + total, out_cap - 1 - total);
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
    while (total > 0 &&
           (out[total - 1] == '\n' || out[total - 1] == '\r' || out[total - 1] == ' ' ||
            out[total - 1] == '\t')) {
        total--;
    }
    for (size_t i = 0; i < total; ++i) {
        if (out[i] == '\0' || out[i] == '\n' || out[i] == '\r') {
            return false;
        }
    }
    out[total] = '\0';
    return total > 0;
}

static bool discover_repo_worktrees(const char *repo_path, const cwt_config_t *cfg, cwt_list_t *out,
                                    dev_ino_set_t *seen) {
    char git_dir[CWT_MAX_PATH];
    char common_dir[CWT_MAX_PATH];
    bool is_linked = false;
    bool is_bare = false;
    if (!cwt_git_resolve_dirs(repo_path, git_dir, sizeof(git_dir), common_dir, sizeof(common_dir),
                              &is_linked)) {
        if (!is_bare_git_repo(repo_path)) {
            return false;
        }
        if (repo_path[0] == '/') {
            if (!cwt_path_normalize(repo_path, common_dir, sizeof(common_dir))) {
                return false;
            }
        } else {
            char cwd[CWT_MAX_PATH];
            if (getcwd(cwd, sizeof(cwd)) == nullptr ||
                !cwt_path_join_normalize(cwd, repo_path, common_dir, sizeof(common_dir))) {
                return false;
            }
        }
        is_bare = true;
    }

    bool apply_glob = (cfg->glob_pattern != nullptr);

    // Share one arena-allocated common_dir string across all discovered worktrees of this repo!
    size_t clen = strlen(common_dir);
    const char *stored_common = ag_arena_strndup(&out->arena, common_dir, clen);

    if (!is_bare) {
        // Add the main worktree first if common_dir ends with "/.git"
        if (clen > 5 && memcmp(common_dir + clen - 5, "/.git", 5) == 0) {
            char main_wt[CWT_MAX_PATH];
            size_t mlen = clen - 5;
            if (mlen == 0) {
                main_wt[0] = '/';
                main_wt[1] = '\0';
            } else if (mlen < sizeof(main_wt)) {
                memcpy(main_wt, common_dir, mlen);
                main_wt[mlen] = '\0';
            } else {
                main_wt[0] = '\0';
            }
            if (main_wt[0] != '\0') {
                if (!add_worktree_candidate_hint(out, seen, main_wt, cfg, apply_glob, common_dir,
                                                 stored_common, false)) {
                    return false;
                }
            }
        }

        // Ensure repo_path itself is included (in case of unusual layout)
        if (!add_worktree_candidate_hint(out, seen, repo_path, cfg, apply_glob, git_dir,
                                         stored_common, is_linked)) {
            return false;
        }
    }

    // Read <common_dir>/worktrees/*/gitdir in O(W) reads without spawning git
    char wt_root[CWT_MAX_PATH];
    if (!cwt_path_join_normalize(common_dir, "worktrees", wt_root, sizeof(wt_root))) {
        return true;
    }

    int wt_root_fd = open(wt_root, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (wt_root_fd < 0) {
        return true;
    }
    DIR *dp = fdopendir(wt_root_fd);
    if (dp == nullptr) {
        close(wt_root_fd);
        return true;
    }
    int dp_fd = dirfd(dp);
    if (dp_fd < 0) {
        closedir(dp);
        return true;
    }

    struct dirent *de;
    while ((de = readdir(dp)) != nullptr) {
        const char *dname = de->d_name;
        if (dname[0] == '.' && (dname[1] == '\0' || (dname[1] == '.' && dname[2] == '\0'))) {
            continue;
        }
        char entry_dir[CWT_MAX_PATH];
        if (!cwt_path_join_normalize(wt_root, dname, entry_dir, sizeof(entry_dir))) {
            continue;
        }

        char rel_gitdir[CWT_MAX_NAME + 16];
        size_t dlen = strlen(dname);
        if (dlen + 8 >= sizeof(rel_gitdir)) {
            continue;
        }
        memcpy(rel_gitdir, dname, dlen);
        memcpy(rel_gitdir + dlen, "/gitdir", 8);

        char raw_target[CWT_MAX_PATH];
        if (!read_gitdir_file_at(dp_fd, rel_gitdir, raw_target, sizeof(raw_target))) {
            continue;
        }

        char resolved_gitfile[CWT_MAX_PATH];
        if (!cwt_path_join_normalize(entry_dir, raw_target, resolved_gitfile,
                                     sizeof(resolved_gitfile))) {
            continue;
        }

        // Strip trailing "/.git" to obtain the worktree directory path
        size_t rlen = strlen(resolved_gitfile);
        if (rlen > 5 && memcmp(resolved_gitfile + rlen - 5, "/.git", 5) == 0) {
            resolved_gitfile[rlen - 5] = '\0';
        }

        // Check optional <common_dir>/worktrees/<dname>/locked file
        char rel_locked[CWT_MAX_NAME + 16];
        bool wt_locked = false;
        char lock_reason[128];
        lock_reason[0] = '\0';
        if (dlen + 8 < sizeof(rel_locked)) {
            memcpy(rel_locked, dname, dlen);
            memcpy(rel_locked + dlen, "/locked", 8);
            wt_locked = read_lock_reason_at(dp_fd, rel_locked, lock_reason, sizeof(lock_reason));
        }

        if (!add_worktree_candidate_ex(out, seen, resolved_gitfile, cfg, apply_glob, entry_dir,
                                       stored_common, true, true, wt_locked, lock_reason, false)) {
            closedir(dp);
            return false;
        }
    }

    closedir(dp);
    return true;
}

static bool discover_children(const char *parent_dir, const cwt_config_t *cfg, cwt_list_t *out,
                              dev_ino_set_t *seen) {
    int pfd = open(parent_dir, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (pfd < 0) {
        return false;
    }
    DIR *dp = fdopendir(pfd);
    if (dp == nullptr) {
        close(pfd);
        return false;
    }

    size_t pat_len = cfg->glob_pattern != nullptr ? strlen(cfg->glob_pattern) : 0;
    struct dirent *de;
    while ((de = readdir(dp)) != nullptr) {
        const char *dname = de->d_name;
        if (dname[0] == '.' &&
            (dname[1] == '\0' || (dname[1] == '.' && dname[2] == '\0') ||
             (dname[1] == 'g' && dname[2] == 'i' && dname[3] == 't' && dname[4] == '\0'))) {
            continue;
        }

#if defined(DT_DIR) && defined(DT_UNKNOWN) && defined(DT_LNK)
        if (de->d_type != DT_DIR && de->d_type != DT_UNKNOWN && de->d_type != DT_LNK) {
            continue;
        }
#endif

        size_t nlen = strlen(dname);
        if (cfg->glob_pattern != nullptr &&
            !ag_glob_match(cfg->glob_pattern, pat_len, dname, nlen)) {
            continue;
        }

        // Fast check for <child>/.git (or bare repo or .jj/repo workspace)
        char rel_git[CWT_MAX_NAME + 16];
        int parent_dfd = dirfd(dp);
        bool child_has_git = false;
        bool child_is_bare = false;
        bool child_is_jj = false;
        if (parent_dfd >= 0 && nlen + 10 < sizeof(rel_git)) {
            memcpy(rel_git, dname, nlen);
            memcpy(rel_git + nlen, "/.git", 6);
            if (faccessat(parent_dfd, rel_git, F_OK, 0) == 0) {
                child_has_git = true;
            } else {
                memcpy(rel_git + nlen, "/.jj/repo", 10);
                if (faccessat(parent_dfd, rel_git, F_OK, 0) == 0) {
                    child_is_jj = true;
                } else {
                    int cfd = openat(parent_dfd, dname, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
                    if (cfd >= 0) {
                        child_is_bare = is_bare_git_repo_at(cfd);
                        close(cfd);
                    }
                }
            }
        } else {
            char child_full[CWT_MAX_PATH];
            if (cwt_path_join_normalize(parent_dir, dname, child_full, sizeof(child_full))) {
                child_has_git = has_dot_git(child_full);
                if (!child_has_git) {
                    child_is_jj = cwt_is_jj_workspace(child_full);
                    if (!child_is_jj) {
                        child_is_bare = is_bare_git_repo(child_full);
                    }
                }
            }
        }
        if (!child_has_git && !child_is_bare && !child_is_jj) {
            continue;
        }

        char child_path[CWT_MAX_PATH];
        if (!cwt_path_join_normalize(parent_dir, dname, child_path, sizeof(child_path))) {
            continue;
        }
        if (child_is_bare) {
            if (!discover_repo_worktrees(child_path, cfg, out, seen)) {
                closedir(dp);
                return false;
            }
        } else if (child_is_jj) {
            if (!add_worktree_candidate_ex(out, seen, child_path, cfg, false, nullptr, nullptr,
                                           false, false, false, nullptr, true)) {
                closedir(dp);
                return false;
            }
        } else if (!add_worktree_candidate(out, seen, child_path, cfg, false)) {
            closedir(dp);
            return false;
        }
    }

    closedir(dp);
    return true;
}

static bool find_ancestor_repo(const char *start_path, char *repo_out, size_t repo_cap) {
    char cur[CWT_MAX_PATH];
    if (start_path[0] == '/') {
        if (!cwt_path_normalize(start_path, cur, sizeof(cur))) {
            return false;
        }
    } else {
        char cwd[CWT_MAX_PATH];
        if (getcwd(cwd, sizeof(cwd)) == nullptr) {
            return false;
        }
        if (!cwt_path_join_normalize(cwd, start_path, cur, sizeof(cur))) {
            return false;
        }
    }

    for (;;) {
        if (has_dot_git(cur) || is_bare_git_repo(cur) || cwt_is_jj_workspace(cur)) {
            size_t len = strlen(cur);
            if (len >= repo_cap) {
                return false;
            }
            memcpy(repo_out, cur, len + 1);
            return true;
        }
        size_t len = strlen(cur);
        if (len <= 1) {
            return false;
        }
        while (len > 1 && cur[len - 1] != '/') {
            len--;
        }
        if (len > 1) {
            len--;
        }
        cur[len] = '\0';
    }
}

bool cwt_discover(const char *const *inputs, size_t input_count, const cwt_config_t *cfg,
                  cwt_list_t *out) {
    const char *default_in[1] = {"."};
    if (inputs == nullptr || input_count == 0) {
        inputs = default_in;
        input_count = 1;
    }

    dev_ino_set_t seen;
    dev_ino_set_init(&seen);

    bool ok = true;
    for (size_t i = 0; i < input_count; ++i) {
        const char *arg = inputs[i];
        if (arg == nullptr || arg[0] == '\0') {
            continue;
        }
        bool has_git = has_dot_git(arg);
        bool is_bare = !has_git && is_bare_git_repo(arg);
        bool is_jj = !has_git && !is_bare && cwt_is_jj_workspace(arg);
        bool is_repo = has_git || is_bare;
        if (cfg->worktrees_mode) {
            if (is_repo) {
                if (!discover_repo_worktrees(arg, cfg, out, &seen)) {
                    ok = false;
                    break;
                }
            } else if (is_jj) {
                if (!add_worktree_candidate_ex(out, &seen, arg, cfg, cfg->glob_pattern != nullptr,
                                               nullptr, nullptr, false, false, false, nullptr,
                                               true)) {
                    ok = false;
                    break;
                }
            } else {
                char anc[CWT_MAX_PATH];
                if (find_ancestor_repo(arg, anc, sizeof(anc))) {
                    if (has_dot_git(anc) || is_bare_git_repo(anc)) {
                        if (!discover_repo_worktrees(anc, cfg, out, &seen)) {
                            ok = false;
                            break;
                        }
                    } else if (cwt_is_jj_workspace(anc)) {
                        if (!add_worktree_candidate_ex(out, &seen, anc, cfg,
                                                       cfg->glob_pattern != nullptr, nullptr,
                                                       nullptr, false, false, false, nullptr,
                                                       true)) {
                            ok = false;
                            break;
                        }
                    }
                }
            }
        } else if (is_repo) {
            if (input_count == 1 || is_bare) {
                if (!discover_repo_worktrees(arg, cfg, out, &seen)) {
                    ok = false;
                    break;
                }
            } else {
                if (!add_worktree_candidate(out, &seen, arg, cfg, cfg->glob_pattern != nullptr)) {
                    ok = false;
                    break;
                }
            }
        } else if (is_jj) {
            if (!add_worktree_candidate_ex(out, &seen, arg, cfg, cfg->glob_pattern != nullptr,
                                           nullptr, nullptr, false, false, false, nullptr, true)) {
                ok = false;
                break;
            }
        } else {
            (void)discover_children(arg, cfg, out, &seen);
        }
    }

    dev_ino_set_destroy(&seen);
    return ok;
}

// --- Ultra-fast 1-FD-at-a-time flat-stack directory disk usage ---
typedef struct {
    size_t path_off;
    uint32_t path_len;
    bool under_target;
} du_frame_t;

typedef struct {
    char *str_buf;
    size_t str_len;
    size_t str_cap;
    du_frame_t *frames;
    size_t frame_count;
    size_t frame_cap;
} du_stack_t;

static void du_stack_init(du_stack_t *st) {
    st->str_buf = nullptr;
    st->str_len = 0;
    st->str_cap = 0;
    st->frames = nullptr;
    st->frame_count = 0;
    st->frame_cap = 0;
}

static void du_stack_destroy(du_stack_t *st) {
    free(st->str_buf);
    free(st->frames);
    st->str_buf = nullptr;
    st->frames = nullptr;
}

static bool du_stack_push(du_stack_t *st, const char *parent, size_t plen, const char *child,
                          size_t clen, bool under_target) {
    size_t total_len = (child != nullptr) ? (plen + 1 + clen) : plen;
    size_t need_str = 0;
    if (ckd_add(&need_str, st->str_len, total_len) || ckd_add(&need_str, need_str, 1)) {
        return false;
    }
    if (need_str > st->str_cap) {
        size_t ncap = st->str_cap == 0 ? 16384 : st->str_cap;
        while (ncap < need_str) {
            if (ncap > (SIZE_MAX >> 1)) {
                return false;
            }
            ncap <<= 1;
        }
        char *nb = (char *)realloc(st->str_buf, ncap);
        if (nb == nullptr) {
            return false;
        }
        st->str_buf = nb;
        st->str_cap = ncap;
    }
    if (st->frame_count == st->frame_cap) {
        size_t ncap = st->frame_cap == 0 ? 256 : st->frame_cap * 2;
        du_frame_t *nf = (du_frame_t *)realloc(st->frames, ncap * sizeof(du_frame_t));
        if (nf == nullptr) {
            return false;
        }
        st->frames = nf;
        st->frame_cap = ncap;
    }
    size_t off = st->str_len;
    memcpy(st->str_buf + off, parent, plen);
    if (child != nullptr) {
        st->str_buf[off + plen] = '/';
        memcpy(st->str_buf + off + plen + 1, child, clen);
    }
    st->str_buf[off + total_len] = '\0';
    st->str_len = off + total_len + 1;
    st->frames[st->frame_count++] = (du_frame_t){
        .path_off = off,
        .path_len = (uint32_t)total_len,
        .under_target = under_target,
    };
    return true;
}

#if defined(__linux__)
typedef struct {
    uint64_t d_ino;
    int64_t d_off;
    uint16_t d_reclen;
    uint8_t d_type;
    char d_name[];
} cwt_linux_dirent64_t;
#endif

uint64_t cwt_dir_disk_usage(const char *dir_path, uint64_t *target_bytes_out,
                            const char *target_subdir_name) {
    if (target_bytes_out != nullptr) {
        *target_bytes_out = 0;
    }
    if (dir_path == nullptr || dir_path[0] == '\0') {
        return 0;
    }

    size_t target_name_len = target_subdir_name != nullptr ? strlen(target_subdir_name) : 0;

    du_stack_t stack;
    du_stack_init(&stack);
    if (!du_stack_push(&stack, dir_path, strlen(dir_path), nullptr, 0, false)) {
        du_stack_destroy(&stack);
        return 0;
    }

    uint64_t total_bytes = 0;
    uint64_t target_bytes = 0;

    constexpr size_t k_io_buf_sz = 131072u;
    uint8_t *io_buf = (uint8_t *)malloc(k_io_buf_sz);
    if (io_buf == nullptr) {
        du_stack_destroy(&stack);
        return 0;
    }
    char cur_path[CWT_MAX_PATH];

#if defined(__APPLE__)
    struct attrlist al;
    memset(&al, 0, sizeof(al));
    al.bitmapcount = ATTR_BIT_MAP_COUNT;
    al.commonattr = ATTR_CMN_RETURNED_ATTRS | ATTR_CMN_NAME | ATTR_CMN_OBJTYPE;
    al.fileattr = ATTR_FILE_ALLOCSIZE | ATTR_FILE_DATALENGTH;
#endif

    bool is_root = true;
    while (stack.frame_count > 0) {
        du_frame_t frame = stack.frames[--stack.frame_count];
        size_t cur_len = frame.path_len;
        if (cur_len >= sizeof(cur_path)) {
            stack.str_len = frame.path_off;
            is_root = false;
            continue;
        }
        memcpy(cur_path, stack.str_buf + frame.path_off, cur_len + 1);
        // Reclaim popped frame's string storage in LIFO order
        stack.str_len = frame.path_off;

        bool cur_under_target = frame.under_target;
        bool check_target_here = is_root && target_name_len > 0 && target_bytes_out != nullptr;
        is_root = false;

        int fd = open(cur_path, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
        if (fd < 0) {
            continue;
        }

#if defined(__APPLE__)
        for (;;) {
            int count = getattrlistbulk(fd, &al, io_buf, k_io_buf_sz, 0);
            if (count <= 0) {
                break;
            }
            const uint8_t *p = io_buf;
            const uint8_t *buf_end = io_buf + k_io_buf_sz;
            for (int i = 0; i < count; ++i) {
                if (p + sizeof(uint32_t) > buf_end) {
                    break;
                }
                uint32_t entry_len = 0;
                memcpy(&entry_len, p, sizeof(entry_len));
                if (entry_len < sizeof(uint32_t) + sizeof(attribute_set_t) ||
                    p + entry_len > buf_end) {
                    break;
                }
                const uint8_t *entry_start = p;
                const uint8_t *entry_end = p + entry_len;
                const uint8_t *field = p + sizeof(uint32_t);

                attribute_set_t returned;
                memcpy(&returned, field, sizeof(returned));
                field += sizeof(returned);

                // Defer decoding ATTR_CMN_NAME until we know obj_type == VDIR (skips 95%+ VREGs)
                const uint8_t *name_field = nullptr;
                if ((returned.commonattr & ATTR_CMN_NAME) != 0) {
                    if (field + sizeof(attrreference_t) > entry_end) {
                        p = entry_end;
                        continue;
                    }
                    name_field = field;
                    field += sizeof(attrreference_t);
                }

                fsobj_type_t obj_type = VNON;
                if ((returned.commonattr & ATTR_CMN_OBJTYPE) != 0) {
                    if (field + sizeof(fsobj_type_t) <= entry_end) {
                        memcpy(&obj_type, field, sizeof(obj_type));
                    }
                    field += sizeof(fsobj_type_t);
                }

                if (AG_LIKELY(obj_type == VREG)) {
                    off_t alloc_size = 0;
                    if ((returned.fileattr & ATTR_FILE_ALLOCSIZE) != 0) {
                        if (field + sizeof(off_t) <= entry_end) {
                            memcpy(&alloc_size, field, sizeof(alloc_size));
                        }
                        field += sizeof(off_t);
                    }
                    off_t data_len = 0;
                    if (alloc_size <= 0 && (returned.fileattr & ATTR_FILE_DATALENGTH) != 0) {
                        if (field + sizeof(off_t) <= entry_end) {
                            memcpy(&data_len, field, sizeof(data_len));
                        }
                    }
                    uint64_t fbytes = alloc_size > 0
                                          ? (uint64_t)alloc_size
                                          : (data_len > 0 ? (uint64_t)data_len : 0ULL);
                    total_bytes += fbytes;
                    if (cur_under_target) {
                        target_bytes += fbytes;
                    }
                } else if (obj_type == VDIR && name_field != nullptr) {
                    attrreference_t nref;
                    memcpy(&nref, name_field, sizeof(nref));
                    if (nref.attr_dataoffset >= 0) {
                        const uint8_t *nptr = name_field + (size_t)nref.attr_dataoffset;
                        if (nptr >= entry_start && nptr < entry_end &&
                            nref.attr_length <= (uint32_t)(entry_end - nptr)) {
                            const char *ename = (const char *)nptr;
                            size_t elen = (size_t)nref.attr_length;
                            while (elen > 0 && ename[elen - 1] == '\0') {
                                elen--;
                            }
                            if (elen > 0 && !(elen == 1 && ename[0] == '.') &&
                                !(elen == 2 && ename[0] == '.' && ename[1] == '.')) {
                                bool child_target =
                                    cur_under_target ||
                                    (check_target_here && elen == target_name_len &&
                                     memcmp(ename, target_subdir_name, elen) == 0);
                                (void)du_stack_push(&stack, cur_path, cur_len, ename, elen,
                                                    child_target);
                            }
                        }
                    }
                }

                p = entry_end;
            }
        }
#elif defined(__linux__)
        for (;;) {
            long nread = syscall(SYS_getdents64, fd, io_buf, k_io_buf_sz);
            if (nread <= 0) {
                break;
            }
            size_t bpos = 0;
            while (bpos < (size_t)nread) {
                cwt_linux_dirent64_t hdr;
                memcpy(&hdr, io_buf + bpos, sizeof(hdr));
                if (hdr.d_reclen == 0 || bpos + hdr.d_reclen > (size_t)nread) {
                    break;
                }
                const char *ename =
                    (const char *)(io_buf + bpos + offsetof(cwt_linux_dirent64_t, d_name));
                size_t elen = strnlen(ename, hdr.d_reclen - offsetof(cwt_linux_dirent64_t, d_name));
                bpos += hdr.d_reclen;

                if (elen == 0 || (elen == 1 && ename[0] == '.') ||
                    (elen == 2 && ename[0] == '.' && ename[1] == '.')) {
                    continue;
                }

                if (hdr.d_type == DT_DIR) {
                    bool child_target =
                        cur_under_target ||
                        (check_target_here && elen == target_name_len &&
                         memcmp(ename, target_subdir_name, elen) == 0);
                    (void)du_stack_push(&stack, cur_path, cur_len, ename, elen, child_target);
                } else if (hdr.d_type == DT_REG || hdr.d_type == DT_UNKNOWN) {
                    struct statx stx;
                    if (statx(fd, ename, AT_SYMLINK_NOFOLLOW | AT_STATX_DONT_SYNC,
                              STATX_TYPE | STATX_BLOCKS | STATX_SIZE, &stx) == 0) {
                        if (S_ISDIR(stx.stx_mode)) {
                            bool child_target =
                                cur_under_target ||
                                (check_target_here && elen == target_name_len &&
                                 memcmp(ename, target_subdir_name, elen) == 0);
                            (void)du_stack_push(&stack, cur_path, cur_len, ename, elen,
                                                child_target);
                        } else if (S_ISREG(stx.stx_mode)) {
                            uint64_t fbytes = stx.stx_blocks > 0
                                                  ? ((uint64_t)stx.stx_blocks * 512ULL)
                                                  : (uint64_t)stx.stx_size;
                            total_bytes += fbytes;
                            if (cur_under_target) {
                                target_bytes += fbytes;
                            }
                        }
                    }
                }
            }
        }
#else
        DIR *dp = fdopendir(fd);
        if (dp != nullptr) {
            struct dirent *de;
            while ((de = readdir(dp)) != nullptr) {
                const char *ename = de->d_name;
                size_t elen = strlen(ename);
                if ((elen == 1 && ename[0] == '.') ||
                    (elen == 2 && ename[0] == '.' && ename[1] == '.')) {
                    continue;
                }
                struct stat st;
                if (fstatat(dirfd(dp), ename, &st, AT_SYMLINK_NOFOLLOW) != 0) {
                    continue;
                }
                if (S_ISDIR(st.st_mode)) {
                    bool child_target =
                        cur_under_target ||
                        (check_target_here && elen == target_name_len &&
                         memcmp(ename, target_subdir_name, elen) == 0);
                    (void)du_stack_push(&stack, cur_path, cur_len, ename, elen, child_target);
                } else if (S_ISREG(st.st_mode)) {
                    uint64_t fbytes = st.st_blocks > 0 ? ((uint64_t)st.st_blocks * 512ULL)
                                                       : (uint64_t)st.st_size;
                    total_bytes += fbytes;
                    if (cur_under_target) {
                        target_bytes += fbytes;
                    }
                }
            }
            closedir(dp);
            fd = -1;
        }
#endif
        if (fd >= 0) {
            close(fd);
        }
    }

    free(io_buf);
    du_stack_destroy(&stack);
    if (target_bytes_out != nullptr) {
        *target_bytes_out = target_bytes;
    }
    return total_bytes;
}

// --- Parallel worktree scanning pool ---
typedef struct {
    alignas(AG_CACHE_LINE) _Atomic size_t next_idx;
    alignas(AG_CACHE_LINE) const cwt_config_t *cfg;
    cwt_entry_t *entries;
    size_t count;
    cwt_common_cache_t *common_cache;
    int intra_threads;
} cwt_pool_t;

static void arena_reset_reuse(ag_arena_t *a) {
    if (a->head == nullptr) return;
    // Keep the oldest/bottom block for reuse; free any overflow blocks.
    ag_arena_block_t *blk = a->head;
    while (blk->prev != nullptr) {
        ag_arena_block_t *prev = blk->prev;
        free(blk);
        blk = prev;
    }
    blk->used = 0;
    a->head = blk;
}

static void *scan_worker_fn(void *arg) {
#if defined(__APPLE__)
    (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif
    cwt_pool_t *pool = (cwt_pool_t *)arg;
    const cwt_config_t *cfg = pool->cfg;

    ag_arena_t scratch;
    ag_arena_init(&scratch, 131072);

    for (;;) {
        size_t idx = atomic_fetch_add_explicit(&pool->next_idx, 1, memory_order_relaxed);
        if (idx >= pool->count) {
            break;
        }
        cwt_entry_t *e = &pool->entries[idx];
        if (cwt_git_inspect_ext(e->path, cfg, e, &scratch, pool->common_cache,
                                pool->intra_threads)) {
            if (!e->is_prunable) {
                if (cfg->calc_full_size) {
                    e->size_bytes = cwt_dir_disk_usage(e->path, &e->target_bytes, "target");
                } else if (cfg->calc_target_size) {
                    char target_path[CWT_MAX_PATH];
                    if (cwt_path_join_normalize(e->path, "target", target_path,
                                                sizeof(target_path))) {
                        e->target_bytes = cwt_dir_disk_usage(target_path, nullptr, nullptr);
                    }
                }
            }
        }
        arena_reset_reuse(&scratch);
    }

    ag_arena_destroy(&scratch);
    return nullptr;
}

void cwt_scan_all(cwt_list_t *list, const cwt_config_t *cfg) {
    if (list == nullptr || cfg == nullptr || list->count == 0) {
        return;
    }

    int max_threads = cfg->threads;
    if (max_threads <= 0) {
#if defined(__APPLE__)
        // On Apple Silicon, match P-core count (capped at 8) to avoid APFS VFS lock contention
        // and pthread spawn overhead across E-cores.
        int pcores = 0;
        size_t plen = sizeof(pcores);
        if (sysctlbyname("hw.perflevel0.physicalcpu", &pcores, &plen, nullptr, 0) == 0 &&
            pcores > 0) {
            max_threads = pcores;
        } else {
            long cpus = sysconf(_SC_NPROCESSORS_ONLN);
            max_threads = (cpus > 0) ? (int)cpus : 1;
        }
        if (max_threads > 8) max_threads = 8;
#else
        long cpus = sysconf(_SC_NPROCESSORS_ONLN);
        if (cpus < 1) {
            cpus = 1;
        }
        if (cpus > 16) {
            cpus = 16;
        }
        max_threads = (int)cpus;
#endif
    }
    if (max_threads > 64) {
        max_threads = 64;
    }

    int nt = max_threads;
    if ((size_t)nt > list->count) {
        nt = (int)list->count;
    }

    int intra_threads = 1;
    if (max_threads > 1 && (size_t)max_threads > list->count) {
        intra_threads = max_threads / (int)list->count;
        if (intra_threads < 1) intra_threads = 1;
        if (intra_threads > 6) intra_threads = 6;
    }

    cwt_common_cache_t *common_cache = cwt_common_cache_create();

    cwt_pool_t pool = {
        .next_idx = 0,
        .cfg = cfg,
        .entries = list->items,
        .count = list->count,
        .common_cache = common_cache,
        .intra_threads = intra_threads,
    };

    if (nt <= 1) {
        (void)scan_worker_fn(&pool);
        cwt_common_cache_destroy(common_cache);
        return;
    }

    pthread_attr_t attr;
    bool has_attr = (pthread_attr_init(&attr) == 0);
#if defined(__APPLE__)
    if (has_attr) {
        (void)pthread_attr_set_qos_class_np(&attr, QOS_CLASS_USER_INITIATED, 0);
    }
#endif

    pthread_t tids[64];
    int spawned = 0;
    for (int i = 0; i < nt - 1; ++i) {
        if (pthread_create(&tids[spawned], has_attr ? &attr : nullptr, scan_worker_fn, &pool) ==
            0) {
            spawned++;
        }
    }
    if (has_attr) {
        pthread_attr_destroy(&attr);
    }
    // Main thread also participates in scanning
    (void)scan_worker_fn(&pool);

    for (int i = 0; i < spawned; ++i) {
        (void)pthread_join(tids[i], nullptr);
    }
    cwt_common_cache_destroy(common_cache);
}

// --- Sorting ---
static int cmp_entry_name(const void *pa, const void *pb) {
    const cwt_entry_t *a = (const cwt_entry_t *)pa;
    const cwt_entry_t *b = (const cwt_entry_t *)pb;
    int r = strcmp(a->name, b->name);
    if (r != 0) {
        return r;
    }
    return strcmp(a->path, b->path);
}

static int cmp_entry_mtime(const void *pa, const void *pb) {
    const cwt_entry_t *a = (const cwt_entry_t *)pa;
    const cwt_entry_t *b = (const cwt_entry_t *)pb;
    if (a->mtime != b->mtime) {
        return (a->mtime < b->mtime) ? 1 : -1;
    }
    return cmp_entry_name(pa, pb);
}

static int cmp_entry_size_full(const void *pa, const void *pb) {
    const cwt_entry_t *a = (const cwt_entry_t *)pa;
    const cwt_entry_t *b = (const cwt_entry_t *)pb;
    if (a->size_bytes != b->size_bytes) {
        return (a->size_bytes < b->size_bytes) ? 1 : -1;
    }
    if (a->target_bytes != b->target_bytes) {
        return (a->target_bytes < b->target_bytes) ? 1 : -1;
    }
    return cmp_entry_name(pa, pb);
}

static int cmp_entry_size_target(const void *pa, const void *pb) {
    const cwt_entry_t *a = (const cwt_entry_t *)pa;
    const cwt_entry_t *b = (const cwt_entry_t *)pb;
    if (a->target_bytes != b->target_bytes) {
        return (a->target_bytes < b->target_bytes) ? 1 : -1;
    }
    if (a->size_bytes != b->size_bytes) {
        return (a->size_bytes < b->size_bytes) ? 1 : -1;
    }
    return cmp_entry_name(pa, pb);
}

void cwt_sort_entries(cwt_list_t *list, const cwt_config_t *cfg) {
    if (list == nullptr || cfg == nullptr || list->count < 2) {
        return;
    }
    switch (cfg->sort_by) {
    case CWT_SORT_NAME:
        qsort(list->items, list->count, sizeof(cwt_entry_t), cmp_entry_name);
        break;
    case CWT_SORT_MTIME:
        qsort(list->items, list->count, sizeof(cwt_entry_t), cmp_entry_mtime);
        break;
    case CWT_SORT_SIZE:
        qsort(list->items, list->count, sizeof(cwt_entry_t),
              cfg->calc_full_size ? cmp_entry_size_full : cmp_entry_size_target);
        break;
    }
}

// --- JSON formatting (compact RFC 8259) ---
bool cwt_format_json(const cwt_list_t *list, const cwt_config_t *cfg, ag_buf_t *out) {
    int64_t now_sec = (int64_t)time(nullptr);
    if (!ag_buf_append_ch(out, '[')) {
        return false;
    }
    bool first = true;
    for (size_t i = 0; i < list->count; ++i) {
        const cwt_entry_t *e = &list->items[i];
        if (!e->ok) {
            continue;
        }
        if (cfg->dirty_only && !e->dirty) {
            continue;
        }
        if (!first && !ag_buf_append_ch(out, ',')) {
            return false;
        }
        first = false;

        const char *vcs_str = e->is_jj ? "jj" : "git";
        if (!ag_buf_append_str(out, "{\"path\":") ||
            !ag_buf_append_json_str(out, e->path, strlen(e->path)) ||
            !ag_buf_append_str(out, ",\"name\":") ||
            !ag_buf_append_json_str(out, e->name, strlen(e->name)) ||
            !ag_buf_append_str(out, ",\"vcs\":") ||
            !ag_buf_append_json_str(out, vcs_str, strlen(vcs_str)) ||
            !ag_buf_append_str(out, ",\"has_jj\":") ||
            !ag_buf_append_str(out, e->has_jj ? "true" : "false") ||
            !ag_buf_append_str(out, ",\"is_linked\":") ||
            !ag_buf_append_str(out, e->is_linked ? "true" : "false") ||
            !ag_buf_append_str(out, ",\"locked\":") ||
            !ag_buf_append_str(out, e->is_locked ? "true" : "false")) {
            return false;
        }
        if (e->is_locked && e->lock_reason[0] != '\0') {
            if (!ag_buf_append_str(out, ",\"lock_reason\":") ||
                !ag_buf_append_json_str(out, e->lock_reason, strlen(e->lock_reason))) {
                return false;
            }
        }
        if (!ag_buf_append_str(out, ",\"prunable\":") ||
            !ag_buf_append_str(out, e->is_prunable ? "true" : "false") ||
            !ag_buf_append_str(out, ",\"branch\":") ||
            !ag_buf_append_json_str(out, e->branch, strlen(e->branch)) ||
            !ag_buf_append_str(out, ",\"sha\":") ||
            !ag_buf_append_json_str(out, e->sha, strlen(e->sha)) ||
            !ag_buf_append_str(out, ",\"detached\":") ||
            !ag_buf_append_str(out, e->is_detached ? "true" : "false") ||
            !ag_buf_append_str(out, ",\"state\":") ||
            !ag_buf_append_json_str(out, cwt_state_str(e->state), strlen(cwt_state_str(e->state))) ||
            !ag_buf_append_str(out, ",\"dirty\":") ||
            !ag_buf_append_str(out, e->dirty ? "true" : "false") ||
            !ag_buf_append_str(out, ",\"staged_count\":") ||
            !ag_buf_append_u64(out, e->staged_count) ||
            !ag_buf_append_str(out, ",\"modified_count\":") ||
            !ag_buf_append_u64(out, e->modified_count) ||
            !ag_buf_append_str(out, ",\"deleted_count\":") ||
            !ag_buf_append_u64(out, e->deleted_count) ||
            !ag_buf_append_str(out, ",\"untracked_count\":") ||
            !ag_buf_append_u64(out, e->untracked_count) ||
            !ag_buf_append_str(out, ",\"dirty_count\":") ||
            !ag_buf_append_u64(out, e->staged_count + e->modified_count + e->deleted_count +
                                        e->untracked_count)) {
            return false;
        }
        if (cfg->check_ahead_behind) {
            const char *up = cwt_upstream_str(e->upstream);
            if (!ag_buf_append_str(out, ",\"upstream\":") ||
                !ag_buf_append_json_str(out, up, strlen(up))) {
                return false;
            }
            if (e->has_ahead_behind) {
                if (!ag_buf_append_str(out, ",\"ahead\":") ||
                    !ag_buf_append_u64(out, e->ahead_count) ||
                    !ag_buf_append_str(out, ",\"behind\":") ||
                    !ag_buf_append_u64(out, e->behind_count)) {
                    return false;
                }
            }
        }
        if (cfg->include_commit_info || cfg->pulse_mode) {
            int64_t commit_age = (e->commit_mtime > 0 && now_sec >= e->commit_mtime)
                                     ? (now_sec - e->commit_mtime)
                                     : -1;
            if (!ag_buf_append_str(out, ",\"commit_mtime\":") ||
                !ag_buf_append_i64(out, e->commit_mtime) ||
                !ag_buf_append_str(out, ",\"commit_age_s\":") ||
                !ag_buf_append_i64(out, commit_age)) {
                return false;
            }
            if (e->edit_mtime > 0) {
                int64_t edit_age = (now_sec >= e->edit_mtime) ? (now_sec - e->edit_mtime) : 0;
                if (!ag_buf_append_str(out, ",\"edit_mtime\":") ||
                    !ag_buf_append_i64(out, e->edit_mtime) ||
                    !ag_buf_append_str(out, ",\"edit_age_s\":") ||
                    !ag_buf_append_i64(out, edit_age)) {
                    return false;
                }
            } else {
                if (!ag_buf_append_str(out, ",\"edit_mtime\":null,\"edit_age_s\":null")) {
                    return false;
                }
            }
            if (!ag_buf_append_str(out, ",\"commit_subject\":") ||
                !ag_buf_append_json_str(out, e->commit_subject, strlen(e->commit_subject))) {
                return false;
            }
        }
        if (!ag_buf_append_str(out, ",\"mtime\":") || !ag_buf_append_i64(out, e->mtime) ||
            !ag_buf_append_str(out, ",\"size_bytes\":") || !ag_buf_append_u64(out, e->size_bytes) ||
            !ag_buf_append_str(out, ",\"target_bytes\":") ||
            !ag_buf_append_u64(out, e->target_bytes) || !ag_buf_append_ch(out, '}')) {
            return false;
        }
    }
    return ag_buf_append_str(out, "]\n");
}

// --- Aligned table formatting ---
static size_t utf8_display_width(const char *s) {
    size_t w = 0;
    for (const unsigned char *p = (const unsigned char *)s; *p != '\0'; ++p) {
        // Count non-continuation UTF-8 bytes (each ASCII or arrow glyph = 1 cell)
        if ((*p & 0xC0u) != 0x80u) {
            w++;
        }
    }
    return w;
}

static void fmt_state_col(const cwt_entry_t *e, char *buf, size_t cap) {
    char parts[64];
    size_t pos = 0;
    parts[0] = '\0';
    if (e->state != CWT_STATE_NORMAL) {
        const char *st = cwt_state_str(e->state);
        int n = snprintf(parts + pos, sizeof(parts) - pos, "%s", st);
        if (n > 0) pos += (size_t)n;
    }
    if (e->is_locked && pos < sizeof(parts)) {
        int n = snprintf(parts + pos, sizeof(parts) - pos, "%slocked", pos > 0 ? "," : "");
        if (n > 0) pos += (size_t)n;
    }
    if (e->is_prunable && pos < sizeof(parts)) {
        int n = snprintf(parts + pos, sizeof(parts) - pos, "%sprunable", pos > 0 ? "," : "");
        if (n > 0) pos += (size_t)n;
    }
    if (pos == 0) {
        snprintf(buf, cap, "normal");
    } else {
        snprintf(buf, cap, "%s", parts);
    }
}

static void fmt_upstream_col(const cwt_entry_t *e, char *buf, size_t cap) {
    if (e->upstream == CWT_UPSTREAM_DIVERGED && e->has_ahead_behind) {
        if (e->ahead_count > 0 && e->behind_count > 0) {
            snprintf(buf, cap, "\xe2\x86\x91%u \xe2\x86\x93%u", e->ahead_count, e->behind_count);
            return;
        }
        if (e->ahead_count > 0) {
            snprintf(buf, cap, "\xe2\x86\x91%u", e->ahead_count);
            return;
        }
        if (e->behind_count > 0) {
            snprintf(buf, cap, "\xe2\x86\x93%u", e->behind_count);
            return;
        }
    }
    snprintf(buf, cap, "%s", cwt_upstream_str(e->upstream));
}

static void fmt_dirty_col(const cwt_entry_t *e, char *buf, size_t cap) {
    if (e->is_prunable) {
        snprintf(buf, cap, "-");
        return;
    }
    if (!e->dirty) {
        snprintf(buf, cap, "clean");
        return;
    }
    char parts[64];
    size_t pos = 0;
    parts[0] = '\0';
    if (e->staged_count > 0) {
        int n = snprintf(parts + pos, sizeof(parts) - pos, "S%llu",
                         (unsigned long long)e->staged_count);
        if (n > 0) {
            pos += (size_t)n;
        }
    }
    if (e->modified_count > 0 && pos < sizeof(parts)) {
        int n = snprintf(parts + pos, sizeof(parts) - pos, "%sM%llu", pos > 0 ? "," : "",
                         (unsigned long long)e->modified_count);
        if (n > 0) {
            pos += (size_t)n;
        }
    }
    if (e->deleted_count > 0 && pos < sizeof(parts)) {
        int n = snprintf(parts + pos, sizeof(parts) - pos, "%sD%llu", pos > 0 ? "," : "",
                         (unsigned long long)e->deleted_count);
        if (n > 0) {
            pos += (size_t)n;
        }
    }
    if (e->untracked_count > 0 && pos < sizeof(parts)) {
        int n = snprintf(parts + pos, sizeof(parts) - pos, "%sU%llu", pos > 0 ? "," : "",
                         (unsigned long long)e->untracked_count);
        if (n > 0) {
            pos += (size_t)n;
        }
    }
    if (pos > 0) {
        snprintf(buf, cap, "dirty(%s)", parts);
    } else {
        snprintf(buf, cap, "dirty");
    }
}

static void fmt_age_col(int64_t mtime, int64_t now_sec, char *buf, size_t cap) {
    if (mtime <= 0) {
        snprintf(buf, cap, "-");
        return;
    }
    int64_t diff = now_sec - mtime;
    if (diff < 0) {
        diff = 0;
    }
    if (diff < 60) {
        snprintf(buf, cap, "%llds", (long long)diff);
    } else if (diff < 3600) {
        snprintf(buf, cap, "%lldm", (long long)(diff / 60));
    } else if (diff < 86400) {
        snprintf(buf, cap, "%lldh", (long long)(diff / 3600));
    } else if (diff < 86400 * 30) {
        snprintf(buf, cap, "%lldd", (long long)(diff / 86400));
    } else if (diff < 86400 * 365) {
        snprintf(buf, cap, "%lldmo", (long long)(diff / (86400 * 30)));
    } else {
        snprintf(buf, cap, "%lldy", (long long)(diff / (86400 * 365)));
    }
}

static void fmt_size_col(uint64_t bytes, char *buf, size_t cap) {
    if (bytes < 1024ULL) {
        snprintf(buf, cap, "%lluB", (unsigned long long)bytes);
    } else if (bytes < 1024ULL * 1024ULL) {
        snprintf(buf, cap, "%.1fK", (double)bytes / 1024.0);
    } else if (bytes < 1024ULL * 1024ULL * 1024ULL) {
        snprintf(buf, cap, "%.1fM", (double)bytes / (1024.0 * 1024.0));
    } else {
        snprintf(buf, cap, "%.1fG", (double)bytes / (1024.0 * 1024.0 * 1024.0));
    }
}

static bool append_padded(ag_buf_t *out, const char *s, size_t width, bool right_align) {
    size_t len = strlen(s);
    size_t dwidth = utf8_display_width(s);
    size_t pad = width > dwidth ? (width - dwidth) : 0;
    if (right_align) {
        for (size_t i = 0; i < pad; ++i) {
            if (!ag_buf_append_ch(out, ' ')) {
                return false;
            }
        }
        return ag_buf_append(out, s, len);
    }
    if (!ag_buf_append(out, s, len)) {
        return false;
    }
    for (size_t i = 0; i < pad; ++i) {
        if (!ag_buf_append_ch(out, ' ')) {
            return false;
        }
    }
    return true;
}

bool cwt_format_table(const cwt_list_t *list, const cwt_config_t *cfg, int64_t now_sec,
                      ag_buf_t *out) {
    bool show_size = cfg->calc_target_size || cfg->calc_full_size;
    bool show_upstream = cfg->check_ahead_behind;
    bool show_commit = cfg->include_commit_info || cfg->pulse_mode;

    size_t w_name = 4;     // "NAME"
    size_t w_branch = 6;   // "BRANCH"
    size_t w_sha = 8;      // "SHA" (8-char short sha)
    size_t w_state = 5;    // "STATE"
    size_t w_dirty = 5;    // "DIRTY"
    size_t w_age = show_commit ? 4 : 3; // "EDIT" / "AGE"
    size_t w_commit = 6;   // "COMMIT"
    size_t w_upstream = 8; // "UPSTREAM"
    size_t w_size = 4;     // "SIZE"

    char tmp[96];
    for (size_t i = 0; i < list->count; ++i) {
        const cwt_entry_t *e = &list->items[i];
        if (!e->ok || (cfg->dirty_only && !e->dirty)) {
            continue;
        }
        size_t nlen = utf8_display_width(e->name);
        if (nlen > w_name) {
            w_name = nlen;
        }
        size_t blen = e->branch[0] != '\0' ? utf8_display_width(e->branch) : 1;
        if (blen > w_branch) {
            w_branch = blen;
        }
        fmt_state_col(e, tmp, sizeof(tmp));
        size_t slen = utf8_display_width(tmp);
        if (slen > w_state) {
            w_state = slen;
        }
        fmt_dirty_col(e, tmp, sizeof(tmp));
        size_t dlen = utf8_display_width(tmp);
        if (dlen > w_dirty) {
            w_dirty = dlen;
        }
        fmt_age_col(show_commit ? e->edit_mtime : e->mtime, now_sec, tmp, sizeof(tmp));
        size_t alen = utf8_display_width(tmp);
        if (alen > w_age) {
            w_age = alen;
        }
        if (show_commit) {
            fmt_age_col(e->commit_mtime, now_sec, tmp, sizeof(tmp));
            size_t clen = utf8_display_width(tmp);
            if (clen > w_commit) {
                w_commit = clen;
            }
        }
        if (show_upstream) {
            fmt_upstream_col(e, tmp, sizeof(tmp));
            size_t ulen = utf8_display_width(tmp);
            if (ulen > w_upstream) {
                w_upstream = ulen;
            }
        }
        if (show_size) {
            uint64_t bytes = cfg->calc_full_size ? e->size_bytes : e->target_bytes;
            fmt_size_col(bytes, tmp, sizeof(tmp));
            size_t zlen = utf8_display_width(tmp);
            if (zlen > w_size) {
                w_size = zlen;
            }
        }
    }

    // Header row
    if (!append_padded(out, "NAME", w_name, false) || !ag_buf_append(out, "  ", 2) ||
        !append_padded(out, "BRANCH", w_branch, false) || !ag_buf_append(out, "  ", 2) ||
        !append_padded(out, "SHA", w_sha, false) || !ag_buf_append(out, "  ", 2) ||
        !append_padded(out, "STATE", w_state, false) || !ag_buf_append(out, "  ", 2) ||
        !append_padded(out, "DIRTY", w_dirty, false) || !ag_buf_append(out, "  ", 2) ||
        !append_padded(out, show_commit ? "EDIT" : "AGE", w_age, true)) {
        return false;
    }
    if (show_commit) {
        if (!ag_buf_append(out, "  ", 2) || !append_padded(out, "COMMIT", w_commit, true)) {
            return false;
        }
    }
    if (show_upstream) {
        if (!ag_buf_append(out, "  ", 2) || !append_padded(out, "UPSTREAM", w_upstream, false)) {
            return false;
        }
    }
    if (show_size) {
        if (!ag_buf_append(out, "  ", 2) || !append_padded(out, "SIZE", w_size, true)) {
            return false;
        }
    }
    if (show_commit) {
        if (!ag_buf_append(out, "  SUBJECT", 9)) {
            return false;
        }
    }
    if (!ag_buf_append_ch(out, '\n')) {
        return false;
    }

    // Data rows
    for (size_t i = 0; i < list->count; ++i) {
        const cwt_entry_t *e = &list->items[i];
        if (!e->ok || (cfg->dirty_only && !e->dirty)) {
            continue;
        }
        const char *branch_disp = e->branch[0] != '\0' ? e->branch : "-";
        char sha_short[16];
        if (e->sha[0] != '\0') {
            size_t slen = strlen(e->sha);
            size_t copy_n = slen > 8 ? 8 : slen;
            memcpy(sha_short, e->sha, copy_n);
            sha_short[copy_n] = '\0';
        } else {
            sha_short[0] = '-';
            sha_short[1] = '\0';
        }

        char state_buf[64];
        char dirty_buf[96];
        char age_buf[32];
        fmt_state_col(e, state_buf, sizeof(state_buf));
        fmt_dirty_col(e, dirty_buf, sizeof(dirty_buf));
        fmt_age_col(show_commit ? e->edit_mtime : e->mtime, now_sec, age_buf, sizeof(age_buf));

        if (!append_padded(out, e->name, w_name, false) || !ag_buf_append(out, "  ", 2) ||
            !append_padded(out, branch_disp, w_branch, false) || !ag_buf_append(out, "  ", 2) ||
            !append_padded(out, sha_short, w_sha, false) || !ag_buf_append(out, "  ", 2) ||
            !append_padded(out, state_buf, w_state, false) ||
            !ag_buf_append(out, "  ", 2) || !append_padded(out, dirty_buf, w_dirty, false) ||
            !ag_buf_append(out, "  ", 2) || !append_padded(out, age_buf, w_age, true)) {
            return false;
        }
        if (show_commit) {
            char commit_buf[32];
            fmt_age_col(e->commit_mtime, now_sec, commit_buf, sizeof(commit_buf));
            if (!ag_buf_append(out, "  ", 2) || !append_padded(out, commit_buf, w_commit, true)) {
                return false;
            }
        }
        if (show_upstream) {
            char up_buf[64];
            fmt_upstream_col(e, up_buf, sizeof(up_buf));
            if (!ag_buf_append(out, "  ", 2) ||
                !append_padded(out, up_buf, w_upstream, false)) {
                return false;
            }
        }
        if (show_size) {
            char size_buf[32];
            uint64_t bytes = cfg->calc_full_size ? e->size_bytes : e->target_bytes;
            fmt_size_col(bytes, size_buf, sizeof(size_buf));
            if (!ag_buf_append(out, "  ", 2) || !append_padded(out, size_buf, w_size, true)) {
                return false;
            }
        }
        if (show_commit) {
            const char *subj = e->commit_subject[0] != '\0' ? e->commit_subject : "-";
            size_t slen = strlen(subj);
            if (!ag_buf_append(out, "  ", 2)) {
                return false;
            }
            if (slen > 48u) {
                if (!ag_buf_append(out, subj, 45u) || !ag_buf_append(out, "...", 3u)) {
                    return false;
                }
            } else {
                if (!ag_buf_append(out, subj, slen)) {
                    return false;
                }
            }
        }
        if (!ag_buf_append_ch(out, '\n')) {
            return false;
        }
    }
    return true;
}
