#include "cwt.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static inline uint16_t read_be16(const uint8_t *p) {
    return (uint16_t)(((uint16_t)p[0] << 8) | (uint16_t)p[1]);
}

static inline uint32_t read_be32(const uint8_t *p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) |
           (uint32_t)p[3];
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
    int fd = openat(dir_fd, rel_path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return false;
    }
    if (mtime_out != nullptr) {
        struct stat st;
        if (fstat(fd, &st) == 0) {
            *mtime_out = stat_mtime_sec(&st);
        }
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

bool cwt_git_resolve_dirs(const char *wt_path, char *git_dir_out, size_t git_dir_cap,
                          char *common_dir_out, size_t common_dir_cap, bool *is_linked_out) {
    if (wt_path == nullptr || git_dir_out == nullptr || common_dir_out == nullptr) {
        return false;
    }
    int wt_fd = open(wt_path, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (wt_fd < 0) {
        return false;
    }

    struct stat st;
    if (fstatat(wt_fd, ".git", &st, 0) != 0) {
        close(wt_fd);
        return false;
    }

    if (S_ISDIR(st.st_mode)) {
        close(wt_fd);
        if (!cwt_path_join_normalize(wt_path, ".git", git_dir_out, git_dir_cap)) {
            return false;
        }
        size_t glen = strlen(git_dir_out);
        if (glen >= common_dir_cap) {
            return false;
        }
        memcpy(common_dir_out, git_dir_out, glen + 1);
        if (is_linked_out != nullptr) {
            *is_linked_out = false;
        }
        return true;
    }

    if (!S_ISREG(st.st_mode)) {
        close(wt_fd);
        return false;
    }

    char buf[CWT_MAX_PATH];
    size_t blen = 0;
    bool read_ok = read_small_file_at(wt_fd, ".git", buf, sizeof(buf), &blen, nullptr);
    close(wt_fd);
    if (!read_ok) {
        return false;
    }

    blen = trim_trailing_ws(buf, blen);
    if (blen < 7 || memcmp(buf, "gitdir:", 7) != 0) {
        return false;
    }
    const char *raw_dir = buf + 7;
    while (*raw_dir == ' ' || *raw_dir == '\t') {
        raw_dir++;
    }
    if (*raw_dir == '\0') {
        return false;
    }

    if (!cwt_path_join_normalize(wt_path, raw_dir, git_dir_out, git_dir_cap)) {
        return false;
    }

    if (is_linked_out != nullptr) {
        *is_linked_out = true;
    }

    int gfd = open(git_dir_out, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (gfd < 0) {
        return false;
    }

    char cbuf[CWT_MAX_PATH];
    size_t clen = 0;
    if (read_small_file_at(gfd, "commondir", cbuf, sizeof(cbuf), &clen, nullptr)) {
        close(gfd);
        clen = trim_trailing_ws(cbuf, clen);
        if (clen > 0) {
            return cwt_path_join_normalize(git_dir_out, cbuf, common_dir_out, common_dir_cap);
        }
    } else {
        close(gfd);
    }

    size_t glen = strlen(git_dir_out);
    if (glen >= common_dir_cap) {
        return false;
    }
    memcpy(common_dir_out, git_dir_out, glen + 1);
    return true;
}

static bool resolve_packed_ref(int common_fd, const char *ref_name, size_t ref_len, char *sha_out,
                               size_t sha_cap, int64_t *mtime_out) {
    int fd = openat(common_fd, "packed-refs", O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return false;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) {
        close(fd);
        return false;
    }
    size_t fsz = (size_t)st.st_size;
    void *mapped = mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mapped == MAP_FAILED) {
        return false;
    }

    const char *data = (const char *)mapped;
    const char *p = data;
    const char *end = data + fsz;
    bool found = false;

    while (p < end) {
        const char *nl = (const char *)memchr(p, '\n', (size_t)(end - p));
        const char *line_end = nl != nullptr ? nl : end;
        const char *trimmed_end = line_end;
        if (trimmed_end > p && trimmed_end[-1] == '\r') {
            trimmed_end--;
        }
        size_t line_len = (size_t)(trimmed_end - p);
        if (line_len > 41 && p[0] != '#' && p[0] != '^') {
            size_t sha_len = 0;
            if (p[40] == ' ') {
                sha_len = 40;
            } else if (line_len > 65 && p[64] == ' ') {
                sha_len = 64;
            }
            if (sha_len != 0) {
                const char *rstart = p + sha_len + 1;
                size_t rlen = (size_t)(trimmed_end - rstart);
                if (rlen == ref_len && memcmp(rstart, ref_name, ref_len) == 0 &&
                    is_hex_str(p, sha_len) && sha_len < sha_cap) {
                    memcpy(sha_out, p, sha_len);
                    sha_out[sha_len] = '\0';
                    if (mtime_out != nullptr) {
                        int64_t mt = stat_mtime_sec(&st);
                        if (mt > *mtime_out) {
                            *mtime_out = mt;
                        }
                    }
                    found = true;
                    break;
                }
            }
        }
        p = nl != nullptr ? (nl + 1) : end;
    }

    munmap(mapped, fsz);
    return found;
}

static bool resolve_ref(int git_fd, int common_fd, const char *ref_name, char *sha_out,
                        size_t sha_cap, int64_t *mtime_out, int depth) {
    if (depth > 8 || ref_name == nullptr || ref_name[0] == '\0') {
        return false;
    }
    char buf[512];
    size_t blen = 0;
    int64_t ref_mtime = 0;
    bool got = false;

    if (git_fd != common_fd) {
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
            return resolve_ref(git_fd, common_fd, target, sha_out, sha_cap, mtime_out, depth + 1);
        }
        if (is_hex_str(buf, blen) && blen < sha_cap) {
            memcpy(sha_out, buf, blen + 1);
            return true;
        }
        return false;
    }

    return resolve_packed_ref(common_fd, ref_name, strlen(ref_name), sha_out, sha_cap, mtime_out);
}

static cwt_state_t detect_git_state(int git_fd) {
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
    size_t target = expected < 32 ? 64 : expected * 2;
    while (cap < target) {
        if (cap > (SIZE_MAX >> 1)) {
            return false;
        }
        cap <<= 1;
    }
    tracked_slot_t *slots =
        (tracked_slot_t *)ag_arena_alloc_aligned(arena, cap * sizeof(tracked_slot_t), 16);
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

static void load_gitignore_file(int dir_fd, const char *filename, const char *base_prefix,
                                size_t base_len, ag_arena_t *arena, ignore_list_t *list) {
    int fd = openat(dir_fd, filename, O_RDONLY | O_CLOEXEC);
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

    const char *base_copy = base_len > 0 ? ag_arena_strndup(arena, base_prefix, base_len) : "";
    if (base_copy == nullptr) {
        return;
    }

    char *p = buf;
    char *end = buf + total;
    while (p < end) {
        char *nl = (char *)memchr(p, '\n', (size_t)(end - p));
        char *le = nl != nullptr ? nl : end;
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

static void walk_untracked(int dir_fd, const char *rel_prefix, size_t prefix_len,
                           const tracked_set_t *tracked, ignore_list_t *ignores,
                           ag_arena_t *arena, int depth, uint64_t *untracked_out) {
    if (depth > 48) {
        return;
    }

    size_t saved_rules = ignores->count;
    if (depth > 0) {
        load_gitignore_file(dir_fd, ".gitignore", rel_prefix, prefix_len, arena, ignores);
    }

    int dup_fd = dup(dir_fd);
    if (dup_fd < 0) {
        ignores->count = saved_rules;
        return;
    }
    DIR *dp = fdopendir(dup_fd);
    if (dp == nullptr) {
        close(dup_fd);
        ignores->count = saved_rules;
        return;
    }

    char child_rel[CWT_MAX_PATH];
    struct dirent *de;
    while ((de = readdir(dp)) != nullptr) {
        const char *dname = de->d_name;
        if (dname[0] == '.' &&
            (dname[1] == '\0' || (dname[1] == '.' && dname[2] == '\0') ||
             (dname[1] == 'g' && dname[2] == 'i' && dname[3] == 't' && dname[4] == '\0'))) {
            continue;
        }
        size_t nlen = strlen(dname);
        size_t clen = 0;
        if (prefix_len > 0) {
            if (prefix_len + 1 + nlen >= sizeof(child_rel)) {
                continue;
            }
            memcpy(child_rel, rel_prefix, prefix_len);
            child_rel[prefix_len] = '/';
            memcpy(child_rel + prefix_len + 1, dname, nlen + 1);
            clen = prefix_len + 1 + nlen;
        } else {
            if (nlen >= sizeof(child_rel)) {
                continue;
            }
            memcpy(child_rel, dname, nlen + 1);
            clen = nlen;
        }

        bool is_dir = false;
#if defined(DT_DIR) && defined(DT_UNKNOWN)
        if (de->d_type == DT_DIR) {
            is_dir = true;
        } else if (de->d_type == DT_UNKNOWN) {
            struct stat st;
            if (fstatat(dir_fd, dname, &st, AT_SYMLINK_NOFOLLOW) == 0 && S_ISDIR(st.st_mode)) {
                is_dir = true;
            }
        }
#else
        struct stat st;
        if (fstatat(dir_fd, dname, &st, AT_SYMLINK_NOFOLLOW) == 0 && S_ISDIR(st.st_mode)) {
            is_dir = true;
        }
#endif

        if (is_ignored(ignores, child_rel, clen, dname, nlen, is_dir)) {
            continue;
        }

        if (is_dir) {
            int sub_fd = openat(dir_fd, dname, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
            if (sub_fd >= 0) {
                walk_untracked(sub_fd, child_rel, clen, tracked, ignores, arena, depth + 1,
                               untracked_out);
                close(sub_fd);
            }
        } else {
            if (!tracked_set_contains(tracked, child_rel, clen)) {
                (*untracked_out)++;
            }
        }
    }

    closedir(dp);
    ignores->count = saved_rules;
}

// --- Native Git Index v2 / v3 / v4 Parser & Stat Comparer ---
static bool scan_git_index(int wt_fd, int git_fd, int common_fd, const cwt_config_t *cfg,
                           size_t oid_len, cwt_entry_t *out, int64_t *max_mtime,
                           ag_arena_t *scratch) {
    int idx_fd = openat(git_fd, "index", O_RDONLY | O_CLOEXEC);
    if (idx_fd < 0) {
        // Fresh unborn repo has no index yet; still check untracked if requested.
        if (cfg->check_untracked) {
            tracked_set_t empty_set = {nullptr, 0, 0};
            ignore_list_t ignores = {nullptr, 0, 0};
            load_gitignore_file(common_fd, "info/exclude", "", 0, scratch, &ignores);
            load_gitignore_file(wt_fd, ".gitignore", "", 0, scratch, &ignores);
            walk_untracked(wt_fd, "", 0, &empty_set, &ignores, scratch, 0, &out->untracked_count);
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
    if (idx_mt > *max_mtime) {
        *max_mtime = idx_mt;
    }

    size_t fsz = (size_t)idx_st.st_size;
    if (fsz < 12 + oid_len) {
        close(idx_fd);
        return false;
    }

    void *mapped = mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, idx_fd, 0);
    close(idx_fd);
    if (mapped == MAP_FAILED) {
        return false;
    }

    const uint8_t *data = (const uint8_t *)mapped;
    const size_t data_end = fsz - oid_len;

    if (memcmp(data, "DIRC", 4) != 0) {
        munmap(mapped, fsz);
        return false;
    }

    uint32_t version = read_be32(data + 4);
    uint32_t num_entries = read_be32(data + 8);
    if (version < 2 || version > 4) {
        munmap(mapped, fsz);
        return false;
    }

    tracked_set_t tracked = {nullptr, 0, 0};
    bool build_tracked = cfg->check_untracked;
    if (build_tracked) {
        if (!tracked_set_init(&tracked, scratch, (size_t)num_entries)) {
            build_tracked = false;
        }
    }

    size_t pos = 12;
    char prev_path[CWT_MAX_PATH];
    prev_path[0] = '\0';
    size_t prev_len = 0;

    char last_conflict_path[CWT_MAX_PATH];
    last_conflict_path[0] = '\0';
    size_t last_conflict_len = 0;

    bool parse_ok = true;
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
            if (pos >= data_end) {
                parse_ok = false;
                break;
            }
            // Git bijective varint decoding (matches git/varint.c)
            uint8_t c = data[pos++];
            uint64_t strip_len = (uint64_t)(c & 0x7fu);
            while ((c & 0x80u) != 0) {
                if (pos >= data_end || strip_len > (UINT64_MAX >> 7) - 1) {
                    parse_ok = false;
                    break;
                }
                c = data[pos++];
                strip_len = ((strip_len + 1u) << 7) | (uint64_t)(c & 0x7fu);
            }
            if (!parse_ok || strip_len > prev_len) {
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
            if (keep_len + suffix_len >= sizeof(prev_path)) {
                parse_ok = false;
                break;
            }
            if (suffix_len > 0) {
                memcpy(prev_path + keep_len, data + pos, suffix_len);
            }
            prev_len = keep_len + suffix_len;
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
                if (name_start + entry_path_len >= data_end) {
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
            if (entry_start + padded_len > data_end) {
                parse_ok = false;
                break;
            }
            pos = entry_start + padded_len;

            if (build_tracked) {
                // Zero-copy: points directly into mmap'd index while mapped.
                tracked_set_insert(&tracked, entry_path, entry_path_len);
            }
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

        // Skip assume-valid (0x8000) and skip-worktree (ext 0x4000)
        if ((flags & 0x8000u) != 0 || (ext_flags & 0x4000u) != 0) {
            continue;
        }
        // Intent-to-add (ext 0x2000) is always dirty
        if ((ext_flags & 0x2000u) != 0) {
            out->modified_count++;
            continue;
        }

        uint32_t obj_type = mode & 0170000u;
        if (obj_type == 0160000u) {
            // Gitlink / submodule: directory on disk, don't compare file mtime/size
            continue;
        }

        struct stat fst;
        if (fstatat(wt_fd, entry_path, &fst, AT_SYMLINK_NOFOLLOW) != 0) {
            if (errno == ENOENT || errno == ENOTDIR) {
                out->deleted_count++;
            }
            continue;
        }

        int64_t f_sec = stat_mtime_sec(&fst);
        if (f_sec > *max_mtime) {
            *max_mtime = f_sec;
        }

        if (obj_type == 0100000u) {
            if (!S_ISREG(fst.st_mode)) {
                out->modified_count++;
                continue;
            }
        } else if (obj_type == 0120000u) {
            if (!S_ISLNK(fst.st_mode)) {
                out->modified_count++;
                continue;
            }
        }

        if ((uint32_t)fst.st_size != file_size) {
            out->modified_count++;
            continue;
        }

        if (mtime_sec != 0) {
            uint32_t f_nsec = stat_mtime_nsec(&fst);
            if ((uint32_t)f_sec != mtime_sec || (mtime_nsec != 0 && f_nsec != mtime_nsec)) {
                out->modified_count++;
            }
        }
    }

    if (cfg->check_untracked && build_tracked) {
        ignore_list_t ignores = {nullptr, 0, 0};
        load_gitignore_file(common_fd, "info/exclude", "", 0, scratch, &ignores);
        load_gitignore_file(wt_fd, ".gitignore", "", 0, scratch, &ignores);
        walk_untracked(wt_fd, "", 0, &tracked, &ignores, scratch, 0, &out->untracked_count);
        ignore_list_destroy(&ignores);
    }

    munmap(mapped, fsz);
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

bool cwt_git_inspect(const char *wt_path, const cwt_config_t *cfg, cwt_entry_t *out,
                     ag_arena_t *scratch) {
    if (wt_path == nullptr || cfg == nullptr || out == nullptr) {
        return false;
    }

    char *saved_path = out->path;
    memset(out, 0, sizeof(*out));
    out->path = saved_path;
    out->state = CWT_STATE_NORMAL;
    out->upstream = CWT_UPSTREAM_UNKNOWN;
    extract_basename(wt_path, out->name, sizeof(out->name));

    char git_dir[CWT_MAX_PATH];
    char common_dir[CWT_MAX_PATH];
    bool is_linked = false;
    if (!cwt_git_resolve_dirs(wt_path, git_dir, sizeof(git_dir), common_dir, sizeof(common_dir),
                              &is_linked)) {
        return false;
    }
    out->is_linked = is_linked;

    int wt_fd = open(wt_path, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (wt_fd < 0) {
        return false;
    }
    int git_fd = open(git_dir, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (git_fd < 0) {
        close(wt_fd);
        return false;
    }
    int common_fd = git_fd;
    bool close_common = false;
    if (strcmp(git_dir, common_dir) != 0) {
        common_fd = open(common_dir, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        if (common_fd < 0) {
            close(git_fd);
            close(wt_fd);
            return false;
        }
        close_common = true;
    }

    int64_t max_mtime = 0;
    struct stat wt_st;
    if (fstat(wt_fd, &wt_st) == 0) {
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

            (void)resolve_ref(git_fd, common_fd, ref_name, out->sha, sizeof(out->sha), &max_mtime,
                              0);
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

    // Optional upstream comparison without spawning git
    if (cfg->check_ahead_behind) {
        if (out->is_detached || out->branch[0] == '\0' || out->sha[0] == '\0') {
            out->upstream = CWT_UPSTREAM_NONE;
        } else {
            char up_ref[CWT_MAX_BRANCH + 32];
            int n = snprintf(up_ref, sizeof(up_ref), "refs/remotes/origin/%s", out->branch);
            char up_sha[CWT_MAX_SHA];
            up_sha[0] = '\0';
            if (n > 0 && (size_t)n < sizeof(up_ref) &&
                resolve_ref(git_fd, common_fd, up_ref, up_sha, sizeof(up_sha), nullptr, 0)) {
                out->upstream =
                    (strcmp(up_sha, out->sha) == 0) ? CWT_UPSTREAM_SYNCED : CWT_UPSTREAM_DIVERGED;
            } else {
                out->upstream = CWT_UPSTREAM_NONE;
            }
        }
    }

    // Native Git index v2/v3/v4 scan for modified/deleted (and optional untracked)
    size_t oid_len = (strlen(out->sha) == 64) ? 32 : 20;
    ag_arena_t local_arena;
    ag_arena_t *use_arena = scratch;
    if (use_arena == nullptr) {
        ag_arena_init(&local_arena, 65536);
        use_arena = &local_arena;
    }

    (void)scan_git_index(wt_fd, git_fd, common_fd, cfg, oid_len, out, &max_mtime, use_arena);

    if (scratch == nullptr) {
        ag_arena_destroy(&local_arena);
    }

    out->mtime = max_mtime;
    out->dirty = (out->modified_count > 0 || out->deleted_count > 0 || out->untracked_count > 0 ||
                  out->state != CWT_STATE_NORMAL);
    out->ok = true;

    if (close_common) {
        close(common_fd);
    }
    close(git_fd);
    close(wt_fd);
    return true;
}
