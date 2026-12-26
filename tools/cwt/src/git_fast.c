#include "cwt.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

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

    bool found = false;
    if (is_sorted && (size_t)(end - p) > 1024u) {
        found = search_packed_refs_sorted(p, end, ref_name, ref_len, sha_out, sha_cap);
    } else {
        found = search_packed_refs_linear(p, end, ref_name, ref_len, sha_out, sha_cap);
    }

    if (found && mtime_out != nullptr) {
        int64_t mt = stat_mtime_sec(&st);
        if (mt > *mtime_out) {
            *mtime_out = mt;
        }
    }

    if (mapped != nullptr) {
        munmap(mapped, (size_t)st.st_size);
    }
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
        int fd = openat(wt_fd, path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
        if (fd < 0) {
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

static bool zlib_inflate(const uint8_t *src, size_t src_len, uint8_t **out_data, size_t *out_len,
                         size_t max_out) {
    constexpr size_t k_default_max_out = 32u * 1024u * 1024u;
    const size_t limit = (max_out > 0) ? max_out : k_default_max_out;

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
    if (cap > limit) cap = limit;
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
                if (max_out > 0) {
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
            if (max_out > 0 && olen >= max_out) break;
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
                    if (max_out > 0) {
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
                if (max_out > 0 && olen >= max_out) {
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
                    if (max_out > 0) {
                        mlen = limit - olen;
                    } else {
                        ok = false;
                        break;
                    }
                }
                if (olen + mlen > cap) {
                    size_t ncap = cap;
                    while (ncap < olen + mlen) {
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
                if (max_out > 0 && olen >= max_out) {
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

static bool read_git_object(int common_fd, const uint8_t oid[20], uint8_t **payload_out,
                            size_t *payload_len_out, int *type_out, size_t max_out, int depth);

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
    if (res_size > 32u * 1024u * 1024u) return false;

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

static bool read_pack_entry_at(int common_fd, const uint8_t *pack, size_t pack_len, uint64_t off,
                               uint8_t **out_buf, size_t *out_len, int *type_out, size_t max_out,
                               int depth) {
    if (depth > 16 || off >= pack_len) return false;
    size_t pos = (size_t)off;
    uint8_t b = pack[pos++];
    int obj_type = (b >> 4) & 7;
    while ((b & 0x80u) != 0) {
        if (pos >= pack_len) return false;
        b = pack[pos++];
    }

    if (obj_type >= 1 && obj_type <= 4) {
        if (type_out != nullptr) *type_out = obj_type;
        return zlib_inflate(pack + pos, pack_len - pos, out_buf, out_len, max_out);
    }
    if (obj_type == 6) {
        // OBJ_OFS_DELTA
        uint64_t neg_ofs = 0;
        if (!decode_git_ofs_varint(pack, pack_len, &pos, &neg_ofs)) return false;
        if (neg_ofs == 0 || neg_ofs > off) return false;
        uint8_t *base = nullptr;
        size_t base_len = 0;
        int base_type = 0;
        if (!read_pack_entry_at(common_fd, pack, pack_len, off - neg_ofs, &base, &base_len,
                                &base_type, 0, depth + 1)) {
            return false;
        }
        uint8_t *delta = nullptr;
        size_t delta_len = 0;
        bool ok = zlib_inflate(pack + pos, pack_len - pos, &delta, &delta_len, 0);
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
        uint8_t *base = nullptr;
        size_t base_len = 0;
        int base_type = 0;
        if (!read_git_object(common_fd, base_oid, &base, &base_len, &base_type, 0, depth + 1)) {
            return false;
        }
        uint8_t *delta = nullptr;
        size_t delta_len = 0;
        bool ok = zlib_inflate(pack + pos, pack_len - pos, &delta, &delta_len, 0);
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

static bool read_packed_object(int common_fd, const uint8_t oid[20], uint8_t **out_buf,
                               size_t *out_len, int *type_out, size_t max_out, int depth) {
    int pdir_fd = openat(common_fd, "objects/pack", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (pdir_fd < 0) return false;
    DIR *dp = fdopendir(pdir_fd);
    if (dp == nullptr) {
        close(pdir_fd);
        return false;
    }

    bool found = false;
    struct dirent *de;
    while (!found && (de = readdir(dp)) != nullptr) {
        size_t nlen = strlen(de->d_name);
        if (nlen < 5u || memcmp(de->d_name + nlen - 4u, ".idx", 4u) != 0) continue;

        int ifd = openat(dirfd(dp), de->d_name, O_RDONLY | O_CLOEXEC);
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

        const uint8_t *idata = (const uint8_t *)imap;
        uint64_t pack_off = UINT64_MAX;
        if (idata[0] == 0xFFu && idata[1] == 't' && idata[2] == 'O' && idata[3] == 'c' &&
            read_be32(idata + 4) == 2u) {
            uint32_t total = read_be32(idata + 8u + 255u * 4u);
            size_t oids_off = 8u + 1024u;
            size_t oids_sz = 0, crcs_off = 0, crcs_sz = 0, offs_off = 0, offs_sz = 0, large_off = 0;
            bool idx_bounds_ok = !ckd_mul(&oids_sz, (size_t)total, (size_t)20u) &&
                                 !ckd_add(&crcs_off, oids_off, oids_sz) &&
                                 !ckd_mul(&crcs_sz, (size_t)total, (size_t)4u) &&
                                 !ckd_add(&offs_off, crcs_off, crcs_sz) &&
                                 !ckd_mul(&offs_sz, (size_t)total, (size_t)4u) &&
                                 !ckd_add(&large_off, offs_off, offs_sz) && large_off <= isz;
            if (idx_bounds_ok) {
                uint32_t lo = (oid[0] == 0) ? 0u : read_be32(idata + 8u + (size_t)(oid[0] - 1) * 4u);
                uint32_t hi = read_be32(idata + 8u + (size_t)oid[0] * 4u);
                if (lo <= hi && hi <= total) {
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
                                    pack_off = read_be64(idata + large_off + (size_t)lidx * 8u);
                                }
                            } else {
                                pack_off = (uint64_t)o32;
                            }
                            break;
                        }
                        if (c < 0) lo = mid + 1u;
                        else hi = mid;
                    }
                }
            }
        }
        munmap(imap, isz);

        if (pack_off != UINT64_MAX && nlen + 2u < CWT_MAX_NAME) {
            char pack_name[CWT_MAX_NAME];
            memcpy(pack_name, de->d_name, nlen - 4u);
            memcpy(pack_name + nlen - 4u, ".pack", 6u);
            int pfd = openat(dirfd(dp), pack_name, O_RDONLY | O_CLOEXEC);
            if (pfd >= 0) {
                struct stat pst;
                if (fstat(pfd, &pst) == 0 && S_ISREG(pst.st_mode) && pst.st_size > 12) {
                    size_t psz = (size_t)pst.st_size;
                    void *pmap = mmap(nullptr, psz, PROT_READ, MAP_PRIVATE, pfd, 0);
                    if (pmap != MAP_FAILED) {
                        found = read_pack_entry_at(common_fd, (const uint8_t *)pmap, psz, pack_off,
                                                   out_buf, out_len, type_out, max_out, depth);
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

static bool read_git_object(int common_fd, const uint8_t oid[20], uint8_t **payload_out,
                            size_t *payload_len_out, int *type_out, size_t max_out, int depth) {
    char hex[41];
    oid20_to_hex(oid, hex);
    char rel[64];
    snprintf(rel, sizeof(rel), "objects/%.2s/%s", hex, hex + 2);

    int fd = openat(common_fd, rel, O_RDONLY | O_CLOEXEC);
    if (fd >= 0) {
        struct stat st;
        if (fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0 &&
            st.st_size <= 32 * 1024 * 1024) {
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
                        return true;
                    }
                    free(infl);
                }
                return false;
            }
        }
        close(fd);
    }

    return read_packed_object(common_fd, oid, payload_out, payload_len_out, type_out, max_out,
                              depth);
}

static bool read_head_tree_oid(int common_fd, const char *head_sha_hex, uint8_t tree_oid_out[20]) {
    uint8_t commit_oid[20];
    if (!hex_to_oid20(head_sha_hex, commit_oid)) return false;

    uint8_t *buf = nullptr;
    size_t len = 0;
    int obj_type = 0;
    if (!read_git_object(common_fd, commit_oid, &buf, &len, &obj_type, 256u, 0)) {
        return false;
    }
    bool ok = false;
    if (obj_type == 1 && len >= 45u && memcmp(buf, "tree ", 5u) == 0) {
        ok = hex_to_oid20((const char *)(buf + 5), tree_oid_out);
    }
    free(buf);
    return ok;
}

// ---------------------------------------------------------------------------
// Staged Change Map (only constructed when TREE extension is missing/invalid)
// ---------------------------------------------------------------------------

typedef struct {
    uint64_t hash;
    const char *path;
    uint32_t path_len;
    uint32_t mode;
    uint8_t oid[20];
    bool seen_in_head;
} idx_stage_slot_t;

typedef struct {
    idx_stage_slot_t *slots;
    size_t mask;
    size_t count;
} idx_stage_map_t;

static bool idx_stage_map_init(idx_stage_map_t *m, ag_arena_t *arena, size_t expected) {
    size_t cap = 64u;
    size_t target = expected < 32u ? 64u : expected;
    if (expected >= 32u && ckd_mul(&target, expected, (size_t)2u)) {
        return false;
    }
    while (cap < target) {
        if (cap > (SIZE_MAX >> 1)) return false;
        cap <<= 1;
    }
    size_t bytes = 0;
    if (ckd_mul(&bytes, cap, sizeof(idx_stage_slot_t))) {
        return false;
    }
    idx_stage_slot_t *slots = (idx_stage_slot_t *)ag_arena_alloc_aligned(arena, bytes, 16);
    if (slots == nullptr) return false;
    memset(slots, 0, cap * sizeof(idx_stage_slot_t));
    m->slots = slots;
    m->mask = cap - 1u;
    m->count = 0;
    return true;
}

static void idx_stage_map_insert(idx_stage_map_t *m, const char *path, size_t len, uint32_t mode,
                                 const uint8_t oid[20]) {
    if (m->slots == nullptr || len == 0 || len > UINT32_MAX) return;
    uint64_t h = ag_hash_bytes(path, len);
    if (h == 0) h = 1u;
    size_t pos = (size_t)h & m->mask;
    for (;;) {
        idx_stage_slot_t *s = &m->slots[pos];
        if (s->path == nullptr) {
            s->hash = h;
            s->path = path;
            s->path_len = (uint32_t)len;
            s->mode = mode;
            memcpy(s->oid, oid, 20u);
            s->seen_in_head = false;
            m->count++;
            return;
        }
        if (s->hash == h && s->path_len == (uint32_t)len && memcmp(s->path, path, len) == 0) {
            return;
        }
        pos = (pos + 1u) & m->mask;
    }
}

static idx_stage_slot_t *idx_stage_map_find(idx_stage_map_t *m, const char *path, size_t len) {
    if (m->slots == nullptr || len == 0 || len > UINT32_MAX) return nullptr;
    uint64_t h = ag_hash_bytes(path, len);
    if (h == 0) h = 1u;
    size_t pos = (size_t)h & m->mask;
    for (;;) {
        idx_stage_slot_t *s = &m->slots[pos];
        if (s->path == nullptr) return nullptr;
        if (s->hash == h && s->path_len == (uint32_t)len && memcmp(s->path, path, len) == 0) {
            return s;
        }
        pos = (pos + 1u) & m->mask;
    }
}

static bool walk_head_tree_diff(int common_fd, const uint8_t tree_oid[20], const char *prefix,
                                size_t prefix_len, idx_stage_map_t *imap, uint64_t *staged_out,
                                int depth) {
    if (depth > 64) return false;
    uint8_t *tbuf = nullptr;
    size_t tlen = 0;
    int obj_type = 0;
    if (!read_git_object(common_fd, tree_oid, &tbuf, &tlen, &obj_type, 0, 0)) {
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
            if (!walk_head_tree_diff(common_fd, eoid, child_path, clen, imap, staged_out,
                                     depth + 1)) {
                ok = false;
                break;
            }
        } else {
            idx_stage_slot_t *slot = idx_stage_map_find(imap, child_path, clen);
            if (slot == nullptr) {
                (*staged_out)++; // staged deletion
            } else {
                slot->seen_in_head = true;
                if (memcmp(slot->oid, eoid, 20u) != 0 || slot->mode != mode) {
                    (*staged_out)++; // staged modification
                }
            }
        }
    }

    free(tbuf);
    return ok;
}

// Parse TREE cache-tree extension after index entries.
// Returns 1 if root tree is valid (writes root_oid), -1 if root is invalidated, 0 if absent.
static int parse_index_tree_ext(const uint8_t *data, size_t pos, size_t data_end, size_t oid_len,
                                uint8_t root_oid_out[32]) {
    while (pos + 8u <= data_end) {
        const uint8_t *sig = data + pos;
        uint32_t ext_sz = read_be32(data + pos + 4u);
        pos += 8u;
        if (ext_sz > data_end - pos) break;
        if (memcmp(sig, "TREE", 4u) == 0) {
            const uint8_t *ext = data + pos;
            const uint8_t *ext_end = ext + ext_sz;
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

// Lightweight parser for <common_dir>/config: checks core.filemode & branch.<name>.remote/merge
static void read_repo_config_hints(int common_fd, const char *branch, bool *filemode_out,
                                   char *upstream_ref_out, size_t upstream_ref_cap) {
    *filemode_out = true;
    if (upstream_ref_out != nullptr && upstream_ref_cap > 0) {
        upstream_ref_out[0] = '\0';
    }
    char cfg_buf[32768];
    size_t clen = 0;
    if (!read_small_file_at(common_fd, "config", cfg_buf, sizeof(cfg_buf), &clen, nullptr)) {
        return;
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
            in_core = (len == 6u && memcmp(p, "[core]", 6u) == 0);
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
                    }
                } else if (in_branch && klen == 6u && memcmp(p, "remote", 6u) == 0 &&
                           vlen < sizeof(remote_name)) {
                    memcpy(remote_name, vs, vlen);
                    remote_name[vlen] = '\0';
                } else if (in_branch && klen == 5u && memcmp(p, "merge", 5u) == 0 &&
                           vlen < sizeof(merge_ref)) {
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

// --- Native Git Index v2 / v3 / v4 Parser & Stat Comparer ---
static bool scan_git_index(int wt_fd, int git_fd, int common_fd, const cwt_config_t *cfg,
                           size_t oid_len, bool check_filemode, cwt_entry_t *out,
                           int64_t *max_mtime, ag_arena_t *scratch) {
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
    if (fsz < 12u + oid_len) {
        close(idx_fd);
        return false;
    }

    // Small index fast path (<= 64 KiB): single read() avoids mmap/munmap TLB shootdowns
    void *mapped = nullptr;
    uint8_t *heap_buf = nullptr;
    const uint8_t *data = nullptr;
    if (fsz <= 65536u) {
        heap_buf = (uint8_t *)malloc(fsz);
        if (heap_buf == nullptr) {
            close(idx_fd);
            return false;
        }
        size_t total = 0;
        while (total < fsz) {
            ssize_t n = read(idx_fd, heap_buf + total, fsz - total);
            if (n < 0) {
                if (errno == EINTR) continue;
                free(heap_buf);
                close(idx_fd);
                return false;
            }
            if (n == 0) break;
            total += (size_t)n;
        }
        close(idx_fd);
        if (total < 12u + oid_len) {
            free(heap_buf);
            return false;
        }
        fsz = total;
        data = heap_buf;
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
        free(heap_buf);
        return false;
    }

    uint32_t version = read_be32(data + 4);
    uint32_t num_entries = read_be32(data + 8);
    size_t min_entry_sz = 40u + oid_len + 2u + 2u;
    if (version < 2 || version > 4 ||
        (size_t)num_entries > (data_end - 12u) / min_entry_sz) {
        if (mapped != nullptr) munmap(mapped, fsz);
        free(heap_buf);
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

    uint64_t stage0_non_ita = 0;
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
            if (check_filemode && (((mode & 0100u) != 0) != ((fst.st_mode & 0100u) != 0))) {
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

        bool need_content_check = false;
        if (mtime_sec != 0) {
            uint32_t f_nsec = stat_mtime_nsec(&fst);
            if ((uint32_t)f_sec != mtime_sec || (mtime_nsec != 0 && f_nsec != mtime_nsec)) {
                need_content_check = true;
            } else if (f_sec >= idx_mt && (uint64_t)fst.st_size <= 4u * 1024u * 1024u) {
                // Racy-git window: file mtime >= index mtime (same-second edit possible)
                need_content_check = true;
            }
        }

        if (need_content_check) {
            if (oid_len == 20u) {
                if (!verify_worktree_blob_sha1(wt_fd, entry_path, obj_type == 0120000u,
                                               (uint64_t)fst.st_size, entry_oid)) {
                    out->modified_count++;
                }
            } else {
                out->modified_count++;
            }
        }
    }

    // Native staged-change detection (index vs HEAD tree)
    if (parse_ok) {
        if (out->sha[0] == '\0') {
            // Unborn HEAD (no commit yet): any staged entries in index are staged additions
            out->staged_count = stage0_non_ita;
        } else if (oid_len == 20u) {
            uint8_t root_tree_oid[32] = {};
            int tree_ext = parse_index_tree_ext(data, pos, data_end, oid_len, root_tree_oid);
            uint8_t head_tree_oid[20] = {};
            bool got_head_tree = read_head_tree_oid(common_fd, out->sha, head_tree_oid);

            if (got_head_tree && tree_ext == 1 &&
                memcmp(root_tree_oid, head_tree_oid, 20u) == 0) {
                // O(1) fast path: cache-tree root OID matches HEAD^{tree} -> zero staged changes!
                out->staged_count = 0;
            } else if (got_head_tree) {
                // Build stage-0 index map from already-loaded index buffer and diff against HEAD tree
                idx_stage_map_t imap = {nullptr, 0, 0};
                if (idx_stage_map_init(&imap, scratch, (size_t)num_entries)) {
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
                            ep = ag_arena_strndup(scratch, prev_path, prev_len);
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
                        if (estage == 0 && (eext & 0x2000u) == 0 && ep != nullptr) {
                            idx_stage_map_insert(&imap, ep, eplen, emode, eoid);
                        }
                    }

                    uint64_t staged = 0;
                    if (walk_head_tree_diff(common_fd, head_tree_oid, "", 0, &imap, &staged, 0)) {
                        for (size_t si = 0; si <= imap.mask; ++si) {
                            if (imap.slots[si].path != nullptr && !imap.slots[si].seen_in_head) {
                                staged++; // staged addition
                            }
                        }
                        out->staged_count = staged;
                    } else if (tree_ext == -1) {
                        out->staged_count = 1;
                    }
                }
            } else if (tree_ext == -1) {
                // Fallback if HEAD commit object could not be read
                out->staged_count = 1;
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

    if (mapped != nullptr) {
        munmap(mapped, fsz);
    }
    free(heap_buf);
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

    bool check_filemode = true;
    char configured_upstream[CWT_MAX_BRANCH + 64];
    configured_upstream[0] = '\0';
    read_repo_config_hints(common_fd, out->is_detached ? nullptr : out->branch, &check_filemode,
                           cfg->check_ahead_behind ? configured_upstream : nullptr,
                           sizeof(configured_upstream));

    // Optional upstream comparison without spawning git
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
            if (resolve_ref(git_fd, common_fd, up_ref, up_sha, sizeof(up_sha), nullptr, 0)) {
                out->upstream =
                    (strcmp(up_sha, out->sha) == 0) ? CWT_UPSTREAM_SYNCED : CWT_UPSTREAM_DIVERGED;
            } else {
                out->upstream = CWT_UPSTREAM_NONE;
            }
        }
    }

    // Native Git index v2/v3/v4 scan for staged/modified/deleted (and optional untracked)
    size_t oid_len = (strlen(out->sha) == 64) ? 32 : 20;
    ag_arena_t local_arena;
    ag_arena_t *use_arena = scratch;
    if (use_arena == nullptr) {
        ag_arena_init(&local_arena, 65536);
        use_arena = &local_arena;
    }

    (void)scan_git_index(wt_fd, git_fd, common_fd, cfg, oid_len, check_filemode, out, &max_mtime,
                         use_arena);

    if (scratch == nullptr) {
        ag_arena_destroy(&local_arena);
    }

    out->mtime = max_mtime;
    out->dirty = (out->staged_count > 0 || out->modified_count > 0 || out->deleted_count > 0 ||
                  out->untracked_count > 0 || out->state != CWT_STATE_NORMAL);
    out->ok = true;

    if (close_common) {
        close(common_fd);
    }
    close(git_fd);
    close(wt_fd);
    return true;
}
