#include "csd.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <stdio.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <pthread/qos.h>
#endif

typedef enum {
    CSD_OUT_IN_PLACE = 0,
    CSD_OUT_PREVIEW,
    CSD_OUT_STDOUT,
    CSD_OUT_CHECK,
} csd_out_mode_t;

typedef enum {
    CSD_COLOR_AUTO = 0,
    CSD_COLOR_ALWAYS,
    CSD_COLOR_NEVER,
} csd_color_mode_t;

typedef struct {
    const char *find;
    const char *repl;
} csd_expr_pair_t;

typedef struct {
    const char *backup_suffix;
    csd_compile_opts_t compile;
    csd_out_mode_t out_mode;
    csd_color_mode_t color_mode;
    bool recursive;
    bool quiet;
    bool check;
    bool preview;
    bool to_stdout;
    bool explicit_in_place;
    size_t threads;
} csd_cli_opts_t;

typedef struct {
    char **items;
    size_t len;
    size_t cap;
} path_vec_t;

static bool path_vec_push(path_vec_t *v, char *owned_path) {
    if (v->len == v->cap) {
        size_t ncap = v->cap == 0 ? 64 : v->cap * 2;
        char **ni = (char **)realloc(v->items, ncap * sizeof(char *));
        if (ni == nullptr) {
            free(owned_path);
            return false;
        }
        v->items = ni;
        v->cap = ncap;
    }
    v->items[v->len++] = owned_path;
    return true;
}

static void path_vec_destroy(path_vec_t *v) {
    for (size_t i = 0; i < v->len; ++i) {
        free(v->items[i]);
    }
    free(v->items);
    v->items = nullptr;
    v->len = 0;
    v->cap = 0;
}

static int cmp_str_ptr(const void *a, const void *b) {
    const char *sa = *(const char *const *)a;
    const char *sb = *(const char *const *)b;
    return strcmp(sa, sb);
}

static char *join_path(const char *dir, const char *name) {
    size_t dlen = strlen(dir);
    size_t nlen = strlen(name);
    bool need_slash = dlen > 0 && dir[dlen - 1] != '/';
    size_t total = dlen + (need_slash ? 1 : 0) + nlen + 1;
    char *out = (char *)malloc(total);
    if (out == nullptr) {
        return nullptr;
    }
    memcpy(out, dir, dlen);
    size_t off = dlen;
    if (need_slash) {
        out[off++] = '/';
    }
    memcpy(out + off, name, nlen);
    out[off + nlen] = '\0';
    return out;
}

static bool walk_dir_fd(int dir_fd, const char *dir_path, path_vec_t *files, bool *had_err) {
    DIR *dir = fdopendir(dir_fd);
    if (dir == nullptr) {
        fprintf(stderr, "csd: %s: %s\n", dir_path, strerror(errno));
        close(dir_fd);
        *had_err = true;
        return true;
    }

    struct dirent *ent;
    while ((ent = readdir(dir)) != nullptr) {
        const char *name = ent->d_name;
        if (name[0] == '.' &&
            (name[1] == '\0' || (name[1] == '.' && name[2] == '\0') || strcmp(name, ".git") == 0)) {
            continue;
        }

        bool is_dir = false;
        bool is_reg = false;
#if defined(DT_DIR) && defined(DT_REG) && defined(DT_UNKNOWN)
        if (ent->d_type == DT_DIR) {
            is_dir = true;
        } else if (ent->d_type == DT_REG) {
            is_reg = true;
        } else if (ent->d_type == DT_UNKNOWN) {
            struct stat st;
            if (fstatat(dir_fd, name, &st, AT_SYMLINK_NOFOLLOW) == 0) {
                is_dir = S_ISDIR(st.st_mode);
                is_reg = S_ISREG(st.st_mode);
            }
        }
#else
        struct stat st;
        if (fstatat(dir_fd, name, &st, AT_SYMLINK_NOFOLLOW) == 0) {
            is_dir = S_ISDIR(st.st_mode);
            is_reg = S_ISREG(st.st_mode);
        }
#endif

        if (is_dir) {
            int sub_fd = openat(dir_fd, name, O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
            if (sub_fd < 0) {
                fprintf(stderr, "csd: %s/%s: %s\n", dir_path, name, strerror(errno));
                *had_err = true;
                continue;
            }
            char *sub_path = join_path(dir_path, name);
            if (sub_path == nullptr) {
                close(sub_fd);
                closedir(dir);
                return false;
            }
            bool ok = walk_dir_fd(sub_fd, sub_path, files, had_err);
            free(sub_path);
            if (!ok) {
                closedir(dir);
                return false;
            }
        } else if (is_reg) {
            char *full = join_path(dir_path, name);
            if (full == nullptr || !path_vec_push(files, full)) {
                closedir(dir);
                return false;
            }
        }
    }

    closedir(dir);
    return true;
}

static bool collect_files(const char *const *inputs, size_t input_count, bool recursive,
                          path_vec_t *files, bool *had_err) {
    for (size_t i = 0; i < input_count; ++i) {
        const char *p = inputs[i];
        struct stat st;
        if (stat(p, &st) != 0) {
            fprintf(stderr, "csd: %s: %s\n", p, strerror(errno));
            *had_err = true;
            continue;
        }
        if (S_ISDIR(st.st_mode)) {
            if (!recursive) {
                fprintf(stderr, "csd: %s: is a directory (use -r to recurse)\n", p);
                *had_err = true;
                continue;
            }
            size_t before = files->len;
            int fd = open(p, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
            if (fd < 0) {
                fprintf(stderr, "csd: %s: %s\n", p, strerror(errno));
                *had_err = true;
                continue;
            }
            if (!walk_dir_fd(fd, p, files, had_err)) {
                return false;
            }
            if (files->len > before + 1) {
                qsort(files->items + before, files->len - before, sizeof(char *), cmp_str_ptr);
            }
        } else {
            char *dup = strdup(p);
            if (dup == nullptr || !path_vec_push(files, dup)) {
                return false;
            }
        }
    }
    return true;
}

// ============================================================================
// Parallel Worker Pool
// ============================================================================

typedef struct {
    ag_buf_t out;
    char *err_msg;
    size_t replacements;
    bool skipped_binary;
    bool had_error;
} file_result_t;

typedef struct {
    alignas(AG_CACHE_LINE) _Atomic size_t next_idx;
    const csd_engine_t *engines;
    size_t engine_count;
    const csd_cli_opts_t *opts;
    char *const *files;
    size_t file_count;
    file_result_t *results;
    bool use_color;
} work_pool_t;

typedef struct {
    alignas(AG_CACHE_LINE) work_pool_t *pool;
    size_t files_modified;
    size_t total_replacements;
    size_t error_count;
} worker_arg_t;

static void process_one_file(const work_pool_t *pool, csd_worker_ctx_t *wctxs, size_t idx,
                             ag_buf_t *in_buf, ag_buf_t *out_buf, ag_buf_t *scratch_buf,
                             worker_arg_t *stats) {
    const char *path = pool->files[idx];
    file_result_t *res = &pool->results[idx];
    char err_buf[512];
    err_buf[0] = '\0';

    if (pool->opts->out_mode == CSD_OUT_IN_PLACE) {
        size_t count = 0;
        bool skipped_bin = false;
        bool ok = false;
        if (pool->engine_count == 1) {
            ok = csd_process_file_in_place_ex(&pool->engines[0], &wctxs[0], path, true,
                                              pool->opts->backup_suffix, in_buf, out_buf, &count,
                                              &skipped_bin, err_buf, sizeof(err_buf));
        } else {
            ok = csd_process_file_multi(pool->engines, pool->engine_count, wctxs, path,
                                        CSD_FAST_IN_PLACE, true, -1, pool->opts->backup_suffix,
                                        in_buf, out_buf, scratch_buf, &count, &skipped_bin, err_buf,
                                        sizeof(err_buf));
        }
        if (!ok) {
            res->had_error = true;
            res->err_msg = strdup(err_buf);
            stats->error_count++;
            return;
        }
        res->replacements = count;
        res->skipped_binary = skipped_bin;
        if (count > 0) {
            stats->files_modified++;
            stats->total_replacements += count;
        }
        return;
    }

    // Preview / diff / --stdout / --check mode: read-only, never modifies file
    const char *src_data = nullptr;
    size_t src_len = 0;
    void *mapped = nullptr;
    size_t mapped_len = 0;

    int rfd = open(path, O_RDONLY | O_CLOEXEC);
    if (rfd < 0) {
        (void)snprintf(err_buf, sizeof(err_buf), "open/read failed for %s: %s", path,
                       strerror(errno));
        res->had_error = true;
        res->err_msg = strdup(err_buf);
        stats->error_count++;
        return;
    }
    struct stat st;
    if (fstat(rfd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0) {
        mapped = mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, rfd, 0);
        if (mapped != MAP_FAILED) {
#ifdef MADV_SEQUENTIAL
            (void)madvise(mapped, (size_t)st.st_size, MADV_SEQUENTIAL);
#endif
            src_data = (const char *)mapped;
            src_len = (size_t)st.st_size;
            mapped_len = (size_t)st.st_size;
            close(rfd);
        } else {
            mapped = nullptr;
        }
    }
    if (mapped == nullptr) {
        in_buf->len = 0;
        bool ok_r = ag_read_all_fd(rfd, in_buf);
        int saved = errno;
        close(rfd);
        if (!ok_r) {
            (void)snprintf(err_buf, sizeof(err_buf), "open/read failed for %s: %s", path,
                           strerror(saved));
            res->had_error = true;
            res->err_msg = strdup(err_buf);
            stats->error_count++;
            return;
        }
        src_data = in_buf->data;
        src_len = in_buf->len;
    }

    if (pool->opts->out_mode != CSD_OUT_STDOUT && csd_is_binary(src_data, src_len)) {
        if (mapped != nullptr) (void)munmap(mapped, mapped_len);
        res->skipped_binary = true;
        return;
    }

    size_t count = 0;
    bool rep_ok = false;
    if (pool->engine_count == 1) {
        rep_ok = csd_engine_replace(&pool->engines[0], &wctxs[0], src_data, src_len, out_buf,
                                    &count);
    } else {
        rep_ok = csd_engines_replace(pool->engines, pool->engine_count, wctxs, src_data, src_len,
                                     out_buf, scratch_buf, &count);
    }
    if (!rep_ok) {
        if (mapped != nullptr) (void)munmap(mapped, mapped_len);
        res->had_error = true;
        res->err_msg = strdup("out of memory");
        stats->error_count++;
        return;
    }

    res->replacements = count;
    if (count > 0) {
        stats->files_modified++;
        stats->total_replacements += count;
    }

    if (pool->opts->out_mode == CSD_OUT_STDOUT) {
        if (count > 0) {
            res->out = *out_buf;
            ag_buf_init(out_buf);
        } else if (mapped != nullptr) {
            if (src_len > 0 && !ag_buf_append(&res->out, src_data, src_len)) {
                res->had_error = true;
                res->err_msg = strdup("out of memory");
                stats->error_count++;
            }
        } else {
            res->out = *in_buf;
            ag_buf_init(in_buf);
        }
    } else if (pool->opts->preview && !pool->opts->quiet && count > 0) {
        if (!csd_unified_diff(path, src_data, src_len, out_buf->data, out_buf->len, 3,
                              pool->use_color, &res->out)) {
            res->had_error = true;
            res->err_msg = strdup("out of memory");
            stats->error_count++;
        }
    }
    if (mapped != nullptr) {
        (void)munmap(mapped, mapped_len);
    }
}

static void *worker_main(void *arg) {
#if defined(__APPLE__)
    (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif
    worker_arg_t *wa = (worker_arg_t *)arg;
    work_pool_t *pool = wa->pool;

    csd_worker_ctx_t stack_wctxs[8];
    csd_worker_ctx_t *wctxs = stack_wctxs;
    if (pool->engine_count > 8) {
        wctxs = (csd_worker_ctx_t *)calloc(pool->engine_count, sizeof(csd_worker_ctx_t));
    }
    if (wctxs != nullptr) {
        for (size_t e = 0; e < pool->engine_count; ++e) {
            csd_worker_ctx_init(&wctxs[e], &pool->engines[e]);
        }
    }

    ag_buf_t in_buf;
    ag_buf_t out_buf;
    ag_buf_t scratch_buf;
    ag_buf_init(&in_buf);
    ag_buf_init(&out_buf);
    ag_buf_init(&scratch_buf);

    for (;;) {
        size_t idx = atomic_fetch_add_explicit(&pool->next_idx, 1, memory_order_relaxed);
        if (idx >= pool->file_count) {
            break;
        }
        process_one_file(pool, wctxs, idx, &in_buf, &out_buf, &scratch_buf, wa);
    }

    ag_buf_destroy(&in_buf);
    ag_buf_destroy(&out_buf);
    ag_buf_destroy(&scratch_buf);
    if (wctxs != nullptr) {
        for (size_t e = 0; e < pool->engine_count; ++e) {
            csd_worker_ctx_destroy(&wctxs[e]);
        }
        if (wctxs != stack_wctxs) {
            free(wctxs);
        }
    }
    return nullptr;
}

// ============================================================================
// CLI Parsing & Help
// ============================================================================

static void print_help(void) {
    static const char usage[] =
        "csd " AGENTIC_VERSION " - high-speed parallel literal + regex search-and-replace\n"
        "\n"
        "USAGE:\n"
        "    csd [OPTIONS] <FIND> <REPLACE> [FILES...]\n"
        "    csd [OPTIONS] -e <FIND> <REPLACE> [-e <FIND> <REPLACE>...] [FILES...]\n"
        "\n"
        "OPTIONS:\n"
        "    -e, --expr <FIND> <REPLACE>\n"
        "                            Add a find/replace expression (repeatable, applied sequentially)\n"
        "    -p, --preview, --dry-run, --diff\n"
        "                            Preview changes as unified diff without modifying files\n"
        "    -i, --in-place          Modify files in-place atomically (default for file args)\n"
        "    -b[SFX], --backup[=SFX] Create backup before in-place edit (default suffix: .bak)\n"
        "        --stdout            Write transformed file contents to stdout without modifying\n"
        "        --check             Do not modify files; exit 1 if any changes would be made\n"
        "    -F, -s, --fixed-strings, --string-mode\n"
        "                            Treat FIND and REPLACE as literal strings (SIMD fast path)\n"
        "    -f, --flags <FLAGS>     Regex/match flags: i (icase), m (multiline), s (dotall),\n"
        "                            w (whole-word), c (case-sensitive), e (no multiline)\n"
        "    -A, --across            Process input as a whole (allow cross-line matches)\n"
        "    -n, --max-replacements <N>\n"
        "                            Replace at most N matches per file (0 = unlimited)\n"
        "    -j, --threads <N>       Worker threads for multi-file processing (0 = auto)\n"
        "    -r, --recursive         Recursively walk directory arguments (skips .git & binaries)\n"
        "        --color <WHEN>      Colorize diff output: auto, always, never (default: auto)\n"
        "    -q, --quiet             Suppress preview and summary output\n"
        "    -V, --version           Print version information\n"
        "    -h, --help              Print help information\n"
        "\n"
        "REPLACEMENT TEMPLATES (regex mode):\n"
        "    $1, ${1}, ${name}, $0, $&, $$   Capture groups & literal '$'\n"
        "    \\U, \\L, \\u, \\l, \\E              Case conversion (upper/lower all/next, end)\n";
    (void)ag_write_all_fd(STDOUT_FILENO, usage, sizeof(usage) - 1);
}

static bool parse_size_arg(const char *s, size_t *out) {
    if (s == nullptr || *s == '\0' || *s == '-') {
        return false;
    }
    errno = 0;
    char *end = nullptr;
    unsigned long long v = strtoull(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0') {
        return false;
    }
    *out = (size_t)v;
    return true;
}

static bool parse_color_arg(const char *s, csd_color_mode_t *out) {
    if (strcmp(s, "auto") == 0) {
        *out = CSD_COLOR_AUTO;
        return true;
    }
    if (strcmp(s, "always") == 0) {
        *out = CSD_COLOR_ALWAYS;
        return true;
    }
    if (strcmp(s, "never") == 0) {
        *out = CSD_COLOR_NEVER;
        return true;
    }
    return false;
}

static bool resolve_color(csd_color_mode_t mode) {
    if (mode == CSD_COLOR_ALWAYS) {
        return true;
    }
    if (mode == CSD_COLOR_NEVER) {
        return false;
    }
    const char *no_color = getenv("NO_COLOR");
    if (no_color != nullptr && no_color[0] != '\0') {
        return false;
    }
    return isatty(STDOUT_FILENO) != 0;
}

static size_t detect_threads(size_t requested, size_t file_count) {
    if (file_count <= 1) {
        return 1;
    }
    size_t n = requested;
    if (n == 0) {
        long cpus = sysconf(_SC_NPROCESSORS_ONLN);
        n = cpus > 0 ? (size_t)cpus : 4;
        if (n > 16) {
            n = 16;
        }
    }
    if (n > file_count) {
        n = file_count;
    }
    return n == 0 ? 1 : n;
}

static int run_stdin(const csd_engine_t *engines, size_t engine_count, const csd_cli_opts_t *opts,
                     bool use_color) {
    if (!opts->preview && !opts->check) {
        size_t count = 0;
        char err_buf[256] = {};
        bool ok = (engine_count == 1)
                      ? csd_engine_stream_fd(&engines[0], STDIN_FILENO, STDOUT_FILENO, &count,
                                             err_buf, sizeof(err_buf))
                      : csd_engines_stream_fd(engines, engine_count, STDIN_FILENO, STDOUT_FILENO,
                                              &count, err_buf, sizeof(err_buf));
        if (!ok) {
            fprintf(stderr, "csd: %s\n", err_buf[0] != '\0' ? err_buf : "stream failed");
            return 2;
        }
        return 0;
    }

    ag_buf_t in_buf;
    ag_buf_t out_buf;
    ag_buf_t scratch_buf;
    ag_buf_init(&in_buf);
    ag_buf_init(&out_buf);
    ag_buf_init(&scratch_buf);

    if (!ag_read_all_fd(STDIN_FILENO, &in_buf)) {
        fprintf(stderr, "csd: failed to read stdin: %s\n", strerror(errno));
        ag_buf_destroy(&in_buf);
        return 2;
    }

    size_t count = 0;
    bool rep_ok = (engine_count == 1)
                      ? csd_engine_replace(&engines[0], nullptr, in_buf.data, in_buf.len, &out_buf,
                                           &count)
                      : csd_engines_replace(engines, engine_count, nullptr, in_buf.data, in_buf.len,
                                            &out_buf, &scratch_buf, &count);
    ag_buf_destroy(&scratch_buf);
    if (!rep_ok) {
        fprintf(stderr, "csd: replacement failed (out of memory)\n");
        ag_buf_destroy(&in_buf);
        ag_buf_destroy(&out_buf);
        return 2;
    }

    int exit_code = 0;
    if (opts->preview) {
        if (!opts->quiet && count > 0) {
            ag_buf_t diff_buf;
            ag_buf_init(&diff_buf);
            if (!csd_unified_diff("<stdin>", in_buf.data, in_buf.len, out_buf.data, out_buf.len, 3,
                                  use_color, &diff_buf)) {
                fprintf(stderr, "csd: diff failed (out of memory)\n");
                ag_buf_destroy(&diff_buf);
                ag_buf_destroy(&in_buf);
                ag_buf_destroy(&out_buf);
                return 2;
            }
            if (diff_buf.len > 0 && !ag_write_all_fd(STDOUT_FILENO, diff_buf.data, diff_buf.len)) {
                exit_code = 2;
            }
            ag_buf_destroy(&diff_buf);
            if (exit_code == 0) {
                printf("%zu replacement%s in <stdin>\n", count, count == 1 ? "" : "s");
            }
        }
        if (exit_code == 0 && opts->check && count > 0) {
            exit_code = 1;
        }
    } else if (opts->check) {
        if (!opts->quiet && count > 0) {
            printf("Would modify <stdin> (%zu replacement%s)\n", count, count == 1 ? "" : "s");
        }
        exit_code = count > 0 ? 1 : 0;
    } else {
        const char *src = count > 0 ? out_buf.data : in_buf.data;
        size_t slen = count > 0 ? out_buf.len : in_buf.len;
        if (slen > 0 && !ag_write_all_fd(STDOUT_FILENO, src, slen)) {
            fprintf(stderr, "csd: write stdout failed: %s\n", strerror(errno));
            exit_code = 2;
        }
    }

    ag_buf_destroy(&in_buf);
    ag_buf_destroy(&out_buf);
    return exit_code;
}

static bool push_expr_pair(csd_expr_pair_t **arr, size_t *len, size_t *cap, const char *find,
                           const char *repl) {
    if (*len == *cap) {
        size_t ncap = *cap == 0 ? 4 : *cap * 2;
        csd_expr_pair_t *na =
            (csd_expr_pair_t *)realloc(*arr, ncap * sizeof(csd_expr_pair_t));
        if (na == nullptr) {
            return false;
        }
        *arr = na;
        *cap = ncap;
    }
    (*arr)[*len].find = find;
    (*arr)[*len].repl = repl;
    (*len)++;
    return true;
}

static void destroy_engines(csd_engine_t *engines, size_t count) {
    if (engines == nullptr) {
        return;
    }
    for (size_t i = 0; i < count; ++i) {
        csd_engine_destroy(&engines[i]);
    }
    free(engines);
}

int main(int argc, char **argv) {
    ag_linux_widen_stdout_pipe();
    csd_cli_opts_t opts = {
        .color_mode = CSD_COLOR_AUTO,
    };

    const char **positionals = (const char **)malloc((size_t)(argc > 0 ? argc : 1) * sizeof(char *));
    if (positionals == nullptr) {
        fprintf(stderr, "csd: out of memory\n");
        return 2;
    }
    size_t pos_count = 0;
    csd_expr_pair_t *exprs = nullptr;
    size_t expr_count = 0;
    size_t expr_cap = 0;
    bool end_of_opts = false;

    for (int i = 1; i < argc; ++i) {
        const char *arg = argv[i];
        if (end_of_opts || arg[0] != '-' || arg[1] == '\0') {
            positionals[pos_count++] = arg;
            continue;
        }
        if (strcmp(arg, "--") == 0) {
            end_of_opts = true;
            continue;
        }
        if (arg[1] == '-') {
            // Long options
            if (strcmp(arg, "--help") == 0) {
                print_help();
                free(exprs);
                free(positionals);
                return 0;
            }
            if (strcmp(arg, "--version") == 0) {
                printf("csd %s\n", AGENTIC_VERSION);
                free(exprs);
                free(positionals);
                return 0;
            }
            if (strcmp(arg, "--expr") == 0) {
                if (i + 2 >= argc) {
                    fprintf(stderr, "csd: --expr requires two arguments: <FIND> <REPLACE>\n");
                    free(exprs);
                    free(positionals);
                    return 2;
                }
                const char *f = argv[++i];
                const char *r = argv[++i];
                if (!push_expr_pair(&exprs, &expr_count, &expr_cap, f, r)) {
                    fprintf(stderr, "csd: out of memory\n");
                    free(exprs);
                    free(positionals);
                    return 2;
                }
                continue;
            }
            if (strcmp(arg, "--backup") == 0) {
                opts.backup_suffix = ".bak";
                continue;
            }
            if (strncmp(arg, "--backup=", 9) == 0) {
                const char *sfx = arg + 9;
                if (!csd_validate_backup_suffix(sfx)) {
                    fprintf(stderr, "csd: invalid --backup suffix '%s'\n", sfx);
                    free(exprs);
                    free(positionals);
                    return 2;
                }
                opts.backup_suffix = sfx;
                continue;
            }
            if (strcmp(arg, "--preview") == 0 || strcmp(arg, "--dry-run") == 0 ||
                strcmp(arg, "--diff") == 0) {
                opts.preview = true;
                continue;
            }
            if (strcmp(arg, "--in-place") == 0) {
                opts.explicit_in_place = true;
                continue;
            }
            if (strcmp(arg, "--stdout") == 0) {
                opts.to_stdout = true;
                continue;
            }
            if (strcmp(arg, "--check") == 0) {
                opts.check = true;
                continue;
            }
            if (strcmp(arg, "--fixed-strings") == 0 || strcmp(arg, "--string-mode") == 0) {
                opts.compile.fixed_strings = true;
                continue;
            }
            if (strcmp(arg, "--across") == 0) {
                opts.compile.across = true;
                continue;
            }
            if (strcmp(arg, "--recursive") == 0) {
                opts.recursive = true;
                continue;
            }
            if (strcmp(arg, "--quiet") == 0) {
                opts.quiet = true;
                continue;
            }
            if (strcmp(arg, "--flags") == 0 || strncmp(arg, "--flags=", 8) == 0) {
                const char *val = arg[7] == '=' ? (arg + 8) : (i + 1 < argc ? argv[++i] : nullptr);
                char bad = '\0';
                if (val == nullptr || !csd_parse_flags(val, &opts.compile.flags, &bad)) {
                    if (val == nullptr) {
                        fprintf(stderr, "csd: --flags requires a value\n");
                    } else {
                        fprintf(stderr, "csd: unknown flag '%c' in --flags\n", bad);
                    }
                    free(exprs);
                    free(positionals);
                    return 2;
                }
                continue;
            }
            if (strcmp(arg, "--max-replacements") == 0 ||
                strncmp(arg, "--max-replacements=", 19) == 0) {
                const char *val =
                    arg[18] == '=' ? (arg + 19) : (i + 1 < argc ? argv[++i] : nullptr);
                if (!parse_size_arg(val, &opts.compile.max_replacements)) {
                    fprintf(stderr, "csd: invalid value for --max-replacements\n");
                    free(exprs);
                    free(positionals);
                    return 2;
                }
                continue;
            }
            if (strcmp(arg, "--threads") == 0 || strncmp(arg, "--threads=", 10) == 0) {
                const char *val = arg[9] == '=' ? (arg + 10) : (i + 1 < argc ? argv[++i] : nullptr);
                if (!parse_size_arg(val, &opts.threads)) {
                    fprintf(stderr, "csd: invalid value for --threads\n");
                    free(exprs);
                    free(positionals);
                    return 2;
                }
                continue;
            }
            if (strcmp(arg, "--color") == 0 || strncmp(arg, "--color=", 8) == 0) {
                const char *val = arg[7] == '=' ? (arg + 8) : (i + 1 < argc ? argv[++i] : nullptr);
                if (val == nullptr || !parse_color_arg(val, &opts.color_mode)) {
                    fprintf(stderr, "csd: --color must be auto, always, or never\n");
                    free(exprs);
                    free(positionals);
                    return 2;
                }
                continue;
            }
            fprintf(stderr, "csd: unknown option '%s'\n", arg);
            free(exprs);
            free(positionals);
            return 2;
        }

        // Short options (supporting bundling e.g. -Fp, -ri, -fi, -n5, -j4, -b.orig)
        for (size_t k = 1; arg[k] != '\0'; ++k) {
            char c = arg[k];
            switch (c) {
            case 'h':
                print_help();
                free(exprs);
                free(positionals);
                return 0;
            case 'V':
                printf("csd %s\n", AGENTIC_VERSION);
                free(exprs);
                free(positionals);
                return 0;
            case 'e': {
                const char *f = nullptr;
                const char *r = nullptr;
                if (arg[k + 1] != '\0') {
                    if (i + 1 >= argc) {
                        fprintf(stderr, "csd: -e requires two arguments: <FIND> <REPLACE>\n");
                        free(exprs);
                        free(positionals);
                        return 2;
                    }
                    f = arg + k + 1;
                    r = argv[++i];
                    k = strlen(arg) - 1;
                } else {
                    if (i + 2 >= argc) {
                        fprintf(stderr, "csd: -e requires two arguments: <FIND> <REPLACE>\n");
                        free(exprs);
                        free(positionals);
                        return 2;
                    }
                    f = argv[++i];
                    r = argv[++i];
                }
                if (!push_expr_pair(&exprs, &expr_count, &expr_cap, f, r)) {
                    fprintf(stderr, "csd: out of memory\n");
                    free(exprs);
                    free(positionals);
                    return 2;
                }
                break;
            }
            case 'b':
                if (arg[k + 1] != '\0') {
                    const char *sfx = arg + k + 1;
                    if (!csd_validate_backup_suffix(sfx)) {
                        fprintf(stderr, "csd: invalid -b suffix '%s'\n", sfx);
                        free(exprs);
                        free(positionals);
                        return 2;
                    }
                    opts.backup_suffix = sfx;
                    k = strlen(arg) - 1;
                } else {
                    opts.backup_suffix = ".bak";
                }
                break;
            case 'p':
                opts.preview = true;
                break;
            case 'i':
                opts.explicit_in_place = true;
                break;
            case 'F':
            case 's':
                opts.compile.fixed_strings = true;
                break;
            case 'A':
                opts.compile.across = true;
                break;
            case 'r':
                opts.recursive = true;
                break;
            case 'q':
                opts.quiet = true;
                break;
            case 'f': {
                const char *val =
                    arg[k + 1] != '\0' ? (arg + k + 1) : (i + 1 < argc ? argv[++i] : nullptr);
                char bad = '\0';
                if (val == nullptr || !csd_parse_flags(val, &opts.compile.flags, &bad)) {
                    if (val == nullptr) {
                        fprintf(stderr, "csd: -f requires a value\n");
                    } else {
                        fprintf(stderr, "csd: unknown flag '%c' in -f\n", bad);
                    }
                    free(exprs);
                    free(positionals);
                    return 2;
                }
                k = strlen(arg) - 1;
                break;
            }
            case 'n': {
                const char *val =
                    arg[k + 1] != '\0' ? (arg + k + 1) : (i + 1 < argc ? argv[++i] : nullptr);
                if (!parse_size_arg(val, &opts.compile.max_replacements)) {
                    fprintf(stderr, "csd: invalid value for -n\n");
                    free(exprs);
                    free(positionals);
                    return 2;
                }
                k = strlen(arg) - 1;
                break;
            }
            case 'j': {
                const char *val =
                    arg[k + 1] != '\0' ? (arg + k + 1) : (i + 1 < argc ? argv[++i] : nullptr);
                if (!parse_size_arg(val, &opts.threads)) {
                    fprintf(stderr, "csd: invalid value for -j\n");
                    free(exprs);
                    free(positionals);
                    return 2;
                }
                k = strlen(arg) - 1;
                break;
            }
            default:
                fprintf(stderr, "csd: unknown option '-%c'\n", c);
                free(exprs);
                free(positionals);
                return 2;
            }
        }
    }

    size_t file_arg_offset = 0;
    if (expr_count == 0) {
        if (pos_count < 2) {
            fprintf(stderr, "csd: expected <FIND> <REPLACE> [FILES...] (try --help)\n");
            free(exprs);
            free(positionals);
            return 2;
        }
        if (!push_expr_pair(&exprs, &expr_count, &expr_cap, positionals[0], positionals[1])) {
            fprintf(stderr, "csd: out of memory\n");
            free(exprs);
            free(positionals);
            return 2;
        }
        file_arg_offset = 2;
    }

    // Resolve output mode priority: preview/diff & check NEVER modify files
    if (opts.preview) {
        opts.out_mode = CSD_OUT_PREVIEW;
    } else if (opts.check) {
        opts.out_mode = CSD_OUT_CHECK;
    } else if (opts.to_stdout) {
        opts.out_mode = CSD_OUT_STDOUT;
    } else {
        opts.out_mode = CSD_OUT_IN_PLACE;
    }

    csd_engine_t *engines = (csd_engine_t *)calloc(expr_count, sizeof(csd_engine_t));
    if (engines == nullptr) {
        fprintf(stderr, "csd: out of memory\n");
        free(exprs);
        free(positionals);
        return 2;
    }

    char err_buf[512];
    for (size_t e = 0; e < expr_count; ++e) {
        err_buf[0] = '\0';
        if (!csd_engine_compile(&engines[e], exprs[e].find, strlen(exprs[e].find), exprs[e].repl,
                                strlen(exprs[e].repl), opts.compile, err_buf, sizeof(err_buf))) {
            fprintf(stderr, "csd: %s\n", err_buf);
            destroy_engines(engines, e);
            free(exprs);
            free(positionals);
            return 2;
        }
    }
    free(exprs);
    exprs = nullptr;

    bool use_color = resolve_color(opts.color_mode);
    size_t file_arg_count = pos_count - file_arg_offset;
    const char *const *file_args = positionals + file_arg_offset;

    // Stdin mode if no file args or single "-"
    if (file_arg_count == 0 || (file_arg_count == 1 && strcmp(file_args[0], "-") == 0)) {
        int rc = run_stdin(engines, expr_count, &opts, use_color);
        destroy_engines(engines, expr_count);
        free(positionals);
        return rc;
    }

    // Collect files (handling -r recursive directory walk)
    path_vec_t files = {};
    bool had_collect_err = false;
    if (!collect_files(file_args, file_arg_count, opts.recursive, &files, &had_collect_err)) {
        fprintf(stderr, "csd: out of memory while collecting files\n");
        path_vec_destroy(&files);
        destroy_engines(engines, expr_count);
        free(positionals);
        return 2;
    }
    free(positionals);

    if (files.len == 0) {
        path_vec_destroy(&files);
        destroy_engines(engines, expr_count);
        return had_collect_err ? 2 : 0;
    }

    // Bounded streaming stdout path (single or multi-file): emit directly in order with O(1) RSS
    if (opts.out_mode == CSD_OUT_STDOUT) {
        bool had_err = had_collect_err;
        for (size_t i = 0; i < files.len; ++i) {
            size_t count = 0;
            bool skipped_bin = false;
            err_buf[0] = '\0';
            bool ok = (expr_count == 1)
                          ? csd_process_file_fast_ex(&engines[0], files.items[i], CSD_FAST_STDOUT,
                                                     false, STDOUT_FILENO, opts.threads, nullptr,
                                                     &count, &skipped_bin, err_buf, sizeof(err_buf))
                          : csd_process_file_multi(engines, expr_count, nullptr, files.items[i],
                                                   CSD_FAST_STDOUT, false, STDOUT_FILENO, nullptr,
                                                   nullptr, nullptr, nullptr, &count, &skipped_bin,
                                                   err_buf, sizeof(err_buf));
            if (!ok) {
                fprintf(stderr, "csd: %s\n",
                        err_buf[0] != '\0' ? err_buf : "file processing failed");
                had_err = true;
            }
        }
        path_vec_destroy(&files);
        destroy_engines(engines, expr_count);
        return had_err ? 2 : 0;
    }

    // Fast single-file path: bounded 256 KiB streaming / 4-worker pread() ring for single-expr,
    // or single-pass streaming/in-memory for multi-expr.
    if (files.len == 1 && opts.out_mode != CSD_OUT_PREVIEW) {
        csd_fast_mode_t fmode =
            opts.out_mode == CSD_OUT_CHECK ? CSD_FAST_CHECK : CSD_FAST_IN_PLACE;
        const char *bak = (fmode == CSD_FAST_IN_PLACE) ? opts.backup_suffix : nullptr;
        size_t count = 0;
        bool skipped_bin = false;
        err_buf[0] = '\0';
        bool ok = (expr_count == 1)
                      ? csd_process_file_fast_ex(&engines[0], files.items[0], fmode, true,
                                                 STDOUT_FILENO, opts.threads, bak, &count,
                                                 &skipped_bin, err_buf, sizeof(err_buf))
                      : csd_process_file_multi(engines, expr_count, nullptr, files.items[0], fmode,
                                               true, STDOUT_FILENO, bak, nullptr, nullptr, nullptr,
                                               &count, &skipped_bin, err_buf, sizeof(err_buf));
        if (!ok) {
            fprintf(stderr, "csd: %s\n", err_buf[0] != '\0' ? err_buf : "file processing failed");
        } else if (opts.out_mode == CSD_OUT_CHECK && !opts.quiet && count > 0) {
            printf("Would modify %s (%zu replacement%s)\n", files.items[0], count,
                   count == 1 ? "" : "s");
        }
        path_vec_destroy(&files);
        destroy_engines(engines, expr_count);
        if (!ok || had_collect_err) {
            return 2;
        }
        if (opts.check && count > 0) {
            return 1;
        }
        return 0;
    }

    file_result_t *results = (file_result_t *)calloc(files.len, sizeof(file_result_t));
    if (results == nullptr) {
        fprintf(stderr, "csd: out of memory\n");
        path_vec_destroy(&files);
        destroy_engines(engines, expr_count);
        return 2;
    }

    work_pool_t pool = {
        .engines = engines,
        .engine_count = expr_count,
        .opts = &opts,
        .files = files.items,
        .file_count = files.len,
        .results = results,
        .use_color = use_color,
    };
    atomic_init(&pool.next_idx, 0);

    size_t nthreads = detect_threads(opts.threads, files.len);
    size_t total_modified = 0;
    size_t total_replacements = 0;
    size_t total_errors = had_collect_err ? 1 : 0;

    if (nthreads <= 1) {
        worker_arg_t wa = {.pool = &pool};
        (void)worker_main(&wa);
        total_modified = wa.files_modified;
        total_replacements = wa.total_replacements;
        total_errors += wa.error_count;
    } else {
        pthread_t *tids = (pthread_t *)malloc(nthreads * sizeof(pthread_t));
        void *wargs_raw = nullptr;
        int align_rc = posix_memalign(&wargs_raw, AG_CACHE_LINE, nthreads * sizeof(worker_arg_t));
        worker_arg_t *wargs = align_rc == 0 ? (worker_arg_t *)wargs_raw : nullptr;
        if (wargs != nullptr) {
            memset(wargs, 0, nthreads * sizeof(worker_arg_t));
        }
        if (tids == nullptr || wargs == nullptr) {
            free(tids);
            free(wargs);
            fprintf(stderr, "csd: out of memory\n");
            free(results);
            path_vec_destroy(&files);
            destroy_engines(engines, expr_count);
            return 2;
        }
        size_t spawned = 0;
        for (size_t t = 0; t < nthreads; ++t) {
            wargs[t].pool = &pool;
            if (pthread_create(&tids[t], nullptr, worker_main, &wargs[t]) != 0) {
                break;
            }
            spawned++;
        }
        if (spawned == 0) {
            worker_arg_t wa = {.pool = &pool};
            (void)worker_main(&wa);
            total_modified = wa.files_modified;
            total_replacements = wa.total_replacements;
            total_errors += wa.error_count;
        } else {
            for (size_t t = 0; t < spawned; ++t) {
                (void)pthread_join(tids[t], nullptr);
                total_modified += wargs[t].files_modified;
                total_replacements += wargs[t].total_replacements;
                total_errors += wargs[t].error_count;
            }
        }
        free(tids);
        free(wargs);
    }

    // Emit ordered output and errors
    bool write_failed = false;
    for (size_t i = 0; i < files.len; ++i) {
        file_result_t *res = &results[i];
        if (res->had_error && res->err_msg != nullptr) {
            fprintf(stderr, "csd: %s\n", res->err_msg);
        }
        if (res->out.len > 0 && !write_failed) {
            if (!ag_write_all_fd(STDOUT_FILENO, res->out.data, res->out.len)) {
                fprintf(stderr, "csd: write stdout failed: %s\n", strerror(errno));
                write_failed = true;
                total_errors++;
            }
        } else if (opts.out_mode == CSD_OUT_CHECK && !opts.quiet && res->replacements > 0) {
            printf("Would modify %s (%zu replacement%s)\n", files.items[i], res->replacements,
                   res->replacements == 1 ? "" : "s");
        }
        ag_buf_destroy(&res->out);
        free(res->err_msg);
    }

    if (opts.preview && !opts.quiet && !write_failed && total_replacements > 0) {
        printf("%zu replacement%s in %zu file%s\n", total_replacements,
               total_replacements == 1 ? "" : "s", total_modified, total_modified == 1 ? "" : "s");
    }

    free(results);
    path_vec_destroy(&files);
    destroy_engines(engines, expr_count);

    if (total_errors > 0) {
        return 2;
    }
    if (opts.check && total_replacements > 0) {
        return 1;
    }
    return 0;
}
