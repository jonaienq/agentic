#include "cyq.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct {
    const char *data;
    size_t len;
    ag_buf_t heap_buf;
    bool is_mmap;
} cyq_input_t;

typedef struct {
    mode_t mode;
    uid_t uid;
    gid_t gid;
    dev_t dev;
    ino_t ino;
    bool valid;
} cyq_file_meta_t;

static bool cyq_input_load(const char *fpath, bool is_stdin, bool nofollow, cyq_input_t *in,
                           cyq_file_meta_t *out_meta) {
    memset(in, 0, sizeof(*in));
    ag_buf_init(&in->heap_buf);
    if (out_meta != nullptr) {
        memset(out_meta, 0, sizeof(*out_meta));
        out_meta->mode = 0644;
    }
    if (!is_stdin) {
        int flags = O_RDONLY | O_CLOEXEC | (nofollow ? O_NOFOLLOW : 0);
        int fd = open(fpath, flags);
        if (fd < 0) return false;
        struct stat st;
        if (fstat(fd, &st) != 0) {
            int saved = errno;
            close(fd);
            errno = saved;
            return false;
        }
        if (nofollow && !S_ISREG(st.st_mode)) {
            close(fd);
            errno = S_ISDIR(st.st_mode) ? EISDIR : EINVAL;
            return false;
        }
        if (out_meta != nullptr) {
            out_meta->mode = st.st_mode & (mode_t)0777;
            out_meta->uid = st.st_uid;
            out_meta->gid = st.st_gid;
            out_meta->dev = st.st_dev;
            out_meta->ino = st.st_ino;
            out_meta->valid = S_ISREG(st.st_mode);
        }
        if (S_ISREG(st.st_mode) && st.st_size >= 4096) {
            void *p = mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
            if (p != MAP_FAILED) {
                close(fd);
                (void)madvise(p, (size_t)st.st_size, MADV_SEQUENTIAL);
#if defined(__linux__) && defined(MADV_HUGEPAGE)
                if ((size_t)st.st_size >= 2u * 1024u * 1024u) {
                    (void)madvise(p, (size_t)st.st_size, MADV_HUGEPAGE);
                }
#endif
                in->data = (const char *)p;
                in->len = (size_t)st.st_size;
                in->is_mmap = true;
                return true;
            }
            // Fall through and read from the already-opened fd (no TOCTOU / symlink re-open)
        }
        bool ok = ag_read_all_fd(fd, &in->heap_buf);
        int saved = errno;
        close(fd);
        errno = saved;
        if (!ok) return false;
        in->data = in->heap_buf.data != nullptr ? in->heap_buf.data : "";
        in->len = in->heap_buf.len;
        return true;
    }
    if (!ag_read_all_fd(STDIN_FILENO, &in->heap_buf)) return false;
    in->data = in->heap_buf.data != nullptr ? in->heap_buf.data : "";
    in->len = in->heap_buf.len;
    return true;
}

static void cyq_input_destroy(cyq_input_t *in) {
    if (in->is_mmap && in->data != nullptr && in->len > 0) {
        (void)munmap((void *)in->data, in->len);
    }
    ag_buf_destroy(&in->heap_buf);
    memset(in, 0, sizeof(*in));
}

static void print_help(void) {
    static const char usage[] =
        "cyq " AGENTIC_VERSION " — fast C23 YAML 1.2 / TOML 1.0 / JSON query, edit & convert CLI\n"
        "\n"
        "Usage:\n"
        "  cyq [OPTIONS] [EXPR] [FILE...]\n"
        "\n"
        "Options:\n"
        "  -p, --input-format FMT   Input format: auto|yaml|toml|json (default: auto)\n"
        "  -o, --output-format FMT  Output format: auto|yaml|toml|json|props (default: auto)\n"
        "  -j                       Shorthand for -o json\n"
        "  -y                       Shorthand for -o yaml\n"
        "  -r, --raw-output         Output raw strings without quotes\n"
        "  -c, --compact-output     Compact JSON output\n"
        "  -i, --inplace            Edit file(s) in-place atomically\n"
        "  -e, --exit-status        Exit 1 if last output is null/false or empty\n"
        "  -n, --null-input         Use null as input instead of reading files/stdin\n"
        "  -s, --slurp              Collect all input documents into an array\n"
        "  -d, --doc N              Select 0-based YAML document index N\n"
        "  -I, --indent N           Set indentation width 1..16 (default: 2)\n"
        "  -S, --sort-keys          Sort mapping keys on output\n"
        "  --arg NAME VALUE         Bind string variable $NAME to VALUE\n"
        "  --argjson NAME JSON      Bind variable $NAME to parsed JSON value\n"
        "  -V, --version            Print version and exit\n"
        "  -h, --help               Show this help and exit\n";
    (void)ag_write_all_fd(STDOUT_FILENO, usage, sizeof(usage) - 1);
}

static bool parse_fmt(const char *s, cyq_fmt_t *out, bool allow_props) {
    if (strcmp(s, "auto") == 0) { *out = CYQ_FMT_AUTO; return true; }
    if (strcmp(s, "yaml") == 0 || strcmp(s, "yml") == 0) { *out = CYQ_FMT_YAML; return true; }
    if (strcmp(s, "toml") == 0) { *out = CYQ_FMT_TOML; return true; }
    if (strcmp(s, "json") == 0 ||
        (!allow_props && (strcmp(s, "jsonl") == 0 || strcmp(s, "ndjson") == 0))) {
        *out = CYQ_FMT_JSON;
        return true;
    }
    if (allow_props && (strcmp(s, "props") == 0 || strcmp(s, "properties") == 0)) {
        *out = CYQ_FMT_PROPS;
        return true;
    }
    return false;
}

static bool parse_input_docs(ag_arena_t *arena, const char *data, size_t len, cyq_fmt_t fmt,
                             cyq_val_list_t *docs, cyq_err_t *err) {
    if (fmt == CYQ_FMT_JSON) {
        return cyq_parse_json_docs(arena, data, len, docs, err);
    }
    if (fmt == CYQ_FMT_TOML) {
        cyq_val_t *v = cyq_parse_toml(arena, data, len, err);
        if (v == nullptr) return false;
        return cyq_list_push(docs, v);
    }
    return cyq_parse_yaml(arena, data, len, docs, err);
}

static bool parse_indent(const char *v, int *out) {
    if (v == nullptr || v[0] < '0' || v[0] > '9') return false;
    char *ep = nullptr;
    errno = 0;
    long long n = strtoll(v, &ep, 10);
    if (errno != 0 || ep == v || *ep != '\0' || n < 1 || n > 16) return false;
    *out = (int)n;
    return true;
}

static bool is_valid_var_name(const char *s) {
    if (s == nullptr || s[0] == '\0') return false;
    unsigned char c0 = (unsigned char)s[0];
    if (!((c0 >= 'A' && c0 <= 'Z') || (c0 >= 'a' && c0 <= 'z') || c0 == '_')) return false;
    for (size_t i = 1; s[i] != '\0'; ++i) {
        unsigned char c = (unsigned char)s[i];
        if (!((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') ||
              c == '_')) {
            return false;
        }
    }
    return true;
}

typedef struct {
    const char *name;
    const char *raw_val;
    bool is_json;
} cli_var_spec_t;

typedef struct {
    cli_var_spec_t inline_specs[8];
    cli_var_spec_t *specs;
    cyq_var_t inline_vars[8];
    cyq_var_t *vars;
    size_t len;
    size_t cap;
    bool specs_heap;
    bool vars_heap;
} cli_var_bag_t;

static void cli_var_bag_init(cli_var_bag_t *bag) {
    memset(bag, 0, sizeof(*bag));
    bag->specs = bag->inline_specs;
    bag->vars = bag->inline_vars;
    bag->cap = 8;
}

static void cli_var_bag_destroy(cli_var_bag_t *bag) {
    if (bag->specs_heap) free(bag->specs);
    if (bag->vars_heap) free(bag->vars);
    bag->specs = nullptr;
    bag->vars = nullptr;
    bag->len = 0;
    bag->cap = 0;
    bag->specs_heap = false;
    bag->vars_heap = false;
}

static bool cli_var_bag_push(cli_var_bag_t *bag, const char *name, const char *raw_val,
                             bool is_json) {
    // Override earlier binding with the same name
    for (size_t i = 0; i < bag->len; ++i) {
        if (strcmp(bag->specs[i].name, name) == 0) {
            bag->specs[i].raw_val = raw_val;
            bag->specs[i].is_json = is_json;
            return true;
        }
    }
    if (bag->len == bag->cap) {
        size_t ncap = bag->cap * 2;
        cli_var_spec_t *ns = (cli_var_spec_t *)malloc(ncap * sizeof(cli_var_spec_t));
        if (ns == nullptr) return false;
        memcpy(ns, bag->specs, bag->len * sizeof(cli_var_spec_t));
        if (bag->specs_heap) free(bag->specs);
        bag->specs = ns;
        bag->specs_heap = true;
        bag->cap = ncap;
    }
    bag->specs[bag->len++] = (cli_var_spec_t){
        .name = name,
        .raw_val = raw_val,
        .is_json = is_json,
    };
    return true;
}

static bool cli_var_bag_bind(cli_var_bag_t *bag, ag_arena_t *arena, cyq_err_t *err) {
    if (bag->len == 0) return true;
    if (bag->len > 8) {
        cyq_var_t *nv = (cyq_var_t *)malloc(bag->len * sizeof(cyq_var_t));
        if (nv == nullptr) {
            cyq_err_set(err, 0, 0, "out of memory");
            return false;
        }
        bag->vars = nv;
        bag->vars_heap = true;
    }
    for (size_t i = 0; i < bag->len; ++i) {
        const cli_var_spec_t *sp = &bag->specs[i];
        cyq_val_t *v = nullptr;
        if (sp->is_json) {
            v = cyq_parse_json(arena, sp->raw_val, strlen(sp->raw_val), err);
            if (v == nullptr) {
                char detail[192];
                snprintf(detail, sizeof(detail), "%s", err->msg);
                cyq_err_set(err, 0, 0, "invalid JSON for --argjson '%s': %s", sp->name, detail);
                return false;
            }
        } else {
            v = cyq_val_str_cstr(arena, sp->raw_val);
            if (v == nullptr) {
                cyq_err_set(err, 0, 0, "out of memory");
                return false;
            }
        }
        bag->vars[i] = (cyq_var_t){
            .name = sp->name,
            .name_len = strlen(sp->name),
            .val = v,
        };
    }
    return true;
}

static bool write_atomic_inplace(const char *path, const cyq_file_meta_t *orig, const char *data,
                                 size_t len, cyq_err_t *err) {
    struct stat st;
    if (lstat(path, &st) != 0) {
        cyq_err_set(err, 0, 0, "cannot stat '%s': %s", path, strerror(errno));
        return false;
    }
    if (S_ISLNK(st.st_mode)) {
        cyq_err_set(err, 0, 0, "refusing to edit symlink '%s' in-place", path);
        return false;
    }
    if (!S_ISREG(st.st_mode)) {
        cyq_err_set(err, 0, 0, "cannot edit non-regular file '%s' in-place", path);
        return false;
    }
    if (orig != nullptr && orig->valid && (st.st_dev != orig->dev || st.st_ino != orig->ino)) {
        cyq_err_set(err, 0, 0, "refusing to edit '%s': file identity changed", path);
        return false;
    }
    // Strip SUID, SGID, and sticky bits; preserve only rwxrwxrwx permission bits
    mode_t mode = (orig != nullptr ? orig->mode : (st.st_mode & (mode_t)0777)) & (mode_t)0777;

    static const char k_suffix[] = ".cyq.tmp.XXXXXX";
    const char *slash = strrchr(path, '/');
    size_t dir_len = (slash != nullptr) ? (size_t)(slash - path + 1) : 0;
    size_t tmpl_size = 0;
    if (ckd_add(&tmpl_size, dir_len, sizeof(k_suffix))) {
        cyq_err_set(err, 0, 0, "temp path too long for '%s'", path);
        return false;
    }
    char *tmpl = (char *)malloc(tmpl_size);
    if (tmpl == nullptr) {
        cyq_err_set(err, 0, 0, "out of memory");
        return false;
    }
    if (dir_len > 0) {
        memcpy(tmpl, path, dir_len);
    }
    memcpy(tmpl + dir_len, k_suffix, sizeof(k_suffix));

    int fd = mkstemp(tmpl);
    if (fd < 0) {
        cyq_err_set(err, 0, 0, "cannot create temp file for '%s': %s", path, strerror(errno));
        free(tmpl);
        return false;
    }
    (void)fcntl(fd, F_SETFD, FD_CLOEXEC);

    if (!ag_write_all_fd(fd, data, len)) {
        int saved = errno;
        close(fd);
        unlink(tmpl);
        free(tmpl);
        cyq_err_set(err, 0, 0, "write error for '%s': %s", path, strerror(saved));
        return false;
    }
    // Best-effort ownership preservation (before fchmod so permission bits stay exact)
    if (orig != nullptr && orig->valid) {
        (void)fchown(fd, orig->uid, orig->gid);
    }
    // Deferred fchmod: keep temp file 0600 until all data is written
    if (fchmod(fd, mode) != 0) {
        int saved = errno;
        close(fd);
        unlink(tmpl);
        free(tmpl);
        cyq_err_set(err, 0, 0, "chmod failed for '%s': %s", path, strerror(saved));
        return false;
    }
    if (close(fd) != 0) {
        int saved = errno;
        unlink(tmpl);
        free(tmpl);
        cyq_err_set(err, 0, 0, "close failed for '%s': %s", path, strerror(saved));
        return false;
    }
    struct stat st2;
    if (lstat(path, &st2) != 0 || !S_ISREG(st2.st_mode)) {
        int saved = (errno != 0) ? errno : EINVAL;
        unlink(tmpl);
        free(tmpl);
        cyq_err_set(err, 0, 0, "refusing to replace non-regular file '%s': %s", path,
                    strerror(saved));
        return false;
    }
    if (orig != nullptr && orig->valid &&
        (st2.st_dev != orig->dev || st2.st_ino != orig->ino)) {
        unlink(tmpl);
        free(tmpl);
        cyq_err_set(err, 0, 0, "refusing to replace '%s': file identity changed", path);
        return false;
    }
    if (rename(tmpl, path) != 0) {
        int saved = errno;
        unlink(tmpl);
        free(tmpl);
        cyq_err_set(err, 0, 0, "rename failed for '%s': %s", path, strerror(saved));
        return false;
    }
    free(tmpl);
    return true;
}

static void print_err(const char *ctx, const cyq_err_t *err) {
    if (err->line > 0) {
        fprintf(stderr, "cyq: %s:%zu:%zu: %s\n", ctx, err->line, err->col, err->msg);
    } else {
        fprintf(stderr, "cyq: %s: %s\n", ctx, err->msg);
    }
}

int main(int argc, char **argv) {
    cyq_fmt_t in_fmt = CYQ_FMT_AUTO;
    cyq_fmt_t out_fmt = CYQ_FMT_AUTO;
    bool raw_output = false;
    bool compact = false;
    bool inplace = false;
    bool exit_status = false;
    bool null_input = false;
    bool slurp = false;
    bool sort_keys = false;
    int indent = 2;
    bool explicit_indent = false;
    int64_t doc_idx = -1;

    cli_var_bag_t var_bag;
    cli_var_bag_init(&var_bag);

    const char **pos_args = (const char **)malloc((size_t)(argc + 1) * sizeof(const char *));
    if (pos_args == nullptr) {
        fprintf(stderr, "cyq: out of memory\n");
        cli_var_bag_destroy(&var_bag);
        return 2;
    }
    int npos = 0;

    bool stop_opts = false;
    for (int i = 1; i < argc; ++i) {
        const char *arg = argv[i];
        if (!stop_opts && strcmp(arg, "--") == 0) {
            stop_opts = true;
            continue;
        }
        if (!stop_opts && arg[0] == '-' && arg[1] != '\0') {
            if (arg[1] == '-') {
                if (strcmp(arg, "--help") == 0) {
                    print_help();
                    cli_var_bag_destroy(&var_bag);
                    free(pos_args);
                    return 0;
                }
                if (strcmp(arg, "--version") == 0) {
                    printf("cyq %s\n", AGENTIC_VERSION);
                    cli_var_bag_destroy(&var_bag);
                    free(pos_args);
                    return 0;
                }
                if (strcmp(arg, "--raw-output") == 0) { raw_output = true; continue; }
                if (strcmp(arg, "--compact-output") == 0) { compact = true; continue; }
                if (strcmp(arg, "--inplace") == 0) { inplace = true; continue; }
                if (strcmp(arg, "--exit-status") == 0) { exit_status = true; continue; }
                if (strcmp(arg, "--null-input") == 0) { null_input = true; continue; }
                if (strcmp(arg, "--slurp") == 0) { slurp = true; continue; }
                if (strcmp(arg, "--sort-keys") == 0) { sort_keys = true; continue; }
                if (strcmp(arg, "--input-format") == 0 ||
                    strncmp(arg, "--input-format=", 15) == 0) {
                    const char *v = arg[14] == '=' ? arg + 15 : (++i < argc ? argv[i] : nullptr);
                    if (v == nullptr || !parse_fmt(v, &in_fmt, false)) {
                        fprintf(stderr, "cyq: invalid input format '%s'\n", v ? v : "");
                        cli_var_bag_destroy(&var_bag);
                        free(pos_args);
                        return 2;
                    }
                    continue;
                }
                if (strcmp(arg, "--output-format") == 0 ||
                    strncmp(arg, "--output-format=", 16) == 0) {
                    const char *v = arg[15] == '=' ? arg + 16 : (++i < argc ? argv[i] : nullptr);
                    if (v == nullptr || !parse_fmt(v, &out_fmt, true)) {
                        fprintf(stderr, "cyq: invalid output format '%s'\n", v ? v : "");
                        cli_var_bag_destroy(&var_bag);
                        free(pos_args);
                        return 2;
                    }
                    continue;
                }
                if (strcmp(arg, "--indent") == 0 || strncmp(arg, "--indent=", 9) == 0) {
                    const char *v = arg[8] == '=' ? arg + 9 : (++i < argc ? argv[i] : nullptr);
                    if (!parse_indent(v, &indent)) {
                        fprintf(stderr, "cyq: invalid --indent '%s' (must be 1..16)\n",
                                v ? v : "");
                        cli_var_bag_destroy(&var_bag);
                        free(pos_args);
                        return 2;
                    }
                    explicit_indent = true;
                    continue;
                }
                if (strcmp(arg, "--arg") == 0 || strcmp(arg, "--argjson") == 0) {
                    bool is_json = (arg[5] != '\0');
                    if (i + 2 >= argc) {
                        fprintf(stderr, "cyq: %s requires NAME and %s\n", arg,
                                is_json ? "JSON" : "VALUE");
                        cli_var_bag_destroy(&var_bag);
                        free(pos_args);
                        return 2;
                    }
                    const char *vname = argv[++i];
                    const char *vval = argv[++i];
                    if (!is_valid_var_name(vname)) {
                        fprintf(stderr, "cyq: invalid variable name '%s' for %s\n", vname, arg);
                        cli_var_bag_destroy(&var_bag);
                        free(pos_args);
                        return 2;
                    }
                    if (!cli_var_bag_push(&var_bag, vname, vval, is_json)) {
                        fprintf(stderr, "cyq: out of memory\n");
                        cli_var_bag_destroy(&var_bag);
                        free(pos_args);
                        return 2;
                    }
                    continue;
                }
                if (strcmp(arg, "--doc") == 0 || strncmp(arg, "--doc=", 6) == 0) {
                    const char *v = arg[5] == '=' ? arg + 6 : (++i < argc ? argv[i] : nullptr);
                    if (v == nullptr) {
                        fprintf(stderr, "cyq: --doc requires an integer index\n");
                        cli_var_bag_destroy(&var_bag);
                        free(pos_args);
                        return 2;
                    }
                    char *ep = nullptr;
                    errno = 0;
                    long long n = strtoll(v, &ep, 10);
                    if (errno != 0 || ep == v || *ep != '\0' || n < 0) {
                        fprintf(stderr, "cyq: invalid --doc index '%s'\n", v);
                        cli_var_bag_destroy(&var_bag);
                        free(pos_args);
                        return 2;
                    }
                    doc_idx = (int64_t)n;
                    continue;
                }
                fprintf(stderr, "cyq: unknown option '%s'\n", arg);
                cli_var_bag_destroy(&var_bag);
                free(pos_args);
                return 2;
            }

            // Short flags (can be bundled like -rcj or -p json)
            for (size_t j = 1; arg[j] != '\0'; ++j) {
                char f = arg[j];
                switch (f) {
                case 'h': print_help(); cli_var_bag_destroy(&var_bag); free(pos_args); return 0;
                case 'V':
                    printf("cyq %s\n", AGENTIC_VERSION);
                    cli_var_bag_destroy(&var_bag);
                    free(pos_args);
                    return 0;
                case 'r': raw_output = true; break;
                case 'c': compact = true; break;
                case 'i': inplace = true; break;
                case 'e': exit_status = true; break;
                case 'n': null_input = true; break;
                case 's': slurp = true; break;
                case 'S': sort_keys = true; break;
                case 'j': out_fmt = CYQ_FMT_JSON; break;
                case 'y': out_fmt = CYQ_FMT_YAML; break;
                case 'I': {
                    const char *v = arg[j + 1] != '\0' ? arg + j + 1
                                                       : (++i < argc ? argv[i] : nullptr);
                    if (!parse_indent(v, &indent)) {
                        fprintf(stderr, "cyq: invalid -I indent '%s' (must be 1..16)\n",
                                v ? v : "");
                        cli_var_bag_destroy(&var_bag);
                        free(pos_args);
                        return 2;
                    }
                    explicit_indent = true;
                    j = strlen(arg) - 1;
                    break;
                }
                case 'p': {
                    const char *v = arg[j + 1] != '\0' ? arg + j + 1
                                                       : (++i < argc ? argv[i] : nullptr);
                    if (v == nullptr || !parse_fmt(v, &in_fmt, false)) {
                        fprintf(stderr, "cyq: invalid input format '%s'\n", v ? v : "");
                        cli_var_bag_destroy(&var_bag);
                        free(pos_args);
                        return 2;
                    }
                    j = strlen(arg) - 1;
                    break;
                }
                case 'o': {
                    const char *v = arg[j + 1] != '\0' ? arg + j + 1
                                                       : (++i < argc ? argv[i] : nullptr);
                    if (v == nullptr || !parse_fmt(v, &out_fmt, true)) {
                        fprintf(stderr, "cyq: invalid output format '%s'\n", v ? v : "");
                        cli_var_bag_destroy(&var_bag);
                        free(pos_args);
                        return 2;
                    }
                    j = strlen(arg) - 1;
                    break;
                }
                case 'd': {
                    const char *v = arg[j + 1] != '\0' ? arg + j + 1
                                                       : (++i < argc ? argv[i] : nullptr);
                    if (v == nullptr) {
                        fprintf(stderr, "cyq: -d requires an integer index\n");
                        cli_var_bag_destroy(&var_bag);
                        free(pos_args);
                        return 2;
                    }
                    char *ep = nullptr;
                    errno = 0;
                    long long n = strtoll(v, &ep, 10);
                    if (errno != 0 || ep == v || *ep != '\0' || n < 0) {
                        fprintf(stderr, "cyq: invalid -d index '%s'\n", v);
                        cli_var_bag_destroy(&var_bag);
                        free(pos_args);
                        return 2;
                    }
                    doc_idx = (int64_t)n;
                    j = strlen(arg) - 1;
                    break;
                }
                default:
                    fprintf(stderr, "cyq: unknown option '-%c'\n", f);
                    cli_var_bag_destroy(&var_bag);
                    free(pos_args);
                    return 2;
                }
            }
            continue;
        }
        pos_args[npos++] = arg;
    }

    const char *expr_str = ".";
    const char **files = nullptr;
    int nfiles = 0;

    if (npos == 1) {
        if (!null_input && strcmp(pos_args[0], "-") == 0) {
            files = &pos_args[0];
            nfiles = 1;
        } else if (!null_input && strcmp(pos_args[0], ".") != 0) {
            struct stat st;
            if (stat(pos_args[0], &st) == 0 && S_ISREG(st.st_mode)) {
                files = &pos_args[0];
                nfiles = 1;
            } else {
                expr_str = pos_args[0];
            }
        } else {
            expr_str = pos_args[0];
        }
    } else if (npos >= 2) {
        expr_str = pos_args[0];
        files = &pos_args[1];
        nfiles = npos - 1;
    }

    if (inplace && (nfiles == 0 || null_input)) {
        fprintf(stderr, "cyq: -i/--inplace requires at least one file argument\n");
        cli_var_bag_destroy(&var_bag);
        free(pos_args);
        return 2;
    }

    ag_arena_t arena;
    ag_arena_init(&arena, 4096);

    cyq_err_t err = {};
    if (!cli_var_bag_bind(&var_bag, &arena, &err)) {
        print_err("arg", &err);
        ag_arena_destroy(&arena);
        cli_var_bag_destroy(&var_bag);
        free(pos_args);
        return 2;
    }
    const cyq_var_t *vars = var_bag.len > 0 ? var_bag.vars : nullptr;
    size_t nvars = var_bag.len;

    cyq_expr_t *expr = cyq_query_compile(&arena, expr_str, strlen(expr_str), &err);
    if (expr == nullptr) {
        print_err("expr", &err);
        ag_arena_destroy(&arena);
        cli_var_bag_destroy(&var_bag);
        free(pos_args);
        return 2;
    }

    int exit_code = 0;
    bool last_truthy = false;
    bool any_emitted = false;

    cyq_path_seg_t fp_segs[16];
    size_t fp_nsegs = 0;
    bool is_dotted_path = cyq_query_extract_dotted_path(expr, fp_segs, 16, &fp_nsegs);

    cyq_simple_edit_t simple_edit = {};
    bool has_simple_edit =
        inplace && cyq_query_extract_simple_edit(&arena, expr, vars, nvars, &simple_edit);

    if (null_input) {
        cyq_val_list_t results;
        cyq_list_init(&results);
        if (!cyq_query_eval_vars(&arena, expr, cyq_val_null(&arena), vars, nvars, &results,
                                 &err)) {
            print_err("eval", &err);
            cyq_list_destroy(&results);
            ag_arena_destroy(&arena);
            cli_var_bag_destroy(&var_bag);
            free(pos_args);
            return 2;
        }
        cyq_emit_opts_t eo = {
            .format = out_fmt != CYQ_FMT_AUTO ? out_fmt : (compact ? CYQ_FMT_JSON : CYQ_FMT_YAML),
            .raw_output = raw_output,
            .compact = compact,
            .sort_keys = sort_keys,
            .indent = indent,
        };
        ag_buf_t out;
        ag_buf_init(&out);
        if (!cyq_emit_docs(&results, &eo, &out, &err)) {
            print_err("emit", &err);
            ag_buf_destroy(&out);
            cyq_list_destroy(&results);
            ag_arena_destroy(&arena);
            cli_var_bag_destroy(&var_bag);
            free(pos_args);
            return 2;
        }
        if (out.len > 0 && !ag_write_all_fd(STDOUT_FILENO, out.data, out.len)) {
            exit_code = 2;
        }
        if (results.len > 0) {
            any_emitted = true;
            last_truthy = cyq_val_truthy(results.items[results.len - 1]);
        }
        ag_buf_destroy(&out);
        cyq_list_destroy(&results);
    } else if (slurp) {
        cyq_val_t *slurp_arr = cyq_val_array(&arena);
        cyq_fmt_t detected_fmt = CYQ_FMT_YAML;
        bool have_fmt = false;

        int loop_n = nfiles > 0 ? nfiles : 1;
        cyq_input_t *slurp_inputs = (cyq_input_t *)calloc((size_t)loop_n, sizeof(cyq_input_t));
        if (slurp_inputs == nullptr) {
            fprintf(stderr, "cyq: out of memory\n");
            ag_arena_destroy(&arena);
            cli_var_bag_destroy(&var_bag);
            free(pos_args);
            return 2;
        }
        int loaded_n = 0;
        for (int fi = 0; fi < loop_n; ++fi) {
            const char *fpath = nfiles > 0 ? files[fi] : "-";
            bool is_stdin = strcmp(fpath, "-") == 0;
            cyq_input_t *inp = &slurp_inputs[fi];
            if (!cyq_input_load(fpath, is_stdin, false, inp, nullptr)) {
                fprintf(stderr, "cyq: cannot read '%s': %s\n", is_stdin ? "<stdin>" : fpath,
                        strerror(errno));
                for (int k = 0; k < loaded_n; ++k) cyq_input_destroy(&slurp_inputs[k]);
                free(slurp_inputs);
                ag_arena_destroy(&arena);
                cli_var_bag_destroy(&var_bag);
                free(pos_args);
                return 2;
            }
            loaded_n++;
            if (inp->len >= 32768) {
                size_t bsz = inp->len / 2;
                if (bsz < 65536) bsz = 65536;
                if (bsz > 2u * 1024u * 1024u) bsz = 2u * 1024u * 1024u;
                if (bsz > arena.default_block_size) arena.default_block_size = bsz;
            }
            cyq_fmt_t f = in_fmt;
            if (f == CYQ_FMT_AUTO && !is_stdin) f = cyq_detect_fmt_path(fpath);
            if (f == CYQ_FMT_AUTO) f = cyq_detect_fmt_content(inp->data, inp->len);
            if (!have_fmt) {
                detected_fmt = f;
                have_fmt = true;
            }
            cyq_val_list_t docs;
            cyq_list_init(&docs);
            if (!parse_input_docs(&arena, inp->data, inp->len, f, &docs, &err)) {
                print_err(is_stdin ? "<stdin>" : fpath, &err);
                cyq_list_destroy(&docs);
                for (int k = 0; k < loaded_n; ++k) cyq_input_destroy(&slurp_inputs[k]);
                free(slurp_inputs);
                ag_arena_destroy(&arena);
                cli_var_bag_destroy(&var_bag);
                free(pos_args);
                return 2;
            }
            for (size_t di = 0; di < docs.len; ++di) {
                if (doc_idx >= 0 && (int64_t)di != doc_idx) continue;
                (void)cyq_arr_push(&arena, slurp_arr, docs.items[di]);
            }
            cyq_list_destroy(&docs);
        }

        cyq_val_list_t results;
        cyq_list_init(&results);
        if (!cyq_query_eval_vars(&arena, expr, slurp_arr, vars, nvars, &results, &err)) {
            print_err("eval", &err);
            cyq_list_destroy(&results);
            for (int k = 0; k < loaded_n; ++k) cyq_input_destroy(&slurp_inputs[k]);
            free(slurp_inputs);
            ag_arena_destroy(&arena);
            cli_var_bag_destroy(&var_bag);
            free(pos_args);
            return 2;
        }
        cyq_emit_opts_t eo = {
            .format = out_fmt != CYQ_FMT_AUTO ? out_fmt : detected_fmt,
            .raw_output = raw_output,
            .compact = compact,
            .sort_keys = sort_keys,
            .indent = indent,
        };
        ag_buf_t out;
        ag_buf_init(&out);
        if (!cyq_emit_docs(&results, &eo, &out, &err)) {
            print_err("emit", &err);
            ag_buf_destroy(&out);
            cyq_list_destroy(&results);
            for (int k = 0; k < loaded_n; ++k) cyq_input_destroy(&slurp_inputs[k]);
            free(slurp_inputs);
            ag_arena_destroy(&arena);
            cli_var_bag_destroy(&var_bag);
            free(pos_args);
            return 2;
        }
        if (out.len > 0 && !ag_write_all_fd(STDOUT_FILENO, out.data, out.len)) {
            exit_code = 2;
        }
        if (results.len > 0) {
            any_emitted = true;
            last_truthy = cyq_val_truthy(results.items[results.len - 1]);
        }
        ag_buf_destroy(&out);
        cyq_list_destroy(&results);
        for (int k = 0; k < loaded_n; ++k) cyq_input_destroy(&slurp_inputs[k]);
        free(slurp_inputs);
    } else {
        int loop_n = nfiles > 0 ? nfiles : 1;
        ag_buf_t stdout_buf;
        ag_buf_init(&stdout_buf);

        for (int fi = 0; fi < loop_n; ++fi) {
            const char *fpath = nfiles > 0 ? files[fi] : "-";
            bool is_stdin = strcmp(fpath, "-") == 0;
            if (inplace && is_stdin) {
                fprintf(stderr, "cyq: cannot use -i/--inplace with stdin\n");
                ag_buf_destroy(&stdout_buf);
                ag_arena_destroy(&arena);
                cli_var_bag_destroy(&var_bag);
                free(pos_args);
                return 2;
            }
            cyq_input_t inp;
            cyq_file_meta_t orig_meta = {};
            if (!cyq_input_load(fpath, is_stdin, inplace, &inp, &orig_meta)) {
                fprintf(stderr, "cyq: cannot read '%s': %s\n", is_stdin ? "<stdin>" : fpath,
                        strerror(errno));
                cyq_input_destroy(&inp);
                ag_buf_destroy(&stdout_buf);
                ag_arena_destroy(&arena);
                cli_var_bag_destroy(&var_bag);
                free(pos_args);
                return 2;
            }
            cyq_fmt_t f = in_fmt;
            if (f == CYQ_FMT_AUTO && !is_stdin) f = cyq_detect_fmt_path(fpath);
            if (f == CYQ_FMT_AUTO) f = cyq_detect_fmt_content(inp.data, inp.len);

            cyq_emit_opts_t eo = {
                .format = out_fmt != CYQ_FMT_AUTO ? out_fmt : f,
                .raw_output = raw_output,
                .compact = compact,
                .sort_keys = sort_keys,
                .indent = indent,
            };

            // Surgical comment- & blank-line-preserving span-patching fast path for -i YAML edits
            if (inplace && f == CYQ_FMT_YAML && eo.format == CYQ_FMT_YAML && !sort_keys &&
                !raw_output && !compact && !explicit_indent && has_simple_edit) {
                ag_buf_t fbuf;
                ag_buf_init(&fbuf);
                cyq_fp_status_t pst = cyq_fast_path_yaml_inplace_patch(
                    inp.data, inp.len, &simple_edit, doc_idx, &fbuf, &err);
                if (pst == CYQ_FP_HANDLED) {
                    if (!write_atomic_inplace(fpath, &orig_meta,
                                              fbuf.data != nullptr ? fbuf.data : "", fbuf.len,
                                              &err)) {
                        print_err(fpath, &err);
                        ag_buf_destroy(&fbuf);
                        cyq_input_destroy(&inp);
                        ag_buf_destroy(&stdout_buf);
                        ag_arena_destroy(&arena);
                        cli_var_bag_destroy(&var_bag);
                        free(pos_args);
                        return 2;
                    }
                    ag_buf_destroy(&fbuf);
                    any_emitted = true;
                    last_truthy = true;
                    cyq_input_destroy(&inp);
                    continue;
                }
                ag_buf_destroy(&fbuf);
                if (pst == CYQ_FP_ERROR) {
                    print_err(fpath, &err);
                    cyq_input_destroy(&inp);
                    ag_buf_destroy(&stdout_buf);
                    ag_arena_destroy(&arena);
                    cli_var_bag_destroy(&var_bag);
                    free(pos_args);
                    return 2;
                }
                // CYQ_FP_FALLBACK: fall through cleanly to full DOM emit
            }

            // Zero-DOM streaming fast path for pure dotted-key path reads on YAML & TOML
            if (!inplace && is_dotted_path && (f == CYQ_FMT_YAML || f == CYQ_FMT_TOML)) {
                if (fi > 0 && stdout_buf.len > 0 &&
                    (eo.format == CYQ_FMT_YAML || eo.format == CYQ_FMT_AUTO) && !raw_output) {
                    (void)ag_buf_append(&stdout_buf, "---\n", 4);
                }
                size_t saved_len = stdout_buf.len;
                bool fp_any = false;
                bool fp_truthy = false;
                cyq_fp_status_t st =
                    (f == CYQ_FMT_YAML)
                        ? cyq_fast_path_yaml(inp.data, inp.len, expr, fp_segs, fp_nsegs, doc_idx,
                                             &eo, &stdout_buf, &fp_any, &fp_truthy, &err)
                        : cyq_fast_path_toml(inp.data, inp.len, fp_segs, fp_nsegs, &eo,
                                             &stdout_buf, &fp_any, &fp_truthy, &err);
                if (st == CYQ_FP_HANDLED) {
                    if (fp_any) {
                        any_emitted = true;
                        last_truthy = fp_truthy;
                    }
                    cyq_input_destroy(&inp);
                    continue;
                }
                if (st == CYQ_FP_ERROR) {
                    print_err(is_stdin ? "<stdin>" : fpath, &err);
                    cyq_input_destroy(&inp);
                    ag_buf_destroy(&stdout_buf);
                    ag_arena_destroy(&arena);
                    cli_var_bag_destroy(&var_bag);
                    free(pos_args);
                    return 2;
                }
                // CYQ_FP_FALLBACK: roll back any partial output and run standard path
                stdout_buf.len = saved_len;
            }

            // Streaming doc-by-doc full-DOM YAML evaluation for non-inplace multi-doc files (low RSS)
            if (!inplace && f == CYQ_FMT_YAML && inp.len >= 32768) {
                if (fi > 0 && stdout_buf.len > 0 &&
                    (eo.format == CYQ_FMT_YAML || eo.format == CYQ_FMT_AUTO) && !raw_output) {
                    (void)ag_buf_append(&stdout_buf, "---\n", 4);
                }
                bool st_any = false;
                bool st_truthy = false;
                if (!cyq_stream_yaml_eval_vars(inp.data, inp.len, expr, vars, nvars, doc_idx, &eo,
                                               &stdout_buf, &st_any, &st_truthy, &err)) {
                    print_err(is_stdin ? "<stdin>" : fpath, &err);
                    cyq_input_destroy(&inp);
                    ag_buf_destroy(&stdout_buf);
                    ag_arena_destroy(&arena);
                    cli_var_bag_destroy(&var_bag);
                    free(pos_args);
                    return 2;
                }
                if (st_any) {
                    any_emitted = true;
                    last_truthy = st_truthy;
                }
                cyq_input_destroy(&inp);
                continue;
            }

            if (inp.len >= 32768) {
                size_t bsz = inp.len / 2;
                if (bsz < 65536) bsz = 65536;
                if (bsz > 2u * 1024u * 1024u) bsz = 2u * 1024u * 1024u;
                if (bsz > arena.default_block_size) arena.default_block_size = bsz;
            }

            cyq_val_list_t docs;
            cyq_list_init(&docs);
            if (!parse_input_docs(&arena, inp.data, inp.len, f, &docs, &err)) {
                print_err(is_stdin ? "<stdin>" : fpath, &err);
                cyq_list_destroy(&docs);
                cyq_input_destroy(&inp);
                ag_buf_destroy(&stdout_buf);
                ag_arena_destroy(&arena);
                cli_var_bag_destroy(&var_bag);
                free(pos_args);
                return 2;
            }

            cyq_val_list_t results;
            cyq_list_init(&results);
            for (size_t di = 0; di < docs.len; ++di) {
                if (doc_idx >= 0 && (int64_t)di != doc_idx) {
                    if (inplace) {
                        (void)cyq_list_push(&results, docs.items[di]);
                    }
                    continue;
                }
                if (!cyq_query_eval_vars(&arena, expr, docs.items[di], vars, nvars, &results,
                                         &err)) {
                    print_err(is_stdin ? "<stdin>" : fpath, &err);
                    cyq_list_destroy(&results);
                    cyq_list_destroy(&docs);
                    cyq_input_destroy(&inp);
                    ag_buf_destroy(&stdout_buf);
                    ag_arena_destroy(&arena);
                    cli_var_bag_destroy(&var_bag);
                    free(pos_args);
                    return 2;
                }
            }
            cyq_list_destroy(&docs);

            if (results.len > 0) {
                any_emitted = true;
                last_truthy = cyq_val_truthy(results.items[results.len - 1]);
            }

            if (inplace) {
                ag_buf_t fbuf;
                ag_buf_init(&fbuf);
                if (!cyq_emit_docs(&results, &eo, &fbuf, &err) ||
                    !write_atomic_inplace(fpath, &orig_meta,
                                          fbuf.data != nullptr ? fbuf.data : "", fbuf.len, &err)) {
                    print_err(fpath, &err);
                    ag_buf_destroy(&fbuf);
                    cyq_list_destroy(&results);
                    cyq_input_destroy(&inp);
                    ag_buf_destroy(&stdout_buf);
                    ag_arena_destroy(&arena);
                    cli_var_bag_destroy(&var_bag);
                    free(pos_args);
                    return 2;
                }
                ag_buf_destroy(&fbuf);
            } else {
                if (fi > 0 && stdout_buf.len > 0 && results.len > 0 &&
                    (eo.format == CYQ_FMT_YAML || eo.format == CYQ_FMT_AUTO) && !raw_output) {
                    (void)ag_buf_append(&stdout_buf, "---\n", 4);
                }
                if (!cyq_emit_docs(&results, &eo, &stdout_buf, &err)) {
                    print_err(is_stdin ? "<stdin>" : fpath, &err);
                    cyq_list_destroy(&results);
                    cyq_input_destroy(&inp);
                    ag_buf_destroy(&stdout_buf);
                    ag_arena_destroy(&arena);
                    cli_var_bag_destroy(&var_bag);
                    free(pos_args);
                    return 2;
                }
            }
            cyq_list_destroy(&results);
#if AG_FAST_EXIT_ALLOWED
            if (loop_n > 1 || inplace) {
                cyq_input_destroy(&inp);
            }
#else
            cyq_input_destroy(&inp);
#endif
        }

        if (!inplace && stdout_buf.len > 0) {
            if (!ag_write_all_fd(STDOUT_FILENO, stdout_buf.data, stdout_buf.len)) {
                exit_code = 2;
            }
        }
#if !AG_FAST_EXIT_ALLOWED
        ag_buf_destroy(&stdout_buf);
#endif
    }

    if (exit_code == 0 && exit_status) {
        if (!any_emitted || !last_truthy) {
            exit_code = 1;
        }
    }

#if AG_FAST_EXIT_ALLOWED
    _exit(exit_code);
#else
    ag_arena_destroy(&arena);
    cli_var_bag_destroy(&var_bag);
    free(pos_args);
    return exit_code;
#endif
}
