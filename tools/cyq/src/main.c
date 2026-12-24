#include "cyq.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <unistd.h>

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
        "  -S, --sort-keys          Sort mapping keys on output\n"
        "  -V, --version            Print version and exit\n"
        "  -h, --help               Show this help and exit\n";
    (void)ag_write_all_fd(STDOUT_FILENO, usage, sizeof(usage) - 1);
}

static bool parse_fmt(const char *s, cyq_fmt_t *out, bool allow_props) {
    if (strcmp(s, "auto") == 0) { *out = CYQ_FMT_AUTO; return true; }
    if (strcmp(s, "yaml") == 0 || strcmp(s, "yml") == 0) { *out = CYQ_FMT_YAML; return true; }
    if (strcmp(s, "toml") == 0) { *out = CYQ_FMT_TOML; return true; }
    if (strcmp(s, "json") == 0) { *out = CYQ_FMT_JSON; return true; }
    if (allow_props && (strcmp(s, "props") == 0 || strcmp(s, "properties") == 0)) {
        *out = CYQ_FMT_PROPS;
        return true;
    }
    return false;
}

static bool parse_input_docs(ag_arena_t *arena, const char *data, size_t len, cyq_fmt_t fmt,
                             cyq_val_list_t *docs, cyq_err_t *err) {
    if (fmt == CYQ_FMT_JSON) {
        cyq_val_t *v = cyq_parse_json(arena, data, len, err);
        if (v == nullptr) return false;
        return cyq_list_push(docs, v);
    }
    if (fmt == CYQ_FMT_TOML) {
        cyq_val_t *v = cyq_parse_toml(arena, data, len, err);
        if (v == nullptr) return false;
        return cyq_list_push(docs, v);
    }
    return cyq_parse_yaml(arena, data, len, docs, err);
}

static bool write_atomic_inplace(const char *path, const char *data, size_t len, cyq_err_t *err) {
    struct stat st;
    if (stat(path, &st) != 0) {
        cyq_err_set(err, 0, 0, "cannot stat '%s': %s", path, strerror(errno));
        return false;
    }
    mode_t mode = st.st_mode & 07777;

    const char *slash = strrchr(path, '/');
    ag_buf_t tmpl;
    ag_buf_init(&tmpl);
    bool ok = true;
    if (slash != nullptr) {
        ok = ag_buf_append(&tmpl, path, (size_t)(slash - path + 1));
    }
    if (ok) ok = ag_buf_append_str(&tmpl, ".cyq.tmp.XXXXXX");
    if (!ok) {
        ag_buf_destroy(&tmpl);
        cyq_err_set(err, 0, 0, "out of memory");
        return false;
    }

    int fd = mkstemp(tmpl.data);
    if (fd < 0) {
        cyq_err_set(err, 0, 0, "cannot create temp file for '%s': %s", path, strerror(errno));
        ag_buf_destroy(&tmpl);
        return false;
    }

    if (!ag_write_all_fd(fd, data, len)) {
        int saved = errno;
        close(fd);
        unlink(tmpl.data);
        ag_buf_destroy(&tmpl);
        cyq_err_set(err, 0, 0, "write error for '%s': %s", path, strerror(saved));
        return false;
    }
    if (fchmod(fd, mode) != 0) {
        int saved = errno;
        close(fd);
        unlink(tmpl.data);
        ag_buf_destroy(&tmpl);
        cyq_err_set(err, 0, 0, "chmod failed for '%s': %s", path, strerror(saved));
        return false;
    }
    if (close(fd) != 0) {
        int saved = errno;
        unlink(tmpl.data);
        ag_buf_destroy(&tmpl);
        cyq_err_set(err, 0, 0, "close failed for '%s': %s", path, strerror(saved));
        return false;
    }
    if (rename(tmpl.data, path) != 0) {
        int saved = errno;
        unlink(tmpl.data);
        ag_buf_destroy(&tmpl);
        cyq_err_set(err, 0, 0, "rename failed for '%s': %s", path, strerror(saved));
        return false;
    }
    ag_buf_destroy(&tmpl);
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
    int64_t doc_idx = -1;

    const char **pos_args = (const char **)malloc((size_t)(argc + 1) * sizeof(const char *));
    if (pos_args == nullptr) {
        fprintf(stderr, "cyq: out of memory\n");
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
                    free(pos_args);
                    return 0;
                }
                if (strcmp(arg, "--version") == 0) {
                    printf("cyq %s\n", AGENTIC_VERSION);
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
                        free(pos_args);
                        return 2;
                    }
                    continue;
                }
                if (strcmp(arg, "--doc") == 0 || strncmp(arg, "--doc=", 6) == 0) {
                    const char *v = arg[5] == '=' ? arg + 6 : (++i < argc ? argv[i] : nullptr);
                    if (v == nullptr) {
                        fprintf(stderr, "cyq: --doc requires an integer index\n");
                        free(pos_args);
                        return 2;
                    }
                    char *ep = nullptr;
                    errno = 0;
                    long long n = strtoll(v, &ep, 10);
                    if (errno != 0 || ep == v || *ep != '\0' || n < 0) {
                        fprintf(stderr, "cyq: invalid --doc index '%s'\n", v);
                        free(pos_args);
                        return 2;
                    }
                    doc_idx = (int64_t)n;
                    continue;
                }
                fprintf(stderr, "cyq: unknown option '%s'\n", arg);
                free(pos_args);
                return 2;
            }

            // Short flags (can be bundled like -rcj or -p json)
            for (size_t j = 1; arg[j] != '\0'; ++j) {
                char f = arg[j];
                switch (f) {
                case 'h': print_help(); free(pos_args); return 0;
                case 'V': printf("cyq %s\n", AGENTIC_VERSION); free(pos_args); return 0;
                case 'r': raw_output = true; break;
                case 'c': compact = true; break;
                case 'i': inplace = true; break;
                case 'e': exit_status = true; break;
                case 'n': null_input = true; break;
                case 's': slurp = true; break;
                case 'S': sort_keys = true; break;
                case 'j': out_fmt = CYQ_FMT_JSON; break;
                case 'y': out_fmt = CYQ_FMT_YAML; break;
                case 'p': {
                    const char *v = arg[j + 1] != '\0' ? arg + j + 1
                                                       : (++i < argc ? argv[i] : nullptr);
                    if (v == nullptr || !parse_fmt(v, &in_fmt, false)) {
                        fprintf(stderr, "cyq: invalid input format '%s'\n", v ? v : "");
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
                        free(pos_args);
                        return 2;
                    }
                    char *ep = nullptr;
                    errno = 0;
                    long long n = strtoll(v, &ep, 10);
                    if (errno != 0 || ep == v || *ep != '\0' || n < 0) {
                        fprintf(stderr, "cyq: invalid -d index '%s'\n", v);
                        free(pos_args);
                        return 2;
                    }
                    doc_idx = (int64_t)n;
                    j = strlen(arg) - 1;
                    break;
                }
                default:
                    fprintf(stderr, "cyq: unknown option '-%c'\n", f);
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
        free(pos_args);
        return 2;
    }

    ag_arena_t arena;
    ag_arena_init(&arena, 65536);

    cyq_err_t err = {};
    cyq_expr_t *expr = cyq_query_compile(&arena, expr_str, strlen(expr_str), &err);
    if (expr == nullptr) {
        print_err("expr", &err);
        ag_arena_destroy(&arena);
        free(pos_args);
        return 2;
    }

    int exit_code = 0;
    cyq_val_t *last_emitted = nullptr;
    bool any_emitted = false;

    if (null_input) {
        cyq_val_list_t results;
        cyq_list_init(&results);
        if (!cyq_query_eval(&arena, expr, cyq_val_null(&arena), &results, &err)) {
            print_err("eval", &err);
            cyq_list_destroy(&results);
            ag_arena_destroy(&arena);
            free(pos_args);
            return 2;
        }
        cyq_emit_opts_t eo = {
            .format = out_fmt != CYQ_FMT_AUTO ? out_fmt : (compact ? CYQ_FMT_JSON : CYQ_FMT_YAML),
            .raw_output = raw_output,
            .compact = compact,
            .sort_keys = sort_keys,
            .indent = 2,
        };
        ag_buf_t out;
        ag_buf_init(&out);
        if (!cyq_emit_docs(&results, &eo, &out, &err)) {
            print_err("emit", &err);
            ag_buf_destroy(&out);
            cyq_list_destroy(&results);
            ag_arena_destroy(&arena);
            free(pos_args);
            return 2;
        }
        if (out.len > 0 && !ag_write_all_fd(STDOUT_FILENO, out.data, out.len)) {
            exit_code = 2;
        }
        if (results.len > 0) {
            any_emitted = true;
            last_emitted = results.items[results.len - 1];
        }
        ag_buf_destroy(&out);
        cyq_list_destroy(&results);
    } else if (slurp) {
        cyq_val_t *slurp_arr = cyq_val_array(&arena);
        cyq_fmt_t detected_fmt = CYQ_FMT_YAML;
        bool have_fmt = false;

        int loop_n = nfiles > 0 ? nfiles : 1;
        for (int fi = 0; fi < loop_n; ++fi) {
            const char *fpath = nfiles > 0 ? files[fi] : "-";
            bool is_stdin = strcmp(fpath, "-") == 0;
            ag_buf_t raw;
            ag_buf_init(&raw);
            bool rok = is_stdin ? ag_read_all_fd(STDIN_FILENO, &raw) : ag_read_file(fpath, &raw);
            if (!rok) {
                fprintf(stderr, "cyq: cannot read '%s': %s\n", is_stdin ? "<stdin>" : fpath,
                        strerror(errno));
                ag_buf_destroy(&raw);
                ag_arena_destroy(&arena);
                free(pos_args);
                return 2;
            }
            cyq_fmt_t f = in_fmt;
            if (f == CYQ_FMT_AUTO && !is_stdin) f = cyq_detect_fmt_path(fpath);
            if (f == CYQ_FMT_AUTO) f = cyq_detect_fmt_content(raw.data, raw.len);
            if (!have_fmt) {
                detected_fmt = f;
                have_fmt = true;
            }
            cyq_val_list_t docs;
            cyq_list_init(&docs);
            if (!parse_input_docs(&arena, raw.data, raw.len, f, &docs, &err)) {
                print_err(is_stdin ? "<stdin>" : fpath, &err);
                cyq_list_destroy(&docs);
                ag_buf_destroy(&raw);
                ag_arena_destroy(&arena);
                free(pos_args);
                return 2;
            }
            for (size_t di = 0; di < docs.len; ++di) {
                if (doc_idx >= 0 && (int64_t)di != doc_idx) continue;
                (void)cyq_arr_push(&arena, slurp_arr, docs.items[di]);
            }
            cyq_list_destroy(&docs);
            ag_buf_destroy(&raw);
        }

        cyq_val_list_t results;
        cyq_list_init(&results);
        if (!cyq_query_eval(&arena, expr, slurp_arr, &results, &err)) {
            print_err("eval", &err);
            cyq_list_destroy(&results);
            ag_arena_destroy(&arena);
            free(pos_args);
            return 2;
        }
        cyq_emit_opts_t eo = {
            .format = out_fmt != CYQ_FMT_AUTO ? out_fmt : detected_fmt,
            .raw_output = raw_output,
            .compact = compact,
            .sort_keys = sort_keys,
            .indent = 2,
        };
        ag_buf_t out;
        ag_buf_init(&out);
        if (!cyq_emit_docs(&results, &eo, &out, &err)) {
            print_err("emit", &err);
            ag_buf_destroy(&out);
            cyq_list_destroy(&results);
            ag_arena_destroy(&arena);
            free(pos_args);
            return 2;
        }
        if (out.len > 0 && !ag_write_all_fd(STDOUT_FILENO, out.data, out.len)) {
            exit_code = 2;
        }
        if (results.len > 0) {
            any_emitted = true;
            last_emitted = results.items[results.len - 1];
        }
        ag_buf_destroy(&out);
        cyq_list_destroy(&results);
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
                free(pos_args);
                return 2;
            }
            ag_buf_t raw;
            ag_buf_init(&raw);
            bool rok = is_stdin ? ag_read_all_fd(STDIN_FILENO, &raw) : ag_read_file(fpath, &raw);
            if (!rok) {
                fprintf(stderr, "cyq: cannot read '%s': %s\n", is_stdin ? "<stdin>" : fpath,
                        strerror(errno));
                ag_buf_destroy(&raw);
                ag_buf_destroy(&stdout_buf);
                ag_arena_destroy(&arena);
                free(pos_args);
                return 2;
            }
            cyq_fmt_t f = in_fmt;
            if (f == CYQ_FMT_AUTO && !is_stdin) f = cyq_detect_fmt_path(fpath);
            if (f == CYQ_FMT_AUTO) f = cyq_detect_fmt_content(raw.data, raw.len);

            cyq_val_list_t docs;
            cyq_list_init(&docs);
            if (!parse_input_docs(&arena, raw.data, raw.len, f, &docs, &err)) {
                print_err(is_stdin ? "<stdin>" : fpath, &err);
                cyq_list_destroy(&docs);
                ag_buf_destroy(&raw);
                ag_buf_destroy(&stdout_buf);
                ag_arena_destroy(&arena);
                free(pos_args);
                return 2;
            }
            ag_buf_destroy(&raw);

            cyq_val_list_t results;
            cyq_list_init(&results);
            for (size_t di = 0; di < docs.len; ++di) {
                if (doc_idx >= 0 && (int64_t)di != doc_idx) {
                    if (inplace) {
                        (void)cyq_list_push(&results, docs.items[di]);
                    }
                    continue;
                }
                if (!cyq_query_eval(&arena, expr, docs.items[di], &results, &err)) {
                    print_err(is_stdin ? "<stdin>" : fpath, &err);
                    cyq_list_destroy(&results);
                    cyq_list_destroy(&docs);
                    ag_buf_destroy(&stdout_buf);
                    ag_arena_destroy(&arena);
                    free(pos_args);
                    return 2;
                }
            }
            cyq_list_destroy(&docs);

            if (results.len > 0) {
                any_emitted = true;
                last_emitted = results.items[results.len - 1];
            }

            cyq_emit_opts_t eo = {
                .format = out_fmt != CYQ_FMT_AUTO ? out_fmt : f,
                .raw_output = raw_output,
                .compact = compact,
                .sort_keys = sort_keys,
                .indent = 2,
            };

            if (inplace) {
                ag_buf_t fbuf;
                ag_buf_init(&fbuf);
                if (!cyq_emit_docs(&results, &eo, &fbuf, &err) ||
                    !write_atomic_inplace(fpath, fbuf.data != nullptr ? fbuf.data : "", fbuf.len,
                                          &err)) {
                    print_err(fpath, &err);
                    ag_buf_destroy(&fbuf);
                    cyq_list_destroy(&results);
                    ag_buf_destroy(&stdout_buf);
                    ag_arena_destroy(&arena);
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
                    ag_buf_destroy(&stdout_buf);
                    ag_arena_destroy(&arena);
                    free(pos_args);
                    return 2;
                }
            }
            cyq_list_destroy(&results);
        }

        if (!inplace && stdout_buf.len > 0) {
            if (!ag_write_all_fd(STDOUT_FILENO, stdout_buf.data, stdout_buf.len)) {
                exit_code = 2;
            }
        }
        ag_buf_destroy(&stdout_buf);
    }

    if (exit_code == 0 && exit_status) {
        if (!any_emitted || !cyq_val_truthy(last_emitted)) {
            exit_code = 1;
        }
    }

#if AG_FAST_EXIT_ALLOWED
    _exit(exit_code);
#else
    ag_arena_destroy(&arena);
    free(pos_args);
    return exit_code;
#endif
}
