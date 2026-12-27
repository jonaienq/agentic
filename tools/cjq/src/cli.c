#include "cli.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <sys/stat.h>
#include <unistd.h>

static char *dup_cstr(const char *s) {
    size_t n = strlen(s);
    char *copy = (char *)malloc(n + 1);
    if (copy == nullptr) {
        return nullptr;
    }
    memcpy(copy, s, n + 1);
    return copy;
}

static bool read_filter_file(const char *path, char **out_buf, size_t *out_len) {
    int fd = -1;
    bool close_fd = false;
    if (strcmp(path, "-") == 0) {
        fd = STDIN_FILENO;
    } else {
        fd = open(path, O_RDONLY);
        if (fd < 0) {
            fprintf(stderr, "cjq: Could not open %s: %s\n", path, strerror(errno));
            return false;
        }
        close_fd = true;
    }

    size_t cap = 4096;
    struct stat st;
    if (fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0) {
        cap = (size_t)st.st_size + 1;
    }
    char *buf = (char *)malloc(cap);
    if (buf == nullptr) {
        if (close_fd) {
            close(fd);
        }
        fprintf(stderr, "cjq: out of memory reading %s\n", path);
        return false;
    }

    size_t len = 0;
    for (;;) {
        if (len + 1 >= cap) {
            size_t new_cap = cap * 2;
            if (new_cap < cap) {
                free(buf);
                if (close_fd) {
                    close(fd);
                }
                return false;
            }
            char *nb = (char *)realloc(buf, new_cap);
            if (nb == nullptr) {
                free(buf);
                if (close_fd) {
                    close(fd);
                }
                return false;
            }
            buf = nb;
            cap = new_cap;
        }
        ssize_t n = read(fd, buf + len, cap - 1 - len);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            fprintf(stderr, "cjq: Error reading %s: %s\n", path, strerror(errno));
            free(buf);
            if (close_fd) {
                close(fd);
            }
            return false;
        }
        if (n == 0) {
            break;
        }
        len += (size_t)n;
    }

    if (close_fd) {
        close(fd);
    }
    buf[len] = '\0';
    *out_buf = buf;
    *out_len = len;
    return true;
}

static bool push_str_vec(char ***vec, size_t *count, size_t *cap, const char *s) {
    if (*count == *cap) {
        size_t new_cap = (*cap == 0) ? 8 : (*cap * 2);
        char **nv = (char **)realloc(*vec, new_cap * sizeof(char *));
        if (nv == nullptr) {
            return false;
        }
        *vec = nv;
        *cap = new_cap;
    }
    char *copy = dup_cstr(s);
    if (copy == nullptr) {
        return false;
    }
    (*vec)[(*count)++] = copy;
    return true;
}

static bool push_arg_def(cjq_config_t *cfg, size_t *cap, cjq_arg_kind_t kind, const char *name,
                         const char *val) {
    if (cfg->arg_count == *cap) {
        size_t new_cap = (*cap == 0) ? 8 : (*cap * 2);
        cjq_arg_def_t *na = (cjq_arg_def_t *)realloc(cfg->args, new_cap * sizeof(cjq_arg_def_t));
        if (na == nullptr) {
            return false;
        }
        cfg->args = na;
        *cap = new_cap;
    }
    char *nc = dup_cstr(name);
    char *vc = dup_cstr(val);
    if (nc == nullptr || vc == nullptr) {
        free(nc);
        free(vc);
        return false;
    }
    cfg->args[cfg->arg_count++] = (cjq_arg_def_t){
        .kind = kind,
        .name = nc,
        .value = vc,
    };
    return true;
}

static bool parse_u32_range(const char *s, uint32_t min_v, uint32_t max_v, uint32_t *out) {
    if (s == nullptr || s[0] == '\0' || s[0] == '-' || s[0] == '+') {
        return false;
    }
    errno = 0;
    char *endp = nullptr;
    unsigned long v = strtoul(s, &endp, 10);
    if (errno != 0 || endp == s || *endp != '\0' || v < min_v || v > max_v) {
        return false;
    }
    *out = (uint32_t)v;
    return true;
}

static bool parse_indent_arg(const char *s, uint8_t *indent_out, bool *use_tab_out) {
    if (s == nullptr || s[0] == '\0') {
        return false;
    }
    bool neg = false;
    const char *p = s;
    if (*p == '-') {
        neg = true;
        p++;
    } else if (*p == '+') {
        p++;
    }
    if (*p < '0' || *p > '9') {
        return false;
    }
    unsigned long v = 0;
    while (*p != '\0') {
        if (*p < '0' || *p > '9') {
            return false;
        }
        if (v <= 8UL) {
            v = v * 10UL + (unsigned long)(*p - '0');
        }
        p++;
    }
    if (neg) {
        if (v == 0UL) {
            *indent_out = 0;
            *use_tab_out = false;
            return true;
        }
        if (v == 1UL) {
            *indent_out = 0;
            *use_tab_out = true;
            return true;
        }
        return false;
    }
    if (v > 7UL) {
        return false;
    }
    *indent_out = (uint8_t)v;
    *use_tab_out = false;
    return true;
}

int cjq_cli_parse(int argc, char **argv, cjq_config_t *cfg) {
    if (cfg == nullptr) {
        return 2;
    }
    *cfg = (cjq_config_t){};
    cfg->fmt.indent = 2;

    size_t files_cap = 0;
    size_t args_cap = 0;
    size_t pos_cap = 0;
    bool have_filter = false;
    bool after_ddash = false;
    bool args_mode = false;

    for (int i = 1; i < argc; ++i) {
        const char *arg = argv[i];

        if (args_mode && have_filter) {
            if (!push_str_vec(&cfg->pos_args, &cfg->pos_arg_count, &pos_cap, arg)) {
                fprintf(stderr, "cjq: out of memory\n");
                cjq_config_destroy(cfg);
                return 2;
            }
            continue;
        }

        if (!after_ddash && arg[0] == '-' && arg[1] != '\0') {
            if (strcmp(arg, "--") == 0) {
                after_ddash = true;
                continue;
            }
            if (!have_filter && (arg[1] == '.' || (arg[1] >= '0' && arg[1] <= '9'))) {
                // Negative filter expression such as `-.a`, `-.`, `-1`, `-0.5`
                goto handle_positional;
            }

            if (arg[1] == '-') {
                // Long option
                if (strcmp(arg, "--help") == 0) {
                    cfg->show_help = true;
                    return 0;
                }
                if (strcmp(arg, "--version") == 0) {
                    cfg->show_version = true;
                    return 0;
                }
                if (strcmp(arg, "--compact-output") == 0) {
                    cfg->compact = true;
                    continue;
                }
                if (strcmp(arg, "--raw-output") == 0) {
                    cfg->raw_output = true;
                    continue;
                }
                if (strcmp(arg, "--raw-output0") == 0) {
                    cfg->raw_output = true;
                    cfg->raw_output0 = true;
                    cfg->join_output = false;
                    continue;
                }
                if (strcmp(arg, "--join-output") == 0) {
                    cfg->raw_output = true;
                    cfg->join_output = true;
                    continue;
                }
                if (strcmp(arg, "--binary") == 0) {
                    continue;
                }
                if (strcmp(arg, "--sort-keys") == 0) {
                    cfg->sort_keys = true;
                    continue;
                }
                if (strcmp(arg, "--slurp") == 0) {
                    cfg->slurp = true;
                    continue;
                }
                if (strcmp(arg, "--raw-input") == 0) {
                    cfg->raw_input = true;
                    continue;
                }
                if (strcmp(arg, "--null-input") == 0) {
                    cfg->null_input = true;
                    continue;
                }
                if (strcmp(arg, "--stream") == 0) {
                    cfg->stream = true;
                    continue;
                }
                if (strcmp(arg, "--jsonc") == 0) {
                    cfg->jsonc = true;
                    continue;
                }
                if (strcmp(arg, "--inplace") == 0) {
                    cfg->inplace = true;
                    continue;
                }
                if (strcmp(arg, "--quiet") == 0) {
                    cfg->quiet = true;
                    continue;
                }
                if (strcmp(arg, "--exit-status") == 0) {
                    cfg->exit_status = true;
                    continue;
                }
                if (strcmp(arg, "--monochrome-output") == 0) {
                    cfg->monochrome = true;
                    cfg->force_color = false;
                    continue;
                }
                if (strcmp(arg, "--color-output") == 0) {
                    cfg->force_color = true;
                    cfg->monochrome = false;
                    continue;
                }
                if (strcmp(arg, "--tab") == 0) {
                    cfg->fmt.use_tab = true;
                    continue;
                }
                if (strcmp(arg, "--unbuffered") == 0) {
                    cfg->unbuffered = true;
                    continue;
                }
                if (strcmp(arg, "--args") == 0) {
                    args_mode = true;
                    cfg->pos_args_json = false;
                    continue;
                }
                if (strcmp(arg, "--jsonargs") == 0) {
                    args_mode = true;
                    cfg->pos_args_json = true;
                    continue;
                }
                if (strcmp(arg, "--indent") == 0 || strncmp(arg, "--indent=", 9) == 0) {
                    const char *val = (arg[8] == '=') ? (arg + 9) : nullptr;
                    if (val == nullptr) {
                        if (i + 1 >= argc) {
                            fprintf(stderr, "cjq: --indent requires an argument\n");
                            cjq_config_destroy(cfg);
                            return 2;
                        }
                        val = argv[++i];
                    }
                    uint8_t ind = 0;
                    bool tab = false;
                    if (!parse_indent_arg(val, &ind, &tab)) {
                        fprintf(stderr, "cjq: --indent takes a number between -1 and 7\n");
                        cjq_config_destroy(cfg);
                        return 2;
                    }
                    cfg->fmt.indent = ind;
                    cfg->fmt.use_tab = tab;
                    continue;
                }
                if (strcmp(arg, "--threads") == 0 || strncmp(arg, "--threads=", 10) == 0) {
                    const char *val = (arg[9] == '=') ? (arg + 10) : nullptr;
                    if (val == nullptr) {
                        if (i + 1 >= argc) {
                            fprintf(stderr, "cjq: --threads requires an argument\n");
                            cjq_config_destroy(cfg);
                            return 2;
                        }
                        val = argv[++i];
                    }
                    uint32_t n = 0;
                    if (!parse_u32_range(val, 0, 256, &n)) {
                        fprintf(stderr, "cjq: --threads takes a non-negative integer\n");
                        cjq_config_destroy(cfg);
                        return 2;
                    }
                    cfg->threads = n;
                    continue;
                }
                if (strcmp(arg, "--from-file") == 0 || strncmp(arg, "--from-file=", 12) == 0) {
                    const char *path = (arg[11] == '=') ? (arg + 12) : nullptr;
                    if (path == nullptr) {
                        if (i + 1 >= argc) {
                            fprintf(stderr, "cjq: --from-file requires a filename\n");
                            cjq_config_destroy(cfg);
                            return 2;
                        }
                        path = argv[++i];
                    }
                    free(cfg->filter);
                    cfg->filter = nullptr;
                    cfg->filter_len = 0;
                    if (!read_filter_file(path, &cfg->filter, &cfg->filter_len)) {
                        cjq_config_destroy(cfg);
                        return 2;
                    }
                    have_filter = true;
                    cfg->filter_from_file = true;
                    continue;
                }
                if (strcmp(arg, "--arg") == 0 || strcmp(arg, "--argjson") == 0 ||
                    strcmp(arg, "--slurpfile") == 0 || strcmp(arg, "--rawfile") == 0) {
                    if (i + 2 >= argc) {
                        fprintf(stderr, "cjq: %s takes two parameters (e.g. %s varname value)\n",
                                arg, arg);
                        cjq_config_destroy(cfg);
                        return 2;
                    }
                    cjq_arg_kind_t kind = CJQ_ARG_STR;
                    if (strcmp(arg, "--argjson") == 0) {
                        kind = CJQ_ARG_JSON;
                    } else if (strcmp(arg, "--slurpfile") == 0) {
                        kind = CJQ_ARG_SLURPFILE;
                    } else if (strcmp(arg, "--rawfile") == 0) {
                        kind = CJQ_ARG_RAWFILE;
                    }
                    const char *aname = argv[++i];
                    const char *aval = argv[++i];
                    if (!push_arg_def(cfg, &args_cap, kind, aname, aval)) {
                        fprintf(stderr, "cjq: out of memory\n");
                        cjq_config_destroy(cfg);
                        return 2;
                    }
                    continue;
                }

                fprintf(stderr, "cjq: Unknown option %s\n", arg);
                cjq_config_destroy(cfg);
                return 2;
            }

            // Short options (supports clustering like -cr, -rn, -eM, -fFILE)
            for (size_t j = 1; arg[j] != '\0'; ++j) {
                char ch = arg[j];
                switch (ch) {
                case 'c':
                    cfg->compact = true;
                    break;
                case 'r':
                    cfg->raw_output = true;
                    break;
                case 'j':
                    cfg->raw_output = true;
                    cfg->join_output = true;
                    break;
                case 'b':
                    break;
                case 'S':
                    cfg->sort_keys = true;
                    break;
                case 's':
                    cfg->slurp = true;
                    break;
                case 'R':
                    cfg->raw_input = true;
                    break;
                case 'n':
                    cfg->null_input = true;
                    break;
                case 'i':
                    cfg->inplace = true;
                    break;
                case 'q':
                    cfg->quiet = true;
                    break;
                case 'e':
                    cfg->exit_status = true;
                    break;
                case 'M':
                    cfg->monochrome = true;
                    cfg->force_color = false;
                    break;
                case 'C':
                    cfg->force_color = true;
                    cfg->monochrome = false;
                    break;
                case 'h':
                    cfg->show_help = true;
                    return 0;
                case 'V':
                    cfg->show_version = true;
                    return 0;
                case 'f': {
                    const char *path = nullptr;
                    if (arg[j + 1] != '\0') {
                        path = arg + j + 1;
                    } else {
                        if (i + 1 >= argc) {
                            fprintf(stderr, "cjq: -f requires a filename\n");
                            cjq_config_destroy(cfg);
                            return 2;
                        }
                        path = argv[++i];
                    }
                    free(cfg->filter);
                    cfg->filter = nullptr;
                    cfg->filter_len = 0;
                    if (!read_filter_file(path, &cfg->filter, &cfg->filter_len)) {
                        cjq_config_destroy(cfg);
                        return 2;
                    }
                    have_filter = true;
                    cfg->filter_from_file = true;
                    j = strlen(arg) - 1; // stop cluster loop
                    break;
                }
                default:
                    fprintf(stderr, "cjq: Unknown option -%c\n", ch);
                    cjq_config_destroy(cfg);
                    return 2;
                }
            }
            continue;
        }

        // Positional argument: filter first (unless -f already provided it), then files / pos_args
    handle_positional:
        if (!have_filter) {
            cfg->filter = dup_cstr(arg);
            if (cfg->filter == nullptr) {
                fprintf(stderr, "cjq: out of memory\n");
                cjq_config_destroy(cfg);
                return 2;
            }
            cfg->filter_len = strlen(arg);
            have_filter = true;
        } else if (args_mode) {
            if (!push_str_vec(&cfg->pos_args, &cfg->pos_arg_count, &pos_cap, arg)) {
                fprintf(stderr, "cjq: out of memory\n");
                cjq_config_destroy(cfg);
                return 2;
            }
        } else {
            if (!push_str_vec(&cfg->files, &cfg->file_count, &files_cap, arg)) {
                fprintf(stderr, "cjq: out of memory\n");
                cjq_config_destroy(cfg);
                return 2;
            }
        }
    }

    if (!have_filter) {
        cfg->filter = dup_cstr(".");
        if (cfg->filter == nullptr) {
            fprintf(stderr, "cjq: out of memory\n");
            cjq_config_destroy(cfg);
            return 2;
        }
        cfg->filter_len = 1;
    }

    if (cfg->inplace) {
        if (cfg->file_count == 0) {
            if (cfg->null_input) {
                fprintf(stderr,
                        "cjq: -i/--inplace cannot be used with --null-input without file arguments\n");
            } else {
                fprintf(stderr, "cjq: -i/--inplace requires at least one file argument\n");
            }
            cjq_config_destroy(cfg);
            return 2;
        }
        for (size_t i = 0; i < cfg->file_count; ++i) {
            if (strcmp(cfg->files[i], "-") == 0) {
                fprintf(stderr, "cjq: -i/--inplace cannot edit stdin ('-')\n");
                cjq_config_destroy(cfg);
                return 2;
            }
        }
    }

    // Finalize formatting options
    cfg->fmt.compact = cfg->compact;
    cfg->fmt.raw_output = cfg->raw_output;
    cfg->fmt.sort_keys = cfg->sort_keys;

    bool no_color_env = (getenv("NO_COLOR") != nullptr);
    if (cfg->force_color) {
        cfg->fmt.use_color = true;
    } else if (cfg->monochrome || cfg->inplace) {
        cfg->fmt.use_color = false;
    } else {
        cfg->fmt.use_color = (isatty(STDOUT_FILENO) != 0) && !cfg->raw_output && !no_color_env;
    }

    return 0;
}

void cjq_config_destroy(cjq_config_t *cfg) {
    if (cfg == nullptr) {
        return;
    }
    free(cfg->filter);
    for (size_t i = 0; i < cfg->file_count; ++i) {
        free(cfg->files[i]);
    }
    free(cfg->files);
    for (size_t i = 0; i < cfg->arg_count; ++i) {
        free(cfg->args[i].name);
        free(cfg->args[i].value);
    }
    free(cfg->args);
    for (size_t i = 0; i < cfg->pos_arg_count; ++i) {
        free(cfg->pos_args[i]);
    }
    free(cfg->pos_args);
    *cfg = (cjq_config_t){};
}

void cjq_cli_print_help(void) {
    fputs("cjq - ultra-fast SIMD-accelerated command-line JSON processor\n"
          "\n"
          "Usage:\n"
          "  cjq [options] <jq filter> [file...]\n"
          "  cjq [options] --args <jq filter> [strings...]\n"
          "  cjq [options] --jsonargs <jq filter> [JSON_TEXTS...]\n"
          "\n"
          "Options:\n"
          "  -c, --compact-output     compact instead of pretty-printed output\n"
          "  -r, --raw-output         output strings without escapes and quotes\n"
          "      --raw-output0        implies -r and output NUL after each output\n"
          "  -j, --join-output        implies -r and output without newline after each output\n"
          "  -b, --binary             accepted as a no-op (default binary-safe raw output)\n"
          "  -S, --sort-keys          sort keys of each object on output\n"
          "  -s, --slurp              read all inputs into an array and use it as single input\n"
          "  -R, --raw-input          read each line as string instead of JSON\n"
          "  -n, --null-input         use `null` as the single input value\n"
          "      --stream             parse input in stream fashion, outputting [path, leaf] arrays\n"
          "      --jsonc              accept JSONC input (// and /* */ comments, trailing commas)\n"
          "  -i, --inplace            edit regular file(s) in-place atomically\n"
          "  -q, --quiet              suppress normal stdout output (pairs with -e)\n"
          "  -e, --exit-status        set exit status code based on the output\n"
          "  -C, --color-output       colorize JSON output\n"
          "  -M, --monochrome-output  disable colored output\n"
          "      --tab                use tabs for indentation\n"
          "      --indent N           use N spaces for indentation (-1 for tabs, 0..7, default 2)\n"
          "      --unbuffered         flush output stream after each output\n"
          "  -f, --from-file FILE     load filter from FILE\n"
          "      --arg NAME VALUE     set variable $NAME to string VALUE\n"
          "      --argjson NAME VAL   set variable $NAME to JSON value VAL\n"
          "      --slurpfile NAME F   set variable $NAME to array of JSON values from file F\n"
          "      --rawfile NAME F     set variable $NAME to string contents of file F\n"
          "      --args               consume remaining arguments as positional string values\n"
          "      --jsonargs           consume remaining arguments as positional JSON values\n"
          "      --threads N          worker thread count for parallel NDJSON (0 = auto)\n"
          "  -h, --help               show this help message and exit\n"
          "  -V, --version            show version and exit\n",
          stdout);
}

void cjq_cli_print_version(void) {
    printf("cjq-%s\n", CJQ_VERSION);
}
