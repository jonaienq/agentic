#include "csort.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void print_usage(FILE *fp) {
    fputs(
        "csort " AGENTIC_VERSION " — high-speed parallel radix + introsort line sorter\n"
        "\n"
        "Usage: csort [OPTIONS] [FILE...]\n"
        "\n"
        "Ordering:\n"
        "  -b, --ignore-leading-blanks  Ignore leading blanks\n"
        "  -d, --dictionary-order       Consider only blanks and alphanumeric characters\n"
        "  -f, --ignore-case            Fold lower case to upper case characters\n"
        "  -g, --general-numeric-sort   Compare according to general numerical value\n"
        "  -h, --human-numeric-sort     Compare human readable numbers (e.g. 2K 1G)\n"
        "  -M, --month-sort             Compare (unknown) < 'JAN' < ... < 'DEC'\n"
        "  -n, --numeric-sort           Compare according to string numerical value\n"
        "  -R, --random-sort            Shuffle, but group identical keys\n"
        "  -r, --reverse                Reverse the result of comparisons\n"
        "  -V, --version-sort           Natural sort of (version) numbers within text\n"
        "\n"
        "Keys & Fields:\n"
        "  -k, --key=KEYDEF             Sort via a key: F[.C][OPTS][,F[.C][OPTS]]\n"
        "  -t, --field-separator=SEP    Use SEP instead of non-blank to blank transition\n"
        "\n"
        "Execution & Output:\n"
        "  -c, --check[=diagnose-first] Check for sorted input; do not sort\n"
        "  -C, --check=quiet            Like -c, but do not report first bad line\n"
        "      --files0-from=F          Read NUL-terminated input file names from F (- for stdin)\n"
        "      --header[=N]             Pass first N lines (default 1) straight to output unsorted\n"
        "  -m, --merge                  Merge already sorted files; do not sort\n"
        "  -o, --output=FILE            Write result to FILE instead of stdout\n"
        "  -s, --stable                 Stabilize sort by disabling last-resort comparison\n"
        "  -S, --buffer-size=SIZE       Use SIZE for main memory buffer (e.g. 64M, 512K, 1G)\n"
        "  -T, --temporary-directory=D  Use DIR for temporary spill files\n"
        "  -u, --unique                 Output only the first of an equal run\n"
        "  -z, --zero-terminated        Line delimiter is NUL, not newline\n"
        "  -j, --parallel=N             Worker threads (0 = auto)\n"
        "      --version                Output version information and exit\n"
        "      --help                   Display this help and exit\n",
        fp);
}

static bool parse_u64_arg(const char *s, size_t *out) {
    if (s == nullptr || *s < '0' || *s > '9') return false;
    errno = 0;
    char *ep = nullptr;
    unsigned long long v = strtoull(s, &ep, 10);
    if (errno != 0 || ep == s || *ep != '\0') return false;
    *out = (size_t)v;
    return true;
}

static bool parse_sep_arg(const char *s, unsigned char *out) {
    if (s == nullptr) return false;
    if (s[0] == '\0') {
        *out = '\0';
        return true;
    }
    if (s[1] == '\0') {
        *out = (unsigned char)s[0];
        return true;
    }
    if (strcmp(s, "\\0") == 0) {
        *out = '\0';
        return true;
    }
    return false;
}

static bool take_long_val(int argc, char **argv, int *idx, const char *name, const char **val_out) {
    const char *arg = argv[*idx];
    size_t nlen = strlen(name);
    if (strcmp(arg, name) == 0) {
        if (*idx + 1 >= argc) {
            fprintf(stderr, "csort: option '%s' requires an argument\n", name);
            *val_out = nullptr;
            return true;
        }
        *val_out = argv[++(*idx)];
        return true;
    }
    if (strncmp(arg, name, nlen) == 0 && arg[nlen] == '=') {
        *val_out = arg + nlen + 1;
        return true;
    }
    return false;
}

static bool add_key_spec(csort_cfg_t *cfg, const char *spec) {
    if (cfg->key_count >= CSORT_MAX_KEYS) {
        fprintf(stderr, "csort: too many -k keys (max %u)\n", CSORT_MAX_KEYS);
        return false;
    }
    char err[160];
    if (!csort_parse_keydef(spec, &cfg->keys[cfg->key_count], err, sizeof(err))) {
        fprintf(stderr, "csort: %s\n", err);
        return false;
    }
    cfg->key_count++;
    return true;
}

int main(int argc, char **argv) {
    ag_linux_widen_stdout_pipe();
    csort_cfg_t cfg;
    csort_cfg_init(&cfg);

    const char **paths = (const char **)malloc((size_t)(argc > 0 ? argc : 1) * sizeof(const char *));
    if (paths == nullptr) {
        fprintf(stderr, "csort: out of memory\n");
        return 2;
    }
    size_t path_count = 0;
    bool end_opts = false;

    for (int i = 1; i < argc; ++i) {
        const char *arg = argv[i];
        if (end_opts || arg[0] != '-' || arg[1] == '\0') {
            paths[path_count++] = arg;
            continue;
        }
        if (strcmp(arg, "--") == 0) {
            end_opts = true;
            continue;
        }

        // Long options
        if (arg[1] == '-') {
            const char *val = nullptr;
            if (strcmp(arg, "--help") == 0) {
                print_usage(stdout);
                free(paths);
                return 0;
            }
            if (strcmp(arg, "--version") == 0) {
                printf("csort %s\n", AGENTIC_VERSION);
                free(paths);
                return 0;
            }
            if (strcmp(arg, "--reverse") == 0) {
                cfg.global_opts |= CSORT_OPT_REVERSE;
                continue;
            }
            if (strcmp(arg, "--numeric-sort") == 0) {
                cfg.global_opts |= CSORT_OPT_NUMERIC;
                continue;
            }
            if (strcmp(arg, "--general-numeric-sort") == 0) {
                cfg.global_opts |= CSORT_OPT_GNUMERIC;
                continue;
            }
            if (strcmp(arg, "--human-numeric-sort") == 0) {
                cfg.global_opts |= CSORT_OPT_HNUMERIC;
                continue;
            }
            if (strcmp(arg, "--month-sort") == 0) {
                cfg.global_opts |= CSORT_OPT_MONTH;
                continue;
            }
            if (strcmp(arg, "--random-sort") == 0) {
                cfg.global_opts |= CSORT_OPT_RANDOM;
                continue;
            }
            if (strcmp(arg, "--version-sort") == 0) {
                cfg.global_opts |= CSORT_OPT_VERSION;
                continue;
            }
            if (strcmp(arg, "--ignore-case") == 0) {
                cfg.global_opts |= CSORT_OPT_FOLD;
                continue;
            }
            if (strcmp(arg, "--ignore-leading-blanks") == 0) {
                cfg.global_opts |= CSORT_OPT_BLANKS;
                continue;
            }
            if (strcmp(arg, "--dictionary-order") == 0) {
                cfg.global_opts |= CSORT_OPT_DICT;
                continue;
            }
            if (strcmp(arg, "--unique") == 0) {
                cfg.unique = true;
                continue;
            }
            if (strcmp(arg, "--stable") == 0) {
                cfg.stable = true;
                continue;
            }
            if (strcmp(arg, "--merge") == 0) {
                cfg.merge_only = true;
                continue;
            }
            if (strcmp(arg, "--zero-terminated") == 0) {
                cfg.delim = '\0';
                continue;
            }
            if (strcmp(arg, "--check") == 0 || strcmp(arg, "--check=diagnose-first") == 0) {
                cfg.check = true;
                cfg.check_silent = false;
                continue;
            }
            if (strcmp(arg, "--check=quiet") == 0 || strcmp(arg, "--check=silent") == 0) {
                cfg.check = true;
                cfg.check_silent = true;
                continue;
            }
            if (strcmp(arg, "--header") == 0) {
                cfg.header_lines = 1u;
                continue;
            }
            if (strncmp(arg, "--header=", 9) == 0) {
                if (!parse_u64_arg(arg + 9, &cfg.header_lines)) {
                    fprintf(stderr, "csort: invalid --header value '%s'\n", arg + 9);
                    free(paths);
                    return 2;
                }
                continue;
            }
            if (take_long_val(argc, argv, &i, "--files0-from", &val)) {
                if (val == nullptr) {
                    free(paths);
                    return 2;
                }
                cfg.files0_from = val;
                continue;
            }
            if (take_long_val(argc, argv, &i, "--field-separator", &val)) {
                if (val == nullptr || !parse_sep_arg(val, &cfg.sep)) {
                    fprintf(stderr, "csort: multi-character or invalid tab '%s'\n",
                            val != nullptr ? val : "");
                    free(paths);
                    return 2;
                }
                cfg.has_sep = true;
                continue;
            }
            if (take_long_val(argc, argv, &i, "--key", &val)) {
                if (val == nullptr || !add_key_spec(&cfg, val)) {
                    free(paths);
                    return 2;
                }
                continue;
            }
            if (take_long_val(argc, argv, &i, "--output", &val)) {
                if (val == nullptr) {
                    free(paths);
                    return 2;
                }
                cfg.output_path = val;
                continue;
            }
            if (take_long_val(argc, argv, &i, "--buffer-size", &val)) {
                if (val == nullptr || !csort_parse_size(val, &cfg.buffer_size)) {
                    fprintf(stderr, "csort: invalid buffer size '%s'\n",
                            val != nullptr ? val : "");
                    free(paths);
                    return 2;
                }
                continue;
            }
            if (take_long_val(argc, argv, &i, "--parallel", &val)) {
                if (val == nullptr || !parse_u64_arg(val, &cfg.threads)) {
                    fprintf(stderr, "csort: invalid parallel thread count '%s'\n",
                            val != nullptr ? val : "");
                    free(paths);
                    return 2;
                }
                continue;
            }
            if (take_long_val(argc, argv, &i, "--temporary-directory", &val)) {
                if (val == nullptr) {
                    free(paths);
                    return 2;
                }
                cfg.tmp_dir = val;
                continue;
            }

            fprintf(stderr, "csort: unrecognized option '%s'\n", arg);
            free(paths);
            return 2;
        }

        // Short option cluster (e.g. -rn, -k2,2n, -t,, -S64M)
        for (const char *p = arg + 1; *p != '\0'; ++p) {
            char c = *p;
            switch (c) {
                case 'r': cfg.global_opts |= CSORT_OPT_REVERSE; break;
                case 'n': cfg.global_opts |= CSORT_OPT_NUMERIC; break;
                case 'g': cfg.global_opts |= CSORT_OPT_GNUMERIC; break;
                case 'h': cfg.global_opts |= CSORT_OPT_HNUMERIC; break;
                case 'M': cfg.global_opts |= CSORT_OPT_MONTH; break;
                case 'R': cfg.global_opts |= CSORT_OPT_RANDOM; break;
                case 'V': cfg.global_opts |= CSORT_OPT_VERSION; break;
                case 'f': cfg.global_opts |= CSORT_OPT_FOLD; break;
                case 'b': cfg.global_opts |= CSORT_OPT_BLANKS; break;
                case 'd': cfg.global_opts |= CSORT_OPT_DICT; break;
                case 'u': cfg.unique = true; break;
                case 's': cfg.stable = true; break;
                case 'c':
                    cfg.check = true;
                    cfg.check_silent = false;
                    break;
                case 'C':
                    cfg.check = true;
                    cfg.check_silent = true;
                    break;
                case 'm': cfg.merge_only = true; break;
                case 'z': cfg.delim = '\0'; break;
                case 't':
                case 'k':
                case 'o':
                case 'S':
                case 'j':
                case 'T': {
                    const char *val = nullptr;
                    if (p[1] != '\0') {
                        val = p + 1;
                    } else if (i + 1 < argc) {
                        val = argv[++i];
                    } else {
                        fprintf(stderr, "csort: option '-%c' requires an argument\n", c);
                        free(paths);
                        return 2;
                    }
                    if (c == 't') {
                        if (!parse_sep_arg(val, &cfg.sep)) {
                            fprintf(stderr, "csort: multi-character or invalid tab '%s'\n", val);
                            free(paths);
                            return 2;
                        }
                        cfg.has_sep = true;
                    } else if (c == 'k') {
                        if (!add_key_spec(&cfg, val)) {
                            free(paths);
                            return 2;
                        }
                    } else if (c == 'o') {
                        cfg.output_path = val;
                    } else if (c == 'S') {
                        if (!csort_parse_size(val, &cfg.buffer_size)) {
                            fprintf(stderr, "csort: invalid buffer size '%s'\n", val);
                            free(paths);
                            return 2;
                        }
                    } else if (c == 'j') {
                        if (!parse_u64_arg(val, &cfg.threads)) {
                            fprintf(stderr, "csort: invalid parallel thread count '%s'\n", val);
                            free(paths);
                            return 2;
                        }
                    } else if (c == 'T') {
                        cfg.tmp_dir = val;
                    }
                    // Consumed rest of this argv token
                    p = arg + strlen(arg) - 1;
                    break;
                }
                default:
                    fprintf(stderr, "csort: invalid option -- '%c'\n", c);
                    free(paths);
                    return 2;
            }
        }
    }

#if AG_FAST_EXIT_ALLOWED
    cfg.fast_exit = (cfg.output_path == nullptr && !cfg.check);
#endif
    int rc = csort_run(&cfg, paths, path_count, STDOUT_FILENO);
#if AG_FAST_EXIT_ALLOWED
    if (rc == 0 && cfg.fast_exit) {
        _exit(0);
    }
#endif
    free(paths);
    return rc;
}
