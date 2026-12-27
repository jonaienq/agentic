#include "ctypos.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void print_usage(FILE *f) {
    fputs("Usage: ctypos [OPTIONS] [PATH...]\n\n"
          "Fast _typos.toml-compatible parallel source-code typo checker.\n\n"
          "Options:\n"
          "  -w, --write-changes        Fix typos in-place atomically (preserving case)\n"
          "      --diff                 Print a unified diff of proposed changes\n"
          "      --format <FMT>         Output format: long, brief, json, sarif, silent [default: long]\n"
          "      --color <WHEN>         Controls when to use color: never, auto, always [default: auto]\n"
          "  -c, --config <FILE>        Explicit _typos.toml configuration file\n"
          "      --isolated             Ignore implicit _typos.toml / typos.toml / .typos.toml / .config/typos.toml\n"
          "      --stdin-filename <P>   Virtual file path when reading from stdin ('-')\n"
          "      --exclude <GLOB>       Exclude paths matching GLOB (repeatable)\n"
          "      --hidden               Search hidden files and directories\n"
          "      --no-ignore            Do not respect .gitignore or default ignored dirs\n"
          "      --sort                 Sort results deterministically (enabled by default)\n"
          "  -j, --threads <N>          Number of worker threads (0 = auto)\n"
          "  -V, --version              Print version\n"
          "  -h, --help                 Print help\n",
          f);
}

static bool parse_format(const char *s, ct_format_t *out) {
    if (strcmp(s, "long") == 0) {
        *out = CT_FMT_LONG;
        return true;
    }
    if (strcmp(s, "brief") == 0) {
        *out = CT_FMT_BRIEF;
        return true;
    }
    if (strcmp(s, "json") == 0) {
        *out = CT_FMT_JSON;
        return true;
    }
    if (strcmp(s, "sarif") == 0) {
        *out = CT_FMT_SARIF;
        return true;
    }
    if (strcmp(s, "silent") == 0) {
        *out = CT_FMT_SILENT;
        return true;
    }
    return false;
}

static bool parse_color(const char *s, ct_color_t *out) {
    if (strcmp(s, "auto") == 0) {
        *out = CT_COLOR_AUTO;
        return true;
    }
    if (strcmp(s, "always") == 0) {
        *out = CT_COLOR_ALWAYS;
        return true;
    }
    if (strcmp(s, "never") == 0) {
        *out = CT_COLOR_NEVER;
        return true;
    }
    return false;
}

static bool parse_int_nonneg(const char *s, int *out) {
    if (s == nullptr || s[0] == '\0') return false;
    char *end = nullptr;
    errno = 0;
    long v = strtol(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0' || v < 0 || v > 1024) {
        return false;
    }
    *out = (int)v;
    return true;
}

int main(int argc, char **argv) {
    ct_opts_t opts = {
        .format = CT_FMT_LONG,
        .color = CT_COLOR_AUTO,
        .use_color = false,
        .write_changes = false,
        .diff_mode = false,
        .isolated = false,
        .hidden = false,
        .no_ignore = false,
        .sort_output = true,
        .threads = 0,
        .config_path = nullptr,
        .stdin_filename = nullptr,
    };

    const char **cli_excludes = nullptr;
    size_t cli_excludes_len = 0;
    size_t cli_excludes_cap = 0;

    const char **paths = nullptr;
    size_t paths_len = 0;
    size_t paths_cap = 0;

    bool end_of_opts = false;
    for (int i = 1; i < argc; ++i) {
        const char *arg = argv[i];
        if (!end_of_opts && arg[0] == '-' && arg[1] != '\0') {
            if (strcmp(arg, "--") == 0) {
                end_of_opts = true;
                continue;
            }
            if (strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0) {
                print_usage(stdout);
                free(cli_excludes);
                free(paths);
                return 0;
            }
            if (strcmp(arg, "-V") == 0 || strcmp(arg, "--version") == 0) {
                printf("ctypos %s\n", AGENTIC_VERSION);
                free(cli_excludes);
                free(paths);
                return 0;
            }
            if (strcmp(arg, "-w") == 0 || strcmp(arg, "--write-changes") == 0) {
                opts.write_changes = true;
                continue;
            }
            if (strcmp(arg, "--diff") == 0) {
                opts.diff_mode = true;
                continue;
            }
            if (strcmp(arg, "--isolated") == 0) {
                opts.isolated = true;
                continue;
            }
            if (strcmp(arg, "--hidden") == 0) {
                opts.hidden = true;
                continue;
            }
            if (strcmp(arg, "--no-ignore") == 0) {
                opts.no_ignore = true;
                continue;
            }
            if (strcmp(arg, "--sort") == 0) {
                opts.sort_output = true;
                continue;
            }
            if (strcmp(arg, "--format") == 0 || strncmp(arg, "--format=", 9) == 0) {
                const char *val = nullptr;
                if (arg[8] == '=') {
                    val = arg + 9;
                } else if (i + 1 < argc) {
                    val = argv[++i];
                } else {
                    fprintf(stderr, "ctypos: --format requires a value\n");
                    free(cli_excludes);
                    free(paths);
                    return 1;
                }
                if (!parse_format(val, &opts.format)) {
                    fprintf(stderr,
                            "ctypos: invalid format '%s' (expected: long, brief, json, sarif, silent)\n",
                            val);
                    free(cli_excludes);
                    free(paths);
                    return 1;
                }
                continue;
            }
            if (strcmp(arg, "--color") == 0 || strncmp(arg, "--color=", 8) == 0) {
                const char *val = nullptr;
                if (arg[7] == '=') {
                    val = arg + 8;
                } else if (i + 1 < argc) {
                    val = argv[++i];
                } else {
                    fprintf(stderr, "ctypos: --color requires a value\n");
                    free(cli_excludes);
                    free(paths);
                    return 1;
                }
                if (!parse_color(val, &opts.color)) {
                    fprintf(stderr,
                            "ctypos: invalid color '%s' (expected: never, auto, always)\n", val);
                    free(cli_excludes);
                    free(paths);
                    return 1;
                }
                continue;
            }
            if (strcmp(arg, "-c") == 0 || strcmp(arg, "--config") == 0 ||
                strncmp(arg, "--config=", 9) == 0) {
                if (arg[1] == '-' && arg[8] == '=') {
                    opts.config_path = arg + 9;
                } else if (i + 1 < argc) {
                    opts.config_path = argv[++i];
                } else {
                    fprintf(stderr, "ctypos: --config requires a file path\n");
                    free(cli_excludes);
                    free(paths);
                    return 1;
                }
                continue;
            }
            if (strcmp(arg, "--stdin-filename") == 0 ||
                strncmp(arg, "--stdin-filename=", 17) == 0) {
                const char *val = nullptr;
                if (arg[16] == '=') {
                    val = arg + 17;
                } else if (i + 1 < argc) {
                    val = argv[++i];
                } else {
                    fprintf(stderr, "ctypos: --stdin-filename requires a file path\n");
                    free(cli_excludes);
                    free(paths);
                    return 1;
                }
                if (val[0] == '\0') {
                    fprintf(stderr, "ctypos: --stdin-filename requires a non-empty file path\n");
                    free(cli_excludes);
                    free(paths);
                    return 1;
                }
                opts.stdin_filename = val;
                continue;
            }
            if (strcmp(arg, "--exclude") == 0 || strncmp(arg, "--exclude=", 10) == 0) {
                const char *val = nullptr;
                if (arg[9] == '=') {
                    val = arg + 10;
                } else if (i + 1 < argc) {
                    val = argv[++i];
                } else {
                    fprintf(stderr, "ctypos: --exclude requires a glob pattern\n");
                    free(cli_excludes);
                    free(paths);
                    return 1;
                }
                if (cli_excludes_len == cli_excludes_cap) {
                    size_t ncap = cli_excludes_cap == 0 ? 8 : cli_excludes_cap * 2;
                    const char **na = (const char **)realloc(cli_excludes, ncap * sizeof(const char *));
                    if (na == nullptr) {
                        free(cli_excludes);
                        free(paths);
                        return 1;
                    }
                    cli_excludes = na;
                    cli_excludes_cap = ncap;
                }
                cli_excludes[cli_excludes_len++] = val;
                continue;
            }
            if (strcmp(arg, "-j") == 0 || strcmp(arg, "--threads") == 0 ||
                strncmp(arg, "--threads=", 10) == 0 || (arg[1] == 'j' && arg[2] != '\0')) {
                const char *val = nullptr;
                if (arg[1] == 'j' && arg[2] != '\0') {
                    val = arg + 2;
                } else if (arg[1] == '-' && arg[9] == '=') {
                    val = arg + 10;
                } else if (i + 1 < argc) {
                    val = argv[++i];
                } else {
                    fprintf(stderr, "ctypos: -j/--threads requires a number\n");
                    free(cli_excludes);
                    free(paths);
                    return 1;
                }
                if (!parse_int_nonneg(val, &opts.threads)) {
                    fprintf(stderr, "ctypos: invalid thread count '%s'\n", val);
                    free(cli_excludes);
                    free(paths);
                    return 1;
                }
                continue;
            }
            fprintf(stderr, "ctypos: unknown option '%s'\n", arg);
            free(cli_excludes);
            free(paths);
            return 1;
        }

        if (paths_len == paths_cap) {
            size_t ncap = paths_cap == 0 ? 8 : paths_cap * 2;
            const char **np = (const char **)realloc(paths, ncap * sizeof(const char *));
            if (np == nullptr) {
                free(cli_excludes);
                free(paths);
                return 1;
            }
            paths = np;
            paths_cap = ncap;
        }
        paths[paths_len++] = arg;
    }

    const char *no_color_env = getenv("NO_COLOR");
    bool no_color_set = (no_color_env != nullptr && no_color_env[0] != '\0');
    switch (opts.color) {
        case CT_COLOR_ALWAYS:
            opts.use_color = true;
            break;
        case CT_COLOR_NEVER:
            opts.use_color = false;
            break;
        case CT_COLOR_AUTO:
        default:
            opts.use_color = (isatty(STDOUT_FILENO) != 0) && !no_color_set;
            break;
    }

    const char *default_paths[1] = {"."};
    const char *const *scan_targets = paths_len > 0 ? paths : default_paths;
    size_t scan_count = paths_len > 0 ? paths_len : 1;

    ct_config_t cfg;
    if (!ct_config_init(&cfg)) {
        fprintf(stderr, "ctypos: out of memory initializing dictionary\n");
        free(cli_excludes);
        free(paths);
        return 1;
    }

    char err_buf[256];
    err_buf[0] = '\0';
    if (!opts.isolated) {
        if (opts.config_path != nullptr) {
            if (!ct_config_load_file(&cfg, opts.config_path, err_buf, sizeof(err_buf))) {
                fprintf(stderr, "ctypos: %s\n", err_buf[0] ? err_buf : "failed to load config");
                ct_config_destroy(&cfg);
                free(cli_excludes);
                free(paths);
                return 1;
            }
        } else {
            const char *start_dir = ".";
            if (scan_count > 0) {
                if (strcmp(scan_targets[0], "-") != 0) {
                    start_dir = scan_targets[0];
                } else if (opts.stdin_filename != nullptr) {
                    start_dir = opts.stdin_filename;
                }
            }
            if (!ct_config_discover_and_load(&cfg, start_dir, err_buf, sizeof(err_buf))) {
                fprintf(stderr, "ctypos: %s\n", err_buf[0] ? err_buf : "failed to parse config");
                ct_config_destroy(&cfg);
                free(cli_excludes);
                free(paths);
                return 1;
            }
        }
    }

    for (size_t i = 0; i < cli_excludes_len; ++i) {
        if (!ct_config_add_exclude(&cfg, cli_excludes[i], strlen(cli_excludes[i]))) {
            fprintf(stderr, "ctypos: out of memory adding exclude pattern\n");
            ct_config_destroy(&cfg);
            free(cli_excludes);
            free(paths);
            return 1;
        }
    }

    ct_results_t res;
    ct_results_init(&res);

    (void)ct_scan_paths(&cfg, &opts, scan_targets, scan_count, &res);

    int exit_code = 0;
    if (res.write_error) {
        fprintf(stderr, "ctypos: failed to write one or more files\n");
        exit_code = 1;
    } else if (opts.write_changes) {
        exit_code = 0;
    } else {
        ag_buf_t out;
        ag_buf_init(&out);
        if (ct_format_results(&res, &opts, &out) && out.len > 0) {
            (void)ag_write_all_fd(STDOUT_FILENO, out.data, out.len);
        }
        ag_buf_destroy(&out);
        if (res.len > 0) {
            exit_code = 2;
        }
    }

#if AG_FAST_EXIT_ALLOWED
    _exit(exit_code);
#else
    ct_results_destroy(&res);
    ct_config_destroy(&cfg);
    free(cli_excludes);
    free(paths);
    return exit_code;
#endif
}
