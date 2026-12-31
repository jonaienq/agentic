#include "cwt.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static void print_help(void) {
    static const char k_help[] =
        "cwt - high-speed parallel multi-worktree git/stat/du scanner\n"
        "\n"
        "Usage:\n"
        "  cwt [status] [OPTIONS] [DIR_OR_REPO...]\n"
        "\n"
        "Options:\n"
        "  -g, --glob PATTERN    Filter discovered worktrees/repos by glob pattern\n"
        "  -w, --worktrees       Discover all linked worktrees of target git repo(s)\n"
        "  -u, --untracked       Detect untracked non-ignored files\n"
        "  -a, --ahead-behind    Compare HEAD SHA against upstream origin/<branch>\n"
        "  -s, --size            Calculate target/ disk usage per worktree\n"
        "      --target-size     Alias for --size (target/ disk usage)\n"
        "      --full-size       Calculate full worktree disk usage (and target/)\n"
        "      --commit-info     Include HEAD commit timestamp, age, and subject\n"
        "      --pulse           Preset for parallel org/repo pulse (-w -u -a -s --commit-info --sort mtime)\n"
        "  -d, --dirty-only      Show only dirty worktrees\n"
        "      --json            Emit compact RFC 8259 JSON array\n"
        "      --sort KEY        Sort by: name (default), mtime, size\n"
        "  -j, --threads N       Worker thread count (0 = auto)\n"
        "  -V, --version         Print version and exit\n"
        "  -h, --help            Print this help message and exit\n";
    (void)ag_write_all_fd(STDOUT_FILENO, k_help, sizeof(k_help) - 1);
}

static void print_version(void) {
    char buf[64];
    int n = snprintf(buf, sizeof(buf), "cwt %s\n", AGENTIC_VERSION);
    if (n > 0) {
        (void)ag_write_all_fd(STDOUT_FILENO, buf, (size_t)n);
    }
}

static bool parse_sort(const char *val, cwt_sort_t *out) {
    if (strcmp(val, "name") == 0) {
        *out = CWT_SORT_NAME;
        return true;
    }
    if (strcmp(val, "mtime") == 0) {
        *out = CWT_SORT_MTIME;
        return true;
    }
    if (strcmp(val, "size") == 0) {
        *out = CWT_SORT_SIZE;
        return true;
    }
    return false;
}

static bool parse_nonneg_int(const char *s, int *out) {
    if (s == nullptr || s[0] == '\0') {
        return false;
    }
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
    cwt_config_t cfg = {
        .glob_pattern = nullptr,
        .sort_by = CWT_SORT_NAME,
        .threads = 0,
        .worktrees_mode = false,
        .check_untracked = false,
        .check_ahead_behind = false,
        .calc_target_size = false,
        .calc_full_size = false,
        .dirty_only = false,
        .json_output = false,
        .pulse_mode = false,
        .include_commit_info = false,
    };
    bool explicit_sort = false;

    const char **inputs = nullptr;
    size_t input_count = 0;
    if (argc > 1) {
        inputs = (const char **)malloc((size_t)argc * sizeof(const char *));
        if (inputs == nullptr) {
            fprintf(stderr, "cwt: out of memory\n");
            return 1;
        }
    }

    bool end_opts = false;
    bool consumed_subcmd = false;
    for (int i = 1; i < argc; ++i) {
        const char *arg = argv[i];
        if (!end_opts && arg[0] == '-' && arg[1] != '\0') {
            if (strcmp(arg, "--") == 0) {
                end_opts = true;
                continue;
            }
            if (strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0) {
                print_help();
                free(inputs);
                return 0;
            }
            if (strcmp(arg, "-V") == 0 || strcmp(arg, "--version") == 0) {
                print_version();
                free(inputs);
                return 0;
            }
            if (strcmp(arg, "-w") == 0 || strcmp(arg, "--worktrees") == 0) {
                cfg.worktrees_mode = true;
                continue;
            }
            if (strcmp(arg, "-u") == 0 || strcmp(arg, "--untracked") == 0) {
                cfg.check_untracked = true;
                continue;
            }
            if (strcmp(arg, "-a") == 0 || strcmp(arg, "--ahead-behind") == 0) {
                cfg.check_ahead_behind = true;
                continue;
            }
            if (strcmp(arg, "-s") == 0 || strcmp(arg, "--size") == 0 ||
                strcmp(arg, "--target-size") == 0) {
                cfg.calc_target_size = true;
                continue;
            }
            if (strcmp(arg, "--full-size") == 0) {
                cfg.calc_full_size = true;
                continue;
            }
            if (strcmp(arg, "--commit-info") == 0) {
                cfg.include_commit_info = true;
                continue;
            }
            if (strcmp(arg, "--pulse") == 0) {
                cfg.pulse_mode = true;
                cfg.worktrees_mode = true;
                cfg.check_untracked = true;
                cfg.check_ahead_behind = true;
                cfg.calc_target_size = true;
                cfg.include_commit_info = true;
                if (!explicit_sort) {
                    cfg.sort_by = CWT_SORT_MTIME;
                }
                continue;
            }
            if (strcmp(arg, "-d") == 0 || strcmp(arg, "--dirty-only") == 0) {
                cfg.dirty_only = true;
                continue;
            }
            if (strcmp(arg, "--json") == 0) {
                cfg.json_output = true;
                continue;
            }
            if (strcmp(arg, "-g") == 0 || strcmp(arg, "--glob") == 0) {
                if (i + 1 >= argc) {
                    fprintf(stderr, "cwt: %s requires a pattern\n", arg);
                    free(inputs);
                    return 2;
                }
                cfg.glob_pattern = argv[++i];
                continue;
            }
            if (strncmp(arg, "--glob=", 7) == 0) {
                cfg.glob_pattern = arg + 7;
                continue;
            }
            if (strcmp(arg, "--sort") == 0) {
                if (i + 1 >= argc || !parse_sort(argv[i + 1], &cfg.sort_by)) {
                    fprintf(stderr, "cwt: invalid --sort value (expected name|mtime|size)\n");
                    free(inputs);
                    return 2;
                }
                explicit_sort = true;
                i++;
                continue;
            }
            if (strncmp(arg, "--sort=", 7) == 0) {
                if (!parse_sort(arg + 7, &cfg.sort_by)) {
                    fprintf(stderr, "cwt: invalid --sort value '%s' (expected name|mtime|size)\n",
                            arg + 7);
                    free(inputs);
                    return 2;
                }
                explicit_sort = true;
                continue;
            }
            if (strcmp(arg, "-j") == 0 || strcmp(arg, "--threads") == 0) {
                if (i + 1 >= argc || !parse_nonneg_int(argv[i + 1], &cfg.threads)) {
                    fprintf(stderr, "cwt: invalid thread count\n");
                    free(inputs);
                    return 2;
                }
                i++;
                continue;
            }
            if (strncmp(arg, "--threads=", 10) == 0) {
                if (!parse_nonneg_int(arg + 10, &cfg.threads)) {
                    fprintf(stderr, "cwt: invalid thread count '%s'\n", arg + 10);
                    free(inputs);
                    return 2;
                }
                continue;
            }
            if (arg[1] == 'j' && arg[2] != '\0') {
                if (!parse_nonneg_int(arg + 2, &cfg.threads)) {
                    fprintf(stderr, "cwt: invalid thread count '%s'\n", arg + 2);
                    free(inputs);
                    return 2;
                }
                continue;
            }

            fprintf(stderr, "cwt: unknown option '%s' (use --help)\n", arg);
            free(inputs);
            return 2;
        }
        if (!end_opts && !consumed_subcmd && input_count == 0 && strcmp(arg, "status") == 0 &&
            access("status", F_OK) != 0) {
            consumed_subcmd = true;
            continue;
        }
        inputs[input_count++] = arg;
    }

    cwt_list_t list;
    cwt_list_init(&list);

    if (!cwt_discover(inputs, input_count, &cfg, &list)) {
        fprintf(stderr, "cwt: discovery failed\n");
        cwt_list_destroy(&list);
        free(inputs);
        return 1;
    }

    cwt_scan_all(&list, &cfg);
    cwt_sort_entries(&list, &cfg);

    ag_buf_t out;
    ag_buf_init(&out);
    bool fmt_ok = false;
    if (cfg.json_output) {
        fmt_ok = cwt_format_json(&list, &cfg, &out);
    } else {
        fmt_ok = cwt_format_table(&list, &cfg, (int64_t)time(nullptr), &out);
    }

    int exit_code = 0;
    if (!fmt_ok || (out.len > 0 && !ag_write_all_fd(STDOUT_FILENO, out.data, out.len))) {
        fprintf(stderr, "cwt: output error\n");
        exit_code = 1;
    }

    ag_buf_destroy(&out);
    cwt_list_destroy(&list);
    free(inputs);
    return exit_code;
}
