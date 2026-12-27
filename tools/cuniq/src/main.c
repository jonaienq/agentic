#include "cuniq.h"

#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void print_usage(FILE *fp) {
    fputs(
        "cuniq " AGENTIC_VERSION " - SIMD streaming uniq with unsorted hash dedup & top-N mode\n"
        "\n"
        "Usage: cuniq [OPTIONS] [INPUT [OUTPUT]]\n"
        "\n"
        "Filtering & Formatting:\n"
        "  -c, --count                    Prefix lines by occurrence count (%%7llu )\n"
        "  -d, --repeated                 Only print duplicate lines, one for each group\n"
        "  -D, --all-repeated[=METHOD]    Print all duplicate lines (METHOD: none|prepend|separate)\n"
        "      --group[=METHOD]           Show all items, separating groups with an empty line\n"
        "                                 (METHOD: separate|prepend|append|both; default: separate)\n"
        "  -u, --unique                   Only print unique lines (count == 1)\n"
        "  -i, --ignore-case              Ignore ASCII case when comparing\n"
        "  -f, --skip-fields=N            Avoid comparing the first N blank-delimited fields\n"
        "  -s, --skip-chars=N             Avoid comparing the first N characters after fields\n"
        "  -w, --check-chars=N            Compare no more than N characters per line\n"
        "  -z, --zero-terminated          Line delimiter is NUL, not newline\n"
        "\n"
        "Agentic Pipeline Extensions:\n"
        "  -U, --unsorted                 Streaming order-preserving hash deduplication (no sort)\n"
        "      --top=N                    Print top N most frequent lines (implies -U; implies -c\n"
        "                                 unless -u or -d is given without -c)\n"
        "\n"
        "General:\n"
        "  -V, --version                  Print version information\n"
        "  -h, --help                     Show this help\n",
        fp);
}

static bool parse_u64_arg(const char *s, uint64_t *out) {
    if (s == nullptr || *s == '\0' || *s < '0' || *s > '9') {
        return false;
    }
    errno = 0;
    char *ep = nullptr;
    unsigned long long v = strtoull(s, &ep, 10);
    if (errno != 0 || ep == s || *ep != '\0') {
        return false;
    }
    *out = (uint64_t)v;
    return true;
}

static bool parse_size_arg(const char *s, size_t *out) {
    uint64_t v = 0;
    if (!parse_u64_arg(s, &v) || v > (uint64_t)SIZE_MAX) {
        return false;
    }
    *out = (size_t)v;
    return true;
}

static bool parse_all_dup_method(const char *val, cuniq_all_dup_mode_t *mode_out) {
    if (val == nullptr || *val == '\0' || strcmp(val, "none") == 0) {
        *mode_out = CUNIQ_ALL_DUP_NONE;
        return true;
    }
    if (strcmp(val, "prepend") == 0) {
        *mode_out = CUNIQ_ALL_DUP_PREPEND;
        return true;
    }
    if (strcmp(val, "separate") == 0) {
        *mode_out = CUNIQ_ALL_DUP_SEPARATE;
        return true;
    }
    return false;
}

static bool parse_group_method(const char *val, cuniq_group_mode_t *mode_out) {
    if (val == nullptr || *val == '\0') {
        return false;
    }
    if (strcmp(val, "separate") == 0) {
        *mode_out = CUNIQ_GROUP_SEPARATE;
        return true;
    }
    if (strcmp(val, "prepend") == 0) {
        *mode_out = CUNIQ_GROUP_PREPEND;
        return true;
    }
    if (strcmp(val, "append") == 0) {
        *mode_out = CUNIQ_GROUP_APPEND;
        return true;
    }
    if (strcmp(val, "both") == 0) {
        *mode_out = CUNIQ_GROUP_BOTH;
        return true;
    }
    return false;
}

static bool match_long_val(int argc, char **argv, int *idx, const char *name,
                           const char **val_out) {
    const char *arg = argv[*idx];
    size_t nlen = strlen(name);
    if (strcmp(arg, name) == 0) {
        if (*idx + 1 >= argc) {
            fprintf(stderr, "cuniq: option '%s' requires an argument\n", name);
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

int main(int argc, char **argv) {
    (void)signal(SIGPIPE, SIG_IGN);
    ag_linux_widen_stdout_pipe();

    cuniq_cfg_t cfg;
    cuniq_cfg_init(&cfg);

    const char *pos_args[2] = {nullptr, nullptr};
    size_t pos_count = 0;
    bool end_of_opts = false;

    for (int i = 1; i < argc; ++i) {
        const char *arg = argv[i];
        if (end_of_opts || arg[0] != '-' || arg[1] == '\0') {
            if (pos_count >= 2u) {
                fprintf(stderr, "cuniq: extra operand '%s'\n", arg);
                return 2;
            }
            pos_args[pos_count++] = arg;
            continue;
        }
        if (strcmp(arg, "--") == 0) {
            end_of_opts = true;
            continue;
        }

        if (arg[1] == '-') {
            // Long option
            if (strcmp(arg, "--help") == 0) {
                print_usage(stdout);
                return 0;
            }
            if (strcmp(arg, "--version") == 0) {
                printf("cuniq %s\n", AGENTIC_VERSION);
                return 0;
            }
            if (strcmp(arg, "--count") == 0) {
                cfg.count = true;
                continue;
            }
            if (strcmp(arg, "--repeated") == 0) {
                cfg.repeated = true;
                continue;
            }
            if (strcmp(arg, "--unique") == 0) {
                cfg.unique = true;
                continue;
            }
            if (strcmp(arg, "--ignore-case") == 0) {
                cfg.ignore_case = true;
                continue;
            }
            if (strcmp(arg, "--zero-terminated") == 0) {
                cfg.zero_terminated = true;
                continue;
            }
            if (strcmp(arg, "--unsorted") == 0) {
                cfg.unsorted = true;
                continue;
            }
            if (strcmp(arg, "--all-repeated") == 0) {
                cfg.all_repeated = true;
                cfg.all_dup_mode = CUNIQ_ALL_DUP_NONE;
                continue;
            }
            if (strncmp(arg, "--all-repeated=", 15) == 0) {
                const char *method = arg + 15;
                if (!parse_all_dup_method(method, &cfg.all_dup_mode)) {
                    fprintf(stderr, "cuniq: invalid argument '%s' for '--all-repeated'\n", method);
                    return 2;
                }
                cfg.all_repeated = true;
                continue;
            }
            if (strcmp(arg, "--group") == 0) {
                cfg.group_mode = CUNIQ_GROUP_SEPARATE;
                continue;
            }
            if (strncmp(arg, "--group=", 8) == 0) {
                const char *method = arg + 8;
                if (!parse_group_method(method, &cfg.group_mode)) {
                    fprintf(stderr, "cuniq: invalid argument '%s' for '--group'\n", method);
                    return 2;
                }
                continue;
            }

            const char *val = nullptr;
            if (match_long_val(argc, argv, &i, "--skip-fields", &val)) {
                if (val == nullptr || !parse_size_arg(val, &cfg.skip_fields)) {
                    fprintf(stderr, "cuniq: invalid number of fields to skip: '%s'\n",
                            val != nullptr ? val : "");
                    return 2;
                }
                continue;
            }
            if (match_long_val(argc, argv, &i, "--skip-chars", &val)) {
                if (val == nullptr || !parse_size_arg(val, &cfg.skip_chars)) {
                    fprintf(stderr, "cuniq: invalid number of bytes to skip: '%s'\n",
                            val != nullptr ? val : "");
                    return 2;
                }
                continue;
            }
            if (match_long_val(argc, argv, &i, "--check-chars", &val)) {
                if (val == nullptr || !parse_size_arg(val, &cfg.check_chars)) {
                    fprintf(stderr, "cuniq: invalid number of bytes to compare: '%s'\n",
                            val != nullptr ? val : "");
                    return 2;
                }
                cfg.has_check_chars = true;
                continue;
            }
            if (match_long_val(argc, argv, &i, "--top", &val)) {
                if (val == nullptr || !parse_u64_arg(val, &cfg.top_n)) {
                    fprintf(stderr, "cuniq: invalid --top value: '%s'\n", val != nullptr ? val : "");
                    return 2;
                }
                cfg.has_top = true;
                cfg.unsorted = true;
                continue;
            }

            fprintf(stderr, "cuniq: unrecognized option '%s'\n", arg);
            return 2;
        }

        // Short option cluster: e.g. -ci, -Ucd, -f1, -cf 2
        for (size_t j = 1; arg[j] != '\0'; ++j) {
            char ch = arg[j];
            switch (ch) {
                case 'h':
                    print_usage(stdout);
                    return 0;
                case 'V':
                    printf("cuniq %s\n", AGENTIC_VERSION);
                    return 0;
                case 'c':
                    cfg.count = true;
                    break;
                case 'd':
                    cfg.repeated = true;
                    break;
                case 'D':
                    cfg.all_repeated = true;
                    cfg.all_dup_mode = CUNIQ_ALL_DUP_NONE;
                    break;
                case 'u':
                    cfg.unique = true;
                    break;
                case 'i':
                    cfg.ignore_case = true;
                    break;
                case 'z':
                    cfg.zero_terminated = true;
                    break;
                case 'U':
                    cfg.unsorted = true;
                    break;
                case 'f':
                case 's':
                case 'w': {
                    const char *val = nullptr;
                    if (arg[j + 1] != '\0') {
                        val = &arg[j + 1];
                    } else if (i + 1 < argc) {
                        val = argv[++i];
                    } else {
                        fprintf(stderr, "cuniq: option '-%c' requires an argument\n", ch);
                        return 2;
                    }
                    size_t parsed = 0;
                    if (!parse_size_arg(val, &parsed)) {
                        fprintf(stderr, "cuniq: invalid argument '%s' for '-%c'\n", val, ch);
                        return 2;
                    }
                    if (ch == 'f') {
                        cfg.skip_fields = parsed;
                    } else if (ch == 's') {
                        cfg.skip_chars = parsed;
                    } else {
                        cfg.check_chars = parsed;
                        cfg.has_check_chars = true;
                    }
                    j = strlen(arg) - 1u; // consumed rest of cluster
                    break;
                }
                default:
                    fprintf(stderr, "cuniq: invalid option -- '%c'\n", ch);
                    return 2;
            }
        }
    }

    if (cfg.group_mode != CUNIQ_GROUP_NONE) {
        if (cfg.count || cfg.repeated || cfg.all_repeated || cfg.unique) {
            fprintf(stderr, "cuniq: --group is mutually exclusive with -c/-d/-D/-u\n");
            return 2;
        }
        if (cfg.has_top) {
            fprintf(stderr, "cuniq: --group cannot be combined with --top\n");
            return 2;
        }
    }
    if (cfg.count && cfg.all_repeated) {
        fprintf(stderr, "cuniq: printing all duplicated lines and repeat counts is meaningless\n");
        return 2;
    }
    if (cfg.has_top && cfg.all_repeated) {
        fprintf(stderr, "cuniq: --all-repeated cannot be combined with --top\n");
        return 2;
    }
    if (cfg.has_top && !cfg.count && !cfg.repeated && !cfg.unique) {
        cfg.count = true;
    }

    return cuniq_run_paths(&cfg, pos_args[0], pos_args[1]);
}
