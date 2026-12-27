#include "cwc.h"

#include <errno.h>
#include <locale.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void print_usage(FILE *fp) {
    fputs("cwc " AGENTIC_VERSION
          " — SIMD + parallel line, word, character, byte & max-line counter\n"
          "\n"
          "Usage: cwc [OPTIONS] [FILE...]\n"
          "  or:  cwc [OPTIONS] --files0-from=F\n"
          "\n"
          "With no FILE, or when FILE is -, read standard input.\n"
          "Counts are printed in order: lines, words, chars, bytes, max-line-length.\n"
          "\n"
          "Options:\n"
          "  -l, --lines            Print newline counts\n"
          "  -w, --words            Print whitespace-delimited word counts\n"
          "  -c, --bytes            Print byte counts (O(1) fstat on regular files)\n"
          "  -m, --chars            Print UTF-8 character/codepoint counts\n"
          "  -L, --max-line-length  Print maximum display width of any line\n"
          "      --files0-from=F    Read NUL-terminated file names from F (- for stdin)\n"
          "      --total=WHEN       When to print total row: auto (default), always, only, never\n"
          "      --output-format=F  Output format: text (default) or json\n"
          "      --json             Alias for --output-format=json\n"
          "  -j, --threads=N        Parallel worker threads (0 = auto, 1 = serial)\n"
          "  -V, --version          Print version and exit\n"
          "  -h, --help             Print this help and exit\n",
          fp);
}

static bool parse_u32_arg(const char *s, uint32_t *out) {
    if (s == nullptr || *s < '0' || *s > '9') {
        return false;
    }
    errno = 0;
    char *ep = nullptr;
    unsigned long v = strtoul(s, &ep, 10);
    if (errno != 0 || ep == s || *ep != '\0' || v > 1024UL) {
        return false;
    }
    *out = (uint32_t)v;
    return true;
}

static bool parse_total_mode(const char *s, cwc_total_mode_t *out) {
    if (strcmp(s, "auto") == 0) {
        *out = CWC_TOTAL_AUTO;
        return true;
    }
    if (strcmp(s, "always") == 0) {
        *out = CWC_TOTAL_ALWAYS;
        return true;
    }
    if (strcmp(s, "only") == 0) {
        *out = CWC_TOTAL_ONLY;
        return true;
    }
    if (strcmp(s, "never") == 0) {
        *out = CWC_TOTAL_NEVER;
        return true;
    }
    return false;
}

static bool parse_output_format(const char *s, bool *json_out) {
    if (strcmp(s, "text") == 0 || strcmp(s, "default") == 0) {
        *json_out = false;
        return true;
    }
    if (strcmp(s, "json") == 0) {
        *json_out = true;
        return true;
    }
    return false;
}

int main(int argc, char **argv) {
    (void)setlocale(LC_CTYPE, "");
    cwc_cfg_t cfg = {
        .flags = 0u,
        .total_mode = CWC_TOTAL_AUTO,
        .threads = 0u,
        .files0_from = nullptr,
        .c_locale = (MB_CUR_MAX == 1u),
        .json_output = false,
    };

    const char **paths = nullptr;
    size_t path_count = 0;
    size_t path_cap = 0;
    bool opts_done = false;
    int rc = 0;

    if (argc > 1) {
        path_cap = (size_t)argc;
        paths = (const char **)malloc(path_cap * sizeof(const char *));
        if (paths == nullptr) {
            fprintf(stderr, "cwc: out of memory\n");
            return 1;
        }
    }

    for (int i = 1; i < argc; ++i) {
        const char *arg = argv[i];

        if (opts_done || arg[0] != '-' || arg[1] == '\0') {
            paths[path_count++] = arg;
            continue;
        }

        if (strcmp(arg, "--") == 0) {
            opts_done = true;
            continue;
        }

        // Long options
        if (arg[1] == '-') {
            if (strcmp(arg, "--help") == 0) {
                print_usage(stdout);
                goto done;
            }
            if (strcmp(arg, "--version") == 0) {
                printf("cwc %s\n", AGENTIC_VERSION);
                goto done;
            }
            if (strcmp(arg, "--lines") == 0) {
                cfg.flags |= CWC_FLAG_LINES;
                continue;
            }
            if (strcmp(arg, "--words") == 0) {
                cfg.flags |= CWC_FLAG_WORDS;
                continue;
            }
            if (strcmp(arg, "--bytes") == 0) {
                cfg.flags |= CWC_FLAG_BYTES;
                continue;
            }
            if (strcmp(arg, "--chars") == 0) {
                cfg.flags |= CWC_FLAG_CHARS;
                continue;
            }
            if (strcmp(arg, "--max-line-length") == 0) {
                cfg.flags |= CWC_FLAG_MAX_LINE;
                continue;
            }
            if (strncmp(arg, "--files0-from=", 14) == 0) {
                cfg.files0_from = arg + 14;
                continue;
            }
            if (strcmp(arg, "--files0-from") == 0) {
                if (i + 1 >= argc) {
                    fprintf(stderr, "cwc: option '--files0-from' requires an argument\n");
                    rc = 2;
                    goto done;
                }
                cfg.files0_from = argv[++i];
                continue;
            }
            if (strncmp(arg, "--total=", 8) == 0) {
                if (!parse_total_mode(arg + 8, &cfg.total_mode)) {
                    fprintf(stderr, "cwc: invalid argument '%s' for '--total'\n", arg + 8);
                    rc = 2;
                    goto done;
                }
                continue;
            }
            if (strcmp(arg, "--total") == 0) {
                if (i + 1 >= argc) {
                    fprintf(stderr, "cwc: option '--total' requires an argument\n");
                    rc = 2;
                    goto done;
                }
                if (!parse_total_mode(argv[++i], &cfg.total_mode)) {
                    fprintf(stderr, "cwc: invalid argument '%s' for '--total'\n", argv[i]);
                    rc = 2;
                    goto done;
                }
                continue;
            }
            if (strcmp(arg, "--json") == 0) {
                cfg.json_output = true;
                continue;
            }
            if (strncmp(arg, "--output-format=", 16) == 0) {
                if (!parse_output_format(arg + 16, &cfg.json_output)) {
                    fprintf(stderr, "cwc: invalid argument '%s' for '--output-format'\n",
                            arg + 16);
                    rc = 2;
                    goto done;
                }
                continue;
            }
            if (strcmp(arg, "--output-format") == 0) {
                if (i + 1 >= argc) {
                    fprintf(stderr, "cwc: option '--output-format' requires an argument\n");
                    rc = 2;
                    goto done;
                }
                if (!parse_output_format(argv[++i], &cfg.json_output)) {
                    fprintf(stderr, "cwc: invalid argument '%s' for '--output-format'\n", argv[i]);
                    rc = 2;
                    goto done;
                }
                continue;
            }
            if (strncmp(arg, "--threads=", 10) == 0) {
                if (!parse_u32_arg(arg + 10, &cfg.threads)) {
                    fprintf(stderr, "cwc: invalid thread count '%s'\n", arg + 10);
                    rc = 2;
                    goto done;
                }
                continue;
            }
            if (strcmp(arg, "--threads") == 0) {
                if (i + 1 >= argc) {
                    fprintf(stderr, "cwc: option '--threads' requires an argument\n");
                    rc = 2;
                    goto done;
                }
                if (!parse_u32_arg(argv[++i], &cfg.threads)) {
                    fprintf(stderr, "cwc: invalid thread count '%s'\n", argv[i]);
                    rc = 2;
                    goto done;
                }
                continue;
            }

            fprintf(stderr, "cwc: unrecognized option '%s'\n", arg);
            rc = 2;
            goto done;
        }

        // Short options (supports bundling like -lwc, -lw, -j4)
        for (const char *p = arg + 1; *p != '\0'; ++p) {
            switch (*p) {
            case 'l':
                cfg.flags |= CWC_FLAG_LINES;
                break;
            case 'w':
                cfg.flags |= CWC_FLAG_WORDS;
                break;
            case 'c':
                cfg.flags |= CWC_FLAG_BYTES;
                break;
            case 'm':
                cfg.flags |= CWC_FLAG_CHARS;
                break;
            case 'L':
                cfg.flags |= CWC_FLAG_MAX_LINE;
                break;
            case 'h':
                print_usage(stdout);
                goto done;
            case 'V':
                printf("cwc %s\n", AGENTIC_VERSION);
                goto done;
            case 'j': {
                const char *val = nullptr;
                if (p[1] != '\0') {
                    val = p + 1;
                } else {
                    if (i + 1 >= argc) {
                        fprintf(stderr, "cwc: option '-j' requires an argument\n");
                        rc = 2;
                        goto done;
                    }
                    val = argv[++i];
                }
                if (!parse_u32_arg(val, &cfg.threads)) {
                    fprintf(stderr, "cwc: invalid thread count '%s'\n", val);
                    rc = 2;
                    goto done;
                }
                p = arg + strlen(arg) - 1; // consumed rest of arg
                break;
            }
            default:
                fprintf(stderr, "cwc: invalid option -- '%c'\n", *p);
                rc = 2;
                goto done;
            }
        }
    }

    rc = cwc_run(&cfg, (const char *const *)paths, path_count, STDOUT_FILENO, STDERR_FILENO);

done:
    free(paths);
    return rc;
}
