#include "cli.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static inline bool cli_is_ident_start(unsigned char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
}

static inline bool cli_is_ident_cont(unsigned char c) {
    return cli_is_ident_start(c) || (c >= '0' && c <= '9');
}

static bool is_valid_awk_ident(const char *s, size_t len) {
    if (len == 0 || !cli_is_ident_start((unsigned char)s[0])) {
        return false;
    }
    for (size_t i = 1; i < len; ++i) {
        if (!cli_is_ident_cont((unsigned char)s[i])) {
            return false;
        }
    }
    return true;
}

static inline int cli_hex_val(unsigned char c) {
    if (c >= '0' && c <= '9') {
        return c - '0';
    }
    if (c >= 'a' && c <= 'f') {
        return 10 + (c - 'a');
    }
    if (c >= 'A' && c <= 'F') {
        return 10 + (c - 'A');
    }
    return -1;
}

static inline bool cli_is_octal(unsigned char c) { return c >= '0' && c <= '7'; }

static char *cawk_strdup_n(const char *s, size_t len) {
    char *dst = (char *)malloc(len + 1);
    if (dst == nullptr) {
        return nullptr;
    }
    if (len > 0) {
        memcpy(dst, s, len);
    }
    dst[len] = '\0';
    return dst;
}

// Interpret AWK/C backslash escape sequences (used for -F and -v values),
// preserving exact byte length (including embedded NULs like \x00 or \0).
static char *unescape_awk_str(const char *src, size_t *out_len) {
    size_t slen = strlen(src);
    char *out = (char *)malloc(slen + 1);
    if (out == nullptr) {
        if (out_len != nullptr) {
            *out_len = 0;
        }
        return nullptr;
    }
    size_t oi = 0;
    for (size_t i = 0; i < slen; ++i) {
        unsigned char c = (unsigned char)src[i];
        if (c != '\\' || i + 1 >= slen) {
            out[oi++] = (char)c;
            continue;
        }
        unsigned char esc = (unsigned char)src[++i];
        switch (esc) {
        case 'a': out[oi++] = '\a'; break;
        case 'b': out[oi++] = '\b'; break;
        case 'f': out[oi++] = '\f'; break;
        case 'n': out[oi++] = '\n'; break;
        case 'r': out[oi++] = '\r'; break;
        case 't': out[oi++] = '\t'; break;
        case 'v': out[oi++] = '\v'; break;
        case '\\': out[oi++] = '\\'; break;
        case '"': out[oi++] = '"'; break;
        case '/': out[oi++] = '/'; break;
        case 'x': {
            int h1 = (i + 1 < slen) ? cli_hex_val((unsigned char)src[i + 1]) : -1;
            if (h1 >= 0) {
                i++;
                int val = h1;
                int h2 = (i + 1 < slen) ? cli_hex_val((unsigned char)src[i + 1]) : -1;
                if (h2 >= 0) {
                    i++;
                    val = (val << 4) | h2;
                }
                out[oi++] = (char)(unsigned char)val;
            } else {
                out[oi++] = 'x';
            }
            break;
        }
        default:
            if (cli_is_octal(esc)) {
                int val = esc - '0';
                if (i + 1 < slen && cli_is_octal((unsigned char)src[i + 1])) {
                    val = (val << 3) | (src[++i] - '0');
                    if (i + 1 < slen && cli_is_octal((unsigned char)src[i + 1])) {
                        val = (val << 3) | (src[++i] - '0');
                    }
                }
                out[oi++] = (char)(unsigned char)(val & 0xFF);
            } else {
                out[oi++] = (char)esc;
            }
            break;
        }
    }
    out[oi] = '\0';
    if (out_len != nullptr) {
        *out_len = oi;
    }
    return out;
}

static bool append_prog_bytes(char **buf, size_t *len, size_t *cap, const char *data, size_t n) {
    size_t need = 0;
    if (ckd_add(&need, *len, n) || ckd_add(&need, need, (size_t)1)) {
        return false;
    }
    if (*buf == nullptr || need > *cap) {
        size_t new_cap = *cap == 0 ? 4096 : *cap;
        while (new_cap < need) {
            if (ckd_mul(&new_cap, new_cap, (size_t)2)) {
                new_cap = need;
                break;
            }
        }
        char *nb = (char *)realloc(*buf, new_cap);
        if (nb == nullptr) {
            return false;
        }
        *buf = nb;
        *cap = new_cap;
    }
    if (n > 0) {
        memcpy(*buf + *len, data, n);
        *len += n;
    }
    (*buf)[*len] = '\0';
    return true;
}

static bool read_prog_file(const char *path, char **prog_buf, size_t *prog_len, size_t *prog_cap,
                           bool need_sep_nl) {
    int fd = -1;
    bool close_fd = false;
    if (strcmp(path, "-") == 0) {
        fd = STDIN_FILENO;
    } else {
        fd = open(path, O_RDONLY);
        if (fd < 0) {
            fprintf(stderr, "cawk: can't open file %s: %s\n", path, strerror(errno));
            return false;
        }
        close_fd = true;
    }

    if (need_sep_nl) {
        if (!append_prog_bytes(prog_buf, prog_len, prog_cap, "\n", 1)) {
            if (close_fd) {
                close(fd);
            }
            fprintf(stderr, "cawk: out of memory\n");
            return false;
        }
    }

    char chunk[8192];
    for (;;) {
        ssize_t n = read(fd, chunk, sizeof(chunk));
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            fprintf(stderr, "cawk: error reading program file '%s': %s\n", path, strerror(errno));
            if (close_fd) {
                close(fd);
            }
            return false;
        }
        if (n == 0) {
            break;
        }
        if (!append_prog_bytes(prog_buf, prog_len, prog_cap, chunk, (size_t)n)) {
            if (close_fd) {
                close(fd);
            }
            fprintf(stderr, "cawk: out of memory\n");
            return false;
        }
    }

    if (close_fd) {
        close(fd);
    }

    // Ensure prog_buf is non-null even for an empty file.
    if (*prog_buf == nullptr) {
        if (!append_prog_bytes(prog_buf, prog_len, prog_cap, "", 0)) {
            fprintf(stderr, "cawk: out of memory\n");
            return false;
        }
    }
    return true;
}

static bool add_var_kv(cawk_config_t *cfg, const char *name_s, size_t name_len, char *val_owned,
                       size_t val_len, size_t *var_cap) {
    char *name = cawk_strdup_n(name_s, name_len);
    if (name == nullptr) {
        free(val_owned);
        fprintf(stderr, "cawk: out of memory\n");
        return false;
    }

    if (cfg->var_count == *var_cap) {
        size_t new_cap = *var_cap == 0 ? 8 : (*var_cap * 2);
        cawk_var_assign_t *nv =
            (cawk_var_assign_t *)realloc(cfg->vars, new_cap * sizeof(cawk_var_assign_t));
        if (nv == nullptr) {
            free(name);
            free(val_owned);
            fprintf(stderr, "cawk: out of memory\n");
            return false;
        }
        cfg->vars = nv;
        *var_cap = new_cap;
    }

    cfg->vars[cfg->var_count].name = name;
    cfg->vars[cfg->var_count].value = val_owned;
    cfg->vars[cfg->var_count].value_len = val_len;
    cfg->var_count++;
    return true;
}

static bool add_var_assign(cawk_config_t *cfg, const char *arg, size_t *var_cap) {
    const char *eq = strchr(arg, '=');
    if (eq == nullptr) {
        fprintf(stderr, "cawk: invalid -v option argument: %s\n", arg);
        return false;
    }
    size_t name_len = (size_t)(eq - arg);
    if (!is_valid_awk_ident(arg, name_len)) {
        fprintf(stderr, "cawk: invalid -v option argument: %s\n", arg);
        return false;
    }
    size_t val_len = 0;
    char *val = unescape_awk_str(eq + 1, &val_len);
    if (val == nullptr) {
        fprintf(stderr, "cawk: out of memory\n");
        return false;
    }
    return add_var_kv(cfg, arg, name_len, val, val_len, var_cap);
}

void cawk_config_destroy(cawk_config_t *cfg) {
    if (cfg == nullptr) {
        return;
    }
    free(cfg->prog_src);
    free(cfg->fs);
    if (cfg->vars != nullptr) {
        for (size_t i = 0; i < cfg->var_count; ++i) {
            free(cfg->vars[i].name);
            free(cfg->vars[i].value);
        }
        free(cfg->vars);
    }
    if (cfg->operands != nullptr) {
        for (size_t i = 0; i < cfg->operand_count; ++i) {
            free(cfg->operands[i]);
        }
        free(cfg->operands);
    }
    free(cfg->argv0);
    memset(cfg, 0, sizeof(*cfg));
}

void cawk_cli_print_version(void) { printf("cawk %s\n", CAWK_VERSION); }

void cawk_cli_print_help(void) {
    printf(
        "Usage: cawk [options] 'program' [file | var=value ...]\n"
        "       cawk [options] -f progfile ... [file | var=value ...]\n"
        "\n"
        "Options:\n"
        "  -F fs           Set input field separator FS (supports C escapes; '' for per-char)\n"
        "  -v var=val      Assign variable before BEGIN (repeatable, supports C escapes)\n"
        "  -e prog         Add AWK program text (repeatable)\n"
        "  -f progfile     Read AWK program from file ('-' for stdin; repeatable)\n"
        "  --csv           RFC-4180 CSV input mode (quoted fields, \"\" escapes, multiline)\n"
        "  --posix         Strict POSIX AWK compatibility mode\n"
        "  -safe, --safe   Disable shell commands and file writes\n"
        "  -h, --help      Print this help message and exit\n"
        "  -V, --version   Print version information and exit\n"
        "  --              End of options\n");
}

int cawk_cli_parse(int argc, char **argv, cawk_config_t *cfg) {
    if (cfg == nullptr) {
        return 2;
    }
    memset(cfg, 0, sizeof(*cfg));

    const char *a0 = (argc > 0 && argv != nullptr && argv[0] != nullptr) ? argv[0] : "cawk";
    cfg->argv0 = cawk_strdup_n(a0, strlen(a0));
    if (cfg->argv0 == nullptr) {
        fprintf(stderr, "cawk: out of memory\n");
        return 2;
    }

    size_t prog_cap = 0;
    size_t var_cap = 0;
    bool has_prog_file = false;
    int i = 1;

    while (i < argc && argv != nullptr) {
        const char *arg = argv[i];
        if (arg == nullptr || arg[0] != '-' || arg[1] == '\0') {
            break;
        }
        if (strcmp(arg, "--") == 0) {
            i++;
            break;
        }
        if (strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0) {
            cfg->show_help = true;
            return 0;
        }
        if (strcmp(arg, "-V") == 0 || strcmp(arg, "--version") == 0) {
            cfg->show_version = true;
            return 0;
        }
        if (strcmp(arg, "--csv") == 0) {
            cfg->csv_mode = true;
            i++;
            continue;
        }
        if (strcmp(arg, "--posix") == 0) {
            cfg->posix_mode = true;
            i++;
            continue;
        }
        if (strcmp(arg, "-safe") == 0 || strcmp(arg, "--safe") == 0) {
            cfg->safe_mode = true;
            i++;
            continue;
        }

        // -F fs / -Ffs / --field-separator[=fs]
        if (arg[1] == 'F') {
            const char *fs_raw = nullptr;
            if (arg[2] != '\0') {
                fs_raw = arg + 2;
            } else {
                if (i + 1 >= argc) {
                    fprintf(stderr, "cawk: no field separator\n");
                    cawk_config_destroy(cfg);
                    return 2;
                }
                fs_raw = argv[++i];
            }
            size_t fs_len = 0;
            char *fs_val = unescape_awk_str(fs_raw, &fs_len);
            if (fs_val == nullptr) {
                fprintf(stderr, "cawk: out of memory\n");
                cawk_config_destroy(cfg);
                return 2;
            }
            char *fs_copy = cawk_strdup_n(fs_val, fs_len);
            if (fs_copy == nullptr) {
                free(fs_val);
                fprintf(stderr, "cawk: out of memory\n");
                cawk_config_destroy(cfg);
                return 2;
            }
            free(cfg->fs);
            cfg->fs = fs_val;
            cfg->has_fs = true;
            // Record in left-to-right CLI order alongside -v assignments
            if (!add_var_kv(cfg, "FS", 2, fs_copy, fs_len, &var_cap)) {
                cawk_config_destroy(cfg);
                return 2;
            }
            i++;
            continue;
        }

        // -e prog / -eprog
        if (arg[1] == 'e') {
            const char *etext = nullptr;
            if (arg[2] != '\0') {
                etext = arg + 2;
            } else {
                if (i + 1 >= argc) {
                    fprintf(stderr, "cawk: no program text for -e\n");
                    cawk_config_destroy(cfg);
                    return 2;
                }
                etext = argv[++i];
            }
            if (has_prog_file &&
                !append_prog_bytes(&cfg->prog_src, &cfg->prog_len, &prog_cap, "\n", 1)) {
                fprintf(stderr, "cawk: out of memory\n");
                cawk_config_destroy(cfg);
                return 2;
            }
            if (!append_prog_bytes(&cfg->prog_src, &cfg->prog_len, &prog_cap, etext,
                                   strlen(etext))) {
                fprintf(stderr, "cawk: out of memory\n");
                cawk_config_destroy(cfg);
                return 2;
            }
            has_prog_file = true;
            i++;
            continue;
        }

        // -v var=val / -vvar=val
        if (arg[1] == 'v') {
            const char *varg = nullptr;
            if (arg[2] != '\0') {
                varg = arg + 2;
            } else {
                if (i + 1 >= argc) {
                    fprintf(stderr, "cawk: invalid -v option argument: (missing)\n");
                    cawk_config_destroy(cfg);
                    return 2;
                }
                varg = argv[++i];
            }
            if (!add_var_assign(cfg, varg, &var_cap)) {
                cawk_config_destroy(cfg);
                return 2;
            }
            i++;
            continue;
        }

        // -f progfile / -fprogfile
        if (arg[1] == 'f') {
            const char *fpath = nullptr;
            if (arg[2] != '\0') {
                fpath = arg + 2;
            } else {
                if (i + 1 >= argc) {
                    fprintf(stderr, "cawk: no program filename\n");
                    cawk_config_destroy(cfg);
                    return 2;
                }
                fpath = argv[++i];
            }
            if (!read_prog_file(fpath, &cfg->prog_src, &cfg->prog_len, &prog_cap, has_prog_file)) {
                cawk_config_destroy(cfg);
                return 2;
            }
            has_prog_file = true;
            i++;
            continue;
        }

        fprintf(stderr, "cawk: unknown option '%s'\n", arg);
        cawk_config_destroy(cfg);
        return 2;
    }

    if (!has_prog_file) {
        if (i >= argc || argv == nullptr || argv[i] == nullptr) {
            fprintf(stderr,
                    "usage: cawk [-F fs] [-v var=value] [-f progfile | 'prog'] [file ...]\n");
            cawk_config_destroy(cfg);
            return 2;
        }
        const char *psrc = argv[i++];
        size_t plen = strlen(psrc);
        cfg->prog_src = cawk_strdup_n(psrc, plen);
        if (cfg->prog_src == nullptr) {
            fprintf(stderr, "cawk: out of memory\n");
            cawk_config_destroy(cfg);
            return 2;
        }
        cfg->prog_len = plen;
    }

    if (i < argc && argv != nullptr) {
        size_t count = (size_t)(argc - i);
        cfg->operands = (char **)calloc(count, sizeof(char *));
        if (cfg->operands == nullptr) {
            fprintf(stderr, "cawk: out of memory\n");
            cawk_config_destroy(cfg);
            return 2;
        }
        cfg->operand_count = count;
        for (size_t k = 0; k < count; ++k) {
            const char *op = argv[i + (int)k];
            if (op == nullptr) {
                op = "";
            }
            cfg->operands[k] = cawk_strdup_n(op, strlen(op));
            if (cfg->operands[k] == nullptr) {
                fprintf(stderr, "cawk: out of memory\n");
                cawk_config_destroy(cfg);
                return 2;
            }
        }
    }

    return 0;
}
