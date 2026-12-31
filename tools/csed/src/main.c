#include "csed.h"

#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <sys/stat.h>
#include <unistd.h>

static void print_help(void) {
    static const char k_help[] =
        "csed " AGENTIC_VERSION " - ultra-fast streaming sed replacement\n"
        "\n"
        "Usage:\n"
        "  csed [OPTIONS] SCRIPT [FILE...]\n"
        "  csed [OPTIONS] -e SCRIPT [-e SCRIPT...] [-f FILE...] [FILE...]\n"
        "\n"
        "Options:\n"
        "  -n, --quiet, --silent        Suppress automatic printing of pattern space\n"
        "  -e, --expression=SCRIPT      Add script to commands to be executed\n"
        "  -f, --file=SCRIPT_FILE       Add contents of script file to commands\n"
        "  -E, -r, --regexp-extended    Use extended regular expressions (ERE)\n"
        "  -i[SUFFIX], --in-place[=SFX] Edit files in place (implies -s; optional backup suffix)\n"
        "  -s, --separate               Consider files as separate rather than a single stream\n"
        "      --sandbox                Disable file I/O commands (r, R, w, W, s///w)\n"
        "  -z, --null-data              Separate lines by NUL characters\n"
        "  -u, --unbuffered             Flush output after each line\n"
        "  -V, --version                Print version information\n"
        "  -h, --help                   Print this help message\n";
    (void)fputs(k_help, stdout);
}

static bool append_script_piece(ag_buf_t *script, const char *data, size_t len) {
    if (script->len > 0 && script->data[script->len - 1] != '\n') {
        if (!ag_buf_append_ch(script, '\n')) {
            return false;
        }
    }
    return ag_buf_append(script, data, len);
}

static bool append_script_file(ag_buf_t *script, const char *path) {
    ag_buf_t fbuf;
    ag_buf_init(&fbuf);
    bool ok = false;
    if (strcmp(path, "-") == 0) {
        ok = ag_read_all_fd(STDIN_FILENO, &fbuf);
    } else {
        ok = ag_read_file(path, &fbuf);
    }
    if (!ok) {
        fprintf(stderr, "csed: couldn't read script file '%s': %s\n", path, strerror(errno));
        ag_buf_destroy(&fbuf);
        return false;
    }
    bool appended = append_script_piece(script, fbuf.data != nullptr ? fbuf.data : "", fbuf.len);
    ag_buf_destroy(&fbuf);
    if (!appended) {
        fprintf(stderr, "csed: out of memory\n");
        return false;
    }
    return true;
}

static char *make_temp_template(const char *path) {
    const char *slash = strrchr(path, '/');
    static const char k_tmpl[] = ".csed.XXXXXX";
    size_t dir_len = slash != nullptr ? (size_t)(slash - path + 1) : 0;
    size_t total = 0;
    if (ckd_add(&total, dir_len, sizeof(k_tmpl))) {
        return nullptr;
    }
    char *out = (char *)malloc(total);
    if (out == nullptr) {
        return nullptr;
    }
    if (dir_len > 0) {
        memcpy(out, path, dir_len);
    }
    memcpy(out + dir_len, k_tmpl, sizeof(k_tmpl));
    return out;
}

static char *make_backup_path(const char *path, const char *suffix) {
    size_t plen = strlen(path);
    size_t slen = strlen(suffix);
    size_t total = 0;
    if (ckd_add(&total, plen, slen) || ckd_add(&total, total, 1u)) {
        return nullptr;
    }
    char *out = (char *)malloc(total);
    if (out == nullptr) {
        return nullptr;
    }
    memcpy(out, path, plen);
    memcpy(out + plen, suffix, slen);
    out[plen + slen] = '\0';
    return out;
}

static bool exec_in_place_file(csed_prog_t *prog, const csed_run_opts_t *opts, const char *path,
                               int *exit_code_out) {
    if (strcmp(path, "-") == 0) {
        fprintf(stderr, "csed: cannot edit standard input in-place\n");
        return false;
    }
    struct stat st;
    if (lstat(path, &st) != 0) {
        fprintf(stderr, "csed: %s: %s\n", path, strerror(errno));
        return false;
    }
    if (S_ISLNK(st.st_mode)) {
        fprintf(stderr, "csed: %s: refusing to edit symlink in-place\n", path);
        return false;
    }
    if (S_ISDIR(st.st_mode)) {
        fprintf(stderr, "csed: %s: is a directory\n", path);
        return false;
    }
    if (!S_ISREG(st.st_mode)) {
        fprintf(stderr, "csed: %s: not a regular file\n", path);
        return false;
    }

    char *tmp_path = make_temp_template(path);
    if (tmp_path == nullptr) {
        fprintf(stderr, "csed: out of memory\n");
        return false;
    }
    int tmp_fd = mkstemp(tmp_path);
    if (tmp_fd < 0) {
        fprintf(stderr, "csed: couldn't create temporary file for '%s': %s\n", path,
                strerror(errno));
        free(tmp_path);
        return false;
    }
    (void)fcntl(tmp_fd, F_SETFD, FD_CLOEXEC);

    char err_buf[256] = {};
    const char *single[1] = {path};
    int code = 0;
    bool ok = csed_exec_files(prog, opts, single, 1, tmp_fd, &code, err_buf, sizeof(err_buf));
    if (ok) {
        (void)fchown(tmp_fd, st.st_uid, st.st_gid);
        (void)fchmod(tmp_fd, st.st_mode & 0777u);
    }
    int close_rc = close(tmp_fd);
    if (!ok || close_rc != 0) {
        (void)unlink(tmp_path);
        free(tmp_path);
        if (err_buf[0] != '\0') {
            fprintf(stderr, "csed: %s\n", err_buf);
        } else if (close_rc != 0) {
            fprintf(stderr, "csed: %s: %s\n", path, strerror(errno));
        }
        return false;
    }

    // Re-verify target identity right before rename to narrow TOCTOU symlink-swap window
    struct stat post_st;
    if (lstat(path, &post_st) != 0 || !S_ISREG(post_st.st_mode) ||
        post_st.st_dev != st.st_dev || post_st.st_ino != st.st_ino) {
        fprintf(stderr, "csed: %s: refusing to replace changed or non-regular target\n", path);
        (void)unlink(tmp_path);
        free(tmp_path);
        return false;
    }

    const char *suffix = opts->in_place_suffix;
    if (suffix != nullptr && suffix[0] != '\0') {
        char *bak_path = make_backup_path(path, suffix);
        if (bak_path == nullptr) {
            (void)unlink(tmp_path);
            free(tmp_path);
            fprintf(stderr, "csed: out of memory\n");
            return false;
        }
        if (rename(path, bak_path) != 0) {
            fprintf(stderr, "csed: couldn't create backup '%s': %s\n", bak_path, strerror(errno));
            (void)unlink(tmp_path);
            free(bak_path);
            free(tmp_path);
            return false;
        }
        if (rename(tmp_path, path) != 0) {
            fprintf(stderr, "csed: couldn't replace '%s': %s\n", path, strerror(errno));
            (void)rename(bak_path, path);
            (void)unlink(tmp_path);
            free(bak_path);
            free(tmp_path);
            return false;
        }
        free(bak_path);
    } else {
        if (rename(tmp_path, path) != 0) {
            fprintf(stderr, "csed: couldn't replace '%s': %s\n", path, strerror(errno));
            (void)unlink(tmp_path);
            free(tmp_path);
            return false;
        }
    }

    free(tmp_path);
    if (exit_code_out != nullptr && code != 0) {
        *exit_code_out = code;
    }
    return true;
}

int main(int argc, char **argv) {
    (void)signal(SIGPIPE, SIG_IGN);
    ag_linux_widen_stdout_pipe();

    csed_run_opts_t opts = {};
    ag_buf_t script;
    ag_buf_init(&script);
    bool has_explicit_script = false;

    const char **pos_args = (const char **)malloc((size_t)(argc + 1) * sizeof(const char *));
    if (pos_args == nullptr) {
        fprintf(stderr, "csed: out of memory\n");
        return 1;
    }
    size_t pos_count = 0;

    bool end_opts = false;
    for (int i = 1; i < argc; ++i) {
        const char *arg = argv[i];
        if (end_opts || arg[0] != '-' || arg[1] == '\0') {
            pos_args[pos_count++] = arg;
            continue;
        }
        if (strcmp(arg, "--") == 0) {
            end_opts = true;
            continue;
        }
        if (arg[1] == '-') {
            if (strcmp(arg, "--help") == 0) {
                print_help();
                free(pos_args);
                ag_buf_destroy(&script);
                return 0;
            }
            if (strcmp(arg, "--version") == 0) {
                printf("csed %s\n", AGENTIC_VERSION);
                free(pos_args);
                ag_buf_destroy(&script);
                return 0;
            }
            if (strcmp(arg, "--quiet") == 0 || strcmp(arg, "--silent") == 0) {
                opts.quiet = true;
                continue;
            }
            if (strcmp(arg, "--regexp-extended") == 0) {
                opts.extended = true;
                continue;
            }
            if (strcmp(arg, "--null-data") == 0) {
                opts.null_data = true;
                continue;
            }
            if (strcmp(arg, "--unbuffered") == 0) {
                opts.unbuffered = true;
                continue;
            }
            if (strcmp(arg, "--separate") == 0) {
                opts.separate = true;
                continue;
            }
            if (strcmp(arg, "--sandbox") == 0) {
                opts.sandbox = true;
                continue;
            }
            if (strcmp(arg, "--in-place") == 0) {
                opts.in_place = true;
                opts.separate = true;
                opts.in_place_suffix = "";
                continue;
            }
            if (strncmp(arg, "--in-place=", 11) == 0) {
                opts.in_place = true;
                opts.separate = true;
                opts.in_place_suffix = arg + 11;
                continue;
            }
            if (strcmp(arg, "--expression") == 0) {
                if (i + 1 >= argc) {
                    fprintf(stderr, "csed: option '--expression' requires an argument\n");
                    free(pos_args);
                    ag_buf_destroy(&script);
                    return 2;
                }
                const char *s = argv[++i];
                if (!append_script_piece(&script, s, strlen(s))) {
                    fprintf(stderr, "csed: out of memory\n");
                    free(pos_args);
                    ag_buf_destroy(&script);
                    return 1;
                }
                has_explicit_script = true;
                continue;
            }
            if (strncmp(arg, "--expression=", 13) == 0) {
                const char *s = arg + 13;
                if (!append_script_piece(&script, s, strlen(s))) {
                    fprintf(stderr, "csed: out of memory\n");
                    free(pos_args);
                    ag_buf_destroy(&script);
                    return 1;
                }
                has_explicit_script = true;
                continue;
            }
            if (strcmp(arg, "--file") == 0) {
                if (i + 1 >= argc) {
                    fprintf(stderr, "csed: option '--file' requires an argument\n");
                    free(pos_args);
                    ag_buf_destroy(&script);
                    return 2;
                }
                if (!append_script_file(&script, argv[++i])) {
                    free(pos_args);
                    ag_buf_destroy(&script);
                    return 2;
                }
                has_explicit_script = true;
                continue;
            }
            if (strncmp(arg, "--file=", 7) == 0) {
                if (!append_script_file(&script, arg + 7)) {
                    free(pos_args);
                    ag_buf_destroy(&script);
                    return 2;
                }
                has_explicit_script = true;
                continue;
            }
            fprintf(stderr, "csed: unknown option '%s'\n", arg);
            free(pos_args);
            ag_buf_destroy(&script);
            return 2;
        }

        // Short options (may be clustered, e.g. -nE, -i.bak, -es/a/b/)
        for (size_t k = 1; arg[k] != '\0'; ++k) {
            char opt = arg[k];
            switch (opt) {
            case 'n':
                opts.quiet = true;
                break;
            case 'E':
            case 'r':
                opts.extended = true;
                break;
            case 'z':
                opts.null_data = true;
                break;
            case 'u':
                opts.unbuffered = true;
                break;
            case 's':
                opts.separate = true;
                break;
            case 'h':
                print_help();
                free(pos_args);
                ag_buf_destroy(&script);
                return 0;
            case 'V':
                printf("csed %s\n", AGENTIC_VERSION);
                free(pos_args);
                ag_buf_destroy(&script);
                return 0;
            case 'i':
                opts.in_place = true;
                opts.separate = true;
                if (arg[k + 1] != '\0') {
                    opts.in_place_suffix = arg + k + 1;
                } else if (i + 1 < argc && argv[i + 1][0] == '\0' &&
                           (has_explicit_script || i + 2 < argc)) {
                    // BSD sed compatibility: accept `-i ''` with a separate empty suffix argument
                    opts.in_place_suffix = "";
                    i++;
                } else {
                    opts.in_place_suffix = "";
                }
                k = strlen(arg) - 1;
                break;
            case 'e': {
                const char *s = nullptr;
                if (arg[k + 1] != '\0') {
                    s = arg + k + 1;
                    k = strlen(arg) - 1;
                } else {
                    if (i + 1 >= argc) {
                        fprintf(stderr, "csed: option '-e' requires an argument\n");
                        free(pos_args);
                        ag_buf_destroy(&script);
                        return 2;
                    }
                    s = argv[++i];
                }
                if (!append_script_piece(&script, s, strlen(s))) {
                    fprintf(stderr, "csed: out of memory\n");
                    free(pos_args);
                    ag_buf_destroy(&script);
                    return 1;
                }
                has_explicit_script = true;
                break;
            }
            case 'f': {
                const char *fpath = nullptr;
                if (arg[k + 1] != '\0') {
                    fpath = arg + k + 1;
                    k = strlen(arg) - 1;
                } else {
                    if (i + 1 >= argc) {
                        fprintf(stderr, "csed: option '-f' requires an argument\n");
                        free(pos_args);
                        ag_buf_destroy(&script);
                        return 2;
                    }
                    fpath = argv[++i];
                }
                if (!append_script_file(&script, fpath)) {
                    free(pos_args);
                    ag_buf_destroy(&script);
                    return 2;
                }
                has_explicit_script = true;
                break;
            }
            default:
                if (opt >= '0' && opt <= '9') {
                    fprintf(stderr,
                            "csed: unknown option '-%c' (did you omit a space before a line range "
                            "like '-n 1,50p'? Use '--' before filenames starting with '-')\n",
                            opt);
                } else {
                    fprintf(stderr, "csed: unknown option '-%c'\n", opt);
                }
                free(pos_args);
                ag_buf_destroy(&script);
                return 2;
            }
        }
    }

    size_t file_start = 0;
    if (!has_explicit_script) {
        if (pos_count == 0) {
            fprintf(stderr, "csed: no script specified\n");
            free(pos_args);
            ag_buf_destroy(&script);
            return 2;
        }
        const char *s = pos_args[0];
        if (!append_script_piece(&script, s, strlen(s))) {
            fprintf(stderr, "csed: out of memory\n");
            free(pos_args);
            ag_buf_destroy(&script);
            return 1;
        }
        file_start = 1;
    }

    const char *const *inputs = pos_args + file_start;
    size_t input_count = pos_count - file_start;

    csed_prog_t prog;
    char err_buf[256] = {};
    if (!csed_parse_program(&prog, script.data != nullptr ? script.data : "", script.len, opts,
                            err_buf, sizeof(err_buf))) {
        fprintf(stderr, "csed: %s\n", err_buf[0] != '\0' ? err_buf : "script parse error");
        free(pos_args);
        ag_buf_destroy(&script);
        return 1;
    }
    ag_buf_destroy(&script);

    int exit_code = 0;
    bool ok = true;

    if (opts.in_place) {
        if (input_count == 0) {
            fprintf(stderr, "csed: -i requires at least one input file\n");
            ok = false;
        } else {
            for (size_t i = 0; i < input_count; ++i) {
                if (!exec_in_place_file(&prog, &opts, inputs[i], &exit_code)) {
                    ok = false;
                }
            }
        }
    } else {
        ok = csed_exec_files(&prog, &opts, inputs, input_count, STDOUT_FILENO, &exit_code, err_buf,
                             sizeof(err_buf));
        if (!ok && err_buf[0] != '\0') {
            fprintf(stderr, "csed: %s\n", err_buf);
        }
    }

    csed_prog_destroy(&prog);
    free(pos_args);

    if (!ok) {
        return exit_code != 0 ? exit_code : 1;
    }
    return exit_code;
}
