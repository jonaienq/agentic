#include "lock.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <signal.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

static volatile sig_atomic_t g_alarm_fired = 0;
static volatile sig_atomic_t g_wait_term_sig = 0;

static void on_sigalrm(int sig) {
    (void)sig;
    g_alarm_fired = 1;
}

static void on_wait_term(int sig) {
    g_wait_term_sig = (sig_atomic_t)sig;
}

static int mode_to_flock_op(cflock_mode_t mode) {
    switch (mode) {
    case CFLOCK_MODE_SH:
        return LOCK_SH;
    case CFLOCK_MODE_UN:
        return LOCK_UN;
    case CFLOCK_MODE_EX:
    default:
        return LOCK_EX;
    }
}

static short mode_to_fcntl_type(cflock_mode_t mode) {
    switch (mode) {
    case CFLOCK_MODE_SH:
        return F_RDLCK;
    case CFLOCK_MODE_UN:
        return F_UNLCK;
    case CFLOCK_MODE_EX:
    default:
        return F_WRLCK;
    }
}

static int do_lock_call(int fd, cflock_mode_t mode, bool use_fcntl, bool nonblock) {
    if (!use_fcntl) {
        int op = mode_to_flock_op(mode);
        if (mode != CFLOCK_MODE_UN && nonblock) {
            op |= LOCK_NB;
        }
        return flock(fd, op);
    }

    struct flock fl = {
        .l_start = 0,
        .l_len = 0,
        .l_pid = 0,
        .l_type = mode_to_fcntl_type(mode),
        .l_whence = SEEK_SET,
    };
#if defined(F_OFD_SETLK) && defined(F_OFD_SETLKW)
    int ofd_cmd = (nonblock || mode == CFLOCK_MODE_UN) ? F_OFD_SETLK : F_OFD_SETLKW;
    int rc = fcntl(fd, ofd_cmd, &fl);
    if (rc == 0 || errno != EINVAL) {
        return rc;
    }
#endif
    int posix_cmd = (nonblock || mode == CFLOCK_MODE_UN) ? F_SETLK : F_SETLKW;
    return fcntl(fd, posix_cmd, &fl);
}

int64_t cflock_now_monotonic_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0;
    }
    return (int64_t)ts.tv_sec * 1000000000LL + (int64_t)ts.tv_nsec;
}

int64_t cflock_now_realtime_sec(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_REALTIME, &ts) != 0) {
        return 0;
    }
    return (int64_t)ts.tv_sec;
}

static void write_2d(char *dst, int v) {
    if (v < 0) v = 0;
    if (v > 99) v %= 100;
    dst[0] = (char)('0' + (v / 10));
    dst[1] = (char)('0' + (v % 10));
}

void cflock_format_iso8601(int64_t epoch_sec, char out[32]) {
    time_t t = (time_t)epoch_sec;
    struct tm tm_utc;
    if (gmtime_r(&t, &tm_utc) == nullptr) {
        memcpy(out, "1970-01-01T00:00:00Z", 21);
        return;
    }
    int64_t year64 = (int64_t)tm_utc.tm_year + 1900LL;
    int year = year64 < 0 ? 0 : (year64 > 9999 ? 9999 : (int)year64);
    out[0] = (char)('0' + (year / 1000) % 10);
    out[1] = (char)('0' + (year / 100) % 10);
    out[2] = (char)('0' + (year / 10) % 10);
    out[3] = (char)('0' + (year % 10));
    out[4] = '-';
    write_2d(out + 5, tm_utc.tm_mon + 1);
    out[7] = '-';
    write_2d(out + 8, tm_utc.tm_mday);
    out[10] = 'T';
    write_2d(out + 11, tm_utc.tm_hour);
    out[13] = ':';
    write_2d(out + 14, tm_utc.tm_min);
    out[16] = ':';
    write_2d(out + 17, tm_utc.tm_sec);
    out[19] = 'Z';
    out[20] = '\0';
}

bool cflock_parse_nonneg_int(const char *str, int *out_val) {
    if (str == nullptr || str[0] == '\0') {
        return false;
    }
    int64_t acc = 0;
    for (const unsigned char *p = (const unsigned char *)str; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') {
            return false;
        }
        int digit = (int)(*p - '0');
        if (acc > (INT_MAX - digit) / 10) {
            return false;
        }
        acc = acc * 10 + digit;
    }
    *out_val = (int)acc;
    return true;
}

bool cflock_parse_timeout_ns(const char *str, int64_t *out_ns) {
    if (str == nullptr || str[0] == '\0') {
        return false;
    }
    const unsigned char *p = (const unsigned char *)str;
    if (*p == '+') {
        ++p;
    }
    if (*p == '\0') {
        return false;
    }

    // Cap at 10^9 seconds (~31.7 years) so nanoseconds safely fit in int64_t (max ~9.2e9s).
    constexpr int64_t k_max_ns = 1000000000LL * 1000000000LL;
    constexpr int64_t k_exp_clamp = 1000000LL;

    // Parse normalized base-10 mantissa (up to 18 significant digits) + decimal exponent so
    // scientific notation like "0.0000000001e10" or "0.0000000001e100" is exact and never
    // silently collapses to 0 ns (non-blocking) or overflows.
    uint64_t mantissa = 0;
    int sig_digits = 0;
    int64_t dec_exp = 0;
    bool saw_digit = false;
    bool nonzero_tail = false;

    while (*p >= '0' && *p <= '9') {
        saw_digit = true;
        uint64_t d = (uint64_t)(*p - '0');
        if (mantissa == 0 && d == 0) {
            // Skip leading zeros
        } else if (sig_digits < 18) {
            mantissa = mantissa * 10ULL + d;
            sig_digits++;
        } else {
            if (d != 0) {
                nonzero_tail = true;
            }
            if (dec_exp < k_exp_clamp) {
                dec_exp++;
            }
        }
        ++p;
    }

    if (*p == '.') {
        ++p;
        while (*p >= '0' && *p <= '9') {
            saw_digit = true;
            uint64_t d = (uint64_t)(*p - '0');
            if (mantissa == 0 && d == 0) {
                if (dec_exp > -k_exp_clamp) {
                    dec_exp--;
                }
            } else if (sig_digits < 18) {
                mantissa = mantissa * 10ULL + d;
                sig_digits++;
                if (dec_exp > -k_exp_clamp) {
                    dec_exp--;
                }
            } else if (d != 0) {
                nonzero_tail = true;
            }
            ++p;
        }
    }

    if (!saw_digit) {
        return false;
    }

    int64_t exp10 = 0;
    if (*p == 'e' || *p == 'E') {
        ++p;
        bool neg_exp = false;
        if (*p == '-') {
            neg_exp = true;
            ++p;
        } else if (*p == '+') {
            ++p;
        }
        if (*p < '0' || *p > '9') {
            return false;
        }
        while (*p >= '0' && *p <= '9') {
            int64_t d = (int64_t)(*p - '0');
            if (exp10 < k_exp_clamp) {
                exp10 = exp10 * 10 + d;
            }
            ++p;
        }
        if (neg_exp) {
            exp10 = -exp10;
        }
    }

    if (*p != '\0') {
        return false;
    }

    if (mantissa == 0) {
        *out_ns = 0;
        return true;
    }

    // Value in nanoseconds = mantissa * 10^(dec_exp + exp10 + 9) (+ tiny nonzero_tail)
    int64_t ns_exp = dec_exp + exp10 + 9;
    int64_t total_ns = (int64_t)mantissa;

    if (ns_exp > 0) {
        if (ns_exp > 18) {
            return false;
        }
        for (int64_t i = 0; i < ns_exp; ++i) {
            if (ckd_mul(&total_ns, total_ns, 10)) {
                return false;
            }
        }
        // Any dropped tail digits with positive ns_exp would have added at least 1 ns;
        // if total_ns is already at the cap, adding tail overflows the cap.
        if (nonzero_tail && total_ns == k_max_ns) {
            return false;
        }
    } else if (ns_exp < 0) {
        int64_t shift = -ns_exp;
        if (shift > 18) {
            total_ns = 1;
        } else {
            bool lost_nonzero = nonzero_tail;
            for (int64_t i = 0; i < shift; ++i) {
                if (total_ns % 10 != 0) {
                    lost_nonzero = true;
                }
                total_ns /= 10;
            }
            if (total_ns == 0 && lost_nonzero) {
                total_ns = 1;
            }
        }
    }

    if (total_ns > k_max_ns) {
        return false;
    }
    *out_ns = total_ns;
    return true;
}

AG_COLD static bool set_err(ag_buf_t *err_msg, const char *msg) {
    if (err_msg != nullptr) {
        err_msg->len = 0;
        (void)ag_buf_append_str(err_msg, msg);
    }
    return false;
}

AG_COLD static bool set_err2(ag_buf_t *err_msg, const char *a, const char *b) {
    if (err_msg != nullptr) {
        err_msg->len = 0;
        (void)ag_buf_append_str(err_msg, a);
        (void)ag_buf_append_str(err_msg, b);
    }
    return false;
}

static bool parse_conflict_code(const char *val, cflock_opts_t *opts, ag_buf_t *err_msg) {
    int code = 0;
    if (!cflock_parse_nonneg_int(val, &code) || code > 255) {
        return set_err2(err_msg, "invalid conflict exit code: ", val);
    }
    opts->conflict_exit_code = code;
    return true;
}

static bool parse_timeout_opt(const char *val, cflock_opts_t *opts, ag_buf_t *err_msg) {
    int64_t ns = 0;
    if (!cflock_parse_timeout_ns(val, &ns)) {
        return set_err2(err_msg, "invalid timeout value: ", val);
    }
    opts->has_timeout = true;
    opts->timeout_ns = ns;
    return true;
}

enum {
    LOPT_EXCLUSIVE = 1,
    LOPT_SHARED,
    LOPT_UNLOCK,
    LOPT_NONBLOCK,
    LOPT_TIMEOUT,
    LOPT_CONFLICT,
    LOPT_CLOSE,
    LOPT_NO_FORK,
    LOPT_NO_META,
    LOPT_FCNTL,
    LOPT_FD,
    LOPT_STATUS,
    LOPT_JSON,
    LOPT_VERBOSE,
    LOPT_LABEL,
    LOPT_COMMAND,
    LOPT_HELP,
    LOPT_VERSION,
};

static int match_long_opt(const char *opt, size_t klen) {
    static const struct {
        const char *name;
        uint8_t id;
    } k_opts[] = {
        {"exclusive", LOPT_EXCLUSIVE},
        {"shared", LOPT_SHARED},
        {"unlock", LOPT_UNLOCK},
        {"nonblock", LOPT_NONBLOCK},
        {"nb", LOPT_NONBLOCK},
        {"timeout", LOPT_TIMEOUT},
        {"wait", LOPT_TIMEOUT},
        {"conflict-exit-code", LOPT_CONFLICT},
        {"close", LOPT_CLOSE},
        {"no-fork", LOPT_NO_FORK},
        {"no-meta", LOPT_NO_META},
        {"fcntl", LOPT_FCNTL},
        {"fd", LOPT_FD},
        {"status", LOPT_STATUS},
        {"json", LOPT_JSON},
        {"verbose", LOPT_VERBOSE},
        {"label", LOPT_LABEL},
        {"command", LOPT_COMMAND},
        {"help", LOPT_HELP},
        {"version", LOPT_VERSION},
    };
    for (size_t idx = 0; idx < sizeof(k_opts) / sizeof(k_opts[0]); ++idx) {
        if (strlen(k_opts[idx].name) == klen && memcmp(opt, k_opts[idx].name, klen) == 0) {
            return (int)k_opts[idx].id;
        }
    }
    return 0;
}

static bool opt_takes_val(int id) {
    return id == LOPT_TIMEOUT || id == LOPT_CONFLICT || id == LOPT_LABEL || id == LOPT_COMMAND ||
           id == LOPT_FD;
}

static bool apply_opt(int id, const char *val, cflock_opts_t *opts, ag_buf_t *err_msg) {
    switch (id) {
    case LOPT_EXCLUSIVE:
        opts->mode = CFLOCK_MODE_EX;
        return true;
    case LOPT_SHARED:
        opts->mode = CFLOCK_MODE_SH;
        return true;
    case LOPT_UNLOCK:
        opts->mode = CFLOCK_MODE_UN;
        return true;
    case LOPT_NONBLOCK:
        opts->nonblock = true;
        return true;
    case LOPT_TIMEOUT:
        return parse_timeout_opt(val, opts, err_msg);
    case LOPT_CONFLICT:
        return parse_conflict_code(val, opts, err_msg);
    case LOPT_CLOSE:
        opts->close_before_exec = true;
        return true;
    case LOPT_NO_FORK:
        opts->no_fork = true;
        return true;
    case LOPT_NO_META:
        opts->no_meta = true;
        return true;
    case LOPT_FCNTL:
        opts->use_fcntl = true;
        return true;
    case LOPT_FD: {
        int fd_num = -1;
        if (!cflock_parse_nonneg_int(val, &fd_num)) {
            return set_err2(err_msg, "invalid file descriptor: ", val);
        }
        opts->fd_mode = true;
        opts->explicit_fd = true;
        opts->target_fd = fd_num;
        return true;
    }
    case LOPT_STATUS:
        opts->status_mode = true;
        return true;
    case LOPT_JSON:
        opts->json_output = true;
        return true;
    case LOPT_VERBOSE:
        opts->verbose = true;
        return true;
    case LOPT_LABEL:
        opts->label = val;
        return true;
    case LOPT_COMMAND:
        opts->shell_cmd = val;
        return true;
    case LOPT_HELP:
        opts->show_help = true;
        return true;
    case LOPT_VERSION:
        opts->show_version = true;
        return true;
    default:
        return false;
    }
}

static int match_short_opt(char ch) {
    static const char k_chars[] = "xsunoFhVwEc";
    static const uint8_t k_ids[] = {
        LOPT_EXCLUSIVE, LOPT_SHARED, LOPT_UNLOCK, LOPT_NONBLOCK, LOPT_CLOSE,   LOPT_NO_FORK,
        LOPT_HELP,      LOPT_VERSION, LOPT_TIMEOUT, LOPT_CONFLICT, LOPT_COMMAND,
    };
    const char *p = strchr(k_chars, ch);
    return p != nullptr ? (int)k_ids[p - k_chars] : 0;
}

bool cflock_parse_args(int argc, char **argv, cflock_opts_t *opts, ag_buf_t *err_msg) {
    *opts = (cflock_opts_t){
        .mode = CFLOCK_MODE_EX,
        .timeout_ns = -1,
        .conflict_exit_code = CFLOCK_DEFAULT_CONFLICT_CODE,
        .target_fd = -1,
    };

    int i = 1;
    bool end_of_opts = false;

    while (i < argc) {
        const char *arg = argv[i];

        if (!end_of_opts && strcmp(arg, "--") == 0) {
            end_of_opts = true;
            ++i;
            continue;
        }

        // After target_path (outside --status), only -c/--command is accepted before command argv.
        if (opts->target_path != nullptr && !opts->status_mode) {
            if (!end_of_opts && opts->shell_cmd == nullptr) {
                const char *cmd_val = nullptr;
                if (strcmp(arg, "-c") == 0 || strcmp(arg, "--command") == 0) {
                    if (i + 1 >= argc) return set_err2(err_msg, "missing argument for ", arg);
                    cmd_val = argv[++i];
                } else if (strncmp(arg, "--command=", 10) == 0) {
                    cmd_val = arg + 10;
                } else if (arg[0] == '-' && arg[1] == 'c' && arg[2] != '\0') {
                    cmd_val = arg + 2;
                }
                if (cmd_val != nullptr) {
                    opts->shell_cmd = cmd_val;
                    if (++i < argc) return set_err(err_msg, "extra arguments after -c");
                    break;
                }
            }
            if (opts->shell_cmd != nullptr) {
                return set_err(err_msg, "cannot specify both -c and command arguments");
            }
            opts->cmd_argv = &argv[i];
            opts->cmd_argc = argc - i;
            break;
        }

        if (!end_of_opts && arg[0] == '-' && arg[1] != '\0') {
            if (arg[1] == '-') {
                const char *opt = arg + 2;
                const char *eq = strchr(opt, '=');
                size_t klen = eq != nullptr ? (size_t)(eq - opt) : strlen(opt);
                const char *val = eq != nullptr ? eq + 1 : nullptr;
                int id = match_long_opt(opt, klen);
                bool takes_val = opt_takes_val(id);
                if (id == 0 || (!takes_val && val != nullptr)) {
                    return set_err2(err_msg, "unknown option: ", arg);
                }
                if (takes_val && val == nullptr) {
                    if (i + 1 >= argc) return set_err2(err_msg, "missing argument for ", arg);
                    val = argv[++i];
                }
                if (!apply_opt(id, val, opts, err_msg)) return false;
                if (opts->show_help || opts->show_version) return true;
                ++i;
                continue;
            }

            for (size_t j = 1; arg[j] != '\0'; ++j) {
                int id = match_short_opt(arg[j]);
                if (id == 0) {
                    char bad[3] = {'-', arg[j], '\0'};
                    return set_err2(err_msg, "unknown option: ", bad);
                }
                const char *val = nullptr;
                bool takes_val = opt_takes_val(id);
                if (takes_val) {
                    if (arg[j + 1] != '\0') {
                        val = &arg[j + 1];
                    } else if (i + 1 < argc) {
                        val = argv[++i];
                    } else {
                        char bad[3] = {'-', arg[j], '\0'};
                        return set_err2(err_msg, "missing argument for ", bad);
                    }
                }
                if (!apply_opt(id, val, opts, err_msg)) return false;
                if (opts->show_help || opts->show_version) return true;
                if (takes_val) break;
            }
            ++i;
            continue;
        }

        if (opts->explicit_fd) {
            if (opts->status_mode) {
                return set_err(err_msg, "--status cannot be combined with --fd");
            }
            if (opts->shell_cmd != nullptr) {
                return set_err(err_msg, "cannot specify both -c and command arguments");
            }
            opts->cmd_argv = &argv[i];
            opts->cmd_argc = argc - i;
            break;
        }

        if (opts->target_path == nullptr) {
            opts->target_path = arg;
            ++i;
            continue;
        }
        return set_err2(err_msg, "unexpected argument: ", arg);
    }

    if (opts->show_help || opts->show_version) return true;
    if (!opts->explicit_fd && opts->target_path == nullptr) {
        return set_err(err_msg, "missing lock target");
    }
    if (opts->status_mode) {
        if (opts->explicit_fd) {
            return set_err(err_msg, "--status cannot be combined with --fd");
        }
        if (opts->cmd_argv != nullptr || opts->shell_cmd != nullptr) {
            return set_err(err_msg, "--status cannot be combined with a command");
        }
        return true;
    }
    if (opts->close_before_exec && opts->no_fork) {
        return set_err(err_msg, "cannot use --close with --no-fork");
    }
    if (opts->explicit_fd) {
        if (opts->mode == CFLOCK_MODE_UN &&
            (opts->cmd_argv != nullptr || opts->shell_cmd != nullptr)) {
            return set_err(err_msg, "--unlock cannot be combined with a command");
        }
        return true;
    }
    if (opts->cmd_argv == nullptr && opts->shell_cmd == nullptr) {
        int fd_num = -1;
        if (!cflock_parse_nonneg_int(opts->target_path, &fd_num)) {
            return set_err(err_msg, "missing command");
        }
        opts->fd_mode = true;
        opts->target_fd = fd_num;
        return true;
    }
    if (opts->mode == CFLOCK_MODE_UN) {
        return set_err(err_msg, "--unlock requires a file descriptor");
    }
    return true;
}

static void copy_trunc(char *dst, size_t cap, const char *src) {
    if (src == nullptr || cap == 0) return;
    size_t n = strlen(src);
    if (n >= cap) n = cap - 1;
    memcpy(dst, src, n);
    dst[n] = '\0';
}

void cflock_build_self_meta(const char *label, const char *shell_cmd, char *const *cmd_argv,
                            int cmd_argc, cflock_meta_t *out) {
    *out = (cflock_meta_t){0};
    out->valid = true;
    out->pid = (int64_t)getpid();
    out->ppid = (int64_t)getppid();
    out->uid = (int64_t)getuid();
    out->since_epoch = cflock_now_realtime_sec();
    cflock_format_iso8601(out->since_epoch, out->since);
    copy_trunc(out->label, sizeof(out->label), label);

    if (shell_cmd != nullptr) {
        copy_trunc(out->cmd, sizeof(out->cmd), shell_cmd);
    } else if (cmd_argv != nullptr && cmd_argc > 0) {
        size_t pos = 0;
        size_t cap = sizeof(out->cmd) - 1;
        for (int i = 0; i < cmd_argc && pos < cap; ++i) {
            if (i > 0) out->cmd[pos++] = ' ';
            const char *part = cmd_argv[i] != nullptr ? cmd_argv[i] : "";
            size_t plen = strlen(part);
            if (plen > cap - pos) plen = cap - pos;
            memcpy(out->cmd + pos, part, plen);
            pos += plen;
        }
        out->cmd[pos] = '\0';
    }
}

static bool append_json_str(ag_buf_t *b, const char *s) {
    if (!ag_buf_append_ch(b, '"')) return false;
    static const char k_hex[] = "0123456789abcdef";
    for (const unsigned char *p = (const unsigned char *)s; *p != '\0'; ++p) {
        unsigned char c = *p;
        char esc[6];
        size_t elen = 0;
        if (c == '"' || c == '\\') {
            esc[0] = '\\';
            esc[1] = (char)c;
            elen = 2;
        } else if (c == '\b' || c == '\f' || c == '\n' || c == '\r' || c == '\t') {
            static const char k_ctl[] = "\b\f\n\r\t";
            static const char k_rep[] = "bfnrt";
            esc[0] = '\\';
            esc[1] = k_rep[strchr(k_ctl, (int)c) - k_ctl];
            elen = 2;
        } else if (c < 0x20 || c == 0x7f) {
            esc[0] = '\\';
            esc[1] = 'u';
            esc[2] = '0';
            esc[3] = '0';
            esc[4] = k_hex[c >> 4];
            esc[5] = k_hex[c & 0xf];
            elen = 6;
        }
        if (elen > 0) {
            if (!ag_buf_append(b, esc, elen)) return false;
        } else if (!ag_buf_append_ch(b, (char)c)) {
            return false;
        }
    }
    return ag_buf_append_ch(b, '"');
}

static bool append_meta_obj(const cflock_meta_t *meta, bool with_age, int64_t age_sec,
                            ag_buf_t *out) {
    bool ok = ag_buf_append_str(out, "{\"pid\":") && ag_buf_append_i64(out, meta->pid) &&
              ag_buf_append_str(out, ",\"ppid\":") && ag_buf_append_i64(out, meta->ppid) &&
              ag_buf_append_str(out, ",\"uid\":") && ag_buf_append_i64(out, meta->uid) &&
              ag_buf_append_str(out, ",\"since\":") && append_json_str(out, meta->since) &&
              ag_buf_append_str(out, ",\"since_epoch\":") &&
              ag_buf_append_i64(out, meta->since_epoch);
    if (ok && with_age) {
        ok = ag_buf_append_str(out, ",\"age_sec\":") && ag_buf_append_i64(out, age_sec);
    }
    return ok && ag_buf_append_str(out, ",\"label\":") && append_json_str(out, meta->label) &&
           ag_buf_append_str(out, ",\"cmd\":") && append_json_str(out, meta->cmd) &&
           ag_buf_append_ch(out, '}');
}

bool cflock_format_meta_json(const cflock_meta_t *meta, ag_buf_t *out) {
    return append_meta_obj(meta, false, 0, out) && ag_buf_append_ch(out, '\n');
}

typedef struct {
    const char *s;
    size_t len;
    size_t pos;
} json_cur_t;

static void json_skip_ws(json_cur_t *c) {
    while (c->pos < c->len) {
        unsigned char ch = (unsigned char)c->s[c->pos];
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') {
            c->pos++;
        } else {
            break;
        }
    }
}

static int hex_val(char ch) {
    if (ch >= '0' && ch <= '9') return ch - '0';
    if (ch >= 'a' && ch <= 'f') return ch - 'a' + 10;
    if (ch >= 'A' && ch <= 'F') return ch - 'A' + 10;
    return -1;
}

static bool json_parse_string(json_cur_t *c, char *dst, size_t dst_cap) {
    json_skip_ws(c);
    if (c->pos >= c->len || c->s[c->pos] != '"') {
        return false;
    }
    c->pos++;
    size_t out_len = 0;
    while (c->pos < c->len) {
        char ch = c->s[c->pos++];
        if (ch == '"') {
            if (dst != nullptr && dst_cap > 0) {
                dst[out_len] = '\0';
            }
            return true;
        }
        if (ch == '\\') {
            if (c->pos >= c->len) {
                return false;
            }
            char esc = c->s[c->pos++];
            char decoded = 0;
            switch (esc) {
            case '"':
                decoded = '"';
                break;
            case '\\':
                decoded = '\\';
                break;
            case '/':
                decoded = '/';
                break;
            case 'b':
                decoded = '\b';
                break;
            case 'f':
                decoded = '\f';
                break;
            case 'n':
                decoded = '\n';
                break;
            case 'r':
                decoded = '\r';
                break;
            case 't':
                decoded = '\t';
                break;
            case 'u': {
                if (c->pos + 4 > c->len) {
                    return false;
                }
                int h0 = hex_val(c->s[c->pos]);
                int h1 = hex_val(c->s[c->pos + 1]);
                int h2 = hex_val(c->s[c->pos + 2]);
                int h3 = hex_val(c->s[c->pos + 3]);
                if (h0 < 0 || h1 < 0 || h2 < 0 || h3 < 0) {
                    return false;
                }
                c->pos += 4;
                unsigned cp = (unsigned)((h0 << 12) | (h1 << 8) | (h2 << 4) | h3);
                if (cp == 0) {
                    return false;
                }
                if (cp < 0x80) {
                    decoded = (char)cp;
                } else {
                    decoded = '?';
                }
                break;
            }
            default:
                return false;
            }
            if (dst != nullptr && out_len + 1 < dst_cap) {
                dst[out_len++] = decoded;
            }
        } else {
            if ((unsigned char)ch < 0x20) {
                return false;
            }
            if (dst != nullptr && out_len + 1 < dst_cap) {
                dst[out_len++] = ch;
            }
        }
    }
    return false;
}

static bool json_parse_i64(json_cur_t *c, int64_t *out) {
    json_skip_ws(c);
    if (c->pos >= c->len) {
        return false;
    }
    bool neg = false;
    if (c->s[c->pos] == '-') {
        neg = true;
        c->pos++;
    }
    if (c->pos >= c->len || c->s[c->pos] < '0' || c->s[c->pos] > '9') {
        return false;
    }
    uint64_t acc = 0;
    uint64_t limit = neg ? ((uint64_t)INT64_MAX + 1ULL) : (uint64_t)INT64_MAX;
    while (c->pos < c->len && c->s[c->pos] >= '0' && c->s[c->pos] <= '9') {
        uint64_t d = (uint64_t)(c->s[c->pos] - '0');
        if (acc > (limit - d) / 10ULL) {
            return false;
        }
        acc = acc * 10ULL + d;
        c->pos++;
    }
    if (neg) {
        if (acc == (uint64_t)INT64_MAX + 1ULL) {
            *out = INT64_MIN;
        } else {
            *out = -(int64_t)acc;
        }
    } else {
        *out = (int64_t)acc;
    }
    return true;
}

AG_COLD static bool json_skip_value(json_cur_t *c, int depth) {
    if (depth > 8) return false;
    json_skip_ws(c);
    if (c->pos >= c->len) return false;
    char ch = c->s[c->pos];
    if (ch == '"') return json_parse_string(c, nullptr, 0);
    if (ch == '{' || ch == '[') {
        bool is_obj = (ch == '{');
        char close_ch = is_obj ? '}' : ']';
        c->pos++;
        json_skip_ws(c);
        if (c->pos < c->len && c->s[c->pos] == close_ch) {
            c->pos++;
            return true;
        }
        for (;;) {
            if (is_obj) {
                if (!json_parse_string(c, nullptr, 0)) return false;
                json_skip_ws(c);
                if (c->pos >= c->len || c->s[c->pos] != ':') return false;
                c->pos++;
            }
            if (!json_skip_value(c, depth + 1)) return false;
            json_skip_ws(c);
            if (c->pos >= c->len) return false;
            if (c->s[c->pos] == ',') {
                c->pos++;
                continue;
            }
            if (c->s[c->pos] == close_ch) {
                c->pos++;
                return true;
            }
            return false;
        }
    }
    // Literal (true/false/null) or number
    if (ch == 't' || ch == 'f' || ch == 'n') {
        static const char *const k_lit[3] = {"true", "false", "null"};
        for (int k = 0; k < 3; ++k) {
            size_t n = strlen(k_lit[k]);
            if (c->pos + n <= c->len && memcmp(c->s + c->pos, k_lit[k], n) == 0) {
                c->pos += n;
                return true;
            }
        }
        return false;
    }
    if (ch == '-' || (ch >= '0' && ch <= '9')) {
        if (ch == '-') c->pos++;
        if (c->pos >= c->len || c->s[c->pos] < '0' || c->s[c->pos] > '9') return false;
        while (c->pos < c->len) {
            char d = c->s[c->pos];
            if ((d >= '0' && d <= '9') || d == '.' || d == 'e' || d == 'E' || d == '+' ||
                d == '-') {
                c->pos++;
            } else {
                break;
            }
        }
        return true;
    }
    return false;
}

void cflock_parse_meta_json(const char *data, size_t len, cflock_meta_t *out) {
    *out = (cflock_meta_t){0};
    if (data == nullptr || len == 0) return;
    json_cur_t cur = {.s = data, .len = len, .pos = 0};
    json_skip_ws(&cur);
    if (cur.pos >= cur.len || cur.s[cur.pos] != '{') return;
    cur.pos++;

    bool has_pid = false;
    json_skip_ws(&cur);
    if (cur.pos < cur.len && cur.s[cur.pos] == '}') return;

    for (;;) {
        char key[32];
        if (!json_parse_string(&cur, key, sizeof(key))) goto fail;
        json_skip_ws(&cur);
        if (cur.pos >= cur.len || cur.s[cur.pos] != ':') goto fail;
        cur.pos++;

        bool ok = false;
        if (strcmp(key, "pid") == 0) {
            ok = json_parse_i64(&cur, &out->pid);
            has_pid |= ok;
        } else if (strcmp(key, "ppid") == 0) {
            ok = json_parse_i64(&cur, &out->ppid);
        } else if (strcmp(key, "uid") == 0) {
            ok = json_parse_i64(&cur, &out->uid);
        } else if (strcmp(key, "since_epoch") == 0) {
            ok = json_parse_i64(&cur, &out->since_epoch);
        } else if (strcmp(key, "since") == 0) {
            ok = json_parse_string(&cur, out->since, sizeof(out->since));
        } else if (strcmp(key, "label") == 0) {
            ok = json_parse_string(&cur, out->label, sizeof(out->label));
        } else if (strcmp(key, "cmd") == 0) {
            ok = json_parse_string(&cur, out->cmd, sizeof(out->cmd));
        } else {
            ok = json_skip_value(&cur, 0);
        }
        if (!ok) goto fail;

        json_skip_ws(&cur);
        if (cur.pos >= cur.len) goto fail;
        if (cur.s[cur.pos] == ',') {
            cur.pos++;
            continue;
        }
        if (cur.s[cur.pos] == '}') {
            cur.pos++;
            break;
        }
        goto fail;
    }

    json_skip_ws(&cur);
    if (cur.pos != cur.len || !has_pid || out->pid <= 0) goto fail;
    out->valid = true;
    return;

fail:
    *out = (cflock_meta_t){0};
}

bool cflock_open_target_ex(const char *path, cflock_mode_t mode, bool want_meta, bool cloexec,
                           bool use_fcntl, int *out_fd, bool *out_can_meta) {
    *out_fd = -1;
    *out_can_meta = false;

    int extra = O_NOCTTY | (cloexec ? O_CLOEXEC : 0);
    int fd = -1;
    bool opened_rw = false;

    if (mode == CFLOCK_MODE_EX && want_meta) {
        // Use O_NOFOLLOW when opening/creating for metadata writes so a symlink lockfile path
        // cannot be tricked into overwriting or truncating an arbitrary target file (CWE-59).
        fd = open(path, O_RDWR | O_CREAT | O_NOFOLLOW | extra, 0666);
        if (fd >= 0) {
            opened_rw = true;
        } else if (errno == EISDIR || errno == EACCES || errno == EROFS || errno == EPERM) {
            if (use_fcntl) {
                fd = open(path, O_WRONLY | O_NOFOLLOW | extra);
            }
            if (fd < 0) {
                fd = open(path, O_RDONLY | O_NOFOLLOW | extra);
            }
        }
    } else if (mode == CFLOCK_MODE_EX && use_fcntl) {
        // POSIX fcntl(F_WRLCK) requires a writable file descriptor even with --no-meta.
        fd = open(path, O_RDWR | extra);
        if (fd < 0 && errno == ENOENT) {
            fd = open(path, O_RDWR | O_CREAT | O_NOFOLLOW | extra, 0666);
        } else if (fd < 0 && (errno == EACCES || errno == EPERM)) {
            fd = open(path, O_WRONLY | extra);
            if (fd < 0 && errno == ENOENT) {
                fd = open(path, O_WRONLY | O_CREAT | O_NOFOLLOW | extra, 0666);
            }
        }
    } else {
        fd = open(path, O_RDONLY | extra);
        if (fd < 0 && errno == ENOENT) {
            // Refuse to create an arbitrary file through a dangling symlink.
            fd = open(path, O_RDONLY | O_CREAT | O_NOFOLLOW | extra, 0666);
        } else if (fd < 0 && (errno == EACCES || errno == EPERM)) {
            fd = open(path, O_WRONLY | extra);
        }
    }

    if (fd < 0) {
        return false;
    }

    if (opened_rw) {
        struct stat st;
        if (fstat(fd, &st) == 0 && S_ISREG(st.st_mode)) {
            *out_can_meta = true;
        }
    }
    *out_fd = fd;
    return true;
}

bool cflock_open_target(const char *path, cflock_mode_t mode, bool want_meta, bool cloexec,
                        int *out_fd, bool *out_can_meta) {
    return cflock_open_target_ex(path, mode, want_meta, cloexec, false, out_fd, out_can_meta);
}

cflock_acquire_result_t cflock_acquire_backend(int fd, cflock_mode_t mode, bool use_fcntl,
                                               bool nonblock, int64_t timeout_ns,
                                               cflock_contended_cb on_contended, void *cb_ctx,
                                               int *out_term_sig, int64_t *out_waited_ns) {
    int64_t start_ns = (out_waited_ns != nullptr) ? cflock_now_monotonic_ns() : 0;
    if (out_term_sig != nullptr) *out_term_sig = 0;
    if (out_waited_ns != nullptr) *out_waited_ns = 0;

    if (mode == CFLOCK_MODE_UN) {
        for (;;) {
            if (do_lock_call(fd, CFLOCK_MODE_UN, use_fcntl, true) == 0) {
                if (out_waited_ns != nullptr) {
                    *out_waited_ns = cflock_now_monotonic_ns() - start_ns;
                }
                return CFLOCK_ACQ_OK;
            }
            if (errno == EINTR) continue;
            return CFLOCK_ACQ_ERR;
        }
    }

    // Fast path: nonblocking probe first (zero signal/timer/clock overhead when uncontended).
    for (;;) {
        if (do_lock_call(fd, mode, use_fcntl, true) == 0) {
            if (out_waited_ns != nullptr) {
                *out_waited_ns = cflock_now_monotonic_ns() - start_ns;
            }
            return CFLOCK_ACQ_OK;
        }
        if (errno == EINTR) continue;
        if (errno == EWOULDBLOCK || errno == EAGAIN || (use_fcntl && errno == EACCES)) {
            break;
        }
        return CFLOCK_ACQ_ERR;
    }

    if (nonblock || timeout_ns == 0) {
        if (out_waited_ns != nullptr) {
            *out_waited_ns = cflock_now_monotonic_ns() - start_ns;
        }
        return CFLOCK_ACQ_CONFLICT;
    }

    if (on_contended != nullptr) {
        on_contended(cb_ctx);
    }

    bool timed = (timeout_ns > 0);
    int64_t deadline_ns = INT64_MAX;
    if (timed) {
        if (start_ns == 0) {
            start_ns = cflock_now_monotonic_ns();
        }
        if (ckd_add(&deadline_ns, start_ns, timeout_ns)) {
            deadline_ns = INT64_MAX;
        }
    }

    g_alarm_fired = 0;
    g_wait_term_sig = 0;

    struct sigaction sa_term = {0};
    sa_term.sa_handler = on_wait_term;
    sigemptyset(&sa_term.sa_mask);
    sa_term.sa_flags = 0; // Explicitly NO SA_RESTART so blocking lock wakes up immediately!

    struct sigaction old_int = {0};
    struct sigaction old_term = {0};
    bool has_old_int = (sigaction(SIGINT, &sa_term, &old_int) == 0);
    bool has_old_term = (sigaction(SIGTERM, &sa_term, &old_term) == 0);

    struct sigaction old_alrm = {0};
    bool has_old_alrm = false;
    struct itimerval old_itimer = {0};
    bool has_old_itimer = false;

    if (timed) {
        struct sigaction sa_alrm = {0};
        sa_alrm.sa_handler = on_sigalrm;
        sigemptyset(&sa_alrm.sa_mask);
        sa_alrm.sa_flags = 0; // NO SA_RESTART!
        has_old_alrm = (sigaction(SIGALRM, &sa_alrm, &old_alrm) == 0);
        has_old_itimer = (getitimer(ITIMER_REAL, &old_itimer) == 0);
    }

    cflock_acquire_result_t res = CFLOCK_ACQ_ERR;
    int saved_errno = 0;

    for (;;) {
        if (g_wait_term_sig != 0) {
            res = CFLOCK_ACQ_INTR;
            break;
        }

        if (timed) {
            int64_t now_ns = cflock_now_monotonic_ns();
            int64_t rem_ns = deadline_ns - now_ns;
            if (rem_ns <= 0) {
                res = CFLOCK_ACQ_CONFLICT;
                break;
            }
            // Round up to microseconds without signed overflow, cap per-slice tv_sec safely below macOS 100M limit.
            int64_t rem_us = (rem_ns / 1000LL) + ((rem_ns % 1000LL) != 0 ? 1LL : 0LL);
            if (rem_us < 1) rem_us = 1;
            constexpr int64_t k_max_slice_sec = 10000000LL;
            int64_t sec = rem_us / 1000000LL;
            int64_t usec = rem_us % 1000000LL;
            if (sec > k_max_slice_sec) {
                sec = k_max_slice_sec;
                usec = 0;
            }
            struct itimerval it = {0};
            it.it_value.tv_sec = (time_t)sec;
            it.it_value.tv_usec = (suseconds_t)usec;
            // Safety re-poke interval prevents deadlock if SIGALRM fires before entering lock syscall.
            it.it_interval.tv_sec = 0;
            it.it_interval.tv_usec = 5000;

            g_alarm_fired = 0;
            if (setitimer(ITIMER_REAL, &it, nullptr) != 0) {
                saved_errno = errno;
                res = CFLOCK_ACQ_ERR;
                break;
            }
        }

        if (g_wait_term_sig != 0) {
            if (timed) {
                struct itimerval zero = {0};
                (void)setitimer(ITIMER_REAL, &zero, nullptr);
            }
            res = CFLOCK_ACQ_INTR;
            break;
        }

        int rc = do_lock_call(fd, mode, use_fcntl, false);
        saved_errno = errno;

        if (timed) {
            struct itimerval zero = {0};
            (void)setitimer(ITIMER_REAL, &zero, nullptr);
        }

        if (rc == 0) {
            res = CFLOCK_ACQ_OK;
            break;
        }

        if (saved_errno == EINTR) {
            if (g_wait_term_sig != 0) {
                res = CFLOCK_ACQ_INTR;
                break;
            }
            // Either SIGALRM fired (re-check monotonic deadline at loop top) or spurious EINTR.
            continue;
        }

        res = CFLOCK_ACQ_ERR;
        break;
    }

    if (timed) {
        if (has_old_itimer) {
            (void)setitimer(ITIMER_REAL, &old_itimer, nullptr);
        }
        if (has_old_alrm) {
            (void)sigaction(SIGALRM, &old_alrm, nullptr);
        }
    }
    if (has_old_int) {
        (void)sigaction(SIGINT, &old_int, nullptr);
    }
    if (has_old_term) {
        (void)sigaction(SIGTERM, &old_term, nullptr);
    }

    if (out_waited_ns != nullptr) {
        *out_waited_ns = cflock_now_monotonic_ns() - start_ns;
    }
    if (res == CFLOCK_ACQ_INTR && out_term_sig != nullptr) {
        *out_term_sig = (int)g_wait_term_sig;
    }
    if (res == CFLOCK_ACQ_ERR) {
        errno = saved_errno;
    }
    return res;
}

cflock_acquire_result_t cflock_acquire_ex(int fd, cflock_mode_t mode, bool nonblock,
                                          int64_t timeout_ns, cflock_contended_cb on_contended,
                                          void *cb_ctx, int *out_term_sig, int64_t *out_waited_ns) {
    return cflock_acquire_backend(fd, mode, false, nonblock, timeout_ns, on_contended, cb_ctx,
                                  out_term_sig, out_waited_ns);
}

cflock_acquire_result_t cflock_acquire(int fd, cflock_mode_t mode, bool nonblock,
                                       int64_t timeout_ns, int *out_term_sig,
                                       int64_t *out_waited_ns) {
    return cflock_acquire_ex(fd, mode, nonblock, timeout_ns, nullptr, nullptr, out_term_sig,
                             out_waited_ns);
}

static bool pwrite_all(int fd, const char *data, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t n = pwrite(fd, data + off, len - off, (off_t)off);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        off += (size_t)n;
    }
    return true;
}

bool cflock_write_meta(int fd, const cflock_meta_t *meta) {
    ag_buf_t buf;
    ag_buf_init(&buf);
    if (!cflock_format_meta_json(meta, &buf)) {
        ag_buf_destroy(&buf);
        return false;
    }

    // Write full JSON at offset 0 first, then truncate to exact length to avoid a 0-byte window
    // when replacing stale metadata from a SIGKILLed holder.
    bool ok = pwrite_all(fd, buf.data, buf.len);
    if (ok) {
        for (;;) {
            if (ftruncate(fd, (off_t)buf.len) == 0) break;
            if (errno == EINTR) continue;
            ok = false;
            break;
        }
    }
    ag_buf_destroy(&buf);
    return ok;
}

void cflock_clear_meta(int fd) {
    for (;;) {
        if (ftruncate(fd, 0) == 0) return;
        if (errno == EINTR) continue;
        return;
    }
}

bool cflock_read_meta(int fd, cflock_meta_t *out) {
    *out = (cflock_meta_t){0};
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        return false;
    }

    char buf[4096];
    size_t total = 0;
    while (total < sizeof(buf) - 1) {
        ssize_t n = pread(fd, buf + total, (sizeof(buf) - 1) - total, (off_t)total);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) break;
        total += (size_t)n;
    }
    buf[total] = '\0';
    cflock_parse_meta_json(buf, total, out);
    return out->valid;
}

bool cflock_probe_status_ex(const char *path, bool use_fcntl, bool *out_locked,
                            cflock_meta_t *out_meta) {
    *out_locked = false;
    *out_meta = (cflock_meta_t){0};

    int fd = open(path, O_RDONLY | O_NOCTTY | O_CLOEXEC | O_NONBLOCK);
    if (fd < 0) {
        if (errno == ENOENT) {
            // Non-existent file cannot be locked; stay non-destructive.
            return true;
        }
        return false;
    }

    struct stat st;
    if (fstat(fd, &st) != 0) {
        int saved = errno;
        close(fd);
        errno = saved;
        return false;
    }
    if (S_ISFIFO(st.st_mode)) {
        close(fd);
        errno = EINVAL;
        return false;
    }

    if (use_fcntl) {
        struct flock fl = {
            .l_start = 0,
            .l_len = 0,
            .l_pid = 0,
            .l_type = F_WRLCK,
            .l_whence = SEEK_SET,
        };
        int rc = -1;
        for (;;) {
#if defined(F_OFD_GETLK)
            rc = fcntl(fd, F_OFD_GETLK, &fl);
            if (rc < 0 && errno == EINVAL) {
                rc = fcntl(fd, F_GETLK, &fl);
            }
#else
            rc = fcntl(fd, F_GETLK, &fl);
#endif
            if (rc == 0) break;
            if (errno == EINTR) continue;
            break;
        }
        if (rc == 0) {
            if (fl.l_type == F_UNLCK) {
                close(fd);
                *out_locked = false;
                return true;
            }
            *out_locked = true;
            (void)cflock_read_meta(fd, out_meta);
            close(fd);
            return true;
        }
        int saved = errno;
        close(fd);
        errno = saved;
        return false;
    }

    int rc = -1;
    for (;;) {
        rc = flock(fd, LOCK_EX | LOCK_NB);
        if (rc == 0) break;
        if (errno == EINTR) continue;
        break;
    }

    if (rc == 0) {
        for (;;) {
            if (flock(fd, LOCK_UN) == 0 || errno != EINTR) break;
        }
        close(fd);
        *out_locked = false;
        return true;
    }

    if (errno == EWOULDBLOCK || errno == EAGAIN) {
        *out_locked = true;
        (void)cflock_read_meta(fd, out_meta);
        close(fd);
        return true;
    }

    int saved = errno;
    close(fd);
    errno = saved;
    return false;
}

bool cflock_probe_status(const char *path, bool *out_locked, cflock_meta_t *out_meta) {
    return cflock_probe_status_ex(path, false, out_locked, out_meta);
}

static bool append_status_token(ag_buf_t *b, const char *s) {
    bool safe_bare = true;
    for (const unsigned char *p = (const unsigned char *)s; *p != '\0'; ++p) {
        if (*p <= 0x20 || *p >= 0x7f || *p == '"' || *p == '\\') {
            safe_bare = false;
            break;
        }
    }
    return safe_bare ? ag_buf_append_str(b, s) : append_json_str(b, s);
}

AG_COLD bool cflock_format_status(bool locked, const cflock_meta_t *meta, bool json, int64_t now_epoch,
                          ag_buf_t *out) {
    if (!locked) {
        return ag_buf_append_str(out, json ? "{\"locked\":false}\n" : "unlocked\n");
    }

    bool has_meta = (meta != nullptr && meta->valid);
    int64_t age_sec = 0;
    if (has_meta && meta->since_epoch > 0 && now_epoch >= meta->since_epoch) {
        age_sec = now_epoch - meta->since_epoch;
    }

    if (json) {
        if (!has_meta) {
            return ag_buf_append_str(out, "{\"locked\":true,\"holder\":null}\n");
        }
        return ag_buf_append_str(out, "{\"locked\":true,\"holder\":") &&
               append_meta_obj(meta, true, age_sec, out) && ag_buf_append_str(out, "}\n");
    }

    if (!has_meta) {
        return ag_buf_append_str(out, "locked (no metadata)\n");
    }

    if (!ag_buf_append_str(out, "locked pid=") || !ag_buf_append_i64(out, meta->pid)) {
        return false;
    }
    if (meta->label[0] != '\0') {
        if (!ag_buf_append_str(out, " label=") || !append_status_token(out, meta->label)) {
            return false;
        }
    }
    if (!ag_buf_append_str(out, " age=") || !ag_buf_append_i64(out, age_sec) ||
        !ag_buf_append_ch(out, 's')) {
        return false;
    }
    if (meta->since[0] != '\0') {
        if (!ag_buf_append_str(out, " since=") || !append_status_token(out, meta->since)) {
            return false;
        }
    }
    if (meta->cmd[0] != '\0') {
        if (!ag_buf_append_str(out, " cmd=") || !append_json_str(out, meta->cmd)) {
            return false;
        }
    }
    return ag_buf_append_ch(out, '\n');
}
