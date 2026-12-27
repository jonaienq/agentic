#include "lock.h"

#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

static volatile sig_atomic_t g_child_pid = 0;

static void forward_signal_to_child(int sig) {
    pid_t pid = (pid_t)g_child_pid;
    if (pid > 0) {
        (void)kill(pid, sig);
    }
}

AG_COLD static void print_usage(int fd) {
    static const char k_usage[] =
        "Usage: cflock [OPTIONS] <file|dir> <cmd> [args...] | -c <sh-cmd>\n"
        "       cflock [OPTIONS] --fd <N> [-- <cmd> [args...] | -c <sh-cmd>]\n"
        "       cflock [OPTIONS] --status [--json] <file> | <fd>\n"
        "  -x,--exclusive  -s,--shared  -u,--unlock  -n,--nonblock  --fcntl  --fd N\n"
        "  -w,--timeout S  -E,--conflict-exit-code N  -o,--close  -F,--no-fork\n"
        "  -c,--command C  --label T  --no-meta  --status  --json  --verbose\n"
        "  -h,--help       -V,--version\n";
    (void)ag_write_all_fd(fd, k_usage, sizeof(k_usage) - 1);
}

AG_COLD static void log_errno(const char *prefix, const char *target, int errnum) {
    ag_buf_t b;
    ag_buf_init(&b);
    if (ag_buf_append_str(&b, "cflock: ") && ag_buf_append_str(&b, prefix) &&
        (target == nullptr || (ag_buf_append_str(&b, " '") && ag_buf_append_str(&b, target) &&
                               ag_buf_append_ch(&b, '\''))) &&
        (errnum == 0 || (ag_buf_append_str(&b, ": ") && ag_buf_append_str(&b, strerror(errnum)))) &&
        ag_buf_append_ch(&b, '\n')) {
        (void)ag_write_all_fd(STDERR_FILENO, b.data, b.len);
    }
    ag_buf_destroy(&b);
}

static void log_err(const char *msg) {
    log_errno(msg, nullptr, 0);
}

static bool append_ms(ag_buf_t *b, int64_t ns) {
    if (ns < 0) ns = 0;
    int64_t whole_ms = ns / 1000000LL;
    int64_t frac_us = (ns % 1000000LL) / 1000LL;
    char frac[4] = {
        (char)('0' + (frac_us / 100) % 10),
        (char)('0' + (frac_us / 10) % 10),
        (char)('0' + (frac_us % 10)),
        '\0',
    };
    return ag_buf_append_i64(b, whole_ms) && ag_buf_append_ch(b, '.') && ag_buf_append(b, frac, 3) &&
           ag_buf_append_str(b, "ms");
}

typedef struct {
    int fd;
    const char *target;
    bool fd_mode;
} verbose_ctx_t;

static void append_target(ag_buf_t *b, const verbose_ctx_t *vctx) {
    if (vctx->fd_mode) {
        (void)ag_buf_append_str(b, "fd ");
        (void)ag_buf_append_i64(b, vctx->fd);
    } else {
        (void)ag_buf_append_ch(b, '\'');
        (void)ag_buf_append_str(b, vctx->target);
        (void)ag_buf_append_ch(b, '\'');
    }
}

AG_COLD static void on_verbose_contended(void *raw_ctx) {
    const verbose_ctx_t *vctx = (const verbose_ctx_t *)raw_ctx;
    ag_buf_t b;
    ag_buf_init(&b);
    (void)ag_buf_append_str(&b, "cflock: waiting for lock on ");
    append_target(&b, vctx);

    if (!vctx->fd_mode) {
        cflock_meta_t holder;
        if (cflock_read_meta(vctx->fd, &holder)) {
            ag_buf_t st;
            ag_buf_init(&st);
            if (cflock_format_status(true, &holder, false, cflock_now_realtime_sec(), &st) &&
                st.len > 7) {
                // Trim leading "locked " and trailing '\n'
                (void)ag_buf_append_str(&b, " (held by ");
                (void)ag_buf_append(&b, st.data + 7, st.len - 8);
                (void)ag_buf_append_ch(&b, ')');
            }
            ag_buf_destroy(&st);
        }
    }
    (void)ag_buf_append_ch(&b, '\n');
    (void)ag_write_all_fd(STDERR_FILENO, b.data, b.len);
    ag_buf_destroy(&b);
}

AG_COLD static void log_verbose_result(const verbose_ctx_t *vctx, bool acquired, int64_t waited_ns) {
    ag_buf_t b;
    ag_buf_init(&b);
    (void)ag_buf_append_str(&b, acquired ? "cflock: acquired lock on " : "cflock: conflict on ");
    append_target(&b, vctx);
    (void)ag_buf_append_str(&b, " after ");
    (void)append_ms(&b, waited_ns);
    (void)ag_buf_append_ch(&b, '\n');
    (void)ag_write_all_fd(STDERR_FILENO, b.data, b.len);
    ag_buf_destroy(&b);
}

[[noreturn]] static void exec_child_command(const cflock_opts_t *opts) {
    if (opts->shell_cmd != nullptr) {
        char *sh_argv[4] = {
            (char *)"/bin/sh",
            (char *)"-c",
            (char *)opts->shell_cmd,
            nullptr,
        };
        execv("/bin/sh", sh_argv);
        int e = errno;
        log_errno("failed to exec", "/bin/sh", e);
        _exit(e == ENOENT ? 127 : 126);
    }

    execvp(opts->cmd_argv[0], opts->cmd_argv);
    int e = errno;
    log_errno("failed to exec", opts->cmd_argv[0], e);
    _exit(e == ENOENT ? 127 : 126);
}

AG_COLD static int run_status(const cflock_opts_t *opts) {
    bool locked = false;
    cflock_meta_t meta;
    if (!cflock_probe_status_ex(opts->target_path, opts->use_fcntl, &locked, &meta)) {
        log_errno("failed to inspect lock", opts->target_path, errno);
        return CFLOCK_EX_OSERR;
    }

    ag_buf_t out;
    ag_buf_init(&out);
    if (!cflock_format_status(locked, &meta, opts->json_output, cflock_now_realtime_sec(), &out)) {
        ag_buf_destroy(&out);
        log_err("out of memory");
        return CFLOCK_EX_OSERR;
    }
    (void)ag_write_all_fd(STDOUT_FILENO, out.data, out.len);
    ag_buf_destroy(&out);
    return locked ? 1 : 0;
}

static int run_fork_and_wait(const cflock_opts_t *opts, int lock_fd) {
    sigset_t block_set;
    sigset_t old_set;
    sigemptyset(&block_set);
    sigaddset(&block_set, SIGINT);
    sigaddset(&block_set, SIGTERM);
    (void)sigprocmask(SIG_BLOCK, &block_set, &old_set);

    pid_t pid = fork();
    if (pid < 0) {
        int e = errno;
        (void)sigprocmask(SIG_SETMASK, &old_set, nullptr);
        log_errno("fork failed", nullptr, e);
        return CFLOCK_EX_OSERR;
    }

    if (pid == 0) {
        // Child: restore default signals and mask, close lock FD if -o requested, then exec.
        (void)signal(SIGINT, SIG_DFL);
        (void)signal(SIGTERM, SIG_DFL);
        (void)signal(SIGALRM, SIG_DFL);
        (void)sigprocmask(SIG_SETMASK, &old_set, nullptr);
        if (opts->close_before_exec && lock_fd >= 0) {
            (void)close(lock_fd);
        }
        exec_child_command(opts);
    }

    // Parent: record child PID and forward SIGINT/SIGTERM cleanly.
    g_child_pid = (sig_atomic_t)pid;
    struct sigaction sa_fwd = {0};
    sa_fwd.sa_handler = forward_signal_to_child;
    sigemptyset(&sa_fwd.sa_mask);
    sa_fwd.sa_flags = SA_RESTART;

    struct sigaction old_int = {0};
    struct sigaction old_term = {0};
    (void)sigaction(SIGINT, &sa_fwd, &old_int);
    (void)sigaction(SIGTERM, &sa_fwd, &old_term);
    (void)sigprocmask(SIG_SETMASK, &old_set, nullptr);

    int status = 0;
    pid_t wr = -1;
    do {
        wr = waitpid(pid, &status, 0);
    } while (wr < 0 && errno == EINTR);

    g_child_pid = 0;
    (void)sigaction(SIGINT, &old_int, nullptr);
    (void)sigaction(SIGTERM, &old_term, nullptr);

    if (wr < 0) {
        log_errno("waitpid failed", nullptr, errno);
        return CFLOCK_EX_OSERR;
    }
    if (WIFEXITED(status)) {
        return WEXITSTATUS(status);
    }
    if (WIFSIGNALED(status)) {
        return 128 + WTERMSIG(status);
    }
    return 1;
}

int main(int argc, char **argv) {
    cflock_opts_t opts;
    ag_buf_t err_msg;
    ag_buf_init(&err_msg);

    if (!cflock_parse_args(argc, argv, &opts, &err_msg)) {
        log_err(err_msg.data != nullptr ? err_msg.data : "invalid arguments");
        ag_buf_destroy(&err_msg);
        return CFLOCK_EX_USAGE;
    }
    ag_buf_destroy(&err_msg);

    if (opts.show_help) {
        print_usage(STDOUT_FILENO);
        return 0;
    }
    if (opts.show_version) {
        static const char k_ver[] = "cflock " AGENTIC_VERSION "\n";
        (void)ag_write_all_fd(STDOUT_FILENO, k_ver, sizeof(k_ver) - 1);
        return 0;
    }

    if (opts.status_mode) {
        return run_status(&opts);
    }

    int lock_fd = -1;
    bool can_write_meta = false;

    if (opts.fd_mode) {
        lock_fd = opts.target_fd;
        if (fcntl(lock_fd, F_GETFD) < 0) {
            log_errno("invalid file descriptor", opts.target_path, errno);
            return CFLOCK_EX_OSERR;
        }
    } else {
        bool cloexec = opts.close_before_exec && !opts.no_fork;
        if (!cflock_open_target_ex(opts.target_path, opts.mode, !opts.no_meta, cloexec,
                                   opts.use_fcntl, &lock_fd, &can_write_meta)) {
            log_errno("cannot open lock target", opts.target_path, errno);
            return CFLOCK_EX_OSERR;
        }
    }

    verbose_ctx_t vctx = {
        .fd = lock_fd,
        .target = opts.target_path,
        .fd_mode = opts.fd_mode,
    };

    int term_sig = 0;
    int64_t waited_ns = 0;
    cflock_acquire_result_t acq = cflock_acquire_backend(
        lock_fd, opts.mode, opts.use_fcntl, opts.nonblock,
        opts.has_timeout ? opts.timeout_ns : -1,
        opts.verbose ? on_verbose_contended : nullptr, &vctx, &term_sig,
        opts.verbose ? &waited_ns : nullptr);

    if (acq == CFLOCK_ACQ_CONFLICT) {
        if (opts.verbose) {
            log_verbose_result(&vctx, false, waited_ns);
        }
        if (!opts.fd_mode) {
            close(lock_fd);
        }
        return opts.conflict_exit_code;
    }
    if (acq == CFLOCK_ACQ_INTR) {
        if (!opts.fd_mode) {
            close(lock_fd);
        }
        return 128 + term_sig;
    }
    if (acq != CFLOCK_ACQ_OK) {
        log_errno(opts.use_fcntl ? "fcntl lock failed" : "flock failed", opts.target_path, errno);
        if (!opts.fd_mode) {
            close(lock_fd);
        }
        return CFLOCK_EX_OSERR;
    }

    if (opts.verbose) {
        log_verbose_result(&vctx, true, waited_ns);
    }

    bool has_cmd = (opts.cmd_argv != nullptr || opts.shell_cmd != nullptr);
    if (opts.fd_mode && !has_cmd) {
        // Keep FD open (parent shell owns the open file description) and exit 0.
        return 0;
    }

    bool wrote_meta = false;
    if (!opts.fd_mode && can_write_meta && opts.mode == CFLOCK_MODE_EX && !opts.no_meta) {
        cflock_meta_t self_meta;
        cflock_build_self_meta(opts.label, opts.shell_cmd, opts.cmd_argv, opts.cmd_argc,
                               &self_meta);
        wrote_meta = cflock_write_meta(lock_fd, &self_meta);
    }

    if (opts.no_fork) {
        // Lock FD stays open across exec.
        exec_child_command(&opts);
    }

    int exit_code = run_fork_and_wait(&opts, lock_fd);

    if (wrote_meta) {
        cflock_clear_meta(lock_fd);
    }
    if (opts.fd_mode) {
        (void)cflock_acquire_backend(lock_fd, CFLOCK_MODE_UN, opts.use_fcntl, true, -1, nullptr,
                                     nullptr, nullptr, nullptr);
    } else {
        close(lock_fd);
    }
    return exit_code;
}
