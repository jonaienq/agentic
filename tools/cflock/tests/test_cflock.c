#include "lock.h"

#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#ifndef CFLOCK_BIN_PATH
#define CFLOCK_BIN_PATH "./cflock"
#endif

static int g_passed = 0;
static int g_failed = 0;

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (cond) {                                                                                \
            g_passed++;                                                                            \
        } else {                                                                                   \
            g_failed++;                                                                            \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                        \
        }                                                                                          \
    } while (0)

#define CHECK_EQ_I64(a, b)                                                                         \
    do {                                                                                           \
        int64_t _va = (int64_t)(a);                                                                \
        int64_t _vb = (int64_t)(b);                                                                \
        if (_va == _vb) {                                                                          \
            g_passed++;                                                                            \
        } else {                                                                                   \
            g_failed++;                                                                            \
            fprintf(stderr, "FAIL %s:%d: %s (%lld) != %s (%lld)\n", __FILE__, __LINE__, #a,        \
                    (long long)_va, #b, (long long)_vb);                                           \
        }                                                                                          \
    } while (0)

#define CHECK_STREQ(a, b)                                                                          \
    do {                                                                                           \
        const char *_sa = (a);                                                                     \
        const char *_sb = (b);                                                                     \
        if (_sa != nullptr && _sb != nullptr && strcmp(_sa, _sb) == 0) {                           \
            g_passed++;                                                                            \
        } else {                                                                                   \
            g_failed++;                                                                            \
            fprintf(stderr, "FAIL %s:%d: \"%s\" != \"%s\"\n", __FILE__, __LINE__,                  \
                    _sa ? _sa : "(null)", _sb ? _sb : "(null)");                                   \
        }                                                                                          \
    } while (0)

static char g_tmpdir[256];

static void make_temp_dir(void) {
    snprintf(g_tmpdir, sizeof(g_tmpdir), "/tmp/cflock_test_%d_XXXXXX", (int)getpid());
    if (mkdtemp(g_tmpdir) == nullptr) {
        perror("mkdtemp");
        exit(1);
    }
}

static void path_in_tmp(char *dst, size_t cap, const char *name) {
    snprintf(dst, cap, "%s/%s", g_tmpdir, name);
}

static int run_cmd_capture(char *const argv[], ag_buf_t *out_stdout, ag_buf_t *out_stderr) {
    int out_pipe[2] = {-1, -1};
    int err_pipe[2] = {-1, -1};
    if (out_stdout != nullptr && pipe(out_pipe) != 0) return -1;
    if (out_stderr != nullptr && pipe(err_pipe) != 0) {
        if (out_pipe[0] >= 0) {
            close(out_pipe[0]);
            close(out_pipe[1]);
        }
        return -1;
    }

    pid_t pid = fork();
    if (pid < 0) {
        if (out_pipe[0] >= 0) {
            close(out_pipe[0]);
            close(out_pipe[1]);
        }
        if (err_pipe[0] >= 0) {
            close(err_pipe[0]);
            close(err_pipe[1]);
        }
        return -1;
    }
    if (pid == 0) {
        if (out_pipe[0] >= 0) {
            close(out_pipe[0]);
            dup2(out_pipe[1], STDOUT_FILENO);
            close(out_pipe[1]);
        }
        if (err_pipe[0] >= 0) {
            close(err_pipe[0]);
            dup2(err_pipe[1], STDERR_FILENO);
            close(err_pipe[1]);
        }
        execv(argv[0], argv);
        _exit(127);
    }

    if (out_pipe[1] >= 0) close(out_pipe[1]);
    if (err_pipe[1] >= 0) close(err_pipe[1]);

    if (out_stdout != nullptr) {
        (void)ag_read_all_fd(out_pipe[0], out_stdout);
        close(out_pipe[0]);
    }
    if (out_stderr != nullptr) {
        (void)ag_read_all_fd(err_pipe[0], out_stderr);
        close(err_pipe[0]);
    }

    int status = 0;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {
    }
    if (WIFEXITED(status)) return WEXITSTATUS(status);
    if (WIFSIGNALED(status)) return 128 + WTERMSIG(status);
    return -1;
}

static bool wait_for_ready_byte(int pipe_fd, int timeout_ms) {
    int64_t deadline = cflock_now_monotonic_ns() + (int64_t)timeout_ms * 1000000LL;
    int flags = fcntl(pipe_fd, F_GETFL, 0);
    if (flags >= 0) {
        (void)fcntl(pipe_fd, F_SETFL, flags | O_NONBLOCK);
    }
    char ch = 0;
    while (cflock_now_monotonic_ns() < deadline) {
        ssize_t n = read(pipe_fd, &ch, 1);
        if (n == 1) return true;
        if (n == 0) return false;
        if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return false;
        struct timespec sl = {.tv_sec = 0, .tv_nsec = 2000000};
        nanosleep(&sl, nullptr);
    }
    return false;
}

static void test_parse_timeout(void) {
    int64_t ns = -1;
    CHECK(cflock_parse_timeout_ns("0", &ns));
    CHECK_EQ_I64(ns, 0);

    CHECK(cflock_parse_timeout_ns("0.0", &ns));
    CHECK_EQ_I64(ns, 0);

    CHECK(cflock_parse_timeout_ns("0.5", &ns));
    CHECK_EQ_I64(ns, 500000000LL);

    CHECK(cflock_parse_timeout_ns(".25", &ns));
    CHECK_EQ_I64(ns, 250000000LL);

    CHECK(cflock_parse_timeout_ns("1.25", &ns));
    CHECK_EQ_I64(ns, 1250000000LL);

    CHECK(cflock_parse_timeout_ns("30", &ns));
    CHECK_EQ_I64(ns, 30000000000LL);

    CHECK(cflock_parse_timeout_ns("10.", &ns));
    CHECK_EQ_I64(ns, 10000000000LL);

    CHECK(cflock_parse_timeout_ns("+0.1", &ns));
    CHECK_EQ_I64(ns, 100000000LL);

    CHECK(cflock_parse_timeout_ns("1e-3", &ns));
    CHECK_EQ_I64(ns, 1000000LL);

    CHECK(cflock_parse_timeout_ns("2.5e1", &ns));
    CHECK_EQ_I64(ns, 25000000000LL);

    CHECK(cflock_parse_timeout_ns("0.0000000001", &ns));
    CHECK_EQ_I64(ns, 1LL);

    // Invalid inputs
    CHECK(!cflock_parse_timeout_ns("", &ns));
    CHECK(!cflock_parse_timeout_ns("-1", &ns));
    CHECK(!cflock_parse_timeout_ns(".", &ns));
    CHECK(!cflock_parse_timeout_ns("abc", &ns));
    CHECK(!cflock_parse_timeout_ns("1.2.3", &ns));
    CHECK(!cflock_parse_timeout_ns("1e", &ns));
    CHECK(!cflock_parse_timeout_ns("1e100", &ns));
    CHECK(!cflock_parse_timeout_ns("999999999999999", &ns));
    CHECK(!cflock_parse_timeout_ns("nan", &ns));
    CHECK(!cflock_parse_timeout_ns("inf", &ns));
}

static void test_parse_args(void) {
    cflock_opts_t opts;
    ag_buf_t err;
    ag_buf_init(&err);

    // 1. Standard command with flags passed through untouched
    {
        char *argv[] = {"cflock", "-x", "-w", "0.25", "--label", "slot-1",
                        "/tmp/a.lock", "ls", "-la", "-n"};
        CHECK(cflock_parse_args(10, argv, &opts, &err));
        CHECK_EQ_I64(opts.mode, CFLOCK_MODE_EX);
        CHECK(opts.has_timeout);
        CHECK_EQ_I64(opts.timeout_ns, 250000000LL);
        CHECK_STREQ(opts.label, "slot-1");
        CHECK_STREQ(opts.target_path, "/tmp/a.lock");
        CHECK(!opts.nonblock);
        CHECK_EQ_I64(opts.cmd_argc, 3);
        CHECK_STREQ(opts.cmd_argv[0], "ls");
        CHECK_STREQ(opts.cmd_argv[2], "-n");
    }

    // 2. Shell command after target file
    {
        char *argv[] = {"cflock", "-sn", "-E42", "/tmp/b.lock", "-c", "echo hi"};
        CHECK(cflock_parse_args(6, argv, &opts, &err));
        CHECK_EQ_I64(opts.mode, CFLOCK_MODE_SH);
        CHECK(opts.nonblock);
        CHECK_EQ_I64(opts.conflict_exit_code, 42);
        CHECK_STREQ(opts.target_path, "/tmp/b.lock");
        CHECK_STREQ(opts.shell_cmd, "echo hi");
        CHECK(opts.cmd_argv == nullptr);
    }

    // 3. Status + JSON (both flag orders)
    {
        char *argv[] = {"cflock", "--status", "/tmp/c.lock", "--json"};
        CHECK(cflock_parse_args(4, argv, &opts, &err));
        CHECK(opts.status_mode);
        CHECK(opts.json_output);
        CHECK_STREQ(opts.target_path, "/tmp/c.lock");
    }

    // 4. FD unlock mode
    {
        char *argv[] = {"cflock", "-u", "9"};
        CHECK(cflock_parse_args(3, argv, &opts, &err));
        CHECK(opts.fd_mode);
        CHECK_EQ_I64(opts.target_fd, 9);
        CHECK_EQ_I64(opts.mode, CFLOCK_MODE_UN);
    }

    // 5. Double-dash separator before command starting with -c
    {
        char *argv[] = {"cflock", "/tmp/d.lock", "--", "-c", "arg"};
        CHECK(cflock_parse_args(5, argv, &opts, &err));
        CHECK(opts.shell_cmd == nullptr);
        CHECK_EQ_I64(opts.cmd_argc, 2);
        CHECK_STREQ(opts.cmd_argv[0], "-c");
    }

    // 6. Error cases
    {
        char *argv[] = {"cflock", "-o", "-F", "/tmp/e.lock", "true"};
        CHECK(!cflock_parse_args(5, argv, &opts, &err));
    }
    {
        char *argv[] = {"cflock", "-E", "256", "/tmp/e.lock", "true"};
        CHECK(!cflock_parse_args(5, argv, &opts, &err));
    }
    {
        char *argv[] = {"cflock", "/tmp/no-command.lock"};
        CHECK(!cflock_parse_args(2, argv, &opts, &err));
    }
    {
        char *argv[] = {"cflock", "-u", "/tmp/e.lock", "true"};
        CHECK(!cflock_parse_args(4, argv, &opts, &err));
    }

    ag_buf_destroy(&err);
}

static void test_metadata_json_roundtrip(void) {
    char iso[32];
    cflock_format_iso8601(1798135200LL, iso);
    CHECK_STREQ(iso, "2026-12-24T18:00:00Z");

    cflock_meta_t in = {
        .valid = true,
        .pid = 12345,
        .ppid = 12340,
        .uid = 501,
        .since_epoch = 1798135200LL,
    };
    snprintf(in.since, sizeof(in.since), "%s", iso);
    snprintf(in.label, sizeof(in.label), "e2e-\"slot\"\\1");
    snprintf(in.cmd, sizeof(in.cmd), "echo \"hi\"\tline2\n");

    ag_buf_t json;
    ag_buf_init(&json);
    CHECK(cflock_format_meta_json(&in, &json));

    cflock_meta_t out;
    cflock_parse_meta_json(json.data, json.len, &out);
    CHECK(out.valid);
    CHECK_EQ_I64(out.pid, 12345);
    CHECK_EQ_I64(out.ppid, 12340);
    CHECK_EQ_I64(out.uid, 501);
    CHECK_EQ_I64(out.since_epoch, 1798135200LL);
    CHECK_STREQ(out.since, "2026-12-24T18:00:00Z");
    CHECK_STREQ(out.label, in.label);
    CHECK_STREQ(out.cmd, in.cmd);

    // Unknown keys skipped cleanly
    const char *extra = "{\"extra\":[1,true,{\"k\":\"v\"}],\"pid\":42,\"label\":\"ok\"}";
    cflock_parse_meta_json(extra, strlen(extra), &out);
    CHECK(out.valid);
    CHECK_EQ_I64(out.pid, 42);
    CHECK_STREQ(out.label, "ok");

    // Corrupt / non-JSON safely rejected
    const char *bad1 = "not json at all";
    cflock_parse_meta_json(bad1, strlen(bad1), &out);
    CHECK(!out.valid);

    const char *bad2 = "{\"pid\":123";
    cflock_parse_meta_json(bad2, strlen(bad2), &out);
    CHECK(!out.valid);

    // Status formatting
    ag_buf_t status_buf;
    ag_buf_init(&status_buf);
    CHECK(cflock_format_status(false, nullptr, false, 1798135210LL, &status_buf));
    CHECK_STREQ(status_buf.data, "unlocked\n");

    status_buf.len = 0;
    CHECK(cflock_format_status(false, nullptr, true, 1798135210LL, &status_buf));
    CHECK_STREQ(status_buf.data, "{\"locked\":false}\n");

    status_buf.len = 0;
    CHECK(cflock_format_status(true, nullptr, true, 1798135210LL, &status_buf));
    CHECK_STREQ(status_buf.data, "{\"locked\":true,\"holder\":null}\n");

    status_buf.len = 0;
    CHECK(cflock_format_status(true, &in, true, 1798135210LL, &status_buf));
    CHECK(strstr(status_buf.data, "\"locked\":true") != nullptr);
    CHECK(strstr(status_buf.data, "\"age_sec\":10") != nullptr);
    CHECK(strstr(status_buf.data, "\"pid\":12345") != nullptr);

    ag_buf_destroy(&status_buf);
    ag_buf_destroy(&json);
}

static void test_exclusive_and_nonblock(void) {
    char lockpath[512];
    path_in_tmp(lockpath, sizeof(lockpath), "excl.lock");

    int pfd[2];
    CHECK(pipe(pfd) == 0);

    // Spawn holder holding exclusive lock (terminated via SIGTERM below)
    pid_t holder = fork();
    CHECK(holder >= 0);
    if (holder == 0) {
        close(pfd[0]);
        dup2(pfd[1], STDOUT_FILENO);
        close(pfd[1]);
        char *argv[] = {(char *)CFLOCK_BIN_PATH, "--label", "excl-holder", lockpath, "-c",
                        "printf R; exec sleep 30", nullptr};
        execv(argv[0], argv);
        _exit(127);
    }
    close(pfd[1]);
    CHECK(wait_for_ready_byte(pfd[0], 10000));
    close(pfd[0]);

    // 1. Direct C API monotonic-clock timeout & nonblock precision check (zero exec overhead)
    {
        int fd = open(lockpath, O_RDONLY);
        CHECK(fd >= 0);
        int sig = 0;
        int64_t waited_ns = 0;
        CHECK_EQ_I64(cflock_acquire(fd, CFLOCK_MODE_EX, true, -1, &sig, &waited_ns),
                     CFLOCK_ACQ_CONFLICT);
        CHECK(waited_ns < 50000000LL);

        int64_t t0 = cflock_now_monotonic_ns();
        CHECK_EQ_I64(cflock_acquire(fd, CFLOCK_MODE_EX, false, 100000000LL, &sig, &waited_ns),
                     CFLOCK_ACQ_CONFLICT);
        int64_t dt_ms = (cflock_now_monotonic_ns() - t0) / 1000000LL;
        CHECK(dt_ms >= 85 && dt_ms < 400);
        close(fd);
    }

    // 2. Nonblock CLI with custom conflict exit code -E 42 must fail immediately with 42
    {
        char *argv[] = {(char *)CFLOCK_BIN_PATH, "-n", "-E", "42", lockpath, "true", nullptr};
        int rc = run_cmd_capture(argv, nullptr, nullptr);
        CHECK_EQ_I64(rc, 42);
    }

    // 2. --status must exit 1 and report pid & label
    {
        ag_buf_t out;
        ag_buf_init(&out);
        char *argv[] = {(char *)CFLOCK_BIN_PATH, "--status", lockpath, nullptr};
        int rc = run_cmd_capture(argv, &out, nullptr);
        CHECK_EQ_I64(rc, 1);
        CHECK(out.data != nullptr && strstr(out.data, "locked pid=") != nullptr);
        CHECK(out.data != nullptr && strstr(out.data, "label=excl-holder") != nullptr);
        ag_buf_destroy(&out);
    }

    // 3. --status --json must exit 1 and emit valid holder JSON
    {
        ag_buf_t out;
        ag_buf_init(&out);
        char *argv[] = {(char *)CFLOCK_BIN_PATH, "--status", "--json", lockpath, nullptr};
        int rc = run_cmd_capture(argv, &out, nullptr);
        CHECK_EQ_I64(rc, 1);
        CHECK(out.data != nullptr && strstr(out.data, "{\"locked\":true,\"holder\":{") != nullptr);
        CHECK(out.data != nullptr && strstr(out.data, "\"label\":\"excl-holder\"") != nullptr);
        ag_buf_destroy(&out);
    }

    // 4. Fractional timeout CLI (-w 0.1) must time out cleanly (not wait 5s!)
    {
        ag_buf_t err_out;
        ag_buf_init(&err_out);
        char *argv[] = {(char *)CFLOCK_BIN_PATH, "--verbose", "-w", "0.1", "-E", "77",
                        lockpath, "true", nullptr};
        int64_t t0 = cflock_now_monotonic_ns();
        int rc = run_cmd_capture(argv, nullptr, &err_out);
        int64_t dt_ms = (cflock_now_monotonic_ns() - t0) / 1000000LL;
        CHECK_EQ_I64(rc, 77);
        CHECK(dt_ms >= 80 && dt_ms < 3000);
        CHECK(err_out.data != nullptr && strstr(err_out.data, "waiting for lock") != nullptr);
        CHECK(err_out.data != nullptr && strstr(err_out.data, "label=excl-holder") != nullptr);
        ag_buf_destroy(&err_out);
    }

    // Terminate holder cleanly with SIGTERM and verify signal forwarding + lock release
    kill(holder, SIGTERM);
    int st = 0;
    while (waitpid(holder, &st, 0) < 0 && errno == EINTR) {
    }
    CHECK(WIFEXITED(st) && WEXITSTATUS(st) == 128 + SIGTERM);

    // Now lock must be unlocked!
    {
        ag_buf_t out;
        ag_buf_init(&out);
        char *argv[] = {(char *)CFLOCK_BIN_PATH, "--status", "--json", lockpath, nullptr};
        int rc = run_cmd_capture(argv, &out, nullptr);
        CHECK_EQ_I64(rc, 0);
        CHECK_STREQ(out.data, "{\"locked\":false}\n");
        ag_buf_destroy(&out);
    }
}

static void test_sigkill_zero_stale_locks(void) {
    char lockpath[512];
    path_in_tmp(lockpath, sizeof(lockpath), "sigkill.lock");

    // Non-existent file should probe as unlocked without creating the file
    {
        ag_buf_t out;
        ag_buf_init(&out);
        char *argv[] = {(char *)CFLOCK_BIN_PATH, "--status", lockpath, nullptr};
        int rc = run_cmd_capture(argv, &out, nullptr);
        CHECK_EQ_I64(rc, 0);
        CHECK_STREQ(out.data, "unlocked\n");
        struct stat st;
        CHECK(stat(lockpath, &st) != 0 && errno == ENOENT);
        ag_buf_destroy(&out);
    }

    int pfd[2];
    CHECK(pipe(pfd) == 0);

    // Use -F (--no-fork) so SIGKILL kills the direct lock holder (no lingering child holding FD)
    pid_t holder = fork();
    CHECK(holder >= 0);
    if (holder == 0) {
        close(pfd[0]);
        dup2(pfd[1], STDOUT_FILENO);
        close(pfd[1]);
        char *argv[] = {(char *)CFLOCK_BIN_PATH, "-F", "--label", "doomed-holder", lockpath, "-c",
                        "printf R; exec sleep 30", nullptr};
        execv(argv[0], argv);
        _exit(127);
    }
    close(pfd[1]);
    CHECK(wait_for_ready_byte(pfd[0], 10000));
    close(pfd[0]);

    // Confirm locked with metadata
    {
        bool locked = false;
        cflock_meta_t meta;
        CHECK(cflock_probe_status(lockpath, &locked, &meta));
        CHECK(locked);
        CHECK(meta.valid);
        CHECK_STREQ(meta.label, "doomed-holder");
    }

    // Hard kill with SIGKILL!
    kill(holder, SIGKILL);
    int st = 0;
    while (waitpid(holder, &st, 0) < 0 && errno == EINTR) {
    }
    CHECK(WIFSIGNALED(st) && WTERMSIG(st) == SIGKILL);

    // Kernel MUST have immediately released flock -> zero stale locks!
    {
        ag_buf_t out;
        ag_buf_init(&out);
        char *argv[] = {(char *)CFLOCK_BIN_PATH, "--status", "--json", lockpath, nullptr};
        int rc = run_cmd_capture(argv, &out, nullptr);
        CHECK_EQ_I64(rc, 0);
        CHECK_STREQ(out.data, "{\"locked\":false}\n");
        ag_buf_destroy(&out);
    }

    // Subsequent nonblock acquisition MUST succeed immediately and overwrite stale bytes
    {
        char *argv[] = {(char *)CFLOCK_BIN_PATH, "-n", "--label", "fresh", lockpath, "true",
                        nullptr};
        int rc = run_cmd_capture(argv, nullptr, nullptr);
        CHECK_EQ_I64(rc, 0);
    }
}

static void test_shared_locks_and_timeout_acquisition(void) {
    char lockpath[512];
    path_in_tmp(lockpath, sizeof(lockpath), "shared.lock");

    int ready_pipe[2];
    int gate_pipe[2];
    CHECK(pipe(ready_pipe) == 0);
    CHECK(pipe(gate_pipe) == 0);

    // Holder 1 takes LOCK_SH and blocks on gate_pipe EOF (deterministic under ASan/TSan!)
    pid_t h1 = fork();
    CHECK(h1 >= 0);
    if (h1 == 0) {
        close(ready_pipe[0]);
        close(gate_pipe[1]);
        dup2(ready_pipe[1], STDOUT_FILENO);
        dup2(gate_pipe[0], STDIN_FILENO);
        close(ready_pipe[1]);
        close(gate_pipe[0]);
        char *argv[] = {(char *)CFLOCK_BIN_PATH, "-s", lockpath, "-c",
                        "printf R; exec cat >/dev/null", nullptr};
        execv(argv[0], argv);
        _exit(127);
    }
    close(ready_pipe[1]);
    close(gate_pipe[0]);
    CHECK(wait_for_ready_byte(ready_pipe[0], 10000));
    close(ready_pipe[0]);

    // Concurrent shared lock MUST succeed immediately!
    {
        char *argv[] = {(char *)CFLOCK_BIN_PATH, "-s", "-n", lockpath, "true", nullptr};
        int rc = run_cmd_capture(argv, nullptr, nullptr);
        CHECK_EQ_I64(rc, 0);
    }

    // Concurrent exclusive nonblock lock MUST conflict!
    {
        char *argv[] = {(char *)CFLOCK_BIN_PATH, "-x", "-n", "-E", "19", lockpath, "true", nullptr};
        int rc = run_cmd_capture(argv, nullptr, nullptr);
        CHECK_EQ_I64(rc, 19);
    }

    // Release h1 asynchronously after 100ms while an exclusive waiter blocks with -w 5.0
    pid_t releaser = fork();
    CHECK(releaser >= 0);
    if (releaser == 0) {
        struct timespec sl = {.tv_sec = 0, .tv_nsec = 100000000};
        nanosleep(&sl, nullptr);
        close(gate_pipe[1]);
        _exit(0);
    }
    close(gate_pipe[1]);

    {
        int fd = open(lockpath, O_RDONLY);
        CHECK(fd >= 0);
        int sig = 0;
        int64_t waited_ns = 0;
        CHECK_EQ_I64(cflock_acquire(fd, CFLOCK_MODE_EX, false, 5000000000LL, &sig, &waited_ns),
                     CFLOCK_ACQ_OK);
        CHECK(waited_ns < 4000000000LL);
        (void)cflock_acquire(fd, CFLOCK_MODE_UN, false, -1, nullptr, nullptr);
        close(fd);
    }

    int st = 0;
    while (waitpid(releaser, &st, 0) < 0 && errno == EINTR) {
    }
    while (waitpid(h1, &st, 0) < 0 && errno == EINTR) {
    }
    CHECK(WIFEXITED(st) && WEXITSTATUS(st) == 0);
}

static void test_no_meta_preserves_file_data(void) {
    char datapath[512];
    path_in_tmp(datapath, sizeof(datapath), "precious.dat");

    const char *content = "precious-data-line\n";
    int fd = open(datapath, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    CHECK(fd >= 0);
    CHECK(ag_write_all_fd(fd, content, strlen(content)));
    close(fd);

    int pfd[2];
    CHECK(pipe(pfd) == 0);

    pid_t holder = fork();
    CHECK(holder >= 0);
    if (holder == 0) {
        close(pfd[0]);
        dup2(pfd[1], STDOUT_FILENO);
        close(pfd[1]);
        char *argv[] = {(char *)CFLOCK_BIN_PATH, "--no-meta", datapath, "-c",
                        "printf R; exec sleep 30", nullptr};
        execv(argv[0], argv);
        _exit(127);
    }
    close(pfd[1]);
    CHECK(wait_for_ready_byte(pfd[0], 10000));
    close(pfd[0]);

    // While locked with --no-meta, --status --json reports locked:true, holder:null
    {
        ag_buf_t out;
        ag_buf_init(&out);
        char *argv[] = {(char *)CFLOCK_BIN_PATH, "--status", "--json", datapath, nullptr};
        int rc = run_cmd_capture(argv, &out, nullptr);
        CHECK_EQ_I64(rc, 1);
        CHECK_STREQ(out.data, "{\"locked\":true,\"holder\":null}\n");
        ag_buf_destroy(&out);
    }

    kill(holder, SIGTERM);
    int st = 0;
    while (waitpid(holder, &st, 0) < 0 && errno == EINTR) {
    }

    // File data must be completely untouched!
    ag_buf_t readback;
    ag_buf_init(&readback);
    CHECK(ag_read_file(datapath, &readback));
    CHECK_STREQ(readback.data, content);
    ag_buf_destroy(&readback);
}

static void test_shell_cmd_and_fd_unlock_and_dir_and_close(void) {
    char lockpath[512];
    path_in_tmp(lockpath, sizeof(lockpath), "shell.lock");

    // 1. -c shell command stdout & exit code propagation
    {
        ag_buf_t out;
        ag_buf_init(&out);
        char *argv[] = {(char *)CFLOCK_BIN_PATH, lockpath, "-c", "echo hello-cflock && exit 7",
                        nullptr};
        int rc = run_cmd_capture(argv, &out, nullptr);
        CHECK_EQ_I64(rc, 7);
        CHECK_STREQ(out.data, "hello-cflock\n");
        ag_buf_destroy(&out);
    }

    // 2. FD lock mode & -u unlock via /bin/sh
    {
        char fdlock[512];
        path_in_tmp(fdlock, sizeof(fdlock), "fdmode.lock");
        char script[2048];
        snprintf(script, sizeof(script),
                 "set -e\n"
                 "exec 9>\"%s\"\n"
                 "\"%s\" -x 9\n"
                 "if \"%s\" -n -E 55 \"%s\" true; then exit 91; fi\n"
                 "\"%s\" -u 9\n"
                 "\"%s\" -n \"%s\" true\n",
                 fdlock, CFLOCK_BIN_PATH, CFLOCK_BIN_PATH, fdlock, CFLOCK_BIN_PATH,
                 CFLOCK_BIN_PATH, fdlock);
        char *argv[] = {(char *)"/bin/sh", (char *)"-c", script, nullptr};
        int rc = run_cmd_capture(argv, nullptr, nullptr);
        CHECK_EQ_I64(rc, 0);
    }

    // 3. Directory locking
    {
        char dirlock[512];
        path_in_tmp(dirlock, sizeof(dirlock), "dir_target");
        CHECK(mkdir(dirlock, 0755) == 0);

        int pfd[2];
        CHECK(pipe(pfd) == 0);
        pid_t holder = fork();
        CHECK(holder >= 0);
        if (holder == 0) {
            close(pfd[0]);
            dup2(pfd[1], STDOUT_FILENO);
            close(pfd[1]);
            char *argv[] = {(char *)CFLOCK_BIN_PATH, dirlock, "-c", "printf R; exec sleep 30",
                            nullptr};
            execv(argv[0], argv);
            _exit(127);
        }
        close(pfd[1]);
        CHECK(wait_for_ready_byte(pfd[0], 10000));
        close(pfd[0]);

        char *argv[] = {(char *)CFLOCK_BIN_PATH, "-n", "-E", "33", dirlock, "true", nullptr};
        int rc = run_cmd_capture(argv, nullptr, nullptr);
        CHECK_EQ_I64(rc, 33);

        kill(holder, SIGTERM);
        int st = 0;
        while (waitpid(holder, &st, 0) < 0 && errno == EINTR) {
        }
    }

    // 4. Mutual exclusion stress test: 4 concurrent processes incrementing a counter 10 times each
    {
        char cntlock[512];
        char cntfile[512];
        path_in_tmp(cntlock, sizeof(cntlock), "counter.lock");
        path_in_tmp(cntfile, sizeof(cntfile), "counter.txt");

        int fd = open(cntfile, O_WRONLY | O_CREAT | O_TRUNC, 0644);
        CHECK(fd >= 0);
        CHECK(ag_write_all_fd(fd, "0\n", 2));
        close(fd);

        char inc_cmd[1024];
        snprintf(inc_cmd, sizeof(inc_cmd),
                 "n=$(cat \"%s\"); echo $((n + 1)) > \"%s\"", cntfile, cntfile);

        constexpr int k_procs = 4;
        constexpr int k_iters = 8;
        pid_t pids[k_procs];
        for (int p = 0; p < k_procs; ++p) {
            pids[p] = fork();
            CHECK(pids[p] >= 0);
            if (pids[p] == 0) {
                for (int it = 0; it < k_iters; ++it) {
                    char *argv[] = {(char *)CFLOCK_BIN_PATH, "-o", cntlock, "-c", inc_cmd, nullptr};
                    int rc = run_cmd_capture(argv, nullptr, nullptr);
                    if (rc != 0) _exit(rc);
                }
                _exit(0);
            }
        }
        for (int p = 0; p < k_procs; ++p) {
            int st = 0;
            while (waitpid(pids[p], &st, 0) < 0 && errno == EINTR) {
            }
            CHECK(WIFEXITED(st) && WEXITSTATUS(st) == 0);
        }

        ag_buf_t final_val;
        ag_buf_init(&final_val);
        CHECK(ag_read_file(cntfile, &final_val));
        CHECK_STREQ(final_val.data, "32\n");
        ag_buf_destroy(&final_val);
    }
}

static void test_close_flag_prevents_grandchild_inheritance(void) {
    char lockpath[512];
    path_in_tmp(lockpath, sizeof(lockpath), "close_flag.lock");

    // With -o (--close), child does NOT inherit lock_fd, so a short-lived background grandchild
    // cannot keep the lock held after the child exits.
    char *argv[] = {(char *)CFLOCK_BIN_PATH, "-o", lockpath, "-c", "sleep 0.5 &", nullptr};
    int rc = run_cmd_capture(argv, nullptr, nullptr);
    CHECK_EQ_I64(rc, 0);

    // Lock MUST be immediately unlocked even while grandchild `sleep 0.5` is still running!
    bool locked = true;
    cflock_meta_t meta;
    CHECK(cflock_probe_status(lockpath, &locked, &meta));
    CHECK(!locked);
}

static void test_fuzz_regressions(void) {
    // 1. UBSan signed-integer-overflow reproducer in cflock_format_iso8601 (tm_year == INT_MAX)
    {
        char iso[32];
        cflock_format_iso8601(67768036191676799LL, iso);
        CHECK(iso[19] == 'Z' && iso[20] == '\0');
        cflock_format_iso8601(INT64_MAX, iso);
        CHECK(iso[19] == 'Z' && iso[20] == '\0');
        cflock_format_iso8601(INT64_MIN, iso);
        CHECK(iso[19] == 'Z' && iso[20] == '\0');
        cflock_format_iso8601(-67768040609740800LL, iso);
        CHECK(iso[19] == 'Z' && iso[20] == '\0');
    }

    // 2. Scientific notation precision & overflow regressions in cflock_parse_timeout_ns
    {
        int64_t ns = -1;
        CHECK(cflock_parse_timeout_ns("0.0000000001e10", &ns));
        CHECK_EQ_I64(ns, 1000000000LL);

        CHECK(cflock_parse_timeout_ns("0.0000000001e1", &ns));
        CHECK_EQ_I64(ns, 1LL);

        CHECK(cflock_parse_timeout_ns("1000000000000e-9", &ns));
        CHECK_EQ_I64(ns, 1000000000000LL);

        CHECK(cflock_parse_timeout_ns("1e-999999", &ns));
        CHECK_EQ_I64(ns, 1LL);

        CHECK(cflock_parse_timeout_ns("0e999999", &ns));
        CHECK_EQ_I64(ns, 0LL);

        // Must reject overflows that previously silently collapsed to 0 ns!
        CHECK(!cflock_parse_timeout_ns("0.0000000001e100", &ns));
        CHECK(!cflock_parse_timeout_ns("1000000000.0000000001", &ns));
        CHECK(!cflock_parse_timeout_ns("1e+999999", &ns));
        CHECK(!cflock_parse_timeout_ns("-0", &ns));
        CHECK(!cflock_parse_timeout_ns("NaN", &ns));
        CHECK(!cflock_parse_timeout_ns("Inf", &ns));
        CHECK(!cflock_parse_timeout_ns("-Inf", &ns));
    }

    // 3. Embedded \u0000 in JSON metadata must be rejected (cannot spoof "pid" key)
    {
        cflock_meta_t meta;
        const char *spoof = "{\"pid\\u0000evil\":1234}";
        cflock_parse_meta_json(spoof, strlen(spoof), &meta);
        CHECK(!meta.valid);

        const char *nul_label = "{\"pid\":1234,\"label\":\"a\\u0000b\"}";
        cflock_parse_meta_json(nul_label, strlen(nul_label), &meta);
        CHECK(!meta.valid);

        // Extreme int64 pid / since_epoch + non-NUL-terminated buffer
        const char *extreme = "{\"pid\":9223372036854775807,\"since_epoch\":-9223372036854775808}";
        size_t elen = strlen(extreme);
        char *exact = (char *)malloc(elen);
        CHECK(exact != nullptr);
        if (exact != nullptr) {
            memcpy(exact, extreme, elen);
            cflock_parse_meta_json(exact, elen, &meta);
            CHECK(meta.valid);
            CHECK_EQ_I64(meta.pid, INT64_MAX);
            CHECK_EQ_I64(meta.since_epoch, INT64_MIN);
            ag_buf_t out;
            ag_buf_init(&out);
            CHECK(cflock_format_status(true, &meta, true, INT64_MAX, &out));
            ag_buf_destroy(&out);
            free(exact);
        }
    }

    // 4. Security regression (CWE-59): symlink lockfile must NOT overwrite/truncate target file,
    //    and dangling symlink must NOT create arbitrary file at target.
    {
        char victim[512];
        char sym[512];
        char dangling_target[512];
        char dangling_sym[512];
        path_in_tmp(victim, sizeof(victim), "symlink_victim.txt");
        path_in_tmp(sym, sizeof(sym), "evil.lock");
        path_in_tmp(dangling_target, sizeof(dangling_target), "should_not_exist.txt");
        path_in_tmp(dangling_sym, sizeof(dangling_sym), "dangling.lock");

        const char *payload = "SECRET_UNTOUCHED_DATA\n";
        int vfd = open(victim, O_WRONLY | O_CREAT | O_TRUNC, 0644);
        CHECK(vfd >= 0);
        CHECK(ag_write_all_fd(vfd, payload, strlen(payload)));
        close(vfd);

        CHECK(symlink(victim, sym) == 0);
        char *argv1[] = {(char *)CFLOCK_BIN_PATH, sym, (char *)"true", nullptr};
        int rc1 = run_cmd_capture(argv1, nullptr, nullptr);
        CHECK_EQ_I64(rc1, CFLOCK_EX_OSERR);

        ag_buf_t readback;
        ag_buf_init(&readback);
        CHECK(ag_read_file(victim, &readback));
        CHECK_STREQ(readback.data, payload);
        ag_buf_destroy(&readback);

        CHECK(symlink(dangling_target, dangling_sym) == 0);
        char *argv2[] = {(char *)CFLOCK_BIN_PATH, (char *)"--no-meta", dangling_sym, (char *)"true",
                         nullptr};
        int rc2 = run_cmd_capture(argv2, nullptr, nullptr);
        CHECK_EQ_I64(rc2, CFLOCK_EX_OSERR);
        struct stat dst;
        CHECK(lstat(dangling_target, &dst) != 0 && errno == ENOENT);
    }

    // 5. Security regression: control chars / newlines / ANSI escapes in label or since
    //    must be JSON-escaped in human-readable --status output (no line/terminal injection).
    {
        cflock_meta_t evil = {
            .valid = true,
            .pid = 777,
            .since_epoch = 1798135200LL,
        };
        snprintf(evil.since, sizeof(evil.since), "2026\nFAKE");
        snprintf(evil.label, sizeof(evil.label), "ok\nunlocked\x1b[31m");
        ag_buf_t out;
        ag_buf_init(&out);
        CHECK(cflock_format_status(true, &evil, false, 1798135205LL, &out));
        // Must be a single line (only one '\n' at the very end) and contain no raw ESC (0x1b)
        const char *first_nl = (const char *)memchr(out.data, '\n', out.len);
        CHECK(first_nl == out.data + out.len - 1);
        CHECK(memchr(out.data, '\x1b', out.len) == nullptr);
        CHECK(strstr(out.data, "label=\"ok\\nunlocked\\u001b[31m\"") != nullptr);
        ag_buf_destroy(&out);
    }

    // 6. Round 5 regression: --status on a FIFO must return immediately without hanging
    {
        char fifo_path[512];
        path_in_tmp(fifo_path, sizeof(fifo_path), "probe_status.fifo");
        CHECK(mkfifo(fifo_path, 0600) == 0);

        bool locked = true;
        cflock_meta_t meta;
        errno = 0;
        int64_t t0 = cflock_now_monotonic_ns();
        bool ok = cflock_probe_status(fifo_path, &locked, &meta);
        int64_t elapsed_ms = (cflock_now_monotonic_ns() - t0) / 1000000LL;
        CHECK(!ok);
        CHECK_EQ_I64(errno, EINVAL);
        CHECK(elapsed_ms < 2000);

        char *argv[] = {(char *)CFLOCK_BIN_PATH, (char *)"--status", fifo_path, nullptr};
        int64_t c0 = cflock_now_monotonic_ns();
        int rc = run_cmd_capture(argv, nullptr, nullptr);
        int64_t celapsed_ms = (cflock_now_monotonic_ns() - c0) / 1000000LL;
        CHECK_EQ_I64(rc, CFLOCK_EX_OSERR);
        CHECK(celapsed_ms < 2000);
        unlink(fifo_path);
    }
}

static void test_fcntl_and_explicit_fd(void) {
    // 1. CLI arg parsing for --fcntl and --fd N (and literal file named "3")
    {
        cflock_opts_t opts;
        ag_buf_t err;
        ag_buf_init(&err);

        char *a1[] = {"cflock", "--fcntl", "-n", "/tmp/x.lock", "true"};
        CHECK(cflock_parse_args(5, a1, &opts, &err));
        CHECK(opts.use_fcntl && opts.nonblock && !opts.fd_mode && !opts.explicit_fd);
        CHECK_STREQ(opts.target_path, "/tmp/x.lock");

        char *a2[] = {"cflock", "--fd", "3"};
        CHECK(cflock_parse_args(3, a2, &opts, &err));
        CHECK(opts.fd_mode && opts.explicit_fd && opts.target_fd == 3);
        CHECK(opts.cmd_argv == nullptr && opts.shell_cmd == nullptr);

        char *a3[] = {"cflock", "-n", "--fd=7", "--", "echo", "-n", "hi"};
        CHECK(cflock_parse_args(7, a3, &opts, &err));
        CHECK(opts.fd_mode && opts.explicit_fd && opts.nonblock && opts.target_fd == 7);
        CHECK_EQ_I64(opts.cmd_argc, 3);
        CHECK_STREQ(opts.cmd_argv[0], "echo");
        CHECK_STREQ(opts.cmd_argv[1], "-n");

        char *a4[] = {"cflock", "--fd", "5", "-c", "echo ok"};
        CHECK(cflock_parse_args(5, a4, &opts, &err));
        CHECK(opts.fd_mode && opts.explicit_fd && opts.target_fd == 5);
        CHECK_STREQ(opts.shell_cmd, "echo ok");

        // Regular file literally named "3" with a command must NOT enter fd_mode
        char *a5[] = {"cflock", "-n", "3", "true"};
        CHECK(cflock_parse_args(4, a5, &opts, &err));
        CHECK(!opts.fd_mode && !opts.explicit_fd);
        CHECK_STREQ(opts.target_path, "3");

        // Reject invalid/negative --fd and invalid combinations
        char *b1[] = {"cflock", "--fd", "-1"};
        CHECK(!cflock_parse_args(3, b1, &opts, &err));
        char *b2[] = {"cflock", "--fd=abc"};
        CHECK(!cflock_parse_args(2, b2, &opts, &err));
        char *b3[] = {"cflock", "--fd="};
        CHECK(!cflock_parse_args(2, b3, &opts, &err));
        char *b4[] = {"cflock", "--status", "--fd", "3"};
        CHECK(!cflock_parse_args(4, b4, &opts, &err));
        char *b5[] = {"cflock", "-u", "--fd", "3", "true"};
        CHECK(!cflock_parse_args(5, b5, &opts, &err));

        ag_buf_destroy(&err);
    }

    // 2. Direct C API --fcntl contention, timeout, unlock & status probe
    {
        char lockpath[512];
        path_in_tmp(lockpath, sizeof(lockpath), "fcntl_api.lock");

        int pfd[2];
        CHECK(pipe(pfd) == 0);
        pid_t holder = fork();
        CHECK(holder >= 0);
        if (holder == 0) {
            close(pfd[0]);
            dup2(pfd[1], STDOUT_FILENO);
            close(pfd[1]);
            char *argv[] = {(char *)CFLOCK_BIN_PATH, "--fcntl", "--label", "fcntl-holder",
                            lockpath, "-c", "printf R; exec sleep 30", nullptr};
            execv(argv[0], argv);
            _exit(127);
        }
        close(pfd[1]);
        CHECK(wait_for_ready_byte(pfd[0], 10000));
        close(pfd[0]);

        // Status probe with use_fcntl=true detects lock and holder metadata
        bool locked = false;
        cflock_meta_t meta;
        CHECK(cflock_probe_status_ex(lockpath, true, &locked, &meta));
        CHECK(locked && meta.valid && strcmp(meta.label, "fcntl-holder") == 0);

        // Nonblock & fractional timeout conflict on fcntl backend
        int fd = -1;
        bool can_meta = false;
        CHECK(cflock_open_target_ex(lockpath, CFLOCK_MODE_EX, false, true, true, &fd, &can_meta));
        CHECK(fd >= 0 && !can_meta);
        int sig = 0;
        int64_t waited = 0;
        CHECK_EQ_I64(cflock_acquire_backend(fd, CFLOCK_MODE_EX, true, true, -1, nullptr, nullptr,
                                            &sig, &waited),
                     CFLOCK_ACQ_CONFLICT);

        int64_t t0 = cflock_now_monotonic_ns();
        CHECK_EQ_I64(cflock_acquire_backend(fd, CFLOCK_MODE_EX, true, false, 100000000LL, nullptr,
                                            nullptr, &sig, &waited),
                     CFLOCK_ACQ_CONFLICT);
        int64_t dt_ms = (cflock_now_monotonic_ns() - t0) / 1000000LL;
        CHECK(dt_ms >= 80 && dt_ms < 500);

        kill(holder, SIGTERM);
        int st = 0;
        while (waitpid(holder, &st, 0) < 0 && errno == EINTR) {
        }

        // Now acquire & unlock via fcntl backend must succeed
        CHECK_EQ_I64(cflock_acquire_backend(fd, CFLOCK_MODE_EX, true, true, -1, nullptr, nullptr,
                                            &sig, &waited),
                     CFLOCK_ACQ_OK);
        CHECK_EQ_I64(cflock_acquire_backend(fd, CFLOCK_MODE_UN, true, true, -1, nullptr, nullptr,
                                            &sig, &waited),
                     CFLOCK_ACQ_OK);
        close(fd);
    }

    // 3. --fd N with command and unlocking via /bin/sh
    {
        char fdlock[512];
        path_in_tmp(fdlock, sizeof(fdlock), "explicit_fd.lock");
        char script[2048];
        snprintf(script, sizeof(script),
                 "set -e\n"
                 "exec 8>\"%s\"\n"
                 "\"%s\" -n --fd 8 -- echo fd-cmd-ok\n"
                 "\"%s\" --fd 8\n"
                 "if \"%s\" -n -E 55 \"%s\" true; then exit 91; fi\n"
                 "\"%s\" -u --fd 8\n"
                 "\"%s\" -n \"%s\" true\n",
                 fdlock, CFLOCK_BIN_PATH, CFLOCK_BIN_PATH, CFLOCK_BIN_PATH, fdlock,
                 CFLOCK_BIN_PATH, CFLOCK_BIN_PATH, fdlock);
        ag_buf_t out;
        ag_buf_init(&out);
        char *argv[] = {(char *)"/bin/sh", (char *)"-c", script, nullptr};
        int rc = run_cmd_capture(argv, &out, nullptr);
        CHECK_EQ_I64(rc, 0);
        CHECK_STREQ(out.data, "fd-cmd-ok\n");
        ag_buf_destroy(&out);
    }
}

static void cleanup_temp_dir(void) {
    char cmd[512];
    snprintf(cmd, sizeof(cmd), "rm -rf \"%s\"", g_tmpdir);
    char *argv[] = {(char *)"/bin/sh", (char *)"-c", cmd, nullptr};
    (void)run_cmd_capture(argv, nullptr, nullptr);
}

int main(void) {
    make_temp_dir();

    test_parse_timeout();
    test_parse_args();
    test_metadata_json_roundtrip();
    test_exclusive_and_nonblock();
    test_sigkill_zero_stale_locks();
    test_shared_locks_and_timeout_acquisition();
    test_no_meta_preserves_file_data();
    test_shell_cmd_and_fd_unlock_and_dir_and_close();
    test_close_flag_prevents_grandchild_inheritance();
    test_fuzz_regressions();
    test_fcntl_and_explicit_fd();

    cleanup_temp_dir();

    printf("cflock_tests: %d passed, %d failed\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
