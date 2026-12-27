#pragma once

#include "common.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

constexpr int CFLOCK_EX_USAGE = 64;
constexpr int CFLOCK_EX_OSERR = 71;
constexpr int CFLOCK_DEFAULT_CONFLICT_CODE = 1;

typedef enum {
    CFLOCK_MODE_EX = 0,
    CFLOCK_MODE_SH = 1,
    CFLOCK_MODE_UN = 2,
} cflock_mode_t;

typedef enum {
    CFLOCK_ACQ_OK = 0,
    CFLOCK_ACQ_CONFLICT = 1,
    CFLOCK_ACQ_INTR = 2,
    CFLOCK_ACQ_ERR = 3,
} cflock_acquire_result_t;

typedef struct {
    cflock_mode_t mode;
    bool nonblock;
    bool has_timeout;
    int64_t timeout_ns; // >= 0 if has_timeout, -1 otherwise
    int conflict_exit_code;
    bool close_before_exec; // -o, --close
    bool no_fork;           // -F, --no-fork
    bool no_meta;           // --no-meta
    bool use_fcntl;         // --fcntl (POSIX/OFD fcntl locks)
    bool status_mode;       // --status
    bool json_output;       // --json
    bool verbose;           // --verbose
    bool show_help;         // -h, --help
    bool show_version;      // -V, --version
    bool fd_mode;           // true if locking an existing FD (positional integer or --fd N)
    bool explicit_fd;       // true if --fd N was specified
    int target_fd;          // valid when fd_mode == true
    const char *target_path;
    const char *label;
    const char *shell_cmd;  // -c, --command CMD
    char **cmd_argv;        // command argv (nullptr if fd_mode, status_mode, or shell_cmd)
    int cmd_argc;
} cflock_opts_t;

typedef struct {
    bool valid;
    int64_t pid;
    int64_t ppid;
    int64_t uid;
    int64_t since_epoch;
    char since[32];
    char label[256];
    char cmd[1024];
} cflock_meta_t;

typedef void (*cflock_contended_cb)(void *ctx);

// Parse CLI arguments into opts. On failure, writes human-readable message into err_msg.
[[nodiscard]] bool cflock_parse_args(int argc, char **argv, cflock_opts_t *opts, ag_buf_t *err_msg);

// Parse non-negative fractional seconds (e.g. "0.5", "1.25", "30", "1e-2") into nanoseconds.
[[nodiscard]] bool cflock_parse_timeout_ns(const char *str, int64_t *out_ns);

// Parse a non-negative integer FD string (strictly ASCII digits).
[[nodiscard]] bool cflock_parse_nonneg_int(const char *str, int *out_val);

// Clocks & UTC ISO-8601 formatting
int64_t cflock_now_monotonic_ns(void);
int64_t cflock_now_realtime_sec(void);
void cflock_format_iso8601(int64_t epoch_sec, char out[32]);

// Build a holder metadata record for the current process.
void cflock_build_self_meta(const char *label, const char *shell_cmd, char *const *cmd_argv,
                            int cmd_argc, cflock_meta_t *out);

// Holder metadata JSON serialization & parsing
[[nodiscard]] bool cflock_format_meta_json(const cflock_meta_t *meta, ag_buf_t *out);
void cflock_parse_meta_json(const char *data, size_t len, cflock_meta_t *out);

// Open file or directory target for flock(2) or fcntl(2).
[[nodiscard]] bool cflock_open_target(const char *path, cflock_mode_t mode, bool want_meta,
                                      bool cloexec, int *out_fd, bool *out_can_meta);
[[nodiscard]] bool cflock_open_target_ex(const char *path, cflock_mode_t mode, bool want_meta,
                                         bool cloexec, bool use_fcntl, int *out_fd,
                                         bool *out_can_meta);

// Acquire/release flock(2) or fcntl(2) lock with optional nonblock or monotonic-clock timeout.
cflock_acquire_result_t cflock_acquire_backend(int fd, cflock_mode_t mode, bool use_fcntl,
                                               bool nonblock, int64_t timeout_ns,
                                               cflock_contended_cb on_contended, void *cb_ctx,
                                               int *out_term_sig, int64_t *out_waited_ns);

cflock_acquire_result_t cflock_acquire_ex(int fd, cflock_mode_t mode, bool nonblock,
                                          int64_t timeout_ns, cflock_contended_cb on_contended,
                                          void *cb_ctx, int *out_term_sig, int64_t *out_waited_ns);

cflock_acquire_result_t cflock_acquire(int fd, cflock_mode_t mode, bool nonblock,
                                       int64_t timeout_ns, int *out_term_sig,
                                       int64_t *out_waited_ns);

// Write, clear, and read holder metadata on an open regular lockfile FD.
[[nodiscard]] bool cflock_write_meta(int fd, const cflock_meta_t *meta);
void cflock_clear_meta(int fd);
bool cflock_read_meta(int fd, cflock_meta_t *out);

// Non-destructive lock status probe. Returns false only on OS error (not ENOENT).
[[nodiscard]] bool cflock_probe_status(const char *path, bool *out_locked, cflock_meta_t *out_meta);
[[nodiscard]] bool cflock_probe_status_ex(const char *path, bool use_fcntl, bool *out_locked,
                                          cflock_meta_t *out_meta);

// Format status output (human-readable or JSON) into out.
[[nodiscard]] bool cflock_format_status(bool locked, const cflock_meta_t *meta, bool json,
                                        int64_t now_epoch, ag_buf_t *out);
