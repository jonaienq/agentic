#include "csed.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

// Safety bounds for VM loops and in-memory pattern/hold/output buffers
constexpr uint64_t CSED_MAX_LOOP_ITERS = 100000ULL;
constexpr uint64_t CSED_MAX_LOOP_WORK = 200000ULL;
constexpr size_t CSED_MAX_LOOP_BYTES = 8u * 1024u * 1024u;
constexpr size_t CSED_MAX_SPACE_BYTES = 64u * 1024u * 1024u;

// ============================================================================
// Buffered Output Writer
// ============================================================================

bool csed_writer_init_fd(csed_writer_t *w, int fd, bool unbuffered) {
    memset(w, 0, sizeof(*w));
    w->fd = fd;
    w->unbuffered = unbuffered;
    if (!unbuffered) {
        w->buf = (char *)malloc(CSED_IO_BUF_SIZE);
        if (w->buf == nullptr) {
            return false;
        }
        w->cap = CSED_IO_BUF_SIZE;
    }
    return true;
}

void csed_writer_init_mem(csed_writer_t *w, ag_buf_t *mem_out) {
    memset(w, 0, sizeof(*w));
    w->fd = -1;
    w->mem_out = mem_out;
}

bool csed_writer_flush(csed_writer_t *w) {
    if (w->mem_out != nullptr || w->len == 0) {
        return true;
    }
    if (!ag_write_all_fd(w->fd, w->buf, w->len)) {
        w->write_err = true;
        return false;
    }
    w->len = 0;
    return true;
}

bool csed_writer_write(csed_writer_t *w, const char *data, size_t len) {
    if (len == 0) {
        return true;
    }
    if (AG_UNLIKELY(w->pending_delim)) {
        w->pending_delim = false;
        if (!csed_writer_write_ch(w, w->pending_delim_ch)) {
            return false;
        }
    }
    w->wrote_any = true;
    w->last_byte = data[len - 1];
    if (w->mem_out != nullptr) {
        size_t need = 0;
        if (ckd_add(&need, w->mem_out->len, len) || need > CSED_MAX_SPACE_BYTES ||
            !ag_buf_append(w->mem_out, data, len)) {
            w->write_err = true;
            return false;
        }
        return true;
    }
    if (w->unbuffered) {
        if (!ag_write_all_fd(w->fd, data, len)) {
            w->write_err = true;
            return false;
        }
        return true;
    }
    if (w->len == 0 && len >= w->cap) {
        if (!ag_write_all_fd(w->fd, data, len)) {
            w->write_err = true;
            return false;
        }
        return true;
    }
    if (w->len + len > w->cap) {
        if (!csed_writer_flush(w)) {
            return false;
        }
        if (len >= w->cap) {
            if (!ag_write_all_fd(w->fd, data, len)) {
                w->write_err = true;
                return false;
            }
            return true;
        }
    }
    memcpy(w->buf + w->len, data, len);
    w->len += len;
    return true;
}

bool csed_writer_write_ch(csed_writer_t *w, char c) {
    if (AG_UNLIKELY(w->pending_delim)) {
        w->pending_delim = false;
        if (!csed_writer_write_ch(w, w->pending_delim_ch)) {
            return false;
        }
    }
    w->wrote_any = true;
    w->last_byte = c;
    if (w->mem_out != nullptr) {
        if (w->mem_out->len >= CSED_MAX_SPACE_BYTES || !ag_buf_append_ch(w->mem_out, c)) {
            w->write_err = true;
            return false;
        }
        return true;
    }
    if (w->unbuffered) {
        if (!ag_write_all_fd(w->fd, &c, 1)) {
            w->write_err = true;
            return false;
        }
        return true;
    }
    if (w->len == w->cap && !csed_writer_flush(w)) {
        return false;
    }
    w->buf[w->len++] = c;
    return true;
}

void csed_writer_destroy(csed_writer_t *w) {
    free(w->buf);
    w->buf = nullptr;
    w->len = 0;
    w->cap = 0;
}

// ============================================================================
// Streaming / Mmap Input Reader (with optional 1-byte lookahead for `$`)
// ============================================================================

typedef struct {
    // In-memory source
    bool is_mem;
    const char *mem_data;
    size_t mem_len;
    size_t mem_pos;

    // File list source
    const char *const *inputs;
    size_t input_count;
    size_t file_idx;
    bool implicit_stdin;

    // Active file state
    int fd;
    bool fd_is_stdin;
    bool is_mmap;
    const char *map_data;
    size_t map_len;
    size_t map_pos;

    // Streaming read buffer (256 KiB)
    char *rbuf;
    size_t rbuf_pos;
    size_t rbuf_len;
    bool fd_eof;

    char delim;
    bool io_err;
    char *err_buf;
    size_t err_cap;
} csed_reader_t;

static void reader_close_cur(csed_reader_t *r) {
    if (r->is_mmap && r->map_data != nullptr && r->map_len > 0) {
        (void)munmap((void *)(uintptr_t)r->map_data, r->map_len);
    }
    r->is_mmap = false;
    r->map_data = nullptr;
    r->map_len = 0;
    r->map_pos = 0;

    if (r->fd >= 0 && !r->fd_is_stdin) {
        close(r->fd);
    }
    r->fd = -1;
    r->fd_is_stdin = false;
    r->rbuf_pos = 0;
    r->rbuf_len = 0;
    r->fd_eof = true;
}

static bool reader_refill_fd(csed_reader_t *r) {
    if (r->fd < 0 || r->fd_eof) {
        return false;
    }
    if (r->rbuf == nullptr) {
        r->rbuf = (char *)malloc(CSED_IO_BUF_SIZE);
        if (r->rbuf == nullptr) {
            r->io_err = true;
            return false;
        }
    }
    r->rbuf_pos = 0;
    r->rbuf_len = 0;
    for (;;) {
        ssize_t n = read(r->fd, r->rbuf, CSED_IO_BUF_SIZE);
        if (n < 0) {
            if (errno == EINTR) continue;
            r->io_err = true;
            if (r->err_buf != nullptr && r->err_cap > 0) {
                (void)snprintf(r->err_buf, r->err_cap, "read error: %s", strerror(errno));
            }
            return false;
        }
        if (n == 0) {
            r->fd_eof = true;
            return false;
        }
        r->rbuf_len = (size_t)n;
        return true;
    }
}

static void advise_sequential_fd(int fd) {
#if defined(__linux__) && defined(POSIX_FADV_SEQUENTIAL)
    (void)posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
#elif defined(__APPLE__) && defined(F_RDAHEAD)
    (void)fcntl(fd, F_RDAHEAD, 1);
#else
    (void)fd;
#endif
}

// Advance to the next non-empty file in inputs. Returns true if data is ready.
static bool reader_open_next(csed_reader_t *r) {
    reader_close_cur(r);
    if (r->is_mem) {
        return r->mem_pos < r->mem_len;
    }

    size_t total = r->implicit_stdin ? 1 : r->input_count;
    while (r->file_idx < total) {
        const char *path = r->implicit_stdin ? "-" : r->inputs[r->file_idx];
        r->file_idx++;

        bool is_stdin = (strcmp(path, "-") == 0);
        int fd = is_stdin ? STDIN_FILENO : open(path, O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            r->io_err = true;
            if (r->err_buf != nullptr && r->err_cap > 0) {
                (void)snprintf(r->err_buf, r->err_cap, "%s: %s", path, strerror(errno));
            }
            return false;
        }

        r->fd = fd;
        r->fd_is_stdin = is_stdin;
        r->fd_eof = false;

        struct stat st;
        if (fstat(fd, &st) == 0 && S_ISREG(st.st_mode)) {
            if (st.st_size == 0) {
                reader_close_cur(r);
                continue; // skip empty file
            }
            if ((size_t)st.st_size < CSED_IO_BUF_SIZE) {
                void *mapped = mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
                if (mapped != MAP_FAILED) {
#ifdef MADV_SEQUENTIAL
                    (void)madvise(mapped, (size_t)st.st_size, MADV_SEQUENTIAL);
#endif
                    r->is_mmap = true;
                    r->map_data = (const char *)mapped;
                    r->map_len = (size_t)st.st_size;
                    r->map_pos = 0;
                    return true;
                }
            } else {
                advise_sequential_fd(fd);
            }
        }

        // Streaming fd: read first chunk to see if empty
        if (reader_refill_fd(r)) {
            return true;
        }
        if (r->io_err) {
            reader_close_cur(r);
            return false;
        }
        reader_close_cur(r);
    }
    return false;
}

static bool reader_has_more(csed_reader_t *r) {
    if (r->is_mem) {
        return r->mem_pos < r->mem_len;
    }
    if (r->is_mmap) {
        if (r->map_pos < r->map_len) {
            return true;
        }
        return reader_open_next(r);
    }
    if (r->fd >= 0) {
        if (r->rbuf_pos < r->rbuf_len) {
            return true;
        }
        if (!r->fd_eof && reader_refill_fd(r)) {
            return true;
        }
        if (r->io_err) {
            return false;
        }
    }
    return reader_open_next(r);
}

static void reader_init_mem(csed_reader_t *r, const char *data, size_t len, char delim) {
    memset(r, 0, sizeof(*r));
    r->is_mem = true;
    r->mem_data = data;
    r->mem_len = len;
    r->mem_pos = 0;
    r->fd = -1;
    r->delim = delim;
}

static void reader_init_files(csed_reader_t *r, const char *const *inputs, size_t input_count,
                              char delim, char *err_buf, size_t err_cap) {
    memset(r, 0, sizeof(*r));
    r->inputs = inputs;
    r->input_count = input_count;
    r->implicit_stdin = (input_count == 0);
    r->fd = -1;
    r->fd_eof = true;
    r->delim = delim;
    r->err_buf = err_buf;
    r->err_cap = err_cap;
}

static void reader_destroy(csed_reader_t *r) {
    reader_close_cur(r);
    free(r->rbuf);
    r->rbuf = nullptr;
}

// Read next record into `out` (reusing its buffer, zero malloc per line).
// Returns true if a line was read; false on EOF or error (check r->io_err).
static bool reader_read_line(csed_reader_t *r, ag_buf_t *out, bool *has_delim, bool *is_last,
                             bool need_lookahead) {
    out->len = 0;
    if (out->data != nullptr) {
        out->data[0] = '\0';
    }
    *has_delim = false;
    *is_last = false;

    if (!reader_has_more(r)) {
        return false;
    }

    char delim = r->delim;

    if (r->is_mem) {
        size_t rem = r->mem_len - r->mem_pos;
        const char *nl = csed_simd_memchr(r->mem_data + r->mem_pos, (uint8_t)delim, rem);
        size_t line_len = nl != nullptr ? (size_t)(nl - (r->mem_data + r->mem_pos)) : rem;
        if (line_len > 0 && !ag_buf_append(out, r->mem_data + r->mem_pos, line_len)) {
            r->io_err = true;
            return false;
        }
        if (out->data == nullptr) {
            if (!ag_buf_reserve(out, 1)) {
                r->io_err = true;
                return false;
            }
            out->data[0] = '\0';
        }
        r->mem_pos += line_len;
        if (nl != nullptr) {
            r->mem_pos++;
            *has_delim = true;
        }
        if (need_lookahead) {
            *is_last = (r->mem_pos >= r->mem_len);
        }
        return true;
    }

    if (r->is_mmap) {
        size_t rem = r->map_len - r->map_pos;
        const char *nl = csed_simd_memchr(r->map_data + r->map_pos, (uint8_t)delim, rem);
        size_t line_len = nl != nullptr ? (size_t)(nl - (r->map_data + r->map_pos)) : rem;
        if (line_len > 0 && !ag_buf_append(out, r->map_data + r->map_pos, line_len)) {
            r->io_err = true;
            return false;
        }
        if (out->data == nullptr) {
            if (!ag_buf_reserve(out, 1)) {
                r->io_err = true;
                return false;
            }
            out->data[0] = '\0';
        }
        r->map_pos += line_len;
        if (nl != nullptr) {
            r->map_pos++;
            *has_delim = true;
        }
        if (need_lookahead) {
            *is_last = !reader_has_more(r);
        }
        return true;
    }

    // Streaming fd read
    for (;;) {
        size_t rem = r->rbuf_len - r->rbuf_pos;
        const char *nl = csed_simd_memchr(r->rbuf + r->rbuf_pos, (uint8_t)delim, rem);
        if (nl != nullptr) {
            size_t chunk_len = (size_t)(nl - (r->rbuf + r->rbuf_pos));
            if (chunk_len > 0 && !ag_buf_append(out, r->rbuf + r->rbuf_pos, chunk_len)) {
                r->io_err = true;
                return false;
            }
            if (out->data == nullptr) {
                if (!ag_buf_reserve(out, 1)) {
                    r->io_err = true;
                    return false;
                }
                out->data[0] = '\0';
            }
            r->rbuf_pos += chunk_len + 1;
            *has_delim = true;
            break;
        }
        if (rem > 0 && !ag_buf_append(out, r->rbuf + r->rbuf_pos, rem)) {
            r->io_err = true;
            return false;
        }
        r->rbuf_pos = r->rbuf_len;
        if (!reader_refill_fd(r)) {
            if (r->io_err) {
                return false;
            }
            if (out->data == nullptr) {
                if (!ag_buf_reserve(out, 1)) {
                    r->io_err = true;
                    return false;
                }
                out->data[0] = '\0';
            }
            break;
        }
    }

    if (out->cap > CSED_IO_BUF_SIZE && out->len <= CSED_IO_BUF_SIZE / 4) {
        csed_buf_shrink(out, 65536u);
    }

    if (need_lookahead) {
        *is_last = !reader_has_more(r);
        if (r->io_err) {
            return false;
        }
    }
    return true;
}

// ============================================================================
// Append / Read-File Queue (flushed at end of cycle or before reading next)
// ============================================================================

typedef struct {
    bool is_file;
    const char *data;
    size_t len;
} pending_item_t;

typedef struct {
    pending_item_t *items;
    size_t count;
    size_t cap;
} pending_queue_t;

static bool pending_push(pending_queue_t *q, bool is_file, const char *data, size_t len) {
    if (q->count == q->cap) {
        size_t ncap = q->cap == 0 ? 8 : q->cap * 2;
        pending_item_t *ni = (pending_item_t *)realloc(q->items, ncap * sizeof(pending_item_t));
        if (ni == nullptr) {
            return false;
        }
        q->items = ni;
        q->cap = ncap;
    }
    q->items[q->count].is_file = is_file;
    q->items[q->count].data = data;
    q->items[q->count].len = len;
    q->count++;
    return true;
}

static bool write_read_file_contents(const char *path, csed_writer_t *w) {
    // POSIX: 'r file' silently ignores unreadable / missing files
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return true;
    }
    char buf[16384];
    for (;;) {
        ssize_t n = read(fd, buf, sizeof(buf));
        if (n < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (n == 0) break;
        if (!csed_writer_write(w, buf, (size_t)n)) {
            close(fd);
            return false;
        }
    }
    close(fd);
    return true;
}

static bool pending_flush(pending_queue_t *q, csed_writer_t *w, char delim) {
    for (size_t i = 0; i < q->count; ++i) {
        pending_item_t *it = &q->items[i];
        if (!it->is_file) {
            if (it->len > 0 && !csed_writer_write(w, it->data, it->len)) {
                q->count = 0;
                return false;
            }
            if (!csed_writer_write_ch(w, delim)) {
                q->count = 0;
                return false;
            }
        } else {
            if (!write_read_file_contents(it->data, w)) {
                q->count = 0;
                return false;
            }
        }
    }
    q->count = 0;
    return true;
}

// ============================================================================
// VM State & Helpers
// ============================================================================

typedef struct {
    csed_prog_t *prog;
    const csed_run_opts_t *opts;
    csed_reader_t *reader;
    csed_writer_t *writer;

    ag_buf_t pat;
    ag_buf_t hold;
    ag_buf_t scratch;
    pending_queue_t pending;

    bool *range_active;
    uint64_t *range_end;

    uint64_t line_num;
    uint64_t loop_iters;
    uint64_t loop_work;
    bool has_delim;
    bool is_last;
    bool subst_made;
    bool restarted_cycle;
    csed_regex_t *last_re;

    int exit_code;
    bool runtime_err;
    char *err_buf;
    size_t err_cap;
} csed_vm_t;

static void vm_err(csed_vm_t *vm, const char *msg) {
    vm->runtime_err = true;
    if (vm->err_buf != nullptr && vm->err_cap > 0 && vm->err_buf[0] == '\0') {
        (void)snprintf(vm->err_buf, vm->err_cap, "%s", msg);
    }
}

static bool write_pattern(csed_vm_t *vm, bool force_delim) {
    if (vm->pat.len > 0 && !csed_writer_write(vm->writer, vm->pat.data, vm->pat.len)) {
        return false;
    }
    if (force_delim || vm->has_delim) {
        if (!csed_writer_write_ch(vm->writer, vm->prog->delim)) {
            return false;
        }
    }
    if (vm->opts->unbuffered) {
        return csed_writer_flush(vm->writer);
    }
    return true;
}

static bool write_wfile(csed_vm_t *vm, int wfile_idx) {
    if (vm->prog->sandbox || vm->opts->sandbox) {
        vm_err(vm, "command disabled in --sandbox mode");
        return false;
    }
    if (wfile_idx < 0 || (size_t)wfile_idx >= vm->prog->wfile_count) {
        return true;
    }
    int fd = vm->prog->wfiles[wfile_idx].fd;
    if (fd < 0) {
        return true;
    }
    if (vm->pat.len > 0 && !ag_write_all_fd(fd, vm->pat.data, vm->pat.len)) {
        vm_err(vm, "write error on 'w' output file");
        return false;
    }
    if (vm->has_delim) {
        char d = vm->prog->delim;
        if (!ag_write_all_fd(fd, &d, 1)) {
            vm_err(vm, "write error on 'w' output file");
            return false;
        }
    }
    return true;
}

static bool addr_matches_single(csed_vm_t *vm, const csed_addr_t *addr) {
    switch (addr->kind) {
    case CSED_ADDR_LINE:
        return vm->line_num == addr->line;
    case CSED_ADDR_LAST:
        return vm->is_last;
    case CSED_ADDR_STEP:
        if (vm->line_num < addr->line) {
            return false;
        }
        if (addr->step == 0) {
            return vm->line_num == addr->line;
        }
        return ((vm->line_num - addr->line) % addr->step) == 0;
    case CSED_ADDR_REGEX: {
        csed_regex_t *re = addr->empty_re ? vm->last_re : addr->re;
        if (re == nullptr) {
            vm_err(vm, "no previous regular expression");
            return false;
        }
        if (!addr->empty_re) {
            vm->last_re = re;
        }
        return csed_regex_match(re, vm->pat.data != nullptr ? vm->pat.data : "", vm->pat.len, 0,
                                nullptr);
    }
    default:
        return false;
    }
}

// Evaluates whether command `idx` matches the current line and updates range state.
// Sets `*range_ended_here` (used by `c\` to know when to emit replacement text).
static bool cmd_matches(csed_vm_t *vm, size_t idx, bool *range_ended_here) {
    const csed_cmd_t *cmd = &vm->prog->cmds[idx];
    *range_ended_here = true;

    if (cmd->addr_count == 0) {
        return !cmd->negated;
    }

    bool matched = false;
    if (cmd->addr_count == 1) {
        if (cmd->kind == CSED_CMD_READ_FILE && cmd->addr1.kind == CSED_ADDR_LINE &&
            cmd->addr1.line == 0 && !cmd->negated) {
            // GNU sed 4.9 extension: `0r file` prepends file contents before line 1
            return vm->line_num == 1 && !vm->restarted_cycle;
        }
        matched = addr_matches_single(vm, &cmd->addr1);
        if (vm->runtime_err) {
            return false;
        }
    } else {
        // Two-address range
        if (!vm->range_active[idx]) {
            bool entered = false;
            bool check_end_immediately = false;
            if (cmd->addr1.kind == CSED_ADDR_LINE && cmd->addr1.line == 0) {
                // GNU extension 0,/re/: starts immediately on line 1 and checks addr2 on line 1
                entered = (vm->line_num == 1);
                check_end_immediately = true;
            } else {
                entered = addr_matches_single(vm, &cmd->addr1);
                if (vm->runtime_err) {
                    return false;
                }
            }

            if (entered) {
                matched = true;
                if (check_end_immediately) {
                    bool ends_now = addr_matches_single(vm, &cmd->addr2);
                    if (vm->runtime_err) {
                        return false;
                    }
                    vm->range_active[idx] = !ends_now;
                    *range_ended_here = ends_now || vm->is_last;
                } else if (cmd->addr2.kind == CSED_ADDR_LINE) {
                    if (cmd->addr2.line <= vm->line_num) {
                        vm->range_active[idx] = false;
                        *range_ended_here = true;
                    } else {
                        vm->range_active[idx] = true;
                        *range_ended_here = vm->is_last;
                    }
                } else if (cmd->addr2.kind == CSED_ADDR_REL_PLUS) {
                    uint64_t end_l = 0;
                    if (ckd_add(&end_l, vm->line_num, cmd->addr2.line)) {
                        end_l = UINT64_MAX;
                    }
                    vm->range_end[idx] = end_l;
                    if (end_l <= vm->line_num) {
                        vm->range_active[idx] = false;
                        *range_ended_here = true;
                    } else {
                        vm->range_active[idx] = true;
                        *range_ended_here = vm->is_last;
                    }
                } else if (cmd->addr2.kind == CSED_ADDR_REL_TILDE) {
                    uint64_t mult = cmd->addr2.line;
                    uint64_t end_l = vm->line_num;
                    if (mult > 0) {
                        uint64_t rem = vm->line_num % mult;
                        uint64_t add = (rem == 0) ? mult : (mult - rem);
                        if (ckd_add(&end_l, vm->line_num, add)) {
                            end_l = UINT64_MAX;
                        }
                    }
                    vm->range_end[idx] = end_l;
                    if (end_l <= vm->line_num) {
                        vm->range_active[idx] = false;
                        *range_ended_here = true;
                    } else {
                        vm->range_active[idx] = true;
                        *range_ended_here = vm->is_last;
                    }
                } else {
                    // CSED_ADDR_LAST, CSED_ADDR_REGEX, CSED_ADDR_STEP
                    vm->range_active[idx] = !vm->is_last || cmd->addr2.kind != CSED_ADDR_LAST;
                    *range_ended_here = vm->is_last;
                }
            }
        } else {
            matched = true;
            bool ends_now = false;
            if (cmd->addr2.kind == CSED_ADDR_LINE) {
                ends_now = (vm->line_num >= cmd->addr2.line);
            } else if (cmd->addr2.kind == CSED_ADDR_REL_PLUS ||
                       cmd->addr2.kind == CSED_ADDR_REL_TILDE) {
                ends_now = (vm->line_num >= vm->range_end[idx]);
            } else {
                ends_now = addr_matches_single(vm, &cmd->addr2);
                if (vm->runtime_err) {
                    return false;
                }
            }
            if (ends_now) {
                vm->range_active[idx] = false;
            }
            *range_ended_here = ends_now || vm->is_last;
        }
    }

    if (cmd->negated) {
        matched = !matched;
        *range_ended_here = true;
    }
    return matched;
}

// ============================================================================
// Replacement Expansion (with \u \l \U \L \E case conversion)
// ============================================================================

AG_INLINE char to_upper_ascii(char c) {
    return (c >= 'a' && c <= 'z') ? (char)(c - 32) : c;
}

AG_INLINE char to_lower_ascii(char c) {
    return (c >= 'A' && c <= 'Z') ? (char)(c + 32) : c;
}

static bool append_cased(ag_buf_t *dst, const char *src, size_t len, int *mode, int *one) {
    if (len == 0) {
        return true;
    }
    if (*mode == 0 && *one == 0) {
        return ag_buf_append(dst, src, len);
    }
    if (!ag_buf_reserve(dst, len)) {
        return false;
    }
    char *out = dst->data + dst->len;
    for (size_t i = 0; i < len; ++i) {
        char c = src[i];
        int eff = (*one != 0) ? *one : *mode;
        *one = 0;
        if (eff == 1) {
            c = to_upper_ascii(c);
        } else if (eff == 2) {
            c = to_lower_ascii(c);
        }
        out[i] = c;
    }
    dst->len += len;
    dst->data[dst->len] = '\0';
    return true;
}

bool csed_append_replacement(ag_buf_t *dst, const csed_subst_t *sub, const char *subj,
                             const csed_match_t *m) {
    if (sub->repl_is_plain) {
        return sub->repl_lit_len == 0 || ag_buf_append(dst, sub->repl_lit, sub->repl_lit_len);
    }
    int mode = 0;
    int one = 0;
    for (size_t i = 0; i < sub->seg_count; ++i) {
        const csed_rseg_t *s = &sub->segs[i];
        switch (s->kind) {
        case CSED_RSEG_LIT:
            if (!append_cased(dst, sub->repl_lit + s->off, s->len, &mode, &one)) {
                return false;
            }
            break;
        case CSED_RSEG_GROUP:
            if (s->grp < m->ngroups && m->groups[s->grp].valid) {
                size_t gs = m->groups[s->grp].start;
                size_t ge = m->groups[s->grp].end;
                if (!append_cased(dst, subj + gs, ge - gs, &mode, &one)) {
                    return false;
                }
            }
            break;
        case CSED_RSEG_UPPER_ONE:
            one = 1;
            break;
        case CSED_RSEG_LOWER_ONE:
            one = 2;
            break;
        case CSED_RSEG_UPPER_ALL:
            mode = 1;
            one = 0;
            break;
        case CSED_RSEG_LOWER_ALL:
            mode = 2;
            one = 0;
            break;
        case CSED_RSEG_CASE_END:
            mode = 0;
            one = 0;
            break;
        }
    }
    return true;
}

static bool exec_subst(csed_vm_t *vm, const csed_subst_t *sub) {
    csed_regex_t *re = sub->empty_re ? vm->last_re : sub->re;
    if (re == nullptr) {
        vm_err(vm, "no previous regular expression");
        return false;
    }
    if (!sub->empty_re) {
        vm->last_re = re;
    }

    const char *subj = vm->pat.data != nullptr ? vm->pat.data : "";
    size_t subj_len = vm->pat.len;

    vm->scratch.len = 0;
    if (vm->scratch.data != nullptr) {
        vm->scratch.data[0] = '\0';
    }

    size_t pos = 0;
    size_t emitted = 0;
    uint32_t match_num = 0;
    bool replaced = false;
    bool prev_nonempty = false;

    while (pos <= subj_len) {
        if (vm->loop_iters > 0 && ++vm->loop_work > CSED_MAX_LOOP_WORK) {
            vm_err(vm, "branch loop limit exceeded");
            return false;
        }
        csed_match_t m;
        if (!csed_regex_match(re, subj, subj_len, pos, &m)) {
            break;
        }
        size_t ms = m.groups[0].start;
        size_t me = m.groups[0].end;

        if (ms == me && ms == pos && prev_nonempty) {
            if (pos == subj_len) {
                break;
            }
            pos++;
            prev_nonempty = false;
            continue;
        }

        match_num++;
        bool do_sub = false;
        if (sub->nth > 0) {
            do_sub = sub->flag_global ? (match_num >= sub->nth) : (match_num == sub->nth);
        } else {
            do_sub = true;
        }

        if (do_sub) {
            if (ms > emitted && !ag_buf_append(&vm->scratch, subj + emitted, ms - emitted)) {
                vm_err(vm, "out of memory");
                return false;
            }
            if (!csed_append_replacement(&vm->scratch, sub, subj, &m)) {
                vm_err(vm, "out of memory");
                return false;
            }
            if (vm->scratch.len > CSED_MAX_SPACE_BYTES) {
                vm_err(vm, "pattern space limit exceeded");
                return false;
            }
            emitted = me;
            replaced = true;
            if (!sub->flag_global) {
                break;
            }
        }

        if (me > ms) {
            pos = me;
            prev_nonempty = true;
        } else {
            if (me == subj_len) {
                break;
            }
            pos = me + 1;
            prev_nonempty = false;
        }
    }

    if (!replaced) {
        return true;
    }

    if (emitted < subj_len &&
        !ag_buf_append(&vm->scratch, subj + emitted, subj_len - emitted)) {
        vm_err(vm, "out of memory");
        return false;
    }
    if (vm->scratch.data == nullptr) {
        if (!ag_buf_reserve(&vm->scratch, 1)) {
            vm_err(vm, "out of memory");
            return false;
        }
        vm->scratch.data[0] = '\0';
    }

    // O(1) swap pat <-> scratch
    ag_buf_t tmp = vm->pat;
    vm->pat = vm->scratch;
    vm->scratch = tmp;

    vm->subst_made = true;

    if (sub->flag_print && !write_pattern(vm, false)) {
        return false;
    }
    if (sub->wfile_idx >= 0 && !write_wfile(vm, sub->wfile_idx)) {
        return false;
    }
    return true;
}

// ============================================================================
// `l` Command (Unambiguous List, 70-col Wrap)
// ============================================================================

static bool exec_list(csed_vm_t *vm) {
    constexpr size_t WRAP_COL = 70;
    size_t col = 0;
    char lbuf[4096];
    size_t llen = 0;

    for (size_t i = 0; i < vm->pat.len; ++i) {
        unsigned char c = (unsigned char)vm->pat.data[i];
        char esc[4];
        size_t elen = 0;
        switch (c) {
        case '\\': esc[0] = '\\'; esc[1] = '\\'; elen = 2; break;
        case '\a': esc[0] = '\\'; esc[1] = 'a'; elen = 2; break;
        case '\b': esc[0] = '\\'; esc[1] = 'b'; elen = 2; break;
        case '\f': esc[0] = '\\'; esc[1] = 'f'; elen = 2; break;
        case '\r': esc[0] = '\\'; esc[1] = 'r'; elen = 2; break;
        case '\t': esc[0] = '\\'; esc[1] = 't'; elen = 2; break;
        case '\v': esc[0] = '\\'; esc[1] = 'v'; elen = 2; break;
        default:
            if (c >= 0x20 && c < 0x7f) {
                esc[0] = (char)c;
                elen = 1;
            } else {
                esc[0] = '\\';
                esc[1] = (char)('0' + ((c >> 6) & 7));
                esc[2] = (char)('0' + ((c >> 3) & 7));
                esc[3] = (char)('0' + (c & 7));
                elen = 4;
            }
            break;
        }
        if (llen + 8 > sizeof(lbuf)) {
            if (!csed_writer_write(vm->writer, lbuf, llen)) {
                return false;
            }
            llen = 0;
        }
        if (col + elen >= WRAP_COL) {
            lbuf[llen++] = '\\';
            lbuf[llen++] = '\n';
            col = 0;
        }
        memcpy(lbuf + llen, esc, elen);
        llen += elen;
        col += elen;
    }
    if (llen + 2 > sizeof(lbuf)) {
        if (!csed_writer_write(vm->writer, lbuf, llen)) {
            return false;
        }
        llen = 0;
    }
    lbuf[llen++] = '$';
    lbuf[llen++] = '\n';
    if (!csed_writer_write(vm->writer, lbuf, llen)) {
        return false;
    }
    if (vm->opts->unbuffered) {
        return csed_writer_flush(vm->writer);
    }
    return true;
}

// ============================================================================
// Main Streaming VM Execution Loop
// ============================================================================

static bool open_wfiles(csed_prog_t *prog, bool sandbox, char *err_buf, size_t err_cap) {
    if (sandbox && prog->wfile_count > 0) {
        if (err_buf != nullptr && err_cap > 0) {
            (void)snprintf(err_buf, err_cap, "command disabled in --sandbox mode");
        }
        return false;
    }
    for (size_t i = 0; i < prog->wfile_count; ++i) {
        int fd = open(prog->wfiles[i].path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0666);
        if (fd < 0) {
            if (err_buf != nullptr && err_cap > 0) {
                (void)snprintf(err_buf, err_cap, "%s: %s", prog->wfiles[i].path, strerror(errno));
            }
            for (size_t j = 0; j < i; ++j) {
                close(prog->wfiles[j].fd);
                prog->wfiles[j].fd = -1;
            }
            return false;
        }
        prog->wfiles[i].fd = fd;
    }
    return true;
}

static void close_wfiles(csed_prog_t *prog) {
    for (size_t i = 0; i < prog->wfile_count; ++i) {
        if (prog->wfiles[i].fd >= 0) {
            close(prog->wfiles[i].fd);
            prog->wfiles[i].fd = -1;
        }
    }
}

static bool run_vm_stream(csed_prog_t *prog, const csed_run_opts_t *opts, csed_reader_t *reader,
                          csed_writer_t *writer, csed_regex_t **last_re_io, int *exit_code_out,
                          bool *explicit_quit_out, char *err_buf, size_t err_cap) {
    csed_vm_t vm = {};
    vm.prog = prog;
    vm.opts = opts;
    vm.reader = reader;
    vm.writer = writer;
    vm.err_buf = err_buf;
    vm.err_cap = err_cap;
    if (last_re_io != nullptr) {
        vm.last_re = *last_re_io;
    }
    ag_buf_init(&vm.pat);
    ag_buf_init(&vm.hold);
    ag_buf_init(&vm.scratch);

    bool explicit_quit = false;
    if (prog->cmd_count > 0) {
        vm.range_active = (bool *)calloc(prog->cmd_count, sizeof(bool));
        vm.range_end = (uint64_t *)calloc(prog->cmd_count, sizeof(uint64_t));
        if (vm.range_active == nullptr || vm.range_end == nullptr) {
            vm_err(&vm, "out of memory");
            goto cleanup;
        }
    }

    bool need_lookahead = prog->uses_dollar;
    char delim = prog->delim;

    while (reader_read_line(reader, &vm.pat, &vm.has_delim, &vm.is_last, need_lookahead)) {
        vm.line_num++;
        vm.subst_made = false;
        vm.restarted_cycle = false;
        vm.loop_iters = 0;
        vm.loop_work = 0;
        size_t loop_bytes = 0;

    restart_cycle:;
        bool auto_print = !prog->quiet;
        bool quit_now = false;

        for (size_t pc = 0; pc < prog->cmd_count;) {
            const csed_cmd_t *cmd = &prog->cmds[pc];
            if (cmd->kind == CSED_CMD_GROUP_END || cmd->kind == CSED_CMD_NOP) {
                pc++;
                continue;
            }

            bool range_ended = true;
            bool matched = cmd_matches(&vm, pc, &range_ended);
            if (vm.runtime_err) {
                goto cleanup;
            }
            if (!matched) {
                if (cmd->kind == CSED_CMD_GROUP_BEGIN) {
                    pc = cmd->jump_target + 1; // skips past matching GROUP_END
                } else {
                    pc++;
                }
                continue;
            }

            size_t next_pc = pc + 1;

            switch (cmd->kind) {
            case CSED_CMD_GROUP_BEGIN:
                break;

            case CSED_CMD_SUBST:
                if (!exec_subst(&vm, &cmd->u.subst)) {
                    goto cleanup;
                }
                break;

            case CSED_CMD_TRANSLIT: {
                const uint8_t *lut = cmd->u.lut;
                unsigned char *p = (unsigned char *)vm.pat.data;
                for (size_t i = 0; i < vm.pat.len; ++i) {
                    p[i] = lut[p[i]];
                }
                break;
            }

            case CSED_CMD_DELETE:
                auto_print = false;
                goto end_cycle;

            case CSED_CMD_DELETE_LINE: {
                const char *nl =
                    vm.pat.len > 0 ? csed_simd_memchr(vm.pat.data, '\n', vm.pat.len) : nullptr;
                if (nl == nullptr) {
                    auto_print = false;
                    goto end_cycle;
                }
                size_t drop = (size_t)(nl - vm.pat.data) + 1;
                size_t rem = vm.pat.len - drop;
                if (rem > 0) {
                    memmove(vm.pat.data, vm.pat.data + drop, rem);
                }
                vm.pat.len = rem;
                vm.pat.data[rem] = '\0';
                if (++vm.loop_iters > CSED_MAX_LOOP_ITERS ||
                    ckd_add(&loop_bytes, loop_bytes, rem + 1u) ||
                    loop_bytes > CSED_MAX_LOOP_BYTES) {
                    vm_err(&vm, "branch loop limit exceeded");
                    goto cleanup;
                }
                vm.restarted_cycle = true;
                goto restart_cycle;
            }

            case CSED_CMD_PRINT:
                if (!write_pattern(&vm, false)) {
                    goto cleanup;
                }
                break;

            case CSED_CMD_PRINT_LINE: {
                const char *nl =
                    vm.pat.len > 0 ? csed_simd_memchr(vm.pat.data, '\n', vm.pat.len) : nullptr;
                size_t plen = nl != nullptr ? (size_t)(nl - vm.pat.data) : vm.pat.len;
                if (plen > 0 && !csed_writer_write(writer, vm.pat.data, plen)) {
                    goto cleanup;
                }
                if ((nl != nullptr || vm.has_delim) && !csed_writer_write_ch(writer, delim)) {
                    goto cleanup;
                }
                if (opts->unbuffered && !csed_writer_flush(writer)) {
                    goto cleanup;
                }
                break;
            }

            case CSED_CMD_QUIT:
                vm.exit_code = cmd->u.exit_code;
                explicit_quit = true;
                quit_now = true;
                goto end_cycle;

            case CSED_CMD_QUIT_SILENT:
                vm.exit_code = cmd->u.exit_code;
                auto_print = false;
                explicit_quit = true;
                quit_now = true;
                goto end_cycle;

            case CSED_CMD_APPEND:
                if (!pending_push(&vm.pending, false, cmd->u.text.data, cmd->u.text.len)) {
                    vm_err(&vm, "out of memory");
                    goto cleanup;
                }
                break;

            case CSED_CMD_INSERT:
                if (cmd->u.text.len > 0 &&
                    !csed_writer_write(writer, cmd->u.text.data, cmd->u.text.len)) {
                    goto cleanup;
                }
                if (!csed_writer_write_ch(writer, delim)) {
                    goto cleanup;
                }
                if (opts->unbuffered && !csed_writer_flush(writer)) {
                    goto cleanup;
                }
                break;

            case CSED_CMD_CHANGE:
                auto_print = false;
                if (range_ended) {
                    if (cmd->u.text.len > 0 &&
                        !csed_writer_write(writer, cmd->u.text.data, cmd->u.text.len)) {
                        goto cleanup;
                    }
                    if (!csed_writer_write_ch(writer, delim)) {
                        goto cleanup;
                    }
                    if (opts->unbuffered && !csed_writer_flush(writer)) {
                        goto cleanup;
                    }
                }
                goto end_cycle;

            case CSED_CMD_NEXT:
                if (auto_print && !write_pattern(&vm, false)) {
                    goto cleanup;
                }
                if (vm.pending.count > 0 && !pending_flush(&vm.pending, writer, delim)) {
                    goto cleanup;
                }
                if (!reader_read_line(reader, &vm.pat, &vm.has_delim, &vm.is_last,
                                      need_lookahead)) {
                    auto_print = false;
                    quit_now = true;
                    goto end_cycle;
                }
                vm.line_num++;
                vm.subst_made = false;
                vm.loop_iters = 0;
                vm.loop_work = 0;
                loop_bytes = 0;
                break;

            case CSED_CMD_NEXT_APPEND: {
                bool next_has_delim = false;
                bool next_is_last = false;
                if (!reader_read_line(reader, &vm.scratch, &next_has_delim, &next_is_last,
                                      need_lookahead)) {
                    // GNU sed: auto-print pattern space on N at EOF and quit
                    quit_now = true;
                    goto end_cycle;
                }
                size_t need = 0;
                if (ckd_add(&need, vm.pat.len, vm.scratch.len) ||
                    ckd_add(&need, need, (size_t)1) || need > CSED_MAX_SPACE_BYTES) {
                    vm_err(&vm, "pattern space limit exceeded");
                    goto cleanup;
                }
                if (!ag_buf_append_ch(&vm.pat, '\n') ||
                    (vm.scratch.len > 0 &&
                     !ag_buf_append(&vm.pat, vm.scratch.data, vm.scratch.len))) {
                    vm_err(&vm, "out of memory");
                    goto cleanup;
                }
                vm.has_delim = next_has_delim;
                vm.is_last = next_is_last;
                vm.line_num++;
                vm.subst_made = false;
                vm.loop_iters = 0;
                vm.loop_work = 0;
                loop_bytes = 0;
                break;
            }

            case CSED_CMD_HOLD_COPY:
                vm.hold.len = 0;
                if (vm.hold.data != nullptr) vm.hold.data[0] = '\0';
                if (vm.pat.len > 0 && !ag_buf_append(&vm.hold, vm.pat.data, vm.pat.len)) {
                    vm_err(&vm, "out of memory");
                    goto cleanup;
                }
                if (vm.hold.cap > CSED_IO_BUF_SIZE && vm.hold.len <= CSED_IO_BUF_SIZE / 4) {
                    csed_buf_shrink(&vm.hold, 65536u);
                }
                break;

            case CSED_CMD_HOLD_APPEND: {
                size_t need = 0;
                if (ckd_add(&need, vm.hold.len, vm.pat.len) ||
                    ckd_add(&need, need, (size_t)1) || need > CSED_MAX_SPACE_BYTES) {
                    vm_err(&vm, "hold space limit exceeded");
                    goto cleanup;
                }
                if (!ag_buf_append_ch(&vm.hold, '\n') ||
                    (vm.pat.len > 0 && !ag_buf_append(&vm.hold, vm.pat.data, vm.pat.len))) {
                    vm_err(&vm, "out of memory");
                    goto cleanup;
                }
                break;
            }

            case CSED_CMD_GET_COPY:
                vm.pat.len = 0;
                if (vm.pat.data != nullptr) vm.pat.data[0] = '\0';
                if (vm.hold.len > 0 && !ag_buf_append(&vm.pat, vm.hold.data, vm.hold.len)) {
                    vm_err(&vm, "out of memory");
                    goto cleanup;
                }
                break;

            case CSED_CMD_GET_APPEND: {
                size_t need = 0;
                if (ckd_add(&need, vm.pat.len, vm.hold.len) ||
                    ckd_add(&need, need, (size_t)1) || need > CSED_MAX_SPACE_BYTES) {
                    vm_err(&vm, "pattern space limit exceeded");
                    goto cleanup;
                }
                if (!ag_buf_append_ch(&vm.pat, '\n') ||
                    (vm.hold.len > 0 && !ag_buf_append(&vm.pat, vm.hold.data, vm.hold.len))) {
                    vm_err(&vm, "out of memory");
                    goto cleanup;
                }
                break;
            }

            case CSED_CMD_EXCHANGE: {
                ag_buf_t tmp = vm.pat;
                vm.pat = vm.hold;
                vm.hold = tmp;
                if (vm.pat.data == nullptr) {
                    if (!ag_buf_reserve(&vm.pat, 1)) {
                        vm_err(&vm, "out of memory");
                        goto cleanup;
                    }
                    vm.pat.data[0] = '\0';
                }
                break;
            }

            case CSED_CMD_LINE_NUM: {
                char num_buf[32];
                int nlen = snprintf(num_buf, sizeof(num_buf), "%llu",
                                    (unsigned long long)vm.line_num);
                if (nlen > 0 && !csed_writer_write(writer, num_buf, (size_t)nlen)) {
                    goto cleanup;
                }
                if (!csed_writer_write_ch(writer, delim)) {
                    goto cleanup;
                }
                if (opts->unbuffered && !csed_writer_flush(writer)) {
                    goto cleanup;
                }
                break;
            }

            case CSED_CMD_LIST:
                if (!exec_list(&vm)) {
                    goto cleanup;
                }
                break;

            case CSED_CMD_READ_FILE:
                if (prog->sandbox || opts->sandbox) {
                    vm_err(&vm, "command disabled in --sandbox mode");
                    goto cleanup;
                }
                if (cmd->addr_count == 1 && cmd->addr1.kind == CSED_ADDR_LINE &&
                    cmd->addr1.line == 0 && !cmd->negated) {
                    // GNU sed 4.9 `0r file`: emit file contents immediately before line 1
                    if (!write_read_file_contents(cmd->u.text.data, writer)) {
                        goto cleanup;
                    }
                    if (opts->unbuffered && !csed_writer_flush(writer)) {
                        goto cleanup;
                    }
                } else if (!pending_push(&vm.pending, true, cmd->u.text.data, cmd->u.text.len)) {
                    vm_err(&vm, "out of memory");
                    goto cleanup;
                }
                break;

            case CSED_CMD_WRITE_FILE:
                if (!write_wfile(&vm, cmd->u.wfile_idx)) {
                    goto cleanup;
                }
                break;

            case CSED_CMD_BRANCH:
                if (cmd->jump_target >= prog->cmd_count) {
                    goto end_cycle;
                }
                next_pc = cmd->jump_target;
                if (next_pc <= pc &&
                    (++vm.loop_iters > CSED_MAX_LOOP_ITERS ||
                     ckd_add(&loop_bytes, loop_bytes, vm.pat.len + 1u) ||
                     loop_bytes > CSED_MAX_LOOP_BYTES)) {
                    vm_err(&vm, "branch loop limit exceeded");
                    goto cleanup;
                }
                break;

            case CSED_CMD_TEST:
                if (vm.subst_made) {
                    vm.subst_made = false;
                    if (cmd->jump_target >= prog->cmd_count) {
                        goto end_cycle;
                    }
                    next_pc = cmd->jump_target;
                    if (next_pc <= pc &&
                        (++vm.loop_iters > CSED_MAX_LOOP_ITERS ||
                         ckd_add(&loop_bytes, loop_bytes, vm.pat.len + 1u) ||
                         loop_bytes > CSED_MAX_LOOP_BYTES)) {
                        vm_err(&vm, "branch loop limit exceeded");
                        goto cleanup;
                    }
                }
                break;

            case CSED_CMD_TEST_NOT:
                if (!vm.subst_made) {
                    if (cmd->jump_target >= prog->cmd_count) {
                        goto end_cycle;
                    }
                    next_pc = cmd->jump_target;
                    if (next_pc <= pc &&
                        (++vm.loop_iters > CSED_MAX_LOOP_ITERS ||
                         ckd_add(&loop_bytes, loop_bytes, vm.pat.len + 1u) ||
                         loop_bytes > CSED_MAX_LOOP_BYTES)) {
                        vm_err(&vm, "branch loop limit exceeded");
                        goto cleanup;
                    }
                } else {
                    vm.subst_made = false;
                }
                break;

            default:
                break;
            }
            pc = next_pc;
        }

    end_cycle:
        if (auto_print && !write_pattern(&vm, false)) {
            goto cleanup;
        }
        if (vm.pending.count > 0 && !pending_flush(&vm.pending, writer, delim)) {
            goto cleanup;
        }
        if (vm.scratch.cap > CSED_IO_BUF_SIZE && vm.pat.len <= CSED_IO_BUF_SIZE / 4) {
            vm.scratch.len = 0;
            csed_buf_shrink(&vm.scratch, 65536u);
        }
        if (quit_now) {
            break;
        }
    }

cleanup:
    if (last_re_io != nullptr) {
        *last_re_io = vm.last_re;
    }
    ag_buf_destroy(&vm.pat);
    ag_buf_destroy(&vm.hold);
    ag_buf_destroy(&vm.scratch);
    free(vm.pending.items);
    free(vm.range_active);
    free(vm.range_end);

    if (exit_code_out != nullptr) {
        *exit_code_out = vm.exit_code;
    }
    if (explicit_quit_out != nullptr) {
        *explicit_quit_out = explicit_quit;
    }
    return !vm.runtime_err && !reader->io_err && !writer->write_err;
}

static bool run_vm(csed_prog_t *prog, const csed_run_opts_t *opts, csed_reader_t *reader,
                   csed_writer_t *writer, int *exit_code_out, char *err_buf, size_t err_cap) {
    if (!open_wfiles(prog, prog->sandbox || opts->sandbox, err_buf, err_cap)) {
        return false;
    }
    csed_regex_t *last_re = nullptr;
    bool ok = run_vm_stream(prog, opts, reader, writer, &last_re, exit_code_out, nullptr, err_buf,
                            err_cap);
    close_wfiles(prog);
    return ok;
}

// ============================================================================
// Public Execution Entry Points
// ============================================================================

bool csed_exec_files(csed_prog_t *prog, const csed_run_opts_t *opts, const char *const *inputs,
                     size_t input_count, int out_fd, int *exit_code_out, char *err_buf,
                     size_t err_cap) {
    csed_writer_t writer;
    if (!csed_writer_init_fd(&writer, out_fd, opts->unbuffered)) {
        if (err_buf != nullptr && err_cap > 0) {
            (void)snprintf(err_buf, err_cap, "out of memory");
        }
        return false;
    }

    int code = 0;
    bool io_err = false;
    if (csed_fast_try_files(prog, opts, inputs, input_count, &writer, &code, &io_err, err_buf,
                            err_cap)) {
        bool flushed = csed_writer_flush(&writer);
        bool ok = !io_err && !writer.write_err && flushed;
        csed_writer_destroy(&writer);
        if (exit_code_out != nullptr) {
            *exit_code_out = code;
        }
        return ok;
    }

    bool ok = true;
    if (opts->separate && input_count > 1) {
        if (!open_wfiles(prog, prog->sandbox || opts->sandbox, err_buf, err_cap)) {
            csed_writer_destroy(&writer);
            return false;
        }
        csed_regex_t *last_re = nullptr;
        for (size_t i = 0; i < input_count; ++i) {
            csed_reader_t reader;
            reader_init_files(&reader, &inputs[i], 1, prog->delim, err_buf, err_cap);
            bool explicit_quit = false;
            int file_code = 0;
            ok = run_vm_stream(prog, opts, &reader, &writer, &last_re, &file_code, &explicit_quit,
                               err_buf, err_cap);
            reader_destroy(&reader);
            if (file_code != 0) {
                code = file_code;
            }
            if (!ok || explicit_quit) {
                break;
            }
            if (writer.wrote_any && writer.last_byte != prog->delim) {
                writer.pending_delim = true;
                writer.pending_delim_ch = prog->delim;
            }
        }
        close_wfiles(prog);
    } else {
        csed_reader_t reader;
        reader_init_files(&reader, inputs, input_count, prog->delim, err_buf, err_cap);
        ok = run_vm(prog, opts, &reader, &writer, &code, err_buf, err_cap);
        reader_destroy(&reader);
    }

    bool flushed = csed_writer_flush(&writer);
    csed_writer_destroy(&writer);
    if (exit_code_out != nullptr) {
        *exit_code_out = code;
    }
    return ok && flushed;
}

bool csed_exec_buffer(csed_prog_t *prog, const csed_run_opts_t *opts, const char *input,
                      size_t input_len, ag_buf_t *out, int *exit_code_out, char *err_buf,
                      size_t err_cap) {
    csed_writer_t writer;
    csed_writer_init_mem(&writer, out);

    int code = 0;
    if (csed_fast_try_buffer(prog, opts, input, input_len, &writer, &code)) {
        if (exit_code_out != nullptr) {
            *exit_code_out = code;
        }
        return !writer.write_err;
    }

    csed_reader_t reader;
    reader_init_mem(&reader, input, input_len, prog->delim);
    bool ok = run_vm(prog, opts, &reader, &writer, &code, err_buf, err_cap);
    reader_destroy(&reader);
    if (exit_code_out != nullptr) {
        *exit_code_out = code;
    }
    return ok;
}
