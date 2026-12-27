#include "cwc.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <pthread/qos.h>
#endif

static constexpr size_t CWC_READ_BUF_SIZE = 512u * 1024u;
static constexpr size_t CWC_MT_THRESHOLD = 2u * 1024u * 1024u;
static constexpr size_t CWC_MIN_CHUNK_SIZE = 1u * 1024u * 1024u;
static constexpr uint32_t CWC_MAX_AUTO_THREADS = 12u;

uint32_t cwc_detect_threads(void) {
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n <= 1) {
        return 1u;
    }
    if ((uint64_t)n > (uint64_t)CWC_MAX_AUTO_THREADS) {
        return CWC_MAX_AUTO_THREADS;
    }
    return (uint32_t)n;
}

static bool init_worker_attr(pthread_attr_t *attr) {
    if (pthread_attr_init(attr) != 0) {
        return false;
    }
#if defined(__APPLE__)
    (void)pthread_attr_set_qos_class_np(attr, QOS_CLASS_USER_INITIATED, 0);
#endif
    return true;
}

// Determine how many trailing bytes (0..3) at the end of a read() buffer belong
// to an incomplete valid UTF-8 codepoint so they can be carried to the next read().
static size_t utf8_trailing_incomplete(const uint8_t *buf, size_t len) {
    if (len == 0) {
        return 0;
    }
    size_t back = (len < 3u) ? len : 3u;
    for (size_t k = 1u; k <= back; ++k) {
        uint8_t b = buf[len - k];
        if ((b & 0x80u) == 0u) {
            return 0; // ASCII terminates any prior sequence
        }
        if ((b & 0xC0u) != 0x80u) {
            // Found lead byte at offset (len - k); check expected sequence length
            size_t need = 0;
            if ((b & 0xE0u) == 0xC0u && b >= 0xC2u) {
                need = 2u;
            } else if ((b & 0xF0u) == 0xE0u) {
                need = 3u;
            } else if ((b & 0xF8u) == 0xF0u && b <= 0xF4u) {
                need = 4u;
            }
            if (need > k) {
                return k;
            }
            return 0;
        }
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Parallel intra-file pread() chunk worker (zero mmap faults, L2-resident!)
// ---------------------------------------------------------------------------

typedef struct {
    alignas(AG_CACHE_LINE) int fd;
    size_t offset;
    size_t len;
    uint32_t flags;
    int err_no;
    bool failed;
    cwc_chunk_res_t res;
} cwc_chunk_task_t;

static void scan_pread_slice(cwc_chunk_task_t *task) {
    memset(&task->res, 0, sizeof(task->res));
    task->failed = false;
    task->err_no = 0;

    if (task->len == 0u) {
        task->res.first_is_ws = true;
        task->res.last_is_ws = true;
        return;
    }

    size_t bsz = (task->len < CWC_READ_BUF_SIZE) ? task->len : CWC_READ_BUF_SIZE;
    uint8_t *buf = (uint8_t *)malloc(bsz + 8u);
    if (AG_UNLIKELY(buf == nullptr)) {
        task->failed = true;
        task->err_no = ENOMEM;
        return;
    }

    bool need_utf8_carry = ((task->flags & (CWC_FLAG_MAX_LINE | CWC_FLAG_CHARS)) != 0u) &&
                           ((task->flags & CWC_FLAG_C_LOCALE) == 0u);
    size_t pos = 0;
    size_t carry = 0;

    while (pos < task->len) {
        size_t want = task->len - pos;
        if (want > bsz) {
            want = bsz;
        }
        ssize_t n;
        do {
            n = pread(task->fd, buf + carry, want, (off_t)(task->offset + pos));
        } while (n < 0 && errno == EINTR);

        if (AG_UNLIKELY(n < 0)) {
            task->failed = true;
            task->err_no = errno;
            free(buf);
            return;
        }
        if (n == 0) {
            break;
        }

        pos += (size_t)n;
        size_t avail = carry + (size_t)n;
        size_t process_len = avail;
        size_t next_carry = 0;
        if (need_utf8_carry && pos < task->len) {
            next_carry = utf8_trailing_incomplete(buf, avail);
            process_len = avail - next_carry;
        }

        if (process_len > 0u) {
            cwc_chunk_res_t sub;
            cwc_scan_chunk(buf, process_len, task->flags, &sub);
            cwc_chunk_combine(&task->res, &sub, task->flags);
        }

        if (next_carry > 0u) {
            memmove(buf, buf + process_len, next_carry);
        }
        carry = next_carry;
    }

    if (carry > 0u) {
        cwc_chunk_res_t sub;
        cwc_scan_chunk(buf, carry, task->flags, &sub);
        cwc_chunk_combine(&task->res, &sub, task->flags);
    }

    free(buf);
}

static void *chunk_worker_main(void *arg) {
    scan_pread_slice((cwc_chunk_task_t *)arg);
    return nullptr;
}

static int scan_fd_pread_parallel(int fd, size_t start_off, size_t size, uint32_t flags,
                                  uint32_t threads, cwc_counts_t *out, int *out_errno) {
    uint32_t max_chunks = (uint32_t)(size / CWC_MIN_CHUNK_SIZE);
    if (max_chunks < 1u) {
        max_chunks = 1u;
    }
    uint32_t n_chunks = (threads < max_chunks) ? threads : max_chunks;
    if (n_chunks > 64u) {
        n_chunks = 64u;
    }

    bool align_utf8 = ((flags & (CWC_FLAG_MAX_LINE | CWC_FLAG_CHARS)) != 0u) &&
                      ((flags & CWC_FLAG_C_LOCALE) == 0u);

    size_t offsets[65];
    const size_t page_mask = (size_t)AG_PAGE_SIZE - 1u;
    offsets[0] = start_off;
    offsets[n_chunks] = start_off + size;

    for (uint32_t k = 1u; k < n_chunks; ++k) {
        size_t rel = (size / (size_t)n_chunks) * (size_t)k;
        rel = (rel + page_mask) & ~page_mask;
        if (rel > size) {
            rel = size;
        }
        size_t target = start_off + rel;
        if (align_utf8 && target < offsets[n_chunks]) {
            uint8_t probe[3];
            size_t rem = offsets[n_chunks] - target;
            size_t plen = (rem < 3u) ? rem : 3u;
            ssize_t pn;
            do {
                pn = pread(fd, probe, plen, (off_t)target);
            } while (pn < 0 && errno == EINTR);
            if (pn > 0) {
                for (ssize_t j = 0; j < pn && (probe[j] & 0xC0u) == 0x80u; ++j) {
                    target++;
                }
            }
        }
        if (target < offsets[k - 1u]) {
            target = offsets[k - 1u];
        }
        offsets[k] = target;
    }

    cwc_chunk_task_t tasks[64];
    pthread_t tids[64];
    bool has_tid[64];

    for (uint32_t k = 0; k < n_chunks; ++k) {
        tasks[k].fd = fd;
        tasks[k].offset = offsets[k];
        tasks[k].len = offsets[k + 1u] - offsets[k];
        tasks[k].flags = flags;
        tasks[k].err_no = 0;
        tasks[k].failed = false;
        has_tid[k] = false;
    }

    pthread_attr_t attr;
    bool have_attr = init_worker_attr(&attr);
    const pthread_attr_t *attr_ptr = have_attr ? &attr : nullptr;

    for (uint32_t k = 1u; k < n_chunks; ++k) {
        if (tasks[k].len == 0u) {
            tasks[k].res = (cwc_chunk_res_t){.first_is_ws = true, .last_is_ws = true};
            continue;
        }
        if (pthread_create(&tids[k], attr_ptr, chunk_worker_main, &tasks[k]) == 0) {
            has_tid[k] = true;
        } else {
            scan_pread_slice(&tasks[k]);
        }
    }

    scan_pread_slice(&tasks[0]);

    for (uint32_t k = 1u; k < n_chunks; ++k) {
        if (has_tid[k]) {
            (void)pthread_join(tids[k], nullptr);
        }
    }
    if (have_attr) {
        (void)pthread_attr_destroy(&attr);
    }

    for (uint32_t k = 0; k < n_chunks; ++k) {
        if (AG_UNLIKELY(tasks[k].failed)) {
            *out_errno = tasks[k].err_no;
            return -1;
        }
    }

    cwc_fold_t fold;
    cwc_fold_init(&fold);
    for (uint32_t k = 0; k < n_chunks; ++k) {
        cwc_fold_merge(&fold, &tasks[k].res, flags);
    }
    *out = cwc_fold_finish(&fold);
    return 0;
}

// ---------------------------------------------------------------------------
// Streaming read() fallback (stdin, pipes, non-seekable or small files)
// ---------------------------------------------------------------------------

static int scan_fd_streaming(int fd, uint32_t flags, cwc_counts_t *out, int *out_errno) {
    uint8_t *buf = (uint8_t *)malloc(CWC_READ_BUF_SIZE + 8u);
    if (AG_UNLIKELY(buf == nullptr)) {
        *out_errno = ENOMEM;
        return -1;
    }

    cwc_fold_t fold;
    cwc_fold_init(&fold);

    bool need_utf8_carry = ((flags & (CWC_FLAG_MAX_LINE | CWC_FLAG_CHARS)) != 0u) &&
                           ((flags & CWC_FLAG_C_LOCALE) == 0u);
    size_t carry = 0;

    for (;;) {
        ssize_t n;
        do {
            n = read(fd, buf + carry, CWC_READ_BUF_SIZE);
        } while (n < 0 && errno == EINTR);

        if (n < 0) {
            *out_errno = errno;
            free(buf);
            return -1;
        }
        if (n == 0) {
            break;
        }

        size_t avail = carry + (size_t)n;
        size_t process_len = avail;
        size_t next_carry = 0;
        if (need_utf8_carry) {
            next_carry = utf8_trailing_incomplete(buf, avail);
            process_len = avail - next_carry;
        }

        if (process_len > 0u) {
            cwc_chunk_res_t chunk;
            cwc_scan_chunk(buf, process_len, flags, &chunk);
            cwc_fold_merge(&fold, &chunk, flags);
        }

        if (next_carry > 0u) {
            memmove(buf, buf + process_len, next_carry);
        }
        carry = next_carry;
    }

    if (carry > 0u) {
        cwc_chunk_res_t chunk;
        cwc_scan_chunk(buf, carry, flags, &chunk);
        cwc_fold_merge(&fold, &chunk, flags);
    }

    free(buf);
    *out = cwc_fold_finish(&fold);
    return 0;
}

static bool can_use_fstat_fast_path(uint32_t flags) {
    uint32_t metrics = flags & CWC_FLAG_METRICS;
    if (metrics == CWC_FLAG_BYTES) {
        return true;
    }
    if ((flags & CWC_FLAG_C_LOCALE) != 0u &&
        (metrics & (CWC_FLAG_LINES | CWC_FLAG_WORDS | CWC_FLAG_MAX_LINE)) == 0u) {
        return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// Single-fd and single-file counting entry points
// ---------------------------------------------------------------------------

int cwc_count_fd(int fd, uint32_t flags, uint32_t threads, cwc_counts_t *out, bool *out_is_regular,
                 int *out_errno) {
    *out = (cwc_counts_t){0, 0, 0, 0, 0};
    *out_is_regular = false;
    *out_errno = 0;

    struct stat st;
    if (fstat(fd, &st) == 0 && S_ISREG(st.st_mode)) {
        *out_is_regular = true;
        if (st.st_size > 0) {
            off_t cur_off = lseek(fd, 0, SEEK_CUR);
            if (cur_off >= 0 && cur_off <= st.st_size) {
                size_t rem = (size_t)(st.st_size - cur_off);
                // O(1) fast path for -c (or -m in C locale) on regular files: 0 bytes read!
                if (can_use_fstat_fast_path(flags)) {
                    out->bytes = (uint64_t)rem;
                    if ((flags & CWC_FLAG_CHARS) != 0u) {
                        out->chars = (uint64_t)rem;
                    }
                    return 0;
                }
                // Parallel pread() chunks for large regular files (zero mmap page-fault overhead)
                if (rem >= CWC_MT_THRESHOLD && threads > 1u) {
                    return scan_fd_pread_parallel(fd, (size_t)cur_off, rem, flags, threads, out,
                                                  out_errno);
                }
            }
        }
    }

    return scan_fd_streaming(fd, flags, out, out_errno);
}

int cwc_count_file(const char *path, uint32_t flags, uint32_t threads, cwc_counts_t *out,
                   bool *out_is_regular, bool *out_is_dir, int *out_errno) {
    *out = (cwc_counts_t){0, 0, 0, 0, 0};
    *out_is_regular = false;
    *out_is_dir = false;
    *out_errno = 0;

    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        *out_errno = errno;
        return -1;
    }

    struct stat st;
    if (fstat(fd, &st) == 0) {
        if (S_ISDIR(st.st_mode)) {
            *out_is_dir = true;
            *out_errno = EISDIR;
            close(fd);
            return -1;
        }
        if (S_ISREG(st.st_mode)) {
            *out_is_regular = true;
            if (st.st_size > 0) {
                size_t sz = (size_t)st.st_size;
                if (can_use_fstat_fast_path(flags)) {
                    out->bytes = (uint64_t)sz;
                    if ((flags & CWC_FLAG_CHARS) != 0u) {
                        out->chars = (uint64_t)sz;
                    }
                    close(fd);
                    return 0;
                }
                if (sz >= CWC_MT_THRESHOLD && threads > 1u) {
                    int rc = scan_fd_pread_parallel(fd, 0u, sz, flags, threads, out, out_errno);
                    close(fd);
                    return rc;
                }
            }
        }
    }

#if defined(POSIX_FADV_SEQUENTIAL)
    (void)posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
#endif

    int rc = scan_fd_streaming(fd, flags, out, out_errno);
    close(fd);
    return rc;
}

// ---------------------------------------------------------------------------
// Multi-file parallel work queue (cache-line padded slots, order-preserving)
// ---------------------------------------------------------------------------

typedef struct {
    alignas(AG_CACHE_LINE) const char *path;
    cwc_counts_t counts;
    int status;     // 0 = ok, -1 = error
    int err_no;
    bool is_regular;
    bool is_dir;
    bool is_empty_name;
} cwc_file_slot_t;

typedef struct {
    cwc_file_slot_t *slots;
    size_t count;
    uint32_t flags;
    uint32_t per_file_threads;
    atomic_size_t next_idx;
} cwc_pool_t;

static void *file_worker_main(void *arg) {
    cwc_pool_t *pool = (cwc_pool_t *)arg;
    for (;;) {
        size_t idx = atomic_fetch_add_explicit(&pool->next_idx, 1u, memory_order_relaxed);
        if (idx >= pool->count) {
            break;
        }
        cwc_file_slot_t *s = &pool->slots[idx];
        if (s->is_empty_name) {
            s->status = -1;
            continue;
        }
        s->status = cwc_count_file(s->path, pool->flags, pool->per_file_threads, &s->counts,
                                   &s->is_regular, &s->is_dir, &s->err_no);
    }
    return nullptr;
}

// ---------------------------------------------------------------------------
// Output formatting (GNU wc parity)
// ---------------------------------------------------------------------------

static int count_digits_u64(uint64_t v) {
    int d = 1;
    while (v >= 10ULL) {
        v /= 10ULL;
        d++;
    }
    return d;
}

static uint32_t count_selected_fields(uint32_t flags) {
    uint32_t n = 0;
    if ((flags & CWC_FLAG_LINES) != 0) n++;
    if ((flags & CWC_FLAG_WORDS) != 0) n++;
    if ((flags & CWC_FLAG_CHARS) != 0) n++;
    if ((flags & CWC_FLAG_BYTES) != 0) n++;
    if ((flags & CWC_FLAG_MAX_LINE) != 0) n++;
    return n;
}

static void append_padded_u64(ag_buf_t *out, uint64_t val, int width, bool first) {
    if (!first) {
        (void)ag_buf_append_ch(out, ' ');
    }
    char num[32];
    int len = snprintf(num, sizeof(num), "%*llu", width, (unsigned long long)val);
    if (len > 0) {
        (void)ag_buf_append(out, num, (size_t)len);
    }
}

static void append_counts_row(ag_buf_t *out, const cwc_counts_t *c, uint32_t flags, int width,
                              const char *label) {
    bool first = true;
    if ((flags & CWC_FLAG_LINES) != 0) {
        append_padded_u64(out, c->lines, width, first);
        first = false;
    }
    if ((flags & CWC_FLAG_WORDS) != 0) {
        append_padded_u64(out, c->words, width, first);
        first = false;
    }
    if ((flags & CWC_FLAG_CHARS) != 0) {
        append_padded_u64(out, c->chars, width, first);
        first = false;
    }
    if ((flags & CWC_FLAG_BYTES) != 0) {
        append_padded_u64(out, c->bytes, width, first);
        first = false;
    }
    if ((flags & CWC_FLAG_MAX_LINE) != 0) {
        append_padded_u64(out, c->max_line_len, width, first);
    }
    if (label != nullptr) {
        (void)ag_buf_append_ch(out, ' ');
        (void)ag_buf_append_str(out, label);
    }
    (void)ag_buf_append_ch(out, '\n');
}

static void write_err_msg(int err_fd, const char *msg) {
    (void)ag_write_all_fd(err_fd, msg, strlen(msg));
}

// RFC 8259 JSON string escaping that is safe for arbitrary raw/non-UTF-8 byte paths.
static void append_json_str_safe(ag_buf_t *out, const char *s, size_t len) {
    static const char k_hex[] = "0123456789abcdef";
    (void)ag_buf_append_ch(out, '"');
    size_t i = 0;
    while (i < len) {
        unsigned char c = (unsigned char)s[i];
        if (c < 0x80u) {
            if (c == '"') {
                (void)ag_buf_append(out, "\\\"", 2u);
            } else if (c == '\\') {
                (void)ag_buf_append(out, "\\\\", 2u);
            } else if (c == '\b') {
                (void)ag_buf_append(out, "\\b", 2u);
            } else if (c == '\f') {
                (void)ag_buf_append(out, "\\f", 2u);
            } else if (c == '\n') {
                (void)ag_buf_append(out, "\\n", 2u);
            } else if (c == '\r') {
                (void)ag_buf_append(out, "\\r", 2u);
            } else if (c == '\t') {
                (void)ag_buf_append(out, "\\t", 2u);
            } else if (c < 0x20u || c == 0x7fu) {
                char esc[6] = {'\\', 'u', '0', '0', k_hex[c >> 4], k_hex[c & 0xfu]};
                (void)ag_buf_append(out, esc, 6u);
            } else {
                (void)ag_buf_append_ch(out, (char)c);
            }
            i++;
            continue;
        }

        // Validate UTF-8 sequence; replace invalid byte with \ufffd so output is valid UTF-8 JSON.
        size_t seq_len = 0;
        if (c >= 0xC2u && c <= 0xDFu && i + 1u < len) {
            unsigned char b1 = (unsigned char)s[i + 1u];
            if ((b1 & 0xC0u) == 0x80u) {
                seq_len = 2u;
            }
        } else if (c >= 0xE0u && c <= 0xEFu && i + 2u < len) {
            unsigned char b1 = (unsigned char)s[i + 1u];
            unsigned char b2 = (unsigned char)s[i + 2u];
            bool b1_ok = (c == 0xE0u) ? (b1 >= 0xA0u && b1 <= 0xBFu)
                         : (c == 0xEDu) ? (b1 >= 0x80u && b1 <= 0x9Fu)
                                        : ((b1 & 0xC0u) == 0x80u);
            if (b1_ok && (b2 & 0xC0u) == 0x80u) {
                seq_len = 3u;
            }
        } else if (c >= 0xF0u && c <= 0xF4u && i + 3u < len) {
            unsigned char b1 = (unsigned char)s[i + 1u];
            unsigned char b2 = (unsigned char)s[i + 2u];
            unsigned char b3 = (unsigned char)s[i + 3u];
            bool b1_ok = (c == 0xF0u) ? (b1 >= 0x90u && b1 <= 0xBFu)
                         : (c == 0xF4u) ? (b1 >= 0x80u && b1 <= 0x8Fu)
                                        : ((b1 & 0xC0u) == 0x80u);
            if (b1_ok && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
                seq_len = 4u;
            }
        }

        if (seq_len > 0u) {
            (void)ag_buf_append(out, s + i, seq_len);
            i += seq_len;
        } else {
            (void)ag_buf_append(out, "\\ufffd", 6u);
            i++;
        }
    }
    (void)ag_buf_append_ch(out, '"');
}

static void append_json_metric_fields(ag_buf_t *out, const cwc_counts_t *c, uint32_t flags,
                                      bool *first) {
    if ((flags & CWC_FLAG_LINES) != 0u) {
        if (!*first) (void)ag_buf_append_ch(out, ',');
        *first = false;
        (void)ag_buf_append_str(out, "\"lines\":");
        (void)ag_buf_append_u64(out, c->lines);
    }
    if ((flags & CWC_FLAG_WORDS) != 0u) {
        if (!*first) (void)ag_buf_append_ch(out, ',');
        *first = false;
        (void)ag_buf_append_str(out, "\"words\":");
        (void)ag_buf_append_u64(out, c->words);
    }
    if ((flags & CWC_FLAG_CHARS) != 0u) {
        if (!*first) (void)ag_buf_append_ch(out, ',');
        *first = false;
        (void)ag_buf_append_str(out, "\"chars\":");
        (void)ag_buf_append_u64(out, c->chars);
    }
    if ((flags & CWC_FLAG_BYTES) != 0u) {
        if (!*first) (void)ag_buf_append_ch(out, ',');
        *first = false;
        (void)ag_buf_append_str(out, "\"bytes\":");
        (void)ag_buf_append_u64(out, c->bytes);
    }
    if ((flags & CWC_FLAG_MAX_LINE) != 0u) {
        if (!*first) (void)ag_buf_append_ch(out, ',');
        *first = false;
        (void)ag_buf_append_str(out, "\"max_line_length\":");
        (void)ag_buf_append_u64(out, c->max_line_len);
    }
}

static void append_json_file_obj(ag_buf_t *out, const cwc_counts_t *c, uint32_t flags,
                                 const char *path) {
    (void)ag_buf_append_str(out, "{\"path\":");
    if (path == nullptr) {
        (void)ag_buf_append_str(out, "null");
    } else {
        append_json_str_safe(out, path, strlen(path));
    }
    bool first = false;
    append_json_metric_fields(out, c, flags, &first);
    (void)ag_buf_append_ch(out, '}');
}

static void append_json_total_obj(ag_buf_t *out, const cwc_counts_t *c, uint32_t flags) {
    (void)ag_buf_append_ch(out, '{');
    bool first = true;
    append_json_metric_fields(out, c, flags, &first);
    (void)ag_buf_append_ch(out, '}');
}

// Parse NUL-terminated filenames from --files0-from=F into an allocated array.
static int load_files0_list(const char *src, ag_buf_t *storage, const char ***out_paths,
                            size_t *out_count, int err_fd) {
    ag_buf_init(storage);
    bool ok = false;
    if (strcmp(src, "-") == 0) {
        ok = ag_read_all_fd(STDIN_FILENO, storage);
    } else {
        ok = ag_read_file(src, storage);
    }
    if (!ok) {
        char ebuf[512];
        snprintf(ebuf, sizeof(ebuf), "cwc: cannot open '%s' for reading: %s\n", src,
                 strerror(errno));
        write_err_msg(err_fd, ebuf);
        ag_buf_destroy(storage);
        return -1;
    }

    size_t cap = 64u;
    size_t count = 0;
    const char **list = (const char **)malloc(cap * sizeof(const char *));
    if (list == nullptr) {
        ag_buf_destroy(storage);
        return -1;
    }

    size_t pos = 0;
    while (pos < storage->len) {
        const char *start = storage->data + pos;
        const char *nul = (const char *)memchr(start, '\0', storage->len - pos);
        size_t next_pos;
        if (nul != nullptr) {
            next_pos = (size_t)(nul - storage->data) + 1u;
        } else {
            // Trailing non-NUL-terminated entry (storage->data is NUL-terminated by ag_read_*)
            next_pos = storage->len;
        }
        if (count == cap) {
            size_t ncap = 0;
            size_t nbytes = 0;
            if (ckd_mul(&ncap, cap, 2u) || ckd_mul(&nbytes, ncap, sizeof(const char *))) {
                free(list);
                ag_buf_destroy(storage);
                return -1;
            }
            const char **nlist = (const char **)realloc(list, nbytes);
            if (nlist == nullptr) {
                free(list);
                ag_buf_destroy(storage);
                return -1;
            }
            list = nlist;
            cap = ncap;
        }
        list[count++] = start;
        pos = next_pos;
    }

    *out_paths = list;
    *out_count = count;
    return 0;
}

int cwc_run(const cwc_cfg_t *cfg, const char *const *paths, size_t path_count, int out_fd,
            int err_fd) {
    uint32_t flags = ((cfg->flags & CWC_FLAG_METRICS) == 0u) ? CWC_FLAG_DEFAULT : cfg->flags;
    if (cfg->c_locale) {
        flags |= CWC_FLAG_C_LOCALE;
    }
    uint32_t threads = (cfg->threads == 0u) ? cwc_detect_threads() : cfg->threads;
    if (threads < 1u) {
        threads = 1u;
    }

    ag_buf_t files0_storage;
    ag_buf_init(&files0_storage);
    const char **files0_list = nullptr;
    bool using_files0 = (cfg->files0_from != nullptr);

    if (using_files0) {
        if (path_count > 0) {
            char ebuf[512];
            snprintf(ebuf, sizeof(ebuf),
                     "cwc: extra operand '%s'\n"
                     "file operands cannot be combined with --files0-from\n",
                     paths[0]);
            write_err_msg(err_fd, ebuf);
            return 2;
        }
        size_t f0_count = 0;
        if (load_files0_list(cfg->files0_from, &files0_storage, &files0_list, &f0_count, err_fd) !=
            0) {
            return 1;
        }
        paths = (const char *const *)files0_list;
        path_count = f0_count;
    }

    int exit_rc = 0;
    ag_buf_t out_buf;
    ag_buf_init(&out_buf);

    // Case 1: No file operands (and not --files0-from) -> read stdin
    if (path_count == 0 && !using_files0) {
        cwc_counts_t c;
        bool is_reg = false;
        int err_no = 0;
        if (cwc_count_fd(STDIN_FILENO, flags, threads, &c, &is_reg, &err_no) != 0) {
            char ebuf[256];
            snprintf(ebuf, sizeof(ebuf), "cwc: standard input: %s\n", strerror(err_no));
            write_err_msg(err_fd, ebuf);
            exit_rc = 1;
        } else {
            if (cfg->json_output) {
                if (cfg->total_mode == CWC_TOTAL_ONLY) {
                    (void)ag_buf_append_str(&out_buf, "{\"total\":");
                    append_json_total_obj(&out_buf, &c, flags);
                    (void)ag_buf_append_str(&out_buf, "}\n");
                } else {
                    (void)ag_buf_append_str(&out_buf, "{\"files\":[");
                    append_json_file_obj(&out_buf, &c, flags, nullptr);
                    (void)ag_buf_append_ch(&out_buf, ']');
                    if (cfg->total_mode == CWC_TOTAL_ALWAYS) {
                        (void)ag_buf_append_str(&out_buf, ",\"total\":");
                        append_json_total_obj(&out_buf, &c, flags);
                    }
                    (void)ag_buf_append_str(&out_buf, "}\n");
                }
            } else {
                uint32_t nf = count_selected_fields(flags);
                int width = 1;
                if (cfg->total_mode != CWC_TOTAL_ONLY && nf > 1u) {
                    width = 7;
                }
                if (cfg->total_mode != CWC_TOTAL_ONLY) {
                    append_counts_row(&out_buf, &c, flags, width, nullptr);
                }
                if (cfg->total_mode == CWC_TOTAL_ALWAYS) {
                    append_counts_row(&out_buf, &c, flags, width, "total");
                } else if (cfg->total_mode == CWC_TOTAL_ONLY) {
                    append_counts_row(&out_buf, &c, flags, 1, nullptr);
                }
            }
            if (!ag_write_all_fd(out_fd, out_buf.data, out_buf.len)) {
                exit_rc = 1;
            }
        }
        ag_buf_destroy(&out_buf);
        return exit_rc;
    }

    // Case 2: Empty --files0-from list
    if (path_count == 0 && using_files0) {
        cwc_counts_t zero = {0, 0, 0, 0, 0};
        if (cfg->json_output) {
            if (cfg->total_mode == CWC_TOTAL_ONLY) {
                (void)ag_buf_append_str(&out_buf, "{\"total\":");
                append_json_total_obj(&out_buf, &zero, flags);
                (void)ag_buf_append_str(&out_buf, "}\n");
            } else {
                (void)ag_buf_append_str(&out_buf, "{\"files\":[]");
                if (cfg->total_mode == CWC_TOTAL_ALWAYS) {
                    (void)ag_buf_append_str(&out_buf, ",\"total\":");
                    append_json_total_obj(&out_buf, &zero, flags);
                }
                (void)ag_buf_append_str(&out_buf, "}\n");
            }
        } else {
            if (cfg->total_mode == CWC_TOTAL_ALWAYS) {
                append_counts_row(&out_buf, &zero, flags, 1, "total");
            } else if (cfg->total_mode == CWC_TOTAL_ONLY) {
                append_counts_row(&out_buf, &zero, flags, 1, nullptr);
            }
        }
        if (out_buf.len > 0 && !ag_write_all_fd(out_fd, out_buf.data, out_buf.len)) {
            exit_rc = 1;
        }
        ag_buf_destroy(&out_buf);
        free(files0_list);
        ag_buf_destroy(&files0_storage);
        return exit_rc;
    }

    // Case 3: One or more file operands
    void *slots_raw = nullptr;
    size_t slots_bytes = 0;
    if (ckd_mul(&slots_bytes, path_count, sizeof(cwc_file_slot_t)) ||
        posix_memalign(&slots_raw, AG_CACHE_LINE, slots_bytes) != 0 || slots_raw == nullptr) {
        write_err_msg(err_fd, "cwc: out of memory\n");
        free(files0_list);
        ag_buf_destroy(&files0_storage);
        return 1;
    }
    memset(slots_raw, 0, slots_bytes);
    cwc_file_slot_t *slots = (cwc_file_slot_t *)slots_raw;

    bool has_stdin = false;
    for (size_t i = 0; i < path_count; ++i) {
        slots[i].path = paths[i];
        if (paths[i] == nullptr || paths[i][0] == '\0') {
            slots[i].is_empty_name = true;
        } else if (strcmp(paths[i], "-") == 0) {
            has_stdin = true;
        }
    }

    if (path_count == 1u) {
        if (slots[0].is_empty_name) {
            slots[0].status = -1;
        } else if (has_stdin) {
            slots[0].status = cwc_count_fd(STDIN_FILENO, flags, threads, &slots[0].counts,
                                           &slots[0].is_regular, &slots[0].err_no);
        } else {
            slots[0].status = cwc_count_file(slots[0].path, flags, threads, &slots[0].counts,
                                             &slots[0].is_regular, &slots[0].is_dir,
                                             &slots[0].err_no);
        }
    } else if (has_stdin || threads <= 1u) {
        // Sequential across files (still uses intra-file threads for each large file)
        for (size_t i = 0; i < path_count; ++i) {
            if (slots[i].is_empty_name) {
                slots[i].status = -1;
            } else if (strcmp(slots[i].path, "-") == 0) {
                slots[i].status = cwc_count_fd(STDIN_FILENO, flags, threads, &slots[i].counts,
                                               &slots[i].is_regular, &slots[i].err_no);
            } else {
                slots[i].status = cwc_count_file(slots[i].path, flags, threads, &slots[i].counts,
                                                 &slots[i].is_regular, &slots[i].is_dir,
                                                 &slots[i].err_no);
            }
        }
    } else {
        // Parallel multi-file work queue preserving input order
        uint32_t n_workers = (path_count < (size_t)threads) ? (uint32_t)path_count : threads;
        if (n_workers > 64u) {
            n_workers = 64u;
        }
        uint32_t per_file = (threads > n_workers) ? (threads / n_workers) : 1u;

        cwc_pool_t pool = {
            .slots = slots,
            .count = path_count,
            .flags = flags,
            .per_file_threads = per_file,
        };
        atomic_init(&pool.next_idx, 0u);

        pthread_t tids[64];
        bool has_tid[64];
        pthread_attr_t attr;
        bool have_attr = init_worker_attr(&attr);
        const pthread_attr_t *attr_ptr = have_attr ? &attr : nullptr;
        for (uint32_t w = 1u; w < n_workers; ++w) {
            has_tid[w] = (pthread_create(&tids[w], attr_ptr, file_worker_main, &pool) == 0);
        }
        (void)file_worker_main(&pool);
        for (uint32_t w = 1u; w < n_workers; ++w) {
            if (has_tid[w]) {
                (void)pthread_join(tids[w], nullptr);
            }
        }
        if (have_attr) {
            (void)pthread_attr_destroy(&attr);
        }
    }

    // Aggregate totals & compute output column width
    cwc_counts_t total = {0, 0, 0, 0, 0};
    bool any_non_regular = false;
    uint64_t max_printed = 0;

    for (size_t i = 0; i < path_count; ++i) {
        if (slots[i].status != 0 && !slots[i].is_dir) {
            exit_rc = 1;
            continue;
        }
        if (slots[i].is_dir) {
            exit_rc = 1;
            any_non_regular = true;
        } else if (!slots[i].is_regular) {
            any_non_regular = true;
        }
        total.lines += slots[i].counts.lines;
        total.words += slots[i].counts.words;
        total.bytes += slots[i].counts.bytes;
        total.chars += slots[i].counts.chars;
        if (slots[i].counts.max_line_len > total.max_line_len) {
            total.max_line_len = slots[i].counts.max_line_len;
        }
    }

    if (total.lines > max_printed) max_printed = total.lines;
    if (total.words > max_printed) max_printed = total.words;
    if (total.chars > max_printed) max_printed = total.chars;
    if (total.bytes > max_printed) max_printed = total.bytes;
    if (total.max_line_len > max_printed) max_printed = total.max_line_len;

    bool files0_from_stdin = (using_files0 && strcmp(cfg->files0_from, "-") == 0);
    uint32_t nf = count_selected_fields(flags);
    int width = 1;
    if (cfg->total_mode == CWC_TOTAL_ONLY || files0_from_stdin) {
        width = 1;
    } else if (nf == 1u && path_count <= 1u) {
        width = 1;
    } else if (any_non_regular) {
        int digits = count_digits_u64(max_printed);
        width = (digits > 7) ? digits : 7;
    } else {
        width = count_digits_u64(max_printed);
    }

    bool show_total = false;
    switch (cfg->total_mode) {
    case CWC_TOTAL_AUTO:
        show_total = (path_count > 1u);
        break;
    case CWC_TOTAL_ALWAYS:
        show_total = true;
        break;
    case CWC_TOTAL_ONLY:
        show_total = true;
        break;
    case CWC_TOTAL_NEVER:
        show_total = false;
        break;
    }

    if (cfg->json_output && cfg->total_mode != CWC_TOTAL_ONLY) {
        (void)ag_buf_append_str(&out_buf, "{\"files\":[");
    }

    // Emit errors and rows in exact input order
    bool json_first_file = true;
    for (size_t i = 0; i < path_count; ++i) {
        if (slots[i].is_empty_name) {
            char ebuf[512];
            if (using_files0) {
                snprintf(ebuf, sizeof(ebuf), "cwc: %s:%zu: invalid zero-length file name\n",
                         cfg->files0_from, i + 1u);
            } else {
                snprintf(ebuf, sizeof(ebuf), "cwc: '': No such file or directory\n");
            }
            write_err_msg(err_fd, ebuf);
            exit_rc = 1;
            continue;
        }
        if (slots[i].status != 0) {
            char ebuf[512];
            snprintf(ebuf, sizeof(ebuf), "cwc: %s: %s\n", slots[i].path,
                     strerror(slots[i].err_no));
            write_err_msg(err_fd, ebuf);
            exit_rc = 1;
            if (!slots[i].is_dir) {
                continue;
            }
            // GNU wc prints 0 counts for directories after the diagnostic
        }
        if (cfg->total_mode != CWC_TOTAL_ONLY) {
            if (cfg->json_output) {
                if (!json_first_file) {
                    (void)ag_buf_append_ch(&out_buf, ',');
                }
                json_first_file = false;
                append_json_file_obj(&out_buf, &slots[i].counts, flags, slots[i].path);
            } else {
                append_counts_row(&out_buf, &slots[i].counts, flags, width, slots[i].path);
            }
        }
    }

    if (cfg->json_output) {
        if (cfg->total_mode == CWC_TOTAL_ONLY) {
            (void)ag_buf_append_str(&out_buf, "{\"total\":");
            append_json_total_obj(&out_buf, &total, flags);
            (void)ag_buf_append_str(&out_buf, "}\n");
        } else {
            (void)ag_buf_append_ch(&out_buf, ']');
            if (show_total) {
                (void)ag_buf_append_str(&out_buf, ",\"total\":");
                append_json_total_obj(&out_buf, &total, flags);
            }
            (void)ag_buf_append_str(&out_buf, "}\n");
        }
    } else if (show_total) {
        const char *label = (cfg->total_mode == CWC_TOTAL_ONLY) ? nullptr : "total";
        append_counts_row(&out_buf, &total, flags, width, label);
    }

    if (out_buf.len > 0 && !ag_write_all_fd(out_fd, out_buf.data, out_buf.len)) {
        exit_rc = 1;
    }

    ag_buf_destroy(&out_buf);
    free(slots);
    free(files0_list);
    ag_buf_destroy(&files0_storage);
    return exit_rc;
}
