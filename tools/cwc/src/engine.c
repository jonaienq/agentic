#include "cwc.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static constexpr size_t CWC_READ_BUF_SIZE = 256u * 1024u;
static constexpr size_t CWC_MT_THRESHOLD = 4u * 1024u * 1024u;
static constexpr size_t CWC_MIN_CHUNK_SIZE = 2u * 1024u * 1024u;
static constexpr size_t CWC_L2_BLOCK_SIZE = 256u * 1024u;
static constexpr uint32_t CWC_MAX_AUTO_THREADS = 16u;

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

// Scan a contiguous memory slice, using L2 cache blocking when both -L and
// another scan metric are requested simultaneously.
static void scan_slice_into_chunk(const uint8_t *buf, size_t len, uint32_t flags,
                                  cwc_chunk_res_t *out) {
    bool dual_pass =
        ((flags & CWC_FLAG_MAX_LINE) != 0) &&
        ((flags & (CWC_FLAG_LINES | CWC_FLAG_WORDS | CWC_FLAG_CHARS)) != 0);

    if (!dual_pass || len <= CWC_L2_BLOCK_SIZE) {
        cwc_scan_chunk(buf, len, flags, out);
        return;
    }

    // Dual-pass L2-blocked fold within this chunk, then reconstruct chunk metadata
    cwc_fold_t fold;
    cwc_fold_init(&fold);

    bool have_prefix_meta = false;
    bool prefix_has_tab = false;
    uint64_t prefix_before_tab = 0;
    uint64_t prefix_after_tab = 0;
    bool chunk_has_reset = false;
    uint64_t inner_max = 0;
    uint64_t cur_col = 0;

    size_t off = 0;
    while (off < len) {
        size_t take = len - off;
        if (take > CWC_L2_BLOCK_SIZE) {
            take = CWC_L2_BLOCK_SIZE;
            // Avoid splitting a UTF-8 sequence across L2 sub-blocks
            size_t back = utf8_trailing_incomplete(buf + off, take);
            if (back > 0 && back < take) {
                take -= back;
            }
        }
        cwc_chunk_res_t sub;
        cwc_scan_chunk(buf + off, take, flags, &sub);

        // Merge lines/words/chars/bytes into fold (without -L; handle -L chunk monoid below)
        cwc_fold_merge(&fold, &sub, flags & ~CWC_FLAG_MAX_LINE);

        // Associative merge of sub's -L chunk monoid into outer chunk monoid
        if (!chunk_has_reset) {
            if (!sub.prefix_has_tab) {
                cur_col += sub.prefix_before_tab;
            } else if (!prefix_has_tab) {
                prefix_has_tab = true;
                prefix_before_tab = cur_col + sub.prefix_before_tab;
                cur_col = sub.prefix_after_tab;
            } else {
                cur_col = ((cur_col + sub.prefix_before_tab) & ~7ULL) + 8ULL + sub.prefix_after_tab;
            }
            if (sub.has_reset) {
                chunk_has_reset = true;
                have_prefix_meta = true;
                if (prefix_has_tab) {
                    prefix_after_tab = cur_col;
                } else {
                    prefix_before_tab = cur_col;
                }
                if (sub.inner_max > inner_max) {
                    inner_max = sub.inner_max;
                }
                cur_col = sub.suffix_len;
            }
        } else {
            uint64_t joined;
            if (!sub.prefix_has_tab) {
                joined = cur_col + sub.prefix_before_tab;
            } else {
                joined = ((cur_col + sub.prefix_before_tab) & ~7ULL) + 8ULL + sub.prefix_after_tab;
            }
            if (sub.has_reset) {
                if (joined > inner_max) {
                    inner_max = joined;
                }
                if (sub.inner_max > inner_max) {
                    inner_max = sub.inner_max;
                }
                cur_col = sub.suffix_len;
            } else {
                cur_col = joined;
            }
        }

        off += take;
    }

    memset(out, 0, sizeof(*out));
    out->bytes = fold.counts.bytes;
    out->lines = fold.counts.lines;
    out->words = fold.counts.words;
    out->chars = fold.counts.chars;
    out->first_is_ws = (buf[0] == ' ' || (buf[0] >= 9u && buf[0] <= 13u));
    out->last_is_ws = (buf[len - 1u] == ' ' || (buf[len - 1u] >= 9u && buf[len - 1u] <= 13u));
    out->has_reset = chunk_has_reset;
    out->prefix_has_tab = prefix_has_tab;
    if (!have_prefix_meta) {
        if (prefix_has_tab) {
            out->prefix_before_tab = prefix_before_tab;
            out->prefix_after_tab = cur_col;
        } else {
            out->prefix_before_tab = cur_col;
            out->prefix_after_tab = 0;
        }
        out->suffix_len = 0;
    } else {
        out->prefix_before_tab = prefix_before_tab;
        out->prefix_after_tab = prefix_after_tab;
        out->suffix_len = cur_col;
    }
    out->inner_max = inner_max;
}

// ---------------------------------------------------------------------------
// Parallel intra-file chunk worker for mmap'd large files
// ---------------------------------------------------------------------------

typedef struct {
    alignas(AG_CACHE_LINE) const uint8_t *base;
    size_t len;
    uint32_t flags;
    cwc_chunk_res_t res;
} cwc_chunk_task_t;

static void *chunk_worker_main(void *arg) {
    cwc_chunk_task_t *task = (cwc_chunk_task_t *)arg;
    scan_slice_into_chunk(task->base, task->len, task->flags, &task->res);
    return nullptr;
}

static void scan_mmap_parallel(const uint8_t *base, size_t size, uint32_t flags, uint32_t threads,
                               cwc_counts_t *out) {
    uint32_t max_chunks = (uint32_t)(size / CWC_MIN_CHUNK_SIZE);
    if (max_chunks < 1u) {
        max_chunks = 1u;
    }
    uint32_t n_chunks = (threads < max_chunks) ? threads : max_chunks;
    if (n_chunks <= 1u) {
        cwc_chunk_res_t res;
        scan_slice_into_chunk(base, size, flags, &res);
        cwc_fold_t fold;
        cwc_fold_init(&fold);
        cwc_fold_merge(&fold, &res, flags);
        *out = cwc_fold_finish(&fold);
        return;
    }
    if (n_chunks > 64u) {
        n_chunks = 64u;
    }

    size_t offsets[65];
    const size_t page_mask = (size_t)AG_PAGE_SIZE - 1u;
    offsets[0] = 0;
    offsets[n_chunks] = size;

    for (uint32_t k = 1u; k < n_chunks; ++k) {
        size_t target = (size / (size_t)n_chunks) * (size_t)k;
        target = (target + page_mask) & ~page_mask;
        if (target > size) {
            target = size;
        }
        // For -L, never split in the middle of a multi-byte UTF-8 sequence (max 3 cont bytes)
        if ((flags & CWC_FLAG_MAX_LINE) != 0) {
            int lim = 3;
            while (lim-- > 0 && target < size && (base[target] & 0xC0u) == 0x80u) {
                target++;
            }
        }
        if (target < offsets[k - 1u]) {
            target = offsets[k - 1u];
        }
        offsets[k] = target;
    }

    cwc_chunk_task_t tasks[64];
    pthread_t tids[64];
    uint32_t spawned = 0;

    for (uint32_t k = 0; k < n_chunks; ++k) {
        tasks[k].base = base + offsets[k];
        tasks[k].len = offsets[k + 1u] - offsets[k];
        tasks[k].flags = flags;
    }

    // Spawn n_chunks - 1 worker threads; run chunk 0 on the calling thread
    for (uint32_t k = 1u; k < n_chunks; ++k) {
        if (pthread_create(&tids[k], nullptr, chunk_worker_main, &tasks[k]) == 0) {
            spawned++;
        } else {
            // Fallback: run inline if thread creation fails
            tids[k] = (pthread_t)0;
            scan_slice_into_chunk(tasks[k].base, tasks[k].len, flags, &tasks[k].res);
        }
    }
    (void)spawned;

    // Run chunk 0 on current thread
    scan_slice_into_chunk(tasks[0].base, tasks[0].len, flags, &tasks[0].res);

    for (uint32_t k = 1u; k < n_chunks; ++k) {
        if (tids[k] != (pthread_t)0) {
            (void)pthread_join(tids[k], nullptr);
        }
    }

    cwc_fold_t fold;
    cwc_fold_init(&fold);
    for (uint32_t k = 0; k < n_chunks; ++k) {
        cwc_fold_merge(&fold, &tasks[k].res, flags);
    }
    *out = cwc_fold_finish(&fold);
}

// ---------------------------------------------------------------------------
// Streaming read() fallback (stdin, pipes, non-mmapable or small files)
// ---------------------------------------------------------------------------

static int scan_fd_streaming(int fd, uint32_t flags, cwc_counts_t *out, int *out_errno) {
    uint8_t *buf = (uint8_t *)malloc(CWC_READ_BUF_SIZE + 8u);
    if (AG_UNLIKELY(buf == nullptr)) {
        *out_errno = ENOMEM;
        return -1;
    }

    cwc_fold_t fold;
    cwc_fold_init(&fold);

    bool need_utf8_carry = (flags & CWC_FLAG_MAX_LINE) != 0;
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

        if (process_len > 0) {
            cwc_chunk_res_t chunk;
            cwc_scan_chunk(buf, process_len, flags, &chunk);
            cwc_fold_merge(&fold, &chunk, flags);
        }

        if (next_carry > 0) {
            memmove(buf, buf + process_len, next_carry);
        }
        carry = next_carry;
    }

    if (carry > 0) {
        cwc_chunk_res_t chunk;
        cwc_scan_chunk(buf, carry, flags, &chunk);
        cwc_fold_merge(&fold, &chunk, flags);
    }

    free(buf);
    *out = cwc_fold_finish(&fold);
    return 0;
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
                // O(1) fast path for -c only on regular files (0 bytes read!)
                if (flags == CWC_FLAG_BYTES) {
                    out->bytes = (uint64_t)rem;
                    return 0;
                }
                // For large regular files at offset 0 with multiple threads, use mmap + parallel chunks
                if (cur_off == 0 && rem >= CWC_MT_THRESHOLD && threads > 1u) {
                    void *mapped = mmap(nullptr, rem, PROT_READ, MAP_PRIVATE, fd, 0);
                    if (mapped != MAP_FAILED) {
#if defined(MADV_SEQUENTIAL)
                        (void)madvise(mapped, rem, MADV_SEQUENTIAL);
#endif
                        scan_mmap_parallel((const uint8_t *)mapped, rem, flags, threads, out);
                        (void)munmap(mapped, rem);
                        return 0;
                    }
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
                // O(1) fast path for -c only on regular files
                if (flags == CWC_FLAG_BYTES) {
                    out->bytes = (uint64_t)sz;
                    close(fd);
                    return 0;
                }
                if (sz >= CWC_MT_THRESHOLD && threads > 1u) {
                    void *mapped = mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
                    if (mapped != MAP_FAILED) {
#if defined(MADV_SEQUENTIAL)
                        (void)madvise(mapped, sz, MADV_SEQUENTIAL);
#endif
                        scan_mmap_parallel((const uint8_t *)mapped, sz, flags, threads, out);
                        (void)munmap(mapped, sz);
                        close(fd);
                        return 0;
                    }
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
            if (ckd_mul(&ncap, cap, 2u)) {
                free(list);
                ag_buf_destroy(storage);
                return -1;
            }
            const char **nlist = (const char **)realloc(list, ncap * sizeof(const char *));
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
    uint32_t flags = (cfg->flags == 0u) ? CWC_FLAG_DEFAULT : cfg->flags;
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
        if (cfg->total_mode == CWC_TOTAL_ALWAYS) {
            append_counts_row(&out_buf, &zero, flags, 1, "total");
        } else if (cfg->total_mode == CWC_TOTAL_ONLY) {
            append_counts_row(&out_buf, &zero, flags, 1, nullptr);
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
        for (uint32_t w = 1u; w < n_workers; ++w) {
            if (pthread_create(&tids[w], nullptr, file_worker_main, &pool) != 0) {
                tids[w] = (pthread_t)0;
            }
        }
        (void)file_worker_main(&pool);
        for (uint32_t w = 1u; w < n_workers; ++w) {
            if (tids[w] != (pthread_t)0) {
                (void)pthread_join(tids[w], nullptr);
            }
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
        }
        if (!slots[i].is_regular && !slots[i].is_dir) {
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

    uint32_t nf = count_selected_fields(flags);
    int width = 1;
    if (cfg->total_mode == CWC_TOTAL_ONLY) {
        width = 1;
    } else if (nf == 1u && path_count <= 1u) {
        width = 1;
    } else if (any_non_regular) {
        width = 7;
    } else {
        width = count_digits_u64(max_printed);
    }

    // Emit errors and rows in exact input order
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
            append_counts_row(&out_buf, &slots[i].counts, flags, width, slots[i].path);
        }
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

    if (show_total) {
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
