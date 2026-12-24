#include "csort.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>

#define CSORT_READ_BUF_SIZE (64u * 1024u)
#define CSORT_MAX_MERGE_WAY 64u

// ---- Batched 256 KiB Output Writer ----
typedef struct {
    int fd;
    char *buf;
    size_t used;
    size_t cap;
    bool err;
} out_writer_t;

static bool out_writer_init(out_writer_t *w, int fd) {
    w->fd = fd;
    w->buf = (char *)malloc(CSORT_OUT_BUF_SIZE);
    w->used = 0;
    w->cap = (w->buf != nullptr) ? CSORT_OUT_BUF_SIZE : 0u;
    w->err = (w->buf == nullptr);
    return !w->err;
}

static bool out_writer_flush(out_writer_t *w) {
    if (w->err) return false;
    if (w->used > 0u) {
        if (!ag_write_all_fd(w->fd, w->buf, w->used)) {
            w->err = true;
            return false;
        }
        w->used = 0;
    }
    return true;
}

static bool out_writer_line(out_writer_t *w, const char *line, size_t len, unsigned char delim) {
    if (AG_UNLIKELY(w->err)) return false;
    size_t need = len + 1u;
    if (AG_LIKELY(w->used + need <= w->cap)) {
        if (len > 0u) {
            memcpy(w->buf + w->used, line, len);
        }
        w->buf[w->used + len] = (char)delim;
        w->used += need;
        return true;
    }
    if (!out_writer_flush(w)) return false;
    if (need <= w->cap) {
        if (len > 0u) {
            memcpy(w->buf, line, len);
        }
        w->buf[len] = (char)delim;
        w->used = need;
        return true;
    }
    if (len > 0u && !ag_write_all_fd(w->fd, line, len)) {
        w->err = true;
        return false;
    }
    char d = (char)delim;
    if (!ag_write_all_fd(w->fd, &d, 1u)) {
        w->err = true;
        return false;
    }
    return true;
}

static void out_writer_destroy(out_writer_t *w) {
    free(w->buf);
    w->buf = nullptr;
    w->used = 0;
    w->cap = 0;
}

// ---- Temp Directory & Unlinked Run File Helper ----
static const char *resolve_tmp_dir(const csort_cfg_t *cfg) {
    if (cfg->tmp_dir != nullptr && cfg->tmp_dir[0] != '\0') {
        return cfg->tmp_dir;
    }
    const char *env = getenv("TMPDIR");
    if (env != nullptr && env[0] != '\0') {
        return env;
    }
    return "/tmp";
}

static int create_unlinked_tmp_fd(const csort_cfg_t *cfg) {
    const char *dir = resolve_tmp_dir(cfg);
    size_t dlen = strlen(dir);
    while (dlen > 1u && dir[dlen - 1u] == '/') dlen--;
    size_t plen = dlen + sizeof("/csort_run_XXXXXX");
    char *tmpl = (char *)malloc(plen);
    if (tmpl == nullptr) return -1;
    memcpy(tmpl, dir, dlen);
    memcpy(tmpl + dlen, "/csort_run_XXXXXX", sizeof("/csort_run_XXXXXX"));
    int fd = mkstemp(tmpl);
    if (fd >= 0) {
        (void)unlink(tmpl);
    }
    free(tmpl);
    return fd;
}

// ---- Safe Output File Manager (handles output == input cleanly) ----
typedef struct {
    int fd;
    bool owns_fd;
    bool use_rename;
    bool use_copy_back;
    char *tmp_path;
    const char *final_path;
    mode_t orig_mode;
    bool has_orig_mode;
} out_target_t;

static bool path_aliases_any_input(const char *out_path, const char *const *paths,
                                   size_t path_count, struct stat *out_st, bool *out_existed) {
    *out_existed = false;
    if (stat(out_path, out_st) != 0) {
        return false;
    }
    *out_existed = true;
    for (size_t i = 0; i < path_count; ++i) {
        if (strcmp(paths[i], "-") == 0) continue;
        struct stat ist;
        if (stat(paths[i], &ist) == 0 && ist.st_dev == out_st->st_dev &&
            ist.st_ino == out_st->st_ino) {
            return true;
        }
    }
    return false;
}

static bool out_target_open(out_target_t *t, const csort_cfg_t *cfg, const char *const *paths,
                            size_t path_count, int default_fd) {
    memset(t, 0, sizeof(*t));
    t->fd = -1;

    if (cfg->output_path == nullptr) {
        t->fd = default_fd;
        t->owns_fd = false;
        return true;
    }

    t->final_path = cfg->output_path;
    struct stat out_st;
    bool existed = false;
    bool aliases = path_aliases_any_input(cfg->output_path, paths, path_count, &out_st, &existed);
    if (existed && S_ISREG(out_st.st_mode)) {
        t->orig_mode = out_st.st_mode & 07777;
        t->has_orig_mode = true;
    }

    if (!aliases) {
        int fd = open(cfg->output_path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0666);
        if (fd < 0) {
            fprintf(stderr, "csort: cannot open output '%s': %s\n", cfg->output_path,
                    strerror(errno));
            return false;
        }
        t->fd = fd;
        t->owns_fd = true;
        return true;
    }

    // Output aliases an input file: write to a temporary file first
    const char *slash = strrchr(cfg->output_path, '/');
    size_t dlen = (slash != nullptr) ? (size_t)(slash - cfg->output_path) : 0u;
    size_t tlen = (dlen > 0u ? dlen + 1u : 0u) + sizeof(".csort_tmp_XXXXXX");
    char *tmpl = (char *)malloc(tlen);
    if (tmpl != nullptr) {
        if (dlen > 0u) {
            memcpy(tmpl, cfg->output_path, dlen);
            tmpl[dlen] = '/';
            memcpy(tmpl + dlen + 1u, ".csort_tmp_XXXXXX", sizeof(".csort_tmp_XXXXXX"));
        } else {
            memcpy(tmpl, ".csort_tmp_XXXXXX", sizeof(".csort_tmp_XXXXXX"));
        }
        int fd = mkstemp(tmpl);
        if (fd >= 0) {
            if (t->has_orig_mode) {
                (void)fchmod(fd, t->orig_mode);
            }
            t->fd = fd;
            t->owns_fd = true;
            t->use_rename = true;
            t->tmp_path = tmpl;
            return true;
        }
        free(tmpl);
    }

    // Fallback when target directory is not writable: stage in tmp_dir and copy back after unmap
    int fd = create_unlinked_tmp_fd(cfg);
    if (fd < 0) {
        fprintf(stderr, "csort: cannot create temporary output file: %s\n", strerror(errno));
        return false;
    }
    t->fd = fd;
    t->owns_fd = true;
    t->use_copy_back = true;
    return true;
}

static bool out_target_commit(out_target_t *t) {
    if (t->use_rename) {
        int rc = close(t->fd);
        t->fd = -1;
        t->owns_fd = false;
        if (rc != 0) {
            fprintf(stderr, "csort: write error on '%s': %s\n", t->final_path, strerror(errno));
            (void)unlink(t->tmp_path);
            free(t->tmp_path);
            t->tmp_path = nullptr;
            return false;
        }
        if (rename(t->tmp_path, t->final_path) != 0) {
            fprintf(stderr, "csort: cannot replace '%s': %s\n", t->final_path, strerror(errno));
            (void)unlink(t->tmp_path);
            free(t->tmp_path);
            t->tmp_path = nullptr;
            return false;
        }
        free(t->tmp_path);
        t->tmp_path = nullptr;
        return true;
    }

    if (t->use_copy_back) {
        if (lseek(t->fd, 0, SEEK_SET) < 0) {
            fprintf(stderr, "csort: seek error on temporary output: %s\n", strerror(errno));
            close(t->fd);
            t->fd = -1;
            t->owns_fd = false;
            return false;
        }
        int dst = open(t->final_path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC,
                       t->has_orig_mode ? t->orig_mode : 0666);
        if (dst < 0) {
            fprintf(stderr, "csort: cannot open output '%s': %s\n", t->final_path,
                    strerror(errno));
            close(t->fd);
            t->fd = -1;
            t->owns_fd = false;
            return false;
        }
        char buf[65536];
        bool ok = true;
        for (;;) {
            ssize_t n = read(t->fd, buf, sizeof(buf));
            if (n < 0) {
                if (errno == EINTR) continue;
                ok = false;
                break;
            }
            if (n == 0) break;
            if (!ag_write_all_fd(dst, buf, (size_t)n)) {
                ok = false;
                break;
            }
        }
        int crc = close(dst);
        close(t->fd);
        t->fd = -1;
        t->owns_fd = false;
        if (!ok || crc != 0) {
            fprintf(stderr, "csort: error writing '%s': %s\n", t->final_path, strerror(errno));
            return false;
        }
        return true;
    }

    if (t->owns_fd && t->fd >= 0) {
        int rc = close(t->fd);
        t->fd = -1;
        t->owns_fd = false;
        if (rc != 0) {
            fprintf(stderr, "csort: error closing output: %s\n", strerror(errno));
            return false;
        }
    }
    return true;
}

static void out_target_abort(out_target_t *t) {
    if (t->owns_fd && t->fd >= 0) {
        close(t->fd);
        t->fd = -1;
        t->owns_fd = false;
    }
    if (t->tmp_path != nullptr) {
        (void)unlink(t->tmp_path);
        free(t->tmp_path);
        t->tmp_path = nullptr;
    }
}

// ---- Buffered Streaming Line Reader ----
typedef struct {
    int fd;
    bool owns_fd;
    unsigned char delim;
    char *buf;
    size_t cap;
    size_t pos;
    size_t len;
    bool eof;
    bool err;
    ag_buf_t spill;
    const char *cur_line;
    size_t cur_len;
    bool has_line;
    size_t stream_idx;
} line_reader_t;

static bool line_reader_init(line_reader_t *r, int fd, bool owns_fd, unsigned char delim,
                             size_t buf_cap, size_t stream_idx) {
    memset(r, 0, sizeof(*r));
    r->fd = fd;
    r->owns_fd = owns_fd;
    r->delim = delim;
    r->cap = (buf_cap < 4096u) ? 4096u : buf_cap;
    r->buf = (char *)malloc(r->cap);
    if (r->buf == nullptr) {
        r->err = true;
        return false;
    }
    ag_buf_init(&r->spill);
    r->stream_idx = stream_idx;
    return true;
}

static void line_reader_destroy(line_reader_t *r) {
    if (r->owns_fd && r->fd >= 0) {
        close(r->fd);
        r->fd = -1;
    }
    free(r->buf);
    r->buf = nullptr;
    ag_buf_destroy(&r->spill);
}

static bool line_reader_refill(line_reader_t *r) {
    r->pos = 0;
    r->len = 0;
    for (;;) {
        ssize_t n = read(r->fd, r->buf, r->cap);
        if (n < 0) {
            if (errno == EINTR) continue;
            r->err = true;
            return false;
        }
        if (n == 0) {
            r->eof = true;
            return false;
        }
        r->len = (size_t)n;
        return true;
    }
}

static bool line_reader_next(line_reader_t *r) {
    r->has_line = false;
    if (r->err) return false;

    if (r->pos < r->len) {
        const char *hit = (const char *)memchr(r->buf + r->pos, (int)r->delim, r->len - r->pos);
        if (hit != nullptr) {
            r->cur_line = r->buf + r->pos;
            r->cur_len = (size_t)(hit - (r->buf + r->pos));
            r->pos = (size_t)(hit - r->buf) + 1u;
            r->has_line = true;
            return true;
        }
    }

    r->spill.len = 0;
    if (r->pos < r->len) {
        if (!ag_buf_append(&r->spill, r->buf + r->pos, r->len - r->pos)) {
            r->err = true;
            return false;
        }
        r->pos = r->len;
    }

    for (;;) {
        if (r->eof) break;
        if (!line_reader_refill(r)) {
            if (r->err) return false;
            break;
        }
        const char *hit = (const char *)memchr(r->buf, (int)r->delim, r->len);
        if (hit != nullptr) {
            size_t part = (size_t)(hit - r->buf);
            if (r->spill.len == 0u) {
                r->cur_line = r->buf;
                r->cur_len = part;
                r->pos = part + 1u;
                r->has_line = true;
                return true;
            }
            if (part > 0u && !ag_buf_append(&r->spill, r->buf, part)) {
                r->err = true;
                return false;
            }
            r->pos = part + 1u;
            r->cur_line = r->spill.data;
            r->cur_len = r->spill.len;
            r->has_line = true;
            return true;
        }
        if (!ag_buf_append(&r->spill, r->buf, r->len)) {
            r->err = true;
            return false;
        }
        r->pos = r->len;
    }

    if (r->spill.len > 0u) {
        r->cur_line = r->spill.data;
        r->cur_len = r->spill.len;
        r->has_line = true;
        return true;
    }
    return false;
}

// ---- Check Mode (-c / -C) ----
static int run_check_mode(const csort_plan_t *plan, const char *const *paths, size_t path_count) {
    if (path_count > 1u) {
        fprintf(stderr, "csort: extra operand '%s' in check mode\n", paths[1]);
        return 2;
    }

    int fd = STDIN_FILENO;
    bool owns_fd = false;
    const char *label = "-";
    if (path_count == 1u && strcmp(paths[0], "-") != 0) {
        label = paths[0];
        fd = open(label, O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            fprintf(stderr, "csort: cannot open '%s': %s\n", label, strerror(errno));
            return 2;
        }
        owns_fd = true;
    }

    line_reader_t reader;
    if (!line_reader_init(&reader, fd, owns_fd, plan->cfg.delim, CSORT_READ_BUF_SIZE, 0u)) {
        if (owns_fd) close(fd);
        fprintf(stderr, "csort: out of memory\n");
        return 2;
    }

    ag_buf_t prev;
    ag_buf_init(&prev);
    bool have_prev = false;
    size_t line_num = 0;
    int rc = 0;

    while (line_reader_next(&reader)) {
        line_num++;
        if (have_prev) {
            bool disorder = false;
            if (plan->cfg.unique) {
                disorder = csort_cmp_keys(plan, prev.data, prev.len, reader.cur_line,
                                          reader.cur_len) >= 0;
            } else if (plan->cfg.stable) {
                disorder = csort_cmp_keys(plan, prev.data, prev.len, reader.cur_line,
                                          reader.cur_len) > 0;
            } else {
                disorder = csort_cmp_lines(plan, prev.data, prev.len, reader.cur_line,
                                           reader.cur_len) > 0;
            }
            if (disorder) {
                if (!plan->cfg.check_silent) {
                    fprintf(stderr, "csort: %s:%zu: disorder: ", label, line_num);
                    if (reader.cur_len > 0u) {
                        (void)fwrite(reader.cur_line, 1u, reader.cur_len, stderr);
                    }
                    fputc('\n', stderr);
                }
                rc = 1;
                break;
            }
        }
        prev.len = 0;
        if (!ag_buf_reserve(&prev, reader.cur_len)) {
            rc = 2;
            break;
        }
        if (reader.cur_len > 0u) {
            memcpy(prev.data, reader.cur_line, reader.cur_len);
        }
        prev.len = reader.cur_len;
        prev.data[prev.len] = '\0';
        have_prev = true;
    }

    if (reader.err) {
        fprintf(stderr, "csort: read error on '%s': %s\n", label, strerror(errno));
        rc = 2;
    }

    ag_buf_destroy(&prev);
    line_reader_destroy(&reader);
    return rc;
}

// ---- K-Way Streaming Min-Heap Merge ----
static bool stream_lt(const csort_plan_t *plan, const line_reader_t *a, const line_reader_t *b) {
    int c = csort_cmp_lines(plan, a->cur_line, a->cur_len, b->cur_line, b->cur_len);
    if (c != 0) return c < 0;
    return a->stream_idx < b->stream_idx;
}

static void heap_sift_down(line_reader_t **heap, size_t n, size_t root, const csort_plan_t *plan) {
    line_reader_t *v = heap[root];
    for (;;) {
        size_t child = (root << 1) + 1u;
        if (child >= n) break;
        if (child + 1u < n && stream_lt(plan, heap[child + 1u], heap[child])) {
            child++;
        }
        if (!stream_lt(plan, heap[child], v)) break;
        heap[root] = heap[child];
        root = child;
    }
    heap[root] = v;
}

static bool merge_batch_fds(const csort_plan_t *plan, const int *fds, const bool *owns_fds,
                            size_t count, int out_fd, bool apply_unique) {
    if (count == 0u) return true;

    size_t per_stream_buf = (256u * 1024u) / count;
    if (per_stream_buf < 8192u) per_stream_buf = 8192u;
    if (per_stream_buf > CSORT_READ_BUF_SIZE) per_stream_buf = CSORT_READ_BUF_SIZE;

    line_reader_t *readers = (line_reader_t *)calloc(count, sizeof(line_reader_t));
    line_reader_t **heap = (line_reader_t **)malloc(count * sizeof(line_reader_t *));
    out_writer_t writer;
    if (readers == nullptr || heap == nullptr || !out_writer_init(&writer, out_fd)) {
        free(readers);
        free(heap);
        return false;
    }

    bool ok = true;
    size_t hlen = 0;
    for (size_t i = 0; i < count; ++i) {
        if (!line_reader_init(&readers[i], fds[i], owns_fds[i], plan->cfg.delim, per_stream_buf,
                              i)) {
            ok = false;
            // Clean up remaining owned fds we haven't handed to readers yet
            for (size_t j = i; j < count; ++j) {
                if (owns_fds[j] && fds[j] >= 0) close(fds[j]);
            }
            break;
        }
        if (line_reader_next(&readers[i])) {
            heap[hlen++] = &readers[i];
        } else if (readers[i].err) {
            ok = false;
        }
    }

    if (ok && hlen > 0u) {
        // Floyd bottom-up heapify
        for (size_t i = hlen >> 1; i > 0u; --i) {
            heap_sift_down(heap, hlen, i - 1u, plan);
        }

        ag_buf_t last_line;
        ag_buf_init(&last_line);
        bool have_last = false;

        while (hlen > 0u) {
            line_reader_t *top = heap[0];
            bool emit = true;
            if (apply_unique && have_last) {
                if (csort_cmp_keys(plan, last_line.data, last_line.len, top->cur_line,
                                   top->cur_len) == 0) {
                    emit = false;
                }
            }
            if (emit) {
                if (!out_writer_line(&writer, top->cur_line, top->cur_len, plan->cfg.delim)) {
                    ok = false;
                    break;
                }
                if (apply_unique) {
                    last_line.len = 0;
                    if (!ag_buf_reserve(&last_line, top->cur_len)) {
                        ok = false;
                        break;
                    }
                    if (top->cur_len > 0u) {
                        memcpy(last_line.data, top->cur_line, top->cur_len);
                    }
                    last_line.len = top->cur_len;
                    last_line.data[last_line.len] = '\0';
                    have_last = true;
                }
            }

            if (line_reader_next(top)) {
                heap_sift_down(heap, hlen, 0u, plan);
            } else {
                if (top->err) {
                    ok = false;
                    break;
                }
                hlen--;
                if (hlen > 0u) {
                    heap[0] = heap[hlen];
                    heap_sift_down(heap, hlen, 0u, plan);
                }
            }
        }
        ag_buf_destroy(&last_line);
    }

    if (ok && !out_writer_flush(&writer)) {
        ok = false;
    }

    for (size_t i = 0; i < count; ++i) {
        if (readers[i].buf != nullptr || readers[i].owns_fd) {
            line_reader_destroy(&readers[i]);
        }
    }
    out_writer_destroy(&writer);
    free(heap);
    free(readers);
    return ok;
}

// Multi-pass k-way merge supporting arbitrary number of input fds (> CSORT_MAX_MERGE_WAY)
static bool kway_merge_fds(const csort_plan_t *plan, int *fds, bool *owns_fds, size_t count,
                           int out_fd) {
    if (count == 0u) return true;

    int *cur_fds = (int *)malloc(count * sizeof(int));
    bool *cur_owns = (bool *)malloc(count * sizeof(bool));
    if (cur_fds == nullptr || cur_owns == nullptr) {
        free(cur_fds);
        free(cur_owns);
        for (size_t i = 0; i < count; ++i) {
            if (owns_fds[i] && fds[i] >= 0) close(fds[i]);
        }
        return false;
    }
    memcpy(cur_fds, fds, count * sizeof(int));
    memcpy(cur_owns, owns_fds, count * sizeof(bool));
    size_t cur_n = count;

    while (cur_n > CSORT_MAX_MERGE_WAY) {
        size_t next_n = 0;
        for (size_t i = 0; i < cur_n; i += CSORT_MAX_MERGE_WAY) {
            size_t batch = cur_n - i;
            if (batch > CSORT_MAX_MERGE_WAY) batch = CSORT_MAX_MERGE_WAY;
            if (batch == 1u) {
                cur_fds[next_n] = cur_fds[i];
                cur_owns[next_n] = cur_owns[i];
                next_n++;
                continue;
            }
            int tfd = create_unlinked_tmp_fd(&plan->cfg);
            if (tfd < 0) {
                for (size_t j = i; j < cur_n; ++j) {
                    if (cur_owns[j] && cur_fds[j] >= 0) close(cur_fds[j]);
                }
                for (size_t j = 0; j < next_n; ++j) {
                    if (cur_owns[j] && cur_fds[j] >= 0) close(cur_fds[j]);
                }
                free(cur_fds);
                free(cur_owns);
                return false;
            }
            bool ok = merge_batch_fds(plan, cur_fds + i, cur_owns + i, batch, tfd,
                                      plan->cfg.unique);
            if (!ok || lseek(tfd, 0, SEEK_SET) < 0) {
                close(tfd);
                for (size_t j = i + batch; j < cur_n; ++j) {
                    if (cur_owns[j] && cur_fds[j] >= 0) close(cur_fds[j]);
                }
                for (size_t j = 0; j < next_n; ++j) {
                    if (cur_owns[j] && cur_fds[j] >= 0) close(cur_fds[j]);
                }
                free(cur_fds);
                free(cur_owns);
                return false;
            }
            cur_fds[next_n] = tfd;
            cur_owns[next_n] = true;
            next_n++;
        }
        cur_n = next_n;
    }

    bool ok = merge_batch_fds(plan, cur_fds, cur_owns, cur_n, out_fd, plan->cfg.unique);
    free(cur_fds);
    free(cur_owns);
    return ok;
}

// ---- Write Sorted Records with Parallel Wave Gather + Inline -u Dedup ----
static bool writev_all_fd(int fd, struct iovec *iov, int iovcnt) {
    int idx = 0;
    while (idx < iovcnt) {
        int batch = iovcnt - idx;
        if (batch > 16) batch = 16; // POSIX guaranteed IOV_MAX >= 16
        ssize_t n = writev(fd, iov + idx, batch);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        size_t rem = (size_t)n;
        while (idx < iovcnt && rem > 0u) {
            if (rem >= iov[idx].iov_len) {
                rem -= iov[idx].iov_len;
                idx++;
            } else {
                iov[idx].iov_base = (char *)iov[idx].iov_base + rem;
                iov[idx].iov_len -= rem;
                rem = 0u;
            }
        }
    }
    return true;
}

typedef struct {
    alignas(AG_CACHE_LINE) const csort_plan_t *plan;
    const char *buf;
    const csort_rec32_t *recs;
    size_t start;
    size_t end;
    char *out_buf;
    size_t out_len;
    size_t out_cap;
    bool err;
} gather32_task_t;

static void gather32_worker(void *arg) {
    gather32_task_t *t = (gather32_task_t *)arg;
    const csort_plan_t *plan = t->plan;
    const char *buf = t->buf;
    const csort_rec32_t *recs = t->recs;
    size_t start = t->start;
    size_t end = t->end;
    unsigned char delim = plan->cfg.delim;
    bool unique = plan->cfg.unique;
    bool has_key = (plan->fast_mode != CSORT_FAST_NONE);
    bool whole_lex = plan->whole_line_lex;

    // Exact byte sizing pass (sequential over 16B descriptors only; zero random DRAM reads)
    size_t max_bytes = 0;
    for (size_t i = start; i < end; ++i) {
        max_bytes += (size_t)recs[i].len + 1u;
    }
    if (max_bytes > t->out_cap) {
        size_t ncap = max_bytes + 4096u;
        char *nb = (char *)realloc(t->out_buf, ncap);
        if (nb == nullptr) {
            t->err = true;
            t->out_len = 0;
            return;
        }
        t->out_buf = nb;
        t->out_cap = ncap;
    }

    char *dst = t->out_buf;
    size_t pos = 0;

    if (!unique) {
        for (size_t i = start; i < end; ++i) {
            if (i + 16u < end) {
                __builtin_prefetch(buf + recs[i + 16u].off, 0, 0);
            }
            size_t len = recs[i].len;
            if (len > 0u) {
                memcpy(dst + pos, buf + recs[i].off, len);
            }
            dst[pos + len] = (char)delim;
            pos += len + 1u;
        }
    } else {
        for (size_t i = start; i < end; ++i) {
            if (i + 16u < end) {
                __builtin_prefetch(buf + recs[i + 16u].off, 0, 0);
            }
            if (i > 0u) {
                if (!has_key || recs[i].key == recs[i - 1u].key) {
                    bool dup = false;
                    if (whole_lex) {
                        dup = (recs[i].len == recs[i - 1u].len) &&
                              (recs[i].len == 0u ||
                               memcmp(buf + recs[i - 1u].off, buf + recs[i].off, recs[i].len) == 0);
                    } else {
                        dup = (csort_cmp_keys(plan, buf + recs[i - 1u].off, recs[i - 1u].len,
                                              buf + recs[i].off, recs[i].len) == 0);
                    }
                    if (dup) continue;
                }
            }
            size_t len = recs[i].len;
            if (len > 0u) {
                memcpy(dst + pos, buf + recs[i].off, len);
            }
            dst[pos + len] = (char)delim;
            pos += len + 1u;
        }
    }
    t->out_len = pos;
}

static bool write_sorted32_serial(const csort_plan_t *plan, const char *buf,
                                  const csort_rec32_t *recs, size_t count, int out_fd) {
    out_writer_t writer;
    if (!out_writer_init(&writer, out_fd)) {
        return false;
    }

    unsigned char delim = plan->cfg.delim;
    bool unique = plan->cfg.unique;
    bool has_key = (plan->fast_mode != CSORT_FAST_NONE);
    bool whole_lex = plan->whole_line_lex;

    for (size_t i = 0; i < count; ++i) {
        if (i + 16u < count) {
            __builtin_prefetch(buf + recs[i + 16u].off, 0, 0);
        }
        if (unique && i > 0u) {
            if (!has_key || recs[i].key == recs[i - 1u].key) {
                bool dup = false;
                if (whole_lex) {
                    dup = (recs[i].len == recs[i - 1u].len) &&
                          (recs[i].len == 0u ||
                           memcmp(buf + recs[i - 1u].off, buf + recs[i].off, recs[i].len) == 0);
                } else {
                    dup = (csort_cmp_keys(plan, buf + recs[i - 1u].off, recs[i - 1u].len,
                                          buf + recs[i].off, recs[i].len) == 0);
                }
                if (dup) continue;
            }
        }
        if (!out_writer_line(&writer, buf + recs[i].off, recs[i].len, delim)) {
            out_writer_destroy(&writer);
            return false;
        }
    }

    bool ok = out_writer_flush(&writer);
    out_writer_destroy(&writer);
    return ok;
}

static bool write_sorted32_pool(const csort_plan_t *plan, csort_pool_t *pool, const char *buf,
                                const csort_rec32_t *recs, size_t count, int out_fd) {
    if (pool == nullptr || count < 16384u || plan->num_threads <= 1u) {
        return write_sorted32_serial(plan, buf, recs, count, out_fd);
    }

    size_t nt = plan->num_threads;
    if (nt > 16u) nt = 16u;

    gather32_task_t tasks[16];
    memset(tasks, 0, sizeof(tasks));
    for (size_t t = 0; t < nt; ++t) {
        tasks[t].plan = plan;
        tasks[t].buf = buf;
        tasks[t].recs = recs;
    }

    constexpr size_t k_wave_recs = 65536u;
    bool ok = true;

    for (size_t wstart = 0; wstart < count && ok; wstart += k_wave_recs) {
        size_t wend = wstart + k_wave_recs;
        if (wend > count) wend = count;
        size_t wlen = wend - wstart;

        size_t active = (wlen < nt) ? wlen : nt;
        for (size_t t = 0; t < active; ++t) {
            tasks[t].start = wstart + (wlen * t) / active;
            tasks[t].end = wstart + (wlen * (t + 1u)) / active;
            tasks[t].out_len = 0;
            tasks[t].err = false;
        }

        csort_pool_run(pool, gather32_worker, tasks, sizeof(tasks[0]), active);

        struct iovec iov[16];
        int iovcnt = 0;
        for (size_t t = 0; t < active; ++t) {
            if (tasks[t].err) {
                ok = false;
                break;
            }
            if (tasks[t].out_len > 0u) {
                iov[iovcnt].iov_base = tasks[t].out_buf;
                iov[iovcnt].iov_len = tasks[t].out_len;
                iovcnt++;
            }
        }
        if (ok && iovcnt > 0 && !writev_all_fd(out_fd, iov, iovcnt)) {
            ok = false;
        }
    }

    for (size_t t = 0; t < nt; ++t) {
        free(tasks[t].out_buf);
    }
    return ok;
}

static bool write_sorted32(const csort_plan_t *plan, const char *buf, const csort_rec32_t *recs,
                           size_t count, int out_fd) {
    return write_sorted32_serial(plan, buf, recs, count, out_fd);
}

static bool write_sorted64(const csort_plan_t *plan, const char *buf, const csort_rec64_t *recs,
                           size_t count, int out_fd) {
    out_writer_t writer;
    if (!out_writer_init(&writer, out_fd)) {
        return false;
    }

    unsigned char delim = plan->cfg.delim;
    bool unique = plan->cfg.unique;
    bool has_key = (plan->fast_mode != CSORT_FAST_NONE);
    bool whole_lex = plan->whole_line_lex;

    size_t prev_idx = 0;
    for (size_t i = 0; i < count; ++i) {
        if (i + 16u < count) {
            __builtin_prefetch(buf + recs[i + 16u].off, 0, 0);
        }
        if (unique && i > 0u) {
            if (!has_key || recs[i].key == recs[prev_idx].key) {
                bool dup = false;
                if (whole_lex) {
                    dup = (recs[i].len == recs[prev_idx].len) &&
                          (recs[i].len == 0u ||
                           memcmp(buf + recs[prev_idx].off, buf + recs[i].off, recs[i].len) == 0);
                } else {
                    dup = (csort_cmp_keys(plan, buf + recs[prev_idx].off, recs[prev_idx].len,
                                          buf + recs[i].off, recs[i].len) == 0);
                }
                if (dup) continue;
            }
        }
        if (!out_writer_line(&writer, buf + recs[i].off, recs[i].len, delim)) {
            out_writer_destroy(&writer);
            return false;
        }
        prev_idx = i;
    }

    bool ok = out_writer_flush(&writer);
    out_writer_destroy(&writer);
    return ok;
}

// ---- Merge-Only Mode (-m) ----
static int run_merge_mode(const csort_plan_t *plan, const char *const *paths, size_t path_count,
                          int default_out_fd) {
    size_t n = (path_count == 0u) ? 1u : path_count;
    int *fds = (int *)malloc(n * sizeof(int));
    bool *owns = (bool *)calloc(n, sizeof(bool));
    if (fds == nullptr || owns == nullptr) {
        free(fds);
        free(owns);
        fprintf(stderr, "csort: out of memory\n");
        return 2;
    }

    for (size_t i = 0; i < n; ++i) {
        if (path_count == 0u || strcmp(paths[i], "-") == 0) {
            fds[i] = STDIN_FILENO;
            owns[i] = false;
        } else {
            fds[i] = open(paths[i], O_RDONLY | O_CLOEXEC);
            if (fds[i] < 0) {
                fprintf(stderr, "csort: cannot open '%s': %s\n", paths[i], strerror(errno));
                for (size_t j = 0; j < i; ++j) {
                    if (owns[j]) close(fds[j]);
                }
                free(fds);
                free(owns);
                return 2;
            }
            owns[i] = true;
        }
    }

    out_target_t out;
    if (!out_target_open(&out, &plan->cfg, paths, path_count, default_out_fd)) {
        for (size_t i = 0; i < n; ++i) {
            if (owns[i]) close(fds[i]);
        }
        free(fds);
        free(owns);
        return 2;
    }

    bool ok = kway_merge_fds(plan, fds, owns, n, out.fd);
    free(fds);
    free(owns);

    if (!ok) {
        fprintf(stderr, "csort: merge failed\n");
        out_target_abort(&out);
        return 2;
    }
    return out_target_commit(&out) ? 0 : 2;
}

// ---- External Sort Spill Mode (-S SIZE) ----
typedef struct {
    int *fds;
    bool *owns;
    size_t count;
    size_t cap;
} run_list_t;

static bool run_list_push(const csort_plan_t *plan, run_list_t *rl, int fd) {
    // Keep open run file descriptors bounded
    if (rl->count >= CSORT_MAX_MERGE_WAY) {
        int merged_fd = create_unlinked_tmp_fd(&plan->cfg);
        if (merged_fd < 0) {
            close(fd);
            return false;
        }
        bool ok = merge_batch_fds(plan, rl->fds, rl->owns, rl->count, merged_fd,
                                  plan->cfg.unique);
        if (!ok || lseek(merged_fd, 0, SEEK_SET) < 0) {
            close(merged_fd);
            close(fd);
            rl->count = 0;
            return false;
        }
        rl->fds[0] = merged_fd;
        rl->owns[0] = true;
        rl->count = 1u;
    }

    if (rl->count == rl->cap) {
        size_t ncap = (rl->cap == 0u) ? 16u : (rl->cap * 2u);
        int *nfds = (int *)realloc(rl->fds, ncap * sizeof(int));
        bool *nowns = (bool *)realloc(rl->owns, ncap * sizeof(bool));
        if (nfds == nullptr || nowns == nullptr) {
            free(nfds);
            free(nowns);
            close(fd);
            return false;
        }
        rl->fds = nfds;
        rl->owns = nowns;
        rl->cap = ncap;
    }
    rl->fds[rl->count] = fd;
    rl->owns[rl->count] = true;
    rl->count++;
    return true;
}

static void run_list_close_all(run_list_t *rl) {
    for (size_t i = 0; i < rl->count; ++i) {
        if (rl->owns[i] && rl->fds[i] >= 0) close(rl->fds[i]);
    }
    free(rl->fds);
    free(rl->owns);
    memset(rl, 0, sizeof(*rl));
}

static bool spill_chunk(const csort_plan_t *plan, const char *data, size_t len, run_list_t *runs) {
    if (len == 0u) return true;
    csort_rec32_t *recs = nullptr;
    size_t count = 0;
    if (!csort_index_and_sort32(plan, data, len, &recs, &count)) {
        return false;
    }
    int tfd = create_unlinked_tmp_fd(&plan->cfg);
    if (tfd < 0) {
        free(recs);
        return false;
    }
    bool ok = write_sorted32(plan, data, recs, count, tfd);
    free(recs);
    if (!ok || lseek(tfd, 0, SEEK_SET) < 0) {
        close(tfd);
        return false;
    }
    return run_list_push(plan, runs, tfd);
}

static int run_external_sort(const csort_plan_t *plan, const char *const *paths, size_t path_count,
                             size_t chunk_budget, int default_out_fd) {
    if (chunk_budget < CSORT_MIN_BUF_SIZE) chunk_budget = CSORT_MIN_BUF_SIZE;
    if (chunk_budget > (size_t)UINT32_MAX - 1024u) {
        chunk_budget = (size_t)UINT32_MAX - 1024u;
    }

    ag_buf_t chunk;
    ag_buf_init(&chunk);
    if (!ag_buf_reserve(&chunk, chunk_budget < (1024u * 1024u) ? chunk_budget : (1024u * 1024u))) {
        fprintf(stderr, "csort: out of memory\n");
        return 2;
    }

    run_list_t runs = {0};
    size_t nfiles = (path_count == 0u) ? 1u : path_count;
    bool ok = true;

    for (size_t fi = 0; fi < nfiles && ok; ++fi) {
        int fd = STDIN_FILENO;
        bool owns = false;
        const char *label = "-";
        if (path_count > 0u && strcmp(paths[fi], "-") != 0) {
            label = paths[fi];
            fd = open(label, O_RDONLY | O_CLOEXEC);
            if (fd < 0) {
                fprintf(stderr, "csort: cannot open '%s': %s\n", label, strerror(errno));
                ok = false;
                break;
            }
            owns = true;
        }

        line_reader_t reader;
        if (!line_reader_init(&reader, fd, owns, plan->cfg.delim, CSORT_READ_BUF_SIZE, fi)) {
            if (owns) close(fd);
            ok = false;
            break;
        }

        while (line_reader_next(&reader)) {
            size_t need = reader.cur_len + 1u;
            if (chunk.len > 0u && chunk.len + need > chunk_budget) {
                if (!spill_chunk(plan, chunk.data, chunk.len, &runs)) {
                    ok = false;
                    break;
                }
                chunk.len = 0;
            }
            if (!ag_buf_append(&chunk, reader.cur_line, reader.cur_len) ||
                !ag_buf_append_ch(&chunk, (char)plan->cfg.delim)) {
                ok = false;
                break;
            }
        }
        if (reader.err) {
            fprintf(stderr, "csort: read error on '%s': %s\n", label, strerror(errno));
            ok = false;
        }
        line_reader_destroy(&reader);
    }

    if (!ok) {
        ag_buf_destroy(&chunk);
        run_list_close_all(&runs);
        return 2;
    }

    out_target_t out;
    if (!out_target_open(&out, &plan->cfg, paths, path_count, default_out_fd)) {
        ag_buf_destroy(&chunk);
        run_list_close_all(&runs);
        return 2;
    }

    // Fast path: everything fit in a single chunk -> sort in memory with zero temp files
    if (runs.count == 0u) {
        if (chunk.len > 0u) {
            csort_rec32_t *recs = nullptr;
            size_t count = 0;
            ok = csort_index_and_sort32(plan, chunk.data, chunk.len, &recs, &count);
            if (ok) {
                ok = write_sorted32(plan, chunk.data, recs, count, out.fd);
                free(recs);
            }
        }
        ag_buf_destroy(&chunk);
        if (!ok) {
            out_target_abort(&out);
            return 2;
        }
        return out_target_commit(&out) ? 0 : 2;
    }

    // Spill final chunk and k-way merge all runs
    if (chunk.len > 0u) {
        ok = spill_chunk(plan, chunk.data, chunk.len, &runs);
    }
    ag_buf_destroy(&chunk);

    if (!ok) {
        run_list_close_all(&runs);
        out_target_abort(&out);
        return 2;
    }

    ok = kway_merge_fds(plan, runs.fds, runs.owns, runs.count, out.fd);
    free(runs.fds);
    free(runs.owns);

    if (!ok) {
        fprintf(stderr, "csort: external merge failed\n");
        out_target_abort(&out);
        return 2;
    }
    return out_target_commit(&out) ? 0 : 2;
}

// ---- Fast In-Memory Sort (mmap single file or contiguous buffer) ----
static int run_inmem_sort(const csort_plan_t *plan, const char *const *paths, size_t path_count,
                          int default_out_fd) {
    const char *data = nullptr;
    size_t data_len = 0;
    void *mapped = MAP_FAILED;
    size_t mapped_len = 0;
    ag_buf_t buf;
    ag_buf_init(&buf);

    // Single regular file fast path: mmap directly with sequential/willneed advice
    bool used_mmap = false;
    if (path_count == 1u && strcmp(paths[0], "-") != 0) {
        int fd = open(paths[0], O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            fprintf(stderr, "csort: cannot open '%s': %s\n", paths[0], strerror(errno));
            return 2;
        }
        struct stat st;
        if (fstat(fd, &st) == 0 && S_ISREG(st.st_mode)) {
            if (st.st_size == 0) {
                close(fd);
                used_mmap = true;
                data = "";
                data_len = 0;
            } else {
                size_t fsz = (size_t)st.st_size;
                void *p = mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
                close(fd);
                if (p != MAP_FAILED) {
                    (void)madvise(p, fsz, MADV_SEQUENTIAL);
                    if (fsz <= 256u * 1024u * 1024u) {
                        (void)madvise(p, fsz, MADV_WILLNEED);
                    }
                    mapped = p;
                    mapped_len = fsz;
                    data = (const char *)p;
                    data_len = fsz;
                    used_mmap = true;
                }
            }
        } else {
            // Non-regular file (FIFO, /dev/fd/..., etc.): read via fd
            if (!ag_read_all_fd(fd, &buf)) {
                fprintf(stderr, "csort: read error on '%s': %s\n", paths[0], strerror(errno));
                close(fd);
                ag_buf_destroy(&buf);
                return 2;
            }
            close(fd);
            data = buf.data;
            data_len = buf.len;
            used_mmap = true;
        }
    }

    if (!used_mmap) {
        size_t nfiles = (path_count == 0u) ? 1u : path_count;
        // Pre-reserve combined size of regular input files
        size_t est_total = 0;
        for (size_t i = 0; i < nfiles; ++i) {
            if (path_count > 0u && strcmp(paths[i], "-") != 0) {
                struct stat st;
                if (stat(paths[i], &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0) {
                    size_t sum = 0;
                    if (!ckd_add(&sum, est_total, (size_t)st.st_size + 1u)) {
                        est_total = sum;
                    }
                }
            }
        }
        if (est_total > 0u) {
            (void)ag_buf_reserve(&buf, est_total);
        }

        for (size_t i = 0; i < nfiles; ++i) {
            size_t before = buf.len;
            if (path_count == 0u || strcmp(paths[i], "-") == 0) {
                if (!ag_read_all_fd(STDIN_FILENO, &buf)) {
                    fprintf(stderr, "csort: read error on stdin: %s\n", strerror(errno));
                    ag_buf_destroy(&buf);
                    return 2;
                }
            } else {
                if (!ag_read_file(paths[i], &buf)) {
                    fprintf(stderr, "csort: cannot read '%s': %s\n", paths[i], strerror(errno));
                    ag_buf_destroy(&buf);
                    return 2;
                }
            }
            // Terminate non-empty file missing a trailing delimiter before next file starts
            if (i + 1u < nfiles && buf.len > before &&
                (unsigned char)buf.data[buf.len - 1u] != plan->cfg.delim) {
                if (!ag_buf_append_ch(&buf, (char)plan->cfg.delim)) {
                    fprintf(stderr, "csort: out of memory\n");
                    ag_buf_destroy(&buf);
                    return 2;
                }
            }
        }
        data = buf.data;
        data_len = buf.len;
    }

    out_target_t out;
    if (!out_target_open(&out, &plan->cfg, paths, path_count, default_out_fd)) {
        if (mapped != MAP_FAILED) munmap(mapped, mapped_len);
        ag_buf_destroy(&buf);
        return 2;
    }

    bool ok = true;
    if (data_len > 0u) {
        if (data_len <= (size_t)UINT32_MAX) {
            csort_pool_t *pool = (data_len >= 256u * 1024u && plan->num_threads > 1u)
                                     ? csort_pool_create(plan->num_threads)
                                     : nullptr;
            csort_rec32_t *recs = nullptr;
            size_t count = 0;
            ok = csort_index_and_sort32_pool(plan, pool, data, data_len, &recs, &count);
            if (ok) {
                ok = write_sorted32_pool(plan, pool, data, recs, count, out.fd);
                free(recs);
            }
            csort_pool_destroy(pool);
        } else {
            csort_rec64_t *recs = nullptr;
            size_t count = 0;
            ok = csort_index_and_sort64(plan, data, data_len, &recs, &count);
            if (ok) {
                ok = write_sorted64(plan, data, recs, count, out.fd);
                free(recs);
            }
        }
    }

    // Release input mappings BEFORE committing output (safe for in-place -o)
    if (mapped != MAP_FAILED) {
        munmap(mapped, mapped_len);
        mapped = MAP_FAILED;
    }
    ag_buf_destroy(&buf);

    if (!ok) {
        fprintf(stderr, "csort: sort or write failed\n");
        out_target_abort(&out);
        return 2;
    }
    return out_target_commit(&out) ? 0 : 2;
}

// ---- Top-Level Engine Entry Point ----
int csort_run(const csort_cfg_t *cfg, const char *const *paths, size_t path_count, int out_fd) {
    csort_plan_t plan;
    csort_plan_init(&plan, cfg);

    if (plan.cfg.check) {
        return run_check_mode(&plan, paths, path_count);
    }
    if (plan.cfg.merge_only) {
        return run_merge_mode(&plan, paths, path_count, out_fd);
    }

    // Check if explicit -S buffer size requires external spill-and-merge
    if (plan.cfg.buffer_size > 0u) {
        size_t chunk_budget = plan.cfg.buffer_size / 2u;
        if (chunk_budget < CSORT_MIN_BUF_SIZE) chunk_budget = CSORT_MIN_BUF_SIZE;

        bool need_external = (path_count == 0u);
        size_t total_reg = 0;
        for (size_t i = 0; i < path_count; ++i) {
            if (strcmp(paths[i], "-") == 0) {
                need_external = true;
                break;
            }
            struct stat st;
            if (stat(paths[i], &st) != 0 || !S_ISREG(st.st_mode)) {
                need_external = true;
                break;
            }
            if (st.st_size > 0) {
                if (ckd_add(&total_reg, total_reg, (size_t)st.st_size)) {
                    need_external = true;
                    break;
                }
            }
        }
        if (need_external || total_reg > chunk_budget) {
            return run_external_sort(&plan, paths, path_count, chunk_budget, out_fd);
        }
    }

    return run_inmem_sort(&plan, paths, path_count, out_fd);
}
