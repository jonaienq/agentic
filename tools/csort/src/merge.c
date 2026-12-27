#include "csort.h"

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
        (void)fcntl(fd, F_SETFD, FD_CLOEXEC);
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
    uid_t orig_uid;
    gid_t orig_gid;
    dev_t orig_dev;
    ino_t orig_ino;
    bool has_orig_mode;
    bool has_orig_id;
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
        t->orig_mode = out_st.st_mode & 0777;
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

    // Output aliases an input file: write to a temporary file first.
    // If output_path is a symlink (or hard-linked / non-regular), do NOT destroy it via rename();
    // stage in tmp_dir and copy back after inputs are closed/unmapped (matching GNU sort).
    struct stat lst;
    bool allow_rename = (lstat(cfg->output_path, &lst) == 0 && S_ISREG(lst.st_mode) &&
                         lst.st_nlink <= 1);
    if (allow_rename) {
        const char *slash = strrchr(cfg->output_path, '/');
        size_t dlen = (slash != nullptr) ? (size_t)(slash - cfg->output_path) : 0u;
        size_t tlen = 0;
        bool tlen_ok = !ckd_add(&tlen, (dlen > 0u ? dlen + 1u : 0u), sizeof(".csort_tmp_XXXXXX"));
        char *tmpl = tlen_ok ? (char *)malloc(tlen) : nullptr;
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
                (void)fcntl(fd, F_SETFD, FD_CLOEXEC);
                t->fd = fd;
                t->owns_fd = true;
                t->use_rename = true;
                t->tmp_path = tmpl;
                t->orig_uid = lst.st_uid;
                t->orig_gid = lst.st_gid;
                t->orig_dev = lst.st_dev;
                t->orig_ino = lst.st_ino;
                t->has_orig_id = true;
                return true;
            }
            free(tmpl);
        }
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
        if (t->has_orig_id) {
            (void)fchown(t->fd, t->orig_uid, t->orig_gid);
        }
        if (t->has_orig_mode) {
            (void)fchmod(t->fd, t->orig_mode);
        }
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
        struct stat post_st;
        if (t->has_orig_id &&
            (lstat(t->final_path, &post_st) != 0 || !S_ISREG(post_st.st_mode) ||
             post_st.st_dev != t->orig_dev || post_st.st_ino != t->orig_ino)) {
            fprintf(stderr, "csort: refusing to replace changed target '%s'\n", t->final_path);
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
        if (line_num <= plan->cfg.header_lines) {
            continue;
        }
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
                            size_t count, int out_fd, bool apply_unique, size_t header_lines,
                            int header_out_fd) {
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
        size_t skipped = 0;
        while (skipped < header_lines && line_reader_next(&readers[i])) {
            if (i == 0u && header_out_fd >= 0) {
                if (header_out_fd == out_fd) {
                    if (!out_writer_line(&writer, readers[i].cur_line, readers[i].cur_len,
                                         plan->cfg.delim)) {
                        ok = false;
                        break;
                    }
                } else {
                    char d = (char)plan->cfg.delim;
                    if ((readers[i].cur_len > 0u &&
                         !ag_write_all_fd(header_out_fd, readers[i].cur_line,
                                          readers[i].cur_len)) ||
                        !ag_write_all_fd(header_out_fd, &d, 1u)) {
                        ok = false;
                        break;
                    }
                }
            }
            skipped++;
        }
        if (!ok || readers[i].err) {
            ok = false;
            continue;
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
                           int out_fd, size_t header_lines) {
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
    bool first_pass = true;

    while (cur_n > CSORT_MAX_MERGE_WAY) {
        size_t pass_hdr = first_pass ? header_lines : 0u;
        size_t next_n = 0;
        for (size_t i = 0; i < cur_n; i += CSORT_MAX_MERGE_WAY) {
            size_t batch = cur_n - i;
            if (batch > CSORT_MAX_MERGE_WAY) batch = CSORT_MAX_MERGE_WAY;
            if (batch == 1u && pass_hdr == 0u) {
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
            // Emit headers directly to out_fd once from input 0; temp runs carry sorted data only.
            int hdr_fd = (first_pass && i == 0u && pass_hdr > 0u) ? out_fd : -1;
            bool ok = merge_batch_fds(plan, cur_fds + i, cur_owns + i, batch, tfd,
                                      plan->cfg.unique, pass_hdr, hdr_fd);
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
        first_pass = false;
    }

    size_t final_hdr = first_pass ? header_lines : 0u;
    bool ok = merge_batch_fds(plan, cur_fds, cur_owns, cur_n, out_fd, plan->cfg.unique, final_hdr,
                              final_hdr > 0u ? out_fd : -1);
    free(cur_fds);
    free(cur_owns);
    return ok;
}

// ---- Write Sorted Records with Pipelined Double-Buffered Contiguous Slabs ----
typedef struct {
    alignas(AG_CACHE_LINE) const csort_plan_t *plan;
    const char *buf;
    const csort_rec32_t *recs;
    size_t start;
    size_t end;
    char *slab_dst;
    size_t max_bytes;
    size_t out_len;
} gather32_slab_task_t;

static void gather32_slab_worker(void *arg) {
    gather32_slab_task_t *t = (gather32_slab_task_t *)arg;
    const csort_plan_t *plan = t->plan;
    const char *buf = t->buf;
    const csort_rec32_t *recs = t->recs;
    size_t start = t->start;
    size_t end = t->end;
    unsigned char delim = plan->cfg.delim;
    bool unique = plan->cfg.unique;
    bool whole_lex = plan->whole_line_lex;
    char *dst = t->slab_dst;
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
                bool dup = false;
                if (whole_lex) {
                    dup = (recs[i].key == recs[i - 1u].key) &&
                          (recs[i].len == recs[i - 1u].len) &&
                          (recs[i].len == 0u ||
                           memcmp(buf + recs[i - 1u].off, buf + recs[i].off, recs[i].len) == 0);
                } else {
                    dup = (csort_cmp_keys(plan, buf + recs[i - 1u].off, recs[i - 1u].len,
                                          buf + recs[i].off, recs[i].len) == 0);
                }
                if (dup) continue;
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
    bool whole_lex = plan->whole_line_lex;

    for (size_t i = 0; i < count; ++i) {
        if (i + 16u < count) {
            __builtin_prefetch(buf + recs[i + 16u].off, 0, 0);
        }
        if (unique && i > 0u) {
            bool dup = false;
            if (whole_lex) {
                dup = (recs[i].key == recs[i - 1u].key) &&
                      (recs[i].len == recs[i - 1u].len) &&
                      (recs[i].len == 0u ||
                       memcmp(buf + recs[i - 1u].off, buf + recs[i].off, recs[i].len) == 0);
            } else {
                dup = (csort_cmp_keys(plan, buf + recs[i - 1u].off, recs[i - 1u].len,
                                      buf + recs[i].off, recs[i].len) == 0);
            }
            if (dup) continue;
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

// Compact worker sub-slices in-place if -u dropped duplicates inside a slab.
static size_t finalize_slab(char *slab, const gather32_slab_task_t *tasks, size_t active,
                            size_t total_max, bool unique) {
    if (!unique) {
        return total_max;
    }
    bool contiguous = true;
    for (size_t t = 0; t < active; ++t) {
        if (tasks[t].out_len != tasks[t].max_bytes) {
            contiguous = false;
            break;
        }
    }
    if (contiguous) {
        return total_max;
    }
    size_t pos = 0;
    for (size_t t = 0; t < active; ++t) {
        size_t len = tasks[t].out_len;
        if (len > 0u) {
            if (slab + pos != tasks[t].slab_dst) {
                memmove(slab + pos, tasks[t].slab_dst, len);
            }
            pos += len;
        }
    }
    return pos;
}

AG_INLINE void pipe_cpu_relax(void) {
#if defined(__aarch64__)
    __asm__ volatile("yield" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#endif
}

typedef struct {
    gather32_slab_task_t tasks[32];
    size_t task_count;
    size_t ngather;
    pthread_mutex_t mu;
    pthread_cond_t cv_work;
    pthread_cond_t cv_done;
    alignas(AG_CACHE_LINE) atomic_uint_fast64_t wave_gen;
    alignas(AG_CACHE_LINE) atomic_size_t next_task;
    alignas(AG_CACHE_LINE) atomic_size_t remaining;
    alignas(AG_CACHE_LINE) atomic_size_t sleepers;
    alignas(AG_CACHE_LINE) atomic_bool main_sleeping;
    alignas(AG_CACHE_LINE) atomic_bool done;
} slab_pipe_t;

typedef struct {
    alignas(AG_CACHE_LINE) slab_pipe_t *pipe;
} slab_pipe_warg_t;

static void slab_pipe_worker(void *arg) {
    slab_pipe_t *pipe = ((slab_pipe_warg_t *)arg)->pipe;

    uint64_t my_gen = 0;
    for (;;) {
        uint64_t g = atomic_load_explicit(&pipe->wave_gen, memory_order_acquire);
        if (g == my_gen) {
            // Brief spin covers short gap while main finishes contiguous 1 MiB write()
            for (int spin = 0; spin < 4096; ++spin) {
                pipe_cpu_relax();
                g = atomic_load_explicit(&pipe->wave_gen, memory_order_acquire);
                if (g != my_gen || atomic_load_explicit(&pipe->done, memory_order_acquire)) {
                    break;
                }
            }
        }
        if (g == my_gen) {
            pthread_mutex_lock(&pipe->mu);
            atomic_fetch_add_explicit(&pipe->sleepers, 1u, memory_order_seq_cst);
            while ((g = atomic_load_explicit(&pipe->wave_gen, memory_order_seq_cst)) == my_gen &&
                   !atomic_load_explicit(&pipe->done, memory_order_seq_cst)) {
                pthread_cond_wait(&pipe->cv_work, &pipe->mu);
            }
            atomic_fetch_sub_explicit(&pipe->sleepers, 1u, memory_order_relaxed);
            pthread_mutex_unlock(&pipe->mu);
        }

        if (atomic_load_explicit(&pipe->done, memory_order_acquire)) {
            break;
        }
        my_gen = g;

        // Dynamic work-stealing across 16 micro-slices eliminates P-core vs E-core stragglers!
        size_t tcnt = pipe->task_count;
        for (;;) {
            size_t idx = atomic_fetch_add_explicit(&pipe->next_task, 1u, memory_order_relaxed);
            if (idx >= tcnt) break;
            gather32_slab_worker(&pipe->tasks[idx]);
        }

        if (atomic_fetch_sub_explicit(&pipe->remaining, 1u, memory_order_seq_cst) == 1u) {
            if (atomic_load_explicit(&pipe->main_sleeping, memory_order_seq_cst)) {
                pthread_mutex_lock(&pipe->mu);
                pthread_cond_signal(&pipe->cv_done);
                pthread_mutex_unlock(&pipe->mu);
            }
        }
    }
}

static void slab_pipe_wait_wave(slab_pipe_t *pipe) {
    if (atomic_load_explicit(&pipe->remaining, memory_order_acquire) == 0u) {
        return;
    }
    for (int spin = 0; spin < 1024; ++spin) {
        pipe_cpu_relax();
        if (atomic_load_explicit(&pipe->remaining, memory_order_acquire) == 0u) {
            return;
        }
    }
    pthread_mutex_lock(&pipe->mu);
    atomic_store_explicit(&pipe->main_sleeping, true, memory_order_seq_cst);
    while (atomic_load_explicit(&pipe->remaining, memory_order_seq_cst) > 0u) {
        pthread_cond_wait(&pipe->cv_done, &pipe->mu);
    }
    atomic_store_explicit(&pipe->main_sleeping, false, memory_order_relaxed);
    pthread_mutex_unlock(&pipe->mu);
}

static bool write_sorted32_pool(const csort_plan_t *plan, csort_pool_t *pool, const char *buf,
                                const csort_rec32_t *recs, size_t count, int out_fd) {
    size_t workers = csort_pool_worker_count(pool);
    if (pool == nullptr || workers == 0u || count < 16384u || plan->num_threads <= 1u) {
        return write_sorted32_serial(plan, buf, recs, count, out_fd);
    }

    // Up to 8 dynamic work-stealing gather workers over 16 micro-slices/slab (zero E-core stragglers)
    size_t nt = (workers < 8u) ? workers : 8u;
    constexpr size_t k_max_slices = 16u;

    // Two 1.125 MiB slabs (= 2.25 MiB total, reused from pool sort scratch) with exact 1 MiB
    // page-aligned write() calls to avoid macOS APFS partial-page RMW stalls!
    constexpr size_t k_write_align = 1024u * 1024u;
    constexpr size_t k_slab_cap = 1152u * 1024u;
    char *scratch = (char *)csort_pool_scratch(pool, 2u * k_slab_cap);
    void *pipe_raw = nullptr;
    if (scratch == nullptr ||
        posix_memalign(&pipe_raw, AG_CACHE_LINE, sizeof(slab_pipe_t)) != 0 || pipe_raw == nullptr) {
        free(pipe_raw);
        return write_sorted32_serial(plan, buf, recs, count, out_fd);
    }
    memset(pipe_raw, 0, sizeof(slab_pipe_t));
    slab_pipe_t *pipe = (slab_pipe_t *)pipe_raw;
    pipe->ngather = nt;
    pthread_mutex_init(&pipe->mu, nullptr);
    pthread_cond_init(&pipe->cv_work, nullptr);
    pthread_cond_init(&pipe->cv_done, nullptr);
    atomic_init(&pipe->wave_gen, 0u);
    atomic_init(&pipe->next_task, 0u);
    atomic_init(&pipe->remaining, 0u);
    atomic_init(&pipe->sleepers, 0u);
    atomic_init(&pipe->main_sleeping, false);
    atomic_init(&pipe->done, false);

    for (size_t s = 0; s < k_max_slices; ++s) {
        pipe->tasks[s].plan = plan;
        pipe->tasks[s].buf = buf;
        pipe->tasks[s].recs = recs;
    }

    slab_pipe_warg_t wargs[8];
    for (size_t t = 0; t < nt; ++t) {
        wargs[t].pipe = pipe;
    }

    // Launch persistent gather workers ONCE for the entire output stream!
    csort_pool_start_workers(pool, slab_pipe_worker, wargs, sizeof(wargs[0]), nt);

    char *slabs[2] = {scratch, scratch + k_slab_cap};
    bool unique = plan->cfg.unique;
    bool whole_lex = plan->whole_line_lex;
    unsigned char delim = plan->cfg.delim;
    bool ok = true;

    int prev_slab = -1;
    size_t prev_write_len = 0; // aligned bytes in slabs[prev_slab] pending write()
    size_t carry_len = 0;      // small tail (< 128 KiB) already copied into slabs[cur_slab][0..]
    size_t wstart = 0;
    uint64_t next_gen = 0;

    while (wstart < count && ok) {
        int cur_slab = (prev_slab < 0) ? 0 : (prev_slab ^ 1);
        char *dst_base = slabs[cur_slab];

        // Handle gigantic single line that doesn't fit in remaining slab headroom
        size_t first_need = (size_t)recs[wstart].len + 1u;
        if (AG_UNLIKELY(carry_len + first_need > k_slab_cap)) {
            if (prev_slab >= 0 && prev_write_len > 0u) {
                if (!ag_write_all_fd(out_fd, slabs[prev_slab], prev_write_len)) {
                    ok = false;
                    break;
                }
                prev_slab = -1;
                prev_write_len = 0;
            }
            if (carry_len > 0u) {
                if (!ag_write_all_fd(out_fd, dst_base, carry_len)) {
                    ok = false;
                    break;
                }
                carry_len = 0;
            }
            bool dup = false;
            if (unique && wstart > 0u) {
                if (whole_lex) {
                    dup = (recs[wstart].key == recs[wstart - 1u].key) &&
                          (recs[wstart].len == recs[wstart - 1u].len) &&
                          (recs[wstart].len == 0u ||
                           memcmp(buf + recs[wstart - 1u].off, buf + recs[wstart].off,
                                  recs[wstart].len) == 0);
                } else {
                    dup = (csort_cmp_keys(plan, buf + recs[wstart - 1u].off, recs[wstart - 1u].len,
                                          buf + recs[wstart].off, recs[wstart].len) == 0);
                }
            }
            if (!dup) {
                if (recs[wstart].len > 0u &&
                    !ag_write_all_fd(out_fd, buf + recs[wstart].off, recs[wstart].len)) {
                    ok = false;
                    break;
                }
                char d = (char)delim;
                if (!ag_write_all_fd(out_fd, &d, 1u)) {
                    ok = false;
                    break;
                }
            }
            wstart++;
            continue;
        }

        // Gather just enough bytes so (carry_len + wave_bytes) >= 1 MiB across 16 micro-slices
        size_t goal_bytes =
            (carry_len < k_write_align) ? (k_write_align - carry_len) : 0u;
        size_t target_per = (goal_bytes + k_max_slices - 1u) / k_max_slices;
        if (target_per < 4096u) target_per = 4096u;

        size_t active = 0;
        size_t pos = wstart;
        size_t wave_bytes = 0;
        for (size_t s = 0; s < k_max_slices && pos < count && (carry_len + wave_bytes) < k_write_align;
             ++s) {
            size_t t_start = pos;
            size_t t_bytes = 0;
            size_t t_lim = target_per;
            size_t avail = k_slab_cap - carry_len - wave_bytes;
            if (t_lim > avail) t_lim = avail;
            while (pos < count && t_bytes < t_lim) {
                size_t need = (size_t)recs[pos].len + 1u;
                if (carry_len + wave_bytes + t_bytes + need > k_slab_cap) break;
                t_bytes += need;
                pos++;
            }
            if (pos == t_start) break;
            pipe->tasks[active].start = t_start;
            pipe->tasks[active].end = pos;
            pipe->tasks[active].slab_dst = dst_base + carry_len + wave_bytes;
            pipe->tasks[active].max_bytes = t_bytes;
            pipe->tasks[active].out_len = 0;
            wave_bytes += t_bytes;
            active++;
        }
        size_t wend = pos;

        // Dispatch wave to persistent gather workers while main writes exact 1 MiB slabs[prev_slab]
        pipe->task_count = active;
        atomic_store_explicit(&pipe->next_task, 0u, memory_order_relaxed);
        atomic_store_explicit(&pipe->remaining, nt, memory_order_release);
        next_gen++;
        atomic_store_explicit(&pipe->wave_gen, next_gen, memory_order_seq_cst);
        if (atomic_load_explicit(&pipe->sleepers, memory_order_seq_cst) > 0u) {
            pthread_mutex_lock(&pipe->mu);
            pthread_cond_broadcast(&pipe->cv_work);
            pthread_mutex_unlock(&pipe->mu);
        }

        if (prev_slab >= 0 && prev_write_len > 0u) {
            if (!ag_write_all_fd(out_fd, slabs[prev_slab], prev_write_len)) {
                ok = false;
            }
        }

        slab_pipe_wait_wave(pipe);

        if (!ok) break;
        size_t gathered =
            finalize_slab(dst_base + carry_len, pipe->tasks, active, wave_bytes, unique);
        size_t cur_total = carry_len + gathered;

        // Split cur_total into aligned write_len + small carry into the other slab
        if (wend == count) {
            // Final wave: write everything on exit
            prev_slab = cur_slab;
            prev_write_len = cur_total;
            carry_len = 0;
        } else {
            size_t wlen = 0;
            if (cur_total >= k_write_align) {
                wlen = cur_total & ~(k_write_align - 1u);
            } else if (cur_total >= AG_PAGE_SIZE) {
                wlen = cur_total & ~(size_t)(AG_PAGE_SIZE - 1u);
            }
            size_t rem = cur_total - wlen;
            char *next_dst = slabs[cur_slab ^ 1];
            if (rem > 0u) {
                memcpy(next_dst, dst_base + wlen, rem);
            }
            prev_slab = cur_slab;
            prev_write_len = wlen;
            carry_len = rem;
        }
        wstart = wend;
    }

    // Signal persistent gather workers to exit before writing final slab
    pthread_mutex_lock(&pipe->mu);
    atomic_store_explicit(&pipe->done, true, memory_order_seq_cst);
    pthread_cond_broadcast(&pipe->cv_work);
    pthread_mutex_unlock(&pipe->mu);

    if (ok && prev_slab >= 0 && prev_write_len > 0u) {
        if (!ag_write_all_fd(out_fd, slabs[prev_slab], prev_write_len)) {
            ok = false;
        }
    }
    if (ok && carry_len > 0u) {
        int last_carry_slab = (prev_slab < 0) ? 0 : (prev_slab ^ 1);
        if (!ag_write_all_fd(out_fd, slabs[last_carry_slab], carry_len)) {
            ok = false;
        }
    }

    csort_pool_wait(pool);
    pthread_cond_destroy(&pipe->cv_done);
    pthread_cond_destroy(&pipe->cv_work);
    pthread_mutex_destroy(&pipe->mu);
    free(pipe);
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

    bool ok = kway_merge_fds(plan, fds, owns, n, out.fd, plan->cfg.header_lines);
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
                                  plan->cfg.unique, 0u, -1);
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
        size_t ncap = (rl->cap == 0u) ? 16u : 0u;
        if (ncap == 0u && ckd_mul(&ncap, rl->cap, 2u)) {
            close(fd);
            return false;
        }
        size_t fd_bytes = 0;
        size_t own_bytes = 0;
        if (ckd_mul(&fd_bytes, ncap, sizeof(int)) || ckd_mul(&own_bytes, ncap, sizeof(bool))) {
            close(fd);
            return false;
        }
        int *nfds = (int *)realloc(rl->fds, fd_bytes);
        if (nfds == nullptr) {
            close(fd);
            return false;
        }
        rl->fds = nfds;
        bool *nowns = (bool *)realloc(rl->owns, own_bytes);
        if (nowns == nullptr) {
            close(fd);
            return false;
        }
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

    ag_buf_t header_buf;
    ag_buf_init(&header_buf);
    size_t header_seen = 0;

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
            if (header_seen < plan->cfg.header_lines) {
                if (!ag_buf_append(&header_buf, reader.cur_line, reader.cur_len) ||
                    !ag_buf_append_ch(&header_buf, (char)plan->cfg.delim)) {
                    ok = false;
                    break;
                }
                header_seen++;
                continue;
            }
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
        ag_buf_destroy(&header_buf);
        ag_buf_destroy(&chunk);
        run_list_close_all(&runs);
        return 2;
    }

    out_target_t out;
    if (!out_target_open(&out, &plan->cfg, paths, path_count, default_out_fd)) {
        ag_buf_destroy(&header_buf);
        ag_buf_destroy(&chunk);
        run_list_close_all(&runs);
        return 2;
    }

    if (header_buf.len > 0u) {
        ok = ag_write_all_fd(out.fd, header_buf.data, header_buf.len);
    }
    ag_buf_destroy(&header_buf);
    if (!ok) {
        ag_buf_destroy(&chunk);
        run_list_close_all(&runs);
        out_target_abort(&out);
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

    ok = kway_merge_fds(plan, runs.fds, runs.owns, runs.count, out.fd, 0u);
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
#if defined(__linux__) && defined(MADV_HUGEPAGE)
                    if (fsz >= 2u * 1024u * 1024u) {
                        (void)madvise(p, fsz, MADV_HUGEPAGE);
                    }
#endif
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
    const char *body = data;
    size_t body_len = data_len;
    if (plan->cfg.header_lines > 0u && data_len > 0u) {
        size_t hdr_end = 0;
        size_t hdr_seen = 0;
        bool hdr_needs_delim = false;
        while (hdr_seen < plan->cfg.header_lines && hdr_end < data_len) {
            const char *nl = (const char *)memchr(data + hdr_end, (int)plan->cfg.delim,
                                                  data_len - hdr_end);
            if (nl != nullptr) {
                hdr_end = (size_t)(nl - data) + 1u;
                hdr_seen++;
            } else {
                hdr_end = data_len;
                hdr_seen++;
                hdr_needs_delim = true;
                break;
            }
        }
        if (hdr_end > 0u) {
            ok = ag_write_all_fd(out.fd, data, hdr_end);
            if (ok && hdr_needs_delim) {
                char d = (char)plan->cfg.delim;
                ok = ag_write_all_fd(out.fd, &d, 1u);
            }
        }
        body = data + hdr_end;
        body_len = data_len - hdr_end;
    }

    if (ok && body_len > 0u) {
        if (body_len <= (size_t)UINT32_MAX) {
            csort_pool_t *pool = (body_len >= 256u * 1024u && plan->num_threads > 1u)
                                     ? csort_pool_create(plan->num_threads)
                                     : nullptr;
            csort_rec32_t *recs = nullptr;
            size_t count = 0;
            ok = csort_index_and_sort32_pool(plan, pool, body, body_len, &recs, &count);
            if (ok) {
                ok = write_sorted32_pool(plan, pool, body, recs, count, out.fd);
#if AG_FAST_EXIT_ALLOWED
                if (ok && plan->cfg.fast_exit) {
                    _exit(0);
                }
#endif
                free(recs);
            }
            csort_pool_destroy(pool);
        } else {
            csort_rec64_t *recs = nullptr;
            size_t count = 0;
            ok = csort_index_and_sort64(plan, body, body_len, &recs, &count);
            if (ok) {
                ok = write_sorted64(plan, body, recs, count, out.fd);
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

// ---- --files0-from=F Reader (raw byte path safe, GNU sort parity) ----
static bool load_files0_paths(const char *src, ag_buf_t *storage, const char ***out_paths,
                              size_t *out_count) {
    ag_buf_init(storage);
    bool from_stdin = (strcmp(src, "-") == 0);
    bool ok = from_stdin ? ag_read_all_fd(STDIN_FILENO, storage) : ag_read_file(src, storage);
    if (!ok) {
        fprintf(stderr, "csort: cannot open '%s' for reading: %s\n", src, strerror(errno));
        ag_buf_destroy(storage);
        return false;
    }
    if (storage->len == 0u) {
        fprintf(stderr, "csort: no input from '%s'\n", src);
        ag_buf_destroy(storage);
        return false;
    }

    size_t cap = 64u;
    size_t count = 0;
    const char **list = (const char **)malloc(cap * sizeof(const char *));
    if (list == nullptr) {
        fprintf(stderr, "csort: out of memory\n");
        ag_buf_destroy(storage);
        return false;
    }

    size_t pos = 0;
    size_t entry_num = 0;
    while (pos < storage->len) {
        entry_num++;
        const char *start = storage->data + pos;
        const char *nul = (const char *)memchr(start, '\0', storage->len - pos);
        size_t entry_len = (nul != nullptr) ? (size_t)(nul - start) : (storage->len - pos);
        size_t next_pos = (nul != nullptr) ? ((size_t)(nul - storage->data) + 1u) : storage->len;

        if (entry_len == 0u) {
            fprintf(stderr, "csort: %s:%zu: invalid zero-length file name\n", src, entry_num);
            free(list);
            ag_buf_destroy(storage);
            return false;
        }
        if (from_stdin && entry_len == 1u && start[0] == '-') {
            fprintf(stderr,
                    "csort: when reading file names from standard input, no file name of '-' "
                    "allowed\n");
            free(list);
            ag_buf_destroy(storage);
            return false;
        }
        if (count == cap) {
            size_t ncap = 0;
            size_t nbytes = 0;
            if (ckd_mul(&ncap, cap, 2u) || ckd_mul(&nbytes, ncap, sizeof(const char *))) {
                fprintf(stderr, "csort: out of memory\n");
                free(list);
                ag_buf_destroy(storage);
                return false;
            }
            const char **nlist = (const char **)realloc(list, nbytes);
            if (nlist == nullptr) {
                fprintf(stderr, "csort: out of memory\n");
                free(list);
                ag_buf_destroy(storage);
                return false;
            }
            list = nlist;
            cap = ncap;
        }
        list[count++] = start;
        pos = next_pos;
    }

    *out_paths = list;
    *out_count = count;
    return true;
}

// ---- Top-Level Engine Entry Point ----
int csort_run(const csort_cfg_t *cfg, const char *const *paths, size_t path_count, int out_fd) {
    ag_buf_t files0_storage;
    ag_buf_init(&files0_storage);
    const char **files0_list = nullptr;

    if (cfg->files0_from != nullptr) {
        if (path_count > 0u) {
            fprintf(stderr,
                    "csort: extra operand '%s'\n"
                    "file operands cannot be combined with --files0-from\n",
                    paths[0]);
            return 2;
        }
        size_t f0_count = 0;
        if (!load_files0_paths(cfg->files0_from, &files0_storage, &files0_list, &f0_count)) {
            return 2;
        }
        paths = (const char *const *)files0_list;
        path_count = f0_count;
    }

    csort_plan_t plan;
    csort_plan_init(&plan, cfg);

    int rc = 0;
    if (plan.cfg.check) {
        rc = run_check_mode(&plan, paths, path_count);
    } else if (plan.cfg.merge_only) {
        rc = run_merge_mode(&plan, paths, path_count, out_fd);
    } else {
        // Check if explicit -S buffer size requires external spill-and-merge
        bool use_external = false;
        size_t chunk_budget = 0;
        if (plan.cfg.buffer_size > 0u) {
            chunk_budget = plan.cfg.buffer_size / 2u;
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
                use_external = true;
            }
        }
        if (use_external) {
            rc = run_external_sort(&plan, paths, path_count, chunk_budget, out_fd);
        } else {
            rc = run_inmem_sort(&plan, paths, path_count, out_fd);
        }
    }

    free(files0_list);
    ag_buf_destroy(&files0_storage);
    return rc;
}
