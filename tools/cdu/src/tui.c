#include "tui.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#if defined(__linux__)
#include <sys/syscall.h>
#endif
#include <termios.h>
#include <time.h>
#include <unistd.h>

// ---------------------------------------------------------------------------
// Signal state and raw terminal management
// ---------------------------------------------------------------------------

static volatile sig_atomic_t g_tui_stop = 0;
static volatile sig_atomic_t g_tui_winch = 0;

static void tui_sig_stop(int sig) {
    (void)sig;
    g_tui_stop = 1;
}

static void tui_sig_winch(int sig) {
    (void)sig;
    g_tui_winch = 1;
}

typedef struct {
    struct termios orig;
    struct sigaction prev_int;
    struct sigaction prev_term;
    struct sigaction prev_winch;
    bool active;
    bool sigs_installed;
} tui_term_t;

static void write_all_fd(int fd, const char *data, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t n = write(fd, data + off, len - off);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return;
        }
        if (n == 0) {
            return;
        }
        off += (size_t)n;
    }
}

static bool tui_term_enter(tui_term_t *term) {
    memset(term, 0, sizeof(*term));
    if (tcgetattr(STDIN_FILENO, &term->orig) != 0) {
        return false;
    }

    g_tui_stop = 0;
    g_tui_winch = 0;

    struct sigaction sa_stop;
    memset(&sa_stop, 0, sizeof(sa_stop));
    sa_stop.sa_handler = tui_sig_stop;
    sigemptyset(&sa_stop.sa_mask);
    sa_stop.sa_flags = 0;

    struct sigaction sa_winch;
    memset(&sa_winch, 0, sizeof(sa_winch));
    sa_winch.sa_handler = tui_sig_winch;
    sigemptyset(&sa_winch.sa_mask);
    sa_winch.sa_flags = 0;

    (void)sigaction(SIGINT, &sa_stop, &term->prev_int);
    (void)sigaction(SIGTERM, &sa_stop, &term->prev_term);
    (void)sigaction(SIGWINCH, &sa_winch, &term->prev_winch);
    term->sigs_installed = true;

    struct termios raw = term->orig;
    raw.c_iflag &= ~(tcflag_t)(BRKINT | ICRNL | INPCK | ISTRIP | IXON);
    raw.c_oflag &= ~(tcflag_t)(OPOST);
    raw.c_cflag |= (tcflag_t)(CS8);
    raw.c_lflag &= ~(tcflag_t)(ECHO | ICANON | IEXTEN | ISIG);
    raw.c_cc[VMIN] = 0;
    raw.c_cc[VTIME] = 0;

    if (tcsetattr(STDIN_FILENO, TCSAFLUSH, &raw) != 0) {
        (void)sigaction(SIGINT, &term->prev_int, nullptr);
        (void)sigaction(SIGTERM, &term->prev_term, nullptr);
        (void)sigaction(SIGWINCH, &term->prev_winch, nullptr);
        term->sigs_installed = false;
        return false;
    }

    static const char ENTER_SEQ[] = "\033[?1049h\033[?25l\033[2J\033[H";
    write_all_fd(STDOUT_FILENO, ENTER_SEQ, sizeof(ENTER_SEQ) - 1);
    term->active = true;
    return true;
}

static void tui_term_restore(tui_term_t *term) {
    if (term->active) {
        static const char LEAVE_SEQ[] = "\033[0m\033[?25h\033[?1049l";
        write_all_fd(STDOUT_FILENO, LEAVE_SEQ, sizeof(LEAVE_SEQ) - 1);
        (void)tcsetattr(STDIN_FILENO, TCSAFLUSH, &term->orig);
        term->active = false;
    }
    if (term->sigs_installed) {
        (void)sigaction(SIGINT, &term->prev_int, nullptr);
        (void)sigaction(SIGTERM, &term->prev_term, nullptr);
        (void)sigaction(SIGWINCH, &term->prev_winch, nullptr);
        term->sigs_installed = false;
    }
}

static void tui_query_size(int *cols, int *rows) {
    struct winsize ws;
    memset(&ws, 0, sizeof(ws));
    if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 0 && ws.ws_row > 0) {
        *cols = (int)ws.ws_col;
        *rows = (int)ws.ws_row;
    } else {
        *cols = 80;
        *rows = 24;
    }
}

static uint64_t monotonic_ms(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0;
    }
    return (uint64_t)ts.tv_sec * 1000ULL + (uint64_t)ts.tv_nsec / 1000000ULL;
}

// ---------------------------------------------------------------------------
// Background scan worker thread
// ---------------------------------------------------------------------------

typedef struct {
    const cdu_config_t *cfg;
    cdu_forest_t forest;
    cdu_progress_t progress;
    alignas(CDU_CACHE_LINE) _Atomic bool finished;
    int rc;
} tui_scan_job_t;

static void *tui_scan_worker(void *arg) {
    tui_scan_job_t *job = (tui_scan_job_t *)arg;
    job->rc = cdu_scan_forest(job->cfg, &job->forest, &job->progress);
    atomic_store_explicit(&job->progress.done, true, memory_order_release);
    atomic_store_explicit(&job->finished, true, memory_order_release);
    return nullptr;
}

// ---------------------------------------------------------------------------
// Node helpers, sorting, and display formatting
// ---------------------------------------------------------------------------

static inline uint64_t sat_add_u64(uint64_t a, uint64_t b) {
    uint64_t out = 0;
    if (ckd_add(&out, a, b)) {
        return UINT64_MAX;
    }
    return out;
}

static inline uint64_t tui_node_size(const cdu_node_t *n, bool apparent) {
    if (n->kind == CDU_NODE_DIR) {
        return apparent ? n->sub_apparent_bytes : n->sub_disk_bytes;
    }
    if (n->flags & CDU_NF_DUP_ZERO) {
        return 0ULL;
    }
    return apparent ? n->apparent_bytes : n->disk_bytes;
}

static inline uint64_t tui_node_items(const cdu_node_t *n) {
    return n->kind == CDU_NODE_DIR ? sat_add_u64(n->sub_files, n->sub_dirs) : 1ULL;
}

static uint64_t tui_scale_ratio(uint64_t part, uint64_t total, uint64_t scale, bool round_half) {
    if (total == 0 || scale == 0 || part == 0) {
        return 0;
    }
    uint64_t lim = (UINT64_MAX / 2ULL) / scale;
    uint64_t p = part;
    uint64_t t = total;
    while (p > lim || t > UINT64_MAX / 2ULL) {
        p >>= 1U;
        t = (t > 1ULL) ? (t >> 1U) : 1ULL;
    }
    uint64_t num = p * scale;
    if (round_half) {
        num += t / 2ULL;
    }
    return num / t;
}

static int cmp_names(const cdu_forest_t *f, uint32_t a, uint32_t b) {
    const cdu_node_t *na = &f->nodes[a];
    const cdu_node_t *nb = &f->nodes[b];
    size_t m = na->name_len < nb->name_len ? na->name_len : nb->name_len;
    if (m > 0) {
        int c = memcmp(f->names + na->name_off, f->names + nb->name_off, m);
        if (c != 0) {
            return c;
        }
    }
    if (na->name_len < nb->name_len) {
        return -1;
    }
    if (na->name_len > nb->name_len) {
        return 1;
    }
    return a < b ? -1 : (a > b ? 1 : 0);
}

typedef struct {
    const cdu_forest_t *f;
    cdu_sort_key_t key;
    bool desc;
    bool apparent;
} tui_sort_ctx_t;

static int tui_cmp_child(uint32_t a, uint32_t b, const tui_sort_ctx_t *ctx) {
    if (a == b) {
        return 0;
    }
    const cdu_node_t *na = &ctx->f->nodes[a];
    const cdu_node_t *nb = &ctx->f->nodes[b];
    int primary = 0;
    if (ctx->key == CDU_SORT_NAME) {
        primary = cmp_names(ctx->f, a, b);
        return ctx->desc ? -primary : primary;
    }
    if (ctx->key == CDU_SORT_COUNT) {
        uint64_t ca = tui_node_items(na);
        uint64_t cb = tui_node_items(nb);
        if (ca != cb) {
            primary = ca < cb ? -1 : 1;
        }
    } else {
        uint64_t sa = tui_node_size(na, ctx->apparent);
        uint64_t sb = tui_node_size(nb, ctx->apparent);
        if (sa != sb) {
            primary = sa < sb ? -1 : 1;
        }
    }
    if (primary != 0) {
        return ctx->desc ? -primary : primary;
    }
    return cmp_names(ctx->f, a, b);
}

static void tui_sort_children(uint32_t *arr, size_t n, const tui_sort_ctx_t *ctx) {
    if (n < 2) {
        return;
    }
    // Heapsort: O(N log N) worst-case, in-place, zero extra allocation
    for (size_t i = n / 2; i > 0; --i) {
        size_t root = i - 1;
        while (root * 2 + 1 < n) {
            size_t child = root * 2 + 1;
            size_t sw = root;
            if (tui_cmp_child(arr[sw], arr[child], ctx) < 0) {
                sw = child;
            }
            if (child + 1 < n && tui_cmp_child(arr[sw], arr[child + 1], ctx) < 0) {
                sw = child + 1;
            }
            if (sw == root) {
                break;
            }
            uint32_t tmp = arr[root];
            arr[root] = arr[sw];
            arr[sw] = tmp;
            root = sw;
        }
    }
    for (size_t end = n - 1; end > 0; --end) {
        uint32_t tmp = arr[end];
        arr[end] = arr[0];
        arr[0] = tmp;
        size_t root = 0;
        while (root * 2 + 1 < end) {
            size_t child = root * 2 + 1;
            size_t sw = root;
            if (tui_cmp_child(arr[sw], arr[child], ctx) < 0) {
                sw = child;
            }
            if (child + 1 < end && tui_cmp_child(arr[sw], arr[child + 1], ctx) < 0) {
                sw = child + 1;
            }
            if (sw == root) {
                break;
            }
            uint32_t tmp2 = arr[root];
            arr[root] = arr[sw];
            arr[sw] = tmp2;
            root = sw;
        }
    }
}

static void append_sanitized_clipped(cdu_buf_t *b, const char *s, size_t len, size_t max_cols) {
    static const char HEX[16] = {'0', '1', '2', '3', '4', '5', '6', '7',
                                 '8', '9', 'a', 'b', 'c', 'd', 'e', 'f'};
    const unsigned char *p = (const unsigned char *)s;
    size_t cols = 0;
    size_t i = 0;
    while (i < len && cols < max_cols) {
        unsigned char c = p[i];
        if (c >= 0x20U && c < 0x7FU) {
            (void)cdu_buf_append_ch(b, (char)c);
            cols++;
            i++;
        } else if (c < 0x20U || c == 0x7FU) {
            if (cols + 2 > max_cols) {
                break;
            }
            if (c == '\n') {
                (void)cdu_buf_append(b, "\\n", 2);
                cols += 2;
            } else if (c == '\r') {
                (void)cdu_buf_append(b, "\\r", 2);
                cols += 2;
            } else if (c == '\t') {
                (void)cdu_buf_append(b, "\\t", 2);
                cols += 2;
            } else if (cols + 4 <= max_cols) {
                char esc[4] = {'\\', 'x', HEX[c >> 4U], HEX[c & 0x0FU]};
                (void)cdu_buf_append(b, esc, 4);
                cols += 4;
            } else {
                break;
            }
            i++;
        } else {
            // Validate UTF-8 sequence
            size_t step = 0;
            if (c >= 0xC2U && c <= 0xDFU && i + 1 < len && (p[i + 1] & 0xC0U) == 0x80U) {
                step = 2;
            } else if (c >= 0xE0U && c <= 0xEFU && i + 2 < len && (p[i + 1] & 0xC0U) == 0x80U &&
                       (p[i + 2] & 0xC0U) == 0x80U && !(c == 0xE0U && p[i + 1] < 0xA0U) &&
                       !(c == 0xEDU && p[i + 1] >= 0xA0U)) {
                step = 3;
            } else if (c >= 0xF0U && c <= 0xF4U && i + 3 < len && (p[i + 1] & 0xC0U) == 0x80U &&
                       (p[i + 2] & 0xC0U) == 0x80U && (p[i + 3] & 0xC0U) == 0x80U &&
                       !(c == 0xF0U && p[i + 1] < 0x90U) && !(c == 0xF4U && p[i + 1] >= 0x90U)) {
                step = 4;
            }
            if (step == 2 && c == 0xC2U && p[i + 1] >= 0x80U && p[i + 1] <= 0x9FU) {
                if (cols + 4 > max_cols) {
                    break;
                }
                char esc[4] = {'\\', 'x', HEX[p[i + 1] >> 4U], HEX[p[i + 1] & 0x0FU]};
                (void)cdu_buf_append(b, esc, 4);
                cols += 4;
                i += 2;
            } else if (step > 0) {
                (void)cdu_buf_append(b, (const char *)(p + i), step);
                cols++;
                i += step;
            } else {
                static const char FFFD[3] = {(char)0xEF, (char)0xBF, (char)0xBD};
                (void)cdu_buf_append(b, FFFD, 3);
                cols++;
                i++;
            }
        }
    }
}

static void append_bar_colored(cdu_buf_t *b, uint64_t part, uint64_t total, uint32_t width,
                               bool selected) {
    uint64_t milli = tui_scale_ratio(part, total, 1000ULL, false);
    if (milli > 1000ULL) {
        milli = 1000ULL;
    }
    uint64_t eighths = (milli * (uint64_t)width * 8ULL + 500ULL) / 1000ULL;
    uint64_t full = eighths / 8ULL;
    uint64_t rem = eighths % 8ULL;

    const char *fg = "\033[34m";
    if (milli >= 500ULL) {
        fg = "\033[31m";
    } else if (milli >= 200ULL) {
        fg = "\033[33m";
    } else if (milli >= 50ULL) {
        fg = "\033[32m";
    }
    (void)cdu_buf_append_str(b, fg);
    for (uint32_t i = 0; i < width; ++i) {
        if ((uint64_t)i < full) {
            static const char FULL_BLK[3] = {(char)0xE2, (char)0x96, (char)0x88};
            (void)cdu_buf_append(b, FULL_BLK, 3);
        } else if ((uint64_t)i == full && rem > 0) {
            char part_blk[3] = {(char)0xE2, (char)0x96, (char)(0x90U - (unsigned)rem)};
            (void)cdu_buf_append(b, part_blk, 3);
        } else {
            (void)cdu_buf_append_ch(b, ' ');
        }
    }
    (void)cdu_buf_append_str(b, selected ? "\033[0;48;5;237m" : "\033[0m");
}

static void append_pct_tui(cdu_buf_t *b, uint64_t part, uint64_t total) {
    if (part == 0 || total == 0) {
        (void)cdu_buf_append(b, "  0.0%", 6);
        return;
    }
    uint64_t tenths = tui_scale_ratio(part, total, 1000ULL, true);
    if (tenths == 0) {
        (void)cdu_buf_append(b, "  0.0%", 6);
        return;
    }
    if (tenths > 1000ULL) {
        tenths = 1000ULL;
    }
    uint64_t w = tenths / 10ULL;
    uint64_t f = tenths % 10ULL;
    if (w < 10ULL) {
        (void)cdu_buf_append(b, "  ", 2);
    } else if (w < 100ULL) {
        (void)cdu_buf_append_ch(b, ' ');
    }
    (void)cdu_buf_append_u64(b, w);
    (void)cdu_buf_append_ch(b, '.');
    (void)cdu_buf_append_u64(b, f);
    (void)cdu_buf_append_ch(b, '%');
}

// ---------------------------------------------------------------------------
// Safe O_NOFOLLOW + unlinkat recursive deletion
// ---------------------------------------------------------------------------

typedef struct {
    DIR *dirp;
    int fd;
    char *name;
} del_frame_t;

static int remove_tree_at_nofollow(int parent_fd, const char *leaf_name) {
    int root_fd = openat(parent_fd, leaf_name, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (root_fd < 0) {
        return errno;
    }
    DIR *root_dir = fdopendir(root_fd);
    if (root_dir == nullptr) {
        int err = errno;
        (void)close(root_fd);
        return err;
    }

    size_t cap = 64;
    del_frame_t *stack = malloc(cap * sizeof(del_frame_t));
    if (stack == nullptr) {
        (void)closedir(root_dir);
        return ENOMEM;
    }

    size_t sp = 0;
    stack[sp++] = (del_frame_t){.dirp = root_dir, .fd = root_fd, .name = nullptr};
    int err = 0;

    while (sp > 0 && err == 0) {
        del_frame_t *top = &stack[sp - 1];
        errno = 0;
        struct dirent *ent = readdir(top->dirp);
        if (ent == nullptr) {
            if (errno != 0) {
                err = errno;
                break;
            }
            // Directory emptied: close and rmdir via enclosing parent fd
            char *dname = top->name;
            (void)closedir(top->dirp);
            sp--;
            int pfd = (sp > 0) ? stack[sp - 1].fd : parent_fd;
            const char *target_nm = (dname != nullptr) ? dname : leaf_name;
            if (unlinkat(pfd, target_nm, AT_REMOVEDIR) != 0) {
                err = errno;
            }
            free(dname);
            continue;
        }

        if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) {
            continue;
        }

        struct stat st;
        if (fstatat(top->fd, ent->d_name, &st, AT_SYMLINK_NOFOLLOW) != 0) {
            if (errno == ENOENT) {
                continue;
            }
            err = errno;
            break;
        }

        if (S_ISDIR(st.st_mode)) {
            int cfd = openat(top->fd, ent->d_name, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
            if (cfd < 0) {
                err = errno;
                break;
            }
            DIR *cdir = fdopendir(cfd);
            if (cdir == nullptr) {
                err = errno;
                (void)close(cfd);
                break;
            }
            char *cname = strdup(ent->d_name);
            if (cname == nullptr) {
                (void)closedir(cdir);
                err = ENOMEM;
                break;
            }
            if (sp == cap) {
                size_t nc = cap * 2;
                del_frame_t *ns = realloc(stack, nc * sizeof(del_frame_t));
                if (ns == nullptr) {
                    free(cname);
                    (void)closedir(cdir);
                    err = ENOMEM;
                    break;
                }
                stack = ns;
                cap = nc;
            }
            stack[sp++] = (del_frame_t){.dirp = cdir, .fd = cfd, .name = cname};
        } else {
            if (unlinkat(top->fd, ent->d_name, 0) != 0 && errno != ENOENT) {
                err = errno;
                break;
            }
        }
    }

    while (sp > 0) {
        sp--;
        (void)closedir(stack[sp].dirp);
        free(stack[sp].name);
    }
    free(stack);
    return err;
}

static int open_parent_dir_nofollow(const cdu_config_t *cfg, const cdu_forest_t *f,
                                    uint32_t target) {
    // Collect ancestor chain from target's parent up to root
    size_t cap = 64;
    uint32_t *chain = malloc(cap * sizeof(uint32_t));
    if (chain == nullptr) {
        errno = ENOMEM;
        return -1;
    }

    size_t len = 0;
    uint32_t cur = f->nodes[target].parent;
    while (cur != CDU_NO_NODE) {
        if (len == cap) {
            size_t nc = cap * 2;
            uint32_t *nch = realloc(chain, nc * sizeof(uint32_t));
            if (nch == nullptr) {
                free(chain);
                errno = ENOMEM;
                return -1;
            }
            chain = nch;
            cap = nc;
        }
        chain[len++] = cur;
        cur = f->nodes[cur].parent;
    }

    if (len == 0) {
        free(chain);
        errno = EINVAL;
        return -1;
    }

    // Open root directory first
    uint32_t root_idx = chain[len - 1];
    const cdu_node_t *rn = &f->nodes[root_idx];
    int root_flags = O_RDONLY | O_DIRECTORY | O_CLOEXEC;
    if (cfg->symlink_mode == CDU_SYMLINK_NONE) {
        root_flags |= O_NOFOLLOW;
    }
    int dir_fd = open(f->names + rn->name_off, root_flags);
    if (dir_fd < 0) {
        int err = errno;
        free(chain);
        errno = err;
        return -1;
    }

    // Descend each intermediate directory segment strictly with O_NOFOLLOW
    for (size_t i = len - 1; i > 0; --i) {
        const cdu_node_t *seg = &f->nodes[chain[i - 1]];
        const char *seg_name = f->names + seg->name_off;
        int next_fd = openat(dir_fd, seg_name, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
        int err = errno;
        (void)close(dir_fd);
        if (next_fd < 0) {
            free(chain);
            errno = err;
            return -1;
        }
        dir_fd = next_fd;
    }

    free(chain);
    return dir_fd;
}

static void forest_remove_node_in_memory(cdu_forest_t *f, uint32_t target) {
    cdu_forest_remove_node(f, target);
}

static int tui_delete_entry(const cdu_config_t *cfg, cdu_forest_t *f, uint32_t target,
                            char *err_buf, size_t err_cap) {
    if (target >= f->node_count) {
        snprintf(err_buf, err_cap, "invalid selection");
        return 1;
    }
    const cdu_node_t *tn = &f->nodes[target];
    if ((tn->flags & CDU_NF_ROOT) || tn->parent == CDU_NO_NODE) {
        snprintf(err_buf, err_cap, "refused: cannot delete root");
        return 1;
    }
    const char *leaf = f->names + tn->name_off;
    size_t leaf_len = tn->name_len;
    if (leaf_len == 0 || strcmp(leaf, ".") == 0 || strcmp(leaf, "..") == 0 ||
        memchr(leaf, '/', leaf_len) != nullptr) {
        snprintf(err_buf, err_cap, "refused: unsafe entry name");
        return 1;
    }

    int parent_fd = open_parent_dir_nofollow(cfg, f, target);
    if (parent_fd < 0) {
        snprintf(err_buf, err_cap, "open parent failed: %s", strerror(errno));
        return 1;
    }

    struct stat st;
    if (fstatat(parent_fd, leaf, &st, AT_SYMLINK_NOFOLLOW) != 0) {
        int e = errno;
        (void)close(parent_fd);
        snprintf(err_buf, err_cap, "stat failed: %s", strerror(e));
        return 1;
    }

    bool disk_is_dir = S_ISDIR(st.st_mode);
    bool node_is_dir = (tn->kind == CDU_NODE_DIR);
    if (disk_is_dir != node_is_dir) {
        (void)close(parent_fd);
        snprintf(err_buf, err_cap, "refused: entry type changed on disk");
        return 1;
    }

    int err = 0;
    if (node_is_dir) {
        err = remove_tree_at_nofollow(parent_fd, leaf);
    } else {
        if (unlinkat(parent_fd, leaf, 0) != 0) {
            err = errno;
        }
    }
    (void)close(parent_fd);

    if (err != 0) {
        snprintf(err_buf, err_cap, "delete failed: %s", strerror(err));
        return 1;
    }

    forest_remove_node_in_memory(f, target);
    return 0;
}

static bool resolve_trash_dir(char *out, size_t cap) {
#if defined(__APPLE__)
    const char *home = getenv("HOME");
    if (home == nullptr || home[0] == '\0') {
        return false;
    }
    int n = snprintf(out, cap, "%s/.Trash", home);
    return n > 0 && (size_t)n < cap;
#else
    const char *xdg = getenv("XDG_DATA_HOME");
    if (xdg != nullptr && xdg[0] != '\0') {
        int n = snprintf(out, cap, "%s/Trash/files", xdg);
        return n > 0 && (size_t)n < cap;
    }
    const char *home = getenv("HOME");
    if (home == nullptr || home[0] == '\0') {
        return false;
    }
    int n = snprintf(out, cap, "%s/.local/share/Trash/files", home);
    return n > 0 && (size_t)n < cap;
#endif
}

static int rename_noreplace_at(int old_dirfd, const char *old_name, int new_dirfd,
                               const char *new_name) {
#if defined(__APPLE__) && defined(RENAME_EXCL)
    if (renameatx_np(old_dirfd, old_name, new_dirfd, new_name, RENAME_EXCL) == 0) {
        return 0;
    }
    if (errno != ENOTSUP && errno != EINVAL) {
        return -1;
    }
#elif defined(__linux__) && defined(SYS_renameat2)
#ifndef RENAME_NOREPLACE
#define RENAME_NOREPLACE (1u << 0)
#endif
    if (syscall(SYS_renameat2, old_dirfd, old_name, new_dirfd, new_name,
                (unsigned int)RENAME_NOREPLACE) == 0) {
        return 0;
    }
    if (errno != ENOSYS && errno != EINVAL) {
        return -1;
    }
#endif
    struct stat exist_st;
    if (fstatat(new_dirfd, new_name, &exist_st, AT_SYMLINK_NOFOLLOW) == 0) {
        errno = EEXIST;
        return -1;
    }
    if (errno != ENOENT) {
        return -1;
    }
    return renameat(old_dirfd, old_name, new_dirfd, new_name);
}

int cdu_tui_trash_entry(const cdu_config_t *cfg, cdu_forest_t *f, uint32_t target, char *err_buf,
                        size_t err_cap) {
    if (cfg == nullptr || f == nullptr || target >= f->node_count) {
        snprintf(err_buf, err_cap, "invalid selection");
        return 1;
    }
    const cdu_node_t *tn = &f->nodes[target];
    if ((tn->flags & CDU_NF_ROOT) || tn->parent == CDU_NO_NODE) {
        snprintf(err_buf, err_cap, "refused: cannot trash root");
        return 1;
    }
    const char *leaf = f->names + tn->name_off;
    size_t leaf_len = tn->name_len;
    if (leaf_len == 0 || strcmp(leaf, ".") == 0 || strcmp(leaf, "..") == 0 ||
        memchr(leaf, '/', leaf_len) != nullptr) {
        snprintf(err_buf, err_cap, "refused: unsafe entry name");
        return 1;
    }

    char trash_dir[PATH_MAX];
    if (!resolve_trash_dir(trash_dir, sizeof(trash_dir))) {
        snprintf(err_buf, err_cap, "trash unavailable: HOME not set");
        return 1;
    }

    int trash_fd = open(trash_dir, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (trash_fd < 0) {
        snprintf(err_buf, err_cap, "trash unavailable (%s): %s", trash_dir, strerror(errno));
        return 1;
    }

    int parent_fd = open_parent_dir_nofollow(cfg, f, target);
    if (parent_fd < 0) {
        int e = errno;
        (void)close(trash_fd);
        snprintf(err_buf, err_cap, "open parent failed: %s", strerror(e));
        return 1;
    }

    struct stat src_st;
    if (fstatat(parent_fd, leaf, &src_st, AT_SYMLINK_NOFOLLOW) != 0) {
        int e = errno;
        (void)close(parent_fd);
        (void)close(trash_fd);
        snprintf(err_buf, err_cap, "stat failed: %s", strerror(e));
        return 1;
    }

    bool disk_is_dir = S_ISDIR(src_st.st_mode);
    bool node_is_dir = (tn->kind == CDU_NODE_DIR);
    if (disk_is_dir != node_is_dir) {
        (void)close(parent_fd);
        (void)close(trash_fd);
        snprintf(err_buf, err_cap, "refused: entry type changed on disk");
        return 1;
    }

    struct stat trash_st;
    if (fstat(trash_fd, &trash_st) != 0) {
        int e = errno;
        (void)close(parent_fd);
        (void)close(trash_fd);
        snprintf(err_buf, err_cap, "trash stat failed: %s", strerror(e));
        return 1;
    }
    if (src_st.st_dev != trash_st.st_dev) {
        (void)close(parent_fd);
        (void)close(trash_fd);
        snprintf(err_buf, err_cap, "trash failed: cross-device move not supported");
        return 1;
    }

    char cand[NAME_MAX + 32];
    bool moved = false;
    int last_err = EEXIST;
    for (unsigned int attempt = 1; attempt <= 1000u; ++attempt) {
        int cn = 0;
        if (attempt == 1u) {
            cn = snprintf(cand, sizeof(cand), "%.*s", (int)leaf_len, leaf);
        } else {
            cn = snprintf(cand, sizeof(cand), "%.*s-%u", (int)leaf_len, leaf, attempt);
        }
        if (cn <= 0 || (size_t)cn >= sizeof(cand)) {
            last_err = ENAMETOOLONG;
            break;
        }
        if (rename_noreplace_at(parent_fd, leaf, trash_fd, cand) == 0) {
            moved = true;
            break;
        }
        if (errno == EEXIST) {
            last_err = EEXIST;
            continue;
        }
        last_err = errno;
        break;
    }

    (void)close(parent_fd);
    (void)close(trash_fd);

    if (!moved) {
        if (last_err == EXDEV) {
            snprintf(err_buf, err_cap, "trash failed: cross-device move not supported");
        } else if (last_err == EEXIST) {
            snprintf(err_buf, err_cap, "trash failed: too many name collisions");
        } else {
            snprintf(err_buf, err_cap, "trash failed: %s", strerror(last_err));
        }
        return 1;
    }

    forest_remove_node_in_memory(f, target);
    return 0;
}

// ---------------------------------------------------------------------------
// Interactive browser state and rendering
// ---------------------------------------------------------------------------

typedef struct {
    cdu_forest_t *forest;
    uint32_t cur_dir;
    uint32_t *rows;
    size_t row_count;
    size_t row_cap;
    bool has_parent_row;

    size_t cursor;
    size_t scroll;

    cdu_sort_key_t sort_key;
    bool sort_desc;
    bool apparent;
    bool si;
    bool read_only;
    bool imported;

    bool show_help;
    bool confirm_delete;
    bool confirm_trash;
    uint32_t confirm_target;

    char status[160];
} tui_state_t;

static void tui_state_refresh(tui_state_t *st, uint32_t anchor_node) {
    st->row_count = 0;
    st->has_parent_row = false;
    if (st->forest == nullptr || st->cur_dir == CDU_NO_NODE ||
        st->cur_dir >= st->forest->node_count) {
        st->cursor = 0;
        st->scroll = 0;
        return;
    }

    const cdu_node_t *dir = &st->forest->nodes[st->cur_dir];
    st->has_parent_row = (dir->parent != CDU_NO_NODE);

    for (uint32_t c = dir->first_child; c != CDU_NO_NODE; c = st->forest->nodes[c].next_sibling) {
        if (st->forest->nodes[c].flags & CDU_NF_EXCLUDED) {
            continue;
        }
        if (st->row_count == st->row_cap) {
            size_t nc = st->row_cap == 0 ? 64 : st->row_cap * 2;
            uint32_t *nr = realloc(st->rows, nc * sizeof(uint32_t));
            if (nr == nullptr) {
                break;
            }
            st->rows = nr;
            st->row_cap = nc;
        }
        st->rows[st->row_count++] = c;
    }

    tui_sort_ctx_t sctx = {
        .f = st->forest,
        .key = st->sort_key,
        .desc = st->sort_desc,
        .apparent = st->apparent,
    };
    tui_sort_children(st->rows, st->row_count, &sctx);

    size_t total = st->row_count + (st->has_parent_row ? 1 : 0);
    if (anchor_node != CDU_NO_NODE) {
        for (size_t i = 0; i < st->row_count; ++i) {
            if (st->rows[i] == anchor_node) {
                st->cursor = i + (st->has_parent_row ? 1 : 0);
                break;
            }
        }
    }
    if (total == 0) {
        st->cursor = 0;
        st->scroll = 0;
    } else if (st->cursor >= total) {
        st->cursor = total - 1;
    }
}

static void tui_clamp_scroll(tui_state_t *st, int rows) {
    int list_h = rows - 3;
    if (list_h < 1) {
        list_h = 1;
    }
    size_t lh = (size_t)list_h;
    if (st->cursor < st->scroll) {
        st->scroll = st->cursor;
    } else if (st->cursor >= st->scroll + lh) {
        st->scroll = st->cursor - lh + 1;
    }
}

static void tui_render(cdu_buf_t *frame, const tui_state_t *st, const cdu_progress_t *prog,
                       const char *scan_label, bool scanning, uint64_t start_ms, int cols,
                       int rows) {
    frame->len = 0;
    if (rows < 3 || cols < 16) {
        return;
    }

    // Begin DEC synchronized update + move cursor home
    (void)cdu_buf_append_str(frame, "\033[?2026h\033[H");

    // --- Row 1: Header bar ---
    (void)cdu_buf_append_str(frame, "\033[1;37;48;5;235m cdu  ");
    cdu_buf_t path_buf;
    cdu_buf_init(&path_buf);
    if (!scanning && st->forest != nullptr && st->cur_dir != CDU_NO_NODE &&
        st->cur_dir < st->forest->node_count) {
        cdu_forest_build_path(st->forest, st->cur_dir, &path_buf);
    } else if (scan_label != nullptr) {
        (void)cdu_buf_append_str(&path_buf, scan_label);
    } else {
        (void)cdu_buf_append_str(&path_buf, ".");
    }

    const char *sort_name =
        st->sort_key == CDU_SORT_NAME ? "name" : (st->sort_key == CDU_SORT_COUNT ? "count" : "size");
    char right_tag[96];
    int rlen = snprintf(right_tag, sizeof(right_tag), "%s%s  [%s %s%s] ",
                        scanning ? "[scanning] " : "",
                        st->imported ? "[snapshot]" : (st->read_only ? "[read-only]" : ""),
                        st->apparent ? "apparent" : "disk", sort_name,
                        st->sort_desc ? "\xE2\x86\x93" : "\xE2\x86\x91");
    if (rlen < 0) {
        rlen = 0;
    }
    int max_path = cols - 7 - rlen;
    if (max_path < 4) {
        max_path = 4;
    }
    append_sanitized_clipped(frame, path_buf.data, path_buf.len, (size_t)max_path);
    (void)cdu_buf_append_str(frame, "\033[K");
    if (cols > rlen + 8) {
        char move_col[32];
        int mlen = snprintf(move_col, sizeof(move_col), "\033[1;%dH\033[0;36;48;5;235m",
                            cols - rlen + 1);
        if (mlen > 0) {
            (void)cdu_buf_append(frame, move_col, (size_t)mlen);
        }
        (void)cdu_buf_append(frame, right_tag, (size_t)rlen);
    }
    (void)cdu_buf_append_str(frame, "\033[0m\r\n");
    cdu_buf_destroy(&path_buf);

    // --- Row 2: Live stats / summary bar ---
    (void)cdu_buf_append_str(frame, "\033[90m");
    char sz_str[32];
    if (scanning && prog != nullptr) {
        uint64_t bytes =
            st->apparent ? atomic_load_explicit(&prog->apparent_bytes, memory_order_relaxed)
                         : atomic_load_explicit(&prog->disk_bytes, memory_order_relaxed);
        uint64_t files = atomic_load_explicit(&prog->files, memory_order_relaxed);
        uint64_t dirs = atomic_load_explicit(&prog->dirs, memory_order_relaxed);
        uint64_t errs = atomic_load_explicit(&prog->errors, memory_order_relaxed);
        uint64_t elapsed = monotonic_ms() - start_ms;
        cdu_fmt_size(sz_str, sizeof(sz_str), bytes, st->si, false);
        char line2[256];
        int l2 = snprintf(line2, sizeof(line2),
                          " \xE2\x97\x8F scanning  %s  \xC2\xB7  Files %llu  \xC2\xB7  Dirs %llu  "
                          "\xC2\xB7  Errors %llu  (%llums)  \xC2\xB7  q/Esc cancels",
                          sz_str, (unsigned long long)files, (unsigned long long)dirs,
                          (unsigned long long)errs, (unsigned long long)elapsed);
        if (l2 > 0) {
            append_sanitized_clipped(frame, line2, (size_t)l2, (size_t)cols);
        }
    } else if (st->forest != nullptr && st->cur_dir != CDU_NO_NODE &&
               st->cur_dir < st->forest->node_count) {
        const cdu_node_t *dir = &st->forest->nodes[st->cur_dir];
        uint64_t cur_sz = tui_node_size(dir, st->apparent);
        cdu_fmt_size(sz_str, sizeof(sz_str), cur_sz, st->si, false);
        char line2[256];
        int l2 = snprintf(line2, sizeof(line2),
                          " Total %s  \xC2\xB7  Items %llu  \xC2\xB7  Files %llu  \xC2\xB7  "
                          "Dirs %llu  \xC2\xB7  Errors %llu",
                          sz_str, (unsigned long long)tui_node_items(dir),
                          (unsigned long long)dir->sub_files, (unsigned long long)dir->sub_dirs,
                          (unsigned long long)st->forest->total_errors);
        if (l2 > 0) {
            append_sanitized_clipped(frame, line2, (size_t)l2, (size_t)cols);
        }
    }
    (void)cdu_buf_append_str(frame, "\033[K\033[0m\r\n");

    // --- Body rows (rows 3 .. rows-1) ---
    int list_h = rows - 3;
    uint64_t cur_total = 0;
    if (!scanning && st->forest != nullptr && st->cur_dir != CDU_NO_NODE &&
        st->cur_dir < st->forest->node_count) {
        cur_total = tui_node_size(&st->forest->nodes[st->cur_dir], st->apparent);
    }
    size_t total_rows = st->row_count + (st->has_parent_row ? 1 : 0);

    for (int vr = 0; vr < list_h; ++vr) {
        if (scanning) {
            if (vr == list_h / 2) {
                (void)cdu_buf_append_str(frame, "   Scanning directory tree... press q or Esc to exit");
            }
            (void)cdu_buf_append_str(frame, "\033[K\r\n");
            continue;
        }
        size_t ridx = st->scroll + (size_t)vr;
        if (ridx >= total_rows) {
            (void)cdu_buf_append_str(frame, "\033[K\r\n");
            continue;
        }
        bool is_sel = (ridx == st->cursor);
        if (is_sel) {
            (void)cdu_buf_append_str(frame, "\033[48;5;237m\033[1;34m\xE2\x96\x8D\033[0;48;5;237m");
        } else {
            (void)cdu_buf_append_ch(frame, ' ');
        }

        if (st->has_parent_row && ridx == 0) {
            (void)cdu_buf_append_str(frame, "            \033[1;34m/..");
            (void)cdu_buf_append_str(frame, is_sel ? "\033[0;48;5;237m\033[K\033[0m\r\n"
                                                   : "\033[0m\033[K\r\n");
            continue;
        }

        uint32_t nid = st->rows[st->has_parent_row ? (ridx - 1) : ridx];
        const cdu_node_t *nd = &st->forest->nodes[nid];
        uint64_t sz = tui_node_size(nd, st->apparent);

        char badge = ' ';
        if (nd->flags & CDU_NF_ERROR) {
            badge = '!';
        } else if (nd->flags & CDU_NF_HARDLINK) {
            badge = 'H';
        } else if (nd->kind == CDU_NODE_SYMLINK) {
            badge = '@';
        }
        (void)cdu_buf_append_ch(frame, badge);

        cdu_fmt_size(sz_str, sizeof(sz_str), sz, st->si, false);
        char padded[16];
        int plen = snprintf(padded, sizeof(padded), "%10s", sz_str);
        if (plen > 0) {
            (void)cdu_buf_append(frame, padded, (size_t)plen);
        }
        (void)cdu_buf_append(frame, "  ", 2);

        int used_cols = 14;
        if (cols >= 48) {
            append_bar_colored(frame, sz, cur_total, 10, is_sel);
            (void)cdu_buf_append_ch(frame, ' ');
            append_pct_tui(frame, sz, cur_total);
            (void)cdu_buf_append(frame, "  ", 2);
            used_cols += 19;
        } else if (cols >= 32) {
            append_pct_tui(frame, sz, cur_total);
            (void)cdu_buf_append(frame, "  ", 2);
            used_cols += 8;
        }

        if (nd->flags & CDU_NF_ERROR) {
            (void)cdu_buf_append_str(frame, "\033[1;31m");
        } else if (nd->kind == CDU_NODE_DIR) {
            (void)cdu_buf_append_str(frame, "\033[1;34m");
        } else if (nd->kind == CDU_NODE_SYMLINK) {
            (void)cdu_buf_append_str(frame, "\033[36m");
        } else {
            (void)cdu_buf_append_str(frame, "\033[37m");
        }

        int avail = cols - used_cols;
        if (avail > 0) {
            if (nd->kind == CDU_NODE_DIR) {
                (void)cdu_buf_append_ch(frame, '/');
                avail--;
            }
            if (avail > 0) {
                append_sanitized_clipped(frame, st->forest->names + nd->name_off, nd->name_len,
                                         (size_t)avail);
            }
        }
        (void)cdu_buf_append_str(frame, is_sel ? "\033[0;48;5;237m\033[K\033[0m\r\n"
                                               : "\033[0m\033[K\r\n");
    }

    // --- Footer row (row `rows`) ---
    if ((st->confirm_delete || st->confirm_trash) && st->forest != nullptr &&
        st->confirm_target < st->forest->node_count) {
        const cdu_node_t *tn = &st->forest->nodes[st->confirm_target];
        cdu_fmt_size(sz_str, sizeof(sz_str), tui_node_size(tn, st->apparent), st->si, false);
        if (st->confirm_trash) {
            (void)cdu_buf_append_str(frame, "\033[1;30;43m Trash '");
        } else {
            (void)cdu_buf_append_str(frame, "\033[1;37;41m Delete '");
        }
        append_sanitized_clipped(frame, st->forest->names + tn->name_off, tn->name_len,
                                 (size_t)(cols > 44 ? cols - 44 : 10));
        char tail[96];
        int tlen = snprintf(tail, sizeof(tail), "' (%s)? [y] confirm  [n/Esc] cancel", sz_str);
        if (tlen > 0) {
            (void)cdu_buf_append(frame, tail, (size_t)tlen);
        }
        (void)cdu_buf_append_str(frame, "\033[K\033[0m");
    } else if (st->show_help) {
        static const char HELP_FTR[] =
            "\033[1;36;48;5;235m Keys: j/k/Arrows move | Enter/l open | h/Bksp up | "
            "s/n/c sort | a apparent | t:trash | d delete | q/Esc quit\033[K\033[0m";
        (void)cdu_buf_append(frame, HELP_FTR, sizeof(HELP_FTR) - 1);
    } else if (st->status[0] != '\0') {
        (void)cdu_buf_append_str(frame, "\033[33;48;5;235m ");
        append_sanitized_clipped(frame, st->status, strlen(st->status),
                                 (size_t)(cols > 1 ? cols - 1 : 1));
        (void)cdu_buf_append_str(frame, "\033[K\033[0m");
    } else {
        static const char DEF_FTR[] =
            " j/k move \xC2\xB7 Enter/l open \xC2\xB7 h/Bksp up \xC2\xB7 s/n/c sort \xC2\xB7 "
            "a apparent \xC2\xB7 t:trash \xC2\xB7 d del \xC2\xB7 ? help \xC2\xB7 q/Esc quit";
        (void)cdu_buf_append_str(frame, "\033[90;48;5;235m");
        append_sanitized_clipped(frame, DEF_FTR, sizeof(DEF_FTR) - 1, (size_t)cols);
        (void)cdu_buf_append_str(frame, "\033[K\033[0m");
    }

    // End DEC synchronized update
    (void)cdu_buf_append_str(frame, "\033[?2026l");
}

// ---------------------------------------------------------------------------
// Input key decoder
// ---------------------------------------------------------------------------

typedef enum : uint8_t {
    KEY_NONE = 0,
    KEY_CHAR,
    KEY_ESC,
    KEY_ENTER,
    KEY_BACKSPACE,
    KEY_UP,
    KEY_DOWN,
    KEY_LEFT,
    KEY_RIGHT,
    KEY_HOME,
    KEY_END,
    KEY_PGUP,
    KEY_PGDN,
} tui_key_kind_t;

typedef struct {
    tui_key_kind_t kind;
    unsigned char ch;
} tui_key_t;

static bool read_byte_timeout(unsigned char *out, int timeout_ms) {
    struct pollfd pfd = {.fd = STDIN_FILENO, .events = POLLIN, .revents = 0};
    int r = poll(&pfd, 1, timeout_ms);
    if (r <= 0 || !(pfd.revents & POLLIN)) {
        return false;
    }
    ssize_t n = read(STDIN_FILENO, out, 1);
    return n == 1;
}

static tui_key_t decode_key_from_stdin(void) {
    unsigned char b0 = 0;
    ssize_t n = read(STDIN_FILENO, &b0, 1);
    if (n <= 0) {
        return (tui_key_t){.kind = KEY_NONE, .ch = 0};
    }

    if (b0 == 0x1BU) {
        unsigned char b1 = 0;
        if (!read_byte_timeout(&b1, 20)) {
            return (tui_key_t){.kind = KEY_ESC, .ch = 0};
        }
        if (b1 == '[' || b1 == 'O') {
            unsigned char b2 = 0;
            if (!read_byte_timeout(&b2, 20)) {
                return (tui_key_t){.kind = KEY_ESC, .ch = 0};
            }
            if (b2 == 'A') {
                return (tui_key_t){.kind = KEY_UP, .ch = 0};
            }
            if (b2 == 'B') {
                return (tui_key_t){.kind = KEY_DOWN, .ch = 0};
            }
            if (b2 == 'C') {
                return (tui_key_t){.kind = KEY_RIGHT, .ch = 0};
            }
            if (b2 == 'D') {
                return (tui_key_t){.kind = KEY_LEFT, .ch = 0};
            }
            if (b2 == 'H') {
                return (tui_key_t){.kind = KEY_HOME, .ch = 0};
            }
            if (b2 == 'F') {
                return (tui_key_t){.kind = KEY_END, .ch = 0};
            }
            if (b2 == '5' || b2 == '6') {
                unsigned char b3 = 0;
                (void)read_byte_timeout(&b3, 10);
                return (tui_key_t){.kind = (b2 == '5' ? KEY_PGUP : KEY_PGDN), .ch = 0};
            }
            return (tui_key_t){.kind = KEY_NONE, .ch = 0};
        }
        return (tui_key_t){.kind = KEY_ESC, .ch = 0};
    }

    if (b0 == '\r' || b0 == '\n') {
        return (tui_key_t){.kind = KEY_ENTER, .ch = 0};
    }
    if (b0 == 0x7FU || b0 == 0x08U) {
        return (tui_key_t){.kind = KEY_BACKSPACE, .ch = 0};
    }
    return (tui_key_t){.kind = KEY_CHAR, .ch = b0};
}

// ---------------------------------------------------------------------------
// Public entry point (`cdu_tui_run`)
// ---------------------------------------------------------------------------

int cdu_tui_run(const cdu_config_t *cfg, cdu_forest_t *imported) {
    if (!isatty(STDIN_FILENO) || !isatty(STDOUT_FILENO)) {
        fprintf(stderr, "cdu: interactive TUI requires a terminal\n");
        return 1;
    }

    tui_term_t term;
    if (!tui_term_enter(&term)) {
        fprintf(stderr, "cdu: failed to initialize terminal raw mode\n");
        return 1;
    }

    int cols = 80;
    int rows = 24;
    tui_query_size(&cols, &rows);

    tui_state_t st;
    memset(&st, 0, sizeof(st));
    st.cur_dir = CDU_NO_NODE;
    st.sort_key = cfg->sort_key;
    st.sort_desc = (cfg->sort_key != CDU_SORT_NAME);
    st.apparent = cfg->apparent;
    st.si = cfg->si;
    st.read_only = cfg->read_only;
    st.imported = (imported != nullptr);

    cdu_forest_t owned_forest;
    bool owns_forest = false;

    tui_scan_job_t *job = nullptr;
    pthread_t scan_tid;
    bool scan_thread_started = false;
    bool scanning = false;
    uint64_t start_ms = monotonic_ms();
    const char *scan_label = (cfg->path_count > 0 && cfg->paths[0] != nullptr) ? cfg->paths[0] : ".";

    if (imported != nullptr) {
        st.forest = imported;
        if (imported->root_count > 0) {
            st.cur_dir = imported->roots[0];
        }
        tui_state_refresh(&st, CDU_NO_NODE);
    } else {
        void *job_raw = nullptr;
        if (posix_memalign(&job_raw, CDU_CACHE_LINE, sizeof(tui_scan_job_t)) != 0 ||
            job_raw == nullptr) {
            tui_term_restore(&term);
            fprintf(stderr, "cdu: out of memory\n");
            return 1;
        }
        memset(job_raw, 0, sizeof(tui_scan_job_t));
        job = (tui_scan_job_t *)job_raw;
        job->cfg = cfg;
        cdu_forest_init(&job->forest);
        cdu_progress_init(&job->progress);
        atomic_init(&job->finished, false);
        if (pthread_create(&scan_tid, nullptr, tui_scan_worker, job) != 0) {
            cdu_forest_destroy(&job->forest);
            free(job);
            tui_term_restore(&term);
            fprintf(stderr, "cdu: failed to start background scan thread\n");
            return 1;
        }
        scan_thread_started = true;
        scanning = true;
    }

    cdu_buf_t frame;
    cdu_buf_init(&frame);
    (void)cdu_buf_reserve(&frame, 32768);

    bool dirty = true;
    bool quit = false;
    int exit_code = 0;

    while (!quit && !g_tui_stop) {
        if (g_tui_winch) {
            g_tui_winch = 0;
            tui_query_size(&cols, &rows);
            tui_clamp_scroll(&st, rows);
            dirty = true;
        }

        if (scanning && job != nullptr &&
            atomic_load_explicit(&job->progress.done, memory_order_acquire) &&
            atomic_load_explicit(&job->finished, memory_order_acquire)) {
            (void)pthread_join(scan_tid, nullptr);
            scan_thread_started = false;
            scanning = false;
            owned_forest = job->forest;
            owns_forest = true;
            if (job->rc != 0 && owned_forest.root_count == 0) {
                exit_code = job->rc;
            }
            free(job);
            job = nullptr;
            st.forest = &owned_forest;
            if (owned_forest.root_count > 0) {
                st.cur_dir = owned_forest.roots[0];
            }
            tui_state_refresh(&st, CDU_NO_NODE);
            dirty = true;
        }

        if (dirty) {
            tui_clamp_scroll(&st, rows);
            tui_render(&frame, &st, job != nullptr ? &job->progress : nullptr, scan_label, scanning,
                       start_ms, cols, rows);
            if (frame.len > 0) {
                write_all_fd(STDOUT_FILENO, frame.data, frame.len);
            }
            dirty = false;
        }

        struct pollfd pfd = {.fd = STDIN_FILENO, .events = POLLIN, .revents = 0};
        int timeout_ms = scanning ? 50 : 200;
        int pr = poll(&pfd, 1, timeout_ms);
        if (pr < 0) {
            if (errno == EINTR) {
                continue;
            }
            break;
        }
        if (pr == 0) {
            if (scanning) {
                dirty = true;
            }
            continue;
        }
        if (pfd.revents & (POLLHUP | POLLERR | POLLNVAL)) {
            break;
        }
        if (!(pfd.revents & POLLIN)) {
            continue;
        }

        tui_key_t key = decode_key_from_stdin();
        if (key.kind == KEY_NONE) {
            continue;
        }

        // Ctrl-C always quits immediately
        if (key.kind == KEY_CHAR && key.ch == 0x03U) {
            quit = true;
            break;
        }

        // Delete / Trash confirmation modal captures the next key exclusively
        if (st.confirm_delete || st.confirm_trash) {
            bool is_trash = st.confirm_trash;
            if (key.kind == KEY_CHAR && key.ch == 'y') {
                char err_msg[128] = "";
                if (is_trash) {
                    if (cdu_tui_trash_entry(cfg, st.forest, st.confirm_target, err_msg,
                                            sizeof(err_msg)) == 0) {
                        snprintf(st.status, sizeof(st.status), "moved to trash");
                    } else {
                        snprintf(st.status, sizeof(st.status), "%s", err_msg);
                    }
                } else {
                    if (tui_delete_entry(cfg, st.forest, st.confirm_target, err_msg,
                                         sizeof(err_msg)) == 0) {
                        snprintf(st.status, sizeof(st.status), "deleted entry");
                    } else {
                        snprintf(st.status, sizeof(st.status), "%s", err_msg);
                    }
                }
                st.confirm_delete = false;
                st.confirm_trash = false;
                st.confirm_target = CDU_NO_NODE;
                tui_state_refresh(&st, CDU_NO_NODE);
            } else {
                st.confirm_delete = false;
                st.confirm_trash = false;
                st.confirm_target = CDU_NO_NODE;
                snprintf(st.status, sizeof(st.status),
                         is_trash ? "trash cancelled" : "delete cancelled");
            }
            dirty = true;
            continue;
        }

        if (st.show_help) {
            if (key.kind == KEY_CHAR && (key.ch == 'q' || key.ch == 'Q')) {
                quit = true;
                break;
            }
            st.show_help = false;
            dirty = true;
            continue;
        }

        if (key.kind == KEY_ESC || (key.kind == KEY_CHAR && (key.ch == 'q' || key.ch == 'Q'))) {
            quit = true;
            break;
        }

        st.status[0] = '\0';

        if (key.kind == KEY_CHAR && key.ch == '?') {
            st.show_help = !st.show_help;
            dirty = true;
            continue;
        }

        if (key.kind == KEY_CHAR && key.ch == 'a') {
            st.apparent = !st.apparent;
            if (!scanning) {
                tui_state_refresh(&st, CDU_NO_NODE);
            }
            dirty = true;
            continue;
        }

        if (key.kind == KEY_CHAR && (key.ch == 's' || key.ch == 'n' || key.ch == 'c' || key.ch == 'C')) {
            cdu_sort_key_t wanted =
                (key.ch == 'n') ? CDU_SORT_NAME
                                : ((key.ch == 'c' || key.ch == 'C') ? CDU_SORT_COUNT : CDU_SORT_SIZE);
            if (st.sort_key == wanted) {
                st.sort_desc = !st.sort_desc;
            } else {
                st.sort_key = wanted;
                st.sort_desc = (wanted != CDU_SORT_NAME);
            }
            if (!scanning) {
                tui_state_refresh(&st, CDU_NO_NODE);
            }
            dirty = true;
            continue;
        }

        if (scanning) {
            if (key.kind == KEY_CHAR && (key.ch == 'd' || key.ch == 't')) {
                snprintf(st.status, sizeof(st.status),
                         key.ch == 't' ? "trash unavailable while scanning"
                                       : "delete unavailable while scanning");
                dirty = true;
            }
            continue;
        }

        size_t total_rows = st.row_count + (st.has_parent_row ? 1 : 0);
        int list_h = rows - 3;
        if (list_h < 1) {
            list_h = 1;
        }

        if (key.kind == KEY_DOWN || (key.kind == KEY_CHAR && key.ch == 'j')) {
            if (total_rows > 0 && st.cursor + 1 < total_rows) {
                st.cursor++;
                dirty = true;
            }
        } else if (key.kind == KEY_UP || (key.kind == KEY_CHAR && key.ch == 'k')) {
            if (st.cursor > 0) {
                st.cursor--;
                dirty = true;
            }
        } else if (key.kind == KEY_HOME || (key.kind == KEY_CHAR && key.ch == 'g')) {
            st.cursor = 0;
            dirty = true;
        } else if (key.kind == KEY_END || (key.kind == KEY_CHAR && key.ch == 'G')) {
            if (total_rows > 0) {
                st.cursor = total_rows - 1;
                dirty = true;
            }
        } else if (key.kind == KEY_PGDN) {
            if (total_rows > 0) {
                size_t step = (size_t)list_h;
                st.cursor = (st.cursor + step < total_rows) ? (st.cursor + step) : (total_rows - 1);
                dirty = true;
            }
        } else if (key.kind == KEY_PGUP) {
            size_t step = (size_t)list_h;
            st.cursor = (st.cursor >= step) ? (st.cursor - step) : 0;
            dirty = true;
        } else if (key.kind == KEY_ENTER || key.kind == KEY_RIGHT ||
                   (key.kind == KEY_CHAR && key.ch == 'l')) {
            if (st.has_parent_row && st.cursor == 0) {
                uint32_t old_dir = st.cur_dir;
                st.cur_dir = st.forest->nodes[st.cur_dir].parent;
                st.cursor = 0;
                st.scroll = 0;
                tui_state_refresh(&st, old_dir);
                dirty = true;
            } else if (total_rows > 0) {
                size_t idx = st.has_parent_row ? (st.cursor - 1) : st.cursor;
                if (idx < st.row_count) {
                    uint32_t target = st.rows[idx];
                    if (st.forest->nodes[target].kind == CDU_NODE_DIR) {
                        st.cur_dir = target;
                        st.cursor = 0;
                        st.scroll = 0;
                        tui_state_refresh(&st, CDU_NO_NODE);
                        dirty = true;
                    }
                }
            }
        } else if (key.kind == KEY_BACKSPACE || key.kind == KEY_LEFT ||
                   (key.kind == KEY_CHAR && key.ch == 'h')) {
            if (st.cur_dir != CDU_NO_NODE && st.forest->nodes[st.cur_dir].parent != CDU_NO_NODE) {
                uint32_t old_dir = st.cur_dir;
                st.cur_dir = st.forest->nodes[st.cur_dir].parent;
                st.cursor = 0;
                st.scroll = 0;
                tui_state_refresh(&st, old_dir);
                dirty = true;
            }
        } else if (key.kind == KEY_CHAR && (key.ch == 'd' || key.ch == 't')) {
            bool is_trash = (key.ch == 't');
            if (st.read_only || st.imported) {
                snprintf(st.status, sizeof(st.status),
                         is_trash ? "trash disabled (read-only)" : "delete disabled (read-only)");
                dirty = true;
            } else if (rows < 4 || cols < 24) {
                snprintf(st.status, sizeof(st.status),
                         is_trash ? "terminal too small for trash confirmation"
                                  : "terminal too small for delete confirmation");
                dirty = true;
            } else if (st.has_parent_row && st.cursor == 0) {
                snprintf(st.status, sizeof(st.status),
                         is_trash ? "cannot trash parent entry" : "cannot delete parent entry");
                dirty = true;
            } else if (total_rows > 0) {
                size_t idx = st.has_parent_row ? (st.cursor - 1) : st.cursor;
                if (idx < st.row_count) {
                    uint32_t target = st.rows[idx];
                    const cdu_node_t *tn = &st.forest->nodes[target];
                    if ((tn->flags & CDU_NF_ROOT) || tn->parent == CDU_NO_NODE) {
                        snprintf(st.status, sizeof(st.status),
                                 is_trash ? "cannot trash root directory"
                                          : "cannot delete root directory");
                    } else {
                        st.confirm_delete = !is_trash;
                        st.confirm_trash = is_trash;
                        st.confirm_target = target;
                    }
                    dirty = true;
                }
            }
        }
    }

    // Restore terminal immediately before waiting for any background scan thread
    if (scan_thread_started && job != nullptr) {
        atomic_store_explicit(&job->progress.cancel, true, memory_order_release);
    }
    tui_term_restore(&term);

    if (scan_thread_started && job != nullptr) {
        // Wait up to 10 ms for clean join so q/Esc exits within <= 12 ms
        bool joined = false;
        for (int i = 0; i < 10; ++i) {
            if (atomic_load_explicit(&job->finished, memory_order_acquire)) {
                (void)pthread_join(scan_tid, nullptr);
                joined = true;
                break;
            }
            struct timespec ts = {.tv_sec = 0, .tv_nsec = 1000000L}; // 1 ms
            (void)nanosleep(&ts, nullptr);
        }
        if (!joined) {
#if CDU_FAST_EXIT_ALLOWED
            // Production fast exit guarantees <= 12 ms even if worker is wedged in kernel openat
            _exit(0);
#else
            (void)pthread_join(scan_tid, nullptr);
#endif
        }
        cdu_forest_destroy(&job->forest);
        free(job);
    }

    cdu_buf_destroy(&frame);
    free(st.rows);
    if (owns_forest) {
        cdu_forest_destroy(&owned_forest);
    }

    return exit_code;
}
