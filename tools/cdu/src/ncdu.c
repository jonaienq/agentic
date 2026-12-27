#include "ncdu.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

constexpr size_t NCDU_FLUSH_THRESHOLD = 65536;
constexpr size_t NCDU_MAX_IMPORT_BYTES = 268435456; // 256 MiB cap
constexpr size_t NCDU_MAX_NESTING = 8192;

static const char NCDU_HEX[16] = {'0', '1', '2', '3', '4', '5', '6', '7',
                                  '8', '9', 'a', 'b', 'c', 'd', 'e', 'f'};

// ---------------------------------------------------------------------------
// Buffered raw fd writer for ncdu JSON v1 export
// ---------------------------------------------------------------------------

typedef struct {
    cdu_buf_t buf;
    int fd;
    bool close_fd;
    bool err;
    int err_no;
} ncdu_writer_t;

static bool ncdu_writer_flush(ncdu_writer_t *w) {
    if (w->err) {
        w->buf.len = 0;
        return false;
    }
    size_t off = 0;
    while (off < w->buf.len) {
        ssize_t n = write(w->fd, w->buf.data + off, w->buf.len - off);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            w->err = true;
            w->err_no = errno;
            w->buf.len = 0;
            return false;
        }
        if (n == 0) {
            w->err = true;
            w->err_no = EIO;
            w->buf.len = 0;
            return false;
        }
        off += (size_t)n;
    }
    w->buf.len = 0;
    return true;
}

static inline void ncdu_writer_maybe_flush(ncdu_writer_t *w) {
    if (CDU_UNLIKELY(w->buf.len >= NCDU_FLUSH_THRESHOLD)) {
        (void)ncdu_writer_flush(w);
    }
}

// Raw-byte JSON string encoder matching ncdu 2.9.2:
// Escapes ONLY `"`, `\`, and control bytes 0x00..0x1F as \u00XX.
// Writes bytes 0x80..0xFF raw so non-UTF-8 filesystem names round-trip losslessly.
static void ncdu_append_raw_str(cdu_buf_t *b, const char *s, size_t len) {
    const unsigned char *p = (const unsigned char *)s;
    (void)cdu_buf_reserve(b, len + 8);
    (void)cdu_buf_append_ch(b, '"');
    for (size_t i = 0; i < len; ++i) {
        unsigned char c = p[i];
        if (c == '"' || c == '\\') {
            char pair[2] = {'\\', (char)c};
            (void)cdu_buf_append(b, pair, 2);
        } else if (c < 0x20U) {
            char uesc[6] = {'\\', 'u', '0', '0', NCDU_HEX[c >> 4U], NCDU_HEX[c & 0x0FU]};
            (void)cdu_buf_append(b, uesc, 6);
        } else {
            (void)cdu_buf_append_ch(b, (char)c);
        }
    }
    (void)cdu_buf_append_ch(b, '"');
}

static void ncdu_append_entry_obj(cdu_buf_t *b, const cdu_forest_t *f, uint32_t idx,
                                  const char *name_override, size_t name_override_len) {
    const cdu_node_t *n = &f->nodes[idx];
    const char *nptr = name_override != nullptr
                           ? name_override
                           : (f->names != nullptr ? (f->names + n->name_off) : "");
    size_t nlen = name_override != nullptr ? name_override_len
                                           : (f->names != nullptr ? (size_t)n->name_len : 0u);

    (void)cdu_buf_append_str(b, "{\"name\":");
    ncdu_append_raw_str(b, nptr, nlen);

    if (n->apparent_bytes > 0) {
        (void)cdu_buf_append_str(b, ",\"asize\":");
        (void)cdu_buf_append_u64(b, n->apparent_bytes);
    }
    if (n->disk_bytes > 0) {
        (void)cdu_buf_append_str(b, ",\"dsize\":");
        (void)cdu_buf_append_u64(b, n->disk_bytes);
    }
    if (n->mtime > 0) {
        (void)cdu_buf_append_str(b, ",\"mtime\":");
        (void)cdu_buf_append_i64(b, n->mtime);
    }

    if (n->kind == CDU_NODE_DIR) {
        if ((n->flags & CDU_NF_ROOT) || n->dev != 0) {
            (void)cdu_buf_append_str(b, ",\"dev\":");
            (void)cdu_buf_append_u64(b, n->dev);
        }
        if (n->ino != 0) {
            (void)cdu_buf_append_str(b, ",\"ino\":");
            (void)cdu_buf_append_u64(b, n->ino);
        }
    } else {
        if (n->ino != 0) {
            (void)cdu_buf_append_str(b, ",\"ino\":");
            (void)cdu_buf_append_u64(b, n->ino);
        }
        if (n->flags & CDU_NF_HARDLINK) {
            (void)cdu_buf_append_str(b, ",\"hlnkc\":true");
        }
        if (n->kind != CDU_NODE_FILE) {
            (void)cdu_buf_append_str(b, ",\"notreg\":true");
        }
        if (n->kind == CDU_NODE_SYMLINK) {
            (void)cdu_buf_append_str(b, ",\"symlink\":true");
        }
    }

    if (n->flags & CDU_NF_ERROR) {
        (void)cdu_buf_append_str(b, ",\"read_error\":true");
    }
    if (n->flags & CDU_NF_EXCLUDED) {
        (void)cdu_buf_append_str(b, ",\"excluded\":\"pattern\"");
    }
    (void)cdu_buf_append_ch(b, '}');
}

static bool ncdu_export_subtree(ncdu_writer_t *w, const cdu_forest_t *f, uint32_t root_idx) {
    const cdu_node_t *rn = &f->nodes[root_idx];
    if (rn->kind != CDU_NODE_DIR) {
        ncdu_append_entry_obj(&w->buf, f, root_idx, nullptr, 0);
        ncdu_writer_maybe_flush(w);
        return !w->err;
    }

    size_t cap = 128;
    uint32_t *stack = malloc(cap * sizeof(uint32_t));
    if (stack == nullptr) {
        w->err = true;
        w->err_no = ENOMEM;
        return false;
    }

    (void)cdu_buf_append_ch(&w->buf, '[');
    ncdu_append_entry_obj(&w->buf, f, root_idx, nullptr, 0);
    ncdu_writer_maybe_flush(w);

    size_t sp = 0;
    stack[sp++] = rn->first_child;

    while (sp > 0 && !w->err) {
        uint32_t cur = stack[sp - 1];
        if (cur == CDU_NO_NODE) {
            (void)cdu_buf_append_ch(&w->buf, ']');
            sp--;
            ncdu_writer_maybe_flush(w);
            continue;
        }
        const cdu_node_t *cn = &f->nodes[cur];
        stack[sp - 1] = cn->next_sibling;

        (void)cdu_buf_append_ch(&w->buf, ',');
        if (cn->kind == CDU_NODE_DIR) {
            (void)cdu_buf_append_ch(&w->buf, '[');
            ncdu_append_entry_obj(&w->buf, f, cur, nullptr, 0);
            if (sp == cap) {
                size_t nc = cap * 2;
                uint32_t *ns = realloc(stack, nc * sizeof(uint32_t));
                if (ns == nullptr) {
                    free(stack);
                    w->err = true;
                    w->err_no = ENOMEM;
                    return false;
                }
                stack = ns;
                cap = nc;
            }
            stack[sp++] = cn->first_child;
        } else {
            ncdu_append_entry_obj(&w->buf, f, cur, nullptr, 0);
        }
        ncdu_writer_maybe_flush(w);
    }

    free(stack);
    return !w->err;
}

static void split_single_file_root(const char *raw, size_t len, size_t *parent_len,
                                   size_t *leaf_start, size_t *leaf_len) {
    size_t end = len;
    while (end > 0 && raw[end - 1] == '/') {
        end--;
    }
    size_t start = end;
    while (start > 0 && raw[start - 1] != '/') {
        start--;
    }
    if (start == 0) {
        *parent_len = 0;
    } else {
        size_t pe = start - 1;
        while (pe > 0 && raw[pe - 1] == '/') {
            pe--;
        }
        *parent_len = (pe == 0) ? 1 : pe;
    }
    *leaf_start = start;
    *leaf_len = (end > start) ? (end - start) : len;
}

int cdu_ncdu_validate_export_path(const char *path) {
    if (path == nullptr) {
        return 1;
    }
    if (strcmp(path, "-") == 0) {
        return 0;
    }
    size_t len = strlen(path);
    if (len == 0) {
        fprintf(stderr, "cdu: cannot open '%s' for export: %s\n", path, strerror(ENOENT));
        return 1;
    }
    if (path[len - 1] == '/') {
        fprintf(stderr, "cdu: cannot open '%s' for export: %s\n", path, strerror(EISDIR));
        return 1;
    }

    struct stat st;
    if (stat(path, &st) == 0) {
        if (S_ISDIR(st.st_mode)) {
            fprintf(stderr, "cdu: cannot open '%s' for export: %s\n", path, strerror(EISDIR));
            return 1;
        }
        if (S_ISREG(st.st_mode)) {
            int fd = open(path, O_WRONLY | O_CLOEXEC);
            if (fd < 0) {
                fprintf(stderr, "cdu: cannot open '%s' for export: %s\n", path, strerror(errno));
                return 1;
            }
            (void)close(fd);
            return 0;
        }
        if (access(path, W_OK) != 0) {
            fprintf(stderr, "cdu: cannot open '%s' for export: %s\n", path, strerror(errno));
            return 1;
        }
        return 0;
    }

    if (errno != ENOENT) {
        fprintf(stderr, "cdu: cannot open '%s' for export: %s\n", path, strerror(errno));
        return 1;
    }

    // Destination does not exist yet: verify its parent directory exists and is writable.
    const char *slash = strrchr(path, '/');
    char parent_stack[4096];
    char *parent_heap = nullptr;
    const char *parent = ".";
    if (slash != nullptr) {
        size_t plen = (slash == path) ? 1u : (size_t)(slash - path);
        if (plen < sizeof(parent_stack)) {
            memcpy(parent_stack, path, plen);
            parent_stack[plen] = '\0';
            parent = parent_stack;
        } else {
            parent_heap = malloc(plen + 1u);
            if (parent_heap == nullptr) {
                fprintf(stderr, "cdu: cannot open '%s' for export: %s\n", path, strerror(ENOMEM));
                return 1;
            }
            memcpy(parent_heap, path, plen);
            parent_heap[plen] = '\0';
            parent = parent_heap;
        }
    }

    int err = 0;
    struct stat pst;
    if (stat(parent, &pst) != 0) {
        err = errno;
    } else if (!S_ISDIR(pst.st_mode)) {
        err = ENOTDIR;
    } else if (access(parent, W_OK | X_OK) != 0) {
        err = errno;
    }
    free(parent_heap);

    if (err != 0) {
        fprintf(stderr, "cdu: cannot open '%s' for export: %s\n", path, strerror(err));
        return 1;
    }
    return 0;
}

int cdu_ncdu_export(const cdu_config_t *cfg, const cdu_forest_t *f, const char *path) {
    (void)cfg;
    if (path == nullptr || f == nullptr) {
        return 1;
    }

    ncdu_writer_t w = {
        .fd = STDOUT_FILENO,
        .close_fd = false,
        .err = false,
        .err_no = 0,
    };
    cdu_buf_init(&w.buf);
    (void)cdu_buf_reserve(&w.buf, NCDU_FLUSH_THRESHOLD + 4096);

    if (strcmp(path, "-") != 0) {
        int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
        if (fd < 0) {
            fprintf(stderr, "cdu: cannot open '%s' for export: %s\n", path, strerror(errno));
            cdu_buf_destroy(&w.buf);
            return 1;
        }
        w.fd = fd;
        w.close_fd = true;
    }

    int64_t ts = (int64_t)time(nullptr);
    (void)cdu_buf_append_str(&w.buf, "[1,0,{\"progname\":\"cdu\",\"progver\":\"");
    (void)cdu_buf_append_str(&w.buf, CDU_VERSION);
    (void)cdu_buf_append_str(&w.buf, "\",\"timestamp\":");
    (void)cdu_buf_append_i64(&w.buf, ts);
    (void)cdu_buf_append_str(&w.buf, "},");

    if (f->root_count == 0) {
        (void)cdu_buf_append_str(&w.buf, "[{\"name\":\".\"}]");
    } else if (f->root_count == 1) {
        uint32_t ridx = f->roots[0];
        const cdu_node_t *rn = &f->nodes[ridx];
        if (rn->kind != CDU_NODE_DIR) {
            // ncdu v1 requires top-level entry [3] to be a directory array
            const char *raw = f->names + rn->name_off;
            size_t plen = 0;
            size_t lstart = 0;
            size_t llen = 0;
            split_single_file_root(raw, rn->name_len, &plen, &lstart, &llen);
            (void)cdu_buf_append_str(&w.buf, "[{\"name\":");
            if (plen == 0) {
                (void)cdu_buf_append_str(&w.buf, "\".\"");
            } else {
                ncdu_append_raw_str(&w.buf, raw, plen);
            }
            (void)cdu_buf_append_str(&w.buf, "},");
            ncdu_append_entry_obj(&w.buf, f, ridx, raw + lstart, llen);
            (void)cdu_buf_append_ch(&w.buf, ']');
        } else {
            (void)ncdu_export_subtree(&w, f, ridx);
        }
    } else {
        (void)cdu_buf_append_str(&w.buf, "[{\"name\":\".\"}");
        for (uint32_t r = 0; r < f->root_count && !w.err; ++r) {
            (void)cdu_buf_append_ch(&w.buf, ',');
            (void)ncdu_export_subtree(&w, f, f->roots[r]);
        }
        (void)cdu_buf_append_ch(&w.buf, ']');
    }

    (void)cdu_buf_append_str(&w.buf, "]\n");
    (void)ncdu_writer_flush(&w);
    cdu_buf_destroy(&w.buf);

    if (w.close_fd) {
        if (close(w.fd) != 0 && !w.err) {
            w.err = true;
            w.err_no = errno;
        }
    }
    if (w.err) {
        fprintf(stderr, "cdu: ncdu export write error on '%s': %s\n", path, strerror(w.err_no));
        return 1;
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Iterative zero-recursion ncdu JSON v1 importer
// ---------------------------------------------------------------------------

typedef struct {
    const unsigned char *data;
    size_t len;
    size_t pos;
    const char *err;
} jparse_t;

static inline bool j_is_ws(unsigned char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

static void j_skip_ws(jparse_t *p) {
    while (p->pos < p->len && j_is_ws(p->data[p->pos])) {
        p->pos++;
    }
}

static bool j_fail(jparse_t *p, const char *msg) {
    if (p->err == nullptr) {
        p->err = msg;
    }
    return false;
}

static bool j_expect(jparse_t *p, unsigned char want) {
    j_skip_ws(p);
    if (p->pos >= p->len || p->data[p->pos] != want) {
        return j_fail(p, "unexpected token");
    }
    p->pos++;
    return true;
}

static int j_hex_val(unsigned char c) {
    if (c >= '0' && c <= '9') {
        return (int)(c - '0');
    }
    if (c >= 'a' && c <= 'f') {
        return (int)(c - 'a' + 10);
    }
    if (c >= 'A' && c <= 'F') {
        return (int)(c - 'A' + 10);
    }
    return -1;
}

static bool j_parse_hex4(jparse_t *p, uint32_t *out) {
    if (p->pos + 4 > p->len) {
        return j_fail(p, "truncated \\uXXXX escape");
    }
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) {
        int d = j_hex_val(p->data[p->pos + (size_t)i]);
        if (d < 0) {
            return j_fail(p, "invalid hex digit in \\uXXXX escape");
        }
        v = (v << 4U) | (uint32_t)d;
    }
    p->pos += 4;
    *out = v;
    return true;
}

static bool j_append_utf8_cp(cdu_buf_t *dst, uint32_t cp) {
    char tmp[4];
    size_t n = 0;
    if (cp <= 0x7FU) {
        tmp[0] = (char)cp;
        n = 1;
    } else if (cp <= 0x7FFU) {
        tmp[0] = (char)(0xC0U | (cp >> 6U));
        tmp[1] = (char)(0x80U | (cp & 0x3FU));
        n = 2;
    } else if (cp <= 0xFFFFU) {
        tmp[0] = (char)(0xE0U | (cp >> 12U));
        tmp[1] = (char)(0x80U | ((cp >> 6U) & 0x3FU));
        tmp[2] = (char)(0x80U | (cp & 0x3FU));
        n = 3;
    } else if (cp <= 0x10FFFFU) {
        tmp[0] = (char)(0xF0U | (cp >> 18U));
        tmp[1] = (char)(0x80U | ((cp >> 12U) & 0x3FU));
        tmp[2] = (char)(0x80U | ((cp >> 6U) & 0x3FU));
        tmp[3] = (char)(0x80U | (cp & 0x3FU));
        n = 4;
    } else {
        return false;
    }
    return cdu_buf_append(dst, tmp, n);
}

// Parse JSON string preserving raw 0x80..0xFF bytes verbatim (ncdu raw-byte fidelity).
// If `dst == nullptr`, validates and skips the string without storing bytes.
static bool j_parse_string(jparse_t *p, cdu_buf_t *dst) {
    j_skip_ws(p);
    if (p->pos >= p->len || p->data[p->pos] != '"') {
        return j_fail(p, "expected string");
    }
    p->pos++;
    if (dst != nullptr) {
        dst->len = 0;
    }

    while (p->pos < p->len) {
        unsigned char c = p->data[p->pos++];
        if (c == '"') {
            return true;
        }
        if (c < 0x20U) {
            return j_fail(p, "unescaped control character in string");
        }
        if (c != '\\') {
            if (dst != nullptr && !cdu_buf_append_ch(dst, (char)c)) {
                return j_fail(p, "out of memory");
            }
            continue;
        }
        if (p->pos >= p->len) {
            return j_fail(p, "unterminated escape in string");
        }
        unsigned char esc = p->data[p->pos++];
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
            uint32_t u1 = 0;
            if (!j_parse_hex4(p, &u1)) {
                return false;
            }
            uint32_t cp = u1;
            if (u1 >= 0xD800U && u1 <= 0xDBFFU) {
                // High surrogate: must be followed by low surrogate \uDC00..\uDFFF
                if (p->pos + 2 <= p->len && p->data[p->pos] == '\\' &&
                    p->data[p->pos + 1] == 'u') {
                    p->pos += 2;
                    uint32_t u2 = 0;
                    if (!j_parse_hex4(p, &u2)) {
                        return false;
                    }
                    if (u2 >= 0xDC00U && u2 <= 0xDFFFU) {
                        cp = 0x10000U + (((u1 - 0xD800U) << 10U) | (u2 - 0xDC00U));
                    } else {
                        cp = 0xFFFDU;
                    }
                } else {
                    cp = 0xFFFDU;
                }
            } else if (u1 >= 0xDC00U && u1 <= 0xDFFFU) {
                cp = 0xFFFDU;
            }
            if (dst != nullptr && !j_append_utf8_cp(dst, cp)) {
                return j_fail(p, "out of memory");
            }
            continue;
        }
        default:
            return j_fail(p, "invalid escape sequence in string");
        }
        if (dst != nullptr && !cdu_buf_append_ch(dst, decoded)) {
            return j_fail(p, "out of memory");
        }
    }
    return j_fail(p, "unterminated string");
}

static bool j_parse_u64(jparse_t *p, uint64_t *out) {
    j_skip_ws(p);
    if (p->pos >= p->len) {
        return j_fail(p, "expected unsigned integer");
    }
    unsigned char c = p->data[p->pos];
    if (c < '0' || c > '9') {
        return j_fail(p, "expected unsigned integer");
    }
    uint64_t v = 0;
    if (c == '0') {
        p->pos++;
        if (p->pos < p->len && p->data[p->pos] >= '0' && p->data[p->pos] <= '9') {
            return j_fail(p, "leading zero in JSON number");
        }
    } else {
        while (p->pos < p->len && p->data[p->pos] >= '0' && p->data[p->pos] <= '9') {
            uint64_t d = (uint64_t)(p->data[p->pos++] - '0');
            if (v > (UINT64_MAX - d) / 10ULL) {
                return j_fail(p, "integer overflow");
            }
            v = v * 10ULL + d;
        }
    }
    *out = v;
    return true;
}

static bool j_parse_i64(jparse_t *p, int64_t *out) {
    j_skip_ws(p);
    if (p->pos >= p->len) {
        return j_fail(p, "expected integer");
    }
    bool neg = false;
    if (p->data[p->pos] == '-') {
        neg = true;
        p->pos++;
        if (p->pos >= p->len || p->data[p->pos] < '0' || p->data[p->pos] > '9') {
            return j_fail(p, "expected digit after '-'");
        }
    }
    uint64_t mag = 0;
    if (!j_parse_u64(p, &mag)) {
        return false;
    }
    if (neg) {
        if (mag > (uint64_t)INT64_MAX) {
            *out = INT64_MIN;
        } else {
            *out = -(int64_t)mag;
        }
    } else {
        if (mag > (uint64_t)INT64_MAX) {
            *out = INT64_MAX;
        } else {
            *out = (int64_t)mag;
        }
    }
    return true;
}

static bool j_parse_bool(jparse_t *p, bool *out) {
    j_skip_ws(p);
    if (p->pos + 4 <= p->len && memcmp(p->data + p->pos, "true", 4) == 0) {
        p->pos += 4;
        *out = true;
        return true;
    }
    if (p->pos + 5 <= p->len && memcmp(p->data + p->pos, "false", 5) == 0) {
        p->pos += 5;
        *out = false;
        return true;
    }
    return j_fail(p, "expected boolean");
}

static bool j_skip_number(jparse_t *p) {
    j_skip_ws(p);
    if (p->pos < p->len && p->data[p->pos] == '-') {
        p->pos++;
    }
    if (p->pos >= p->len || p->data[p->pos] < '0' || p->data[p->pos] > '9') {
        return j_fail(p, "invalid number");
    }
    if (p->data[p->pos] == '0') {
        p->pos++;
    } else {
        while (p->pos < p->len && p->data[p->pos] >= '0' && p->data[p->pos] <= '9') {
            p->pos++;
        }
    }
    if (p->pos < p->len && p->data[p->pos] == '.') {
        p->pos++;
        if (p->pos >= p->len || p->data[p->pos] < '0' || p->data[p->pos] > '9') {
            return j_fail(p, "invalid fractional number");
        }
        while (p->pos < p->len && p->data[p->pos] >= '0' && p->data[p->pos] <= '9') {
            p->pos++;
        }
    }
    if (p->pos < p->len && (p->data[p->pos] == 'e' || p->data[p->pos] == 'E')) {
        p->pos++;
        if (p->pos < p->len && (p->data[p->pos] == '+' || p->data[p->pos] == '-')) {
            p->pos++;
        }
        if (p->pos >= p->len || p->data[p->pos] < '0' || p->data[p->pos] > '9') {
            return j_fail(p, "invalid exponent in number");
        }
        while (p->pos < p->len && p->data[p->pos] >= '0' && p->data[p->pos] <= '9') {
            p->pos++;
        }
    }
    return true;
}

// Iterative JSON value skipper (safe against deeply nested arbitrary JSON)
static bool j_skip_value(jparse_t *p) {
    enum : uint8_t {
        SKIP_OBJ_FIRST = 0,
        SKIP_OBJ_NEXT = 1,
        SKIP_ARR_FIRST = 2,
        SKIP_ARR_NEXT = 3,
    };
    uint8_t stack_buf[256];
    uint8_t *stack = stack_buf;
    size_t cap = sizeof(stack_buf);
    size_t sp = 0;
    bool heap_stack = false;
    bool ok = true;

    for (;;) {
        // Parse one JSON value
        j_skip_ws(p);
        if (p->pos >= p->len) {
            ok = j_fail(p, "unexpected end of input");
            break;
        }
        unsigned char c = p->data[p->pos];
        if (c == '"') {
            if (!j_parse_string(p, nullptr)) {
                ok = false;
                break;
            }
        } else if (c == '{') {
            p->pos++;
            j_skip_ws(p);
            if (p->pos < p->len && p->data[p->pos] == '}') {
                p->pos++;
            } else {
                if (sp >= NCDU_MAX_NESTING) {
                    ok = j_fail(p, "JSON nesting too deep");
                    break;
                }
                if (sp == cap) {
                    size_t nc = cap * 2;
                    uint8_t *ns = heap_stack ? realloc(stack, nc) : malloc(nc);
                    if (ns == nullptr) {
                        ok = j_fail(p, "out of memory");
                        break;
                    }
                    if (!heap_stack) {
                        memcpy(ns, stack, sp);
                        heap_stack = true;
                    }
                    stack = ns;
                    cap = nc;
                }
                stack[sp++] = SKIP_OBJ_FIRST;
                if (!j_parse_string(p, nullptr) || !j_expect(p, ':')) {
                    ok = false;
                    break;
                }
                stack[sp - 1] = SKIP_OBJ_NEXT;
                continue;
            }
        } else if (c == '[') {
            p->pos++;
            j_skip_ws(p);
            if (p->pos < p->len && p->data[p->pos] == ']') {
                p->pos++;
            } else {
                if (sp >= NCDU_MAX_NESTING) {
                    ok = j_fail(p, "JSON nesting too deep");
                    break;
                }
                if (sp == cap) {
                    size_t nc = cap * 2;
                    uint8_t *ns = heap_stack ? realloc(stack, nc) : malloc(nc);
                    if (ns == nullptr) {
                        ok = j_fail(p, "out of memory");
                        break;
                    }
                    if (!heap_stack) {
                        memcpy(ns, stack, sp);
                        heap_stack = true;
                    }
                    stack = ns;
                    cap = nc;
                }
                stack[sp++] = SKIP_ARR_NEXT;
                continue;
            }
        } else if (c == 't') {
            if (p->pos + 4 <= p->len && memcmp(p->data + p->pos, "true", 4) == 0) {
                p->pos += 4;
            } else {
                ok = j_fail(p, "invalid literal");
                break;
            }
        } else if (c == 'f') {
            if (p->pos + 5 <= p->len && memcmp(p->data + p->pos, "false", 5) == 0) {
                p->pos += 5;
            } else {
                ok = j_fail(p, "invalid literal");
                break;
            }
        } else if (c == 'n') {
            if (p->pos + 4 <= p->len && memcmp(p->data + p->pos, "null", 4) == 0) {
                p->pos += 4;
            } else {
                ok = j_fail(p, "invalid literal");
                break;
            }
        } else if (c == '-' || (c >= '0' && c <= '9')) {
            if (!j_skip_number(p)) {
                ok = false;
                break;
            }
        } else {
            ok = j_fail(p, "unexpected value token");
            break;
        }

        // Advance enclosing containers
        while (sp > 0) {
            uint8_t state = stack[sp - 1];
            j_skip_ws(p);
            if (p->pos >= p->len) {
                ok = j_fail(p, "unexpected end of input");
                goto done_skip;
            }
            unsigned char sep = p->data[p->pos];
            if (state == SKIP_OBJ_NEXT) {
                if (sep == '}') {
                    p->pos++;
                    sp--;
                    continue;
                }
                if (sep != ',') {
                    ok = j_fail(p, "expected ',' or '}' in object");
                    goto done_skip;
                }
                p->pos++;
                if (!j_parse_string(p, nullptr) || !j_expect(p, ':')) {
                    ok = false;
                    goto done_skip;
                }
                break;
            } else {
                if (sep == ']') {
                    p->pos++;
                    sp--;
                    continue;
                }
                if (sep != ',') {
                    ok = j_fail(p, "expected ',' or ']' in array");
                    goto done_skip;
                }
                p->pos++;
                break;
            }
        }
        if (sp == 0) {
            break;
        }
    }

done_skip:
    if (heap_stack) {
        free(stack);
    }
    return ok;
}

typedef struct {
    cdu_buf_t name;
    cdu_buf_t key_buf;
    cdu_buf_t str_buf;
    uint64_t asize;
    uint64_t dsize;
    uint64_t dev;
    uint64_t ino;
    uint64_t nlink;
    int64_t mtime;
    bool has_dev;
    bool hlnkc;
    bool notreg;
    bool is_symlink;
    bool read_error;
    bool excluded;
} ncdu_meta_t;

static void ncdu_meta_reset(ncdu_meta_t *m) {
    m->name.len = 0;
    m->asize = 0;
    m->dsize = 0;
    m->dev = 0;
    m->ino = 0;
    m->nlink = 1;
    m->mtime = 0;
    m->has_dev = false;
    m->hlnkc = false;
    m->notreg = false;
    m->is_symlink = false;
    m->read_error = false;
    m->excluded = false;
}

static bool key_eq(const cdu_buf_t *k, const char *lit) {
    size_t n = strlen(lit);
    return k->len == n && memcmp(k->data, lit, n) == 0;
}

static bool j_parse_meta_obj(jparse_t *p, ncdu_meta_t *m) {
    ncdu_meta_reset(m);
    if (!j_expect(p, '{')) {
        return false;
    }
    j_skip_ws(p);
    if (p->pos < p->len && p->data[p->pos] == '}') {
        p->pos++;
        return j_fail(p, "entry object missing required \"name\" field");
    }
    for (;;) {
        if (!j_parse_string(p, &m->key_buf) || !j_expect(p, ':')) {
            return false;
        }
        if (key_eq(&m->key_buf, "name")) {
            if (!j_parse_string(p, &m->name)) {
                return false;
            }
        } else if (key_eq(&m->key_buf, "asize")) {
            if (!j_parse_u64(p, &m->asize)) {
                return false;
            }
        } else if (key_eq(&m->key_buf, "dsize")) {
            if (!j_parse_u64(p, &m->dsize)) {
                return false;
            }
        } else if (key_eq(&m->key_buf, "mtime")) {
            if (!j_parse_i64(p, &m->mtime)) {
                return false;
            }
        } else if (key_eq(&m->key_buf, "dev")) {
            if (!j_parse_u64(p, &m->dev)) {
                return false;
            }
            m->has_dev = true;
        } else if (key_eq(&m->key_buf, "ino")) {
            if (!j_parse_u64(p, &m->ino)) {
                return false;
            }
        } else if (key_eq(&m->key_buf, "nlink")) {
            if (!j_parse_u64(p, &m->nlink)) {
                return false;
            }
        } else if (key_eq(&m->key_buf, "hlnkc")) {
            if (!j_parse_bool(p, &m->hlnkc)) {
                return false;
            }
        } else if (key_eq(&m->key_buf, "notreg")) {
            if (!j_parse_bool(p, &m->notreg)) {
                return false;
            }
        } else if (key_eq(&m->key_buf, "symlink")) {
            if (!j_parse_bool(p, &m->is_symlink)) {
                return false;
            }
        } else if (key_eq(&m->key_buf, "mode")) {
            uint64_t mode_val = 0;
            if (!j_parse_u64(p, &mode_val)) {
                return false;
            }
            if ((mode_val & 0xF000ULL) == 0xA000ULL) {
                m->is_symlink = true;
            }
        } else if (key_eq(&m->key_buf, "read_error")) {
            if (!j_parse_bool(p, &m->read_error)) {
                return false;
            }
        } else if (key_eq(&m->key_buf, "excluded")) {
            if (!j_parse_string(p, &m->str_buf)) {
                return false;
            }
            if (m->str_buf.len > 0) {
                m->excluded = true;
            }
        } else {
            if (!j_skip_value(p)) {
                return false;
            }
        }

        j_skip_ws(p);
        if (p->pos < p->len && p->data[p->pos] == '}') {
            p->pos++;
            break;
        }
        if (!j_expect(p, ',')) {
            return false;
        }
    }

    if (m->name.len == 0) {
        return j_fail(p, "empty entry name");
    }
    if (memchr(m->name.data, '\0', m->name.len) != nullptr) {
        return j_fail(p, "NUL byte inside entry name");
    }
    return true;
}

static bool read_import_source(const char *path, cdu_buf_t *out) {
    int fd = STDIN_FILENO;
    bool close_fd = false;
    if (strcmp(path, "-") != 0) {
        fd = open(path, O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            fprintf(stderr, "cdu: cannot open '%s' for import: %s\n", path, strerror(errno));
            return false;
        }
        close_fd = true;
    }

    bool checked_first = false;
    char chunk[65536];
    for (;;) {
        ssize_t n = read(fd, chunk, sizeof(chunk));
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            fprintf(stderr, "cdu: read error on '%s': %s\n", path, strerror(errno));
            if (close_fd) {
                (void)close(fd);
            }
            return false;
        }
        if (n == 0) {
            break;
        }
        size_t un = (size_t)n;
        if (!checked_first) {
            for (size_t i = 0; i < un; ++i) {
                unsigned char c = (unsigned char)chunk[i];
                if (!j_is_ws(c)) {
                    checked_first = true;
                    if (c != '[') {
                        fprintf(stderr,
                                "cdu: ncdu import error: expected '[' at start of input\n");
                        if (close_fd) {
                            (void)close(fd);
                        }
                        return false;
                    }
                    break;
                }
            }
        }
        if (out->len + un > NCDU_MAX_IMPORT_BYTES) {
            fprintf(stderr, "cdu: ncdu import error: input exceeds 256 MiB limit\n");
            if (close_fd) {
                (void)close(fd);
            }
            return false;
        }
        if (!cdu_buf_append(out, chunk, un)) {
            fprintf(stderr, "cdu: ncdu import error: out of memory\n");
            if (close_fd) {
                (void)close(fd);
            }
            return false;
        }
    }

    if (close_fd) {
        (void)close(fd);
    }
    if (out->len == 0) {
        fprintf(stderr, "cdu: ncdu import error: empty input\n");
        return false;
    }
    return true;
}

typedef struct {
    uint32_t dir_idx;
    uint64_t dev;
    bool excluded;
} import_frame_t;

static void apply_node_meta(cdu_forest_t *f, uint32_t idx, const ncdu_meta_t *m, uint64_t dev,
                            bool is_root) {
    cdu_node_t *nd = &f->nodes[idx];
    nd->disk_bytes = m->excluded ? 0ULL : m->dsize;
    nd->apparent_bytes = m->excluded ? 0ULL : m->asize;
    nd->dev = dev;
    nd->ino = m->ino;
    nd->mtime = m->mtime;
    uint8_t fl = CDU_NF_NONE;
    if (is_root) {
        fl |= CDU_NF_ROOT;
    }
    if (m->read_error) {
        fl |= CDU_NF_ERROR;
        f->total_errors++;
        f->had_error = true;
    }
    if (m->excluded) {
        fl |= CDU_NF_EXCLUDED;
    }
    if (!m->excluded && nd->kind != CDU_NODE_DIR && (m->hlnkc || m->nlink > 1) && m->ino != 0) {
        fl |= CDU_NF_HARDLINK;
    }
    nd->flags = fl;
}

int cdu_ncdu_import(const char *path, cdu_forest_t *out, bool count_links) {
    if (path == nullptr || out == nullptr) {
        return 1;
    }

    cdu_buf_t raw;
    cdu_buf_init(&raw);
    if (!read_import_source(path, &raw)) {
        cdu_buf_destroy(&raw);
        return 1;
    }

    cdu_forest_init(out);

    jparse_t p = {
        .data = (const unsigned char *)raw.data,
        .len = raw.len,
        .pos = 0,
        .err = nullptr,
    };

    ncdu_meta_t meta;
    cdu_buf_init(&meta.name);
    cdu_buf_init(&meta.key_buf);
    cdu_buf_init(&meta.str_buf);

    import_frame_t *stack = nullptr;
    size_t stack_cap = 0;
    size_t sp = 0;
    bool ok = false;

    uint64_t major_ver = 0;
    uint64_t minor_ver = 0;

    if (!j_expect(&p, '[')) {
        goto fail;
    }
    if (!j_parse_u64(&p, &major_ver)) {
        goto fail;
    }
    if (major_ver != 1ULL) {
        (void)j_fail(&p, "unsupported ncdu major version (expected 1)");
        goto fail;
    }
    if (!j_expect(&p, ',') || !j_parse_u64(&p, &minor_ver) || !j_expect(&p, ',')) {
        goto fail;
    }
    (void)minor_ver;

    j_skip_ws(&p);
    if (p.pos >= p.len || p.data[p.pos] != '{') {
        (void)j_fail(&p, "expected ncdu metadata object");
        goto fail;
    }
    if (!j_skip_value(&p) || !j_expect(&p, ',')) {
        goto fail;
    }

    j_skip_ws(&p);
    if (p.pos >= p.len) {
        (void)j_fail(&p, "unexpected end of input before root entry");
        goto fail;
    }

    if (p.data[p.pos] == '{') {
        // Single-file root object
        if (!j_parse_meta_obj(&p, &meta)) {
            goto fail;
        }
        cdu_node_kind_t rk = meta.is_symlink
                                 ? CDU_NODE_SYMLINK
                                 : (meta.notreg ? CDU_NODE_OTHER : CDU_NODE_FILE);
        uint32_t ridx = cdu_forest_add_node(out, CDU_NO_NODE, meta.name.data, meta.name.len, rk);
        if (ridx == CDU_NO_NODE || !cdu_forest_add_root(out, ridx)) {
            (void)j_fail(&p, "out of memory");
            goto fail;
        }
        apply_node_meta(out, ridx, &meta, meta.dev, true);
    } else if (p.data[p.pos] == '[') {
        p.pos++;
        if (!j_parse_meta_obj(&p, &meta)) {
            goto fail;
        }
        uint32_t ridx =
            cdu_forest_add_node(out, CDU_NO_NODE, meta.name.data, meta.name.len, CDU_NODE_DIR);
        if (ridx == CDU_NO_NODE || !cdu_forest_add_root(out, ridx)) {
            (void)j_fail(&p, "out of memory");
            goto fail;
        }
        apply_node_meta(out, ridx, &meta, meta.dev, true);

        stack_cap = 128;
        stack = malloc(stack_cap * sizeof(import_frame_t));
        if (stack == nullptr) {
            (void)j_fail(&p, "out of memory");
            goto fail;
        }
        stack[sp++] = (import_frame_t){
            .dir_idx = ridx,
            .dev = meta.dev,
            .excluded = meta.excluded,
        };

        while (sp > 0) {
            j_skip_ws(&p);
            if (p.pos < p.len && p.data[p.pos] == ']') {
                p.pos++;
                sp--;
                continue;
            }
            if (!j_expect(&p, ',')) {
                goto fail;
            }
            j_skip_ws(&p);
            if (p.pos >= p.len) {
                (void)j_fail(&p, "unexpected end of input inside directory array");
                goto fail;
            }

            import_frame_t parent = stack[sp - 1];
            if (p.data[p.pos] == '[') {
                if (sp >= NCDU_MAX_NESTING) {
                    (void)j_fail(&p, "directory nesting exceeds maximum depth");
                    goto fail;
                }
                p.pos++;
                if (!j_parse_meta_obj(&p, &meta)) {
                    goto fail;
                }
                uint64_t dev = meta.has_dev ? meta.dev : parent.dev;
                if (parent.excluded) {
                    meta.excluded = true;
                }
                uint32_t cidx = parent.dir_idx;
                if (!parent.excluded) {
                    cidx = cdu_forest_add_node(out, parent.dir_idx, meta.name.data, meta.name.len,
                                               CDU_NODE_DIR);
                    if (cidx == CDU_NO_NODE) {
                        (void)j_fail(&p, "out of memory");
                        goto fail;
                    }
                    apply_node_meta(out, cidx, &meta, dev, false);
                }
                if (sp == stack_cap) {
                    size_t nc = stack_cap * 2;
                    import_frame_t *ns = realloc(stack, nc * sizeof(import_frame_t));
                    if (ns == nullptr) {
                        (void)j_fail(&p, "out of memory");
                        goto fail;
                    }
                    stack = ns;
                    stack_cap = nc;
                }
                stack[sp++] = (import_frame_t){
                    .dir_idx = cidx,
                    .dev = dev,
                    .excluded = meta.excluded,
                };
            } else {
                if (!j_parse_meta_obj(&p, &meta)) {
                    goto fail;
                }
                if (parent.excluded) {
                    continue;
                }
                uint64_t dev = meta.has_dev ? meta.dev : parent.dev;
                cdu_node_kind_t lk = meta.is_symlink
                                         ? CDU_NODE_SYMLINK
                                         : (meta.notreg ? CDU_NODE_OTHER : CDU_NODE_FILE);
                uint32_t cidx =
                    cdu_forest_add_node(out, parent.dir_idx, meta.name.data, meta.name.len, lk);
                if (cidx == CDU_NO_NODE) {
                    (void)j_fail(&p, "out of memory");
                    goto fail;
                }
                apply_node_meta(out, cidx, &meta, dev, false);
            }
        }
    } else {
        (void)j_fail(&p, "expected root directory array or entry object");
        goto fail;
    }

    if (!j_expect(&p, ']')) {
        goto fail;
    }
    j_skip_ws(&p);
    if (p.pos != p.len) {
        (void)j_fail(&p, "trailing data after ncdu document");
        goto fail;
    }

    cdu_forest_finalize(out, count_links);
    ok = true;

fail:
    if (!ok) {
        fprintf(stderr, "cdu: ncdu import error: %s (at byte %zu)\n",
                p.err != nullptr ? p.err : "malformed JSON", p.pos);
        cdu_forest_destroy(out);
    }
    free(stack);
    cdu_buf_destroy(&meta.name);
    cdu_buf_destroy(&meta.key_buf);
    cdu_buf_destroy(&meta.str_buf);
    cdu_buf_destroy(&raw);
    return ok ? 0 : 1;
}
