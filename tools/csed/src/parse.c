#include "csed.h"

#include <ctype.h>
#include <stdio.h>

typedef struct {
    char *name;
    size_t target;
} label_def_t;

typedef struct {
    size_t cmd_idx;
    char *name;
} branch_fixup_t;

typedef struct {
    const char *src;
    size_t len;
    size_t pos;
    csed_prog_t *prog;
    char *err_buf;
    size_t err_cap;

    label_def_t *labels;
    size_t label_count;
    size_t label_cap;

    branch_fixup_t *fixups;
    size_t fixup_count;
    size_t fixup_cap;

    size_t *block_stack;
    size_t block_depth;
    size_t block_cap;
} parser_t;

static void parse_err(parser_t *p, const char *msg) {
    if (p->err_buf != nullptr && p->err_cap > 0 && p->err_buf[0] == '\0') {
        (void)snprintf(p->err_buf, p->err_cap, "%s", msg);
    }
}

static void skip_hspace(parser_t *p) {
    while (p->pos < p->len && (p->src[p->pos] == ' ' || p->src[p->pos] == '\t')) {
        p->pos++;
    }
}

static bool prog_register_regex(csed_prog_t *prog, csed_regex_t *re) {
    if (prog->regex_count == prog->regex_cap) {
        size_t ncap = prog->regex_cap == 0 ? 16 : prog->regex_cap * 2;
        csed_regex_t **nr =
            (csed_regex_t **)realloc(prog->regexes, ncap * sizeof(csed_regex_t *));
        if (nr == nullptr) {
            return false;
        }
        prog->regexes = nr;
        prog->regex_cap = ncap;
    }
    prog->regexes[prog->regex_count++] = re;
    return true;
}

static int prog_register_wfile(parser_t *p, const char *path, size_t path_len) {
    csed_prog_t *prog = p->prog;
    for (size_t i = 0; i < prog->wfile_count; ++i) {
        if (strlen(prog->wfiles[i].path) == path_len &&
            memcmp(prog->wfiles[i].path, path, path_len) == 0) {
            return (int)i;
        }
    }
    if (prog->wfile_count == prog->wfile_cap) {
        size_t ncap = prog->wfile_cap == 0 ? 8 : prog->wfile_cap * 2;
        csed_wfile_t *nw = (csed_wfile_t *)realloc(prog->wfiles, ncap * sizeof(csed_wfile_t));
        if (nw == nullptr) {
            parse_err(p, "out of memory");
            return -1;
        }
        prog->wfiles = nw;
        prog->wfile_cap = ncap;
    }
    char *dup = (char *)malloc(path_len + 1);
    if (dup == nullptr) {
        parse_err(p, "out of memory");
        return -1;
    }
    memcpy(dup, path, path_len);
    dup[path_len] = '\0';
    int idx = (int)prog->wfile_count;
    prog->wfiles[prog->wfile_count].path = dup;
    prog->wfiles[prog->wfile_count].fd = -1;
    prog->wfile_count++;
    return idx;
}

static bool prog_push_cmd(parser_t *p, csed_cmd_t cmd, size_t *out_idx) {
    csed_prog_t *prog = p->prog;
    if (prog->cmd_count == prog->cmd_cap) {
        size_t ncap = prog->cmd_cap == 0 ? 16 : prog->cmd_cap * 2;
        csed_cmd_t *nc = (csed_cmd_t *)realloc(prog->cmds, ncap * sizeof(csed_cmd_t));
        if (nc == nullptr) {
            parse_err(p, "out of memory");
            return false;
        }
        prog->cmds = nc;
        prog->cmd_cap = ncap;
    }
    if (out_idx != nullptr) {
        *out_idx = prog->cmd_count;
    }
    prog->cmds[prog->cmd_count++] = cmd;
    return true;
}

static bool push_label(parser_t *p, const char *name, size_t name_len, size_t target) {
    if (p->label_count == p->label_cap) {
        size_t ncap = p->label_cap == 0 ? 8 : p->label_cap * 2;
        label_def_t *nl = (label_def_t *)realloc(p->labels, ncap * sizeof(label_def_t));
        if (nl == nullptr) {
            parse_err(p, "out of memory");
            return false;
        }
        p->labels = nl;
        p->label_cap = ncap;
    }
    char *dup = (char *)malloc(name_len + 1);
    if (dup == nullptr) {
        parse_err(p, "out of memory");
        return false;
    }
    memcpy(dup, name, name_len);
    dup[name_len] = '\0';
    p->labels[p->label_count].name = dup;
    p->labels[p->label_count].target = target;
    p->label_count++;
    return true;
}

static bool push_fixup(parser_t *p, size_t cmd_idx, const char *name, size_t name_len) {
    if (p->fixup_count == p->fixup_cap) {
        size_t ncap = p->fixup_cap == 0 ? 8 : p->fixup_cap * 2;
        branch_fixup_t *nf = (branch_fixup_t *)realloc(p->fixups, ncap * sizeof(branch_fixup_t));
        if (nf == nullptr) {
            parse_err(p, "out of memory");
            return false;
        }
        p->fixups = nf;
        p->fixup_cap = ncap;
    }
    char *dup = (char *)malloc(name_len + 1);
    if (dup == nullptr) {
        parse_err(p, "out of memory");
        return false;
    }
    memcpy(dup, name, name_len);
    dup[name_len] = '\0';
    p->fixups[p->fixup_count].cmd_idx = cmd_idx;
    p->fixups[p->fixup_count].name = dup;
    p->fixup_count++;
    return true;
}

static bool push_block(parser_t *p, size_t cmd_idx) {
    if (p->block_depth == p->block_cap) {
        size_t ncap = p->block_cap == 0 ? 8 : p->block_cap * 2;
        size_t *nb = (size_t *)realloc(p->block_stack, ncap * sizeof(size_t));
        if (nb == nullptr) {
            parse_err(p, "out of memory");
            return false;
        }
        p->block_stack = nb;
        p->block_cap = ncap;
    }
    p->block_stack[p->block_depth++] = cmd_idx;
    return true;
}

static bool parse_u64(parser_t *p, uint64_t *out) {
    if (p->pos >= p->len || p->src[p->pos] < '0' || p->src[p->pos] > '9') {
        return false;
    }
    uint64_t val = 0;
    while (p->pos < p->len && p->src[p->pos] >= '0' && p->src[p->pos] <= '9') {
        uint64_t d = (uint64_t)(p->src[p->pos] - '0');
        uint64_t next = 0;
        if (ckd_mul(&next, val, 10ULL) || ckd_add(&val, next, d)) {
            val = UINT64_MAX;
        }
        p->pos++;
    }
    *out = val;
    return true;
}

// Scan regex body up to unescaped `delim`, respecting POSIX [...] bracket expressions.
// Unescapes `\<delim>` to `<delim>`, leaves other `\X` intact.
static bool scan_regex_body(parser_t *p, char delim, ag_buf_t *out) {
    bool in_bracket = false;
    bool bracket_first = false;

    while (p->pos < p->len) {
        char c = p->src[p->pos];
        if (c == '\n') {
            parse_err(p, "unterminated regular expression");
            return false;
        }
        if (in_bracket) {
            // Handle POSIX [:...:] / [....] / [=...=] inside [...]
            if (c == '[' && p->pos + 1 < p->len &&
                (p->src[p->pos + 1] == ':' || p->src[p->pos + 1] == '.' ||
                 p->src[p->pos + 1] == '=')) {
                char kind = p->src[p->pos + 1];
                size_t j = p->pos + 2;
                while (j + 1 < p->len && p->src[j] != '\n' &&
                       !(p->src[j] == kind && p->src[j + 1] == ']')) {
                    j++;
                }
                if (j + 1 < p->len && p->src[j] == kind && p->src[j + 1] == ']') {
                    if (!ag_buf_append(out, p->src + p->pos, (j + 2) - p->pos)) {
                        parse_err(p, "out of memory");
                        return false;
                    }
                    p->pos = j + 2;
                    bracket_first = false;
                    continue;
                }
            }
            if (c == ']' && !bracket_first) {
                in_bracket = false;
            } else if (c == '^' && bracket_first && out->len > 0 &&
                       out->data[out->len - 1] == '[') {
                // Keep bracket_first true so [^]...] treats ']' as literal
            } else {
                bracket_first = false;
            }
            if (!ag_buf_append_ch(out, c)) {
                parse_err(p, "out of memory");
                return false;
            }
            p->pos++;
            continue;
        }

        if (c == delim) {
            p->pos++;
            return true;
        }
        if (c == '\\') {
            if (p->pos + 1 >= p->len) {
                parse_err(p, "unterminated regular expression");
                return false;
            }
            char nx = p->src[p->pos + 1];
            if (nx == '\n') {
                parse_err(p, "unterminated regular expression");
                return false;
            }
            if (nx == delim) {
                if (!ag_buf_append_ch(out, delim)) {
                    parse_err(p, "out of memory");
                    return false;
                }
            } else {
                char seq[2] = {'\\', nx};
                if (!ag_buf_append(out, seq, 2)) {
                    parse_err(p, "out of memory");
                    return false;
                }
            }
            p->pos += 2;
            continue;
        }
        if (c == '[') {
            in_bracket = true;
            bracket_first = true;
        }
        if (!ag_buf_append_ch(out, c)) {
            parse_err(p, "out of memory");
            return false;
        }
        p->pos++;
    }
    parse_err(p, "unterminated regular expression");
    return false;
}

static bool parse_address(parser_t *p, bool is_second, csed_addr_t *addr, bool *found) {
    memset(addr, 0, sizeof(*addr));
    *found = false;
    skip_hspace(p);
    if (p->pos >= p->len) {
        return true;
    }

    char c = p->src[p->pos];
    if (is_second && c == '+') {
        p->pos++;
        uint64_t n = 0;
        if (!parse_u64(p, &n)) {
            parse_err(p, "expected number after '+' in address");
            return false;
        }
        addr->kind = CSED_ADDR_REL_PLUS;
        addr->line = n;
        *found = true;
        return true;
    }
    if (is_second && c == '~') {
        p->pos++;
        uint64_t n = 0;
        if (!parse_u64(p, &n)) {
            parse_err(p, "expected number after '~' in address");
            return false;
        }
        addr->kind = CSED_ADDR_REL_TILDE;
        addr->line = n;
        *found = true;
        return true;
    }
    if (c >= '0' && c <= '9') {
        uint64_t n = 0;
        (void)parse_u64(p, &n);
        if (p->pos < p->len && p->src[p->pos] == '~') {
            p->pos++;
            uint64_t step = 0;
            if (!parse_u64(p, &step)) {
                parse_err(p, "expected step number after '~'");
                return false;
            }
            addr->kind = CSED_ADDR_STEP;
            addr->line = n;
            addr->step = step;
        } else {
            addr->kind = CSED_ADDR_LINE;
            addr->line = n;
        }
        *found = true;
        return true;
    }
    if (c == '$') {
        p->pos++;
        addr->kind = CSED_ADDR_LAST;
        p->prog->uses_dollar = true;
        *found = true;
        return true;
    }
    if (c == '/' || c == '\\') {
        char delim = '/';
        if (c == '\\') {
            if (p->pos + 1 >= p->len || p->src[p->pos + 1] == '\n') {
                parse_err(p, "missing delimiter after '\\' in address");
                return false;
            }
            delim = p->src[p->pos + 1];
            p->pos += 2;
        } else {
            p->pos++;
        }

        ag_buf_t pat;
        ag_buf_init(&pat);
        if (!scan_regex_body(p, delim, &pat)) {
            ag_buf_destroy(&pat);
            return false;
        }

        csed_re_opts_t ropts = {
            .extended = p->prog->extended,
            .icase = false,
            .multiline = false,
        };
        // GNU address regex flags: I (case-insensitive), M (multiline).
        // Note: lowercase 'i' is the insert command, NOT a flag!
        while (p->pos < p->len) {
            char fl = p->src[p->pos];
            if (fl == 'I') {
                ropts.icase = true;
                p->pos++;
            } else if (fl == 'M') {
                ropts.multiline = true;
                p->pos++;
            } else {
                break;
            }
        }

        addr->kind = CSED_ADDR_REGEX;
        if (pat.len == 0) {
            addr->empty_re = true;
            addr->re = nullptr;
        } else {
            csed_regex_t *re =
                csed_regex_compile(pat.data, pat.len, ropts, p->err_buf, p->err_cap);
            if (re == nullptr) {
                ag_buf_destroy(&pat);
                return false;
            }
            if (!prog_register_regex(p->prog, re)) {
                csed_regex_destroy(re);
                ag_buf_destroy(&pat);
                parse_err(p, "out of memory");
                return false;
            }
            addr->re = re;
        }
        ag_buf_destroy(&pat);
        *found = true;
        return true;
    }
    return true;
}

static bool push_rseg(csed_rseg_t **segs, size_t *count, size_t *cap, csed_rseg_t seg) {
    if (*count == *cap) {
        size_t ncap = *cap == 0 ? 8 : (*cap * 2);
        csed_rseg_t *ns = (csed_rseg_t *)realloc(*segs, ncap * sizeof(csed_rseg_t));
        if (ns == nullptr) {
            return false;
        }
        *segs = ns;
        *cap = ncap;
    }
    (*segs)[(*count)++] = seg;
    return true;
}

static bool flush_lit_seg(ag_buf_t *lit, size_t *cur_start, csed_rseg_t **segs, size_t *seg_count,
                          size_t *seg_cap) {
    if (lit->len > *cur_start) {
        csed_rseg_t s = {
            .kind = CSED_RSEG_LIT,
            .off = *cur_start,
            .len = lit->len - *cur_start,
            .grp = 0,
        };
        if (!push_rseg(segs, seg_count, seg_cap, s)) {
            return false;
        }
        *cur_start = lit->len;
    }
    return true;
}

static bool parse_subst_cmd(parser_t *p, csed_cmd_t *cmd) {
    if (p->pos >= p->len) {
        parse_err(p, "unterminated 's' command");
        return false;
    }
    char delim = p->src[p->pos];
    if (delim == '\n' || delim == '\\') {
        parse_err(p, "invalid delimiter for 's' command");
        return false;
    }
    p->pos++;

    ag_buf_t pat;
    ag_buf_init(&pat);
    if (!scan_regex_body(p, delim, &pat)) {
        ag_buf_destroy(&pat);
        return false;
    }

    // Parse replacement up to unescaped delim
    ag_buf_t lit;
    ag_buf_init(&lit);
    csed_rseg_t *segs = nullptr;
    size_t seg_count = 0;
    size_t seg_cap = 0;
    size_t cur_lit_start = 0;
    bool has_special = false;
    bool closed = false;

    while (p->pos < p->len) {
        char c = p->src[p->pos];
        if (c == delim) {
            p->pos++;
            closed = true;
            break;
        }
        if (c == '\n') {
            parse_err(p, "unterminated 's' replacement");
            goto fail;
        }
        if (c == '&') {
            if (!flush_lit_seg(&lit, &cur_lit_start, &segs, &seg_count, &seg_cap)) goto oom;
            csed_rseg_t gseg = {.kind = CSED_RSEG_GROUP, .off = 0, .len = 0, .grp = 0};
            if (!push_rseg(&segs, &seg_count, &seg_cap, gseg)) goto oom;
            has_special = true;
            p->pos++;
            continue;
        }
        if (c == '\\') {
            if (p->pos + 1 >= p->len) {
                parse_err(p, "unterminated 's' replacement");
                goto fail;
            }
            char nx = p->src[p->pos + 1];
            p->pos += 2;
            if (nx == '\r' && p->pos < p->len && p->src[p->pos] == '\n') {
                p->pos++;
                if (!ag_buf_append_ch(&lit, '\n')) goto oom;
            } else if (nx == '\n') {
                if (!ag_buf_append_ch(&lit, '\n')) goto oom;
            } else if (nx >= '0' && nx <= '9') {
                if (!flush_lit_seg(&lit, &cur_lit_start, &segs, &seg_count, &seg_cap)) goto oom;
                csed_rseg_t gseg = {
                    .kind = CSED_RSEG_GROUP,
                    .off = 0,
                    .len = 0,
                    .grp = (uint8_t)(nx - '0'),
                };
                if (!push_rseg(&segs, &seg_count, &seg_cap, gseg)) goto oom;
                has_special = true;
            } else if (nx == 'u' || nx == 'l' || nx == 'U' || nx == 'L' || nx == 'E') {
                if (!flush_lit_seg(&lit, &cur_lit_start, &segs, &seg_count, &seg_cap)) goto oom;
                csed_rseg_kind_t rk = CSED_RSEG_CASE_END;
                if (nx == 'u') rk = CSED_RSEG_UPPER_ONE;
                else if (nx == 'l') rk = CSED_RSEG_LOWER_ONE;
                else if (nx == 'U') rk = CSED_RSEG_UPPER_ALL;
                else if (nx == 'L') rk = CSED_RSEG_LOWER_ALL;
                csed_rseg_t cseg = {.kind = rk, .off = 0, .len = 0, .grp = 0};
                if (!push_rseg(&segs, &seg_count, &seg_cap, cseg)) goto oom;
                has_special = true;
            } else if (nx == 'n') {
                if (!ag_buf_append_ch(&lit, '\n')) goto oom;
            } else if (nx == 't') {
                if (!ag_buf_append_ch(&lit, '\t')) goto oom;
            } else if (nx == 'r') {
                if (!ag_buf_append_ch(&lit, '\r')) goto oom;
            } else {
                // \\, \&, \<delim>, or literal char
                if (!ag_buf_append_ch(&lit, nx)) goto oom;
            }
            continue;
        }
        if (!ag_buf_append_ch(&lit, c)) goto oom;
        p->pos++;
    }

    if (!closed) {
        parse_err(p, "unterminated 's' command");
        goto fail;
    }

    if (has_special && !flush_lit_seg(&lit, &cur_lit_start, &segs, &seg_count, &seg_cap)) {
        goto oom;
    }

    // Parse flags
    csed_subst_t sub = {};
    sub.wfile_idx = -1;
    while (p->pos < p->len) {
        char f = p->src[p->pos];
        if (f == 'g') {
            sub.flag_global = true;
            p->pos++;
        } else if (f == 'p') {
            sub.flag_print = true;
            p->pos++;
        } else if (f == 'i' || f == 'I') {
            sub.flag_icase = true;
            p->pos++;
        } else if (f == 'm' || f == 'M') {
            sub.flag_multiline = true;
            p->pos++;
        } else if (f >= '0' && f <= '9') {
            uint64_t nth = 0;
            (void)parse_u64(p, &nth);
            if (nth == 0 || nth > UINT32_MAX) {
                parse_err(p, "invalid occurrence number in 's' command");
                goto fail;
            }
            sub.nth = (uint32_t)nth;
        } else if (f == 'w') {
            if (p->prog->sandbox) {
                parse_err(p, "command disabled in --sandbox mode");
                goto fail;
            }
            p->pos++;
            skip_hspace(p);
            size_t start = p->pos;
            while (p->pos < p->len && p->src[p->pos] != '\n' && p->src[p->pos] != '\r') {
                p->pos++;
            }
            size_t flen = p->pos - start;
            if (flen == 0) {
                parse_err(p, "missing filename after 'w' flag in 's' command");
                goto fail;
            }
            int wf = prog_register_wfile(p, p->src + start, flen);
            if (wf < 0) {
                goto fail;
            }
            sub.wfile_idx = wf;
            break;
        } else if (f == 'e' && p->prog->sandbox) {
            parse_err(p, "command disabled in --sandbox mode");
            goto fail;
        } else if (f == ' ' || f == '\t') {
            skip_hspace(p);
            if (p->pos < p->len && p->src[p->pos] != ';' && p->src[p->pos] != '}' &&
                p->src[p->pos] != '#' && p->src[p->pos] != '\n' && p->src[p->pos] != '\r') {
                // Allow spaced 'w file' after flags
                if (p->src[p->pos] == 'w') {
                    continue;
                }
                parse_err(p, "unknown option to 's' command");
                goto fail;
            }
            break;
        } else if (f == ';' || f == '}' || f == '#' || f == '\n' || f == '\r') {
            break;
        } else {
            parse_err(p, "unknown option to 's' command");
            goto fail;
        }
    }

    if (pat.len == 0) {
        sub.empty_re = true;
        sub.re = nullptr;
    } else {
        csed_re_opts_t ropts = {
            .extended = p->prog->extended,
            .icase = sub.flag_icase,
            .multiline = sub.flag_multiline,
        };
        csed_regex_t *re = csed_regex_compile(pat.data, pat.len, ropts, p->err_buf, p->err_cap);
        if (re == nullptr) {
            goto fail;
        }
        if (!prog_register_regex(p->prog, re)) {
            csed_regex_destroy(re);
            goto oom;
        }
        sub.re = re;
    }
    ag_buf_destroy(&pat);

    sub.repl_lit = lit.data;
    sub.repl_lit_len = lit.len;
    if (has_special) {
        sub.segs = segs;
        sub.seg_count = seg_count;
        sub.repl_is_plain = false;
    } else {
        free(segs);
        sub.segs = nullptr;
        sub.seg_count = 0;
        sub.repl_is_plain = true;
    }

    cmd->kind = CSED_CMD_SUBST;
    cmd->u.subst = sub;
    return true;

oom:
    parse_err(p, "out of memory");
fail:
    ag_buf_destroy(&pat);
    ag_buf_destroy(&lit);
    free(segs);
    return false;
}

static bool scan_y_string(parser_t *p, char delim, ag_buf_t *out) {
    while (p->pos < p->len) {
        char c = p->src[p->pos];
        if (c == delim) {
            p->pos++;
            return true;
        }
        if (c == '\n') {
            parse_err(p, "unterminated 'y' command");
            return false;
        }
        if (c == '\\') {
            if (p->pos + 1 >= p->len) {
                parse_err(p, "unterminated 'y' command");
                return false;
            }
            char nx = p->src[p->pos + 1];
            p->pos += 2;
            char out_c = nx;
            if (nx == 'n') out_c = '\n';
            else if (nx == 't') out_c = '\t';
            else if (nx == 'r') out_c = '\r';
            if (!ag_buf_append_ch(out, out_c)) {
                parse_err(p, "out of memory");
                return false;
            }
            continue;
        }
        if (!ag_buf_append_ch(out, c)) {
            parse_err(p, "out of memory");
            return false;
        }
        p->pos++;
    }
    parse_err(p, "unterminated 'y' command");
    return false;
}

static bool parse_translit_cmd(parser_t *p, csed_cmd_t *cmd) {
    if (p->pos >= p->len) {
        parse_err(p, "unterminated 'y' command");
        return false;
    }
    char delim = p->src[p->pos];
    if (delim == '\n' || delim == '\\') {
        parse_err(p, "invalid delimiter for 'y' command");
        return false;
    }
    p->pos++;

    ag_buf_t src_str;
    ag_buf_t dst_str;
    ag_buf_init(&src_str);
    ag_buf_init(&dst_str);

    if (!scan_y_string(p, delim, &src_str) || !scan_y_string(p, delim, &dst_str)) {
        ag_buf_destroy(&src_str);
        ag_buf_destroy(&dst_str);
        return false;
    }
    if (src_str.len != dst_str.len) {
        ag_buf_destroy(&src_str);
        ag_buf_destroy(&dst_str);
        parse_err(p, "'y' transform strings are not the same length");
        return false;
    }

    uint8_t *lut = (uint8_t *)malloc(256);
    if (lut == nullptr) {
        ag_buf_destroy(&src_str);
        ag_buf_destroy(&dst_str);
        parse_err(p, "out of memory");
        return false;
    }
    for (size_t i = 0; i < 256; ++i) {
        lut[i] = (uint8_t)i;
    }
    for (size_t i = 0; i < src_str.len; ++i) {
        lut[(uint8_t)src_str.data[i]] = (uint8_t)dst_str.data[i];
    }

    ag_buf_destroy(&src_str);
    ag_buf_destroy(&dst_str);

    cmd->kind = CSED_CMD_TRANSLIT;
    cmd->u.lut = lut;
    return true;
}

static bool parse_text_cmd(parser_t *p, csed_cmd_kind_t kind, csed_cmd_t *cmd) {
    skip_hspace(p);
    if (p->pos < p->len && p->src[p->pos] == '\\') {
        p->pos++;
        if (p->pos < p->len && p->src[p->pos] == '\r' && p->pos + 1 < p->len &&
            p->src[p->pos + 1] == '\n') {
            p->pos += 2;
        } else if (p->pos < p->len && p->src[p->pos] == '\n') {
            p->pos++;
        }
    }

    ag_buf_t txt;
    ag_buf_init(&txt);
    while (p->pos < p->len) {
        char c = p->src[p->pos];
        if (c == '\r' && p->pos + 1 < p->len && p->src[p->pos + 1] == '\n') {
            p->pos += 2;
            break;
        }
        if (c == '\n') {
            p->pos++;
            break;
        }
        if (c == '\\' && p->pos + 1 < p->len) {
            char nx = p->src[p->pos + 1];
            p->pos += 2;
            if (nx == '\r' && p->pos < p->len && p->src[p->pos] == '\n') {
                p->pos++;
                if (!ag_buf_append_ch(&txt, '\n')) goto oom;
            } else if (nx == '\n') {
                if (!ag_buf_append_ch(&txt, '\n')) goto oom;
            } else if (nx == 'n') {
                if (!ag_buf_append_ch(&txt, '\n')) goto oom;
            } else if (nx == 't') {
                if (!ag_buf_append_ch(&txt, '\t')) goto oom;
            } else if (nx == 'r') {
                if (!ag_buf_append_ch(&txt, '\r')) goto oom;
            } else {
                if (!ag_buf_append_ch(&txt, nx)) goto oom;
            }
            continue;
        }
        if (!ag_buf_append_ch(&txt, c)) goto oom;
        p->pos++;
    }

    if (txt.data == nullptr) {
        if (!ag_buf_reserve(&txt, 1)) goto oom;
        txt.data[0] = '\0';
    }
    cmd->kind = kind;
    cmd->u.text.data = txt.data;
    cmd->u.text.len = txt.len;
    return true;

oom:
    ag_buf_destroy(&txt);
    parse_err(p, "out of memory");
    return false;
}

static size_t parse_label_token(parser_t *p, const char **out_start) {
    skip_hspace(p);
    size_t start = p->pos;
    while (p->pos < p->len) {
        char c = p->src[p->pos];
        if (c == ';' || c == '}' || c == '#' || c == '\n' || c == '\r' || c == ' ' || c == '\t') {
            break;
        }
        p->pos++;
    }
    *out_start = p->src + start;
    return p->pos - start;
}

static size_t parse_filename_eol(parser_t *p, const char **out_start) {
    skip_hspace(p);
    size_t start = p->pos;
    while (p->pos < p->len && p->src[p->pos] != '\n' && p->src[p->pos] != '\r') {
        p->pos++;
    }
    *out_start = p->src + start;
    return p->pos - start;
}

static void destroy_parser_temps(parser_t *p) {
    for (size_t i = 0; i < p->label_count; ++i) {
        free(p->labels[i].name);
    }
    free(p->labels);
    for (size_t i = 0; i < p->fixup_count; ++i) {
        free(p->fixups[i].name);
    }
    free(p->fixups);
    free(p->block_stack);
}

bool csed_parse_program(csed_prog_t *prog, const char *script, size_t script_len,
                        csed_run_opts_t opts, char *err_buf, size_t err_cap) {
    memset(prog, 0, sizeof(*prog));
    if (err_buf != nullptr && err_cap > 0) {
        err_buf[0] = '\0';
    }
    prog->quiet = opts.quiet;
    prog->extended = opts.extended;
    prog->sandbox = opts.sandbox;
    prog->delim = opts.null_data ? '\0' : '\n';

    // #n at very start of script enables quiet mode (-n)
    if (script_len >= 2 && script[0] == '#' && script[1] == 'n') {
        prog->quiet = true;
    }

    parser_t p = {
        .src = script,
        .len = script_len,
        .pos = 0,
        .prog = prog,
        .err_buf = err_buf,
        .err_cap = err_cap,
    };

    while (p.pos < p.len) {
        char c = p.src[p.pos];
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == ';') {
            p.pos++;
            continue;
        }
        if (c == '#') {
            while (p.pos < p.len && p.src[p.pos] != '\n') {
                p.pos++;
            }
            continue;
        }

        // Parse 0, 1, or 2 addresses
        csed_cmd_t cmd = {};
        bool has_a1 = false;
        if (!parse_address(&p, false, &cmd.addr1, &has_a1)) {
            goto fail;
        }
        if (has_a1) {
            cmd.addr_count = 1;
            skip_hspace(&p);
            if (p.pos < p.len && p.src[p.pos] == ',') {
                p.pos++;
                bool has_a2 = false;
                if (!parse_address(&p, true, &cmd.addr2, &has_a2)) {
                    goto fail;
                }
                if (!has_a2) {
                    parse_err(&p, "expected second address after ','");
                    goto fail;
                }
                cmd.addr_count = 2;
            }
        }

        skip_hspace(&p);
        while (p.pos < p.len && p.src[p.pos] == '!') {
            cmd.negated = !cmd.negated;
            p.pos++;
            skip_hspace(&p);
        }

        if (p.pos >= p.len) {
            if (cmd.addr_count > 0 || cmd.negated) {
                parse_err(&p, "missing command after address");
                goto fail;
            }
            break;
        }

        char verb = p.src[p.pos++];
        switch (verb) {
        case '}':
            if (cmd.addr_count > 0 || cmd.negated) {
                parse_err(&p, "'}' cannot take an address");
                goto fail;
            }
            if (p.block_depth == 0) {
                parse_err(&p, "unexpected '}'");
                goto fail;
            }
            {
                size_t open_idx = p.block_stack[--p.block_depth];
                cmd.kind = CSED_CMD_GROUP_END;
                size_t end_idx = 0;
                if (!prog_push_cmd(&p, cmd, &end_idx)) goto fail;
                prog->cmds[open_idx].jump_target = end_idx;
            }
            break;

        case '{': {
            cmd.kind = CSED_CMD_GROUP_BEGIN;
            size_t open_idx = 0;
            if (!prog_push_cmd(&p, cmd, &open_idx)) goto fail;
            if (!push_block(&p, open_idx)) goto fail;
            break;
        }

        case ':': {
            if (cmd.addr_count > 0) {
                parse_err(&p, "':' label cannot take an address");
                goto fail;
            }
            const char *lname = nullptr;
            size_t llen = parse_label_token(&p, &lname);
            if (llen == 0) {
                parse_err(&p, "missing label name after ':'");
                goto fail;
            }
            if (!push_label(&p, lname, llen, prog->cmd_count)) goto fail;
            break;
        }

        case 'b':
        case 't':
        case 'T': {
            if (verb == 'b') cmd.kind = CSED_CMD_BRANCH;
            else if (verb == 't') cmd.kind = CSED_CMD_TEST;
            else cmd.kind = CSED_CMD_TEST_NOT;

            const char *lname = nullptr;
            size_t llen = parse_label_token(&p, &lname);
            cmd.jump_target = SIZE_MAX;
            size_t cidx = 0;
            if (!prog_push_cmd(&p, cmd, &cidx)) goto fail;
            if (llen > 0 && !push_fixup(&p, cidx, lname, llen)) goto fail;
            break;
        }

        case 's':
            if (!parse_subst_cmd(&p, &cmd)) goto fail;
            if (!prog_push_cmd(&p, cmd, nullptr)) goto fail;
            break;

        case 'y':
            if (!parse_translit_cmd(&p, &cmd)) goto fail;
            if (!prog_push_cmd(&p, cmd, nullptr)) goto fail;
            break;

        case 'a':
            if (!parse_text_cmd(&p, CSED_CMD_APPEND, &cmd)) goto fail;
            if (!prog_push_cmd(&p, cmd, nullptr)) goto fail;
            break;

        case 'i':
            if (!parse_text_cmd(&p, CSED_CMD_INSERT, &cmd)) goto fail;
            if (!prog_push_cmd(&p, cmd, nullptr)) goto fail;
            break;

        case 'c':
            if (!parse_text_cmd(&p, CSED_CMD_CHANGE, &cmd)) goto fail;
            if (cmd.addr_count == 2) {
                prog->uses_dollar = true; // need EOF lookahead for open range c\ at EOF
            }
            if (!prog_push_cmd(&p, cmd, nullptr)) goto fail;
            break;

        case 'q':
        case 'Q': {
            cmd.kind = (verb == 'q') ? CSED_CMD_QUIT : CSED_CMD_QUIT_SILENT;
            cmd.u.exit_code = 0;
            skip_hspace(&p);
            if (p.pos < p.len && p.src[p.pos] >= '0' && p.src[p.pos] <= '9') {
                uint64_t code = 0;
                (void)parse_u64(&p, &code);
                cmd.u.exit_code = (int)(code & 0xffu);
            }
            if (!prog_push_cmd(&p, cmd, nullptr)) goto fail;
            break;
        }

        case 'r': {
            if (prog->sandbox) {
                parse_err(&p, "command disabled in --sandbox mode");
                goto fail;
            }
            if (cmd.addr_count == 1 && cmd.addr1.kind == CSED_ADDR_LINE && cmd.addr1.line == 0 &&
                cmd.negated) {
                parse_err(&p, "invalid usage of line address 0");
                goto fail;
            }
            const char *fname = nullptr;
            size_t flen = parse_filename_eol(&p, &fname);
            if (flen == 0) {
                parse_err(&p, "missing filename after 'r' command");
                goto fail;
            }
            char *dup = (char *)malloc(flen + 1);
            if (dup == nullptr) {
                parse_err(&p, "out of memory");
                goto fail;
            }
            memcpy(dup, fname, flen);
            dup[flen] = '\0';
            cmd.kind = CSED_CMD_READ_FILE;
            cmd.u.text.data = dup;
            cmd.u.text.len = flen;
            if (!prog_push_cmd(&p, cmd, nullptr)) {
                free(dup);
                goto fail;
            }
            break;
        }

        case 'w': {
            if (prog->sandbox) {
                parse_err(&p, "command disabled in --sandbox mode");
                goto fail;
            }
            const char *fname = nullptr;
            size_t flen = parse_filename_eol(&p, &fname);
            if (flen == 0) {
                parse_err(&p, "missing filename after 'w' command");
                goto fail;
            }
            int wf = prog_register_wfile(&p, fname, flen);
            if (wf < 0) goto fail;
            cmd.kind = CSED_CMD_WRITE_FILE;
            cmd.u.wfile_idx = wf;
            if (!prog_push_cmd(&p, cmd, nullptr)) goto fail;
            break;
        }

        case 'd': cmd.kind = CSED_CMD_DELETE; if (!prog_push_cmd(&p, cmd, nullptr)) goto fail; break;
        case 'D': cmd.kind = CSED_CMD_DELETE_LINE; if (!prog_push_cmd(&p, cmd, nullptr)) goto fail; break;
        case 'p': cmd.kind = CSED_CMD_PRINT; if (!prog_push_cmd(&p, cmd, nullptr)) goto fail; break;
        case 'P': cmd.kind = CSED_CMD_PRINT_LINE; if (!prog_push_cmd(&p, cmd, nullptr)) goto fail; break;
        case 'n': cmd.kind = CSED_CMD_NEXT; if (!prog_push_cmd(&p, cmd, nullptr)) goto fail; break;
        case 'N': cmd.kind = CSED_CMD_NEXT_APPEND; if (!prog_push_cmd(&p, cmd, nullptr)) goto fail; break;
        case 'h': cmd.kind = CSED_CMD_HOLD_COPY; if (!prog_push_cmd(&p, cmd, nullptr)) goto fail; break;
        case 'H': cmd.kind = CSED_CMD_HOLD_APPEND; if (!prog_push_cmd(&p, cmd, nullptr)) goto fail; break;
        case 'g': cmd.kind = CSED_CMD_GET_COPY; if (!prog_push_cmd(&p, cmd, nullptr)) goto fail; break;
        case 'G': cmd.kind = CSED_CMD_GET_APPEND; if (!prog_push_cmd(&p, cmd, nullptr)) goto fail; break;
        case 'x': cmd.kind = CSED_CMD_EXCHANGE; if (!prog_push_cmd(&p, cmd, nullptr)) goto fail; break;
        case '=': cmd.kind = CSED_CMD_LINE_NUM; if (!prog_push_cmd(&p, cmd, nullptr)) goto fail; break;
        case 'l': cmd.kind = CSED_CMD_LIST; if (!prog_push_cmd(&p, cmd, nullptr)) goto fail; break;

        case ',':
            parse_err(&p,
                      "unexpected ',' (expected an address before ',', e.g. '1,50p'; at most two "
                      "addresses 'a,b' are allowed)");
            goto fail;

        case 'R':
        case 'W':
        case 'e':
            if (prog->sandbox) {
                parse_err(&p, "command disabled in --sandbox mode");
                goto fail;
            }
            [[fallthrough]];

        default: {
            char msg[64];
            (void)snprintf(msg, sizeof(msg), "unknown command: '%c'",
                           isprint((unsigned char)verb) ? verb : '?');
            parse_err(&p, msg);
            goto fail;
        }
        }
    }

    if (p.block_depth != 0) {
        parse_err(&p, "unmatched '{'");
        goto fail;
    }

    // Resolve all branch fixups
    for (size_t i = 0; i < p.fixup_count; ++i) {
        bool found = false;
        for (size_t j = 0; j < p.label_count; ++j) {
            if (strcmp(p.fixups[i].name, p.labels[j].name) == 0) {
                prog->cmds[p.fixups[i].cmd_idx].jump_target = p.labels[j].target;
                found = true;
                break;
            }
        }
        if (!found) {
            char msg[128];
            (void)snprintf(msg, sizeof(msg), "undefined label: '%s'", p.fixups[i].name);
            parse_err(&p, msg);
            goto fail;
        }
    }

    // Resolve empty-label branches to end of program
    for (size_t i = 0; i < prog->cmd_count; ++i) {
        csed_cmd_kind_t k = prog->cmds[i].kind;
        if ((k == CSED_CMD_BRANCH || k == CSED_CMD_TEST || k == CSED_CMD_TEST_NOT) &&
            prog->cmds[i].jump_target == SIZE_MAX) {
            prog->cmds[i].jump_target = prog->cmd_count;
        }
    }

    destroy_parser_temps(&p);
    return true;

fail:
    destroy_parser_temps(&p);
    csed_prog_destroy(prog);
    return false;
}

void csed_prog_destroy(csed_prog_t *prog) {
    if (prog == nullptr) {
        return;
    }
    for (size_t i = 0; i < prog->cmd_count; ++i) {
        csed_cmd_t *c = &prog->cmds[i];
        switch (c->kind) {
        case CSED_CMD_SUBST:
            free(c->u.subst.repl_lit);
            free(c->u.subst.segs);
            break;
        case CSED_CMD_TRANSLIT:
            free(c->u.lut);
            break;
        case CSED_CMD_APPEND:
        case CSED_CMD_INSERT:
        case CSED_CMD_CHANGE:
        case CSED_CMD_READ_FILE:
            free(c->u.text.data);
            break;
        default:
            break;
        }
    }
    free(prog->cmds);

    for (size_t i = 0; i < prog->regex_count; ++i) {
        csed_regex_destroy(prog->regexes[i]);
    }
    free(prog->regexes);

    for (size_t i = 0; i < prog->wfile_count; ++i) {
        free(prog->wfiles[i].path);
    }
    free(prog->wfiles);

    memset(prog, 0, sizeof(*prog));
}
