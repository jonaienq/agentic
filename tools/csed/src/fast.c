#include "csed.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

typedef enum {
    FAST_NONE = 0,
    FAST_SUBST_LIT_G,
    FAST_TRANSLIT,
    FAST_LINE_RANGE,
    FAST_LIT_FILTER,
} fast_kind_t;

typedef struct {
    fast_kind_t kind;
    char delim;
    // FAST_SUBST_LIT_G / FAST_LIT_FILTER
    const char *lit;
    size_t lit_len;
    const char *repl;
    size_t repl_len;
    bool keep_matching; // FAST_LIT_FILTER: true = keep matching, false = drop matching
    // FAST_TRANSLIT
    const uint8_t *lut;
    // FAST_LINE_RANGE
    uint64_t start_line;
    uint64_t end_line; // UINT64_MAX for $
    bool range_delete; // true = delete [start..end], false = keep [start..end]
    bool is_quit;
    bool quit_silent;
    int quit_code;
} fast_plan_t;

static fast_plan_t analyze_fast_path(const csed_prog_t *prog, const csed_run_opts_t *opts,
                                     size_t input_count) {
    fast_plan_t plan = {};
    plan.delim = prog->delim;

    if (prog->cmd_count != 1 || prog->wfile_count != 0 || opts->unbuffered) {
        return plan;
    }

    const csed_cmd_t *cmd = &prog->cmds[0];

    // 1. Pure literal s/old/new/g (no address, not quiet, plain replacement, no delim in old)
    if (cmd->kind == CSED_CMD_SUBST && cmd->addr_count == 0 && !cmd->negated && !prog->quiet) {
        const csed_subst_t *sub = &cmd->u.subst;
        const char *lit = nullptr;
        size_t lit_len = 0;
        if (sub->flag_global && (sub->nth == 0 || sub->nth == 1) && !sub->flag_print &&
            !sub->flag_icase && sub->wfile_idx < 0 && !sub->empty_re && sub->repl_is_plain &&
            csed_regex_is_literal(sub->re, &lit, &lit_len) && lit_len > 0 &&
            memchr(lit, prog->delim, lit_len) == nullptr) {
            plan.kind = FAST_SUBST_LIT_G;
            plan.lit = lit;
            plan.lit_len = lit_len;
            plan.repl = sub->repl_lit;
            plan.repl_len = sub->repl_lit_len;
            return plan;
        }
    }

    // 2. Single y/src/dst/ (no address, not quiet, delimiter unchanged)
    if (cmd->kind == CSED_CMD_TRANSLIT && cmd->addr_count == 0 && !cmd->negated && !prog->quiet) {
        if (cmd->u.lut[(uint8_t)prog->delim] == (uint8_t)prog->delim) {
            plan.kind = FAST_TRANSLIT;
            plan.lut = cmd->u.lut;
            return plan;
        }
    }

    // 3. Single literal line filter: /lit/d, !/lit/d, -n /lit/p, -n !/lit/p
    if (cmd->addr_count == 1 && cmd->addr1.kind == CSED_ADDR_REGEX && !cmd->addr1.empty_re &&
        !csed_regex_is_icase(cmd->addr1.re)) {
        const char *lit = nullptr;
        size_t lit_len = 0;
        if (csed_regex_is_literal(cmd->addr1.re, &lit, &lit_len) && lit_len > 0 &&
            memchr(lit, prog->delim, lit_len) == nullptr) {
            if (cmd->kind == CSED_CMD_DELETE && !prog->quiet) {
                plan.kind = FAST_LIT_FILTER;
                plan.lit = lit;
                plan.lit_len = lit_len;
                plan.keep_matching = cmd->negated;
                return plan;
            }
            if (cmd->kind == CSED_CMD_PRINT && prog->quiet) {
                plan.kind = FAST_LIT_FILTER;
                plan.lit = lit;
                plan.lit_len = lit_len;
                plan.keep_matching = !cmd->negated;
                return plan;
            }
        }
    }

    // 4. Single line-number range / quit (single input only to avoid cross-file newline edge cases)
    if (input_count <= 1 && cmd->addr_count >= 1 && cmd->addr1.kind == CSED_ADDR_LINE &&
        cmd->addr1.line >= 1) {
        if ((cmd->kind == CSED_CMD_QUIT || cmd->kind == CSED_CMD_QUIT_SILENT) &&
            cmd->addr_count == 1 && !cmd->negated && !prog->quiet) {
            plan.kind = FAST_LINE_RANGE;
            plan.is_quit = true;
            plan.quit_silent = (cmd->kind == CSED_CMD_QUIT_SILENT);
            plan.quit_code = cmd->u.exit_code;
            plan.start_line = cmd->addr1.line;
            plan.end_line = cmd->addr1.line;
            return plan;
        }

        bool is_print_q = (cmd->kind == CSED_CMD_PRINT && prog->quiet);
        bool is_del_nq = (cmd->kind == CSED_CMD_DELETE && !prog->quiet);
        if (is_print_q || is_del_nq) {
            uint64_t sline = cmd->addr1.line;
            uint64_t eline = sline;
            bool ok = true;
            if (cmd->addr_count == 2) {
                if (cmd->addr2.kind == CSED_ADDR_LINE) {
                    eline = cmd->addr2.line < sline ? sline : cmd->addr2.line;
                } else if (cmd->addr2.kind == CSED_ADDR_REL_PLUS) {
                    if (ckd_add(&eline, sline, cmd->addr2.line)) {
                        eline = UINT64_MAX;
                    }
                } else if (cmd->addr2.kind == CSED_ADDR_LAST) {
                    eline = UINT64_MAX;
                } else {
                    ok = false;
                }
            }
            if (ok) {
                plan.kind = FAST_LINE_RANGE;
                plan.start_line = sline;
                plan.end_line = eline;
                // Keep range if (-n p && !neg) or (d && neg)
                bool keep_range = is_print_q ? !cmd->negated : cmd->negated;
                plan.range_delete = !keep_range;
                return plan;
            }
        }
    }

    return plan;
}

// ============================================================================
// Buffer-Level SIMD Helpers
// ============================================================================

static size_t count_delim_simd(const char *buf, size_t len, char delim) {
    if (delim == '\n') {
        return ag_simd_count_nl(buf, len);
    }
    size_t count = 0;
    size_t off = 0;
    while (off < len) {
        const char *p = ag_simd_memchr(buf + off, (uint8_t)delim, len - off);
        if (p == nullptr) {
            break;
        }
        count++;
        off = (size_t)(p - buf) + 1;
    }
    return count;
}

// Find byte offset of the start of 1-based `target_line`.
// Sets `*reached = true` iff at least one byte of `target_line` exists in `buf[0..len)`.
static size_t find_line_start_buf(const char *buf, size_t len, uint64_t target_line, char delim,
                                  bool *reached) {
    if (len == 0) {
        *reached = false;
        return 0;
    }
    if (target_line <= 1) {
        *reached = true;
        return 0;
    }

    uint64_t need = target_line - 1;
    size_t off = 0;

    if (delim == '\n') {
        constexpr size_t BLK = 65536;
        while (off + BLK <= len) {
            size_t cnt = ag_simd_count_nl(buf + off, BLK);
            if (need > cnt) {
                need -= cnt;
                off += BLK;
            } else {
                break;
            }
        }
    }

    while (need > 0 && off < len) {
        const char *p = ag_simd_memchr(buf + off, (uint8_t)delim, len - off);
        if (p == nullptr) {
            *reached = false;
            return len;
        }
        need--;
        off = (size_t)(p - buf) + 1;
    }

    *reached = (need == 0 && off < len);
    return off;
}

static bool fast_subst_buf(const fast_plan_t *plan, const char *data, size_t len,
                           csed_writer_t *w) {
    size_t pos = 0;
    const char *lit = plan->lit;
    size_t lit_len = plan->lit_len;
    const char *repl = plan->repl;
    size_t repl_len = plan->repl_len;

    while (pos < len) {
        const char *hit = ag_simd_find_lit(data + pos, len - pos, lit, lit_len);
        if (hit == nullptr) {
            return csed_writer_write(w, data + pos, len - pos);
        }
        size_t span = (size_t)(hit - (data + pos));
        if (span > 0 && !csed_writer_write(w, data + pos, span)) {
            return false;
        }
        if (repl_len > 0 && !csed_writer_write(w, repl, repl_len)) {
            return false;
        }
        pos = (size_t)(hit - data) + lit_len;
    }
    return true;
}

static bool fast_translit_buf(const fast_plan_t *plan, const char *data, size_t len,
                              csed_writer_t *w) {
    const uint8_t *lut = plan->lut;
    char tmp[65536];
    size_t off = 0;
    while (off < len) {
        size_t n = len - off;
        if (n > sizeof(tmp)) {
            n = sizeof(tmp);
        }
        const unsigned char *src = (const unsigned char *)(data + off);
        size_t i = 0;
        for (; i + 4 <= n; i += 4) {
            tmp[i] = (char)lut[src[i]];
            tmp[i + 1] = (char)lut[src[i + 1]];
            tmp[i + 2] = (char)lut[src[i + 2]];
            tmp[i + 3] = (char)lut[src[i + 3]];
        }
        for (; i < n; ++i) {
            tmp[i] = (char)lut[src[i]];
        }
        if (!csed_writer_write(w, tmp, n)) {
            return false;
        }
        off += n;
    }
    return true;
}

static size_t find_prev_delim(const char *data, size_t floor_off, size_t pos, char delim) {
    size_t i = pos;
    while (i > floor_off) {
        i--;
        if (data[i] == delim) {
            return i + 1;
        }
    }
    return floor_off;
}

static bool fast_filter_buf(const fast_plan_t *plan, const char *data, size_t len,
                            csed_writer_t *w) {
    const char *lit = plan->lit;
    size_t lit_len = plan->lit_len;
    char delim = plan->delim;

    if (plan->keep_matching) {
        size_t scan = 0;
        size_t floor_off = 0;
        while (scan < len) {
            const char *hit = ag_simd_find_lit(data + scan, len - scan, lit, lit_len);
            if (hit == nullptr) {
                break;
            }
            size_t hit_off = (size_t)(hit - data);
            size_t line_start = find_prev_delim(data, floor_off, hit_off, delim);
            size_t after_hit = hit_off + lit_len;
            const char *nl = ag_simd_memchr(data + after_hit, (uint8_t)delim, len - after_hit);
            size_t line_end = nl != nullptr ? (size_t)(nl - data) + 1 : len;

            if (!csed_writer_write(w, data + line_start, line_end - line_start)) {
                return false;
            }
            scan = line_end;
            floor_off = line_end;
        }
        return true;
    }

    // Drop matching lines
    size_t emit = 0;
    size_t scan = 0;
    while (scan < len) {
        const char *hit = ag_simd_find_lit(data + scan, len - scan, lit, lit_len);
        if (hit == nullptr) {
            break;
        }
        size_t hit_off = (size_t)(hit - data);
        size_t line_start = find_prev_delim(data, emit, hit_off, delim);
        if (line_start > emit && !csed_writer_write(w, data + emit, line_start - emit)) {
            return false;
        }
        size_t after_hit = hit_off + lit_len;
        const char *nl = ag_simd_memchr(data + after_hit, (uint8_t)delim, len - after_hit);
        size_t line_end = nl != nullptr ? (size_t)(nl - data) + 1 : len;
        emit = line_end;
        scan = line_end;
    }
    if (emit < len) {
        return csed_writer_write(w, data + emit, len - emit);
    }
    return true;
}

static bool fast_line_range_buf(const fast_plan_t *plan, const char *data, size_t len,
                                csed_writer_t *w, int *exit_code_out) {
    if (plan->is_quit) {
        bool reached = false;
        size_t s_off = find_line_start_buf(data, len, plan->start_line, plan->delim, &reached);
        if (!reached) {
            *exit_code_out = 0;
            return len == 0 || csed_writer_write(w, data, len);
        }
        *exit_code_out = plan->quit_code;
        if (plan->quit_silent) {
            return s_off == 0 || csed_writer_write(w, data, s_off);
        }
        // Include line start_line
        const char *nl = ag_simd_memchr(data + s_off, (uint8_t)plan->delim, len - s_off);
        size_t end_off = nl != nullptr ? (size_t)(nl - data) + 1 : len;
        return end_off == 0 || csed_writer_write(w, data, end_off);
    }

    bool reached_start = false;
    size_t start_off =
        find_line_start_buf(data, len, plan->start_line, plan->delim, &reached_start);

    if (!reached_start) {
        // Range never started
        if (plan->range_delete) {
            return len == 0 || csed_writer_write(w, data, len);
        }
        return true;
    }

    size_t end_off = len;
    if (plan->end_line != UINT64_MAX) {
        uint64_t after_end = 0;
        if (!ckd_add(&after_end, plan->end_line, 1ULL)) {
            bool dummy = false;
            end_off = find_line_start_buf(data, len, after_end, plan->delim, &dummy);
        }
    }

    if (plan->range_delete) {
        if (start_off > 0 && !csed_writer_write(w, data, start_off)) {
            return false;
        }
        if (end_off < len && !csed_writer_write(w, data + end_off, len - end_off)) {
            return false;
        }
        return true;
    }

    if (end_off > start_off) {
        return csed_writer_write(w, data + start_off, end_off - start_off);
    }
    return true;
}

// ============================================================================
// Streaming fd Fast Paths (for stdin / pipes / non-mmap files)
// ============================================================================

static bool fast_subst_stream(const fast_plan_t *plan, int fd, csed_writer_t *w, bool *read_err) {
    size_t lit_len = plan->lit_len;
    size_t buf_cap = CSED_IO_BUF_SIZE + lit_len;
    char *buf = (char *)malloc(buf_cap);
    if (buf == nullptr) {
        *read_err = true;
        return false;
    }

    size_t carry = 0;
    for (;;) {
        ssize_t n = read(fd, buf + carry, buf_cap - carry);
        if (n < 0) {
            if (errno == EINTR) continue;
            *read_err = true;
            free(buf);
            return false;
        }
        if (n == 0) {
            bool ok = (carry == 0) || fast_subst_buf(plan, buf, carry, w);
            free(buf);
            return ok;
        }
        size_t total = carry + (size_t)n;
        if (total < lit_len) {
            carry = total;
            continue;
        }
        // Safe to scan up to `total - (lit_len - 1)` for matches starting before tail
        size_t pos = 0;
        size_t safe_end = total - (lit_len - 1);
        while (pos < safe_end) {
            const char *hit = ag_simd_find_lit(buf + pos, total - pos, plan->lit, lit_len);
            if (hit == nullptr) {
                if (!csed_writer_write(w, buf + pos, safe_end - pos)) {
                    free(buf);
                    return false;
                }
                pos = safe_end;
                break;
            }
            size_t hit_off = (size_t)(hit - buf);
            if (hit_off > pos && !csed_writer_write(w, buf + pos, hit_off - pos)) {
                free(buf);
                return false;
            }
            if (plan->repl_len > 0 && !csed_writer_write(w, plan->repl, plan->repl_len)) {
                free(buf);
                return false;
            }
            pos = hit_off + lit_len;
        }
        carry = total - pos;
        if (carry > 0) {
            memmove(buf, buf + pos, carry);
        }
    }
}

static bool fast_translit_stream(const fast_plan_t *plan, int fd, csed_writer_t *w,
                                 bool *read_err) {
    char *buf = (char *)malloc(CSED_IO_BUF_SIZE);
    if (buf == nullptr) {
        *read_err = true;
        return false;
    }
    for (;;) {
        ssize_t n = read(fd, buf, CSED_IO_BUF_SIZE);
        if (n < 0) {
            if (errno == EINTR) continue;
            *read_err = true;
            free(buf);
            return false;
        }
        if (n == 0) {
            free(buf);
            return true;
        }
        if (!fast_translit_buf(plan, buf, (size_t)n, w)) {
            free(buf);
            return false;
        }
    }
}

static bool fast_filter_stream(const fast_plan_t *plan, int fd, csed_writer_t *w, bool *read_err) {
    ag_buf_t buf;
    ag_buf_init(&buf);
    if (!ag_buf_reserve(&buf, CSED_IO_BUF_SIZE)) {
        *read_err = true;
        return false;
    }
    char delim = plan->delim;

    for (;;) {
        if (buf.cap - buf.len < 65536) {
            if (!ag_buf_reserve(&buf, CSED_IO_BUF_SIZE)) {
                ag_buf_destroy(&buf);
                *read_err = true;
                return false;
            }
        }
        ssize_t n = read(fd, buf.data + buf.len, buf.cap - buf.len - 1);
        if (n < 0) {
            if (errno == EINTR) continue;
            ag_buf_destroy(&buf);
            *read_err = true;
            return false;
        }
        if (n == 0) {
            bool ok = (buf.len == 0) || fast_filter_buf(plan, buf.data, buf.len, w);
            ag_buf_destroy(&buf);
            return ok;
        }
        buf.len += (size_t)n;

        // Find last delimiter in buffer
        size_t cut = buf.len;
        while (cut > 0 && buf.data[cut - 1] != delim) {
            cut--;
        }
        if (cut > 0) {
            if (!fast_filter_buf(plan, buf.data, cut, w)) {
                ag_buf_destroy(&buf);
                return false;
            }
            size_t rem = buf.len - cut;
            if (rem > 0) {
                memmove(buf.data, buf.data + cut, rem);
            }
            buf.len = rem;
        }
    }
}

static bool fast_line_range_stream(const fast_plan_t *plan, int fd, csed_writer_t *w,
                                   int *exit_code_out, bool *read_err) {
    char *buf = (char *)malloc(CSED_IO_BUF_SIZE);
    if (buf == nullptr) {
        *read_err = true;
        return false;
    }

    uint64_t cur_line = 1;
    char delim = plan->delim;

    for (;;) {
        ssize_t n = read(fd, buf, CSED_IO_BUF_SIZE);
        if (n < 0) {
            if (errno == EINTR) continue;
            *read_err = true;
            free(buf);
            return false;
        }
        if (n == 0) {
            free(buf);
            return true;
        }
        size_t len = (size_t)n;

        // Fast whole-chunk check using SIMD newline counting!
        size_t nl_cnt = count_delim_simd(buf, len, delim);
        uint64_t end_line_in_chunk = cur_line + nl_cnt;

        if (plan->is_quit) {
            if (end_line_in_chunk < plan->start_line) {
                if (!csed_writer_write(w, buf, len)) {
                    free(buf);
                    return false;
                }
                cur_line = end_line_in_chunk;
                continue;
            }
            // Target line starts inside (or at start of) this chunk!
            uint64_t rel_target = plan->start_line - cur_line + 1;
            bool reached = false;
            size_t s_off = find_line_start_buf(buf, len, rel_target, delim, &reached);
            if (reached) {
                *exit_code_out = plan->quit_code;
                if (plan->quit_silent) {
                    bool ok = (s_off == 0) || csed_writer_write(w, buf, s_off);
                    free(buf);
                    return ok;
                }
                // Check if line ends in this chunk
                const char *nl = ag_simd_memchr(buf + s_off, (uint8_t)delim, len - s_off);
                if (nl != nullptr) {
                    size_t e_off = (size_t)(nl - buf) + 1;
                    bool ok = csed_writer_write(w, buf, e_off);
                    free(buf);
                    return ok;
                }
                // Line continues into next chunk: write whole chunk and keep reading until delim
                if (!csed_writer_write(w, buf, len)) {
                    free(buf);
                    return false;
                }
                for (;;) {
                    ssize_t m = read(fd, buf, CSED_IO_BUF_SIZE);
                    if (m < 0) {
                        if (errno == EINTR) continue;
                        *read_err = true;
                        free(buf);
                        return false;
                    }
                    if (m == 0) {
                        free(buf);
                        return true;
                    }
                    const char *nl2 = ag_simd_memchr(buf, (uint8_t)delim, (size_t)m);
                    if (nl2 != nullptr) {
                        bool ok = csed_writer_write(w, buf, (size_t)(nl2 - buf) + 1);
                        free(buf);
                        return ok;
                    }
                    if (!csed_writer_write(w, buf, (size_t)m)) {
                        free(buf);
                        return false;
                    }
                }
            }
            if (!csed_writer_write(w, buf, len)) {
                free(buf);
                return false;
            }
            cur_line = end_line_in_chunk;
            continue;
        }

        // Range print or delete
        if (end_line_in_chunk < plan->start_line) {
            if (plan->range_delete && !csed_writer_write(w, buf, len)) {
                free(buf);
                return false;
            }
            cur_line = end_line_in_chunk;
            continue;
        }
        if (cur_line > plan->end_line) {
            if (!plan->range_delete) {
                free(buf);
                return true;
            }
            if (!csed_writer_write(w, buf, len)) {
                free(buf);
                return false;
            }
            cur_line = end_line_in_chunk;
            continue;
        }
        if (cur_line >= plan->start_line && end_line_in_chunk <= plan->end_line) {
            if (!plan->range_delete && !csed_writer_write(w, buf, len)) {
                free(buf);
                return false;
            }
            cur_line = end_line_in_chunk;
            continue;
        }

        // Partial overlap with chunk: split at boundaries
        size_t s_off = 0;
        if (cur_line < plan->start_line) {
            bool dummy = false;
            s_off = find_line_start_buf(buf, len, plan->start_line - cur_line + 1, delim, &dummy);
        }
        size_t e_off = len;
        if (plan->end_line != UINT64_MAX && end_line_in_chunk > plan->end_line) {
            uint64_t rel_after = (plan->end_line - cur_line) + 2;
            bool dummy = false;
            e_off = find_line_start_buf(buf, len, rel_after, delim, &dummy);
        }

        if (plan->range_delete) {
            if (s_off > 0 && !csed_writer_write(w, buf, s_off)) {
                free(buf);
                return false;
            }
            if (e_off < len && !csed_writer_write(w, buf + e_off, len - e_off)) {
                free(buf);
                return false;
            }
        } else {
            if (e_off > s_off && !csed_writer_write(w, buf + s_off, e_off - s_off)) {
                free(buf);
                return false;
            }
            if (plan->end_line != UINT64_MAX && end_line_in_chunk > plan->end_line) {
                free(buf);
                return true;
            }
        }
        cur_line = end_line_in_chunk;
    }
}

static bool run_fast_on_buffer(const fast_plan_t *plan, const char *data, size_t len,
                               csed_writer_t *w, int *exit_code_out) {
    switch (plan->kind) {
    case FAST_SUBST_LIT_G:
        return fast_subst_buf(plan, data, len, w);
    case FAST_TRANSLIT:
        return fast_translit_buf(plan, data, len, w);
    case FAST_LIT_FILTER:
        return fast_filter_buf(plan, data, len, w);
    case FAST_LINE_RANGE:
        return fast_line_range_buf(plan, data, len, w, exit_code_out);
    default:
        return false;
    }
}

// ============================================================================
// Public Fast-Path Entry Points
// ============================================================================

bool csed_fast_try_buffer(const csed_prog_t *prog, const csed_run_opts_t *opts, const char *input,
                          size_t input_len, csed_writer_t *writer, int *exit_code_out) {
    fast_plan_t plan = analyze_fast_path(prog, opts, 1);
    if (plan.kind == FAST_NONE) {
        return false;
    }
    *exit_code_out = 0;
    (void)run_fast_on_buffer(&plan, input, input_len, writer, exit_code_out);
    return true;
}

bool csed_fast_try_files(const csed_prog_t *prog, const csed_run_opts_t *opts,
                         const char *const *inputs, size_t input_count, csed_writer_t *writer,
                         int *exit_code_out, bool *io_err_out, char *err_buf, size_t err_cap) {
    size_t eff_count = input_count == 0 ? 1 : input_count;
    fast_plan_t plan = analyze_fast_path(prog, opts, eff_count);
    if (plan.kind == FAST_NONE) {
        return false;
    }

    *exit_code_out = 0;
    *io_err_out = false;

    for (size_t i = 0; i < eff_count; ++i) {
        const char *path = (input_count == 0) ? "-" : inputs[i];
        bool is_stdin = (strcmp(path, "-") == 0);
        int fd = is_stdin ? STDIN_FILENO : open(path, O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            if (err_buf != nullptr && err_cap > 0) {
                (void)snprintf(err_buf, err_cap, "%s: %s", path, strerror(errno));
            }
            *io_err_out = true;
            return true;
        }

        struct stat st;
        bool did_mmap = false;
        if (fstat(fd, &st) == 0 && S_ISREG(st.st_mode)) {
            if (st.st_size == 0) {
                did_mmap = true;
                (void)run_fast_on_buffer(&plan, "", 0, writer, exit_code_out);
            } else {
                void *mapped = mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
                if (mapped != MAP_FAILED) {
                    did_mmap = true;
#ifdef MADV_SEQUENTIAL
                    (void)madvise(mapped, (size_t)st.st_size, MADV_SEQUENTIAL);
#endif
                    if (!run_fast_on_buffer(&plan, (const char *)mapped, (size_t)st.st_size, writer,
                                            exit_code_out)) {
                        *io_err_out = true;
                    }
                    (void)munmap(mapped, (size_t)st.st_size);
                }
            }
        }

        if (!did_mmap) {
            bool read_err = false;
            bool ok = false;
            switch (plan.kind) {
            case FAST_SUBST_LIT_G:
                ok = fast_subst_stream(&plan, fd, writer, &read_err);
                break;
            case FAST_TRANSLIT:
                ok = fast_translit_stream(&plan, fd, writer, &read_err);
                break;
            case FAST_LIT_FILTER:
                ok = fast_filter_stream(&plan, fd, writer, &read_err);
                break;
            case FAST_LINE_RANGE:
                ok = fast_line_range_stream(&plan, fd, writer, exit_code_out, &read_err);
                break;
            default:
                break;
            }
            if (!ok || read_err) {
                if (read_err && err_buf != nullptr && err_cap > 0) {
                    (void)snprintf(err_buf, err_cap, "%s: %s", path, strerror(errno));
                }
                *io_err_out = true;
            }
        }

        if (!is_stdin) {
            close(fd);
        }
        if (*io_err_out) {
            return true;
        }
    }

    return true;
}
