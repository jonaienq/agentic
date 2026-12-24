#include "csed.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <pthread/qos.h>
#endif

typedef enum {
    FAST_NONE = 0,
    FAST_SUBST_LIT_G,
    FAST_SUBST_REGEX,
    FAST_TRANSLIT,
    FAST_LINE_RANGE,
    FAST_LIT_FILTER,
    FAST_REGEX_FILTER,
} fast_kind_t;

typedef struct {
    fast_kind_t kind;
    char delim;
    // FAST_SUBST_LIT_G / FAST_LIT_FILTER
    const char *lit;
    size_t lit_len;
    bool lit_icase;
    const char *repl;
    size_t repl_len;
    bool keep_matching; // FAST_LIT_FILTER / FAST_REGEX_FILTER
    // FAST_SUBST_REGEX / FAST_REGEX_FILTER
    const csed_subst_t *subst;
    const csed_regex_t *re;
    const char *pf_lit;
    size_t pf_len;
    bool pf_is_prefix;
    bool pf_icase;
    bool pf_has_bol;
    bool pf_has_eol;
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

static bool plan_is_parallel_stateless(fast_kind_t k) {
    return k == FAST_SUBST_LIT_G || k == FAST_SUBST_REGEX || k == FAST_TRANSLIT ||
           k == FAST_LIT_FILTER || k == FAST_REGEX_FILTER;
}

static fast_plan_t analyze_fast_path(const csed_prog_t *prog, const csed_run_opts_t *opts,
                                     size_t input_count) {
    fast_plan_t plan = {};
    plan.delim = prog->delim;

    if (prog->cmd_count != 1 || prog->wfile_count != 0 || opts->unbuffered) {
        return plan;
    }

    const csed_cmd_t *cmd = &prog->cmds[0];

    // 1. Single s/// substitution (no address, not quiet, no p/w flags, non-empty regex)
    if (cmd->kind == CSED_CMD_SUBST && cmd->addr_count == 0 && !cmd->negated && !prog->quiet) {
        const csed_subst_t *sub = &cmd->u.subst;
        if (!sub->flag_print && sub->wfile_idx < 0 && !sub->empty_re && sub->re != nullptr) {
            const char *lit = nullptr;
            size_t lit_len = 0;
            if (sub->flag_global && (sub->nth == 0 || sub->nth == 1) && sub->repl_is_plain &&
                csed_regex_is_literal(sub->re, &lit, &lit_len) && lit_len > 0 &&
                memchr(lit, prog->delim, lit_len) == nullptr) {
                plan.kind = FAST_SUBST_LIT_G;
                plan.lit = lit;
                plan.lit_len = lit_len;
                plan.lit_icase = csed_regex_is_icase(sub->re);
                plan.repl = sub->repl_lit;
                plan.repl_len = sub->repl_lit_len;
                return plan;
            }

            // General regex s/// fast path (with mandatory literal prefilter + parallel chunking!)
            plan.kind = FAST_SUBST_REGEX;
            plan.subst = sub;
            plan.re = sub->re;
            const char *pf = nullptr;
            size_t pf_len = 0;
            bool pf_prefix = false, pf_ci = false, has_bol = false, has_eol = false;
            if (csed_regex_prefilter(sub->re, &pf, &pf_len, &pf_prefix, &pf_ci, &has_bol,
                                     &has_eol) &&
                pf_len > 0 && memchr(pf, prog->delim, pf_len) == nullptr) {
                plan.pf_lit = pf;
                plan.pf_len = pf_len;
                plan.pf_is_prefix = pf_prefix;
                plan.pf_icase = pf_ci;
                plan.pf_has_bol = has_bol;
                plan.pf_has_eol = has_eol;
            }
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

    // 3. Single line filter: /pat/d, /pat/!d, -n /pat/p, -n /pat/!p (literal OR regex!)
    if (cmd->addr_count == 1 && cmd->addr1.kind == CSED_ADDR_REGEX && !cmd->addr1.empty_re &&
        cmd->addr1.re != nullptr) {
        bool is_del = (cmd->kind == CSED_CMD_DELETE && !prog->quiet);
        bool is_prt = (cmd->kind == CSED_CMD_PRINT && prog->quiet);
        if (is_del || is_prt) {
            bool keep = is_prt ? !cmd->negated : cmd->negated;
            const char *lit = nullptr;
            size_t lit_len = 0;
            if (csed_regex_is_literal(cmd->addr1.re, &lit, &lit_len) && lit_len > 0 &&
                memchr(lit, prog->delim, lit_len) == nullptr) {
                plan.kind = FAST_LIT_FILTER;
                plan.lit = lit;
                plan.lit_len = lit_len;
                plan.lit_icase = csed_regex_is_icase(cmd->addr1.re);
                plan.keep_matching = keep;
                return plan;
            }

            plan.kind = FAST_REGEX_FILTER;
            plan.re = cmd->addr1.re;
            plan.keep_matching = keep;
            const char *pf = nullptr;
            size_t pf_len = 0;
            bool pf_prefix = false, pf_ci = false, has_bol = false, has_eol = false;
            if (csed_regex_prefilter(cmd->addr1.re, &pf, &pf_len, &pf_prefix, &pf_ci, &has_bol,
                                     &has_eol) &&
                pf_len > 0 && memchr(pf, prog->delim, pf_len) == nullptr) {
                plan.pf_lit = pf;
                plan.pf_len = pf_len;
                plan.pf_is_prefix = pf_prefix;
                plan.pf_icase = pf_ci;
                plan.pf_has_bol = has_bol;
                plan.pf_has_eol = has_eol;
            }
            return plan;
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

AG_INLINE const char *simd_find_maybe_ci(const char *hay, size_t hlen, const char *needle,
                                         size_t nlen, bool icase) {
    return icase ? csed_find_lit_ci(hay, hlen, needle, nlen)
                 : ag_simd_find_lit(hay, hlen, needle, nlen);
}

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

static bool fast_subst_buf(const fast_plan_t *plan, const char *data, size_t len, csed_writer_t *w,
                           bool *passthrough_out) {
    const char *lit = plan->lit;
    size_t lit_len = plan->lit_len;
    const char *repl = plan->repl;
    size_t repl_len = plan->repl_len;
    bool icase = plan->lit_icase;

    const char *hit = simd_find_maybe_ci(data, len, lit, lit_len, icase);
    if (hit == nullptr) {
        if (passthrough_out != nullptr) {
            *passthrough_out = true;
            return true;
        }
        return len == 0 || csed_writer_write(w, data, len);
    }
    if (passthrough_out != nullptr) {
        *passthrough_out = false;
    }
    if (w->mem_out != nullptr) {
        size_t est = len + (repl_len > lit_len ? (repl_len - lit_len) * 8 : 0);
        if (!ag_buf_reserve(w->mem_out, est)) {
            w->write_err = true;
            return false;
        }
    }

    size_t pos = 0;
    while (hit != nullptr) {
        size_t span = (size_t)(hit - (data + pos));
        if (span > 0 && !csed_writer_write(w, data + pos, span)) {
            return false;
        }
        if (repl_len > 0 && !csed_writer_write(w, repl, repl_len)) {
            return false;
        }
        pos = (size_t)(hit - data) + lit_len;
        if (pos >= len) {
            break;
        }
        hit = simd_find_maybe_ci(data + pos, len - pos, lit, lit_len, icase);
    }
    if (pos < len) {
        return csed_writer_write(w, data + pos, len - pos);
    }
    return true;
}

static bool write_repl_to_writer(csed_writer_t *w, ag_buf_t *repl_tmp, const csed_subst_t *sub,
                                 const char *subj, const csed_match_t *m) {
    if (sub->repl_is_plain) {
        return sub->repl_lit_len == 0 || csed_writer_write(w, sub->repl_lit, sub->repl_lit_len);
    }
    if (w->mem_out != nullptr) {
        if (!csed_append_replacement(w->mem_out, sub, subj, m)) {
            w->write_err = true;
            return false;
        }
        return true;
    }
    repl_tmp->len = 0;
    if (!csed_append_replacement(repl_tmp, sub, subj, m)) {
        w->write_err = true;
        return false;
    }
    return repl_tmp->len == 0 || csed_writer_write(w, repl_tmp->data, repl_tmp->len);
}

// Perform substitution on a single line `line[0..line_len)` into `out_line`.
// Sets `*replaced_out = true` iff at least one replacement occurred.
static bool subst_single_line(const csed_subst_t *sub, csed_re_ctx_t *rctx, const char *line,
                              size_t line_len, ag_buf_t *out_line, bool *replaced_out) {
    *replaced_out = false;
    size_t pos = 0;
    size_t emitted = 0;
    uint32_t match_num = 0;
    bool prev_nonempty = false;
    bool started = false;

    while (pos <= line_len) {
        csed_match_t m;
        if (!csed_regex_match_ctx(sub->re, rctx, line, line_len, pos, &m)) {
            break;
        }
        size_t ms = m.groups[0].start;
        size_t me = m.groups[0].end;

        if (ms == me && ms == pos && prev_nonempty) {
            if (pos == line_len) {
                break;
            }
            pos++;
            prev_nonempty = false;
            continue;
        }

        match_num++;
        bool do_sub =
            (sub->nth > 0) ? (sub->flag_global ? (match_num >= sub->nth) : (match_num == sub->nth))
                           : true;

        if (do_sub) {
            if (!started) {
                out_line->len = 0;
                started = true;
            }
            if (ms > emitted && !ag_buf_append(out_line, line + emitted, ms - emitted)) {
                return false;
            }
            if (!csed_append_replacement(out_line, sub, line, &m)) {
                return false;
            }
            emitted = me;
            *replaced_out = true;
            if (!sub->flag_global) {
                break;
            }
        }

        if (me > ms) {
            pos = me;
            prev_nonempty = true;
        } else {
            if (me == line_len) {
                break;
            }
            pos = me + 1;
            prev_nonempty = false;
        }
    }

    if (started && emitted < line_len) {
        if (!ag_buf_append(out_line, line + emitted, line_len - emitted)) {
            return false;
        }
    }
    return true;
}

static bool fast_subst_regex_buf(const fast_plan_t *plan, csed_re_ctx_t *rctx, const char *data,
                                 size_t len, csed_writer_t *w, bool *passthrough_out) {
    if (len == 0) {
        if (passthrough_out != nullptr) *passthrough_out = true;
        return true;
    }

    const csed_subst_t *sub = plan->subst;
    char delim = plan->delim;
    ag_buf_t repl_tmp;
    ag_buf_init(&repl_tmp);
    bool ok = true;
    bool any_change = false;

    // Super-fast Case A: Global s/re/repl/g with mandatory PREFIX prefilter & no line anchors!
    // Scans entire buffer with SIMD without splitting into lines, jumps straight to prefix!
    if (sub->flag_global && (sub->nth == 0 || sub->nth == 1) && plan->pf_len > 0 &&
        plan->pf_is_prefix && !plan->pf_has_bol && !plan->pf_has_eol) {
        const char *pf = plan->pf_lit;
        size_t pf_len = plan->pf_len;
        bool pf_ci = plan->pf_icase;
        size_t emit = 0;
        size_t scan = 0;

        while (scan < len) {
            const char *hit = simd_find_maybe_ci(data + scan, len - scan, pf, pf_len, pf_ci);
            if (hit == nullptr) {
                break;
            }
            size_t cand = (size_t)(hit - data);
            size_t after_pf = cand + pf_len;
            const char *nl = ag_simd_memchr(data + after_pf, (uint8_t)delim, len - after_pf);
            size_t line_end = nl != nullptr ? (size_t)(nl - data) : len;

            csed_match_t m;
            if (!csed_regex_match_ctx(sub->re, rctx, data, line_end, cand, &m)) {
                scan = line_end < len ? line_end + 1 : len;
                continue;
            }

            size_t ms = m.groups[0].start;
            size_t me = m.groups[0].end;
            if (!any_change) {
                any_change = true;
                if (w->mem_out != nullptr && !ag_buf_reserve(w->mem_out, len + 64)) {
                    w->write_err = true;
                    ok = false;
                    break;
                }
            }

            if (ms > emit && !csed_writer_write(w, data + emit, ms - emit)) {
                ok = false;
                break;
            }
            if (!write_repl_to_writer(w, &repl_tmp, sub, data, &m)) {
                ok = false;
                break;
            }
            emit = me;
            scan = (me > ms) ? me : (me + 1);
        }

        if (ok) {
            if (!any_change && passthrough_out != nullptr) {
                *passthrough_out = true;
            } else {
                if (passthrough_out != nullptr) *passthrough_out = false;
                if (emit < len) {
                    ok = csed_writer_write(w, data + emit, len - emit);
                }
            }
        }
        ag_buf_destroy(&repl_tmp);
        return ok;
    }

    // Fast Case B: Interior/anchored prefilter — SIMD jumps directly to candidate lines!
    if (plan->pf_len > 0) {
        const char *pf = plan->pf_lit;
        size_t pf_len = plan->pf_len;
        bool pf_ci = plan->pf_icase;
        size_t emit = 0;
        size_t scan = 0;
        size_t floor_off = 0;

        while (scan < len) {
            const char *hit = simd_find_maybe_ci(data + scan, len - scan, pf, pf_len, pf_ci);
            if (hit == nullptr) {
                break;
            }
            size_t hit_off = (size_t)(hit - data);
            size_t line_start = find_prev_delim(data, floor_off, hit_off, delim);
            size_t after_pf = hit_off + pf_len;
            const char *nl = ag_simd_memchr(data + after_pf, (uint8_t)delim, len - after_pf);
            size_t line_end = nl != nullptr ? (size_t)(nl - data) : len;
            bool has_delim = (nl != nullptr);

            bool replaced = false;
            if (!subst_single_line(sub, rctx, data + line_start, line_end - line_start, &repl_tmp,
                                   &replaced)) {
                w->write_err = true;
                ok = false;
                break;
            }
            if (replaced) {
                any_change = true;
                if (line_start > emit && !csed_writer_write(w, data + emit, line_start - emit)) {
                    ok = false;
                    break;
                }
                if (repl_tmp.len > 0 && !csed_writer_write(w, repl_tmp.data, repl_tmp.len)) {
                    ok = false;
                    break;
                }
                if (has_delim && !csed_writer_write_ch(w, delim)) {
                    ok = false;
                    break;
                }
                emit = has_delim ? (line_end + 1) : line_end;
            }

            scan = has_delim ? (line_end + 1) : line_end;
            floor_off = scan;
        }

        if (ok) {
            if (!any_change && passthrough_out != nullptr) {
                *passthrough_out = true;
            } else {
                if (passthrough_out != nullptr) *passthrough_out = false;
                if (emit < len) {
                    ok = csed_writer_write(w, data + emit, len - emit);
                }
            }
        }
        ag_buf_destroy(&repl_tmp);
        return ok;
    }

    // Fast Case C: No literal prefilter — tight line loop with coalesced bulk untouched writes
    size_t emit = 0;
    size_t pos = 0;
    while (pos < len) {
        const char *nl = ag_simd_memchr(data + pos, (uint8_t)delim, len - pos);
        size_t line_end = nl != nullptr ? (size_t)(nl - data) : len;
        bool has_delim = (nl != nullptr);

        bool replaced = false;
        if (!subst_single_line(sub, rctx, data + pos, line_end - pos, &repl_tmp, &replaced)) {
            w->write_err = true;
            ok = false;
            break;
        }
        if (replaced) {
            any_change = true;
            if (pos > emit && !csed_writer_write(w, data + emit, pos - emit)) {
                ok = false;
                break;
            }
            if (repl_tmp.len > 0 && !csed_writer_write(w, repl_tmp.data, repl_tmp.len)) {
                ok = false;
                break;
            }
            if (has_delim && !csed_writer_write_ch(w, delim)) {
                ok = false;
                break;
            }
            emit = has_delim ? (line_end + 1) : line_end;
        }
        pos = has_delim ? (line_end + 1) : line_end;
    }

    if (ok) {
        if (!any_change && passthrough_out != nullptr) {
            *passthrough_out = true;
        } else {
            if (passthrough_out != nullptr) *passthrough_out = false;
            if (emit < len) {
                ok = csed_writer_write(w, data + emit, len - emit);
            }
        }
    }
    ag_buf_destroy(&repl_tmp);
    return ok;
}

static bool fast_translit_buf(const fast_plan_t *plan, const char *data, size_t len,
                              csed_writer_t *w, bool *passthrough_out) {
    if (passthrough_out != nullptr) {
        *passthrough_out = false;
    }
    const uint8_t *lut = plan->lut;
    if (w->mem_out != nullptr) {
        if (!ag_buf_reserve(w->mem_out, len)) {
            w->write_err = true;
            return false;
        }
        char *dst = w->mem_out->data + w->mem_out->len;
        const unsigned char *src = (const unsigned char *)data;
        size_t i = 0;
        for (; i + 4 <= len; i += 4) {
            dst[i] = (char)lut[src[i]];
            dst[i + 1] = (char)lut[src[i + 1]];
            dst[i + 2] = (char)lut[src[i + 2]];
            dst[i + 3] = (char)lut[src[i + 3]];
        }
        for (; i < len; ++i) {
            dst[i] = (char)lut[src[i]];
        }
        w->mem_out->len += len;
        w->mem_out->data[w->mem_out->len] = '\0';
        return true;
    }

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

static bool fast_filter_buf(const fast_plan_t *plan, const char *data, size_t len,
                            csed_writer_t *w, bool *passthrough_out) {
    const char *lit = plan->lit;
    size_t lit_len = plan->lit_len;
    bool icase = plan->lit_icase;
    char delim = plan->delim;

    if (plan->keep_matching) {
        if (passthrough_out != nullptr) *passthrough_out = false;
        size_t scan = 0;
        size_t floor_off = 0;
        while (scan < len) {
            const char *hit = simd_find_maybe_ci(data + scan, len - scan, lit, lit_len, icase);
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
    const char *first_hit = simd_find_maybe_ci(data, len, lit, lit_len, icase);
    if (first_hit == nullptr) {
        if (passthrough_out != nullptr) {
            *passthrough_out = true;
            return true;
        }
        return len == 0 || csed_writer_write(w, data, len);
    }
    if (passthrough_out != nullptr) *passthrough_out = false;

    size_t emit = 0;
    const char *hit = first_hit;
    while (hit != nullptr) {
        size_t hit_off = (size_t)(hit - data);
        size_t line_start = find_prev_delim(data, emit, hit_off, delim);
        if (line_start > emit && !csed_writer_write(w, data + emit, line_start - emit)) {
            return false;
        }
        size_t after_hit = hit_off + lit_len;
        const char *nl = ag_simd_memchr(data + after_hit, (uint8_t)delim, len - after_hit);
        size_t line_end = nl != nullptr ? (size_t)(nl - data) + 1 : len;
        emit = line_end;
        if (line_end >= len) {
            break;
        }
        hit = simd_find_maybe_ci(data + line_end, len - line_end, lit, lit_len, icase);
    }
    if (emit < len) {
        return csed_writer_write(w, data + emit, len - emit);
    }
    return true;
}

static bool fast_regex_filter_buf(const fast_plan_t *plan, csed_re_ctx_t *rctx, const char *data,
                                  size_t len, csed_writer_t *w, bool *passthrough_out) {
    char delim = plan->delim;
    const csed_regex_t *re = plan->re;

    if (plan->pf_len > 0) {
        const char *pf = plan->pf_lit;
        size_t pf_len = plan->pf_len;
        bool pf_ci = plan->pf_icase;

        if (plan->keep_matching) {
            if (passthrough_out != nullptr) *passthrough_out = false;
            size_t scan = 0;
            size_t floor_off = 0;
            while (scan < len) {
                const char *hit = simd_find_maybe_ci(data + scan, len - scan, pf, pf_len, pf_ci);
                if (hit == nullptr) {
                    break;
                }
                size_t hit_off = (size_t)(hit - data);
                size_t line_start = find_prev_delim(data, floor_off, hit_off, delim);
                size_t after_pf = hit_off + pf_len;
                const char *nl = ag_simd_memchr(data + after_pf, (uint8_t)delim, len - after_pf);
                size_t line_body_end = nl != nullptr ? (size_t)(nl - data) : len;
                size_t next_pos = nl != nullptr ? line_body_end + 1 : len;

                if (csed_regex_match_ctx(re, rctx, data + line_start, line_body_end - line_start, 0,
                                         nullptr)) {
                    if (!csed_writer_write(w, data + line_start, next_pos - line_start)) {
                        return false;
                    }
                }
                scan = next_pos;
                floor_off = next_pos;
            }
            return true;
        }

        // Drop matching lines with prefilter
        size_t emit = 0;
        size_t scan = 0;
        size_t floor_off = 0;
        bool dropped_any = false;
        while (scan < len) {
            const char *hit = simd_find_maybe_ci(data + scan, len - scan, pf, pf_len, pf_ci);
            if (hit == nullptr) {
                break;
            }
            size_t hit_off = (size_t)(hit - data);
            size_t line_start = find_prev_delim(data, floor_off, hit_off, delim);
            size_t after_pf = hit_off + pf_len;
            const char *nl = ag_simd_memchr(data + after_pf, (uint8_t)delim, len - after_pf);
            size_t line_body_end = nl != nullptr ? (size_t)(nl - data) : len;
            size_t next_pos = nl != nullptr ? line_body_end + 1 : len;

            if (csed_regex_match_ctx(re, rctx, data + line_start, line_body_end - line_start, 0,
                                     nullptr)) {
                dropped_any = true;
                if (line_start > emit && !csed_writer_write(w, data + emit, line_start - emit)) {
                    return false;
                }
                emit = next_pos;
            }
            scan = next_pos;
            floor_off = next_pos;
        }
        if (!dropped_any && passthrough_out != nullptr) {
            *passthrough_out = true;
            return true;
        }
        if (passthrough_out != nullptr) *passthrough_out = false;
        if (emit < len) {
            return csed_writer_write(w, data + emit, len - emit);
        }
        return true;
    }

    // No prefilter: tight line scan with coalesced bulk writes
    size_t emit = 0;
    size_t pos = 0;
    bool all_kept = true;
    if (plan->keep_matching) {
        if (passthrough_out != nullptr) *passthrough_out = false;
        size_t keep_start = SIZE_MAX;
        while (pos < len) {
            const char *nl = ag_simd_memchr(data + pos, (uint8_t)delim, len - pos);
            size_t body_end = nl != nullptr ? (size_t)(nl - data) : len;
            size_t next_pos = nl != nullptr ? body_end + 1 : len;
            if (csed_regex_match_ctx(re, rctx, data + pos, body_end - pos, 0, nullptr)) {
                if (keep_start == SIZE_MAX) keep_start = pos;
            } else if (keep_start != SIZE_MAX) {
                if (!csed_writer_write(w, data + keep_start, pos - keep_start)) {
                    return false;
                }
                keep_start = SIZE_MAX;
            }
            pos = next_pos;
        }
        if (keep_start != SIZE_MAX) {
            return csed_writer_write(w, data + keep_start, len - keep_start);
        }
        return true;
    }

    while (pos < len) {
        const char *nl = ag_simd_memchr(data + pos, (uint8_t)delim, len - pos);
        size_t body_end = nl != nullptr ? (size_t)(nl - data) : len;
        size_t next_pos = nl != nullptr ? body_end + 1 : len;
        if (csed_regex_match_ctx(re, rctx, data + pos, body_end - pos, 0, nullptr)) {
            all_kept = false;
            if (pos > emit && !csed_writer_write(w, data + emit, pos - emit)) {
                return false;
            }
            emit = next_pos;
        }
        pos = next_pos;
    }
    if (all_kept && passthrough_out != nullptr) {
        *passthrough_out = true;
        return true;
    }
    if (passthrough_out != nullptr) *passthrough_out = false;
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
        const char *nl = ag_simd_memchr(data + s_off, (uint8_t)plan->delim, len - s_off);
        size_t end_off = nl != nullptr ? (size_t)(nl - data) + 1 : len;
        return end_off == 0 || csed_writer_write(w, data, end_off);
    }

    bool reached_start = false;
    size_t start_off =
        find_line_start_buf(data, len, plan->start_line, plan->delim, &reached_start);

    if (!reached_start) {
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

static bool run_fast_on_buffer(const fast_plan_t *plan, csed_re_ctx_t *rctx, const char *data,
                               size_t len, csed_writer_t *w, int *exit_code_out,
                               bool *passthrough_out) {
    switch (plan->kind) {
    case FAST_SUBST_LIT_G:
        return fast_subst_buf(plan, data, len, w, passthrough_out);
    case FAST_SUBST_REGEX:
        return fast_subst_regex_buf(plan, rctx, data, len, w, passthrough_out);
    case FAST_TRANSLIT:
        return fast_translit_buf(plan, data, len, w, passthrough_out);
    case FAST_LIT_FILTER:
        return fast_filter_buf(plan, data, len, w, passthrough_out);
    case FAST_REGEX_FILTER:
        return fast_regex_filter_buf(plan, rctx, data, len, w, passthrough_out);
    case FAST_LINE_RANGE:
        if (passthrough_out != nullptr) *passthrough_out = false;
        return fast_line_range_buf(plan, data, len, w, exit_code_out);
    default:
        return false;
    }
}

// ============================================================================
// Bounded-Ring Multi-Threaded Parallel Chunk Pipeline (>= 4 MiB Regular Files)
// ============================================================================

constexpr size_t CSED_PARALLEL_MIN_SIZE = 4u * 1024u * 1024u;
constexpr size_t CSED_PARALLEL_CHUNK_SIZE = 1024u * 1024u;

typedef struct {
    size_t start;
    size_t end;
} csed_chunk_span_t;

typedef struct {
    ag_buf_t out;
    bool passthrough;
    bool ready;
    bool ok;
} csed_ring_slot_t;

typedef struct {
    const fast_plan_t *plan;
    const char *data;
    const csed_chunk_span_t *spans;
    size_t num_chunks;
    csed_ring_slot_t *slots;
    size_t ring_size;

    pthread_mutex_t mu;
    pthread_cond_t cv_space;
    pthread_cond_t cv_ready;
    size_t next_chunk;
    size_t written_chunk;
    bool abort_flag;
} csed_parallel_ctx_t;

static void *csed_parallel_worker(void *arg) {
#if defined(__APPLE__)
    (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif
    csed_parallel_ctx_t *ctx = (csed_parallel_ctx_t *)arg;
    csed_re_ctx_t *rctx =
        ctx->plan->re != nullptr ? csed_re_ctx_create(ctx->plan->re) : nullptr;

    for (;;) {
        (void)pthread_mutex_lock(&ctx->mu);
        if (ctx->abort_flag || ctx->next_chunk >= ctx->num_chunks) {
            (void)pthread_mutex_unlock(&ctx->mu);
            break;
        }
        size_t cid = ctx->next_chunk++;
        while (!ctx->abort_flag && cid >= ctx->written_chunk + ctx->ring_size) {
            (void)pthread_cond_wait(&ctx->cv_space, &ctx->mu);
        }
        bool aborted = ctx->abort_flag;
        (void)pthread_mutex_unlock(&ctx->mu);
        if (aborted) {
            break;
        }

        csed_ring_slot_t *slot = &ctx->slots[cid % ctx->ring_size];
        csed_chunk_span_t sp = ctx->spans[cid];
        slot->out.len = 0;

        csed_writer_t mem_w;
        csed_writer_init_mem(&mem_w, &slot->out);
        int dummy_code = 0;
        bool passthrough = false;
        bool ok = run_fast_on_buffer(ctx->plan, rctx, ctx->data + sp.start, sp.end - sp.start,
                                     &mem_w, &dummy_code, &passthrough);
        slot->passthrough = passthrough;
        slot->ok = ok && !mem_w.write_err;

        (void)pthread_mutex_lock(&ctx->mu);
        slot->ready = true;
        if (!slot->ok) {
            ctx->abort_flag = true;
            (void)pthread_cond_broadcast(&ctx->cv_space);
        }
        (void)pthread_cond_signal(&ctx->cv_ready);
        (void)pthread_mutex_unlock(&ctx->mu);
    }

    csed_re_ctx_destroy(rctx);
    return nullptr;
}

static size_t build_delim_chunks(const char *data, size_t len, char delim, size_t target_chunk,
                                 csed_chunk_span_t **spans_out) {
    size_t max_chunks = (len / target_chunk) + 2;
    csed_chunk_span_t *spans = (csed_chunk_span_t *)malloc(max_chunks * sizeof(csed_chunk_span_t));
    if (spans == nullptr) {
        return 0;
    }
    size_t count = 0;
    size_t pos = 0;
    while (pos < len) {
        size_t end = pos + target_chunk;
        if (end >= len) {
            end = len;
        } else {
            const char *dl = ag_simd_memchr(data + end, (uint8_t)delim, len - end);
            end = dl != nullptr ? (size_t)(dl - data) + 1 : len;
        }
        spans[count].start = pos;
        spans[count].end = end;
        count++;
        pos = end;
    }
    *spans_out = spans;
    return count;
}

static bool run_fast_parallel_mapped(const fast_plan_t *plan, const char *mapped, size_t fsize,
                                     csed_writer_t *writer) {
    long cpus = sysconf(_SC_NPROCESSORS_ONLN);
    size_t nthreads = cpus > 0 ? (size_t)cpus : 4;
    if (nthreads > 16) nthreads = 16;

    csed_chunk_span_t *spans = nullptr;
    size_t num_chunks =
        build_delim_chunks(mapped, fsize, plan->delim, CSED_PARALLEL_CHUNK_SIZE, &spans);
    if (num_chunks <= 1 || nthreads < 2) {
        free(spans);
        int dummy_code = 0;
        return run_fast_on_buffer(plan, nullptr, mapped, fsize, writer, &dummy_code, nullptr);
    }

    if (nthreads > num_chunks) {
        nthreads = num_chunks;
    }
    size_t ring_size = nthreads * 2;
    if (ring_size > num_chunks) {
        ring_size = num_chunks;
    }

    csed_ring_slot_t *slots = (csed_ring_slot_t *)calloc(ring_size, sizeof(csed_ring_slot_t));
    pthread_t *tids = (pthread_t *)malloc(nthreads * sizeof(pthread_t));
    if (slots == nullptr || tids == nullptr) {
        free(slots);
        free(tids);
        free(spans);
        int dummy_code = 0;
        return run_fast_on_buffer(plan, nullptr, mapped, fsize, writer, &dummy_code, nullptr);
    }

    csed_parallel_ctx_t ctx = {
        .plan = plan,
        .data = mapped,
        .spans = spans,
        .num_chunks = num_chunks,
        .slots = slots,
        .ring_size = ring_size,
    };
    (void)pthread_mutex_init(&ctx.mu, nullptr);
    (void)pthread_cond_init(&ctx.cv_space, nullptr);
    (void)pthread_cond_init(&ctx.cv_ready, nullptr);

    size_t spawned = 0;
    for (size_t t = 0; t < nthreads; ++t) {
        if (pthread_create(&tids[t], nullptr, csed_parallel_worker, &ctx) != 0) {
            break;
        }
        spawned++;
    }
    if (spawned == 0) {
        (void)pthread_cond_destroy(&ctx.cv_ready);
        (void)pthread_cond_destroy(&ctx.cv_space);
        (void)pthread_mutex_destroy(&ctx.mu);
        free(slots);
        free(tids);
        free(spans);
        int dummy_code = 0;
        return run_fast_on_buffer(plan, nullptr, mapped, fsize, writer, &dummy_code, nullptr);
    }

    bool ok = true;
    for (size_t w = 0; w < num_chunks; ++w) {
        csed_ring_slot_t *slot = &slots[w % ring_size];
        (void)pthread_mutex_lock(&ctx.mu);
        while (!slot->ready && !ctx.abort_flag) {
            (void)pthread_cond_wait(&ctx.cv_ready, &ctx.mu);
        }
        bool ready = slot->ready;
        (void)pthread_mutex_unlock(&ctx.mu);

        if (!ready || !slot->ok) {
            ok = false;
            (void)pthread_mutex_lock(&ctx.mu);
            ctx.abort_flag = true;
            (void)pthread_cond_broadcast(&ctx.cv_space);
            (void)pthread_mutex_unlock(&ctx.mu);
            break;
        }

        csed_chunk_span_t sp = spans[w];
        const char *wdata = slot->passthrough ? (mapped + sp.start) : slot->out.data;
        size_t wlen = slot->passthrough ? (sp.end - sp.start) : slot->out.len;
        if (wlen > 0 && !csed_writer_write(writer, wdata, wlen)) {
            ok = false;
        }

        slot->ready = false;
        slot->out.len = 0;

        (void)pthread_mutex_lock(&ctx.mu);
        ctx.written_chunk = w + 1;
        if (!ok) {
            ctx.abort_flag = true;
        }
        (void)pthread_cond_broadcast(&ctx.cv_space);
        (void)pthread_mutex_unlock(&ctx.mu);

        if (!ok) {
            break;
        }
    }

    for (size_t t = 0; t < spawned; ++t) {
        (void)pthread_join(tids[t], nullptr);
    }
    for (size_t s = 0; s < ring_size; ++s) {
        ag_buf_destroy(&slots[s].out);
    }
    (void)pthread_cond_destroy(&ctx.cv_ready);
    (void)pthread_cond_destroy(&ctx.cv_space);
    (void)pthread_mutex_destroy(&ctx.mu);
    free(slots);
    free(tids);
    free(spans);
    return ok;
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
            bool ok = (carry == 0) || fast_subst_buf(plan, buf, carry, w, nullptr);
            free(buf);
            return ok;
        }
        size_t total = carry + (size_t)n;
        if (total < lit_len) {
            carry = total;
            continue;
        }
        size_t pos = 0;
        size_t safe_end = total - (lit_len - 1);
        while (pos < safe_end) {
            const char *hit =
                simd_find_maybe_ci(buf + pos, total - pos, plan->lit, lit_len, plan->lit_icase);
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
        if (!fast_translit_buf(plan, buf, (size_t)n, w, nullptr)) {
            free(buf);
            return false;
        }
    }
}

static bool fast_line_chunk_stream(const fast_plan_t *plan, int fd, csed_writer_t *w,
                                   bool *read_err) {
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
            int dummy = 0;
            bool ok = (buf.len == 0) ||
                      run_fast_on_buffer(plan, nullptr, buf.data, buf.len, w, &dummy, nullptr);
            ag_buf_destroy(&buf);
            return ok;
        }
        buf.len += (size_t)n;

        size_t cut = buf.len;
        while (cut > 0 && buf.data[cut - 1] != delim) {
            cut--;
        }
        if (cut > 0) {
            int dummy = 0;
            if (!run_fast_on_buffer(plan, nullptr, buf.data, cut, w, &dummy, nullptr)) {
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
                const char *nl = ag_simd_memchr(buf + s_off, (uint8_t)delim, len - s_off);
                if (nl != nullptr) {
                    size_t e_off = (size_t)(nl - buf) + 1;
                    bool ok = csed_writer_write(w, buf, e_off);
                    free(buf);
                    return ok;
                }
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
    (void)run_fast_on_buffer(&plan, nullptr, input, input_len, writer, exit_code_out, nullptr);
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
                (void)run_fast_on_buffer(&plan, nullptr, "", 0, writer, exit_code_out, nullptr);
            } else {
                size_t fsize = (size_t)st.st_size;
                void *mapped = mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
                if (mapped != MAP_FAILED) {
                    did_mmap = true;
#ifdef MADV_SEQUENTIAL
                    (void)madvise(mapped, fsize, MADV_SEQUENTIAL);
#endif
                    bool ok;
                    if (fsize >= CSED_PARALLEL_MIN_SIZE &&
                        plan_is_parallel_stateless(plan.kind)) {
                        ok = run_fast_parallel_mapped(&plan, (const char *)mapped, fsize, writer);
                    } else {
                        ok = run_fast_on_buffer(&plan, nullptr, (const char *)mapped, fsize, writer,
                                                exit_code_out, nullptr);
                    }
                    if (!ok) {
                        *io_err_out = true;
                    }
                    (void)munmap(mapped, fsize);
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
            case FAST_SUBST_REGEX:
            case FAST_REGEX_FILTER:
                ok = fast_line_chunk_stream(&plan, fd, writer, &read_err);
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
