#include "csed.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

static void advise_sequential_fd(int fd) {
#if defined(__linux__) && defined(POSIX_FADV_SEQUENTIAL)
    (void)posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
#elif defined(__APPLE__) && defined(F_RDAHEAD)
    (void)fcntl(fd, F_RDAHEAD, 1);
#else
    (void)fd;
#endif
}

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

static bool fast_subst_buf(const fast_plan_t *plan, const char *data, size_t len,
                           csed_writer_t *w) {
    const char *lit = plan->lit;
    size_t lit_len = plan->lit_len;
    const char *repl = plan->repl;
    size_t repl_len = plan->repl_len;
    bool icase = plan->lit_icase;

    const char *hit = simd_find_maybe_ci(data, len, lit, lit_len, icase);
    if (hit == nullptr) {
        return len == 0 || csed_writer_write(w, data, len);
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
                                 size_t len, csed_writer_t *w) {
    if (len == 0) {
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

        if (ok && emit < len) {
            ok = csed_writer_write(w, data + emit, len - emit);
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

        if (ok && emit < len) {
            ok = csed_writer_write(w, data + emit, len - emit);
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

    if (ok && emit < len) {
        ok = csed_writer_write(w, data + emit, len - emit);
    }
    ag_buf_destroy(&repl_tmp);
    return ok;
}

static void translit_bytes(unsigned char *dst, const unsigned char *src, size_t len,
                           const uint8_t *lut) {
    size_t i = 0;
#if defined(__aarch64__)
    if (len >= 16) {
        uint8x16x4_t t0 = {
            {vld1q_u8(lut), vld1q_u8(lut + 16), vld1q_u8(lut + 32), vld1q_u8(lut + 48)}};
        uint8x16x4_t t1 = {
            {vld1q_u8(lut + 64), vld1q_u8(lut + 80), vld1q_u8(lut + 96), vld1q_u8(lut + 112)}};
        uint8x16x4_t t2 = {
            {vld1q_u8(lut + 128), vld1q_u8(lut + 144), vld1q_u8(lut + 160), vld1q_u8(lut + 176)}};
        uint8x16x4_t t3 = {
            {vld1q_u8(lut + 192), vld1q_u8(lut + 208), vld1q_u8(lut + 224), vld1q_u8(lut + 240)}};
        uint8x16_t c64 = vdupq_n_u8(64);
        uint8x16_t c128 = vdupq_n_u8(128);
        uint8x16_t c192 = vdupq_n_u8(192);
        for (; i + 16 <= len; i += 16) {
            uint8x16_t v = vld1q_u8(src + i);
            uint8x16_t r0 = vqtbl4q_u8(t0, v);
            uint8x16_t r1 = vqtbl4q_u8(t1, vsubq_u8(v, c64));
            uint8x16_t r2 = vqtbl4q_u8(t2, vsubq_u8(v, c128));
            uint8x16_t r3 = vqtbl4q_u8(t3, vsubq_u8(v, c192));
            vst1q_u8(dst + i, vorrq_u8(vorrq_u8(r0, r1), vorrq_u8(r2, r3)));
        }
    }
#endif
    for (; i + 4 <= len; i += 4) {
        dst[i] = lut[src[i]];
        dst[i + 1] = lut[src[i + 1]];
        dst[i + 2] = lut[src[i + 2]];
        dst[i + 3] = lut[src[i + 3]];
    }
    for (; i < len; ++i) {
        dst[i] = lut[src[i]];
    }
}

static bool fast_translit_buf(const fast_plan_t *plan, const char *data, size_t len,
                              csed_writer_t *w) {
    const uint8_t *lut = plan->lut;
    if (w->mem_out != nullptr) {
        if (!ag_buf_reserve(w->mem_out, len)) {
            w->write_err = true;
            return false;
        }
        translit_bytes((unsigned char *)(w->mem_out->data + w->mem_out->len),
                       (const unsigned char *)data, len, lut);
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
        translit_bytes((unsigned char *)tmp, (const unsigned char *)(data + off), n, lut);
        if (!csed_writer_write(w, tmp, n)) {
            return false;
        }
        off += n;
    }
    return true;
}

static bool fast_filter_buf(const fast_plan_t *plan, const char *data, size_t len,
                            csed_writer_t *w) {
    const char *lit = plan->lit;
    size_t lit_len = plan->lit_len;
    bool icase = plan->lit_icase;
    char delim = plan->delim;

    if (plan->keep_matching) {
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
        return len == 0 || csed_writer_write(w, data, len);
    }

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
                                  size_t len, csed_writer_t *w) {
    char delim = plan->delim;
    const csed_regex_t *re = plan->re;

    if (plan->pf_len > 0) {
        const char *pf = plan->pf_lit;
        size_t pf_len = plan->pf_len;
        bool pf_ci = plan->pf_icase;

        if (plan->keep_matching) {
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
                if (line_start > emit && !csed_writer_write(w, data + emit, line_start - emit)) {
                    return false;
                }
                emit = next_pos;
            }
            scan = next_pos;
            floor_off = next_pos;
        }
        if (emit < len) {
            return csed_writer_write(w, data + emit, len - emit);
        }
        return true;
    }

    // No prefilter: tight line scan with coalesced bulk writes
    size_t emit = 0;
    size_t pos = 0;
    if (plan->keep_matching) {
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
            if (pos > emit && !csed_writer_write(w, data + emit, pos - emit)) {
                return false;
            }
            emit = next_pos;
        }
        pos = next_pos;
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
                               size_t len, csed_writer_t *w, int *exit_code_out) {
    switch (plan->kind) {
    case FAST_SUBST_LIT_G:
        return fast_subst_buf(plan, data, len, w);
    case FAST_SUBST_REGEX:
        return fast_subst_regex_buf(plan, rctx, data, len, w);
    case FAST_TRANSLIT:
        return fast_translit_buf(plan, data, len, w);
    case FAST_LIT_FILTER:
        return fast_filter_buf(plan, data, len, w);
    case FAST_REGEX_FILTER:
        return fast_regex_filter_buf(plan, rctx, data, len, w);
    case FAST_LINE_RANGE:
        return fast_line_range_buf(plan, data, len, w, exit_code_out);
    default:
        return false;
    }
}

// ============================================================================
// Streaming fd Fast Paths (bounded 256 KiB chunks for large files & stdin)
// ============================================================================

static bool fast_subst_stream(const fast_plan_t *plan, int fd, csed_writer_t *w, bool *read_err) {
    size_t lit_len = plan->lit_len;
    size_t buf_cap = 0;
    if (ckd_add(&buf_cap, (size_t)CSED_IO_BUF_SIZE, lit_len)) {
        *read_err = true;
        return false;
    }
    char *buf = (char *)malloc(buf_cap);
    if (buf == nullptr) {
        *read_err = true;
        return false;
    }

    size_t carry = 0;
    for (;;) {
        ssize_t n = read(fd, buf + carry, CSED_IO_BUF_SIZE);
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
        translit_bytes((unsigned char *)buf, (const unsigned char *)buf, (size_t)n, plan->lut);
        if (!csed_writer_write(w, buf, (size_t)n)) {
            free(buf);
            return false;
        }
    }
}

static bool fast_line_chunk_stream(const fast_plan_t *plan, int fd, csed_writer_t *w,
                                   bool *read_err) {
    constexpr size_t INIT_CAP = CSED_IO_BUF_SIZE + 1;
    ag_buf_t buf;
    ag_buf_init(&buf);
    buf.data = (char *)malloc(INIT_CAP);
    if (buf.data == nullptr) {
        *read_err = true;
        return false;
    }
    buf.cap = INIT_CAP;
    buf.data[0] = '\0';

    char delim = plan->delim;

    for (;;) {
        size_t avail = buf.cap - 1 - buf.len;
        if (avail == 0) {
            if (!ag_buf_reserve(&buf, CSED_IO_BUF_SIZE)) {
                ag_buf_destroy(&buf);
                *read_err = true;
                return false;
            }
            avail = buf.cap - 1 - buf.len;
        }
        size_t to_read = avail < CSED_IO_BUF_SIZE ? avail : CSED_IO_BUF_SIZE;
        size_t prev_len = buf.len;
        ssize_t n = read(fd, buf.data + buf.len, to_read);
        if (n < 0) {
            if (errno == EINTR) continue;
            ag_buf_destroy(&buf);
            *read_err = true;
            return false;
        }
        if (n == 0) {
            int dummy = 0;
            bool ok = (buf.len == 0) ||
                      run_fast_on_buffer(plan, nullptr, buf.data, buf.len, w, &dummy);
            ag_buf_destroy(&buf);
            return ok;
        }
        buf.len += (size_t)n;
        buf.data[buf.len] = '\0';

        // Only scan the newly read region [prev_len..buf.len) for the last delimiter
        size_t cut = buf.len;
        while (cut > prev_len && buf.data[cut - 1] != delim) {
            cut--;
        }
        if (cut > prev_len) {
            int dummy = 0;
            if (!run_fast_on_buffer(plan, nullptr, buf.data, cut, w, &dummy)) {
                ag_buf_destroy(&buf);
                return false;
            }
            size_t rem = buf.len - cut;
            if (rem > 0) {
                memmove(buf.data, buf.data + cut, rem);
            }
            buf.len = rem;
            buf.data[rem] = '\0';
            if (buf.cap > INIT_CAP && rem <= CSED_IO_BUF_SIZE / 2) {
                csed_buf_shrink(&buf, INIT_CAP);
            }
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
    (void)run_fast_on_buffer(&plan, nullptr, input, input_len, writer, exit_code_out);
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
                (void)run_fast_on_buffer(&plan, nullptr, "", 0, writer, exit_code_out);
            } else if ((size_t)st.st_size < CSED_IO_BUF_SIZE) {
                size_t fsize = (size_t)st.st_size;
                void *mapped = mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
                if (mapped != MAP_FAILED) {
                    did_mmap = true;
#ifdef MADV_SEQUENTIAL
                    (void)madvise(mapped, fsize, MADV_SEQUENTIAL);
#endif
                    if (!run_fast_on_buffer(&plan, nullptr, (const char *)mapped, fsize, writer,
                                            exit_code_out)) {
                        *io_err_out = true;
                    }
                    (void)munmap(mapped, fsize);
                }
            } else {
                advise_sequential_fd(fd);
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
