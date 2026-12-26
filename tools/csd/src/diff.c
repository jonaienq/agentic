#include "csd.h"

#include <limits.h>
#include <stdio.h>

typedef struct {
    const char *ptr;
    size_t len;    // length excluding trailing '\n'
    uint64_t hash; // hash of ptr[0..len) mixed with has_nl
    bool has_nl;
} diff_line_t;

typedef enum : uint8_t {
    DIFF_OP_EQ = 0,
    DIFF_OP_DEL = 1,
    DIFF_OP_INS = 2,
} diff_op_kind_t;

typedef struct {
    diff_op_kind_t kind;
    size_t old_idx; // 0-based index into old_lines (for EQ / DEL)
    size_t new_idx; // 0-based index into new_lines (for EQ / INS)
} diff_op_t;

static bool split_lines(const char *data, size_t len, diff_line_t **out_lines, size_t *out_count) {
    *out_lines = nullptr;
    *out_count = 0;
    if (len == 0) {
        return true;
    }

    size_t nl_count = ag_simd_count_nl(data, len);
    size_t max_lines = nl_count + (data[len - 1] == '\n' ? 0 : 1);
    diff_line_t *lines = (diff_line_t *)malloc(max_lines * sizeof(diff_line_t));
    if (lines == nullptr) {
        return false;
    }

    size_t idx = 0;
    size_t pos = 0;
    while (pos < len) {
        const char *nl = ag_simd_memchr(data + pos, '\n', len - pos);
        size_t line_len;
        bool has_nl;
        if (nl != nullptr) {
            line_len = (size_t)(nl - (data + pos));
            has_nl = true;
        } else {
            line_len = len - pos;
            has_nl = false;
        }
        uint64_t h = ag_hash_bytes(data + pos, line_len) ^ (has_nl ? 0x9e3779b97f4a7c15ULL : 0ULL);
        lines[idx++] = (diff_line_t){
            .ptr = data + pos,
            .len = line_len,
            .hash = h,
            .has_nl = has_nl,
        };
        pos += line_len + (has_nl ? 1 : 0);
    }

    *out_lines = lines;
    *out_count = idx;
    return true;
}

AG_INLINE bool diff_line_eq(const diff_line_t *a, const diff_line_t *b) {
    if (a->hash != b->hash || a->len != b->len || a->has_nl != b->has_nl) {
        return false;
    }
    return a->len == 0 || memcmp(a->ptr, b->ptr, a->len) == 0;
}

static bool compute_middle_ops(const diff_line_t *old_lines, size_t old_base, size_t n,
                               const diff_line_t *new_lines, size_t new_base, size_t m,
                               diff_op_t **out_ops, size_t *out_count) {
    *out_ops = nullptr;
    *out_count = 0;

    if (n == 0 && m == 0) {
        return true;
    }
    if (n == 0) {
        diff_op_t *ops = (diff_op_t *)malloc(m * sizeof(diff_op_t));
        if (ops == nullptr) return false;
        for (size_t j = 0; j < m; ++j) {
            ops[j] = (diff_op_t){.kind = DIFF_OP_INS, .old_idx = old_base, .new_idx = new_base + j};
        }
        *out_ops = ops;
        *out_count = m;
        return true;
    }
    if (m == 0) {
        diff_op_t *ops = (diff_op_t *)malloc(n * sizeof(diff_op_t));
        if (ops == nullptr) return false;
        for (size_t i = 0; i < n; ++i) {
            ops[i] = (diff_op_t){.kind = DIFF_OP_DEL, .old_idx = old_base + i, .new_idx = new_base};
        }
        *out_ops = ops;
        *out_count = n;
        return true;
    }

    // Bounded Myers O((N+M)D) shortest edit script
    constexpr int MAX_MYERS_D = 1024;
    size_t max_ops = 0;
    size_t ops_bytes = 0;
    if (ckd_add(&max_ops, n, m) || ckd_mul(&ops_bytes, max_ops, sizeof(diff_op_t))) {
        return false;
    }

    if (n > (size_t)(INT_MAX / 2) || m > (size_t)(INT_MAX / 2)) {
        diff_op_t *ops = (diff_op_t *)malloc(ops_bytes);
        if (ops == nullptr) return false;
        size_t cnt = 0;
        for (size_t i = 0; i < n; ++i) {
            ops[cnt++] =
                (diff_op_t){.kind = DIFF_OP_DEL, .old_idx = old_base + i, .new_idx = new_base};
        }
        for (size_t j = 0; j < m; ++j) {
            ops[cnt++] =
                (diff_op_t){.kind = DIFF_OP_INS, .old_idx = old_base + n, .new_idx = new_base + j};
        }
        *out_ops = ops;
        *out_count = cnt;
        return true;
    }

    int max_d = (max_ops < (size_t)MAX_MYERS_D) ? (int)max_ops : MAX_MYERS_D;
    int offset = max_d + 2;
    size_t v_len = (size_t)(2 * max_d + 5);

    int *v = (int *)calloc(v_len, sizeof(int));
    int **trace = (int **)calloc((size_t)(max_d + 1), sizeof(int *));
    if (v == nullptr || trace == nullptr) {
        free(v);
        free(trace);
        return false;
    }

    int found_d = -1;
    for (int d = 0; d <= max_d; ++d) {
        for (int k = -d; k <= d; k += 2) {
            int x;
            if (k == -d || (k != d && v[offset + k - 1] < v[offset + k + 1])) {
                x = v[offset + k + 1];
            } else {
                x = v[offset + k - 1] + 1;
            }
            int y = x - k;
            while (x >= 0 && y >= 0 && (size_t)x < n && (size_t)y < m &&
                   diff_line_eq(&old_lines[old_base + (size_t)x],
                                &new_lines[new_base + (size_t)y])) {
                x++;
                y++;
            }
            v[offset + k] = x;
            if (x == (int)n && y == (int)m) {
                found_d = d;
                break;
            }
        }
        if (found_d >= 0) {
            break;
        }
        size_t snap_len = (size_t)(2 * d + 1);
        trace[d] = (int *)malloc(snap_len * sizeof(int));
        if (trace[d] == nullptr) {
            for (int i = 0; i < d; ++i) free(trace[i]);
            free(trace);
            free(v);
            return false;
        }
        memcpy(trace[d], &v[offset - d], snap_len * sizeof(int));
    }

    bool ok = true;
    diff_op_t *ops = (diff_op_t *)malloc(ops_bytes);
    if (ops == nullptr) {
        ok = false;
    } else if (found_d < 0) {
        // Fallback when edit distance exceeds MAX_MYERS_D: emit block DEL + block INS
        size_t cnt = 0;
        for (size_t i = 0; i < n; ++i) {
            ops[cnt++] =
                (diff_op_t){.kind = DIFF_OP_DEL, .old_idx = old_base + i, .new_idx = new_base};
        }
        for (size_t j = 0; j < m; ++j) {
            ops[cnt++] =
                (diff_op_t){.kind = DIFF_OP_INS, .old_idx = old_base + n, .new_idx = new_base + j};
        }
        *out_ops = ops;
        *out_count = cnt;
    } else {
        // Backtrack shortest edit script in reverse order
        size_t cnt = 0;
        int x = (int)n;
        int y = (int)m;
        for (int d = found_d; d > 0; --d) {
            const int *prev_v = trace[d - 1];
            int k = x - y;
            int prev_k;
            if (k == -d || (k != d && prev_v[(k - 1) + (d - 1)] < prev_v[(k + 1) + (d - 1)])) {
                prev_k = k + 1;
            } else {
                prev_k = k - 1;
            }
            int prev_x = prev_v[prev_k + (d - 1)];
            int prev_y = prev_x - prev_k;

            while (x > prev_x && y > prev_y) {
                x--;
                y--;
                ops[cnt++] = (diff_op_t){.kind = DIFF_OP_EQ,
                                         .old_idx = old_base + (size_t)x,
                                         .new_idx = new_base + (size_t)y};
            }
            if (x == prev_x && y > 0) {
                y--;
                ops[cnt++] = (diff_op_t){.kind = DIFF_OP_INS,
                                         .old_idx = old_base + (size_t)x,
                                         .new_idx = new_base + (size_t)y};
            } else if (x > 0) {
                x--;
                ops[cnt++] = (diff_op_t){.kind = DIFF_OP_DEL,
                                         .old_idx = old_base + (size_t)x,
                                         .new_idx = new_base + (size_t)y};
            }
        }
        while (x > 0 && y > 0) {
            x--;
            y--;
            ops[cnt++] = (diff_op_t){.kind = DIFF_OP_EQ,
                                     .old_idx = old_base + (size_t)x,
                                     .new_idx = new_base + (size_t)y};
        }

        // Reverse ops in-place
        for (size_t i = 0, j = cnt; i < j / 2; ++i) {
            diff_op_t tmp = ops[i];
            ops[i] = ops[j - 1 - i];
            ops[j - 1 - i] = tmp;
        }
        *out_ops = ops;
        *out_count = cnt;
    }

    for (int i = 0; i <= max_d; ++i) {
        free(trace[i]);
    }
    free(trace);
    free(v);
    return ok;
}

static bool emit_diff_line(ag_buf_t *out, char prefix, const diff_line_t *line, bool use_color) {
    if (use_color) {
        if (prefix == '-') {
            if (!ag_buf_append_str(out, "\x1b[31m")) return false;
        } else if (prefix == '+') {
            if (!ag_buf_append_str(out, "\x1b[32m")) return false;
        }
    }
    if (!ag_buf_append_ch(out, prefix)) return false;
    if (line->len > 0 && !ag_buf_append(out, line->ptr, line->len)) return false;
    if (use_color && (prefix == '-' || prefix == '+')) {
        if (!ag_buf_append_str(out, "\x1b[0m")) return false;
    }
    if (!ag_buf_append_ch(out, '\n')) return false;
    if (!line->has_nl) {
        if (!ag_buf_append_str(out, "\\ No newline at end of file\n")) return false;
    }
    return true;
}

bool csd_unified_diff(const char *path, const char *old_data, size_t old_len, const char *new_data,
                      size_t new_len, size_t context_lines, bool use_color, ag_buf_t *out) {
    if (old_len == new_len && (old_len == 0 || memcmp(old_data, new_data, old_len) == 0)) {
        return true;
    }

    diff_line_t *old_lines = nullptr;
    diff_line_t *new_lines = nullptr;
    size_t old_n = 0;
    size_t new_n = 0;

    if (!split_lines(old_data, old_len, &old_lines, &old_n) ||
        !split_lines(new_data, new_len, &new_lines, &new_n)) {
        free(old_lines);
        free(new_lines);
        return false;
    }

    // Trim common prefix & suffix lines
    size_t prefix = 0;
    while (prefix < old_n && prefix < new_n &&
           diff_line_eq(&old_lines[prefix], &new_lines[prefix])) {
        prefix++;
    }
    size_t suffix = 0;
    while (suffix < (old_n - prefix) && suffix < (new_n - prefix) &&
           diff_line_eq(&old_lines[old_n - 1 - suffix], &new_lines[new_n - 1 - suffix])) {
        suffix++;
    }

    size_t mid_old = old_n - prefix - suffix;
    size_t mid_new = new_n - prefix - suffix;

    diff_op_t *mid_ops = nullptr;
    size_t mid_count = 0;
    if (!compute_middle_ops(old_lines, prefix, mid_old, new_lines, prefix, mid_new, &mid_ops,
                            &mid_count)) {
        free(old_lines);
        free(new_lines);
        return false;
    }

    // Build full edit script (prefix EQ + mid_ops + suffix EQ)
    size_t total_ops = prefix + mid_count + suffix;
    diff_op_t *all_ops = (diff_op_t *)malloc((total_ops > 0 ? total_ops : 1) * sizeof(diff_op_t));
    if (all_ops == nullptr) {
        free(mid_ops);
        free(old_lines);
        free(new_lines);
        return false;
    }

    size_t op_i = 0;
    for (size_t i = 0; i < prefix; ++i) {
        all_ops[op_i++] = (diff_op_t){.kind = DIFF_OP_EQ, .old_idx = i, .new_idx = i};
    }
    if (mid_count > 0) {
        memcpy(all_ops + op_i, mid_ops, mid_count * sizeof(diff_op_t));
        op_i += mid_count;
    }
    for (size_t i = 0; i < suffix; ++i) {
        all_ops[op_i++] = (diff_op_t){.kind = DIFF_OP_EQ,
                                      .old_idx = old_n - suffix + i,
                                      .new_idx = new_n - suffix + i};
    }
    free(mid_ops);

    // Check if there are any actual changes
    bool has_change = false;
    for (size_t i = 0; i < total_ops; ++i) {
        if (all_ops[i].kind != DIFF_OP_EQ) {
            has_change = true;
            break;
        }
    }

    bool ok = true;
    if (has_change) {
        // Header: --- a/<path> / +++ b/<path>
        if (use_color) ok &= ag_buf_append_str(out, "\x1b[1m");
        ok &= ag_buf_append_str(out, "--- a/");
        ok &= ag_buf_append_str(out, path);
        if (use_color) ok &= ag_buf_append_str(out, "\x1b[0m");
        ok &= ag_buf_append_ch(out, '\n');

        if (use_color) ok &= ag_buf_append_str(out, "\x1b[1m");
        ok &= ag_buf_append_str(out, "+++ b/");
        ok &= ag_buf_append_str(out, path);
        if (use_color) ok &= ag_buf_append_str(out, "\x1b[0m");
        ok &= ag_buf_append_ch(out, '\n');

        // Emit hunks with `context_lines` context, merging overlapping hunks
        size_t eff_ctx = context_lines > total_ops ? total_ops : context_lines;
        size_t merge_gap = 0;
        bool merge_all = ckd_mul(&merge_gap, eff_ctx, 2u);
        size_t pos = 0;
        while (ok && pos < total_ops) {
            while (pos < total_ops && all_ops[pos].kind == DIFF_OP_EQ) {
                pos++;
            }
            if (pos >= total_ops) {
                break;
            }

            size_t hunk_start = pos > eff_ctx ? pos - eff_ctx : 0;
            size_t last_change = pos;
            size_t scan = pos + 1;
            while (scan < total_ops) {
                if (all_ops[scan].kind != DIFF_OP_EQ) {
                    if (merge_all || scan - last_change - 1 <= merge_gap) {
                        last_change = scan;
                    } else {
                        break;
                    }
                }
                scan++;
            }
            size_t hunk_end = 0;
            if (ckd_add(&hunk_end, last_change + 1, eff_ctx) || hunk_end > total_ops) {
                hunk_end = total_ops;
            }

            // Compute old_start, old_cnt, new_start, new_cnt
            size_t old_cnt = 0;
            size_t new_cnt = 0;
            size_t first_old = SIZE_MAX;
            size_t first_new = SIZE_MAX;
            for (size_t i = hunk_start; i < hunk_end; ++i) {
                if (all_ops[i].kind == DIFF_OP_EQ || all_ops[i].kind == DIFF_OP_DEL) {
                    if (first_old == SIZE_MAX) first_old = all_ops[i].old_idx;
                    old_cnt++;
                }
                if (all_ops[i].kind == DIFF_OP_EQ || all_ops[i].kind == DIFF_OP_INS) {
                    if (first_new == SIZE_MAX) first_new = all_ops[i].new_idx;
                    new_cnt++;
                }
            }
            size_t old_start = old_cnt == 0 ? all_ops[hunk_start].old_idx : (first_old + 1);
            size_t new_start = new_cnt == 0 ? all_ops[hunk_start].new_idx : (first_new + 1);

            char hdr[128];
            int hlen = snprintf(hdr, sizeof(hdr), "@@ -%zu,%zu +%zu,%zu @@", old_start, old_cnt,
                                new_start, new_cnt);
            if (hlen < 0) {
                ok = false;
                break;
            }
            if (use_color) ok &= ag_buf_append_str(out, "\x1b[36m");
            ok &= ag_buf_append(out, hdr, (size_t)hlen);
            if (use_color) ok &= ag_buf_append_str(out, "\x1b[0m");
            ok &= ag_buf_append_ch(out, '\n');

            for (size_t i = hunk_start; ok && i < hunk_end; ++i) {
                switch (all_ops[i].kind) {
                case DIFF_OP_EQ:
                    ok &= emit_diff_line(out, ' ', &old_lines[all_ops[i].old_idx], use_color);
                    break;
                case DIFF_OP_DEL:
                    ok &= emit_diff_line(out, '-', &old_lines[all_ops[i].old_idx], use_color);
                    break;
                case DIFF_OP_INS:
                    ok &= emit_diff_line(out, '+', &new_lines[all_ops[i].new_idx], use_color);
                    break;
                }
            }

            pos = hunk_end;
        }
    }

    free(all_ops);
    free(old_lines);
    free(new_lines);
    return ok;
}
