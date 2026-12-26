#include "cyq.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static bool append_spaces(ag_buf_t *b, int n) {
    static const char spaces[] = "                                ";
    while (n > 0) {
        int chunk = n > 32 ? 32 : n;
        if (!ag_buf_append(b, spaces, (size_t)chunk)) return false;
        n -= chunk;
    }
    return true;
}

typedef struct {
    const cyq_kv_t *kv;
} kv_ptr_t;

static int cmp_kv_ptr(const void *a, const void *b) {
    const cyq_kv_t *ka = ((const kv_ptr_t *)a)->kv;
    const cyq_kv_t *kb = ((const kv_ptr_t *)b)->kv;
    size_t min_len = ka->key_len < kb->key_len ? ka->key_len : kb->key_len;
    if (min_len > 0) {
        int c = memcmp(ka->key, kb->key, min_len);
        if (c != 0) return c;
    }
    return ka->key_len < kb->key_len ? -1 : (ka->key_len > kb->key_len ? 1 : 0);
}

static bool get_sorted_entries(const cyq_map_t *m, bool sort_keys, kv_ptr_t *stack_buf,
                               size_t stack_cap, kv_ptr_t **out_arr, bool *out_heap) {
    *out_heap = false;
    kv_ptr_t *arr = stack_buf;
    if (m->len > stack_cap) {
        arr = (kv_ptr_t *)malloc(m->len * sizeof(kv_ptr_t));
        if (arr == nullptr) return false;
        *out_heap = true;
    }
    for (size_t i = 0; i < m->len; ++i) {
        arr[i].kv = &m->entries[i];
    }
    if (sort_keys && m->len > 1) {
        qsort(arr, m->len, sizeof(kv_ptr_t), cmp_kv_ptr);
    }
    *out_arr = arr;
    return true;
}

static bool append_double_fmt(ag_buf_t *out, double f, cyq_fmt_t fmt) {
    if (isnan(f)) {
        if (fmt == CYQ_FMT_JSON) return ag_buf_append(out, "null", 4);
        if (fmt == CYQ_FMT_YAML) return ag_buf_append(out, ".nan", 4);
        return ag_buf_append(out, "nan", 3);
    }
    if (isinf(f)) {
        if (fmt == CYQ_FMT_JSON) return ag_buf_append(out, "null", 4);
        if (fmt == CYQ_FMT_YAML) {
            return f < 0 ? ag_buf_append(out, "-.inf", 5) : ag_buf_append(out, ".inf", 4);
        }
        return f < 0 ? ag_buf_append(out, "-inf", 4) : ag_buf_append(out, "inf", 3);
    }
    char buf[64];
    int n = snprintf(buf, sizeof(buf), "%.17g", f);
    if (n <= 0 || (size_t)n >= sizeof(buf)) return false;
    // Ensure float representation stays a float (append .0 if no '.' or 'e'/'E')
    bool has_dot_or_e = false;
    for (int i = 0; i < n; ++i) {
        if (buf[i] == '.' || buf[i] == 'e' || buf[i] == 'E') {
            has_dot_or_e = true;
            break;
        }
    }
    if (!ag_buf_append(out, buf, (size_t)n)) return false;
    if (!has_dot_or_e && fmt != CYQ_FMT_PROPS) {
        if (!ag_buf_append(out, ".0", 2)) return false;
    }
    return true;
}

// ---------- JSON Emitter ----------

static bool emit_json_rec(const cyq_val_t *v, const cyq_emit_opts_t *opts, ag_buf_t *out,
                          int level) {
    if (v == nullptr || v->type == CYQ_NULL) {
        return ag_buf_append(out, "null", 4);
    }
    switch (v->type) {
    case CYQ_NULL:
        return ag_buf_append(out, "null", 4);
    case CYQ_BOOL:
        return v->u.b ? ag_buf_append(out, "true", 4) : ag_buf_append(out, "false", 5);
    case CYQ_INT:
        return ag_buf_append_i64(out, v->u.i);
    case CYQ_FLOAT:
        return append_double_fmt(out, v->u.f, CYQ_FMT_JSON);
    case CYQ_STR:
    case CYQ_DATETIME:
        return ag_buf_append_json_str(out, v->u.s.ptr, v->u.s.len);
    case CYQ_ARRAY: {
        if (v->u.arr.len == 0) {
            return ag_buf_append(out, "[]", 2);
        }
        int step = opts->indent > 0 ? opts->indent : 2;
        if (!ag_buf_append_ch(out, '[')) return false;
        if (!opts->compact && !ag_buf_append_ch(out, '\n')) return false;
        for (size_t i = 0; i < v->u.arr.len; ++i) {
            if (i > 0) {
                if (!ag_buf_append_ch(out, ',')) return false;
                if (!opts->compact && !ag_buf_append_ch(out, '\n')) return false;
            }
            if (!opts->compact && !append_spaces(out, (level + 1) * step)) return false;
            if (!emit_json_rec(v->u.arr.items[i], opts, out, level + 1)) return false;
        }
        if (!opts->compact) {
            if (!ag_buf_append_ch(out, '\n')) return false;
            if (!append_spaces(out, level * step)) return false;
        }
        return ag_buf_append_ch(out, ']');
    }
    case CYQ_MAP: {
        if (v->u.map.len == 0) {
            return ag_buf_append(out, "{}", 2);
        }
        int step = opts->indent > 0 ? opts->indent : 2;
        kv_ptr_t stack_buf[64];
        kv_ptr_t *entries = nullptr;
        bool heap = false;
        if (!get_sorted_entries(&v->u.map, opts->sort_keys, stack_buf, 64, &entries, &heap)) {
            return false;
        }
        bool ok = ag_buf_append_ch(out, '{');
        if (ok && !opts->compact) ok = ag_buf_append_ch(out, '\n');
        for (size_t i = 0; ok && i < v->u.map.len; ++i) {
            if (i > 0) {
                ok = ag_buf_append_ch(out, ',');
                if (ok && !opts->compact) ok = ag_buf_append_ch(out, '\n');
            }
            if (ok && !opts->compact) ok = append_spaces(out, (level + 1) * step);
            if (ok) ok = ag_buf_append_json_str(out, entries[i].kv->key, entries[i].kv->key_len);
            if (ok) ok = ag_buf_append(out, opts->compact ? ":" : ": ", opts->compact ? 1 : 2);
            if (ok) ok = emit_json_rec(entries[i].kv->val, opts, out, level + 1);
        }
        if (ok && !opts->compact) {
            ok = ag_buf_append_ch(out, '\n') && append_spaces(out, level * step);
        }
        if (ok) ok = ag_buf_append_ch(out, '}');
        if (heap) free(entries);
        return ok;
    }
    }
    return false;
}

// ---------- YAML Emitter ----------

static bool yaml_looks_like_keyword_or_num(const char *s, size_t len) {
    if (len == 0) return true;
    if (len == 1 && (s[0] == '~' || s[0] == '-' || s[0] == '?' || s[0] == ':')) return true;
    if ((len == 4 && (memcmp(s, "null", 4) == 0 || memcmp(s, "Null", 4) == 0 ||
                      memcmp(s, "NULL", 4) == 0 || memcmp(s, "true", 4) == 0 ||
                      memcmp(s, "True", 4) == 0 || memcmp(s, "TRUE", 4) == 0 ||
                      memcmp(s, ".inf", 4) == 0 || memcmp(s, ".Inf", 4) == 0 ||
                      memcmp(s, ".INF", 4) == 0 || memcmp(s, ".nan", 4) == 0 ||
                      memcmp(s, ".NaN", 4) == 0 || memcmp(s, ".NAN", 4) == 0)) ||
        (len == 5 && (memcmp(s, "false", 5) == 0 || memcmp(s, "False", 5) == 0 ||
                      memcmp(s, "FALSE", 5) == 0 || memcmp(s, "+.inf", 5) == 0 ||
                      memcmp(s, "-.inf", 5) == 0)) ||
        (len == 3 && (memcmp(s, "yes", 3) == 0 || memcmp(s, "Yes", 3) == 0 ||
                      memcmp(s, "YES", 3) == 0 || memcmp(s, "off", 3) == 0 ||
                      memcmp(s, "Off", 3) == 0 || memcmp(s, "OFF", 3) == 0)) ||
        (len == 2 && (memcmp(s, "no", 2) == 0 || memcmp(s, "No", 2) == 0 ||
                      memcmp(s, "NO", 2) == 0 || memcmp(s, "on", 2) == 0 ||
                      memcmp(s, "On", 2) == 0 || memcmp(s, "ON", 2) == 0))) {
        return true;
    }
    // Check if it looks like a valid YAML number (decimal int, hex, octal, binary, or float)
    if (len >= 3 && s[0] == '0' && (s[1] == 'x' || s[1] == 'o' || s[1] == 'b')) {
        bool valid_base = true;
        for (size_t j = 2; j < len; ++j) {
            char c = s[j];
            bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F') ||
                      c == '_';
            if (!ok) {
                valid_base = false;
                break;
            }
        }
        if (valid_base) return true;
    }
    size_t i = 0;
    if (s[i] == '+' || s[i] == '-') i++;
    if (i < len && ((s[i] >= '0' && s[i] <= '9') || s[i] == '.')) {
        size_t int_d = 0;
        while (i < len && ((s[i] >= '0' && s[i] <= '9') || s[i] == '_')) {
            if (s[i] != '_') int_d++;
            i++;
        }
        size_t frac_d = 0;
        if (i < len && s[i] == '.') {
            i++;
            while (i < len && ((s[i] >= '0' && s[i] <= '9') || s[i] == '_')) {
                if (s[i] != '_') frac_d++;
                i++;
            }
        }
        bool has_exp = false;
        size_t exp_d = 0;
        if (i < len && (s[i] == 'e' || s[i] == 'E') && (int_d > 0 || frac_d > 0)) {
            has_exp = true;
            i++;
            if (i < len && (s[i] == '+' || s[i] == '-')) i++;
            while (i < len && ((s[i] >= '0' && s[i] <= '9') || s[i] == '_')) {
                if (s[i] != '_') exp_d++;
                i++;
            }
        }
        if (i == len && (int_d > 0 || frac_d > 0) && (!has_exp || exp_d > 0)) {
            return true;
        }
    }
    return false;
}

static bool yaml_needs_quoting(const char *s, size_t len, bool is_key) {
    if (len == 0) return true;
    if (s[0] == ' ' || s[0] == '\t' || s[len - 1] == ' ' || s[len - 1] == '\t') return true;
    if (yaml_looks_like_keyword_or_num(s, len)) return true;

    unsigned char first = (unsigned char)s[0];
    if (first == '-' || first == '?' || first == ':' || first == ',' || first == '[' ||
        first == ']' || first == '{' || first == '}' || first == '#' || first == '&' ||
        first == '*' || first == '!' || first == '|' || first == '>' || first == '\'' ||
        first == '"' || first == '%' || first == '@' || first == '`') {
        return true;
    }
    for (size_t i = 0; i < len; ++i) {
        unsigned char c = (unsigned char)s[i];
        if (c < 0x20 || c == 0x7F) return true;
        if (c == ':' && (i + 1 == len || s[i + 1] == ' ' || s[i + 1] == '\t')) return true;
        if (c == '#' && i > 0 && (s[i - 1] == ' ' || s[i - 1] == '\t')) return true;
        if (is_key && (c == '[' || c == ']' || c == '{' || c == '}' || c == ',')) return true;
    }
    return false;
}

static bool yaml_can_block_scalar(const char *s, size_t len) {
    bool has_nl = false;
    for (size_t i = 0; i < len; ++i) {
        unsigned char c = (unsigned char)s[i];
        if (c == '\n') {
            has_nl = true;
        } else if (c < 0x20 && c != '\t') {
            return false;
        } else if (c == 0x7F) {
            return false;
        }
    }
    return has_nl;
}

static bool emit_yaml_str(const char *s, size_t len, int indent, bool is_key, ag_buf_t *out) {
    if (!is_key && yaml_can_block_scalar(s, len)) {
        // Choose chomp indicator
        const char *hdr = "|-";
        size_t body_len = len;
        if (len >= 2 && s[len - 1] == '\n' && s[len - 2] == '\n') {
            hdr = "|+";
            body_len = len - 1;
        } else if (len >= 1 && s[len - 1] == '\n') {
            hdr = "|";
            body_len = len - 1;
        }
        if (!ag_buf_append_str(out, hdr)) return false;
        if (!ag_buf_append_ch(out, '\n')) return false;
        size_t pos = 0;
        while (pos <= body_len) {
            const char *nl = (const char *)memchr(s + pos, '\n', body_len - pos);
            size_t line_len = nl != nullptr ? (size_t)(nl - (s + pos)) : (body_len - pos);
            if (line_len > 0) {
                if (!append_spaces(out, indent)) return false;
                if (!ag_buf_append(out, s + pos, line_len)) return false;
            }
            if (nl == nullptr) break;
            if (!ag_buf_append_ch(out, '\n')) return false;
            pos += line_len + 1;
        }
        return true;
    }
    if (yaml_needs_quoting(s, len, is_key)) {
        return ag_buf_append_json_str(out, s, len);
    }
    return ag_buf_append(out, s, len);
}

static bool emit_yaml_rec(const cyq_val_t *v, const cyq_emit_opts_t *opts, ag_buf_t *out,
                          int indent, bool inline_first) {
    if (v == nullptr || v->type == CYQ_NULL) {
        return ag_buf_append(out, "null", 4);
    }
    int step = opts->indent > 0 ? opts->indent : 2;
    switch (v->type) {
    case CYQ_NULL:
        return ag_buf_append(out, "null", 4);
    case CYQ_BOOL:
        return v->u.b ? ag_buf_append(out, "true", 4) : ag_buf_append(out, "false", 5);
    case CYQ_INT:
        return ag_buf_append_i64(out, v->u.i);
    case CYQ_FLOAT:
        return append_double_fmt(out, v->u.f, CYQ_FMT_YAML);
    case CYQ_STR:
    case CYQ_DATETIME:
        return emit_yaml_str(v->u.s.ptr, v->u.s.len, indent + step, false, out);
    case CYQ_ARRAY: {
        if (v->u.arr.len == 0) {
            return ag_buf_append(out, "[]", 2);
        }
        for (size_t i = 0; i < v->u.arr.len; ++i) {
            if (i > 0) {
                if (!ag_buf_append_ch(out, '\n')) return false;
                if (!append_spaces(out, indent)) return false;
            } else if (!inline_first) {
                if (!append_spaces(out, indent)) return false;
            }
            const cyq_val_t *item = v->u.arr.items[i];
            if (item != nullptr &&
                ((item->type == CYQ_MAP && item->u.map.len > 0) ||
                 (item->type == CYQ_ARRAY && item->u.arr.len > 0))) {
                if (!ag_buf_append(out, "- ", 2)) return false;
                if (!emit_yaml_rec(item, opts, out, indent + 2, true)) return false;
            } else {
                if (!ag_buf_append(out, "- ", 2)) return false;
                if (!emit_yaml_rec(item, opts, out, indent + 2, true)) return false;
            }
        }
        return true;
    }
    case CYQ_MAP: {
        if (v->u.map.len == 0) {
            return ag_buf_append(out, "{}", 2);
        }
        kv_ptr_t stack_buf[64];
        kv_ptr_t *entries = nullptr;
        bool heap = false;
        if (!get_sorted_entries(&v->u.map, opts->sort_keys, stack_buf, 64, &entries, &heap)) {
            return false;
        }
        bool ok = true;
        for (size_t i = 0; ok && i < v->u.map.len; ++i) {
            if (i > 0) {
                ok = ag_buf_append_ch(out, '\n') && append_spaces(out, indent);
            } else if (!inline_first) {
                ok = append_spaces(out, indent);
            }
            if (!ok) break;
            const cyq_kv_t *kv = entries[i].kv;
            ok = emit_yaml_str(kv->key, kv->key_len, indent, true, out);
            if (!ok) break;
            const cyq_val_t *val = kv->val;
            bool complex_nonempty =
                val != nullptr &&
                ((val->type == CYQ_MAP && val->u.map.len > 0) ||
                 (val->type == CYQ_ARRAY && val->u.arr.len > 0));
            if (complex_nonempty) {
                ok = ag_buf_append(out, ":\n", 2);
                if (ok) ok = emit_yaml_rec(val, opts, out, indent + step, false);
            } else {
                ok = ag_buf_append(out, ": ", 2);
                if (ok) ok = emit_yaml_rec(val, opts, out, indent, true);
            }
        }
        if (heap) free(entries);
        return ok;
    }
    }
    return false;
}

// ---------- TOML Emitter ----------

static bool toml_is_bare_key(const char *s, size_t len) {
    if (len == 0) return false;
    for (size_t i = 0; i < len; ++i) {
        char c = s[i];
        bool ok = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') ||
                  c == '_' || c == '-';
        if (!ok) return false;
    }
    return true;
}

static bool emit_toml_key(const char *s, size_t len, ag_buf_t *out) {
    if (toml_is_bare_key(s, len)) {
        return ag_buf_append(out, s, len);
    }
    return ag_buf_append_json_str(out, s, len);
}

static bool is_toml_aot(const cyq_val_t *v) {
    if (v == nullptr || v->type != CYQ_ARRAY || v->u.arr.len == 0) return false;
    for (size_t i = 0; i < v->u.arr.len; ++i) {
        if (v->u.arr.items[i] == nullptr || v->u.arr.items[i]->type != CYQ_MAP) return false;
    }
    return true;
}

static bool emit_toml_inline_val(const cyq_val_t *v, const cyq_emit_opts_t *opts, ag_buf_t *out);

static bool emit_toml_inline_map(const cyq_val_t *v, const cyq_emit_opts_t *opts, ag_buf_t *out) {
    kv_ptr_t stack_buf[32];
    kv_ptr_t *entries = nullptr;
    bool heap = false;
    if (!get_sorted_entries(&v->u.map, opts->sort_keys, stack_buf, 32, &entries, &heap)) {
        return false;
    }
    bool ok = ag_buf_append(out, "{ ", 2);
    size_t emitted = 0;
    for (size_t i = 0; ok && i < v->u.map.len; ++i) {
        const cyq_kv_t *kv = entries[i].kv;
        if (kv->val == nullptr || kv->val->type == CYQ_NULL) continue;
        if (emitted > 0) ok = ag_buf_append(out, ", ", 2);
        if (ok) ok = emit_toml_key(kv->key, kv->key_len, out);
        if (ok) ok = ag_buf_append(out, " = ", 3);
        if (ok) ok = emit_toml_inline_val(kv->val, opts, out);
        emitted++;
    }
    if (ok) {
        if (emitted == 0) {
            out->len--; // replace "{ " with "{}"
            ok = ag_buf_append_ch(out, '}');
        } else {
            ok = ag_buf_append(out, " }", 2);
        }
    }
    if (heap) free(entries);
    return ok;
}

static bool emit_toml_inline_val(const cyq_val_t *v, const cyq_emit_opts_t *opts, ag_buf_t *out) {
    if (v == nullptr || v->type == CYQ_NULL) {
        return ag_buf_append(out, "\"\"", 2);
    }
    switch (v->type) {
    case CYQ_NULL:
        return ag_buf_append(out, "\"\"", 2);
    case CYQ_BOOL:
        return v->u.b ? ag_buf_append(out, "true", 4) : ag_buf_append(out, "false", 5);
    case CYQ_INT:
        return ag_buf_append_i64(out, v->u.i);
    case CYQ_FLOAT:
        return append_double_fmt(out, v->u.f, CYQ_FMT_TOML);
    case CYQ_STR:
        return ag_buf_append_json_str(out, v->u.s.ptr, v->u.s.len);
    case CYQ_DATETIME:
        return ag_buf_append(out, v->u.s.ptr, v->u.s.len);
    case CYQ_ARRAY: {
        if (!ag_buf_append_ch(out, '[')) return false;
        size_t emitted = 0;
        for (size_t i = 0; i < v->u.arr.len; ++i) {
            if (v->u.arr.items[i] == nullptr || v->u.arr.items[i]->type == CYQ_NULL) continue;
            if (emitted > 0 && !ag_buf_append(out, ", ", 2)) return false;
            if (!emit_toml_inline_val(v->u.arr.items[i], opts, out)) return false;
            emitted++;
        }
        return ag_buf_append_ch(out, ']');
    }
    case CYQ_MAP:
        return emit_toml_inline_map(v, opts, out);
    }
    return false;
}

static bool map_has_only_subtables(const cyq_val_t *v) {
    if (v == nullptr || v->type != CYQ_MAP || v->u.map.len == 0) return false;
    for (size_t i = 0; i < v->u.map.len; ++i) {
        const cyq_val_t *val = v->u.map.entries[i].val;
        if (val == nullptr || val->type == CYQ_NULL) continue;
        if (val->type == CYQ_MAP && (val->flags & CYQ_FLAG_TOML_INLINE) == 0) continue;
        if (is_toml_aot(val)) continue;
        return false;
    }
    return true;
}

static bool emit_toml_table(const cyq_val_t *map, const char *prefix, size_t prefix_len,
                            const cyq_emit_opts_t *opts, ag_buf_t *out, bool *any_emitted) {
    kv_ptr_t stack_buf[64];
    kv_ptr_t *entries = nullptr;
    bool heap = false;
    if (!get_sorted_entries(&map->u.map, opts->sort_keys, stack_buf, 64, &entries, &heap)) {
        return false;
    }

    bool ok = true;
    // Pass 1: scalar, inline-table, and regular array entries
    for (size_t i = 0; ok && i < map->u.map.len; ++i) {
        const cyq_kv_t *kv = entries[i].kv;
        const cyq_val_t *val = kv->val;
        if (val == nullptr || val->type == CYQ_NULL) continue;
        if (val->type == CYQ_MAP && (val->flags & CYQ_FLAG_TOML_INLINE) == 0) continue;
        if (is_toml_aot(val)) continue;

        ok = emit_toml_key(kv->key, kv->key_len, out) && ag_buf_append(out, " = ", 3) &&
             emit_toml_inline_val(val, opts, out) && ag_buf_append_ch(out, '\n');
        *any_emitted = true;
    }

    // Pass 2: sub-tables and arrays of tables
    for (size_t i = 0; ok && i < map->u.map.len; ++i) {
        const cyq_kv_t *kv = entries[i].kv;
        const cyq_val_t *val = kv->val;
        if (val == nullptr || val->type == CYQ_NULL) continue;

        if (val->type == CYQ_MAP && (val->flags & CYQ_FLAG_TOML_INLINE) == 0) {
            ag_buf_t sub;
            ag_buf_init(&sub);
            if (prefix_len > 0) {
                ok = ag_buf_append(&sub, prefix, prefix_len) && ag_buf_append_ch(&sub, '.');
            }
            if (ok) ok = emit_toml_key(kv->key, kv->key_len, &sub);
            if (ok && (!map_has_only_subtables(val) || val->u.map.len == 0)) {
                if (*any_emitted) ok = ag_buf_append_ch(out, '\n');
                if (ok) {
                    ok = ag_buf_append_ch(out, '[') && ag_buf_append(out, sub.data, sub.len) &&
                         ag_buf_append(out, "]\n", 2);
                }
                *any_emitted = true;
            }
            if (ok) ok = emit_toml_table(val, sub.data, sub.len, opts, out, any_emitted);
            ag_buf_destroy(&sub);
        } else if (is_toml_aot(val)) {
            ag_buf_t sub;
            ag_buf_init(&sub);
            if (prefix_len > 0) {
                ok = ag_buf_append(&sub, prefix, prefix_len) && ag_buf_append_ch(&sub, '.');
            }
            if (ok) ok = emit_toml_key(kv->key, kv->key_len, &sub);
            for (size_t j = 0; ok && j < val->u.arr.len; ++j) {
                if (*any_emitted) ok = ag_buf_append_ch(out, '\n');
                if (ok) {
                    ok = ag_buf_append(out, "[[", 2) && ag_buf_append(out, sub.data, sub.len) &&
                         ag_buf_append(out, "]]\n", 3);
                }
                *any_emitted = true;
                if (ok) {
                    ok = emit_toml_table(val->u.arr.items[j], sub.data, sub.len, opts, out,
                                         any_emitted);
                }
            }
            ag_buf_destroy(&sub);
        }
    }

    if (heap) free(entries);
    return ok;
}

// ---------- Props Emitter ----------

static bool emit_props_rec(const cyq_val_t *v, const char *prefix, size_t prefix_len,
                           const cyq_emit_opts_t *opts, ag_buf_t *out) {
    if (v == nullptr || v->type == CYQ_NULL) {
        if (prefix_len > 0) {
            return ag_buf_append(out, prefix, prefix_len) && ag_buf_append(out, " = \n", 4);
        }
        return true;
    }
    switch (v->type) {
    case CYQ_NULL:
        return true;
    case CYQ_BOOL:
        if (prefix_len > 0 && (!ag_buf_append(out, prefix, prefix_len) ||
                               !ag_buf_append(out, " = ", 3))) {
            return false;
        }
        return ag_buf_append_str(out, v->u.b ? "true\n" : "false\n");
    case CYQ_INT:
        if (prefix_len > 0 && (!ag_buf_append(out, prefix, prefix_len) ||
                               !ag_buf_append(out, " = ", 3))) {
            return false;
        }
        return ag_buf_append_i64(out, v->u.i) && ag_buf_append_ch(out, '\n');
    case CYQ_FLOAT:
        if (prefix_len > 0 && (!ag_buf_append(out, prefix, prefix_len) ||
                               !ag_buf_append(out, " = ", 3))) {
            return false;
        }
        return append_double_fmt(out, v->u.f, CYQ_FMT_PROPS) && ag_buf_append_ch(out, '\n');
    case CYQ_STR:
    case CYQ_DATETIME:
        if (prefix_len > 0 && (!ag_buf_append(out, prefix, prefix_len) ||
                               !ag_buf_append(out, " = ", 3))) {
            return false;
        }
        for (size_t i = 0; i < v->u.s.len; ++i) {
            char c = v->u.s.ptr[i];
            if (c == '\n') {
                if (!ag_buf_append(out, "\\n", 2)) return false;
            } else if (c == '\r') {
                if (!ag_buf_append(out, "\\r", 2)) return false;
            } else if (!ag_buf_append_ch(out, c)) {
                return false;
            }
        }
        return ag_buf_append_ch(out, '\n');
    case CYQ_ARRAY: {
        for (size_t i = 0; i < v->u.arr.len; ++i) {
            ag_buf_t sub;
            ag_buf_init(&sub);
            bool ok = true;
            if (prefix_len > 0) {
                ok = ag_buf_append(&sub, prefix, prefix_len) && ag_buf_append_ch(&sub, '.');
            }
            if (ok) ok = ag_buf_append_u64(&sub, (uint64_t)i);
            if (ok) ok = emit_props_rec(v->u.arr.items[i], sub.data, sub.len, opts, out);
            ag_buf_destroy(&sub);
            if (!ok) return false;
        }
        return true;
    }
    case CYQ_MAP: {
        kv_ptr_t stack_buf[64];
        kv_ptr_t *entries = nullptr;
        bool heap = false;
        if (!get_sorted_entries(&v->u.map, opts->sort_keys, stack_buf, 64, &entries, &heap)) {
            return false;
        }
        bool ok = true;
        for (size_t i = 0; ok && i < v->u.map.len; ++i) {
            const cyq_kv_t *kv = entries[i].kv;
            ag_buf_t sub;
            ag_buf_init(&sub);
            if (prefix_len > 0) {
                ok = ag_buf_append(&sub, prefix, prefix_len) && ag_buf_append_ch(&sub, '.');
            }
            if (ok) ok = ag_buf_append(&sub, kv->key, kv->key_len);
            if (ok) ok = emit_props_rec(kv->val, sub.data, sub.len, opts, out);
            ag_buf_destroy(&sub);
        }
        if (heap) free(entries);
        return ok;
    }
    }
    return false;
}

// ---------- Public Emit API ----------

bool cyq_emit_val(const cyq_val_t *v, const cyq_emit_opts_t *opts, ag_buf_t *out, cyq_err_t *err) {
    if (opts->raw_output && v != nullptr && (v->type == CYQ_STR || v->type == CYQ_DATETIME)) {
        return ag_buf_append(out, v->u.s.ptr, v->u.s.len) && ag_buf_append_ch(out, '\n');
    }

    switch (opts->format) {
    case CYQ_FMT_JSON:
        return emit_json_rec(v, opts, out, 0) && ag_buf_append_ch(out, '\n');
    case CYQ_FMT_AUTO:
    case CYQ_FMT_YAML:
        return emit_yaml_rec(v, opts, out, 0, true) && ag_buf_append_ch(out, '\n');
    case CYQ_FMT_TOML: {
        if (v == nullptr || v->type != CYQ_MAP) {
            // Match yq v4 behavior: scalar/array query results from TOML emit cleanly as YAML/raw
            (void)err;
            return emit_yaml_rec(v, opts, out, 0, true) && ag_buf_append_ch(out, '\n');
        }
        bool any = false;
        return emit_toml_table(v, "", 0, opts, out, &any);
    }
    case CYQ_FMT_PROPS:
        return emit_props_rec(v, "", 0, opts, out);
    }
    return false;
}

bool cyq_emit_docs(const cyq_val_list_t *docs, const cyq_emit_opts_t *opts, ag_buf_t *out,
                   cyq_err_t *err) {
    for (size_t i = 0; i < docs->len; ++i) {
        if (i > 0 && (opts->format == CYQ_FMT_YAML || opts->format == CYQ_FMT_AUTO) &&
            !(opts->raw_output && docs->items[i] != nullptr &&
              (docs->items[i]->type == CYQ_STR || docs->items[i]->type == CYQ_DATETIME))) {
            if (!ag_buf_append(out, "---\n", 4)) return false;
        }
        if (!cyq_emit_val(docs->items[i], opts, out, err)) return false;
    }
    return true;
}

// ---------- Format Auto-Detection ----------

static bool eq_ci_ext(const char *ext, const char *target) {
    while (*ext != '\0' && *target != '\0') {
        if (tolower((unsigned char)*ext) != tolower((unsigned char)*target)) return false;
        ext++;
        target++;
    }
    return *ext == '\0' && *target == '\0';
}

cyq_fmt_t cyq_detect_fmt_path(const char *path) {
    if (path == nullptr) return CYQ_FMT_AUTO;
    const char *dot = strrchr(path, '.');
    if (dot == nullptr) return CYQ_FMT_AUTO;
    if (eq_ci_ext(dot, ".yaml") || eq_ci_ext(dot, ".yml")) return CYQ_FMT_YAML;
    if (eq_ci_ext(dot, ".toml")) return CYQ_FMT_TOML;
    if (eq_ci_ext(dot, ".json") || eq_ci_ext(dot, ".jsonl") || eq_ci_ext(dot, ".ndjson")) {
        return CYQ_FMT_JSON;
    }
    return CYQ_FMT_AUTO;
}

cyq_fmt_t cyq_detect_fmt_content(const char *src, size_t len) {
    size_t i = 0;
    if (len >= 3 && (unsigned char)src[0] == 0xEF && (unsigned char)src[1] == 0xBB &&
        (unsigned char)src[2] == 0xBF) {
        i = 3;
    }
    while (i < len && (src[i] == ' ' || src[i] == '\t' || src[i] == '\r' || src[i] == '\n')) {
        i++;
    }
    if (i >= len) return CYQ_FMT_YAML;

    // Leading '{' -> JSON
    if (src[i] == '{') {
        return CYQ_FMT_JSON;
    }

    // Leading '[' -> distinguish JSON array vs TOML table header [table] / [[aot]]
    if (src[i] == '[') {
        size_t line_end = i;
        while (line_end < len && src[line_end] != '\n' && src[line_end] != '\r') line_end++;
        // Look for next non-blank/comment line after this line
        size_t next = line_end;
        while (next < len) {
            if (src[next] == ' ' || src[next] == '\t' || src[next] == '\r' || src[next] == '\n') {
                next++;
            } else if (src[next] == '#') {
                while (next < len && src[next] != '\n') next++;
            } else {
                break;
            }
        }
        // Check if line looks like TOML header: [bare/quoted.key] followed by ws/comment/EOL
        size_t trim_end = line_end;
        // Strip trailing comment on header line
        bool in_q = false;
        char qc = 0;
        for (size_t k = i; k < line_end; ++k) {
            if (!in_q && (src[k] == '"' || src[k] == '\'')) {
                in_q = true;
                qc = src[k];
            } else if (in_q && src[k] == qc) {
                in_q = false;
            } else if (!in_q && src[k] == '#') {
                trim_end = k;
                break;
            }
        }
        while (trim_end > i && (src[trim_end - 1] == ' ' || src[trim_end - 1] == '\t')) trim_end--;
        bool ends_bracket = (trim_end > i + 1 && src[trim_end - 1] == ']');
        bool has_comma = false;
        for (size_t k = i + 1; k + 1 < trim_end; ++k) {
            if (src[k] == ',' || src[k] == '{') {
                has_comma = true;
                break;
            }
        }
        if (ends_bracket && !has_comma && next < len) {
            // Check if subsequent line has '=' (TOML key = val) or '[' (another table)
            size_t nl2 = next;
            while (nl2 < len && src[nl2] != '\n' && src[nl2] != '\r') nl2++;
            if (src[next] == '[' || memchr(src + next, '=', nl2 - next) != nullptr) {
                return CYQ_FMT_TOML;
            }
        }
        // Check for unquoted bare identifier inside [foo] with nothing after (e.g. empty TOML table)
        if (ends_bracket && !has_comma && i + 1 < trim_end - 1) {
            char c1 = src[i + 1];
            if ((c1 >= 'A' && c1 <= 'Z') || (c1 >= 'a' && c1 <= 'z') || c1 == '_') {
                // Not valid JSON (JSON strings must be quoted, only true/false/null allowed)
                size_t inner_len = trim_end - i - 2;
                const char *inner = src + i + 1;
                if (!((inner_len == 4 && memcmp(inner, "true", 4) == 0) ||
                      (inner_len == 5 && memcmp(inner, "false", 5) == 0) ||
                      (inner_len == 4 && memcmp(inner, "null", 4) == 0))) {
                    return CYQ_FMT_TOML;
                }
            }
        }
        return CYQ_FMT_JSON;
    }

    // Skip leading comments and blank lines to inspect first content line
    while (i < len) {
        while (i < len && (src[i] == ' ' || src[i] == '\t' || src[i] == '\r' || src[i] == '\n')) {
            i++;
        }
        if (i < len && src[i] == '#') {
            while (i < len && src[i] != '\n') i++;
            continue;
        }
        break;
    }
    if (i >= len) return CYQ_FMT_YAML;

    if (i + 3 <= len && memcmp(src + i, "---", 3) == 0 &&
        (i + 3 == len || src[i + 3] == ' ' || src[i + 3] == '\t' || src[i + 3] == '\r' ||
         src[i + 3] == '\n')) {
        return CYQ_FMT_YAML;
    }
    if (src[i] == '[') {
        return CYQ_FMT_TOML;
    }

    // Scan first content line for `key = val` (TOML) vs `key: val` (YAML)
    size_t line_end = i;
    while (line_end < len && src[line_end] != '\n' && src[line_end] != '\r') line_end++;
    bool in_q = false;
    char qc = 0;
    for (size_t k = i; k < line_end; ++k) {
        char c = src[k];
        if (!in_q && (c == '"' || c == '\'')) {
            in_q = true;
            qc = c;
        } else if (in_q && c == '\\' && qc == '"' && k + 1 < line_end) {
            k++;
        } else if (in_q && c == qc) {
            in_q = false;
        } else if (!in_q) {
            if (c == '#') break;
            if (c == ':' && (k + 1 == line_end || src[k + 1] == ' ' || src[k + 1] == '\t')) {
                return CYQ_FMT_YAML;
            }
            if (c == '=' && (k + 1 == line_end || src[k + 1] != '=')) {
                return CYQ_FMT_TOML;
            }
        }
    }
    return CYQ_FMT_YAML;
}
