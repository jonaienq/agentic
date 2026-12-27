#include "ctypos.h"

#include <errno.h>
#include <limits.h>
#include <pthread.h>
#include <regex.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(AGENTIC_HAVE_PCRE2)
#include <pcre2.h>
#if defined(AGENTIC_PCRE2_DLOPEN)
#include <dlfcn.h>
#endif
#endif

// ============================================================================
// Lazy dlopen PCRE2 JIT + POSIX regex fallback
// ============================================================================

#if defined(AGENTIC_HAVE_PCRE2)
typedef pcre2_code *(*fn_pcre2_compile_t)(PCRE2_SPTR, PCRE2_SIZE, uint32_t, int *, PCRE2_SIZE *,
                                          pcre2_compile_context *);
typedef int (*fn_pcre2_jit_compile_t)(pcre2_code *, uint32_t);
typedef void (*fn_pcre2_code_free_t)(pcre2_code *);
typedef pcre2_match_data *(*fn_pcre2_match_data_create_t)(uint32_t, pcre2_general_context *);
typedef void (*fn_pcre2_match_data_free_t)(pcre2_match_data *);
typedef pcre2_match_context *(*fn_pcre2_match_context_create_t)(pcre2_general_context *);
typedef void (*fn_pcre2_match_context_free_t)(pcre2_match_context *);
typedef int (*fn_pcre2_set_match_limit_t)(pcre2_match_context *, uint32_t);
typedef int (*fn_pcre2_set_depth_limit_t)(pcre2_match_context *, uint32_t);
typedef int (*fn_pcre2_match_t)(const pcre2_code *, PCRE2_SPTR, PCRE2_SIZE, PCRE2_SIZE, uint32_t,
                                pcre2_match_data *, pcre2_match_context *);
typedef PCRE2_SIZE *(*fn_pcre2_get_ovector_pointer_t)(pcre2_match_data *);

// Bound PCRE2 backtracking & recursion depth to mitigate catastrophic ReDoS in _typos.toml.
constexpr uint32_t CT_PCRE2_MATCH_LIMIT = 250000u;
constexpr uint32_t CT_PCRE2_DEPTH_LIMIT = 2000u;

typedef struct {
    bool loaded;
    fn_pcre2_compile_t compile;
    fn_pcre2_jit_compile_t jit_compile;
    fn_pcre2_code_free_t code_free;
    fn_pcre2_match_data_create_t match_data_create;
    fn_pcre2_match_data_free_t match_data_free;
    fn_pcre2_match_context_create_t match_context_create;
    fn_pcre2_match_context_free_t match_context_free;
    fn_pcre2_set_match_limit_t set_match_limit;
    fn_pcre2_set_depth_limit_t set_depth_limit;
    fn_pcre2_match_t match;
    fn_pcre2_get_ovector_pointer_t get_ovector_pointer;
} ct_pcre2_api_t;

static ct_pcre2_api_t g_pcre2;
static pthread_once_t g_pcre2_once = PTHREAD_ONCE_INIT;

static void ct_pcre2_load_once(void) {
#if defined(AGENTIC_PCRE2_DLOPEN)
    void *h = dlopen(AGENTIC_PCRE2_LIB_PATH, RTLD_LAZY | RTLD_LOCAL);
    if (h == nullptr) {
#if defined(__APPLE__)
        h = dlopen("libpcre2-8.0.dylib", RTLD_LAZY | RTLD_LOCAL);
#else
        h = dlopen("libpcre2-8.so.0", RTLD_LAZY | RTLD_LOCAL);
#endif
    }
    if (h == nullptr) {
        g_pcre2.loaded = false;
        return;
    }
    void *s_compile = dlsym(h, "pcre2_compile_8");
    void *s_jit = dlsym(h, "pcre2_jit_compile_8");
    void *s_free = dlsym(h, "pcre2_code_free_8");
    void *s_md_create = dlsym(h, "pcre2_match_data_create_8");
    void *s_md_free = dlsym(h, "pcre2_match_data_free_8");
    void *s_mc_create = dlsym(h, "pcre2_match_context_create_8");
    void *s_mc_free = dlsym(h, "pcre2_match_context_free_8");
    void *s_set_mlim = dlsym(h, "pcre2_set_match_limit_8");
    void *s_set_dlim = dlsym(h, "pcre2_set_depth_limit_8");
    void *s_match = dlsym(h, "pcre2_match_8");
    void *s_ovec = dlsym(h, "pcre2_get_ovector_pointer_8");
    if (!s_compile || !s_free || !s_md_create || !s_md_free || !s_match || !s_ovec) {
        dlclose(h);
        g_pcre2.loaded = false;
        return;
    }
    memcpy(&g_pcre2.compile, &s_compile, sizeof(s_compile));
    memcpy(&g_pcre2.jit_compile, &s_jit, sizeof(s_jit));
    memcpy(&g_pcre2.code_free, &s_free, sizeof(s_free));
    memcpy(&g_pcre2.match_data_create, &s_md_create, sizeof(s_md_create));
    memcpy(&g_pcre2.match_data_free, &s_md_free, sizeof(s_md_free));
    memcpy(&g_pcre2.match_context_create, &s_mc_create, sizeof(s_mc_create));
    memcpy(&g_pcre2.match_context_free, &s_mc_free, sizeof(s_mc_free));
    memcpy(&g_pcre2.set_match_limit, &s_set_mlim, sizeof(s_set_mlim));
    memcpy(&g_pcre2.set_depth_limit, &s_set_dlim, sizeof(s_set_dlim));
    memcpy(&g_pcre2.match, &s_match, sizeof(s_match));
    memcpy(&g_pcre2.get_ovector_pointer, &s_ovec, sizeof(s_ovec));
    g_pcre2.loaded = true;
#else
    g_pcre2.compile = pcre2_compile_8;
    g_pcre2.jit_compile = pcre2_jit_compile_8;
    g_pcre2.code_free = pcre2_code_free_8;
    g_pcre2.match_data_create = pcre2_match_data_create_8;
    g_pcre2.match_data_free = pcre2_match_data_free_8;
    g_pcre2.match_context_create = pcre2_match_context_create_8;
    g_pcre2.match_context_free = pcre2_match_context_free_8;
    g_pcre2.set_match_limit = pcre2_set_match_limit_8;
    g_pcre2.set_depth_limit = pcre2_set_depth_limit_8;
    g_pcre2.match = pcre2_match_8;
    g_pcre2.get_ovector_pointer = pcre2_get_ovector_pointer_8;
    g_pcre2.loaded = true;
#endif
}

static bool ct_pcre2_ensure_loaded(void) {
    pthread_once(&g_pcre2_once, ct_pcre2_load_once);
    return g_pcre2.loaded;
}
#endif

struct ct_regex_s {
    bool use_pcre2;
#if defined(AGENTIC_HAVE_PCRE2)
    pcre2_code *pcre;
#endif
    regex_t posix;
    bool posix_valid;
};

struct ct_regex_scratch_s {
#if defined(AGENTIC_HAVE_PCRE2)
    pcre2_match_data *md;
    pcre2_match_context *mctx;
#else
    int unused;
#endif
};

static ct_regex_t *ct_regex_compile(const char *pat, size_t len, bool *used_pcre2,
                                    char *err_buf, size_t err_cap) {
    ct_regex_t *re = (ct_regex_t *)calloc(1, sizeof(ct_regex_t));
    if (re == nullptr) {
        return nullptr;
    }

#if defined(AGENTIC_HAVE_PCRE2)
    if (ct_pcre2_ensure_loaded()) {
        int errcode = 0;
        PCRE2_SIZE erroff = 0;
        uint32_t opts = PCRE2_UTF | PCRE2_MULTILINE;
#if defined(PCRE2_MATCH_INVALID_UTF)
        opts |= PCRE2_MATCH_INVALID_UTF;
#endif
        re->pcre = g_pcre2.compile((PCRE2_SPTR)pat, (PCRE2_SIZE)len, opts, &errcode, &erroff,
                                   nullptr);
        if (re->pcre != nullptr) {
            if (g_pcre2.jit_compile != nullptr) {
                (void)g_pcre2.jit_compile(re->pcre, PCRE2_JIT_COMPLETE);
            }
            re->use_pcre2 = true;
            if (used_pcre2 != nullptr) {
                *used_pcre2 = true;
            }
            return re;
        }
        // Invalid regex pattern
        if (err_buf != nullptr && err_cap > 0) {
            snprintf(err_buf, err_cap, "invalid PCRE2 regex at offset %zu: %.*s",
                     (size_t)erroff, (int)(len > 80 ? 80 : len), pat);
        }
        free(re);
        return nullptr;
    }
#endif

    // POSIX ERE fallback
    (void)used_pcre2;
    if (len > 0 && memchr(pat, '\0', len) != nullptr) {
        if (err_buf != nullptr && err_cap > 0) {
            snprintf(err_buf, err_cap, "invalid POSIX regex: embedded NUL byte");
        }
        free(re);
        return nullptr;
    }
    char *zpat = (char *)malloc(len + 1);
    if (zpat == nullptr) {
        free(re);
        return nullptr;
    }
    memcpy(zpat, pat, len);
    zpat[len] = '\0';
    int rc = regcomp(&re->posix, zpat, REG_EXTENDED | REG_NEWLINE);
    free(zpat);
    if (rc != 0) {
        if (err_buf != nullptr && err_cap > 0) {
            char msg[128];
            regerror(rc, &re->posix, msg, sizeof(msg));
            snprintf(err_buf, err_cap, "invalid POSIX regex: %s", msg);
        }
        free(re);
        return nullptr;
    }
    re->posix_valid = true;
    re->use_pcre2 = false;
    return re;
}

static void ct_regex_free(ct_regex_t *re) {
    if (re == nullptr) {
        return;
    }
#if defined(AGENTIC_HAVE_PCRE2)
    if (re->use_pcre2 && re->pcre != nullptr && g_pcre2.loaded) {
        g_pcre2.code_free(re->pcre);
    }
#endif
    if (re->posix_valid) {
        regfree(&re->posix);
    }
    free(re);
}

ct_regex_scratch_t *ct_regex_scratch_create(const ct_config_t *cfg) {
    if (cfg->ignore_re_len == 0 && cfg->ignore_ident_re_len == 0 && cfg->ignore_word_re_len == 0) {
        return nullptr;
    }
    ct_regex_scratch_t *s = (ct_regex_scratch_t *)calloc(1, sizeof(ct_regex_scratch_t));
    if (s == nullptr) {
        return nullptr;
    }
#if defined(AGENTIC_HAVE_PCRE2)
    if (cfg->pcre2_active && g_pcre2.loaded) {
        s->md = g_pcre2.match_data_create(16, nullptr);
        if (g_pcre2.match_context_create != nullptr) {
            s->mctx = g_pcre2.match_context_create(nullptr);
            if (s->mctx != nullptr) {
                if (g_pcre2.set_match_limit != nullptr) {
                    (void)g_pcre2.set_match_limit(s->mctx, CT_PCRE2_MATCH_LIMIT);
                }
                if (g_pcre2.set_depth_limit != nullptr) {
                    (void)g_pcre2.set_depth_limit(s->mctx, CT_PCRE2_DEPTH_LIMIT);
                }
            }
        }
    }
#endif
    return s;
}

void ct_regex_scratch_destroy(ct_regex_scratch_t *s) {
    if (s == nullptr) {
        return;
    }
#if defined(AGENTIC_HAVE_PCRE2)
    if (s->md != nullptr && g_pcre2.loaded) {
        g_pcre2.match_data_free(s->md);
    }
    if (s->mctx != nullptr && g_pcre2.loaded && g_pcre2.match_context_free != nullptr) {
        g_pcre2.match_context_free(s->mctx);
    }
#endif
    free(s);
}

bool ct_regex_matches_token(ct_regex_t *re, ct_regex_scratch_t *s,
                            const char *tok, size_t len) {
    if (re == nullptr) {
        return false;
    }
#if defined(AGENTIC_HAVE_PCRE2)
    if (re->use_pcre2 && s != nullptr && s->md != nullptr) {
        int rc = g_pcre2.match(re->pcre, (PCRE2_SPTR)tok, (PCRE2_SIZE)len, 0, 0, s->md, s->mctx);
        return rc >= 0;
    }
#else
    (void)s;
#endif
    if (re->posix_valid) {
        char stack_buf[256];
        char *tmp = stack_buf;
        if (len >= sizeof(stack_buf)) {
            tmp = (char *)malloc(len + 1);
            if (tmp == nullptr) return false;
        }
        memcpy(tmp, tok, len);
        tmp[len] = '\0';
        int rc = regexec(&re->posix, tmp, 0, nullptr, 0);
        if (tmp != stack_buf) free(tmp);
        return rc == 0;
    }
    return false;
}

static bool push_span(ct_span_t **spans, size_t *len, size_t *cap, size_t start, size_t end) {
    if (*len == *cap) {
        size_t ncap = *cap == 0 ? 16 : *cap * 2;
        ct_span_t *ns = (ct_span_t *)realloc(*spans, ncap * sizeof(ct_span_t));
        if (ns == nullptr) {
            return false;
        }
        *spans = ns;
        *cap = ncap;
    }
    (*spans)[(*len)++] = (ct_span_t){.start = start, .end = end};
    return true;
}

size_t ct_regex_find_spans(ct_regex_t *re, ct_regex_scratch_t *s,
                           const char *buf, size_t len,
                           ct_span_t **spans, size_t *spans_len, size_t *spans_cap) {
    size_t added = 0;
    if (re == nullptr || len == 0) {
        return 0;
    }
#if defined(AGENTIC_HAVE_PCRE2)
    if (re->use_pcre2 && s != nullptr && s->md != nullptr) {
        size_t off = 0;
        while (off < len) {
            int rc = g_pcre2.match(re->pcre, (PCRE2_SPTR)buf, (PCRE2_SIZE)len,
                                   (PCRE2_SIZE)off, 0, s->md, s->mctx);
            if (rc < 0) {
                break;
            }
            PCRE2_SIZE *ov = g_pcre2.get_ovector_pointer(s->md);
            size_t mstart = (size_t)ov[0];
            size_t mend = (size_t)ov[1];
            if (mend > mstart) {
                if (!push_span(spans, spans_len, spans_cap, mstart, mend)) {
                    break;
                }
                added++;
                off = mend;
            } else {
                off = mend + 1;
                while (off < len && (((unsigned char)buf[off] & 0xC0U) == 0x80U)) {
                    off++;
                }
            }
        }
        return added;
    }
#else
    (void)s;
#endif
    if (re->posix_valid) {
        // Make a NUL-terminated copy so non-NUL-terminated buffers cannot OOB-read in regexec(),
        // and iterate across any embedded NUL bytes beyond CT_BINARY_CHECK_BYTES.
        char stack_z[4096];
        char *zbuf = stack_z;
        if (len >= sizeof(stack_z)) {
            zbuf = (char *)malloc(len + 1);
            if (zbuf == nullptr) {
                return added;
            }
        }
        memcpy(zbuf, buf, len);
        zbuf[len] = '\0';

        size_t off = 0;
        while (off < len) {
            if (zbuf[off] == '\0') {
                off++;
                continue;
            }
            const char *nul = (const char *)memchr(zbuf + off, '\0', len - off);
            size_t seg_end = nul != nullptr ? (size_t)(nul - zbuf) : len;
            while (off < seg_end) {
                regmatch_t pm;
                int eflags = off > 0 ? REG_NOTBOL : 0;
                if (regexec(&re->posix, zbuf + off, 1, &pm, eflags) != 0) {
                    break;
                }
                if (pm.rm_so < 0 || pm.rm_eo < pm.rm_so) {
                    break;
                }
                size_t mstart = off + (size_t)pm.rm_so;
                size_t mend = off + (size_t)pm.rm_eo;
                if (mend > seg_end) {
                    mend = seg_end;
                }
                if (mend > mstart) {
                    if (!push_span(spans, spans_len, spans_cap, mstart, mend)) {
                        if (zbuf != stack_z) free(zbuf);
                        return added;
                    }
                    added++;
                    off = mend;
                } else {
                    off = mend + 1;
                }
            }
            off = seg_end + 1;
        }
        if (zbuf != stack_z) {
            free(zbuf);
        }
    }
    return added;
}

// ============================================================================
// Glob & .gitignore matching
// ============================================================================

bool ct_glob_list_add(ct_glob_list_t *list, const char *pat, size_t len, bool allow_negation) {
    // Strip leading/trailing whitespace if needed? Keep spaces inside quotes; callers trim gitignore.
    if (len == 0) {
        return true;
    }
    bool negated = false;
    if (allow_negation && pat[0] == '!') {
        negated = true;
        pat++;
        len--;
    }
    if (len == 0) {
        return true;
    }

    // Strip leading "./"
    while (len >= 2 && pat[0] == '.' && pat[1] == '/') {
        pat += 2;
        len -= 2;
    }

    bool anchored = false;
    if (len > 0 && pat[0] == '/') {
        anchored = true;
        pat++;
        len--;
    }
    bool dir_only = false;
    if (len > 0 && pat[len - 1] == '/') {
        dir_only = true;
        while (len > 0 && pat[len - 1] == '/') {
            len--;
        }
    }
    bool tree_glob = false;
    if (len >= 3 && pat[len - 3] == '/' && pat[len - 2] == '*' && pat[len - 1] == '*') {
        tree_glob = true;
        len -= 3;
    }
    if (len == 0) {
        return true;
    }

    bool has_slash = (memchr(pat, '/', len) != nullptr);
    if (list->len == list->cap) {
        size_t ncap = list->cap == 0 ? 16 : list->cap * 2;
        ct_glob_rule_t *nr = (ct_glob_rule_t *)realloc(list->rules, ncap * sizeof(ct_glob_rule_t));
        if (nr == nullptr) {
            return false;
        }
        list->rules = nr;
        list->cap = ncap;
    }
    char *copy = (char *)malloc(len + 1);
    if (copy == nullptr) {
        return false;
    }
    memcpy(copy, pat, len);
    copy[len] = '\0';

    list->rules[list->len++] = (ct_glob_rule_t){
        .pat = copy,
        .len = len,
        .negated = negated,
        .dir_only = dir_only,
        .anchored = anchored,
        .has_slash = has_slash,
        .tree_glob = tree_glob,
    };
    return true;
}

void ct_glob_list_destroy(ct_glob_list_t *list) {
    for (size_t i = 0; i < list->len; ++i) {
        free(list->rules[i].pat);
    }
    free(list->rules);
    memset(list, 0, sizeof(*list));
}

bool ct_glob_list_parse_gitignore(ct_glob_list_t *list, const char *data, size_t len) {
    size_t i = 0;
    while (i < len) {
        size_t line_start = i;
        const char *nl = (const char *)memchr(data + i, '\n', len - i);
        size_t line_end = nl != nullptr ? (size_t)(nl - data) : len;
        i = nl != nullptr ? line_end + 1 : len;

        // Strip trailing \r and unescaped trailing spaces
        size_t e = line_end;
        while (e > line_start && (data[e - 1] == '\r' || data[e - 1] == ' ' || data[e - 1] == '\t')) {
            e--;
        }
        // Skip leading whitespace
        size_t s = line_start;
        while (s < e && (data[s] == ' ' || data[s] == '\t')) {
            s++;
        }
        if (s >= e || data[s] == '#') {
            continue;
        }
        if (data[s] == '\\' && s + 1 < e && (data[s + 1] == '#' || data[s + 1] == '!')) {
            s++;
        }
        if (!ct_glob_list_add(list, data + s, e - s, true)) {
            return false;
        }
    }
    return true;
}

static bool match_prefix_or_eq(const char *pat, size_t plen, const char *path, size_t path_len) {
    // Matches exact path or any descendant under path (i.e. path == pat or starts with pat + '/')
    if (ag_glob_match(pat, plen, path, path_len)) {
        return true;
    }
    // Check if any parent directory prefix of path matches pat
    for (size_t i = 0; i < path_len; ++i) {
        if (path[i] == '/') {
            if (ag_glob_match(pat, plen, path, i)) {
                return true;
            }
        }
    }
    return false;
}

bool ct_glob_rule_match(const ct_glob_rule_t *r, const char *rel_path, size_t rel_len,
                        const char *base, size_t base_len, bool is_dir) {
    if (r->dir_only && !is_dir) {
        // A directory-only rule (e.g. "dist/") also matches files underneath "dist/foo.js"
        // when checked against full relative path.
        if (r->anchored || r->has_slash) {
            for (size_t i = 0; i < rel_len; ++i) {
                if (rel_path[i] == '/' && ag_glob_match(r->pat, r->len, rel_path, i)) {
                    return true;
                }
            }
            return false;
        }
        // Check each directory component of rel_path
        size_t comp_start = 0;
        for (size_t i = 0; i < rel_len; ++i) {
            if (rel_path[i] == '/') {
                if (ag_glob_match(r->pat, r->len, rel_path + comp_start, i - comp_start)) {
                    return true;
                }
                comp_start = i + 1;
            }
        }
        return false;
    }

    if (r->tree_glob) {
        // Pattern was "prefix/**" (r->pat == "prefix")
        if (r->anchored || r->has_slash) {
            return match_prefix_or_eq(r->pat, r->len, rel_path, rel_len);
        }
        if (ag_glob_match(r->pat, r->len, base, base_len)) {
            return true;
        }
        // Check any path component matching r->pat
        size_t comp_start = 0;
        for (size_t i = 0; i <= rel_len; ++i) {
            if (i == rel_len || rel_path[i] == '/') {
                if (ag_glob_match(r->pat, r->len, rel_path + comp_start, i - comp_start)) {
                    return true;
                }
                comp_start = i + 1;
            }
        }
        return false;
    }

    if (r->anchored) {
        return ag_glob_match(r->pat, r->len, rel_path, rel_len);
    }

    if (r->has_slash) {
        // Handle leading "**/" specially so "**/foo/bar" matches "foo/bar" at root too
        if (r->len >= 3 && r->pat[0] == '*' && r->pat[1] == '*' && r->pat[2] == '/') {
            if (ag_glob_match(r->pat + 3, r->len - 3, rel_path, rel_len)) {
                return true;
            }
        }
        if (ag_glob_match(r->pat, r->len, rel_path, rel_len)) {
            return true;
        }
        // Also try matching at every subpath boundary
        for (size_t i = 0; i < rel_len; ++i) {
            if (rel_path[i] == '/') {
                if (ag_glob_match(r->pat, r->len, rel_path + i + 1, rel_len - i - 1)) {
                    return true;
                }
            }
        }
        return false;
    }

    // Simple pattern without slash (e.g. "*.lock", "target", "foo.min.js")
    if (ag_glob_match(r->pat, r->len, base, base_len)) {
        return true;
    }
    if (ag_glob_match(r->pat, r->len, rel_path, rel_len)) {
        return true;
    }
    return false;
}

bool ct_glob_list_is_excluded(const ct_glob_list_t *list, const char *rel_path, size_t rel_len,
                              const char *base, size_t base_len, bool is_dir) {
    bool excluded = false;
    for (size_t i = 0; i < list->len; ++i) {
        if (ct_glob_rule_match(&list->rules[i], rel_path, rel_len, base, base_len, is_dir)) {
            excluded = !list->rules[i].negated;
        }
    }
    return excluded;
}

// ============================================================================
// Configuration lifecycle & TOML parser (_typos.toml / typos.toml / .typos.toml)
// ============================================================================

bool ct_config_init(ct_config_t *cfg) {
    memset(cfg, 0, sizeof(*cfg));
    return ct_dict_init(&cfg->dict);
}

static void free_regex_array(ct_regex_t **arr, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        ct_regex_free(arr[i]);
    }
    free(arr);
}

void ct_config_destroy(ct_config_t *cfg) {
    ct_dict_destroy(&cfg->dict);
    ct_glob_list_destroy(&cfg->excludes);
    free_regex_array(cfg->ignore_re, cfg->ignore_re_len);
    free_regex_array(cfg->ignore_ident_re, cfg->ignore_ident_re_len);
    free_regex_array(cfg->ignore_word_re, cfg->ignore_word_re_len);
    memset(cfg, 0, sizeof(*cfg));
}

bool ct_config_add_exclude(ct_config_t *cfg, const char *pat, size_t len) {
    return ct_glob_list_add(&cfg->excludes, pat, len, false);
}

static bool add_regex_to(ct_config_t *cfg, ct_regex_t ***arr, size_t *len, size_t *cap,
                         const char *pat, size_t pat_len, char *err_buf, size_t err_cap) {
    bool used_pcre2 = false;
    ct_regex_t *re = ct_regex_compile(pat, pat_len, &used_pcre2, err_buf, err_cap);
    if (re == nullptr) {
        return false;
    }
    if (used_pcre2) {
        cfg->pcre2_active = true;
    }
    if (*len == *cap) {
        size_t ncap = *cap == 0 ? 8 : *cap * 2;
        ct_regex_t **na = (ct_regex_t **)realloc(*arr, ncap * sizeof(ct_regex_t *));
        if (na == nullptr) {
            ct_regex_free(re);
            return false;
        }
        *arr = na;
        *cap = ncap;
    }
    (*arr)[(*len)++] = re;
    return true;
}

typedef enum {
    SEC_ROOT = 0,
    SEC_FILES,
    SEC_DEFAULT,
    SEC_EXTEND_IDENT,
    SEC_EXTEND_WORDS,
    SEC_OTHER,
} toml_section_t;

typedef struct {
    const char *src;
    size_t len;
    size_t pos;
    size_t line;
} toml_cur_t;

static void toml_skip_ws_inline(toml_cur_t *c) {
    while (c->pos < c->len && (c->src[c->pos] == ' ' || c->src[c->pos] == '\t' || c->src[c->pos] == '\r')) {
        c->pos++;
    }
}

static void toml_skip_ws_and_comments(toml_cur_t *c) {
    for (;;) {
        while (c->pos < c->len) {
            char ch = c->src[c->pos];
            if (ch == ' ' || ch == '\t' || ch == '\r') {
                c->pos++;
            } else if (ch == '\n') {
                c->pos++;
                c->line++;
            } else {
                break;
            }
        }
        if (c->pos < c->len && c->src[c->pos] == '#') {
            while (c->pos < c->len && c->src[c->pos] != '\n') {
                c->pos++;
            }
            continue;
        }
        break;
    }
}

static bool toml_parse_string(toml_cur_t *c, ag_buf_t *out, char *err_buf, size_t err_cap) {
    out->len = 0;
    if (c->pos >= c->len) {
        return false;
    }
    char q = c->src[c->pos];
    if (q != '"' && q != '\'') {
        return false;
    }

    // Check triple-quoted multiline strings
    bool multiline = false;
    if (c->pos + 2 < c->len && c->src[c->pos + 1] == q && c->src[c->pos + 2] == q) {
        multiline = true;
        c->pos += 3;
        // TOML strips immediate newline after opening triple quote
        if (c->pos < c->len && c->src[c->pos] == '\r') c->pos++;
        if (c->pos < c->len && c->src[c->pos] == '\n') {
            c->pos++;
            c->line++;
        }
    } else {
        c->pos += 1;
    }

    while (c->pos < c->len) {
        char ch = c->src[c->pos];
        if (multiline) {
            if (ch == q && c->pos + 2 < c->len && c->src[c->pos + 1] == q && c->src[c->pos + 2] == q) {
                c->pos += 3;
                if (out->data == nullptr) {
                    (void)ag_buf_reserve(out, 1);
                    if (out->data != nullptr) out->data[0] = '\0';
                }
                return true;
            }
        } else {
            if (ch == q) {
                c->pos++;
                if (out->data == nullptr) {
                    (void)ag_buf_reserve(out, 1);
                    if (out->data != nullptr) out->data[0] = '\0';
                }
                return true;
            }
            if (ch == '\n') {
                if (err_buf && err_cap) {
                    snprintf(err_buf, err_cap, "unterminated string on line %zu", c->line);
                }
                return false;
            }
        }

        if (q == '"' && ch == '\\') {
            c->pos++;
            if (c->pos >= c->len) {
                if (err_buf && err_cap) {
                    snprintf(err_buf, err_cap, "unterminated escape on line %zu", c->line);
                }
                return false;
            }
            char esc = c->src[c->pos++];
            switch (esc) {
                case '"':  if (!ag_buf_append_ch(out, '"')) return false; break;
                case '\\': if (!ag_buf_append_ch(out, '\\')) return false; break;
                case 'n':  if (!ag_buf_append_ch(out, '\n')) return false; break;
                case 'r':  if (!ag_buf_append_ch(out, '\r')) return false; break;
                case 't':  if (!ag_buf_append_ch(out, '\t')) return false; break;
                case 'b':  if (!ag_buf_append_ch(out, '\b')) return false; break;
                case 'f':  if (!ag_buf_append_ch(out, '\f')) return false; break;
                case '\r':
                case '\n':
                    // Line-ending backslash in multiline basic string trims whitespace
                    if (esc == '\n') c->line++;
                    while (c->pos < c->len && (c->src[c->pos] == ' ' || c->src[c->pos] == '\t' ||
                                               c->src[c->pos] == '\r' || c->src[c->pos] == '\n')) {
                        if (c->src[c->pos] == '\n') c->line++;
                        c->pos++;
                    }
                    break;
                default:
                    if (!ag_buf_append_ch(out, '\\') || !ag_buf_append_ch(out, esc)) return false;
                    break;
            }
            continue;
        }

        if (ch == '\n') {
            c->line++;
        }
        if (!ag_buf_append_ch(out, ch)) {
            return false;
        }
        c->pos++;
    }

    if (err_buf && err_cap) {
        snprintf(err_buf, err_cap, "unterminated string starting near line %zu", c->line);
    }
    return false;
}

static bool is_bare_key_char(unsigned char ch) {
    return (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
           (ch >= '0' && ch <= '9') || ch == '_' || ch == '-';
}

static bool toml_parse_key_segment(toml_cur_t *c, ag_buf_t *out, char *err_buf, size_t err_cap) {
    out->len = 0;
    toml_skip_ws_inline(c);
    if (c->pos >= c->len) return false;
    if (c->src[c->pos] == '"' || c->src[c->pos] == '\'') {
        return toml_parse_string(c, out, err_buf, err_cap);
    }
    size_t start = c->pos;
    while (c->pos < c->len && is_bare_key_char((unsigned char)c->src[c->pos])) {
        c->pos++;
    }
    if (c->pos == start) {
        return false;
    }
    return ag_buf_append(out, c->src + start, c->pos - start);
}

static void toml_skip_value(toml_cur_t *c) {
    toml_skip_ws_inline(c);
    if (c->pos >= c->len) return;
    char ch = c->src[c->pos];
    if (ch == '"' || ch == '\'') {
        ag_buf_t dummy;
        ag_buf_init(&dummy);
        (void)toml_parse_string(c, &dummy, nullptr, 0);
        ag_buf_destroy(&dummy);
        return;
    }
    if (ch == '[' || ch == '{') {
        char open_c = ch;
        char close_c = ch == '[' ? ']' : '}';
        int depth = 1;
        c->pos++;
        while (c->pos < c->len && depth > 0) {
            char cur = c->src[c->pos];
            if (cur == '"' || cur == '\'') {
                ag_buf_t dummy;
                ag_buf_init(&dummy);
                (void)toml_parse_string(c, &dummy, nullptr, 0);
                ag_buf_destroy(&dummy);
                continue;
            }
            if (cur == '#') {
                while (c->pos < c->len && c->src[c->pos] != '\n') c->pos++;
                continue;
            }
            if (cur == '\n') c->line++;
            if (cur == open_c) depth++;
            else if (cur == close_c) depth--;
            c->pos++;
        }
        return;
    }
    while (c->pos < c->len && c->src[c->pos] != '\n' && c->src[c->pos] != '#' &&
           c->src[c->pos] != ',' && c->src[c->pos] != '}') {
        c->pos++;
    }
}

static bool toml_parse_bool(toml_cur_t *c, bool *out) {
    toml_skip_ws_inline(c);
    if (c->pos + 4 <= c->len && memcmp(c->src + c->pos, "true", 4) == 0 &&
        (c->pos + 4 == c->len || !is_bare_key_char((unsigned char)c->src[c->pos + 4]))) {
        c->pos += 4;
        *out = true;
        return true;
    }
    if (c->pos + 5 <= c->len && memcmp(c->src + c->pos, "false", 5) == 0 &&
        (c->pos + 5 == c->len || !is_bare_key_char((unsigned char)c->src[c->pos + 5]))) {
        c->pos += 5;
        *out = false;
        return true;
    }
    return false;
}

typedef enum {
    ARR_EXCLUDE = 0,
    ARR_IGNORE_RE,
    ARR_IGNORE_IDENT_RE,
    ARR_IGNORE_WORD_RE,
} arr_target_t;

static bool toml_parse_string_array(toml_cur_t *c, ct_config_t *cfg, arr_target_t target,
                                    char *err_buf, size_t err_cap) {
    toml_skip_ws_inline(c);
    if (c->pos >= c->len || c->src[c->pos] != '[') {
        if (err_buf && err_cap) {
            snprintf(err_buf, err_cap, "expected '[' on line %zu", c->line);
        }
        return false;
    }
    c->pos++;
    ag_buf_t item;
    ag_buf_init(&item);

    bool ok = true;
    for (;;) {
        toml_skip_ws_and_comments(c);
        if (c->pos >= c->len) {
            if (err_buf && err_cap) {
                snprintf(err_buf, err_cap, "unterminated array near line %zu", c->line);
            }
            ok = false;
            break;
        }
        if (c->src[c->pos] == ']') {
            c->pos++;
            break;
        }
        if (!toml_parse_string(c, &item, err_buf, err_cap)) {
            ok = false;
            break;
        }
        const char *s = item.data != nullptr ? item.data : "";
        switch (target) {
            case ARR_EXCLUDE:
                ok = ct_config_add_exclude(cfg, s, item.len);
                break;
            case ARR_IGNORE_RE:
                ok = add_regex_to(cfg, &cfg->ignore_re, &cfg->ignore_re_len, &cfg->ignore_re_cap,
                                  s, item.len, err_buf, err_cap);
                break;
            case ARR_IGNORE_IDENT_RE:
                ok = add_regex_to(cfg, &cfg->ignore_ident_re, &cfg->ignore_ident_re_len,
                                  &cfg->ignore_ident_re_cap, s, item.len, err_buf, err_cap);
                break;
            case ARR_IGNORE_WORD_RE:
                ok = add_regex_to(cfg, &cfg->ignore_word_re, &cfg->ignore_word_re_len,
                                  &cfg->ignore_word_re_cap, s, item.len, err_buf, err_cap);
                break;
        }
        if (!ok) {
            break;
        }
        toml_skip_ws_and_comments(c);
        if (c->pos < c->len && c->src[c->pos] == ',') {
            c->pos++;
            continue;
        }
        if (c->pos < c->len && c->src[c->pos] == ']') {
            c->pos++;
            break;
        }
        if (err_buf && err_cap) {
            snprintf(err_buf, err_cap, "expected ',' or ']' in array on line %zu", c->line);
        }
        ok = false;
        break;
    }

    ag_buf_destroy(&item);
    return ok;
}

static bool toml_parse_inline_dict_table(toml_cur_t *c, ct_config_t *cfg, bool is_ident,
                                         char *err_buf, size_t err_cap) {
    toml_skip_ws_inline(c);
    if (c->pos >= c->len || c->src[c->pos] != '{') {
        return false;
    }
    c->pos++;
    ag_buf_t k, v;
    ag_buf_init(&k);
    ag_buf_init(&v);
    bool ok = true;
    for (;;) {
        toml_skip_ws_and_comments(c);
        if (c->pos >= c->len) {
            ok = false;
            break;
        }
        if (c->src[c->pos] == '}') {
            c->pos++;
            break;
        }
        if (!toml_parse_key_segment(c, &k, err_buf, err_cap)) {
            ok = false;
            break;
        }
        toml_skip_ws_inline(c);
        if (c->pos >= c->len || c->src[c->pos] != '=') {
            ok = false;
            break;
        }
        c->pos++;
        toml_skip_ws_inline(c);
        if (!toml_parse_string(c, &v, err_buf, err_cap)) {
            ok = false;
            break;
        }
        const char *ks = k.data != nullptr ? k.data : "";
        const char *vs = v.data != nullptr ? v.data : "";
        if (is_ident) {
            ok = ct_dict_set_identifier(&cfg->dict, ks, k.len, vs, v.len);
        } else {
            ok = ct_dict_set_word(&cfg->dict, ks, k.len, vs, v.len);
        }
        if (!ok) break;
        toml_skip_ws_and_comments(c);
        if (c->pos < c->len && c->src[c->pos] == ',') {
            c->pos++;
            continue;
        }
        if (c->pos < c->len && c->src[c->pos] == '}') {
            c->pos++;
            break;
        }
        ok = false;
        break;
    }
    ag_buf_destroy(&k);
    ag_buf_destroy(&v);
    return ok;
}

static bool buf_eq(const ag_buf_t *b, const char *lit) {
    size_t n = strlen(lit);
    return b->len == n && b->data != nullptr && memcmp(b->data, lit, n) == 0;
}

static toml_section_t classify_section(const char *s, size_t len) {
    if (len == 5 && memcmp(s, "files", 5) == 0) return SEC_FILES;
    if (len == 7 && memcmp(s, "default", 7) == 0) return SEC_DEFAULT;
    if (len == 26 && memcmp(s, "default.extend-identifiers", 26) == 0) return SEC_EXTEND_IDENT;
    if (len == 20 && memcmp(s, "default.extend-words", 20) == 0) return SEC_EXTEND_WORDS;
    return SEC_OTHER;
}

bool ct_config_parse_buf(ct_config_t *cfg, const char *data, size_t len,
                         char *err_buf, size_t err_cap) {
    toml_cur_t cur = {.src = data, .len = len, .pos = 0, .line = 1};
    toml_section_t sec = SEC_ROOT;

    ag_buf_t key, subkey, val;
    ag_buf_init(&key);
    ag_buf_init(&subkey);
    ag_buf_init(&val);

    bool ok = true;
    for (;;) {
        toml_skip_ws_and_comments(&cur);
        if (cur.pos >= cur.len) {
            break;
        }

        // Section header [a.b]
        if (cur.src[cur.pos] == '[') {
            cur.pos++;
            bool is_array_table = false;
            if (cur.pos < cur.len && cur.src[cur.pos] == '[') {
                is_array_table = true;
                cur.pos++;
            }
            key.len = 0;
            while (cur.pos < cur.len && cur.src[cur.pos] != ']' && cur.src[cur.pos] != '\n') {
                if (cur.src[cur.pos] == ' ' || cur.src[cur.pos] == '\t') {
                    cur.pos++;
                    continue;
                }
                if (!ag_buf_append_ch(&key, cur.src[cur.pos])) {
                    ok = false;
                    break;
                }
                cur.pos++;
            }
            if (!ok) break;
            if (cur.pos >= cur.len || cur.src[cur.pos] != ']') {
                if (err_buf && err_cap) {
                    snprintf(err_buf, err_cap, "unterminated section header on line %zu", cur.line);
                }
                ok = false;
                break;
            }
            cur.pos++;
            if (is_array_table && cur.pos < cur.len && cur.src[cur.pos] == ']') {
                cur.pos++;
            }
            sec = classify_section(key.data != nullptr ? key.data : "", key.len);
            continue;
        }

        // Key (possibly dotted: key.subkey) = value
        if (!toml_parse_key_segment(&cur, &key, err_buf, err_cap)) {
            if (err_buf && err_cap && err_buf[0] == '\0') {
                snprintf(err_buf, err_cap, "expected key on line %zu", cur.line);
            }
            ok = false;
            break;
        }
        bool has_subkey = false;
        toml_skip_ws_inline(&cur);
        if (cur.pos < cur.len && cur.src[cur.pos] == '.') {
            cur.pos++;
            if (!toml_parse_key_segment(&cur, &subkey, err_buf, err_cap)) {
                if (err_buf && err_cap && err_buf[0] == '\0') {
                    snprintf(err_buf, err_cap, "expected dotted subkey on line %zu", cur.line);
                }
                ok = false;
                break;
            }
            has_subkey = true;
            toml_skip_ws_inline(&cur);
        }

        if (cur.pos >= cur.len || cur.src[cur.pos] != '=') {
            if (err_buf && err_cap) {
                snprintf(err_buf, err_cap, "expected '=' on line %zu", cur.line);
            }
            ok = false;
            break;
        }
        cur.pos++;
        toml_skip_ws_inline(&cur);

        const char *ks = key.data != nullptr ? key.data : "";
        if (sec == SEC_FILES) {
            if (!has_subkey && buf_eq(&key, "extend-exclude")) {
                ok = toml_parse_string_array(&cur, cfg, ARR_EXCLUDE, err_buf, err_cap);
            } else if (!has_subkey && buf_eq(&key, "ignore-hidden")) {
                bool b = true;
                if (toml_parse_bool(&cur, &b)) {
                    cfg->ignore_hidden_set = true;
                    cfg->ignore_hidden = b;
                } else {
                    toml_skip_value(&cur);
                }
            } else if (!has_subkey && buf_eq(&key, "ignore-vcs")) {
                bool b = true;
                if (toml_parse_bool(&cur, &b)) {
                    cfg->ignore_vcs_set = true;
                    cfg->ignore_vcs = b;
                } else {
                    toml_skip_value(&cur);
                }
            } else {
                toml_skip_value(&cur);
            }
        } else if (sec == SEC_DEFAULT) {
            if (!has_subkey && buf_eq(&key, "extend-ignore-re")) {
                ok = toml_parse_string_array(&cur, cfg, ARR_IGNORE_RE, err_buf, err_cap);
            } else if (!has_subkey && buf_eq(&key, "extend-ignore-identifiers-re")) {
                ok = toml_parse_string_array(&cur, cfg, ARR_IGNORE_IDENT_RE, err_buf, err_cap);
            } else if (!has_subkey && buf_eq(&key, "extend-ignore-words-re")) {
                ok = toml_parse_string_array(&cur, cfg, ARR_IGNORE_WORD_RE, err_buf, err_cap);
            } else if (!has_subkey && buf_eq(&key, "extend-identifiers") &&
                       cur.pos < cur.len && cur.src[cur.pos] == '{') {
                ok = toml_parse_inline_dict_table(&cur, cfg, true, err_buf, err_cap);
            } else if (!has_subkey && buf_eq(&key, "extend-words") &&
                       cur.pos < cur.len && cur.src[cur.pos] == '{') {
                ok = toml_parse_inline_dict_table(&cur, cfg, false, err_buf, err_cap);
            } else if (has_subkey && buf_eq(&key, "extend-identifiers")) {
                if (!toml_parse_string(&cur, &val, err_buf, err_cap)) {
                    ok = false;
                } else {
                    ok = ct_dict_set_identifier(&cfg->dict, subkey.data ? subkey.data : "",
                                                subkey.len, val.data ? val.data : "", val.len);
                }
            } else if (has_subkey && buf_eq(&key, "extend-words")) {
                if (!toml_parse_string(&cur, &val, err_buf, err_cap)) {
                    ok = false;
                } else {
                    ok = ct_dict_set_word(&cfg->dict, subkey.data ? subkey.data : "",
                                          subkey.len, val.data ? val.data : "", val.len);
                }
            } else {
                toml_skip_value(&cur);
            }
        } else if (sec == SEC_EXTEND_IDENT || sec == SEC_EXTEND_WORDS) {
            if (!toml_parse_string(&cur, &val, err_buf, err_cap)) {
                ok = false;
            } else {
                const char *vs = val.data != nullptr ? val.data : "";
                if (sec == SEC_EXTEND_IDENT) {
                    ok = ct_dict_set_identifier(&cfg->dict, ks, key.len, vs, val.len);
                } else {
                    ok = ct_dict_set_word(&cfg->dict, ks, key.len, vs, val.len);
                }
            }
        } else {
            toml_skip_value(&cur);
        }

        if (!ok) {
            break;
        }
    }

    ag_buf_destroy(&key);
    ag_buf_destroy(&subkey);
    ag_buf_destroy(&val);
    return ok;
}

bool ct_config_load_file(ct_config_t *cfg, const char *path, char *err_buf, size_t err_cap) {
    ag_buf_t buf;
    ag_buf_init(&buf);
    if (!ag_read_file(path, &buf)) {
        if (err_buf && err_cap) {
            snprintf(err_buf, err_cap, "cannot read config '%s': %s", path, strerror(errno));
        }
        ag_buf_destroy(&buf);
        return false;
    }
    bool ok = ct_config_parse_buf(cfg, buf.data != nullptr ? buf.data : "", buf.len,
                                  err_buf, err_cap);
    ag_buf_destroy(&buf);
    return ok;
}

bool ct_config_discover_and_load(ct_config_t *cfg, const char *start_dir,
                                 char *err_buf, size_t err_cap) {
    static const char *const k_names[] = {
        "_typos.toml",
        "typos.toml",
        ".typos.toml",
        ".config/typos.toml",
    };
    char cur_dir[PATH_MAX];
    if (start_dir == nullptr || start_dir[0] == '\0') {
        if (getcwd(cur_dir, sizeof(cur_dir)) == nullptr) {
            return true;
        }
    } else {
        struct stat st;
        if (stat(start_dir, &st) == 0 && S_ISDIR(st.st_mode)) {
            if (realpath(start_dir, cur_dir) == nullptr) {
                return true;
            }
        } else {
            // File path (possibly virtual, e.g. --stdin-filename): walk up to nearest existing dir
            char tmp[PATH_MAX];
            size_t slen = strlen(start_dir);
            if (slen >= sizeof(tmp)) return true;
            memcpy(tmp, start_dir, slen + 1);
            bool resolved = false;
            for (;;) {
                char *slash = strrchr(tmp, '/');
                if (slash == nullptr) {
                    if (getcwd(cur_dir, sizeof(cur_dir)) != nullptr) {
                        resolved = true;
                    }
                    break;
                }
                if (slash == tmp) {
                    if (realpath("/", cur_dir) != nullptr) {
                        resolved = true;
                    }
                    break;
                }
                *slash = '\0';
                if (stat(tmp, &st) == 0 && S_ISDIR(st.st_mode)) {
                    if (realpath(tmp, cur_dir) != nullptr) {
                        resolved = true;
                    }
                    break;
                }
            }
            if (!resolved) {
                return true;
            }
        }
    }

    for (;;) {
        char candidate[PATH_MAX];
        for (size_t i = 0; i < sizeof(k_names) / sizeof(k_names[0]); ++i) {
            int n = snprintf(candidate, sizeof(candidate), "%s/%s", cur_dir, k_names[i]);
            if (n > 0 && (size_t)n < sizeof(candidate)) {
                struct stat st;
                if (stat(candidate, &st) == 0 && S_ISREG(st.st_mode)) {
                    return ct_config_load_file(cfg, candidate, err_buf, err_cap);
                }
            }
        }
        // Stop ascending at git repo root
        int gn = snprintf(candidate, sizeof(candidate), "%s/.git", cur_dir);
        if (gn > 0 && (size_t)gn < sizeof(candidate)) {
            struct stat st;
            if (stat(candidate, &st) == 0) {
                return true;
            }
        }
        // Move to parent
        char *slash = strrchr(cur_dir, '/');
        if (slash == nullptr || slash == cur_dir) {
            break;
        }
        *slash = '\0';
    }
    return true;
}
