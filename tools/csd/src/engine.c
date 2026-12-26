#include "csd.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <regex.h>
#include <stdio.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <pthread/qos.h>
#endif

#if defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__x86_64__)
#include <immintrin.h>
#endif

#if defined(AGENTIC_HAVE_PCRE2) && AGENTIC_HAVE_PCRE2
#include <pcre2.h>
#if defined(AGENTIC_PCRE2_DLOPEN) && AGENTIC_PCRE2_DLOPEN
#include <dlfcn.h>
#endif
#endif

static void set_err(char *err_buf, size_t err_cap, const char *msg) {
    if (err_buf != nullptr && err_cap > 0) {
        (void)snprintf(err_buf, err_cap, "%s", msg);
    }
}

AG_INLINE unsigned char ascii_lower(unsigned char c) {
    return (c >= 'A' && c <= 'Z') ? (unsigned char)(c | 0x20u) : c;
}

AG_INLINE bool is_word_byte(unsigned char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
           (c >= '0' && c <= '9') || c == '_' || c >= 0x80u;
}

bool csd_parse_flags(const char *flag_str, uint32_t *flags_io, char *bad_flag_out) {
    if (flag_str == nullptr || flags_io == nullptr) {
        return false;
    }
    for (const char *p = flag_str; *p != '\0'; ++p) {
        switch (*p) {
        case 'i':
            *flags_io |= CSD_FLAG_ICASE;
            break;
        case 'c':
            *flags_io &= ~CSD_FLAG_ICASE;
            break;
        case 'm':
            *flags_io |= CSD_FLAG_MULTILINE;
            break;
        case 's':
            *flags_io |= CSD_FLAG_DOTALL;
            break;
        case 'w':
            *flags_io |= CSD_FLAG_WORD;
            break;
        case 'e':
            // sd compatibility: explicit single-line (disable multiline)
            *flags_io &= ~CSD_FLAG_MULTILINE;
            break;
        default:
            if (bad_flag_out != nullptr) {
                *bad_flag_out = *p;
            }
            return false;
        }
    }
    return true;
}

bool csd_is_binary(const char *data, size_t len) {
    if (data == nullptr || len == 0) {
        return false;
    }
    constexpr size_t PROBE_LEN = 8192;
    size_t n = len < PROBE_LEN ? len : PROBE_LEN;
    return ag_simd_memchr(data, '\0', n) != nullptr;
}

// ============================================================================
// PCRE2 Lazy dlopen / Static Dispatch Layer
// ============================================================================

#if defined(AGENTIC_HAVE_PCRE2) && AGENTIC_HAVE_PCRE2

#if defined(AGENTIC_PCRE2_DLOPEN) && AGENTIC_PCRE2_DLOPEN

typedef pcre2_code *(*fn_pcre2_compile_t)(PCRE2_SPTR, PCRE2_SIZE, uint32_t, int *, PCRE2_SIZE *,
                                          pcre2_compile_context *);
typedef void (*fn_pcre2_code_free_t)(pcre2_code *);
typedef int (*fn_pcre2_jit_compile_t)(pcre2_code *, uint32_t);
typedef pcre2_match_data *(*fn_pcre2_match_data_create_from_pattern_t)(const pcre2_code *,
                                                                       pcre2_general_context *);
typedef void (*fn_pcre2_match_data_free_t)(pcre2_match_data *);
typedef int (*fn_pcre2_match_t)(const pcre2_code *, PCRE2_SPTR, PCRE2_SIZE, PCRE2_SIZE, uint32_t,
                                pcre2_match_data *, pcre2_match_context *);
typedef int (*fn_pcre2_jit_match_t)(const pcre2_code *, PCRE2_SPTR, PCRE2_SIZE, PCRE2_SIZE,
                                    uint32_t, pcre2_match_data *, pcre2_match_context *);
typedef PCRE2_SIZE *(*fn_pcre2_get_ovector_pointer_t)(pcre2_match_data *);
typedef int (*fn_pcre2_pattern_info_t)(const pcre2_code *, uint32_t, void *);
typedef int (*fn_pcre2_substring_number_from_name_t)(const pcre2_code *, PCRE2_SPTR);
typedef int (*fn_pcre2_get_error_message_t)(int, PCRE2_UCHAR *, PCRE2_SIZE);

typedef struct {
    bool available;
    void *handle;
    fn_pcre2_compile_t compile;
    fn_pcre2_code_free_t code_free;
    fn_pcre2_jit_compile_t jit_compile;
    fn_pcre2_match_data_create_from_pattern_t match_data_create;
    fn_pcre2_match_data_free_t match_data_free;
    fn_pcre2_match_t match;
    fn_pcre2_jit_match_t jit_match;
    fn_pcre2_get_ovector_pointer_t get_ovector_pointer;
    fn_pcre2_pattern_info_t pattern_info;
    fn_pcre2_substring_number_from_name_t substring_number_from_name;
    fn_pcre2_get_error_message_t get_error_message;
} pcre2_api_t;

static pcre2_api_t g_pcre2 = {};
static pthread_once_t g_pcre2_once = PTHREAD_ONCE_INIT;

static bool load_sym(void *handle, const char *name, void *out_fn, size_t fn_size) {
    void *sym = dlsym(handle, name);
    if (sym == nullptr) {
        return false;
    }
    memcpy(out_fn, &sym, fn_size);
    return true;
}

static void pcre2_load_once(void) {
    static const char *const candidates[] = {
#ifdef AGENTIC_PCRE2_LIB_PATH
        AGENTIC_PCRE2_LIB_PATH,
#endif
#if defined(__APPLE__)
        "libpcre2-8.0.dylib",
        "/opt/homebrew/lib/libpcre2-8.0.dylib",
        "/usr/local/lib/libpcre2-8.0.dylib",
#else
        "libpcre2-8.so.0",
        "libpcre2-8.so",
#endif
    };
    void *h = nullptr;
    for (size_t i = 0; i < sizeof(candidates) / sizeof(candidates[0]); ++i) {
        h = dlopen(candidates[i], RTLD_LAZY | RTLD_LOCAL);
        if (h != nullptr) {
            break;
        }
    }
    if (h == nullptr) {
        g_pcre2.available = false;
        return;
    }

    bool ok = true;
    ok &= load_sym(h, "pcre2_compile_8", &g_pcre2.compile, sizeof(g_pcre2.compile));
    ok &= load_sym(h, "pcre2_code_free_8", &g_pcre2.code_free, sizeof(g_pcre2.code_free));
    ok &= load_sym(h, "pcre2_match_data_create_from_pattern_8", &g_pcre2.match_data_create,
                   sizeof(g_pcre2.match_data_create));
    ok &= load_sym(h, "pcre2_match_data_free_8", &g_pcre2.match_data_free,
                   sizeof(g_pcre2.match_data_free));
    ok &= load_sym(h, "pcre2_match_8", &g_pcre2.match, sizeof(g_pcre2.match));
    ok &= load_sym(h, "pcre2_get_ovector_pointer_8", &g_pcre2.get_ovector_pointer,
                   sizeof(g_pcre2.get_ovector_pointer));
    ok &= load_sym(h, "pcre2_pattern_info_8", &g_pcre2.pattern_info, sizeof(g_pcre2.pattern_info));
    ok &= load_sym(h, "pcre2_substring_number_from_name_8", &g_pcre2.substring_number_from_name,
                   sizeof(g_pcre2.substring_number_from_name));
    ok &= load_sym(h, "pcre2_get_error_message_8", &g_pcre2.get_error_message,
                   sizeof(g_pcre2.get_error_message));

    // JIT functions are optional
    (void)load_sym(h, "pcre2_jit_compile_8", &g_pcre2.jit_compile, sizeof(g_pcre2.jit_compile));
    (void)load_sym(h, "pcre2_jit_match_8", &g_pcre2.jit_match, sizeof(g_pcre2.jit_match));

    if (!ok) {
        dlclose(h);
        memset(&g_pcre2, 0, sizeof(g_pcre2));
        return;
    }
    g_pcre2.handle = h;
    g_pcre2.available = true;
}

static bool pcre2_ensure_loaded(void) {
    (void)pthread_once(&g_pcre2_once, pcre2_load_once);
    return g_pcre2.available;
}

#define P2_COMPILE g_pcre2.compile
#define P2_CODE_FREE g_pcre2.code_free
#define P2_JIT_COMPILE g_pcre2.jit_compile
#define P2_MATCH_DATA_CREATE g_pcre2.match_data_create
#define P2_MATCH_DATA_FREE g_pcre2.match_data_free
#define P2_MATCH g_pcre2.match
#define P2_JIT_MATCH g_pcre2.jit_match
#define P2_GET_OVECTOR g_pcre2.get_ovector_pointer
#define P2_PATTERN_INFO g_pcre2.pattern_info
#define P2_SUBSTRING_NUM g_pcre2.substring_number_from_name
#define P2_GET_ERROR g_pcre2.get_error_message

#else // Static PCRE2

static bool pcre2_ensure_loaded(void) {
    return true;
}

#define P2_COMPILE pcre2_compile_8
#define P2_CODE_FREE pcre2_code_free_8
#define P2_JIT_COMPILE pcre2_jit_compile_8
#define P2_MATCH_DATA_CREATE pcre2_match_data_create_from_pattern_8
#define P2_MATCH_DATA_FREE pcre2_match_data_free_8
#define P2_MATCH pcre2_match_8
#define P2_JIT_MATCH pcre2_jit_match_8
#define P2_GET_OVECTOR pcre2_get_ovector_pointer_8
#define P2_PATTERN_INFO pcre2_pattern_info_8
#define P2_SUBSTRING_NUM pcre2_substring_number_from_name_8
#define P2_GET_ERROR pcre2_get_error_message_8

#endif // AGENTIC_PCRE2_DLOPEN

#endif // AGENTIC_HAVE_PCRE2

// ============================================================================
// Pattern & Replacement Template Analysis
// ============================================================================

static bool is_regex_metachar(char c) {
    switch (c) {
    case '.':
    case '*':
    case '+':
    case '?':
    case '(':
    case ')':
    case '[':
    case ']':
    case '{':
    case '}':
    case '|':
    case '^':
    case '$':
    case '\\':
        return true;
    default:
        return false;
    }
}

static bool is_pure_literal_pattern(const char *pat, size_t len) {
    if (len == 0) {
        return false;
    }
    for (size_t i = 0; i < len; ++i) {
        if (is_regex_metachar(pat[i])) {
            return false;
        }
    }
    return true;
}

static bool repl_has_captures(const char *repl, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        if (repl[i] == '$') {
            if (i + 1 < len && repl[i + 1] == '$') {
                i++; // escaped $$ -> literal $
                continue;
            }
            if (i + 1 < len) {
                char nx = repl[i + 1];
                if (nx == '&' || nx == '{' || (nx >= '0' && nx <= '9') ||
                    (nx >= 'a' && nx <= 'z') || (nx >= 'A' && nx <= 'Z') || nx == '_') {
                    return true;
                }
            }
        }
    }
    return false;
}

static int lookup_named_group(const csd_engine_t *eng, const char *name, size_t name_len) {
#if defined(AGENTIC_HAVE_PCRE2) && AGENTIC_HAVE_PCRE2
    if (eng->mode == CSD_MODE_PCRE2 && eng->re_pcre2 != nullptr && name_len > 0 &&
        name_len < 256) {
        char tmp[256];
        memcpy(tmp, name, name_len);
        tmp[name_len] = '\0';
        int rc = P2_SUBSTRING_NUM((const pcre2_code *)eng->re_pcre2, (PCRE2_SPTR)tmp);
        if (rc > 0) {
            return rc;
        }
    }
#else
    (void)eng;
    (void)name;
    (void)name_len;
#endif
    return -1;
}

static bool push_repl_seg(csd_repl_seg_t **segs, size_t *count, size_t *cap, csd_repl_seg_t seg) {
    if (*count == *cap) {
        size_t ncap = *cap == 0 ? 8 : (*cap * 2);
        csd_repl_seg_t *ns = (csd_repl_seg_t *)realloc(*segs, ncap * sizeof(csd_repl_seg_t));
        if (ns == nullptr) {
            return false;
        }
        *segs = ns;
        *cap = ncap;
    }
    (*segs)[(*count)++] = seg;
    return true;
}

static bool compile_replacement(csd_engine_t *eng, const char *repl, size_t repl_len,
                                bool fixed_strings) {
    ag_buf_t lit;
    ag_buf_init(&lit);
    csd_repl_seg_t *segs = nullptr;
    size_t seg_count = 0;
    size_t seg_cap = 0;
    bool has_group = false;

    if (fixed_strings) {
        if (repl_len > 0 && !ag_buf_append(&lit, repl, repl_len)) {
            ag_buf_destroy(&lit);
            return false;
        }
        eng->repl_lit_buf = lit.data;
        eng->repl_lit_len = lit.len;
        eng->repl_segs = nullptr;
        eng->repl_seg_count = 0;
        eng->repl_is_plain = true;
        return true;
    }

    size_t cur_lit_start = 0;
    for (size_t i = 0; i < repl_len;) {
        char c = repl[i];
        if (c == '\\' && i + 1 < repl_len) {
            char nx = repl[i + 1];
            if (nx == 'n' || nx == 't' || nx == 'r' || nx == '\\') {
                char out_c = nx == 'n' ? '\n' : (nx == 't' ? '\t' : (nx == 'r' ? '\r' : '\\'));
                if (!ag_buf_append_ch(&lit, out_c)) {
                    goto oom;
                }
                i += 2;
                continue;
            }
            if (!ag_buf_append_ch(&lit, c)) {
                goto oom;
            }
            i++;
            continue;
        }

        if (c == '$' && i + 1 < repl_len) {
            char nx = repl[i + 1];
            if (nx == '$') {
                if (!ag_buf_append_ch(&lit, '$')) {
                    goto oom;
                }
                i += 2;
                continue;
            }

            bool matched_cap = false;
            uint32_t grp_idx = UINT32_MAX;
            size_t advance = 0;

            if (nx == '&') {
                matched_cap = true;
                grp_idx = 0;
                advance = 2;
            } else if (nx == '{') {
                size_t close_pos = i + 2;
                while (close_pos < repl_len && repl[close_pos] != '}') {
                    close_pos++;
                }
                if (close_pos < repl_len && close_pos > i + 2) {
                    const char *inner = repl + i + 2;
                    size_t inner_len = close_pos - (i + 2);
                    bool all_digits = true;
                    uint32_t num = 0;
                    for (size_t k = 0; k < inner_len; ++k) {
                        if (inner[k] < '0' || inner[k] > '9') {
                            all_digits = false;
                            break;
                        }
                        if (num < 100000u) {
                            num = num * 10u + (uint32_t)(inner[k] - '0');
                        }
                    }
                    matched_cap = true;
                    advance = (close_pos - i) + 1;
                    if (all_digits) {
                        grp_idx = num;
                    } else {
                        int g = lookup_named_group(eng, inner, inner_len);
                        grp_idx = g > 0 ? (uint32_t)g : UINT32_MAX;
                    }
                }
            } else if (nx >= '0' && nx <= '9') {
                matched_cap = true;
                if (nx == '0') {
                    grp_idx = 0;
                    advance = 2;
                } else {
                    uint32_t d1 = (uint32_t)(nx - '0');
                    if (i + 2 < repl_len && repl[i + 2] >= '0' && repl[i + 2] <= '9') {
                        uint32_t d2 = d1 * 10u + (uint32_t)(repl[i + 2] - '0');
                        if (d2 <= eng->capture_count) {
                            grp_idx = d2;
                            advance = 3;
                        } else {
                            grp_idx = d1;
                            advance = 2;
                        }
                    } else {
                        grp_idx = d1;
                        advance = 2;
                    }
                }
            } else if ((nx >= 'a' && nx <= 'z') || (nx >= 'A' && nx <= 'Z') || nx == '_') {
                size_t end = i + 2;
                while (end < repl_len &&
                       ((repl[end] >= 'a' && repl[end] <= 'z') ||
                        (repl[end] >= 'A' && repl[end] <= 'Z') ||
                        (repl[end] >= '0' && repl[end] <= '9') || repl[end] == '_')) {
                    end++;
                }
                int g = lookup_named_group(eng, repl + i + 1, end - (i + 1));
                if (g > 0) {
                    matched_cap = true;
                    grp_idx = (uint32_t)g;
                    advance = end - i;
                }
            }

            if (matched_cap) {
                if (lit.len > cur_lit_start) {
                    csd_repl_seg_t lseg = {
                        .kind = CSD_SEG_LIT,
                        .off = cur_lit_start,
                        .len = lit.len - cur_lit_start,
                        .grp = 0,
                    };
                    if (!push_repl_seg(&segs, &seg_count, &seg_cap, lseg)) {
                        goto oom;
                    }
                    cur_lit_start = lit.len;
                }
                csd_repl_seg_t gseg = {
                    .kind = CSD_SEG_GROUP_NUM,
                    .off = 0,
                    .len = 0,
                    .grp = grp_idx,
                };
                if (!push_repl_seg(&segs, &seg_count, &seg_cap, gseg)) {
                    goto oom;
                }
                has_group = true;
                i += advance;
                continue;
            }
        }

        if (!ag_buf_append_ch(&lit, c)) {
            goto oom;
        }
        i++;
    }

    if (has_group && lit.len > cur_lit_start) {
        csd_repl_seg_t lseg = {
            .kind = CSD_SEG_LIT,
            .off = cur_lit_start,
            .len = lit.len - cur_lit_start,
            .grp = 0,
        };
        if (!push_repl_seg(&segs, &seg_count, &seg_cap, lseg)) {
            goto oom;
        }
    }

    eng->repl_lit_buf = lit.data;
    eng->repl_lit_len = lit.len;
    if (!has_group) {
        free(segs);
        eng->repl_segs = nullptr;
        eng->repl_seg_count = 0;
        eng->repl_is_plain = true;
    } else {
        eng->repl_segs = segs;
        eng->repl_seg_count = seg_count;
        eng->repl_is_plain = false;
    }
    return true;

oom:
    ag_buf_destroy(&lit);
    free(segs);
    return false;
}

// ============================================================================
// Regex Structural Analyzer & Mandatory Literal Prefilter Extractor
// ============================================================================

typedef struct {
    char best_lit[64];
    size_t best_len;
    bool best_is_prefix;
    bool can_match_newline;
    bool has_bol_anchor;
    bool has_eol_anchor;
    bool has_subject_anchor;
    bool has_word_boundary;
    bool ascii_only;
    bool bail_prefilter;
} regex_analysis_t;

static void analysis_consider(regex_analysis_t *a, const char *cur, size_t cur_len,
                              bool cur_is_prefix) {
    if (cur_len == 0) {
        return;
    }
    if (a->best_len == 0 || cur_len > a->best_len ||
        (cur_is_prefix && !a->best_is_prefix && cur_len >= 2 && cur_len + 2 > a->best_len)) {
        size_t n = cur_len > sizeof(a->best_lit) ? sizeof(a->best_lit) : cur_len;
        memcpy(a->best_lit, cur, n);
        a->best_len = n;
        a->best_is_prefix = cur_is_prefix;
    }
}

static size_t skip_bracket_expr(const char *pat, size_t len, size_t start, regex_analysis_t *a) {
    size_t i = start + 1;
    bool negated = false;
    if (i < len && pat[i] == '^') {
        negated = true;
        a->can_match_newline = true;
        a->ascii_only = false;
        i++;
    }
    if (i < len && pat[i] == ']') {
        i++;
    }
    while (i < len) {
        char c = pat[i];
        if (c == ']') {
            return i + 1;
        }
        if ((unsigned char)c >= 0x80u) {
            a->ascii_only = false;
        }
        if (c == '\n') {
            a->can_match_newline = true;
        }
        if (c == '[' && i + 1 < len &&
            (pat[i + 1] == ':' || pat[i + 1] == '.' || pat[i + 1] == '=')) {
            char kind = pat[i + 1];
            size_t j = i + 2;
            while (j + 1 < len && !(pat[j] == kind && pat[j + 1] == ']')) {
                j++;
            }
            if (j + 1 < len) {
                if (kind == ':' && j - (i + 2) == 5 &&
                    (memcmp(pat + i + 2, "space", 5) == 0 ||
                     memcmp(pat + i + 2, "cntrl", 5) == 0)) {
                    a->can_match_newline = true;
                }
                a->ascii_only = false;
                i = j + 2;
                continue;
            }
        }
        if (c == '\\' && i + 1 < len) {
            char nx = pat[i + 1];
            if (nx == 'n' || nx == 'r' || nx == 's' || nx == 'v' || nx == 'D' || nx == 'W' ||
                nx == 'x' || nx == 'u' || nx == 'p' || nx == 'P' || (nx >= '0' && nx <= '7')) {
                a->can_match_newline = true;
            }
            if (nx == 'D' || nx == 'W' || nx == 'S' || nx == 'p' || nx == 'P' || nx == 'x' ||
                nx == 'u' || (unsigned char)nx >= 0x80u) {
                a->ascii_only = false;
            }
            i += 2;
            continue;
        }
        i++;
    }
    (void)negated;
    return len;
}

static size_t find_matching_rparen(const char *pat, size_t len, size_t open_pos,
                                   bool *has_top_alt) {
    int depth = 0;
    *has_top_alt = false;
    for (size_t i = open_pos; i < len; ++i) {
        char c = pat[i];
        if (c == '\\' && i + 1 < len) {
            i++;
            continue;
        }
        if (c == '[') {
            regex_analysis_t dummy = {};
            size_t end = skip_bracket_expr(pat, len, i, &dummy);
            i = end > 0 ? end - 1 : i;
            continue;
        }
        if (c == '(') {
            depth++;
        } else if (c == ')') {
            depth--;
            if (depth == 0) {
                return i;
            }
        } else if (c == '|' && depth == 1) {
            *has_top_alt = true;
        }
    }
    return len;
}

static size_t parse_quantifier(const char *pat, size_t len, size_t pos, bool *is_optional,
                               bool *is_repeat) {
    *is_optional = false;
    *is_repeat = false;
    if (pos >= len) {
        return pos;
    }
    char q = pat[pos];
    if (q == '?' || q == '*') {
        *is_optional = true;
        *is_repeat = true;
        pos++;
        if (pos < len && (pat[pos] == '?' || pat[pos] == '+')) {
            pos++;
        }
        return pos;
    }
    if (q == '+') {
        *is_optional = false;
        *is_repeat = true;
        pos++;
        if (pos < len && (pat[pos] == '?' || pat[pos] == '+')) {
            pos++;
        }
        return pos;
    }
    if (q == '{') {
        size_t j = pos + 1;
        if (j < len && pat[j] >= '0' && pat[j] <= '9') {
            uint64_t min_v = 0;
            while (j < len && pat[j] >= '0' && pat[j] <= '9') {
                if (min_v < 1000000ULL) {
                    min_v = min_v * 10ULL + (uint64_t)(pat[j] - '0');
                }
                j++;
            }
            bool has_comma = false;
            uint64_t max_v = min_v;
            bool has_max = true;
            if (j < len && pat[j] == ',') {
                has_comma = true;
                j++;
                if (j < len && pat[j] >= '0' && pat[j] <= '9') {
                    max_v = 0;
                    while (j < len && pat[j] >= '0' && pat[j] <= '9') {
                        if (max_v < 1000000ULL) {
                            max_v = max_v * 10ULL + (uint64_t)(pat[j] - '0');
                        }
                        j++;
                    }
                } else {
                    has_max = false;
                }
            }
            if (j < len && pat[j] == '}') {
                *is_optional = (min_v == 0);
                *is_repeat = has_comma ? (!has_max || max_v != 1 || min_v != 1) : (min_v != 1);
                j++;
                if (j < len && (pat[j] == '?' || pat[j] == '+')) {
                    j++;
                }
                return j;
            }
        }
    }
    return pos;
}

// First pass: scan entire pattern for structural safety properties (newline, anchors, ascii, flags)
static void scan_regex_properties(const char *pat, size_t len, uint32_t flags,
                                  regex_analysis_t *a) {
    bool want_icase = (flags & CSD_FLAG_ICASE) != 0;
    bool want_word = (flags & CSD_FLAG_WORD) != 0;
    bool want_dotall = (flags & CSD_FLAG_DOTALL) != 0;

    a->can_match_newline = want_dotall;
    a->ascii_only = !want_icase && !want_word && !want_dotall;
    if (want_word) {
        a->has_word_boundary = true;
    }

    for (size_t i = 0; i < len;) {
        char c = pat[i];
        if ((unsigned char)c >= 0x80u) {
            a->ascii_only = false;
        }
        if (c == '\n') {
            a->can_match_newline = true;
        }
        if (c == '[') {
            i = skip_bracket_expr(pat, len, i, a);
            continue;
        }
        if (c == '\\' && i + 1 < len) {
            char nx = pat[i + 1];
            switch (nx) {
            case 'n':
            case 'r':
            case 's':
            case 'v':
            case 'V':
            case 'R':
            case 'X':
                a->can_match_newline = true;
                a->ascii_only = false;
                break;
            case 'D':
            case 'W':
                a->can_match_newline = true;
                a->ascii_only = false;
                break;
            case 'S':
            case 'H':
            case 'N':
            case 'p':
            case 'P':
            case 'x':
            case 'u':
            case 'c':
            case 'C':
            case 'K':
            case 'Q':
                a->can_match_newline = true;
                a->ascii_only = false;
                a->bail_prefilter = true;
                break;
            case 'b':
                a->has_word_boundary = true;
                a->ascii_only = false;
                break;
            case 'B':
                a->has_word_boundary = true;
                a->has_bol_anchor = true;
                a->has_eol_anchor = true;
                a->ascii_only = false;
                break;
            case 'A':
            case 'G':
                a->has_subject_anchor = true;
                a->has_bol_anchor = true;
                break;
            case 'Z':
            case 'z':
                a->has_subject_anchor = true;
                a->has_eol_anchor = true;
                break;
            case '0':
            case '1':
            case '2':
            case '3':
            case '4':
            case '5':
            case '6':
            case '7':
            case '8':
            case '9':
                if (nx == '0') {
                    a->can_match_newline = true;
                }
                break;
            default:
                if ((unsigned char)nx >= 0x80u) {
                    a->ascii_only = false;
                }
                break;
            }
            i += 2;
            continue;
        }
        if (c == '.') {
            a->ascii_only = false;
            i++;
            continue;
        }
        if (c == '^') {
            a->has_bol_anchor = true;
            i++;
            continue;
        }
        if (c == '$') {
            a->has_eol_anchor = true;
            i++;
            continue;
        }
        if (c == '(' && i + 1 < len && pat[i + 1] == '?') {
            if (i + 2 < len) {
                char q = pat[i + 2];
                if (q == ':') {
                    i += 3;
                    continue;
                }
                if (q == '<' && i + 3 < len && pat[i + 3] != '=' && pat[i + 3] != '!') {
                    // Named capture (?<name>...)
                    size_t j = i + 3;
                    while (j < len && pat[j] != '>') j++;
                    i = (j < len) ? j + 1 : len;
                    continue;
                }
                if (q == 'P' && i + 3 < len && pat[i + 3] == '<') {
                    // Python-style named capture (?P<name>...)
                    size_t j = i + 4;
                    while (j < len && pat[j] != '>') j++;
                    i = (j < len) ? j + 1 : len;
                    continue;
                }
                if (q == '=' || q == '!') {
                    a->has_eol_anchor = true;
                    a->ascii_only = false;
                    i += 3;
                    continue;
                }
                if (q == '<' && i + 3 < len && (pat[i + 3] == '=' || pat[i + 3] == '!')) {
                    a->has_bol_anchor = true;
                    a->ascii_only = false;
                    i += 4;
                    continue;
                }
                // Inline modifiers (?i), (?s), (?m), (?x), etc. — bail out conservatively!
                a->can_match_newline = true;
                a->has_bol_anchor = true;
                a->has_eol_anchor = true;
                a->has_subject_anchor = true;
                a->ascii_only = false;
                a->bail_prefilter = true;
                return;
            }
        }
        i++;
    }
}

static bool has_top_level_alt(const char *pat, size_t len) {
    int depth = 0;
    for (size_t i = 0; i < len; ++i) {
        char c = pat[i];
        if (c == '\\' && i + 1 < len) {
            i++;
            continue;
        }
        if (c == '[') {
            regex_analysis_t dummy = {};
            size_t end = skip_bracket_expr(pat, len, i, &dummy);
            i = end > 0 ? end - 1 : i;
            continue;
        }
        if (c == '(') {
            depth++;
        } else if (c == ')') {
            if (depth > 0) depth--;
        } else if (c == '|' && depth == 0) {
            return true;
        }
    }
    return false;
}

static void extract_prefilter_seq(const char *pat, size_t start, size_t end, bool want_icase,
                                  regex_analysis_t *a, char *cur, size_t *cur_len,
                                  bool *cur_is_prefix, bool *at_start, int depth) {
    if (depth > 8 || a->bail_prefilter) {
        return;
    }

    size_t i = start;
    while (i < end) {
        char c = pat[i];

        // Anchors
        if (c == '^' || c == '$') {
            analysis_consider(a, cur, *cur_len, *cur_is_prefix);
            *cur_len = 0;
            *at_start = false;
            i++;
            continue;
        }

        // Bracket expression [...]
        if (c == '[') {
            analysis_consider(a, cur, *cur_len, *cur_is_prefix);
            *cur_len = 0;
            *at_start = false;
            regex_analysis_t dummy = {};
            size_t b_end = skip_bracket_expr(pat, end, i, &dummy);
            bool opt = false, rep = false;
            i = parse_quantifier(pat, end, b_end, &opt, &rep);
            continue;
        }

        // Group (...)
        if (c == '(') {
            bool grp_has_alt = false;
            size_t rparen = find_matching_rparen(pat, end, i, &grp_has_alt);
            if (rparen >= end) {
                analysis_consider(a, cur, *cur_len, *cur_is_prefix);
                *cur_len = 0;
                return;
            }
            bool opt = false, rep = false;
            size_t after_q = parse_quantifier(pat, end, rparen + 1, &opt, &rep);

            size_t body_start = i + 1;
            bool can_recurse = !opt && !grp_has_alt;
            if (body_start < rparen && pat[body_start] == '?') {
                if (body_start + 1 < rparen && pat[body_start + 1] == ':') {
                    body_start += 2;
                } else if (body_start + 2 < rparen && pat[body_start + 1] == '<' &&
                           pat[body_start + 2] != '=' && pat[body_start + 2] != '!') {
                    size_t j = body_start + 2;
                    while (j < rparen && pat[j] != '>') j++;
                    if (j < rparen) {
                        body_start = j + 1;
                    } else {
                        can_recurse = false;
                    }
                } else if (body_start + 2 < rparen && pat[body_start + 1] == 'P' &&
                           pat[body_start + 2] == '<') {
                    size_t j = body_start + 3;
                    while (j < rparen && pat[j] != '>') j++;
                    if (j < rparen) {
                        body_start = j + 1;
                    } else {
                        can_recurse = false;
                    }
                } else {
                    // Lookaround or special group
                    can_recurse = false;
                }
            }

            if (can_recurse) {
                extract_prefilter_seq(pat, body_start, rparen, want_icase, a, cur, cur_len,
                                      cur_is_prefix, at_start, depth + 1);
                if (rep) {
                    analysis_consider(a, cur, *cur_len, *cur_is_prefix);
                    *cur_len = 0;
                    *at_start = false;
                }
            } else {
                analysis_consider(a, cur, *cur_len, *cur_is_prefix);
                *cur_len = 0;
                *at_start = false;
            }
            i = after_q;
            continue;
        }

        // Wildcard '.'
        if (c == '.') {
            analysis_consider(a, cur, *cur_len, *cur_is_prefix);
            *cur_len = 0;
            *at_start = false;
            bool opt = false, rep = false;
            i = parse_quantifier(pat, end, i + 1, &opt, &rep);
            continue;
        }

        // Escape sequence
        bool is_lit = false;
        char lit_ch = '\0';
        size_t atom_end = i + 1;

        if (c == '\\') {
            if (i + 1 >= end) {
                break;
            }
            char nx = pat[i + 1];
            atom_end = i + 2;
            if (nx == 't') {
                is_lit = true;
                lit_ch = '\t';
            } else if (nx == 'r') {
                is_lit = true;
                lit_ch = '\r';
            } else if (nx == 'n') {
                is_lit = true;
                lit_ch = '\n';
            } else if (is_regex_metachar(nx) || nx == '/' || nx == '-' || nx == '_' || nx == '=' ||
                       nx == ':' || nx == ';') {
                is_lit = true;
                lit_ch = nx;
            } else {
                // Class/assertion/backref: not a literal
                is_lit = false;
            }
        } else if ((unsigned char)c >= 0x80u) {
            // Treat multi-byte UTF-8 sequence as a single non-literal atom so trailing
            // quantifiers like `é?` apply to the entire codepoint.
            is_lit = false;
            atom_end = i + 1;
            while (atom_end < end && (((unsigned char)pat[atom_end] & 0xC0u) == 0x80u)) {
                atom_end++;
            }
        } else if (!is_regex_metachar(c)) {
            is_lit = true;
            lit_ch = c;
            atom_end = i + 1;
        }

        bool opt = false, rep = false;
        size_t after_q = parse_quantifier(pat, end, atom_end, &opt, &rep);

        if (is_lit && !opt && (!want_icase || (unsigned char)lit_ch < 0x80u)) {
            if (*cur_len == 0) {
                *cur_is_prefix = (*at_start && !a->has_bol_anchor);
            }
            if (*cur_len < sizeof(a->best_lit)) {
                cur[(*cur_len)++] = lit_ch;
            }
            if (rep) {
                analysis_consider(a, cur, *cur_len, *cur_is_prefix);
                *cur_len = 0;
                *at_start = false;
            }
        } else {
            analysis_consider(a, cur, *cur_len, *cur_is_prefix);
            *cur_len = 0;
            *at_start = false;
        }
        i = after_q;
    }
}

static void analyze_regex_pattern(const char *pat, size_t len, uint32_t flags,
                                  regex_analysis_t *a) {
    memset(a, 0, sizeof(*a));
    if (len == 0) {
        a->ascii_only = false;
        return;
    }
    scan_regex_properties(pat, len, flags, a);
    if (a->bail_prefilter || has_top_level_alt(pat, len)) {
        return;
    }
    bool want_icase = (flags & CSD_FLAG_ICASE) != 0;
    char cur[64];
    size_t cur_len = 0;
    bool cur_is_prefix = false;
    bool at_start = true;
    extract_prefilter_seq(pat, 0, len, want_icase, a, cur, &cur_len, &cur_is_prefix, &at_start, 0);
    analysis_consider(a, cur, cur_len, cur_is_prefix);
    if ((flags & CSD_FLAG_WORD) != 0 || a->has_word_boundary) {
        a->best_is_prefix = false;
    }
}

// ============================================================================
// Engine Compile / Destroy / Worker Context
// ============================================================================

bool csd_engine_compile(csd_engine_t *eng, const char *find, size_t find_len, const char *repl,
                        size_t repl_len, csd_compile_opts_t opts, char *err_buf, size_t err_cap) {
    memset(eng, 0, sizeof(*eng));
    eng->flags = opts.flags;
    eng->max_replacements = opts.max_replacements;
    eng->across = opts.across;

    bool want_icase = (opts.flags & CSD_FLAG_ICASE) != 0;
    bool want_word = (opts.flags & CSD_FLAG_WORD) != 0;

    // Auto-detect pure literal fast path (ZERO dlopen!)
    bool use_literal = false;
    if (opts.fixed_strings) {
        use_literal = true;
    } else if (is_pure_literal_pattern(find, find_len) && !want_icase && !want_word &&
               !repl_has_captures(repl, repl_len)) {
        use_literal = true;
    }

    if (use_literal) {
        if (want_word) {
            eng->mode = CSD_MODE_LITERAL_WORD;
        } else if (want_icase) {
            eng->mode = CSD_MODE_LITERAL_CI;
        } else {
            eng->mode = CSD_MODE_LITERAL_CS;
        }

        eng->lit_find_len = find_len;
        eng->lit_find = (char *)malloc(find_len + 1);
        if (eng->lit_find == nullptr) {
            set_err(err_buf, err_cap, "out of memory");
            return false;
        }
        if (find_len > 0) {
            memcpy(eng->lit_find, find, find_len);
        }
        eng->lit_find[find_len] = '\0';

        if (want_icase) {
            eng->lit_find_lower = (char *)malloc(find_len + 1);
            if (eng->lit_find_lower == nullptr) {
                csd_engine_destroy(eng);
                set_err(err_buf, err_cap, "out of memory");
                return false;
            }
            for (size_t i = 0; i < find_len; ++i) {
                eng->lit_find_lower[i] = (char)ascii_lower((unsigned char)find[i]);
            }
            eng->lit_find_lower[find_len] = '\0';
        }

        bool has_nl = (find_len > 0 && memchr(find, '\n', find_len) != nullptr);
        eng->can_match_newline = has_nl;
        eng->can_stream_lines = (find_len > 0 && find_len < 65536u && !has_nl && !opts.across);
        eng->can_parallel_chunks = (find_len > 0 && !has_nl && opts.max_replacements == 0);

        if (!compile_replacement(eng, repl, repl_len, opts.fixed_strings)) {
            csd_engine_destroy(eng);
            set_err(err_buf, err_cap, "out of memory");
            return false;
        }
        return true;
    }

    // Analyze regex structure for prefilter, streaming, and parallel chunking
    regex_analysis_t analysis;
    analyze_regex_pattern(find, find_len, opts.flags, &analysis);
    eng->can_match_newline = analysis.can_match_newline;
    eng->has_bol_anchor = analysis.has_bol_anchor;
    eng->has_eol_anchor = analysis.has_eol_anchor;
    eng->has_subject_anchor = analysis.has_subject_anchor;

    bool multiline = (opts.flags & CSD_FLAG_MULTILINE) != 0;
    bool line_safe = !analysis.can_match_newline && !analysis.has_subject_anchor &&
                     (multiline || (!analysis.has_bol_anchor && !analysis.has_eol_anchor));
    eng->can_stream_lines = line_safe && !opts.across;
    eng->can_parallel_chunks = line_safe && (opts.max_replacements == 0);

    if (analysis.best_len > 0) {
        eng->prefilter = (char *)malloc(analysis.best_len + 1);
        if (eng->prefilter == nullptr) {
            set_err(err_buf, err_cap, "out of memory");
            return false;
        }
        memcpy(eng->prefilter, analysis.best_lit, analysis.best_len);
        eng->prefilter[analysis.best_len] = '\0';
        eng->prefilter_len = analysis.best_len;
        eng->prefilter_is_prefix = analysis.best_is_prefix;
        eng->prefilter_ci = want_icase;
        if (want_icase) {
            eng->prefilter_lower = (char *)malloc(analysis.best_len + 1);
            if (eng->prefilter_lower == nullptr) {
                csd_engine_destroy(eng);
                set_err(err_buf, err_cap, "out of memory");
                return false;
            }
            for (size_t i = 0; i < analysis.best_len; ++i) {
                eng->prefilter_lower[i] = (char)ascii_lower((unsigned char)analysis.best_lit[i]);
            }
            eng->prefilter_lower[analysis.best_len] = '\0';
        }
    }

    // Build effective regex pattern (wrapping with \b(?:...)\b for -f w)
    ag_buf_t pat_buf;
    ag_buf_init(&pat_buf);
    const char *eff_pat = find;
    size_t eff_len = find_len;

#if defined(AGENTIC_HAVE_PCRE2) && AGENTIC_HAVE_PCRE2
    if (pcre2_ensure_loaded()) {
        if (want_word) {
            if (!ag_buf_append_str(&pat_buf, "\\b(?:") ||
                !ag_buf_append(&pat_buf, find, find_len) ||
                !ag_buf_append_str(&pat_buf, ")\\b")) {
                ag_buf_destroy(&pat_buf);
                csd_engine_destroy(eng);
                set_err(err_buf, err_cap, "out of memory");
                return false;
            }
            eff_pat = pat_buf.data;
            eff_len = pat_buf.len;
        }

        uint32_t pcre_opts = 0;
        bool used_utf = false;
        if (!analysis.ascii_only) {
            pcre_opts |= PCRE2_UTF;
#ifdef PCRE2_MATCH_INVALID_UTF
            pcre_opts |= PCRE2_MATCH_INVALID_UTF;
#endif
            used_utf = true;
        }
        if (want_icase) {
            pcre_opts |= PCRE2_CASELESS;
        }
        if (multiline) {
            pcre_opts |= PCRE2_MULTILINE;
        }
        if ((opts.flags & CSD_FLAG_DOTALL) != 0) {
            pcre_opts |= PCRE2_DOTALL;
        }

        int err_code = 0;
        PCRE2_SIZE err_off = 0;
        pcre2_code *code =
            P2_COMPILE((PCRE2_SPTR)eff_pat, eff_len, pcre_opts, &err_code, &err_off, nullptr);
        if (code == nullptr && used_utf) {
            // Retry without UTF flags in case pattern has raw non-UTF bytes
            uint32_t raw_opts = pcre_opts & ~(uint32_t)PCRE2_UTF;
#ifdef PCRE2_MATCH_INVALID_UTF
            raw_opts &= ~(uint32_t)PCRE2_MATCH_INVALID_UTF;
#endif
            if (raw_opts != pcre_opts) {
                int err_code2 = 0;
                PCRE2_SIZE err_off2 = 0;
                code = P2_COMPILE((PCRE2_SPTR)eff_pat, eff_len, raw_opts, &err_code2, &err_off2,
                                  nullptr);
                if (code != nullptr) {
                    used_utf = false;
                }
            }
        }
        ag_buf_destroy(&pat_buf);

        if (code == nullptr) {
            PCRE2_UCHAR msg[256];
            P2_GET_ERROR(err_code, msg, sizeof(msg));
            if (err_buf != nullptr && err_cap > 0) {
                (void)snprintf(err_buf, err_cap, "regex error at offset %zu: %s", (size_t)err_off,
                               (const char *)msg);
            }
            csd_engine_destroy(eng);
            return false;
        }

        bool use_jit = false;
#if defined(AGENTIC_PCRE2_DLOPEN) && AGENTIC_PCRE2_DLOPEN
        if (P2_JIT_COMPILE != nullptr && P2_JIT_MATCH != nullptr) {
            if (P2_JIT_COMPILE(code, PCRE2_JIT_COMPLETE) == 0) {
                use_jit = true;
            }
        }
#else
        if (P2_JIT_COMPILE(code, PCRE2_JIT_COMPLETE) == 0) {
            use_jit = true;
        }
#endif

        uint32_t cap_count = 0;
        (void)P2_PATTERN_INFO(code, PCRE2_INFO_CAPTURECOUNT, &cap_count);

        eng->mode = CSD_MODE_PCRE2;
        eng->re_pcre2 = code;
        eng->pcre2_jit = use_jit;
        eng->pcre2_utf = used_utf;
        eng->capture_count = cap_count;

        if (!compile_replacement(eng, repl, repl_len, false)) {
            csd_engine_destroy(eng);
            set_err(err_buf, err_cap, "out of memory");
            return false;
        }
        return true;
    }
#endif

    // POSIX Extended Regular Expression fallback
    if (want_word) {
#if defined(__APPLE__)
        const char *wb_l = "[[:<:]](";
        const char *wb_r = ")[[:>:]]";
#else
        const char *wb_l = "\\<(";
        const char *wb_r = ")\\>";
#endif
        if (!ag_buf_append_str(&pat_buf, wb_l) || !ag_buf_append(&pat_buf, find, find_len) ||
            !ag_buf_append_str(&pat_buf, wb_r)) {
            ag_buf_destroy(&pat_buf);
            csd_engine_destroy(eng);
            set_err(err_buf, err_cap, "out of memory");
            return false;
        }
        eff_pat = pat_buf.data;
        eff_len = pat_buf.len;
    } else {
        if (!ag_buf_append(&pat_buf, find, find_len)) {
            ag_buf_destroy(&pat_buf);
            csd_engine_destroy(eng);
            set_err(err_buf, err_cap, "out of memory");
            return false;
        }
        if (pat_buf.data == nullptr) {
            if (!ag_buf_reserve(&pat_buf, 1)) {
                csd_engine_destroy(eng);
                set_err(err_buf, err_cap, "out of memory");
                return false;
            }
            pat_buf.data[0] = '\0';
        }
        eff_pat = pat_buf.data;
        eff_len = pat_buf.len;
    }
    (void)eff_len;

    regex_t *re = (regex_t *)malloc(sizeof(regex_t));
    if (re == nullptr) {
        ag_buf_destroy(&pat_buf);
        csd_engine_destroy(eng);
        set_err(err_buf, err_cap, "out of memory");
        return false;
    }
    int cflags = REG_EXTENDED;
    if (want_icase) {
        cflags |= REG_ICASE;
    }
    if ((opts.flags & CSD_FLAG_MULTILINE) != 0) {
        cflags |= REG_NEWLINE;
    }
    int rc = regcomp(re, eff_pat, cflags);
    ag_buf_destroy(&pat_buf);
    if (rc != 0) {
        char msg[256];
        (void)regerror(rc, re, msg, sizeof(msg));
        free(re);
        csd_engine_destroy(eng);
        if (err_buf != nullptr && err_cap > 0) {
            (void)snprintf(err_buf, err_cap, "regex error: %s", msg);
        }
        return false;
    }

    eng->mode = CSD_MODE_POSIX;
    eng->posix_re = re;
    eng->capture_count = (uint32_t)re->re_nsub;

    if (!compile_replacement(eng, repl, repl_len, false)) {
        csd_engine_destroy(eng);
        set_err(err_buf, err_cap, "out of memory");
        return false;
    }
    return true;
}

void csd_engine_destroy(csd_engine_t *eng) {
    if (eng == nullptr) {
        return;
    }
    free(eng->lit_find);
    free(eng->lit_find_lower);
    free(eng->prefilter);
    free(eng->prefilter_lower);
    free(eng->repl_lit_buf);
    free(eng->repl_segs);
#if defined(AGENTIC_HAVE_PCRE2) && AGENTIC_HAVE_PCRE2
    if (eng->re_pcre2 != nullptr) {
        P2_CODE_FREE((pcre2_code *)eng->re_pcre2);
    }
#endif
    if (eng->posix_re != nullptr) {
        regfree((regex_t *)eng->posix_re);
        free(eng->posix_re);
    }
    memset(eng, 0, sizeof(*eng));
}

void csd_worker_ctx_init(csd_worker_ctx_t *wctx, const csd_engine_t *eng) {
    memset(wctx, 0, sizeof(*wctx));
#if defined(AGENTIC_HAVE_PCRE2) && AGENTIC_HAVE_PCRE2
    if (eng != nullptr && eng->mode == CSD_MODE_PCRE2 && eng->re_pcre2 != nullptr) {
        wctx->re_match_data = P2_MATCH_DATA_CREATE((const pcre2_code *)eng->re_pcre2, nullptr);
    }
#else
    (void)eng;
#endif
}

void csd_worker_ctx_destroy(csd_worker_ctx_t *wctx) {
    if (wctx == nullptr) {
        return;
    }
#if defined(AGENTIC_HAVE_PCRE2) && AGENTIC_HAVE_PCRE2
    if (wctx->re_match_data != nullptr) {
        P2_MATCH_DATA_FREE((pcre2_match_data *)wctx->re_match_data);
    }
#endif
    memset(wctx, 0, sizeof(*wctx));
}

// ============================================================================
// Fast SIMD Case-Insensitive Literal Search
// ============================================================================

static bool memeq_ci_lower(const char *hay, const char *needle_lower, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        if (ascii_lower((unsigned char)hay[i]) != (unsigned char)needle_lower[i]) {
            return false;
        }
    }
    return true;
}

static const char *find_lit_ci(const char *hay, size_t hlen, const char *needle_lower,
                               size_t nlen) {
    if (nlen == 0) {
        return hay;
    }
    if (nlen > hlen) {
        return nullptr;
    }

    uint8_t first_lo = (uint8_t)needle_lower[0];
    uint8_t last_lo = (uint8_t)needle_lower[nlen - 1];
    bool first_alpha = (first_lo >= 'a' && first_lo <= 'z');
    bool last_alpha = (last_lo >= 'a' && last_lo <= 'z');
    size_t limit = hlen - nlen + 1;
    size_t i = 0;

#if defined(__aarch64__)
    uint8x16_t vfirst = vdupq_n_u8(first_lo);
    uint8x16_t vlast = vdupq_n_u8(last_lo);
    uint8x16_t vmask20 = vdupq_n_u8(0x20u);
    static const uint8_t k_bits[16] = {1, 2, 4, 8, 16, 32, 64, 128,
                                       1, 2, 4, 8, 16, 32, 64, 128};
    uint8x16_t vbits = vld1q_u8(k_bits);
    while (i + 16 <= limit) {
        uint8x16_t h0 = vld1q_u8((const uint8_t *)(hay + i));
        uint8x16_t h1 = vld1q_u8((const uint8_t *)(hay + i + nlen - 1));
        if (first_alpha) {
            h0 = vorrq_u8(h0, vmask20);
        }
        if (last_alpha) {
            h1 = vorrq_u8(h1, vmask20);
        }
        uint8x16_t eq = vandq_u8(vceqq_u8(h0, vfirst), vceqq_u8(h1, vlast));
        if (vmaxvq_u8(eq) != 0) {
            uint8x16_t masked = vandq_u8(eq, vbits);
            uint8x16_t p1 = vpaddq_u8(masked, masked);
            uint8x16_t p2 = vpaddq_u8(p1, p1);
            uint8x16_t p3 = vpaddq_u8(p2, p2);
            uint16_t mask = vgetq_lane_u16(vreinterpretq_u16_u8(p3), 0);
            while (mask != 0) {
                int bit = __builtin_ctz(mask);
                const char *cand = hay + i + (size_t)bit;
                if (memeq_ci_lower(cand, needle_lower, nlen)) {
                    return cand;
                }
                mask &= (uint16_t)(mask - 1);
            }
        }
        i += 16;
    }
#elif defined(__x86_64__) && defined(__SSE2__)
    __m128i vfirst = _mm_set1_epi8((char)first_lo);
    __m128i vlast = _mm_set1_epi8((char)last_lo);
    __m128i vmask20 = _mm_set1_epi8(0x20);
    while (i + 16 <= limit) {
        __m128i h0 = _mm_loadu_si128((const __m128i *)(hay + i));
        __m128i h1 = _mm_loadu_si128((const __m128i *)(hay + i + nlen - 1));
        if (first_alpha) {
            h0 = _mm_or_si128(h0, vmask20);
        }
        if (last_alpha) {
            h1 = _mm_or_si128(h1, vmask20);
        }
        int mask = _mm_movemask_epi8(
            _mm_and_si128(_mm_cmpeq_epi8(h0, vfirst), _mm_cmpeq_epi8(h1, vlast)));
        while (mask != 0) {
            int bit = __builtin_ctz((unsigned)mask);
            const char *cand = hay + i + (size_t)bit;
            if (memeq_ci_lower(cand, needle_lower, nlen)) {
                return cand;
            }
            mask &= mask - 1;
        }
        i += 16;
    }
#endif

    for (; i < limit; ++i) {
        if (ascii_lower((unsigned char)hay[i]) == first_lo &&
            ascii_lower((unsigned char)hay[i + nlen - 1]) == last_lo &&
            memeq_ci_lower(hay + i, needle_lower, nlen)) {
            return hay + i;
        }
    }
    return nullptr;
}

static bool has_word_boundaries(const char *hay, size_t hlen, size_t moff, size_t nlen) {
    if (nlen == 0) {
        return false;
    }
    bool start_is_word = is_word_byte((unsigned char)hay[moff]);
    bool end_is_word = is_word_byte((unsigned char)hay[moff + nlen - 1]);
    bool left_ok = (moff == 0) ? start_is_word
                               : (is_word_byte((unsigned char)hay[moff - 1]) != start_is_word);
    if (!left_ok) {
        return false;
    }
    bool right_ok = (moff + nlen == hlen)
                        ? end_is_word
                        : (is_word_byte((unsigned char)hay[moff + nlen]) != end_is_word);
    return right_ok;
}

// ============================================================================
// Replacement Execution Paths
// ============================================================================

AG_INLINE const char *prefilter_find(const csd_engine_t *eng, const char *hay, size_t hlen) {
    if (eng->prefilter_ci) {
        return find_lit_ci(hay, hlen, eng->prefilter_lower, eng->prefilter_len);
    }
    return ag_simd_find_lit(hay, hlen, eng->prefilter, eng->prefilter_len);
}

#if defined(AGENTIC_HAVE_PCRE2) && AGENTIC_HAVE_PCRE2
AG_INLINE size_t find_prev_nl(const char *data, size_t floor_off, size_t pos) {
    size_t i = pos;
    while (i > floor_off) {
        i--;
        if (data[i] == '\n') {
            return i + 1;
        }
    }
    return floor_off;
}
#endif

static bool replace_literal(const csd_engine_t *eng, const char *input, size_t input_len,
                            size_t max_r, ag_buf_t *out, size_t *out_replacements) {
    const char *needle = eng->lit_find;
    size_t nlen = eng->lit_find_len;
    const char *repl = eng->repl_lit_buf;
    size_t rlen = eng->repl_lit_len;
    bool ci = (eng->flags & CSD_FLAG_ICASE) != 0;
    bool word = (eng->mode == CSD_MODE_LITERAL_WORD);

    // Edge case: empty literal needle (insert replacement at each position)
    if (AG_UNLIKELY(nlen == 0)) {
        out->len = 0;
        size_t count = 0;
        for (size_t i = 0; i <= input_len; ++i) {
            if (max_r == 0 || count < max_r) {
                if (rlen > 0 && !ag_buf_append(out, repl, rlen)) {
                    return false;
                }
                count++;
            }
            if (i < input_len && !ag_buf_append_ch(out, input[i])) {
                return false;
            }
        }
        *out_replacements = count;
        return true;
    }

    if (nlen > input_len) {
        *out_replacements = 0;
        return true;
    }

    // Find first match before touching `out` (zero-copy no-match fast path!)
    const char *hit = nullptr;
    size_t scan_pos = 0;
    for (;;) {
        if (scan_pos + nlen > input_len) {
            hit = nullptr;
            break;
        }
        hit = ci ? find_lit_ci(input + scan_pos, input_len - scan_pos, eng->lit_find_lower, nlen)
                 : ag_simd_find_lit(input + scan_pos, input_len - scan_pos, needle, nlen);
        if (hit == nullptr) {
            break;
        }
        size_t moff = (size_t)(hit - input);
        if (!word || has_word_boundaries(input, input_len, moff, nlen)) {
            break;
        }
        scan_pos = moff + 1;
    }

    if (hit == nullptr) {
        *out_replacements = 0;
        return true;
    }

    out->len = 0;
    size_t est = input_len + (rlen > nlen ? (rlen - nlen) * 8 : 0);
    if (!ag_buf_reserve(out, est)) {
        return false;
    }

    size_t copy_from = 0;
    size_t count = 0;
    while (hit != nullptr) {
        size_t moff = (size_t)(hit - input);
        if (moff > copy_from) {
            if (!ag_buf_append(out, input + copy_from, moff - copy_from)) {
                return false;
            }
        }
        if (rlen > 0) {
            if (!ag_buf_append(out, repl, rlen)) {
                return false;
            }
        }
        count++;
        copy_from = moff + nlen;
        if (max_r > 0 && count >= max_r) {
            break;
        }
        scan_pos = copy_from;
        hit = nullptr;
        while (scan_pos + nlen <= input_len) {
            const char *cand =
                ci ? find_lit_ci(input + scan_pos, input_len - scan_pos, eng->lit_find_lower, nlen)
                   : ag_simd_find_lit(input + scan_pos, input_len - scan_pos, needle, nlen);
            if (cand == nullptr) {
                break;
            }
            size_t coff = (size_t)(cand - input);
            if (!word || has_word_boundaries(input, input_len, coff, nlen)) {
                hit = cand;
                break;
            }
            scan_pos = coff + 1;
        }
    }

    if (copy_from < input_len) {
        if (!ag_buf_append(out, input + copy_from, input_len - copy_from)) {
            return false;
        }
    }
    if (out->data == nullptr) {
        if (!ag_buf_reserve(out, 1)) {
            return false;
        }
        out->data[0] = '\0';
    }
    *out_replacements = count;
    return true;
}

#if defined(AGENTIC_HAVE_PCRE2) && AGENTIC_HAVE_PCRE2
static bool append_pcre2_repl(const csd_engine_t *eng, const char *input,
                              const PCRE2_SIZE *ovector, int rc, ag_buf_t *out) {
    if (eng->repl_is_plain) {
        return eng->repl_lit_len == 0 || ag_buf_append(out, eng->repl_lit_buf, eng->repl_lit_len);
    }
    for (size_t i = 0; i < eng->repl_seg_count; ++i) {
        const csd_repl_seg_t *seg = &eng->repl_segs[i];
        if (seg->kind == CSD_SEG_LIT) {
            if (!ag_buf_append(out, eng->repl_lit_buf + seg->off, seg->len)) {
                return false;
            }
        } else {
            if (seg->grp < (uint32_t)rc) {
                PCRE2_SIZE s = ovector[2u * seg->grp];
                PCRE2_SIZE e = ovector[2u * seg->grp + 1u];
                if (s != PCRE2_UNSET && e != PCRE2_UNSET && e >= s) {
                    if (e > s && !ag_buf_append(out, input + s, e - s)) {
                        return false;
                    }
                }
            }
        }
    }
    return true;
}

AG_INLINE int exec_pcre2(const csd_engine_t *eng, const pcre2_code *code, PCRE2_SPTR subj,
                         size_t subj_len, size_t pos, uint32_t match_opts, pcre2_match_data *md) {
    if (eng->pcre2_jit) {
        int rc = P2_JIT_MATCH(code, subj, subj_len, pos, match_opts, md, nullptr);
        if (AG_UNLIKELY(rc == PCRE2_ERROR_JIT_STACKLIMIT)) {
            rc = P2_MATCH(code, subj, subj_len, pos, match_opts, md, nullptr);
        }
        return rc;
    }
    return P2_MATCH(code, subj, subj_len, pos, match_opts, md, nullptr);
}

static bool replace_pcre2(const csd_engine_t *eng, csd_worker_ctx_t *wctx, const char *input,
                          size_t input_len, size_t max_r, ag_buf_t *out, size_t *out_replacements) {
    const pcre2_code *code = (const pcre2_code *)eng->re_pcre2;
    pcre2_match_data *md = nullptr;
    bool owned_md = false;
    if (wctx != nullptr && wctx->re_match_data != nullptr) {
        md = (pcre2_match_data *)wctx->re_match_data;
    } else {
        md = P2_MATCH_DATA_CREATE(code, nullptr);
        if (md == nullptr) {
            return false;
        }
        owned_md = true;
    }

    size_t pos = 0;
    size_t copy_from = 0;
    size_t count = 0;
    bool started_out = false;
    bool ok = true;
    PCRE2_SPTR subj = (PCRE2_SPTR)(input != nullptr ? input : "");

    // Fast path 1: Mandatory literal PREFIX prefilter (e.g. "status=" from "status=([0-9]+)")
    // SIMD jumps straight to candidate prefix offsets before invoking PCRE2 JIT!
    if (eng->prefilter_len > 0 && eng->prefilter_is_prefix && !eng->has_bol_anchor) {
        bool bound_to_line = !eng->can_match_newline && !eng->has_eol_anchor;
        while (pos < input_len) {
            const char *hit = prefilter_find(eng, input + pos, input_len - pos);
            if (hit == nullptr) {
                break;
            }
            size_t cand = (size_t)(hit - input);
            size_t subj_end = input_len;
            if (bound_to_line) {
                size_t after_lit = cand + eng->prefilter_len;
                const char *nl =
                    ag_simd_memchr(input + after_lit, '\n', input_len - after_lit);
                subj_end = nl != nullptr ? (size_t)(nl - input) : input_len;
            }

            int rc = exec_pcre2(eng, code, subj, subj_end, cand, 0, md);
            if (rc == PCRE2_ERROR_NOMATCH) {
                if (bound_to_line) {
                    pos = subj_end < input_len ? subj_end + 1 : input_len;
                    continue;
                }
                break;
            }
            if (AG_UNLIKELY(rc < 0)) {
                break;
            }

            const PCRE2_SIZE *ov = P2_GET_OVECTOR(md);
            size_t mstart = ov[0];
            size_t mend = ov[1];

            if (!started_out) {
                out->len = 0;
                if (!ag_buf_reserve(out, input_len + 64)) {
                    ok = false;
                    break;
                }
                started_out = true;
            }
            if (mstart > copy_from) {
                if (!ag_buf_append(out, input + copy_from, mstart - copy_from)) {
                    ok = false;
                    break;
                }
            }
            if (!append_pcre2_repl(eng, input, ov, rc, out)) {
                ok = false;
                break;
            }

            count++;
            copy_from = mend;
            if (max_r > 0 && count >= max_r) {
                break;
            }
            pos = (mend > mstart) ? mend : (mend + 1);
        }
        goto finalize;
    }

    // Fast path 2: Mandatory interior literal prefilter on line-safe regexes
    // SIMD skips non-matching lines at memory bandwidth; PCRE2 JIT only runs on candidate lines!
    if (eng->prefilter_len > 0 && !eng->can_match_newline && !eng->has_subject_anchor &&
        ((eng->flags & CSD_FLAG_MULTILINE) != 0 ||
         (!eng->has_bol_anchor && !eng->has_eol_anchor))) {
        size_t floor_off = 0;
        while (pos < input_len) {
            const char *hit = prefilter_find(eng, input + pos, input_len - pos);
            if (hit == nullptr) {
                break;
            }
            size_t hit_off = (size_t)(hit - input);
            size_t line_start = find_prev_nl(input, floor_off, hit_off);
            size_t after_lit = hit_off + eng->prefilter_len;
            const char *nl = ag_simd_memchr(input + after_lit, '\n', input_len - after_lit);
            size_t line_end = nl != nullptr ? (size_t)(nl - input) : input_len;
            size_t line_len = line_end - line_start;
            PCRE2_SPTR lsubj = (PCRE2_SPTR)(input + line_start);

            size_t lpos = 0;
            bool lprev_nonempty = false;
            while (lpos <= line_len) {
                uint32_t mopts = lprev_nonempty ? PCRE2_NOTEMPTY_ATSTART : 0u;
                int rc = exec_pcre2(eng, code, lsubj, line_len, lpos, mopts, md);
                if (rc == PCRE2_ERROR_NOMATCH || AG_UNLIKELY(rc < 0)) {
                    break;
                }
                const PCRE2_SIZE *ov = P2_GET_OVECTOR(md);
                size_t mstart = line_start + ov[0];
                size_t mend = line_start + ov[1];

                if (!started_out) {
                    out->len = 0;
                    if (!ag_buf_reserve(out, input_len + 64)) {
                        ok = false;
                        break;
                    }
                    started_out = true;
                }
                if (mstart > copy_from) {
                    if (!ag_buf_append(out, input + copy_from, mstart - copy_from)) {
                        ok = false;
                        break;
                    }
                }
                if (!append_pcre2_repl(eng, input + line_start, ov, rc, out)) {
                    ok = false;
                    break;
                }
                count++;
                copy_from = mend;
                if (max_r > 0 && count >= max_r) {
                    goto finalize;
                }
                if (ov[1] > ov[0]) {
                    lpos = ov[1];
                    lprev_nonempty = true;
                } else {
                    lprev_nonempty = false;
                    if (ov[1] >= line_len) {
                        break;
                    }
                    lpos = ov[1] + 1;
                    if (eng->pcre2_utf) {
                        while (lpos < line_len &&
                               (((unsigned char)input[line_start + lpos] & 0xC0u) == 0x80u)) {
                            lpos++;
                        }
                    }
                }
            }
            if (!ok) {
                break;
            }
            pos = line_end < input_len ? line_end + 1 : input_len;
            floor_off = pos;
        }
        goto finalize;
    }

    // Upfront whole-buffer prefilter check for multiline/anchored patterns
    if (eng->prefilter_len > 0 && prefilter_find(eng, input, input_len) == nullptr) {
        goto finalize;
    }

    bool prev_nonempty = false;
    for (;;) {
        uint32_t mopts = prev_nonempty ? PCRE2_NOTEMPTY_ATSTART : 0u;
        int rc = exec_pcre2(eng, code, subj, input_len, pos, mopts, md);

        if (rc == PCRE2_ERROR_NOMATCH) {
            break;
        }
        if (AG_UNLIKELY(rc < 0)) {
            // Treat bad UTF offset or match limit gracefully by stopping
            break;
        }

        const PCRE2_SIZE *ov = P2_GET_OVECTOR(md);
        size_t mstart = ov[0];
        size_t mend = ov[1];

        if (!started_out) {
            out->len = 0;
            if (!ag_buf_reserve(out, input_len + 64)) {
                ok = false;
                break;
            }
            started_out = true;
        }

        if (mstart > copy_from) {
            if (!ag_buf_append(out, input + copy_from, mstart - copy_from)) {
                ok = false;
                break;
            }
        }
        if (!append_pcre2_repl(eng, input, ov, rc, out)) {
            ok = false;
            break;
        }

        count++;
        copy_from = mend;
        if (max_r > 0 && count >= max_r) {
            break;
        }

        if (mend > mstart) {
            pos = mend;
            prev_nonempty = true;
        } else {
            prev_nonempty = false;
            // Zero-length match: advance by one character so we never loop infinitely
            if (mend >= input_len) {
                break;
            }
            pos = mend + 1;
            if (eng->pcre2_utf) {
                while (pos < input_len && (((unsigned char)input[pos] & 0xC0u) == 0x80u)) {
                    pos++;
                }
            }
        }
        if (pos > input_len) {
            break;
        }
    }

finalize:
    if (ok && started_out) {
        if (copy_from < input_len) {
            if (!ag_buf_append(out, input + copy_from, input_len - copy_from)) {
                ok = false;
            }
        }
        if (ok && out->data == nullptr) {
            if (!ag_buf_reserve(out, 1)) {
                ok = false;
            } else {
                out->data[0] = '\0';
            }
        }
    }

    if (owned_md) {
        P2_MATCH_DATA_FREE(md);
    }
    if (ok) {
        *out_replacements = count;
    }
    return ok;
}
#endif // AGENTIC_HAVE_PCRE2

static bool append_posix_repl(const csd_engine_t *eng, const char *base, const regmatch_t *pmatch,
                              size_t nmatch, ag_buf_t *out) {
    if (eng->repl_is_plain) {
        return eng->repl_lit_len == 0 || ag_buf_append(out, eng->repl_lit_buf, eng->repl_lit_len);
    }
    for (size_t i = 0; i < eng->repl_seg_count; ++i) {
        const csd_repl_seg_t *seg = &eng->repl_segs[i];
        if (seg->kind == CSD_SEG_LIT) {
            if (!ag_buf_append(out, eng->repl_lit_buf + seg->off, seg->len)) {
                return false;
            }
        } else if (seg->grp < nmatch) {
            regoff_t s = pmatch[seg->grp].rm_so;
            regoff_t e = pmatch[seg->grp].rm_eo;
            if (s >= 0 && e >= s) {
                if (e > s && !ag_buf_append(out, base + s, (size_t)(e - s))) {
                    return false;
                }
            }
        }
    }
    return true;
}

static bool replace_posix(const csd_engine_t *eng, const char *input, size_t input_len,
                          size_t max_r, ag_buf_t *out, size_t *out_replacements) {
    if (eng->prefilter_len > 0 && prefilter_find(eng, input, input_len) == nullptr) {
        *out_replacements = 0;
        return true;
    }

    const regex_t *re = (const regex_t *)eng->posix_re;

    // Never read input[input_len] (input may be an exact-size mmap/heap buffer without NUL).
    // Use REG_STARTEND when available; otherwise copy into a NUL-terminated buffer.
    static const char k_empty[1] = {0};
    char *owned_copy = nullptr;
    const char *src = (input != nullptr && input_len > 0) ? input : k_empty;
#ifndef REG_STARTEND
    char stack_copy[1024];
    if (input != nullptr && input_len > 0) {
        if (input_len < sizeof(stack_copy)) {
            memcpy(stack_copy, input, input_len);
            stack_copy[input_len] = '\0';
            src = stack_copy;
        } else {
            owned_copy = (char *)malloc(input_len + 1);
            if (owned_copy == nullptr) {
                return false;
            }
            memcpy(owned_copy, input, input_len);
            owned_copy[input_len] = '\0';
            src = owned_copy;
        }
    }
#endif

    constexpr size_t MAX_POSIX_GROUPS = 100;
    regmatch_t pmatch[MAX_POSIX_GROUPS];
    size_t nmatch = eng->capture_count + 1;
    if (nmatch > MAX_POSIX_GROUPS) {
        nmatch = MAX_POSIX_GROUPS;
    }

    size_t pos = 0;
    size_t copy_from = 0;
    size_t count = 0;
    bool started_out = false;
    bool prev_nonempty = false;
    bool ok = true;

    for (;;) {
        int eflags = 0;
        if (pos > 0 && src[pos - 1] != '\n') {
            eflags |= REG_NOTBOL;
        }
#ifdef REG_STARTEND
        pmatch[0].rm_so = (regoff_t)pos;
        pmatch[0].rm_eo = (regoff_t)input_len;
        eflags |= REG_STARTEND;
        int rc = regexec(re, src, nmatch, pmatch, eflags);
#else
        int rc = regexec(re, src + pos, nmatch, pmatch, eflags);
#endif
        if (rc != 0) {
            break;
        }
#ifdef REG_STARTEND
        size_t mstart = (size_t)pmatch[0].rm_so;
        size_t mend = (size_t)pmatch[0].rm_eo;
        const char *repl_base = src;
#else
        size_t mstart = pos + (size_t)pmatch[0].rm_so;
        size_t mend = pos + (size_t)pmatch[0].rm_eo;
        const char *repl_base = src + pos;
#endif
        if (mstart > input_len || mend > input_len || mend < mstart) {
            break;
        }
        if (mstart == mend && mstart == pos && prev_nonempty) {
            prev_nonempty = false;
            if (pos >= input_len) {
                break;
            }
            pos++;
            continue;
        }

        if (!started_out) {
            out->len = 0;
            if (!ag_buf_reserve(out, input_len + 64)) {
                ok = false;
                break;
            }
            started_out = true;
        }

        if (mstart > copy_from) {
            if (!ag_buf_append(out, src + copy_from, mstart - copy_from)) {
                ok = false;
                break;
            }
        }
        if (!append_posix_repl(eng, repl_base, pmatch, nmatch, out)) {
            ok = false;
            break;
        }

        count++;
        copy_from = mend;
        if (max_r > 0 && count >= max_r) {
            break;
        }

        if (mend > mstart) {
            pos = mend;
            prev_nonempty = true;
        } else {
            prev_nonempty = false;
            if (mend >= input_len) {
                break;
            }
            pos = mend + 1;
        }
        if (pos > input_len) {
            break;
        }
    }

    if (ok && started_out) {
        if (copy_from < input_len) {
            if (!ag_buf_append(out, src + copy_from, input_len - copy_from)) {
                ok = false;
            }
        }
        if (ok && out->data == nullptr) {
            if (!ag_buf_reserve(out, 1)) {
                ok = false;
            } else {
                out->data[0] = '\0';
            }
        }
    }

    free(owned_copy);
    if (ok) {
        *out_replacements = count;
    }
    return ok;
}

bool csd_engine_replace_limit(const csd_engine_t *eng, csd_worker_ctx_t *wctx, const char *input,
                              size_t input_len, size_t max_repl, ag_buf_t *out,
                              size_t *out_replacements) {
    *out_replacements = 0;
    switch (eng->mode) {
    case CSD_MODE_LITERAL_CS:
    case CSD_MODE_LITERAL_CI:
    case CSD_MODE_LITERAL_WORD:
        return replace_literal(eng, input, input_len, max_repl, out, out_replacements);
    case CSD_MODE_PCRE2:
#if defined(AGENTIC_HAVE_PCRE2) && AGENTIC_HAVE_PCRE2
        return replace_pcre2(eng, wctx, input, input_len, max_repl, out, out_replacements);
#else
        return false;
#endif
    case CSD_MODE_POSIX:
        (void)wctx;
        return replace_posix(eng, input, input_len, max_repl, out, out_replacements);
    }
    return false;
}

bool csd_engine_replace(const csd_engine_t *eng, csd_worker_ctx_t *wctx, const char *input,
                        size_t input_len, ag_buf_t *out, size_t *out_replacements) {
    return csd_engine_replace_limit(eng, wctx, input, input_len, eng->max_replacements, out,
                                    out_replacements);
}

// ============================================================================
// Streaming 256 KiB Chunked Replacement (O(1) RSS for Stdin, Pipes & Large Files)
// ============================================================================

constexpr size_t CSD_STREAM_CHUNK = 256u * 1024u;

static int open_atomic_tmp(const char *path, mode_t mode, char **tmpl_out, char *err_buf,
                           size_t err_cap) {
    const char *slash = strrchr(path, '/');
    size_t dir_len = slash != nullptr ? (size_t)(slash - path + 1) : 0;
    static const char suffix[] = ".csd.XXXXXX";
    size_t tmpl_len = dir_len + sizeof(suffix);

    char *tmpl = (char *)malloc(tmpl_len);
    if (tmpl == nullptr) {
        set_err(err_buf, err_cap, "out of memory");
        return -1;
    }
    if (dir_len > 0) {
        memcpy(tmpl, path, dir_len);
    }
    memcpy(tmpl + dir_len, suffix, sizeof(suffix));

    int fd = mkstemp(tmpl);
    if (fd < 0) {
        if (err_buf != nullptr && err_cap > 0) {
            (void)snprintf(err_buf, err_cap, "mkstemp failed for %s: %s", path, strerror(errno));
        }
        free(tmpl);
        return -1;
    }
    if (fchmod(fd, mode & (mode_t)07777) != 0) {
        int saved = errno;
        close(fd);
        unlink(tmpl);
        free(tmpl);
        if (err_buf != nullptr && err_cap > 0) {
            (void)snprintf(err_buf, err_cap, "fchmod failed for %s: %s", path, strerror(saved));
        }
        return -1;
    }
    *tmpl_out = tmpl;
    return fd;
}

static bool probe_fd_is_binary(int fd, bool *out_is_bin, char *err_buf, size_t err_cap) {
    char probe[8192];
    size_t got = 0;
    while (got < sizeof(probe)) {
        ssize_t n = pread(fd, probe + got, sizeof(probe) - got, (off_t)got);
        if (n < 0) {
            if (errno == EINTR) continue;
            if (err_buf != nullptr && err_cap > 0) {
                (void)snprintf(err_buf, err_cap, "read failed: %s", strerror(errno));
            }
            return false;
        }
        if (n == 0) {
            break;
        }
        got += (size_t)n;
    }
    *out_is_bin = csd_is_binary(probe, got);
    return true;
}

typedef enum {
    SW_FD = 0,
    SW_LAZY_TMP,
    SW_COUNT_ONLY,
} sw_kind_t;

typedef struct {
    sw_kind_t kind;
    int fd;
    int src_fd;
    const char *target_path;
    mode_t target_mode;
    char *tmp_path;
    char *buf;
    size_t len;
    size_t cap;
    bool activated;
    bool err;
} stream_writer_t;

static bool sw_init_fd(stream_writer_t *sw, int fd) {
    memset(sw, 0, sizeof(*sw));
    sw->kind = SW_FD;
    sw->fd = fd;
    sw->src_fd = -1;
    sw->buf = (char *)malloc(CSD_STREAM_CHUNK);
    sw->cap = sw->buf != nullptr ? CSD_STREAM_CHUNK : 0;
    sw->activated = true;
    return sw->buf != nullptr;
}

static void sw_init_lazy_tmp(stream_writer_t *sw, int src_fd, const char *target_path,
                             mode_t target_mode) {
    memset(sw, 0, sizeof(*sw));
    sw->kind = SW_LAZY_TMP;
    sw->fd = -1;
    sw->src_fd = src_fd;
    sw->target_path = target_path;
    sw->target_mode = target_mode;
    sw->activated = false;
}

static void sw_init_count_only(stream_writer_t *sw) {
    memset(sw, 0, sizeof(*sw));
    sw->kind = SW_COUNT_ONLY;
    sw->fd = -1;
    sw->src_fd = -1;
    sw->activated = false;
}

static bool sw_activate_lazy_tmp(stream_writer_t *sw, size_t prefix_len, bool alloc_buf,
                                 char *err_buf, size_t err_cap) {
    if (sw->activated) {
        return true;
    }
    int tfd = open_atomic_tmp(sw->target_path, sw->target_mode, &sw->tmp_path, err_buf, err_cap);
    if (tfd < 0) {
        sw->err = true;
        return false;
    }
    sw->fd = tfd;
    sw->activated = true;

    if ((alloc_buf || prefix_len > 0) && sw->buf == nullptr) {
        sw->buf = (char *)malloc(CSD_STREAM_CHUNK);
        if (sw->buf == nullptr) {
            set_err(err_buf, err_cap, "out of memory");
            sw->err = true;
            return false;
        }
        sw->cap = CSD_STREAM_CHUNK;
    }

    size_t off = 0;
    while (off < prefix_len) {
        size_t want = prefix_len - off;
        if (want > sw->cap) {
            want = sw->cap;
        }
        ssize_t n = pread(sw->src_fd, sw->buf, want, (off_t)off);
        if (n < 0) {
            if (errno == EINTR) continue;
            if (err_buf != nullptr && err_cap > 0) {
                (void)snprintf(err_buf, err_cap, "read failed for %s: %s", sw->target_path,
                               strerror(errno));
            }
            sw->err = true;
            return false;
        }
        if (n == 0) {
            break;
        }
        if (!ag_write_all_fd(sw->fd, sw->buf, (size_t)n)) {
            if (err_buf != nullptr && err_cap > 0) {
                (void)snprintf(err_buf, err_cap, "write failed for %s: %s", sw->target_path,
                               strerror(errno));
            }
            sw->err = true;
            return false;
        }
        off += (size_t)n;
    }

    if (!alloc_buf && sw->buf != nullptr) {
        free(sw->buf);
        sw->buf = nullptr;
        sw->cap = 0;
    }
    return true;
}

static bool sw_flush(stream_writer_t *sw) {
    if (!sw->activated || sw->len == 0) {
        return true;
    }
    if (!ag_write_all_fd(sw->fd, sw->buf, sw->len)) {
        sw->err = true;
        return false;
    }
    sw->len = 0;
    return true;
}

static bool sw_write(stream_writer_t *sw, const char *data, size_t len) {
    if (!sw->activated || len == 0) {
        return true;
    }
    if (sw->cap == 0 || (sw->len == 0 && len >= sw->cap)) {
        if (!ag_write_all_fd(sw->fd, data, len)) {
            sw->err = true;
            return false;
        }
        return true;
    }
    if (sw->len + len > sw->cap) {
        if (!sw_flush(sw)) {
            return false;
        }
        if (len >= sw->cap) {
            if (!ag_write_all_fd(sw->fd, data, len)) {
                sw->err = true;
                return false;
            }
            return true;
        }
    }
    memcpy(sw->buf + sw->len, data, len);
    sw->len += len;
    return true;
}

static bool sw_write_chunk(stream_writer_t *sw, const char *data, size_t len) {
    if (!sw->activated || len == 0) {
        return true;
    }
    if (len >= 65536u) {
        if (!sw_flush(sw) || !ag_write_all_fd(sw->fd, data, len)) {
            sw->err = true;
            return false;
        }
        return true;
    }
    return sw_write(sw, data, len);
}

static bool sw_finish(stream_writer_t *sw, bool ok, char *err_buf, size_t err_cap) {
    if (ok && sw->activated && !sw_flush(sw)) {
        ok = false;
        if (err_buf != nullptr && err_cap > 0 && err_buf[0] == '\0') {
            (void)snprintf(err_buf, err_cap, "write failed: %s", strerror(errno));
        }
    }
    if (sw->kind == SW_LAZY_TMP && sw->fd >= 0) {
        if (ok) {
            if (close(sw->fd) != 0) {
                int saved = errno;
                unlink(sw->tmp_path);
                if (err_buf != nullptr && err_cap > 0) {
                    (void)snprintf(err_buf, err_cap, "close failed for %s: %s", sw->target_path,
                                   strerror(saved));
                }
                ok = false;
            } else if (rename(sw->tmp_path, sw->target_path) != 0) {
                int saved = errno;
                unlink(sw->tmp_path);
                if (err_buf != nullptr && err_cap > 0) {
                    (void)snprintf(err_buf, err_cap, "rename failed for %s: %s", sw->target_path,
                                   strerror(saved));
                }
                ok = false;
            }
        } else {
            close(sw->fd);
            unlink(sw->tmp_path);
        }
        sw->fd = -1;
    }
    free(sw->tmp_path);
    sw->tmp_path = nullptr;
    free(sw->buf);
    sw->buf = nullptr;
    sw->len = 0;
    sw->cap = 0;
    return ok;
}

static void shrink_in_buf(ag_buf_t *b) {
    if (b->cap <= CSD_STREAM_CHUNK || b->len >= CSD_STREAM_CHUNK / 2u) {
        return;
    }
    char *nb = (char *)malloc(CSD_STREAM_CHUNK);
    if (nb == nullptr) {
        return;
    }
    if (b->len > 0) {
        memcpy(nb, b->data, b->len);
    }
    nb[b->len] = '\0';
    free(b->data);
    b->data = nb;
    b->cap = CSD_STREAM_CHUNK;
}

static bool stream_passthrough_rest(int in_fd, stream_writer_t *sw, char *buf, size_t buf_cap,
                                    char *err_buf, size_t err_cap) {
    if (!sw->activated) {
        return true;
    }
    for (;;) {
        ssize_t n = read(in_fd, buf, buf_cap);
        if (n < 0) {
            if (errno == EINTR) continue;
            if (err_buf != nullptr && err_cap > 0) {
                (void)snprintf(err_buf, err_cap, "read failed: %s", strerror(errno));
            }
            return false;
        }
        if (n == 0) {
            return true;
        }
        if (!sw_write(sw, buf, (size_t)n)) {
            if (err_buf != nullptr && err_cap > 0) {
                (void)snprintf(err_buf, err_cap, "write failed: %s", strerror(errno));
            }
            return false;
        }
    }
}

static bool stream_literal_sink(const csd_engine_t *eng, int in_fd, stream_writer_t *sw,
                                size_t *out_replacements, char *err_buf, size_t err_cap) {
    size_t nlen = eng->lit_find_len;
    const char *needle = eng->lit_find;
    const char *repl = eng->repl_lit_buf;
    size_t rlen = eng->repl_lit_len;
    size_t max_r = eng->max_replacements;
    bool ci = (eng->flags & CSD_FLAG_ICASE) != 0;
    bool word = (eng->mode == CSD_MODE_LITERAL_WORD);

    size_t overlap = word ? (nlen + 1) : (nlen - 1);
    size_t buf_cap = CSD_STREAM_CHUNK + overlap + 16;
    char *buf = (char *)malloc(buf_cap);
    if (buf == nullptr) {
        set_err(err_buf, err_cap, "out of memory");
        return false;
    }

    // Ultra-fast in-place streaming path when rlen == nlen (zero output buffer copy!)
    if (!word && !ci && max_r == 0 && rlen == nlen) {
        size_t carry = 0;
        size_t count = 0;
        size_t file_off = 0;
        bool ok = true;
        for (;;) {
            ssize_t n = read(in_fd, buf + carry, buf_cap - carry);
            if (n < 0) {
                if (errno == EINTR) continue;
                if (err_buf != nullptr && err_cap > 0) {
                    (void)snprintf(err_buf, err_cap, "read failed: %s", strerror(errno));
                }
                ok = false;
                break;
            }
            bool is_eof = (n == 0);
            size_t total = carry + (size_t)n;
            if (!is_eof && total <= overlap) {
                carry = total;
                continue;
            }
            size_t safe_end = is_eof ? total : (total - overlap);
            size_t pos = 0;
            while (pos < safe_end) {
                const char *hit = ag_simd_find_lit(buf + pos, total - pos, needle, nlen);
                if (hit == nullptr) {
                    pos = safe_end;
                    break;
                }
                size_t moff = (size_t)(hit - buf);
                if (moff >= safe_end) {
                    pos = safe_end;
                    break;
                }
                if (sw->kind == SW_LAZY_TMP && !sw->activated) {
                    if (!sw_activate_lazy_tmp(sw, file_off, false, err_buf, err_cap)) {
                        ok = false;
                        break;
                    }
                }
                if (sw->activated) {
                    memcpy(buf + moff, repl, rlen);
                }
                count++;
                pos = moff + nlen;
            }
            if (!ok) {
                break;
            }
            if (sw->activated && pos > 0 && !ag_write_all_fd(sw->fd, buf, pos)) {
                if (err_buf != nullptr && err_cap > 0) {
                    (void)snprintf(err_buf, err_cap, "write failed: %s", strerror(errno));
                }
                ok = false;
                break;
            }
            if (is_eof) {
                break;
            }
            carry = total - pos;
            if (carry > 0) {
                memmove(buf, buf + pos, carry);
            }
            file_off += pos;
        }
        free(buf);
        if (ok) {
            *out_replacements = count;
        }
        return ok;
    }

    size_t carry = 0;
    size_t count = 0;
    size_t file_off = 0;
    bool have_prev_byte = false;
    unsigned char prev_byte = 0;
    bool ok = true;

    for (;;) {
        ssize_t n = read(in_fd, buf + carry, buf_cap - carry);
        if (n < 0) {
            if (errno == EINTR) continue;
            if (err_buf != nullptr && err_cap > 0) {
                (void)snprintf(err_buf, err_cap, "read failed: %s", strerror(errno));
            }
            ok = false;
            break;
        }
        bool is_eof = (n == 0);
        size_t total = carry + (size_t)n;

        if (!is_eof && total <= overlap) {
            carry = total;
            continue;
        }

        size_t pos = 0;
        size_t safe_end = is_eof ? total : (total - overlap);

        while (pos < safe_end) {
            if (pos + nlen > total) {
                if (sw->activated && !sw_write(sw, buf + pos, safe_end - pos)) {
                    ok = false;
                    break;
                }
                pos = safe_end;
                break;
            }
            const char *hit =
                ci ? find_lit_ci(buf + pos, total - pos, eng->lit_find_lower, nlen)
                   : ag_simd_find_lit(buf + pos, total - pos, needle, nlen);
            if (hit == nullptr) {
                if (sw->activated && !sw_write(sw, buf + pos, safe_end - pos)) {
                    ok = false;
                    break;
                }
                pos = safe_end;
                break;
            }
            size_t moff = (size_t)(hit - buf);
            if (moff >= safe_end) {
                if (sw->activated && !sw_write(sw, buf + pos, safe_end - pos)) {
                    ok = false;
                    break;
                }
                pos = safe_end;
                break;
            }

            if (word) {
                bool start_is_word = is_word_byte((unsigned char)buf[moff]);
                bool end_is_word = is_word_byte((unsigned char)buf[moff + nlen - 1]);
                bool left_ok;
                if (moff > 0) {
                    left_ok = (is_word_byte((unsigned char)buf[moff - 1]) != start_is_word);
                } else if (have_prev_byte) {
                    left_ok = (is_word_byte(prev_byte) != start_is_word);
                } else {
                    left_ok = start_is_word;
                }
                bool right_ok;
                if (moff + nlen < total) {
                    right_ok = (is_word_byte((unsigned char)buf[moff + nlen]) != end_is_word);
                } else {
                    right_ok = end_is_word; // only possible when is_eof
                }
                if (!left_ok || !right_ok) {
                    size_t adv = moff + 1;
                    if (sw->activated && !sw_write(sw, buf + pos, adv - pos)) {
                        ok = false;
                        break;
                    }
                    pos = adv;
                    continue;
                }
            }

            if (sw->kind == SW_LAZY_TMP && !sw->activated) {
                if (!sw_activate_lazy_tmp(sw, file_off + moff, true, err_buf, err_cap)) {
                    ok = false;
                    break;
                }
            } else if (sw->activated && moff > pos && !sw_write(sw, buf + pos, moff - pos)) {
                ok = false;
                break;
            }
            if (sw->activated && rlen > 0 && !sw_write(sw, repl, rlen)) {
                ok = false;
                break;
            }
            count++;
            pos = moff + nlen;
            if (max_r > 0 && count >= max_r) {
                if (sw->activated) {
                    if (pos < total && !sw_write(sw, buf + pos, total - pos)) {
                        ok = false;
                        break;
                    }
                    if (!is_eof &&
                        !stream_passthrough_rest(in_fd, sw, buf, buf_cap, err_buf, err_cap)) {
                        ok = false;
                    }
                }
                goto done;
            }
        }

        if (!ok) {
            if (sw->err && err_buf != nullptr && err_cap > 0 && err_buf[0] == '\0') {
                (void)snprintf(err_buf, err_cap, "write failed: %s", strerror(errno));
            }
            break;
        }
        if (is_eof) {
            break;
        }
        if (pos > 0) {
            have_prev_byte = true;
            prev_byte = (unsigned char)buf[pos - 1];
        }
        carry = total - pos;
        if (carry > 0) {
            memmove(buf, buf + pos, carry);
        }
        file_off += pos;
    }

done:
    free(buf);
    if (ok) {
        *out_replacements = count;
    }
    return ok;
}

static bool stream_regex_lines_sink(const csd_engine_t *eng, int in_fd, stream_writer_t *sw,
                                    size_t *out_replacements, char *err_buf, size_t err_cap) {
    ag_buf_t in_buf;
    ag_buf_t out_buf;
    ag_buf_init(&in_buf);
    ag_buf_init(&out_buf);
    csd_worker_ctx_t wctx;
    csd_worker_ctx_init(&wctx, eng);

    if (!ag_buf_reserve(&in_buf, CSD_STREAM_CHUNK - 1u)) {
        ag_buf_destroy(&in_buf);
        ag_buf_destroy(&out_buf);
        csd_worker_ctx_destroy(&wctx);
        set_err(err_buf, err_cap, "out of memory");
        return false;
    }

    size_t max_r = eng->max_replacements;
    size_t total_count = 0;
    size_t file_off = 0;
    bool ok = true;

    for (;;) {
        if (in_buf.cap - in_buf.len < 65536u) {
            if (!ag_buf_reserve(&in_buf, CSD_STREAM_CHUNK)) {
                set_err(err_buf, err_cap, "out of memory");
                ok = false;
                break;
            }
        }
        size_t to_read = in_buf.cap - in_buf.len - 1u;
        if (to_read > CSD_STREAM_CHUNK) {
            to_read = CSD_STREAM_CHUNK;
        }
        ssize_t n = read(in_fd, in_buf.data + in_buf.len, to_read);
        if (n < 0) {
            if (errno == EINTR) continue;
            if (err_buf != nullptr && err_cap > 0) {
                (void)snprintf(err_buf, err_cap, "read failed: %s", strerror(errno));
            }
            ok = false;
            break;
        }
        bool is_eof = (n == 0);
        in_buf.len += (size_t)n;
        in_buf.data[in_buf.len] = '\0';

        size_t cut = in_buf.len;
        if (!is_eof) {
            while (cut > 0 && in_buf.data[cut - 1] != '\n') {
                cut--;
            }
        }
        if (cut > 0) {
            bool strip_tail_nl = (!is_eof && in_buf.data[cut - 1] == '\n');
            size_t proc_len = strip_tail_nl ? (cut - 1) : cut;
            size_t rem_budget = (max_r > 0) ? (max_r - total_count) : 0;
            size_t chunk_count = 0;
            if (!csd_engine_replace_limit(eng, &wctx, in_buf.data, proc_len, rem_budget, &out_buf,
                                          &chunk_count)) {
                set_err(err_buf, err_cap, "out of memory");
                ok = false;
                break;
            }

            if (sw->kind == SW_LAZY_TMP && !sw->activated && chunk_count > 0) {
                if (!sw_activate_lazy_tmp(sw, file_off, true, err_buf, err_cap)) {
                    ok = false;
                    break;
                }
            }

            if (sw->activated) {
                const char *src = chunk_count > 0 ? out_buf.data : in_buf.data;
                size_t slen = chunk_count > 0 ? out_buf.len : proc_len;
                if (strip_tail_nl && chunk_count > 0) {
                    if (!ag_buf_append_ch(&out_buf, '\n')) {
                        set_err(err_buf, err_cap, "out of memory");
                        ok = false;
                        break;
                    }
                    src = out_buf.data;
                    slen = out_buf.len;
                } else if (strip_tail_nl) {
                    // chunk_count == 0: original in_buf already has '\n' at in_buf.data[cut - 1]
                    slen = cut;
                }
                if (slen > 0 && !sw_write_chunk(sw, src, slen)) {
                    if (err_buf != nullptr && err_cap > 0 && err_buf[0] == '\0') {
                        (void)snprintf(err_buf, err_cap, "write failed: %s", strerror(errno));
                    }
                    ok = false;
                    break;
                }
            }
            total_count += chunk_count;
            file_off += cut;

            size_t rem = in_buf.len - cut;
            if (rem > 0) {
                memmove(in_buf.data, in_buf.data + cut, rem);
            }
            in_buf.len = rem;
            in_buf.data[rem] = '\0';

            // Release oversized buffers after flushing a giant (> 256 KiB) single line
            shrink_in_buf(&in_buf);
            if (out_buf.cap > CSD_STREAM_CHUNK * 2u) {
                ag_buf_destroy(&out_buf);
            }

            if (max_r > 0 && total_count >= max_r) {
                if (sw->activated) {
                    if (in_buf.len > 0 && !sw_write(sw, in_buf.data, in_buf.len)) {
                        if (err_buf != nullptr && err_cap > 0 && err_buf[0] == '\0') {
                            (void)snprintf(err_buf, err_cap, "write failed: %s", strerror(errno));
                        }
                        ok = false;
                        break;
                    }
                    size_t pt_cap = in_buf.cap > 1 ? in_buf.cap - 1 : 65536u;
                    if (pt_cap > CSD_STREAM_CHUNK) {
                        pt_cap = CSD_STREAM_CHUNK;
                    }
                    if (!is_eof &&
                        !stream_passthrough_rest(in_fd, sw, in_buf.data, pt_cap, err_buf, err_cap)) {
                        ok = false;
                    }
                }
                break;
            }
        }
        if (is_eof) {
            break;
        }
    }

    csd_worker_ctx_destroy(&wctx);
    ag_buf_destroy(&in_buf);
    ag_buf_destroy(&out_buf);
    if (ok) {
        *out_replacements = total_count;
    }
    return ok;
}

static bool stream_dispatch_sink(const csd_engine_t *eng, int in_fd, stream_writer_t *sw,
                                 size_t *out_replacements, char *err_buf, size_t err_cap) {
    if (eng->mode == CSD_MODE_LITERAL_CS || eng->mode == CSD_MODE_LITERAL_CI ||
        eng->mode == CSD_MODE_LITERAL_WORD) {
        return stream_literal_sink(eng, in_fd, sw, out_replacements, err_buf, err_cap);
    }
    return stream_regex_lines_sink(eng, in_fd, sw, out_replacements, err_buf, err_cap);
}

static bool stream_file_fd(const csd_engine_t *eng, int in_fd, csd_fast_mode_t mode,
                           const char *path, mode_t file_mode, int out_fd,
                           size_t *out_replacements, char *err_buf, size_t err_cap) {
    stream_writer_t sw;
    if (mode == CSD_FAST_STDOUT) {
        if (!sw_init_fd(&sw, out_fd)) {
            set_err(err_buf, err_cap, "out of memory");
            return false;
        }
    } else if (mode == CSD_FAST_IN_PLACE) {
        sw_init_lazy_tmp(&sw, in_fd, path, file_mode);
    } else {
        sw_init_count_only(&sw);
    }

    size_t count = 0;
    bool ok = stream_dispatch_sink(eng, in_fd, &sw, &count, err_buf, err_cap);
    ok = sw_finish(&sw, ok, err_buf, err_cap);
    if (ok) {
        *out_replacements = count;
    }
    return ok;
}

bool csd_engine_stream_fd(const csd_engine_t *eng, int in_fd, int out_fd,
                          size_t *out_replacements, char *err_buf, size_t err_cap) {
    *out_replacements = 0;

    if (eng->can_stream_lines) {
        return stream_file_fd(eng, in_fd, CSD_FAST_STDOUT, nullptr, 0, out_fd, out_replacements,
                              err_buf, err_cap);
    }

    // Whole-buffer fallback (multiline/dotall regex, empty needle, or --across)
    ag_buf_t in_buf;
    ag_buf_t out_buf;
    ag_buf_init(&in_buf);
    ag_buf_init(&out_buf);
    if (!ag_read_all_fd(in_fd, &in_buf)) {
        if (err_buf != nullptr && err_cap > 0) {
            (void)snprintf(err_buf, err_cap, "read failed: %s", strerror(errno));
        }
        ag_buf_destroy(&in_buf);
        return false;
    }

    size_t count = 0;
    bool ok = csd_engine_replace(eng, nullptr, in_buf.data, in_buf.len, &out_buf, &count);
    if (!ok) {
        set_err(err_buf, err_cap, "replacement failed (out of memory)");
    } else {
        const char *src = count > 0 ? out_buf.data : in_buf.data;
        size_t slen = count > 0 ? out_buf.len : in_buf.len;
        if (slen > 0 && !ag_write_all_fd(out_fd, src, slen)) {
            if (err_buf != nullptr && err_cap > 0) {
                (void)snprintf(err_buf, err_cap, "write failed: %s", strerror(errno));
            }
            ok = false;
        }
    }
    ag_buf_destroy(&in_buf);
    ag_buf_destroy(&out_buf);
    if (ok) {
        *out_replacements = count;
    }
    return ok;
}

// ============================================================================
// Atomic File Write, Mmap In-Place, & Parallel Chunked Single-File Engine
// ============================================================================

bool csd_atomic_write_file(const char *path, const char *data, size_t len, mode_t mode,
                           char *err_buf, size_t err_cap) {
    char *tmpl = nullptr;
    int fd = open_atomic_tmp(path, mode, &tmpl, err_buf, err_cap);
    if (fd < 0) {
        return false;
    }

    if (len > 0 && !ag_write_all_fd(fd, data, len)) {
        int saved = errno;
        close(fd);
        unlink(tmpl);
        free(tmpl);
        if (err_buf != nullptr && err_cap > 0) {
            (void)snprintf(err_buf, err_cap, "write failed for %s: %s", path, strerror(saved));
        }
        return false;
    }

    if (close(fd) != 0) {
        int saved = errno;
        unlink(tmpl);
        free(tmpl);
        if (err_buf != nullptr && err_cap > 0) {
            (void)snprintf(err_buf, err_cap, "close failed for %s: %s", path, strerror(saved));
        }
        return false;
    }

    if (rename(tmpl, path) != 0) {
        int saved = errno;
        unlink(tmpl);
        free(tmpl);
        if (err_buf != nullptr && err_cap > 0) {
            (void)snprintf(err_buf, err_cap, "rename failed for %s: %s", path, strerror(saved));
        }
        return false;
    }

    free(tmpl);
    return true;
}

bool csd_process_file_in_place(const csd_engine_t *eng, csd_worker_ctx_t *wctx, const char *path,
                               bool skip_binary, ag_buf_t *in_buf, ag_buf_t *out_buf,
                               size_t *out_replacements, bool *out_skipped_binary, char *err_buf,
                               size_t err_cap) {
    *out_replacements = 0;
    if (out_skipped_binary != nullptr) {
        *out_skipped_binary = false;
    }

    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        if (err_buf != nullptr && err_cap > 0) {
            (void)snprintf(err_buf, err_cap, "open failed for %s: %s", path, strerror(errno));
        }
        return false;
    }

    struct stat st;
    if (fstat(fd, &st) != 0) {
        int saved = errno;
        close(fd);
        if (err_buf != nullptr && err_cap > 0) {
            (void)snprintf(err_buf, err_cap, "fstat failed for %s: %s", path, strerror(saved));
        }
        return false;
    }

    if (S_ISREG(st.st_mode) && (size_t)st.st_size >= CSD_STREAM_CHUNK && eng->can_stream_lines) {
        if (skip_binary) {
            bool is_bin = false;
            if (!probe_fd_is_binary(fd, &is_bin, err_buf, err_cap)) {
                close(fd);
                return false;
            }
            if (is_bin) {
                close(fd);
                if (out_skipped_binary != nullptr) {
                    *out_skipped_binary = true;
                }
                return true;
            }
        }
        bool ok = stream_file_fd(eng, fd, CSD_FAST_IN_PLACE, path, st.st_mode, -1, out_replacements,
                                 err_buf, err_cap);
        close(fd);
        return ok;
    }

    const char *src = nullptr;
    size_t src_len = 0;
    void *mapped = nullptr;
    size_t mapped_len = 0;

    if (S_ISREG(st.st_mode) && st.st_size > 0) {
        mapped = mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (mapped != MAP_FAILED) {
#ifdef MADV_SEQUENTIAL
            (void)madvise(mapped, (size_t)st.st_size, MADV_SEQUENTIAL);
#endif
            src = (const char *)mapped;
            src_len = (size_t)st.st_size;
            mapped_len = (size_t)st.st_size;
            close(fd);
        } else {
            mapped = nullptr;
        }
    }

    if (mapped == nullptr) {
        in_buf->len = 0;
        bool read_ok = ag_read_all_fd(fd, in_buf);
        int read_err = errno;
        close(fd);
        if (!read_ok) {
            if (err_buf != nullptr && err_cap > 0) {
                (void)snprintf(err_buf, err_cap, "read failed for %s: %s", path, strerror(read_err));
            }
            return false;
        }
        src = in_buf->data;
        src_len = in_buf->len;
    }

    if (skip_binary && csd_is_binary(src, src_len)) {
        if (mapped != nullptr) (void)munmap(mapped, mapped_len);
        if (out_skipped_binary != nullptr) {
            *out_skipped_binary = true;
        }
        return true;
    }

    size_t count = 0;
    bool rep_ok = csd_engine_replace(eng, wctx, src, src_len, out_buf, &count);
    if (mapped != nullptr) {
        (void)munmap(mapped, mapped_len);
    }
    if (!rep_ok) {
        set_err(err_buf, err_cap, "replacement failed (out of memory)");
        return false;
    }

    *out_replacements = count;
    if (count == 0) {
        // Zero replacements: do not write so mtime and inode remain completely untouched!
        return true;
    }

    return csd_atomic_write_file(path, out_buf->data, out_buf->len, st.st_mode, err_buf, err_cap);
}

// ============================================================================
// Bounded-Ring Multi-Threaded Parallel Single-File Engine (>= 4 MiB)
// ============================================================================

constexpr size_t CSD_PARALLEL_MIN_SIZE = 4u * 1024u * 1024u;
constexpr size_t CSD_PARALLEL_CHUNK_SIZE = 1024u * 1024u;

typedef struct {
    size_t start;
    size_t end;
} csd_span_t;

typedef struct {
    ag_buf_t out;
    size_t replacements;
    bool passthrough;
    bool ready;
    bool ok;
} csd_ring_slot_t;

typedef struct {
    const csd_engine_t *eng;
    const char *data;
    const csd_span_t *spans;
    size_t num_chunks;
    csd_ring_slot_t *slots;
    size_t ring_size;
    bool count_only;

    pthread_mutex_t mu;
    pthread_cond_t cv_space;
    pthread_cond_t cv_ready;
    size_t next_chunk;
    size_t written_chunk;
    bool abort_flag;
} csd_parallel_ctx_t;

static void *csd_parallel_worker(void *arg) {
#if defined(__APPLE__)
    (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif
    csd_parallel_ctx_t *ctx = (csd_parallel_ctx_t *)arg;
    csd_worker_ctx_t wctx;
    csd_worker_ctx_init(&wctx, ctx->eng);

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

        csd_ring_slot_t *slot = &ctx->slots[cid % ctx->ring_size];
        csd_span_t sp = ctx->spans[cid];
        size_t chunk_len = sp.end - sp.start;
        bool strip_tail_nl =
            (cid + 1 < ctx->num_chunks && chunk_len > 0 && ctx->data[sp.end - 1] == '\n');
        size_t proc_len = strip_tail_nl ? (chunk_len - 1) : chunk_len;

        size_t cnt = 0;
        slot->out.len = 0;
        bool ok = csd_engine_replace_limit(ctx->eng, &wctx, ctx->data + sp.start, proc_len, 0,
                                           &slot->out, &cnt);
        if (ok && cnt > 0 && strip_tail_nl) {
            ok = ag_buf_append_ch(&slot->out, '\n');
        }
        slot->replacements = cnt;
        slot->passthrough = (cnt == 0);
        if (ctx->count_only) {
            slot->out.len = 0;
        }
        slot->ok = ok;

        (void)pthread_mutex_lock(&ctx->mu);
        slot->ready = true;
        if (!ok) {
            ctx->abort_flag = true;
            (void)pthread_cond_broadcast(&ctx->cv_space);
        }
        (void)pthread_cond_signal(&ctx->cv_ready);
        (void)pthread_mutex_unlock(&ctx->mu);
    }

    csd_worker_ctx_destroy(&wctx);
    return nullptr;
}

static size_t build_line_chunks(const char *data, size_t len, size_t target_chunk,
                                csd_span_t **spans_out) {
    size_t max_chunks = (len / target_chunk) + 2;
    csd_span_t *spans = (csd_span_t *)malloc(max_chunks * sizeof(csd_span_t));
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
            const char *nl = ag_simd_memchr(data + end, '\n', len - end);
            end = nl != nullptr ? (size_t)(nl - data) + 1 : len;
        }
        spans[count].start = pos;
        spans[count].end = end;
        count++;
        pos = end;
    }
    *spans_out = spans;
    return count;
}

static bool run_parallel_mapped(const csd_engine_t *eng, const char *path, mode_t file_mode,
                                const char *mapped, size_t fsize, csd_fast_mode_t mode, int out_fd,
                                size_t nthreads, size_t *out_replacements, char *err_buf,
                                size_t err_cap) {
    csd_span_t *spans = nullptr;
    size_t num_chunks = build_line_chunks(mapped, fsize, CSD_PARALLEL_CHUNK_SIZE, &spans);
    if (num_chunks <= 1) {
        free(spans);
        // Single giant line without newlines: fall back to serial
        ag_buf_t out_buf;
        ag_buf_init(&out_buf);
        size_t cnt = 0;
        bool ok = csd_engine_replace(eng, nullptr, mapped, fsize, &out_buf, &cnt);
        if (!ok) {
            set_err(err_buf, err_cap, "out of memory");
            ag_buf_destroy(&out_buf);
            return false;
        }
        *out_replacements = cnt;
        if (mode == CSD_FAST_IN_PLACE && cnt > 0) {
            ok = csd_atomic_write_file(path, out_buf.data, out_buf.len, file_mode, err_buf,
                                       err_cap);
        } else if (mode == CSD_FAST_STDOUT) {
            const char *src = cnt > 0 ? out_buf.data : mapped;
            size_t slen = cnt > 0 ? out_buf.len : fsize;
            if (slen > 0 && !ag_write_all_fd(out_fd, src, slen)) {
                if (err_buf != nullptr && err_cap > 0) {
                    (void)snprintf(err_buf, err_cap, "write failed: %s", strerror(errno));
                }
                ok = false;
            }
        }
        ag_buf_destroy(&out_buf);
        return ok;
    }

    if (nthreads > num_chunks) {
        nthreads = num_chunks;
    }
    if (nthreads > 16) {
        nthreads = 16;
    }
    size_t ring_size = nthreads * 2;
    if (ring_size > num_chunks) {
        ring_size = num_chunks;
    }

    csd_ring_slot_t *slots = (csd_ring_slot_t *)calloc(ring_size, sizeof(csd_ring_slot_t));
    pthread_t *tids = (pthread_t *)malloc(nthreads * sizeof(pthread_t));
    if (slots == nullptr || tids == nullptr) {
        free(slots);
        free(tids);
        free(spans);
        set_err(err_buf, err_cap, "out of memory");
        return false;
    }

    csd_parallel_ctx_t ctx = {
        .eng = eng,
        .data = mapped,
        .spans = spans,
        .num_chunks = num_chunks,
        .slots = slots,
        .ring_size = ring_size,
        .count_only = (mode == CSD_FAST_CHECK),
    };
    (void)pthread_mutex_init(&ctx.mu, nullptr);
    (void)pthread_cond_init(&ctx.cv_space, nullptr);
    (void)pthread_cond_init(&ctx.cv_ready, nullptr);

    size_t spawned = 0;
    for (size_t t = 0; t < nthreads; ++t) {
        if (pthread_create(&tids[t], nullptr, csd_parallel_worker, &ctx) != 0) {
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
        set_err(err_buf, err_cap, "pthread_create failed");
        return false;
    }

    int tmp_fd = -1;
    char *tmp_path = nullptr;
    size_t total_repl = 0;
    bool ok = true;

    for (size_t w = 0; w < num_chunks; ++w) {
        csd_ring_slot_t *slot = &slots[w % ring_size];
        (void)pthread_mutex_lock(&ctx.mu);
        while (!slot->ready && !ctx.abort_flag) {
            (void)pthread_cond_wait(&ctx.cv_ready, &ctx.mu);
        }
        bool ready = slot->ready;
        (void)pthread_mutex_unlock(&ctx.mu);

        if (!ready || !slot->ok) {
            ok = false;
            set_err(err_buf, err_cap, "out of memory");
            (void)pthread_mutex_lock(&ctx.mu);
            ctx.abort_flag = true;
            (void)pthread_cond_broadcast(&ctx.cv_space);
            (void)pthread_mutex_unlock(&ctx.mu);
            break;
        }

        total_repl += slot->replacements;
        csd_span_t sp = spans[w];
        const char *wdata = slot->passthrough ? (mapped + sp.start) : slot->out.data;
        size_t wlen = slot->passthrough ? (sp.end - sp.start) : slot->out.len;

        if (mode == CSD_FAST_IN_PLACE) {
            if (tmp_fd < 0 && slot->replacements > 0) {
                tmp_fd = open_atomic_tmp(path, file_mode, &tmp_path, err_buf, err_cap);
                if (tmp_fd < 0) {
                    ok = false;
                } else if (sp.start > 0 && !ag_write_all_fd(tmp_fd, mapped, sp.start)) {
                    if (err_buf != nullptr && err_cap > 0) {
                        (void)snprintf(err_buf, err_cap, "write failed for %s: %s", path,
                                       strerror(errno));
                    }
                    ok = false;
                }
            }
            if (ok && tmp_fd >= 0 && wlen > 0 && !ag_write_all_fd(tmp_fd, wdata, wlen)) {
                if (err_buf != nullptr && err_cap > 0) {
                    (void)snprintf(err_buf, err_cap, "write failed for %s: %s", path,
                                   strerror(errno));
                }
                ok = false;
            }
        } else if (mode == CSD_FAST_STDOUT) {
            if (wlen > 0 && !ag_write_all_fd(out_fd, wdata, wlen)) {
                if (err_buf != nullptr && err_cap > 0) {
                    (void)snprintf(err_buf, err_cap, "write failed: %s", strerror(errno));
                }
                ok = false;
            }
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

    if (tmp_fd >= 0) {
        if (ok) {
            if (close(tmp_fd) != 0) {
                int saved = errno;
                unlink(tmp_path);
                if (err_buf != nullptr && err_cap > 0) {
                    (void)snprintf(err_buf, err_cap, "close failed for %s: %s", path,
                                   strerror(saved));
                }
                ok = false;
            } else if (rename(tmp_path, path) != 0) {
                int saved = errno;
                unlink(tmp_path);
                if (err_buf != nullptr && err_cap > 0) {
                    (void)snprintf(err_buf, err_cap, "rename failed for %s: %s", path,
                                   strerror(saved));
                }
                ok = false;
            }
        } else {
            close(tmp_fd);
            unlink(tmp_path);
        }
        free(tmp_path);
    }

    if (ok) {
        *out_replacements = total_repl;
    }
    return ok;
}

bool csd_process_file_fast(const csd_engine_t *eng, const char *path, csd_fast_mode_t mode,
                           bool skip_binary, int out_fd, size_t threads, size_t *out_replacements,
                           bool *out_skipped_binary, char *err_buf, size_t err_cap) {
    *out_replacements = 0;
    if (out_skipped_binary != nullptr) {
        *out_skipped_binary = false;
    }

    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        if (err_buf != nullptr && err_cap > 0) {
            (void)snprintf(err_buf, err_cap, "open failed for %s: %s", path, strerror(errno));
        }
        return false;
    }

    struct stat st;
    if (fstat(fd, &st) != 0) {
        int saved = errno;
        close(fd);
        if (err_buf != nullptr && err_cap > 0) {
            (void)snprintf(err_buf, err_cap, "fstat failed for %s: %s", path, strerror(saved));
        }
        return false;
    }

    if (S_ISREG(st.st_mode) && st.st_size > 0) {
        size_t fsize = (size_t)st.st_size;

        // Bounded 256 KiB streaming path for large regular files (>= 256 KiB):
        // O(1) RSS (~2-3 MiB) without mmap'ing or buffering the full file in RAM.
        if (fsize >= CSD_STREAM_CHUNK && eng->can_stream_lines) {
            if (skip_binary) {
                bool is_bin = false;
                if (!probe_fd_is_binary(fd, &is_bin, err_buf, err_cap)) {
                    close(fd);
                    return false;
                }
                if (is_bin) {
                    close(fd);
                    if (out_skipped_binary != nullptr) {
                        *out_skipped_binary = true;
                    }
                    return true;
                }
            }
            bool ok = stream_file_fd(eng, fd, mode, path, st.st_mode, out_fd, out_replacements,
                                     err_buf, err_cap);
            close(fd);
            return ok;
        }

        void *mapped = mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
        if (mapped != MAP_FAILED) {
            close(fd);
#ifdef MADV_SEQUENTIAL
            (void)madvise(mapped, fsize, MADV_SEQUENTIAL);
#endif
            if (skip_binary && csd_is_binary((const char *)mapped, fsize)) {
                (void)munmap(mapped, fsize);
                if (out_skipped_binary != nullptr) {
                    *out_skipped_binary = true;
                }
                return true;
            }

            size_t nt = threads;
            if (nt == 0) {
                long cpus = sysconf(_SC_NPROCESSORS_ONLN);
                nt = cpus > 0 ? (size_t)cpus : 4;
                if (nt > 16) nt = 16;
            }

            if (fsize >= CSD_PARALLEL_MIN_SIZE && nt >= 2 && eng->can_parallel_chunks &&
                eng->max_replacements == 0) {
                bool ok = run_parallel_mapped(eng, path, st.st_mode, (const char *)mapped, fsize,
                                              mode, out_fd, nt, out_replacements, err_buf, err_cap);
                (void)munmap(mapped, fsize);
                return ok;
            }

            // Serial mmap path (zero input copy)
            ag_buf_t out_buf;
            ag_buf_init(&out_buf);
            size_t cnt = 0;
            bool ok = csd_engine_replace(eng, nullptr, (const char *)mapped, fsize, &out_buf, &cnt);
            if (!ok) {
                (void)munmap(mapped, fsize);
                ag_buf_destroy(&out_buf);
                set_err(err_buf, err_cap, "replacement failed (out of memory)");
                return false;
            }
            *out_replacements = cnt;
            if (mode == CSD_FAST_IN_PLACE && cnt > 0) {
                ok = csd_atomic_write_file(path, out_buf.data, out_buf.len, st.st_mode, err_buf,
                                           err_cap);
            } else if (mode == CSD_FAST_STDOUT) {
                const char *src = cnt > 0 ? out_buf.data : (const char *)mapped;
                size_t slen = cnt > 0 ? out_buf.len : fsize;
                if (slen > 0 && !ag_write_all_fd(out_fd, src, slen)) {
                    if (err_buf != nullptr && err_cap > 0) {
                        (void)snprintf(err_buf, err_cap, "write failed: %s", strerror(errno));
                    }
                    ok = false;
                }
            }
            (void)munmap(mapped, fsize);
            ag_buf_destroy(&out_buf);
            return ok;
        }
    }

    // Fallback for empty files, pipes/FIFOs, or mmap failure
    if (!S_ISREG(st.st_mode) && mode == CSD_FAST_STDOUT && eng->can_stream_lines) {
        bool ok = csd_engine_stream_fd(eng, fd, out_fd, out_replacements, err_buf, err_cap);
        close(fd);
        return ok;
    }

    ag_buf_t in_buf;
    ag_buf_t out_buf;
    ag_buf_init(&in_buf);
    ag_buf_init(&out_buf);
    bool read_ok = ag_read_all_fd(fd, &in_buf);
    int read_err = errno;
    close(fd);
    if (!read_ok) {
        ag_buf_destroy(&in_buf);
        if (err_buf != nullptr && err_cap > 0) {
            (void)snprintf(err_buf, err_cap, "read failed for %s: %s", path, strerror(read_err));
        }
        return false;
    }

    if (skip_binary && csd_is_binary(in_buf.data, in_buf.len)) {
        ag_buf_destroy(&in_buf);
        if (out_skipped_binary != nullptr) {
            *out_skipped_binary = true;
        }
        return true;
    }

    size_t cnt = 0;
    bool ok = csd_engine_replace(eng, nullptr, in_buf.data, in_buf.len, &out_buf, &cnt);
    if (!ok) {
        set_err(err_buf, err_cap, "replacement failed (out of memory)");
    } else {
        *out_replacements = cnt;
        if (mode == CSD_FAST_IN_PLACE && cnt > 0) {
            ok = csd_atomic_write_file(path, out_buf.data, out_buf.len, st.st_mode, err_buf,
                                       err_cap);
        } else if (mode == CSD_FAST_STDOUT) {
            const char *src = cnt > 0 ? out_buf.data : in_buf.data;
            size_t slen = cnt > 0 ? out_buf.len : in_buf.len;
            if (slen > 0 && !ag_write_all_fd(out_fd, src, slen)) {
                if (err_buf != nullptr && err_cap > 0) {
                    (void)snprintf(err_buf, err_cap, "write failed: %s", strerror(errno));
                }
                ok = false;
            }
        }
    }
    ag_buf_destroy(&in_buf);
    ag_buf_destroy(&out_buf);
    return ok;
}
