#include "csd.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <regex.h>
#include <stdio.h>
#include <sys/stat.h>
#include <unistd.h>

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
// Engine Compile / Destroy / Worker Context
// ============================================================================

bool csd_engine_compile(csd_engine_t *eng, const char *find, size_t find_len, const char *repl,
                        size_t repl_len, csd_compile_opts_t opts, char *err_buf, size_t err_cap) {
    memset(eng, 0, sizeof(*eng));
    eng->flags = opts.flags;
    eng->max_replacements = opts.max_replacements;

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

        if (!compile_replacement(eng, repl, repl_len, opts.fixed_strings)) {
            csd_engine_destroy(eng);
            set_err(err_buf, err_cap, "out of memory");
            return false;
        }
        return true;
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
                set_err(err_buf, err_cap, "out of memory");
                return false;
            }
            eff_pat = pat_buf.data;
            eff_len = pat_buf.len;
        }

        uint32_t pcre_opts = PCRE2_UTF;
#ifdef PCRE2_MATCH_INVALID_UTF
        pcre_opts |= PCRE2_MATCH_INVALID_UTF;
#endif
        if (want_icase) {
            pcre_opts |= PCRE2_CASELESS;
        }
        if ((opts.flags & CSD_FLAG_MULTILINE) != 0) {
            pcre_opts |= PCRE2_MULTILINE;
        }
        if ((opts.flags & CSD_FLAG_DOTALL) != 0) {
            pcre_opts |= PCRE2_DOTALL;
        }

        int err_code = 0;
        PCRE2_SIZE err_off = 0;
        pcre2_code *code =
            P2_COMPILE((PCRE2_SPTR)eff_pat, eff_len, pcre_opts, &err_code, &err_off, nullptr);
        bool used_utf = true;
        if (code == nullptr) {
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
            set_err(err_buf, err_cap, "out of memory");
            return false;
        }
        eff_pat = pat_buf.data;
        eff_len = pat_buf.len;
    } else {
        if (!ag_buf_append(&pat_buf, find, find_len)) {
            ag_buf_destroy(&pat_buf);
            set_err(err_buf, err_cap, "out of memory");
            return false;
        }
        if (pat_buf.data == nullptr) {
            if (!ag_buf_reserve(&pat_buf, 1)) {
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

static bool replace_literal(const csd_engine_t *eng, const char *input, size_t input_len,
                            ag_buf_t *out, size_t *out_replacements) {
    const char *needle = eng->lit_find;
    size_t nlen = eng->lit_find_len;
    const char *repl = eng->repl_lit_buf;
    size_t rlen = eng->repl_lit_len;
    size_t max_r = eng->max_replacements;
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

static bool replace_pcre2(const csd_engine_t *eng, csd_worker_ctx_t *wctx, const char *input,
                          size_t input_len, ag_buf_t *out, size_t *out_replacements) {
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

    size_t max_r = eng->max_replacements;
    size_t pos = 0;
    size_t copy_from = 0;
    size_t count = 0;
    bool started_out = false;
    bool ok = true;
    PCRE2_SPTR subj = (PCRE2_SPTR)(input != nullptr ? input : "");

    for (;;) {
        int rc;
        if (eng->pcre2_jit) {
            rc = P2_JIT_MATCH(code, subj, input_len, pos, 0, md, nullptr);
            if (AG_UNLIKELY(rc == PCRE2_ERROR_JIT_STACKLIMIT)) {
                rc = P2_MATCH(code, subj, input_len, pos, 0, md, nullptr);
            }
        } else {
            rc = P2_MATCH(code, subj, input_len, pos, 0, md, nullptr);
        }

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
        } else {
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
                          ag_buf_t *out, size_t *out_replacements) {
    const regex_t *re = (const regex_t *)eng->posix_re;
    size_t max_r = eng->max_replacements;

    // Ensure NUL-terminated buffer for POSIX regexec
    char *owned_copy = nullptr;
    const char *src = input;
    if (input == nullptr) {
        src = "";
    } else if (input[input_len] != '\0') {
        owned_copy = (char *)malloc(input_len + 1);
        if (owned_copy == nullptr) {
            return false;
        }
        memcpy(owned_copy, input, input_len);
        owned_copy[input_len] = '\0';
        src = owned_copy;
    }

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
    bool ok = true;

    for (;;) {
        int eflags = 0;
        if (pos > 0 && src[pos - 1] != '\n') {
            eflags |= REG_NOTBOL;
        }
        int rc = regexec(re, src + pos, nmatch, pmatch, eflags);
        if (rc != 0) {
            break;
        }
        size_t mstart = pos + (size_t)pmatch[0].rm_so;
        size_t mend = pos + (size_t)pmatch[0].rm_eo;
        if (mstart > input_len) {
            break;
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
        if (!append_posix_repl(eng, src + pos, pmatch, nmatch, out)) {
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
        } else {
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

bool csd_engine_replace(const csd_engine_t *eng, csd_worker_ctx_t *wctx, const char *input,
                        size_t input_len, ag_buf_t *out, size_t *out_replacements) {
    *out_replacements = 0;
    switch (eng->mode) {
    case CSD_MODE_LITERAL_CS:
    case CSD_MODE_LITERAL_CI:
    case CSD_MODE_LITERAL_WORD:
        return replace_literal(eng, input, input_len, out, out_replacements);
    case CSD_MODE_PCRE2:
#if defined(AGENTIC_HAVE_PCRE2) && AGENTIC_HAVE_PCRE2
        return replace_pcre2(eng, wctx, input, input_len, out, out_replacements);
#else
        return false;
#endif
    case CSD_MODE_POSIX:
        (void)wctx;
        return replace_posix(eng, input, input_len, out, out_replacements);
    }
    return false;
}

// ============================================================================
// Atomic File Write & In-Place Processing
// ============================================================================

bool csd_atomic_write_file(const char *path, const char *data, size_t len, mode_t mode,
                           char *err_buf, size_t err_cap) {
    const char *slash = strrchr(path, '/');
    size_t dir_len = slash != nullptr ? (size_t)(slash - path + 1) : 0;
    static const char suffix[] = ".csd.XXXXXX";
    size_t tmpl_len = dir_len + sizeof(suffix);

    char stack_tmpl[4096];
    char *tmpl = stack_tmpl;
    bool heap_tmpl = false;
    if (tmpl_len > sizeof(stack_tmpl)) {
        tmpl = (char *)malloc(tmpl_len);
        if (tmpl == nullptr) {
            set_err(err_buf, err_cap, "out of memory");
            return false;
        }
        heap_tmpl = true;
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
        if (heap_tmpl) free(tmpl);
        return false;
    }

    if (fchmod(fd, mode & (mode_t)07777) != 0) {
        int saved = errno;
        close(fd);
        unlink(tmpl);
        if (err_buf != nullptr && err_cap > 0) {
            (void)snprintf(err_buf, err_cap, "fchmod failed for %s: %s", path, strerror(saved));
        }
        if (heap_tmpl) free(tmpl);
        return false;
    }

    if (len > 0 && !ag_write_all_fd(fd, data, len)) {
        int saved = errno;
        close(fd);
        unlink(tmpl);
        if (err_buf != nullptr && err_cap > 0) {
            (void)snprintf(err_buf, err_cap, "write failed for %s: %s", path, strerror(saved));
        }
        if (heap_tmpl) free(tmpl);
        return false;
    }

    if (close(fd) != 0) {
        int saved = errno;
        unlink(tmpl);
        if (err_buf != nullptr && err_cap > 0) {
            (void)snprintf(err_buf, err_cap, "close failed for %s: %s", path, strerror(saved));
        }
        if (heap_tmpl) free(tmpl);
        return false;
    }

    if (rename(tmpl, path) != 0) {
        int saved = errno;
        unlink(tmpl);
        if (err_buf != nullptr && err_cap > 0) {
            (void)snprintf(err_buf, err_cap, "rename failed for %s: %s", path, strerror(saved));
        }
        if (heap_tmpl) free(tmpl);
        return false;
    }

    if (heap_tmpl) free(tmpl);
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

    if (skip_binary && csd_is_binary(in_buf->data, in_buf->len)) {
        if (out_skipped_binary != nullptr) {
            *out_skipped_binary = true;
        }
        return true;
    }

    size_t count = 0;
    if (!csd_engine_replace(eng, wctx, in_buf->data, in_buf->len, out_buf, &count)) {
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
