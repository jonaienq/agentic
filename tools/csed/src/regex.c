#include "csed.h"

#include <pthread.h>
#include <regex.h>
#include <stdio.h>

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
    fn_pcre2_get_error_message_t get_error_message;
} csed_pcre2_api_t;

static csed_pcre2_api_t g_p2 = {};
static pthread_once_t g_p2_once = PTHREAD_ONCE_INIT;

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
        g_p2.available = false;
        return;
    }

    bool ok = true;
    ok &= load_sym(h, "pcre2_compile_8", &g_p2.compile, sizeof(g_p2.compile));
    ok &= load_sym(h, "pcre2_code_free_8", &g_p2.code_free, sizeof(g_p2.code_free));
    ok &= load_sym(h, "pcre2_match_data_create_from_pattern_8", &g_p2.match_data_create,
                   sizeof(g_p2.match_data_create));
    ok &= load_sym(h, "pcre2_match_data_free_8", &g_p2.match_data_free,
                   sizeof(g_p2.match_data_free));
    ok &= load_sym(h, "pcre2_match_8", &g_p2.match, sizeof(g_p2.match));
    ok &= load_sym(h, "pcre2_get_ovector_pointer_8", &g_p2.get_ovector_pointer,
                   sizeof(g_p2.get_ovector_pointer));
    ok &= load_sym(h, "pcre2_get_error_message_8", &g_p2.get_error_message,
                   sizeof(g_p2.get_error_message));

    (void)load_sym(h, "pcre2_jit_compile_8", &g_p2.jit_compile, sizeof(g_p2.jit_compile));
    (void)load_sym(h, "pcre2_jit_match_8", &g_p2.jit_match, sizeof(g_p2.jit_match));

    if (!ok) {
        dlclose(h);
        memset(&g_p2, 0, sizeof(g_p2));
        return;
    }
    g_p2.handle = h;
    g_p2.available = true;
}

static bool pcre2_ensure_loaded(void) {
    (void)pthread_once(&g_p2_once, pcre2_load_once);
    return g_p2.available;
}

#define P2_COMPILE g_p2.compile
#define P2_CODE_FREE g_p2.code_free
#define P2_JIT_COMPILE g_p2.jit_compile
#define P2_MATCH_DATA_CREATE g_p2.match_data_create
#define P2_MATCH_DATA_FREE g_p2.match_data_free
#define P2_MATCH g_p2.match
#define P2_JIT_MATCH g_p2.jit_match
#define P2_GET_OVECTOR g_p2.get_ovector_pointer
#define P2_GET_ERROR g_p2.get_error_message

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
#define P2_GET_ERROR pcre2_get_error_message_8

#endif // AGENTIC_PCRE2_DLOPEN

#endif // AGENTIC_HAVE_PCRE2

// ============================================================================
// Regex Struct
// ============================================================================

typedef enum {
    CSED_RE_LITERAL = 0,
    CSED_RE_PCRE2,
    CSED_RE_POSIX,
} csed_re_mode_t;

struct csed_regex {
    csed_re_mode_t mode;
    bool icase;
    bool multiline;
    char *lit;
    size_t lit_len;
#if defined(AGENTIC_HAVE_PCRE2) && AGENTIC_HAVE_PCRE2
    pcre2_code *p2_code;
    pcre2_match_data *p2_mdata;
    bool p2_jit;
#endif
    regex_t *posix_re;
};

// ============================================================================
// Pure Literal Detection (Zero dlopen + SIMD Fast Path)
// ============================================================================

static bool try_extract_literal(const char *pat, size_t len, bool extended, ag_buf_t *out) {
    if (len == 0) {
        return false;
    }
    for (size_t i = 0; i < len; ++i) {
        char c = pat[i];
        if (c == '\\') {
            if (i + 1 >= len) {
                return false;
            }
            char nx = pat[++i];
            if (!extended) {
                if (nx == '(' || nx == ')' || nx == '{' || nx == '}' || nx == '+' || nx == '?' ||
                    nx == '|' || (nx >= '1' && nx <= '9') || nx == 'b' || nx == 'B' || nx == 'w' ||
                    nx == 'W' || nx == 's' || nx == 'S' || nx == '<' || nx == '>') {
                    return false;
                }
            } else {
                if ((nx >= '1' && nx <= '9') || nx == 'b' || nx == 'B' || nx == 'w' || nx == 'W' ||
                    nx == 's' || nx == 'S' || nx == 'd' || nx == 'D' || nx == '<' || nx == '>') {
                    return false;
                }
            }
            char lit_c = nx;
            if (nx == 'n') {
                lit_c = '\n';
            } else if (nx == 't') {
                lit_c = '\t';
            } else if (nx == 'r') {
                lit_c = '\r';
            }
            if (!ag_buf_append_ch(out, lit_c)) {
                return false;
            }
            continue;
        }
        if (c == '.' || c == '*' || c == '[' || c == '^' || c == '$') {
            return false;
        }
        if (extended && (c == '+' || c == '?' || c == '(' || c == ')' || c == '{' || c == '|' ||
                         c == '}')) {
            return false;
        }
        if (!ag_buf_append_ch(out, c)) {
            return false;
        }
    }
    return out->len > 0;
}

// ============================================================================
// BRE & ERE -> PCRE2 Translators
// ============================================================================

#if defined(AGENTIC_HAVE_PCRE2) && AGENTIC_HAVE_PCRE2

static bool is_pcre2_meta(char c) {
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

// Scan a POSIX bracket expression starting at pat[start] == '['.
// Appends PCRE2-safe bracket expression to `out` and advances `*idx` past closing ']'.
// Returns false on OOM.
static bool translate_bracket_to_pcre2(const char *pat, size_t len, size_t *idx, ag_buf_t *out) {
    size_t i = *idx;
    if (!ag_buf_append_ch(out, '[')) {
        return false;
    }
    i++;
    if (i < len && pat[i] == '^') {
        if (!ag_buf_append_ch(out, '^')) {
            return false;
        }
        i++;
    }
    // Literal ']' immediately after '[' or '[^'
    if (i < len && pat[i] == ']') {
        if (!ag_buf_append_ch(out, ']')) {
            return false;
        }
        i++;
    }
    while (i < len) {
        char c = pat[i];
        if (c == ']') {
            if (!ag_buf_append_ch(out, ']')) {
                return false;
            }
            *idx = i + 1;
            return true;
        }
        // POSIX character class [:...:], collating [....], equivalence [=...=]
        if (c == '[' && i + 1 < len &&
            (pat[i + 1] == ':' || pat[i + 1] == '.' || pat[i + 1] == '=')) {
            char kind = pat[i + 1];
            size_t j = i + 2;
            while (j + 1 < len && !(pat[j] == kind && pat[j + 1] == ']')) {
                j++;
            }
            if (j + 1 < len) {
                if (!ag_buf_append(out, pat + i, (j + 2) - i)) {
                    return false;
                }
                i = j + 2;
                continue;
            }
        }
        if (c == '\\') {
            // In GNU sed, \n \t \r inside [...] mean control chars; other \ are literal backslashes
            if (i + 1 < len && (pat[i + 1] == 'n' || pat[i + 1] == 't' || pat[i + 1] == 'r')) {
                if (!ag_buf_append(out, pat + i, 2)) {
                    return false;
                }
                i += 2;
                continue;
            }
            if (!ag_buf_append(out, "\\\\", 2)) {
                return false;
            }
            i++;
            continue;
        }
        if (!ag_buf_append_ch(out, c)) {
            return false;
        }
        i++;
    }
    *idx = i;
    return true;
}

static bool translate_bre_to_pcre2(const char *pat, size_t len, ag_buf_t *out) {
    bool at_atom_start = true;
    bool after_caret = false;

    for (size_t i = 0; i < len;) {
        char c = pat[i];
        if (c == '[') {
            if (!translate_bracket_to_pcre2(pat, len, &i, out)) {
                return false;
            }
            at_atom_start = false;
            after_caret = false;
            continue;
        }
        if (c == '\\' && i + 1 < len) {
            char nx = pat[i + 1];
            i += 2;
            switch (nx) {
            case '(':
                if (!ag_buf_append_ch(out, '(')) return false;
                at_atom_start = true;
                after_caret = false;
                break;
            case ')':
                if (!ag_buf_append_ch(out, ')')) return false;
                at_atom_start = false;
                after_caret = false;
                break;
            case '{':
                if (!ag_buf_append_ch(out, '{')) return false;
                at_atom_start = false;
                after_caret = false;
                break;
            case '}':
                if (!ag_buf_append_ch(out, '}')) return false;
                at_atom_start = false;
                after_caret = false;
                break;
            case '+':
                if (!ag_buf_append_ch(out, '+')) return false;
                at_atom_start = false;
                after_caret = false;
                break;
            case '?':
                if (!ag_buf_append_ch(out, '?')) return false;
                at_atom_start = false;
                after_caret = false;
                break;
            case '|':
                if (!ag_buf_append_ch(out, '|')) return false;
                at_atom_start = true;
                after_caret = false;
                break;
            case '<':
                if (!ag_buf_append_str(out, "\\b(?=\\w)")) return false;
                at_atom_start = false;
                after_caret = false;
                break;
            case '>':
                if (!ag_buf_append_str(out, "(?<=\\w)\\b")) return false;
                at_atom_start = false;
                after_caret = false;
                break;
            case '1':
            case '2':
            case '3':
            case '4':
            case '5':
            case '6':
            case '7':
            case '8':
            case '9':
            case 'n':
            case 't':
            case 'r':
            case 's':
            case 'S':
            case 'w':
            case 'W':
            case 'b':
            case 'B': {
                char seq[2] = {'\\', nx};
                if (!ag_buf_append(out, seq, 2)) return false;
                at_atom_start = false;
                after_caret = false;
                break;
            }
            default:
                if (is_pcre2_meta(nx)) {
                    char seq[2] = {'\\', nx};
                    if (!ag_buf_append(out, seq, 2)) return false;
                } else {
                    if (!ag_buf_append_ch(out, nx)) return false;
                }
                at_atom_start = false;
                after_caret = false;
                break;
            }
            continue;
        }

        i++;
        switch (c) {
        case '(':
        case ')':
        case '{':
        case '}':
        case '+':
        case '?':
        case '|': {
            char seq[2] = {'\\', c};
            if (!ag_buf_append(out, seq, 2)) return false;
            at_atom_start = false;
            after_caret = false;
            break;
        }
        case '^':
            if (at_atom_start) {
                if (!ag_buf_append_ch(out, '^')) return false;
                at_atom_start = false;
                after_caret = true;
            } else {
                if (!ag_buf_append(out, "\\^", 2)) return false;
                after_caret = false;
            }
            break;
        case '$': {
            bool is_anchor = (i == len) ||
                             (i + 1 < len && pat[i] == '\\' &&
                              (pat[i + 1] == ')' || pat[i + 1] == '|'));
            if (is_anchor) {
                if (!ag_buf_append_ch(out, '$')) return false;
            } else {
                if (!ag_buf_append(out, "\\$", 2)) return false;
            }
            at_atom_start = false;
            after_caret = false;
            break;
        }
        case '*':
            if (at_atom_start || after_caret) {
                if (!ag_buf_append(out, "\\*", 2)) return false;
            } else {
                if (!ag_buf_append_ch(out, '*')) return false;
            }
            at_atom_start = false;
            after_caret = false;
            break;
        default:
            if (!ag_buf_append_ch(out, c)) return false;
            at_atom_start = false;
            after_caret = false;
            break;
        }
    }
    if (out->data == nullptr) {
        if (!ag_buf_reserve(out, 1)) return false;
        out->data[0] = '\0';
    }
    return true;
}

static bool translate_ere_to_pcre2(const char *pat, size_t len, ag_buf_t *out) {
    for (size_t i = 0; i < len;) {
        char c = pat[i];
        if (c == '[') {
            if (!translate_bracket_to_pcre2(pat, len, &i, out)) {
                return false;
            }
            continue;
        }
        if (c == '\\' && i + 1 < len) {
            char nx = pat[i + 1];
            i += 2;
            if (nx == '<') {
                if (!ag_buf_append_str(out, "\\b(?=\\w)")) return false;
            } else if (nx == '>') {
                if (!ag_buf_append_str(out, "(?<=\\w)\\b")) return false;
            } else if ((nx >= '1' && nx <= '9') || nx == 'n' || nx == 't' || nx == 'r' ||
                       nx == 's' || nx == 'S' || nx == 'w' || nx == 'W' || nx == 'b' || nx == 'B' ||
                       nx == 'd' || nx == 'D' || is_pcre2_meta(nx)) {
                char seq[2] = {'\\', nx};
                if (!ag_buf_append(out, seq, 2)) return false;
            } else {
                if (!ag_buf_append_ch(out, nx)) return false;
            }
            continue;
        }
        if (!ag_buf_append_ch(out, c)) {
            return false;
        }
        i++;
    }
    if (out->data == nullptr) {
        if (!ag_buf_reserve(out, 1)) return false;
        out->data[0] = '\0';
    }
    return true;
}

static bool has_high_bytes(const char *s, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        if ((unsigned char)s[i] >= 0x80u) {
            return true;
        }
    }
    return false;
}

#endif // AGENTIC_HAVE_PCRE2

static bool bre_has_alternation(const char *pat, size_t len) {
    bool in_bracket = false;
    bool first = false;
    for (size_t i = 0; i < len; ++i) {
        char c = pat[i];
        if (in_bracket) {
            if (c == '[' && i + 1 < len &&
                (pat[i + 1] == ':' || pat[i + 1] == '.' || pat[i + 1] == '=')) {
                char kind = pat[i + 1];
                size_t j = i + 2;
                while (j + 1 < len && !(pat[j] == kind && pat[j + 1] == ']')) {
                    j++;
                }
                if (j + 1 < len) {
                    i = j + 1;
                    first = false;
                    continue;
                }
            }
            if (c == ']' && !first) {
                in_bracket = false;
            } else if (c == '^' && first && i > 0 && pat[i - 1] == '[') {
                // keep first
            } else {
                first = false;
            }
            continue;
        }
        if (c == '[') {
            in_bracket = true;
            first = true;
            continue;
        }
        if (c == '\\' && i + 1 < len) {
            if (pat[i + 1] == '|') {
                return true;
            }
            i++;
        }
    }
    return false;
}

static bool translate_for_posix(const char *pat, size_t len, bool extended, bool *use_ere_out,
                                ag_buf_t *out) {
    bool convert_bre_to_ere = !extended && bre_has_alternation(pat, len);
    *use_ere_out = extended || convert_bre_to_ere;

    bool in_bracket = false;
    bool bracket_first = false;
    bool at_atom_start = true;
    bool after_caret = false;

    for (size_t i = 0; i < len;) {
        char c = pat[i];
        if (in_bracket) {
            if (c == '[' && i + 1 < len &&
                (pat[i + 1] == ':' || pat[i + 1] == '.' || pat[i + 1] == '=')) {
                char kind = pat[i + 1];
                size_t j = i + 2;
                while (j + 1 < len && !(pat[j] == kind && pat[j + 1] == ']')) {
                    j++;
                }
                if (j + 1 < len) {
                    if (!ag_buf_append(out, pat + i, (j + 2) - i)) return false;
                    i = j + 2;
                    bracket_first = false;
                    continue;
                }
            }
            if (c == ']' && !bracket_first) {
                in_bracket = false;
            } else if (c == '^' && bracket_first && out->len > 0 &&
                       out->data[out->len - 1] == '[') {
                // keep bracket_first
            } else {
                bracket_first = false;
            }
            if (!ag_buf_append_ch(out, c)) return false;
            i++;
            continue;
        }

        if (c == '[') {
            in_bracket = true;
            bracket_first = true;
            at_atom_start = false;
            after_caret = false;
            if (!ag_buf_append_ch(out, '[')) return false;
            i++;
            continue;
        }

        if (c == '\\' && i + 1 < len) {
            char nx = pat[i + 1];
            i += 2;
            if (nx == 'n') {
                if (!ag_buf_append_ch(out, '\n')) return false;
            } else if (nx == 't') {
                if (!ag_buf_append_ch(out, '\t')) return false;
            } else if (nx == 'r') {
                if (!ag_buf_append_ch(out, '\r')) return false;
            }
#if defined(__APPLE__)
            else if (nx == '<') {
                if (!ag_buf_append_str(out, "[[:<:]]")) return false;
            } else if (nx == '>') {
                if (!ag_buf_append_str(out, "[[:>:]]")) return false;
            }
#endif
            else if (convert_bre_to_ere &&
                     (nx == '(' || nx == ')' || nx == '{' || nx == '}' || nx == '+' || nx == '?' ||
                      nx == '|')) {
                if (!ag_buf_append_ch(out, nx)) return false;
                at_atom_start = (nx == '(' || nx == '|');
                after_caret = false;
                continue;
            } else if (!extended && !convert_bre_to_ere && nx == '+') {
                if (!ag_buf_append_str(out, "\\{1,\\}")) return false;
            } else if (!extended && !convert_bre_to_ere && nx == '?') {
                if (!ag_buf_append_str(out, "\\{0,1\\}")) return false;
            } else {
                char seq[2] = {'\\', nx};
                if (!ag_buf_append(out, seq, 2)) return false;
            }
            at_atom_start = false;
            after_caret = false;
            continue;
        }

        i++;
        if (convert_bre_to_ere) {
            if (c == '(' || c == ')' || c == '{' || c == '}' || c == '+' || c == '?' || c == '|') {
                char seq[2] = {'\\', c};
                if (!ag_buf_append(out, seq, 2)) return false;
                at_atom_start = false;
                after_caret = false;
                continue;
            }
            if (c == '^') {
                if (at_atom_start) {
                    if (!ag_buf_append_ch(out, '^')) return false;
                    at_atom_start = false;
                    after_caret = true;
                } else {
                    if (!ag_buf_append(out, "\\^", 2)) return false;
                    after_caret = false;
                }
                continue;
            }
            if (c == '$') {
                bool is_anchor = (i == len) ||
                                 (i + 1 < len && pat[i] == '\\' &&
                                  (pat[i + 1] == ')' || pat[i + 1] == '|'));
                if (is_anchor) {
                    if (!ag_buf_append_ch(out, '$')) return false;
                } else {
                    if (!ag_buf_append(out, "\\$", 2)) return false;
                }
                at_atom_start = false;
                after_caret = false;
                continue;
            }
            if (c == '*' && (at_atom_start || after_caret)) {
                if (!ag_buf_append(out, "\\*", 2)) return false;
                at_atom_start = false;
                after_caret = false;
                continue;
            }
        }

        if (!ag_buf_append_ch(out, c)) return false;
        at_atom_start = false;
        after_caret = false;
    }
    if (out->data == nullptr) {
        if (!ag_buf_reserve(out, 1)) return false;
        out->data[0] = '\0';
    }
    return true;
}

// ============================================================================
// Public Regex Compile / Destroy / Match
// ============================================================================

csed_regex_t *csed_regex_compile(const char *pat, size_t pat_len, csed_re_opts_t opts,
                                 char *err_buf, size_t err_cap) {
    csed_regex_t *re = (csed_regex_t *)calloc(1, sizeof(csed_regex_t));
    if (re == nullptr) {
        set_err(err_buf, err_cap, "out of memory");
        return nullptr;
    }
    re->icase = opts.icase;
    re->multiline = opts.multiline;

    // 1. Pure literal fast path (no dlopen, SIMD search!)
    if (!opts.icase) {
        ag_buf_t lit;
        ag_buf_init(&lit);
        if (try_extract_literal(pat, pat_len, opts.extended, &lit)) {
            re->mode = CSED_RE_LITERAL;
            re->lit = lit.data;
            re->lit_len = lit.len;
            return re;
        }
        ag_buf_destroy(&lit);
    }

    // 2. PCRE2 JIT backend (lazy dlopen or static)
#if defined(AGENTIC_HAVE_PCRE2) && AGENTIC_HAVE_PCRE2
    if (pcre2_ensure_loaded()) {
        ag_buf_t p2pat;
        ag_buf_init(&p2pat);
        bool ok = opts.extended ? translate_ere_to_pcre2(pat, pat_len, &p2pat)
                                : translate_bre_to_pcre2(pat, pat_len, &p2pat);
        if (!ok) {
            ag_buf_destroy(&p2pat);
            free(re);
            set_err(err_buf, err_cap, "out of memory");
            return nullptr;
        }

        uint32_t p2_opts = PCRE2_DOTALL | PCRE2_DOLLAR_ENDONLY;
        if (opts.icase) {
            p2_opts |= PCRE2_CASELESS;
        }
        if (opts.multiline) {
            p2_opts |= PCRE2_MULTILINE;
        }
        if (has_high_bytes(p2pat.data, p2pat.len)) {
            p2_opts |= PCRE2_UTF;
#ifdef PCRE2_MATCH_INVALID_UTF
            p2_opts |= PCRE2_MATCH_INVALID_UTF;
#endif
        }

        int err_code = 0;
        PCRE2_SIZE err_off = 0;
        pcre2_code *code = P2_COMPILE((PCRE2_SPTR)p2pat.data, p2pat.len, p2_opts, &err_code,
                                      &err_off, nullptr);
        if (code == nullptr && (p2_opts & PCRE2_UTF) != 0) {
            uint32_t raw_opts = p2_opts & ~(uint32_t)PCRE2_UTF;
#ifdef PCRE2_MATCH_INVALID_UTF
            raw_opts &= ~(uint32_t)PCRE2_MATCH_INVALID_UTF;
#endif
            code = P2_COMPILE((PCRE2_SPTR)p2pat.data, p2pat.len, raw_opts, &err_code, &err_off,
                              nullptr);
        }
        ag_buf_destroy(&p2pat);

        if (code == nullptr) {
            PCRE2_UCHAR msg[256];
            P2_GET_ERROR(err_code, msg, sizeof(msg));
            if (err_buf != nullptr && err_cap > 0) {
                (void)snprintf(err_buf, err_cap, "regex error at offset %zu: %s", (size_t)err_off,
                               (const char *)msg);
            }
            free(re);
            return nullptr;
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

        pcre2_match_data *mdata = P2_MATCH_DATA_CREATE(code, nullptr);
        if (mdata == nullptr) {
            P2_CODE_FREE(code);
            free(re);
            set_err(err_buf, err_cap, "out of memory");
            return nullptr;
        }

        re->mode = CSED_RE_PCRE2;
        re->p2_code = code;
        re->p2_mdata = mdata;
        re->p2_jit = use_jit;
        return re;
    }
#endif

    // 3. POSIX <regex.h> fallback
    ag_buf_t pbuf;
    ag_buf_init(&pbuf);
    bool use_ere = opts.extended;
    if (!translate_for_posix(pat, pat_len, opts.extended, &use_ere, &pbuf)) {
        ag_buf_destroy(&pbuf);
        free(re);
        set_err(err_buf, err_cap, "out of memory");
        return nullptr;
    }

    regex_t *pre = (regex_t *)malloc(sizeof(regex_t));
    if (pre == nullptr) {
        ag_buf_destroy(&pbuf);
        free(re);
        set_err(err_buf, err_cap, "out of memory");
        return nullptr;
    }
    int cflags = 0;
    if (use_ere) {
        cflags |= REG_EXTENDED;
    }
    if (opts.icase) {
        cflags |= REG_ICASE;
    }
    if (opts.multiline) {
        cflags |= REG_NEWLINE;
    }
    int rc = regcomp(pre, pbuf.data, cflags);
    ag_buf_destroy(&pbuf);
    if (rc != 0) {
        char msg[256];
        (void)regerror(rc, pre, msg, sizeof(msg));
        free(pre);
        free(re);
        if (err_buf != nullptr && err_cap > 0) {
            (void)snprintf(err_buf, err_cap, "regex error: %s", msg);
        }
        return nullptr;
    }

    re->mode = CSED_RE_POSIX;
    re->posix_re = pre;
    return re;
}

void csed_regex_destroy(csed_regex_t *re) {
    if (re == nullptr) {
        return;
    }
    free(re->lit);
#if defined(AGENTIC_HAVE_PCRE2) && AGENTIC_HAVE_PCRE2
    if (re->p2_mdata != nullptr) {
        P2_MATCH_DATA_FREE(re->p2_mdata);
    }
    if (re->p2_code != nullptr) {
        P2_CODE_FREE(re->p2_code);
    }
#endif
    if (re->posix_re != nullptr) {
        regfree(re->posix_re);
        free(re->posix_re);
    }
    free(re);
}

bool csed_regex_is_literal(const csed_regex_t *re, const char **lit_out, size_t *len_out) {
    if (re == nullptr || re->mode != CSED_RE_LITERAL) {
        return false;
    }
    if (lit_out != nullptr) {
        *lit_out = re->lit;
    }
    if (len_out != nullptr) {
        *len_out = re->lit_len;
    }
    return true;
}

bool csed_regex_is_icase(const csed_regex_t *re) {
    return re != nullptr && re->icase;
}

bool csed_regex_match(csed_regex_t *re, const char *subject, size_t subject_len, size_t start_off,
                      csed_match_t *out) {
    if (re == nullptr || start_off > subject_len) {
        return false;
    }

    if (re->mode == CSED_RE_LITERAL) {
        const char *hit =
            ag_simd_find_lit(subject + start_off, subject_len - start_off, re->lit, re->lit_len);
        if (hit == nullptr) {
            return false;
        }
        if (out != nullptr) {
            size_t s = (size_t)(hit - subject);
            out->groups[0].start = s;
            out->groups[0].end = s + re->lit_len;
            out->groups[0].valid = true;
            out->ngroups = 1;
            for (uint32_t k = 1; k < CSED_MAX_GROUPS; ++k) {
                out->groups[k].valid = false;
            }
        }
        return true;
    }

#if defined(AGENTIC_HAVE_PCRE2) && AGENTIC_HAVE_PCRE2
    if (re->mode == CSED_RE_PCRE2) {
        static const char k_empty[1] = {0};
        const char *subj = subject != nullptr ? subject : k_empty;
        int rc = 0;
        if (re->p2_jit) {
            rc = P2_JIT_MATCH(re->p2_code, (PCRE2_SPTR)subj, subject_len, start_off, 0,
                              re->p2_mdata, nullptr);
        } else {
            rc = P2_MATCH(re->p2_code, (PCRE2_SPTR)subj, subject_len, start_off, 0, re->p2_mdata,
                          nullptr);
        }
        if (rc < 0) {
            return false;
        }
        if (out != nullptr) {
            PCRE2_SIZE *ov = P2_GET_OVECTOR(re->p2_mdata);
            uint32_t n = (rc == 0 || rc > CSED_MAX_GROUPS) ? CSED_MAX_GROUPS : (uint32_t)rc;
            out->ngroups = n;
            for (uint32_t k = 0; k < n; ++k) {
                PCRE2_SIZE a = ov[2u * k];
                PCRE2_SIZE b = ov[2u * k + 1u];
                if (a != PCRE2_UNSET && b != PCRE2_UNSET && a <= b) {
                    out->groups[k].start = (size_t)a;
                    out->groups[k].end = (size_t)b;
                    out->groups[k].valid = true;
                } else {
                    out->groups[k].valid = false;
                }
            }
            for (uint32_t k = n; k < CSED_MAX_GROUPS; ++k) {
                out->groups[k].valid = false;
            }
        }
        return true;
    }
#endif

    // POSIX <regex.h> fallback
    static const char k_empty_str[1] = {0};
    const char *subj = subject != nullptr ? subject : k_empty_str;
    regmatch_t pm[CSED_MAX_GROUPS];
    int eflags = 0;
    if (start_off > 0 && (!re->multiline || subj[start_off - 1] != '\n')) {
        eflags |= REG_NOTBOL;
    }

#ifdef REG_STARTEND
    pm[0].rm_so = (regoff_t)start_off;
    pm[0].rm_eo = (regoff_t)subject_len;
    eflags |= REG_STARTEND;
    int rc = regexec(re->posix_re, subj, CSED_MAX_GROUPS, pm, eflags);
    size_t adj = 0;
#else
    int rc = regexec(re->posix_re, subj + start_off, CSED_MAX_GROUPS, pm, eflags);
    size_t adj = start_off;
#endif
    if (rc != 0) {
        return false;
    }
    if (out != nullptr) {
        uint32_t max_g = (uint32_t)re->posix_re->re_nsub + 1u;
        if (max_g > CSED_MAX_GROUPS) {
            max_g = CSED_MAX_GROUPS;
        }
        out->ngroups = max_g;
        for (uint32_t k = 0; k < max_g; ++k) {
            if (pm[k].rm_so >= 0 && pm[k].rm_eo >= pm[k].rm_so) {
                out->groups[k].start = (size_t)pm[k].rm_so + adj;
                out->groups[k].end = (size_t)pm[k].rm_eo + adj;
                out->groups[k].valid = true;
            } else {
                out->groups[k].valid = false;
            }
        }
        for (uint32_t k = max_g; k < CSED_MAX_GROUPS; ++k) {
            out->groups[k].valid = false;
        }
    }
    return true;
}
