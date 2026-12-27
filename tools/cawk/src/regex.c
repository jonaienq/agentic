#include "regex.h"

#include <pthread.h>
#include <stdio.h>
#include <sys/types.h>
#if defined(__has_include)
#if __has_include(<../include/regex.h>)
#include <../include/regex.h>
#elif __has_include("/usr/include/regex.h")
#include "/usr/include/regex.h"
#else
#include <regex.h>
#endif
#else
#include <regex.h>
#endif

#if defined(CAWK_HAVE_PCRE2) && CAWK_HAVE_PCRE2
#ifndef PCRE2_CODE_UNIT_WIDTH
#define PCRE2_CODE_UNIT_WIDTH 8
#endif
#include <pcre2.h>
#if defined(CAWK_PCRE2_DLOPEN) && CAWK_PCRE2_DLOPEN
#include <dlfcn.h>
#endif
#endif

// ============================================================================
// Optional PCRE2 JIT Loader (Static or Lazy Thread-Safe dlopen)
// ============================================================================

#if defined(CAWK_HAVE_PCRE2) && CAWK_HAVE_PCRE2

#if defined(CAWK_PCRE2_DLOPEN) && CAWK_PCRE2_DLOPEN

typedef pcre2_code *(*fn_pcre2_compile_t)(PCRE2_SPTR, PCRE2_SIZE, uint32_t, int *, PCRE2_SIZE *,
                                          pcre2_compile_context *);
typedef void (*fn_pcre2_code_free_t)(pcre2_code *);
typedef int (*fn_pcre2_jit_compile_t)(pcre2_code *, uint32_t);
typedef int (*fn_pcre2_jit_match_t)(const pcre2_code *, PCRE2_SPTR, PCRE2_SIZE, PCRE2_SIZE,
                                    uint32_t, pcre2_match_data *, pcre2_match_context *);
typedef int (*fn_pcre2_match_t)(const pcre2_code *, PCRE2_SPTR, PCRE2_SIZE, PCRE2_SIZE, uint32_t,
                                pcre2_match_data *, pcre2_match_context *);
typedef pcre2_match_data *(*fn_pcre2_md_create_t)(uint32_t, pcre2_general_context *);
typedef void (*fn_pcre2_md_free_t)(pcre2_match_data *);
typedef pcre2_match_context *(*fn_pcre2_mctx_create_t)(pcre2_general_context *);
typedef void (*fn_pcre2_mctx_free_t)(pcre2_match_context *);
typedef int (*fn_pcre2_set_match_limit_t)(pcre2_match_context *, uint32_t);
typedef int (*fn_pcre2_set_depth_limit_t)(pcre2_match_context *, uint32_t);
typedef int (*fn_pcre2_set_heap_limit_t)(pcre2_match_context *, uint32_t);
typedef PCRE2_SIZE *(*fn_pcre2_ovector_t)(pcre2_match_data *);
typedef int (*fn_pcre2_errmsg_t)(int, PCRE2_UCHAR *, PCRE2_SIZE);

typedef struct {
    bool available;
    fn_pcre2_compile_t compile;
    fn_pcre2_code_free_t code_free;
    fn_pcre2_jit_compile_t jit_compile;
    fn_pcre2_jit_match_t jit_match;
    fn_pcre2_match_t match;
    fn_pcre2_md_create_t md_create;
    fn_pcre2_md_free_t md_free;
    fn_pcre2_mctx_create_t mctx_create;
    fn_pcre2_mctx_free_t mctx_free;
    fn_pcre2_set_match_limit_t set_match_limit;
    fn_pcre2_set_depth_limit_t set_depth_limit;
    fn_pcre2_set_heap_limit_t set_heap_limit;
    fn_pcre2_ovector_t ovector;
    fn_pcre2_errmsg_t errmsg;
    pcre2_match_context *mctx; // immutable once initialized; safe to share across threads
} cawk_pcre2_api_t;

static cawk_pcre2_api_t g_pcre2;
static pthread_once_t g_pcre2_once = PTHREAD_ONCE_INIT;

static bool load_sym(void *handle, const char *name, void *dst_fn_ptr, size_t fn_size) {
    void *sym = dlsym(handle, name);
    if (sym == nullptr) {
        return false;
    }
    memcpy(dst_fn_ptr, &sym, fn_size);
    return true;
}

static void init_pcre2_dlopen(void) {
    static const char *const CANDIDATES[] = {
#ifdef CAWK_PCRE2_LIB_PATH
        CAWK_PCRE2_LIB_PATH,
#endif
#if defined(__APPLE__)
        "libpcre2-8.dylib",
        "/opt/homebrew/lib/libpcre2-8.dylib",
        "/usr/local/lib/libpcre2-8.dylib",
#else
        "libpcre2-8.so.0",
        "libpcre2-8.so",
#endif
    };

    void *handle = nullptr;
    for (size_t i = 0; i < sizeof(CANDIDATES) / sizeof(CANDIDATES[0]); ++i) {
        if (CANDIDATES[i] == nullptr || CANDIDATES[i][0] == '\0') {
            continue;
        }
        handle = dlopen(CANDIDATES[i], RTLD_LAZY | RTLD_LOCAL);
        if (handle != nullptr) {
            break;
        }
    }
    if (handle == nullptr) {
        g_pcre2.available = false;
        return;
    }

    bool ok = true;
    ok = ok && load_sym(handle, "pcre2_compile_8", &g_pcre2.compile, sizeof(g_pcre2.compile));
    ok = ok && load_sym(handle, "pcre2_code_free_8", &g_pcre2.code_free, sizeof(g_pcre2.code_free));
    ok = ok && load_sym(handle, "pcre2_match_8", &g_pcre2.match, sizeof(g_pcre2.match));
    ok = ok && load_sym(handle, "pcre2_match_data_create_8", &g_pcre2.md_create,
                        sizeof(g_pcre2.md_create));
    ok = ok && load_sym(handle, "pcre2_match_data_free_8", &g_pcre2.md_free,
                        sizeof(g_pcre2.md_free));
    ok = ok && load_sym(handle, "pcre2_get_ovector_pointer_8", &g_pcre2.ovector,
                        sizeof(g_pcre2.ovector));
    ok = ok && load_sym(handle, "pcre2_get_error_message_8", &g_pcre2.errmsg,
                        sizeof(g_pcre2.errmsg));

    // JIT and match-context limit symbols are optional
    (void)load_sym(handle, "pcre2_jit_compile_8", &g_pcre2.jit_compile,
                   sizeof(g_pcre2.jit_compile));
    (void)load_sym(handle, "pcre2_jit_match_8", &g_pcre2.jit_match, sizeof(g_pcre2.jit_match));
    (void)load_sym(handle, "pcre2_match_context_create_8", &g_pcre2.mctx_create,
                   sizeof(g_pcre2.mctx_create));
    (void)load_sym(handle, "pcre2_match_context_free_8", &g_pcre2.mctx_free,
                   sizeof(g_pcre2.mctx_free));
    (void)load_sym(handle, "pcre2_set_match_limit_8", &g_pcre2.set_match_limit,
                   sizeof(g_pcre2.set_match_limit));
    (void)load_sym(handle, "pcre2_set_depth_limit_8", &g_pcre2.set_depth_limit,
                   sizeof(g_pcre2.set_depth_limit));
    (void)load_sym(handle, "pcre2_set_heap_limit_8", &g_pcre2.set_heap_limit,
                   sizeof(g_pcre2.set_heap_limit));

    if (!ok) {
        dlclose(handle);
        memset(&g_pcre2, 0, sizeof(g_pcre2));
        return;
    }
    if (g_pcre2.mctx_create != nullptr) {
        g_pcre2.mctx = g_pcre2.mctx_create(nullptr);
        if (g_pcre2.mctx != nullptr) {
            if (g_pcre2.set_match_limit != nullptr) {
                (void)g_pcre2.set_match_limit(g_pcre2.mctx, 250000u);
            }
            if (g_pcre2.set_depth_limit != nullptr) {
                (void)g_pcre2.set_depth_limit(g_pcre2.mctx, 5000u);
            }
            if (g_pcre2.set_heap_limit != nullptr) {
                (void)g_pcre2.set_heap_limit(g_pcre2.mctx, 16384u);
            }
        }
    }
    g_pcre2.available = true;
}

static bool pcre2_ensure_loaded(void) {
    pthread_once(&g_pcre2_once, init_pcre2_dlopen);
    return g_pcre2.available;
}

static pcre2_match_context *pcre2_get_mctx(void) { return g_pcre2.mctx; }

#define P2_COMPILE g_pcre2.compile
#define P2_CODE_FREE g_pcre2.code_free
#define P2_JIT_COMPILE g_pcre2.jit_compile
#define P2_JIT_MATCH g_pcre2.jit_match
#define P2_MATCH g_pcre2.match
#define P2_MD_CREATE g_pcre2.md_create
#define P2_MD_FREE g_pcre2.md_free
#define P2_OVECTOR g_pcre2.ovector
#define P2_ERRMSG g_pcre2.errmsg

#else // Static PCRE2 link

static pcre2_match_context *g_p2_static_mctx = nullptr;
static pthread_once_t g_p2_static_once = PTHREAD_ONCE_INIT;

static void init_pcre2_static_mctx(void) {
    g_p2_static_mctx = pcre2_match_context_create(nullptr);
    if (g_p2_static_mctx != nullptr) {
        (void)pcre2_set_match_limit(g_p2_static_mctx, 250000u);
        (void)pcre2_set_depth_limit(g_p2_static_mctx, 5000u);
        (void)pcre2_set_heap_limit(g_p2_static_mctx, 16384u);
    }
}

static bool pcre2_ensure_loaded(void) {
    pthread_once(&g_p2_static_once, init_pcre2_static_mctx);
    return true;
}

static pcre2_match_context *pcre2_get_mctx(void) { return g_p2_static_mctx; }

#define P2_COMPILE pcre2_compile
#define P2_CODE_FREE pcre2_code_free
#define P2_JIT_COMPILE pcre2_jit_compile
#define P2_JIT_MATCH pcre2_jit_match
#define P2_MATCH pcre2_match
#define P2_MD_CREATE pcre2_match_data_create
#define P2_MD_FREE pcre2_match_data_free
#define P2_OVECTOR pcre2_get_ovector_pointer
#define P2_ERRMSG pcre2_get_error_message

#endif // CAWK_PCRE2_DLOPEN

#endif // CAWK_HAVE_PCRE2

// ============================================================================
// Compiled Regex Structure
// ============================================================================

typedef enum : uint8_t {
    CAWK_RE_EMPTY = 0,
    CAWK_RE_LIT,
#if defined(CAWK_HAVE_PCRE2) && CAWK_HAVE_PCRE2
    CAWK_RE_PCRE2,
#endif
    CAWK_RE_POSIX,
} cawk_re_kind_t;

struct cawk_regex {
    cawk_re_kind_t kind;
    bool has_jit;
    bool has_posix_ll; // POSIX ERE leftmost-longest engine for alternation offsets
    char *lit_buf;
    cawk_lit_finder_t lit;
#if defined(CAWK_HAVE_PCRE2) && CAWK_HAVE_PCRE2
    pcre2_code *p2_code;
    pcre2_match_data *p2_mdata;
    _Atomic bool p2_mdata_busy;
#endif
    regex_t posix_re;
};

static void set_err(char *err_buf, size_t err_cap, const char *msg) {
    if (err_buf == nullptr || err_cap == 0) {
        return;
    }
    size_t n = strlen(msg);
    if (n >= err_cap) {
        n = err_cap - 1;
    }
    memcpy(err_buf, msg, n);
    err_buf[n] = '\0';
}

// ============================================================================
// Pure-Literal Detection & AWK ERE Escape Translation
// ============================================================================

static bool is_ere_meta(char c) {
    switch (c) {
    case '.':
    case '*':
    case '+':
    case '?':
    case '[':
    case ']':
    case '(':
    case ')':
    case '{':
    case '}':
    case '|':
    case '^':
    case '$':
        return true;
    default:
        return false;
    }
}

static inline int re_hex_val(unsigned char c) {
    if (c >= '0' && c <= '9') {
        return c - '0';
    }
    if (c >= 'a' && c <= 'f') {
        return 10 + (c - 'a');
    }
    if (c >= 'A' && c <= 'F') {
        return 10 + (c - 'A');
    }
    return -1;
}

static bool decode_awk_escape(const char *pat, size_t len, size_t *idx, uint8_t *out_byte) {
    if (*idx >= len) {
        return false;
    }
    char c = pat[*idx];
    switch (c) {
    case 'a':
        *out_byte = '\a';
        (*idx)++;
        return true;
    case 'b':
        *out_byte = '\b';
        (*idx)++;
        return true;
    case 'f':
        *out_byte = '\f';
        (*idx)++;
        return true;
    case 'n':
        *out_byte = '\n';
        (*idx)++;
        return true;
    case 'r':
        *out_byte = '\r';
        (*idx)++;
        return true;
    case 't':
        *out_byte = '\t';
        (*idx)++;
        return true;
    case 'v':
        *out_byte = '\v';
        (*idx)++;
        return true;
    case 'x': {
        (*idx)++;
        int h1 = (*idx < len) ? re_hex_val((unsigned char)pat[*idx]) : -1;
        if (h1 >= 0) {
            (*idx)++;
            unsigned val = (unsigned)h1;
            int h2 = (*idx < len) ? re_hex_val((unsigned char)pat[*idx]) : -1;
            if (h2 >= 0) {
                (*idx)++;
                val = (val << 4) | (unsigned)h2;
            }
            *out_byte = (uint8_t)(val & 0xFFu);
        } else {
            *out_byte = (uint8_t)'x';
        }
        return true;
    }
    case '0':
    case '1':
    case '2':
    case '3':
    case '4':
    case '5':
    case '6':
    case '7': {
        unsigned val = 0;
        for (int k = 0; k < 3 && *idx < len; ++k) {
            char d = pat[*idx];
            if (d < '0' || d > '7') {
                break;
            }
            val = (val << 3) | (unsigned)(d - '0');
            (*idx)++;
        }
        *out_byte = (uint8_t)(val & 0xFFu);
        return true;
    }
    default:
        *out_byte = (uint8_t)c;
        (*idx)++;
        return true;
    }
}

// Returns true if `pat` is a non-empty pure literal (no unescaped ERE metachars).
// Writes the unescaped literal bytes into `out`.
static bool try_extract_literal(const char *pat, size_t len, cawk_buf_t *out) {
    if (len == 0) {
        return false;
    }
    out->len = 0;
    if (!cawk_buf_reserve(out, len)) {
        return false;
    }
    size_t i = 0;
    while (i < len) {
        char c = pat[i];
        if (is_ere_meta(c)) {
            return false;
        }
        if (c == '\\') {
            ++i;
            if (i >= len) {
                return false; // trailing lone backslash -> syntax error
            }
            uint8_t b = 0;
            if (!decode_awk_escape(pat, len, &i, &b)) {
                return false;
            }
            if (!cawk_buf_append_ch(out, (char)b)) {
                return false;
            }
        } else {
            if (!cawk_buf_append_ch(out, c)) {
                return false;
            }
            ++i;
        }
    }
    return out->len > 0;
}

static bool emit_escaped_byte(cawk_buf_t *out, uint8_t b, bool for_pcre2) {
    if (for_pcre2) {
        static const char HEX[] = "0123456789abcdef";
        char seq[4] = {'\\', 'x', HEX[(b >> 4) & 0xFu], HEX[b & 0xFu]};
        return cawk_buf_append(out, seq, 4);
    }
    if (is_ere_meta((char)b) || b == '\\') {
        char pair[2] = {'\\', (char)b};
        return cawk_buf_append(out, pair, 2);
    }
    return cawk_buf_append_ch(out, (char)b);
}

static bool emit_bracket_byte(cawk_buf_t *out, uint8_t b, bool for_pcre2) {
    if (for_pcre2) {
        static const char HEX[] = "0123456789abcdef";
        char seq[4] = {'\\', 'x', HEX[(b >> 4) & 0xFu], HEX[b & 0xFu]};
        return cawk_buf_append(out, seq, 4);
    }
    return cawk_buf_append_ch(out, (char)b);
}

static bool parse_bracket_single_byte(const char *pat, size_t len, size_t *idx, uint8_t *out_b) {
    if (*idx >= len) {
        return false;
    }
    if (pat[*idx] == '\\' && *idx + 1 < len) {
        (*idx)++;
        return decode_awk_escape(pat, len, idx, out_b);
    }
    *out_b = (uint8_t)pat[(*idx)++];
    return true;
}

static bool translate_bracket_class(const char *pat, size_t len, size_t *idx, bool for_pcre2,
                                    cawk_buf_t *out, char *err_buf, size_t err_cap) {
    size_t i = *idx + 1; // skip '['
    bool negated = false;
    if (i < len && pat[i] == '^') {
        negated = true;
        ++i;
    }
    size_t first = i;

    cawk_buf_t body;
    cawk_buf_init(&body);
    size_t item_count = 0;
    bool closed = false;

    while (i < len) {
        char c = pat[i];
        if (c == ']' && i > first) {
            ++i;
            closed = true;
            break;
        }
        // POSIX character class [:...:], collating symbol [....], equivalence class [=...=]
        if (c == '[' && i + 1 < len &&
            (pat[i + 1] == ':' || pat[i + 1] == '.' || pat[i + 1] == '=')) {
            char delim = pat[i + 1];
            size_t j = i + 2;
            while (j + 1 < len && !(pat[j] == delim && pat[j + 1] == ']')) {
                ++j;
            }
            if (j + 1 < len) {
                if (!cawk_buf_append(&body, pat + i, (j + 2) - i)) {
                    cawk_buf_destroy(&body);
                    set_err(err_buf, err_cap, "out of memory translating regex");
                    return false;
                }
                item_count++;
                i = j + 2;
                continue;
            }
        }

        uint8_t b1 = 0;
        if (!parse_bracket_single_byte(pat, len, &i, &b1)) {
            break;
        }

        // Check for range `b1 - b2` (where '-' is not followed by ']' or POSIX class)
        if (i < len && pat[i] == '-' && i + 1 < len && pat[i + 1] != ']') {
            bool next_is_posix = (pat[i + 1] == '[' && i + 2 < len &&
                                  (pat[i + 2] == ':' || pat[i + 2] == '.' || pat[i + 2] == '='));
            if (!next_is_posix) {
                size_t save_i = i + 1;
                uint8_t b2 = 0;
                if (parse_bracket_single_byte(pat, len, &save_i, &b2)) {
                    i = save_i;
                    if (b1 <= b2) {
                        if (!emit_bracket_byte(&body, b1, for_pcre2) ||
                            !cawk_buf_append_ch(&body, '-') ||
                            !emit_bracket_byte(&body, b2, for_pcre2)) {
                            cawk_buf_destroy(&body);
                            set_err(err_buf, err_cap, "out of memory translating regex");
                            return false;
                        }
                        item_count++;
                    }
                    // Out-of-order range (b1 > b2): AWK/onetrueawk drops it cleanly!
                    continue;
                }
            }
        }

        if (!emit_bracket_byte(&body, b1, for_pcre2)) {
            cawk_buf_destroy(&body);
            set_err(err_buf, err_cap, "out of memory translating regex");
            return false;
        }
        item_count++;
    }

    if (!closed) {
        cawk_buf_destroy(&body);
        set_err(err_buf, err_cap, "nonterminated character class");
        return false;
    }

    bool ok = true;
    if (item_count == 0) {
        // Empty positive class (e.g. [z-a]) matches empty string in onetrueawk (T.re);
        // empty negated class ([^z-a]) matches any byte.
        if (!negated) {
            ok = cawk_buf_append(out, for_pcre2 ? "(?:)" : "()", for_pcre2 ? 4 : 2);
        } else {
            ok = cawk_buf_append(out, for_pcre2 ? "[\\x00-\\xff]" : ".", for_pcre2 ? 11 : 1);
        }
    } else {
        ok = cawk_buf_append_ch(out, '[');
        if (ok && negated) {
            ok = cawk_buf_append_ch(out, '^');
        }
        if (ok && body.len > 0) {
            ok = cawk_buf_append(out, body.data, body.len);
        }
        if (ok) {
            ok = cawk_buf_append_ch(out, ']');
        }
    }
    cawk_buf_destroy(&body);
    if (!ok) {
        set_err(err_buf, err_cap, "out of memory translating regex");
        return false;
    }
    *idx = i;
    return true;
}

static bool is_valid_interval(const char *pat, size_t len, size_t start, size_t *out_end) {
    size_t j = start + 1; // skip '{'
    if (j >= len || pat[j] < '0' || pat[j] > '9') {
        return false;
    }
    while (j < len && pat[j] >= '0' && pat[j] <= '9') {
        ++j;
    }
    if (j < len && pat[j] == ',') {
        ++j;
        while (j < len && pat[j] >= '0' && pat[j] <= '9') {
            ++j;
        }
    }
    if (j < len && pat[j] == '}') {
        *out_end = j + 1;
        return true;
    }
    return false;
}

static bool wrap_non_capturing(cawk_buf_t *out, size_t start_off) {
    if (!cawk_buf_reserve(out, 4)) {
        return false;
    }
    size_t tail_len = out->len - start_off;
    memmove(out->data + start_off + 3, out->data + start_off, tail_len);
    out->data[start_off] = '(';
    out->data[start_off + 1] = '?';
    out->data[start_off + 2] = ':';
    out->len += 3;
    out->data[out->len++] = ')';
    out->data[out->len] = '\0';
    return true;
}

// Translate AWK ERE escapes (\a, \b, \f, \n, \r, \t, \v, \ddd, \xHH, \/, etc.),
// out-of-order character class ranges, unmatched ')', and chained interval quantifiers.
static bool translate_awk_ere(const char *pat, size_t len, bool for_pcre2, cawk_buf_t *out,
                              char *err_buf, size_t err_cap) {
    out->len = 0;
    if (!cawk_buf_reserve(out, len + 16)) {
        set_err(err_buf, err_cap, "out of memory translating regex");
        return false;
    }

    size_t group_starts[256];
    int paren_depth = 0;
    size_t last_atom_start = 0;
    bool has_last_atom = false;

    size_t i = 0;
    while (i < len) {
        char c = pat[i];

        if (c == '[') {
            last_atom_start = out->len;
            if (!translate_bracket_class(pat, len, &i, for_pcre2, out, err_buf, err_cap)) {
                return false;
            }
            has_last_atom = true;
            continue;
        }

        if (c == '(') {
            if (paren_depth < 256) {
                group_starts[paren_depth] = out->len;
            }
            paren_depth++;
            has_last_atom = false;
            if (!cawk_buf_append_ch(out, '(')) {
                set_err(err_buf, err_cap, "out of memory translating regex");
                return false;
            }
            ++i;
            continue;
        }

        if (c == ')') {
            if (paren_depth > 0) {
                paren_depth--;
                last_atom_start = (paren_depth < 256) ? group_starts[paren_depth] : out->len;
                has_last_atom = true;
                if (!cawk_buf_append_ch(out, ')')) {
                    set_err(err_buf, err_cap, "out of memory translating regex");
                    return false;
                }
            } else {
                // POSIX ERE: unmatched ')' is a literal ')'
                last_atom_start = out->len;
                has_last_atom = true;
                if (!cawk_buf_append(out, "\\)", 2)) {
                    set_err(err_buf, err_cap, "out of memory translating regex");
                    return false;
                }
            }
            ++i;
            continue;
        }

        if (c == '{') {
            size_t iv_end = 0;
            if (has_last_atom && is_valid_interval(pat, len, i, &iv_end)) {
                if (!cawk_buf_append(out, pat + i, iv_end - i)) {
                    set_err(err_buf, err_cap, "out of memory translating regex");
                    return false;
                }
                i = iv_end;
                // In POSIX ERE / onetrueawk (T.int-expr), `ab{0}*c` means `a(?:b{0})*c`.
                if (for_pcre2 && i < len &&
                    (pat[i] == '*' || pat[i] == '+' || pat[i] == '?' || pat[i] == '{')) {
                    if (!wrap_non_capturing(out, last_atom_start)) {
                        set_err(err_buf, err_cap, "out of memory translating regex");
                        return false;
                    }
                }
            } else {
                // Non-interval '{' is literal in POSIX ERE
                last_atom_start = out->len;
                has_last_atom = true;
                if (!cawk_buf_append(out, for_pcre2 ? "\\{" : "{", for_pcre2 ? 2 : 1)) {
                    set_err(err_buf, err_cap, "out of memory translating regex");
                    return false;
                }
                ++i;
            }
            continue;
        }

        if (c == '\\') {
            ++i;
            if (i >= len) {
                if (!cawk_buf_append_ch(out, '\\')) {
                    set_err(err_buf, err_cap, "out of memory translating regex");
                    return false;
                }
                break;
            }
            last_atom_start = out->len;
            has_last_atom = true;
            char nxt = pat[i];
            if (nxt == '\\' || is_ere_meta(nxt)) {
                char pair[2] = {'\\', nxt};
                if (!cawk_buf_append(out, pair, 2)) {
                    set_err(err_buf, err_cap, "out of memory translating regex");
                    return false;
                }
                ++i;
            } else if (nxt == 'a' || nxt == 'b' || nxt == 'f' || nxt == 'n' || nxt == 'r' ||
                       nxt == 't' || nxt == 'v' || nxt == 'x' || (nxt >= '0' && nxt <= '7')) {
                uint8_t b = 0;
                (void)decode_awk_escape(pat, len, &i, &b);
                if (!emit_escaped_byte(out, b, for_pcre2)) {
                    set_err(err_buf, err_cap, "out of memory translating regex");
                    return false;
                }
            } else {
                // In POSIX AWK ERE, \x for non-metachar x is literal x.
                if (!cawk_buf_append_ch(out, nxt)) {
                    set_err(err_buf, err_cap, "out of memory translating regex");
                    return false;
                }
                ++i;
            }
            continue;
        }

        if (for_pcre2 && c == '\0') {
            last_atom_start = out->len;
            has_last_atom = true;
            if (!emit_escaped_byte(out, 0, true)) {
                set_err(err_buf, err_cap, "out of memory translating regex");
                return false;
            }
            ++i;
            continue;
        }

        if (c == '*' || c == '+' || c == '?') {
            if (!cawk_buf_append_ch(out, c)) {
                set_err(err_buf, err_cap, "out of memory translating regex");
                return false;
            }
            ++i;
            if (for_pcre2 && has_last_atom && i < len &&
                (pat[i] == '*' || pat[i] == '+' || pat[i] == '?' || pat[i] == '{')) {
                if (!wrap_non_capturing(out, last_atom_start)) {
                    set_err(err_buf, err_cap, "out of memory translating regex");
                    return false;
                }
            }
            continue;
        }

        if (c == '^' || c == '$' || c == '|') {
            has_last_atom = false;
        } else {
            last_atom_start = out->len;
            has_last_atom = true;
        }
        if (!cawk_buf_append_ch(out, c)) {
            set_err(err_buf, err_cap, "out of memory translating regex");
            return false;
        }
        ++i;
    }

    return cawk_buf_reserve(out, 0);
}

#if defined(CAWK_HAVE_PCRE2) && CAWK_HAVE_PCRE2
// Return true if an ERE pattern contains an unescaped alternation '|' outside bracket expressions.
// PCRE2 uses Perl leftmost-first alternation, whereas POSIX ERE requires leftmost-longest.
static bool pattern_has_alternation(const char *pat, size_t len) {
    bool in_class = false;
    for (size_t i = 0; i < len; ++i) {
        char c = pat[i];
        if (!in_class) {
            if (c == '\\') {
                if (i + 1 < len) {
                    i++;
                }
                continue;
            }
            if (c == '[') {
                in_class = true;
                if (i + 1 < len && pat[i + 1] == '^') {
                    i++;
                }
                if (i + 1 < len && pat[i + 1] == ']') {
                    i++;
                }
                continue;
            }
            if (c == '|') {
                return true;
            }
        } else {
            if (c == '\\') {
                if (i + 1 < len) {
                    i++;
                }
                continue;
            }
            if (c == '[' && i + 1 < len &&
                (pat[i + 1] == ':' || pat[i + 1] == '.' || pat[i + 1] == '=')) {
                char delim = pat[i + 1];
                i += 2;
                while (i + 1 < len && !(pat[i] == delim && pat[i + 1] == ']')) {
                    i++;
                }
                if (i + 1 < len) {
                    i++;
                }
                continue;
            }
            if (c == ']') {
                in_class = false;
            }
        }
    }
    return false;
}
#endif

// ============================================================================
// Compilation & Destruction
// ============================================================================

cawk_regex_t *cawk_regex_compile(const char *pat, size_t len, char *err_buf, size_t err_cap) {
    if (pat == nullptr) {
        pat = "";
        len = 0;
    }

    cawk_regex_t *re = (cawk_regex_t *)calloc(1, sizeof(cawk_regex_t));
    if (CAWK_UNLIKELY(re == nullptr)) {
        set_err(err_buf, err_cap, "out of memory compiling regex");
        return nullptr;
    }

    // 1. Empty pattern fast path (matches empty string at every offset)
    if (len == 0) {
        re->kind = CAWK_RE_EMPTY;
        return re;
    }

    // 2. Pure-literal SIMD fast path (no unescaped ERE metacharacters)
    cawk_buf_t tmp;
    cawk_buf_init(&tmp);
    if (try_extract_literal(pat, len, &tmp)) {
        re->kind = CAWK_RE_LIT;
        re->lit_buf = tmp.data; // transfer ownership
        cawk_lit_finder_init(&re->lit, re->lit_buf, tmp.len);
        return re;
    }

    // 3. PCRE2 JIT path (lazy dlopen or static)
#if defined(CAWK_HAVE_PCRE2) && CAWK_HAVE_PCRE2
    if (pcre2_ensure_loaded()) {
        if (!translate_awk_ere(pat, len, true, &tmp, err_buf, err_cap)) {
            cawk_buf_destroy(&tmp);
            free(re);
            return nullptr;
        }
        int errcode = 0;
        PCRE2_SIZE erroff = 0;
        // AWK ERE semantics: '.' matches '\n' (DOTALL), '^'/'$' only match string ends
        // (no MULTILINE, plus DOLLAR_ENDONLY), no capture groups needed (NO_AUTO_CAPTURE).
        uint32_t opts = PCRE2_DOTALL | PCRE2_DOLLAR_ENDONLY | PCRE2_NO_AUTO_CAPTURE;
        pcre2_code *code = P2_COMPILE((PCRE2_SPTR)tmp.data, tmp.len, opts, &errcode, &erroff,
                                      nullptr);
        cawk_buf_destroy(&tmp);
        if (code == nullptr) {
            if (err_buf != nullptr && err_cap > 0) {
                PCRE2_UCHAR p2err[256];
                P2_ERRMSG(errcode, p2err, sizeof(p2err));
                (void)snprintf(err_buf, err_cap, "regex error at offset %zu: %s", (size_t)erroff,
                               (const char *)p2err);
            }
            free(re);
            return nullptr;
        }

        bool has_jit = false;
#ifdef CAWK_PCRE2_DLOPEN
        if (P2_JIT_COMPILE != nullptr && P2_JIT_MATCH != nullptr) {
            if (P2_JIT_COMPILE(code, PCRE2_JIT_COMPLETE) == 0) {
                has_jit = true;
            }
        }
#else
        if (P2_JIT_COMPILE(code, PCRE2_JIT_COMPLETE) == 0) {
            has_jit = true;
        }
#endif

        pcre2_match_data *mdata = P2_MD_CREATE(1, nullptr);
        if (mdata == nullptr) {
            P2_CODE_FREE(code);
            free(re);
            set_err(err_buf, err_cap, "out of memory allocating PCRE2 match data");
            return nullptr;
        }

        re->kind = CAWK_RE_PCRE2;
        re->has_jit = has_jit;
        re->p2_code = code;
        re->p2_mdata = mdata;
        atomic_init(&re->p2_mdata_busy, false);

        // If pattern uses alternation '|', also compile a POSIX ERE engine so offset-producing
        // operations (match/sub/gsub/split/FS/RS) enforce exact POSIX leftmost-longest matching,
        // while boolean cawk_regex_test() keeps full PCRE2 JIT speed.
        if (pattern_has_alternation(pat, len)) {
            cawk_buf_t ptmp;
            cawk_buf_init(&ptmp);
            if (translate_awk_ere(pat, len, false, &ptmp, nullptr, 0)) {
                const char *ps = ptmp.data != nullptr ? ptmp.data : "";
                if (memchr(ps, '\0', ptmp.len) == nullptr &&
                    regcomp(&re->posix_re, ps, REG_EXTENDED) == 0) {
                    re->has_posix_ll = true;
                }
            }
            cawk_buf_destroy(&ptmp);
        }
        return re;
    }
#endif

    // 4. POSIX <regex.h> REG_EXTENDED fallback
    if (!translate_awk_ere(pat, len, false, &tmp, err_buf, err_cap)) {
        cawk_buf_destroy(&tmp);
        free(re);
        return nullptr;
    }
    int rc = regcomp(&re->posix_re, tmp.data != nullptr ? tmp.data : "", REG_EXTENDED);
    cawk_buf_destroy(&tmp);
    if (rc != 0) {
        if (err_buf != nullptr && err_cap > 0) {
            regerror(rc, &re->posix_re, err_buf, err_cap);
        }
        free(re);
        return nullptr;
    }
    re->kind = CAWK_RE_POSIX;
    return re;
}

void cawk_regex_destroy(cawk_regex_t *re) {
    if (re == nullptr) {
        return;
    }
    switch (re->kind) {
    case CAWK_RE_EMPTY:
        break;
    case CAWK_RE_LIT:
        free(re->lit_buf);
        break;
#if defined(CAWK_HAVE_PCRE2) && CAWK_HAVE_PCRE2
    case CAWK_RE_PCRE2:
        if (re->has_posix_ll) {
            regfree(&re->posix_re);
        }
        if (re->p2_mdata != nullptr) {
            P2_MD_FREE(re->p2_mdata);
        }
        if (re->p2_code != nullptr) {
            P2_CODE_FREE(re->p2_code);
        }
        break;
#endif
    case CAWK_RE_POSIX:
        regfree(&re->posix_re);
        break;
    }
    free(re);
}

// ============================================================================
// Matching & Searching
// ============================================================================

bool cawk_regex_is_literal(const cawk_regex_t *re, const cawk_lit_finder_t **out_lit) {
    if (re != nullptr && re->kind == CAWK_RE_LIT && re->lit.len > 0) {
        if (out_lit != nullptr) {
            *out_lit = &re->lit;
        }
        return true;
    }
    return false;
}

bool cawk_regex_find_opts(const cawk_regex_t *re, const char *str, size_t len, size_t from,
                          bool notbol, size_t *out_start, size_t *out_end) {
    if (CAWK_UNLIKELY(re == nullptr || from > len)) {
        return false;
    }
    if (str == nullptr) {
        str = "";
    }

    switch (re->kind) {
    case CAWK_RE_EMPTY:
        if (out_start != nullptr) {
            *out_start = from;
        }
        if (out_end != nullptr) {
            *out_end = from;
        }
        return true;

    case CAWK_RE_LIT: {
        const char *hit = cawk_simd_find_lit(&re->lit, str + from, len - from);
        if (hit == nullptr) {
            return false;
        }
        size_t s = (size_t)(hit - str);
        if (out_start != nullptr) {
            *out_start = s;
        }
        if (out_end != nullptr) {
            *out_end = s + re->lit.len;
        }
        return true;
    }

#if defined(CAWK_HAVE_PCRE2) && CAWK_HAVE_PCRE2
    case CAWK_RE_PCRE2: {
        // For alternation patterns when match offsets are requested, use POSIX regexec
        // for exact POSIX ERE leftmost-longest semantics.
        if (CAWK_UNLIKELY(re->has_posix_ll && (out_start != nullptr || out_end != nullptr))) {
#ifndef REG_STARTEND
            if (memchr(str + from, '\0', len - from) == nullptr)
#endif
            {
                goto do_posix_match;
            }
        }
        // Lock-free reuse of embedded match_data on uncontended hot path;
        // allocate temporary match_data only if shared concurrently across threads.
        cawk_regex_t *mre = (cawk_regex_t *)(uintptr_t)re;
        bool own_temp = atomic_exchange_explicit(&mre->p2_mdata_busy, true, memory_order_acquire);
        pcre2_match_data *md = own_temp ? P2_MD_CREATE(1, nullptr) : mre->p2_mdata;
        if (CAWK_UNLIKELY(md == nullptr)) {
            return false;
        }

        uint32_t mopts = notbol ? PCRE2_NOTBOL : 0;
        pcre2_match_context *mctx = pcre2_get_mctx();
        int rc;
        if (CAWK_LIKELY(re->has_jit)) {
            rc = P2_JIT_MATCH(re->p2_code, (PCRE2_SPTR)str, len, from, mopts, md, mctx);
            if (CAWK_UNLIKELY(rc == PCRE2_ERROR_JIT_STACKLIMIT)) {
                rc = P2_MATCH(re->p2_code, (PCRE2_SPTR)str, len, from, mopts, md, mctx);
            }
        } else {
            rc = P2_MATCH(re->p2_code, (PCRE2_SPTR)str, len, from, mopts, md, mctx);
        }

        bool matched = false;
        if (rc >= 0) {
            PCRE2_SIZE *ov = P2_OVECTOR(md);
            if (out_start != nullptr) {
                *out_start = (size_t)ov[0];
            }
            if (out_end != nullptr) {
                *out_end = (size_t)ov[1];
            }
            matched = true;
        }

        if (CAWK_UNLIKELY(own_temp)) {
            P2_MD_FREE(md);
        } else {
            atomic_store_explicit(&mre->p2_mdata_busy, false, memory_order_release);
        }
        return matched;
    }
#endif

    case CAWK_RE_POSIX: {
#if defined(CAWK_HAVE_PCRE2) && CAWK_HAVE_PCRE2
    do_posix_match:;
#endif
        regmatch_t pm;
        int eflags = notbol ? REG_NOTBOL : 0;
#ifdef REG_STARTEND
        pm.rm_so = (regoff_t)from;
        pm.rm_eo = (regoff_t)len;
        int rc = regexec(&re->posix_re, str, 1, &pm, eflags | REG_STARTEND);
        if (rc != 0) {
            return false;
        }
        if (out_start != nullptr) {
            *out_start = (size_t)pm.rm_so;
        }
        if (out_end != nullptr) {
            *out_end = (size_t)pm.rm_eo;
        }
        return true;
#else
        size_t rem = len - from;
        char stack_buf[256];
        char *buf = stack_buf;
        if (rem >= sizeof(stack_buf)) {
            buf = (char *)malloc(rem + 1);
            if (buf == nullptr) {
                return false;
            }
        }
        if (rem > 0) {
            memcpy(buf, str + from, rem);
        }
        buf[rem] = '\0';
        int rc = regexec(&re->posix_re, buf, 1, &pm, eflags);
        if (buf != stack_buf) {
            free(buf);
        }
        if (rc != 0) {
            return false;
        }
        if (out_start != nullptr) {
            *out_start = from + (size_t)pm.rm_so;
        }
        if (out_end != nullptr) {
            *out_end = from + (size_t)pm.rm_eo;
        }
        return true;
#endif
    }
    }

    return false;
}

bool cawk_regex_find(const cawk_regex_t *re, const char *str, size_t len, size_t from,
                     size_t *out_start, size_t *out_end) {
    return cawk_regex_find_opts(re, str, len, from, from > 0, out_start, out_end);
}

bool cawk_regex_test(const cawk_regex_t *re, const char *str, size_t len) {
    if (CAWK_UNLIKELY(re == nullptr)) {
        return false;
    }
    if (re->kind == CAWK_RE_LIT) {
        return cawk_simd_find_lit(&re->lit, str != nullptr ? str : "", len) != nullptr;
    }
    if (re->kind == CAWK_RE_EMPTY) {
        return true;
    }
    return cawk_regex_find(re, str, len, 0, nullptr, nullptr);
}

// ============================================================================
// sub() / gsub() with Bulk-memcpy Fast Path & POSIX/Traditional Escaping
// ============================================================================

static bool sub_append(cawk_buf_t *dst, const char *s, size_t n, size_t max_out_bytes) {
    if (n == 0) {
        return true;
    }
    size_t need = 0;
    if (ckd_add(&need, dst->len, n) || (max_out_bytes > 0 && need > max_out_bytes)) {
        return false;
    }
    return cawk_buf_append(dst, s, n);
}

static bool sub_append_ch(cawk_buf_t *dst, char c, size_t max_out_bytes) {
    if (max_out_bytes > 0 && dst->len >= max_out_bytes) {
        return false;
    }
    return cawk_buf_append_ch(dst, c);
}

static bool append_replacement(cawk_buf_t *dst, const char *repl, size_t repl_len,
                               const char *match_ptr, size_t match_len, bool simple_repl,
                               bool posix_mode, size_t max_out_bytes) {
    if (CAWK_LIKELY(simple_repl)) {
        return sub_append(dst, repl, repl_len, max_out_bytes);
    }

    size_t i = 0;
    while (i < repl_len) {
        // Bulk copy runs of ordinary bytes until next '&' or '\\'
        size_t run_start = i;
        while (i < repl_len && repl[i] != '&' && repl[i] != '\\') {
            ++i;
        }
        if (i > run_start && !sub_append(dst, repl + run_start, i - run_start, max_out_bytes)) {
            return false;
        }
        if (i >= repl_len) {
            break;
        }
        if (repl[i] == '&') {
            if (match_len > 0 && !sub_append(dst, match_ptr, match_len, max_out_bytes)) {
                return false;
            }
            ++i;
        } else {
            // repl[i] == '\\': count consecutive backslashes
            size_t bs = 0;
            while (i + bs < repl_len && repl[i + bs] == '\\') {
                ++bs;
            }
            if (i + bs < repl_len && repl[i + bs] == '&') {
                // POSIX/onetrueawk/gawk rule for backslashes immediately preceding '&':
                // \& -> &, \\& -> \<match>, \\\& -> \&, \\\\& -> \\<match>, etc.
                for (size_t k = 0; k < bs / 2; ++k) {
                    if (!sub_append_ch(dst, '\\', max_out_bytes)) {
                        return false;
                    }
                }
                if ((bs & 1u) != 0) {
                    if (!sub_append_ch(dst, '&', max_out_bytes)) {
                        return false;
                    }
                    i += bs + 1;
                } else {
                    i += bs; // leave '&' to expand to matched text next iteration
                }
            } else if (posix_mode) {
                for (size_t k = 0; k < (bs + 1) / 2; ++k) {
                    if (!sub_append_ch(dst, '\\', max_out_bytes)) {
                        return false;
                    }
                }
                i += bs;
            } else {
                // Backslashes not preceding '&' are emitted verbatim (T.gawk backgsub2)
                if (!sub_append(dst, repl + i, bs, max_out_bytes)) {
                    return false;
                }
                i += bs;
            }
        }
    }
    return true;
}

uint64_t cawk_regex_sub_checked(const cawk_regex_t *re, const char *src, size_t src_len,
                                const char *repl, size_t repl_len, bool global, bool posix_mode,
                                cawk_buf_t *dst, size_t max_out_bytes, bool *out_limit_hit) {
    if (out_limit_hit != nullptr) {
        *out_limit_hit = false;
    }
    dst->len = 0;
    if (src == nullptr) {
        src = "";
        src_len = 0;
    }
    if (repl == nullptr) {
        repl = "";
        repl_len = 0;
    }
    if (CAWK_UNLIKELY(re == nullptr)) {
        if (!sub_append(dst, src, src_len, max_out_bytes) && out_limit_hit != nullptr) {
            *out_limit_hit = true;
        }
        return 0;
    }

    bool simple_repl = (repl_len == 0) || (cawk_simd_memchr(repl, '&', repl_len) == nullptr &&
                                           cawk_simd_memchr(repl, '\\', repl_len) == nullptr);

    // Ultra-fast SIMD literal path (e.g., gsub("foo", "bar"))
    if (re->kind == CAWK_RE_LIT) {
        const size_t nlen = re->lit.len;
        const char *hit = cawk_simd_find_lit(&re->lit, src, src_len);
        if (hit == nullptr) {
            if (!sub_append(dst, src, src_len, max_out_bytes) && out_limit_hit != nullptr) {
                *out_limit_hit = true;
            }
            return 0;
        }
        size_t est = src_len + (repl_len > nlen ? (repl_len - nlen) : 0);
        if (max_out_bytes == 0 || est <= max_out_bytes) {
            (void)cawk_buf_reserve(dst, est);
        }
        uint64_t count = 0;
        size_t pos = 0;
        do {
            size_t ms = (size_t)(hit - src);
            if (ms > pos && !sub_append(dst, src + pos, ms - pos, max_out_bytes)) {
                if (out_limit_hit != nullptr) *out_limit_hit = true;
                return 0;
            }
            if (!append_replacement(dst, repl, repl_len, src + ms, nlen, simple_repl, posix_mode,
                                    max_out_bytes)) {
                if (out_limit_hit != nullptr) *out_limit_hit = true;
                return 0;
            }
            count++;
            pos = ms + nlen;
            if (!global) {
                break;
            }
            hit = cawk_simd_find_lit(&re->lit, src + pos, src_len - pos);
        } while (hit != nullptr);

        if (pos < src_len) {
            if (!sub_append(dst, src + pos, src_len - pos, max_out_bytes)) {
                if (out_limit_hit != nullptr) *out_limit_hit = true;
                return 0;
            }
        } else if (dst->data == nullptr) {
            (void)cawk_buf_append(dst, "", 0);
        }
        return count;
    }

    // General regex path (handles zero-length matches safely without infinite loops)
    uint64_t count = 0;
    size_t pos = 0;
    bool prev_nonempty = false;

    for (;;) {
        size_t ms = 0;
        size_t me = 0;
        if (!cawk_regex_find(re, src, src_len, pos, &ms, &me)) {
            break;
        }

        // Standard AWK/POSIX gsub rule: skip an empty match immediately following a non-empty match
        if (prev_nonempty && ms == pos && me == pos) {
            if (pos < src_len) {
                if (!sub_append_ch(dst, src[pos], max_out_bytes)) {
                    if (out_limit_hit != nullptr) *out_limit_hit = true;
                    return 0;
                }
                pos++;
                prev_nonempty = false;
                continue;
            }
            break;
        }

        if (ms > pos && !sub_append(dst, src + pos, ms - pos, max_out_bytes)) {
            if (out_limit_hit != nullptr) *out_limit_hit = true;
            return 0;
        }
        if (!append_replacement(dst, repl, repl_len, src + ms, me - ms, simple_repl, posix_mode,
                                max_out_bytes)) {
            if (out_limit_hit != nullptr) *out_limit_hit = true;
            return 0;
        }
        count++;
        pos = me;

        if (!global) {
            break;
        }

        if (me > ms) {
            prev_nonempty = true;
        } else {
            prev_nonempty = false;
            if (pos < src_len) {
                if (!sub_append_ch(dst, src[pos], max_out_bytes)) {
                    if (out_limit_hit != nullptr) *out_limit_hit = true;
                    return 0;
                }
                pos++;
            } else {
                break;
            }
        }
    }

    if (pos < src_len) {
        if (!sub_append(dst, src + pos, src_len - pos, max_out_bytes)) {
            if (out_limit_hit != nullptr) *out_limit_hit = true;
            return 0;
        }
    } else if (dst->data == nullptr) {
        (void)cawk_buf_append(dst, "", 0);
    }
    return count;
}

uint64_t cawk_regex_sub(const cawk_regex_t *re, const char *src, size_t src_len, const char *repl,
                        size_t repl_len, bool global, bool posix_mode, cawk_buf_t *dst) {
    return cawk_regex_sub_checked(re, src, src_len, repl, repl_len, global, posix_mode, dst,
                                  CAWK_MAX_STRING_BYTES, nullptr);
}

// ============================================================================
// 64-Slot Set-Associative LRU Regex Cache (16 sets x 4 ways)
// ============================================================================

constexpr size_t CAWK_RE_CACHE_SETS = 16;
constexpr size_t CAWK_RE_CACHE_WAYS = 4;
constexpr size_t CAWK_RE_CACHE_SLOTS = CAWK_RE_CACHE_SETS * CAWK_RE_CACHE_WAYS;

typedef struct {
    char *pat;
    size_t len;
    uint64_t hash;
    uint64_t last_used;
    cawk_regex_t *re;
} cawk_re_cache_slot_t;

struct cawk_regex_cache {
    uint64_t clock;
    cawk_re_cache_slot_t slots[CAWK_RE_CACHE_SLOTS];
};

cawk_regex_cache_t *cawk_regex_cache_new(void) {
    return (cawk_regex_cache_t *)calloc(1, sizeof(cawk_regex_cache_t));
}

void cawk_regex_cache_destroy(cawk_regex_cache_t *cache) {
    if (cache == nullptr) {
        return;
    }
    for (size_t i = 0; i < CAWK_RE_CACHE_SLOTS; ++i) {
        free(cache->slots[i].pat);
        cawk_regex_destroy(cache->slots[i].re);
    }
    free(cache);
}

const cawk_regex_t *cawk_regex_cache_get(cawk_regex_cache_t *cache, const char *pat, size_t len,
                                         char *err_buf, size_t err_cap) {
    if (CAWK_UNLIKELY(cache == nullptr)) {
        set_err(err_buf, err_cap, "null regex cache");
        return nullptr;
    }
    if (pat == nullptr) {
        pat = "";
        len = 0;
    }

    uint64_t h = cawk_hash_bytes(pat, len);
    size_t base = (size_t)(h & (CAWK_RE_CACHE_SETS - 1u)) * CAWK_RE_CACHE_WAYS;

    size_t victim = base;
    uint64_t oldest = UINT64_MAX;
    for (size_t w = 0; w < CAWK_RE_CACHE_WAYS; ++w) {
        cawk_re_cache_slot_t *s = &cache->slots[base + w];
        if (s->re != nullptr && s->hash == h && s->len == len &&
            (len == 0 || memcmp(s->pat, pat, len) == 0)) {
            s->last_used = ++cache->clock;
            return s->re;
        }
        if (s->re == nullptr) {
            victim = base + w;
            oldest = 0;
        } else if (oldest != 0 && s->last_used < oldest) {
            oldest = s->last_used;
            victim = base + w;
        }
    }

    cawk_regex_t *re = cawk_regex_compile(pat, len, err_buf, err_cap);
    if (re == nullptr) {
        return nullptr;
    }

    char *pat_copy = nullptr;
    if (len > 0) {
        pat_copy = (char *)malloc(len);
        if (CAWK_UNLIKELY(pat_copy == nullptr)) {
            cawk_regex_destroy(re);
            set_err(err_buf, err_cap, "out of memory caching regex pattern");
            return nullptr;
        }
        memcpy(pat_copy, pat, len);
    }

    cawk_re_cache_slot_t *dst = &cache->slots[victim];
    free(dst->pat);
    cawk_regex_destroy(dst->re);
    dst->pat = pat_copy;
    dst->len = len;
    dst->hash = h;
    dst->last_used = ++cache->clock;
    dst->re = re;
    return re;
}
