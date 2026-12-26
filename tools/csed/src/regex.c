#include "csed.h"

#include <pthread.h>
#include <regex.h>
#include <stdio.h>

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
    // Mandatory literal prefilter (for PCRE2 / POSIX regexes; lowercase if icase)
    char *prefilter;
    size_t prefilter_len;
    bool prefilter_is_prefix;
    bool has_bol_anchor;
    bool has_eol_anchor;
#if defined(AGENTIC_HAVE_PCRE2) && AGENTIC_HAVE_PCRE2
    pcre2_code *p2_code;
    pcre2_match_data *p2_mdata;
    bool p2_jit;
#endif
    regex_t *posix_re;
};

struct csed_re_ctx {
#if defined(AGENTIC_HAVE_PCRE2) && AGENTIC_HAVE_PCRE2
    pcre2_match_data *p2_mdata;
#else
    int dummy;
#endif
};

// ============================================================================
// SIMD Case-Insensitive Literal Search (NEON / SSE2 / Scalar)
// ============================================================================

AG_INLINE unsigned char csed_ascii_lower(unsigned char c) {
    return (c >= 'A' && c <= 'Z') ? (unsigned char)(c | 0x20u) : c;
}

static bool memeq_ci_lower(const char *hay, const char *needle_lower, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        if (csed_ascii_lower((unsigned char)hay[i]) != (unsigned char)needle_lower[i]) {
            return false;
        }
    }
    return true;
}

const char *csed_find_lit_ci(const char *hay, size_t hlen, const char *needle_lower, size_t nlen) {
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
        if (csed_ascii_lower((unsigned char)hay[i]) == first_lo &&
            csed_ascii_lower((unsigned char)hay[i + nlen - 1]) == last_lo &&
            memeq_ci_lower(hay + i, needle_lower, nlen)) {
            return hay + i;
        }
    }
    return nullptr;
}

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
// Mandatory Literal Prefilter Extractor (on PCRE2-normalized pattern)
// ============================================================================

static bool is_pure_ascii(const char *s, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        if ((unsigned char)s[i] >= 0x80u) return false;
    }
    return true;
}

#if defined(AGENTIC_HAVE_PCRE2) && AGENTIC_HAVE_PCRE2

typedef struct {
    char best_lit[64];
    size_t best_len;
    bool best_is_prefix;
    bool has_bol_anchor;
    bool has_eol_anchor;
} p2_prefilter_t;

static bool pf_is_meta(char c) {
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

static size_t pf_skip_bracket(const char *pat, size_t len, size_t start) {
    size_t i = start + 1;
    if (i < len && pat[i] == '^') i++;
    if (i < len && pat[i] == ']') i++;
    while (i < len) {
        char c = pat[i];
        if (c == ']') return i + 1;
        if (c == '[' && i + 1 < len &&
            (pat[i + 1] == ':' || pat[i + 1] == '.' || pat[i + 1] == '=')) {
            char kind = pat[i + 1];
            size_t j = i + 2;
            while (j + 1 < len && !(pat[j] == kind && pat[j + 1] == ']')) j++;
            if (j + 1 < len) {
                i = j + 2;
                continue;
            }
        }
        if (c == '\\' && i + 1 < len) {
            i += 2;
            continue;
        }
        i++;
    }
    return len;
}

static size_t pf_find_rparen(const char *pat, size_t len, size_t open_pos, bool *has_alt) {
    int depth = 0;
    *has_alt = false;
    for (size_t i = open_pos; i < len; ++i) {
        char c = pat[i];
        if (c == '\\' && i + 1 < len) {
            i++;
            continue;
        }
        if (c == '[') {
            size_t end = pf_skip_bracket(pat, len, i);
            i = end > 0 ? end - 1 : i;
            continue;
        }
        if (c == '(') depth++;
        else if (c == ')') {
            depth--;
            if (depth == 0) return i;
        } else if (c == '|' && depth == 1) {
            *has_alt = true;
        }
    }
    return len;
}

static size_t pf_parse_quant(const char *pat, size_t len, size_t pos, bool *is_opt, bool *is_rep) {
    *is_opt = false;
    *is_rep = false;
    if (pos >= len) return pos;
    char q = pat[pos];
    if (q == '?' || q == '*') {
        *is_opt = true;
        *is_rep = true;
        pos++;
        if (pos < len && (pat[pos] == '?' || pat[pos] == '+')) pos++;
        return pos;
    }
    if (q == '+') {
        *is_opt = false;
        *is_rep = true;
        pos++;
        if (pos < len && (pat[pos] == '?' || pat[pos] == '+')) pos++;
        return pos;
    }
    if (q == '{') {
        size_t j = pos + 1;
        if (j < len && pat[j] >= '0' && pat[j] <= '9') {
            uint64_t min_v = 0;
            while (j < len && pat[j] >= '0' && pat[j] <= '9') {
                if (min_v < 1000000ULL) min_v = min_v * 10ULL + (uint64_t)(pat[j] - '0');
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
                        if (max_v < 1000000ULL) max_v = max_v * 10ULL + (uint64_t)(pat[j] - '0');
                        j++;
                    }
                } else {
                    has_max = false;
                }
            }
            if (j < len && pat[j] == '}') {
                *is_opt = (min_v == 0);
                *is_rep = has_comma ? (!has_max || max_v != 1 || min_v != 1) : (min_v != 1);
                j++;
                if (j < len && (pat[j] == '?' || pat[j] == '+')) j++;
                return j;
            }
        }
    }
    return pos;
}

static void pf_consider(p2_prefilter_t *pf, const char *cur, size_t cur_len, bool cur_is_prefix) {
    if (cur_len == 0) return;
    if (pf->best_len == 0 || cur_len > pf->best_len ||
        (cur_is_prefix && !pf->best_is_prefix && cur_len >= 2 && cur_len + 2 > pf->best_len)) {
        size_t n = cur_len > sizeof(pf->best_lit) ? sizeof(pf->best_lit) : cur_len;
        memcpy(pf->best_lit, cur, n);
        pf->best_len = n;
        pf->best_is_prefix = cur_is_prefix;
    }
}

static void pf_walk(const char *pat, size_t start, size_t end, bool icase, p2_prefilter_t *pf,
                    char *cur, size_t *cur_len, bool *cur_is_prefix, bool *at_start, int depth) {
    if (depth > 8) return;
    size_t i = start;
    while (i < end) {
        char c = pat[i];
        if (c == '^') {
            pf->has_bol_anchor = true;
            pf_consider(pf, cur, *cur_len, *cur_is_prefix);
            *cur_len = 0;
            *at_start = false;
            i++;
            continue;
        }
        if (c == '$') {
            pf->has_eol_anchor = true;
            pf_consider(pf, cur, *cur_len, *cur_is_prefix);
            *cur_len = 0;
            *at_start = false;
            i++;
            continue;
        }
        if (c == '[') {
            pf_consider(pf, cur, *cur_len, *cur_is_prefix);
            *cur_len = 0;
            *at_start = false;
            size_t bend = pf_skip_bracket(pat, end, i);
            bool opt = false, rep = false;
            i = pf_parse_quant(pat, end, bend, &opt, &rep);
            continue;
        }
        if (c == '(') {
            bool has_alt = false;
            size_t rp = pf_find_rparen(pat, end, i, &has_alt);
            if (rp >= end) {
                pf_consider(pf, cur, *cur_len, *cur_is_prefix);
                *cur_len = 0;
                return;
            }
            bool opt = false, rep = false;
            size_t after_q = pf_parse_quant(pat, end, rp + 1, &opt, &rep);
            size_t bstart = i + 1;
            bool can_rec = !opt && !has_alt;
            if (bstart < rp && pat[bstart] == '?') {
                if (bstart + 1 < rp && pat[bstart + 1] == ':') {
                    bstart += 2;
                } else {
                    if (bstart + 1 < rp && (pat[bstart + 1] == '=' || pat[bstart + 1] == '!')) {
                        pf->has_eol_anchor = true;
                    } else if (bstart + 2 < rp && pat[bstart + 1] == '<' &&
                               (pat[bstart + 2] == '=' || pat[bstart + 2] == '!')) {
                        pf->has_bol_anchor = true;
                    }
                    can_rec = false;
                }
            }
            if (can_rec) {
                pf_walk(pat, bstart, rp, icase, pf, cur, cur_len, cur_is_prefix, at_start,
                        depth + 1);
                if (rep) {
                    pf_consider(pf, cur, *cur_len, *cur_is_prefix);
                    *cur_len = 0;
                    *at_start = false;
                }
            } else {
                pf_consider(pf, cur, *cur_len, *cur_is_prefix);
                *cur_len = 0;
                *at_start = false;
            }
            i = after_q;
            continue;
        }
        if (c == '.') {
            pf_consider(pf, cur, *cur_len, *cur_is_prefix);
            *cur_len = 0;
            *at_start = false;
            bool opt = false, rep = false;
            i = pf_parse_quant(pat, end, i + 1, &opt, &rep);
            continue;
        }

        bool is_lit = false;
        char lit_ch = '\0';
        size_t atom_end = i + 1;
        if (c == '\\') {
            if (i + 1 >= end) break;
            char nx = pat[i + 1];
            atom_end = i + 2;
            if (nx == 'b' || nx == 'B') {
                pf->has_bol_anchor = true;
                pf->has_eol_anchor = true;
            } else if (nx == 'n') {
                is_lit = true;
                lit_ch = '\n';
            } else if (nx == 't') {
                is_lit = true;
                lit_ch = '\t';
            } else if (nx == 'r') {
                is_lit = true;
                lit_ch = '\r';
            } else if (pf_is_meta(nx) || nx == '/' || nx == '-' || nx == '_' || nx == '=' ||
                       nx == ':' || nx == ';') {
                is_lit = true;
                lit_ch = nx;
            }
        } else if ((unsigned char)c >= 0x80u) {
            // Treat multi-byte UTF-8 sequence as a single non-literal atom so trailing
            // quantifiers apply to the entire codepoint.
            is_lit = false;
            atom_end = i + 1;
            while (atom_end < end && (((unsigned char)pat[atom_end] & 0xC0u) == 0x80u)) {
                atom_end++;
            }
        } else if (!pf_is_meta(c)) {
            is_lit = true;
            lit_ch = c;
            atom_end = i + 1;
        }

        bool opt = false, rep = false;
        size_t after_q = pf_parse_quant(pat, end, atom_end, &opt, &rep);

        if (is_lit && !opt && (!icase || (unsigned char)lit_ch < 0x80u)) {
            if (*cur_len == 0) {
                *cur_is_prefix = (*at_start && !pf->has_bol_anchor);
            }
            if (*cur_len < sizeof(pf->best_lit)) {
                cur[(*cur_len)++] = lit_ch;
            }
            if (rep) {
                pf_consider(pf, cur, *cur_len, *cur_is_prefix);
                *cur_len = 0;
                *at_start = false;
            }
        } else {
            pf_consider(pf, cur, *cur_len, *cur_is_prefix);
            *cur_len = 0;
            *at_start = false;
        }
        i = after_q;
    }
}

static void extract_pcre2_prefilter(const char *p2pat, size_t len, bool icase, p2_prefilter_t *pf) {
    memset(pf, 0, sizeof(*pf));
    if (len == 0) return;

    // Scan anchors and detect top-level alternation or unsafe PCRE2 inline modifiers
    int depth = 0;
    bool top_alt = false;
    for (size_t i = 0; i < len; ++i) {
        char c = p2pat[i];
        if (c == '\\' && i + 1 < len) {
            char nx = p2pat[i + 1];
            if (nx == 'K' || nx == 'Q') {
                return;
            }
            if (nx == 'b' || nx == 'B') {
                pf->has_bol_anchor = true;
                pf->has_eol_anchor = true;
            }
            i++;
            continue;
        }
        if (c == '[') {
            size_t bend = pf_skip_bracket(p2pat, len, i);
            i = bend > 0 ? bend - 1 : i;
            continue;
        }
        if (c == '^') pf->has_bol_anchor = true;
        else if (c == '$') pf->has_eol_anchor = true;
        else if (c == '(') {
            if (i + 2 < len && p2pat[i + 1] == '?') {
                char q = p2pat[i + 2];
                bool is_look = (q == '=' || q == '!') ||
                               (q == '<' && i + 3 < len &&
                                (p2pat[i + 3] == '=' || p2pat[i + 3] == '!'));
                if (q != ':' && !is_look) {
                    // Inline modifier (?i)/(?s)/(?m)/(?x) or special PCRE2 group: bail out
                    return;
                }
            }
            depth++;
        } else if (c == ')') {
            if (depth > 0) depth--;
        } else if (c == '|' && depth == 0) {
            top_alt = true;
        }
    }
    if (top_alt) return;

    // Reset anchors for walk (walk also sees them, then OR with full-scan anchors)
    bool full_bol = pf->has_bol_anchor;
    bool full_eol = pf->has_eol_anchor;
    pf->has_bol_anchor = false;
    pf->has_eol_anchor = false;

    char cur[64];
    size_t cur_len = 0;
    bool cur_is_prefix = false;
    bool at_start = true;
    pf_walk(p2pat, 0, len, icase, pf, cur, &cur_len, &cur_is_prefix, &at_start, 0);
    pf_consider(pf, cur, cur_len, cur_is_prefix);

    pf->has_bol_anchor |= full_bol;
    pf->has_eol_anchor |= full_eol;
}

static bool store_prefilter(csed_regex_t *re, const p2_prefilter_t *pf, bool icase) {
    re->has_bol_anchor = pf->has_bol_anchor;
    re->has_eol_anchor = pf->has_eol_anchor;
    if (pf->best_len == 0) {
        return true;
    }
    re->prefilter = (char *)malloc(pf->best_len + 1);
    if (re->prefilter == nullptr) {
        return false;
    }
    if (icase) {
        for (size_t i = 0; i < pf->best_len; ++i) {
            re->prefilter[i] = (char)csed_ascii_lower((unsigned char)pf->best_lit[i]);
        }
    } else {
        memcpy(re->prefilter, pf->best_lit, pf->best_len);
    }
    re->prefilter[pf->best_len] = '\0';
    re->prefilter_len = pf->best_len;
    re->prefilter_is_prefix = pf->best_is_prefix;
    return true;
}

#endif // AGENTIC_HAVE_PCRE2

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

    // 1. Pure literal fast path (no dlopen, SIMD CS or ASCII CI search!)
    {
        ag_buf_t lit;
        ag_buf_init(&lit);
        if (try_extract_literal(pat, pat_len, opts.extended, &lit)) {
            if (!opts.icase || is_pure_ascii(lit.data, lit.len)) {
                if (opts.icase) {
                    for (size_t i = 0; i < lit.len; ++i) {
                        lit.data[i] = (char)csed_ascii_lower((unsigned char)lit.data[i]);
                    }
                }
                re->mode = CSED_RE_LITERAL;
                re->lit = lit.data;
                re->lit_len = lit.len;
                return re;
            }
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

        p2_prefilter_t pf;
        extract_pcre2_prefilter(p2pat.data, p2pat.len, opts.icase, &pf);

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
        if (mdata == nullptr || !store_prefilter(re, &pf, opts.icase)) {
            if (mdata != nullptr) P2_MATCH_DATA_FREE(mdata);
            P2_CODE_FREE(code);
            free(re->prefilter);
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
    free(re->prefilter);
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

csed_re_ctx_t *csed_re_ctx_create(const csed_regex_t *re) {
    csed_re_ctx_t *ctx = (csed_re_ctx_t *)calloc(1, sizeof(csed_re_ctx_t));
    if (ctx == nullptr) {
        return nullptr;
    }
#if defined(AGENTIC_HAVE_PCRE2) && AGENTIC_HAVE_PCRE2
    if (re != nullptr && re->mode == CSED_RE_PCRE2 && re->p2_code != nullptr) {
        ctx->p2_mdata = P2_MATCH_DATA_CREATE(re->p2_code, nullptr);
        if (ctx->p2_mdata == nullptr) {
            free(ctx);
            return nullptr;
        }
    }
#else
    (void)re;
#endif
    return ctx;
}

void csed_re_ctx_destroy(csed_re_ctx_t *ctx) {
    if (ctx == nullptr) {
        return;
    }
#if defined(AGENTIC_HAVE_PCRE2) && AGENTIC_HAVE_PCRE2
    if (ctx->p2_mdata != nullptr) {
        P2_MATCH_DATA_FREE(ctx->p2_mdata);
    }
#endif
    free(ctx);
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

bool csed_regex_prefilter(const csed_regex_t *re, const char **lit_out, size_t *len_out,
                          bool *is_prefix_out, bool *icase_out, bool *has_bol_out,
                          bool *has_eol_out) {
    if (re == nullptr) {
        return false;
    }
    if (has_bol_out != nullptr) *has_bol_out = re->has_bol_anchor;
    if (has_eol_out != nullptr) *has_eol_out = re->has_eol_anchor;
    if (icase_out != nullptr) *icase_out = re->icase;
    if (re->mode == CSED_RE_LITERAL && re->lit_len > 0) {
        if (lit_out != nullptr) *lit_out = re->lit;
        if (len_out != nullptr) *len_out = re->lit_len;
        if (is_prefix_out != nullptr) *is_prefix_out = true;
        return true;
    }
    if (re->prefilter_len == 0) {
        return false;
    }
    if (lit_out != nullptr) *lit_out = re->prefilter;
    if (len_out != nullptr) *len_out = re->prefilter_len;
    if (is_prefix_out != nullptr) *is_prefix_out = re->prefilter_is_prefix;
    return true;
}

bool csed_regex_match_ctx(const csed_regex_t *re, csed_re_ctx_t *ctx, const char *subject,
                          size_t subject_len, size_t start_off, csed_match_t *out) {
    if (re == nullptr || start_off > subject_len) {
        return false;
    }

    if (re->mode == CSED_RE_LITERAL) {
        const char *hit =
            re->icase
                ? csed_find_lit_ci(subject + start_off, subject_len - start_off, re->lit,
                                   re->lit_len)
                : ag_simd_find_lit(subject + start_off, subject_len - start_off, re->lit,
                                   re->lit_len);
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

    // Mandatory literal prefilter fast-skip (avoids PCRE2 call on non-matching lines!)
    size_t eff_start = start_off;
    if (re->prefilter_len > 0) {
        const char *hit =
            re->icase
                ? csed_find_lit_ci(subject + start_off, subject_len - start_off, re->prefilter,
                                   re->prefilter_len)
                : ag_simd_find_lit(subject + start_off, subject_len - start_off, re->prefilter,
                                   re->prefilter_len);
        if (hit == nullptr) {
            return false;
        }
        if (re->prefilter_is_prefix && !re->has_bol_anchor) {
            eff_start = (size_t)(hit - subject);
        }
    }

#if defined(AGENTIC_HAVE_PCRE2) && AGENTIC_HAVE_PCRE2
    if (re->mode == CSED_RE_PCRE2) {
        static const char k_empty[1] = {0};
        const char *subj = subject != nullptr ? subject : k_empty;
        pcre2_match_data *md = (ctx != nullptr && ctx->p2_mdata != nullptr) ? ctx->p2_mdata
                                                                            : re->p2_mdata;
        int rc = 0;
        if (re->p2_jit) {
            rc = P2_JIT_MATCH(re->p2_code, (PCRE2_SPTR)subj, subject_len, eff_start, 0, md,
                              nullptr);
            if (AG_UNLIKELY(rc == PCRE2_ERROR_JIT_STACKLIMIT)) {
                rc = P2_MATCH(re->p2_code, (PCRE2_SPTR)subj, subject_len, eff_start, 0, md,
                              nullptr);
            }
        } else {
            rc = P2_MATCH(re->p2_code, (PCRE2_SPTR)subj, subject_len, eff_start, 0, md, nullptr);
        }
        if (rc < 0) {
            return false;
        }
        if (out != nullptr) {
            PCRE2_SIZE *ov = P2_GET_OVECTOR(md);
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
#else
    (void)ctx;
#endif

    // POSIX <regex.h> fallback
    static const char k_empty_str[1] = {0};
    const char *subj = (subject != nullptr && subject_len > 0) ? subject : k_empty_str;
    regmatch_t pm[CSED_MAX_GROUPS];
    int eflags = 0;
    if (eff_start > 0 && (!re->multiline || subj[eff_start - 1] != '\n')) {
        eflags |= REG_NOTBOL;
    }

#ifdef REG_STARTEND
    pm[0].rm_so = (regoff_t)eff_start;
    pm[0].rm_eo = (regoff_t)subject_len;
    eflags |= REG_STARTEND;
    int rc = regexec(re->posix_re, subj, CSED_MAX_GROUPS, pm, eflags);
    size_t adj = 0;
#else
    char stack_copy[1024];
    char *heap_copy = nullptr;
    size_t slice_len = subject_len - eff_start;
    const char *sptr = k_empty_str;
    if (slice_len > 0) {
        if (slice_len < sizeof(stack_copy)) {
            memcpy(stack_copy, subj + eff_start, slice_len);
            stack_copy[slice_len] = '\0';
            sptr = stack_copy;
        } else {
            heap_copy = (char *)malloc(slice_len + 1);
            if (heap_copy == nullptr) {
                return false;
            }
            memcpy(heap_copy, subj + eff_start, slice_len);
            heap_copy[slice_len] = '\0';
            sptr = heap_copy;
        }
    }
    int rc = regexec(re->posix_re, sptr, CSED_MAX_GROUPS, pm, eflags);
    free(heap_copy);
    size_t adj = eff_start;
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

bool csed_regex_match(csed_regex_t *re, const char *subject, size_t subject_len, size_t start_off,
                      csed_match_t *out) {
    return csed_regex_match_ctx(re, nullptr, subject, subject_len, start_off, out);
}
