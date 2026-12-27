#include "csd.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <regex.h>
#include <sched.h>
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

AG_INLINE void csd_cpu_pause(void) {
#if defined(__aarch64__)
    __asm__ volatile("yield" ::: "memory");
#elif defined(__x86_64__)
    __asm__ volatile("pause" ::: "memory");
#else
    (void)0;
#endif
}

// Tight buffer reservation avoiding 2x power-of-2 blowup on >= 256 KiB chunks
// so bounded parallel ring slots stay within a ~4-5 MiB peak RSS footprint.
static bool csd_buf_reserve_tight(ag_buf_t *b, size_t extra) {
    size_t need = 0;
    if (ckd_add(&need, b->len, extra) || ckd_add(&need, need, 1u)) {
        return false;
    }
    if (need <= b->cap) {
        return true;
    }
    size_t ncap = 0;
    if (need >= 256u * 1024u) {
        size_t head = b->cap > 0 ? (need / 4u) : 0u;
        size_t target = 0;
        if (ckd_add(&target, need, head) || ckd_add(&target, target, 16383u)) {
            ncap = need;
        } else {
            ncap = target & ~(size_t)16383u;
        }
        if (ncap < need) {
            ncap = need;
        }
    } else {
        ncap = b->cap == 0 ? 256u : b->cap;
        while (ncap < need) {
            size_t doubled = 0;
            if (ckd_mul(&doubled, ncap, 2u)) {
                ncap = need;
                break;
            }
            ncap = doubled;
        }
    }
    char *nd = (char *)realloc(b->data, ncap);
    if (AG_UNLIKELY(nd == nullptr)) {
        return false;
    }
    b->data = nd;
    b->cap = ncap;
    return true;
}

AG_INLINE bool csd_buf_append_raw(ag_buf_t *b, const char *s, size_t n) {
    if (n == 0u) {
        return true;
    }
    if (AG_UNLIKELY(b->cap - b->len <= n)) {
        if (!csd_buf_reserve_tight(b, n)) {
            return false;
        }
    }
    memcpy(b->data + b->len, s, n);
    b->len += n;
    return true;
}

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

static const char *csd_simd_memchr(const char *buf, uint8_t needle, size_t len);

bool csd_is_binary(const char *data, size_t len) {
    if (data == nullptr || len == 0) {
        return false;
    }
    constexpr size_t PROBE_LEN = 8192;
    size_t n = len < PROBE_LEN ? len : PROBE_LEN;
    return csd_simd_memchr(data, '\0', n) != nullptr;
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
typedef pcre2_match_context *(*fn_pcre2_mctx_create_t)(pcre2_general_context *);
typedef int (*fn_pcre2_set_match_limit_t)(pcre2_match_context *, uint32_t);
typedef int (*fn_pcre2_set_depth_limit_t)(pcre2_match_context *, uint32_t);
typedef int (*fn_pcre2_set_heap_limit_t)(pcre2_match_context *, uint32_t);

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
    fn_pcre2_mctx_create_t mctx_create;
    fn_pcre2_set_match_limit_t set_match_limit;
    fn_pcre2_set_depth_limit_t set_depth_limit;
    fn_pcre2_set_heap_limit_t set_heap_limit;
    pcre2_match_context *mctx; // immutable once initialized; thread-safe read-only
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

    // JIT and match-context limit functions are optional
    (void)load_sym(h, "pcre2_jit_compile_8", &g_pcre2.jit_compile, sizeof(g_pcre2.jit_compile));
    (void)load_sym(h, "pcre2_jit_match_8", &g_pcre2.jit_match, sizeof(g_pcre2.jit_match));
    (void)load_sym(h, "pcre2_match_context_create_8", &g_pcre2.mctx_create,
                   sizeof(g_pcre2.mctx_create));
    (void)load_sym(h, "pcre2_set_match_limit_8", &g_pcre2.set_match_limit,
                   sizeof(g_pcre2.set_match_limit));
    (void)load_sym(h, "pcre2_set_depth_limit_8", &g_pcre2.set_depth_limit,
                   sizeof(g_pcre2.set_depth_limit));
    (void)load_sym(h, "pcre2_set_heap_limit_8", &g_pcre2.set_heap_limit,
                   sizeof(g_pcre2.set_heap_limit));

    if (!ok) {
        dlclose(h);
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
    g_pcre2.handle = h;
    g_pcre2.available = true;
}

static bool pcre2_ensure_loaded(void) {
    (void)pthread_once(&g_pcre2_once, pcre2_load_once);
    return g_pcre2.available;
}

static pcre2_match_context *pcre2_get_mctx(void) { return g_pcre2.mctx; }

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

static pcre2_match_context *g_p2_static_mctx = nullptr;
static pthread_once_t g_p2_static_once = PTHREAD_ONCE_INIT;

static void init_pcre2_static_mctx(void) {
    g_p2_static_mctx = pcre2_match_context_create_8(nullptr);
    if (g_p2_static_mctx != nullptr) {
        (void)pcre2_set_match_limit_8(g_p2_static_mctx, 250000u);
        (void)pcre2_set_depth_limit_8(g_p2_static_mctx, 5000u);
        (void)pcre2_set_heap_limit_8(g_p2_static_mctx, 16384u);
    }
}

static bool pcre2_ensure_loaded(void) {
    (void)pthread_once(&g_p2_static_once, init_pcre2_static_mctx);
    return true;
}

static pcre2_match_context *pcre2_get_mctx(void) { return g_p2_static_mctx; }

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

AG_INLINE char csd_ascii_upper(char c) {
    return (c >= 'a' && c <= 'z') ? (char)(c - 32) : c;
}

AG_INLINE char csd_ascii_lower(char c) {
    return (c >= 'A' && c <= 'Z') ? (char)(c + 32) : c;
}

static bool csd_buf_append_cased(ag_buf_t *out, const char *src, size_t len, int *mode, int *one,
                                 size_t max_out) {
    if (len == 0u) {
        return true;
    }
    size_t next_len = 0;
    if (ckd_add(&next_len, out->len, len) || next_len > max_out) {
        return false;
    }
    if (*mode == 0 && *one == 0) {
        return csd_buf_append_raw(out, src, len);
    }
    if (AG_UNLIKELY(out->cap - out->len <= len)) {
        if (!csd_buf_reserve_tight(out, len)) {
            return false;
        }
    }
    char *dst = out->data + out->len;
    for (size_t i = 0; i < len; ++i) {
        char c = src[i];
        int eff = (*one != 0) ? *one : *mode;
        *one = 0;
        if (eff == 1) {
            c = csd_ascii_upper(c);
        } else if (eff == 2) {
            c = csd_ascii_lower(c);
        }
        dst[i] = c;
    }
    out->len += len;
    return true;
}

static bool flush_repl_lit_seg(const ag_buf_t *lit, size_t *cur_lit_start, csd_repl_seg_t **segs,
                               size_t *seg_count, size_t *seg_cap) {
    if (lit->len > *cur_lit_start) {
        csd_repl_seg_t lseg = {
            .kind = CSD_SEG_LIT,
            .off = *cur_lit_start,
            .len = lit->len - *cur_lit_start,
            .grp = 0,
        };
        if (!push_repl_seg(segs, seg_count, seg_cap, lseg)) {
            return false;
        }
        *cur_lit_start = lit->len;
    }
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
    bool has_case = false;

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
        eng->repl_has_case = false;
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
            if (nx == 'u' || nx == 'l' || nx == 'U' || nx == 'L' || nx == 'E') {
                if (!flush_repl_lit_seg(&lit, &cur_lit_start, &segs, &seg_count, &seg_cap)) {
                    goto oom;
                }
                csd_repl_seg_kind_t ck = CSD_SEG_CASE_END;
                if (nx == 'u') ck = CSD_SEG_UPPER_ONE;
                else if (nx == 'l') ck = CSD_SEG_LOWER_ONE;
                else if (nx == 'U') ck = CSD_SEG_UPPER_ALL;
                else if (nx == 'L') ck = CSD_SEG_LOWER_ALL;
                csd_repl_seg_t cseg = {.kind = ck, .off = 0, .len = 0, .grp = 0};
                if (!push_repl_seg(&segs, &seg_count, &seg_cap, cseg)) {
                    goto oom;
                }
                has_case = true;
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
                if (!flush_repl_lit_seg(&lit, &cur_lit_start, &segs, &seg_count, &seg_cap)) {
                    goto oom;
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

    if ((has_group || has_case) &&
        !flush_repl_lit_seg(&lit, &cur_lit_start, &segs, &seg_count, &seg_cap)) {
        goto oom;
    }

    // If only literal text + case modifiers (no captures), fold at compile time for zero runtime cost!
    if (!has_group && has_case) {
        ag_buf_t folded;
        ag_buf_init(&folded);
        int mode = 0;
        int one = 0;
        for (size_t s = 0; s < seg_count; ++s) {
            const csd_repl_seg_t *seg = &segs[s];
            switch (seg->kind) {
            case CSD_SEG_LIT:
                if (!csd_buf_append_cased(&folded, lit.data + seg->off, seg->len, &mode, &one,
                                          SIZE_MAX)) {
                    ag_buf_destroy(&folded);
                    goto oom;
                }
                break;
            case CSD_SEG_UPPER_ONE:
                one = 1;
                break;
            case CSD_SEG_LOWER_ONE:
                one = 2;
                break;
            case CSD_SEG_UPPER_ALL:
                mode = 1;
                one = 0;
                break;
            case CSD_SEG_LOWER_ALL:
                mode = 2;
                one = 0;
                break;
            case CSD_SEG_CASE_END:
                mode = 0;
                one = 0;
                break;
            default:
                break;
            }
        }
        if (folded.data != nullptr) {
            folded.data[folded.len] = '\0';
        }
        ag_buf_destroy(&lit);
        free(segs);
        eng->repl_lit_buf = folded.data;
        eng->repl_lit_len = folded.len;
        eng->repl_segs = nullptr;
        eng->repl_seg_count = 0;
        eng->repl_is_plain = true;
        eng->repl_has_case = false;
        return true;
    }

    eng->repl_lit_buf = lit.data;
    eng->repl_lit_len = lit.len;
    if (!has_group) {
        free(segs);
        eng->repl_segs = nullptr;
        eng->repl_seg_count = 0;
        eng->repl_is_plain = true;
        eng->repl_has_case = false;
    } else {
        eng->repl_segs = segs;
        eng->repl_seg_count = seg_count;
        eng->repl_is_plain = false;
        eng->repl_has_case = has_case;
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
    bool have_prev = false;
    unsigned char prev_ch = 0xffu;
    if (i < len && pat[i] == ']') {
        have_prev = true;
        prev_ch = (unsigned char)']';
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
        if (c == '-' && have_prev && i + 1 < len && pat[i + 1] != ']') {
            // Character range lo-hi: if lo <= '\n' (e.g. [\x00-z], [\t-\r]), may include '\n'
            if (prev_ch <= (unsigned char)'\n') {
                a->can_match_newline = true;
            }
            have_prev = false;
            prev_ch = 0xffu;
            i++;
            continue;
        }
        if (c == '[' && i + 1 < len &&
            (pat[i + 1] == ':' || pat[i + 1] == '.' || pat[i + 1] == '=')) {
            char kind = pat[i + 1];
            size_t j = i + 2;
            while (j + 1 < len && !(pat[j] == kind && pat[j + 1] == ']')) {
                j++;
            }
            if (j + 1 < len) {
                if (kind == ':' &&
                    ((j > i + 2 && pat[i + 2] == '^') ||
                     (j - (i + 2) == 5 &&
                      (memcmp(pat + i + 2, "space", 5) == 0 ||
                       memcmp(pat + i + 2, "cntrl", 5) == 0)))) {
                    a->can_match_newline = true;
                }
                a->ascii_only = false;
                have_prev = false;
                prev_ch = 0xffu;
                i = j + 2;
                continue;
            }
        }
        if (c == '\\' && i + 1 < len) {
            char nx = pat[i + 1];
            if (nx == 'n' || nx == 'r' || nx == 's' || nx == 'v' || nx == 'D' || nx == 'W' ||
                nx == 'x' || nx == 'u' || nx == 'o' || nx == 'c' || nx == 'N' || nx == 'R' ||
                nx == 'p' || nx == 'P' || nx == 'Q' || (nx >= '0' && nx <= '7')) {
                a->can_match_newline = true;
            }
            if (nx == 'D' || nx == 'W' || nx == 'S' || nx == 'p' || nx == 'P' || nx == 'x' ||
                nx == 'u' || nx == 'o' || nx == 'c' || nx == 'N' || (unsigned char)nx >= 0x80u) {
                a->ascii_only = false;
            }
            have_prev = true;
            if (nx == 't') prev_ch = (unsigned char)'\t';
            else if (nx == 'a') prev_ch = (unsigned char)'\a';
            else if (nx == 'b') prev_ch = (unsigned char)'\b';
            else if (nx == 'f') prev_ch = (unsigned char)'\f';
            else if (nx == 'e') prev_ch = 0x1bu;
            else prev_ch = (unsigned char)nx;
            i += 2;
            continue;
        }
        have_prev = true;
        prev_ch = (unsigned char)c;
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
            case 'o':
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
                if (nx == '0' ||
                    (nx <= '7' && i + 2 < len && pat[i + 2] >= '0' && pat[i + 2] <= '7')) {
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
        if (c == '(' && i + 1 < len && pat[i + 1] == '*') {
            // PCRE2 control / newline / backtrack verbs (*ANYCRLF), (*UTF), (*ACCEPT), etc.
            a->can_match_newline = true;
            a->has_bol_anchor = true;
            a->has_eol_anchor = true;
            a->has_subject_anchor = true;
            a->ascii_only = false;
            a->bail_prefilter = true;
            return;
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
// Fast 64B NEON / AVX-512BW / AVX2 / SSE2 Literal & Delimiter Search
// ============================================================================

#define CSD_TOLOWER_U8(c)                                                                          \
    ((unsigned char)(((unsigned char)(c) >= 'A' && (unsigned char)(c) <= 'Z')                      \
                         ? ((unsigned char)(c) | 0x20u)                                            \
                         : (unsigned char)(c)))

static inline bool lit_mid_eq_cs(const char *cand, const char *needle, size_t nlen) {
    if (nlen <= 2u) {
        return true;
    }
    if (nlen == 3u) {
        return cand[1] == needle[1];
    }
    return memcmp(cand + 1, needle + 1, nlen - 2u) == 0;
}

static bool memeq_ci_lower(const char *hay, const char *needle_lower, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        if (CSD_TOLOWER_U8(hay[i]) != (unsigned char)needle_lower[i]) {
            return false;
        }
    }
    return true;
}

static inline bool lit_mid_eq_ci(const char *cand, const char *needle_lower, size_t nlen) {
    if (nlen <= 2u) {
        return true;
    }
    if (nlen == 3u) {
        return CSD_TOLOWER_U8(cand[1]) == (unsigned char)needle_lower[1];
    }
    return memeq_ci_lower(cand + 1, needle_lower + 1, nlen - 2u);
}

#if defined(__x86_64__)

#if defined(__AVX512F__) && defined(__AVX512BW__)
#define CSD_X86_STATIC_AVX512 1
#define CSD_TARGET_AVX512
#elif defined(__AVX2__)
#define CSD_X86_STATIC_AVX2 1
#define CSD_TARGET_AVX2
#else
#define CSD_X86_DISPATCH 1
#define CSD_TARGET_AVX2 __attribute__((target("avx2,popcnt"), noinline))
#define CSD_TARGET_AVX512 __attribute__((target("avx512f,avx512bw,popcnt"), noinline))

enum : uint32_t {
    CSD_X86_INIT = 1u << 0,
    CSD_X86_AVX2 = 1u << 1,
    CSD_X86_AVX512BW = 1u << 2,
};

static _Atomic uint32_t g_csd_x86_caps = 0;

static inline void csd_cpuid(uint32_t leaf, uint32_t subleaf, uint32_t *eax, uint32_t *ebx,
                             uint32_t *ecx, uint32_t *edx) {
    __asm__ volatile("cpuid"
                     : "=a"(*eax), "=b"(*ebx), "=c"(*ecx), "=d"(*edx)
                     : "a"(leaf), "c"(subleaf));
}

static inline uint64_t csd_xgetbv0(void) {
    uint32_t eax = 0;
    uint32_t edx = 0;
    __asm__ volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0u));
    return ((uint64_t)edx << 32) | eax;
}

static uint32_t csd_x86_detect_caps(void) {
    uint32_t c = atomic_load_explicit(&g_csd_x86_caps, memory_order_relaxed);
    if (AG_LIKELY(c != 0u)) {
        return c;
    }
    uint32_t caps = CSD_X86_INIT;
    uint32_t eax = 0, ebx = 0, ecx = 0, edx = 0;
    csd_cpuid(0u, 0u, &eax, &ebx, &ecx, &edx);
    if (eax >= 7u) {
        csd_cpuid(1u, 0u, &eax, &ebx, &ecx, &edx);
        bool popcnt = (ecx & (1u << 23)) != 0u;
        bool osxsave = (ecx & (1u << 27)) != 0u;
        bool avx = (ecx & (1u << 28)) != 0u;
        if (popcnt && osxsave && avx) {
            uint64_t xcr0 = csd_xgetbv0();
            bool ymm_ok = (xcr0 & 0x6ULL) == 0x6ULL;
            bool zmm_ok = (xcr0 & 0xE6ULL) == 0xE6ULL;
            csd_cpuid(7u, 0u, &eax, &ebx, &ecx, &edx);
            if (ymm_ok && (ebx & (1u << 5)) != 0u) {
                caps |= CSD_X86_AVX2;
            }
            if (zmm_ok && (ebx & (1u << 16)) != 0u && (ebx & (1u << 30)) != 0u) {
                caps |= CSD_X86_AVX512BW;
            }
        }
    }
    atomic_store_explicit(&g_csd_x86_caps, caps, memory_order_relaxed);
    return caps;
}
#endif

#if defined(CSD_X86_DISPATCH)
static const char *csd_memchr_sse2(const char *buf, uint8_t needle, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t i = 0;
    if (len >= 16u) {
        __m128i vn = _mm_set1_epi8((char)needle);
        for (; i + 16u <= len; i += 16u) {
            uint32_t m = (uint32_t)_mm_movemask_epi8(
                _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)(const void *)(p + i)), vn));
            if (m != 0u) {
                return (const char *)(p + i + (unsigned)__builtin_ctz(m));
            }
        }
    }
    for (; i < len; ++i) {
        if (p[i] == needle) {
            return (const char *)(p + i);
        }
    }
    return nullptr;
}

[[maybe_unused]] static const char *csd_memrchr_sse2(const char *buf, uint8_t needle, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t i = len;
    if (i >= 16u) {
        __m128i vn = _mm_set1_epi8((char)needle);
        while (i >= 16u) {
            i -= 16u;
            uint32_t m = (uint32_t)_mm_movemask_epi8(
                _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)(const void *)(p + i)), vn));
            if (m != 0u) {
                return (const char *)(p + i + (31u - (unsigned)__builtin_clz(m)));
            }
        }
    }
    while (i > 0u) {
        --i;
        if (p[i] == needle) {
            return (const char *)(p + i);
        }
    }
    return nullptr;
}

static const char *csd_find_lit_cs_sse2(const char *hay, size_t hlen, const char *needle,
                                        size_t nlen) {
    uint8_t first = (uint8_t)needle[0];
    uint8_t last = (uint8_t)needle[nlen - 1u];
    size_t last_off = nlen - 1u;
    size_t limit = hlen - nlen + 1u;
    size_t i = 0;

    if (limit >= 16u) {
        __m128i vfirst = _mm_set1_epi8((char)first);
        __m128i vlast = _mm_set1_epi8((char)last);
        for (; i + 16u <= limit; i += 16u) {
            __m128i h0 = _mm_loadu_si128((const __m128i *)(const void *)(hay + i));
            __m128i h1 = _mm_loadu_si128((const __m128i *)(const void *)(hay + i + last_off));
            uint32_t mask = (uint32_t)_mm_movemask_epi8(
                _mm_and_si128(_mm_cmpeq_epi8(h0, vfirst), _mm_cmpeq_epi8(h1, vlast)));
            while (AG_UNLIKELY(mask != 0u)) {
                size_t bit = (size_t)__builtin_ctz(mask);
                const char *cand = hay + i + bit;
                if (lit_mid_eq_cs(cand, needle, nlen)) {
                    return cand;
                }
                mask &= mask - 1u;
            }
        }
    }
    for (; i < limit; ++i) {
        if ((uint8_t)hay[i] == first && (uint8_t)hay[i + last_off] == last &&
            lit_mid_eq_cs(hay + i, needle, nlen)) {
            return hay + i;
        }
    }
    return nullptr;
}

static const char *csd_find_lit_ci_sse2(const char *hay, size_t hlen, const char *needle_lower,
                                        size_t nlen) {
    uint8_t first_lo = (uint8_t)needle_lower[0];
    uint8_t last_lo = (uint8_t)needle_lower[nlen - 1u];
    uint8_t m0 = (first_lo >= 'a' && first_lo <= 'z') ? 0x20u : 0x00u;
    uint8_t m1 = (last_lo >= 'a' && last_lo <= 'z') ? 0x20u : 0x00u;
    size_t last_off = nlen - 1u;
    size_t limit = hlen - nlen + 1u;
    size_t i = 0;

    if (limit >= 16u) {
        __m128i vfirst = _mm_set1_epi8((char)first_lo);
        __m128i vlast = _mm_set1_epi8((char)last_lo);
        __m128i vm0 = _mm_set1_epi8((char)m0);
        __m128i vm1 = _mm_set1_epi8((char)m1);
        for (; i + 16u <= limit; i += 16u) {
            __m128i h0 = _mm_or_si128(_mm_loadu_si128((const __m128i *)(const void *)(hay + i)), vm0);
            __m128i h1 = _mm_or_si128(
                _mm_loadu_si128((const __m128i *)(const void *)(hay + i + last_off)), vm1);
            uint32_t mask = (uint32_t)_mm_movemask_epi8(
                _mm_and_si128(_mm_cmpeq_epi8(h0, vfirst), _mm_cmpeq_epi8(h1, vlast)));
            while (AG_UNLIKELY(mask != 0u)) {
                size_t bit = (size_t)__builtin_ctz(mask);
                const char *cand = hay + i + bit;
                if (lit_mid_eq_ci(cand, needle_lower, nlen)) {
                    return cand;
                }
                mask &= mask - 1u;
            }
        }
    }
    for (; i < limit; ++i) {
        if (((uint8_t)hay[i] | m0) == first_lo && ((uint8_t)hay[i + last_off] | m1) == last_lo &&
            lit_mid_eq_ci(hay + i, needle_lower, nlen)) {
            return hay + i;
        }
    }
    return nullptr;
}
#endif // CSD_X86_DISPATCH

#if defined(CSD_X86_DISPATCH) || defined(CSD_X86_STATIC_AVX2)
CSD_TARGET_AVX2 static const char *csd_memchr_avx2(const char *buf, uint8_t needle, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t i = 0;
    if (len >= 32u) {
        __m256i vn = _mm256_set1_epi8((char)needle);
        for (; i + 32u <= len; i += 32u) {
            uint32_t m = (uint32_t)_mm256_movemask_epi8(
                _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(const void *)(p + i)), vn));
            if (m != 0u) {
                return (const char *)(p + i + (unsigned)__builtin_ctz(m));
            }
        }
    }
    if (i + 16u <= len) {
        __m128i vn = _mm_set1_epi8((char)needle);
        uint32_t m = (uint32_t)_mm_movemask_epi8(
            _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)(const void *)(p + i)), vn));
        if (m != 0u) {
            return (const char *)(p + i + (unsigned)__builtin_ctz(m));
        }
        i += 16u;
    }
    for (; i < len; ++i) {
        if (p[i] == needle) {
            return (const char *)(p + i);
        }
    }
    return nullptr;
}

[[maybe_unused]] CSD_TARGET_AVX2 static const char *csd_memrchr_avx2(const char *buf,
                                                                     uint8_t needle, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t i = len;
    if (i >= 32u) {
        __m256i vn = _mm256_set1_epi8((char)needle);
        while (i >= 32u) {
            i -= 32u;
            uint32_t m = (uint32_t)_mm256_movemask_epi8(
                _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(const void *)(p + i)), vn));
            if (m != 0u) {
                return (const char *)(p + i + (31u - (unsigned)__builtin_clz(m)));
            }
        }
    }
    if (i >= 16u) {
        i -= 16u;
        __m128i vn = _mm_set1_epi8((char)needle);
        uint32_t m = (uint32_t)_mm_movemask_epi8(
            _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)(const void *)(p + i)), vn));
        if (m != 0u) {
            return (const char *)(p + i + (31u - (unsigned)__builtin_clz(m)));
        }
    }
    while (i > 0u) {
        --i;
        if (p[i] == needle) {
            return (const char *)(p + i);
        }
    }
    return nullptr;
}

CSD_TARGET_AVX2 static const char *csd_find_lit_cs_avx2(const char *hay, size_t hlen,
                                                        const char *needle, size_t nlen) {
    uint8_t first = (uint8_t)needle[0];
    uint8_t last = (uint8_t)needle[nlen - 1u];
    size_t last_off = nlen - 1u;
    size_t limit = hlen - nlen + 1u;
    size_t i = 0;

    if (limit >= 32u) {
        __m256i vfirst = _mm256_set1_epi8((char)first);
        __m256i vlast = _mm256_set1_epi8((char)last);
        for (; i + 32u <= limit; i += 32u) {
            __m256i h0 = _mm256_loadu_si256((const __m256i *)(const void *)(hay + i));
            __m256i h1 = _mm256_loadu_si256((const __m256i *)(const void *)(hay + i + last_off));
            uint32_t mask = (uint32_t)_mm256_movemask_epi8(
                _mm256_and_si256(_mm256_cmpeq_epi8(h0, vfirst), _mm256_cmpeq_epi8(h1, vlast)));
            while (AG_UNLIKELY(mask != 0u)) {
                size_t bit = (size_t)__builtin_ctz(mask);
                const char *cand = hay + i + bit;
                if (lit_mid_eq_cs(cand, needle, nlen)) {
                    return cand;
                }
                mask &= mask - 1u;
            }
        }
    }
    if (i + 16u <= limit) {
        __m128i vfirst = _mm_set1_epi8((char)first);
        __m128i vlast = _mm_set1_epi8((char)last);
        __m128i h0 = _mm_loadu_si128((const __m128i *)(const void *)(hay + i));
        __m128i h1 = _mm_loadu_si128((const __m128i *)(const void *)(hay + i + last_off));
        uint32_t mask = (uint32_t)_mm_movemask_epi8(
            _mm_and_si128(_mm_cmpeq_epi8(h0, vfirst), _mm_cmpeq_epi8(h1, vlast)));
        while (AG_UNLIKELY(mask != 0u)) {
            size_t bit = (size_t)__builtin_ctz(mask);
            const char *cand = hay + i + bit;
            if (lit_mid_eq_cs(cand, needle, nlen)) {
                return cand;
            }
            mask &= mask - 1u;
        }
        i += 16u;
    }
    for (; i < limit; ++i) {
        if ((uint8_t)hay[i] == first && (uint8_t)hay[i + last_off] == last &&
            lit_mid_eq_cs(hay + i, needle, nlen)) {
            return hay + i;
        }
    }
    return nullptr;
}

CSD_TARGET_AVX2 static const char *csd_find_lit_ci_avx2(const char *hay, size_t hlen,
                                                        const char *needle_lower, size_t nlen) {
    uint8_t first_lo = (uint8_t)needle_lower[0];
    uint8_t last_lo = (uint8_t)needle_lower[nlen - 1u];
    uint8_t m0 = (first_lo >= 'a' && first_lo <= 'z') ? 0x20u : 0x00u;
    uint8_t m1 = (last_lo >= 'a' && last_lo <= 'z') ? 0x20u : 0x00u;
    size_t last_off = nlen - 1u;
    size_t limit = hlen - nlen + 1u;
    size_t i = 0;

    if (limit >= 32u) {
        __m256i vfirst = _mm256_set1_epi8((char)first_lo);
        __m256i vlast = _mm256_set1_epi8((char)last_lo);
        __m256i vm0 = _mm256_set1_epi8((char)m0);
        __m256i vm1 = _mm256_set1_epi8((char)m1);
        for (; i + 32u <= limit; i += 32u) {
            __m256i h0 =
                _mm256_or_si256(_mm256_loadu_si256((const __m256i *)(const void *)(hay + i)), vm0);
            __m256i h1 = _mm256_or_si256(
                _mm256_loadu_si256((const __m256i *)(const void *)(hay + i + last_off)), vm1);
            uint32_t mask = (uint32_t)_mm256_movemask_epi8(
                _mm256_and_si256(_mm256_cmpeq_epi8(h0, vfirst), _mm256_cmpeq_epi8(h1, vlast)));
            while (AG_UNLIKELY(mask != 0u)) {
                size_t bit = (size_t)__builtin_ctz(mask);
                const char *cand = hay + i + bit;
                if (lit_mid_eq_ci(cand, needle_lower, nlen)) {
                    return cand;
                }
                mask &= mask - 1u;
            }
        }
    }
    if (i + 16u <= limit) {
        __m128i vfirst = _mm_set1_epi8((char)first_lo);
        __m128i vlast = _mm_set1_epi8((char)last_lo);
        __m128i vm0 = _mm_set1_epi8((char)m0);
        __m128i vm1 = _mm_set1_epi8((char)m1);
        __m128i h0 = _mm_or_si128(_mm_loadu_si128((const __m128i *)(const void *)(hay + i)), vm0);
        __m128i h1 = _mm_or_si128(
            _mm_loadu_si128((const __m128i *)(const void *)(hay + i + last_off)), vm1);
        uint32_t mask = (uint32_t)_mm_movemask_epi8(
            _mm_and_si128(_mm_cmpeq_epi8(h0, vfirst), _mm_cmpeq_epi8(h1, vlast)));
        while (AG_UNLIKELY(mask != 0u)) {
            size_t bit = (size_t)__builtin_ctz(mask);
            const char *cand = hay + i + bit;
            if (lit_mid_eq_ci(cand, needle_lower, nlen)) {
                return cand;
            }
            mask &= mask - 1u;
        }
        i += 16u;
    }
    for (; i < limit; ++i) {
        if (((uint8_t)hay[i] | m0) == first_lo && ((uint8_t)hay[i + last_off] | m1) == last_lo &&
            lit_mid_eq_ci(hay + i, needle_lower, nlen)) {
            return hay + i;
        }
    }
    return nullptr;
}
#endif // CSD_X86_DISPATCH || CSD_X86_STATIC_AVX2

#if defined(CSD_X86_DISPATCH) || defined(CSD_X86_STATIC_AVX512)
CSD_TARGET_AVX512 static const char *csd_memchr_avx512(const char *buf, uint8_t needle,
                                                       size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t i = 0;
    if (len >= 64u) {
        __m512i vn = _mm512_set1_epi8((char)needle);
        for (; i + 64u <= len; i += 64u) {
            uint64_t m =
                (uint64_t)_mm512_cmpeq_epi8_mask(_mm512_loadu_si512((const void *)(p + i)), vn);
            if (m != 0u) {
                return (const char *)(p + i + (unsigned)__builtin_ctzll(m));
            }
        }
    }
    if (i + 32u <= len) {
        __m256i vn = _mm256_set1_epi8((char)needle);
        uint32_t m = (uint32_t)_mm256_movemask_epi8(
            _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(const void *)(p + i)), vn));
        if (m != 0u) {
            return (const char *)(p + i + (unsigned)__builtin_ctz(m));
        }
        i += 32u;
    }
    if (i + 16u <= len) {
        __m128i vn = _mm_set1_epi8((char)needle);
        uint32_t m = (uint32_t)_mm_movemask_epi8(
            _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)(const void *)(p + i)), vn));
        if (m != 0u) {
            return (const char *)(p + i + (unsigned)__builtin_ctz(m));
        }
        i += 16u;
    }
    for (; i < len; ++i) {
        if (p[i] == needle) {
            return (const char *)(p + i);
        }
    }
    return nullptr;
}

[[maybe_unused]] CSD_TARGET_AVX512 static const char *csd_memrchr_avx512(const char *buf,
                                                                         uint8_t needle,
                                                                         size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t i = len;
    if (i >= 64u) {
        __m512i vn = _mm512_set1_epi8((char)needle);
        while (i >= 64u) {
            i -= 64u;
            uint64_t m =
                (uint64_t)_mm512_cmpeq_epi8_mask(_mm512_loadu_si512((const void *)(p + i)), vn);
            if (m != 0u) {
                return (const char *)(p + i + (63u - (unsigned)__builtin_clzll(m)));
            }
        }
    }
    if (i >= 32u) {
        i -= 32u;
        __m256i vn = _mm256_set1_epi8((char)needle);
        uint32_t m = (uint32_t)_mm256_movemask_epi8(
            _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(const void *)(p + i)), vn));
        if (m != 0u) {
            return (const char *)(p + i + (31u - (unsigned)__builtin_clz(m)));
        }
    }
    if (i >= 16u) {
        i -= 16u;
        __m128i vn = _mm_set1_epi8((char)needle);
        uint32_t m = (uint32_t)_mm_movemask_epi8(
            _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)(const void *)(p + i)), vn));
        if (m != 0u) {
            return (const char *)(p + i + (31u - (unsigned)__builtin_clz(m)));
        }
    }
    while (i > 0u) {
        --i;
        if (p[i] == needle) {
            return (const char *)(p + i);
        }
    }
    return nullptr;
}

CSD_TARGET_AVX512 static const char *csd_find_lit_cs_avx512(const char *hay, size_t hlen,
                                                            const char *needle, size_t nlen) {
    uint8_t first = (uint8_t)needle[0];
    uint8_t last = (uint8_t)needle[nlen - 1u];
    size_t last_off = nlen - 1u;
    size_t limit = hlen - nlen + 1u;
    size_t i = 0;

    if (limit >= 64u) {
        __m512i vfirst = _mm512_set1_epi8((char)first);
        __m512i vlast = _mm512_set1_epi8((char)last);
        for (; i + 64u <= limit; i += 64u) {
            __m512i h0 = _mm512_loadu_si512((const void *)(hay + i));
            __m512i h1 = _mm512_loadu_si512((const void *)(hay + i + last_off));
            uint64_t mask = (uint64_t)(_mm512_cmpeq_epi8_mask(h0, vfirst) &
                                       _mm512_cmpeq_epi8_mask(h1, vlast));
            while (AG_UNLIKELY(mask != 0u)) {
                size_t bit = (size_t)__builtin_ctzll(mask);
                const char *cand = hay + i + bit;
                if (lit_mid_eq_cs(cand, needle, nlen)) {
                    return cand;
                }
                mask &= mask - 1ULL;
            }
        }
    }
    if (i + 32u <= limit) {
        __m256i vfirst = _mm256_set1_epi8((char)first);
        __m256i vlast = _mm256_set1_epi8((char)last);
        __m256i h0 = _mm256_loadu_si256((const __m256i *)(const void *)(hay + i));
        __m256i h1 = _mm256_loadu_si256((const __m256i *)(const void *)(hay + i + last_off));
        uint32_t mask = (uint32_t)_mm256_movemask_epi8(
            _mm256_and_si256(_mm256_cmpeq_epi8(h0, vfirst), _mm256_cmpeq_epi8(h1, vlast)));
        while (AG_UNLIKELY(mask != 0u)) {
            size_t bit = (size_t)__builtin_ctz(mask);
            const char *cand = hay + i + bit;
            if (lit_mid_eq_cs(cand, needle, nlen)) {
                return cand;
            }
            mask &= mask - 1u;
        }
        i += 32u;
    }
    if (i + 16u <= limit) {
        __m128i vfirst = _mm_set1_epi8((char)first);
        __m128i vlast = _mm_set1_epi8((char)last);
        __m128i h0 = _mm_loadu_si128((const __m128i *)(const void *)(hay + i));
        __m128i h1 = _mm_loadu_si128((const __m128i *)(const void *)(hay + i + last_off));
        uint32_t mask = (uint32_t)_mm_movemask_epi8(
            _mm_and_si128(_mm_cmpeq_epi8(h0, vfirst), _mm_cmpeq_epi8(h1, vlast)));
        while (AG_UNLIKELY(mask != 0u)) {
            size_t bit = (size_t)__builtin_ctz(mask);
            const char *cand = hay + i + bit;
            if (lit_mid_eq_cs(cand, needle, nlen)) {
                return cand;
            }
            mask &= mask - 1u;
        }
        i += 16u;
    }
    for (; i < limit; ++i) {
        if ((uint8_t)hay[i] == first && (uint8_t)hay[i + last_off] == last &&
            lit_mid_eq_cs(hay + i, needle, nlen)) {
            return hay + i;
        }
    }
    return nullptr;
}

CSD_TARGET_AVX512 static const char *csd_find_lit_ci_avx512(const char *hay, size_t hlen,
                                                            const char *needle_lower, size_t nlen) {
    uint8_t first_lo = (uint8_t)needle_lower[0];
    uint8_t last_lo = (uint8_t)needle_lower[nlen - 1u];
    uint8_t m0 = (first_lo >= 'a' && first_lo <= 'z') ? 0x20u : 0x00u;
    uint8_t m1 = (last_lo >= 'a' && last_lo <= 'z') ? 0x20u : 0x00u;
    size_t last_off = nlen - 1u;
    size_t limit = hlen - nlen + 1u;
    size_t i = 0;

    if (limit >= 64u) {
        __m512i vfirst = _mm512_set1_epi8((char)first_lo);
        __m512i vlast = _mm512_set1_epi8((char)last_lo);
        __m512i vm0 = _mm512_set1_epi8((char)m0);
        __m512i vm1 = _mm512_set1_epi8((char)m1);
        for (; i + 64u <= limit; i += 64u) {
            __m512i h0 = _mm512_or_si512(_mm512_loadu_si512((const void *)(hay + i)), vm0);
            __m512i h1 =
                _mm512_or_si512(_mm512_loadu_si512((const void *)(hay + i + last_off)), vm1);
            uint64_t mask = (uint64_t)(_mm512_cmpeq_epi8_mask(h0, vfirst) &
                                       _mm512_cmpeq_epi8_mask(h1, vlast));
            while (AG_UNLIKELY(mask != 0u)) {
                size_t bit = (size_t)__builtin_ctzll(mask);
                const char *cand = hay + i + bit;
                if (lit_mid_eq_ci(cand, needle_lower, nlen)) {
                    return cand;
                }
                mask &= mask - 1ULL;
            }
        }
    }
    if (i + 32u <= limit) {
        __m256i vfirst = _mm256_set1_epi8((char)first_lo);
        __m256i vlast = _mm256_set1_epi8((char)last_lo);
        __m256i vm0 = _mm256_set1_epi8((char)m0);
        __m256i vm1 = _mm256_set1_epi8((char)m1);
        __m256i h0 =
            _mm256_or_si256(_mm256_loadu_si256((const __m256i *)(const void *)(hay + i)), vm0);
        __m256i h1 = _mm256_or_si256(
            _mm256_loadu_si256((const __m256i *)(const void *)(hay + i + last_off)), vm1);
        uint32_t mask = (uint32_t)_mm256_movemask_epi8(
            _mm256_and_si256(_mm256_cmpeq_epi8(h0, vfirst), _mm256_cmpeq_epi8(h1, vlast)));
        while (AG_UNLIKELY(mask != 0u)) {
            size_t bit = (size_t)__builtin_ctz(mask);
            const char *cand = hay + i + bit;
            if (lit_mid_eq_ci(cand, needle_lower, nlen)) {
                return cand;
            }
            mask &= mask - 1u;
        }
        i += 32u;
    }
    if (i + 16u <= limit) {
        __m128i vfirst = _mm_set1_epi8((char)first_lo);
        __m128i vlast = _mm_set1_epi8((char)last_lo);
        __m128i vm0 = _mm_set1_epi8((char)m0);
        __m128i vm1 = _mm_set1_epi8((char)m1);
        __m128i h0 = _mm_or_si128(_mm_loadu_si128((const __m128i *)(const void *)(hay + i)), vm0);
        __m128i h1 = _mm_or_si128(
            _mm_loadu_si128((const __m128i *)(const void *)(hay + i + last_off)), vm1);
        uint32_t mask = (uint32_t)_mm_movemask_epi8(
            _mm_and_si128(_mm_cmpeq_epi8(h0, vfirst), _mm_cmpeq_epi8(h1, vlast)));
        while (AG_UNLIKELY(mask != 0u)) {
            size_t bit = (size_t)__builtin_ctz(mask);
            const char *cand = hay + i + bit;
            if (lit_mid_eq_ci(cand, needle_lower, nlen)) {
                return cand;
            }
            mask &= mask - 1u;
        }
        i += 16u;
    }
    for (; i < limit; ++i) {
        if (((uint8_t)hay[i] | m0) == first_lo && ((uint8_t)hay[i + last_off] | m1) == last_lo &&
            lit_mid_eq_ci(hay + i, needle_lower, nlen)) {
            return hay + i;
        }
    }
    return nullptr;
}
#endif // CSD_X86_DISPATCH || CSD_X86_STATIC_AVX512

#endif // __x86_64__

static const char *csd_simd_memchr(const char *buf, uint8_t needle, size_t len) {
    if (len == 0u) {
        return nullptr;
    }
#if defined(__x86_64__)
#if defined(CSD_X86_STATIC_AVX512)
    return csd_memchr_avx512(buf, needle, len);
#elif defined(CSD_X86_STATIC_AVX2)
    return csd_memchr_avx2(buf, needle, len);
#else
    uint32_t caps = csd_x86_detect_caps();
    if (len >= 64u && (caps & CSD_X86_AVX512BW) != 0u) {
        return csd_memchr_avx512(buf, needle, len);
    }
    if ((caps & CSD_X86_AVX2) != 0u) {
        return csd_memchr_avx2(buf, needle, len);
    }
    return csd_memchr_sse2(buf, needle, len);
#endif
#else
    return ag_simd_memchr(buf, needle, len);
#endif
}

[[maybe_unused]] static const char *csd_simd_memrchr(const char *buf, uint8_t needle, size_t len) {
    if (len == 0u) {
        return nullptr;
    }
#if defined(__x86_64__)
#if defined(CSD_X86_STATIC_AVX512)
    return csd_memrchr_avx512(buf, needle, len);
#elif defined(CSD_X86_STATIC_AVX2)
    return csd_memrchr_avx2(buf, needle, len);
#else
    uint32_t caps = csd_x86_detect_caps();
    if (len >= 64u && (caps & CSD_X86_AVX512BW) != 0u) {
        return csd_memrchr_avx512(buf, needle, len);
    }
    if ((caps & CSD_X86_AVX2) != 0u) {
        return csd_memrchr_avx2(buf, needle, len);
    }
    return csd_memrchr_sse2(buf, needle, len);
#endif
#else
    size_t i = len;
    while (i > 0u) {
        --i;
        if ((uint8_t)buf[i] == needle) {
            return buf + i;
        }
    }
    return nullptr;
#endif
}

static const char *csd_find_lit_cs(const char *hay, size_t hlen, const char *needle, size_t nlen) {
    if (nlen == 0u) {
        return hay;
    }
    if (nlen > hlen) {
        return nullptr;
    }
    if (nlen == 1u) {
        return csd_simd_memchr(hay, (uint8_t)needle[0], hlen);
    }
#if defined(__x86_64__)
#if defined(CSD_X86_STATIC_AVX512)
    return csd_find_lit_cs_avx512(hay, hlen, needle, nlen);
#elif defined(CSD_X86_STATIC_AVX2)
    return csd_find_lit_cs_avx2(hay, hlen, needle, nlen);
#else
    uint32_t caps = csd_x86_detect_caps();
    if (hlen >= 64u && (caps & CSD_X86_AVX512BW) != 0u) {
        return csd_find_lit_cs_avx512(hay, hlen, needle, nlen);
    }
    if ((caps & CSD_X86_AVX2) != 0u) {
        return csd_find_lit_cs_avx2(hay, hlen, needle, nlen);
    }
    return csd_find_lit_cs_sse2(hay, hlen, needle, nlen);
#endif
#else
    uint8_t first = (uint8_t)needle[0];
    uint8_t last = (uint8_t)needle[nlen - 1u];
    size_t limit = hlen - nlen + 1u;
    size_t i = 0u;

#if defined(__aarch64__) && defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) &&         \
    (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
    uint8x16_t vfirst = vdupq_n_u8(first);
    uint8x16_t vlast = vdupq_n_u8(last);
    size_t last_off = nlen - 1u;

    while (i + 64u <= limit) {
        const uint8_t *p0 = (const uint8_t *)(hay + i);
        const uint8_t *p1 = p0 + last_off;
        uint8x16_t eq0 = vandq_u8(vceqq_u8(vld1q_u8(p0), vfirst), vceqq_u8(vld1q_u8(p1), vlast));
        uint8x16_t eq1 =
            vandq_u8(vceqq_u8(vld1q_u8(p0 + 16), vfirst), vceqq_u8(vld1q_u8(p1 + 16), vlast));
        uint8x16_t eq2 =
            vandq_u8(vceqq_u8(vld1q_u8(p0 + 32), vfirst), vceqq_u8(vld1q_u8(p1 + 32), vlast));
        uint8x16_t eq3 =
            vandq_u8(vceqq_u8(vld1q_u8(p0 + 48), vfirst), vceqq_u8(vld1q_u8(p1 + 48), vlast));
        uint8x16_t any = vorrq_u8(vorrq_u8(eq0, eq1), vorrq_u8(eq2, eq3));
        if (AG_UNLIKELY(vmaxvq_u8(any) != 0u)) {
            uint8x16_t eqs[4] = {eq0, eq1, eq2, eq3};
            for (size_t k = 0; k < 4u; ++k) {
                uint64_t m = vget_lane_u64(
                    vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(eqs[k]), 4)), 0);
                while (m != 0u) {
                    size_t bit = (size_t)((unsigned)__builtin_ctzll(m) >> 2);
                    const char *cand = hay + i + k * 16u + bit;
                    if (lit_mid_eq_cs(cand, needle, nlen)) {
                        return cand;
                    }
                    m &= ~(0xFULL << (bit << 2));
                }
            }
        }
        i += 64u;
    }

    while (i + 16u <= limit) {
        uint8x16_t h0 = vld1q_u8((const uint8_t *)(hay + i));
        uint8x16_t h1 = vld1q_u8((const uint8_t *)(hay + i + last_off));
        uint8x16_t eq = vandq_u8(vceqq_u8(h0, vfirst), vceqq_u8(h1, vlast));
        if (AG_UNLIKELY(vmaxvq_u8(eq) != 0u)) {
            uint64_t m =
                vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(eq), 4)), 0);
            while (m != 0u) {
                size_t bit = (size_t)((unsigned)__builtin_ctzll(m) >> 2);
                const char *cand = hay + i + bit;
                if (lit_mid_eq_cs(cand, needle, nlen)) {
                    return cand;
                }
                m &= ~(0xFULL << (bit << 2));
            }
        }
        i += 16u;
    }
#endif

    while (i < limit) {
        const char *p = (const char *)memchr(hay + i, first, limit - i);
        if (p == nullptr) {
            return nullptr;
        }
        if ((uint8_t)p[nlen - 1u] == last && lit_mid_eq_cs(p, needle, nlen)) {
            return p;
        }
        i = (size_t)(p - hay) + 1u;
    }
    return nullptr;
#endif
}

static const char *find_lit_ci(const char *hay, size_t hlen, const char *needle_lower,
                               size_t nlen) {
    if (nlen == 0u) {
        return hay;
    }
    if (nlen > hlen) {
        return nullptr;
    }
#if defined(__x86_64__)
#if defined(CSD_X86_STATIC_AVX512)
    return csd_find_lit_ci_avx512(hay, hlen, needle_lower, nlen);
#elif defined(CSD_X86_STATIC_AVX2)
    return csd_find_lit_ci_avx2(hay, hlen, needle_lower, nlen);
#else
    uint32_t caps = csd_x86_detect_caps();
    if (hlen >= 64u && (caps & CSD_X86_AVX512BW) != 0u) {
        return csd_find_lit_ci_avx512(hay, hlen, needle_lower, nlen);
    }
    if ((caps & CSD_X86_AVX2) != 0u) {
        return csd_find_lit_ci_avx2(hay, hlen, needle_lower, nlen);
    }
    return csd_find_lit_ci_sse2(hay, hlen, needle_lower, nlen);
#endif
#else
    uint8_t first_lo = (uint8_t)needle_lower[0];
    uint8_t last_lo = (uint8_t)needle_lower[nlen - 1u];
    bool first_alpha = (first_lo >= 'a' && first_lo <= 'z');
    bool last_alpha = (last_lo >= 'a' && last_lo <= 'z');
    size_t limit = hlen - nlen + 1u;
    size_t i = 0u;

#if defined(__aarch64__) && defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) &&         \
    (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
    uint8x16_t vfirst = vdupq_n_u8(first_lo);
    uint8x16_t vlast = vdupq_n_u8(last_lo);
    uint8x16_t vmask0 = vdupq_n_u8(first_alpha ? 0x20u : 0x00u);
    uint8x16_t vmask1 = vdupq_n_u8(last_alpha ? 0x20u : 0x00u);
    size_t last_off = nlen - 1u;

    while (i + 64u <= limit) {
        const uint8_t *p0 = (const uint8_t *)(hay + i);
        const uint8_t *p1 = p0 + last_off;
        uint8x16_t eq0 = vandq_u8(vceqq_u8(vorrq_u8(vld1q_u8(p0), vmask0), vfirst),
                                  vceqq_u8(vorrq_u8(vld1q_u8(p1), vmask1), vlast));
        uint8x16_t eq1 = vandq_u8(vceqq_u8(vorrq_u8(vld1q_u8(p0 + 16), vmask0), vfirst),
                                  vceqq_u8(vorrq_u8(vld1q_u8(p1 + 16), vmask1), vlast));
        uint8x16_t eq2 = vandq_u8(vceqq_u8(vorrq_u8(vld1q_u8(p0 + 32), vmask0), vfirst),
                                  vceqq_u8(vorrq_u8(vld1q_u8(p1 + 32), vmask1), vlast));
        uint8x16_t eq3 = vandq_u8(vceqq_u8(vorrq_u8(vld1q_u8(p0 + 48), vmask0), vfirst),
                                  vceqq_u8(vorrq_u8(vld1q_u8(p1 + 48), vmask1), vlast));
        uint8x16_t any = vorrq_u8(vorrq_u8(eq0, eq1), vorrq_u8(eq2, eq3));
        if (AG_UNLIKELY(vmaxvq_u8(any) != 0u)) {
            uint8x16_t eqs[4] = {eq0, eq1, eq2, eq3};
            for (size_t k = 0; k < 4u; ++k) {
                uint64_t m = vget_lane_u64(
                    vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(eqs[k]), 4)), 0);
                while (m != 0u) {
                    size_t bit = (size_t)((unsigned)__builtin_ctzll(m) >> 2);
                    const char *cand = hay + i + k * 16u + bit;
                    if (lit_mid_eq_ci(cand, needle_lower, nlen)) {
                        return cand;
                    }
                    m &= ~(0xFULL << (bit << 2));
                }
            }
        }
        i += 64u;
    }

    while (i + 16u <= limit) {
        uint8x16_t h0 = vorrq_u8(vld1q_u8((const uint8_t *)(hay + i)), vmask0);
        uint8x16_t h1 = vorrq_u8(vld1q_u8((const uint8_t *)(hay + i + last_off)), vmask1);
        uint8x16_t eq = vandq_u8(vceqq_u8(h0, vfirst), vceqq_u8(h1, vlast));
        if (AG_UNLIKELY(vmaxvq_u8(eq) != 0u)) {
            uint64_t m =
                vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(eq), 4)), 0);
            while (m != 0u) {
                size_t bit = (size_t)((unsigned)__builtin_ctzll(m) >> 2);
                const char *cand = hay + i + bit;
                if (lit_mid_eq_ci(cand, needle_lower, nlen)) {
                    return cand;
                }
                m &= ~(0xFULL << (bit << 2));
            }
        }
        i += 16u;
    }
#endif

    for (; i < limit; ++i) {
        if (ascii_lower((unsigned char)hay[i]) == first_lo &&
            ascii_lower((unsigned char)hay[i + nlen - 1u]) == last_lo &&
            lit_mid_eq_ci(hay + i, needle_lower, nlen)) {
            return hay + i;
        }
    }
    return nullptr;
#endif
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
    return csd_find_lit_cs(hay, hlen, eng->prefilter, eng->prefilter_len);
}

#if defined(AGENTIC_HAVE_PCRE2) && AGENTIC_HAVE_PCRE2
AG_INLINE size_t find_prev_nl(const char *data, size_t floor_off, size_t pos) {
    if (pos <= floor_off) {
        return floor_off;
    }
    const char *p = csd_simd_memrchr(data + floor_off, '\n', pos - floor_off);
    return p != nullptr ? (size_t)(p - data) + 1u : floor_off;
}
#endif

AG_INLINE size_t csd_max_output_bytes(size_t input_len) {
    constexpr size_t BASE_CAP = 64u * 1024u * 1024u;
    size_t scaled = 0;
    if (ckd_mul(&scaled, input_len, 4u)) {
        return SIZE_MAX;
    }
    return scaled > BASE_CAP ? scaled : BASE_CAP;
}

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
        const size_t max_out = csd_max_output_bytes(input_len);
        size_t count = 0;
        for (size_t i = 0; i <= input_len; ++i) {
            if (max_r == 0 || count < max_r) {
                size_t next_len = 0;
                if (rlen > 0 && (ckd_add(&next_len, out->len, rlen) || next_len > max_out ||
                                 !ag_buf_append(out, repl, rlen))) {
                    return false;
                }
                count++;
            }
            if (i < input_len) {
                if (out->len >= max_out || !ag_buf_append_ch(out, input[i])) {
                    return false;
                }
            }
        }
        if (out->data == nullptr) {
            if (!csd_buf_reserve_tight(out, 1u)) {
                return false;
            }
            out->data[0] = '\0';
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
                 : csd_find_lit_cs(input + scan_pos, input_len - scan_pos, needle, nlen);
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
    size_t est = input_len + (rlen > nlen ? 8192u : 16u);
    if (!csd_buf_reserve_tight(out, est)) {
        return false;
    }

    size_t copy_from = 0;
    size_t count = 0;
    const size_t max_out = csd_max_output_bytes(input_len);
    if (!ci && !word) {
        while (hit != nullptr) {
            size_t moff = (size_t)(hit - input);
            if (!csd_buf_append_raw(out, input + copy_from, moff - copy_from)) {
                return false;
            }
            size_t next_len = 0;
            if (rlen > 0 && (ckd_add(&next_len, out->len, rlen) || next_len > max_out ||
                             !csd_buf_append_raw(out, repl, rlen))) {
                return false;
            }
            count++;
            copy_from = moff + nlen;
            if (max_r > 0 && count >= max_r) {
                break;
            }
            hit = (copy_from + nlen <= input_len)
                      ? csd_find_lit_cs(input + copy_from, input_len - copy_from, needle, nlen)
                      : nullptr;
        }
    } else {
        while (hit != nullptr) {
            size_t moff = (size_t)(hit - input);
            if (!csd_buf_append_raw(out, input + copy_from, moff - copy_from)) {
                return false;
            }
            size_t next_len = 0;
            if (rlen > 0 && (ckd_add(&next_len, out->len, rlen) || next_len > max_out ||
                             !csd_buf_append_raw(out, repl, rlen))) {
                return false;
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
                    ci ? find_lit_ci(input + scan_pos, input_len - scan_pos, eng->lit_find_lower,
                                     nlen)
                       : csd_find_lit_cs(input + scan_pos, input_len - scan_pos, needle, nlen);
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
    }

    if (copy_from < input_len) {
        if (!csd_buf_append_raw(out, input + copy_from, input_len - copy_from)) {
            return false;
        }
    }
    if (out->data == nullptr) {
        if (!csd_buf_reserve_tight(out, 1u)) {
            return false;
        }
    }
    out->data[out->len] = '\0';
    *out_replacements = count;
    return true;
}

static size_t replace_literal_inplace_cs(const csd_engine_t *eng, char *buf, size_t len) {
    const char *needle = eng->lit_find;
    size_t nlen = eng->lit_find_len;
    const char *repl = eng->repl_lit_buf;
    size_t pos = 0u;
    size_t count = 0u;
    while (pos + nlen <= len) {
        const char *hit = csd_find_lit_cs(buf + pos, len - pos, needle, nlen);
        if (hit == nullptr) {
            break;
        }
        size_t moff = (size_t)(hit - buf);
        memcpy(buf + moff, repl, nlen);
        count++;
        pos = moff + nlen;
    }
    return count;
}

static size_t count_literal_matches(const csd_engine_t *eng, const char *input, size_t input_len) {
    const char *needle = eng->lit_find;
    size_t nlen = eng->lit_find_len;
    bool ci = (eng->flags & CSD_FLAG_ICASE) != 0;
    bool word = (eng->mode == CSD_MODE_LITERAL_WORD);
    size_t pos = 0u;
    size_t count = 0u;
    while (pos + nlen <= input_len) {
        const char *hit =
            ci ? find_lit_ci(input + pos, input_len - pos, eng->lit_find_lower, nlen)
               : csd_find_lit_cs(input + pos, input_len - pos, needle, nlen);
        if (hit == nullptr) {
            break;
        }
        size_t moff = (size_t)(hit - input);
        if (!word || has_word_boundaries(input, input_len, moff, nlen)) {
            count++;
            pos = moff + nlen;
        } else {
            pos = moff + 1u;
        }
    }
    return count;
}

#if defined(AGENTIC_HAVE_PCRE2) && AGENTIC_HAVE_PCRE2
static bool append_pcre2_repl_cased(const csd_engine_t *eng, const char *input,
                                    const PCRE2_SIZE *ovector, int rc, ag_buf_t *out,
                                    size_t max_out) {
    int mode = 0;
    int one = 0;
    for (size_t i = 0; i < eng->repl_seg_count; ++i) {
        const csd_repl_seg_t *seg = &eng->repl_segs[i];
        switch (seg->kind) {
        case CSD_SEG_LIT:
            if (!csd_buf_append_cased(out, eng->repl_lit_buf + seg->off, seg->len, &mode, &one,
                                      max_out)) {
                return false;
            }
            break;
        case CSD_SEG_GROUP_NUM:
            if (seg->grp < (uint32_t)rc) {
                PCRE2_SIZE s = ovector[2u * seg->grp];
                PCRE2_SIZE e = ovector[2u * seg->grp + 1u];
                if (s != PCRE2_UNSET && e != PCRE2_UNSET && e > s) {
                    if (!csd_buf_append_cased(out, input + s, e - s, &mode, &one, max_out)) {
                        return false;
                    }
                }
            }
            break;
        case CSD_SEG_UPPER_ONE:
            one = 1;
            break;
        case CSD_SEG_LOWER_ONE:
            one = 2;
            break;
        case CSD_SEG_UPPER_ALL:
            mode = 1;
            one = 0;
            break;
        case CSD_SEG_LOWER_ALL:
            mode = 2;
            one = 0;
            break;
        case CSD_SEG_CASE_END:
            mode = 0;
            one = 0;
            break;
        }
    }
    return true;
}

AG_INLINE bool append_pcre2_repl(const csd_engine_t *eng, const char *input,
                                 const PCRE2_SIZE *ovector, int rc, ag_buf_t *out,
                                 size_t max_out) {
    if (eng->repl_is_plain) {
        size_t next_len = 0;
        if (eng->repl_lit_len == 0u) {
            return true;
        }
        if (ckd_add(&next_len, out->len, eng->repl_lit_len) || next_len > max_out) {
            return false;
        }
        return csd_buf_append_raw(out, eng->repl_lit_buf, eng->repl_lit_len);
    }
    if (AG_UNLIKELY(eng->repl_has_case)) {
        return append_pcre2_repl_cased(eng, input, ovector, rc, out, max_out);
    }
    for (size_t i = 0; i < eng->repl_seg_count; ++i) {
        const csd_repl_seg_t *seg = &eng->repl_segs[i];
        if (seg->kind == CSD_SEG_LIT) {
            size_t next_len = 0;
            if (ckd_add(&next_len, out->len, seg->len) || next_len > max_out ||
                !csd_buf_append_raw(out, eng->repl_lit_buf + seg->off, seg->len)) {
                return false;
            }
        } else {
            if (seg->grp < (uint32_t)rc) {
                PCRE2_SIZE s = ovector[2u * seg->grp];
                PCRE2_SIZE e = ovector[2u * seg->grp + 1u];
                if (s != PCRE2_UNSET && e != PCRE2_UNSET && e >= s) {
                    size_t glen = e - s;
                    size_t next_len = 0;
                    if (glen > 0 && (ckd_add(&next_len, out->len, glen) || next_len > max_out ||
                                     !csd_buf_append_raw(out, input + s, glen))) {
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
    pcre2_match_context *mctx = pcre2_get_mctx();
    if (eng->pcre2_jit) {
        int rc = P2_JIT_MATCH(code, subj, subj_len, pos, match_opts, md, mctx);
        if (AG_UNLIKELY(rc == PCRE2_ERROR_JIT_STACKLIMIT)) {
            rc = P2_MATCH(code, subj, subj_len, pos, match_opts, md, mctx);
        }
        return rc;
    }
    return P2_MATCH(code, subj, subj_len, pos, match_opts, md, mctx);
}

static bool replace_pcre2(const csd_engine_t *eng, csd_worker_ctx_t *wctx, const char *input,
                          size_t input_len, size_t max_r, ag_buf_t *out, size_t *out_replacements) {
    const pcre2_code *code = (const pcre2_code *)eng->re_pcre2;
    const size_t max_out = csd_max_output_bytes(input_len);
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
    if (input == nullptr) {
        input = "";
        input_len = 0;
    }
    PCRE2_SPTR subj = (PCRE2_SPTR)input;

    // Fast path 1: Mandatory literal PREFIX prefilter (e.g. "status=" from "status=([0-9]+)")
    // SIMD jumps straight to candidate prefix offsets before invoking PCRE2 JIT!
    if (eng->prefilter_len > 0 && eng->prefilter_is_prefix && !eng->has_bol_anchor) {
        bool bound_to_line = !eng->can_match_newline && !eng->has_eol_anchor;
        size_t cached_line_end = 0;
        bool has_cached_line = false;
        while (pos < input_len) {
            const char *hit = prefilter_find(eng, input + pos, input_len - pos);
            if (hit == nullptr) {
                break;
            }
            size_t cand = (size_t)(hit - input);
            size_t subj_end = input_len;
            if (bound_to_line) {
                if (has_cached_line && cand < cached_line_end) {
                    subj_end = cached_line_end;
                } else {
                    size_t after_lit = cand + eng->prefilter_len;
                    const char *nl =
                        csd_simd_memchr(input + after_lit, '\n', input_len - after_lit);
                    subj_end = nl != nullptr ? (size_t)(nl - input) : input_len;
                    cached_line_end = subj_end;
                    has_cached_line = true;
                }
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
                if (!csd_buf_reserve_tight(out, input_len + 8192u)) {
                    ok = false;
                    break;
                }
                started_out = true;
            }
            if (!csd_buf_append_raw(out, input + copy_from, mstart - copy_from)) {
                ok = false;
                break;
            }
            if (!append_pcre2_repl(eng, input, ov, rc, out, max_out)) {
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
            const char *nl = csd_simd_memchr(input + after_lit, '\n', input_len - after_lit);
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
                    if (!csd_buf_reserve_tight(out, input_len + (input_len / 16u) + 64u)) {
                        ok = false;
                        break;
                    }
                    started_out = true;
                }
                if (!csd_buf_append_raw(out, input + copy_from, mstart - copy_from)) {
                    ok = false;
                    break;
                }
                if (!append_pcre2_repl(eng, input + line_start, ov, rc, out, max_out)) {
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
            if (!csd_buf_reserve_tight(out, input_len + (input_len / 16u) + 64u)) {
                ok = false;
                break;
            }
            started_out = true;
        }

        if (!csd_buf_append_raw(out, input + copy_from, mstart - copy_from)) {
            ok = false;
            break;
        }
        if (!append_pcre2_repl(eng, input, ov, rc, out, max_out)) {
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
            if (!csd_buf_append_raw(out, input + copy_from, input_len - copy_from)) {
                ok = false;
            }
        }
        if (ok) {
            if (out->data == nullptr) {
                if (!csd_buf_reserve_tight(out, 1u)) {
                    ok = false;
                }
            }
            if (ok) {
                out->data[out->len] = '\0';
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

static bool append_posix_repl_cased(const csd_engine_t *eng, const char *base,
                                    const regmatch_t *pmatch, size_t nmatch, ag_buf_t *out,
                                    size_t max_out) {
    int mode = 0;
    int one = 0;
    for (size_t i = 0; i < eng->repl_seg_count; ++i) {
        const csd_repl_seg_t *seg = &eng->repl_segs[i];
        switch (seg->kind) {
        case CSD_SEG_LIT:
            if (!csd_buf_append_cased(out, eng->repl_lit_buf + seg->off, seg->len, &mode, &one,
                                      max_out)) {
                return false;
            }
            break;
        case CSD_SEG_GROUP_NUM:
            if (seg->grp < nmatch) {
                regoff_t s = pmatch[seg->grp].rm_so;
                regoff_t e = pmatch[seg->grp].rm_eo;
                if (s >= 0 && e > s) {
                    if (!csd_buf_append_cased(out, base + s, (size_t)(e - s), &mode, &one,
                                              max_out)) {
                        return false;
                    }
                }
            }
            break;
        case CSD_SEG_UPPER_ONE:
            one = 1;
            break;
        case CSD_SEG_LOWER_ONE:
            one = 2;
            break;
        case CSD_SEG_UPPER_ALL:
            mode = 1;
            one = 0;
            break;
        case CSD_SEG_LOWER_ALL:
            mode = 2;
            one = 0;
            break;
        case CSD_SEG_CASE_END:
            mode = 0;
            one = 0;
            break;
        }
    }
    if (out->data != nullptr) {
        out->data[out->len] = '\0';
    }
    return true;
}

static bool append_posix_repl(const csd_engine_t *eng, const char *base, const regmatch_t *pmatch,
                              size_t nmatch, ag_buf_t *out, size_t max_out) {
    if (eng->repl_is_plain) {
        size_t next_len = 0;
        if (eng->repl_lit_len == 0) {
            return true;
        }
        if (ckd_add(&next_len, out->len, eng->repl_lit_len) || next_len > max_out) {
            return false;
        }
        return ag_buf_append(out, eng->repl_lit_buf, eng->repl_lit_len);
    }
    if (AG_UNLIKELY(eng->repl_has_case)) {
        return append_posix_repl_cased(eng, base, pmatch, nmatch, out, max_out);
    }
    for (size_t i = 0; i < eng->repl_seg_count; ++i) {
        const csd_repl_seg_t *seg = &eng->repl_segs[i];
        if (seg->kind == CSD_SEG_LIT) {
            size_t next_len = 0;
            if (ckd_add(&next_len, out->len, seg->len) || next_len > max_out ||
                !ag_buf_append(out, eng->repl_lit_buf + seg->off, seg->len)) {
                return false;
            }
        } else if (seg->grp < nmatch) {
            regoff_t s = pmatch[seg->grp].rm_so;
            regoff_t e = pmatch[seg->grp].rm_eo;
            if (s >= 0 && e >= s) {
                size_t glen = (size_t)(e - s);
                size_t next_len = 0;
                if (glen > 0 && (ckd_add(&next_len, out->len, glen) || next_len > max_out ||
                                 !ag_buf_append(out, base + s, glen))) {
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
        if (!append_posix_repl(eng, repl_base, pmatch, nmatch, out, csd_max_output_bytes(input_len))) {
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

static bool csd_engines_replace_with_budgets(const csd_engine_t *engines, size_t engine_count,
                                             csd_worker_ctx_t *wctxs, const char *input,
                                             size_t input_len, size_t *expr_counts, ag_buf_t *out,
                                             ag_buf_t *scratch, size_t *out_replacements) {
    *out_replacements = 0;
    if (engine_count == 0) {
        return true;
    }
    if (engine_count == 1) {
        size_t max_r = engines[0].max_replacements;
        if (expr_counts != nullptr && max_r > 0) {
            if (expr_counts[0] >= max_r) {
                return true;
            }
            max_r -= expr_counts[0];
        }
        size_t cnt = 0;
        if (!csd_engine_replace_limit(&engines[0], wctxs != nullptr ? &wctxs[0] : nullptr, input,
                                      input_len, max_r, out, &cnt)) {
            return false;
        }
        if (expr_counts != nullptr) {
            expr_counts[0] += cnt;
        }
        *out_replacements = cnt;
        return true;
    }

    ag_buf_t local_scratch;
    ag_buf_init(&local_scratch);
    ag_buf_t *scr = (scratch != nullptr) ? scratch : &local_scratch;

    const char *cur_data = input;
    size_t cur_len = input_len;
    int cur_owner = -1; // -1 = input, 0 = out, 1 = scr
    size_t total = 0;
    bool ok = true;

    for (size_t e = 0; e < engine_count; ++e) {
        size_t max_r = engines[e].max_replacements;
        if (expr_counts != nullptr && max_r > 0) {
            if (expr_counts[e] >= max_r) {
                continue;
            }
            max_r -= expr_counts[e];
        }
        ag_buf_t *dst = (cur_owner == 0) ? scr : out;
        size_t cnt = 0;
        if (!csd_engine_replace_limit(&engines[e], wctxs != nullptr ? &wctxs[e] : nullptr, cur_data,
                                      cur_len, max_r, dst, &cnt)) {
            ok = false;
            break;
        }
        if (cnt > 0) {
            total += cnt;
            if (expr_counts != nullptr) {
                expr_counts[e] += cnt;
            }
            cur_data = dst->data;
            cur_len = dst->len;
            cur_owner = (dst == out) ? 0 : 1;
        }
    }

    if (ok && total > 0 && cur_owner == 1) {
        ag_buf_t tmp = *out;
        *out = *scr;
        *scr = tmp;
    }
    ag_buf_destroy(&local_scratch);
    if (ok) {
        *out_replacements = total;
    }
    return ok;
}

bool csd_engines_replace(const csd_engine_t *engines, size_t engine_count, csd_worker_ctx_t *wctxs,
                         const char *input, size_t input_len, ag_buf_t *out, ag_buf_t *scratch,
                         size_t *out_replacements) {
    return csd_engines_replace_with_budgets(engines, engine_count, wctxs, input, input_len, nullptr,
                                            out, scratch, out_replacements);
}

bool csd_validate_backup_suffix(const char *suffix) {
    if (suffix == nullptr || suffix[0] == '\0') {
        return false;
    }
    return strchr(suffix, '/') == nullptr;
}

// ============================================================================
// Streaming 256 KiB Chunked Replacement (O(1) RSS for Stdin, Pipes & Large Files)
// ============================================================================

constexpr size_t CSD_STREAM_CHUNK = 256u * 1024u;

static int open_atomic_tmp(const char *path, char **tmpl_out, char *err_buf, size_t err_cap) {
    const char *slash = strrchr(path, '/');
    size_t dir_len = slash != nullptr ? (size_t)(slash - path + 1) : 0;
    static const char suffix[] = ".csd.XXXXXX";
    size_t tmpl_len = 0;
    if (ckd_add(&tmpl_len, dir_len, sizeof(suffix))) {
        set_err(err_buf, err_cap, "path too long");
        return -1;
    }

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
    (void)fcntl(fd, F_SETFD, FD_CLOEXEC);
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

static bool copy_fd_all(int src_fd, int dst_fd, const char *orig_path, const char *bak_path,
                        char *err_buf, size_t err_cap) {
    char buf[65536];
    for (;;) {
        ssize_t n = read(src_fd, buf, sizeof(buf));
        if (n < 0) {
            if (errno == EINTR) continue;
            if (err_buf != nullptr && err_cap > 0) {
                (void)snprintf(err_buf, err_cap, "backup read failed for %s: %s", orig_path,
                               strerror(errno));
            }
            return false;
        }
        if (n == 0) {
            return true;
        }
        if (!ag_write_all_fd(dst_fd, buf, (size_t)n)) {
            if (err_buf != nullptr && err_cap > 0) {
                (void)snprintf(err_buf, err_cap, "backup write failed for %s: %s", bak_path,
                               strerror(errno));
            }
            return false;
        }
    }
}

static bool csd_create_backup_file(const char *orig_path, const char *backup_suffix,
                                   const struct stat *expected_st, char *err_buf, size_t err_cap) {
    if (backup_suffix == nullptr || backup_suffix[0] == '\0') {
        return true;
    }
    if (!csd_validate_backup_suffix(backup_suffix)) {
        set_err(err_buf, err_cap, "invalid backup suffix");
        return false;
    }

    size_t plen = strlen(orig_path);
    size_t slen = strlen(backup_suffix);
    size_t total = 0;
    if (ckd_add(&total, plen, slen) || ckd_add(&total, total, 1u)) {
        set_err(err_buf, err_cap, "backup path too long");
        return false;
    }

    char *bak_path = (char *)malloc(total);
    if (bak_path == nullptr) {
        set_err(err_buf, err_cap, "out of memory");
        return false;
    }
    memcpy(bak_path, orig_path, plen);
    memcpy(bak_path + plen, backup_suffix, slen);
    bak_path[plen + slen] = '\0';

    struct stat bst;
    bool bak_exists = false;
    if (lstat(bak_path, &bst) == 0) {
        if (S_ISLNK(bst.st_mode)) {
            if (err_buf != nullptr && err_cap > 0) {
                (void)snprintf(err_buf, err_cap, "refusing to create backup over symlink %s",
                               bak_path);
            }
            free(bak_path);
            return false;
        }
        if (!S_ISREG(bst.st_mode)) {
            if (err_buf != nullptr && err_cap > 0) {
                (void)snprintf(err_buf, err_cap, "refusing to create backup over non-regular file %s",
                               bak_path);
            }
            free(bak_path);
            return false;
        }
        bak_exists = true;
    } else if (errno != ENOENT) {
        if (err_buf != nullptr && err_cap > 0) {
            (void)snprintf(err_buf, err_cap, "lstat failed for backup %s: %s", bak_path,
                           strerror(errno));
        }
        free(bak_path);
        return false;
    }

    int sfd = open(orig_path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    if (sfd < 0) {
        int saved = errno;
        if (err_buf != nullptr && err_cap > 0) {
            if (saved == ELOOP) {
                (void)snprintf(err_buf, err_cap, "refusing to back up symlink %s", orig_path);
            } else {
                (void)snprintf(err_buf, err_cap, "backup open failed for %s: %s", orig_path,
                               strerror(saved));
            }
        }
        free(bak_path);
        return false;
    }

    struct stat sst;
    if (fstat(sfd, &sst) != 0 || !S_ISREG(sst.st_mode) ||
        (expected_st != nullptr &&
         (sst.st_dev != expected_st->st_dev || sst.st_ino != expected_st->st_ino))) {
        close(sfd);
        if (err_buf != nullptr && err_cap > 0) {
            (void)snprintf(err_buf, err_cap, "refusing to back up changed or non-regular file %s",
                           orig_path);
        }
        free(bak_path);
        return false;
    }

    mode_t bmode = (expected_st != nullptr ? expected_st->st_mode : sst.st_mode) & (mode_t)0777;
    bool ok = false;

    if (!bak_exists) {
        int bfd = open(bak_path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, bmode);
        if (bfd < 0) {
            int saved = errno;
            close(sfd);
            if (err_buf != nullptr && err_cap > 0) {
                if (saved == ELOOP || saved == EEXIST) {
                    (void)snprintf(err_buf, err_cap,
                                   "refusing to create backup over existing/symlink path %s",
                                   bak_path);
                } else {
                    (void)snprintf(err_buf, err_cap, "backup create failed for %s: %s", bak_path,
                                   strerror(saved));
                }
            }
            free(bak_path);
            return false;
        }
        ok = copy_fd_all(sfd, bfd, orig_path, bak_path, err_buf, err_cap);
        if (ok && fchmod(bfd, bmode) != 0) {
            int saved = errno;
            if (err_buf != nullptr && err_cap > 0) {
                (void)snprintf(err_buf, err_cap, "backup fchmod failed for %s: %s", bak_path,
                               strerror(saved));
            }
            ok = false;
        }
        if (close(bfd) != 0 && ok) {
            int saved = errno;
            if (err_buf != nullptr && err_cap > 0) {
                (void)snprintf(err_buf, err_cap, "backup close failed for %s: %s", bak_path,
                               strerror(saved));
            }
            ok = false;
        }
        if (!ok) {
            (void)unlink(bak_path);
        }
    } else {
        char *bak_tmp = nullptr;
        int tfd = open_atomic_tmp(bak_path, &bak_tmp, err_buf, err_cap);
        if (tfd >= 0) {
            ok = copy_fd_all(sfd, tfd, orig_path, bak_path, err_buf, err_cap);
            if (ok && fchmod(tfd, bmode) != 0) {
                int saved = errno;
                if (err_buf != nullptr && err_cap > 0) {
                    (void)snprintf(err_buf, err_cap, "backup fchmod failed for %s: %s", bak_path,
                                   strerror(saved));
                }
                ok = false;
            }
            if (close(tfd) != 0 && ok) {
                int saved = errno;
                if (err_buf != nullptr && err_cap > 0) {
                    (void)snprintf(err_buf, err_cap, "backup close failed for %s: %s", bak_path,
                                   strerror(saved));
                }
                ok = false;
            }
            if (ok) {
                struct stat post_bst;
                if (lstat(bak_path, &post_bst) != 0 || !S_ISREG(post_bst.st_mode) ||
                    post_bst.st_dev != bst.st_dev || post_bst.st_ino != bst.st_ino) {
                    if (err_buf != nullptr && err_cap > 0) {
                        (void)snprintf(err_buf, err_cap,
                                       "refusing to overwrite changed or symlink backup %s",
                                       bak_path);
                    }
                    ok = false;
                } else if (rename(bak_tmp, bak_path) != 0) {
                    int saved = errno;
                    if (err_buf != nullptr && err_cap > 0) {
                        (void)snprintf(err_buf, err_cap, "backup rename failed for %s: %s",
                                       bak_path, strerror(saved));
                    }
                    ok = false;
                }
            }
            if (!ok) {
                (void)unlink(bak_tmp);
            }
            free(bak_tmp);
        }
    }

    close(sfd);
    free(bak_path);
    return ok;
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
    const char *backup_suffix;
    mode_t target_mode;
    uid_t target_uid;
    gid_t target_gid;
    dev_t target_dev;
    ino_t target_ino;
    bool has_target_id;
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
                             const struct stat *target_st, const char *backup_suffix) {
    memset(sw, 0, sizeof(*sw));
    sw->kind = SW_LAZY_TMP;
    sw->fd = -1;
    sw->src_fd = src_fd;
    sw->target_path = target_path;
    sw->backup_suffix = backup_suffix;
    if (target_st != nullptr) {
        sw->target_mode = target_st->st_mode;
        sw->target_uid = target_st->st_uid;
        sw->target_gid = target_st->st_gid;
        sw->target_dev = target_st->st_dev;
        sw->target_ino = target_st->st_ino;
        sw->has_target_id = true;
    }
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
    int tfd = open_atomic_tmp(sw->target_path, &sw->tmp_path, err_buf, err_cap);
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
        size_t got = (size_t)n;
        if (alloc_buf && off + got == prefix_len && got < sw->cap) {
            // Keep trailing sub-block bytes buffered so subsequent writes stay page-aligned
            sw->len = got;
            off += got;
            break;
        }
        if (!ag_write_all_fd(sw->fd, sw->buf, got)) {
            if (err_buf != nullptr && err_cap > 0) {
                (void)snprintf(err_buf, err_cap, "write failed for %s: %s", sw->target_path,
                               strerror(errno));
            }
            sw->err = true;
            return false;
        }
        off += got;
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
    if (len > sw->cap - sw->len) {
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

AG_INLINE bool sw_write_fast(stream_writer_t *sw, const char *data, size_t len) {
    if (AG_LIKELY(sw->activated && len <= sw->cap - sw->len)) {
        if (len > 0u) {
            memcpy(sw->buf + sw->len, data, len);
            sw->len += len;
        }
        return true;
    }
    return sw_write(sw, data, len);
}

static bool sw_write_aligned(stream_writer_t *sw, const char *data, size_t len) {
    if (!sw->activated || len == 0u) {
        return true;
    }
    if (sw->cap == 0u) {
        if (!ag_write_all_fd(sw->fd, data, len)) {
            sw->err = true;
            return false;
        }
        return true;
    }
    if (sw->len > 0u) {
        size_t space = sw->cap - sw->len;
        if (len < space) {
            memcpy(sw->buf + sw->len, data, len);
            sw->len += len;
            return true;
        }
        memcpy(sw->buf + sw->len, data, space);
        if (!ag_write_all_fd(sw->fd, sw->buf, sw->cap)) {
            sw->err = true;
            return false;
        }
        sw->len = 0u;
        data += space;
        len -= space;
    }
    while (len >= sw->cap) {
        if (!ag_write_all_fd(sw->fd, data, sw->cap)) {
            sw->err = true;
            return false;
        }
        data += sw->cap;
        len -= sw->cap;
    }
    if (len > 0u) {
        memcpy(sw->buf, data, len);
        sw->len = len;
    }
    return true;
}

static bool sw_write_chunk(stream_writer_t *sw, const char *data, size_t len) {
    return sw_write_aligned(sw, data, len);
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
            if (sw->has_target_id) {
                (void)fchown(sw->fd, sw->target_uid, sw->target_gid);
            }
            if (fchmod(sw->fd, sw->target_mode & (mode_t)0777) != 0) {
                int saved = errno;
                close(sw->fd);
                unlink(sw->tmp_path);
                if (err_buf != nullptr && err_cap > 0) {
                    (void)snprintf(err_buf, err_cap, "fchmod failed for %s: %s", sw->target_path,
                                   strerror(saved));
                }
                ok = false;
            } else if (close(sw->fd) != 0) {
                int saved = errno;
                unlink(sw->tmp_path);
                if (err_buf != nullptr && err_cap > 0) {
                    (void)snprintf(err_buf, err_cap, "close failed for %s: %s", sw->target_path,
                                   strerror(saved));
                }
                ok = false;
            } else {
                struct stat post_st;
                if (lstat(sw->target_path, &post_st) != 0 || !S_ISREG(post_st.st_mode) ||
                    (sw->has_target_id &&
                     (post_st.st_dev != sw->target_dev || post_st.st_ino != sw->target_ino))) {
                    unlink(sw->tmp_path);
                    if (err_buf != nullptr && err_cap > 0) {
                        (void)snprintf(err_buf, err_cap,
                                       "refusing to replace changed or non-regular target %s",
                                       sw->target_path);
                    }
                    ok = false;
                } else if (sw->backup_suffix != nullptr &&
                           !csd_create_backup_file(sw->target_path, sw->backup_suffix, &post_st,
                                                   err_buf, err_cap)) {
                    unlink(sw->tmp_path);
                    ok = false;
                } else if (rename(sw->tmp_path, sw->target_path) != 0) {
                    int saved = errno;
                    unlink(sw->tmp_path);
                    if (err_buf != nullptr && err_cap > 0) {
                        (void)snprintf(err_buf, err_cap, "rename failed for %s: %s",
                                       sw->target_path, strerror(saved));
                    }
                    ok = false;
                }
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
                const char *hit = csd_find_lit_cs(buf + pos, total - pos, needle, nlen);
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
                if (sw->activated && !sw_write_fast(sw, buf + pos, safe_end - pos)) {
                    ok = false;
                    break;
                }
                pos = safe_end;
                break;
            }
            const char *hit =
                ci ? find_lit_ci(buf + pos, total - pos, eng->lit_find_lower, nlen)
                   : csd_find_lit_cs(buf + pos, total - pos, needle, nlen);
            if (hit == nullptr) {
                if (sw->activated && !sw_write_fast(sw, buf + pos, safe_end - pos)) {
                    ok = false;
                    break;
                }
                pos = safe_end;
                break;
            }
            size_t moff = (size_t)(hit - buf);
            if (moff >= safe_end) {
                if (sw->activated && !sw_write_fast(sw, buf + pos, safe_end - pos)) {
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
                    if (sw->activated && !sw_write_fast(sw, buf + pos, adv - pos)) {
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
            } else if (sw->activated && moff > pos && !sw_write_fast(sw, buf + pos, moff - pos)) {
                ok = false;
                break;
            }
            if (sw->activated && rlen > 0 && !sw_write_fast(sw, repl, rlen)) {
                ok = false;
                break;
            }
            count++;
            pos = moff + nlen;
            if (max_r > 0 && count >= max_r) {
                if (sw->activated) {
                    if (pos < total && !sw_write_fast(sw, buf + pos, total - pos)) {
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
                    if (!csd_buf_append_raw(&out_buf, "\n", 1u)) {
                        set_err(err_buf, err_cap, "out of memory");
                        ok = false;
                        break;
                    }
                    out_buf.data[out_buf.len] = '\0';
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
                           const char *path, const struct stat *target_st, int out_fd,
                           const char *backup_suffix, size_t *out_replacements, char *err_buf,
                           size_t err_cap) {
    stream_writer_t sw;
    if (mode == CSD_FAST_STDOUT) {
        if (!sw_init_fd(&sw, out_fd)) {
            set_err(err_buf, err_cap, "out of memory");
            return false;
        }
    } else if (mode == CSD_FAST_IN_PLACE) {
        sw_init_lazy_tmp(&sw, in_fd, path, target_st, backup_suffix);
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
        return stream_file_fd(eng, in_fd, CSD_FAST_STDOUT, nullptr, nullptr, out_fd, nullptr,
                              out_replacements, err_buf, err_cap);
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

static bool engines_all_stream_lines(const csd_engine_t *engines, size_t engine_count) {
    for (size_t e = 0; e < engine_count; ++e) {
        if (!engines[e].can_stream_lines) {
            return false;
        }
    }
    return engine_count > 0;
}

static bool stream_multi_lines_sink(const csd_engine_t *engines, size_t engine_count,
                                    csd_worker_ctx_t *wctxs, int in_fd, stream_writer_t *sw,
                                    size_t *out_replacements, char *err_buf, size_t err_cap) {
    ag_buf_t in_buf;
    ag_buf_t out_buf;
    ag_buf_t scratch_buf;
    ag_buf_init(&in_buf);
    ag_buf_init(&out_buf);
    ag_buf_init(&scratch_buf);

    csd_worker_ctx_t *local_wctxs = nullptr;
    if (wctxs == nullptr) {
        local_wctxs = (csd_worker_ctx_t *)calloc(engine_count, sizeof(csd_worker_ctx_t));
        if (local_wctxs == nullptr) {
            set_err(err_buf, err_cap, "out of memory");
            return false;
        }
        for (size_t e = 0; e < engine_count; ++e) {
            csd_worker_ctx_init(&local_wctxs[e], &engines[e]);
        }
        wctxs = local_wctxs;
    }

    size_t *expr_counts = (size_t *)calloc(engine_count, sizeof(size_t));
    if (expr_counts == nullptr || !ag_buf_reserve(&in_buf, CSD_STREAM_CHUNK - 1u)) {
        free(expr_counts);
        if (local_wctxs != nullptr) {
            for (size_t e = 0; e < engine_count; ++e) {
                csd_worker_ctx_destroy(&local_wctxs[e]);
            }
            free(local_wctxs);
        }
        ag_buf_destroy(&in_buf);
        set_err(err_buf, err_cap, "out of memory");
        return false;
    }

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
            size_t chunk_count = 0;
            if (!csd_engines_replace_with_budgets(engines, engine_count, wctxs, in_buf.data,
                                                  proc_len, expr_counts, &out_buf, &scratch_buf,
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
                    if (!csd_buf_append_raw(&out_buf, "\n", 1u)) {
                        set_err(err_buf, err_cap, "out of memory");
                        ok = false;
                        break;
                    }
                    out_buf.data[out_buf.len] = '\0';
                    src = out_buf.data;
                    slen = out_buf.len;
                } else if (strip_tail_nl) {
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

            shrink_in_buf(&in_buf);
            if (out_buf.cap > CSD_STREAM_CHUNK * 2u) {
                ag_buf_destroy(&out_buf);
            }
            if (scratch_buf.cap > CSD_STREAM_CHUNK * 2u) {
                ag_buf_destroy(&scratch_buf);
            }

            bool all_capped = true;
            for (size_t e = 0; e < engine_count; ++e) {
                if (engines[e].max_replacements == 0 ||
                    expr_counts[e] < engines[e].max_replacements) {
                    all_capped = false;
                    break;
                }
            }
            if (all_capped) {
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

    free(expr_counts);
    if (local_wctxs != nullptr) {
        for (size_t e = 0; e < engine_count; ++e) {
            csd_worker_ctx_destroy(&local_wctxs[e]);
        }
        free(local_wctxs);
    }
    ag_buf_destroy(&in_buf);
    ag_buf_destroy(&out_buf);
    ag_buf_destroy(&scratch_buf);
    if (ok) {
        *out_replacements = total_count;
    }
    return ok;
}

static bool stream_multi_file_fd(const csd_engine_t *engines, size_t engine_count,
                                 csd_worker_ctx_t *wctxs, int in_fd, csd_fast_mode_t mode,
                                 const char *path, const struct stat *target_st, int out_fd,
                                 const char *backup_suffix, size_t *out_replacements, char *err_buf,
                                 size_t err_cap) {
    stream_writer_t sw;
    if (mode == CSD_FAST_STDOUT) {
        if (!sw_init_fd(&sw, out_fd)) {
            set_err(err_buf, err_cap, "out of memory");
            return false;
        }
    } else if (mode == CSD_FAST_IN_PLACE) {
        sw_init_lazy_tmp(&sw, in_fd, path, target_st, backup_suffix);
    } else {
        sw_init_count_only(&sw);
    }

    size_t count = 0;
    bool ok = stream_multi_lines_sink(engines, engine_count, wctxs, in_fd, &sw, &count, err_buf,
                                      err_cap);
    ok = sw_finish(&sw, ok, err_buf, err_cap);
    if (ok) {
        *out_replacements = count;
    }
    return ok;
}

bool csd_engines_stream_fd(const csd_engine_t *engines, size_t engine_count, int in_fd, int out_fd,
                           size_t *out_replacements, char *err_buf, size_t err_cap) {
    *out_replacements = 0;
    if (engine_count == 0) {
        return true;
    }
    if (engine_count == 1) {
        return csd_engine_stream_fd(&engines[0], in_fd, out_fd, out_replacements, err_buf, err_cap);
    }
    if (engines_all_stream_lines(engines, engine_count)) {
        return stream_multi_file_fd(engines, engine_count, nullptr, in_fd, CSD_FAST_STDOUT, nullptr,
                                    nullptr, out_fd, nullptr, out_replacements, err_buf, err_cap);
    }

    ag_buf_t in_buf;
    ag_buf_t out_buf;
    ag_buf_t scratch_buf;
    ag_buf_init(&in_buf);
    ag_buf_init(&out_buf);
    ag_buf_init(&scratch_buf);
    if (!ag_read_all_fd(in_fd, &in_buf)) {
        if (err_buf != nullptr && err_cap > 0) {
            (void)snprintf(err_buf, err_cap, "read failed: %s", strerror(errno));
        }
        ag_buf_destroy(&in_buf);
        return false;
    }

    size_t count = 0;
    bool ok = csd_engines_replace(engines, engine_count, nullptr, in_buf.data, in_buf.len, &out_buf,
                                  &scratch_buf, &count);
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
    ag_buf_destroy(&scratch_buf);
    if (ok) {
        *out_replacements = count;
    }
    return ok;
}

// ============================================================================
// Atomic File Write, Mmap In-Place, & Parallel Chunked Single-File Engine
// ============================================================================

static bool csd_atomic_write_file_checked(const char *path, const char *data, size_t len,
                                          mode_t mode, const struct stat *expected_st,
                                          const char *backup_suffix, char *err_buf,
                                          size_t err_cap) {
    struct stat pre_st;
    const struct stat *exp = expected_st;
    if (exp == nullptr) {
        if (lstat(path, &pre_st) == 0) {
            if (S_ISLNK(pre_st.st_mode)) {
                if (err_buf != nullptr && err_cap > 0) {
                    (void)snprintf(err_buf, err_cap, "refusing to overwrite symlink %s", path);
                }
                return false;
            }
            if (!S_ISREG(pre_st.st_mode)) {
                if (err_buf != nullptr && err_cap > 0) {
                    (void)snprintf(err_buf, err_cap, "refusing to overwrite non-regular file %s",
                                   path);
                }
                return false;
            }
            exp = &pre_st;
        }
    }

    char *tmpl = nullptr;
    int fd = open_atomic_tmp(path, &tmpl, err_buf, err_cap);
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

    if (exp != nullptr) {
        (void)fchown(fd, exp->st_uid, exp->st_gid);
    }

    if (fchmod(fd, mode & (mode_t)0777) != 0) {
        int saved = errno;
        close(fd);
        unlink(tmpl);
        free(tmpl);
        if (err_buf != nullptr && err_cap > 0) {
            (void)snprintf(err_buf, err_cap, "fchmod failed for %s: %s", path, strerror(saved));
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

    struct stat post_st;
    bool have_post_st = false;
    if (exp != nullptr) {
        if (lstat(path, &post_st) != 0 || !S_ISREG(post_st.st_mode) ||
            post_st.st_dev != exp->st_dev || post_st.st_ino != exp->st_ino) {
            unlink(tmpl);
            free(tmpl);
            if (err_buf != nullptr && err_cap > 0) {
                (void)snprintf(err_buf, err_cap,
                               "refusing to replace changed or non-regular target %s", path);
            }
            return false;
        }
        have_post_st = true;
    } else if (lstat(path, &post_st) == 0) {
        if (!S_ISREG(post_st.st_mode)) {
            unlink(tmpl);
            free(tmpl);
            if (err_buf != nullptr && err_cap > 0) {
                (void)snprintf(err_buf, err_cap, "refusing to overwrite non-regular file %s", path);
            }
            return false;
        }
        have_post_st = true;
    }

    if (backup_suffix != nullptr && have_post_st) {
        if (!csd_create_backup_file(path, backup_suffix, &post_st, err_buf, err_cap)) {
            unlink(tmpl);
            free(tmpl);
            return false;
        }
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

bool csd_atomic_write_file(const char *path, const char *data, size_t len, mode_t mode,
                           char *err_buf, size_t err_cap) {
    return csd_atomic_write_file_checked(path, data, len, mode, nullptr, nullptr, err_buf, err_cap);
}

static bool csd_open_in_place_target(const char *path, int *fd_out, struct stat *st_out,
                                     char *err_buf, size_t err_cap) {
    struct stat lst;
    if (lstat(path, &lst) != 0) {
        if (err_buf != nullptr && err_cap > 0) {
            (void)snprintf(err_buf, err_cap, "lstat failed for %s: %s", path, strerror(errno));
        }
        return false;
    }
    if (S_ISLNK(lst.st_mode)) {
        if (err_buf != nullptr && err_cap > 0) {
            (void)snprintf(err_buf, err_cap, "refusing to overwrite symlink %s", path);
        }
        return false;
    }
    if (!S_ISREG(lst.st_mode)) {
        if (err_buf != nullptr && err_cap > 0) {
            (void)snprintf(err_buf, err_cap, "refusing to edit non-regular file %s", path);
        }
        return false;
    }

    int fd = open(path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0) {
        int saved = errno;
        if (err_buf != nullptr && err_cap > 0) {
            if (saved == ELOOP) {
                (void)snprintf(err_buf, err_cap, "refusing to overwrite symlink %s", path);
            } else {
                (void)snprintf(err_buf, err_cap, "open failed for %s: %s", path, strerror(saved));
            }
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
    if (!S_ISREG(st.st_mode) || st.st_dev != lst.st_dev || st.st_ino != lst.st_ino) {
        close(fd);
        if (err_buf != nullptr && err_cap > 0) {
            (void)snprintf(err_buf, err_cap, "refusing to edit changed or non-regular file %s",
                           path);
        }
        return false;
    }

    *fd_out = fd;
    *st_out = st;
    return true;
}

bool csd_process_file_in_place_ex(const csd_engine_t *eng, csd_worker_ctx_t *wctx, const char *path,
                                  bool skip_binary, const char *backup_suffix, ag_buf_t *in_buf,
                                  ag_buf_t *out_buf, size_t *out_replacements,
                                  bool *out_skipped_binary, char *err_buf, size_t err_cap) {
    *out_replacements = 0;
    if (out_skipped_binary != nullptr) {
        *out_skipped_binary = false;
    }

    int fd = -1;
    struct stat st;
    if (!csd_open_in_place_target(path, &fd, &st, err_buf, err_cap)) {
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
        bool ok = stream_file_fd(eng, fd, CSD_FAST_IN_PLACE, path, &st, -1, backup_suffix,
                                 out_replacements, err_buf, err_cap);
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

    return csd_atomic_write_file_checked(path, out_buf->data, out_buf->len, st.st_mode, &st,
                                         backup_suffix, err_buf, err_cap);
}

bool csd_process_file_in_place(const csd_engine_t *eng, csd_worker_ctx_t *wctx, const char *path,
                               bool skip_binary, ag_buf_t *in_buf, ag_buf_t *out_buf,
                               size_t *out_replacements, bool *out_skipped_binary, char *err_buf,
                               size_t err_cap) {
    return csd_process_file_in_place_ex(eng, wctx, path, skip_binary, nullptr, in_buf, out_buf,
                                        out_replacements, out_skipped_binary, err_buf, err_cap);
}

// ============================================================================
// 4-Worker Lock-Free 8-Slot 256 KiB pread() Ring (>= 4 MiB Regular Files)
// ============================================================================

static constexpr size_t CSD_PARALLEL_MIN_SIZE = 4u * 1024u * 1024u;
static constexpr size_t CSD_RING_SLICE_SIZE = 256u * 1024u;
static constexpr size_t CSD_RING_OVERLAP = 4096u;
static constexpr size_t CSD_RING_BUF_MIN = 272u * 1024u;
static constexpr uint32_t CSD_MAX_RING_WORKERS = 4u;
static constexpr size_t CSD_RING_SLOTS = 8u;
static constexpr size_t CSD_RING_MASK = CSD_RING_SLOTS - 1u;
static constexpr size_t CSD_RING_SHRINK_LIMIT = 1024u * 1024u;

typedef struct {
    alignas(AG_CACHE_LINE) _Atomic size_t ready_idx;
    alignas(AG_CACHE_LINE) _Atomic size_t free_idx;
    alignas(AG_CACHE_LINE) _Atomic uint32_t space_waiters;
    pthread_cond_t cv_space;
    const csd_engine_t *eng;
    int fd;
    size_t fsize;
    size_t raw_start;
    size_t raw_end;

    // Output payload buffer (either transformed output or zero-copy swapped-in read buffer)
    ag_buf_t out_buf;
    size_t emit_off;
    size_t emit_len;
    size_t file_start;
    size_t base_len;
    size_t replacements;

    bool empty;
    bool raw_skipped;
    bool oom;
    bool io_err;
    int err_no;
} csd_ring_slot_t;

typedef struct {
    alignas(AG_CACHE_LINE) _Atomic size_t next_idx;
    alignas(AG_CACHE_LINE) _Atomic bool abort_flag;
    alignas(AG_CACHE_LINE) _Atomic bool any_match;
    alignas(AG_CACHE_LINE) _Atomic bool ready_waiter;
    pthread_mutex_t wait_mu;
    pthread_cond_t cv_ready;

    const csd_engine_t *eng;
    size_t total_slices;
    size_t fsize;
    bool count_only;
    bool is_in_place;
    csd_ring_slot_t slots[CSD_RING_SLOTS];
} csd_ring_ctx_t;

static uint32_t csd_detect_ring_workers(size_t requested) {
    if (requested == 1u) {
        return 1u;
    }
    size_t n = requested;
    if (n == 0u) {
        long cpus = sysconf(_SC_NPROCESSORS_ONLN);
        n = (cpus > 1) ? (size_t)cpus : 1u;
    }
    if (n > (size_t)CSD_MAX_RING_WORKERS) {
        n = (size_t)CSD_MAX_RING_WORKERS;
    }
    return (uint32_t)n;
}

static bool pread_exact(int fd, char *buf, size_t len, off_t off, size_t *got_out, int *err_out) {
    size_t got = 0u;
    while (got < len) {
        ssize_t n = 0;
        do {
            n = pread(fd, buf + got, len - got, off + (off_t)got);
        } while (n < 0 && errno == EINTR);
        if (n < 0) {
            *err_out = errno;
            return false;
        }
        if (n == 0) {
            break;
        }
        got += (size_t)n;
    }
    *got_out = got;
    return true;
}

static bool copy_fd_range(int src_fd, stream_writer_t *sw, size_t off, size_t len, const char *path,
                          char *err_buf, size_t err_cap) {
    char tmp[65536];
    size_t rem = len;
    size_t cur = off;
    while (rem > 0u) {
        size_t want = rem < sizeof(tmp) ? rem : sizeof(tmp);
        size_t got = 0u;
        int err_no = 0;
        if (!pread_exact(src_fd, tmp, want, (off_t)cur, &got, &err_no)) {
            if (err_buf != nullptr && err_cap > 0) {
                (void)snprintf(err_buf, err_cap, "read failed for %s: %s", path, strerror(err_no));
            }
            return false;
        }
        if (got == 0u) {
            break;
        }
        if (!sw_write_aligned(sw, tmp, got)) {
            if (err_buf != nullptr && err_cap > 0) {
                (void)snprintf(err_buf, err_cap, "write failed for %s: %s", path, strerror(errno));
            }
            return false;
        }
        cur += got;
        rem -= got;
    }
    return true;
}

static void csd_ring_process_slot(csd_ring_slot_t *slot, csd_worker_ctx_t *wctx, char **work_buf_io,
                                  size_t *work_cap_io, ag_buf_t *count_scratch, bool count_only,
                                  bool is_in_place, _Atomic bool *any_match) {
    slot->oom = false;
    slot->io_err = false;
    slot->err_no = 0;
    slot->replacements = 0u;
    slot->emit_off = 0u;
    slot->emit_len = 0u;
    slot->base_len = 0u;
    slot->file_start = slot->raw_start;
    slot->raw_skipped = false;

    if (slot->empty || slot->raw_start >= slot->raw_end) {
        slot->empty = true;
        return;
    }

    size_t read_from = (slot->raw_start > 0u) ? (slot->raw_start - 1u) : 0u;
    size_t extra = 0u;
    if (slot->raw_end < slot->fsize) {
        size_t rem_file = slot->fsize - slot->raw_end;
        extra = (rem_file < CSD_RING_OVERLAP) ? rem_file : CSD_RING_OVERLAP;
    }
    size_t init_want = (slot->raw_end - read_from) + extra;

    if (*work_buf_io == nullptr || *work_cap_io < init_want) {
        size_t ncap = (init_want < CSD_RING_BUF_MIN) ? CSD_RING_BUF_MIN : init_want;
        free(*work_buf_io);
        *work_buf_io = (char *)malloc(ncap);
        if (*work_buf_io == nullptr) {
            *work_cap_io = 0u;
            slot->oom = true;
            return;
        }
        *work_cap_io = ncap;
    }

    char *wbuf = *work_buf_io;
    size_t wcap = *work_cap_io;
    size_t got = 0u;
    if (!pread_exact(slot->fd, wbuf, init_want, (off_t)read_from, &got, &slot->err_no)) {
        slot->io_err = true;
        return;
    }
    if (got == 0u) {
        slot->empty = true;
        return;
    }

    // 1. Line-aligned start: boundary(raw_start) - read_from.
    //    For raw_start > 0, this slice is non-empty iff '\n' exists in
    //    file[raw_start - 1 .. raw_end - 2], i.e. wbuf[0 .. raw_end - raw_start).
    size_t start_off = 0u;
    if (slot->raw_start > 0u) {
        size_t scan_lim = slot->raw_end - slot->raw_start;
        if (scan_lim > got) {
            scan_lim = got;
        }
        const char *nl = csd_simd_memchr(wbuf, '\n', scan_lim);
        if (nl == nullptr) {
            slot->empty = true;
            return;
        }
        start_off = (size_t)(nl - wbuf) + 1u;
    }

    // 2. Line-aligned end: boundary(raw_end) - read_from.
    size_t end_off = got;
    if (slot->raw_end < slot->fsize) {
        size_t tail_probe = (slot->raw_end - 1u) - read_from;
        if (tail_probe < got) {
            const char *nl = csd_simd_memchr(wbuf + tail_probe, '\n', got - tail_probe);
            if (nl != nullptr) {
                end_off = (size_t)(nl - wbuf) + 1u;
            } else {
                // Rare: line crossing raw_end exceeds CSD_RING_OVERLAP; extend until '\n' or EOF.
                size_t file_pos = read_from + got;
                size_t search_from = got;
                bool found = false;
                while (file_pos < slot->fsize && !found) {
                    size_t step = slot->fsize - file_pos;
                    if (step > 64u * 1024u) {
                        step = 64u * 1024u;
                    }
                    if (got + step > wcap) {
                        size_t ncap = 0u;
                        if (ckd_mul(&ncap, wcap, 2u)) {
                            slot->oom = true;
                            return;
                        }
                        if (ncap < got + step) {
                            ncap = got + step;
                        }
                        char *nb = (char *)realloc(wbuf, ncap);
                        if (nb == nullptr) {
                            slot->oom = true;
                            return;
                        }
                        wbuf = nb;
                        wcap = ncap;
                        *work_buf_io = wbuf;
                        *work_cap_io = wcap;
                    }
                    size_t got2 = 0u;
                    if (!pread_exact(slot->fd, wbuf + got, step, (off_t)file_pos, &got2,
                                     &slot->err_no)) {
                        slot->io_err = true;
                        return;
                    }
                    if (got2 == 0u) {
                        break;
                    }
                    got += got2;
                    file_pos += got2;
                    const char *nl2 = csd_simd_memchr(wbuf + search_from, '\n', got - search_from);
                    if (nl2 != nullptr) {
                        end_off = (size_t)(nl2 - wbuf) + 1u;
                        found = true;
                    } else {
                        search_from = got;
                    }
                }
                if (!found) {
                    end_off = got;
                }
            }
        }
    }

    if (end_off <= start_off) {
        slot->empty = true;
        return;
    }

    char *base = wbuf + start_off;
    size_t base_len = end_off - start_off;
    slot->base_len = base_len;
    slot->file_start = read_from + start_off;

    const csd_engine_t *eng = slot->eng;
    bool is_file_eof = (read_from + end_off == slot->fsize);
    bool strip_tail_nl = (!is_file_eof && base_len > 0u && base[base_len - 1u] == '\n');
    size_t proc_len = strip_tail_nl ? (base_len - 1u) : base_len;

    // Fast path A: count-only (--check) -> zero per-slot output buffers!
    if (count_only) {
        if (eng->mode == CSD_MODE_LITERAL_CS || eng->mode == CSD_MODE_LITERAL_CI ||
            eng->mode == CSD_MODE_LITERAL_WORD) {
            slot->replacements = count_literal_matches(eng, base, proc_len);
            return;
        }
        size_t cnt = 0u;
        count_scratch->len = 0u;
        if (!csd_engine_replace_limit(eng, wctx, base, proc_len, 0u, count_scratch, &cnt)) {
            slot->oom = true;
            return;
        }
        slot->replacements = cnt;
        if (count_scratch->cap > CSD_RING_SHRINK_LIMIT) {
            ag_buf_destroy(count_scratch);
        }
        return;
    }

    // Fast path B: same-length CS literal -> mutate in-place & zero-copy swap with slot buffer!
    if (eng->mode == CSD_MODE_LITERAL_CS && eng->lit_find_len > 0u &&
        eng->repl_lit_len == eng->lit_find_len) {
        size_t cnt = replace_literal_inplace_cs(eng, base, proc_len);
        slot->replacements = cnt;
        if (cnt > 0u && is_in_place) {
            atomic_store_explicit(any_match, true, memory_order_relaxed);
        }
        if (cnt == 0u && is_in_place && !atomic_load_explicit(any_match, memory_order_relaxed)) {
            slot->raw_skipped = true;
            return;
        }
        char *old_data = slot->out_buf.data;
        size_t old_cap = slot->out_buf.cap;
        slot->out_buf.data = wbuf;
        slot->out_buf.cap = wcap;
        slot->out_buf.len = 0u;
        *work_buf_io = old_data;
        *work_cap_io = old_cap;
        slot->emit_off = start_off;
        slot->emit_len = base_len;
        return;
    }

    // General whole-chunk SIMD literal / PCRE2 JIT replacement
    size_t cnt = 0u;
    slot->out_buf.len = 0u;
    bool ok = csd_engine_replace_limit(eng, wctx, base, proc_len, 0u, &slot->out_buf, &cnt);
    if (!ok) {
        slot->oom = true;
        return;
    }
    slot->replacements = cnt;
    if (cnt == 0u) {
        if (is_in_place && !atomic_load_explicit(any_match, memory_order_relaxed)) {
            slot->raw_skipped = true;
            return;
        }
        // Zero-copy swap work_buf into slot->out_buf
        char *old_data = slot->out_buf.data;
        size_t old_cap = slot->out_buf.cap;
        slot->out_buf.data = wbuf;
        slot->out_buf.cap = wcap;
        slot->out_buf.len = 0u;
        *work_buf_io = old_data;
        *work_cap_io = old_cap;
        slot->emit_off = start_off;
        slot->emit_len = base_len;
        return;
    }

    if (is_in_place) {
        atomic_store_explicit(any_match, true, memory_order_relaxed);
    }
    if (strip_tail_nl) {
        if (!csd_buf_append_raw(&slot->out_buf, "\n", 1u)) {
            slot->oom = true;
            return;
        }
        slot->out_buf.data[slot->out_buf.len] = '\0';
    }
    slot->emit_off = 0u;
    slot->emit_len = slot->out_buf.len;
}

static void *csd_ring_worker_main(void *arg) {
    csd_ring_ctx_t *ctx = (csd_ring_ctx_t *)arg;
    csd_worker_ctx_t wctx;
    csd_worker_ctx_init(&wctx, ctx->eng);

    char *work_buf = nullptr;
    size_t work_cap = 0u;
    ag_buf_t count_scratch;
    ag_buf_init(&count_scratch);

    for (;;) {
        if (atomic_load_explicit(&ctx->abort_flag, memory_order_acquire)) {
            break;
        }
        size_t idx = atomic_fetch_add_explicit(&ctx->next_idx, 1u, memory_order_relaxed);
        if (idx >= ctx->total_slices) {
            break;
        }

        csd_ring_slot_t *slot = &ctx->slots[idx & CSD_RING_MASK];
        bool slot_free = false;
        for (uint32_t s = 0u; s < 1024u; ++s) {
            if (atomic_load_explicit(&slot->free_idx, memory_order_acquire) >= idx) {
                slot_free = true;
                break;
            }
            if (atomic_load_explicit(&ctx->abort_flag, memory_order_acquire)) {
                break;
            }
            csd_cpu_pause();
        }
        if (!slot_free) {
            (void)pthread_mutex_lock(&ctx->wait_mu);
            atomic_fetch_add_explicit(&slot->space_waiters, 1u, memory_order_seq_cst);
            while (atomic_load_explicit(&slot->free_idx, memory_order_seq_cst) < idx &&
                   !atomic_load_explicit(&ctx->abort_flag, memory_order_seq_cst)) {
                (void)pthread_cond_wait(&slot->cv_space, &ctx->wait_mu);
            }
            atomic_fetch_sub_explicit(&slot->space_waiters, 1u, memory_order_release);
            (void)pthread_mutex_unlock(&ctx->wait_mu);
        }
        if (atomic_load_explicit(&ctx->abort_flag, memory_order_acquire)) {
            break;
        }

        size_t r_start = idx * CSD_RING_SLICE_SIZE;
        size_t r_end = (ctx->fsize - r_start > CSD_RING_SLICE_SIZE)
                           ? (r_start + CSD_RING_SLICE_SIZE)
                           : ctx->fsize;
        slot->raw_start = r_start;
        slot->raw_end = r_end;
        slot->empty = (r_start >= r_end);

        csd_ring_process_slot(slot, &wctx, &work_buf, &work_cap, &count_scratch, ctx->count_only,
                              ctx->is_in_place, &ctx->any_match);

        atomic_store_explicit(&slot->ready_idx, idx + 1u, memory_order_seq_cst);
        if (AG_UNLIKELY(atomic_load_explicit(&ctx->ready_waiter, memory_order_seq_cst))) {
            (void)pthread_mutex_lock(&ctx->wait_mu);
            (void)pthread_cond_signal(&ctx->cv_ready);
            (void)pthread_mutex_unlock(&ctx->wait_mu);
        }

        if (work_cap > CSD_RING_SHRINK_LIMIT) {
            free(work_buf);
            work_buf = nullptr;
            work_cap = 0u;
        }
    }

    free(work_buf);
    ag_buf_destroy(&count_scratch);
    csd_worker_ctx_destroy(&wctx);
    return nullptr;
}

static bool run_parallel_pread_ring(const csd_engine_t *eng, int in_fd, size_t fsize,
                                    csd_fast_mode_t mode, const char *path,
                                    const struct stat *target_st, int out_fd, size_t threads,
                                    const char *backup_suffix, size_t *out_replacements,
                                    char *err_buf, size_t err_cap) {
    uint32_t want_workers = csd_detect_ring_workers(threads);
    size_t total_slices = (fsize > 0u) ? ((fsize - 1u) / CSD_RING_SLICE_SIZE + 1u) : 0u;
    if (want_workers < 2u || total_slices < 2u) {
        return stream_file_fd(eng, in_fd, mode, path, target_st, out_fd, backup_suffix,
                              out_replacements, err_buf, err_cap);
    }
    if ((size_t)want_workers > total_slices) {
        want_workers = (uint32_t)total_slices;
    }

#if defined(__linux__) && defined(POSIX_FADV_SEQUENTIAL)
    (void)posix_fadvise(in_fd, 0, 0, POSIX_FADV_SEQUENTIAL);
#endif

    void *ctx_raw = nullptr;
    if (posix_memalign(&ctx_raw, AG_CACHE_LINE, sizeof(csd_ring_ctx_t)) != 0 ||
        ctx_raw == nullptr) {
        set_err(err_buf, err_cap, "out of memory");
        return false;
    }
    csd_ring_ctx_t *ctx = (csd_ring_ctx_t *)ctx_raw;
    memset(ctx, 0, sizeof(*ctx));

    atomic_init(&ctx->next_idx, 0u);
    atomic_init(&ctx->abort_flag, false);
    atomic_init(&ctx->any_match, false);
    atomic_init(&ctx->ready_waiter, false);
    (void)pthread_mutex_init(&ctx->wait_mu, nullptr);
    (void)pthread_cond_init(&ctx->cv_ready, nullptr);
    ctx->eng = eng;
    ctx->total_slices = total_slices;
    ctx->fsize = fsize;
    ctx->count_only = (mode == CSD_FAST_CHECK);
    ctx->is_in_place = (mode == CSD_FAST_IN_PLACE);

    for (size_t s = 0; s < CSD_RING_SLOTS; ++s) {
        csd_ring_slot_t *slot = &ctx->slots[s];
        atomic_init(&slot->ready_idx, 0u);
        atomic_init(&slot->free_idx, s);
        atomic_init(&slot->space_waiters, 0u);
        (void)pthread_cond_init(&slot->cv_space, nullptr);
        slot->eng = eng;
        slot->fd = in_fd;
        slot->fsize = fsize;
        ag_buf_init(&slot->out_buf);
    }

    pthread_attr_t attr;
    bool have_attr = (pthread_attr_init(&attr) == 0);
#if defined(__APPLE__)
    if (have_attr) {
        (void)pthread_attr_set_qos_class_np(&attr, QOS_CLASS_USER_INITIATED, 0);
    }
#endif
    const pthread_attr_t *attr_ptr = have_attr ? &attr : nullptr;

    pthread_t tids[CSD_MAX_RING_WORKERS];
    uint32_t n_workers = 0u;
    for (uint32_t k = 0; k < want_workers; ++k) {
        if (pthread_create(&tids[k], attr_ptr, csd_ring_worker_main, ctx) == 0) {
            n_workers++;
        } else {
            break;
        }
    }
    if (have_attr) {
        (void)pthread_attr_destroy(&attr);
    }

    if (n_workers == 0u) {
        for (size_t s = 0; s < CSD_RING_SLOTS; ++s) {
            (void)pthread_cond_destroy(&ctx->slots[s].cv_space);
        }
        (void)pthread_cond_destroy(&ctx->cv_ready);
        (void)pthread_mutex_destroy(&ctx->wait_mu);
        free(ctx);
        return stream_file_fd(eng, in_fd, mode, path, target_st, out_fd, backup_suffix,
                              out_replacements, err_buf, err_cap);
    }

    stream_writer_t sw;
    if (mode == CSD_FAST_STDOUT) {
        if (!sw_init_fd(&sw, out_fd)) {
            atomic_store_explicit(&ctx->abort_flag, true, memory_order_seq_cst);
            (void)pthread_mutex_lock(&ctx->wait_mu);
            for (size_t s = 0; s < CSD_RING_SLOTS; ++s) {
                (void)pthread_cond_broadcast(&ctx->slots[s].cv_space);
            }
            (void)pthread_mutex_unlock(&ctx->wait_mu);
            for (uint32_t k = 0; k < n_workers; ++k) {
                (void)pthread_join(tids[k], nullptr);
            }
            for (size_t s = 0; s < CSD_RING_SLOTS; ++s) {
                ag_buf_destroy(&ctx->slots[s].out_buf);
                (void)pthread_cond_destroy(&ctx->slots[s].cv_space);
            }
            (void)pthread_cond_destroy(&ctx->cv_ready);
            (void)pthread_mutex_destroy(&ctx->wait_mu);
            free(ctx);
            set_err(err_buf, err_cap, "out of memory");
            return false;
        }
    } else if (mode == CSD_FAST_IN_PLACE) {
        sw_init_lazy_tmp(&sw, in_fd, path, target_st, backup_suffix);
    } else {
        sw_init_count_only(&sw);
    }

    size_t total_repl = 0u;
    bool ok = true;

    for (size_t idx = 0; idx < total_slices && ok; ++idx) {
        csd_ring_slot_t *slot = &ctx->slots[idx & CSD_RING_MASK];

        bool slot_ready = false;
        for (uint32_t s = 0u; s < 1024u; ++s) {
            if (atomic_load_explicit(&slot->ready_idx, memory_order_acquire) >= idx + 1u) {
                slot_ready = true;
                break;
            }
            csd_cpu_pause();
        }
        if (!slot_ready) {
            (void)pthread_mutex_lock(&ctx->wait_mu);
            atomic_store_explicit(&ctx->ready_waiter, true, memory_order_seq_cst);
            while (atomic_load_explicit(&slot->ready_idx, memory_order_seq_cst) < idx + 1u) {
                (void)pthread_cond_wait(&ctx->cv_ready, &ctx->wait_mu);
            }
            atomic_store_explicit(&ctx->ready_waiter, false, memory_order_release);
            (void)pthread_mutex_unlock(&ctx->wait_mu);
        }

        if (slot->oom) {
            set_err(err_buf, err_cap, "out of memory");
            ok = false;
            break;
        }
        if (slot->io_err) {
            if (err_buf != nullptr && err_cap > 0) {
                (void)snprintf(err_buf, err_cap, "read failed for %s: %s", path,
                               strerror(slot->err_no));
            }
            ok = false;
            break;
        }

        if (!slot->empty) {
            total_repl += slot->replacements;
            if (mode == CSD_FAST_IN_PLACE) {
                if (!sw.activated && slot->replacements > 0u) {
                    if (!sw_activate_lazy_tmp(&sw, slot->file_start, true, err_buf, err_cap)) {
                        ok = false;
                    }
                }
                if (ok && sw.activated) {
                    if (slot->raw_skipped) {
                        if (!copy_fd_range(in_fd, &sw, slot->file_start, slot->base_len, path,
                                           err_buf, err_cap)) {
                            sw.err = true;
                            ok = false;
                        }
                    } else if (slot->emit_len > 0u &&
                               !sw_write_aligned(&sw, slot->out_buf.data + slot->emit_off,
                                                 slot->emit_len)) {
                        if (err_buf != nullptr && err_cap > 0) {
                            (void)snprintf(err_buf, err_cap, "write failed for %s: %s", path,
                                           strerror(errno));
                        }
                        ok = false;
                    }
                }
            } else if (mode == CSD_FAST_STDOUT) {
                if (slot->emit_len > 0u &&
                    !sw_write_aligned(&sw, slot->out_buf.data + slot->emit_off, slot->emit_len)) {
                    if (err_buf != nullptr && err_cap > 0) {
                        (void)snprintf(err_buf, err_cap, "write failed: %s", strerror(errno));
                    }
                    ok = false;
                }
            }
        }

        if (!ok) {
            break;
        }

        // Release oversized transient buffers (e.g. after a giant > 1 MiB single line)
        if (slot->out_buf.cap > CSD_RING_SHRINK_LIMIT) {
            ag_buf_destroy(&slot->out_buf);
        }

        atomic_store_explicit(&slot->free_idx, idx + CSD_RING_SLOTS, memory_order_seq_cst);
        if (AG_UNLIKELY(atomic_load_explicit(&slot->space_waiters, memory_order_seq_cst) > 0u)) {
            (void)pthread_mutex_lock(&ctx->wait_mu);
            (void)pthread_cond_broadcast(&slot->cv_space);
            (void)pthread_mutex_unlock(&ctx->wait_mu);
        }
    }

    if (!ok) {
        atomic_store_explicit(&ctx->abort_flag, true, memory_order_seq_cst);
        (void)pthread_mutex_lock(&ctx->wait_mu);
        for (size_t s = 0; s < CSD_RING_SLOTS; ++s) {
            (void)pthread_cond_broadcast(&ctx->slots[s].cv_space);
        }
        (void)pthread_mutex_unlock(&ctx->wait_mu);
    }

    for (uint32_t k = 0; k < n_workers; ++k) {
        (void)pthread_join(tids[k], nullptr);
    }

    for (size_t s = 0; s < CSD_RING_SLOTS; ++s) {
        ag_buf_destroy(&ctx->slots[s].out_buf);
        (void)pthread_cond_destroy(&ctx->slots[s].cv_space);
    }
    (void)pthread_cond_destroy(&ctx->cv_ready);
    (void)pthread_mutex_destroy(&ctx->wait_mu);
    free(ctx);

    ok = sw_finish(&sw, ok, err_buf, err_cap);
    if (ok) {
        *out_replacements = total_repl;
    }
    return ok;
}

bool csd_process_file_fast_ex(const csd_engine_t *eng, const char *path, csd_fast_mode_t mode,
                              bool skip_binary, int out_fd, size_t threads,
                              const char *backup_suffix, size_t *out_replacements,
                              bool *out_skipped_binary, char *err_buf, size_t err_cap) {
    *out_replacements = 0;
    if (out_skipped_binary != nullptr) {
        *out_skipped_binary = false;
    }

    int fd = -1;
    struct stat st;
    if (mode == CSD_FAST_IN_PLACE) {
        if (!csd_open_in_place_target(path, &fd, &st, err_buf, err_cap)) {
            return false;
        }
    } else {
        fd = open(path, O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            if (err_buf != nullptr && err_cap > 0) {
                (void)snprintf(err_buf, err_cap, "open failed for %s: %s", path, strerror(errno));
            }
            return false;
        }
        if (fstat(fd, &st) != 0) {
            int saved = errno;
            close(fd);
            if (err_buf != nullptr && err_cap > 0) {
                (void)snprintf(err_buf, err_cap, "fstat failed for %s: %s", path, strerror(saved));
            }
            return false;
        }
    }

    if (S_ISREG(st.st_mode) && st.st_size > 0) {
        size_t fsize = (size_t)st.st_size;

        // Bounded 256 KiB streaming / parallel pread() ring for large regular files (>= 256 KiB):
        // O(1) RSS (~2-5 MiB) without mmap'ing or buffering the full file in RAM.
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

            bool ok = false;
            if (fsize >= CSD_PARALLEL_MIN_SIZE && eng->max_replacements == 0u && threads != 1u) {
                ok = run_parallel_pread_ring(eng, fd, fsize, mode, path, &st, out_fd, threads,
                                             backup_suffix, out_replacements, err_buf, err_cap);
            } else {
                ok = stream_file_fd(eng, fd, mode, path, &st, out_fd, backup_suffix,
                                    out_replacements, err_buf, err_cap);
            }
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

            // Serial mmap path (zero input copy) for small (< 256 KiB) or cross-line/--across inputs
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
                ok = csd_atomic_write_file_checked(path, out_buf.data, out_buf.len, st.st_mode,
                                                   &st, backup_suffix, err_buf, err_cap);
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
            ok = csd_atomic_write_file_checked(path, out_buf.data, out_buf.len, st.st_mode, &st,
                                               backup_suffix, err_buf, err_cap);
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

bool csd_process_file_fast(const csd_engine_t *eng, const char *path, csd_fast_mode_t mode,
                           bool skip_binary, int out_fd, size_t threads, size_t *out_replacements,
                           bool *out_skipped_binary, char *err_buf, size_t err_cap) {
    return csd_process_file_fast_ex(eng, path, mode, skip_binary, out_fd, threads, nullptr,
                                    out_replacements, out_skipped_binary, err_buf, err_cap);
}

bool csd_process_file_multi(const csd_engine_t *engines, size_t engine_count,
                            csd_worker_ctx_t *wctxs, const char *path, csd_fast_mode_t mode,
                            bool skip_binary, int out_fd, const char *backup_suffix,
                            ag_buf_t *in_buf, ag_buf_t *out_buf, ag_buf_t *scratch_buf,
                            size_t *out_replacements, bool *out_skipped_binary, char *err_buf,
                            size_t err_cap) {
    *out_replacements = 0;
    if (out_skipped_binary != nullptr) {
        *out_skipped_binary = false;
    }
    if (engine_count == 0) {
        return true;
    }
    if (engine_count == 1) {
        return csd_process_file_fast_ex(&engines[0], path, mode, skip_binary, out_fd, 0,
                                        backup_suffix, out_replacements, out_skipped_binary,
                                        err_buf, err_cap);
    }

    int fd = -1;
    struct stat st;
    if (mode == CSD_FAST_IN_PLACE) {
        if (!csd_open_in_place_target(path, &fd, &st, err_buf, err_cap)) {
            return false;
        }
    } else {
        fd = open(path, O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            if (err_buf != nullptr && err_cap > 0) {
                (void)snprintf(err_buf, err_cap, "open failed for %s: %s", path, strerror(errno));
            }
            return false;
        }
        if (fstat(fd, &st) != 0) {
            int saved = errno;
            close(fd);
            if (err_buf != nullptr && err_cap > 0) {
                (void)snprintf(err_buf, err_cap, "fstat failed for %s: %s", path, strerror(saved));
            }
            return false;
        }
    }

    bool all_stream = engines_all_stream_lines(engines, engine_count);
    if (S_ISREG(st.st_mode) && st.st_size > 0 && (size_t)st.st_size >= CSD_STREAM_CHUNK &&
        all_stream) {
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
        bool ok = stream_multi_file_fd(engines, engine_count, wctxs, fd, mode, path, &st, out_fd,
                                       backup_suffix, out_replacements, err_buf, err_cap);
        close(fd);
        return ok;
    }

    if (!S_ISREG(st.st_mode) && mode == CSD_FAST_STDOUT && all_stream) {
        bool ok = csd_engines_stream_fd(engines, engine_count, fd, out_fd, out_replacements,
                                        err_buf, err_cap);
        close(fd);
        return ok;
    }

    ag_buf_t local_in;
    ag_buf_t local_out;
    ag_buf_t local_scr;
    ag_buf_init(&local_in);
    ag_buf_init(&local_out);
    ag_buf_init(&local_scr);
    ag_buf_t *ib = (in_buf != nullptr) ? in_buf : &local_in;
    ag_buf_t *ob = (out_buf != nullptr) ? out_buf : &local_out;
    ag_buf_t *sb = (scratch_buf != nullptr) ? scratch_buf : &local_scr;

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
        ib->len = 0;
        bool read_ok = ag_read_all_fd(fd, ib);
        int read_err = errno;
        close(fd);
        if (!read_ok) {
            if (err_buf != nullptr && err_cap > 0) {
                (void)snprintf(err_buf, err_cap, "read failed for %s: %s", path, strerror(read_err));
            }
            ag_buf_destroy(&local_in);
            ag_buf_destroy(&local_out);
            ag_buf_destroy(&local_scr);
            return false;
        }
        src = ib->data;
        src_len = ib->len;
    }

    if (skip_binary && csd_is_binary(src, src_len)) {
        if (mapped != nullptr) (void)munmap(mapped, mapped_len);
        if (out_skipped_binary != nullptr) {
            *out_skipped_binary = true;
        }
        ag_buf_destroy(&local_in);
        ag_buf_destroy(&local_out);
        ag_buf_destroy(&local_scr);
        return true;
    }

    size_t cnt = 0;
    bool ok = csd_engines_replace(engines, engine_count, wctxs, src, src_len, ob, sb, &cnt);
    if (!ok) {
        set_err(err_buf, err_cap, "replacement failed (out of memory)");
    } else {
        *out_replacements = cnt;
        if (mode == CSD_FAST_IN_PLACE && cnt > 0) {
            ok = csd_atomic_write_file_checked(path, ob->data, ob->len, st.st_mode, &st,
                                               backup_suffix, err_buf, err_cap);
        } else if (mode == CSD_FAST_STDOUT) {
            const char *wsrc = cnt > 0 ? ob->data : src;
            size_t wlen = cnt > 0 ? ob->len : src_len;
            if (wlen > 0 && !ag_write_all_fd(out_fd, wsrc, wlen)) {
                if (err_buf != nullptr && err_cap > 0) {
                    (void)snprintf(err_buf, err_cap, "write failed: %s", strerror(errno));
                }
                ok = false;
            }
        }
    }

    if (mapped != nullptr) {
        (void)munmap(mapped, mapped_len);
    }
    ag_buf_destroy(&local_in);
    ag_buf_destroy(&local_out);
    ag_buf_destroy(&local_scr);
    return ok;
}
