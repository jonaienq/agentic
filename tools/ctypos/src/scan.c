#include "ctypos.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <pthread/qos.h>
#include <sys/attr.h>
#include <sys/sysctl.h>
#include <sys/vnode.h>
#endif

#if defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__AVX2__) || defined(__SSE2__)
#include <immintrin.h>
#endif

// ============================================================================
// Results container
// ============================================================================

void ct_results_init(ct_results_t *res) {
    memset(res, 0, sizeof(*res));
    ag_arena_init(&res->arena, 32768);
    ag_buf_init(&res->diff_buf);
}

void ct_results_destroy(ct_results_t *res) {
    free(res->items);
    ag_arena_destroy(&res->arena);
    ag_buf_destroy(&res->diff_buf);
    memset(res, 0, sizeof(*res));
}

static bool results_push(ct_results_t *res, const char *path, size_t path_len,
                         uint32_t line_num, uint32_t col_num, uint32_t byte_offset,
                         size_t file_offset, const char *typo, uint16_t typo_len,
                         const char *corr, uint16_t corr_len) {
    if (res->len == res->cap) {
        size_t ncap = res->cap == 0 ? 32 : res->cap * 2;
        ct_finding_t *ni = (ct_finding_t *)realloc(res->items, ncap * sizeof(ct_finding_t));
        if (AG_UNLIKELY(ni == nullptr)) {
            return false;
        }
        res->items = ni;
        res->cap = ncap;
    }

    char *pdup = nullptr;
    if (res->len > 0 && res->items[res->len - 1].path_len == path_len &&
        memcmp(res->items[res->len - 1].path, path, path_len) == 0) {
        pdup = res->items[res->len - 1].path;
    } else {
        pdup = ag_arena_strndup(&res->arena, path, path_len);
        if (AG_UNLIKELY(pdup == nullptr)) return false;
    }

    char *tdup = ag_arena_strndup(&res->arena, typo, typo_len);
    char *cdup = ag_arena_strndup(&res->arena, corr, corr_len);
    if (AG_UNLIKELY(tdup == nullptr || cdup == nullptr)) {
        return false;
    }

    res->items[res->len++] = (ct_finding_t){
        .path = pdup,
        .path_len = path_len,
        .line_num = line_num,
        .col_num = col_num,
        .byte_offset = byte_offset,
        .file_offset = file_offset,
        .typo_len = typo_len,
        .corr_len = corr_len,
        .typo = tdup,
        .correction = cdup,
    };
    return true;
}

static int cmp_finding(const void *a, const void *b) {
    const ct_finding_t *fa = (const ct_finding_t *)a;
    const ct_finding_t *fb = (const ct_finding_t *)b;
    int c = strcmp(fa->path, fb->path);
    if (c != 0) return c;
    if (fa->file_offset < fb->file_offset) return -1;
    if (fa->file_offset > fb->file_offset) return 1;
    return 0;
}

void ct_results_sort(ct_results_t *res) {
    if (res->len > 1) {
        qsort(res->items, res->len, sizeof(ct_finding_t), cmp_finding);
    }
}

// ============================================================================
// Binary detection (SIMD) & span helpers
// ============================================================================

bool ct_is_binary(const char *buf, size_t len) {
    size_t n = len < CT_BINARY_CHECK_BYTES ? len : CT_BINARY_CHECK_BYTES;
    if (n == 0) return false;
    const unsigned char *p = (const unsigned char *)buf;
    size_t i = 0;

#if defined(__aarch64__)
    for (; i + 64 <= n; i += 64) {
        uint8x16_t v0 = vld1q_u8(p + i);
        uint8x16_t v1 = vld1q_u8(p + i + 16);
        uint8x16_t v2 = vld1q_u8(p + i + 32);
        uint8x16_t v3 = vld1q_u8(p + i + 48);
        uint8x16_t m01 = vminq_u8(v0, v1);
        uint8x16_t m23 = vminq_u8(v2, v3);
        if (AG_UNLIKELY(vminvq_u8(vminq_u8(m01, m23)) == 0)) {
            return true;
        }
    }
    for (; i + 16 <= n; i += 16) {
        if (AG_UNLIKELY(vminvq_u8(vld1q_u8(p + i)) == 0)) {
            return true;
        }
    }
#elif defined(__AVX2__)
    const __m256i vzero = _mm256_setzero_si256();
    for (; i + 32 <= n; i += 32) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(p + i));
        if (AG_UNLIKELY(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, vzero)) != 0)) {
            return true;
        }
    }
#elif defined(__SSE2__)
    const __m128i vzero = _mm_setzero_si128();
    for (; i + 16 <= n; i += 16) {
        __m128i v = _mm_loadu_si128((const __m128i *)(p + i));
        if (AG_UNLIKELY(_mm_movemask_epi8(_mm_cmpeq_epi8(v, vzero)) != 0)) {
            return true;
        }
    }
#endif

    return i < n && memchr(p + i, '\0', n - i) != nullptr;
}

static int cmp_span(const void *a, const void *b) {
    const ct_span_t *sa = (const ct_span_t *)a;
    const ct_span_t *sb = (const ct_span_t *)b;
    if (sa->start < sb->start) return -1;
    if (sa->start > sb->start) return 1;
    if (sa->end < sb->end) return -1;
    if (sa->end > sb->end) return 1;
    return 0;
}

static size_t sort_and_merge_spans(ct_span_t *spans, size_t n) {
    if (n <= 1) return n;
    qsort(spans, n, sizeof(ct_span_t), cmp_span);
    size_t out = 0;
    for (size_t i = 0; i < n; ++i) {
        if (out > 0 && spans[i].start <= spans[out - 1].end) {
            if (spans[i].end > spans[out - 1].end) {
                spans[out - 1].end = spans[i].end;
            }
        } else {
            spans[out++] = spans[i];
        }
    }
    return out;
}

AG_INLINE bool span_overlaps(const ct_span_t *spans, size_t n, size_t *cursor,
                             size_t start, size_t end) {
    size_t i = *cursor;
    while (i < n && spans[i].end <= start) {
        i++;
    }
    *cursor = i;
    return i < n && spans[i].start < end;
}

// ============================================================================
// Fast ASCII classification tables (L1-resident) & SIMD non-ident skipper
// ============================================================================

enum : uint8_t {
    CH_LOWER = 1U << 0,
    CH_UPPER = 1U << 1,
    CH_DIGIT = 1U << 2,
    CH_UNDER = 1U << 3,
};

static const uint8_t k_ch_cls[256] = {
    ['0'] = CH_DIGIT, ['1'] = CH_DIGIT, ['2'] = CH_DIGIT, ['3'] = CH_DIGIT, ['4'] = CH_DIGIT,
    ['5'] = CH_DIGIT, ['6'] = CH_DIGIT, ['7'] = CH_DIGIT, ['8'] = CH_DIGIT, ['9'] = CH_DIGIT,
    ['A'] = CH_UPPER, ['B'] = CH_UPPER, ['C'] = CH_UPPER, ['D'] = CH_UPPER, ['E'] = CH_UPPER,
    ['F'] = CH_UPPER, ['G'] = CH_UPPER, ['H'] = CH_UPPER, ['I'] = CH_UPPER, ['J'] = CH_UPPER,
    ['K'] = CH_UPPER, ['L'] = CH_UPPER, ['M'] = CH_UPPER, ['N'] = CH_UPPER, ['O'] = CH_UPPER,
    ['P'] = CH_UPPER, ['Q'] = CH_UPPER, ['R'] = CH_UPPER, ['S'] = CH_UPPER, ['T'] = CH_UPPER,
    ['U'] = CH_UPPER, ['V'] = CH_UPPER, ['W'] = CH_UPPER, ['X'] = CH_UPPER, ['Y'] = CH_UPPER,
    ['Z'] = CH_UPPER, ['_'] = CH_UNDER,
    ['a'] = CH_LOWER, ['b'] = CH_LOWER, ['c'] = CH_LOWER, ['d'] = CH_LOWER, ['e'] = CH_LOWER,
    ['f'] = CH_LOWER, ['g'] = CH_LOWER, ['h'] = CH_LOWER, ['i'] = CH_LOWER, ['j'] = CH_LOWER,
    ['k'] = CH_LOWER, ['l'] = CH_LOWER, ['m'] = CH_LOWER, ['n'] = CH_LOWER, ['o'] = CH_LOWER,
    ['p'] = CH_LOWER, ['q'] = CH_LOWER, ['r'] = CH_LOWER, ['s'] = CH_LOWER, ['t'] = CH_LOWER,
    ['u'] = CH_LOWER, ['v'] = CH_LOWER, ['w'] = CH_LOWER, ['x'] = CH_LOWER, ['y'] = CH_LOWER,
    ['z'] = CH_LOWER,
};

AG_INLINE bool is_lower(unsigned char c) { return c >= 'a' && c <= 'z'; }
AG_INLINE bool is_upper(unsigned char c) { return c >= 'A' && c <= 'Z'; }
AG_INLINE bool is_alpha(unsigned char c) { return ((c | 0x20U) >= 'a' && (c | 0x20U) <= 'z'); }
AG_INLINE bool is_digit(unsigned char c) { return c >= '0' && c <= '9'; }
AG_INLINE bool is_hex(unsigned char c) {
    return (c >= '0' && c <= '9') || ((c | 0x20U) >= 'a' && (c | 0x20U) <= 'f');
}
AG_INLINE bool is_ident(unsigned char c) { return k_ch_cls[c] != 0; }
AG_INLINE bool is_url_stop(unsigned char c) {
    return c <= ' ' || c == '"' || c == '\'' || c == '`' || c == ')' || c == ']' ||
           c == '}' || c == '>' || c == '<' || c == ',' || c == ';';
}
AG_INLINE bool is_b64_char(unsigned char c) {
    return k_ch_cls[c] != 0 ? (c != '_') : (c == '+' || c == '/' || c == '=');
}

// SIMD skip non-identifier, non-backslash bytes ([A-Za-z0-9_\\] stops the scan).
// Fast 2-byte scalar peel handles 1-2 char delimiters (' ', ', ', '->') in 1 cycle
// before engaging the 16/32-byte SIMD vector loop for indentation/comments/punctuation runs.
AG_INLINE size_t ct_skip_non_ident(const char *buf, size_t p, size_t end) {
    if (p < end && (k_ch_cls[(unsigned char)buf[p]] != 0 || buf[p] == '\\')) return p;
    p++;
    if (p < end && (k_ch_cls[(unsigned char)buf[p]] != 0 || buf[p] == '\\')) return p;
    p++;
    if (p < end && (k_ch_cls[(unsigned char)buf[p]] != 0 || buf[p] == '\\')) return p;

#if defined(__aarch64__)
    const uint8x16_t v_20 = vdupq_n_u8(0x20U);
    const uint8x16_t v_a = vdupq_n_u8((uint8_t)'a');
    const uint8x16_t v_25 = vdupq_n_u8(25U);
    const uint8x16_t v_0 = vdupq_n_u8((uint8_t)'0');
    const uint8x16_t v_9 = vdupq_n_u8(9U);
    const uint8x16_t v_us = vdupq_n_u8((uint8_t)'_');
    const uint8x16_t v_bs = vdupq_n_u8((uint8_t)'\\');

    while (p + 16 <= end) {
        uint8x16_t v = vld1q_u8((const uint8_t *)(buf + p));
        uint8x16_t lo = vorrq_u8(v, v_20);
        uint8x16_t is_a = vcleq_u8(vsubq_u8(lo, v_a), v_25);
        uint8x16_t is_d = vcleq_u8(vsubq_u8(v, v_0), v_9);
        uint8x16_t is_ub = vorrq_u8(vceqq_u8(v, v_us), vceqq_u8(v, v_bs));
        uint8x16_t any = vorrq_u8(vorrq_u8(is_a, is_d), is_ub);
        if (vmaxvq_u8(any) == 0) {
            p += 16;
            continue;
        }
        uint8x8_t narrowed = vshrn_n_u16(vreinterpretq_u16_u8(any), 4);
        uint64_t bits = vget_lane_u64(vreinterpret_u64_u8(narrowed), 0) & 0x8888888888888888ULL;
        return p + ((unsigned)__builtin_ctzll(bits) >> 2);
    }
#elif defined(__AVX2__)
    const __m256i v_20 = _mm256_set1_epi8(0x20);
    const __m256i v_a_lo = _mm256_set1_epi8('a' - 1);
    const __m256i v_z_hi = _mm256_set1_epi8('z' + 1);
    const __m256i v_0_lo = _mm256_set1_epi8('0' - 1);
    const __m256i v_9_hi = _mm256_set1_epi8('9' + 1);
    const __m256i v_us = _mm256_set1_epi8('_');
    const __m256i v_bs = _mm256_set1_epi8('\\');

    while (p + 32 <= end) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(buf + p));
        __m256i lo = _mm256_or_si256(v, v_20);
        __m256i is_a = _mm256_and_si256(_mm256_cmpgt_epi8(lo, v_a_lo), _mm256_cmpgt_epi8(v_z_hi, lo));
        __m256i is_d = _mm256_and_si256(_mm256_cmpgt_epi8(v, v_0_lo), _mm256_cmpgt_epi8(v_9_hi, v));
        __m256i is_ub = _mm256_or_si256(_mm256_cmpeq_epi8(v, v_us), _mm256_cmpeq_epi8(v, v_bs));
        uint32_t mask = (uint32_t)_mm256_movemask_epi8(
            _mm256_or_si256(_mm256_or_si256(is_a, is_d), is_ub));
        if (mask == 0) {
            p += 32;
            continue;
        }
        return p + (unsigned)__builtin_ctz(mask);
    }
#elif defined(__SSE2__)
    const __m128i v_20 = _mm_set1_epi8(0x20);
    const __m128i v_a_lo = _mm_set1_epi8('a' - 1);
    const __m128i v_z_hi = _mm_set1_epi8('z' + 1);
    const __m128i v_0_lo = _mm_set1_epi8('0' - 1);
    const __m128i v_9_hi = _mm_set1_epi8('9' + 1);
    const __m128i v_us = _mm_set1_epi8('_');
    const __m128i v_bs = _mm_set1_epi8('\\');

    while (p + 16 <= end) {
        __m128i v = _mm_loadu_si128((const __m128i *)(buf + p));
        __m128i lo = _mm_or_si128(v, v_20);
        __m128i is_a = _mm_and_si128(_mm_cmpgt_epi8(lo, v_a_lo), _mm_cmpgt_epi8(v_z_hi, lo));
        __m128i is_d = _mm_and_si128(_mm_cmpgt_epi8(v, v_0_lo), _mm_cmpgt_epi8(v_9_hi, v));
        __m128i is_ub = _mm_or_si128(_mm_cmpeq_epi8(v, v_us), _mm_cmpeq_epi8(v, v_bs));
        uint32_t mask = (uint32_t)_mm_movemask_epi8(
            _mm_or_si128(_mm_or_si128(is_a, is_d), is_ub));
        if (mask == 0) {
            p += 16;
            continue;
        }
        return p + (unsigned)__builtin_ctz(mask);
    }
#endif

    while (p < end) {
        unsigned char c = (unsigned char)buf[p];
        if (k_ch_cls[c] != 0 || c == '\\') {
            return p;
        }
        p++;
    }
    return end;
}

// Detect email address starting at `p` (local@domain.tld).
// Only called when identifier at `p` is immediately followed by '@', '.', '+', or '-'.
static size_t detect_email_len(const char *buf, size_t p, size_t id_end, size_t end) {
    size_t q = id_end;
    while (q < end) {
        unsigned char c = (unsigned char)buf[q];
        if (k_ch_cls[c] != 0 || c == '.' || c == '+' || c == '-' || c == '%') {
            q++;
        } else {
            break;
        }
    }
    if (q >= end || buf[q] != '@' || q == p) {
        return 0;
    }
    q++; // skip '@'
    size_t dom_start = q;
    size_t dots = 0;
    size_t label_len = 0;
    size_t last_label_alpha = 0;
    while (q < end) {
        unsigned char c = (unsigned char)buf[q];
        if (is_alpha(c)) {
            label_len++;
            last_label_alpha++;
            q++;
        } else if (is_digit(c) || c == '-') {
            label_len++;
            last_label_alpha = 0;
            q++;
        } else if (c == '.') {
            if (label_len == 0) return 0;
            dots++;
            label_len = 0;
            last_label_alpha = 0;
            q++;
        } else {
            break;
        }
    }
    if (dots >= 1 && label_len >= 2 && last_label_alpha >= 2 && q > dom_start) {
        return q - p;
    }
    return 0;
}

static bool is_uuid_at(const char *buf, size_t p, size_t end) {
    if (p + 36 > end) return false;
    if (buf[p + 8] != '-' || buf[p + 13] != '-' || buf[p + 18] != '-' || buf[p + 23] != '-') {
        return false;
    }
    if (p + 36 < end && is_ident((unsigned char)buf[p + 36])) {
        return false;
    }
    for (size_t i = 0; i < 36; ++i) {
        if (i == 8 || i == 13 || i == 18 || i == 23) continue;
        if (!is_hex((unsigned char)buf[p + i])) return false;
    }
    return true;
}

static size_t detect_url_len(const char *buf, size_t p, size_t end) {
    if (!is_alpha((unsigned char)buf[p])) return 0;
    // Check "mailto:" explicitly
    if (p + 7 < end && (buf[p] == 'm' || buf[p] == 'M') &&
        (buf[p + 6] == ':') &&
        ((buf[p + 1] | 0x20) == 'a') && ((buf[p + 2] | 0x20) == 'i') &&
        ((buf[p + 3] | 0x20) == 'l') && ((buf[p + 4] | 0x20) == 't') &&
        ((buf[p + 5] | 0x20) == 'o')) {
        size_t q = p + 7;
        while (q < end && !is_url_stop((unsigned char)buf[q])) q++;
        return q - p;
    }
    // Check scheme "://" (scheme length 2..15)
    size_t q = p + 1;
    size_t max_scheme = p + 16 < end ? p + 16 : end;
    while (q < max_scheme) {
        unsigned char c = (unsigned char)buf[q];
        if (c == ':') {
            if (q - p >= 2 && q + 2 < end && buf[q + 1] == '/' && buf[q + 2] == '/') {
                size_t u = q + 3;
                while (u < end && !is_url_stop((unsigned char)buf[u])) u++;
                return u - p;
            }
            return 0;
        }
        if (!(is_alpha(c) || is_digit(c) || c == '+' || c == '-' || c == '.')) {
            return 0;
        }
        q++;
    }
    return 0;
}

// Returns length to skip if token at p is a base64 blob or long hex hash, else 0.
static size_t detect_opaque_or_hash_len(const char *buf, size_t p, size_t end) {
    // Pure hex hash (length >= 16, contains >= 1 digit, no trailing identifier letter)
    if (is_hex((unsigned char)buf[p])) {
        size_t q = p;
        size_t digits = 0;
        while (q < end && is_hex((unsigned char)buf[q])) {
            if (is_digit((unsigned char)buf[q])) digits++;
            q++;
        }
        if (q - p >= 16 && digits >= 1 && (q == end || !is_ident((unsigned char)buf[q]))) {
            return q - p;
        }
    }

    // Base64 / JWT / opaque API token
    size_t q = p;
    size_t digits = 0, uppers = 0, lowers = 0, pluses = 0, slashes = 0, eqs = 0;
    while (q < end && is_b64_char((unsigned char)buf[q])) {
        unsigned char c = (unsigned char)buf[q];
        if (is_digit(c)) digits++;
        else if (is_upper(c)) uppers++;
        else if (is_lower(c)) lowers++;
        else if (c == '+') pluses++;
        else if (c == '/') slashes++;
        else if (c == '=') eqs++;
        q++;
    }
    size_t run = q - p;
    if (run >= 20) {
        // Explicit base64 padding '=' at end (and no path-only slashes without digits/pluses)
        if (eqs > 0 && buf[q - 1] == '=' && (digits > 0 || pluses > 0 || (uppers >= 2 && lowers >= 2))) {
            return run;
        }
        // Contains '+' with mixed alphanumerics (never a normal identifier or path)
        if (pluses > 0 && uppers >= 2 && lowers >= 2) {
            return run;
        }
        // Long high-entropy token without '/' (e.g. JWT segment, base64url, API key)
        if (slashes == 0 && run >= 24 && digits >= 2 && uppers >= 3 && lowers >= 3) {
            return run;
        }
        // Very long base64 with '/' AND mixed digits + uppers + lowers (e.g. PEM line)
        if (slashes > 0 && run >= 32 && digits >= 3 && uppers >= 4 && lowers >= 4) {
            return run;
        }
    }
    return 0;
}

static bool matches_any_regex(ct_regex_t *const *res, size_t n, ct_regex_scratch_t *scratch,
                              const char *tok, size_t len) {
    for (size_t i = 0; i < n; ++i) {
        if (ct_regex_matches_token(res[i], scratch, tok, len)) {
            return true;
        }
    }
    return false;
}

static bool build_fixed_and_diff(const char *path, size_t path_len,
                                 const char *buf, size_t len,
                                 const ct_finding_t *findings, size_t count,
                                 ag_buf_t *out_fixed, ag_buf_t *out_diff) {
    if (count == 0) {
        return true;
    }

    if (out_fixed != nullptr) {
        out_fixed->len = 0;
        if (!ag_buf_reserve(out_fixed, len + count * 4)) {
            return false;
        }
        size_t prev = 0;
        for (size_t i = 0; i < count; ++i) {
            const ct_finding_t *f = &findings[i];
            if (f->file_offset < prev || f->file_offset + f->typo_len > len) {
                continue;
            }
            if (!ag_buf_append(out_fixed, buf + prev, f->file_offset - prev)) return false;
            if (!ag_buf_append(out_fixed, f->correction, f->corr_len)) return false;
            prev = f->file_offset + f->typo_len;
        }
        if (prev < len && !ag_buf_append(out_fixed, buf + prev, len - prev)) {
            return false;
        }
    }

    if (out_diff != nullptr) {
        if (!ag_buf_append_str(out_diff, "--- ") ||
            !ag_buf_append(out_diff, path, path_len) ||
            !ag_buf_append_str(out_diff, "\toriginal\n+++ ") ||
            !ag_buf_append(out_diff, path, path_len) ||
            !ag_buf_append_str(out_diff, "\tfixed\n")) {
            return false;
        }
        size_t i = 0;
        while (i < count) {
            uint32_t ln = findings[i].line_num;
            size_t line_start = findings[i].file_offset - findings[i].byte_offset;
            const char *nl = (const char *)memchr(buf + line_start, '\n', len - line_start);
            size_t line_end = nl != nullptr ? (size_t)(nl - buf) : len;
            size_t vis_end = line_end;
            if (vis_end > line_start && buf[vis_end - 1] == '\r') {
                vis_end--;
            }

            // Group all findings on this same line
            size_t j = i + 1;
            while (j < count && findings[j].line_num == ln) {
                j++;
            }

            if (!ag_buf_append_str(out_diff, "@@ -") ||
                !ag_buf_append_u64(out_diff, ln) ||
                !ag_buf_append_str(out_diff, " +") ||
                !ag_buf_append_u64(out_diff, ln) ||
                !ag_buf_append_str(out_diff, " @@\n-") ||
                !ag_buf_append(out_diff, buf + line_start, vis_end - line_start) ||
                !ag_buf_append_str(out_diff, "\n+")) {
                return false;
            }
            size_t prev = line_start;
            for (size_t k = i; k < j; ++k) {
                const ct_finding_t *f = &findings[k];
                if (f->file_offset < prev || f->file_offset + f->typo_len > vis_end) {
                    continue;
                }
                if (!ag_buf_append(out_diff, buf + prev, f->file_offset - prev)) return false;
                if (!ag_buf_append(out_diff, f->correction, f->corr_len)) return false;
                prev = f->file_offset + f->typo_len;
            }
            if (prev < vis_end && !ag_buf_append(out_diff, buf + prev, vis_end - prev)) {
                return false;
            }
            if (!ag_buf_append_ch(out_diff, '\n')) {
                return false;
            }
            i = j;
        }
    }

    return true;
}

bool ct_scan_buffer(const ct_config_t *cfg, const ct_opts_t *opts,
                    ct_regex_scratch_t *re_scratch,
                    const char *path, size_t path_len,
                    const char *buf, size_t len,
                    ct_results_t *res,
                    ag_buf_t *out_fixed) {
    if (len == 0 || ct_is_binary(buf, len)) {
        return true;
    }

    // Optional regex ignore spans ([default] extend-ignore-re)
    ct_span_t *spans = nullptr;
    size_t spans_len = 0;
    size_t spans_cap = 0;
    if (AG_UNLIKELY(cfg->ignore_re_len > 0)) {
        for (size_t i = 0; i < cfg->ignore_re_len; ++i) {
            (void)ct_regex_find_spans(cfg->ignore_re[i], re_scratch, buf, len,
                                      &spans, &spans_len, &spans_cap);
        }
        spans_len = sort_and_merge_spans(spans, spans_len);
    }

    size_t start_findings = res->len;
    size_t span_cursor = 0;
    uint32_t line_num = 1;
    size_t line_start = 0;
    char wlow[CT_MAX_WORD_LEN + 1];
    char idlow[256];
    char corr_buf[256];

    while (line_start < len) {
        const char *nl = (const char *)memchr(buf + line_start, '\n', len - line_start);
        size_t next_line = nl != nullptr ? (size_t)(nl - buf) + 1 : len;
        size_t line_end = nl != nullptr ? (size_t)(nl - buf) : len;
        if (line_end > line_start && buf[line_end - 1] == '\r') {
            line_end--;
        }

        size_t line_len = line_end - line_start;
        if (AG_LIKELY(line_len >= 3 && line_len <= CT_MAX_LINE_LEN)) {
            size_t p = line_start;
            while (p < line_end) {
                p = ct_skip_non_ident(buf, p, line_end);
                if (p >= line_end) break;
                unsigned char ch = (unsigned char)buf[p];

                // Skip C/JSON/Rust escape sequences so "\nword" splits cleanly
                if (AG_UNLIKELY(ch == '\\')) {
                    if (p + 1 < line_end) {
                        unsigned char nxt = (unsigned char)buf[p + 1];
                        if (nxt == 'x' && p + 3 < line_end &&
                            is_hex((unsigned char)buf[p + 2]) && is_hex((unsigned char)buf[p + 3])) {
                            p += 4;
                            continue;
                        }
                        if (nxt == 'u' && p + 5 < line_end &&
                            is_hex((unsigned char)buf[p + 2]) && is_hex((unsigned char)buf[p + 3]) &&
                            is_hex((unsigned char)buf[p + 4]) && is_hex((unsigned char)buf[p + 5])) {
                            p += 6;
                            continue;
                        }
                        if (nxt == 'U' && p + 9 < line_end) {
                            bool all_h = true;
                            for (size_t k = 2; k < 10; ++k) {
                                if (!is_hex((unsigned char)buf[p + k])) { all_h = false; break; }
                            }
                            if (all_h) { p += 10; continue; }
                        }
                        if (nxt == 'n' || nxt == 'r' || nxt == 't' || nxt == 'b' || nxt == 'f' ||
                            nxt == 'a' || nxt == 'v' || nxt == '0' || nxt == '\\' || nxt == '"' ||
                            nxt == '\'') {
                            p += 2;
                            continue;
                        }
                    }
                    p++;
                    continue;
                }

                // Single-pass fused identifier scan + FNV-1a hash + character-class bitmask!
                size_t id_start = p;
                uint8_t cls_mask = k_ch_cls[ch];
                uint64_t id_h = (0xcbf29ce484222325ULL ^ (uint64_t)ch) * 0x100000001b3ULL;
                p++;
                while (p < line_end) {
                    unsigned char uc = (unsigned char)buf[p];
                    uint8_t ccls = k_ch_cls[uc];
                    if (ccls == 0) break;
                    cls_mask |= ccls;
                    id_h ^= (uint64_t)uc;
                    id_h *= 0x100000001b3ULL;
                    p++;
                }
                size_t id_end = p;
                size_t id_len = id_end - id_start;
                unsigned char after = (id_end < line_end) ? (unsigned char)buf[id_end] : 0;

                // Hex literal 0x... (only when starting with '0')
                if (AG_UNLIKELY(ch == '0' && id_len >= 3 &&
                                (buf[id_start + 1] == 'x' || buf[id_start + 1] == 'X') &&
                                is_hex((unsigned char)buf[id_start + 2]))) {
                    bool all_hex_tail = true;
                    for (size_t k = id_start + 3; k < id_end; ++k) {
                        unsigned char hc = (unsigned char)buf[k];
                        if (!is_hex(hc) && hc != '_') {
                            all_hex_tail = false;
                            break;
                        }
                    }
                    if (all_hex_tail) {
                        continue;
                    }
                }

                // Trigger URL/email/UUID checks ONLY when boundary character matches!
                if (AG_UNLIKELY(after == ':' || after == '@' || after == '+' || after == '-' ||
                                after == '.')) {
                    if (after == ':' || after == '+' || after == '-' || after == '.') {
                        size_t url_len = detect_url_len(buf, id_start, line_end);
                        if (url_len > 0) {
                            p = id_start + url_len;
                            continue;
                        }
                    }
                    if (after == '@' || after == '.' || after == '+' || after == '-') {
                        size_t mail_len = detect_email_len(buf, id_start, id_end, line_end);
                        if (mail_len > 0) {
                            p = id_start + mail_len;
                            continue;
                        }
                    }
                    if (id_len == 8 && after == '-' && is_hex(ch) &&
                        is_uuid_at(buf, id_start, line_end)) {
                        p = id_start + 36;
                        continue;
                    }
                }

                // Trigger Base64 / long hex hash / JWT check ONLY when length >= 16 or followed by '+'/'/'
                if (AG_UNLIKELY(id_len >= 16 || after == '+' || after == '/')) {
                    size_t opaque_len = detect_opaque_or_hash_len(buf, id_start, line_end);
                    if (opaque_len > 0) {
                        p = id_start + opaque_len;
                        continue;
                    }
                }

                if (AG_UNLIKELY(spans_len > 0 &&
                                span_overlaps(spans, spans_len, &span_cursor, id_start, id_end))) {
                    continue;
                }

                if (AG_UNLIKELY(cfg->ignore_ident_re_len > 0 &&
                                matches_any_regex(cfg->ignore_ident_re, cfg->ignore_ident_re_len,
                                                  re_scratch, buf + id_start, id_len))) {
                    continue;
                }

                // Check [default.extend-identifiers] before splitting
                if (AG_UNLIKELY(cfg->dict.has_ident_rules && id_len < sizeof(idlow))) {
                    uint64_t ih = ct_lower_and_hash(buf + id_start, id_len, idlow);
                    const ct_dict_slot_t *islot = ct_htab_find(&cfg->dict.identifiers, idlow,
                                                               id_len, ih);
                    if (islot != nullptr) {
                        if (islot->val == nullptr) {
                            continue;
                        }
                        size_t clen = ct_apply_case(buf + id_start, id_len,
                                                    islot->val, islot->val_len,
                                                    (islot->flags & CT_SLOT_EXACT_VAL) != 0,
                                                    corr_buf, sizeof(corr_buf));
                        uint32_t boff = (uint32_t)(id_start - line_start);
                        if (!results_push(res, path, path_len, line_num, boff + 1, boff, id_start,
                                          buf + id_start, (uint16_t)id_len,
                                          corr_buf, (uint16_t)clen)) {
                            free(spans);
                            return false;
                        }
                        continue;
                    }
                }

                // Ultra-fast common case: pure lowercase ASCII single word [a-z]+
                // Hash is ALREADY computed in id_h during the scan — zero copy, zero second pass!
                if (AG_LIKELY(cls_mask == CH_LOWER)) {
                    if (id_len >= 3 && id_len <= CT_MAX_WORD_LEN) {
                        id_h ^= id_h >> 33;
                        id_h *= 0xff51afd7ed558ccdULL;
                        id_h ^= id_h >> 33;
                        uint64_t wh = id_h == 0 ? 1ULL : id_h;
                        const ct_dict_slot_t *slot = ct_htab_find(&cfg->dict.words, buf + id_start,
                                                                  id_len, wh);
                        if (AG_UNLIKELY(slot != nullptr && slot->val != nullptr)) {
                            if (AG_UNLIKELY(cfg->ignore_word_re_len > 0 &&
                                            matches_any_regex(cfg->ignore_word_re,
                                                              cfg->ignore_word_re_len, re_scratch,
                                                              buf + id_start, id_len))) {
                                continue;
                            }
                            size_t clen = ct_apply_case(buf + id_start, id_len,
                                                        slot->val, slot->val_len,
                                                        (slot->flags & CT_SLOT_EXACT_VAL) != 0,
                                                        corr_buf, sizeof(corr_buf));
                            uint32_t boff = (uint32_t)(id_start - line_start);
                            if (!results_push(res, path, path_len, line_num, boff + 1, boff,
                                              id_start, buf + id_start, (uint16_t)id_len,
                                              corr_buf, (uint16_t)clen)) {
                                free(spans);
                                return false;
                            }
                        }
                    }
                    continue;
                }

                // Fast snake_case / lower+digits path: NO uppercase chars -> zero copy, no camelCase checks!
                if (AG_LIKELY((cls_mask & CH_UPPER) == 0)) {
                    size_t w = id_start;
                    while (w < id_end) {
                        while (w < id_end && !is_lower((unsigned char)buf[w])) {
                            w++;
                        }
                        if (w >= id_end) break;
                        size_t w_start = w;
                        uint64_t wh = 0xcbf29ce484222325ULL;
                        while (w < id_end && is_lower((unsigned char)buf[w])) {
                            wh ^= (unsigned char)buf[w];
                            wh *= 0x100000001b3ULL;
                            w++;
                        }
                        size_t w_len = w - w_start;
                        if (w_len < 3 || w_len > CT_MAX_WORD_LEN) {
                            continue;
                        }
                        wh ^= wh >> 33;
                        wh *= 0xff51afd7ed558ccdULL;
                        wh ^= wh >> 33;
                        if (wh == 0) wh = 1ULL;
                        const ct_dict_slot_t *slot = ct_htab_find(&cfg->dict.words, buf + w_start,
                                                                  w_len, wh);
                        if (AG_UNLIKELY(slot != nullptr && slot->val != nullptr)) {
                            if (AG_UNLIKELY(cfg->ignore_word_re_len > 0 &&
                                            matches_any_regex(cfg->ignore_word_re,
                                                              cfg->ignore_word_re_len, re_scratch,
                                                              buf + w_start, w_len))) {
                                continue;
                            }
                            size_t clen = ct_apply_case(buf + w_start, w_len,
                                                        slot->val, slot->val_len,
                                                        (slot->flags & CT_SLOT_EXACT_VAL) != 0,
                                                        corr_buf, sizeof(corr_buf));
                            uint32_t boff = (uint32_t)(w_start - line_start);
                            if (!results_push(res, path, path_len, line_num, boff + 1, boff,
                                              w_start, buf + w_start, (uint16_t)w_len,
                                              corr_buf, (uint16_t)clen)) {
                                free(spans);
                                return false;
                            }
                        }
                    }
                    continue;
                }

                // Split mixed-case / snake_case / digits identifier into alphabetic words
                size_t w = id_start;
                while (w < id_end) {
                    while (w < id_end && !is_alpha((unsigned char)buf[w])) {
                        w++;
                    }
                    if (w >= id_end) break;

                    size_t w_start = w++;
                    while (w < id_end && is_alpha((unsigned char)buf[w])) {
                        unsigned char prev_c = (unsigned char)buf[w - 1];
                        unsigned char cur_c = (unsigned char)buf[w];
                        if (is_lower(prev_c) && is_upper(cur_c)) {
                            // camelCase boundary: get|Value
                            break;
                        }
                        if (is_upper(prev_c) && is_upper(cur_c) &&
                            w + 1 < id_end && is_lower((unsigned char)buf[w + 1])) {
                            // Acronym boundary: XML|Parser, HTTP|Server
                            break;
                        }
                        w++;
                    }
                    size_t w_end = w;
                    size_t w_len = w_end - w_start;
                    if (w_len < 3 || w_len > CT_MAX_WORD_LEN) {
                        continue;
                    }

                    uint64_t wh = ct_lower_and_hash(buf + w_start, w_len, wlow);
                    const ct_dict_slot_t *slot = ct_htab_find(&cfg->dict.words, wlow, w_len, wh);
                    if (AG_UNLIKELY(slot != nullptr && slot->val != nullptr)) {
                        if (AG_UNLIKELY(cfg->ignore_word_re_len > 0 &&
                                        matches_any_regex(cfg->ignore_word_re, cfg->ignore_word_re_len,
                                                          re_scratch, buf + w_start, w_len))) {
                            continue;
                        }
                        size_t clen = ct_apply_case(buf + w_start, w_len,
                                                    slot->val, slot->val_len,
                                                    (slot->flags & CT_SLOT_EXACT_VAL) != 0,
                                                    corr_buf, sizeof(corr_buf));
                        uint32_t boff = (uint32_t)(w_start - line_start);
                        if (!results_push(res, path, path_len, line_num, boff + 1, boff, w_start,
                                          buf + w_start, (uint16_t)w_len,
                                          corr_buf, (uint16_t)clen)) {
                            free(spans);
                            return false;
                        }
                    }
                }
            }
        }

        line_start = next_line;
        line_num++;
    }

    free(spans);

    size_t added = res->len - start_findings;
    if (added > 0 && (out_fixed != nullptr || opts->diff_mode)) {
        if (!build_fixed_and_diff(path, path_len, buf, len,
                                  res->items + start_findings, added,
                                  out_fixed, opts->diff_mode ? &res->diff_buf : nullptr)) {
            return false;
        }
    }

    return true;
}

// ============================================================================
// Atomic in-place file replacement (--write-changes)
// ============================================================================

static _Atomic uint64_t g_tmp_seq = 0;

static bool write_file_atomic(const char *path, const char *data, size_t len, mode_t mode) {
    char tmp_path[PATH_MAX];
    const char *slash = strrchr(path, '/');
    uint64_t seq = atomic_fetch_add_explicit(&g_tmp_seq, 1, memory_order_relaxed);
    unsigned long pid = (unsigned long)getpid();
    int n = 0;
    if (slash != nullptr) {
        size_t dlen = (size_t)(slash - path);
        n = snprintf(tmp_path, sizeof(tmp_path), "%.*s/.ctypos.tmp.%lu.%llu",
                     (int)dlen, path, pid, (unsigned long long)seq);
    } else {
        n = snprintf(tmp_path, sizeof(tmp_path), ".ctypos.tmp.%lu.%llu",
                     pid, (unsigned long long)seq);
    }
    if (n <= 0 || (size_t)n >= sizeof(tmp_path)) {
        return false;
    }

    int fd = open(tmp_path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, mode & 07777);
    if (fd < 0) {
        return false;
    }
    bool ok = ag_write_all_fd(fd, data, len);
    if (close(fd) != 0) {
        ok = false;
    }
    if (!ok) {
        (void)unlink(tmp_path);
        return false;
    }
    if (rename(tmp_path, path) != 0) {
        (void)unlink(tmp_path);
        return false;
    }
    return true;
}

// ============================================================================
// Parallel directory walker & scanner
// ============================================================================

typedef struct ct_ignore_node {
    ct_glob_list_t list;
    char *prefix;        // relative directory prefix (empty for root)
    size_t prefix_len;
    const struct ct_ignore_node *parent;
    struct ct_ignore_node *alloc_next;
} ct_ignore_node_t;

typedef struct {
    size_t name_off;
    uint16_t name_len;
    bool is_dir;
    bool is_reg;
    int64_t file_size; // -1 if unknown
} ct_dirent_item_t;

typedef struct {
    size_t name_off;
    uint16_t name_len;
    int64_t file_size;
} ct_reg_entry_t;

typedef struct {
    int dirfd;
    char *dir_path;
    size_t dir_path_len;
    bool root_is_dot;
    bool trailing_slash;
    char *names;
    ct_reg_entry_t *files;
    size_t count;
    alignas(AG_CACHE_LINE) _Atomic size_t next_idx;
    alignas(AG_CACHE_LINE) _Atomic int refs;
} ct_file_batch_t;

typedef enum : uint8_t {
    CT_TASK_DIR = 0,
    CT_TASK_BATCH = 1,
} ct_task_kind_t;

typedef struct {
    ct_task_kind_t kind;
    union {
        struct {
            char *path;
            size_t path_len;
            char *rel_path;
            size_t rel_len;
            const ct_ignore_node_t *ignore;
        } dir;
        ct_file_batch_t *batch;
    } u;
} ct_task_t;

typedef struct {
    const ct_config_t *cfg;
    const ct_opts_t *opts;
    int nthreads;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    ct_task_t *queue;
    size_t q_head;
    size_t q_tail;
    size_t q_cap;
    size_t active;
    _Atomic size_t queued_count;
    bool done;
    ct_ignore_node_t *ignore_alloc_head;
} ct_work_pool_t;

typedef struct {
    alignas(AG_CACHE_LINE) ct_work_pool_t *pool;
    ct_results_t results;
    ct_regex_scratch_t *re_scratch;
    ag_buf_t file_buf;
    ag_buf_t fixed_buf;
    ag_buf_t dir_names;
    ct_dirent_item_t *dir_items;
    size_t dir_items_cap;
#if defined(__APPLE__)
    unsigned char *bulk_buf;
    size_t bulk_buf_cap;
#endif
} ct_worker_t;

static bool ignore_chain_excluded(const ct_ignore_node_t *node, const char *rel_path,
                                  size_t rel_len, const char *base, size_t base_len, bool is_dir) {
    // Walk from outermost ancestor to innermost so child .gitignore rules override parent rules.
    const ct_ignore_node_t *stack[64];
    size_t depth = 0;
    for (const ct_ignore_node_t *cur = node; cur != nullptr && depth < 64; cur = cur->parent) {
        stack[depth++] = cur;
    }
    bool excluded = false;
    for (size_t i = depth; i > 0; --i) {
        const ct_ignore_node_t *cur = stack[i - 1];
        const char *sub_rel = rel_path;
        size_t sub_len = rel_len;
        if (cur->prefix_len > 0 && rel_len > cur->prefix_len &&
            memcmp(rel_path, cur->prefix, cur->prefix_len) == 0 &&
            rel_path[cur->prefix_len] == '/') {
            sub_rel = rel_path + cur->prefix_len + 1;
            sub_len = rel_len - cur->prefix_len - 1;
        }
        for (size_t r = 0; r < cur->list.len; ++r) {
            if (ct_glob_rule_match(&cur->list.rules[r], sub_rel, sub_len, base, base_len, is_dir)) {
                excluded = !cur->list.rules[r].negated;
            }
        }
    }
    return excluded;
}

static bool is_default_ignored_dir(const char *name, size_t len, bool ignore_vcs) {
    if (ignore_vcs) {
        if ((len == 4 && memcmp(name, ".git", 4) == 0) ||
            (len == 3 && memcmp(name, ".hg", 3) == 0) ||
            (len == 4 && memcmp(name, ".svn", 4) == 0)) {
            return true;
        }
    }
    if ((len == 6 && memcmp(name, "target", 6) == 0) ||
        (len == 12 && memcmp(name, "node_modules", 12) == 0) ||
        (len == 5 && memcmp(name, "build", 5) == 0)) {
        return true;
    }
    return false;
}

static bool should_skip_entry(const ct_config_t *cfg, const ct_opts_t *opts,
                              const ct_ignore_node_t *ignore_chain,
                              const char *rel_path, size_t rel_len,
                              const char *name, size_t name_len, bool is_dir) {
    bool respect_ignore = !opts->no_ignore;
    bool skip_hidden = !opts->hidden;
    if (cfg->ignore_hidden_set && !opts->hidden) {
        skip_hidden = cfg->ignore_hidden;
    }
    bool respect_vcs = respect_ignore;
    if (cfg->ignore_vcs_set && !opts->no_ignore) {
        respect_vcs = cfg->ignore_vcs;
    }

    if (name_len > 0 && name[0] == '.') {
        if (respect_vcs && name_len == 4 && memcmp(name, ".git", 4) == 0) {
            return true;
        }
        if (skip_hidden) {
            return true;
        }
    }
    if (is_dir && respect_ignore && is_default_ignored_dir(name, name_len, respect_vcs)) {
        return true;
    }
    if (!is_dir && respect_ignore &&
        ((name_len == 11 && (memcmp(name, "_typos.toml", 11) == 0 ||
                             memcmp(name, ".typos.toml", 11) == 0)) ||
         (name_len == 10 && memcmp(name, "typos.toml", 10) == 0))) {
        return true;
    }
    if (cfg->excludes.len > 0 &&
        ct_glob_list_is_excluded(&cfg->excludes, rel_path, rel_len, name, name_len, is_dir)) {
        return true;
    }
    if (respect_ignore && ignore_chain != nullptr &&
        ignore_chain_excluded(ignore_chain, rel_path, rel_len, name, name_len, is_dir)) {
        return true;
    }
    return false;
}

static bool pool_reserve_locked(ct_work_pool_t *pool, size_t extra) {
    size_t count = pool->q_tail - pool->q_head;
    if (count + extra <= pool->q_cap) {
        return true;
    }
    size_t ncap = pool->q_cap == 0 ? 128 : pool->q_cap;
    while (ncap < count + extra) {
        ncap *= 2;
    }
    ct_task_t *nq = (ct_task_t *)malloc(ncap * sizeof(ct_task_t));
    if (nq == nullptr) {
        return false;
    }
    for (size_t i = 0; i < count; ++i) {
        nq[i] = pool->queue[(pool->q_head + i) & (pool->q_cap - 1)];
    }
    free(pool->queue);
    pool->queue = nq;
    pool->q_head = 0;
    pool->q_tail = count;
    pool->q_cap = ncap;
    return true;
}

static bool pool_push_tasks(ct_work_pool_t *pool, const ct_task_t *tasks, size_t n) {
    if (n == 0) return true;
    pthread_mutex_lock(&pool->mu);
    if (!pool_reserve_locked(pool, n)) {
        pthread_mutex_unlock(&pool->mu);
        return false;
    }
    for (size_t i = 0; i < n; ++i) {
        pool->queue[pool->q_tail & (pool->q_cap - 1)] = tasks[i];
        pool->q_tail++;
    }
    pool->active += n;
    atomic_store_explicit(&pool->queued_count, pool->q_tail - pool->q_head, memory_order_relaxed);
    if (n == 1) {
        pthread_cond_signal(&pool->cv);
    } else {
        pthread_cond_broadcast(&pool->cv);
    }
    pthread_mutex_unlock(&pool->mu);
    return true;
}

static bool pool_push_dir(ct_work_pool_t *pool, const char *path, size_t path_len,
                          const char *rel_path, size_t rel_len,
                          const ct_ignore_node_t *ignore) {
    char *pdup = (char *)malloc(path_len + 1);
    char *rdup = (char *)malloc(rel_len + 1);
    if (pdup == nullptr || rdup == nullptr) {
        free(pdup);
        free(rdup);
        return false;
    }
    memcpy(pdup, path, path_len);
    pdup[path_len] = '\0';
    if (rel_len > 0) memcpy(rdup, rel_path, rel_len);
    rdup[rel_len] = '\0';

    ct_task_t t = {
        .kind = CT_TASK_DIR,
        .u.dir = {
            .path = pdup,
            .path_len = path_len,
            .rel_path = rdup,
            .rel_len = rel_len,
            .ignore = ignore,
        },
    };
    if (!pool_push_tasks(pool, &t, 1)) {
        free(pdup);
        free(rdup);
        return false;
    }
    return true;
}

static void file_batch_release(ct_file_batch_t *batch) {
    if (atomic_fetch_sub_explicit(&batch->refs, 1, memory_order_acq_rel) == 1) {
        close(batch->dirfd);
        free(batch->dir_path);
        free(batch->names);
        free(batch->files);
        free(batch);
    }
}

static void scan_single_fd(ct_worker_t *w, int fd, int64_t known_size,
                           const char *full_path, size_t full_len);

static void worker_process_file_batch(ct_worker_t *w, ct_file_batch_t *batch) {
    constexpr size_t CHUNK = 16;
    char child_path[PATH_MAX];
    for (;;) {
        size_t start = atomic_fetch_add_explicit(&batch->next_idx, CHUNK, memory_order_relaxed);
        if (start >= batch->count) {
            break;
        }
        size_t stop = start + CHUNK;
        if (stop > batch->count) stop = batch->count;
        for (size_t i = start; i < stop; ++i) {
            const ct_reg_entry_t *fe = &batch->files[i];
            const char *name = batch->names + fe->name_off;
            size_t nlen = fe->name_len;
            size_t cp_len = 0;
            if (batch->root_is_dot) {
                if (2 + nlen >= sizeof(child_path)) continue;
                child_path[0] = '.';
                child_path[1] = '/';
                memcpy(child_path + 2, name, nlen + 1);
                cp_len = 2 + nlen;
            } else if (batch->trailing_slash) {
                if (batch->dir_path_len + nlen >= sizeof(child_path)) continue;
                memcpy(child_path, batch->dir_path, batch->dir_path_len);
                memcpy(child_path + batch->dir_path_len, name, nlen + 1);
                cp_len = batch->dir_path_len + nlen;
            } else {
                if (batch->dir_path_len + 1 + nlen >= sizeof(child_path)) continue;
                memcpy(child_path, batch->dir_path, batch->dir_path_len);
                child_path[batch->dir_path_len] = '/';
                memcpy(child_path + batch->dir_path_len + 1, name, nlen + 1);
                cp_len = batch->dir_path_len + 1 + nlen;
            }
            int fd = openat(batch->dirfd, name, O_RDONLY | O_CLOEXEC);
            if (fd >= 0) {
                scan_single_fd(w, fd, fe->file_size, child_path, cp_len);
                close(fd);
            }
        }
    }
    file_batch_release(batch);
}

static const ct_ignore_node_t *pool_load_gitignore(ct_work_pool_t *pool, int dirfd,
                                                   const char *rel_path, size_t rel_len,
                                                   const ct_ignore_node_t *parent,
                                                   ag_buf_t *scratch_buf) {
    int fd = openat(dirfd, ".gitignore", O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return parent;
    }
    scratch_buf->len = 0;
    bool ok = ag_read_all_fd(fd, scratch_buf);
    close(fd);
    if (!ok || scratch_buf->len == 0) {
        return parent;
    }

    ct_ignore_node_t *node = (ct_ignore_node_t *)calloc(1, sizeof(ct_ignore_node_t));
    if (node == nullptr) {
        return parent;
    }
    if (!ct_glob_list_parse_gitignore(&node->list, scratch_buf->data, scratch_buf->len) ||
        node->list.len == 0) {
        ct_glob_list_destroy(&node->list);
        free(node);
        return parent;
    }
    node->prefix = (char *)malloc(rel_len + 1);
    if (node->prefix == nullptr) {
        ct_glob_list_destroy(&node->list);
        free(node);
        return parent;
    }
    if (rel_len > 0) memcpy(node->prefix, rel_path, rel_len);
    node->prefix[rel_len] = '\0';
    node->prefix_len = rel_len;
    node->parent = parent;

    pthread_mutex_lock(&pool->mu);
    node->alloc_next = pool->ignore_alloc_head;
    pool->ignore_alloc_head = node;
    pthread_mutex_unlock(&pool->mu);
    return node;
}

static bool read_fd_into_buf(int fd, int64_t known_size, ag_buf_t *buf) {
    buf->len = 0;
    if (known_size == 0) {
        return true;
    }
    if (known_size > (int64_t)CT_MAX_FILE_SIZE) {
        return false;
    }
    if (known_size > 0) {
        size_t want = (size_t)known_size;
        if (!ag_buf_reserve(buf, want)) {
            return false;
        }
        size_t total = 0;
        while (total < want) {
            ssize_t n = read(fd, buf->data + total, want - total);
            if (n < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (n == 0) break;
            total += (size_t)n;
        }
        buf->len = total;
        buf->data[total] = '\0';
        return true;
    }

    // Unknown size (Linux or direct file path): fstat once or stream into reusable buf
    struct stat st;
    if (fstat(fd, &st) == 0 && S_ISREG(st.st_mode)) {
        if (st.st_size == 0) {
            return true;
        }
        if ((size_t)st.st_size > CT_MAX_FILE_SIZE) {
            return false;
        }
        size_t want = (size_t)st.st_size;
        if (!ag_buf_reserve(buf, want)) {
            return false;
        }
        size_t total = 0;
        while (total < want) {
            ssize_t n = read(fd, buf->data + total, want - total);
            if (n < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (n == 0) break;
            total += (size_t)n;
        }
        buf->len = total;
        buf->data[total] = '\0';
        return true;
    }
    return ag_read_all_fd(fd, buf);
}

static void scan_single_fd(ct_worker_t *w, int fd, int64_t known_size,
                           const char *full_path, size_t full_len) {
    if (!read_fd_into_buf(fd, known_size, &w->file_buf) || w->file_buf.len == 0) {
        return;
    }

    size_t prev_findings = w->results.len;
    ag_buf_t *fixed_ptr = w->pool->opts->write_changes ? &w->fixed_buf : nullptr;
    (void)ct_scan_buffer(w->pool->cfg, w->pool->opts, w->re_scratch,
                         full_path, full_len,
                         w->file_buf.data, w->file_buf.len,
                         &w->results, fixed_ptr);

    if (w->pool->opts->write_changes && w->results.len > prev_findings) {
        struct stat st;
        mode_t mode = 0644;
        if (fstat(fd, &st) == 0) {
            mode = st.st_mode;
        }
        if (!write_file_atomic(full_path, w->fixed_buf.data, w->fixed_buf.len, mode)) {
            w->results.write_error = true;
        }
    }
}

static bool worker_push_dirent(ct_worker_t *w, size_t *count, const char *name, size_t nlen,
                               bool is_dir, bool is_reg, int64_t fsize) {
    if (*count == w->dir_items_cap) {
        size_t ncap = w->dir_items_cap == 0 ? 128 : w->dir_items_cap * 2;
        ct_dirent_item_t *ni = (ct_dirent_item_t *)realloc(w->dir_items,
                                                           ncap * sizeof(ct_dirent_item_t));
        if (ni == nullptr) return false;
        w->dir_items = ni;
        w->dir_items_cap = ncap;
    }
    size_t off = w->dir_names.len;
    if (!ag_buf_append(&w->dir_names, name, nlen) || !ag_buf_append_ch(&w->dir_names, '\0')) {
        return false;
    }
    w->dir_items[(*count)++] = (ct_dirent_item_t){
        .name_off = off,
        .name_len = (uint16_t)nlen,
        .is_dir = is_dir,
        .is_reg = is_reg,
        .file_size = fsize,
    };
    return true;
}

static void worker_process_dir(ct_worker_t *w, const ct_task_t *task) {
    const char *dir_path = task->u.dir.path;
    size_t dir_path_len = task->u.dir.path_len;
    const char *dir_rel = task->u.dir.rel_path;
    size_t dir_rel_len = task->u.dir.rel_len;

    int dirfd = open(dir_path, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dirfd < 0) {
        return;
    }

    w->dir_names.len = 0;
    size_t entry_count = 0;
    bool has_gitignore = false;

#if defined(__APPLE__)
    struct attrlist al;
    memset(&al, 0, sizeof(al));
    al.bitmapcount = ATTR_BIT_MAP_COUNT;
    al.commonattr = ATTR_CMN_RETURNED_ATTRS | ATTR_CMN_NAME | ATTR_CMN_OBJTYPE;
    al.fileattr = ATTR_FILE_DATALENGTH;

    if (w->bulk_buf == nullptr) {
        w->bulk_buf_cap = 65536;
        w->bulk_buf = (unsigned char *)malloc(w->bulk_buf_cap);
        if (w->bulk_buf == nullptr) {
            close(dirfd);
            return;
        }
    }

    for (;;) {
        int nret = getattrlistbulk(dirfd, &al, w->bulk_buf, w->bulk_buf_cap, 0);
        if (nret <= 0) {
            break;
        }
        const unsigned char *ptr = w->bulk_buf;
        for (int i = 0; i < nret; ++i) {
            uint32_t rec_len = 0;
            memcpy(&rec_len, ptr, sizeof(rec_len));
            if (rec_len < sizeof(uint32_t) + sizeof(attribute_set_t)) {
                break;
            }
            const unsigned char *cur = ptr + sizeof(uint32_t);
            attribute_set_t ret_attrs;
            memcpy(&ret_attrs, cur, sizeof(ret_attrs));
            cur += sizeof(ret_attrs);

            const char *name = nullptr;
            size_t nlen = 0;
            if (ret_attrs.commonattr & ATTR_CMN_NAME) {
                attrreference_t nref;
                memcpy(&nref, cur, sizeof(nref));
                name = (const char *)(cur + nref.attr_dataoffset);
                nlen = strnlen(name, nref.attr_length);
                cur += sizeof(nref);
            }
            fsobj_type_t otype = VNON;
            if (ret_attrs.commonattr & ATTR_CMN_OBJTYPE) {
                memcpy(&otype, cur, sizeof(otype));
                cur += sizeof(otype);
            }
            int64_t fsize = -1;
            if (ret_attrs.fileattr & ATTR_FILE_DATALENGTH) {
                off_t dl = 0;
                memcpy(&dl, cur, sizeof(dl));
                fsize = (int64_t)dl;
            }

            ptr += rec_len;

            if (name == nullptr || nlen == 0 || nlen > 1024) continue;
            if (name[0] == '.' && (nlen == 1 || (nlen == 2 && name[1] == '.'))) continue;

            if (otype == VREG && nlen == 10 && memcmp(name, ".gitignore", 10) == 0) {
                has_gitignore = true;
            }
            if (otype == VDIR || otype == VREG) {
                if (!worker_push_dirent(w, &entry_count, name, nlen,
                                        otype == VDIR, otype == VREG, fsize)) {
                    break;
                }
            }
        }
    }
#else
    int dup_fd = dup(dirfd);
    DIR *dp = dup_fd >= 0 ? fdopendir(dup_fd) : nullptr;
    if (dp != nullptr) {
        struct dirent *de = nullptr;
        while ((de = readdir(dp)) != nullptr) {
            const char *name = de->d_name;
            size_t nlen = strlen(name);
            if (nlen == 0 || nlen > 1024) continue;
            if (name[0] == '.' && (nlen == 1 || (nlen == 2 && name[1] == '.'))) continue;

            bool is_dir = false;
            bool is_reg = false;
            if (de->d_type == DT_DIR) {
                is_dir = true;
            } else if (de->d_type == DT_REG) {
                is_reg = true;
            } else if (de->d_type == DT_UNKNOWN) {
                struct stat st;
                if (fstatat(dirfd, name, &st, AT_SYMLINK_NOFOLLOW) == 0) {
                    is_dir = S_ISDIR(st.st_mode);
                    is_reg = S_ISREG(st.st_mode);
                }
            }
            if (is_reg && nlen == 10 && memcmp(name, ".gitignore", 10) == 0) {
                has_gitignore = true;
            }
            if (is_dir || is_reg) {
                if (!worker_push_dirent(w, &entry_count, name, nlen, is_dir, is_reg, -1)) {
                    break;
                }
            }
        }
        closedir(dp);
    } else if (dup_fd >= 0) {
        close(dup_fd);
    }
#endif

    const ct_ignore_node_t *cur_ignore = task->u.dir.ignore;
    if (has_gitignore && !w->pool->opts->no_ignore) {
        cur_ignore = pool_load_gitignore(w->pool, dirfd, dir_rel, dir_rel_len,
                                         task->u.dir.ignore, &w->file_buf);
    }

    char child_path[PATH_MAX];
    char child_rel[PATH_MAX];
    bool root_is_dot = (dir_path_len == 1 && dir_path[0] == '.');
    bool trailing_slash = (dir_path_len > 0 && dir_path[dir_path_len - 1] == '/');

    // First pass: collect kept subdirs (pushed in one batch) and kept regular files
    ct_task_t dir_stack[32];
    ct_task_t *dir_tasks = dir_stack;
    size_t dir_tasks_len = 0;
    size_t dir_tasks_cap = 32;

    size_t reg_indices_stack[64];
    size_t *reg_indices = reg_indices_stack;
    size_t reg_count = 0;
    size_t reg_cap = 64;

    for (size_t i = 0; i < entry_count; ++i) {
        const ct_dirent_item_t *it = &w->dir_items[i];
        const char *name = w->dir_names.data + it->name_off;
        size_t nlen = it->name_len;

        size_t cr_len = 0;
        if (dir_rel_len == 0) {
            if (nlen >= sizeof(child_rel)) continue;
            memcpy(child_rel, name, nlen + 1);
            cr_len = nlen;
        } else {
            if (dir_rel_len + 1 + nlen >= sizeof(child_rel)) continue;
            memcpy(child_rel, dir_rel, dir_rel_len);
            child_rel[dir_rel_len] = '/';
            memcpy(child_rel + dir_rel_len + 1, name, nlen + 1);
            cr_len = dir_rel_len + 1 + nlen;
        }

        if (should_skip_entry(w->pool->cfg, w->pool->opts, cur_ignore,
                              child_rel, cr_len, name, nlen, it->is_dir)) {
            continue;
        }

        if (it->is_dir) {
            size_t cp_len = 0;
            if (root_is_dot) {
                if (2 + nlen >= sizeof(child_path)) continue;
                child_path[0] = '.';
                child_path[1] = '/';
                memcpy(child_path + 2, name, nlen + 1);
                cp_len = 2 + nlen;
            } else if (trailing_slash) {
                if (dir_path_len + nlen >= sizeof(child_path)) continue;
                memcpy(child_path, dir_path, dir_path_len);
                memcpy(child_path + dir_path_len, name, nlen + 1);
                cp_len = dir_path_len + nlen;
            } else {
                if (dir_path_len + 1 + nlen >= sizeof(child_path)) continue;
                memcpy(child_path, dir_path, dir_path_len);
                child_path[dir_path_len] = '/';
                memcpy(child_path + dir_path_len + 1, name, nlen + 1);
                cp_len = dir_path_len + 1 + nlen;
            }
            char *pdup = (char *)malloc(cp_len + 1);
            char *rdup = (char *)malloc(cr_len + 1);
            if (pdup == nullptr || rdup == nullptr) {
                free(pdup);
                free(rdup);
                continue;
            }
            memcpy(pdup, child_path, cp_len + 1);
            memcpy(rdup, child_rel, cr_len + 1);
            if (dir_tasks_len == dir_tasks_cap) {
                size_t ncap = dir_tasks_cap * 2;
                ct_task_t *nt = (ct_task_t *)malloc(ncap * sizeof(ct_task_t));
                if (nt == nullptr) {
                    free(pdup);
                    free(rdup);
                    continue;
                }
                memcpy(nt, dir_tasks, dir_tasks_len * sizeof(ct_task_t));
                if (dir_tasks != dir_stack) free(dir_tasks);
                dir_tasks = nt;
                dir_tasks_cap = ncap;
            }
            dir_tasks[dir_tasks_len++] = (ct_task_t){
                .kind = CT_TASK_DIR,
                .u.dir = {
                    .path = pdup,
                    .path_len = cp_len,
                    .rel_path = rdup,
                    .rel_len = cr_len,
                    .ignore = cur_ignore,
                },
            };
        } else if (it->is_reg) {
            if (it->file_size == 0 || it->file_size > (int64_t)CT_MAX_FILE_SIZE) {
                continue;
            }
            if (reg_count == reg_cap) {
                size_t ncap = reg_cap * 2;
                size_t *nr = (size_t *)malloc(ncap * sizeof(size_t));
                if (nr == nullptr) continue;
                memcpy(nr, reg_indices, reg_count * sizeof(size_t));
                if (reg_indices != reg_indices_stack) free(reg_indices);
                reg_indices = nr;
                reg_cap = ncap;
            }
            reg_indices[reg_count++] = i;
        }
    }

    if (dir_tasks_len > 0) {
        if (!pool_push_tasks(w->pool, dir_tasks, dir_tasks_len)) {
            for (size_t i = 0; i < dir_tasks_len; ++i) {
                free(dir_tasks[i].u.dir.path);
                free(dir_tasks[i].u.dir.rel_path);
            }
        }
    }
    if (dir_tasks != dir_stack) free(dir_tasks);

    // Share a directory's regular files via atomic chunk-stealing ONLY when the directory
    // queue has no other pending work (e.g., flat directory or tail straggler) so workers
    // naturally spread across distinct dirfd vnodes without APFS dirfd lock contention!
    if (w->pool->nthreads > 1 && reg_count > 32 &&
        atomic_load_explicit(&w->pool->queued_count, memory_order_relaxed) == 0) {
        void *batch_raw = nullptr;
        ct_file_batch_t *batch = nullptr;
        if (posix_memalign(&batch_raw, AG_CACHE_LINE, sizeof(ct_file_batch_t)) == 0 &&
            batch_raw != nullptr) {
            memset(batch_raw, 0, sizeof(ct_file_batch_t));
            batch = (ct_file_batch_t *)batch_raw;
        }
        if (batch != nullptr) {
            char *dp_copy = (char *)malloc(dir_path_len + 1);
            char *names_copy = (char *)malloc(w->dir_names.len + 1);
            ct_reg_entry_t *files = (ct_reg_entry_t *)malloc(reg_count * sizeof(ct_reg_entry_t));
            if (dp_copy != nullptr && names_copy != nullptr && files != nullptr) {
                memcpy(dp_copy, dir_path, dir_path_len + 1);
                memcpy(names_copy, w->dir_names.data, w->dir_names.len);
                names_copy[w->dir_names.len] = '\0';
                for (size_t k = 0; k < reg_count; ++k) {
                    const ct_dirent_item_t *it = &w->dir_items[reg_indices[k]];
                    files[k] = (ct_reg_entry_t){
                        .name_off = it->name_off,
                        .name_len = it->name_len,
                        .file_size = it->file_size,
                    };
                }
                size_t chunks = (reg_count + 15) / 16;
                size_t helpers = chunks > 1 ? chunks - 1 : 0;
                if (helpers > (size_t)(w->pool->nthreads - 1)) {
                    helpers = (size_t)(w->pool->nthreads - 1);
                }
                batch->dirfd = dirfd;
                batch->dir_path = dp_copy;
                batch->dir_path_len = dir_path_len;
                batch->root_is_dot = root_is_dot;
                batch->trailing_slash = trailing_slash;
                batch->names = names_copy;
                batch->files = files;
                batch->count = reg_count;
                atomic_init(&batch->next_idx, 0);
                atomic_init(&batch->refs, (int)(1 + helpers));

                if (helpers > 0) {
                    ct_task_t htasks[64];
                    size_t hcap = helpers < 64 ? helpers : 64;
                    for (size_t h = 0; h < hcap; ++h) {
                        htasks[h].kind = CT_TASK_BATCH;
                        htasks[h].u.batch = batch;
                    }
                    if (!pool_push_tasks(w->pool, htasks, hcap)) {
                        atomic_fetch_sub_explicit(&batch->refs, (int)hcap, memory_order_relaxed);
                    }
                }
                if (reg_indices != reg_indices_stack) free(reg_indices);
                worker_process_file_batch(w, batch);
                return; // batch owns and closes dirfd
            }
            free(dp_copy);
            free(names_copy);
            free(files);
            free(batch);
        }
    }

    // Inline fast path for small directories or single-threaded mode
    for (size_t k = 0; k < reg_count; ++k) {
        const ct_dirent_item_t *it = &w->dir_items[reg_indices[k]];
        const char *name = w->dir_names.data + it->name_off;
        size_t nlen = it->name_len;

        size_t cp_len = 0;
        if (root_is_dot) {
            if (2 + nlen >= sizeof(child_path)) continue;
            child_path[0] = '.';
            child_path[1] = '/';
            memcpy(child_path + 2, name, nlen + 1);
            cp_len = 2 + nlen;
        } else if (trailing_slash) {
            if (dir_path_len + nlen >= sizeof(child_path)) continue;
            memcpy(child_path, dir_path, dir_path_len);
            memcpy(child_path + dir_path_len, name, nlen + 1);
            cp_len = dir_path_len + nlen;
        } else {
            if (dir_path_len + 1 + nlen >= sizeof(child_path)) continue;
            memcpy(child_path, dir_path, dir_path_len);
            child_path[dir_path_len] = '/';
            memcpy(child_path + dir_path_len + 1, name, nlen + 1);
            cp_len = dir_path_len + 1 + nlen;
        }

        int fd = openat(dirfd, name, O_RDONLY | O_CLOEXEC);
        if (fd >= 0) {
            scan_single_fd(w, fd, it->file_size, child_path, cp_len);
            close(fd);
        }
    }

    if (reg_indices != reg_indices_stack) free(reg_indices);
    close(dirfd);
}

static void *worker_thread_main(void *arg) {
    ct_worker_t *w = (ct_worker_t *)arg;
    ct_work_pool_t *pool = w->pool;

    for (;;) {
        ct_task_t task;
        pthread_mutex_lock(&pool->mu);
        while (pool->q_head == pool->q_tail && !pool->done) {
            pthread_cond_wait(&pool->cv, &pool->mu);
        }
        if (pool->q_head == pool->q_tail && pool->done) {
            pthread_mutex_unlock(&pool->mu);
            break;
        }
        task = pool->queue[pool->q_head & (pool->q_cap - 1)];
        pool->q_head++;
        atomic_store_explicit(&pool->queued_count, pool->q_tail - pool->q_head,
                              memory_order_relaxed);
        pthread_mutex_unlock(&pool->mu);

        if (task.kind == CT_TASK_DIR) {
            worker_process_dir(w, &task);
            free(task.u.dir.path);
            free(task.u.dir.rel_path);
        } else {
            worker_process_file_batch(w, task.u.batch);
        }

        pthread_mutex_lock(&pool->mu);
        pool->active--;
        if (pool->active == 0 && pool->q_head == pool->q_tail) {
            pool->done = true;
            pthread_cond_broadcast(&pool->cv);
        }
        pthread_mutex_unlock(&pool->mu);
    }
    return nullptr;
}

static void worker_init(ct_worker_t *w, ct_work_pool_t *pool) {
    memset(w, 0, sizeof(*w));
    w->pool = pool;
    ct_results_init(&w->results);
    w->re_scratch = ct_regex_scratch_create(pool->cfg);
    ag_buf_init(&w->file_buf);
    ag_buf_init(&w->fixed_buf);
    ag_buf_init(&w->dir_names);
    (void)ag_buf_reserve(&w->file_buf, 65536);
}

static void worker_destroy(ct_worker_t *w) {
    ct_results_destroy(&w->results);
    ct_regex_scratch_destroy(w->re_scratch);
    ag_buf_destroy(&w->file_buf);
    ag_buf_destroy(&w->fixed_buf);
    ag_buf_destroy(&w->dir_names);
    free(w->dir_items);
#if defined(__APPLE__)
    free(w->bulk_buf);
#endif
}

static bool merge_worker_results(ct_results_t *dst, const ct_results_t *src) {
    if (src->write_error) {
        dst->write_error = true;
    }
    if (src->diff_buf.len > 0) {
        if (!ag_buf_append(&dst->diff_buf, src->diff_buf.data, src->diff_buf.len)) {
            return false;
        }
    }
    for (size_t i = 0; i < src->len; ++i) {
        const ct_finding_t *f = &src->items[i];
        if (!results_push(dst, f->path, f->path_len, f->line_num, f->col_num, f->byte_offset,
                          f->file_offset, f->typo, f->typo_len, f->correction, f->corr_len)) {
            return false;
        }
    }
    return true;
}

static int resolve_thread_count(int requested) {
    if (requested > 0) {
        return requested > 64 ? 64 : requested;
    }
#if defined(__APPLE__)
    // Pin worker count to P-core count on Apple Silicon to maximize throughput and avoid APFS lock thrash.
    int pcores = 0;
    size_t sz = sizeof(pcores);
    if (sysctlbyname("hw.perflevel0.logicalcpu", &pcores, &sz, nullptr, 0) == 0 && pcores > 0) {
        if (pcores > 8) pcores = 8;
        return pcores;
    }
#endif
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpu <= 1) return 1;
    return ncpu > 12 ? 12 : (int)ncpu;
}

bool ct_scan_paths(const ct_config_t *cfg, const ct_opts_t *opts,
                   const char *const *paths, size_t path_count,
                   ct_results_t *res) {
#if defined(__APPLE__)
    (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif
    ct_work_pool_t pool;
    memset(&pool, 0, sizeof(pool));
    pool.cfg = cfg;
    pool.opts = opts;
    pool.nthreads = resolve_thread_count(opts->threads);
    pthread_mutex_init(&pool.mu, nullptr);
    pthread_cond_init(&pool.cv, nullptr);

    ct_worker_t main_worker;
    worker_init(&main_worker, &pool);

    size_t queued_dirs = 0;
    for (size_t i = 0; i < path_count; ++i) {
        const char *p = paths[i];
        size_t plen = strlen(p);
        if (plen == 1 && p[0] == '-') {
            main_worker.file_buf.len = 0;
            if (ag_read_all_fd(STDIN_FILENO, &main_worker.file_buf)) {
                (void)ct_scan_buffer(cfg, opts, main_worker.re_scratch,
                                     "-", 1,
                                     main_worker.file_buf.data, main_worker.file_buf.len,
                                     &main_worker.results, nullptr);
            }
            continue;
        }

        struct stat st;
        if (stat(p, &st) != 0) {
            fprintf(stderr, "ctypos: cannot access '%s': %s\n", p, strerror(errno));
            continue;
        }

        if (S_ISDIR(st.st_mode)) {
            if (pool_push_dir(&pool, p, plen, "", 0, nullptr)) {
                queued_dirs++;
            }
        } else if (S_ISREG(st.st_mode)) {
            int fd = open(p, O_RDONLY | O_CLOEXEC);
            if (fd >= 0) {
                scan_single_fd(&main_worker, fd, (int64_t)st.st_size, p, plen);
                close(fd);
            }
        }
    }

    if (queued_dirs > 0) {
        int nthreads = pool.nthreads;
        if (nthreads <= 1) {
            (void)worker_thread_main(&main_worker);
        } else {
            int bg_count = nthreads - 1;
            size_t alloc_sz = ((size_t)bg_count * sizeof(ct_worker_t) + AG_CACHE_LINE - 1) &
                              ~((size_t)AG_CACHE_LINE - 1);
            ct_worker_t *workers = (ct_worker_t *)aligned_alloc(AG_CACHE_LINE, alloc_sz);
            pthread_t *tids = (pthread_t *)calloc((size_t)bg_count, sizeof(pthread_t));
            if (workers == nullptr || tids == nullptr) {
                free(workers);
                free(tids);
                (void)worker_thread_main(&main_worker);
            } else {
                memset(workers, 0, alloc_sz);
                pthread_attr_t attr;
                pthread_attr_init(&attr);
#if defined(__APPLE__)
                (void)pthread_attr_set_qos_class_np(&attr, QOS_CLASS_USER_INITIATED, 0);
#endif
                int started = 0;
                for (int t = 0; t < bg_count; ++t) {
                    worker_init(&workers[t], &pool);
                    if (pthread_create(&tids[t], &attr, worker_thread_main, &workers[t]) == 0) {
                        started++;
                    } else {
                        worker_destroy(&workers[t]);
                        break;
                    }
                }
                pthread_attr_destroy(&attr);
                // Main thread participates as worker 0 immediately!
                (void)worker_thread_main(&main_worker);
                for (int t = 0; t < started; ++t) {
                    pthread_join(tids[t], nullptr);
                    (void)merge_worker_results(&main_worker.results, &workers[t].results);
                    worker_destroy(&workers[t]);
                }
                free(workers);
                free(tids);
            }
        }
    }

    (void)merge_worker_results(res, &main_worker.results);
    worker_destroy(&main_worker);

    // Free pool resources after all workers joined
    for (size_t i = pool.q_head; i < pool.q_tail; ++i) {
        ct_task_t *tk = &pool.queue[i & (pool.q_cap - 1)];
        if (tk->kind == CT_TASK_DIR) {
            free(tk->u.dir.path);
            free(tk->u.dir.rel_path);
        } else if (tk->u.batch != nullptr) {
            file_batch_release(tk->u.batch);
        }
    }
    free(pool.queue);
    ct_ignore_node_t *ig = pool.ignore_alloc_head;
    while (ig != nullptr) {
        ct_ignore_node_t *next = ig->alloc_next;
        ct_glob_list_destroy(&ig->list);
        free(ig->prefix);
        free(ig);
        ig = next;
    }
    pthread_cond_destroy(&pool.cv);
    pthread_mutex_destroy(&pool.mu);

    // Deterministic output order (O(K log K) on findings count K)
    ct_results_sort(res);
    return true;
}

// ============================================================================
// Output formatting (long / brief / json / diff)
// ============================================================================

bool ct_format_results(const ct_results_t *res, const ct_opts_t *opts, ag_buf_t *out) {
    if (opts->diff_mode) {
        if (res->diff_buf.len > 0) {
            return ag_buf_append(out, res->diff_buf.data, res->diff_buf.len);
        }
        return true;
    }
    if (opts->format == CT_FMT_SILENT) {
        return true;
    }

    bool use_color = opts->use_color || (opts->color == CT_COLOR_ALWAYS);
    if (opts->color == CT_COLOR_NEVER) {
        use_color = false;
    }

    for (size_t i = 0; i < res->len; ++i) {
        const ct_finding_t *f = &res->items[i];
        switch (opts->format) {
            case CT_FMT_LONG:
                if (use_color) {
                    if (!ag_buf_append_str(out, "\x1b[1;31merror\x1b[0m: `\x1b[31m") ||
                        !ag_buf_append(out, f->typo, f->typo_len) ||
                        !ag_buf_append_str(out, "\x1b[0m` should be `\x1b[32m") ||
                        !ag_buf_append(out, f->correction, f->corr_len) ||
                        !ag_buf_append_str(out, "\x1b[0m`\n  --> \x1b[1;36m") ||
                        !ag_buf_append(out, f->path, f->path_len) ||
                        !ag_buf_append_ch(out, ':') ||
                        !ag_buf_append_u64(out, f->line_num) ||
                        !ag_buf_append_ch(out, ':') ||
                        !ag_buf_append_u64(out, f->col_num) ||
                        !ag_buf_append_str(out, "\x1b[0m\n")) {
                        return false;
                    }
                } else {
                    if (!ag_buf_append_str(out, "error: `") ||
                        !ag_buf_append(out, f->typo, f->typo_len) ||
                        !ag_buf_append_str(out, "` should be `") ||
                        !ag_buf_append(out, f->correction, f->corr_len) ||
                        !ag_buf_append_str(out, "`\n  --> ") ||
                        !ag_buf_append(out, f->path, f->path_len) ||
                        !ag_buf_append_ch(out, ':') ||
                        !ag_buf_append_u64(out, f->line_num) ||
                        !ag_buf_append_ch(out, ':') ||
                        !ag_buf_append_u64(out, f->col_num) ||
                        !ag_buf_append_ch(out, '\n')) {
                        return false;
                    }
                }
                break;

            case CT_FMT_BRIEF:
                if (use_color) {
                    if (!ag_buf_append_str(out, "\x1b[1;36m") ||
                        !ag_buf_append(out, f->path, f->path_len) ||
                        !ag_buf_append_ch(out, ':') ||
                        !ag_buf_append_u64(out, f->line_num) ||
                        !ag_buf_append_ch(out, ':') ||
                        !ag_buf_append_u64(out, f->col_num) ||
                        !ag_buf_append_str(out, "\x1b[0m: \x1b[1;31merror\x1b[0m: `\x1b[31m") ||
                        !ag_buf_append(out, f->typo, f->typo_len) ||
                        !ag_buf_append_str(out, "\x1b[0m` should be `\x1b[32m") ||
                        !ag_buf_append(out, f->correction, f->corr_len) ||
                        !ag_buf_append_str(out, "\x1b[0m`\n")) {
                        return false;
                    }
                } else {
                    if (!ag_buf_append(out, f->path, f->path_len) ||
                        !ag_buf_append_ch(out, ':') ||
                        !ag_buf_append_u64(out, f->line_num) ||
                        !ag_buf_append_ch(out, ':') ||
                        !ag_buf_append_u64(out, f->col_num) ||
                        !ag_buf_append_str(out, ": error: `") ||
                        !ag_buf_append(out, f->typo, f->typo_len) ||
                        !ag_buf_append_str(out, "` should be `") ||
                        !ag_buf_append(out, f->correction, f->corr_len) ||
                        !ag_buf_append_str(out, "`\n")) {
                        return false;
                    }
                }
                break;

            case CT_FMT_JSON:
                if (!ag_buf_append_str(out, "{\"type\":\"typo\",\"path\":") ||
                    !ag_buf_append_json_str(out, f->path, f->path_len) ||
                    !ag_buf_append_str(out, ",\"line_num\":") ||
                    !ag_buf_append_u64(out, f->line_num) ||
                    !ag_buf_append_str(out, ",\"byte_offset\":") ||
                    !ag_buf_append_u64(out, f->byte_offset) ||
                    !ag_buf_append_str(out, ",\"typo\":") ||
                    !ag_buf_append_json_str(out, f->typo, f->typo_len) ||
                    !ag_buf_append_str(out, ",\"corrections\":[") ||
                    !ag_buf_append_json_str(out, f->correction, f->corr_len) ||
                    !ag_buf_append_str(out, "]}\n")) {
                    return false;
                }
                break;

            case CT_FMT_SILENT:
                break;
        }
    }
    return true;
}
