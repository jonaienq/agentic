#pragma once

#include "common.h"

#include <stddef.h>
#include <stdint.h>

constexpr size_t CT_MAX_WORD_LEN = 63;
constexpr size_t CT_MAX_LINE_LEN = 2000;
constexpr size_t CT_MAX_FILE_SIZE = 16U * 1024U * 1024U;
constexpr size_t CT_BINARY_CHECK_BYTES = 8192;
constexpr size_t CT_BLOOM_WORDS = 512; // 512 * 64 = 32768 bits = 4 KiB (L1d-resident)
constexpr size_t CT_BLOOM_WORD_MASK = CT_BLOOM_WORDS - 1U;

typedef enum {
    CT_FMT_LONG = 0,
    CT_FMT_BRIEF = 1,
    CT_FMT_JSON = 2,
    CT_FMT_SILENT = 3,
    CT_FMT_SARIF = 4,
} ct_format_t;

typedef enum {
    CT_COLOR_AUTO = 0,
    CT_COLOR_ALWAYS = 1,
    CT_COLOR_NEVER = 2,
} ct_color_t;

typedef struct {
    const char *typo;
    const char *correction;
} ct_builtin_entry_t;

// 32-byte slot: 4 slots per 128-byte Apple Silicon cache line.
typedef struct {
    uint64_t hash;        // 0 = empty slot; non-zero = active
    const char *key;      // NUL-terminated lowercase key
    const char *val;      // NUL-terminated correction, or nullptr if explicitly ignored
    uint16_t key_len;
    uint16_t val_len;
    uint32_t flags;       // bit 0: exact_val (mixed-case correction in config)
} ct_dict_slot_t;

constexpr uint32_t CT_SLOT_EXACT_VAL = 1U << 0;

typedef struct {
    alignas(AG_CACHE_LINE) uint64_t bloom[CT_BLOOM_WORDS];
    uint8_t *ctrl;        // cap + 16 mirrored SwissTable control bytes (0x80=empty, 0..127=H2)
    ct_dict_slot_t *slots;
    size_t cap;           // power of 2 (>= 16)
    size_t mask;          // cap - 1
    size_t count;
} ct_htab_t;

typedef struct {
    ct_htab_t words;
    ct_htab_t identifiers;
    ag_arena_t arena;     // owns config-defined keys/vals
    bool has_ident_rules;
} ct_dict_t;

typedef struct {
    char *pat;
    size_t len;
    bool negated;
    bool dir_only;
    bool anchored;
    bool has_slash;
    bool tree_glob;       // trailing /** stripped
} ct_glob_rule_t;

typedef struct {
    ct_glob_rule_t *rules;
    size_t len;
    size_t cap;
} ct_glob_list_t;

// Compiled ignore regex (PCRE2 JIT via lazy dlopen, or POSIX regex fallback)
typedef struct ct_regex_s ct_regex_t;
typedef struct ct_regex_scratch_s ct_regex_scratch_t;

typedef struct {
    size_t start;
    size_t end;
} ct_span_t;

typedef struct {
    ct_dict_t dict;
    ct_glob_list_t excludes;
    ct_regex_t **ignore_re;
    size_t ignore_re_len;
    size_t ignore_re_cap;
    ct_regex_t **ignore_ident_re;
    size_t ignore_ident_re_len;
    size_t ignore_ident_re_cap;
    ct_regex_t **ignore_word_re;
    size_t ignore_word_re_len;
    size_t ignore_word_re_cap;
    bool ignore_hidden_set;
    bool ignore_hidden;
    bool ignore_vcs_set;
    bool ignore_vcs;
    bool pcre2_active;
} ct_config_t;

typedef struct {
    ct_format_t format;
    ct_color_t color;
    bool use_color;       // resolved color state for formatting
    bool write_changes;
    bool diff_mode;
    bool isolated;
    bool hidden;
    bool no_ignore;
    bool sort_output;
    int threads;          // 0 = auto
    const char *config_path;
    const char *stdin_filename;
} ct_opts_t;

typedef struct {
    char *path;           // owned by findings arena
    size_t path_len;
    uint32_t line_num;    // 1-based
    uint32_t col_num;     // 1-based byte column within line
    uint32_t byte_offset; // 0-based byte offset within line
    size_t file_offset;   // 0-based byte offset in file
    uint16_t typo_len;
    uint16_t corr_len;
    char *typo;           // original token slice (NUL-terminated)
    char *correction;     // case-preserved correction (NUL-terminated)
} ct_finding_t;

typedef struct {
    ct_finding_t *items;
    size_t len;
    size_t cap;
    ag_arena_t arena;
    ag_buf_t diff_buf;    // accumulated unified diff when --diff is active
    bool write_error;
} ct_results_t;

typedef struct {
    const char *data;
    size_t len;
} ct_dict_chunk_t;

// --- dict.c ---
// Packed NUL-separated chunks: "typo1\0corr1\0typo2\0corr2\0..."
const ct_dict_chunk_t *ct_builtin_dict_chunks(size_t *out_chunk_count, size_t *out_entry_count);
bool ct_dict_init(ct_dict_t *d);
void ct_dict_destroy(ct_dict_t *d);
bool ct_dict_set_word(ct_dict_t *d, const char *key, size_t klen,
                      const char *val, size_t vlen);
bool ct_dict_set_identifier(ct_dict_t *d, const char *key, size_t klen,
                            const char *val, size_t vlen);

// 1-load register-blocked 3-bit Bloom filter (~0.5% FP rate on ~2059 entries)
static inline uint64_t ct_bloom_mask(uint64_t h) {
    return (1ULL << (h & 63U)) | (1ULL << ((h >> 6) & 63U)) | (1ULL << ((h >> 12) & 63U));
}

static inline bool ct_bloom_maybe_contains(const uint64_t bloom[CT_BLOOM_WORDS], uint64_t h) {
    uint64_t w = bloom[(h >> 18) & CT_BLOOM_WORD_MASK];
    uint64_t m = ct_bloom_mask(h);
    return (w & m) == m;
}

static inline uint64_t ct_hash_mix(uint64_t a, uint64_t b) {
#if defined(__SIZEOF_INT128__)
    __uint128_t r = (__uint128_t)a * (__uint128_t)b;
    uint64_t h = (uint64_t)r ^ (uint64_t)(r >> 64);
    return h == 0 ? 1ULL : h;
#else
    uint64_t h = a ^ b;
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    h *= 0xc4ceb9fe1a85ec53ULL;
    h ^= h >> 33;
    return h == 0 ? 1ULL : h;
#endif
}

// Fast word-at-a-time hash for already-lowercase ASCII bytes (zero copy). Returns non-zero 64-bit hash.
static inline uint64_t ct_hash_lower(const char *src, size_t len) {
    const unsigned char *p = (const unsigned char *)src;
    if (AG_LIKELY(len <= 8)) {
        uint64_t w = 0;
        if (AG_LIKELY(len >= 4)) {
            uint32_t lo = 0, hi = 0;
            memcpy(&lo, p, 4);
            memcpy(&hi, p + len - 4, 4);
            w = (uint64_t)lo | ((uint64_t)hi << 32);
        } else if (len == 3) {
            w = (uint64_t)p[0] | ((uint64_t)p[1] << 8) | ((uint64_t)p[2] << 16);
        } else {
            for (size_t i = 0; i < len; ++i) {
                w |= (uint64_t)p[i] << (i * 8);
            }
        }
        return ct_hash_mix(w ^ (0x9e3779b97f4a7c15ULL + (uint64_t)len), 0xa0761d6478bd642fULL);
    }
    if (AG_LIKELY(len <= 16)) {
        uint64_t w0 = 0, w1 = 0;
        memcpy(&w0, p, 8);
        memcpy(&w1, p + len - 8, 8);
        return ct_hash_mix(w0 ^ 0x9e3779b97f4a7c15ULL, w1 ^ (0xe7037ed1a0b428dbULL + (uint64_t)len));
    }
    uint64_t h = 0x9e3779b97f4a7c15ULL ^ (uint64_t)len;
    size_t i = 0;
    for (; i + 8 <= len; i += 8) {
        uint64_t w = 0;
        memcpy(&w, p + i, 8);
        h = ct_hash_mix(h ^ w, 0xa0761d6478bd642fULL);
    }
    if (i < len) {
        uint64_t w = 0;
        memcpy(&w, p + len - 8, 8);
        h = ct_hash_mix(h ^ w, 0xe7037ed1a0b428dbULL);
    }
    return h;
}

// Fast case-insensitive hash + lowercase copy into dst (must fit len bytes).
// Returns non-zero 64-bit hash guaranteed equal to ct_hash_lower(dst, len).
static inline uint64_t ct_lower_and_hash(const char *src, size_t len, char *dst) {
    for (size_t i = 0; i < len; ++i) {
        unsigned char c = (unsigned char)src[i];
        if (c >= 'A' && c <= 'Z') {
            c = (unsigned char)(c | 0x20U);
        }
        dst[i] = (char)c;
    }
    return ct_hash_lower(dst, len);
}

const ct_dict_slot_t *ct_htab_find_probe(const ct_htab_t *t, const char *lower,
                                         size_t len, uint64_t hash);
const ct_dict_slot_t *ct_htab_find(const ct_htab_t *t, const char *lower,
                                   size_t len, uint64_t hash);

static inline const ct_dict_slot_t *ct_htab_find_fast(const ct_htab_t *t, const char *lower,
                                                      size_t len, uint64_t hash) {
    if (AG_LIKELY(!ct_bloom_maybe_contains(t->bloom, hash))) {
        return nullptr;
    }
    return ct_htab_find_probe(t, lower, len, hash);
}

// Case-preserving correction formatter: writes NUL-terminated result into out[out_cap].
size_t ct_apply_case(const char *orig, size_t orig_len,
                     const char *corr, size_t corr_len,
                     bool exact_val, char *out, size_t out_cap);

// --- config.c ---
bool ct_config_init(ct_config_t *cfg);
void ct_config_destroy(ct_config_t *cfg);
bool ct_config_parse_buf(ct_config_t *cfg, const char *data, size_t len,
                         char *err_buf, size_t err_cap);
bool ct_config_load_file(ct_config_t *cfg, const char *path,
                         char *err_buf, size_t err_cap);
bool ct_config_discover_and_load(ct_config_t *cfg, const char *start_dir,
                                 char *err_buf, size_t err_cap);
bool ct_glob_list_add(ct_glob_list_t *list, const char *pat, size_t len,
                      bool allow_negation);
void ct_glob_list_destroy(ct_glob_list_t *list);
bool ct_glob_list_parse_gitignore(ct_glob_list_t *list, const char *data, size_t len);
bool ct_glob_rule_match(const ct_glob_rule_t *r, const char *rel_path, size_t rel_len,
                        const char *base, size_t base_len, bool is_dir);
bool ct_glob_list_is_excluded(const ct_glob_list_t *list, const char *rel_path, size_t rel_len,
                              const char *base, size_t base_len, bool is_dir);
bool ct_config_add_exclude(ct_config_t *cfg, const char *pat, size_t len);

// Regex execution helpers
ct_regex_scratch_t *ct_regex_scratch_create(const ct_config_t *cfg);
void ct_regex_scratch_destroy(ct_regex_scratch_t *s);
bool ct_regex_matches_token(ct_regex_t *re, ct_regex_scratch_t *s,
                            const char *tok, size_t len);
size_t ct_regex_find_spans(ct_regex_t *re, ct_regex_scratch_t *s,
                           const char *buf, size_t len,
                           ct_span_t **spans, size_t *spans_len, size_t *spans_cap);

// --- scan.c ---
void ct_results_init(ct_results_t *res);
void ct_results_destroy(ct_results_t *res);
void ct_results_sort(ct_results_t *res);

bool ct_is_binary(const char *buf, size_t len);

// Scan an in-memory buffer for typos, appending to res (and optionally generating fixed/diff output).
bool ct_scan_buffer(const ct_config_t *cfg, const ct_opts_t *opts,
                    ct_regex_scratch_t *re_scratch,
                    const char *path, size_t path_len,
                    const char *buf, size_t len,
                    ct_results_t *res,
                    ag_buf_t *out_fixed);

// Scan one or more filesystem paths (files, directories, or "-" for stdin) in parallel.
bool ct_scan_paths(const ct_config_t *cfg, const ct_opts_t *opts,
                   const char *const *paths, size_t path_count,
                   ct_results_t *res);

// Format findings into out buffer according to opts->format / opts->diff_mode.
bool ct_format_results(const ct_results_t *res, const ct_opts_t *opts, ag_buf_t *out);
