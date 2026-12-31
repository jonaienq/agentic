#include "cli.h"

#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <stdio.h>
#include <unistd.h>

// ---------------------------------------------------------------------------
// Growable byte buffer (declared in common.h)
// ---------------------------------------------------------------------------

bool cdu_buf_reserve(cdu_buf_t *b, size_t extra) {
    if (b == nullptr) {
        return false;
    }
    size_t need = 0;
    if (ckd_add(&need, b->len, extra)) {
        return false;
    }
    size_t need_nul = 0;
    if (ckd_add(&need_nul, need, (size_t)1)) {
        return false;
    }
    if (b->cap >= need_nul) {
        return true;
    }
    size_t new_cap = b->cap > 0 ? b->cap : 64;
    while (new_cap < need_nul) {
        size_t doubled = 0;
        if (ckd_mul(&doubled, new_cap, (size_t)2)) {
            new_cap = need_nul;
            break;
        }
        new_cap = doubled;
    }
    char *p = realloc(b->data, new_cap);
    if (p == nullptr) {
        return false;
    }
    b->data = p;
    b->cap = new_cap;
    return true;
}

bool cdu_buf_append(cdu_buf_t *b, const char *s, size_t n) {
    if (!cdu_buf_reserve(b, n)) {
        return false;
    }
    if (n > 0) {
        memcpy(b->data + b->len, s, n);
        b->len += n;
    }
    b->data[b->len] = '\0';
    return true;
}

bool cdu_buf_append_ch(cdu_buf_t *b, char c) {
    if (!cdu_buf_reserve(b, 1)) {
        return false;
    }
    b->data[b->len++] = c;
    b->data[b->len] = '\0';
    return true;
}

bool cdu_buf_append_str(cdu_buf_t *b, const char *s) {
    if (s == nullptr) {
        return true;
    }
    return cdu_buf_append(b, s, strlen(s));
}

bool cdu_buf_append_u64(cdu_buf_t *b, uint64_t v) {
    char tmp[32];
    size_t pos = sizeof(tmp);
    do {
        tmp[--pos] = (char)('0' + (v % 10ULL));
        v /= 10ULL;
    } while (v != 0);
    return cdu_buf_append(b, tmp + pos, sizeof(tmp) - pos);
}

bool cdu_buf_append_i64(cdu_buf_t *b, int64_t v) {
    if (v < 0) {
        if (!cdu_buf_append_ch(b, '-')) {
            return false;
        }
        uint64_t mag = (uint64_t)(-(v + 1)) + 1ULL;
        return cdu_buf_append_u64(b, mag);
    }
    return cdu_buf_append_u64(b, (uint64_t)v);
}

// ---------------------------------------------------------------------------
// Iterative ReDoS-safe glob matcher (*, ?, [abc], [!a-z], [^a-z])
// ---------------------------------------------------------------------------

bool cdu_glob_match(const char *pat, size_t plen, const char *str, size_t slen) {
    size_t pi = 0;
    size_t si = 0;
    size_t star_p = SIZE_MAX;
    size_t star_s = 0;

    while (si < slen) {
        if (pi < plen && pat[pi] == '*') {
            star_p = pi++;
            star_s = si;
            continue;
        }
        if (pi < plen && pat[pi] == '?') {
            pi++;
            si++;
            continue;
        }
        if (pi < plen && pat[pi] == '[') {
            size_t j = pi + 1;
            bool neg = false;
            if (j < plen && (pat[j] == '!' || pat[j] == '^')) {
                neg = true;
                j++;
            }
            size_t class_start = j;
            if (j < plen && pat[j] == ']') {
                j++;
            }
            while (j < plen && pat[j] != ']') {
                j++;
            }
            if (j < plen) {
                unsigned char ch = (unsigned char)str[si];
                bool matched = false;
                for (size_t k = class_start; k < j;) {
                    unsigned char c1 = (unsigned char)pat[k];
                    if (k + 2 < j && pat[k + 1] == '-') {
                        unsigned char c2 = (unsigned char)pat[k + 2];
                        if (c1 <= ch && ch <= c2) {
                            matched = true;
                        }
                        k += 3;
                    } else {
                        if (ch == c1) {
                            matched = true;
                        }
                        k += 1;
                    }
                }
                if (neg) {
                    matched = !matched;
                }
                if (matched) {
                    pi = j + 1;
                    si++;
                    continue;
                }
            } else if (str[si] == '[') {
                // Unclosed '[': match literally.
                pi++;
                si++;
                continue;
            }
        } else if (pi < plen && pat[pi] == str[si]) {
            pi++;
            si++;
            continue;
        }

        if (star_p != SIZE_MAX) {
            pi = star_p + 1;
            si = ++star_s;
            continue;
        }
        return false;
    }

    while (pi < plen && pat[pi] == '*') {
        pi++;
    }
    return pi == plen;
}

// ---------------------------------------------------------------------------
// Size & GNU block-size parsing
// ---------------------------------------------------------------------------

static bool is_ascii_space(unsigned char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}

static unsigned char ascii_lower(unsigned char c) {
    if (c >= 'A' && c <= 'Z') {
        return (unsigned char)(c + ('a' - 'A'));
    }
    return c;
}

static char ascii_upper(unsigned char c) {
    if (c >= 'a' && c <= 'z') {
        return (char)(c - ('a' - 'A'));
    }
    return (char)c;
}

static bool parse_unit_suffix(const char *p, const char *end, bool default_si, uint64_t *out_mult,
                              bool *out_is_si, char *out_unit_letter) {
    size_t n = (size_t)(end - p);
    if (n == 0 || (n == 1 && ascii_lower((unsigned char)p[0]) == 'b')) {
        *out_mult = 1;
        if (out_is_si != nullptr) {
            *out_is_si = false;
        }
        if (out_unit_letter != nullptr) {
            *out_unit_letter = '\0';
        }
        return true;
    }

    unsigned char lead = ascii_lower((unsigned char)p[0]);
    unsigned int exp = 0;
    switch (lead) {
    case 'k':
        exp = 1;
        break;
    case 'm':
        exp = 2;
        break;
    case 'g':
        exp = 3;
        break;
    case 't':
        exp = 4;
        break;
    case 'p':
        exp = 5;
        break;
    case 'e':
        exp = 6;
        break;
    default:
        return false;
    }

    uint64_t base = 0;
    bool is_si = false;
    if (n == 1) {
        is_si = default_si;
        base = default_si ? 1000ULL : 1024ULL;
    } else if (n == 2 && ascii_lower((unsigned char)p[1]) == 'b') {
        is_si = true;
        base = 1000ULL;
    } else if (n == 3 && ascii_lower((unsigned char)p[1]) == 'i' &&
               ascii_lower((unsigned char)p[2]) == 'b') {
        is_si = false;
        base = 1024ULL;
    } else {
        return false;
    }

    uint64_t mult = 1;
    for (unsigned int k = 0; k < exp; ++k) {
        if (ckd_mul(&mult, mult, base)) {
            return false;
        }
    }

    *out_mult = mult;
    if (out_is_si != nullptr) {
        *out_is_si = is_si;
    }
    if (out_unit_letter != nullptr) {
        *out_unit_letter = ascii_upper(lead);
    }
    return true;
}

static bool parse_size_internal(const char *s, bool allow_negative, bool default_si,
                                int64_t *out_bytes) {
    if (s == nullptr || out_bytes == nullptr) {
        return false;
    }
    const char *p = s;
    const char *end = s + strlen(s);
    while (p < end && is_ascii_space((unsigned char)*p)) {
        p++;
    }
    while (end > p && is_ascii_space((unsigned char)end[-1])) {
        end--;
    }
    if (p == end) {
        return false;
    }

    bool neg = false;
    if (*p == '-' || *p == '+') {
        if (!allow_negative) {
            return false;
        }
        neg = (*p == '-');
        p++;
        if (p == end || (!(*p >= '0' && *p <= '9') && *p != '.')) {
            return false;
        }
    }

    uint64_t whole = 0;
    bool saw_digit = false;
    while (p < end && *p >= '0' && *p <= '9') {
        saw_digit = true;
        uint64_t d = (uint64_t)(*p - '0');
        if (ckd_mul(&whole, whole, 10ULL) || ckd_add(&whole, whole, d)) {
            return false;
        }
        p++;
    }

    uint64_t frac = 0;
    uint64_t frac_scale = 1;
    if (p < end && *p == '.') {
        p++;
        while (p < end && *p >= '0' && *p <= '9') {
            saw_digit = true;
            if (frac_scale < 1000000ULL) {
                frac = frac * 10ULL + (uint64_t)(*p - '0');
                frac_scale *= 10ULL;
            }
            p++;
        }
    }

    if (!saw_digit) {
        return false;
    }

    while (p < end && *p == ' ') {
        p++;
    }

    uint64_t mult = 1;
    if (!parse_unit_suffix(p, end, default_si, &mult, nullptr, nullptr)) {
        return false;
    }

    uint64_t base_val = 0;
    if (ckd_mul(&base_val, whole, mult)) {
        return false;
    }

    uint64_t frac_hi = 0;
    uint64_t frac_lo = 0;
    if (ckd_mul(&frac_hi, frac, mult / frac_scale) ||
        ckd_mul(&frac_lo, frac, mult % frac_scale)) {
        return false;
    }
    uint64_t frac_val = 0;
    if (ckd_add(&frac_val, frac_hi, frac_lo / frac_scale)) {
        return false;
    }

    uint64_t total = 0;
    if (ckd_add(&total, base_val, frac_val)) {
        return false;
    }

    if (total > (uint64_t)INT64_MAX) {
        return false;
    }

    if (neg) {
        // GNU du / bdu reject -0 (including -0K etc.) for --threshold.
        if (total == 0) {
            return false;
        }
        *out_bytes = -(int64_t)total;
    } else {
        *out_bytes = (int64_t)total;
    }
    return true;
}

bool cdu_parse_size(const char *s, bool allow_negative, int64_t *out_bytes) {
    return parse_size_internal(s, allow_negative, false, out_bytes);
}

bool cdu_parse_block_size(const char *s, uint64_t *out_block_size, bool *out_si_suffix,
                          char *out_suffix_char) {
    if (s == nullptr || out_block_size == nullptr) {
        return false;
    }
    const char *p = s;
    const char *end = s + strlen(s);
    while (p < end && is_ascii_space((unsigned char)*p)) {
        p++;
    }
    while (end > p && is_ascii_space((unsigned char)end[-1])) {
        end--;
    }
    if (p == end) {
        return false;
    }

    uint64_t count = 0;
    bool saw_digit = false;
    while (p < end && *p >= '0' && *p <= '9') {
        saw_digit = true;
        uint64_t d = (uint64_t)(*p - '0');
        if (ckd_mul(&count, count, 10ULL) || ckd_add(&count, count, d)) {
            return false;
        }
        p++;
    }

    uint64_t mult = 1;
    bool is_si = false;
    char unit_ch = '\0';
    if (!parse_unit_suffix(p, end, false, &mult, &is_si, &unit_ch)) {
        return false;
    }

    uint64_t scalar = saw_digit ? count : 1ULL;
    if (scalar == 0) {
        return false;
    }

    uint64_t block_size = 0;
    if (ckd_mul(&block_size, scalar, mult)) {
        return false;
    }

    *out_block_size = block_size;
    if (out_si_suffix != nullptr) {
        *out_si_suffix = is_si;
    }
    if (out_suffix_char != nullptr) {
        // Match bdu -B: scale sizes as pure integers (no trailing unit suffix)
        (void)unit_ch;
        *out_suffix_char = '\0';
    }
    return true;
}

// ---------------------------------------------------------------------------
// CLI helpers
// ---------------------------------------------------------------------------

static bool push_str_vec(char ***vec, size_t *count, size_t *cap, const char *s) {
    if (*count == *cap) {
        size_t new_cap = *cap > 0 ? *cap * 2 : 8;
        size_t bytes = 0;
        if (ckd_mul(&bytes, new_cap, sizeof(char *))) {
            return false;
        }
        char **p = realloc(*vec, bytes);
        if (p == nullptr) {
            return false;
        }
        *vec = p;
        *cap = new_cap;
    }
    size_t len = strlen(s);
    char *dup = malloc(len + 1);
    if (dup == nullptr) {
        return false;
    }
    memcpy(dup, s, len + 1);
    (*vec)[(*count)++] = dup;
    return true;
}

static bool replace_str(char **dst, const char *s) {
    size_t len = strlen(s);
    char *dup = malloc(len + 1);
    if (dup == nullptr) {
        return false;
    }
    memcpy(dup, s, len + 1);
    free(*dst);
    *dst = dup;
    return true;
}

static bool parse_u32_strict(const char *s, uint32_t *out) {
    if (s == nullptr || *s == '\0') {
        return false;
    }
    uint64_t v = 0;
    for (const char *p = s; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') {
            return false;
        }
        uint64_t d = (uint64_t)(*p - '0');
        if (ckd_mul(&v, v, 10ULL) || ckd_add(&v, v, d) || v > UINT32_MAX) {
            return false;
        }
    }
    *out = (uint32_t)v;
    return true;
}

static bool parse_i32_nonneg(const char *s, int32_t *out) {
    uint32_t v = 0;
    if (!parse_u32_strict(s, &v) || v > (uint32_t)INT32_MAX) {
        return false;
    }
    *out = (int32_t)v;
    return true;
}

static bool parse_sort_key(const char *s, cdu_sort_key_t *out) {
    if (strcmp(s, "size") == 0) {
        *out = CDU_SORT_SIZE;
        return true;
    }
    if (strcmp(s, "name") == 0) {
        *out = CDU_SORT_NAME;
        return true;
    }
    if (strcmp(s, "count") == 0) {
        *out = CDU_SORT_COUNT;
        return true;
    }
    return false;
}

static bool is_value_short_opt(char c) {
    return c == 'd' || c == 'j' || c == 'E' || c == 'o' || c == 'f' || c == 'B' || c == 't';
}

// ---------------------------------------------------------------------------
// Public CLI API
// ---------------------------------------------------------------------------

void cdu_config_destroy(cdu_config_t *cfg) {
    if (cfg == nullptr) {
        return;
    }
    for (size_t i = 0; i < cfg->path_count; ++i) {
        free(cfg->paths[i]);
    }
    free(cfg->paths);
    for (size_t i = 0; i < cfg->exclude_count; ++i) {
        free(cfg->excludes[i]);
    }
    free(cfg->excludes);
    free(cfg->export_file);
    free(cfg->import_file);
    *cfg = (cdu_config_t){0};
}

void cdu_cli_print_version(void) {
    printf("cdu %s\n", CDU_VERSION);
}

void cdu_cli_print_help(void) {
    printf("cdu %s — ultra-fast C23 disk usage analyzer\n"
           "\n"
           "Usage: cdu [OPTIONS] [PATH...]\n"
           "\n"
           "Options:\n"
           "      --top N               Show top N entries (default 20; 0 shows none)\n"
           "      --json                Emit compact structured JSON summary\n"
           "      --by-ext              Breakdown by file extension\n"
           "      --flat                Single ranked list of directories and files\n"
           "      --tree                Indented tree with Unicode bars\n"
           "  -d, --max-depth N         Limit output depth to N levels\n"
           "      --min-bytes SIZE      Only show entries >= SIZE (e.g. 10M, 1.5G)\n"
           "  -a, --apparent            Use apparent file sizes instead of disk blocks\n"
           "      --si                  Format sizes using base-1000 SI units\n"
           "  -s, --summarize           Print one total line per path (du format)\n"
           "  -c, --total               Add a grand total line (du format)\n"
           "  -H, --dereference-args    Follow symlinks listed on command line only\n"
           "  -L, --dereference         Follow symlinks everywhere (cycle-safe)\n"
           "  -P, --no-dereference      Do not follow any symlinks (default)\n"
           "  -S, --separate-dirs       Do not include size of subdirectories (du format)\n"
           "      --inodes              List inode usage counts instead of block sizes\n"
           "      --time                Show newest modification time (YYYY-MM-DD HH:MM)\n"
           "  -l, --count-links         Count every hard-linked name instead of once per inode\n"
           "  -b                        Apparent bytes with block size 1 (like du -b)\n"
           "  -k                        Print 1 KiB blocks (du default)\n"
           "  -m                        Print 1 MiB blocks\n"
           "  -B, --block-size SIZE     Scale sizes by SIZE before printing (GNU du -B)\n"
           "  -h, --human-readable      Human-readable sizes (implies non-TUI view)\n"
           "  -t, --threshold SIZE      Only print entries >= SIZE (or <= |SIZE| if negative)\n"
           "      --sort KEY            Order ranked rows by size, name, or count\n"
           "      --paths-only          Print matching paths only (largest first)\n"
           "  -0, --print0              NUL-delimited paths (implies --paths-only)\n"
           "  -j, --threads N           Worker threads for parallel scan (0 = auto)\n"
           "  -E, --exclude GLOB        Exclude entries matching GLOB (repeatable)\n"
           "      --exclude-caches      Exclude directories containing CACHEDIR.TAG\n"
           "      --exclude-kernfs      Skip virtual kernel filesystems (/proc, /sys, /dev)\n"
           "      --exclude-firmlinks   Skip macOS APFS firmlinks independently of -x\n"
           "      --shared-blocks       Deduplicate shared APFS clone / reflink physical blocks\n"
           "  -x, --one-file-system     Do not cross filesystem boundaries\n"
           "  -o, --export-json FILE    Export ncdu JSON v1 ('-' for stdout)\n"
           "  -f, --import-file FILE    Import ncdu JSON v1 ('-' for stdin)\n"
           "  -r, --read-only           Disable delete in interactive TUI\n"
           "      --no-tui              Force non-interactive output even on a TTY\n"
           "  -V, --version             Print version and exit\n"
           "      --help                Print this help message and exit\n",
           CDU_VERSION);
}

int cdu_cli_parse(int argc, char **argv, cdu_config_t *cfg) {
    if (cfg == nullptr) {
        return 2;
    }
    *cfg = (cdu_config_t){0};
    cfg->max_depth = -1;
    cfg->block_size = 1024;
    cfg->top_n = 20;

    size_t path_cap = 0;
    size_t exclude_cap = 0;
    bool after_dd = false;
    bool has_sort = false;
    bool saw_b = false;
    bool saw_k = false;
    bool saw_m = false;
    bool saw_B = false;

    const char *min_bytes_arg = nullptr;
    const char *threshold_arg = nullptr;

    for (int i = 1; i < argc; ++i) {
        const char *arg = argv[i];
        if (after_dd) {
            if (!push_str_vec(&cfg->paths, &cfg->path_count, &path_cap, arg)) {
                fprintf(stderr, "cdu: out of memory\n");
                return 2;
            }
            continue;
        }
        if (strcmp(arg, "--") == 0) {
            after_dd = true;
            continue;
        }
        if (arg[0] != '-' || arg[1] == '\0') {
            if (!push_str_vec(&cfg->paths, &cfg->path_count, &path_cap, arg)) {
                fprintf(stderr, "cdu: out of memory\n");
                return 2;
            }
            continue;
        }

        // Long option (--...)
        if (arg[1] == '-') {
            const char *name = arg + 2;
            const char *eq = strchr(name, '=');
            size_t nlen = eq != nullptr ? (size_t)(eq - name) : strlen(name);
            const char *val = eq != nullptr ? eq + 1 : nullptr;

#define OPT_IS(lit) (nlen == (sizeof(lit) - 1) && memcmp(name, (lit), nlen) == 0)
#define REJECT_VAL()                                                                               \
    do {                                                                                           \
        if (val != nullptr) {                                                                      \
            fprintf(stderr, "cdu: option '--%.*s' does not take a value\n", (int)nlen, name);      \
            return 2;                                                                              \
        }                                                                                          \
    } while (0)
#define NEED_VAL()                                                                                 \
    do {                                                                                           \
        if (val == nullptr) {                                                                      \
            if (i + 1 >= argc) {                                                                   \
                fprintf(stderr, "cdu: option '--%.*s' requires an argument\n", (int)nlen, name);   \
                return 2;                                                                          \
            }                                                                                      \
            val = argv[++i];                                                                       \
        }                                                                                          \
    } while (0)

            if (OPT_IS("help")) {
                REJECT_VAL();
                cfg->show_help = true;
                return 0;
            } else if (OPT_IS("version")) {
                REJECT_VAL();
                cfg->show_version = true;
                return 0;
            } else if (OPT_IS("top")) {
                NEED_VAL();
                if (!parse_u32_strict(val, &cfg->top_n)) {
                    fprintf(stderr, "cdu: invalid --top value '%s'\n", val);
                    return 2;
                }
                cfg->has_top = true;
            } else if (OPT_IS("json")) {
                REJECT_VAL();
                cfg->json = true;
            } else if (OPT_IS("by-ext")) {
                REJECT_VAL();
                cfg->by_ext = true;
            } else if (OPT_IS("flat")) {
                REJECT_VAL();
                cfg->flat = true;
            } else if (OPT_IS("tree")) {
                REJECT_VAL();
                cfg->tree = true;
            } else if (OPT_IS("max-depth")) {
                NEED_VAL();
                if (!parse_i32_nonneg(val, &cfg->max_depth)) {
                    fprintf(stderr, "cdu: invalid --max-depth value '%s'\n", val);
                    return 2;
                }
                cfg->has_max_depth = true;
            } else if (OPT_IS("min-bytes")) {
                NEED_VAL();
                int64_t tmp_sz = 0;
                if (!cdu_parse_size(val, false, &tmp_sz)) {
                    fprintf(stderr, "cdu: invalid --min-bytes size '%s'\n", val);
                    return 2;
                }
                min_bytes_arg = val;
                cfg->has_min_bytes = true;
            } else if (OPT_IS("apparent") || OPT_IS("apparent-size")) {
                REJECT_VAL();
                cfg->apparent = true;
            } else if (OPT_IS("si")) {
                REJECT_VAL();
                cfg->si = true;
            } else if (OPT_IS("summarize")) {
                REJECT_VAL();
                cfg->summarize = true;
                cfg->du_style_requested = true;
            } else if (OPT_IS("total")) {
                REJECT_VAL();
                cfg->total = true;
                cfg->du_style_requested = true;
            } else if (OPT_IS("dereference-args")) {
                REJECT_VAL();
                cfg->symlink_mode = CDU_SYMLINK_ARGS;
            } else if (OPT_IS("dereference")) {
                REJECT_VAL();
                cfg->symlink_mode = CDU_SYMLINK_ALL;
            } else if (OPT_IS("no-dereference")) {
                REJECT_VAL();
                cfg->symlink_mode = CDU_SYMLINK_NONE;
            } else if (OPT_IS("separate-dirs")) {
                REJECT_VAL();
                cfg->separate_dirs = true;
                cfg->du_style_requested = true;
            } else if (OPT_IS("inodes")) {
                REJECT_VAL();
                cfg->inodes = true;
                cfg->du_style_requested = true;
            } else if (OPT_IS("time")) {
                REJECT_VAL();
                cfg->show_time = true;
                cfg->du_style_requested = true;
            } else if (OPT_IS("count-links")) {
                REJECT_VAL();
                cfg->count_links = true;
            } else if (OPT_IS("bytes")) {
                REJECT_VAL();
                cfg->apparent = true;
                cfg->block_size = 1;
                cfg->has_block_size = true;
                cfg->block_size_si = false;
                cfg->block_size_suffix = '\0';
                cfg->du_style_requested = true;
                saw_b = true;
            } else if (OPT_IS("block-size")) {
                NEED_VAL();
                if (!cdu_parse_block_size(val, &cfg->block_size, &cfg->block_size_si,
                                          &cfg->block_size_suffix)) {
                    fprintf(stderr, "cdu: invalid --block-size '%s'\n", val);
                    return 2;
                }
                cfg->has_block_size = true;
                cfg->du_style_requested = true;
                saw_B = true;
            } else if (OPT_IS("human-readable")) {
                REJECT_VAL();
                cfg->human = true;
            } else if (OPT_IS("threshold")) {
                NEED_VAL();
                int64_t tmp_th = 0;
                if (!cdu_parse_size(val, true, &tmp_th)) {
                    fprintf(stderr, "cdu: invalid --threshold size '%s'\n", val);
                    return 2;
                }
                threshold_arg = val;
                cfg->has_threshold = true;
            } else if (OPT_IS("sort")) {
                NEED_VAL();
                if (!parse_sort_key(val, &cfg->sort_key)) {
                    fprintf(stderr,
                            "cdu: invalid --sort value '%s'; expected size, name, or count\n", val);
                    return 2;
                }
                has_sort = true;
            } else if (OPT_IS("paths-only")) {
                REJECT_VAL();
                cfg->paths_only = true;
            } else if (OPT_IS("print0") || OPT_IS("null")) {
                REJECT_VAL();
                cfg->print0 = true;
                cfg->paths_only = true;
            } else if (OPT_IS("threads")) {
                NEED_VAL();
                if (!parse_u32_strict(val, &cfg->threads)) {
                    fprintf(stderr, "cdu: invalid --threads value '%s'\n", val);
                    return 2;
                }
            } else if (OPT_IS("exclude")) {
                NEED_VAL();
                if (!push_str_vec(&cfg->excludes, &cfg->exclude_count, &exclude_cap, val)) {
                    fprintf(stderr, "cdu: out of memory\n");
                    return 2;
                }
            } else if (OPT_IS("exclude-caches")) {
                REJECT_VAL();
                cfg->exclude_caches = true;
            } else if (OPT_IS("exclude-kernfs")) {
                REJECT_VAL();
                cfg->exclude_kernfs = true;
            } else if (OPT_IS("exclude-firmlinks")) {
                REJECT_VAL();
                cfg->exclude_firmlinks = true;
            } else if (OPT_IS("shared-blocks")) {
                REJECT_VAL();
                cfg->shared_blocks = true;
            } else if (OPT_IS("one-file-system")) {
                REJECT_VAL();
                cfg->one_fs = true;
            } else if (OPT_IS("export-json")) {
                NEED_VAL();
                if (!replace_str(&cfg->export_file, val)) {
                    fprintf(stderr, "cdu: out of memory\n");
                    return 2;
                }
            } else if (OPT_IS("import-file")) {
                NEED_VAL();
                if (!replace_str(&cfg->import_file, val)) {
                    fprintf(stderr, "cdu: out of memory\n");
                    return 2;
                }
            } else if (OPT_IS("read-only")) {
                REJECT_VAL();
                cfg->read_only = true;
            } else if (OPT_IS("no-tui")) {
                REJECT_VAL();
                cfg->no_tui = true;
            } else {
                fprintf(stderr, "cdu: unknown option '--%.*s'\n", (int)nlen, name);
                return 2;
            }

#undef OPT_IS
#undef REJECT_VAL
#undef NEED_VAL
            continue;
        }

        // Short option(s), possibly clustered (-sh, -sbc, -sB1, -d2, -B=1M)
        for (size_t k = 1; arg[k] != '\0'; ++k) {
            char c = arg[k];
            if (is_value_short_opt(c)) {
                const char *val = nullptr;
                if (arg[k + 1] != '\0') {
                    // Support -X=VALUE when X is the first flag in the token, else -XVALUE
                    if (k == 1 && arg[2] == '=') {
                        val = arg + 3;
                    } else {
                        val = arg + k + 1;
                    }
                } else {
                    if (i + 1 >= argc) {
                        fprintf(stderr, "cdu: option '-%c' requires an argument\n", c);
                        return 2;
                    }
                    val = argv[++i];
                }

                switch (c) {
                case 'd':
                    if (!parse_i32_nonneg(val, &cfg->max_depth)) {
                        fprintf(stderr, "cdu: invalid -d value '%s'\n", val);
                        return 2;
                    }
                    cfg->has_max_depth = true;
                    break;
                case 'j':
                    if (!parse_u32_strict(val, &cfg->threads)) {
                        fprintf(stderr, "cdu: invalid -j value '%s'\n", val);
                        return 2;
                    }
                    break;
                case 'E':
                    if (!push_str_vec(&cfg->excludes, &cfg->exclude_count, &exclude_cap, val)) {
                        fprintf(stderr, "cdu: out of memory\n");
                        return 2;
                    }
                    break;
                case 'o':
                    if (!replace_str(&cfg->export_file, val)) {
                        fprintf(stderr, "cdu: out of memory\n");
                        return 2;
                    }
                    break;
                case 'f':
                    if (!replace_str(&cfg->import_file, val)) {
                        fprintf(stderr, "cdu: out of memory\n");
                        return 2;
                    }
                    break;
                case 'B':
                    if (!cdu_parse_block_size(val, &cfg->block_size, &cfg->block_size_si,
                                              &cfg->block_size_suffix)) {
                        fprintf(stderr, "cdu: invalid -B/--block-size '%s'\n", val);
                        return 2;
                    }
                    cfg->has_block_size = true;
                    cfg->du_style_requested = true;
                    saw_B = true;
                    break;
                case 't': {
                    int64_t tmp_th = 0;
                    if (!cdu_parse_size(val, true, &tmp_th)) {
                        fprintf(stderr, "cdu: invalid -t/--threshold size '%s'\n", val);
                        return 2;
                    }
                    threshold_arg = val;
                    cfg->has_threshold = true;
                    break;
                }
                default:
                    break;
                }
                break; // Remainder of this argv token was consumed as value
            }

            switch (c) {
            case 'a':
                cfg->apparent = true;
                break;
            case 'h':
                cfg->human = true;
                break;
            case 's':
                cfg->summarize = true;
                cfg->du_style_requested = true;
                break;
            case 'c':
                cfg->total = true;
                cfg->du_style_requested = true;
                break;
            case 'H':
                cfg->symlink_mode = CDU_SYMLINK_ARGS;
                break;
            case 'L':
                cfg->symlink_mode = CDU_SYMLINK_ALL;
                break;
            case 'P':
                cfg->symlink_mode = CDU_SYMLINK_NONE;
                break;
            case 'S':
                cfg->separate_dirs = true;
                cfg->du_style_requested = true;
                break;
            case 'l':
                cfg->count_links = true;
                break;
            case 'b':
                cfg->apparent = true;
                cfg->block_size = 1;
                cfg->has_block_size = true;
                cfg->block_size_si = false;
                cfg->block_size_suffix = '\0';
                cfg->du_style_requested = true;
                saw_b = true;
                break;
            case 'k':
                cfg->block_size = 1024;
                cfg->has_block_size = true;
                cfg->block_size_si = false;
                cfg->block_size_suffix = '\0';
                cfg->du_style_requested = true;
                saw_k = true;
                break;
            case 'm':
                cfg->block_size = 1048576;
                cfg->has_block_size = true;
                cfg->block_size_si = false;
                cfg->block_size_suffix = '\0';
                cfg->du_style_requested = true;
                saw_m = true;
                break;
            case '0':
                cfg->print0 = true;
                cfg->paths_only = true;
                break;
            case 'x':
                cfg->one_fs = true;
                break;
            case 'r':
                cfg->read_only = true;
                break;
            case 'V':
                cfg->show_version = true;
                return 0;
            default:
                fprintf(stderr, "cdu: unknown option '-%c'\n", c);
                return 2;
            }
        }
    }

    // Validate mutually exclusive options
    if (saw_k && saw_m) {
        fprintf(stderr, "cdu: -k and -m cannot be combined\n");
        return 2;
    }
    if (saw_b && (saw_k || saw_m)) {
        fprintf(stderr, "cdu: -b cannot be combined with -k or -m\n");
        return 2;
    }
    if (saw_B && (saw_k || saw_m || saw_b || cfg->human)) {
        fprintf(stderr, "cdu: -B/--block-size cannot be combined with -k, -m, -b, or -h\n");
        return 2;
    }
    if (cfg->summarize && cfg->has_max_depth) {
        fprintf(stderr, "cdu: summarizing (-s) conflicts with --max-depth=%" PRId32 "\n",
                cfg->max_depth);
        return 2;
    }

    // Finalize size arguments using effective --si setting
    if (min_bytes_arg != nullptr) {
        int64_t val = 0;
        if (!parse_size_internal(min_bytes_arg, false, cfg->si, &val)) {
            fprintf(stderr, "cdu: invalid --min-bytes size '%s'\n", min_bytes_arg);
            return 2;
        }
        cfg->min_bytes = (uint64_t)val;
    }
    if (threshold_arg != nullptr) {
        int64_t val = 0;
        if (!parse_size_internal(threshold_arg, true, cfg->si, &val)) {
            fprintf(stderr, "cdu: invalid -t/--threshold size '%s'\n", threshold_arg);
            return 2;
        }
        cfg->threshold = val;
    }

    // Default operand is "." unless importing from a file
    if (cfg->path_count == 0 && cfg->import_file == nullptr) {
        if (!push_str_vec(&cfg->paths, &cfg->path_count, &path_cap, ".")) {
            fprintf(stderr, "cdu: out of memory\n");
            return 2;
        }
    }

    if (cfg->export_file != nullptr && cfg->path_count > 1 && cfg->import_file == nullptr) {
        fprintf(stderr, "cdu: -o/--export-json accepts exactly one path\n");
        return 2;
    }

    // Default top_n = 20, except unlimited (0) for --tree / --paths-only / -0
    if (!cfg->has_top) {
        if (cfg->tree || cfg->paths_only || cfg->print0) {
            cfg->top_n = 0;
        } else {
            cfg->top_n = 20;
        }
    }

    // Resolve output mode
    if (cfg->export_file != nullptr) {
        cfg->mode = CDU_MODE_EXPORT_NCDU;
    } else if (cfg->json) {
        cfg->mode = CDU_MODE_JSON;
    } else if (cfg->paths_only || cfg->print0) {
        cfg->mode = CDU_MODE_PATHS_ONLY;
    } else if (cfg->tree) {
        cfg->mode = CDU_MODE_TREE;
    } else if (cfg->flat) {
        cfg->mode = CDU_MODE_FLAT;
    } else if (cfg->du_style_requested) {
        cfg->mode = CDU_MODE_DU_LINES;
    } else if (cfg->by_ext) {
        cfg->mode = CDU_MODE_BY_EXT;
    } else if (cfg->no_tui || cfg->human || cfg->has_top || cfg->has_max_depth ||
               cfg->has_min_bytes || cfg->has_threshold || has_sort || cfg->path_count > 1 ||
               !isatty(STDOUT_FILENO) || !isatty(STDIN_FILENO) ||
               getenv("TERM") == nullptr || getenv("TERM")[0] == '\0' ||
               strcmp(getenv("TERM"), "dumb") == 0 || getenv("CI") != nullptr ||
               getenv("NO_TUI") != nullptr) {
        cfg->mode = CDU_MODE_SUMMARY;
    } else {
        cfg->mode = CDU_MODE_TUI;
    }

    return 0;
}
