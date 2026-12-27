#include "csort.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif

AG_INLINE bool is_blank_byte(unsigned char c) {
    return c == ' ' || c == '\t';
}

AG_INLINE bool is_digit_byte(unsigned char c) {
    return c >= '0' && c <= '9';
}

AG_INLINE bool is_alpha_byte(unsigned char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}

AG_INLINE bool is_alnum_byte(unsigned char c) {
    return (c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}

AG_INLINE unsigned char fold_upper(unsigned char c) {
    return (c >= 'a' && c <= 'z') ? (unsigned char)(c - 32u) : c;
}

// Branchless SWAR ASCII toupper on 8 bytes in parallel
AG_INLINE uint64_t swar_toupper64(uint64_t w) {
    uint64_t lo = w & 0x7f7f7f7f7f7f7f7fULL;
    uint64_t ge_a = (lo + 0x1f1f1f1f1f1f1f1fULL) & 0x8080808080808080ULL;
    uint64_t gt_z = (lo + 0x0505050505050505ULL) & 0x8080808080808080ULL;
    uint64_t is_lower = (ge_a & ~gt_z) & ~w & 0x8080808080808080ULL;
    return w ^ (is_lower >> 2);
}

AG_INLINE uint64_t load_be64(const char *p, bool fold) {
    uint64_t w;
    memcpy(&w, p, sizeof(w));
    if (fold) {
        w = swar_toupper64(w);
    }
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    return w;
#else
    return __builtin_bswap64(w);
#endif
}

AG_INLINE uint64_t pack_lex_prefix(const char *p, size_t len, bool fold, bool rev) {
    uint64_t w = 0;
    if (AG_LIKELY(len >= 8u)) {
        w = load_be64(p, fold);
    } else if (len > 0u) {
        const unsigned char *u = (const unsigned char *)p;
        if (fold) {
            for (size_t i = 0; i < len; ++i) {
                w |= (uint64_t)fold_upper(u[i]) << (56u - (i << 3));
            }
        } else {
            for (size_t i = 0; i < len; ++i) {
                w |= (uint64_t)u[i] << (56u - (i << 3));
            }
        }
    }
    return rev ? ~w : w;
}

void csort_cfg_init(csort_cfg_t *cfg) {
    memset(cfg, 0, sizeof(*cfg));
    cfg->delim = '\n';
}

size_t csort_detect_cpus(void) {
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n < 1) return 1u;
    if (n > 64) return 64u;
    return (size_t)n;
}

static uint64_t detect_total_ram(void) {
#if defined(__APPLE__)
    uint64_t mem = 0;
    size_t len = sizeof(mem);
    int mib[2] = {CTL_HW, HW_MEMSIZE};
    if (sysctl(mib, 2, &mem, &len, nullptr, 0) == 0 && mem > 0) {
        return mem;
    }
#else
    long pages = sysconf(_SC_PHYS_PAGES);
    long psize = sysconf(_SC_PAGE_SIZE);
    if (pages > 0 && psize > 0) {
        return (uint64_t)pages * (uint64_t)psize;
    }
#endif
    return 4ULL * 1024ULL * 1024ULL * 1024ULL;
}

bool csort_parse_size(const char *spec, size_t *out_bytes) {
    if (spec == nullptr || !is_digit_byte((unsigned char)*spec)) return false;
    errno = 0;
    char *ep = nullptr;
    unsigned long long val = strtoull(spec, &ep, 10);
    if (errno != 0 || ep == spec || val == 0) return false;

    if (*ep == '%' && ep[1] == '\0') {
        if (val > 100ULL) val = 100ULL;
        uint64_t ram = detect_total_ram();
        uint64_t bytes = (ram / 100ULL) * (uint64_t)val;
        if (bytes < CSORT_MIN_BUF_SIZE) bytes = CSORT_MIN_BUF_SIZE;
        *out_bytes = (size_t)bytes;
        return true;
    }

    size_t mult = 1024u; // POSIX/GNU sort -S default unit for bare numbers is KiB
    if (*ep != '\0') {
        unsigned char u = (unsigned char)*ep;
        const char *rest = ep + 1;
        switch (u) {
            case 'b':
            case 'B':
                mult = 1u;
                break;
            case 'k':
            case 'K':
                mult = 1024u;
                break;
            case 'm':
            case 'M':
                mult = 1024u * 1024u;
                break;
            case 'g':
            case 'G':
                mult = 1024u * 1024u * 1024u;
                break;
            case 't':
            case 'T':
                mult = (size_t)1024ULL * 1024ULL * 1024ULL * 1024ULL;
                break;
            default:
                return false;
        }
        // Allow optional trailing "B" or "iB" (e.g. MiB, MB, KiB, KB)
        if (*rest != '\0') {
            if (mult == 1u) return false;
            if ((rest[0] == 'B' || rest[0] == 'b') && rest[1] == '\0') {
                // accepted
            } else if ((rest[0] == 'i' || rest[0] == 'I') &&
                       (rest[1] == 'B' || rest[1] == 'b') && rest[2] == '\0') {
                // accepted
            } else {
                return false;
            }
        }
    }

    size_t total = 0;
    if (ckd_mul(&total, (size_t)val, mult)) {
        return false;
    }
    *out_bytes = total;
    return true;
}

static bool parse_key_opts(const char **pp, uint32_t *opts, bool *skip_blanks, bool *has_local,
                           char *err, size_t err_cap) {
    const char *p = *pp;
    while (*p != '\0' && *p != ',') {
        switch (*p) {
            case 'b':
                *skip_blanks = true;
                *has_local = true;
                break;
            case 'd':
                *opts |= CSORT_OPT_DICT;
                *has_local = true;
                break;
            case 'f':
                *opts |= CSORT_OPT_FOLD;
                *has_local = true;
                break;
            case 'g':
                *opts |= CSORT_OPT_GNUMERIC;
                *has_local = true;
                break;
            case 'h':
                *opts |= CSORT_OPT_HNUMERIC;
                *has_local = true;
                break;
            case 'M':
                *opts |= CSORT_OPT_MONTH;
                *has_local = true;
                break;
            case 'n':
                *opts |= CSORT_OPT_NUMERIC;
                *has_local = true;
                break;
            case 'R':
                *opts |= CSORT_OPT_RANDOM;
                *has_local = true;
                break;
            case 'r':
                *opts |= CSORT_OPT_REVERSE;
                *has_local = true;
                break;
            case 'V':
                *opts |= CSORT_OPT_VERSION;
                *has_local = true;
                break;
            default:
                snprintf(err, err_cap, "invalid option '%c' in key specification", *p);
                return false;
        }
        p++;
    }
    *pp = p;
    return true;
}

static bool parse_pos_num(const char **pp, size_t *out, bool allow_zero) {
    const char *p = *pp;
    if (!is_digit_byte((unsigned char)*p)) return false;
    size_t v = 0;
    while (is_digit_byte((unsigned char)*p)) {
        size_t d = (size_t)(*p - '0');
        if (ckd_mul(&v, v, 10u) || ckd_add(&v, v, d)) {
            return false;
        }
        p++;
    }
    if (!allow_zero && v == 0) return false;
    *out = v;
    *pp = p;
    return true;
}

bool csort_parse_keydef(const char *spec, csort_key_t *out, char *err, size_t err_cap) {
    if (spec == nullptr || *spec == '\0') {
        snprintf(err, err_cap, "empty key specification");
        return false;
    }
    memset(out, 0, sizeof(*out));
    out->start_char = 1u;

    const char *p = spec;
    if (!parse_pos_num(&p, &out->start_field, false)) {
        snprintf(err, err_cap, "invalid start field in key '%s'", spec);
        return false;
    }
    if (*p == '.') {
        p++;
        if (!parse_pos_num(&p, &out->start_char, false)) {
            snprintf(err, err_cap, "invalid start char offset in key '%s'", spec);
            return false;
        }
    }
    if (!parse_key_opts(&p, &out->opts, &out->skip_blanks_start, &out->has_local_opts, err,
                        err_cap)) {
        return false;
    }
    if (*p == ',') {
        p++;
        if (!parse_pos_num(&p, &out->end_field, false)) {
            snprintf(err, err_cap, "invalid end field in key '%s'", spec);
            return false;
        }
        if (*p == '.') {
            p++;
            if (!parse_pos_num(&p, &out->end_char, true)) {
                snprintf(err, err_cap, "invalid end char offset in key '%s'", spec);
                return false;
            }
        }
        if (!parse_key_opts(&p, &out->opts, &out->skip_blanks_end, &out->has_local_opts, err,
                            err_cap)) {
            return false;
        }
    }
    if (*p != '\0') {
        snprintf(err, err_cap, "unexpected trailing characters in key '%s'", spec);
        return false;
    }
    return true;
}

#if !(defined(__APPLE__) || defined(__FreeBSD__) || defined(__OpenBSD__) || defined(__NetBSD__))
static uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
#endif

static void fill_csprng_seed(uint64_t seed[2]) {
#if defined(__APPLE__) || defined(__FreeBSD__) || defined(__OpenBSD__) || defined(__NetBSD__)
    arc4random_buf(seed, 2u * sizeof(uint64_t));
    return;
#else
    int fd = open("/dev/urandom", O_RDONLY | O_CLOEXEC);
    if (fd >= 0) {
        unsigned char *dst = (unsigned char *)seed;
        size_t got = 0;
        size_t want = 2u * sizeof(uint64_t);
        while (got < want) {
            ssize_t n = read(fd, dst + got, want - got);
            if (n < 0) {
                if (errno == EINTR) continue;
                break;
            }
            if (n == 0) break;
            got += (size_t)n;
        }
        close(fd);
        if (got == want) {
            return;
        }
    }
    struct timespec ts_rt = {0};
    struct timespec ts_mo = {0};
    (void)clock_gettime(CLOCK_REALTIME, &ts_rt);
    (void)clock_gettime(CLOCK_MONOTONIC, &ts_mo);
    uint64_t st = ((uint64_t)ts_rt.tv_sec << 32) ^ (uint64_t)ts_rt.tv_nsec ^
                  ((uint64_t)ts_mo.tv_nsec << 17) ^ ((uint64_t)(uintptr_t)seed) ^
                  ((uint64_t)getpid() * 0x9e3779b97f4a7c15ULL);
    seed[0] = splitmix64_next(&st);
    seed[1] = splitmix64_next(&st);
#endif
}

void csort_plan_init(csort_plan_t *plan, const csort_cfg_t *cfg) {
    memset(plan, 0, sizeof(*plan));
    plan->cfg = *cfg;

    bool need_rand_seed = (plan->cfg.global_opts & CSORT_OPT_RANDOM) != 0;

    // Resolve global option inheritance for each explicit -k key
    for (size_t i = 0; i < plan->cfg.key_count; ++i) {
        csort_key_t *k = &plan->cfg.keys[i];
        if (!k->has_local_opts) {
            k->opts = plan->cfg.global_opts & ~CSORT_OPT_BLANKS;
            bool b = (plan->cfg.global_opts & CSORT_OPT_BLANKS) != 0;
            k->skip_blanks_start = b;
            k->skip_blanks_end = b;
        }
        if ((k->opts & CSORT_OPT_RANDOM) != 0) {
            need_rand_seed = true;
        }
    }

    if (need_rand_seed) {
        fill_csprng_seed(plan->rand_seed);
    }

    plan->no_last_resort = plan->cfg.stable || plan->cfg.unique;
    plan->num_threads = (plan->cfg.threads > 0u) ? plan->cfg.threads : csort_detect_cpus();
    if (plan->num_threads > 64u) plan->num_threads = 64u;

    uint32_t k0_opts = 0;
    bool k0_blanks = false;
    if (plan->cfg.key_count == 0u) {
        plan->whole_line_fast = true;
        k0_opts = plan->cfg.global_opts & ~CSORT_OPT_BLANKS;
        k0_blanks = (plan->cfg.global_opts & CSORT_OPT_BLANKS) != 0;
    } else {
        plan->whole_line_fast = false;
        k0_opts = plan->cfg.keys[0].opts;
        k0_blanks = plan->cfg.keys[0].skip_blanks_start;
    }

    plan->key0_reverse = (k0_opts & CSORT_OPT_REVERSE) != 0;
    plan->key0_fold = (k0_opts & CSORT_OPT_FOLD) != 0;
    plan->key0_blanks = k0_blanks;

    if ((k0_opts & CSORT_OPT_VERSION) != 0) {
        plan->fast_mode = CSORT_FAST_NONE;
    } else if ((k0_opts & CSORT_OPT_GNUMERIC) != 0) {
        plan->fast_mode = CSORT_FAST_GNUM;
        plan->key0_exact_u64 = (plan->cfg.key_count <= 1u);
    } else if ((k0_opts & CSORT_OPT_HNUMERIC) != 0) {
        plan->fast_mode = CSORT_FAST_HNUM;
    } else if ((k0_opts & CSORT_OPT_NUMERIC) != 0) {
        plan->fast_mode = CSORT_FAST_NUM;
    } else if ((k0_opts & CSORT_OPT_MONTH) != 0) {
        plan->fast_mode = CSORT_FAST_MONTH;
        plan->key0_exact_u64 = (plan->cfg.key_count <= 1u);
    } else if ((k0_opts & CSORT_OPT_RANDOM) != 0) {
        plan->fast_mode = CSORT_FAST_RANDOM;
    } else if ((k0_opts & CSORT_OPT_DICT) != 0) {
        plan->fast_mode = CSORT_FAST_DICT;
    } else {
        plan->fast_mode = CSORT_FAST_LEX;
        plan->can_repack = true;
        if (plan->whole_line_fast && !plan->key0_fold && !plan->key0_blanks) {
            plan->whole_line_lex = true;
        }
    }
}

// Fast SWAR inline separator search optimized for short-to-medium CSV/TSV fields
AG_INLINE size_t find_sep_pos(const char *line, size_t pos, size_t len, unsigned char sep) {
    size_t rem = len - pos;
    if (AG_LIKELY(rem <= 96u)) {
        const unsigned char *p = (const unsigned char *)(line + pos);
        const unsigned char *end = (const unsigned char *)(line + len);
#if !defined(__BYTE_ORDER__) || __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
        uint64_t sep_mask = (uint64_t)sep * 0x0101010101010101ULL;
        while (p + 8u <= end) {
            uint64_t w;
            memcpy(&w, p, sizeof(w));
            uint64_t x = w ^ sep_mask;
            uint64_t hit = (x - 0x0101010101010101ULL) & ~x & 0x8080808080808080ULL;
            if (hit != 0ULL) {
                return (size_t)(p - (const unsigned char *)line) +
                       (size_t)((unsigned)__builtin_ctzll(hit) >> 3);
            }
            p += 8u;
        }
#endif
        while (p < end && *p != sep) {
            p++;
        }
        return (size_t)(p - (const unsigned char *)line);
    }
    const char *hit = (const char *)memchr(line + pos, (int)sep, rem);
    return (hit != nullptr) ? (size_t)(hit - line) : len;
}

void csort_extract_key(const csort_cfg_t *cfg, const csort_key_t *k, const char *line, size_t len,
                       const char **out_ptr, size_t *out_len) {
    size_t s_off = 0;
    size_t e_off = len;

    if (cfg->has_sep) {
        unsigned char sep = cfg->sep;
        size_t pos = 0;
        size_t f = 1u;
        while (f < k->start_field && pos < len) {
            size_t next = find_sep_pos(line, pos, len, sep);
            if (next >= len) {
                pos = len;
                break;
            }
            pos = next + 1u;
            f++;
        }
        if (f < k->start_field) {
            *out_ptr = line + len;
            *out_len = 0u;
            return;
        }
        size_t field_start = pos;
        if (k->skip_blanks_start) {
            while (pos < len && is_blank_byte((unsigned char)line[pos])) {
                pos++;
            }
        }
        if (k->start_char > 1u) {
            size_t adv = k->start_char - 1u;
            pos = (adv >= len - pos) ? len : (pos + adv);
        }
        s_off = pos;

        if (k->end_field > 0u) {
            size_t ep = 0;
            size_t ef = 1u;
            if (k->end_field >= k->start_field) {
                ep = field_start;
                ef = k->start_field;
            }
            while (ef < k->end_field && ep < len) {
                size_t next = find_sep_pos(line, ep, len, sep);
                if (next >= len) {
                    ep = len;
                    break;
                }
                ep = next + 1u;
                ef++;
            }
            if (ef < k->end_field) {
                e_off = len;
            } else if (k->end_char == 0u) {
                e_off = find_sep_pos(line, ep, len, sep);
            } else {
                if (k->skip_blanks_end) {
                    while (ep < len && is_blank_byte((unsigned char)line[ep])) {
                        ep++;
                    }
                }
                e_off = (k->end_char >= len - ep) ? len : (ep + k->end_char);
            }
        }
    } else {
        // Default blank-to-non-blank field separation
        size_t pos = 0;
        for (size_t f = 1u; f < k->start_field && pos < len; ++f) {
            while (pos < len && is_blank_byte((unsigned char)line[pos])) pos++;
            while (pos < len && !is_blank_byte((unsigned char)line[pos])) pos++;
        }
        size_t field_start = pos;
        if (k->skip_blanks_start) {
            while (pos < len && is_blank_byte((unsigned char)line[pos])) pos++;
        }
        if (k->start_char > 1u) {
            size_t adv = k->start_char - 1u;
            pos = (adv >= len - pos) ? len : (pos + adv);
        }
        s_off = pos;

        if (k->end_field > 0u) {
            size_t ep = 0;
            size_t ef = 1u;
            if (k->end_field >= k->start_field) {
                ep = field_start;
                ef = k->start_field;
            }
            for (; ef < k->end_field && ep < len; ++ef) {
                while (ep < len && is_blank_byte((unsigned char)line[ep])) ep++;
                while (ep < len && !is_blank_byte((unsigned char)line[ep])) ep++;
            }
            if (k->end_char == 0u) {
                while (ep < len && is_blank_byte((unsigned char)line[ep])) ep++;
                while (ep < len && !is_blank_byte((unsigned char)line[ep])) ep++;
                e_off = ep;
            } else {
                if (k->skip_blanks_end) {
                    while (ep < len && is_blank_byte((unsigned char)line[ep])) ep++;
                }
                e_off = (k->end_char >= len - ep) ? len : (ep + k->end_char);
            }
        }
    }

    if (s_off >= e_off) {
        *out_ptr = line + len;
        *out_len = 0u;
    } else {
        *out_ptr = line + s_off;
        *out_len = e_off - s_off;
    }
}

// ---- Normalized decimal representation for exact -n and -h ----
typedef struct {
    const char *int_ptr;
    size_t int_len;
    const char *frac_ptr;
    size_t frac_len;
    bool neg;
    bool is_zero;
    int unit; // 0..10 for -h
} dec_num_t;

static int parse_unit_suffix(unsigned char c) {
    switch (c) {
        case 'k':
        case 'K': return 1;
        case 'M': return 2;
        case 'G': return 3;
        case 'T': return 4;
        case 'P': return 5;
        case 'E': return 6;
        case 'Z': return 7;
        case 'Y': return 8;
        case 'R': return 9;
        case 'Q': return 10;
        default: return 0;
    }
}

static void parse_dec_num(const char *s, size_t len, bool parse_unit, dec_num_t *out) {
    size_t i = 0;
    while (i < len && is_blank_byte((unsigned char)s[i])) i++;

    bool neg = false;
    if (i < len && s[i] == '-') {
        neg = true;
        i++;
    }

    size_t digit_start = i;
    while (i < len && s[i] == '0') i++;
    size_t int_start = i;
    while (i < len && is_digit_byte((unsigned char)s[i])) i++;
    size_t int_end = i;

    size_t frac_start = i;
    size_t frac_end = i;
    if (i < len && s[i] == '.') {
        i++;
        frac_start = i;
        while (i < len && is_digit_byte((unsigned char)s[i])) i++;
        frac_end = i;
        while (frac_end > frac_start && s[frac_end - 1u] == '0') {
            frac_end--;
        }
    }

    bool any_digit = (i > digit_start && !(i == digit_start + 1u && s[digit_start] == '.'));
    size_t int_len = int_end - int_start;
    size_t frac_len = frac_end - frac_start;
    bool is_zero = (int_len == 0u && frac_len == 0u);

    out->int_ptr = s + int_start;
    out->int_len = int_len;
    out->frac_ptr = s + frac_start;
    out->frac_len = frac_len;
    out->neg = is_zero ? false : neg;
    out->is_zero = is_zero;
    out->unit = 0;
    if (parse_unit && any_digit && !is_zero && i < len) {
        out->unit = parse_unit_suffix((unsigned char)s[i]);
    }
}

static int cmp_dec_mag(const dec_num_t *a, const dec_num_t *b) {
    if (a->int_len != b->int_len) {
        return (a->int_len < b->int_len) ? -1 : 1;
    }
    if (a->int_len > 0u) {
        int c = memcmp(a->int_ptr, b->int_ptr, a->int_len);
        if (c != 0) return (c < 0) ? -1 : 1;
    }
    size_t min_f = (a->frac_len < b->frac_len) ? a->frac_len : b->frac_len;
    if (min_f > 0u) {
        int c = memcmp(a->frac_ptr, b->frac_ptr, min_f);
        if (c != 0) return (c < 0) ? -1 : 1;
    }
    if (a->frac_len != b->frac_len) {
        return (a->frac_len < b->frac_len) ? -1 : 1;
    }
    return 0;
}

int csort_cmp_numeric(const char *a, size_t alen, const char *b, size_t blen) {
    dec_num_t na, nb;
    parse_dec_num(a, alen, false, &na);
    parse_dec_num(b, blen, false, &nb);

    if (na.is_zero && nb.is_zero) return 0;
    if (na.is_zero) return nb.neg ? 1 : -1;
    if (nb.is_zero) return na.neg ? -1 : 1;
    if (na.neg != nb.neg) return na.neg ? -1 : 1;

    int mag = cmp_dec_mag(&na, &nb);
    return na.neg ? -mag : mag;
}

int csort_cmp_human(const char *a, size_t alen, const char *b, size_t blen) {
    dec_num_t na, nb;
    parse_dec_num(a, alen, true, &na);
    parse_dec_num(b, blen, true, &nb);

    if (na.is_zero && nb.is_zero) return 0;
    if (na.is_zero) return nb.neg ? 1 : -1;
    if (nb.is_zero) return na.neg ? -1 : 1;
    if (na.neg != nb.neg) return na.neg ? -1 : 1;

    if (na.unit != nb.unit) {
        int uc = (na.unit < nb.unit) ? -1 : 1;
        return na.neg ? -uc : uc;
    }
    int mag = cmp_dec_mag(&na, &nb);
    return na.neg ? -mag : mag;
}

// IEEE-754 order-preserving double -> uint64_t mapping:
//   0x0000000000000000 = non-number (used by -g)
//   0x0000000000000001 = NaN        (used by -g)
//   0x000FFFFFFFFFFFFF = -inf
//   0x0010000000000000 .. 0x7FFFFFFFFFFFFFFF = negative finite
//   0x8000000000000000 = 0.0 (-0.0 normalized to +0.0)
//   0x8000000000000001 .. 0xFFEFFFFFFFFFFFFF = positive finite
//   0xFFF0000000000000 = +inf
AG_INLINE uint64_t encode_double_u64(double d) {
    if (d == 0.0) {
        return 0x8000000000000000ULL;
    }
    uint64_t bits = 0;
    memcpy(&bits, &d, sizeof(bits));
    if ((bits >> 63) != 0ULL) {
        return ~bits;
    }
    return bits ^ 0x8000000000000000ULL;
}

static const uint64_t k_pow10_u64[14] = {
    1ULL,
    10ULL,
    100ULL,
    1000ULL,
    10000ULL,
    100000ULL,
    1000000ULL,
    10000000ULL,
    100000000ULL,
    1000000000ULL,
    10000000000ULL,
    100000000000ULL,
    1000000000000ULL,
    10000000000000ULL,
};

// Pure-integer order-preserving decimal encoder for -n and -h.
// Guarantees strict weak monotonicity with csort_cmp_numeric / csort_cmp_human for arbitrary
// decimal lengths and exponents (zero floating-point rounding or subnormal underflow hazards).
//
// Layout of 63-bit magnitude `mag` (for non-zero numbers; 0 maps to 0x8000000000000000):
//   -n: [19-bit biased exp10][44-bit 13-digit normalized mantissa]
//   -h: [4-bit unit+1][15-bit biased exp10][44-bit 13-digit normalized mantissa]
// Positive numbers map to (0x8000000000000000 + mag), negative to (0x8000000000000000 - mag).
static uint64_t encode_dec_u64(const char *s, size_t len, bool parse_unit, bool rev,
                               bool *exact_out) {
    // Fast path for common -n positive/negative integers (1..13 digits, no dot/leading zero)
    if (AG_LIKELY(!parse_unit && len > 0u)) {
        unsigned char c0 = (unsigned char)s[0];
        if (AG_LIKELY(c0 >= '1' && c0 <= '9')) {
            uint64_t mant = (uint64_t)(c0 - '0');
            size_t i = 1u;
            size_t limit = (len < 13u) ? len : 13u;
            while (i < limit && is_digit_byte((unsigned char)s[i])) {
                mant = mant * 10ULL + (uint64_t)(s[i] - '0');
                i++;
            }
            if (AG_LIKELY(i == len || (s[i] != '.' && !is_digit_byte((unsigned char)s[i])))) {
                mant *= k_pow10_u64[13u - i];
                uint64_t bexp = (uint64_t)((int64_t)i - 1 + 262144);
                uint64_t key = 0x8000000000000000ULL + ((bexp << 44) | mant);
                if (exact_out != nullptr) *exact_out = true;
                return rev ? ~key : key;
            }
        }
    }

    size_t i = 0;
    while (i < len && is_blank_byte((unsigned char)s[i])) i++;

    bool neg = false;
    if (i < len && s[i] == '-') {
        neg = true;
        i++;
    }

    size_t digit_start = i;
    while (i < len && s[i] == '0') i++;

    uint64_t mant = 0;
    size_t sig_digits = 0;
    size_t int_digits = 0;
    size_t lead_frac_zeros = 0;
    bool truncated = false;

    while (i < len && is_digit_byte((unsigned char)s[i])) {
        unsigned d = (unsigned)(s[i] - '0');
        if (int_digits < 1000000u) int_digits++;
        if (sig_digits < 13u) {
            mant = mant * 10ULL + (uint64_t)d;
            sig_digits++;
        } else if (d != 0u) {
            truncated = true;
        }
        i++;
    }

    if (AG_UNLIKELY(i < len && s[i] == '.')) {
        i++;
        if (int_digits == 0u) {
            while (i < len && s[i] == '0') {
                if (lead_frac_zeros < 1000000u) lead_frac_zeros++;
                i++;
            }
        }
        while (i < len && is_digit_byte((unsigned char)s[i])) {
            unsigned d = (unsigned)(s[i] - '0');
            if (sig_digits < 13u) {
                mant = mant * 10ULL + (uint64_t)d;
                sig_digits++;
            } else if (d != 0u) {
                truncated = true;
            }
            i++;
        }
    }

    if (sig_digits == 0u) {
        if (exact_out != nullptr) *exact_out = true;
        uint64_t key = 0x8000000000000000ULL;
        return rev ? ~key : key;
    }

    bool any_digit = (i > digit_start && !(i == digit_start + 1u && s[digit_start] == '.'));
    int unit = (parse_unit && any_digit && i < len) ? parse_unit_suffix((unsigned char)s[i]) : 0;

    mant *= k_pow10_u64[13u - sig_digits];
    int64_t exp10 = (int_digits > 0u) ? ((int64_t)int_digits - 1)
                                      : -((int64_t)lead_frac_zeros + 1);

    uint64_t mag = 0;
    if (!parse_unit) {
        constexpr int64_t k_exp_min = -262143;
        constexpr int64_t k_exp_max = 262142;
        constexpr int64_t k_exp_bias = 262144;
        uint64_t bexp = 0;
        if (exp10 < k_exp_min) {
            bexp = 0ULL;
            mant = 1ULL;
            truncated = true;
        } else if (exp10 > k_exp_max) {
            bexp = 524287ULL;
            mant = 0ULL;
            truncated = true;
        } else {
            bexp = (uint64_t)(exp10 + k_exp_bias);
        }
        mag = (bexp << 44) | mant;
    } else {
        constexpr int64_t k_hexp_min = -16383;
        constexpr int64_t k_hexp_max = 16382;
        constexpr int64_t k_hexp_bias = 16384;
        uint64_t bexp = 0;
        if (exp10 < k_hexp_min) {
            bexp = 0ULL;
            mant = 1ULL;
            truncated = true;
        } else if (exp10 > k_hexp_max) {
            bexp = 32767ULL;
            mant = 0ULL;
            truncated = true;
        } else {
            bexp = (uint64_t)(exp10 + k_hexp_bias);
        }
        uint64_t ufield = (uint64_t)(unit + 1) & 0xFULL;
        mag = (ufield << 59) | (bexp << 44) | mant;
    }

    if (exact_out != nullptr) *exact_out = !truncated;
    uint64_t key = neg ? (0x8000000000000000ULL - mag) : (0x8000000000000000ULL + mag);
    return rev ? ~key : key;
}

// Compact n-bit (n in {32, 40, 48, 56}) order-preserving decimal encoder for compound 2-key sort.
// Layout: [1 sign-order][10-bit biased exp10 (-511..+510)][(n-11)-bit normalized decimal mantissa].
static uint64_t encode_dec_nbits(const char *s, size_t len, size_t nbits, bool rev,
                                 bool *exact_out) {
    size_t mant_bits = nbits - 11u;
    size_t max_digs = (nbits >= 56u) ? 13u : (nbits >= 48u) ? 11u : (nbits >= 40u) ? 8u : 6u;
    uint64_t zero_val = 1ULL << (nbits - 1u);
    uint64_t mask = (1ULL << nbits) - 1ULL;

    // Fast path: positive 1..max_digs digit integer
    if (AG_LIKELY(len > 0u)) {
        unsigned char c0 = (unsigned char)s[0];
        if (AG_LIKELY(c0 >= '1' && c0 <= '9')) {
            uint64_t mant = (uint64_t)(c0 - '0');
            size_t i = 1u;
            size_t limit = (len < max_digs) ? len : max_digs;
            while (i < limit && is_digit_byte((unsigned char)s[i])) {
                mant = mant * 10ULL + (uint64_t)(s[i] - '0');
                i++;
            }
            if (AG_LIKELY(i == len || (s[i] != '.' && !is_digit_byte((unsigned char)s[i])))) {
                mant *= k_pow10_u64[max_digs - i];
                uint64_t bexp = (uint64_t)((int64_t)i - 1 + 512);
                uint64_t val = zero_val + ((bexp << mant_bits) | mant);
                if (exact_out != nullptr) *exact_out = true;
                return rev ? ((~val) & mask) : val;
            }
        }
    }

    size_t i = 0;
    while (i < len && is_blank_byte((unsigned char)s[i])) i++;

    bool neg = false;
    if (i < len && s[i] == '-') {
        neg = true;
        i++;
    }

    while (i < len && s[i] == '0') i++;

    uint64_t mant = 0;
    size_t sig_digits = 0;
    size_t int_digits = 0;
    size_t lead_frac_zeros = 0;
    bool truncated = false;

    while (i < len && is_digit_byte((unsigned char)s[i])) {
        unsigned d = (unsigned)(s[i] - '0');
        if (int_digits < 1000000u) int_digits++;
        if (sig_digits < max_digs) {
            mant = mant * 10ULL + (uint64_t)d;
            sig_digits++;
        } else if (d != 0u) {
            truncated = true;
        }
        i++;
    }

    if (AG_UNLIKELY(i < len && s[i] == '.')) {
        i++;
        if (int_digits == 0u) {
            while (i < len && s[i] == '0') {
                if (lead_frac_zeros < 1000000u) lead_frac_zeros++;
                i++;
            }
        }
        while (i < len && is_digit_byte((unsigned char)s[i])) {
            unsigned d = (unsigned)(s[i] - '0');
            if (sig_digits < max_digs) {
                mant = mant * 10ULL + (uint64_t)d;
                sig_digits++;
            } else if (d != 0u) {
                truncated = true;
            }
            i++;
        }
    }

    if (sig_digits == 0u) {
        if (exact_out != nullptr) *exact_out = true;
        return rev ? ((~zero_val) & mask) : zero_val;
    }

    mant *= k_pow10_u64[max_digs - sig_digits];
    int64_t exp10 = (int_digits > 0u) ? ((int64_t)int_digits - 1)
                                      : -((int64_t)lead_frac_zeros + 1);

    uint64_t bexp = 0;
    if (exp10 < -511) {
        bexp = 0ULL;
        mant = 1ULL;
        truncated = true;
    } else if (exp10 > 510) {
        bexp = 1023ULL;
        mant = 0ULL;
        truncated = true;
    } else {
        bexp = (uint64_t)(exp10 + 512);
    }

    uint64_t mag = (bexp << mant_bits) | mant;
    uint64_t val = neg ? (zero_val - mag) : (zero_val + mag);
    if (exact_out != nullptr) *exact_out = !truncated;
    return rev ? ((~val) & mask) : val;
}

// Parse general numeric (-g) via strtod and return bijective sortable uint64_t
static uint64_t encode_gnum_u64(const char *s, size_t len, bool rev) {
    size_t i = 0;
    while (i < len && isspace((unsigned char)s[i])) i++;
    size_t rem = len - i;

    uint64_t key = 0ULL; // non-number
    if (rem > 0u) {
        char stack_buf[128];
        char *buf = stack_buf;
        size_t copy_len = rem;
        if (rem >= sizeof(stack_buf)) {
            // Only allocate if token is very long; scan ahead to end of possible float token
            size_t tok = 0;
            while (tok < rem && !isspace((unsigned char)s[i + tok])) tok++;
            copy_len = tok;
            if (copy_len >= sizeof(stack_buf)) {
                buf = (char *)malloc(copy_len + 1u);
                if (buf == nullptr) {
                    buf = stack_buf;
                    copy_len = sizeof(stack_buf) - 1u;
                }
            }
        }
        memcpy(buf, s + i, copy_len);
        buf[copy_len] = '\0';

        char *ep = nullptr;
        errno = 0;
        double val = strtod(buf, &ep);
        if (ep != buf) {
            if (isnan(val)) {
                key = 1ULL;
            } else {
                key = encode_double_u64(val);
            }
        }
        if (buf != stack_buf) {
            free(buf);
        }
    }
    return rev ? ~key : key;
}

int csort_cmp_gnumeric(const char *a, size_t alen, const char *b, size_t blen) {
    uint64_t ka = encode_gnum_u64(a, alen, false);
    uint64_t kb = encode_gnum_u64(b, blen, false);
    if (ka < kb) return -1;
    if (ka > kb) return 1;
    return 0;
}

// Natural version comparison (-V) matching GNU coreutils filenvercmp order
static int ver_order(unsigned char c) {
    if (is_digit_byte(c)) return 0;
    if (is_alpha_byte(c)) return (int)c;
    if (c == '~') return -1;
    return (int)c + 256;
}

static size_t file_prefixlen(const char *s, size_t len) {
    size_t n = 0;
    size_t i = 0;
    for (;;) {
        if (i == len) return n;
        if (s[i] == '.' && i + 1u < len &&
            (is_alpha_byte((unsigned char)s[i + 1u]) || s[i + 1u] == '~')) {
            n = i;
            i += 2u;
            while (i < len && (is_alnum_byte((unsigned char)s[i]) || s[i] == '~')) {
                i++;
            }
            while (i + 1u < len && s[i] == '.' &&
                   (is_alpha_byte((unsigned char)s[i + 1u]) || s[i + 1u] == '~')) {
                i += 2u;
                while (i < len && (is_alnum_byte((unsigned char)s[i]) || s[i] == '~')) {
                    i++;
                }
            }
            if (i == len) return n;
        } else {
            i++;
            n = i;
        }
    }
}

static int verrevcmp(const char *a, size_t alen, const char *b, size_t blen) {
    size_t ia = 0;
    size_t ib = 0;

    while (ia < alen || ib < blen) {
        // Compare non-digit segments
        while ((ia < alen && !is_digit_byte((unsigned char)a[ia])) ||
               (ib < blen && !is_digit_byte((unsigned char)b[ib]))) {
            int ca = (ia < alen && !is_digit_byte((unsigned char)a[ia]))
                         ? ver_order((unsigned char)a[ia])
                         : 0;
            int cb = (ib < blen && !is_digit_byte((unsigned char)b[ib]))
                         ? ver_order((unsigned char)b[ib])
                         : 0;
            if (ca != cb) return (ca < cb) ? -1 : 1;
            if (ia < alen && !is_digit_byte((unsigned char)a[ia])) ia++;
            if (ib < blen && !is_digit_byte((unsigned char)b[ib])) ib++;
        }
        // Compare digit segments numerically
        while (ia < alen && a[ia] == '0') ia++;
        while (ib < blen && b[ib] == '0') ib++;

        int first_diff = 0;
        while (ia < alen && is_digit_byte((unsigned char)a[ia]) && ib < blen &&
               is_digit_byte((unsigned char)b[ib])) {
            if (first_diff == 0 && a[ia] != b[ib]) {
                first_diff = ((unsigned char)a[ia] < (unsigned char)b[ib]) ? -1 : 1;
            }
            ia++;
            ib++;
        }
        if (ia < alen && is_digit_byte((unsigned char)a[ia])) return 1;
        if (ib < blen && is_digit_byte((unsigned char)b[ib])) return -1;
        if (first_diff != 0) return first_diff;
    }
    return 0;
}

int csort_cmp_version(const char *a, size_t alen, const char *b, size_t blen) {
    if (alen == 0u && blen == 0u) return 0;
    if (alen == 0u) return -1;
    if (blen == 0u) return 1;

    // Special ordering for ".", "..", and leading-dot hidden names (gnulib filenvercmp)
    if (a[0] == '.') {
        if (b[0] != '.') return -1;
        if (alen == 1u) return (blen == 1u) ? 0 : -1;
        if (blen == 1u) return 1;
        bool a_dotdot = (alen == 2u && a[1] == '.');
        bool b_dotdot = (blen == 2u && b[1] == '.');
        if (a_dotdot && b_dotdot) return 0;
        if (a_dotdot) return -1;
        if (b_dotdot) return 1;
        a++;
        alen--;
        b++;
        blen--;
    } else if (b[0] == '.') {
        return 1;
    }

    size_t apref = file_prefixlen(a, alen);
    size_t bpref = file_prefixlen(b, blen);
    bool one_pass = (apref == alen && bpref == blen);
    int res = verrevcmp(a, apref, b, bpref);
    if (res != 0 || one_pass) {
        return res;
    }
    return verrevcmp(a, alen, b, blen);
}

int csort_cmp_text(const char *a, size_t alen, const char *b, size_t blen, uint32_t opts) {
    bool fold = (opts & CSORT_OPT_FOLD) != 0;
    bool dict = (opts & CSORT_OPT_DICT) != 0;

    if (!fold && !dict) {
        size_t m = (alen < blen) ? alen : blen;
        if (m > 0u) {
            int c = memcmp(a, b, m);
            if (c != 0) return (c < 0) ? -1 : 1;
        }
        if (alen != blen) return (alen < blen) ? -1 : 1;
        return 0;
    }

    if (!dict) {
        size_t m = (alen < blen) ? alen : blen;
        for (size_t i = 0; i < m; ++i) {
            unsigned char ca = fold_upper((unsigned char)a[i]);
            unsigned char cb = fold_upper((unsigned char)b[i]);
            if (ca != cb) return (ca < cb) ? -1 : 1;
        }
        if (alen != blen) return (alen < blen) ? -1 : 1;
        return 0;
    }

    // Dictionary order (-d): only blanks and ASCII alphanumerics
    size_t ia = 0;
    size_t ib = 0;
    for (;;) {
        while (ia < alen) {
            unsigned char c = (unsigned char)a[ia];
            if (is_blank_byte(c) || is_alnum_byte(c)) break;
            ia++;
        }
        while (ib < blen) {
            unsigned char c = (unsigned char)b[ib];
            if (is_blank_byte(c) || is_alnum_byte(c)) break;
            ib++;
        }
        if (ia >= alen || ib >= blen) {
            if (ia >= alen && ib >= blen) return 0;
            return (ia >= alen) ? -1 : 1;
        }
        unsigned char ca = (unsigned char)a[ia++];
        unsigned char cb = (unsigned char)b[ib++];
        if (fold) {
            ca = fold_upper(ca);
            cb = fold_upper(cb);
        }
        if (ca != cb) return (ca < cb) ? -1 : 1;
    }
}

static uint64_t pack_dict_prefix(const char *s, size_t len, bool fold, bool rev) {
    uint64_t w = 0;
    size_t out = 0;
    for (size_t i = 0; i < len && out < 8u; ++i) {
        unsigned char c = (unsigned char)s[i];
        if (is_blank_byte(c) || is_alnum_byte(c)) {
            if (fold) c = fold_upper(c);
            w |= (uint64_t)c << (56u - (out << 3));
            out++;
        }
    }
    return rev ? ~w : w;
}

// ---- Month sort (-M / --month-sort) ----
// Matches LC_ALL=C GNU sort -M: skip leading blanks (' ' and '\t'), match 3-letter
// ASCII case-insensitive prefix JAN..DEC (1..12); unknown / shorter returns 0.
int csort_parse_month(const char *s, size_t len) {
    size_t i = 0;
    while (i < len && is_blank_byte((unsigned char)s[i])) {
        i++;
    }
    if (len - i < 3u) {
        return 0;
    }
    uint32_t tag = ((uint32_t)fold_upper((unsigned char)s[i]) << 16) |
                   ((uint32_t)fold_upper((unsigned char)s[i + 1u]) << 8) |
                   (uint32_t)fold_upper((unsigned char)s[i + 2u]);
    switch (tag) {
        case ((uint32_t)'J' << 16) | ((uint32_t)'A' << 8) | (uint32_t)'N': return 1;
        case ((uint32_t)'F' << 16) | ((uint32_t)'E' << 8) | (uint32_t)'B': return 2;
        case ((uint32_t)'M' << 16) | ((uint32_t)'A' << 8) | (uint32_t)'R': return 3;
        case ((uint32_t)'A' << 16) | ((uint32_t)'P' << 8) | (uint32_t)'R': return 4;
        case ((uint32_t)'M' << 16) | ((uint32_t)'A' << 8) | (uint32_t)'Y': return 5;
        case ((uint32_t)'J' << 16) | ((uint32_t)'U' << 8) | (uint32_t)'N': return 6;
        case ((uint32_t)'J' << 16) | ((uint32_t)'U' << 8) | (uint32_t)'L': return 7;
        case ((uint32_t)'A' << 16) | ((uint32_t)'U' << 8) | (uint32_t)'G': return 8;
        case ((uint32_t)'S' << 16) | ((uint32_t)'E' << 8) | (uint32_t)'P': return 9;
        case ((uint32_t)'O' << 16) | ((uint32_t)'C' << 8) | (uint32_t)'T': return 10;
        case ((uint32_t)'N' << 16) | ((uint32_t)'O' << 8) | (uint32_t)'V': return 11;
        case ((uint32_t)'D' << 16) | ((uint32_t)'E' << 8) | (uint32_t)'C': return 12;
        default: return 0;
    }
}

int csort_cmp_month(const char *a, size_t alen, const char *b, size_t blen) {
    int ma = csort_parse_month(a, alen);
    int mb = csort_parse_month(b, blen);
    if (ma < mb) return -1;
    if (ma > mb) return 1;
    return 0;
}

// ---- Random sort (-R / --random-sort) via keyed SipHash-2-4-128 ----
AG_INLINE uint64_t sip_rotl64(uint64_t x, unsigned b) {
    return (x << b) | (x >> (64u - b));
}

#define CSORT_SIPROUND(v0, v1, v2, v3)                                                             \
    do {                                                                                           \
        (v0) += (v1);                                                                              \
        (v1) = sip_rotl64((v1), 13u);                                                              \
        (v1) ^= (v0);                                                                              \
        (v0) = sip_rotl64((v0), 32u);                                                              \
        (v2) += (v3);                                                                              \
        (v3) = sip_rotl64((v3), 16u);                                                              \
        (v3) ^= (v2);                                                                              \
        (v0) += (v3);                                                                              \
        (v3) = sip_rotl64((v3), 21u);                                                              \
        (v3) ^= (v0);                                                                              \
        (v2) += (v1);                                                                              \
        (v1) = sip_rotl64((v1), 17u);                                                              \
        (v1) ^= (v2);                                                                              \
        (v2) = sip_rotl64((v2), 32u);                                                              \
    } while (0)

static void siphash24_128(const uint64_t seed[2], const char *s, size_t len, uint32_t opts,
                          uint64_t *h0_out, uint64_t *h1_out) {
    uint64_t v0 = seed[0] ^ 0x736f6d6570736575ULL;
    uint64_t v1 = seed[1] ^ 0x646f72616e646f6dULL ^ 0xeeULL;
    uint64_t v2 = seed[0] ^ 0x6c7967656e657261ULL;
    uint64_t v3 = seed[1] ^ 0x7465646279746573ULL;

    bool fold = (opts & CSORT_OPT_FOLD) != 0;
    bool dict = (opts & CSORT_OPT_DICT) != 0;
    uint64_t b = 0ULL;

    if (AG_LIKELY(!fold && !dict)) {
        const unsigned char *p = (const unsigned char *)s;
        size_t blocks = len >> 3;
        for (size_t i = 0; i < blocks; ++i) {
            uint64_t m = 0;
            memcpy(&m, p + (i << 3), sizeof(m));
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
            m = __builtin_bswap64(m);
#endif
            v3 ^= m;
            CSORT_SIPROUND(v0, v1, v2, v3);
            CSORT_SIPROUND(v0, v1, v2, v3);
            v0 ^= m;
        }
        b = ((uint64_t)len & 0xffULL) << 56;
        const unsigned char *tail = p + (blocks << 3);
        switch (len & 7u) {
            case 7: b |= (uint64_t)tail[6] << 48; [[fallthrough]];
            case 6: b |= (uint64_t)tail[5] << 40; [[fallthrough]];
            case 5: b |= (uint64_t)tail[4] << 32; [[fallthrough]];
            case 4: b |= (uint64_t)tail[3] << 24; [[fallthrough]];
            case 3: b |= (uint64_t)tail[2] << 16; [[fallthrough]];
            case 2: b |= (uint64_t)tail[1] << 8; [[fallthrough]];
            case 1: b |= (uint64_t)tail[0]; break;
            default: break;
        }
    } else {
        uint64_t acc = 0ULL;
        size_t acc_bytes = 0;
        size_t norm_len = 0;
        for (size_t i = 0; i < len; ++i) {
            unsigned char c = (unsigned char)s[i];
            if (dict && !is_blank_byte(c) && !is_alnum_byte(c)) continue;
            if (fold) c = fold_upper(c);
            acc |= (uint64_t)c << (acc_bytes << 3);
            acc_bytes++;
            norm_len++;
            if (acc_bytes == 8u) {
                v3 ^= acc;
                CSORT_SIPROUND(v0, v1, v2, v3);
                CSORT_SIPROUND(v0, v1, v2, v3);
                v0 ^= acc;
                acc = 0ULL;
                acc_bytes = 0;
            }
        }
        b = (((uint64_t)norm_len & 0xffULL) << 56) | acc;
    }

    v3 ^= b;
    CSORT_SIPROUND(v0, v1, v2, v3);
    CSORT_SIPROUND(v0, v1, v2, v3);
    v0 ^= b;

    v2 ^= 0xeeULL;
    CSORT_SIPROUND(v0, v1, v2, v3);
    CSORT_SIPROUND(v0, v1, v2, v3);
    CSORT_SIPROUND(v0, v1, v2, v3);
    CSORT_SIPROUND(v0, v1, v2, v3);
    *h0_out = v0 ^ v1 ^ v2 ^ v3;

    v1 ^= 0xddULL;
    CSORT_SIPROUND(v0, v1, v2, v3);
    CSORT_SIPROUND(v0, v1, v2, v3);
    CSORT_SIPROUND(v0, v1, v2, v3);
    CSORT_SIPROUND(v0, v1, v2, v3);
    *h1_out = v0 ^ v1 ^ v2 ^ v3;
}

static int cmp_random(const csort_plan_t *plan, const char *a, size_t alen, const char *b,
                      size_t blen, uint32_t opts) {
    // Identical keys MUST compare equal so -R groups identical keys and works with -u / -s.
    if (AG_LIKELY((opts & (CSORT_OPT_FOLD | CSORT_OPT_DICT)) == 0u)) {
        if (alen == blen && (alen == 0u || memcmp(a, b, alen) == 0)) {
            return 0;
        }
    } else if (csort_cmp_text(a, alen, b, blen, opts) == 0) {
        return 0;
    }

    uint64_t ha0 = 0, ha1 = 0, hb0 = 0, hb1 = 0;
    siphash24_128(plan->rand_seed, a, alen, opts, &ha0, &ha1);
    siphash24_128(plan->rand_seed, b, blen, opts, &hb0, &hb1);
    if (ha0 != hb0) return (ha0 < hb0) ? -1 : 1;
    if (ha1 != hb1) return (ha1 < hb1) ? -1 : 1;
    return csort_cmp_text(a, alen, b, blen, opts);
}

static csort_fast_mode_t classify_opts_mode(uint32_t opts) {
    if ((opts & CSORT_OPT_VERSION) != 0) return CSORT_FAST_NONE;
    if ((opts & CSORT_OPT_GNUMERIC) != 0) return CSORT_FAST_GNUM;
    if ((opts & CSORT_OPT_HNUMERIC) != 0) return CSORT_FAST_HNUM;
    if ((opts & CSORT_OPT_NUMERIC) != 0) return CSORT_FAST_NUM;
    if ((opts & CSORT_OPT_MONTH) != 0) return CSORT_FAST_MONTH;
    if ((opts & CSORT_OPT_RANDOM) != 0) return CSORT_FAST_RANDOM;
    if ((opts & CSORT_OPT_DICT) != 0) return CSORT_FAST_DICT;
    return CSORT_FAST_LEX;
}

csort_fast_mode_t csort_key_fast_mode(const csort_plan_t *plan, size_t key_idx) {
    if (plan->cfg.key_count == 0u) {
        return (key_idx == 0u) ? plan->fast_mode : CSORT_FAST_NONE;
    }
    if (key_idx >= plan->cfg.key_count) return CSORT_FAST_NONE;
    return classify_opts_mode(plan->cfg.keys[key_idx].opts);
}

static uint64_t pack_slice_mode(const csort_plan_t *plan, csort_fast_mode_t mode, const char *kp,
                                size_t klen, uint32_t slice_opts, bool rev, bool *exact_out) {
    bool fold = (slice_opts & CSORT_OPT_FOLD) != 0;
    if (exact_out != nullptr) *exact_out = false;
    switch (mode) {
        case CSORT_FAST_LEX:
            return pack_lex_prefix(kp, klen, fold, rev);
        case CSORT_FAST_DICT:
            return pack_dict_prefix(kp, klen, fold, rev);
        case CSORT_FAST_NUM:
            return encode_dec_u64(kp, klen, false, rev, exact_out);
        case CSORT_FAST_GNUM:
            if (exact_out != nullptr) *exact_out = true;
            return encode_gnum_u64(kp, klen, rev);
        case CSORT_FAST_HNUM:
            return encode_dec_u64(kp, klen, true, rev, exact_out);
        case CSORT_FAST_MONTH: {
            if (exact_out != nullptr) *exact_out = true;
            uint64_t m = (uint64_t)csort_parse_month(kp, klen);
            return rev ? ~m : m;
        }
        case CSORT_FAST_RANDOM: {
            uint64_t h0 = 0, h1 = 0;
            siphash24_128(plan->rand_seed, kp, klen, slice_opts, &h0, &h1);
            return rev ? ~h0 : h0;
        }
        case CSORT_FAST_NONE:
        default:
            return 0ULL;
    }
}

uint64_t csort_pack_key0_ex(const csort_plan_t *plan, const char *line, size_t len,
                            bool *exact_out) {
    if (AG_LIKELY(plan->whole_line_lex)) {
        if (exact_out != nullptr) *exact_out = false;
        return pack_lex_prefix(line, len, false, plan->key0_reverse);
    }

    const char *kp = line;
    size_t klen = len;
    uint32_t k0_opts = plan->cfg.global_opts;
    if (!plan->whole_line_fast) {
        csort_extract_key(&plan->cfg, &plan->cfg.keys[0], line, len, &kp, &klen);
        k0_opts = plan->cfg.keys[0].opts;
    } else if (plan->key0_blanks) {
        while (klen > 0u && is_blank_byte((unsigned char)*kp)) {
            kp++;
            klen--;
        }
    }
    return pack_slice_mode(plan, plan->fast_mode, kp, klen, k0_opts, plan->key0_reverse, exact_out);
}

uint64_t csort_pack_key0(const csort_plan_t *plan, const char *line, size_t len) {
    return csort_pack_key0_ex(plan, line, len, nullptr);
}

uint64_t csort_pack_key_n_ex(const csort_plan_t *plan, size_t key_idx, const char *line,
                             size_t len, bool *exact_out) {
    if (key_idx == 0u) {
        return csort_pack_key0_ex(plan, line, len, exact_out);
    }
    if (key_idx >= plan->cfg.key_count) {
        if (exact_out != nullptr) *exact_out = false;
        return 0ULL;
    }
    const csort_key_t *k = &plan->cfg.keys[key_idx];
    const char *kp = nullptr;
    size_t klen = 0;
    csort_extract_key(&plan->cfg, k, line, len, &kp, &klen);
    csort_fast_mode_t mode = classify_opts_mode(k->opts);
    return pack_slice_mode(plan, mode, kp, klen, k->opts, (k->opts & CSORT_OPT_REVERSE) != 0,
                           exact_out);
}

uint64_t csort_pack_key_n(const csort_plan_t *plan, size_t key_idx, const char *line, size_t len) {
    return csort_pack_key_n_ex(plan, key_idx, line, len, nullptr);
}

uint64_t csort_pack_whole_lex_at(const char *line, size_t len, size_t depth, bool rev) {
    if (depth >= len) {
        return rev ? ~0ULL : 0ULL;
    }
    return pack_lex_prefix(line + depth, len - depth, false, rev);
}

uint64_t csort_pack_key0_prefix(const csort_plan_t *plan, const char *line, size_t len,
                                const char *ref_prefix, size_t prefix_len, bool *prefix_ok) {
    const char *kp = line;
    size_t klen = len;
    if (!plan->whole_line_fast) {
        csort_extract_key(&plan->cfg, &plan->cfg.keys[0], line, len, &kp, &klen);
    } else if (plan->key0_blanks) {
        while (klen > 0u && is_blank_byte((unsigned char)*kp)) {
            kp++;
            klen--;
        }
    }
    if (AG_LIKELY(*prefix_ok && klen >= prefix_len &&
                  (prefix_len == 0u || memcmp(kp, ref_prefix, prefix_len) == 0))) {
        return pack_lex_prefix(kp + prefix_len, klen - prefix_len, false, plan->key0_reverse);
    }
    *prefix_ok = false;
    return 0ULL;
}

uint64_t csort_pack_compound(const csort_plan_t *plan, const csort_compound_t *cp,
                             const char *line, size_t len, bool *ok, bool *k1_exact_out) {
    if (AG_UNLIKELY(!*ok)) {
        if (k1_exact_out != nullptr) *k1_exact_out = false;
        return 0ULL;
    }

    const char *kp0 = nullptr;
    size_t k0_len = 0;
    const char *kp1 = nullptr;
    size_t k1_len = 0;

    if (AG_LIKELY(cp->fast_sep_pair)) {
        const csort_cfg_t *cfg = &plan->cfg;
        const csort_key_t *k0 = &cfg->keys[0];
        const csort_key_t *k1 = &cfg->keys[1];
        unsigned char sep = cfg->sep;
        size_t pos = 0;
        size_t f = 1u;
        while (f < k0->start_field && pos < len) {
            size_t next = find_sep_pos(line, pos, len, sep);
            if (next >= len) {
                pos = len;
                break;
            }
            pos = next + 1u;
            f++;
        }
        size_t k0_end = len;
        if (f == k0->start_field) {
            k0_end = find_sep_pos(line, pos, len, sep);
            kp0 = line + pos;
            k0_len = k0_end - pos;
        } else {
            kp0 = line + len;
            k0_len = 0u;
        }

        pos = (k0_end < len) ? (k0_end + 1u) : len;
        f = k0->start_field + 1u;
        while (f < k1->start_field && pos < len) {
            size_t next = find_sep_pos(line, pos, len, sep);
            if (next >= len) {
                pos = len;
                break;
            }
            pos = next + 1u;
            f++;
        }
        if (f == k1->start_field) {
            size_t k1_end = find_sep_pos(line, pos, len, sep);
            kp1 = line + pos;
            k1_len = k1_end - pos;
        } else {
            kp1 = line + len;
            k1_len = 0u;
        }
    } else {
        csort_extract_key(&plan->cfg, &plan->cfg.keys[0], line, len, &kp0, &k0_len);
        csort_extract_key(&plan->cfg, &plan->cfg.keys[1], line, len, &kp1, &k1_len);
    }

    size_t pfx = cp->k0_prefix;
    if (AG_UNLIKELY(k0_len < pfx || (pfx > 0u && memcmp(kp0, cp->k0_ref, pfx) != 0))) {
        *ok = false;
        if (k1_exact_out != nullptr) *k1_exact_out = false;
        return 0ULL;
    }

    size_t rem0 = k0_len - pfx;
    if (AG_UNLIKELY(rem0 > cp->k0_bytes)) {
        *ok = false;
        if (k1_exact_out != nullptr) *k1_exact_out = false;
        return 0ULL;
    }

    uint64_t k0_part = 0ULL;
    const unsigned char *u0 = (const unsigned char *)(kp0 + pfx);
    for (size_t i = 0; i < rem0; ++i) {
        unsigned char c = u0[i];
        if (AG_UNLIKELY(c == 0u)) {
            *ok = false;
            if (k1_exact_out != nullptr) *k1_exact_out = false;
            return 0ULL;
        }
        k0_part |= (uint64_t)c << (56u - (i << 3));
    }
    size_t k1_bits = cp->k1_bits;
    uint64_t k1_mask = (1ULL << k1_bits) - 1ULL;
    if (cp->k0_rev) {
        k0_part = (~k0_part) & ~k1_mask;
    }

    uint64_t k1_part = 0ULL;
    if (cp->k1_mode == CSORT_FAST_NUM) {
        k1_part = encode_dec_nbits(kp1, k1_len, k1_bits, cp->k1_rev, k1_exact_out);
    } else {
        // CSORT_FAST_LEX: pack top (8 - k0_bytes) bytes into bottom k1_bits
        size_t k1_bytes = 8u - cp->k0_bytes;
        size_t take = (k1_len < k1_bytes) ? k1_len : k1_bytes;
        const unsigned char *u1 = (const unsigned char *)kp1;
        if (cp->k1_fold) {
            for (size_t i = 0; i < take; ++i) {
                k1_part |= (uint64_t)fold_upper(u1[i]) << (k1_bits - 8u - (i << 3));
            }
        } else {
            for (size_t i = 0; i < take; ++i) {
                k1_part |= (uint64_t)u1[i] << (k1_bits - 8u - (i << 3));
            }
        }
        if (cp->k1_rev) {
            k1_part = (~k1_part) & k1_mask;
        }
        if (k1_exact_out != nullptr) *k1_exact_out = false;
    }

    return k0_part | (k1_part & k1_mask);
}

bool csort_check_lex_and_pack_next(const csort_plan_t *plan, size_t cur_key_idx, size_t ref_len,
                                   const char *line, size_t len, uint64_t *next_key_out,
                                   bool *next_exact_out) {
    const csort_cfg_t *cfg = &plan->cfg;
    const csort_key_t *k0 = &cfg->keys[cur_key_idx];
    const csort_key_t *k1 = &cfg->keys[cur_key_idx + 1u];

    // Fast path: single-char separator, simple single-field keys with k1 after k0
    if (AG_LIKELY(cfg->has_sep && k0->end_field == k0->start_field && k0->end_char == 0u &&
                  k0->start_char == 1u && !k0->skip_blanks_start &&
                  k1->start_field > k0->end_field && k1->end_field == k1->start_field &&
                  k1->end_char == 0u && k1->start_char == 1u && !k1->skip_blanks_start)) {
        unsigned char sep = cfg->sep;
        size_t pos = 0;
        size_t f = 1u;
        while (f < k0->start_field && pos < len) {
            size_t next = find_sep_pos(line, pos, len, sep);
            if (next >= len) {
                pos = len;
                break;
            }
            pos = next + 1u;
            f++;
        }
        size_t k0_len = 0;
        size_t k0_end = len;
        if (f == k0->start_field) {
            k0_end = find_sep_pos(line, pos, len, sep);
            k0_len = k0_end - pos;
        }
        if (AG_UNLIKELY(k0_len != ref_len)) {
            return false;
        }

        // Continue scanning forward from k0_end to k1->start_field!
        pos = (k0_end < len) ? (k0_end + 1u) : len;
        f = k0->start_field + 1u;
        while (f < k1->start_field && pos < len) {
            size_t next = find_sep_pos(line, pos, len, sep);
            if (next >= len) {
                pos = len;
                break;
            }
            pos = next + 1u;
            f++;
        }
        const char *kp1 = line + len;
        size_t k1_len = 0;
        if (f == k1->start_field) {
            size_t k1_end = find_sep_pos(line, pos, len, sep);
            kp1 = line + pos;
            k1_len = k1_end - pos;
        }
        csort_fast_mode_t mode = classify_opts_mode(k1->opts);
        *next_key_out = pack_slice_mode(plan, mode, kp1, k1_len, k1->opts,
                                        (k1->opts & CSORT_OPT_REVERSE) != 0, next_exact_out);
        return true;
    }

    // General path
    const char *kp0 = nullptr;
    size_t k0_len = 0;
    csort_extract_key(cfg, k0, line, len, &kp0, &k0_len);
    if (k0_len != ref_len) {
        return false;
    }
    *next_key_out = csort_pack_key_n_ex(plan, cur_key_idx + 1u, line, len, next_exact_out);
    return true;
}

uint64_t csort_pack_lex_at(const csort_plan_t *plan, size_t key_idx, const char *line, size_t len,
                           size_t depth, bool *has_more) {
    const char *kp = line;
    size_t klen = len;
    bool fold = plan->key0_fold;
    bool rev = plan->key0_reverse;
    if (AG_UNLIKELY(!plan->whole_line_lex || key_idx > 0u)) {
        if (!plan->whole_line_fast) {
            const csort_key_t *k = &plan->cfg.keys[key_idx];
            csort_extract_key(&plan->cfg, k, line, len, &kp, &klen);
            fold = (k->opts & CSORT_OPT_FOLD) != 0;
            rev = (k->opts & CSORT_OPT_REVERSE) != 0;
        } else if (plan->key0_blanks) {
            while (klen > 0u && is_blank_byte((unsigned char)*kp)) {
                kp++;
                klen--;
            }
        }
    }
    if (depth >= klen) {
        return rev ? ~0ULL : 0ULL;
    }
    *has_more = true;
    return pack_lex_prefix(kp + depth, klen - depth, fold, rev);
}

static int cmp_single_slice(const csort_plan_t *plan, const char *a, size_t alen, const char *b,
                            size_t blen, uint32_t opts);

int csort_cmp_key_n(const csort_plan_t *plan, size_t key_idx, const char *a, size_t alen,
                    const char *b, size_t blen) {
    if (plan->cfg.key_count == 0u) {
        return csort_cmp_keys(plan, a, alen, b, blen);
    }
    const csort_key_t *k = &plan->cfg.keys[key_idx];
    const char *ap = nullptr;
    const char *bp = nullptr;
    size_t al = 0;
    size_t bl = 0;
    csort_extract_key(&plan->cfg, k, a, alen, &ap, &al);
    csort_extract_key(&plan->cfg, k, b, blen, &bp, &bl);
    return cmp_single_slice(plan, ap, al, bp, bl, k->opts);
}

static int cmp_version_opts(const char *a, size_t alen, const char *b, size_t blen, uint32_t opts) {
    if (AG_LIKELY((opts & (CSORT_OPT_FOLD | CSORT_OPT_DICT)) == 0u)) {
        return csort_cmp_version(a, alen, b, blen);
    }

    bool fold = (opts & CSORT_OPT_FOLD) != 0u;
    bool dict = (opts & CSORT_OPT_DICT) != 0u;

    char sa[256];
    char sb[256];
    char *pa = (alen <= sizeof(sa)) ? sa : (char *)malloc(alen);
    char *pb = (blen <= sizeof(sb)) ? sb : (char *)malloc(blen);
    if (AG_UNLIKELY((alen > 0u && pa == nullptr) || (blen > 0u && pb == nullptr))) {
        if (pa != sa) free(pa);
        if (pb != sb) free(pb);
        return csort_cmp_version(a, alen, b, blen);
    }

    size_t na = 0;
    for (size_t i = 0; i < alen; ++i) {
        unsigned char c = (unsigned char)a[i];
        if (dict && !is_blank_byte(c) && !is_alnum_byte(c)) continue;
        if (fold) c = fold_upper(c);
        pa[na++] = (char)c;
    }

    size_t nb = 0;
    for (size_t i = 0; i < blen; ++i) {
        unsigned char c = (unsigned char)b[i];
        if (dict && !is_blank_byte(c) && !is_alnum_byte(c)) continue;
        if (fold) c = fold_upper(c);
        pb[nb++] = (char)c;
    }

    int cmp = csort_cmp_version(pa, na, pb, nb);
    if (pa != sa) free(pa);
    if (pb != sb) free(pb);
    return cmp;
}

static int cmp_single_slice(const csort_plan_t *plan, const char *a, size_t alen, const char *b,
                            size_t blen, uint32_t opts) {
    int cmp = 0;
    if ((opts & CSORT_OPT_VERSION) != 0) {
        cmp = cmp_version_opts(a, alen, b, blen, opts);
    } else if ((opts & CSORT_OPT_GNUMERIC) != 0) {
        cmp = csort_cmp_gnumeric(a, alen, b, blen);
    } else if ((opts & CSORT_OPT_HNUMERIC) != 0) {
        cmp = csort_cmp_human(a, alen, b, blen);
    } else if ((opts & CSORT_OPT_NUMERIC) != 0) {
        cmp = csort_cmp_numeric(a, alen, b, blen);
    } else if ((opts & CSORT_OPT_MONTH) != 0) {
        cmp = csort_cmp_month(a, alen, b, blen);
    } else if ((opts & CSORT_OPT_RANDOM) != 0) {
        cmp = cmp_random(plan, a, alen, b, blen, opts);
    } else {
        cmp = csort_cmp_text(a, alen, b, blen, opts);
    }
    return ((opts & CSORT_OPT_REVERSE) != 0) ? -cmp : cmp;
}

int csort_cmp_keys(const csort_plan_t *plan, const char *a, size_t alen, const char *b,
                   size_t blen) {
    if (plan->cfg.key_count == 0u) {
        const char *ap = a;
        const char *bp = b;
        size_t al = alen;
        size_t bl = blen;
        if ((plan->cfg.global_opts & CSORT_OPT_BLANKS) != 0) {
            while (al > 0u && is_blank_byte((unsigned char)*ap)) {
                ap++;
                al--;
            }
            while (bl > 0u && is_blank_byte((unsigned char)*bp)) {
                bp++;
                bl--;
            }
        }
        return cmp_single_slice(plan, ap, al, bp, bl, plan->cfg.global_opts);
    }

    for (size_t i = 0; i < plan->cfg.key_count; ++i) {
        const csort_key_t *k = &plan->cfg.keys[i];
        const char *ap = nullptr;
        const char *bp = nullptr;
        size_t al = 0;
        size_t bl = 0;
        csort_extract_key(&plan->cfg, k, a, alen, &ap, &al);
        csort_extract_key(&plan->cfg, k, b, blen, &bp, &bl);
        int c = cmp_single_slice(plan, ap, al, bp, bl, k->opts);
        if (c != 0) return c;
    }
    return 0;
}

int csort_cmp_last_resort_at(const csort_plan_t *plan, const char *a, size_t alen, const char *b,
                             size_t blen, size_t skip) {
    if (skip > alen || skip > blen) skip = 0u;
    size_t ra = alen - skip;
    size_t rb = blen - skip;
    size_t m = (ra < rb) ? ra : rb;
    int c = 0;
    if (m > 0u) {
        c = memcmp(a + skip, b + skip, m);
        if (c != 0) c = (c < 0) ? -1 : 1;
    }
    if (c == 0 && ra != rb) {
        c = (ra < rb) ? -1 : 1;
    }
    return ((plan->cfg.global_opts & CSORT_OPT_REVERSE) != 0) ? -c : c;
}

AG_INLINE int cmp_last_resort(const csort_plan_t *plan, const char *a, size_t alen, const char *b,
                              size_t blen) {
    return csort_cmp_last_resort_at(plan, a, alen, b, blen, 0u);
}

int csort_cmp_lines(const csort_plan_t *plan, const char *a, size_t alen, const char *b,
                    size_t blen) {
    int c = csort_cmp_keys(plan, a, alen, b, blen);
    if (c != 0 || plan->no_last_resort) {
        return c;
    }
    return cmp_last_resort(plan, a, alen, b, blen);
}

int csort_cmp_lines_tie(const csort_plan_t *plan, const char *a, size_t alen, const char *b,
                        size_t blen, size_t depth, size_t key_idx, bool cur_key_exact) {
    if (AG_LIKELY(plan->whole_line_lex)) {
        size_t skip = (depth > 0u && alen >= depth && blen >= depth) ? depth : 0u;
        size_t ra = alen - skip;
        size_t rb = blen - skip;
        size_t m = (ra < rb) ? ra : rb;
        int c = 0;
        if (m > 0u) {
            c = memcmp(a + skip, b + skip, m);
            if (c != 0) c = (c < 0) ? -1 : 1;
        }
        if (c == 0 && ra != rb) {
            c = (ra < rb) ? -1 : 1;
        }
        return plan->key0_reverse ? -c : c;
    }
    if (plan->cfg.key_count == 0u) {
        if (cur_key_exact || plan->key0_exact_u64) {
            if (plan->no_last_resort) return 0;
            return cmp_last_resort(plan, a, alen, b, blen);
        }
        return csort_cmp_lines(plan, a, alen, b, blen);
    }

    // Keys 0 .. key_idx - 1 are already proven equal; if cur_key_exact is true, key_idx is too!
    size_t start_k = cur_key_exact ? (key_idx + 1u) : key_idx;
    for (size_t i = start_k; i < plan->cfg.key_count; ++i) {
        const csort_key_t *k = &plan->cfg.keys[i];
        const char *ap = nullptr;
        const char *bp = nullptr;
        size_t al = 0;
        size_t bl = 0;
        csort_extract_key(&plan->cfg, k, a, alen, &ap, &al);
        csort_extract_key(&plan->cfg, k, b, blen, &bp, &bl);
        int c = cmp_single_slice(plan, ap, al, bp, bl, k->opts);
        if (c != 0) return c;
    }
    if (plan->no_last_resort) return 0;
    return cmp_last_resort(plan, a, alen, b, blen);
}
