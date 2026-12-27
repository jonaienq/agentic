#include "cache.h"
#include "cli.h"
#include "common.h"
#include "ignore.h"
#include "output.h"
#include "pattern.h"
#include "search.h"
#include "simd.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#ifndef MAP_ANONYMOUS
#define MAP_ANONYMOUS MAP_ANON
#endif

static uint64_t g_checks = 0;
static uint64_t g_fails = 0;

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        g_checks++;                                                                                \
        if (!(cond)) {                                                                             \
            g_fails++;                                                                             \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                        \
        }                                                                                          \
    } while (0)

static void test_simd_memchr_and_nl(void) {
    char buf[512];
    for (size_t i = 0; i < sizeof(buf); ++i) {
        buf[i] = (char)('a' + (i % 26));
    }

    static const size_t lens[] = {0,  1,  7,  15, 16, 17, 31, 32,  33,
                                  63, 64, 65, 127, 128, 129, 257, 511};
    for (size_t li = 0; li < sizeof(lens) / sizeof(lens[0]); ++li) {
        size_t n = lens[li];
        CHECK(crg_simd_memchr(buf, '\n', n) == nullptr);
        CHECK(crg_simd_memrchr(buf, '\n', n) == nullptr);
        CHECK(crg_simd_memchr2(buf, '\n', '\0', n) == nullptr);
        CHECK(crg_simd_count_nl(buf, n) == 0);

        if (n > 0) {
            size_t pos[] = {0, n / 2, n - 1};
            for (size_t pi = 0; pi < 3; ++pi) {
                size_t p = pos[pi];
                char saved = buf[p];
                buf[p] = '\n';
                CHECK(crg_simd_memchr(buf, '\n', n) == buf + p);
                CHECK(crg_simd_memrchr(buf, '\n', n) == buf + p);
                CHECK(crg_simd_memchr2(buf, '\0', '\n', n) == buf + p);
                CHECK(crg_simd_count_nl(buf, n) == 1);
                buf[p] = saved;
            }
        }
    }

    // Large multi-batch newline count (> 255 * 16 = 4080 bytes to stress NEON batch flush)
    size_t big_n = 20000;
    char *big = (char *)malloc(big_n);
    CHECK(big != nullptr);
    size_t expected_nl = 0;
    for (size_t i = 0; i < big_n; ++i) {
        if ((i % 7) == 0) {
            big[i] = '\n';
            expected_nl++;
        } else {
            big[i] = 'x';
        }
    }
    CHECK(crg_simd_count_nl(big, big_n) == expected_nl);
    free(big);
}

static void test_simd_lit_finder(void) {
    char hay[400];
    memset(hay, 'a', sizeof(hay));
    memcpy(hay + 17, "Needle_XYZ_123", 14);
    memcpy(hay + 260, "needle_xyz_123", 14);

    crg_lit_finder_t f_exact;
    crg_lit_finder_init(&f_exact, "Needle_XYZ_123", 14, false);
    CHECK(crg_simd_find_lit(&f_exact, hay, sizeof(hay)) == hay + 17);
    CHECK(crg_simd_find_lit(&f_exact, hay + 18, sizeof(hay) - 18) == nullptr);

    crg_lit_finder_t f_ci;
    crg_lit_finder_init(&f_ci, "needle_xyz_123", 14, true);
    CHECK(crg_simd_find_lit(&f_ci, hay, sizeof(hay)) == hay + 17);
    CHECK(crg_simd_find_lit(&f_ci, hay + 18, sizeof(hay) - 18) == hay + 260);

    // 1-byte needles (exact & CI)
    crg_lit_finder_t f1;
    crg_lit_finder_init(&f1, "z", 1, true);
    CHECK(crg_simd_find_lit(&f1, hay, sizeof(hay)) == hay + 26); // 'Z' in Needle_XYZ_123

    // Boundary positions 0..130
    static const size_t offsets[] = {0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129};
    for (size_t oi = 0; oi < sizeof(offsets) / sizeof(offsets[0]); ++oi) {
        memset(hay, '.', sizeof(hay));
        memcpy(hay + offsets[oi], "QuIxOtIc", 8);
        crg_lit_finder_t fq;
        crg_lit_finder_init(&fq, "quixotic", 8, true);
        CHECK(crg_simd_find_lit(&fq, hay, sizeof(hay)) == hay + offsets[oi]);
    }
}

static void test_simd_teddy(void) {
    const char *pats[] = {"alpha", "beta", "gamma", "delta", "epsilon", "zeta", "omega", "theta"};
    size_t lens[8];
    for (size_t i = 0; i < 8; ++i) {
        lens[i] = strlen(pats[i]);
    }

    crg_teddy_t td;
    CHECK(crg_teddy_init(&td, pats, lens, 8, false));

    char hay[320];
    memset(hay, '_', sizeof(hay));
    memcpy(hay + 70, "delta", 5);
    memcpy(hay + 150, "omega", 5);

    size_t s = 0, e = 0;
    CHECK(crg_teddy_find(&td, hay, sizeof(hay), &s, &e));
    CHECK(s == 70 && e == 75);

    CHECK(crg_teddy_find(&td, hay + 75, sizeof(hay) - 75, &s, &e));
    CHECK(s == 75 && e == 80); // 75 + 75 = 150

    CHECK(!crg_teddy_find(&td, hay + 155, sizeof(hay) - 155, &s, &e));

    // Case-insensitive Teddy
    crg_teddy_t td_ci;
    CHECK(crg_teddy_init(&td_ci, pats, lens, 8, true));
    memset(hay, '_', sizeof(hay));
    memcpy(hay + 64, "GaMmA", 5);
    CHECK(crg_teddy_find(&td_ci, hay, sizeof(hay), &s, &e));
    CHECK(s == 64 && e == 69);

    // Earliest match guarantee when two patterns appear in same 16-byte chunk
    memset(hay, '_', sizeof(hay));
    memcpy(hay + 3, "zeta", 4);
    memcpy(hay + 9, "alpha", 5);
    CHECK(crg_teddy_find(&td, hay, sizeof(hay), &s, &e));
    CHECK(s == 3 && e == 7);

    // 3-byte fingerprint active for 8-bucket Teddy (min_len >= 3 && count >= 4)
    CHECK(td.fp_len == 3 && !td.fat);

    // 16-bucket Fat Teddy (20 patterns, exact & CI, 3-byte fingerprint)
    const char *fat_pats[] = {
        "cat",     "dog",      "bird",     "fish",    "lion",    "tiger",   "bear",   "wolf",
        "category","doghouse", "falcon",   "shark",   "whale",   "cobra",   "viper",  "eagle",
        "panther", "cheetah",  "elephant", "giraffe",
    };
    size_t fat_lens[20];
    for (size_t i = 0; i < 20; ++i) {
        fat_lens[i] = strlen(fat_pats[i]);
    }
    crg_teddy_t fat_td;
    CHECK(crg_teddy_init(&fat_td, fat_pats, fat_lens, 20, false));
    CHECK(fat_td.fat && fat_td.fp_len == 3);

    // Longest-tiebreak across low bucket (0: "cat") and high bucket (8: "category")
    static const size_t fat_offs[] = {0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128};
    for (size_t oi = 0; oi < sizeof(fat_offs) / sizeof(fat_offs[0]); ++oi) {
        memset(hay, '.', sizeof(hay));
        memcpy(hay + fat_offs[oi], "category", 8);
        CHECK(crg_teddy_find(&fat_td, hay, sizeof(hay), &s, &e));
        CHECK(s == fat_offs[oi] && e == fat_offs[oi] + 8);
    }

    // Earliest-match across high bucket (19: "giraffe") before low bucket (0: "cat") in same 16B
    memset(hay, '.', sizeof(hay));
    memcpy(hay + 65, "giraffe", 7);
    memcpy(hay + 74, "cat", 3);
    CHECK(crg_teddy_find(&fat_td, hay, sizeof(hay), &s, &e));
    CHECK(s == 65 && e == 72);

    // Case-insensitive Fat Teddy matching high-bucket pattern
    crg_teddy_t fat_ci;
    CHECK(crg_teddy_init(&fat_ci, fat_pats, fat_lens, 20, true));
    CHECK(fat_ci.fat && fat_ci.fp_len == 3);
    memset(hay, '.', sizeof(hay));
    memcpy(hay + 97, "ElEpHaNt", 8);
    CHECK(crg_teddy_find(&fat_ci, hay, sizeof(hay), &s, &e));
    CHECK(s == 97 && e == 105);

    // Fat Teddy with 1-byte and 2-byte fingerprints (min_len == 1, min_len == 2)
    const char *short_pats[12] = {"a", "b1", "c2", "d3", "e4", "f5",
                                  "g6", "h7", "i8", "j9", "k0", "z9"};
    size_t short_lens[12];
    for (size_t i = 0; i < 12; ++i) {
        short_lens[i] = strlen(short_pats[i]);
    }
    crg_teddy_t fat_fp1;
    CHECK(crg_teddy_init(&fat_fp1, short_pats, short_lens, 12, false));
    CHECK(fat_fp1.fat && fat_fp1.fp_len == 1);
    memset(hay, '_', sizeof(hay));
    memcpy(hay + 100, "z9", 2);
    CHECK(crg_teddy_find(&fat_fp1, hay, sizeof(hay), &s, &e));
    CHECK(s == 100 && e == 102);

    short_pats[0] = "a0";
    short_lens[0] = 2;
    crg_teddy_t fat_fp2;
    CHECK(crg_teddy_init(&fat_fp2, short_pats, short_lens, 12, false));
    CHECK(fat_fp2.fat && fat_fp2.fp_len == 2);
    CHECK(crg_teddy_find(&fat_fp2, hay, sizeof(hay), &s, &e));
    CHECK(s == 100 && e == 102);
}

static void test_simd_class_lit_and_set(void) {
    // 1. CRG_CC_DIGIT + '-' (rejects ->, --, foo-bar, -1, -flag; matches 2026-)
    crg_class_lit_t cl_date;
    crg_class_lit_init(&cl_date, CRG_CC_DIGIT, '-', true, false, false);

    const char *neg = "ptr->field --flag foo-bar -1 -0 -99 a-b\n"
                      "another -> arrow -- double-dash -flag end";
    CHECK(crg_simd_find_class_lit(&cl_date, neg, strlen(neg)) == nullptr);

    char hay[320];
    static const size_t offsets[] = {0, 1, 14, 15, 16, 17, 30, 31, 32, 33, 62, 63, 64, 65, 127, 128};
    for (size_t oi = 0; oi < sizeof(offsets) / sizeof(offsets[0]); ++oi) {
        memset(hay, '-', sizeof(hay));
        for (size_t k = 0; k < sizeof(hay); k += 3) {
            hay[k] = 'a';
        }
        hay[offsets[oi]] = '7';
        hay[offsets[oi] + 1] = '-';
        const char *hit = crg_simd_find_class_lit(&cl_date, hay, sizeof(hay));
        CHECK(hit == hay + offsets[oi]);
    }

    // 2. 'f' (CI) + CRG_CC_SPACE (lit_is_second = false)
    crg_class_lit_t cl_sp;
    crg_class_lit_init(&cl_sp, CRG_CC_SPACE, 'f', false, true, false);
    const char *s1 = "foo bar FOO baz F\tqux";
    CHECK(crg_simd_find_class_lit(&cl_sp, s1, strlen(s1)) == s1 + 16);

    // 3. CRG_CC_WORD, CRG_CC_ALPHA, CRG_CC_UPPER, CRG_CC_LOWER, CRG_CC_RANGE, CRG_CC_LUT
    crg_class_lit_t cl_word;
    crg_class_lit_init(&cl_word, CRG_CC_WORD, ':', true, false, false);
    const char *s2 = "  :: !! -- _ok:val";
    CHECK(crg_simd_find_class_lit(&cl_word, s2, strlen(s2)) == s2 + 13); // "k:"

    crg_class_lit_t cl_hex;
    crg_class_lit_init_range(&cl_hex, 'a', 'f', ':', true, false, false);
    const char *s3 = "g: h: 0: z: c:ok";
    CHECK(crg_simd_find_class_lit(&cl_hex, s3, strlen(s3)) == s3 + 12); // "c:"

    uint8_t bmp[16] = {0};
    bmp['_' >> 3] |= (uint8_t)(1u << ('_' & 7));
    bmp['x' >> 3] |= (uint8_t)(1u << ('x' & 7));
    crg_class_lit_t cl_lut;
    crg_class_lit_init_ascii_set(&cl_lut, bmp, '(', true, false, false);
    const char *s4 = "foo( bar( baz_( qux(";
    CHECK(crg_simd_find_class_lit(&cl_lut, s4, strlen(s4)) == s4 + 13); // "_("

    // 4. allow_non_ascii UTF-8 soundness
    crg_class_lit_t cl_na;
    crg_class_lit_init(&cl_na, CRG_CC_DIGIT, '-', true, false, true);
    const char *s_utf = "abc\xD9\xA0-def"; // Arabic-Indic digit 0 + '-'
    CHECK(crg_simd_find_class_lit(&cl_date, s_utf, strlen(s_utf)) == nullptr);
    CHECK(crg_simd_find_class_lit(&cl_na, s_utf, strlen(s_utf)) == s_utf + 4);

    // 5. crg_simd_memchr_set
    const uint8_t set6[] = {'!', '@', '#', '$', '%', '^'};
    memset(hay, 'z', sizeof(hay));
    hay[137] = '$';
    CHECK(crg_simd_memchr_set(hay, set6, sizeof(set6), sizeof(hay)) == hay + 137);
    CHECK(crg_simd_memchr_set(hay, set6, sizeof(set6), 137) == nullptr);
}

static void test_pattern_tiers(void) {
    char err[256];

    // 1. Literal tier
    {
        const char *ps[] = {"hello_world"};
        crg_pattern_opts_t opts = {.patterns = ps, .pattern_count = 1, .case_mode = CRG_CASE_SENSITIVE};
        crg_pattern_t *p = crg_pattern_compile(&opts, err, sizeof(err));
        CHECK(p != nullptr);
        CHECK(crg_pattern_kind(p) == CRG_PAT_LITERAL);
        crg_pat_scratch_t *sc = crg_pat_scratch_new(p);
        const char *txt = "line1\nfoo hello_world bar\nline3\n";
        crg_match_span_t sp = {0};
        CHECK(crg_pattern_find_next(p, sc, txt, strlen(txt), 0, &sp));
        CHECK(sp.start == 10 && sp.end == 21);
        CHECK(!crg_pattern_find_next(p, sc, txt, strlen(txt), sp.end, &sp));
        crg_pat_scratch_free(sc);
        crg_pattern_destroy(p);
    }

    // 2. Word-boundary literal
    {
        const char *ps[] = {"foo"};
        crg_pattern_opts_t opts = {
            .patterns = ps, .pattern_count = 1, .case_mode = CRG_CASE_SENSITIVE, .word_regexp = true};
        crg_pattern_t *p = crg_pattern_compile(&opts, err, sizeof(err));
        CHECK(p != nullptr);
        crg_pat_scratch_t *sc = crg_pat_scratch_new(p);
        const char *txt = "foobar barfoo foo_bar (foo)!\n";
        crg_match_span_t sp = {0};
        CHECK(crg_pattern_find_next(p, sc, txt, strlen(txt), 0, &sp));
        CHECK(sp.start == 23 && sp.end == 26);
        crg_pat_scratch_free(sc);
        crg_pattern_destroy(p);
    }

    // 3. Teddy alternation tier
    {
        const char *ps[] = {"alpha|beta|gamma"};
        crg_pattern_opts_t opts = {.patterns = ps, .pattern_count = 1, .case_mode = CRG_CASE_SENSITIVE};
        crg_pattern_t *p = crg_pattern_compile(&opts, err, sizeof(err));
        CHECK(p != nullptr);
        CHECK(crg_pattern_kind(p) == CRG_PAT_TEDDY);
        crg_pat_scratch_t *sc = crg_pat_scratch_new(p);
        const char *txt = "none\nhere is beta and gamma\n";
        crg_match_span_t sp = {0};
        CHECK(crg_pattern_find_next(p, sc, txt, strlen(txt), 0, &sp));
        CHECK(sp.start == 13 && sp.end == 17);
        CHECK(crg_pattern_find_next(p, sc, txt, strlen(txt), sp.end, &sp));
        CHECK(sp.start == 22 && sp.end == 27);
        crg_pat_scratch_free(sc);
        crg_pattern_destroy(p);
    }

    // 4. Regex with literal prefilter & capture replacement
    {
        const char *ps[] = {"fn\\s+([a-z_]+)"};
        crg_pattern_opts_t opts = {.patterns = ps, .pattern_count = 1, .case_mode = CRG_CASE_SENSITIVE};
        crg_pattern_t *p = crg_pattern_compile(&opts, err, sizeof(err));
        CHECK(p != nullptr);
        crg_pat_scratch_t *sc = crg_pat_scratch_new(p);
        const char *txt = "let x = 1;\npub fn  parse_cli() {}\n";
        crg_match_span_t sp = {0};
        CHECK(crg_pattern_find_next(p, sc, txt, strlen(txt), 0, &sp));
        CHECK(sp.start == 15 && sp.end == 28);

        char *dst = nullptr;
        size_t dlen = 0, dcap = 0;
        const char *line = "pub fn  parse_cli() {}";
        CHECK(crg_pattern_replace_line(p, sc, line, strlen(line), "func:$1", 7, &dst, &dlen, &dcap));
        CHECK(dlen == strlen("pub func:parse_cli() {}"));
        CHECK(memcmp(dst, "pub func:parse_cli() {}", dlen) == 0);
        free(dst);

        crg_pat_scratch_free(sc);
        crg_pattern_destroy(p);
    }

    // 5. Single-byte rare literal prefilter vs common-byte rejection
    {
        const char *ps[] = {"\\b[0-9]{4}-[0-9]{2}-[0-9]{2}\\b"};
        crg_pattern_opts_t opts = {.patterns = ps, .pattern_count = 1, .case_mode = CRG_CASE_SENSITIVE};
        crg_pattern_t *p = crg_pattern_compile(&opts, err, sizeof(err));
        CHECK(p != nullptr);
        CHECK(crg_pattern_kind(p) == CRG_PAT_REGEX_PREFILTER);
        crg_pat_scratch_t *sc = crg_pat_scratch_new(p);
        const char *txt = "no date here\ncreated 2026-12-23 ok\n";
        crg_match_span_t sp = {0};
        CHECK(crg_pattern_find_next(p, sc, txt, strlen(txt), 0, &sp));
        CHECK(sp.start == 21 && sp.end == 31);
        crg_pat_scratch_free(sc);
        crg_pattern_destroy(p);
    }
    {
        // Space-only mandatory 1-byte literal should NOT become a line-by-line prefilter
        const char *ps[] = {"\\w+ \\w+"};
        crg_pattern_opts_t opts = {.patterns = ps, .pattern_count = 1, .case_mode = CRG_CASE_SENSITIVE};
        crg_pattern_t *p = crg_pattern_compile(&opts, err, sizeof(err));
        CHECK(p != nullptr);
        CHECK(crg_pattern_kind(p) == CRG_PAT_REGEX);
        crg_pattern_destroy(p);
    }

    // 6. Unicode \w default vs --no-unicode
    {
        const char *ps[] = {"\\b\\w+\\b"};
        const char *utf8_txt = "caf\xC3\xA9"; // "café"
        crg_pattern_opts_t opts_u = {.patterns = ps, .pattern_count = 1, .case_mode = CRG_CASE_SENSITIVE};
        crg_pattern_t *pu = crg_pattern_compile(&opts_u, err, sizeof(err));
        CHECK(pu != nullptr);
        crg_pat_scratch_t *scu = crg_pat_scratch_new(pu);
        crg_match_span_t sp = {0};
        CHECK(crg_pattern_find_next(pu, scu, utf8_txt, strlen(utf8_txt), 0, &sp));
        CHECK(sp.start == 0 && sp.end == strlen(utf8_txt));
        crg_pat_scratch_free(scu);
        crg_pattern_destroy(pu);

        crg_pattern_opts_t opts_nu = {
            .patterns = ps, .pattern_count = 1, .case_mode = CRG_CASE_SENSITIVE, .no_unicode = true};
        crg_pattern_t *pnu = crg_pattern_compile(&opts_nu, err, sizeof(err));
        CHECK(pnu != nullptr);
        crg_pat_scratch_t *scnu = crg_pat_scratch_new(pnu);
        CHECK(crg_pattern_find_next(pnu, scnu, utf8_txt, strlen(utf8_txt), 0, &sp));
        CHECK(sp.start == 0 && sp.end == 3); // ASCII "caf" only
        crg_pat_scratch_free(scnu);
        crg_pattern_destroy(pnu);
    }
}

static void test_glob(void) {
    CHECK(crg_glob_match("*.rs", 4, "main.rs", 7, false));
    CHECK(!crg_glob_match("*.rs", 4, "main.RS", 7, false));
    CHECK(crg_glob_match("*.rs", 4, "main.RS", 7, true));
    CHECK(crg_glob_match("src/**/*.c", 10, "src/a/b/foo.c", 13, false));
    CHECK(crg_glob_match("src/**/*.c", 10, "src/foo.c", 9, false));
    CHECK(crg_glob_match("*.{c,h,rs}", 10, "test.h", 6, false));
    CHECK(!crg_glob_match("*.{c,h,rs}", 10, "test.py", 7, false));
}

static void test_glushkov_and_min_len(void) {
    char err[256];

    // 1. Date pattern: Glushkov + 2-byte class_lit prefilter + exact min_len == 10
    {
        const char *ps[] = {"\\b[0-9]{4}-[0-9]{2}-[0-9]{2}\\b"};
        crg_pattern_opts_t opts = {
            .patterns = ps, .pattern_count = 1, .case_mode = CRG_CASE_SENSITIVE};
        crg_pattern_t *p = crg_pattern_compile(&opts, err, sizeof(err));
        CHECK(p != nullptr);
        CHECK(crg_pattern_kind(p) == CRG_PAT_REGEX_PREFILTER);
        CHECK(crg_pattern_uses_glushkov(p));
        CHECK(crg_pattern_uses_class_lit(p));
        CHECK(crg_pattern_min_len(p) == 10);

        crg_pat_scratch_t *sc = crg_pat_scratch_new(p);
        const char *txt = "ptr->x --flag -1 12026-12-23 2026-12-230 2026-12-23a\n"
                          "valid: 2026-12-23 and 1999-01-05!\n";
        crg_match_span_t sp = {0};
        CHECK(crg_pattern_find_next(p, sc, txt, strlen(txt), 0, &sp));
        CHECK(sp.end - sp.start == 10);
        CHECK(memcmp(txt + sp.start, "2026-12-23", 10) == 0);
        CHECK(crg_pattern_find_next(p, sc, txt, strlen(txt), sp.end, &sp));
        CHECK(sp.end - sp.start == 10);
        CHECK(memcmp(txt + sp.start, "1999-01-05", 10) == 0);
        CHECK(!crg_pattern_find_next(p, sc, txt, strlen(txt), sp.end, &sp));
        crg_pat_scratch_free(sc);
        crg_pattern_destroy(p);
    }

    // 2. fn\s+[a-z_]{10,}: Glushkov + 2-byte literal prefilter "fn" + min_len == 13
    {
        const char *ps[] = {"fn\\s+[a-z_]{10,}"};
        crg_pattern_opts_t opts = {
            .patterns = ps, .pattern_count = 1, .case_mode = CRG_CASE_SENSITIVE};
        crg_pattern_t *p = crg_pattern_compile(&opts, err, sizeof(err));
        CHECK(p != nullptr);
        CHECK(crg_pattern_kind(p) == CRG_PAT_REGEX_PREFILTER);
        CHECK(crg_pattern_uses_glushkov(p));
        CHECK(crg_pattern_min_len(p) == 13);

        crg_pat_scratch_t *sc = crg_pat_scratch_new(p);
        const char *txt = "fn short() {}\npub fn  parse_cli_args() {}\n";
        crg_match_span_t sp = {0};
        CHECK(crg_pattern_find_next(p, sc, txt, strlen(txt), 0, &sp));
        CHECK(sp.end - sp.start == 18);
        CHECK(memcmp(txt + sp.start, "fn  parse_cli_args", 18) == 0);
        crg_pat_scratch_free(sc);
        crg_pattern_destroy(p);
    }

    // 3. Anchored Glushkov ^#[a-z]+$ and bounded [0-9]{1,3}\.[0-9]{1,3}
    {
        const char *ps[] = {"^#[a-z]+$"};
        crg_pattern_opts_t opts = {
            .patterns = ps, .pattern_count = 1, .case_mode = CRG_CASE_SENSITIVE};
        crg_pattern_t *p = crg_pattern_compile(&opts, err, sizeof(err));
        CHECK(p != nullptr);
        CHECK(crg_pattern_uses_glushkov(p));
        CHECK(crg_pattern_min_len(p) == 2);

        crg_pat_scratch_t *sc = crg_pat_scratch_new(p);
        const char *txt = " #no\n#yes1\n#include\n#ok\n";
        crg_match_span_t sp = {0};
        CHECK(crg_pattern_find_next(p, sc, txt, strlen(txt), 0, &sp));
        CHECK(sp.end - sp.start == 8 && memcmp(txt + sp.start, "#include", 8) == 0);
        CHECK(crg_pattern_find_next(p, sc, txt, strlen(txt), sp.end, &sp));
        CHECK(sp.end - sp.start == 3 && memcmp(txt + sp.start, "#ok", 3) == 0);
        crg_pat_scratch_free(sc);
        crg_pattern_destroy(p);
    }

    // 4. Disjoint alternation Glushkov with earliest-start correctness (abx|b on "abx")
    {
        const char *ps[] = {"ab+x|b"};
        crg_pattern_opts_t opts = {
            .patterns = ps, .pattern_count = 1, .case_mode = CRG_CASE_SENSITIVE};
        crg_pattern_t *p = crg_pattern_compile(&opts, err, sizeof(err));
        CHECK(p != nullptr);
        CHECK(crg_pattern_uses_glushkov(p));
        CHECK(crg_pattern_min_len(p) == 1);

        crg_pat_scratch_t *sc = crg_pat_scratch_new(p);
        crg_match_span_t sp = {0};
        CHECK(crg_pattern_find_in_line(p, sc, "abbbx", 5, 0, &sp));
        CHECK(sp.start == 0 && sp.end == 5);
        CHECK(crg_pattern_find_in_line(p, sc, "abbby", 5, 0, &sp));
        CHECK(sp.start == 1 && sp.end == 2);
        crg_pat_scratch_free(sc);
        crg_pattern_destroy(p);
    }

    // 5. Semantic-equivalence guards: overlapping alternation / greedy-vs-longest / lazy -> PCRE2
    {
        const char *ps1[] = {"foo|foobar"};
        crg_pattern_opts_t o1 = {.patterns = ps1, .pattern_count = 1, .case_mode = CRG_CASE_SENSITIVE};
        crg_pattern_t *p1 = crg_pattern_compile(&o1, err, sizeof(err));
        CHECK(p1 != nullptr);
        CHECK(!crg_pattern_uses_glushkov(p1));
        crg_pat_scratch_t *sc1 = crg_pat_scratch_new(p1);
        crg_match_span_t sp = {0};
        // Note: pure literal alternation goes to Teddy (which picks longest); test non-pure regex:
        crg_pat_scratch_free(sc1);
        crg_pattern_destroy(p1);

        const char *ps2[] = {"a+(ab)?"};
        crg_pattern_opts_t o2 = {.patterns = ps2, .pattern_count = 1, .case_mode = CRG_CASE_SENSITIVE};
        crg_pattern_t *p2 = crg_pattern_compile(&o2, err, sizeof(err));
        CHECK(p2 != nullptr);
        CHECK(!crg_pattern_uses_glushkov(p2));
        crg_pat_scratch_t *sc2 = crg_pat_scratch_new(p2);
        CHECK(crg_pattern_find_in_line(p2, sc2, "aab", 3, 0, &sp));
        CHECK(sp.start == 0 && sp.end == 2); // PCRE2 greedy: "aa", NOT "aab"
        crg_pat_scratch_free(sc2);
        crg_pattern_destroy(p2);

        const char *ps3[] = {"a.*?b"};
        crg_pattern_opts_t o3 = {.patterns = ps3, .pattern_count = 1, .case_mode = CRG_CASE_SENSITIVE};
        crg_pattern_t *p3 = crg_pattern_compile(&o3, err, sizeof(err));
        CHECK(p3 != nullptr);
        CHECK(!crg_pattern_uses_glushkov(p3));
        crg_pat_scratch_t *sc3 = crg_pat_scratch_new(p3);
        CHECK(crg_pattern_find_in_line(p3, sc3, "axbxb", 5, 0, &sp));
        CHECK(sp.start == 0 && sp.end == 3); // Lazy: "axb"
        crg_pat_scratch_free(sc3);
        crg_pattern_destroy(p3);
    }

    // 6. crg_pattern_min_len across ALL / LITERAL / TEDDY
    {
        const char *pe[] = {""};
        crg_pattern_opts_t oe = {.patterns = pe, .pattern_count = 1, .case_mode = CRG_CASE_SENSITIVE};
        crg_pattern_t *p_all = crg_pattern_compile(&oe, err, sizeof(err));
        CHECK(p_all != nullptr && crg_pattern_min_len(p_all) == 0);
        crg_pattern_destroy(p_all);

        const char *pl[] = {"abcdef"};
        crg_pattern_opts_t ol = {.patterns = pl, .pattern_count = 1, .case_mode = CRG_CASE_SENSITIVE};
        crg_pattern_t *p_lit = crg_pattern_compile(&ol, err, sizeof(err));
        CHECK(p_lit != nullptr && crg_pattern_min_len(p_lit) == 6);
        crg_pattern_destroy(p_lit);

        const char *pt[] = {"alpha|beta|gamma"};
        crg_pattern_opts_t ot = {.patterns = pt, .pattern_count = 1, .case_mode = CRG_CASE_SENSITIVE};
        crg_pattern_t *p_ted = crg_pattern_compile(&ot, err, sizeof(err));
        CHECK(p_ted != nullptr && crg_pattern_min_len(p_ted) == 4);
        crg_pattern_destroy(p_ted);
    }
}

static void test_fuzz_regressions(void) {
    char err[128];

    // 1. Word boundary (-w) at offset 0, offset == len, empty buffer, and embedded NUL bytes
    {
        const char *pats[] = {"foo"};
        crg_pattern_opts_t opts = {
            .patterns = pats,
            .pattern_count = 1,
            .case_mode = CRG_CASE_SENSITIVE,
            .fixed_strings = true,
            .word_regexp = true,
        };
        crg_pattern_t *p = crg_pattern_compile(&opts, err, sizeof(err));
        CHECK(p != nullptr);
        crg_pat_scratch_t *sc = crg_pat_scratch_new(p);
        crg_match_span_t sp = {0, 0};
        CHECK(crg_pattern_find_next(p, sc, "foo", 3, 0, &sp) && sp.start == 0 && sp.end == 3);
        CHECK(!crg_pattern_find_next(p, sc, "foo", 3, 3, &sp));
        CHECK(!crg_pattern_find_next(p, sc, "", 0, 0, &sp));
        const char bin_buf[] = {'\0', 'f', 'o', 'o', '\0', 'b', 'a', 'r'};
        CHECK(crg_pattern_find_next(p, sc, bin_buf, sizeof(bin_buf), 0, &sp) &&
              sp.start == 1 && sp.end == 4);
        crg_pat_scratch_free(sc);
        crg_pattern_destroy(p);
    }

    // 2. Multi-pattern Aho-Corasick (>64 literals) + case-insensitive matching
    {
        char storage[70][20];
        const char *pats[70];
        for (size_t i = 0; i < 70; ++i) {
            snprintf(storage[i], sizeof(storage[i]), "key_%02zu_tok", i);
            pats[i] = storage[i];
        }
        crg_pattern_opts_t opts = {
            .patterns = pats,
            .pattern_count = 70,
            .case_mode = CRG_CASE_INSENSITIVE,
            .fixed_strings = true,
        };
        crg_pattern_t *p = crg_pattern_compile(&opts, err, sizeof(err));
        CHECK(p != nullptr && crg_pattern_kind(p) == CRG_PAT_AHO);
        crg_pat_scratch_t *sc = crg_pat_scratch_new(p);
        crg_match_span_t sp = {0, 0};
        const char *hay = "prefix KEY_69_TOK suffix";
        CHECK(crg_pattern_find_next(p, sc, hay, strlen(hay), 0, &sp));
        CHECK(sp.start == 7 && sp.end == 17);
        crg_pat_scratch_free(sc);
        crg_pattern_destroy(p);
    }

    // 3. Adversarial replacement templates (unclosed ${, huge group index, trailing $, $$)
    {
        const char *pats[] = {"(foo)"};
        crg_pattern_opts_t opts = {
            .patterns = pats,
            .pattern_count = 1,
            .case_mode = CRG_CASE_SENSITIVE,
        };
        crg_pattern_t *p = crg_pattern_compile(&opts, err, sizeof(err));
        CHECK(p != nullptr);
        crg_pat_scratch_t *sc = crg_pat_scratch_new(p);
        const char *repls[] = {"$", "${", "${}", "$99999999999999999999", "$$|$&|$1|${1}"};
        for (size_t i = 0; i < sizeof(repls) / sizeof(repls[0]); ++i) {
            char *dst = nullptr;
            size_t dlen = 0, dcap = 0;
            CHECK(crg_pattern_replace_line(p, sc, "foo bar foo", 11, repls[i], strlen(repls[i]),
                                           &dst, &dlen, &dcap));
            free(dst);
        }
        crg_pat_scratch_free(sc);
        crg_pattern_destroy(p);
    }

    // 4. ReDoS-safe brace & star glob stress
    CHECK(!crg_glob_match("{a,b}{a,b}{a,b}{a,b}{a,b}{a,b}{a,b}{a,b}*z", 42,
                          "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", 40, false));
}

static void test_trigram_cache_primitives(void) {
    // 1. Delta-varint posting list round-trip (empty, single, dense, sparse huge deltas)
    {
        uint32_t input[] = {0, 1, 2, 127, 128, 129, 300, 16384, 50000, 1000000};
        size_t n = sizeof(input) / sizeof(input[0]);
        uint8_t enc[256];
        size_t enc_len = crg_cache_encode_postings(input, n, enc);
        CHECK(enc_len > 0 && enc_len < sizeof(enc));

        uint32_t *dec = nullptr;
        size_t dec_cnt = 0;
        size_t dec_cap = 0;
        CHECK(crg_cache_decode_postings(enc, enc_len, 1000001u, &dec, &dec_cnt, &dec_cap));
        CHECK(dec_cnt == n);
        for (size_t i = 0; i < n; ++i) {
            CHECK(dec[i] == input[i]);
        }

        // Reject OOB file_id (>= num_files)
        CHECK(!crg_cache_decode_postings(enc, enc_len, 1000000u, &dec, &dec_cnt, &dec_cap));

        // Reject truncated varint stream (trailing continuation bit)
        uint8_t trunc[2] = {0x81, 0x80};
        CHECK(!crg_cache_decode_postings(trunc, sizeof(trunc), 1000u, &dec, &dec_cnt, &dec_cap));

        // Reject zero delta (non-strictly-increasing duplicate fid)
        uint8_t dup_fid[2] = {5, 0};
        CHECK(!crg_cache_decode_postings(dup_fid, sizeof(dup_fid), 100u, &dec, &dec_cnt, &dec_cap));

        // Reject non-canonical 5-byte varint with bits above 32-bit range (shift == 28, upper bits set)
        uint8_t over32[5] = {0x80, 0x80, 0x80, 0x80, 0x10};
        CHECK(!crg_cache_decode_postings(over32, sizeof(over32), UINT32_MAX, &dec, &dec_cnt, &dec_cap));

        // Empty posting list decodes to 0 items
        CHECK(crg_cache_decode_postings(enc, 0, 100u, &dec, &dec_cnt, &dec_cap));
        CHECK(dec_cnt == 0);
        free(dec);
    }

    // 2. Corrupt / truncated / adversarial CRGIDX01 cache blob rejection
    {
        uint8_t garbage[64];
        memset(garbage, 0xAB, sizeof(garbage));
        CHECK(!crg_cache_validate_blob(nullptr, 0, 12345ULL, 0));
        CHECK(!crg_cache_validate_blob(garbage, 12, 12345ULL, 0));
        CHECK(!crg_cache_validate_blob(garbage, sizeof(garbage), 12345ULL, 0));

        // Build a valid minimal CRGIDX01 blob and verify security invariants against crafted mutations
        typedef struct {
            uint64_t magic;
            uint32_t version;
            uint32_t scope_flags;
            uint64_t header_checksum;
            uint64_t file_size;
            uint64_t root_hash;
            uint32_t num_files;
            uint32_t num_dirs;
            uint32_t num_ignore_files;
            uint32_t num_trigrams;
            uint32_t hash_cap;
            uint32_t special_flags_mask;
            uint64_t files_off;
            uint64_t dirs_off;
            uint64_t ignore_files_off;
            uint64_t paths_off;
            uint64_t paths_len;
            uint64_t hash_tab_off;
            uint64_t prefix_off;
            uint64_t trigrams_off;
            uint64_t post_offs_off;
            uint64_t postings_off;
            uint64_t postings_len;
        } test_hdr_t;
        typedef struct {
            uint64_t size;
            int64_t mtime_sec;
            int64_t mtime_nsec;
            uint64_t ino;
            uint64_t path_hash;
            uint32_t path_off;
            uint32_t path_len;
            uint32_t name_off;
            uint32_t flags;
        } test_file_t;
        typedef struct {
            int64_t mtime_sec;
            int64_t mtime_nsec;
            uint64_t ino;
            uint32_t path_off;
            uint32_t path_len;
            uint32_t first_file;
            uint32_t file_count;
        } test_dir_t;
        typedef struct {
            uint64_t magic;
            uint64_t check;
        } test_tr_t;

        const uint64_t k_root = 0x1122334455667788ULL;
        const uint64_t files_off = (sizeof(test_hdr_t) + 7u) & ~7ULL;
        const uint64_t dirs_off = (files_off + sizeof(test_file_t) + 7u) & ~7ULL;
        const uint64_t ign_off = (dirs_off + sizeof(test_dir_t) + 7u) & ~7ULL;
        const uint64_t paths_off = ign_off;
        const uint64_t paths_len = 16ULL; // "\0a.txt\0..."
        const uint64_t hash_off = (paths_off + paths_len + 7u) & ~7ULL;
        const uint64_t prefix_off = (hash_off + 8ULL * sizeof(uint32_t) + 7u) & ~7ULL;
        const uint64_t tris_off = (prefix_off + 65537ULL * sizeof(uint32_t) + 7u) & ~7ULL;
        const uint64_t poffs_off = (tris_off + 1ULL * sizeof(uint32_t) + 7u) & ~7ULL;
        const uint64_t posts_off = (poffs_off + 2ULL * sizeof(uint64_t) + 7u) & ~7ULL;
        const uint64_t posts_len = 1ULL;
        const uint64_t total_sz = ((posts_off + posts_len + 7u) & ~7ULL) + sizeof(test_tr_t);

        uint8_t *blob = (uint8_t *)calloc(1, (size_t)total_sz);
        CHECK(blob != nullptr);
        if (blob != nullptr) {
            test_hdr_t h = {
                .magic = 0x3130584449475243ULL,
                .version = 1u,
                .scope_flags = 0u,
                .header_checksum = 0ULL,
                .file_size = total_sz,
                .root_hash = k_root,
                .num_files = 1u,
                .num_dirs = 1u,
                .num_ignore_files = 0u,
                .num_trigrams = 1u,
                .hash_cap = 8u,
                .special_flags_mask = 0u,
                .files_off = files_off,
                .dirs_off = dirs_off,
                .ignore_files_off = ign_off,
                .paths_off = paths_off,
                .paths_len = paths_len,
                .hash_tab_off = hash_off,
                .prefix_off = prefix_off,
                .trigrams_off = tris_off,
                .post_offs_off = poffs_off,
                .postings_off = posts_off,
                .postings_len = posts_len,
            };
            test_file_t f = {
                .size = 10,
                .path_hash = crg_hash_bytes("a.txt", 5),
                .path_off = 1u,
                .path_len = 5u,
                .name_off = 0u,
                .flags = 0u,
            };
            test_dir_t d = {
                .path_off = 0u,
                .path_len = 0u,
                .first_file = 0u,
                .file_count = 1u,
            };
            memcpy(blob + files_off, &f, sizeof(f));
            memcpy(blob + dirs_off, &d, sizeof(d));
            memcpy(blob + paths_off + 1u, "a.txt", 6u);
            memset(blob + hash_off, 0xFF, 8u * sizeof(uint32_t));
            uint32_t *pfx = (uint32_t *)(blob + prefix_off);
            for (uint32_t p = 0x6163u; p <= 65536u; ++p) pfx[p] = 1u;
            uint32_t tri = 0x616263u;
            memcpy(blob + tris_off, &tri, sizeof(tri));
            uint64_t po[2] = {0ULL, 1ULL};
            memcpy(blob + poffs_off, po, sizeof(po));
            blob[posts_off] = 0u; // fid 0

            // Sign header + trailer helper macro
#define RESIGN_TEST_BLOB()                                                                        \
    do {                                                                                          \
        h.header_checksum = 0ULL;                                                                 \
        h.header_checksum = crg_hash_bytes((const char *)&h, sizeof(h));                          \
        memcpy(blob, &h, sizeof(h));                                                              \
        test_tr_t tr_ = {.magic = 0x3130444E45475243ULL, .check = h.header_checksum ^ total_sz};  \
        memcpy(blob + total_sz - sizeof(tr_), &tr_, sizeof(tr_));                                 \
    } while (0)

            RESIGN_TEST_BLOB();
            CHECK(crg_cache_validate_blob(blob, (size_t)total_sz, k_root, 0u));

            // Mut 1: Path traversal "../x" must be rejected
            memcpy(blob + paths_off + 1u, "../x", 5u);
            f.path_len = 4u;
            f.name_off = 3u;
            memcpy(blob + files_off, &f, sizeof(f));
            CHECK(!crg_cache_validate_blob(blob, (size_t)total_sz, k_root, 0u));

            // Mut 2: Absolute path "/etc" must be rejected
            memcpy(blob + paths_off + 1u, "/etc", 5u);
            f.path_len = 4u;
            f.name_off = 1u;
            memcpy(blob + files_off, &f, sizeof(f));
            CHECK(!crg_cache_validate_blob(blob, (size_t)total_sz, k_root, 0u));

            // Mut 3: Non-NUL-terminated path at path_off + path_len must be rejected
            memcpy(blob + paths_off + 1u, "a.txtZ", 7u);
            f.path_len = 5u;
            f.name_off = 0u;
            memcpy(blob + files_off, &f, sizeof(f));
            CHECK(!crg_cache_validate_blob(blob, (size_t)total_sz, k_root, 0u));

            // Restore valid file path
            memcpy(blob + paths_off + 1u, "a.txt", 6u);
            f.path_len = 5u;
            f.name_off = 0u;
            memcpy(blob + files_off, &f, sizeof(f));
            CHECK(crg_cache_validate_blob(blob, (size_t)total_sz, k_root, 0u));

            // Mut 4: name_off >= path_len (underflow in find_file_in_dir_slice) must be rejected
            f.name_off = 5u;
            memcpy(blob + files_off, &f, sizeof(f));
            CHECK(!crg_cache_validate_blob(blob, (size_t)total_sz, k_root, 0u));
            f.name_off = 0u;
            memcpy(blob + files_off, &f, sizeof(f));

            // Mut 5: dir.first_file + dir.file_count > num_files must be rejected
            d.file_count = 2u;
            memcpy(blob + dirs_off, &d, sizeof(d));
            CHECK(!crg_cache_validate_blob(blob, (size_t)total_sz, k_root, 0u));
            d.file_count = 1u;
            memcpy(blob + dirs_off, &d, sizeof(d));

            // Mut 6: Non-monotonic prefix[] must be rejected
            pfx[10] = 1u;
            pfx[11] = 0u;
            CHECK(!crg_cache_validate_blob(blob, (size_t)total_sz, k_root, 0u));
            pfx[10] = 0u;

            // Mut 7: Section overlapping header (files_off = 0) must be rejected
            h.files_off = 0ULL;
            RESIGN_TEST_BLOB();
            CHECK(!crg_cache_validate_blob(blob, (size_t)total_sz, k_root, 0u));
#undef RESIGN_TEST_BLOB
            free(blob);
        }
    }

    // 3. Query literal extraction for trigram index pruning
    {
        char err[256];
        const char *const *lits = nullptr;
        const size_t *lens = nullptr;
        size_t cnt = 0;

        // Single >=3-byte literal
        const char *p1[] = {"PageAllocator"};
        crg_pattern_opts_t o1 = {.patterns = p1, .pattern_count = 1, .case_mode = CRG_CASE_SENSITIVE};
        crg_pattern_t *pat1 = crg_pattern_compile(&o1, err, sizeof(err));
        CHECK(pat1 != nullptr);
        CHECK(crg_pattern_get_index_literals(pat1, &lits, &lens, &cnt) && cnt == 1 && lens[0] == 13);
        crg_pattern_destroy(pat1);

        // Case-insensitive literal
        const char *p2[] = {"pageallocator"};
        crg_pattern_opts_t o2 = {.patterns = p2, .pattern_count = 1, .case_mode = CRG_CASE_INSENSITIVE};
        crg_pattern_t *pat2 = crg_pattern_compile(&o2, err, sizeof(err));
        CHECK(pat2 != nullptr);
        CHECK(crg_pattern_get_index_literals(pat2, &lits, &lens, &cnt) && cnt == 1 && lens[0] == 13);
        crg_pattern_destroy(pat2);

        // 3-way alternation
        const char *p3[] = {"alpha_tok|beta_tok|gamma_tok"};
        crg_pattern_opts_t o3 = {.patterns = p3, .pattern_count = 1, .case_mode = CRG_CASE_SENSITIVE};
        crg_pattern_t *pat3 = crg_pattern_compile(&o3, err, sizeof(err));
        CHECK(pat3 != nullptr);
        CHECK(crg_pattern_get_index_literals(pat3, &lits, &lens, &cnt) && cnt == 3);
        crg_pattern_destroy(pat3);

        // Regex with mandatory inner literal
        const char *p4[] = {"fn\\s+parse_expr\\("};
        crg_pattern_opts_t o4 = {.patterns = p4, .pattern_count = 1, .case_mode = CRG_CASE_SENSITIVE};
        crg_pattern_t *pat4 = crg_pattern_compile(&o4, err, sizeof(err));
        CHECK(pat4 != nullptr);
        CHECK(crg_pattern_get_index_literals(pat4, &lits, &lens, &cnt) && cnt == 1 && lens[0] >= 3);
        crg_pattern_destroy(pat4);

        // Short <3-byte literal must reject (force full scan)
        const char *p5[] = {"ab"};
        crg_pattern_opts_t o5 = {.patterns = p5, .pattern_count = 1, .case_mode = CRG_CASE_SENSITIVE};
        crg_pattern_t *pat5 = crg_pattern_compile(&o5, err, sizeof(err));
        CHECK(pat5 != nullptr);
        CHECK(!crg_pattern_get_index_literals(pat5, &lits, &lens, &cnt));
        crg_pattern_destroy(pat5);

        // Alternation with one short <3-byte branch must reject (soundness!)
        const char *p6[] = {"alpha_tok|xy"};
        crg_pattern_opts_t o6 = {.patterns = p6, .pattern_count = 1, .case_mode = CRG_CASE_SENSITIVE};
        crg_pattern_t *pat6 = crg_pattern_compile(&o6, err, sizeof(err));
        CHECK(pat6 != nullptr);
        CHECK(!crg_pattern_get_index_literals(pat6, &lits, &lens, &cnt));
        crg_pattern_destroy(pat6);

        // Pure character-class regex with no mandatory literal must reject
        const char *p7[] = {"[0-9]+"};
        crg_pattern_opts_t o7 = {.patterns = p7, .pattern_count = 1, .case_mode = CRG_CASE_SENSITIVE};
        crg_pattern_t *pat7 = crg_pattern_compile(&o7, err, sizeof(err));
        CHECK(pat7 != nullptr);
        CHECK(!crg_pattern_get_index_literals(pat7, &lits, &lens, &cnt));
        crg_pattern_destroy(pat7);
    }

    // 4. CLI parsing for --cache / --no-cache
    {
        crg_config_t cfg;
        char *argv1[] = {"crg", "--cache", "needle", "."};
        CHECK(crg_cli_parse(4, argv1, &cfg) == 0 && cfg.use_cache && cfg.cache_set);
        crg_config_destroy(&cfg);

        char *argv2[] = {"crg", "--cache", "--no-cache", "needle", "."};
        CHECK(crg_cli_parse(5, argv2, &cfg) == 0 && !cfg.use_cache && cfg.cache_set);
        crg_config_destroy(&cfg);
    }
}

static void test_round3_security_and_guard_pages(void) {
    // 1. PCRE2 catastrophic backtracking ReDoS bounded by match_limit/depth_limit
    {
        const char *pats[] = {"(a+)+$"};
        crg_pattern_opts_t opts = {
            .patterns = pats,
            .pattern_count = 1,
            .case_mode = CRG_CASE_SENSITIVE,
            .force_pcre2 = true,
        };
        char err[256] = {0};
        crg_pattern_t *p = crg_pattern_compile(&opts, err, sizeof(err));
        CHECK(p != nullptr);
        if (p != nullptr) {
            crg_pat_scratch_t *sc = crg_pat_scratch_new(p);
            CHECK(sc != nullptr);
            const char *subj = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaab"; // 37 a's + b
            crg_match_span_t span = {0, 0};
            struct timespec t0, t1;
            clock_gettime(CLOCK_MONOTONIC, &t0);
            bool m = crg_pattern_find_in_line(p, sc, subj, strlen(subj), 0, &span);
            clock_gettime(CLOCK_MONOTONIC, &t1);
            double ms = (double)(t1.tv_sec - t0.tv_sec) * 1000.0 +
                        (double)(t1.tv_nsec - t0.tv_nsec) / 1e6;
            CHECK(!m);
            CHECK(ms < 500.0);
            crg_pat_scratch_free(sc);
            crg_pattern_destroy(p);
        }
    }

    // 2. Replacement expansion edge cases ($0, $99, ${name}, $$, embedded NUL, invalid span)
    {
        const char *pats[] = {"(?<word>[a-z]+)_([0-9]+)"};
        crg_pattern_opts_t opts = {
            .patterns = pats,
            .pattern_count = 1,
            .case_mode = CRG_CASE_SENSITIVE,
            .force_pcre2 = true,
        };
        char err[256] = {0};
        crg_pattern_t *p = crg_pattern_compile(&opts, err, sizeof(err));
        CHECK(p != nullptr);
        if (p != nullptr) {
            crg_pat_scratch_t *sc = crg_pat_scratch_new(p);
            const char *line = "foo_42";
            char *out = nullptr;
            size_t olen = 0, ocap = 0;
            const char repl[] = "$$:$0:$&:$1:$2:$99:${word}:${word\0bad}:${}";
            CHECK(crg_pattern_replace_line(p, sc, line, strlen(line), repl, sizeof(repl) - 1,
                                           &out, &olen, &ocap));
            CHECK(out != nullptr);
            if (out != nullptr) {
                CHECK(olen == strlen("$:foo_42:foo_42:foo:42::foo::${}") &&
                      memcmp(out, "$:foo_42:foo_42:foo:42::foo::${}", olen) == 0);
            }
            // Out-of-bounds match_span must return false cleanly
            crg_match_span_t bad_span = {.start = 10, .end = 20};
            CHECK(!crg_pattern_replace_match(p, sc, line, strlen(line), bad_span, "$0", 2,
                                             &out, &olen, &ocap));
            free(out);
            crg_pat_scratch_free(sc);
            crg_pattern_destroy(p);
        }
    }

    // 3. Glob ReDoS regression: stars + unclosed '[' cubic-DoS pattern must finish rapidly
    {
        size_t n = 2000;
        char *pat = (char *)malloc(n + 3);
        char *str = (char *)malloc(n + 2);
        CHECK(pat != nullptr && str != nullptr);
        if (pat != nullptr && str != nullptr) {
            pat[0] = '*';
            memset(pat + 1, '[', n);
            pat[n + 1] = 'z';
            pat[n + 2] = '\0';
            memset(str, '[', n);
            str[n] = 'y';
            str[n + 1] = '\0';
            struct timespec t0, t1;
            clock_gettime(CLOCK_MONOTONIC, &t0);
            bool m = crg_glob_match(pat, n + 2, str, n + 1, false);
            clock_gettime(CLOCK_MONOTONIC, &t1);
            double ms = (double)(t1.tv_sec - t0.tv_sec) * 1000.0 +
                        (double)(t1.tv_nsec - t0.tv_nsec) / 1e6;
            CHECK(!m);
            CHECK(ms < 250.0);

            // Long star run + unclosed [a-z
            memset(pat, '*', n);
            pat[n] = 'a';
            pat[n + 1] = '\0';
            memset(str, 'b', n);
            str[n] = '\0';
            CHECK(!crg_glob_match(pat, n + 1, str, n, false));
            CHECK(!crg_glob_match("[a-z", 4, "a", 1, false));
            CHECK(crg_glob_match("[a-z", 4, "[a-z", 4, false));
        }
        free(pat);
        free(str);
    }

    // 4. Hardware PROT_NONE guard-page SIMD over-read & under-read test (len = 0..130)
    {
        long ps_raw = sysconf(_SC_PAGESIZE);
        size_t ps = (ps_raw > 0) ? (size_t)ps_raw : 4096u;
        uint8_t *mem = (uint8_t *)mmap(nullptr, 3u * ps, PROT_READ | PROT_WRITE,
                                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        CHECK(mem != MAP_FAILED);
        if (mem != MAP_FAILED) {
            CHECK(mprotect(mem, ps, PROT_NONE) == 0);
            CHECK(mprotect(mem + 2u * ps, ps, PROT_NONE) == 0);
            uint8_t *hi_guard = mem + 2u * ps;
            uint8_t *lo_edge = mem + ps;

            const char *tpats[] = {"alpha", "bravo", "charlie", "delta", "echo1",
                                   "foxtrot", "golf1", "hotel", "india", "juliet"};
            size_t tlens[10];
            for (int i = 0; i < 10; ++i) tlens[i] = strlen(tpats[i]);
            crg_teddy_t teddy;
            CHECK(crg_teddy_init(&teddy, tpats, tlens, 10, false));

            crg_lit_finder_t lf;
            crg_lit_finder_init(&lf, "needle16bytes!!", 15, false);
            uint8_t set_bytes[6] = {'\n', '\r', 'x', 'y', 'z', '!'};

            for (size_t len = 0; len <= 130; ++len) {
                for (int edge = 0; edge < 2; ++edge) {
                    char *buf = (edge == 0) ? (char *)(hi_guard - len) : (char *)lo_edge;
                    if (len > 0) memset(buf, 'm', len);
                    CHECK(crg_simd_memchr(buf, 'z', len) == nullptr);
                    CHECK(crg_simd_memrchr(buf, 'z', len) == nullptr);
                    CHECK(crg_simd_memchr2(buf, 'z', 'q', len) == nullptr);
                    CHECK(crg_simd_memchr_set(buf, set_bytes, 6, len) == nullptr);
                    CHECK(crg_simd_find_lit(&lf, buf, len) == nullptr);
                    size_t ts = 0, te = 0;
                    CHECK(!crg_teddy_find(&teddy, buf, len, &ts, &te));
                    if (len > 0) {
                        buf[len - 1] = 'z';
                        CHECK(crg_simd_memchr(buf, 'z', len) == buf + len - 1);
                        CHECK(crg_simd_memrchr(buf, 'z', len) == buf + len - 1);
                        CHECK(crg_simd_memchr2(buf, 'q', 'z', len) == buf + len - 1);
                        CHECK(crg_simd_memchr_set(buf, set_bytes, 6, len) == buf + len - 1);
                        buf[len - 1] = 'm';
                    }
                }
            }
            munmap(mem, 3u * ps);
        }
    }
}

static void test_round4_static_and_json_regressions(void) {
    // 1. max_columns_preview + know_matches with spans == nullptr must not NULL-deref
    {
        crg_config_t cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.use_color = true;
        cfg.max_columns = 5;
        cfg.max_columns_preview = true;

        crg_buf_t b;
        crg_buf_init(&b);
        const char *long_line = "abcdefghijklmnopqrstuvwxyz";
        crg_fmt_match_line_col(&b, &cfg, "f.txt", 5, 1, 1, 0, long_line, strlen(long_line),
                               nullptr, 2, 4);
        CHECK(b.len > 0);
        crg_buf_append(&b, "", 1);
        CHECK(strstr(b.data, "abcde") != nullptr);
        crg_buf_destroy(&b);
    }

    // 2. JSON escaping of control chars, quotes, backslashes, NUL, and non-UTF8 -> base64
    {
        crg_config_t cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.json_output = true;
        cfg.show_line_number = true;
        cfg.line_number_set = true;

        crg_buf_t b;
        crg_buf_init(&b);
        const char bad_path[] = {'a', '"', '\\', '\x01', '\n', '\r', '\t'};
        crg_fmt_json_begin(&b, &cfg, bad_path, sizeof(bad_path));
        CHECK(b.len > 0);
        CHECK(memchr(b.data, '\x01', b.len) == nullptr);
        crg_buf_append(&b, "", 1);
        CHECK(strstr(b.data, "\\u0001") != nullptr);
        CHECK(strstr(b.data, "\\\"") != nullptr);
        CHECK(strstr(b.data, "\\\\") != nullptr);

        // Invalid UTF-8 bytes must switch to {"bytes":"<base64>"}
        crg_buf_reset(&b);
        const char non_utf8[] = {(char)0xFF, (char)0xFE, '\0', 'A'};
        crg_match_span_t sp = {0, 2};
        crg_fmt_json_match(&b, &cfg, non_utf8, sizeof(non_utf8), 1, 0, non_utf8, sizeof(non_utf8),
                           &sp, 1);
        crg_buf_append(&b, "", 1);
        CHECK(strstr(b.data, "\"bytes\":\"") != nullptr);
        crg_buf_destroy(&b);
    }
}

static void test_round5_upstream_regressions(void) {
    // BurntSushi/ripgrep#3589: deeply nested & chained `{...}` brace globs must stay fast
    // and never stack-overflow or overrun buffers.
    {
        // Deeply nested braces (32 levels)
        char nested[256];
        size_t pos = 0;
        for (int i = 0; i < 32; ++i) {
            nested[pos++] = '{';
            nested[pos++] = 'a';
            nested[pos++] = ',';
        }
        nested[pos++] = 'x';
        for (int i = 0; i < 32; ++i) {
            nested[pos++] = '}';
        }
        nested[pos] = '\0';
        (void)crg_glob_match(nested, pos, "x", 1, false);
        (void)crg_glob_match(nested, pos, "a", 1, false);
        (void)crg_glob_match(nested, pos, "z", 1, false);

        // Chained exponential brace alternation `{a,b}{a,b}...` (20 groups = 2^20 combinations)
        char chain[128];
        pos = 0;
        for (int i = 0; i < 20; ++i) {
            memcpy(chain + pos, "{a,b}", 5);
            pos += 5;
        }
        chain[pos] = '\0';
        // Must terminate quickly without exponential blowup or crash
        CHECK(!crg_glob_match(chain, pos, "aaaaaaaaaaaaaaaaaaaz", 20, false));
        CHECK(crg_glob_match("{foo,{bar,baz}}.c", 17, "baz.c", 5, false));
        CHECK(!crg_glob_match("{foo,{bar,baz}}.c", 17, "qux.c", 5, false));
    }
}

int main(void) {
    test_simd_memchr_and_nl();
    test_simd_lit_finder();
    test_simd_teddy();
    test_simd_class_lit_and_set();
    test_pattern_tiers();
    test_glushkov_and_min_len();
    test_glob();
    test_fuzz_regressions();
    test_trigram_cache_primitives();
    test_round3_security_and_guard_pages();
    test_round4_static_and_json_regressions();
    test_round5_upstream_regressions();

    if (g_fails > 0) {
        fprintf(stderr, "crg_tests: %llu/%llu FAILED\n", (unsigned long long)g_fails,
                (unsigned long long)g_checks);
        return 1;
    }
    printf("crg_tests: ALL PASS (%llu checks)\n", (unsigned long long)g_checks);
    return 0;
}
