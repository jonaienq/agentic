#include "ast.h"
#include "bytecode.h"
#include "cli.h"
#include "common.h"
#include "regex.h"
#include "simd.h"
#include "val.h"
#include "vm.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (cond) {                                                                                \
            g_pass++;                                                                              \
        } else {                                                                                   \
            g_fail++;                                                                              \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg);                        \
        }                                                                                          \
    } while (0)

static void test_simd_primitives(void) {
    const char *s = "   \t\t  hello\tworld  \nline2\nline3\n";
    size_t len = strlen(s);
    const char *p = cawk_simd_skip_sp_tab(s, s + len);
    CHECK(p == s + 7 && memcmp(p, "hello", 5) == 0, "skip_sp_tab skips spaces and tabs");

    const char *sp = cawk_simd_find_sp_tab(p, s + len);
    CHECK(sp == p + 5 && *sp == '\t', "find_sp_tab finds tab after hello");

    CHECK(cawk_simd_count_nl(s, len) == 3, "count_nl counts 3 newlines");
    CHECK(cawk_simd_count_nl("", 0) == 0, "count_nl empty buffer");
    CHECK(cawk_simd_memchr("", '\n', 0) == nullptr, "simd memchr empty buffer");
    CHECK(cawk_simd_memrchr("", '\n', 0) == nullptr, "simd memrchr empty buffer");

    // Cross SIMD boundary sizes (1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 128, 512)
    static const size_t sizes[] = {1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 128, 512};
    char buf[512];
    for (size_t i = 0; i < sizeof(sizes) / sizeof(sizes[0]); ++i) {
        size_t n = sizes[i];
        memset(buf, 'x', n);
        buf[n - 1] = '\n';
        CHECK(cawk_simd_count_nl(buf, n) == 1, "count_nl boundary size");
        CHECK(cawk_simd_memchr(buf, '\n', n) == buf + n - 1, "memchr boundary size");
        CHECK(cawk_simd_memrchr(buf, '\n', n) == buf + n - 1, "memrchr boundary size");
    }

    // Large buffer test (> 128 bytes to exercise NEON/AVX2/SVE2 vector loops)
    char big[512];
    memset(big, 'a', sizeof(big));
    big[0] = ' ';
    big[1] = '\t';
    big[73] = '\n';
    big[200] = '\n';
    big[399] = '\t';
    big[450] = '\n';
    CHECK(cawk_simd_count_nl(big, sizeof(big)) == 3, "count_nl large buffer");
    CHECK(cawk_simd_memchr(big, '\n', sizeof(big)) == big + 73, "simd memchr first newline");
    CHECK(cawk_simd_memrchr(big, '\n', sizeof(big)) == big + 450, "simd memrchr last newline");
    CHECK(cawk_simd_find_sp_tab(big + 2, big + sizeof(big)) == big + 399,
          "simd find_sp_tab large buffer");

    // Literal finder (short 1-byte, 3-byte, and longer needles)
    const char *hay = "the quick brown fox jumps over the lazy dog and another fox here";
    cawk_lit_finder_t f;
    cawk_lit_finder_init(&f, "fox", 3);
    const char *hit = cawk_simd_find_lit(&f, hay, strlen(hay));
    CHECK(hit != nullptr && (size_t)(hit - hay) == 16, "find_lit finds first fox");
    const char *hit2 = cawk_simd_find_exact(hay + 20, strlen(hay) - 20, "fox", 3);
    CHECK(hit2 != nullptr && memcmp(hit2, "fox", 3) == 0, "find_exact finds second fox");
    CHECK(cawk_simd_find_exact(hay, strlen(hay), "zebra", 5) == nullptr,
          "find_exact returns nullptr on miss");
    cawk_lit_finder_init(&f, "z", 1);
    const char *hz = cawk_simd_find_lit(&f, hay, strlen(hay));
    CHECK(hz != nullptr && *hz == 'z', "find_lit 1-byte needle");

    // SIMD whitespace & single-char field locators (including >16B, >32B, empty lines, tail)
    const char *ws_buf =
        "  alpha\t\tbeta   gamma  delta epsilon zeta 200 12345  \n"
        "\n"
        "   \t  \n"
        "short1 short2\n"
        "a b c\n";
    const char *ws_end = ws_buf + strlen(ws_buf);
    const char *fs = nullptr, *fe = nullptr, *ms = nullptr, *me = nullptr;
    const char *next = cawk_simd_ws_field_range(ws_buf, ws_end, 7, &fs, &fe);
    CHECK((size_t)(fe - fs) == 3 && memcmp(fs, "200", 3) == 0 && *next == '\n',
          "ws_field_range finds $7='200' across >32B");
    const char *next2 = cawk_simd_ws_fields_2(ws_buf, ws_end, 7, 8, &fs, &fe, &ms, &me);
    CHECK(next2 == next && (size_t)(fe - fs) == 3 && memcmp(fs, "200", 3) == 0 &&
              (size_t)(me - ms) == 5 && memcmp(ms, "12345", 5) == 0,
          "ws_fields_2 finds $7='200' and $8='12345'");
    const char *next_rev = cawk_simd_ws_fields_2(ws_buf, ws_end, 8, 1, &fs, &fe, &ms, &me);
    CHECK(next_rev == next && (size_t)(fe - fs) == 5 && memcmp(fs, "12345", 5) == 0 &&
              (size_t)(me - ms) == 5 && memcmp(ms, "alpha", 5) == 0,
          "ws_fields_2 handles k > m ($8 and $1)");
    // Empty line & whitespace-only line
    next = cawk_simd_ws_field_range(next, ws_end, 1, &fs, &fe);
    CHECK(fs == fe && *next == ' ', "ws_field_range empty line returns empty slice");
    next = cawk_simd_ws_field_range(next, ws_end, 1, &fs, &fe);
    CHECK(fs == fe && memcmp(next, "short1", 6) == 0,
          "ws_field_range whitespace-only line returns empty slice");
    // Out-of-range k > NF and final <16B scalar tail
    next = cawk_simd_ws_field_range(next, ws_end, 5, &fs, &fe);
    CHECK(fs == fe && memcmp(next, "a b c\n", 6) == 0, "ws_field_range k > NF returns empty");
    next = cawk_simd_ws_field_range(next, ws_end, 3, &fs, &fe);
    CHECK((size_t)(fe - fs) == 1 && *fs == 'c' && next == ws_end,
          "ws_field_range scalar tail finds $3='c'");

    // Single-char delimiter SIMD field locator (tabs, empty fields, trailing delim, tail)
    const char *tsv_buf =
        "svc_alpha\tus-east-1\t100042\t8192\t500\t12.34\n"
        "\n"
        "a\t\tc\t\n"
        "x\ty\n";
    const char *tsv_end = tsv_buf + strlen(tsv_buf);
    next = cawk_simd_char_field_range(tsv_buf, tsv_end, '\t', 5, &fs, &fe);
    CHECK((size_t)(fe - fs) == 3 && memcmp(fs, "500", 3) == 0 && *next == '\n',
          "char_field_range finds $5='500'");
    next2 = cawk_simd_char_fields_2(tsv_buf, tsv_end, '\t', 1, 6, &fs, &fe, &ms, &me);
    CHECK(next2 == next && (size_t)(fe - fs) == 9 && memcmp(fs, "svc_alpha", 9) == 0 &&
              (size_t)(me - ms) == 5 && memcmp(ms, "12.34", 5) == 0,
          "char_fields_2 finds $1 and $6");
    next2 = cawk_simd_char_fields_2(tsv_buf, tsv_end, '\t', 2, 4, &fs, &fe, &ms, &me);
    CHECK(next2 == next && (size_t)(fe - fs) == 9 && memcmp(fs, "us-east-1", 9) == 0 &&
              (size_t)(me - ms) == 4 && memcmp(ms, "8192", 4) == 0,
          "char_fields_2 finds $2 and $4 single-pass");
    next2 = cawk_simd_char_fields_2(tsv_buf, tsv_end, '\t', 5, 2, &fs, &fe, &ms, &me);
    CHECK(next2 == next && (size_t)(fe - fs) == 3 && memcmp(fs, "500", 3) == 0 &&
              (size_t)(me - ms) == 9 && memcmp(ms, "us-east-1", 9) == 0,
          "char_fields_2 handles k > m ($5 and $2)");
    next2 = cawk_simd_char_fields_2(tsv_buf, tsv_end, '\t', 2, 9, &fs, &fe, &ms, &me);
    CHECK(next2 == next && (size_t)(fe - fs) == 9 && memcmp(fs, "us-east-1", 9) == 0 && ms == me,
          "char_fields_2 handles m > NF");
    next = cawk_simd_char_field_range(next, tsv_end, '\t', 1, &fs, &fe);
    CHECK(fs == fe && *next == 'a', "char_field_range empty line");
    next2 = cawk_simd_char_fields_2(next, tsv_end, '\t', 2, 3, &fs, &fe, &ms, &me);
    CHECK(fs == fe && (size_t)(me - ms) == 1 && *ms == 'c' && *next2 == 'x',
          "char_fields_2 handles empty middle field and adjacent $2/$3");
    next2 = cawk_simd_char_fields_2(next2, tsv_end, '\t', 1, 2, &fs, &fe, &ms, &me);
    CHECK((size_t)(fe - fs) == 1 && *fs == 'x' && (size_t)(me - ms) == 1 && *ms == 'y' &&
              next2 == tsv_end,
          "char_fields_2 scalar tail finds $1='x' and $2='y'");
    next = cawk_simd_char_field_range(next, tsv_end, '\t', 2, &fs, &fe);
    CHECK(fs == fe && *next == 'x', "char_field_range empty middle field");
    next = cawk_simd_char_field_range(next, tsv_end, '\t', 2, &fs, &fe);
    CHECK((size_t)(fe - fs) == 1 && *fs == 'y' && next == tsv_end,
          "char_field_range scalar tail finds $2='y'");

    // Whole-chunk word & char-FS NF counters (streaming chunk-boundary invariance!)
    uint8_t prev = 1;
    uint64_t w_all = 0, l_all = 0;
    cawk_simd_count_ws_words(ws_buf, strlen(ws_buf), &prev, &w_all, &l_all);
    CHECK(w_all == 13 && l_all == 5, "count_ws_words whole buffer");
    // Feed 7 bytes at a time across boundaries
    prev = 1;
    uint64_t w_stream = 0, l_stream = 0;
    for (size_t off = 0; off < strlen(ws_buf); off += 7) {
        size_t chunk = strlen(ws_buf) - off < 7 ? strlen(ws_buf) - off : 7;
        uint64_t cw = 0, cl = 0;
        cawk_simd_count_ws_words(ws_buf + off, chunk, &prev, &cw, &cl);
        w_stream += cw;
        l_stream += cl;
    }
    CHECK(w_stream == w_all && l_stream == l_all, "count_ws_words chunked matches whole");

    // 300 consecutive "\t\n" lines (tests uint8_t accumulator chunk cap <= 127!)
    char tab_lines[600];
    for (size_t i = 0; i < 300; ++i) {
        tab_lines[2 * i] = '\t';
        tab_lines[2 * i + 1] = '\n';
    }
    prev = 1;
    uint64_t nf_tab = 0, l_tab = 0;
    cawk_simd_count_char_nf(tab_lines, sizeof(tab_lines), '\t', &prev, &nf_tab, &l_tab);
    CHECK(nf_tab == 600 && l_tab == 300, "count_char_nf 300 leading-tab lines no overflow");
}

static void test_values_and_posix_rules(void) {
    double d = 0.0;
    CHECK(cawk_str_is_numeric("42", 2, &d) && d == 42.0, "numeric int");
    CHECK(cawk_str_is_numeric("  -3.5e2  ", 10, &d) && fabs(d - (-350.0)) < 1e-9,
          "numeric scientific with whitespace");
    CHECK(cawk_str_is_numeric("+0.25", 5, &d) && fabs(d - 0.25) < 1e-9, "numeric leading plus");
    CHECK(cawk_str_is_numeric(".5", 2, &d) && fabs(d - 0.5) < 1e-9, "numeric leading dot");
    CHECK(cawk_str_is_numeric("5.", 2, &d) && fabs(d - 5.0) < 1e-9, "numeric trailing dot");
    CHECK(!cawk_str_is_numeric("12abc", 5, &d), "non-numeric suffix rejected");
    CHECK(!cawk_str_is_numeric("", 0, &d), "empty string not numeric");
    CHECK(!cawk_str_is_numeric("   ", 3, &d), "whitespace-only not numeric");
    CHECK(!cawk_str_is_numeric(".", 1, &d), "lone dot not numeric");
    CHECK(!cawk_str_is_numeric("+", 1, &d), "lone plus not numeric");

    // Prefix fast_strtod coercion (AWK +0 semantics)
    bool full = false;
    CHECK(fabs(cawk_fast_strtod("12abc", 5, &full) - 12.0) < 1e-9 && !full,
          "fast_strtod parses numeric prefix");
    CHECK(fabs(cawk_fast_strtod("0500", 4, &full) - 500.0) < 1e-9 && full,
          "fast_strtod treats leading zero as decimal");
    CHECK(cawk_fast_strtod("xyz", 3, &full) == 0.0 && !full, "fast_strtod non-numeric -> 0");

    // Truthiness: 0 / -0.0 / "" / uninit / strnum("0") are falsy; plain string "0" is truthy
    cawk_val_t v_uninit = cawk_val_uninit();
    cawk_val_t v_zero = cawk_val_num(0.0);
    cawk_val_t v_nzero = cawk_val_num(-0.0);
    cawk_val_t v_one = cawk_val_num(1.0);
    cawk_val_t v_str0 = cawk_val_str_owned(cawk_str_new("0", 1));
    cawk_val_t v_stremp = cawk_val_str_owned(cawk_str_empty());
    cawk_val_t v_sn0 = cawk_val_slice("0", 1, true);
    CHECK(!cawk_val_truthy(&v_uninit), "uninit is falsy");
    CHECK(!cawk_val_truthy(&v_zero), "0 is falsy");
    CHECK(!cawk_val_truthy(&v_nzero), "-0.0 is falsy");
    CHECK(cawk_val_truthy(&v_one), "1 is truthy");
    CHECK(cawk_val_truthy(&v_str0), "plain string \"0\" is truthy");
    CHECK(!cawk_val_truthy(&v_stremp), "empty string \"\" is falsy");
    CHECK(!cawk_val_truthy(&v_sn0), "strnum \"0\" is falsy");
    cawk_val_release(&v_str0);
    cawk_val_release(&v_stremp);

    // POSIX comparison: strnum vs strnum is numeric ("2" < "10"), string vs string is lexical
    cawk_val_t sn2 = cawk_val_slice("2", 1, true);
    cawk_val_t sn10 = cawk_val_slice("10", 2, true);
    CHECK(cawk_val_cmp(&sn2, &sn10, "%.6g") < 0, "strnum 2 < strnum 10");

    cawk_val_t v2 = cawk_val_str_owned(cawk_str_new("2", 1));
    cawk_val_t v10 = cawk_val_str_owned(cawk_str_new("10", 2));
    cawk_val_t n9 = cawk_val_num(9.0);
    CHECK(cawk_val_cmp(&v2, &v10, "%.6g") > 0, "pure string \"2\" > \"10\"");
    CHECK(cawk_val_cmp(&v10, &n9, "%.6g") < 0, "pure string \"10\" < num 9 (lexical)");
    CHECK(cawk_val_cmp(&sn10, &n9, "%.6g") > 0, "strnum \"10\" > num 9 (numeric)");
    CHECK(cawk_val_cmp(&v_uninit, &v_zero, "%.6g") == 0, "uninit == 0");
    cawk_val_t v_empty = cawk_val_str_owned(cawk_str_empty());
    CHECK(cawk_val_cmp(&v_uninit, &v_empty, "%.6g") == 0, "uninit == \"\"");
    CHECK(cawk_val_cmp(&v_empty, &v_zero, "%.6g") != 0, "\"\" != 0");
    cawk_val_release(&v2);
    cawk_val_release(&v10);
    cawk_val_release(&v_empty);

    // Number formatting canonicalizes -0.0 to "0" under %.6g
    cawk_buf_t fbuf;
    cawk_buf_init(&fbuf);
    cawk_fmt_num(&fbuf, -0.0, "%.6g");
    CHECK(fbuf.len == 1 && fbuf.data[0] == '0', "fmt_num -0.0 -> \"0\"");
    fbuf.len = 0;
    cawk_fmt_num(&fbuf, 1851850.5, "%.2f");
    CHECK(fbuf.len == 10 && memcmp(fbuf.data, "1851850.50", 10) == 0, "fmt_num %.2f");
    cawk_buf_destroy(&fbuf);
}

static void test_robin_hood_arrays(void) {
    cawk_array_t arr;
    cawk_array_init(&arr);

    // Empty key and embedded NUL key
    cawk_val_t *ek = cawk_array_get_or_insert(&arr, "", 0);
    CHECK(ek != nullptr, "insert empty key");
    *ek = cawk_val_num(7.0);
    const char nul_key[3] = {'a', '\0', 'b'};
    cawk_val_t *nk = cawk_array_get_or_insert(&arr, nul_key, 3);
    CHECK(nk != nullptr, "insert embedded NUL key");
    *nk = cawk_val_num(99.0);
    CHECK(cawk_array_has(&arr, "", 0) && cawk_array_has(&arr, nul_key, 3), "special keys present");
    CHECK(!cawk_array_has(&arr, "a", 1), "embedded NUL key distinct from prefix");

    // 2000-key resize + lookup + delete + reinsert churn
    for (int i = 0; i < 2000; i++) {
        char key[32];
        int klen = snprintf(key, sizeof(key), "key_%d", i);
        cawk_val_t *slot = cawk_array_get_or_insert(&arr, key, (size_t)klen);
        CHECK(slot != nullptr, "array insert succeeds");
        *slot = cawk_val_num((double)i * 2.5);
    }
    CHECK(arr.len == 2002, "array len == 2002");
    CHECK(cawk_array_has(&arr, "key_42", 6), "array has key_42");
    CHECK(!cawk_array_has(&arr, "key_9999", 8), "array does not have key_9999");

    cawk_val_t *v42 = cawk_array_get_existing(&arr, "key_42", 6);
    CHECK(v42 != nullptr && fabs(v42->num - 105.0) < 1e-9, "array value lookup");

    for (int i = 0; i < 1000; i += 2) {
        char key[32];
        int klen = snprintf(key, sizeof(key), "key_%d", i);
        cawk_array_delete(&arr, key, (size_t)klen);
    }
    CHECK(arr.len == 1502 && !cawk_array_has(&arr, "key_42", 6) && cawk_array_has(&arr, "key_43", 6),
          "array bulk delete preserves remaining keys");

    cawk_array_clear(&arr);
    CHECK(arr.len == 0 && !cawk_array_has(&arr, "key_43", 6), "array clear empties table");
    cawk_array_destroy(&arr);
}

static void test_regex_and_leftmost_longest(void) {
    char err[256] = {0};
    cawk_regex_t *re = cawk_regex_compile("err[0-9]+", 9, err, sizeof(err));
    CHECK(re != nullptr, "compile ERE");
    if (re != nullptr) {
        CHECK(cawk_regex_test(re, "status err404 ok", 16), "regex_test hit");
        CHECK(!cawk_regex_test(re, "status ok", 9), "regex_test miss");

        size_t s = 0, e = 0;
        CHECK(cawk_regex_find(re, "xx err12 yy err99", 17, 0, &s, &e) && s == 3 && e == 8,
              "regex_find offsets");

        cawk_buf_t out;
        cawk_buf_init(&out);
        uint64_t n = cawk_regex_sub(re, "a err1 b err22 c", 16, "[&]", 3, true, false, &out);
        CHECK(n == 2 && out.len == 20 && memcmp(out.data, "a [err1] b [err22] c", 20) == 0,
              "gsub with & replacement");
        cawk_buf_destroy(&out);
        cawk_regex_destroy(re);
    }

    // POSIX ERE leftmost-longest alternation (must NOT return Perl leftmost-first!)
    struct {
        const char *pat;
        const char *hay;
        size_t exp_s;
        size_t exp_e;
    } ll_cases[] = {
        {"a|ab", "ab", 0, 2},
        {"a|ab|abc", "zabc", 1, 4},
        {"dog|doghouse|zzz", "xxdoghouseyy", 2, 10},
        {"(ab|a)(b|bc)", "abc", 0, 3},
        {"b*|a", "ab", 0, 1},
    };
    for (size_t i = 0; i < sizeof(ll_cases) / sizeof(ll_cases[0]); ++i) {
        cawk_regex_t *r =
            cawk_regex_compile(ll_cases[i].pat, strlen(ll_cases[i].pat), err, sizeof(err));
        CHECK(r != nullptr, "compile leftmost-longest ERE");
        if (r != nullptr) {
            size_t s = 0, e = 0;
            bool ok = cawk_regex_find(r, ll_cases[i].hay, strlen(ll_cases[i].hay), 0, &s, &e);
            CHECK(ok && s == ll_cases[i].exp_s && e == ll_cases[i].exp_e,
                  "leftmost-longest ERE match span");
            cawk_regex_destroy(r);
        }
    }

    // Literal fast-path regex & cache
    cawk_regex_t *lit = cawk_regex_compile("ERROR", 5, err, sizeof(err));
    CHECK(lit != nullptr && cawk_regex_is_literal(lit, nullptr), "compile literal regex");
    if (lit != nullptr) {
        CHECK(cawk_regex_test(lit, "2026 ERROR boom", 15), "literal regex hit");
        cawk_regex_destroy(lit);
    }

    cawk_regex_cache_t *cache = cawk_regex_cache_new();
    CHECK(cache != nullptr, "regex cache init");
    if (cache != nullptr) {
        const cawk_regex_t *c1 = cawk_regex_cache_get(cache, "[0-9]+", 6, err, sizeof(err));
        const cawk_regex_t *c2 = cawk_regex_cache_get(cache, "[0-9]+", 6, err, sizeof(err));
        CHECK(c1 != nullptr && c1 == c2, "regex cache hit returns same compiled entry");
        cawk_regex_cache_destroy(cache);
    }
}

static void test_parser_static_hints_and_fast_paths(void) {
    cawk_arena_t a;
    cawk_arena_init(&a, 32768);
    char err[256] = {0};

    // 1. END { print NR } -> CAWK_FAST_NR_ONLY, needs_fields == false
    cawk_ast_prog_t ast;
    const char *s1 = "END { print NR }";
    CHECK(cawk_parse(&a, s1, strlen(s1), &ast, err, sizeof(err)), "parse END { print NR }");
    cawk_prog_t *p1 = cawk_compile(&ast, err, sizeof(err));
    CHECK(p1 != nullptr, "compile END { print NR }");
    if (p1 != nullptr) {
        CHECK(!cawk_prog_needs_fields(p1), "END { print NR } does not need fields");
        CHECK(p1->fast_kind == CAWK_FAST_NR_ONLY, "fast_kind == CAWK_FAST_NR_ONLY");
        cawk_prog_destroy(p1);
    }

    // 2. { sum += $3 } END { print sum } -> CAWK_FAST_SUM_FIELD, max_const_field == 3
    const char *s2 = "{ sum += $3 } END { print sum }";
    CHECK(cawk_parse(&a, s2, strlen(s2), &ast, err, sizeof(err)), "parse sum += $3");
    cawk_prog_t *p2 = cawk_compile(&ast, err, sizeof(err));
    CHECK(p2 != nullptr, "compile sum += $3");
    if (p2 != nullptr) {
        CHECK(cawk_prog_needs_fields(p2), "sum += $3 needs fields");
        CHECK(cawk_prog_max_const_field(p2) == 3, "max_const_field == 3");
        CHECK(p2->fast_kind == CAWK_FAST_SUM_FIELD, "fast_kind == CAWK_FAST_SUM_FIELD");
        cawk_prog_destroy(p2);
    }

    // 3. { c[$1]++ } END { print c["a"] } -> CAWK_FAST_ARR_INC_FIELD
    const char *s3 = "{ c[$1]++ } END { print c[\"a\"] }";
    CHECK(cawk_parse(&a, s3, strlen(s3), &ast, err, sizeof(err)), "parse c[$1]++");
    cawk_prog_t *p3 = cawk_compile(&ast, err, sizeof(err));
    CHECK(p3 != nullptr && p3->fast_kind == CAWK_FAST_ARR_INC_FIELD,
          "fast_kind == CAWK_FAST_ARR_INC_FIELD");
    cawk_prog_destroy(p3);

    // 4. { s[$1] += $4 } END { print s["a"] } -> CAWK_FAST_ARR_ADD_FIELD
    const char *s4 = "{ s[$1] += $4 } END { print s[\"a\"] }";
    CHECK(cawk_parse(&a, s4, strlen(s4), &ast, err, sizeof(err)), "parse s[$1] += $4");
    cawk_prog_t *p4 = cawk_compile(&ast, err, sizeof(err));
    CHECK(p4 != nullptr && p4->fast_kind == CAWK_FAST_ARR_ADD_FIELD,
          "fast_kind == CAWK_FAST_ARR_ADD_FIELD");
    cawk_prog_destroy(p4);

    // 5. /ERROR/ { n++ } END { print n } -> CAWK_FAST_LIT_COUNT
    const char *s5 = "/ERROR/ { n++ } END { print n }";
    CHECK(cawk_parse(&a, s5, strlen(s5), &ast, err, sizeof(err)), "parse /ERROR/ { n++ }");
    cawk_prog_t *p5 = cawk_compile(&ast, err, sizeof(err));
    CHECK(p5 != nullptr && p5->fast_kind == CAWK_FAST_LIT_COUNT,
          "fast_kind == CAWK_FAST_LIT_COUNT");
    cawk_prog_destroy(p5);

    // 6. Dynamic $i -> max_const_field == UINT32_MAX
    const char *s6 = "{ for (i = 1; i <= NF; i++) s += $i }";
    CHECK(cawk_parse(&a, s6, strlen(s6), &ast, err, sizeof(err)), "parse dynamic $i");
    cawk_prog_t *p6 = cawk_compile(&ast, err, sizeof(err));
    CHECK(p6 != nullptr && cawk_prog_max_const_field(p6) == UINT32_MAX,
          "dynamic $i sets UINT32_MAX");
    cawk_prog_destroy(p6);

    // 6b. { w += NF } END { print NR, w } -> CAWK_FAST_SUM_NF
    const char *s_nf = "{ w += NF } END { print NR, w }";
    CHECK(cawk_parse(&a, s_nf, strlen(s_nf), &ast, err, sizeof(err)), "parse w += NF");
    cawk_prog_t *p_nf = cawk_compile(&ast, err, sizeof(err));
    CHECK(p_nf != nullptr && p_nf->fast_kind == CAWK_FAST_SUM_NF,
          "fast_kind == CAWK_FAST_SUM_NF");
    cawk_prog_destroy(p_nf);

    // 6c. $6 >= 500 { n++; s += $7 } -> CAWK_FAST_PRED_AGG
    const char *s_pa1 = "$6 >= 500 { n++; s += $7 } END { print n, s }";
    CHECK(cawk_parse(&a, s_pa1, strlen(s_pa1), &ast, err, sizeof(err)), "parse pred agg 1");
    cawk_prog_t *p_pa1 = cawk_compile(&ast, err, sizeof(err));
    CHECK(p_pa1 != nullptr && p_pa1->fast_kind == CAWK_FAST_PRED_AGG && !p_pa1->pred_has_nr &&
              p_pa1->pred_has_field && p_pa1->pred_field_idx == 6 &&
              p_pa1->pred_field_op == CAWK_CMP_GE && p_pa1->pred_act_count == 2,
          "fast_kind == CAWK_FAST_PRED_AGG ($6 >= 500)");
    cawk_prog_destroy(p_pa1);

    // 6d. NR > 1 && $5 == 500 { n++ } -> CAWK_FAST_PRED_AGG
    const char *s_pa2 = "NR > 1 && $5 == 500 { n++ } END { print n }";
    CHECK(cawk_parse(&a, s_pa2, strlen(s_pa2), &ast, err, sizeof(err)), "parse pred agg 2");
    cawk_prog_t *p_pa2 = cawk_compile(&ast, err, sizeof(err));
    CHECK(p_pa2 != nullptr && p_pa2->fast_kind == CAWK_FAST_PRED_AGG && p_pa2->pred_has_nr &&
              p_pa2->pred_nr_op == CAWK_CMP_GT && p_pa2->pred_has_field &&
              p_pa2->pred_field_idx == 5 && p_pa2->pred_field_op == CAWK_CMP_EQ &&
              p_pa2->pred_act_count == 1,
          "fast_kind == CAWK_FAST_PRED_AGG (NR > 1 && $5 == 500)");
    cawk_prog_destroy(p_pa2);

    // 6e. Duplicate target slot disables CAWK_FAST_PRED_AGG
    const char *s_pa_dup = "$1 >= 5 { n++; n++ } END { print n }";
    CHECK(cawk_parse(&a, s_pa_dup, strlen(s_pa_dup), &ast, err, sizeof(err)), "parse dup pred agg");
    cawk_prog_t *p_pa_dup = cawk_compile(&ast, err, sizeof(err));
    CHECK(p_pa_dup != nullptr && p_pa_dup->fast_kind == CAWK_FAST_NONE,
          "duplicate target slot disables CAWK_FAST_PRED_AGG");
    cawk_prog_destroy(p_pa_dup);

    // 7. Parser syntax edge cases: RHS assignment accepted, invalid forms rejected
    const char *ok_rhs = "BEGIN { a == b = 1; print a, b }";
    CHECK(cawk_parse(&a, ok_rhs, strlen(ok_rhs), &ast, err, sizeof(err)),
          "parse RHS assignment a == b = 1");

    static const char *const bad_progs[] = {
        "BEGIN { print () }",
        "BEGIN { (a)++ }",
        "function int() {}",
        "function NF() {}",
        "function f(f) {}",
        "function f(length) {}",
    };
    for (size_t i = 0; i < sizeof(bad_progs) / sizeof(bad_progs[0]); ++i) {
        CHECK(!cawk_parse(&a, bad_progs[i], strlen(bad_progs[i]), &ast, err, sizeof(err)),
              "reject invalid AWK syntax");
    }

    cawk_arena_destroy(&a);
}

static void test_fuzz_regressions(void) {
    // 1. CAWK-1: scan_regex_literal zero-initializes expr->paren (UBSan invalid bool load)
    {
        cawk_arena_t a;
        cawk_arena_init(&a, 16384);
        cawk_ast_prog_t ast = {};
        char err[256];
        const char *repro1 = "/alphi%=f', Na/%=f', Na/, /gBEGAN, /gBEGAN { x a=";
        CHECK(!cawk_parse(&a, repro1, strlen(repro1), &ast, err, sizeof(err)),
              "reject regex lvalue fuzz reproducer cleanly");
        const char *repro2 = "/abc/ %= 1";
        CHECK(!cawk_parse(&a, repro2, strlen(repro2), &ast, err, sizeof(err)),
              "reject /abc/ %= 1 without reading uninitialized bool");
        cawk_arena_destroy(&a);
    }

    // 2. CAWK-3: cawk_fmt_num rejects unsafe OFMT/CONVFMT format strings (%s, %n, %p, huge width)
    {
        cawk_buf_t b;
        cawk_buf_init(&b);
        cawk_fmt_num(&b, 1.5, "%s%s%s%n");
        CHECK(b.len == 3 && memcmp(b.data, "1.5", 3) == 0,
              "unsafe OFMT %s%n falls back safely to %.6g");
        b.len = 0;
        cawk_fmt_num(&b, 1.5, "%99999999f");
        CHECK(b.len == 3 && memcmp(b.data, "1.5", 3) == 0,
              "excessive OFMT width falls back safely to %.6g");
        b.len = 0;
        cawk_fmt_num(&b, 1.5, "%.2f");
        CHECK(b.len == 4 && memcmp(b.data, "1.50", 4) == 0, "valid OFMT %.2f preserved");
        cawk_buf_destroy(&b);
    }

    // 3. CAWK-2 & CAWK-4: VM execution of float-cast-overflow, printf *, OFMT, NF overflow, ARGC
    {
        static const char *const safe_progs[] = {
            "BEGIN { x = sprintf(\"%*.*e %d %u %c\", 92233720368547758075, 255, 3.14, 1e30, -1e30, 1e30) }",
            "BEGIN { x = sprintf(\"%*.*s\", -999999999999999999999, -5, \"hi\") }",
            "BEGIN { OFMT = \"%s%n%p\"; CONVFMT = \"%s%n\"; x = (1.5 \"\") }",
            "BEGIN { x = substr(\"abc\", -1e30, 1e30); y = substr(\"abc\", 1e30, -1e30) }",
            "BEGIN { srand(1e30); srand(-1e30); srand(0/0) }",
            "BEGIN { NF = 1e30 }",
            "BEGIN { NF = 1e308 * 10 }",
            "BEGIN { NF = -1 }",
            "BEGIN { $999999999 = \"x\" }",
            "BEGIN { ARGC = 1e30 }",
            "BEGIN { exit (0/0) }",
            "BEGIN { s=\"aaaaaaaaaa\"; for(i=0;i<25;i++) gsub(\"\", \"AAAAAAAAAA\", s) }",
            "BEGIN { s=\"aaaaaaaaaa\"; for(i=0;i<28;i++) s = s s }",
            "BEGIN { f=\"%1000000s\"; for(i=0;i<7;i++) f=f f; x = sprintf(f, \"a\") }",
            "function f(n){return f(n+1)} BEGIN{f(0)}",
            "BEGIN { x = (\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa!\" ~ /(a+)+$/) }",
        };
        for (size_t i = 0; i < sizeof(safe_progs) / sizeof(safe_progs[0]); ++i) {
            cawk_arena_t a;
            cawk_arena_init(&a, 16384);
            cawk_ast_prog_t ast = {};
            char err[256];
            CHECK(cawk_parse(&a, safe_progs[i], strlen(safe_progs[i]), &ast, err, sizeof(err)),
                  "parse fuzz regression AWK program");
            cawk_prog_t *prog = cawk_compile(&ast, err, sizeof(err));
            CHECK(prog != nullptr, "compile fuzz regression AWK program");
            if (prog != nullptr) {
                cawk_config_t cfg = {
                    .safe_mode = true,
                    .argv0 = "cawk",
                    .step_limit = 4096,
                    .quiet_errors = true,
                };
                int rc = cawk_vm_run(prog, &cfg);
                CHECK(rc == 0 || rc == 2, "run fuzz regression AWK program safely");
                cawk_prog_destroy(prog);
            }
            cawk_arena_destroy(&a);
        }

        // Verify expansion bombs & NF=Inf/NaN explicitly return error rc == 2 (not silent 0)
        static const char *const must_error_progs[] = {
            "BEGIN { NF = 1e308 * 10 }",
            "BEGIN { NF = -1 }",
            "BEGIN { $999999999 = \"x\" }",
            "BEGIN { s=\"aaaaaaaaaa\"; for(i=0;i<25;i++) gsub(\"\", \"AAAAAAAAAA\", s) }",
            "BEGIN { s=\"aaaaaaaaaa\"; for(i=0;i<28;i++) s = s s }",
            "BEGIN { f=\"%1000000s\"; for(i=0;i<7;i++) f=f f; x = sprintf(f, \"a\") }",
            "function f(n){return f(n+1)} BEGIN{f(0)}",
        };
        for (size_t i = 0; i < sizeof(must_error_progs) / sizeof(must_error_progs[0]); ++i) {
            cawk_arena_t a;
            cawk_arena_init(&a, 16384);
            cawk_ast_prog_t ast = {};
            char err[256];
            CHECK(cawk_parse(&a, must_error_progs[i], strlen(must_error_progs[i]), &ast, err,
                             sizeof(err)),
                  "parse must-error regression AWK program");
            cawk_prog_t *prog = cawk_compile(&ast, err, sizeof(err));
            CHECK(prog != nullptr, "compile must-error regression AWK program");
            if (prog != nullptr) {
                cawk_config_t cfg = {
                    .safe_mode = true,
                    .argv0 = "cawk",
                    .step_limit = 4096,
                    .quiet_errors = true,
                };
                int rc = cawk_vm_run(prog, &cfg);
                CHECK(rc == 2, "must-error AWK bomb/overflow cleanly exits 2");
                cawk_prog_destroy(prog);
            }
            cawk_arena_destroy(&a);
        }
    }
}

static void test_round4_uaf_and_cli_regressions(void) {
    // 1. Borrowed-field UAF regressions:
    //    - sub/gsub with repl=$1 when $0 is dirty (vm_rebuild_dollar0 frees fields[0].owned)
    //    - OFS = $1 when $0 is dirty (vm_before_builtin_store materializes stack & frees field)
    //    - x = ($0 = $1) and x = ($1 = $1) (OP_STORE_FIELD without POP frees borrowed val)
    static const char *const uaf_progs[] = {
        "{ sub(/a*/, \"X\", $1); sub(/b/, $1) }",
        "{ $1 = \"hello_world_long_owned_field\"; sub(/b/, $1); gsub(/x/, $1, $0) }",
        "{ $1 = \"hello_world_long_owned_field\"; i = 0; sub(/b/, $1, $i) }",
        "{ $1 = \"hello_world_long_owned_field\"; OFS = $1; s = $0 }",
        "{ $1 = \"hello_world_long_owned_field\"; x = ($0 = $1); y = ($1 = $1); z = x y }",
        "BEGIN { RS=\"[0-9]+\"; FS=\"[,;:]+\" } { a[NR,$1,$2]=$0 } END { delete a }",
        "BEGIN { SUBSEP=\"@@\"; a[1,2,3]=42; delete a[1,2,3]; SUBSEP=\"\"; a[1,2]=7; delete a }",
        "BEGIN { OFMT=\"%n%999999s\"; CONVFMT=\"%s\"; x = sprintf(\"%c %a %g %e %x %d\", 65, 1.5, log(-1), exp(1000), -exp(1000), -9223372036854775808) }",
    };

    char tmp_path[] = "/tmp/cawk_r4_uaf_XXXXXX";
    int tfd = mkstemp(tmp_path);
    CHECK(tfd >= 0, "create temp input file for round4 UAF regression");
    if (tfd >= 0) {
        const char *sample = "aabbb123,def;ghi456\nhello world\n";
        ssize_t wr = write(tfd, sample, strlen(sample));
        CHECK(wr == (ssize_t)strlen(sample), "write sample input");
        close(tfd);

        for (size_t i = 0; i < sizeof(uaf_progs) / sizeof(uaf_progs[0]); ++i) {
            cawk_arena_t a;
            cawk_arena_init(&a, 16384);
            cawk_ast_prog_t ast = {};
            char err[256];
            CHECK(cawk_parse(&a, uaf_progs[i], strlen(uaf_progs[i]), &ast, err, sizeof(err)),
                  "parse round4 UAF regression AWK program");
            cawk_prog_t *prog = cawk_compile(&ast, err, sizeof(err));
            CHECK(prog != nullptr, "compile round4 UAF regression AWK program");
            if (prog != nullptr) {
                char *ops[1] = {tmp_path};
                cawk_config_t cfg = {
                    .operands = ops,
                    .operand_count = 1,
                    .safe_mode = true,
                    .argv0 = "cawk",
                    .step_limit = 8192,
                    .quiet_errors = true,
                };
                int rc = cawk_vm_run(prog, &cfg);
                CHECK(rc == 0, "round4 UAF regression program runs cleanly under ASan");
                cawk_prog_destroy(prog);
            }
            cawk_arena_destroy(&a);
        }
        unlink(tmp_path);
    }

    // 2. CLI NULL argv / argv[i] hardening (Clang Static Analyzer)
    {
        cawk_config_t cfg = {};
        CHECK(cawk_cli_parse(2, nullptr, &cfg) == 2, "cawk_cli_parse handles nullptr argv");
        cawk_config_destroy(&cfg);

        char *null_prog[2] = {(char *)"cawk", nullptr};
        CHECK(cawk_cli_parse(2, null_prog, &cfg) == 2, "cawk_cli_parse handles nullptr program");
        cawk_config_destroy(&cfg);

        char *null_op[3] = {(char *)"cawk", (char *)"BEGIN{}", nullptr};
        CHECK(cawk_cli_parse(3, null_op, &cfg) == 0 && cfg.operand_count == 1 &&
                  cfg.operands[0] != nullptr && cfg.operands[0][0] == '\0',
              "cawk_cli_parse handles nullptr operand safely");
        cawk_config_destroy(&cfg);
    }
}

static void test_round5_upstream_regressions(void) {
    // 1. onetrueawk/awk#270: -v RS='\x00' and -v RS='\0' must preserve 1-byte NUL RS
    //    (splitting NUL-delimited records instead of falling back to paragraph mode!)
    {
        char in_path[] = "/tmp/cawk_r5_nul_XXXXXX";
        int fd = mkstemp(in_path);
        CHECK(fd >= 0, "create temp NUL-delimited file");
        if (fd >= 0) {
            const char data[] = "rec1\nstill1\0rec2\0rec3\0";
            ssize_t wr = write(fd, data, sizeof(data) - 1);
            CHECK(wr == (ssize_t)(sizeof(data) - 1), "write NUL records");
            close(fd);

            static const char *const rs_args[2] = {"RS=\\x00", "RS=\\0"};
            for (int k = 0; k < 2; ++k) {
                char *argv_cli[] = {
                    (char *)"cawk",
                    (char *)"-v",
                    (char *)rs_args[k],
                    (char *)"END { exit (NR == 3 && length(RS) == 1 ? 0 : 1) }",
                    in_path,
                    nullptr,
                };
                cawk_config_t cfg = {};
                CHECK(cawk_cli_parse(5, argv_cli, &cfg) == 0, "parse -v RS=\\x00/\\0");
                CHECK(cfg.var_count == 1 && cfg.vars[0].value_len == 1 &&
                          cfg.vars[0].value[0] == '\0',
                      "cawk_var_assign_t preserves 1-byte NUL value_len");

                cawk_arena_t a;
                cawk_arena_init(&a, 16384);
                cawk_ast_prog_t ast = {};
                char err[256] = {};
                CHECK(cawk_parse(&a, cfg.prog_src, cfg.prog_len, &ast, err, sizeof(err)),
                      "parse NUL RS program");
                cawk_prog_t *prog = cawk_compile(&ast, err, sizeof(err));
                CHECK(prog != nullptr, "compile NUL RS program");
                if (prog != nullptr) {
                    int rc = cawk_vm_run(prog, &cfg);
                    CHECK(rc == 0, "NUL RS splits 3 records with length(RS)==1");
                    cawk_prog_destroy(prog);
                }
                cawk_arena_destroy(&a);
                cawk_config_destroy(&cfg);
            }
            unlink(in_path);
        }
    }

    // 2. `delete ARGV` must not crash or misbehave
    {
        const char *src = "BEGIN { delete ARGV; ARGC = 1; exit 0 }";
        cawk_arena_t a;
        cawk_arena_init(&a, 16384);
        cawk_ast_prog_t ast = {};
        char err[256] = {};
        CHECK(cawk_parse(&a, src, strlen(src), &ast, err, sizeof(err)), "parse delete ARGV");
        cawk_prog_t *prog = cawk_compile(&ast, err, sizeof(err));
        CHECK(prog != nullptr, "compile delete ARGV");
        if (prog != nullptr) {
            char *ops[1] = {(char *)"/nonexistent_never_opened"};
            cawk_config_t cfg = {
                .operands = ops,
                .operand_count = 1,
                .argv0 = (char *)"cawk",
                .quiet_errors = true,
            };
            int rc = cawk_vm_run(prog, &cfg);
            CHECK(rc == 0, "delete ARGV succeeds cleanly");
            cawk_prog_destroy(prog);
        }
        cawk_arena_destroy(&a);
    }

    // 3. `getline < dir` on a directory must return -1 (not hang or return 0)
    {
        char dir_tmpl[] = "/tmp/cawk_r5_dir_XXXXXX";
        CHECK(mkdtemp(dir_tmpl) != nullptr, "mkdtemp for getline < dir test");
        char prog_buf[512];
        snprintf(prog_buf, sizeof(prog_buf),
                 "BEGIN { r = (getline x < \"%s\"); close(\"%s\"); exit (r == -1 ? 0 : 1) }",
                 dir_tmpl, dir_tmpl);
        cawk_arena_t a;
        cawk_arena_init(&a, 16384);
        cawk_ast_prog_t ast = {};
        char err[256] = {};
        CHECK(cawk_parse(&a, prog_buf, strlen(prog_buf), &ast, err, sizeof(err)),
              "parse getline < dir");
        cawk_prog_t *prog = cawk_compile(&ast, err, sizeof(err));
        CHECK(prog != nullptr, "compile getline < dir");
        if (prog != nullptr) {
            cawk_config_t cfg = {
                .argv0 = (char *)"cawk",
                .quiet_errors = true,
            };
            int rc = cawk_vm_run(prog, &cfg);
            CHECK(rc == 0, "getline < dir returns -1");
            cawk_prog_destroy(prog);
        }
        cawk_arena_destroy(&a);
        rmdir(dir_tmpl);
    }
}

static void test_csv_mode(void) {
    // 1. CLI parsing of --csv
    {
        char *argv_cli[] = {(char *)"cawk", (char *)"--csv", (char *)"{ print $1 }", nullptr};
        cawk_config_t cfg = {};
        CHECK(cawk_cli_parse(3, argv_cli, &cfg) == 0 && cfg.csv_mode,
              "cawk_cli_parse enables csv_mode on --csv");
        cawk_config_destroy(&cfg);
    }

    // 2. RFC-4180 record & field parsing: quoted commas, "" escapes, CRLF/LF, multiline,
    //    empty lines, single comma, trailing comma, UTF-8, and getline
    {
        char csv_path[] = "/tmp/cawk_csv_unit_XXXXXX";
        int fd = mkstemp(csv_path);
        CHECK(fd >= 0, "create temp CSV file for unit test");
        if (fd >= 0) {
            const char csv_data[] =
                "a,\"b,c\",\"d\"\"e\"\r\n"
                "\"line1\nline2\",42,\n"
                "\r\n"
                ",\n"
                "\"\",\"\"\"\",\"caf\xC3\xA9, \xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E\"\n"
                "\"multi\r\nbreak\",last";
            ssize_t wr = write(fd, csv_data, sizeof(csv_data) - 1);
            CHECK(wr == (ssize_t)(sizeof(csv_data) - 1), "write RFC-4180 CSV fixture");
            close(fd);

            const char *prog_src =
                "NR == 1 { ok += (NF == 3 && $1 == \"a\" && $2 == \"b,c\" && $3 == \"d\\\"e\") }\n"
                "NR == 2 { ok += (NF == 3 && $1 == \"line1\\nline2\" && $2 == 42 && $3 == \"\") }\n"
                "NR == 3 { ok += (NF == 0 && $0 == \"\") }\n"
                "NR == 4 { ok += (NF == 2 && $1 == \"\" && $2 == \"\") }\n"
                "NR == 5 { ok += (NF == 3 && $1 == \"\" && $2 == \"\\\"\" && "
                "$3 == \"caf\xC3\xA9, \xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E\") }\n"
                "NR == 6 { ok += (NF == 2 && $1 == \"multi\\r\\nbreak\" && $2 == \"last\") }\n"
                "END { exit (NR == 6 && ok == 6 && FS == \",\" ? 0 : 1) }";

            cawk_arena_t a;
            cawk_arena_init(&a, 16384);
            cawk_ast_prog_t ast = {};
            char err[256] = {};
            CHECK(cawk_parse(&a, prog_src, strlen(prog_src), &ast, err, sizeof(err)),
                  "parse CSV validation program");
            cawk_prog_t *prog = cawk_compile(&ast, err, sizeof(err));
            CHECK(prog != nullptr, "compile CSV validation program");
            if (prog != nullptr) {
                char *ops[1] = {csv_path};
                cawk_config_t cfg = {
                    .csv_mode = true,
                    .operands = ops,
                    .operand_count = 1,
                    .argv0 = (char *)"cawk",
                    .quiet_errors = true,
                };
                int rc = cawk_vm_run(prog, &cfg);
                CHECK(rc == 0, "RFC-4180 CSV parsing matches expected NR/NF/$1..$NF");
                cawk_prog_destroy(prog);
            }
            cawk_arena_destroy(&a);

            // Fast-path bypass check: { s += $2 } must not split inside quoted commas!
            const char *fast_src = "{ s += $2 } END { exit (s == 42 ? 0 : 1) }";
            cawk_arena_init(&a, 16384);
            memset(&ast, 0, sizeof(ast));
            CHECK(cawk_parse(&a, fast_src, strlen(fast_src), &ast, err, sizeof(err)),
                  "parse CSV fast-path bypass program");
            prog = cawk_compile(&ast, err, sizeof(err));
            CHECK(prog != nullptr && prog->fast_kind == CAWK_FAST_SUM_FIELD,
                  "sum-field program compiles with CAWK_FAST_SUM_FIELD");
            if (prog != nullptr) {
                char *ops[1] = {csv_path};
                cawk_config_t cfg = {
                    .csv_mode = true,
                    .operands = ops,
                    .operand_count = 1,
                    .argv0 = (char *)"cawk",
                    .quiet_errors = true,
                };
                int rc = cawk_vm_run(prog, &cfg);
                CHECK(rc == 0, "--csv cleanly bypasses non-CSV fused fast path");
                cawk_prog_destroy(prog);
            }
            cawk_arena_destroy(&a);

            // getline honors --csv (including multiline quoted fields)
            char gl_prog[512];
            snprintf(gl_prog, sizeof(gl_prog),
                     "BEGIN {\n"
                     "  r1 = (getline < \"%s\"); ok += (r1 == 1 && NF == 3 && $2 == \"b,c\")\n"
                     "  r2 = (getline < \"%s\"); ok += (r2 == 1 && NF == 3 && $1 == \"line1\\nline2\")\n"
                     "  r3 = (getline v < \"%s\"); ok += (r3 == 1 && v == \"\")\n"
                     "  close(\"%s\")\n"
                     "  exit (ok == 3 ? 0 : 1)\n"
                     "}",
                     csv_path, csv_path, csv_path, csv_path);
            cawk_arena_init(&a, 16384);
            memset(&ast, 0, sizeof(ast));
            CHECK(cawk_parse(&a, gl_prog, strlen(gl_prog), &ast, err, sizeof(err)),
                  "parse CSV getline program");
            prog = cawk_compile(&ast, err, sizeof(err));
            CHECK(prog != nullptr, "compile CSV getline program");
            if (prog != nullptr) {
                cawk_config_t cfg = {
                    .csv_mode = true,
                    .argv0 = (char *)"cawk",
                    .quiet_errors = true,
                };
                int rc = cawk_vm_run(prog, &cfg);
                CHECK(rc == 0, "getline honors --csv for multiline quoted records");
                cawk_prog_destroy(prog);
            }
            cawk_arena_destroy(&a);

            unlink(csv_path);
        }
    }

    // 3. Chunk-boundary refill (>256 KiB) with CRLF, escaped quotes, and multiline quoted field
    {
        char big_path[] = "/tmp/cawk_csv_chunk_XXXXXX";
        int fd = mkstemp(big_path);
        CHECK(fd >= 0, "create chunk-boundary CSV temp file");
        if (fd >= 0) {
            // Place a quoted multiline field + "" + \r\n right across 262144-byte boundary
            const size_t pad_len = 262135;
            char *pad = (char *)malloc(pad_len);
            CHECK(pad != nullptr, "allocate chunk-boundary padding");
            if (pad != nullptr) {
                memset(pad, 'x', pad_len);
                (void)write(fd, "\"", 1);
                (void)write(fd, pad, pad_len);
                const char tail[] = "\"\"\nstill\",99\r\nsecond,\"a,b\"\r\n";
                (void)write(fd, tail, sizeof(tail) - 1);
                free(pad);
            }
            close(fd);

            const char *src =
                "NR == 1 { ok += (NF == 2 && length($1) == 262142 && $2 == 99) }\n"
                "NR == 2 { ok += (NF == 2 && $1 == \"second\" && $2 == \"a,b\") }\n"
                "END { exit (NR == 2 && ok == 2 ? 0 : 1) }";
            cawk_arena_t a;
            cawk_arena_init(&a, 16384);
            cawk_ast_prog_t ast = {};
            char err[256] = {};
            CHECK(cawk_parse(&a, src, strlen(src), &ast, err, sizeof(err)),
                  "parse chunk-boundary CSV program");
            cawk_prog_t *prog = cawk_compile(&ast, err, sizeof(err));
            CHECK(prog != nullptr, "compile chunk-boundary CSV program");
            if (prog != nullptr) {
                char *ops[1] = {big_path};
                cawk_config_t cfg = {
                    .csv_mode = true,
                    .operands = ops,
                    .operand_count = 1,
                    .argv0 = (char *)"cawk",
                    .quiet_errors = true,
                };
                int rc = cawk_vm_run(prog, &cfg);
                CHECK(rc == 0, "CSV chunk-boundary multiline + escape + CRLF parses accurately");
                cawk_prog_destroy(prog);
            }
            cawk_arena_destroy(&a);
            unlink(big_path);
        }
    }

    // 4. CAWK_MAX_FIELDS cap enforcement on crafted huge-field CSV line
    {
        char cap_path[] = "/tmp/cawk_csv_cap_XXXXXX";
        int fd = mkstemp(cap_path);
        CHECK(fd >= 0, "create CAWK_MAX_FIELDS CSV temp file");
        if (fd >= 0) {
            const size_t ncommas = CAWK_MAX_FIELDS + 5;
            char *buf = (char *)malloc(ncommas + 1);
            CHECK(buf != nullptr, "allocate comma flood buffer");
            if (buf != nullptr) {
                memset(buf, ',', ncommas);
                buf[ncommas] = '\n';
                size_t off = 0;
                while (off < ncommas + 1) {
                    ssize_t w = write(fd, buf + off, (ncommas + 1) - off);
                    if (w <= 0) {
                        break;
                    }
                    off += (size_t)w;
                }
                free(buf);
            }
            close(fd);

            const char *src = "{ n = NF }";
            cawk_arena_t a;
            cawk_arena_init(&a, 16384);
            cawk_ast_prog_t ast = {};
            char err[256] = {};
            CHECK(cawk_parse(&a, src, strlen(src), &ast, err, sizeof(err)),
                  "parse CSV field-cap program");
            cawk_prog_t *prog = cawk_compile(&ast, err, sizeof(err));
            CHECK(prog != nullptr, "compile CSV field-cap program");
            if (prog != nullptr) {
                char *ops[1] = {cap_path};
                cawk_config_t cfg = {
                    .csv_mode = true,
                    .operands = ops,
                    .operand_count = 1,
                    .argv0 = (char *)"cawk",
                    .quiet_errors = true,
                };
                int rc = cawk_vm_run(prog, &cfg);
                CHECK(rc == 2, "--csv enforces CAWK_MAX_FIELDS cleanly with exit code 2");
                cawk_prog_destroy(prog);
            }
            cawk_arena_destroy(&a);
            unlink(cap_path);
        }
    }
}

static void test_time_builtins(void) {
    // 1. Parser / compiler arity & reserved-name validation
    {
        static const char *const bad_progs[] = {
            "BEGIN { x = systime(1) }",
            "BEGIN { x = mktime() }",
            "BEGIN { x = mktime(\"2024 01 01 00 00 00\", 1, 2) }",
            "BEGIN { x = strftime(\"%Y\", 0, 1, 2) }",
            "function systime() { return 1 }",
            "function mktime(x) { return x }",
            "function strftime(x) { return x }",
        };
        for (size_t i = 0; i < sizeof(bad_progs) / sizeof(bad_progs[0]); ++i) {
            cawk_arena_t a;
            cawk_arena_init(&a, 8192);
            cawk_ast_prog_t ast = {};
            char err[256] = {};
            bool parsed = cawk_parse(&a, bad_progs[i], strlen(bad_progs[i]), &ast, err, sizeof(err));
            cawk_prog_t *prog = parsed ? cawk_compile(&ast, err, sizeof(err)) : nullptr;
            CHECK(prog == nullptr, "invalid time builtin usage is rejected");
            if (prog != nullptr) {
                cawk_prog_destroy(prog);
            }
            cawk_arena_destroy(&a);
        }
    }

    // 2. Runtime correctness: systime(), mktime(), strftime(), roundtrip, hardening
    {
        const char *src =
            "BEGIN {\n"
            "  now = systime()\n"
            "  ok += (now >= 1700000000 && now < 4102444800)\n"
            "  ok += (mktime(\"1970 01 01 00 00 00\", 1) == 0)\n"
            "  ok += (mktime(\"2024 02 29 12 34 56\", 1) == 1709210096)\n"
            "  ok += (mktime(\"1969 12 31 00 00 00\", 1) == -86400)\n"
            "  ok += (mktime(\"2024 03 00 00 00 00\", 1) == mktime(\"2024 02 29 00 00 00\", 1))\n"
            "  ok += (mktime(\"2024 13 01 00 00 00\", 1) == mktime(\"2025 01 01 00 00 00\", 1))\n"
            "  ok += (mktime(\"\", 1) == -1)\n"
            "  ok += (mktime(\"2024 01 01\", 1) == -1)\n"
            "  ok += (mktime(\"2024 01 01 00 00 00 0 0\", 1) == -1)\n"
            "  ok += (mktime(\"2024-01-01 00:00:00\", 1) == -1)\n"
            "  ok += (mktime(\"2024 01 01 00 00 00x\", 1) == -1)\n"
            "  ok += (mktime(\"-2147483648 01 01 00 00 00\", 1) == -1)\n"
            "  ok += (mktime(\"2147483647 01 01 00 00 00\", 1) == -1)\n"
            "  ok += (mktime(\"2024 -2147483648 01 00 00 00\", 1) == -1)\n"
            "  ok += (mktime(\"99999999999999999999 01 01 00 00 00\", 1) == -1)\n"
            "  ok += (mktime(\"2024 01 01\\0 00 00 00\", 1) == -1)\n"
            "  ok += (strftime(\"%Y-%m-%dT%H:%M:%SZ\", 0, 1) == \"1970-01-01T00:00:00Z\")\n"
            "  ok += (strftime(\"%Y %m %d %H %M %S\", mktime(\"2025 07 04 18 45 09\", 1), 1) == "
            "\"2025 07 04 18 45 09\")\n"
            "  ok += (length(strftime()) > 10)\n"
            "  ok += (length(strftime(\"%Y\")) == 4)\n"
            "  ok += (strftime(\"\", 0, 1) == \"\")\n"
            "  ok += (strftime(\"%Y\\0%m\", 0, 1) == \"\")\n"
            "  ok += (strftime(\"%Y\", -62135596801, 1) == \"\")\n"
            "  ok += (strftime(\"%Y\", 253402300800, 1) == \"\")\n"
            "  ok += (strftime(\"%Y\", 1e309, 1) == \"\")\n"
            "  ok += (strftime(\"%Y\", -1e309, 1) == \"\")\n"
            "  ok += (strftime(\"%Y\", sqrt(-1), 1) == \"\")\n"
            "  y1 = strftime(\"%Y-%m-%d %H:%M:%S\", -62135596800, 1)\n"
            "  ok += (y1 == \"0001-01-01 00:00:00\" || y1 == \"1-01-01 00:00:00\")\n"
            "  ok += (strftime(\"%Y-%m-%d %H:%M:%S\", 253402300799, 1) == \"9999-12-31 23:59:59\")\n"
            "  PROCINFO[\"strftime\"] = \"%Y\"\n"
            "  ok += (length(strftime()) == 4)\n"
            "  bigfmt = \"\"\n"
            "  for (i = 0; i < 64; i++) bigfmt = bigfmt \"%Y-\"\n"
            "  ok += (length(strftime(bigfmt, 0, 1)) == 64 * 5)\n"
            "  exit (ok == 31 ? 0 : 1)\n"
            "}";
        cawk_arena_t a;
        cawk_arena_init(&a, 16384);
        cawk_ast_prog_t ast = {};
        char err[256] = {};
        CHECK(cawk_parse(&a, src, strlen(src), &ast, err, sizeof(err)),
              "parse time builtins test program");
        cawk_prog_t *prog = cawk_compile(&ast, err, sizeof(err));
        CHECK(prog != nullptr, "compile time builtins test program");
        if (prog != nullptr) {
            cawk_config_t cfg = {
                .argv0 = (char *)"cawk",
                .quiet_errors = true,
            };
            int rc = cawk_vm_run(prog, &cfg);
            CHECK(rc == 0, "systime/mktime/strftime all 31 unit checks pass");
            cawk_prog_destroy(prog);
        }
        cawk_arena_destroy(&a);
    }
}

int main(void) {
    test_simd_primitives();
    test_values_and_posix_rules();
    test_robin_hood_arrays();
    test_regex_and_leftmost_longest();
    test_parser_static_hints_and_fast_paths();
    test_fuzz_regressions();
    test_round4_uaf_and_cli_regressions();
    test_round5_upstream_regressions();
    test_csv_mode();
    test_time_builtins();

    printf("cawk unit tests: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
