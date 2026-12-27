#include "cuniq.h"

#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#ifndef MAP_ANONYMOUS
#define MAP_ANONYMOUS MAP_ANON
#endif

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (cond) {                                                                                \
            g_pass++;                                                                              \
        } else {                                                                                   \
            g_fail++;                                                                              \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                        \
        }                                                                                          \
    } while (0)

// Run cuniq_run_fd via a regular file (exercises mmap zero-copy path)
static int run_mmap(const cuniq_cfg_t *cfg, const char *input, size_t in_len, ag_buf_t *out) {
    char in_tmpl[] = "/tmp/cuniq_in_XXXXXX";
    char out_tmpl[] = "/tmp/cuniq_out_XXXXXX";
    int in_fd = mkstemp(in_tmpl);
    if (in_fd < 0) {
        return -1;
    }
    unlink(in_tmpl);
    int out_fd = mkstemp(out_tmpl);
    if (out_fd < 0) {
        close(in_fd);
        return -1;
    }
    unlink(out_tmpl);

    if (in_len > 0u && !ag_write_all_fd(in_fd, input, in_len)) {
        close(in_fd);
        close(out_fd);
        return -1;
    }
    lseek(in_fd, 0, SEEK_SET);

    int rc = cuniq_run_fd(cfg, in_fd, out_fd);
    lseek(out_fd, 0, SEEK_SET);
    (void)ag_read_all_fd(out_fd, out);
    close(in_fd);
    close(out_fd);
    return rc;
}

// Run cuniq_run_fd via a real POSIX pipe (exercises 256 KiB streaming ring-buffer path)
static int run_pipe(const cuniq_cfg_t *cfg, const char *input, size_t in_len, ag_buf_t *out) {
    int pfd[2];
    if (pipe(pfd) != 0) {
        return -1;
    }
    char out_tmpl[] = "/tmp/cuniq_pout_XXXXXX";
    int out_fd = mkstemp(out_tmpl);
    if (out_fd < 0) {
        close(pfd[0]);
        close(pfd[1]);
        return -1;
    }
    unlink(out_tmpl);

    pid_t pid = fork();
    if (pid < 0) {
        close(pfd[0]);
        close(pfd[1]);
        close(out_fd);
        return -1;
    }
    if (pid == 0) {
        close(pfd[0]);
        close(out_fd);
        if (in_len > 0u) {
            (void)ag_write_all_fd(pfd[1], input, in_len);
        }
        close(pfd[1]);
        _exit(0);
    }

    close(pfd[1]);
    int rc = cuniq_run_fd(cfg, pfd[0], out_fd);
    close(pfd[0]);
    int status = 0;
    (void)waitpid(pid, &status, 0);

    lseek(out_fd, 0, SEEK_SET);
    (void)ag_read_all_fd(out_fd, out);
    close(out_fd);
    return rc;
}

static void check_both(const cuniq_cfg_t *cfg, const char *in, size_t in_len, const char *exp,
                       size_t exp_len) {
    ag_buf_t out_m;
    ag_buf_t out_p;
    ag_buf_init(&out_m);
    ag_buf_init(&out_p);

    int rc_m = run_mmap(cfg, in, in_len, &out_m);
    int rc_p = run_pipe(cfg, in, in_len, &out_p);

    CHECK(rc_m == 0);
    CHECK(rc_p == 0);
    CHECK(out_m.len == exp_len);
    CHECK(out_p.len == exp_len);
    if (exp_len > 0u && out_m.len == exp_len) {
        CHECK(memcmp(out_m.data, exp, exp_len) == 0);
    }
    if (exp_len > 0u && out_p.len == exp_len) {
        CHECK(memcmp(out_p.data, exp, exp_len) == 0);
    }

    ag_buf_destroy(&out_m);
    ag_buf_destroy(&out_p);
}

static void check_both_str(const cuniq_cfg_t *cfg, const char *in, const char *exp) {
    check_both(cfg, in, strlen(in), exp, strlen(exp));
}

static void test_simd_icase_and_hash(void) {
    // Exhaustive single-byte ASCII case folding verification across all 256x256 pairs
    for (int a = 0; a < 256; ++a) {
        char ca = (char)a;
        int la = (a >= 'A' && a <= 'Z') ? (a + 32) : a;
        for (int b = 0; b < 256; ++b) {
            char cb = (char)b;
            int lb = (b >= 'A' && b <= 'Z') ? (b + 32) : b;
            bool expected = (la == lb);
            if (cuniq_eq_icase(&ca, &cb, 1u) != expected) {
                g_fail++;
                fprintf(stderr, "FAIL icase pair (%d, %d)\n", a, b);
                return;
            }
        }
    }
    g_pass++;

    // Multi-length icase equality (tests scalar, 8B SWAR, 16B NEON/SSE2, 32B AVX2)
    char buf_up[128];
    char buf_lo[128];
    for (size_t i = 0; i < sizeof(buf_up); ++i) {
        if ((i % 3u) == 0u) {
            buf_up[i] = (char)('A' + (i % 26u));
            buf_lo[i] = (char)('a' + (i % 26u));
        } else if ((i % 3u) == 1u) {
            buf_up[i] = (char)('0' + (i % 10u));
            buf_lo[i] = buf_up[i];
        } else {
            buf_up[i] = (char)(0x80u + (i % 64u)); // high bytes must not fold
            buf_lo[i] = buf_up[i];
        }
    }
    for (size_t len = 0; len <= sizeof(buf_up); ++len) {
        CHECK(cuniq_eq_icase(buf_up, buf_lo, len));
        CHECK(cuniq_hash_bytes_icase(buf_up, len) == cuniq_hash_bytes(buf_lo, len));
        CHECK(cuniq_hash_bytes_icase(buf_lo, len) == cuniq_hash_bytes(buf_lo, len));
    }

    // Mismatch at every position in a 65-byte buffer
    for (size_t pos = 0; pos < 65u; ++pos) {
        char mod[65];
        memcpy(mod, buf_lo, 65u);
        mod[pos] = (char)(mod[pos] ^ 0x01); // flip bit 0 -> guaranteed different even under icase
        CHECK(!cuniq_eq_icase(buf_up, mod, 65u));
    }

    // Delimiter search at every position 0..70
    char scan[72];
    memset(scan, 'x', sizeof(scan));
    CHECK(cuniq_find_delim(scan, scan + sizeof(scan), (uint8_t)'\n') == nullptr);
    for (size_t pos = 0; pos < sizeof(scan); ++pos) {
        scan[pos] = '\n';
        const char *found = cuniq_find_delim(scan, scan + sizeof(scan), (uint8_t)'\n');
        CHECK(found == scan + pos);
        scan[pos] = '\0';
        found = cuniq_find_delim(scan, scan + sizeof(scan), 0u);
        CHECK(found == scan + pos);
        scan[pos] = 'x';
    }
}

static void test_fmt_count(void) {
    static const uint64_t vals[] = {
        0ULL,       1ULL,        9ULL,         10ULL,       99ULL,        100ULL,
        999999ULL,  1000000ULL,  9999999ULL,   10000000ULL, 999999999ULL, UINT64_MAX,
    };
    for (size_t i = 0; i < sizeof(vals) / sizeof(vals[0]); ++i) {
        char got[24];
        char exp[32];
        size_t glen = cuniq_fmt_count(got, vals[i]);
        int elen = snprintf(exp, sizeof(exp), "%7llu ", (unsigned long long)vals[i]);
        CHECK(elen > 0 && glen == (size_t)elen);
        CHECK(memcmp(got, exp, glen) == 0);
    }
}

static void test_adjacent_basic(void) {
    cuniq_cfg_t cfg;

    // Default dedup
    cuniq_cfg_init(&cfg);
    check_both_str(&cfg, "a\na\nb\nc\nc\nc\na\n", "a\nb\nc\na\n");

    // Empty input & single empty line & multiple empty lines
    check_both_str(&cfg, "", "");
    check_both_str(&cfg, "\n", "\n");
    check_both_str(&cfg, "\n\n\n", "\n");

    // Missing final newline (unique and duplicate last line)
    check_both_str(&cfg, "a\na\nb", "a\nb\n");
    check_both_str(&cfg, "a\na", "a\n");
    check_both_str(&cfg, "solo", "solo\n");

    // -c / --count
    cuniq_cfg_init(&cfg);
    cfg.count = true;
    check_both_str(&cfg, "a\na\nb\nc\nc\nc\n",
                   "      2 a\n"
                   "      1 b\n"
                   "      3 c\n");
    check_both_str(&cfg, "a\na\nb",
                   "      2 a\n"
                   "      1 b\n");

    // -d / --repeated
    cuniq_cfg_init(&cfg);
    cfg.repeated = true;
    check_both_str(&cfg, "a\na\nb\nc\nc\n", "a\nc\n");

    // -c -d
    cfg.count = true;
    check_both_str(&cfg, "a\na\nb\nc\nc\n",
                   "      2 a\n"
                   "      2 c\n");

    // -u / --unique
    cuniq_cfg_init(&cfg);
    cfg.unique = true;
    check_both_str(&cfg, "a\na\nb\nc\nc\nd\n", "b\nd\n");

    // -d -u (emits nothing)
    cuniq_cfg_init(&cfg);
    cfg.repeated = true;
    cfg.unique = true;
    check_both_str(&cfg, "a\na\nb\n", "");
}

static void test_all_repeated_and_icase(void) {
    cuniq_cfg_t cfg;

    // -D (none)
    cuniq_cfg_init(&cfg);
    cfg.all_repeated = true;
    cfg.all_dup_mode = CUNIQ_ALL_DUP_NONE;
    check_both_str(&cfg, "a\na\nb\nc\nc\nc\nd\n", "a\na\nc\nc\nc\n");

    // --all-repeated=prepend
    cfg.all_dup_mode = CUNIQ_ALL_DUP_PREPEND;
    check_both_str(&cfg, "a\na\nb\nc\nc\n", "\na\na\n\nc\nc\n");
    check_both_str(&cfg, "a\nb\nc\n", "");

    // --all-repeated=separate
    cfg.all_dup_mode = CUNIQ_ALL_DUP_SEPARATE;
    check_both_str(&cfg, "a\na\nb\nc\nc\nd\nd\n", "a\na\n\nc\nc\n\nd\nd\n");
    check_both_str(&cfg, "a\nb\nc\n", "");

    // -D -u (GNU uniq semantics: omit first line of each duplicate group)
    cuniq_cfg_init(&cfg);
    cfg.all_repeated = true;
    cfg.unique = true;
    check_both_str(&cfg, "a\na\nb\nc\nc\nc\n", "a\nc\nc\n");

    // -i / --ignore-case (first-seen casing preserved)
    cuniq_cfg_init(&cfg);
    cfg.ignore_case = true;
    check_both_str(&cfg, "Foo\nfoo\nFOO\nbar\nBAR\n", "Foo\nbar\n");

    // -i -D preserves each original line's casing
    cfg.all_repeated = true;
    check_both_str(&cfg, "Foo\nfoo\nFOO\nbar\n", "Foo\nfoo\nFOO\n");
}

static void test_fields_chars_zero(void) {
    cuniq_cfg_t cfg;

    // -f 1 (skip first blank-delimited field; leading blanks belong to first field)
    cuniq_cfg_init(&cfg);
    cfg.skip_fields = 1u;
    check_both_str(&cfg, "  a foo\n\t\tb foo\nc bar\n", "  a foo\nc bar\n");
    // Blanks after skipped field are preserved for comparison
    check_both_str(&cfg, "a  x\nb x\n", "a  x\nb x\n");
    // Blank-only lines collapse to empty key
    check_both_str(&cfg, "   \n\t\n", "   \n");

    // -f 1 -s 3
    cuniq_cfg_init(&cfg);
    cfg.skip_fields = 1u;
    cfg.skip_chars = 3u;
    check_both_str(&cfg, "f1 xxfoo\nf2 yyfoo\nf3 zzbar\n", "f1 xxfoo\nf3 zzbar\n");

    // -w 3
    cuniq_cfg_init(&cfg);
    cfg.has_check_chars = true;
    cfg.check_chars = 3u;
    check_both_str(&cfg, "abc1\nabc2\nabd1\n", "abc1\nabd1\n");

    // -w 0 compares 0 chars => all lines equal
    cuniq_cfg_init(&cfg);
    cfg.has_check_chars = true;
    cfg.check_chars = 0u;
    cfg.count = true;
    check_both_str(&cfg, "abc\ndef\nghi\n", "      3 abc\n");

    // -z (NUL-terminated records with embedded newlines)
    cuniq_cfg_init(&cfg);
    cfg.zero_terminated = true;
    cfg.count = true;
    static const char z_in[] = "a\nb\0a\nb\0c\0";
    static const char z_exp[] = "      2 a\nb\0      1 c\0";
    check_both(&cfg, z_in, sizeof(z_in) - 1u, z_exp, sizeof(z_exp) - 1u);

    // -z --all-repeated=separate
    cuniq_cfg_init(&cfg);
    cfg.zero_terminated = true;
    cfg.all_repeated = true;
    cfg.all_dup_mode = CUNIQ_ALL_DUP_SEPARATE;
    static const char zd_in[] = "a\0a\0b\0c\0c\0";
    static const char zd_exp[] = "a\0a\0\0c\0c\0";
    check_both(&cfg, zd_in, sizeof(zd_in) - 1u, zd_exp, sizeof(zd_exp) - 1u);

    // -z -f 1 treats embedded '\n' as blank separator (GNU uniq parity)
    cuniq_cfg_init(&cfg);
    cfg.zero_terminated = true;
    cfg.skip_fields = 1u;
    static const char zf_in[] = "a\nx\0b\ny\0c\ny\0";
    static const char zf_exp[] = "a\nx\0b\ny\0";
    check_both(&cfg, zf_in, sizeof(zf_in) - 1u, zf_exp, sizeof(zf_exp) - 1u);
}

static void test_unsorted_and_top(void) {
    cuniq_cfg_t cfg;

    // -U pure streaming order-preserving dedup
    cuniq_cfg_init(&cfg);
    cfg.unsorted = true;
    check_both_str(&cfg, "b\na\nb\nc\na\nd\nb\n", "b\na\nc\nd\n");

    // -U -c order-preserving counts
    cuniq_cfg_init(&cfg);
    cfg.unsorted = true;
    cfg.count = true;
    check_both_str(&cfg, "b\na\nb\nc\na\nd\nb\n",
                   "      3 b\n"
                   "      2 a\n"
                   "      1 c\n"
                   "      1 d\n");

    // -U -d and -U -u
    cuniq_cfg_init(&cfg);
    cfg.unsorted = true;
    cfg.repeated = true;
    check_both_str(&cfg, "b\na\nb\nc\na\nd\n", "b\na\n");

    cuniq_cfg_init(&cfg);
    cfg.unsorted = true;
    cfg.unique = true;
    check_both_str(&cfg, "b\na\nb\nc\na\nd\n", "c\nd\n");

    // -U -i -f 1 -w 3
    cuniq_cfg_init(&cfg);
    cfg.unsorted = true;
    cfg.ignore_case = true;
    cfg.skip_fields = 1u;
    cfg.has_check_chars = true;
    cfg.check_chars = 4u; // includes leading space + 3 chars
    cfg.count = true;
    check_both_str(&cfg, "1 fooA\n2 BAR1\n3 FOOz\n4 baz9\n5 bar2\n",
                   "      2 1 fooA\n"
                   "      2 2 BAR1\n"
                   "      1 4 baz9\n");

    // -U -D=separate
    cuniq_cfg_init(&cfg);
    cfg.unsorted = true;
    cfg.all_repeated = true;
    cfg.all_dup_mode = CUNIQ_ALL_DUP_SEPARATE;
    cfg.ignore_case = true;
    check_both_str(&cfg, "Foo\nbar\nfoo\nBaz\nFOO\nbaz\n",
                   "Foo\nfoo\nFOO\n\nBaz\nbaz\n");

    // --top N (count DESC, tie-broken by first-seen order, implies -c)
    cuniq_cfg_init(&cfg);
    cfg.unsorted = true;
    cfg.has_top = true;
    cfg.top_n = 3u;
    cfg.count = true;
    check_both_str(&cfg, "x\ny\nz\ny\nw\nz\ny\nx\n",
                   "      3 y\n"
                   "      2 x\n"
                   "      2 z\n");

    // --top 0 emits nothing
    cfg.top_n = 0u;
    check_both_str(&cfg, "x\ny\nx\n", "");

    // --top N larger than unique count emits all sorted
    cfg.top_n = 100u;
    check_both_str(&cfg, "x\ny\nz\ny\n",
                   "      2 y\n"
                   "      1 x\n"
                   "      1 z\n");

    // --top N with -d only (no count prefix)
    cuniq_cfg_init(&cfg);
    cfg.unsorted = true;
    cfg.has_top = true;
    cfg.top_n = 2u;
    cfg.repeated = true;
    cfg.count = false;
    check_both_str(&cfg, "a\nb\nb\nc\nc\nc\nd\n", "c\nb\n");

    // --top N with -u only (no count prefix)
    cuniq_cfg_init(&cfg);
    cfg.unsorted = true;
    cfg.has_top = true;
    cfg.top_n = 2u;
    cfg.unique = true;
    cfg.count = false;
    check_both_str(&cfg, "a\nb\nb\nc\nd\n", "a\nc\n");
}

static void test_long_lines_and_rehash(void) {
    // Line > 256 KiB (300 KiB) duplicated twice + unique short line -> exercises ring-buffer growth
    size_t big_len = 300u * 1024u;
    ag_buf_t big_in;
    ag_buf_t big_exp;
    ag_buf_init(&big_in);
    ag_buf_init(&big_exp);

    char *big_line = (char *)malloc(big_len);
    CHECK(big_line != nullptr);
    if (big_line != nullptr) {
        memset(big_line, 'A', big_len);
        big_line[0] = 'S';
        big_line[big_len - 1u] = 'E';

        CHECK(ag_buf_append(&big_in, big_line, big_len));
        CHECK(ag_buf_append_ch(&big_in, '\n'));
        CHECK(ag_buf_append(&big_in, big_line, big_len));
        CHECK(ag_buf_append_ch(&big_in, '\n'));
        CHECK(ag_buf_append_str(&big_in, "tail\n"));

        CHECK(ag_buf_append_str(&big_exp, "      2 "));
        CHECK(ag_buf_append(&big_exp, big_line, big_len));
        CHECK(ag_buf_append_str(&big_exp, "\n      1 tail\n"));

        cuniq_cfg_t cfg;
        cuniq_cfg_init(&cfg);
        cfg.count = true;
        check_both(&cfg, big_in.data, big_in.len, big_exp.data, big_exp.len);

        cfg.unsorted = true;
        check_both(&cfg, big_in.data, big_in.len, big_exp.data, big_exp.len);

        free(big_line);
    }
    ag_buf_destroy(&big_in);
    ag_buf_destroy(&big_exp);

    // 10,000 unique lines with varying frequencies to stress hash table rehash & top-N heap
    ag_buf_t many;
    ag_buf_init(&many);
    for (int i = 0; i < 10000; ++i) {
        char line[32];
        int n = snprintf(line, sizeof(line), "key_%05d\n", i);
        (void)ag_buf_append(&many, line, (size_t)n);
    }
    // Add extra occurrences for key_04242 (total 5) and key_00007 (total 5) and key_09999 (total 8)
    for (int k = 0; k < 4; ++k) {
        (void)ag_buf_append_str(&many, "key_04242\n");
        (void)ag_buf_append_str(&many, "key_00007\n");
    }
    for (int k = 0; k < 7; ++k) {
        (void)ag_buf_append_str(&many, "key_09999\n");
    }

    cuniq_cfg_t top_cfg;
    cuniq_cfg_init(&top_cfg);
    top_cfg.unsorted = true;
    top_cfg.has_top = true;
    top_cfg.top_n = 3u;
    top_cfg.count = true;

    const char *exp_top =
        "      8 key_09999\n"
        "      5 key_00007\n"
        "      5 key_04242\n";
    check_both(&top_cfg, many.data, many.len, exp_top, strlen(exp_top));
    ag_buf_destroy(&many);
}

static void test_same_file_inplace(void) {
    char tmpl[] = "/tmp/cuniq_inplace_XXXXXX";
    int fd = mkstemp(tmpl);
    CHECK(fd >= 0);
    if (fd < 0) {
        return;
    }
    const char *src = "dup\ndup\nuniq\ndup\n";
    CHECK(ag_write_all_fd(fd, src, strlen(src)));
    close(fd);

    cuniq_cfg_t cfg;
    cuniq_cfg_init(&cfg);
    cfg.unsorted = true;
    cfg.count = true;

    int rc = cuniq_run_paths(&cfg, tmpl, tmpl);
    CHECK(rc == 0);

    ag_buf_t got;
    ag_buf_init(&got);
    CHECK(ag_read_file(tmpl, &got));
    const char *exp =
        "      3 dup\n"
        "      1 uniq\n";
    CHECK(got.len == strlen(exp) && memcmp(got.data, exp, got.len) == 0);

    ag_buf_destroy(&got);
    unlink(tmpl);
}

static void test_parallel_chunk_stitching(void) {
    // 1. 5 MiB all-identical lines (single run straddling every worker chunk boundary!)
    {
        const char *unit = "2026-01-15T12:00:00Z INFO identical line across all chunks\n";
        size_t ulen = strlen(unit);
        size_t reps = (5u * 1024u * 1024u) / ulen + 10u;
        size_t total = reps * ulen;
        char *buf = (char *)malloc(total);
        CHECK(buf != nullptr);
        if (buf != nullptr) {
            for (size_t i = 0; i < reps; ++i) {
                memcpy(buf + i * ulen, unit, ulen);
            }
            cuniq_cfg_t cfg;
            cuniq_cfg_init(&cfg);
            cfg.count = true;

            ag_buf_t out_m;
            ag_buf_init(&out_m);
            CHECK(run_mmap(&cfg, buf, total, &out_m) == 0);

            char exp[128];
            int elen = snprintf(exp, sizeof(exp), "%7llu %s", (unsigned long long)reps, unit);
            CHECK(elen > 0 && out_m.len == (size_t)elen && memcmp(out_m.data, exp, (size_t)elen) == 0);
            ag_buf_destroy(&out_m);

            // default, -d, -u on single giant group spanning >16 chunks
            cuniq_cfg_init(&cfg);
            ag_buf_init(&out_m);
            CHECK(run_mmap(&cfg, buf, total, &out_m) == 0);
            CHECK(out_m.len == ulen && memcmp(out_m.data, unit, ulen) == 0);
            ag_buf_destroy(&out_m);

            cfg.repeated = true;
            ag_buf_init(&out_m);
            CHECK(run_mmap(&cfg, buf, total, &out_m) == 0);
            CHECK(out_m.len == ulen && memcmp(out_m.data, unit, ulen) == 0);
            ag_buf_destroy(&out_m);

            cuniq_cfg_init(&cfg);
            cfg.unique = true;
            ag_buf_init(&out_m);
            CHECK(run_mmap(&cfg, buf, total, &out_m) == 0);
            CHECK(out_m.len == 0u);
            ag_buf_destroy(&out_m);

            // -D (none) and -D=prepend on single giant group
            cuniq_cfg_init(&cfg);
            cfg.all_repeated = true;
            cfg.all_dup_mode = CUNIQ_ALL_DUP_NONE;
            ag_buf_init(&out_m);
            CHECK(run_mmap(&cfg, buf, total, &out_m) == 0);
            CHECK(out_m.len == total && memcmp(out_m.data, buf, total) == 0);
            ag_buf_destroy(&out_m);

            cfg.all_dup_mode = CUNIQ_ALL_DUP_PREPEND;
            ag_buf_init(&out_m);
            CHECK(run_mmap(&cfg, buf, total, &out_m) == 0);
            CHECK(out_m.len == total + 1u && out_m.data[0] == '\n' &&
                  memcmp(out_m.data + 1u, buf, total) == 0);
            ag_buf_destroy(&out_m);

            // -D=separate on single giant group should emit the entire file with no extra blank line
            cuniq_cfg_init(&cfg);
            cfg.all_repeated = true;
            cfg.all_dup_mode = CUNIQ_ALL_DUP_SEPARATE;
            ag_buf_init(&out_m);
            CHECK(run_mmap(&cfg, buf, total, &out_m) == 0);
            CHECK(out_m.len == total && memcmp(out_m.data, buf, total) == 0);
            ag_buf_destroy(&out_m);

            // -D -u omits only the very first line of the giant group
            cfg.unique = true;
            ag_buf_init(&out_m);
            CHECK(run_mmap(&cfg, buf, total, &out_m) == 0);
            CHECK(out_m.len == total - ulen && memcmp(out_m.data, buf + ulen, total - ulen) == 0);
            ag_buf_destroy(&out_m);

            // -i alternating case across > 4.5 MiB (>16 chunks): must collapse into 1 group preserving first casing
            const char *unit_up = "2026-01-15T12:00:00Z info IDENTICAL LINE ACROSS ALL CHUNKS\n";
            for (size_t i = 1u; i < reps; i += 2u) {
                memcpy(buf + i * ulen, unit_up, ulen);
            }
            cuniq_cfg_init(&cfg);
            cfg.ignore_case = true;
            ag_buf_init(&out_m);
            CHECK(run_mmap(&cfg, buf, total, &out_m) == 0);
            CHECK(out_m.len == ulen && memcmp(out_m.data, unit, ulen) == 0);
            ag_buf_destroy(&out_m);

            cfg.count = true;
            ag_buf_init(&out_m);
            CHECK(run_mmap(&cfg, buf, total, &out_m) == 0);
            CHECK(elen > 0 && out_m.len == (size_t)elen && memcmp(out_m.data, exp, (size_t)elen) == 0);
            ag_buf_destroy(&out_m);

            free(buf);
        }
    }

    // 1b. Exact 256 KiB chunk-edge boundary stitching (>4.5 MiB) + -z NUL-delimited parallel test
    {
        ag_buf_t edge;
        ag_buf_init(&edge);
        const size_t slice_sz = 256u * 1024u;
        for (size_t chunk = 0; chunk < 18u; ++chunk) {
            size_t target = (chunk + 1u) * slice_sz;
            // Alternate landing delimiter at target-1, target, target+1 with boundary duplicate pair
            int mode = (int)(chunk % 3u);
            size_t guard = (mode == 0) ? 32u : ((mode == 1) ? 31u : 30u);
            size_t line_idx = 0;
            while (edge.len + guard + 48u < target) {
                char line[64];
                int n = snprintf(line, sizeof(line), "f%zu k%02zu_%05zu_u\n", chunk % 4u, chunk,
                                 line_idx++);
                (void)ag_buf_append(&edge, line, (size_t)n);
            }
            // Pad exact number of bytes so boundary line lands precisely on 256 KiB edge
            size_t pad = (target > edge.len + guard) ? (target - edge.len - guard) : 0u;
            if (pad > 2u) {
                for (size_t k = 0; k + 1u < pad; ++k) {
                    (void)ag_buf_append_ch(&edge, 'p');
                }
                (void)ag_buf_append_ch(&edge, '\n');
            }
            char bline[64];
            int bn = snprintf(bline, sizeof(bline), "f1 edge_%02zu_dup_pair_boundary_line\n", chunk);
            (void)ag_buf_append(&edge, bline, (size_t)bn);
            (void)ag_buf_append(&edge, bline, (size_t)bn);
            if ((chunk % 2u) == 0u) {
                char bline_up[64];
                int bnu =
                    snprintf(bline_up, sizeof(bline_up), "F1 EDGE_%02zu_DUP_PAIR_BOUNDARY_LINE\n",
                             chunk);
                (void)ag_buf_append(&edge, bline_up, (size_t)bnu);
            }
        }
        // Strip final newline to cover EOF without trailing delim
        if (edge.len > 0u && edge.data[edge.len - 1u] == '\n') {
            edge.len--;
        }
        CHECK(edge.len > 4u * 1024u * 1024u);

        const cuniq_cfg_t ecfgs[] = {
            {.count = false},
            {.count = true},
            {.repeated = true},
            {.unique = true},
            {.all_repeated = true, .all_dup_mode = CUNIQ_ALL_DUP_NONE},
            {.all_repeated = true, .all_dup_mode = CUNIQ_ALL_DUP_SEPARATE},
            {.ignore_case = true},
            {.ignore_case = true, .unique = true},
            {.skip_fields = 1u, .skip_chars = 1u, .has_check_chars = true, .check_chars = 8u},
        };
        for (size_t k = 0; k < sizeof(ecfgs) / sizeof(ecfgs[0]); ++k) {
            ag_buf_t out_f, out_p;
            ag_buf_init(&out_f);
            ag_buf_init(&out_p);
            int rc_f = run_mmap(&ecfgs[k], edge.data, edge.len, &out_f);
            int rc_p = run_pipe(&ecfgs[k], edge.data, edge.len, &out_p);
            CHECK(rc_f == 0 && rc_p == 0);
            CHECK(out_f.len == out_p.len);
            if (out_f.len == out_p.len && out_f.len > 0u) {
                CHECK(memcmp(out_f.data, out_p.data, out_f.len) == 0);
            }
            ag_buf_destroy(&out_f);
            ag_buf_destroy(&out_p);
        }

        // Convert '\n' -> '\0' to exercise >4.5 MiB parallel -z NUL-delimited boundary stitching
        for (size_t i = 0; i < edge.len; ++i) {
            if (edge.data[i] == '\n') {
                edge.data[i] = '\0';
            }
        }
        const cuniq_cfg_t zcfgs[] = {
            {.zero_terminated = true},
            {.zero_terminated = true, .count = true},
            {.zero_terminated = true, .unique = true},
            {.zero_terminated = true, .all_repeated = true, .all_dup_mode = CUNIQ_ALL_DUP_NONE},
        };
        for (size_t k = 0; k < sizeof(zcfgs) / sizeof(zcfgs[0]); ++k) {
            ag_buf_t out_f, out_p;
            ag_buf_init(&out_f);
            ag_buf_init(&out_p);
            int rc_f = run_mmap(&zcfgs[k], edge.data, edge.len, &out_f);
            int rc_p = run_pipe(&zcfgs[k], edge.data, edge.len, &out_p);
            CHECK(rc_f == 0 && rc_p == 0);
            CHECK(out_f.len == out_p.len);
            if (out_f.len == out_p.len && out_f.len > 0u) {
                CHECK(memcmp(out_f.data, out_p.data, out_f.len) == 0);
            }
            ag_buf_destroy(&out_f);
            ag_buf_destroy(&out_p);
        }
        ag_buf_destroy(&edge);
    }

    // 1c. Early EPIPE abort on >4.5 MiB parallel ring (verifies abort_flag + cv_space broadcast)
    {
        char in_tmpl[] = "/tmp/cuniq_epipe_XXXXXX";
        int in_fd = mkstemp(in_tmpl);
        CHECK(in_fd >= 0);
        if (in_fd >= 0) {
            unlink(in_tmpl);
            ag_buf_t big;
            ag_buf_init(&big);
            for (int i = 0; i < 200000; ++i) {
                char line[48];
                int n = snprintf(line, sizeof(line), "epipe_test_line_%07d\n", i);
                (void)ag_buf_append(&big, line, (size_t)n);
            }
            CHECK(big.len > 4u * 1024u * 1024u);
            CHECK(ag_write_all_fd(in_fd, big.data, big.len));
            lseek(in_fd, 0, SEEK_SET);
            ag_buf_destroy(&big);

            int pfd[2];
            CHECK(pipe(pfd) == 0);
            if (pfd[0] >= 0) {
                // Close read end immediately so writes hit EPIPE during parallel ring execution
                close(pfd[0]);
                cuniq_cfg_t cfg;
                cuniq_cfg_init(&cfg);
                int rc = cuniq_run_fd(&cfg, in_fd, pfd[1]);
                CHECK(rc == 0);
                close(pfd[1]);
            }
            close(in_fd);
        }
    }

    // 2. 5 MiB mixed unique + dup runs + missing trailing newline -> compare mmap (parallel) vs pipe (serial)!
    {
        ag_buf_t data;
        ag_buf_init(&data);
        for (int i = 0; i < 160000; ++i) {
            char line[96];
            int n = snprintf(line, sizeof(line), "grp%05d field2 val_%05d\n", i / 2, i / 2);
            (void)ag_buf_append(&data, line, (size_t)n);
            if ((i % 7) == 0) {
                // Inject extra mixed-case duplicate
                n = snprintf(line, sizeof(line), "GRP%05d FIELD2 VAL_%05d\n", i / 2, i / 2);
                (void)ag_buf_append(&data, line, (size_t)n);
            }
            if ((i % 13) == 0) {
                n = snprintf(line, sizeof(line), "unique_%05d solo_%05d\n", i, i);
                (void)ag_buf_append(&data, line, (size_t)n);
            }
        }
        // Strip final newline to test EOF boundary without trailing delimiter
        if (data.len > 0u && data.data[data.len - 1u] == '\n') {
            data.len--;
        }
        CHECK(data.len >= 4u * 1024u * 1024u);

        const cuniq_cfg_t cfgs[] = {
            {.count = false},
            {.count = true},
            {.repeated = true},
            {.unique = true},
            {.all_repeated = true, .all_dup_mode = CUNIQ_ALL_DUP_NONE},
            {.all_repeated = true, .all_dup_mode = CUNIQ_ALL_DUP_PREPEND},
            {.all_repeated = true, .all_dup_mode = CUNIQ_ALL_DUP_SEPARATE},
            {.all_repeated = true, .all_dup_mode = CUNIQ_ALL_DUP_SEPARATE, .unique = true},
            {.ignore_case = true, .count = true},
            {.skip_fields = 1u, .count = true},
            {.skip_chars = 3u, .has_check_chars = true, .check_chars = 6u, .count = true},
        };

        for (size_t k = 0; k < sizeof(cfgs) / sizeof(cfgs[0]); ++k) {
            ag_buf_t out_m, out_p;
            ag_buf_init(&out_m);
            ag_buf_init(&out_p);
            int rc_m = run_mmap(&cfgs[k], data.data, data.len, &out_m);
            int rc_p = run_pipe(&cfgs[k], data.data, data.len, &out_p);
            CHECK(rc_m == 0 && rc_p == 0);
            CHECK(out_m.len == out_p.len);
            if (out_m.len == out_p.len && out_m.len > 0u) {
                CHECK(memcmp(out_m.data, out_p.data, out_m.len) == 0);
            }
            ag_buf_destroy(&out_m);
            ag_buf_destroy(&out_p);
        }
        ag_buf_destroy(&data);
    }
}

static void test_fuzz_edge_cases(void) {
    // 1. Huge -f / -s / -w values (SIZE_MAX / SIZE_MAX - 1) must never overflow key extraction
    cuniq_cfg_t cfg;
    cuniq_cfg_init(&cfg);
    cfg.skip_fields = SIZE_MAX;
    cfg.skip_chars = SIZE_MAX;
    cfg.has_check_chars = true;
    cfg.check_chars = SIZE_MAX;
    const char *sample = "  alpha\tbeta\ngamma";
    const char *kp = nullptr;
    size_t klen = 0;
    cuniq_extract_key(&cfg, sample, strlen(sample), &kp, &klen);
    CHECK(kp == sample + strlen(sample) && klen == 0u);

    cfg.skip_fields = 0u;
    cfg.skip_chars = SIZE_MAX - 1u;
    cuniq_extract_key(&cfg, sample, strlen(sample), &kp, &klen);
    CHECK(kp == sample + strlen(sample) && klen == 0u);

    // 2. Embedded NULs with newline delimiter, 0-byte lines, and missing trailing newline
    cuniq_cfg_init(&cfg);
    const char nul_in[] = {'a', '\0', 'b', '\n', 'a', '\0', 'b', '\n', '\n', '\n', 'a', '\0', 'c'};
    const char nul_exp[] = {'a', '\0', 'b', '\n', '\n', 'a', '\0', 'c', '\n'};
    check_both(&cfg, nul_in, sizeof(nul_in), nul_exp, sizeof(nul_exp));

    // 3. SwissTable --top with 0 and UINT64_MAX plus -i across SIMD boundaries (16/32/64B)
    cuniq_cfg_init(&cfg);
    cfg.unsorted = true;
    cfg.has_top = true;
    cfg.top_n = 0u;
    cfg.count = true;
    check_both(&cfg, "x\nx\ny\n", 6u, "", 0u);

    cfg.top_n = UINT64_MAX;
    cfg.ignore_case = true;
    const char *ic = "AbCdEfGhIjKlMnOpQrStUvWxYz0123456789\nabcdefghijklmnopqrstuvwxyz0123456789\n";
    const char *ic_exp = "      2 AbCdEfGhIjKlMnOpQrStUvWxYz0123456789\n";
    check_both(&cfg, ic, strlen(ic), ic_exp, strlen(ic_exp));
}

static void test_chunked_streaming_boundaries(void) {
    // 1. >600 KiB regular file (exercises 256 KiB chunked streaming without parallel threshold)
    //    with duplicate runs specifically crafted to straddle 256 KiB and 512 KiB boundaries,
    //    plus a >280 KiB single line duplicated across chunk boundaries.
    {
        ag_buf_t data;
        ag_buf_init(&data);

        // Fill up to ~254 KiB with mixed unique + duplicate runs
        for (int i = 0; i < 6500; ++i) {
            char line[64];
            int n = snprintf(line, sizeof(line), "f%d key_%05d payload_chunk1\n", i % 5, i / 2);
            (void)ag_buf_append(&data, line, (size_t)n);
            if ((i % 9) == 0) {
                n = snprintf(line, sizeof(line), "F%d KEY_%05d PAYLOAD_CHUNK1\n", i % 5, i / 2);
                (void)ag_buf_append(&data, line, (size_t)n);
            }
        }
        // Duplicate run spanning the 256 KiB boundary (200 identical lines = ~8 KiB)
        for (int r = 0; r < 200; ++r) {
            (void)ag_buf_append_str(&data, "f1 boundary_256k_run same_key_across_chunk\n");
        }
        // Single >280 KiB line duplicated twice (straddles 512 KiB boundary!)
        size_t giant_len = 290u * 1024u;
        char *giant = (char *)malloc(giant_len);
        CHECK(giant != nullptr);
        if (giant != nullptr) {
            memset(giant, 'G', giant_len);
            memcpy(giant, "f2 ", 3u);
            giant[giant_len - 1u] = 'Z';
            (void)ag_buf_append(&data, giant, giant_len);
            (void)ag_buf_append_ch(&data, '\n');
            (void)ag_buf_append(&data, giant, giant_len);
            (void)ag_buf_append_ch(&data, '\n');
            // Case-variant of the giant line to exercise -i across >256 KiB lines
            giant[giant_len - 1u] = 'z';
            (void)ag_buf_append(&data, giant, giant_len);
            (void)ag_buf_append_ch(&data, '\n');
            free(giant);
        }
        // Trailing unique line without final newline
        (void)ag_buf_append_str(&data, "f9 trailing_no_newline");
        CHECK(data.len > 600u * 1024u && data.len < 4u * 1024u * 1024u);

        const cuniq_cfg_t cfgs[] = {
            {.count = false},
            {.count = true},
            {.repeated = true},
            {.unique = true},
            {.all_repeated = true, .all_dup_mode = CUNIQ_ALL_DUP_NONE},
            {.all_repeated = true, .all_dup_mode = CUNIQ_ALL_DUP_PREPEND},
            {.all_repeated = true, .all_dup_mode = CUNIQ_ALL_DUP_SEPARATE},
            {.all_repeated = true, .all_dup_mode = CUNIQ_ALL_DUP_SEPARATE, .unique = true},
            {.ignore_case = true, .count = true},
            {.skip_fields = 1u, .count = true},
            {.skip_chars = 3u, .has_check_chars = true, .check_chars = 12u, .count = true},
        };

        for (size_t k = 0; k < sizeof(cfgs) / sizeof(cfgs[0]); ++k) {
            ag_buf_t out_f, out_p;
            ag_buf_init(&out_f);
            ag_buf_init(&out_p);
            int rc_f = run_mmap(&cfgs[k], data.data, data.len, &out_f);
            int rc_p = run_pipe(&cfgs[k], data.data, data.len, &out_p);
            CHECK(rc_f == 0 && rc_p == 0);
            CHECK(out_f.len == out_p.len);
            if (out_f.len == out_p.len && out_f.len > 0u) {
                CHECK(memcmp(out_f.data, out_p.data, out_f.len) == 0);
            }
            ag_buf_destroy(&out_f);
            ag_buf_destroy(&out_p);
        }
        ag_buf_destroy(&data);
    }

    // 2. >650 KiB NUL-delimited (-z) file with embedded newlines & runs across 256 KiB boundaries
    {
        ag_buf_t zdata;
        ag_buf_init(&zdata);
        for (int i = 0; i < 32000; ++i) {
            char rec[64];
            int n = snprintf(rec, sizeof(rec), "rec_%05d\nline2_%05d", i / 3, i / 3);
            (void)ag_buf_append(&zdata, rec, (size_t)n);
            (void)ag_buf_append_ch(&zdata, '\0');
        }
        CHECK(zdata.len > 600u * 1024u);

        const cuniq_cfg_t zcfgs[] = {
            {.zero_terminated = true},
            {.zero_terminated = true, .count = true},
            {.zero_terminated = true, .repeated = true},
            {.zero_terminated = true, .unique = true},
            {.zero_terminated = true, .all_repeated = true, .all_dup_mode = CUNIQ_ALL_DUP_SEPARATE},
        };
        for (size_t k = 0; k < sizeof(zcfgs) / sizeof(zcfgs[0]); ++k) {
            ag_buf_t out_f, out_p;
            ag_buf_init(&out_f);
            ag_buf_init(&out_p);
            int rc_f = run_mmap(&zcfgs[k], zdata.data, zdata.len, &out_f);
            int rc_p = run_pipe(&zcfgs[k], zdata.data, zdata.len, &out_p);
            CHECK(rc_f == 0 && rc_p == 0);
            CHECK(out_f.len == out_p.len);
            if (out_f.len == out_p.len && out_f.len > 0u) {
                CHECK(memcmp(out_f.data, out_p.data, out_f.len) == 0);
            }
            ag_buf_destroy(&out_f);
            ag_buf_destroy(&out_p);
        }
        ag_buf_destroy(&zdata);
    }

    // 3. >= 4.5 MiB parallel pread() file containing >550 KiB giant lines (spanning 2+ slices,
    //    creating empty intermediate slices!) + NUL-delimited (-z) parallel test.
    {
        ag_buf_t pdata;
        ag_buf_init(&pdata);

        size_t giant_len = 560u * 1024u;
        char *giant = (char *)malloc(giant_len);
        CHECK(giant != nullptr);
        if (giant != nullptr) {
            memset(giant, 'X', giant_len);
            giant[0] = 'A';
            giant[giant_len - 1u] = '1';

            // 8 copies of giant line (4.48 MiB) interleaved with short unique/dup lines
            for (int r = 0; r < 3; ++r) {
                (void)ag_buf_append(&pdata, giant, giant_len);
                (void)ag_buf_append_ch(&pdata, '\n');
            }
            for (int i = 0; i < 4000; ++i) {
                char line[48];
                int n = snprintf(line, sizeof(line), "short_%04d\n", i / 2);
                (void)ag_buf_append(&pdata, line, (size_t)n);
            }
            giant[giant_len - 1u] = '2';
            for (int r = 0; r < 6; ++r) {
                (void)ag_buf_append(&pdata, giant, giant_len);
                (void)ag_buf_append_ch(&pdata, '\n');
            }
            // Strip final newline to test EOF boundary on a giant line
            pdata.len--;
            free(giant);
        }
        CHECK(pdata.len > 4u * 1024u * 1024u);

        const cuniq_cfg_t pcfgs[] = {
            {.count = false},
            {.count = true},
            {.repeated = true},
            {.unique = true},
            {.all_repeated = true, .all_dup_mode = CUNIQ_ALL_DUP_SEPARATE},
            {.all_repeated = true, .all_dup_mode = CUNIQ_ALL_DUP_SEPARATE, .unique = true},
        };
        for (size_t k = 0; k < sizeof(pcfgs) / sizeof(pcfgs[0]); ++k) {
            ag_buf_t out_f, out_p;
            ag_buf_init(&out_f);
            ag_buf_init(&out_p);
            int rc_f = run_mmap(&pcfgs[k], pdata.data, pdata.len, &out_f);
            int rc_p = run_pipe(&pcfgs[k], pdata.data, pdata.len, &out_p);
            CHECK(rc_f == 0 && rc_p == 0);
            CHECK(out_f.len == out_p.len);
            if (out_f.len == out_p.len && out_f.len > 0u) {
                CHECK(memcmp(out_f.data, out_p.data, out_f.len) == 0);
            }
            ag_buf_destroy(&out_f);
            ag_buf_destroy(&out_p);
        }
        ag_buf_destroy(&pdata);
    }
}

static void test_guard_page_simd(void) {
    long ps = sysconf(_SC_PAGESIZE);
    size_t page_sz = (ps > 0) ? (size_t)ps : 4096u;
    unsigned char *m1 = (unsigned char *)mmap(nullptr, page_sz * 3u, PROT_READ | PROT_WRITE,
                                              MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    unsigned char *m2 = (unsigned char *)mmap(nullptr, page_sz * 3u, PROT_READ | PROT_WRITE,
                                              MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    CHECK(m1 != MAP_FAILED && m2 != MAP_FAILED);
    if (m1 != MAP_FAILED && m2 != MAP_FAILED) {
        CHECK(mprotect(m1, page_sz, PROT_NONE) == 0);
        CHECK(mprotect(m1 + page_sz * 2u, page_sz, PROT_NONE) == 0);
        CHECK(mprotect(m2, page_sz, PROT_NONE) == 0);
        CHECK(mprotect(m2 + page_sz * 2u, page_sz, PROT_NONE) == 0);
        unsigned char *hi1 = m1 + page_sz * 2u;
        unsigned char *hi2 = m2 + page_sz * 2u;

        for (size_t len = 0u; len <= 260u; ++len) {
            if (len > 130u && len < 255u) continue;
            char *pa = (char *)(hi1 - len);
            char *pb = (char *)(hi2 - len);
            for (size_t i = 0; i < len; ++i) {
                pa[i] = (char)('A' + (i % 26u));
                pb[i] = (char)('a' + (i % 26u));
            }
            CHECK(cuniq_hash_bytes_icase(pa, len) == cuniq_hash_bytes_icase(pb, len));
            (void)cuniq_hash_bytes(pa, len);
            CHECK(cuniq_eq_icase(pa, pb, len));
            CHECK(cuniq_bytes_eq(pa, pa, len));
            CHECK(cuniq_find_delim(pa, pa + len, '\n') == nullptr);
            if (len > 0u) {
                pa[len - 1u] = '\n';
                CHECK(cuniq_find_delim(pa, pa + len, '\n') == pa + len - 1u);
            }
        }
    }
    if (m1 != MAP_FAILED) munmap(m1, page_sz * 3u);
    if (m2 != MAP_FAILED) munmap(m2, page_sz * 3u);
}

static void test_round4_zero_cap_table_growth(void) {
    // Regression: cuniq_table_insert must grow cleanly even if entry_cap starts at 0
    cuniq_table_t t;
    CHECK(cuniq_table_init(&t, 16u, false, true, false));
    free(t.entries);
    t.entries = nullptr;
    t.entry_cap = 0u;
    t.entry_len = 0u;
    bool is_new = false;
    CHECK(cuniq_table_insert(&t, "hello", 5u, 0u, 5u, &is_new));
    CHECK(is_new && t.entry_len == 1u && t.entry_cap >= 16u);
    CHECK(cuniq_table_insert(&t, "hello", 5u, 0u, 5u, &is_new));
    CHECK(!is_new && t.entry_len == 1u && t.entries[0].count == 2u);
    cuniq_table_destroy(&t);
}

static void test_round5_upstream_cve_regressions(void) {
    // 1. CVE-2026-56391: multibyte / truncated UTF-8 lines with -w must never OOB read
    {
        long ps = sysconf(_SC_PAGESIZE);
        size_t page_sz = (ps > 0) ? (size_t)ps : 4096u;
        unsigned char *mem = (unsigned char *)mmap(nullptr, page_sz * 3u, PROT_READ | PROT_WRITE,
                                                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        CHECK(mem != MAP_FAILED);
        if (mem != MAP_FAILED) {
            CHECK(mprotect(mem, page_sz, PROT_NONE) == 0);
            CHECK(mprotect(mem + page_sz * 2u, page_sz, PROT_NONE) == 0);
            unsigned char *hi = mem + page_sz * 2u;

            // Truncated UTF-8 lead bytes (0xF0, 0xE2, 0xC3) right against PROT_NONE guard page
            static const char k_mb[] = "\xc3\xa9\xe2\x82\xac\xf0\x9f\x98\x80\xf0";
            for (size_t len = 1u; len <= sizeof(k_mb) - 1u; ++len) {
                char *buf = (char *)(hi - len);
                memcpy(buf, k_mb, len);
                for (size_t w = 0u; w <= 16u; ++w) {
                    cuniq_cfg_t cfg = {.has_check_chars = true, .check_chars = w};
                    const char *kp = nullptr;
                    size_t kl = 0u;
                    cuniq_extract_key(&cfg, buf, len, &kp, &kl);
                    CHECK(kp == buf && kl <= len && kl <= w);
                }
            }
            munmap(mem, page_sz * 3u);
        }

        // End-to-end -w with multibyte / invalid UTF-8 lines
        const char mb_in[] = "\xc3\xa9X\n\xc3\xa9Y\n\xf0\x9f\n\xf0\x9f";
        cuniq_cfg_t cfg = {.has_check_chars = true, .check_chars = 2u, .count = true};
        ag_buf_t out;
        ag_buf_init(&out);
        CHECK(run_mmap(&cfg, mb_in, sizeof(mb_in) - 1u, &out) == 0);
        CHECK(out.len > 0u);
        ag_buf_destroy(&out);
    }

    // 2. CVE-2026-40164: per-process seeded wyhash preserves case-folding invariants and -U/--top
    {
        // Verify icase/exact hash agreement across short, medium, and >48-byte keys
        const char *up = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_ABCDEFGHIJKLMNOPQRSTUVWXYZ_EXTRA";
        const char *lo = "abcdefghijklmnopqrstuvwxyz0123456789_abcdefghijklmnopqrstuvwxyz_extra";
        for (size_t len = 0u; len <= strlen(up); ++len) {
            CHECK(cuniq_hash_bytes_icase(up, len) == cuniq_hash_bytes(lo, len));
            CHECK(cuniq_hash_bytes_icase(lo, len) == cuniq_hash_bytes(lo, len));
        }

        // Verify -U --top with 2048 distinct keys runs cleanly under seeded SwissTable
        ag_buf_t in;
        ag_buf_init(&in);
        for (int i = 0; i < 2048; ++i) {
            char line[32];
            int n = snprintf(line, sizeof(line), "key_%04d\n", i);
            CHECK(ag_buf_append(&in, line, (size_t)n));
            if (i < 5) {
                CHECK(ag_buf_append(&in, line, (size_t)n));
            }
        }
        cuniq_cfg_t cfg = {.unsorted = true, .count = true, .has_top = true, .top_n = 5u};
        ag_buf_t out;
        ag_buf_init(&out);
        CHECK(run_mmap(&cfg, in.data, in.len, &out) == 0);
        CHECK(strstr(out.data, "2 key_0000") != nullptr);
        ag_buf_destroy(&in);
        ag_buf_destroy(&out);
    }
}

static void test_group_modes(void) {
    const char *in = "a\na\nb\nc\nc\n";
    const char *single = "only\n";

    // Empty input must produce empty output for all 4 --group modes
    const cuniq_group_mode_t modes[4] = {
        CUNIQ_GROUP_SEPARATE,
        CUNIQ_GROUP_PREPEND,
        CUNIQ_GROUP_APPEND,
        CUNIQ_GROUP_BOTH,
    };
    for (size_t i = 0; i < 4u; ++i) {
        cuniq_cfg_t cfg;
        cuniq_cfg_init(&cfg);
        cfg.group_mode = modes[i];
        check_both(&cfg, "", 0u, "", 0u);
    }

    // Multiple groups
    {
        cuniq_cfg_t cfg;
        cuniq_cfg_init(&cfg);
        cfg.group_mode = CUNIQ_GROUP_SEPARATE;
        check_both(&cfg, in, strlen(in), "a\na\n\nb\n\nc\nc\n", 12u);
        check_both(&cfg, single, strlen(single), "only\n", 5u);

        cfg.group_mode = CUNIQ_GROUP_PREPEND;
        check_both(&cfg, in, strlen(in), "\na\na\n\nb\n\nc\nc\n", 13u);
        check_both(&cfg, single, strlen(single), "\nonly\n", 6u);

        cfg.group_mode = CUNIQ_GROUP_APPEND;
        check_both(&cfg, in, strlen(in), "a\na\n\nb\n\nc\nc\n\n", 13u);
        check_both(&cfg, single, strlen(single), "only\n\n", 6u);

        cfg.group_mode = CUNIQ_GROUP_BOTH;
        check_both(&cfg, in, strlen(in), "\na\na\n\nb\n\nc\nc\n\n", 14u);
        check_both(&cfg, single, strlen(single), "\nonly\n\n", 7u);
    }

    // -z NUL-terminated + -i + -f 1
    {
        cuniq_cfg_t cfg;
        cuniq_cfg_init(&cfg);
        cfg.group_mode = CUNIQ_GROUP_BOTH;
        cfg.zero_terminated = true;
        const char zin[] = "a\0a\0b\0";
        const char zexp[] = "\0a\0a\0\0b\0\0";
        check_both(&cfg, zin, sizeof(zin) - 1u, zexp, sizeof(zexp) - 1u);

        cuniq_cfg_init(&cfg);
        cfg.group_mode = CUNIQ_GROUP_SEPARATE;
        cfg.ignore_case = true;
        cfg.skip_fields = 1u;
        const char fin[] = "1 foo\n2 FOO\n3 bar\n";
        const char fexp[] = "1 foo\n2 FOO\n\n3 bar\n";
        check_both(&cfg, fin, strlen(fin), fexp, strlen(fexp));
    }

    // -U unsorted --group
    {
        cuniq_cfg_t cfg;
        cuniq_cfg_init(&cfg);
        cfg.unsorted = true;
        cfg.group_mode = CUNIQ_GROUP_SEPARATE;
        const char *uin = "b\na\nb\nc\na\n";
        const char *uexp = "b\nb\n\na\na\n\nc\n";
        check_both(&cfg, uin, strlen(uin), uexp, strlen(uexp));
    }
}

int main(void) {
    (void)signal(SIGPIPE, SIG_IGN);
    test_simd_icase_and_hash();
    test_fmt_count();
    test_adjacent_basic();
    test_all_repeated_and_icase();
    test_fields_chars_zero();
    test_unsorted_and_top();
    test_long_lines_and_rehash();
    test_same_file_inplace();
    test_parallel_chunk_stitching();
    test_fuzz_edge_cases();
    test_chunked_streaming_boundaries();
    test_guard_page_simd();
    test_round4_zero_cap_table_growth();
    test_round5_upstream_cve_regressions();
    test_group_modes();

    printf("cuniq_tests: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
