#include "cwc.h"

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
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

static cwc_counts_t scan_single_simd(const uint8_t *buf, size_t len, uint32_t flags) {
    cwc_chunk_res_t chunk;
    cwc_scan_chunk(buf, len, flags, &chunk);
    cwc_fold_t fold;
    cwc_fold_init(&fold);
    cwc_fold_merge(&fold, &chunk, flags);
    return cwc_fold_finish(&fold);
}

static cwc_counts_t scan_single_scalar(const uint8_t *buf, size_t len, uint32_t flags) {
    cwc_chunk_res_t chunk;
    cwc_scan_chunk_scalar(buf, len, flags, &chunk);
    cwc_fold_t fold;
    cwc_fold_init(&fold);
    cwc_fold_merge(&fold, &chunk, flags);
    return cwc_fold_finish(&fold);
}

static bool counts_equal(cwc_counts_t a, cwc_counts_t b, uint32_t flags) {
    if ((flags & CWC_FLAG_LINES) != 0 && a.lines != b.lines) return false;
    if ((flags & CWC_FLAG_WORDS) != 0 && a.words != b.words) return false;
    if ((flags & CWC_FLAG_BYTES) != 0 && a.bytes != b.bytes) return false;
    if ((flags & CWC_FLAG_CHARS) != 0 && a.chars != b.chars) return false;
    if ((flags & CWC_FLAG_MAX_LINE) != 0 && a.max_line_len != b.max_line_len) return false;
    return true;
}

static void test_basic_edge_cases(void) {
    constexpr uint32_t ALL =
        CWC_FLAG_LINES | CWC_FLAG_WORDS | CWC_FLAG_BYTES | CWC_FLAG_CHARS | CWC_FLAG_MAX_LINE;

    // Empty buffer
    cwc_counts_t c = scan_single_simd((const uint8_t *)"", 0, ALL);
    CHECK(c.lines == 0 && c.words == 0 && c.bytes == 0 && c.chars == 0 && c.max_line_len == 0);

    // Single word without trailing newline
    const char *s1 = "hello";
    c = scan_single_simd((const uint8_t *)s1, strlen(s1), ALL);
    CHECK(c.lines == 0 && c.words == 1 && c.bytes == 5 && c.chars == 5 && c.max_line_len == 5);

    // All 6 POSIX whitespace characters
    const char *s2 = " \t\n\v\f\r alpha \t beta\vgamma\fdelta\repsilon ";
    c = scan_single_simd((const uint8_t *)s2, strlen(s2), ALL);
    cwc_counts_t ref = scan_single_scalar((const uint8_t *)s2, strlen(s2), ALL);
    CHECK(c.lines == 1);
    CHECK(c.words == 5);
    CHECK(counts_equal(c, ref, ALL));

    // Only whitespace
    const char *s3 = "   \t\t\n\n\v\f\r   ";
    c = scan_single_simd((const uint8_t *)s3, strlen(s3), ALL);
    CHECK(c.lines == 2 && c.words == 0 && c.bytes == strlen(s3));

    // Every single byte 0x00..0xFF individually
    bool all_bytes_ok = true;
    for (int b = 0; b < 256; ++b) {
        uint8_t ch = (uint8_t)b;
        cwc_counts_t sc = scan_single_simd(&ch, 1, ALL);
        cwc_counts_t rf = scan_single_scalar(&ch, 1, ALL);
        if (!counts_equal(sc, rf, ALL)) {
            all_bytes_ok = false;
            break;
        }
    }
    CHECK(all_bytes_ok);
}

static void test_utf8_and_max_line(void) {
    constexpr uint32_t ALL =
        CWC_FLAG_LINES | CWC_FLAG_WORDS | CWC_FLAG_BYTES | CWC_FLAG_CHARS | CWC_FLAG_MAX_LINE;

    // 2-byte UTF-8: "café\n" -> 6 bytes, 5 chars, max_line_len = 4
    const char *u1 = "caf\xC3\xA9\n";
    cwc_counts_t c = scan_single_simd((const uint8_t *)u1, strlen(u1), ALL);
    CHECK(c.lines == 1 && c.words == 1 && c.bytes == 6 && c.chars == 5 && c.max_line_len == 4);

    // 3-byte CJK: "日本語\n" -> 10 bytes, 4 chars, display width = 6
    const char *u2 = "\xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E\n";
    c = scan_single_simd((const uint8_t *)u2, strlen(u2), ALL);
    CHECK(c.lines == 1 && c.words == 1 && c.bytes == 10 && c.chars == 4 && c.max_line_len == 6);

    // 4-byte emoji: "hi 🚀\n" -> 8 bytes, 5 chars, display width = 5 ("hi " = 3 + 2)
    const char *u3 = "hi \xF0\x9F\x9A\x80\n";
    c = scan_single_simd((const uint8_t *)u3, strlen(u3), ALL);
    CHECK(c.lines == 1 && c.words == 2 && c.bytes == 8 && c.chars == 5 && c.max_line_len == 5);

    // Combining accent: "e\xCC\x81\n" -> 4 bytes, 3 codepoints, display width = 1
    const char *u4 = "e\xCC\x81\n";
    c = scan_single_simd((const uint8_t *)u4, strlen(u4), ALL);
    CHECK(c.chars == 3 && c.max_line_len == 1);

    // Tab stops at every column residue 0..8
    const char *t0 = "\tX\n";            // 0 -> 8 -> 9
    const char *t1 = "a\tX\n";           // 1 -> 8 -> 9
    const char *t7 = "abcdefg\tX\n";     // 7 -> 8 -> 9
    const char *t8 = "abcdefgh\tX\n";    // 8 -> 16 -> 17
    const char *t2 = "a\tb\tc\n";        // 1 -> 8 -> 9 -> 16 -> 17
    CHECK(scan_single_simd((const uint8_t *)t0, strlen(t0), CWC_FLAG_MAX_LINE).max_line_len == 9);
    CHECK(scan_single_simd((const uint8_t *)t1, strlen(t1), CWC_FLAG_MAX_LINE).max_line_len == 9);
    CHECK(scan_single_simd((const uint8_t *)t7, strlen(t7), CWC_FLAG_MAX_LINE).max_line_len == 9);
    CHECK(scan_single_simd((const uint8_t *)t8, strlen(t8), CWC_FLAG_MAX_LINE).max_line_len == 17);
    CHECK(scan_single_simd((const uint8_t *)t2, strlen(t2), CWC_FLAG_MAX_LINE).max_line_len == 17);

    // Control characters: \r and \f reset column; \0, \b, \v have width 0
    const char *ctrl1 = "abc\rdefg\n";
    const char *ctrl2 = "abc\fdefg\n";
    const char *ctrl3 = "abc\vdefg\n";
    const char *ctrl4 = "a\0b\bc\n";
    CHECK(scan_single_simd((const uint8_t *)ctrl1, strlen(ctrl1), CWC_FLAG_MAX_LINE).max_line_len ==
          4);
    CHECK(scan_single_simd((const uint8_t *)ctrl2, strlen(ctrl2), CWC_FLAG_MAX_LINE).max_line_len ==
          4);
    CHECK(scan_single_simd((const uint8_t *)ctrl3, strlen(ctrl3), CWC_FLAG_MAX_LINE).max_line_len ==
          7);
    CHECK(scan_single_simd((const uint8_t *)ctrl4, 6, CWC_FLAG_MAX_LINE).max_line_len == 3);
}

static void test_simd_vs_scalar_exhaustive(void) {
    // Test every flag subset across lengths 0..520 plus 8128/8192/16320/16384/20000
    // (specifically hitting 127-iter and 255-iter SIMD accumulator flush boundaries!)
    const uint32_t flag_sets[] = {
        CWC_FLAG_LINES,
        CWC_FLAG_WORDS,
        CWC_FLAG_CHARS,
        CWC_FLAG_MAX_LINE,
        CWC_FLAG_LINES | CWC_FLAG_CHARS,
        CWC_FLAG_LINES | CWC_FLAG_WORDS | CWC_FLAG_BYTES,
        CWC_FLAG_LINES | CWC_FLAG_WORDS | CWC_FLAG_CHARS,
        CWC_FLAG_LINES | CWC_FLAG_WORDS | CWC_FLAG_BYTES | CWC_FLAG_CHARS | CWC_FLAG_MAX_LINE,
    };

    const size_t max_len = 20000u;
    uint8_t *buf = (uint8_t *)malloc(max_len);
    CHECK(buf != nullptr);
    if (buf == nullptr) return;

    // Deterministic pseudo-random mix of ASCII text, newlines, tabs, long lines, UTF-8
    uint32_t rng = 0x12345678u;
    for (size_t i = 0; i < max_len; ++i) {
        rng = rng * 1664525u + 1013904223u;
        uint32_t r = (rng >> 24) & 0xFFu;
        if (r < 20u) {
            buf[i] = '\n';
        } else if (r < 55u) {
            buf[i] = ' ';
        } else if (r < 62u) {
            buf[i] = '\t';
        } else if (r < 65u) {
            buf[i] = '\r';
        } else if (r < 70u && i + 2u < max_len) {
            // Insert valid 2-byte UTF-8 'é'
            buf[i] = 0xC3u;
            buf[i + 1u] = 0xA9u;
            i++;
        } else if (r < 74u && i + 3u < max_len) {
            // Insert valid 3-byte CJK '日'
            buf[i] = 0xE6u;
            buf[i + 1u] = 0x97u;
            buf[i + 2u] = 0xA5u;
            i += 2u;
        } else {
            buf[i] = (uint8_t)('a' + (r % 26u));
        }
    }

    // All lengths 0..520
    bool small_ok = true;
    for (size_t len = 0; len <= 520u && small_ok; ++len) {
        for (size_t f = 0; f < sizeof(flag_sets) / sizeof(flag_sets[0]); ++f) {
            cwc_counts_t s = scan_single_simd(buf, len, flag_sets[f]);
            cwc_counts_t r = scan_single_scalar(buf, len, flag_sets[f]);
            if (!counts_equal(s, r, flag_sets[f])) {
                fprintf(stderr, "SIMD mismatch at len=%zu flags=0x%x\n", len, flag_sets[f]);
                small_ok = false;
                break;
            }
        }
    }
    CHECK(small_ok);

    // Overflow-boundary lengths (127*64, 128*64, 255*64, 256*64, plus off-by-1)
    const size_t boundary_lens[] = {8127u, 8128u, 8129u, 8192u, 16319u, 16320u, 16321u, 16384u,
                                    16385u, 19999u, 20000u};
    bool boundary_ok = true;
    for (size_t b = 0; b < sizeof(boundary_lens) / sizeof(boundary_lens[0]) && boundary_ok; ++b) {
        size_t len = boundary_lens[b];
        for (size_t f = 0; f < sizeof(flag_sets) / sizeof(flag_sets[0]); ++f) {
            cwc_counts_t s = scan_single_simd(buf, len, flag_sets[f]);
            cwc_counts_t r = scan_single_scalar(buf, len, flag_sets[f]);
            if (!counts_equal(s, r, flag_sets[f])) {
                fprintf(stderr, "SIMD boundary mismatch at len=%zu flags=0x%x\n", len,
                        flag_sets[f]);
                boundary_ok = false;
                break;
            }
        }
    }
    CHECK(boundary_ok);

    // All-newlines 20000 bytes (maximum possible uint8 accumulator saturation!)
    uint8_t *all_nl = (uint8_t *)malloc(max_len);
    CHECK(all_nl != nullptr);
    if (all_nl != nullptr) {
        memset(all_nl, '\n', max_len);
        CHECK(cwc_count_lines(all_nl, max_len) == max_len);
        CHECK(cwc_count_chars(all_nl, max_len) == max_len);
        cwc_counts_t sc = scan_single_simd(all_nl, max_len, CWC_FLAG_DEFAULT);
        CHECK(sc.lines == max_len && sc.words == 0 && sc.bytes == max_len);
        free(all_nl);
    }

    // Alternating "a a a ..." (maximum possible word transitions per 64 bytes = 32!)
    for (size_t i = 0; i < max_len; ++i) {
        buf[i] = (i & 1u) ? ' ' : 'x';
    }
    cwc_counts_t alt = scan_single_simd(buf, max_len, CWC_FLAG_DEFAULT);
    CHECK(alt.lines == 0 && alt.words == max_len / 2u && alt.bytes == max_len);

    // Long pure-ASCII line (> 1000 bytes) exercising 64B NEON burst in -L
    memset(buf, 'A', 1500u);
    buf[1500u] = '\n';
    cwc_counts_t long_l = scan_single_simd(buf, 1501u, CWC_FLAG_MAX_LINE);
    CHECK(long_l.max_line_len == 1500u);

    free(buf);
}

static void test_associative_chunk_folding(void) {
    constexpr uint32_t ALL =
        CWC_FLAG_LINES | CWC_FLAG_WORDS | CWC_FLAG_BYTES | CWC_FLAG_CHARS | CWC_FLAG_MAX_LINE;

    // 1. Single giant line with tabs and NO newlines, split at every possible byte boundary!
    const char *tab_line = "ab\tcdef\tghijklm\tn\t\topqrstuv\twxyz";
    size_t tlen = strlen(tab_line);
    cwc_counts_t tab_ref = scan_single_scalar((const uint8_t *)tab_line, tlen, ALL);

    bool tab_split_ok = true;
    for (size_t cut = 1u; cut < tlen; ++cut) {
        cwc_chunk_res_t c0, c1;
        cwc_scan_chunk((const uint8_t *)tab_line, cut, ALL, &c0);
        cwc_scan_chunk((const uint8_t *)tab_line + cut, tlen - cut, ALL, &c1);
        cwc_fold_t fold;
        cwc_fold_init(&fold);
        cwc_fold_merge(&fold, &c0, ALL);
        cwc_fold_merge(&fold, &c1, ALL);
        cwc_counts_t got = cwc_fold_finish(&fold);
        if (!counts_equal(got, tab_ref, ALL)) {
            fprintf(stderr, "Tab split mismatch at cut=%zu: got L=%llu ref L=%llu\n", cut,
                    (unsigned long long)got.max_line_len, (unsigned long long)tab_ref.max_line_len);
            tab_split_ok = false;
            break;
        }
    }
    CHECK(tab_split_ok);

    // 2. Multi-line ASCII + tabs + \r + \f split into every chunk size 1..40
    const char *multi = "hello\tworld\nshort\nabc\tdef\tghi\r12345678901234567890\nfoo\fbar\tbaz\nend";
    size_t mlen = strlen(multi);
    cwc_counts_t mref = scan_single_scalar((const uint8_t *)multi, mlen, ALL);

    bool chunk_ok = true;
    for (size_t step = 1u; step <= 40u && chunk_ok; ++step) {
        cwc_fold_t fold;
        cwc_fold_init(&fold);
        for (size_t off = 0; off < mlen; off += step) {
            size_t take = (mlen - off < step) ? (mlen - off) : step;
            cwc_chunk_res_t cr;
            cwc_scan_chunk((const uint8_t *)multi + off, take, ALL, &cr);
            cwc_fold_merge(&fold, &cr, ALL);
        }
        cwc_counts_t got = cwc_fold_finish(&fold);
        if (!counts_equal(got, mref, ALL)) {
            fprintf(stderr, "Chunk fold mismatch at step=%zu\n", step);
            chunk_ok = false;
        }
    }
    CHECK(chunk_ok);
}

static void test_parallel_mmap_large_file(void) {
    char tmpl[] = "/tmp/cwc_large_XXXXXX";
    int fd = mkstemp(tmpl);
    CHECK(fd >= 0);
    if (fd < 0) return;

    // Build a > 5 MiB file with UTF-8, tabs, and varied line lengths
    const char *unit = "The quick brown fox\tjumps over the lazy dog café 日本語 🚀\n"
                       "short line\n"
                       "another\tlonger\tline\twith\tmultiple\ttab\tstops\tand\twords\n";
    size_t ulen = strlen(unit);
    size_t reps = (5u * 1024u * 1024u) / ulen + 100u;
    size_t total_bytes = reps * ulen;

    uint8_t *buf = (uint8_t *)malloc(total_bytes);
    CHECK(buf != nullptr);
    if (buf == nullptr) {
        close(fd);
        unlink(tmpl);
        return;
    }
    for (size_t r = 0; r < reps; ++r) {
        memcpy(buf + r * ulen, unit, ulen);
    }
    CHECK(ag_write_all_fd(fd, (const char *)buf, total_bytes));
    close(fd);

    constexpr uint32_t ALL =
        CWC_FLAG_LINES | CWC_FLAG_WORDS | CWC_FLAG_BYTES | CWC_FLAG_CHARS | CWC_FLAG_MAX_LINE;
    cwc_counts_t ref = scan_single_scalar(buf, total_bytes, ALL);
    free(buf);

    // Compare -j 1, -j 2, -j 4, -j 8 against scalar reference
    const uint32_t tcounts[] = {1u, 2u, 4u, 8u};
    for (size_t t = 0; t < sizeof(tcounts) / sizeof(tcounts[0]); ++t) {
        cwc_counts_t got;
        bool is_reg = false;
        bool is_dir = false;
        int err_no = 0;
        int rc = cwc_count_file(tmpl, ALL, tcounts[t], &got, &is_reg, &is_dir, &err_no);
        CHECK(rc == 0 && is_reg && !is_dir && err_no == 0);
        CHECK(counts_equal(got, ref, ALL));
    }

    // O(1) -c fast path on large regular file
    {
        cwc_counts_t got;
        bool is_reg = false;
        bool is_dir = false;
        int err_no = 0;
        int rc = cwc_count_file(tmpl, CWC_FLAG_BYTES, 4u, &got, &is_reg, &is_dir, &err_no);
        CHECK(rc == 0 && got.bytes == total_bytes);
    }

    // Pre-seeked fd test with -c
    {
        int rfd = open(tmpl, O_RDONLY);
        CHECK(rfd >= 0);
        if (rfd >= 0) {
            CHECK(lseek(rfd, 123, SEEK_SET) == 123);
            cwc_counts_t got;
            bool is_reg = false;
            int err_no = 0;
            int rc = cwc_count_fd(rfd, CWC_FLAG_BYTES, 1u, &got, &is_reg, &err_no);
            CHECK(rc == 0 && got.bytes == total_bytes - 123u);
            close(rfd);
        }
    }

    unlink(tmpl);
}

static int run_cwc_capture(const cwc_cfg_t *cfg, const char *const *paths, size_t path_count,
                           ag_buf_t *out, ag_buf_t *err) {
    char out_tmpl[] = "/tmp/cwc_out_XXXXXX";
    char err_tmpl[] = "/tmp/cwc_err_XXXXXX";
    int ofd = mkstemp(out_tmpl);
    int efd = mkstemp(err_tmpl);
    if (ofd < 0 || efd < 0) {
        if (ofd >= 0) close(ofd);
        if (efd >= 0) close(efd);
        return -1;
    }
    unlink(out_tmpl);
    unlink(err_tmpl);

    int rc = cwc_run(cfg, paths, path_count, ofd, efd);
    lseek(ofd, 0, SEEK_SET);
    lseek(efd, 0, SEEK_SET);
    (void)ag_read_all_fd(ofd, out);
    (void)ag_read_all_fd(efd, err);
    close(ofd);
    close(efd);
    return rc;
}

static void test_cli_engine_features(void) {
    char f1[] = "/tmp/cwc_f1_XXXXXX";
    char f2[] = "/tmp/cwc_f2_XXXXXX";
    char f0[] = "/tmp/cwc_f0_XXXXXX";
    int fd1 = mkstemp(f1);
    int fd2 = mkstemp(f2);
    int fd0 = mkstemp(f0);
    CHECK(fd1 >= 0 && fd2 >= 0 && fd0 >= 0);
    if (fd1 < 0 || fd2 < 0 || fd0 < 0) return;

    const char *d1 = "one two\nthree\n"; // 2 lines, 3 words, 14 bytes, L=7
    const char *d2 = "alpha\tbeta\n";    // 1 line, 2 words, 11 bytes, L=12
    CHECK(ag_write_all_fd(fd1, d1, strlen(d1)));
    CHECK(ag_write_all_fd(fd2, d2, strlen(d2)));
    close(fd1);
    close(fd2);

    // Multi-file default (-l -w -c) + auto total preserving order
    {
        cwc_cfg_t cfg = {.flags = 0u, .total_mode = CWC_TOTAL_AUTO, .threads = 4u};
        const char *paths[2] = {f1, f2};
        ag_buf_t out, err;
        ag_buf_init(&out);
        ag_buf_init(&err);
        int rc = run_cwc_capture(&cfg, paths, 2u, &out, &err);
        CHECK(rc == 0);
        CHECK(err.len == 0);
        char expected[512];
        snprintf(expected, sizeof(expected), " 2  3 14 %s\n 1  2 11 %s\n 3  5 25 total\n", f1, f2);
        CHECK(out.len == strlen(expected) && strcmp(out.data, expected) == 0);
        ag_buf_destroy(&out);
        ag_buf_destroy(&err);
    }

    // --total=only
    {
        cwc_cfg_t cfg = {.flags = CWC_FLAG_DEFAULT, .total_mode = CWC_TOTAL_ONLY, .threads = 2u};
        const char *paths[2] = {f1, f2};
        ag_buf_t out, err;
        ag_buf_init(&out);
        ag_buf_init(&err);
        int rc = run_cwc_capture(&cfg, paths, 2u, &out, &err);
        CHECK(rc == 0 && out.data != nullptr && strcmp(out.data, "3 5 25\n") == 0);
        ag_buf_destroy(&out);
        ag_buf_destroy(&err);
    }

    // --total=never
    {
        cwc_cfg_t cfg = {.flags = CWC_FLAG_LINES | CWC_FLAG_MAX_LINE,
                         .total_mode = CWC_TOTAL_NEVER,
                         .threads = 2u};
        const char *paths[2] = {f1, f2};
        ag_buf_t out, err;
        ag_buf_init(&out);
        ag_buf_init(&err);
        int rc = run_cwc_capture(&cfg, paths, 2u, &out, &err);
        CHECK(rc == 0 && out.data != nullptr && strstr(out.data, "total") == nullptr);
        ag_buf_destroy(&out);
        ag_buf_destroy(&err);
    }

    // --total=always with single file
    {
        cwc_cfg_t cfg = {.flags = CWC_FLAG_WORDS, .total_mode = CWC_TOTAL_ALWAYS, .threads = 1u};
        const char *paths[1] = {f1};
        ag_buf_t out, err;
        ag_buf_init(&out);
        ag_buf_init(&err);
        int rc = run_cwc_capture(&cfg, paths, 1u, &out, &err);
        CHECK(rc == 0 && out.data != nullptr && strstr(out.data, "3 total\n") != nullptr);
        ag_buf_destroy(&out);
        ag_buf_destroy(&err);
    }

    // --files0-from=F
    {
        CHECK(ag_write_all_fd(fd0, f2, strlen(f2) + 1u));
        CHECK(ag_write_all_fd(fd0, f1, strlen(f1) + 1u));
        close(fd0);

        cwc_cfg_t cfg = {.flags = CWC_FLAG_LINES | CWC_FLAG_MAX_LINE,
                         .total_mode = CWC_TOTAL_AUTO,
                         .threads = 2u,
                         .files0_from = f0};
        ag_buf_t out, err;
        ag_buf_init(&out);
        ag_buf_init(&err);
        int rc = run_cwc_capture(&cfg, nullptr, 0u, &out, &err);
        CHECK(rc == 0 && err.len == 0);
        // Verify order (f2 first, then f1) and max_line_len total = max(12, 7) = 12
        char expected[512];
        snprintf(expected, sizeof(expected), " 1 12 %s\n 2  7 %s\n 3 12 total\n", f2, f1);
        CHECK(out.data != nullptr && strcmp(out.data, expected) == 0);
        ag_buf_destroy(&out);
        ag_buf_destroy(&err);

        // Extra operand with --files0-from must fail with rc=2
        const char *extra[1] = {f1};
        ag_buf_init(&out);
        ag_buf_init(&err);
        rc = run_cwc_capture(&cfg, extra, 1u, &out, &err);
        CHECK(rc == 2 && err.len > 0);
        ag_buf_destroy(&out);
        ag_buf_destroy(&err);
    }

    // Missing file error handling (returns 1, still processes valid files)
    {
        cwc_cfg_t cfg = {.flags = CWC_FLAG_LINES, .total_mode = CWC_TOTAL_AUTO, .threads = 2u};
        const char *paths[2] = {"/tmp/cwc_does_not_exist_99999", f1};
        ag_buf_t out, err;
        ag_buf_init(&out);
        ag_buf_init(&err);
        int rc = run_cwc_capture(&cfg, paths, 2u, &out, &err);
        CHECK(rc == 1 && err.len > 0 && out.data != nullptr && strstr(out.data, "total") != nullptr);
        ag_buf_destroy(&out);
        ag_buf_destroy(&err);
    }

    unlink(f1);
    unlink(f2);
    unlink(f0);
}

static void test_locale_and_invalid_utf8(void) {
    constexpr uint32_t ALL =
        CWC_FLAG_LINES | CWC_FLAG_WORDS | CWC_FLAG_BYTES | CWC_FLAG_CHARS | CWC_FLAG_MAX_LINE;
    constexpr uint32_t ALL_C = ALL | CWC_FLAG_C_LOCALE;

    // C locale: -m counts bytes, non-ASCII has width 0 for -L
    const char *cafe = "caf\xC3\xA9\n";
    cwc_counts_t cc = scan_single_simd((const uint8_t *)cafe, strlen(cafe), ALL_C);
    cwc_counts_t cref = scan_single_scalar((const uint8_t *)cafe, strlen(cafe), ALL_C);
    CHECK(cc.chars == 6u && cc.bytes == 6u && cc.max_line_len == 3u);
    CHECK(counts_equal(cc, cref, ALL));

    const char *cjk = "\xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E\n";
    cc = scan_single_simd((const uint8_t *)cjk, strlen(cjk), ALL_C);
    CHECK(cc.chars == 10u && cc.max_line_len == 0u);

    // Invalid UTF-8 sequences in UTF-8 locale (GNU wc -m skips invalid bytes)
    const uint8_t inv1[] = {'a', 0xFF, 0xFE, 0x80, 'b', '\n'};
    cwc_counts_t u1 = scan_single_simd(inv1, sizeof(inv1), ALL);
    cwc_counts_t u1r = scan_single_scalar(inv1, sizeof(inv1), ALL);
    CHECK(u1.chars == 3u && u1.max_line_len == 2u && counts_equal(u1, u1r, ALL));

    // Overlong 2-byte, surrogate, >U+10FFFF, truncated lead byte in >64B buffer (hits SIMD validator!)
    uint8_t big[128];
    memset(big, 'x', sizeof(big));
    big[60] = 0xC0u;
    big[61] = 0xAFu;
    big[70] = 0xEDu;
    big[71] = 0xA0u;
    big[72] = 0x80u;
    big[80] = 0xF4u;
    big[81] = 0x90u;
    big[82] = 0x80u;
    big[83] = 0x80u;
    big[127] = '\n';
    cwc_counts_t b_simd = scan_single_simd(big, sizeof(big), ALL);
    cwc_counts_t b_ref = scan_single_scalar(big, sizeof(big), ALL);
    CHECK(counts_equal(b_simd, b_ref, ALL));
    CHECK(b_simd.chars == sizeof(big) - 9u);

    // C-locale -m O(1) fstat fast path on regular file
    char tmpl[] = "/tmp/cwc_cloc_XXXXXX";
    int fd = mkstemp(tmpl);
    CHECK(fd >= 0);
    if (fd >= 0) {
        CHECK(ag_write_all_fd(fd, cjk, strlen(cjk)));
        close(fd);
        cwc_counts_t got;
        bool is_reg = false;
        bool is_dir = false;
        int err_no = 0;
        int rc = cwc_count_file(tmpl, CWC_FLAG_CHARS | CWC_FLAG_C_LOCALE, 2u, &got, &is_reg,
                                &is_dir, &err_no);
        CHECK(rc == 0 && got.chars == 10u && got.bytes == 10u);
        unlink(tmpl);
    }
}

static void test_fuzz_regressions(void) {
    constexpr uint32_t ALL =
        CWC_FLAG_LINES | CWC_FLAG_WORDS | CWC_FLAG_BYTES | CWC_FLAG_CHARS | CWC_FLAG_MAX_LINE;

    // 1. Regression for SWAR count_lines_swar borrow false positive on "\n\v" (0x0A followed by 0x0B)
    const uint8_t swar_repro[16] = {
        0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x16, 0x17,
        0x00, 0x00, 0x0d, 0x16, 0x0b, 0x0c, 0xd3, 0xd4,
    };
    CHECK(cwc_count_lines(swar_repro, sizeof(swar_repro)) == 1u);
    cwc_counts_t r_simd = scan_single_simd(swar_repro, sizeof(swar_repro), ALL);
    cwc_counts_t r_scal = scan_single_scalar(swar_repro, sizeof(swar_repro), ALL);
    CHECK(r_simd.lines == 1u && counts_equal(r_simd, r_scal, ALL));

    // 2. Regression for SWAR count_lines_swar 8-bit horizontal sum overflow (>= 256 newlines in 2040B)
    uint8_t many_nl[2866];
    memset(many_nl, '\n', sizeof(many_nl));
    CHECK(cwc_count_lines(many_nl, sizeof(many_nl)) == sizeof(many_nl));
    cwc_counts_t m_simd = scan_single_simd(many_nl, sizeof(many_nl), CWC_FLAG_LINES);
    cwc_counts_t m_scal = scan_single_scalar(many_nl, sizeof(many_nl), CWC_FLAG_LINES);
    CHECK(m_simd.lines == sizeof(many_nl) && m_scal.lines == sizeof(many_nl));

    // 3. Multi-byte UTF-8 straddling the 4096-byte SIMD block boundary + 3-way monoid associativity
    uint8_t big_utf8[4200];
    memset(big_utf8, 'a', sizeof(big_utf8));
    // 4-byte emoji starting at byte 4094 (straddles 4096)
    big_utf8[4094] = 0xF0u;
    big_utf8[4095] = 0x9Fu;
    big_utf8[4096] = 0x9Au;
    big_utf8[4097] = 0x80u;
    big_utf8[4098] = '\t';
    big_utf8[4199] = '\n';

    cwc_counts_t u_simd = scan_single_simd(big_utf8, sizeof(big_utf8), ALL);
    cwc_counts_t u_scal = scan_single_scalar(big_utf8, sizeof(big_utf8), ALL);
    CHECK(counts_equal(u_simd, u_scal, ALL));
    CHECK(u_simd.chars == sizeof(big_utf8) - 3u);

    // 3-way monoid associativity across C locale arbitrary splits
    uint32_t fl_c = ALL | CWC_FLAG_C_LOCALE;
    cwc_chunk_res_t c1, c2, c3, whole;
    cwc_scan_chunk(big_utf8, 4095u, fl_c, &c1);
    cwc_scan_chunk(big_utf8 + 4095u, 4u, fl_c, &c2);
    cwc_scan_chunk(big_utf8 + 4099u, sizeof(big_utf8) - 4099u, fl_c, &c3);
    cwc_scan_chunk(big_utf8, sizeof(big_utf8), fl_c, &whole);

    cwc_chunk_res_t lhs = c1;
    cwc_chunk_combine(&lhs, &c2, fl_c);
    cwc_chunk_combine(&lhs, &c3, fl_c);
    cwc_chunk_res_t rhs = c2;
    cwc_chunk_combine(&rhs, &c3, fl_c);
    cwc_chunk_res_t rhs2 = c1;
    cwc_chunk_combine(&rhs2, &rhs, fl_c);

    cwc_fold_t f1, f2, fw;
    cwc_fold_init(&f1); cwc_fold_merge(&f1, &lhs, fl_c);
    cwc_fold_init(&f2); cwc_fold_merge(&f2, &rhs2, fl_c);
    cwc_fold_init(&fw); cwc_fold_merge(&fw, &whole, fl_c);
    CHECK(counts_equal(cwc_fold_finish(&f1), cwc_fold_finish(&fw), fl_c));
    CHECK(counts_equal(cwc_fold_finish(&f2), cwc_fold_finish(&fw), fl_c));

    // 4. PROT_NONE hardware guard-page SIMD boundary sweep (lengths 0..130, 255..260)
    {
        long ps = sysconf(_SC_PAGESIZE);
        size_t page_sz = (ps > 0) ? (size_t)ps : 4096u;
        uint8_t *mem = (uint8_t *)mmap(nullptr, page_sz * 3u, PROT_READ | PROT_WRITE,
                                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        CHECK(mem != MAP_FAILED);
        if (mem != MAP_FAILED) {
            CHECK(mprotect(mem, page_sz, PROT_NONE) == 0);
            CHECK(mprotect(mem + page_sz * 2u, page_sz, PROT_NONE) == 0);
            uint8_t *guard_hi = mem + page_sz * 2u;

            static const uint32_t k_flags[] = {
                CWC_FLAG_LINES,
                CWC_FLAG_WORDS,
                CWC_FLAG_CHARS,
                CWC_FLAG_MAX_LINE,
                CWC_FLAG_LINES | CWC_FLAG_WORDS | CWC_FLAG_CHARS | CWC_FLAG_MAX_LINE | CWC_FLAG_BYTES,
                CWC_FLAG_LINES | CWC_FLAG_WORDS | CWC_FLAG_CHARS | CWC_FLAG_MAX_LINE | CWC_FLAG_BYTES |
                    CWC_FLAG_C_LOCALE,
            };
            static const uint8_t k_pat[] = {'a', ' ', '\t', 0xC3u, 0xA9u, '\n', 0xE4u, 0xB8u, 0xADu, 'z'};
            for (size_t len = 0u; len <= 260u; ++len) {
                if (len > 130u && len < 255u) continue;
                uint8_t *p = guard_hi - len;
                for (size_t i = 0; i < len; ++i) p[i] = k_pat[i % sizeof(k_pat)];
                for (size_t fi = 0; fi < sizeof(k_flags) / sizeof(k_flags[0]); ++fi) {
                    cwc_counts_t s = scan_single_simd(p, len, k_flags[fi]);
                    cwc_counts_t r = scan_single_scalar(p, len, k_flags[fi]);
                    CHECK(counts_equal(s, r, k_flags[fi]));
                }
            }
            munmap(mem, page_sz * 3u);
        }
    }
}

static void test_json_output(void) {
    char f1[] = "/tmp/cwc_json1_XXXXXX";
    char f2[] = "/tmp/cwc_json2_XXXXXX";
    int fd1 = mkstemp(f1);
    int fd2 = mkstemp(f2);
    CHECK(fd1 >= 0 && fd2 >= 0);
    if (fd1 < 0 || fd2 < 0) {
        if (fd1 >= 0) close(fd1);
        if (fd2 >= 0) close(fd2);
        return;
    }
    const char *d1 = "one two\nthree\n";
    const char *d2 = "alpha\tbeta\n";
    CHECK(ag_write_all_fd(fd1, d1, strlen(d1)));
    CHECK(ag_write_all_fd(fd2, d2, strlen(d2)));
    close(fd1);
    close(fd2);

    // 1. Single file default metrics (--total=auto -> no total)
    {
        cwc_cfg_t cfg = {.flags = 0u, .total_mode = CWC_TOTAL_AUTO, .threads = 1u, .json_output = true};
        const char *paths[1] = {f1};
        ag_buf_t out, err;
        ag_buf_init(&out);
        ag_buf_init(&err);
        CHECK(run_cwc_capture(&cfg, paths, 1u, &out, &err) == 0 && err.len == 0);
        char exp[512];
        snprintf(exp, sizeof(exp), "{\"files\":[{\"path\":\"%s\",\"lines\":2,\"words\":3,\"bytes\":14}]}\n", f1);
        CHECK(out.data != nullptr && strcmp(out.data, exp) == 0);
        ag_buf_destroy(&out);
        ag_buf_destroy(&err);
    }

    // 2. Multi-file with all metrics (--total=auto -> includes total)
    {
        cwc_cfg_t cfg = {.flags = CWC_FLAG_METRICS,
                         .total_mode = CWC_TOTAL_AUTO,
                         .threads = 2u,
                         .json_output = true};
        const char *paths[2] = {f1, f2};
        ag_buf_t out, err;
        ag_buf_init(&out);
        ag_buf_init(&err);
        CHECK(run_cwc_capture(&cfg, paths, 2u, &out, &err) == 0 && err.len == 0);
        CHECK(out.data != nullptr && strstr(out.data, "\"max_line_length\":7") != nullptr);
        CHECK(out.data != nullptr && strstr(out.data, "\"max_line_length\":12") != nullptr);
        CHECK(out.data != nullptr &&
              strstr(out.data, "\"total\":{\"lines\":3,\"words\":5,\"chars\":25,\"bytes\":25,\"max_line_length\":12}") != nullptr);
        ag_buf_destroy(&out);
        ag_buf_destroy(&err);
    }

    // 3. --total=only and --total=never
    {
        cwc_cfg_t cfg = {.flags = CWC_FLAG_LINES | CWC_FLAG_BYTES,
                         .total_mode = CWC_TOTAL_ONLY,
                         .threads = 1u,
                         .json_output = true};
        const char *paths[2] = {f1, f2};
        ag_buf_t out, err;
        ag_buf_init(&out);
        ag_buf_init(&err);
        CHECK(run_cwc_capture(&cfg, paths, 2u, &out, &err) == 0);
        CHECK(out.data != nullptr && strcmp(out.data, "{\"total\":{\"lines\":3,\"bytes\":25}}\n") == 0);
        ag_buf_destroy(&out);
        ag_buf_destroy(&err);

        cfg.total_mode = CWC_TOTAL_NEVER;
        ag_buf_init(&out);
        ag_buf_init(&err);
        CHECK(run_cwc_capture(&cfg, paths, 2u, &out, &err) == 0);
        CHECK(out.data != nullptr && strstr(out.data, "\"total\"") == nullptr);
        ag_buf_destroy(&out);
        ag_buf_destroy(&err);
    }

    // 4. Special characters & raw non-UTF-8 bytes in filename (via directory path / escaping check)
    {
        char dir_tmpl[] = "/tmp/cwc_jsondir_XXXXXX";
        CHECK(mkdtemp(dir_tmpl) != nullptr);
        char weird[512];
        snprintf(weird, sizeof(weird), "%s/a\"b\\c\td.txt", dir_tmpl);
        int wfd = open(weird, O_WRONLY | O_CREAT | O_TRUNC, 0644);
        CHECK(wfd >= 0);
        if (wfd >= 0) {
            CHECK(ag_write_all_fd(wfd, "hi\n", 3u));
            close(wfd);
            cwc_cfg_t cfg = {.flags = CWC_FLAG_LINES,
                             .total_mode = CWC_TOTAL_AUTO,
                             .threads = 1u,
                             .json_output = true};
            const char *paths[1] = {weird};
            ag_buf_t out, err;
            ag_buf_init(&out);
            ag_buf_init(&err);
            CHECK(run_cwc_capture(&cfg, paths, 1u, &out, &err) == 0);
            CHECK(out.data != nullptr && strstr(out.data, "a\\\"b\\\\c\\td.txt") != nullptr);
            ag_buf_destroy(&out);
            ag_buf_destroy(&err);
            unlink(weird);
        }
        rmdir(dir_tmpl);
    }

    unlink(f1);
    unlink(f2);
}

int main(void) {
    test_basic_edge_cases();
    test_utf8_and_max_line();
    test_locale_and_invalid_utf8();
    test_simd_vs_scalar_exhaustive();
    test_associative_chunk_folding();
    test_parallel_mmap_large_file();
    test_cli_engine_features();
    test_fuzz_regressions();
    test_json_output();

    printf("cwc_tests: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
