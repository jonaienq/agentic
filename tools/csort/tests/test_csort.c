#include "csort.h"

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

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

#define CHECK_STR_EQ(actual, actual_len, expected)                                                 \
    do {                                                                                           \
        size_t _elen = strlen(expected);                                                           \
        if ((actual_len) == _elen &&                                                               \
            (_elen == 0u || memcmp((actual), (expected), _elen) == 0)) {                           \
            g_pass++;                                                                              \
        } else {                                                                                   \
            g_fail++;                                                                              \
            fprintf(stderr, "FAIL %s:%d: string mismatch (got %zu bytes, want %zu bytes)\n",       \
                    __FILE__, __LINE__, (size_t)(actual_len), _elen);                              \
            fprintf(stderr, "  got : [%.*s]\n", (int)(actual_len), (actual) ? (actual) : "");      \
            fprintf(stderr, "  want: [%s]\n", (expected));                                         \
        }                                                                                          \
    } while (0)

static bool write_tmp_file(char *tmpl, const char *data, size_t len) {
    int fd = mkstemp(tmpl);
    if (fd < 0) return false;
    bool ok = (len == 0u) ? true : ag_write_all_fd(fd, data, len);
    close(fd);
    return ok;
}

static int run_mem_input(const csort_cfg_t *cfg, const char *input, size_t input_len,
                         ag_buf_t *out) {
    char in_tmpl[] = "/tmp/csort_test_in_XXXXXX";
    if (!write_tmp_file(in_tmpl, input, input_len)) return -1;

    char out_tmpl[] = "/tmp/csort_test_out_XXXXXX";
    int out_fd = mkstemp(out_tmpl);
    if (out_fd < 0) {
        unlink(in_tmpl);
        return -1;
    }
    unlink(out_tmpl);

    const char *paths[1] = {in_tmpl};
    int rc = csort_run(cfg, paths, 1u, out_fd);
    lseek(out_fd, 0, SEEK_SET);
    (void)ag_read_all_fd(out_fd, out);
    close(out_fd);
    unlink(in_tmpl);
    return rc;
}

static void test_parse_keydef_and_size(void) {
    csort_key_t k;
    char err[128];

    CHECK(csort_parse_keydef("2", &k, err, sizeof(err)));
    CHECK(k.start_field == 2u && k.start_char == 1u && k.end_field == 0u && !k.has_local_opts);

    CHECK(csort_parse_keydef("2.3b,4.5nr", &k, err, sizeof(err)));
    CHECK(k.start_field == 2u && k.start_char == 3u && k.end_field == 4u && k.end_char == 5u);
    CHECK(k.skip_blanks_start && !k.skip_blanks_end && k.has_local_opts);
    CHECK((k.opts & CSORT_OPT_NUMERIC) != 0 && (k.opts & CSORT_OPT_REVERSE) != 0);

    CHECK(csort_parse_keydef("1,1.0bf", &k, err, sizeof(err)));
    CHECK(k.end_field == 1u && k.end_char == 0u && k.skip_blanks_end);
    CHECK((k.opts & CSORT_OPT_FOLD) != 0);

    CHECK(!csort_parse_keydef("", &k, err, sizeof(err)));
    CHECK(!csort_parse_keydef("0", &k, err, sizeof(err)));
    CHECK(!csort_parse_keydef("1.0", &k, err, sizeof(err)));
    CHECK(!csort_parse_keydef("1,0", &k, err, sizeof(err)));
    CHECK(!csort_parse_keydef("1z", &k, err, sizeof(err)));

    size_t sz = 0;
    CHECK(csort_parse_size("512K", &sz) && sz == 512u * 1024u);
    CHECK(csort_parse_size("64M", &sz) && sz == 64u * 1024u * 1024u);
    CHECK(csort_parse_size("1G", &sz) && sz == 1024u * 1024u * 1024u);
    CHECK(csort_parse_size("4096b", &sz) && sz == 4096u);
    CHECK(csort_parse_size("2MiB", &sz) && sz == 2u * 1024u * 1024u);
    CHECK(csort_parse_size("10%", &sz) && sz >= CSORT_MIN_BUF_SIZE);
    CHECK(!csort_parse_size("0", &sz));
    CHECK(!csort_parse_size("-5M", &sz));
    CHECK(!csort_parse_size("10X", &sz));
}

static void test_simd_count_delim(void) {
    char buf[4096];
    memset(buf, 'x', sizeof(buf));
    size_t expected = 0;
    for (size_t i = 0; i < sizeof(buf); i += 17u) {
        buf[i] = '\n';
        expected++;
    }
    CHECK(csort_simd_count_delim(buf, sizeof(buf), '\n') == expected);
    CHECK(csort_simd_count_delim(buf, 0u, '\n') == 0u);
    CHECK(csort_simd_count_delim(buf, 1u, '\n') == 1u);
    CHECK(csort_simd_count_delim(buf, 16u, '\n') == 1u);
    CHECK(csort_simd_count_delim(buf, 18u, '\n') == 2u);
    CHECK(csort_simd_count_delim(buf, 65u, '\n') == 4u);

    // NUL delimiter
    memset(buf, 'a', 256u);
    buf[0] = '\0';
    buf[63] = '\0';
    buf[64] = '\0';
    buf[127] = '\0';
    buf[255] = '\0';
    CHECK(csort_simd_count_delim(buf, 256u, '\0') == 5u);
}

static void test_comparators(void) {
    // Numeric (-n)
    CHECK(csort_cmp_numeric("-2", 2, "10", 2) < 0);
    CHECK(csort_cmp_numeric("1.5", 3, "1.50", 4) == 0);
    CHECK(csort_cmp_numeric("-0", 2, "0", 1) == 0);
    CHECK(csort_cmp_numeric("+3", 2, "0", 1) == 0);
    CHECK(csort_cmp_numeric("abc", 3, "0", 1) == 0);
    CHECK(csort_cmp_numeric("999999999999999999999999999991", 30,
                            "999999999999999999999999999992", 30) < 0);
    CHECK(csort_cmp_numeric("-999999999999999999999999999992", 31,
                            "-999999999999999999999999999991", 31) < 0);
    CHECK(csort_cmp_numeric("0.00000000000000000001", 22,
                            "0.00000000000000000002", 22) < 0);

    // General numeric (-g)
    CHECK(csort_cmp_gnumeric("abc", 3, "nan", 3) < 0);
    CHECK(csort_cmp_gnumeric("nan", 3, "-inf", 4) < 0);
    CHECK(csort_cmp_gnumeric("-inf", 4, "-1e300", 6) < 0);
    CHECK(csort_cmp_gnumeric("-0.0", 4, "0.0", 3) == 0);
    CHECK(csort_cmp_gnumeric("20", 2, "1e2", 3) < 0);
    CHECK(csort_cmp_gnumeric("1e2", 3, "inf", 3) < 0);

    // Human numeric (-h)
    CHECK(csort_cmp_human("-2M", 3, "-1K", 3) < 0);
    CHECK(csort_cmp_human("-1K", 3, "-1", 2) < 0);
    CHECK(csort_cmp_human("-0K", 3, "0", 1) == 0);
    CHECK(csort_cmp_human("0", 1, "0K", 2) == 0);
    CHECK(csort_cmp_human("1024", 4, "1K", 2) < 0);
    CHECK(csort_cmp_human("1K", 2, "1KiB", 4) == 0);
    CHECK(csort_cmp_human("1k", 2, "1K", 2) == 0);
    CHECK(csort_cmp_human("1024K", 5, "1M", 2) < 0);
    CHECK(csort_cmp_human("2M", 2, "1G", 2) < 0);

    // Version sort (-V, GNU filenvercmp semantics)
    CHECK(csort_cmp_version("v1.2", 4, "v1.10", 5) < 0);
    CHECK(csort_cmp_version("v1.02", 5, "v1.2", 4) == 0);
    CHECK(csort_cmp_version("1.0~rc1", 7, "1.0", 3) < 0);
    CHECK(csort_cmp_version("v1.2a", 5, "v1.2-", 5) < 0);
    CHECK(csort_cmp_version("v1.2-", 5, "v1.2.1", 6) < 0);
    CHECK(csort_cmp_version(".", 1, "..", 2) < 0);
    CHECK(csort_cmp_version("..", 2, ".a", 2) < 0);
    CHECK(csort_cmp_version(".a", 2, "a", 1) < 0);
    CHECK(csort_cmp_version("foo-1.0.tar.gz", 14, "foo-1.0.1.tar.gz", 16) < 0);
    CHECK(csort_cmp_version("foo.txt", 7, "foo-1.txt", 9) < 0);

    // Text (-f, -d)
    CHECK(csort_cmp_text("a", 1, "Z", 1, CSORT_OPT_FOLD) < 0);
    CHECK(csort_cmp_text("Z", 1, "[", 1, CSORT_OPT_FOLD) < 0);
    CHECK(csort_cmp_text("[", 1, "_", 1, CSORT_OPT_FOLD) < 0);
    CHECK(csort_cmp_text("a-b", 3, "ab", 2, CSORT_OPT_DICT) == 0);
    CHECK(csort_cmp_text("a b", 3, "a-b", 3, CSORT_OPT_DICT) < 0);
}

static void test_basic_modes_and_flags(void) {
    csort_cfg_t cfg;
    ag_buf_t out;

    // Basic lexicographic + missing trailing newline
    csort_cfg_init(&cfg);
    ag_buf_init(&out);
    CHECK(run_mem_input(&cfg, "cherry\napple\nbanana", 19, &out) == 0);
    CHECK_STR_EQ(out.data, out.len, "apple\nbanana\ncherry\n");
    ag_buf_destroy(&out);

    // Empty input
    csort_cfg_init(&cfg);
    ag_buf_init(&out);
    CHECK(run_mem_input(&cfg, "", 0, &out) == 0);
    CHECK(out.len == 0u);
    ag_buf_destroy(&out);

    // Reverse (-r)
    csort_cfg_init(&cfg);
    cfg.global_opts = CSORT_OPT_REVERSE;
    ag_buf_init(&out);
    CHECK(run_mem_input(&cfg, "a\nc\nb\n", 6, &out) == 0);
    CHECK_STR_EQ(out.data, out.len, "c\nb\na\n");
    ag_buf_destroy(&out);

    // Numeric (-n) matching LC_ALL=C sort -n
    csort_cfg_init(&cfg);
    cfg.global_opts = CSORT_OPT_NUMERIC;
    ag_buf_init(&out);
    const char *num_in = "10\n-2\nabc\n0\n-0\n1.5\n1.50\n+3\n";
    CHECK(run_mem_input(&cfg, num_in, strlen(num_in), &out) == 0);
    CHECK_STR_EQ(out.data, out.len, "-2\n+3\n-0\n0\nabc\n1.5\n1.50\n10\n");
    ag_buf_destroy(&out);

    // General numeric (-g)
    csort_cfg_init(&cfg);
    cfg.global_opts = CSORT_OPT_GNUMERIC;
    ag_buf_init(&out);
    const char *gnum_in = "1e2\n20\n-1.5e-1\nnan\ninf\n-inf\nabc\n0\n";
    CHECK(run_mem_input(&cfg, gnum_in, strlen(gnum_in), &out) == 0);
    CHECK_STR_EQ(out.data, out.len, "abc\nnan\n-inf\n-1.5e-1\n0\n20\n1e2\ninf\n");
    ag_buf_destroy(&out);

    // Human numeric (-h)
    csort_cfg_init(&cfg);
    cfg.global_opts = CSORT_OPT_HNUMERIC;
    ag_buf_init(&out);
    const char *hnum_in = "1K\n1k\n1000\n1024\n2M\n500\n-1K\n-2M\n0\n1G\n1KiB\n";
    CHECK(run_mem_input(&cfg, hnum_in, strlen(hnum_in), &out) == 0);
    CHECK_STR_EQ(out.data, out.len, "-2M\n-1K\n0\n500\n1000\n1024\n1K\n1KiB\n1k\n2M\n1G\n");
    ag_buf_destroy(&out);

    // Version sort (-V)
    csort_cfg_init(&cfg);
    cfg.global_opts = CSORT_OPT_VERSION;
    ag_buf_init(&out);
    const char *ver_in = "v1.10\nv1.2\nv1.02\nv1.2.1\nv1.2a\nv1.2-\n";
    CHECK(run_mem_input(&cfg, ver_in, strlen(ver_in), &out) == 0);
    CHECK_STR_EQ(out.data, out.len, "v1.02\nv1.2\nv1.2a\nv1.2-\nv1.2.1\nv1.10\n");
    ag_buf_destroy(&out);

    // Ignore case + unique (-f -u) preserves first occurrence in input order
    csort_cfg_init(&cfg);
    cfg.global_opts = CSORT_OPT_FOLD;
    cfg.unique = true;
    ag_buf_init(&out);
    CHECK(run_mem_input(&cfg, "B\nb\na\nA\n", 8, &out) == 0);
    CHECK_STR_EQ(out.data, out.len, "a\nB\n");
    ag_buf_destroy(&out);

    // Dictionary order (-d)
    csort_cfg_init(&cfg);
    cfg.global_opts = CSORT_OPT_DICT;
    ag_buf_init(&out);
    const char *dict_in = "a-b\na b\nab\na_b\n";
    CHECK(run_mem_input(&cfg, dict_in, strlen(dict_in), &out) == 0);
    CHECK_STR_EQ(out.data, out.len, "a b\na-b\na_b\nab\n");
    ag_buf_destroy(&out);

    // Zero-terminated (-z)
    csort_cfg_init(&cfg);
    cfg.delim = '\0';
    ag_buf_init(&out);
    const char z_in[] = "c\0a\0b\0";
    CHECK(run_mem_input(&cfg, z_in, sizeof(z_in) - 1u, &out) == 0);
    CHECK(out.len == 6u && memcmp(out.data, "a\0b\0c\0", 6u) == 0);
    ag_buf_destroy(&out);
}

static void test_keys_and_stability(void) {
    csort_cfg_t cfg;
    ag_buf_t out;
    char err[128];

    // -t, -k2,2n -k1,1
    csort_cfg_init(&cfg);
    cfg.has_sep = true;
    cfg.sep = ',';
    CHECK(csort_parse_keydef("2,2n", &cfg.keys[cfg.key_count++], err, sizeof(err)));
    CHECK(csort_parse_keydef("1,1", &cfg.keys[cfg.key_count++], err, sizeof(err)));
    ag_buf_init(&out);
    const char *csv = "beta,10,x\nalpha,10,y\ngamma,2,z\ndelta,100,w\n";
    CHECK(run_mem_input(&cfg, csv, strlen(csv), &out) == 0);
    CHECK_STR_EQ(out.data, out.len, "gamma,2,z\nalpha,10,y\nbeta,10,x\ndelta,100,w\n");
    ag_buf_destroy(&out);

    // -k1,1r (last-resort stays ascending) vs -k1,1 -r (last-resort reversed)
    csort_cfg_init(&cfg);
    CHECK(csort_parse_keydef("1,1r", &cfg.keys[cfg.key_count++], err, sizeof(err)));
    ag_buf_init(&out);
    CHECK(run_mem_input(&cfg, "a 2\na 1\nb 3\n", 12, &out) == 0);
    CHECK_STR_EQ(out.data, out.len, "b 3\na 1\na 2\n");
    ag_buf_destroy(&out);

    csort_cfg_init(&cfg);
    cfg.global_opts = CSORT_OPT_REVERSE;
    CHECK(csort_parse_keydef("1,1", &cfg.keys[cfg.key_count++], err, sizeof(err)));
    ag_buf_init(&out);
    CHECK(run_mem_input(&cfg, "a 2\na 1\nb 3\n", 12, &out) == 0);
    CHECK_STR_EQ(out.data, out.len, "b 3\na 2\na 1\n");
    ag_buf_destroy(&out);

    // -k1,1 -s (stable preserves input order)
    csort_cfg_init(&cfg);
    cfg.stable = true;
    CHECK(csort_parse_keydef("1,1", &cfg.keys[cfg.key_count++], err, sizeof(err)));
    ag_buf_init(&out);
    CHECK(run_mem_input(&cfg, "a 2\na 1\nb 3\n", 12, &out) == 0);
    CHECK_STR_EQ(out.data, out.len, "a 2\na 1\nb 3\n");
    ag_buf_destroy(&out);

    // -k1,1 -u (keeps first of equal-key lines)
    csort_cfg_init(&cfg);
    cfg.unique = true;
    CHECK(csort_parse_keydef("1,1", &cfg.keys[cfg.key_count++], err, sizeof(err)));
    ag_buf_init(&out);
    CHECK(run_mem_input(&cfg, "a 2\na 1\nb 3\n", 12, &out) == 0);
    CHECK_STR_EQ(out.data, out.len, "a 2\nb 3\n");
    ag_buf_destroy(&out);

    // -k2.2,2.3n (without b, field 2 includes leading space so slice is "x9"/"x1"/"x5" -> 0)
    csort_cfg_init(&cfg);
    CHECK(csort_parse_keydef("2.2,2.3n", &cfg.keys[cfg.key_count++], err, sizeof(err)));
    ag_buf_init(&out);
    CHECK(run_mem_input(&cfg, "a x99\nb x12\nc x50\n", 18, &out) == 0);
    CHECK_STR_EQ(out.data, out.len, "a x99\nb x12\nc x50\n");
    ag_buf_destroy(&out);

    // -k2.2b,2.3bn (with b, skips leading space so slice is "99"/"12"/"50")
    csort_cfg_init(&cfg);
    CHECK(csort_parse_keydef("2.2b,2.3bn", &cfg.keys[cfg.key_count++], err, sizeof(err)));
    ag_buf_init(&out);
    CHECK(run_mem_input(&cfg, "a x99\nb x12\nc x50\n", 18, &out) == 0);
    CHECK_STR_EQ(out.data, out.len, "b x12\nc x50\na x99\n");
    ag_buf_destroy(&out);

    // Blank-to-non-blank field 2 preserves leading blanks unless -b
    csort_cfg_init(&cfg);
    CHECK(csort_parse_keydef("2,2", &cfg.keys[cfg.key_count++], err, sizeof(err)));
    ag_buf_init(&out);
    CHECK(run_mem_input(&cfg, "  foo  bar\nfoo bar\n\tfoo\tbar\n", 28, &out) == 0);
    CHECK_STR_EQ(out.data, out.len, "\tfoo\tbar\n  foo  bar\nfoo bar\n");
    ag_buf_destroy(&out);
}

static void test_check_merge_inplace_and_external(void) {
    csort_cfg_t cfg;
    ag_buf_t out;

    // Check mode (-C silent)
    csort_cfg_init(&cfg);
    cfg.check = true;
    cfg.check_silent = true;
    ag_buf_init(&out);
    CHECK(run_mem_input(&cfg, "a\nb\nc\n", 6, &out) == 0);
    CHECK(run_mem_input(&cfg, "a\nc\nb\n", 6, &out) == 1);
    CHECK(run_mem_input(&cfg, "a\na\n", 4, &out) == 0);
    cfg.unique = true;
    CHECK(run_mem_input(&cfg, "a\na\n", 4, &out) == 1);
    ag_buf_destroy(&out);

    // Merge mode (-m) across 3 already-sorted files
    char f1[] = "/tmp/csort_m1_XXXXXX";
    char f2[] = "/tmp/csort_m2_XXXXXX";
    char f3[] = "/tmp/csort_m3_XXXXXX";
    CHECK(write_tmp_file(f1, "1\n10\n30\n", 8));
    CHECK(write_tmp_file(f2, "2\n10\n25\n", 8));
    CHECK(write_tmp_file(f3, "5\n40\n", 5));

    csort_cfg_init(&cfg);
    cfg.merge_only = true;
    cfg.global_opts = CSORT_OPT_NUMERIC;
    char mout[] = "/tmp/csort_mout_XXXXXX";
    int mfd = mkstemp(mout);
    unlink(mout);
    const char *mpaths[3] = {f1, f2, f3};
    CHECK(csort_run(&cfg, mpaths, 3u, mfd) == 0);
    ag_buf_init(&out);
    lseek(mfd, 0, SEEK_SET);
    CHECK(ag_read_all_fd(mfd, &out));
    CHECK_STR_EQ(out.data, out.len, "1\n2\n5\n10\n10\n25\n30\n40\n");
    ag_buf_destroy(&out);
    close(mfd);

    // -m -u deduplicates across merged streams
    cfg.unique = true;
    char mout2[] = "/tmp/csort_mout2_XXXXXX";
    int mfd2 = mkstemp(mout2);
    unlink(mout2);
    CHECK(csort_run(&cfg, mpaths, 3u, mfd2) == 0);
    ag_buf_init(&out);
    lseek(mfd2, 0, SEEK_SET);
    CHECK(ag_read_all_fd(mfd2, &out));
    CHECK_STR_EQ(out.data, out.len, "1\n2\n5\n10\n25\n30\n40\n");
    ag_buf_destroy(&out);
    close(mfd2);
    unlink(f1);
    unlink(f2);
    unlink(f3);

    // In-place -o FILE (output == input!)
    char ip[] = "/tmp/csort_inplace_XXXXXX";
    CHECK(write_tmp_file(ip, "zebra\napple\nmango\n", 18));
    CHECK(chmod(ip, 0640) == 0);
    csort_cfg_init(&cfg);
    cfg.output_path = ip;
    const char *ip_paths[1] = {ip};
    CHECK(csort_run(&cfg, ip_paths, 1u, STDOUT_FILENO) == 0);
    ag_buf_init(&out);
    CHECK(ag_read_file(ip, &out));
    CHECK_STR_EQ(out.data, out.len, "apple\nmango\nzebra\n");
    struct stat st;
    CHECK(stat(ip, &st) == 0 && (st.st_mode & 0777) == 0640);
    ag_buf_destroy(&out);
    unlink(ip);

    // External sort (-S 128K -> chunk_budget 64K) on ~300 KiB dataset (~10,000 lines)
    ag_buf_t big;
    ag_buf_init(&big);
    uint64_t rng = 0x9e3779b97f4a7c15ULL;
    for (int i = 0; i < 10000; ++i) {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        uint64_t v = rng * 0x2545F4914F6CDD1DULL;
        char line[64];
        int n = snprintf(line, sizeof(line), "rec-%08u\t%06u\tpayload\n",
                         (unsigned)(v % 5000u), (unsigned)(i));
        CHECK(ag_buf_append(&big, line, (size_t)n));
    }
    char ext_in[] = "/tmp/csort_ext_in_XXXXXX";
    CHECK(write_tmp_file(ext_in, big.data, big.len));

    ag_buf_t out_mem, out_ext;
    ag_buf_init(&out_mem);
    ag_buf_init(&out_ext);

    csort_cfg_init(&cfg);
    cfg.threads = 2u;
    const char *epaths[1] = {ext_in};
    char eout1[] = "/tmp/csort_e1_XXXXXX";
    int efd1 = mkstemp(eout1);
    unlink(eout1);
    CHECK(csort_run(&cfg, epaths, 1u, efd1) == 0);
    lseek(efd1, 0, SEEK_SET);
    CHECK(ag_read_all_fd(efd1, &out_mem));
    close(efd1);

    cfg.buffer_size = 128u * 1024u; // forces ~5 spilled runs & k-way merge
    char eout2[] = "/tmp/csort_e2_XXXXXX";
    int efd2 = mkstemp(eout2);
    unlink(eout2);
    CHECK(csort_run(&cfg, epaths, 1u, efd2) == 0);
    lseek(efd2, 0, SEEK_SET);
    CHECK(ag_read_all_fd(efd2, &out_ext));
    close(efd2);

    CHECK(out_mem.len == out_ext.len && memcmp(out_mem.data, out_ext.data, out_mem.len) == 0);

    // Also test external sort with -u
    cfg.unique = true;
    ag_buf_t out_mem_u, out_ext_u;
    ag_buf_init(&out_mem_u);
    ag_buf_init(&out_ext_u);
    cfg.buffer_size = 0;
    CHECK(run_mem_input(&cfg, big.data, big.len, &out_mem_u) == 0);
    cfg.buffer_size = 128u * 1024u;
    CHECK(run_mem_input(&cfg, big.data, big.len, &out_ext_u) == 0);
    CHECK(out_mem_u.len == out_ext_u.len &&
          memcmp(out_mem_u.data, out_ext_u.data, out_mem_u.len) == 0);

    ag_buf_destroy(&out_mem);
    ag_buf_destroy(&out_ext);
    ag_buf_destroy(&out_mem_u);
    ag_buf_destroy(&out_ext_u);
    ag_buf_destroy(&big);
    unlink(ext_in);
}

static void test_parallel_radix_stress_and_rec64(void) {
    // 1. 40,000 log lines with a shared 16-byte prefix (triggers multi-round depth repacking!)
    ag_buf_t logs;
    ag_buf_init(&logs);
    uint64_t rng = 0x123456789abcdef0ULL;
    for (int i = 0; i < 40000; ++i) {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        uint64_t v = rng * 0x2545F4914F6CDD1DULL;
        char line[96];
        int n = snprintf(line, sizeof(line), "2026-04-15T12:00:%02u.%06uZ %s %d\n",
                         (unsigned)(v % 60u), (unsigned)((v >> 8) % 1000000u),
                         (v & 1u) ? "INFO" : "WARN", (int)(v % 10000u) - 5000);
        CHECK(ag_buf_append(&logs, line, (size_t)n));
    }

    csort_cfg_t cfg1, cfg4;
    csort_cfg_init(&cfg1);
    cfg1.threads = 1u;
    csort_cfg_init(&cfg4);
    cfg4.threads = 4u;

    ag_buf_t o1, o4;
    ag_buf_init(&o1);
    ag_buf_init(&o4);
    CHECK(run_mem_input(&cfg1, logs.data, logs.len, &o1) == 0);
    CHECK(run_mem_input(&cfg4, logs.data, logs.len, &o4) == 0);
    CHECK(o1.len == o4.len && memcmp(o1.data, o4.data, o1.len) == 0);

    // Verify sorted via -C
    csort_cfg_t chk;
    csort_cfg_init(&chk);
    chk.check = true;
    chk.check_silent = true;
    ag_buf_t dummy;
    ag_buf_init(&dummy);
    CHECK(run_mem_input(&chk, o4.data, o4.len, &dummy) == 0);

    // 2. Numeric column -k3,3n parallel (-j 1 vs -j 4)
    char err[128];
    CHECK(csort_parse_keydef("3,3n", &cfg1.keys[cfg1.key_count++], err, sizeof(err)));
    CHECK(csort_parse_keydef("3,3n", &cfg4.keys[cfg4.key_count++], err, sizeof(err)));
    o1.len = 0;
    o4.len = 0;
    CHECK(run_mem_input(&cfg1, logs.data, logs.len, &o1) == 0);
    CHECK(run_mem_input(&cfg4, logs.data, logs.len, &o4) == 0);
    CHECK(o1.len == o4.len && memcmp(o1.data, o4.data, o1.len) == 0);

    chk.keys[chk.key_count++] = cfg4.keys[0];
    CHECK(run_mem_input(&chk, o4.data, o4.len, &dummy) == 0);

    // 3. Version sort (-V) parallel chunked introsort + parallel merge (-j 1 vs -j 4)
    ag_buf_t vers;
    ag_buf_init(&vers);
    for (int i = 0; i < 20000; ++i) {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        uint64_t v = rng * 0x2545F4914F6CDD1DULL;
        char line[48];
        int n = snprintf(line, sizeof(line), "pkg-%u.%u.%u\n",
                         (unsigned)(v % 5u), (unsigned)((v >> 4) % 30u),
                         (unsigned)((v >> 12) % 200u));
        CHECK(ag_buf_append(&vers, line, (size_t)n));
    }
    csort_cfg_init(&cfg1);
    cfg1.global_opts = CSORT_OPT_VERSION;
    cfg1.threads = 1u;
    csort_cfg_init(&cfg4);
    cfg4.global_opts = CSORT_OPT_VERSION;
    cfg4.threads = 4u;
    o1.len = 0;
    o4.len = 0;
    CHECK(run_mem_input(&cfg1, vers.data, vers.len, &o1) == 0);
    CHECK(run_mem_input(&cfg4, vers.data, vers.len, &o4) == 0);
    CHECK(o1.len == o4.len && memcmp(o1.data, o4.data, o1.len) == 0);

    // 4. Direct test of 64-bit fallback path
    csort_plan_t plan;
    csort_cfg_init(&cfg1);
    csort_plan_init(&plan, &cfg1);
    const char *small = "delta\nalpha\ncharlie\nbravo\n";
    csort_rec64_t *r64 = nullptr;
    size_t r64_n = 0;
    CHECK(csort_index_and_sort64(&plan, small, strlen(small), &r64, &r64_n));
    CHECK(r64_n == 4u);
    CHECK(r64 != nullptr && memcmp(small + r64[0].off, "alpha", 5) == 0 &&
          memcmp(small + r64[3].off, "delta", 5) == 0);
    free(r64);

    ag_buf_destroy(&logs);
    ag_buf_destroy(&vers);
    ag_buf_destroy(&o1);
    ag_buf_destroy(&o4);
    ag_buf_destroy(&dummy);
}

static void test_fuzz_regressions(void) {
    // 1. csort_parse_size must reject leading whitespace / sign wraparound and integer overflow
    size_t sz = 0;
    CHECK(!csort_parse_size(" -5b", &sz));
    CHECK(!csort_parse_size(" +10K", &sz));
    CHECK(!csort_parse_size(" 64M", &sz));
    CHECK(!csort_parse_size("\t1K", &sz));
    CHECK(!csort_parse_size("99999999999999999999", &sz));
    CHECK(!csort_parse_size("18446744073709551615K", &sz));

    csort_key_t k;
    char err[128];
    CHECK(!csort_parse_keydef("99999999999999999999.999999999", &k, err, sizeof(err)));
    CHECK(!csort_parse_keydef("1,18446744073709551616", &k, err, sizeof(err)));

    // 2. Extreme subnormal / tiny & huge decimals must preserve strict monotonicity under -n and -h
    ag_buf_t tiny;
    ag_buf_init(&tiny);
    // 1e-309 (308 zeros), 1e-351 (350 zeros), 1e-308 (307 zeros), plus negatives
    const size_t zero_counts[] = {308u, 350u, 307u, 309u, 320u};
    for (size_t i = 0; i < sizeof(zero_counts) / sizeof(zero_counts[0]); ++i) {
        CHECK(ag_buf_append_str(&tiny, "0."));
        for (size_t z = 0; z < zero_counts[i]; ++z) CHECK(ag_buf_append_ch(&tiny, '0'));
        CHECK(ag_buf_append_str(&tiny, "1\n"));
        CHECK(ag_buf_append_str(&tiny, "-0."));
        for (size_t z = 0; z < zero_counts[i]; ++z) CHECK(ag_buf_append_ch(&tiny, '0'));
        CHECK(ag_buf_append_str(&tiny, "1\n"));
    }
    CHECK(ag_buf_append_str(&tiny, "0\n-0.0\n0.0000000000000000000999999999999999999\n0.0000000000000000001\n"));

    csort_cfg_t ncfg;
    csort_cfg_init(&ncfg);
    ncfg.global_opts = CSORT_OPT_NUMERIC;
    ncfg.threads = 1u;
    csort_plan_t nplan;
    csort_plan_init(&nplan, &ncfg);

    csort_rec32_t *recs = nullptr;
    size_t rcnt = 0;
    CHECK(csort_index_and_sort32_pool(&nplan, nullptr, tiny.data, tiny.len, &recs, &rcnt));
    CHECK(rcnt == 14u);
    for (size_t i = 1u; i < rcnt; ++i) {
        int c = csort_cmp_lines(&nplan, tiny.data + recs[i - 1u].off, recs[i - 1u].len,
                                tiny.data + recs[i].off, recs[i].len);
        CHECK(c <= 0);
    }
    free(recs);

    // Same extreme decimals with -h suffix
    ag_buf_t htiny;
    ag_buf_init(&htiny);
    for (size_t i = 0; i < sizeof(zero_counts) / sizeof(zero_counts[0]); ++i) {
        CHECK(ag_buf_append_str(&htiny, "0."));
        for (size_t z = 0; z < zero_counts[i]; ++z) CHECK(ag_buf_append_ch(&htiny, '0'));
        CHECK(ag_buf_append_str(&htiny, "1K\n"));
    }
    csort_cfg_t hcfg;
    csort_cfg_init(&hcfg);
    hcfg.global_opts = CSORT_OPT_HNUMERIC;
    hcfg.threads = 1u;
    csort_plan_t hplan;
    csort_plan_init(&hplan, &hcfg);
    recs = nullptr;
    rcnt = 0;
    CHECK(csort_index_and_sort32_pool(&hplan, nullptr, htiny.data, htiny.len, &recs, &rcnt));
    CHECK(rcnt == 5u);
    for (size_t i = 1u; i < rcnt; ++i) {
        int c = csort_cmp_lines(&hplan, htiny.data + recs[i - 1u].off, recs[i - 1u].len,
                                htiny.data + recs[i].off, recs[i].len);
        CHECK(c <= 0);
    }
    free(recs);

    // 3. Multi-key -u with >= 64 lines containing embedded NULs (previously emitted duplicates when
    //    fast LEX->next-key cascade aborted partway through a bucket and left .key partially mutated)
    ag_buf_t nul_in;
    ag_buf_init(&nul_in);
    const char line_nul[5] = {'a', '\0', ',', '1', '\n'};
    for (int i = 0; i < 32; ++i) CHECK(ag_buf_append(&nul_in, line_nul, sizeof(line_nul)));
    CHECK(ag_buf_append(&nul_in, "a,1\n", 4u));
    for (int i = 0; i < 32; ++i) CHECK(ag_buf_append(&nul_in, line_nul, sizeof(line_nul)));

    csort_cfg_t ucfg;
    csort_cfg_init(&ucfg);
    ucfg.has_sep = true;
    ucfg.sep = ',';
    ucfg.unique = true;
    CHECK(csort_parse_keydef("1,1", &ucfg.keys[ucfg.key_count++], err, sizeof(err)));
    CHECK(csort_parse_keydef("2,2", &ucfg.keys[ucfg.key_count++], err, sizeof(err)));

    ag_buf_t uout;
    ag_buf_init(&uout);
    CHECK(run_mem_input(&ucfg, nul_in.data, nul_in.len, &uout) == 0);
    const char expected_u[9] = {'a', ',', '1', '\n', 'a', '\0', ',', '1', '\n'};
    CHECK(uout.len == sizeof(expected_u) && memcmp(uout.data, expected_u, sizeof(expected_u)) == 0);

    ag_buf_destroy(&tiny);
    ag_buf_destroy(&htiny);
    ag_buf_destroy(&nul_in);
    ag_buf_destroy(&uout);
}

int main(void) {
    test_parse_keydef_and_size();
    test_simd_count_delim();
    test_comparators();
    test_basic_modes_and_flags();
    test_keys_and_stability();
    test_check_merge_inplace_and_external();
    test_parallel_radix_stress_and_rec64();
    test_fuzz_regressions();

    printf("csort_tests: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
