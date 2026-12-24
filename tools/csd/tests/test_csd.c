#include "csd.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <sys/stat.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;

#define EXPECT(cond, msg)                                                                          \
    do {                                                                                           \
        if (cond) {                                                                                \
            g_pass++;                                                                              \
        } else {                                                                                   \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg);                        \
            g_fail++;                                                                              \
        }                                                                                          \
    } while (0)

#define EXPECT_STREQ(actual, expected, msg)                                                        \
    do {                                                                                           \
        const char *_a = (actual) != nullptr ? (actual) : "";                                      \
        const char *_e = (expected) != nullptr ? (expected) : "";                                  \
        if (strcmp(_a, _e) == 0) {                                                                 \
            g_pass++;                                                                              \
        } else {                                                                                   \
            fprintf(stderr, "FAIL [%s:%d]: %s\n  got:  \"%s\"\n  want: \"%s\"\n", __FILE__,        \
                    __LINE__, msg, _a, _e);                                                        \
            g_fail++;                                                                              \
        }                                                                                          \
    } while (0)

static bool run_replace(const char *find, const char *repl, csd_compile_opts_t opts,
                        const char *input, ag_buf_t *out, size_t *count, csd_mode_t *mode_out) {
    csd_engine_t eng;
    char err[256] = {};
    if (!csd_engine_compile(&eng, find, strlen(find), repl, strlen(repl), opts, err, sizeof(err))) {
        fprintf(stderr, "compile error: %s\n", err);
        return false;
    }
    if (mode_out != nullptr) {
        *mode_out = eng.mode;
    }
    csd_worker_ctx_t wctx;
    csd_worker_ctx_init(&wctx, &eng);
    bool ok = csd_engine_replace(&eng, &wctx, input, strlen(input), out, count);
    if (ok && *count == 0) {
        out->len = 0;
        ok = ag_buf_append(out, input, strlen(input));
        if (ok && out->data == nullptr) {
            ok = ag_buf_reserve(out, 1);
            if (ok) out->data[0] = '\0';
        }
    }
    csd_worker_ctx_destroy(&wctx);
    csd_engine_destroy(&eng);
    return ok;
}

static void test_simd_literal_and_autodetect(void) {
    ag_buf_t out;
    ag_buf_init(&out);
    size_t count = 0;
    csd_mode_t mode = CSD_MODE_POSIX;

    // Pure literal auto-detected WITHOUT -F -> must pick CSD_MODE_LITERAL_CS
    csd_compile_opts_t opts = {};
    EXPECT(run_replace("hello", "world", opts, "say hello to hello!", &out, &count, &mode),
           "auto literal replace");
    EXPECT(mode == CSD_MODE_LITERAL_CS, "auto-detected SIMD literal mode");
    EXPECT(count == 2, "auto literal count == 2");
    EXPECT_STREQ(out.data, "say world to world!", "auto literal output");

    // Zero-copy no-match check
    csd_engine_t eng;
    char err[128] = {};
    EXPECT(csd_engine_compile(&eng, "zzz", 3, "aaa", 3, opts, err, sizeof(err)), "compile nomatch");
    ag_buf_t untouched;
    ag_buf_init(&untouched);
    size_t n = 99;
    EXPECT(csd_engine_replace(&eng, nullptr, "no match here at all", 20, &untouched, &n),
           "nomatch replace");
    EXPECT(n == 0, "nomatch count == 0");
    EXPECT(untouched.data == nullptr && untouched.len == 0, "zero-copy nomatch untouched buf");
    csd_engine_destroy(&eng);

    // Large buffer crossing many 16-byte SIMD lanes
    ag_buf_t big;
    ag_buf_init(&big);
    for (int i = 0; i < 400; ++i) {
        (void)ag_buf_append_str(&big, "0123456789abcdef_NEEDLE_ghijklmnop\n");
    }
    EXPECT(run_replace("NEEDLE", "REPL", opts, big.data, &out, &count, &mode), "large SIMD replace");
    EXPECT(mode == CSD_MODE_LITERAL_CS, "large SIMD mode");
    EXPECT(count == 400, "large SIMD 400 matches");
    EXPECT(ag_simd_find_lit(out.data, out.len, "NEEDLE", 6) == nullptr, "no NEEDLE left");
    EXPECT(ag_simd_find_lit(out.data, out.len, "_REPL_", 6) != nullptr, "_REPL_ present");
    ag_buf_destroy(&big);

    // Fixed-strings (-F) treats regex metachars and $1 / \n literally
    opts.fixed_strings = true;
    EXPECT(run_replace("a+b.(c)", "$1\\n$$", opts, "x a+b.(c) y", &out, &count, &mode),
           "fixed strings literal metachars");
    EXPECT(mode == CSD_MODE_LITERAL_CS, "-F uses SIMD literal mode");
    EXPECT(count == 1, "-F count == 1");
    EXPECT_STREQ(out.data, "x $1\\n$$ y", "-F preserves $1 \\n $$ literally");

    // Fixed-strings + case-insensitive (-F -f i)
    opts.flags = CSD_FLAG_ICASE;
    EXPECT(run_replace("FooBar", "baz", opts, "FOOBAR and foobar and FoObAr!", &out, &count, &mode),
           "-F -f i replace");
    EXPECT(mode == CSD_MODE_LITERAL_CI, "-F -f i uses SIMD CI literal mode");
    EXPECT(count == 3, "-F -f i count == 3");
    EXPECT_STREQ(out.data, "baz and baz and baz!", "-F -f i output");

    // Fixed-strings + whole-word (-F -f w)
    opts.flags = CSD_FLAG_WORD;
    EXPECT(run_replace("cat", "dog", opts, "cat scatter _cat cat! concat", &out, &count, &mode),
           "-F -f w replace");
    EXPECT(mode == CSD_MODE_LITERAL_WORD, "-F -f w uses word literal mode");
    EXPECT(count == 2, "-F -f w count == 2");
    EXPECT_STREQ(out.data, "dog scatter _cat dog! concat", "-F -f w output");

    ag_buf_destroy(&out);
}

static void test_regex_captures_and_escapes(void) {
    ag_buf_t out;
    ag_buf_init(&out);
    size_t count = 0;
    csd_mode_t mode = CSD_MODE_LITERAL_CS;
    csd_compile_opts_t opts = {};

    // Numbered captures $1, $2, ${1}, $0, $&, $$
    EXPECT(run_replace("([a-z]+)=([0-9]+)", "${2}:$1 ($0/$&/$$)", opts, "age=42 score=99", &out,
                       &count, &mode),
           "capture group replacement");
    EXPECT(count == 2, "capture count == 2");
    EXPECT_STREQ(out.data, "42:age (age=42/age=42/$) 99:score (score=99/score=99/$)",
                 "capture group output");

    // Escapes \n and \t in non-fixed mode
    EXPECT(run_replace(",[[:space:]]*", "\\n\\t", opts, "a, b,c", &out, &count, &mode),
           "escape \\n \\t replacement");
    EXPECT(count == 2, "escape count == 2");
    EXPECT_STREQ(out.data, "a\n\tb\n\tc", "escape \\n \\t output");

    // Optional unmatched group should expand to empty string
    EXPECT(run_replace("(pre-)?([0-9]+)", "[$1|$2]", opts, "123 pre-456", &out, &count, &mode),
           "optional capture group");
    EXPECT(count == 2, "optional group count");
    EXPECT_STREQ(out.data, "[|123] [pre-|456]", "optional group output");

    // $1 followed by digit when only 1 group exists -> group 1 + literal '0'
    EXPECT(run_replace("([a-z]+)", "$10", opts, "hi", &out, &count, &mode),
           "$1 followed by digit");
    EXPECT_STREQ(out.data, "hi0", "$10 with 1 group -> hi0");

#if defined(AGENTIC_HAVE_PCRE2) && AGENTIC_HAVE_PCRE2
    // Named capture groups ${name} and $name (PCRE2)
    EXPECT(run_replace("(?<user>[a-z]+)@(?<host>[a-z.]+)", "${host}/${user} ($user)", opts,
                       "alice@example.com", &out, &count, &mode),
           "named capture groups");
    EXPECT(mode == CSD_MODE_PCRE2, "named captures use PCRE2");
    EXPECT(count == 1, "named capture count == 1");
    EXPECT_STREQ(out.data, "example.com/alice (alice)", "named capture output");
#endif

    ag_buf_destroy(&out);
}

static void test_regex_flags_and_max_replacements(void) {
    ag_buf_t out;
    ag_buf_init(&out);
    size_t count = 0;

    // Flag parsing
    uint32_t fl = 0;
    char bad = '\0';
    EXPECT(csd_parse_flags("imsw", &fl, &bad), "parse imsw");
    EXPECT(fl == (CSD_FLAG_ICASE | CSD_FLAG_MULTILINE | CSD_FLAG_DOTALL | CSD_FLAG_WORD),
           "imsw bitmask");
    EXPECT(csd_parse_flags("c", &fl, &bad), "parse c clears icase");
    EXPECT((fl & CSD_FLAG_ICASE) == 0, "c cleared ICASE");
    EXPECT(!csd_parse_flags("z", &fl, &bad) && bad == 'z', "invalid flag rejected");

    // Case-insensitive (-f i)
    csd_compile_opts_t opts = {.flags = CSD_FLAG_ICASE};
    EXPECT(run_replace("foo[0-9]+", "X", opts, "FOO1 foo2 FoO3", &out, &count, nullptr),
           "regex -f i");
    EXPECT(count == 3, "regex -f i count == 3");
    EXPECT_STREQ(out.data, "X X X", "regex -f i output");

    // Multiline (-f m) with zero-length anchors ^ and $
    opts = (csd_compile_opts_t){.flags = CSD_FLAG_MULTILINE};
    EXPECT(run_replace("^", "> ", opts, "line1\nline2\nline3", &out, &count, nullptr),
           "multiline ^ prefix");
    EXPECT(count == 3, "multiline ^ count == 3");
    EXPECT_STREQ(out.data, "> line1\n> line2\n> line3", "multiline ^ output");

    EXPECT(run_replace("$", ";", opts, "a\nb\nc", &out, &count, nullptr), "multiline $ suffix");
    EXPECT(count == 3, "multiline $ count == 3");
    EXPECT_STREQ(out.data, "a;\nb;\nc;", "multiline $ output");

    // Dotall (-f s)
    opts = (csd_compile_opts_t){.flags = CSD_FLAG_DOTALL};
    EXPECT(run_replace("START.*END", "DONE", opts, "START\nmid\nEND", &out, &count, nullptr),
           "dotall -f s");
    EXPECT(count == 1, "dotall count == 1");
    EXPECT_STREQ(out.data, "DONE", "dotall output");

    // Whole-word (-f w) regex
    opts = (csd_compile_opts_t){.flags = CSD_FLAG_WORD};
    EXPECT(run_replace("var[0-9]?", "X", opts, "var var1 myvar var_2", &out, &count, nullptr),
           "whole-word regex -f w");
    EXPECT(count == 2, "whole-word regex count == 2");
    EXPECT_STREQ(out.data, "X X myvar var_2", "whole-word regex output");

    // Max replacements (-n N) for literal AND regex
    opts = (csd_compile_opts_t){.max_replacements = 2};
    EXPECT(run_replace("a", "b", opts, "aaaaa", &out, &count, nullptr), "literal -n 2");
    EXPECT(count == 2, "literal -n 2 count");
    EXPECT_STREQ(out.data, "bbaaa", "literal -n 2 output");

    EXPECT(run_replace("[a-z]", "Z", opts, "abcde", &out, &count, nullptr), "regex -n 2");
    EXPECT(count == 2, "regex -n 2 count");
    EXPECT_STREQ(out.data, "ZZcde", "regex -n 2 output");

    ag_buf_destroy(&out);
}

static void test_unified_diff(void) {
    const char *old_txt =
        "line 1\n"
        "line 2\n"
        "line 3\n"
        "line 4\n"
        "old 5\n"
        "line 6\n"
        "line 7\n"
        "line 8\n"
        "line 9\n"
        "line 10\n"
        "line 11\n"
        "line 12\n"
        "line 13\n"
        "old 14\n"
        "line 15\n";

    const char *new_txt =
        "line 1\n"
        "line 2\n"
        "line 3\n"
        "line 4\n"
        "new 5a\n"
        "new 5b\n"
        "line 6\n"
        "line 7\n"
        "line 8\n"
        "line 9\n"
        "line 10\n"
        "line 11\n"
        "line 12\n"
        "line 13\n"
        "new 14\n"
        "line 15\n";

    ag_buf_t diff;
    ag_buf_init(&diff);
    EXPECT(csd_unified_diff("demo.txt", old_txt, strlen(old_txt), new_txt, strlen(new_txt), 3,
                            false, &diff),
           "unified diff succeeds");
    EXPECT(strstr(diff.data, "--- a/demo.txt\n+++ b/demo.txt\n") != nullptr, "diff header");
    EXPECT(strstr(diff.data, "@@ -2,7 +2,8 @@\n") != nullptr, "hunk 1 range with 3 context lines");
    EXPECT(strstr(diff.data, "-old 5\n+new 5a\n+new 5b\n") != nullptr, "hunk 1 edit lines");
    EXPECT(strstr(diff.data, "@@ -11,5 +12,5 @@\n") != nullptr, "hunk 2 range");
    EXPECT(strstr(diff.data, "-old 14\n+new 14\n") != nullptr, "hunk 2 edit lines");

    // Color output includes ANSI codes
    diff.len = 0;
    EXPECT(csd_unified_diff("c.txt", "a\n", 2, "b\n", 2, 3, true, &diff), "colored diff");
    EXPECT(strstr(diff.data, "\x1b[31m-a\x1b[0m\n") != nullptr, "red deletion");
    EXPECT(strstr(diff.data, "\x1b[32m+b\x1b[0m\n") != nullptr, "green addition");

    // Identical files produce empty diff
    diff.len = 0;
    EXPECT(csd_unified_diff("same.txt", "abc\n", 4, "abc\n", 4, 3, false, &diff), "identical diff");
    EXPECT(diff.len == 0, "identical diff is empty");

    // No trailing newline marker
    diff.len = 0;
    EXPECT(csd_unified_diff("nonl.txt", "foo", 3, "bar", 3, 3, false, &diff), "nonl diff");
    EXPECT(strstr(diff.data, "\\ No newline at end of file\n") != nullptr, "no-newline marker");

    ag_buf_destroy(&diff);
}

static void test_atomic_write_permissions_and_binary_skip(void) {
    char dir_tmpl[] = "/tmp/csd_test_XXXXXX";
    char *tmpdir = mkdtemp(dir_tmpl);
    EXPECT(tmpdir != nullptr, "mkdtemp");
    if (tmpdir == nullptr) {
        return;
    }

    char path[512];
    (void)snprintf(path, sizeof(path), "%s/script.sh", tmpdir);

    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0755);
    EXPECT(fd >= 0, "create test file");
    const char *orig = "#!/bin/sh\necho foo\n";
    EXPECT(ag_write_all_fd(fd, orig, strlen(orig)), "write orig");
    EXPECT(fchmod(fd, 0755) == 0, "chmod 0755");
    close(fd);

    struct stat st_before;
    EXPECT(stat(path, &st_before) == 0, "stat before");

    csd_engine_t eng;
    char err[256] = {};
    ag_buf_t in_buf;
    ag_buf_t out_buf;
    ag_buf_init(&in_buf);
    ag_buf_init(&out_buf);

    // 0 replacements -> must NOT rewrite file (inode preserved!)
    EXPECT(csd_engine_compile(&eng, "NONEXISTENT", 11, "bar", 3, (csd_compile_opts_t){}, err,
                              sizeof(err)),
           "compile nomatch file");
    size_t count = 99;
    bool skipped = false;
    EXPECT(csd_process_file_in_place(&eng, nullptr, path, true, &in_buf, &out_buf, &count, &skipped,
                                     err, sizeof(err)),
           "in-place 0 match");
    EXPECT(count == 0 && !skipped, "0 matches not skipped");
    struct stat st_nomatch;
    EXPECT(stat(path, &st_nomatch) == 0, "stat after nomatch");
    EXPECT(st_nomatch.st_ino == st_before.st_ino, "0-match preserves inode (no write)");
    csd_engine_destroy(&eng);

    // Actual replacement -> atomic write preserving 0755 permissions!
    EXPECT(csd_engine_compile(&eng, "foo", 3, "bar", 3, (csd_compile_opts_t){}, err, sizeof(err)),
           "compile foo->bar");
    EXPECT(csd_process_file_in_place(&eng, nullptr, path, true, &in_buf, &out_buf, &count, &skipped,
                                     err, sizeof(err)),
           "in-place foo->bar");
    EXPECT(count == 1 && !skipped, "1 replacement made");

    struct stat st_after;
    EXPECT(stat(path, &st_after) == 0, "stat after replace");
    EXPECT((st_after.st_mode & 07777) == (st_before.st_mode & 07777),
           "atomic write preserves 0755 permissions");

    ag_buf_t verify;
    ag_buf_init(&verify);
    EXPECT(ag_read_file(path, &verify), "read modified file");
    EXPECT_STREQ(verify.data, "#!/bin/sh\necho bar\n", "modified content matches");
    ag_buf_destroy(&verify);

    // Binary file skipping (contains NUL byte in first 8 KiB)
    char bin_path[512];
    (void)snprintf(bin_path, sizeof(bin_path), "%s/data.bin", tmpdir);
    int bfd = open(bin_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    EXPECT(bfd >= 0, "create binary file");
    const char bin_data[] = {'f', 'o', 'o', '\0', 'b', 'a', 'r', 'f', 'o', 'o'};
    EXPECT(ag_write_all_fd(bfd, bin_data, sizeof(bin_data)), "write binary data");
    close(bfd);

    EXPECT(csd_is_binary(bin_data, sizeof(bin_data)), "csd_is_binary detects NUL");
    EXPECT(!csd_is_binary("plain text\n", 11), "csd_is_binary false for text");

    EXPECT(csd_process_file_in_place(&eng, nullptr, bin_path, true, &in_buf, &out_buf, &count,
                                     &skipped, err, sizeof(err)),
           "in-place skips binary cleanly");
    EXPECT(skipped && count == 0, "binary file skipped with 0 replacements");

    ag_buf_t bin_check;
    ag_buf_init(&bin_check);
    EXPECT(ag_read_file(bin_path, &bin_check), "read binary back");
    EXPECT(bin_check.len == sizeof(bin_data) && memcmp(bin_check.data, bin_data, sizeof(bin_data)) == 0,
           "binary file untouched");
    ag_buf_destroy(&bin_check);

    csd_engine_destroy(&eng);
    ag_buf_destroy(&in_buf);
    ag_buf_destroy(&out_buf);

    unlink(path);
    unlink(bin_path);
    rmdir(tmpdir);
}

static void test_pipe_stream_roundtrip(void) {
    int fds[2];
    EXPECT(pipe(fds) == 0, "create pipe");
    const char *payload = "alpha=1\nbeta=2\ngamma=3\n";
    EXPECT(ag_write_all_fd(fds[1], payload, strlen(payload)), "write pipe");
    close(fds[1]);

    ag_buf_t in_buf;
    ag_buf_t out_buf;
    ag_buf_init(&in_buf);
    ag_buf_init(&out_buf);
    EXPECT(ag_read_all_fd(fds[0], &in_buf), "read stream from fd");
    close(fds[0]);

    csd_engine_t eng;
    char err[256] = {};
    EXPECT(csd_engine_compile(&eng, "([a-z]+)=([0-9]+)", 17, "$1:$2", 5, (csd_compile_opts_t){},
                              err, sizeof(err)),
           "compile stream regex");
    size_t count = 0;
    EXPECT(csd_engine_replace(&eng, nullptr, in_buf.data, in_buf.len, &out_buf, &count),
           "stream replace");
    EXPECT(count == 3, "stream count == 3");
    EXPECT_STREQ(out_buf.data, "alpha:1\nbeta:2\ngamma:3\n", "stream output matches");

    csd_engine_destroy(&eng);
    ag_buf_destroy(&in_buf);
    ag_buf_destroy(&out_buf);
}

typedef struct {
    const csd_engine_t *eng;
    int id;
    bool ok;
} mt_arg_t;

static void *mt_worker(void *p) {
    mt_arg_t *a = (mt_arg_t *)p;
    csd_worker_ctx_t wctx;
    csd_worker_ctx_init(&wctx, a->eng);
    ag_buf_t out;
    ag_buf_init(&out);
    bool all_ok = true;
    const char *src = "key_1=100 key_2=200 key_3=300";
    const char *expected = "100:key_1 200:key_2 300:key_3";

    for (int i = 0; i < 100; ++i) {
        size_t cnt = 0;
        if (!csd_engine_replace(a->eng, &wctx, src, strlen(src), &out, &cnt) || cnt != 3 ||
            strcmp(out.data, expected) != 0) {
            all_ok = false;
            break;
        }
    }

    ag_buf_destroy(&out);
    csd_worker_ctx_destroy(&wctx);
    a->ok = all_ok;
    return nullptr;
}

static void test_multithreaded_shared_engine(void) {
    csd_engine_t eng;
    char err[256] = {};
    EXPECT(csd_engine_compile(&eng, "([a-z_0-9]+)=([0-9]+)", 21, "$2:$1", 5,
                              (csd_compile_opts_t){}, err, sizeof(err)),
           "compile shared regex engine");

    constexpr int NTHREADS = 8;
    pthread_t tids[NTHREADS];
    mt_arg_t args[NTHREADS];
    for (int i = 0; i < NTHREADS; ++i) {
        args[i] = (mt_arg_t){.eng = &eng, .id = i, .ok = false};
        EXPECT(pthread_create(&tids[i], nullptr, mt_worker, &args[i]) == 0, "spawn mt worker");
    }
    for (int i = 0; i < NTHREADS; ++i) {
        (void)pthread_join(tids[i], nullptr);
        EXPECT(args[i].ok, "mt worker succeeded with exact output");
    }
    csd_engine_destroy(&eng);
}

int main(void) {
    test_simd_literal_and_autodetect();
    test_regex_captures_and_escapes();
    test_regex_flags_and_max_replacements();
    test_unified_diff();
    test_atomic_write_permissions_and_binary_skip();
    test_pipe_stream_roundtrip();
    test_multithreaded_shared_engine();

    printf("csd_tests: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
