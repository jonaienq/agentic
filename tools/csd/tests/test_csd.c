#include "csd.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <sys/stat.h>
#include <sys/wait.h>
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

static void test_regex_prefilter_analysis_and_correctness(void) {
    csd_engine_t eng;
    char err[256] = {};
    ag_buf_t out;
    ag_buf_init(&out);
    size_t count = 0;

    // 1. Prefix prefilter: status=([0-9]+)
    EXPECT(csd_engine_compile(&eng, "status=([0-9]+)", 15, "code=$1", 7, (csd_compile_opts_t){},
                              err, sizeof(err)),
           "compile prefix prefilter regex");
    EXPECT(eng.prefilter != nullptr && strcmp(eng.prefilter, "status=") == 0,
           "extracted prefix prefilter 'status='");
    EXPECT(eng.prefilter_is_prefix, "status= is prefix prefilter");
    EXPECT(eng.can_stream_lines && eng.can_parallel_chunks, "status= stream & parallel safe");
    const char *s1 = "foo status=abc status=200 bar\nstatus=404\nno match\n";
    EXPECT(csd_engine_replace(&eng, nullptr, s1, strlen(s1), &out, &count), "replace status=");
    EXPECT(count == 2, "status= count == 2");
    EXPECT_STREQ(out.data, "foo status=abc code=200 bar\ncode=404\nno match\n", "status= output");
    csd_engine_destroy(&eng);

    // 2. Interior prefilter: [a-z]+_KEY_[0-9]+
    EXPECT(csd_engine_compile(&eng, "([a-z]+)_KEY_([0-9]+)", 21, "$2:$1", 5, (csd_compile_opts_t){},
                              err, sizeof(err)),
           "compile interior prefilter regex");
    EXPECT(eng.prefilter != nullptr && strcmp(eng.prefilter, "_KEY_") == 0,
           "extracted interior prefilter '_KEY_'");
    EXPECT(!eng.prefilter_is_prefix, "_KEY_ is interior prefilter");
    const char *s2 = "skip line\nabc_KEY_42 and xyz_KEY_99\n_KEY_bad\n";
    EXPECT(csd_engine_replace(&eng, nullptr, s2, strlen(s2), &out, &count), "replace _KEY_");
    EXPECT(count == 2, "_KEY_ count == 2");
    EXPECT_STREQ(out.data, "skip line\n42:abc and 99:xyz\n_KEY_bad\n", "_KEY_ output");
    csd_engine_destroy(&eng);

    // 3. Optional prefix atom: a?bc -> prefilter must be "bc", NOT "abc"
    EXPECT(csd_engine_compile(&eng, "a?bc", 4, "X", 1, (csd_compile_opts_t){}, err, sizeof(err)),
           "compile a?bc");
    EXPECT(eng.prefilter != nullptr && strcmp(eng.prefilter, "bc") == 0,
           "a?bc prefilter is 'bc'");
    EXPECT(csd_engine_replace(&eng, nullptr, "bc abc aabc", 11, &out, &count), "replace a?bc");
    EXPECT(count == 3, "a?bc count == 3");
    EXPECT_STREQ(out.data, "X X aX", "a?bc output");
    csd_engine_destroy(&eng);

    // 4. Alternation: foo|bar -> must NOT extract bogus prefilter
    EXPECT(csd_engine_compile(&eng, "foo|bar", 7, "Z", 1, (csd_compile_opts_t){}, err, sizeof(err)),
           "compile foo|bar");
    EXPECT(eng.prefilter == nullptr, "top-level alternation has no prefilter");
    EXPECT(csd_engine_replace(&eng, nullptr, "foo baz bar", 11, &out, &count), "replace foo|bar");
    EXPECT(count == 2, "foo|bar count == 2");
    EXPECT_STREQ(out.data, "Z baz Z", "foo|bar output");
    csd_engine_destroy(&eng);

    // 5. Case-insensitive prefilter (-f i)
    EXPECT(csd_engine_compile(&eng, "ERROR:([0-9]+)", 14, "ERR[$1]", 7,
                              (csd_compile_opts_t){.flags = CSD_FLAG_ICASE}, err, sizeof(err)),
           "compile icase prefilter");
    EXPECT(eng.prefilter != nullptr && eng.prefilter_ci && strcmp(eng.prefilter_lower, "error:") == 0,
           "icase prefilter 'error:'");
    EXPECT(csd_engine_replace(&eng, nullptr, "error:1 Error:2 ERROR:3", 23, &out, &count),
           "replace icase prefilter");
    EXPECT(count == 3, "icase prefilter count == 3");
    EXPECT_STREQ(out.data, "ERR[1] ERR[2] ERR[3]", "icase prefilter output");
    csd_engine_destroy(&eng);

    ag_buf_destroy(&out);
}

static bool run_stream_pipe(const csd_engine_t *eng, const char *data, size_t len, ag_buf_t *out,
                            size_t *count_out) {
    int in_p[2], out_p[2];
    if (pipe(in_p) != 0 || pipe(out_p) != 0) {
        return false;
    }
    pid_t writer = fork();
    if (writer == 0) {
        close(in_p[0]);
        close(out_p[0]);
        close(out_p[1]);
        (void)ag_write_all_fd(in_p[1], data, len);
        close(in_p[1]);
        _exit(0);
    }
    close(in_p[1]);

    pid_t worker = fork();
    if (worker == 0) {
        close(out_p[0]);
        size_t cnt = 0;
        char err[128] = {};
        bool ok = csd_engine_stream_fd(eng, in_p[0], out_p[1], &cnt, err, sizeof(err));
        close(in_p[0]);
        close(out_p[1]);
        _exit(ok ? 0 : 1);
    }
    close(in_p[0]);
    close(out_p[1]);

    out->len = 0;
    bool rok = ag_read_all_fd(out_p[0], out);
    close(out_p[0]);

    int st1 = 0, st2 = 0;
    (void)waitpid(writer, &st1, 0);
    (void)waitpid(worker, &st2, 0);
    if (count_out != nullptr) *count_out = 0;
    return rok && WIFEXITED(st2) && WEXITSTATUS(st2) == 0;
}

static void test_streaming_chunk_boundaries(void) {
    // Construct a > 600 KiB buffer with matches straddling 256 KiB boundaries!
    ag_buf_t big;
    ag_buf_init(&big);
    for (int i = 0; i < 20000; ++i) {
        char line[64];
        int n = snprintf(line, sizeof(line), "row=%05d status=%d word=cat scatter\n", i, 200 + (i % 5));
        (void)ag_buf_append(&big, line, (size_t)n);
    }

    struct {
        const char *name;
        const char *find;
        const char *repl;
        csd_compile_opts_t opts;
    } cases[] = {
        {"stream_lit_cs", "status=202", "ST=OK", {.fixed_strings = true}},
        {"stream_lit_ci", "STATUS=203", "ST=CI", {.fixed_strings = true, .flags = CSD_FLAG_ICASE}},
        {"stream_lit_word", "cat", "dog", {.fixed_strings = true, .flags = CSD_FLAG_WORD}},
        {"stream_lit_limit", "status=200", "HIT", {.fixed_strings = true, .max_replacements = 5}},
        {"stream_regex_pref", "status=([0-9]+)", "code=$1", {}},
        {"stream_regex_limit", "status=([0-9]+)", "code=$1", {.max_replacements = 7}},
    };

    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        csd_engine_t eng;
        char err[256] = {};
        EXPECT(csd_engine_compile(&eng, cases[i].find, strlen(cases[i].find), cases[i].repl,
                                  strlen(cases[i].repl), cases[i].opts, err, sizeof(err)),
               cases[i].name);

        ag_buf_t expected;
        ag_buf_init(&expected);
        size_t exp_cnt = 0;
        EXPECT(csd_engine_replace(&eng, nullptr, big.data, big.len, &expected, &exp_cnt),
               "serial reference");

        ag_buf_t streamed;
        ag_buf_init(&streamed);
        EXPECT(run_stream_pipe(&eng, big.data, big.len, &streamed, nullptr), "stream pipe");
        EXPECT(streamed.len == expected.len && memcmp(streamed.data, expected.data, expected.len) == 0,
               "streamed output matches serial byte-for-byte");

        ag_buf_destroy(&expected);
        ag_buf_destroy(&streamed);
        csd_engine_destroy(&eng);
    }
    ag_buf_destroy(&big);
}

static void test_parallel_large_file(void) {
    char dir_tmpl[] = "/tmp/csd_par_XXXXXX";
    char *tmpdir = mkdtemp(dir_tmpl);
    EXPECT(tmpdir != nullptr, "mkdtemp parallel");
    if (tmpdir == nullptr) return;

    char path[512];
    (void)snprintf(path, sizeof(path), "%s/big.log", tmpdir);

    // Build a ~5 MiB file (> 4 MiB threshold) to exercise multi-threaded parallel chunking
    ag_buf_t big;
    ag_buf_init(&big);
    for (int i = 0; i < 160000; ++i) {
        char line[64];
        int n = snprintf(line, sizeof(line), "idx=%06d foo status=%d bar\n", i, 100 + (i % 900));
        (void)ag_buf_append(&big, line, (size_t)n);
    }
    EXPECT(big.len > 4u * 1024u * 1024u, "big file > 4 MiB");

    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0640);
    EXPECT(fd >= 0 && ag_write_all_fd(fd, big.data, big.len), "write 5 MiB file");
    if (fd >= 0) close(fd);

    // 1. Parallel regex replacement to stdout pipe/file vs serial
    csd_engine_t eng;
    char err[256] = {};
    EXPECT(csd_engine_compile(&eng, "status=([0-9]+)", 15, "code=$1", 7, (csd_compile_opts_t){},
                              err, sizeof(err)),
           "compile parallel regex");

    ag_buf_t exp;
    ag_buf_init(&exp);
    size_t exp_cnt = 0;
    EXPECT(csd_engine_replace(&eng, nullptr, big.data, big.len, &exp, &exp_cnt), "serial ref");

    char out_path[512];
    (void)snprintf(out_path, sizeof(out_path), "%s/out.log", tmpdir);
    int ofd = open(out_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    size_t par_cnt = 0;
    bool skipped = false;
    EXPECT(ofd >= 0 && csd_process_file_fast(&eng, path, CSD_FAST_STDOUT, false, ofd, 4, &par_cnt,
                                             &skipped, err, sizeof(err)),
           "parallel stdout fast");
    if (ofd >= 0) close(ofd);
    EXPECT(par_cnt == exp_cnt, "parallel count == serial count");

    ag_buf_t got;
    ag_buf_init(&got);
    EXPECT(ag_read_file(out_path, &got), "read parallel stdout");
    EXPECT(got.len == exp.len && memcmp(got.data, exp.data, exp.len) == 0,
           "parallel stdout matches serial byte-for-byte");

    // 2. Parallel in-place replacement preserves mode 0640 and exact content
    EXPECT(csd_process_file_fast(&eng, path, CSD_FAST_IN_PLACE, true, -1, 4, &par_cnt, &skipped,
                                 err, sizeof(err)),
           "parallel in-place");
    EXPECT(par_cnt == exp_cnt, "parallel in-place count");
    struct stat st;
    EXPECT(stat(path, &st) == 0 && (st.st_mode & 0777) == 0640, "parallel in-place preserves perms");

    got.len = 0;
    EXPECT(ag_read_file(path, &got), "read modified 5 MiB file");
    EXPECT(got.len == exp.len && memcmp(got.data, exp.data, exp.len) == 0,
           "parallel in-place matches serial byte-for-byte");

    ag_buf_destroy(&got);
    ag_buf_destroy(&exp);
    ag_buf_destroy(&big);
    csd_engine_destroy(&eng);
    unlink(out_path);
    unlink(path);
    rmdir(tmpdir);
}

static void test_fuzz_regressions(void) {
    // 1. Exact non-NUL-terminated heap buffers (regression for 1-byte OOB read in replace_posix)
    {
        csd_engine_t eng;
        char err[256] = {};
        csd_compile_opts_t opts = {.flags = CSD_FLAG_ICASE};
        EXPECT(csd_engine_compile(&eng, "[a-z]+", 6, "X", 1, opts, err, sizeof(err)),
               "reg_non_nul compile");
        char *exact = (char *)malloc(4);
        EXPECT(exact != nullptr, "reg_non_nul alloc");
        if (exact != nullptr) {
            memcpy(exact, "ab12", 4);
            ag_buf_t out;
            ag_buf_init(&out);
            size_t cnt = 0;
            EXPECT(csd_engine_replace(&eng, nullptr, exact, 4, &out, &cnt), "reg_non_nul replace");
            EXPECT(cnt == 1 && out.len == 3 && memcmp(out.data, "X12", 3) == 0,
                   "reg_non_nul output");
            ag_buf_destroy(&out);
            free(exact);
        }
        csd_engine_destroy(&eng);
    }

    // 2. csd_unified_diff unsigned overflow / infinite loop when context_lines == SIZE_MAX
    {
        const char old_b[] = "old\0nul\n";
        const char new_b[] = "new\0nul";
        ag_buf_t diff;
        ag_buf_init(&diff);
        EXPECT(csd_unified_diff("fuzz.txt", old_b, sizeof(old_b) - 1, new_b, sizeof(new_b) - 1,
                                SIZE_MAX, false, &diff),
               "reg_diff_size_max_ctx");
        EXPECT(diff.len > 0, "reg_diff_size_max_ctx non-empty");
        diff.len = 0;
        EXPECT(csd_unified_diff("fuzz.txt", old_b, sizeof(old_b) - 1, new_b, sizeof(new_b) - 1,
                                SIZE_MAX / 2, true, &diff),
               "reg_diff_half_size_max_ctx");
        EXPECT(diff.len > 0, "reg_diff_half_size_max_ctx non-empty");
        ag_buf_destroy(&diff);
    }

    // 3. UTF-8 multi-byte optional quantifier prefilter soundness (e.g. `\xd9\x9a?` and `é?`)
    {
        csd_engine_t eng;
        char err[256] = {};
        const char pat1[] = "\xd9\x9a?";
        EXPECT(csd_engine_compile(&eng, pat1, sizeof(pat1) - 1, "X", 1, (csd_compile_opts_t){},
                                  err, sizeof(err)),
               "reg_utf8_quant compile");
        EXPECT(eng.prefilter == nullptr, "reg_utf8_quant must not extract bogus lead-byte prefilter");
        ag_buf_t out;
        ag_buf_init(&out);
        size_t cnt = 0;
        EXPECT(csd_engine_replace(&eng, nullptr, "ab", 2, &out, &cnt), "reg_utf8_quant replace");
        EXPECT(cnt == 3 && out.len == 5 && memcmp(out.data, "XaXbX", 5) == 0,
               "reg_utf8_quant matches empty positions");
        ag_buf_destroy(&out);
        csd_engine_destroy(&eng);
    }

    // 4. \K and \Q prefilter bailout soundness (PCRE2)
#if defined(AGENTIC_HAVE_PCRE2) && AGENTIC_HAVE_PCRE2
    {
        csd_engine_t eng;
        char err[256] = {};
        EXPECT(csd_engine_compile(&eng, "abc\\K", 5, "X", 1, (csd_compile_opts_t){}, err,
                                  sizeof(err)),
               "reg_bs_K compile");
        EXPECT(eng.prefilter == nullptr, "reg_bs_K bails prefilter");
        ag_buf_t out;
        ag_buf_init(&out);
        size_t cnt = 0;
        EXPECT(csd_engine_replace(&eng, nullptr, "abcdef", 6, &out, &cnt), "reg_bs_K replace");
        EXPECT(cnt == 1 && out.len == 7 && memcmp(out.data, "abcXdef", 7) == 0, "reg_bs_K output");
        ag_buf_destroy(&out);
        csd_engine_destroy(&eng);
    }

    // 5. Catastrophic PCRE2 backtracking `(a+)+$` terminates quickly via bounded match_context
    {
        csd_engine_t eng;
        char err[256] = {};
        EXPECT(csd_engine_compile(&eng, "(a+)+$", 6, "X", 1, (csd_compile_opts_t){}, err,
                                  sizeof(err)),
               "reg_pcre2_backtrack compile");
        const char *in = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa!";
        ag_buf_t out;
        ag_buf_init(&out);
        size_t cnt = 0;
        EXPECT(csd_engine_replace(&eng, nullptr, in, strlen(in), &out, &cnt),
               "reg_pcre2_backtrack replace");
        EXPECT(cnt == 0, "reg_pcre2_backtrack no match");
        ag_buf_destroy(&out);
        csd_engine_destroy(&eng);
    }
#endif

    // 6. Massive $0 expansion bomb cleanly rejected without OOM; empty-needle + empty-input
    // initializes out->data cleanly
    {
        csd_engine_t eng;
        char err[256] = {};
        char big_repl[4097];
        for (size_t i = 0; i < 4096; i += 2) {
            big_repl[i] = '$';
            big_repl[i + 1] = '0';
        }
        big_repl[4096] = '\0';
        char *big_in = (char *)malloc(65536);
        EXPECT(big_in != nullptr, "reg_repl_bomb alloc");
        if (big_in != nullptr) {
            memset(big_in, 'a', 65536);
            EXPECT(csd_engine_compile(&eng, ".+", 2, big_repl, 4096, (csd_compile_opts_t){}, err,
                                      sizeof(err)),
                   "reg_repl_bomb compile");
            ag_buf_t out;
            ag_buf_init(&out);
            size_t cnt = 0;
            EXPECT(!csd_engine_replace(&eng, nullptr, big_in, 65536, &out, &cnt),
                   "reg_repl_bomb bounded at 64MiB cap");
            ag_buf_destroy(&out);
            csd_engine_destroy(&eng);
            free(big_in);
        }

        // Empty fixed-string pattern + empty repl + empty input must still populate out.data
        EXPECT(csd_engine_compile(&eng, "", 0, "", 0, (csd_compile_opts_t){.fixed_strings = true},
                                  err, sizeof(err)),
               "reg_empty_lit compile");
        ag_buf_t out;
        ag_buf_init(&out);
        size_t cnt = 0;
        EXPECT(csd_engine_replace(&eng, nullptr, "", 0, &out, &cnt), "reg_empty_lit replace");
        EXPECT(cnt == 1 && out.data != nullptr && out.len == 0,
               "reg_empty_lit non-null out.data");
        ag_buf_destroy(&out);
        csd_engine_destroy(&eng);
    }
}

static void test_large_file_streaming_and_edge_cases(void) {
    char dir_tmpl[] = "/tmp/csd_stream_XXXXXX";
    char *tmpdir = mkdtemp(dir_tmpl);
    EXPECT(tmpdir != nullptr, "mkdtemp stream");
    if (tmpdir == nullptr) return;

    char path[512];
    char out_path[512];
    (void)snprintf(path, sizeof(path), "%s/large.txt", tmpdir);
    (void)snprintf(out_path, sizeof(out_path), "%s/out.txt", tmpdir);

    // Build a > 650 KiB regular file containing:
    //  1) ~180 KiB of normal lines (with sparse SPARSE_HIT markers across chunks)
    //  2) a > 290 KiB single line (exceeding 256 KiB chunk size) with matches inside
    //  3) ~190 KiB of normal lines ending WITHOUT a trailing newline
    ag_buf_t big;
    ag_buf_init(&big);
    for (int i = 0; i < 5500; ++i) {
        char line[96];
        const char *sparse = (i == 500 || i == 4000) ? " SPARSE_HIT_1" : "";
        int n = snprintf(line, sizeof(line), "idx=%05d fn helper_%d() cat scatter ERROR:%d%s\n", i,
                         i % 17, 100 + (i % 50), sparse);
        (void)ag_buf_append(&big, line, (size_t)n);
    }

    // Giant > 290 KiB single line with matches near start, middle, and end
    (void)ag_buf_append_str(&big, "GIANT_START fn giant_head() SPARSE_HIT_2 ");
    char pad[1024];
    memset(pad, 'x', sizeof(pad));
    for (int k = 0; k < 145; ++k) {
        (void)ag_buf_append(&big, pad, sizeof(pad));
    }
    (void)ag_buf_append_str(&big, " fn giant_mid() cat ERROR:777 SPARSE_HIT_3 ");
    for (int k = 0; k < 145; ++k) {
        (void)ag_buf_append(&big, pad, sizeof(pad));
    }
    (void)ag_buf_append_str(&big, " fn giant_tail() GIANT_END\n");

    // Trailing section with multiline markers and NO trailing newline at EOF
    (void)ag_buf_append_str(&big, "MARK_A\nbridge_line\nMARK_B\n");
    for (int i = 0; i < 5500; ++i) {
        char line[96];
        const char *sparse =
            (i == 400 || i == 1500 || i == 3000 || i == 4800) ? " SPARSE_HIT_4" : "";
        int n = snprintf(line, sizeof(line), "tail=%05d fn tail_%d() cat ERROR:%d%s\n", i, i % 13,
                         200 + (i % 40), sparse);
        (void)ag_buf_append(&big, line, (size_t)n);
    }
    (void)ag_buf_append_str(&big, "eof_no_nl fn last_fn() cat ERROR:999 SPARSE_HIT_5");
    EXPECT(big.len > 650u * 1024u, "large streaming fixture > 650 KiB");
    EXPECT(big.data[big.len - 1] != '\n', "fixture ends without trailing newline");

    int wfd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    EXPECT(wfd >= 0 && ag_write_all_fd(wfd, big.data, big.len), "write large streaming fixture");
    if (wfd >= 0) close(wfd);

    struct {
        const char *name;
        const char *find;
        const char *repl;
        csd_compile_opts_t opts;
        bool expect_stream;
    } cases[] = {
        {"file_stream_fixed_grow", "fn ", "func ", {.fixed_strings = true}, true},
        {"file_stream_fixed_same", "fn ", "FN ", {.fixed_strings = true}, true},
        {"file_stream_fixed_ci", "error:", "err=", {.fixed_strings = true, .flags = CSD_FLAG_ICASE},
         true},
        {"file_stream_fixed_word", "cat", "dog", {.fixed_strings = true, .flags = CSD_FLAG_WORD},
         true},
        {"file_stream_fixed_n5", "SPARSE_HIT_", "CAP_",
         {.fixed_strings = true, .max_replacements = 5}, true},
        {"file_stream_re_cap", "fn ([a-z_0-9]+)", "func $1", {}, true},
        {"file_stream_re_cap_n5", "SPARSE_HIT_([0-9]+)", "CAP_$1", {.max_replacements = 5}, true},
        {"file_stream_re_icase", "error:([0-9]+)", "E[$1]", {.flags = CSD_FLAG_ICASE}, true},
        {"file_stream_re_word", "fn ([a-z_0-9]+)", "func $1", {.flags = CSD_FLAG_WORD}, true},
        {"file_stream_re_multiline_bol", "^", "> ", {.flags = CSD_FLAG_MULTILINE}, true},
        {"file_stream_re_multiline_eol", "$", ";", {.flags = CSD_FLAG_MULTILINE}, true},
        {"file_stream_fallback_nl_re", "MARK_A\\nbridge_line\\nMARK_B", "MERGED", {}, false},
        {"file_stream_fallback_nl_lit", "MARK_A\nbridge_line", "MERGED_LIT",
         {.fixed_strings = true}, false},
        {"file_stream_fallback_dotall", "MARK_A.*MARK_B", "DOTALL_HIT", {.flags = CSD_FLAG_DOTALL},
         false},
#if defined(AGENTIC_HAVE_PCRE2) && AGENTIC_HAVE_PCRE2
        {"file_stream_re_named_cap", "(?<k>tail)=(?<v>[0-9]+)", "${v}:${k}[$0]", {}, true},
#endif
    };

    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        csd_engine_t eng;
        char err[256] = {};
        EXPECT(csd_engine_compile(&eng, cases[i].find, strlen(cases[i].find), cases[i].repl,
                                  strlen(cases[i].repl), cases[i].opts, err, sizeof(err)),
               cases[i].name);
        EXPECT(eng.can_stream_lines == cases[i].expect_stream, "can_stream_lines matches expected");

        ag_buf_t expected;
        ag_buf_init(&expected);
        size_t exp_cnt = 0;
        EXPECT(csd_engine_replace(&eng, nullptr, big.data, big.len, &expected, &exp_cnt),
               "non-streaming reference");
        if (exp_cnt == 0) {
            (void)ag_buf_append(&expected, big.data, big.len);
        }

        // 1. Regular file stdout streaming via csd_process_file_fast
        int ofd = open(out_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
        size_t file_cnt = 0;
        bool skipped = false;
        EXPECT(ofd >= 0 && csd_process_file_fast(&eng, path, CSD_FAST_STDOUT, false, ofd, 1,
                                                 &file_cnt, &skipped, err, sizeof(err)),
               "file stdout stream");
        if (ofd >= 0) close(ofd);
        EXPECT(file_cnt == exp_cnt, "file stdout count == non-streaming count");

        ag_buf_t got_file;
        ag_buf_init(&got_file);
        EXPECT(ag_read_file(out_path, &got_file), "read file stdout result");
        EXPECT(got_file.len == expected.len &&
                   memcmp(got_file.data, expected.data, expected.len) == 0,
               "file stdout matches non-streaming byte-for-byte");

        // 2. Stdin pipe streaming via csd_engine_stream_fd
        ag_buf_t got_pipe;
        ag_buf_init(&got_pipe);
        EXPECT(run_stream_pipe(&eng, big.data, big.len, &got_pipe, nullptr), "stdin pipe stream");
        EXPECT(got_pipe.len == expected.len &&
                   memcmp(got_pipe.data, expected.data, expected.len) == 0,
               "stdin pipe matches non-streaming byte-for-byte");

        // 3. Check mode count-only streaming
        size_t chk_cnt = 0;
        EXPECT(csd_process_file_fast(&eng, path, CSD_FAST_CHECK, true, -1, 1, &chk_cnt, &skipped,
                                     err, sizeof(err)),
               "file check stream");
        EXPECT(chk_cnt == exp_cnt && !skipped, "file check count == non-streaming count");

        ag_buf_destroy(&got_file);
        ag_buf_destroy(&got_pipe);
        ag_buf_destroy(&expected);
        csd_engine_destroy(&eng);
    }

    // Lazy-open in-place streaming tests on > 650 KiB regular file:
    // A) 0 matches -> inode must remain completely untouched
    {
        struct stat st_before;
        EXPECT(stat(path, &st_before) == 0, "stat before 0-match large");
        csd_engine_t eng;
        char err[256] = {};
        EXPECT(csd_engine_compile(&eng, "NO_SUCH_TOKEN_ANYWHERE", 22, "X", 1,
                                  (csd_compile_opts_t){.fixed_strings = true}, err, sizeof(err)),
               "compile 0-match large");
        size_t cnt = 99;
        bool skipped = false;
        EXPECT(csd_process_file_fast(&eng, path, CSD_FAST_IN_PLACE, true, -1, 1, &cnt, &skipped,
                                     err, sizeof(err)),
               "in-place 0-match large");
        struct stat st_after;
        EXPECT(stat(path, &st_after) == 0 && st_after.st_ino == st_before.st_ino && cnt == 0 &&
                   !skipped,
               "0-match large preserves inode");
        csd_engine_destroy(&eng);
    }

    // B) First match AFTER > 450 KiB of unchanged prefix (tests pread prefix copy in lazy tmp!)
    struct {
        const char *name;
        const char *find;
        const char *repl;
        csd_compile_opts_t opts;
    } lazy_cases[] = {
        {"lazy_late_lit_same", "MARK_A", "MARK_Z", {.fixed_strings = true}},
        {"lazy_late_lit_grow", "MARK_A", "MARK_EXPANDED", {.fixed_strings = true}},
        {"lazy_late_re_cap", "tail=([0-9]+)", "row:$1", {.max_replacements = 5}},
    };
    for (size_t i = 0; i < sizeof(lazy_cases) / sizeof(lazy_cases[0]); ++i) {
        char ipath[512];
        (void)snprintf(ipath, sizeof(ipath), "%s/lazy_%zu.txt", tmpdir, i);
        int fd = open(ipath, O_WRONLY | O_CREAT | O_TRUNC, 0750);
        EXPECT(fd >= 0 && ag_write_all_fd(fd, big.data, big.len) && fchmod(fd, 0750) == 0,
               "write lazy test file");
        if (fd >= 0) close(fd);

        csd_engine_t eng;
        char err[256] = {};
        EXPECT(csd_engine_compile(&eng, lazy_cases[i].find, strlen(lazy_cases[i].find),
                                  lazy_cases[i].repl, strlen(lazy_cases[i].repl),
                                  lazy_cases[i].opts, err, sizeof(err)),
               lazy_cases[i].name);

        ag_buf_t exp;
        ag_buf_init(&exp);
        size_t exp_cnt = 0;
        EXPECT(csd_engine_replace(&eng, nullptr, big.data, big.len, &exp, &exp_cnt), "lazy ref");

        size_t got_cnt = 0;
        bool skipped = false;
        EXPECT(csd_process_file_fast(&eng, ipath, CSD_FAST_IN_PLACE, true, -1, 1, &got_cnt,
                                     &skipped, err, sizeof(err)),
               "lazy in-place run");
        EXPECT(got_cnt == exp_cnt && exp_cnt > 0 && !skipped, "lazy in-place count");

        struct stat st;
        EXPECT(stat(ipath, &st) == 0 && (st.st_mode & 0777) == 0750,
               "lazy in-place preserves 0750 perms");

        ag_buf_t got;
        ag_buf_init(&got);
        EXPECT(ag_read_file(ipath, &got), "read lazy result");
        EXPECT(got.len == exp.len && memcmp(got.data, exp.data, exp.len) == 0,
               "lazy in-place matches non-streaming byte-for-byte");

        ag_buf_destroy(&got);
        ag_buf_destroy(&exp);
        csd_engine_destroy(&eng);
        unlink(ipath);
    }

    // C) Large binary file (> 300 KiB with NUL in first 8 KiB) skipped cleanly in streaming path
    {
        char bpath[512];
        (void)snprintf(bpath, sizeof(bpath), "%s/large.bin", tmpdir);
        ag_buf_t bin;
        ag_buf_init(&bin);
        (void)ag_buf_append(&bin, "fn abc\0binary\n", 14);
        for (int k = 0; k < 300; ++k) {
            (void)ag_buf_append(&bin, pad, sizeof(pad));
        }
        int bfd = open(bpath, O_WRONLY | O_CREAT | O_TRUNC, 0644);
        EXPECT(bfd >= 0 && ag_write_all_fd(bfd, bin.data, bin.len), "write large bin");
        if (bfd >= 0) close(bfd);

        struct stat st0;
        EXPECT(stat(bpath, &st0) == 0, "stat large bin before");
        csd_engine_t eng;
        char err[256] = {};
        EXPECT(csd_engine_compile(&eng, "fn ", 3, "func ", 5,
                                  (csd_compile_opts_t){.fixed_strings = true}, err, sizeof(err)),
               "compile large bin");
        size_t cnt = 99;
        bool skipped = false;
        EXPECT(csd_process_file_fast(&eng, bpath, CSD_FAST_IN_PLACE, true, -1, 1, &cnt, &skipped,
                                     err, sizeof(err)),
               "large bin skip");
        struct stat st1;
        EXPECT(stat(bpath, &st1) == 0 && st1.st_ino == st0.st_ino && skipped && cnt == 0,
               "large bin skipped and inode untouched");

        csd_engine_destroy(&eng);
        ag_buf_destroy(&bin);
        unlink(bpath);
    }

    ag_buf_destroy(&big);
    unlink(out_path);
    unlink(path);
    rmdir(tmpdir);
}

static void test_parallel_pread_ring_edge_cases(void) {
    char dir_tmpl[] = "/tmp/csd_ring_XXXXXX";
    char *tmpdir = mkdtemp(dir_tmpl);
    EXPECT(tmpdir != nullptr, "mkdtemp ring");
    if (tmpdir == nullptr) return;

    char path[512];
    char out_par[512];
    char out_st[512];
    (void)snprintf(path, sizeof(path), "%s/ring_4_6m.txt", tmpdir);
    (void)snprintf(out_par, sizeof(out_par), "%s/out_par.txt", tmpdir);
    (void)snprintf(out_st, sizeof(out_st), "%s/out_st.txt", tmpdir);

    // Build a >= 4.6 MiB fixture with:
    //  1) ~1.8 MiB normal lines
    //  2) >580 KiB giant single line (spanning >= 2 full 256 KiB slices -> empty intermediate slice!)
    //  3) ~1.4 MiB normal lines (crossing > 3.2 MiB prefix)
    //  4) late-only match markers after > 3.2 MiB (followed by ~1.1 MiB of non-matching tail)
    //  5) EOF WITHOUT trailing newline
    ag_buf_t big;
    ag_buf_init(&big);

    for (int i = 0; i < 36000; ++i) {
        char line[96];
        const char *sp = (i == 100 || i == 25000) ? " SPARSE_RING_1" : "";
        int n = snprintf(line, sizeof(line), "idx=%06d fn helper_%d() cat scatter ERROR:%d%s\n", i,
                         i % 23, 100 + (i % 50), sp);
        (void)ag_buf_append(&big, line, (size_t)n);
    }

    // Giant > 580 KiB single line (guaranteed to make >= 1 intermediate 256 KiB slice empty!)
    (void)ag_buf_append_str(&big, "GIANT_RING_HEAD fn giant_head() SPARSE_RING_2 ");
    char pad[1024];
    memset(pad, 'z', sizeof(pad));
    for (int k = 0; k < 290; ++k) {
        (void)ag_buf_append(&big, pad, sizeof(pad));
    }
    (void)ag_buf_append_str(&big, " fn giant_mid() cat ERROR:777 SPARSE_RING_3 ");
    for (int k = 0; k < 290; ++k) {
        (void)ag_buf_append(&big, pad, sizeof(pad));
    }
    (void)ag_buf_append_str(&big, " fn giant_tail() GIANT_RING_TAIL\n");

    for (int i = 0; i < 28000; ++i) {
        char line[96];
        const char *sp = (i == 5000) ? " SPARSE_RING_4" : "";
        int n = snprintf(line, sizeof(line), "mid=%06d fn mid_%d() cat scatter ERROR:%d%s\n", i,
                         i % 19, 200 + (i % 40), sp);
        (void)ag_buf_append(&big, line, (size_t)n);
    }

    size_t late_off = big.len;
    EXPECT(late_off > 3u * 1024u * 1024u, "late match section starts after > 3 MiB");
    (void)ag_buf_append_str(&big, "LATE_RING_MATCH_START late_fn=101\n");
    (void)ag_buf_append_str(&big, "LATE_RING_MATCH_START late_fn=202\n");

    // ~1.4 MiB trailing lines AFTER late match (exercises raw_skipped + copy_fd_range!)
    for (int i = 0; i < 30000; ++i) {
        char line[96];
        const char *sp = (i == 1000 || i == 15000) ? " SPARSE_RING_5" : "";
        int n = snprintf(line, sizeof(line), "tail=%06d fn tail_%d() cat scatter ERROR:%d%s\n", i,
                         i % 17, 300 + (i % 30), sp);
        (void)ag_buf_append(&big, line, (size_t)n);
    }
    (void)ag_buf_append_str(&big, "eof_ring_no_nl fn last_fn() cat ERROR:999 SPARSE_RING_6");

    EXPECT(big.len > 4600u * 1024u, "ring fixture > 4.5 MiB");
    EXPECT(big.data[big.len - 1] != '\n', "ring fixture ends without trailing newline");

    int wfd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    EXPECT(wfd >= 0 && ag_write_all_fd(wfd, big.data, big.len), "write 4.6 MiB ring fixture");
    if (wfd >= 0) close(wfd);

    struct {
        const char *name;
        const char *find;
        const char *repl;
        csd_compile_opts_t opts;
    } cases[] = {
        {"ring_fixed_grow", "fn ", "func ", {.fixed_strings = true}},
        {"ring_fixed_same", "fn ", "FN ", {.fixed_strings = true}},
        {"ring_fixed_shrink", "helper_", "h_", {.fixed_strings = true}},
        {"ring_fixed_ci", "error:", "err=", {.fixed_strings = true, .flags = CSD_FLAG_ICASE}},
        {"ring_fixed_word", "cat", "dog", {.fixed_strings = true, .flags = CSD_FLAG_WORD}},
        {"ring_fixed_n5", "SPARSE_RING_", "HIT_", {.fixed_strings = true, .max_replacements = 5}},
        {"ring_re_prefix_cap", "fn ([a-z_0-9]+)", "func $1", {}},
        {"ring_re_interior_cap", "([a-z]+)_([0-9]+)\\(\\)", "$2:$1()", {}},
        {"ring_re_icase", "error:([0-9]+)", "E[$1]", {.flags = CSD_FLAG_ICASE}},
        {"ring_re_word", "cat", "dog", {.flags = CSD_FLAG_WORD}},
        {"ring_re_multiline_bol", "^", "> ", {.flags = CSD_FLAG_MULTILINE}},
        {"ring_re_multiline_eol", "$", ";", {.flags = CSD_FLAG_MULTILINE}},
        {"ring_re_n5", "SPARSE_RING_([0-9]+)", "HIT_$1", {.max_replacements = 5}},
#if defined(AGENTIC_HAVE_PCRE2) && AGENTIC_HAVE_PCRE2
        {"ring_re_named_cap", "(?<k>idx)=(?<v>[0-9]+)", "${v}:${k}[$0]", {}},
#endif
    };

    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        csd_engine_t eng;
        char err[256] = {};
        EXPECT(csd_engine_compile(&eng, cases[i].find, strlen(cases[i].find), cases[i].repl,
                                  strlen(cases[i].repl), cases[i].opts, err, sizeof(err)),
               cases[i].name);

        // 1. Single-threaded streaming reference (threads = 1)
        int sfd = open(out_st, O_WRONLY | O_CREAT | O_TRUNC, 0644);
        size_t st_cnt = 0;
        bool skipped = false;
        EXPECT(sfd >= 0 && csd_process_file_fast(&eng, path, CSD_FAST_STDOUT, false, sfd, 1,
                                                 &st_cnt, &skipped, err, sizeof(err)),
               "ring single-thread ref");
        if (sfd >= 0) close(sfd);

        // 2. 4-worker lock-free pread() ring (threads = 4)
        int pfd = open(out_par, O_WRONLY | O_CREAT | O_TRUNC, 0644);
        size_t par_cnt = 0;
        EXPECT(pfd >= 0 && csd_process_file_fast(&eng, path, CSD_FAST_STDOUT, false, pfd, 4,
                                                 &par_cnt, &skipped, err, sizeof(err)),
               "ring 4-worker stdout");
        if (pfd >= 0) close(pfd);
        EXPECT(par_cnt == st_cnt && st_cnt > 0, "ring 4-worker count == single-thread count");

        ag_buf_t got_st;
        ag_buf_t got_par;
        ag_buf_init(&got_st);
        ag_buf_init(&got_par);
        EXPECT(ag_read_file(out_st, &got_st) && ag_read_file(out_par, &got_par),
               "read ring outputs");
        EXPECT(got_par.len == got_st.len && memcmp(got_par.data, got_st.data, got_st.len) == 0,
               "ring 4-worker matches single-thread byte-for-byte");

        // 3. 4-worker --check count-only mode
        size_t chk_cnt = 0;
        EXPECT(csd_process_file_fast(&eng, path, CSD_FAST_CHECK, true, -1, 4, &chk_cnt, &skipped,
                                     err, sizeof(err)),
               "ring 4-worker check");
        EXPECT(chk_cnt == st_cnt && !skipped, "ring 4-worker check count matches");

        ag_buf_destroy(&got_st);
        ag_buf_destroy(&got_par);
        csd_engine_destroy(&eng);
    }

    // 4. Lazy in-place 0-match on >= 4.6 MiB file -> inode untouched!
    {
        struct stat st0;
        EXPECT(stat(path, &st0) == 0, "stat ring 0-match before");
        csd_engine_t eng;
        char err[256] = {};
        EXPECT(csd_engine_compile(&eng, "NO_SUCH_RING_TOKEN_XYZ", 22, "X", 1,
                                  (csd_compile_opts_t){.fixed_strings = true}, err, sizeof(err)),
               "compile ring 0-match");
        size_t cnt = 99;
        bool skipped = false;
        EXPECT(csd_process_file_fast(&eng, path, CSD_FAST_IN_PLACE, true, -1, 4, &cnt, &skipped,
                                     err, sizeof(err)),
               "ring 0-match in-place");
        struct stat st1;
        EXPECT(stat(path, &st1) == 0 && st1.st_ino == st0.st_ino && cnt == 0 && !skipped,
               "ring 0-match preserves inode");
        csd_engine_destroy(&eng);
    }

    // 5. Lazy in-place late-match AFTER > 3.2 MiB unchanged prefix (followed by > 1 MiB tail!)
    struct {
        const char *name;
        const char *find;
        const char *repl;
        csd_compile_opts_t opts;
    } lazy_cases[] = {
        {"ring_lazy_late_grow", "LATE_RING_MATCH_START", "LATE_RING_MATCH_EXPANDED",
         {.fixed_strings = true}},
        {"ring_lazy_late_same", "LATE_RING_MATCH_START", "LATE_RING_MATCH_EQUAL",
         {.fixed_strings = true}},
        {"ring_lazy_late_re", "late_fn=([0-9]+)", "LATE[$1]", {}},
    };
    for (size_t i = 0; i < sizeof(lazy_cases) / sizeof(lazy_cases[0]); ++i) {
        char ipath[512];
        (void)snprintf(ipath, sizeof(ipath), "%s/ring_lazy_%zu.txt", tmpdir, i);
        int fd = open(ipath, O_WRONLY | O_CREAT | O_TRUNC, 0750);
        EXPECT(fd >= 0 && ag_write_all_fd(fd, big.data, big.len) && fchmod(fd, 0750) == 0,
               "write ring lazy file");
        if (fd >= 0) close(fd);

        csd_engine_t eng;
        char err[256] = {};
        EXPECT(csd_engine_compile(&eng, lazy_cases[i].find, strlen(lazy_cases[i].find),
                                  lazy_cases[i].repl, strlen(lazy_cases[i].repl),
                                  lazy_cases[i].opts, err, sizeof(err)),
               lazy_cases[i].name);

        ag_buf_t exp;
        ag_buf_init(&exp);
        size_t exp_cnt = 0;
        EXPECT(csd_engine_replace(&eng, nullptr, big.data, big.len, &exp, &exp_cnt),
               "ring lazy ref");

        size_t got_cnt = 0;
        bool skipped = false;
        EXPECT(csd_process_file_fast(&eng, ipath, CSD_FAST_IN_PLACE, true, -1, 4, &got_cnt,
                                     &skipped, err, sizeof(err)),
               "ring lazy in-place");
        EXPECT(got_cnt == exp_cnt && exp_cnt == 2 && !skipped, "ring lazy count == 2");

        struct stat st;
        EXPECT(stat(ipath, &st) == 0 && (st.st_mode & 0777) == 0750,
               "ring lazy preserves 0750 perms");

        ag_buf_t got;
        ag_buf_init(&got);
        EXPECT(ag_read_file(ipath, &got), "read ring lazy result");
        EXPECT(got.len == exp.len && memcmp(got.data, exp.data, exp.len) == 0,
               "ring lazy in-place matches serial byte-for-byte");

        ag_buf_destroy(&got);
        ag_buf_destroy(&exp);
        csd_engine_destroy(&eng);
        unlink(ipath);
    }

    // 6. Large >= 4.5 MiB binary file skipped cleanly by --skip-binary
    {
        char bpath[512];
        (void)snprintf(bpath, sizeof(bpath), "%s/ring_bin.bin", tmpdir);
        int bfd = open(bpath, O_WRONLY | O_CREAT | O_TRUNC, 0644);
        EXPECT(bfd >= 0 && ag_write_all_fd(bfd, "fn x\0bin\n", 9) &&
                   ag_write_all_fd(bfd, big.data, big.len),
               "write 4.6 MiB binary file");
        if (bfd >= 0) close(bfd);

        struct stat st0;
        EXPECT(stat(bpath, &st0) == 0, "stat ring bin before");
        csd_engine_t eng;
        char err[256] = {};
        EXPECT(csd_engine_compile(&eng, "fn ", 3, "func ", 5,
                                  (csd_compile_opts_t){.fixed_strings = true}, err, sizeof(err)),
               "compile ring bin");
        size_t cnt = 99;
        bool skipped = false;
        EXPECT(csd_process_file_fast(&eng, bpath, CSD_FAST_IN_PLACE, true, -1, 4, &cnt, &skipped,
                                     err, sizeof(err)),
               "ring bin skip");
        struct stat st1;
        EXPECT(stat(bpath, &st1) == 0 && st1.st_ino == st0.st_ino && skipped && cnt == 0,
               "ring bin skipped and inode untouched");

        csd_engine_destroy(&eng);
        unlink(bpath);
    }

    // 7. PCRE2 control verbs (*ANYCRLF), (*UTF), (*CR) must never fabricate literal prefilters
    {
#if defined(AGENTIC_HAVE_PCRE2) && AGENTIC_HAVE_PCRE2
        csd_engine_t eng;
        char err[256] = {};
        EXPECT(csd_engine_compile(&eng, "(*ANYCRLF)foo", 13, "bar", 3,
                                  (csd_compile_opts_t){.fixed_strings = false}, err, sizeof(err)),
               "compile (*ANYCRLF)foo");
        EXPECT(eng.prefilter_len == 0u, "(*ANYCRLF) must bail prefilter extraction");
        ag_buf_t out;
        ag_buf_init(&out);
        size_t cnt = 0;
        const char *in = "foo\r\nfoo\n";
        EXPECT(csd_engine_replace(&eng, nullptr, in, strlen(in), &out, &cnt),
               "replace (*ANYCRLF)foo");
        EXPECT(cnt == 2u && out.len == 9u && memcmp(out.data, "bar\r\nbar\n", 9u) == 0,
               "(*ANYCRLF)foo replaces both occurrences");
        ag_buf_destroy(&out);
        csd_engine_destroy(&eng);

        // Bracket ranges spanning '\n' (e.g. [\x00-z], [\t-\r]) & negated POSIX classes [[:^digit:]]
        // must set can_match_newline = true so cross-line matches are never split by line prefilter!
        const char range_pat[] = "([\x00-z]+)=";
        EXPECT(csd_engine_compile(&eng, range_pat, sizeof(range_pat) - 1u, "[$1]", 4,
                                  (csd_compile_opts_t){.fixed_strings = false}, err, sizeof(err)),
               "compile bracket range spanning newline");
        EXPECT(eng.can_match_newline && !eng.can_stream_lines,
               "bracket range spanning newline disables line splitting");
        ag_buf_init(&out);
        cnt = 0;
        const char range_in[] = "hi\nby=1\n";
        EXPECT(csd_engine_replace(&eng, nullptr, range_in, sizeof(range_in) - 1u, &out, &cnt),
               "replace bracket range spanning newline");
        EXPECT(cnt == 1u && out.len == 9u && memcmp(out.data, "[hi\nby]1\n", 9u) == 0,
               "bracket range matches across newline");
        ag_buf_destroy(&out);
        csd_engine_destroy(&eng);

        EXPECT(csd_engine_compile(&eng, "([[:^digit:]]+)=", 16, "[$1]", 4,
                                  (csd_compile_opts_t){.fixed_strings = false}, err, sizeof(err)),
               "compile negated POSIX class");
        EXPECT(eng.can_match_newline, "negated POSIX class sets can_match_newline");
        csd_engine_destroy(&eng);
#endif
    }

    ag_buf_destroy(&big);
    unlink(out_par);
    unlink(out_st);
    unlink(path);
    rmdir(tmpdir);
}

static void test_round4_null_input_regex(void) {
    csd_engine_t eng;
    char err[256] = {};
    EXPECT(csd_engine_compile(&eng, "^", 1, "START", 5, (csd_compile_opts_t){}, err, sizeof(err)),
           "compile zero-width anchor regex");
    ag_buf_t out;
    ag_buf_init(&out);
    size_t cnt = 0;
    EXPECT(csd_engine_replace(&eng, nullptr, nullptr, 0, &out, &cnt),
           "replace on nullptr empty input succeeds cleanly");
    EXPECT(cnt == 1u && out.len == 5u && memcmp(out.data, "START", 5u) == 0,
           "zero-width match on nullptr empty input emits replacement");
    ag_buf_destroy(&out);
    csd_engine_destroy(&eng);
}

static void test_round5_upstream_cve_regressions(void) {
    char err[256] = {};

    // 1. -f w "foo|bar": alternation with word boundaries must match whole words only
    {
        csd_engine_t eng;
        csd_compile_opts_t opts = {};
        char bad = '\0';
        EXPECT(csd_parse_flags("w", &opts.flags, &bad), "parse -f w");
        EXPECT(csd_engine_compile(&eng, "foo|bar", 7, "X", 1, opts, err, sizeof(err)),
               "compile -f w foo|bar");
        ag_buf_t out;
        ag_buf_init(&out);
        size_t cnt = 0;
        const char *in = "foo foobar bar barfoo _foo foo_\n";
        EXPECT(csd_engine_replace(&eng, nullptr, in, strlen(in), &out, &cnt),
               "replace -f w foo|bar");
        EXPECT(cnt == 2u, "-f w foo|bar matches exactly 2 whole words");
        EXPECT(out.len == strlen("X foobar X barfoo _foo foo_\n") &&
                   memcmp(out.data, "X foobar X barfoo _foo foo_\n", out.len) == 0,
               "-f w foo|bar output exact");
        ag_buf_destroy(&out);
        csd_engine_destroy(&eng);
    }

    // 2. -f sw (dotall + word boundary)
    {
        csd_engine_t eng;
        csd_compile_opts_t opts = {};
        char bad = '\0';
        EXPECT(csd_parse_flags("sw", &opts.flags, &bad), "parse -f sw");
        EXPECT(csd_engine_compile(&eng, "a.b", 3, "Z", 1, opts, err, sizeof(err)),
               "compile -f sw a.b");
        ag_buf_t out;
        ag_buf_init(&out);
        size_t cnt = 0;
        const char *in = "a\nb xa\nby aXb\n";
        EXPECT(csd_engine_replace(&eng, nullptr, in, strlen(in), &out, &cnt),
               "replace -f sw a.b");
        EXPECT(cnt == 2u, "-f sw matches a\\nb and aXb with word boundaries");
        EXPECT(out.len == strlen("Z xa\nby Z\n") && memcmp(out.data, "Z xa\nby Z\n", out.len) == 0,
               "-f sw output exact");
        ag_buf_destroy(&out);
        csd_engine_destroy(&eng);
    }

    // 3. chmln/sd#94/#326/#363: refuse overwriting symlinks in-place (both single-file fast & pool)
    {
        char tmpdir[] = "/tmp/csd_r5_sym_XXXXXX";
        EXPECT(mkdtemp(tmpdir) != nullptr, "mkdtemp for symlink refusal test");
        char realp[512], linkp[512];
        snprintf(realp, sizeof(realp), "%s/real.txt", tmpdir);
        snprintf(linkp, sizeof(linkp), "%s/link.txt", tmpdir);

        const char *orig = "hello world\n";
        FILE *fp = fopen(realp, "wb");
        EXPECT(fp != nullptr, "create real target file");
        if (fp != nullptr) {
            fwrite(orig, 1, strlen(orig), fp);
            fclose(fp);
        }
        EXPECT(symlink(realp, linkp) == 0, "create symlink");

        csd_engine_t eng;
        EXPECT(csd_engine_compile(&eng, "hello", 5, "bye", 3,
                                  (csd_compile_opts_t){.fixed_strings = true}, err, sizeof(err)),
               "compile literal engine");

        ag_buf_t in_buf, out_buf;
        ag_buf_init(&in_buf);
        ag_buf_init(&out_buf);
        size_t cnt = 0;
        bool skipped = false;
        err[0] = '\0';
        EXPECT(!csd_process_file_in_place(&eng, nullptr, linkp, true, &in_buf, &out_buf, &cnt,
                                          &skipped, err, sizeof(err)),
               "csd_process_file_in_place refuses symlink");
        EXPECT(strstr(err, "symlink") != nullptr, "in-place symlink error mentions symlink");

        err[0] = '\0';
        EXPECT(!csd_process_file_fast(&eng, linkp, CSD_FAST_IN_PLACE, true, -1, 1, &cnt, &skipped,
                                      err, sizeof(err)),
               "csd_process_file_fast(IN_PLACE) refuses symlink");
        EXPECT(strstr(err, "symlink") != nullptr, "fast in-place symlink error mentions symlink");

        err[0] = '\0';
        EXPECT(!csd_atomic_write_file(linkp, "evil", 4, 0644, err, sizeof(err)),
               "csd_atomic_write_file refuses symlink");

        // Verify symlink is still a symlink and target is completely untouched
        struct stat lst;
        EXPECT(lstat(linkp, &lst) == 0 && S_ISLNK(lst.st_mode), "symlink preserved");
        ag_buf_t readback;
        ag_buf_init(&readback);
        EXPECT(ag_read_file(realp, &readback), "read real target");
        EXPECT(readback.len == strlen(orig) && memcmp(readback.data, orig, strlen(orig)) == 0,
               "real target untouched");

        ag_buf_destroy(&readback);
        ag_buf_destroy(&in_buf);
        ag_buf_destroy(&out_buf);
        csd_engine_destroy(&eng);
        unlink(linkp);
        unlink(realp);
        rmdir(tmpdir);
    }
}

static void test_wishlist_case_conversion_multi_expr_and_backup(void) {
    ag_buf_t out;
    ag_buf_init(&out);
    size_t count = 0;
    csd_mode_t mode = CSD_MODE_POSIX;
    csd_compile_opts_t opts = {};

    // 1. Case conversion modifiers: \U, \L, \u, \l, \E with $1, $0, $&, ${name}
    EXPECT(run_replace("fn ([a-z_]+)", "fn \\U$1\\E", opts, "fn foo_bar() fn baz()", &out, &count,
                       &mode),
           "case \\U$1\\E");
    EXPECT(count == 2, "case \\U count == 2");
    EXPECT_STREQ(out.data, "fn FOO_BAR() fn BAZ()", "case \\U$1\\E output");

    EXPECT(run_replace("([a-z]+)", "\\u$1", opts, "hello world", &out, &count, &mode),
           "case \\u$1");
    EXPECT(count == 2, "case \\u count == 2");
    EXPECT_STREQ(out.data, "Hello World", "case \\u$1 output");

    EXPECT(run_replace("([A-Z]+)", "\\l$1", opts, "HELLO WORLD", &out, &count, &mode),
           "case \\l$1");
    EXPECT_STREQ(out.data, "hELLO wORLD", "case \\l$1 output");

    EXPECT(run_replace("([A-Z]+) ([A-Z]+)", "\\L$1\\E $2", opts, "FOO BAR", &out, &count, &mode),
           "case \\L$1\\E $2");
    EXPECT_STREQ(out.data, "foo BAR", "case \\L$1\\E $2 output");

    EXPECT(run_replace("([A-Z]+)", "\\L\\u$1", opts, "HELLO WORLD", &out, &count, &mode),
           "case \\L\\u$1 titlecase");
    EXPECT_STREQ(out.data, "Hello World", "case \\L\\u$1 output");

    EXPECT(run_replace("([a-z]+)", "\\U\\l$1", opts, "hello", &out, &count, &mode),
           "case \\U\\l$1");
    EXPECT_STREQ(out.data, "hELLO", "case \\U\\l$1 output");

    // $0 and $& with \U and literal text inside \U..\E
    EXPECT(run_replace("[a-z]+", "\\Upre_$0_suf\\E & \\U$&\\E", opts, "hi", &out, &count, &mode),
           "case \\U with literal + $0/$&");
    EXPECT_STREQ(out.data, "PRE_HI_SUF & HI", "case \\U literal + $0/$& output");

    // Pure literal replacement with case modifiers folds at compile time -> repl_is_plain!
    {
        csd_engine_t eng;
        char err[256] = {};
        EXPECT(csd_engine_compile(&eng, "foo", 3, "\\ubar \\Ubaz\\E \\lQUX", 19, opts, err,
                                  sizeof(err)),
               "compile folded literal case");
        EXPECT(eng.mode == CSD_MODE_LITERAL_CS && eng.repl_is_plain && !eng.repl_has_case,
               "literal-only case folds to plain SIMD fast path");
        EXPECT(csd_engine_replace(&eng, nullptr, "foo!", 4, &out, &count), "run folded literal");
        EXPECT_STREQ(out.data, "Bar BAZ qUX!", "folded literal output");
        csd_engine_destroy(&eng);
    }

    // Escaped \\U emits literal \U
    EXPECT(run_replace("([a-z]+)", "\\\\U$1", opts, "abc", &out, &count, &mode), "escaped \\\\U");
    EXPECT_STREQ(out.data, "\\Uabc", "escaped \\\\U output");

    // Disabled under -s / -F (fixed_strings)
    {
        csd_compile_opts_t fopts = {.fixed_strings = true};
        EXPECT(run_replace("foo", "\\Ubar\\E\\u$1", fopts, "foo", &out, &count, &mode),
               "fixed_strings disables case modifiers");
        EXPECT_STREQ(out.data, "\\Ubar\\E\\u$1", "fixed_strings preserves \\U literally");
    }

#if defined(AGENTIC_HAVE_PCRE2) && AGENTIC_HAVE_PCRE2
    // Named capture ${name} with case conversion
    EXPECT(run_replace("(?<k>[a-z]+)=(?<v>[a-z]+)", "\\U${k}\\E=\\u${v}", opts, "env=prod", &out,
                       &count, &mode),
           "named capture with \\U and \\u");
    EXPECT_STREQ(out.data, "ENV=Prod", "named capture case output");
#endif

    // 2. Multi-expression sequential engine API + streaming
    {
        csd_engine_t engs[3];
        char err[256] = {};
        csd_compile_opts_t lopts = {.fixed_strings = true};
        EXPECT(csd_engine_compile(&engs[0], "foo", 3, "bar", 3, lopts, err, sizeof(err)), "e0");
        EXPECT(csd_engine_compile(&engs[1], "bar", 3, "baz", 3, lopts, err, sizeof(err)), "e1");
        EXPECT(csd_engine_compile(&engs[2], "baz", 3, "QUX", 3, lopts, err, sizeof(err)), "e2");

        ag_buf_t scratch;
        ag_buf_init(&scratch);
        size_t total = 0;
        EXPECT(csd_engines_replace(engs, 3, nullptr, "foo and bar", 11, &out, &scratch, &total),
               "multi-expr sequential chain");
        EXPECT(total == 5, "multi-expr total replacements == 1+2+2");
        EXPECT_STREQ(out.data, "QUX and QUX", "multi-expr chained output");

        // Zero-match leaves out untouched
        ag_buf_t untouched;
        ag_buf_init(&untouched);
        EXPECT(csd_engines_replace(engs, 3, nullptr, "nothing here", 12, &untouched, &scratch,
                                   &total),
               "multi-expr nomatch");
        EXPECT(total == 0 && untouched.data == nullptr, "multi-expr nomatch zero-copy");

        // Streaming multi-expr across pipe > 300 KiB
        ag_buf_t big;
        ag_buf_init(&big);
        for (int i = 0; i < 12000; ++i) {
            (void)ag_buf_append_str(&big, "line foo middle bar tail\n");
        }
        int in_p[2], out_p[2];
        EXPECT(pipe(in_p) == 0 && pipe(out_p) == 0, "multi stream pipes");
        pid_t wpid = fork();
        if (wpid == 0) {
            close(in_p[0]);
            close(out_p[0]);
            close(out_p[1]);
            (void)ag_write_all_fd(in_p[1], big.data, big.len);
            close(in_p[1]);
            _exit(0);
        }
        close(in_p[1]);
        pid_t rpid = fork();
        if (rpid == 0) {
            close(out_p[0]);
            size_t scnt = 0;
            char serr[128] = {};
            bool sok = csd_engines_stream_fd(engs, 3, in_p[0], out_p[1], &scnt, serr, sizeof(serr));
            close(in_p[0]);
            close(out_p[1]);
            _exit(sok ? 0 : 1);
        }
        close(in_p[0]);
        close(out_p[1]);
        ag_buf_t streamed;
        ag_buf_init(&streamed);
        EXPECT(ag_read_all_fd(out_p[0], &streamed), "read multi stream");
        close(out_p[0]);
        int st1 = 0, st2 = 0;
        (void)waitpid(wpid, &st1, 0);
        (void)waitpid(rpid, &st2, 0);
        EXPECT(WIFEXITED(st2) && WEXITSTATUS(st2) == 0, "multi stream child ok");
        EXPECT(csd_engines_replace(engs, 3, nullptr, big.data, big.len, &out, &scratch, &total),
               "multi ref");
        EXPECT(streamed.len == out.len && memcmp(streamed.data, out.data, out.len) == 0,
               "multi stream matches in-memory byte-for-byte");

        ag_buf_destroy(&streamed);
        ag_buf_destroy(&big);
        ag_buf_destroy(&scratch);
        for (int i = 0; i < 3; ++i) csd_engine_destroy(&engs[i]);
    }

    // 3. Backup file creation, lazy untouched guarantee, custom suffix, and symlink refusal
    {
        EXPECT(csd_validate_backup_suffix(".bak"), "valid .bak");
        EXPECT(csd_validate_backup_suffix(".orig"), "valid .orig");
        EXPECT(!csd_validate_backup_suffix(""), "empty suffix rejected");
        EXPECT(!csd_validate_backup_suffix("/evil"), "slash suffix rejected");
        EXPECT(!csd_validate_backup_suffix("../evil"), "traversal suffix rejected");

        char dir_tmpl[] = "/tmp/csd_bak_XXXXXX";
        char *tmpdir = mkdtemp(dir_tmpl);
        EXPECT(tmpdir != nullptr, "mkdtemp backup");
        if (tmpdir != nullptr) {
            char fpath[512], bpath[512], opath[512], victim[512];
            snprintf(fpath, sizeof(fpath), "%s/doc.txt", tmpdir);
            snprintf(bpath, sizeof(bpath), "%s/doc.txt.bak", tmpdir);
            snprintf(opath, sizeof(opath), "%s/doc.txt.orig", tmpdir);
            snprintf(victim, sizeof(victim), "%s/victim.txt", tmpdir);

            int fd = open(fpath, O_WRONLY | O_CREAT | O_TRUNC, 0750);
            EXPECT(fd >= 0 && ag_write_all_fd(fd, "hello world\n", 12) && fchmod(fd, 0750) == 0,
                   "create doc.txt");
            if (fd >= 0) close(fd);

            struct stat st0;
            EXPECT(stat(fpath, &st0) == 0, "stat doc.txt");

            csd_engine_t eng_no, eng_yes;
            char err[256] = {};
            ag_buf_t ib, ob;
            ag_buf_init(&ib);
            ag_buf_init(&ob);
            EXPECT(csd_engine_compile(&eng_no, "NOPE", 4, "X", 1, opts, err, sizeof(err)), "no");
            EXPECT(csd_engine_compile(&eng_yes, "hello", 5, "hi", 2, opts, err, sizeof(err)), "yes");

            // 0 replacements -> NO backup created and inode untouched
            size_t cnt = 0;
            bool skipped = false;
            EXPECT(csd_process_file_in_place_ex(&eng_no, nullptr, fpath, true, ".bak", &ib, &ob,
                                                &cnt, &skipped, err, sizeof(err)),
                   "backup nomatch ok");
            struct stat st_check;
            EXPECT(cnt == 0 && stat(bpath, &st_check) != 0 && errno == ENOENT,
                   "nomatch creates no .bak");
            EXPECT(stat(fpath, &st_check) == 0 && st_check.st_ino == st0.st_ino,
                   "nomatch preserves inode");

            // Actual replacement -> creates .bak with original content & 0750 mode
            EXPECT(csd_process_file_in_place_ex(&eng_yes, nullptr, fpath, true, ".bak", &ib, &ob,
                                                &cnt, &skipped, err, sizeof(err)),
                   "backup replace ok");
            EXPECT(cnt == 1, "backup replace cnt == 1");
            EXPECT(stat(bpath, &st_check) == 0 && (st_check.st_mode & 0777) == 0750,
                   "backup preserves 0750 perms");
            ag_buf_t rb;
            ag_buf_init(&rb);
            EXPECT(ag_read_file(bpath, &rb), "read .bak");
            EXPECT_STREQ(rb.data, "hello world\n", ".bak holds original content");
            rb.len = 0;
            EXPECT(ag_read_file(fpath, &rb), "read updated doc.txt");
            EXPECT_STREQ(rb.data, "hi world\n", "doc.txt holds updated content");

            // Symlink at backup path (.orig -> victim.txt) must be REFUSED and leave both untouched!
            int vfd = open(victim, O_WRONLY | O_CREAT | O_TRUNC, 0644);
            EXPECT(vfd >= 0 && ag_write_all_fd(vfd, "SAFE_VICTIM\n", 12), "create victim");
            if (vfd >= 0) close(vfd);
            EXPECT(symlink(victim, opath) == 0, "create backup symlink");

            csd_engine_t eng_hi;
            EXPECT(csd_engine_compile(&eng_hi, "hi", 2, "bye", 3, opts, err, sizeof(err)), "hi");
            err[0] = '\0';
            EXPECT(!csd_process_file_in_place_ex(&eng_hi, nullptr, fpath, true, ".orig", &ib, &ob,
                                                 &cnt, &skipped, err, sizeof(err)),
                   "symlink backup target refused");
            EXPECT(strstr(err, "symlink") != nullptr, "backup symlink error mentions symlink");
            rb.len = 0;
            EXPECT(ag_read_file(victim, &rb), "read victim");
            EXPECT_STREQ(rb.data, "SAFE_VICTIM\n", "victim untouched");
            rb.len = 0;
            EXPECT(ag_read_file(fpath, &rb), "read doc.txt after refused backup");
            EXPECT_STREQ(rb.data, "hi world\n", "doc.txt untouched after refused backup");

            ag_buf_destroy(&rb);
            ag_buf_destroy(&ib);
            ag_buf_destroy(&ob);
            csd_engine_destroy(&eng_no);
            csd_engine_destroy(&eng_yes);
            csd_engine_destroy(&eng_hi);
            unlink(opath);
            unlink(victim);
            unlink(bpath);
            unlink(fpath);
            rmdir(tmpdir);
        }
    }

    ag_buf_destroy(&out);
}

int main(void) {
    test_simd_literal_and_autodetect();
    test_regex_captures_and_escapes();
    test_regex_flags_and_max_replacements();
    test_unified_diff();
    test_atomic_write_permissions_and_binary_skip();
    test_pipe_stream_roundtrip();
    test_multithreaded_shared_engine();
    test_regex_prefilter_analysis_and_correctness();
    test_streaming_chunk_boundaries();
    test_parallel_large_file();
    test_fuzz_regressions();
    test_large_file_streaming_and_edge_cases();
    test_parallel_pread_ring_edge_cases();
    test_round4_null_input_regex();
    test_round5_upstream_cve_regressions();
    test_wishlist_case_conversion_multi_expr_and_backup();

    printf("csd_tests: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
