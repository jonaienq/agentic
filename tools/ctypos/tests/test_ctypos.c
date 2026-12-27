#include "ctypos.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#ifndef MAP_ANONYMOUS
#define MAP_ANONYMOUS MAP_ANON
#endif

static int g_pass = 0;
static int g_fail = 0;

#define ASSERT_TRUE(cond)                                                                          \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                        \
            g_fail++;                                                                              \
            return;                                                                                \
        }                                                                                          \
    } while (0)

#define ASSERT_EQ_U64(a, b)                                                                        \
    do {                                                                                           \
        uint64_t _a = (uint64_t)(a);                                                               \
        uint64_t _b = (uint64_t)(b);                                                               \
        if (_a != _b) {                                                                            \
            fprintf(stderr, "FAIL %s:%d: %s (%llu) != %s (%llu)\n", __FILE__, __LINE__, #a,        \
                    (unsigned long long)_a, #b, (unsigned long long)_b);                           \
            g_fail++;                                                                              \
            return;                                                                                \
        }                                                                                          \
    } while (0)

#define ASSERT_STREQ(a, b)                                                                         \
    do {                                                                                           \
        const char *_a = (a);                                                                      \
        const char *_b = (b);                                                                      \
        if (_a == nullptr || _b == nullptr || strcmp(_a, _b) != 0) {                               \
            fprintf(stderr, "FAIL %s:%d: '%s' != '%s'\n", __FILE__, __LINE__, _a ? _a : "(null)",  \
                    _b ? _b : "(null)");                                                           \
            g_fail++;                                                                              \
            return;                                                                                \
        }                                                                                          \
    } while (0)

#define RUN_TEST(fn)                                                                               \
    do {                                                                                           \
        int before = g_fail;                                                                       \
        fn();                                                                                      \
        if (g_fail == before) {                                                                    \
            g_pass++;                                                                              \
        } else {                                                                                   \
            fprintf(stderr, "  in test: %s\n", #fn);                                               \
        }                                                                                          \
    } while (0)

static bool write_text_file(const char *path, const char *data, size_t len) {
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) return false;
    bool ok = ag_write_all_fd(fd, data, len);
    close(fd);
    return ok;
}

static bool write_str_file(const char *path, const char *s) {
    return write_text_file(path, s, strlen(s));
}

static void rm_rf_tmp(const char *dir) {
    // Only ever called on mkdtemp paths under /tmp or $TMPDIR
    char cmd[1024];
    int n = snprintf(cmd, sizeof(cmd), "rm -rf '%s'", dir);
    if (n > 0 && (size_t)n < sizeof(cmd)) {
        int rc = system(cmd);
        (void)rc;
    }
}

static int run_cli(const char *const *argv, ag_buf_t *stdout_buf) {
    int pipefd[2];
    if (pipe(pipefd) != 0) return -1;
    pid_t pid = fork();
    if (pid < 0) {
        close(pipefd[0]);
        close(pipefd[1]);
        return -1;
    }
    if (pid == 0) {
        close(pipefd[0]);
        dup2(pipefd[1], STDOUT_FILENO);
        close(pipefd[1]);
        int devnull = open("/dev/null", O_WRONLY);
        if (devnull >= 0) {
            dup2(devnull, STDERR_FILENO);
            close(devnull);
        }
        execv(argv[0], (char *const *)argv);
        _exit(127);
    }
    close(pipefd[1]);
    stdout_buf->len = 0;
    (void)ag_read_all_fd(pipefd[0], stdout_buf);
    close(pipefd[0]);
    int status = 0;
    (void)waitpid(pid, &status, 0);
    if (WIFEXITED(status)) return WEXITSTATUS(status);
    return -1;
}

// ============================================================================
// Unit tests
// ============================================================================

static void test_builtin_dict_invariants(void) {
    size_t nchunks = 0;
    size_t count = 0;
    const ct_dict_chunk_t *chunks = ct_builtin_dict_chunks(&nchunks, &count);
    ASSERT_TRUE(count >= 600);

    // Verify all keys lowercase [a-z]+, len >= 3, typo != correction, and zero duplicates
    ct_dict_t d;
    ASSERT_TRUE(ct_dict_init(&d));
    ASSERT_EQ_U64(d.words.count, count);

    size_t seen = 0;
    for (size_t ci = 0; ci < nchunks; ++ci) {
        const char *blob = chunks[ci].data;
        size_t blob_len = chunks[ci].len;
        size_t pos = 0;
        while (pos < blob_len) {
            const char *k = blob + pos;
            size_t klen = strlen(k);
            pos += klen + 1;
            const char *v = blob + pos;
            size_t vlen = strlen(v);
            pos += vlen + 1;

            ASSERT_TRUE(klen >= 3 && klen <= CT_MAX_WORD_LEN);
            ASSERT_TRUE(strcmp(k, v) != 0);
            for (size_t j = 0; j < klen; ++j) {
                ASSERT_TRUE(k[j] >= 'a' && k[j] <= 'z');
            }
            char low[CT_MAX_WORD_LEN + 1];
            uint64_t h = ct_lower_and_hash(k, klen, low);
            const ct_dict_slot_t *s = ct_htab_find(&d.words, low, klen, h);
            ASSERT_TRUE(s != nullptr);
            ASSERT_STREQ(s->val, v);
            seen++;
        }
    }
    ASSERT_EQ_U64(seen, count);
    ct_dict_destroy(&d);
}

static void test_case_preservation(void) {
    char out[64];

    ct_apply_case("teh", 3, "the", 3, false, out, sizeof(out));
    ASSERT_STREQ(out, "the");

    ct_apply_case("Teh", 3, "the", 3, false, out, sizeof(out));
    ASSERT_STREQ(out, "The");

    ct_apply_case("TEH", 3, "the", 3, false, out, sizeof(out));
    ASSERT_STREQ(out, "THE");

    ct_apply_case("Recieved", 8, "received", 8, false, out, sizeof(out));
    ASSERT_STREQ(out, "Received");

    ct_apply_case("RECIEVED", 8, "received", 8, false, out, sizeof(out));
    ASSERT_STREQ(out, "RECEIVED");

    ct_apply_case("recieved", 8, "received", 8, false, out, sizeof(out));
    ASSERT_STREQ(out, "received");
}

static void test_identifier_splitting(void) {
    ct_config_t cfg;
    ASSERT_TRUE(ct_config_init(&cfg));
    ct_opts_t opts = {.format = CT_FMT_LONG};
    ct_results_t res;
    ct_results_init(&res);

    const char *src =
        "int getRecievedLength(void);\n"
        "struct SeperateParamterHandler;\n"
        "int my_occured_lenght = 0;\n"
        "#define MAX_RECIEVED_BUFER 16\n"
        "/* my-seperate-configuartion */\n"
        "HTTPServerRecievedURL XMLParamterParser utf8_recieve2_paramter3\n";

    ag_buf_t fixed;
    ag_buf_init(&fixed);
    ASSERT_TRUE(ct_scan_buffer(&cfg, &opts, nullptr, "sample.c", 8, src, strlen(src), &res, &fixed));

    ASSERT_EQ_U64(res.len, 13);
    ASSERT_STREQ(res.items[0].typo, "Recieved");
    ASSERT_STREQ(res.items[0].correction, "Received");
    ASSERT_EQ_U64(res.items[0].line_num, 1);
    ASSERT_EQ_U64(res.items[0].col_num, 8);

    ASSERT_STREQ(res.items[1].typo, "Seperate");
    ASSERT_STREQ(res.items[1].correction, "Separate");
    ASSERT_STREQ(res.items[2].typo, "Paramter");
    ASSERT_STREQ(res.items[2].correction, "Parameter");

    ASSERT_STREQ(res.items[3].typo, "occured");
    ASSERT_STREQ(res.items[3].correction, "occurred");
    ASSERT_STREQ(res.items[4].typo, "lenght");
    ASSERT_STREQ(res.items[4].correction, "length");

    ASSERT_STREQ(res.items[5].typo, "RECIEVED");
    ASSERT_STREQ(res.items[5].correction, "RECEIVED");
    ASSERT_STREQ(res.items[6].typo, "BUFER");
    ASSERT_STREQ(res.items[6].correction, "BUFFER");

    ASSERT_STREQ(res.items[7].typo, "seperate");
    ASSERT_STREQ(res.items[7].correction, "separate");
    ASSERT_STREQ(res.items[8].typo, "configuartion");
    ASSERT_STREQ(res.items[8].correction, "configuration");

    ASSERT_STREQ(res.items[9].typo, "Recieved");
    ASSERT_STREQ(res.items[9].correction, "Received");
    ASSERT_STREQ(res.items[10].typo, "Paramter");
    ASSERT_STREQ(res.items[10].correction, "Parameter");
    ASSERT_STREQ(res.items[11].typo, "recieve");
    ASSERT_STREQ(res.items[11].correction, "receive");
    ASSERT_STREQ(res.items[12].typo, "paramter");
    ASSERT_STREQ(res.items[12].correction, "parameter");

    const char *expected_fixed =
        "int getReceivedLength(void);\n"
        "struct SeparateParameterHandler;\n"
        "int my_occurred_length = 0;\n"
        "#define MAX_RECEIVED_BUFFER 16\n"
        "/* my-separate-configuration */\n"
        "HTTPServerReceivedURL XMLParameterParser utf8_receive2_parameter3\n";
    ASSERT_STREQ(fixed.data, expected_fixed);

    ag_buf_destroy(&fixed);
    ct_results_destroy(&res);
    ct_config_destroy(&cfg);
}

static void test_skip_binary_hex_url_uuid_base64_minified(void) {
    ct_config_t cfg;
    ASSERT_TRUE(ct_config_init(&cfg));
    ct_opts_t opts = {.format = CT_FMT_LONG};
    ct_results_t res;
    ct_results_init(&res);

    // Binary buffer with NUL
    const char bin[] = "teh\0recieve seperate";
    ASSERT_TRUE(ct_is_binary(bin, sizeof(bin) - 1));
    ASSERT_TRUE(ct_scan_buffer(&cfg, &opts, nullptr, "bin.dat", 7, bin, sizeof(bin) - 1, &res,
                               nullptr));
    ASSERT_EQ_U64(res.len, 0);

    // URLs, hex literals, UUID, SHA hash, base64, escape sequence
    const char *clean =
        "url = https://recieve.example.com/teh/seperate?paramter=1\n"
        "mail = mailto:recieve@seperate.org\n"
        "hex = 0xdeadbeef 0xCAFE_BABE\n"
        "uuid = 550e8400-e29b-41d4-a716-446655440000\n"
        "sha = d41d8cd98f00b204e9800998ecf8427e\n"
        "b64 = SGVsbG8gd29ybGQhIHRlaCByZWNpZXZl==\n"
        "jwt = eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9\n";
    ASSERT_TRUE(ct_scan_buffer(&cfg, &opts, nullptr, "clean.txt", 9, clean, strlen(clean), &res,
                               nullptr));
    ASSERT_EQ_U64(res.len, 0);

    // Minified line (> 2000 bytes) with a typo inside should be skipped
    ag_buf_t minified;
    ag_buf_init(&minified);
    ASSERT_TRUE(ag_buf_append_str(&minified, "var a = 'teh'; "));
    for (int i = 0; i < 2100; ++i) {
        ASSERT_TRUE(ag_buf_append_ch(&minified, 'x'));
    }
    ASSERT_TRUE(ag_buf_append_str(&minified, "\nrecieve\n"));
    ASSERT_TRUE(ct_scan_buffer(&cfg, &opts, nullptr, "min.js", 6, minified.data, minified.len, &res,
                               nullptr));
    ASSERT_EQ_U64(res.len, 1);
    ASSERT_EQ_U64(res.items[0].line_num, 2);
    ASSERT_STREQ(res.items[0].typo, "recieve");

    ag_buf_destroy(&minified);
    ct_results_destroy(&res);
    ct_config_destroy(&cfg);
}

static void test_typos_toml_config(void) {
    const char *toml =
        "# Sample _typos.toml\n"
        "[files]\n"
        "extend-exclude = [\n"
        "    \"vendor/**\",\n"
        "    \"*.lock\", # lockfiles\n"
        "]\n"
        "\n"
        "[default]\n"
        "extend-ignore-re = [\n"
        "    '-----BEGIN CERTIFICATE-----[\\s\\S]*?-----END CERTIFICATE-----',\n"
        "    \"(?m)^// spell-ignore:.*$\",\n"
        "]\n"
        "\n"
        "[default.extend-identifiers]\n"
        "MyRecievedVar = \"MyRecievedVar\"\n"
        "foo_teh = \"foo_the\"\n"
        "\n"
        "[default.extend-words]\n"
        "seperate = \"seperate\"\n"
        "florb = \"florbs\"\n";

    ct_config_t cfg;
    ASSERT_TRUE(ct_config_init(&cfg));
    char err[256] = {0};
    ASSERT_TRUE(ct_config_parse_buf(&cfg, toml, strlen(toml), err, sizeof(err)));

    // Verify glob excludes
    ASSERT_TRUE(ct_glob_list_is_excluded(&cfg.excludes, "vendor", 6, "vendor", 6, true));
    ASSERT_TRUE(ct_glob_list_is_excluded(&cfg.excludes, "vendor/a/b.c", 12, "b.c", 3, false));
    ASSERT_TRUE(ct_glob_list_is_excluded(&cfg.excludes, "Cargo.lock", 10, "Cargo.lock", 10, false));
    ASSERT_TRUE(ct_glob_list_is_excluded(&cfg.excludes, "sub/Cargo.lock", 14, "Cargo.lock", 10, false));
    ASSERT_TRUE(!ct_glob_list_is_excluded(&cfg.excludes, "src/main.c", 10, "main.c", 6, false));

    // Verify scanning with config rules + extend-ignore-re PEM block
    const char *src =
        "let MyRecievedVar = 1;\n"
        "let myrecievedvar = 2;\n"
        "let foo_teh = 3;\n"
        "let seperate = 4;\n"
        "let Seperate = 5;\n"
        "let florb = 6;\n"
        "-----BEGIN CERTIFICATE-----\n"
        "teh recieve paramter\n"
        "-----END CERTIFICATE-----\n"
        "// spell-ignore: occured funtion\n"
        "let occured = 7;\n";

    ct_opts_t opts = {.format = CT_FMT_LONG};
    ct_regex_scratch_t *scratch = ct_regex_scratch_create(&cfg);
    ct_results_t res;
    ct_results_init(&res);

    ASSERT_TRUE(ct_scan_buffer(&cfg, &opts, scratch, "cfg_test.rs", 11, src, strlen(src), &res,
                               nullptr));

    ASSERT_EQ_U64(res.len, 3);
    ASSERT_STREQ(res.items[0].typo, "foo_teh");
    ASSERT_STREQ(res.items[0].correction, "foo_the");
    ASSERT_EQ_U64(res.items[0].line_num, 3);

    ASSERT_STREQ(res.items[1].typo, "florb");
    ASSERT_STREQ(res.items[1].correction, "florbs");
    ASSERT_EQ_U64(res.items[1].line_num, 6);

    ASSERT_STREQ(res.items[2].typo, "occured");
    ASSERT_STREQ(res.items[2].correction, "occurred");
    ASSERT_EQ_U64(res.items[2].line_num, 11);

    ct_results_destroy(&res);
    ct_regex_scratch_destroy(scratch);
    ct_config_destroy(&cfg);
}

static void test_output_formats(void) {
    ct_config_t cfg;
    ASSERT_TRUE(ct_config_init(&cfg));
    ct_opts_t opts = {.format = CT_FMT_LONG};
    ct_results_t res;
    ct_results_init(&res);

    const char *src = "Teh Recieved\n";
    ASSERT_TRUE(ct_scan_buffer(&cfg, &opts, nullptr, "a.c", 3, src, strlen(src), &res, nullptr));
    ASSERT_EQ_U64(res.len, 2);

    ag_buf_t out;
    ag_buf_init(&out);

    // long
    opts.format = CT_FMT_LONG;
    ASSERT_TRUE(ct_format_results(&res, &opts, &out));
    ASSERT_STREQ(out.data,
                 "error: `Teh` should be `The`\n"
                 "  --> a.c:1:1\n"
                 "error: `Recieved` should be `Received`\n"
                 "  --> a.c:1:5\n");

    // brief
    out.len = 0;
    opts.format = CT_FMT_BRIEF;
    ASSERT_TRUE(ct_format_results(&res, &opts, &out));
    ASSERT_STREQ(out.data,
                 "a.c:1:1: error: `Teh` should be `The`\n"
                 "a.c:1:5: error: `Recieved` should be `Received`\n");

    // json
    out.len = 0;
    opts.format = CT_FMT_JSON;
    ASSERT_TRUE(ct_format_results(&res, &opts, &out));
    ASSERT_STREQ(out.data,
                 "{\"type\":\"typo\",\"path\":\"a.c\",\"line_num\":1,\"byte_offset\":0,"
                 "\"typo\":\"Teh\",\"corrections\":[\"The\"]}\n"
                 "{\"type\":\"typo\",\"path\":\"a.c\",\"line_num\":1,\"byte_offset\":4,"
                 "\"typo\":\"Recieved\",\"corrections\":[\"Received\"]}\n");

    // color always: long & brief emit ANSI, json & silent emit zero ANSI
    opts.color = CT_COLOR_ALWAYS;
    opts.use_color = true;

    out.len = 0;
    opts.format = CT_FMT_LONG;
    ASSERT_TRUE(ct_format_results(&res, &opts, &out));
    ASSERT_TRUE(strstr(out.data, "\x1b[31mTeh\x1b[0m") != nullptr);
    ASSERT_TRUE(strstr(out.data, "\x1b[32mThe\x1b[0m") != nullptr);
    ASSERT_TRUE(strstr(out.data, "\x1b[1;36ma.c:1:1\x1b[0m") != nullptr);

    out.len = 0;
    opts.format = CT_FMT_BRIEF;
    ASSERT_TRUE(ct_format_results(&res, &opts, &out));
    ASSERT_TRUE(strstr(out.data, "\x1b[1;36ma.c:1:1\x1b[0m") != nullptr);
    ASSERT_TRUE(strstr(out.data, "\x1b[31mRecieved\x1b[0m") != nullptr);
    ASSERT_TRUE(strstr(out.data, "\x1b[32mReceived\x1b[0m") != nullptr);

    out.len = 0;
    opts.format = CT_FMT_JSON;
    ASSERT_TRUE(ct_format_results(&res, &opts, &out));
    ASSERT_TRUE(strstr(out.data, "\x1b[") == nullptr);

    out.len = 0;
    opts.format = CT_FMT_SILENT;
    ASSERT_TRUE(ct_format_results(&res, &opts, &out));
    ASSERT_EQ_U64(out.len, 0);

    // color never suppresses ANSI even if use_color was true
    out.len = 0;
    opts.color = CT_COLOR_NEVER;
    opts.format = CT_FMT_LONG;
    ASSERT_TRUE(ct_format_results(&res, &opts, &out));
    ASSERT_TRUE(strstr(out.data, "\x1b[") == nullptr);

    ag_buf_destroy(&out);
    ct_results_destroy(&res);
    ct_config_destroy(&cfg);
}

static void test_filesystem_walk_gitignore_write_and_cli_exit_codes(void) {
    char tmpdir[] = "/tmp/ctypos_test_XXXXXX";
    ASSERT_TRUE(mkdtemp(tmpdir) != nullptr);

    char p[PATH_MAX];
    snprintf(p, sizeof(p), "%s/src", tmpdir);
    ASSERT_TRUE(mkdir(p, 0755) == 0);
    snprintf(p, sizeof(p), "%s/ignored_dir", tmpdir);
    ASSERT_TRUE(mkdir(p, 0755) == 0);
    snprintf(p, sizeof(p), "%s/target", tmpdir);
    ASSERT_TRUE(mkdir(p, 0755) == 0);
    snprintf(p, sizeof(p), "%s/.git", tmpdir);
    ASSERT_TRUE(mkdir(p, 0755) == 0);
    snprintf(p, sizeof(p), "%s/.hidden_dir", tmpdir);
    ASSERT_TRUE(mkdir(p, 0755) == 0);

    // .gitignore skips ignored_dir/ and *.gen.c
    snprintf(p, sizeof(p), "%s/.gitignore", tmpdir);
    ASSERT_TRUE(write_str_file(p, "ignored_dir/\n*.gen.c\n"));

    // _typos.toml ignores custom word "funtion"
    snprintf(p, sizeof(p), "%s/_typos.toml", tmpdir);
    ASSERT_TRUE(write_str_file(p, "[default.extend-words]\nfuntion = \"funtion\"\n"));

    // Ignored files containing typos (must be skipped!)
    snprintf(p, sizeof(p), "%s/ignored_dir/bad.c", tmpdir);
    ASSERT_TRUE(write_str_file(p, "teh recieve\n"));
    snprintf(p, sizeof(p), "%s/src/foo.gen.c", tmpdir);
    ASSERT_TRUE(write_str_file(p, "teh recieve\n"));
    snprintf(p, sizeof(p), "%s/target/out.c", tmpdir);
    ASSERT_TRUE(write_str_file(p, "teh recieve\n"));
    snprintf(p, sizeof(p), "%s/.git/HEAD", tmpdir);
    ASSERT_TRUE(write_str_file(p, "teh recieve\n"));
    snprintf(p, sizeof(p), "%s/.hidden_dir/secret.c", tmpdir);
    ASSERT_TRUE(write_str_file(p, "teh recieve\n"));

    // Active source file with typos + ignored word "funtion"
    char src_file[PATH_MAX];
    snprintf(src_file, sizeof(src_file), "%s/src/app.c", tmpdir);
    ASSERT_TRUE(write_str_file(src_file, "int funtion(void) { /* Teh RECIEVED paramter */ return 0; }\n"));

    ag_buf_t out;
    ag_buf_init(&out);

    // 1. Normal CLI run -> exit code 2, finds 3 typos (funtion ignored by _typos.toml, gitignore respected)
    const char *argv_check[] = {CTYPOS_BIN_PATH, "--format", "brief", "-j", "4", tmpdir, nullptr};
    int rc = run_cli(argv_check, &out);
    ASSERT_EQ_U64(rc, 2);
    ASSERT_TRUE(strstr(out.data, "`Teh` should be `The`") != nullptr);
    ASSERT_TRUE(strstr(out.data, "`RECIEVED` should be `RECEIVED`") != nullptr);
    ASSERT_TRUE(strstr(out.data, "`paramter` should be `parameter`") != nullptr);
    ASSERT_TRUE(strstr(out.data, "funtion") == nullptr);
    ASSERT_TRUE(strstr(out.data, "ignored_dir") == nullptr);
    ASSERT_TRUE(strstr(out.data, "foo.gen.c") == nullptr);
    ASSERT_TRUE(strstr(out.data, "target") == nullptr);
    ASSERT_TRUE(strstr(out.data, ".hidden_dir") == nullptr);

    // 2. --isolated ignores _typos.toml -> now "funtion" IS reported!
    const char *argv_iso[] = {CTYPOS_BIN_PATH, "--isolated", "--format", "brief", tmpdir, nullptr};
    rc = run_cli(argv_iso, &out);
    ASSERT_EQ_U64(rc, 2);
    ASSERT_TRUE(strstr(out.data, "`funtion` should be `function`") != nullptr);

    // 3. --diff prints unified diff and exits 2
    const char *argv_diff[] = {CTYPOS_BIN_PATH, "--diff", tmpdir, nullptr};
    rc = run_cli(argv_diff, &out);
    ASSERT_EQ_U64(rc, 2);
    ASSERT_TRUE(strstr(out.data, "-int funtion(void) { /* Teh RECIEVED paramter */ return 0; }") != nullptr);
    ASSERT_TRUE(strstr(out.data, "+int funtion(void) { /* The RECEIVED parameter */ return 0; }") != nullptr);

    // 4. --write-changes fixes in-place atomically and exits 0
    const char *argv_write[] = {CTYPOS_BIN_PATH, "-w", tmpdir, nullptr};
    rc = run_cli(argv_write, &out);
    ASSERT_EQ_U64(rc, 0);

    // Verify file contents updated with preserved case
    ag_buf_t content;
    ag_buf_init(&content);
    ASSERT_TRUE(ag_read_file(src_file, &content));
    ASSERT_STREQ(content.data, "int funtion(void) { /* The RECEIVED parameter */ return 0; }\n");
    ag_buf_destroy(&content);

    // 5. Subsequent check is clean -> exit code 0!
    rc = run_cli(argv_check, &out);
    ASSERT_EQ_U64(rc, 0);
    ASSERT_EQ_U64(out.len, 0);

    // 6. --no-ignore + --hidden finds typos inside ignored_dir/target/.hidden_dir -> exit code 2
    const char *argv_noig[] = {CTYPOS_BIN_PATH, "--no-ignore", "--hidden", "--format", "brief",
                               tmpdir, nullptr};
    rc = run_cli(argv_noig, &out);
    ASSERT_EQ_U64(rc, 2);
    ASSERT_TRUE(strstr(out.data, "ignored_dir/bad.c") != nullptr);
    ASSERT_TRUE(strstr(out.data, "target/out.c") != nullptr);
    ASSERT_TRUE(strstr(out.data, ".hidden_dir/secret.c") != nullptr);

    // 7. Invalid option / missing config -> exit code 1
    const char *argv_bad[] = {CTYPOS_BIN_PATH, "-c", "/nonexistent/_typos.toml", tmpdir, nullptr};
    rc = run_cli(argv_bad, &out);
    ASSERT_EQ_U64(rc, 1);

    ag_buf_destroy(&out);
    rm_rf_tmp(tmpdir);
}

static void test_fuzz_regressions(void) {
    // 1. Non-NUL-terminated buffer with extend-ignore-re (catches POSIX regexec OOB read under ASan)
    {
        ct_config_t cfg;
        ASSERT_TRUE(ct_config_init(&cfg));
        const char *toml = "[default]\nextend-ignore-re = [\"SKIP_.*\"]\n";
        char err[256] = {0};
        ASSERT_TRUE(ct_config_parse_buf(&cfg, toml, strlen(toml), err, sizeof(err)));

        const char *src = "SKIP_teh recieve teh\n";
        size_t slen = strlen(src);
        char *exact = (char *)malloc(slen); // intentionally NOT NUL-terminated
        ASSERT_TRUE(exact != nullptr);
        memcpy(exact, src, slen);

        ct_regex_scratch_t *scratch = ct_regex_scratch_create(&cfg);
        ct_opts_t opts = {.format = CT_FMT_BRIEF, .color = CT_COLOR_NEVER};
        ct_results_t res;
        ct_results_init(&res);
        ASSERT_TRUE(ct_scan_buffer(&cfg, &opts, scratch, "a.txt", 5, exact, slen, &res, nullptr));
        ASSERT_EQ_U64(res.len, 0);

        ct_results_destroy(&res);
        ct_regex_scratch_destroy(scratch);
        free(exact);
        ct_config_destroy(&cfg);
    }

    // 2. Zero-length regex match on multi-byte UTF-8 must not abort on continuation bytes
    {
        ct_config_t cfg;
        ASSERT_TRUE(ct_config_init(&cfg));
        const char *toml = "[default]\nextend-ignore-re = [\"^\", \"SKIP_teh\"]\n";
        char err[256] = {0};
        ASSERT_TRUE(ct_config_parse_buf(&cfg, toml, strlen(toml), err, sizeof(err)));

        const char *src = "\xc3\xa9 SKIP_teh recieve\n";
        ct_regex_scratch_t *scratch = ct_regex_scratch_create(&cfg);
        ct_opts_t opts = {.format = CT_FMT_BRIEF, .color = CT_COLOR_NEVER};
        ct_results_t res;
        ct_results_init(&res);
        ASSERT_TRUE(
            ct_scan_buffer(&cfg, &opts, scratch, "utf8.txt", 8, src, strlen(src), &res, nullptr));
        ASSERT_EQ_U64(res.len, 1);
        ASSERT_STREQ(res.items[0].typo, "recieve");

        ct_results_destroy(&res);
        ct_regex_scratch_destroy(scratch);
        ct_config_destroy(&cfg);
    }

    // 3. Embedded NUL in TOML quoted key must not spoof config keys via strcmp()
    {
        ct_config_t cfg;
        ASSERT_TRUE(ct_config_init(&cfg));
        const char toml[] = "[files]\n\"extend-exclude\0spoof\" = [\"*.c\"]\n";
        char err[256] = {0};
        ASSERT_TRUE(ct_config_parse_buf(&cfg, toml, sizeof(toml) - 1, err, sizeof(err)));
        ASSERT_EQ_U64(cfg.excludes.len, 0);
        ct_config_destroy(&cfg);
    }

    // 4. Embedded NUL past CT_BINARY_CHECK_BYTES (8192) with extend-ignore-re must not crash or OOB
    {
        ct_config_t cfg;
        ASSERT_TRUE(ct_config_init(&cfg));
        const char *toml = "[default]\nextend-ignore-re = [\"SKIP_.*\"]\n";
        char err[256] = {0};
        ASSERT_TRUE(ct_config_parse_buf(&cfg, toml, strlen(toml), err, sizeof(err)));

        size_t total = 8400;
        char *buf = (char *)malloc(total);
        ASSERT_TRUE(buf != nullptr);
        memset(buf, ' ', total);
        buf[8300] = '\0';
        memcpy(buf + 8301, "SKIP_teh\nrecieve\n", 17);

        ct_regex_scratch_t *scratch = ct_regex_scratch_create(&cfg);
        ct_opts_t opts = {.format = CT_FMT_BRIEF, .color = CT_COLOR_NEVER};
        ct_results_t res;
        ct_results_init(&res);
        ASSERT_TRUE(ct_scan_buffer(&cfg, &opts, scratch, "big.txt", 7, buf, total, &res, nullptr));
        ASSERT_EQ_U64(res.len, 1);
        ASSERT_STREQ(res.items[0].typo, "recieve");

        ct_results_destroy(&res);
        ct_regex_scratch_destroy(scratch);
        free(buf);
        ct_config_destroy(&cfg);
    }
}

static void test_simd_primitives_and_boundary_chunks(void) {
    // 1. Exhaustive ag_simd_memchr / ag_simd_find_lit / ag_simd_count_nl boundary tests (0..320B)
    char buf[350];
    memset(buf, 'a', sizeof(buf));
    for (size_t len = 0; len <= 300; ++len) {
        ASSERT_TRUE(ag_simd_memchr(buf, 'z', len) == nullptr);
        ASSERT_EQ_U64(ag_simd_count_nl(buf, len), 0);
        if (len > 0) {
            size_t pos = len - 1;
            buf[pos] = '\n';
            ASSERT_TRUE(ag_simd_memchr(buf, '\n', len) == buf + pos);
            ASSERT_EQ_U64(ag_simd_count_nl(buf, len), 1);
            buf[pos] = 'a';
        }
    }

    // Multiple newlines across 64B/128B/256B boundaries
    size_t expected_nl = 0;
    for (size_t i = 0; i < 300; ++i) {
        if (i % 13 == 0 || i == 63 || i == 64 || i == 127 || i == 128 || i == 255 || i == 256) {
            buf[i] = '\n';
            expected_nl++;
        } else {
            buf[i] = 'x';
        }
    }
    ASSERT_EQ_U64(ag_simd_count_nl(buf, 300), expected_nl);

    // ag_simd_find_lit at every offset across 0..200
    memset(buf, 'b', sizeof(buf));
    const char *lit = "needle";
    size_t lit_len = strlen(lit);
    ASSERT_TRUE(ag_simd_find_lit(buf, 200, lit, lit_len) == nullptr);
    for (size_t pos = 0; pos <= 194; pos += 7) {
        memcpy(buf + pos, lit, lit_len);
        const char *hit = ag_simd_find_lit(buf, 200, lit, lit_len);
        ASSERT_TRUE(hit == buf + pos);
        memset(buf + pos, 'b', lit_len);
    }

    // 2. Single-pass 64B SIMD scanner chunk-straddle & line-length boundary tests
    ct_config_t cfg;
    ASSERT_TRUE(ct_config_init(&cfg));
    ct_opts_t opts = {.format = CT_FMT_BRIEF, .color = CT_COLOR_NEVER};

    // Place typos straddling byte offsets 60..68 (pure lower, snake_case, camelCase, CRLF)
    ag_buf_t src;
    ag_buf_init(&src);
    for (int pad = 55; pad <= 68; ++pad) {
        for (int k = 0; k < pad; ++k) ASSERT_TRUE(ag_buf_append_ch(&src, ' '));
        ASSERT_TRUE(ag_buf_append_str(&src, "recieve my_paramter getSeperateValue\r\n"));
    }
    // Exact 2000-byte line with CRLF should be scanned; 2001-byte line should be skipped
    ASSERT_TRUE(ag_buf_append_str(&src, "teh "));
    for (int k = 0; k < 1996; ++k) ASSERT_TRUE(ag_buf_append_ch(&src, 'x'));
    ASSERT_TRUE(ag_buf_append_str(&src, "\r\n"));
    ASSERT_TRUE(ag_buf_append_str(&src, "teh "));
    for (int k = 0; k < 1997; ++k) ASSERT_TRUE(ag_buf_append_ch(&src, 'x'));
    ASSERT_TRUE(ag_buf_append_str(&src, "\n"));
    // Short tail (< 16 bytes) without trailing newline
    ASSERT_TRUE(ag_buf_append_str(&src, "recieved"));

    ct_results_t res;
    ct_results_init(&res);
    ASSERT_TRUE(ct_scan_buffer(&cfg, &opts, nullptr, "straddle.c", 10, src.data, src.len, &res,
                               nullptr));
    // 14 padded lines * 3 typos = 42, + 1 on 2000-byte line, + 0 on 2001-byte line, + 1 at EOF = 44
    ASSERT_EQ_U64(res.len, 44);
    ASSERT_STREQ(res.items[42].typo, "teh");
    ASSERT_EQ_U64(res.items[42].line_num, 15);
    ASSERT_STREQ(res.items[43].typo, "recieved");
    ASSERT_EQ_U64(res.items[43].line_num, 17);

    ct_results_destroy(&res);
    ag_buf_destroy(&src);
    ct_config_destroy(&cfg);
}

static void test_round3_security_and_guard_pages(void) {
    // 1. _typos.toml extend-ignore-re PCRE2 ReDoS bounded by match_limit/depth_limit
    {
        ct_config_t cfg;
        ASSERT_TRUE(ct_config_init(&cfg));
        const char *toml = "[default]\nextend-ignore-re = [\"(a+)+$\"]\n";
        char err[256] = {0};
        ASSERT_TRUE(ct_config_parse_buf(&cfg, toml, strlen(toml), err, sizeof(err)));
        ct_regex_scratch_t *sc = ct_regex_scratch_create(&cfg);
        ct_opts_t opts = {.format = CT_FMT_BRIEF, .color = CT_COLOR_NEVER};
        ct_results_t res;
        ct_results_init(&res);
        const char *subj = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaab teh\n";
        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        ASSERT_TRUE(ct_scan_buffer(&cfg, &opts, sc, "redos.txt", 9, subj, strlen(subj), &res,
                                   nullptr));
        clock_gettime(CLOCK_MONOTONIC, &t1);
        double ms = (double)(t1.tv_sec - t0.tv_sec) * 1000.0 +
                    (double)(t1.tv_nsec - t0.tv_nsec) / 1e6;
        ASSERT_TRUE(ms < 500.0);
        ASSERT_EQ_U64(res.len, 1);
        ASSERT_STREQ(res.items[0].typo, "teh");
        ct_results_destroy(&res);
        ct_regex_scratch_destroy(sc);
        ct_config_destroy(&cfg);
    }

    // 2. -w in-place write security: refuse symlink clobber & strip SUID/SGID/sticky bits
    {
        char tmpl[] = "/tmp/ctypos_r3_sec_XXXXXX";
        char *dir = mkdtemp(tmpl);
        ASSERT_TRUE(dir != nullptr);

        char target[PATH_MAX], linkp[PATH_MAX], suidp[PATH_MAX];
        snprintf(target, sizeof(target), "%s/target.txt", dir);
        snprintf(linkp, sizeof(linkp), "%s/link.txt", dir);
        snprintf(suidp, sizeof(suidp), "%s/suid.txt", dir);

        ASSERT_TRUE(write_str_file(target, "teh original target\n"));
        ASSERT_TRUE(symlink(target, linkp) == 0);

        ASSERT_TRUE(write_str_file(suidp, "teh suid file\n"));
        (void)chmod(suidp, 04644);

        ct_config_t cfg;
        ASSERT_TRUE(ct_config_init(&cfg));
        ct_opts_t opts = {.format = CT_FMT_LONG, .color = CT_COLOR_NEVER, .write_changes = true};

        // 2a. Explicit symlink passed to -w must NOT be clobbered and must report write_error
        {
            ct_results_t res;
            ct_results_init(&res);
            const char *paths[] = {linkp};
            ASSERT_TRUE(ct_scan_paths(&cfg, &opts, paths, 1, &res));
            ASSERT_TRUE(res.write_error);
            struct stat lst;
            ASSERT_TRUE(lstat(linkp, &lst) == 0 && S_ISLNK(lst.st_mode));
            ag_buf_t tb;
            ag_buf_init(&tb);
            ASSERT_TRUE(ag_read_file(target, &tb));
            ASSERT_TRUE(tb.len == 20 && memcmp(tb.data, "teh original target\n", 20) == 0);
            ag_buf_destroy(&tb);
            ct_results_destroy(&res);
        }

        // 2b. Regular file with SUID/sticky bits must be fixed with 07000 bits stripped
        {
            ct_results_t res;
            ct_results_init(&res);
            const char *paths[] = {suidp};
            ASSERT_TRUE(ct_scan_paths(&cfg, &opts, paths, 1, &res));
            ASSERT_TRUE(!res.write_error);
            struct stat st;
            ASSERT_TRUE(lstat(suidp, &st) == 0 && S_ISREG(st.st_mode));
            ASSERT_EQ_U64((uint64_t)(st.st_mode & 07000), 0);
            ASSERT_EQ_U64((uint64_t)(st.st_mode & 0777), 0644);
            ag_buf_t sb;
            ag_buf_init(&sb);
            ASSERT_TRUE(ag_read_file(suidp, &sb));
            ASSERT_TRUE(sb.len == 14 && memcmp(sb.data, "the suid file\n", 14) == 0);
            ag_buf_destroy(&sb);
            ct_results_destroy(&res);
        }

        ct_config_destroy(&cfg);
        unlink(linkp);
        unlink(target);
        unlink(suidp);
        rmdir(dir);
    }

    // 3. Hardware PROT_NONE guard-page SIMD over-read & under-read test (len = 0..130)
    {
        long ps_raw = sysconf(_SC_PAGESIZE);
        size_t ps = (ps_raw > 0) ? (size_t)ps_raw : 4096u;
        uint8_t *mem = (uint8_t *)mmap(nullptr, 3u * ps, PROT_READ | PROT_WRITE,
                                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        ASSERT_TRUE(mem != MAP_FAILED);
        ASSERT_TRUE(mprotect(mem, ps, PROT_NONE) == 0);
        ASSERT_TRUE(mprotect(mem + 2u * ps, ps, PROT_NONE) == 0);
        uint8_t *hi_guard = mem + 2u * ps;
        uint8_t *lo_edge = mem + ps;

        ct_config_t cfg;
        ASSERT_TRUE(ct_config_init(&cfg));
        ct_opts_t opts = {.format = CT_FMT_BRIEF, .color = CT_COLOR_NEVER, .write_changes = true};

        for (size_t len = 0; len <= 130; ++len) {
            for (int edge = 0; edge < 2; ++edge) {
                char *buf = (edge == 0) ? (char *)(hi_guard - len) : (char *)lo_edge;
                if (len > 0) memset(buf, 'a', len);
                ASSERT_TRUE(!ct_is_binary(buf, len));
                if (len > 0) {
                    buf[len - 1] = '\0';
                    ASSERT_TRUE(ct_is_binary(buf, len));
                    buf[len - 1] = 'a';
                }
                if (len >= 3) {
                    memset(buf, ' ', len);
                    memcpy(buf + len - 3, "teh", 3);
                }
                ct_results_t res;
                ct_results_init(&res);
                ag_buf_t fixed;
                ag_buf_init(&fixed);
                ASSERT_TRUE(ct_scan_buffer(&cfg, &opts, nullptr, "g.txt", 5, buf, len, &res,
                                           &fixed));
                if (len >= 3) {
                    ASSERT_EQ_U64(res.len, 1);
                }
                ag_buf_destroy(&fixed);
                ct_results_destroy(&res);
            }
        }
        ct_config_destroy(&cfg);
        munmap(mem, 3u * ps);
    }

    // 4. crate-ci/typos#745: acronym plurals (DELETEs, UUIDs, HTTPs, DELETEd) must NOT split
    //    into false-positive truncations like DELET + Es
    {
        ct_config_t cfg;
        ASSERT_TRUE(ct_config_init(&cfg));
        ct_opts_t opts = {.format = CT_FMT_BRIEF, .color = CT_COLOR_NEVER};
        ct_results_t res;
        ct_results_init(&res);

        const char *clean =
            "DELETEs UUIDs HTTPs DELETEd URLs APIs JSONs DELETEs_count myDELETEs\n";
        ASSERT_TRUE(ct_scan_buffer(&cfg, &opts, nullptr, "acronyms.txt", 12, clean, strlen(clean),
                                   &res, nullptr));
        ASSERT_EQ_U64(res.len, 0);
        ct_results_destroy(&res);

        // Normal acronym + PascalCase typo must still split and catch the typo!
        ct_results_init(&res);
        const char *dirty = "HTTPServerRecievedURL DELETEs\n";
        ASSERT_TRUE(ct_scan_buffer(&cfg, &opts, nullptr, "acronyms2.txt", 13, dirty, strlen(dirty),
                                   &res, nullptr));
        ASSERT_EQ_U64(res.len, 1);
        ASSERT_TRUE(res.items[0].typo_len == 8 && memcmp(res.items[0].typo, "Recieved", 8) == 0);
        ct_results_destroy(&res);
        ct_config_destroy(&cfg);
    }
}

static void test_inline_ignore_directives(void) {
    ct_config_t cfg;
    ASSERT_TRUE(ct_config_init(&cfg));
    ct_opts_t opts = {.format = CT_FMT_BRIEF, .color = CT_COLOR_NEVER, .diff_mode = true};

    const char *src =
        "int teh = 1; // typos:ignore\n"
        "int recieve = 2; # TYPOS:DISABLE-LINE\n"
        "// typos:ignore-next-line\n"
        "int seperate = 3;\n"
        "int paramter = 4;\n"
        "# SpellChecker:Disable-Next-Line\n"
        "int lenght = 5;\n"
        "/* typos:off */\n"
        "int occured = 6;\n"
        "int funtion = 7;\n"
        "/* typos:on */\n"
        "int configuartion = 8;\n"
        "/* Typos:Disable */ int teh2 = 9; /* Typos:Enable */ int bufer = 10;\n"
        "// my_typos:ignore\n"
        "int teh3 = 11; // typos:ignored\n"
        "// spellchecker:disable\n"
        "int recieve2 = 12;\n";

    ct_results_t res;
    ct_results_init(&res);
    ag_buf_t fixed;
    ag_buf_init(&fixed);

    ASSERT_TRUE(ct_scan_buffer(&cfg, &opts, nullptr, "inline.c", 8, src, strlen(src), &res, &fixed));

    // Only non-ignored typos: paramter (line 5), configuartion (line 12), bufer (line 13), teh3 (line 15)
    ASSERT_EQ_U64(res.len, 4);
    ASSERT_STREQ(res.items[0].typo, "paramter");
    ASSERT_EQ_U64(res.items[0].line_num, 5);
    ASSERT_STREQ(res.items[1].typo, "configuartion");
    ASSERT_EQ_U64(res.items[1].line_num, 12);
    ASSERT_STREQ(res.items[2].typo, "bufer");
    ASSERT_EQ_U64(res.items[2].line_num, 13);
    ASSERT_STREQ(res.items[3].typo, "teh");
    ASSERT_EQ_U64(res.items[3].line_num, 15);

    // Fixed buffer must NOT touch ignored lines, and MUST fix non-ignored lines
    ASSERT_TRUE(strstr(fixed.data, "int teh = 1; // typos:ignore\n") != nullptr);
    ASSERT_TRUE(strstr(fixed.data, "int recieve = 2; # TYPOS:DISABLE-LINE\n") != nullptr);
    ASSERT_TRUE(strstr(fixed.data, "int seperate = 3;\n") != nullptr);
    ASSERT_TRUE(strstr(fixed.data, "int parameter = 4;\n") != nullptr);
    ASSERT_TRUE(strstr(fixed.data, "int lenght = 5;\n") != nullptr);
    ASSERT_TRUE(strstr(fixed.data, "int occured = 6;\n") != nullptr);
    ASSERT_TRUE(strstr(fixed.data, "int configuration = 8;\n") != nullptr);
    ASSERT_TRUE(strstr(fixed.data, "/* Typos:Disable */ int teh2 = 9; /* Typos:Enable */ int buffer = 10;\n") != nullptr);
    ASSERT_TRUE(strstr(fixed.data, "int the3 = 11; // typos:ignored\n") != nullptr);
    ASSERT_TRUE(strstr(fixed.data, "int recieve2 = 12;\n") != nullptr);

    // Diff must only contain hunks for non-ignored lines
    ASSERT_TRUE(strstr(res.diff_buf.data, "paramter") != nullptr);
    ASSERT_TRUE(strstr(res.diff_buf.data, "seperate") == nullptr);
    ASSERT_TRUE(strstr(res.diff_buf.data, "occured") == nullptr);

    ag_buf_destroy(&fixed);
    ct_results_destroy(&res);

    // Trailing typos:ignore-next-line at EOF without a following line must not crash
    ct_results_init(&res);
    const char *eof_dir = "// typos:ignore-next-line";
    ASSERT_TRUE(ct_scan_buffer(&cfg, &opts, nullptr, "eof.c", 5, eof_dir, strlen(eof_dir), &res,
                               nullptr));
    ASSERT_EQ_U64(res.len, 0);
    ct_results_destroy(&res);

    // Guard-page test with inline directive strings against PROT_NONE pages
    {
        long ps_raw = sysconf(_SC_PAGESIZE);
        size_t ps = (ps_raw > 0) ? (size_t)ps_raw : 4096u;
        uint8_t *mem = (uint8_t *)mmap(nullptr, 3u * ps, PROT_READ | PROT_WRITE,
                                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        ASSERT_TRUE(mem != MAP_FAILED);
        ASSERT_TRUE(mprotect(mem, ps, PROT_NONE) == 0);
        ASSERT_TRUE(mprotect(mem + 2u * ps, ps, PROT_NONE) == 0);
        uint8_t *hi_guard = mem + 2u * ps;

        const char *tag = "teh // typos:ignore";
        size_t tlen = strlen(tag);
        for (size_t pad = 0; pad <= 80; ++pad) {
            size_t total = pad + tlen;
            char *buf = (char *)(hi_guard - total);
            memset(buf, ':', pad);
            memcpy(buf + pad, tag, tlen);
            ct_results_t gres;
            ct_results_init(&gres);
            ASSERT_TRUE(ct_scan_buffer(&cfg, &opts, nullptr, "gd.c", 4, buf, total, &gres, nullptr));
            ASSERT_EQ_U64(gres.len, 0);
            ct_results_destroy(&gres);
        }
        munmap(mem, 3u * ps);
    }

    ct_config_destroy(&cfg);
}

static void test_dot_config_and_sarif(void) {
    // 1. .config/typos.toml auto-discovery & precedence
    {
        char tmpdir[] = "/tmp/ctypos_dotcfg_XXXXXX";
        ASSERT_TRUE(mkdtemp(tmpdir) != nullptr);

        char p[PATH_MAX];
        snprintf(p, sizeof(p), "%s/.config", tmpdir);
        ASSERT_TRUE(mkdir(p, 0755) == 0);
        snprintf(p, sizeof(p), "%s/sub", tmpdir);
        ASSERT_TRUE(mkdir(p, 0755) == 0);
        snprintf(p, sizeof(p), "%s/.config/typos.toml", tmpdir);
        ASSERT_TRUE(write_str_file(p, "[default.extend-words]\nfuntion = \"funtion\"\n"));

        char nested_file[PATH_MAX];
        snprintf(nested_file, sizeof(nested_file), "%s/sub/nonexistent_virtual.c", tmpdir);

        ct_config_t cfg;
        ASSERT_TRUE(ct_config_init(&cfg));
        char err[256] = {0};
        ASSERT_TRUE(ct_config_discover_and_load(&cfg, nested_file, err, sizeof(err)));

        ct_opts_t opts = {.format = CT_FMT_SARIF, .color = CT_COLOR_ALWAYS};
        ct_results_t res;
        ct_results_init(&res);
        const char *src = "int funtion = 1; // Teh \"quoted\"\n";
        ASSERT_TRUE(ct_scan_buffer(&cfg, &opts, nullptr, "dir/a\"b\\c\tc.c", 13, src, strlen(src),
                                   &res, nullptr));
        ASSERT_EQ_U64(res.len, 1);
        ASSERT_STREQ(res.items[0].typo, "Teh");

        ag_buf_t sarif;
        ag_buf_init(&sarif);
        ASSERT_TRUE(ct_format_results(&res, &opts, &sarif));
        ASSERT_TRUE(strstr(sarif.data, "\"version\":\"2.1.0\"") != nullptr);
        ASSERT_TRUE(strstr(sarif.data, "\"name\":\"ctypos\"") != nullptr);
        ASSERT_TRUE(strstr(sarif.data, "\"ruleId\":\"typo\"") != nullptr);
        ASSERT_TRUE(strstr(sarif.data, "\"level\":\"warning\"") != nullptr);
        ASSERT_TRUE(strstr(sarif.data, "\"uri\":\"dir/a\\\"b\\\\c\\tc.c\"") != nullptr);
        ASSERT_TRUE(strstr(sarif.data, "\"startLine\":1,\"startColumn\":21,\"endColumn\":24") != nullptr);
        ASSERT_TRUE(strstr(sarif.data, "\x1b[") == nullptr);

        // Empty results still produce valid SARIF 2.1.0 with empty results array
        ct_results_t empty_res;
        ct_results_init(&empty_res);
        sarif.len = 0;
        ASSERT_TRUE(ct_format_results(&empty_res, &opts, &sarif));
        ASSERT_TRUE(strstr(sarif.data, "\"version\":\"2.1.0\"") != nullptr);
        ASSERT_TRUE(strstr(sarif.data, "\"results\":[]") != nullptr);

        ag_buf_destroy(&sarif);
        ct_results_destroy(&empty_res);
        ct_results_destroy(&res);
        ct_config_destroy(&cfg);
        rm_rf_tmp(tmpdir);
    }
}

int main(void) {
    RUN_TEST(test_builtin_dict_invariants);
    RUN_TEST(test_case_preservation);
    RUN_TEST(test_identifier_splitting);
    RUN_TEST(test_skip_binary_hex_url_uuid_base64_minified);
    RUN_TEST(test_typos_toml_config);
    RUN_TEST(test_output_formats);
    RUN_TEST(test_filesystem_walk_gitignore_write_and_cli_exit_codes);
    RUN_TEST(test_fuzz_regressions);
    RUN_TEST(test_simd_primitives_and_boundary_chunks);
    RUN_TEST(test_round3_security_and_guard_pages);
    RUN_TEST(test_inline_ignore_directives);
    RUN_TEST(test_dot_config_and_sarif);

    printf("ctypos_tests: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
