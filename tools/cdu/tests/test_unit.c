#include "cli.h"
#include "common.h"
#include "model.h"
#include "ncdu.h"
#include "report.h"
#include "scan.h"
#include "tui.h"

#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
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

static void test_glob_matcher(void) {
    CHECK(cdu_glob_match("*.o", 3, "foo.o", 5), "glob *.o match");
    CHECK(!cdu_glob_match("*.o", 3, "foo.c", 5), "glob *.o miss");
    CHECK(cdu_glob_match("target", 6, "target", 6), "glob literal");
    CHECK(!cdu_glob_match("target", 6, "targets", 7), "glob literal length mismatch");
    CHECK(cdu_glob_match("a?c[0-9]", 8, "abc7", 4), "glob ? and char class");
    CHECK(!cdu_glob_match("a?c[!0-9]", 9, "abc7", 4), "glob ! negated char class");
    CHECK(cdu_glob_match("a?c[^0-9]", 9, "abcx", 4), "glob ^ negated char class");
    CHECK(cdu_glob_match("[abc", 4, "[abc", 4), "glob unclosed [ matches literally");
    CHECK(cdu_glob_match("src/*.rs", 8, "src/main.rs", 11), "glob path with slash");

    // ReDoS-resistance check: pathological pattern must finish in linear time
    const char *evil_pat = "*a*a*a*a*a*a*a*a*a*b";
    const char *evil_str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    CHECK(!cdu_glob_match(evil_pat, strlen(evil_pat), evil_str, strlen(evil_str)),
          "glob ReDoS pattern returns false quickly");
}

static void test_size_and_block_parsers(void) {
    int64_t sz = 0;
    CHECK(cdu_parse_size("0", false, &sz) && sz == 0, "parse_size 0");
    CHECK(cdu_parse_size("4096", false, &sz) && sz == 4096, "parse_size 4096");
    CHECK(cdu_parse_size("10M", false, &sz) && sz == 10LL * 1024 * 1024, "parse_size 10M");
    CHECK(cdu_parse_size("1.5K", false, &sz) && sz == 1536, "parse_size 1.5K");
    CHECK(cdu_parse_size("2KB", false, &sz) && sz == 2000, "parse_size 2KB");
    CHECK(cdu_parse_size("2KiB", false, &sz) && sz == 2048, "parse_size 2KiB");
    CHECK(cdu_parse_size(" 4 MiB ", false, &sz) && sz == 4LL * 1024 * 1024,
          "parse_size whitespace");
    CHECK(cdu_parse_size("-5K", true, &sz) && sz == -5120, "parse_size -5K");
    CHECK(!cdu_parse_size("-5K", false, &sz), "parse_size rejects negative when disallowed");
    CHECK(!cdu_parse_size("-0", true, &sz), "parse_size rejects -0");
    CHECK(!cdu_parse_size("-0K", true, &sz), "parse_size rejects -0K");
    CHECK(!cdu_parse_size("", false, &sz), "parse_size rejects empty");
    CHECK(!cdu_parse_size("abc", false, &sz), "parse_size rejects garbage");
    CHECK(!cdu_parse_size("99999999999999999999E", false, &sz), "parse_size rejects overflow");

    uint64_t bs = 0;
    bool si = false;
    char suf = 0;
    CHECK(cdu_parse_block_size("1", &bs, &si, &suf) && bs == 1 && suf == '\0', "block_size 1");
    CHECK(cdu_parse_block_size("1M", &bs, &si, &suf) && bs == 1048576 && !si && suf == '\0',
          "block_size 1M");
    CHECK(cdu_parse_block_size("1MiB", &bs, &si, &suf) && bs == 1048576 && !si, "block_size 1MiB");
    CHECK(cdu_parse_block_size("1KB", &bs, &si, &suf) && bs == 1000 && si, "block_size 1KB");
    CHECK(cdu_parse_block_size("K", &bs, &si, &suf) && bs == 1024 && suf == '\0',
          "block_size bare K");
    CHECK(cdu_parse_block_size("KB", &bs, &si, &suf) && bs == 1000 && si && suf == '\0',
          "block_size bare KB");
    CHECK(cdu_parse_block_size("4096", &bs, &si, &suf) && bs == 4096, "block_size 4096");
    CHECK(!cdu_parse_block_size("0", &bs, &si, &suf), "block_size rejects 0");
    CHECK(!cdu_parse_block_size("1.5K", &bs, &si, &suf), "block_size rejects fractional");
    CHECK(!cdu_parse_block_size("xyz", &bs, &si, &suf), "block_size rejects garbage");
}

static void test_formatters_and_ext_extract(void) {
    char buf[64];

    // Binary ranked vs du compact formatting
    cdu_fmt_size(buf, sizeof(buf), 0, false, false);
    CHECK(strcmp(buf, "0 B") == 0, "fmt_size 0 B");
    cdu_fmt_size(buf, sizeof(buf), 1536, false, false);
    CHECK(strcmp(buf, "1.5 KiB") == 0, "fmt_size 1.5 KiB");
    cdu_fmt_size(buf, sizeof(buf), 1500, true, false);
    CHECK(strcmp(buf, "1.5 kB") == 0, "fmt_size 1.5 kB SI");

    cdu_fmt_size(buf, sizeof(buf), 0, false, true);
    CHECK(strcmp(buf, "0") == 0, "fmt_size du 0");
    cdu_fmt_size(buf, sizeof(buf), 1024, false, true);
    CHECK(strcmp(buf, "1.0K") == 0, "fmt_size du 1.0K");
    cdu_fmt_size(buf, sizeof(buf), 1000, true, true);
    CHECK(strcmp(buf, "1.0k") == 0, "fmt_size du SI 1.0k");

    // Extreme timestamps must never overflow or crash
    cdu_fmt_time(buf, sizeof(buf), 0);
    CHECK(strlen(buf) == 16 && buf[4] == '-' && buf[10] == ' ' && buf[13] == ':',
          "fmt_time epoch 0 format");
    cdu_fmt_time(buf, sizeof(buf), INT64_MIN);
    CHECK(strcmp(buf, "0000-00-00 00:00") == 0, "fmt_time INT64_MIN safe");
    cdu_fmt_time(buf, sizeof(buf), INT64_MAX);
    CHECK(strcmp(buf, "0000-00-00 00:00") == 0, "fmt_time INT64_MAX safe");

    // Extension extraction with numeric segment peeling and single-file dotted parents
    char ext[64];
    size_t n = cdu_extract_ext_lower("Main.RS", 7, false, ext, sizeof(ext));
    CHECK(n == 3 && memcmp(ext, ".rs", 3) == 0, "ext lowercases .RS -> .rs");
    n = cdu_extract_ext_lower("libfoo.so.1.2.3", 15, false, ext, sizeof(ext));
    CHECK(n == 3 && memcmp(ext, ".so", 3) == 0, "ext peels trailing numeric segments");
    n = cdu_extract_ext_lower("file.mp3", 8, false, ext, sizeof(ext));
    CHECK(n == 4 && memcmp(ext, ".mp3", 4) == 0, "ext keeps alphanumeric .mp3");
    n = cdu_extract_ext_lower(".gitignore", 10, false, ext, sizeof(ext));
    CHECK(n == 8 && memcmp(ext, "(no ext)", 8) == 0, "ext treats dotfile as (no ext)");
    n = cdu_extract_ext_lower("/tmp/dir.v1/README", 18, true, ext, sizeof(ext));
    CHECK(n == 8 && memcmp(ext, "(no ext)", 8) == 0, "ext strips dotted parent dir on root file");
}

static void test_cli_flags_and_conflicts(void) {
    cdu_config_t cfg;

    char *argv1[] = {"cdu", "-sh", "/tmp"};
    CHECK(cdu_cli_parse(3, argv1, &cfg) == 0, "parse -sh /tmp");
    CHECK(cfg.summarize && cfg.human && cfg.mode == CDU_MODE_DU_LINES, "-sh resolves to DU_LINES");
    CHECK(cdu_can_use_sum_fast(&cfg), "-sh uses sum_fast");
    cdu_config_destroy(&cfg);

    char *argv2[] = {"cdu", "-L", "-P", "-H", "."};
    CHECK(cdu_cli_parse(5, argv2, &cfg) == 0, "parse -L -P -H");
    CHECK(cfg.symlink_mode == CDU_SYMLINK_ARGS, "last of -L/-P/-H wins");
    cdu_config_destroy(&cfg);

    char *argv3[] = {"cdu", "--json", "--top", "0", "."};
    CHECK(cdu_cli_parse(5, argv3, &cfg) == 0, "parse --json --top 0");
    CHECK(cfg.mode == CDU_MODE_JSON && cfg.has_top && cfg.top_n == 0, "--top 0 preserved");
    cdu_config_destroy(&cfg);

    char *argv4[] = {"cdu", "-sB1", "."};
    CHECK(cdu_cli_parse(3, argv4, &cfg) == 0, "parse clustered -sB1");
    CHECK(cfg.summarize && cfg.has_block_size && cfg.block_size == 1 && !cfg.apparent,
          "-sB1 is allocated bytes block_size=1");
    cdu_config_destroy(&cfg);

    char *argv5[] = {"cdu", "-E==z", "--", "-V"};
    CHECK(cdu_cli_parse(4, argv5, &cfg) == 0, "parse -E==z -- -V");
    CHECK(cfg.exclude_count == 1 && strcmp(cfg.excludes[0], "=z") == 0, "-E==z strips leading =");
    CHECK(cfg.path_count == 1 && strcmp(cfg.paths[0], "-V") == 0 && !cfg.show_version,
          "-- passes -V as literal path");
    cdu_config_destroy(&cfg);

    char *argv6[] = {"cdu", "-S", "-s", "."};
    CHECK(cdu_cli_parse(4, argv6, &cfg) == 0, "parse -S -s");
    CHECK(!cdu_can_use_sum_fast(&cfg), "-S disables sum_fast");
    cdu_config_destroy(&cfg);

    char *argv7[] = {"cdu", "-k", "-d", "0", "."};
    CHECK(cdu_cli_parse(5, argv7, &cfg) == 0, "parse -k -d 0");
    CHECK(cdu_can_use_sum_fast(&cfg), "-d 0 du-lines uses sum_fast");
    cdu_config_destroy(&cfg);

    char *argv8[] = {"cdu", "--by-ext", "."};
    CHECK(cdu_cli_parse(3, argv8, &cfg) == 0, "parse --by-ext");
    CHECK(cfg.mode == CDU_MODE_BY_EXT && cfg.by_ext, "--by-ext alone selects BY_EXT mode");
    cdu_config_destroy(&cfg);

    // Mutually exclusive flag conflicts must exit 2
    char *c_km[] = {"cdu", "-k", "-m", "."};
    CHECK(cdu_cli_parse(4, c_km, &cfg) == 2, "-k -m conflict");
    cdu_config_destroy(&cfg);

    char *c_bk[] = {"cdu", "-b", "-k", "."};
    CHECK(cdu_cli_parse(4, c_bk, &cfg) == 2, "-b -k conflict");
    cdu_config_destroy(&cfg);

    char *c_Bh[] = {"cdu", "-B1", "-h", "."};
    CHECK(cdu_cli_parse(4, c_Bh, &cfg) == 2, "-B1 -h conflict");
    cdu_config_destroy(&cfg);

    char *c_sd[] = {"cdu", "-s", "-d", "1", "."};
    CHECK(cdu_cli_parse(5, c_sd, &cfg) == 2, "-s -d 1 conflict");
    cdu_config_destroy(&cfg);

    char *c_t0[] = {"cdu", "-t", "-0", "."};
    CHECK(cdu_cli_parse(4, c_t0, &cfg) == 2, "-t -0 rejected");
    cdu_config_destroy(&cfg);

    char *c_o2[] = {"cdu", "-o", "out.ncdu", "a", "b"};
    CHECK(cdu_cli_parse(5, c_o2, &cfg) == 2, "-o with two roots rejected");
    cdu_config_destroy(&cfg);
}

static void test_forest_lca_hardlinks_and_seeded_rollup(void) {
    cdu_forest_t f;
    cdu_forest_init(&f);
    uint32_t root = cdu_forest_add_node(&f, CDU_NO_NODE, "root", 4, CDU_NODE_DIR);
    f.nodes[root].flags |= CDU_NF_ROOT;
    f.nodes[root].dev = 1;
    f.nodes[root].ino = 100;
    cdu_forest_add_root(&f, root);

    uint32_t da = cdu_forest_add_node(&f, root, "a", 1, CDU_NODE_DIR);
    f.nodes[da].dev = 1;
    f.nodes[da].ino = 101;
    uint32_t da_sub = cdu_forest_add_node(&f, da, "sub", 3, CDU_NODE_DIR);
    f.nodes[da_sub].dev = 1;
    f.nodes[da_sub].ino = 103;
    uint32_t db = cdu_forest_add_node(&f, root, "b", 1, CDU_NODE_DIR);
    f.nodes[db].dev = 1;
    f.nodes[db].ino = 102;

    // Sibling-dir hardlink (a/x and b/y -> LCA is root)
    uint32_t f1 = cdu_forest_add_node(&f, da, "x", 1, CDU_NODE_FILE);
    f.nodes[f1].dev = 1;
    f.nodes[f1].ino = 500;
    f.nodes[f1].disk_bytes = 4096;
    f.nodes[f1].apparent_bytes = 1000;
    f.nodes[f1].flags |= CDU_NF_HARDLINK;

    uint32_t f2 = cdu_forest_add_node(&f, db, "y", 1, CDU_NODE_FILE);
    f.nodes[f2].dev = 1;
    f.nodes[f2].ino = 500;
    f.nodes[f2].disk_bytes = 4096;
    f.nodes[f2].apparent_bytes = 1000;
    f.nodes[f2].flags |= CDU_NF_HARDLINK;

    // Nested-dir hardlink (a/n1 and a/sub/n2 -> LCA is a)
    uint32_t n1 = cdu_forest_add_node(&f, da, "n1", 2, CDU_NODE_FILE);
    f.nodes[n1].dev = 1;
    f.nodes[n1].ino = 600;
    f.nodes[n1].disk_bytes = 8192;
    f.nodes[n1].apparent_bytes = 3000;
    f.nodes[n1].flags |= CDU_NF_HARDLINK;

    uint32_t n2 = cdu_forest_add_node(&f, da_sub, "n2", 2, CDU_NODE_FILE);
    f.nodes[n2].dev = 1;
    f.nodes[n2].ino = 600;
    f.nodes[n2].disk_bytes = 8192;
    f.nodes[n2].apparent_bytes = 3000;
    f.nodes[n2].flags |= CDU_NF_HARDLINK;

    // Pre-seeded collapsed bytes on b (simulating stream_summary non-stored nlink==1 files)
    f.nodes[db].flags |= CDU_NF_SEEDED;
    f.nodes[db].sub_disk_bytes = 16384;
    f.nodes[db].sub_apparent_bytes = 12000;
    f.nodes[db].sub_files = 3;
    f.nodes[db].sub_inodes = 3;

    f.trust_hardlink_flag = true;
    cdu_forest_finalize(&f, false);

    // Sibling hardlink (4096) charged to root LCA, NOT to a or b; nested (8192) charged to a!
    CHECK(f.nodes[da].sub_disk_bytes == 8192, "dir a charged nested hardlink, not sibling link");
    CHECK(f.nodes[da_sub].sub_disk_bytes == 0, "dir a/sub not charged for link shared with a");
    CHECK(f.nodes[db].sub_disk_bytes == 16384, "dir b keeps seeded bytes, not sibling hardlink");
    CHECK(f.nodes[root].sub_disk_bytes == 4096 + 8192 + 16384, "root sums all once");
    CHECK(f.nodes[root].sub_apparent_bytes == 1000 + 3000 + 12000, "root apparent sums all once");
    CHECK((f.nodes[f2].flags & CDU_NF_DUP_ZERO) != 0, "second sibling link marked DUP_ZERO");
    CHECK(f.nodes[f2].disk_bytes == 4096 && f.nodes[f2].apparent_bytes == 1000,
          "DUP_ZERO node preserves real disk/apparent bytes for ncdu -o export");

    // Re-finalize with count_links=true (no seeded bytes left since CDU_NF_SEEDED cleared)
    cdu_forest_finalize(&f, true);
    CHECK((f.nodes[f2].flags & CDU_NF_DUP_ZERO) == 0, "count_links clears DUP_ZERO");
    CHECK(f.nodes[root].sub_disk_bytes == 4096 * 2 + 8192 * 2,
          "count_links counts every hardlink name");
    cdu_forest_destroy(&f);
}

static void test_deep_tree_and_path_builder(void) {
    cdu_forest_t f;
    cdu_forest_init(&f);
    uint32_t cur = cdu_forest_add_node(&f, CDU_NO_NODE, "top", 3, CDU_NODE_DIR);
    f.nodes[cur].flags |= CDU_NF_ROOT;
    cdu_forest_add_root(&f, cur);

    // 200 levels deep -> exceeds 128-level stack chain in cdu_forest_build_path
    for (int i = 0; i < 200; ++i) {
        cur = cdu_forest_add_node(&f, cur, "d", 1, CDU_NODE_DIR);
    }
    uint32_t leaf = cdu_forest_add_node(&f, cur, "leaf.bin", 8, CDU_NODE_FILE);
    f.nodes[leaf].disk_bytes = 4096;
    f.nodes[leaf].apparent_bytes = 123;

    cdu_forest_finalize(&f, false);
    CHECK(f.nodes[f.roots[0]].sub_disk_bytes == 4096, "200-deep iterative rollup exact");
    CHECK(f.nodes[f.roots[0]].sub_dirs == 200, "200-deep subdir count exact");

    cdu_buf_t pbuf;
    cdu_buf_init(&pbuf);
    cdu_forest_build_path(&f, leaf, &pbuf);
    // "top" (3) + 200 * "/d" (400) + "/leaf.bin" (9) = 412
    CHECK(pbuf.len == 412, "deep path builder length exact across heap spill");
    CHECK(memcmp(pbuf.data, "top/d/", 6) == 0 && memcmp(pbuf.data + pbuf.len - 9, "/leaf.bin", 9) == 0,
          "deep path builder prefix and suffix exact");
    cdu_buf_destroy(&pbuf);
    cdu_forest_destroy(&f);
}

static void test_fuzz_regressions(void) {
    // 1. Out-of-range parent index in cdu_forest_add_node must not leave dangling parent OOB
    {
        cdu_forest_t f;
        cdu_forest_init(&f);
        uint32_t bad_root = cdu_forest_add_node(&f, 9999u, "orphan", 6, CDU_NODE_FILE);
        CHECK(bad_root == 0, "out-of-range parent normalized to root");
        CHECK(f.nodes[bad_root].parent == CDU_NO_NODE, "orphan parent normalized to CDU_NO_NODE");
        cdu_buf_t pbuf;
        cdu_buf_init(&pbuf);
        cdu_forest_build_path(&f, bad_root, &pbuf);
        CHECK(pbuf.len == 6 && memcmp(pbuf.data, "orphan", 6) == 0, "orphan build_path safe");
        cdu_buf_destroy(&pbuf);
        cdu_forest_destroy(&f);
    }

    // 2. Malformed & extreme ncdu JSON import cases (negative whitespace, deep nesting, uint64 max)
    char tmp_path[128];
    snprintf(tmp_path, sizeof(tmp_path), "/tmp/cdu_fuzz_reg_%ld.json", (long)getpid());

    // 2a. Reject invalid "- 42" negative integer with space after '-'
    {
        FILE *fp = fopen(tmp_path, "wb");
        CHECK(fp != nullptr, "open temp ncdu json 2a");
        if (fp != nullptr) {
            fputs("[1,0,{},[{\"name\":\"/r\",\"mtime\":- 42}]]", fp);
            fclose(fp);
            cdu_forest_t f;
            cdu_forest_init(&f);
            CHECK(cdu_ncdu_import(tmp_path, &f, false) != 0, "reject '- 42' in ncdu mtime");
            cdu_forest_destroy(&f);
        }
    }

    // 2b. Reject excessive nesting (> NCDU_MAX_NESTING = 8192) iteratively without stack overflow
    {
        FILE *fp = fopen(tmp_path, "wb");
        CHECK(fp != nullptr, "open temp ncdu json 2b");
        if (fp != nullptr) {
            fputs("[1,0,{},", fp);
            for (int i = 0; i < 8300; ++i) {
                fputs("[{\"name\":\"d\"},", fp);
            }
            fputs("{\"name\":\"f\"}", fp);
            for (int i = 0; i < 8300; ++i) {
                fputc(']', fp);
            }
            fputc(']', fp);
            fclose(fp);
            cdu_forest_t f;
            cdu_forest_init(&f);
            CHECK(cdu_ncdu_import(tmp_path, &f, false) != 0, "reject >8192 ncdu nesting cleanly");
            cdu_forest_destroy(&f);
        }
    }

    // 2c. Extreme UINT64_MAX sizes, INT64_MIN/MAX mtimes, lone surrogates & raw non-UTF-8 bytes
    {
        FILE *fp = fopen(tmp_path, "wb");
        CHECK(fp != nullptr, "open temp ncdu json 2c");
        if (fp != nullptr) {
            const char doc[] =
                "[1,0,{},[{\"name\":\"/r\\uD800\\u0041\\uDC00\",\"dev\":1},"
                "{\"name\":\"a\",\"asize\":18446744073709551615,\"dsize\":18446744073709551615,"
                "\"mtime\":-9223372036854775808},"
                "{\"name\":\"b\",\"asize\":18446744073709551615,\"dsize\":18446744073709551615,"
                "\"mtime\":9223372036854775807}]]";
            fwrite(doc, 1, sizeof(doc) - 1, fp);
            fclose(fp);
            cdu_forest_t f;
            cdu_forest_init(&f);
            CHECK(cdu_ncdu_import(tmp_path, &f, false) == 0, "import extreme ncdu sizes cleanly");
            CHECK(f.root_count == 1 && f.nodes[f.roots[0]].sub_disk_bytes == UINT64_MAX,
                  "saturating rollup on UINT64_MAX ncdu entries");
            cdu_forest_destroy(&f);
        }
    }

    (void)unlink(tmp_path);
}

static void test_round4_json_top0_and_ncdu_null_names(void) {
    // 1. --json --by-ext --top 0 must emit empty by_ext array (not 1 item)
    cdu_forest_t f;
    cdu_forest_init(&f);
    uint32_t r = cdu_forest_add_node(&f, CDU_NO_NODE, "root", 4, CDU_NODE_DIR);
    CHECK(r != CDU_NO_NODE && cdu_forest_add_root(&f, r), "add root for top0 json test");
    uint32_t c1 = cdu_forest_add_node(&f, r, "a.txt", 5, CDU_NODE_FILE);
    uint32_t c2 = cdu_forest_add_node(&f, r, "b.log", 5, CDU_NODE_FILE);
    CHECK(c1 != CDU_NO_NODE && c2 != CDU_NO_NODE, "add child files");
    f.nodes[c1].disk_bytes = 4096;
    f.nodes[c1].apparent_bytes = 100;
    f.nodes[c2].disk_bytes = 8192;
    f.nodes[c2].apparent_bytes = 200;
    cdu_forest_finalize(&f, false);

    cdu_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.mode = CDU_MODE_JSON;
    cfg.json = true;
    cfg.by_ext = true;
    cfg.has_top = true;
    cfg.top_n = 0;

    int pfd[2];
    CHECK(pipe(pfd) == 0, "create capture pipe for cdu report_json");
    if (pfd[0] >= 0) {
        int saved_out = dup(STDOUT_FILENO);
        CHECK(saved_out >= 0, "dup stdout");
        if (saved_out >= 0) {
            (void)dup2(pfd[1], STDOUT_FILENO);
            int rc = cdu_report_forest(&cfg, &f);
            (void)dup2(saved_out, STDOUT_FILENO);
            close(saved_out);
            close(pfd[1]);
            CHECK(rc == 0, "cdu_report_forest JSON --by-ext --top 0 rc==0");

            char buf[2048];
            ssize_t n = read(pfd[0], buf, sizeof(buf) - 1);
            close(pfd[0]);
            if (n < 0) n = 0;
            buf[n] = '\0';
            CHECK(strstr(buf, "\"entries\":[]") != nullptr, "--top 0 emits empty entries");
            CHECK(strstr(buf, "\"by_ext\":[]") != nullptr, "--top 0 emits empty by_ext");
        } else {
            close(pfd[0]);
            close(pfd[1]);
        }
    }

    // 2. cdu_ncdu_export must not perform nullptr + offset UB when f.names == nullptr
    cdu_forest_t null_names;
    cdu_forest_init(&null_names);
    null_names.nodes = (cdu_node_t *)calloc(1, sizeof(cdu_node_t));
    null_names.roots = (uint32_t *)calloc(1, sizeof(uint32_t));
    if (null_names.nodes != nullptr && null_names.roots != nullptr) {
        null_names.node_count = 1;
        null_names.node_cap = 1;
        null_names.root_count = 1;
        null_names.root_cap = 1;
        null_names.nodes[0].parent = CDU_NO_NODE;
        null_names.nodes[0].first_child = CDU_NO_NODE;
        null_names.nodes[0].next_sibling = CDU_NO_NODE;
        null_names.nodes[0].kind = CDU_NODE_DIR;
        null_names.nodes[0].name_off = 4;
        null_names.nodes[0].name_len = 0;
        CHECK(cdu_ncdu_export(&cfg, &null_names, "/dev/null") == 0,
              "cdu_ncdu_export handles null names safely");
    }
    cdu_forest_destroy(&null_names);
    cdu_forest_destroy(&f);
}

static void test_round5_upstream_regressions(void) {
    // 1. dundee/gdu#873: validate export destination path before scan (reject EISDIR / missing parent)
    {
        CHECK(cdu_ncdu_validate_export_path("-") == 0, "stdout '-' export path valid");
        CHECK(cdu_ncdu_validate_export_path("/tmp") != 0, "existing directory rejected (EISDIR)");
        CHECK(cdu_ncdu_validate_export_path("/tmp/cdu_no_such_dir_xyz/") != 0,
              "trailing slash rejected (EISDIR)");
        CHECK(cdu_ncdu_validate_export_path("/nonexistent_cdu_parent_xyz/out.json") != 0,
              "nonexistent parent rejected");
        CHECK(cdu_ncdu_validate_export_path("") != 0, "empty export path rejected");
        CHECK(cdu_ncdu_validate_export_path("/dev/null") == 0, "/dev/null export path valid");
    }

    // 2. dundee/gdu#890: deleting counted hardlink in memory promotes surviving CDU_NF_DUP_ZERO sibling
    {
        // Case A: same-directory 2-way hardlink
        cdu_forest_t f;
        cdu_forest_init(&f);
        uint32_t root = cdu_forest_add_node(&f, CDU_NO_NODE, "root", 4, CDU_NODE_DIR);
        CHECK(root != CDU_NO_NODE && cdu_forest_add_root(&f, root), "add root");
        uint32_t h1 = cdu_forest_add_node(&f, root, "a_link1", 7, CDU_NODE_FILE);
        uint32_t h2 = cdu_forest_add_node(&f, root, "b_link2", 7, CDU_NODE_FILE);
        f.nodes[h1].dev = 7;
        f.nodes[h1].ino = 1001;
        f.nodes[h1].disk_bytes = 4096;
        f.nodes[h1].apparent_bytes = 500;
        f.nodes[h1].flags |= CDU_NF_HARDLINK;
        f.nodes[h2].dev = 7;
        f.nodes[h2].ino = 1001;
        f.nodes[h2].disk_bytes = 4096;
        f.nodes[h2].apparent_bytes = 500;
        f.nodes[h2].flags |= CDU_NF_HARDLINK;
        cdu_forest_finalize(&f, false);

        CHECK((f.nodes[h1].flags & CDU_NF_DUP_ZERO) == 0, "h1 initially counted");
        CHECK((f.nodes[h2].flags & CDU_NF_DUP_ZERO) != 0, "h2 initially dup-zero");
        CHECK(f.nodes[root].sub_disk_bytes == 4096, "root initially 4096");

        cdu_forest_remove_node(&f, h1);
        CHECK((f.nodes[h2].flags & CDU_NF_DUP_ZERO) == 0, "h2 promoted after deleting h1");
        CHECK(f.nodes[root].sub_disk_bytes == 4096, "root preserves 4096 disk bytes");
        CHECK(f.nodes[root].sub_apparent_bytes == 500, "root preserves 500 apparent bytes");
        CHECK(f.nodes[root].sub_files == 1, "root has 1 remaining file");
        cdu_forest_destroy(&f);

        // Case B: cross-directory 2-way hardlink with another file in dirA
        cdu_forest_t f2;
        cdu_forest_init(&f2);
        uint32_t r2 = cdu_forest_add_node(&f2, CDU_NO_NODE, "root2", 5, CDU_NODE_DIR);
        CHECK(r2 != CDU_NO_NODE && cdu_forest_add_root(&f2, r2), "add root2");
        uint32_t dirA = cdu_forest_add_node(&f2, r2, "dirA", 4, CDU_NODE_DIR);
        uint32_t dirB = cdu_forest_add_node(&f2, r2, "dirB", 4, CDU_NODE_DIR);
        uint32_t other = cdu_forest_add_node(&f2, dirA, "other.bin", 9, CDU_NODE_FILE);
        uint32_t x1 = cdu_forest_add_node(&f2, dirA, "link1", 5, CDU_NODE_FILE);
        uint32_t x2 = cdu_forest_add_node(&f2, dirB, "link2", 5, CDU_NODE_FILE);
        f2.nodes[other].dev = 7;
        f2.nodes[other].ino = 2001;
        f2.nodes[other].disk_bytes = 4096;
        f2.nodes[other].apparent_bytes = 100;
        f2.nodes[x1].dev = 7;
        f2.nodes[x1].ino = 2002;
        f2.nodes[x1].disk_bytes = 8192;
        f2.nodes[x1].apparent_bytes = 900;
        f2.nodes[x1].flags |= CDU_NF_HARDLINK;
        f2.nodes[x2].dev = 7;
        f2.nodes[x2].ino = 2002;
        f2.nodes[x2].disk_bytes = 8192;
        f2.nodes[x2].apparent_bytes = 900;
        f2.nodes[x2].flags |= CDU_NF_HARDLINK;
        cdu_forest_finalize(&f2, false);

        CHECK(f2.nodes[r2].sub_disk_bytes == 12288, "cross-dir root initially 12288");
        CHECK(f2.nodes[dirA].sub_disk_bytes == 4096, "dirA initially 4096 (other only)");
        CHECK(f2.nodes[dirB].sub_disk_bytes == 0, "dirB initially 0");

        cdu_forest_remove_node(&f2, x1);
        CHECK((f2.nodes[x2].flags & CDU_NF_DUP_ZERO) == 0, "cross-dir x2 promoted");
        CHECK(f2.nodes[dirA].sub_disk_bytes == 4096, "dirA retains other.bin 4096");
        CHECK(f2.nodes[dirB].sub_disk_bytes == 8192, "dirB now owns link2 8192");
        CHECK(f2.nodes[r2].sub_disk_bytes == 12288, "root retains 12288");
        CHECK(f2.nodes[r2].sub_apparent_bytes == 1000, "root retains 1000 apparent");
        cdu_forest_destroy(&f2);
    }

    // 3. ncdu 4 GiB name arena guard (names_len + name_len + 1 > UINT32_MAX rejected cleanly)
    {
        cdu_forest_t fg;
        cdu_forest_init(&fg);
        fg.names_len = (size_t)UINT32_MAX - 2u;
        fg.names_cap = (size_t)UINT32_MAX;
        uint32_t bad = cdu_forest_add_node(&fg, CDU_NO_NODE, "abcd", 4, CDU_NODE_FILE);
        CHECK(bad == CDU_NO_NODE, "name arena overflow past UINT32_MAX rejected");
        fg.names_len = 0;
        fg.names_cap = 0;
        cdu_forest_destroy(&fg);
    }
}

static void test_wishlist_features(void) {
    // 1. CLI parsing for --shared-blocks & --exclude-firmlinks
    {
        cdu_config_t cfg;
        char *a1[] = {"cdu", "--shared-blocks", "--exclude-firmlinks", "-s", ".", nullptr};
        CHECK(cdu_cli_parse(5, a1, &cfg) == 0, "parse --shared-blocks and --exclude-firmlinks");
        CHECK(cfg.shared_blocks && cfg.exclude_firmlinks && !cfg.one_fs,
              "--exclude-firmlinks is independent of -x/--one-file-system");
        cdu_config_destroy(&cfg);

        char *bad1[] = {"cdu", "--shared-blocks=1", ".", nullptr};
        CHECK(cdu_cli_parse(3, bad1, &cfg) == 2, "--shared-blocks rejects value");
        cdu_config_destroy(&cfg);

        char *bad2[] = {"cdu", "--exclude-firmlinks=1", ".", nullptr};
        CHECK(cdu_cli_parse(3, bad2, &cfg) == 2, "--exclude-firmlinks rejects value");
        cdu_config_destroy(&cfg);
    }

    // 2. TUI Trash helper (cdu_tui_trash_entry) with temp HOME:
    //    missing trash rejected, atomic move, collision-safe name-2/name-3, forest updated.
    {
        char tmp_tpl[] = "/tmp/cdu_trash_unit_XXXXXX";
        char *tmp_root = mkdtemp(tmp_tpl);
        CHECK(tmp_root != nullptr, "mkdtemp for trash unit test");
        if (tmp_root != nullptr) {
            char fake_home[PATH_MAX];
            char work_dir[PATH_MAX];
            char trash_dir[PATH_MAX];
            snprintf(fake_home, sizeof(fake_home), "%s/home", tmp_root);
            snprintf(work_dir, sizeof(work_dir), "%s/work", tmp_root);
            CHECK(mkdir(fake_home, 0755) == 0, "mkdir fake_home");
            CHECK(mkdir(work_dir, 0755) == 0, "mkdir work_dir");

#if defined(__APPLE__)
            snprintf(trash_dir, sizeof(trash_dir), "%s/.Trash", fake_home);
#else
            char local_dir[PATH_MAX];
            char share_dir[PATH_MAX];
            char xdg_trash[PATH_MAX];
            snprintf(local_dir, sizeof(local_dir), "%s/.local", fake_home);
            snprintf(share_dir, sizeof(share_dir), "%s/.local/share", fake_home);
            snprintf(xdg_trash, sizeof(xdg_trash), "%s/.local/share/Trash", fake_home);
            snprintf(trash_dir, sizeof(trash_dir), "%s/.local/share/Trash/files", fake_home);
#endif

            // Save & override HOME (and clear XDG_DATA_HOME)
            const char *old_home = getenv("HOME");
            char *saved_home = old_home != nullptr ? strdup(old_home) : nullptr;
            const char *old_xdg = getenv("XDG_DATA_HOME");
            char *saved_xdg = old_xdg != nullptr ? strdup(old_xdg) : nullptr;
            setenv("HOME", fake_home, 1);
            unsetenv("XDG_DATA_HOME");

            // Create work/item.txt and work/subdir/nested.txt
            char p1[PATH_MAX], p_sub[PATH_MAX], p_sub_file[PATH_MAX];
            snprintf(p1, sizeof(p1), "%s/item.txt", work_dir);
            snprintf(p_sub, sizeof(p_sub), "%s/subdir", work_dir);
            snprintf(p_sub_file, sizeof(p_sub_file), "%s/subdir/nested.txt", work_dir);
            int fd1 = open(p1, O_CREAT | O_WRONLY | O_TRUNC, 0644);
            CHECK(fd1 >= 0, "create item.txt");
            if (fd1 >= 0) {
                (void)write(fd1, "hello1", 6);
                close(fd1);
            }
            CHECK(mkdir(p_sub, 0755) == 0, "mkdir subdir");
            int fd2 = open(p_sub_file, O_CREAT | O_WRONLY | O_TRUNC, 0644);
            CHECK(fd2 >= 0, "create nested.txt");
            if (fd2 >= 0) {
                (void)write(fd2, "nested", 6);
                close(fd2);
            }

            cdu_config_t cfg;
            memset(&cfg, 0, sizeof(cfg));
            cfg.symlink_mode = CDU_SYMLINK_NONE;

            cdu_forest_t f;
            cdu_forest_init(&f);
            uint32_t root = cdu_forest_add_node(&f, CDU_NO_NODE, work_dir, strlen(work_dir),
                                                CDU_NODE_DIR);
            CHECK(root != CDU_NO_NODE && cdu_forest_add_root(&f, root), "add work root");
            f.nodes[root].flags |= CDU_NF_ROOT;
            uint32_t n_item = cdu_forest_add_node(&f, root, "item.txt", 8, CDU_NODE_FILE);
            f.nodes[n_item].disk_bytes = 4096;
            f.nodes[n_item].apparent_bytes = 6;
            uint32_t n_sub = cdu_forest_add_node(&f, root, "subdir", 6, CDU_NODE_DIR);
            uint32_t n_nested = cdu_forest_add_node(&f, n_sub, "nested.txt", 10, CDU_NODE_FILE);
            f.nodes[n_nested].disk_bytes = 4096;
            f.nodes[n_nested].apparent_bytes = 6;
            cdu_forest_finalize(&f, false);

            char err[160] = "";
            // 2a. Refuses trashing root
            CHECK(cdu_tui_trash_entry(&cfg, &f, root, err, sizeof(err)) != 0,
                  "refuses trashing root");

            // 2b. Missing trash directory is rejected cleanly without modifying disk or forest
            CHECK(cdu_tui_trash_entry(&cfg, &f, n_item, err, sizeof(err)) != 0,
                  "rejects missing trash dir");
            CHECK(strstr(err, "trash unavailable") != nullptr, "missing trash error message");
            struct stat st;
            CHECK(lstat(p1, &st) == 0, "item.txt still present after missing trash");
            CHECK(f.nodes[root].sub_files == 2, "forest unchanged after missing trash");

            // Create trash directory now
#if !defined(__APPLE__)
            CHECK(mkdir(local_dir, 0755) == 0 && mkdir(share_dir, 0755) == 0 &&
                      mkdir(xdg_trash, 0755) == 0,
                  "mkdir XDG Trash parent dirs");
#endif
            CHECK(mkdir(trash_dir, 0755) == 0, "mkdir trash_dir");

            // 2c. Move item.txt to Trash -> <trash>/item.txt + forest updated
            CHECK(cdu_tui_trash_entry(&cfg, &f, n_item, err, sizeof(err)) == 0,
                  "trash item.txt succeeds");
            CHECK(lstat(p1, &st) != 0, "item.txt removed from work_dir");
            char tr1[PATH_MAX], tr2[PATH_MAX], tr3[PATH_MAX], tr_sub[PATH_MAX];
            snprintf(tr1, sizeof(tr1), "%s/item.txt", trash_dir);
            snprintf(tr2, sizeof(tr2), "%s/item.txt-2", trash_dir);
            snprintf(tr3, sizeof(tr3), "%s/item.txt-3", trash_dir);
            snprintf(tr_sub, sizeof(tr_sub), "%s/subdir", trash_dir);
            CHECK(lstat(tr1, &st) == 0, "item.txt exists in Trash");
            CHECK(f.nodes[root].sub_files == 1 && f.nodes[root].sub_disk_bytes == 4096,
                  "forest totals updated after trash");

            // 2d. Collision-safe suffixes: name-2 and name-3
            for (int k = 2; k <= 3; ++k) {
                int fd = open(p1, O_CREAT | O_WRONLY | O_TRUNC, 0644);
                CHECK(fd >= 0, "recreate colliding item.txt");
                if (fd >= 0) {
                    (void)write(fd, "again", 5);
                    close(fd);
                }
                uint32_t nk = cdu_forest_add_node(&f, root, "item.txt", 8, CDU_NODE_FILE);
                f.nodes[nk].disk_bytes = 4096;
                f.nodes[nk].apparent_bytes = 5;
                CHECK(cdu_tui_trash_entry(&cfg, &f, nk, err, sizeof(err)) == 0,
                      "trash colliding item.txt succeeds");
            }
            CHECK(lstat(tr2, &st) == 0, "collision created item.txt-2");
            CHECK(lstat(tr3, &st) == 0, "collision created item.txt-3");

            // 2e. Move directory subdir/ to Trash atomically
            CHECK(cdu_tui_trash_entry(&cfg, &f, n_sub, err, sizeof(err)) == 0,
                  "trash subdir succeeds");
            CHECK(lstat(p_sub, &st) != 0, "subdir removed from work_dir");
            CHECK(lstat(tr_sub, &st) == 0 && S_ISDIR(st.st_mode), "subdir moved into Trash");
            CHECK(f.nodes[root].sub_files == 0 && f.nodes[root].sub_dirs == 0,
                  "forest emptied after trashing subdir");

            cdu_forest_destroy(&f);

            // Restore env and clean up temp dir
            if (saved_home != nullptr) {
                setenv("HOME", saved_home, 1);
                free(saved_home);
            } else {
                unsetenv("HOME");
            }
            if (saved_xdg != nullptr) {
                setenv("XDG_DATA_HOME", saved_xdg, 1);
                free(saved_xdg);
            }

            char tr_sub_nested[PATH_MAX];
            snprintf(tr_sub_nested, sizeof(tr_sub_nested), "%s/subdir/nested.txt", trash_dir);
            (void)unlink(tr1);
            (void)unlink(tr2);
            (void)unlink(tr3);
            (void)unlink(tr_sub_nested);
            (void)rmdir(tr_sub);
            (void)rmdir(trash_dir);
#if !defined(__APPLE__)
            (void)rmdir(xdg_trash);
            (void)rmdir(share_dir);
            (void)rmdir(local_dir);
#endif
            (void)rmdir(fake_home);
            (void)rmdir(work_dir);
            (void)rmdir(tmp_root);
        }
    }
}

int main(void) {
    test_glob_matcher();
    test_size_and_block_parsers();
    test_formatters_and_ext_extract();
    test_cli_flags_and_conflicts();
    test_forest_lca_hardlinks_and_seeded_rollup();
    test_deep_tree_and_path_builder();
    test_fuzz_regressions();
    test_round4_json_top0_and_ncdu_null_names();
    test_round5_upstream_regressions();
    test_wishlist_features();
    printf("cdu unit tests: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
