#include "cwt.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <unistd.h>

static int g_passed = 0;
static int g_failed = 0;

#define ASSERT_TRUE(cond)                                                                          \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            fprintf(stderr, "FAIL %s:%d: expected true: %s\n", __FILE__, __LINE__, #cond);         \
            g_failed++;                                                                            \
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
            g_failed++;                                                                            \
            return;                                                                                \
        }                                                                                          \
    } while (0)

#define ASSERT_STREQ(a, b)                                                                         \
    do {                                                                                           \
        const char *_a = (a);                                                                      \
        const char *_b = (b);                                                                      \
        if (_a == nullptr || _b == nullptr || strcmp(_a, _b) != 0) {                               \
            fprintf(stderr, "FAIL %s:%d: '%s' != '%s'\n", __FILE__, __LINE__,                      \
                    _a ? _a : "(null)", _b ? _b : "(null)");                                       \
            g_failed++;                                                                            \
            return;                                                                                \
        }                                                                                          \
    } while (0)

static bool run_cmd(const char *cmd) {
    int rc = system(cmd);
    return rc != -1 && WIFEXITED(rc) && WEXITSTATUS(rc) == 0;
}

static bool run_cmd_capture(const char *cmd, char *out, size_t cap) {
    FILE *fp = popen(cmd, "r");
    if (fp == nullptr) {
        return false;
    }
    size_t len = fread(out, 1, cap - 1, fp);
    out[len] = '\0';
    int rc = pclose(fp);
    while (len > 0 && (out[len - 1] == '\n' || out[len - 1] == '\r')) {
        out[--len] = '\0';
    }
    return rc != -1 && WIFEXITED(rc) && WEXITSTATUS(rc) == 0;
}

static bool write_text_file(const char *path, const char *content) {
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) {
        return false;
    }
    size_t len = strlen(content);
    bool ok = ag_write_all_fd(fd, content, len);
    close(fd);
    return ok;
}

static bool write_sized_file(const char *path, size_t nbytes) {
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) {
        return false;
    }
    char block[4096];
    memset(block, 'A', sizeof(block));
    size_t rem = nbytes;
    while (rem > 0) {
        size_t chunk = rem < sizeof(block) ? rem : sizeof(block);
        if (!ag_write_all_fd(fd, block, chunk)) {
            close(fd);
            return false;
        }
        rem -= chunk;
    }
    close(fd);
    return true;
}

static bool set_file_mtime(const char *path, int64_t sec) {
    struct timeval tv[2];
    tv[0].tv_sec = (time_t)sec;
    tv[0].tv_usec = 0;
    tv[1].tv_sec = (time_t)sec;
    tv[1].tv_usec = 0;
    return utimes(path, tv) == 0;
}

static void rm_rf(const char *dir) {
    char cmd[CWT_MAX_PATH + 32];
    snprintf(cmd, sizeof(cmd), "rm -rf '%s'", dir);
    (void)run_cmd(cmd);
}

static cwt_config_t default_cfg(void) {
    cwt_config_t cfg = {
        .glob_pattern = nullptr,
        .sort_by = CWT_SORT_NAME,
        .threads = 4,
        .worktrees_mode = false,
        .check_untracked = false,
        .check_ahead_behind = false,
        .calc_target_size = false,
        .calc_full_size = false,
        .dirty_only = false,
        .json_output = false,
    };
    return cfg;
}

static void test_path_normalize(void) {
    char out[256];
    ASSERT_TRUE(cwt_path_normalize("/a/b/../c/./d//", out, sizeof(out)));
    ASSERT_STREQ(out, "/a/c/d");

    ASSERT_TRUE(cwt_path_join_normalize("/repo/.git/worktrees/wt1", "../..", out, sizeof(out)));
    ASSERT_STREQ(out, "/repo/.git");

    ASSERT_TRUE(cwt_path_join_normalize("/base/dir", "/abs/path", out, sizeof(out)));
    ASSERT_STREQ(out, "/abs/path");

    g_passed++;
}

static void test_git_repo_worktrees_and_index_versions(const char *root) {
    char main_repo[CWT_MAX_PATH];
    char wt_feat[CWT_MAX_PATH];
    char wt_detach[CWT_MAX_PATH];
    char wt_v4[CWT_MAX_PATH];
    snprintf(main_repo, sizeof(main_repo), "%s/repo.main", root);
    snprintf(wt_feat, sizeof(wt_feat), "%s/repo.feat", root);
    snprintf(wt_detach, sizeof(wt_detach), "%s/repo.detach", root);
    snprintf(wt_v4, sizeof(wt_v4), "%s/repo.v4", root);

    char cmd[CWT_MAX_PATH * 3];
    snprintf(cmd, sizeof(cmd),
             "git init -q -b main '%s' && "
             "git -C '%s' config user.email test@example.com && "
             "git -C '%s' config user.name Tester",
             main_repo, main_repo, main_repo);
    ASSERT_TRUE(run_cmd(cmd));

    // Create tracked files including nested directory & .gitignore
    char fpath[CWT_MAX_PATH];
    snprintf(fpath, sizeof(fpath), "%s/src", main_repo);
    ASSERT_TRUE(mkdir(fpath, 0755) == 0);
    snprintf(fpath, sizeof(fpath), "%s/src/alpha.c", main_repo);
    ASSERT_TRUE(write_text_file(fpath, "int alpha(void) { return 1; }\n"));
    snprintf(fpath, sizeof(fpath), "%s/src/alpha_beta.c", main_repo);
    ASSERT_TRUE(write_text_file(fpath, "int beta(void) { return 2; }\n"));
    snprintf(fpath, sizeof(fpath), "%s/README.md", main_repo);
    ASSERT_TRUE(write_text_file(fpath, "# Repo\n"));
    snprintf(fpath, sizeof(fpath), "%s/.gitignore", main_repo);
    ASSERT_TRUE(write_text_file(fpath, "target/\n*.log\n"));

    snprintf(cmd, sizeof(cmd),
             "git -C '%s' add -A && git -C '%s' commit -q -m 'initial'",
             main_repo, main_repo);
    ASSERT_TRUE(run_cmd(cmd));

    char main_sha[128];
    snprintf(cmd, sizeof(cmd), "git -C '%s' rev-parse HEAD", main_repo);
    ASSERT_TRUE(run_cmd_capture(cmd, main_sha, sizeof(main_sha)));
    ASSERT_EQ_U64(strlen(main_sha), 40);

    // Create linked worktree on branch feat/fast
    snprintf(cmd, sizeof(cmd), "git -C '%s' worktree add -q -b feat/fast '%s'", main_repo, wt_feat);
    ASSERT_TRUE(run_cmd(cmd));

    // Commit a change on feat/fast so its SHA differs from main
    snprintf(fpath, sizeof(fpath), "%s/src/alpha.c", wt_feat);
    ASSERT_TRUE(write_text_file(fpath, "int alpha(void) { return 42; }\n"));
    snprintf(cmd, sizeof(cmd),
             "git -C '%s' add -A && git -C '%s' commit -q -m 'feat commit'",
             wt_feat, wt_feat);
    ASSERT_TRUE(run_cmd(cmd));

    char feat_sha[128];
    snprintf(cmd, sizeof(cmd), "git -C '%s' rev-parse HEAD", wt_feat);
    ASSERT_TRUE(run_cmd_capture(cmd, feat_sha, sizeof(feat_sha)));
    ASSERT_TRUE(strcmp(feat_sha, main_sha) != 0);

    // Create detached HEAD linked worktree
    snprintf(cmd, sizeof(cmd), "git -C '%s' worktree add -q --detach '%s' HEAD", main_repo,
             wt_detach);
    ASSERT_TRUE(run_cmd(cmd));

    // Create linked worktree using Git index version 4 (prefix compression!)
    snprintf(cmd, sizeof(cmd),
             "git -C '%s' worktree add -q -b v4branch '%s' && "
             "git -C '%s' update-index --index-version 4",
             main_repo, wt_v4, wt_v4);
    ASSERT_TRUE(run_cmd(cmd));

    // Pack all refs so refs/heads/* loose files are moved into packed-refs!
    snprintf(cmd, sizeof(cmd), "git -C '%s' pack-refs --all", main_repo);
    ASSERT_TRUE(run_cmd(cmd));

    // Verify loose ref is gone and packed-refs resolution works for both main & linked worktrees
    cwt_config_t cfg = default_cfg();
    cfg.check_untracked = true;

    cwt_entry_t e_main;
    memset(&e_main, 0, sizeof(e_main));
    e_main.path = main_repo;
    ASSERT_TRUE(cwt_git_inspect(main_repo, &cfg, &e_main, nullptr));
    ASSERT_TRUE(e_main.ok);
    ASSERT_TRUE(!e_main.is_linked);
    ASSERT_TRUE(!e_main.is_detached);
    ASSERT_STREQ(e_main.branch, "main");
    ASSERT_STREQ(e_main.sha, main_sha);
    ASSERT_TRUE(!e_main.dirty);
    ASSERT_EQ_U64(e_main.modified_count, 0);
    ASSERT_EQ_U64(e_main.deleted_count, 0);
    ASSERT_EQ_U64(e_main.untracked_count, 0);

    // Inspect linked worktree (packed-refs + commondir)
    cwt_entry_t e_feat;
    memset(&e_feat, 0, sizeof(e_feat));
    e_feat.path = wt_feat;
    ASSERT_TRUE(cwt_git_inspect(wt_feat, &cfg, &e_feat, nullptr));
    ASSERT_TRUE(e_feat.ok);
    ASSERT_TRUE(e_feat.is_linked);
    ASSERT_TRUE(!e_feat.is_detached);
    ASSERT_STREQ(e_feat.branch, "feat/fast");
    ASSERT_STREQ(e_feat.sha, feat_sha);
    ASSERT_TRUE(!e_feat.dirty);

    // Inspect detached HEAD worktree
    cwt_entry_t e_det;
    memset(&e_det, 0, sizeof(e_det));
    e_det.path = wt_detach;
    ASSERT_TRUE(cwt_git_inspect(wt_detach, &cfg, &e_det, nullptr));
    ASSERT_TRUE(e_det.ok);
    ASSERT_TRUE(e_det.is_linked);
    ASSERT_TRUE(e_det.is_detached);
    ASSERT_STREQ(e_det.sha, main_sha);
    ASSERT_EQ_U64(strlen(e_det.branch), 8);
    ASSERT_TRUE(memcmp(e_det.branch, main_sha, 8) == 0);
    ASSERT_TRUE(!e_det.dirty);

    // Inspect index v4 worktree cleanly, then verify dirty detection on index v4!
    cwt_entry_t e_v4;
    memset(&e_v4, 0, sizeof(e_v4));
    e_v4.path = wt_v4;
    ASSERT_TRUE(cwt_git_inspect(wt_v4, &cfg, &e_v4, nullptr));
    ASSERT_TRUE(e_v4.ok);
    ASSERT_STREQ(e_v4.branch, "v4branch");
    ASSERT_TRUE(!e_v4.dirty);

    // Modify one tracked file and delete another in index v4 worktree
    snprintf(fpath, sizeof(fpath), "%s/src/alpha_beta.c", wt_v4);
    ASSERT_TRUE(write_text_file(fpath, "int beta(void) { return 99999; }\n"));
    snprintf(fpath, sizeof(fpath), "%s/README.md", wt_v4);
    ASSERT_TRUE(unlink(fpath) == 0);
    // Add an ignored file + an untracked file
    snprintf(fpath, sizeof(fpath), "%s/debug.log", wt_v4);
    ASSERT_TRUE(write_text_file(fpath, "ignored\n"));
    snprintf(fpath, sizeof(fpath), "%s/new_untracked.txt", wt_v4);
    ASSERT_TRUE(write_text_file(fpath, "untracked!\n"));

    ASSERT_TRUE(cwt_git_inspect(wt_v4, &cfg, &e_v4, nullptr));
    ASSERT_TRUE(e_v4.dirty);
    ASSERT_EQ_U64(e_v4.modified_count, 1);
    ASSERT_EQ_U64(e_v4.deleted_count, 1);
    ASSERT_EQ_U64(e_v4.untracked_count, 1); // debug.log was ignored!

    // Also test index v3 (intent-to-add forces v3 extended flags!)
    snprintf(fpath, sizeof(fpath), "%s/intent.txt", wt_feat);
    ASSERT_TRUE(write_text_file(fpath, "staged intent\n"));
    snprintf(cmd, sizeof(cmd), "git -C '%s' add -N intent.txt", wt_feat);
    ASSERT_TRUE(run_cmd(cmd));

    ASSERT_TRUE(cwt_git_inspect(wt_feat, &cfg, &e_feat, nullptr));
    ASSERT_TRUE(e_feat.dirty);
    ASSERT_EQ_U64(e_feat.modified_count, 1);

    // Test active git state detection (MERGE_HEAD & rebase-merge & CHERRY_PICK_HEAD)
    char git_dir[CWT_MAX_PATH];
    char common_dir[CWT_MAX_PATH];
    bool is_linked = false;
    ASSERT_TRUE(cwt_git_resolve_dirs(wt_detach, git_dir, sizeof(git_dir), common_dir,
                                     sizeof(common_dir), &is_linked));
    ASSERT_TRUE(is_linked);

    snprintf(fpath, sizeof(fpath), "%s/MERGE_HEAD", git_dir);
    ASSERT_TRUE(write_text_file(fpath, main_sha));
    ASSERT_TRUE(cwt_git_inspect(wt_detach, &cfg, &e_det, nullptr));
    ASSERT_EQ_U64(e_det.state, CWT_STATE_MERGE);
    ASSERT_TRUE(e_det.dirty);
    ASSERT_TRUE(unlink(fpath) == 0);

    snprintf(fpath, sizeof(fpath), "%s/CHERRY_PICK_HEAD", git_dir);
    ASSERT_TRUE(write_text_file(fpath, main_sha));
    ASSERT_TRUE(cwt_git_inspect(wt_detach, &cfg, &e_det, nullptr));
    ASSERT_EQ_U64(e_det.state, CWT_STATE_CHERRY_PICK);
    ASSERT_TRUE(unlink(fpath) == 0);

    snprintf(fpath, sizeof(fpath), "%s/rebase-merge", git_dir);
    ASSERT_TRUE(mkdir(fpath, 0755) == 0);
    ASSERT_TRUE(cwt_git_inspect(wt_detach, &cfg, &e_det, nullptr));
    ASSERT_EQ_U64(e_det.state, CWT_STATE_REBASE);
    ASSERT_TRUE(rmdir(fpath) == 0);

    // Test upstream ahead-behind check (refs/remotes/origin/<branch>)
    snprintf(fpath, sizeof(fpath), "%s/refs/remotes", common_dir);
    (void)mkdir(fpath, 0755);
    snprintf(fpath, sizeof(fpath), "%s/refs/remotes/origin", common_dir);
    (void)mkdir(fpath, 0755);
    snprintf(fpath, sizeof(fpath), "%s/refs/remotes/origin/main", common_dir);
    ASSERT_TRUE(write_text_file(fpath, main_sha));
    snprintf(fpath, sizeof(fpath), "%s/refs/remotes/origin/feat", common_dir);
    (void)mkdir(fpath, 0755);
    snprintf(fpath, sizeof(fpath), "%s/refs/remotes/origin/feat/fast", common_dir);
    ASSERT_TRUE(write_text_file(fpath, main_sha)); // differs from feat_sha!

    cfg.check_ahead_behind = true;
    ASSERT_TRUE(cwt_git_inspect(main_repo, &cfg, &e_main, nullptr));
    ASSERT_EQ_U64(e_main.upstream, CWT_UPSTREAM_SYNCED);
    ASSERT_TRUE(cwt_git_inspect(wt_feat, &cfg, &e_feat, nullptr));
    ASSERT_EQ_U64(e_feat.upstream, CWT_UPSTREAM_DIVERGED);
    ASSERT_TRUE(cwt_git_inspect(wt_v4, &cfg, &e_v4, nullptr));
    ASSERT_EQ_U64(e_v4.upstream, CWT_UPSTREAM_NONE);

    g_passed++;
}

static void test_discovery_size_sort_and_format(const char *root) {
    char main_repo[CWT_MAX_PATH];
    char wt_feat[CWT_MAX_PATH];
    char wt_v4[CWT_MAX_PATH];
    char non_repo[CWT_MAX_PATH];
    snprintf(main_repo, sizeof(main_repo), "%s/repo.main", root);
    snprintf(wt_feat, sizeof(wt_feat), "%s/repo.feat", root);
    snprintf(wt_v4, sizeof(wt_v4), "%s/repo.v4", root);
    snprintf(non_repo, sizeof(non_repo), "%s/not_a_repo", root);
    ASSERT_TRUE(mkdir(non_repo, 0755) == 0);

    // Create target/ directories of distinct sizes to test --size and --sort size
    char tpath[CWT_MAX_PATH];
    snprintf(tpath, sizeof(tpath), "%s/target", main_repo);
    ASSERT_TRUE(mkdir(tpath, 0755) == 0);
    snprintf(tpath, sizeof(tpath), "%s/target/small.bin", main_repo);
    ASSERT_TRUE(write_sized_file(tpath, 8192));

    snprintf(tpath, sizeof(tpath), "%s/target", wt_feat);
    ASSERT_TRUE(mkdir(tpath, 0755) == 0);
    snprintf(tpath, sizeof(tpath), "%s/target/sub", wt_feat);
    ASSERT_TRUE(mkdir(tpath, 0755) == 0);
    snprintf(tpath, sizeof(tpath), "%s/target/sub/big.bin", wt_feat);
    ASSERT_TRUE(write_sized_file(tpath, 131072));

    // Set distinct mtimes on wt_v4/src/alpha_beta.c so mtime sorting is deterministic
    snprintf(tpath, sizeof(tpath), "%s/src/alpha_beta.c", wt_v4);
    ASSERT_TRUE(set_file_mtime(tpath, 1900000000));

    // 1. Direct repo discovery via <common_dir>/worktrees/*/gitdir (zero git subprocess!)
    {
        cwt_config_t cfg = default_cfg();
        cfg.calc_target_size = true;
        cfg.sort_by = CWT_SORT_SIZE;

        cwt_list_t list;
        cwt_list_init(&list);
        const char *inputs[1] = {main_repo};
        ASSERT_TRUE(cwt_discover(inputs, 1, &cfg, &list));
        ASSERT_EQ_U64(list.count, 4); // main + feat + detach + v4

        cwt_scan_all(&list, &cfg);
        cwt_sort_entries(&list, &cfg);

        // Largest target/ must be repo.feat (>= 131072), then repo.main (>= 8192)
        ASSERT_STREQ(list.items[0].name, "repo.feat");
        ASSERT_TRUE(list.items[0].target_bytes >= 131072);
        ASSERT_STREQ(list.items[1].name, "repo.main");
        ASSERT_TRUE(list.items[1].target_bytes >= 8192);
        ASSERT_TRUE(list.items[0].target_bytes > list.items[1].target_bytes);

        // Test --json formatting
        ag_buf_t json;
        ag_buf_init(&json);
        ASSERT_TRUE(cwt_format_json(&list, &cfg, &json));
        ASSERT_TRUE(json.len > 2);
        ASSERT_TRUE(json.data[0] == '[');
        ASSERT_TRUE(json.data[json.len - 2] == ']');
        ASSERT_TRUE(strstr(json.data, "\"is_linked\":true") != nullptr);
        ASSERT_TRUE(strstr(json.data, "\"is_linked\":false") != nullptr);
        ASSERT_TRUE(strstr(json.data, "\"target_bytes\":") != nullptr);
        ASSERT_TRUE(strstr(json.data, "\"size_bytes\":") != nullptr);
        ASSERT_TRUE(strstr(json.data, "\"modified_count\":") != nullptr);
        ASSERT_TRUE(strstr(json.data, "\"deleted_count\":") != nullptr);
        ag_buf_destroy(&json);

        // Test --dirty-only JSON formatting
        cfg.dirty_only = true;
        ag_buf_t dirty_json;
        ag_buf_init(&dirty_json);
        ASSERT_TRUE(cwt_format_json(&list, &cfg, &dirty_json));
        ASSERT_TRUE(strstr(dirty_json.data, "\"repo.v4\"") != nullptr);
        ASSERT_TRUE(strstr(dirty_json.data, "\"repo.feat\"") != nullptr);
        ASSERT_TRUE(strstr(dirty_json.data, "\"repo.main\"") == nullptr);
        ag_buf_destroy(&dirty_json);

        // Test table formatting
        cfg.dirty_only = false;
        ag_buf_t tbl;
        ag_buf_init(&tbl);
        ASSERT_TRUE(cwt_format_table(&list, &cfg, 1900000100, &tbl));
        ASSERT_TRUE(strstr(tbl.data, "NAME") != nullptr);
        ASSERT_TRUE(strstr(tbl.data, "BRANCH") != nullptr);
        ASSERT_TRUE(strstr(tbl.data, "SHA") != nullptr);
        ASSERT_TRUE(strstr(tbl.data, "STATE") != nullptr);
        ASSERT_TRUE(strstr(tbl.data, "DIRTY") != nullptr);
        ASSERT_TRUE(strstr(tbl.data, "AGE") != nullptr);
        ASSERT_TRUE(strstr(tbl.data, "SIZE") != nullptr);
        ag_buf_destroy(&tbl);

        cwt_list_destroy(&list);
    }

    // 2. Container directory discovery + --glob + --sort mtime + --full-size
    {
        cwt_config_t cfg = default_cfg();
        cfg.glob_pattern = "repo.*";
        cfg.sort_by = CWT_SORT_MTIME;
        cfg.calc_full_size = true;

        cwt_list_t list;
        cwt_list_init(&list);
        const char *inputs[1] = {root};
        ASSERT_TRUE(cwt_discover(inputs, 1, &cfg, &list));
        ASSERT_EQ_U64(list.count, 4); // skips not_a_repo!

        cwt_scan_all(&list, &cfg);
        cwt_sort_entries(&list, &cfg);

        // repo.v4 has mtime 1900000000 so it must sort first!
        ASSERT_STREQ(list.items[0].name, "repo.v4");
        ASSERT_TRUE(list.items[0].size_bytes > 0);

        // Verify full_size also accumulated target_bytes in a single pass
        bool found_feat = false;
        for (size_t i = 0; i < list.count; ++i) {
            if (strcmp(list.items[i].name, "repo.feat") == 0) {
                found_feat = true;
                ASSERT_TRUE(list.items[i].target_bytes >= 131072);
                ASSERT_TRUE(list.items[i].size_bytes >= list.items[i].target_bytes);
            }
        }
        ASSERT_TRUE(found_feat);

        // Sort by name
        cfg.sort_by = CWT_SORT_NAME;
        cwt_sort_entries(&list, &cfg);
        ASSERT_STREQ(list.items[0].name, "repo.detach");
        ASSERT_STREQ(list.items[1].name, "repo.feat");
        ASSERT_STREQ(list.items[2].name, "repo.main");
        ASSERT_STREQ(list.items[3].name, "repo.v4");

        cwt_list_destroy(&list);
    }

    // 3. Explicit multi-path discovery
    {
        cwt_config_t cfg = default_cfg();
        cwt_list_t list;
        cwt_list_init(&list);
        const char *inputs[2] = {main_repo, wt_v4};
        ASSERT_TRUE(cwt_discover(inputs, 2, &cfg, &list));
        ASSERT_EQ_U64(list.count, 2);
        cwt_scan_all(&list, &cfg);
        cwt_sort_entries(&list, &cfg);
        ASSERT_STREQ(list.items[0].name, "repo.main");
        ASSERT_STREQ(list.items[1].name, "repo.v4");
        cwt_list_destroy(&list);
    }

    g_passed++;
}

static void test_fuzz_regressions(const char *root) {
    char repo[CWT_MAX_PATH];
    char gitdir[CWT_MAX_PATH];
    char path[CWT_MAX_PATH];
    snprintf(repo, sizeof(repo), "%s/fuzz_reg_repo", root);
    snprintf(gitdir, sizeof(gitdir), "%s/.git", repo);
    ASSERT_TRUE(mkdir(repo, 0755) == 0);
    ASSERT_TRUE(mkdir(gitdir, 0755) == 0);

    // HEAD pointing to a deterministic commit OID so staged-diff & pack reader paths run
    snprintf(path, sizeof(path), "%s/HEAD", gitdir);
    ASSERT_TRUE(write_text_file(path, "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\n"));

    cwt_config_t cfg = default_cfg();
    cfg.check_untracked = true;
    cwt_entry_t entry;
    ag_arena_t scratch;
    ag_arena_init(&scratch, 65536);

    // 1. Exact minimized libFuzzer reproducer: corrupt v2 index with num_entries=0x01410000
    //    (previously triggered 1.6 GB OOM allocation in tracked_set_init).
    static const uint8_t k_oom_index_repro[94] = {
        0x44, 0x49, 0x52, 0x43, 0x00, 0x00, 0x00, 0x02, 0x01, 0x41, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x07, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x20, 0x30, 0x0a, 0xe9, 0x09, 0x20, 0xc4, 0x7c, 0xfc, 0x30,
        0x0a, 0xe9, 0x09, 0x20, 0xc4, 0x7c, 0xfc, 0xcb, 0xd0, 0x64, 0x1f, 0x5a, 0xce, 0x45,
        0x36, 0x6a, 0x76, 0xcb, 0x05, 0x43, 0xeb, 0x64, 0x69, 0x72, 0x4d, 0x9d, 0xa4, 0x39,
        0xb6, 0x95, 0xb7, 0xd7, 0xc6, 0x14, 0x87, 0x8d, 0x2c, 0x16,
    };
    snprintf(path, sizeof(path), "%s/index", gitdir);
    {
        int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
        ASSERT_TRUE(fd >= 0);
        ASSERT_TRUE(ag_write_all_fd(fd, (const char *)k_oom_index_repro, sizeof(k_oom_index_repro)));
        close(fd);
    }
    memset(&entry, 0, sizeof(entry));
    ASSERT_TRUE(cwt_git_inspect(repo, &cfg, &entry, &scratch));

    // 2. Corrupt v2 index with missing NUL terminator after name_len_field (would OOB-read in fstatat)
    {
        uint8_t bad_nonul[12 + 64 + 20];
        memset(bad_nonul, 'X', sizeof(bad_nonul));
        memcpy(bad_nonul, "DIRC", 4);
        bad_nonul[4] = 0; bad_nonul[5] = 0; bad_nonul[6] = 0; bad_nonul[7] = 2; // version 2
        bad_nonul[8] = 0; bad_nonul[9] = 0; bad_nonul[10] = 0; bad_nonul[11] = 1; // 1 entry
        // flags at offset 12 + 60 = 72: stage 0, name_len = 2
        bad_nonul[72] = 0x00; bad_nonul[73] = 0x02;
        // name bytes at 74,75 = "ab", byte 76 = 'X' (NOT NUL!)
        bad_nonul[74] = 'a'; bad_nonul[75] = 'b';
        int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
        ASSERT_TRUE(fd >= 0);
        ASSERT_TRUE(ag_write_all_fd(fd, (const char *)bad_nonul, sizeof(bad_nonul)));
        close(fd);
    }
    memset(&entry, 0, sizeof(entry));
    ASSERT_TRUE(cwt_git_inspect(repo, &cfg, &entry, &scratch));

    // 3. Corrupt v4 index with strip_len > prev_len and overflowing varint
    {
        uint8_t bad_v4[12 + 62 + 16 + 20];
        memset(bad_v4, 0, sizeof(bad_v4));
        memcpy(bad_v4, "DIRC", 4);
        bad_v4[7] = 4; // version 4
        bad_v4[11] = 1; // 1 entry
        // 16 high-bit continuation bytes (overflows 64-bit bijective varint)
        memset(bad_v4 + 12 + 62, 0xFF, 15);
        bad_v4[12 + 62 + 15] = 0x00;
        int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
        ASSERT_TRUE(fd >= 0);
        ASSERT_TRUE(ag_write_all_fd(fd, (const char *)bad_v4, sizeof(bad_v4)));
        close(fd);
    }
    memset(&entry, 0, sizeof(entry));
    ASSERT_TRUE(cwt_git_inspect(repo, &cfg, &entry, &scratch));

    // 4. Corrupt packfile with OBJ_OFS_DELTA whose delta payload starts with >9-byte varint
    //    (exact 0xd4 repeat pattern from libFuzzer shift-out-of-bounds UBSan reproducer).
    {
        char objdir[CWT_MAX_PATH], packdir[CWT_MAX_PATH];
        snprintf(objdir, sizeof(objdir), "%s/objects", gitdir);
        snprintf(packdir, sizeof(packdir), "%s/objects/pack", gitdir);
        ASSERT_TRUE(mkdir(objdir, 0755) == 0);
        ASSERT_TRUE(mkdir(packdir, 0755) == 0);

        // Minimal valid 0-entry v2 index so staged-diff reaches read_head_tree_oid -> read_packed_object
        uint8_t empty_idx[12 + 20] = {};
        memcpy(empty_idx, "DIRC", 4);
        empty_idx[7] = 2;
        int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
        ASSERT_TRUE(fd >= 0);
        ASSERT_TRUE(ag_write_all_fd(fd, (const char *)empty_idx, sizeof(empty_idx)));
        close(fd);

        // Build packfile:
        //   offset 12: base commit (type 1, stored zlib "hello world")
        //   offset 34: OBJ_OFS_DELTA (type 6, neg_ofs=22 -> offset 12, stored zlib 16x 0xd4 delta varint)
        uint8_t pack[128] = {};
        memcpy(pack, "PACK", 4);
        pack[7] = 2;
        pack[11] = 2;
        // Base at offset 12 (len = 1 + 2 + 5 + 11 + 4 = 23 -> next at 35)
        size_t p = 12;
        pack[p++] = 0x1B; // type 1 (commit), size 11
        pack[p++] = 0x78; pack[p++] = 0x01; // zlib hdr
        pack[p++] = 0x01; pack[p++] = 0x0B; pack[p++] = 0x00; pack[p++] = 0xF4; pack[p++] = 0xFF;
        memcpy(pack + p, "hello world", 11); p += 11;
        p += 4; // adler32 placeholder
        size_t delta_off = p; // 35
        // Delta entry at offset 35: OBJ_OFS_DELTA with neg_ofs = 23 (35 - 23 = 12)
        pack[p++] = 0x60 | 0x10; // type 6, size 16
        pack[p++] = (uint8_t)(delta_off - 12); // neg_ofs = 23
        pack[p++] = 0x78; pack[p++] = 0x01;
        pack[p++] = 0x01; pack[p++] = 0x10; pack[p++] = 0x00; pack[p++] = 0xEF; pack[p++] = 0xFF;
        memset(pack + p, 0xd4, 16); p += 16; // triggers shift >= 64 without varint shift guard!
        p += 4;

        char ppath[CWT_MAX_PATH];
        snprintf(ppath, sizeof(ppath), "%s/test.pack", packdir);
        fd = open(ppath, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
        ASSERT_TRUE(fd >= 0);
        ASSERT_TRUE(ag_write_all_fd(fd, (const char *)pack, p));
        close(fd);

        // Build packfile v2 .idx mapping aa..aa -> delta_off
        uint8_t idxv2[8 + 1024 + 20 + 4 + 4 + 40] = {};
        idxv2[0] = 0xFF; idxv2[1] = 't'; idxv2[2] = 'O'; idxv2[3] = 'c';
        idxv2[7] = 2;
        for (int b = 0xaa; b < 256; ++b) {
            idxv2[8 + b * 4 + 3] = 1;
        }
        memset(idxv2 + 8 + 1024, 0xaa, 20);
        idxv2[8 + 1024 + 20 + 4 + 3] = (uint8_t)delta_off;
        snprintf(ppath, sizeof(ppath), "%s/test.idx", packdir);
        fd = open(ppath, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
        ASSERT_TRUE(fd >= 0);
        ASSERT_TRUE(ag_write_all_fd(fd, (const char *)idxv2, sizeof(idxv2)));
        close(fd);

        memset(&entry, 0, sizeof(entry));
        ASSERT_TRUE(cwt_git_inspect(repo, &cfg, &entry, &scratch));
    }

    // 5. Crafted .git/index v2 with "../escape.txt" and "/etc/passwd" path traversal entries
    {
        const char *bad_paths[2] = {"../escape.txt", "/etc/passwd"};
        for (int bp = 0; bp < 2; ++bp) {
            const char *pstr = bad_paths[bp];
            size_t plen = strlen(pstr);
            size_t raw_len = 62u + plen;
            size_t pad_len = (raw_len + 8u) & ~(size_t)7u;
            uint8_t buf[12 + 128 + 20] = {};
            memcpy(buf, "DIRC", 4);
            buf[7] = 2; // version 2
            buf[11] = 1; // 1 entry
            buf[12 + 24 + 2] = 0x81; buf[12 + 24 + 3] = 0xA4; // mode 0100644
            buf[12 + 60] = 0; buf[12 + 61] = (uint8_t)plen;
            memcpy(buf + 12 + 62, pstr, plen);
            int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
            ASSERT_TRUE(fd >= 0);
            ASSERT_TRUE(ag_write_all_fd(fd, (const char *)buf, 12u + pad_len + 20u));
            close(fd);

            memset(&entry, 0, sizeof(entry));
            ASSERT_TRUE(cwt_git_inspect(repo, &cfg, &entry, &scratch));
        }
    }

    // 6. Crafted .git/HEAD symref path traversal ("ref: ../../../etc/passwd") must not resolve
    {
        char head_path[CWT_MAX_PATH];
        snprintf(head_path, sizeof(head_path), "%s/HEAD", gitdir);
        ASSERT_TRUE(write_text_file(head_path, "ref: ../../../etc/passwd\n"));

        // Also drop malformed packed-refs (unsorted, peeled '^', missing trailing newline, NULs)
        char pr_path[CWT_MAX_PATH];
        snprintf(pr_path, sizeof(pr_path), "%s/packed-refs", gitdir);
        const char pr_bad[] =
            "# pack-refs with: peeled fully-peeled sorted\n"
            "zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz refs/heads/z\n"
            "^0123456789abcdef0123456789abcdef01234567\n"
            "0123456789abcdef0123456789abcdef01234567 refs/heads/a\0bad";
        int fd = open(pr_path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
        ASSERT_TRUE(fd >= 0);
        ASSERT_TRUE(ag_write_all_fd(fd, pr_bad, sizeof(pr_bad) - 1u));
        close(fd);

        // Pathological .gitignore patterns (ReDoS '***...' + unclosed '[')
        char gi_path[CWT_MAX_PATH];
        snprintf(gi_path, sizeof(gi_path), "%s/.gitignore", repo);
        ASSERT_TRUE(write_text_file(gi_path, "********************a\n[a-z\n!*.c\n"));
        char sample_path[CWT_MAX_PATH];
        snprintf(sample_path, sizeof(sample_path), "%s/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.txt", repo);
        ASSERT_TRUE(write_text_file(sample_path, "hello\n"));

        memset(&entry, 0, sizeof(entry));
        cwt_config_t ucfg = default_cfg();
        ucfg.check_untracked = true;
        ASSERT_TRUE(cwt_git_inspect(repo, &ucfg, &entry, &scratch));
        ASSERT_TRUE(entry.sha[0] == '\0');
    }

    ag_arena_destroy(&scratch);
    g_passed++;
}

static void test_parallel_bulk_and_pruned_tree_diff(const char *root) {
    char repo[CWT_MAX_PATH];
    snprintf(repo, sizeof(repo), "%s/par_bulk_repo", root);

    char cmd[CWT_MAX_PATH * 3];
    snprintf(cmd, sizeof(cmd),
             "git init -q -b main '%s' && "
             "git -C '%s' config user.email test@example.com && "
             "git -C '%s' config user.name Tester",
             repo, repo, repo);
    ASSERT_TRUE(run_cmd(cmd));

    // Create 320 tracked files across 16 directories (triggers intra-worktree parallel path >= 256!)
    char path[CWT_MAX_PATH];
    snprintf(path, sizeof(path), "%s/.gitignore", repo);
    ASSERT_TRUE(write_text_file(path, "*.log\n!keep.log\nignored_dir/\n"));

    for (int d = 0; d < 16; ++d) {
        snprintf(path, sizeof(path), "%s/dir_%02d", repo, d);
        ASSERT_TRUE(mkdir(path, 0755) == 0);
        for (int f = 0; f < 20; ++f) {
            snprintf(path, sizeof(path), "%s/dir_%02d/f_%02d.txt", repo, d, f);
            char content[64];
            snprintf(content, sizeof(content), "dir=%d file=%d\n", d, f);
            ASSERT_TRUE(write_text_file(path, content));
        }
    }
    // Add a tracked symlink and an executable script
    snprintf(path, sizeof(path), "%s/dir_00/link.txt", repo);
    ASSERT_TRUE(symlink("f_00.txt", path) == 0);
    snprintf(path, sizeof(path), "%s/dir_00/run.sh", repo);
    ASSERT_TRUE(write_text_file(path, "#!/bin/sh\necho ok\n"));
    ASSERT_TRUE(chmod(path, 0755) == 0);

    // Nested .gitignore in dir_05
    snprintf(path, sizeof(path), "%s/dir_05/.gitignore", repo);
    ASSERT_TRUE(write_text_file(path, "*.local\n"));

    snprintf(cmd, sizeof(cmd),
             "git -C '%s' add -A && git -C '%s' commit -q -m 'bulk init' && "
             "git -C '%s' pack-refs --all && git -C '%s' gc --quiet",
             repo, repo, repo, repo);
    ASSERT_TRUE(run_cmd(cmd));

    // 1. Clean scan via cwt_scan_all (single worktree -> exercises intra-worktree parallel bulk stat!)
    {
        cwt_config_t cfg = default_cfg();
        cfg.threads = 4;
        cfg.check_untracked = true;

        cwt_list_t list;
        cwt_list_init(&list);
        const char *inputs[1] = {repo};
        ASSERT_TRUE(cwt_discover(inputs, 1, &cfg, &list));
        ASSERT_EQ_U64(list.count, 1);
        cwt_scan_all(&list, &cfg);
        ASSERT_TRUE(list.items[0].ok);
        ASSERT_TRUE(!list.items[0].dirty);
        ASSERT_EQ_U64(list.items[0].staged_count, 0);
        ASSERT_EQ_U64(list.items[0].modified_count, 0);
        ASSERT_EQ_U64(list.items[0].deleted_count, 0);
        ASSERT_EQ_U64(list.items[0].untracked_count, 0);
        cwt_list_destroy(&list);
    }

    // 2. Mixed changes:
    //    - staged mod in dir_01/f_00.txt
    //    - staged add in new_dir/added.txt
    //    - staged rm of entire dir_15 (20 files!)
    //    - unstaged mod in dir_02/f_00.txt
    //    - unstaged chmod -x on dir_00/run.sh
    //    - unstaged delete of dir_03/f_00.txt
    //    - untracked: keep.log (negated!), dir_04/untracked.txt
    //    - ignored: drop.log, dir_05/skip.local, ignored_dir/a.txt
    snprintf(path, sizeof(path), "%s/dir_01/f_00.txt", repo);
    ASSERT_TRUE(write_text_file(path, "staged mod!\n"));
    snprintf(path, sizeof(path), "%s/new_dir", repo);
    ASSERT_TRUE(mkdir(path, 0755) == 0);
    snprintf(path, sizeof(path), "%s/new_dir/added.txt", repo);
    ASSERT_TRUE(write_text_file(path, "staged add!\n"));
    snprintf(cmd, sizeof(cmd),
             "git -C '%s' add dir_01/f_00.txt new_dir/added.txt && "
             "git -C '%s' rm -q -r dir_15",
             repo, repo);
    ASSERT_TRUE(run_cmd(cmd));

    snprintf(path, sizeof(path), "%s/dir_02/f_00.txt", repo);
    ASSERT_TRUE(write_text_file(path, "unstaged mod!\n"));
    snprintf(path, sizeof(path), "%s/dir_00/run.sh", repo);
    ASSERT_TRUE(chmod(path, 0644) == 0);
    snprintf(path, sizeof(path), "%s/dir_03/f_00.txt", repo);
    ASSERT_TRUE(unlink(path) == 0);

    snprintf(path, sizeof(path), "%s/keep.log", repo);
    ASSERT_TRUE(write_text_file(path, "negated untracked\n"));
    snprintf(path, sizeof(path), "%s/drop.log", repo);
    ASSERT_TRUE(write_text_file(path, "ignored\n"));
    snprintf(path, sizeof(path), "%s/dir_04/untracked.txt", repo);
    ASSERT_TRUE(write_text_file(path, "untracked\n"));
    snprintf(path, sizeof(path), "%s/dir_05/skip.local", repo);
    ASSERT_TRUE(write_text_file(path, "nested ignored\n"));
    snprintf(path, sizeof(path), "%s/ignored_dir", repo);
    ASSERT_TRUE(mkdir(path, 0755) == 0);
    snprintf(path, sizeof(path), "%s/ignored_dir/a.txt", repo);
    ASSERT_TRUE(write_text_file(path, "dir ignored\n"));

    // Verify with BOTH check_untracked=true AND check_untracked=false (parallel + single-thread)!
    for (int mode = 0; mode < 4; ++mode) {
        cwt_config_t cfg = default_cfg();
        cfg.threads = (mode & 1) ? 4 : 1;
        cfg.check_untracked = (mode & 2) != 0;

        cwt_list_t list;
        cwt_list_init(&list);
        const char *inputs[1] = {repo};
        ASSERT_TRUE(cwt_discover(inputs, 1, &cfg, &list));
        ASSERT_EQ_U64(list.count, 1);
        cwt_scan_all(&list, &cfg);

        ASSERT_TRUE(list.items[0].ok);
        ASSERT_TRUE(list.items[0].dirty);
        ASSERT_EQ_U64(list.items[0].staged_count, 22); // 1 mod + 1 add + 20 rm
        ASSERT_EQ_U64(list.items[0].modified_count, 2); // dir_02/f_00.txt + dir_00/run.sh chmod
        ASSERT_EQ_U64(list.items[0].deleted_count, 1);  // dir_03/f_00.txt
        if (cfg.check_untracked) {
            ASSERT_EQ_U64(list.items[0].untracked_count, 2); // keep.log + dir_04/untracked.txt
        } else {
            ASSERT_EQ_U64(list.items[0].untracked_count, 0);
        }
        cwt_list_destroy(&list);
    }

    // 3. Add 3 linked worktrees and scan all 4 concurrently (exercises shared cwt_common_cache_t under TSan!)
    for (int w = 1; w <= 3; ++w) {
        char wt[CWT_MAX_PATH];
        snprintf(wt, sizeof(wt), "%s/par_bulk_wt_%d", root, w);
        snprintf(cmd, sizeof(cmd), "git -C '%s' worktree add -q -b wt-branch-%d '%s'", repo, w, wt);
        ASSERT_TRUE(run_cmd(cmd));
    }
    snprintf(cmd, sizeof(cmd), "git -C '%s' pack-refs --all", repo);
    ASSERT_TRUE(run_cmd(cmd));

    {
        cwt_config_t cfg = default_cfg();
        cfg.threads = 4;
        cfg.worktrees_mode = true;
        cfg.check_untracked = true;
        cfg.check_ahead_behind = true;

        cwt_list_t list;
        cwt_list_init(&list);
        const char *inputs[1] = {repo};
        ASSERT_TRUE(cwt_discover(inputs, 1, &cfg, &list));
        ASSERT_EQ_U64(list.count, 4);
        cwt_scan_all(&list, &cfg);
        for (size_t i = 0; i < list.count; ++i) {
            ASSERT_TRUE(list.items[i].ok);
            ASSERT_EQ_U64(strlen(list.items[i].sha), 40);
        }
        cwt_list_destroy(&list);
    }

    g_passed++;
}

static void test_round3_security_regressions(const char *root) {
    // 1. .git FIFO trap must NOT hang (O_NONBLOCK + S_ISREG)
    {
        char wt[CWT_MAX_PATH], gitp[CWT_MAX_PATH];
        snprintf(wt, sizeof(wt), "%s/r3_fifo_wt", root);
        ASSERT_TRUE(mkdir(wt, 0755) == 0);
        snprintf(gitp, sizeof(gitp), "%s/.git", wt);
        ASSERT_TRUE(mkfifo(gitp, 0600) == 0);

        char gd[CWT_MAX_PATH], cd[CWT_MAX_PATH];
        bool linked = false;
        ASSERT_TRUE(!cwt_git_resolve_dirs(wt, gd, sizeof(gd), cd, sizeof(cd), &linked));
        unlink(gitp);
    }

    // 2. .git file gitdir: /etc and gitdir: ../../../outside and NUL/newline injection must be rejected
    {
        const char *bad_gitdirs[] = {
            "gitdir: /etc\n",
            "gitdir: ../../../outside_nonexistent\n",
            "gitdir: /tmp\nextra_line\n",
        };
        for (size_t i = 0; i < sizeof(bad_gitdirs) / sizeof(bad_gitdirs[0]); ++i) {
            char wt[CWT_MAX_PATH], gitp[CWT_MAX_PATH];
            snprintf(wt, sizeof(wt), "%s/r3_bad_gd_%zu", root, i);
            ASSERT_TRUE(mkdir(wt, 0755) == 0);
            snprintf(gitp, sizeof(gitp), "%s/.git", wt);
            ASSERT_TRUE(write_text_file(gitp, bad_gitdirs[i]));

            char gd[CWT_MAX_PATH], cd[CWT_MAX_PATH];
            bool linked = false;
            ASSERT_TRUE(!cwt_git_resolve_dirs(wt, gd, sizeof(gd), cd, sizeof(cd), &linked));
        }
    }

    // 3. commondir FIFO trap must NOT hang and must fall back cleanly
    {
        char wt[CWT_MAX_PATH], real_gd[CWT_MAX_PATH], path[CWT_MAX_PATH];
        snprintf(wt, sizeof(wt), "%s/r3_comm_fifo_wt", root);
        snprintf(real_gd, sizeof(real_gd), "%s/r3_comm_fifo_gd", root);
        ASSERT_TRUE(mkdir(wt, 0755) == 0);
        ASSERT_TRUE(mkdir(real_gd, 0755) == 0);
        snprintf(path, sizeof(path), "%s/HEAD", real_gd);
        ASSERT_TRUE(write_text_file(path, "ref: refs/heads/main\n"));
        snprintf(path, sizeof(path), "%s/commondir", real_gd);
        ASSERT_TRUE(mkfifo(path, 0600) == 0);

        char content[CWT_MAX_PATH + 16];
        snprintf(content, sizeof(content), "gitdir: %s\n", real_gd);
        snprintf(path, sizeof(path), "%s/.git", wt);
        ASSERT_TRUE(write_text_file(path, content));

        char gd[CWT_MAX_PATH], cd[CWT_MAX_PATH];
        bool linked = false;
        ASSERT_TRUE(cwt_git_resolve_dirs(wt, gd, sizeof(gd), cd, sizeof(cd), &linked));
        ASSERT_TRUE(linked);
        ASSERT_STREQ(gd, cd); // FIFO commondir ignored; falls back to gitdir
        snprintf(path, sizeof(path), "%s/commondir", real_gd);
        unlink(path);
    }

    // 4. Circular REF_DELTA (A -> B -> A) and lying-header packfile zip-bomb must abort cleanly
    {
        char repo[CWT_MAX_PATH], gitdir[CWT_MAX_PATH], objdir[CWT_MAX_PATH], packdir[CWT_MAX_PATH];
        char path[CWT_MAX_PATH];
        snprintf(repo, sizeof(repo), "%s/r3_pack_bomb", root);
        snprintf(gitdir, sizeof(gitdir), "%s/.git", repo);
        snprintf(objdir, sizeof(objdir), "%s/objects", gitdir);
        snprintf(packdir, sizeof(packdir), "%s/pack", objdir);
        ASSERT_TRUE(mkdir(repo, 0755) == 0);
        ASSERT_TRUE(mkdir(gitdir, 0755) == 0);
        ASSERT_TRUE(mkdir(objdir, 0755) == 0);
        ASSERT_TRUE(mkdir(packdir, 0755) == 0);

        // HEAD points to oid A = 0x11*20
        snprintf(path, sizeof(path), "%s/HEAD", gitdir);
        ASSERT_TRUE(write_text_file(path, "1111111111111111111111111111111111111111\n"));

        // Minimal 0-entry v2 index
        uint8_t empty_idx[12 + 20] = {};
        memcpy(empty_idx, "DIRC", 4);
        empty_idx[7] = 2;
        snprintf(path, sizeof(path), "%s/index", gitdir);
        int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
        ASSERT_TRUE(fd >= 0);
        ASSERT_TRUE(ag_write_all_fd(fd, (const char *)empty_idx, sizeof(empty_idx)));
        close(fd);

        // Build pack with circular REF_DELTA:
        //   off 12 (oid 0x11*20): OBJ_REF_DELTA -> base 0x22*20
        //   off 40 (oid 0x22*20): OBJ_REF_DELTA -> base 0x11*20
        uint8_t pack[128] = {};
        memcpy(pack, "PACK", 4);
        pack[7] = 2;
        pack[11] = 2;
        size_t p = 12;
        pack[p++] = 0x71; // OBJ_REF_DELTA (7), size 1
        memset(pack + p, 0x22, 20); p += 20;
        pack[p++] = 0x78; pack[p++] = 0x01; pack[p++] = 0x01; pack[p++] = 0x01;
        pack[p++] = 0x00; pack[p++] = 0xfe; pack[p++] = 0xff;
        size_t off_b = p; // 40
        pack[p++] = 0x71; // OBJ_REF_DELTA (7), size 1
        memset(pack + p, 0x11, 20); p += 20;
        pack[p++] = 0x78; pack[p++] = 0x01; pack[p++] = 0x01; pack[p++] = 0x01;
        pack[p++] = 0x00; pack[p++] = 0xfe; pack[p++] = 0xff;

        snprintf(path, sizeof(path), "%s/cycle.pack", packdir);
        fd = open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
        ASSERT_TRUE(fd >= 0);
        ASSERT_TRUE(ag_write_all_fd(fd, (const char *)pack, p));
        close(fd);

        // .idx v2 mapping 0x11*20 -> 12, 0x22*20 -> off_b
        uint8_t idxv2[8 + 1024 + 40 + 8 + 8 + 40] = {};
        idxv2[0] = 0xFF; idxv2[1] = 't'; idxv2[2] = 'O'; idxv2[3] = 'c';
        idxv2[7] = 2;
        for (int b = 0x11; b < 0x22; ++b) idxv2[8 + b * 4 + 3] = 1;
        for (int b = 0x22; b < 256; ++b) idxv2[8 + b * 4 + 3] = 2;
        memset(idxv2 + 8 + 1024, 0x11, 20);
        memset(idxv2 + 8 + 1024 + 20, 0x22, 20);
        size_t offs = 8 + 1024 + 40 + 8;
        idxv2[offs + 3] = 12;
        idxv2[offs + 4 + 3] = (uint8_t)off_b;
        snprintf(path, sizeof(path), "%s/cycle.idx", packdir);
        fd = open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
        ASSERT_TRUE(fd >= 0);
        ASSERT_TRUE(ag_write_all_fd(fd, (const char *)idxv2, sizeof(idxv2)));
        close(fd);

        // Also write a config with core.filemode false -> true flip + NUL byte in remote
        snprintf(path, sizeof(path), "%s/config", gitdir);
        const char bad_cfg[] =
            "[core]\n\tfilemode = false\n\tfilemode = true\n"
            "[branch \"main\"]\n\tremote = ori\0gin\n\tmerge = refs/heads/main\n";
        fd = open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
        ASSERT_TRUE(fd >= 0);
        ASSERT_TRUE(ag_write_all_fd(fd, bad_cfg, sizeof(bad_cfg) - 1));
        close(fd);

        cwt_config_t cfg = default_cfg();
        cfg.check_ahead_behind = true;
        cwt_entry_t entry;
        memset(&entry, 0, sizeof(entry));
        ag_arena_t scratch;
        ag_arena_init(&scratch, 65536);
        ASSERT_TRUE(cwt_git_inspect(repo, &cfg, &entry, &scratch));
        ag_arena_destroy(&scratch);
    }

    g_passed++;
}

static void test_round5_upstream_regressions(const char *root) {
    // 1. Nested .git (both directory and linked-worktree file) stops untracked recursion (#5248)
    {
        char repo[CWT_MAX_PATH], cmd[CWT_MAX_PATH * 2], p[CWT_MAX_PATH];
        snprintf(repo, sizeof(repo), "%s/r5_nested_repo", root);
        ASSERT_TRUE(mkdir(repo, 0755) == 0);
        snprintf(cmd, sizeof(cmd),
                 "git -C '%s' init -q -b main && "
                 "git -C '%s' config user.email t@t && "
                 "git -C '%s' config user.name t",
                 repo, repo, repo);
        ASSERT_TRUE(run_cmd(cmd));
        snprintf(p, sizeof(p), "%s/top.txt", repo);
        ASSERT_TRUE(write_text_file(p, "root\n"));
        snprintf(cmd, sizeof(cmd), "git -C '%s' add top.txt && git -C '%s' commit -q -m init", repo,
                 repo);
        ASSERT_TRUE(run_cmd(cmd));

        // Nested repo with .git directory
        snprintf(p, sizeof(p), "%s/sub_dir_git", repo);
        ASSERT_TRUE(mkdir(p, 0755) == 0);
        snprintf(p, sizeof(p), "%s/sub_dir_git/.git", repo);
        ASSERT_TRUE(mkdir(p, 0755) == 0);
        snprintf(p, sizeof(p), "%s/sub_dir_git/secret.txt", repo);
        ASSERT_TRUE(write_text_file(p, "should not count\n"));

        // Nested worktree with .git regular file
        snprintf(p, sizeof(p), "%s/sub_file_git", repo);
        ASSERT_TRUE(mkdir(p, 0755) == 0);
        snprintf(p, sizeof(p), "%s/sub_file_git/.git", repo);
        ASSERT_TRUE(write_text_file(p, "gitdir: /nonexistent\n"));
        snprintf(p, sizeof(p), "%s/sub_file_git/nested.txt", repo);
        ASSERT_TRUE(write_text_file(p, "should not count either\n"));

        // Genuine untracked file in non-git subdir MUST still be counted
        snprintf(p, sizeof(p), "%s/plain_dir", repo);
        ASSERT_TRUE(mkdir(p, 0755) == 0);
        snprintf(p, sizeof(p), "%s/plain_dir/real_untracked.txt", repo);
        ASSERT_TRUE(write_text_file(p, "count me\n"));

        cwt_config_t cfg = default_cfg();
        cfg.check_untracked = true;
        cwt_entry_t entry;
        memset(&entry, 0, sizeof(entry));
        ag_arena_t scratch;
        ag_arena_init(&scratch, 65536);
        ASSERT_TRUE(cwt_git_inspect(repo, &cfg, &entry, &scratch));
        ASSERT_EQ_U64(entry.untracked_count, 1);
        ag_arena_destroy(&scratch);
    }

    // 2. Sparse-index 0040000 tree entry (trailing slash) skipped cleanly without false dirty/missing
    {
        char repo[CWT_MAX_PATH], gitdir[CWT_MAX_PATH], p[CWT_MAX_PATH];
        snprintf(repo, sizeof(repo), "%s/r5_sparse_idx", root);
        ASSERT_TRUE(mkdir(repo, 0755) == 0);
        snprintf(gitdir, sizeof(gitdir), "%s/.git", repo);
        ASSERT_TRUE(mkdir(gitdir, 0755) == 0);
        snprintf(p, sizeof(p), "%s/HEAD", gitdir);
        ASSERT_TRUE(write_text_file(p, "ref: refs/heads/main\n"));

        // Build minimal valid DIRC v2 index with 1 sparse-directory entry: mode=0040000, path="cone/"
        uint8_t idx[128] = {};
        memcpy(idx, "DIRC", 4);
        idx[7] = 2; // version 2
        idx[11] = 1; // 1 entry
        size_t off = 12;
        // mode = 0040000 (0x00004000) at offset +24
        idx[off + 26] = 0x40;
        idx[off + 27] = 0x00;
        // flags = name_len = 5 ("cone/") at offset +60 (40 + 20)
        idx[off + 61] = 5;
        memcpy(idx + off + 62, "cone/", 5);
        size_t raw_len = 62 + 5;
        size_t pad_len = (raw_len + 8u) & ~(size_t)7u;
        size_t total_len = 12 + pad_len + 20; // +20 byte trailing checksum

        snprintf(p, sizeof(p), "%s/index", gitdir);
        int fd = open(p, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
        ASSERT_TRUE(fd >= 0);
        ASSERT_TRUE(ag_write_all_fd(fd, (const char *)idx, total_len));
        close(fd);

        cwt_config_t cfg = default_cfg();
        cfg.check_untracked = true;
        cwt_entry_t entry;
        memset(&entry, 0, sizeof(entry));
        ag_arena_t scratch;
        ag_arena_init(&scratch, 65536);
        ASSERT_TRUE(cwt_git_inspect(repo, &cfg, &entry, &scratch));
        ASSERT_EQ_U64(entry.modified_count, 0);
        ASSERT_EQ_U64(entry.deleted_count, 0);
        ASSERT_EQ_U64(entry.untracked_count, 0);
        ag_arena_destroy(&scratch);
    }

    // 3. Bare repository discovery (HEAD + objects/ + worktrees/) via -w <bare.git> & container scan
    {
        char container[CWT_MAX_PATH], bare[CWT_MAX_PATH], wt[CWT_MAX_PATH], p[CWT_MAX_PATH];
        snprintf(container, sizeof(container), "%s/r5_bare_container", root);
        ASSERT_TRUE(mkdir(container, 0755) == 0);
        snprintf(bare, sizeof(bare), "%s/repo.git", container);
        ASSERT_TRUE(mkdir(bare, 0755) == 0);
        snprintf(p, sizeof(p), "%s/HEAD", bare);
        ASSERT_TRUE(write_text_file(p, "ref: refs/heads/main\n"));
        snprintf(p, sizeof(p), "%s/objects", bare);
        ASSERT_TRUE(mkdir(p, 0755) == 0);
        snprintf(p, sizeof(p), "%s/worktrees", bare);
        ASSERT_TRUE(mkdir(p, 0755) == 0);
        snprintf(p, sizeof(p), "%s/worktrees/wt1", bare);
        ASSERT_TRUE(mkdir(p, 0755) == 0);

        snprintf(wt, sizeof(wt), "%s/r5_bare_wt1", root);
        ASSERT_TRUE(mkdir(wt, 0755) == 0);
        snprintf(p, sizeof(p), "%s/.git", wt);
        char gitfile[CWT_MAX_PATH + 32];
        snprintf(gitfile, sizeof(gitfile), "gitdir: %s/worktrees/wt1\n", bare);
        ASSERT_TRUE(write_text_file(p, gitfile));

        snprintf(p, sizeof(p), "%s/worktrees/wt1/HEAD", bare);
        ASSERT_TRUE(write_text_file(p, "ref: refs/heads/main\n"));
        snprintf(p, sizeof(p), "%s/worktrees/wt1/commondir", bare);
        ASSERT_TRUE(write_text_file(p, "../..\n"));
        snprintf(p, sizeof(p), "%s/worktrees/wt1/gitdir", bare);
        char target_git[CWT_MAX_PATH + 16];
        snprintf(target_git, sizeof(target_git), "%s/.git\n", wt);
        ASSERT_TRUE(write_text_file(p, target_git));

        // Discover directly via -w <bare.git>
        cwt_config_t cfg = default_cfg();
        cfg.worktrees_mode = true;
        cwt_list_t list;
        cwt_list_init(&list);
        const char *inputs[1] = {bare};
        ASSERT_TRUE(cwt_discover(inputs, 1, &cfg, &list));
        ASSERT_EQ_U64(list.count, 1);
        ASSERT_STREQ(list.items[0].path, wt);
        cwt_list_destroy(&list);

        // Discover via parent container scan
        cfg.worktrees_mode = false;
        cwt_list_init(&list);
        const char *cinputs[1] = {container};
        ASSERT_TRUE(cwt_discover(cinputs, 1, &cfg, &list));
        ASSERT_EQ_U64(list.count, 1);
        ASSERT_STREQ(list.items[0].path, wt);
        cwt_list_destroy(&list);
    }

    g_passed++;
}

static void test_wishlist_features(const char *root) {
    // 1. Exact ahead/behind commit counts (linear ahead, linear behind, diverged, merge commit)
    {
        char repo[CWT_MAX_PATH], cmd[CWT_MAX_PATH * 3], fpath[CWT_MAX_PATH];
        snprintf(repo, sizeof(repo), "%s/wl_ab_repo", root);
        snprintf(cmd, sizeof(cmd),
                 "git init -q -b main '%s' && "
                 "git -C '%s' config user.email t@t && "
                 "git -C '%s' config user.name t",
                 repo, repo, repo);
        ASSERT_TRUE(run_cmd(cmd));

        // Base commit C0
        snprintf(fpath, sizeof(fpath), "%s/base.txt", repo);
        ASSERT_TRUE(write_text_file(fpath, "c0\n"));
        snprintf(cmd, sizeof(cmd), "git -C '%s' add base.txt && git -C '%s' commit -q -m c0", repo,
                 repo);
        ASSERT_TRUE(run_cmd(cmd));

        // Create upstream branch with 2 commits (U1, U2)
        snprintf(cmd, sizeof(cmd), "git -C '%s' checkout -q -b up_side", repo);
        ASSERT_TRUE(run_cmd(cmd));
        for (int i = 1; i <= 2; ++i) {
            snprintf(fpath, sizeof(fpath), "%s/up_%d.txt", repo, i);
            ASSERT_TRUE(write_text_file(fpath, "up\n"));
            snprintf(cmd, sizeof(cmd), "git -C '%s' add -A && git -C '%s' commit -q -m u%d", repo,
                     repo, i);
            ASSERT_TRUE(run_cmd(cmd));
        }
        char up_sha[128];
        snprintf(cmd, sizeof(cmd), "git -C '%s' rev-parse HEAD", repo);
        ASSERT_TRUE(run_cmd_capture(cmd, up_sha, sizeof(up_sha)));

        // Switch back to main and make 3 local commits (L1, L2, L3)
        snprintf(cmd, sizeof(cmd), "git -C '%s' checkout -q main", repo);
        ASSERT_TRUE(run_cmd(cmd));
        for (int i = 1; i <= 3; ++i) {
            snprintf(fpath, sizeof(fpath), "%s/loc_%d.txt", repo, i);
            ASSERT_TRUE(write_text_file(fpath, "loc\n"));
            snprintf(cmd, sizeof(cmd), "git -C '%s' add -A && git -C '%s' commit -q -m l%d", repo,
                     repo, i);
            ASSERT_TRUE(run_cmd(cmd));
        }
        snprintf(cmd, sizeof(cmd),
                 "git -C '%s' update-ref refs/remotes/origin/main '%s' && "
                 "git -C '%s' pack-refs --all && git -C '%s' gc --quiet",
                 repo, up_sha, repo, repo);
        ASSERT_TRUE(run_cmd(cmd));

        cwt_config_t cfg = default_cfg();
        cfg.check_ahead_behind = true;
        cwt_entry_t e;
        memset(&e, 0, sizeof(e));
        e.path = repo;
        ASSERT_TRUE(cwt_git_inspect(repo, &cfg, &e, nullptr));
        ASSERT_TRUE(e.ok);
        ASSERT_EQ_U64(e.upstream, CWT_UPSTREAM_DIVERGED);
        ASSERT_TRUE(e.has_ahead_behind);
        ASSERT_EQ_U64(e.ahead_count, 3);
        ASSERT_EQ_U64(e.behind_count, 2);

        // Verify JSON and table formatting for ↑3 ↓2
        cwt_list_t list;
        cwt_list_init(&list);
        const char *inputs[1] = {repo};
        ASSERT_TRUE(cwt_discover(inputs, 1, &cfg, &list));
        cwt_scan_all(&list, &cfg);
        ag_buf_t json, tbl;
        ag_buf_init(&json);
        ag_buf_init(&tbl);
        ASSERT_TRUE(cwt_format_json(&list, &cfg, &json));
        ASSERT_TRUE(strstr(json.data, "\"ahead\":3,\"behind\":2") != nullptr);
        ASSERT_TRUE(cwt_format_table(&list, &cfg, 1900000000, &tbl));
        ASSERT_TRUE(strstr(tbl.data, "\xe2\x86\x91" "3 \xe2\x86\x93" "2") != nullptr);
        ag_buf_destroy(&json);
        ag_buf_destroy(&tbl);
        cwt_list_destroy(&list);
    }

    // 2. Submodule HEAD-drift detection (0160000 gitlinks)
    {
        char sub_origin[CWT_MAX_PATH], super[CWT_MAX_PATH], cmd[CWT_MAX_PATH * 4],
            fpath[CWT_MAX_PATH];
        snprintf(sub_origin, sizeof(sub_origin), "%s/wl_sub_origin", root);
        snprintf(super, sizeof(super), "%s/wl_super_repo", root);
        snprintf(cmd, sizeof(cmd),
                 "git init -q -b main '%s' && "
                 "git -C '%s' config user.email t@t && git -C '%s' config user.name t && "
                 "git init -q -b main '%s' && "
                 "git -C '%s' config user.email t@t && git -C '%s' config user.name t",
                 sub_origin, sub_origin, sub_origin, super, super, super);
        ASSERT_TRUE(run_cmd(cmd));

        snprintf(fpath, sizeof(fpath), "%s/lib.txt", sub_origin);
        ASSERT_TRUE(write_text_file(fpath, "v1\n"));
        snprintf(cmd, sizeof(cmd),
                 "git -C '%s' add lib.txt && git -C '%s' commit -q -m sub_v1",
                 sub_origin, sub_origin);
        ASSERT_TRUE(run_cmd(cmd));

        snprintf(cmd, sizeof(cmd),
                 "git -C '%s' -c protocol.file.allow=always submodule -q add '%s' libs/sub && "
                 "git -C '%s' commit -q -m add_sub",
                 super, sub_origin, super);
        ASSERT_TRUE(run_cmd(cmd));

        // Clean initially
        cwt_config_t cfg = default_cfg();
        cwt_entry_t e;
        memset(&e, 0, sizeof(e));
        ASSERT_TRUE(cwt_git_inspect(super, &cfg, &e, nullptr));
        ASSERT_TRUE(!e.dirty);
        ASSERT_EQ_U64(e.modified_count, 0);

        // Advance submodule HEAD -> must detect drift (modified_count == 1, dirty == true)
        snprintf(fpath, sizeof(fpath), "%s/libs/sub/lib.txt", super);
        ASSERT_TRUE(write_text_file(fpath, "v2\n"));
        snprintf(cmd, sizeof(cmd),
                 "git -C '%s/libs/sub' config user.email t@t && "
                 "git -C '%s/libs/sub' config user.name t && "
                 "git -C '%s/libs/sub' add lib.txt && "
                 "git -C '%s/libs/sub' commit -q -m sub_v2",
                 super, super, super, super);
        ASSERT_TRUE(run_cmd(cmd));

        ASSERT_TRUE(cwt_git_inspect(super, &cfg, &e, nullptr));
        ASSERT_TRUE(e.dirty);
        ASSERT_EQ_U64(e.modified_count, 1);

        // Uninitialized empty submodule dir (remove .git inside libs/sub) -> stays clean!
        snprintf(fpath, sizeof(fpath), "%s/libs/sub/.git", super);
        ASSERT_TRUE(unlink(fpath) == 0);
        ASSERT_TRUE(cwt_git_inspect(super, &cfg, &e, nullptr));
        ASSERT_TRUE(!e.dirty);
        ASSERT_EQ_U64(e.modified_count, 0);
    }

    // 3. Locked & prunable worktrees
    {
        char repo[CWT_MAX_PATH], wt_lock[CWT_MAX_PATH], wt_prune[CWT_MAX_PATH],
            cmd[CWT_MAX_PATH * 3], fpath[CWT_MAX_PATH];
        snprintf(repo, sizeof(repo), "%s/wl_lp_main", root);
        snprintf(wt_lock, sizeof(wt_lock), "%s/wl_lp_locked", root);
        snprintf(wt_prune, sizeof(wt_prune), "%s/wl_lp_prunable", root);
        snprintf(cmd, sizeof(cmd),
                 "git init -q -b main '%s' && "
                 "git -C '%s' config user.email t@t && git -C '%s' config user.name t",
                 repo, repo, repo);
        ASSERT_TRUE(run_cmd(cmd));
        snprintf(fpath, sizeof(fpath), "%s/a.txt", repo);
        ASSERT_TRUE(write_text_file(fpath, "a\n"));
        snprintf(cmd, sizeof(cmd),
                 "git -C '%s' add a.txt && git -C '%s' commit -q -m init && "
                 "git -C '%s' worktree add -q -b b_lock '%s' && "
                 "git -C '%s' worktree lock --reason 'usb drive' '%s' && "
                 "git -C '%s' worktree add -q -b b_prune '%s'",
                 repo, repo, repo, wt_lock, repo, wt_lock, repo, wt_prune);
        ASSERT_TRUE(run_cmd(cmd));
        rm_rf(wt_prune); // delete directory without pruning

        cwt_config_t cfg = default_cfg();
        cfg.worktrees_mode = true;
        cwt_list_t list;
        cwt_list_init(&list);
        const char *inputs[1] = {repo};
        ASSERT_TRUE(cwt_discover(inputs, 1, &cfg, &list));
        ASSERT_EQ_U64(list.count, 3);
        cwt_scan_all(&list, &cfg);

        bool saw_lock = false, saw_prune = false;
        for (size_t i = 0; i < list.count; ++i) {
            const cwt_entry_t *it = &list.items[i];
            ASSERT_TRUE(it->ok);
            if (strcmp(it->name, "wl_lp_locked") == 0) {
                saw_lock = true;
                ASSERT_TRUE(it->is_locked);
                ASSERT_TRUE(!it->is_prunable);
                ASSERT_STREQ(it->lock_reason, "usb drive");
            } else if (strcmp(it->name, "wl_lp_prunable") == 0) {
                saw_prune = true;
                ASSERT_TRUE(it->is_prunable);
                ASSERT_STREQ(it->branch, "b_prune");
            }
        }
        ASSERT_TRUE(saw_lock && saw_prune);

        ag_buf_t json, tbl;
        ag_buf_init(&json);
        ag_buf_init(&tbl);
        ASSERT_TRUE(cwt_format_json(&list, &cfg, &json));
        ASSERT_TRUE(strstr(json.data, "\"locked\":true") != nullptr);
        ASSERT_TRUE(strstr(json.data, "\"lock_reason\":\"usb drive\"") != nullptr);
        ASSERT_TRUE(strstr(json.data, "\"prunable\":true") != nullptr);
        ASSERT_TRUE(cwt_format_table(&list, &cfg, 1900000000, &tbl));
        ASSERT_TRUE(strstr(tbl.data, "locked") != nullptr);
        ASSERT_TRUE(strstr(tbl.data, "prunable") != nullptr);
        ag_buf_destroy(&json);
        ag_buf_destroy(&tbl);
        cwt_list_destroy(&list);
    }

    // 4. .jj (Jujutsu) pure standalone, linked pointer, and colocated .git + .jj workspaces
    {
        char jj_cont[CWT_MAX_PATH], jj_main[CWT_MAX_PATH], jj_sec[CWT_MAX_PATH],
            jj_colo[CWT_MAX_PATH], p[CWT_MAX_PATH], cmd[CWT_MAX_PATH * 3];
        snprintf(jj_cont, sizeof(jj_cont), "%s/wl_jj_container", root);
        snprintf(jj_main, sizeof(jj_main), "%s/jj_main", jj_cont);
        snprintf(jj_sec, sizeof(jj_sec), "%s/jj_secondary", jj_cont);
        snprintf(jj_colo, sizeof(jj_colo), "%s/jj_colocated", jj_cont);
        ASSERT_TRUE(mkdir(jj_cont, 0755) == 0);

        // Standalone .jj workspace
        ASSERT_TRUE(mkdir(jj_main, 0755) == 0);
        snprintf(p, sizeof(p), "%s/.jj", jj_main);
        ASSERT_TRUE(mkdir(p, 0755) == 0);
        snprintf(p, sizeof(p), "%s/.jj/repo", jj_main);
        ASSERT_TRUE(mkdir(p, 0755) == 0);
        snprintf(p, sizeof(p), "%s/.jj/working_copy", jj_main);
        ASSERT_TRUE(mkdir(p, 0755) == 0);

        // Secondary .jj workspace (.jj/repo pointer file)
        ASSERT_TRUE(mkdir(jj_sec, 0755) == 0);
        snprintf(p, sizeof(p), "%s/.jj", jj_sec);
        ASSERT_TRUE(mkdir(p, 0755) == 0);
        snprintf(p, sizeof(p), "%s/.jj/working_copy", jj_sec);
        ASSERT_TRUE(mkdir(p, 0755) == 0);
        snprintf(p, sizeof(p), "%s/.jj/repo", jj_sec);
        char target[CWT_MAX_PATH + 16];
        snprintf(target, sizeof(target), "%s/.jj/repo", jj_main);
        ASSERT_TRUE(write_text_file(p, target));

        // Colocated .git + .jj repository
        snprintf(cmd, sizeof(cmd),
                 "git init -q -b main '%s' && "
                 "git -C '%s' config user.email t@t && git -C '%s' config user.name t",
                 jj_colo, jj_colo, jj_colo);
        ASSERT_TRUE(run_cmd(cmd));
        snprintf(p, sizeof(p), "%s/hello.txt", jj_colo);
        ASSERT_TRUE(write_text_file(p, "hi\n"));
        snprintf(cmd, sizeof(cmd), "git -C '%s' add hello.txt && git -C '%s' commit -q -m init",
                 jj_colo, jj_colo);
        ASSERT_TRUE(run_cmd(cmd));
        snprintf(p, sizeof(p), "%s/.jj", jj_colo);
        ASSERT_TRUE(mkdir(p, 0755) == 0);
        snprintf(p, sizeof(p), "%s/.jj/repo", jj_colo);
        ASSERT_TRUE(mkdir(p, 0755) == 0);

        cwt_config_t cfg = default_cfg();
        cwt_list_t list;
        cwt_list_init(&list);
        const char *inputs[1] = {jj_cont};
        ASSERT_TRUE(cwt_discover(inputs, 1, &cfg, &list));
        ASSERT_EQ_U64(list.count, 3);
        cwt_scan_all(&list, &cfg);
        cwt_sort_entries(&list, &cfg);

        // Alphabetical: jj_colocated, jj_main, jj_secondary
        ASSERT_STREQ(list.items[0].name, "jj_colocated");
        ASSERT_TRUE(list.items[0].ok && !list.items[0].is_jj && list.items[0].has_jj);
        ASSERT_STREQ(list.items[0].branch, "main");

        ASSERT_STREQ(list.items[1].name, "jj_main");
        ASSERT_TRUE(list.items[1].ok && list.items[1].is_jj && !list.items[1].is_linked);

        ASSERT_STREQ(list.items[2].name, "jj_secondary");
        ASSERT_TRUE(list.items[2].ok && list.items[2].is_jj && list.items[2].is_linked);

        ag_buf_t json;
        ag_buf_init(&json);
        ASSERT_TRUE(cwt_format_json(&list, &cfg, &json));
        ASSERT_TRUE(strstr(json.data, "\"vcs\":\"jj\"") != nullptr);
        ASSERT_TRUE(strstr(json.data, "\"vcs\":\"git\",\"has_jj\":true") != nullptr);
        ag_buf_destroy(&json);
        cwt_list_destroy(&list);
    }

    g_passed++;
}

int main(void) {
    test_path_normalize();

    char tmpl[] = "/tmp/cwt_test_XXXXXX";
    char *root = mkdtemp(tmpl);
    if (root == nullptr) {
        fprintf(stderr, "mkdtemp failed: %s\n", strerror(errno));
        return 1;
    }

    test_git_repo_worktrees_and_index_versions(root);
    test_discovery_size_sort_and_format(root);
    test_fuzz_regressions(root);
    test_parallel_bulk_and_pruned_tree_diff(root);
    test_round3_security_regressions(root);
    test_round5_upstream_regressions(root);
    test_wishlist_features(root);

    rm_rf(root);

    printf("cwt_tests: %d passed, %d failed\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
