#pragma once

#include "common.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

constexpr size_t CWT_MAX_PATH = 4096;
constexpr size_t CWT_MAX_NAME = 256;
constexpr size_t CWT_MAX_BRANCH = 256;
constexpr size_t CWT_MAX_SHA = 65;

typedef enum {
    CWT_STATE_NORMAL = 0,
    CWT_STATE_MERGE,
    CWT_STATE_REBASE,
    CWT_STATE_CHERRY_PICK,
    CWT_STATE_REVERT,
    CWT_STATE_BISECT,
} cwt_state_t;

typedef enum {
    CWT_UPSTREAM_UNKNOWN = 0,
    CWT_UPSTREAM_NONE,
    CWT_UPSTREAM_SYNCED,
    CWT_UPSTREAM_DIVERGED,
} cwt_upstream_t;

typedef enum {
    CWT_SORT_NAME = 0,
    CWT_SORT_MTIME,
    CWT_SORT_SIZE,
} cwt_sort_t;

typedef struct {
    const char *glob_pattern;
    cwt_sort_t sort_by;
    int threads;
    bool worktrees_mode;
    bool check_untracked;
    bool check_ahead_behind;
    bool calc_target_size;
    bool calc_full_size;
    bool dirty_only;
    bool json_output;
    bool pulse_mode;
    bool include_commit_info;
} cwt_config_t;

// Cache-line aligned so concurrent workers writing disjoint slots never false-share.
typedef struct {
    alignas(AG_CACHE_LINE) char *path;
    const char *hint_git_dir;
    const char *hint_common_dir;
    int64_t mtime;
    int64_t commit_mtime;
    int64_t edit_mtime;
    uint64_t staged_count;
    uint64_t modified_count;
    uint64_t deleted_count;
    uint64_t untracked_count;
    uint64_t size_bytes;
    uint64_t target_bytes;
    uint32_t ahead_count;
    uint32_t behind_count;
    cwt_state_t state;
    cwt_upstream_t upstream;
    bool has_ahead_behind;
    bool is_linked;
    bool hint_is_linked;
    bool is_detached;
    bool is_locked;
    bool hint_is_locked;
    bool is_prunable;
    bool hint_is_prunable;
    bool is_jj;
    bool hint_is_jj;
    bool has_jj;
    bool dirty;
    bool ok;
    char name[CWT_MAX_NAME];
    char branch[CWT_MAX_BRANCH];
    char sha[CWT_MAX_SHA];
    char lock_reason[128];
    char commit_subject[128];
} cwt_entry_t;

typedef struct {
    cwt_entry_t *items;
    size_t count;
    size_t cap;
    ag_arena_t arena;
} cwt_list_t;

// --- git_fast.c ---
const char *cwt_state_str(cwt_state_t state);
const char *cwt_upstream_str(cwt_upstream_t upstream);

bool cwt_path_normalize(const char *src, char *dst, size_t dst_cap);
bool cwt_path_join_normalize(const char *base, const char *rel, char *dst, size_t dst_cap);

bool cwt_git_resolve_dirs(const char *wt_path, char *git_dir_out, size_t git_dir_cap,
                          char *common_dir_out, size_t common_dir_cap, bool *is_linked_out);
bool cwt_is_jj_workspace(const char *dir_path);

typedef struct cwt_common_cache cwt_common_cache_t;

cwt_common_cache_t *cwt_common_cache_create(void);
void cwt_common_cache_destroy(cwt_common_cache_t *cache);

bool cwt_git_inspect(const char *wt_path, const cwt_config_t *cfg, cwt_entry_t *out,
                     ag_arena_t *scratch);
bool cwt_git_inspect_cached(const char *wt_path, const cwt_config_t *cfg, cwt_entry_t *out,
                            ag_arena_t *scratch, cwt_common_cache_t *cache);
bool cwt_git_inspect_ext(const char *wt_path, const cwt_config_t *cfg, cwt_entry_t *out,
                         ag_arena_t *scratch, cwt_common_cache_t *cache, int intra_threads);

// --- scan.c ---
void cwt_list_init(cwt_list_t *list);
void cwt_list_destroy(cwt_list_t *list);

bool cwt_discover(const char *const *inputs, size_t input_count, const cwt_config_t *cfg,
                  cwt_list_t *out);

uint64_t cwt_dir_disk_usage(const char *dir_path, uint64_t *target_bytes_out,
                            const char *target_subdir_name);

void cwt_scan_all(cwt_list_t *list, const cwt_config_t *cfg);
void cwt_sort_entries(cwt_list_t *list, const cwt_config_t *cfg);

bool cwt_format_json(const cwt_list_t *list, const cwt_config_t *cfg, ag_buf_t *out);
bool cwt_format_table(const cwt_list_t *list, const cwt_config_t *cfg, int64_t now_sec,
                      ag_buf_t *out);
