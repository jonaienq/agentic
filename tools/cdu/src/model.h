#pragma once

#include "common.h"

typedef enum : uint8_t {
    CDU_NODE_FILE = 0,
    CDU_NODE_DIR = 1,
    CDU_NODE_SYMLINK = 2,
    CDU_NODE_OTHER = 3,
} cdu_node_kind_t;

enum : uint8_t {
    CDU_NF_NONE = 0,
    CDU_NF_ERROR = 1u << 0,        // unreadable dir / stat error
    CDU_NF_EXCLUDED = 1u << 1,     // excluded or cache dir
    CDU_NF_HARDLINK = 1u << 2,     // nlink > 1 or -L deref candidate
    CDU_NF_DUP_ZERO = 1u << 3,     // hardlink duplicate whose bytes were charged to primary name
    CDU_NF_ROOT = 1u << 4,         // top-level operand root
    CDU_NF_SEEDED = 1u << 5,       // dir sub_* pre-seeded with non-stored/collapsed entries
    CDU_NF_COLLAPSED_HL = 1u << 6, // hardlink attached to keep_depth ancestor (LCA only, do not list)
};

constexpr uint32_t CDU_NO_NODE = UINT32_MAX;

// Compact flat tree node (cache-friendly, indexed by uint32_t)
typedef struct {
    uint32_t parent;      // CDU_NO_NODE for roots
    uint32_t first_child; // CDU_NO_NODE if none
    uint32_t next_sibling;// CDU_NO_NODE if last
    uint32_t depth;

    uint32_t name_off;    // offset into forest->names byte pool
    uint32_t name_len;

    uint64_t disk_bytes;     // own allocated bytes (512 * st_blocks or APFS allocsize)
    uint64_t apparent_bytes; // own logical size (st_size)

    uint64_t sub_disk_bytes;     // subtree total allocated bytes (filled by finalize)
    uint64_t sub_apparent_bytes; // subtree total apparent bytes (filled by finalize)
    uint64_t sub_files;          // subtree file count (non-dir)
    uint64_t sub_dirs;           // subtree dir count (excluding self)
    uint64_t sub_inodes;         // subtree deduplicated inode count (including self)

    uint64_t dev;
    uint64_t ino;
    int64_t mtime;       // own mtime (seconds since epoch)
    int64_t sub_mtime;   // max mtime in subtree

    cdu_node_kind_t kind;
    uint8_t flags;
    uint16_t err_no;     // errno if CDU_NF_ERROR
} cdu_node_t;

typedef struct {
    char *ext;
    uint32_t ext_len;
    uint64_t bytes;
    uint64_t count;
} cdu_ext_stat_t;

typedef struct {
    cdu_node_t *nodes;
    uint32_t node_count;
    uint32_t node_cap;

    char *names;         // packed NUL-terminated name bytes
    size_t names_len;
    size_t names_cap;

    uint32_t *roots;     // root node indices in operand order
    uint32_t root_count;
    uint32_t root_cap;

    cdu_ext_stat_t *pre_exts; // pre-aggregated nlink==1 extensions in stream_summary mode
    size_t pre_ext_count;
    uint64_t summary_extra_file_rows; // eligible files omitted from nodes[] due to Top-K culling

    uint64_t total_errors;
    bool had_error;
    bool has_pre_exts;
    bool trust_hardlink_flag; // if true & root_count==1, only CDU_NF_HARDLINK nodes need dedup
} cdu_forest_t;

// Summary result for zero-tree fast path (`sum_fast` mode)
typedef struct {
    char *path;
    uint64_t disk_bytes;
    uint64_t apparent_bytes;
    uint64_t files;
    uint64_t dirs;
    uint64_t inodes;
    int64_t max_mtime;
    int err_no;
    bool ok;
} cdu_root_sum_t;

typedef struct {
    cdu_root_sum_t *roots;
    size_t root_count;
    uint64_t total_errors;
    bool had_error;
} cdu_sum_result_t;

// Forest lifecycle & construction
void cdu_forest_init(cdu_forest_t *f);
void cdu_forest_destroy(cdu_forest_t *f);
uint32_t cdu_forest_add_node(cdu_forest_t *f, uint32_t parent, const char *name, size_t name_len,
                             cdu_node_kind_t kind);
bool cdu_forest_add_root(cdu_forest_t *f, uint32_t root_idx);

// Build full path for node `idx` into `out` (resetting `out->len = 0` first)
void cdu_forest_build_path(const cdu_forest_t *f, uint32_t idx, cdu_buf_t *out);

// Finalize forest: sort children deterministically (optional), deduplicate hardlinks via LCA
// charging (when count_links == false), and roll up subtree disk/apparent/files/dirs/inodes/mtime.
void cdu_forest_finalize(cdu_forest_t *f, bool count_links);

// Remove a node (file or directory subtree) from an in-memory forest, updating ancestor totals
// and promoting any surviving hardlink sibling (CDU_NF_DUP_ZERO) with matching (dev, ino).
void cdu_forest_remove_node(cdu_forest_t *f, uint32_t target);

// Sum result lifecycle
void cdu_sum_result_destroy(cdu_sum_result_t *res);

// Human size formatting helpers
// `du_style`: true -> GNU du compact style ("4.0K", "12M", "1.5G"), false -> ranked ("4.0 KiB" / "4.0 kB")
void cdu_fmt_size(char *dst, size_t cap, uint64_t bytes, bool si, bool du_style);
void cdu_fmt_count(char *dst, size_t cap, uint64_t count, bool si);
void cdu_fmt_time(char *dst, size_t cap, int64_t epoch_sec);

// Extract lowercased file extension (peeling trailing numeric segments like .1, .2)
size_t cdu_extract_ext_lower(const char *name, size_t len, bool is_root_path, char *out,
                             size_t cap);
