#pragma once

#include "common.h"

typedef enum : uint8_t {
    CDU_SYMLINK_NONE = 0, // -P (default)
    CDU_SYMLINK_ARGS = 1, // -H (dereference command-line operands only)
    CDU_SYMLINK_ALL = 2,  // -L (dereference all symlinks, cycle-safe)
} cdu_symlink_mode_t;

typedef enum : uint8_t {
    CDU_SORT_SIZE = 0,
    CDU_SORT_NAME = 1,
    CDU_SORT_COUNT = 2,
} cdu_sort_key_t;

typedef enum : uint8_t {
    CDU_MODE_AUTO = 0,       // TUI if TTY, ranked summary otherwise
    CDU_MODE_TUI,
    CDU_MODE_SUMMARY,        // ranked summary (--no-tui, -h, --top, etc.)
    CDU_MODE_DU_LINES,       // GNU du line format (-s, -c, -k, -m, -b, -B, -S, --inodes, --time)
    CDU_MODE_FLAT,           // --flat
    CDU_MODE_TREE,           // --tree
    CDU_MODE_BY_EXT,         // --by-ext only
    CDU_MODE_PATHS_ONLY,     // --paths-only / -0
    CDU_MODE_JSON,           // --json
    CDU_MODE_EXPORT_NCDU,    // -o FILE
} cdu_output_mode_t;

typedef struct {
    char **paths;
    size_t path_count;

    char **excludes;
    size_t exclude_count;

    cdu_output_mode_t mode;
    cdu_symlink_mode_t symlink_mode;
    cdu_sort_key_t sort_key;

    uint32_t threads;        // -j N (0 = auto)
    uint32_t top_n;          // --top N (default 20; 0 = unlimited)
    bool has_top;

    int32_t max_depth;       // -d N (-1 = unlimited)
    bool has_max_depth;

    uint64_t min_bytes;      // --min-bytes SIZE
    bool has_min_bytes;

    int64_t threshold;       // -t SIZE (negative = <= |SIZE|)
    bool has_threshold;

    uint64_t block_size;     // -k (1024), -m (1048576), -b (1), -B SIZE (default 1024 for du-lines)
    bool has_block_size;
    bool block_size_si;
    char block_size_suffix;  // optional suffix printed by -B1K etc.

    bool apparent;           // -a / --apparent / -b
    bool si;                 // --si (base 1000)
    bool human;              // -h / --human-readable
    bool summarize;          // -s / --summarize
    bool total;              // -c / --total
    bool separate_dirs;      // -S / --separate-dirs
    bool inodes;             // --inodes
    bool show_time;          // --time
    bool count_links;        // -l / --count-links
    bool one_fs;             // -x / --one-file-system
    bool exclude_caches;     // --exclude-caches
    bool exclude_kernfs;     // --exclude-kernfs
    bool exclude_firmlinks;  // --exclude-firmlinks (macOS APFS firmlinks)
    bool shared_blocks;      // --shared-blocks (APFS clone / Linux reflink extent dedup)
    bool print0;             // -0 / --print0
    bool by_ext;             // --by-ext
    bool flat;               // --flat
    bool tree;               // --tree
    bool paths_only;         // --paths-only
    bool json;               // --json
    bool no_tui;             // --no-tui
    bool read_only;          // -r / --read-only
    bool du_style_requested; // any of -s, -c, -k, -m, -b, -B, -S, --inodes, --time

    char *export_file;       // -o / --export-json FILE
    char *import_file;       // -f / --import-file FILE

    bool show_help;
    bool show_version;
} cdu_config_t;

int cdu_cli_parse(int argc, char **argv, cdu_config_t *cfg);
void cdu_config_destroy(cdu_config_t *cfg);
void cdu_cli_print_help(void);
void cdu_cli_print_version(void);
