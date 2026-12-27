#pragma once

#include "common.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define CUNIQ_EMPTY_SLOT UINT32_MAX

typedef enum {
    CUNIQ_ALL_DUP_NONE = 0,
    CUNIQ_ALL_DUP_PREPEND = 1,
    CUNIQ_ALL_DUP_SEPARATE = 2,
} cuniq_all_dup_mode_t;

typedef enum {
    CUNIQ_GROUP_NONE = 0,
    CUNIQ_GROUP_SEPARATE = 1,
    CUNIQ_GROUP_PREPEND = 2,
    CUNIQ_GROUP_APPEND = 3,
    CUNIQ_GROUP_BOTH = 4,
} cuniq_group_mode_t;

typedef struct {
    bool count;
    bool repeated;
    bool all_repeated;
    cuniq_all_dup_mode_t all_dup_mode;
    cuniq_group_mode_t group_mode;
    bool unique;
    bool ignore_case;
    bool zero_terminated;
    bool unsorted;
    bool has_top;
    uint64_t top_n;
    bool has_check_chars;
    size_t skip_fields;
    size_t skip_chars;
    size_t check_chars;
} cuniq_cfg_t;

static inline void cuniq_cfg_init(cuniq_cfg_t *cfg) {
    memset(cfg, 0, sizeof(*cfg));
}

// Fast 64-bit Wyhash-style hashing (case-sensitive and ASCII case-insensitive)
[[nodiscard]] uint64_t cuniq_hash_bytes(const char *data, size_t len);
[[nodiscard]] uint64_t cuniq_hash_bytes_icase(const char *data, size_t len);

// SIMD-accelerated byte equality, ASCII case-insensitive equality & delimiter search
[[nodiscard]] bool cuniq_bytes_eq(const char *a, const char *b, size_t len);
[[nodiscard]] bool cuniq_eq_icase(const char *a, const char *b, size_t len);
[[nodiscard]] const char *cuniq_find_delim(const char *buf, const char *end, uint8_t delim);

// Extract comparison key slice according to -f, -s, -w
void cuniq_extract_key(const cuniq_cfg_t *cfg, const char *line, size_t len, const char **key_out,
                       size_t *klen_out);

// Fast custom "%7llu " count formatter (returns byte count written into dst)
size_t cuniq_fmt_count(char dst[static 24], uint64_t count);

// SwissTable 16-byte SIMD control-byte open-addressed order-preserving hash table
// for --unsorted and --top N
#define CUNIQ_CTRL_EMPTY 0x80u

typedef struct {
    const char *line;
    size_t line_len;
    uint32_t next;
} cuniq_occ_t;

typedef struct {
    uint64_t hash;
    uint64_t count;
    const char *line;
    size_t line_len;
    size_t key_off;
    size_t key_len;
    uint32_t occ_head;
    uint32_t occ_tail;
} cuniq_entry_t;

typedef struct {
    uint8_t *ctrl;       // slot_cap + 32 mirrored control bytes (0x80 = empty, 0x00..0x7F = h2)
    uint32_t *slot_idx;  // slot_cap indices into entries[]
    size_t slot_cap;
    cuniq_entry_t *entries;
    size_t entry_len;
    size_t entry_cap;
    cuniq_occ_t *occs;
    size_t occ_len;
    size_t occ_cap;
    ag_arena_t arena;
    bool ignore_case;
    bool copy_lines;
    bool track_all_dups;
} cuniq_table_t;

[[nodiscard]] bool cuniq_table_init(cuniq_table_t *t, size_t initial_cap, bool ignore_case,
                                    bool copy_lines, bool track_all_dups);
void cuniq_table_destroy(cuniq_table_t *t);

// Insert or increment line. Sets *is_new_out = true iff this key was not previously present.
[[nodiscard]] bool cuniq_table_insert(cuniq_table_t *t, const char *line, size_t line_len,
                                      size_t key_off, size_t key_len, bool *is_new_out);

// Compute top-N entry indices sorted by (count DESC, first_seen ASC), filtered by -d / -u.
// Caller must free(*indices_out).
[[nodiscard]] bool cuniq_table_top_n(const cuniq_table_t *t, uint64_t top_n, bool only_repeated,
                                     bool only_unique, uint32_t **indices_out, size_t *count_out);

// Core execution engine (returns 0 on success, non-zero on error)
int cuniq_run_fd(const cuniq_cfg_t *cfg, int in_fd, int out_fd);
int cuniq_run_paths(const cuniq_cfg_t *cfg, const char *in_path, const char *out_path);
