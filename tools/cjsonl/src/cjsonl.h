#pragma once

#include "common.h"

#include <stdint.h>
#include <sys/types.h>

// Streaming and parallelism constants
constexpr size_t CJSONL_STREAM_BUF_SIZE = 256u * 1024u;
constexpr size_t CJSONL_PARALLEL_THRESHOLD = 4u * 1024u * 1024u;
constexpr size_t CJSONL_WAVE_CHUNK_SIZE = 2u * 1024u * 1024u;
constexpr uint16_t CJSONL_INVALID_SLOT = 0xFFFFu;
constexpr uint16_t CJSONL_INVALID_NODE = 0xFFFFu;
constexpr size_t CJSONL_MAX_SLOTS = 128u;
constexpr size_t CJSONL_MAX_NODES = 256u;
constexpr size_t CJSONL_MAX_DEPTH = 32u;
constexpr size_t CJSONL_MAX_PREDS = 64u;
constexpr size_t CJSONL_MAX_FIELDS = 64u;
constexpr size_t CJSONL_MAX_THREADS = 64u;

// Extracted JSON value classification (zero-DOM raw slice into line buffer)
typedef enum : uint8_t {
    CJSONL_VAL_MISSING = 0,
    CJSONL_VAL_NULL,
    CJSONL_VAL_BOOL,
    CJSONL_VAL_NUMBER,
    CJSONL_VAL_STRING,
    CJSONL_VAL_OBJECT,
    CJSONL_VAL_ARRAY,
} cjsonl_val_kind_t;

typedef struct {
    const char *raw;   // Raw JSON token (for STRING, includes surrounding quotes)
    uint32_t raw_len;  // Byte length of raw JSON token
    cjsonl_val_kind_t kind;
    bool has_escapes;  // Valid when kind == CJSONL_VAL_STRING
} cjsonl_val_t;

// Compiled field extraction trie (built once before scanning)
typedef struct {
    const char *key;
    uint16_t key_len;
    uint16_t child_node;  // CJSONL_INVALID_NODE if leaf-only
    uint16_t slot_id;     // CJSONL_INVALID_SLOT if intermediate-only
    uint16_t next_sib;    // Linked list of children under parent node
    int32_t array_index;  // >= 0 if key is a non-negative integer array index, else -1
    uint8_t first_byte;
} cjsonl_trie_edge_t;

typedef struct {
    uint16_t first_edge;
    uint8_t has_array_edge;
    uint64_t first_byte_mask[4];  // 256-bit quick-reject mask on first key byte
} cjsonl_trie_node_t;

typedef struct {
    cjsonl_trie_node_t nodes[CJSONL_MAX_NODES];
    cjsonl_trie_edge_t edges[CJSONL_MAX_NODES];
    uint16_t node_count;
    uint16_t edge_count;
    uint16_t slot_count;
    uint16_t required_slots;    // Slots required for early-exit (excluding auto-ts candidates)
    bool auto_ts;               // Auto-detect ts/timestamp/time/@timestamp
    uint16_t auto_ts_slots[4];  // Slot IDs for ts, timestamp, time, @timestamp
    uint16_t slot_edge[CJSONL_MAX_SLOTS];  // Edge index for top-level flat slots
    uint8_t slot_is_required[CJSONL_MAX_SLOTS];
    uint8_t slot_is_auto_ts[CJSONL_MAX_SLOTS];
    ag_arena_t arena;
} cjsonl_plan_t;

typedef struct {
    cjsonl_val_t vals[CJSONL_MAX_SLOTS];
} cjsonl_row_t;

// Predicate operators
typedef enum : uint8_t {
    CJSONL_OP_EQ = 0,
    CJSONL_OP_NE,
    CJSONL_OP_GT,
    CJSONL_OP_GE,
    CJSONL_OP_LT,
    CJSONL_OP_LE,
    CJSONL_OP_CONTAINS,
    CJSONL_OP_NOT_CONTAINS,
    CJSONL_OP_EXISTS,
    CJSONL_OP_REGEX,
    CJSONL_OP_NOT_REGEX,
} cjsonl_pred_op_t;

typedef struct {
    uint16_t slot_id;
    cjsonl_pred_op_t op;
    const char *rhs;
    size_t rhs_len;
    double rhs_num;
    int64_t rhs_i64;
    bool rhs_is_num;
    bool rhs_is_i64;
    bool rhs_is_null;
    bool can_prefilter;  // Safe to use SIMD raw-line substring prefilter
    void *re_handle;     // Compiled regex handle (PCRE2 or POSIX ERE), freed by cjsonl_cfg_destroy
} cjsonl_pred_t;

// Output mode
typedef enum : uint8_t {
    CJSONL_OUT_JSONL = 0,
    CJSONL_OUT_TSV,
    CJSONL_OUT_RAW,
    CJSONL_OUT_CSV,
} cjsonl_out_fmt_t;

typedef enum : uint8_t {
    CJSONL_MODE_SLICE = 0,
    CJSONL_MODE_COUNT,
    CJSONL_MODE_STATS,
    CJSONL_MODE_SCHEMA,
    CJSONL_MODE_LAST_TS,
} cjsonl_mode_t;

// Configuration compiled from CLI options
typedef struct {
    cjsonl_plan_t plan;

    cjsonl_pred_t preds[CJSONL_MAX_PREDS];
    size_t pred_count;
    uint64_t pred_slot_mask[2];  // 128-bit bitset of slots referenced by preds
    bool has_prefilter;          // True if at least one pred has can_prefilter == true

    // Timestamp filtering
    bool has_since;
    bool has_until;
    int64_t since_ns;
    int64_t until_ns;
    uint16_t ts_slot;  // CJSONL_INVALID_SLOT when auto-detecting

    // Field projection
    const char *field_names[CJSONL_MAX_FIELDS];
    uint16_t field_slots[CJSONL_MAX_FIELDS];
    size_t field_count;
    cjsonl_out_fmt_t out_fmt;

    // Slicing
    bool has_head;
    bool has_tail;
    uint64_t head_n;
    uint64_t tail_n;

    // Mode & aggregation
    cjsonl_mode_t mode;
    bool json_output;

    const char *stats_field;
    uint16_t stats_slot;

    const char *group_field;
    uint16_t group_slot;

    // Distinct & Top-N
    bool distinct_mode;
    const char *distinct_field;
    uint16_t distinct_slot;

    bool has_top;
    uint64_t top_n;

    // Execution
    size_t threads;  // 0 = auto
} cjsonl_cfg_t;

// Contiguous double vector for exact percentiles
typedef struct {
    double *data;
    size_t len;
    size_t cap;
} cjsonl_dvec_t;

// Summary statistics
typedef struct {
    uint64_t count;
    uint64_t nulls;
    uint64_t missing;
    double sum;
    double min;
    double mean;
    double stddev;
    double p50;
    double p90;
    double p95;
    double p99;
    double p999;
    double max;
} cjsonl_stats_t;

// SwissTable 16-byte SIMD control-byte hash table for --group-by / --distinct
constexpr uint8_t CJSONL_HT_CTRL_EMPTY = 0x80u;

typedef struct {
    uint64_t hash;
    const char *key;
    uint32_t key_len;
    uint32_t _pad;
    uint64_t count;
    uint64_t nulls;
    uint64_t missing;
    cjsonl_dvec_t samples;
    double sum;
    double min;
    double max;
} cjsonl_ht_slot_t;

typedef struct {
    uint8_t *ctrl;  // cap + 32 control bytes (0x80 = empty, 0x00..0x7F = H2)
    cjsonl_ht_slot_t *slots;
    size_t cap;  // Always power of 2 (>= 32)
    size_t len;
    bool track_samples;
    ag_arena_t arena;
} cjsonl_ht_t;

typedef struct {
    const char *group;
    uint32_t group_len;
    uint64_t count;
    cjsonl_stats_t stats;
} cjsonl_group_result_t;

// --- extract.c ---
const char *cjsonl_find_byte(const char *buf, size_t len, uint8_t needle);
void cjsonl_plan_init(cjsonl_plan_t *plan);
void cjsonl_plan_destroy(cjsonl_plan_t *plan);
uint16_t cjsonl_plan_add_path(cjsonl_plan_t *plan, const char *path, bool is_auto_ts);
bool cjsonl_plan_enable_auto_ts(cjsonl_plan_t *plan);

void cjsonl_extract_line(const cjsonl_plan_t *plan, const char *line, size_t len,
                         cjsonl_row_t *row);
bool cjsonl_parse_double(const char *s, size_t len, double *out);
bool cjsonl_parse_ts_ns(const char *s, size_t len, int64_t *out_ns);
bool cjsonl_extract_ts_ns(const cjsonl_cfg_t *cfg, const cjsonl_row_t *row, int64_t *out_ns);
bool cjsonl_extract_ts_raw_and_ns(const cjsonl_cfg_t *cfg, const cjsonl_row_t *row,
                                  const char **raw_out, size_t *raw_len_out, int64_t *out_ns);
size_t cjsonl_unescape_json_str(const char *src, size_t len, char *dst, size_t dst_cap);

bool cjsonl_parse_pred(cjsonl_cfg_t *cfg, const char *expr, char *err_buf, size_t err_cap);
void cjsonl_free_pred_regexes(cjsonl_cfg_t *cfg);
bool cjsonl_line_prefilter(const cjsonl_cfg_t *cfg, const char *line, size_t len);
bool cjsonl_eval_row(const cjsonl_cfg_t *cfg, const cjsonl_row_t *row);
bool cjsonl_extract_and_filter(const cjsonl_cfg_t *cfg, const char *line, size_t len,
                               cjsonl_row_t *row);
bool cjsonl_extract_single_number(const cjsonl_cfg_t *cfg, uint16_t slot_id, const char *line,
                                  size_t len, double *out_val);

// Single-pass buffer scanners for flat top-level NDJSON slices (return false only on OOM)
bool cjsonl_can_fast_flat_count_num(const cjsonl_cfg_t *cfg);
uint64_t cjsonl_scan_buf_count_flat_num(const cjsonl_cfg_t *cfg, const char *buf, size_t len);
bool cjsonl_can_fast_flat_stats(const cjsonl_cfg_t *cfg);
bool cjsonl_scan_buf_stats_flat(const cjsonl_cfg_t *cfg, const char *buf, size_t len,
                                cjsonl_dvec_t *samples, uint64_t *count_io, double *sum_io,
                                double *min_io, double *max_io);
bool cjsonl_scan_buf_stats_flat_ex(const cjsonl_cfg_t *cfg, const char *buf, size_t len,
                                   cjsonl_dvec_t *samples, uint64_t *count_io,
                                   uint64_t *nulls_io, uint64_t *missing_io, double *sum_io,
                                   double *min_io, double *max_io);
bool cjsonl_can_fast_flat_groupby_stats(const cjsonl_cfg_t *cfg);
bool cjsonl_scan_buf_groupby_stats_flat(const cjsonl_cfg_t *cfg, const char *buf, size_t len,
                                        cjsonl_ht_t *ht, uint64_t *count_io);
// Single-pass line filter for flat 1-pred raw slice: sets *nl_out and returns match bool
bool cjsonl_filter_flat_num_line_in_buf(const cjsonl_cfg_t *cfg, const char *line,
                                        const char *buf_end, const char **nl_out);
bool cjsonl_can_fast_flat_filter_proj(const cjsonl_cfg_t *cfg);
bool cjsonl_filter_flat_proj_line_in_buf(const cjsonl_cfg_t *cfg, const char *line,
                                         const char *buf_end, cjsonl_row_t *row,
                                         const char **nl_out);

// --- stats.c ---
extern _Atomic uint64_t g_cjsonl_hash_seed;
uint64_t cjsonl_hash_key_public(const char *data, size_t len);
void cjsonl_dvec_init(cjsonl_dvec_t *v);
void cjsonl_dvec_destroy(cjsonl_dvec_t *v);
bool cjsonl_dvec_reserve(cjsonl_dvec_t *v, size_t extra);
bool cjsonl_dvec_reserve_exact(cjsonl_dvec_t *v, size_t extra);
bool cjsonl_dvec_push_slow(cjsonl_dvec_t *v, double val);
bool cjsonl_dvec_append(cjsonl_dvec_t *dst, const cjsonl_dvec_t *src);

AG_INLINE bool cjsonl_dvec_push(cjsonl_dvec_t *v, double val) {
    if (AG_LIKELY(v->len < v->cap)) {
        v->data[v->len++] = val;
        return true;
    }
    return cjsonl_dvec_push_slow(v, val);
}

void cjsonl_compute_stats(double *vals, size_t n, cjsonl_stats_t *out);
void cjsonl_compute_stats_with_bounds(double *vals, size_t n, double sum, double min_v,
                                      double max_v, cjsonl_stats_t *out);

void cjsonl_ht_init(cjsonl_ht_t *ht, bool track_samples);
void cjsonl_ht_destroy(cjsonl_ht_t *ht);
bool cjsonl_ht_reserve(cjsonl_ht_t *ht, size_t expected_items);
bool cjsonl_ht_add_count(cjsonl_ht_t *ht, const char *key, size_t key_len, uint64_t delta);
bool cjsonl_ht_add_sample(cjsonl_ht_t *ht, const char *key, size_t key_len, double val);
bool cjsonl_ht_insert_if_absent(cjsonl_ht_t *ht, const char *key, size_t key_len,
                                bool *inserted_out);
bool cjsonl_ht_merge(cjsonl_ht_t *dst, cjsonl_ht_t *src);
cjsonl_group_result_t *cjsonl_ht_finalize(cjsonl_ht_t *ht, bool sort_by_p99, size_t *out_count);

// --- Streaming schema inference (stats.c) ---
typedef struct cjsonl_schema cjsonl_schema_t;
cjsonl_schema_t *cjsonl_schema_create(void);
void cjsonl_schema_destroy(cjsonl_schema_t *s);
void cjsonl_schema_set_slice(cjsonl_schema_t *s, uint64_t slice_idx);
bool cjsonl_schema_ingest_line(cjsonl_schema_t *s, const char *line, size_t len);
bool cjsonl_schema_merge(cjsonl_schema_t *dst, cjsonl_schema_t *src);
bool cjsonl_schema_format(const cjsonl_schema_t *s, bool json_mode, ag_buf_t *out);

// --- decompress.c ---
typedef enum : uint8_t {
    CJSONL_COMP_NONE = 0,
    CJSONL_COMP_GZIP,
    CJSONL_COMP_ZSTD,
} cjsonl_comp_t;

typedef struct cjsonl_reader cjsonl_reader_t;
cjsonl_comp_t cjsonl_detect_magic_fd(int fd);
cjsonl_reader_t *cjsonl_reader_create(int fd, char *err_buf, size_t err_cap);
ssize_t cjsonl_reader_read(cjsonl_reader_t *r, char *dst, size_t cap, char *err_buf,
                           size_t err_cap);
void cjsonl_reader_destroy(cjsonl_reader_t *r);

size_t cjsonl_fmt_double(char *buf, size_t cap, double v);
bool cjsonl_format_count(ag_buf_t *out, uint64_t count, bool json_mode);
bool cjsonl_format_stats(ag_buf_t *out, const char *field, const cjsonl_stats_t *st,
                         bool json_mode);
bool cjsonl_format_groups(ag_buf_t *out, const char *group_field, const char *stats_field,
                          const cjsonl_group_result_t *rows, size_t n, bool has_stats,
                          bool json_mode);

// --- engine.c ---
void cjsonl_cfg_init(cjsonl_cfg_t *cfg);
void cjsonl_cfg_destroy(cjsonl_cfg_t *cfg);
size_t cjsonl_default_threads(void);
bool cjsonl_format_csv_header(const cjsonl_cfg_t *cfg, ag_buf_t *out);
bool cjsonl_format_projected_line(const cjsonl_cfg_t *cfg, const cjsonl_row_t *row,
                                  const char *raw_line, size_t raw_len, ag_buf_t *out);
int cjsonl_run(const cjsonl_cfg_t *cfg, const char *const *paths, size_t path_count, int out_fd);
