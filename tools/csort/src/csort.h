#pragma once

#include "common.h"

#include <stddef.h>
#include <stdint.h>

#define CSORT_MAX_KEYS 64u
#define CSORT_OUT_BUF_SIZE (256u * 1024u)
#define CSORT_MIN_BUF_SIZE (64u * 1024u)

// Option bitmask for global and per-key ordering flags
enum {
    CSORT_OPT_REVERSE  = 1u << 0,
    CSORT_OPT_NUMERIC  = 1u << 1,
    CSORT_OPT_GNUMERIC = 1u << 2,
    CSORT_OPT_HNUMERIC = 1u << 3,
    CSORT_OPT_VERSION  = 1u << 4,
    CSORT_OPT_FOLD     = 1u << 5,
    CSORT_OPT_BLANKS   = 1u << 6,
    CSORT_OPT_DICT     = 1u << 7,
    CSORT_OPT_MONTH    = 1u << 8,
    CSORT_OPT_RANDOM   = 1u << 9,
};

typedef struct {
    size_t start_field;      // 1-based (>= 1)
    size_t start_char;       // 1-based (default 1)
    size_t end_field;        // 1-based, or 0 for end-of-line
    size_t end_char;         // 1-based, or 0 for end of end_field
    uint32_t opts;           // CSORT_OPT_* (excluding CSORT_OPT_BLANKS)
    bool skip_blanks_start;  // -b on start position
    bool skip_blanks_end;    // -b on end position
    bool has_local_opts;     // true if any opt appeared on this -k spec
} csort_key_t;

typedef enum {
    CSORT_FAST_NONE = 0,     // General comparator (e.g. -V primary key)
    CSORT_FAST_LEX,          // Bytewise / -f / -b / -r
    CSORT_FAST_DICT,         // -d (with optional -f / -b / -r)
    CSORT_FAST_NUM,          // -n (with optional -r)
    CSORT_FAST_GNUM,         // -g (with optional -r)
    CSORT_FAST_HNUM,         // -h (with optional -r)
    CSORT_FAST_MONTH,        // -M (with optional -r)
    CSORT_FAST_RANDOM,       // -R (with optional -f / -b / -d / -r)
} csort_fast_mode_t;

typedef struct {
    uint32_t global_opts;
    bool unique;             // -u
    bool stable;             // -s
    bool check;              // -c / -C
    bool check_silent;       // -C
    bool merge_only;         // -m
    bool has_sep;            // -t SEP
    unsigned char sep;
    unsigned char delim;     // '\n' or '\0' (-z)
    size_t key_count;
    csort_key_t keys[CSORT_MAX_KEYS];
    size_t buffer_size;      // 0 = auto in-memory; >0 = explicit -S budget
    size_t threads;          // 0 = auto, >=1 = explicit -j
    size_t header_lines;     // --header[=N]: pass first N lines verbatim
    const char *files0_from; // --files0-from=F (nullptr = normal operands)
    const char *output_path; // -o FILE (nullptr = stdout)
    const char *tmp_dir;     // -T DIR (nullptr = $TMPDIR or /tmp)
    bool fast_exit;          // CLI release-only _exit(0) after stdout flush (off in tests/sanitizers)
} csort_cfg_t;

// Compact 16-byte line descriptor (used for all buffers <= 4 GiB)
typedef struct {
    uint64_t key;
    uint32_t off;
    uint32_t len;
} csort_rec32_t;
static_assert(sizeof(csort_rec32_t) == 16, "csort_rec32_t must be 16 bytes");

// 64-bit fallback descriptor for single buffers > 4 GiB
typedef struct {
    uint64_t key;
    uint64_t off;
    uint64_t len;
} csort_rec64_t;

// Compiled sort plan derived from csort_cfg_t
typedef struct {
    csort_cfg_t cfg;
    csort_fast_mode_t fast_mode;
    bool whole_line_lex;     // key_count == 0 and no -n/-g/-h/-V/-d/-f/-b
    bool whole_line_fast;    // key_count == 0
    bool can_repack;         // fast_mode == CSORT_FAST_LEX (repack next 8 bytes on ties)
    bool no_last_resort;     // cfg.stable || cfg.unique
    bool key0_reverse;
    bool key0_fold;
    bool key0_blanks;
    bool key0_exact_u64;     // equal u64 key guarantees exact key0 equality (-g / -M single key)
    size_t num_threads;      // resolved worker thread count (>= 1)
    uint64_t rand_seed[2];   // per-invocation CSPRNG seed for -R / --random-sort
} csort_plan_t;

// ---- Config & Key API (key.c) ----
void csort_cfg_init(csort_cfg_t *cfg);
[[nodiscard]] bool csort_parse_keydef(const char *spec, csort_key_t *out, char *err,
                                      size_t err_cap);
[[nodiscard]] bool csort_parse_size(const char *spec, size_t *out_bytes);
void csort_plan_init(csort_plan_t *plan, const csort_cfg_t *cfg);
size_t csort_detect_cpus(void);

// Field slicing
void csort_extract_key(const csort_cfg_t *cfg, const csort_key_t *k, const char *line, size_t len,
                       const char **out_ptr, size_t *out_len);

// Inline 8-byte key packing for radix sort (primary key and multi-key cascade)
csort_fast_mode_t csort_key_fast_mode(const csort_plan_t *plan, size_t key_idx);
uint64_t csort_pack_key0(const csort_plan_t *plan, const char *line, size_t len);
uint64_t csort_pack_key0_ex(const csort_plan_t *plan, const char *line, size_t len,
                            bool *exact_out);
uint64_t csort_pack_key_n(const csort_plan_t *plan, size_t key_idx, const char *line, size_t len);
uint64_t csort_pack_key_n_ex(const csort_plan_t *plan, size_t key_idx, const char *line,
                             size_t len, bool *exact_out);
uint64_t csort_pack_lex_at(const csort_plan_t *plan, size_t key_idx, const char *line, size_t len,
                           size_t depth, bool *has_more);
uint64_t csort_pack_whole_lex_at(const char *line, size_t len, size_t depth, bool rev);
// Combined verify-equal-on-cur-key + pack-next-key in a single cache-line pass.
// Returns true if cur_key_idx matches ref (klen == ref_len, valid when ref_len <= cur_depth + 8
// and all prior bytes already matched via radix sort). Writes next key into *next_key_out.
bool csort_check_lex_and_pack_next(const csort_plan_t *plan, size_t cur_key_idx, size_t ref_len,
                                   const char *line, size_t len, uint64_t *next_key_out,
                                   bool *next_exact_out);

// Compound 2-key descriptor: packs key0 (LEX suffix after prefix, 1..4 NUL-free bytes) +
// key1 (NUM or LEX) into a single 64-bit radix key during sequential Pass 2.
typedef struct {
    bool active;
    const char *k0_ref;
    size_t k0_prefix;
    size_t k0_bytes;       // 1..4 bytes reserved in top bits for key0 suffix
    size_t k1_bits;        // (8 - k0_bytes) * 8 bits in bottom for key1
    csort_fast_mode_t k1_mode; // CSORT_FAST_NUM or CSORT_FAST_LEX
    bool k0_rev;
    bool k1_rev;
    bool k1_fold;
    bool fast_sep_pair;    // true when single-char sep, simple single-field k0 < k1
} csort_compound_t;

// Pack key0 LEX at known common prefix (verifies prefix match; sets *prefix_ok = false on mismatch).
uint64_t csort_pack_key0_prefix(const csort_plan_t *plan, const char *line, size_t len,
                                const char *ref_prefix, size_t prefix_len, bool *prefix_ok);

// Pack compound (key0 suffix + key1) in one sequential pass over `line`.
// Sets *ok = false if line violates k0_prefix, exceeds k0_bytes, or contains embedded NUL in key0.
uint64_t csort_pack_compound(const csort_plan_t *plan, const csort_compound_t *cp,
                             const char *line, size_t len, bool *ok, bool *k1_exact_out);

int csort_cmp_key_n(const csort_plan_t *plan, size_t key_idx, const char *a, size_t alen,
                    const char *b, size_t blen);

// Individual value comparators (return <0, 0, >0)
int csort_cmp_numeric(const char *a, size_t alen, const char *b, size_t blen);
int csort_cmp_gnumeric(const char *a, size_t alen, const char *b, size_t blen);
int csort_cmp_human(const char *a, size_t alen, const char *b, size_t blen);
int csort_cmp_version(const char *a, size_t alen, const char *b, size_t blen);
int csort_parse_month(const char *s, size_t len);
int csort_cmp_month(const char *a, size_t alen, const char *b, size_t blen);
int csort_cmp_text(const char *a, size_t alen, const char *b, size_t blen, uint32_t opts);

// Last-resort whole-line compare skipping `skip` already-verified equal prefix bytes.
int csort_cmp_last_resort_at(const csort_plan_t *plan, const char *a, size_t alen, const char *b,
                             size_t blen, size_t skip);

// Full line comparators
// csort_cmp_keys: compares configured keys ONLY (no last-resort). Used for -u, -s, -c -u.
int csort_cmp_keys(const csort_plan_t *plan, const char *a, size_t alen, const char *b,
                   size_t blen);
// csort_cmp_lines: compares keys, plus last-resort whole-line compare unless plan->no_last_resort.
int csort_cmp_lines(const csort_plan_t *plan, const char *a, size_t alen, const char *b,
                    size_t blen);
// csort_cmp_lines_tie: optimized tie comparator after `depth` identical key prefix bytes
// starting from `key_idx` (keys 0..key_idx-1 already known equal; if `cur_key_exact` is true,
// `key_idx` itself is also known equal).
int csort_cmp_lines_tie(const csort_plan_t *plan, const char *a, size_t alen, const char *b,
                        size_t blen, size_t depth, size_t key_idx, bool cur_key_exact);

// ---- Persistent Worker Pool (radix.c) ----
typedef struct csort_pool csort_pool_t;
typedef void (*csort_task_fn)(void *arg);

[[nodiscard]] csort_pool_t *csort_pool_create(size_t num_threads);
void csort_pool_destroy(csort_pool_t *pool);
// Executes fn(args_base + t * arg_stride) for t in 0..count-1 (t=0 runs on caller thread).
void csort_pool_run(csort_pool_t *pool, csort_task_fn fn, void *args_base, size_t arg_stride,
                    size_t count);
// Async worker-only dispatch: launches count (<= worker_count) tasks on background workers
// so caller can overlap I/O before calling csort_pool_wait().
size_t csort_pool_worker_count(const csort_pool_t *pool);
void csort_pool_start_workers(csort_pool_t *pool, csort_task_fn fn, void *args_base,
                              size_t arg_stride, size_t count);
void csort_pool_wait(csort_pool_t *pool);
// Shared page-aligned scratch buffer owned by pool (reused across sort and output slabs).
void *csort_pool_scratch(csort_pool_t *pool, size_t min_bytes);

// ---- SIMD Indexing & Parallel Radix/Introsort Engine (radix.c) ----
size_t csort_simd_count_delim(const char *buf, size_t len, unsigned char delim);

// Indexes `buf[0..len)` into newly allocated `recs_out` (32-bit offsets, requires len <= UINT32_MAX)
// and sorts them in parallel using optional `pool` (may be nullptr). Caller frees `*recs_out`.
[[nodiscard]] bool csort_index_and_sort32_pool(const csort_plan_t *plan, csort_pool_t *pool,
                                               const char *buf, size_t len,
                                               csort_rec32_t **recs_out, size_t *count_out);

// Convenience wrapper that creates/destroys its own pool.
[[nodiscard]] bool csort_index_and_sort32(const csort_plan_t *plan, const char *buf, size_t len,
                                          csort_rec32_t **recs_out, size_t *count_out);

// Fallback 64-bit offset indexer + parallel sorter for single buffers > 4 GiB.
[[nodiscard]] bool csort_index_and_sort64(const csort_plan_t *plan, const char *buf, size_t len,
                                          csort_rec64_t **recs_out, size_t *count_out);

// ---- Execution, External Sort, K-Way Merge, Check Mode & Output (merge.c) ----
// Returns POSIX sort exit code: 0 = ok/sorted, 1 = disorder (-c/-C), 2 = error.
int csort_run(const csort_cfg_t *cfg, const char *const *paths, size_t path_count, int out_fd);
