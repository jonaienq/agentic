#include "bytecode.h"
#include "simd.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

extern char **environ;

// ============================================================================
// Constants & Limits
// ============================================================================

enum : uint32_t {
    CAWK_STACK_CAP = 16384,
    CAWK_MAX_CALL_DEPTH = 1024,
    CAWK_MAX_LOCALS = 16384,
    CAWK_OUT_BUF_SIZE = 65536,
    CAWK_IO_CHUNK_SIZE = 262144, // 256 KiB streaming buffer (L2-hot, ~2.5 MiB RSS!)
    CAWK_PAR_READ_BUF = 131072,  // 128 KiB per-thread pread buffer
    CAWK_PAR_MAX_THREADS = 8,    // Up to 8 P-cores
    CAWK_FILTER_SLOTS = 8,       // Bounded 8-slot ordered chunk ring for parallel LIT_FILTER
    CAWK_FILTER_CHUNK = 524288,  // 512 KiB target chunk size (lazy slot out_buf keeps RSS low)
};

static constexpr uint64_t CAWK_PAR_MIN_SIZE = 4ULL * 1024ULL * 1024ULL;

typedef enum : uint8_t {
    FS_MODE_SPACE = 0,
    FS_MODE_SINGLE = 1,
    FS_MODE_EMPTY = 2,
    FS_MODE_REGEX = 3,
} fs_mode_t;

typedef enum : uint8_t {
    RS_MODE_NEWLINE = 0,
    RS_MODE_PARAGRAPH = 1,
    RS_MODE_SINGLE = 2,
    RS_MODE_REGEX = 3,
} rs_mode_t;

typedef enum : uint8_t {
    VM_SEC_BEGIN = 0,
    VM_SEC_MAIN = 1,
    VM_SEC_END = 2,
} vm_section_t;

typedef enum : uint8_t {
    VM_RUN_OK = 0,
    VM_RUN_NEXT = 1,
    VM_RUN_NEXTFILE = 2,
    VM_RUN_EXIT = 3,
    VM_RUN_ERROR = 4,
} vm_status_t;

typedef enum : uint8_t {
    IN_KIND_NONE = 0,
    IN_KIND_FD = 1,
    IN_KIND_PIPE = 2,
} input_kind_t;

typedef enum : uint8_t {
    REDIR_DIR_OUT_FILE = 0,
    REDIR_DIR_OUT_PIPE = 1,
    REDIR_DIR_IN_FILE = 2,
    REDIR_DIR_IN_PIPE = 3,
} redir_dir_t;

// ============================================================================
// Runtime Data Structures
// ============================================================================

typedef struct {
    const char *ptr;
    uint32_t len;
    uint8_t flags; // 0: unchecked, 1: plain str, 3: strnum, 5: pure num, 9: uninit
    cawk_str_t *owned;
    double num;
} cawk_field_t;

typedef struct {
    cawk_val_t val;
    cawk_array_t *arr_ref;
    cawk_array_t local_arr;
    uint8_t *is_arr_ref;
    uint8_t local_is_arr;
} cawk_local_t;

typedef struct {
    uint32_t ret_ip;
    uint32_t local_base;
    uint16_t param_count;
    uint32_t iter_base;
} cawk_frame_t;

typedef struct {
    cawk_array_t *arr;
    cawk_str_t **keys;
    uint32_t count;
    uint32_t idx;
} cawk_iter_t;

typedef struct {
    input_kind_t kind;
    int fd;
    FILE *pipe_fp;
    bool close_fd;
    bool eof;
    bool at_bof;
    bool is_reg;
    uint64_t file_size;

    // Streaming fd/pipe buffer (allocated lazily at 256 KiB, +1 sentinel byte)
    char *buf;
    size_t buf_cap;
    size_t buf_start;
    size_t buf_end;
} cawk_input_t;

typedef struct {
    char *name;
    size_t len;
    redir_dir_t dir;
    FILE *fp;
    cawk_input_t *in;
} cawk_redir_entry_t;

typedef struct {
    const cawk_prog_t *prog;
    const cawk_config_t *cfg;

    // Output buffer (64 KiB direct write() stdout buffer)
    alignas(CAWK_CACHE_LINE) char out_buf[CAWK_OUT_BUF_SIZE];
    size_t out_len;

    // Globals (dense slot IDs)
    cawk_val_t *globals;
    cawk_array_t *global_arrays;
    uint8_t *global_is_arr;
    bool environ_loaded;

    // Cached separator/format strings
    fs_mode_t fs_mode;
    char fs_char;
    const cawk_regex_t *fs_regex;

    rs_mode_t rs_mode;
    char rs_char;
    const cawk_regex_t *rs_regex;

    cawk_buf_t ofs_buf;
    cawk_buf_t ors_buf;
    cawk_buf_t ofmt_buf;
    cawk_buf_t convfmt_buf;
    cawk_buf_t subsep_buf;

    // Current record & lazy/partial field state
    const char *rec_ptr;
    size_t rec_len;
    cawk_str_t *rec_owned;
    bool rec_dirty;
    uint8_t rec_num_flags; // 0: unchecked, 1: plain str, 3: strnum, 5: pure num, 9: uninit
    double rec_num;

    cawk_field_t *fields;
    uint32_t fields_cap;
    uint32_t fields_split;
    bool fields_complete;
    bool fields_dirty;
    const char *scan_pos;
    const char *scan_end;
    bool scan_trailing_delim;

    // Range pattern active flags
    uint8_t *range_active;

    // Execution stacks
    cawk_val_t *stack;
    uint32_t sp;

    cawk_frame_t *frames;
    uint32_t fp;
    cawk_local_t *locals;
    uint32_t local_sp;

    cawk_iter_t *iters;
    uint32_t iter_sp;
    uint32_t iter_cap;

    // Dynamic regex LRU cache
    cawk_regex_cache_t *re_cache;

    // Scratch buffers (reused across operations, zero per-row mallocs!)
    cawk_buf_t tmp1;
    cawk_buf_t tmp2;
    cawk_buf_t tmp3;
    cawk_buf_t fmt_buf;
    cawk_buf_t rebuild_buf;
    cawk_buf_t csv_buf;

    // Input stream state for main rules & default getline
    cawk_input_t *cur_in;
    int64_t next_argv_idx;
    bool saw_input_file;
    bool stdin_consumed;

    // Redirection table (>, >>, |, <, cmd | getline)
    cawk_redir_entry_t *redirs;
    size_t redir_count;
    size_t redir_cap;

    // PRNG state (xoshiro256** + last seed for srand())
    uint64_t rng_s[4];
    uint64_t rng_last_seed;

    // Control status
    vm_section_t section;
    bool exiting;
    bool had_error;
    int exit_code;
    uint64_t steps_left;
} cawk_vm_t;

// ============================================================================
// Utility & Error Helpers
// ============================================================================

static CAWK_COLD void vm_error(cawk_vm_t *vm, const char *fmt, ...) {
    if (!vm->had_error) {
        vm->had_error = true;
        vm->exit_code = 2;
    }
    if (vm->cfg != nullptr && vm->cfg->quiet_errors) {
        return;
    }
    fputs("cawk: ", stderr);
    va_list ap;
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fputc('\n', stderr);
}

CAWK_INLINE bool cawk_may_be_numeric(const char *s, size_t len) {
    if (len == 0) {
        return false;
    }
    unsigned char c = (unsigned char)s[0];
    return (c >= '0' && c <= '9') || c == '-' || c == '+' || c == '.' || c == ' ' || c == '\t';
}

CAWK_INLINE cawk_val_t vm_move_to_owned(cawk_val_t v) {
    if (CAWK_UNLIKELY(v.flags & CAWK_V_BORROWED)) {
        return cawk_val_copy_owned(&v);
    }
    return v;
}

static void vm_materialize_stack(cawk_vm_t *vm, uint32_t sp) {
    for (uint32_t i = 0; i < sp; ++i) {
        if (CAWK_UNLIKELY(vm->stack[i].flags & CAWK_V_BORROWED)) {
            vm->stack[i] = cawk_val_copy_owned(&vm->stack[i]);
        }
    }
}

static void vm_buf_set(cawk_buf_t *b, const char *s, size_t len) {
    b->len = 0;
    if (len > 0) {
        (void)cawk_buf_append(b, s, len);
    }
    if (cawk_buf_reserve(b, 1)) {
        b->data[b->len] = '\0';
    }
}

// ============================================================================
// Buffered Stdout & Stream Output
// ============================================================================

static void vm_out_flush(cawk_vm_t *vm) {
    if (vm->out_len == 0) {
        return;
    }
    const char *p = vm->out_buf;
    size_t rem = vm->out_len;
    while (rem > 0) {
        ssize_t w = write(STDOUT_FILENO, p, rem);
        if (w < 0) {
            if (errno == EINTR) {
                continue;
            }
            vm->had_error = true;
            vm->exit_code = 2;
            break;
        }
        p += (size_t)w;
        rem -= (size_t)w;
    }
    vm->out_len = 0;
}

CAWK_INLINE void vm_out_write(cawk_vm_t *vm, const char *p, size_t n) {
    if (n == 0) {
        return;
    }
    if (CAWK_LIKELY(vm->out_len + n <= CAWK_OUT_BUF_SIZE)) {
        memcpy(vm->out_buf + vm->out_len, p, n);
        vm->out_len += n;
        return;
    }
    vm_out_flush(vm);
    if (n >= CAWK_OUT_BUF_SIZE) {
        const char *q = p;
        size_t rem = n;
        while (rem > 0) {
            ssize_t w = write(STDOUT_FILENO, q, rem);
            if (w < 0) {
                if (errno == EINTR) {
                    continue;
                }
                vm->had_error = true;
                vm->exit_code = 2;
                break;
            }
            q += (size_t)w;
            rem -= (size_t)w;
        }
    } else {
        memcpy(vm->out_buf, p, n);
        vm->out_len = n;
    }
}

static void vm_stream_write(cawk_vm_t *vm, FILE *fp, const char *p, size_t n) {
    if (n == 0) {
        return;
    }
    if (fp == nullptr) {
        vm_out_write(vm, p, n);
    } else {
        (void)fwrite(p, 1, n, fp);
    }
}

// ============================================================================
// PRNG (xoshiro256** seeded via splitmix64)
// ============================================================================

static uint64_t splitmix64_next(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void vm_rng_seed(cawk_vm_t *vm, uint64_t seed) {
    vm->rng_last_seed = seed;
    uint64_t st = seed;
    vm->rng_s[0] = splitmix64_next(&st);
    vm->rng_s[1] = splitmix64_next(&st);
    vm->rng_s[2] = splitmix64_next(&st);
    vm->rng_s[3] = splitmix64_next(&st);
}

static double vm_rng_next(cawk_vm_t *vm) {
    uint64_t *s = vm->rng_s;
    uint64_t r = s[1] * 5ULL;
    r = ((r << 7) | (r >> 57)) * 9ULL;
    uint64_t t = s[1] << 17;
    s[2] ^= s[0];
    s[3] ^= s[1];
    s[1] ^= s[2];
    s[0] ^= s[3];
    s[2] ^= t;
    s[3] = (s[3] << 45) | (s[3] >> 19);
    // Top 53 bits -> uniform double in [0.0, 1.0)
    return (double)(r >> 11) * (1.0 / 9007199254740992.0);
}

// ============================================================================
// Built-in Variable Synchronization & ENVIRON Lazy Loader
// ============================================================================

static void vm_split_fields_to(cawk_vm_t *vm, uint32_t target);
static void vm_rebuild_dollar0(cawk_vm_t *vm, uint32_t sp);

// Must run BEFORE mutating FS or OFS so pending lazy split / $0 rebuild uses the OLD separator!
static void vm_before_builtin_store(cawk_vm_t *vm, uint16_t slot, uint32_t sp) {
    if (slot == CAWK_SLOT_FS) {
        if (!vm->fields_complete && vm->rec_ptr != nullptr && vm->rec_len > 0) {
            vm_split_fields_to(vm, UINT32_MAX);
        }
    } else if (slot == CAWK_SLOT_OFS) {
        if (vm->rec_dirty) {
            vm_rebuild_dollar0(vm, sp);
        }
    }
}

CAWK_INLINE int64_t vm_double_to_i64(double d) {
    if (!isfinite(d)) {
        return 0;
    }
    if (d >= 9223372036854774784.0) {
        return INT64_MAX;
    }
    if (d <= -9223372036854775808.0) {
        return INT64_MIN;
    }
    return (int64_t)d;
}

CAWK_INLINE uint64_t vm_double_to_u64(double d) {
    if (!isfinite(d)) {
        return 0;
    }
    if (d < 0.0) {
        return (uint64_t)vm_double_to_i64(d);
    }
    if (d >= 18446744073709549568.0) {
        return UINT64_MAX;
    }
    return (uint64_t)d;
}

static bool vm_check_field_idx(cawk_vm_t *vm, double d, int64_t *out_idx) {
    if (CAWK_UNLIKELY(isnan(d) || !isfinite(d) || d < 0.0 || d > (double)CAWK_MAX_FIELDS)) {
        vm_error(vm, "out of range field %g", d);
        return false;
    }
    *out_idx = (int64_t)d;
    return true;
}

static void vm_sync_builtin(cawk_vm_t *vm, uint16_t slot) {
    const char *convfmt = vm->convfmt_buf.data != nullptr ? vm->convfmt_buf.data : "%.6g";
    size_t len = 0;
    const char *sv = nullptr;

    switch (slot) {
    case CAWK_SLOT_FS:
        sv = cawk_val_to_str_view(&vm->globals[CAWK_SLOT_FS], convfmt, &vm->tmp1, &len);
        if (len == 1 && sv[0] == ' ') {
            vm->fs_mode = FS_MODE_SPACE;
            vm->fs_char = ' ';
            vm->fs_regex = nullptr;
        } else if (len == 1) {
            vm->fs_mode = FS_MODE_SINGLE;
            vm->fs_char = sv[0];
            vm->fs_regex = nullptr;
        } else if (len == 0) {
            vm->fs_mode = FS_MODE_EMPTY;
            vm->fs_char = '\0';
            vm->fs_regex = nullptr;
        } else {
            char re_err[128] = {0};
            const cawk_regex_t *re = cawk_regex_cache_get(vm->re_cache, sv, len, re_err, sizeof(re_err));
            if (re == nullptr) {
                vm_error(vm, "invalid FS regex '%.*s': %s", (int)len, sv, re_err);
                return;
            }
            vm->fs_mode = FS_MODE_REGEX;
            vm->fs_regex = re;
        }
        break;
    case CAWK_SLOT_RS:
        sv = cawk_val_to_str_view(&vm->globals[CAWK_SLOT_RS], convfmt, &vm->tmp1, &len);
        if (len == 1 && sv[0] == '\n') {
            vm->rs_mode = RS_MODE_NEWLINE;
            vm->rs_char = '\n';
            vm->rs_regex = nullptr;
        } else if (len == 0) {
            vm->rs_mode = RS_MODE_PARAGRAPH;
            vm->rs_char = '\0';
            vm->rs_regex = nullptr;
        } else if (len == 1) {
            vm->rs_mode = RS_MODE_SINGLE;
            vm->rs_char = sv[0];
            vm->rs_regex = nullptr;
        } else {
            char re_err[128] = {0};
            const cawk_regex_t *re = cawk_regex_cache_get(vm->re_cache, sv, len, re_err, sizeof(re_err));
            if (re == nullptr) {
                vm_error(vm, "invalid RS regex '%.*s': %s", (int)len, sv, re_err);
                return;
            }
            vm->rs_mode = RS_MODE_REGEX;
            vm->rs_regex = re;
        }
        break;
    case CAWK_SLOT_OFS:
        sv = cawk_val_to_str_view(&vm->globals[CAWK_SLOT_OFS], convfmt, &vm->tmp1, &len);
        vm_buf_set(&vm->ofs_buf, sv, len);
        break;
    case CAWK_SLOT_ORS:
        sv = cawk_val_to_str_view(&vm->globals[CAWK_SLOT_ORS], convfmt, &vm->tmp1, &len);
        vm_buf_set(&vm->ors_buf, sv, len);
        break;
    case CAWK_SLOT_OFMT:
        sv = cawk_val_to_str_view(&vm->globals[CAWK_SLOT_OFMT], convfmt, &vm->tmp1, &len);
        vm_buf_set(&vm->ofmt_buf, sv, len);
        break;
    case CAWK_SLOT_CONVFMT:
        sv = cawk_val_to_str_view(&vm->globals[CAWK_SLOT_CONVFMT], convfmt, &vm->tmp1, &len);
        vm_buf_set(&vm->convfmt_buf, sv, len);
        break;
    case CAWK_SLOT_SUBSEP:
        sv = cawk_val_to_str_view(&vm->globals[CAWK_SLOT_SUBSEP], convfmt, &vm->tmp1, &len);
        vm_buf_set(&vm->subsep_buf, sv, len);
        break;
    default:
        break;
    }
}

static void vm_load_environ(cawk_vm_t *vm) {
    if (vm->environ_loaded) {
        return;
    }
    vm->environ_loaded = true;
    vm->global_is_arr[CAWK_SLOT_ENVIRON] = 1;
    if (environ == nullptr) {
        return;
    }
    cawk_array_t *arr = &vm->global_arrays[CAWK_SLOT_ENVIRON];
    for (char **ep = environ; *ep != nullptr; ++ep) {
        const char *entry = *ep;
        const char *eq = strchr(entry, '=');
        if (eq == nullptr) {
            continue;
        }
        size_t klen = (size_t)(eq - entry);
        const char *vstr = eq + 1;
        size_t vlen = strlen(vstr);
        cawk_val_t *slot = cawk_array_get_or_insert(arr, entry, klen);
        if (slot == nullptr) {
            continue;
        }
        cawk_val_release(slot);
        cawk_str_t *cs = cawk_str_new(vstr, vlen);
        if (cs == nullptr) {
            continue;
        }
        cawk_val_t v = cawk_val_str_owned(cs);
        double d = 0.0;
        if (cawk_may_be_numeric(vstr, vlen) && cawk_str_is_numeric(vstr, vlen, &d)) {
            v.flags |= (CAWK_V_STRNUM | CAWK_V_NUM);
            v.num = d;
        }
        *slot = v;
    }
}

// ============================================================================
// Lazy & Partial SIMD Field Splitter + $0 Rebuild
// ============================================================================

static void vm_release_owned_fields(cawk_vm_t *vm) {
    if (CAWK_UNLIKELY(vm->fields_dirty)) {
        for (uint32_t i = 0; i < vm->fields_split; ++i) {
            if (vm->fields[i].owned != nullptr) {
                cawk_str_release(vm->fields[i].owned);
                vm->fields[i].owned = nullptr;
            }
        }
        vm->fields_dirty = false;
    }
}

CAWK_INLINE void vm_set_record_slice(cawk_vm_t *vm, const char *ptr, size_t len) {
    if (CAWK_UNLIKELY(vm->rec_owned != nullptr)) {
        cawk_str_release(vm->rec_owned);
        vm->rec_owned = nullptr;
    }
    if (CAWK_UNLIKELY(vm->fields_dirty)) {
        vm_release_owned_fields(vm);
    }
    vm->rec_ptr = ptr;
    vm->rec_len = len;
    vm->rec_dirty = false;
    vm->rec_num_flags = 0;
    vm->fields_split = 0;
    vm->fields_complete = false;
    vm->scan_pos = ptr;
    vm->scan_end = ptr + len;
    vm->scan_trailing_delim = false;
}

static void vm_set_record_owned(cawk_vm_t *vm, cawk_str_t *s) {
    if (vm->fields_dirty) {
        vm_release_owned_fields(vm);
    }
    if (vm->rec_owned != nullptr) {
        cawk_str_release(vm->rec_owned);
    }
    vm->rec_owned = s;
    vm->rec_ptr = s->data;
    vm->rec_len = s->len;
    vm->rec_dirty = false;
    vm->rec_num_flags = 0;
    vm->fields_split = 0;
    vm->fields_complete = false;
    vm->scan_pos = s->data;
    vm->scan_end = s->data + s->len;
    vm->scan_trailing_delim = false;
}

static bool vm_fields_grow(cawk_vm_t *vm, uint32_t need) {
    if (need > CAWK_MAX_FIELDS) {
        vm_error(vm, "too many fields (%u)", need);
        return false;
    }
    if (need <= vm->fields_cap) {
        return true;
    }
    uint32_t ncap = vm->fields_cap == 0 ? 64u : vm->fields_cap;
    while (ncap < need) {
        if (ncap > CAWK_MAX_FIELDS / 2u) {
            ncap = CAWK_MAX_FIELDS;
            break;
        }
        ncap *= 2u;
    }
    size_t bytes = 0;
    if (ckd_mul(&bytes, (size_t)ncap, sizeof(cawk_field_t))) {
        vm_error(vm, "out of memory growing fields");
        return false;
    }
    cawk_field_t *nf = (cawk_field_t *)realloc(vm->fields, bytes);
    if (nf == nullptr) {
        vm_error(vm, "out of memory growing fields");
        return false;
    }
    vm->fields = nf;
    vm->fields_cap = ncap;
    return true;
}

CAWK_INLINE const char *skip_ws_nl(const char *p, const char *end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\n')) {
        ++p;
    }
    return p;
}

CAWK_INLINE const char *find_ws_nl(const char *p, const char *end) {
    while (p < end && *p != ' ' && *p != '\t' && *p != '\n') {
        ++p;
    }
    return p;
}

CAWK_INLINE const char *find_char_or_nl(const char *p, const char *end, char ch) {
    while (p < end && *p != ch && *p != '\n') {
        ++p;
    }
    return p;
}

static void vm_split_csv_fields_to(cawk_vm_t *vm, uint32_t target) {
    const char *p = vm->scan_pos;
    const char *end = vm->scan_end;
    uint32_t nf = vm->fields_split;

    if (nf == 0 && vm->rec_len == 0) {
        vm->fields_complete = true;
        cawk_val_release(&vm->globals[CAWK_SLOT_NF]);
        vm->globals[CAWK_SLOT_NF] = cawk_val_num(0.0);
        return;
    }

    while (nf < target) {
        if (p >= end) {
            if (vm->scan_trailing_delim) {
                if (CAWK_UNLIKELY(nf == vm->fields_cap && !vm_fields_grow(vm, nf + 1))) {
                    vm->scan_pos = p;
                    vm->fields_split = nf;
                    vm->fields_complete = true;
                    return;
                }
                vm->fields[nf++] = (cawk_field_t){
                    .ptr = end,
                    .len = 0,
                    .flags = 0,
                    .owned = nullptr,
                    .num = 0.0,
                };
                vm->scan_trailing_delim = false;
            }
            vm->fields_complete = true;
            break;
        }

        if (CAWK_UNLIKELY(nf == vm->fields_cap && !vm_fields_grow(vm, nf + 1))) {
            vm->scan_pos = p;
            vm->fields_split = nf;
            vm->fields_complete = true;
            return;
        }

        if (*p == '"') {
            p++; // skip opening quote
            const char *qstart = p;
            bool needs_unescape = false;
            const char *qend = nullptr;

            const char *hit = cawk_simd_memchr(p, '"', (size_t)(end - p));
            if (hit == nullptr) {
                qend = end;
                p = end;
            } else if ((hit + 1 < end && hit[1] == '"') || (hit + 1 < end && hit[1] != ',')) {
                needs_unescape = true;
            } else {
                qend = hit;
                p = hit + 1;
            }

            if (!needs_unescape) {
                size_t flen = (size_t)(qend - qstart);
                if (CAWK_UNLIKELY(flen > CAWK_MAX_STRING_BYTES)) {
                    vm_error(vm, "CSV field length limit exceeded");
                    vm->scan_pos = p;
                    vm->fields_split = nf;
                    vm->fields_complete = true;
                    return;
                }
                vm->fields[nf++] = (cawk_field_t){
                    .ptr = qstart,
                    .len = (uint32_t)flen,
                    .flags = 0,
                    .owned = nullptr,
                    .num = 0.0,
                };
            } else {
                vm->csv_buf.len = 0;
                const char *cur = qstart;
                while (cur < end) {
                    const char *q = cawk_simd_memchr(cur, '"', (size_t)(end - cur));
                    if (q == nullptr) {
                        size_t chunk = (size_t)(end - cur);
                        size_t next_len = 0;
                        if (ckd_add(&next_len, vm->csv_buf.len, chunk) ||
                            next_len > CAWK_MAX_STRING_BYTES ||
                            !cawk_buf_append(&vm->csv_buf, cur, chunk)) {
                            vm_error(vm, "CSV field length limit exceeded");
                            vm->scan_pos = p;
                            vm->fields_split = nf;
                            vm->fields_complete = true;
                            return;
                        }
                        cur = end;
                        break;
                    }
                    if (q > cur) {
                        size_t chunk = (size_t)(q - cur);
                        size_t next_len = 0;
                        if (ckd_add(&next_len, vm->csv_buf.len, chunk) ||
                            next_len > CAWK_MAX_STRING_BYTES ||
                            !cawk_buf_append(&vm->csv_buf, cur, chunk)) {
                            vm_error(vm, "CSV field length limit exceeded");
                            vm->scan_pos = p;
                            vm->fields_split = nf;
                            vm->fields_complete = true;
                            return;
                        }
                    }
                    if (q + 1 < end && q[1] == '"') {
                        size_t next_len = 0;
                        if (ckd_add(&next_len, vm->csv_buf.len, (size_t)1) ||
                            next_len > CAWK_MAX_STRING_BYTES ||
                            !cawk_buf_append_ch(&vm->csv_buf, '"')) {
                            vm_error(vm, "CSV field length limit exceeded");
                            vm->scan_pos = p;
                            vm->fields_split = nf;
                            vm->fields_complete = true;
                            return;
                        }
                        cur = q + 2;
                    } else {
                        cur = q + 1;
                        if (cur < end && *cur != ',') {
                            const char *comma = cawk_simd_memchr(cur, ',', (size_t)(end - cur));
                            const char *tail_end = (comma != nullptr) ? comma : end;
                            size_t chunk = (size_t)(tail_end - cur);
                            size_t next_len = 0;
                            if (ckd_add(&next_len, vm->csv_buf.len, chunk) ||
                                next_len > CAWK_MAX_STRING_BYTES ||
                                !cawk_buf_append(&vm->csv_buf, cur, chunk)) {
                                vm_error(vm, "CSV field length limit exceeded");
                                vm->scan_pos = p;
                                vm->fields_split = nf;
                                vm->fields_complete = true;
                                return;
                            }
                            cur = tail_end;
                        }
                        break;
                    }
                }
                p = cur;
                cawk_str_t *owned = cawk_str_new(
                    vm->csv_buf.data != nullptr ? vm->csv_buf.data : "", vm->csv_buf.len);
                if (owned == nullptr) {
                    vm_error(vm, "out of memory splitting CSV field");
                    vm->scan_pos = p;
                    vm->fields_split = nf;
                    vm->fields_complete = true;
                    return;
                }
                vm->fields[nf++] = (cawk_field_t){
                    .ptr = owned->data,
                    .len = owned->len,
                    .flags = 0,
                    .owned = owned,
                    .num = 0.0,
                };
                vm->fields_dirty = true;
            }

            if (p < end && *p == ',') {
                p++;
                if (p == end) {
                    vm->scan_trailing_delim = true;
                }
            } else if (p >= end) {
                vm->fields_complete = true;
                break;
            }
        } else {
            const char *hit = cawk_simd_memchr(p, ',', (size_t)(end - p));
            if (hit != nullptr && hit < end) {
                size_t flen = (size_t)(hit - p);
                if (CAWK_UNLIKELY(flen > CAWK_MAX_STRING_BYTES)) {
                    vm_error(vm, "CSV field length limit exceeded");
                    vm->scan_pos = p;
                    vm->fields_split = nf;
                    vm->fields_complete = true;
                    return;
                }
                vm->fields[nf++] = (cawk_field_t){
                    .ptr = p,
                    .len = (uint32_t)flen,
                    .flags = 0,
                    .owned = nullptr,
                    .num = 0.0,
                };
                p = hit + 1;
                if (p == end) {
                    vm->scan_trailing_delim = true;
                }
            } else {
                size_t flen = (size_t)(end - p);
                if (CAWK_UNLIKELY(flen > CAWK_MAX_STRING_BYTES)) {
                    vm_error(vm, "CSV field length limit exceeded");
                    vm->scan_pos = p;
                    vm->fields_split = nf;
                    vm->fields_complete = true;
                    return;
                }
                vm->fields[nf++] = (cawk_field_t){
                    .ptr = p,
                    .len = (uint32_t)flen,
                    .flags = 0,
                    .owned = nullptr,
                    .num = 0.0,
                };
                p = end;
                vm->fields_complete = true;
                break;
            }
        }
    }

    vm->scan_pos = p;
    vm->fields_split = nf;
    if (vm->fields_complete) {
        cawk_val_release(&vm->globals[CAWK_SLOT_NF]);
        vm->globals[CAWK_SLOT_NF] = cawk_val_num((double)nf);
    }
}

static void vm_split_fields_to(cawk_vm_t *vm, uint32_t target) {
    if (vm->fields_complete || vm->fields_split >= target) {
        return;
    }

    if (CAWK_UNLIKELY(vm->cfg->csv_mode)) {
        vm_split_csv_fields_to(vm, target);
        return;
    }

    const char *p = vm->scan_pos;
    const char *end = vm->scan_end;
    uint32_t nf = vm->fields_split;

    switch (vm->fs_mode) {
    case FS_MODE_SPACE: {
        bool fast_no_nl = (vm->rs_mode == RS_MODE_NEWLINE);
        while (nf < target) {
            p = fast_no_nl ? cawk_simd_skip_sp_tab(p, end) : skip_ws_nl(p, end);
            if (p >= end) {
                vm->fields_complete = true;
                break;
            }
            const char *start = p;
            p = fast_no_nl ? cawk_simd_find_sp_tab(p, end) : find_ws_nl(p, end);
            if (CAWK_UNLIKELY(nf == vm->fields_cap && !vm_fields_grow(vm, nf + 1))) {
                return;
            }
            vm->fields[nf++] = (cawk_field_t){
                .ptr = start,
                .len = (uint32_t)(p - start),
                .flags = 0,
                .owned = nullptr,
                .num = 0.0,
            };
        }
        break;
    }

    case FS_MODE_SINGLE: {
        if (nf == 0 && vm->rec_len == 0) {
            vm->fields_complete = true;
            break;
        }
        char sep = vm->fs_char;
        bool para = (vm->rs_mode == RS_MODE_PARAGRAPH);
        while (nf < target) {
            if (p >= end) {
                if (vm->scan_trailing_delim) {
                    if (CAWK_UNLIKELY(nf == vm->fields_cap && !vm_fields_grow(vm, nf + 1))) {
                        return;
                    }
                    vm->fields[nf++] = (cawk_field_t){
                        .ptr = end,
                        .len = 0,
                        .flags = 0,
                        .owned = nullptr,
                        .num = 0.0,
                    };
                    vm->scan_trailing_delim = false;
                }
                vm->fields_complete = true;
                break;
            }
            const char *hit = para ? find_char_or_nl(p, end, sep)
                                   : cawk_simd_memchr(p, (uint8_t)sep, (size_t)(end - p));
            if (CAWK_UNLIKELY(nf == vm->fields_cap && !vm_fields_grow(vm, nf + 1))) {
                return;
            }
            if (hit != nullptr && hit < end) {
                vm->fields[nf++] = (cawk_field_t){
                    .ptr = p,
                    .len = (uint32_t)(hit - p),
                    .flags = 0,
                    .owned = nullptr,
                    .num = 0.0,
                };
                p = hit + 1;
                if (p == end) {
                    vm->scan_trailing_delim = true;
                }
            } else {
                vm->fields[nf++] = (cawk_field_t){
                    .ptr = p,
                    .len = (uint32_t)(end - p),
                    .flags = 0,
                    .owned = nullptr,
                    .num = 0.0,
                };
                p = end;
                vm->fields_complete = true;
                break;
            }
        }
        break;
    }

    case FS_MODE_EMPTY: {
        if (vm->rec_len == 0) {
            vm->fields_complete = true;
            break;
        }
        size_t want = target;
        if (want > vm->rec_len) {
            want = vm->rec_len;
        }
        if (want > vm->fields_cap && !vm_fields_grow(vm, (uint32_t)want)) {
            return;
        }
        while (nf < want) {
            vm->fields[nf] = (cawk_field_t){
                .ptr = vm->rec_ptr + nf,
                .len = 1,
                .flags = 0,
                .owned = nullptr,
                .num = 0.0,
            };
            ++nf;
        }
        p = vm->rec_ptr + nf;
        if (nf == vm->rec_len) {
            vm->fields_complete = true;
        }
        break;
    }

    case FS_MODE_REGEX: {
        if (nf == 0 && vm->rec_len == 0) {
            vm->fields_complete = true;
            break;
        }
        const cawk_regex_t *re = vm->fs_regex;
        while (nf < target) {
            if (p >= end) {
                if (vm->scan_trailing_delim) {
                    if (CAWK_UNLIKELY(nf == vm->fields_cap && !vm_fields_grow(vm, nf + 1))) {
                        return;
                    }
                    vm->fields[nf++] = (cawk_field_t){
                        .ptr = end,
                        .len = 0,
                        .flags = 0,
                        .owned = nullptr,
                        .num = 0.0,
                    };
                    vm->scan_trailing_delim = false;
                }
                vm->fields_complete = true;
                break;
            }
            size_t base_off = (size_t)(p - vm->rec_ptr);
            size_t ms = 0;
            size_t me = 0;
            bool found = cawk_regex_find(re, vm->rec_ptr, vm->rec_len, base_off, &ms, &me);
            if (found && ms == me) {
                // Zero-length match: advance search by 1 byte to avoid infinite loop
                if (base_off + 1 < vm->rec_len) {
                    found = cawk_regex_find(re, vm->rec_ptr, vm->rec_len, base_off + 1, &ms, &me);
                } else {
                    found = false;
                }
            }
            if (CAWK_UNLIKELY(nf == vm->fields_cap && !vm_fields_grow(vm, nf + 1))) {
                return;
            }
            if (found) {
                vm->fields[nf++] = (cawk_field_t){
                    .ptr = p,
                    .len = (uint32_t)(ms - base_off),
                    .flags = 0,
                    .owned = nullptr,
                    .num = 0.0,
                };
                p = vm->rec_ptr + me;
                if (p == end) {
                    vm->scan_trailing_delim = true;
                }
            } else {
                vm->fields[nf++] = (cawk_field_t){
                    .ptr = p,
                    .len = (uint32_t)(end - p),
                    .flags = 0,
                    .owned = nullptr,
                    .num = 0.0,
                };
                p = end;
                vm->fields_complete = true;
                break;
            }
        }
        break;
    }
    }

    vm->scan_pos = p;
    vm->fields_split = nf;
    if (vm->fields_complete) {
        cawk_val_release(&vm->globals[CAWK_SLOT_NF]);
        vm->globals[CAWK_SLOT_NF] = cawk_val_num((double)nf);
    }
}

CAWK_INLINE void vm_ensure_fields(cawk_vm_t *vm, uint32_t need) {
    if (CAWK_UNLIKELY(!vm->fields_complete && vm->fields_split < need)) {
        vm_split_fields_to(vm, need);
    }
}

static void vm_rebuild_dollar0(cawk_vm_t *vm, uint32_t sp) {
    if (!vm->rec_dirty) {
        return;
    }
    // Materialize any borrowed stack slices into fields[i].owned or rec_owned BEFORE releasing them!
    vm_materialize_stack(vm, sp);
    vm->rebuild_buf.len = 0;
    const char *ofs = vm->ofs_buf.data != nullptr ? vm->ofs_buf.data : " ";
    size_t ofs_len = vm->ofs_buf.len;
    const char *convfmt = vm->convfmt_buf.data != nullptr ? vm->convfmt_buf.data : "%.6g";

    // Build $0 using current CONVFMT for any pure-numeric field
    uint32_t nf = vm->fields_split;
    for (uint32_t i = 0; i < nf; ++i) {
        if (i > 0 && ofs_len > 0) {
            size_t next_len = 0;
            if (ckd_add(&next_len, vm->rebuild_buf.len, ofs_len) ||
                next_len > CAWK_MAX_STRING_BYTES ||
                !cawk_buf_append(&vm->rebuild_buf, ofs, ofs_len)) {
                vm_error(vm, "string length limit exceeded rebuilding $0");
                return;
            }
        }
        if (vm->fields[i].flags == 5u) {
            cawk_val_t nv = cawk_val_num(vm->fields[i].num);
            size_t flen = 0;
            const char *fp = cawk_val_to_str_view(&nv, convfmt, &vm->tmp3, &flen);
            if (flen > 0) {
                size_t next_len = 0;
                if (ckd_add(&next_len, vm->rebuild_buf.len, flen) ||
                    next_len > CAWK_MAX_STRING_BYTES ||
                    !cawk_buf_append(&vm->rebuild_buf, fp, flen)) {
                    vm_error(vm, "string length limit exceeded rebuilding $0");
                    return;
                }
            }
            vm->fields[i].len = (uint32_t)flen;
        } else if (vm->fields[i].flags == 9u) {
            vm->fields[i].len = 0;
        } else if (vm->fields[i].len > 0) {
            size_t next_len = 0;
            if (ckd_add(&next_len, vm->rebuild_buf.len, vm->fields[i].len) ||
                next_len > CAWK_MAX_STRING_BYTES ||
                !cawk_buf_append(&vm->rebuild_buf, vm->fields[i].ptr, vm->fields[i].len)) {
                vm_error(vm, "string length limit exceeded rebuilding $0");
                return;
            }
        }
    }

    cawk_str_t *new_rec = cawk_str_new(vm->rebuild_buf.data != nullptr ? vm->rebuild_buf.data : "",
                                       vm->rebuild_buf.len);
    if (new_rec == nullptr) {
        vm_error(vm, "out of memory rebuilding $0");
        return;
    }

    // Re-anchor every field slice into new_rec->data and release any per-field owned strings
    size_t off = 0;
    for (uint32_t i = 0; i < nf; ++i) {
        if (i > 0) {
            off += ofs_len;
        }
        vm->fields[i].ptr = new_rec->data + off;
        off += vm->fields[i].len;
        if (vm->fields[i].owned != nullptr) {
            cawk_str_release(vm->fields[i].owned);
            vm->fields[i].owned = nullptr;
        }
    }
    vm->fields_dirty = false;

    if (vm->rec_owned != nullptr) {
        cawk_str_release(vm->rec_owned);
    }
    vm->rec_owned = new_rec;
    vm->rec_ptr = new_rec->data;
    vm->rec_len = new_rec->len;
    vm->rec_dirty = false;
    // Rebuilding $0 from fields produces a plain string (not a strnum or pure number)
    vm->rec_num_flags = 1u;
}

CAWK_INLINE void vm_ensure_dollar0(cawk_vm_t *vm, uint32_t sp) {
    if (CAWK_UNLIKELY(vm->rec_dirty)) {
        vm_rebuild_dollar0(vm, sp);
    }
}

CAWK_INLINE const char *vm_dollar0_str_view(cawk_vm_t *vm, uint32_t sp, cawk_buf_t *tmp,
                                            size_t *out_len) {
    vm_ensure_dollar0(vm, sp);
    if (CAWK_UNLIKELY(vm->rec_num_flags == 5u)) {
        cawk_val_t nv = cawk_val_num(vm->rec_num);
        const char *convfmt = vm->convfmt_buf.data != nullptr ? vm->convfmt_buf.data : "%.6g";
        return cawk_val_to_str_view(&nv, convfmt, tmp, out_len);
    }
    if (CAWK_UNLIKELY(vm->rec_num_flags == 9u)) {
        *out_len = 0;
        return "";
    }
    *out_len = vm->rec_len;
    return vm->rec_ptr != nullptr ? vm->rec_ptr : "";
}

CAWK_INLINE cawk_val_t vm_load_field0_val(cawk_vm_t *vm, uint32_t sp) {
    vm_ensure_dollar0(vm, sp);
    uint8_t rf = vm->rec_num_flags;
    if (CAWK_UNLIKELY(rf == 5u)) {
        return cawk_val_num(vm->rec_num);
    }
    if (CAWK_UNLIKELY(rf == 9u)) {
        return cawk_val_uninit();
    }
    if (rf == 0) {
        double d = 0.0;
        if (cawk_may_be_numeric(vm->rec_ptr, vm->rec_len) &&
            cawk_str_is_numeric(vm->rec_ptr, vm->rec_len, &d)) {
            vm->rec_num_flags = 3u;
            vm->rec_num = d;
            rf = 3u;
        } else {
            vm->rec_num_flags = 1u;
            rf = 1u;
        }
    }
    cawk_val_t v = cawk_val_slice(vm->rec_ptr, vm->rec_len, rf == 3u);
    if (rf == 3u) {
        v.flags |= CAWK_V_NUM;
        v.num = vm->rec_num;
    }
    return v;
}

CAWK_INLINE cawk_val_t vm_load_field_val(cawk_vm_t *vm, uint32_t k, uint32_t sp) {
    if (k == 0) {
        return vm_load_field0_val(vm, sp);
    }
    vm_ensure_fields(vm, k);
    if (k > vm->fields_split) {
        return cawk_val_slice("", 0, false);
    }
    cawk_field_t *f = &vm->fields[k - 1];
    uint8_t ff = f->flags;
    if (CAWK_UNLIKELY(ff == 5u)) {
        return cawk_val_num(f->num);
    }
    if (CAWK_UNLIKELY(ff == 9u)) {
        return cawk_val_uninit();
    }
    if (ff == 0) {
        double d = 0.0;
        if (cawk_may_be_numeric(f->ptr, f->len) && cawk_str_is_numeric(f->ptr, f->len, &d)) {
            f->flags = 3u;
            f->num = d;
            ff = 3u;
        } else {
            f->flags = 1u;
            ff = 1u;
        }
    }
    cawk_val_t v = cawk_val_slice(f->ptr, f->len, ff == 3u);
    if (ff == 3u) {
        v.flags |= CAWK_V_NUM;
        v.num = f->num;
    }
    return v;
}

static void vm_store_field_val(cawk_vm_t *vm, int64_t idx, const cawk_val_t *val, uint32_t sp) {
    if (idx < 0) {
        vm_error(vm, "negative field index %lld", (long long)idx);
        return;
    }
    vm_materialize_stack(vm, sp);
    const char *convfmt = vm->convfmt_buf.data != nullptr ? vm->convfmt_buf.data : "%.6g";

    uint8_t vkind = 1u; // plain string
    double vnum = 0.0;
    if (val->flags == CAWK_V_UNINIT) {
        vkind = 9u;
    } else if ((val->flags & CAWK_V_NUM) && !(val->flags & CAWK_V_STR)) {
        vkind = 5u;
        vnum = val->num;
    } else if (val->flags & CAWK_V_STRNUM) {
        vkind = 3u;
        vnum = (val->flags & CAWK_V_NUM) ? val->num : cawk_val_to_num(val);
    }

    if (idx == 0) {
        cawk_str_t *s = cawk_val_to_str_owned(val, convfmt);
        if (s != nullptr) {
            vm_set_record_owned(vm, s);
            vm->rec_num_flags = vkind;
            vm->rec_num = vnum;
        }
        return;
    }

    uint32_t k = (uint32_t)idx;
    vm_ensure_fields(vm, UINT32_MAX);
    if (k > vm->fields_cap && !vm_fields_grow(vm, k)) {
        return;
    }
    while (vm->fields_split < k) {
        vm->fields[vm->fields_split++] = (cawk_field_t){
            .ptr = "",
            .len = 0,
            .flags = 1u,
            .owned = nullptr,
            .num = 0.0,
        };
    }

    cawk_str_t *s = cawk_val_to_str_owned(val, convfmt);
    if (s == nullptr) {
        return;
    }
    cawk_field_t *f = &vm->fields[k - 1];
    if (f->owned != nullptr) {
        cawk_str_release(f->owned);
    }
    f->owned = s;
    f->ptr = s->data;
    f->len = s->len;
    f->flags = vkind;
    f->num = vnum;

    vm->fields_dirty = true;
    vm->rec_dirty = true;
    cawk_val_release(&vm->globals[CAWK_SLOT_NF]);
    vm->globals[CAWK_SLOT_NF] = cawk_val_num((double)vm->fields_split);
}

static void vm_set_nf_double(cawk_vm_t *vm, double d, uint32_t sp) {
    if (CAWK_UNLIKELY(isnan(d) || !isfinite(d) || d < 0.0 || d > (double)CAWK_MAX_FIELDS)) {
        vm_error(vm, "NF out of range %g", d);
        return;
    }
    int64_t new_nf = (int64_t)d;
    vm_materialize_stack(vm, sp);
    vm_ensure_fields(vm, UINT32_MAX);
    uint32_t n = (uint32_t)new_nf;
    if (n > vm->fields_split) {
        if (!vm_fields_grow(vm, n)) {
            return;
        }
        while (vm->fields_split < n) {
            vm->fields[vm->fields_split++] = (cawk_field_t){
                .ptr = "",
                .len = 0,
                .flags = 1u,
                .owned = nullptr,
                .num = 0.0,
            };
        }
    } else if (n < vm->fields_split) {
        for (uint32_t i = n; i < vm->fields_split; ++i) {
            if (vm->fields[i].owned != nullptr) {
                cawk_str_release(vm->fields[i].owned);
                vm->fields[i].owned = nullptr;
            }
        }
        vm->fields_split = n;
    }
    vm->rec_dirty = true;
    vm_rebuild_dollar0(vm, sp);
    if (vm->had_error) {
        return;
    }
    cawk_val_release(&vm->globals[CAWK_SLOT_NF]);
    vm->globals[CAWK_SLOT_NF] = cawk_val_num((double)n);
}

// ============================================================================
// Record Reader (256 KiB Low-RSS Streaming Buffer, all RS modes)
// ============================================================================

static cawk_input_t *cawk_input_open_fd(int fd, bool close_fd) {
    cawk_input_t *in = (cawk_input_t *)calloc(1, sizeof(cawk_input_t));
    if (in == nullptr) {
        return nullptr;
    }
    in->kind = IN_KIND_FD;
    in->fd = fd;
    in->close_fd = close_fd;
    in->at_bof = true;

    struct stat st;
    if (fstat(fd, &st) == 0 && S_ISREG(st.st_mode)) {
        // Only treat a borrowed fd (e.g. redirected stdin) as parallel-pread/rewind-safe when
        // its current file offset is 0; otherwise pread(0) or lseek(0) would re-read consumed bytes.
        off_t cur_off = close_fd ? 0 : lseek(fd, 0, SEEK_CUR);
        if (cur_off == 0) {
            in->is_reg = true;
            in->file_size = (uint64_t)st.st_size;
            if (st.st_size == 0) {
                in->eof = true;
            }
#ifdef F_RDAHEAD
            (void)fcntl(fd, F_RDAHEAD, 1);
#endif
        }
    }
    return in;
}

static cawk_input_t *cawk_input_open_file(const char *path) {
    if (strcmp(path, "-") == 0) {
        return cawk_input_open_fd(STDIN_FILENO, false);
    }
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        return nullptr;
    }
    cawk_input_t *in = cawk_input_open_fd(fd, true);
    if (in == nullptr) {
        close(fd);
    }
    return in;
}

static cawk_input_t *cawk_input_open_pipe(const char *cmd) {
    FILE *fp = popen(cmd, "r");
    if (fp == nullptr) {
        return nullptr;
    }
    cawk_input_t *in = (cawk_input_t *)calloc(1, sizeof(cawk_input_t));
    if (in == nullptr) {
        (void)pclose(fp);
        return nullptr;
    }
    in->kind = IN_KIND_PIPE;
    in->pipe_fp = fp;
    in->fd = -1;
    in->at_bof = true;
    return in;
}

static int cawk_input_close(cawk_input_t *in) {
    int rc = 0;
    if (in == nullptr) {
        return 0;
    }
    if (in->kind == IN_KIND_FD) {
        if (in->close_fd && in->fd >= 0) {
            close(in->fd);
        }
        free(in->buf);
    } else if (in->kind == IN_KIND_PIPE) {
        if (in->pipe_fp != nullptr) {
            rc = pclose(in->pipe_fp);
        }
        free(in->buf);
    }
    free(in);
    return rc;
}

// Fill streaming buffer; returns >0 bytes read, 0 on EOF, -1 on error
static ssize_t cawk_input_fill(cawk_input_t *in) {
    if (in->eof) {
        return 0;
    }
    if (CAWK_UNLIKELY(in->buf == nullptr)) {
        in->buf_cap = CAWK_IO_CHUNK_SIZE;
        in->buf = (char *)malloc(in->buf_cap + 1);
        if (in->buf == nullptr) {
            in->buf_cap = 0;
            return -1;
        }
    }
    size_t rem = in->buf_end - in->buf_start;
    if (in->buf_start > 0) {
        if (rem > 0) {
            memmove(in->buf, in->buf + in->buf_start, rem);
        }
        in->buf_start = 0;
        in->buf_end = rem;
    }
    if (in->buf_cap - in->buf_end < 4096) {
        size_t ncap = in->buf_cap * 2;
        char *nb = (char *)realloc(in->buf, ncap + 1);
        if (nb == nullptr) {
            return -1;
        }
        in->buf = nb;
        in->buf_cap = ncap;
    }
    size_t avail = in->buf_cap - in->buf_end;
    if (in->kind == IN_KIND_FD) {
        for (;;) {
            ssize_t n = read(in->fd, in->buf + in->buf_end, avail);
            if (n < 0) {
                if (errno == EINTR) {
                    continue;
                }
                return -1;
            }
            if (n == 0) {
                in->eof = true;
                return 0;
            }
            in->buf_end += (size_t)n;
            return n;
        }
    }
    if (in->kind == IN_KIND_PIPE) {
        size_t n = fread(in->buf + in->buf_end, 1, avail, in->pipe_fp);
        if (n == 0) {
            if (ferror(in->pipe_fp)) {
                return -1;
            }
            in->eof = true;
            return 0;
        }
        in->buf_end += n;
        return (ssize_t)n;
    }
    return 0;
}

// Read next RFC-4180 CSV record (supports quoted commas, "" escapes, CRLF/LF, and multiline
// quoted fields). Enforces CAWK_MAX_STRING_BYTES cap to prevent OOM on crafted inputs.
static int cawk_input_next_csv_record(cawk_input_t *in, const char **out_ptr, size_t *out_len) {
    size_t rel = 0;
    bool in_quote = false;
    bool at_field_start = true;

    for (;;) {
        size_t rem = in->buf_end - in->buf_start;
        if (rem == 0) {
            if (in->eof) {
                return 0;
            }
            ssize_t got = cawk_input_fill(in);
            if (got < 0) {
                return -1;
            }
            if (got == 0) {
                return 0;
            }
            rem = in->buf_end - in->buf_start;
        }

        const char *p = in->buf + in->buf_start;
        while (rel < rem) {
            unsigned char c = (unsigned char)p[rel];
            if (!in_quote) {
                if (c == '\n') {
                    if (rel > CAWK_MAX_STRING_BYTES) {
                        errno = EMSGSIZE;
                        return -1;
                    }
                    *out_ptr = p;
                    *out_len = rel;
                    in->buf_start += rel + 1;
                    return 1;
                }
                if (c == '\r') {
                    if (rel + 1 == rem && !in->eof) {
                        if (rem > CAWK_MAX_STRING_BYTES + 2) {
                            errno = EMSGSIZE;
                            return -1;
                        }
                        ssize_t got = cawk_input_fill(in);
                        if (got < 0) {
                            return -1;
                        }
                        p = in->buf + in->buf_start;
                        rem = in->buf_end - in->buf_start;
                    }
                    if (rel + 1 < rem && p[rel + 1] == '\n') {
                        if (rel > CAWK_MAX_STRING_BYTES) {
                            errno = EMSGSIZE;
                            return -1;
                        }
                        *out_ptr = p;
                        *out_len = rel;
                        in->buf_start += rel + 2;
                        return 1;
                    }
                    at_field_start = false;
                    rel++;
                } else if (c == ',') {
                    at_field_start = true;
                    rel++;
                } else if (c == '"' && at_field_start) {
                    in_quote = true;
                    at_field_start = false;
                    rel++;
                } else {
                    at_field_start = false;
                    rel++;
                }
            } else {
                const char *q = cawk_simd_memchr(p + rel, '"', rem - rel);
                if (q == nullptr) {
                    rel = rem;
                    break;
                }
                rel = (size_t)(q - p);
                if (rel + 1 == rem && !in->eof) {
                    if (rem > CAWK_MAX_STRING_BYTES + 2) {
                        errno = EMSGSIZE;
                        return -1;
                    }
                    ssize_t got = cawk_input_fill(in);
                    if (got < 0) {
                        return -1;
                    }
                    p = in->buf + in->buf_start;
                    rem = in->buf_end - in->buf_start;
                }
                if (rel + 1 < rem && p[rel + 1] == '"') {
                    rel += 2;
                } else {
                    in_quote = false;
                    at_field_start = false;
                    rel++;
                }
            }
        }

        if (in->eof) {
            if (rem > CAWK_MAX_STRING_BYTES) {
                errno = EMSGSIZE;
                return -1;
            }
            *out_ptr = p;
            *out_len = rem;
            in->buf_start = in->buf_end;
            return 1;
        }
        if (rem > CAWK_MAX_STRING_BYTES + 2) {
            errno = EMSGSIZE;
            return -1;
        }
        ssize_t got = cawk_input_fill(in);
        if (got < 0) {
            return -1;
        }
    }
}

// Read next record according to vm->rs_mode. Returns 1 on record, 0 on EOF, -1 on error.
static int cawk_input_next_record(cawk_input_t *in, const cawk_vm_t *vm, const char **out_ptr,
                                  size_t *out_len) {
    if (CAWK_UNLIKELY(vm->cfg->csv_mode)) {
        return cawk_input_next_csv_record(in, out_ptr, out_len);
    }
    // Streaming FD / PIPE reader
    for (;;) {
        char *p = in->buf + in->buf_start;
        size_t rem = in->buf_end - in->buf_start;

        if (vm->rs_mode == RS_MODE_NEWLINE || vm->rs_mode == RS_MODE_SINGLE) {
            uint8_t sep = (vm->rs_mode == RS_MODE_NEWLINE) ? (uint8_t)'\n' : (uint8_t)vm->rs_char;
            if (rem > 0) {
                const char *hit = cawk_simd_memchr(p, sep, rem);
                if (hit != nullptr) {
                    *out_ptr = p;
                    *out_len = (size_t)(hit - p);
                    in->buf_start = (size_t)((hit + 1) - in->buf);
                    return 1;
                }
            }
            if (in->eof) {
                if (rem > 0) {
                    *out_ptr = p;
                    *out_len = rem;
                    in->buf_start = in->buf_end;
                    return 1;
                }
                return 0;
            }
            if (cawk_input_fill(in) < 0) {
                return -1;
            }
        } else if (vm->rs_mode == RS_MODE_PARAGRAPH) {
            // Skip leading blank lines
            while (in->buf_start < in->buf_end && in->buf[in->buf_start] == '\n') {
                in->buf_start++;
            }
            p = in->buf + in->buf_start;
            rem = in->buf_end - in->buf_start;
            if (rem == 0) {
                if (in->eof) {
                    return 0;
                }
                if (cawk_input_fill(in) < 0) {
                    return -1;
                }
                continue;
            }
            const char *cur = p;
            const char *end = p + rem;
            bool need_more = false;
            while (cur < end) {
                const char *nl = cawk_simd_memchr(cur, '\n', (size_t)(end - cur));
                if (nl == nullptr) {
                    break;
                }
                if (nl + 1 < end) {
                    if (nl[1] == '\n') {
                        *out_ptr = p;
                        *out_len = (size_t)(nl - p);
                        const char *q = nl + 2;
                        while (q < end && *q == '\n') {
                            ++q;
                        }
                        in->buf_start = (size_t)(q - in->buf);
                        return 1;
                    }
                    cur = nl + 1;
                } else {
                    // '\n' sits right at buffer end: refill before deciding if '\n\n'
                    need_more = !in->eof;
                    break;
                }
            }
            if (need_more || !in->eof) {
                ssize_t got = cawk_input_fill(in);
                if (got < 0) {
                    return -1;
                }
                if (got > 0) {
                    continue;
                }
            }
            // EOF: strip trailing newlines
            p = in->buf + in->buf_start;
            rem = in->buf_end - in->buf_start;
            while (rem > 0 && p[rem - 1] == '\n') {
                --rem;
            }
            *out_ptr = p;
            *out_len = rem;
            in->buf_start = in->buf_end;
            return 1;
        } else {
            // RS_MODE_REGEX on stream: read until EOF or match strictly before end
            if (!in->eof) {
                if (rem == 0) {
                    if (cawk_input_fill(in) < 0) {
                        return -1;
                    }
                    continue;
                }
                size_t ms = 0;
                size_t me = 0;
                bool notbol = !in->at_bof;
                if (cawk_regex_find_opts(vm->rs_regex, p, rem, 0, notbol, &ms, &me) && me < rem) {
                    *out_ptr = p;
                    *out_len = ms;
                    in->buf_start += (me > 0) ? me : 1;
                    in->at_bof = false;
                    return 1;
                }
                if (cawk_input_fill(in) < 0) {
                    return -1;
                }
                continue;
            }
            if (rem == 0) {
                return 0;
            }
            size_t ms = 0;
            size_t me = 0;
            bool notbol = !in->at_bof;
            if (cawk_regex_find_opts(vm->rs_regex, p, rem, 0, notbol, &ms, &me)) {
                *out_ptr = p;
                *out_len = ms;
                in->buf_start += (me > 0) ? me : 1;
                in->at_bof = false;
                return 1;
            }
            *out_ptr = p;
            *out_len = rem;
            in->buf_start = in->buf_end;
            in->at_bof = false;
            return 1;
        }
    }
}

// ============================================================================
// Redirection Table (>, >>, |, <, cmd | getline, close, fflush)
// ============================================================================

static cawk_redir_entry_t *vm_find_redir(cawk_vm_t *vm, const char *name, size_t len,
                                         redir_dir_t dir) {
    for (size_t i = 0; i < vm->redir_count; ++i) {
        cawk_redir_entry_t *e = &vm->redirs[i];
        if (e->dir == dir && e->len == len && memcmp(e->name, name, len) == 0) {
            return e;
        }
    }
    return nullptr;
}

static cawk_redir_entry_t *vm_add_redir(cawk_vm_t *vm, const char *name, size_t len,
                                        redir_dir_t dir, FILE *fp, cawk_input_t *in) {
    if (vm->redir_count == vm->redir_cap) {
        size_t ncap = vm->redir_cap == 0 ? 8 : vm->redir_cap * 2;
        cawk_redir_entry_t *nr =
            (cawk_redir_entry_t *)realloc(vm->redirs, ncap * sizeof(cawk_redir_entry_t));
        if (nr == nullptr) {
            return nullptr;
        }
        vm->redirs = nr;
        vm->redir_cap = ncap;
    }
    char *copy = (char *)malloc(len + 1);
    if (copy == nullptr) {
        return nullptr;
    }
    memcpy(copy, name, len);
    copy[len] = '\0';
    cawk_redir_entry_t *e = &vm->redirs[vm->redir_count++];
    *e = (cawk_redir_entry_t){
        .name = copy,
        .len = len,
        .dir = dir,
        .fp = fp,
        .in = in,
    };
    return e;
}

static FILE *vm_get_out_redir(cawk_vm_t *vm, const char *name, size_t len, cawk_redir_t redir) {
    if (vm->cfg->safe_mode) {
        vm_error(vm, "output redirection/pipe disabled in -safe mode");
        return nullptr;
    }
    if (redir == CAWK_REDIR_TRUNC || redir == CAWK_REDIR_APPEND) {
        // Special standard streams
        if (len == 11 && memcmp(name, "/dev/stdout", 11) == 0) {
            return nullptr; // Use fast stdout buffer
        }
        if (len == 11 && memcmp(name, "/dev/stderr", 11) == 0) {
            return stderr;
        }
        cawk_redir_entry_t *e = vm_find_redir(vm, name, len, REDIR_DIR_OUT_FILE);
        if (e != nullptr) {
            return e->fp;
        }
        char *cpath = (char *)malloc(len + 1);
        if (cpath == nullptr) {
            vm_error(vm, "out of memory");
            return nullptr;
        }
        memcpy(cpath, name, len);
        cpath[len] = '\0';
        FILE *fp = fopen(cpath, redir == CAWK_REDIR_APPEND ? "ab" : "wb");
        free(cpath);
        if (fp == nullptr) {
            vm_error(vm, "cannot open output file '%.*s': %s", (int)len, name, strerror(errno));
            return nullptr;
        }
        (void)setvbuf(fp, nullptr, _IOFBF, CAWK_OUT_BUF_SIZE);
        if (vm_add_redir(vm, name, len, REDIR_DIR_OUT_FILE, fp, nullptr) == nullptr) {
            fclose(fp);
            vm_error(vm, "out of memory");
            return nullptr;
        }
        return fp;
    }
    if (redir == CAWK_REDIR_PIPE) {
        cawk_redir_entry_t *e = vm_find_redir(vm, name, len, REDIR_DIR_OUT_PIPE);
        if (e != nullptr) {
            return e->fp;
        }
        char *cmd = (char *)malloc(len + 1);
        if (cmd == nullptr) {
            vm_error(vm, "out of memory");
            return nullptr;
        }
        memcpy(cmd, name, len);
        cmd[len] = '\0';
        vm_out_flush(vm);
        FILE *fp = popen(cmd, "w");
        free(cmd);
        if (fp == nullptr) {
            vm_error(vm, "cannot open pipe '%.*s': %s", (int)len, name, strerror(errno));
            return nullptr;
        }
        if (vm_add_redir(vm, name, len, REDIR_DIR_OUT_PIPE, fp, nullptr) == nullptr) {
            (void)pclose(fp);
            vm_error(vm, "out of memory");
            return nullptr;
        }
        return fp;
    }
    return nullptr;
}

static cawk_input_t *vm_get_in_redir(cawk_vm_t *vm, const char *name, size_t len,
                                     cawk_redir_t redir) {
    if (vm->cfg->safe_mode) {
        vm_error(vm, "input redirection/pipe disabled in -safe mode");
        return nullptr;
    }
    redir_dir_t dir = (redir == CAWK_REDIR_INPIPE) ? REDIR_DIR_IN_PIPE : REDIR_DIR_IN_FILE;
    cawk_redir_entry_t *e = vm_find_redir(vm, name, len, dir);
    if (e != nullptr) {
        return e->in;
    }
    if (dir == REDIR_DIR_IN_FILE) {
        cawk_redir_entry_t *out_e = vm_find_redir(vm, name, len, REDIR_DIR_OUT_FILE);
        if (out_e != nullptr && out_e->fp != nullptr) {
            (void)fflush(out_e->fp);
        }
    }
    char *cstr = (char *)malloc(len + 1);
    if (cstr == nullptr) {
        return nullptr;
    }
    memcpy(cstr, name, len);
    cstr[len] = '\0';
    cawk_input_t *in = (redir == CAWK_REDIR_INPIPE) ? cawk_input_open_pipe(cstr)
                                                    : cawk_input_open_file(cstr);
    free(cstr);
    if (in == nullptr) {
        return nullptr;
    }
    if (vm_add_redir(vm, name, len, dir, nullptr, in) == nullptr) {
        (void)cawk_input_close(in);
        return nullptr;
    }
    return in;
}

static int vm_close_redir(cawk_vm_t *vm, const char *name, size_t len) {
    for (size_t i = 0; i < vm->redir_count; ++i) {
        cawk_redir_entry_t *e = &vm->redirs[i];
        if (e->len == len && memcmp(e->name, name, len) == 0) {
            int rc = 0;
            if (e->dir == REDIR_DIR_OUT_FILE) {
                rc = fclose(e->fp) == 0 ? 0 : -1;
            } else if (e->dir == REDIR_DIR_OUT_PIPE) {
                int st = pclose(e->fp);
                rc = (st < 0) ? -1 : (WIFEXITED(st) ? WEXITSTATUS(st) : st);
            } else {
                int st = cawk_input_close(e->in);
                rc = (e->dir == REDIR_DIR_IN_PIPE && st >= 0 && WIFEXITED(st)) ? WEXITSTATUS(st)
                                                                               : (st < 0 ? -1 : 0);
            }
            free(e->name);
            vm->redirs[i] = vm->redirs[--vm->redir_count];
            return rc;
        }
    }
    return -1;
}

static int vm_fflush_redir(cawk_vm_t *vm, const char *name, size_t len, bool flush_all) {
    if (flush_all || len == 0) {
        vm_out_flush(vm);
        (void)fflush(stdout);
        for (size_t i = 0; i < vm->redir_count; ++i) {
            if (vm->redirs[i].fp != nullptr) {
                (void)fflush(vm->redirs[i].fp);
            }
        }
        return 0;
    }
    if (len == 11 && memcmp(name, "/dev/stdout", 11) == 0) {
        vm_out_flush(vm);
        return 0;
    }
    for (size_t i = 0; i < vm->redir_count; ++i) {
        cawk_redir_entry_t *e = &vm->redirs[i];
        if (e->fp != nullptr && e->len == len && memcmp(e->name, name, len) == 0) {
            return fflush(e->fp) == 0 ? 0 : -1;
        }
    }
    return -1;
}

static void vm_close_all_redirs(cawk_vm_t *vm) {
    for (size_t i = 0; i < vm->redir_count; ++i) {
        cawk_redir_entry_t *e = &vm->redirs[i];
        if (e->dir == REDIR_DIR_OUT_FILE && e->fp != nullptr) {
            (void)fclose(e->fp);
        } else if (e->dir == REDIR_DIR_OUT_PIPE && e->fp != nullptr) {
            (void)pclose(e->fp);
        } else if (e->in != nullptr) {
            (void)cawk_input_close(e->in);
        }
        free(e->name);
    }
    vm->redir_count = 0;
}

// ============================================================================
// POSIX printf / sprintf Formatter
// ============================================================================

static bool printf_append_checked(cawk_vm_t *vm, cawk_buf_t *out, const char *s, size_t n) {
    if (n == 0) {
        return true;
    }
    size_t need = 0;
    if (ckd_add(&need, out->len, n) || need > CAWK_MAX_STRING_BYTES) {
        vm_error(vm, "printf output limit exceeded");
        return false;
    }
    if (!cawk_buf_append(out, s, n)) {
        vm_error(vm, "out of memory in printf");
        return false;
    }
    return true;
}

static bool printf_append_pad(cawk_vm_t *vm, cawk_buf_t *out, size_t pad) {
    if (pad == 0) {
        return true;
    }
    size_t need = 0;
    if (ckd_add(&need, out->len, pad) || need > CAWK_MAX_STRING_BYTES) {
        vm_error(vm, "printf output limit exceeded");
        return false;
    }
    if (!cawk_buf_reserve(out, pad)) {
        vm_error(vm, "out of memory in printf");
        return false;
    }
    memset(out->data + out->len, ' ', pad);
    out->len += pad;
    out->data[out->len] = '\0';
    return true;
}

static void vm_format_printf(cawk_vm_t *vm, const char *fmt, size_t fmt_len,
                             const cawk_val_t *args, uint32_t argc, cawk_buf_t *out) {
    out->len = 0;
    const char *convfmt = vm->convfmt_buf.data != nullptr ? vm->convfmt_buf.data : "%.6g";
    uint32_t arg_i = 0;
    size_t i = 0;

    while (i < fmt_len) {
        const char *pct = cawk_simd_memchr(fmt + i, '%', fmt_len - i);
        if (pct == nullptr) {
            (void)printf_append_checked(vm, out, fmt + i, fmt_len - i);
            break;
        }
        size_t lit_len = (size_t)(pct - (fmt + i));
        if (lit_len > 0 && !printf_append_checked(vm, out, fmt + i, lit_len)) {
            return;
        }
        i = (size_t)(pct - fmt) + 1;
        if (i >= fmt_len) {
            (void)printf_append_checked(vm, out, "%", 1);
            break;
        }
        if (fmt[i] == '%') {
            if (!printf_append_checked(vm, out, "%", 1)) {
                return;
            }
            ++i;
            continue;
        }

        // Parse flags
        bool flag_left = false;
        bool flag_plus = false;
        bool flag_space = false;
        bool flag_alt = false;
        bool flag_zero = false;
        while (i < fmt_len) {
            char c = fmt[i];
            if (c == '-') {
                flag_left = true;
            } else if (c == '+') {
                flag_plus = true;
            } else if (c == ' ') {
                flag_space = true;
            } else if (c == '#') {
                flag_alt = true;
            } else if (c == '0') {
                flag_zero = true;
            } else {
                break;
            }
            ++i;
        }

        // Parse width
        bool has_width = false;
        int width = 0;
        if (i < fmt_len && fmt[i] == '*') {
            ++i;
            has_width = true;
            double wd = (arg_i < argc) ? cawk_val_to_num(&args[arg_i++]) : 0.0;
            int64_t wi = vm_double_to_i64(wd);
            if (wi < 0) {
                flag_left = true;
                wi = (wi < -1000000) ? 1000000 : -wi;
            }
            if (wi > 1000000) {
                wi = 1000000;
            }
            width = (int)wi;
        } else {
            while (i < fmt_len && fmt[i] >= '0' && fmt[i] <= '9') {
                has_width = true;
                if (width < 1000000) {
                    width = width * 10 + (fmt[i] - '0');
                }
                ++i;
            }
            if (has_width && i < fmt_len && fmt[i] == '$') {
                vm_error(vm, "'$' not permitted in awk formats");
                return;
            }
        }

        // Parse precision
        bool has_prec = false;
        int prec = 0;
        if (i < fmt_len && fmt[i] == '.') {
            ++i;
            has_prec = true;
            if (i < fmt_len && fmt[i] == '*') {
                ++i;
                double pd = (arg_i < argc) ? cawk_val_to_num(&args[arg_i++]) : 0.0;
                int64_t pi = vm_double_to_i64(pd);
                if (pi < 0) {
                    has_prec = false;
                    prec = 0;
                } else {
                    if (pi > 1000000) {
                        pi = 1000000;
                    }
                    prec = (int)pi;
                }
            } else {
                while (i < fmt_len && fmt[i] >= '0' && fmt[i] <= '9') {
                    if (prec < 1000000) {
                        prec = prec * 10 + (fmt[i] - '0');
                    }
                    ++i;
                }
            }
        }

        // Skip optional C length modifiers (l, ll, h, hh, z, j, t)
        while (i < fmt_len &&
               (fmt[i] == 'l' || fmt[i] == 'h' || fmt[i] == 'z' || fmt[i] == 'j' ||
                fmt[i] == 't')) {
            ++i;
        }
        if (i >= fmt_len) {
            break;
        }

        char spec = fmt[i++];
        cawk_val_t val = (arg_i < argc) ? args[arg_i++] : cawk_val_uninit();

        if (spec == 's') {
            size_t slen = 0;
            const char *sv = cawk_val_to_str_view(&val, convfmt, &vm->tmp2, &slen);
            if (has_prec && (size_t)prec < slen) {
                slen = (size_t)prec;
            }
            size_t pad = (has_width && (size_t)width > slen) ? ((size_t)width - slen) : 0;
            if (!flag_left && !printf_append_pad(vm, out, pad)) {
                return;
            }
            if (slen > 0 && !printf_append_checked(vm, out, sv, slen)) {
                return;
            }
            if (flag_left && !printf_append_pad(vm, out, pad)) {
                return;
            }
            continue;
        }

        if (spec == 'c') {
            bool emit_char = true;
            char ch = '\0';
            if ((val.flags & CAWK_V_STR) && !(val.flags & CAWK_V_NUM)) {
                size_t slen = 0;
                const char *sv = cawk_val_to_str_view(&val, convfmt, &vm->tmp2, &slen);
                if (slen > 0) {
                    ch = sv[0];
                } else {
                    emit_char = false; // POSIX/onetrueawk: %c on "" emits 0 bytes (t.printf2)
                }
            } else {
                ch = (char)(unsigned char)vm_double_to_i64(cawk_val_to_num(&val));
            }
            size_t clen = emit_char ? 1u : 0u;
            size_t pad = (has_width && (size_t)width > clen) ? ((size_t)width - clen) : 0;
            if (!flag_left && !printf_append_pad(vm, out, pad)) {
                return;
            }
            if (emit_char && !printf_append_checked(vm, out, &ch, 1)) {
                return;
            }
            if (flag_left && !printf_append_pad(vm, out, pad)) {
                return;
            }
            continue;
        }

        // Build clean sanitized C printf specifier into small stack buffer
        char cspec[64];
        size_t cp = 0;
        cspec[cp++] = '%';
        if (flag_left) {
            cspec[cp++] = '-';
        }
        if (flag_plus) {
            cspec[cp++] = '+';
        }
        if (flag_space) {
            cspec[cp++] = ' ';
        }
        if (flag_alt) {
            cspec[cp++] = '#';
        }
        if (flag_zero && !flag_left) {
            cspec[cp++] = '0';
        }
        if (has_width) {
            cp += (size_t)snprintf(cspec + cp, sizeof(cspec) - cp, "%d", width);
        }
        if (has_prec) {
            cp += (size_t)snprintf(cspec + cp, sizeof(cspec) - cp, ".%d", prec);
        }

        double d = cawk_val_to_num(&val);
        char stack_num[128];
        int written = 0;

        if (spec == 'd' || spec == 'i') {
            cspec[cp++] = 'l';
            cspec[cp++] = 'l';
            cspec[cp++] = 'd';
            cspec[cp] = '\0';
            long long lv = (long long)vm_double_to_i64(d);
            written = snprintf(stack_num, sizeof(stack_num), cspec, lv);
            if (written > 0 && (size_t)written < sizeof(stack_num)) {
                if (!printf_append_checked(vm, out, stack_num, (size_t)written)) {
                    return;
                }
            } else if (written > 0) {
                size_t need = 0;
                if (ckd_add(&need, out->len, (size_t)written) || need > CAWK_MAX_STRING_BYTES) {
                    vm_error(vm, "printf output limit exceeded");
                    return;
                }
                char *dyn = (char *)malloc((size_t)written + 1);
                if (dyn == nullptr) {
                    vm_error(vm, "out of memory in printf");
                    return;
                }
                snprintf(dyn, (size_t)written + 1, cspec, lv);
                bool ok = printf_append_checked(vm, out, dyn, (size_t)written);
                free(dyn);
                if (!ok) {
                    return;
                }
            }
        } else if (spec == 'u' || spec == 'o' || spec == 'x' || spec == 'X') {
            cspec[cp++] = 'l';
            cspec[cp++] = 'l';
            cspec[cp++] = spec;
            cspec[cp] = '\0';
            unsigned long long uv = (unsigned long long)vm_double_to_u64(d);
            written = snprintf(stack_num, sizeof(stack_num), cspec, uv);
            if (written > 0 && (size_t)written < sizeof(stack_num)) {
                if (!printf_append_checked(vm, out, stack_num, (size_t)written)) {
                    return;
                }
            } else if (written > 0) {
                size_t need = 0;
                if (ckd_add(&need, out->len, (size_t)written) || need > CAWK_MAX_STRING_BYTES) {
                    vm_error(vm, "printf output limit exceeded");
                    return;
                }
                char *dyn = (char *)malloc((size_t)written + 1);
                if (dyn == nullptr) {
                    vm_error(vm, "out of memory in printf");
                    return;
                }
                snprintf(dyn, (size_t)written + 1, cspec, uv);
                bool ok = printf_append_checked(vm, out, dyn, (size_t)written);
                free(dyn);
                if (!ok) {
                    return;
                }
            }
        } else if (spec == 'f' || spec == 'F' || spec == 'e' || spec == 'E' || spec == 'g' ||
                   spec == 'G' || spec == 'a' || spec == 'A') {
            cspec[cp++] = spec;
            cspec[cp] = '\0';
            written = snprintf(stack_num, sizeof(stack_num), cspec, d);
            if (written > 0 && (size_t)written < sizeof(stack_num)) {
                if (!printf_append_checked(vm, out, stack_num, (size_t)written)) {
                    return;
                }
            } else if (written > 0) {
                size_t need = 0;
                if (ckd_add(&need, out->len, (size_t)written) || need > CAWK_MAX_STRING_BYTES) {
                    vm_error(vm, "printf output limit exceeded");
                    return;
                }
                char *dyn = (char *)malloc((size_t)written + 1);
                if (dyn == nullptr) {
                    vm_error(vm, "out of memory in printf");
                    return;
                }
                snprintf(dyn, (size_t)written + 1, cspec, d);
                bool ok = printf_append_checked(vm, out, dyn, (size_t)written);
                free(dyn);
                if (!ok) {
                    return;
                }
            }
        } else {
            if (!printf_append_checked(vm, out, &spec, 1)) {
                return;
            }
        }
    }
}

// ============================================================================
// split() Built-in Implementation
// ============================================================================

static void split_store_elem(cawk_array_t *arr, uint32_t idx, const char *p, size_t len) {
    char kbuf[32];
    int klen = snprintf(kbuf, sizeof(kbuf), "%u", idx);
    cawk_val_t *slot = cawk_array_get_or_insert(arr, kbuf, (size_t)klen);
    if (slot == nullptr) {
        return;
    }
    cawk_val_release(slot);
    cawk_str_t *cs = cawk_str_new(p, len);
    if (cs == nullptr) {
        return;
    }
    cawk_val_t v = cawk_val_str_owned(cs);
    double d = 0.0;
    if (cawk_may_be_numeric(p, len) && cawk_str_is_numeric(p, len, &d)) {
        v.flags |= (CAWK_V_STRNUM | CAWK_V_NUM);
        v.num = d;
    }
    *slot = v;
}

static uint32_t vm_do_split(cawk_vm_t *vm, const char *str, size_t slen, cawk_array_t *arr,
                            bool use_const_re, const cawk_regex_t *const_re, bool has_sep_str,
                            const char *sep_str, size_t sep_len) {
    cawk_array_clear(arr);
    if (slen == 0) {
        return 0;
    }

    fs_mode_t mode = vm->fs_mode;
    char sep_ch = vm->fs_char;
    const cawk_regex_t *re = vm->fs_regex;

    if (use_const_re) {
        mode = FS_MODE_REGEX;
        re = const_re;
    } else if (has_sep_str) {
        if (sep_len == 1 && sep_str[0] == ' ') {
            mode = FS_MODE_SPACE;
        } else if (sep_len == 1) {
            mode = FS_MODE_SINGLE;
            sep_ch = sep_str[0];
        } else if (sep_len == 0) {
            mode = FS_MODE_EMPTY;
        } else {
            char re_err[128] = {0};
            re = cawk_regex_cache_get(vm->re_cache, sep_str, sep_len, re_err, sizeof(re_err));
            if (re == nullptr) {
                vm_error(vm, "invalid split regex '%.*s': %s", (int)sep_len, sep_str, re_err);
                return 0;
            }
            mode = FS_MODE_REGEX;
        }
    }

    uint32_t count = 0;
    const char *p = str;
    const char *end = str + slen;

    if (mode == FS_MODE_SPACE) {
        while (p < end) {
            p = skip_ws_nl(p, end);
            if (p >= end) {
                break;
            }
            const char *start = p;
            p = find_ws_nl(p, end);
            split_store_elem(arr, ++count, start, (size_t)(p - start));
        }
        return count;
    }

    if (mode == FS_MODE_SINGLE) {
        for (;;) {
            const char *hit = cawk_simd_memchr(p, (uint8_t)sep_ch, (size_t)(end - p));
            if (hit != nullptr) {
                split_store_elem(arr, ++count, p, (size_t)(hit - p));
                p = hit + 1;
                if (p == end) {
                    split_store_elem(arr, ++count, end, 0);
                    break;
                }
            } else {
                split_store_elem(arr, ++count, p, (size_t)(end - p));
                break;
            }
        }
        return count;
    }

    if (mode == FS_MODE_EMPTY) {
        for (size_t i = 0; i < slen; ++i) {
            split_store_elem(arr, ++count, str + i, 1);
        }
        return count;
    }

    // FS_MODE_REGEX
    size_t off = 0;
    for (;;) {
        size_t ms = 0;
        size_t me = 0;
        bool found = cawk_regex_find(re, str, slen, off, &ms, &me);
        if (found && ms == me) {
            if (off + 1 < slen) {
                found = cawk_regex_find(re, str, slen, off + 1, &ms, &me);
            } else {
                found = false;
            }
        }
        if (found) {
            split_store_elem(arr, ++count, str + off, ms - off);
            off = me;
            if (off == slen) {
                split_store_elem(arr, ++count, str + slen, 0);
                break;
            }
        } else {
            split_store_elem(arr, ++count, str + off, slen - off);
            break;
        }
    }
    return count;
}

// ============================================================================
// Variable / Array Accessors & CLI Variable Assignment (VAR=val)
// ============================================================================

static cawk_array_t *vm_get_array(cawk_vm_t *vm, uint16_t slot, bool is_local, bool mark_as_arr) {
    if (is_local) {
        cawk_frame_t *fr = &vm->frames[vm->fp - 1];
        cawk_local_t *loc = &vm->locals[fr->local_base + slot];
        if (mark_as_arr) {
            *loc->is_arr_ref = 1;
        }
        return loc->arr_ref;
    }
    if (slot == CAWK_SLOT_ENVIRON && !vm->environ_loaded) {
        vm_load_environ(vm);
    }
    if (mark_as_arr) {
        vm->global_is_arr[slot] = 1;
    }
    return &vm->global_arrays[slot];
}

// Unescape POSIX AWK string escapes for -v / VAR=val / -F
static void vm_unescape_awk(const char *src, size_t len, cawk_buf_t *dst) {
    dst->len = 0;
    size_t i = 0;
    while (i < len) {
        if (src[i] == '\\' && i + 1 < len) {
            char c = src[i + 1];
            switch (c) {
            case 'a': (void)cawk_buf_append_ch(dst, '\a'); i += 2; continue;
            case 'b': (void)cawk_buf_append_ch(dst, '\b'); i += 2; continue;
            case 'f': (void)cawk_buf_append_ch(dst, '\f'); i += 2; continue;
            case 'n': (void)cawk_buf_append_ch(dst, '\n'); i += 2; continue;
            case 'r': (void)cawk_buf_append_ch(dst, '\r'); i += 2; continue;
            case 't': (void)cawk_buf_append_ch(dst, '\t'); i += 2; continue;
            case 'v': (void)cawk_buf_append_ch(dst, '\v'); i += 2; continue;
            case '\\': (void)cawk_buf_append_ch(dst, '\\'); i += 2; continue;
            case '"': (void)cawk_buf_append_ch(dst, '"'); i += 2; continue;
            case '/': (void)cawk_buf_append_ch(dst, '/'); i += 2; continue;
            case '0': case '1': case '2': case '3':
            case '4': case '5': case '6': case '7': {
                unsigned val = 0;
                size_t j = i + 1;
                for (int k = 0; k < 3 && j < len && src[j] >= '0' && src[j] <= '7'; ++k, ++j) {
                    val = val * 8u + (unsigned)(src[j] - '0');
                }
                (void)cawk_buf_append_ch(dst, (char)(val & 0xFFu));
                i = j;
                continue;
            }
            case 'x': {
                size_t j = i + 2;
                unsigned val = 0;
                int digits = 0;
                while (j < len && digits < 2 && isxdigit((unsigned char)src[j])) {
                    unsigned d = 0;
                    char hc = src[j++];
                    if (hc >= '0' && hc <= '9') d = (unsigned)(hc - '0');
                    else if (hc >= 'a' && hc <= 'f') d = (unsigned)(hc - 'a' + 10);
                    else d = (unsigned)(hc - 'A' + 10);
                    val = val * 16u + d;
                    digits++;
                }
                if (digits > 0) {
                    (void)cawk_buf_append_ch(dst, (char)(val & 0xFFu));
                    i = j;
                    continue;
                }
                break;
            }
            default:
                break;
            }
        }
        (void)cawk_buf_append_ch(dst, src[i++]);
    }
    if (cawk_buf_reserve(dst, 1)) {
        dst->data[dst->len] = '\0';
    }
}

static bool is_valid_var_assign(const char *s, size_t len, size_t *out_eq) {
    if (len < 2) {
        return false;
    }
    unsigned char c0 = (unsigned char)s[0];
    if (!(isalpha(c0) || c0 == '_')) {
        return false;
    }
    for (size_t i = 1; i < len; ++i) {
        unsigned char c = (unsigned char)s[i];
        if (c == '=') {
            *out_eq = i;
            return true;
        }
        if (!(isalnum(c) || c == '_')) {
            return false;
        }
    }
    return false;
}

static void vm_assign_cli_var(cawk_vm_t *vm, const char *name, size_t nlen, const char *val_str,
                              size_t vlen, bool do_unescape) {
    int32_t slot = cawk_prog_find_global(vm->prog, name, nlen);
    if (slot < 0) {
        return; // Variable never referenced in compiled program
    }
    const char *uptr = val_str;
    size_t ulen = vlen;
    if (do_unescape) {
        vm_unescape_awk(val_str, vlen, &vm->tmp1);
        uptr = vm->tmp1.data != nullptr ? vm->tmp1.data : "";
        ulen = vm->tmp1.len;
    }
    cawk_str_t *cs = cawk_str_new(uptr, ulen);
    if (cs == nullptr) {
        return;
    }
    cawk_val_t v = cawk_val_str_owned(cs);
    double d = 0.0;
    if (cawk_may_be_numeric(uptr, ulen) && cawk_str_is_numeric(uptr, ulen, &d)) {
        v.flags |= (CAWK_V_STRNUM | CAWK_V_NUM);
        v.num = d;
    }
    if (slot < CAWK_SLOT_BUILTIN_COUNT) {
        vm_before_builtin_store(vm, (uint16_t)slot, vm->sp);
    }
    cawk_val_release(&vm->globals[slot]);
    vm->globals[slot] = v;
    if (slot < CAWK_SLOT_BUILTIN_COUNT) {
        vm_sync_builtin(vm, (uint16_t)slot);
    }
}

// ============================================================================
// Main Input Stream Advancement (ARGV[1..ARGC-1], VAR=val, stdin fallback)
// ============================================================================

static bool vm_open_next_main_input(cawk_vm_t *vm) {
    if (vm->cur_in != nullptr) {
        (void)cawk_input_close(vm->cur_in);
        vm->cur_in = nullptr;
    }

    int64_t argc = vm_double_to_i64(cawk_val_to_num(&vm->globals[CAWK_SLOT_ARGC]));
    if (argc > 1000000) {
        argc = 1000000;
    }
    const char *convfmt = vm->convfmt_buf.data != nullptr ? vm->convfmt_buf.data : "%.6g";

    while (vm->next_argv_idx < argc) {
        if (CAWK_UNLIKELY(vm->steps_left > 0 && --vm->steps_left == 0)) {
            vm_error(vm, "execution step limit exceeded");
            return false;
        }
        int64_t idx = vm->next_argv_idx++;
        char kbuf[32];
        int klen = snprintf(kbuf, sizeof(kbuf), "%lld", (long long)idx);
        cawk_val_t *av =
            cawk_array_get_existing(&vm->global_arrays[CAWK_SLOT_ARGV], kbuf, (size_t)klen);
        if (av == nullptr) {
            continue;
        }
        size_t alen = 0;
        const char *astr = cawk_val_to_str_view(av, convfmt, &vm->tmp2, &alen);
        if (alen == 0) {
            continue;
        }
        size_t eq = 0;
        if (is_valid_var_assign(astr, alen, &eq)) {
            vm_assign_cli_var(vm, astr, eq, astr + eq + 1, alen - eq - 1, true);
            continue;
        }

        vm->saw_input_file = true;
        cawk_str_t *fn_str = cawk_str_new(astr, alen);
        if (fn_str != nullptr) {
            cawk_val_release(&vm->globals[CAWK_SLOT_FILENAME]);
            vm->globals[CAWK_SLOT_FILENAME] = cawk_val_str_owned(fn_str);
        }
        cawk_val_release(&vm->globals[CAWK_SLOT_FNR]);
        vm->globals[CAWK_SLOT_FNR] = cawk_val_num(0.0);

        char *cpath = (char *)malloc(alen + 1);
        if (cpath == nullptr) {
            vm_error(vm, "out of memory");
            return false;
        }
        memcpy(cpath, astr, alen);
        cpath[alen] = '\0';
        vm->cur_in = cawk_input_open_file(cpath);
        free(cpath);
        if (vm->cur_in == nullptr) {
            vm_error(vm, "can't open file %.*s: %s", (int)alen, astr, strerror(errno));
            return false;
        }
        return true;
    }

    // No filenames given in ARGV -> read stdin once
    if (!vm->saw_input_file && !vm->stdin_consumed) {
        vm->stdin_consumed = true;
        cawk_val_release(&vm->globals[CAWK_SLOT_FILENAME]);
        vm->globals[CAWK_SLOT_FILENAME] = cawk_val_str_owned(cawk_str_empty());
        cawk_val_release(&vm->globals[CAWK_SLOT_FNR]);
        vm->globals[CAWK_SLOT_FNR] = cawk_val_num(0.0);
        vm->cur_in = cawk_input_open_fd(STDIN_FILENO, false);
        return vm->cur_in != nullptr;
    }

    return false;
}

static void vm_save_record_before_close(cawk_vm_t *vm) {
    if (vm->rec_dirty) {
        vm_rebuild_dollar0(vm, vm->sp);
    } else if (vm->rec_owned == nullptr && vm->rec_len > 0) {
        const char *old_ptr = vm->rec_ptr;
        const char *old_end = old_ptr + vm->rec_len;
        cawk_str_t *saved = cawk_str_new(old_ptr, vm->rec_len);
        if (saved != nullptr) {
            // Re-anchor any already-split field slices into `saved` WITHOUT discarding them!
            for (uint32_t i = 0; i < vm->fields_split; ++i) {
                if (vm->fields[i].owned == nullptr && vm->fields[i].ptr >= old_ptr &&
                    vm->fields[i].ptr <= old_end) {
                    vm->fields[i].ptr = saved->data + (vm->fields[i].ptr - old_ptr);
                }
            }
            if (vm->scan_pos >= old_ptr && vm->scan_pos <= old_end) {
                vm->scan_pos = saved->data + (vm->scan_pos - old_ptr);
            } else {
                vm->scan_pos = saved->data + saved->len;
            }
            vm->scan_end = saved->data + saved->len;
            vm->rec_owned = saved;
            vm->rec_ptr = saved->data;
            vm->rec_len = saved->len;
        }
    }
}

// Read next record from main input stream (advancing across files automatically)
static int vm_read_next_main_record(cawk_vm_t *vm, const char **out_ptr, size_t *out_len) {
    for (;;) {
        if (vm->cur_in == nullptr) {
            if (!vm_open_next_main_input(vm)) {
                return vm->had_error ? -1 : 0;
            }
        }
        int r = cawk_input_next_record(vm->cur_in, vm, out_ptr, out_len);
        if (r == 1) {
            if (CAWK_LIKELY(vm->globals[CAWK_SLOT_NR].flags == CAWK_V_NUM)) {
                vm->globals[CAWK_SLOT_NR].num += 1.0;
            } else {
                double nr = cawk_val_to_num(&vm->globals[CAWK_SLOT_NR]) + 1.0;
                cawk_val_release(&vm->globals[CAWK_SLOT_NR]);
                vm->globals[CAWK_SLOT_NR] = cawk_val_num(nr);
            }
            if (CAWK_LIKELY(vm->globals[CAWK_SLOT_FNR].flags == CAWK_V_NUM)) {
                vm->globals[CAWK_SLOT_FNR].num += 1.0;
            } else {
                double fnr = cawk_val_to_num(&vm->globals[CAWK_SLOT_FNR]) + 1.0;
                cawk_val_release(&vm->globals[CAWK_SLOT_FNR]);
                vm->globals[CAWK_SLOT_FNR] = cawk_val_num(fnr);
            }
            return 1;
        }
        if (r < 0) {
            vm_error(vm, "read error: %s", strerror(errno));
            return -1;
        }
        // EOF on current file -> preserve $0 before closing input buffer/mmap!
        vm_save_record_before_close(vm);
        (void)cawk_input_close(vm->cur_in);
        vm->cur_in = nullptr;
    }
}

// ============================================================================
// Time Builtins (systime, mktime, strftime)
// ============================================================================

static bool vm_parse_mktime_datespec(const char *s, size_t len, int64_t out_vals[7],
                                     int *out_count) {
    if (memchr(s, '\0', len) != nullptr) {
        return false;
    }
    size_t i = 0;
    int count = 0;
    while (i < len) {
        while (i < len && isspace((unsigned char)s[i])) {
            ++i;
        }
        if (i >= len) {
            break;
        }
        if (count >= 7) {
            return false;
        }
        bool neg = false;
        if (s[i] == '-') {
            neg = true;
            ++i;
        } else if (s[i] == '+') {
            ++i;
        }
        if (i >= len || s[i] < '0' || s[i] > '9') {
            return false;
        }
        uint64_t mag = 0;
        while (i < len && s[i] >= '0' && s[i] <= '9') {
            uint64_t digit = (uint64_t)(s[i] - '0');
            if (mag > 1000000000000ULL) {
                return false;
            }
            mag = mag * 10ULL + digit;
            ++i;
        }
        if (i < len && !isspace((unsigned char)s[i])) {
            return false;
        }
        out_vals[count++] = neg ? -(int64_t)mag : (int64_t)mag;
    }
    if (count < 6) {
        return false;
    }
    *out_count = count;
    return true;
}

static double vm_eval_mktime(const char *s, size_t len, bool use_utc) {
    int64_t vals[7] = {0};
    int count = 0;
    if (!vm_parse_mktime_datespec(s, len, vals, &count)) {
        return -1.0;
    }
    // Bound all components before narrowing to `int` to guarantee zero UBSan overflow
    if (vals[0] < -9999 || vals[0] > 9999 || vals[1] < -100000 || vals[1] > 100000 ||
        vals[2] < -1000000 || vals[2] > 1000000 || vals[3] < -1000000 || vals[3] > 1000000 ||
        vals[4] < -1000000 || vals[4] > 1000000 || vals[5] < -100000000 || vals[5] > 100000000) {
        return -1.0;
    }
    int isdst = use_utc ? 0 : -1;
    if (count == 7) {
        if (vals[6] < -1000000 || vals[6] > 1000000) {
            return -1.0;
        }
        isdst = (vals[6] < 0) ? -1 : ((vals[6] > 0) ? 1 : 0);
    }

    struct tm tmv;
    memset(&tmv, 0, sizeof(tmv));
    tmv.tm_year = (int)(vals[0] - 1900);
    tmv.tm_mon = (int)(vals[1] - 1);
    tmv.tm_mday = (int)vals[2];
    tmv.tm_hour = (int)vals[3];
    tmv.tm_min = (int)vals[4];
    tmv.tm_sec = (int)vals[5];
    tmv.tm_isdst = use_utc ? 0 : isdst;

    time_t res = 0;
    if (use_utc) {
        res = timegm(&tmv);
    } else {
        tzset();
        res = mktime(&tmv);
    }
    return (res == (time_t)-1) ? -1.0 : (double)res;
}

static cawk_str_t *vm_eval_strftime(cawk_vm_t *vm, const char *fmt_ptr, size_t fmt_len, double ts,
                                    bool use_utc) {
    if (fmt_len == 0) {
        return cawk_str_empty();
    }
    if (memchr(fmt_ptr, '\0', fmt_len) != nullptr) {
        return cawk_str_empty();
    }
    if (fmt_len > CAWK_MAX_STRING_BYTES) {
        vm_error(vm, "strftime output limit exceeded");
        return nullptr;
    }
    if (!isfinite(ts) || ts < -62135596800.0 || ts > 253402300799.0) {
        return cawk_str_empty();
    }
    time_t tt = (time_t)ts;
    struct tm tmv;
    struct tm *tm_res = nullptr;
    if (use_utc) {
        tm_res = gmtime_r(&tt, &tmv);
    } else {
        tzset();
        tm_res = localtime_r(&tt, &tmv);
    }
    if (tm_res == nullptr) {
        return cawk_str_empty();
    }

    // Prepend sentinel 'X' so strftime returning 0 unambiguously means buffer-too-small
    size_t sfmt_size = fmt_len + 2;
    char small_fmt[256];
    char *sfmt = small_fmt;
    if (sfmt_size > sizeof(small_fmt)) {
        sfmt = (char *)malloc(sfmt_size);
        if (sfmt == nullptr) {
            vm_error(vm, "out of memory in strftime()");
            return nullptr;
        }
    }
    sfmt[0] = 'X';
    memcpy(sfmt + 1, fmt_ptr, fmt_len);
    sfmt[fmt_len + 1] = '\0';

    const size_t max_buf = CAWK_MAX_STRING_BYTES + 2;
    char small_out[256];
    if (fmt_len < 128) {
        size_t n = strftime(small_out, sizeof(small_out), sfmt, &tmv);
        if (n > 0) {
            if (sfmt != small_fmt) {
                free(sfmt);
            }
            cawk_str_t *out = cawk_str_new(small_out + 1, n - 1);
            if (out == nullptr) {
                vm_error(vm, "out of memory in strftime()");
                return nullptr;
            }
            return out;
        }
    }

    size_t cap = 512;
    if (fmt_len >= 256) {
        size_t doubled = 0;
        if (ckd_mul(&doubled, fmt_len, (size_t)2) || ckd_add(&cap, doubled, (size_t)64) ||
            cap > max_buf) {
            cap = max_buf;
        }
    }

    char *heap_out = nullptr;
    cawk_str_t *result = nullptr;
    for (;;) {
        char *nb = (char *)realloc(heap_out, cap);
        if (nb == nullptr) {
            free(heap_out);
            if (sfmt != small_fmt) {
                free(sfmt);
            }
            vm_error(vm, "out of memory in strftime()");
            return nullptr;
        }
        heap_out = nb;
        size_t n = strftime(heap_out, cap, sfmt, &tmv);
        if (n > 0) {
            size_t out_len = n - 1;
            if (out_len > CAWK_MAX_STRING_BYTES) {
                vm_error(vm, "strftime output limit exceeded");
            } else {
                result = cawk_str_new(heap_out + 1, out_len);
                if (result == nullptr) {
                    vm_error(vm, "out of memory in strftime()");
                }
            }
            break;
        }
        if (cap >= max_buf) {
            vm_error(vm, "strftime output limit exceeded");
            break;
        }
        size_t next_cap = 0;
        if (ckd_mul(&next_cap, cap, (size_t)2) || next_cap > max_buf) {
            next_cap = max_buf;
        }
        cap = next_cap;
    }

    free(heap_out);
    if (sfmt != small_fmt) {
        free(sfmt);
    }
    return result;
}

// ============================================================================
// Iterator Stack Cleanup Helpers
// ============================================================================

static void vm_iter_pop_one(cawk_vm_t *vm) {
    if (vm->iter_sp == 0) {
        return;
    }
    cawk_iter_t *it = &vm->iters[--vm->iter_sp];
    for (uint32_t i = 0; i < it->count; ++i) {
        cawk_str_release(it->keys[i]);
    }
    free(it->keys);
    it->keys = nullptr;
    it->count = 0;
    it->idx = 0;
}

static void vm_unwind_iters_to(cawk_vm_t *vm, uint32_t base) {
    while (vm->iter_sp > base) {
        vm_iter_pop_one(vm);
    }
}

static void vm_unwind_call_frames(cawk_vm_t *vm) {
    while (vm->fp > 0) {
        cawk_frame_t *fr = &vm->frames[--vm->fp];
        vm_unwind_iters_to(vm, fr->iter_base);
        for (uint16_t i = 0; i < fr->param_count; ++i) {
            cawk_local_t *loc = &vm->locals[fr->local_base + i];
            cawk_val_release(&loc->val);
            cawk_array_destroy(&loc->local_arr);
        }
        vm->local_sp = fr->local_base;
    }
    vm_unwind_iters_to(vm, 0);
}

static void vm_clear_stack(cawk_vm_t *vm) {
    while (vm->sp > 0) {
        cawk_val_release(&vm->stack[--vm->sp]);
    }
}

// ============================================================================
// Compound Arithmetic Helper
// ============================================================================

static bool vm_apply_compound_op(cawk_vm_t *vm, uint8_t co, double a, double b, double *out) {
    switch (co) {
    case CAWK_CO_ADD:
        *out = a + b;
        return true;
    case CAWK_CO_SUB:
        *out = a - b;
        return true;
    case CAWK_CO_MUL:
        *out = a * b;
        return true;
    case CAWK_CO_DIV:
        if (CAWK_UNLIKELY(b == 0.0)) {
            vm_error(vm, "division by zero");
            return false;
        }
        *out = a / b;
        return true;
    case CAWK_CO_MOD:
        if (CAWK_UNLIKELY(b == 0.0)) {
            vm_error(vm, "division by zero in modulo");
            return false;
        }
        *out = fmod(a, b);
        return true;
    case CAWK_CO_POW:
        *out = pow(a, b);
        return true;
    default:
        *out = a;
        return true;
    }
}

// ============================================================================
// Computed-Goto Bytecode Interpreter
// ============================================================================

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wgnu-label-as-value"
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpedantic"
#endif

static vm_status_t vm_exec(cawk_vm_t *vm, uint32_t entry_ip) {
    const cawk_prog_t *prog = vm->prog;
    const cawk_ins_t *code = prog->code;
    const double *nums = prog->nums;
    cawk_str_t *const *strs = prog->strs;
    cawk_regex_t *const *regexes = prog->regexes;
    cawk_val_t *stack = vm->stack;
    cawk_val_t *globals = vm->globals;

    uint32_t ip = entry_ip;
    uint32_t sp = vm->sp;
    cawk_ins_t ins;

    static const void *const dispatch[CAWK_OP_COUNT] = {
        [OP_HALT] = &&L_OP_HALT,
        [OP_PUSH_NUM] = &&L_OP_PUSH_NUM,
        [OP_PUSH_STR] = &&L_OP_PUSH_STR,
        [OP_PUSH_UNINIT] = &&L_OP_PUSH_UNINIT,
        [OP_POP] = &&L_OP_POP,

        [OP_LOAD_GLOBAL] = &&L_OP_LOAD_GLOBAL,
        [OP_STORE_GLOBAL] = &&L_OP_STORE_GLOBAL,
        [OP_LOAD_LOCAL] = &&L_OP_LOAD_LOCAL,
        [OP_STORE_LOCAL] = &&L_OP_STORE_LOCAL,

        [OP_LOAD_FIELD0] = &&L_OP_LOAD_FIELD0,
        [OP_LOAD_FIELD_CONST] = &&L_OP_LOAD_FIELD_CONST,
        [OP_LOAD_FIELD] = &&L_OP_LOAD_FIELD,
        [OP_STORE_FIELD0] = &&L_OP_STORE_FIELD0,
        [OP_STORE_FIELD] = &&L_OP_STORE_FIELD,

        [OP_JOIN_KEYS] = &&L_OP_JOIN_KEYS,
        [OP_ARR_GET] = &&L_OP_ARR_GET,
        [OP_ARR_SET] = &&L_OP_ARR_SET,
        [OP_ARR_IN] = &&L_OP_ARR_IN,
        [OP_ARR_DEL] = &&L_OP_ARR_DEL,
        [OP_ARR_CLEAR] = &&L_OP_ARR_CLEAR,

        [OP_ADD] = &&L_OP_ADD,
        [OP_SUB] = &&L_OP_SUB,
        [OP_MUL] = &&L_OP_MUL,
        [OP_DIV] = &&L_OP_DIV,
        [OP_MOD] = &&L_OP_MOD,
        [OP_POW] = &&L_OP_POW,

        [OP_EQ] = &&L_OP_EQ,
        [OP_NE] = &&L_OP_NE,
        [OP_LT] = &&L_OP_LT,
        [OP_LE] = &&L_OP_LE,
        [OP_GT] = &&L_OP_GT,
        [OP_GE] = &&L_OP_GE,

        [OP_CONCAT] = &&L_OP_CONCAT,
        [OP_CONCAT_N] = &&L_OP_CONCAT_N,
        [OP_NOT] = &&L_OP_NOT,
        [OP_NEG] = &&L_OP_NEG,
        [OP_POS] = &&L_OP_POS,
        [OP_TO_BOOL] = &&L_OP_TO_BOOL,

        [OP_MATCH_CONST] = &&L_OP_MATCH_CONST,
        [OP_MATCH_DOLLAR0] = &&L_OP_MATCH_DOLLAR0,
        [OP_MATCH_DOLLAR0_JZ] = &&L_OP_MATCH_DOLLAR0_JZ,
        [OP_MATCH_DYN] = &&L_OP_MATCH_DYN,

        [OP_INCDEC_GLOBAL] = &&L_OP_INCDEC_GLOBAL,
        [OP_INCDEC_LOCAL] = &&L_OP_INCDEC_LOCAL,
        [OP_INCDEC_FIELD] = &&L_OP_INCDEC_FIELD,
        [OP_INCDEC_ARR] = &&L_OP_INCDEC_ARR,

        [OP_COMPOUND_GLOBAL] = &&L_OP_COMPOUND_GLOBAL,
        [OP_COMPOUND_LOCAL] = &&L_OP_COMPOUND_LOCAL,
        [OP_COMPOUND_FIELD] = &&L_OP_COMPOUND_FIELD,
        [OP_COMPOUND_ARR] = &&L_OP_COMPOUND_ARR,

        [OP_ADD_FIELD_TO_VAR] = &&L_OP_ADD_FIELD_TO_VAR,
        [OP_ARR_INC_FIELD] = &&L_OP_ARR_INC_FIELD,
        [OP_ARR_ADD_FIELD] = &&L_OP_ARR_ADD_FIELD,

        [OP_JMP] = &&L_OP_JMP,
        [OP_JMP_IF_FALSE] = &&L_OP_JMP_IF_FALSE,
        [OP_JMP_IF_TRUE] = &&L_OP_JMP_IF_TRUE,
        [OP_AND_SHORT] = &&L_OP_AND_SHORT,
        [OP_OR_SHORT] = &&L_OP_OR_SHORT,

        [OP_RANGE_CHECK] = &&L_OP_RANGE_CHECK,
        [OP_RANGE_SET] = &&L_OP_RANGE_SET,
        [OP_RANGE_END_CHECK] = &&L_OP_RANGE_END_CHECK,

        [OP_FOR_IN_INIT] = &&L_OP_FOR_IN_INIT,
        [OP_FOR_IN_NEXT] = &&L_OP_FOR_IN_NEXT,
        [OP_FOR_IN_POP] = &&L_OP_FOR_IN_POP,

        [OP_NEXT] = &&L_OP_NEXT,
        [OP_NEXTFILE] = &&L_OP_NEXTFILE,
        [OP_EXIT] = &&L_OP_EXIT,
        [OP_CALL_USER] = &&L_OP_CALL_USER,
        [OP_RETURN] = &&L_OP_RETURN,

        [OP_PRINT_DOLLAR0] = &&L_OP_PRINT_DOLLAR0,
        [OP_PRINT] = &&L_OP_PRINT,
        [OP_PRINTF] = &&L_OP_PRINTF,
        [OP_GETLINE] = &&L_OP_GETLINE,
        [OP_LENGTH] = &&L_OP_LENGTH,
        [OP_SPLIT] = &&L_OP_SPLIT,
        [OP_SUB_GSUB] = &&L_OP_SUB_GSUB,
        [OP_BUILTIN] = &&L_OP_BUILTIN,
    };

#define DISPATCH()                                                                                 \
    do {                                                                                           \
        ins = code[ip++];                                                                          \
        goto *dispatch[ins.op];                                                                    \
    } while (0)

#define CHECK_STACK(need)                                                                          \
    do {                                                                                           \
        if (CAWK_UNLIKELY(sp + (need) >= CAWK_STACK_CAP)) {                                        \
            vm->sp = sp;                                                                           \
            vm_error(vm, "VM operand stack overflow");                                             \
            return VM_RUN_ERROR;                                                                   \
        }                                                                                          \
    } while (0)

    DISPATCH();

L_OP_HALT:
    vm->sp = sp;
    return VM_RUN_OK;

L_OP_PUSH_NUM:
    CHECK_STACK(1);
    stack[sp++] = cawk_val_num(nums[ins.b]);
    DISPATCH();

L_OP_PUSH_STR:
    CHECK_STACK(1);
    stack[sp++] = cawk_val_str_owned(strs[ins.b]);
    DISPATCH();

L_OP_PUSH_UNINIT:
    CHECK_STACK(1);
    stack[sp++] = cawk_val_uninit();
    DISPATCH();

L_OP_POP:
    cawk_val_release(&stack[--sp]);
    DISPATCH();

L_OP_LOAD_GLOBAL: {
    CHECK_STACK(1);
    uint16_t slot = ins.a;
    if (CAWK_UNLIKELY((ins.flags & CAWK_F_ALLOW_ARR) == 0 && vm->global_is_arr[slot] != 0)) {
        vm->sp = sp;
        vm_error(vm, "can't use array in scalar context");
        return VM_RUN_ERROR;
    }
    if (CAWK_UNLIKELY(slot == CAWK_SLOT_NF)) {
        vm_ensure_fields(vm, UINT32_MAX);
    }
    cawk_val_t gv = globals[slot];
    if ((gv.flags & CAWK_V_STR) && !(gv.flags & CAWK_V_BORROWED)) {
        cawk_str_retain(gv.s.str);
    }
    stack[sp++] = gv;
    DISPATCH();
}

L_OP_STORE_GLOBAL: {
    uint16_t slot = ins.a;
    if (CAWK_UNLIKELY(slot == CAWK_SLOT_NF)) {
        double nf_val = cawk_val_to_num(&stack[sp - 1]);
        vm_set_nf_double(vm, nf_val, sp);
        if (vm->had_error) {
            vm->sp = sp;
            return VM_RUN_ERROR;
        }
        if (ins.flags & CAWK_F_POP) {
            cawk_val_release(&stack[--sp]);
        }
        DISPATCH();
    }
    if (CAWK_UNLIKELY(slot < CAWK_SLOT_BUILTIN_COUNT)) {
        vm_before_builtin_store(vm, slot, sp);
    }
    cawk_val_t val = stack[sp - 1];
    if (ins.flags & CAWK_F_POP) {
        --sp;
        cawk_val_t owned = vm_move_to_owned(val);
        cawk_val_release(&globals[slot]);
        globals[slot] = owned;
    } else {
        cawk_val_t owned = cawk_val_copy_owned(&val);
        cawk_val_release(&globals[slot]);
        globals[slot] = owned;
    }
    if (CAWK_UNLIKELY(slot < CAWK_SLOT_BUILTIN_COUNT)) {
        vm_sync_builtin(vm, slot);
        if (vm->had_error) {
            vm->sp = sp;
            return VM_RUN_ERROR;
        }
    }
    DISPATCH();
}

L_OP_LOAD_LOCAL: {
    CHECK_STACK(1);
    cawk_frame_t *fr = &vm->frames[vm->fp - 1];
    cawk_local_t *loc = &vm->locals[fr->local_base + ins.a];
    if (CAWK_UNLIKELY((ins.flags & CAWK_F_ALLOW_ARR) == 0 && *loc->is_arr_ref != 0)) {
        vm->sp = sp;
        vm_error(vm, "can't use array parameter in scalar context");
        return VM_RUN_ERROR;
    }
    cawk_val_t lv = loc->val;
    if ((lv.flags & CAWK_V_STR) && !(lv.flags & CAWK_V_BORROWED)) {
        cawk_str_retain(lv.s.str);
    }
    stack[sp++] = lv;
    DISPATCH();
}

L_OP_STORE_LOCAL: {
    cawk_frame_t *fr = &vm->frames[vm->fp - 1];
    cawk_local_t *loc = &vm->locals[fr->local_base + ins.a];
    if (CAWK_UNLIKELY(*loc->is_arr_ref != 0)) {
        vm->sp = sp;
        vm_error(vm, "can't assign to array parameter; it's an array name");
        return VM_RUN_ERROR;
    }
    cawk_val_t *dst = &loc->val;
    cawk_val_t val = stack[sp - 1];
    if (ins.flags & CAWK_F_POP) {
        --sp;
        cawk_val_t owned = vm_move_to_owned(val);
        cawk_val_release(dst);
        *dst = owned;
    } else {
        cawk_val_t owned = cawk_val_copy_owned(&val);
        cawk_val_release(dst);
        *dst = owned;
    }
    DISPATCH();
}

L_OP_LOAD_FIELD0: {
    CHECK_STACK(1);
    cawk_val_t fv = vm_load_field0_val(vm, sp);
    stack[sp++] = fv;
    DISPATCH();
}

L_OP_LOAD_FIELD_CONST: {
    CHECK_STACK(1);
    cawk_val_t fv = vm_load_field_val(vm, ins.b, sp);
    stack[sp++] = fv;
    DISPATCH();
}

L_OP_LOAD_FIELD: {
    cawk_val_t idx_v = stack[--sp];
    double df = cawk_val_to_num(&idx_v);
    cawk_val_release(&idx_v);
    int64_t idx = 0;
    if (CAWK_UNLIKELY(!vm_check_field_idx(vm, df, &idx))) {
        vm->sp = sp;
        return VM_RUN_ERROR;
    }
    cawk_val_t fv = vm_load_field_val(vm, (uint32_t)idx, sp);
    stack[sp++] = fv;
    DISPATCH();
}

L_OP_STORE_FIELD0: {
    cawk_val_t val = stack[sp - 1];
    vm_store_field_val(vm, 0, &val, sp);
    if (ins.flags & CAWK_F_POP) {
        cawk_val_release(&stack[--sp]);
    }
    if (vm->had_error) {
        vm->sp = sp;
        return VM_RUN_ERROR;
    }
    DISPATCH();
}

L_OP_STORE_FIELD: {
    cawk_val_t val = stack[--sp];
    cawk_val_t idx_v = stack[--sp];
    double df = cawk_val_to_num(&idx_v);
    cawk_val_release(&idx_v);
    int64_t idx = 0;
    if (CAWK_UNLIKELY(!vm_check_field_idx(vm, df, &idx))) {
        cawk_val_release(&val);
        vm->sp = sp;
        return VM_RUN_ERROR;
    }
    if (!(ins.flags & CAWK_F_POP)) {
        val = vm_move_to_owned(val);
    }
    vm_store_field_val(vm, idx, &val, sp);
    if (ins.flags & CAWK_F_POP) {
        cawk_val_release(&val);
    } else {
        stack[sp++] = val;
    }
    if (vm->had_error) {
        vm->sp = sp;
        return VM_RUN_ERROR;
    }
    DISPATCH();
}

L_OP_JOIN_KEYS: {
    uint16_t n = ins.a;
    uint32_t base = sp - n;
    const char *convfmt = vm->convfmt_buf.data != nullptr ? vm->convfmt_buf.data : "%.6g";
    const char *sep = vm->subsep_buf.data != nullptr ? vm->subsep_buf.data : "\034";
    size_t sep_len = vm->subsep_buf.len;
    vm->tmp1.len = 0;
    bool overflow = false;
    for (uint16_t i = 0; i < n; ++i) {
        if (!overflow && i > 0 && sep_len > 0) {
            size_t next_len = 0;
            if (ckd_add(&next_len, vm->tmp1.len, sep_len) || next_len > CAWK_MAX_STRING_BYTES ||
                !cawk_buf_append(&vm->tmp1, sep, sep_len)) {
                overflow = true;
            }
        }
        if (!overflow) {
            size_t slen = 0;
            const char *sv = cawk_val_to_str_view(&stack[base + i], convfmt, &vm->tmp2, &slen);
            if (slen > 0) {
                size_t next_len = 0;
                if (ckd_add(&next_len, vm->tmp1.len, slen) || next_len > CAWK_MAX_STRING_BYTES ||
                    !cawk_buf_append(&vm->tmp1, sv, slen)) {
                    overflow = true;
                }
            }
        }
        cawk_val_release(&stack[base + i]);
    }
    sp = base;
    if (CAWK_UNLIKELY(overflow)) {
        vm->sp = sp;
        vm_error(vm, "string length limit exceeded");
        return VM_RUN_ERROR;
    }
    cawk_str_t *joined =
        cawk_str_new(vm->tmp1.data != nullptr ? vm->tmp1.data : "", vm->tmp1.len);
    stack[sp++] = cawk_val_str_owned(joined != nullptr ? joined : cawk_str_empty());
    DISPATCH();
}

L_OP_ARR_GET: {
    cawk_val_t key_v = stack[--sp];
    const char *convfmt = vm->convfmt_buf.data != nullptr ? vm->convfmt_buf.data : "%.6g";
    size_t klen = 0;
    const char *kptr = cawk_val_to_str_view(&key_v, convfmt, &vm->tmp1, &klen);
    cawk_array_t *arr = vm_get_array(vm, ins.a, (ins.flags & CAWK_F_LOCAL) != 0, true);
    cawk_val_t *entry = cawk_array_get_or_insert(arr, kptr, klen);
    cawk_val_release(&key_v);
    if (entry == nullptr) {
        stack[sp++] = cawk_val_uninit();
    } else {
        cawk_val_t ev = *entry;
        if ((ev.flags & CAWK_V_STR) && !(ev.flags & CAWK_V_BORROWED)) {
            cawk_str_retain(ev.s.str);
        }
        stack[sp++] = ev;
    }
    DISPATCH();
}

L_OP_ARR_SET: {
    cawk_val_t val = stack[--sp];
    cawk_val_t key_v = stack[--sp];
    const char *convfmt = vm->convfmt_buf.data != nullptr ? vm->convfmt_buf.data : "%.6g";
    size_t klen = 0;
    const char *kptr = cawk_val_to_str_view(&key_v, convfmt, &vm->tmp1, &klen);
    cawk_array_t *arr = vm_get_array(vm, ins.a, (ins.flags & CAWK_F_LOCAL) != 0, true);
    cawk_val_t *entry = cawk_array_get_or_insert(arr, kptr, klen);
    cawk_val_release(&key_v);
    if (entry != nullptr) {
        if (ins.flags & CAWK_F_POP) {
            cawk_val_t owned = vm_move_to_owned(val);
            cawk_val_release(entry);
            *entry = owned;
        } else {
            cawk_val_t owned = cawk_val_copy_owned(&val);
            cawk_val_release(entry);
            *entry = owned;
            stack[sp++] = val;
        }
    } else {
        if (ins.flags & CAWK_F_POP) {
            cawk_val_release(&val);
        } else {
            stack[sp++] = val;
        }
    }
    DISPATCH();
}

L_OP_ARR_IN: {
    cawk_val_t key_v = stack[--sp];
    const char *convfmt = vm->convfmt_buf.data != nullptr ? vm->convfmt_buf.data : "%.6g";
    size_t klen = 0;
    const char *kptr = cawk_val_to_str_view(&key_v, convfmt, &vm->tmp1, &klen);
    cawk_array_t *arr = vm_get_array(vm, ins.a, (ins.flags & CAWK_F_LOCAL) != 0, true);
    bool has = cawk_array_has(arr, kptr, klen);
    cawk_val_release(&key_v);
    stack[sp++] = cawk_val_num(has ? 1.0 : 0.0);
    DISPATCH();
}

L_OP_ARR_DEL: {
    cawk_val_t key_v = stack[--sp];
    const char *convfmt = vm->convfmt_buf.data != nullptr ? vm->convfmt_buf.data : "%.6g";
    size_t klen = 0;
    const char *kptr = cawk_val_to_str_view(&key_v, convfmt, &vm->tmp1, &klen);
    cawk_array_t *arr = vm_get_array(vm, ins.a, (ins.flags & CAWK_F_LOCAL) != 0, true);
    cawk_array_delete(arr, kptr, klen);
    cawk_val_release(&key_v);
    DISPATCH();
}

L_OP_ARR_CLEAR: {
    cawk_array_t *arr = vm_get_array(vm, ins.a, (ins.flags & CAWK_F_LOCAL) != 0, true);
    cawk_array_clear(arr);
    DISPATCH();
}

L_OP_ADD: {
    cawk_val_t b = stack[--sp];
    cawk_val_t a = stack[--sp];
    double r = cawk_val_to_num(&a) + cawk_val_to_num(&b);
    cawk_val_release(&a);
    cawk_val_release(&b);
    stack[sp++] = cawk_val_num(r);
    DISPATCH();
}

L_OP_SUB: {
    cawk_val_t b = stack[--sp];
    cawk_val_t a = stack[--sp];
    double r = cawk_val_to_num(&a) - cawk_val_to_num(&b);
    cawk_val_release(&a);
    cawk_val_release(&b);
    stack[sp++] = cawk_val_num(r);
    DISPATCH();
}

L_OP_MUL: {
    cawk_val_t b = stack[--sp];
    cawk_val_t a = stack[--sp];
    double r = cawk_val_to_num(&a) * cawk_val_to_num(&b);
    cawk_val_release(&a);
    cawk_val_release(&b);
    stack[sp++] = cawk_val_num(r);
    DISPATCH();
}

L_OP_DIV: {
    cawk_val_t b = stack[--sp];
    cawk_val_t a = stack[--sp];
    double db = cawk_val_to_num(&b);
    double da = cawk_val_to_num(&a);
    cawk_val_release(&a);
    cawk_val_release(&b);
    if (CAWK_UNLIKELY(db == 0.0)) {
        vm->sp = sp;
        vm_error(vm, "division by zero");
        return VM_RUN_ERROR;
    }
    stack[sp++] = cawk_val_num(da / db);
    DISPATCH();
}

L_OP_MOD: {
    cawk_val_t b = stack[--sp];
    cawk_val_t a = stack[--sp];
    double db = cawk_val_to_num(&b);
    double da = cawk_val_to_num(&a);
    cawk_val_release(&a);
    cawk_val_release(&b);
    if (CAWK_UNLIKELY(db == 0.0)) {
        vm->sp = sp;
        vm_error(vm, "division by zero in modulo");
        return VM_RUN_ERROR;
    }
    stack[sp++] = cawk_val_num(fmod(da, db));
    DISPATCH();
}

L_OP_POW: {
    cawk_val_t b = stack[--sp];
    cawk_val_t a = stack[--sp];
    double r = pow(cawk_val_to_num(&a), cawk_val_to_num(&b));
    cawk_val_release(&a);
    cawk_val_release(&b);
    stack[sp++] = cawk_val_num(r);
    DISPATCH();
}

L_OP_EQ: {
    cawk_val_t b = stack[--sp];
    cawk_val_t a = stack[--sp];
    int c = cawk_val_cmp(&a, &b, vm->convfmt_buf.data);
    cawk_val_release(&a);
    cawk_val_release(&b);
    stack[sp++] = cawk_val_num(c == 0 ? 1.0 : 0.0);
    DISPATCH();
}

L_OP_NE: {
    cawk_val_t b = stack[--sp];
    cawk_val_t a = stack[--sp];
    int c = cawk_val_cmp(&a, &b, vm->convfmt_buf.data);
    cawk_val_release(&a);
    cawk_val_release(&b);
    stack[sp++] = cawk_val_num(c != 0 ? 1.0 : 0.0);
    DISPATCH();
}

L_OP_LT: {
    cawk_val_t b = stack[--sp];
    cawk_val_t a = stack[--sp];
    int c = cawk_val_cmp(&a, &b, vm->convfmt_buf.data);
    cawk_val_release(&a);
    cawk_val_release(&b);
    stack[sp++] = cawk_val_num(c < 0 ? 1.0 : 0.0);
    DISPATCH();
}

L_OP_LE: {
    cawk_val_t b = stack[--sp];
    cawk_val_t a = stack[--sp];
    int c = cawk_val_cmp(&a, &b, vm->convfmt_buf.data);
    cawk_val_release(&a);
    cawk_val_release(&b);
    stack[sp++] = cawk_val_num(c <= 0 ? 1.0 : 0.0);
    DISPATCH();
}

L_OP_GT: {
    cawk_val_t b = stack[--sp];
    cawk_val_t a = stack[--sp];
    int c = cawk_val_cmp(&a, &b, vm->convfmt_buf.data);
    cawk_val_release(&a);
    cawk_val_release(&b);
    stack[sp++] = cawk_val_num(c > 0 ? 1.0 : 0.0);
    DISPATCH();
}

L_OP_GE: {
    cawk_val_t b = stack[--sp];
    cawk_val_t a = stack[--sp];
    int c = cawk_val_cmp(&a, &b, vm->convfmt_buf.data);
    cawk_val_release(&a);
    cawk_val_release(&b);
    stack[sp++] = cawk_val_num(c >= 0 ? 1.0 : 0.0);
    DISPATCH();
}

L_OP_CONCAT: {
    cawk_val_t b = stack[--sp];
    cawk_val_t a = stack[--sp];
    size_t la = 0;
    size_t lb = 0;
    const char *sa = cawk_val_to_str_view(&a, vm->convfmt_buf.data, &vm->tmp1, &la);
    const char *sb = cawk_val_to_str_view(&b, vm->convfmt_buf.data, &vm->tmp2, &lb);
    size_t total_len = 0;
    if (CAWK_UNLIKELY(ckd_add(&total_len, la, lb) || total_len > CAWK_MAX_STRING_BYTES)) {
        cawk_val_release(&a);
        cawk_val_release(&b);
        vm->sp = sp;
        vm_error(vm, "string length limit exceeded");
        return VM_RUN_ERROR;
    }
    vm->tmp3.len = 0;
    if (CAWK_UNLIKELY(!cawk_buf_reserve(&vm->tmp3, total_len + 1))) {
        cawk_val_release(&a);
        cawk_val_release(&b);
        vm->sp = sp;
        vm_error(vm, "out of memory");
        return VM_RUN_ERROR;
    }
    if (la > 0) {
        (void)cawk_buf_append(&vm->tmp3, sa, la);
    }
    if (lb > 0) {
        (void)cawk_buf_append(&vm->tmp3, sb, lb);
    }
    cawk_val_release(&a);
    cawk_val_release(&b);
    cawk_str_t *res = cawk_str_new(vm->tmp3.data != nullptr ? vm->tmp3.data : "", vm->tmp3.len);
    stack[sp++] = cawk_val_str_owned(res != nullptr ? res : cawk_str_empty());
    DISPATCH();
}

L_OP_CONCAT_N: {
    uint16_t n = ins.a;
    uint32_t base = sp - n;
    vm->tmp1.len = 0;
    bool overflow = false;
    for (uint16_t i = 0; i < n; ++i) {
        if (!overflow) {
            size_t slen = 0;
            const char *sv =
                cawk_val_to_str_view(&stack[base + i], vm->convfmt_buf.data, &vm->tmp2, &slen);
            if (slen > 0) {
                size_t next_len = 0;
                if (ckd_add(&next_len, vm->tmp1.len, slen) || next_len > CAWK_MAX_STRING_BYTES ||
                    !cawk_buf_append(&vm->tmp1, sv, slen)) {
                    overflow = true;
                }
            }
        }
        cawk_val_release(&stack[base + i]);
    }
    sp = base;
    if (CAWK_UNLIKELY(overflow)) {
        vm->sp = sp;
        vm_error(vm, "string length limit exceeded");
        return VM_RUN_ERROR;
    }
    cawk_str_t *res = cawk_str_new(vm->tmp1.data != nullptr ? vm->tmp1.data : "", vm->tmp1.len);
    stack[sp++] = cawk_val_str_owned(res != nullptr ? res : cawk_str_empty());
    DISPATCH();
}

L_OP_NOT: {
    cawk_val_t v = stack[--sp];
    bool t = cawk_val_truthy(&v);
    cawk_val_release(&v);
    stack[sp++] = cawk_val_num(t ? 0.0 : 1.0);
    DISPATCH();
}

L_OP_NEG: {
    cawk_val_t v = stack[--sp];
    double d = -cawk_val_to_num(&v);
    if (d == 0.0) {
        d = 0.0;
    }
    cawk_val_release(&v);
    stack[sp++] = cawk_val_num(d);
    DISPATCH();
}

L_OP_POS: {
    cawk_val_t v = stack[--sp];
    double d = cawk_val_to_num(&v);
    cawk_val_release(&v);
    stack[sp++] = cawk_val_num(d);
    DISPATCH();
}

L_OP_TO_BOOL: {
    cawk_val_t v = stack[--sp];
    bool t = cawk_val_truthy(&v);
    cawk_val_release(&v);
    stack[sp++] = cawk_val_num(t ? 1.0 : 0.0);
    DISPATCH();
}

L_OP_MATCH_CONST: {
    cawk_val_t v = stack[--sp];
    size_t slen = 0;
    const char *sv = cawk_val_to_str_view(&v, vm->convfmt_buf.data, &vm->tmp1, &slen);
    bool hit = cawk_regex_test(regexes[ins.b], sv, slen);
    cawk_val_release(&v);
    if (ins.flags & CAWK_F_NEGATE) {
        hit = !hit;
    }
    stack[sp++] = cawk_val_num(hit ? 1.0 : 0.0);
    DISPATCH();
}

L_OP_MATCH_DOLLAR0: {
    CHECK_STACK(1);
    size_t d0_len = 0;
    const char *d0_ptr = vm_dollar0_str_view(vm, sp, &vm->tmp1, &d0_len);
    bool hit = cawk_regex_test(regexes[ins.b], d0_ptr, d0_len);
    if (ins.flags & CAWK_F_NEGATE) {
        hit = !hit;
    }
    stack[sp++] = cawk_val_num(hit ? 1.0 : 0.0);
    DISPATCH();
}

L_OP_MATCH_DOLLAR0_JZ: {
    size_t d0_len = 0;
    const char *d0_ptr = vm_dollar0_str_view(vm, sp, &vm->tmp1, &d0_len);
    bool hit = cawk_regex_test(regexes[ins.a], d0_ptr, d0_len);
    if (ins.flags & CAWK_F_NEGATE) {
        hit = !hit;
    }
    if (!hit) {
        ip = ins.b;
    }
    DISPATCH();
}

L_OP_MATCH_DYN: {
    cawk_val_t pat_v = stack[--sp];
    cawk_val_t str_v = stack[--sp];
    size_t plen = 0;
    size_t slen = 0;
    const char *pstr = cawk_val_to_str_view(&pat_v, vm->convfmt_buf.data, &vm->tmp1, &plen);
    const char *sstr = cawk_val_to_str_view(&str_v, vm->convfmt_buf.data, &vm->tmp2, &slen);
    char re_err[128] = {0};
    const cawk_regex_t *re = cawk_regex_cache_get(vm->re_cache, pstr, plen, re_err, sizeof(re_err));
    bool hit = false;
    if (re == nullptr) {
        cawk_val_release(&pat_v);
        cawk_val_release(&str_v);
        vm->sp = sp;
        vm_error(vm, "invalid regex: %s", re_err);
        return VM_RUN_ERROR;
    }
    hit = cawk_regex_test(re, sstr, slen);
    cawk_val_release(&pat_v);
    cawk_val_release(&str_v);
    if (ins.flags & CAWK_F_NEGATE) {
        hit = !hit;
    }
    stack[sp++] = cawk_val_num(hit ? 1.0 : 0.0);
    DISPATCH();
}

L_OP_INCDEC_GLOBAL: {
    uint16_t slot = ins.a;
    if (CAWK_UNLIKELY(vm->global_is_arr[slot] != 0)) {
        vm->sp = sp;
        vm_error(vm, "can't use array in scalar context");
        return VM_RUN_ERROR;
    }
    if (CAWK_UNLIKELY(slot == CAWK_SLOT_NF)) {
        vm_ensure_fields(vm, UINT32_MAX);
    }
    cawk_val_t *dst = &globals[slot];
    double old_v = cawk_val_to_num(dst);
    double new_v = (ins.flags & CAWK_F_INC) ? (old_v + 1.0) : (old_v - 1.0);
    if (CAWK_UNLIKELY(slot == CAWK_SLOT_NF)) {
        vm_set_nf_double(vm, new_v, sp);
        if (vm->had_error) {
            vm->sp = sp;
            return VM_RUN_ERROR;
        }
    } else {
        if (CAWK_UNLIKELY(slot < CAWK_SLOT_BUILTIN_COUNT)) {
            vm_before_builtin_store(vm, slot, sp);
        }
        cawk_val_release(dst);
        *dst = cawk_val_num(new_v);
        if (CAWK_UNLIKELY(slot < CAWK_SLOT_BUILTIN_COUNT)) {
            vm_sync_builtin(vm, slot);
            if (vm->had_error) {
                vm->sp = sp;
                return VM_RUN_ERROR;
            }
        }
    }
    if (!(ins.flags & CAWK_F_POP)) {
        CHECK_STACK(1);
        stack[sp++] = cawk_val_num((ins.flags & CAWK_F_POST) ? old_v : new_v);
    }
    DISPATCH();
}

L_OP_INCDEC_LOCAL: {
    cawk_frame_t *fr = &vm->frames[vm->fp - 1];
    cawk_local_t *loc = &vm->locals[fr->local_base + ins.a];
    if (CAWK_UNLIKELY(*loc->is_arr_ref != 0)) {
        vm->sp = sp;
        vm_error(vm, "can't use array parameter in scalar context");
        return VM_RUN_ERROR;
    }
    cawk_val_t *dst = &loc->val;
    double old_v = cawk_val_to_num(dst);
    double new_v = (ins.flags & CAWK_F_INC) ? (old_v + 1.0) : (old_v - 1.0);
    cawk_val_release(dst);
    *dst = cawk_val_num(new_v);
    if (!(ins.flags & CAWK_F_POP)) {
        CHECK_STACK(1);
        stack[sp++] = cawk_val_num((ins.flags & CAWK_F_POST) ? old_v : new_v);
    }
    DISPATCH();
}

L_OP_INCDEC_FIELD: {
    cawk_val_t idx_v = stack[--sp];
    double df = cawk_val_to_num(&idx_v);
    cawk_val_release(&idx_v);
    int64_t idx = 0;
    if (CAWK_UNLIKELY(!vm_check_field_idx(vm, df, &idx))) {
        vm->sp = sp;
        return VM_RUN_ERROR;
    }
    cawk_val_t cur = vm_load_field_val(vm, (uint32_t)idx, sp);
    double old_v = cawk_val_to_num(&cur);
    double new_v = (ins.flags & CAWK_F_INC) ? (old_v + 1.0) : (old_v - 1.0);
    cawk_val_t nv = cawk_val_num(new_v);
    vm_store_field_val(vm, idx, &nv, sp);
    if (vm->had_error) {
        vm->sp = sp;
        return VM_RUN_ERROR;
    }
    if (!(ins.flags & CAWK_F_POP)) {
        CHECK_STACK(1);
        stack[sp++] = cawk_val_num((ins.flags & CAWK_F_POST) ? old_v : new_v);
    }
    DISPATCH();
}

L_OP_INCDEC_ARR: {
    cawk_val_t key_v = stack[--sp];
    size_t klen = 0;
    const char *kptr = cawk_val_to_str_view(&key_v, vm->convfmt_buf.data, &vm->tmp1, &klen);
    cawk_array_t *arr = vm_get_array(vm, ins.a, (ins.flags & CAWK_F_LOCAL) != 0, true);
    cawk_val_t *entry = cawk_array_get_or_insert(arr, kptr, klen);
    cawk_val_release(&key_v);
    double old_v = entry != nullptr ? cawk_val_to_num(entry) : 0.0;
    double new_v = (ins.flags & CAWK_F_INC) ? (old_v + 1.0) : (old_v - 1.0);
    if (entry != nullptr) {
        cawk_val_release(entry);
        *entry = cawk_val_num(new_v);
    }
    if (!(ins.flags & CAWK_F_POP)) {
        CHECK_STACK(1);
        stack[sp++] = cawk_val_num((ins.flags & CAWK_F_POST) ? old_v : new_v);
    }
    DISPATCH();
}

L_OP_COMPOUND_GLOBAL: {
    cawk_val_t rhs = stack[--sp];
    double rb = cawk_val_to_num(&rhs);
    cawk_val_release(&rhs);
    uint16_t slot = ins.a;
    if (CAWK_UNLIKELY(vm->global_is_arr[slot] != 0)) {
        vm->sp = sp;
        vm_error(vm, "can't use array in scalar context");
        return VM_RUN_ERROR;
    }
    if (CAWK_UNLIKELY(slot == CAWK_SLOT_NF)) {
        vm_ensure_fields(vm, UINT32_MAX);
    }
    cawk_val_t *dst = &globals[slot];
    double la = cawk_val_to_num(dst);
    double res = 0.0;
    if (!vm_apply_compound_op(vm, (uint8_t)(ins.flags & CAWK_CF_OP_MASK), la, rb, &res)) {
        vm->sp = sp;
        return VM_RUN_ERROR;
    }
    if (CAWK_UNLIKELY(slot == CAWK_SLOT_NF)) {
        vm_set_nf_double(vm, res, sp);
        if (vm->had_error) {
            vm->sp = sp;
            return VM_RUN_ERROR;
        }
    } else {
        if (CAWK_UNLIKELY(slot < CAWK_SLOT_BUILTIN_COUNT)) {
            vm_before_builtin_store(vm, slot, sp);
        }
        cawk_val_release(dst);
        *dst = cawk_val_num(res);
        if (CAWK_UNLIKELY(slot < CAWK_SLOT_BUILTIN_COUNT)) {
            vm_sync_builtin(vm, slot);
            if (vm->had_error) {
                vm->sp = sp;
                return VM_RUN_ERROR;
            }
        }
    }
    if (!(ins.flags & CAWK_CF_POP)) {
        CHECK_STACK(1);
        stack[sp++] = cawk_val_num(res);
    }
    DISPATCH();
}

L_OP_COMPOUND_LOCAL: {
    cawk_val_t rhs = stack[--sp];
    double rb = cawk_val_to_num(&rhs);
    cawk_val_release(&rhs);
    cawk_frame_t *fr = &vm->frames[vm->fp - 1];
    cawk_local_t *loc = &vm->locals[fr->local_base + ins.a];
    if (CAWK_UNLIKELY(*loc->is_arr_ref != 0)) {
        vm->sp = sp;
        vm_error(vm, "can't use array parameter in scalar context");
        return VM_RUN_ERROR;
    }
    cawk_val_t *dst = &loc->val;
    double la = cawk_val_to_num(dst);
    double res = 0.0;
    if (!vm_apply_compound_op(vm, (uint8_t)(ins.flags & CAWK_CF_OP_MASK), la, rb, &res)) {
        vm->sp = sp;
        return VM_RUN_ERROR;
    }
    cawk_val_release(dst);
    *dst = cawk_val_num(res);
    if (!(ins.flags & CAWK_CF_POP)) {
        CHECK_STACK(1);
        stack[sp++] = cawk_val_num(res);
    }
    DISPATCH();
}

L_OP_COMPOUND_FIELD: {
    cawk_val_t rhs = stack[--sp];
    cawk_val_t idx_v = stack[--sp];
    double rb = cawk_val_to_num(&rhs);
    double df = cawk_val_to_num(&idx_v);
    cawk_val_release(&rhs);
    cawk_val_release(&idx_v);
    int64_t idx = 0;
    if (CAWK_UNLIKELY(!vm_check_field_idx(vm, df, &idx))) {
        vm->sp = sp;
        return VM_RUN_ERROR;
    }
    cawk_val_t cur = vm_load_field_val(vm, (uint32_t)idx, sp);
    double la = cawk_val_to_num(&cur);
    double res = 0.0;
    if (!vm_apply_compound_op(vm, (uint8_t)(ins.flags & CAWK_CF_OP_MASK), la, rb, &res)) {
        vm->sp = sp;
        return VM_RUN_ERROR;
    }
    cawk_val_t nv = cawk_val_num(res);
    vm_store_field_val(vm, idx, &nv, sp);
    if (vm->had_error) {
        vm->sp = sp;
        return VM_RUN_ERROR;
    }
    if (!(ins.flags & CAWK_CF_POP)) {
        CHECK_STACK(1);
        stack[sp++] = cawk_val_num(res);
    }
    DISPATCH();
}

L_OP_COMPOUND_ARR: {
    cawk_val_t rhs = stack[--sp];
    cawk_val_t key_v = stack[--sp];
    double rb = cawk_val_to_num(&rhs);
    cawk_val_release(&rhs);
    size_t klen = 0;
    const char *kptr = cawk_val_to_str_view(&key_v, vm->convfmt_buf.data, &vm->tmp1, &klen);
    cawk_array_t *arr = vm_get_array(vm, ins.a, (ins.flags & CAWK_CF_LOCAL) != 0, true);
    cawk_val_t *entry = cawk_array_get_or_insert(arr, kptr, klen);
    cawk_val_release(&key_v);
    double la = entry != nullptr ? cawk_val_to_num(entry) : 0.0;
    double res = 0.0;
    if (!vm_apply_compound_op(vm, (uint8_t)(ins.flags & CAWK_CF_OP_MASK), la, rb, &res)) {
        vm->sp = sp;
        return VM_RUN_ERROR;
    }
    if (entry != nullptr) {
        cawk_val_release(entry);
        *entry = cawk_val_num(res);
    }
    if (!(ins.flags & CAWK_CF_POP)) {
        CHECK_STACK(1);
        stack[sp++] = cawk_val_num(res);
    }
    DISPATCH();
}

// ============================================================================
// HOT SUPER-INSTRUCTIONS (Zero Per-Row Heap Allocations / Zero Boxing)
// ============================================================================

L_OP_ADD_FIELD_TO_VAR: {
    uint32_t k = ins.b;
    vm_ensure_fields(vm, k);
    double delta = 0.0;
    if (CAWK_LIKELY(k <= vm->fields_split)) {
        const cawk_field_t *f = &vm->fields[k - 1];
        delta = (f->flags == 5u) ? f->num : cawk_fast_strtod(f->ptr, f->len, nullptr);
    }
    cawk_val_t *dst = &globals[ins.a];
    double cur = (dst->flags & CAWK_V_NUM)
                     ? dst->num
                     : (dst->flags == CAWK_V_UNINIT ? 0.0 : cawk_val_to_num(dst));
    if (CAWK_UNLIKELY((dst->flags & CAWK_V_STR) && !(dst->flags & CAWK_V_BORROWED))) {
        cawk_str_release(dst->s.str);
    }
    dst->flags = CAWK_V_NUM;
    dst->num = (ins.flags & CAWK_F_SUB) ? (cur - delta) : (cur + delta);
    DISPATCH();
}

L_OP_ARR_INC_FIELD: {
    uint32_t kf = ins.b;
    const char *kp = "";
    size_t klen = 0;
    if (kf == 0) {
        kp = vm_dollar0_str_view(vm, sp, &vm->tmp1, &klen);
    } else {
        vm_ensure_fields(vm, kf);
        if (CAWK_LIKELY(kf <= vm->fields_split)) {
            const cawk_field_t *f = &vm->fields[kf - 1];
            if (CAWK_UNLIKELY(f->flags == 5u)) {
                cawk_val_t nv = cawk_val_num(f->num);
                kp = cawk_val_to_str_view(&nv, vm->convfmt_buf.data, &vm->tmp1, &klen);
            } else {
                kp = f->ptr;
                klen = f->len;
            }
        }
    }
    vm->global_is_arr[ins.a] = 1;
    cawk_val_t *entry = cawk_array_get_or_insert(&vm->global_arrays[ins.a], kp, klen);
    if (CAWK_LIKELY(entry != nullptr)) {
        double cur = (entry->flags & CAWK_V_NUM)
                         ? entry->num
                         : (entry->flags == CAWK_V_UNINIT ? 0.0 : cawk_val_to_num(entry));
        if (CAWK_UNLIKELY((entry->flags & CAWK_V_STR) && !(entry->flags & CAWK_V_BORROWED))) {
            cawk_str_release(entry->s.str);
        }
        entry->flags = CAWK_V_NUM;
        entry->num = (ins.flags & CAWK_F_INC) ? (cur + 1.0) : (cur - 1.0);
    }
    DISPATCH();
}

L_OP_ARR_ADD_FIELD: {
    uint32_t kf = ins.b >> 16;
    uint32_t vf = ins.b & 0xFFFFu;
    uint32_t maxf = kf > vf ? kf : vf;
    vm_ensure_fields(vm, maxf);
    const char *kp = "";
    size_t klen = 0;
    if (kf == 0) {
        kp = vm_dollar0_str_view(vm, sp, &vm->tmp1, &klen);
    } else if (CAWK_LIKELY(kf <= vm->fields_split)) {
        const cawk_field_t *f = &vm->fields[kf - 1];
        if (CAWK_UNLIKELY(f->flags == 5u)) {
            cawk_val_t nv = cawk_val_num(f->num);
            kp = cawk_val_to_str_view(&nv, vm->convfmt_buf.data, &vm->tmp1, &klen);
        } else {
            kp = f->ptr;
            klen = f->len;
        }
    }
    double delta = 0.0;
    if (CAWK_LIKELY(vf <= vm->fields_split)) {
        const cawk_field_t *vfld = &vm->fields[vf - 1];
        delta = (vfld->flags == 5u) ? vfld->num : cawk_fast_strtod(vfld->ptr, vfld->len, nullptr);
    }
    vm->global_is_arr[ins.a] = 1;
    cawk_val_t *entry = cawk_array_get_or_insert(&vm->global_arrays[ins.a], kp, klen);
    if (CAWK_LIKELY(entry != nullptr)) {
        double cur = (entry->flags & CAWK_V_NUM)
                         ? entry->num
                         : (entry->flags == CAWK_V_UNINIT ? 0.0 : cawk_val_to_num(entry));
        if (CAWK_UNLIKELY((entry->flags & CAWK_V_STR) && !(entry->flags & CAWK_V_BORROWED))) {
            cawk_str_release(entry->s.str);
        }
        entry->flags = CAWK_V_NUM;
        entry->num = (ins.flags & CAWK_F_SUB) ? (cur - delta) : (cur + delta);
    }
    DISPATCH();
}

// ============================================================================
// Control Flow, Range Patterns, for-in, Functions
// ============================================================================

L_OP_JMP:
    if (CAWK_UNLIKELY(vm->steps_left > 0 && --vm->steps_left == 0)) {
        vm->sp = sp;
        vm_error(vm, "execution step limit exceeded");
        return VM_RUN_ERROR;
    }
    ip = ins.b;
    DISPATCH();

L_OP_JMP_IF_FALSE: {
    cawk_val_t v = stack[--sp];
    bool t = cawk_val_truthy(&v);
    cawk_val_release(&v);
    if (!t) {
        if (CAWK_UNLIKELY(vm->steps_left > 0 && --vm->steps_left == 0)) {
            vm->sp = sp;
            vm_error(vm, "execution step limit exceeded");
            return VM_RUN_ERROR;
        }
        ip = ins.b;
    }
    DISPATCH();
}

L_OP_JMP_IF_TRUE: {
    cawk_val_t v = stack[--sp];
    bool t = cawk_val_truthy(&v);
    cawk_val_release(&v);
    if (t) {
        if (CAWK_UNLIKELY(vm->steps_left > 0 && --vm->steps_left == 0)) {
            vm->sp = sp;
            vm_error(vm, "execution step limit exceeded");
            return VM_RUN_ERROR;
        }
        ip = ins.b;
    }
    DISPATCH();
}

L_OP_AND_SHORT: {
    cawk_val_t v = stack[--sp];
    bool t = cawk_val_truthy(&v);
    cawk_val_release(&v);
    if (!t) {
        stack[sp++] = cawk_val_num(0.0);
        ip = ins.b;
    }
    DISPATCH();
}

L_OP_OR_SHORT: {
    cawk_val_t v = stack[--sp];
    bool t = cawk_val_truthy(&v);
    cawk_val_release(&v);
    if (t) {
        stack[sp++] = cawk_val_num(1.0);
        ip = ins.b;
    }
    DISPATCH();
}

L_OP_RANGE_CHECK:
    if (vm->range_active[ins.a]) {
        ip = ins.b;
    }
    DISPATCH();

L_OP_RANGE_SET:
    vm->range_active[ins.a] = ins.flags;
    DISPATCH();

L_OP_RANGE_END_CHECK: {
    cawk_val_t v = stack[--sp];
    bool t = cawk_val_truthy(&v);
    cawk_val_release(&v);
    if (t) {
        vm->range_active[ins.a] = 0;
    }
    DISPATCH();
}

L_OP_FOR_IN_INIT: {
    cawk_array_t *arr = vm_get_array(vm, ins.a, (ins.flags & CAWK_F_LOCAL) != 0, true);
    if (arr->len == 0) {
        ip = ins.b;
        DISPATCH();
    }
    if (vm->iter_sp == vm->iter_cap) {
        uint32_t ncap = vm->iter_cap == 0 ? 16 : vm->iter_cap * 2;
        cawk_iter_t *ni = (cawk_iter_t *)realloc(vm->iters, (size_t)ncap * sizeof(cawk_iter_t));
        if (ni == nullptr) {
            vm->sp = sp;
            vm_error(vm, "out of memory");
            return VM_RUN_ERROR;
        }
        vm->iters = ni;
        vm->iter_cap = ncap;
    }
    cawk_str_t **keys = (cawk_str_t **)malloc((size_t)arr->len * sizeof(cawk_str_t *));
    if (keys == nullptr) {
        vm->sp = sp;
        vm_error(vm, "out of memory");
        return VM_RUN_ERROR;
    }
    uint32_t k = 0;
    for (uint32_t i = 0; i < arr->cap; ++i) {
        if (arr->slots[i].key != nullptr) {
            keys[k++] = cawk_str_retain(arr->slots[i].key);
        }
    }
    vm->iters[vm->iter_sp++] = (cawk_iter_t){.arr = arr, .keys = keys, .count = k, .idx = 0};
    DISPATCH();
}

L_OP_FOR_IN_NEXT: {
    if (CAWK_UNLIKELY(vm->steps_left > 0 && --vm->steps_left == 0)) {
        vm->sp = sp;
        vm_error(vm, "execution step limit exceeded");
        return VM_RUN_ERROR;
    }
    cawk_iter_t *it = &vm->iters[vm->iter_sp - 1];
    cawk_str_t *ks = nullptr;
    if (it->arr->len > 0) {
        while (it->idx < it->count) {
            cawk_str_t *cand = it->keys[it->idx++];
            if (cawk_array_has(it->arr, cand->data, cand->len)) {
                ks = cawk_str_retain(cand);
                break;
            }
        }
    }
    if (ks == nullptr) {
        vm_iter_pop_one(vm);
        ip = ins.b;
        DISPATCH();
    }
    cawk_val_t kv = cawk_val_str_owned(ks);
    if (ins.flags & CAWK_F_LOCAL) {
        cawk_frame_t *fr = &vm->frames[vm->fp - 1];
        cawk_local_t *loc = &vm->locals[fr->local_base + ins.a];
        if (CAWK_UNLIKELY(*loc->is_arr_ref != 0)) {
            cawk_val_release(&kv);
            vm->sp = sp;
            vm_error(vm, "can't assign to foo; it's an array name");
            return VM_RUN_ERROR;
        }
        cawk_val_t *dst = &loc->val;
        cawk_val_release(dst);
        *dst = kv;
    } else {
        uint16_t slot = ins.a;
        if (CAWK_UNLIKELY(slot == CAWK_SLOT_NF)) {
            double new_nf = cawk_val_to_num(&kv);
            cawk_val_release(&kv);
            vm_set_nf_double(vm, new_nf, sp);
            if (vm->had_error) {
                vm->sp = sp;
                return VM_RUN_ERROR;
            }
        } else {
            if (CAWK_UNLIKELY(slot < CAWK_SLOT_BUILTIN_COUNT)) {
                vm_before_builtin_store(vm, slot, sp);
            }
            cawk_val_release(&globals[slot]);
            globals[slot] = kv;
            if (CAWK_UNLIKELY(slot < CAWK_SLOT_BUILTIN_COUNT)) {
                vm_sync_builtin(vm, slot);
                if (vm->had_error) {
                    vm->sp = sp;
                    return VM_RUN_ERROR;
                }
            }
        }
    }
    DISPATCH();
}

L_OP_FOR_IN_POP:
    vm_iter_pop_one(vm);
    DISPATCH();

L_OP_NEXT:
    vm->sp = sp;
    vm_clear_stack(vm);
    vm_unwind_call_frames(vm);
    if (vm->section != VM_SEC_MAIN) {
        vm_error(vm, "'next' is illegal in BEGIN or END");
        return VM_RUN_ERROR;
    }
    return VM_RUN_NEXT;

L_OP_NEXTFILE:
    vm->sp = sp;
    vm_clear_stack(vm);
    vm_unwind_call_frames(vm);
    if (vm->section != VM_SEC_MAIN) {
        vm_error(vm, "'nextfile' is illegal in BEGIN or END");
        return VM_RUN_ERROR;
    }
    return VM_RUN_NEXTFILE;

L_OP_EXIT: {
    if (ins.flags & CAWK_F_HAS_VAL) {
        cawk_val_t v = stack[--sp];
        vm->exit_code = (int)vm_double_to_i64(cawk_val_to_num(&v));
        cawk_val_release(&v);
    }
    vm->sp = sp;
    vm_clear_stack(vm);
    vm_unwind_call_frames(vm);
    vm->exiting = true;
    return VM_RUN_EXIT;
}

L_OP_CALL_USER: {
    if (CAWK_UNLIKELY(vm->steps_left > 0 && --vm->steps_left == 0)) {
        vm->sp = sp;
        vm_error(vm, "execution step limit exceeded");
        return VM_RUN_ERROR;
    }
    uint16_t fn_id = ins.a;
    const cawk_func_bc_t *fn = &prog->funcs[fn_id];
    const cawk_call_site_t *cs = &prog->call_sites[ins.b];
    const cawk_arg_desc_t *descs = &prog->arg_descs[cs->desc_offset];
    uint16_t argc = cs->arg_count;
    uint16_t pcnt = fn->param_count;

    if (CAWK_UNLIKELY(vm->fp >= CAWK_MAX_CALL_DEPTH || vm->local_sp + pcnt > CAWK_MAX_LOCALS)) {
        vm->sp = sp;
        vm_error(vm, "function recursion depth exceeded (%u)", CAWK_MAX_CALL_DEPTH);
        return VM_RUN_ERROR;
    }

    uint32_t new_base = vm->local_sp;
    uint32_t arg_base = sp - argc;
    uint32_t caller_base = vm->fp > 0 ? vm->frames[vm->fp - 1].local_base : 0;

    for (uint16_t i = 0; i < pcnt; ++i) {
        cawk_local_t *loc = &vm->locals[new_base + i];
        cawk_array_init(&loc->local_arr);
        loc->local_is_arr = 0;
        if (i < argc) {
            loc->val = vm_move_to_owned(stack[arg_base + i]);
            if (descs[i].kind == CAWK_ARG_GLOBAL) {
                uint16_t gslot = descs[i].slot;
                if (gslot == CAWK_SLOT_ENVIRON && !vm->environ_loaded) {
                    vm_load_environ(vm);
                }
                loc->arr_ref = &vm->global_arrays[gslot];
                loc->is_arr_ref = &vm->global_is_arr[gslot];
            } else if (descs[i].kind == CAWK_ARG_LOCAL) {
                cawk_local_t *caller_loc = &vm->locals[caller_base + descs[i].slot];
                loc->arr_ref = caller_loc->arr_ref;
                loc->is_arr_ref = caller_loc->is_arr_ref;
            } else {
                loc->arr_ref = &loc->local_arr;
                loc->is_arr_ref = &loc->local_is_arr;
            }
        } else {
            loc->val = cawk_val_uninit();
            loc->arr_ref = &loc->local_arr;
            loc->is_arr_ref = &loc->local_is_arr;
        }
    }
    // Discard any excess arguments beyond param_count
    for (uint16_t i = pcnt; i < argc; ++i) {
        cawk_val_release(&stack[arg_base + i]);
    }
    sp = arg_base;

    vm->frames[vm->fp++] = (cawk_frame_t){
        .ret_ip = ip,
        .local_base = new_base,
        .param_count = pcnt,
        .iter_base = vm->iter_sp,
    };
    vm->local_sp = new_base + pcnt;
    ip = fn->entry_ip;
    DISPATCH();
}

L_OP_RETURN: {
    cawk_val_t ret_v = (ins.flags & CAWK_F_HAS_VAL) ? stack[--sp] : cawk_val_uninit();
    cawk_frame_t *fr = &vm->frames[--vm->fp];
    vm_unwind_iters_to(vm, fr->iter_base);
    for (uint16_t i = 0; i < fr->param_count; ++i) {
        cawk_local_t *loc = &vm->locals[fr->local_base + i];
        cawk_val_release(&loc->val);
        cawk_array_destroy(&loc->local_arr);
    }
    vm->local_sp = fr->local_base;
    CHECK_STACK(1);
    stack[sp++] = ret_v;
    ip = fr->ret_ip;
    DISPATCH();
}

// ============================================================================
// I/O & Built-ins
// ============================================================================

L_OP_PRINT_DOLLAR0:
    vm_ensure_dollar0(vm, sp);
    if (CAWK_UNLIKELY(vm->rec_num_flags == 5u)) {
        cawk_val_t nv = cawk_val_num(vm->rec_num);
        const char *ofmt = vm->ofmt_buf.data != nullptr ? vm->ofmt_buf.data : "%.6g";
        size_t slen = 0;
        const char *sv = cawk_val_to_str_view(&nv, ofmt, &vm->tmp2, &slen);
        vm_out_write(vm, sv, slen);
    } else if (CAWK_LIKELY(vm->rec_num_flags != 9u)) {
        vm_out_write(vm, vm->rec_ptr, vm->rec_len);
    }
    vm_out_write(vm, vm->ors_buf.data, vm->ors_buf.len);
    DISPATCH();

L_OP_PRINT: {
    cawk_redir_t redir = (cawk_redir_t)ins.flags;
    FILE *out_fp = nullptr;
    if (redir != CAWK_REDIR_NONE) {
        cawk_val_t rv = stack[--sp];
        size_t rlen = 0;
        const char *rstr = cawk_val_to_str_view(&rv, vm->convfmt_buf.data, &vm->tmp1, &rlen);
        out_fp = vm_get_out_redir(vm, rstr, rlen, redir);
        cawk_val_release(&rv);
        if (vm->had_error) {
            for (uint16_t i = 0; i < ins.a; ++i) {
                cawk_val_release(&stack[--sp]);
            }
            vm->sp = sp;
            return VM_RUN_ERROR;
        }
    }

    uint16_t argc = ins.a;
    if (argc == 0) {
        vm_ensure_dollar0(vm, sp);
        if (CAWK_UNLIKELY(vm->rec_num_flags == 5u)) {
            cawk_val_t nv = cawk_val_num(vm->rec_num);
            const char *ofmt = vm->ofmt_buf.data != nullptr ? vm->ofmt_buf.data : "%.6g";
            size_t slen = 0;
            const char *sv = cawk_val_to_str_view(&nv, ofmt, &vm->tmp2, &slen);
            vm_stream_write(vm, out_fp, sv, slen);
        } else if (CAWK_LIKELY(vm->rec_num_flags != 9u)) {
            vm_stream_write(vm, out_fp, vm->rec_ptr, vm->rec_len);
        }
    } else {
        uint32_t base = sp - argc;
        const char *ofs = vm->ofs_buf.data != nullptr ? vm->ofs_buf.data : " ";
        size_t ofs_len = vm->ofs_buf.len;
        const char *ofmt = vm->ofmt_buf.data != nullptr ? vm->ofmt_buf.data : "%.6g";
        for (uint16_t i = 0; i < argc; ++i) {
            if (i > 0) {
                vm_stream_write(vm, out_fp, ofs, ofs_len);
            }
            size_t slen = 0;
            const char *sv = cawk_val_to_str_view(&stack[base + i], ofmt, &vm->tmp2, &slen);
            vm_stream_write(vm, out_fp, sv, slen);
            cawk_val_release(&stack[base + i]);
        }
        sp = base;
    }
    vm_stream_write(vm, out_fp, vm->ors_buf.data, vm->ors_buf.len);
    DISPATCH();
}

L_OP_PRINTF: {
    cawk_redir_t redir = (cawk_redir_t)ins.flags;
    FILE *out_fp = nullptr;
    if (redir != CAWK_REDIR_NONE) {
        cawk_val_t rv = stack[--sp];
        size_t rlen = 0;
        const char *rstr = cawk_val_to_str_view(&rv, vm->convfmt_buf.data, &vm->tmp1, &rlen);
        out_fp = vm_get_out_redir(vm, rstr, rlen, redir);
        cawk_val_release(&rv);
        if (vm->had_error) {
            for (uint16_t i = 0; i < ins.a; ++i) {
                cawk_val_release(&stack[--sp]);
            }
            vm->sp = sp;
            return VM_RUN_ERROR;
        }
    }

    uint16_t argc = ins.a;
    uint32_t base = sp - argc;
    size_t flen = 0;
    const char *fstr = cawk_val_to_str_view(&stack[base], vm->convfmt_buf.data, &vm->tmp1, &flen);
    vm_format_printf(vm, fstr, flen, &stack[base + 1], (uint32_t)(argc - 1), &vm->fmt_buf);
    for (uint16_t i = 0; i < argc; ++i) {
        cawk_val_release(&stack[base + i]);
    }
    sp = base;
    if (CAWK_UNLIKELY(vm->had_error)) {
        vm->sp = sp;
        return VM_RUN_ERROR;
    }
    vm_stream_write(vm, out_fp, vm->fmt_buf.data != nullptr ? vm->fmt_buf.data : "",
                    vm->fmt_buf.len);
    DISPATCH();
}

L_OP_GETLINE: {
    uint8_t tgt_kind = ins.flags & CAWK_TGT_MASK;
    cawk_redir_t redir = (cawk_redir_t)((ins.flags >> 3) & 0x07);

    // Pop source if INFILE/INPIPE
    cawk_input_t *in_stream = nullptr;
    bool open_failed = false;
    if (redir == CAWK_REDIR_INFILE || redir == CAWK_REDIR_INPIPE) {
        cawk_val_t src_v = stack[--sp];
        size_t slen = 0;
        const char *sstr = cawk_val_to_str_view(&src_v, vm->convfmt_buf.data, &vm->tmp1, &slen);
        in_stream = vm_get_in_redir(vm, sstr, slen, redir);
        cawk_val_release(&src_v);
        if (vm->had_error) {
            if (tgt_kind == CAWK_TGT_FIELD || tgt_kind == CAWK_TGT_ARR_GLOBAL ||
                tgt_kind == CAWK_TGT_ARR_LOCAL) {
                cawk_val_release(&stack[--sp]);
            }
            vm->sp = sp;
            return VM_RUN_ERROR;
        }
        if (in_stream == nullptr) {
            open_failed = true;
        }
    }

    // Pop key/field index if needed BEFORE modifying $0
    int64_t fld_idx = 0;
    cawk_val_t arr_key = cawk_val_uninit();
    if (tgt_kind == CAWK_TGT_FIELD) {
        cawk_val_t iv = stack[--sp];
        double df = cawk_val_to_num(&iv);
        cawk_val_release(&iv);
        if (CAWK_UNLIKELY(!vm_check_field_idx(vm, df, &fld_idx))) {
            vm->sp = sp;
            return VM_RUN_ERROR;
        }
    } else if (tgt_kind == CAWK_TGT_ARR_GLOBAL || tgt_kind == CAWK_TGT_ARR_LOCAL) {
        arr_key = vm_move_to_owned(stack[--sp]);
    }

    int rc = -1;
    const char *rptr = nullptr;
    size_t rlen = 0;

    if (!open_failed) {
        if (redir == CAWK_REDIR_NONE) {
            vm_materialize_stack(vm, sp);
            if (tgt_kind != CAWK_TGT_DOLLAR0) {
                vm_save_record_before_close(vm);
            }
            rc = vm_read_next_main_record(vm, &rptr, &rlen);
        } else if (in_stream != nullptr) {
            rc = cawk_input_next_record(in_stream, vm, &rptr, &rlen);
        }
    }

    if (rc == 1) {
        if (tgt_kind == CAWK_TGT_DOLLAR0) {
            vm_materialize_stack(vm, sp);
            cawk_str_t *owned = cawk_str_new(rptr, rlen);
            if (owned != nullptr) {
                vm_set_record_owned(vm, owned);
            }
        } else {
            cawk_str_t *owned = cawk_str_new(rptr, rlen);
            cawk_val_t rv = cawk_val_str_owned(owned != nullptr ? owned : cawk_str_empty());
            double d = 0.0;
            if (cawk_may_be_numeric(rptr, rlen) && cawk_str_is_numeric(rptr, rlen, &d)) {
                rv.flags |= (CAWK_V_STRNUM | CAWK_V_NUM);
                rv.num = d;
            }
            if (tgt_kind == CAWK_TGT_GLOBAL) {
                uint16_t slot = ins.a;
                if (slot == CAWK_SLOT_NF) {
                    double new_nf = cawk_val_to_num(&rv);
                    cawk_val_release(&rv);
                    vm_set_nf_double(vm, new_nf, sp);
                } else {
                    if (slot < CAWK_SLOT_BUILTIN_COUNT) {
                        vm_before_builtin_store(vm, slot, sp);
                    }
                    cawk_val_release(&globals[slot]);
                    globals[slot] = rv;
                    if (slot < CAWK_SLOT_BUILTIN_COUNT) {
                        vm_sync_builtin(vm, slot);
                    }
                }
            } else if (tgt_kind == CAWK_TGT_LOCAL) {
                cawk_frame_t *fr = &vm->frames[vm->fp - 1];
                cawk_val_t *dst = &vm->locals[fr->local_base + ins.a].val;
                cawk_val_release(dst);
                *dst = rv;
            } else if (tgt_kind == CAWK_TGT_FIELD) {
                vm_store_field_val(vm, fld_idx, &rv, sp);
                cawk_val_release(&rv);
            } else {
                size_t klen = 0;
                const char *kptr =
                    cawk_val_to_str_view(&arr_key, vm->convfmt_buf.data, &vm->tmp2, &klen);
                cawk_array_t *arr =
                    vm_get_array(vm, ins.a, tgt_kind == CAWK_TGT_ARR_LOCAL, true);
                cawk_val_t *entry = cawk_array_get_or_insert(arr, kptr, klen);
                if (entry != nullptr) {
                    cawk_val_release(entry);
                    *entry = rv;
                } else {
                    cawk_val_release(&rv);
                }
            }
            if (vm->had_error) {
                cawk_val_release(&arr_key);
                vm->sp = sp;
                return VM_RUN_ERROR;
            }
        }
    }

    cawk_val_release(&arr_key);
    CHECK_STACK(1);
    stack[sp++] = cawk_val_num((double)rc);
    DISPATCH();
}

L_OP_LENGTH: {
    CHECK_STACK(1);
    if (ins.flags == CAWK_LEN_DOLLAR0) {
        size_t d0_len = 0;
        (void)vm_dollar0_str_view(vm, sp, &vm->tmp1, &d0_len);
        stack[sp++] = cawk_val_num((double)d0_len);
    } else if (ins.flags == CAWK_LEN_EXPR) {
        cawk_val_t v = stack[--sp];
        size_t slen = 0;
        (void)cawk_val_to_str_view(&v, vm->convfmt_buf.data, &vm->tmp1, &slen);
        cawk_val_release(&v);
        stack[sp++] = cawk_val_num((double)slen);
    } else if (ins.flags == CAWK_LEN_GLOBAL) {
        uint16_t slot = ins.a;
        if (slot == CAWK_SLOT_ENVIRON && !vm->environ_loaded) {
            vm_load_environ(vm);
        }
        if (vm->global_is_arr[slot]) {
            stack[sp++] = cawk_val_num((double)vm->global_arrays[slot].len);
        } else {
            if (slot == CAWK_SLOT_NF) {
                vm_ensure_fields(vm, UINT32_MAX);
            }
            size_t slen = 0;
            (void)cawk_val_to_str_view(&globals[slot], vm->convfmt_buf.data, &vm->tmp1, &slen);
            stack[sp++] = cawk_val_num((double)slen);
        }
    } else {
        cawk_frame_t *fr = &vm->frames[vm->fp - 1];
        cawk_local_t *loc = &vm->locals[fr->local_base + ins.a];
        if (*loc->is_arr_ref) {
            stack[sp++] = cawk_val_num((double)loc->arr_ref->len);
        } else {
            size_t slen = 0;
            (void)cawk_val_to_str_view(&loc->val, vm->convfmt_buf.data, &vm->tmp1, &slen);
            stack[sp++] = cawk_val_num((double)slen);
        }
    }
    DISPATCH();
}

L_OP_SPLIT: {
    bool is_local = (ins.flags & CAWK_SPL_LOCAL) != 0;
    bool has_sep = (ins.flags & CAWK_SPL_HAS_SEP) != 0;
    bool const_re = (ins.flags & CAWK_SPL_CONST_RE) != 0;

    cawk_val_t sep_v = cawk_val_uninit();
    const char *sep_str = nullptr;
    size_t sep_len = 0;
    if (has_sep && !const_re) {
        sep_v = stack[--sp];
        sep_str = cawk_val_to_str_view(&sep_v, vm->convfmt_buf.data, &vm->tmp2, &sep_len);
    }

    cawk_val_t str_v = stack[--sp];
    size_t slen = 0;
    const char *sstr = cawk_val_to_str_view(&str_v, vm->convfmt_buf.data, &vm->tmp1, &slen);

    cawk_array_t *arr = vm_get_array(vm, ins.a, is_local, true);
    uint32_t cnt = vm_do_split(vm, sstr, slen, arr, const_re, const_re ? regexes[ins.b] : nullptr,
                               has_sep && !const_re, sep_str, sep_len);

    cawk_val_release(&str_v);
    cawk_val_release(&sep_v);
    if (vm->had_error) {
        vm->sp = sp;
        return VM_RUN_ERROR;
    }
    stack[sp++] = cawk_val_num((double)cnt);
    DISPATCH();
}

L_OP_SUB_GSUB: {
    uint8_t tgt_kind = ins.flags & CAWK_TGT_MASK;
    bool const_re = (ins.flags & CAWK_SUB_CONST_RE) != 0;
    bool is_global_sub = (ins.flags & CAWK_SUB_GLOBAL) != 0;

    // Pop target key/idx if present
    int64_t fld_idx = 0;
    cawk_val_t arr_key = cawk_val_uninit();
    if (tgt_kind == CAWK_TGT_FIELD) {
        cawk_val_t iv = stack[--sp];
        double df = cawk_val_to_num(&iv);
        cawk_val_release(&iv);
        if (CAWK_UNLIKELY(!vm_check_field_idx(vm, df, &fld_idx))) {
            vm->sp = sp;
            return VM_RUN_ERROR;
        }
    } else if (tgt_kind == CAWK_TGT_ARR_GLOBAL || tgt_kind == CAWK_TGT_ARR_LOCAL) {
        arr_key = vm_move_to_owned(stack[--sp]);
    }

    // Pop repl and optional dynamic regex. Materialize repl_v before obtaining the target
    // string view because vm_dollar0_str_view / vm_load_field_val(0) may rebuild $0 and free
    // per-field owned strings that repl_v could be borrowing from.
    cawk_val_t repl_v = vm_move_to_owned(stack[--sp]);
    cawk_val_t pat_v = cawk_val_uninit();
    const cawk_regex_t *re = nullptr;
    if (const_re) {
        re = regexes[ins.b];
    } else {
        pat_v = stack[--sp];
        size_t plen = 0;
        const char *pstr = cawk_val_to_str_view(&pat_v, vm->convfmt_buf.data, &vm->tmp1, &plen);
        char re_err[128] = {0};
        re = cawk_regex_cache_get(vm->re_cache, pstr, plen, re_err, sizeof(re_err));
        if (re == nullptr) {
            cawk_val_release(&pat_v);
            cawk_val_release(&repl_v);
            cawk_val_release(&arr_key);
            vm->sp = sp;
            vm_error(vm, "invalid regex in %s(): %s", is_global_sub ? "gsub" : "sub", re_err);
            return VM_RUN_ERROR;
        }
    }

    size_t rlen = 0;
    const char *rstr = cawk_val_to_str_view(&repl_v, vm->convfmt_buf.data, &vm->tmp2, &rlen);

    // Obtain target string view
    const char *src_ptr = "";
    size_t src_len = 0;
    cawk_val_t *arr_entry = nullptr;
    if (tgt_kind == CAWK_TGT_DOLLAR0) {
        src_ptr = vm_dollar0_str_view(vm, sp, &vm->tmp3, &src_len);
    } else if (tgt_kind == CAWK_TGT_GLOBAL) {
        if (ins.a == CAWK_SLOT_NF) {
            vm_ensure_fields(vm, UINT32_MAX);
        }
        src_ptr = cawk_val_to_str_view(&globals[ins.a], vm->convfmt_buf.data, &vm->tmp3, &src_len);
    } else if (tgt_kind == CAWK_TGT_LOCAL) {
        cawk_frame_t *fr = &vm->frames[vm->fp - 1];
        src_ptr = cawk_val_to_str_view(&vm->locals[fr->local_base + ins.a].val,
                                       vm->convfmt_buf.data, &vm->tmp3, &src_len);
    } else if (tgt_kind == CAWK_TGT_FIELD) {
        if (fld_idx < 0) {
            cawk_val_release(&pat_v);
            cawk_val_release(&repl_v);
            vm->sp = sp;
            vm_error(vm, "negative field index %lld", (long long)fld_idx);
            return VM_RUN_ERROR;
        }
        cawk_val_t fv = vm_load_field_val(vm, (uint32_t)fld_idx, sp);
        src_ptr = cawk_val_to_str_view(&fv, vm->convfmt_buf.data, &vm->tmp3, &src_len);
    } else {
        size_t klen = 0;
        const char *kptr = cawk_val_to_str_view(&arr_key, vm->convfmt_buf.data, &vm->tmp3, &klen);
        cawk_array_t *arr = vm_get_array(vm, ins.a, tgt_kind == CAWK_TGT_ARR_LOCAL, true);
        arr_entry = cawk_array_get_or_insert(arr, kptr, klen);
        if (arr_entry != nullptr) {
            src_ptr = cawk_val_to_str_view(arr_entry, vm->convfmt_buf.data, &vm->tmp3, &src_len);
        }
    }

    bool sub_limit_hit = false;
    uint64_t nsub = cawk_regex_sub_checked(re, src_ptr, src_len, rstr, rlen, is_global_sub,
                                           vm->cfg->posix_mode, &vm->fmt_buf, CAWK_MAX_STRING_BYTES,
                                           &sub_limit_hit);
    if (CAWK_UNLIKELY(sub_limit_hit)) {
        cawk_val_release(&pat_v);
        cawk_val_release(&repl_v);
        cawk_val_release(&arr_key);
        vm->sp = sp;
        vm_error(vm, "string length limit exceeded in %s()", is_global_sub ? "gsub" : "sub");
        return VM_RUN_ERROR;
    }

    if (nsub > 0) {
        cawk_str_t *res =
            cawk_str_new(vm->fmt_buf.data != nullptr ? vm->fmt_buf.data : "", vm->fmt_buf.len);
        if (res != nullptr) {
            if (tgt_kind == CAWK_TGT_DOLLAR0) {
                vm_materialize_stack(vm, sp);
                vm_set_record_owned(vm, res);
                // Matching sub/gsub produces a plain string (not a strnum or pure number)
                vm->rec_num_flags = 1u;
            } else if (tgt_kind == CAWK_TGT_GLOBAL) {
                cawk_val_t nv = cawk_val_str_owned(res);
                if (ins.a == CAWK_SLOT_NF) {
                    double new_nf = cawk_val_to_num(&nv);
                    cawk_val_release(&nv);
                    vm_set_nf_double(vm, new_nf, sp);
                } else {
                    if (ins.a < CAWK_SLOT_BUILTIN_COUNT) {
                        vm_before_builtin_store(vm, ins.a, sp);
                    }
                    cawk_val_release(&globals[ins.a]);
                    globals[ins.a] = nv;
                    if (ins.a < CAWK_SLOT_BUILTIN_COUNT) {
                        vm_sync_builtin(vm, ins.a);
                    }
                }
            } else if (tgt_kind == CAWK_TGT_LOCAL) {
                cawk_frame_t *fr = &vm->frames[vm->fp - 1];
                cawk_val_t *dst = &vm->locals[fr->local_base + ins.a].val;
                cawk_val_release(dst);
                *dst = cawk_val_str_owned(res);
            } else if (tgt_kind == CAWK_TGT_FIELD) {
                cawk_val_t nv = cawk_val_str_owned(res);
                vm_store_field_val(vm, fld_idx, &nv, sp);
                cawk_val_release(&nv);
            } else if (arr_entry != nullptr) {
                cawk_val_release(arr_entry);
                *arr_entry = cawk_val_str_owned(res);
            } else {
                cawk_str_release(res);
            }
        }
    }

    cawk_val_release(&pat_v);
    cawk_val_release(&repl_v);
    cawk_val_release(&arr_key);
    if (vm->had_error) {
        vm->sp = sp;
        return VM_RUN_ERROR;
    }
    CHECK_STACK(1);
    stack[sp++] = cawk_val_num((double)nsub);
    DISPATCH();
}

L_OP_BUILTIN: {
    cawk_builtin_id_t bi = (cawk_builtin_id_t)ins.a;
    uint32_t argc = ins.b;
    const char *convfmt = vm->convfmt_buf.data != nullptr ? vm->convfmt_buf.data : "%.6g";

    switch (bi) {
    case CAWK_BI_SUBSTR: {
        int64_t req_len = INT64_MAX;
        if (argc == 3) {
            cawk_val_t lv = stack[--sp];
            req_len = vm_double_to_i64(cawk_val_to_num(&lv));
            cawk_val_release(&lv);
        }
        cawk_val_t sv = stack[--sp];
        int64_t start = vm_double_to_i64(cawk_val_to_num(&sv));
        cawk_val_release(&sv);
        cawk_val_t str_v = stack[--sp];
        size_t slen = 0;
        const char *s = cawk_val_to_str_view(&str_v, convfmt, &vm->tmp1, &slen);
        if (start < 1) {
            start = 1;
        }
        size_t off = (size_t)(start - 1);
        cawk_str_t *out = nullptr;
        if (off >= slen || req_len <= 0) {
            out = cawk_str_empty();
        } else {
            size_t avail = slen - off;
            size_t take = ((uint64_t)req_len < (uint64_t)avail) ? (size_t)req_len : avail;
            out = cawk_str_new(s + off, take);
        }
        cawk_val_release(&str_v);
        stack[sp++] = cawk_val_str_owned(out != nullptr ? out : cawk_str_empty());
        break;
    }

    case CAWK_BI_INDEX: {
        cawk_val_t nv = stack[--sp];
        cawk_val_t hv = stack[--sp];
        size_t hlen = 0;
        size_t nlen = 0;
        const char *h = cawk_val_to_str_view(&hv, convfmt, &vm->tmp1, &hlen);
        const char *n = cawk_val_to_str_view(&nv, convfmt, &vm->tmp2, &nlen);
        double pos = 0.0;
        if (nlen == 0) {
            pos = 1.0;
        } else {
            const char *hit = cawk_simd_find_exact(h, hlen, n, nlen);
            if (hit != nullptr) {
                pos = (double)((hit - h) + 1);
            }
        }
        cawk_val_release(&hv);
        cawk_val_release(&nv);
        stack[sp++] = cawk_val_num(pos);
        break;
    }

    case CAWK_BI_MATCH_CONST:
    case CAWK_BI_MATCH_DYN: {
        cawk_val_t pat_v = cawk_val_uninit();
        const cawk_regex_t *re = nullptr;
        if (bi == CAWK_BI_MATCH_CONST) {
            re = regexes[ins.b];
        } else {
            pat_v = stack[--sp];
            size_t plen = 0;
            const char *pstr = cawk_val_to_str_view(&pat_v, convfmt, &vm->tmp1, &plen);
            char re_err[128] = {0};
            re = cawk_regex_cache_get(vm->re_cache, pstr, plen, re_err, sizeof(re_err));
            if (re == nullptr) {
                cawk_val_release(&pat_v);
                cawk_val_release(&stack[--sp]);
                vm->sp = sp;
                vm_error(vm, "invalid regex in match(): %s", re_err);
                return VM_RUN_ERROR;
            }
        }
        cawk_val_t str_v = stack[--sp];
        size_t slen = 0;
        const char *sstr = cawk_val_to_str_view(&str_v, convfmt, &vm->tmp2, &slen);
        size_t ms = 0;
        size_t me = 0;
        double rstart = 0.0;
        double rlength = -1.0;
        if (cawk_regex_find(re, sstr, slen, 0, &ms, &me)) {
            rstart = (double)(ms + 1);
            rlength = (double)(me - ms);
        }
        cawk_val_release(&pat_v);
        cawk_val_release(&str_v);
        cawk_val_release(&globals[CAWK_SLOT_RSTART]);
        globals[CAWK_SLOT_RSTART] = cawk_val_num(rstart);
        cawk_val_release(&globals[CAWK_SLOT_RLENGTH]);
        globals[CAWK_SLOT_RLENGTH] = cawk_val_num(rlength);
        stack[sp++] = cawk_val_num(rstart);
        break;
    }

    case CAWK_BI_SPRINTF: {
        uint32_t base = sp - argc;
        size_t flen = 0;
        const char *fstr = cawk_val_to_str_view(&stack[base], convfmt, &vm->tmp1, &flen);
        vm_format_printf(vm, fstr, flen, &stack[base + 1], argc - 1, &vm->fmt_buf);
        for (uint32_t i = 0; i < argc; ++i) {
            cawk_val_release(&stack[base + i]);
        }
        sp = base;
        if (CAWK_UNLIKELY(vm->had_error)) {
            vm->sp = sp;
            return VM_RUN_ERROR;
        }
        cawk_str_t *out =
            cawk_str_new(vm->fmt_buf.data != nullptr ? vm->fmt_buf.data : "", vm->fmt_buf.len);
        stack[sp++] = cawk_val_str_owned(out != nullptr ? out : cawk_str_empty());
        break;
    }

    case CAWK_BI_TOLOWER:
    case CAWK_BI_TOUPPER: {
        cawk_val_t v = stack[--sp];
        size_t slen = 0;
        const char *s = cawk_val_to_str_view(&v, convfmt, &vm->tmp1, &slen);
        vm->tmp2.len = 0;
        if (cawk_buf_reserve(&vm->tmp2, slen + 1)) {
            for (size_t i = 0; i < slen; ++i) {
                unsigned char c = (unsigned char)s[i];
                vm->tmp2.data[i] =
                    (bi == CAWK_BI_TOLOWER) ? (char)tolower(c) : (char)toupper(c);
            }
            vm->tmp2.len = slen;
        }
        cawk_val_release(&v);
        cawk_str_t *out =
            cawk_str_new(vm->tmp2.data != nullptr ? vm->tmp2.data : "", vm->tmp2.len);
        stack[sp++] = cawk_val_str_owned(out != nullptr ? out : cawk_str_empty());
        break;
    }

    case CAWK_BI_SIN: {
        cawk_val_t v = stack[--sp];
        double r = sin(cawk_val_to_num(&v));
        cawk_val_release(&v);
        stack[sp++] = cawk_val_num(r);
        break;
    }
    case CAWK_BI_COS: {
        cawk_val_t v = stack[--sp];
        double r = cos(cawk_val_to_num(&v));
        cawk_val_release(&v);
        stack[sp++] = cawk_val_num(r);
        break;
    }
    case CAWK_BI_ATAN2: {
        cawk_val_t x = stack[--sp];
        cawk_val_t y = stack[--sp];
        double r = atan2(cawk_val_to_num(&y), cawk_val_to_num(&x));
        cawk_val_release(&y);
        cawk_val_release(&x);
        stack[sp++] = cawk_val_num(r);
        break;
    }
    case CAWK_BI_EXP: {
        cawk_val_t v = stack[--sp];
        double r = exp(cawk_val_to_num(&v));
        cawk_val_release(&v);
        stack[sp++] = cawk_val_num(r);
        break;
    }
    case CAWK_BI_LOG: {
        cawk_val_t v = stack[--sp];
        double r = log(cawk_val_to_num(&v));
        cawk_val_release(&v);
        stack[sp++] = cawk_val_num(r);
        break;
    }
    case CAWK_BI_SQRT: {
        cawk_val_t v = stack[--sp];
        double r = sqrt(cawk_val_to_num(&v));
        cawk_val_release(&v);
        stack[sp++] = cawk_val_num(r);
        break;
    }
    case CAWK_BI_INT: {
        cawk_val_t v = stack[--sp];
        double r = trunc(cawk_val_to_num(&v));
        cawk_val_release(&v);
        stack[sp++] = cawk_val_num(r);
        break;
    }
    case CAWK_BI_RAND:
        CHECK_STACK(1);
        stack[sp++] = cawk_val_num(vm_rng_next(vm));
        break;

    case CAWK_BI_SRAND: {
        uint64_t prev = vm->rng_last_seed;
        uint64_t next_seed = 0;
        if (argc == 0) {
            next_seed = (uint64_t)time(nullptr);
        } else {
            cawk_val_t v = stack[--sp];
            double d = cawk_val_to_num(&v);
            next_seed = vm_double_to_u64(d);
            cawk_val_release(&v);
        }
        vm_rng_seed(vm, next_seed);
        CHECK_STACK(1);
        stack[sp++] = cawk_val_num((double)prev);
        break;
    }

    case CAWK_BI_SYSTEM: {
        cawk_val_t v = stack[--sp];
        if (vm->cfg->safe_mode) {
            cawk_val_release(&v);
            vm->sp = sp;
            vm_error(vm, "system() disabled in -safe mode");
            return VM_RUN_ERROR;
        }
        size_t clen = 0;
        const char *cstr = cawk_val_to_str_view(&v, convfmt, &vm->tmp1, &clen);
        char *cmd = (char *)malloc(clen + 1);
        int status = -1;
        if (cmd != nullptr) {
            memcpy(cmd, cstr, clen);
            cmd[clen] = '\0';
            (void)vm_fflush_redir(vm, "", 0, true);
            int st = system(cmd);
            free(cmd);
            if (st < 0) {
                status = -1;
            } else if (WIFEXITED(st)) {
                status = WEXITSTATUS(st);
            } else if (WIFSIGNALED(st)) {
                status = WTERMSIG(st) + 256;
#ifdef WCOREDUMP
                if (WCOREDUMP(st)) {
                    status += 256;
                }
#endif
            } else {
                status = st;
            }
        }
        cawk_val_release(&v);
        stack[sp++] = cawk_val_num((double)status);
        break;
    }

    case CAWK_BI_CLOSE: {
        cawk_val_t v = stack[--sp];
        size_t slen = 0;
        const char *s = cawk_val_to_str_view(&v, convfmt, &vm->tmp1, &slen);
        int rc = vm_close_redir(vm, s, slen);
        cawk_val_release(&v);
        stack[sp++] = cawk_val_num((double)rc);
        break;
    }

    case CAWK_BI_FFLUSH: {
        int rc = 0;
        if (argc == 0) {
            rc = vm_fflush_redir(vm, "", 0, true);
        } else {
            cawk_val_t v = stack[--sp];
            size_t slen = 0;
            const char *s = cawk_val_to_str_view(&v, convfmt, &vm->tmp1, &slen);
            rc = vm_fflush_redir(vm, s, slen, slen == 0);
            cawk_val_release(&v);
        }
        CHECK_STACK(1);
        stack[sp++] = cawk_val_num((double)rc);
        break;
    }

    case CAWK_BI_SYSTIME:
        CHECK_STACK(1);
        stack[sp++] = cawk_val_num((double)time(nullptr));
        break;

    case CAWK_BI_MKTIME: {
        bool use_utc = false;
        if (argc == 2) {
            cawk_val_t uv = stack[--sp];
            double ud = cawk_val_to_num(&uv);
            use_utc = (!isnan(ud) && ud != 0.0);
            cawk_val_release(&uv);
        }
        cawk_val_t sv = stack[--sp];
        size_t slen = 0;
        const char *s = cawk_val_to_str_view(&sv, convfmt, &vm->tmp1, &slen);
        double res = vm_eval_mktime(s, slen, use_utc);
        cawk_val_release(&sv);
        CHECK_STACK(1);
        stack[sp++] = cawk_val_num(res);
        break;
    }

    case CAWK_BI_STRFTIME: {
        static const char k_default_strftime_fmt[] = "%a %b %e %H:%M:%S %Z %Y";
        bool use_utc = false;
        double ts = 0.0;
        bool has_ts = false;
        cawk_val_t fmt_v = cawk_val_uninit();
        bool has_fmt = false;

        if (argc >= 3) {
            cawk_val_t uv = stack[--sp];
            double ud = cawk_val_to_num(&uv);
            use_utc = (!isnan(ud) && ud != 0.0);
            cawk_val_release(&uv);
        }
        if (argc >= 2) {
            cawk_val_t tv = stack[--sp];
            ts = cawk_val_to_num(&tv);
            has_ts = true;
            cawk_val_release(&tv);
        }
        if (argc >= 1) {
            fmt_v = stack[--sp];
            has_fmt = true;
        }
        if (!has_ts) {
            ts = (double)time(nullptr);
        }

        const char *fmt_ptr = k_default_strftime_fmt;
        size_t fmt_len = sizeof(k_default_strftime_fmt) - 1;
        if (has_fmt) {
            fmt_ptr = cawk_val_to_str_view(&fmt_v, convfmt, &vm->tmp1, &fmt_len);
        } else {
            int32_t pi_slot = cawk_prog_find_global(vm->prog, "PROCINFO", 8);
            if (pi_slot >= 0 && vm->global_is_arr[pi_slot]) {
                cawk_val_t *pe =
                    cawk_array_get_existing(&vm->global_arrays[pi_slot], "strftime", 8);
                if (pe != nullptr) {
                    fmt_ptr = cawk_val_to_str_view(pe, convfmt, &vm->tmp1, &fmt_len);
                }
            }
        }

        cawk_str_t *out = vm_eval_strftime(vm, fmt_ptr, fmt_len, ts, use_utc);
        if (has_fmt) {
            cawk_val_release(&fmt_v);
        }
        if (CAWK_UNLIKELY(out == nullptr)) {
            vm->sp = sp;
            return VM_RUN_ERROR;
        }
        CHECK_STACK(1);
        stack[sp++] = cawk_val_str_owned(out);
        break;
    }
    }
    DISPATCH();
}

#undef DISPATCH
#undef CHECK_STACK
}

#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

// ============================================================================
// Whole-Buffer Fused & Parallel `pread()` Fast Paths (A, B, C, D, E, F)
// ============================================================================

static const double FAST_POW10[23] = {
    1e0,  1e1,  1e2,  1e3,  1e4,  1e5,  1e6,  1e7,  1e8,  1e9,  1e10, 1e11,
    1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22,
};

// Cold fallback for fast_parse_i64 (leading ws, sign, empty, non-numeric, 0x, >15 digits)
CAWK_COLD static bool fast_parse_i64_slow(const char *s, const char *e, int64_t *out) {
    while (s < e && (*s == ' ' || (unsigned char)(*s - '\t') <= 4u)) {
        ++s;
    }
    if (s == e) {
        *out = 0;
        return true;
    }
    bool neg = false;
    if (*s == '-' || *s == '+') {
        neg = (*s == '-');
        ++s;
        if (s == e) {
            *out = 0;
            return true;
        }
    }
    unsigned char d0 = (unsigned char)(*s - '0');
    if (d0 > 9u) {
        if (*s == '.' && s + 1 < e && (unsigned char)(s[1] - '0') <= 9u) {
            return false; // e.g. ".5"
        }
        *out = 0;
        return true; // Non-numeric string -> exact 0 in AWK
    }
    if (*s == '0' && s + 1 < e && (s[1] == 'x' || s[1] == 'X')) {
        *out = 0;
        return true; // POSIX AWK stops before 'x' -> exact 0
    }
    uint64_t v = 0;
    int sig = 0;
    while (s < e) {
        unsigned char d = (unsigned char)(*s - '0');
        if (d > 9u) {
            break;
        }
        if (sig > 0 || d != 0) {
            if (CAWK_UNLIKELY(sig >= 15)) {
                return false;
            }
            v = v * 10ULL + d;
            sig++;
        }
        ++s;
    }
    if (s < e && (*s == '.' || *s == 'e' || *s == 'E')) {
        return false;
    }
    *out = neg ? -(int64_t)v : (int64_t)v;
    return true;
}

// Parse AWK numeric value if it is an exact integer fitting safely in int64_t (<=15 sig digits).
// Fast inline path for pure 1..15-digit unsigned integers; cold fallback handles all other forms.
CAWK_INLINE bool fast_parse_i64(const char *s, const char *e, int64_t *out) {
    size_t len = (size_t)(e - s);
    if (CAWK_LIKELY(len >= 1u && len <= 15u)) {
        uint64_t v = 0;
        const char *q = s;
        do {
            unsigned d = (unsigned)((unsigned char)*q - '0');
            if (CAWK_UNLIKELY(d > 9u)) {
                goto slow;
            }
            v = v * 10ULL + d;
            ++q;
        } while (q < e);
        *out = (int64_t)v;
        return true;
    }
slow:
    return fast_parse_i64_slow(s, e, out);
}

// Cold fallback for fast_parse_i64_scaled100 (handles whitespace, signs, hex, non-numeric)
static CAWK_COLD bool fast_parse_i64_scaled100_slow(const char *s, const char *e, int64_t *out) {
    while (s < e && (*s == ' ' || (unsigned char)(*s - '\t') <= 4u)) {
        ++s;
    }
    if (s == e) {
        *out = 0;
        return true;
    }
    bool neg = false;
    if (*s == '-' || *s == '+') {
        neg = (*s == '-');
        ++s;
        if (s == e) {
            *out = 0;
            return true;
        }
    }
    unsigned char d0 = (unsigned char)(*s - '0');
    if (d0 > 9u && !(*s == '.' && s + 1 < e && (unsigned char)(s[1] - '0') <= 9u)) {
        *out = 0;
        return true;
    }
    if (*s == '0' && s + 1 < e && (s[1] == 'x' || s[1] == 'X')) {
        *out = 0;
        return true;
    }
    uint64_t v = 0;
    int sig = 0;
    while (s < e) {
        unsigned char d = (unsigned char)(*s - '0');
        if (d > 9u) {
            break;
        }
        if (sig > 0 || d != 0) {
            if (CAWK_UNLIKELY(sig >= 13)) {
                return false;
            }
            v = v * 10ULL + d;
            sig++;
        }
        ++s;
    }
    uint64_t frac = 0;
    if (s < e && *s == '.') {
        ++s;
        if (s < e && (unsigned char)(*s - '0') <= 9u) {
            frac = (uint64_t)(*s - '0') * 10ULL;
            ++s;
            if (s < e && (unsigned char)(*s - '0') <= 9u) {
                frac += (uint64_t)(*s - '0');
                ++s;
                if (s < e && (unsigned char)(*s - '0') <= 9u) {
                    return false; // >2 decimal places
                }
            }
        }
    }
    if (s < e && (*s == 'e' || *s == 'E')) {
        return false;
    }
    uint64_t scaled = v * 100ULL + frac;
    *out = neg ? -(int64_t)scaled : (int64_t)scaled;
    return true;
}

// Parse AWK numeric value with up to 2 decimal places scaled by 100 into exact int64_t.
// Fast inline path for unsigned digits[.d[d]]; cold fallback handles signs/spaces/edge cases.
CAWK_INLINE bool fast_parse_i64_scaled100(const char *s, const char *e, int64_t *out) {
    size_t len = (size_t)(e - s);
    if (CAWK_LIKELY(len >= 1u && len <= 15u)) {
        const char *q = s;
        unsigned d0 = (unsigned)((unsigned char)*q - '0');
        if (CAWK_LIKELY(d0 <= 9u)) {
            uint64_t v = d0;
            ++q;
            while (q < e) {
                unsigned d = (unsigned)((unsigned char)*q - '0');
                if (d <= 9u) {
                    v = v * 10ULL + d;
                    ++q;
                } else {
                    break;
                }
            }
            if (q == e) {
                if (CAWK_LIKELY(len <= 13u)) {
                    *out = (int64_t)(v * 100ULL);
                    return true;
                }
                return fast_parse_i64_scaled100_slow(s, e, out);
            }
            if (CAWK_LIKELY(*q == '.' && (size_t)(q - s) <= 13u)) {
                ++q;
                uint64_t frac = 0;
                if (q < e) {
                    unsigned f1 = (unsigned)((unsigned char)*q - '0');
                    if (CAWK_UNLIKELY(f1 > 9u)) {
                        return fast_parse_i64_scaled100_slow(s, e, out);
                    }
                    frac = (uint64_t)f1 * 10ULL;
                    ++q;
                    if (q < e) {
                        unsigned f2 = (unsigned)((unsigned char)*q - '0');
                        if (CAWK_UNLIKELY(f2 > 9u)) {
                            return fast_parse_i64_scaled100_slow(s, e, out);
                        }
                        frac += (uint64_t)f2;
                        ++q;
                        if (CAWK_UNLIKELY(q < e)) {
                            return fast_parse_i64_scaled100_slow(s, e, out);
                        }
                    }
                }
                *out = (int64_t)(v * 100ULL + frac);
                return true;
            }
        }
    }
    return fast_parse_i64_scaled100_slow(s, e, out);
}

// Fast inline AWK double parser (integers & fixed decimals inline, strtod fallback for exponents).
CAWK_INLINE double fast_parse_dbl(const char *orig_s, const char *e) {
    const char *s = orig_s;
    while (s < e && (*s == ' ' || (unsigned char)(*s - '\t') <= 4u)) {
        ++s;
    }
    if (s == e) {
        return 0.0;
    }
    bool neg = false;
    if (*s == '-' || *s == '+') {
        neg = (*s == '-');
        ++s;
        if (s == e) {
            return 0.0;
        }
    }
    unsigned char d0 = (unsigned char)(*s - '0');
    if (d0 > 9u) {
        if (*s == '.' && s + 1 < e && (unsigned char)(s[1] - '0') <= 9u) {
            return cawk_fast_strtod(orig_s, (size_t)(e - orig_s), nullptr);
        }
        return 0.0;
    }
    if (*s == '0' && s + 1 < e && (s[1] == 'x' || s[1] == 'X')) {
        return 0.0;
    }
    uint64_t mant = 0;
    int sig = 0;
    int frac = 0;
    while (s < e) {
        unsigned char d = (unsigned char)(*s - '0');
        if (d > 9u) {
            break;
        }
        if (sig > 0 || d != 0) {
            if (CAWK_UNLIKELY(sig >= 15)) {
                return cawk_fast_strtod(orig_s, (size_t)(e - orig_s), nullptr);
            }
            mant = mant * 10ULL + d;
            sig++;
        }
        ++s;
    }
    if (s < e && *s == '.') {
        ++s;
        while (s < e) {
            unsigned char d = (unsigned char)(*s - '0');
            if (d > 9u) {
                break;
            }
            if (sig > 0 || d != 0) {
                if (CAWK_UNLIKELY(sig >= 15)) {
                    return cawk_fast_strtod(orig_s, (size_t)(e - orig_s), nullptr);
                }
                mant = mant * 10ULL + d;
                sig++;
                frac++;
            } else {
                frac++;
            }
            if (CAWK_UNLIKELY(frac > 22)) {
                return cawk_fast_strtod(orig_s, (size_t)(e - orig_s), nullptr);
            }
            ++s;
        }
    }
    if (CAWK_UNLIKELY(s < e && (*s == 'e' || *s == 'E'))) {
        return cawk_fast_strtod(orig_s, (size_t)(e - orig_s), nullptr);
    }
    double val = (double)mant;
    if (frac > 0 && mant != 0) {
        val /= FAST_POW10[frac];
    }
    return neg ? -val : val;
}

// Extract field k (1-based) from sentinel-terminated line buffer [p, end) (end[-1] == '\n').
// Returns pointer to byte immediately after '\n'.
CAWK_INLINE const char *fast_extract_field1(const char *p, const char *end, fs_mode_t fs_mode,
                                            char sep, uint32_t k, const char **out_fs,
                                            const char **out_fe) {
    if (fs_mode == FS_MODE_SINGLE) {
        return cawk_simd_char_field_range(p, end, sep, k, out_fs, out_fe);
    }
    return cawk_simd_ws_field_range(p, end, k, out_fs, out_fe);
}

// Single pass extracting BOTH $k and $m (1-based) from sentinel-terminated line buffer [p, end).
CAWK_INLINE const char *fast_extract_field2(const char *p, const char *end, fs_mode_t fs_mode,
                                            char sep, uint32_t k, uint32_t m, const char **out_ks,
                                            const char **out_ke, const char **out_vs,
                                            const char **out_ve) {
    if (fs_mode == FS_MODE_SINGLE) {
        return cawk_simd_char_fields_2(p, end, sep, k, m, out_ks, out_ke, out_vs, out_ve);
    }
    return cawk_simd_ws_fields_2(p, end, k, m, out_ks, out_ke, out_vs, out_ve);
}

// Compact cache-friendly open-addressed map for fast integer aggregation (per-thread or ST)
typedef struct {
    uint64_t hash;
    const char *key;
    uint32_t klen;
    uint32_t _pad;
    int64_t val;
} fast_int_slot_t;

typedef struct {
    fast_int_slot_t *slots;
    uint32_t cap;
    uint32_t len;
    uint32_t mask;
    cawk_arena_t keys;
} fast_int_map_t;

static void fast_int_map_init(fast_int_map_t *m) {
    memset(m, 0, sizeof(*m));
    cawk_arena_init(&m->keys, 16384);
}

static void fast_int_map_destroy(fast_int_map_t *m) {
    free(m->slots);
    cawk_arena_destroy(&m->keys);
    memset(m, 0, sizeof(*m));
}

static bool fast_int_map_grow(fast_int_map_t *m) {
    uint32_t ncap = m->cap == 0 ? 64u : (m->cap << 1);
    if (CAWK_UNLIKELY(ncap == 0)) {
        return false;
    }
    fast_int_slot_t *ns = (fast_int_slot_t *)calloc(ncap, sizeof(fast_int_slot_t));
    if (CAWK_UNLIKELY(ns == nullptr)) {
        return false;
    }
    uint32_t nmask = ncap - 1u;
    if (m->slots != nullptr) {
        for (uint32_t i = 0; i < m->cap; ++i) {
            if (m->slots[i].key == nullptr) {
                continue;
            }
            uint32_t idx = (uint32_t)m->slots[i].hash & nmask;
            while (ns[idx].key != nullptr) {
                idx = (idx + 1u) & nmask;
            }
            ns[idx] = m->slots[i];
        }
        free(m->slots);
    }
    m->slots = ns;
    m->cap = ncap;
    m->mask = nmask;
    return true;
}

// Ultra-fast inline hash for short/medium field keys (word-at-a-time, <=16B zero-loop!)
CAWK_INLINE uint64_t fast_hash_key(const char *data, uint32_t len) {
    uint64_t h = (uint64_t)len * 0x9e3779b97f4a7c15ULL;
    const unsigned char *p = (const unsigned char *)data;
    if (CAWK_LIKELY(len <= 16u)) {
        if (len >= 8u) {
            uint64_t lo = 0;
            uint64_t hi = 0;
            memcpy(&lo, p, 8);
            memcpy(&hi, p + len - 8u, 8);
            h = (h ^ lo) * 0x9e3779b97f4a7c15ULL;
            h = (h ^ hi) * 0xbf58476d1ce4e5b9ULL;
            return h ^ (h >> 31);
        }
        uint64_t v = 0;
        if (len >= 4u) {
            uint32_t lo = 0;
            uint32_t hi = 0;
            memcpy(&lo, p, 4);
            memcpy(&hi, p + len - 4u, 4);
            v = ((uint64_t)hi << 32) | (uint64_t)lo;
        } else if (len > 0u) {
            v = ((uint64_t)p[0]) | ((uint64_t)p[len >> 1] << 8) | ((uint64_t)p[len - 1] << 16);
        }
        h ^= v;
        h *= 0xbf58476d1ce4e5b9ULL;
        return h ^ (h >> 31);
    }
    uint32_t rem = len;
    while (rem >= 8) {
        uint64_t w = 0;
        memcpy(&w, p, 8);
        h = (h ^ w) * 0x9e3779b97f4a7c15ULL;
        p += 8;
        rem -= 8;
    }
    if (rem > 0) {
        uint64_t w = 0;
        memcpy(&w, p + rem - 8, 8);
        h = (h ^ w) * 0x9e3779b97f4a7c15ULL;
    }
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    return h;
}

// Inline short/medium-key equality (avoids libc memcmp call for keys <= 16 bytes!)
CAWK_INLINE bool fast_key_eq(const char *a, const char *b, uint32_t len) {
    if (CAWK_LIKELY(len <= 16u)) {
        if (len >= 8u) {
            uint64_t a0 = 0, a1 = 0, b0 = 0, b1 = 0;
            memcpy(&a0, a, 8);
            memcpy(&b0, b, 8);
            if (a0 != b0) {
                return false;
            }
            memcpy(&a1, a + len - 8u, 8);
            memcpy(&b1, b + len - 8u, 8);
            return a1 == b1;
        }
        if (len >= 4u) {
            uint32_t a0 = 0, a1 = 0, b0 = 0, b1 = 0;
            memcpy(&a0, a, 4);
            memcpy(&b0, b, 4);
            if (a0 != b0) {
                return false;
            }
            memcpy(&a1, a + len - 4u, 4);
            memcpy(&b1, b + len - 4u, 4);
            return a1 == b1;
        }
        if (len == 3u) {
            return a[0] == b[0] && a[1] == b[1] && a[2] == b[2];
        }
        if (len == 2u) {
            return a[0] == b[0] && a[1] == b[1];
        }
        return len == 0u || a[0] == b[0];
    }
    return memcmp(a, b, len) == 0;
}

// Adds `delta` into m[key] using checked int64 arithmetic; returns false on overflow or OOM.
CAWK_INLINE bool fast_int_map_add(fast_int_map_t *m, const char *key, uint32_t klen, int64_t delta) {
    if (CAWK_UNLIKELY(m->cap == 0 || (uint64_t)(m->len + 1u) * 10ULL > (uint64_t)m->cap * 7ULL)) {
        if (CAWK_UNLIKELY(!fast_int_map_grow(m))) {
            return false;
        }
    }
    uint64_t h = fast_hash_key(key, klen);
    uint32_t idx = (uint32_t)h & m->mask;
    for (;;) {
        fast_int_slot_t *s = &m->slots[idx];
        if (s->key == nullptr) {
            char *kcopy = cawk_arena_strndup(&m->keys, key, klen);
            if (CAWK_UNLIKELY(kcopy == nullptr)) {
                return false;
            }
            s->hash = h;
            s->key = kcopy;
            s->klen = klen;
            s->val = delta;
            m->len++;
            return true;
        }
        if (s->hash == h && s->klen == klen && fast_key_eq(s->key, key, klen)) {
            int64_t next = 0;
            if (CAWK_UNLIKELY(ckd_add(&next, s->val, delta) || next > 4500000000000000LL ||
                              next < -4500000000000000LL)) {
                return false;
            }
            s->val = next;
            return true;
        }
        idx = (idx + 1u) & m->mask;
    }
}

// Compact open-addressed map for single-threaded exact IEEE-754 double aggregation
typedef struct {
    uint64_t hash;
    const char *key;
    uint32_t klen;
    uint32_t _pad;
    double val;
} fast_dbl_slot_t;

typedef struct {
    fast_dbl_slot_t *slots;
    uint32_t cap;
    uint32_t len;
    uint32_t mask;
    cawk_arena_t keys;
} fast_dbl_map_t;

static void fast_dbl_map_init(fast_dbl_map_t *m) {
    memset(m, 0, sizeof(*m));
    cawk_arena_init(&m->keys, 16384);
}

static void fast_dbl_map_destroy(fast_dbl_map_t *m) {
    free(m->slots);
    cawk_arena_destroy(&m->keys);
    memset(m, 0, sizeof(*m));
}

static bool fast_dbl_map_grow(fast_dbl_map_t *m) {
    uint32_t ncap = m->cap == 0 ? 64u : (m->cap << 1);
    if (CAWK_UNLIKELY(ncap == 0)) {
        return false;
    }
    fast_dbl_slot_t *ns = (fast_dbl_slot_t *)calloc(ncap, sizeof(fast_dbl_slot_t));
    if (CAWK_UNLIKELY(ns == nullptr)) {
        return false;
    }
    uint32_t nmask = ncap - 1u;
    if (m->slots != nullptr) {
        for (uint32_t i = 0; i < m->cap; ++i) {
            if (m->slots[i].key == nullptr) {
                continue;
            }
            uint32_t idx = (uint32_t)m->slots[i].hash & nmask;
            while (ns[idx].key != nullptr) {
                idx = (idx + 1u) & nmask;
            }
            ns[idx] = m->slots[i];
        }
        free(m->slots);
    }
    m->slots = ns;
    m->cap = ncap;
    m->mask = nmask;
    return true;
}

CAWK_INLINE bool fast_dbl_map_add(fast_dbl_map_t *m, const char *key, uint32_t klen, double delta) {
    if (CAWK_UNLIKELY(m->cap == 0 || (uint64_t)(m->len + 1u) * 10ULL > (uint64_t)m->cap * 7ULL)) {
        if (CAWK_UNLIKELY(!fast_dbl_map_grow(m))) {
            return false;
        }
    }
    uint64_t h = fast_hash_key(key, klen);
    uint32_t idx = (uint32_t)h & m->mask;
    for (;;) {
        fast_dbl_slot_t *s = &m->slots[idx];
        if (s->key == nullptr) {
            char *kcopy = cawk_arena_strndup(&m->keys, key, klen);
            if (CAWK_UNLIKELY(kcopy == nullptr)) {
                return false;
            }
            s->hash = h;
            s->key = kcopy;
            s->klen = klen;
            s->val = delta;
            m->len++;
            return true;
        }
        if (s->hash == h && s->klen == klen && fast_key_eq(s->key, key, klen)) {
            s->val += delta;
            return true;
        }
        idx = (idx + 1u) & m->mask;
    }
}

static bool fast_int_map_to_dbl_map(const fast_int_map_t *src, fast_dbl_map_t *dst) {
    fast_dbl_map_init(dst);
    if (src->slots == nullptr || src->len == 0) {
        return true;
    }
    for (uint32_t i = 0; i < src->cap; ++i) {
        const fast_int_slot_t *s = &src->slots[i];
        if (s->key != nullptr) {
            if (CAWK_UNLIKELY(!fast_dbl_map_add(dst, s->key, s->klen, (double)s->val))) {
                fast_dbl_map_destroy(dst);
                return false;
            }
        }
    }
    return true;
}

// Predicated numeric comparison helpers (100% POSIX AWK exact: numeric strnum vs lexical CONVFMT)
CAWK_INLINE bool fast_eval_cmp_i64(int64_t a, int64_t b, cawk_cmp_op_t op) {
    switch (op) {
    case CAWK_CMP_EQ:
        return a == b;
    case CAWK_CMP_NE:
        return a != b;
    case CAWK_CMP_LT:
        return a < b;
    case CAWK_CMP_LE:
        return a <= b;
    case CAWK_CMP_GT:
        return a > b;
    case CAWK_CMP_GE:
        return a >= b;
    }
    return false;
}

CAWK_INLINE bool fast_eval_cmp_dbl(double a, double b, cawk_cmp_op_t op) {
    switch (op) {
    case CAWK_CMP_EQ:
        return a == b;
    case CAWK_CMP_NE:
        return a != b;
    case CAWK_CMP_LT:
        return a < b;
    case CAWK_CMP_LE:
        return a <= b;
    case CAWK_CMP_GT:
        return a > b;
    case CAWK_CMP_GE:
        return a >= b;
    }
    return false;
}

CAWK_COLD static bool fast_eval_field_cmp_slow(const char *ps, size_t plen, cawk_cmp_op_t op,
                                               double c_dbl, const char *c_str, size_t c_str_len) {
    double d = 0.0;
    if (cawk_may_be_numeric(ps, plen) && cawk_str_is_numeric(ps, plen, &d)) {
        int cmp = (d < c_dbl) ? -1
                              : ((d > c_dbl) ? 1
                                             : ((d == c_dbl) ? 0
                                                             : (isnan(d) ? (isnan(c_dbl) ? 0 : 1)
                                                                         : -1)));
        switch (op) {
        case CAWK_CMP_EQ:
            return cmp == 0;
        case CAWK_CMP_NE:
            return cmp != 0;
        case CAWK_CMP_LT:
            return cmp < 0;
        case CAWK_CMP_LE:
            return cmp <= 0;
        case CAWK_CMP_GT:
            return cmp > 0;
        case CAWK_CMP_GE:
            return cmp >= 0;
        }
        return false;
    }
    size_t minl = plen < c_str_len ? plen : c_str_len;
    int r = minl > 0 ? memcmp(ps, c_str, minl) : 0;
    if (r == 0) {
        r = (plen < c_str_len) ? -1 : (plen > c_str_len ? 1 : 0);
    }
    switch (op) {
    case CAWK_CMP_EQ:
        return r == 0;
    case CAWK_CMP_NE:
        return r != 0;
    case CAWK_CMP_LT:
        return r < 0;
    case CAWK_CMP_LE:
        return r <= 0;
    case CAWK_CMP_GT:
        return r > 0;
    case CAWK_CMP_GE:
        return r >= 0;
    }
    return false;
}

CAWK_INLINE bool fast_eval_field_cmp(const char *ps, const char *pe, cawk_cmp_op_t op,
                                     bool c_is_int, int64_t c_i64, double c_dbl, const char *c_str,
                                     size_t c_str_len) {
    size_t plen = (size_t)(pe - ps);
    if (CAWK_LIKELY(c_is_int && plen >= 1u && plen <= 15u)) {
        uint64_t v = 0;
        const char *q = ps;
        while (q < pe) {
            unsigned d = (unsigned)((unsigned char)*q - '0');
            if (CAWK_UNLIKELY(d > 9u)) {
                goto slow;
            }
            v = v * 10ULL + d;
            ++q;
        }
        return fast_eval_cmp_i64((int64_t)v, c_i64, op);
    }
slow:
    return fast_eval_field_cmp_slow(ps, plen, op, c_dbl, c_str, c_str_len);
}

// Extract field `m` from a line `[line_start, next_line)` where field `pred_k` was already located
// at `[ps, pe)` (or `pred_k == 0` if no predicate field was extracted).
CAWK_INLINE void fast_extract_pred_act_field(const char *line_start, const char *next_line,
                                             fs_mode_t fm, char sep, uint32_t pred_k,
                                             const char *ps, const char *pe, uint32_t m,
                                             const char **out_vs, const char **out_ve) {
    if (pred_k != 0 && m == pred_k) {
        *out_vs = ps;
        *out_ve = pe;
        return;
    }
    if (pred_k != 0 && m > pred_k) {
        if (CAWK_UNLIKELY(pe >= next_line - 1)) {
            *out_vs = next_line - 1;
            *out_ve = next_line - 1;
            return;
        }
        uint32_t diff = m - pred_k;
        if (fm == FS_MODE_SPACE) {
            if (CAWK_LIKELY(diff == 1u)) {
                const char *q = pe;
                while (*q == ' ' || *q == '\t') {
                    ++q;
                }
                *out_vs = q;
                while (*q != ' ' && *q != '\t' && *q != '\n') {
                    ++q;
                }
                *out_ve = q;
                return;
            }
            (void)cawk_simd_ws_field_range(pe, next_line, diff, out_vs, out_ve);
            return;
        } else {
            const char *q = pe + 1;
            if (CAWK_LIKELY(diff == 1u)) {
                *out_vs = q;
                while (*q != sep && *q != '\n') {
                    ++q;
                }
                *out_ve = q;
                return;
            }
            (void)cawk_simd_char_field_range(q, next_line, sep, diff, out_vs, out_ve);
            return;
        }
    }
    if (fm == FS_MODE_SPACE) {
        (void)cawk_simd_ws_field_range(line_start, next_line, m, out_vs, out_ve);
    } else {
        (void)cawk_simd_char_field_range(line_start, next_line, sep, m, out_vs, out_ve);
    }
}

static void fast_merge_int_map_into_awk(cawk_array_t *dst, const fast_int_map_t *src,
                                        uint32_t scale) {
    if (src->slots == nullptr || src->len == 0) {
        return;
    }
    for (uint32_t i = 0; i < src->cap; ++i) {
        const fast_int_slot_t *s = &src->slots[i];
        if (s->key == nullptr) {
            continue;
        }
        cawk_val_t *entry = cawk_array_get_or_insert(dst, s->key, s->klen);
        if (entry != nullptr) {
            double cur = (entry->flags & CAWK_V_NUM)
                             ? entry->num
                             : (entry->flags == CAWK_V_UNINIT ? 0.0 : cawk_val_to_num(entry));
            double add_v = (scale == 100u) ? ((double)s->val / 100.0) : (double)s->val;
            cawk_val_release(entry);
            *entry = cawk_val_num(cur + add_v);
        }
    }
}

static void fast_merge_dbl_map_into_awk(cawk_array_t *dst, const fast_dbl_map_t *src) {
    if (src->slots == nullptr || src->len == 0) {
        return;
    }
    for (uint32_t i = 0; i < src->cap; ++i) {
        const fast_dbl_slot_t *s = &src->slots[i];
        if (s->key == nullptr) {
            continue;
        }
        cawk_val_t *entry = cawk_array_get_or_insert(dst, s->key, s->klen);
        if (entry != nullptr) {
            double cur = (entry->flags & CAWK_V_NUM)
                             ? entry->num
                             : (entry->flags == CAWK_V_UNINIT ? 0.0 : cawk_val_to_num(entry));
            cawk_val_release(entry);
            *entry = cawk_val_num(cur + s->val);
        }
    }
}

// ============================================================================
// Multi-Threaded `pread()` Infrastructure (Cache-Line Aligned, Zero False Sharing)
// ============================================================================

static uint32_t fast_choose_threads(uint64_t file_size) {
    if (file_size < CAWK_PAR_MIN_SIZE) {
        return 1;
    }
    const char *env_t = getenv("CAWK_THREADS");
    if (env_t != nullptr && env_t[0] != '\0') {
        long v = strtol(env_t, nullptr, 10);
        if (v <= 1) {
            return 1;
        }
        if (v > (long)CAWK_PAR_MAX_THREADS) {
            v = (long)CAWK_PAR_MAX_THREADS;
        }
        return (uint32_t)v;
    }
    uint32_t max_t = 1u;
#if defined(__APPLE__)
    int pcores = 0;
    size_t sz = sizeof(pcores);
    if (sysctlbyname("hw.perflevel0.physicalcpu", &pcores, &sz, nullptr, 0) == 0 && pcores > 0) {
        max_t = (uint32_t)pcores;
    } else
#endif
    {
        long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
        if (ncpu > 1) {
            max_t = (uint32_t)ncpu;
        }
    }
    if (max_t > CAWK_PAR_MAX_THREADS) {
        max_t = CAWK_PAR_MAX_THREADS;
    }
    uint64_t by_size = file_size / (2ULL * 1024ULL * 1024ULL);
    if (by_size < 1u) {
        by_size = 1u;
    }
    return (by_size < max_t) ? (uint32_t)by_size : max_t;
}

static void fast_compute_splits(int fd, uint64_t file_size, uint32_t nthreads,
                                uint64_t splits[CAWK_PAR_MAX_THREADS + 1]) {
    splits[0] = 0;
    splits[nthreads] = file_size;
    char probe[4096];
    for (uint32_t t = 1; t < nthreads; ++t) {
        uint64_t pos = (file_size * (uint64_t)t) / (uint64_t)nthreads;
        if (pos < splits[t - 1]) {
            pos = splits[t - 1];
        }
        while (pos < file_size) {
            size_t want = sizeof(probe);
            if (file_size - pos < want) {
                want = (size_t)(file_size - pos);
            }
            ssize_t n = pread(fd, probe, want, (off_t)pos);
            if (n < 0) {
                if (errno == EINTR) {
                    continue;
                }
                pos = file_size;
                break;
            }
            if (n == 0) {
                pos = file_size;
                break;
            }
            const char *nl = cawk_simd_memchr(probe, '\n', (size_t)n);
            if (nl != nullptr) {
                pos += (uint64_t)(nl - probe) + 1ULL;
                break;
            }
            pos += (uint64_t)n;
        }
        splits[t] = pos;
    }
}

static void fast_set_worker_qos(void) {
#if defined(__APPLE__)
    (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif
}

typedef struct {
    alignas(CAWK_CACHE_LINE) int fd;
    uint64_t start_off;
    uint64_t end_off;

    cawk_fast_kind_t kind;
    fs_mode_t fs_mode;
    char fs_char;
    bool neg;
    bool count_nr;
    uint32_t k;
    uint32_t m;
    uint32_t scale; // 1 = exact integer, 100 = exact 2-decimal fixed-point
    const cawk_lit_finder_t *lit;
    const cawk_prog_t *prog;
    bool pred_c_is_int;
    int64_t pred_c_i64;
    const char *pred_c_str;
    size_t pred_c_str_len;
    _Atomic bool *abort_par;

    // Outputs written only by this worker
    uint64_t recs;
    int64_t int_sum;
    uint64_t pred_hits;
    int64_t pred_acc[CAWK_PRED_MAX_ACTS];
    fast_int_map_t int_map;
    bool io_error;
} fast_worker_t;

// Process one sentinel-terminated chunk [p, end) (end[-1] == '\n') inside worker
static bool fast_worker_process_chunk(fast_worker_t *w, const char *p, const char *end) {
    if (w->kind == CAWK_FAST_SUM_FIELD) {
        int64_t acc = w->int_sum;
        uint64_t lines = 0;
        const fs_mode_t fm = w->fs_mode;
        const char sep = w->fs_char;
        const uint32_t k = w->k;
        if (fm == FS_MODE_SPACE) {
            while (p < end) {
                const char *fs = nullptr;
                const char *fe = nullptr;
                p = cawk_simd_ws_field_range(p, end, k, &fs, &fe);
                lines++;
                int64_t v = 0;
                if (CAWK_UNLIKELY(!fast_parse_i64(fs, fe, &v))) {
                    atomic_store_explicit(w->abort_par, true, memory_order_relaxed);
                    return false;
                }
                int64_t next = 0;
                if (CAWK_UNLIKELY(ckd_add(&next, acc, v) || next > 4500000000000000LL ||
                                  next < -4500000000000000LL)) {
                    atomic_store_explicit(w->abort_par, true, memory_order_relaxed);
                    return false;
                }
                acc = next;
            }
        } else {
            while (p < end) {
                const char *fs = nullptr;
                const char *fe = nullptr;
                p = cawk_simd_char_field_range(p, end, sep, k, &fs, &fe);
                lines++;
                int64_t v = 0;
                if (CAWK_UNLIKELY(!fast_parse_i64(fs, fe, &v))) {
                    atomic_store_explicit(w->abort_par, true, memory_order_relaxed);
                    return false;
                }
                int64_t next = 0;
                if (CAWK_UNLIKELY(ckd_add(&next, acc, v) || next > 4500000000000000LL ||
                                  next < -4500000000000000LL)) {
                    atomic_store_explicit(w->abort_par, true, memory_order_relaxed);
                    return false;
                }
                acc = next;
            }
        }
        w->int_sum = acc;
        w->recs += lines;
        return true;
    }

    if (w->kind == CAWK_FAST_ARR_INC_FIELD) {
        const fs_mode_t fm = w->fs_mode;
        const char sep = w->fs_char;
        const uint32_t k = w->k;
        const int64_t delta = w->neg ? -1LL : 1LL;
        uint64_t lines = 0;
        if (fm == FS_MODE_SPACE) {
            while (p < end) {
                const char *fs = nullptr;
                const char *fe = nullptr;
                p = cawk_simd_ws_field_range(p, end, k, &fs, &fe);
                lines++;
                if (CAWK_UNLIKELY(
                        !fast_int_map_add(&w->int_map, fs, (uint32_t)(fe - fs), delta))) {
                    atomic_store_explicit(w->abort_par, true, memory_order_relaxed);
                    return false;
                }
            }
        } else {
            while (p < end) {
                const char *fs = nullptr;
                const char *fe = nullptr;
                p = cawk_simd_char_field_range(p, end, sep, k, &fs, &fe);
                lines++;
                if (CAWK_UNLIKELY(
                        !fast_int_map_add(&w->int_map, fs, (uint32_t)(fe - fs), delta))) {
                    atomic_store_explicit(w->abort_par, true, memory_order_relaxed);
                    return false;
                }
            }
        }
        w->recs += lines;
        return true;
    }

    if (w->kind == CAWK_FAST_ARR_ADD_FIELD) {
        const fs_mode_t fm = w->fs_mode;
        const char sep = w->fs_char;
        const uint32_t k = w->k;
        const uint32_t m = w->m;
        const bool neg = w->neg;
        const bool scaled100 = (w->scale == 100u);
        uint64_t lines = 0;
        if (fm == FS_MODE_SINGLE) {
            if (!scaled100) {
                while (p < end) {
                    const char *ks = nullptr;
                    const char *ke = nullptr;
                    const char *vs = nullptr;
                    const char *ve = nullptr;
                    p = cawk_simd_char_fields_2(p, end, sep, k, m, &ks, &ke, &vs, &ve);
                    lines++;
                    int64_t v = 0;
                    if (CAWK_UNLIKELY(!fast_parse_i64(vs, ve, &v))) {
                        atomic_store_explicit(w->abort_par, true, memory_order_seq_cst);
                        return false;
                    }
                    if (neg) {
                        v = -v;
                    }
                    if (CAWK_UNLIKELY(
                            !fast_int_map_add(&w->int_map, ks, (uint32_t)(ke - ks), v))) {
                        atomic_store_explicit(w->abort_par, true, memory_order_seq_cst);
                        return false;
                    }
                }
            } else {
                while (p < end) {
                    const char *ks = nullptr;
                    const char *ke = nullptr;
                    const char *vs = nullptr;
                    const char *ve = nullptr;
                    p = cawk_simd_char_fields_2(p, end, sep, k, m, &ks, &ke, &vs, &ve);
                    lines++;
                    int64_t v = 0;
                    if (CAWK_UNLIKELY(!fast_parse_i64_scaled100(vs, ve, &v))) {
                        atomic_store_explicit(w->abort_par, true, memory_order_seq_cst);
                        return false;
                    }
                    if (neg) {
                        v = -v;
                    }
                    if (CAWK_UNLIKELY(
                            !fast_int_map_add(&w->int_map, ks, (uint32_t)(ke - ks), v))) {
                        atomic_store_explicit(w->abort_par, true, memory_order_seq_cst);
                        return false;
                    }
                }
            }
        } else {
            if (!scaled100) {
                while (p < end) {
                    const char *ks = nullptr;
                    const char *ke = nullptr;
                    const char *vs = nullptr;
                    const char *ve = nullptr;
                    p = cawk_simd_ws_fields_2(p, end, k, m, &ks, &ke, &vs, &ve);
                    lines++;
                    int64_t v = 0;
                    if (CAWK_UNLIKELY(!fast_parse_i64(vs, ve, &v))) {
                        atomic_store_explicit(w->abort_par, true, memory_order_seq_cst);
                        return false;
                    }
                    if (neg) {
                        v = -v;
                    }
                    if (CAWK_UNLIKELY(
                            !fast_int_map_add(&w->int_map, ks, (uint32_t)(ke - ks), v))) {
                        atomic_store_explicit(w->abort_par, true, memory_order_seq_cst);
                        return false;
                    }
                }
            } else {
                while (p < end) {
                    const char *ks = nullptr;
                    const char *ke = nullptr;
                    const char *vs = nullptr;
                    const char *ve = nullptr;
                    p = cawk_simd_ws_fields_2(p, end, k, m, &ks, &ke, &vs, &ve);
                    lines++;
                    int64_t v = 0;
                    if (CAWK_UNLIKELY(!fast_parse_i64_scaled100(vs, ve, &v))) {
                        atomic_store_explicit(w->abort_par, true, memory_order_seq_cst);
                        return false;
                    }
                    if (neg) {
                        v = -v;
                    }
                    if (CAWK_UNLIKELY(
                            !fast_int_map_add(&w->int_map, ks, (uint32_t)(ke - ks), v))) {
                        atomic_store_explicit(w->abort_par, true, memory_order_seq_cst);
                        return false;
                    }
                }
            }
        }
        w->recs += lines;
        return true;
    }

    if (w->kind == CAWK_FAST_PRED_AGG) {
        const cawk_prog_t *prog = w->prog;
        const fs_mode_t fm = w->fs_mode;
        const char sep = w->fs_char;
        const bool has_lit = prog->pred_has_lit;
        const bool lit_neg = prog->pred_lit_neg;
        const bool has_field = prog->pred_has_field;
        const uint32_t pk = prog->pred_field_idx;
        const cawk_cmp_op_t pop = prog->pred_field_op;
        const bool c_is_int = w->pred_c_is_int;
        const int64_t c_i64 = w->pred_c_i64;
        const double c_dbl = prog->pred_field_val;
        const char *c_str = w->pred_c_str;
        const size_t c_str_len = w->pred_c_str_len;
        const uint8_t nact = prog->pred_act_count;

        int64_t acc[CAWK_PRED_MAX_ACTS];
        int64_t cdelta[CAWK_PRED_MAX_ACTS];
        for (uint8_t j = 0; j < nact; ++j) {
            acc[j] = w->pred_acc[j];
            cdelta[j] = (prog->pred_acts[j].kind == CAWK_PACT_CONST)
                            ? (int64_t)prog->pred_acts[j].const_val
                            : 0;
        }
        uint64_t lines = 0;
        uint64_t hits = 0;

        if (has_lit) {
            const cawk_lit_finder_t *lit = w->lit;
            if (w->count_nr) {
                lines = (uint64_t)cawk_simd_count_nl(p, (size_t)(end - p));
            }
            if (!lit_neg) {
                // Positive /literal/ { accums }: jump straight hit-to-hit with SIMD!
                const char *cur = p;
                while (cur < end) {
                    const char *hit = cawk_simd_find_lit(lit, cur, (size_t)(end - cur));
                    if (hit == nullptr) {
                        break;
                    }
                    const char *prev_nl = cawk_simd_memrchr(cur, '\n', (size_t)(hit - cur));
                    const char *line = (prev_nl != nullptr) ? (prev_nl + 1) : cur;
                    const char *after = hit + lit->len;
                    const char *nl = cawk_simd_memchr(after, '\n', (size_t)(end - after));
                    const char *next_line = (nl != nullptr) ? (nl + 1) : end;
                    hits++;
                    for (uint8_t j = 0; j < nact; ++j) {
                        int64_t delta = 0;
                        if (prog->pred_acts[j].kind == CAWK_PACT_CONST) {
                            delta = cdelta[j];
                        } else {
                            const char *vs = nullptr;
                            const char *ve = nullptr;
                            fast_extract_pred_act_field(line, next_line, fm, sep, 0u, nullptr,
                                                        nullptr, prog->pred_acts[j].field, &vs,
                                                        &ve);
                            int64_t v = 0;
                            if (CAWK_UNLIKELY(!fast_parse_i64(vs, ve, &v))) {
                                atomic_store_explicit(w->abort_par, true, memory_order_seq_cst);
                                return false;
                            }
                            delta = prog->pred_acts[j].neg ? -v : v;
                        }
                        int64_t next = 0;
                        if (CAWK_UNLIKELY(ckd_add(&next, acc[j], delta) ||
                                          next > 4500000000000000LL ||
                                          next < -4500000000000000LL)) {
                            atomic_store_explicit(w->abort_par, true, memory_order_seq_cst);
                            return false;
                        }
                        acc[j] = next;
                    }
                    cur = next_line;
                }
            } else {
                // Negated !/literal/ { accums }: jump to hits, accumulate lines before each hit!
                const char *cur = p;
                while (cur < end) {
                    const char *hit = cawk_simd_find_lit(lit, cur, (size_t)(end - cur));
                    const char *span_end = end;
                    const char *skip_to = end;
                    if (hit != nullptr) {
                        const char *prev_nl = cawk_simd_memrchr(cur, '\n', (size_t)(hit - cur));
                        span_end = (prev_nl != nullptr) ? (prev_nl + 1) : cur;
                        const char *after = hit + lit->len;
                        const char *nl = cawk_simd_memchr(after, '\n', (size_t)(end - after));
                        skip_to = (nl != nullptr) ? (nl + 1) : end;
                    }
                    const char *lp = cur;
                    while (lp < span_end) {
                        const char *nl = cawk_simd_memchr(lp, '\n', (size_t)(span_end - lp));
                        const char *next_line = (nl != nullptr) ? (nl + 1) : span_end;
                        hits++;
                        for (uint8_t j = 0; j < nact; ++j) {
                            int64_t delta = 0;
                            if (prog->pred_acts[j].kind == CAWK_PACT_CONST) {
                                delta = cdelta[j];
                            } else {
                                const char *vs = nullptr;
                                const char *ve = nullptr;
                                fast_extract_pred_act_field(lp, next_line, fm, sep, 0u, nullptr,
                                                            nullptr, prog->pred_acts[j].field, &vs,
                                                            &ve);
                                int64_t v = 0;
                                if (CAWK_UNLIKELY(!fast_parse_i64(vs, ve, &v))) {
                                    atomic_store_explicit(w->abort_par, true, memory_order_seq_cst);
                                    return false;
                                }
                                delta = prog->pred_acts[j].neg ? -v : v;
                            }
                            int64_t next = 0;
                            if (CAWK_UNLIKELY(ckd_add(&next, acc[j], delta) ||
                                              next > 4500000000000000LL ||
                                              next < -4500000000000000LL)) {
                                atomic_store_explicit(w->abort_par, true, memory_order_seq_cst);
                                return false;
                            }
                            acc[j] = next;
                        }
                        lp = next_line;
                    }
                    cur = skip_to;
                }
            }
            for (uint8_t j = 0; j < nact; ++j) {
                w->pred_acc[j] = acc[j];
            }
            w->pred_hits += hits;
            w->recs += lines;
            return true;
        }

        while (p < end) {
            const char *line = p;
            const char *ps = nullptr;
            const char *pe = nullptr;
            if (has_field) {
                p = (fm == FS_MODE_SPACE) ? cawk_simd_ws_field_range(p, end, pk, &ps, &pe)
                                          : cawk_simd_char_field_range(p, end, sep, pk, &ps, &pe);
                lines++;
                if (!fast_eval_field_cmp(ps, pe, pop, c_is_int, c_i64, c_dbl, c_str, c_str_len)) {
                    continue;
                }
            } else {
                const char *nl = cawk_simd_memchr(p, '\n', (size_t)(end - p));
                p = (nl != nullptr) ? (nl + 1) : end;
                lines++;
            }
            hits++;
            for (uint8_t j = 0; j < nact; ++j) {
                int64_t delta = 0;
                if (prog->pred_acts[j].kind == CAWK_PACT_CONST) {
                    delta = cdelta[j];
                } else {
                    const char *vs = nullptr;
                    const char *ve = nullptr;
                    fast_extract_pred_act_field(line, p, fm, sep, has_field ? pk : 0u, ps, pe,
                                                prog->pred_acts[j].field, &vs, &ve);
                    int64_t v = 0;
                    if (CAWK_UNLIKELY(!fast_parse_i64(vs, ve, &v))) {
                        atomic_store_explicit(w->abort_par, true, memory_order_seq_cst);
                        return false;
                    }
                    delta = prog->pred_acts[j].neg ? -v : v;
                }
                int64_t next = 0;
                if (CAWK_UNLIKELY(ckd_add(&next, acc[j], delta) || next > 4500000000000000LL ||
                                  next < -4500000000000000LL)) {
                    atomic_store_explicit(w->abort_par, true, memory_order_seq_cst);
                    return false;
                }
                acc[j] = next;
            }
        }
        for (uint8_t j = 0; j < nact; ++j) {
            w->pred_acc[j] = acc[j];
        }
        w->pred_hits += hits;
        w->recs += lines;
        return true;
    }

    if (w->kind == CAWK_FAST_LIT_COUNT) {
        const cawk_lit_finder_t *lit = w->lit;
        if (w->count_nr) {
            w->recs += (uint64_t)cawk_simd_count_nl(p, (size_t)(end - p));
        }
        int64_t hits = 0;
        const char *cur = p;
        while (cur < end) {
            const char *hit = cawk_simd_find_lit(lit, cur, (size_t)(end - cur));
            if (hit == nullptr) {
                break;
            }
            hits++;
            const char *after = hit + lit->len;
            const char *nl = cawk_simd_memchr(after, '\n', (size_t)(end - after));
            cur = (nl != nullptr) ? (nl + 1) : end;
        }
        w->int_sum += hits;
        return true;
    }

    return true;
}

static void *fast_worker_main(void *arg) {
    fast_worker_t *w = (fast_worker_t *)arg;
    fast_set_worker_qos();

    if (w->start_off >= w->end_off) {
        return nullptr;
    }

    // Fast Path A (NR_ONLY) & Fast Path G (SUM_NF): zero line-carry needed, raw 128 KiB pread!
    if (w->kind == CAWK_FAST_NR_ONLY || w->kind == CAWK_FAST_SUM_NF) {
        char *buf = (char *)malloc(CAWK_PAR_READ_BUF);
        if (buf == nullptr) {
            w->io_error = true;
            return nullptr;
        }
        uint8_t prev_state = 1u;
        if (w->kind == CAWK_FAST_SUM_NF && w->start_off > 0) {
            char prev_ch = '\n';
            ssize_t pn = pread(w->fd, &prev_ch, 1, (off_t)(w->start_off - 1));
            if (pn != 1) {
                free(buf);
                w->io_error = true;
                return nullptr;
            }
            if (w->fs_mode == FS_MODE_SPACE) {
                prev_state = (prev_ch == ' ' || prev_ch == '\t' || prev_ch == '\n') ? 1u : 0u;
            } else {
                prev_state = (prev_ch == '\n') ? 1u : 0u;
            }
        }
        uint64_t off = w->start_off;
        uint64_t nl_count = 0;
        uint64_t nf_count = 0;
        while (off < w->end_off) {
            size_t want = CAWK_PAR_READ_BUF;
            if (w->end_off - off < want) {
                want = (size_t)(w->end_off - off);
            }
            ssize_t n = pread(w->fd, buf, want, (off_t)off);
            if (n < 0) {
                if (errno == EINTR) {
                    continue;
                }
                w->io_error = true;
                break;
            }
            if (n == 0) {
                break;
            }
            if (w->kind == CAWK_FAST_NR_ONLY) {
                nl_count += (uint64_t)cawk_simd_count_nl(buf, (size_t)n);
            } else {
                uint64_t cw = 0;
                uint64_t cl = 0;
                if (w->fs_mode == FS_MODE_SPACE) {
                    cawk_simd_count_ws_words(buf, (size_t)n, &prev_state, &cw, &cl);
                } else {
                    cawk_simd_count_char_nf(buf, (size_t)n, w->fs_char, &prev_state, &cw, &cl);
                }
                nf_count += cw;
                nl_count += cl;
            }
            off += (uint64_t)n;
        }
        free(buf);
        w->recs = nl_count;
        w->int_sum = (int64_t)nf_count;
        return nullptr;
    }

    size_t cap = CAWK_PAR_READ_BUF;
    char *buf = (char *)malloc(cap + 1);
    if (buf == nullptr) {
        w->io_error = true;
        return nullptr;
    }
    size_t rem = 0;
    uint64_t off = w->start_off;

    while (off < w->end_off) {
        if (w->abort_par != nullptr && atomic_load_explicit(w->abort_par, memory_order_relaxed)) {
            break;
        }
        if (cap - rem < 4096) {
            size_t ncap = cap * 2;
            char *nb = (char *)realloc(buf, ncap + 1);
            if (nb == nullptr) {
                w->io_error = true;
                break;
            }
            buf = nb;
            cap = ncap;
        }
        size_t want = cap - rem;
        if (w->end_off - off < want) {
            want = (size_t)(w->end_off - off);
        }
        ssize_t n = pread(w->fd, buf + rem, want, (off_t)off);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            w->io_error = true;
            break;
        }
        if (n == 0) {
            break;
        }
        off += (uint64_t)n;
        size_t total = rem + (size_t)n;

        const char *last_nl = cawk_simd_memrchr(buf, '\n', total);
        if (last_nl != nullptr) {
            size_t complete = (size_t)(last_nl - buf) + 1;
            if (!fast_worker_process_chunk(w, buf, buf + complete)) {
                rem = 0;
                break;
            }
            size_t tail = total - complete;
            if (tail > 0) {
                memmove(buf, buf + complete, tail);
            }
            rem = tail;
        } else {
            rem = total;
        }
    }

    // Final non-newline-terminated line at EOF of last chunk
    if (rem > 0 && !w->io_error &&
        !(w->abort_par != nullptr && atomic_load_explicit(w->abort_par, memory_order_relaxed))) {
        buf[rem] = '\n'; // Sentinel byte (allocated cap + 1)
        (void)fast_worker_process_chunk(w, buf, buf + rem + 1);
    }

    free(buf);
    return nullptr;
}

static void fast_add_nr_fnr(cawk_vm_t *vm, uint64_t file_recs) {
    double cur_nr = cawk_val_to_num(&vm->globals[CAWK_SLOT_NR]);
    cawk_val_release(&vm->globals[CAWK_SLOT_NR]);
    vm->globals[CAWK_SLOT_NR] = cawk_val_num(cur_nr + (double)file_recs);
    cawk_val_release(&vm->globals[CAWK_SLOT_FNR]);
    vm->globals[CAWK_SLOT_FNR] = cawk_val_num((double)file_recs);
}

// Single-threaded 256 KiB streaming fused loops (SIMD field locators + exact int64 w/ dbl fallback)
static bool fast_run_file_st_sum(cawk_vm_t *vm, cawk_input_t *in, uint16_t slot, uint32_t k,
                                 bool neg, uint64_t *out_recs) {
    const double init_val = cawk_val_to_num(&vm->globals[slot]);
    bool int_mode =
        isfinite(init_val) && fabs(init_val) <= 1e14 && floor(init_val) == init_val;
    int64_t int_acc = 0;
    double dbl_acc = init_val;
    const fs_mode_t fm = vm->fs_mode;
    const char sep = vm->fs_char;
    uint64_t recs = 0;

    size_t cap = CAWK_IO_CHUNK_SIZE;
    char *buf = (char *)malloc(cap + 1);
    if (buf == nullptr) {
        vm_error(vm, "out of memory");
        return false;
    }
    size_t rem = 0;

    for (;;) {
        if (cap - rem < 4096) {
            size_t ncap = cap * 2;
            char *nb = (char *)realloc(buf, ncap + 1);
            if (nb == nullptr) {
                free(buf);
                vm_error(vm, "out of memory");
                return false;
            }
            buf = nb;
            cap = ncap;
        }
        ssize_t n = read(in->fd, buf + rem, cap - rem);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            free(buf);
            vm_error(vm, "read error: %s", strerror(errno));
            return false;
        }
        if (n == 0) {
            break;
        }
        size_t total = rem + (size_t)n;
        const char *last_nl = cawk_simd_memrchr(buf, '\n', total);
        if (last_nl != nullptr) {
            const char *p = buf;
            const char *end = last_nl + 1;
            if (int_mode) {
                if (fm == FS_MODE_SPACE) {
                    while (p < end) {
                        const char *fs = nullptr;
                        const char *fe = nullptr;
                        p = cawk_simd_ws_field_range(p, end, k, &fs, &fe);
                        int64_t v = 0;
                        int64_t next = 0;
                        if (CAWK_LIKELY(fast_parse_i64(fs, fe, &v) && !ckd_add(&next, int_acc, v) &&
                                        next <= 4500000000000000LL &&
                                        next >= -4500000000000000LL)) {
                            int_acc = next;
                            recs++;
                        } else {
                            dbl_acc = neg ? (init_val - (double)int_acc)
                                          : (init_val + (double)int_acc);
                            double dv = fast_parse_dbl(fs, fe);
                            dbl_acc = neg ? (dbl_acc - dv) : (dbl_acc + dv);
                            recs++;
                            int_mode = false;
                            break;
                        }
                    }
                } else {
                    while (p < end) {
                        const char *fs = nullptr;
                        const char *fe = nullptr;
                        p = cawk_simd_char_field_range(p, end, sep, k, &fs, &fe);
                        int64_t v = 0;
                        int64_t next = 0;
                        if (CAWK_LIKELY(fast_parse_i64(fs, fe, &v) && !ckd_add(&next, int_acc, v) &&
                                        next <= 4500000000000000LL &&
                                        next >= -4500000000000000LL)) {
                            int_acc = next;
                            recs++;
                        } else {
                            dbl_acc = neg ? (init_val - (double)int_acc)
                                          : (init_val + (double)int_acc);
                            double dv = fast_parse_dbl(fs, fe);
                            dbl_acc = neg ? (dbl_acc - dv) : (dbl_acc + dv);
                            recs++;
                            int_mode = false;
                            break;
                        }
                    }
                }
            }
            if (!int_mode && p < end) {
                while (p < end) {
                    const char *fs = nullptr;
                    const char *fe = nullptr;
                    p = fast_extract_field1(p, end, fm, sep, k, &fs, &fe);
                    double dv = fast_parse_dbl(fs, fe);
                    dbl_acc = neg ? (dbl_acc - dv) : (dbl_acc + dv);
                    recs++;
                }
            }
            size_t complete = (size_t)(end - buf);
            size_t tail = total - complete;
            if (tail > 0) {
                memmove(buf, end, tail);
            }
            rem = tail;
        } else {
            rem = total;
        }
    }

    if (rem > 0) {
        buf[rem] = '\n';
        const char *fs = nullptr;
        const char *fe = nullptr;
        (void)fast_extract_field1(buf, buf + rem + 1, fm, sep, k, &fs, &fe);
        if (int_mode) {
            int64_t v = 0;
            int64_t next = 0;
            if (fast_parse_i64(fs, fe, &v) && !ckd_add(&next, int_acc, v) &&
                next <= 4500000000000000LL && next >= -4500000000000000LL) {
                int_acc = next;
            } else {
                dbl_acc = neg ? (init_val - (double)int_acc) : (init_val + (double)int_acc);
                double dv = fast_parse_dbl(fs, fe);
                dbl_acc = neg ? (dbl_acc - dv) : (dbl_acc + dv);
                int_mode = false;
            }
        } else {
            double dv = fast_parse_dbl(fs, fe);
            dbl_acc = neg ? (dbl_acc - dv) : (dbl_acc + dv);
        }
        recs++;
    }

    free(buf);
    if (recs > 0) {
        double res =
            int_mode ? (neg ? (init_val - (double)int_acc) : (init_val + (double)int_acc)) : dbl_acc;
        cawk_val_release(&vm->globals[slot]);
        vm->globals[slot] = cawk_val_num(res);
    }
    *out_recs = recs;
    return true;
}

static bool fast_run_file_st_arr_inc(cawk_vm_t *vm, cawk_input_t *in, uint16_t slot, uint32_t k,
                                     bool neg, uint64_t *out_recs) {
    fast_int_map_t map;
    fast_int_map_init(&map);
    const fs_mode_t fm = vm->fs_mode;
    const char sep = vm->fs_char;
    const int64_t delta = neg ? -1LL : 1LL;
    uint64_t recs = 0;

    size_t cap = CAWK_IO_CHUNK_SIZE;
    char *buf = (char *)malloc(cap + 1);
    if (buf == nullptr) {
        fast_int_map_destroy(&map);
        vm_error(vm, "out of memory");
        return false;
    }
    size_t rem = 0;

    for (;;) {
        if (cap - rem < 4096) {
            size_t ncap = cap * 2;
            char *nb = (char *)realloc(buf, ncap + 1);
            if (nb == nullptr) {
                free(buf);
                fast_int_map_destroy(&map);
                vm_error(vm, "out of memory");
                return false;
            }
            buf = nb;
            cap = ncap;
        }
        ssize_t n = read(in->fd, buf + rem, cap - rem);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            free(buf);
            fast_int_map_destroy(&map);
            vm_error(vm, "read error: %s", strerror(errno));
            return false;
        }
        if (n == 0) {
            break;
        }
        size_t total = rem + (size_t)n;
        const char *last_nl = cawk_simd_memrchr(buf, '\n', total);
        if (last_nl != nullptr) {
            const char *p = buf;
            const char *end = last_nl + 1;
            if (fm == FS_MODE_SPACE) {
                while (p < end) {
                    const char *fs = nullptr;
                    const char *fe = nullptr;
                    p = cawk_simd_ws_field_range(p, end, k, &fs, &fe);
                    if (CAWK_UNLIKELY(!fast_int_map_add(&map, fs, (uint32_t)(fe - fs), delta))) {
                        free(buf);
                        fast_int_map_destroy(&map);
                        vm_error(vm, "out of memory");
                        return false;
                    }
                    recs++;
                }
            } else {
                while (p < end) {
                    const char *fs = nullptr;
                    const char *fe = nullptr;
                    p = cawk_simd_char_field_range(p, end, sep, k, &fs, &fe);
                    if (CAWK_UNLIKELY(!fast_int_map_add(&map, fs, (uint32_t)(fe - fs), delta))) {
                        free(buf);
                        fast_int_map_destroy(&map);
                        vm_error(vm, "out of memory");
                        return false;
                    }
                    recs++;
                }
            }
            size_t complete = (size_t)(end - buf);
            size_t tail = total - complete;
            if (tail > 0) {
                memmove(buf, end, tail);
            }
            rem = tail;
        } else {
            rem = total;
        }
    }

    if (rem > 0) {
        buf[rem] = '\n';
        const char *fs = nullptr;
        const char *fe = nullptr;
        (void)fast_extract_field1(buf, buf + rem + 1, fm, sep, k, &fs, &fe);
        if (CAWK_UNLIKELY(!fast_int_map_add(&map, fs, (uint32_t)(fe - fs), delta))) {
            free(buf);
            fast_int_map_destroy(&map);
            vm_error(vm, "out of memory");
            return false;
        }
        recs++;
    }

    free(buf);
    if (recs > 0) {
        vm->global_is_arr[slot] = 1;
        fast_merge_int_map_into_awk(&vm->global_arrays[slot], &map, 1u);
    }
    fast_int_map_destroy(&map);
    *out_recs = recs;
    return true;
}

static bool fast_run_file_st_arr_add(cawk_vm_t *vm, cawk_input_t *in, uint16_t slot, uint32_t k,
                                     uint32_t m, bool neg, uint64_t *out_recs) {
    fast_int_map_t imap;
    fast_dbl_map_t dmap;
    fast_int_map_init(&imap);
    memset(&dmap, 0, sizeof(dmap));
    bool int_mode = true;
    const fs_mode_t fm = vm->fs_mode;
    const char sep = vm->fs_char;
    uint64_t recs = 0;

    size_t cap = CAWK_IO_CHUNK_SIZE;
    char *buf = (char *)malloc(cap + 1);
    if (buf == nullptr) {
        fast_int_map_destroy(&imap);
        vm_error(vm, "out of memory");
        return false;
    }
    size_t rem = 0;

    for (;;) {
        if (cap - rem < 4096) {
            size_t ncap = cap * 2;
            char *nb = (char *)realloc(buf, ncap + 1);
            if (nb == nullptr) {
                free(buf);
                if (int_mode) {
                    fast_int_map_destroy(&imap);
                } else {
                    fast_dbl_map_destroy(&dmap);
                }
                vm_error(vm, "out of memory");
                return false;
            }
            buf = nb;
            cap = ncap;
        }
        ssize_t n = read(in->fd, buf + rem, cap - rem);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            free(buf);
            if (int_mode) {
                fast_int_map_destroy(&imap);
            } else {
                fast_dbl_map_destroy(&dmap);
            }
            vm_error(vm, "read error: %s", strerror(errno));
            return false;
        }
        if (n == 0) {
            break;
        }
        size_t total = rem + (size_t)n;
        const char *last_nl = cawk_simd_memrchr(buf, '\n', total);
        if (last_nl != nullptr) {
            const char *p = buf;
            const char *end = last_nl + 1;
            if (int_mode) {
                if (fm == FS_MODE_SPACE) {
                    while (p < end) {
                        const char *ks = nullptr;
                        const char *ke = nullptr;
                        const char *vs = nullptr;
                        const char *ve = nullptr;
                        p = cawk_simd_ws_fields_2(p, end, k, m, &ks, &ke, &vs, &ve);
                        int64_t iv = 0;
                        if (CAWK_LIKELY(fast_parse_i64(vs, ve, &iv) &&
                                        fast_int_map_add(&imap, ks, (uint32_t)(ke - ks),
                                                         neg ? -iv : iv))) {
                            recs++;
                        } else {
                            if (CAWK_UNLIKELY(!fast_int_map_to_dbl_map(&imap, &dmap))) {
                                free(buf);
                                fast_int_map_destroy(&imap);
                                vm_error(vm, "out of memory");
                                return false;
                            }
                            fast_int_map_destroy(&imap);
                            int_mode = false;
                            double d = fast_parse_dbl(vs, ve);
                            (void)fast_dbl_map_add(&dmap, ks, (uint32_t)(ke - ks), neg ? -d : d);
                            recs++;
                            break;
                        }
                    }
                } else {
                    while (p < end) {
                        const char *ks = nullptr;
                        const char *ke = nullptr;
                        const char *vs = nullptr;
                        const char *ve = nullptr;
                        p = cawk_simd_char_fields_2(p, end, sep, k, m, &ks, &ke, &vs, &ve);
                        int64_t iv = 0;
                        if (CAWK_LIKELY(fast_parse_i64(vs, ve, &iv) &&
                                        fast_int_map_add(&imap, ks, (uint32_t)(ke - ks),
                                                         neg ? -iv : iv))) {
                            recs++;
                        } else {
                            if (CAWK_UNLIKELY(!fast_int_map_to_dbl_map(&imap, &dmap))) {
                                free(buf);
                                fast_int_map_destroy(&imap);
                                vm_error(vm, "out of memory");
                                return false;
                            }
                            fast_int_map_destroy(&imap);
                            int_mode = false;
                            double d = fast_parse_dbl(vs, ve);
                            (void)fast_dbl_map_add(&dmap, ks, (uint32_t)(ke - ks), neg ? -d : d);
                            recs++;
                            break;
                        }
                    }
                }
            }
            if (!int_mode && p < end) {
                while (p < end) {
                    const char *ks = nullptr;
                    const char *ke = nullptr;
                    const char *vs = nullptr;
                    const char *ve = nullptr;
                    p = fast_extract_field2(p, end, fm, sep, k, m, &ks, &ke, &vs, &ve);
                    double d = fast_parse_dbl(vs, ve);
                    (void)fast_dbl_map_add(&dmap, ks, (uint32_t)(ke - ks), neg ? -d : d);
                    recs++;
                }
            }
            size_t complete = (size_t)(end - buf);
            size_t tail = total - complete;
            if (tail > 0) {
                memmove(buf, end, tail);
            }
            rem = tail;
        } else {
            rem = total;
        }
    }

    if (rem > 0) {
        buf[rem] = '\n';
        const char *ks = nullptr;
        const char *ke = nullptr;
        const char *vs = nullptr;
        const char *ve = nullptr;
        (void)fast_extract_field2(buf, buf + rem + 1, fm, sep, k, m, &ks, &ke, &vs, &ve);
        if (int_mode) {
            int64_t iv = 0;
            if (!fast_parse_i64(vs, ve, &iv) ||
                !fast_int_map_add(&imap, ks, (uint32_t)(ke - ks), neg ? -iv : iv)) {
                if (CAWK_UNLIKELY(!fast_int_map_to_dbl_map(&imap, &dmap))) {
                    free(buf);
                    fast_int_map_destroy(&imap);
                    vm_error(vm, "out of memory");
                    return false;
                }
                fast_int_map_destroy(&imap);
                int_mode = false;
                double d = fast_parse_dbl(vs, ve);
                (void)fast_dbl_map_add(&dmap, ks, (uint32_t)(ke - ks), neg ? -d : d);
            }
        } else {
            double d = fast_parse_dbl(vs, ve);
            (void)fast_dbl_map_add(&dmap, ks, (uint32_t)(ke - ks), neg ? -d : d);
        }
        recs++;
    }

    free(buf);
    if (recs > 0) {
        vm->global_is_arr[slot] = 1;
        if (int_mode) {
            fast_merge_int_map_into_awk(&vm->global_arrays[slot], &imap, 1u);
        } else {
            fast_merge_dbl_map_into_awk(&vm->global_arrays[slot], &dmap);
        }
    }
    if (int_mode) {
        fast_int_map_destroy(&imap);
    } else {
        fast_dbl_map_destroy(&dmap);
    }
    *out_recs = recs;
    return true;
}

static bool fast_run_file_st_sum_nf(cawk_vm_t *vm, cawk_input_t *in, uint16_t slot, bool neg,
                                    uint64_t *out_recs) {
    char *buf = (char *)malloc(CAWK_IO_CHUNK_SIZE);
    if (buf == nullptr) {
        vm_error(vm, "out of memory");
        return false;
    }
    const fs_mode_t fm = vm->fs_mode;
    const char sep = vm->fs_char;
    uint8_t prev_state = 1u;
    uint64_t total_nf = 0;
    uint64_t total_lines = 0;
    uint64_t total_bytes = 0;
    char last_byte = '\n';

    for (;;) {
        ssize_t n = read(in->fd, buf, CAWK_IO_CHUNK_SIZE);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            free(buf);
            vm_error(vm, "read error: %s", strerror(errno));
            return false;
        }
        if (n == 0) {
            break;
        }
        uint64_t cw = 0;
        uint64_t cl = 0;
        if (fm == FS_MODE_SPACE) {
            cawk_simd_count_ws_words(buf, (size_t)n, &prev_state, &cw, &cl);
        } else {
            cawk_simd_count_char_nf(buf, (size_t)n, sep, &prev_state, &cw, &cl);
        }
        total_nf += cw;
        total_lines += cl;
        last_byte = buf[n - 1];
        total_bytes += (uint64_t)n;
    }
    if (total_bytes > 0 && last_byte != '\n') {
        total_lines++;
    }
    free(buf);

    if (total_lines > 0) {
        double cur_v = cawk_val_to_num(&vm->globals[slot]);
        double res_v = neg ? (cur_v - (double)total_nf) : (cur_v + (double)total_nf);
        cawk_val_release(&vm->globals[slot]);
        vm->globals[slot] = cawk_val_num(res_v);
    }
    *out_recs = total_lines;
    return true;
}

typedef struct {
    int64_t acc_i[CAWK_PRED_MAX_ACTS];
    double acc_d[CAWK_PRED_MAX_ACTS];
    double init_d[CAWK_PRED_MAX_ACTS];
    int64_t delta_i[CAWK_PRED_MAX_ACTS];
    bool is_int[CAWK_PRED_MAX_ACTS];
} fast_pred_state_t;

static void fast_pred_apply_actions(const cawk_prog_t *prog, fast_pred_state_t *st, fs_mode_t fm,
                                    char sep, const char *line, const char *next_line,
                                    uint32_t pred_k, const char *ps, const char *pe) {
    const uint8_t nact = prog->pred_act_count;
    for (uint8_t j = 0; j < nact; ++j) {
        const cawk_pred_act_t *act = &prog->pred_acts[j];
        if (act->kind == CAWK_PACT_CONST) {
            if (CAWK_LIKELY(st->is_int[j])) {
                int64_t next = 0;
                if (CAWK_LIKELY(!ckd_add(&next, st->acc_i[j], st->delta_i[j]) &&
                                next <= 4500000000000000LL && next >= -4500000000000000LL)) {
                    st->acc_i[j] = next;
                } else {
                    st->acc_d[j] = st->init_d[j] + (double)st->acc_i[j] + act->const_val;
                    st->is_int[j] = false;
                }
            } else {
                st->acc_d[j] += act->const_val;
            }
        } else {
            const char *vs = nullptr;
            const char *ve = nullptr;
            fast_extract_pred_act_field(line, next_line, fm, sep, pred_k, ps, pe, act->field, &vs,
                                        &ve);
            if (CAWK_LIKELY(st->is_int[j])) {
                int64_t v = 0;
                int64_t next = 0;
                if (CAWK_LIKELY(fast_parse_i64(vs, ve, &v) &&
                                !ckd_add(&next, st->acc_i[j], act->neg ? -v : v) &&
                                next <= 4500000000000000LL && next >= -4500000000000000LL)) {
                    st->acc_i[j] = next;
                } else {
                    double dv = fast_parse_dbl(vs, ve);
                    st->acc_d[j] =
                        st->init_d[j] + (double)st->acc_i[j] + (act->neg ? -dv : dv);
                    st->is_int[j] = false;
                }
            } else {
                double dv = fast_parse_dbl(vs, ve);
                st->acc_d[j] += act->neg ? -dv : dv;
            }
        }
    }
}

static bool fast_run_file_st_pred_agg(cawk_vm_t *vm, cawk_input_t *in, const cawk_prog_t *prog,
                                      const cawk_lit_finder_t *lit, uint64_t start_nr,
                                      uint64_t *out_recs) {
    const fs_mode_t fm = vm->fs_mode;
    const char sep = vm->fs_char;
    const bool has_nr = prog->pred_has_nr;
    const bool has_field = prog->pred_has_field;
    const bool has_lit = prog->pred_has_lit;
    const bool lit_neg = prog->pred_lit_neg;
    const cawk_cmp_op_t nr_op = prog->pred_nr_op;
    const double nr_val = prog->pred_nr_val;
    const uint32_t pk = prog->pred_field_idx;
    const cawk_cmp_op_t pop = prog->pred_field_op;
    const double c_dbl = prog->pred_field_val;
    const bool c_is_int = isfinite(c_dbl) && fabs(c_dbl) <= 4.5e15 && floor(c_dbl) == c_dbl;
    const int64_t c_i64 = c_is_int ? (int64_t)c_dbl : 0;

    cawk_buf_t cstr_buf;
    cawk_buf_init(&cstr_buf);
    const char *convfmt = vm->convfmt_buf.data != nullptr ? vm->convfmt_buf.data : "%.6g";
    if (has_field) {
        cawk_fmt_num(&cstr_buf, c_dbl, convfmt);
    }
    const char *c_str = cstr_buf.data != nullptr ? cstr_buf.data : "";
    const size_t c_str_len = cstr_buf.len;

    fast_pred_state_t st;
    memset(&st, 0, sizeof(st));
    for (uint8_t j = 0; j < prog->pred_act_count; ++j) {
        const cawk_pred_act_t *act = &prog->pred_acts[j];
        double iv = cawk_val_to_num(&vm->globals[act->slot]);
        st.init_d[j] = iv;
        st.acc_d[j] = iv;
        bool init_int = isfinite(iv) && fabs(iv) <= 1e14 && floor(iv) == iv;
        if (act->kind == CAWK_PACT_CONST) {
            bool d_int = isfinite(act->const_val) && fabs(act->const_val) <= 1e14 &&
                         floor(act->const_val) == act->const_val;
            st.is_int[j] = init_int && d_int;
            st.delta_i[j] = d_int ? (int64_t)act->const_val : 0;
        } else {
            st.is_int[j] = init_int;
        }
    }

    bool nr_always_true = !has_nr;
    bool nr_always_false = false;
    uint64_t recs = 0;
    uint64_t hits = 0;

    size_t cap = CAWK_IO_CHUNK_SIZE;
    char *buf = (char *)malloc(cap + 1);
    if (buf == nullptr) {
        cawk_buf_destroy(&cstr_buf);
        vm_error(vm, "out of memory");
        return false;
    }
    size_t rem = 0;

    for (;;) {
        if (cap - rem < 4096) {
            size_t ncap = cap * 2;
            char *nb = (char *)realloc(buf, ncap + 1);
            if (nb == nullptr) {
                free(buf);
                cawk_buf_destroy(&cstr_buf);
                vm_error(vm, "out of memory");
                return false;
            }
            buf = nb;
            cap = ncap;
        }
        ssize_t n = read(in->fd, buf + rem, cap - rem);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            free(buf);
            cawk_buf_destroy(&cstr_buf);
            vm_error(vm, "read error: %s", strerror(errno));
            return false;
        }
        if (n == 0) {
            break;
        }
        size_t total = rem + (size_t)n;
        const char *last_nl = cawk_simd_memrchr(buf, '\n', total);
        if (last_nl != nullptr) {
            const char *p = buf;
            const char *end = last_nl + 1;

            if (has_lit) {
                if (prog->end_uses_nr) {
                    recs += (uint64_t)cawk_simd_count_nl(p, (size_t)(end - p));
                }
                if (!lit_neg) {
                    const char *cur = p;
                    while (cur < end) {
                        const char *hit = cawk_simd_find_lit(lit, cur, (size_t)(end - cur));
                        if (hit == nullptr) {
                            break;
                        }
                        const char *prev_nl = cawk_simd_memrchr(cur, '\n', (size_t)(hit - cur));
                        const char *line = (prev_nl != nullptr) ? (prev_nl + 1) : cur;
                        const char *after = hit + lit->len;
                        const char *nl = cawk_simd_memchr(after, '\n', (size_t)(end - after));
                        const char *next_line = (nl != nullptr) ? (nl + 1) : end;
                        hits++;
                        fast_pred_apply_actions(prog, &st, fm, sep, line, next_line, 0u, nullptr,
                                                nullptr);
                        cur = next_line;
                    }
                } else {
                    const char *cur = p;
                    while (cur < end) {
                        const char *hit = cawk_simd_find_lit(lit, cur, (size_t)(end - cur));
                        const char *span_end = end;
                        const char *skip_to = end;
                        if (hit != nullptr) {
                            const char *prev_nl = cawk_simd_memrchr(cur, '\n', (size_t)(hit - cur));
                            span_end = (prev_nl != nullptr) ? (prev_nl + 1) : cur;
                            const char *after = hit + lit->len;
                            const char *nl = cawk_simd_memchr(after, '\n', (size_t)(end - after));
                            skip_to = (nl != nullptr) ? (nl + 1) : end;
                        }
                        const char *lp = cur;
                        while (lp < span_end) {
                            const char *nl = cawk_simd_memchr(lp, '\n', (size_t)(span_end - lp));
                            const char *next_line = (nl != nullptr) ? (nl + 1) : span_end;
                            hits++;
                            fast_pred_apply_actions(prog, &st, fm, sep, lp, next_line, 0u, nullptr,
                                                    nullptr);
                            lp = next_line;
                        }
                        cur = skip_to;
                    }
                }
                p = end;
            } else if (CAWK_UNLIKELY(nr_always_false)) {
                if (prog->end_uses_nr) {
                    recs += (uint64_t)cawk_simd_count_nl(p, (size_t)(end - p));
                }
                p = end;
            } else if (has_nr && !nr_always_true) {
                while (p < end) {
                    uint64_t cur_nr = start_nr + recs + 1ULL;
                    if (!fast_eval_cmp_dbl((double)cur_nr, nr_val, nr_op)) {
                        recs++;
                        if (nr_op == CAWK_CMP_LT || nr_op == CAWK_CMP_LE ||
                            (nr_op == CAWK_CMP_EQ && (double)cur_nr > nr_val)) {
                            const char *nl = cawk_simd_memchr(p, '\n', (size_t)(end - p));
                            p = (nl != nullptr) ? (nl + 1) : end;
                            nr_always_false = true;
                            if (prog->end_uses_nr && p < end) {
                                recs += (uint64_t)cawk_simd_count_nl(p, (size_t)(end - p));
                            }
                            p = end;
                            break;
                        }
                        const char *nl = cawk_simd_memchr(p, '\n', (size_t)(end - p));
                        p = (nl != nullptr) ? (nl + 1) : end;
                        continue;
                    }
                    if (nr_op == CAWK_CMP_GT || nr_op == CAWK_CMP_GE) {
                        nr_always_true = true;
                        break; // Re-enter zero-NR-check tight SIMD loop for this line & rest!
                    }
                    const char *line = p;
                    const char *ps = nullptr;
                    const char *pe = nullptr;
                    if (has_field) {
                        p = (fm == FS_MODE_SPACE)
                                ? cawk_simd_ws_field_range(p, end, pk, &ps, &pe)
                                : cawk_simd_char_field_range(p, end, sep, pk, &ps, &pe);
                        recs++;
                        if (!fast_eval_field_cmp(ps, pe, pop, c_is_int, c_i64, c_dbl, c_str,
                                                 c_str_len)) {
                            continue;
                        }
                    } else {
                        const char *nl = cawk_simd_memchr(p, '\n', (size_t)(end - p));
                        p = (nl != nullptr) ? (nl + 1) : end;
                        recs++;
                    }
                    hits++;
                    fast_pred_apply_actions(prog, &st, fm, sep, line, p, has_field ? pk : 0u, ps,
                                            pe);
                }
            }

            // Tight zero-NR-check SIMD loop (handles !has_nr and NR > C / NR >= C after threshold!)
            if (p < end && nr_always_true) {
                if (has_field) {
                    if (fm == FS_MODE_SPACE) {
                        while (p < end) {
                            const char *line = p;
                            const char *ps = nullptr;
                            const char *pe = nullptr;
                            p = cawk_simd_ws_field_range(p, end, pk, &ps, &pe);
                            recs++;
                            if (fast_eval_field_cmp(ps, pe, pop, c_is_int, c_i64, c_dbl, c_str,
                                                    c_str_len)) {
                                hits++;
                                fast_pred_apply_actions(prog, &st, FS_MODE_SPACE, sep, line, p, pk,
                                                        ps, pe);
                            }
                        }
                    } else {
                        while (p < end) {
                            const char *line = p;
                            const char *ps = nullptr;
                            const char *pe = nullptr;
                            p = cawk_simd_char_field_range(p, end, sep, pk, &ps, &pe);
                            recs++;
                            if (fast_eval_field_cmp(ps, pe, pop, c_is_int, c_i64, c_dbl, c_str,
                                                    c_str_len)) {
                                hits++;
                                fast_pred_apply_actions(prog, &st, FS_MODE_SINGLE, sep, line, p, pk,
                                                        ps, pe);
                            }
                        }
                    }
                } else {
                    while (p < end) {
                        const char *line = p;
                        const char *nl = cawk_simd_memchr(p, '\n', (size_t)(end - p));
                        p = (nl != nullptr) ? (nl + 1) : end;
                        recs++;
                        hits++;
                        fast_pred_apply_actions(prog, &st, fm, sep, line, p, 0u, nullptr, nullptr);
                    }
                }
            }

            size_t complete = (size_t)(end - buf);
            size_t tail = total - complete;
            if (tail > 0) {
                memmove(buf, end, tail);
            }
            rem = tail;
        } else {
            rem = total;
        }
    }

    if (rem > 0) {
        buf[rem] = '\n';
        const char *line = buf;
        const char *end = buf + rem + 1;
        uint64_t cur_nr = start_nr + recs + 1ULL;
        recs++;
        bool nr_ok = !has_nr || (!nr_always_false &&
                                 (nr_always_true || fast_eval_cmp_dbl((double)cur_nr, nr_val, nr_op)));
        if (nr_ok) {
            const char *ps = nullptr;
            const char *pe = nullptr;
            bool fld_ok = true;
            if (has_lit) {
                bool found = (cawk_simd_find_lit(lit, line, rem) != nullptr);
                fld_ok = lit_neg ? !found : found;
            } else if (has_field) {
                (void)fast_extract_field1(line, end, fm, sep, pk, &ps, &pe);
                fld_ok =
                    fast_eval_field_cmp(ps, pe, pop, c_is_int, c_i64, c_dbl, c_str, c_str_len);
            }
            if (fld_ok) {
                hits++;
                fast_pred_apply_actions(prog, &st, fm, sep, line, end, has_field ? pk : 0u, ps, pe);
            }
        }
    }

    free(buf);
    cawk_buf_destroy(&cstr_buf);

    if (hits > 0) {
        for (uint8_t j = 0; j < prog->pred_act_count; ++j) {
            uint16_t s = prog->pred_acts[j].slot;
            double res = st.is_int[j] ? (st.init_d[j] + (double)st.acc_i[j]) : st.acc_d[j];
            cawk_val_release(&vm->globals[s]);
            vm->globals[s] = cawk_val_num(res);
        }
    }
    *out_recs = recs;
    return true;
}

static bool fast_run_file_st_lit_count(cawk_vm_t *vm, cawk_input_t *in, uint16_t slot,
                                       const cawk_lit_finder_t *lit, bool neg, bool count_nr,
                                       uint64_t *out_recs) {
    int64_t hits = 0;
    uint64_t recs = 0;

    size_t cap = CAWK_IO_CHUNK_SIZE;
    char *buf = (char *)malloc(cap + 1);
    if (buf == nullptr) {
        vm_error(vm, "out of memory");
        return false;
    }
    size_t rem = 0;

    for (;;) {
        if (cap - rem < 4096) {
            size_t ncap = cap * 2;
            char *nb = (char *)realloc(buf, ncap + 1);
            if (nb == nullptr) {
                free(buf);
                vm_error(vm, "out of memory");
                return false;
            }
            buf = nb;
            cap = ncap;
        }
        ssize_t n = read(in->fd, buf + rem, cap - rem);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            free(buf);
            vm_error(vm, "read error: %s", strerror(errno));
            return false;
        }
        if (n == 0) {
            break;
        }
        size_t total = rem + (size_t)n;
        const char *last_nl = cawk_simd_memrchr(buf, '\n', total);
        if (last_nl != nullptr) {
            const char *end = last_nl + 1;
            if (count_nr) {
                recs += (uint64_t)cawk_simd_count_nl(buf, (size_t)(end - buf));
            }
            const char *cur = buf;
            while (cur < end) {
                const char *hit = cawk_simd_find_lit(lit, cur, (size_t)(end - cur));
                if (hit == nullptr) {
                    break;
                }
                hits++;
                const char *after = hit + lit->len;
                const char *nl = cawk_simd_memchr(after, '\n', (size_t)(end - after));
                cur = (nl != nullptr) ? (nl + 1) : end;
            }
            size_t complete = (size_t)(end - buf);
            size_t tail = total - complete;
            if (tail > 0) {
                memmove(buf, end, tail);
            }
            rem = tail;
        } else {
            rem = total;
        }
    }

    if (rem > 0) {
        if (count_nr) {
            recs++;
        }
        if (cawk_simd_find_lit(lit, buf, rem) != nullptr) {
            hits++;
        }
    }

    free(buf);
    if (hits > 0) {
        double cur_v = cawk_val_to_num(&vm->globals[slot]);
        double res_v;
        if (CAWK_UNLIKELY(fabs(cur_v) >= 4500000000000000.0)) {
            double step = neg ? -1.0 : 1.0;
            res_v = cur_v;
            for (int64_t h = 0; h < hits; ++h) {
                res_v += step;
            }
        } else {
            res_v = neg ? (cur_v - (double)hits) : (cur_v + (double)hits);
        }
        cawk_val_release(&vm->globals[slot]);
        vm->globals[slot] = cawk_val_num(res_v);
    }
    *out_recs = recs;
    return true;
}

static bool fast_run_file_st_nr_only(cawk_vm_t *vm, cawk_input_t *in, uint64_t *out_recs) {
    char *buf = (char *)malloc(CAWK_IO_CHUNK_SIZE);
    if (buf == nullptr) {
        vm_error(vm, "out of memory");
        return false;
    }
    uint64_t recs = 0;
    uint64_t total_bytes = 0;
    char last_byte = '\n';
    for (;;) {
        ssize_t n = read(in->fd, buf, CAWK_IO_CHUNK_SIZE);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            free(buf);
            vm_error(vm, "read error: %s", strerror(errno));
            return false;
        }
        if (n == 0) {
            break;
        }
        recs += (uint64_t)cawk_simd_count_nl(buf, (size_t)n);
        last_byte = buf[n - 1];
        total_bytes += (uint64_t)n;
    }
    if (total_bytes > 0 && last_byte != '\n') {
        recs++;
    }
    free(buf);
    *out_recs = recs;
    return true;
}

// Run parallel pread() across up to CAWK_PAR_MAX_THREADS workers for Fast Paths A/B/C/D/E/G/H.
// Returns true if completed cleanly; returns false if aborted (e.g. non-integer float seen)
// so caller can seamlessly run the single-threaded exact IEEE-754 double loop!
static bool fast_try_file_parallel(cawk_vm_t *vm, cawk_input_t *in, const cawk_prog_t *prog,
                                   const cawk_lit_finder_t *lit, uint64_t *out_recs) {
    if (!in->is_reg || in->file_size < CAWK_PAR_MIN_SIZE) {
        return false;
    }

    // For PRED_AGG with NR predicate, fall through to fast ST SIMD loop
    if (prog->fast_kind == CAWK_FAST_PRED_AGG && prog->pred_has_nr) {
        return false;
    }

    // For SUM_FIELD / SUM_NF, require initial global value to be an exact safe integer
    double init_val = 0.0;
    if (prog->fast_kind == CAWK_FAST_SUM_FIELD || prog->fast_kind == CAWK_FAST_SUM_NF) {
        init_val = cawk_val_to_num(&vm->globals[prog->fast_slot]);
        if (!isfinite(init_val) || fabs(init_val) > 1e14 || floor(init_val) != init_val) {
            return false;
        }
    }

    // For PRED_AGG, require all action initial values & const deltas to be safe exact integers
    double pred_init[CAWK_PRED_MAX_ACTS] = {0};
    cawk_buf_t pred_cstr_buf;
    cawk_buf_init(&pred_cstr_buf);
    bool pred_c_is_int = false;
    int64_t pred_c_i64 = 0;
    if (prog->fast_kind == CAWK_FAST_PRED_AGG) {
        for (uint8_t j = 0; j < prog->pred_act_count; ++j) {
            const cawk_pred_act_t *act = &prog->pred_acts[j];
            double iv = cawk_val_to_num(&vm->globals[act->slot]);
            if (!isfinite(iv) || fabs(iv) > 1e14 || floor(iv) != iv) {
                return false;
            }
            if (act->kind == CAWK_PACT_CONST &&
                (!isfinite(act->const_val) || fabs(act->const_val) > 1e14 ||
                 floor(act->const_val) != act->const_val)) {
                return false;
            }
            pred_init[j] = iv;
        }
        if (prog->pred_has_field) {
            double c_dbl = prog->pred_field_val;
            pred_c_is_int = isfinite(c_dbl) && fabs(c_dbl) <= 4.5e15 && floor(c_dbl) == c_dbl;
            pred_c_i64 = pred_c_is_int ? (int64_t)c_dbl : 0;
            const char *convfmt = vm->convfmt_buf.data != nullptr ? vm->convfmt_buf.data : "%.6g";
            cawk_fmt_num(&pred_cstr_buf, c_dbl, convfmt);
        }
    }

    // Quick 1-line probe before spawning threads for SUM_FIELD / ARR_ADD_FIELD:
    // detect exact integer (scale=1), exact 2-decimal fixed-point (scale=100 for ARR_ADD_FIELD),
    // or general float (avoid thread spawn/join overhead and go straight to ST fused double loop).
    uint32_t scale = 1u;
    if (prog->fast_kind == CAWK_FAST_SUM_FIELD || prog->fast_kind == CAWK_FAST_ARR_ADD_FIELD) {
        char probe[512];
        ssize_t pn = pread(in->fd, probe, sizeof(probe) - 1, 0);
        if (pn > 0) {
            const char *nl = cawk_simd_memchr(probe, '\n', (size_t)pn);
            if (nl != nullptr) {
                const char *vs = nullptr;
                const char *ve = nullptr;
                uint32_t val_field =
                    (prog->fast_kind == CAWK_FAST_SUM_FIELD) ? prog->fast_field1 : prog->fast_field2;
                (void)fast_extract_field1(probe, nl + 1, vm->fs_mode, vm->fs_char, val_field, &vs,
                                          &ve);
                int64_t dummy = 0;
                if (!fast_parse_i64(vs, ve, &dummy)) {
                    if (prog->fast_kind == CAWK_FAST_ARR_ADD_FIELD &&
                        fast_parse_i64_scaled100(vs, ve, &dummy)) {
                        scale = 100u;
                    } else {
                        cawk_buf_destroy(&pred_cstr_buf);
                        return false;
                    }
                }
            }
        }
    }

    uint32_t nthreads = fast_choose_threads(in->file_size);
    if (nthreads <= 1) {
        cawk_buf_destroy(&pred_cstr_buf);
        return false;
    }

    uint64_t splits[CAWK_PAR_MAX_THREADS + 1];
    if (prog->fast_kind == CAWK_FAST_NR_ONLY || prog->fast_kind == CAWK_FAST_SUM_NF) {
        // Counting '\n' / word-transitions does not need line-aligned splits — zero extra probes!
        splits[0] = 0;
        for (uint32_t t = 1; t < nthreads; ++t) {
            splits[t] = (in->file_size * (uint64_t)t) / (uint64_t)nthreads;
        }
        splits[nthreads] = in->file_size;
    } else {
        fast_compute_splits(in->fd, in->file_size, nthreads, splits);
    }

    _Atomic bool abort_par = false;
    void *wraw = nullptr;
    if (posix_memalign(&wraw, CAWK_CACHE_LINE, (size_t)nthreads * sizeof(fast_worker_t)) != 0 ||
        wraw == nullptr) {
        cawk_buf_destroy(&pred_cstr_buf);
        return false;
    }
    fast_worker_t *workers = (fast_worker_t *)wraw;
    pthread_t tids[CAWK_PAR_MAX_THREADS];
    memset(workers, 0, (size_t)nthreads * sizeof(fast_worker_t));

    bool needs_map =
        (prog->fast_kind == CAWK_FAST_ARR_INC_FIELD || prog->fast_kind == CAWK_FAST_ARR_ADD_FIELD);

    for (uint32_t t = 0; t < nthreads; ++t) {
        workers[t].fd = in->fd;
        workers[t].start_off = splits[t];
        workers[t].end_off = splits[t + 1];
        workers[t].kind = prog->fast_kind;
        workers[t].fs_mode = vm->fs_mode;
        workers[t].fs_char = vm->fs_char;
        workers[t].neg = prog->fast_neg;
        workers[t].count_nr = prog->end_uses_nr;
        workers[t].k = prog->fast_field1;
        workers[t].m = prog->fast_field2;
        workers[t].scale = scale;
        workers[t].lit = lit;
        workers[t].prog = prog;
        workers[t].pred_c_is_int = pred_c_is_int;
        workers[t].pred_c_i64 = pred_c_i64;
        workers[t].pred_c_str = pred_cstr_buf.data != nullptr ? pred_cstr_buf.data : "";
        workers[t].pred_c_str_len = pred_cstr_buf.len;
        workers[t].abort_par = &abort_par;
        if (needs_map) {
            fast_int_map_init(&workers[t].int_map);
        }
    }

    // Spawn workers 1..nthreads-1; main thread executes worker 0
    uint32_t spawned = 0;
    for (uint32_t t = 1; t < nthreads; ++t) {
        if (pthread_create(&tids[t], nullptr, fast_worker_main, &workers[t]) != 0) {
            atomic_store_explicit(&abort_par, true, memory_order_seq_cst);
            break;
        }
        spawned++;
    }

    if (!atomic_load_explicit(&abort_par, memory_order_seq_cst)) {
        (void)fast_worker_main(&workers[0]);
    }

    for (uint32_t t = 1; t <= spawned; ++t) {
        (void)pthread_join(tids[t], nullptr);
    }

    bool failed = atomic_load_explicit(&abort_par, memory_order_seq_cst);
    for (uint32_t t = 0; t < nthreads; ++t) {
        if (workers[t].io_error) {
            failed = true;
        }
    }

    if (failed) {
        if (needs_map) {
            for (uint32_t t = 0; t < nthreads; ++t) {
                fast_int_map_destroy(&workers[t].int_map);
            }
        }
        free(workers);
        cawk_buf_destroy(&pred_cstr_buf);
        return false;
    }

    // Combine thread-local results (100% bit-exact!)
    uint64_t total_recs = 0;
    if (prog->fast_kind == CAWK_FAST_NR_ONLY) {
        for (uint32_t t = 0; t < nthreads; ++t) {
            total_recs += workers[t].recs;
        }
        // Check last byte of file for missing trailing newline
        char last_ch = '\n';
        if (in->file_size > 0 &&
            pread(in->fd, &last_ch, 1, (off_t)(in->file_size - 1)) == 1 && last_ch != '\n') {
            total_recs++;
        }
    } else if (prog->fast_kind == CAWK_FAST_SUM_NF) {
        uint64_t total_nf = 0;
        for (uint32_t t = 0; t < nthreads; ++t) {
            total_recs += workers[t].recs;
            total_nf += (uint64_t)workers[t].int_sum;
        }
        char last_ch = '\n';
        if (in->file_size > 0 &&
            pread(in->fd, &last_ch, 1, (off_t)(in->file_size - 1)) == 1 && last_ch != '\n') {
            total_recs++;
        }
        if (total_recs > 0) {
            double next_val = prog->fast_neg ? (init_val - (double)total_nf)
                                             : (init_val + (double)total_nf);
            cawk_val_release(&vm->globals[prog->fast_slot]);
            vm->globals[prog->fast_slot] = cawk_val_num(next_val);
        }
    } else if (prog->fast_kind == CAWK_FAST_SUM_FIELD) {
        int64_t total_sum = 0;
        for (uint32_t t = 0; t < nthreads; ++t) {
            total_recs += workers[t].recs;
            if (ckd_add(&total_sum, total_sum, workers[t].int_sum) ||
                total_sum > 4500000000000000LL || total_sum < -4500000000000000LL) {
                free(workers);
                cawk_buf_destroy(&pred_cstr_buf);
                return false; // Overflowed exact-double int range -> ST fallback
            }
        }
        if (total_recs > 0) {
            double next_val = prog->fast_neg ? (init_val - (double)total_sum)
                                             : (init_val + (double)total_sum);
            cawk_val_release(&vm->globals[prog->fast_slot]);
            vm->globals[prog->fast_slot] = cawk_val_num(next_val);
        }
    } else if (prog->fast_kind == CAWK_FAST_PRED_AGG) {
        uint64_t total_hits = 0;
        int64_t total_acc[CAWK_PRED_MAX_ACTS] = {0};
        for (uint32_t t = 0; t < nthreads; ++t) {
            total_recs += workers[t].recs;
            total_hits += workers[t].pred_hits;
            for (uint8_t j = 0; j < prog->pred_act_count; ++j) {
                if (ckd_add(&total_acc[j], total_acc[j], workers[t].pred_acc[j]) ||
                    total_acc[j] > 4500000000000000LL || total_acc[j] < -4500000000000000LL) {
                    free(workers);
                    cawk_buf_destroy(&pred_cstr_buf);
                    return false;
                }
            }
        }
        if (total_hits > 0) {
            for (uint8_t j = 0; j < prog->pred_act_count; ++j) {
                uint16_t s = prog->pred_acts[j].slot;
                cawk_val_release(&vm->globals[s]);
                vm->globals[s] = cawk_val_num(pred_init[j] + (double)total_acc[j]);
            }
        }
    } else if (prog->fast_kind == CAWK_FAST_ARR_INC_FIELD ||
               prog->fast_kind == CAWK_FAST_ARR_ADD_FIELD) {
        // Merge all worker maps into workers[0].int_map BEFORE mutating vm->global_arrays[slot].
        // Checking fast_int_map_add() prevents silent data loss when per-worker totals (< 2e15)
        // sum across workers to > 4.5e15 (or on OOM), cleanly falling back to exact ST double mode.
        bool merge_ok = true;
        total_recs = workers[0].recs;
        for (uint32_t t = 1; t < nthreads; ++t) {
            total_recs += workers[t].recs;
            const fast_int_map_t *wm = &workers[t].int_map;
            if (merge_ok) {
                for (uint32_t i = 0; i < wm->cap; ++i) {
                    if (wm->slots[i].key != nullptr) {
                        if (CAWK_UNLIKELY(!fast_int_map_add(&workers[0].int_map, wm->slots[i].key,
                                                            wm->slots[i].klen,
                                                            wm->slots[i].val))) {
                            merge_ok = false;
                            break;
                        }
                    }
                }
            }
            fast_int_map_destroy(&workers[t].int_map);
        }
        if (!merge_ok) {
            fast_int_map_destroy(&workers[0].int_map);
            free(workers);
            cawk_buf_destroy(&pred_cstr_buf);
            return false;
        }
        vm->global_is_arr[prog->fast_slot] = 1;
        cawk_array_t *dst = &vm->global_arrays[prog->fast_slot];
        fast_merge_int_map_into_awk(dst, &workers[0].int_map, scale);
        fast_int_map_destroy(&workers[0].int_map);
    } else if (prog->fast_kind == CAWK_FAST_LIT_COUNT) {
        int64_t total_hits = 0;
        for (uint32_t t = 0; t < nthreads; ++t) {
            total_recs += workers[t].recs;
            total_hits += workers[t].int_sum;
        }
        if (total_hits > 0) {
            double cur_v = cawk_val_to_num(&vm->globals[prog->fast_slot]);
            double res_v;
            if (CAWK_UNLIKELY(fabs(cur_v) >= 4500000000000000.0)) {
                double step = prog->fast_neg ? -1.0 : 1.0;
                res_v = cur_v;
                for (int64_t h = 0; h < total_hits; ++h) {
                    res_v += step;
                }
            } else {
                res_v = prog->fast_neg ? (cur_v - (double)total_hits)
                                       : (cur_v + (double)total_hits);
            }
            cawk_val_release(&vm->globals[prog->fast_slot]);
            vm->globals[prog->fast_slot] = cawk_val_num(res_v);
        }
    }

    free(workers);
    cawk_buf_destroy(&pred_cstr_buf);
    if (!in->close_fd) {
        (void)lseek(in->fd, (off_t)in->file_size, SEEK_SET);
    }
    *out_recs = total_recs;
    return true;
}

static bool fast_fs_supported(const cawk_vm_t *vm, cawk_fast_kind_t kind) {
    if (kind == CAWK_FAST_NR_ONLY || kind == CAWK_FAST_LIT_COUNT) {
        return true;
    }
    if (vm->fs_mode == FS_MODE_SPACE) {
        return true;
    }
    if (vm->fs_mode == FS_MODE_SINGLE && vm->fs_char != '\n') {
        return true;
    }
    return false;
}

// Fast Paths A, B, C, D, E, G, H driver over all input files
static bool vm_try_run_fused_fast(cawk_vm_t *vm) {
    const cawk_prog_t *prog = vm->prog;
    const cawk_fast_kind_t kind = prog->fast_kind;
    if (vm->cfg->csv_mode || kind == CAWK_FAST_NONE || kind == CAWK_FAST_LIT_FILTER) {
        return false;
    }
    if (vm->rs_mode != RS_MODE_NEWLINE || vm->cur_in != nullptr) {
        return false;
    }
    if (!fast_fs_supported(vm, kind)) {
        return false;
    }

    // Soundness checks for scalar target slots (must not already be arrays) & special initial values
    if (kind == CAWK_FAST_SUM_FIELD || kind == CAWK_FAST_LIT_COUNT || kind == CAWK_FAST_SUM_NF) {
        if (vm->global_is_arr[prog->fast_slot]) {
            return false;
        }
        if (kind == CAWK_FAST_SUM_NF) {
            double iv = cawk_val_to_num(&vm->globals[prog->fast_slot]);
            if (!isfinite(iv) || fabs(iv) > 1e14 || floor(iv) != iv) {
                return false;
            }
        }
    } else if (kind == CAWK_FAST_PRED_AGG) {
        for (uint8_t j = 0; j < prog->pred_act_count; ++j) {
            if (vm->global_is_arr[prog->pred_acts[j].slot]) {
                return false;
            }
        }
        if (prog->pred_has_nr) {
            double nr0 = cawk_val_to_num(&vm->globals[CAWK_SLOT_NR]);
            if (!isfinite(nr0) || nr0 < 0.0 || nr0 > 4.5e15 || floor(nr0) != nr0) {
                return false;
            }
        }
    }

    const cawk_lit_finder_t *lit = nullptr;
    if (kind == CAWK_FAST_LIT_COUNT) {
        if (!cawk_regex_is_literal(prog->regexes[prog->fast_regex_idx], &lit) || lit == nullptr) {
            return false;
        }
    } else if (kind == CAWK_FAST_PRED_AGG && prog->pred_has_lit) {
        if (!cawk_regex_is_literal(prog->regexes[prog->pred_lit_regex_idx], &lit) ||
            lit == nullptr) {
            return false;
        }
    }

    while (vm_open_next_main_input(vm)) {
        // Re-check RS/FS in case a VAR=val operand between files changed them!
        if (vm->rs_mode != RS_MODE_NEWLINE || !fast_fs_supported(vm, kind)) {
            return false; // Fall through into generic record loop with cur_in still open!
        }

        cawk_input_t *in = vm->cur_in;
        uint64_t recs = 0;

        if (!in->eof) {
            if (!fast_try_file_parallel(vm, in, prog, lit, &recs)) {
                if (in->is_reg) {
                    (void)lseek(in->fd, 0, SEEK_SET);
                }
                bool ok = false;
                if (kind == CAWK_FAST_NR_ONLY) {
                    ok = fast_run_file_st_nr_only(vm, in, &recs);
                } else if (kind == CAWK_FAST_SUM_FIELD) {
                    ok = fast_run_file_st_sum(vm, in, prog->fast_slot, prog->fast_field1,
                                              prog->fast_neg, &recs);
                } else if (kind == CAWK_FAST_ARR_INC_FIELD) {
                    ok = fast_run_file_st_arr_inc(vm, in, prog->fast_slot, prog->fast_field1,
                                                  prog->fast_neg, &recs);
                } else if (kind == CAWK_FAST_ARR_ADD_FIELD) {
                    ok = fast_run_file_st_arr_add(vm, in, prog->fast_slot, prog->fast_field1,
                                                  prog->fast_field2, prog->fast_neg, &recs);
                } else if (kind == CAWK_FAST_LIT_COUNT) {
                    ok = fast_run_file_st_lit_count(vm, in, prog->fast_slot, lit, prog->fast_neg,
                                                    prog->end_uses_nr, &recs);
                } else if (kind == CAWK_FAST_SUM_NF) {
                    ok = fast_run_file_st_sum_nf(vm, in, prog->fast_slot, prog->fast_neg, &recs);
                } else if (kind == CAWK_FAST_PRED_AGG) {
                    uint64_t start_nr = vm_double_to_u64(cawk_val_to_num(&vm->globals[CAWK_SLOT_NR]));
                    ok = fast_run_file_st_pred_agg(vm, in, prog, lit, start_nr, &recs);
                }
                if (!ok) {
                    (void)cawk_input_close(vm->cur_in);
                    vm->cur_in = nullptr;
                    return true;
                }
            }
        }

        (void)cawk_input_close(vm->cur_in);
        vm->cur_in = nullptr;
        fast_add_nr_fnr(vm, recs);

        if (vm->had_error) {
            break;
        }
    }

    return true;
}

// ============================================================================
// Parallel Ordered Bounded-Ring Literal Filter (/pat/ & !/pat/ default print)
// ============================================================================

typedef struct {
    alignas(CAWK_CACHE_LINE) char *out_buf;
    size_t out_cap;
    size_t out_len;
    uint64_t recs;
    bool ready;
    bool io_error;
} filter_slot_t;

typedef struct {
    alignas(CAWK_CACHE_LINE) pthread_mutex_t mu;
    pthread_cond_t cv_free;
    pthread_cond_t cv_ready;

    int fd;
    uint64_t file_size;
    const cawk_lit_finder_t *lit;
    bool neg;
    bool need_nr;

    uint64_t cur_off;
    uint64_t next_seq;
    uint64_t write_seq;
    uint32_t active_workers;
    uint32_t waiters;
    _Atomic bool failed;

    filter_slot_t *slots;
} filter_ring_t;

static bool filter_pread_all(int fd, char *dst, size_t len, uint64_t off) {
    size_t done = 0;
    while (done < len) {
        ssize_t n = pread(fd, dst + done, len - done, (off_t)(off + done));
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        if (n == 0) {
            return false;
        }
        done += (size_t)n;
    }
    return true;
}

static bool filter_write_all_stdout(const char *p, size_t len) {
    size_t rem = len;
    while (rem > 0) {
        ssize_t w = write(STDOUT_FILENO, p, rem);
        if (w < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        p += (size_t)w;
        rem -= (size_t)w;
    }
    return true;
}

static bool filter_slot_ensure(filter_slot_t *slot, size_t need) {
    if (CAWK_LIKELY(need <= slot->out_cap)) {
        return true;
    }
    size_t ncap = slot->out_cap == 0 ? 65536 : slot->out_cap;
    while (ncap < need) {
        ncap *= 2;
    }
    char *ob = (char *)realloc(slot->out_buf, ncap);
    if (CAWK_UNLIKELY(ob == nullptr)) {
        return false;
    }
    slot->out_buf = ob;
    slot->out_cap = ncap;
    return true;
}

static void *fast_filter_worker_main(void *arg) {
    filter_ring_t *r = (filter_ring_t *)arg;
    fast_set_worker_qos();

    size_t in_cap = CAWK_FILTER_CHUNK + 4096;
    char *in_buf = (char *)malloc(in_cap);
    if (in_buf == nullptr) {
        pthread_mutex_lock(&r->mu);
        atomic_store_explicit(&r->failed, true, memory_order_seq_cst);
        r->active_workers--;
        pthread_cond_broadcast(&r->cv_free);
        pthread_cond_broadcast(&r->cv_ready);
        pthread_mutex_unlock(&r->mu);
        return nullptr;
    }

    const cawk_lit_finder_t *lit = r->lit;
    const bool neg = r->neg;
    const bool need_nr = r->need_nr;

    for (;;) {
        uint64_t seq = 0;
        uint64_t start_off = 0;
        uint64_t end_off = 0;

        pthread_mutex_lock(&r->mu);
        while (!atomic_load_explicit(&r->failed, memory_order_seq_cst) &&
               r->cur_off < r->file_size && (r->next_seq - r->write_seq) >= CAWK_FILTER_SLOTS) {
            r->waiters++;
            pthread_cond_wait(&r->cv_free, &r->mu);
            r->waiters--;
        }
        if (atomic_load_explicit(&r->failed, memory_order_seq_cst) || r->cur_off >= r->file_size) {
            r->active_workers--;
            if (r->active_workers == 0) {
                pthread_cond_broadcast(&r->cv_ready);
            }
            pthread_mutex_unlock(&r->mu);
            break;
        }

        seq = r->next_seq++;
        start_off = r->cur_off;
        uint64_t pos = start_off + CAWK_FILTER_CHUNK;
        if (pos >= r->file_size) {
            end_off = r->file_size;
        } else {
            char probe[4096];
            bool probe_err = false;
            while (pos < r->file_size) {
                size_t want = sizeof(probe);
                if (r->file_size - pos < want) {
                    want = (size_t)(r->file_size - pos);
                }
                ssize_t n = pread(r->fd, probe, want, (off_t)pos);
                if (n < 0) {
                    if (errno == EINTR) {
                        continue;
                    }
                    probe_err = true;
                    break;
                }
                if (n == 0) {
                    pos = r->file_size;
                    break;
                }
                const char *nl = cawk_simd_memchr(probe, '\n', (size_t)n);
                if (nl != nullptr) {
                    pos += (uint64_t)(nl - probe) + 1ULL;
                    break;
                }
                pos += (uint64_t)n;
            }
            if (probe_err) {
                atomic_store_explicit(&r->failed, true, memory_order_seq_cst);
                r->active_workers--;
                pthread_cond_broadcast(&r->cv_free);
                pthread_cond_broadcast(&r->cv_ready);
                pthread_mutex_unlock(&r->mu);
                break;
            }
            end_off = pos;
        }
        r->cur_off = end_off;
        pthread_mutex_unlock(&r->mu);

        size_t chunk_len = (size_t)(end_off - start_off);
        filter_slot_t *slot = &r->slots[seq & (CAWK_FILTER_SLOTS - 1u)];
        bool ok = true;

        if (chunk_len > in_cap) {
            char *nb = (char *)realloc(in_buf, chunk_len);
            if (nb == nullptr) {
                ok = false;
            } else {
                in_buf = nb;
                in_cap = chunk_len;
            }
        }
        if (ok && !filter_pread_all(r->fd, in_buf, chunk_len, start_off)) {
            ok = false;
        }

        size_t out_len = 0;
        uint64_t recs = 0;
        if (ok && chunk_len > 0) {
            const char *chunk_end = in_buf + chunk_len;
            if (need_nr) {
                recs = (uint64_t)cawk_simd_count_nl(in_buf, chunk_len);
                if (chunk_end[-1] != '\n') {
                    recs++;
                }
            }
            if (!neg) {
                const char *cur = in_buf;
                while (cur < chunk_end) {
                    const char *hit = cawk_simd_find_lit(lit, cur, (size_t)(chunk_end - cur));
                    if (hit == nullptr) {
                        break;
                    }
                    const char *prev_nl = cawk_simd_memrchr(cur, '\n', (size_t)(hit - cur));
                    const char *line_start = (prev_nl != nullptr) ? (prev_nl + 1) : cur;
                    const char *after = hit + lit->len;
                    const char *nl = cawk_simd_memchr(after, '\n', (size_t)(chunk_end - after));
                    if (nl != nullptr) {
                        size_t nbytes = (size_t)((nl + 1) - line_start);
                        if (CAWK_UNLIKELY(!filter_slot_ensure(slot, out_len + nbytes))) {
                            ok = false;
                            break;
                        }
                        memcpy(slot->out_buf + out_len, line_start, nbytes);
                        out_len += nbytes;
                        cur = nl + 1;
                    } else {
                        size_t nbytes = (size_t)(chunk_end - line_start);
                        if (CAWK_UNLIKELY(!filter_slot_ensure(slot, out_len + nbytes + 1))) {
                            ok = false;
                            break;
                        }
                        memcpy(slot->out_buf + out_len, line_start, nbytes);
                        out_len += nbytes;
                        slot->out_buf[out_len++] = '\n';
                        cur = chunk_end;
                    }
                }
            } else {
                const char *cur = in_buf;
                const char *emit_from = in_buf;
                while (cur < chunk_end) {
                    const char *hit = cawk_simd_find_lit(lit, cur, (size_t)(chunk_end - cur));
                    if (hit == nullptr) {
                        break;
                    }
                    const char *prev_nl = cawk_simd_memrchr(cur, '\n', (size_t)(hit - cur));
                    const char *line_start = (prev_nl != nullptr) ? (prev_nl + 1) : cur;
                    if (line_start > emit_from) {
                        size_t span = (size_t)(line_start - emit_from);
                        if (CAWK_UNLIKELY(!filter_slot_ensure(slot, out_len + span))) {
                            ok = false;
                            break;
                        }
                        memcpy(slot->out_buf + out_len, emit_from, span);
                        out_len += span;
                    }
                    const char *after = hit + lit->len;
                    const char *nl = cawk_simd_memchr(after, '\n', (size_t)(chunk_end - after));
                    cur = (nl != nullptr) ? (nl + 1) : chunk_end;
                    emit_from = cur;
                }
                if (ok && emit_from < chunk_end) {
                    size_t span = (size_t)(chunk_end - emit_from);
                    size_t extra = (chunk_end[-1] != '\n') ? 1 : 0;
                    if (CAWK_UNLIKELY(!filter_slot_ensure(slot, out_len + span + extra))) {
                        ok = false;
                    } else {
                        memcpy(slot->out_buf + out_len, emit_from, span);
                        out_len += span;
                        if (extra) {
                            slot->out_buf[out_len++] = '\n';
                        }
                    }
                }
            }
        }

        pthread_mutex_lock(&r->mu);
        if (!ok) {
            slot->io_error = true;
            atomic_store_explicit(&r->failed, true, memory_order_seq_cst);
            pthread_cond_broadcast(&r->cv_free);
            pthread_cond_broadcast(&r->cv_ready);
            r->active_workers--;
            pthread_mutex_unlock(&r->mu);
            break;
        }
        slot->out_len = out_len;
        slot->recs = recs;
        slot->ready = true;
        pthread_cond_signal(&r->cv_ready);
        pthread_mutex_unlock(&r->mu);
    }

    free(in_buf);
    return nullptr;
}

static bool fast_try_lit_filter_parallel(cawk_vm_t *vm, cawk_input_t *in,
                                         const cawk_lit_finder_t *lit, bool neg, bool need_nr,
                                         uint64_t *out_recs) {
    if (!in->is_reg || in->file_size < CAWK_PAR_MIN_SIZE) {
        return false;
    }
    uint32_t nthreads = fast_choose_threads(in->file_size);
    if (nthreads <= 1u) {
        return false;
    }

    // Flush any prior buffered stdout (e.g. BEGIN output or earlier file) before direct writes
    vm_out_flush(vm);
    if (vm->had_error) {
        return true;
    }

    void *rraw = nullptr;
    void *sraw = nullptr;
    if (posix_memalign(&rraw, CAWK_CACHE_LINE, sizeof(filter_ring_t)) != 0 || rraw == nullptr) {
        return false;
    }
    if (posix_memalign(&sraw, CAWK_CACHE_LINE, CAWK_FILTER_SLOTS * sizeof(filter_slot_t)) != 0 ||
        sraw == nullptr) {
        free(rraw);
        return false;
    }

    filter_ring_t *ring = (filter_ring_t *)rraw;
    filter_slot_t *slots = (filter_slot_t *)sraw;
    memset(ring, 0, sizeof(*ring));
    memset(slots, 0, CAWK_FILTER_SLOTS * sizeof(filter_slot_t));

    if (pthread_mutex_init(&ring->mu, nullptr) != 0) {
        free(slots);
        free(ring);
        return false;
    }
    if (pthread_cond_init(&ring->cv_free, nullptr) != 0) {
        pthread_mutex_destroy(&ring->mu);
        free(slots);
        free(ring);
        return false;
    }
    if (pthread_cond_init(&ring->cv_ready, nullptr) != 0) {
        pthread_cond_destroy(&ring->cv_free);
        pthread_mutex_destroy(&ring->mu);
        free(slots);
        free(ring);
        return false;
    }

    ring->fd = in->fd;
    ring->file_size = in->file_size;
    ring->lit = lit;
    ring->neg = neg;
    ring->need_nr = need_nr;
    ring->slots = slots;
    ring->active_workers = nthreads;
    atomic_init(&ring->failed, false);

    pthread_t tids[CAWK_PAR_MAX_THREADS];
    uint32_t spawned = 0;
    for (uint32_t t = 0; t < nthreads; ++t) {
        if (pthread_create(&tids[t], nullptr, fast_filter_worker_main, ring) != 0) {
            pthread_mutex_lock(&ring->mu);
            ring->active_workers -= (nthreads - t);
            if (t == 0) {
                atomic_store_explicit(&ring->failed, true, memory_order_seq_cst);
            }
            if (ring->active_workers == 0) {
                pthread_cond_broadcast(&ring->cv_ready);
            }
            pthread_mutex_unlock(&ring->mu);
            break;
        }
        spawned++;
    }

    if (spawned == 0) {
        pthread_cond_destroy(&ring->cv_ready);
        pthread_cond_destroy(&ring->cv_free);
        pthread_mutex_destroy(&ring->mu);
        free(slots);
        free(ring);
        return false;
    }

    // Main thread acts as the dedicated ordered writer (overlaps write() with parallel pread+SIMD)
    uint64_t total_recs = 0;
    bool write_err = false;
    for (;;) {
        pthread_mutex_lock(&ring->mu);
        uint32_t widx = (uint32_t)(ring->write_seq & (CAWK_FILTER_SLOTS - 1u));
        while (!slots[widx].ready &&
               !atomic_load_explicit(&ring->failed, memory_order_seq_cst) &&
               !(ring->write_seq == ring->next_seq && ring->active_workers == 0)) {
            ring->waiters++;
            pthread_cond_wait(&ring->cv_ready, &ring->mu);
            ring->waiters--;
        }
        if (atomic_load_explicit(&ring->failed, memory_order_seq_cst)) {
            pthread_mutex_unlock(&ring->mu);
            break;
        }
        if (!slots[widx].ready && ring->write_seq == ring->next_seq && ring->active_workers == 0) {
            pthread_mutex_unlock(&ring->mu);
            break;
        }
        const char *wbuf = slots[widx].out_buf;
        size_t wlen = slots[widx].out_len;
        uint64_t wrecs = slots[widx].recs;
        pthread_mutex_unlock(&ring->mu);

        if (wlen > 0 && !filter_write_all_stdout(wbuf, wlen)) {
            write_err = true;
            pthread_mutex_lock(&ring->mu);
            atomic_store_explicit(&ring->failed, true, memory_order_seq_cst);
            pthread_cond_broadcast(&ring->cv_free);
            pthread_mutex_unlock(&ring->mu);
            break;
        }
        total_recs += wrecs;

        pthread_mutex_lock(&ring->mu);
        slots[widx].ready = false;
        ring->write_seq++;
        pthread_cond_broadcast(&ring->cv_free);
        pthread_mutex_unlock(&ring->mu);
    }

    for (uint32_t t = 0; t < spawned; ++t) {
        (void)pthread_join(tids[t], nullptr);
    }

    bool ring_failed = atomic_load_explicit(&ring->failed, memory_order_seq_cst);
    for (uint32_t i = 0; i < CAWK_FILTER_SLOTS; ++i) {
        free(slots[i].out_buf);
    }
    pthread_cond_destroy(&ring->cv_ready);
    pthread_cond_destroy(&ring->cv_free);
    pthread_mutex_destroy(&ring->mu);
    free(slots);
    free(ring);

    if (write_err) {
        vm->had_error = true;
        vm->exit_code = 2;
        return true;
    }
    if (ring_failed) {
        vm_error(vm, "read error during parallel filter");
        return true;
    }
    if (!in->close_fd) {
        (void)lseek(in->fd, (off_t)in->file_size, SEEK_SET);
    }
    *out_recs = total_recs;
    return true;
}

// Fast Path F: /literal/ or !/literal/ { default print or general_action }
// Uses parallel bounded-ring pread() for default-print on large regular files, and
// 256 KiB whole-chunk SIMD literal jump for small files / stdin / general actions.
// Returns true if finished all input; returns false if RS mutated mid-stream (caller resumes generic loop).
static bool vm_try_run_lit_filter_fast(cawk_vm_t *vm) {
    const cawk_prog_t *prog = vm->prog;
    if (vm->cfg->csv_mode || prog->fast_kind != CAWK_FAST_LIT_FILTER ||
        vm->rs_mode != RS_MODE_NEWLINE || vm->cur_in != nullptr) {
        return false;
    }
    const cawk_lit_finder_t *lit = nullptr;
    if (!cawk_regex_is_literal(prog->regexes[prog->fast_regex_idx], &lit) || lit == nullptr) {
        return false;
    }

    const bool neg = prog->fast_neg;
    const bool need_nr = prog->main_uses_nr || prog->end_uses_nr;
    vm->section = VM_SEC_MAIN;

    while (!vm->exiting && !vm->had_error && vm_open_next_main_input(vm)) {
        if (vm->rs_mode != RS_MODE_NEWLINE) {
            return false; // VAR=val changed RS; resume in generic loop with cur_in open
        }
        cawk_input_t *in = vm->cur_in;
        const bool fast_raw_print = prog->fast_lit_print_only && vm->ors_buf.len == 1 &&
                                    vm->ors_buf.data != nullptr && vm->ors_buf.data[0] == '\n' &&
                                    vm->steps_left == 0;

        // Parallel bounded-ring fast path for large regular files with default print & ORS="\n"
        if (fast_raw_print && !in->eof) {
            uint64_t par_recs = 0;
            if (fast_try_lit_filter_parallel(vm, in, lit, neg, need_nr, &par_recs)) {
                (void)cawk_input_close(vm->cur_in);
                vm->cur_in = nullptr;
                if (!vm->had_error && need_nr) {
                    fast_add_nr_fnr(vm, par_recs);
                }
                continue;
            }
        }

        bool nextfile = false;

        while (!vm->exiting && !vm->had_error && !nextfile) {
            size_t rem = in->buf_end - in->buf_start;
            if (rem == 0) {
                if (in->eof) {
                    break;
                }
                ssize_t got = cawk_input_fill(in);
                if (got < 0) {
                    vm_error(vm, "read error: %s", strerror(errno));
                    break;
                }
                if (got == 0) {
                    break;
                }
                rem = in->buf_end - in->buf_start;
            }

            char *chunk_start = in->buf + in->buf_start;
            const char *last_nl = cawk_simd_memrchr(chunk_start, '\n', rem);
            char *chunk_end = nullptr;
            if (last_nl != nullptr) {
                chunk_end = (char *)(uintptr_t)(last_nl + 1);
            } else if (!in->eof) {
                ssize_t got = cawk_input_fill(in);
                if (got < 0) {
                    vm_error(vm, "read error: %s", strerror(errno));
                    break;
                }
                continue;
            } else {
                chunk_end = chunk_start + rem;
            }

            if (fast_raw_print) {
                if (need_nr) {
                    uint64_t lines = (uint64_t)cawk_simd_count_nl(
                        chunk_start, (size_t)(chunk_end - chunk_start));
                    if (chunk_end > chunk_start && chunk_end[-1] != '\n') {
                        lines++;
                    }
                    if (lines > 0) {
                        double nr = cawk_val_to_num(&vm->globals[CAWK_SLOT_NR]) + (double)lines;
                        cawk_val_release(&vm->globals[CAWK_SLOT_NR]);
                        vm->globals[CAWK_SLOT_NR] = cawk_val_num(nr);
                        double fnr = cawk_val_to_num(&vm->globals[CAWK_SLOT_FNR]) + (double)lines;
                        cawk_val_release(&vm->globals[CAWK_SLOT_FNR]);
                        vm->globals[CAWK_SLOT_FNR] = cawk_val_num(fnr);
                    }
                }
                if (!neg) {
                    const char *cur = chunk_start;
                    while (cur < chunk_end) {
                        const char *hit = cawk_simd_find_lit(lit, cur, (size_t)(chunk_end - cur));
                        if (hit == nullptr) {
                            break;
                        }
                        const char *prev_nl = cawk_simd_memrchr(cur, '\n', (size_t)(hit - cur));
                        const char *line_start = (prev_nl != nullptr) ? (prev_nl + 1) : cur;
                        const char *after = hit + lit->len;
                        const char *nl = cawk_simd_memchr(after, '\n', (size_t)(chunk_end - after));
                        if (nl != nullptr) {
                            vm_out_write(vm, line_start, (size_t)((nl + 1) - line_start));
                            cur = nl + 1;
                        } else {
                            vm_out_write(vm, line_start, (size_t)(chunk_end - line_start));
                            vm_out_write(vm, "\n", 1);
                            cur = chunk_end;
                        }
                    }
                } else {
                    const char *cur = chunk_start;
                    const char *emit_from = chunk_start;
                    while (cur < chunk_end) {
                        const char *hit = cawk_simd_find_lit(lit, cur, (size_t)(chunk_end - cur));
                        if (hit == nullptr) {
                            break;
                        }
                        const char *prev_nl = cawk_simd_memrchr(cur, '\n', (size_t)(hit - cur));
                        const char *line_start = (prev_nl != nullptr) ? (prev_nl + 1) : cur;
                        if (line_start > emit_from) {
                            vm_out_write(vm, emit_from, (size_t)(line_start - emit_from));
                        }
                        const char *after = hit + lit->len;
                        const char *nl = cawk_simd_memchr(after, '\n', (size_t)(chunk_end - after));
                        cur = (nl != nullptr) ? (nl + 1) : chunk_end;
                        emit_from = cur;
                    }
                    if (emit_from < chunk_end) {
                        vm_out_write(vm, emit_from, (size_t)(chunk_end - emit_from));
                        if (chunk_end[-1] != '\n') {
                            vm_out_write(vm, "\n", 1);
                        }
                    }
                }
                in->buf_start = (size_t)(chunk_end - in->buf);
                continue;
            }

            // General action path (handles both /lit/ and !/lit/)
            const char *cur = chunk_start;
            if (!neg) {
                while (cur < chunk_end) {
                    const char *hit = cawk_simd_find_lit(lit, cur, (size_t)(chunk_end - cur));
                    if (hit == nullptr) {
                        if (need_nr) {
                            uint64_t skipped =
                                (uint64_t)cawk_simd_count_nl(cur, (size_t)(chunk_end - cur));
                            if (chunk_end > cur && chunk_end[-1] != '\n') {
                                skipped++;
                            }
                            if (skipped > 0) {
                                double nr =
                                    cawk_val_to_num(&vm->globals[CAWK_SLOT_NR]) + (double)skipped;
                                cawk_val_release(&vm->globals[CAWK_SLOT_NR]);
                                vm->globals[CAWK_SLOT_NR] = cawk_val_num(nr);
                                double fnr =
                                    cawk_val_to_num(&vm->globals[CAWK_SLOT_FNR]) + (double)skipped;
                                cawk_val_release(&vm->globals[CAWK_SLOT_FNR]);
                                vm->globals[CAWK_SLOT_FNR] = cawk_val_num(fnr);
                            }
                        }
                        cur = chunk_end;
                        break;
                    }

                    const char *prev_nl = cawk_simd_memrchr(cur, '\n', (size_t)(hit - cur));
                    const char *line_start = (prev_nl != nullptr) ? (prev_nl + 1) : cur;
                    const char *after_hit = hit + lit->len;
                    const char *nl =
                        cawk_simd_memchr(after_hit, '\n', (size_t)(chunk_end - after_hit));
                    const char *line_end = (nl != nullptr) ? nl : chunk_end;
                    const char *next_cur = (nl != nullptr) ? (nl + 1) : chunk_end;

                    if (need_nr) {
                        uint64_t skipped =
                            (uint64_t)cawk_simd_count_nl(cur, (size_t)(line_start - cur));
                        uint64_t inc = skipped + 1ULL;
                        if (CAWK_LIKELY(vm->globals[CAWK_SLOT_NR].flags == CAWK_V_NUM)) {
                            vm->globals[CAWK_SLOT_NR].num += (double)inc;
                        } else {
                            double nr = cawk_val_to_num(&vm->globals[CAWK_SLOT_NR]) + (double)inc;
                            cawk_val_release(&vm->globals[CAWK_SLOT_NR]);
                            vm->globals[CAWK_SLOT_NR] = cawk_val_num(nr);
                        }
                        if (CAWK_LIKELY(vm->globals[CAWK_SLOT_FNR].flags == CAWK_V_NUM)) {
                            vm->globals[CAWK_SLOT_FNR].num += (double)inc;
                        } else {
                            double fnr = cawk_val_to_num(&vm->globals[CAWK_SLOT_FNR]) + (double)inc;
                            cawk_val_release(&vm->globals[CAWK_SLOT_FNR]);
                            vm->globals[CAWK_SLOT_FNR] = cawk_val_num(fnr);
                        }
                    }

                    vm_set_record_slice(vm, line_start, (size_t)(line_end - line_start));
                    cur = next_cur;
                    in->buf_start = (size_t)(cur - in->buf);

                    vm_status_t st = vm_exec(vm, prog->fast_action_ip);
                    if (st == VM_RUN_ERROR || st == VM_RUN_EXIT) {
                        break;
                    }
                    if (st == VM_RUN_NEXTFILE) {
                        nextfile = true;
                        break;
                    }
                    if (CAWK_UNLIKELY(vm->rs_mode != RS_MODE_NEWLINE)) {
                        return false;
                    }
                }
            } else {
                while (cur < chunk_end && !vm->exiting && !vm->had_error && !nextfile) {
                    const char *hit = cawk_simd_find_lit(lit, cur, (size_t)(chunk_end - cur));
                    const char *span_end = chunk_end;
                    const char *skip_to = chunk_end;
                    if (hit != nullptr) {
                        const char *prev_nl = cawk_simd_memrchr(cur, '\n', (size_t)(hit - cur));
                        span_end = (prev_nl != nullptr) ? (prev_nl + 1) : cur;
                        const char *after_hit = hit + lit->len;
                        const char *nl =
                            cawk_simd_memchr(after_hit, '\n', (size_t)(chunk_end - after_hit));
                        skip_to = (nl != nullptr) ? (nl + 1) : chunk_end;
                    }
                    const char *lp = cur;
                    while (lp < span_end) {
                        const char *nl = cawk_simd_memchr(lp, '\n', (size_t)(span_end - lp));
                        const char *line_end = (nl != nullptr) ? nl : span_end;
                        const char *next_lp = (nl != nullptr) ? (nl + 1) : span_end;
                        if (need_nr) {
                            if (CAWK_LIKELY(vm->globals[CAWK_SLOT_NR].flags == CAWK_V_NUM)) {
                                vm->globals[CAWK_SLOT_NR].num += 1.0;
                            } else {
                                double nr = cawk_val_to_num(&vm->globals[CAWK_SLOT_NR]) + 1.0;
                                cawk_val_release(&vm->globals[CAWK_SLOT_NR]);
                                vm->globals[CAWK_SLOT_NR] = cawk_val_num(nr);
                            }
                            if (CAWK_LIKELY(vm->globals[CAWK_SLOT_FNR].flags == CAWK_V_NUM)) {
                                vm->globals[CAWK_SLOT_FNR].num += 1.0;
                            } else {
                                double fnr = cawk_val_to_num(&vm->globals[CAWK_SLOT_FNR]) + 1.0;
                                cawk_val_release(&vm->globals[CAWK_SLOT_FNR]);
                                vm->globals[CAWK_SLOT_FNR] = cawk_val_num(fnr);
                            }
                        }
                        vm_set_record_slice(vm, lp, (size_t)(line_end - lp));
                        lp = next_lp;
                        in->buf_start = (size_t)(lp - in->buf);
                        vm_status_t st = vm_exec(vm, prog->fast_action_ip);
                        if (st == VM_RUN_ERROR || st == VM_RUN_EXIT) {
                            break;
                        }
                        if (st == VM_RUN_NEXTFILE) {
                            nextfile = true;
                            break;
                        }
                        if (CAWK_UNLIKELY(vm->rs_mode != RS_MODE_NEWLINE)) {
                            return false;
                        }
                    }
                    if (!vm->exiting && !vm->had_error && !nextfile && hit != nullptr) {
                        // Account for the skipped matching line in NR/FNR
                        if (need_nr) {
                            if (CAWK_LIKELY(vm->globals[CAWK_SLOT_NR].flags == CAWK_V_NUM)) {
                                vm->globals[CAWK_SLOT_NR].num += 1.0;
                            } else {
                                double nr = cawk_val_to_num(&vm->globals[CAWK_SLOT_NR]) + 1.0;
                                cawk_val_release(&vm->globals[CAWK_SLOT_NR]);
                                vm->globals[CAWK_SLOT_NR] = cawk_val_num(nr);
                            }
                            if (CAWK_LIKELY(vm->globals[CAWK_SLOT_FNR].flags == CAWK_V_NUM)) {
                                vm->globals[CAWK_SLOT_FNR].num += 1.0;
                            } else {
                                double fnr = cawk_val_to_num(&vm->globals[CAWK_SLOT_FNR]) + 1.0;
                                cawk_val_release(&vm->globals[CAWK_SLOT_FNR]);
                                vm->globals[CAWK_SLOT_FNR] = cawk_val_num(fnr);
                            }
                        }
                    }
                    cur = skip_to;
                }
            }

            if (!vm->exiting && !vm->had_error && !nextfile) {
                in->buf_start = (size_t)(chunk_end - in->buf);
            }
        }

        if (vm->cur_in != nullptr) {
            vm_save_record_before_close(vm);
            (void)cawk_input_close(vm->cur_in);
            vm->cur_in = nullptr;
        }
    }

    return true;
}

// ============================================================================
// VM Lifecycle & Public Entry Point
// ============================================================================

static bool vm_init(cawk_vm_t *vm, const cawk_prog_t *prog, const cawk_config_t *cfg) {
    memset(vm, 0, sizeof(*vm));
    vm->prog = prog;
    vm->cfg = cfg;
    vm->next_argv_idx = 1;
    vm->steps_left = cfg->step_limit;

    vm->globals = (cawk_val_t *)calloc(prog->global_count, sizeof(cawk_val_t));
    vm->global_arrays = (cawk_array_t *)calloc(prog->global_count, sizeof(cawk_array_t));
    vm->global_is_arr = (uint8_t *)calloc(prog->global_count, sizeof(uint8_t));
    vm->stack = (cawk_val_t *)malloc(CAWK_STACK_CAP * sizeof(cawk_val_t));
    vm->re_cache = cawk_regex_cache_new();

    if (vm->globals == nullptr || vm->global_arrays == nullptr || vm->global_is_arr == nullptr ||
        vm->stack == nullptr || vm->re_cache == nullptr) {
        return false;
    }

    if (prog->func_count > 0) {
        vm->frames = (cawk_frame_t *)malloc(CAWK_MAX_CALL_DEPTH * sizeof(cawk_frame_t));
        vm->locals = (cawk_local_t *)malloc(CAWK_MAX_LOCALS * sizeof(cawk_local_t));
        if (vm->frames == nullptr || vm->locals == nullptr) {
            return false;
        }
    }
    if (prog->range_count > 0) {
        vm->range_active = (uint8_t *)calloc(prog->range_count, sizeof(uint8_t));
        if (vm->range_active == nullptr) {
            return false;
        }
    }

    for (uint32_t i = 0; i < prog->global_count; ++i) {
        cawk_array_init(&vm->global_arrays[i]);
    }

    cawk_buf_init(&vm->ofs_buf);
    cawk_buf_init(&vm->ors_buf);
    cawk_buf_init(&vm->ofmt_buf);
    cawk_buf_init(&vm->convfmt_buf);
    cawk_buf_init(&vm->subsep_buf);
    cawk_buf_init(&vm->tmp1);
    cawk_buf_init(&vm->tmp2);
    cawk_buf_init(&vm->tmp3);
    cawk_buf_init(&vm->fmt_buf);
    cawk_buf_init(&vm->rebuild_buf);
    cawk_buf_init(&vm->csv_buf);

    vm_rng_seed(vm, 1);

    // Initialize default POSIX built-in globals
    vm->globals[CAWK_SLOT_FS] = cawk_val_str_owned(cawk_str_new(" ", 1));
    vm->globals[CAWK_SLOT_RS] = cawk_val_str_owned(cawk_str_new("\n", 1));
    vm->globals[CAWK_SLOT_OFS] = cawk_val_str_owned(cawk_str_new(" ", 1));
    vm->globals[CAWK_SLOT_ORS] = cawk_val_str_owned(cawk_str_new("\n", 1));
    vm->globals[CAWK_SLOT_OFMT] = cawk_val_str_owned(cawk_str_new("%.6g", 4));
    vm->globals[CAWK_SLOT_CONVFMT] = cawk_val_str_owned(cawk_str_new("%.6g", 4));
    vm->globals[CAWK_SLOT_SUBSEP] = cawk_val_str_owned(cawk_str_new("\034", 1));
    vm->globals[CAWK_SLOT_NR] = cawk_val_num(0.0);
    vm->globals[CAWK_SLOT_FNR] = cawk_val_num(0.0);
    vm->globals[CAWK_SLOT_NF] = cawk_val_num(0.0);
    vm->globals[CAWK_SLOT_FILENAME] = cawk_val_str_owned(cawk_str_empty());
    vm->globals[CAWK_SLOT_RSTART] = cawk_val_num(0.0);
    vm->globals[CAWK_SLOT_RLENGTH] = cawk_val_num(0.0);

    vm_buf_set(&vm->ofs_buf, " ", 1);
    vm_buf_set(&vm->ors_buf, "\n", 1);
    vm_buf_set(&vm->ofmt_buf, "%.6g", 4);
    vm_buf_set(&vm->convfmt_buf, "%.6g", 4);
    vm_buf_set(&vm->subsep_buf, "\034", 1);
    vm->fs_mode = FS_MODE_SPACE;
    vm->fs_char = ' ';
    vm->rs_mode = RS_MODE_NEWLINE;
    vm->rs_char = '\n';

    if (cfg->csv_mode) {
        cawk_val_release(&vm->globals[CAWK_SLOT_FS]);
        vm->globals[CAWK_SLOT_FS] = cawk_val_str_owned(cawk_str_new(",", 1));
        vm->fs_mode = FS_MODE_SINGLE;
        vm->fs_char = ',';
    }

    // Populate ARGC / ARGV
    vm->global_is_arr[CAWK_SLOT_ARGV] = 1;
    vm->global_is_arr[CAWK_SLOT_ENVIRON] = 1;
    vm->globals[CAWK_SLOT_ARGC] = cawk_val_num((double)(1 + cfg->operand_count));
    const char *a0 = cfg->argv0 != nullptr ? cfg->argv0 : "cawk";
    cawk_val_t *s0 = cawk_array_get_or_insert(&vm->global_arrays[CAWK_SLOT_ARGV], "0", 1);
    if (s0 != nullptr) {
        *s0 = cawk_val_str_owned(cawk_str_new(a0, strlen(a0)));
    }
    for (size_t i = 0; i < cfg->operand_count; ++i) {
        char kbuf[32];
        int klen = snprintf(kbuf, sizeof(kbuf), "%zu", i + 1);
        cawk_val_t *si =
            cawk_array_get_or_insert(&vm->global_arrays[CAWK_SLOT_ARGV], kbuf, (size_t)klen);
        if (si != nullptr && cfg->operands[i] != nullptr) {
            size_t olen = strlen(cfg->operands[i]);
            cawk_val_t ov = cawk_val_str_owned(cawk_str_new(cfg->operands[i], olen));
            double d = 0.0;
            if (cawk_may_be_numeric(cfg->operands[i], olen) &&
                cawk_str_is_numeric(cfg->operands[i], olen, &d)) {
                ov.flags |= (CAWK_V_STRNUM | CAWK_V_NUM);
                ov.num = d;
            }
            *si = ov;
        }
    }

    // Initial empty $0 (must be initialized BEFORE -F / -v apply vm_before_builtin_store!)
    vm->rec_ptr = "";
    vm->rec_len = 0;
    vm->scan_pos = "";
    vm->scan_end = "";
    vm->fields_complete = true;

    // Apply -F and -v var=val options in exact left-to-right CLI order before BEGIN
    for (size_t i = 0; i < cfg->var_count; ++i) {
        if (cfg->vars[i].name != nullptr && cfg->vars[i].value != nullptr) {
            vm_assign_cli_var(vm, cfg->vars[i].name, strlen(cfg->vars[i].name), cfg->vars[i].value,
                              cfg->vars[i].value_len, false);
        }
    }

    return !vm->had_error;
}

static void vm_destroy(cawk_vm_t *vm) {
    vm_out_flush(vm);
    vm_close_all_redirs(vm);
    free(vm->redirs);

    if (vm->cur_in != nullptr) {
        (void)cawk_input_close(vm->cur_in);
        vm->cur_in = nullptr;
    }

    vm_clear_stack(vm);
    vm_unwind_call_frames(vm);
    free(vm->iters);
    free(vm->frames);
    free(vm->locals);
    free(vm->stack);
    free(vm->range_active);

    vm_release_owned_fields(vm);
    free(vm->fields);
    if (vm->rec_owned != nullptr) {
        cawk_str_release(vm->rec_owned);
    }

    if (vm->globals != nullptr) {
        for (uint32_t i = 0; i < vm->prog->global_count; ++i) {
            cawk_val_release(&vm->globals[i]);
        }
        free(vm->globals);
    }
    if (vm->global_arrays != nullptr) {
        for (uint32_t i = 0; i < vm->prog->global_count; ++i) {
            cawk_array_destroy(&vm->global_arrays[i]);
        }
        free(vm->global_arrays);
    }
    free(vm->global_is_arr);

    cawk_regex_cache_destroy(vm->re_cache);

    cawk_buf_destroy(&vm->ofs_buf);
    cawk_buf_destroy(&vm->ors_buf);
    cawk_buf_destroy(&vm->ofmt_buf);
    cawk_buf_destroy(&vm->convfmt_buf);
    cawk_buf_destroy(&vm->subsep_buf);
    cawk_buf_destroy(&vm->tmp1);
    cawk_buf_destroy(&vm->tmp2);
    cawk_buf_destroy(&vm->tmp3);
    cawk_buf_destroy(&vm->fmt_buf);
    cawk_buf_destroy(&vm->rebuild_buf);
    cawk_buf_destroy(&vm->csv_buf);
}

int cawk_vm_run(const cawk_prog_t *prog, const cawk_config_t *cfg) {
    if (prog == nullptr || cfg == nullptr) {
        return 2;
    }

    void *vm_raw = nullptr;
    if (posix_memalign(&vm_raw, CAWK_CACHE_LINE, sizeof(cawk_vm_t)) != 0 || vm_raw == nullptr) {
        fprintf(stderr, "cawk: out of memory\n");
        return 2;
    }
    cawk_vm_t *vm = (cawk_vm_t *)vm_raw;

    if (!vm_init(vm, prog, cfg)) {
        int rc = vm->exit_code != 0 ? vm->exit_code : 2;
        vm_destroy(vm);
        free(vm);
        return rc;
    }

    // 1. Run BEGIN rules
    if (prog->begin_ip != UINT32_MAX) {
        vm->section = VM_SEC_BEGIN;
        vm_status_t st = vm_exec(vm, prog->begin_ip);
        if (st == VM_RUN_ERROR) {
            goto done;
        }
    }

    // 2. Run main record loop (unless `exit` was called in BEGIN, or program is BEGIN-only!)
    if (!vm->exiting && (prog->main_ip != UINT32_MAX || prog->end_ip != UINT32_MAX)) {
        bool handled = false;
        if (!cfg->csv_mode) {
            if (prog->fast_kind == CAWK_FAST_LIT_FILTER) {
                handled = vm_try_run_lit_filter_fast(vm);
            } else if (prog->fast_kind != CAWK_FAST_NONE) {
                handled = vm_try_run_fused_fast(vm);
            }
        }

        if (!handled) {
            vm->section = VM_SEC_MAIN;
            const char *rptr = nullptr;
            size_t rlen = 0;
            while (!vm->exiting && !vm->had_error) {
                if (CAWK_UNLIKELY(vm->steps_left > 0 && --vm->steps_left == 0)) {
                    vm_error(vm, "execution step limit exceeded");
                    break;
                }
                int got = vm_read_next_main_record(vm, &rptr, &rlen);
                if (got <= 0) {
                    break;
                }
                vm_set_record_slice(vm, rptr, rlen);
                if (prog->main_ip != UINT32_MAX) {
                    vm_status_t st = vm_exec(vm, prog->main_ip);
                    if (st == VM_RUN_ERROR || st == VM_RUN_EXIT) {
                        break;
                    }
                    if (st == VM_RUN_NEXTFILE) {
                        if (vm->cur_in != nullptr) {
                            vm_save_record_before_close(vm);
                            (void)cawk_input_close(vm->cur_in);
                            vm->cur_in = nullptr;
                        }
                    }
                }
            }
            // If `exit` broke out while cur_in is still open, preserve $0 before END/close
            if (prog->end_ip != UINT32_MAX && !vm->had_error) {
                vm_save_record_before_close(vm);
            }
        }
    }

    // 3. Run END rules (even if `exit` was called in BEGIN or main rules — exact POSIX AWK!)
    if (prog->end_ip != UINT32_MAX && !vm->had_error) {
        vm->section = VM_SEC_END;
        vm->exiting = false;
        (void)vm_exec(vm, prog->end_ip);
    }

done: {
    vm_out_flush(vm);
    int rc = vm->exit_code;
    vm_destroy(vm);
    free(vm);
    return rc;
}
}
