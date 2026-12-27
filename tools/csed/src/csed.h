#pragma once

#include "common.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

// ============================================================================
// Regex Abstraction (Literal SIMD / Lazy dlopen PCRE2 JIT / POSIX Fallback)
// ============================================================================

#define CSED_MAX_GROUPS 10

typedef struct {
    size_t start;
    size_t end;
    bool valid;
} csed_span_t;

typedef struct {
    csed_span_t groups[CSED_MAX_GROUPS];
    uint32_t ngroups;
} csed_match_t;

typedef struct csed_regex csed_regex_t;
typedef struct csed_re_ctx csed_re_ctx_t;

typedef struct {
    bool extended;
    bool icase;
    bool multiline;
} csed_re_opts_t;

[[nodiscard]] csed_regex_t *csed_regex_compile(const char *pat, size_t pat_len, csed_re_opts_t opts,
                                               char *err_buf, size_t err_cap);
void csed_regex_destroy(csed_regex_t *re);

[[nodiscard]] csed_re_ctx_t *csed_re_ctx_create(const csed_regex_t *re);
void csed_re_ctx_destroy(csed_re_ctx_t *ctx);

[[nodiscard]] bool csed_regex_is_literal(const csed_regex_t *re, const char **lit_out,
                                         size_t *len_out);
[[nodiscard]] bool csed_regex_is_icase(const csed_regex_t *re);
[[nodiscard]] bool csed_regex_prefilter(const csed_regex_t *re, const char **lit_out,
                                        size_t *len_out, bool *is_prefix_out, bool *icase_out,
                                        bool *has_bol_out, bool *has_eol_out);
[[nodiscard]] const char *csed_simd_memchr(const char *buf, uint8_t needle, size_t len);
[[nodiscard]] const char *csed_simd_memrchr(const char *buf, uint8_t needle, size_t len);
[[nodiscard]] size_t csed_simd_count_nl(const char *buf, size_t len);
[[nodiscard]] const char *csed_find_lit_cs(const char *hay, size_t hlen, const char *needle,
                                           size_t nlen);
[[nodiscard]] const char *csed_find_lit_ci(const char *hay, size_t hlen, const char *needle_lower,
                                           size_t nlen);
void csed_translit_bytes(unsigned char *dst, const unsigned char *src, size_t len,
                         const uint8_t *lut);
[[nodiscard]] bool csed_regex_match_ctx(const csed_regex_t *re, csed_re_ctx_t *ctx,
                                        const char *subject, size_t subject_len, size_t start_off,
                                        csed_match_t *out);
[[nodiscard]] bool csed_regex_match(csed_regex_t *re, const char *subject, size_t subject_len,
                                    size_t start_off, csed_match_t *out);

// ============================================================================
// Sed Program AST / Flat Bytecode Representation
// ============================================================================

typedef enum {
    CSED_ADDR_NONE = 0,
    CSED_ADDR_LINE,      // N (1-based; 0 allowed for 0,/re/)
    CSED_ADDR_LAST,      // $
    CSED_ADDR_REGEX,     // /re/ or \crec
    CSED_ADDR_STEP,      // first~step
    CSED_ADDR_REL_PLUS,  // addr1,+N (addr2 only)
    CSED_ADDR_REL_TILDE, // addr1,~N (addr2 only)
} csed_addr_kind_t;

typedef struct {
    csed_addr_kind_t kind;
    uint64_t line;
    uint64_t step;
    csed_regex_t *re; // nullptr if empty_re (reuses last dynamic regex)
    bool empty_re;
} csed_addr_t;

typedef enum {
    CSED_CMD_NOP = 0,
    CSED_CMD_SUBST,
    CSED_CMD_TRANSLIT,
    CSED_CMD_DELETE,
    CSED_CMD_DELETE_LINE,
    CSED_CMD_PRINT,
    CSED_CMD_PRINT_LINE,
    CSED_CMD_QUIT,
    CSED_CMD_QUIT_SILENT,
    CSED_CMD_APPEND,
    CSED_CMD_INSERT,
    CSED_CMD_CHANGE,
    CSED_CMD_NEXT,
    CSED_CMD_NEXT_APPEND,
    CSED_CMD_HOLD_COPY,
    CSED_CMD_HOLD_APPEND,
    CSED_CMD_GET_COPY,
    CSED_CMD_GET_APPEND,
    CSED_CMD_EXCHANGE,
    CSED_CMD_LINE_NUM,
    CSED_CMD_LIST,
    CSED_CMD_READ_FILE,
    CSED_CMD_WRITE_FILE,
    CSED_CMD_BRANCH,
    CSED_CMD_TEST,
    CSED_CMD_TEST_NOT,
    CSED_CMD_GROUP_BEGIN,
    CSED_CMD_GROUP_END,
} csed_cmd_kind_t;

typedef enum {
    CSED_RSEG_LIT = 0,
    CSED_RSEG_GROUP,     // grp: 0 = & or \0, 1..9 = \1..\9
    CSED_RSEG_UPPER_ONE, // \u
    CSED_RSEG_LOWER_ONE, // \l
    CSED_RSEG_UPPER_ALL, // \U
    CSED_RSEG_LOWER_ALL, // \L
    CSED_RSEG_CASE_END,  // \E
} csed_rseg_kind_t;

typedef struct {
    csed_rseg_kind_t kind;
    size_t off;
    size_t len;
    uint8_t grp;
} csed_rseg_t;

typedef struct {
    csed_regex_t *re;
    bool empty_re;
    bool flag_global;
    bool flag_print;
    bool flag_icase;
    bool flag_multiline;
    uint32_t nth;
    int wfile_idx;
    char *repl_lit;
    size_t repl_lit_len;
    csed_rseg_t *segs;
    size_t seg_count;
    bool repl_is_plain;
} csed_subst_t;

typedef struct {
    csed_cmd_kind_t kind;
    csed_addr_t addr1;
    csed_addr_t addr2;
    uint8_t addr_count;
    bool negated;
    size_t jump_target;
    union {
        csed_subst_t subst;
        uint8_t *lut; // 256-byte translation table for y///
        int exit_code;
        struct {
            char *data;
            size_t len;
        } text; // a/i/c text or r file path
        int wfile_idx;
    } u;
} csed_cmd_t;

typedef struct {
    char *path;
    int fd;
} csed_wfile_t;

typedef struct {
    csed_cmd_t *cmds;
    size_t cmd_count;
    size_t cmd_cap;

    csed_regex_t **regexes;
    size_t regex_count;
    size_t regex_cap;

    csed_wfile_t *wfiles;
    size_t wfile_count;
    size_t wfile_cap;

    bool quiet;
    bool extended;
    bool sandbox;
    bool uses_dollar;
    char delim;
} csed_prog_t;

typedef struct {
    bool quiet;
    bool extended;
    bool null_data;
    bool unbuffered;
    bool separate;
    bool sandbox;
    bool in_place;
    const char *in_place_suffix;
} csed_run_opts_t;

// ============================================================================
// Buffered Output Writer (256 KiB buffer)
// ============================================================================

#define CSED_IO_BUF_SIZE (256u * 1024u)

static inline void csed_buf_shrink(ag_buf_t *b, size_t target_cap) {
    if (b->cap <= target_cap) {
        return;
    }
    size_t need = 0;
    if (ckd_add(&need, b->len, (size_t)1) || need > target_cap) {
        return;
    }
    char *nb = (char *)malloc(target_cap);
    if (nb == nullptr) {
        return;
    }
    if (b->len > 0) {
        memcpy(nb, b->data, b->len);
    }
    nb[b->len] = '\0';
    free(b->data);
    b->data = nb;
    b->cap = target_cap;
}

typedef struct {
    int fd;
    bool unbuffered;
    bool write_err;
    bool wrote_any;
    char last_byte;
    bool pending_delim;
    char pending_delim_ch;
    char *buf;
    size_t len;
    size_t cap;
    ag_buf_t *mem_out; // if non-null, writes to in-memory buffer instead of fd
} csed_writer_t;

[[nodiscard]] bool csed_writer_init_fd(csed_writer_t *w, int fd, bool unbuffered);
void csed_writer_init_mem(csed_writer_t *w, ag_buf_t *mem_out);
[[nodiscard]] bool csed_writer_write(csed_writer_t *w, const char *data, size_t len);
[[nodiscard]] bool csed_writer_write_ch(csed_writer_t *w, char c);
[[nodiscard]] bool csed_writer_flush(csed_writer_t *w);
void csed_writer_destroy(csed_writer_t *w);

// ============================================================================
// Parser API (parse.c)
// ============================================================================

[[nodiscard]] bool csed_parse_program(csed_prog_t *prog, const char *script, size_t script_len,
                                      csed_run_opts_t opts, char *err_buf, size_t err_cap);
void csed_prog_destroy(csed_prog_t *prog);

// ============================================================================
// Shared replacement expansion helper (used by exec.c and fast.c)
[[nodiscard]] bool csed_append_replacement(ag_buf_t *dst, const csed_subst_t *sub, const char *subj,
                                           const csed_match_t *m);

// Execution & Fast-Path API (exec.c, fast.c)
// ============================================================================

[[nodiscard]] bool csed_exec_files(csed_prog_t *prog, const csed_run_opts_t *opts,
                                   const char *const *inputs, size_t input_count, int out_fd,
                                   int *exit_code_out, char *err_buf, size_t err_cap);

[[nodiscard]] bool csed_exec_buffer(csed_prog_t *prog, const csed_run_opts_t *opts,
                                    const char *input, size_t input_len, ag_buf_t *out,
                                    int *exit_code_out, char *err_buf, size_t err_cap);

// Fast paths (returns true if handled; false to fall back to general VM)
[[nodiscard]] bool csed_fast_try_buffer(const csed_prog_t *prog, const csed_run_opts_t *opts,
                                        const char *input, size_t input_len, csed_writer_t *writer,
                                        int *exit_code_out);

[[nodiscard]] bool csed_fast_try_files(const csed_prog_t *prog, const csed_run_opts_t *opts,
                                       const char *const *inputs, size_t input_count,
                                       csed_writer_t *writer, int *exit_code_out, bool *io_err_out,
                                       char *err_buf, size_t err_cap);
