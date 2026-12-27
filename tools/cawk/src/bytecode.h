#pragma once

#include "common.h"
#include "regex.h"
#include "val.h"
#include "vm.h"

// Fixed compile-time dense slot IDs for all POSIX AWK built-in globals.
enum : uint16_t {
    CAWK_SLOT_FS = 0,
    CAWK_SLOT_RS = 1,
    CAWK_SLOT_OFS = 2,
    CAWK_SLOT_ORS = 3,
    CAWK_SLOT_OFMT = 4,
    CAWK_SLOT_CONVFMT = 5,
    CAWK_SLOT_SUBSEP = 6,
    CAWK_SLOT_NR = 7,
    CAWK_SLOT_FNR = 8,
    CAWK_SLOT_NF = 9,
    CAWK_SLOT_FILENAME = 10,
    CAWK_SLOT_ARGC = 11,
    CAWK_SLOT_RSTART = 12,
    CAWK_SLOT_RLENGTH = 13,
    CAWK_SLOT_ARGV = 14,
    CAWK_SLOT_ENVIRON = 15,
    CAWK_SLOT_BUILTIN_COUNT = 16,
};

// Compact 8-byte bytecode instruction (16 instructions per 128-byte Apple Silicon cache line).
typedef struct {
    uint8_t op;
    uint8_t flags;
    uint16_t a;
    uint32_t b;
} cawk_ins_t;

static_assert(sizeof(cawk_ins_t) == 8, "cawk_ins_t must be 8 bytes");

// Generic instruction flag bits
enum : uint8_t {
    CAWK_F_NONE = 0,
    CAWK_F_POP = 1u << 0,     // Discard result after store/incdec
    CAWK_F_LOCAL = 1u << 1,   // Slot refers to current frame local, not global
    CAWK_F_NEGATE = 1u << 2,  // Negate match (!~ or !/re/)
    CAWK_F_INC = 1u << 3,     // 1 = ++, 0 = --
    CAWK_F_POST = 1u << 4,    // 1 = post-inc/dec, 0 = pre-inc/dec
    CAWK_F_SUB = 1u << 5,       // Super-instruction subtract (-= instead of +=)
    CAWK_F_ALLOW_ARR = 1u << 6, // OP_LOAD_LOCAL/GLOBAL: allow array var as call arg
    CAWK_F_HAS_VAL = 1u << 0,   // OP_RETURN / OP_EXIT carries stack value
};

// Compound assignment flag encoding (OP_COMPOUND_*)
enum : uint8_t {
    CAWK_CO_ADD = 0,
    CAWK_CO_SUB = 1,
    CAWK_CO_MUL = 2,
    CAWK_CO_DIV = 3,
    CAWK_CO_MOD = 4,
    CAWK_CO_POW = 5,
    CAWK_CF_OP_MASK = 0x07,
    CAWK_CF_POP = 1u << 3,
    CAWK_CF_LOCAL = 1u << 4,
};

// Target kinds for OP_GETLINE and OP_SUB_GSUB (low 3 bits of flags)
enum : uint8_t {
    CAWK_TGT_DOLLAR0 = 0,
    CAWK_TGT_GLOBAL = 1,
    CAWK_TGT_LOCAL = 2,
    CAWK_TGT_FIELD = 3,
    CAWK_TGT_ARR_GLOBAL = 4,
    CAWK_TGT_ARR_LOCAL = 5,
    CAWK_TGT_MASK = 0x07,
};

// OP_SUB_GSUB extra flags
enum : uint8_t {
    CAWK_SUB_CONST_RE = 1u << 3,
    CAWK_SUB_GLOBAL = 1u << 4,
};

// OP_SPLIT flags
enum : uint8_t {
    CAWK_SPL_LOCAL = 1u << 0,
    CAWK_SPL_HAS_SEP = 1u << 1,
    CAWK_SPL_CONST_RE = 1u << 2,
};

// OP_LENGTH modes (in flags)
enum : uint8_t {
    CAWK_LEN_DOLLAR0 = 0,
    CAWK_LEN_EXPR = 1,
    CAWK_LEN_GLOBAL = 2,
    CAWK_LEN_LOCAL = 3,
};

// Built-in function IDs for OP_BUILTIN
typedef enum : uint16_t {
    CAWK_BI_SUBSTR = 0,
    CAWK_BI_INDEX,
    CAWK_BI_MATCH_DYN,
    CAWK_BI_MATCH_CONST,
    CAWK_BI_SPRINTF,
    CAWK_BI_TOLOWER,
    CAWK_BI_TOUPPER,
    CAWK_BI_SIN,
    CAWK_BI_COS,
    CAWK_BI_ATAN2,
    CAWK_BI_EXP,
    CAWK_BI_LOG,
    CAWK_BI_SQRT,
    CAWK_BI_INT,
    CAWK_BI_RAND,
    CAWK_BI_SRAND,
    CAWK_BI_SYSTEM,
    CAWK_BI_CLOSE,
    CAWK_BI_FFLUSH,
    CAWK_BI_SYSTIME,
    CAWK_BI_MKTIME,
    CAWK_BI_STRFTIME,
} cawk_builtin_id_t;

// Dense VM opcode enum for compact computed-goto dispatch table
typedef enum : uint8_t {
    OP_HALT = 0,
    OP_PUSH_NUM,
    OP_PUSH_STR,
    OP_PUSH_UNINIT,
    OP_POP,

    OP_LOAD_GLOBAL,
    OP_STORE_GLOBAL,
    OP_LOAD_LOCAL,
    OP_STORE_LOCAL,

    OP_LOAD_FIELD0,
    OP_LOAD_FIELD_CONST,
    OP_LOAD_FIELD,
    OP_STORE_FIELD0,
    OP_STORE_FIELD,

    OP_JOIN_KEYS,
    OP_ARR_GET,
    OP_ARR_SET,
    OP_ARR_IN,
    OP_ARR_DEL,
    OP_ARR_CLEAR,

    OP_ADD,
    OP_SUB,
    OP_MUL,
    OP_DIV,
    OP_MOD,
    OP_POW,

    OP_EQ,
    OP_NE,
    OP_LT,
    OP_LE,
    OP_GT,
    OP_GE,

    OP_CONCAT,
    OP_CONCAT_N,
    OP_NOT,
    OP_NEG,
    OP_POS,
    OP_TO_BOOL,

    OP_MATCH_CONST,
    OP_MATCH_DOLLAR0,
    OP_MATCH_DOLLAR0_JZ,
    OP_MATCH_DYN,

    OP_INCDEC_GLOBAL,
    OP_INCDEC_LOCAL,
    OP_INCDEC_FIELD,
    OP_INCDEC_ARR,

    OP_COMPOUND_GLOBAL,
    OP_COMPOUND_LOCAL,
    OP_COMPOUND_FIELD,
    OP_COMPOUND_ARR,

    // Hot super-instructions (zero per-row heap allocation / zero stack boxing)
    OP_ADD_FIELD_TO_VAR,
    OP_ARR_INC_FIELD,
    OP_ARR_ADD_FIELD,

    OP_JMP,
    OP_JMP_IF_FALSE,
    OP_JMP_IF_TRUE,
    OP_AND_SHORT,
    OP_OR_SHORT,

    OP_RANGE_CHECK,
    OP_RANGE_SET,
    OP_RANGE_END_CHECK,

    OP_FOR_IN_INIT,
    OP_FOR_IN_NEXT,
    OP_FOR_IN_POP,

    OP_NEXT,
    OP_NEXTFILE,
    OP_EXIT,
    OP_CALL_USER,
    OP_RETURN,

    OP_PRINT_DOLLAR0,
    OP_PRINT,
    OP_PRINTF,
    OP_GETLINE,
    OP_LENGTH,
    OP_SPLIT,
    OP_SUB_GSUB,
    OP_BUILTIN,

    CAWK_OP_COUNT,
} cawk_opcode_t;

// Argument descriptor for user function calls (supports scalar-by-value & array-by-reference)
enum : uint8_t {
    CAWK_ARG_EXPR = 0,
    CAWK_ARG_GLOBAL = 1,
    CAWK_ARG_LOCAL = 2,
};

typedef struct {
    uint8_t kind;
    uint16_t slot;
} cawk_arg_desc_t;

typedef struct {
    uint32_t desc_offset;
    uint16_t arg_count;
} cawk_call_site_t;

typedef struct {
    const char *name;
    uint32_t name_len;
    uint32_t entry_ip;
    uint16_t param_count;
} cawk_func_bc_t;

typedef struct {
    const char *name;
    uint32_t len;
    uint64_t hash;
} cawk_global_sym_t;

typedef enum : uint8_t {
    CAWK_FAST_NONE = 0,
    CAWK_FAST_NR_ONLY,       // 0 main rules, END doesn't observe $0/$k/NF
    CAWK_FAST_SUM_FIELD,     // single unguarded rule: { var += $k } or { var -= $k } (k >= 1)
    CAWK_FAST_ARR_INC_FIELD, // single unguarded rule: { arr[$k]++ / -- } (k >= 1)
    CAWK_FAST_ARR_ADD_FIELD, // single unguarded rule: { arr[$k] += $m / -= $m } (k >= 1, m >= 1)
    CAWK_FAST_LIT_COUNT,     // single rule: /literal/ { var++ / -- / += 1 }
    CAWK_FAST_LIT_FILTER,    // single rule: /literal/ { general action without main getline }
    CAWK_FAST_SUM_NF,        // single unguarded rule: { var += NF } or { var -= NF }
    CAWK_FAST_PRED_AGG,      // single rule: [NR cmp C] [&&] [$k cmp C] { 1..4 scalar accums }
} cawk_fast_kind_t;

typedef enum : uint8_t {
    CAWK_CMP_EQ = 0,
    CAWK_CMP_NE,
    CAWK_CMP_LT,
    CAWK_CMP_LE,
    CAWK_CMP_GT,
    CAWK_CMP_GE,
} cawk_cmp_op_t;

typedef enum : uint8_t {
    CAWK_PACT_CONST = 0, // var += const_val (var++, var--, var += C, var -= C)
    CAWK_PACT_FIELD = 1, // var += $field (or -= $field if neg)
} cawk_pred_act_kind_t;

enum : uint32_t {
    CAWK_PRED_MAX_ACTS = 4,
};

typedef struct {
    cawk_pred_act_kind_t kind;
    bool neg;
    uint16_t slot;
    uint32_t field;   // 1-based field index for CAWK_PACT_FIELD
    double const_val; // signed delta for CAWK_PACT_CONST
} cawk_pred_act_t;

struct cawk_prog {
    cawk_arena_t arena;

    cawk_ins_t *code;
    uint32_t code_len;
    uint32_t code_cap;

    uint32_t begin_ip; // UINT32_MAX if none
    uint32_t main_ip;  // UINT32_MAX if none
    uint32_t end_ip;   // UINT32_MAX if none

    uint32_t begin_rule_count;
    uint32_t main_rule_count;
    uint32_t end_rule_count;
    uint32_t range_count;

    double *nums;
    uint32_t num_count;
    uint32_t num_cap;

    cawk_str_t **strs;
    uint32_t str_count;
    uint32_t str_cap;

    cawk_regex_t **regexes;
    uint32_t regex_count;
    uint32_t regex_cap;

    cawk_func_bc_t *funcs;
    uint32_t func_count;

    cawk_call_site_t *call_sites;
    uint32_t call_site_count;
    uint32_t call_site_cap;

    cawk_arg_desc_t *arg_descs;
    uint32_t arg_desc_count;
    uint32_t arg_desc_cap;

    cawk_global_sym_t *globals;
    uint32_t global_count;
    uint32_t global_cap;

    // Static analysis hints & whole-buffer fused fast-path descriptor
    bool needs_fields;
    uint32_t max_const_field; // UINT32_MAX if dynamic $i, NF, or field write
    bool nr_only;             // 0 main rules and END never observes $0/$k/NF
    bool uses_environ;        // true only if ENVIRON is referenced

    cawk_fast_kind_t fast_kind;
    bool fast_neg;            // true for -=, --, or !/lit/
    bool fast_lit_print_only; // true for /lit/ or !/lit/ with default print ($0) action
    bool end_uses_nr;         // true if END (or called funcs) reads NR/FNR
    bool main_uses_nr;        // true if main rule reads NR/FNR
    uint16_t fast_slot;       // global scalar or array slot for fast path
    uint32_t fast_field1;     // field k (1-based)
    uint32_t fast_field2;     // field m (1-based, for ARR_ADD_FIELD)
    uint32_t fast_regex_idx;  // regex index (for LIT_COUNT / LIT_FILTER)
    uint32_t fast_action_ip;  // action entry IP after /lit/ check (for LIT_FILTER)

    // CAWK_FAST_PRED_AGG descriptor
    bool pred_has_nr;
    bool pred_has_field;
    bool pred_has_lit;
    bool pred_lit_neg;
    uint32_t pred_lit_regex_idx;
    cawk_cmp_op_t pred_nr_op;
    cawk_cmp_op_t pred_field_op;
    double pred_nr_val;
    double pred_field_val;
    uint32_t pred_field_idx; // 1-based field index $k
    uint8_t pred_act_count;
    cawk_pred_act_t pred_acts[CAWK_PRED_MAX_ACTS];
};

// Helper shared between compile.c and vm.c to find a global variable slot by name
int32_t cawk_prog_find_global(const cawk_prog_t *prog, const char *name, size_t len);
