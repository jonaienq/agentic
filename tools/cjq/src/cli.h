#pragma once

#include "common.h"
#include "val.h"

typedef enum : uint8_t {
    CJQ_ARG_STR = 0,       // --arg
    CJQ_ARG_JSON = 1,      // --argjson
    CJQ_ARG_SLURPFILE = 2, // --slurpfile
    CJQ_ARG_RAWFILE = 3,   // --rawfile
} cjq_arg_kind_t;

typedef struct {
    cjq_arg_kind_t kind;
    char *name;
    char *value; // raw string or filename
} cjq_arg_def_t;

typedef struct {
    char *filter;
    size_t filter_len;
    bool filter_from_file;

    char **files;
    size_t file_count;

    cjq_arg_def_t *args;
    size_t arg_count;

    char **pos_args;      // --args / --jsonargs
    size_t pos_arg_count;
    bool pos_args_json;

    // Output formatting
    cjq_fmt_opts_t fmt;
    bool compact;          // -c
    bool raw_output;       // -r
    bool raw_output0;      // --raw-output0
    bool join_output;      // -j
    bool sort_keys;        // -S
    bool monochrome;       // -M
    bool force_color;      // -C
    bool unbuffered;       // --unbuffered

    // Input & execution modes
    bool slurp;            // -s
    bool raw_input;        // -R
    bool null_input;       // -n
    bool stream;           // --stream
    bool jsonc;            // --jsonc
    bool inplace;          // -i / --inplace
    bool quiet;            // -q / --quiet
    bool exit_status;      // -e
    uint32_t threads;      // --threads (0 = auto)

    bool show_help;
    bool show_version;
} cjq_config_t;

int cjq_cli_parse(int argc, char **argv, cjq_config_t *cfg);
void cjq_config_destroy(cjq_config_t *cfg);
void cjq_cli_print_help(void);
void cjq_cli_print_version(void);
