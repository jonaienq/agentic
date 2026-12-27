#pragma once

#include "common.h"

typedef struct {
    char *name;
    char *value;
    size_t value_len;
} cawk_var_assign_t;

typedef struct {
    char *prog_src;
    size_t prog_len;

    char *fs;             // -F fs (nullptr = default " ")
    bool has_fs;
    bool csv_mode;        // --csv (RFC-4180 CSV input mode)
    bool posix_mode;      // --posix
    bool safe_mode;       // -safe

    cawk_var_assign_t *vars; // -v var=val
    size_t var_count;

    char **operands;      // remaining argv (files and/or VAR=val assignments)
    size_t operand_count;
    char *argv0;

    bool show_help;
    bool show_version;

    // Optional execution step budget & error silencing (0/false = unlimited/normal CLI)
    uint64_t step_limit;
    bool quiet_errors;
} cawk_config_t;

int cawk_cli_parse(int argc, char **argv, cawk_config_t *cfg);
void cawk_config_destroy(cawk_config_t *cfg);
void cawk_cli_print_help(void);
void cawk_cli_print_version(void);
