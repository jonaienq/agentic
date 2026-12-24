#pragma once

#include "ast.h"
#include "cli.h"
#include "common.h"
#include "regex.h"
#include "val.h"

// Compiled bytecode program (flat instruction array + constant pool + static field-split hints)
typedef struct cawk_prog cawk_prog_t;

cawk_prog_t *cawk_compile(const cawk_ast_prog_t *ast, char *err_buf, size_t err_cap);
void cawk_prog_destroy(cawk_prog_t *prog);

// Static analysis hints exposed for inspection / testing
bool cawk_prog_needs_fields(const cawk_prog_t *prog);
uint32_t cawk_prog_max_const_field(const cawk_prog_t *prog); // UINT32_MAX if dynamic $i or NF used

// Execute compiled AWK program with CLI config (files, -F, -v, --posix, -safe).
// Returns process exit code (0 on normal completion, or explicit `exit N` code, or 2 on error).
int cawk_vm_run(const cawk_prog_t *prog, const cawk_config_t *cfg);
