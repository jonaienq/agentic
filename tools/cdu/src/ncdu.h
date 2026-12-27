#pragma once

#include "cli.h"
#include "model.h"

// Validate an ncdu export destination path before running a full disk scan (gdu#873).
// Rejects existing directories (EISDIR) and unwritable paths immediately. Returns 0 on success.
int cdu_ncdu_validate_export_path(const char *path);

// Export forest in ncdu JSON v1 format (`path == "-"` writes to stdout).
// Preserves raw filesystem bytes (only escaping JSON syntax & control chars),
// round-tripping losslessly through `ncdu -f` and `bdu -f`.
int cdu_ncdu_export(const cdu_config_t *cfg, const cdu_forest_t *f, const char *path);

// Import ncdu JSON v1 file (`path == "-"` reads from stdin) into a finalized forest.
int cdu_ncdu_import(const char *path, cdu_forest_t *out, bool count_links);
