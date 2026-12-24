#pragma once

#include "cli.h"
#include "model.h"

// Export forest in ncdu JSON v1 format (`path == "-"` writes to stdout).
// Preserves raw filesystem bytes (only escaping JSON syntax & control chars),
// round-tripping losslessly through `ncdu -f` and `bdu -f`.
int cdu_ncdu_export(const cdu_config_t *cfg, const cdu_forest_t *f, const char *path);

// Import ncdu JSON v1 file (`path == "-"` reads from stdin) into a finalized forest.
int cdu_ncdu_import(const char *path, cdu_forest_t *out, bool count_links);
