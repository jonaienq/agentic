#pragma once

#include "cli.h"
#include "model.h"

// Render output for zero-tree fast-path summary (`du` line format)
int cdu_report_sum_fast(const cdu_config_t *cfg, const cdu_sum_result_t *res);

// Render output for a finalized forest (all non-TUI modes: du-lines, summary, flat, tree,
// by-ext, paths-only, print0, json)
int cdu_report_forest(const cdu_config_t *cfg, const cdu_forest_t *f);
