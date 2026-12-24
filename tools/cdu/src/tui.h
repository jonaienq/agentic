#pragma once

#include "cli.h"
#include "model.h"
#include "scan.h"

// Launch interactive streaming TUI:
// - Starts background scan thread (or displays imported forest directly if `imported != nullptr`)
// - Paints immediately with live counters, exits cleanly within <= 12 ms on q/Esc
// - Supports j/k/arrows, Enter/l (descend), Backspace/h (ascend), s/n/c (sort), a (apparent),
//   d + y (safe O_NOFOLLOW delete, disabled if cfg->read_only or on root)
int cdu_tui_run(const cdu_config_t *cfg, cdu_forest_t *imported);
