#pragma once

#include "cli.h"
#include "model.h"
#include "scan.h"

// Launch interactive streaming TUI:
// - Starts background scan thread (or displays imported forest directly if `imported != nullptr`)
// - Paints immediately with live counters, exits cleanly within <= 12 ms on q/Esc
// - Supports j/k/arrows, Enter/l (descend), Backspace/h (ascend), s/n/c (sort), a (apparent),
//   d + y (safe O_NOFOLLOW permanent delete), t + y (move to Trash), disabled if read_only/root
int cdu_tui_run(const cdu_config_t *cfg, cdu_forest_t *imported);

// Atomically move selected entry into platform Trash ($HOME/.Trash on macOS,
// $XDG_DATA_HOME/Trash/files or $HOME/.local/share/Trash/files on Linux) with collision-safe
// `name-2`, `name-3` suffix, rejecting cross-device or missing trash cleanly and updating `f`.
int cdu_tui_trash_entry(const cdu_config_t *cfg, cdu_forest_t *f, uint32_t target, char *err_buf,
                        size_t err_cap);
