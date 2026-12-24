#pragma once

#include "cli.h"
#include "model.h"

// Live progress counters shared atomically with the streaming TUI
typedef struct {
    alignas(CDU_CACHE_LINE) _Atomic uint64_t disk_bytes;
    alignas(CDU_CACHE_LINE) _Atomic uint64_t apparent_bytes;
    alignas(CDU_CACHE_LINE) _Atomic uint64_t files;
    alignas(CDU_CACHE_LINE) _Atomic uint64_t dirs;
    alignas(CDU_CACHE_LINE) _Atomic uint64_t errors;
    alignas(CDU_CACHE_LINE) _Atomic bool done;
    alignas(CDU_CACHE_LINE) _Atomic bool cancel;
} cdu_progress_t;

static inline void cdu_progress_init(cdu_progress_t *p) {
    atomic_init(&p->disk_bytes, 0);
    atomic_init(&p->apparent_bytes, 0);
    atomic_init(&p->files, 0);
    atomic_init(&p->dirs, 0);
    atomic_init(&p->errors, 0);
    atomic_init(&p->done, false);
    atomic_init(&p->cancel, false);
}

// Can this config use the zero-tree ultra-fast accumulator?
bool cdu_can_use_sum_fast(const cdu_config_t *cfg);

// Zero-tree ultra-fast parallel scan (for -s / -sh / -sb / -sc / --inodes / --time)
int cdu_scan_sum_fast(const cdu_config_t *cfg, cdu_sum_result_t *out);

// Full flat-arena parallel tree scan (for ranked/--tree/--flat/--by-ext/--json/-o/TUI/-d N)
int cdu_scan_forest(const cdu_config_t *cfg, cdu_forest_t *out, cdu_progress_t *progress);
