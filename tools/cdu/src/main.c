#include "cli.h"
#include "model.h"
#include "ncdu.h"
#include "report.h"
#include "scan.h"
#include "tui.h"

#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/resource.h>
#include <unistd.h>

static void raise_nofile_limit(void) {
    struct rlimit rl;
    if (getrlimit(RLIMIT_NOFILE, &rl) != 0) {
        return;
    }
    rlim_t target = 65536;
    if (rl.rlim_max != RLIM_INFINITY && rl.rlim_max < target) {
        target = rl.rlim_max;
    }
    if (rl.rlim_cur >= target) {
        return;
    }
    rl.rlim_cur = target;
    if (setrlimit(RLIMIT_NOFILE, &rl) != 0) {
        rlim_t fallback = 10240;
        if (rl.rlim_max != RLIM_INFINITY && rl.rlim_max < fallback) {
            fallback = rl.rlim_max;
        }
        if (fallback > rl.rlim_cur) {
            rl.rlim_cur = fallback;
            (void)setrlimit(RLIMIT_NOFILE, &rl);
        }
    }
}

static bool cdu_should_fast_exit(void) {
#if CDU_FAST_EXIT_ALLOWED
#ifdef CDU_ENABLE_BOLT
    return getenv("CDU_BOLT_INSTR") == nullptr;
#else
    return true;
#endif
#else
    return false;
#endif
}

static void cdu_fast_exit(int rc) {
    (void)fflush(stdout);
    (void)fflush(stderr);
    _exit(rc);
}

int main(int argc, char **argv) {
    (void)signal(SIGPIPE, SIG_IGN);
    raise_nofile_limit();

    cdu_config_t cfg;
    int parse_rc = cdu_cli_parse(argc, argv, &cfg);
    if (parse_rc != 0) {
        cdu_config_destroy(&cfg);
        return parse_rc;
    }

    if (cfg.show_help) {
        cdu_cli_print_help();
        cdu_config_destroy(&cfg);
        return 0;
    }
    if (cfg.show_version) {
        cdu_cli_print_version();
        cdu_config_destroy(&cfg);
        return 0;
    }

    // Fail-fast export path validation before running disk scan or import (dundee/gdu#873)
    if (cfg.mode == CDU_MODE_EXPORT_NCDU && cfg.export_file != nullptr &&
        strcmp(cfg.export_file, "-") != 0) {
        if (cdu_ncdu_validate_export_path(cfg.export_file) != 0) {
            cdu_config_destroy(&cfg);
            return 1;
        }
    }

    // 1. Import from ncdu JSON v1 file (-f)
    if (cfg.import_file != nullptr) {
        cdu_forest_t forest;
        cdu_forest_init(&forest);
        int irc = cdu_ncdu_import(cfg.import_file, &forest, cfg.count_links);
        if (irc != 0) {
            cdu_forest_destroy(&forest);
            cdu_config_destroy(&cfg);
            return irc;
        }

        int rc = 0;
        if (cfg.mode == CDU_MODE_TUI) {
            rc = cdu_tui_run(&cfg, &forest);
        } else if (cfg.mode == CDU_MODE_EXPORT_NCDU) {
            rc = cdu_ncdu_export(&cfg, &forest, cfg.export_file);
        } else {
            rc = cdu_report_forest(&cfg, &forest);
        }
        if (rc == 0 && forest.had_error) {
            rc = 1;
        }

        if (cdu_should_fast_exit()) {
            cdu_fast_exit(rc);
        }
        cdu_forest_destroy(&forest);
        cdu_config_destroy(&cfg);
        return rc;
    }

    // 2. Zero-tree ultra-fast summary path
    if (cdu_can_use_sum_fast(&cfg)) {
        cdu_sum_result_t sum_res = {0};
        int src = cdu_scan_sum_fast(&cfg, &sum_res);
        int rrc = 0;
        if (sum_res.root_count > 0) {
            rrc = cdu_report_sum_fast(&cfg, &sum_res);
        }
        int rc = (rrc != 0) ? rrc : ((src != 0 || sum_res.had_error) ? 1 : 0);

        if (cdu_should_fast_exit()) {
            cdu_fast_exit(rc);
        }
        cdu_sum_result_destroy(&sum_res);
        cdu_config_destroy(&cfg);
        return rc;
    }

    // 3. Interactive streaming TUI
    if (cfg.mode == CDU_MODE_TUI) {
        int rc = cdu_tui_run(&cfg, nullptr);
        if (cdu_should_fast_exit()) {
            cdu_fast_exit(rc);
        }
        cdu_config_destroy(&cfg);
        return rc;
    }

    // 4. Full flat-arena tree scan -> export or report
    cdu_forest_t forest;
    cdu_forest_init(&forest);
    int src = cdu_scan_forest(&cfg, &forest, nullptr);

    int rrc = 0;
    if (cfg.mode == CDU_MODE_EXPORT_NCDU) {
        if (forest.root_count > 0) {
            rrc = cdu_ncdu_export(&cfg, &forest, cfg.export_file);
        }
    } else if (forest.root_count > 0 || cfg.mode == CDU_MODE_JSON) {
        rrc = cdu_report_forest(&cfg, &forest);
    }

    int rc = (rrc != 0) ? rrc : ((src != 0 || forest.had_error) ? 1 : 0);

    if (cdu_should_fast_exit()) {
        cdu_fast_exit(rc);
    }
    cdu_forest_destroy(&forest);
    cdu_config_destroy(&cfg);
    return rc;
}
