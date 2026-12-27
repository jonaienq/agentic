#include "ast.h"
#include "cli.h"
#include "common.h"
#include "vm.h"

#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

int main(int argc, char **argv) {
    signal(SIGPIPE, SIG_IGN);
#if defined(__linux__) && defined(F_SETPIPE_SZ)
    (void)fcntl(STDOUT_FILENO, F_SETPIPE_SZ, 1024 * 1024);
#endif

    cawk_config_t cfg = {0};
    int cli_rc = cawk_cli_parse(argc, argv, &cfg);
    if (cli_rc != 0) {
        cawk_config_destroy(&cfg);
        return cli_rc;
    }

    if (cfg.show_help) {
        cawk_cli_print_help();
        cawk_config_destroy(&cfg);
        return 0;
    }
    if (cfg.show_version) {
        cawk_cli_print_version();
        cawk_config_destroy(&cfg);
        return 0;
    }

    cawk_arena_t ast_arena;
    cawk_arena_init(&ast_arena, CAWK_PAGE_SIZE);

    cawk_ast_prog_t ast = {0};
    char err_buf[512];
    err_buf[0] = '\0';

    if (!cawk_parse(&ast_arena, cfg.prog_src, cfg.prog_len, &ast, err_buf, sizeof(err_buf))) {
        fprintf(stderr, "cawk: syntax error: %s\n",
                err_buf[0] != '\0' ? err_buf : "failed to parse program");
        cawk_arena_destroy(&ast_arena);
        cawk_config_destroy(&cfg);
        return 2;
    }

    err_buf[0] = '\0';
    cawk_prog_t *prog = cawk_compile(&ast, err_buf, sizeof(err_buf));
    if (prog == nullptr) {
        fprintf(stderr, "cawk: compile error: %s\n",
                err_buf[0] != '\0' ? err_buf : "failed to compile program");
        cawk_arena_destroy(&ast_arena);
        cawk_config_destroy(&cfg);
        return 2;
    }

    int rc = cawk_vm_run(prog, &cfg);

#if CAWK_FAST_EXIT_ALLOWED
#ifdef CAWK_ENABLE_BOLT
    if (getenv("CAWK_BOLT_INSTR") == nullptr) {
        fflush(stdout);
        fflush(stderr);
        _exit(rc);
    }
#else
    fflush(stdout);
    fflush(stderr);
    _exit(rc);
#endif
#endif

    cawk_prog_destroy(prog);
    cawk_arena_destroy(&ast_arena);
    cawk_config_destroy(&cfg);
    return rc;
}
