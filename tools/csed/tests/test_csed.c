#include "csed.h"

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;

static void check_eq_bytes(const char *name, const char *got, size_t got_len, const char *exp,
                           size_t exp_len) {
    if (got_len == exp_len && (got_len == 0 || memcmp(got, exp, got_len) == 0)) {
        g_pass++;
    } else {
        g_fail++;
        fprintf(stderr, "FAIL [%s]\n  exp (%zu): \"%.*s\"\n  got (%zu): \"%.*s\"\n", name, exp_len,
                (int)exp_len, exp != nullptr ? exp : "", got_len, (int)got_len,
                got != nullptr ? got : "");
    }
}

static void check_int(const char *name, int got, int exp) {
    if (got == exp) {
        g_pass++;
    } else {
        g_fail++;
        fprintf(stderr, "FAIL [%s]: exp %d, got %d\n", name, exp, got);
    }
}

static void check_true(const char *name, bool cond) {
    if (cond) {
        g_pass++;
    } else {
        g_fail++;
        fprintf(stderr, "FAIL [%s]: condition was false\n", name);
    }
}

static void run_case_opts(const char *name, const char *script, csed_run_opts_t opts,
                          const char *input, size_t input_len, const char *exp, size_t exp_len,
                          int exp_code) {
    csed_prog_t prog;
    char err[256] = {};
    if (!csed_parse_program(&prog, script, strlen(script), opts, err, sizeof(err))) {
        g_fail++;
        fprintf(stderr, "FAIL [%s]: parse failed: %s\n", name, err);
        return;
    }

    ag_buf_t out;
    ag_buf_init(&out);
    int code = 0;
    bool ok = csed_exec_buffer(&prog, &opts, input, input_len, &out, &code, err, sizeof(err));
    if (!ok) {
        g_fail++;
        fprintf(stderr, "FAIL [%s]: exec failed: %s\n", name, err);
    } else {
        check_eq_bytes(name, out.data != nullptr ? out.data : "", out.len, exp, exp_len);
        check_int(name, code, exp_code);
    }
    ag_buf_destroy(&out);
    csed_prog_destroy(&prog);
}

static void run_case(const char *name, const char *script, const char *input, const char *exp) {
    csed_run_opts_t opts = {};
    run_case_opts(name, script, opts, input, strlen(input), exp, strlen(exp), 0);
}

static void run_case_q(const char *name, const char *script, const char *input, const char *exp) {
    csed_run_opts_t opts = {.quiet = true};
    run_case_opts(name, script, opts, input, strlen(input), exp, strlen(exp), 0);
}

static void run_case_ere(const char *name, const char *script, const char *input, const char *exp) {
    csed_run_opts_t opts = {.extended = true};
    run_case_opts(name, script, opts, input, strlen(input), exp, strlen(exp), 0);
}

static void check_fast_matches_vm(const char *name, const char *script, csed_run_opts_t opts,
                                  const char *input, size_t input_len) {
    csed_prog_t prog;
    char err[256] = {};
    if (!csed_parse_program(&prog, script, strlen(script), opts, err, sizeof(err))) {
        g_fail++;
        fprintf(stderr, "FAIL [%s]: parse failed: %s\n", name, err);
        return;
    }

    ag_buf_t out_fast;
    ag_buf_t out_vm;
    ag_buf_init(&out_fast);
    ag_buf_init(&out_vm);
    int code_fast = 0;
    int code_vm = 0;

    csed_run_opts_t vm_opts = opts;
    vm_opts.unbuffered = true; // forces VM path

    bool ok1 =
        csed_exec_buffer(&prog, &opts, input, input_len, &out_fast, &code_fast, err, sizeof(err));
    bool ok2 =
        csed_exec_buffer(&prog, &vm_opts, input, input_len, &out_vm, &code_vm, err, sizeof(err));

    check_true(name, ok1 && ok2);
    check_eq_bytes(name, out_fast.data != nullptr ? out_fast.data : "", out_fast.len,
                   out_vm.data != nullptr ? out_vm.data : "", out_vm.len);
    check_int(name, code_fast, code_vm);

    ag_buf_destroy(&out_fast);
    ag_buf_destroy(&out_vm);
    csed_prog_destroy(&prog);
}

static void check_parse_error(const char *name, const char *script, bool extended) {
    csed_prog_t prog;
    csed_run_opts_t opts = {.extended = extended};
    char err[256] = {};
    bool ok = csed_parse_program(&prog, script, strlen(script), opts, err, sizeof(err));
    check_true(name, !ok && err[0] != '\0');
    if (ok) {
        csed_prog_destroy(&prog);
    }
}

static void test_substitutions(void) {
    run_case("s_basic", "s/foo/bar/", "foo foo\nbar\n", "bar foo\nbar\n");
    run_case("s_global", "s/foo/bar/g", "foo foo\nfoo\n", "bar bar\nbar\n");
    run_case("s_nth", "s/a/X/2", "ababa\n", "abXba\n");
    run_case("s_nth_g", "s/a/X/2g", "ababa\n", "abXbX\n");
    run_case("s_custom_delim", "s|a/b|c/d|g", "a/b a/b\n", "c/d c/d\n");
    run_case("s_escaped_delim", "s/a\\/b/c\\/d/g", "a/b\n", "c/d\n");
    run_case("s_icase_i", "s/foo/bar/gi", "FoO FOO foo\n", "bar bar bar\n");
    run_case("s_icase_I", "s/foo/bar/gI", "FoO\n", "bar\n");
    run_case_q("s_print_flag", "s/foo/bar/p", "foo\nbaz\n", "bar\n");
    run_case("s_amp_backref", "s/[0-9][0-9]*/[&]/g", "a12 b345\n", "a[12] b[345]\n");
    run_case("s_escaped_amp", "s/x/\\&\\\\/g", "x\n", "&\\\n");
    run_case("s_bre_groups", "s/\\([a-z]*\\)-\\([0-9]*\\)/\\2:\\1/", "abc-123\n", "123:abc\n");
    run_case("s_bre_quant", "s/a\\{2,3\\}/X/g", "a aa aaa aaaa\n", "a X X Xa\n");
    run_case("s_bre_gnu_ext", "s/\\(foo\\|bar\\)\\+/X/g", "foobar baz foo\n", "X baz X\n");
    run_case("s_bre_lit_meta", "s/(a+b)?/OK/", "(a+b)?\n", "OK\n");
    run_case("s_bre_lit_star", "s/^*/X/", "*abc\n", "Xabc\n");
    run_case("s_bre_bracket_delim", "s/[a/b]/X/g", "a/b/c\n", "XXXXc\n");
    run_case("s_bre_bracket_rbrack", "s/[]a]/X/g", "]a]\n", "XXX\n");
    run_case("s_bre_posix_class", "s/[[:digit:]]\\+/N/g", "x12y345z\n", "xNyNz\n");
    run_case_ere("s_ere_groups", "s/([a-z]+)=([0-9]+)/\\2:\\1/", "key=42\n", "42:key\n");
    run_case_ere("s_ere_alt", "s/(cat|dog)/pet/g", "cat and dog\n", "pet and pet\n");
    run_case("s_case_u_l", "s/\\([a-z]*\\)/\\u\\1/", "hello\n", "Hello\n");
    run_case("s_case_l_one", "s/\\([A-Z]*\\)/\\l\\1/", "HELLO\n", "hELLO\n");
    run_case("s_case_U_E", "s/\\([a-z]*\\) \\([a-z]*\\)/\\U\\1\\E \\2/", "hello world\n",
             "HELLO world\n");
    run_case("s_case_L_E", "s/\\([A-Z]*\\)/\\L\\1\\E/", "HELLO\n", "hello\n");
    run_case("s_empty_re_reuse_addr", "/foo/s//bar/g", "foo foo\nbaz\n", "bar bar\nbaz\n");
    run_case("s_empty_re_reuse_sub", "s/foo/X/;s//Y/", "foo foo\n", "X Y\n");
    run_case("s_zero_len_caret", "s/^/X/g", "ab\n", "Xab\n");
    run_case("s_zero_len_dollar", "s/$/X/g", "ab\n", "abX\n");
    run_case("s_zero_len_astar", "s/a*/X/g", "ab\n", "XbX\n");
    run_case("s_zero_len_xstar", "s/x*/X/g", "ab\n", "XaXbX\n");
    run_case("s_repl_escapes", "s/ /\\t/g", "a b c\n", "a\tb\tc\n");
    run_case("s_repl_nl", "s/,/\\n/g", "a,b,c\n", "a\nb\nc\n");
    run_case("s_multiline_flag", "N;s/^/X/gm", "a\nb\n", "Xa\nXb\n");
    run_case("s_no_trailing_nl", "s/a/A/g", "a\nb", "A\nb");
}

static void test_translit(void) {
    run_case("y_basic", "y/abc/XYZ/", "aabbccdd\n", "XXYYZZdd\n");
    run_case("y_custom_delim", "y|a/b|X_Y|", "a/b\n", "X_Y\n");
    run_case("y_addressed", "2y/abc/ABC/", "abc\nabc\nabc\n", "abc\nABC\nabc\n");
    run_case("y_escapes", "y/\\t/ /", "a\tb\n", "a b\n");
}

static void test_addresses(void) {
    const char *five = "l1\nl2\nl3\nl4\nl5\n";
    run_case_q("addr_line", "3p", five, "l3\n");
    run_case_q("addr_last", "$p", five, "l5\n");
    run_case_q("addr_last_single", "$p", "only\n", "only\n");
    run_case_q("addr_last_empty", "$p", "", "");
    run_case_q("addr_range", "2,4p", five, "l2\nl3\nl4\n");
    run_case_q("addr_range_rev", "4,2p", five, "l4\n");
    run_case_q("addr_range_dollar", "4,$p", five, "l4\nl5\n");
    run_case_q("addr_step_odd", "1~2p", five, "l1\nl3\nl5\n");
    run_case_q("addr_step_even", "2~2p", five, "l2\nl4\n");
    run_case_q("addr_rel_plus", "2,+2p", five, "l2\nl3\nl4\n");
    run_case_q("addr_rel_plus_zero", "2,+0p", five, "l2\n");
    run_case_q("addr_rel_tilde", "2,~3p", five, "l2\nl3\n");
    run_case_q("addr_rel_tilde_exact_mult", "3,~3p", "l1\nl2\nl3\nl4\nl5\nl6\n", "l3\nl4\nl5\nl6\n");
    run_case_q("addr_custom_delim", "\\|l3|p", five, "l3\n");
    run_case_q("addr_regex_I", "/L3/Ip", five, "l3\n");
    run_case_q("addr_negated", "2,4!p", five, "l1\nl5\n");
    run_case_q("addr_zero_regex", "0,/l1/p", five, "l1\n");
    run_case_q("addr_one_regex", "1,/l1/p", "l1\nl2\nl1\nl4\n", "l1\nl2\nl1\n");
    run_case("addr_regex_range", "/b/,/d/d", "a\nb\nc\nd\ne\n", "a\ne\n");
}

static void test_commands(void) {
    const char *five = "1\n2\n3\n4\n5\n";

    // d, D, p, P, q, Q
    run_case("cmd_d", "2,4d", five, "1\n5\n");
    run_case("cmd_D_dedup", "N;/^\\(.*\\)\\n\\1$/!P;D", "a\na\nb\nc\nc\nc\n", "a\nb\nc\n");
    run_case_q("cmd_P", "N;P", "a\nb\nc\nd\n", "a\nc\n");

    csed_run_opts_t opts = {};
    run_case_opts("cmd_q_code", "2q 7", opts, five, strlen(five), "1\n2\n", 4, 7);
    run_case_opts("cmd_q_unreached", "99q 7", opts, five, strlen(five), five, strlen(five), 0);
    run_case_opts("cmd_Q_code", "3Q 9", opts, five, strlen(five), "1\n2\n", 4, 9);

    // a, i, c
    run_case("cmd_a_gnu", "2a after2", "1\n2\n3\n", "1\n2\nafter2\n3\n");
    run_case("cmd_a_posix_multi", "1a\\\nL1\\\nL2", "a\nb\n", "a\nL1\nL2\nb\n");
    run_case("cmd_i_gnu", "2i before2", "1\n2\n3\n", "1\nbefore2\n2\n3\n");
    run_case("cmd_c_single", "2c REPL", "1\n2\n3\n", "1\nREPL\n3\n");
    run_case("cmd_c_range", "2,4c REPL", five, "1\nREPL\n5\n");
    run_case("cmd_c_open_eof", "4,99c REPL", five, "1\n2\n3\nREPL\n");

    // n, N
    run_case("cmd_n", "n;s/^/>/", "a\nb\nc\nd\n", "a\n>b\nc\n>d\n");
    run_case("cmd_N_pair", "N;s/\\n/ /", "a\nb\nc\nd\n", "a b\nc d\n");
    run_case("cmd_N_odd", "N;s/\\n/ /", "a\nb\nc\n", "a b\nc\n");

    // h, H, g, G, x (classic tac reverse lines!)
    run_case("cmd_hold_tac", "1!G;h;$!d", "a\nb\nc\n", "c\nb\na\n");
    run_case("cmd_hold_exchange", "h;s/a/A/;x;G;s/\\n/:/", "a\n", "a:A\n");
    run_case("cmd_H_g", "H;$g;$s/^\\n//;$!d", "a\nb\nc\n", "a\nb\nc\n");

    // =, l
    run_case_q("cmd_line_num", "/b/=", "a\nb\nc\nb\n", "2\n4\n");
    run_case_q("cmd_list", "l", "a\tb\\c\n", "a\\tb\\\\c$\n");

    // Labels & branches: : b t T
    run_case("cmd_branch_join", ":a;N;$!ba;s/\\n/,/g", "a\nb\nc\n", "a,b,c\n");
    run_case("cmd_test_t", ":loop;s/aa/a/;t loop", "aaaaa\n", "a\n");
    run_case("cmd_test_T", "s/foo/bar/;T skip;s/$/!/;:skip", "foo\nbaz\n", "bar!\nbaz\n");

    // Nested blocks & comments & #n
    run_case("cmd_nested_blocks", "2,4{ /3/!{ s/^/[/; s/$/]/; } }", five,
             "1\n[2]\n3\n[4]\n5\n");
    run_case("cmd_comments_hash_n", "#n\n# comment\n2p # inline?\n", "a\nb\nc\n", "b\n");
}

static void test_null_data(void) {
    csed_run_opts_t zopts = {.null_data = true};
    const char in[] = "foo\0bar\0foo\0";
    const char exp[] = "baz\0bar\0baz\0";
    run_case_opts("null_subst", "s/foo/baz/g", zopts, in, sizeof(in) - 1, exp, sizeof(exp) - 1, 0);

    const char exp_del[] = "bar\0";
    run_case_opts("null_del", "/foo/d", zopts, in, sizeof(in) - 1, exp_del, sizeof(exp_del) - 1, 0);

    csed_run_opts_t zqopts = {.null_data = true, .quiet = true};
    const char exp_p[] = "bar\0";
    run_case_opts("null_range_p", "2p", zqopts, in, sizeof(in) - 1, exp_p, sizeof(exp_p) - 1, 0);
}

static void test_fast_vs_vm_parity(void) {
    const char *sample = "alpha foo beta\nfoo bar baz\nno match here\nfoo at start\nend foo";
    size_t slen = strlen(sample);
    csed_run_opts_t def = {};
    csed_run_opts_t quiet = {.quiet = true};

    check_fast_matches_vm("parity_subst_g", "s/foo/QUUX/g", def, sample, slen);
    check_fast_matches_vm("parity_subst_empty_repl", "s/foo//g", def, sample, slen);
    check_fast_matches_vm("parity_translit", "y/aeiou/AEIOU/", def, sample, slen);
    check_fast_matches_vm("parity_lit_del", "/foo/d", def, sample, slen);
    check_fast_matches_vm("parity_lit_del_neg", "/foo/!d", def, sample, slen);
    check_fast_matches_vm("parity_lit_print", "/foo/p", quiet, sample, slen);
    check_fast_matches_vm("parity_lit_print_neg", "/foo/!p", quiet, sample, slen);
    check_fast_matches_vm("parity_range_p", "2,4p", quiet, sample, slen);
    check_fast_matches_vm("parity_range_p_single", "5p", quiet, sample, slen);
    check_fast_matches_vm("parity_range_p_oob", "9,12p", quiet, sample, slen);
    check_fast_matches_vm("parity_range_d", "2,4d", def, sample, slen);
    check_fast_matches_vm("parity_range_d_dollar", "3,$d", def, sample, slen);
    check_fast_matches_vm("parity_quit", "3q 5", def, sample, slen);
    check_fast_matches_vm("parity_quit_silent", "3Q 6", def, sample, slen);
    check_fast_matches_vm("parity_quit_oob", "99q 5", def, sample, slen);

    // Regex fast paths (prefilter prefix, interior, anchored, icase, no-prefilter) vs VM
    const char *log_sample =
        "ok status=200 foo\nerr status=abc status=404 bar\nplain line\n"
        "alpha_KEY_10 beta_KEY_20\nSTATUS=500 end\nno newline status=201";
    size_t llen = strlen(log_sample);
    csed_run_opts_t ere = {.extended = true};
    csed_run_opts_t ere_q = {.extended = true, .quiet = true};
    check_fast_matches_vm("parity_re_prefix_g", "s/status=([0-9]+)/code=\\1/g", ere, log_sample,
                          llen);
    check_fast_matches_vm("parity_re_prefix_gi", "s/status=([0-9]+)/code=\\1/gi", ere, log_sample,
                          llen);
    check_fast_matches_vm("parity_re_interior_g", "s/([a-z]+)_KEY_([0-9]+)/\\2:\\1/g", ere,
                          log_sample, llen);
    check_fast_matches_vm("parity_re_anchored", "s/^ok (.*)/OK:\\1/", ere, log_sample, llen);
    check_fast_matches_vm("parity_re_nth", "s/status=([0-9]+)/X/2", ere, log_sample, llen);
    check_fast_matches_vm("parity_re_nopf_g", "s/[0-9]+/NUM/g", ere, log_sample, llen);
    check_fast_matches_vm("parity_re_caseconv", "s/(status)=([0-9]+)/\\U\\1\\E:\\2/g", ere,
                          log_sample, llen);
    check_fast_matches_vm("parity_re_filter_d", "/status=[0-9]+/d", ere, log_sample, llen);
    check_fast_matches_vm("parity_re_filter_p", "/status=[0-9]+/p", ere_q, log_sample, llen);
    check_fast_matches_vm("parity_re_filter_Id", "/status=[0-9]+/Id", ere, log_sample, llen);
    check_fast_matches_vm("parity_re_filter_neg", "/status=[0-9]+/!p", ere_q, log_sample, llen);
    check_fast_matches_vm("parity_lit_ci_g", "s/status/ST/gi", def, log_sample, llen);
}

static void check_file_matches_stdin_and_vm(const char *name, const char *script,
                                          csed_run_opts_t opts, const char *in_path,
                                          const char *in_data, size_t in_len, const char *out_path) {
    csed_prog_t prog;
    char err[256] = {};
    if (!csed_parse_program(&prog, script, strlen(script), opts, err, sizeof(err))) {
        g_fail++;
        fprintf(stderr, "FAIL [%s]: parse failed: %s\n", name, err);
        return;
    }

    // 1. Reference via in-memory unbuffered VM
    csed_run_opts_t vm_opts = opts;
    vm_opts.unbuffered = true;
    ag_buf_t exp;
    ag_buf_init(&exp);
    int exp_code = 0;
    bool ok_vm = csed_exec_buffer(&prog, &vm_opts, in_data, in_len, &exp, &exp_code, err,
                                  sizeof(err));
    check_true(name, ok_vm);

    // 2. Execute on regular file path (256 KiB streaming path)
    int ofd = open(out_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    const char *inputs[1] = {in_path};
    int file_code = 0;
    bool ok_file = ofd >= 0 &&
                   csed_exec_files(&prog, &opts, inputs, 1, ofd, &file_code, err, sizeof(err));
    if (ofd >= 0) close(ofd);
    check_true(name, ok_file && file_code == exp_code);

    ag_buf_t got_file;
    ag_buf_init(&got_file);
    check_true(name, ag_read_file(out_path, &got_file));
    check_true(name, got_file.len == exp.len &&
                         (exp.len == 0 || memcmp(got_file.data, exp.data, exp.len) == 0));

    // 3. Execute via stdin pipe streaming and verify byte-for-byte parity
    int in_pipe[2];
    int out_pipe[2];
    check_true(name, pipe(in_pipe) == 0 && pipe(out_pipe) == 0);
    pid_t pid = fork();
    if (pid == 0) {
        close(in_pipe[1]);
        close(out_pipe[0]);
        (void)dup2(in_pipe[0], STDIN_FILENO);
        close(in_pipe[0]);
        int code = 0;
        bool ok = csed_exec_files(&prog, &opts, nullptr, 0, out_pipe[1], &code, err, sizeof(err));
        close(out_pipe[1]);
        _exit(ok ? code : 99);
    }
    close(in_pipe[0]);
    close(out_pipe[1]);

    pid_t feeder = fork();
    if (feeder == 0) {
        close(out_pipe[0]);
        (void)ag_write_all_fd(in_pipe[1], in_data, in_len);
        close(in_pipe[1]);
        _exit(0);
    }
    close(in_pipe[1]);

    ag_buf_t got_pipe;
    ag_buf_init(&got_pipe);
    check_true(name, ag_read_all_fd(out_pipe[0], &got_pipe));
    close(out_pipe[0]);

    int st1 = 0, st2 = 0;
    (void)waitpid(pid, &st1, 0);
    (void)waitpid(feeder, &st2, 0);
    int pipe_code = WIFEXITED(st1) ? WEXITSTATUS(st1) : -1;
    check_int(name, pipe_code, exp_code);
    check_true(name, got_pipe.len == exp.len &&
                         (exp.len == 0 || memcmp(got_pipe.data, exp.data, exp.len) == 0));

    ag_buf_destroy(&got_pipe);
    ag_buf_destroy(&got_file);
    ag_buf_destroy(&exp);
    csed_prog_destroy(&prog);
}

static void test_streaming_large_regular_files(void) {
    char tmp_dir[] = "/tmp/csed_stream_XXXXXX";
    if (mkdtemp(tmp_dir) == nullptr) {
        g_fail++;
        return;
    }

    char reg_path[256];
    char nul_path[256];
    char long_path[256];
    char part2_path[256];
    char empty_path[256];
    char out_path[256];
    char w_path[256];
    (void)snprintf(reg_path, sizeof(reg_path), "%s/reg.txt", tmp_dir);
    (void)snprintf(nul_path, sizeof(nul_path), "%s/nul.bin", tmp_dir);
    (void)snprintf(long_path, sizeof(long_path), "%s/longline.txt", tmp_dir);
    (void)snprintf(part2_path, sizeof(part2_path), "%s/part2.txt", tmp_dir);
    (void)snprintf(empty_path, sizeof(empty_path), "%s/empty.txt", tmp_dir);
    (void)snprintf(out_path, sizeof(out_path), "%s/out.txt", tmp_dir);
    (void)snprintf(w_path, sizeof(w_path), "%s/w.txt", tmp_dir);

    // 1. > 650 KiB regular file with lines crossing multiple 256 KiB chunks
    ag_buf_t reg;
    ag_buf_init(&reg);
    for (int i = 1; i <= 18000; ++i) {
        char line[96];
        int n = snprintf(line, sizeof(line), "line=%05d fn item_%d status=%d abc %s\n", i, i,
                         200 + (i % 7), (i % 50 == 0) ? "NEEDLE" : "plain");
        (void)ag_buf_append(&reg, line, (size_t)n);
    }
    check_true("stream_reg_size", reg.len > 650u * 1024u);
    int fd = open(reg_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    check_true("stream_write_reg", fd >= 0 && ag_write_all_fd(fd, reg.data, reg.len));
    if (fd >= 0) close(fd);

    struct {
        const char *name;
        const char *script;
        csed_run_opts_t opts;
    } reg_cases[] = {
        {"stream_fast_subst_g", "s/fn /func /g", {}},
        {"stream_fast_regex_subst", "s/status=([0-9]+)/code=\\1/g", {.extended = true}},
        {"stream_fast_translit", "y/abc/ABC/", {}},
        {"stream_fast_del", "/NEEDLE/d", {}},
        {"stream_fast_range_p", "100,200p", {.quiet = true}},
        {"stream_fast_range_d", "100,200d", {}},
        {"stream_fast_quit", "500q 7", {}},
        {"stream_fast_quit_silent", "500Q 9", {}},
        {"stream_vm_dollar_d", "$d", {}},
        {"stream_vm_dollar_p", "$p", {.quiet = true}},
        {"stream_vm_1_5p", "1,5p;10p", {.quiet = true}},
        {"stream_vm_N_join", "N;s/\\n/ | /", {}},
        {"stream_vm_N_P_D", "1,2000{N;P;D}", {.quiet = true}},
        {"stream_vm_q_code", "1000{s/fn /FUNC /;q 5}", {}},
        {"stream_vm_Q_code", "1000{s/fn /FUNC /;Q 6}", {}},
    };
    for (size_t i = 0; i < sizeof(reg_cases) / sizeof(reg_cases[0]); ++i) {
        check_file_matches_stdin_and_vm(reg_cases[i].name, reg_cases[i].script, reg_cases[i].opts,
                                        reg_path, reg.data, reg.len, out_path);
    }

    // Verify `w` command in VM on > 650 KiB regular file
    {
        char wscript[320];
        (void)snprintf(wscript, sizeof(wscript), "/NEEDLE/w %s", w_path);
        csed_prog_t prog;
        csed_run_opts_t opts = {};
        char err[256] = {};
        check_true("stream_w_parse",
                   csed_parse_program(&prog, wscript, strlen(wscript), opts, err, sizeof(err)));
        int ofd = open(out_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
        const char *inputs[1] = {reg_path};
        int code = 0;
        bool ok = ofd >= 0 &&
                  csed_exec_files(&prog, &opts, inputs, 1, ofd, &code, err, sizeof(err));
        if (ofd >= 0) close(ofd);
        check_true("stream_w_exec", ok && code == 0);

        ag_buf_t got_w;
        ag_buf_init(&got_w);
        check_true("stream_w_read", ag_read_file(w_path, &got_w));
        size_t nl_count = ag_simd_count_nl(got_w.data, got_w.len);
        check_true("stream_w_lines", nl_count == 18000u / 50u);
        ag_buf_destroy(&got_w);
        csed_prog_destroy(&prog);
    }

    // 2. > 650 KiB NUL-delimited (-z) regular file
    ag_buf_t nul;
    ag_buf_init(&nul);
    for (int i = 1; i <= 22000; ++i) {
        char rec[96];
        int n = snprintf(rec, sizeof(rec), "rec=%05d fn item_%d abc %s", i, i,
                         (i % 60 == 0) ? "NEEDLE" : "plain");
        (void)ag_buf_append(&nul, rec, (size_t)n);
        (void)ag_buf_append_ch(&nul, '\0');
    }
    check_true("stream_nul_size", nul.len > 650u * 1024u);
    fd = open(nul_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    check_true("stream_write_nul", fd >= 0 && ag_write_all_fd(fd, nul.data, nul.len));
    if (fd >= 0) close(fd);

    csed_run_opts_t zopts = {.null_data = true};
    csed_run_opts_t zqopts = {.null_data = true, .quiet = true};
    check_file_matches_stdin_and_vm("stream_z_subst", "s/fn /func /g", zopts, nul_path, nul.data,
                                    nul.len, out_path);
    check_file_matches_stdin_and_vm("stream_z_del", "/NEEDLE/d", zopts, nul_path, nul.data, nul.len,
                                    out_path);
    check_file_matches_stdin_and_vm("stream_z_range", "100,200p", zqopts, nul_path, nul.data,
                                    nul.len, out_path);
    check_file_matches_stdin_and_vm("stream_z_dollar_d", "$d", zopts, nul_path, nul.data, nul.len,
                                    out_path);
    check_file_matches_stdin_and_vm("stream_z_dollar_p", "$p", zqopts, nul_path, nul.data, nul.len,
                                    out_path);

    // 3. > 650 KiB regular file with a > 280 KiB single line (grow then shrink back)
    ag_buf_t longf;
    ag_buf_init(&longf);
    for (int i = 1; i <= 8000; ++i) {
        char line[64];
        int n = snprintf(line, sizeof(line), "pre=%05d fn alpha abc\n", i);
        (void)ag_buf_append(&longf, line, (size_t)n);
    }
    // Single 300 KiB line containing markers at start, middle, and end
    (void)ag_buf_append_str(&longf, "BIGLINE_START fn status=201 ");
    for (int i = 0; i < 15000; ++i) {
        (void)ag_buf_append_str(&longf, "0123456789abcdefghij");
    }
    (void)ag_buf_append_str(&longf, " fn status=404 BIGLINE_END\n");
    for (int i = 1; i <= 9000; ++i) {
        char line[64];
        int n = snprintf(line, sizeof(line), "post=%05d fn omega abc\n", i);
        (void)ag_buf_append(&longf, line, (size_t)n);
    }
    check_true("stream_long_size", longf.len > 650u * 1024u);
    fd = open(long_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    check_true("stream_write_long", fd >= 0 && ag_write_all_fd(fd, longf.data, longf.len));
    if (fd >= 0) close(fd);

    csed_run_opts_t def_opts = {};
    csed_run_opts_t ere_opts = {.extended = true};
    csed_run_opts_t q_opts = {.quiet = true};
    check_file_matches_stdin_and_vm("stream_long_subst", "s/fn /func /g", def_opts, long_path,
                                    longf.data, longf.len, out_path);
    check_file_matches_stdin_and_vm("stream_long_regex_subst", "s/status=([0-9]+)/code=\\1/g",
                                    ere_opts, long_path, longf.data, longf.len, out_path);
    check_file_matches_stdin_and_vm("stream_long_translit", "y/abc/ABC/", def_opts, long_path,
                                    longf.data, longf.len, out_path);
    check_file_matches_stdin_and_vm("stream_long_del", "/BIGLINE_START/d", def_opts, long_path,
                                    longf.data, longf.len, out_path);
    check_file_matches_stdin_and_vm("stream_long_range", "8000,8002p", q_opts, long_path,
                                    longf.data, longf.len, out_path);
    check_file_matches_stdin_and_vm("stream_long_vm_dollar_d", "$d", def_opts, long_path,
                                    longf.data, longf.len, out_path);
    check_file_matches_stdin_and_vm("stream_long_vm_subst", "s/BIGLINE_START/HUGE/;s/fn /FN /g",
                                    def_opts, long_path, longf.data, longf.len, out_path);
    check_file_matches_stdin_and_vm("stream_long_vm_N", "8001{N;s/\\n/ /}", def_opts, long_path,
                                    longf.data, longf.len, out_path);

    // 4. Multi-file `$` detection across two > 300 KiB files + trailing empty file
    ag_buf_t part2;
    ag_buf_init(&part2);
    for (int i = 1; i <= 10000; ++i) {
        char line[64];
        int n = snprintf(line, sizeof(line), "part2_line_%05d\n", i);
        (void)ag_buf_append(&part2, line, (size_t)n);
    }
    fd = open(part2_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    check_true("stream_write_p2", fd >= 0 && ag_write_all_fd(fd, part2.data, part2.len));
    if (fd >= 0) close(fd);
    fd = open(empty_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    check_true("stream_write_empty", fd >= 0);
    if (fd >= 0) close(fd);

    {
        csed_prog_t prog;
        csed_run_opts_t opts = {.quiet = true};
        char err[256] = {};
        check_true("stream_multi_parse", csed_parse_program(&prog, "$p", 2, opts, err, sizeof(err)));
        int ofd = open(out_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
        const char *inputs[3] = {reg_path, part2_path, empty_path};
        int code = 0;
        bool ok = ofd >= 0 &&
                  csed_exec_files(&prog, &opts, inputs, 3, ofd, &code, err, sizeof(err));
        if (ofd >= 0) close(ofd);
        check_true("stream_multi_exec", ok && code == 0);
        ag_buf_t got;
        ag_buf_init(&got);
        check_true("stream_multi_read", ag_read_file(out_path, &got));
        const char *exp_last = "part2_line_10000\n";
        check_eq_bytes("stream_multi_dollar", got.data, got.len, exp_last, strlen(exp_last));
        ag_buf_destroy(&got);
        csed_prog_destroy(&prog);
    }

    ag_buf_destroy(&part2);
    ag_buf_destroy(&longf);
    ag_buf_destroy(&nul);
    ag_buf_destroy(&reg);
    (void)unlink(reg_path);
    (void)unlink(nul_path);
    (void)unlink(long_path);
    (void)unlink(part2_path);
    (void)unlink(empty_path);
    (void)unlink(out_path);
    (void)unlink(w_path);
    (void)rmdir(tmp_dir);
}

static void test_parallel_large_file(void) {
    char tmp_dir[] = "/tmp/csed_par_XXXXXX";
    if (mkdtemp(tmp_dir) == nullptr) {
        g_fail++;
        return;
    }
    char in_path[256];
    char out_path[256];
    (void)snprintf(in_path, sizeof(in_path), "%s/big.log", tmp_dir);
    (void)snprintf(out_path, sizeof(out_path), "%s/out.log", tmp_dir);

    // > 4 MiB file (~5 MiB) to exercise multi-threaded bounded-ring parallel chunking
    ag_buf_t big;
    ag_buf_init(&big);
    for (int i = 0; i < 160000; ++i) {
        char line[64];
        int n = snprintf(line, sizeof(line), "row=%06d foo status=%d %s\n", i, 200 + (i % 7),
                         (i % 25 == 0) ? "NEEDLE" : "ok");
        (void)ag_buf_append(&big, line, (size_t)n);
    }
    check_true("par_big_size", big.len > 4u * 1024u * 1024u);

    int fd = open(in_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    check_true("par_write_in", fd >= 0 && ag_write_all_fd(fd, big.data, big.len));
    if (fd >= 0) close(fd);

    struct {
        const char *name;
        const char *script;
        csed_run_opts_t opts;
    } cases[] = {
        {"par_lit_subst_eq", "s/foo/BAR/g", {}},
        {"par_lit_subst_grow", "s/foo/LONGER_BAR/g", {}},
        {"par_lit_subst_shrink", "s/status=/s=/g", {}},
        {"par_re_subst", "s/status=([0-9]+)/code=\\1/g", {.extended = true}},
        {"par_re_subst_nopf", "s/[0-9]{3}/NUM/g", {.extended = true}},
        {"par_lit_del", "/NEEDLE/d", {}},
        {"par_lit_keep", "/NEEDLE/!d", {}},
        {"par_re_del", "/status=20[23]/d", {.extended = true}},
        {"par_re_print", "/status=20[23]/p", {.extended = true, .quiet = true}},
        {"par_re_del_nopf", "/[0-9]{6}/d", {.extended = true}},
        {"par_translit", "y/abc/XYZ/", {}},
    };

    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        csed_prog_t prog;
        char err[256] = {};
        check_true(cases[i].name,
                   csed_parse_program(&prog, cases[i].script, strlen(cases[i].script),
                                      cases[i].opts, err, sizeof(err)));

        // Reference via unbuffered VM
        csed_run_opts_t vm_opts = cases[i].opts;
        vm_opts.unbuffered = true;
        ag_buf_t exp;
        ag_buf_init(&exp);
        int exp_code = 0;
        check_true("par_vm_ref",
                   csed_exec_buffer(&prog, &vm_opts, big.data, big.len, &exp, &exp_code, err,
                                    sizeof(err)));

        // Parallel ring fast path on regular file
        int ofd = open(out_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
        const char *inputs[1] = {in_path};
        int par_code = 0;
        bool ok = ofd >= 0 &&
                  csed_exec_files(&prog, &cases[i].opts, inputs, 1, ofd, &par_code, err,
                                  sizeof(err));
        if (ofd >= 0) close(ofd);
        check_true("par_exec", ok && par_code == exp_code);

        ag_buf_t got;
        ag_buf_init(&got);
        check_true("par_read_out", ag_read_file(out_path, &got));
        check_true(cases[i].name,
                   got.len == exp.len &&
                       (exp.len == 0 || memcmp(got.data, exp.data, exp.len) == 0));

        ag_buf_destroy(&got);
        ag_buf_destroy(&exp);
        csed_prog_destroy(&prog);
    }

    // 2. >= 4.6 MiB file with a > 560 KiB giant line (creates empty intermediate 256 KiB slices)
    //    AND no trailing newline at EOF!
    char giant_path[256];
    char nul_path[256];
    char small_path[256];
    (void)snprintf(giant_path, sizeof(giant_path), "%s/giant.log", tmp_dir);
    (void)snprintf(nul_path, sizeof(nul_path), "%s/big_nul.bin", tmp_dir);
    (void)snprintf(small_path, sizeof(small_path), "%s/small.log", tmp_dir);

    ag_buf_t giant;
    ag_buf_init(&giant);
    for (int i = 0; i < 65000; ++i) {
        char line[64];
        int n = snprintf(line, sizeof(line), "pre=%06d fn alpha_%d abc %s\n", i, i % 19,
                         (i % 40 == 0) ? "NEEDLE" : "ok");
        (void)ag_buf_append(&giant, line, (size_t)n);
    }
    // Single ~600 KiB line spanning >2 full 256 KiB slices
    (void)ag_buf_append_str(&giant, "BIGLINE_START fn giant_head status=201 ");
    for (int i = 0; i < 30000; ++i) {
        (void)ag_buf_append_str(&giant, "0123456789abcdefghij");
    }
    (void)ag_buf_append_str(&giant, " fn giant_tail status=404 BIGLINE_END\n");
    for (int i = 0; i < 70000; ++i) {
        char line[64];
        int n = snprintf(line, sizeof(line), "post=%06d fn omega_%d abc %s\n", i, i % 17,
                         (i % 45 == 0) ? "NEEDLE" : "ok");
        (void)ag_buf_append(&giant, line, (size_t)n);
    }
    // Final line intentionally without trailing newline
    (void)ag_buf_append_str(&giant, "tail_no_nl fn final_item abc");
    check_true("par_giant_size", giant.len > 4500u * 1024u);

    fd = open(giant_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    check_true("par_write_giant", fd >= 0 && ag_write_all_fd(fd, giant.data, giant.len));
    if (fd >= 0) close(fd);

    struct {
        const char *name;
        const char *script;
        csed_run_opts_t opts;
    } giant_cases[] = {
        {"par_giant_subst_grow", "s/fn /func /g", {}},
        {"par_giant_subst_shrink", "s/BIGLINE_START/HUGE/g", {}},
        {"par_giant_re_cap", "s/fn ([a-z_]+)/func \\1/g", {.extended = true}},
        {"par_giant_del", "/BIGLINE_START/d", {}},
        {"par_giant_keep", "/BIGLINE_START/!d", {}},
        {"par_giant_del_fn", "/fn /d", {}},
        {"par_giant_translit", "y/abc/ABC/", {}},
    };

    for (size_t i = 0; i < sizeof(giant_cases) / sizeof(giant_cases[0]); ++i) {
        csed_prog_t prog;
        char err[256] = {};
        check_true(giant_cases[i].name,
                   csed_parse_program(&prog, giant_cases[i].script, strlen(giant_cases[i].script),
                                      giant_cases[i].opts, err, sizeof(err)));

        csed_run_opts_t vm_opts = giant_cases[i].opts;
        vm_opts.unbuffered = true;
        ag_buf_t exp;
        ag_buf_init(&exp);
        int exp_code = 0;
        check_true("par_giant_vm_ref",
                   csed_exec_buffer(&prog, &vm_opts, giant.data, giant.len, &exp, &exp_code, err,
                                    sizeof(err)));

        int ofd = open(out_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
        const char *inputs[1] = {giant_path};
        int par_code = 0;
        bool ok = ofd >= 0 &&
                  csed_exec_files(&prog, &giant_cases[i].opts, inputs, 1, ofd, &par_code, err,
                                  sizeof(err));
        if (ofd >= 0) close(ofd);
        check_true("par_giant_exec", ok && par_code == exp_code);

        ag_buf_t got;
        ag_buf_init(&got);
        check_true("par_giant_read_out", ag_read_file(out_path, &got));
        check_true(giant_cases[i].name,
                   got.len == exp.len &&
                       (exp.len == 0 || memcmp(got.data, exp.data, exp.len) == 0));

        ag_buf_destroy(&got);
        ag_buf_destroy(&exp);
        csed_prog_destroy(&prog);
    }

    // 3. >= 4.6 MiB -z NUL-delimited file with > 560 KiB giant NUL record + no trailing NUL
    ag_buf_t nulbig;
    ag_buf_init(&nulbig);
    for (int i = 0; i < 65000; ++i) {
        char rec[64];
        int n = snprintf(rec, sizeof(rec), "zpre=%06d fn z_%d status=%d %s", i, i % 13,
                         200 + (i % 5), (i % 50 == 0) ? "NEEDLE" : "ok");
        (void)ag_buf_append(&nulbig, rec, (size_t)n);
        (void)ag_buf_append_ch(&nulbig, '\0');
    }
    (void)ag_buf_append_str(&nulbig, "ZGIANT_START fn zgiant_a ");
    for (int i = 0; i < 30000; ++i) {
        (void)ag_buf_append_str(&nulbig, "abcdefghij0123456789");
    }
    (void)ag_buf_append_str(&nulbig, " fn zgiant_b ZGIANT_END");
    (void)ag_buf_append_ch(&nulbig, '\0');
    for (int i = 0; i < 65000; ++i) {
        char rec[64];
        int n = snprintf(rec, sizeof(rec), "zpost=%06d fn w_%d status=%d %s", i, i % 11,
                         200 + (i % 5), (i % 55 == 0) ? "NEEDLE" : "ok");
        (void)ag_buf_append(&nulbig, rec, (size_t)n);
        (void)ag_buf_append_ch(&nulbig, '\0');
    }
    (void)ag_buf_append_str(&nulbig, "ztail_no_nul fn zend abc");
    check_true("par_nul_size", nulbig.len > 4500u * 1024u);

    fd = open(nul_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    check_true("par_write_nul", fd >= 0 && ag_write_all_fd(fd, nulbig.data, nulbig.len));
    if (fd >= 0) close(fd);

    struct {
        const char *name;
        const char *script;
        csed_run_opts_t opts;
    } nul_cases[] = {
        {"par_z_subst", "s/fn /func /g", {.null_data = true}},
        {"par_z_re_cap", "s/fn ([a-z_]+)/func \\1/g", {.null_data = true, .extended = true}},
        {"par_z_del", "/NEEDLE/d", {.null_data = true}},
        {"par_z_translit", "y/abc/ABC/", {.null_data = true}},
    };

    for (size_t i = 0; i < sizeof(nul_cases) / sizeof(nul_cases[0]); ++i) {
        csed_prog_t prog;
        char err[256] = {};
        check_true(nul_cases[i].name,
                   csed_parse_program(&prog, nul_cases[i].script, strlen(nul_cases[i].script),
                                      nul_cases[i].opts, err, sizeof(err)));

        csed_run_opts_t vm_opts = nul_cases[i].opts;
        vm_opts.unbuffered = true;
        ag_buf_t exp;
        ag_buf_init(&exp);
        int exp_code = 0;
        check_true("par_z_vm_ref",
                   csed_exec_buffer(&prog, &vm_opts, nulbig.data, nulbig.len, &exp, &exp_code, err,
                                    sizeof(err)));

        int ofd = open(out_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
        const char *inputs[1] = {nul_path};
        int par_code = 0;
        bool ok = ofd >= 0 &&
                  csed_exec_files(&prog, &nul_cases[i].opts, inputs, 1, ofd, &par_code, err,
                                  sizeof(err));
        if (ofd >= 0) close(ofd);
        check_true("par_z_exec", ok && par_code == exp_code);

        ag_buf_t got;
        ag_buf_init(&got);
        check_true("par_z_read_out", ag_read_file(out_path, &got));
        check_true(nul_cases[i].name,
                   got.len == exp.len &&
                       (exp.len == 0 || memcmp(got.data, exp.data, exp.len) == 0));

        ag_buf_destroy(&got);
        ag_buf_destroy(&exp);
        csed_prog_destroy(&prog);
    }

    // 4. Multi-file input mixing small file (<256 KiB) + >= 4.5 MiB ring file + small file
    const char *small_txt = "header fn h1\nheader fn h2\n";
    fd = open(small_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    check_true("par_write_small", fd >= 0 && ag_write_all_fd(fd, small_txt, strlen(small_txt)));
    if (fd >= 0) close(fd);
    {
        csed_prog_t prog;
        csed_run_opts_t opts = {};
        char err[256] = {};
        const char *script = "s/fn /func /g";
        check_true("par_multi_parse",
                   csed_parse_program(&prog, script, strlen(script), opts, err, sizeof(err)));

        ag_buf_t combined;
        ag_buf_init(&combined);
        (void)ag_buf_append_str(&combined, small_txt);
        (void)ag_buf_append(&combined, giant.data, giant.len);
        (void)ag_buf_append_str(&combined, small_txt);

        csed_run_opts_t vm_opts = {.unbuffered = true};
        ag_buf_t exp;
        ag_buf_init(&exp);
        int exp_code = 0;
        check_true("par_multi_vm_ref",
                   csed_exec_buffer(&prog, &vm_opts, combined.data, combined.len, &exp, &exp_code,
                                    err, sizeof(err)));

        int ofd = open(out_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
        const char *inputs[3] = {small_path, giant_path, small_path};
        int par_code = 0;
        bool ok = ofd >= 0 && csed_exec_files(&prog, &opts, inputs, 3, ofd, &par_code, err,
                                              sizeof(err));
        if (ofd >= 0) close(ofd);
        check_true("par_multi_exec", ok && par_code == exp_code);

        ag_buf_t got;
        ag_buf_init(&got);
        check_true("par_multi_read_out", ag_read_file(out_path, &got));
        check_true("par_multi_eq",
                   got.len == exp.len &&
                       (exp.len == 0 || memcmp(got.data, exp.data, exp.len) == 0));

        ag_buf_destroy(&got);
        ag_buf_destroy(&exp);
        ag_buf_destroy(&combined);
        csed_prog_destroy(&prog);
    }

    ag_buf_destroy(&nulbig);
    ag_buf_destroy(&giant);
    ag_buf_destroy(&big);
    (void)unlink(in_path);
    (void)unlink(giant_path);
    (void)unlink(nul_path);
    (void)unlink(small_path);
    (void)unlink(out_path);
    (void)rmdir(tmp_dir);
}

static void test_files_r_w_and_streaming(void) {
    char tmp_dir[] = "/tmp/csed_test_XXXXXX";
    if (mkdtemp(tmp_dir) == nullptr) {
        g_fail++;
        return;
    }

    char in_path[256];
    char r_path[256];
    char w_path[256];
    (void)snprintf(in_path, sizeof(in_path), "%s/in.txt", tmp_dir);
    (void)snprintf(r_path, sizeof(r_path), "%s/inc.txt", tmp_dir);
    (void)snprintf(w_path, sizeof(w_path), "%s/out.txt", tmp_dir);

    int fd = open(in_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    check_true("open_in", fd >= 0);
    if (fd >= 0) {
        (void)ag_write_all_fd(fd, "one\ntwo\nthree\n", 14);
        close(fd);
    }

    fd = open(r_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    check_true("open_r", fd >= 0);
    if (fd >= 0) {
        (void)ag_write_all_fd(fd, "INCLUDED\n", 9);
        close(fd);
    }

    char script[512];
    (void)snprintf(script, sizeof(script), "2r %s\n/t/w %s\n", r_path, w_path);

    csed_prog_t prog;
    csed_run_opts_t opts = {};
    char err[256] = {};
    check_true("parse_rw", csed_parse_program(&prog, script, strlen(script), opts, err, sizeof(err)));

    char out_path[256];
    (void)snprintf(out_path, sizeof(out_path), "%s/stdout.txt", tmp_dir);
    int out_fd = open(out_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    check_true("open_out", out_fd >= 0);

    const char *inputs[1] = {in_path};
    int code = 0;
    bool ok = csed_exec_files(&prog, &opts, inputs, 1, out_fd, &code, err, sizeof(err));
    close(out_fd);
    check_true("exec_rw", ok && code == 0);

    ag_buf_t got_out;
    ag_buf_t got_w;
    ag_buf_init(&got_out);
    ag_buf_init(&got_w);
    check_true("read_out", ag_read_file(out_path, &got_out));
    check_true("read_w", ag_read_file(w_path, &got_w));

    const char *exp_out = "one\ntwo\nINCLUDED\nthree\n";
    const char *exp_w = "two\nthree\n";
    check_eq_bytes("rw_stdout", got_out.data, got_out.len, exp_out, strlen(exp_out));
    check_eq_bytes("rw_wfile", got_w.data, got_w.len, exp_w, strlen(exp_w));

    ag_buf_destroy(&got_out);
    ag_buf_destroy(&got_w);
    csed_prog_destroy(&prog);

    (void)unlink(in_path);
    (void)unlink(r_path);
    (void)unlink(w_path);
    (void)unlink(out_path);
    (void)rmdir(tmp_dir);
}

static void test_errors(void) {
    check_parse_error("err_unterm_re", "/abc", false);
    check_parse_error("err_unterm_s", "s/abc/def", false);
    check_parse_error("err_bad_s_flag", "s/a/b/Z", false);
    check_parse_error("err_y_len", "y/ab/xyz/", false);
    check_parse_error("err_unclosed_brace", "1{p", false);
    check_parse_error("err_extra_brace", "p}", false);
    check_parse_error("err_undef_label", "b nope", false);
    check_parse_error("err_unknown_cmd", "Z", false);
    check_parse_error("err_bad_regex_ere", "s/([a-z/x/", true);

    // Runtime error: empty regex with no prior regex
    csed_prog_t prog;
    csed_run_opts_t opts = {};
    char err[256] = {};
    bool parsed = csed_parse_program(&prog, "s//x/", 5, opts, err, sizeof(err));
    check_true("parse_empty_re", parsed);
    if (parsed) {
        ag_buf_t out;
        ag_buf_init(&out);
        int code = 0;
        bool ok = csed_exec_buffer(&prog, &opts, "abc\n", 4, &out, &code, err, sizeof(err));
        check_true("runtime_no_prev_re", !ok && err[0] != '\0');
        ag_buf_destroy(&out);
        csed_prog_destroy(&prog);
    }
}

static void test_streaming_pipes(void) {
    // Generate > 300 KiB payload so streaming 256 KiB chunks split mid-line and mid-match
    ag_buf_t big;
    ag_buf_init(&big);
    for (int i = 1; i <= 12000; ++i) {
        char line[64];
        int n = snprintf(line, sizeof(line), "line-%05d foo bar %s\n", i,
                         (i % 100 == 0) ? "NEEDLE" : "plain");
        (void)ag_buf_append(&big, line, (size_t)n);
    }

    const char *scripts[] = {
        "s/foo/QUUX/g",
        "y/abc/XYZ/",
        "/NEEDLE/d",
        "100,200p",
        "500q",
        "$p",
    };
    const bool quiets[] = {false, false, false, true, false, true};

    for (size_t s = 0; s < sizeof(scripts) / sizeof(scripts[0]); ++s) {
        csed_run_opts_t opts = {.quiet = quiets[s]};
        csed_prog_t prog;
        char err[256] = {};
        check_true("pipe_parse",
                   csed_parse_program(&prog, scripts[s], strlen(scripts[s]), opts, err,
                                      sizeof(err)));

        // Reference via in-memory VM (unbuffered = true forces VM)
        csed_run_opts_t vm_opts = opts;
        vm_opts.unbuffered = true;
        ag_buf_t exp;
        ag_buf_init(&exp);
        int exp_code = 0;
        check_true("pipe_ref",
                   csed_exec_buffer(&prog, &vm_opts, big.data, big.len, &exp, &exp_code, err,
                                    sizeof(err)));

        // Execute via real pipe on STDIN_FILENO using fork + pipe
        int in_pipe[2];
        int out_pipe[2];
        check_true("pipe_create", pipe(in_pipe) == 0 && pipe(out_pipe) == 0);

        pid_t pid = fork();
        if (pid == 0) {
            close(in_pipe[1]);
            close(out_pipe[0]);
            (void)dup2(in_pipe[0], STDIN_FILENO);
            close(in_pipe[0]);
            int code = 0;
            bool ok =
                csed_exec_files(&prog, &opts, nullptr, 0, out_pipe[1], &code, err, sizeof(err));
            close(out_pipe[1]);
            _exit(ok ? code : 99);
        }

        close(in_pipe[0]);
        close(out_pipe[1]);

        // Write input in a child-safe way: fork a writer or use small non-blocking?
        // Actually fork a tiny feeder so pipes never deadlock even if output > pipe buffer!
        pid_t feeder = fork();
        if (feeder == 0) {
            close(out_pipe[0]);
            (void)ag_write_all_fd(in_pipe[1], big.data, big.len);
            close(in_pipe[1]);
            _exit(0);
        }
        close(in_pipe[1]);

        ag_buf_t got;
        ag_buf_init(&got);
        check_true("pipe_read", ag_read_all_fd(out_pipe[0], &got));
        close(out_pipe[0]);

        int st1 = 0, st2 = 0;
        (void)waitpid(pid, &st1, 0);
        (void)waitpid(feeder, &st2, 0);

        check_eq_bytes(scripts[s], got.data != nullptr ? got.data : "", got.len,
                       exp.data != nullptr ? exp.data : "", exp.len);

        ag_buf_destroy(&got);
        ag_buf_destroy(&exp);
        csed_prog_destroy(&prog);
    }

    ag_buf_destroy(&big);
}

static void test_fuzz_regressions(void) {
    char err[256] = {};

    // 1. Infinite branch loop `:a;s/x/y/;ta;b a` must terminate with runtime error (no hang)
    {
        csed_prog_t prog;
        csed_run_opts_t opts = {};
        check_true("reg_loop_parse",
                   csed_parse_program(&prog, ":a;s/x/y/;ta;b a", 16, opts, err, sizeof(err)));
        ag_buf_t out;
        ag_buf_init(&out);
        int code = 0;
        bool ok = csed_exec_buffer(&prog, &opts, "xxx\n", 4, &out, &code, err, sizeof(err));
        check_true("reg_loop_fails_cleanly", !ok && strstr(err, "loop") != nullptr);
        ag_buf_destroy(&out);
        csed_prog_destroy(&prog);
    }

    // 2. Self-restarting `D` loop `s/$/\nx/;D` must terminate cleanly
    {
        csed_prog_t prog;
        csed_run_opts_t opts = {};
        const char *script = "s/$/\\nx/;D";
        check_true("reg_D_loop_parse",
                   csed_parse_program(&prog, script, strlen(script), opts, err, sizeof(err)));
        ag_buf_t out;
        ag_buf_init(&out);
        int code = 0;
        bool ok = csed_exec_buffer(&prog, &opts, "a\n", 2, &out, &code, err, sizeof(err));
        check_true("reg_D_loop_fails_cleanly", !ok && err[0] != '\0');
        ag_buf_destroy(&out);
        csed_prog_destroy(&prog);
    }

    // 3. Exponential pattern/hold growth `GGGGGGGGGGGxGGGGGGG` must hit space cap (no OOM)
    {
        csed_prog_t prog;
        csed_run_opts_t opts = {.null_data = true};
        const char *script = "GGGGGGGGGGGxGGGGGGG";
        const char input[] = "a\0b\0c\0d\0e\0f\0g\0h\0i\0j\0k\0l\0";
        check_true("reg_oom_parse",
                   csed_parse_program(&prog, script, strlen(script), opts, err, sizeof(err)));
        ag_buf_t out;
        ag_buf_init(&out);
        int code = 0;
        bool ok =
            csed_exec_buffer(&prog, &opts, input, sizeof(input) - 1, &out, &code, err, sizeof(err));
        check_true("reg_oom_bounded", !ok && err[0] != '\0');
        ag_buf_destroy(&out);
        csed_prog_destroy(&prog);
    }

    // 3b. Exponential D-restart + hold-append blowup `;h;Hgx;;;lG;;=;D` must terminate quickly
    {
        csed_prog_t prog;
        csed_run_opts_t opts = {};
        const char *script = ";h;Hgx;;;lG;;=;D";
        const char *input = "one\ntwo\nthree\n";
        check_true("reg_D_blowup_parse",
                   csed_parse_program(&prog, script, strlen(script), opts, err, sizeof(err)));
        ag_buf_t out;
        ag_buf_init(&out);
        int code = 0;
        bool ok = csed_exec_buffer(&prog, &opts, input, strlen(input), &out, &code, err,
                                   sizeof(err));
        check_true("reg_D_blowup_bounded", !ok && err[0] != '\0');
        ag_buf_destroy(&out);
        csed_prog_destroy(&prog);
    }

    // 4. Modulo-by-zero / huge line numbers / exact non-NUL-terminated buffers
    run_case("reg_step_zero", "0~0s/a/b/", "a\nb\n", "a\nb\n");
    run_case("reg_rel_tilde_zero", "1,~0s/a/b/", "a\na\n", "b\na\n");
    run_case("reg_huge_line_range", "1,999999999999999999999d", "a\nb\n", "");
    run_case("reg_huge_rel_plus", "1,+999999999999999999999s/a/b/", "a\na\n", "b\nb\n");

    // 5. UTF-8 multi-byte optional quantifier, inline modifier & PCRE2 verb prefilter soundness
    run_case_ere("reg_utf8_opt_prefilter", "s/\xc3\xa9?/X/g", "ab\n", "XaXbX\n");
#if defined(AGENTIC_HAVE_PCRE2) && AGENTIC_HAVE_PCRE2
    run_case_ere("reg_inline_icase_prefilter", "s/(?i)abc/X/g", "ABC\n", "X\n");
    run_case_ere("reg_pcre2_verb_prefilter", "s/(*ANYCRLF)foo/bar/g", "foo\r\nfoo\n", "bar\r\nbar\n");
    run_case_ere("reg_pcre2_verb_utf_prefilter", "s/(*UTF)foo/bar/g", "foo baz foo\n",
                 "bar baz bar\n");
#endif

    // 6. Exact heap-allocated non-NUL-terminated input slice (catches 1-byte OOB under ASan)
    {
        char *exact = (char *)malloc(5);
        check_true("reg_exact_alloc", exact != nullptr);
        if (exact != nullptr) {
            memcpy(exact, "a1b2c", 5);
            csed_run_opts_t opts = {.extended = true, .unbuffered = true};
            run_case_opts("reg_exact_non_nul", "s/[0-9]+/N/g", opts, exact, 5, "aNbNc", 5, 0);
            free(exact);
        }
    }

    // 7. Quadratic empty-regex subst inside D-restart + hold-exchange loop (`s/()//gi;x;G;p;D`)
    {
        csed_prog_t prog;
        csed_run_opts_t opts = {.extended = true, .null_data = true};
        const char *script = "s/()//gi;x;G;p;D";
        const char input[] = "fo\xff\xff\xf7\xff\xff\xff\xff\xff\xba\n";
        check_true("reg_subst_D_quadratic_parse",
                   csed_parse_program(&prog, script, strlen(script), opts, err, sizeof(err)));
        ag_buf_t out;
        ag_buf_init(&out);
        int code = 0;
        bool ok = csed_exec_buffer(&prog, &opts, input, sizeof(input) - 1, &out, &code, err,
                                   sizeof(err));
        check_true("reg_subst_D_quadratic_bounded", !ok && strstr(err, "loop") != nullptr);
        ag_buf_destroy(&out);
        csed_prog_destroy(&prog);
    }

    // 8. Catastrophic PCRE2 backtracking `(a+)+$` must terminate quickly via match_limit
    {
        const char *in = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa!\n";
        run_case_ere("reg_pcre2_backtrack_limit", "s/(a+)+$/X/", in, in);
    }

    // 9. GNU sed 4.9 `0r file`: prepends file contents before line 1
    {
        char hdr_path[] = "/tmp/csed_r5_0r_XXXXXX";
        int hfd = mkstemp(hdr_path);
        check_true("reg_0r_mkstemp", hfd >= 0);
        if (hfd >= 0) {
            const char *hdr = "HEADER1\nHEADER2\n";
            check_true("reg_0r_write", ag_write_all_fd(hfd, hdr, strlen(hdr)));
            close(hfd);

            char script[512];
            snprintf(script, sizeof(script), "0r %s", hdr_path);
            run_case("reg_0r_normal", script, "line1\nline2\n", "HEADER1\nHEADER2\nline1\nline2\n");
            run_case("reg_0r_empty_input", script, "", "");
            run_case_q("reg_0r_quiet", script, "line1\nline2\n", "HEADER1\nHEADER2\n");

            snprintf(script, sizeof(script), "0r %s\n1d", hdr_path);
            run_case("reg_0r_before_1d", script, "line1\nline2\n", "HEADER1\nHEADER2\nline2\n");

            snprintf(script, sizeof(script), "1d\n0r %s", hdr_path);
            run_case("reg_0r_after_1d", script, "line1\nline2\n", "line2\n");

            snprintf(script, sizeof(script), "0r %s\n1i\\INSERT", hdr_path);
            run_case("reg_0r_before_1i", script, "line1\n", "HEADER1\nHEADER2\nINSERT\nline1\n");

            snprintf(script, sizeof(script), "1i\\INSERT\n0r %s", hdr_path);
            run_case("reg_0r_after_1i", script, "line1\n", "INSERT\nHEADER1\nHEADER2\nline1\n");

            run_case("reg_0r_missing_file", "0r /tmp/csed_definitely_missing_r5_xyz", "a\n", "a\n");

            // Negated 0!r must be rejected at parse time
            csed_prog_t badp;
            csed_run_opts_t bopts = {};
            snprintf(script, sizeof(script), "0!r %s", hdr_path);
            check_true("reg_0r_negated_rejected",
                       !csed_parse_program(&badp, script, strlen(script), bopts, err, sizeof(err)));

            (void)unlink(hdr_path);
        }
    }
}

static void test_sandbox_and_separate(void) {
    // 1. --sandbox rejects r, R, w, W, e, s///w while allowing safe scripts
    {
        const char *blocked[] = {
            "r /etc/hosts",
            "R /etc/hosts",
            "w /tmp/csed_sb_out",
            "W /tmp/csed_sb_out",
            "s/a/b/w /tmp/csed_sb_out",
            "s/a/b/gw /tmp/csed_sb_out",
            "e echo hi",
        };
        for (size_t i = 0; i < sizeof(blocked) / sizeof(blocked[0]); ++i) {
            csed_prog_t prog;
            csed_run_opts_t sopts = {.sandbox = true};
            char err[256] = {};
            bool ok = csed_parse_program(&prog, blocked[i], strlen(blocked[i]), sopts, err,
                                         sizeof(err));
            check_true("sandbox_blocks_io",
                       !ok && strstr(err, "command disabled in --sandbox mode") != nullptr);
            if (ok) csed_prog_destroy(&prog);
        }

        // Safe scripts run fine under --sandbox
        csed_run_opts_t sopts = {.sandbox = true};
        run_case_opts("sandbox_safe_subst", "s/foo/bar/g", sopts, "foo foo\n", 8, "bar bar\n", 8,
                      0);
        run_case_opts("sandbox_safe_translit", "y/abc/ABC/", sopts, "abc\n", 4, "ABC\n", 4, 0);
        run_case_opts("sandbox_safe_hold", "1!G;h;$!d", sopts, "a\nb\nc\n", 6, "c\nb\na\n", 6, 0);

        // Regression: unsupported R/W/e commands in non-sandbox mode must fail as unknown commands
        // (must NOT fall through to 'd' / CSED_CMD_DELETE!)
        static const char *const unsup[] = {"R", "W", "e", "R /tmp/x", "W /tmp/x", "e id"};
        for (size_t i = 0; i < sizeof(unsup) / sizeof(unsup[0]); ++i) {
            csed_prog_t prog;
            csed_run_opts_t nopts = {.sandbox = false};
            char err[256] = {};
            bool ok = csed_parse_program(&prog, unsup[i], strlen(unsup[i]), nopts, err,
                                         sizeof(err));
            check_true("nonsandbox_rejects_RWe",
                       !ok && strstr(err, "unknown command") != nullptr);
            if (ok) csed_prog_destroy(&prog);
        }
    }

    // 2. -s / --separate resets line numbers, $, ranges, and hold space per file
    {
        char tmp_dir[] = "/tmp/csed_sep_XXXXXX";
        check_true("sep_mkdtemp", mkdtemp(tmp_dir) != nullptr);
        if (tmp_dir[0] != '\0') {
            char f1[256], f2[256], fe[256], fn[256], outp[256], wp[256];
            snprintf(f1, sizeof(f1), "%s/f1.txt", tmp_dir);
            snprintf(f2, sizeof(f2), "%s/f2.txt", tmp_dir);
            snprintf(fe, sizeof(fe), "%s/empty.txt", tmp_dir);
            snprintf(fn, sizeof(fn), "%s/nonl.txt", tmp_dir);
            snprintf(outp, sizeof(outp), "%s/out.txt", tmp_dir);
            snprintf(wp, sizeof(wp), "%s/w.txt", tmp_dir);

            int fd = open(f1, O_WRONLY | O_CREAT | O_TRUNC, 0644);
            check_true("sep_w_f1", fd >= 0 && ag_write_all_fd(fd, "a1\na2\na3\n", 9));
            if (fd >= 0) close(fd);
            fd = open(f2, O_WRONLY | O_CREAT | O_TRUNC, 0644);
            check_true("sep_w_f2", fd >= 0 && ag_write_all_fd(fd, "b1\nb2\nb3\n", 9));
            if (fd >= 0) close(fd);
            fd = open(fe, O_WRONLY | O_CREAT | O_TRUNC, 0644);
            check_true("sep_w_fe", fd >= 0);
            if (fd >= 0) close(fd);
            fd = open(fn, O_WRONLY | O_CREAT | O_TRUNC, 0644);
            check_true("sep_w_fn", fd >= 0 && ag_write_all_fd(fd, "x1\nx2", 5));
            if (fd >= 0) close(fd);

            struct {
                const char *name;
                const char *script;
                bool quiet;
                const char *inputs[3];
                size_t n_inputs;
                const char *exp;
                int exp_code;
            } cases[] = {
                {"sep_1p", "1p", true, {f1, f2, nullptr}, 2, "a1\nb1\n", 0},
                {"sep_dollar_p", "$p", true, {f1, f2, nullptr}, 2, "a3\nb3\n", 0},
                {"sep_empty_mid_dollar", "$p", true, {f1, fe, f2}, 3, "a3\nb3\n", 0},
                {"sep_1_2d", "1,2d", false, {f1, f2, nullptr}, 2, "a3\nb3\n", 0},
                {"sep_1i", "1i\\HDR", false, {f1, f2, nullptr}, 2, "HDR\na1\na2\na3\nHDR\nb1\nb2\nb3\n", 0},
                {"sep_eq", "=", true, {f1, f2, nullptr}, 2, "1\n2\n3\n1\n2\n3\n", 0},
                {"sep_open_range", "2,10p", true, {f1, f2, nullptr}, 2, "a2\na3\nb2\nb3\n", 0},
                {"sep_N_boundary", "N;s/\\n/+/", false, {f1, f2, nullptr}, 2, "a1+a2\na3\nb1+b2\nb3\n", 0},
                {"sep_q_stops_all", "2q 7", false, {f1, f2, nullptr}, 2, "a1\na2\n", 7},
                {"sep_nonl_dollar_p", "$p", true, {fn, f2, nullptr}, 2, "x2\nb3\n", 0},
                {"sep_nonl_empty", "p", true, {fn, fe, nullptr}, 2, "x1\nx2", 0},
            };

            for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
                csed_prog_t prog;
                csed_run_opts_t sopts = {.quiet = cases[i].quiet, .separate = true};
                char err[256] = {};
                check_true(cases[i].name, csed_parse_program(&prog, cases[i].script,
                                                             strlen(cases[i].script), sopts, err,
                                                             sizeof(err)));
                int ofd = open(outp, O_WRONLY | O_CREAT | O_TRUNC, 0644);
                int code = 0;
                bool ok = ofd >= 0 &&
                          csed_exec_files(&prog, &sopts, cases[i].inputs, cases[i].n_inputs, ofd,
                                          &code, err, sizeof(err));
                if (ofd >= 0) close(ofd);
                check_true(cases[i].name, ok);
                check_int(cases[i].name, code, cases[i].exp_code);
                ag_buf_t got;
                ag_buf_init(&got);
                check_true(cases[i].name, ag_read_file(outp, &got));
                check_eq_bytes(cases[i].name, got.data != nullptr ? got.data : "", got.len,
                               cases[i].exp, strlen(cases[i].exp));
                ag_buf_destroy(&got);
                csed_prog_destroy(&prog);
            }

            // `1w wp` with -s writes line 1 of BOTH files into wp without truncating on file 2
            {
                char wscript[320];
                snprintf(wscript, sizeof(wscript), "1w %s", wp);
                csed_prog_t prog;
                csed_run_opts_t sopts = {.quiet = true, .separate = true};
                char err[256] = {};
                check_true("sep_w_parse",
                           csed_parse_program(&prog, wscript, strlen(wscript), sopts, err,
                                              sizeof(err)));
                int ofd = open(outp, O_WRONLY | O_CREAT | O_TRUNC, 0644);
                const char *ins[2] = {f1, f2};
                int code = 0;
                bool ok = ofd >= 0 &&
                          csed_exec_files(&prog, &sopts, ins, 2, ofd, &code, err, sizeof(err));
                if (ofd >= 0) close(ofd);
                check_true("sep_w_exec", ok && code == 0);
                ag_buf_t gotw;
                ag_buf_init(&gotw);
                check_true("sep_w_read", ag_read_file(wp, &gotw));
                check_eq_bytes("sep_w_content", gotw.data, gotw.len, "a1\nb1\n", 6);
                ag_buf_destroy(&gotw);
                csed_prog_destroy(&prog);
            }

            unlink(f1);
            unlink(f2);
            unlink(fe);
            unlink(fn);
            unlink(outp);
            unlink(wp);
            rmdir(tmp_dir);
        }
    }
}

int main(void) {
    test_substitutions();
    test_translit();
    test_addresses();
    test_commands();
    test_null_data();
    test_fast_vs_vm_parity();
    test_streaming_large_regular_files();
    test_parallel_large_file();
    test_files_r_w_and_streaming();
    test_streaming_pipes();
    test_errors();
    test_fuzz_regressions();
    test_sandbox_and_separate();

    printf("csed_tests: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
