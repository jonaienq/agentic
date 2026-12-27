#!/usr/bin/env python3
"""Comprehensive, deduplicated, self-contained integration & parity test suite for cawk.

Consolidates:
  - Official onetrueawk/testdir parity cases (t.*, p.*, tt.*, T.*)
  - Blood bawk2 behavioral parity cases (value_parity, vm, array, fmt, num, opt,
    parser, record, regex_ere, spine, streams)
  - Multi-MB parallel pread() & whole-chunk SIMD fast-path (A..F) soundness &
    optional live differential cross-checks against system awk / bawk.

Strictly Python 3 stdlib-only; zero dependency on external test directories.
"""

import concurrent.futures
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

AWK = "/usr/bin/awk" if os.path.exists("/usr/bin/awk") else shutil.which("awk")
BAWK = "/opt/homebrew/bin/bawk" if os.path.exists("/opt/homebrew/bin/bawk") else shutil.which("bawk")

# Compact self-contained fixtures inspired by onetrueawk's test.countries & test.data
COUNTRIES = (
    "USSR\t8649\t275\tAsia\n"
    "Canada\t3852\t25\tNorth America\n"
    "China\t3705\t1032\tAsia\n"
    "USA\t3615\t237\tNorth America\n"
    "Brazil\t3286\t134\tSouth America\n"
    "India\t1267\t746\tAsia\n"
    "Mexico\t762\t78\tNorth America\n"
    "France\t211\t55\tEurope\n"
    "Japan\t144\t120\tAsia\n"
    "Germany\t96\t61\tEurope\n"
    "England\t94\t56\tEurope\n"
)

SAMPLE_DATA = (
    "alpha 10 2.5 red\n"
    "beta 20 -3.5 blue\n"
    "gamma 0 0.0 green\n"
    "delta 100 12.25 red\n"
    "alpha 5 1.5 blue\n"
)


def run_cmd(binary, args, stdin_data="", cwd=None, env=None):
    raw = stdin_data.encode("utf-8") if isinstance(stdin_data, str) else stdin_data
    run_env = os.environ.copy()
    run_env["LC_ALL"] = "C"
    if env:
        run_env.update(env)
    proc = subprocess.run(
        [binary, *args],
        input=raw,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=cwd,
        env=run_env,
        timeout=30,
    )
    return (
        proc.returncode,
        proc.stdout.decode("utf-8", errors="replace"),
        proc.stderr.decode("utf-8", errors="replace"),
    )


def assert_ok_cases(binary, cases):
    for name, args, inp, exp in cases:
        rc, out, err = run_cmd(binary, args, inp)
        assert rc == 0, f"{name}: rc={rc}, err={err!r}, out={out!r}"
        assert out == exp, f"{name}: got {out!r}, expected {exp!r}"
    return len(cases)


def assert_err_cases(binary, cases):
    for name, args, inp in cases:
        rc, out, err = run_cmd(binary, args, inp)
        assert rc != 0, f"{name}: expected non-zero exit, got rc=0, out={out!r}, err={err!r}"
    return len(cases)


# ============================================================================
# Suite 1: onetrueawk — Core Expressions, Operators, Precedence & Control Flow
# ============================================================================
def suite_ota_core_expr_control(binary, _tmp):
    cases = [
        # Arithmetic, unary, precedence, power right-associativity (t.arith, t.addops, t.pow)
        ("begin_hello", [r'BEGIN { print "hello", 42 }'], "", "hello 42\n"),
        ("arith_prec", ["BEGIN { print 1 + 2 * 3, (1 + 2) * 3, 17 % 5, -2 ^ 2, 2 ^ -3 }"], "", "7 9 2 -4 0.125\n"),
        ("pow_assoc", ["BEGIN { x = 2; x **= 3; print 2 ^ 3 ^ 2, 2 ** 4, x }"], "", "512 16 8\n"),
        ("neg_zero_canon", [r'BEGIN { x = -0.0; print x "", x + 0 }'], "", "0 0\n"),
        ("incdec_pre_post", ["BEGIN { a = 5; print a++, a, ++a, a--, a, --a }"], "", "5 6 7 7 6 5\n"),
        ("compound_ops", ["BEGIN { a = 10; a += 5; a -= 3; a *= 2; a /= 4; a %= 4; a ^= 3; print a }"], "", "8\n"),
        ("field_arr_inc", ["BEGIN { f[1] = 2 } { print $f[1]++, f[1] }"], "a b c\n", "b 3\n"),
        # Ternary, short-circuit && / ||, logical NOT (t.cond, t.if, t.logical)
        ("ternary_assoc", ["BEGIN { print 0 ? 1 : 1 ? 2 : 3, 1 ? 10 : 20 }"], "", "2 10\n"),
        ("short_circuit_and", ["BEGIN { x = 0; r = (0 && ++x); print r, x }"], "", "0 0\n"),
        ("short_circuit_or", ["BEGIN { x = 0; r = (1 || ++x); print r, x }"], "", "1 0\n"),
        ("short_circuit_assign", ["BEGIN { a = 1; b = 0; a && x = 7; b || y = 9; print x, y }"], "", "7 9\n"),
        ("logic_not_coerce", [r'BEGIN { print !0, !1, !"", !"0", !"a", !u }'], "", "1 0 1 0 0 1\n"),
        # Comparisons & string/numeric coercion (t.cmp, t.strcmp, t.numstr)
        ("cmp_lexical_vs_num", [r'BEGIN { print ("10" > "2"), (10 > 2), ("10" > 2), (10 == "10"), ("010" == 10) }'], "", "0 1 0 1 0\n"),
        ("cmp_field_strnum", [r'{ print ($1 < $2), ($1 == $3) }'], "2 10 02\n", "1 1\n"),
        ("convfmt_concat", [r'BEGIN { CONVFMT = "%.2f"; x = 1.5; print (x ""), (x == "1.50") }'], "", "1.50 1\n"),
        ("ofmt_print", [r'BEGIN { OFMT = "%.3f"; print 1.5, 2 }'], "", "1.500 2\n"),
        ("subsep_multidim", [r'BEGIN { SUBSEP = ":"; a[1,2] = "ok"; print ((1,2) in a), ("1:2" in a), a[1,2] }'], "", "1 1 ok\n"),
        # Control flow: if/else, while, do-while, for, break, continue (t.for, t.while, t.do, t.break)
        ("if_else_dangling", ['BEGIN { a = 1; b = 0; if (a) if (b) x = 1; else x = 2; print x }'], "", "2\n"),
        ("while_loop", ["BEGIN { i = 1; s = 0; while (i <= 5) { s += i; i++ } print s }"], "", "15\n"),
        ("do_while", ["BEGIN { i = 0; do { i++ } while (i < 3); print i }"], "", "3\n"),
        ("for_break_cont", ["BEGIN { s = 0; for (i = 1; i <= 10; i++) { if (i % 2 == 0) continue; if (i > 7) break; s += i } print s }"], "", "16\n"),
        ("for_empty_hdr", ["BEGIN { i = 0; for (;;) { if (++i == 4) break } print i }"], "", "4\n"),
        # Rules, default action, patterns, range patterns, next, nextfile (p.*, t.be, t.in*)
        ("default_print", ["1"], "a\nb\n", "a\nb\n"),
        ("regex_pat_rule", ["/red/ { print NR, $1 }"], SAMPLE_DATA, "1 alpha\n4 delta\n"),
        ("neg_regex_pat", ["!/Asia/ && NR <= 4 { print $1 }"], COUNTRIES, "Canada\nUSA\n"),
        ("range_pat_basic", ["/START/,/END/ { print }"], "0\nSTART\na\nEND\n1\n", "START\na\nEND\n"),
        ("range_pat_single_line", ["/START/,/END/ { print NR }"], "0\nSTART END\n1\n", "2\n"),
        ("range_pat_nr", ["NR==2,NR==3"], "a\nb\nc\nd\n", "b\nc\n"),
        ("next_stmt", ["/skip/ { next } { print }"], "a\nskip\nb\n", "a\nb\n"),
        ("multi_begin_end", ['BEGIN { s = "A" } BEGIN { s = s "B" } END { print s "C" } END { print "D" }'], "", "ABC\nD\n"),
        ("countries_agg", [r'BEGIN { FS = "\t" } { area[$4] += $2; pop[$4] += $3 } END { print area["Asia"], pop["Europe"] }'], COUNTRIES, "13765 172\n"),
        ("countries_filter_sort_free", [r'BEGIN { FS = "\t" } $2 > 3000 { n++; s += $3 } END { print n, s }'], COUNTRIES, "5 1703\n"),
    ]
    count = assert_ok_cases(binary, cases)

    # Exit status propagation & END interaction (t.exit, T.misc)
    rc, out, err = run_cmd(binary, ['BEGIN { print "B"; exit 7 } { print "M" } END { print "E" }'], "line\n")
    assert rc == 7 and out == "B\nE\n", f"exit_begin: rc={rc}, out={out!r}, err={err!r}"
    rc, out, err = run_cmd(binary, ['BEGIN { exit 4 } END { print "E"; exit; print "NO" }'])
    assert rc == 4 and out == "E\n", f"exit_end_preserves_code: rc={rc}, out={out!r}, err={err!r}"
    rc, out, err = run_cmd(binary, ['NR == 2 { exit 3 } END { print NR, $1 }'], "a\nb\nc\n")
    assert rc == 3 and out == "2 b\n", f"exit_main_keeps_rec: rc={rc}, out={out!r}, err={err!r}"
    count += 3

    return count


# ============================================================================
# Suite 2: onetrueawk — Fields, Records, FS, RS, OFS, ORS, NF & split()
# ============================================================================
def suite_ota_fields_records_split(binary, _tmp):
    cases = [
        # FS modes (T.split, t.f*, p.*)
        ("fs_default_ws", ["{ print $2, $1, NF }"], "  foo\tbar   baz  \n", "bar foo 3\n"),
        ("fs_default_empty_line", ["{ print NF }"], "   \t  \n", "0\n"),
        ("fs_single_char", ["-F,", '{ print NF, "[" $1 "][" $2 "][" $3 "]" }'], "a,b,\n", "3 [a][b][]\n"),
        ("fs_single_empty_line", ["-F,", "{ print NF }"], "\n", "0\n"),
        ("fs_regex", ["-F", "[:,]+", "{ print NF, $2 }"], "a::b,c\n", "3 b\n"),
        ("fs_empty_chars", ["-F", "", "{ print NF, $1, $4 }"], "abcd\n", "4 a d\n"),
        ("fs_mutate_after_d0", ['BEGIN { FS=":"; $0="a:bc:def"; FS="-"; print FS, $1, NF }'], "", "- a 3\n"),
        ("fs_space_literal_split", ['BEGIN { n = split(" a  b ", a, " "); print n, a[1], a[2] }'], "", "2 a b\n"),
        ("fs_space_regex_split", ['BEGIN { n = split(" a  b ", a, / /); print n, "[" a[1] "]", a[2], "[" a[3] "]", a[4] }'], "", "5 [] a [] b\n"),
        # OFS / ORS / $0 rebuild / NF mutations (t.nf, t.ofs, T.misc)
        ("ofs_rebuild", ['BEGIN { OFS=":"; $0="a b c"; $2="X"; OFS=","; print $0 }'], "", "a:X:c\n"),
        ("ors_custom", ['BEGIN { ORS="|" } { print $1 }'], "a\nb\nc\n", "a|b|c|"),
        ("nf_decr", ['BEGIN { OFS=":"; $0="a b c d e f"; NF=4; print NF, $0 }'], "", "4:a:b:c:d\n"),
        ("nf_incr", ['BEGIN { OFS="-"; $0="a b"; NF=4; print NF, "[" $0 "]" }'], "", "4-[a-b--]\n"),
        ("nf_zero", ['{ NF = 0; print NF, "[" $0 "]" }'], "a b c\n", "0 []\n"),
        ("assign_past_nf", ['BEGIN { OFS="," } { $5 = "Z"; print NF, $0 }'], "a b\n", "5,a,b,,,Z\n"),
        ("many_fields_250", ['{ print NF, $1, $125, $250 }'], " ".join(f"f{i}" for i in range(1, 251)) + "\n", "250 f1 f125 f250\n"),
        # RS modes (T.rs, t.rs*)
        ("rs_paragraph", ['BEGIN { RS="" } { print NR ":" NF ":" $1 ":" $NF }'], "a b\nc\n\nd e\n\n\nf\n", "1:3:a:c\n2:2:d:e\n3:1:f:f\n"),
        ("rs_paragraph_fs_colon", ['BEGIN { RS=""; FS=":" } { print NR, NF, $1, $2, $3 }'], "a:b\nc\n\nd:e\n", "1 3 a b c\n2 2 d e \n"),
        ("rs_single_pipe", ['BEGIN { RS="|" } { print NR, "[" $0 "]" }'], "a|b|c|", "1 [a]\n2 [b]\n3 [c]\n"),
        ("rs_multi_char", ['BEGIN { RS="::" } { print NR, "[" $0 "]" }'], "a::b::c", "1 [a]\n2 [b]\n3 [c]\n"),
        ("rs_regex", ['BEGIN { RS="[0-9]+" } { print NR, "[" $0 "]" }'], "a12b345c", "1 [a]\n2 [b]\n3 [c]\n"),
        ("rs_no_trailing_nl", ['{ print NR, $0 }'], "x\ny", "1 x\n2 y\n"),
        # split() edge cases (T.split, t.split*)
        ("split_basic", ['BEGIN { n = split("a:b:c", arr, ":"); print n, arr[1], arr[3] }'], "", "3 a c\n"),
        ("split_empty_sep", ['BEGIN { n = split("xyz", a, ""); print n, a[1], a[2], a[3] }'], "", "3 x y z\n"),
        ("split_reuse_shrink", ['BEGIN { split("1 2 3 4", a); n = split("x y", a); print n, length(a), (3 in a), a[2] }'], "", "2 2 0 y\n"),
        ("split_empty_str", ['BEGIN { n = split("", a, ","); print n, length(a) }'], "", "0 0\n"),
    ]
    count = assert_ok_cases(binary, cases)

    # Negative NF / field index must fail cleanly
    err_cases = [
        ("neg_nf", ["{ NF = -1 }"], "a b\n"),
        ("neg_field", ["{ i = -1; print $i }"], "a b\n"),
    ]
    count += assert_err_cases(binary, err_cases)
    return count


# ============================================================================
# Suite 3: onetrueawk — Regex, sub/gsub, Builtins, printf, Functions & Arrays
# ============================================================================
def suite_ota_regex_sub_builtins(binary, _tmp):
    cases = [
        # Regex / ERE (T.re, t.re*, t.match)
        ("re_intervals", ['BEGIN { print ("ac" ~ /ab{0}*c/), ("abc" ~ /ab{0}*c/), ("abbc" ~ /ab{1,}c/), ("aaa" ~ /a{2,3}/) }'], "", "1 0 1 1\n"),
        ("re_classes_brackets", [r'BEGIN { print ("a]b" ~ /[]x]/), ("a-b" ~ /[-x]/), ("12abc34" ~ /[[:alpha:]]+/), ("a/b" ~ "[/]"), ("a/b" ~ /[\/]/) }'], "", "1 1 1 1 1\n"),
        ("re_rev_range", ['BEGIN { s = "ab"; print gsub("[1z-a]", "X", s), s }'], "", "0 ab\n"),
        ("re_dot_nl_anchors", [r'BEGIN { print ("a\nb" ~ /a.b/), ("a\nb" ~ /^b/), ("a\nb" ~ /a$/) }'], "", "1 0 0\n"),
        ("re_lone_rparen", [r'BEGIN { print ("a)b" ~ /\)/), ("a)b" ~ ")") }'], "", "1 1\n"),
        ("match_rstart_rlen", ['BEGIN { p = match("abc123def", /[0-9]+/); print p, RSTART, RLENGTH }'], "", "4 4 3\n"),
        ("match_miss", ['BEGIN { p = match("abc", /[0-9]+/); print p, RSTART, RLENGTH }'], "", "0 0 -1\n"),
        # sub / gsub (T.sub, t.sub*, t.gsub*)
        ("sub_gsub_amp", ['BEGIN { s = "foo bar foo"; n1 = sub(/foo/, "[&]", s); n2 = gsub(/o/, "0", s); print n1, n2, s }'], "", "1 4 [f00] bar f00\n"),
        ("gsub_caret_notbol", ['BEGIN { s = "abc"; gsub(/^/, "X", s); print s }'], "", "Xabc\n"),
        ("gsub_back_amp", [r'BEGIN { s = "a"; gsub(/a/, "\\&", s); print s }'], "", "&\n"),
        ("gsub_bs2_amp", [r'BEGIN { s = "abc"; n = sub(/b/, "\\\\&", s); print n, s }'], "", "1 a\\bc\n"),
        ("gsub_bs3_amp", [r'BEGIN { s = "abc"; n = sub(/b/, "\\\\\\&", s); print n, s }'], "", "1 a\\&c\n"),
        ("gsub_zero_len_empty", ['BEGIN { s = "ab"; n = gsub(//, "x", s); print n, s }'], "", "3 xaxbx\n"),
        ("gsub_zero_len_astar", ['BEGIN { s = "bab"; n = gsub(/a*/, "X", s); print n, s }'], "", "3 XbXbX\n"),
        ("gsub_zero_len_aba", ['BEGIN { s = "aba"; n = gsub(/a*/, "X", s); print n, s }'], "", "2 XbX\n"),
        ("sub_default_d0", ['{ n = sub(/alpha/, "ALPHA"); print n, $0 }'], "alpha 1\nbeta 2\n", "1 ALPHA 1\n0 beta 2\n"),
        # String & math builtins (T.builtin, t.builtins, t.math, t.substr, t.index)
        ("length_forms", ['BEGIN { a[1]=1; a[2]=2; print length("hello"), length(""), length(a) }'], "", "5 0 2\n"),
        ("substr_bounds", ['BEGIN { print substr("abcdef", 2, 3), substr("abcdef", 4), substr("abcdef", 0, 2), substr("abc", 10, 2) }'], "", "bcd def ab \n"),
        ("index_cases", ['BEGIN { print index("banana", "nan"), index("banana", "xyz"), index("abc", "") }'], "", "3 0 1\n"),
        ("case_conv", ['BEGIN { print tolower("HeLLo 123!"), toupper("HeLLo 123!") }'], "", "hello 123! HELLO 123!\n"),
        ("math_builtins", [r'BEGIN { printf "%.4f %.4f %.4f %.0f %.4f %d %d\n", sqrt(2), sin(0), cos(0), exp(0), log(1), int(-3.9), int(3.9) }'], "", "1.4142 0.0000 1.0000 1 0.0000 -3 3\n"),
        ("atan2_pi", [r'BEGIN { printf "%.5f\n", 4 * atan2(1, 1) }'], "", "3.14159\n"),
        ("srand_deterministic", ['BEGIN { srand(42); a = rand(); srand(42); b = rand(); print (a == b), (a >= 0 && a < 1) }'], "", "1 1\n"),
        # printf / sprintf (T.printf, t.printf*, t.sprintf)
        ("printf_basic", [r'BEGIN { printf "%05d %.2f %-4s [%c]\n", 42, 3.14159, "ok", "" }'], "", "00042 3.14 ok   []\n"),
        ("printf_hex_float", [r'BEGIN { printf "%.1a %.1A\n", 42, 42 }'], "", "0x1.5p+5 0X1.5P+5\n"),
        ("printf_star_dyn", [r'BEGIN { printf "[%*.*d][%*.*s][%0*d]\n", 6, 3, 42, 5, 2, "abcd", 5, 7 }'], "", "[   042][   ab][00007]\n"),
        ("printf_flags_int", [r'BEGIN { printf "[%+d][% d][%#x][%#X][%#o][%.0d]\n", 5, 5, 15, 15, 8, 0 }'], "", "[+5][ 5][0xf][0XF][010][]\n"),
        ("sprintf_assign", [r'BEGIN { s = sprintf("%s=%03d", "id", 7); print s, length(s) }'], "", "id=007 6\n"),
        # Functions, recursion, locals, array parameters (T.func, t.fun*, funstack)
        ("func_recursion_fib", ["function fib(n) { return n <= 1 ? n : fib(n-1) + fib(n-2) } BEGIN { print fib(12) }"], "", "144\n"),
        ("func_array_param", ["function fill(a, n,   i) { for (i=1; i<=n; i++) a[i] = i*i } BEGIN { fill(x, 5); print x[1], x[5], length(x) }"], "", "1 25 5\n"),
        ("func_local_shadow", ["function f(x,   y) { y = x + 1; return y } BEGIN { y = 99; print f(10), y }"], "", "11 99\n"),
        ("func_omitted_args", ['function f(a, b) { return "[" a ":" b "]" } BEGIN { print f(1), f() }'], "", "[1:] [:]\n"),
        ("func_extra_args", ['function f(a) { return a * 2 } BEGIN { x = 0; print f(3, ++x), x }'], "", "6 1\n"),
        ("func_untyped_local_arr", [
            'function put(a) { a[1] = 42 } '
            'function wrap(  b) { put(b); return (1 in b) ":" b[1] ":" length(b) } '
            'BEGIN { print wrap(), wrap() }'
        ], "", "1:42:1 1:42:1\n"),
        ("func_next_inside_fn", ["function skip(x) { if (x == 2) next } { skip(NR); print NR }"], "a\nb\nc\n", "1\n3\n"),
        # Associative arrays (t.in*, t.delete*, t.array*)
        ("arr_in_delete", ['BEGIN { a["x"]=1; a["y"]=2; delete a["x"]; print ("x" in a), ("y" in a), length(a) }'], "", "0 1 1\n"),
        ("arr_delete_all", ['BEGIN { for (i=1; i<=50; i++) a[i]=i; delete a; print length(a), (1 in a) }'], "", "0 0\n"),
        ("arr_forin_sum", ['BEGIN { for (i=1; i<=20; i++) a["k" i] = i; s = 0; for (k in a) s += a[k]; print s }'], "", "210\n"),
    ]
    return assert_ok_cases(binary, cases)


# ============================================================================
# Suite 4: onetrueawk — CLI, I/O Redirections, Pipes, All 6 getline Forms
# ============================================================================
def suite_ota_cli_io_getline_redir(binary, tmp):
    work = Path(tmp) / "cli_io"
    work.mkdir(exist_ok=True)
    f1 = work / "f1.txt"
    f2 = work / "f2.txt"
    f1.write_text("a 1\nb 2\n")
    f2.write_text("c 3\nd 4\n")
    out_f = work / "out.txt"
    prog1 = work / "p1.awk"
    prog2 = work / "p2.awk"
    prog1.write_text("BEGIN { base = 10 }\n")
    prog2.write_text("{ s += $2 } END { print base + s }\n")

    count = 0

    # Multi-file FILENAME, FNR, NR
    rc, out, err = run_cmd(binary, ["{ print FILENAME, FNR, NR, $1 }", str(f1), str(f2)])
    assert rc == 0 and out == f"{f1} 1 1 a\n{f1} 2 2 b\n{f2} 1 3 c\n{f2} 2 4 d\n", f"multifile: {out!r} {err!r}"
    count += 1

    # Multiple -f files (T.-f-f)
    rc, out, err = run_cmd(binary, ["-f", str(prog1), "-f", str(prog2), str(f1), str(f2)])
    assert rc == 0 and out == "20\n", f"multi -f: rc={rc}, out={out!r}, err={err!r}"
    count += 1

    # nextfile across multiple files
    rc, out, err = run_cmd(binary, ["{ print FNR, $1; nextfile }", str(f1), str(f2)])
    assert rc == 0 and out == "1 a\n1 c\n", f"nextfile: rc={rc}, out={out!r}, err={err!r}"
    count += 1

    # -v escapes, between-file var=val, ARGC/ARGV (T.clv, T.argv)
    rc, out, err = run_cmd(binary, ["-v", "k=10", "-v", r"t=\t", "{ print k + $2, length(t) }", str(f1), "k=100", str(f2)])
    assert rc == 0 and out == "11 1\n12 1\n103 1\n104 1\n", f"-v/var=val: {out!r} {err!r}"
    count += 1

    rc, out, err = run_cmd(binary, ['BEGIN { print ARGC, ARGV[1], ARGV[2] }', "x", "y"])
    assert rc == 0 and out == "3 x y\n", f"argc/argv: {out!r} {err!r}"
    count += 1

    # ENVIRON read
    rc, out, err = run_cmd(binary, ['BEGIN { print ENVIRON["CAWK_TEST_ENV"] }'], env={"CAWK_TEST_ENV": "val_42"})
    assert rc == 0 and out == "val_42\n", f"environ: {out!r} {err!r}"
    count += 1

    # Output redirection >, >>, close(), fflush(), /dev/stdout, /dev/stderr (T.redir, T.close)
    rc, out, err = run_cmd(binary, [f'BEGIN {{ print "L1" > "{out_f}"; print "L2" >> "{out_f}"; close("{out_f}") }}'])
    assert rc == 0 and out_f.read_text() == "L1\nL2\n", f"redir: rc={rc}, err={err!r}"
    count += 1

    rc, out, err = run_cmd(binary, ['BEGIN { print "to_out" > "/dev/stdout"; print "to_err" > "/dev/stderr" }'])
    assert rc == 0 and out == "to_out\n" and err == "to_err\n", f"dev_stdio: rc={rc}, out={out!r}, err={err!r}"
    count += 1

    # All 6 getline forms (T.getline)
    gl_cases = [
        # 1. bare getline (updates $0, NF, NR, FNR)
        ("gl_bare", ['{ r = getline; print NR, r, NF, $0 }'], "r1\nr2 x\n", "2 1 2 r2 x\n"),
        # 2. getline var (keeps $0, updates NR, FNR)
        ("gl_var", ['{ r = (getline v); print NR, r, $0, "|", v }'], "r1\nr2\n", "2 1 r1 | r2\n"),
        # 3. getline < file (updates $0, NF; does NOT change NR)
        ("gl_from_file", [f'BEGIN {{ while ((getline < "{f1}") > 0) print NR, NF, $1; close("{f1}") }}'], "", "0 2 a\n0 2 b\n"),
        # 4. getline var < file
        ("gl_var_from_file", [f'BEGIN {{ while ((getline line < "{f1}") > 0) print line; close("{f1}") }}'], "", "a 1\nb 2\n"),
        # 5. cmd | getline
        ("gl_pipe_bare", ['BEGIN { c = "printf \'p1\\np2\\n\'"; while ((c | getline) > 0) print $1; close(c) }'], "", "p1\np2\n"),
        # 6. cmd | getline var
        ("gl_pipe_var", ['BEGIN { c = "printf \'x 10\\ny 20\\n\'"; while ((c | getline v) > 0) print v; close(c) }'], "", "x 10\ny 20\n"),
        # Missing file returns -1
        ("gl_missing_file", [f'BEGIN {{ print (getline x < "{work}/does_not_exist.txt") }}'], "", "-1\n"),
    ]
    count += assert_ok_cases(binary, gl_cases)

    # Output pipe |, close() wait status, system() (T.system, T.close)
    pipe_cases = [
        ("pipe_out_sort", ['BEGIN { cmd = "sort"; print "b" | cmd; print "a" | cmd; close(cmd) }'], "", "a\nb\n"),
        ("pipe_close_status", ['BEGIN { c = "exit 7"; print "hi" | c; st = close(c); print (st != 0) }'], "", "1\n"),
        ("system_ok_fail", ['BEGIN { print system("true"), (system("false") != 0) }'], "", "0 1\n"),
        ("fflush_all", ['BEGIN { print "ok"; print fflush(), fflush("") }'], "", "ok\n0 0\n"),
    ]
    count += assert_ok_cases(binary, pipe_cases)

    # CLI flags: --help, --version, --, -safe, invalid options (T.main, T.errmsg)
    assert run_cmd(binary, ["--version"])[0] == 0
    assert run_cmd(binary, ["--help"])[0] == 0
    rc, out, _ = run_cmd(binary, ["--", "BEGIN { print 99 }"])
    assert rc == 0 and out == "99\n"
    count += 3

    err_cases = [
        ("invalid_v", ["-v", "badarg", "BEGIN { print 1 }"], ""),
        ("safe_redir_out", ["-safe", f'BEGIN {{ print "x" > "{out_f}" }}'], ""),
        ("safe_system", ["-safe", 'BEGIN { system("true") }'], ""),
        ("safe_getline_file", ["-safe", f'BEGIN {{ getline x < "{f1}" }}'], ""),
        ("safe_pipe_in", ["-safe", 'BEGIN { "echo hi" | getline x }'], ""),
        ("div_by_zero", ["BEGIN { print 1 / 0 }"], ""),
        ("mod_by_zero", ["BEGIN { print 1 % 0 }"], ""),
        ("next_in_begin", ["function f() { next } BEGIN { f() }"], ""),
    ]
    count += assert_err_cases(binary, err_cases)
    return count


# ============================================================================
# Suite 5: bawk2 — Value Parity (90 checks) + VM/Parser/ERE/Fmt/Num/Streams
# ============================================================================
def suite_bawk2_value_parity_and_vm(binary, tmp):
    count = 0

    # 1. Full value_parity_tests.blood matrix: 18 templates x 5 storage slots = 90 tests!
    vp_templates = [
        ('__S__ = 10; print (__S__ > 9), (__S__ < 9), (__S__ == 10), (__S__ == "10"), (__S__ > "9"), (__S__ ? 1 : 0)', "x\n", "1 0 1 1 0 1\n"),
        ('__S__ = 0; print (__S__ == 0), (__S__ == "0"), (__S__ ? 1 : 0)', "x\n", "1 1 0\n"),
        ('__S__ = "10"; print (__S__ > 9), (__S__ < 9), (__S__ == "10"), (__S__ ? 1 : 0)', "x\n", "0 1 1 1\n"),
        ('__S__ = "0"; print (__S__ == 0), (__S__ == "0"), (__S__ ? 1 : 0)', "x\n", "1 1 1\n"),
        ('__S__ = "007"; print (__S__ == 7), (__S__ == "007"), (__S__ ? 1 : 0)', "x\n", "0 1 1\n"),
        ('__S__ = ""; print (__S__ == 0), (__S__ == ""), (__S__ ? 1 : 0)', "x\n", "0 1 0\n"),
        ('s0 = $2; s10 = $3; s7 = $4; __S__ = s0; a0 = (__S__ ? 1 : 0); __S__ = s10; a10 = (__S__ > 9); __S__ = s7; a7 = (__S__ == 7); print a0, a10, a7', "k 0 10 007\n", "0 1 1\n"),
        ('__S__ = "admin"; __S__ = missing["nope"]; print (__S__ == "admin"), (__S__ == 0), (__S__ == ""), (__S__ ? 1 : 0)', "x\n", "0 1 1 0\n"),
        (r'__S__ = 1 / 3; printf "%.12f\n", __S__ * 3', "x\n", "1.000000000000\n"),
        (r'__S__ = 1234567 * 1.5; printf "%.2f %d %d\n", __S__ + 0, (__S__ == 1851850.5), (__S__ > 1851850)', "x\n", "1851850.50 1 1\n"),
        ('v = $2; __S__ = v * 1; print (__S__ < 1000000), (__S__ == 1000000), (__S__ > 1000000)', "a 999999.70\nb 1000000.40\n", "1 0 0\n0 0 1\n"),
        (r'p = $2 * $3; __S__ = p; total += __S__; if (NR == 2) printf "%.2f\n", total', "laptop 13 949.99\ndesk 21 612.45\n", "25211.32\n"),
        ('OFMT = "%.2f"; __S__ = 1234567 * 1.5; print __S__', "x\n", "1851850.50\n"),
        ('__S__ = 1234567 * 1.5; CONVFMT = "%.1f"; print (__S__ ""), length(__S__), (__S__ == "1851850.5")', "x\n", "1851850.5 9 1\n"),
        (r'__S__ = 65; printf "[%c]\n", __S__', "x\n", "[A]\n"),
        (r'__S__ = "65"; printf "[%c]\n", __S__', "x\n", "[6]\n"),
        ('y = "ab" "cd"; __S__ = 9; ++__S__; y = __S__; print (__S__ > 9), (y > 9), (__S__ == y)', "x\n", "1 1 1\n"),
        ('__S__ = 10; sub(/9/, "X", __S__); b1 = (__S__ > 9); sub(/0/, "0", __S__); b2 = (__S__ > 9); print b1, b2', "x\n", "1 0\n"),
    ]
    slots = ["$0", "$1", "g", "l", "a[1]"]
    vp_cases = []
    for idx, (tmpl, inp, want) in enumerate(vp_templates, 1):
        for slot in slots:
            prog = tmpl.replace("__S__", slot)
            full = f"function __vp_run(  l) {{ {prog} }} {{ __vp_run() }}" if slot == "l" else f"{{ {prog} }}"
            vp_cases.append((f"vp_{idx}_{slot}", [full], inp, want))
    count += assert_ok_cases(binary, vp_cases)

    # 2. Unique behavioral cases from bawk2's vm/regex_ere/fmt/num/parser/array/record/streams/spine tests
    flush_file = Path(tmp) / "bawk2_flush_read.txt"
    bawk2_cases = [
        # Memory-safety & $0/$k rebuild provenance (vm_tests.blood)
        ("b2_gsub_f1_print_d0", ['BEGIN { $0 = 123; n = gsub(/2/, "9", $1); print n, $1, $0 }'], "", "1 193 193\n"),
        ("b2_print_f2_then_d0", ['BEGIN { $0 = "a b"; $1 = "X"; print $2, $0 }'], "", "b X b\n"),
        ("b2_ofmt_f2", ['BEGIN { OFMT = "%.3f" } { $2 = 1.5; print $2 }'], "x y z\n", "1.500\n"),
        ("b2_d0_ofmt_bare_print", ['{ OFMT = "%.2f"; $0 = $1 * $2; print $0; print }'], "1234567 1.5\n", "1851850.50\n1851850.50\n"),
        ("b2_d0_convfmt_ops", [
            r'{ $0=$1*$2; CONVFMT="%.1f"; a[$0]=1; n=split($0, p, "."); '
            r'print $0 "", length(), length($0), ($0=="1851850.5"), ("1851850.5" in a), '
            r'index($0, "0.5"), n, p[1], p[2], ($0 ~ /0\.5/), tolower($0), toupper($0) }'
        ], "1234567 1.5\n", "1851850.5 9 9 1 1 7 2 1851850 5 1 1851850.5 1851850.5\n"),
        ("b2_d0_convfmt_sub", [r'{ $0=$1*$2; CONVFMT="%.1f"; print sub(/0\.5/, "X"), $0 }'], "1234567 1.5\n", "1 185185X\n"),
        ("b2_d0_convfmt_split_nf", ['BEGIN { FS="3"; CONVFMT="%.2f"; $0=1/3; CONVFMT="%.8f"; print NF }'], "", "3\n"),
        ("b2_d0_f1_rebuild_str", ['{ $0=$1*$2; $1=$1; print ($0>9) }'], "5 2\n", "0\n"),
        ("b2_d0_nf_nf_str", ['{ $0=$1*$2; NF=NF; print ($0>9) }'], "5 2\n", "0\n"),
        ("b2_d0_sub_provenance", ['{ $0=$1*$2; sub(/9/,"X"); a=($0>9); sub(/0/,"0"); b=($0>9); print a, b }'], "5 2\n", "1 0\n"),
        ("b2_d0_getline_resets", ['{ $0=10; getline; print ($0>9) }'], "x\n2\n", "0\n"),
        # POSIX ERE leftmost-longest alternation (regex_ere_tests.blood)
        ("b2_re_ll_1", ['BEGIN { match("ab", /a|ab/); print RSTART, RLENGTH }'], "", "1 2\n"),
        ("b2_re_ll_2", ['BEGIN { match("zabc", /a|ab|abc/); print RSTART, RLENGTH }'], "", "2 3\n"),
        ("b2_re_ll_3", ['BEGIN { match("xxdoghouseyy", /dog|doghouse|zzz/); print RSTART, RLENGTH }'], "", "3 8\n"),
        ("b2_re_ll_4", ['BEGIN { match("abc", /(a|ab)(c|bc)/); print RSTART, RLENGTH }'], "", "1 3\n"),
        ("b2_re_ll_5", ['BEGIN { match("abc", /(ab|a)(b|bc)/); print RSTART, RLENGTH }'], "", "1 3\n"),
        ("b2_re_ll_6", ['BEGIN { match("ab", /b*|a/); print RSTART, RLENGTH }'], "", "1 1\n"),
        ("b2_re_ll_sub", ['BEGIN { s = "xxdoghouseyy"; sub(/dog|doghouse/, "CAT", s); print s }'], "", "xxCATyy\n"),
        # Parser & precedence edge cases (parser_tests.blood, vm_tests.blood)
        ("b2_rhs_assign_relop", ['BEGIN { a == b = 1; print a, b }'], "", " 1\n"),
        ("b2_prefix_inc_concat_1", ['BEGIN { b = 1; c = 8; print ++b ++c, b, c }'], "", "29 2 9\n"),
        ("b2_prefix_inc_concat_2", ['BEGIN { b = 1; c = 8; print --b --c, b, c }'], "", "07 0 7\n"),
        ("b2_prefix_inc_concat_3", ['BEGIN { b = 1; c = 8; print ++b --c, b++ ++c, b, c }'], "", "27 28 3 8\n"),
        ("b2_prefix_inc_concat_4", ['BEGIN { $0 = "3 4 5"; i = 1; print ++$1 ++i, $++i++, $0 }'], "", "42 5 4 4 6\n"),
        ("b2_prefix_inc_pow", ['BEGIN { b = 2; print ++b^2, -++b --b }'], "", "9 -43\n"),
        # CLI option ordering & -e (vm_tests.blood)
        ("b2_cli_v_then_F", ["-v", "FS=:", "-F,", "{ print NF }"], "a,b,c:d\n", "3\n"),
        ("b2_cli_F_then_v", ["-F,", "-v", "FS=:", "{ print NF }"], "a,b,c:d\n", "2\n"),
        ("b2_cli_multi_e", ["-e", "BEGIN { a = 3 }", "-e", "BEGIN { print a * 7 }"], "", "21\n"),
        # Arrays & for-in mutation (array_tests.blood, vm_tests.blood)
        ("b2_forin_delete_all", ['BEGIN { a[1]=1; a[2]=2; a[3]=3; c=0; for (k in a) { c++; delete a } print c, length(a) }'], "", "1 0\n"),
        ("b2_forin_delete_self", ['BEGIN { split("x y z", a); delete a[2]; s=0; for (k in a) { s++; delete a[k] } print s, length(a) }'], "", "2 0\n"),
        ("b2_arr_5000_churn", ['BEGIN { for (i=1; i<=5000; i++) a["k" i] = i; for (i=1; i<=5000; i+=2) delete a["k" i]; print length(a), a["k5000"], ("k4999" in a) }'], "", "2500 5000 0\n"),
        # Numeric / IEEE-754 i53 & -0.0 & fmt edge cases (num_tests.blood, fmt_tests.blood)
        ("b2_i53_round_even", [r'BEGIN { s = 9007199254740990; for (i = 1; i <= 4; i++) s += 1; printf "%.0f\n", s }'], "", "9007199254740992\n"),
        ("b2_i53_step2", [r'BEGIN { s = 9007199254740990; for (i = 1; i <= 4; i++) s += 2; printf "%.0f\n", s }'], "", "9007199254740998\n"),
        ("b2_neg_zero_mul", [r'BEGIN { s = 0; for (i = 0; i <= 10; i++) { x = i * (-3); if (i == 0) printf "%.1f ", x; s += x } print s }'], "", "-0.0 -165\n"),
        ("b2_fmt_pad_d", [r'BEGIN { printf "[%08d][%08d][%+08d][% 08d][%-08d][%08.3d][%+ d]\n", 42, -42, 42, 42, 42, 42, 3 }'], "", "[00000042][-0000042][+0000042][ 0000042][42      ][     042][+3]\n"),
        ("b2_fmt_zero_prec", [r'BEGIN { printf "[%.0d][%.d][%+.0d][%5.0d][%05.0d]\n", 0, 0, 0, 0, 0 }'], "", "[][][+][     ][     ]\n"),
        ("b2_fmt_hex_alt", [r'BEGIN { printf "%#x|%#X|%#x|%#.0x|%#06x|%#6.3x\n", 255, 255, 0, 0, 10, 10 }'], "", "0xff|0XFF|0||0x000a| 0x00a\n"),
        ("b2_fmt_oct_alt", [r'BEGIN { printf "%#o|%#.0o|%#.3o|%#o|%#05o|[%#5.3o]\n", 0, 0, 0, 8, 8, 8 }'], "", "0|0|000|010|00010|[  010]\n"),
        ("b2_fmt_a_pad", [r'BEGIN { printf "[%012.2a][%012.2A]\n", 1.5, -1.5 }'], "", "[0x0001.80p+0][-0X001.80P+0]\n"),
        ("b2_fmt_c_split_strnum", [r'BEGIN { n = split("65,beta,", a, ","); printf "%d:%c:%s:[%s]\n", n, a[1], a[2], a[3] }'], "", "3:A:beta:[]\n"),
        # Streams: flush open output file before reading same path (streams_tests.blood)
        ("b2_stream_flush_before_read", [f'BEGIN {{ f = "{flush_file}"; print "hello" > f; r = (getline x < f); print r, x; close(f) }}'], "", "1 hello\n"),
        # String CoW & aliasing (spine_tests.blood, vm_tests.blood)
        ("b2_str_cow_concat", ['BEGIN { s = ""; for (i = 0; i < 1000; i++) s = s "a"; t = s; s = s "b"; print length(t), length(s) }'], "", "1000 1001\n"),
        ("b2_self_concat", ['BEGIN { s = "ab"; s = s s; s = s s; print s }'], "", "abababab\n"),
    ]
    count += assert_ok_cases(binary, bawk2_cases)

    # 3. Error / rejection cases from bawk2 (parser_tests.blood, vm_tests.blood)
    bawk2_errs = [
        ("b2_err_print_empty_parens", ["BEGIN { print () }"], ""),
        ("b2_err_paren_inc", ["BEGIN { (a)++ }"], ""),
        ("b2_err_split_paren_arr", ["BEGIN { split(s, (a)) }"], ""),
        ("b2_err_fn_builtin_name", ["function int() {}"], ""),
        ("b2_err_fn_special_var", ["function NF() {}"], ""),
        ("b2_err_fn_param_same_as_fn", ["function f(f) {}"], ""),
        ("b2_err_fn_param_builtin", ["function f(length) {}"], ""),
        ("b2_err_arr_param_as_scalar", ["function g(x){x[1]=1} function h(b){g(b); return b+0} function f(a){h(a)} BEGIN{f()}"], ""),
        ("b2_err_global_arr_as_scalar", ["BEGIN { a[1] = 1; print a + 0 }"], ""),
    ]
    count += assert_err_cases(binary, bawk2_errs)
    return count


# ============================================================================
# Suite 6: Fast-Path Soundness (bawk2 opt/vm) + Multi-MB Parallel pread() A..F
# ============================================================================
def suite_fast_paths_parallel_soundness(binary, tmp):
    work = Path(tmp) / "fast"
    work.mkdir(exist_ok=True)
    count = 0

    # 1. Soundness edge cases for fast paths A..F (empty input, 0 hits, -0.0, i53, BEGIN/END interactions)
    soundness_cases = [
        ("fp_empty_sum", ["{ s += $1 } END { print s }"], "", "\n"),
        ("fp_empty_sum_uninit", ['{ s += $6 } END { print (s == "") }'], "", "1\n"),
        ("fp_sum_no_nl", ["{ s += $2 } END { print s }"], "a 10\nb 20\nc 30", "60\n"),
        ("fp_sum_prefix_mix", ["{ s += $1 } END { print s }"], "12abc\n-5\n2.5\n0500\n\nxyz\n", "509.5\n"),
        ("fp_sum_begin_ofmt", ['BEGIN { OFMT = "%.1f" } { s += $1 } END { print s }'], "1.25\n2.25\n", "3.5\n"),
        ("fp_sum_i53", [r'BEGIN { s = 9007199254740990 } { s += $1 } END { printf "%.0f\n", s }'], "1\n1\n1\n1\n10\n", "9007199254741002\n"),
        ("fp_sum_end_nf_d0", ["{ s += $1 } END { print s, NF, $0 }"], "10 20\n30 40 50\n", "40 3 30 40 50\n"),
        ("fp_grp_begin_init", ['BEGIN { a["x"] = "10"; a["y"] = "2.5" } { a[$1] += $2 } END { print length(a), a["x"], a["y"] }'], "x 1\nx 4\ny 1.5\ny 2\n", "2 15 6\n"),
        ("fp_grp_tombstone", ['BEGIN { a["1"] = 0; a["w"] = 9; delete a["w"] } { a[$1] += $2 } END { print length(a), a["1"], a["2"] }'], "1 4\n2 5\n1 6\n", "2 10 5\n"),
        ("fp_lit_dup_same_line", ["/orders/ { c++ } END { print c }"], "orders orders\nno\norders", "2\n"),
        ("fp_lit_zero_hits_uninit", ['/orders/ { c++ } END { print (c == ""), NR }'], "a\nb\nc", "1 3\n"),
        ("fp_lit_end_nf", ["/orders/ { c++ } END { print c, NR, NF }"], "x orders y\na b\n", "1 2 2\n"),
        ("fp_lit_begin_neg", ["BEGIN { c = -2 } /orders/ { c++ } END { print c, NR }"], "orders\nno\norders\norders\n", "1 4\n"),
        ("fp_lit_begin_frac", ["BEGIN { c = 0.5 } /orders/ { c++ } END { print c, NR }"], "orders\nno\norders\n", "2.5 3\n"),
        ("fp_lit_i53", [r'BEGIN { c = 9007199254740991 } /orders/ { c++ } END { printf "%.0f %d\n", c, NR }'], "no\norders\nno\norders\n", "9007199254740992 4\n"),
        ("fp_lit_rs_in_needle", ['BEGIN { RS = ":" } /a:b/ { print NR }'], "x:a:b:y", ""),
        ("fp_sub_disables_sum", ['{ sub(/1/, "9", $1); s += $1 } END { print s }'], "1\n2\n", "11\n"),
        ("fp_exit_disables_sum", ["{ s += $1; if (NR == 2) exit } END { print s }"], "10\n20\n30\n", "30\n"),
        ("fp_getline_disables_sum", ["{ getline x; s += $1 } END { print s }"], "1\n2\n3\n4\n", "4\n"),
        # CAWK_FAST_SUM_NF soundness edge cases
        ("fp_nf_empty_file", ['{ w += NF } END { print NR, (w == "") }'], "", "0 1\n"),
        ("fp_nf_empty_lines", ['{ w += NF } END { print NR, w, (w == "") }'], "\n\n\n", "3 0 0\n"),
        ("fp_nf_ws_only_lines", ["{ w += NF } END { print NR, w }"], "  \t \n\t\n", "2 0\n"),
        ("fp_nf_trailing_no_nl", ["{ w += NF } END { print NR, w }"], "a b c\n  d\te", "2 5\n"),
        ("fp_nf_tab_edges", ["-F", "\t", "{ w += NF } END { print NR, w }"], "\n\t\na\tb\t\nc", "4 6\n"),
        ("fp_nf_begin_neg", ["BEGIN { w = 100 } { w -= NF } END { print NR, w }"], "a b\nc d e\n", "2 95\n"),
        # CAWK_FAST_PRED_AGG soundness edge cases
        ("fp_pa_empty_file", ['$1 >= 500 { n++; s += $2 } END { print NR, (n == ""), (s == "") }'], "", "0 1 1\n"),
        ("fp_pa_zero_hits", ['$1 >= 500 { n++; s += $2 } END { print NR, (n == ""), (s == "") }'], "200 10\n404 20\n", "2 1 1\n"),
        ("fp_pa_header_lexical", ["$1 >= 500 { n++; s += $2 } END { print n, s }"], "status bytes\n200 10\n500 20\n503 30", "3 50\n"),
        ("fp_pa_nr_skip_header", ["NR > 1 && $1 >= 500 { n++; s += $2 } END { print n, s }"], "status bytes\n200 10\n500 20\n503 30", "2 50\n"),
        ("fp_pa_missing_field_ge", ["$3 >= 500 { n++ } END { print (n == \"\"), NR }"], "a b\nc d\n", "1 2\n"),
        ("fp_pa_missing_field_lt", ["$3 < 500 { n++ } END { print n, NR }"], "a b\nc d 600\n", "1 2\n"),
        ("fp_pa_frac_and_promote", ["$1 > 1.5 { n++; s += $2 } END { printf \"%d %.2f\\n\", n, s }"], "1 10\n2 10\n3 2.5\n4 3.25", "3 15.75\n"),
        ("fp_pa_neg_and_prefix", ["$1 < -5 { n++; s += $2 } END { print n, s }"], "-10 12abc\n-5 99\n-6 xyz\n-7 -4\n", "3 8\n"),
        ("fp_pa_nr_bounds", ["NR <= 2 && $1 == 500 { n++ } END { print n, NR }"], "500\n200\n500\n500\n", "1 4\n"),
        ("fp_pa_nr_eq", ["NR == 3 { n += 5; s += $2 } END { print n, s, NR }"], "a 1\nb 2\nc 30\nd 4\n", "5 30 4\n"),
        ("fp_pa_same_field", ["$2 >= 50 { n++; s += $2 } END { print n, s }"], "a 10\nb 50\nc 75\n", "2 125\n"),
        ("fp_pa_earlier_field", ["$3 == 500 { n++; s += $1 } END { print n, s }"], "10 x 500\n20 y 200\n30 z 500", "2 40\n"),
        ("fp_pa_tab_nr_eq", ["-F", "\t", "NR > 1 && $2 == 500 { n++; s += $3 } END { print n, s }"], "h\t500\t99\na\t200\t10\nb\t500\t25\nc\t500\t15", "2 40\n"),
        ("fp_pa_convfmt", ['BEGIN { CONVFMT = "%.2f" } $1 > 5 { n++ } END { print n }'], "5.001\n5.0\n5.00a\n", "2\n"),
    ]
    count += assert_ok_cases(binary, soundness_cases)

    # Array-as-scalar error must still trigger (not bypassed by fast paths)
    err_cases = [
        ("fp_pa_arr_as_scalar_err", ["BEGIN { n[1] = 1 } $1 >= 5 { n++ }"], "10\n"),
        ("fp_nf_arr_as_scalar_err", ["BEGIN { w[1] = 1 } { w += NF }"], "a b\n"),
    ]
    count += assert_err_cases(binary, err_cases)

    # 2. Multi-MB (> 4.5 MiB) TSV & CSV fixtures exercising parallel pread() & whole-chunk SIMD A..F
    rows = 160_000
    tsv = work / "big.tsv"
    csv = work / "big.csv"
    empty = work / "empty.txt"
    empty.write_text("")

    exp_tsv_col3 = 0
    exp_tsv_err_cnt = 0
    exp_tsv_err_col3 = 0
    exp_tsv_ge500_n = 0
    exp_tsv_ge500_s = 0
    exp_tsv_nr1_ge500_n = 0
    exp_svc_cnt = [0] * 50
    exp_svc_col4 = [0.0] * 50
    with open(tsv, "w") as f:
        for i in range(rows):
            svc = i % 50
            is_err = (i % 11 == 0)
            st = "ERROR" if is_err else "INFO"
            c3 = (i * 37) % 1000
            c4 = (i % 97) * 1.25
            exp_tsv_col3 += c3
            exp_svc_cnt[svc] += 1
            exp_svc_col4[svc] += c4
            if c3 >= 500:
                exp_tsv_ge500_n += 1
                exp_tsv_ge500_s += c3
                if i > 0:
                    exp_tsv_nr1_ge500_n += 1
            if is_err:
                exp_tsv_err_cnt += 1
                exp_tsv_err_col3 += c3
            f.write(f"svc{svc}\t{st}\t{c3}\t{c4:.2f}\treq_{i}\n")

    exp_csv_col3 = 0
    with open(csv, "w") as f:
        for i in range(rows):
            c3 = (i * 13) % 500
            exp_csv_col3 += c3
            f.write(f"u{i%200},cat{i%10},{c3},{(i%41)*0.5:.1f}\n")

    exp_cnt_out = "".join(f"svc{i} {exp_svc_cnt[i]}\n" for i in range(50))
    exp_sumk_out = "".join(f"svc{i} {exp_svc_col4[i]:.2f}\n" for i in range(50))

    par_workloads = [
        ("par_nr_only", ["END { print NR }", str(tsv)], f"{rows}\n"),
        ("par_sum_col3_tsv", ["{ s += $3 } END { print s }", str(tsv)], f"{exp_tsv_col3}\n"),
        ("par_sum_v_init", ["-v", "s=100", "{ s += $3 } END { print s }", str(tsv)], f"{exp_tsv_col3 + 100}\n"),
        ("par_count_k_tsv", ['{ c[$1]++ } END { for (i=0;i<50;i++) print "svc"i, c["svc"i] }', str(tsv)], exp_cnt_out),
        ("par_sum_k_col4_tsv", [r'{ s[$1] += $4 } END { for (i=0;i<50;i++) printf "svc%d %.2f\n", i, s["svc"i] }', str(tsv)], exp_sumk_out),
        ("par_sum_col3_csv", ["-F,", "{ s += $3 } END { print s }", str(csv)], f"{exp_csv_col3}\n"),
        ("par_lit_count", ["/ERROR/ { n++ } END { print n }", str(tsv)], f"{exp_tsv_err_cnt}\n"),
        ("par_lit_zero_hits", ['/NEVER_MATCHES/ { n++ } END { print (n == ""), NR }', str(tsv)], f"1 {rows}\n"),
        ("par_lit_filter_gsub", ['/ERROR/ { gsub(/svc/, "S", $1); c += $3 } END { print c }', str(tsv)], f"{exp_tsv_err_col3}\n"),
        ("par_empty_file_sum", ['{ s += $2 } END { print (s == ""), NR }', str(empty)], "1 0\n"),
        ("par_between_file_fs", ["{ s += $3 } END { print s }", str(tsv), "FS=,", str(csv)], f"{exp_tsv_col3 + exp_csv_col3}\n"),
        ("par_sum_nf_ws", ["{ w += NF } END { print NR, w }", str(tsv)], f"{rows} {rows * 5}\n"),
        ("par_sum_nf_tab", ["-F", "\t", "{ w += NF } END { print NR, w }", str(tsv)], f"{rows} {rows * 5}\n"),
        ("par_sum_nf_csv", ["-F,", "{ w += NF } END { print NR, w }", str(csv)], f"{rows} {rows * 4}\n"),
        ("par_pred_agg_ws", ["$3 >= 500 { n++; s += $3 } END { print n, s }", str(tsv)], f"{exp_tsv_ge500_n} {exp_tsv_ge500_s}\n"),
        ("par_pred_agg_tab_nr", ["-F", "\t", "NR > 1 && $3 >= 500 { n++ } END { print n }", str(tsv)], f"{exp_tsv_nr1_ge500_n}\n"),
        ("par_pred_agg_lit_pos", ["-F", "\t", "/ERROR/ { n++; s += $3 } END { print n, s, NR }", str(tsv)], f"{exp_tsv_err_cnt} {exp_tsv_err_col3} {rows}\n"),
        ("par_pred_agg_lit_neg", ["-F", "\t", "!/ERROR/ { n++; s += $3 } END { print n, s, NR }", str(tsv)], f"{rows - exp_tsv_err_cnt} {exp_tsv_col3 - exp_tsv_err_col3} {rows}\n"),
        ("par_pred_agg_lit_flt", ["-F", "\t", '/ERROR/ { s += $4 } END { printf "%.2f\\n", s }', str(tsv)],
         f"{sum((i % 97) * 1.25 for i in range(rows) if i % 11 == 0):.2f}\n"),
    ]
    for name, args, expected in par_workloads:
        rc1, o1, e1 = run_cmd(binary, args)
        assert rc1 == 0, f"{name}: rc={rc1}, err={e1!r}"
        assert o1 == expected, f"{name}: got={o1[:80]!r}, expected={expected[:80]!r}"
        # Optional live differential cross-check when awk/bawk exist on PATH
        if AWK and name in ("par_nr_only", "par_sum_col3_tsv", "par_count_k_tsv", "par_sum_col3_csv", "par_lit_count", "par_pred_agg_lit_pos", "par_pred_agg_lit_neg"):
            rc2, o2, e2 = run_cmd(AWK, args)
            assert rc2 == 0 and o1 == o2, f"{name} vs awk mismatch! got={o1[:80]!r} awk={o2[:80]!r} err={e2!r}"
        if BAWK and name in ("par_nr_only", "par_sum_col3_tsv", "par_lit_count"):
            rc3, o3, e3 = run_cmd(BAWK, args)
            assert rc3 == 0 and o1 == o3, f"{name} vs bawk mismatch! got={o1[:80]!r} bawk={o3[:80]!r} err={e3!r}"
        count += 1

    # Parallel bounded-ring literal filter (/pat/ and !/pat/ default print) exact order & NR parity
    tsv_lines = tsv.read_text().splitlines(keepends=True)
    exp_err_lines = "".join(ln for ln in tsv_lines if "ERROR" in ln)
    exp_non_err_lines = "".join(ln for ln in tsv_lines if "ERROR" not in ln)

    # Also test a >4 MiB file WITHOUT a trailing newline on the final line
    tsv_no_nl = work / "big_nonl.tsv"
    tsv_no_nl.write_bytes(tsv.read_bytes().rstrip(b"\n"))

    filter_cases = [
        ("par_lit_filter_pos_default", ["/ERROR/", str(tsv)], exp_err_lines),
        ("par_lit_filter_pos_print", ["/ERROR/ { print $0 } END { print NR, FNR }", str(tsv)], f"{exp_err_lines}{rows} {rows}\n"),
        ("par_lit_filter_neg_default", ["!/ERROR/", str(tsv)], exp_non_err_lines),
        ("par_lit_filter_neg_print", ["!/ERROR/ { print } END { print NR }", str(tsv)], f"{exp_non_err_lines}{rows}\n"),
        ("par_lit_filter_pos_nonl", ["/ERROR/", str(tsv_no_nl)], exp_err_lines),
        ("par_lit_filter_neg_nonl", ["!/ERROR/", str(tsv_no_nl)], exp_non_err_lines),
        ("par_lit_filter_custom_ors", [r'BEGIN { ORS="|\n" } /ERROR/ { print }', str(tsv)],
         "".join(ln[:-1] + "|\n" for ln in tsv_lines if "ERROR" in ln)),
    ]
    for name, args, expected in filter_cases:
        rc1, o1, e1 = run_cmd(binary, args)
        assert rc1 == 0, f"{name}: rc={rc1}, err={e1!r}"
        assert o1 == expected, f"{name}: len got={len(o1)} exp={len(expected)}"
        count += 1

    # Regression: parallel scaled100 map merge overflow (>4.5e15 across workers) must fall back
    # to exact ST double instead of silently dropping worker contributions.
    ovf_tsv = work / "scaled_merge_overflow.tsv"
    with open(ovf_tsv, "wb") as fp:
        for _ in range(16000):
            fp.write(b"bigkey\t4000000000.01\n")
            fp.write(b"padkey\t0.01\n" * 45)
    ovf_prog = '{ a[$1] += $2 } END { printf "bigkey=%.0f\\n", a["bigkey"] }'
    rc_p, o_p, e_p = run_cmd(binary, ["-F", "\t", ovf_prog, str(ovf_tsv)])
    assert rc_p == 0, f"scaled_merge_overflow par failed: rc={rc_p} err={e_p!r}"
    # Expected ~64000000000160 (definitely not truncated to ~32e12!)
    val_p = int(o_p.strip().split("=")[1])
    assert abs(val_p - 64000000000160) < 1000, f"scaled_merge_overflow silent data loss: got {o_p!r}"
    count += 1

    # Regression: redirected regular-file stdin with non-zero seek offset must not rewind/pread(0)
    seek_file = work / "stdin_seek.txt"
    with open(seek_file, "wb") as fp:
        fp.write(b"HEADER_ERROR_LINE\n")
        fp.write(b"ok_row 1234567890\n" * 260000)
        fp.write(b"TAIL_ERROR_LINE\n")
    with open(seek_file, "rb") as sf:
        p_seek = subprocess.run(
            ["/bin/sh", "-c", f'read first; "{binary}" /ERROR/'],
            stdin=sf, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30,
        )
    assert p_seek.returncode == 0 and p_seek.stdout == b"TAIL_ERROR_LINE\n", (
        f"stdin seek offset regression: rc={p_seek.returncode} out={p_seek.stdout!r}"
    )
    count += 1

    return count


# ============================================================================
# Suite 7: --csv RFC-4180 Native CSV & Time Builtins (systime/mktime/strftime)
# ============================================================================
def suite_csv_and_time_builtins(binary, tmp):
    work = Path(tmp) / "csv_time"
    work.mkdir(exist_ok=True)
    count = 0

    # 1. --help mentions --csv
    rc, out, err = run_cmd(binary, ["--help"])
    assert rc == 0 and "--csv" in out, f"--help missing --csv: rc={rc} out={out!r} err={err!r}"
    count += 1

    # 2. Core RFC-4180 CSV parsing cases
    csv_cases = [
        (
            "csv_quoted_commas_and_escapes",
            ["--csv", '{ printf "%d:%s|%s|%s\\n", NF, $1, $2, $3 }'],
            'a,"b,c","d""e"\n',
            '3:a|b,c|d"e\n',
        ),
        (
            "csv_crlf_and_lf_mixed",
            ["--csv", '{ printf "%d:%s|%s\\n", NR, $1, $2 }'],
            'x,y\r\n"p,q",r\ns,t\r\n',
            "1:x|y\n2:p,q|r\n3:s|t\n",
        ),
        (
            "csv_multiline_quoted_lf_and_crlf",
            ["--csv", '{ printf "NR=%d NF=%d [%s] [%s]\\n", NR, NF, $1, $2 }'],
            '"hello\nworld",10\n"line1\r\nline2",20\r\n',
            "NR=1 NF=2 [hello\nworld] [10]\nNR=2 NF=2 [line1\r\nline2] [20]\n",
        ),
        (
            "csv_empty_single_comma_trailing_leading",
            ["--csv", '{ printf "NR=%d NF=%d", NR, NF; for(i=1;i<=NF;i++) printf " [%s]", $i; print "" }'],
            '\n,\na,b,\n,z\n""\n""""\n"",\n',
            (
                "NR=1 NF=0\n"
                "NR=2 NF=2 [] []\n"
                "NR=3 NF=3 [a] [b] []\n"
                "NR=4 NF=2 [] [z]\n"
                "NR=5 NF=1 []\n"
                'NR=6 NF=1 ["]\n'
                "NR=7 NF=2 [] []\n"
            ),
        ),
        (
            "csv_utf8_fields",
            ["--csv", '{ printf "%d:%s|%s\\n", NF, $1, $2 }'],
            '"café, 日本語","🚀,ok"\n',
            "2:café, 日本語|🚀,ok\n",
        ),
        (
            "csv_malformed_quotes_safe",
            ["--csv", '{ printf "NR=%d NF=%d [%s] [%s]\\n", NR, NF, $1, $2 }'],
            'foo"bar,baz\n"abc"def,ghi\n"unterminated,eof\nstill',
            (
                'NR=1 NF=2 [foo"bar] [baz]\n'
                "NR=2 NF=2 [abcdef] [ghi]\n"
                "NR=3 NF=1 [unterminated,eof\nstill] []\n"
            ),
        ),
        (
            "csv_dynamic_dollar0_and_mutation",
            ["--csv", '{ $2 = "NEW"; print $0; $0 = "\\"p,q\\",\\"r\\"\\"s\\""; print NF, $1, $2 }'],
            '"a,b",old,c\n',
            'a,b NEW c\n2 p,q r"s\n',
        ),
        (
            "csv_fast_path_sum_bypass",
            ["--csv", "{ s += $2 } END { print NR, s }"],
            '"a,100",10\n"b\nc",25\n"d""e",7\n',
            "3 42\n",
        ),
        (
            "csv_fast_path_arr_inc_bypass",
            ["--csv", r'{ c[$1]++ } END { print c["a,b"], c["x\ny"] }'],
            '"a,b",1\n"a,b",2\n"x\ny",3\n',
            "2 1\n",
        ),
        (
            "csv_fast_path_arr_add_bypass",
            ["--csv", '{ s[$1] += $2 } END { print s["k,1"], s["k,2"] }'],
            '"k,1",12\n"k,2",5\n"k,1",8\n',
            "20 5\n",
        ),
        (
            "csv_fast_path_pred_agg_bypass",
            ["--csv", '$2 >= 10 { n++; s += $2 } END { print n, s }'],
            '"a,999",5\n"b,1",10\n"c\nd",15\n',
            "2 25\n",
        ),
        (
            "csv_fast_path_lit_filter_bypass",
            ["--csv", '/NEEDLE/ { print NR, NF, $2 }'],
            '"skip,NEEDLE",1\n"other\nNEEDLE",2\nno,3\n',
            "1 2 1\n2 2 2\n",
        ),
        (
            "csv_fast_path_sum_nf_bypass",
            ["--csv", "{ w += NF } END { print NR, w }"],
            '"a,b,c",d\n\n,\n',
            "3 4\n",
        ),
        (
            "csv_getline_main_stream",
            ["--csv", '{ r = getline; print NR, r, NF, $1, $2 }'],
            '"r1\npart2",10\n"r2,comma",20\n',
            "2 1 2 r2,comma 20\n",
        ),
    ]
    count += assert_ok_cases(binary, csv_cases)

    # 3. getline < file and cmd | getline in --csv mode
    gl_csv = work / "getline.csv"
    gl_csv.write_bytes(b'"a,b","c\nd"\r\n"e""f",99\n')
    rc, out, err = run_cmd(
        binary,
        [
            "--csv",
            f'BEGIN {{ '
            f'while ((getline < "{gl_csv}") > 0) printf "F:%d:[%s]:[%s]\\n", NF, $1, $2; '
            f'close("{gl_csv}"); '
            f'cmd = "cat \\"{gl_csv}\\""; '
            f'while ((cmd | getline) > 0) printf "P:%d:[%s]:[%s]\\n", NF, $1, $2; '
            f'close(cmd) }}',
        ],
    )
    exp_gl = 'F:2:[a,b]:[c\nd]\nF:2:[e"f]:[99]\nP:2:[a,b]:[c\nd]\nP:2:[e"f]:[99]\n'
    assert rc == 0 and out == exp_gl, f"csv_getline_redir: rc={rc} out={out!r} err={err!r}"
    count += 1

    # 4. Chunk-boundary (>256 KiB) CSV file with multiline quote + "" + CRLF
    chunk_csv = work / "chunk.csv"
    chunk_csv.write_bytes(b'"' + (b"A" * 262138) + b'""\nZ",42\r\n"tail,ok",7\r\n')
    rc, out, err = run_cmd(
        binary,
        ["--csv", '{ printf "%d:%d:%d:%s\\n", NR, NF, length($1), $2 }', str(chunk_csv)],
    )
    assert rc == 0 and out == "1:2:262141:42\n2:2:7:7\n", f"csv_chunk: rc={rc} out={out!r} err={err!r}"
    count += 1

    # 5. Crafted CSV exceeding CAWK_MAX_FIELDS exits cleanly with rc=2 (no crash/OOM)
    cap_csv = work / "cap_fields.csv"
    cap_csv.write_bytes(b"," * 1000005 + b"\n")
    rc, out, err = run_cmd(binary, ["--csv", "{ print NF }", str(cap_csv)])
    assert rc == 2, f"csv_cap_fields expected rc=2, got rc={rc} err={err!r}"
    count += 1

    # 6. Time builtins: systime(), mktime(), strftime()
    t_before = int(time.time())
    rc, out, err = run_cmd(binary, ["BEGIN { print systime() }"])
    t_after = int(time.time())
    assert rc == 0, f"systime failed: rc={rc} err={err!r}"
    t_got = int(out.strip())
    assert t_before - 2 <= t_got <= t_after + 2, f"systime out of bounds: {t_got} vs [{t_before}, {t_after}]"
    count += 1

    # UTC & local mktime / strftime checks under deterministic POSIX TZ (works without tzdata)
    tz_env = {"TZ": "EST5EDT,M3.2.0,M11.1.0"}
    rc, out, err = run_cmd(
        binary,
        [
            'BEGIN {\n'
            '  print mktime("1970 01 01 00 00 00", 1)\n'
            '  print mktime("2024 01 15 12 00 00", 1)\n'
            '  print mktime("2024 01 15 12 00 00", 0) - mktime("2024 01 15 12 00 00", 1)\n'
            '  print mktime("2024 06 15 12 00 00", 0) - mktime("2024 06 15 12 00 00", 1)\n'
            '  print strftime("%Y-%m-%d %H:%M:%S %Z", 1705320000, 1)\n'
            '  print strftime("%Y-%m-%d %H:%M:%S %Z", 1705320000, 0)\n'
            '  print strftime("%Y-%m-%d %H:%M:%S", 1705320000)\n'
            '  print strftime("%Y %m %d %H %M %S", mktime("2025 11 09 23 59 58", 1), 1)\n'
            '  print strftime("%Y-%m-%d %H:%M:%S", -62135596800, 1)\n'
            '  print strftime("%Y-%m-%d %H:%M:%S", 253402300799, 1)\n'
            '}',
        ],
        env=tz_env,
    )
    got_lines = out.splitlines()
    assert rc == 0 and len(got_lines) == 10, f"time_tz_checks: rc={rc} got={out!r} err={err!r}"
    assert got_lines[0:4] == ["0", "1705320000", "18000", "14400"], f"time_tz_checks[0:4]: {got_lines!r}"
    assert got_lines[4] in ("2024-01-15 12:00:00 UTC", "2024-01-15 12:00:00 GMT"), f"time_tz_checks[4]: {got_lines[4]!r}"
    assert got_lines[5:8] == [
        "2024-01-15 07:00:00 EST",
        "2024-01-15 07:00:00",
        "2025 11 09 23 59 58",
    ], f"time_tz_checks[5:8]: {got_lines[5:8]!r}"
    assert got_lines[8] in ("0001-01-01 00:00:00", "1-01-01 00:00:00"), f"time_tz_checks[8]: {got_lines[8]!r}"
    assert got_lines[9] == "9999-12-31 23:59:59", f"time_tz_checks[9]: {got_lines[9]!r}"
    count += 1

    # Defaults, PROCINFO["strftime"], empty format, invalid datespecs, NUL & extreme timestamps
    time_cases = [
        (
            "time_defaults_and_procinfo",
            [
                'BEGIN {'
                ' d0 = strftime();'
                ' d1 = strftime("%Y");'
                ' PROCINFO["strftime"] = "%Y-%m";'
                ' dp = strftime();'
                ' print (length(d0) >= 20), (length(d1) == 4), (length(dp) == 7), (strftime("", 0, 1) == "")'
                '}'
            ],
            "",
            "1 1 1 1\n",
        ),
        (
            "mktime_invalid_and_overflow_safe",
            [
                'BEGIN {'
                ' print mktime("", 1),'
                ' mktime("2024 01 01", 1),'
                ' mktime("2024 01 01 00 00 00 0 0", 1),'
                ' mktime("2024-01-01 00:00:00", 1),'
                ' mktime("-2147483648 01 01 00 00 00", 1),'
                ' mktime("2147483647 01 01 00 00 00", 1),'
                ' mktime("2024 -2147483648 01 00 00 00", 1),'
                ' mktime("99999999999999999999 01 01 00 00 00", 1),'
                ' mktime("2024 01 01\\0 00 00 00", 1)'
                '}'
            ],
            "",
            "-1 -1 -1 -1 -1 -1 -1 -1 -1\n",
        ),
        (
            "strftime_hardening_nul_and_extreme_ts",
            [
                'BEGIN {'
                ' print length(strftime("%Y\\0%m", 0, 1)),'
                ' length(strftime("%Y", -62135596801, 1)),'
                ' length(strftime("%Y", 253402300800, 1)),'
                ' length(strftime("%Y", 1e309, 1)),'
                ' length(strftime("%Y", -1e309, 1)),'
                ' length(strftime("%Y", sqrt(-1), 1))'
                '}'
            ],
            "",
            "0 0 0 0 0 0\n",
        ),
        (
            "strftime_large_format_heap_growth",
            [
                'BEGIN {'
                ' f = "%Y";'
                ' for (i = 0; i < 12; i++) f = f f;'
                ' s = strftime(f, 0, 1);'
                ' print length(s), substr(s, 1, 8), substr(s, length(s) - 7, 8)'
                '}'
            ],
            "",
            "16384 19701970 19701970\n",
        ),
    ]
    count += assert_ok_cases(binary, time_cases)

    # 7. Huge strftime expansion (> CAWK_MAX_STRING_BYTES) fails cleanly with exit code 2
    rc, out, err = run_cmd(
        binary,
        [
            'BEGIN {'
            ' f = "%c";'
            ' for (i = 0; i < 21; i++) f = f f;'  # 2 * 2^21 = 4 MiB format -> ~48 MiB
            ' f = f f;'                           # 8 MiB format -> ~96 MiB > 64 MiB cap
            ' s = strftime(f, 0, 1);'
            ' print length(s)'
            '}'
        ],
    )
    assert rc == 2, f"strftime huge format cap expected rc=2, got rc={rc} out={out!r} err={err!r}"
    count += 1

    # 8. Compile error checks for wrong arities
    err_cases = [
        ("err_systime_arity", ["BEGIN { print systime(1) }"], ""),
        ("err_mktime_0args", ["BEGIN { print mktime() }"], ""),
        ("err_mktime_3args", ['BEGIN { print mktime("2024 01 01 00 00 00", 1, 2) }'], ""),
        ("err_strftime_4args", ['BEGIN { print strftime("%Y", 0, 1, 2) }'], ""),
    ]
    count += assert_err_cases(binary, err_cases)

    return count


def main():
    if len(sys.argv) < 2:
        print("usage: test_integration.py <cawk-binary>", file=sys.stderr)
        return 2
    binary = os.path.abspath(sys.argv[1])
    suites = [
        ("ota_core_expr_control", suite_ota_core_expr_control),
        ("ota_fields_records_split", suite_ota_fields_records_split),
        ("ota_regex_sub_builtins", suite_ota_regex_sub_builtins),
        ("ota_cli_io_getline_redir", suite_ota_cli_io_getline_redir),
        ("bawk2_value_parity_and_vm", suite_bawk2_value_parity_and_vm),
        ("fast_paths_parallel_soundness", suite_fast_paths_parallel_soundness),
        ("csv_and_time_builtins", suite_csv_and_time_builtins),
    ]
    t0 = time.monotonic()
    failures = []
    counts = {}
    with tempfile.TemporaryDirectory(prefix="cawk_int_") as tmp:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(suites)) as ex:
            futs = {ex.submit(fn, binary, tmp): name for name, fn in suites}
            for fut in concurrent.futures.as_completed(futs):
                name = futs[fut]
                try:
                    n = fut.result()
                    counts[name] = n
                    print(f"[PASS] {name} ({n} checks)")
                except Exception as exc:
                    print(f"[FAIL] {name}: {exc}", file=sys.stderr)
                    failures.append((name, exc))
    dt = time.monotonic() - t0
    if failures:
        print(f"cawk integration tests: {len(suites)-len(failures)}/{len(suites)} suites passed ({dt:.2f}s)", file=sys.stderr)
        return 1
    total = sum(counts.values())
    print(f"cawk integration tests: {len(suites)}/{len(suites)} suites passed, {total} checks ({dt:.2f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
