#!/usr/bin/env python3
"""Comprehensive GNU sed + POSIX sed conformance & differential parity suite for csed."""

import argparse
import os
import shutil
import stat
import subprocess
import sys
import tempfile


def run_cmd(cmd, stdin_bytes=None):
    p = subprocess.run(cmd, input=stdin_bytes, capture_output=True)
    return p.returncode, p.stdout, p.stderr


def detect_gnu_sed(explicit_path):
    if explicit_path:
        return explicit_path
    for cand in ("gsed", "sed"):
        p = shutil.which(cand)
        if not p:
            continue
        rc, out, _ = run_cmd([p, "--version"])
        if rc == 0 and b"(GNU sed)" in out and b"not GNU sed" not in out:
            return p
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csed", required=True, help="Path to csed binary")
    ap.add_argument("--gsed", default=None, help="Optional path to GNU sed binary")
    args = ap.parse_args()

    csed_bin = args.csed
    gsed_bin = detect_gnu_sed(args.gsed)

    passed = 0
    failed = 0

    def check(name, cond, detail=""):
        nonlocal passed, failed
        if cond:
            passed += 1
        else:
            failed += 1
            sys.stderr.write(f"FAIL [{name}]: {detail}\n")

    def check_sed(name, sed_args, inp, expected, exp_rc=0, compare_gsed=True):
        inp_b = inp.encode("utf-8") if isinstance(inp, str) else inp
        exp_b = expected.encode("utf-8") if isinstance(expected, str) else expected

        rc, out, err = run_cmd([csed_bin] + sed_args, stdin_bytes=inp_b)
        check(
            f"{name}:csed",
            rc == exp_rc and out == exp_b,
            f"rc={rc} (want {exp_rc}) got={out!r} want={exp_b!r} err={err!r}",
        )

        if compare_gsed and gsed_bin:
            g_rc, g_out, g_err = run_cmd([gsed_bin] + sed_args, stdin_bytes=inp_b)
            check(
                f"{name}:diff_gsed",
                g_rc == rc and g_out == out,
                f"csed=({rc}, {out!r}) vs gsed=({g_rc}, {g_out!r}) gerr={g_err!r}",
            )

    five = "1\n2\n3\n4\n5\n"
    six = "1\n2\n3\n4\n5\n6\n"

    # 1. BRE vs ERE (-E / -r)
    check_sed("bre_groups", [r"s/\([a-z]*\)-\([0-9]*\)/\2:\1/"], "abc-123\n", "123:abc\n")
    check_sed("bre_lit_parens", ["s/(a+b)?/OK/"], "(a+b)?\n", "OK\n")
    check_sed("bre_quant", [r"s/a\{2,3\}/X/g"], "a aa aaa aaaa\n", "a X X Xa\n")
    check_sed("bre_gnu_plus_alt", [r"s/\(foo\|bar\)\+/X/g"], "foobar baz foo\n", "X baz X\n")
    check_sed("bre_word_bounds", [r"s/\<cat\>/dog/g"], "cat scatter _cat cat!\n", "dog scatter _cat dog!\n")
    check_sed("ere_E", ["-E", r"s/([a-z]+)=([0-9]+)/\2:\1/g"], "a=1 b=22\n", "1:a 22:b\n")
    check_sed("ere_r", ["-r", r"s/(cat|dog)/pet/g"], "cat and dog\n", "pet and pet\n")
    check_sed("ere_prefilter", ["-E", r"s/status=([0-9]+)/code=\1/g"], "ok status=200 status=abc status=404\n", "ok code=200 status=abc code=404\n")

    # 2. Empty regex s//repl/ reusing last regex
    check_sed("empty_re_after_addr", ["/foo/s//bar/g"], "foo foo\nbaz\n", "bar bar\nbaz\n")
    check_sed("empty_re_after_sub", ["s/foo/X/;s//Y/"], "foo foo\n", "X Y\n")
    check_sed("empty_re_in_addr", ["/foo/{s/o/0/;//p}"], "foo\nbar\n", "f0o\nf0o\nbar\n")

    # 3. s///N, s///Ng, s///p, s///i, s///I, custom delim, escaped delim
    check_sed("s_nth", ["s/a/X/2"], "ababa\n", "abXba\n")
    check_sed("s_nth_g", ["s/a/X/2g"], "ababa\n", "abXbX\n")
    check_sed("s_nth_p", ["-n", "s/a/X/2p"], "ababa\nbbb\n", "abXba\n")
    check_sed("s_flag_p", ["-n", "s/foo/bar/p"], "foo\nbaz\nfoo\n", "bar\nbar\n")
    check_sed("s_flag_i", ["s/foo/bar/gi"], "FoO FOO foo\n", "bar bar bar\n")
    check_sed("s_flag_I", ["s/foo/bar/gI"], "FoO\n", "bar\n")
    check_sed("s_custom_delim", ["s|a/b|c/d|g"], "a/b a/b\n", "c/d c/d\n")
    check_sed("s_bracket_delim", ["s/[a/b]/X/g"], "a/b/c\n", "XXXXc\n")

    # 4. Replacement specials: &, \0-\9, \u, \l, \U, \L, \E
    check_sed("repl_amp_and_0", ["-E", r"s/([a-z]+)([0-9]+)/[&|\0|\1|\2]/g"], "a1 bb22\n", "[a1|a1|a|1] [bb22|bb22|bb|22]\n")
    check_sed("repl_escaped_amp", [r"s/x/\&\\/g"], "x\n", "&\\\n")
    check_sed("repl_u_one", ["-E", r"s/([a-z]+)/\u\1/g"], "hello world\n", "Hello World\n")
    check_sed("repl_l_one", ["-E", r"s/([A-Z]+)/\l\1/g"], "HELLO WORLD\n", "hELLO wORLD\n")
    check_sed("repl_U_E", ["-E", r"s/([a-z]+) ([a-z]+)/\U\1\E \2/"], "hello world\n", "HELLO world\n")
    check_sed("repl_L_E", ["-E", r"s/([A-Z]+) ([A-Z]+)/\L\1\E \2/"], "HELLO WORLD\n", "hello WORLD\n")
    check_sed("repl_L_then_u", ["-E", r"s/([A-Z]+)/\L\u\1/"], "HELLO\n", "Hello\n")
    check_sed("repl_u_then_L", ["-E", r"s/([A-Z]+)/\u\L\1/"], "HELLO\n", "hello\n")
    check_sed("repl_U_then_l", ["-E", r"s/([a-z]+)/\U\l\1/"], "hello\n", "hELLO\n")
    check_sed("repl_zero_len_star", ["s/a*/X/g"], "ab\n", "XbX\n")
    check_sed("repl_zero_len_xstar", ["s/x*/X/g"], "ab\n", "XaXbX\n")

    # 5. Addresses: 0,/re/, first~step, addr,+N, addr,~N, $, ! negation
    check_sed("addr_0_re_first", ["-n", "0,/1/p"], five, "1\n")
    check_sed("addr_0_re_mid", ["-n", "0,/3/p"], "1\n2\n3\n4\n3\n", "1\n2\n3\n")
    check_sed("addr_1_re_skip_first", ["-n", "1,/a/p"], "a\nb\na\nd\n", "a\nb\na\n")
    check_sed("addr_step_1_2", ["-n", "1~2p"], five, "1\n3\n5\n")
    check_sed("addr_step_2_2", ["-n", "2~2p"], five, "2\n4\n")
    check_sed("addr_step_0_2", ["-n", "0~2p"], five, "2\n4\n")
    check_sed("addr_rel_plus", ["-n", "2,+2p"], five, "2\n3\n4\n")
    check_sed("addr_rel_plus_0", ["-n", "2,+0p"], five, "2\n")
    check_sed("addr_rel_tilde", ["-n", "2,~3p"], six, "2\n3\n")
    check_sed("addr_rel_tilde_mult", ["-n", "3,~3p"], six, "3\n4\n5\n6\n")
    check_sed("addr_rel_tilde_1", ["-n", "3,~1p"], five, "3\n4\n")
    check_sed("addr_last", ["-n", "$p"], five, "5\n")
    check_sed("addr_neg_range", ["-n", "2,4!p"], five, "1\n5\n")
    check_sed("addr_neg_regex", ["/3/!d"], five, "3\n")
    check_sed("addr_regex_I", ["-n", "/FOO/Ip"], "foo\nbar\nFOO\n", "foo\nFOO\n")
    check_sed("addr_custom_delim", ["-n", r"\|a/b|p"], "x\na/b\ny\n", "a/b\n")

    # 6. Nested { ... } blocks
    check_sed("nested_blocks", ["2,4{ /3/!{ s/^/[/; s/$/]/; } }"], five, "1\n[2]\n3\n[4]\n5\n")

    # 7. Hold space: h, H, g, G, x
    check_sed("hold_tac", ["1!G;h;$!d"], "a\nb\nc\n", "c\nb\na\n")
    check_sed("hold_exchange", ["h;s/a/A/;x;G;s/\\n/:/"], "a\n", "a:A\n")
    check_sed("hold_H_g", ["H;$g;$s/^\\n//;$!d"], "a\nb\nc\n", "a\nb\nc\n")

    # 8. Multiline pattern space: n, N, D, P
    check_sed("cmd_n", ["n;s/^/>/"], "a\nb\nc\nd\n", "a\n>b\nc\n>d\n")
    check_sed("cmd_N_pair", ["N;s/\\n/ /"], "a\nb\nc\nd\n", "a b\nc d\n")
    check_sed("cmd_N_odd_eof", ["N;s/\\n/ /"], "a\nb\nc\n", "a b\nc\n")
    check_sed("cmd_N_odd_eof_quiet", ["-n", "N;p"], "a\nb\nc\n", "a\nb\n")
    check_sed("cmd_D_dedup", [r"N;/^\(.*\)\n\1$/!P;D"], "a\na\nb\nc\nc\nc\n", "a\nb\nc\n")
    check_sed("cmd_P", ["-n", "N;P"], "a\nb\nc\nd\n", "a\nc\n")

    # 9. Labels & branching: :label, b, t, T
    check_sed("branch_join", [":a;N;$!ba;s/\\n/,/g"], "a\nb\nc\n", "a,b,c\n")
    check_sed("test_t_loop", [":loop;s/aa/a/;t loop"], "aaaaa\n", "a\n")
    check_sed("test_T_skip", ["s/foo/bar/;T skip;s/$/!/;:skip"], "foo\nbaz\n", "bar!\nbaz\n")
    check_sed("branch_to_end", ["/2/b;s/$/!/"], "1\n2\n3\n", "1!\n2\n3!\n")

    # 10. Text commands: a, i, c
    check_sed("cmd_a_gnu", ["2a after2"], "1\n2\n3\n", "1\n2\nafter2\n3\n")
    check_sed("cmd_a_posix_multi", ["1a\\\nL1\\\nL2"], "a\nb\n", "a\nL1\nL2\nb\n")
    check_sed("cmd_i_gnu", ["2i before2"], "1\n2\n3\n", "1\nbefore2\n2\n3\n")
    check_sed("cmd_c_single", ["2c REPL"], "1\n2\n3\n", "1\nREPL\n3\n")
    check_sed("cmd_c_range", ["2,4c REPL"], five, "1\nREPL\n5\n")
    check_sed("cmd_c_dollar", ["4,$c REPL"], five, "1\n2\n3\nREPL\n")
    check_sed("cmd_c_open_eof_posix", ["4,99c REPL"], five, "1\n2\n3\nREPL\n", compare_gsed=False)

    # 11. =, l, y///, q, Q with exit codes, #n
    check_sed("cmd_eq", ["-n", "/b/="], "a\nb\nc\nb\n", "2\n4\n")
    check_sed("cmd_list", ["-n", "l"], "a\tb\\c\n", "a\\tb\\\\c$\n")
    check_sed("cmd_translit", ["y/aeiou/AEIOU/"], "hello world\n", "hEllO wOrld\n")
    check_sed("cmd_q_exit", ["2q 7"], five, "1\n2\n", exp_rc=7)
    check_sed("cmd_Q_exit", ["3Q 9"], five, "1\n2\n", exp_rc=9)
    check_sed("cmd_q_unreached", ["99q 7"], five, five, exp_rc=0)
    check_sed("cmd_hash_n", ["#n\n2p\n"], "a\nb\nc\n", "b\n")

    # 12. -z (NUL-separated records)
    check_sed("null_data_subst", ["-z", "s/foo/bar/g"], b"foo\0baz\0foo\0", b"bar\0baz\0bar\0")
    check_sed("null_data_del", ["-z", "/foo/d"], b"foo\0baz\0foo\0", b"baz\0")
    check_sed("null_data_range", ["-z", "-n", "2p"], b"a\0b\0c\0", b"b\0")

    # 13. Missing trailing newline parity
    check_sed("no_nl_subst", ["s/a/A/g"], "a\nb", "A\nb")
    check_sed("no_nl_subst_p", ["-n", "s/foo/bar/p"], "foo", "bar")
    check_sed("no_nl_print", ["-n", "p"], "abc", "abc")
    check_sed("no_nl_del", ["/b/d"], "a\nb", "a\n")
    check_sed("no_nl_regex_filter", ["-n", "-E", "/status=[0-9]+/p"], "x\nstatus=200", "status=200")
    check_sed("empty_input", ["s/^/X/"], "", "")

    # 14. Multi-expression -e and script file -f, r/w/s///w, -i, -i.bak, parallel > 4 MiB file
    with tempfile.TemporaryDirectory(prefix="csed_parity_") as td:
        inc_path = os.path.join(td, "inc.txt")
        w_path = os.path.join(td, "w.txt")
        sw_path = os.path.join(td, "sw.txt")
        scr_path = os.path.join(td, "script.sed")
        in_path = os.path.join(td, "in.txt")

        with open(inc_path, "w", encoding="utf-8") as f:
            f.write("INC_LINE\n")
        with open(in_path, "w", encoding="utf-8") as f:
            f.write("one\ntwo\nthree\n")
        with open(scr_path, "w", encoding="utf-8") as f:
            f.write("s/one/1/\ns/three/3/\n")

        # -f script file
        rc, out, err = run_cmd([csed_bin, "-f", scr_path, in_path])
        check("flag_f_script", rc == 0 and out == b"1\ntwo\n3\n", f"rc={rc} out={out!r} err={err!r}")

        # r and w commands + s///w
        script_rw = f"2r {inc_path}\n/t/w {w_path}\ns/two/TWO/w {sw_path}\n"
        rc, out, err = run_cmd([csed_bin, script_rw, in_path])
        check("cmd_rw_stdout", rc == 0 and out == b"one\nTWO\nINC_LINE\nthree\n", f"rc={rc} out={out!r} err={err!r}")
        with open(w_path, "rb") as f:
            check("cmd_w_file", f.read() == b"two\nthree\n", "w file mismatch")
        with open(sw_path, "rb") as f:
            check("cmd_sw_file", f.read() == b"TWO\n", "s///w file mismatch")

        # s///w missing trailing newline parity
        sw_nonl = os.path.join(td, "sw_nonl.txt")
        rc, out, err = run_cmd([csed_bin, f"s/foo/bar/w {sw_nonl}"], stdin_bytes=b"foo")
        with open(sw_nonl, "rb") as f:
            got_sw = f.read()
        check("cmd_sw_nonl", rc == 0 and out == b"bar" and got_sw == b"bar", f"out={out!r} sw={got_sw!r}")

        # -i (no backup) preserving permissions
        ip_path = os.path.join(td, "edit.sh")
        with open(ip_path, "w", encoding="utf-8") as f:
            f.write("#!/bin/sh\necho foo\n")
        os.chmod(ip_path, 0o755)
        rc, out, err = run_cmd([csed_bin, "-i", "s/foo/bar/g", ip_path])
        check("inplace_rc", rc == 0 and out == b"", f"rc={rc} err={err!r}")
        check("inplace_perms", stat.S_IMODE(os.stat(ip_path).st_mode) == 0o755, "mode not preserved")
        with open(ip_path, "rb") as f:
            check("inplace_content", f.read() == b"#!/bin/sh\necho bar\n", "content mismatch")

        # -i.bak creating exact backup
        ip2_path = os.path.join(td, "edit2.txt")
        with open(ip2_path, "w", encoding="utf-8") as f:
            f.write("alpha\nbeta\n")
        rc, out, err = run_cmd([csed_bin, "-i.bak", "s/alpha/ALPHA/", ip2_path])
        check("inplace_bak_rc", rc == 0, f"rc={rc} err={err!r}")
        with open(ip2_path, "rb") as f:
            check("inplace_bak_new", f.read() == b"ALPHA\nbeta\n", "new content mismatch")
        with open(ip2_path + ".bak", "rb") as f:
            check("inplace_bak_old", f.read() == b"alpha\nbeta\n", "backup content mismatch")

        # Large > 4 MiB file parallel chunking parity against gsed (or exact Python reference)
        big_path = os.path.join(td, "big.log")
        big_text = "".join(
            f"id={i:06d} foo status={200 + (i % 5)} {'NEEDLE' if i % 40 == 0 else 'ok'}\n"
            for i in range(160000)
        )
        with open(big_path, "w", encoding="utf-8") as f:
            f.write(big_text)

        par_cases = [
            ("par_lit_s", ["s/foo/BAR/g"], big_text.replace("foo", "BAR")),
            ("par_re_s", ["-E", r"s/status=([0-9]+)/code=\1/g"], big_text.replace("status=", "code=")),
            (
                "par_del",
                ["/NEEDLE/d"],
                "".join(l for l in big_text.splitlines(True) if "NEEDLE" not in l),
            ),
            (
                "par_re_p",
                ["-n", "-E", "/status=20[23]/p"],
                "".join(l for l in big_text.splitlines(True) if ("status=202" in l or "status=203" in l)),
            ),
        ]
        for pname, pargs, pexp in par_cases:
            rc, out, err = run_cmd([csed_bin] + pargs + [big_path])
            pexp_b = pexp.encode("utf-8")
            check(f"{pname}:csed", rc == 0 and out == pexp_b, f"rc={rc} len={len(out)} vs {len(pexp_b)} err={err!r}")
            if gsed_bin:
                g_rc, g_out, _ = run_cmd([gsed_bin] + pargs + [big_path])
                check(f"{pname}:diff_gsed", g_rc == 0 and g_out == out, f"len={len(out)} vs gsed={len(g_out)}")

        # 15. > 600 KiB regular files: streaming 256 KiB chunks parity vs stdin streaming and GNU sed
        reg600_path = os.path.join(td, "reg600.txt")
        reg600_bytes = "".join(
            f"line={i:05d} fn item_{i} status={200 + (i % 7)} abc {'NEEDLE' if i % 50 == 0 else 'plain'}\n"
            for i in range(1, 18001)
        ).encode("utf-8")
        assert len(reg600_bytes) > 650 * 1024
        with open(reg600_path, "wb") as f:
            f.write(reg600_bytes)

        def check_file_vs_stdin_and_gsed(cname, cargs, fpath, fbytes, exp_rc=0):
            rc_f, out_f, err_f = run_cmd([csed_bin] + cargs + [fpath])
            rc_s, out_s, err_s = run_cmd([csed_bin] + cargs, stdin_bytes=fbytes)
            check(
                f"{cname}:file_vs_stdin",
                rc_f == exp_rc and rc_s == exp_rc and out_f == out_s,
                f"file=({rc_f}, len={len(out_f)}, err={err_f!r}) vs stdin=({rc_s}, len={len(out_s)}, err={err_s!r})",
            )
            if gsed_bin:
                g_rc, g_out, g_err = run_cmd([gsed_bin] + cargs + [fpath])
                check(
                    f"{cname}:diff_gsed",
                    g_rc == rc_f and g_out == out_f,
                    f"csed=({rc_f}, len={len(out_f)}) vs gsed=({g_rc}, len={len(g_out)}, gerr={g_err!r})",
                )

        stream_cases = [
            ("reg600_subst_g", ["s/fn /func /g"], 0),
            ("reg600_re_subst_g", ["-E", r"s/status=([0-9]+)/code=\1/g"], 0),
            ("reg600_translit", ["y/abc/ABC/"], 0),
            ("reg600_del", ["/NEEDLE/d"], 0),
            ("reg600_range_p", ["-n", "100,200p"], 0),
            ("reg600_vm_dollar_d", ["$d"], 0),
            ("reg600_vm_1_5p", ["-n", "1,5p;10p"], 0),
            ("reg600_vm_N", ["N;s/\\n/ /"], 0),
            ("reg600_vm_q", ["1000{s/fn /FUNC /;q 5}"], 5),
            ("reg600_vm_Q", ["1000Q 6"], 6),
            ("reg600_vm_NPD", ["-n", "1,500{N;P;D}"], 0),
        ]
        for cname, cargs, crc in stream_cases:
            check_file_vs_stdin_and_gsed(cname, cargs, reg600_path, reg600_bytes, exp_rc=crc)

        # -z NUL-delimited > 650 KiB regular file
        nul600_path = os.path.join(td, "nul600.bin")
        nul600_bytes = b"".join(
            f"rec={i:05d} fn item_{i} abc {'NEEDLE' if i % 60 == 0 else 'plain'}\0".encode("utf-8")
            for i in range(1, 22001)
        )
        assert len(nul600_bytes) > 650 * 1024
        with open(nul600_path, "wb") as f:
            f.write(nul600_bytes)

        for cname, cargs in [
            ("nul600_subst_g", ["-z", "s/fn /func /g"]),
            ("nul600_del", ["-z", "/NEEDLE/d"]),
            ("nul600_range_p", ["-z", "-n", "100,200p"]),
            ("nul600_dollar_d", ["-z", "$d"]),
        ]:
            check_file_vs_stdin_and_gsed(cname, cargs, nul600_path, nul600_bytes)

        # > 280 KiB single line inside a > 650 KiB regular file (grow then shrink back)
        long600_path = os.path.join(td, "long600.txt")
        long600_bytes = (
            "".join(f"pre={i:05d} fn alpha abc\n" for i in range(1, 8001))
            + "BIGLINE_START fn status=201 "
            + ("0123456789abcdefghij" * 15000)
            + " fn status=404 BIGLINE_END\n"
            + "".join(f"post={i:05d} fn omega abc\n" for i in range(1, 9001))
        ).encode("utf-8")
        assert len(long600_bytes) > 650 * 1024
        with open(long600_path, "wb") as f:
            f.write(long600_bytes)

        for cname, cargs in [
            ("long600_subst_g", ["s/fn /func /g"]),
            ("long600_re_subst", ["-E", r"s/status=([0-9]+)/code=\1/g"]),
            ("long600_translit", ["y/abc/ABC/"]),
            ("long600_del", ["/BIGLINE_START/d"]),
            ("long600_range_p", ["-n", "8000,8002p"]),
            ("long600_vm_dollar_d", ["$d"]),
            ("long600_vm_subst", ["s/BIGLINE_START/HUGE/;s/fn /FN /g"]),
        ]:
            check_file_vs_stdin_and_gsed(cname, cargs, long600_path, long600_bytes)

        # -i in-place on > 650 KiB regular file (fast path + general VM)
        ip_big = os.path.join(td, "ip_big.txt")
        with open(ip_big, "wb") as f:
            f.write(reg600_bytes)
        rc, out, err = run_cmd([csed_bin, "-i", "s/fn /func /g", ip_big])
        with open(ip_big, "rb") as f:
            got_ip = f.read()
        exp_ip = reg600_bytes.replace(b"fn ", b"func ")
        check("reg600_inplace_fast", rc == 0 and out == b"" and got_ip == exp_ip, f"rc={rc} err={err!r}")

        rc, out, err = run_cmd([csed_bin, "-i", "$d", ip_big])
        with open(ip_big, "rb") as f:
            got_ip2 = f.read()
        exp_ip2 = b"".join(exp_ip.splitlines(True)[:-1])
        check("reg600_inplace_vm_dollar_d", rc == 0 and out == b"" and got_ip2 == exp_ip2, f"rc={rc} err={err!r}")

        # 16. >= 4.5 MiB parallel ring regular files (including >560 KiB giant line creating empty
        #     intermediate 256 KiB slices, EOF without trailing newline, -z, regex capture, -i)
        ring_giant_path = os.path.join(td, "ring_giant.txt")
        ring_giant_bytes = (
            "".join(
                f"pre={i:06d} fn item_{i % 31} status={200 + (i % 7)} abc {'NEEDLE' if i % 40 == 0 else 'ok'}\n"
                for i in range(1, 52001)
            )
            + "BIGLINE_START fn giant_head status=201 "
            + ("0123456789abcdefghij" * 30000)
            + " fn giant_tail status=404 BIGLINE_END\n"
            + "".join(
                f"post={i:06d} fn omega_{i % 29} status={200 + (i % 7)} abc {'NEEDLE' if i % 45 == 0 else 'ok'}\n"
                for i in range(1, 52001)
            )
            + "tail_no_nl fn final_item abc"
        ).encode("utf-8")
        assert len(ring_giant_bytes) >= int(4.5 * 1024 * 1024)
        with open(ring_giant_path, "wb") as f:
            f.write(ring_giant_bytes)

        for cname, cargs in [
            ("ring45m_subst_grow", ["s/fn /func /g"]),
            ("ring45m_subst_shrink", ["s/status=/s=/g"]),
            ("ring45m_subst_eq", ["s/fn /FN /g"]),
            ("ring45m_re_capture", ["-E", r"s/fn ([a-z_]+)/func \1/g"]),
            ("ring45m_del_fn", ["/fn /d"]),
            ("ring45m_del_giant", ["/BIGLINE_START/d"]),
            ("ring45m_keep_giant", ["/BIGLINE_START/!d"]),
            ("ring45m_re_del", ["-E", "/status=20[23]/d"]),
            ("ring45m_translit", ["y/abc/ABC/"]),
        ]:
            check_file_vs_stdin_and_gsed(cname, cargs, ring_giant_path, ring_giant_bytes)

        # >= 4.5 MiB -z NUL-delimited file with >560 KiB giant NUL record + no trailing NUL
        ring_nul_path = os.path.join(td, "ring_nul.bin")
        ring_nul_bytes = (
            b"".join(
                f"zpre={i:06d} fn zitem_{i % 23} status={200 + (i % 5)} abc {'NEEDLE' if i % 50 == 0 else 'ok'}\0".encode("utf-8")
                for i in range(1, 52001)
            )
            + b"ZGIANT_START fn zgiant_a "
            + (b"abcdefghij0123456789" * 30000)
            + b" fn zgiant_b ZGIANT_END\0"
            + b"".join(
                f"zpost={i:06d} fn ztail_{i % 19} status={200 + (i % 5)} abc {'NEEDLE' if i % 55 == 0 else 'ok'}\0".encode("utf-8")
                for i in range(1, 52001)
            )
            + b"ztail_no_nul fn zend abc"
        )
        assert len(ring_nul_bytes) >= int(4.5 * 1024 * 1024)
        with open(ring_nul_path, "wb") as f:
            f.write(ring_nul_bytes)

        for cname, cargs in [
            ("ring45m_z_subst", ["-z", "s/fn /func /g"]),
            ("ring45m_z_re_capture", ["-z", "-E", r"s/fn ([a-z_]+)/func \1/g"]),
            ("ring45m_z_del", ["-z", "/NEEDLE/d"]),
            ("ring45m_z_translit", ["-z", "y/abc/ABC/"]),
        ]:
            check_file_vs_stdin_and_gsed(cname, cargs, ring_nul_path, ring_nul_bytes)

        # -i in-place on >= 4.5 MiB ring file (subst, regex capture, /pat/d, y///)
        ip_ring = os.path.join(td, "ip_ring.txt")
        for cname, cargs in [
            ("ring45m_inplace_subst", ["s/fn /func /g"]),
            ("ring45m_inplace_re_cap", ["-E", r"s/fn ([a-z_]+)/func \1/g"]),
            ("ring45m_inplace_del", ["/NEEDLE/d"]),
            ("ring45m_inplace_translit", ["y/abc/ABC/"]),
        ]:
            with open(ip_ring, "wb") as f:
                f.write(ring_giant_bytes)
            rc_ref, exp_ref, err_ref = run_cmd([csed_bin] + cargs, stdin_bytes=ring_giant_bytes)
            rc_ip, out_ip, err_ip = run_cmd([csed_bin, "-i"] + cargs + [ip_ring])
            with open(ip_ring, "rb") as f:
                got_ip_ring = f.read()
            check(
                cname,
                rc_ref == 0 and rc_ip == 0 and out_ip == b"" and got_ip_ring == exp_ref,
                f"rc_ref={rc_ref} rc_ip={rc_ip} len={len(got_ip_ring)} vs {len(exp_ref)} err={err_ip!r} ref_err={err_ref!r}",
            )

        # CVE-2026-5958 class: csed -i must refuse editing a symlink in-place
        sym_real = os.path.join(td, "sym_real.txt")
        sym_link = os.path.join(td, "sym_link.txt")
        with open(sym_real, "wb") as f:
            f.write(b"alpha\nbeta\n")
        os.symlink(sym_real, sym_link)
        rc_sym, out_sym, err_sym = run_cmd([csed_bin, "-i", "s/alpha/OMEGA/", sym_link])
        with open(sym_real, "rb") as f:
            got_real = f.read()
        check(
            "inplace_refuses_symlink",
            rc_sym != 0 and os.path.islink(sym_link) and got_real == b"alpha\nbeta\n"
            and b"symlink" in err_sym.lower(),
            f"rc={rc_sym} islink={os.path.islink(sym_link)} real={got_real!r} err={err_sym!r}",
        )

        # GNU sed 4.9 0r file parity
        hdr_file = os.path.join(td, "hdr0r.txt")
        with open(hdr_file, "wb") as f:
            f.write(b"HDR_A\nHDR_B\n")
        check_sed("gnu49_0r_prepend", [f"0r {hdr_file}"], b"one\ntwo\n", b"HDR_A\nHDR_B\none\ntwo\n")
        check_sed("gnu49_0r_empty", [f"0r {hdr_file}"], b"", b"")

        # 17. Wishlist: --sandbox security hardening
        sb_out = os.path.join(td, "sb_should_not_exist.txt")
        for sname, sscript in [
            ("sandbox_r", f"r {hdr_file}"),
            ("sandbox_R", f"R {hdr_file}"),
            ("sandbox_w", f"w {sb_out}"),
            ("sandbox_W", f"W {sb_out}"),
            ("sandbox_sw", f"s/one/ONE/w {sb_out}"),
            ("sandbox_sgw", f"s/one/ONE/gw {sb_out}"),
        ]:
            rc, out, err = run_cmd([csed_bin, "--sandbox", sscript], stdin_bytes=b"one\n")
            check(
                sname,
                rc != 0 and b"command disabled in --sandbox mode" in err and not os.path.exists(sb_out),
                f"rc={rc} out={out!r} err={err!r}",
            )
        # Safe commands succeed under --sandbox (and match gsed --sandbox)
        check_sed("sandbox_safe_s", ["--sandbox", "s/foo/bar/g"], "foo baz foo\n", "bar baz bar\n")
        check_sed("sandbox_safe_d", ["--sandbox", "/drop/d"], "keep\ndrop\nkeep2\n", "keep\nkeep2\n")
        check_sed("sandbox_safe_y", ["--sandbox", "y/abc/ABC/"], "abc\n", "ABC\n")

        # 18. Wishlist: -s / --separate multi-file line-number & $ reset (live diff vs gsed -s!)
        sf1 = os.path.join(td, "sep1.txt")
        sf2 = os.path.join(td, "sep2.txt")
        sfe = os.path.join(td, "sep_empty.txt")
        sfn = os.path.join(td, "sep_nonl.txt")
        with open(sf1, "w", encoding="utf-8") as f:
            f.write("a1\na2\na3\n")
        with open(sf2, "w", encoding="utf-8") as f:
            f.write("b1\nb2\nb3\n")
        with open(sfe, "w", encoding="utf-8") as f:
            f.write("")
        with open(sfn, "w", encoding="utf-8") as f:
            f.write("x1\nx2")

        sep_cases = [
            ("sep_1p", ["-s", "-n", "1p", sf1, sf2], b"a1\nb1\n", 0),
            ("sep_long_dollar_p", ["--separate", "-n", "$p", sf1, sf2], b"a3\nb3\n", 0),
            ("sep_1_2d", ["-s", "1,2d", sf1, sf2], b"a3\nb3\n", 0),
            ("sep_1i_hdr", ["-s", "1i\\header", sf1, sf2], b"header\na1\na2\na3\nheader\nb1\nb2\nb3\n", 0),
            ("sep_eq", ["-s", "-n", "=", sf1, sf2], b"1\n2\n3\n1\n2\n3\n", 0),
            ("sep_open_range", ["-s", "-n", "2,10p", sf1, sf2], b"a2\na3\nb2\nb3\n", 0),
            ("sep_open_re_range", ["-s", "-n", "/a2/,/ZZZ/p", sf1, sf2], b"a2\na3\n", 0),
            ("sep_hold_reset", ["-s", "-n", "1{x;p;x;h}", sf1, sf2], b"\n\n", 0),
            ("sep_N_boundary", ["-s", "N;s/\\n/+/", sf1, sf2], b"a1+a2\na3\nb1+b2\nb3\n", 0),
            ("sep_empty_mid", ["-s", "-n", "$p", sf1, sfe, sf2], b"a3\nb3\n", 0),
            ("sep_0_re", ["-s", "-n", "0,/1/p", sf1, sf2], b"a1\nb1\n", 0),
            ("sep_2q_exit", ["-s", "2q 7", sf1, sf2], b"a1\na2\n", 7),
            ("sep_2Q", ["-s", "2Q", sf1, sf2], b"a1\n", 0),
            ("sep_nonl_dollar_p", ["-s", "-n", "$p", sfn, sf2], b"x2\nb3\n", 0),
            ("sep_nonl_subst", ["-s", "s/$/!/", sfn, sf2], b"x1!\nx2!\nb1!\nb2!\nb3!\n", 0),
            ("sep_nonl_empty", ["-s", "-n", "p", sfn, sfe], b"x1\nx2", 0),
        ]
        for cname, cargs, exp_b, exp_rc in sep_cases:
            rc, out, err = run_cmd([csed_bin] + cargs)
            check(f"{cname}:csed", rc == exp_rc and out == exp_b, f"rc={rc} (want {exp_rc}) got={out!r} want={exp_b!r} err={err!r}")
            if gsed_bin:
                g_rc, g_out, g_err = run_cmd([gsed_bin] + cargs)
                check(f"{cname}:diff_gsed", g_rc == rc and g_out == out, f"csed=({rc}, {out!r}) vs gsed=({g_rc}, {g_out!r}) gerr={g_err!r}")

        # Verify -i implies -s across multiple files (line 1 & $ reset per file)
        si1 = os.path.join(td, "inpl_sep1.txt")
        si2 = os.path.join(td, "inpl_sep2.txt")
        with open(si1, "w", encoding="utf-8") as f:
            f.write("a1\na2\n")
        with open(si2, "w", encoding="utf-8") as f:
            f.write("b1\nb2\n")
        rc, out, err = run_cmd([csed_bin, "-i", "1s/^/FIRST:/;$s/$/:LAST/", si1, si2])
        check("inplace_implies_s_rc", rc == 0 and out == b"", f"rc={rc} err={err!r}")
        with open(si1, "r", encoding="utf-8") as f:
            check("inplace_implies_s_f1", f.read() == "FIRST:a1\na2:LAST\n", "si1 mismatch")
        with open(si2, "r", encoding="utf-8") as f:
            check("inplace_implies_s_f2", f.read() == "FIRST:b1\nb2:LAST\n", "si2 mismatch")

        # v0.5.0: BSD sed `-i ''` empty suffix compatibility & helpful numeric/comma hints
        bsd_f = os.path.join(td, "bsd_inplace.txt")
        with open(bsd_f, "w", encoding="utf-8") as f:
            f.write("hello world\n")
        rc, out, err = run_cmd([csed_bin, "-i", "", "s/world/bsd/", bsd_f])
        check("bsd_inplace_empty_suffix_rc", rc == 0 and out == b"", f"rc={rc} err={err!r}")
        with open(bsd_f, "r", encoding="utf-8") as f:
            check("bsd_inplace_empty_suffix_content", f.read() == "hello bsd\n", "bsd_f mismatch")

        rc, _, err = run_cmd([csed_bin, "-n1,5p", bsd_f])
        check("numeric_opt_hint", rc == 2 and b"space before a line range" in err, f"rc={rc} err={err!r}")

        rc, _, err = run_cmd([csed_bin, ",5p", bsd_f])
        check("comma_cmd_hint", rc == 1 and b"unexpected ','" in err, f"rc={rc} err={err!r}")

    gsed_note = f" (diff vs {gsed_bin})" if gsed_bin else " (standalone)"
    print(f"csed_parity_tests{gsed_note}: {passed} passed, {failed} failed")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
