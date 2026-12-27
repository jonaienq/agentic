#!/usr/bin/env python3
"""Comprehensive upstream chmln/sd parity & differential test suite for csd."""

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csd", required=True, help="Path to csd binary")
    ap.add_argument("--sd", default=None, help="Optional path to upstream sd binary")
    args = ap.parse_args()

    csd_bin = args.csd
    sd_bin = args.sd if args.sd is not None else shutil.which("sd")

    passed = 0
    failed = 0

    def check(name, cond, detail=""):
        nonlocal passed, failed
        if cond:
            passed += 1
        else:
            failed += 1
            sys.stderr.write(f"FAIL [{name}]: {detail}\n")

    def check_stdin(name, csd_args, inp, expected, sd_args=None, compare_sd=True):
        if isinstance(inp, str):
            inp_b = inp.encode("utf-8")
        else:
            inp_b = inp
        if isinstance(expected, str):
            exp_b = expected.encode("utf-8")
        else:
            exp_b = expected

        rc, out, err = run_cmd([csd_bin] + csd_args, stdin_bytes=inp_b)
        check(
            f"{name}:csd",
            rc == 0 and out == exp_b,
            f"rc={rc} got={out!r} want={exp_b!r} err={err!r}",
        )

        if compare_sd and sd_bin:
            s_args = sd_args if sd_args is not None else csd_args
            s_rc, s_out, s_err = run_cmd([sd_bin] + s_args, stdin_bytes=inp_b)
            check(
                f"{name}:diff_sd",
                s_rc == 0 and out == s_out,
                f"csd={out!r} vs sd={s_out!r} (sd_rc={s_rc} sd_err={s_err!r})",
            )

    # 1. Fixed strings (-F / --fixed-strings)
    check_stdin("fixed_basic", ["-F", "foo", "bar"], "foo baz foo\n", "bar baz bar\n")
    check_stdin(
        "fixed_metachars",
        ["-F", "((([])))", "ok"],
        "a ((([]))) b\n",
        "a ok b\n",
    )
    check_stdin(
        "fixed_repl_specials",
        ["-F", "x", "$1 ${1} $0 $$ \\n\\t"],
        "x\n",
        "$1 ${1} $0 $$ \\n\\t\n",
    )
    check_stdin(
        "fixed_overlapping",
        ["-F", "aa", "X"],
        "aaaaa\n",
        "XXa\n",
    )
    check_stdin(
        "fixed_empty_find",
        ["-F", "", "-"],
        "abc",
        "-a-b-c-",
    )
    check_stdin(
        "fixed_empty_repl",
        ["-F", "remove", ""],
        "keep remove keep\n",
        "keep  keep\n",
    )
    check_stdin(
        "fixed_icase",
        ["-F", "-f", "i", "FoO", "bar"],
        "foo FOO FoO bar\n",
        "bar bar bar bar\n",
    )
    check_stdin(
        "fixed_word",
        ["-F", "-f", "w", "cat", "dog"],
        "cat scatter _cat cat! concat\n",
        "dog scatter _cat dog! concat\n",
    )
    check_stdin(
        "fixed_word_icase",
        ["-F", "-f", "iw", "Cat", "dog"],
        "CAT scatter cat_ cat!\n",
        "dog scatter cat_ dog!\n",
        compare_sd=False,  # upstream sd 1.0.0 ignores i when combined with w
    )

    # 2. Captures: $1, ${1}, $0, $&, $$, named captures ${name} / $name
    check_stdin(
        "cap_numbered",
        ["([a-z]+)=([0-9]+)", "$2:$1"],
        "port=8080 host=127\n",
        "8080:port 127:host\n",
    )
    check_stdin(
        "cap_braced",
        ["(\\w+)", "${1}_suffix"],
        "foo bar\n",
        "foo_suffix bar_suffix\n",
    )
    check_stdin(
        "cap_zero_and_dollar",
        ["[0-9]+", "[$0/$$]"],
        "v12 v34\n",
        "v[12/$] v[34/$]\n",
    )
    # $& is a csd extension (sd uses $0)
    check_stdin(
        "cap_ampersand",
        ["[0-9]+", "<$&>"],
        "a1 b22\n",
        "a<1> b<22>\n",
        compare_sd=False,
    )
    check_stdin(
        "cap_named_pcre",
        ["(?P<k>[a-z]+)=(?P<v>[0-9]+)", "${v}:${k} ($k)"],
        "a=1 b=2\n",
        "1:a (a) 2:b (b)\n",
    )
    check_stdin(
        "cap_named_angle",
        ["(?<first>[a-z]+)-(?<second>[a-z]+)", "${second}_${first}"],
        "hello-world\n",
        "world_hello\n",
    )
    check_stdin(
        "cap_optional_unmatched",
        ["(pre-)?([0-9]+)", "[$1|$2]"],
        "10 pre-20\n",
        "[|10] [pre-|20]\n",
    )
    check_stdin(
        "cap_escapes_nt",
        [",\\s*", "\\n\\t"],
        "a, b,c\n",
        "a\n\tb\n\tc\n",
    )
    check_stdin(
        "cap_prefix_prefilter",
        ["status=([0-9]+)", "code=$1"],
        "ok status=200 err status=abc status=503\nplain\n",
        "ok code=200 err status=abc code=503\nplain\n",
    )
    check_stdin(
        "cap_interior_prefilter",
        ["([a-z]+)_SEP_([0-9]+)", "${2}=${1}"],
        "no sep here\nalpha_SEP_10 beta_SEP_20\n_SEP_\n",
        "no sep here\n10=alpha 20=beta\n_SEP_\n",
    )

    # 3. Flags: -f i, c, m, s, w, e and combinations
    check_stdin(
        "flag_i",
        ["-f", "i", "hello", "hi"],
        "Hello HELLO hello\n",
        "hi hi hi\n",
    )
    check_stdin(
        "flag_ic_override",
        ["-f", "ic", "hello", "hi"],
        "Hello HELLO hello\n",
        "Hello HELLO hi\n",
    )
    check_stdin(
        "flag_m_bol",
        ["-f", "m", "^", "> "],
        "one\ntwo\nthree",
        "> one\n> two\n> three",
    )
    check_stdin(
        "flag_m_eol",
        ["-f", "m", "$", ";"],
        "one\ntwo\nthree",
        "one;\ntwo;\nthree;",
    )
    check_stdin(
        "flag_s_dotall",
        ["-A", "-f", "s", "START.*END", "DONE"],
        "START\nline2\nEND\n",
        "DONE\n",
    )
    check_stdin(
        "flag_w_word_regex",
        ["-f", "w", "var[0-9]?", "X"],
        "var var1 myvar var_2\n",
        "X X myvar var_2\n",
    )
    check_stdin(
        "flag_e_no_multiline",
        ["-A", "-f", "e", "^a", "X"],
        "a\na\n",
        "X\na\n",
    )

    # 4. Limits (-n / --max-replacements)
    check_stdin("limit_lit_2", ["-F", "-n", "2", "a", "b"], "aaaaa\n", "bbaaa\n")
    check_stdin("limit_lit_0_unlim", ["-F", "-n", "0", "a", "b"], "aaaaa\n", "bbbbb\n")
    check_stdin("limit_re_3", ["-n", "3", "[0-9]+", "N"], "1 2 3 4 5\n", "N N N 4 5\n")
    check_stdin(
        "limit_re_prefilter",
        ["-n", "2", "status=([0-9]+)", "code=$1"],
        "status=1\nstatus=2\nstatus=3\nstatus=4\n",
        "code=1\ncode=2\nstatus=3\nstatus=4\n",
        sd_args=["-A", "-n", "2", "status=([0-9]+)", "code=$1"],
    )

    # 5. Multiline & empty matches & overlapping patterns
    check_stdin(
        "multiline_literal_nl",
        ["-A", "a\\nb", "X"],
        "a\nb\na\nb\n",
        "X\nX\n",
    )
    check_stdin(
        "empty_match_star",
        ["a*", "X"],
        "ab",
        "XbX",
    )
    check_stdin(
        "empty_match_star_all",
        ["a*", "X"],
        "aa",
        "X",
    )
    check_stdin(
        "overlapping_regex",
        ["aba", "X"],
        "ababa\n",
        "Xba\n",
    )
    check_stdin(
        "utf8_regex",
        ["café", "tea"],
        "hot café and café\n",
        "hot tea and tea\n",
    )
    check_stdin(
        "alternation_regex",
        ["(cat|dog)", "pet"],
        "cat bird dog\n",
        "pet bird pet\n",
    )

    # 6. Large streaming stdin (> 300 KiB crossing 256 KiB chunk boundary)
    chunk_input = ("prefix_status=200_middle_foo_end\n" * 12000)
    chunk_exp_lit = chunk_input.replace("foo", "BAR")
    chunk_exp_re = chunk_input.replace("status=200", "code=200")
    check_stdin("stream_big_lit", ["-F", "foo", "BAR"], chunk_input, chunk_exp_lit)
    check_stdin("stream_big_regex", ["status=([0-9]+)", "code=$1"], chunk_input, chunk_exp_re)

    # 7. File operations: in-place atomic edit, permissions, --dry-run, --diff, --check, --stdout
    with tempfile.TemporaryDirectory(prefix="csd_parity_") as td:
        fpath = os.path.join(td, "sample.sh")
        orig = "#!/bin/sh\necho status=200\necho status=404\n"
        with open(fpath, "w", encoding="utf-8") as f:
            f.write(orig)
        os.chmod(fpath, 0o755)
        st0 = os.stat(fpath)

        # --dry-run / --diff must NOT modify file and must output unified diff
        rc, out, err = run_cmd([csd_bin, "--dry-run", "status=([0-9]+)", "code=$1", fpath])
        check("dry_run_rc", rc == 0, f"rc={rc} err={err!r}")
        check("dry_run_diff_content", b"-echo status=200\n" in out and b"+echo code=200\n" in out, f"out={out!r}")
        with open(fpath, "r", encoding="utf-8") as f:
            check("dry_run_untouched", f.read() == orig, "file was modified on --dry-run")

        # --diff alias
        rc, out, err = run_cmd([csd_bin, "--diff", "--color=never", "-F", "200", "201", fpath])
        check("diff_alias", rc == 0 and b"--- a/" in out and b"+echo status=201" in out, f"out={out!r}")

        # --check returns 1 when changes would be made, 0 when no changes
        rc, out, err = run_cmd([csd_bin, "--check", "-F", "200", "201", fpath])
        check("check_would_modify", rc == 1, f"rc={rc}")
        rc, out, err = run_cmd([csd_bin, "--check", "-F", "NOMATCH", "X", fpath])
        check("check_no_change", rc == 0, f"rc={rc}")

        # --stdout writes modified output without touching file
        rc, out, err = run_cmd([csd_bin, "--stdout", "status=([0-9]+)", "code=$1", fpath])
        check(
            "stdout_mode",
            rc == 0 and out == b"#!/bin/sh\necho code=200\necho code=404\n",
            f"rc={rc} out={out!r}",
        )
        with open(fpath, "r", encoding="utf-8") as f:
            check("stdout_untouched", f.read() == orig, "file modified on --stdout")

        # In-place 0-match leaves inode untouched
        rc, out, err = run_cmd([csd_bin, "-F", "NOMATCH", "X", fpath])
        check("inplace_nomatch_rc", rc == 0, f"rc={rc}")
        check("inplace_nomatch_inode", os.stat(fpath).st_ino == st0.st_ino, "inode changed on 0 matches")

        # In-place atomic edit preserves 0755 permissions
        rc, out, err = run_cmd([csd_bin, "status=([0-9]+)", "code=$1", fpath])
        check("inplace_rc", rc == 0, f"rc={rc} err={err!r}")
        st1 = os.stat(fpath)
        check("inplace_perms", stat.S_IMODE(st1.st_mode) == 0o755, f"mode={oct(st1.st_mode)}")
        with open(fpath, "r", encoding="utf-8") as f:
            check(
                "inplace_content",
                f.read() == "#!/bin/sh\necho code=200\necho code=404\n",
                "wrong content after in-place edit",
            )

        # Large > 4 MiB file parallel in-place + --stdout test
        big_path = os.path.join(td, "big.txt")
        big_lines = "".join(f"line={i:06d} status={200 + (i % 5)} foo\n" for i in range(170000))
        with open(big_path, "w", encoding="utf-8") as f:
            f.write(big_lines)
        os.chmod(big_path, 0o640)
        rc, out, err = run_cmd([csd_bin, "--stdout", "status=([0-9]+)", "code=$1", big_path])
        exp_big = big_lines.replace("status=", "code=").encode("utf-8")
        check("parallel_file_stdout", rc == 0 and out == exp_big, f"rc={rc} len={len(out)} vs {len(exp_big)}")

        rc, out, err = run_cmd([csd_bin, "status=([0-9]+)", "code=$1", big_path])
        check("parallel_file_inplace_rc", rc == 0, f"rc={rc} err={err!r}")
        check("parallel_file_inplace_perms", stat.S_IMODE(os.stat(big_path).st_mode) == 0o640, "perms")
        with open(big_path, "rb") as f:
            check("parallel_file_inplace_content", f.read() == exp_big, "parallel in-place mismatch")

        # 8. >600 KiB streaming regular file & stdin with >280 KiB single line & no trailing NL
        head_lines = "".join(
            f"row={i:05d} fn alpha_{i % 10}() cat ERROR:{100 + (i % 9)}"
            + (" SPARSE_TOK_1" if i in (200, 4200) else "")
            + "\n"
            for i in range(5500)
        )
        giant_line = (
            "GIANT_A fn giant_a() SPARSE_TOK_2 "
            + ("q" * 145000)
            + " fn giant_mid() cat SPARSE_TOK_3 "
            + ("w" * 145000)
            + " fn giant_b()\n"
        )
        tail_lines = (
            "ML_START\nml_middle\nML_END\n"
            + "".join(
                f"tail={i:05d} fn beta_{i % 7}() cat ERROR:{200 + (i % 9)}"
                + (" SPARSE_TOK_4" if i in (500, 2000, 4500) else "")
                + "\n"
                for i in range(5500)
            )
            + "final_no_newline fn last_one() SPARSE_TOK_5"
        )
        stream_txt = (head_lines + giant_line + tail_lines).encode("utf-8")
        check("stream_fixture_size", len(stream_txt) > 650 * 1024, f"len={len(stream_txt)}")
        stream_path = os.path.join(td, "stream_650k.txt")
        with open(stream_path, "wb") as f:
            f.write(stream_txt)

        stream_cases = [
            ("stream650k_fixed", ["-F", "fn ", "func "], True),
            ("stream650k_regex_cap", ["fn ([a-z_0-9]+)", "func $1"], True),
            ("stream650k_fixed_n5", ["-F", "-n", "5", "SPARSE_TOK_", "HIT_"], True),
            ("stream650k_regex_n5", ["-n", "5", "SPARSE_TOK_([0-9]+)", "HIT_$1"], True),
            ("stream650k_word_flag", ["-f", "w", "cat", "dog"], True),
            ("stream650k_icase_flag", ["-f", "i", "error:([0-9]+)", "err=$1"], True),
            ("stream650k_multiline_nl", ["ML_START\\nml_middle\\nML_END", "MERGED"], True),
            ("stream650k_dotall_s", ["-f", "s", "ML_START.*ML_END", "DOTALL_OK"], True),
        ]
        for cname, cargs, cmp_sd in stream_cases:
            # Non-streaming reference via -A
            rc_ref, ref_out, err_ref = run_cmd([csd_bin, "-A", "--stdout"] + cargs + [stream_path])
            check(f"{cname}:ref_rc", rc_ref == 0, f"rc={rc_ref} err={err_ref!r}")

            # Regular file --stdout streaming
            rc_f, f_out, err_f = run_cmd([csd_bin, "--stdout"] + cargs + [stream_path])
            check(
                f"{cname}:file_stdout",
                rc_f == 0 and f_out == ref_out,
                f"rc={rc_f} len={len(f_out)} vs {len(ref_out)} err={err_f!r}",
            )

            # Stdin streaming
            rc_s, s_out, err_s = run_cmd([csd_bin] + cargs, stdin_bytes=stream_txt)
            check(
                f"{cname}:stdin",
                rc_s == 0 and s_out == ref_out,
                f"rc={rc_s} len={len(s_out)} vs {len(ref_out)} err={err_s!r}",
            )

            # Differential check against upstream sd when available
            if cmp_sd and sd_bin:
                # upstream sd needs -A for cross-line or cross-file -n limits
                sd_extra = ["-A"] if ("-n" in cargs or "ML_START" in " ".join(cargs)) else []
                sd_rc, sd_out, sd_err = run_cmd(
                    [sd_bin] + sd_extra + cargs, stdin_bytes=stream_txt
                )
                check(
                    f"{cname}:diff_sd",
                    sd_rc == 0 and f_out == sd_out,
                    f"sd_rc={sd_rc} len={len(f_out)} vs {len(sd_out)} sd_err={sd_err!r}",
                )

        # Lazy in-place on >650 KiB file where first match occurs after >450 KiB unchanged prefix
        lazy_path = os.path.join(td, "lazy_650k.txt")
        with open(lazy_path, "wb") as f:
            f.write(stream_txt)
        os.chmod(lazy_path, 0o750)
        rc, _, err = run_cmd([csd_bin, "-F", "ML_START", "ML_CHANGED", lazy_path])
        check("lazy650k_inplace_rc", rc == 0, f"rc={rc} err={err!r}")
        check("lazy650k_inplace_perms", stat.S_IMODE(os.stat(lazy_path).st_mode) == 0o750, "perms")
        with open(lazy_path, "rb") as f:
            check(
                "lazy650k_inplace_content",
                f.read() == stream_txt.replace(b"ML_START", b"ML_CHANGED"),
                "lazy in-place mismatch",
            )

        # Multi-file --stdout streaming across two >300 KiB files
        f2_path = os.path.join(td, "part2.txt")
        part2 = ("second fn bar() line\n" * 16000).encode("utf-8")
        with open(f2_path, "wb") as f:
            f.write(part2)
        rc, mout, err = run_cmd([csd_bin, "--stdout", "-F", "fn ", "func ", stream_path, f2_path])
        exp_multi = stream_txt.replace(b"fn ", b"func ") + part2.replace(b"fn ", b"func ")
        check(
            "multi_file_stdout_stream",
            rc == 0 and mout == exp_multi,
            f"rc={rc} len={len(mout)} vs {len(exp_multi)} err={err!r}",
        )

        # 9. >= 4.5 MiB parallel pread() ring parity tests:
        #    - >580 KiB giant single line creating empty intermediate 256 KiB slices
        #    - late-only matches after >3.2 MiB unchanged prefix + >1 MiB trailing lines
        #    - EOF without trailing newline
        #    - byte-for-byte parity vs single-thread (-j1), non-streaming (-A), and upstream sd
        ring_head = "".join(
            f"row={i:06d} fn alpha_{i % 13}() cat scatter ERROR:{100 + (i % 9)}"
            + (" SPARSE_RING_1" if i in (150, 25000) else "")
            + "\n"
            for i in range(36000)
        )
        ring_giant = (
            "RING_GIANT_A fn giant_a() SPARSE_RING_2 "
            + ("q" * 295000)
            + " fn giant_mid() cat ERROR:777 SPARSE_RING_3 "
            + ("w" * 295000)
            + " fn giant_b()\n"
        )
        ring_mid = "".join(
            f"mid={i:06d} fn mid_{i % 11}() cat scatter ERROR:{200 + (i % 9)}"
            + (" SPARSE_RING_4" if i == 4000 else "")
            + "\n"
            for i in range(28000)
        )
        ring_late_prefix_len = len((ring_head + ring_giant + ring_mid).encode("utf-8"))
        check(
            "ring_late_prefix_gt_3m",
            ring_late_prefix_len > 3 * 1024 * 1024,
            f"prefix={ring_late_prefix_len}",
        )
        ring_tail = (
            "LATE_RING_MARK late_id=101\n"
            "LATE_RING_MARK late_id=202\n"
            + "".join(
                f"tail={i:06d} fn beta_{i % 7}() cat scatter ERROR:{300 + (i % 9)}"
                + (" SPARSE_RING_5" if i in (500, 15000) else "")
                + "\n"
                for i in range(30000)
            )
            + "eof_ring_no_nl fn last_fn() cat ERROR:999 SPARSE_RING_6"
        )
        ring_bytes = (ring_head + ring_giant + ring_mid + ring_tail).encode("utf-8")
        check("ring_fixture_gt_4_5m", len(ring_bytes) > int(4.5 * 1024 * 1024), f"len={len(ring_bytes)}")
        ring_path = os.path.join(td, "ring_4_6m.txt")
        with open(ring_path, "wb") as f:
            f.write(ring_bytes)

        ring_cases = [
            ("ring4m_fixed_grow", ["-F", "fn ", "func "], True),
            ("ring4m_fixed_same", ["-F", "fn ", "FN "], True),
            ("ring4m_regex_cap", ["fn ([a-z_0-9]+)", "func $1"], True),
            ("ring4m_icase", ["-f", "i", "error:([0-9]+)", "err=$1"], True),
            ("ring4m_word", ["-f", "w", "cat", "dog"], True),
            ("ring4m_multiline_bol", ["-f", "m", "^", "> "], True),
            ("ring4m_multiline_eol", ["-f", "m", "$", ";"], True),
            ("ring4m_limit_n5", ["-n", "5", "SPARSE_RING_([0-9]+)", "HIT_$1"], True),
        ]
        for cname, cargs, cmp_sd in ring_cases:
            rc_j1, out_j1, err_j1 = run_cmd([csd_bin, "-j1", "--stdout"] + cargs + [ring_path])
            check(f"{cname}:j1_rc", rc_j1 == 0, f"rc={rc_j1} err={err_j1!r}")

            rc_par, out_par, err_par = run_cmd([csd_bin, "-j4", "--stdout"] + cargs + [ring_path])
            check(
                f"{cname}:par_vs_j1",
                rc_par == 0 and out_par == out_j1,
                f"rc={rc_par} len={len(out_par)} vs {len(out_j1)} err={err_par!r}",
            )

            rc_ref, out_ref, err_ref = run_cmd([csd_bin, "-A", "--stdout"] + cargs + [ring_path])
            check(
                f"{cname}:par_vs_across",
                rc_ref == 0 and out_par == out_ref,
                f"rc={rc_ref} len={len(out_par)} vs {len(out_ref)} err={err_ref!r}",
            )

            if cmp_sd and sd_bin:
                sd_extra = ["-A"] if "-n" in cargs else []
                sd_rc, sd_out, sd_err = run_cmd([sd_bin] + sd_extra + cargs, stdin_bytes=ring_bytes)
                check(
                    f"{cname}:diff_sd",
                    sd_rc == 0 and out_par == sd_out,
                    f"sd_rc={sd_rc} len={len(out_par)} vs {len(sd_out)} sd_err={sd_err!r}",
                )

        # Parallel ring --check exit codes on >= 4.6 MiB file
        rc_chk1, _, _ = run_cmd([csd_bin, "--check", "-F", "LATE_RING_MARK", "X", ring_path])
        check("ring4m_check_match", rc_chk1 == 1, f"rc={rc_chk1}")
        rc_chk0, _, _ = run_cmd([csd_bin, "--check", "-F", "NO_RING_MATCH_XYZ", "X", ring_path])
        check("ring4m_check_nomatch", rc_chk0 == 0, f"rc={rc_chk0}")

        # Parallel ring lazy in-place 0-match preserves exact inode
        st_ring0 = os.stat(ring_path)
        rc_nm, _, err_nm = run_cmd([csd_bin, "-F", "NO_RING_MATCH_XYZ", "X", ring_path])
        check("ring4m_inplace_nomatch_rc", rc_nm == 0, f"rc={rc_nm} err={err_nm!r}")
        check(
            "ring4m_inplace_nomatch_inode",
            os.stat(ring_path).st_ino == st_ring0.st_ino,
            "inode changed on 0-match >= 4.6 MiB in-place",
        )

        # Parallel ring lazy in-place late-match after >3.2 MiB preserves mode 0750 & exact bytes
        ring_lazy_path = os.path.join(td, "ring_lazy_4_6m.txt")
        with open(ring_lazy_path, "wb") as f:
            f.write(ring_bytes)
        os.chmod(ring_lazy_path, 0o750)
        rc_rl, _, err_rl = run_cmd([csd_bin, "-F", "LATE_RING_MARK", "LATE_RING_REPLACED", ring_lazy_path])
        check("ring4m_lazy_inplace_rc", rc_rl == 0, f"rc={rc_rl} err={err_rl!r}")
        check(
            "ring4m_lazy_inplace_perms",
            stat.S_IMODE(os.stat(ring_lazy_path).st_mode) == 0o750,
            "mode not preserved",
        )
        with open(ring_lazy_path, "rb") as f:
            check(
                "ring4m_lazy_inplace_content",
                f.read() == ring_bytes.replace(b"LATE_RING_MARK", b"LATE_RING_REPLACED"),
                "ring lazy in-place mismatch",
            )

        # 10. Wishlist: Case-conversion modifiers (\U, \L, \u, \l, \E)
        check_stdin(
            "case_U_E_capture",
            ["fn ([a-z_]+)", r"fn \U$1\E"],
            "fn foo_bar() fn baz_qux()\n",
            "fn FOO_BAR() fn BAZ_QUX()\n",
            compare_sd=False,
        )
        check_stdin(
            "case_u_capitalize",
            ["([a-z]+)", r"\u$1"],
            "hello world\n",
            "Hello World\n",
            compare_sd=False,
        )
        check_stdin(
            "case_l_lower_one",
            ["([A-Z]+)", r"\l$1"],
            "HELLO WORLD\n",
            "hELLO wORLD\n",
            compare_sd=False,
        )
        check_stdin(
            "case_L_E_named",
            ["(?<k>[A-Z]+)=(?<v>[a-z]+)", r"\L${k}\E=\U${v}\E"],
            "HOST=localhost PORT=http\n",
            "host=LOCALHOST port=HTTP\n",
            compare_sd=False,
        )
        check_stdin(
            "case_L_u_title",
            ["([A-Z]+)", r"\L\u$1"],
            "HELLO WORLD\n",
            "Hello World\n",
            compare_sd=False,
        )
        check_stdin(
            "case_zero_and_amp",
            ["[a-z]+", r"\U$0\E/$&"],
            "abc\n",
            "ABC/abc\n",
            compare_sd=False,
        )
        check_stdin(
            "case_disabled_in_string_mode_s",
            ["-s", "foo", r"\U$1\E"],
            "foo\n",
            r"\U$1\E" + "\n",
            compare_sd=False,
        )
        check_stdin(
            "case_disabled_in_fixed_F",
            ["-F", "foo", r"\ubar\E"],
            "foo\n",
            r"\ubar\E" + "\n",
            compare_sd=False,
        )

        # 11. Wishlist: Multiple -e / --expr pairs in one pass
        check_stdin(
            "multi_expr_stdin",
            ["-e", "foo", "bar", "-e", "baz", "qux"],
            "foo and baz\n",
            "bar and qux\n",
            compare_sd=False,
        )
        check_stdin(
            "multi_expr_chained_long",
            ["--expr", "foo", "bar", "--expr", "bar", "FINAL"],
            "foo bar\n",
            "FINAL FINAL\n",
            compare_sd=False,
        )
        check_stdin(
            "multi_expr_fixed_icase",
            ["-F", "-f", "i", "-e", "a+b", "X", "-e", "foo", "BAR"],
            "A+B FOO\n",
            "X BAR\n",
            compare_sd=False,
        )
        # Multi-expr streaming > 300 KiB stdin
        multi_big_in = ("alpha foo beta baz\n" * 16000)
        multi_big_exp = multi_big_in.replace("foo", "FOO").replace("baz", "BAZ")
        check_stdin(
            "multi_expr_stream_big_stdin",
            ["-F", "-e", "foo", "FOO", "-e", "baz", "BAZ"],
            multi_big_in,
            multi_big_exp,
            compare_sd=False,
        )

        # Multi-expr on files: in-place, -p/--preview, --check, -r, -b
        mdir = os.path.join(td, "multi_dir")
        os.makedirs(os.path.join(mdir, "sub"))
        mf1 = os.path.join(mdir, "a.txt")
        mf2 = os.path.join(mdir, "sub", "b.txt")
        mf3 = os.path.join(mdir, "c_nomatch.txt")
        with open(mf1, "w", encoding="utf-8") as f:
            f.write("foo=1 baz=2\n")
        with open(mf2, "w", encoding="utf-8") as f:
            f.write("baz=3 fn hello()\n")
        with open(mf3, "w", encoding="utf-8") as f:
            f.write("untouched line\n")

        # Preview does not modify files
        rc, out, err = run_cmd([csd_bin, "-p", "-e", "foo", "BAR", "-e", "baz", "QUX", mf1])
        check("multi_expr_preview", rc == 0 and b"-foo=1 baz=2\n+BAR=1 QUX=2\n" in out, f"rc={rc} out={out!r} err={err!r}")
        with open(mf1, "r", encoding="utf-8") as f:
            check("multi_expr_preview_untouched", f.read() == "foo=1 baz=2\n", "modified on -p")

        # --check returns 1 when matches exist, 0 when none
        rc, _, _ = run_cmd([csd_bin, "--check", "-e", "foo", "BAR", "-e", "baz", "QUX", mf1])
        check("multi_expr_check_hit", rc == 1, f"rc={rc}")
        rc, _, _ = run_cmd([csd_bin, "--check", "-e", "foo", "BAR", "-e", "baz", "QUX", mf3])
        check("multi_expr_check_miss", rc == 0, f"rc={rc}")

        # Recursive -r + -b + multi-expr (including case conversion!)
        st_mf3_before = os.stat(mf3)
        rc, out, err = run_cmd(
            [csd_bin, "-r", "-b.orig", "-e", "foo", "BAR", "-e", "baz", "QUX", "-e", "fn ([a-z]+)", r"fn \U$1\E", mdir]
        )
        check("multi_expr_recursive_backup_rc", rc == 0, f"rc={rc} err={err!r}")
        with open(mf1, "r", encoding="utf-8") as f:
            check("multi_expr_mf1_new", f.read() == "BAR=1 QUX=2\n", "mf1 mismatch")
        with open(mf1 + ".orig", "r", encoding="utf-8") as f:
            check("multi_expr_mf1_bak", f.read() == "foo=1 baz=2\n", "mf1.orig mismatch")
        with open(mf2, "r", encoding="utf-8") as f:
            check("multi_expr_mf2_new", f.read() == "QUX=3 fn HELLO()\n", "mf2 mismatch")
        with open(mf2 + ".orig", "r", encoding="utf-8") as f:
            check("multi_expr_mf2_bak", f.read() == "baz=3 fn hello()\n", "mf2.orig mismatch")
        check("multi_expr_mf3_no_bak", not os.path.exists(mf3 + ".orig"), "nomatch created backup")
        check("multi_expr_mf3_inode", os.stat(mf3).st_ino == st_mf3_before.st_ino, "nomatch changed inode")

        # 12. Wishlist: -b / --backup standalone + parallel >= 4.6 MiB ring + symlink safety
        bfile = os.path.join(td, "bak_single.txt")
        with open(bfile, "w", encoding="utf-8") as f:
            f.write("alpha beta\n")
        os.chmod(bfile, 0o750)
        st_b0 = os.stat(bfile)
        # No match -> no .bak, inode preserved
        rc, _, err = run_cmd([csd_bin, "-b", "NOMATCH", "X", bfile])
        check("backup_nomatch_cli", rc == 0 and not os.path.exists(bfile + ".bak") and os.stat(bfile).st_ino == st_b0.st_ino, f"rc={rc} err={err!r}")
        # Match -> creates .bak with 0750 perms
        rc, _, err = run_cmd([csd_bin, "--backup", "alpha", "ALPHA", bfile])
        check("backup_default_cli_rc", rc == 0, f"rc={rc} err={err!r}")
        check("backup_default_cli_perms", stat.S_IMODE(os.stat(bfile + ".bak").st_mode) == 0o750, "bak perms")
        with open(bfile + ".bak", "r", encoding="utf-8") as f:
            check("backup_default_cli_orig", f.read() == "alpha beta\n", "bak content")
        with open(bfile, "r", encoding="utf-8") as f:
            check("backup_default_cli_new", f.read() == "ALPHA beta\n", "new content")

        # Custom --backup=.custom with symlink target refusal
        victim_f = os.path.join(td, "bak_victim.txt")
        with open(victim_f, "w", encoding="utf-8") as f:
            f.write("DO_NOT_TOUCH\n")
        os.symlink(victim_f, bfile + ".custom")
        rc, _, err = run_cmd([csd_bin, "--backup=.custom", "ALPHA", "GAMMA", bfile])
        check("backup_symlink_refused_cli", rc != 0 and b"symlink" in err.lower(), f"rc={rc} err={err!r}")
        with open(victim_f, "r", encoding="utf-8") as f:
            check("backup_symlink_victim_safe", f.read() == "DO_NOT_TOUCH\n", "victim modified")
        with open(bfile, "r", encoding="utf-8") as f:
            check("backup_symlink_src_safe", f.read() == "ALPHA beta\n", "src modified on refused backup")

        # Parallel >= 4.6 MiB ring with -b.ringbak
        ring_bak_path = os.path.join(td, "ring_bak_4_6m.txt")
        with open(ring_bak_path, "wb") as f:
            f.write(ring_bytes)
        rc, _, err = run_cmd([csd_bin, "-b.ringbak", "-F", "LATE_RING_MARK", "LATE_OK", ring_bak_path])
        check("backup_ring4m_rc", rc == 0, f"rc={rc} err={err!r}")
        with open(ring_bak_path + ".ringbak", "rb") as f:
            check("backup_ring4m_orig", f.read() == ring_bytes, "ring backup mismatch")
        with open(ring_bak_path, "rb") as f:
            check("backup_ring4m_new", f.read() == ring_bytes.replace(b"LATE_RING_MARK", b"LATE_OK"), "ring new mismatch")

    sd_note = f" (diff vs {sd_bin})" if sd_bin else " (standalone)"
    print(f"csd_parity_tests{sd_note}: {passed} passed, {failed} failed")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
