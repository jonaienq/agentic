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

    sd_note = f" (diff vs {sd_bin})" if sd_bin else " (standalone)"
    print(f"csd_parity_tests{sd_note}: {passed} passed, {failed} failed")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
