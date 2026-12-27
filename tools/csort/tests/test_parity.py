#!/usr/bin/env python3
"""Comprehensive GNU coreutils `sort` conformance & differential parity test suite for csort.

Runs standalone exact assertions (always active, including Alpine/CI without GNU sort)
AND live differential verification against `LC_ALL=C gsort` (or GNU `sort`) when available.
"""

from __future__ import annotations

import argparse
import os
import random
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path


def detect_gnu_sort() -> str | None:
    for cand in ("gsort", "sort"):
        path = shutil.which(cand)
        if not path:
            continue
        try:
            res = subprocess.run(
                [path, "--version"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if res.returncode == 0 and "GNU coreutils" in res.stdout:
                return path
        except OSError:
            continue
    return None


class ParityRunner:
    def __init__(self, csort_bin: str, gnu_sort: str | None) -> None:
        self.csort_bin = csort_bin
        self.gnu_sort = gnu_sort
        self.c_env = dict(os.environ, LC_ALL="C", LANG="C")
        self.passed = 0
        self.failed = 0
        self.diff_checked = 0

    def _run(self, exe: str, args: list[str], stdin_data: bytes | None = None) -> subprocess.CompletedProcess[bytes]:
        return subprocess.run(
            [exe, *args],
            input=stdin_data,
            capture_output=True,
            env=self.c_env,
            timeout=30,
            check=False,
        )

    def check(self, cond: bool, name: str, detail: str = "") -> None:
        if cond:
            self.passed += 1
        else:
            self.failed += 1
            msg = f"FAIL [{name}]"
            if detail:
                msg += f": {detail}"
            print(msg, file=sys.stderr)

    def assert_sort(
        self,
        name: str,
        args: list[str],
        stdin_data: bytes | None = None,
        expected: bytes | None = None,
        expected_rc: int = 0,
        check_gnu: bool = True,
        gnu_args: list[str] | None = None,
    ) -> None:
        res = self._run(self.csort_bin, args, stdin_data)
        self.check(
            res.returncode == expected_rc,
            f"{name} (rc)",
            f"got rc={res.returncode}, want {expected_rc}; stderr={res.stderr!r}",
        )
        if expected is not None:
            self.check(
                res.stdout == expected,
                f"{name} (exact)",
                f"got={res.stdout[:200]!r} ({len(res.stdout)}B), want={expected[:200]!r} ({len(expected)}B)",
            )
        if check_gnu and self.gnu_sort is not None:
            g_args = gnu_args if gnu_args is not None else args
            gres = self._run(self.gnu_sort, g_args, stdin_data)
            self.diff_checked += 1
            self.check(
                res.returncode == gres.returncode and res.stdout == gres.stdout,
                f"{name} (vs GNU sort)",
                f"rc csort={res.returncode} gnu={gres.returncode}; "
                f"csort={res.stdout[:200]!r} gnu={gres.stdout[:200]!r}",
            )


def run_all_tests(r: ParityRunner) -> None:
    # 1. Basic C bytewise ordering, empty, blank lines, missing trailing newline
    r.assert_sort("basic_lex", [], b"cherry\napple\nbanana\n", b"apple\nbanana\ncherry\n")
    r.assert_sort("empty_input", [], b"", b"")
    r.assert_sort("single_line_nl", [], b"only\n", b"only\n")
    r.assert_sort("single_line_no_nl", [], b"only", b"only\n")
    r.assert_sort("missing_trailing_nl", [], b"c\na\nb", b"a\nb\nc\n")
    r.assert_sort("blank_lines", [], b"\nb\n\na\n\n", b"\n\n\na\nb\n")
    r.assert_sort("bytewise_ascii_order", [], b"a\nA\n_\n[\n`\n0\n \n\t\n", b"\t\n \n0\nA\n[\n_\n`\na\n")
    r.assert_sort("high_bytes", [], b"\xff\n\x80\n\x7f\n\x01\n", b"\x01\n\x7f\n\x80\n\xff\n")

    # 2. Reverse (-r)
    r.assert_sort("reverse_basic", ["-r"], b"a\nc\nb\n", b"c\nb\na\n")
    r.assert_sort("reverse_empty", ["-r"], b"", b"")
    r.assert_sort("reverse_long_opt", ["--reverse"], b"1\n3\n2\n", b"3\n2\n1\n")

    # 3. Numeric (-n): negatives, decimals, leading zeros, leading spaces, non-numeric, -0 vs 0, big ints
    r.assert_sort(
        "numeric_core",
        ["-n"],
        b"10\n-2\n+3\n-0\n0\n00\n0.0\n-0.0\n.5\n-.5\n0.5\n1.5\n1.50\nabc\n  5\n\t-3\n-\n.\n-.\n",
        b"\t-3\n-2\n-.5\n+3\n-\n-.\n-0\n-0.0\n.\n0\n0.0\n00\nabc\n.5\n0.5\n1.5\n1.50\n  5\n10\n",
    )
    r.assert_sort("numeric_reverse", ["-n", "-r"], b"10\n-2\n0\n-0\nabc\n1.5\n1.50\n", b"10\n1.50\n1.5\nabc\n0\n-0\n-2\n")
    r.assert_sort(
        "numeric_unique_zeros",
        ["-n", "-u"],
        b"0\n-0\n0.0\n-0.0\nabc\n+3\n1.5\n1.50\n",
        b"0\n1.5\n",
    )
    r.assert_sort(
        "numeric_arbitrary_precision",
        ["-n"],
        b"999999999999999999999999999992\n999999999999999999999999999991\n"
        b"-999999999999999999999999999991\n-999999999999999999999999999992\n"
        b"0.0000000000000000000002\n0.0000000000000000000001\n",
        b"-999999999999999999999999999992\n-999999999999999999999999999991\n"
        b"0.0000000000000000000001\n0.0000000000000000000002\n"
        b"999999999999999999999999999991\n999999999999999999999999999992\n",
    )
    r.assert_sort("numeric_not_hex", ["-n"], b"0x10\n1\n2\n", b"0x10\n1\n2\n")
    r.assert_sort("numeric_leading_dot", ["-n"], b".1\n.01\n.2\n0.15\n-.1\n-.2\n", b"-.2\n-.1\n.01\n.1\n0.15\n.2\n")

    # 4. General numeric (-g): scientific notation, NaN, Inf, non-numbers, hex floats
    r.assert_sort(
        "gnumeric_core",
        ["-g"],
        b"1e5\n-1.5e-3\n+2.5e2\n0\n-0.0\nNaN\nnan\nInf\n-inf\nabc\n  1e2\n",
        b"abc\nNaN\nnan\n-inf\n-1.5e-3\n-0.0\n0\n  1e2\n+2.5e2\n1e5\nInf\n",
    )
    r.assert_sort(
        "gnumeric_unique",
        ["-g", "-u"],
        b"abc\ndef\nnan\nNaN\n-inf\n-Inf\n0\n-0.0\n1e2\n100\ninf\n+inf\n",
        b"abc\nnan\n-inf\n0\n1e2\ninf\n",
    )
    r.assert_sort("gnumeric_reverse", ["-g", "-r"], b"1e5\n-1.5e-3\n0\nnan\ninf\n-inf\nabc\n", b"inf\n1e5\n0\n-1.5e-3\n-inf\nnan\nabc\n")
    r.assert_sort("gnumeric_hex_float", ["-g"], b"0x1p4\n15\n17\n", b"15\n0x1p4\n17\n")
    r.assert_sort("gnumeric_overflow", ["-g"], b"1e400\n1e300\n-1e400\n-1e300\n1e-400\n0\n", b"-1e400\n-1e300\n0\n1e-400\n1e300\n1e400\n")

    # 5. Human numeric (-h): SI/IEC K/M/G/T/P/E/Z/Y/R/Q, negatives, zero units
    r.assert_sort(
        "human_core",
        ["-h"],
        b"-2M\n-1G\n-1K\n-500\n-0K\n-0\n0\n0K\n500\n1000\n1024\n1k\n1K\n1KiB\n1.5K\n2K\n1024K\n1M\n2M\n1G\n1T\n1P\n1E\n1Z\n1Y\n1R\n1Q\nabc\n",
        b"-1G\n-2M\n-1K\n-500\n-0\n-0K\n0\n0K\nabc\n500\n1000\n1024\n1K\n1KiB\n1k\n1.5K\n2K\n1024K\n1M\n2M\n1G\n1T\n1P\n1E\n1Z\n1Y\n1R\n1Q\n",
    )
    r.assert_sort("human_reverse", ["-h", "-r"], b"-2M\n-1K\n0\n500\n1K\n2M\n1G\n", b"1G\n2M\n1K\n500\n0\n-1K\n-2M\n")

    # 6. Version sort (-V): GNU filevercmp semantics (., .., hidden, ~, digits, suffixes, ties)
    r.assert_sort(
        "version_core",
        ["-V"],
        b"v1.10\nv1.2\nv1.02\nv1.2.1\nv1.2a\nv1.2-\nv1.2~rc1\n",
        b"v1.2~rc1\nv1.02\nv1.2\nv1.2a\nv1.2-\nv1.2.1\nv1.10\n",
    )
    r.assert_sort(
        "version_dots_and_hidden",
        ["-V"],
        b"\n.\n..\n...\n.a\n..a\n...a\n.1\n..1\n.~\n..~\na\n~\n",
        b"\n.\n..\n.~\n..~\n..a\n.1\n.a\n...a\n..1\n...\n~\na\n",
    )
    r.assert_sort(
        "version_file_suffixes",
        ["-V"],
        b"foo-1.0.tar.gz\nfoo-1.0.1.tar.gz\nfoo-1.0~beta.tar.gz\nfoo.txt\nfoo.txt.bak\nfoo-1.txt\n.foo.txt\n.foo-1.txt\n.foo.1.txt\n",
        b".foo.txt\n.foo-1.txt\n.foo.1.txt\nfoo.txt\nfoo.txt.bak\nfoo-1.txt\nfoo-1.0~beta.tar.gz\nfoo-1.0.tar.gz\nfoo-1.0.1.tar.gz\n",
    )
    r.assert_sort("version_unique_leading_zero", ["-V", "-u"], b"v1.2\nv1.02\nv1.10\n", b"v1.2\nv1.10\n")
    r.assert_sort("version_stable_leading_zero", ["-V", "-s"], b"v1.2\nv1.02\n", b"v1.2\nv1.02\n")
    r.assert_sort("version_multikey_tie", ["-V", "-k1,1", "-k2,2"], b"v1.02 b\nv1.2 a\n", b"v1.2 a\nv1.02 b\n")

    # 7. Case folding (-f), ignore leading blanks (-b), dictionary order (-d)
    r.assert_sort("fold_ascii", ["-f"], b"a\nA\nb\nB\nZ\n[\n_\n`\n{\n", b"A\na\nB\nb\nZ\n[\n_\n`\n{\n")
    r.assert_sort("fold_unique", ["-f", "-u"], b"B\nb\na\nA\n", b"a\nB\n")
    r.assert_sort("blanks_basic", ["-b"], b"  b\na\n a\n\ta\nb\n", b"\ta\n a\na\n  b\nb\n")
    r.assert_sort("dict_basic", ["-d"], b"a-b\na b\nab\na_b\n!a\na!\n", b"!a\na!\na b\na-b\na_b\nab\n")
    r.assert_sort("dict_fold", ["-d", "-f"], b"A-b\na b\nAb\na_B\n", b"a b\nA-b\nAb\na_B\n")
    r.assert_sort("dict_unique", ["-d", "-u"], b"a-b\nab\na_b\n", b"a-b\n")

    # 8. Stability (-s) vs last-resort comparison & unique (-u)
    r.assert_sort("last_resort_asc_local_r", ["-k1,1r"], b"a 2\na 1\nb 3\n", b"b 3\na 1\na 2\n")
    r.assert_sort("last_resort_desc_global_r", ["-r", "-k1,1"], b"a 2\na 1\nb 3\n", b"b 3\na 2\na 1\n")
    r.assert_sort("last_resort_global_r_local_n", ["-r", "-k1,1n"], b"1 b\n1 a\n2 d\n2 c\n", b"1 b\n1 a\n2 d\n2 c\n")
    r.assert_sort("stable_k1", ["-s", "-k1,1"], b"a 2\na 1\nb 3\na 0\n", b"a 2\na 1\na 0\nb 3\n")
    r.assert_sort("stable_reverse_k1", ["-s", "-r", "-k1,1"], b"a 1\na 2\nb 1\nb 2\n", b"b 1\nb 2\na 1\na 2\n")
    r.assert_sort("unique_k1", ["-u", "-k1,1"], b"a 2\na 1\nb 3\na 0\n", b"a 2\nb 3\n")
    r.assert_sort("unique_reverse_k1", ["-u", "-r", "-k1,1"], b"a 1\na 2\nb 1\nb 2\n", b"b 1\na 1\n")
    r.assert_sort("unique_whole_reverse", ["-u", "-r"], b"a\nb\na\nc\nb\n", b"c\nb\na\n")

    # 9. Separators (-t) and complex multi-key (-k)
    r.assert_sort("sep_comma", ["-t,", "-k2,2n", "-k1,1"], b"b,10\na,10\nc,2\nd,100\n", b"c,2\na,10\nb,10\nd,100\n")
    r.assert_sort("sep_tab_multikey", ["-t", "\t", "-k2,2", "-k3,3nr"], b"x\tb\t10\ny\ta\t2\nz\tb\t20\nw\tb\t10\n", b"y\ta\t2\nz\tb\t20\nw\tb\t10\nx\tb\t10\n")
    r.assert_sort("sep_colon_char_range", ["-t:", "-k2.2,2.3"], b"a:x99\nb:x12\nc:x50\n", b"b:x12\nc:x50\na:x99\n")
    r.assert_sort("sep_colon_end_past_field", ["-t,", "-k2.2,2.4"], b"a,,z\nb,x,a\nc,xyz,b\nd,xab,c\n", b"b,x,a\nd,xab,c\nc,xyz,b\na,,z\n")
    r.assert_sort("sep_colon_end_char_zero", ["-t:", "-k2,2.0"], b"a:foo\nb:bar\nc:baz\n", b"b:bar\nc:baz\na:foo\n")
    r.assert_sort("sep_space_empty_fields", ["-t", " ", "-k3,3"], b"a  z\na b c\na   x\n", b"a   x\na b c\na  z\n")
    r.assert_sort("sep_space_k2b", ["-t", " ", "-k2b"], b"a  b\na c\na   z\n", b"a  b\na c\na   z\n")
    r.assert_sort("sep_space_k2b_end_b", ["-t", " ", "-k2b,2.1b"], b"a  b\na c\na   z\n", b"a  b\na c\na   z\n")
    r.assert_sort("sep_nul", ["-t", r"\0", "-k2,2"], b"b\x00z\na\x00a\nc\x00m\n", b"a\x00a\nc\x00m\nb\x00z\n")
    r.assert_sort("key_char_pos_blank_sep", ["-k1.2,1.4"], b"xbbb\nyccc\nzaaa\n", b"zaaa\nxbbb\nyccc\n")
    r.assert_sort("key_k2b_2", ["-k2b,2"], b"a  b\nb a\nc   c\n", b"b a\na  b\nc   c\n")
    r.assert_sort("key_global_b_k2", ["-b", "-k2,2"], b"a  b\nb a\nc   c\n", b"b a\na  b\nc   c\n")
    r.assert_sort("key_end_before_start", ["-t:", "-k2,1"], b"b:2\na:1\nc:3\n", b"a:1\nb:2\nc:3\n")
    r.assert_sort("key_missing_field", ["-t:", "-k5,5"], b"b:2\na:1\nc:3\n", b"a:1\nb:2\nc:3\n")
    r.assert_sort("key_overlapping", ["-k1,2", "-k2,2r"], b"a b\na a\nb a\n", b"a a\na b\nb a\n")
    r.assert_sort("key_same_field_diff_opts", ["-t,", "-k1,1f", "-k1,1"], b"a,1\nA,2\nb,3\nB,4\n", b"A,2\na,1\nB,4\nb,3\n")
    r.assert_sort("key_open_end", ["-k2"], b"a 2 z\nb 1 a\nc 2 a\n", b"b 1 a\nc 2 a\na 2 z\n")

    # 10. Zero-terminated (-z)
    r.assert_sort("zero_term", ["-z"], b"c\x00a\x00b\x00", b"a\x00b\x00c\x00")
    r.assert_sort("zero_term_no_trail", ["-z"], b"c\x00a\x00b", b"a\x00b\x00c\x00")
    r.assert_sort("zero_term_unique", ["-z", "-u"], b"b\x00a\x00b\x00c\x00a\x00", b"a\x00b\x00c\x00")
    r.assert_sort("zero_term_newlines_inside", ["-z"], b"b\n2\x00a\n1\x00", b"a\n1\x00b\n2\x00")

    # 11. Check mode (-c / -C): exit codes 0, 1, 2
    r.assert_sort("check_sorted", ["-c"], b"a\nb\nc\n", b"", expected_rc=0)
    r.assert_sort("check_unsorted", ["-c"], b"a\nc\nb\n", b"", expected_rc=1)
    r.assert_sort("check_quiet_unsorted", ["-C"], b"a\nc\nb\n", b"", expected_rc=1)
    res_quiet = r._run(r.csort_bin, ["-C"], b"a\nc\nb\n")
    r.check(res_quiet.stderr == b"", "check_quiet_silent_stderr", f"got stderr={res_quiet.stderr!r}")
    r.assert_sort("check_dups_ok", ["-c"], b"a\na\n", b"", expected_rc=0)
    r.assert_sort("check_unique_dup_fails", ["-c", "-u"], b"a\na\n", b"", expected_rc=1)
    r.assert_sort("check_k1_stable_ok", ["-c", "-s", "-k1,1"], b"a 2\na 1\nb 1\n", b"", expected_rc=0)
    r.assert_sort("check_k1_nostable_fails", ["-c", "-k1,1"], b"a 2\na 1\nb 1\n", b"", expected_rc=1)
    r.assert_sort("check_numeric", ["-c", "-n"], b"-2\n-0\n0\n10\n", b"", expected_rc=0)
    r.assert_sort("check_numeric_disorder", ["-c", "-n"], b"0\n-0\n10\n", b"", expected_rc=1)

    with tempfile.TemporaryDirectory(prefix="csort_parity_") as td:
        tdp = Path(td)

        # Error exit code 2: nonexistent file, directory, extra operand in -c
        missing = str(tdp / "does_not_exist.txt")
        r.assert_sort("err_missing_file", [missing], expected=b"", expected_rc=2)
        r.assert_sort("err_check_missing", ["-c", missing], expected=b"", expected_rc=2)
        r.assert_sort("err_dir_input", [td], expected=b"", expected_rc=2)
        r.assert_sort("err_check_dir", ["-c", td], expected=b"", expected_rc=2)
        r.assert_sort("err_check_quiet_dir", ["-C", td], expected=b"", expected_rc=2)

        f1 = tdp / "f1.txt"
        f2 = tdp / "f2.txt"
        f3 = tdp / "f3.txt"
        f_empty = tdp / "empty.txt"
        f1.write_bytes(b"1\n10\n30\n")
        f2.write_bytes(b"2\n10\n25\n")
        f3.write_bytes(b"5\n40\n")
        f_empty.write_bytes(b"")
        r.assert_sort("err_check_extra_operand", ["-c", str(f1), str(f2)], expected=b"", expected_rc=2)

        # 12. Merge mode (-m)
        r.assert_sort("merge_3_numeric", ["-m", "-n", str(f1), str(f2), str(f3)], expected=b"1\n2\n5\n10\n10\n25\n30\n40\n")
        r.assert_sort("merge_3_numeric_unique", ["-m", "-n", "-u", str(f1), str(f2), str(f3)], expected=b"1\n2\n5\n10\n25\n30\n40\n")
        r.assert_sort("merge_with_empty", ["-m", "-n", str(f_empty), str(f1), str(f_empty)], expected=b"1\n10\n30\n")

        fr1 = tdp / "fr1.txt"
        fr2 = tdp / "fr2.txt"
        fr1.write_bytes(b"30\n10\n1\n")
        fr2.write_bytes(b"25\n10\n2\n")
        r.assert_sort("merge_reverse_numeric", ["-m", "-n", "-r", str(fr1), str(fr2)], expected=b"30\n25\n10\n10\n2\n1\n")
        r.assert_sort("merge_reverse_unique", ["-m", "-n", "-r", "-u", str(fr1), str(fr2)], expected=b"30\n25\n10\n2\n1\n")

        # Multi-file missing trailing newline concatenation
        mnl1 = tdp / "mnl1.txt"
        mnl2 = tdp / "mnl2.txt"
        mnl1.write_bytes(b"delta\nalpha")
        mnl2.write_bytes(b"charlie\nbravo")
        r.assert_sort("multi_file_no_trail_nl", [str(mnl1), str(mnl2)], expected=b"alpha\nbravo\ncharlie\ndelta\n")

        # 13. In-place -o FILE (same file as input, preserving mode)
        inplace = tdp / "inplace.txt"
        inplace.write_bytes(b"zebra\napple\nmango\nbanana\n")
        os.chmod(inplace, 0o640)
        res_ip = r._run(r.csort_bin, ["-o", str(inplace), str(inplace)])
        r.check(res_ip.returncode == 0, "inplace_o_rc", f"rc={res_ip.returncode} stderr={res_ip.stderr!r}")
        r.check(inplace.read_bytes() == b"apple\nbanana\nmango\nzebra\n", "inplace_o_content", f"got={inplace.read_bytes()!r}")
        mode = stat.S_IMODE(os.stat(inplace).st_mode)
        r.check(mode == 0o640, "inplace_o_mode", f"got mode={oct(mode)}, want 0o640")

        # In-place -o with -m
        m_ip = tdp / "m_inplace.txt"
        m_ip.write_bytes(b"1\n10\n30\n")
        res_mip = r._run(r.csort_bin, ["-m", "-n", "-o", str(m_ip), str(m_ip), str(f2)])
        r.check(res_mip.returncode == 0, "merge_inplace_rc")
        r.check(m_ip.read_bytes() == b"1\n2\n10\n10\n25\n30\n", "merge_inplace_content", f"got={m_ip.read_bytes()!r}")

        # 14. Very long lines (> 80 KiB, exceeding 64 KiB reader buffer)
        long_a = b"a" * 80000 + b"1\n"
        long_b = b"a" * 80000 + b"0\n"
        long_c = b"b" * 70000 + b"\n"
        r.assert_sort("very_long_lines", [], long_c + long_a + long_b, long_b + long_a + long_c)

        # 15. External sort spill (-S 32K) + custom -T tmpdir
        rng = random.Random(2026)
        spill_lines = []
        svcs = [f"svc-{i:02d}" for i in range(12)]
        for i in range(6000):
            svc = svcs[rng.randrange(12)]
            val = rng.randrange(-500, 500)
            spill_lines.append(f"2026-04-12\t{svc}\t{val}\titem-{i % 1500:04d}\n")
        spill_file = tdp / "spill.tsv"
        spill_file.write_text("".join(spill_lines), encoding="ascii")
        spill_tmp = tdp / "tmp"
        spill_tmp.mkdir()

        # Verify external sort matches in-memory sort AND GNU sort across several modes
        for sname, sargs in [
            ("spill_default", []),
            ("spill_unique", ["-u"]),
            ("spill_multikey", ["-t", "\t", "-k2,2", "-k3,3nr"]),
            ("spill_reverse_num", ["-t", "\t", "-k3,3n", "-r"]),
        ]:
            mem_res = r._run(r.csort_bin, [*sargs, str(spill_file)])
            ext_res = r._run(r.csort_bin, ["-S", "32K", "-T", str(spill_tmp), *sargs, str(spill_file)])
            r.check(mem_res.returncode == 0 and ext_res.returncode == 0, f"{sname}_rc")
            r.check(
                mem_res.stdout == ext_res.stdout,
                f"{sname}_matches_inmem",
                f"inmem={len(mem_res.stdout)}B ext={len(ext_res.stdout)}B",
            )
            if r.gnu_sort is not None:
                gres = r._run(r.gnu_sort, [*sargs, str(spill_file)])
                r.diff_checked += 1
                r.check(ext_res.stdout == gres.stdout, f"{sname}_vs_gnu")

        # 16. Large parallel stress tests (> 20k lines exercising common-prefix skip,
        #     prefix-outlier fallback, BFS-large + LPT-leaf multi-key cascade,
        #     parallel wave-gathered output + parallel -u, and decimal precision stability)
        big_tsv = tdp / "big.tsv"
        big_lines = []
        for i in range(30000):
            svc = f"svc-{rng.randrange(16):02d}"
            lvl = ("INFO", "WARN", "ERROR", "DEBUG")[rng.randrange(4)]
            lat = rng.randrange(5000)
            big_lines.append(f"2026-04-12\t{svc}\t{lvl}\t{lat}\treq-{i % 10000:05d}\n")
        big_tsv.write_text("".join(big_lines), encoding="ascii")

        for bname, bargs in [
            ("big_default_prefix_skip", []),
            ("big_reverse_prefix_skip", ["-r"]),
            ("big_unique_parallel", ["-u"]),
            ("big_multikey_cascade", ["-t", "\t", "-k2,2", "-k4,4nr"]),
            ("big_multikey_unique", ["-t", "\t", "-k2,2", "-k4,4nr", "-u"]),
            ("big_multikey_stable", ["-t", "\t", "-k2,2", "-k4,4nr", "-s"]),
            ("big_num_col4", ["-t", "\t", "-k4,4n"]),
            ("big_fold_multikey", ["-t", "\t", "-k3,3f", "-k4,4n"]),
        ]:
            r1 = r._run(r.csort_bin, ["-j", "1", *bargs, str(big_tsv)])
            r4 = r._run(r.csort_bin, ["-j", "4", *bargs, str(big_tsv)])
            ra = r._run(r.csort_bin, [*bargs, str(big_tsv)])
            r.check(r1.returncode == 0 and r4.returncode == 0 and ra.returncode == 0, f"{bname}_rc")
            r.check(r1.stdout == r4.stdout and r1.stdout == ra.stdout, f"{bname}_j1_j4_auto_match")
            if r.gnu_sort is not None:
                gres = r._run(r.gnu_sort, [*bargs, str(big_tsv)])
                r.diff_checked += 1
                r.check(ra.stdout == gres.stdout, f"{bname}_vs_gnu")

        # Common-prefix outlier test: 25,000 lines share prefix, 1 unsampled line breaks it!
        outlier_lines = [f"2026-04-12\tline-{rng.randrange(100000):06d}\n" for _ in range(25000)]
        outlier_lines[123] = "1999-01-01\toutlier-early\n"
        outlier_lines[19877] = "9999-12-31\toutlier-late\n"
        outlier_file = tdp / "outlier.tsv"
        outlier_file.write_text("".join(outlier_lines), encoding="ascii")
        ro1 = r._run(r.csort_bin, ["-j", "1", str(outlier_file)])
        roa = r._run(r.csort_bin, [str(outlier_file)])
        r.check(ro1.returncode == 0 and roa.returncode == 0 and ro1.stdout == roa.stdout, "prefix_outlier_match")
        r.check(roa.stdout.startswith(b"1999-01-01\toutlier-early\n"), "prefix_outlier_first")
        r.check(roa.stdout.endswith(b"9999-12-31\toutlier-late\n"), "prefix_outlier_last")
        if r.gnu_sort is not None:
            gres = r._run(r.gnu_sort, [str(outlier_file)])
            r.diff_checked += 1
            r.check(roa.stdout == gres.stdout, "prefix_outlier_vs_gnu")

        # Embedded NUL safety inside multi-key radix cascade (-t, -k1,1 -k2,2n)
        nul_lines = []
        for i in range(500):
            nul_lines.append(f"abc,{rng.randrange(100)},{i}\n".encode())
        nul_lines.append(b"abc\x00extra,50,999\n")
        nul_lines.append(b"abc\x00,10,998\n")
        nul_file = tdp / "embedded_nul.csv"
        nul_file.write_bytes(b"".join(nul_lines))
        rn1 = r._run(r.csort_bin, ["-j", "1", "-t,", "-k1,1", "-k2,2n", str(nul_file)])
        rna = r._run(r.csort_bin, ["-t,", "-k1,1", "-k2,2n", str(nul_file)])
        r.check(rn1.returncode == 0 and rna.returncode == 0 and rn1.stdout == rna.stdout, "embedded_nul_cascade_match")
        if r.gnu_sort is not None:
            gres = r._run(r.gnu_sort, ["-t,", "-k1,1", "-k2,2n", str(nul_file)])
            r.diff_checked += 1
            r.check(rna.stdout == gres.stdout, "embedded_nul_cascade_vs_gnu")

        # Decimal trailing-zero stability across radix sort (> 200 lines)
        dec_lines = []
        for i in range(60):
            dec_lines.append(f"0.17000000000000000000 x{i:02d}\n")
            dec_lines.append(f"0.17 y{i:02d}\n")
            dec_lines.append(f"1.30000000000000000000 a{i:02d}\n")
            dec_lines.append(f"1.3 b{i:02d}\n")
        dec_bytes = "".join(dec_lines).encode()
        r.assert_sort("decimal_trailing_zero_stable", ["-n", "-s"], dec_bytes)
        r.assert_sort("decimal_trailing_zero_unique", ["-n", "-u"], dec_bytes, b"0.17000000000000000000 x00\n1.30000000000000000000 a00\n")

        # 17. Compound 2-key (LEX+NUM, LEX+LEX, reversed) + heavy numeric ties + -z parallel parity
        comp_tsv = tdp / "compound_large.tsv"
        comp_lines = []
        for i in range(40000):
            svc = f"svc-prod-{rng.randrange(32):02d}"
            lvl = ("INFO", "WARN", "ERROR", "DEBUG")[rng.randrange(4)]
            lat = rng.randrange(400)  # heavy ties (~100 ties per latency!)
            comp_lines.append(f"2026-04-12T12:00:{i % 60:02d}Z\t{svc}\t{lvl}\t{lat}\treq-{i:06d}\n")
        comp_lines.append("\n")  # empty line
        comp_lines.append("2026-04-12T12:00:00Z\tsvc-prod-00\tINFO\t0\tno-trail-nl")  # no trailing \n
        comp_tsv.write_text("".join(comp_lines), encoding="ascii")

        for cname, cargs in [
            ("comp_k2_k4nr", ["-t", "\t", "-k2,2", "-k4,4nr"]),
            ("comp_k2r_k4n", ["-t", "\t", "-k2,2r", "-k4,4n"]),
            ("comp_k2_k3f", ["-t", "\t", "-k2,2", "-k3,3f"]),
            ("comp_k2_k4nr_u", ["-t", "\t", "-k2,2", "-k4,4nr", "-u"]),
            ("comp_k2_k4nr_s", ["-t", "\t", "-k2,2", "-k4,4nr", "-s"]),
            ("comp_k4n_heavy_ties", ["-t", "\t", "-k4,4n"]),
            ("comp_k4nr_heavy_ties", ["-t", "\t", "-k4,4nr"]),
        ]:
            r1 = r._run(r.csort_bin, ["-j", "1", *cargs, str(comp_tsv)])
            ra = r._run(r.csort_bin, [*cargs, str(comp_tsv)])
            r.check(r1.returncode == 0 and ra.returncode == 0 and r1.stdout == ra.stdout, f"{cname}_j1_auto")
            if r.gnu_sort is not None:
                gres = r._run(r.gnu_sort, [*cargs, str(comp_tsv)])
                r.diff_checked += 1
                r.check(ra.stdout == gres.stdout, f"{cname}_vs_gnu")

        # Large -z NUL-terminated parallel sort spanning > 2 MiB (multiple 1 MiB slabs)
        big_z = tdp / "big_z.bin"
        big_z.write_bytes(b"\x00".join(
            f"2026-04-12\trec-{rng.randrange(50000):05d}\tpayload-{i:06d}".encode()
            for i in range(45000)
        ))
        rz1 = r._run(r.csort_bin, ["-j", "1", "-z", str(big_z)])
        rza = r._run(r.csort_bin, ["-z", str(big_z)])
        r.check(rz1.returncode == 0 and rza.returncode == 0 and rz1.stdout == rza.stdout, "big_z_j1_auto")
        if r.gnu_sort is not None:
            gres = r._run(r.gnu_sort, ["-z", str(big_z)])
            r.diff_checked += 1
            r.check(rza.stdout == gres.stdout, "big_z_vs_gnu")

        # 18. -M / --month-sort (live differential vs LC_ALL=C gsort -M)
        month_data = (
            b"DEC\njan\nFEB\nfoo\n  mar\n\tAPR\n\vfeb\nMay\njune\nJULY\naug\nsep\noct\nnov\n"
            b"\n123\nja\njanX\nJanuary\n"
        )
        r.assert_sort("month_core", ["-M"], month_data)
        r.assert_sort("month_long_opt", ["--month-sort"], month_data)
        r.assert_sort("month_reverse", ["-M", "-r"], month_data)
        r.assert_sort("month_unique", ["-M", "-u"], month_data)
        r.assert_sort("month_key_k2M", ["-t,", "-k2,2M"], b"1,DEC\n2,jan\n3,foo\n4,FEB\n5,  mar\n")
        r.assert_sort("month_key_k2Mr", ["-t,", "-k2,2Mr", "-k1,1n"], b"2,JAN\n1,JAN\n3,DEC\n4,unknown\n")
        # Large parallel -M check (20,000 rows)
        months = ["JAN", "feb", "Mar", "APR", "may", "Jun", "JUL", "aug", "SEP", "oct", "NOV", "DEC", "xxx"]
        m_big = tdp / "months_20k.csv"
        m_big.write_text(
            "".join(f"{i:05d},{months[rng.randrange(len(months))]}\n" for i in range(20000)),
            encoding="ascii",
        )
        rm1 = r._run(r.csort_bin, ["-j", "1", "-t,", "-k2,2M", str(m_big)])
        rma = r._run(r.csort_bin, ["-t,", "-k2,2M", str(m_big)])
        r.check(rm1.returncode == 0 and rma.returncode == 0 and rm1.stdout == rma.stdout, "month_20k_j1_auto")
        if r.gnu_sort is not None:
            gres = r._run(r.gnu_sort, ["-t,", "-k2,2M", str(m_big)])
            r.diff_checked += 1
            r.check(rma.stdout == gres.stdout, "month_20k_vs_gnu")

        # 19. --files0-from=F (live differential vs LC_ALL=C gsort --files0-from)
        f0a = tdp / "f0_a.txt"
        f0b = tdp / "f0_b.txt"
        f0a.write_bytes(b"zebra\napple\n")
        f0b.write_bytes(b"mango\nbanana\n")
        f0_list = tdp / "files0.bin"
        f0_list.write_bytes(str(f0a).encode() + b"\x00" + str(f0b).encode() + b"\x00")
        r.assert_sort("files0_from_file", [f"--files0-from={f0_list}"], expected=b"apple\nbanana\nmango\nzebra\n")
        # Without trailing NUL
        f0_list_notrail = tdp / "files0_notrail.bin"
        f0_list_notrail.write_bytes(str(f0a).encode() + b"\x00" + str(f0b).encode())
        r.assert_sort("files0_from_no_trail_nul", [f"--files0-from={f0_list_notrail}"], expected=b"apple\nbanana\nmango\nzebra\n")
        # From stdin (--files0-from=-)
        r.assert_sort(
            "files0_from_stdin",
            ["--files0-from=-"],
            stdin_data=str(f0a).encode() + b"\x00" + str(f0b).encode() + b"\x00",
            expected=b"apple\nbanana\nmango\nzebra\n",
        )
        # Error cases: extra operand, empty list, zero-length name, '-' from stdin
        r.assert_sort("files0_extra_operand", [f"--files0-from={f0_list}", str(f0a)], expected=b"", expected_rc=2)
        f0_empty = tdp / "files0_empty.bin"
        f0_empty.write_bytes(b"")
        r.assert_sort("files0_empty_err", [f"--files0-from={f0_empty}"], expected=b"", expected_rc=2)
        f0_zlen = tdp / "files0_zlen.bin"
        f0_zlen.write_bytes(b"\x00" + str(f0a).encode() + b"\x00")
        r.assert_sort("files0_zerolen_err", [f"--files0-from={f0_zlen}"], expected=b"", expected_rc=2)
        r.assert_sort("files0_stdin_dash_err", ["--files0-from=-"], stdin_data=b"-\x00", expected=b"", expected_rc=2)

        # 20. --header[=N] across modes: default=1, =2, -o in-place, -u, -k/-t/-r, -z, -c/-C, -S spill
        csv_hdr = b"z_col1,z_col2\n---\ncharlie,30\nalpha,10\nbravo,20\nalpha,10\n"
        r.assert_sort(
            "header_default_1",
            ["--header"],
            stdin_data=b"header_z\nb\na\nc\n",
            expected=b"header_z\na\nb\nc\n",
            check_gnu=False,
        )
        r.assert_sort(
            "header_2_k_t_u_r",
            ["--header=2", "-t,", "-k2,2nr", "-u"],
            stdin_data=csv_hdr,
            expected=b"z_col1,z_col2\n---\ncharlie,30\nbravo,20\nalpha,10\n",
            check_gnu=False,
        )
        r.assert_sort(
            "header_zero_term",
            ["--header=2", "-z"],
            stdin_data=b"H2\x00H1\x00c\x00a\x00b\x00",
            expected=b"H2\x00H1\x00a\x00b\x00c\x00",
            check_gnu=False,
        )
        r.assert_sort(
            "header_check_pass",
            ["--header=2", "-c"],
            stdin_data=b"ZZZ\nYYY\na\nb\nc\n",
            expected=b"",
            expected_rc=0,
            check_gnu=False,
        )
        r.assert_sort(
            "header_check_fail",
            ["--header=2", "-C"],
            stdin_data=b"ZZZ\nYYY\na\nc\nb\n",
            expected=b"",
            expected_rc=1,
            check_gnu=False,
        )
        r.assert_sort(
            "header_gt_lines",
            ["--header=10"],
            stdin_data=b"z\na\n",
            expected=b"z\na\n",
            check_gnu=False,
        )
        # In-place -o + external spill -S 64K with --header=2
        hdr_file = tdp / "hdr_spill.csv"
        hdr_rows = ["ZZZ_HDR1,val\n", "YYY_HDR2,val\n"] + [
            f"row_{i:05d},{(i * 997) % 5000}\n" for i in range(4000)
        ]
        hdr_file.write_text("".join(hdr_rows), encoding="ascii")
        res_h_mem = r._run(r.csort_bin, ["--header=2", "-t,", "-k2,2n", str(hdr_file)])
        res_h_ext = r._run(r.csort_bin, ["--header=2", "-S", "64K", "-t,", "-k2,2n", "-o", str(hdr_file), str(hdr_file)])
        r.check(
            res_h_mem.returncode == 0 and res_h_ext.returncode == 0
            and hdr_file.read_bytes() == res_h_mem.stdout
            and res_h_mem.stdout.startswith(b"ZZZ_HDR1,val\nYYY_HDR2,val\n"),
            "header_2_external_spill_and_inplace",
            f"rc={res_h_mem.returncode}/{res_h_ext.returncode}",
        )
        # Reject invalid/negative --header values
        for bad_hdr in ("--header=-1", "--header=abc", "--header=", "--header=+2"):
            rb = r._run(r.csort_bin, [bad_hdr], b"a\nb\n")
            r.check(rb.returncode == 2 and len(rb.stderr) > 0, f"header_reject_{bad_hdr}", f"rc={rb.returncode}")

        # 21. -R / --random-sort: identical keys grouped, -u, -k2,2R, external spill -S, non-deterministic seed
        rand_lines = []
        for rep in range(4):
            for k in range(30):
                rand_lines.append(f"grp_{k:02d}\n".encode())
        rand_in = b"".join(rand_lines)
        seen_orders = set()
        for trial in range(4):
            rr = r._run(r.csort_bin, ["-R"], rand_in)
            r.check(rr.returncode == 0, f"random_sort_rc_{trial}")
            out_lines = rr.stdout.splitlines()
            r.check(sorted(out_lines) == sorted(rand_in.splitlines()), f"random_sort_multiset_{trial}")
            # Identical keys must form contiguous groups of 4
            groups = [out_lines[i : i + 4] for i in range(0, len(out_lines), 4)]
            r.check(all(len(set(g)) == 1 for g in groups), f"random_sort_grouped_{trial}")
            seen_orders.add(rr.stdout)
        r.check(len(seen_orders) > 1, "random_sort_varies_across_invocations")

        # -R -u deduplicates identical keys
        rru = r._run(r.csort_bin, ["-R", "-u"], rand_in)
        r.check(rru.returncode == 0 and len(rru.stdout.splitlines()) == 30, "random_sort_unique")

        # -t, -k2,2R groups identical column-2 keys together
        k2r_in = b"".join(f"{r_i},k{k:02d}\n".encode() for r_i in range(3) for k in range(20))
        rk2 = r._run(r.csort_bin, ["-t,", "-k2,2R"], k2r_in)
        r.check(rk2.returncode == 0, "random_sort_k2R_rc")
        k2_keys = [line.split(b",")[1] for line in rk2.stdout.splitlines()]
        k2_groups = [k2_keys[i : i + 3] for i in range(0, len(k2_keys), 3)]
        r.check(len(k2_keys) == 60 and all(len(set(g)) == 1 for g in k2_groups), "random_sort_k2R_grouped")


def main() -> int:
    parser = argparse.ArgumentParser(description="GNU coreutils sort parity test suite for csort")
    parser.add_argument("--csort", required=True, help="Path to csort executable")
    args = parser.parse_args()

    gnu_sort = detect_gnu_sort()
    runner = ParityRunner(args.csort, gnu_sort)
    run_all_tests(runner)

    mode = f"differential vs {gnu_sort} ({runner.diff_checked} checks)" if gnu_sort else "standalone (GNU sort not found)"
    print(f"csort_parity_tests: {runner.passed} passed, {runner.failed} failed [{mode}]")
    return 0 if runner.failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
