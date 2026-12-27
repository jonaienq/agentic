#!/usr/bin/env python3
"""GNU coreutils uniq conformance & live differential parity test suite for cuniq.

Ports GNU coreutils tests/misc/uniq.pl coverage plus large parallel-chunk
boundary stitching, long-line streaming (>256 KiB), file I/O, and agentic
-U/--unsorted and --top N extensions.

Runs standalone exact assertions AND live differential comparisons against
LC_ALL=C guniq (when installed on PATH).

Usage:
  python3 tests/test_parity.py /path/to/cuniq [-v]
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from typing import Optional


def find_gnu_uniq() -> Optional[str]:
    for cand in ("guniq", "uniq"):
        path = shutil.which(cand)
        if not path:
            continue
        try:
            r = subprocess.run([path, "--version"], capture_output=True, timeout=5)
            if r.returncode == 0 and b"GNU coreutils" in r.stdout:
                return path
        except OSError:
            pass
    return None


class Runner:
    def __init__(self, cuniq_bin: str, guniq_bin: Optional[str], verbose: bool) -> None:
        self.cuniq = cuniq_bin
        self.guniq = guniq_bin
        self.verbose = verbose
        self.passed = 0
        self.failed = 0
        self.diff_checks = 0
        self.env = os.environ.copy()
        self.env["LC_ALL"] = "C"

    def _run(self, exe: str, args: list[str], stdin_data: Optional[bytes]) -> subprocess.CompletedProcess[bytes]:
        return subprocess.run(
            [exe, *args],
            input=stdin_data,
            capture_output=True,
            env=self.env,
            timeout=30,
        )

    def check(self, cond: bool, name: str, detail: str = "") -> None:
        if cond:
            self.passed += 1
            if self.verbose:
                print(f"  PASS  {name}")
        else:
            self.failed += 1
            print(f"  FAIL  {name}: {detail}", file=sys.stderr)

    def assert_case(
        self,
        name: str,
        args: list[str],
        data: bytes,
        expected: bytes,
        *,
        diff_gnu: bool = True,
        test_file_and_pipe: bool = True,
    ) -> None:
        # 1. Stdin pipe path
        r_pipe = self._run(self.cuniq, args, data)
        self.check(
            r_pipe.returncode == 0 and r_pipe.stdout == expected,
            f"{name} [pipe]",
            f"rc={r_pipe.returncode} got={r_pipe.stdout[:200]!r} exp={expected[:200]!r} err={r_pipe.stderr!r}",
        )

        # 2. Regular file (mmap) path
        if test_file_and_pipe:
            with tempfile.NamedTemporaryFile(delete=False) as tf:
                tf.write(data)
                fpath = tf.name
            try:
                r_file = self._run(self.cuniq, [*args, fpath], None)
                self.check(
                    r_file.returncode == 0 and r_file.stdout == expected,
                    f"{name} [file]",
                    f"rc={r_file.returncode} got={r_file.stdout[:200]!r} exp={expected[:200]!r} err={r_file.stderr!r}",
                )
            finally:
                os.unlink(fpath)

        # 3. Live differential check against GNU coreutils uniq
        if diff_gnu and self.guniq is not None:
            rg = self._run(self.guniq, args, data)
            self.diff_checks += 1
            self.check(
                rg.returncode == 0 and r_pipe.stdout == rg.stdout,
                f"{name} [vs guniq]",
                f"cuniq={r_pipe.stdout[:200]!r} guniq={rg.stdout[:200]!r} g_rc={rg.returncode}",
            )


def run_gnu_uniq_pl_cases(r: Runner) -> None:
    """Ported cases from GNU coreutils tests/misc/uniq.pl."""
    # Basic & empty inputs
    r.assert_case("empty", [], b"", b"")
    r.assert_case("single_nl", [], b"\n", b"\n")
    r.assert_case("multi_empty_lines", [], b"\n\n\n", b"\n")
    r.assert_case("single_no_nl", [], b"a", b"a\n")
    r.assert_case("dup_no_nl", [], b"a\na", b"a\n")
    r.assert_case("diff_no_nl", [], b"a\nb", b"a\nb\n")
    r.assert_case("basic_runs", [], b"a\na\nb\nc\nc\nc\na\n", b"a\nb\nc\na\n")
    r.assert_case("trailing_dup_no_nl", [], b"a\nb\nb", b"a\nb\n")
    r.assert_case("embedded_nul", [], b"a\x00b\na\x00b\na\x00c\n", b"a\x00b\na\x00c\n")

    # -c / --count
    r.assert_case("count_basic", ["-c"], b"a\na\nb\nc\nc\nc\n", b"      2 a\n      1 b\n      3 c\n")
    r.assert_case("count_long_opt", ["--count"], b"a\nb\n", b"      1 a\n      1 b\n")
    r.assert_case("count_empty", ["-c"], b"", b"")
    r.assert_case("count_no_nl", ["-c"], b"a\na\nb", b"      2 a\n      1 b\n")

    # -d / --repeated and -u / --unique combinations
    r.assert_case("dup_only", ["-d"], b"a\na\nb\nc\nc\nc\nd\n", b"a\nc\n")
    r.assert_case("dup_none", ["-d"], b"a\nb\nc\n", b"")
    r.assert_case("dup_count", ["-c", "-d"], b"a\na\nb\nc\nc\n", b"      2 a\n      2 c\n")
    r.assert_case("uniq_only", ["-u"], b"a\na\nb\nc\nc\nd\n", b"b\nd\n")
    r.assert_case("uniq_none", ["-u"], b"a\na\nb\nb\n", b"")
    r.assert_case("uniq_count", ["-c", "-u"], b"a\na\nb\nc\nc\nd\n", b"      1 b\n      1 d\n")
    r.assert_case("dup_and_uniq", ["-d", "-u"], b"a\na\nb\nc\nc\n", b"")
    r.assert_case("count_dup_uniq", ["-c", "-d", "-u"], b"a\na\nb\n", b"")

    # -D / --all-repeated (none|prepend|separate) & -D -u & -D -d
    r.assert_case("all_rep_short", ["-D"], b"a\na\nb\nc\nc\nc\nd\n", b"a\na\nc\nc\nc\n")
    r.assert_case("all_rep_none", ["--all-repeated=none"], b"a\na\nb\nc\nc\n", b"a\na\nc\nc\n")
    r.assert_case("all_rep_prepend", ["--all-repeated=prepend"], b"a\na\nb\nc\nc\n", b"\na\na\n\nc\nc\n")
    r.assert_case("all_rep_prepend_nodup", ["--all-repeated=prepend"], b"a\nb\nc\n", b"")
    r.assert_case("all_rep_separate", ["--all-repeated=separate"], b"a\na\nb\nc\nc\nd\nd\n", b"a\na\n\nc\nc\n\nd\nd\n")
    r.assert_case("all_rep_separate_single", ["--all-repeated=separate"], b"a\na\n", b"a\na\n")
    r.assert_case("all_rep_separate_nodup", ["--all-repeated=separate"], b"a\nb\nc\n", b"")
    r.assert_case("all_rep_with_u", ["-D", "-u"], b"a\na\nb\nc\nc\nc\n", b"a\nc\nc\n")
    r.assert_case("all_rep_with_d", ["-D", "-d"], b"a\na\nb\nc\nc\n", b"a\na\nc\nc\n")

    # -i / --ignore-case
    r.assert_case("icase_basic", ["-i"], b"Foo\nfoo\nFOO\nbar\nBAR\n", b"Foo\nbar\n")
    r.assert_case("icase_count", ["-i", "-c"], b"A\na\nB\nb\nb\n", b"      2 A\n      3 B\n")
    r.assert_case("icase_all_rep", ["-i", "-D"], b"Foo\nfoo\nFOO\nbar\n", b"Foo\nfoo\nFOO\n")
    r.assert_case("icase_non_ascii", ["-i"], b"\xc0\n\xe0\n", b"\xc0\n\xe0\n")

    # -f / --skip-fields (spaces, tabs, leading blanks, blank-only lines)
    r.assert_case("skip_f0", ["-f", "0"], b"a a\nb a\n", b"a a\nb a\n")
    r.assert_case("skip_f1_basic", ["-f", "1"], b"a a\nb a\n", b"a a\n")
    r.assert_case("skip_f1_leading_blanks", ["-f", "1"], b"  a foo\n\t\tb foo\nc bar\n", b"  a foo\nc bar\n")
    r.assert_case("skip_f1_trailing_blank_diff", ["-f", "1"], b"a  x\nb x\n", b"a  x\nb x\n")
    r.assert_case("skip_f1_tabs", ["-f", "1"], b"a\tb\nc\tb\n", b"a\tb\n")
    r.assert_case("skip_f1_blank_only", ["-f", "1"], b"   \n\t\n", b"   \n")
    r.assert_case("skip_f2_excess", ["-f", "2"], b"a b\nc d\n", b"a b\n")
    r.assert_case("skip_f2_match", ["--skip-fields=2"], b"1 2 x\n3 4 x\n5 6 y\n", b"1 2 x\n5 6 y\n")

    # -s / --skip-chars
    r.assert_case("skip_s0", ["-s", "0"], b"ab\nac\n", b"ab\nac\n")
    r.assert_case("skip_s1", ["-s", "1"], b"aa\nba\n", b"aa\n")
    r.assert_case("skip_s2_short", ["-s", "2"], b"a\nb\n", b"a\n")
    r.assert_case("skip_s5_long", ["--skip-chars=5"], b"12345same\nabcdesame\n12345diff\n", b"12345same\n12345diff\n")

    # -w / --check-chars
    r.assert_case("check_w0", ["-w", "0"], b"abc\ndef\nghi\n", b"abc\n")
    r.assert_case("check_w0_count", ["-w", "0", "-c"], b"abc\ndef\nghi\n", b"      3 abc\n")
    r.assert_case("check_w1", ["-w", "1"], b"a1\na2\nb1\n", b"a1\nb1\n")
    r.assert_case("check_w3", ["--check-chars=3"], b"abc1\nabc2\nabd1\n", b"abc1\nabd1\n")
    r.assert_case("check_w100", ["-w", "100"], b"abc\nabc\nabd\n", b"abc\nabd\n")

    # Combined -f, -s, -w, -i
    r.assert_case("comb_f_s", ["-f", "1", "-s", "3"], b"f1 xxfoo\nf2 yyfoo\nf3 zzbar\n", b"f1 xxfoo\nf3 zzbar\n")
    r.assert_case("comb_f_s_w", ["-f", "1", "-s", "1", "-w", "2"], b"1 abX\n2 abY\n3 acZ\n", b"1 abX\n3 acZ\n")
    r.assert_case("comb_f_s_w_i", ["-f", "1", "-s", "1", "-w", "3", "-i", "-c"],
                  b"a foo1\nb FOO2\nc bar1\n", b"      2 a foo1\n      1 c bar1\n")
    r.assert_case("comb_s_w", ["-s", "1", "-w", "1"], b"ax1\nby1\ncx2\n", b"ax1\nby1\ncx2\n")

    # -z / --zero-terminated
    r.assert_case("zero_basic", ["-z"], b"a\nb\x00a\nb\x00c\x00", b"a\nb\x00c\x00")
    r.assert_case("zero_count", ["-z", "-c"], b"a\nb\x00a\nb\x00c\x00", b"      2 a\nb\x00      1 c\x00")
    r.assert_case("zero_all_rep_sep", ["-z", "--all-repeated=separate"],
                  b"a\x00a\x00b\x00c\x00c\x00", b"a\x00a\x00\x00c\x00c\x00")
    r.assert_case("zero_no_trailing_nul", ["-z"], b"a\x00a", b"a\x00")
    r.assert_case("zero_skip_f1_nl", ["-z", "-f", "1"], b"a\nx\x00b\ny\x00c\ny\x00", b"a\nx\x00b\ny\x00")


def run_long_lines_and_io_tests(r: Runner) -> None:
    # Lines > 256 KiB (300 KiB duplicated + unique)
    big_a = b"A" * (300 * 1024) + b"1"
    big_b = b"A" * (300 * 1024) + b"2"
    big_data = big_a + b"\n" + big_a + b"\n" + big_b + b"\n"
    r.assert_case("long_line_300k_plain", [], big_data, big_a + b"\n" + big_b + b"\n")
    r.assert_case("long_line_300k_count", ["-c"], big_data,
                  b"      2 " + big_a + b"\n      1 " + big_b + b"\n")

    # INPUT OUTPUT file operands, '-' operands, in-place INPUT == OUTPUT, error cases
    with tempfile.TemporaryDirectory() as d:
        inp = os.path.join(d, "in.txt")
        out = os.path.join(d, "out.txt")
        with open(inp, "wb") as f:
            f.write(b"x\nx\ny\nz\nz\nz\n")

        res = r._run(r.cuniq, ["-c", inp, out], None)
        got = open(out, "rb").read() if os.path.exists(out) else b""
        r.check(
            res.returncode == 0 and got == b"      2 x\n      1 y\n      3 z\n",
            "input_output_files",
            f"rc={res.returncode} got={got!r}",
        )

        # In-place safety: cuniq in.txt in.txt
        res2 = r._run(r.cuniq, ["-d", inp, inp], None)
        got2 = open(inp, "rb").read()
        r.check(res2.returncode == 0 and got2 == b"x\nz\n", "inplace_same_file", f"got={got2!r}")

        # '-' as input + output file
        out2 = os.path.join(d, "out2.txt")
        res3 = r._run(r.cuniq, ["-", out2], b"p\np\nq\n")
        got3 = open(out2, "rb").read() if os.path.exists(out2) else b""
        r.check(res3.returncode == 0 and got3 == b"p\nq\n", "dash_in_file_out", f"got={got3!r}")

        # Missing input file -> rc=1
        res_err = r._run(r.cuniq, [os.path.join(d, "nonexistent.txt")], None)
        r.check(res_err.returncode == 1 and len(res_err.stderr) > 0, "missing_input_rc1", f"rc={res_err.returncode}")

        # -c -D rejected
        res_cd = r._run(r.cuniq, ["-c", "-D"], b"a\na\n")
        r.check(res_cd.returncode != 0 and len(res_cd.stderr) > 0, "reject_c_and_D", f"rc={res_cd.returncode}")

        # Extra operand rejected
        res_ex = r._run(r.cuniq, [inp, out, out2], None)
        r.check(res_ex.returncode == 2, "extra_operand_rc2", f"rc={res_ex.returncode}")


def run_large_parallel_stitch_tests(r: Runner) -> None:
    """Exercise >= 4 MiB parallel chunked dedup & O(T) boundary stitching."""
    with tempfile.TemporaryDirectory() as d:
        # 1. 5.5 MiB mixed unique + dup runs + case variations + missing final newline
        p_mix = os.path.join(d, "mix_5m.txt")
        parts: list[bytes] = []
        for i in range(160000):
            g = i // 2
            parts.append(f"f{g % 9} key_{g:05d} payload_abcdef_{g:05d}\n".encode())
            if i % 11 == 0:
                parts.append(f"F{g % 9} KEY_{g:05d} PAYLOAD_ABCDEF_{g:05d}\n".encode())
            if i % 17 == 0:
                parts.append(f"u{i % 9} solo_{i:05d} unique_line\n".encode())
        raw = b"".join(parts)[:-1]  # strip final newline
        assert len(raw) >= 5 * 1024 * 1024
        with open(p_mix, "wb") as f:
            f.write(raw)

        flag_sets = [
            [],
            ["-c"],
            ["-d"],
            ["-u"],
            ["-D"],
            ["--all-repeated=prepend"],
            ["--all-repeated=separate"],
            ["-D", "-u"],
            ["-i", "-c"],
            ["-f", "1", "-c"],
            ["-s", "2", "-w", "10", "-c"],
        ]
        for flags in flag_sets:
            label = " ".join(flags) if flags else "default"
            rf = r._run(r.cuniq, [*flags, p_mix], None)
            if r.guniq is not None:
                rg = r._run(r.guniq, [*flags, p_mix], None)
                r.diff_checks += 1
                r.check(
                    rf.returncode == 0 and rg.returncode == 0 and rf.stdout == rg.stdout,
                    f"parallel_5m_{label} [vs guniq]",
                    f"rc={rf.returncode}/{rg.returncode} len={len(rf.stdout)}/{len(rg.stdout)}",
                )
            else:
                # Compare parallel file path vs serial pipe path
                rp = r._run(r.cuniq, flags, raw)
                r.check(
                    rf.returncode == 0 and rp.returncode == 0 and rf.stdout == rp.stdout,
                    f"parallel_5m_{label} [file vs pipe]",
                    f"len={len(rf.stdout)}/{len(rp.stdout)}",
                )

        # 2. 5 MiB all-identical lines (1 single duplicate run spanning >16 chunks!)
        p_same = os.path.join(d, "same_5m.txt")
        line = b"identical line spanning all parallel worker chunks 0123456789\n"
        reps = (5 * 1024 * 1024) // len(line) + 5
        raw_same = line * reps
        with open(p_same, "wb") as f:
            f.write(raw_same)

        for flags, exp in [
            ([], line),
            (["-c"], f"{reps:7d} ".encode() + line),
            (["-d"], line),
            (["-u"], b""),
            (["-D"], raw_same),
            (["--all-repeated=prepend"], b"\n" + raw_same),
            (["--all-repeated=separate"], raw_same),
            (["-D", "-u"], raw_same[len(line):]),
        ]:
            label = " ".join(flags) if flags else "default"
            rf = r._run(r.cuniq, [*flags, p_same], None)
            r.check(rf.returncode == 0 and rf.stdout == exp, f"parallel_all_same_{label}", f"got={rf.stdout[:80]!r}")

        # 2b. 5 MiB alternating-case single group (-i across >16 chunks)
        p_same_i = os.path.join(d, "same_icase_5m.txt")
        line_up = line.upper()
        raw_same_i = b"".join(line if (k % 2 == 0) else line_up for k in range(reps))
        with open(p_same_i, "wb") as f:
            f.write(raw_same_i)
        for flags, exp in [
            (["-i"], line),
            (["-i", "-c"], f"{reps:7d} ".encode() + line),
            (["-i", "-d"], line),
            (["-i", "-u"], b""),
            (["-i", "-D"], raw_same_i),
        ]:
            label = " ".join(flags)
            rf = r._run(r.cuniq, [*flags, p_same_i], None)
            r.check(rf.returncode == 0 and rf.stdout == exp, f"parallel_all_same_icase_{label}", f"len={len(rf.stdout)}/{len(exp)}")

        # 2c. Exact 256 KiB chunk-edge boundary duplicates (>4.5 MiB) + -z NUL-delimited parallel parity
        p_edge = os.path.join(d, "edge_256k_5m.txt")
        eparts: list[bytes] = []
        cur_len = 0
        for chunk in range(18):
            target = (chunk + 1) * 256 * 1024
            guard = 32 - (chunk % 3)
            lidx = 0
            while cur_len + guard + 48 < target:
                s = f"f{chunk % 4} k{chunk:02d}_{lidx:05d}_u\n".encode()
                eparts.append(s)
                cur_len += len(s)
                lidx += 1
            pad = max(0, target - cur_len - guard)
            if pad > 2:
                s = (b"p" * (pad - 1)) + b"\n"
                eparts.append(s)
                cur_len += len(s)
            bline = f"f1 edge_{chunk:02d}_dup_boundary_line\n".encode()
            eparts.append(bline)
            eparts.append(bline)
            cur_len += 2 * len(bline)
            if chunk % 2 == 0:
                bup = bline.upper()
                eparts.append(bup)
                cur_len += len(bup)
        raw_edge = b"".join(eparts)[:-1]
        assert len(raw_edge) > 4 * 1024 * 1024
        with open(p_edge, "wb") as f:
            f.write(raw_edge)

        for flags in [
            [],
            ["-c"],
            ["-d"],
            ["-u"],
            ["-D"],
            ["--all-repeated=separate"],
            ["-i"],
            ["-i", "-u"],
            ["-f", "1", "-s", "1", "-w", "8"],
        ]:
            label = " ".join(flags) if flags else "default"
            rf = r._run(r.cuniq, [*flags, p_edge], None)
            rp = r._run(r.cuniq, flags, raw_edge)
            r.check(
                rf.returncode == 0 and rp.returncode == 0 and rf.stdout == rp.stdout,
                f"parallel_edge_256k_{label} [file vs pipe]",
                f"len={len(rf.stdout)}/{len(rp.stdout)}",
            )
            if r.guniq is not None:
                rg = r._run(r.guniq, [*flags, p_edge], None)
                r.diff_checks += 1
                r.check(
                    rg.returncode == 0 and rf.stdout == rg.stdout,
                    f"parallel_edge_256k_{label} [vs guniq]",
                    f"len={len(rf.stdout)}/{len(rg.stdout)}",
                )

        p_z5m = os.path.join(d, "zero_5m.bin")
        raw_z5m = raw_edge.replace(b"\n", b"\x00")
        with open(p_z5m, "wb") as f:
            f.write(raw_z5m)
        for flags in [["-z"], ["-z", "-c"], ["-z", "-u"], ["-z", "-D"]]:
            label = " ".join(flags)
            rf = r._run(r.cuniq, [*flags, p_z5m], None)
            rp = r._run(r.cuniq, flags, raw_z5m)
            r.check(
                rf.returncode == 0 and rp.returncode == 0 and rf.stdout == rp.stdout,
                f"parallel_zero_5m_{label} [file vs pipe]",
                f"len={len(rf.stdout)}/{len(rp.stdout)}",
            )
            if r.guniq is not None:
                rg = r._run(r.guniq, [*flags, p_z5m], None)
                r.diff_checks += 1
                r.check(
                    rg.returncode == 0 and rf.stdout == rg.stdout,
                    f"parallel_zero_5m_{label} [vs guniq]",
                    f"len={len(rf.stdout)}/{len(rg.stdout)}",
                )

        # 3. >650 KiB regular file (256 KiB chunked streaming) with runs spanning 256 KiB
        #    and 512 KiB boundaries + >280 KiB single line duplicated across boundaries
        p_chunked = os.path.join(d, "chunked_700k.txt")
        cparts: list[bytes] = []
        for i in range(6500):
            g = i // 2
            cparts.append(f"f{g % 5} key_{g:05d} payload_chunk_boundary\n".encode())
            if i % 9 == 0:
                cparts.append(f"F{g % 5} KEY_{g:05d} PAYLOAD_CHUNK_BOUNDARY\n".encode())
        cparts.extend([b"f1 straddle_256k_boundary_run_line\n"] * 200)
        giant_290k = b"f2 " + (b"Q" * (290 * 1024)) + b"X"
        cparts.append(giant_290k + b"\n")
        cparts.append(giant_290k + b"\n")
        cparts.append(giant_290k[:-1] + b"x\n")
        cparts.append(b"f9 tail_without_newline")
        raw_chunked = b"".join(cparts)
        assert 600 * 1024 < len(raw_chunked) < 4 * 1024 * 1024
        with open(p_chunked, "wb") as f:
            f.write(raw_chunked)

        for flags in [
            [],
            ["-c"],
            ["-d"],
            ["-u"],
            ["-D"],
            ["--all-repeated=prepend"],
            ["--all-repeated=separate"],
            ["-D", "-u"],
            ["-i", "-c"],
            ["-f", "1", "-c"],
            ["-s", "3", "-w", "10", "-c"],
        ]:
            label = " ".join(flags) if flags else "default"
            rf = r._run(r.cuniq, [*flags, p_chunked], None)
            rp = r._run(r.cuniq, flags, raw_chunked)
            r.check(
                rf.returncode == 0 and rp.returncode == 0 and rf.stdout == rp.stdout,
                f"chunked_700k_{label} [file vs pipe]",
                f"rc={rf.returncode}/{rp.returncode} len={len(rf.stdout)}/{len(rp.stdout)}",
            )
            if r.guniq is not None:
                rg = r._run(r.guniq, [*flags, p_chunked], None)
                r.diff_checks += 1
                r.check(
                    rg.returncode == 0 and rf.stdout == rg.stdout,
                    f"chunked_700k_{label} [vs guniq]",
                    f"len={len(rf.stdout)}/{len(rg.stdout)}",
                )

        # 4. >650 KiB and >4.5 MiB NUL-delimited (-z) files spanning 256 KiB boundaries
        p_z700 = os.path.join(d, "zero_700k.bin")
        zraw = b"".join(
            f"rec_{i // 3:05d}\nmulti_line_{i // 3:05d}\x00".encode() for i in range(30000)
        )
        assert len(zraw) > 650 * 1024
        with open(p_z700, "wb") as f:
            f.write(zraw)

        for flags in [["-z"], ["-z", "-c"], ["-z", "-d"], ["-z", "-u"], ["-z", "--all-repeated=separate"]]:
            label = " ".join(flags)
            rf = r._run(r.cuniq, [*flags, p_z700], None)
            rp = r._run(r.cuniq, flags, zraw)
            r.check(
                rf.returncode == 0 and rp.returncode == 0 and rf.stdout == rp.stdout,
                f"zero_700k_{label} [file vs pipe]",
                f"len={len(rf.stdout)}/{len(rp.stdout)}",
            )
            if r.guniq is not None:
                rg = r._run(r.guniq, [*flags, p_z700], None)
                r.diff_checks += 1
                r.check(
                    rg.returncode == 0 and rf.stdout == rg.stdout,
                    f"zero_700k_{label} [vs guniq]",
                    f"len={len(rf.stdout)}/{len(rg.stdout)}",
                )

        # 5. >4.5 MiB parallel pread() file with >560 KiB giant lines (empty intermediate slices)
        p_giant_par = os.path.join(d, "giant_parallel_5m.txt")
        g1 = b"A" + (b"M" * (560 * 1024)) + b"1\n"
        g2 = b"A" + (b"M" * (560 * 1024)) + b"2\n"
        short_block = b"".join(f"mid_{i // 2:04d}\n".encode() for i in range(4000))
        raw_gp = (g1 * 3) + short_block + (g2 * 6)[:-1]
        assert len(raw_gp) > 4 * 1024 * 1024
        with open(p_giant_par, "wb") as f:
            f.write(raw_gp)

        for flags in [[], ["-c"], ["-d"], ["-u"], ["--all-repeated=separate"]]:
            label = " ".join(flags) if flags else "default"
            rf = r._run(r.cuniq, [*flags, p_giant_par], None)
            rp = r._run(r.cuniq, flags, raw_gp)
            r.check(
                rf.returncode == 0 and rp.returncode == 0 and rf.stdout == rp.stdout,
                f"parallel_giant_5m_{label} [file vs pipe]",
                f"len={len(rf.stdout)}/{len(rp.stdout)}",
            )
            if r.guniq is not None:
                rg = r._run(r.guniq, [*flags, p_giant_par], None)
                r.diff_checks += 1
                r.check(
                    rg.returncode == 0 and rf.stdout == rg.stdout,
                    f"parallel_giant_5m_{label} [vs guniq]",
                    f"len={len(rf.stdout)}/{len(rg.stdout)}",
                )


def run_unsorted_and_top_tests(r: Runner) -> None:
    """Test agentic -U/--unsorted (SwissTable) and --top N extensions."""
    r.assert_case("unsorted_plain", ["-U"], b"b\na\nb\nc\na\nd\nb\n", b"b\na\nc\nd\n", diff_gnu=False)
    r.assert_case(
        "unsorted_count",
        ["-U", "-c"],
        b"b\na\nb\nc\na\nd\nb\n",
        b"      3 b\n      2 a\n      1 c\n      1 d\n",
        diff_gnu=False,
    )
    r.assert_case("unsorted_dup", ["-U", "-d"], b"b\na\nb\nc\na\nd\n", b"b\na\n", diff_gnu=False)
    r.assert_case("unsorted_uniq", ["-U", "-u"], b"b\na\nb\nc\na\nd\n", b"c\nd\n", diff_gnu=False)
    r.assert_case(
        "unsorted_icase_f_w",
        ["-U", "-i", "-f", "1", "-w", "4", "-c"],
        b"1 fooA\n2 BAR1\n3 FOOz\n4 baz9\n5 bar2\n",
        b"      2 1 fooA\n      2 2 BAR1\n      1 4 baz9\n",
        diff_gnu=False,
    )
    r.assert_case(
        "unsorted_all_rep_sep",
        ["-U", "--all-repeated=separate", "-i"],
        b"Foo\nbar\nfoo\nBaz\nFOO\nbaz\n",
        b"Foo\nfoo\nFOO\n\nBaz\nbaz\n",
        diff_gnu=False,
    )
    r.assert_case(
        "top_3_tiebreak",
        ["--top", "3"],
        b"x\ny\nz\ny\nw\nz\ny\nx\n",
        b"      3 y\n      2 x\n      2 z\n",
        diff_gnu=False,
    )
    r.assert_case("top_0", ["--top=0"], b"a\na\nb\n", b"", diff_gnu=False)
    r.assert_case("top_dup_no_count", ["--top=2", "-d"], b"a\nb\nb\nc\nc\nc\nd\n", b"c\nb\n", diff_gnu=False)
    r.assert_case("top_uniq_no_count", ["--top=2", "-u"], b"a\nb\nb\nc\nd\n", b"a\nc\n", diff_gnu=False)

    # SwissTable stress test: 20,000 unique keys with known frequencies
    lines = [f"k_{i:05d}\n".encode() for i in range(20000)]
    lines.extend([b"k_12345\n"] * 9)  # total 10
    lines.extend([b"k_00042\n"] * 5)  # total 6
    lines.extend([b"k_19999\n"] * 5)  # total 6 (loses tiebreak to k_00042)
    r.assert_case(
        "swisstable_20k_top3",
        ["--top=3"],
        b"".join(lines),
        b"     10 k_12345\n      6 k_00042\n      6 k_19999\n",
        diff_gnu=False,
    )


def run_group_tests(r: Runner) -> None:
    """Test GNU uniq --group[=separate|prepend|append|both] with live guniq parity."""
    sample = b"a\na\nb\nc\nc\n"
    no_nl = b"a\nb"
    single = b"solo\n"

    # Empty input produces empty output in ALL 4 modes
    for flag in ("--group", "--group=separate", "--group=prepend", "--group=append", "--group=both"):
        r.assert_case(f"group_empty_{flag}", [flag], b"", b"")

    # Standard inputs
    r.assert_case("group_default", ["--group"], sample, b"a\na\n\nb\n\nc\nc\n")
    r.assert_case("group_separate", ["--group=separate"], sample, b"a\na\n\nb\n\nc\nc\n")
    r.assert_case("group_prepend", ["--group=prepend"], sample, b"\na\na\n\nb\n\nc\nc\n")
    r.assert_case("group_append", ["--group=append"], sample, b"a\na\n\nb\n\nc\nc\n\n")
    r.assert_case("group_both", ["--group=both"], sample, b"\na\na\n\nb\n\nc\nc\n\n")

    # Single group
    r.assert_case("group_single_sep", ["--group=separate"], single, b"solo\n")
    r.assert_case("group_single_pre", ["--group=prepend"], single, b"\nsolo\n")
    r.assert_case("group_single_app", ["--group=append"], single, b"solo\n\n")
    r.assert_case("group_single_both", ["--group=both"], single, b"\nsolo\n\n")

    # Missing trailing newline
    r.assert_case("group_nonl_sep", ["--group=separate"], no_nl, b"a\n\nb\n")
    r.assert_case("group_nonl_both", ["--group=both"], no_nl, b"\na\n\nb\n\n")

    # Combined with -z, -i, -f, -s, -w
    r.assert_case("group_zero_both", ["-z", "--group=both"], b"a\x00a\x00b\x00", b"\x00a\x00a\x00\x00b\x00\x00")
    r.assert_case("group_icase_f1", ["-i", "-f", "1", "--group=separate"],
                  b"1 foo\n2 FOO\n3 bar\n4 BAR\n", b"1 foo\n2 FOO\n\n3 bar\n4 BAR\n")
    r.assert_case("group_s1_w2", ["-s", "1", "-w", "2", "--group=prepend"],
                  b"xab1\nyab2\nzcd3\n", b"\nxab1\nyab2\n\nzcd3\n")

    # Reject combining --group with -c / -d / -D / -u and invalid --group values
    for bad_args in (
        ["--group", "-c"],
        ["--group", "-d"],
        ["--group", "-D"],
        ["--group", "-u"],
        ["--group=both", "-c"],
        ["--group=invalid"],
        ["--group="],
    ):
        res = r._run(r.cuniq, bad_args, sample)
        r.check(
            res.returncode != 0 and len(res.stderr) > 0,
            f"group_reject_{'_'.join(bad_args)}",
            f"rc={res.returncode} stderr={res.stderr!r}",
        )


def main() -> int:
    ap = argparse.ArgumentParser(description="GNU coreutils uniq parity test suite for cuniq")
    ap.add_argument("cuniq", help="Path to cuniq binary")
    ap.add_argument("-v", "--verbose", action="store_true")
    ns = ap.parse_args()

    guniq = find_gnu_uniq()
    if ns.verbose:
        print(f"cuniq: {ns.cuniq}")
        print(f"guniq: {guniq or '(not installed; standalone assertions only)'}")

    runner = Runner(ns.cuniq, guniq, ns.verbose)
    run_gnu_uniq_pl_cases(runner)
    run_long_lines_and_io_tests(runner)
    run_large_parallel_stitch_tests(runner)
    run_unsorted_and_top_tests(runner)
    run_group_tests(runner)

    print(
        f"cuniq_parity_tests: {runner.passed} passed, {runner.failed} failed"
        f" ({runner.diff_checks} live guniq differential checks)"
    )
    return 0 if runner.failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
