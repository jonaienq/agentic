#!/usr/bin/env python3
"""GNU coreutils wc conformance & live differential parity test suite for cwc.

Ports GNU coreutils tests/wc/ coverage (flags, bundling, UTF-8/CJK/Emoji,
combining marks, invalid UTF-8 bytes, C vs UTF-8 locale parity, -L tab stops &
control chars, multi-file column alignment, --total modes, --files0-from=F/-,
nonexistent/directory error handling, and large parallel pread files).

Runs standalone exact assertions AND live differential comparisons against
gwc (when installed on PATH).

Usage:
  python3 tests/test_parity.py /path/to/cwc [-v]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from typing import Optional


def find_gnu_wc() -> Optional[str]:
    for cand in ("gwc", "wc"):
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


def find_utf8_locale() -> str:
    """Pick an installed UTF-8 locale name portable across macOS and Linux/Alpine."""
    for loc in ("C.UTF-8", "en_US.UTF-8", "C.utf8"):
        try:
            env = os.environ.copy()
            env["LC_ALL"] = loc
            r = subprocess.run(
                [sys.executable, "-c", "import locale; locale.setlocale(locale.LC_CTYPE, '')"],
                env=env,
                capture_output=True,
                timeout=5,
            )
            if r.returncode == 0:
                return loc
        except OSError:
            pass
    return "en_US.UTF-8"


class Runner:
    def __init__(self, cwc_bin: str, gwc_bin: Optional[str], utf8_loc: str, verbose: bool) -> None:
        self.cwc = cwc_bin
        self.gwc = gwc_bin
        self.utf8_loc = utf8_loc
        self.verbose = verbose
        self.passed = 0
        self.failed = 0
        self.diff_checks = 0

    def _env(self, loc: str) -> dict[str, str]:
        e = os.environ.copy()
        e["LC_ALL"] = loc
        return e

    def _run(
        self,
        exe: str,
        args: list[str],
        stdin_data: Optional[bytes],
        loc: str,
    ) -> subprocess.CompletedProcess[bytes]:
        return subprocess.run(
            [exe, *args],
            input=stdin_data,
            capture_output=True,
            env=self._env(loc),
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

    def assert_stdin(
        self,
        name: str,
        args: list[str],
        data: bytes,
        expected: bytes,
        *,
        loc: Optional[str] = None,
        diff_gnu: bool = True,
    ) -> None:
        use_loc = loc or self.utf8_loc
        rc = self._run(self.cwc, args, data, use_loc)
        self.check(
            rc.returncode == 0 and rc.stdout == expected,
            f"{name} [{use_loc}]",
            f"rc={rc.returncode} got={rc.stdout!r} exp={expected!r} err={rc.stderr!r}",
        )
        if diff_gnu and self.gwc is not None:
            rg = self._run(self.gwc, args, data, use_loc)
            self.diff_checks += 1
            self.check(
                rg.returncode == 0 and rc.stdout == rg.stdout,
                f"{name} [{use_loc} vs gwc]",
                f"cwc={rc.stdout!r} gwc={rg.stdout!r} g_rc={rg.returncode}",
            )

    def assert_files(
        self,
        name: str,
        args: list[str],
        expected: Optional[bytes] = None,
        *,
        loc: Optional[str] = None,
        expected_rc: int = 0,
        stdin_data: Optional[bytes] = None,
        diff_gnu: bool = True,
    ) -> None:
        use_loc = loc or self.utf8_loc
        rc = self._run(self.cwc, args, stdin_data, use_loc)
        ok_rc = rc.returncode == expected_rc
        ok_out = True if expected is None else (rc.stdout == expected)
        self.check(
            ok_rc and ok_out,
            f"{name} [{use_loc}]",
            f"rc={rc.returncode} (exp {expected_rc}) got={rc.stdout!r} exp={expected!r} err={rc.stderr!r}",
        )
        if diff_gnu and self.gwc is not None:
            rg = self._run(self.gwc, args, stdin_data, use_loc)
            self.diff_checks += 1
            self.check(
                rc.returncode == rg.returncode and rc.stdout == rg.stdout,
                f"{name} [{use_loc} vs gwc]",
                f"rc={rc.returncode}/{rg.returncode} cwc={rc.stdout!r} gwc={rg.stdout!r}",
            )


def run_basic_and_flag_tests(r: Runner) -> None:
    # Empty, single line, no trailing newline
    r.assert_stdin("empty_default", [], b"", b"      0       0       0\n")
    r.assert_stdin("empty_l", ["-l"], b"", b"0\n")
    r.assert_stdin("empty_w", ["-w"], b"", b"0\n")
    r.assert_stdin("empty_c", ["-c"], b"", b"0\n")
    r.assert_stdin("empty_m", ["-m"], b"", b"0\n")
    r.assert_stdin("empty_L", ["-L"], b"", b"0\n")

    r.assert_stdin("no_nl_default", [], b"hello", b"      0       1       5\n")
    r.assert_stdin("no_nl_L", ["-L"], b"hello", b"5\n")
    r.assert_stdin("single_nl", [], b"\n", b"      1       0       1\n")

    # Bundled & long flags
    sample = b"one two\nthree four five\n"
    r.assert_stdin("default_lwc", [], sample, b"      2       5      24\n")
    r.assert_stdin("bundled_lwc", ["-lwc"], sample, b"      2       5      24\n")
    r.assert_stdin("bundled_lw", ["-lw"], sample, b"      2       5\n")
    r.assert_stdin("bundled_cm", ["-cm"], sample, b"     24      24\n")
    r.assert_stdin("bundled_lwcmL", ["-lwcmL"], sample, b"      2       5      24      24      15\n")
    r.assert_stdin(
        "long_flags",
        ["--lines", "--words", "--chars", "--bytes", "--max-line-length"],
        sample,
        b"      2       5      24      24      15\n",
    )

    # All 6 POSIX whitespace characters (\t, \n, \v, \f, \r, ' ')
    ws_data = b" \t\n\v\f\r alpha \t beta\vgamma\fdelta\repsilon "
    r.assert_stdin("all_ws_lw", ["-lw"], ws_data, b"      1       5\n")
    r.assert_stdin("ws_only", [], b"   \t\t\n\n\v\f\r   ", b"      2       0      13\n")


def run_unicode_and_locale_tests(r: Runner) -> None:
    # UTF-8 multibyte, CJK, Emoji, combining marks, invalid UTF-8 bytes
    cafe = "café\n".encode("utf-8")
    cjk = "日本語\n".encode("utf-8")
    emoji = "hi 🚀\n".encode("utf-8")
    comb = "e\u0301\n".encode("utf-8")
    invalid = b"a\xff\xfe\x80b\n"
    trunc = b"a\xc3\n"
    overlong = b"a\xc0\xaf\n"
    orphan = b"a\x80\x80b\n"

    # UTF-8 locale checks
    r.assert_stdin("utf8_cafe", ["-l", "-w", "-m", "-c", "-L"], cafe, b"      1       1       5       6       4\n")
    r.assert_stdin("utf8_cjk", ["-l", "-w", "-m", "-c", "-L"], cjk, b"      1       1       4      10       6\n")
    r.assert_stdin("utf8_emoji", ["-l", "-w", "-m", "-c", "-L"], emoji, b"      1       2       5       8       5\n")
    r.assert_stdin("utf8_combining", ["-m", "-L"], comb, b"      3       1\n")
    r.assert_stdin("utf8_invalid_bytes", ["-m", "-c", "-L"], invalid, b"      3       6       2\n")
    r.assert_stdin("utf8_truncated", ["-m"], trunc, b"2\n")
    r.assert_stdin("utf8_overlong", ["-m"], overlong, b"2\n")
    r.assert_stdin("utf8_orphan_cont", ["-m"], orphan, b"3\n")

    # LC_ALL=C / POSIX locale checks: -m counts bytes, non-ASCII has display width 0 for -L
    r.assert_stdin("cloc_cafe", ["-l", "-w", "-m", "-c", "-L"], cafe, b"      1       1       6       6       3\n", loc="C")
    r.assert_stdin("cloc_cjk", ["-m", "-c", "-L"], cjk, b"     10      10       0\n", loc="C")
    r.assert_stdin("cloc_emoji", ["-m", "-L"], emoji, b"      8       3\n", loc="C")
    r.assert_stdin("cloc_invalid", ["-m"], invalid, b"6\n", loc="C")

    # Regular file O(1) fstat fast path for -m under LC_ALL=C
    with tempfile.NamedTemporaryFile(delete=False) as tf:
        tf.write(cjk * 100)
        fpath = tf.name
    try:
        r.assert_files("cloc_file_m_fstat", ["-m", fpath], f"{len(cjk) * 100} {fpath}\n".encode(), loc="C")
        r.assert_files("utf8_file_m", ["-m", fpath], f"{4 * 100} {fpath}\n".encode(), loc=r.utf8_loc)
    finally:
        os.unlink(fpath)


def run_max_line_length_tests(r: Runner) -> None:
    # Tabs at every column residue 0..8
    r.assert_stdin("tab_col0", ["-L"], b"\tX\n", b"9\n")
    r.assert_stdin("tab_col1", ["-L"], b"a\tX\n", b"9\n")
    r.assert_stdin("tab_col7", ["-L"], b"abcdefg\tX\n", b"9\n")
    r.assert_stdin("tab_col8", ["-L"], b"abcdefgh\tX\n", b"17\n")
    r.assert_stdin("tab_multi", ["-L"], b"a\tb\tc\n", b"17\n")

    # Control characters: \r and \f reset line length, \v / \b / \0 have width 0
    r.assert_stdin("ctrl_cr", ["-L"], b"abc\rdefg\n", b"4\n")
    r.assert_stdin("ctrl_ff", ["-L"], b"abc\fdefg\n", b"4\n")
    r.assert_stdin("ctrl_vt", ["-L"], b"abc\vdefg\n", b"7\n")
    r.assert_stdin("ctrl_nul_bs", ["-L"], b"a\x00b\bc\n", b"3\n")


def run_multifile_total_and_files0_tests(r: Runner) -> None:
    with tempfile.TemporaryDirectory() as d:
        f1 = os.path.join(d, "f1.txt")
        f2 = os.path.join(d, "f2.txt")
        f3 = os.path.join(d, "empty.txt")
        sub = os.path.join(d, "subdir")
        missing = os.path.join(d, "does_not_exist.txt")
        os.mkdir(sub)
        with open(f1, "wb") as f:
            f.write(b"one two\nthree\n")  # 2 3 14, L=7
        with open(f2, "wb") as f:
            f.write(b"alpha\tbeta\n")  # 1 2 11, L=12
        with open(f3, "wb") as f:
            f.write(b"")

        # Single file alignment (1 flag vs multi-flag)
        r.assert_files("single_file_default", [f1], f" 2  3 14 {f1}\n".encode())
        r.assert_files("single_file_l", ["-l", f1], f"2 {f1}\n".encode())
        r.assert_files("single_file_lw", ["-lw", f1], f" 2  3 {f1}\n".encode())
        r.assert_files("single_file_c", ["-c", f1], f"14 {f1}\n".encode())

        # Multi-file totals & alignment
        r.assert_files("multi_default", [f1, f2])
        r.assert_files("multi_l", ["-l", f1, f2])
        r.assert_files("multi_three_with_empty", ["-lwcL", f1, f2, f3])

        # --total=auto|always|only|never
        r.assert_files("total_auto_single", ["--total=auto", f1])
        r.assert_files("total_always_single", ["--total=always", f1])
        r.assert_files("total_always_single_l", ["--total=always", "-l", f1])
        r.assert_files("total_only_multi", ["--total=only", f1, f2], b"3 5 25\n")
        r.assert_files("total_never_multi", ["--total=never", f1, f2])

        # Explicit '-' stdin operand
        r.assert_files("dash_stdin_default", ["-"], stdin_data=b"a b\nc\n")
        r.assert_files("dash_stdin_l", ["-l", "-"], stdin_data=b"a b\nc\n")

        # --files0-from=F
        f0 = os.path.join(d, "list0.bin")
        with open(f0, "wb") as f:
            f.write(f2.encode() + b"\x00" + f1.encode() + b"\x00")
        r.assert_files("files0_from_file", [f"--files0-from={f0}"])
        r.assert_files("files0_from_file_lL", ["-l", "-L", f"--files0-from={f0}"])

        # --files0-from=- (from stdin)
        r.assert_files(
            "files0_from_stdin",
            ["--files0-from=-"],
            stdin_data=f1.encode() + b"\x00" + f2.encode() + b"\x00",
        )

        # Empty --files0-from
        f0_empty = os.path.join(d, "empty0.bin")
        with open(f0_empty, "wb") as f:
            pass
        r.assert_files("files0_empty", [f"--files0-from={f0_empty}"], b"")
        r.assert_files("files0_empty_always", ["--total=always", f"--files0-from={f0_empty}"], b"0 0 0 total\n")

        # Directory & nonexistent file error handling (exact exit code + stdout parity!)
        r.assert_files("dir_default", [sub], expected_rc=1)
        r.assert_files("dir_l", ["-l", sub], expected_rc=1)
        r.assert_files("dir_and_file", [sub, f1], expected_rc=1)
        r.assert_files("missing_only", [missing], expected_rc=1)
        r.assert_files("missing_and_valid", [missing, f1], expected_rc=1)

        # Extra operand with --files0-from -> error
        r_bad = r._run(r.cwc, [f"--files0-from={f0}", f1], None, r.utf8_loc)
        r.check(r_bad.returncode != 0 and len(r_bad.stderr) > 0, "files0_extra_operand_err", f"rc={r_bad.returncode}")

        # Invalid option -> error
        r_inv = r._run(r.cwc, ["--no-such-flag"], None, r.utf8_loc)
        r.check(r_inv.returncode != 0 and len(r_inv.stderr) > 0, "invalid_option_err", f"rc={r_inv.returncode}")


def run_large_parallel_pread_tests(r: Runner) -> None:
    """Exercise >= 2 MiB parallel pread() chunking with UTF-8, tabs, and thread counts."""
    unit = (
        "The quick brown fox\tjumps over the lazy dog café 日本語 🚀\n"
        "short line\n"
        "another\tlonger\tline\twith\tmultiple\ttab\tstops\tand\twords\n"
    ).encode("utf-8")
    reps = (5 * 1024 * 1024) // len(unit) + 20
    with tempfile.NamedTemporaryFile(delete=False) as tf:
        tf.write(unit * reps)
        fpath = tf.name

    try:
        for loc in (r.utf8_loc, "C"):
            for flags in ([], ["-l"], ["-w"], ["-m"], ["-c"], ["-L"], ["-l", "-w", "-m", "-c", "-L"]):
                label = "".join(flags) if flags else "default"
                # Verify -j 1 matches -j 12 (auto) and gwc
                r1 = r._run(r.cwc, ["-j", "1", *flags, fpath], None, loc)
                r12 = r._run(r.cwc, ["-j", "12", *flags, fpath], None, loc)
                r.check(
                    r1.returncode == 0 and r12.returncode == 0 and r1.stdout == r12.stdout,
                    f"parallel_5m_{label}_j1_vs_j12 [{loc}]",
                    f"j1={r1.stdout!r} j12={r12.stdout!r}",
                )
                if r.gwc is not None:
                    rg = r._run(r.gwc, [*flags, fpath], None, loc)
                    r.diff_checks += 1
                    r.check(
                        rg.returncode == 0 and r12.stdout == rg.stdout,
                        f"parallel_5m_{label} [{loc} vs gwc]",
                        f"cwc={r12.stdout!r} gwc={rg.stdout!r}",
                    )
    finally:
        os.unlink(fpath)


def run_json_output_tests(r: Runner) -> None:
    """Validate --output-format=json and --json alias via Python json.loads."""
    with tempfile.TemporaryDirectory() as d:
        f1 = os.path.join(d, "f1.txt")
        f2 = os.path.join(d, "f2.txt")
        weird = os.path.join(d, 'quote"slash\\tab\t_café.txt')
        with open(f1, "wb") as f:
            f.write(b"one two\nthree\n")  # 2 lines, 3 words, 14 bytes, L=7
        with open(f2, "wb") as f:
            f.write("café\t日本\n".encode("utf-8"))  # 1 line, 2 words, 8 chars, 13 bytes, L=12
        with open(weird, "wb") as f:
            f.write(b"a b\n")

        # 1. Stdin default metrics via --output-format=json
        res = r._run(r.cwc, ["--output-format=json"], b"alpha beta\ngamma\n", r.utf8_loc)
        obj = json.loads(res.stdout.decode("utf-8"))
        r.check(
            res.returncode == 0
            and obj == {"files": [{"path": None, "lines": 2, "words": 3, "bytes": 17}]},
            "json_stdin_default",
            f"rc={res.returncode} obj={obj!r}",
        )

        # 2. Single file --json alias (--total=auto -> no total)
        res = r._run(r.cwc, ["--json", f1], None, r.utf8_loc)
        obj = json.loads(res.stdout.decode("utf-8"))
        r.check(
            res.returncode == 0
            and obj == {"files": [{"path": f1, "lines": 2, "words": 3, "bytes": 14}]},
            "json_single_file_auto",
            f"obj={obj!r}",
        )

        # 3. Multi-file with all metrics -lwcmL (--total=auto -> includes total)
        res = r._run(r.cwc, ["--output-format", "json", "-lwcmL", f1, f2], None, r.utf8_loc)
        obj = json.loads(res.stdout.decode("utf-8"))
        r.check(
            res.returncode == 0
            and obj
            == {
                "files": [
                    {"path": f1, "lines": 2, "words": 3, "chars": 14, "bytes": 14, "max_line_length": 7},
                    {"path": f2, "lines": 1, "words": 2, "chars": 8, "bytes": 13, "max_line_length": 12},
                ],
                "total": {"lines": 3, "words": 5, "chars": 22, "bytes": 27, "max_line_length": 12},
            },
            "json_multi_all_metrics",
            f"obj={obj!r}",
        )

        # 4. --total=always (single file), --total=only, --total=never
        res = r._run(r.cwc, ["--json", "--total=always", "-l", f1], None, r.utf8_loc)
        obj = json.loads(res.stdout.decode("utf-8"))
        r.check(
            res.returncode == 0 and obj == {"files": [{"path": f1, "lines": 2}], "total": {"lines": 2}},
            "json_total_always_single",
            f"obj={obj!r}",
        )

        res = r._run(r.cwc, ["--json", "--total=only", "-l", "-L", f1, f2], None, r.utf8_loc)
        obj = json.loads(res.stdout.decode("utf-8"))
        r.check(
            res.returncode == 0 and obj == {"total": {"lines": 3, "max_line_length": 12}},
            "json_total_only",
            f"obj={obj!r}",
        )

        res = r._run(r.cwc, ["--json", "--total=never", "-w", f1, f2], None, r.utf8_loc)
        obj = json.loads(res.stdout.decode("utf-8"))
        r.check(
            res.returncode == 0
            and obj == {"files": [{"path": f1, "words": 3}, {"path": f2, "words": 2}]},
            "json_total_never",
            f"obj={obj!r}",
        )

        # 5. Filename JSON escaping (quotes, backslashes, tab, UTF-8)
        res = r._run(r.cwc, ["--json", "-l", weird], None, r.utf8_loc)
        obj = json.loads(res.stdout.decode("utf-8"))
        r.check(
            res.returncode == 0 and obj == {"files": [{"path": weird, "lines": 1}]},
            "json_weird_filename_escaping",
            f"raw={res.stdout!r} obj={obj!r}",
        )

        # 6. Empty --files0-from with --json
        f0_empty = os.path.join(d, "empty0.bin")
        open(f0_empty, "wb").close()
        res = r._run(r.cwc, ["--json", f"--files0-from={f0_empty}"], None, r.utf8_loc)
        obj = json.loads(res.stdout.decode("utf-8"))
        r.check(res.returncode == 0 and obj == {"files": []}, "json_files0_empty", f"obj={obj!r}")

        # 7. --output-format=text and invalid --output-format rejection
        res_txt = r._run(r.cwc, ["--output-format=text", "-l"], b"a\nb\n", r.utf8_loc)
        r.check(res_txt.returncode == 0 and res_txt.stdout == b"2\n", "output_format_text", f"out={res_txt.stdout!r}")
        res_bad = r._run(r.cwc, ["--output-format=xml", f1], None, r.utf8_loc)
        r.check(res_bad.returncode == 2 and len(res_bad.stderr) > 0, "output_format_invalid", f"rc={res_bad.returncode}")


def main() -> int:
    ap = argparse.ArgumentParser(description="GNU coreutils wc parity test suite for cwc")
    ap.add_argument("cwc", help="Path to cwc binary")
    ap.add_argument("-v", "--verbose", action="store_true")
    ns = ap.parse_args()

    gwc = find_gnu_wc()
    utf8_loc = find_utf8_locale()
    if ns.verbose:
        print(f"cwc: {ns.cwc}")
        print(f"gwc: {gwc or '(not installed; standalone assertions only)'}")
        print(f"utf8_locale: {utf8_loc}")

    runner = Runner(ns.cwc, gwc, utf8_loc, ns.verbose)
    run_basic_and_flag_tests(runner)
    run_unicode_and_locale_tests(runner)
    run_max_line_length_tests(runner)
    run_multifile_total_and_files0_tests(runner)
    run_large_parallel_pread_tests(runner)
    run_json_output_tests(runner)

    print(
        f"cwc_parity_tests: {runner.passed} passed, {runner.failed} failed"
        f" ({runner.diff_checks} live gwc differential checks)"
    )
    return 0 if runner.failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
