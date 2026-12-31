#!/usr/bin/env python3
"""Self-contained CLI integration & ripgrep-parity test suite for crg.

Covers core patterns & engines, output formatting, counts & search modes,
context & multiline, binary detection, JSON Lines schema, ignore/glob/type
rules, traversal/sorting/IO, and live differential parity against rg & bgrep.

Uses only the Python 3 standard library. Portable across macOS and Linux.

Usage:
  python3 tests/test_integration.py [build/release/crg] [--crg PATH] [--filter SUBSTR] [-v]
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import difflib
import gzip
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Optional


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)

SHERLOCK = (
    "For the Doctor Watsons of this world, as opposed to the Sherlock\n"
    "Holmeses, success in the province of detective work must always\n"
    "be, to a very large extent, the result of luck. Sherlock Holmes\n"
    "can extract a clew from a wisp of straw or a flake of cigar ash;\n"
    "but Doctor Watson has to have it taken out for him and dusted,\n"
    "and exhibited clearly, with a label attached.\n"
)

SHERLOCK_CRLF = SHERLOCK.replace("\n", "\r\n")


def _make_late_nul_haystack() -> bytes:
    """Build a >70 KiB haystack with a NUL byte past the 64 KiB read buffer."""
    lines = [
        b"The Project Gutenberg EBook of A Study In Scarlet, by Arthur Conan Doyle\n",
    ]
    # ~72 KiB of filler so the NUL byte sits cleanly past 65,536 bytes
    filler = b"Just another ordinary line of text in a long Victorian novel.\n"
    for _ in range(1200):
        lines.append(filler)
    lines.append(b'"And yet you say he is not a medical student?"\n')
    lines.append(b"abcdef\x00ghijkl\n")
    lines.append(b'"No. Heaven knows what the objects of his studies are."\n')
    return b"".join(lines)


LATE_NUL_HAY = _make_late_nul_haystack()


@dataclass
class RunResult:
    rc: int
    stdout: bytes
    stderr: bytes

    def text(self) -> str:
        return self.stdout.decode("utf-8", errors="surrogateescape")

    def err_text(self) -> str:
        return self.stderr.decode("utf-8", errors="replace")

    def lines(self) -> list[str]:
        return sorted(
            ln.decode("utf-8", errors="surrogateescape")
            for ln in self.stdout.split(b"\n")
            if ln != b""
        )

    def raw_lines(self) -> list[str]:
        return [
            ln.decode("utf-8", errors="surrogateescape")
            for ln in self.stdout.split(b"\n")
            if ln != b""
        ]

    def nul_records(self) -> list[str]:
        return [
            rec.decode("utf-8", errors="surrogateescape")
            for rec in self.stdout.split(b"\x00")
            if rec != b""
        ]


@dataclass
class TestOutcome:
    category: str
    name: str
    passed: bool
    detail: str = ""
    diff_lines: list[str] = field(default_factory=list)


class TestFailure(Exception):
    def __init__(self, msg: str, diff_lines: Optional[list[str]] = None) -> None:
        super().__init__(msg)
        self.diff_lines = diff_lines or []


def _find_tool(name: str, preferred: str) -> Optional[str]:
    if os.path.isfile(preferred) and os.access(preferred, os.X_OK):
        return preferred
    found = shutil.which(name)
    if found and os.access(found, os.X_OK):
        return found
    return None


class Harness:
    def __init__(
        self,
        crg: str,
        *,
        filter_substr: Optional[str] = None,
        verbose: bool = False,
        fail_fast: bool = False,
        list_only: bool = False,
    ) -> None:
        self.crg = crg
        self.rg = _find_tool("rg", "/opt/homebrew/bin/rg")
        self.bgrep = _find_tool("bgrep", "/opt/homebrew/bin/bgrep")
        self.filter_substr = filter_substr
        self.verbose = verbose
        self.fail_fast = fail_fast
        self.list_only = list_only
        self.outcomes: list[TestOutcome] = []
        self._stop = False
        self._lock = threading.Lock()

        # Isolated empty HOME & XDG_CONFIG_HOME so host dotfiles/configs never affect tests
        self._iso_root = os.path.realpath(tempfile.mkdtemp(prefix="crg_int_iso_"))
        self.empty_home = os.path.join(self._iso_root, "home")
        self.empty_xdg = os.path.join(self._iso_root, "xdg")
        os.makedirs(self.empty_home, exist_ok=True)
        os.makedirs(self.empty_xdg, exist_ok=True)

    def cleanup(self) -> None:
        shutil.rmtree(self._iso_root, ignore_errors=True)

    def make_env(self, overrides: Optional[dict[str, Optional[str]]] = None) -> dict[str, str]:
        env: dict[str, str] = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin:/usr/sbin:/sbin"),
            "HOME": self.empty_home,
            "XDG_CONFIG_HOME": self.empty_xdg,
            "LC_ALL": "C.UTF-8",
            "LANG": "C.UTF-8",
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": "/dev/null",
        }
        # Deliberately omit RIPGREP_CONFIG_PATH, NO_COLOR, FORCE_COLOR, BGREP_CACHE
        if overrides:
            for k, v in overrides.items():
                if v is None:
                    env.pop(k, None)
                else:
                    env[k] = v
        return env

    def run(
        self,
        args: list[str],
        *,
        cwd: Optional[str] = None,
        env: Optional[dict[str, Optional[str]]] = None,
        stdin_data: Optional[bytes | str] = None,
        bin_path: Optional[str] = None,
        timeout: float = 30.0,
    ) -> RunResult:
        exe = bin_path or self.crg
        input_bytes: Optional[bytes] = None
        if stdin_data is not None:
            input_bytes = stdin_data.encode("utf-8") if isinstance(stdin_data, str) else stdin_data
        proc = subprocess.run(
            [exe, *args],
            cwd=cwd,
            env=self.make_env(env),
            input=input_bytes,
            stdin=subprocess.DEVNULL if input_bytes is None else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
        )
        return RunResult(proc.returncode, proc.stdout, proc.stderr)

    def test(self, category: str, name: str, fn: Callable[[], None]) -> None:
        if self._stop:
            return
        full = f"{category}: {name}"
        if self.filter_substr and self.filter_substr.lower() not in full.lower():
            return
        if self.list_only:
            with self._lock:
                self.outcomes.append(TestOutcome(category, name, passed=True))
                print(full)
            return

        t0 = time.monotonic()
        try:
            fn()
        except TestFailure as exc:
            with self._lock:
                self.outcomes.append(
                    TestOutcome(category, name, passed=False, detail=str(exc), diff_lines=exc.diff_lines)
                )
                print(f"FAIL  {full}")
                for ln in str(exc).splitlines():
                    print(f"      {ln}")
                for ln in exc.diff_lines[:35]:
                    print(f"      {ln}")
                if len(exc.diff_lines) > 35:
                    print(f"      ... ({len(exc.diff_lines) - 35} more diff lines)")
                if self.fail_fast:
                    self._stop = True
        except Exception as exc:
            with self._lock:
                self.outcomes.append(
                    TestOutcome(category, name, passed=False, detail=f"unexpected {type(exc).__name__}: {exc}")
                )
                print(f"FAIL  {full}")
                print(f"      unexpected {type(exc).__name__}: {exc}")
                if self.fail_fast:
                    self._stop = True
        else:
            dt_ms = (time.monotonic() - t0) * 1000.0
            detail = f"{dt_ms:.1f}ms" if self.verbose else ""
            with self._lock:
                self.outcomes.append(TestOutcome(category, name, passed=True, detail=detail))
                if self.verbose:
                    print(f"PASS  {full} ({detail})")


# ---------------------------------------------------------------------------
# Assertions & filesystem helpers
# ---------------------------------------------------------------------------

def assert_eq(actual: object, expected: object, ctx: str = "") -> None:
    if actual != expected:
        prefix = f"{ctx}: " if ctx else ""
        diff: list[str] = []
        if isinstance(actual, list) and isinstance(expected, list):
            diff = list(
                difflib.unified_diff(
                    [str(x) for x in expected],
                    [str(x) for x in actual],
                    fromfile="expected",
                    tofile="actual",
                    lineterm="",
                )
            )
        raise TestFailure(f"{prefix}expected {expected!r}, got {actual!r}", diff)


def assert_true(cond: bool, msg: str = "assertion failed") -> None:
    if not cond:
        raise TestFailure(msg)


def assert_rc(res: RunResult, expected_rc: int, ctx: str = "") -> None:
    if res.rc != expected_rc:
        stderr_txt = res.err_text().strip()
        stdout_txt = res.text()[:200].strip()
        prefix = f"{ctx}: " if ctx else ""
        raise TestFailure(
            f"{prefix}expected rc={expected_rc}, got rc={res.rc} "
            f"(stdout={stdout_txt!r}, stderr={stderr_txt!r})"
        )


def assert_lines(res: RunResult, expected: list[str], ctx: str = "", rc: int = 0) -> None:
    assert_rc(res, rc, ctx)
    actual = res.lines()
    exp_sorted = sorted(expected)
    if actual != exp_sorted:
        diff = list(
            difflib.unified_diff(exp_sorted, actual, fromfile="expected", tofile="actual", lineterm="")
        )
        prefix = f"{ctx}: " if ctx else ""
        raise TestFailure(
            f"{prefix}output lines mismatch (expected {len(exp_sorted)}, got {len(actual)})",
            diff,
        )


def assert_raw_lines(res: RunResult, expected: list[str], ctx: str = "", rc: int = 0) -> None:
    assert_rc(res, rc, ctx)
    actual = res.raw_lines()
    if actual != expected:
        diff = list(
            difflib.unified_diff(expected, actual, fromfile="expected", tofile="actual", lineterm="")
        )
        prefix = f"{ctx}: " if ctx else ""
        raise TestFailure(
            f"{prefix}ordered output mismatch (expected {len(expected)}, got {len(actual)})",
            diff,
        )


def assert_stdout(res: RunResult, expected: str | bytes, ctx: str = "", rc: int = 0) -> None:
    assert_rc(res, rc, ctx)
    exp_b = expected.encode("utf-8") if isinstance(expected, str) else expected
    if res.stdout != exp_b:
        prefix = f"{ctx}: " if ctx else ""
        raise TestFailure(f"{prefix}stdout mismatch:\n  expected: {exp_b!r}\n  actual:   {res.stdout!r}")


def assert_error(res: RunResult, expected_rc: int, ctx: str = "", require_stderr: bool = True) -> None:
    assert_rc(res, expected_rc, ctx)
    if res.stdout:
        raise TestFailure(f"{ctx}: expected empty stdout, got {res.stdout[:200]!r}")
    if require_stderr and not res.stderr:
        raise TestFailure(f"{ctx}: expected non-empty stderr, got empty")


def mk_temp_dir(prefix: str) -> str:
    return os.path.realpath(tempfile.mkdtemp(prefix=prefix))


def write_file(root: str, rel: str, content: bytes | str = b"") -> str:
    path = os.path.join(root, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    data = content.encode("utf-8") if isinstance(content, str) else content
    with open(path, "wb") as f:
        f.write(data)
    return path


def mkdir_p(root: str, rel: str) -> str:
    path = os.path.join(root, rel)
    os.makedirs(path, exist_ok=True)
    return path


def run_git(repo: str, *args: str) -> bytes:
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin:/usr/sbin:/sbin"),
        "HOME": repo,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_AUTHOR_NAME": "crg-test",
        "GIT_AUTHOR_EMAIL": "crg-test@example.com",
        "GIT_COMMITTER_NAME": "crg-test",
        "GIT_COMMITTER_EMAIL": "crg-test@example.com",
    }
    proc = subprocess.run(
        ["git", "-C", repo, *args],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    return proc.stdout


# ---------------------------------------------------------------------------
# Suite 1: Core Patterns & Engines (15 tests)
# ---------------------------------------------------------------------------

def suite_core_patterns(h: Harness) -> None:
    cat = "core_patterns"
    root = mk_temp_dir("crg_pat_")
    try:
        write_file(
            root,
            "code.c",
            "#include <stdio.h>\n"
            "// TODO: optimize hot loop\n"
            "int main(void) {\n"
            "    int foo = 42;\n"
            "    int foobar = 99;\n"
            '    printf("Hello World %d\\n", foo);\n'
            "    return 0;\n"
            "}\n",
        )
        write_file(
            root,
            "util.rs",
            "pub fn parse_args(input: &str) -> bool {\n"
            "    // TODO: handle unicode\n"
            "    let alpha = 1;\n"
            "    let beta = 2;\n"
            "    let gamma = alpha + beta;\n"
            "    gamma > 0\n"
            "}\n",
        )
        write_file(root, "app.py", "def greet(name):\n    return f'hello {name}'\n")
        write_file(
            root,
            "mixed.txt",
            "Line one\n"
            "Line two\n"
            "Line three\n"
            "192.168.1.1\n"
            "path/to/file\n"
            "date 2026-12-23 end\n"
            "abc\n"
            "foo bar bar baz\n"
            "αβγ δ café\n"
            "literal [0-9]+ here\n",
        )
        write_file(root, "pat_list.txt", "alpha\ngamma\n")
        write_file(root, "pat_empty.txt", "")
        write_file(root, "pat_newline.txt", "\n")
        write_file(root, "pat_dup.txt", "1.208.0.0/12\n" * 40)
        write_file(root, "cidr.txt", "1.208.0.0/12\n")
        write_file(root, "lines3.txt", "one\ntwo\nthree\n")
        write_file(root, "foo_simple.txt", "foo\n")

        def t_literal_and_case() -> None:
            assert_lines(h.run(["-l", "hello"], cwd=root), ["app.py"], "default case-sensitive")
            assert_lines(h.run(["-i", "-l", "hello"], cwd=root), ["app.py", "code.c"], "-i")
            assert_lines(h.run(["-i", "-s", "-l", "hello"], cwd=root), ["app.py"], "-i -s last wins")
            assert_lines(h.run(["-s", "-i", "-l", "hello"], cwd=root), ["app.py", "code.c"], "-s -i last wins")

        h.test(cat, "literal_and_case_sensitivity", t_literal_and_case)

        def t_smart_case_and_escapes() -> None:
            assert_lines(h.run(["-S", "-l", "hello"], cwd=root), ["app.py", "code.c"], "-S lower")
            assert_lines(h.run(["-S", "-l", "Hello"], cwd=root), ["code.c"], "-S upper")
            # Regex class escapes (\D, \S, \W) must NOT trigger case-sensitive mode under -S
            assert_raw_lines(h.run(["-S", r"hello\Wworld", "code.c"], cwd=root), ['    printf("Hello World %d\\n", foo);'], r"-S \W")
            assert_raw_lines(h.run(["-S", r"hello\Dworld", "code.c"], cwd=root), ['    printf("Hello World %d\\n", foo);'], r"-S \D")
            assert_raw_lines(h.run(["-S", r"hello\s\Sworld", "code.c"], cwd=root), [], r"-S \S no match", rc=1)
            assert_raw_lines(h.run(["-S", r"hell\S\sworld", "code.c"], cwd=root), ['    printf("Hello World %d\\n", foo);'], r"-S \S match")

        h.test(cat, "smart_case_and_regex_escapes", t_smart_case_and_escapes)

        def t_fixed_strings() -> None:
            assert_raw_lines(h.run(["-F", "-n", "input: &str", "util.rs"], cwd=root), ["1:pub fn parse_args(input: &str) -> bool {"])
            assert_raw_lines(h.run(["--fixed-strings", "[0-9]+", "mixed.txt"], cwd=root), ["literal [0-9]+ here"])

        h.test(cat, "fixed_strings_F", t_fixed_strings)

        h.test(
            cat,
            "word_regexp_w",
            lambda: assert_raw_lines(
                h.run(["-n", "-w", "foo", "code.c"], cwd=root),
                ["4:    int foo = 42;", '6:    printf("Hello World %d\\n", foo);'],
            ),
        )

        h.test(
            cat,
            "line_regexp_x",
            lambda: (
                assert_raw_lines(h.run(["-n", "-x", "Line three", "mixed.txt"], cwd=root), ["3:Line three"]),
                assert_rc(h.run(["-x", "Line", "mixed.txt"], cwd=root), 1, "partial line fails -x"),
            ),
        )

        h.test(
            cat,
            "multi_literal_teddy",
            lambda: assert_raw_lines(
                h.run(["-n", "alpha|beta|gamma", "util.rs"], cwd=root),
                ["3:    let alpha = 1;", "4:    let beta = 2;", "5:    let gamma = alpha + beta;", "6:    gamma > 0"],
            ),
        )

        def t_repeatable_e() -> None:
            assert_raw_lines(
                h.run(["-n", "-e", "alpha", "-e", "beta", "util.rs"], cwd=root),
                ["3:    let alpha = 1;", "4:    let beta = 2;", "5:    let gamma = alpha + beta;"],
            )
            assert_raw_lines(h.run(["-e", "", "lines3.txt"], cwd=root), ["one", "two", "three"], "empty -e")
            assert_raw_lines(h.run(["-o", "-e", "Line", "-e", "three", "mixed.txt"], cwd=root), ["Line", "Line", "Line", "three"])

        h.test(cat, "repeatable_e_patterns", t_repeatable_e)

        def t_grep_E_noop() -> None:
            assert_raw_lines(
                h.run(["-E", "foo|bar", "mixed.txt"], cwd=root),
                ["foo bar bar baz"],
                "standalone -E",
            )
            assert_raw_lines(
                h.run(["-En", "foo|bar", "mixed.txt"], cwd=root),
                ["8:foo bar bar baz"],
                "bundled -En",
            )
            assert_raw_lines(
                h.run(["-Ei", "FOO|BAR", "mixed.txt"], cwd=root),
                ["foo bar bar baz"],
                "bundled -Ei",
            )
            assert_raw_lines(
                h.run(["-inE", "LINE ONE|LINE TWO", "mixed.txt"], cwd=root),
                ["1:Line one", "2:Line two"],
                "bundled -inE",
            )

        h.test(cat, "grep_E_extended_regexp_noop", t_grep_E_noop)

        def t_pattern_file_basic() -> None:
            assert_raw_lines(
                h.run(["-n", "-f", "pat_list.txt", "util.rs"], cwd=root),
                ["3:    let alpha = 1;", "5:    let gamma = alpha + beta;", "6:    gamma > 0"],
            )
            # r1334_crazy_literals: many duplicate fixed literals from -f
            assert_raw_lines(h.run(["-F", "-f", "pat_dup.txt", "cidr.txt"], cwd=root), ["1.208.0.0/12"], "r1334_crazy_literals")

        h.test(cat, "pattern_file_f_basic", t_pattern_file_basic)

        def t_pattern_file_empty_and_invert() -> None:
            # r900: empty pattern file matches nothing (rc=1)
            assert_rc(h.run(["-f", "pat_empty.txt", "lines3.txt"], cwd=root), 1, "r900 empty -f")
            # newline-only pattern file matches empty string -> every line
            assert_raw_lines(h.run(["-f", "pat_newline.txt", "lines3.txt"], cwd=root), ["one", "two", "three"], "newline -f")
            # r1334: inverting zero patterns matches every line
            assert_raw_lines(h.run(["-v", "-f", "pat_empty.txt", "lines3.txt"], cwd=root), ["one", "two", "three"], "r1334 -v empty -f")

        h.test(cat, "pattern_file_empty_and_invert", t_pattern_file_empty_and_invert)

        def t_regex_prefilters() -> None:
            # Multi-byte literal prefilter
            assert_raw_lines(h.run(["-n", r"fn\s+[a-z_]+", "util.rs"], cwd=root), ["1:pub fn parse_args(input: &str) -> bool {"])
            # 1-byte rare char '/' prefilter
            assert_raw_lines(h.run(["-n", r"\w+/\w+/\w+", "mixed.txt"], cwd=root), ["5:path/to/file"])
            # 1-byte rare char '-' prefilter
            assert_raw_lines(h.run(["-n", r"\b[0-9]{4}-[0-9]{2}-[0-9]{2}\b", "mixed.txt"], cwd=root), ["6:date 2026-12-23 end"])

        h.test(cat, "regex_prefilter_multibyte_and_rare_byte", t_regex_prefilters)

        def t_pure_regex() -> None:
            assert_raw_lines(h.run(["-n", r"\b[0-9]{2}\b", "code.c"], cwd=root), ["4:    int foo = 42;", "5:    int foobar = 99;"])
            assert_raw_lines(h.run([r"(\d{1,3}\.){3}\d{1,3}", "mixed.txt"], cwd=root), ["192.168.1.1"], "r93 ip regex")
            assert_raw_lines(h.run(["a(.*c)", "mixed.txt"], cwd=root), ["abc"], "r1064 capture")

        h.test(cat, "pure_regex_and_captures", t_pure_regex)

        def t_pcre2_lookaround_backref() -> None:
            assert_raw_lines(h.run(["-P", "-o", r"foo(?=\s+bar)", "mixed.txt"], cwd=root), ["foo"], "lookahead")
            assert_raw_lines(h.run(["-P", "-o", r"(?<=bar\s)baz", "mixed.txt"], cwd=root), ["baz"], "lookbehind")
            assert_raw_lines(h.run(["-P", "-o", r"foo(?!bar)", "code.c"], cwd=root), ["foo", "foo"], "neg lookahead")
            assert_raw_lines(h.run(["-P", "-o", r"\b(\w+)\s+\1\b", "mixed.txt"], cwd=root), ["bar bar"], "backref")

        h.test(cat, "pcre2_lookaround_and_backref", t_pcre2_lookaround_backref)

        def t_unicode_vs_no_unicode() -> None:
            assert_raw_lines(h.run(["-i", "Δ", "mixed.txt"], cwd=root), ["αβγ δ café"], "default unicode fold")
            assert_raw_lines(h.run(["-i", "CAFÉ", "mixed.txt"], cwd=root), ["αβγ δ café"], "unicode CAFÉ")
            assert_rc(h.run(["-i", "--no-unicode", "Δ", "mixed.txt"], cwd=root), 1, "--no-unicode disables Greek fold")

        h.test(cat, "unicode_vs_no_unicode", t_unicode_vs_no_unicode)

        def t_invalid_regex_exit_2() -> None:
            assert_error(h.run(["[unclosed", "mixed.txt"], cwd=root), 2, "unclosed bracket")
            assert_error(h.run(["(unclosed", "mixed.txt"], cwd=root), 2, "unclosed paren")

        h.test(cat, "invalid_regex_exit_2", t_invalid_regex_exit_2)

        def t_nul_in_regex_r1838() -> None:
            # r1838: NUL literal in regex rejected with rc=2 unless -a/--text
            assert_error(h.run([r"foo\x00?", "foo_simple.txt"], cwd=root), 2, "r1838 NUL without -a")
            assert_raw_lines(h.run(["-a", r"foo\x00?", "foo_simple.txt"], cwd=root), ["foo"], "r1838 NUL with -a")

        h.test(cat, "nul_in_regex_r1838", t_nul_in_regex_r1838)
    finally:
        shutil.rmtree(root, ignore_errors=True)


# ---------------------------------------------------------------------------
# Suite 2: Output Formats (15 tests)
# ---------------------------------------------------------------------------

def suite_output_formats(h: Harness) -> None:
    cat = "output_formats"
    root = mk_temp_dir("crg_fmt_")
    try:
        write_file(
            root,
            "notes.md",
            "# Notes\n"
            "Line one\n"
            "Line two target_word here\n"
            "Line three\n"
            "Line four target_word and target_word\n",
        )
        write_file(
            root,
            "src/util.rs",
            "pub fn parse_args(input: &str) -> bool {\n"
            "    // TODO: handle unicode\n"
            "}\n",
        )
        write_file(root, "src/main.c", "// TODO: main\n")
        write_file(root, "sherlock", SHERLOCK)
        write_file(root, "single_a.txt", "a\n")

        def t_default_piped_flags() -> None:
            # Single explicit file when piped: no filename, no line number
            assert_raw_lines(h.run(["TODO", "src/main.c"], cwd=root), ["// TODO: main"], "single explicit")
            # Recursive search when piped: filename, no line number
            assert_lines(
                h.run(["TODO"], cwd=root),
                ["src/main.c:// TODO: main", "src/util.rs:    // TODO: handle unicode"],
                "recursive piped",
            )
            assert_raw_lines(h.run(["-n", "-N", "TODO", "src/main.c"], cwd=root), ["// TODO: main"], "-n -N")
            assert_raw_lines(h.run(["-N", "-n", "TODO", "src/main.c"], cwd=root), ["1:// TODO: main"], "-N -n")
            assert_raw_lines(h.run(["-H", "TODO", "src/main.c"], cwd=root), ["src/main.c:// TODO: main"], "-H")
            assert_lines(
                h.run(["-I", "TODO"], cwd=root),
                ["// TODO: main", "    // TODO: handle unicode"],
                "-I recursive",
            )

        h.test(cat, "default_piped_vs_line_number_and_filename", t_default_piped_flags)

        def t_heading_and_no_heading() -> None:
            res = h.run(["--heading", "--sort", "path", "-n", "TODO"], cwd=root)
            assert_stdout(
                res,
                "src/main.c\n1:// TODO: main\n\nsrc/util.rs\n2:    // TODO: handle unicode\n",
                "--heading",
            )
            res_nh = h.run(["--heading", "--no-heading", "--sort", "path", "-n", "TODO"], cwd=root)
            assert_raw_lines(
                res_nh,
                ["src/main.c:1:// TODO: main", "src/util.rs:2:    // TODO: handle unicode"],
                "--no-heading",
            )

        h.test(cat, "heading_and_no_heading", t_heading_and_no_heading)

        def t_pretty() -> None:
            res = h.run(["-p", "TODO", "src/main.c"], cwd=root)
            assert_rc(res, 0, "-p")
            out = res.text()
            assert_true("\x1b[" in out, f"expected ANSI escapes in -p output: {out!r}")
            assert_true("1" in out and "TODO" in out, f"missing line/match in -p output: {out!r}")

        h.test(cat, "pretty_flag", t_pretty)

        def t_column_and_byte_offset() -> None:
            assert_raw_lines(
                h.run(["--column", "-n", "target_word", "notes.md"], cwd=root),
                ["3:10:Line two target_word here", "5:11:Line four target_word and target_word"],
                "--column -n",
            )
            assert_raw_lines(
                h.run(["-b", "Line one", "notes.md"], cwd=root),
                ["8:Line one"],
                "-b",
            )
            assert_raw_lines(
                h.run(["-n", "--column", "-b", "target_word", "notes.md"], cwd=root),
                ["3:10:17:Line two target_word here", "5:11:54:Line four target_word and target_word"],
                "-n --column -b",
            )

        h.test(cat, "column_and_byte_offset", t_column_and_byte_offset)

        def t_only_matching() -> None:
            assert_raw_lines(
                h.run(["-o", r"[a-z]+_word", "notes.md"], cwd=root),
                ["target_word", "target_word", "target_word"],
                "-o",
            )
            assert_raw_lines(
                h.run(["-o", "-n", "--column", "target_word", "notes.md"], cwd=root),
                ["3:10:target_word", "5:11:target_word", "5:27:target_word"],
                "-o -n --column",
            )
            assert_raw_lines(
                h.run(["-o", "-r", "fn=$1", r"fn\s+([a-z_]+)", "src/util.rs"], cwd=root),
                ["fn=parse_args"],
                "-o -r",
            )
            # -o -c counts individual matches (same as --count-matches)
            assert_raw_lines(
                h.run(["-o", "-c", "target_word", "notes.md"], cwd=root),
                ["3"],
                "-o -c",
            )

        h.test(cat, "only_matching_combinations", t_only_matching)

        def t_replace_variants() -> None:
            assert_raw_lines(
                h.run(["-r", "X", "target_word", "notes.md"], cwd=root),
                ["Line two X here", "Line four X and X"],
                "literal -r",
            )
            assert_raw_lines(
                h.run(["-r", "[$0|$&|$$]", "target_word", "notes.md"], cwd=root),
                [
                    "Line two [target_word|target_word|$] here",
                    "Line four [target_word|target_word|$] and [target_word|target_word|$]",
                ],
                "$0/$&/$$",
            )
            assert_raw_lines(
                h.run(["-r", "fn=$1", r"fn\s+([a-z_]+)", "src/util.rs"], cwd=root),
                ["pub fn=parse_args(input: &str) -> bool {"],
                "numbered $1",
            )
            assert_raw_lines(
                h.run(["-r", "$name/${name}", r"fn\s+(?P<name>[a-z_]+)", "src/util.rs"], cwd=root),
                ["pub parse_args/parse_args(input: &str) -> bool {"],
                "named $name and ${name}",
            )

        h.test(cat, "replace_literal_and_captures", t_replace_variants)

        h.test(
            cat,
            "replace_empty_match_no_duplicate_r1739",
            lambda: assert_stdout(
                h.run(["-r", "${0}f", ".*", "single_a.txt"], cwd=root),
                "af\n",
                "r1739",
            ),
        )

        def t_vimgrep_and_overrides() -> None:
            assert_raw_lines(
                h.run(["--vimgrep", "target_word", "notes.md"], cwd=root),
                [
                    "notes.md:3:10:Line two target_word here",
                    "notes.md:5:11:Line four target_word and target_word",
                    "notes.md:5:27:Line four target_word and target_word",
                ],
                "--vimgrep",
            )
            assert_raw_lines(
                h.run(["--vimgrep", "--no-line-number", "target_word", "notes.md"], cwd=root),
                [
                    "notes.md:10:Line two target_word here",
                    "notes.md:11:Line four target_word and target_word",
                    "notes.md:27:Line four target_word and target_word",
                ],
                "--vimgrep --no-line-number",
            )
            assert_raw_lines(
                h.run(["--vimgrep", "--no-column", "target_word", "notes.md"], cwd=root),
                [
                    "notes.md:3:Line two target_word here",
                    "notes.md:5:Line four target_word and target_word",
                    "notes.md:5:Line four target_word and target_word",
                ],
                "--vimgrep --no-column",
            )

        h.test(cat, "vimgrep_and_overrides", t_vimgrep_and_overrides)

        def t_null_path_sep() -> None:
            res = h.run(["-0", "-H", "TODO", "src/main.c"], cwd=root)
            assert_stdout(res, b"src/main.c\x00// TODO: main\n", "-0 match")
            res_l = h.run(["-0", "-l", "--sort", "path", "TODO"], cwd=root)
            assert_stdout(res_l, b"src/main.c\x00src/util.rs\x00", "-0 -l")

        h.test(cat, "null_path_separator_0", t_null_path_sep)

        def t_path_separator() -> None:
            assert_lines(
                h.run(["--path-separator", "\\", "-l", "TODO", "."], cwd=root),
                [".\\src\\main.c", ".\\src\\util.rs"],
                "backslash",
            )
            assert_raw_lines(
                h.run(["--path-separator", "Z", "TODO", "src/main.c", "-H"], cwd=root),
                ["srcZmain.c:// TODO: main"],
                "Z sep",
            )

        h.test(cat, "path_separator_custom", t_path_separator)

        h.test(
            cat,
            "trim_leading_whitespace",
            lambda: assert_raw_lines(
                h.run(["--trim", "--column", "-n", "TODO", "src/util.rs"], cwd=root),
                ["2:8:// TODO: handle unicode"],
            ),
        )

        def t_field_separators() -> None:
            assert_raw_lines(
                h.run(["-n", "--field-match-separator", "!", "TODO", "src/main.c"], cwd=root),
                ["1!// TODO: main"],
                "field-match-separator",
            )
            assert_raw_lines(
                h.run(["-n", "-B", "1", "--field-context-separator", "~", "TODO", "src/util.rs"], cwd=root),
                ["1~pub fn parse_args(input: &str) -> bool {", "2:    // TODO: handle unicode"],
                "field-context-separator",
            )

        h.test(cat, "field_match_and_context_separators", t_field_separators)

        def t_max_columns_and_preview() -> None:
            res_omit = h.run(["-M", "46", "exhibited|has to have it", "sherlock"], cwd=root)
            assert_raw_lines(
                res_omit,
                [
                    "[Omitted long matching line]",
                    "and exhibited clearly, with a label attached.",
                ],
                "-M omits long line",
            )
            res_prev = h.run(
                ["-M", "46", "--max-columns-preview", "exhibited|dusted|has to have it", "sherlock"],
                cwd=root,
            )
            assert_raw_lines(
                res_prev,
                [
                    "but Doctor Watson has to have it taken out for [... omitted end of long line]",
                    "and exhibited clearly, with a label attached.",
                ],
                "--max-columns-preview",
            )

        h.test(cat, "max_columns_and_preview", t_max_columns_and_preview)

        def t_stats_and_quiet_stats() -> None:
            res = h.run(["--stats", "Sherlock Holmes", "sherlock"], cwd=root)
            assert_rc(res, 0, "--stats")
            out = res.text()
            assert_true("1 matched lines" in out, f"missing matched lines in stats:\n{out}")
            assert_true("367 bytes searched" in out, f"missing exact 367 bytes searched in stats:\n{out}")

            res_q = h.run(["-q", "--stats", "Sherlock Holmes", "sherlock"], cwd=root)
            assert_rc(res_q, 0, "-q --stats")
            qout = res_q.text()
            assert_true("be, to a very large extent" not in qout, "quiet mode leaked match line")
            assert_true("367 bytes searched" in qout, f"missing bytes searched in -q --stats:\n{qout}")

        h.test(cat, "stats_and_quiet_stats", t_stats_and_quiet_stats)
    finally:
        shutil.rmtree(root, ignore_errors=True)


# ---------------------------------------------------------------------------
# Suite 3: Counts & Search Modes (9 tests)
# ---------------------------------------------------------------------------

def suite_counts_modes(h: Harness) -> None:
    cat = "counts_modes"
    root = mk_temp_dir("crg_cnt_")
    try:
        write_file(root, "a.txt", "foo foo\nbar\nfoo\nbaz\n")
        write_file(root, "b.txt", "nothing here\njust plain\n")
        write_file(root, "seq.txt", "line1\nline2\nline3\nline4\nline5\n")
        write_file(root, "pass.txt", "\nfoo\nbar\nfoobar\n\nbaz\n")

        def t_count_vs_count_matches() -> None:
            assert_raw_lines(h.run(["-c", "foo", "a.txt"], cwd=root), ["2"], "-c lines")
            assert_raw_lines(h.run(["--count-matches", "foo", "a.txt"], cwd=root), ["3"], "--count-matches")

        h.test(cat, "count_lines_vs_count_matches", t_count_vs_count_matches)

        def t_include_zero() -> None:
            assert_raw_lines(h.run(["-c", "--include-zero", "NONEXISTENT", "a.txt"], cwd=root), ["0"], "zero rc=1", rc=1)
            assert_raw_lines(
                h.run(["-c", "--include-zero", "foo", "a.txt", "b.txt"], cwd=root),
                ["a.txt:2", "b.txt:0"],
                "mixed zero + nonzero rc=0",
                rc=0,
            )

        h.test(cat, "include_zero_counts", t_include_zero)

        def t_files_with_and_without_match() -> None:
            assert_lines(h.run(["-l", "foo", "a.txt", "b.txt"], cwd=root), ["a.txt"], "-l")
            assert_lines(h.run(["--files-without-match", "foo", "a.txt", "b.txt"], cwd=root), ["b.txt"], "--files-without-match")

        h.test(cat, "files_with_matches_and_without_match", t_files_with_and_without_match)

        def t_files_and_quiet() -> None:
            assert_raw_lines(
                h.run(["--files", "--sort", "path"], cwd=root),
                ["a.txt", "b.txt", "pass.txt", "seq.txt"],
                "--files",
            )
            assert_stdout(h.run(["-q", "--files"], cwd=root), b"", "-q --files found", rc=0)
            assert_stdout(h.run(["-q", "foo", "a.txt"], cwd=root), b"", "-q match", rc=0)
            assert_stdout(h.run(["-q", "NONEXISTENT", "a.txt"], cwd=root), b"", "-q no match", rc=1)

        h.test(cat, "files_mode_and_quiet_files", t_files_and_quiet)

        def t_max_count() -> None:
            assert_raw_lines(h.run(["-m", "1", "-n", "foo", "a.txt"], cwd=root), ["1:foo foo"], "-m 1")
            assert_stdout(h.run(["-m", "0", "foo", "a.txt"], cwd=root), b"", "-m 0", rc=1)

        h.test(cat, "max_count_1_and_0", t_max_count)

        def t_invert_match() -> None:
            assert_raw_lines(h.run(["-v", "foo", "a.txt"], cwd=root), ["bar", "baz"], "-v")
            assert_raw_lines(h.run(["-v", "-c", "foo", "a.txt"], cwd=root), ["2"], "-v -c")

        h.test(cat, "invert_match_v", t_invert_match)

        def t_passthru_and_max_count() -> None:
            assert_stdout(
                h.run(["--passthru", "-n", "foo", "pass.txt"], cwd=root),
                "1-\n2:foo\n3-bar\n4:foobar\n5-\n6-baz\n",
                "--passthru -n",
            )
            # -m 1 --passthru marks only the first match with ':' and passes rest with '-'
            assert_stdout(
                h.run(["-m", "1", "--passthru", "-n", "foo", "pass.txt"], cwd=root),
                "1-\n2:foo\n3-bar\n4-foobar\n5-\n6-baz\n",
                "-m 1 --passthru",
            )

        h.test(cat, "passthru_basic_and_max_count", t_passthru_and_max_count)

        def t_passthru_overrides_context() -> None:
            res = h.run(["-C", "1", "--passthru", "foo", "a.txt"], cwd=root)
            assert_stdout(res, "foo foo\nbar\nfoo\nbaz\n", "--passthru overrides -C")

        h.test(cat, "passthru_overrides_context", t_passthru_overrides_context)

        def t_stop_on_nonmatch() -> None:
            assert_raw_lines(
                h.run(["--stop-on-nonmatch", "[235]", "seq.txt"], cwd=root),
                ["line2", "line3"],
                "--stop-on-nonmatch",
            )

        h.test(cat, "stop_on_nonmatch", t_stop_on_nonmatch)
    finally:
        shutil.rmtree(root, ignore_errors=True)


# ---------------------------------------------------------------------------
# Suite 4: Context & Multiline (12 tests)
# ---------------------------------------------------------------------------

def suite_context_multiline(h: Harness) -> None:
    cat = "context_multiline"
    root = mk_temp_dir("crg_ctx_")
    try:
        write_file(
            root,
            "nums.txt",
            "\n".join(str(i) for i in range(1, 10)) + "\n",
        )
        write_file(
            root,
            "gaps.txt",
            "1\nHIT_A\n3\n4\n5\n6\nHIT_B\n8\n",
        )
        write_file(root, "overlap_ctx.txt", "1\nHIT\n3\nHIT\n5\n")
        write_file(root, "ov1.txt", "xxx\nabc\ndefxxxabc\ndefxxx\nxxx\n")
        write_file(root, "ov2.txt", "xxx\nabc\ndefabc\ndefxxx\nxxx\n")
        write_file(root, "sherlock", SHERLOCK)
        write_file(root, "sherlock_crlf", SHERLOCK_CRLF)
        write_file(root, "r1866.txt", "foobar\nfoobar\nfoo quux\n")
        write_file(root, "pair.txt", "foo\nbar\n")
        write_file(root, "nul.txt", b"foo\x00bar\x00\x00\x00baz\x00")
        write_file(root, "nul_exact.txt", b"foo\x00bar\x00quux\x00")
        write_file(root, "bom.txt", b"\xef\xbb\xbfhello world\nsecond\n")

        def t_context_A_B_C() -> None:
            assert_raw_lines(
                h.run(["-n", "-C", "1", "HIT", "gaps.txt"], cwd=root),
                ["1-1", "2:HIT_A", "3-3", "--", "6-6", "7:HIT_B", "8-8"],
                "-C 1",
            )
            assert_raw_lines(h.run(["-n", "-A", "2", "HIT_A", "gaps.txt"], cwd=root), ["2:HIT_A", "3-3", "4-4"], "-A 2")
            assert_raw_lines(h.run(["-n", "-B", "2", "HIT_B", "gaps.txt"], cwd=root), ["5-5", "6-6", "7:HIT_B"], "-B 2")

        h.test(cat, "context_A_B_C_with_separator", t_context_A_B_C)

        h.test(
            cat,
            "overlapping_context_merging",
            lambda: assert_raw_lines(
                h.run(["-n", "-C", "1", "HIT", "overlap_ctx.txt"], cwd=root),
                ["1-1", "2:HIT", "3-3", "4:HIT", "5-5"],
            ),
        )

        def t_context_separator_options() -> None:
            assert_raw_lines(
                h.run(["-n", "-C", "1", "--context-separator", "===", "HIT", "gaps.txt"], cwd=root),
                ["1-1", "2:HIT_A", "3-3", "===", "6-6", "7:HIT_B", "8-8"],
                "custom separator",
            )
            assert_raw_lines(
                h.run(["-n", "-C", "1", "--no-context-separator", "HIT", "gaps.txt"], cwd=root),
                ["1-1", "2:HIT_A", "3-3", "6-6", "7:HIT_B", "8-8"],
                "no separator",
            )

        h.test(cat, "context_separator_custom_and_none", t_context_separator_options)

        def t_context_override_f2288() -> None:
            assert_raw_lines(h.run(["-C", "1", "-A", "2", "5", "nums.txt"], cwd=root), ["4", "5", "6", "7"], "-C1 -A2")
            assert_raw_lines(h.run(["-A", "2", "-C", "1", "5", "nums.txt"], cwd=root), ["4", "5", "6", "7"], "-A2 -C1")

        h.test(cat, "context_partial_override_f2288", t_context_override_f2288)

        def t_multiline_basic_and_stdin() -> None:
            exp = [
                "1:For the Doctor Watsons of this world, as opposed to the Sherlock",
                "2:Holmeses, success in the province of detective work must always",
            ]
            assert_raw_lines(h.run(["-n", "-U", r"of this world[\s\S]+?detective work", "sherlock"], cwd=root), exp, "file -U")
            assert_raw_lines(
                h.run(["-n", "-U", r"of this world[\s\S]+?detective work"], cwd=root, stdin_data=SHERLOCK),
                exp,
                "stdin -U",
            )

        h.test(cat, "multiline_basic_and_stdin", t_multiline_basic_and_stdin)

        def t_multiline_overlaps() -> None:
            assert_raw_lines(
                h.run(["-n", "-U", "abc\ndef", "ov1.txt"], cwd=root),
                ["2:abc", "3:defxxxabc", "4:defxxx"],
                "overlap1",
            )
            assert_raw_lines(
                h.run(["-n", "-U", "abc\ndef", "ov2.txt"], cwd=root),
                ["2:abc", "3:defabc", "4:defxxx"],
                "overlap2",
            )

        h.test(cat, "multiline_overlapping_boundaries", t_multiline_overlaps)

        h.test(
            cat,
            "multiline_only_matching",
            lambda: assert_raw_lines(
                h.run(["-n", "-U", "-o", r"Watson|Sherlock[\s\S]+?Holmes", "sherlock"], cwd=root),
                ["1:Watson", "1:Sherlock", "2:Holmes", "3:Sherlock Holmes", "5:Watson"],
            ),
        )

        def t_multiline_vimgrep() -> None:
            assert_raw_lines(
                h.run(["-n", "-U", "--vimgrep", r"Watson|Sherlock[\s\S]+?Holmes", "sherlock"], cwd=root),
                [
                    "sherlock:1:16:For the Doctor Watsons of this world, as opposed to the Sherlock",
                    "sherlock:1:57:For the Doctor Watsons of this world, as opposed to the Sherlock",
                    "sherlock:3:49:be, to a very large extent, the result of luck. Sherlock Holmes",
                    "sherlock:5:12:but Doctor Watson has to have it taken out for him and dusted,",
                ],
                "multiline vimgrep sherlock",
            )
            assert_raw_lines(
                h.run(["-U", "--vimgrep", r"foobar\nfoobar\nfoo|quux", "r1866.txt"], cwd=root),
                ["r1866.txt:1:1:foobar", "r1866.txt:3:5:foo quux"],
                "r1866 vimgrep",
            )

        h.test(cat, "multiline_vimgrep", t_multiline_vimgrep)

        def t_multiline_replace_and_context() -> None:
            assert_raw_lines(
                h.run(["-n", "-U", "-r", "REPLACED", r"foo\nbar", "pair.txt"], cwd=root),
                ["1:REPLACED"],
                "-U -r",
            )
            assert_raw_lines(
                h.run(["-n", "-U", "-P", "-r", "quux", r"(?<=foo\n)bar", "pair.txt"], cwd=root),
                ["2:quux"],
                "-U -P lookbehind -r",
            )
            assert_raw_lines(
                h.run(["-n", "-U", "-C", "1", r"detective work[\s\S]+?result of luck", "sherlock"], cwd=root),
                [
                    "1-For the Doctor Watsons of this world, as opposed to the Sherlock",
                    "2:Holmeses, success in the province of detective work must always",
                    "3:be, to a very large extent, the result of luck. Sherlock Holmes",
                    "4-can extract a clew from a wisp of straw or a flake of cigar ash;",
                ],
                "-U -C 1",
            )

        h.test(cat, "multiline_replace_and_context", t_multiline_replace_and_context)

        def t_multiline_dotall() -> None:
            assert_rc(h.run(["-U", "of this world.+detective work", "sherlock"], cwd=root), 1, "-U dot no newline")
            assert_raw_lines(
                h.run(["-n", "-U", "--multiline-dotall", "of this world.+detective work", "sherlock"], cwd=root),
                [
                    "1:For the Doctor Watsons of this world, as opposed to the Sherlock",
                    "2:Holmeses, success in the province of detective work must always",
                ],
                "-U --multiline-dotall",
            )

        h.test(cat, "multiline_dotall", t_multiline_dotall)

        def t_crlf() -> None:
            assert_stdout(
                h.run(["-n", "Sherlock Holmes", "sherlock_crlf"], cwd=root),
                "3:be, to a very large extent, the result of luck. Sherlock Holmes\n",
                "default strips CR",
            )
            assert_rc(h.run(["Sherlock$", "sherlock_crlf"], cwd=root), 1, "$ fails on CRLF without --crlf")
            assert_stdout(
                h.run(["--crlf", "-n", "Sherlock$", "sherlock_crlf"], cwd=root),
                "1:For the Doctor Watsons of this world, as opposed to the Sherlock\r\n",
                "--crlf $ matches and preserves CRLF",
            )

        h.test(cat, "crlf_handling", t_crlf)

        def t_null_data_and_bom() -> None:
            assert_stdout(h.run(["--null-data", ".+", "nul.txt"], cwd=root), b"foo\x00bar\x00baz\x00", "--null-data")
            assert_stdout(
                h.run(["--null-data", "-x", "bar", "nul_exact.txt"], cwd=root),
                b"bar\x00",
                "r2658 --null-data -x",
            )
            assert_raw_lines(h.run(["^hello", "bom.txt"], cwd=root), ["hello world"], "UTF-8 BOM stripped")

        h.test(cat, "null_data_and_utf8_bom", t_null_data_and_bom)
    finally:
        shutil.rmtree(root, ignore_errors=True)


# ---------------------------------------------------------------------------
# Suite 5: Binary Detection (8 tests)
# ---------------------------------------------------------------------------

def suite_binary_detection(h: Harness) -> None:
    cat = "binary_detection"
    root = mk_temp_dir("crg_bin_")
    try:
        write_file(root, "text.txt", "TODO: visible\n")
        write_file(root, "small_bin.bin", b"HEADER\x00\x01\x02TODO: small binary\n")
        write_file(root, "big_bin.bin", b"ELF\x00" + (b"A" * 131072) + b"TODO: deep binary\n")
        write_file(root, "late_nul.txt", LATE_NUL_HAY)

        def t_implicit_silent_skip() -> None:
            # Both <8 KiB NUL (small_bin.bin) and >64 KiB blob with early NUL (big_bin.bin) silently skipped
            assert_lines(h.run(["-l", "TODO"], cwd=root), ["text.txt"], "implicit skips small & big binary")
            # Also NUL past 64 KiB before match ("Heaven") is silently skipped in implicit search
            assert_rc(h.run(["--no-mmap", "-n", "Heaven", "-g", "late_nul.txt"], cwd=root), 1, "implicit skips late NUL before match")

        h.test(cat, "implicit_binary_silent_skip_small_and_large", t_implicit_silent_skip)

        def t_explicit_binary_notice() -> None:
            res = h.run(["TODO", "small_bin.bin"], cwd=root)
            assert_rc(res, 0, "explicit binary")
            assert_true("binary file matches" in res.text(), f"expected binary notice, got {res.text()!r}")
            res2 = h.run(["--no-mmap", "Heaven", "late_nul.txt"], cwd=root)
            assert_rc(res2, 0, "explicit late NUL")
            assert_true("binary file matches" in res2.text(), f"expected late NUL notice, got {res2.text()!r}")

        h.test(cat, "explicit_binary_notice", t_explicit_binary_notice)

        def t_binary_flag_implicit() -> None:
            res = h.run(["--no-mmap", "--binary", "Heaven", "-g", "late_nul.txt"], cwd=root)
            assert_rc(res, 0, "--binary implicit")
            assert_true(
                res.text().startswith("late_nul.txt: binary file matches"),
                f"expected prefixed binary notice, got {res.text()!r}",
            )

        h.test(cat, "binary_flag_implicit", t_binary_flag_implicit)

        def t_text_flag_a() -> None:
            assert_lines(
                h.run(["-a", "-l", "TODO"], cwd=root),
                ["big_bin.bin", "small_bin.bin", "text.txt"],
                "-a implicit",
            )
            res = h.run(["--no-mmap", "-a", "-n", "Project Gutenberg EBook|Heaven", "late_nul.txt"], cwd=root)
            assert_rc(res, 0, "-a explicit")
            lines = res.raw_lines()
            assert_eq(len(lines), 2, "-a matches before and after NUL")
            assert_true("Project Gutenberg EBook" in lines[0] and "Heaven" in lines[1], repr(lines))

        h.test(cat, "text_flag_a", t_text_flag_a)

        def t_nul_after_match_implicit() -> None:
            res = h.run(["--no-mmap", "-n", "Project Gutenberg EBook", "-g", "late_nul.txt"], cwd=root)
            assert_rc(res, 0, "after_match implicit")
            lines = res.raw_lines()
            assert_eq(len(lines), 2, "match + warning line")
            assert_true(lines[0].startswith("late_nul.txt:1:The Project Gutenberg EBook"), lines[0])
            assert_true("WARNING: stopped searching binary file after match" in lines[1], lines[1])

        h.test(cat, "nul_after_match_implicit_no_mmap", t_nul_after_match_implicit)

        def t_nul_after_match_explicit_and_stdin() -> None:
            res_exp = h.run(["--no-mmap", "-n", "Project Gutenberg EBook", "late_nul.txt"], cwd=root)
            assert_rc(res_exp, 0, "after_match explicit")
            lines_exp = res_exp.raw_lines()
            assert_eq(len(lines_exp), 2, "explicit match + notice")
            assert_true(lines_exp[0].startswith("1:The Project Gutenberg EBook"), lines_exp[0])
            assert_true(lines_exp[1].startswith("binary file matches"), lines_exp[1])

            res_in = h.run(["--no-mmap", "-n", "Project Gutenberg EBook"], cwd=root, stdin_data=LATE_NUL_HAY)
            assert_rc(res_in, 0, "after_match stdin")
            lines_in = res_in.raw_lines()
            assert_eq(len(lines_in), 2, "stdin match + notice")
            assert_true(lines_in[0].startswith("1:The Project Gutenberg EBook"), lines_in[0])
            assert_true(lines_in[1].startswith("binary file matches"), lines_in[1])

        h.test(cat, "nul_after_match_explicit_and_stdin", t_nul_after_match_explicit_and_stdin)

        def t_nul_after_match_count() -> None:
            assert_rc(h.run(["--no-mmap", "-c", "Project Gutenberg EBook", "-g", "late_nul.txt"], cwd=root), 1, "-c implicit suppresses")
            assert_raw_lines(
                h.run(["--no-mmap", "-c", "--binary", "Project Gutenberg EBook", "-g", "late_nul.txt"], cwd=root),
                ["late_nul.txt:1"],
                "-c --binary implicit",
            )
            assert_raw_lines(
                h.run(["--no-mmap", "-c", "Project Gutenberg EBook", "late_nul.txt"], cwd=root),
                ["1"],
                "-c explicit",
            )

        h.test(cat, "nul_after_match_count_implicit_vs_explicit", t_nul_after_match_count)

        def t_files_with_matches_vs_count_r3131() -> None:
            d = mk_temp_dir("crg_r3131_")
            try:
                write_file(d, "file1.txt", b"cat here\n" + (b"padding line\n" * 6000) + b"\x00")
                write_file(d, "file2.txt", "cat here\n")
                # -l stops on first match before reaching late NUL; -c scans full file and filters file1.txt
                assert_raw_lines(h.run(["--no-mmap", "--sort=path", "-l", "cat"], cwd=d), ["file1.txt", "file2.txt"], "-l")
                assert_raw_lines(h.run(["--no-mmap", "--sort=path", "-c", "cat"], cwd=d), ["file2.txt:1"], "-c")
                assert_raw_lines(
                    h.run(["--no-mmap", "--sort=path", "-c", "--binary", "cat"], cwd=d),
                    ["file1.txt:1", "file2.txt:1"],
                    "-c --binary",
                )
                assert_raw_lines(
                    h.run(["--no-mmap", "--sort=path", "-c", "--text", "cat"], cwd=d),
                    ["file1.txt:1", "file2.txt:1"],
                    "-c --text",
                )
            finally:
                shutil.rmtree(d, ignore_errors=True)

        h.test(cat, "files_with_matches_vs_count_r3131", t_files_with_matches_vs_count_r3131)
    finally:
        shutil.rmtree(root, ignore_errors=True)


# ---------------------------------------------------------------------------
# Suite 6: JSON Lines Output (6 tests)
# ---------------------------------------------------------------------------

def suite_json_output(h: Harness) -> None:
    cat = "json_output"
    root = mk_temp_dir("crg_json_")
    try:
        write_file(root, "sherlock", SHERLOCK)
        write_file(root, "sherlock_crlf", SHERLOCK_CRLF)
        write_file(root, "two_hits.txt", "one\nfirst target here\nthree\nsecond target here\n")
        write_file(root, "crlf_short.txt", b"test\r\n")
        write_file(root, "nonutf8.bin", b"quux\xffbaz\n")

        def parse_jsonl(res: RunResult, ctx: str) -> list[dict]:
            assert_rc(res, 0, ctx)
            return [json.loads(ln) for ln in res.raw_lines()]

        def t_json_schema_basic_context() -> None:
            msgs = parse_jsonl(h.run(["--json", "-B", "1", "Sherlock Holmes", "sherlock"], cwd=root), "json basic")
            assert_eq([m["type"] for m in msgs], ["begin", "context", "match", "end", "summary"], "message types")
            assert_eq(msgs[0]["data"], {"path": {"text": "sherlock"}}, "begin")
            assert_eq(
                msgs[1]["data"],
                {
                    "path": {"text": "sherlock"},
                    "lines": {"text": "Holmeses, success in the province of detective work must always\n"},
                    "line_number": 2,
                    "absolute_offset": 65,
                    "submatches": [],
                },
                "context",
            )
            assert_eq(
                msgs[2]["data"],
                {
                    "path": {"text": "sherlock"},
                    "lines": {"text": "be, to a very large extent, the result of luck. Sherlock Holmes\n"},
                    "line_number": 3,
                    "absolute_offset": 129,
                    "submatches": [{"match": {"text": "Sherlock Holmes"}, "start": 48, "end": 63}],
                },
                "match",
            )
            end = msgs[3]["data"]
            assert_eq(end["path"], {"text": "sherlock"}, "end.path")
            assert_eq(end["binary_offset"], None, "end.binary_offset")
            assert_eq(end["stats"]["matched_lines"], 1, "end.stats.matched_lines")
            assert_eq(end["stats"]["bytes_searched"], 367, "end.stats.bytes_searched")

            summary = msgs[4]["data"]
            assert_true("elapsed_total" in summary and "human" in summary["elapsed_total"], "elapsed_total")
            assert_eq(summary["stats"]["searches_with_match"], 1, "summary.searches_with_match")
            assert_eq(summary["stats"]["bytes_printed"], 494, "summary.bytes_printed")

        h.test(cat, "json_schema_basic_and_context", t_json_schema_basic_context)

        def t_json_schema_multi_match() -> None:
            msgs = parse_jsonl(h.run(["--json", "target", "two_hits.txt"], cwd=root), "json multi")
            assert_eq([m["type"] for m in msgs], ["begin", "match", "match", "end", "summary"], "exact 5-msg schema")
            assert_eq(msgs[4]["data"]["stats"]["matched_lines"], 2, "matched_lines")
            assert_eq(msgs[4]["data"]["stats"]["matches"], 2, "matches")

        h.test(cat, "json_schema_multi_match", t_json_schema_multi_match)

        def t_json_crlf_verbatim() -> None:
            # r1095: CRLF preserved verbatim in JSON lines.text both with and without --crlf
            for extra in ([], ["--crlf"]):
                msgs = parse_jsonl(h.run(["--json", *extra, "test", "crlf_short.txt"], cwd=root), f"crlf {extra}")
                assert_eq([m["type"] for m in msgs], ["begin", "match", "end", "summary"])
                assert_eq(msgs[1]["data"]["lines"], {"text": "test\r\n"}, f"verbatim CRLF {extra}")
            # r416: --crlf Sherlock$ submatch excludes \r
            msgs2 = parse_jsonl(h.run(["--json", "--crlf", "Sherlock$", "sherlock_crlf"], cwd=root), "r416")
            assert_eq(
                msgs2[1]["data"]["submatches"][0],
                {"match": {"text": "Sherlock"}, "start": 56, "end": 64},
                "r416 submatch",
            )

        h.test(cat, "json_crlf_verbatim_terminator", t_json_crlf_verbatim)

        def t_json_replacement() -> None:
            msgs = parse_jsonl(
                h.run(["--json", "-B", "1", "Sherlock Holmes", "-r", "John Watson", "sherlock"], cwd=root),
                "json replace",
            )
            sub = msgs[2]["data"]["submatches"][0]
            assert_eq(sub["match"], {"text": "Sherlock Holmes"}, "match text")
            assert_eq(sub["replacement"], {"text": "John Watson"}, "replacement text")
            assert_eq(msgs[4]["data"]["stats"]["bytes_printed"], 531, "bytes_printed with replacement")

        h.test(cat, "json_replacement_field", t_json_replacement)

        def t_json_non_utf8_base64() -> None:
            msgs = parse_jsonl(
                h.run(["--json", "--no-unicode", r"\xff", "nonutf8.bin"], cwd=root),
                "json non-utf8",
            )
            assert_eq([m["type"] for m in msgs], ["begin", "match", "end", "summary"])
            m = msgs[1]["data"]
            assert_eq(m["lines"], {"bytes": base64.b64encode(b"quux\xffbaz\n").decode("ascii")}, "lines base64")
            assert_eq(
                m["submatches"][0],
                {"match": {"bytes": base64.b64encode(b"\xff").decode("ascii")}, "start": 4, "end": 5},
                "submatch base64",
            )

        h.test(cat, "json_non_utf8_base64", t_json_non_utf8_base64)

        def t_json_quiet_stats() -> None:
            msgs = parse_jsonl(
                h.run(["--json", "--quiet", "--stats", "Sherlock Holmes", "sherlock"], cwd=root),
                "json quiet stats",
            )
            assert_eq([m["type"] for m in msgs], ["summary"], "only summary emitted")
            assert_eq(msgs[0]["data"]["stats"]["searches_with_match"], 1, "searches_with_match")
            assert_eq(msgs[0]["data"]["stats"]["bytes_searched"], 367, "bytes_searched")

        h.test(cat, "json_quiet_stats", t_json_quiet_stats)
    finally:
        shutil.rmtree(root, ignore_errors=True)


# ---------------------------------------------------------------------------
# Suite 7: Ignores, Globs & File Types (14 tests)
# ---------------------------------------------------------------------------

def suite_ignore_globs_types(h: Harness) -> None:
    cat = "ignore_globs_types"

    def t_ignore_7tier_precedence() -> None:
        # Strict precedence chain (highest to lowest):
        # .rgignore > .ignore > .gitignore > .git/info/exclude > --ignore-file
        d = mk_temp_dir("crg_7tier_")
        try:
            mkdir_p(d, ".git/info")
            write_file(d, "cli.ign", "!d.txt\ne.txt\nf.txt\n")
            write_file(d, ".git/info/exclude", "!e.txt\na.txt\n")
            write_file(d, ".gitignore", "!a.txt\nb.txt\n")
            write_file(d, ".ignore", "!b.txt\nc.txt\n")
            write_file(d, ".rgignore", "!c.txt\nd.txt\n")
            for fn in ("a.txt", "b.txt", "c.txt", "d.txt", "e.txt", "f.txt", "keep.txt"):
                write_file(d, fn, "HIT\n")
            # a un-ignored by .gitignore, b by .ignore, c by .rgignore, e by exclude;
            # d stays ignored (.rgignore beats --ignore-file), f ignored by --ignore-file
            assert_raw_lines(
                h.run(["--ignore-file", "cli.ign", "--sort", "path", "-l", "HIT"], cwd=d),
                ["a.txt", "b.txt", "c.txt", "e.txt", "keep.txt"],
                "precedence: .rgignore > .ignore > .gitignore > exclude > --ignore-file",
            )
        finally:
            shutil.rmtree(d, ignore_errors=True)

    h.test(cat, "ignore_tier_precedence", t_ignore_7tier_precedence)

    def t_git_worktree_commondir_r1446() -> None:
        d = mk_temp_dir("crg_r1446_")
        try:
            mkdir_p(d, "repo/.git/info")
            write_file(d, "repo/.git/info/exclude", "ignored\n")
            mkdir_p(d, "repo/.git/worktrees/repotree")
            write_file(d, "repo/.git/worktrees/repotree/commondir", "../..\n")

            mkdir_p(d, "repotree")
            write_file(d, "repotree/.git", "gitdir: repo/.git/worktrees/repotree\n")
            write_file(d, "repotree/ignored", "")
            write_file(d, "repotree/not-ignored", "")

            assert_raw_lines(
                h.run(["--sort", "path", "--files", "repotree"], cwd=d),
                ["repotree/not-ignored"],
                "r1446 worktree commondir exclude",
            )
        finally:
            shutil.rmtree(d, ignore_errors=True)

    h.test(cat, "git_worktree_commondir_r1446", t_git_worktree_commondir_r1446)

    def t_no_ignore_flags() -> None:
        d = mk_temp_dir("crg_noign_")
        try:
            run_git(d, "init", "-q")
            write_file(d, ".gitignore", "git_ign.txt\nparent_ign.txt\n")
            write_file(d, ".ignore", "dot_ign.txt\n")
            write_file(d, ".rgignore", "rg_ign.txt\n")
            write_file(d, "git_ign.txt", "HIT\n")
            write_file(d, "dot_ign.txt", "HIT\n")
            write_file(d, "rg_ign.txt", "HIT\n")
            write_file(d, "sub/parent_ign.txt", "HIT\n")
            write_file(d, "sub/ok.txt", "HIT\n")

            assert_lines(h.run(["-l", "HIT"], cwd=d), ["sub/ok.txt"], "default")
            assert_lines(
                h.run(["--no-ignore", "-l", "HIT"], cwd=d),
                ["dot_ign.txt", "git_ign.txt", "rg_ign.txt", "sub/ok.txt", "sub/parent_ign.txt"],
                "--no-ignore",
            )
            assert_lines(
                h.run(["--no-ignore-vcs", "-l", "HIT"], cwd=d),
                ["git_ign.txt", "sub/ok.txt", "sub/parent_ign.txt"],
                "--no-ignore-vcs",
            )
            assert_lines(
                h.run(["--no-ignore-dot", "-l", "HIT"], cwd=d),
                ["dot_ign.txt", "rg_ign.txt", "sub/ok.txt"],
                "--no-ignore-dot",
            )
            sub_dir = os.path.join(d, "sub")
            assert_lines(h.run(["-l", "HIT"], cwd=sub_dir), ["ok.txt"], "parent gitignore respected")
            assert_lines(
                h.run(["--no-ignore-parent", "-l", "HIT"], cwd=sub_dir),
                ["ok.txt", "parent_ign.txt"],
                "--no-ignore-parent",
            )
        finally:
            shutil.rmtree(d, ignore_errors=True)

    h.test(cat, "no_ignore_flags", t_no_ignore_flags)

    def t_no_require_git() -> None:
        d = mk_temp_dir("crg_nogit_")
        try:
            write_file(d, ".gitignore", "skip.txt\n")
            write_file(d, "skip.txt", "HIT\n")
            write_file(d, "keep.txt", "HIT\n")
            assert_lines(h.run(["-l", "HIT"], cwd=d), ["keep.txt", "skip.txt"], "default ignores .gitignore outside git")
            assert_lines(h.run(["--no-require-git", "-l", "HIT"], cwd=d), ["keep.txt"], "--no-require-git")
        finally:
            shutil.rmtree(d, ignore_errors=True)

    h.test(cat, "no_require_git", t_no_require_git)

    def t_ignore_file_case_insensitive() -> None:
        d = mk_temp_dir("crg_ignci_")
        try:
            write_file(d, ".ignore", "skipme.txt\n")
            write_file(d, "SKIPME.TXT", "HIT\n")
            write_file(d, "keep.txt", "HIT\n")
            assert_lines(h.run(["-l", "HIT"], cwd=d), ["SKIPME.TXT", "keep.txt"], "default case-sensitive ignore")
            assert_lines(
                h.run(["--ignore-file-case-insensitive", "-l", "HIT"], cwd=d),
                ["keep.txt"],
                "--ignore-file-case-insensitive",
            )
        finally:
            shutil.rmtree(d, ignore_errors=True)

    h.test(cat, "ignore_file_case_insensitive", t_ignore_file_case_insensitive)

    def t_escaped_trailing_slash_r2236() -> None:
        d = mk_temp_dir("crg_r2236_")
        try:
            write_file(d, ".ignore", r"foo\/" + "\n")
            write_file(d, "foo/bar", "test\n")
            assert_rc(h.run(["test"], cwd=d), 1, "r2236 escaped trailing slash ignores dir")
        finally:
            shutil.rmtree(d, ignore_errors=True)

    h.test(cat, "ignore_escaped_trailing_slash_r2236", t_escaped_trailing_slash_r2236)

    def t_hidden_whitelist_r90_r3173() -> None:
        d1 = mk_temp_dir("crg_r90_")
        d2 = mk_temp_dir("crg_r3173_")
        try:
            # r90: !.foo in .gitignore whitelists hidden .foo
            mkdir_p(d1, ".git")
            write_file(d1, ".gitignore", "!.foo\n")
            write_file(d1, ".foo", "test\n")
            assert_raw_lines(h.run(["test"], cwd=d1), [".foo:test"], "r90")

            # r3173: !.foo.txt in .ignore whitelists hidden file in subdir and cwd
            write_file(d2, "subdir/.foo.txt", "text\n")
            write_file(d2, ".ignore", "!.foo.txt\n")
            assert_raw_lines(h.run(["--files"], cwd=d2), ["subdir/.foo.txt"], "r3173 root implicit")
            assert_raw_lines(h.run(["--files", "."], cwd=d2), ["./subdir/.foo.txt"], "r3173 root dot")
            sub = os.path.join(d2, "subdir")
            assert_raw_lines(h.run(["--files"], cwd=sub), [".foo.txt"], "r3173 subdir implicit")
            assert_raw_lines(h.run(["--files", "."], cwd=sub), ["./.foo.txt"], "r3173 subdir dot")
        finally:
            shutil.rmtree(d1, ignore_errors=True)
            shutil.rmtree(d2, ignore_errors=True)

    h.test(cat, "hidden_whitelist_r90_and_r3173", t_hidden_whitelist_r90_r3173)

    # Shared fixture for unrestricted, globs, and types
    root = mk_temp_dir("crg_gt_")
    try:
        mkdir_p(root, ".git")
        write_file(root, ".gitignore", "ignored.txt\n")
        write_file(root, "ignored.txt", "TODO\n")
        write_file(root, ".hidden.txt", "TODO\n")
        write_file(root, "bin.dat", b"HDR\x00TODO\n")
        write_file(root, "main.c", "TODO\n")
        write_file(root, "util.rs", "TODO\n")
        write_file(root, "app.py", "TODO\n")
        write_file(root, "custom.wat", "TODO\n")

        def t_unrestricted() -> None:
            assert_lines(h.run(["-l", "TODO"], cwd=root), ["app.py", "custom.wat", "main.c", "util.rs"], "default")
            assert_lines(
                h.run(["-u", "-l", "TODO"], cwd=root),
                ["app.py", "custom.wat", "ignored.txt", "main.c", "util.rs"],
                "-u",
            )
            u2 = [p for p in h.run(["-uu", "-l", "TODO"], cwd=root).lines() if not p.startswith(".git/")]
            assert_eq(
                u2,
                [".hidden.txt", "app.py", "custom.wat", "ignored.txt", "main.c", "util.rs"],
                "-uu",
            )
            u3 = [p for p in h.run(["-uuu", "-l", "TODO"], cwd=root).lines() if not p.startswith(".git/")]
            assert_eq(
                u3,
                [".hidden.txt", "app.py", "bin.dat", "custom.wat", "ignored.txt", "main.c", "util.rs"],
                "-uuu",
            )

        h.test(cat, "unrestricted_u_uu_uuu", t_unrestricted)

        def t_glob_and_iglob() -> None:
            assert_lines(h.run(["-g", "*.c", "-l", "TODO"], cwd=root), ["main.c"], "-g *.c")
            assert_lines(
                h.run(["-g", "!*.rs", "-g", "!*.wat", "-g", "!*.py", "-l", "TODO"], cwd=root),
                ["main.c"],
                "-g negative",
            )
            assert_lines(h.run(["--iglob", "*.RS", "-l", "TODO"], cwd=root), ["util.rs"], "--iglob")
            assert_lines(
                h.run(["--glob-case-insensitive", "-g", "*.RS", "-l", "TODO"], cwd=root),
                ["util.rs"],
                "--glob-case-insensitive",
            )

        h.test(cat, "glob_and_iglob_pos_neg", t_glob_and_iglob)

        def t_glob_unclosed_bracket_r3127() -> None:
            d = mk_temp_dir("crg_r3127_")
            try:
                mkdir_p(d, ".git")
                write_file(d, ".gitignore", "[abc\n")
                write_file(d, "[abc", "")
                write_file(d, "test", "")
                # Unclosed '[' in .gitignore is treated literally and ignores file '[abc'
                assert_raw_lines(h.run(["--files"], cwd=d), ["test"], "r3127 .gitignore literal [abc")
                # Unclosed '[' in CLI -g is an error
                assert_error(h.run(["--files", "-g", "[abc"], cwd=d), 2, "r3127 -g unclosed [")
            finally:
                shutil.rmtree(d, ignore_errors=True)

        h.test(cat, "glob_unclosed_bracket_r3127", t_glob_unclosed_bracket_r3127)

        def t_type_and_type_not() -> None:
            assert_lines(h.run(["-t", "rust", "-l", "TODO"], cwd=root), ["util.rs"], "-t rust")
            assert_lines(h.run(["-T", "c", "-T", "py", "-l", "TODO"], cwd=root), ["custom.wat", "util.rs"], "-T c -T py")
            assert_lines(h.run(["-t", "all", "-l", "TODO"], cwd=root), ["app.py", "main.c", "util.rs"], "-t all")
            assert_lines(h.run(["-T", "all", "-l", "TODO"], cwd=root), ["custom.wat"], "-T all")

        h.test(cat, "type_and_type_not_incl_all", t_type_and_type_not)

        def t_type_add_and_include() -> None:
            assert_lines(
                h.run(["--type-add", "wat:*.wat", "-t", "wat", "-l", "TODO"], cwd=root),
                ["custom.wat"],
                "--type-add",
            )
            assert_lines(
                h.run(
                    ["--type-add", "wat:*.wat", "--type-add", "combo:include:wat,py", "-t", "combo", "-l", "TODO"],
                    cwd=root,
                ),
                ["app.py", "custom.wat"],
                "--type-add include:wat,py",
            )

        h.test(cat, "type_add_and_include", t_type_add_and_include)

        h.test(
            cat,
            "type_clear_and_readd",
            lambda: assert_lines(
                h.run(["--type-clear", "rust", "--type-add", "rust:*.c", "-t", "rust", "-l", "TODO"], cwd=root),
                ["main.c"],
            ),
        )

        def t_type_list() -> None:
            res = h.run(["--type-list"], cwd=root)
            assert_rc(res, 0, "--type-list")
            out = res.text()
            for tname in ("c:", "rust:", "py:"):
                assert_true(tname in out, f"expected {tname!r} in --type-list output")

        h.test(cat, "type_list", t_type_list)
    finally:
        shutil.rmtree(root, ignore_errors=True)


# ---------------------------------------------------------------------------
# Suite 8: Traversal, Sorting & I/O (12 tests)
# ---------------------------------------------------------------------------

def suite_walk_sort_io(h: Harness) -> None:
    cat = "walk_sort_io"
    root = mk_temp_dir("crg_walk_")
    try:
        write_file(root, "top.txt", "HIT top\n")
        write_file(root, "a.txt", "HIT a\n")
        write_file(root, "a/x.txt", "HIT ax\n")
        write_file(root, "a-b.txt", "HIT ab\n")
        write_file(root, "b/deep/leaf.txt", "HIT leaf\n")
        write_file(root, "big_text.txt", ("plain filler line 1234567890\n" * 12000) + "BIG_NEEDLE 2026-12-23\n")

        def t_explicit_dot_vs_implicit() -> None:
            assert_lines(
                h.run(["-l", "HIT"], cwd=root),
                ["a-b.txt", "a.txt", "a/x.txt", "b/deep/leaf.txt", "top.txt"],
                "implicit strips ./",
            )
            assert_lines(
                h.run(["-l", "HIT", "."], cwd=root),
                ["./a-b.txt", "./a.txt", "./a/x.txt", "./b/deep/leaf.txt", "./top.txt"],
                "explicit . keeps ./",
            )

        h.test(cat, "explicit_dot_vs_implicit_cwd_prefix", t_explicit_dot_vs_implicit)

        def t_sort_path_nested() -> None:
            # Ripgrep sorts by path component: "a" < "a-b.txt" < "a.txt", so "a/x.txt" precedes "a-b.txt"
            exp = ["a/x.txt", "a-b.txt", "a.txt", "b/deep/leaf.txt", "top.txt"]
            assert_raw_lines(h.run(["--sort", "path", "-l", "HIT"], cwd=root), exp, "--sort path")
            assert_raw_lines(h.run(["--sort-files", "-l", "HIT"], cwd=root), exp, "--sort-files")
            assert_raw_lines(h.run(["--sortr", "path", "-l", "HIT"], cwd=root), list(reversed(exp)), "--sortr path")

        h.test(cat, "sort_path_and_sortr_path_nested", t_sort_path_nested)

        def t_sort_accessed_and_modified() -> None:
            d = mk_temp_dir("crg_tsort_")
            try:
                p_a = write_file(d, "a", "test\n")
                p_c = write_file(d, "dir/c", "test\n")
                p_b = write_file(d, "b", "test\n")
                p_d = write_file(d, "dir/d", "test\n")
                # Set deterministic atime & mtime in distinct orders (no sleep!)
                # atime order: a (100) < dir/c (200) < b (300) < dir/d (400)
                # mtime order: dir/d (100) < b (200) < a (300) < dir/c (400)
                base = 1700000000
                os.utime(p_a, (base + 100, base + 300))
                os.utime(p_c, (base + 200, base + 400))
                os.utime(p_b, (base + 300, base + 200))
                os.utime(p_d, (base + 400, base + 100))

                assert_raw_lines(
                    h.run(["--sort", "accessed", "--files"], cwd=d),
                    ["a", "dir/c", "b", "dir/d"],
                    "--sort accessed",
                )
                assert_raw_lines(
                    h.run(["--sortr", "accessed", "--files"], cwd=d),
                    ["dir/d", "b", "dir/c", "a"],
                    "--sortr accessed",
                )
                assert_raw_lines(
                    h.run(["--sort", "modified", "--files"], cwd=d),
                    ["dir/d", "b", "a", "dir/c"],
                    "--sort modified",
                )
                assert_raw_lines(
                    h.run(["--sortr", "modified", "--files"], cwd=d),
                    ["dir/c", "a", "b", "dir/d"],
                    "--sortr modified",
                )
            finally:
                shutil.rmtree(d, ignore_errors=True)

        h.test(cat, "sort_accessed_and_modified", t_sort_accessed_and_modified)

        def t_max_depth() -> None:
            assert_lines(h.run(["-d", "1", "-l", "HIT"], cwd=root), ["a-b.txt", "a.txt", "top.txt"], "-d 1")
            assert_lines(h.run(["--maxdepth", "1", "-l", "HIT"], cwd=root), ["a-b.txt", "a.txt", "top.txt"], "--maxdepth 1")
            assert_lines(
                h.run(["--max-depth", "2", "-l", "HIT"], cwd=root),
                ["a-b.txt", "a.txt", "a/x.txt", "top.txt"],
                "--max-depth 2",
            )

        h.test(cat, "max_depth_d_and_alias", t_max_depth)

        def t_follow_symlinks_and_cycle() -> None:
            d = mk_temp_dir("crg_sym_")
            try:
                ext = mk_temp_dir("crg_sym_ext_")
                try:
                    write_file(ext, "ext.txt", "SYM_HIT\n")
                    write_file(d, "sub/real.txt", "SYM_HIT\n")
                    os.symlink(ext, os.path.join(d, "link_ext"))
                    os.symlink(d, os.path.join(d, "sub/cycle"))

                    assert_lines(h.run(["-l", "SYM_HIT"], cwd=d), ["sub/real.txt"], "default skips dir symlink")
                    res = h.run(["-L", "-l", "SYM_HIT"], cwd=d)
                    assert_lines(res, ["link_ext/ext.txt", "sub/real.txt"], "-L follows & breaks cycle")
                finally:
                    shutil.rmtree(ext, ignore_errors=True)
            finally:
                shutil.rmtree(d, ignore_errors=True)

        h.test(cat, "follow_symlinks_and_cycle_detection", t_follow_symlinks_and_cycle)

        def t_max_filesize() -> None:
            d = mk_temp_dir("crg_fsize_")
            try:
                write_file(d, "tiny.txt", b"x" * 100)
                write_file(d, "med.txt", b"x" * 2048)
                write_file(d, "large.txt", b"x" * 1_100_000)

                assert_lines(h.run(["--max-filesize", "500", "--files"], cwd=d), ["tiny.txt"], "plain bytes")
                assert_lines(h.run(["--max-filesize", "2K", "--files"], cwd=d), ["med.txt", "tiny.txt"], "2K")
                assert_lines(h.run(["--max-filesize", "1M", "--files"], cwd=d), ["med.txt", "tiny.txt"], "1M")
                assert_lines(h.run(["--max-filesize", "1G", "--files"], cwd=d), ["large.txt", "med.txt", "tiny.txt"], "1G")
                assert_error(h.run(["--max-filesize", "2k", "--files"], cwd=d), 2, "lowercase k rejected")
                assert_error(h.run(["--max-filesize", "34359738368G", "--files"], cwd=d), 2, "overflow rejected")
            finally:
                shutil.rmtree(d, ignore_errors=True)

        h.test(cat, "max_filesize_suffixes_and_errors", t_max_filesize)

        h.test(
            cat,
            "one_file_system",
            lambda: assert_lines(
                h.run(["--one-file-system", "-l", "HIT"], cwd=root),
                ["a-b.txt", "a.txt", "a/x.txt", "b/deep/leaf.txt", "top.txt"],
            ),
        )

        def t_stdin_piped_and_dash() -> None:
            assert_raw_lines(
                h.run(["-n", "needle"], cwd=root, stdin_data="one\ntwo needle\nthree\n"),
                ["2:two needle"],
                "piped stdin",
            )
            assert_raw_lines(
                h.run(["-n", "needle", "-"], cwd=root, stdin_data="one\ntwo needle\n"),
                ["2:two needle"],
                "explicit -",
            )
            assert_raw_lines(
                h.run(["-H", "-n", "HIT", "-"], cwd=root, stdin_data="HIT stdin\n"),
                ["<stdin>:1:HIT stdin"],
                "-H explicit -",
            )

        h.test(cat, "stdin_piped_and_explicit_dash", t_stdin_piped_and_dash)

        def t_mmap_vs_no_mmap() -> None:
            r_mm = h.run(["--mmap", "--sort", "path", "-n", "HIT"], cwd=root)
            r_no = h.run(["--no-mmap", "--sort", "path", "-n", "HIT"], cwd=root)
            assert_rc(r_mm, 0, "--mmap")
            assert_rc(r_no, 0, "--no-mmap")
            assert_eq(r_mm.raw_lines(), r_no.raw_lines(), "mmap vs no-mmap")

        h.test(cat, "mmap_vs_no_mmap_parity", t_mmap_vs_no_mmap)

        def t_large_file_boundary() -> None:
            for flag in ("--mmap", "--no-mmap"):
                res = h.run([flag, "-n", r"\b[0-9]{4}-[0-9]{2}-[0-9]{2}\b", "big_text.txt"], cwd=root)
                assert_raw_lines(res, ["12001:BIG_NEEDLE 2026-12-23"], f"{flag} >300 KiB")

        h.test(cat, "large_file_boundary_search", t_large_file_boundary)

        def t_parallel_j1_vs_j4() -> None:
            d = mk_temp_dir("crg_par_")
            try:
                for i in range(20):
                    write_file(d, f"dir_{i:02d}/file_{i:02d}.txt", f"line {i} MATCH_{i}\n")
                r1 = h.run(["-j", "1", "-n", "MATCH_"], cwd=d)
                r4 = h.run(["-j", "4", "-n", "MATCH_"], cwd=d)
                assert_rc(r1, 0, "-j 1")
                assert_rc(r4, 0, "-j 4")
                assert_eq(r1.lines(), r4.lines(), "-j 1 vs -j 4")
                assert_eq(len(r1.lines()), 20, "all 20 files matched")
            finally:
                shutil.rmtree(d, ignore_errors=True)

        h.test(cat, "parallel_j1_vs_j4_consistency", t_parallel_j1_vs_j4)

        def t_cli_compat_and_errors() -> None:
            for flag in ("-h", "--help", "-V", "--version"):
                res = h.run([flag], cwd=root)
                assert_rc(res, 0, flag)
                assert_true(len(res.stdout) > 0, f"{flag} empty stdout")
            # Ripgrep/bgrep compat flags accepted cleanly
            res_compat = h.run(
                ["--no-config", "--auto-hybrid-regex", "--engine", "auto", "--colors", "match:fg:red", "-l", "HIT", "top.txt"],
                cwd=root,
            )
            assert_raw_lines(res_compat, ["top.txt"], "compat flags")
            # Error cases exit 2
            for label, argv in [
                ("unknown flag", ["--definitely-bogus-flag", "HIT"]),
                ("invalid --colors", ["--colors", "bogus:fg:red", "HIT", "top.txt"]),
                ("invalid --sort", ["--sort", "bogus", "HIT"]),
            ]:
                assert_error(h.run(argv, cwd=root), 2, label)

        h.test(cat, "cli_compat_and_error_matrix", t_cli_compat_and_errors)

        def t_stream_large_file_j1_parity() -> None:
            d = mk_temp_dir("crg_stream_j1_")
            try:
                # >600 KiB text file with UTF-8 BOM and a >280 KiB single line (exceeds 256 KiB stream buf)
                lines = [b"alpha beta HIT one\n", b"plain filler line 1234567890\n"] * 6000
                long_line = b"X" * (280 * 1024) + b" HIT longline\n"
                lines.insert(1500, long_line)
                lines.append(b"trailing no newline HIT")
                bom_data = b"\xef\xbb\xbf" + b"".join(lines)
                big_p = os.path.join(d, "big_bom.txt")
                with open(big_p, "wb") as f:
                    f.write(bom_data)

                # Byte-for-byte parity between 256 KiB streaming (-j1) and explicit --mmap (-j1 --mmap)
                for flags in (
                    [],
                    ["-n"],
                    ["-b"],
                    ["-c"],
                    ["--count-matches"],
                    ["-l"],
                    ["--files-without-match"],
                    ["-q"],
                    ["-v"],
                    ["-c", "--include-zero"],
                ):
                    for pat in ("HIT", "NEVER_MATCHES_XYZ"):
                        r_stream = h.run(["-j1", *flags, pat, big_p], cwd=d)
                        r_mmap = h.run(["-j1", "--mmap", *flags, pat, big_p], cwd=d)
                        assert_eq(r_stream.rc, r_mmap.rc, f"rc {flags} {pat}")
                        assert_eq(r_stream.stdout, r_mmap.stdout, f"stdout {flags} {pat}")

                # Late NUL byte past 300 KiB (explicit vs implicit directory walk)
                late_nul_p = os.path.join(d, "late_nul.dat")
                with open(late_nul_p, "wb") as f:
                    f.write(b"first HIT line\n" + (b"filler line 0123456789abcdef\n" * 12000) + b"bin\x00tail HIT\n")
                for flags in ([], ["-c"], ["-l"]):
                    r_s = h.run(["-j1", *flags, "HIT", late_nul_p], cwd=d)
                    r_m = h.run(["-j1", "--mmap", *flags, "HIT", late_nul_p], cwd=d)
                    assert_eq(r_s.rc, r_m.rc, f"late_nul explicit rc {flags}")
                    assert_eq(r_s.stdout, r_m.stdout, f"late_nul explicit stdout {flags}")
                # Implicit directory walk with late NUL
                sub = os.path.join(d, "sub")
                os.makedirs(sub)
                shutil.copyfile(late_nul_p, os.path.join(sub, "late_nul.dat"))
                for flags in ([], ["-c"], ["-l"]):
                    r_s = h.run(["-j1", *flags, "HIT", sub], cwd=d)
                    r_m = h.run(["-j1", "--mmap", *flags, "HIT", sub], cwd=d)
                    assert_eq(r_s.rc, r_m.rc, f"late_nul implicit rc {flags}")
                    assert_eq(r_s.stdout, r_m.stdout, f"late_nul implicit stdout {flags}")
            finally:
                shutil.rmtree(d, ignore_errors=True)

        h.test(cat, "stream_large_file_j1_parity", t_stream_large_file_j1_parity)
    finally:
        shutil.rmtree(root, ignore_errors=True)


# ---------------------------------------------------------------------------
# Suite 9: Live Differential Parity vs rg & bgrep (10 tests)
# ---------------------------------------------------------------------------

def suite_rg_bgrep_parity(h: Harness) -> None:
    cat = "rg_bgrep_parity"
    if not h.rg and not h.bgrep:
        return

    root = mk_temp_dir("crg_par_diff_")
    try:
        run_git(root, "init", "-q")
        write_file(root, ".gitignore", "ignored.txt\nbuild/\n*.log\n")
        write_file(root, ".rgignore", "rg_ignored.txt\n")
        write_file(
            root,
            "src/main.c",
            "#include <stdio.h>\n"
            "// TODO: optimize hot loop\n"
            "int main(void) {\n"
            "    int foo = 42;\n"
            "    int foobar = 99;\n"
            '    printf("Hello World %d\\n", foo);\n'
            "    return 0;\n"
            "}\n",
        )
        write_file(
            root,
            "src/util.rs",
            "pub fn parse_args(input: &str) -> bool {\n"
            "    // TODO: handle unicode\n"
            "    let alpha = 1;\n"
            "    let beta = 2;\n"
            "    let gamma = alpha + beta;\n"
            "    gamma > 0\n"
            "}\n",
        )
        write_file(
            root,
            "src/nested/app.py",
            "def greet(name):\n"
            "    return f'hello {name}'\n",
        )
        write_file(
            root,
            "notes.md",
            "# Notes\n"
            "Line one\n"
            "Line two target_word here\n"
            "Line three\n"
            "Line four\n"
            "Line five\n"
            "Line six target_word again\n"
            "Line seven\n",
        )
        write_file(root, "ignored.txt", "TODO: gitignored\n")
        write_file(root, "rg_ignored.txt", "TODO: rgignored\n")
        write_file(root, ".hidden.txt", "TODO: hidden\n")
        write_file(root, "build/out.c", "TODO: build\n")
        write_file(root, "debug.log", "TODO: log\n")
        write_file(root, "binary.bin", b"HDR\x00TODO: binary\n")

        def assert_parity(args: list[str], *, ordered: bool = False, check_bgrep: bool = True) -> None:
            rc = h.run(args, cwd=root)
            c_out = rc.raw_lines() if ordered else rc.lines()
            if h.rg:
                rr = h.run(args, cwd=root, bin_path=h.rg)
                r_out = rr.raw_lines() if ordered else rr.lines()
                assert_eq((rc.rc, c_out), (rr.rc, r_out), f"crg vs rg ({args})")
            if check_bgrep and h.bgrep:
                rb = h.run(args, cwd=root, bin_path=h.bgrep)
                b_out = rb.raw_lines() if ordered else rb.lines()
                assert_eq((rc.rc, c_out), (rb.rc, b_out), f"crg vs bgrep ({args})")

        h.test(
            cat,
            "parity_literal_implicit_and_dot",
            lambda: (
                assert_parity(["--no-heading", "-n", "TODO"]),
                assert_parity(["--no-heading", "-n", "TODO", "."]),
            ),
        )

        h.test(
            cat,
            "parity_case_i_S_and_word_w",
            lambda: (
                assert_parity(["-i", "-l", "hello"]),
                assert_parity(["-S", "-l", "hello"]),
                assert_parity(["-S", "-l", "Hello"]),
                assert_parity(["--no-heading", "-n", "-w", "foo", "."]),
            ),
        )

        h.test(
            cat,
            "parity_teddy_alt_and_regex_prefilter",
            lambda: (
                assert_parity(["--no-heading", "-n", "alpha|beta|gamma", "."]),
                assert_parity(["--no-heading", "-n", r"fn\s+[a-z_]+", "."]),
            ),
        )

        h.test(
            cat,
            "parity_count_and_files_with_matches",
            lambda: (
                assert_parity(["-c", "TODO", "."]),
                assert_parity(["-c", "--include-zero", "TODO"]),
                assert_parity(["-l", "TODO", "."]),
            ),
        )

        h.test(
            cat,
            "parity_context_C1",
            lambda: assert_parity(["-n", "-C", "1", "target_word", "notes.md"], ordered=True),
        )

        h.test(
            cat,
            "parity_vimgrep",
            lambda: assert_parity(["--vimgrep", "target_word", "notes.md"], ordered=True),
        )

        h.test(
            cat,
            "parity_files_and_sort_path",
            lambda: (
                assert_parity(["--files", "."]),
                assert_parity(["--files", "--sort", "path"], ordered=True),
            ),
        )

        h.test(
            cat,
            "parity_types_and_globs",
            lambda: (
                assert_parity(["-t", "rust", "-l", "TODO"]),
                assert_parity(["-T", "c", "-l", "TODO"]),
                assert_parity(["-g", "*.c", "-l", "TODO"]),
                assert_parity(["-g", "!*.rs", "-l", "TODO"]),
            ),
        )

        h.test(
            cat,
            "parity_unrestricted_uu",
            lambda: assert_parity(["-uu", "-l", "TODO", "."]),
        )

        h.test(
            cat,
            "parity_path_sep_and_trim",
            lambda: (
                assert_parity(["--path-separator", "\\", "-l", "TODO", "."]),
                assert_parity(["--trim", "--column", "-n", "TODO", "src/util.rs"], ordered=True),
            ),
        )
    finally:
        shutil.rmtree(root, ignore_errors=True)


# ---------------------------------------------------------------------------
# Suite 10: Parallel Huge-File Bounded Ordered Ring Flush (>4.5 MiB)
# ---------------------------------------------------------------------------

def suite_huge_ring_flush(h: Harness) -> None:
    cat = "huge_ring_flush"
    root = mk_temp_dir("crg_huge_ring_")
    try:
        # 5.0 MiB high-match-density file (~70k lines, ~46k matching backref lines)
        huge_path = os.path.join(root, "dense_5m.txt")
        line_hit = b"alpha beta gamma delta epsilon alpha omega lambda sigma theta zeta\n"
        line_miss = b"one two three four five six seven eight nine ten eleven twelve\n"
        buf = bytearray()
        i = 0
        target = 5 * 1024 * 1024
        while len(buf) < target:
            tag = f"{i:06d} ".encode("ascii")
            buf.extend(tag)
            buf.extend(line_hit if (i % 3) != 0 else line_miss)
            i += 1
        with open(huge_path, "wb") as fp:
            fp.write(buf)

        # 4.6 MiB file with UTF-8 BOM + a 190 KiB single line crossing slice boundaries
        bom_path = os.path.join(root, "bom_longline.txt")
        with open(bom_path, "wb") as fp:
            fp.write(b"\xef\xbb\xbf")
            fp.write(b"firstline match_word foo match_word\n")
            fp.write(b"x" * (2 * 1024 * 1024) + b"\n")
            fp.write(b"long_start " + b"z" * (190 * 1024) + b" repeat_tok mid repeat_tok\n")
            filler = b"normal filler line without repeats here 1234567890\n"
            for k in range(50000):
                if k % 5000 == 0:
                    fp.write(f"row_{k} word_{k} middle word_{k}\n".encode("ascii"))
                else:
                    fp.write(filler)

        def t_dense_pcre2_order_and_line_numbers() -> None:
            pat = r"\b([a-z]{4,})\b.*\b\1\b"
            for flags in (
                ["-P"],
                ["-n", "-P"],
                ["-n", "-b", "-P"],
                ["-c", "-P"],
                ["-l", "-P"],
            ):
                r1 = h.run(["-j1"] + flags + [pat, huge_path], cwd=root)
                rp = h.run(flags + [pat, huge_path], cwd=root)
                assert_rc(r1, 0, f"-j1 {flags}")
                assert_rc(rp, 0, f"parallel {flags}")
                assert_eq(rp.stdout, r1.stdout, f"exact parity {flags}")

        h.test(cat, "dense_pcre2_exact_order_and_linenos", t_dense_pcre2_order_and_line_numbers)

        def t_bom_and_long_crossing_line() -> None:
            pat = r"\b([a-z]{4,}_[a-z0-9]+)\b.*\b\1\b"
            for flags in (["-P"], ["-n", "-P"]):
                r1 = h.run(["-j1"] + flags + [pat, bom_path], cwd=root)
                rp = h.run(flags + [pat, bom_path], cwd=root)
                assert_rc(r1, 0, f"-j1 bom {flags}")
                assert_rc(rp, 0, f"parallel bom {flags}")
                assert_eq(rp.stdout, r1.stdout, f"bom+longline parity {flags}")

        h.test(cat, "bom_and_long_crossing_line_parity", t_bom_and_long_crossing_line)

        def t_epipe_early_close_no_hang() -> None:
            proc = subprocess.Popen(
                [h.crg, "-j", "8", "-n", "-P", r"\b([a-z]{4,})\b.*\b\1\b", huge_path],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=root,
            )
            assert proc.stdout is not None
            _ = proc.stdout.read(64)
            proc.stdout.close()
            try:
                proc.communicate(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                raise AssertionError("crg hung on EPIPE early close in 16-slot ring flush")

        h.test(cat, "epipe_early_close_no_hang", t_epipe_early_close_no_hang)
    finally:
        shutil.rmtree(root, ignore_errors=True)


# ---------------------------------------------------------------------------
# Suite 11: Opt-In Compact Trigram Cache (--cache / CRG_CACHE)
# ---------------------------------------------------------------------------

def suite_trigram_cache(h: Harness) -> None:
    cat = "trigram_cache"
    root = mk_temp_dir("crg_cache_src_")
    cdir = mk_temp_dir("crg_cache_dir_")
    try:
        os.makedirs(os.path.join(root, ".git"), exist_ok=True)
        write_file(root, "a.rs", "fn unique_handler_alpha() { return PageAllocator; }\n")
        write_file(root, "sub/b.rs", "fn unique_handler_beta() { let x = ArenaAllocator; }\n")
        write_file(root, "sub/deep/c.txt", "mixed CaseToken_One and gamma_branch_tok here\n")
        write_file(root, "ignored_dir/secret.txt", "PageAllocator inside ignored_dir\n")
        write_file(root, ".gitignore", "ignored_dir/\n")

        cenv = {"CRG_CACHE_DIR": cdir}

        def t_cold_build_and_warm_queries() -> None:
            # Cold build
            r_cold = h.run(["--cache", "--sort", "path", "PageAllocator", root], env=cenv)
            r_raw = h.run(["--sort", "path", "PageAllocator", root], env=cenv)
            assert_rc(r_cold, 0, "cold build")
            assert_eq(r_cold.raw_lines(), r_raw.raw_lines(), "cold build vs unindexed")
            idx_files = [f for f in os.listdir(cdir) if f.endswith(".crgidx")]
            assert_true(len(idx_files) == 1, f"expected 1 index file in CRG_CACHE_DIR, got {idx_files}")

            # Warm hit: literal, -i, alternation, regex, -P, -l, -c, zero-match
            cases = [
                (["--sort", "path", "ArenaAllocator", root], 0),
                (["--sort", "path", "-i", "casetoken_one", root], 0),
                (["--sort", "path", "PageAllocator|ArenaAllocator|gamma_branch_tok", root], 0),
                (["--sort", "path", r"fn\s+unique_handler_\w+\(", root], 0),
                (["--sort", "path", "-P", r"fn\s+unique_handler_(alpha|beta)\(", root], 0),
                (["--sort", "path", "-l", "unique_handler_", root], 0),
                (["--sort", "path", "-c", "unique_handler_", root], 0),
                (["--sort", "path", "definitely_absent_trigram_xyz", root], 1),
                # Fallback cases (<3 byte literal, -v invert-match)
                (["--sort", "path", "fn", root], 0),
                (["--sort", "path", "-v", "PageAllocator", root], 0),
            ]
            for args, exp_rc in cases:
                rc_c = h.run(["--cache"] + args, env=cenv)
                rc_u = h.run(args, env=cenv)
                assert_rc(rc_c, exp_rc, f"--cache {args}")
                assert_eq(rc_c.raw_lines(), rc_u.raw_lines(), f"parity {args}")

        h.test(cat, "cold_warm_lit_ci_alt_regex_pcre2_l_c_fallback", t_cold_build_and_warm_queries)

        def t_freshness_edit_create_delete_gitignore() -> None:
            # Ensure index is warm first
            r0 = h.run(["--cache", "PageAllocator", root], env=cenv)
            assert_rc(r0, 0, "warm before mutations")

            # 1. Edit existing file (replace PageAllocator -> EditedToken_XYZ)
            time.sleep(0.02)
            write_file(root, "a.rs", "fn unique_handler_alpha() { return EditedToken_XYZ; }\n")
            assert_rc(h.run(["--cache", "PageAllocator", root], env=cenv), 1, "old token gone after edit")
            r_ed = h.run(["--cache", "EditedToken_XYZ", root], env=cenv)
            assert_rc(r_ed, 0, "new token found after edit")
            assert_eq(len(r_ed.raw_lines()), 1, "edited file matched once")

            # 2. Create new file in brand-new nested directory
            write_file(root, "sub/newdir/created.txt", "FreshCreatedToken_999\n")
            r_new = h.run(["--cache", "FreshCreatedToken_999", root], env=cenv)
            assert_rc(r_new, 0, "newly created file found")
            assert_eq(len(r_new.raw_lines()), 1, "created file matched once")

            # 3. Delete file
            os.remove(os.path.join(root, "sub/b.rs"))
            assert_rc(h.run(["--cache", "ArenaAllocator", root], env=cenv), 1, "deleted file skipped")

            # 4. Update .gitignore to un-ignore ignored_dir/
            time.sleep(0.02)
            write_file(root, ".gitignore", "")
            r_ign = h.run(["--cache", "PageAllocator", root], env=cenv)
            assert_rc(r_ign, 0, "un-ignored file found after .gitignore edit")
            assert_true(any("secret.txt" in ln for ln in r_ign.raw_lines()), "secret.txt matched")

        h.test(cat, "freshness_edit_create_delete_gitignore", t_freshness_edit_create_delete_gitignore)

        def t_corrupt_cache_and_env_precedence() -> None:
            # Corrupt every cache file in cdir (bad header + truncated)
            for fn in os.listdir(cdir):
                p = os.path.join(cdir, fn)
                if os.path.isfile(p):
                    with open(p, "wb") as fp:
                        fp.write(b"NOT_A_VALID_CRGIDX_FILE")
            r_rec = h.run(["--cache", "EditedToken_XYZ", root], env=cenv)
            assert_rc(r_rec, 0, "graceful recovery from corrupt cache")
            assert_eq(len(r_rec.raw_lines()), 1, "exact match after corrupt recovery")

            # CRG_CACHE=1 enables cache; --no-cache overrides CRG_CACHE=1; CRG_NO_CACHE=1 disables
            cdir2 = mk_temp_dir("crg_cache_env_")
            try:
                r_nc = h.run(
                    ["--no-cache", "EditedToken_XYZ", root],
                    env={"CRG_CACHE": "1", "CRG_CACHE_DIR": cdir2},
                )
                assert_rc(r_nc, 0, "--no-cache overrides CRG_CACHE=1")
                assert_eq(os.listdir(cdir2), [], "--no-cache must not create index file")

                r_env_dis = h.run(
                    ["EditedToken_XYZ", root],
                    env={"CRG_CACHE": "1", "CRG_NO_CACHE": "1", "CRG_CACHE_DIR": cdir2},
                )
                assert_rc(r_env_dis, 0, "CRG_NO_CACHE=1 disables CRG_CACHE=1")
                assert_eq(os.listdir(cdir2), [], "CRG_NO_CACHE=1 must not create index file")

                r_env_on = h.run(
                    ["EditedToken_XYZ", root],
                    env={"CRG_CACHE": "1", "CRG_CACHE_DIR": cdir2},
                )
                assert_rc(r_env_on, 0, "CRG_CACHE=1 builds index")
                assert_true(
                    any(f.endswith(".crgidx") for f in os.listdir(cdir2)),
                    "CRG_CACHE=1 should create index file in CRG_CACHE_DIR",
                )
            finally:
                shutil.rmtree(cdir2, ignore_errors=True)

        h.test(cat, "corrupt_recovery_and_env_flags", t_corrupt_cache_and_env_precedence)

        def t_cache_permissions_and_symlink_safety() -> None:
            sec_cdir = os.path.join(cdir, "sec_sub")
            senv = {"CRG_CACHE_DIR": sec_cdir}
            r0 = h.run(["--cache", "EditedToken_XYZ", root], env=senv)
            assert_rc(r0, 0, "cold build into fresh sec_sub")
            dmode = stat.S_IMODE(os.stat(sec_cdir).st_mode)
            assert_eq(dmode, 0o700, f"cache dir must be 0700, got {oct(dmode)}")
            idx_files = [f for f in os.listdir(sec_cdir) if f.endswith(".crgidx")]
            assert_eq(len(idx_files), 1, "one index file created")
            cpath = os.path.join(sec_cdir, idx_files[0])
            fmode = stat.S_IMODE(os.stat(cpath).st_mode)
            assert_eq(fmode, 0o600, f"cache file must be 0600, got {oct(fmode)}")

            # Replace cache file with a symlink to a decoy file; crg must refuse to follow it
            decoy = os.path.join(cdir, "decoy_target.txt")
            with open(decoy, "w", encoding="utf-8") as fp:
                fp.write("KEEP_UNMODIFIED")
            os.unlink(cpath)
            os.symlink(decoy, cpath)

            r1 = h.run(["--cache", "EditedToken_XYZ", root], env=senv)
            assert_rc(r1, 0, "rebuild cleanly over symlink at cache path")
            with open(decoy, "r", encoding="utf-8") as fp:
                assert_eq(fp.read(), "KEEP_UNMODIFIED", "symlink target must not be modified")
            assert_true(not os.path.islink(cpath), "symlink at cache path must be atomically replaced")

        h.test(cat, "permissions_and_symlink_safety", t_cache_permissions_and_symlink_safety)

        def t_cache_dir_edge_cases() -> None:
            # 1. CRG_CACHE_DIR pointing to an existing regular file must fall back cleanly
            file_cdir = os.path.join(cdir, "not_a_dir_file")
            with open(file_cdir, "w", encoding="utf-8") as fp:
                fp.write("KEEP_FILE")
            r_file = h.run(["--cache", "EditedToken_XYZ", root], env={"CRG_CACHE_DIR": file_cdir})
            assert_rc(r_file, 0, "CRG_CACHE_DIR=regular_file falls back cleanly")
            assert_true(b"EditedToken_XYZ" in r_file.stdout, "fallback search finds match")
            with open(file_cdir, "r", encoding="utf-8") as fp:
                assert_eq(fp.read(), "KEEP_FILE", "regular file at CRG_CACHE_DIR untouched")

            # 2. CRG_CACHE_DIR pointing to a symlink directory must refuse symlink and fall back
            real_target = os.path.join(cdir, "real_sym_target")
            os.makedirs(real_target, exist_ok=True)
            sym_cdir = os.path.join(cdir, "sym_cache_dir")
            os.symlink(real_target, sym_cdir)
            r_sym = h.run(["--cache", "EditedToken_XYZ", root], env={"CRG_CACHE_DIR": sym_cdir})
            assert_rc(r_sym, 0, "CRG_CACHE_DIR=symlink_dir falls back cleanly")
            assert_true(b"EditedToken_XYZ" in r_sym.stdout, "symlink fallback search finds match")
            assert_eq(os.listdir(real_target), [], "symlink target dir must receive no cache files")

            # 3. CRG_CACHE_DIR longer than PATH_MAX must fall back cleanly without crash
            long_cdir = os.path.join(cdir, "a" * 5000)
            r_long = h.run(["--cache", "EditedToken_XYZ", root], env={"CRG_CACHE_DIR": long_cdir})
            assert_rc(r_long, 0, "CRG_CACHE_DIR > PATH_MAX falls back cleanly")
            assert_true(b"EditedToken_XYZ" in r_long.stdout, "long-path fallback search finds match")

        h.test(cat, "cache_dir_edge_cases", t_cache_dir_edge_cases)
    finally:
        shutil.rmtree(root, ignore_errors=True)
        shutil.rmtree(cdir, ignore_errors=True)


def suite_round5_upstream_regressions(h: Harness) -> None:
    cat = "round5_upstream"
    root = tempfile.mkdtemp(prefix="crg_round5_")
    try:
        # 1. BurntSushi/ripgrep#3108: --files-without-match exit status (normal, -q, -v, -U, binary)
        d3108 = os.path.join(root, "r3108")
        os.makedirs(d3108, exist_ok=True)
        with open(os.path.join(d3108, "a.txt"), "w", encoding="utf-8") as fp:
            fp.write("needle here\n")
        with open(os.path.join(d3108, "b.txt"), "w", encoding="utf-8") as fp:
            fp.write("another needle\n")

        def t_files_without_match_exit_codes() -> None:
            # All files match -> 0 files without match -> MUST exit 1 (both normal and -q, -U, -v, --stats)!
            for extra in ([], ["-q"], ["-U"], ["--stats"], ["-q", "--stats"]):
                r = h.run(["--files-without-match", *extra, "needle", d3108])
                assert_rc(r, 1, f"all match {extra} must exit 1")
            # Binary file matching pattern with --binary --files-without-match -> exit 1
            bin_dir = os.path.join(root, "r3108_bin")
            os.makedirs(bin_dir, exist_ok=True)
            with open(os.path.join(bin_dir, "m.bin"), "wb") as fp:
                fp.write(b"needle\x00tail\n")
            rb = h.run(["--binary", "--files-without-match", "needle", bin_dir])
            assert_rc(rb, 1, "binary all match must exit 1")
            rbq = h.run(["-q", "--binary", "--files-without-match", "needle", bin_dir])
            assert_rc(rbq, 1, "quiet binary all match must exit 1")

            # Add one file that does NOT match -> MUST exit 0 (both normal and -q)!
            with open(os.path.join(d3108, "c.txt"), "w", encoding="utf-8") as fp:
                fp.write("nothing matching\n")
            r_some = h.run(["--files-without-match", "needle", d3108])
            assert_rc(r_some, 0, "one non-matching file exits 0")
            assert_true(b"c.txt" in r_some.stdout and b"a.txt" not in r_some.stdout,
                        f"expected only c.txt, got {r_some.stdout!r}")
            r_some_q = h.run(["-q", "--files-without-match", "needle", d3108])
            assert_rc(r_some_q, 0, "quiet with one non-matching file exits 0")
            assert_eq(r_some_q.stdout, b"", "quiet emits no stdout")
            r_some_u = h.run(["-U", "--files-without-match", "needle", d3108])
            assert_rc(r_some_u, 0, "multiline with one non-matching file exits 0")

        h.test(cat, "ripgrep_3108_files_without_match_exit_code", t_files_without_match_exit_codes)

        # 2. BurntSushi/ripgrep#2552: -L must NOT emit ENOENT on ignored broken symlinks
        d2552 = os.path.join(root, "r2552")
        os.makedirs(os.path.join(d2552, ".git"), exist_ok=True)
        with open(os.path.join(d2552, ".gitignore"), "w", encoding="utf-8") as fp:
            fp.write("ignored_broken.lnk\n")
        with open(os.path.join(d2552, "real.txt"), "w", encoding="utf-8") as fp:
            fp.write("hello world\n")
        os.symlink("/nonexistent/target/does/not/exist", os.path.join(d2552, "ignored_broken.lnk"))
        os.symlink("/nonexistent/target/glob_excluded", os.path.join(d2552, "glob_broken.lnk"))

        def t_follow_ignored_broken_symlinks() -> None:
            r = h.run(["-L", "-g", "!glob_broken.lnk", "hello", d2552])
            assert_rc(r, 0, "follow with ignored broken symlinks finds real.txt")
            assert_true(b"real.txt" in r.stdout or b"hello world" in r.stdout,
                        f"missing match: {r.stdout!r}")
            assert_eq(r.stderr, b"", f"ignored broken symlinks must not emit stderr: {r.stderr!r}")

        h.test(cat, "ripgrep_2552_follow_ignored_broken_symlinks", t_follow_ignored_broken_symlinks)
    finally:
        shutil.rmtree(root, ignore_errors=True)


def suite_wishlist_features(h: Harness) -> None:
    cat = "wishlist_features"
    root = tempfile.mkdtemp(prefix="crg_wishlist_")
    cdir = tempfile.mkdtemp(prefix="crg_wishlist_cache_")
    try:
        # 1. --and (repeatable file-level boolean AND, incl. -l, -c, -n, --json, --cache)
        d_and = os.path.join(root, "and_dir")
        os.makedirs(d_and, exist_ok=True)
        with open(os.path.join(d_and, "both.txt"), "w", encoding="utf-8") as fp:
            fp.write("line1: alpha_tok\nline2: beta_tok\nline3: gamma_tok\n")
        with open(os.path.join(d_and, "two.txt"), "w", encoding="utf-8") as fp:
            fp.write("line1: alpha_tok\nline2: beta_tok\n")
        with open(os.path.join(d_and, "one.txt"), "w", encoding="utf-8") as fp:
            fp.write("line1: alpha_tok only\n")
        with open(os.path.join(d_and, "big_both.txt"), "w", encoding="utf-8") as fp:
            fp.write("alpha_tok start\n" + ("padding_line_for_large_file\n" * 12000) + "beta_tok end\n")
        with open(os.path.join(d_and, "big_one.txt"), "w", encoding="utf-8") as fp:
            fp.write("alpha_tok start\n" + ("padding_line_for_large_file\n" * 12000) + "no_other\n")

        def t_and_boolean() -> None:
            r = h.run(["-l", "--sort", "path", "alpha_tok", "--and", "beta_tok"], cwd=d_and)
            assert_lines(r, ["big_both.txt", "both.txt", "two.txt"], "2-way --and -l")

            r3 = h.run(["-l", "alpha_tok", "--and", "beta_tok", "--and", "gamma_tok"], cwd=d_and)
            assert_lines(r3, ["both.txt"], "3-way --and -l")

            rn = h.run(["-n", "alpha_tok", "--and", "beta_tok", "--and", "gamma_tok"], cwd=d_and)
            assert_lines(rn, ["both.txt:1:line1: alpha_tok"], "3-way --and -n output")

            rc = h.run(["-c", "--sort", "path", "alpha_tok", "--and", "gamma_tok"], cwd=d_and)
            assert_lines(rc, ["both.txt:1"], "--and -c")

            rjson = h.run(["--json", "alpha_tok", "--and", "gamma_tok"], cwd=d_and)
            assert_rc(rjson, 0, "--and --json")
            evts = [json.loads(line) for line in rjson.text().splitlines() if line.strip()]
            matches = [e for e in evts if e["type"] == "match"]
            assert_eq(len(matches), 1, "--and --json 1 match")
            assert_true(matches[0]["data"]["path"]["text"] == "both.txt", "--and --json path")

            # Case-insensitive & word-regexp inherited by --and
            rci = h.run(["-i", "-w", "-l", "ALPHA_TOK", "--and", "GAMMA_TOK"], cwd=d_and)
            assert_lines(rci, ["both.txt"], "--and inherits -i -w")

            # --files-without-match with --and
            rfwm = h.run(["--files-without-match", "--sort", "path", "alpha_tok", "--and", "gamma_tok"], cwd=d_and)
            assert_lines(rfwm, ["big_both.txt", "big_one.txt", "one.txt", "two.txt"], "--and --files-without-match")

            # Stdin with --and
            rs_hit = h.run(["alpha_tok", "--and", "beta_tok"], stdin_data=b"alpha_tok\nbeta_tok\n")
            assert_rc(rs_hit, 0, "--and stdin hit")
            assert_lines(rs_hit, ["alpha_tok"], "--and stdin output")
            rs_miss = h.run(["alpha_tok", "--and", "beta_tok"], stdin_data=b"alpha_tok only\n")
            assert_rc(rs_miss, 1, "--and stdin miss")

            # --cache cold + warm intersection with --and
            env_c = {"CRG_CACHE_DIR": cdir}
            rc1 = h.run(["--cache", "-l", "--sort", "path", "alpha_tok", "--and", "beta_tok", d_and], env=env_c)
            assert_rc(rc1, 0, "--cache --and cold")
            c1_names = [os.path.basename(x) for x in rc1.text().splitlines()]
            assert_eq(c1_names, ["big_both.txt", "both.txt", "two.txt"], "--cache --and cold names")

            rc2 = h.run(["--cache", "-l", "--sort", "path", "alpha_tok", "--and", "gamma_tok", d_and], env=env_c)
            assert_rc(rc2, 0, "--cache --and warm")
            c2_names = [os.path.basename(x) for x in rc2.text().splitlines()]
            assert_eq(c2_names, ["both.txt"], "--cache --and warm names")

        h.test(cat, "and_boolean_and_cache", t_and_boolean)

        # 2. --max-bytes (small read, streaming, mmap, parallel pread, stdin, suffixes)
        d_mb = os.path.join(root, "maxbytes_dir")
        os.makedirs(d_mb, exist_ok=True)
        small_f = os.path.join(d_mb, "small.txt")
        with open(small_f, "w", encoding="utf-8") as fp:
            fp.write("EARLY_HIT\n" + ("x" * 100) + "\nLATE_HIT\n")
        med_f = os.path.join(d_mb, "med.txt")
        with open(med_f, "w", encoding="utf-8") as fp:
            fp.write("MED_EARLY\n" + ("a" * 300000) + "\nMED_LATE\n")
        huge_f = os.path.join(d_mb, "huge.txt")
        with open(huge_f, "w", encoding="utf-8") as fp:
            fp.write(("h" * (1024 * 1024)) + "\nHUGE_EARLY\n" + ("h" * (3 * 1024 * 1024)) + "\nHUGE_LATE\n")

        def t_max_bytes() -> None:
            assert_rc(h.run(["--max-bytes", "32", "EARLY_HIT", small_f]), 0, "small early hit")
            assert_rc(h.run(["--max-bytes", "32", "LATE_HIT", small_f]), 1, "small late truncated")
            assert_rc(h.run(["--max-bytes", "0", "EARLY_HIT", small_f]), 1, "max-bytes 0")

            # Streaming path (> 256 KiB) + --mmap + --no-mmap
            for mode in ([], ["--mmap"], ["--no-mmap"]):
                assert_rc(h.run([*mode, "--max-bytes", "1K", "MED_EARLY", med_f]), 0, f"med early {mode}")
                assert_rc(h.run([*mode, "--max-bytes", "1K", "MED_LATE", med_f]), 1, f"med late {mode}")
                assert_rc(h.run([*mode, "--max-bytes", "1M", "MED_LATE", med_f]), 0, f"med 1M late {mode}")

            # Parallel pread path (>= 4 MiB)
            assert_rc(h.run(["-j", "4", "--max-bytes", "4M", "HUGE_EARLY", huge_f]), 0, "huge 4M early")
            assert_rc(h.run(["-j", "4", "--max-bytes", "4M", "HUGE_LATE", huge_f]), 1, "huge 4M late truncated")
            assert_rc(h.run(["-j", "4", "--max-bytes", "5M", "HUGE_LATE", huge_f]), 0, "huge 5M late")

            # Stdin
            assert_rc(h.run(["--max-bytes", "16", "FIRST"], stdin_data=b"FIRST\n" + b"z" * 100 + b"\nSECOND\n"), 0, "stdin early")
            assert_rc(h.run(["--max-bytes", "16", "SECOND"], stdin_data=b"FIRST\n" + b"z" * 100 + b"\nSECOND\n"), 1, "stdin late")

            # Validation errors
            assert_error(h.run(["--max-bytes", "2k", "x", small_f]), 2, "lowercase k rejected")
            assert_error(h.run(["--max-bytes", "notanum", "x", small_f]), 2, "non-numeric rejected")

        h.test(cat, "max_bytes_all_io_paths", t_max_bytes)

        # 3. --in / --in0
        d_in = os.path.join(root, "in_dir")
        os.makedirs(os.path.join(d_in, "sub"), exist_ok=True)
        with open(os.path.join(d_in, "a.txt"), "w", encoding="utf-8") as fp:
            fp.write("target_word in a\n")
        with open(os.path.join(d_in, "b.txt"), "w", encoding="utf-8") as fp:
            fp.write("target_word in b\n")
        with open(os.path.join(d_in, "c.txt"), "w", encoding="utf-8") as fp:
            fp.write("target_word in c\n")
        with open(os.path.join(d_in, "sub", "d.txt"), "w", encoding="utf-8") as fp:
            fp.write("target_word in sub/d\n")
        space_name = "with space.txt"
        with open(os.path.join(d_in, space_name), "w", encoding="utf-8") as fp:
            fp.write("target_word in space\n")

        list_nl = os.path.join(root, "list_nl.txt")
        with open(list_nl, "wb") as fp:
            fp.write(b"\r\na.txt\r\n\nsub\n\n")
        list_nl2 = os.path.join(root, "list_nl2.txt")
        with open(list_nl2, "w", encoding="utf-8") as fp:
            fp.write("b.txt\n")
        list_nul = os.path.join(root, "list_nul.bin")
        with open(list_nul, "wb") as fp:
            fp.write(b"a.txt\x00\x00with space.txt\x00")
        list_empty = os.path.join(root, "list_empty.txt")
        with open(list_empty, "w", encoding="utf-8") as fp:
            fp.write("\n\n")

        def t_in_and_in0() -> None:
            r1 = h.run(["-l", "--sort", "path", "target_word", "--in", list_nl], cwd=d_in)
            assert_lines(r1, ["a.txt", "sub/d.txt"], "--in skips empty lines and searches dirs")

            r_rep = h.run(["-l", "--sort", "path", "target_word", "--in", list_nl, "--in", list_nl2], cwd=d_in)
            assert_lines(r_rep, ["a.txt", "b.txt", "sub/d.txt"], "repeatable --in")

            r_stdin = h.run(["-l", "--sort", "path", "target_word", "--in", "-"], cwd=d_in, stdin_data=b"b.txt\n\nc.txt\n")
            assert_lines(r_stdin, ["b.txt", "c.txt"], "--in - from stdin")

            r_nul = h.run(["-l", "--sort", "path", "target_word", "--in0", list_nul], cwd=d_in)
            assert_lines(r_nul, ["a.txt", "with space.txt"], "--in0 NUL-delimited")

            r_nul_stdin = h.run(["-l", "--sort", "path", "target_word", "--in0", "-"], cwd=d_in, stdin_data=b"c.txt\x00with space.txt\x00")
            assert_lines(r_nul_stdin, ["c.txt", "with space.txt"], "--in0 - from stdin")

            # Empty --in must NOT fall back to "."
            r_empty = h.run(["-l", "target_word", "--in", list_empty], cwd=d_in)
            assert_rc(r_empty, 1, "empty --in searches 0 files and exits 1")
            assert_eq(r_empty.stdout, b"", "empty --in prints nothing")

            assert_error(h.run(["target_word", "--in", os.path.join(root, "no_such_list")], cwd=d_in), 2, "missing --in file")

        h.test(cat, "in_and_in0_path_lists", t_in_and_in0)

        # 4. Centered match excerpts (--excerpt / --excerpt=N / -M N --excerpt)
        d_ex = os.path.join(root, "excerpt_dir")
        os.makedirs(d_ex, exist_ok=True)
        ex_f = os.path.join(d_ex, "long.txt")
        long_mid = ("L" * 100) + "CENTER_MATCH" + ("R" * 100)
        long_start = "START_MATCH" + ("S" * 150)
        long_end = ("E" * 150) + "END_MATCH"
        short_line = "short CENTER_MATCH line"
        utf8_line = ("é" * 40) + "UTF8_HIT" + ("é" * 40)
        with open(ex_f, "w", encoding="utf-8") as fp:
            fp.write(f"{long_mid}\n{long_start}\n{long_end}\n{short_line}\n{utf8_line}\n")

        def t_centered_excerpt() -> None:
            r_mid = h.run(["--excerpt=32", "CENTER_MATCH", ex_f])
            assert_rc(r_mid, 0, "--excerpt=32")
            lines = r_mid.text().splitlines()
            assert_eq(len(lines), 2, "2 lines matching CENTER_MATCH")
            assert_true(lines[0].startswith("...") and lines[0].endswith("...") and "CENTER_MATCH" in lines[0],
                        f"expected centered ellipsis around CENTER_MATCH, got: {lines[0]!r}")
            assert_eq(lines[1], short_line, "short line unchanged under --excerpt")

            r_start = h.run(["-M", "32", "--excerpt", "START_MATCH", ex_f])
            assert_rc(r_start, 0, "-M 32 --excerpt start")
            s0 = r_start.text().splitlines()[0]
            assert_true(s0.startswith("START_MATCH") and s0.endswith("..."), f"start excerpt: {s0!r}")

            r_end = h.run(["-M", "32", "--excerpt", "END_MATCH", ex_f])
            assert_rc(r_end, 0, "-M 32 --excerpt end")
            e0 = r_end.text().splitlines()[0]
            assert_true(e0.startswith("...") and e0.endswith("END_MATCH"), f"end excerpt: {e0!r}")

            # Valid UTF-8 boundary snapping
            r_u8 = h.run(["--excerpt=25", "UTF8_HIT", ex_f])
            assert_rc(r_u8, 0, "--excerpt UTF-8")
            u8_str = r_u8.stdout.decode("utf-8")
            assert_true("UTF8_HIT" in u8_str and u8_str.startswith("..."), f"utf8 excerpt: {u8_str!r}")

            # ANSI color inside excerpt
            r_col = h.run(["--excerpt=32", "--color=always", "CENTER_MATCH", ex_f])
            assert_rc(r_col, 0, "--excerpt color")
            assert_true(b"\x1b[1;31mCENTER_MATCH\x1b[0m" in r_col.stdout, "color highlight inside excerpt")

        h.test(cat, "centered_excerpt", t_centered_excerpt)

        # 5. -z / --search-zip (.gz stored/fixed/dynamic, multi-member, stdin, --max-bytes, bomb, optional .zst)
        d_zip = os.path.join(root, "zip_dir")
        os.makedirs(d_zip, exist_ok=True)
        with open(os.path.join(d_zip, "plain.txt"), "w", encoding="utf-8") as fp:
            fp.write("zip_needle in plain\n")
        with open(os.path.join(d_zip, "stored.txt.gz"), "wb") as fp:
            fp.write(gzip.compress(b"zip_needle in stored\nother_and_tok\n", compresslevel=0))
        with open(os.path.join(d_zip, "dynamic.txt.gz"), "wb") as fp:
            payload = "".join(f"row {i}: alpha beta gamma delta zip_needle_{i}\n" for i in range(60)).encode()
            fp.write(gzip.compress(payload, compresslevel=9))
        with open(os.path.join(d_zip, "multi.txt.gz"), "wb") as fp:
            fp.write(gzip.compress(b"member1 first\n") + gzip.compress(b"member2 zip_needle\n"))

        bad_gz = os.path.join(root, "bad.gz")
        with open(bad_gz, "wb") as fp:
            fp.write(gzip.compress(b"hello world\n")[:-5])

        bomb_gz = os.path.join(root, "bomb.gz")
        with open(bomb_gz, "wb") as fp:
            # 4 MiB of zeros compresses to ~4 KiB (~1000x ratio > 256x bomb guard once > 1 MiB)
            fp.write(gzip.compress(b"\x00" * (4 * 1024 * 1024), compresslevel=9))

        def t_search_zip() -> None:
            r = h.run(["-z", "-l", "--sort", "path", "zip_needle"], cwd=d_zip)
            assert_lines(r, ["dynamic.txt.gz", "multi.txt.gz", "plain.txt", "stored.txt.gz"], "-z finds plain + all .gz")

            # Without -z, .gz files are binary and skipped in recursive walk
            r_no_z = h.run(["-l", "zip_needle"], cwd=d_zip)
            assert_lines(r_no_z, ["plain.txt"], "without -z only plain.txt matches")

            # -z with --and
            r_zand = h.run(["-z", "-l", "zip_needle", "--and", "other_and_tok"], cwd=d_zip)
            assert_lines(r_zand, ["stored.txt.gz"], "-z + --and")

            # -z with --max-bytes (caps decompressed output cleanly!)
            r_zmb_hit = h.run(["-z", "--max-bytes", "80", "zip_needle_0", os.path.join(d_zip, "dynamic.txt.gz")])
            assert_rc(r_zmb_hit, 0, "-z --max-bytes early hit")
            r_zmb_miss = h.run(["-z", "--max-bytes", "80", "zip_needle_50", os.path.join(d_zip, "dynamic.txt.gz")])
            assert_rc(r_zmb_miss, 1, "-z --max-bytes late truncated")

            # -z on stdin
            gz_stdin = gzip.compress(b"alpha\nstdin_zip_hit\nomega\n")
            r_zs = h.run(["-z", "stdin_zip_hit"], stdin_data=gz_stdin)
            assert_rc(r_zs, 0, "-z stdin")
            assert_lines(r_zs, ["stdin_zip_hit"], "-z stdin output")

            # Corrupt/truncated .gz reports error cleanly
            r_bad = h.run(["-z", "hello", bad_gz])
            assert_error(r_bad, 2, "truncated .gz returns exit 2 with error")

            # Gzip bomb aborted cleanly by expansion ratio protection
            r_bomb = h.run(["-z", "hello", bomb_gz])
            assert_error(r_bomb, 2, "gzip bomb rejected with exit 2")
            assert_true(b"zip-bomb" in r_bomb.stderr or b"limit" in r_bomb.stderr,
                        f"expected bomb diagnostic, got: {r_bomb.stderr!r}")

            # Optional .zst test when zstd CLI is installed
            zstd_bin = shutil.which("zstd")
            if zstd_bin:
                zst_f = os.path.join(root, "sample.txt.zst")
                zst_src = b"line one\nzstd_magic_needle here\nline three\n" * 10
                p = subprocess.run([zstd_bin, "-q", "-c"], input=zst_src, capture_output=True, check=True)
                with open(zst_f, "wb") as fp:
                    fp.write(p.stdout)
                r_zst = h.run(["-z", "-c", "zstd_magic_needle", zst_f])
                assert_rc(r_zst, 0, "-z .zst file")
                assert_lines(r_zst, ["10"], "-z .zst count")

                r_zst_stdin = h.run(["-z", "-c", "zstd_magic_needle"], stdin_data=p.stdout)
                assert_rc(r_zst_stdin, 0, "-z .zst stdin")
                assert_lines(r_zst_stdin, ["10"], "-z .zst stdin count")

                # Truncated .zst reports error cleanly
                bad_zst = os.path.join(root, "bad.zst")
                with open(bad_zst, "wb") as fp:
                    fp.write(p.stdout[:10])
                assert_error(h.run(["-z", "zstd", bad_zst]), 2, "truncated .zst returns exit 2")

        h.test(cat, "search_zip_gz_and_zst", t_search_zip)

        def t_v050_cli_hints():
            sample = os.path.join(root, "cli_hints.txt")
            with open(sample, "w", encoding="utf-8") as fp:
                fp.write("--- FAIL: TestFoo\nalpha beta\n")

            # Standalone -h still prints help and exits 0
            r_help = h.run(["-h"])
            assert_rc(r_help, 0, "standalone -h exits 0")
            if b"USAGE" not in r_help.stdout.upper():
                raise AssertionError(f"expected help text on -h: {r_help.stdout!r}")

            # -h combined with search args catches grep -h (--no-filename) trap
            r_trap = h.run(["-h", "-o", "alpha", sample])
            assert_error(r_trap, 2, "-h with search args errors instead of printing help")
            if b"-I" not in r_trap.stderr or b"--no-filename" not in r_trap.stderr:
                raise AssertionError(f"expected -I/--no-filename hint: {r_trap.stderr!r}")

            # Pattern starting with '-' suggests -e / --
            r_dash = h.run(["--- FAIL:", sample])
            assert_error(r_dash, 2, "leading-dash pattern errors")
            if b"-e PATTERN" not in r_dash.stderr:
                raise AssertionError(f"expected -e/-- hint: {r_dash.stderr!r}")

            # -e / -- works for leading-dash pattern, and -E works for regex
            r_ok = h.run(["-e", "--- FAIL:", sample])
            assert_rc(r_ok, 0, "-e leading-dash pattern")
            r_re = h.run(["-E", "alpha|gamma", sample])
            assert_rc(r_re, 0, "-E regex compatibility")

        h.test(cat, "v050_cli_hints", t_v050_cli_hints)
    finally:
        shutil.rmtree(root, ignore_errors=True)
        shutil.rmtree(cdir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def resolve_bin(path_arg: str) -> str:
    if os.path.isabs(path_arg):
        return path_arg
    if os.path.exists(path_arg):
        return os.path.abspath(path_arg)
    candidate = os.path.join(REPO_ROOT, path_arg)
    if os.path.exists(candidate):
        return os.path.abspath(candidate)
    found = shutil.which(path_arg)
    return found if found else os.path.abspath(path_arg)


def main() -> int:
    parser = argparse.ArgumentParser(description="Self-contained integration test suite for crg.")
    parser.add_argument(
        "crg_pos",
        nargs="?",
        default=None,
        help="Optional positional path to crg binary (used by CTest)",
    )
    parser.add_argument(
        "--crg",
        default=None,
        help="Path to crg binary (env: CRG_BIN, default: build/release/crg)",
    )
    parser.add_argument(
        "--filter",
        default=None,
        help="Only run tests whose 'category: name' contains this substring (case-insensitive)",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Print per-test PASS lines with timing")
    parser.add_argument("--fail-fast", action="store_true", help="Stop on first failure")
    parser.add_argument("--serial", action="store_true", help="Run test suites sequentially")
    parser.add_argument("--list", action="store_true", help="List all tests and exit")
    args = parser.parse_args()

    raw_bin = args.crg or args.crg_pos or os.environ.get("CRG_BIN", "build/release/crg")
    crg_bin = resolve_bin(raw_bin)
    if not args.list and not (os.path.isfile(crg_bin) and os.access(crg_bin, os.X_OK)):
        print(f"ERROR: crg binary not found or not executable: {crg_bin}", file=sys.stderr)
        return 2

    t0 = time.monotonic()
    harness = Harness(
        crg=crg_bin,
        filter_substr=args.filter,
        verbose=args.verbose,
        fail_fast=args.fail_fast,
        list_only=args.list,
    )

    suite_order = [
        ("core_patterns", suite_core_patterns),
        ("output_formats", suite_output_formats),
        ("counts_modes", suite_counts_modes),
        ("context_multiline", suite_context_multiline),
        ("binary_detection", suite_binary_detection),
        ("json_output", suite_json_output),
        ("ignore_globs_types", suite_ignore_globs_types),
        ("walk_sort_io", suite_walk_sort_io),
        ("rg_bgrep_parity", suite_rg_bgrep_parity),
        ("huge_ring_flush", suite_huge_ring_flush),
        ("trigram_cache", suite_trigram_cache),
        ("round5_upstream", suite_round5_upstream_regressions),
        ("wishlist_features", suite_wishlist_features),
    ]

    try:
        if args.serial or args.list or args.fail_fast:
            for _, suite in suite_order:
                if harness._stop:
                    break
                suite(harness)
        else:
            workers = min(4, os.cpu_count() or 1)
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                futs = [pool.submit(suite, harness) for _, suite in suite_order]
                for fut in futs:
                    fut.result()
    finally:
        harness.cleanup()

    if args.list:
        print(f"\nTotal: {len(harness.outcomes)} tests")
        return 0

    elapsed = time.monotonic() - t0
    passed = sum(1 for o in harness.outcomes if o.passed)
    failed = sum(1 for o in harness.outcomes if not o.passed)

    cats: dict[str, list[int]] = {name: [0, 0] for name, _ in suite_order}
    for o in harness.outcomes:
        entry = cats.setdefault(o.category, [0, 0])
        entry[0 if o.passed else 1] += 1

    print("=== crg Integration Test Summary ===")
    for cname, (p, f) in cats.items():
        if p == 0 and f == 0:
            continue
        status = "OK" if f == 0 else "FAIL"
        print(f"  {cname:<24} pass={p:<4} fail={f:<4} [{status}]")
    print(f"Total: {len(harness.outcomes)}  Passed: {passed}  Failed: {failed}  ({elapsed:.2f}s)")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
