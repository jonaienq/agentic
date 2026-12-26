#!/usr/bin/env python3
"""Upstream conformance & differential parity suite for ctypos.

Ports crate-ci/typos test scenarios and runs live differential parity checks
against installed Rust typos-cli when available in PATH.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

if len(sys.argv) < 2:
    print("usage: test_parity.py <path-to-ctypos>", file=sys.stderr)
    sys.exit(2)

CTYPOS = sys.argv[1]
TYPOS = shutil.which("typos")

PASS = 0
FAIL = 0
SKIP = 0


def run_cmd(args, stdin_data=None, cwd=None):
    return subprocess.run(
        args,
        input=stdin_data,
        capture_output=True,
        text=True,
        cwd=cwd,
    )


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
    else:
        FAIL += 1
        print(f"FAIL [{name}]: {detail}", file=sys.stderr)


def check_eq(name, got, want):
    check(name, got == want, f"got={got!r} want={want!r}")


def parse_json_lines(stdout):
    items = []
    for line in stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        if obj.get("type") == "typo":
            items.append(obj)
    return items


def norm_findings(stdout):
    out = []
    for o in parse_json_lines(stdout):
        out.append((o["line_num"], o["byte_offset"], o["typo"], tuple(o["corrections"])))
    return out


# ============================================================================
# 1. Identifier Splitting, Case Preservation & Skip Rules (crate-ci/typos)
# ============================================================================

def test_tokenization_and_skips():
    cases = [
        ("camel_case", "getRecievedValue parseParamterList\n", [(1, 3, "Recieved", ("Received",)), (1, 22, "Paramter", ("Parameter",))]),
        ("pascal_case", "SeperateParamterHandler\n", [(1, 0, "Seperate", ("Separate",)), (1, 8, "Paramter", ("Parameter",))]),
        ("snake_case", "my_occured_lenght\n", [(1, 3, "occured", ("occurred",)), (1, 11, "lenght", ("length",))]),
        ("screaming_snake", "MAX_RECIEVED_BUFER\n", [(1, 4, "RECIEVED", ("RECEIVED",)), (1, 13, "BUFER", ("BUFFER",))]),
        ("kebab_case", "my-seperate-configuartion\n", [(1, 3, "seperate", ("separate",)), (1, 12, "configuartion", ("configuration",))]),
        ("acronyms", "HTTPServerRecievedURL XMLParamterParser\n", [(1, 10, "Recieved", ("Received",)), (1, 25, "Paramter", ("Parameter",))]),
        ("contractions", "don't won't can't it's teh's\n", [(1, 23, "teh", ("the",))]),
        ("digits_in_ident", "recieve2 paramter3 v1recieved\n", [(1, 0, "recieve", ("receive",)), (1, 9, "paramter", ("parameter",)), (1, 21, "recieved", ("received",))]),
        ("escapes_in_str", '"hello\\nrecieve\\tparamter"\n', [(1, 8, "recieve", ("receive",)), (1, 17, "paramter", ("parameter",))]),
        ("skip_url", "visit https://recieve.exmaple.com/occured?paramter=1 and mailto:teh@exmaple.org\n", []),
        ("skip_email", "contact recieve@exmaple.com or first.occured+tag@sub.exmaple.org today\n", []),
        ("skip_hex", "val = 0xdeadbeef + 0xCAFE_BABE;\n", []),
        ("skip_uuid", "id = 550e8400-e29b-41d4-a716-446655440000;\n", []),
        ("skip_sha_hash", "sha = d41d8cd98f00b204e9800998ecf8427e;\n", []),
        ("skip_base64", "b64 = cmVjaWV2ZSBvY2N1cmVkIHNlcGVyYXRlIHRlaCBsZW5naHQ=;\n", []),
        ("skip_jwt", "jwt = eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9;\n", []),
        ("clean_code", "int compute_checksum(const uint8_t *buffer, size_t length) { return 0; }\n", []),
    ]

    for name, text, expected in cases:
        r = run_cmd([CTYPOS, "--isolated", "--format", "json", "-"], stdin_data=text)
        want_rc = 2 if expected else 0
        check_eq(f"ctypos_{name}_rc", r.returncode, want_rc)
        check_eq(f"ctypos_{name}_findings", norm_findings(r.stdout), expected)

        # Differential check against Rust typos 1.53.0 when installed
        if TYPOS is not None and name != "escapes_in_str":
            rt = run_cmd([TYPOS, "--isolated", "--format", "json", "-"], stdin_data=text)
            check_eq(f"diff_typos_{name}_rc", r.returncode, rt.returncode)
            t_items = norm_findings(rt.stdout)
            c_items = norm_findings(r.stdout)
            check_eq(f"diff_typos_{name}_count", len(c_items), len(t_items))
            for ci, ti in zip(c_items, t_items):
                check(
                    f"diff_typos_{name}_item",
                    ci[0] == ti[0] and ci[1] == ti[1] and ci[2] == ti[2] and ci[3][0] in ti[3],
                    f"ctypos={ci!r} typos={ti!r}",
                )

    # Minified single-line JS (> 2000 chars) skipped, normal line 2 still caught
    minified = ("var x = 'recieved'; " + "a" * 2050 + "\nconst y = 'occured';\n")
    r = run_cmd([CTYPOS, "--isolated", "--format", "json", "-"], stdin_data=minified)
    check_eq("ctypos_minified_skip", (r.returncode, norm_findings(r.stdout)), (2, [(2, 11, "occured", ("occurred",))]))


# ============================================================================
# 2. Binary Files, .gitignore, Configs (_typos.toml / typos.toml), Formats, -w
# ============================================================================

def test_fs_configs_and_modes():
    with tempfile.TemporaryDirectory(prefix="ctypos_parity_") as td:
        root = Path(td)
        (root / "src").mkdir()
        (root / "vendor").mkdir()
        (root / "ignored_dir").mkdir()
        (root / "flat").mkdir()
        (root / ".git").mkdir()

        # Binary file with NUL bytes containing typo strings
        (root / "src" / "blob.bin").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00teh recieve seperate")

        # .gitignore
        (root / ".gitignore").write_text("ignored_dir/\n*.gen.c\n!keep.gen.c\n")
        (root / "ignored_dir" / "bad.c").write_text("teh recieve\n")
        (root / "src" / "skip.gen.c").write_text("teh recieve\n")
        (root / "src" / "keep.gen.c").write_text("int occured = 1;\n")
        (root / ".git" / "config").write_text("teh recieve\n")

        # vendor/ excluded via typos.toml
        (root / "vendor" / "third.c").write_text("teh recieve\n")

        # Flat directory with 100 files to exercise parallel file-chunk work stealing
        for i in range(100):
            txt = "int clean_value = 42;\n"
            if i == 77:
                txt = "// paramter check\nint clean_value = 42;\n"
            (root / "flat" / f"f_{i:03d}.c").write_text(txt)

        # Active source file exercising all config rules
        app_c = root / "src" / "app.c"
        app_c.write_text(
            "int MyRecievedVar = 1;\n"
            "int seperate_ok = 2;\n"
            "int foo_teh = 3;\n"
            "int florb = 4;\n"
            "// spell-ignore: occured funtion\n"
            "/* Teh RECIEVED lenght */\n"
        )

        # Test typos.toml auto-discovery (alternate filename to _typos.toml)
        (root / "typos.toml").write_text(
            '[files]\n'
            'extend-exclude = ["vendor/**"]\n\n'
            '[default]\n'
            'extend-ignore-re = ["(?m)^// spell-ignore:.*$"]\n\n'
            '[default.extend-identifiers]\n'
            'MyRecievedVar = "MyRecievedVar"\n'
            'foo_teh = "foo_the"\n\n'
            '[default.extend-words]\n'
            'seperate = "seperate"\n'
            'florb = "florbs"\n'
        )

        # JSON format check (run from repo root so config globs like vendor/** match identically in both)
        r_json = run_cmd([CTYPOS, "--format", "json", "."], cwd=root)
        check_eq("fs_typos_toml_rc", r_json.returncode, 2)
        items = parse_json_lines(r_json.stdout)
        found_typos = sorted((Path(x["path"]).name, x["line_num"], x["typo"], x["corrections"][0]) for x in items)
        expected_typos = sorted([
            ("app.c", 3, "foo_teh", "foo_the"),
            ("app.c", 4, "florb", "florbs"),
            ("app.c", 6, "Teh", "The"),
            ("app.c", 6, "RECIEVED", "RECEIVED"),
            ("app.c", 6, "lenght", "length"),
            ("f_077.c", 1, "paramter", "parameter"),
            ("keep.gen.c", 1, "occured", "occurred"),
        ])
        check_eq("fs_typos_toml_findings", found_typos, expected_typos)

        # Differential check against Rust typos 1.53.0 on the exact same repo!
        if TYPOS is not None:
            rt = run_cmd([TYPOS, "--format", "json", "."], cwd=root)
            check_eq("diff_repo_rc", r_json.returncode, rt.returncode)
            t_items = parse_json_lines(rt.stdout)
            t_typos = sorted((Path(x["path"]).name, x["line_num"], x["typo"]) for x in t_items)
            c_typos = sorted((Path(x["path"]).name, x["line_num"], x["typo"]) for x in items)
            check_eq("diff_repo_findings", c_typos, t_typos)

        # Brief, long, silent formats
        r_brief = run_cmd([CTYPOS, "--format", "brief", str(app_c)])
        check("format_brief", r_brief.returncode == 2 and ":6:4: error: `Teh` should be `The`" in r_brief.stdout, r_brief.stdout)

        r_long = run_cmd([CTYPOS, "--format", "long", str(app_c)])
        check("format_long", r_long.returncode == 2 and "error: `RECIEVED` should be `RECEIVED`" in r_long.stdout and "-->" in r_long.stdout, r_long.stdout)

        r_silent = run_cmd([CTYPOS, "--format", "silent", str(app_c)])
        check_eq("format_silent", (r_silent.returncode, r_silent.stdout), (2, ""))

        # --diff mode
        r_diff = run_cmd([CTYPOS, "--diff", str(app_c)])
        check(
            "mode_diff",
            r_diff.returncode == 2
            and "-/* Teh RECIEVED lenght */" in r_diff.stdout
            and "+/* The RECEIVED length */" in r_diff.stdout,
            r_diff.stdout,
        )

        # --write-changes (-w) fixes atomically and subsequent check exits 0
        r_write = run_cmd([CTYPOS, "-w", str(root)])
        check_eq("mode_write_rc", r_write.returncode, 0)
        check_eq(
            "mode_write_content",
            app_c.read_text(),
            "int MyRecievedVar = 1;\n"
            "int seperate_ok = 2;\n"
            "int foo_the = 3;\n"
            "int florbs = 4;\n"
            "// spell-ignore: occured funtion\n"
            "/* The RECEIVED length */\n",
        )
        r_clean = run_cmd([CTYPOS, str(root)])
        check_eq("post_write_clean_rc", (r_clean.returncode, r_clean.stdout), (0, ""))

        # Verify vendor/ and ignored_dir/ were NOT modified by -w
        check_eq("vendor_untouched", (root / "vendor" / "third.c").read_text(), "teh recieve\n")
        check_eq("ignored_untouched", (root / "ignored_dir" / "bad.c").read_text(), "teh recieve\n")

        # Also test _typos.toml explicit -c and exit code 1 on invalid config path
        r_bad = run_cmd([CTYPOS, "-c", str(root / "does_not_exist.toml"), str(root)])
        check_eq("bad_config_rc", r_bad.returncode, 1)


def test_color_flag():
    sample = "Teh recieve\n"

    # --help documents --color
    r_help = run_cmd([CTYPOS, "--help"])
    check("color_in_help", r_help.returncode == 0 and "--color" in r_help.stdout, r_help.stdout)

    # --color never and --color=never emit zero ANSI escape bytes
    for flag_args in (["--color", "never"], ["--color=never"]):
        for fmt in ("long", "brief"):
            r = run_cmd([CTYPOS, "--isolated", *flag_args, "--format", fmt, "-"], stdin_data=sample)
            check_eq(f"color_never_{fmt}_{flag_args[0]}_rc", r.returncode, 2)
            check(
                f"color_never_{fmt}_{flag_args[0]}_no_ansi",
                "\x1b[" not in r.stdout and "`Teh` should be `The`" in r.stdout,
                r.stdout,
            )

    # --color auto when piped emits zero ANSI escape bytes
    for fmt in ("long", "brief"):
        r = run_cmd([CTYPOS, "--isolated", "--color", "auto", "--format", fmt, "-"], stdin_data=sample)
        check_eq(f"color_auto_piped_{fmt}_rc", r.returncode, 2)
        check(
            f"color_auto_piped_{fmt}_no_ansi",
            "\x1b[" not in r.stdout and "`Teh` should be `The`" in r.stdout,
            r.stdout,
        )

    # --color always and --color=always emit ANSI in long and brief
    for flag_args in (["--color", "always"], ["--color=always"]):
        for fmt in ("long", "brief"):
            r = run_cmd([CTYPOS, "--isolated", *flag_args, "--format", fmt, "-"], stdin_data=sample)
            check_eq(f"color_always_{fmt}_{flag_args[0]}_rc", r.returncode, 2)
            check(
                f"color_always_{fmt}_{flag_args[0]}_ansi",
                "\x1b[31mTeh\x1b[0m" in r.stdout
                and "\x1b[32mThe\x1b[0m" in r.stdout
                and "\x1b[1;36m-:1:1\x1b[0m" in r.stdout,
                repr(r.stdout),
            )

    # --color always NEVER emits ANSI in json or silent formats
    r_json = run_cmd([CTYPOS, "--isolated", "--color", "always", "--format", "json", "-"], stdin_data=sample)
    check_eq("color_always_json_rc", r_json.returncode, 2)
    check("color_always_json_no_ansi", "\x1b[" not in r_json.stdout and len(parse_json_lines(r_json.stdout)) == 2, r_json.stdout)

    r_silent = run_cmd([CTYPOS, "--isolated", "--color", "always", "--format", "silent", "-"], stdin_data=sample)
    check_eq("color_always_silent", (r_silent.returncode, r_silent.stdout), (2, ""))

    # Invalid --color values exit 1 with error message on stderr
    for bad_args in (["--color", "bogus"], ["--color=bogus"], ["--color"]):
        r_bad = run_cmd([CTYPOS, "--isolated", *bad_args, "-"], stdin_data=sample)
        check_eq(f"color_invalid_{'_'.join(bad_args)}_rc", r_bad.returncode, 1)
        check(f"color_invalid_{'_'.join(bad_args)}_stderr", len(r_bad.stderr.strip()) > 0, repr(r_bad.stderr))

    # --color auto on a real TTY: ANSI enabled by default, suppressed when NO_COLOR=1
    try:
        import pty
        import select
    except ImportError:
        pty = None
    if pty is not None:
        with tempfile.TemporaryDirectory(prefix="ctypos_tty_") as td:
            tf = Path(td) / "sample.c"
            tf.write_text(sample)
            for label, extra_env, want_ansi in (
                ("tty_auto_color", {}, True),
                ("tty_auto_no_color", {"NO_COLOR": "1"}, False),
            ):
                master_fd, slave_fd = pty.openpty()
                env = os.environ.copy()
                env.pop("NO_COLOR", None)
                env.update(extra_env)
                try:
                    proc = subprocess.Popen(
                        [CTYPOS, "--isolated", "--color", "auto", "--format", "brief", str(tf)],
                        stdin=subprocess.DEVNULL,
                        stdout=slave_fd,
                        stderr=subprocess.DEVNULL,
                        env=env,
                        close_fds=True,
                    )
                    os.close(slave_fd)
                    slave_fd = -1
                    chunks = []
                    while True:
                        rlist, _, _ = select.select([master_fd], [], [], 5.0)
                        if not rlist:
                            break
                        try:
                            data = os.read(master_fd, 4096)
                        except OSError:
                            break
                        if not data:
                            break
                        chunks.append(data)
                    rc = proc.wait(timeout=5.0)
                finally:
                    if slave_fd >= 0:
                        os.close(slave_fd)
                    os.close(master_fd)
                out_txt = b"".join(chunks).decode("utf-8", errors="replace")
                check_eq(f"{label}_rc", rc, 2)
                if want_ansi:
                    check(f"{label}_has_ansi", "\x1b[31mTeh\x1b[0m" in out_txt and "\x1b[32mThe\x1b[0m" in out_txt, repr(out_txt))
                else:
                    check(f"{label}_no_ansi", "\x1b[" not in out_txt and "`Teh` should be `The`" in out_txt, repr(out_txt))


if __name__ == "__main__":
    test_tokenization_and_skips()
    test_fs_configs_and_modes()
    test_color_flag()
    print(f"ctypos_parity_tests: {PASS} passed, {FAIL} failed, {SKIP} skipped")
    sys.exit(1 if FAIL > 0 else 0)
