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


def test_inline_ignore_directives():
    src = (
        "int teh = 1; // typos:ignore\n"
        "int recieve = 2; # typos:disable-line\n"
        "# typos:ignore-next-line\n"
        "int seperate = 3;\n"
        "int paramter = 4;\n"
        "// SPELLCHECKER:DISABLE-NEXT-LINE\n"
        "int lenght = 5;\n"
        "/* typos:off */\n"
        "int occured = 6;\n"
        "int funtion = 7;\n"
        "/* typos:on */\n"
        "int configuartion = 8;\n"
        "// spellchecker:disable\n"
        "int teh_in_block = 9;\n"
        "// spellchecker:enable\n"
        "int bufer = 10;\n"
        "/* TYPOS:OFF */ int skipped_inline = 11; /* TYPOS:ON */ int recieved = 12;\n"
        "// typos:off\n"
        "int eof_ignored_teh = 13;\n"
    )
    r = run_cmd([CTYPOS, "--isolated", "--format", "json", "-"], stdin_data=src)
    check_eq("inline_ignore_rc", r.returncode, 2)
    got = [(o["line_num"], o["typo"], o["corrections"][0]) for o in parse_json_lines(r.stdout)]
    want = [
        (5, "paramter", "parameter"),
        (12, "configuartion", "configuration"),
        (16, "bufer", "buffer"),
        (17, "recieved", "received"),
    ]
    check_eq("inline_ignore_findings", got, want)

    # -w (write changes) MUST respect inline ignore directives and never rewrite ignored lines!
    with tempfile.TemporaryDirectory(prefix="ctypos_inline_w_") as td:
        root = Path(td)
        f_mixed = root / "mixed.c"
        f_mixed.write_text(src)
        only_ignored_src = (
            "int teh = 1; // typos:ignore\n"
            "// typos:ignore-next-line\n"
            "int recieve = 2;\n"
            "/* typos:off */\n"
            "int seperate = 3;\n"
            "/* typos:on */\n"
        )
        f_ignored = root / "only_ignored.c"
        f_ignored.write_text(only_ignored_src)

        r_only = run_cmd([CTYPOS, "--isolated", str(f_ignored)])
        check_eq("inline_only_ignored_clean", (r_only.returncode, r_only.stdout), (0, ""))

        r_w = run_cmd([CTYPOS, "--isolated", "-w", str(root)])
        check_eq("inline_write_rc", r_w.returncode, 0)
        check_eq("inline_only_ignored_unchanged", f_ignored.read_text(), only_ignored_src)
        expected_mixed = (
            "int teh = 1; // typos:ignore\n"
            "int recieve = 2; # typos:disable-line\n"
            "# typos:ignore-next-line\n"
            "int seperate = 3;\n"
            "int parameter = 4;\n"
            "// SPELLCHECKER:DISABLE-NEXT-LINE\n"
            "int lenght = 5;\n"
            "/* typos:off */\n"
            "int occured = 6;\n"
            "int funtion = 7;\n"
            "/* typos:on */\n"
            "int configuration = 8;\n"
            "// spellchecker:disable\n"
            "int teh_in_block = 9;\n"
            "// spellchecker:enable\n"
            "int buffer = 10;\n"
            "/* TYPOS:OFF */ int skipped_inline = 11; /* TYPOS:ON */ int received = 12;\n"
            "// typos:off\n"
            "int eof_ignored_teh = 13;\n"
        )
        check_eq("inline_mixed_written", f_mixed.read_text(), expected_mixed)

        # After -w, re-scanning is completely clean (exit 0)!
        r_after = run_cmd([CTYPOS, "--isolated", str(root)])
        check_eq("inline_post_write_clean", (r_after.returncode, r_after.stdout), (0, ""))


def test_dot_config_discovery():
    with tempfile.TemporaryDirectory(prefix="ctypos_dotcfg_") as td:
        root = Path(td)
        (root / ".git").mkdir()
        (root / ".config").mkdir()
        (root / "src" / "deep").mkdir(parents=True)
        (root / "vendor").mkdir()

        (root / ".config" / "typos.toml").write_text(
            '[files]\n'
            'extend-exclude = ["vendor/**"]\n\n'
            '[default.extend-words]\n'
            'funtion = "funtion"\n'
        )
        (root / "vendor" / "third.c").write_text("teh recieve\n")
        deep_c = root / "src" / "deep" / "app.c"
        deep_c.write_text("int funtion = 1; // Teh\n")

        # Auto-discovers .config/typos.toml from repo root and nested subdir
        r_root = run_cmd([CTYPOS, "--format", "json", "."], cwd=root)
        check_eq("dotcfg_root_rc", r_root.returncode, 2)
        items = [(Path(o["path"]).name, o["typo"]) for o in parse_json_lines(r_root.stdout)]
        check_eq("dotcfg_root_findings", items, [("app.c", "Teh")])

        r_deep = run_cmd([CTYPOS, "--format", "json", str(deep_c)])
        check_eq("dotcfg_deep_rc", r_deep.returncode, 2)
        items_deep = [o["typo"] for o in parse_json_lines(r_deep.stdout)]
        check_eq("dotcfg_deep_findings", items_deep, ["Teh"])

        # --isolated ignores .config/typos.toml -> funtion IS reported
        r_iso = run_cmd([CTYPOS, "--isolated", "--format", "json", str(deep_c)])
        check_eq("dotcfg_isolated_findings", [o["typo"] for o in parse_json_lines(r_iso.stdout)], ["funtion", "Teh"])

        # Root _typos.toml takes precedence over .config/typos.toml in same directory
        (root / "_typos.toml").write_text('[default.extend-words]\nteh = "teh"\n')
        r_prec = run_cmd([CTYPOS, "--format", "json", str(deep_c)])
        check_eq("dotcfg_precedence", [o["typo"] for o in parse_json_lines(r_prec.stdout)], ["funtion"])


def test_sarif_and_stdin_filename():
    # --help documents sarif, --stdin-filename, and .config/typos.toml
    r_help = run_cmd([CTYPOS, "--help"])
    check(
        "help_new_features",
        r_help.returncode == 0
        and "sarif" in r_help.stdout
        and "--stdin-filename" in r_help.stdout
        and ".config/typos.toml" in r_help.stdout,
        r_help.stdout,
    )

    # 1. Valid SARIF 2.1.0 on findings
    sample = "Teh Recieved\nint seperate = 1;\n"
    r_sarif = run_cmd(
        [CTYPOS, "--isolated", "--format", "sarif", "--color", "always", "--stdin-filename", "src/app.c", "-"],
        stdin_data=sample,
    )
    check_eq("sarif_rc", r_sarif.returncode, 2)
    check("sarif_no_ansi", "\x1b[" not in r_sarif.stdout, repr(r_sarif.stdout))
    doc = json.loads(r_sarif.stdout)
    check("sarif_schema", isinstance(doc.get("$schema"), str) and "sarif-2.1.0" in doc["$schema"], repr(doc))
    check_eq("sarif_version", doc.get("version"), "2.1.0")
    check_eq("sarif_runs_len", len(doc.get("runs", [])), 1)
    driver = doc["runs"][0]["tool"]["driver"]
    check_eq("sarif_driver_name", driver.get("name"), "ctypos")
    check("sarif_driver_version", isinstance(driver.get("version"), str) and len(driver["version"]) > 0, repr(driver))
    check("sarif_driver_rules", any(rule.get("id") == "typo" for rule in driver.get("rules", [])), repr(driver))

    results = doc["runs"][0]["results"]
    check_eq("sarif_results_len", len(results), 3)
    expected_sarif = [
        ("`Teh` should be `The`", "src/app.c", 1, 1, 4),
        ("`Recieved` should be `Received`", "src/app.c", 1, 5, 13),
        ("`seperate` should be `separate`", "src/app.c", 2, 5, 13),
    ]
    for idx, (msg, uri, sl, sc, ec) in enumerate(expected_sarif):
        item = results[idx]
        check_eq(f"sarif_r{idx}_rule", item.get("ruleId"), "typo")
        check_eq(f"sarif_r{idx}_level", item.get("level"), "warning")
        check_eq(f"sarif_r{idx}_msg", item["message"]["text"], msg)
        phys = item["locations"][0]["physicalLocation"]
        check_eq(f"sarif_r{idx}_uri", phys["artifactLocation"]["uri"], uri)
        check_eq(
            f"sarif_r{idx}_region",
            (phys["region"]["startLine"], phys["region"]["startColumn"], phys["region"]["endColumn"]),
            (sl, sc, ec),
        )

    # 2. Valid SARIF 2.1.0 on 0 findings (exit code 0, results == [])
    r_empty = run_cmd([CTYPOS, "--isolated", "--format", "sarif", "-"], stdin_data="int clean = 0;\n")
    check_eq("sarif_empty_rc", r_empty.returncode, 0)
    empty_doc = json.loads(r_empty.stdout)
    check_eq("sarif_empty_version", empty_doc.get("version"), "2.1.0")
    check_eq("sarif_empty_results", empty_doc["runs"][0]["results"], [])

    # 3. SARIF JSON escaping for weird paths with quotes, backslashes, tabs
    weird_path = 'src/a"b\\c\td.c'
    r_esc = run_cmd(
        [CTYPOS, "--isolated", "--format", "sarif", f"--stdin-filename={weird_path}", "-"],
        stdin_data="teh\n",
    )
    check_eq("sarif_esc_rc", r_esc.returncode, 2)
    esc_doc = json.loads(r_esc.stdout)
    check_eq(
        "sarif_esc_uri",
        esc_doc["runs"][0]["results"][0]["locations"][0]["physicalLocation"]["artifactLocation"]["uri"],
        weird_path,
    )

    # 4. --stdin-filename across ALL formats: long, brief, json, sarif, --diff
    vpath = "pkg/mod/demo.rs"
    r_long = run_cmd([CTYPOS, "--isolated", "--format", "long", "--stdin-filename", vpath, "-"], stdin_data="teh\n")
    check("stdin_fn_long", r_long.returncode == 2 and f"--> {vpath}:1:1" in r_long.stdout, r_long.stdout)

    r_brief = run_cmd([CTYPOS, "--isolated", "--format", "brief", "--stdin-filename", vpath, "-"], stdin_data="teh\n")
    check("stdin_fn_brief", r_brief.returncode == 2 and r_brief.stdout.startswith(f"{vpath}:1:1:"), r_brief.stdout)

    r_json = run_cmd([CTYPOS, "--isolated", "--format", "json", "--stdin-filename", vpath, "-"], stdin_data="teh\n")
    check_eq("stdin_fn_json", (r_json.returncode, parse_json_lines(r_json.stdout)[0]["path"]), (2, vpath))

    r_diff = run_cmd([CTYPOS, "--isolated", "--diff", "--stdin-filename", vpath, "-"], stdin_data="teh\n")
    check(
        "stdin_fn_diff",
        r_diff.returncode == 2
        and f"--- {vpath}\toriginal" in r_diff.stdout
        and f"+++ {vpath}\tfixed" in r_diff.stdout,
        r_diff.stdout,
    )

    # 5. --stdin-filename respects config extend-exclude, CLI --exclude, and config discovery!
    with tempfile.TemporaryDirectory(prefix="ctypos_stdin_fn_") as td:
        root = Path(td)
        (root / ".config").mkdir()
        (root / ".config" / "typos.toml").write_text(
            '[files]\n'
            'extend-exclude = ["vendor/**", "*.lock"]\n\n'
            '[default.extend-words]\n'
            'funtion = "funtion"\n'
        )
        # Excluded via vendor/** -> exit 0, 0 findings
        r_ex1 = run_cmd(
            [CTYPOS, "--format", "json", "--stdin-filename", "vendor/gen/foo.c", "-"],
            stdin_data="teh recieve\n",
            cwd=root,
        )
        check_eq("stdin_fn_exclude_vendor", (r_ex1.returncode, r_ex1.stdout), (0, ""))

        # Excluded via *.lock -> exit 0, 0 findings
        r_ex2 = run_cmd(
            [CTYPOS, "--format", "json", "--stdin-filename", "sub/Cargo.lock", "-"],
            stdin_data="teh recieve\n",
            cwd=root,
        )
        check_eq("stdin_fn_exclude_lock", (r_ex2.returncode, r_ex2.stdout), (0, ""))

        # Excluded via CLI --exclude -> exit 0, 0 findings
        r_ex3 = run_cmd(
            [CTYPOS, "--isolated", "--exclude", "*.generated.ts", "--stdin-filename", "web/api.generated.ts", "-"],
            stdin_data="teh recieve\n",
        )
        check_eq("stdin_fn_cli_exclude", (r_ex3.returncode, r_ex3.stdout), (0, ""))

        # Non-excluded virtual path inside root discovers .config/typos.toml even when run from /tmp!
        virtual_abs = str(root / "src" / "unsaved.c")
        r_virt = run_cmd(
            [CTYPOS, "--format", "json", "--stdin-filename", virtual_abs, "-"],
            stdin_data="funtion teh\n",
            cwd=tempfile.gettempdir(),
        )
        check_eq("stdin_fn_virtual_cfg_rc", r_virt.returncode, 2)
        virt_items = parse_json_lines(r_virt.stdout)
        check_eq("stdin_fn_virtual_cfg_items", [(o["path"], o["typo"]) for o in virt_items], [(virtual_abs, "teh")])

    # 6. Invalid --stdin-filename usage exits 1
    r_missing = run_cmd([CTYPOS, "--isolated", "--stdin-filename"], stdin_data="teh\n")
    check_eq("stdin_fn_missing_rc", r_missing.returncode, 1)
    r_empty_val = run_cmd([CTYPOS, "--isolated", "--stdin-filename=", "-"], stdin_data="teh\n")
    check_eq("stdin_fn_empty_rc", r_empty_val.returncode, 1)
    r_bad_fmt = run_cmd([CTYPOS, "--isolated", "--format", "bogus", "-"], stdin_data="teh\n")
    check_eq("format_invalid_rc", r_bad_fmt.returncode, 1)


if __name__ == "__main__":
    test_tokenization_and_skips()
    test_fs_configs_and_modes()
    test_color_flag()
    test_inline_ignore_directives()
    test_dot_config_discovery()
    test_sarif_and_stdin_filename()
    print(f"ctypos_parity_tests: {PASS} passed, {FAIL} failed, {SKIP} skipped")
    sys.exit(1 if FAIL > 0 else 0)
