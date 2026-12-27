#!/usr/bin/env python3
"""Consolidated, deduplicated, self-contained integration & conformance suite for cjq.

Stdlib-only Python 3. Runs:
  1. Full deduplicated conformance suite (tests/conformance.test: jqlang/jq jq.test,
     onig.test, base64.test + unique behavioral tests ported from bjq's 13 test files),
     executed with smart batching + thread-pool parallelism.
  2. Comprehensive CLI, I/O, UTF-8 BOM, -R, --raw-output0, error-recovery & exit-code suite.
  3. Fast-path, array-whole rollback, duplicate-key, O(n) scale & parallel NDJSON suite
     (with optional live differential verification against jq/bjq when installed on PATH).
"""

import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

JQ = "/opt/homebrew/bin/jq" if os.path.exists("/opt/homebrew/bin/jq") else shutil.which("jq")
BJQ = "/opt/homebrew/bin/bjq" if os.path.exists("/opt/homebrew/bin/bjq") else shutil.which("bjq")
CONFORMANCE_FILE = Path(__file__).resolve().parent / "conformance.test"

UTC_ENV = os.environ.copy()
UTC_ENV["TZ"] = "UTC"

# Filters matching these tokens cannot be safely wrapped inside a shared batch filter.
UNBATCHABLE_RE = re.compile(
    r"\b(?:input|inputs|halt|halt_error|__loc__|module|import|include|stderr|debug|env|builtins)\b"
    r"|#|\$ENV|\$ARGS|//\s*$"
)


def run_cmd(bin_path, args, stdin_data="", env=None):
    if isinstance(stdin_data, str):
        raw = stdin_data.encode("utf-8", errors="surrogateescape")
    else:
        raw = stdin_data
    p = subprocess.run(
        [bin_path, *args],
        input=raw,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=30,
        env=env if env is not None else UTC_ENV,
    )
    return (
        p.returncode,
        p.stdout.decode("utf-8", errors="surrogateescape"),
        p.stderr.decode("utf-8", errors="surrogateescape"),
    )


def run_cmd_bytes(bin_path, args, stdin_bytes=b"", env=None):
    p = subprocess.run(
        [bin_path, *args],
        input=stdin_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=30,
        env=env if env is not None else UTC_ENV,
    )
    return p.returncode, p.stdout, p.stderr.decode("utf-8", errors="replace")


def norm_json(s):
    try:
        return ("json", json.loads(s))
    except Exception:
        return ("raw", s.strip())


def parse_conformance(path):
    lines = path.read_text(encoding="utf-8", errors="surrogateescape").split("\n")
    tests = []
    sec = "default"
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        if not line.strip():
            i += 1
            continue
        if line.startswith("# SECTION "):
            sec = line[10:].strip()
            i += 1
            continue
        if line.startswith("#"):
            i += 1
            continue
        if line == "%%FAIL":
            prog = lines[i + 1]
            i += 2
            while i < n and lines[i].strip() != "":
                i += 1
            tests.append((sec, "FAIL", prog, "null", []))
        elif line == "%%FAIL_INP":
            prog = lines[i + 1]
            inp = lines[i + 2]
            i += 3
            while i < n and lines[i].strip() != "":
                i += 1
            tests.append((sec, "FAIL_INP", prog, inp, []))
        elif line == "%%ERR":
            prog = lines[i + 1]
            inp = lines[i + 2]
            i += 3
            exp = []
            while i < n and lines[i].strip() != "":
                exp.append(lines[i])
                i += 1
            tests.append((sec, "ERR", prog, inp, exp))
        else:
            prog = line
            inp = lines[i + 1]
            i += 2
            exp = []
            while i < n and lines[i].strip() != "":
                exp.append(lines[i])
                i += 1
            tests.append((sec, "OK", prog, inp, exp))
    return tests


def is_batchable(case):
    _sec, kind, prog, inp, exp = case
    if kind != "OK":
        return False
    if UNBATCHABLE_RE.search(prog):
        return False
    # Only batch inputs that are strict JSON scalars/containers (no NaN/Infinity/multi-doc)
    try:
        json.loads(inp, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
    except Exception:
        return False
    # Check expected lines are valid JSON too (no NaN/Infinity formatting nuances in wrapper)
    for e in exp:
        try:
            json.loads(e, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
        except Exception:
            return False
    # Avoid lone surrogates in JSON batch envelope
    if "\\ud8" in inp.lower() or "\\udc" in inp.lower() or "\\u0000" in inp.lower():
        return False
    return True


def run_single_conformance(binary, case):
    sec, kind, prog, inp, exp = case
    if kind == "FAIL":
        rc, out, _err = run_cmd(binary, ["-n", "--", prog], "")
        if rc == 0:
            return f"[{sec}] FAIL expected non-zero rc for {prog!r}, got rc=0 out={out!r}"
        return None
    if kind == "FAIL_INP":
        rc, out, _err = run_cmd(binary, ["-c", "--", prog], inp + "\n")
        if rc == 0:
            return f"[{sec}] FAIL_INP expected non-zero rc for {prog!r} on {inp!r}, got out={out!r}"
        return None
    rc, raw_out, err = run_cmd(binary, ["-c", "--", prog], inp + "\n")
    got = raw_out[:-1].split("\n") if raw_out.endswith("\n") else (raw_out.split("\n") if raw_out else [])
    if kind == "ERR":
        if rc != 0 and len(got) == len(exp) and all(g == w or norm_json(g) == norm_json(w) for g, w in zip(got, exp)):
            return None
        return f"[{sec}] ERR mismatch for {prog!r} on {inp!r}: rc={rc} got={got!r} want={exp!r} err={err!r}"
    if rc != 0:
        return f"[{sec}] rc={rc} for {prog!r} on {inp!r}: err={err!r}"
    if len(got) != len(exp):
        return f"[{sec}] count {len(got)}!={len(exp)} for {prog!r} on {inp!r}: got={got!r} want={exp!r}"
    for g, w in zip(got, exp):
        if g != w and norm_json(g) != norm_json(w):
            return f"[{sec}] mismatch for {prog!r} on {inp!r}: got={g!r} want={w!r}"
    return None


def run_conformance_batch(binary, batch):
    """Run a batch of OK cases in ONE cjq invocation; fall back to individual runs on any discrepancy."""
    inp_json = "[" + ",".join(c[3] for c in batch) + "]\n"
    filt = ",".join(f"(.[{i}] | [({c[2]})])" for i, c in enumerate(batch))
    rc, raw_out, _err = run_cmd(binary, ["-c", "--", filt], inp_json)
    if rc == 0:
        got_lines = raw_out[:-1].split("\n") if raw_out.endswith("\n") else []
        if len(got_lines) == len(batch):
            all_ok = True
            for line, case in zip(got_lines, batch):
                exp = case[4]
                want_line = "[" + ",".join(exp) + "]"
                if line == want_line:
                    continue
                if norm_json(line) == norm_json(want_line):
                    continue
                all_ok = False
                break
            if all_ok:
                return []
    # Fallback: run each case in this batch individually to pinpoint exact failure (or syntax nuance)
    errs = []
    for case in batch:
        e = run_single_conformance(binary, case)
        if e is not None:
            errs.append(e)
    return errs


def suite_conformance(binary, _tmp):
    tests = parse_conformance(CONFORMANCE_FILE)
    assert len(tests) > 2000, f"expected full conformance suite, got {len(tests)}"

    sec_counts = {}
    batchable = []
    standalone = []
    for t in tests:
        sec_counts[t[0]] = sec_counts.get(t[0], 0) + 1
        if is_batchable(t):
            batchable.append(t)
        else:
            standalone.append(t)

    batch_size = 40
    batches = [batchable[i : i + batch_size] for i in range(0, len(batchable), batch_size)]

    max_workers = min(16, (os.cpu_count() or 4) * 2)
    errors = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(run_conformance_batch, binary, b) for b in batches]
        futs.extend(ex.submit(lambda c: [e] if (e := run_single_conformance(binary, c)) else [], c) for c in standalone)
        for fut in concurrent.futures.as_completed(futs):
            errors.extend(fut.result())

    if errors:
        preview = "\n  ".join(errors[:15])
        raise AssertionError(f"{len(errors)}/{len(tests)} conformance failures:\n  {preview}")

    summary = ", ".join(f"{k}={v}" for k, v in sec_counts.items())
    return f"{len(tests)} cases ({summary}; {len(batches)} batches + {len(standalone)} standalone)"


def suite_cli_and_io(binary, tmp):
    d = Path(tmp) / "cli_io"
    d.mkdir(exist_ok=True)
    checks_list = []

    def chk(name, args, inp, want_rc, want_out=None, binary_mode=False):
        checks_list.append((name, args, inp, want_rc, want_out, binary_mode))

    # Core CLI flags & argument parsing
    chk("sort_keys", ["-cS", "."], '{"z":1,"a":2,"m":3}\n', 0, '{"a":2,"m":3,"z":1}\n')
    chk("slurp", ["-cs", "add"], "1\n2\n3\n", 0, "6\n")
    chk("raw_input_slurp", ["-Rsc", r'split("\n") | length'], "a\nb\nc", 0, "3\n")
    chk("join_output", ["-j", ".[]"], '["a","b","c"]\n', 0, "abc")
    chk("binary_short", ["-bc", "."], '{"a":1}\n', 0, '{"a":1}\n')
    chk("binary_long", ["--binary", "-c", "."], '{"a":1}\n', 0, '{"a":1}\n')
    chk("neg_filter_no_dd", ["-c", "-.a"], '{"a":5}\n', 0, "-5\n")
    chk("neg_num_no_dd", ["-nc", "-1"], "", 0, "-1\n")
    chk("ddash_filter", ["-nc", "--", "-1"], "", 0, "-1\n")
    chk("stdin_dash", ["-c", ".", "-"], '{"a":1}\n', 0, '{"a":1}\n')
    chk("threads_1", ["--threads", "1", "-c", ".x"], '{"x":1}\n{"x":2}\n', 0, "1\n2\n")

    # Indentation flags & precedence
    chk("indent_tab", ["--tab", "."], '{"a":1}\n', 0, '{\n\t"a": 1\n}\n')
    chk("indent_4", ["--indent", "4", "."], '{"a":1}\n', 0, '{\n    "a": 1\n}\n')
    chk("indent_0", ["--indent", "0", "."], '{"a":[1],"b":2}\n', 0, '{\n"a": [\n1\n],\n"b": 2\n}\n')
    chk("indent_neg0", ["--indent", "-0", "."], "[1]\n", 0, "[\n1\n]\n")
    chk("indent_neg1_tab", ["--indent", "-1", "."], "[1]\n", 0, "[\n\t1\n]\n")
    chk("tab_then_indent4", ["--tab", "--indent", "4", "."], '{"a":[1]}\n', 0, '{\n    "a": [\n        1\n    ]\n}\n')
    chk("indent4_then_tab", ["--indent", "4", "--tab", "."], '{"a":[1]}\n', 0, '{\n\t"a": [\n\t\t1\n\t]\n}\n')
    for bad_ind in ["-", "+", "abc", "8", "-2", "", "999999999999999999999999"]:
        chk(f"indent_bad_{bad_ind}", ["--indent", bad_ind, "."], "[1]\n", 2, "")
    chk("unknown_flag", ["--bogus", "."], "1\n", 2, "")
    chk("compact_eq_bad", ["--compact-output=true", "."], "1\n", 2, "")

    # --arg, --argjson, --args, --jsonargs, repeated first-wins & $ARGS protection
    chk("arg_argjson", ["-nc", "--arg", "x", "hi", "--argjson", "n", "7", "{x:$x,n:$n}"], "", 0, '{"x":"hi","n":7}\n')
    chk("repeat_arg_first_wins", ["-nc", "[$x, $ARGS.named]", "--arg", "x", "1", "--arg", "x", "2"], "", 0, '["1",{"x":"1"}]\n')
    chk("arg_ARGS_protected", ["-nc", "$ARGS", "--arg", "ARGS", "foo"], "", 0, '{"positional":[],"named":{"ARGS":"foo"}}\n')
    chk("args_positional", ["-nc", "$ARGS.positional", "--args", "a", "b"], "", 0, '["a","b"]\n')
    chk("jsonargs", ["-nc", "$ARGS.positional", "--jsonargs", "1", '{"k":2}'], "", 0, '[1,{"k":2}]\n')
    chk("argjson_bom", ["-nc", "--argjson", "a", "\ufeff1", "$a"], "", 0, "1\n")

    # --raw-output0 & NUL rejection & precedence with -j/-r
    chk("raw_output0", ["--raw-output0", ".[]"], b'["a","b"]\n', 0, b"a\x00b\x00", binary_mode=True)
    chk("raw_output0_with_j", ["--raw-output0", "-j", "."], b'"a" "b"\n', 0, b"a\x00b\x00", binary_mode=True)
    chk("raw_output0_after_j", ["-j", "--raw-output0", "."], b'"a" "b"\n', 0, b"a\x00b\x00", binary_mode=True)
    chk("raw_output0_with_r", ["--raw-output0", "-r", "."], b'"a" "b"\n', 0, b"a\x00b\x00", binary_mode=True)
    chk("raw_output0_nul_err", ["--raw-output0", "."], b'"a\\u0000b"\n', 5, b"", binary_mode=True)

    # -R raw input: keeps CR, replaces invalid UTF-8 with U+FFFD, streams across files
    chk("R_keeps_CR", ["-Rc", "."], b"a\r\nb\r\n", 0, b'"a\\r"\n"b\\r"\n', binary_mode=True)
    chk("R_bad_utf8", ["-Rc", "."], b"\xff\n", 0, b'"\xef\xbf\xbd"\n', binary_mode=True)
    f1 = d / "f1.txt"
    f2 = d / "f2.txt"
    f1.write_text("a\nb")
    f2.write_text("c\nd\n")
    chk("R_across_files", ["-Rc", ".", str(f1), str(f2)], "", 0, '"a"\n"bc"\n"d"\n')
    chk("Rs_across_files", ["-Rsc", ".", str(f1), str(f2)], "", 0, '"a\\nbc\\nd\\n"\n')

    # -f, --slurpfile, --rawfile, and UTF-8 BOM handling
    flt = d / "filter.jq"
    flt.write_text("{x: .a, s: ($sf | add), r: $rf}")
    sf = d / "nums.json"
    sf.write_text("10\n20\n")
    rf = d / "raw.txt"
    rf.write_text("rawdata")
    chk("file_flags", ["-c", "-f", str(flt), "--slurpfile", "sf", str(sf), "--rawfile", "rf", str(rf)], '{"a":5}\n', 0, '{"x":5,"s":30,"r":"rawdata"}\n')
    chk("f_empty_path", ["-f", ""], "1\n", 2, "")

    bom_one = d / "bom_one.json"
    bom_empty = d / "bom_empty.json"
    bom_two = d / "bom_two.json"
    empty_f = d / "empty.json"
    bom_one.write_bytes(b'\xef\xbb\xbf{"a":1}\n')
    bom_empty.write_bytes(b"\xef\xbb\xbf")
    bom_two.write_bytes(b"\xef\xbb\xbf1\n\xef\xbb\xbf2\n")
    empty_f.write_text("")
    chk("bom_stdin", ["-c", "."], b'\xef\xbb\xbf{"a":1}\n', 0, b'{"a":1}\n', binary_mode=True)
    chk("bom_only", ["-c", "."], b"\xef\xbb\xbf", 0, b"", binary_mode=True)
    chk("bom_mid_err", ["-c", "."], b'{"a":1} \xef\xbb\xbf{"b":2}\n', 5, b'{"a":1}\n', binary_mode=True)
    chk("bom_raw_kept", ["-Rc", "."], b"\xef\xbb\xbfa", 0, b'"\xef\xbb\xbfa"\n', binary_mode=True)
    chk("bom_second_file", ["-c", ".", str(empty_f), str(bom_one)], "", 0, '{"a":1}\n')
    chk("bom_slurpfile", ["-nc", "--slurpfile", "a", str(bom_one), "$a"], "", 0, '[{"a":1}]\n')
    chk("bom_slurpfile_empty", ["-nc", "--slurpfile", "a", str(bom_empty), "$a"], "", 0, "[]\n")
    chk("bom_slurpfile_two", ["-nc", "--slurpfile", "a", str(bom_two), "$a"], "", 2, "")
    chk("bom_rawfile_kept", ["-nc", "--rawfile", "a", str(bom_one), "$a"], b"", 0, b'"\xef\xbb\xbf{\\"a\\":1}\\n"\n', binary_mode=True)

    # Multi-doc error recovery, -e witness, multi-file missing continue, streaming flush
    chk("multi_doc_recover", ["-c", ".[]"], '1 2 {"a":3}\n', 0, "3\n")
    chk("multi_doc_last_err", ["-c", ".[]"], '{"a":3} 1\n', 5, "3\n")
    chk("multi_doc_err_then_empty_e", ["-ce", ".[]"], "1 []\n", 4, "")
    chk("multi_doc_fast_clears_err", ["-c", ".a"], '1\n{"a":3}\n', 0, "3\n")
    chk("fault_keeps_prior_stdout", ["-n", "1, (1/0)"], "", 5, "1\n")
    chk("fault_forgets_e_witness", ["-ce", "if .==1 then 1, (1/0) else empty end"], "1\n2\n", 4, "1\n")
    chk("fault_restores_e_witness", ["-ce", "if .==1 then 1, (1/0) else 2 end"], "1\n2\n", 0, "1\n2\n")
    chk("err_payload_no_leak", ["-c", 'if . == 1 then error({"a":1}) else try (1/0) catch type end'], "1\nnull\n", 0, '"string"\n')

    ok_file = d / "ok.json"
    ok_file.write_text('{"a":1}\n')
    bad_ndjson = d / "bad.ndjson"
    bad_ndjson.write_text('{"a":1}\nNOTJSON\n{"a":4}\n')
    chk("missing_file_continues", ["-c", ".a", str(d / "missing.json"), str(ok_file)], "", 2, "1\n")
    chk("ndjson_flush_before_err", ["-c", ".a", str(bad_ndjson)], "", 5, "1\n")
    chk("ndjson_id_flush_before_err", ["-c", ".", str(bad_ndjson)], "", 5, '{"a":1}\n')
    chk("slurp_withholds_on_err", ["-sc", "map(.a)"], '{"a":1}\nNOTJSON\n', 5, "")

    # 0x7F DEL escaping on both fast path & general path
    chk("del_0x7f_json", ["-c", "."], b'"\x7f"\n', 0, b'"\\u007f"\n', binary_mode=True)
    chk("del_0x7f_raw", ["-r", "."], b'"\x7f"\n', 0, b"\x7f\n", binary_mode=True)

    # Exit status codes, --version/--help ordering, strict @base64d
    chk("exit_e_true", ["-e", "."], "true\n", 0)
    chk("exit_e_false", ["-e", "."], "false\n", 1)
    chk("exit_e_null", ["-e", "."], "null\n", 1)
    chk("exit_e_empty", ["-e", "empty"], "1\n", 4)
    chk("compile_err", ["[unclosed"], "null\n", 3)
    chk("parse_err", ["."], "{invalid", 5)
    chk("version", ["--version"], "", 0)
    chk("help", ["--help"], "", 0)
    chk("ver_then_bad_arg", ["--version", "--argjson", "x", "{"], "", 0)
    chk("bad_arg_then_ver", ["--argjson", "x", "{", "--version"], "", 2, "")
    chk("dup_arg_then_ver", ["--arg", "x", "1", "--argjson", "x", "{", "--version"], "", 0)
    for bad_b64 in ['"a=bc"', '"ab cd"', '"a"', '"ab$c"']:
        chk(f"bad_b64_{bad_b64}", ["-c", "@base64d"], bad_b64 + "\n", 5)

    def run_cli_one(item):
        name, args, inp, want_rc, want_out, binary_mode = item
        if binary_mode:
            rc, out, err = run_cmd_bytes(binary, args, inp)
        else:
            rc, out, err = run_cmd(binary, args, inp)
        if rc != want_rc:
            return f"{name}: rc={rc} != {want_rc}, err={err!r}"
        if want_out is not None and out != want_out:
            return f"{name}: got={out!r} != want={want_out!r}"
        return None

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        errs = [e for e in ex.map(run_cli_one, checks_list) if e is not None]
    if errs:
        raise AssertionError("\n  ".join(errs[:10]))

    return f"{len(checks_list)} CLI/IO/BOM/recovery checks"


def suite_fast_paths_and_parallel(binary, tmp):
    d = Path(tmp) / "fast"
    d.mkdir(exist_ok=True)
    checks = 0

    # 1. Fast-array rollback, duplicate keys, escaped duplicate keys, wide objects (from bjq fast_array_whole_tests)
    late = d / "late.json"
    late.write_text('{"items":[{"name":"item00001"},{"name":{"a":1}},{"name":"line\\ntwo"},{}]}')
    rc, out, err = run_cmd(binary, ["-r", ".items[].name", str(late)])
    assert rc == 0 and err == "" and out == 'item00001\n{\n  "a": 1\n}\nline\ntwo\nnull\n', f"late rollback: {rc} {out!r} {err!r}"
    checks += 1

    bad_arr = d / "bad_arr.json"
    bad_arr.write_text('{"items":[{"name":"item00001"},;]}')
    rc, out, _ = run_cmd(binary, ["-r", ".items[].name", str(bad_arr)])
    assert rc != 0 and out == "", f"bad_arr rollback: rc={rc} out={out!r}"
    checks += 1

    nd_bom = d / "nd_bom.json"
    nd_bom.write_bytes(b'\xef\xbb\xbf{"items":[{"name":"p"}]}\n{"items":[{"name":"q"}]}\n')
    rc, out, err = run_cmd(binary, ["-r", ".items[].name", str(nd_bom)])
    assert rc == 0 and err == "" and out == "p\nq\n"
    checks += 1

    kl_esc = d / "kl_esc.json"
    kl_esc.write_text('{"a\\u0062":1,"ab":2}\n')
    rc, out, _ = run_cmd(binary, ["keys_unsorted | length", str(kl_esc)])
    assert rc == 0 and out == "1\n"
    checks += 1

    pretty_nd = d / "pretty_nd.jsonl"
    pretty_nd.write_text('{"a":1}\n{"a\\u0062":1,"ab":2}\n{"ab":1,"a\\u0062":2}\n')
    rc, out, _ = run_cmd(binary, [".", str(pretty_nd)])
    assert rc == 0 and out == '{\n  "a": 1\n}\n{\n  "ab": 2\n}\n{\n  "ab": 2\n}\n'
    checks += 1

    map_dup = d / "map_dup.json"
    map_dup.write_text('[{"id":1,"score":60,"id":9}]\n')
    rc, out, _ = run_cmd(binary, ["-c", "[.[] | {id, score}]", str(map_dup)])
    assert rc == 0 and out == '[{"id":9,"score":60}]\n'
    checks += 1

    # 33-key & 65-key wide objects with duplicate collapse and -cS
    wide33 = "{" + ",".join(f'"prefix00_{32-i:02d}":1' for i in range(33)) + ',"prefix00_17":2}'
    rc, out, _ = run_cmd(binary, ["-c", "length"], wide33 + "\n")
    assert rc == 0 and out == "33\n"
    checks += 1

    wide65 = "{" + ",".join(f'"k{64-i:02d}":{64-i}' for i in range(65)) + "}"
    rc, out, _ = run_cmd(binary, ["-cS", "."], wide65 + "\n")
    assert rc == 0 and out.startswith('{"k00":0,"k01":1,') and out.endswith(',"k64":64}\n')
    checks += 1

    # 2. O(n) update, iterative until, and lazy first() short-circuiting
    perf_cases = [
        ("on_update_arr", ["-nc", "[range(0; 10000)] | .[] |= . + 1 | .[0] + .[9999]"], "", "10001\n"),
        ("iter_until", ["-nc", "0 | until(. == 5000; . + 1)"], "", "5000\n"),
        ("lazy_pow", ["-nc", "first(pow(2; repeat(3)))"], "", "8\n"),
        ("lazy_obj", ["-nc", "first({x: repeat(1)})"], "", '{"x":1}\n'),
        ("lazy_path", ["-nc", "first(path(.[range(1000000000)]))"], "[]\n", "[0]\n"),
    ]
    for name, args, inp, want in perf_cases:
        rc, out, err = run_cmd(binary, args, inp)
        assert rc == 0 and out == want, f"{name}: rc={rc} out={out!r} err={err!r}"
        checks += 1

    # 3. > 3 MiB NDJSON & 12,000-element JSON array (verifies parallel order + SIMD fast paths + live differential parity)
    ndjson = d / "big.ndjson"
    arr = d / "big_arr.json"
    n_rows = 24000
    with open(ndjson, "w") as f:
        for i in range(n_rows):
            st = "error" if i % 7 == 0 else "ok"
            f.write(
                f'{{"id":{i},"status":"{st}","user":{{"name":"user_{i}","role":"r{i%5}"}},'
                f'"metrics":{{"latency_ms":{(i*37)%200}}},"pad":"xxxxxxxxxxxxxxxxxxxxxxxx"}}\n'
            )

    with open(arr, "w") as f:
        f.write("[\n")
        for i in range(12000):
            st = "error" if i % 7 == 0 else "ok"
            comma = "," if i < 11999 else ""
            f.write(f'{{"id":{i},"status":"{st}","user":{{"name":"u{i}"}},"v":"a\\"b\\\\c"}}{comma}\n')
        f.write("]\n")

    err_count = (12000 + 6) // 7
    err_sum = sum(i for i in range(12000) if i % 7 == 0)

    workloads = [
        ("ndjson_proj", ["-r", ".user.name", str(ndjson)]),
        ("ndjson_select", ["-r", 'select(.status == "error") | .user.name', str(ndjson)]),
        ("ndjson_vm_parallel", ["-c", "{id:.id, u:.user.name, slow:(.metrics.latency_ms>50)}", str(ndjson)]),
        ("arr_length_simd", ["-c", "length", str(arr)]),
        ("arr_select_proj", ["-r", '.[] | select(.status == "error") | .user.name', str(arr)]),
        ("arr_map_select_add", ["-c", 'map(select(.status == "error") | .id) | add', str(arr)]),
    ]
    def run_workload(item):
        name, args = item
        rc, out, err = run_cmd(binary, args)
        if rc != 0:
            return f"{name}: rc={rc}, err={err!r}"
        if name == "arr_length_simd":
            if out != "12000\n":
                return f"{name}: got {out!r}"
        elif name == "arr_map_select_add":
            if out != f"{err_sum}\n":
                return f"{name}: got {out!r} != {err_sum}"
        elif name == "arr_select_proj":
            lines = out.splitlines()
            if len(lines) != err_count or lines[0] != "u0" or lines[-1] != f"u{(err_count-1)*7}":
                return f"{name}: bad output len={len(lines)}"
        elif name == "ndjson_proj":
            lines = out.splitlines()
            if len(lines) != n_rows or lines[0] != "user_0" or lines[-1] != f"user_{n_rows-1}":
                return f"{name}: bad output len={len(lines)}"
        elif name == "ndjson_select":
            lines = out.splitlines()
            if len(lines) != (n_rows + 6) // 7 or lines[0] != "user_0":
                return f"{name}: bad output len={len(lines)}"
        elif name == "ndjson_vm_parallel":
            lines = out.splitlines()
            if len(lines) != n_rows or lines[0] != '{"id":0,"u":"user_0","slow":false}':
                return f"{name}: bad output len={len(lines)}"
        # Live differential check against jq (and bjq) when installed on PATH
        if JQ:
            rc2, out2, err2 = run_cmd(JQ, args)
            if rc2 != 0 or out != out2:
                return f"{name} vs jq mismatch! rc2={rc2} err2={err2!r}"
        if BJQ and name in ("ndjson_proj", "ndjson_select", "arr_length_simd"):
            rc3, out3, err3 = run_cmd(BJQ, args)
            if rc3 != 0 or out != out3:
                return f"{name} vs bjq mismatch! rc3={rc3} err3={err3!r}"
        return None

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(workloads)) as ex:
        werrs = [e for e in ex.map(run_workload, workloads) if e is not None]
    if werrs:
        raise AssertionError("\n  ".join(werrs))
    checks += len(workloads)

    # 4. FAST_STEP_OBJ_PROJ + 256 KiB single-threaded streaming NDJSON edge-case suite
    proj_cases = [
        ("proj_shorthand", ["-c", "{id, level, ms}"],
         '{"id":1,"level":"info","status":200,"ms":12}\n',
         '{"id":1,"level":"info","ms":12}\n'),
        ("proj_dup_keys", ["-c", "{id, level, ms}"],
         '{"id":1,"level":"info","ms":5,"id":9,"level":"err","ms":99}\n',
         '{"id":9,"level":"err","ms":99}\n'),
        ("proj_dup_escaped_keys", ["-c", "{id, level, ms}"],
         '{"id":1,"\\u0069d":42,"l\\u0065vel":"warn","ms":7}\n',
         '{"id":42,"level":"warn","ms":7}\n'),
        ("proj_missing_null", ["-c", "{id, missing, nested: .user.missing}"],
         '{"id":3,"user":{"name":"a"}}\n',
         '{"id":3,"missing":null,"nested":null}\n'),
        ("proj_nested_and_lit", ["-c", '{id: .id, u: .user.name, t0: .tags[0], tag: "ok", n: 42}'],
         '{"id":5,"user":{"name":"bob"},"tags":["x","y"]}\n',
         '{"id":5,"u":"bob","t0":"x","tag":"ok","n":42}\n'),
        ("proj_sort_keys_S", ["-cS", "{ms, level, id, meta}"],
         '{"id":1,"level":"ok","ms":3,"meta":{"z":1,"a":2}}\n',
         '{"id":1,"level":"ok","meta":{"a":2,"z":1},"ms":3}\n'),
        ("proj_del_and_escapes", ["-c", "{a, b, c}"],
         '{"a":"hi\x7fdel","b":"a\\u0062c","c":"line1\\n\\"q\\""}\n',
         '{"a":"hi\\u007fdel","b":"abc","c":"line1\\n\\"q\\""}\n'),
        ("proj_select_filter", ["-c", "select(.status >= 400) | {id, level, ms}"],
         '{"id":1,"status":200,"level":"info","ms":1}\n'
         '{"id":2,"status":404,"level":"warn","ms":8}\n'
         '{"id":3,"status":500,"level":"error","ms":99,"status":200}\n'
         '{"id":4,"status":200,"level":"error","ms":15,"status":503}\n',
         '{"id":2,"level":"warn","ms":8}\n{"id":4,"level":"error","ms":15}\n'),
        ("proj_null_input", ["-c", "{id, level}"],
         'null\n',
         '{"id":null,"level":null}\n'),
        ("proj_arr_iter", ["-c", '.[] | select(.status >= 400) | {id, u: .user.name}'],
         '[{"id":1,"status":200,"user":{"name":"a"}},{"id":2,"status":500,"user":{"name":"b"}}]\n',
         '{"id":2,"u":"b"}\n'),
    ]
    for name, args, inp, want in proj_cases:
        rc, out, err = run_cmd(binary, args, inp)
        assert rc == 0 and out == want, f"{name}: rc={rc} out={out!r} want={want!r} err={err!r}"
        checks += 1

    # Malformed JSON & non-object error fallback on FAST_STEP_OBJ_PROJ
    for name, args, inp in [
        ("proj_bad_semi", ["-c", "{id, level}"], '{"id":1,"level":"a",;}\n'),
        ("proj_bad_trailing_comma", ["-c", "{id, level}"], '{"id":1,"level":"a",}\n'),
        ("proj_bad_non_obj", ["-c", "{id, level}"], '123\n'),
        ("proj_bad_long_semi", ["-c", "select(.status >= 400) | {id, level, ms}"],
         '{"id":1,"status":500,"level":"error","ms":10,"pad":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",;}\n'),
    ]:
        rc, out, _ = run_cmd(binary, args, inp)
        assert rc != 0 and out == "", f"{name}: expected error with empty stdout, got rc={rc} out={out!r}"
        checks += 1

    # Streaming > 256 KiB NDJSON with --threads 1 (BOM + multi-chunk carry + huge >256 KiB single line)
    stream_nd = d / "stream_1t.ndjson"
    with open(stream_nd, "wb") as f:
        f.write(b"\xef\xbb\xbf")
        for i in range(4000):
            st = 500 if i % 10 == 0 else 200
            f.write(
                f'{{"id":{i},"level":"lvl_{i%3}","status":{st},"ms":{i%97},'
                f'"user":{{"name":"usr_{i}"}},"pad":"pppppppppppppppppppppppppppppp"}}\n'.encode()
            )
    rc, out1, err1 = run_cmd(binary, ["--threads", "1", "-c", "select(.status >= 400) | {id, level, ms}", str(stream_nd)])
    assert rc == 0 and err1 == "", f"stream_1t_proj: rc={rc} err={err1!r}"
    lines = out1.splitlines()
    assert len(lines) == 400 and lines[0] == '{"id":0,"level":"lvl_0","ms":0}' and lines[-1] == '{"id":3990,"level":"lvl_0","ms":13}'
    checks += 1

    rc, out2, err2 = run_cmd(binary, ["--threads", "1", "-r", "select(.status == 500) | .user.name", str(stream_nd)])
    assert rc == 0 and err2 == "", f"stream_1t_sel: rc={rc} err={err2!r}"
    lines2 = out2.splitlines()
    assert len(lines2) == 400 and lines2[0] == "usr_0" and lines2[-1] == "usr_3990"
    checks += 1

    # Single NDJSON line > 256 KiB (verifies dynamic streaming chunk growth)
    big_line = d / "big_line.ndjson"
    big_pad = "x" * 300_000
    big_line.write_text(f'{{"id":1,"pad":"{big_pad}","level":"giant","ms":7}}\n{{"id":2,"level":"small","ms":9}}\n')
    rc, out3, err3 = run_cmd(binary, ["--threads", "1", "-c", "{id, level, ms}", str(big_line)])
    assert rc == 0 and err3 == "" and out3 == '{"id":1,"level":"giant","ms":7}\n{"id":2,"level":"small","ms":9}\n', f"big_line: {rc} {out3!r} {err3!r}"
    checks += 1

    return f"{checks} fast-path/rollback/scale/parallel checks"


def suite_stream(binary, tmp):
    d = Path(tmp) / "stream"
    d.mkdir(exist_ok=True)
    checks = 0

    stream_cases = [
        # Scalars & empties
        ("scalar_int", ["-c", "--stream", "."], "42\n", "[[],42]\n", 0),
        ("scalar_str", ["-c", "--stream", "."], '"hi"\n', '[[],"hi"]\n', 0),
        ("scalar_true", ["-c", "--stream", "."], "true\n", "[[],true]\n", 0),
        ("scalar_false", ["-c", "--stream", "."], "false\n", "[[],false]\n", 0),
        ("scalar_null", ["-c", "--stream", "."], "null\n", "[[],null]\n", 0),
        ("empty_arr", ["-c", "--stream", "."], "[]\n", "[[],[]]\n", 0),
        ("empty_obj", ["-c", "--stream", "."], "{}\n", "[[],{}]\n", 0),
        # Nested arrays & objects
        (
            "nested_mixed",
            ["-c", "--stream", "."],
            '{"a":[1,{"b":true},[]],"c":{}}\n',
            '[["a",0],1]\n[["a",1,"b"],true]\n[["a",1,"b"]]\n[["a",2],[]]\n[["a",2]]\n[["c"],{}]\n[["c"]]\n',
            0,
        ),
        (
            "nested_arr",
            ["-c", "--stream", "."],
            "[[1,2],[3]]\n",
            "[[0,0],1]\n[[0,1],2]\n[[0,1]]\n[[1,0],3]\n[[1,0]]\n[[1]]\n",
            0,
        ),
        (
            "nested_empty_arr",
            ["-c", "--stream", "."],
            "[[[]]]\n",
            "[[0,0],[]]\n[[0,0]]\n[[0]]\n",
            0,
        ),
        (
            "nested_obj_arr",
            ["-c", "--stream", "."],
            '{"a":{"b":1,"c":2},"d":[10]}\n',
            '[["a","b"],1]\n[["a","c"],2]\n[["a","c"]]\n[["d",0],10]\n[["d",0]]\n[["d"]]\n',
            0,
        ),
        # Duplicate & escaped keys
        (
            "dup_keys",
            ["-c", "--stream", "."],
            '{"a":1,"b":2,"a":3}\n',
            '[["a"],1]\n[["b"],2]\n[["a"],3]\n[["a"]]\n',
            0,
        ),
        (
            "escaped_keys",
            ["-c", "--stream", "."],
            '{"a\\nb":"c\\td","\\u0061":1}\n',
            '[["a\\nb"],"c\\td"]\n[["a"],1]\n[["a"]]\n',
            0,
        ),
        # Multi-document / NDJSON
        (
            "ndjson",
            ["-c", "--stream", "."],
            '{"a":1}\n{"b":2}\n',
            '[["a"],1]\n[["a"]]\n[["b"],2]\n[["b"]]\n',
            0,
        ),
        ("concat_scalars", ["-c", "--stream", "."], "1 2 3\n", "[[],1]\n[[],2]\n[[],3]\n", 0),
        # Filtering, raw output, exit status, slurp, round-trip, truncate_stream
        (
            "select_len2",
            ["-c", "--stream", "select(length==2)"],
            '{"a":[1,{"b":true},[]],"c":{}}\n',
            '[["a",0],1]\n[["a",1,"b"],true]\n[["a",2],[]]\n[["c"],{}]\n',
            0,
        ),
        (
            "raw_leaves",
            ["-r", "--stream", "select(length==2) | .[1]"],
            '{"a":"hello","b":"world"}\n',
            "hello\nworld\n",
            0,
        ),
        (
            "roundtrip_fromstream",
            ["-cn", "--stream", "fromstream(inputs)"],
            '42\n"hi"\n[]\n{}\n{"a":[1,{"b":true},[]],"c":{}}\n[[1,2],[3]]\n[[[]]]\n',
            '42\n"hi"\n[]\n{}\n{"a":[1,{"b":true},[]],"c":{}}\n[[1,2],[3]]\n[[[]]]\n',
            0,
        ),
        (
            "roundtrip_dup_keys",
            ["-cn", "--stream", "fromstream(inputs)"],
            '{"a":1,"b":2,"a":3}\n',
            '{"a":3,"b":2}\n',
            0,
        ),
        (
            "truncate_stream_dot",
            ["-c", "--stream", "truncate_stream(.)"],
            '{"a":[1,2],"b":3}\n',
            "",
            0,
        ),
        (
            "truncate_stream_fromstream_null",
            ["-cn", "--stream", "fromstream(truncate_stream(inputs))"],
            '[[1,2],[3,4]]\n',
            "[[1,2],[3,4]]\n",
            0,
        ),
        (
            "truncate_stream_fromstream_1",
            ["-cn", "--stream", "fromstream(1|truncate_stream(inputs))"],
            '[[1,2],[3,4]]\n',
            "[1,2]\n[3,4]\n",
            0,
        ),
        (
            "truncate_stream_1_obj",
            ["-cn", "--stream", "fromstream(1|truncate_stream(inputs))"],
            '{"a":[1,2],"b":3}\n',
            "[1,2]\n",
            0,
        ),
        (
            "slurp_stream",
            ["-cs", "--stream", "."],
            '{"a":1}\n{"b":2}\n',
            '[[["a"],1],[["a"]],[["b"],2],[["b"]]]\n',
            0,
        ),
        ("slurp_stream_empty", ["-cs", "--stream", "."], "", "[]\n", 0),
        ("exit_status_false", ["-ce", "--stream", ".[1]"], "false\n", "false\n", 1),
        ("exit_status_true", ["-ce", "--stream", "."], "false\n", "[[],false]\n", 0),
        ("exit_status_empty", ["-ce", "--stream", "empty"], "1\n", "", 4),
        ("raw_input_ignores_stream", ["-cR", "--stream", "."], "a\nb\n", '"a"\n"b"\n', 0),
        ("sort_keys_stream", ["-cS", "--stream", "."], '{"b":1,"a":2}\n', '[["b"],1]\n[["a"],2]\n[["a"]]\n', 0),
        ("unbuffered_stream", ["-c", "--stream", "--unbuffered", "."], '{"a":1}\n{"b":2}\n', '[["a"],1]\n[["a"]]\n[["b"],2]\n[["b"]]\n', 0),
        (
            "mid_doc_error_streams_prefix",
            ["-c", "--stream", "."],
            '{"a":[1,2], "b": bad}\n',
            '[["a",0],1]\n[["a",1],2]\n[["a",1]]\n',
            5,
        ),
        (
            "slurp_error_withholds",
            ["-cs", "--stream", "."],
            '{"a":1}\n{"b":\n',
            "",
            5,
        ),
        (
            "event_error_continues",
            ["-c", "--stream", 'if .[0] == ["a"] and length == 2 then error("boom") else . end'],
            '{"a":1,"b":2}\n',
            '[["b"],2]\n[["b"]]\n',
            0,
        ),
        (
            "halt_stops_stream",
            ["-c", "--stream", 'if .[0] == ["a"] then halt else . end'],
            '{"a":1,"b":2}\n',
            "",
            0,
        ),
        (
            "deep_nesting_50",
            ["-c", "--stream", "select(length==2) | .[1]"],
            '{"k":' * 50 + "7" + "}" * 50 + "\n",
            "7\n",
            0,
        ),
    ]

    for name, args, inp, want_out, want_rc in stream_cases:
        rc, out, err = run_cmd(binary, args, inp)
        assert rc == want_rc and out == want_out, (
            f"stream {name}: rc={rc} (want {want_rc}) out={out!r} (want {want_out!r}) err={err!r}"
        )
        if JQ:
            rc2, out2, err2 = run_cmd(JQ, args, inp)
            assert rc == rc2 and out == out2, (
                f"stream {name} vs jq mismatch: cjq=({rc},{out!r}) jq=({rc2},{out2!r}) err2={err2!r}"
            )
        checks += 1

    # Multi-file streaming + round-trip
    f1 = d / "s1.json"
    f2 = d / "s2.json"
    f1.write_text('{"a":1,"b":[2,3]}\n')
    f2.write_text('{"c":{"d":true}}\n42\n')
    for name, args in [
        ("multifile_stream", ["-c", "--stream", ".", str(f1), str(f2)]),
        ("multifile_slurp_stream", ["-cs", "--stream", ".", str(f1), str(f2)]),
        ("multifile_roundtrip", ["-cn", "--stream", "fromstream(inputs)", str(f1), str(f2)]),
    ]:
        rc, out, err = run_cmd(binary, args)
        assert rc == 0 and err == "", f"{name}: rc={rc} err={err!r}"
        if JQ:
            rc2, out2, _ = run_cmd(JQ, args)
            assert rc == rc2 and out == out2, f"{name} vs jq mismatch"
        checks += 1

    # --unbuffered --stream over a real pipe with split multi-line chunks
    proc = subprocess.Popen(
        [binary, "-c", "--stream", "--unbuffered", "."],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    proc.stdin.write(b'{\n  "a": [\n')
    proc.stdin.flush()
    time.sleep(0.03)
    proc.stdin.write(b'    1,\n    2\n  ]\n}\n')
    proc.stdin.flush()
    lines = [proc.stdout.readline() for _ in range(4)]
    proc.stdin.close()
    rem = proc.stdout.read()
    rc = proc.wait(timeout=5)
    got = b"".join(lines) + rem
    assert rc == 0 and got == b'[["a",0],1]\n[["a",1],2]\n[["a",1]]\n[["a"]]\n', f"pipe stream: rc={rc} got={got!r}"
    checks += 1

    # > 600 KiB single JSON document with > 280 KiB string spanning multiple 256 KiB chunks,
    # escapes/surrogates near chunk boundaries, and regular-file vs stdin byte-for-byte parity.
    giant_str_raw = (
        ("a" * 60000)
        + "\\uD83D\\uDE00\\n\\\"\\\\"
        + ("b" * 195000)
        + "\\uD83D\\uDE00\\t\\r"
        + ("c" * 35000)
    )
    assert len(giant_str_raw) > 280 * 1024
    big_items = [
        '{"id":0,"giant":"' + giant_str_raw + '","ok":true,"n":-1.25E-10,"z":-0}',
    ]
    for idx in range(1, 5200):
        big_items.append(
            f'{{"id":{idx},"k_{idx:05d}":"val_{idx:05d}\\n\\u0041","score":{idx}.{(idx * 37) % 1000:03d},"arr":[{idx},null,false]}}'
        )
    big_json_bytes = ("[" + ",".join(big_items) + "]\n").encode("utf-8")
    assert len(big_json_bytes) > 600 * 1024
    big_json_path = d / "big_single.json"
    big_json_path.write_bytes(big_json_bytes)

    for tag, flt_args in [
        ("big_single_dot", ["-c", "--stream", "."]),
        ("big_single_leaves", ["-c", "--stream", "select(length==2) | .[1]"]),
    ]:
        p_file = subprocess.run(
            [binary, *flt_args, str(big_json_path)],
            capture_output=True,
            timeout=30,
        )
        p_stdin = subprocess.run(
            [binary, *flt_args],
            input=big_json_bytes,
            capture_output=True,
            timeout=30,
        )
        assert p_file.returncode == 0 and p_file.stderr == b"", f"{tag} file: rc={p_file.returncode} err={p_file.stderr!r}"
        assert p_stdin.returncode == 0 and p_stdin.stderr == b"", f"{tag} stdin: rc={p_stdin.returncode} err={p_stdin.stderr!r}"
        assert p_file.stdout == p_stdin.stdout, f"{tag}: regular file vs stdin mismatch"
        if JQ:
            p_jq = subprocess.run(
                [JQ, *flt_args, str(big_json_path)],
                capture_output=True,
                timeout=30,
            )
            assert p_jq.returncode == 0 and p_file.stdout == p_jq.stdout, f"{tag}: cjq vs jq mismatch"
        checks += 1

    # > 600 KiB JSONL / multi-doc regular file (with UTF-8 BOM + > 280 KiB string + concatenated docs)
    jsonl_lines = [
        '{"seq":0,"payload":"' + giant_str_raw + '","long_' + ("x" * 60) + '":1234567890123456789}\n',
    ]
    for idx in range(1, 5500):
        sep = "" if (idx % 17 == 0) else "\n"
        jsonl_lines.append(
            f'{{"seq":{idx},"msg":"line_{idx:05d}\\t\\uD83D\\uDE00","val":-{idx}.{(idx * 13) % 100:02d},"e":{{}}}}{sep}'
        )
    big_jsonl_bytes = b"\xef\xbb\xbf" + "".join(jsonl_lines).encode("utf-8")
    assert len(big_jsonl_bytes) > 600 * 1024
    big_jsonl_path = d / "big_multi.jsonl"
    big_jsonl_path.write_bytes(big_jsonl_bytes)

    for tag, flt_args in [
        ("big_jsonl_dot", ["-c", "--stream", "."]),
        ("big_jsonl_leaves", ["-c", "--stream", "select(length==2) | .[1]"]),
        ("big_jsonl_raw", ["-r", "--stream", 'select(length==2 and (.[1] | type) == "string") | .[1]']),
    ]:
        p_file = subprocess.run(
            [binary, *flt_args, str(big_jsonl_path)],
            capture_output=True,
            timeout=30,
        )
        p_stdin = subprocess.run(
            [binary, *flt_args],
            input=big_jsonl_bytes,
            capture_output=True,
            timeout=30,
        )
        assert p_file.returncode == 0 and p_file.stderr == b"", f"{tag} file: rc={p_file.returncode} err={p_file.stderr!r}"
        assert p_stdin.returncode == 0 and p_stdin.stderr == b"", f"{tag} stdin: rc={p_stdin.returncode} err={p_stdin.stderr!r}"
        assert p_file.stdout == p_stdin.stdout, f"{tag}: regular file vs stdin mismatch"
        if JQ:
            p_jq = subprocess.run(
                [JQ, *flt_args, str(big_jsonl_path)],
                capture_output=True,
                timeout=30,
            )
            assert p_jq.returncode == 0 and p_file.stdout == p_jq.stdout, f"{tag}: cjq vs jq mismatch"
        checks += 1

    # Regular-file edge cases: empty, BOM-only, invalid JSON past 256 KiB boundary, -n / -s
    empty_path = d / "empty.json"
    empty_path.write_bytes(b"")
    rc, out, err = run_cmd(binary, ["-c", "--stream", ".", str(empty_path)])
    assert rc == 0 and out == "" and err == "", f"empty reg stream: rc={rc} out={out!r} err={err!r}"
    rc, out, err = run_cmd(binary, ["-ce", "--stream", ".", str(empty_path)])
    assert rc == 4 and out == "" and err == "", f"empty reg stream -e: rc={rc}"
    checks += 2

    bom_only_path = d / "bom_only.json"
    bom_only_path.write_bytes(b"\xef\xbb\xbf")
    rc, out, err = run_cmd(binary, ["-c", "--stream", ".", str(bom_only_path)])
    assert rc == 0 and out == "" and err == "", f"bom-only reg stream: rc={rc} out={out!r} err={err!r}"
    checks += 1

    bad_big_path = d / "bad_after_256k.jsonl"
    bad_big_path.write_bytes((('{"ok":1}\n' * 30000) + '{"broken": nope}\n').encode("utf-8"))
    rc, out, err = run_cmd(binary, ["-c", "--stream", "select(length==2) | .[1]", str(bad_big_path)])
    assert rc == 5 and out == ("1\n" * 30000) and "parse error" in err, (
        f"bad after 256k: rc={rc} lines={out.count(chr(10))} err={err!r}"
    )
    checks += 1

    rc, out, err = run_cmd(binary, ["-cn", "--stream", ".", str(big_jsonl_path)])
    assert rc == 0 and out == "null\n" and err == "", f"-n --stream reg: rc={rc} out={out!r}"
    checks += 1

    # Mutation safety, reused nested sibling keys, escaped keys, DEL (0x7F), -e, --raw-output0
    extra_stream_cases = [
        (
            "mutate_path_elem",
            ["-c", "--stream", 'if (.[0] | length) > 0 then (.[0][0] = "x") else . end'],
            '{"a":{"k":1},"b":{"k":2}}\n',
            '[["x","k"],1]\n[["x","k"]]\n[["x","k"],2]\n[["x","k"]]\n[["x"]]\n',
            0,
        ),
        (
            "mutate_path_append_and_del",
            ["-c", "--stream", '.[0] += ["z"] | del(.[0][0])'],
            '{"a":1,"b":2}\n',
            '[["z"],1]\n[["z"],2]\n[["z"]]\n',
            0,
        ),
        (
            "slurp_stream_reused_keys",
            ["-cs", "--stream", "."],
            '{"a":{"ms":1},"b":{"ms":2}}\n{"ms":3}\n',
            '[[["a","ms"],1],[["a","ms"]],[["b","ms"],2],[["b","ms"]],[["b"]],[["ms"],3],[["ms"]]]\n',
            0,
        ),
        (
            "last_key_close_emits_null",
            ["-c", "--stream", 'select(.[0][-1]=="ms") | .[1]'],
            '{"a":1,"ms":2}\n{"ms":3,"b":4}\n{"x":{"ms":5},"y":{"ms":6}}\n',
            "2\nnull\n3\n5\nnull\n6\nnull\n",
            0,
        ),
        (
            "len2_and_last_key_skips_close",
            ["-c", "--stream", 'select(length==2 and .[0][-1]=="ms") | .[1]'],
            '{"a":1,"ms":2}\n{"ms":3,"b":4}\n{"x":{"ms":5},"y":{"ms":6}}\n',
            "2\n3\n5\n6\n",
            0,
        ),
        (
            "escaped_key_matches_pred",
            ["-c", "--stream", 'select(length==2 and .[0][-1]=="ms") | .[1]'],
            '{"\\u006ds":42,"other":1}\n',
            "42\n",
            0,
        ),
        (
            "del_byte_json_and_raw",
            ["-c", "--stream", "select(length==2) | .[1]"],
            '"a\x7fb"\n',
            '"a\\u007fb"\n',
            0,
        ),
        (
            "del_byte_raw_output",
            ["-r", "--stream", "select(length==2) | .[1]"],
            '"a\x7fb"\n',
            "a\x7fb\n",
            0,
        ),
        (
            "exit_status_last_close_null",
            ["-ce", "--stream", 'select(.[0][-1]=="ms") | .[1]'],
            '{"a":1,"ms":2}\n',
            "2\nnull\n",
            1,
        ),
        (
            "exit_status_last_leaf_truthy",
            ["-ce", "--stream", 'select(length==2 and .[0][-1]=="ms") | .[1]'],
            '{"a":1,"ms":2}\n',
            "2\n",
            0,
        ),
        (
            "exit_status_no_match",
            ["-ce", "--stream", 'select(.[0][-1]=="nope") | .[1]'],
            '{"a":1,"ms":2}\n',
            "",
            4,
        ),
        (
            "overflow_exp_and_neg_zero",
            ["-c", "--stream", "select(length==2) | .[1]"],
            '[-0,1e500,-1e500,{},[]]\n',
            "-0\n1.7976931348623157e+308\n-1.7976931348623157e+308\n{}\n[]\n",
            0,
        ),
        (
            "deep_nested_stream_fast",
            ["-c", "--stream", 'select(length==2 and .[0][-1]=="ms") | .[1]'],
            ('{"ms":' * 50) + "77" + ("}" * 50) + "\n",
            "77\n",
            0,
        ),
    ]
    for name, args, inp, want_out, want_rc in extra_stream_cases:
        rc, out, err = run_cmd(binary, args, inp)
        assert rc == want_rc and out == want_out, (
            f"extra stream {name}: rc={rc} (want {want_rc}) out={out!r} (want {want_out!r}) err={err!r}"
        )
        if JQ and name != "overflow_exp_and_neg_zero":
            rc2, out2, err2 = run_cmd(JQ, args, inp)
            assert rc == rc2 and out == out2, (
                f"extra stream {name} vs jq: cjq=({rc},{out!r}) jq=({rc2},{out2!r}) err2={err2!r}"
            )
        checks += 1

    # --raw-output0 rejects NUL byte inside fast-path leaf string
    rc, out, err = run_cmd(binary, ["--raw-output0", "--stream", "select(length==2) | .[1]", ], '"a\\u0000b"\n')
    assert rc == 5 and "NUL" in err, f"raw-output0 NUL fast stream: rc={rc} err={err!r}"
    checks += 1

    return f"{checks} --stream parity checks"


def suite_wishlist(binary, tmp):
    import stat as stat_mod

    d = Path(tmp) / "wishlist"
    d.mkdir(exist_ok=True)
    checks = 0

    def tmp_leftovers(directory):
        return [p.name for p in directory.iterdir() if ".cjq.tmp." in p.name]

    # 1. -i / --inplace: single file & multi-file atomic editing
    f1 = d / "pkg1.json"
    f2 = d / "pkg2.json"
    f1.write_text('{"name":"a","version":"1.0"}\n')
    f2.write_text('{"name":"b","version":"1.0"}\n')
    rc, out, err = run_cmd(binary, ["-i", "-c", '.version = "2.0"', str(f1), str(f2)])
    assert rc == 0 and out == "" and err == "", f"inplace multi: rc={rc} out={out!r} err={err!r}"
    assert f1.read_text() == '{"name":"a","version":"2.0"}\n'
    assert f2.read_text() == '{"name":"b","version":"2.0"}\n'
    assert not tmp_leftovers(d), f"leftover temp files: {tmp_leftovers(d)}"
    checks += 1

    # --inplace long flag + pretty print + -S sort-keys
    f_pretty = d / "pretty.json"
    f_pretty.write_text('{"z":1,"a":2}\n')
    rc, out, err = run_cmd(binary, ["--inplace", "-S", ".a = 99", str(f_pretty)])
    assert rc == 0 and out == "" and err == ""
    assert f_pretty.read_text() == '{\n  "a": 99,\n  "z": 1\n}\n'
    checks += 1

    # -i refuses stdin / no files / '-' / -n without files
    for tag, args, inp in [
        ("inplace_no_files", ["-i", ".a = 1"], '{"a":0}\n'),
        ("inplace_dash", ["-i", ".a = 1", "-"], '{"a":0}\n'),
        ("inplace_null_no_files", ["-i", "-n", "{a:1}"], ""),
    ]:
        rc, out, err = run_cmd(binary, args, inp)
        assert rc == 2 and out == "" and err != "", f"{tag}: rc={rc} out={out!r} err={err!r}"
        checks += 1

    # -i refuses symlinks and leaves symlink + target completely untouched
    target = d / "real_target.json"
    target.write_text('{"secret":true}\n')
    link = d / "link_target.json"
    os.symlink(target, link)
    rc, out, err = run_cmd(binary, ["-i", ".secret = false", str(link)])
    assert rc == 2 and out == "" and "symlink" in err.lower(), f"inplace symlink: rc={rc} err={err!r}"
    assert link.is_symlink(), "symlink must still be a symlink"
    assert target.read_text() == '{"secret":true}\n', "symlink target must be untouched"
    assert not tmp_leftovers(d)
    checks += 1

    # -i refuses non-regular file (directory)
    subdir = d / "a_dir"
    subdir.mkdir()
    rc, out, err = run_cmd(binary, ["-i", ".", str(subdir)])
    assert rc == 2 and out == "" and err != "", f"inplace dir: rc={rc} err={err!r}"
    checks += 1

    # -i parse error & eval error leave original untouched (same content & inode) and unlink temp file
    bad_f = d / "broken.json"
    bad_f.write_text('{"a": 1}\n{BROKEN\n')
    ino_before = bad_f.stat().st_ino
    rc, out, err = run_cmd(binary, ["-i", "-c", ".a += 1", str(bad_f)])
    assert rc == 5 and out == "" and str(bad_f) in err and "parse error" in err, (
        f"inplace parse err: rc={rc} out={out!r} err={err!r}"
    )
    assert bad_f.read_text() == '{"a": 1}\n{BROKEN\n'
    assert bad_f.stat().st_ino == ino_before
    assert not tmp_leftovers(d)
    checks += 1

    eval_err_f = d / "eval_err.json"
    eval_err_f.write_text('{"a":1}\n{"a":"not_a_number"}\n')
    ino_before = eval_err_f.stat().st_ino
    rc, out, err = run_cmd(binary, ["-i", "-c", ".a / 2", str(eval_err_f)])
    assert rc == 5 and out == "" and err != "", f"inplace eval err: rc={rc} err={err!r}"
    assert eval_err_f.read_text() == '{"a":1}\n{"a":"not_a_number"}\n'
    assert eval_err_f.stat().st_ino == ino_before
    assert not tmp_leftovers(d)
    checks += 1

    # -i preserves permission bits (0640) and strips SUID/SGID/sticky bits (07000)
    perm_f = d / "perm0640.json"
    perm_f.write_text('{"k":1}\n')
    os.chmod(perm_f, 0o640)
    rc, out, err = run_cmd(binary, ["-i", "-c", ".k = 2", str(perm_f)])
    assert rc == 0 and out == "" and err == ""
    assert perm_f.read_text() == '{"k":2}\n'
    assert stat_mod.S_IMODE(perm_f.stat().st_mode) == 0o640
    checks += 1

    suid_f = d / "suid_strip.json"
    suid_f.write_text('{"k":1}\n')
    os.chmod(suid_f, 0o4755)
    before_mode = stat_mod.S_IMODE(suid_f.stat().st_mode)
    if (before_mode & 0o7000) == 0:
        # Fallback to sticky bit if OS/mount ignores SUID for unprivileged users
        os.chmod(suid_f, 0o1755)
        before_mode = stat_mod.S_IMODE(suid_f.stat().st_mode)
    rc, out, err = run_cmd(binary, ["-i", "-c", ".k = 3", str(suid_f)])
    assert rc == 0 and out == "" and err == ""
    assert suid_f.read_text() == '{"k":3}\n'
    after_mode = stat_mod.S_IMODE(suid_f.stat().st_mode)
    assert (after_mode & 0o7000) == 0, f"special bits not stripped: {oct(after_mode)}"
    assert (after_mode & 0o777) == (before_mode & 0o777), (
        f"perm bits changed: before={oct(before_mode)} after={oct(after_mode)}"
    )
    checks += 1

    # 2. -q / --quiet (including pairing with -e, fast-path filters, and --stream)
    ok_f = d / "ok.json"
    ok_f.write_text('{"ok":true,"n":42}\n')
    false_f = d / "false.json"
    false_f.write_text('{"ok":false,"n":0}\n')

    for tag, args, inp, want_rc in [
        ("qe_true_file", ["-qe", ".ok == true", str(ok_f)], "", 0),
        ("qe_false_file", ["-qe", ".ok == true", str(false_f)], "", 1),
        ("qe_null_file", ["-qe", ".missing", str(ok_f)], "", 1),
        ("qe_empty_file", ["-qe", "empty", str(ok_f)], "", 4),
        ("quiet_long_fast", ["--quiet", ".ok", str(ok_f)], "", 0),
        ("quiet_fast_len", ["-q", "length"], "[1,2,3]\n", 0),
        ("quiet_stream_e_true", ["-q", "--stream", "-e", "select(length==2) | .[1]"], '{"a":1}\n', 0),
        ("quiet_stream_e_false", ["-q", "--stream", "-e", "select(length==2) | .[1]"], '{"a":false}\n', 1),
        ("quiet_stream_e_empty", ["-q", "--stream", "-e", "empty"], '{"a":1}\n', 4),
    ]:
        rc, out, err = run_cmd(binary, args, inp)
        assert rc == want_rc and out == "" and err == "", (
            f"{tag}: rc={rc} (want {want_rc}) out={out!r} err={err!r}"
        )
        checks += 1

    # -q still reports parse error on stderr with rc=5 and zero stdout
    rc, out, err = run_cmd(binary, ["-qe", ".", str(bad_f)])
    assert rc == 5 and out == "" and str(bad_f) in err and "parse error" in err
    checks += 1

    # 3. --jsonc: //, /* */, trailing commas, strings untouched, unterminated /*, multi-doc, stdin, -i
    jsonc_content = (
        "// top config comment\n"
        "{\n"
        "  /* multi-line\n"
        "     comment */\n"
        '  "version": "1.0", // inline\n'
        '  "url": "https://example.com/path//notcomment/*stillstr*/",\n'
        '  "arr": [\n'
        '    "/* literal */",\n'
        '    "// literal",\n'
        '    "[1,2,]",\n'
        "  ],\n"
        "}\n"
        "// EOF comment without newline"
    )
    jsonc_f = d / "config.jsonc"
    jsonc_f.write_text(jsonc_content)

    # Strict default MUST reject JSONC
    rc, out, err = run_cmd(binary, ["-c", ".", str(jsonc_f)])
    assert rc == 5 and str(jsonc_f) in err and "parse error" in err, f"strict reject: rc={rc} err={err!r}"
    checks += 1

    # --jsonc accepts file (including fast-path eligible filter `.url`!)
    rc, out, err = run_cmd(binary, ["--jsonc", "-r", ".url", str(jsonc_f)])
    assert rc == 0 and err == "" and out == "https://example.com/path//notcomment/*stillstr*/\n", (
        f"jsonc file .url: rc={rc} out={out!r} err={err!r}"
    )
    rc, out, err = run_cmd(binary, ["--jsonc", "-c", ".arr", str(jsonc_f)])
    assert rc == 0 and err == "" and out == '["/* literal */","// literal","[1,2,]"]\n'
    checks += 1

    # --jsonc on stdin and multi-doc JSONC
    multi_jsonc = '// doc1\n{"a": 1,}\n/* doc2 */\n{"a": 2,}\n// tail'
    rc, out, err = run_cmd(binary, ["--jsonc", "-c", ".a"], multi_jsonc)
    assert rc == 0 and err == "" and out == "1\n2\n", f"jsonc multi stdin: rc={rc} out={out!r} err={err!r}"
    rc, out, err = run_cmd(binary, ["--jsonc", "-cs", "map(.a) | add"], multi_jsonc)
    assert rc == 0 and err == "" and out == "3\n"
    checks += 2

    # --jsonc rejects unterminated /* block comment
    unterm_f = d / "unterm.jsonc"
    unterm_f.write_text('{"a": 1} /* unterminated block comment')
    rc, out, err = run_cmd(binary, ["--jsonc", "-c", ".", str(unterm_f)])
    assert rc == 5 and str(unterm_f) in err and "parse error" in err, (
        f"jsonc unterm: rc={rc} out={out!r} err={err!r}"
    )
    checks += 1

    # Large JSONC (> 8 KiB) bypasses strict Stage-1 SIMD and Zero-DOM fast paths cleanly
    big_jsonc = d / "big.jsonc"
    big_lines = ["// large jsonc file\n", "{\n"]
    for i in range(300):
        big_lines.append(f'  "k_{i:03d}": {i}, /* comment {i} */\n')
    big_lines.append("}\n")
    big_jsonc.write_text("".join(big_lines))
    assert big_jsonc.stat().st_size > 8192
    rc, out, err = run_cmd(binary, ["--jsonc", "-c", ".k_299", str(big_jsonc)])
    assert rc == 0 and err == "" and out == "299\n", f"big jsonc: rc={rc} out={out!r} err={err!r}"
    checks += 1

    # --jsonc combined with -i
    edit_jsonc = d / "edit.jsonc"
    edit_jsonc.write_text(jsonc_content)
    rc, out, err = run_cmd(binary, ["--jsonc", "-i", "-c", '.version = "2.0"', str(edit_jsonc)])
    assert rc == 0 and out == "" and err == "", f"jsonc -i: rc={rc} out={out!r} err={err!r}"
    parsed = json.loads(edit_jsonc.read_text())
    assert parsed["version"] == "2.0"
    assert parsed["url"] == "https://example.com/path//notcomment/*stillstr*/"
    assert parsed["arr"] == ["/* literal */", "// literal", "[1,2,]"]
    checks += 1

    # 4. Filename in parse error messages (named file vs stdin)
    bad1 = d / "bad_named.json"
    bad1.write_text('{"a": [1, 2, ]}\n')
    for tag, args in [
        ("err_fname_fast_fallback", ["-c", ".a", str(bad1)]),
        ("err_fname_vm", ["-c", "keys", str(bad1)]),
        ("err_fname_slurp", ["-cs", ".", str(bad1)]),
        ("err_fname_stream", ["-c", "--stream", ".", str(bad1)]),
        ("err_fname_second_file", ["-c", ".", str(ok_f), str(bad1)]),
    ]:
        rc, _out, err = run_cmd(binary, args)
        assert rc == 5 and f"parse error in {bad1}:" in err, f"{tag}: rc={rc} err={err!r}"
        checks += 1

    # Stdin parse error must NOT include "in -:"
    rc, _out, err = run_cmd(binary, ["-c", "."], "{bad")
    assert rc == 5 and "cjq: parse error:" in err and "in -:" not in err, f"stdin err: {err!r}"
    rc, _out, err = run_cmd(binary, ["-c", ".", "-"], "{bad")
    assert rc == 5 and "cjq: parse error:" in err and "in -:" not in err, f"dash err: {err!r}"
    checks += 2

    return f"{checks} wishlist (-i, -q, --jsonc, error filenames) checks"


def main():
    if len(sys.argv) < 2:
        print("usage: test_integration.py <cjq-binary>", file=sys.stderr)
        return 2
    binary = os.path.abspath(sys.argv[1])
    suites = [
        ("conformance", suite_conformance),
        ("cli_and_io", suite_cli_and_io),
        ("fast_paths_and_parallel", suite_fast_paths_and_parallel),
        ("stream", suite_stream),
        ("wishlist", suite_wishlist),
    ]
    t_start = time.monotonic()
    failures = []
    with tempfile.TemporaryDirectory(prefix="cjq_int_") as tmp:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(suites)) as ex:
            futs = {ex.submit(fn, binary, tmp): name for name, fn in suites}
            for fut in concurrent.futures.as_completed(futs):
                name = futs[fut]
                try:
                    detail = fut.result()
                    print(f"[PASS] {name}: {detail}")
                except Exception as exc:
                    print(f"[FAIL] {name}: {exc}", file=sys.stderr)
                    failures.append((name, exc))
    elapsed = time.monotonic() - t_start
    if failures:
        print(f"cjq integration tests: {len(suites)-len(failures)}/{len(suites)} passed in {elapsed:.2f}s", file=sys.stderr)
        return 1
    print(f"cjq integration tests: {len(suites)}/{len(suites)} suites passed in {elapsed:.2f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
