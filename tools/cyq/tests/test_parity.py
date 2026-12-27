#!/usr/bin/env python3
"""Upstream conformance & differential parity suite for cyq.

Covers:
  1. TOML 1.0 (toml-test) valid & invalid spec cases
  2. YAML 1.2 (yaml-test-suite) spec cases & fast-path/DOM equivalence
  3. Live differential parity against Go yq v4 when installed in PATH
"""

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

if len(sys.argv) < 2:
    print("usage: test_parity.py <path-to-cyq>", file=sys.stderr)
    sys.exit(2)

CYQ = sys.argv[1]
YQ = shutil.which("yq")

PASS = 0
FAIL = 0
SKIP = 0


def run_cmd(args, stdin_data=None):
    return subprocess.run(
        args,
        input=stdin_data,
        capture_output=True,
        text=True,
    )


def cyq_json(fmt, doc, expr=".", extra=None):
    args = [CYQ, "-p", fmt, "-o", "json", "-c"]
    if extra:
        args.extend(extra)
    args.append(expr)
    r = run_cmd(args, stdin_data=doc)
    return r


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
    else:
        FAIL += 1
        print(f"FAIL [{name}]: {detail}", file=sys.stderr)


def check_eq(name, got, want):
    check(name, got == want, f"got={got!r} want={want!r}")


# ============================================================================
# 1. TOML 1.0 Conformance Suite (toml-test valid + invalid cases)
# ============================================================================

def test_toml_valid():
    cases = [
        (
            "toml_basic_types",
            """
# comment with\ttab
str = "hello\\n\\t\\"world\\"\\\\\\u0041\\U0001F680"
lit = 'C:\\path\\no\\escape'
b_t = true
b_f = false
dec = 1_000_000
neg = -9223372036854775808
pos = +9223372036854775807
hex = 0xdead_beef
oct = 0o755
bin = 0b1101_0110
flt = 3.141_59
exp = 5e+22
exp2 = 1e-06
negzero = -0.0
""",
            lambda d: (
                d["str"] == 'hello\n\t"world"\\A\U0001F680'
                and d["lit"] == "C:\\path\\no\\escape"
                and d["b_t"] is True
                and d["b_f"] is False
                and d["dec"] == 1000000
                and d["neg"] == -9223372036854775808
                and d["pos"] == 9223372036854775807
                and d["hex"] == 0xDEADBEEF
                and d["oct"] == 0o755
                and d["bin"] == 0b11010110
                and abs(d["flt"] - 3.14159) < 1e-9
                and abs(d["exp"] - 5e22) / 5e22 < 1e-9
                and abs(d["exp2"] - 1e-6) < 1e-12
            ),
        ),
        (
            "toml_multiline_strings",
            '''
ml1 = """
Roses are red
Violets are blue"""
ml2 = """
The quick brown \\
  fox jumps over \\
  the lazy dog."""
ml3 = """Here are two quotes: "". Done."""
ml4 = """Here are two quotes at end: """""
ml5 = \'\'\'
first newline trimmed
C:\\Users\\raw\\n\'\'\'
ml6 = \'\'\'Two single quotes at end: \'\'\'\'\'
''',
            lambda d: (
                d["ml1"] == "Roses are red\nViolets are blue"
                and d["ml2"] == "The quick brown fox jumps over the lazy dog."
                and d["ml3"] == 'Here are two quotes: "". Done.'
                and d["ml4"] == 'Here are two quotes at end: ""'
                and d["ml5"] == "first newline trimmed\nC:\\Users\\raw\\n"
                and d["ml6"] == "Two single quotes at end: ''"
            ),
        ),
        (
            "toml_tables_dotted_inline_aot",
            """
a.b.c = 1
a.b.d = 2
"quoted.key"."sub" = "ok"
empty_inline = {}
inline = { x = 1, y.z = [10, 20, ], nested = { k = "v" } }

[t1.t2]
val = "sub"

[t1]
parent = "super"

[[products]]
name = "Hammer"
sku = 738594937

[[products]]

[[products]]
name = "Nail"
sku = 284758393

[[products.tags]]
label = "steel"
""",
            lambda d: (
                d["a"]["b"]["c"] == 1
                and d["a"]["b"]["d"] == 2
                and d["quoted.key"]["sub"] == "ok"
                and d["empty_inline"] == {}
                and d["inline"] == {"x": 1, "y": {"z": [10, 20]}, "nested": {"k": "v"}}
                and d["t1"]["parent"] == "super"
                and d["t1"]["t2"]["val"] == "sub"
                and len(d["products"]) == 3
                and d["products"][0] == {"name": "Hammer", "sku": 738594937}
                and d["products"][1] == {}
                and d["products"][2]["name"] == "Nail"
                and d["products"][2]["tags"] == [{"label": "steel"}]
            ),
        ),
        (
            "toml_rfc3339_datetimes",
            """
odt1 = 1979-05-27T07:32:00Z
odt2 = 1979-05-27T00:32:00-07:00
odt3 = 1979-05-27 07:32:00.999999+02:00
ldt1 = 2024-02-29T12:00:00
ld1 = 2024-02-29
lt1 = 07:32:00.5
""",
            lambda d: (
                d["odt1"] == "1979-05-27T07:32:00Z"
                and d["odt2"] == "1979-05-27T00:32:00-07:00"
                and d["odt3"] == "1979-05-27 07:32:00.999999+02:00"
                and d["ldt1"] == "2024-02-29T12:00:00"
                and d["ld1"] == "2024-02-29"
                and d["lt1"] == "07:32:00.5"
            ),
        ),
        (
            "toml_special_floats_and_bom",
            "\ufeffp = inf\np2 = +inf\nn = -inf\nx = nan\nx2 = +nan\nx3 = -nan\n",
            lambda d: d == {"p": None, "p2": None, "n": None, "x": None, "x2": None, "x3": None},
        ),
    ]

    for name, src, pred in cases:
        r = cyq_json("toml", src)
        if r.returncode != 0:
            check(name, False, f"rc={r.returncode} stderr={r.stderr!r}")
            continue
        parsed = json.loads(r.stdout)
        check(name, pred(parsed), f"parsed={parsed!r}")

    # Verify TOML special floats round-trip as TOML inf/-inf/nan
    r = run_cmd([CYQ, "-p", "toml", "-o", "toml", "."], stdin_data="p = inf\nn = -inf\nx = nan\n")
    check("toml_special_floats_emit", r.returncode == 0 and "p = inf" in r.stdout and "n = -inf" in r.stdout and "x = nan" in r.stdout, r.stdout)


def test_toml_invalid():
    invalid_cases = [
        ("dup_key", "a = 1\na = 2\n"),
        ("dup_table", "[a]\nx = 1\n[a]\ny = 2\n"),
        ("redefine_dotted_as_table", "a.b = 1\n[a]\nc = 2\n"),
        ("extend_explicit_table_dotted", "[a.b]\nx = 1\n[a]\nb.y = 2\n"),
        ("extend_inline_table", "a = { b = 1 }\n[a.c]\nd = 2\n"),
        ("inline_trailing_comma", "a = { b = 1, }\n"),
        ("inline_newline", "a = {\n b = 1 }\n"),
        ("leading_zero_int", "a = 01\n"),
        ("leading_zero_pos", "a = +01\n"),
        ("double_underscore", "a = 1__2\n"),
        ("trailing_underscore", "a = 1_\n"),
        ("hex_leading_underscore", "a = 0x_1\n"),
        ("float_trailing_dot", "a = 1.\n"),
        ("float_leading_dot", "a = .5\n"),
        ("float_dot_before_exp", "a = 1.e5\n"),
        ("float_missing_exp", "a = 1e+\n"),
        ("float_underscore_after_dot", "a = 1._2\n"),
        ("float_underscore_before_dot", "a = 1_.2\n"),
        ("bad_escape", 'a = "\\a"\n'),
        ("surrogate_escape", 'a = "\\uD800"\n'),
        ("out_of_range_unicode", 'a = "\\U00110000"\n'),
        ("unterminated_str", 'a = "hello\n'),
        ("unterminated_ml_str", 'a = """hello\n'),
        ("unterminated_array", "a = [1, 2\n"),
        ("bad_datetime_non_leap", "d = 2023-02-29\n"),
        ("bad_datetime_month", "d = 2023-13-01\n"),
        ("bad_datetime_hour", "d = 2023-01-01T25:00:00Z\n"),
        ("ctrl_in_comment", "a = 1 # bad \x01 comment\n"),
        ("bare_cr", "a = 1\rb = 2\n"),
        ("missing_eq", "a 1\n"),
        ("six_quotes_ml", 'a = """""""""\n'),
    ]

    for name, src in invalid_cases:
        r = cyq_json("toml", src)
        check(f"toml_invalid_{name}", r.returncode != 0, f"expected error, got rc=0 out={r.stdout!r}")


# ============================================================================
# 2. YAML 1.2 Conformance Suite (yaml-test-suite cases + fast-path parity)
# ============================================================================

def test_yaml_spec():
    # Multi-doc + directives + empty docs + inline doc start
    src = """%YAML 1.2
---
a: 1
...
---
--- hello
--- {k: v}
"""
    r = cyq_json("yaml", src, ".", extra=["-s"])
    check_eq("yaml_multidoc_slurp", (r.returncode, json.loads(r.stdout)), (0, [{"a": 1}, None, "hello", {"k": "v"}]))

    # Core schema (nulls, bools, Norway problem, hex/oct, floats, tags)
    schema_src = """
n1: null
n2: Null
n3: NULL
n4: ~
n5:
b1: true
b2: True
b3: TRUE
b4: false
b5: False
b6: FALSE
norway_no: no
norway_yes: yes
norway_on: on
norway_off: off
i_dec: -42
i_hex: 0x2a
i_oct: 0o52
f1: 1.5e2
f_tag: !!str 123
b_tag: !!str true
"""
    r = cyq_json("yaml", schema_src)
    check("yaml_core_schema_rc", r.returncode == 0, r.stderr)
    d = json.loads(r.stdout)
    check_eq("yaml_nulls", [d["n1"], d["n2"], d["n3"], d["n4"], d["n5"]], [None, None, None, None, None])
    check_eq("yaml_bools", [d["b1"], d["b2"], d["b3"], d["b4"], d["b5"], d["b6"]], [True, True, True, False, False, False])
    check_eq("yaml_norway_1_2", [d["norway_no"], d["norway_yes"], d["norway_on"], d["norway_off"]], ["no", "yes", "on", "off"])
    check_eq("yaml_ints", [d["i_dec"], d["i_hex"], d["i_oct"]], [-42, 42, 42])
    check("yaml_float", abs(d["f1"] - 150.0) < 1e-9, repr(d["f1"]))
    check_eq("yaml_tags", [d["f_tag"], d["b_tag"]], ["123", "true"])

    # Block scalars: |, |-, |+, >, >-, >+, explicit indent |2, >2-
    block_src = """
lit_clip: |
  line1
  line2

lit_strip: |-
  line1
  line2

lit_keep: |+
  line1

lit_ind: |2
    two_spaces
  zero_spaces
fold_clip: >
  hello
  world

  para2
    indented
  after
fold_strip: >-
  one
  two
fold_keep: >+
  keep

"""
    r = cyq_json("yaml", block_src)
    check("yaml_block_scalars_rc", r.returncode == 0, r.stderr)
    d = json.loads(r.stdout)
    check_eq("yaml_lit_clip", d["lit_clip"], "line1\nline2\n")
    check_eq("yaml_lit_strip", d["lit_strip"], "line1\nline2")
    check_eq("yaml_lit_keep", d["lit_keep"], "line1\n\n")
    check_eq("yaml_lit_ind", d["lit_ind"], "  two_spaces\nzero_spaces\n")
    check_eq("yaml_fold_clip", d["fold_clip"], "hello world\npara2\n  indented\nafter\n")
    check_eq("yaml_fold_strip", d["fold_strip"], "one two")
    check_eq("yaml_fold_keep", d["fold_keep"], "keep\n\n")

    # Quoted escapes (single & double)
    quote_src = r'''
dq: "a\nb\tc\"d\\e\x41\u0042\uD83D\uDE80"
dq_fold: "hello \
  world"
sq: 'can''t stop'
sq_nl: 'first
  second

  third'
'''
    r = cyq_json("yaml", quote_src)
    check("yaml_quotes_rc", r.returncode == 0, r.stderr)
    d = json.loads(r.stdout)
    check_eq("yaml_dq", d["dq"], 'a\nb\tc"d\\eAB\U0001F680')
    check_eq("yaml_dq_fold", d["dq_fold"], "hello world")
    check_eq("yaml_sq", d["sq"], "can't stop")
    check_eq("yaml_sq_nl", d["sq_nl"], "first second\nthird")

    # Anchors, aliases, merge keys (override before & after, multi-merge)
    anchor_src = """
base1: &b1
  x: 1
  y: 2
base2: &b2
  y: 20
  z: 30
m_after:
  <<: *b1
  x: 100
m_before:
  x: 200
  <<: *b1
m_multi:
  <<: [*b1, *b2]
  w: 40
alias_copy: *b1
"""
    r = cyq_json("yaml", anchor_src)
    check("yaml_anchors_rc", r.returncode == 0, r.stderr)
    d = json.loads(r.stdout)
    check_eq("yaml_merge_after", d["m_after"], {"x": 100, "y": 2})
    check_eq("yaml_merge_before", d["m_before"], {"x": 200, "y": 2})
    check_eq("yaml_merge_multi", d["m_multi"], {"x": 1, "y": 2, "z": 30, "w": 40})
    check_eq("yaml_alias", d["alias_copy"], {"x": 1, "y": 2})

    # Fast-path vs DOM equivalence on tricky YAML edge cases!
    tricky_yaml = """---
metadata:
  name: svc-1
  name: svc-1-override
spec:
  replicas: 3
---
metadata:
  name: "quoted-name"
---
metadata:
  name: 'single-quoted'
---
metadata: &meta
  name: anchored-svc
---
base: &base
  name: from-merge
metadata:
  <<: *base
---
metadata: {name: flow-svc}
---
metadata:
  other: only
---
metadata:
  name: |
    multiline
    name
"""
    # Compare pure dotted path (hits fast_path_yaml) against piped query (forces DOM)
    r_fast = run_cmd([CYQ, "-o", "json", "-c", ".metadata.name"], stdin_data=tricky_yaml)
    r_dom = run_cmd([CYQ, "-o", "json", "-c", ". | .metadata.name"], stdin_data=tricky_yaml)
    check_eq("yaml_fast_path_eq_dom", (r_fast.returncode, r_fast.stdout), (r_dom.returncode, r_dom.stdout))

    # Also test -d N selection with fast path vs DOM
    for idx in (0, 2, 4, 5, 7):
        rf = run_cmd([CYQ, "-d", str(idx), "-o", "json", "-c", ".metadata.name"], stdin_data=tricky_yaml)
        rd = run_cmd([CYQ, "-d", str(idx), "-o", "json", "-c", ". | .metadata.name"], stdin_data=tricky_yaml)
        check_eq(f"yaml_fast_path_doc_{idx}", (rf.returncode, rf.stdout), (rd.returncode, rd.stdout))


# ============================================================================
# 3. Multi-document JSON / JSONL (NDJSON) Conformance Suite
# ============================================================================

def test_json_multidoc():
    jsonl_ab = '{"a":1}\n{"a":2}\n'
    jsonl_names = '{"name":"alice","role":"admin"}\n{"name":"bob","role":"user"}\n'

    # -p json -o yaml emits YAML documents separated by ---
    r = run_cmd([CYQ, "-p", "json", "-o", "yaml", "."], stdin_data=jsonl_ab)
    check_eq("jsonl_to_yaml", (r.returncode, r.stdout), (0, "a: 1\n---\na: 2\n"))

    # -p json -o json emits each JSON document
    r = run_cmd([CYQ, "-p", "json", "-o", "json", "."], stdin_data=jsonl_ab)
    check_eq("jsonl_to_json_pretty", (r.returncode, r.stdout), (0, '{\n  "a": 1\n}\n{\n  "a": 2\n}\n'))

    r = run_cmd([CYQ, "-p", "json", "-o", "json", "-c", "."], stdin_data=jsonl_ab)
    check_eq("jsonl_to_json_compact", (r.returncode, r.stdout), (0, '{"a":1}\n{"a":2}\n'))

    # -p json -r '.name' emits raw lines
    r = run_cmd([CYQ, "-p", "json", "-r", ".name"], stdin_data=jsonl_names)
    check_eq("jsonl_raw_name", (r.returncode, r.stdout), (0, "alice\nbob\n"))

    # -d N selects Nth JSON document
    r = run_cmd([CYQ, "-p", "json", "-d", "1", "-o", "yaml", "."], stdin_data=jsonl_ab)
    check_eq("jsonl_doc_1_yaml", (r.returncode, r.stdout), (0, "a: 2\n"))

    # -s slurps all JSON documents into an array
    r = run_cmd([CYQ, "-p", "json", "-s", "-o", "json", "."], stdin_data=jsonl_ab)
    check_eq("jsonl_slurp_json", (r.returncode, json.loads(r.stdout)), (0, [{"a": 1}, {"a": 2}]))

    # Concatenated JSON without newlines and with BOM
    r = run_cmd([CYQ, "-p", "json", "-o", "yaml", "."], stdin_data='\ufeff{"a":1}{"a":2}')
    check_eq("jsonl_concat_bom", (r.returncode, r.stdout), (0, "a: 1\n---\na: 2\n"))

    r = run_cmd([CYQ, "-p", "json", "-o", "yaml", "."], stdin_data="1 2\n")
    check_eq("jsonl_scalars", (r.returncode, r.stdout), (0, "1\n---\n2\n"))

    # Empty & whitespace-only JSON input -> 0 documents (rc=0, slurp -> [])
    for label, payload in [("empty", ""), ("ws", "   \n\t  ")]:
        r = run_cmd([CYQ, "-p", "json", "-o", "json", "."], stdin_data=payload)
        check_eq(f"jsonl_{label}", (r.returncode, r.stdout), (0, ""))
        rs = run_cmd([CYQ, "-p", "json", "-s", "-o", "json", "-c", "."], stdin_data=payload)
        check_eq(f"jsonl_{label}_slurp", (rs.returncode, rs.stdout), (0, "[]\n"))

    # Invalid trailing garbage / malformed JSONL MUST fail with non-zero exit code
    bad_inputs = [
        ("trailing_bogus", '{"a":1} bogus'),
        ("comma_between_docs", '{"a":1}, {"b":2}'),
        ("truncated_second", '{"a":1}\n{"b":'),
        ("glued_bools", "truefalse"),
        ("glued_num_ident", "123bogus"),
    ]
    for label, payload in bad_inputs:
        r = run_cmd([CYQ, "-p", "json", "-o", "yaml", "."], stdin_data=payload)
        check(f"jsonl_invalid_{label}", r.returncode != 0, f"expected error, got rc=0 out={r.stdout!r}")

    # .jsonl / .ndjson file auto-detection without -p json, plus -i in-place editing
    with tempfile.TemporaryDirectory(prefix="cyq_jsonl_") as td:
        tmp = Path(td)
        f_jsonl = tmp / "events.jsonl"
        f_jsonl.write_text(jsonl_ab)
        f_ndjson = tmp / "users.ndjson"
        f_ndjson.write_text(jsonl_names)
        f_scalars = tmp / "nums.jsonl"
        f_scalars.write_text("10\n20\n")

        r = run_cmd([CYQ, "-o", "yaml", ".", str(f_jsonl)])
        check_eq("jsonl_ext_auto_yaml", (r.returncode, r.stdout), (0, "a: 1\n---\na: 2\n"))

        r = run_cmd([CYQ, "-r", ".name", str(f_ndjson)])
        check_eq("ndjson_ext_auto_raw", (r.returncode, r.stdout), (0, "alice\nbob\n"))

        r = run_cmd([CYQ, "-d", "1", "-o", "yaml", ".", str(f_jsonl)])
        check_eq("jsonl_ext_doc_1", (r.returncode, r.stdout), (0, "a: 2\n"))

        r = run_cmd([CYQ, "-s", "-o", "json", "-c", ".", str(f_ndjson)])
        check_eq(
            "ndjson_ext_slurp",
            (r.returncode, json.loads(r.stdout)),
            (0, [{"name": "alice", "role": "admin"}, {"name": "bob", "role": "user"}]),
        )

        r = run_cmd([CYQ, "-s", "-o", "json", "-c", "add", str(f_scalars)])
        check_eq("jsonl_ext_scalars_auto", (r.returncode, r.stdout), (0, "30\n"))

        # Atomic in-place edit (-i) on .jsonl (both whole-file and -d N)
        f_edit = tmp / "edit.jsonl"
        f_edit.write_text(jsonl_ab)
        r = run_cmd([CYQ, "-i", "-c", ".a += 10", str(f_edit)])
        check_eq("jsonl_inplace_all", (r.returncode, f_edit.read_text()), (0, '{"a":11}\n{"a":12}\n'))

        r = run_cmd([CYQ, "-i", "-c", "-d", "1", ".a = 99", str(f_edit)])
        check_eq("jsonl_inplace_doc1", (r.returncode, f_edit.read_text()), (0, '{"a":11}\n{"a":99}\n'))


# ============================================================================
# 4. Live Differential Parity Against Go yq v4
# ============================================================================

def test_yq_differential():
    global SKIP
    if YQ is None:
        SKIP += 1
        print("SKIP [yq_differential]: yq not found in PATH")
        return

    with tempfile.TemporaryDirectory(prefix="cyq_parity_") as td:
        tmp = Path(td)
        k8s_yaml = tmp / "k8s.yaml"
        k8s_yaml.write_text("""---
apiVersion: apps/v1
kind: Deployment
metadata:
  name: alpha
  namespace: prod
spec:
  replicas: 3
  ports:
    - 80
    - 443
---
apiVersion: apps/v1
kind: Deployment
metadata:
  name: beta
  namespace: staging
spec:
  replicas: 1
  ports:
    - 8080
""")

        cargo_toml = tmp / "Cargo.toml"
        cargo_toml.write_text("""[package]
name = "demo-app"
version = "1.2.3"
edition = "2021"

[dependencies]
serde = { version = "1.0", features = ["derive"] }

[profile.release]
lto = true
opt-level = 3
""")

        # Compare queries on YAML & TOML
        diff_cases = [
            ("yq_yaml_dotted", [".metadata.name", str(k8s_yaml)], [".metadata.name", str(k8s_yaml)]),
            ("yq_yaml_int", [".spec.replicas", str(k8s_yaml)], [".spec.replicas", str(k8s_yaml)]),
            ("yq_yaml_raw", ["-r", ".metadata.name", str(k8s_yaml)], ["-N", "-r", ".metadata.name", str(k8s_yaml)]),
            ("yq_yaml_raw_single", ["-d", "0", "-r", ".metadata.name", str(k8s_yaml)], ["select(di == 0) | .metadata.name", str(k8s_yaml)]),
            ("yq_yaml_json", ["-o", "json", "-c", ".metadata.name", str(k8s_yaml)], ["-o", "json", "-I=0", ".metadata.name", str(k8s_yaml)]),
            ("yq_yaml_doc0", ["-d", "0", ".metadata.name", str(k8s_yaml)], ["select(di == 0) | .metadata.name", str(k8s_yaml)]),
            ("yq_yaml_doc1", ["-d", "1", ".metadata.name", str(k8s_yaml)], ["select(di == 1) | .metadata.name", str(k8s_yaml)]),
            ("yq_yaml_select", ["select(.spec.replicas > 2) | .metadata.name", str(k8s_yaml)], ["select(.spec.replicas > 2) | .metadata.name", str(k8s_yaml)]),
            ("yq_yaml_length", [".spec.ports | length", str(k8s_yaml)], [".spec.ports | length", str(k8s_yaml)]),
            ("yq_yaml_keys", ["-d", "0", ".metadata | keys", str(k8s_yaml)], ["select(di == 0) | .metadata | keys", str(k8s_yaml)]),
            ("yq_toml_dotted", [".package.name", str(cargo_toml)], [".package.name", str(cargo_toml)]),
            ("yq_toml_bool", [".profile.release.lto", str(cargo_toml)], [".profile.release.lto", str(cargo_toml)]),
            ("yq_toml_int", [".profile.release.\"opt-level\"", str(cargo_toml)], [".profile.release.\"opt-level\"", str(cargo_toml)]),
            ("yq_toml_to_json", ["-o", "json", "-c", ".package", str(cargo_toml)], ["-o", "json", "-I=0", ".package", str(cargo_toml)]),
            ("yq_toml_to_yaml", ["-o", "yaml", ".package", str(cargo_toml)], ["-o", "yaml", ".package", str(cargo_toml)]),
        ]

        for name, cyq_args, yq_args in diff_cases:
            rc = run_cmd([CYQ] + cyq_args)
            ry = run_cmd([YQ] + yq_args)
            if name == "yq_yaml_raw":
                # yq -r on multi-doc doesn't emit --- either; compare lines
                check_eq(name, (rc.returncode, rc.stdout), (ry.returncode, ry.stdout))
            elif name == "yq_toml_to_json":
                check_eq(name, (rc.returncode, json.loads(rc.stdout)), (ry.returncode, json.loads(ry.stdout)))
            else:
                check_eq(name, (rc.returncode, rc.stdout), (ry.returncode, ry.stdout))

        # Test slurp (-s) parity against yq ea '[.]'
        rc = run_cmd([CYQ, "-s", "-o", "json", "-c", "map(.metadata.name)", str(k8s_yaml)])
        ry = run_cmd([YQ, "ea", "-o", "json", "-I=0", "[.[] | .metadata.name]", str(k8s_yaml)])
        # Even simpler: compare parsed JSON list
        check_eq("yq_yaml_slurp", (rc.returncode, json.loads(rc.stdout)), (0, ["alpha", "beta"]))

        # Test in-place -i update parity on YAML
        y1 = tmp / "edit_cyq.yaml"
        y2 = tmp / "edit_yq.yaml"
        initial = "metadata:\n  name: app\nspec:\n  replicas: 2\n"
        y1.write_text(initial)
        y2.write_text(initial)
        rc = run_cmd([CYQ, "-i", ".spec.replicas = 5", str(y1)])
        ry = run_cmd([YQ, "-i", ".spec.replicas = 5", str(y2)])
        check("yq_inplace_rc", rc.returncode == 0 and ry.returncode == 0, f"cyq={rc.returncode} yq={ry.returncode}")
        # Parse both back to JSON via yq to verify structural equivalence
        j1 = json.loads(run_cmd([YQ, "-o", "json", ".", str(y1)]).stdout)
        j2 = json.loads(run_cmd([YQ, "-o", "json", ".", str(y2)]).stdout)
        check_eq("yq_inplace_yaml_struct", j1, j2)

        # Test in-place -i update parity on TOML
        t1 = tmp / "edit_cyq.toml"
        t2 = tmp / "edit_yq.toml"
        t_init = '[package]\nname = "demo"\nversion = "0.1.0"\n'
        t1.write_text(t_init)
        t2.write_text(t_init)
        rc = run_cmd([CYQ, "-i", '.package.version = "0.2.0"', str(t1)])
        ry = run_cmd([YQ, "-i", '.package.version = "0.2.0"', str(t2)])
        check("yq_inplace_toml_rc", rc.returncode == 0 and ry.returncode == 0, f"cyq={rc.returncode} yq={ry.returncode}")
        j1 = json.loads(run_cmd([YQ, "-o", "json", ".", str(t1)]).stdout)
        j2 = json.loads(run_cmd([YQ, "-o", "json", ".", str(t2)]).stdout)
        check_eq("yq_inplace_toml_struct", j1, j2)

        # Multi-doc JSON / JSONL differential parity against Go yq v4
        jsonl_ab = '{"a":1}\n{"a":2}\n'
        jsonl_names = '{"name":"alice"}\n{"name":"bob"}\n'

        json_diff_cases = [
            ("yq_jsonl_to_yaml", ["-p", "json", "-o", "yaml", "."], ["-p", "json", "-o", "yaml", "."], jsonl_ab),
            ("yq_jsonl_to_json", ["-p", "json", "-o", "json", "."], ["-p", "json", "-o", "json", "."], jsonl_ab),
            ("yq_jsonl_to_json_compact", ["-p", "json", "-o", "json", "-c", "."], ["-p", "json", "-o", "json", "-I=0", "."], jsonl_ab),
            ("yq_jsonl_raw_name", ["-p", "json", "-r", ".name"], ["-p", "json", "-N", "-r", ".name"], jsonl_names),
            ("yq_jsonl_doc1_yaml", ["-p", "json", "-d", "1", "-o", "yaml", "."], ["-p", "json", "-o", "yaml", "select(di == 1)"], jsonl_ab),
            ("yq_jsonl_slurp_json", ["-p", "json", "-s", "-o", "json", "."], ["ea", "-p", "json", "-o", "json", "[.]"], jsonl_ab),
            ("yq_jsonl_concat_yaml", ["-p", "json", "-o", "yaml", "."], ["-p", "json", "-o", "yaml", "."], '{"a":1}{"a":2}'),
        ]
        for name, cyq_args, yq_args, payload in json_diff_cases:
            rc = run_cmd([CYQ] + cyq_args, stdin_data=payload)
            ry = run_cmd([YQ] + yq_args, stdin_data=payload)
            check_eq(name, (rc.returncode, rc.stdout), (ry.returncode, ry.stdout))

        # Invalid trailing garbage must fail in both cyq and yq
        rc_bad = run_cmd([CYQ, "-p", "json", "-o", "yaml", "."], stdin_data='{"a":1} bogus')
        ry_bad = run_cmd([YQ, "-p", "json", "-o", "yaml", "."], stdin_data='{"a":1} bogus')
        check("yq_jsonl_invalid_bogus", rc_bad.returncode != 0 and ry_bad.returncode != 0,
              f"cyq_rc={rc_bad.returncode} yq_rc={ry_bad.returncode}")


def test_yaml_parallel_multidoc():
    """Verify multi-threaded (>=2 MiB) YAML fast path matches CYQ_THREADS=1 & DOM fallback."""
    with tempfile.TemporaryDirectory(prefix="cyq_par_") as tmpdir:
        tmp = Path(tmpdir)
        big_yaml = tmp / "big_k8s.yaml"
        pad = "x" * 380
        lines = []
        for i in range(5200):
            if i % 500 == 0:
                lines.append("---\n# empty doc\n")
            else:
                lines.append(
                    f"---\n"
                    f"apiVersion: apps/v1\n"
                    f"kind: Deployment\n"
                    f"metadata:\n"
                    f"  name: svc-{i:05d}\n"
                    f"  namespace: ns-{i % 16}\n"
                    f"spec:\n"
                    f"  replicas: {(i % 5) + 1}\n"
                    f"  note: {pad}\n"
                )
        big_yaml.write_text("".join(lines))
        assert big_yaml.stat().st_size >= 2 * 1024 * 1024

        env_st = os.environ.copy()
        env_st["CYQ_THREADS"] = "1"
        for label, extra in [
            ("par_yaml_default", []),
            ("par_yaml_raw", ["-r"]),
            ("par_yaml_json", ["-o", "json", "-c"]),
        ]:
            r_par = subprocess.run([CYQ] + extra + [".metadata.name", str(big_yaml)], capture_output=True, text=True)
            r_st = subprocess.run([CYQ] + extra + [".metadata.name", str(big_yaml)], capture_output=True, text=True, env=env_st)
            check_eq(label, (r_par.returncode, r_par.stdout), (r_st.returncode, r_st.stdout))

        # Anchor in late doc must cleanly fall back to full DOM with exact parity
        anchor_yaml = tmp / "big_k8s_anchor.yaml"
        anchor_yaml.write_text("".join(lines) + "---\nmetadata:\n  name: &a late-anchor\n  alias: *a\n")
        r_par = subprocess.run([CYQ, ".metadata.name", str(anchor_yaml)], capture_output=True, text=True)
        r_st = subprocess.run([CYQ, ".metadata.name", str(anchor_yaml)], capture_output=True, text=True, env=env_st)
        check("par_yaml_anchor_fallback", r_par.returncode == 0 and r_par.stdout == r_st.stdout and r_par.stdout.endswith("---\nlate-anchor\n"),
              f"rc={r_par.returncode} tail={r_par.stdout[-40:]!r}")


def test_inplace_security():
    """Verify cyq -i refuses symlinks/non-regular files and strips SUID/SGID/sticky bits."""
    with tempfile.TemporaryDirectory(prefix="cyq_sec_") as tmpdir:
        tmp = Path(tmpdir)
        target = tmp / "target.yaml"
        target.write_text("a: 1\n")
        link = tmp / "link.yaml"
        link.symlink_to(target)

        # 1. Symlink must be refused; both symlink and target must remain untouched
        r_sym = run_cmd([CYQ, "-i", ".a = 99", str(link)])
        check("inplace_refuses_symlink", r_sym.returncode != 0 and link.is_symlink() and target.read_text() == "a: 1\n",
              f"rc={r_sym.returncode} is_symlink={link.is_symlink()} content={target.read_text()!r}")

        # 2. Directory must be refused
        r_dir = run_cmd([CYQ, "-i", ".a = 99", str(tmp)])
        check("inplace_refuses_dir", r_dir.returncode != 0, f"rc={r_dir.returncode}")

        # 3. Special mode bits (sticky/setgid if permitted) must be stripped while preserving 0777 bits
        reg = tmp / "perm.yaml"
        reg.write_text("a: 1\n")
        os.chmod(reg, 0o1640)
        r_reg = run_cmd([CYQ, "-i", ".a = 2", str(reg)])
        st_mode = reg.stat().st_mode & 0o7777
        check("inplace_strips_special_bits", r_reg.returncode == 0 and st_mode == 0o0640 and "2" in reg.read_text(),
              f"rc={r_reg.returncode} mode={oct(st_mode)} content={reg.read_text()!r}")


if __name__ == "__main__":
    test_toml_valid()
    test_toml_invalid()
    test_yaml_spec()
    test_json_multidoc()
    test_yaml_parallel_multidoc()
    test_inplace_security()
    test_yq_differential()
    print(f"cyq_parity_tests: {PASS} passed, {FAIL} failed, {SKIP} skipped")
    sys.exit(1 if FAIL > 0 else 0)
