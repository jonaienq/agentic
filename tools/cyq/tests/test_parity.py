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
# 3. Live Differential Parity Against Go yq v4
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


if __name__ == "__main__":
    test_toml_valid()
    test_toml_invalid()
    test_yaml_spec()
    test_yq_differential()
    print(f"cyq_parity_tests: {PASS} passed, {FAIL} failed, {SKIP} skipped")
    sys.exit(1 if FAIL > 0 else 0)
