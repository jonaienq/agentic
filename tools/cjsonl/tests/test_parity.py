#!/usr/bin/env python3
"""Differential parity test suite for cjsonl against jaq/jq and exact Python R-7 stats."""

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def run(cmd, stdin_data=None):
    raw = stdin_data.encode("utf-8") if isinstance(stdin_data, str) else stdin_data
    p = subprocess.run(
        cmd,
        input=raw,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=30,
    )
    return (
        p.returncode,
        p.stdout.decode("utf-8", errors="replace"),
        p.stderr.decode("utf-8", errors="replace"),
    )


def exact_r7_quantile(sorted_vals, p):
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return float(sorted_vals[0])
    pos = p * (n - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, n - 1)
    return sorted_vals[lo] + (pos - lo) * (sorted_vals[hi] - sorted_vals[lo])


def exact_stats(vals):
    n = len(vals)
    if n == 0:
        return {k: 0.0 for k in ("count", "sum", "min", "mean", "stddev", "p50", "p90", "p95", "p99", "p999", "max")}
    s = sorted(float(x) for x in vals)
    total = sum(s)
    mean = total / n
    var = sum((x - mean) ** 2 for x in s) / n
    return {
        "count": n,
        "sum": total,
        "min": s[0],
        "mean": mean,
        "stddev": math.sqrt(var),
        "p50": exact_r7_quantile(s, 0.50),
        "p90": exact_r7_quantile(s, 0.90),
        "p95": exact_r7_quantile(s, 0.95),
        "p99": exact_r7_quantile(s, 0.99),
        "p999": exact_r7_quantile(s, 0.999),
        "max": s[-1],
    }


def approx_eq(a, b, rel=1e-5, abs_tol=1e-5):
    return abs(a - b) <= max(abs_tol, rel * max(abs(a), abs(b)))


class ParityRunner:
    def __init__(self, cjsonl_bin):
        self.cjsonl = cjsonl_bin
        self.oracles = []
        for name in ("jaq", "jq"):
            p = shutil.which(name)
            if p:
                self.oracles.append((name, p))
        self.passed = 0
        self.failed = 0

    def check(self, cond, msg):
        if cond:
            self.passed += 1
        else:
            self.failed += 1
            print(f"[FAIL] {msg}", file=sys.stderr)

    def run_oracle_json_lines(self, oracle_path, jq_filter, filepath):
        rc, out, err = run([oracle_path, "-c", jq_filter, str(filepath)])
        assert rc == 0, f"{oracle_path} failed: rc={rc} err={err}"
        return [json.loads(line) for line in out.splitlines() if line.strip()]

    def assert_parity_json(self, label, cjsonl_args, jq_filter, filepath, expected_py):
        rc, out, err = run([self.cjsonl, *cjsonl_args, str(filepath)])
        self.check(rc == 0, f"{label}: cjsonl rc={rc} err={err!r}")
        if rc != 0:
            return
        got = [json.loads(line) for line in out.splitlines() if line.strip()]
        self.check(got == expected_py, f"{label}: cjsonl vs py mismatch: got={got!r} exp={expected_py!r}")
        for oname, opath in self.oracles:
            o_got = self.run_oracle_json_lines(opath, jq_filter, filepath)
            self.check(got == o_got, f"{label}: cjsonl vs {oname} mismatch: got={got!r} {oname}={o_got!r}")

    def test_nested_types_escapes_and_ops(self, tmp):
        f = Path(tmp) / "rich.ndjson"
        # Include raw JSON lines with unicode escapes, surrogates, scientific floats, nulls, missing keys
        raw_lines = [
            '{"id":1,"a":{"b":{"c":"hello \\"world\\"\\nline2"}},"val":-1.5e-3,"ok":true,"nil":null,"tags":["x","y"],"svc":"api","msg":"upstream timeout"}',
            '{"id":2,"a":{"b":{"c":"caf\\u00e9 \\uD83D\\uDE80"}},"val":2.5e4,"ok":false,"nil":"not-null","tags":["z","w"],"svc":"\\u0061pi","msg":"ok request"}',
            '{"id":3,"a":{"b":{}},"val":-42.5,"ok":true,"tags":["m"],"svc":"auth","msg":"healthcheck timeout"}',
            '{"id":4,"a":{"other":1},"val":0,"ok":false,"nil":null,"svc":"billing","msg":"payment failed"}',
            '{"id":5,"a":{"b":{"c":"plain"}},"val":100.25,"ok":true,"svc":"api","msg":"timeout retry"}',
            '{"id":6,"a":{"b":{"c":null}},"val":100.25,"svc":"search","msg":"slow query"}',
        ]
        f.write_text("\n".join(raw_lines) + "\n", encoding="utf-8")
        records = [json.loads(x) for x in raw_lines]

        # 1. Nested object path projection (a.b.c, tags.1, id)
        exp = [
            {"id": r.get("id"), "a.b.c": r.get("a", {}).get("b", {}).get("c", None), "tags.1": (r["tags"][1] if "tags" in r and len(r["tags"]) > 1 else None)}
            for r in records
        ]
        self.assert_parity_json(
            "nested_projection",
            ["-f", "id,a.b.c,tags.1"],
            '{id: .id, "a.b.c": (.a.b.c // null), "tags.1": (.tags[1] // null)}',
            f,
            exp,
        )

        # 2. All --where operators
        # = (including unicode-escaped \u0061pi == "api"!)
        self.assert_parity_json(
            "op_eq_escaped_unicode",
            ["-w", "svc=api", "-f", "id"],
            'select(.svc == "api") | {id}',
            f,
            [{"id": 1}, {"id": 2}, {"id": 5}],
        )
        # == with boolean
        self.assert_parity_json(
            "op_eq_bool",
            ["-w", "ok==true", "-f", "id"],
            'select(.ok == true) | {id}',
            f,
            [{"id": 1}, {"id": 3}, {"id": 5}],
        )
        # == with numeric float equivalence
        self.assert_parity_json(
            "op_eq_float",
            ["-w", "val==100.25", "-f", "id"],
            'select(.val == 100.25) | {id}',
            f,
            [{"id": 5}, {"id": 6}],
        )
        # = with negative scientific float
        self.assert_parity_json(
            "op_eq_neg_sci",
            ["-w", "val=-0.0015", "-f", "id"],
            'select(.val == -0.0015) | {id}',
            f,
            [{"id": 1}],
        )
        # != with string
        self.assert_parity_json(
            "op_ne_str",
            ["-w", "svc!=api", "-f", "id"],
            'select(.svc != "api") | {id}',
            f,
            [{"id": 3}, {"id": 4}, {"id": 6}],
        )
        # != null (excludes both explicit null AND missing key, matching jq)
        self.assert_parity_json(
            "op_ne_null",
            ["-w", "nil!=null", "-f", "id"],
            'select(.nil != null) | {id}',
            f,
            [{"id": 2}],
        )
        # > negative float
        self.assert_parity_json(
            "op_gt_neg",
            ["-w", "val>-1", "-f", "id"],
            'select(.val > -1) | {id}',
            f,
            [{"id": 1}, {"id": 2}, {"id": 4}, {"id": 5}, {"id": 6}],
        )
        # >= scientific float
        self.assert_parity_json(
            "op_ge_sci",
            ["-w", "val>=100.25", "-f", "id"],
            'select(.val >= 100.25) | {id}',
            f,
            [{"id": 2}, {"id": 5}, {"id": 6}],
        )
        # < negative float
        self.assert_parity_json(
            "op_lt_neg",
            ["-w", "val<0", "-f", "id"],
            'select(.val < 0) | {id}',
            f,
            [{"id": 1}, {"id": 3}],
        )
        # <= zero
        self.assert_parity_json(
            "op_le_zero",
            ["-w", "val<=0", "-f", "id"],
            'select(.val <= 0) | {id}',
            f,
            [{"id": 1}, {"id": 3}, {"id": 4}],
        )
        # ~ substring + !~ not-contains (ANDed)
        self.assert_parity_json(
            "op_contains_and_not_contains",
            ["-w", "msg~timeout", "-w", "msg!~healthcheck", "-f", "id"],
            'select((.msg | contains("timeout")) and (.msg | contains("healthcheck") | not)) | {id}',
            f,
            [{"id": 1}, {"id": 5}],
        )
        # ? exists (non-missing and non-null)
        self.assert_parity_json(
            "op_exists",
            ["-w", "a.b.c?", "-f", "id"],
            'select(.a.b.c != null) | {id}',
            f,
            [{"id": 1}, {"id": 2}, {"id": 5}],
        )
        # Escaped string equality match (with quotes and newline)
        self.assert_parity_json(
            "op_eq_escaped_quote_nl",
            ["-w", 'a.b.c=hello "world"\nline2', "-f", "id"],
            'select(.a.b.c == "hello \\"world\\"\\nline2") | {id}',
            f,
            [{"id": 1}],
        )
        # Unicode surrogate pair equality match
        self.assert_parity_json(
            "op_eq_unicode_surrogate",
            ["-w", "a.b.c=café 🚀", "-f", "id"],
            'select(.a.b.c == "café 🚀") | {id}',
            f,
            [{"id": 2}],
        )

        # 3. --tsv and -r raw output with unescaped unicode & nulls
        rc, out_tsv, err = run([self.cjsonl, "-w", "id=2", "-f", "a.b.c,nil,missing_k", "--tsv", str(f)])
        self.check(rc == 0 and out_tsv == "café 🚀\tnot-null\t\n", f"tsv unicode: rc={rc} out={out_tsv!r} err={err!r}")

        rc, out_raw, err = run([self.cjsonl, "-w", "id=1", "-f", "a.b.c,nil,ok", "-r", str(f)])
        self.check(rc == 0 and out_raw == 'hello "world"\nline2\tnull\ttrue\n', f"raw unescape: rc={rc} out={out_raw!r} err={err!r}")

        # 4. --head, --tail, -c
        self.assert_parity_json(
            "head_2",
            ["-w", "val>=0", "--head", "2", "-f", "id"],
            '.',
            f,
            [{"id": 2}, {"id": 4}],
        ) if False else None
        rc, out_h, _ = run([self.cjsonl, "-w", "val>=0", "--head", "2", "-f", "id", str(f)])
        self.check(rc == 0 and [json.loads(x) for x in out_h.splitlines()] == [{"id": 2}, {"id": 4}], f"head 2: {out_h!r}")

        rc, out_t, _ = run([self.cjsonl, "-w", "val>=0", "--tail", "2", "-f", "id", str(f)])
        self.check(rc == 0 and [json.loads(x) for x in out_t.splitlines()] == [{"id": 5}, {"id": 6}], f"tail 2: {out_t!r}")

        rc, out_h0, _ = run([self.cjsonl, "--head", "0", str(f)])
        self.check(rc == 0 and out_h0 == "", f"head 0: {out_h0!r}")

        rc, out_t0, _ = run([self.cjsonl, "--tail", "0", str(f)])
        self.check(rc == 0 and out_t0 == "", f"tail 0: {out_t0!r}")

        full_text = f.read_text(encoding="utf-8")
        for huge_tail in ("2147483647", "4294967295", "9223372036854775807", "18446744073709551615"):
            rc, out_ht, err_ht = run([self.cjsonl, "--tail", huge_tail, str(f)])
            self.check(rc == 0 and out_ht == full_text, f"tail {huge_tail}: rc={rc} err={err_ht!r}")

        rc, out_c, _ = run([self.cjsonl, "-c", "-w", "svc=api", str(f)])
        self.check(rc == 0 and out_c.strip() == "3", f"count: {out_c!r}")
        for oname, opath in self.oracles:
            orc, oout, _ = run([opath, "-s", '[.[] | select(.svc == "api")] | length', str(f)])
            self.check(orc == 0 and oout.strip() == out_c.strip(), f"count vs {oname}: {out_c!r} vs {oout!r}")

        rc, out_cj, _ = run([self.cjsonl, "-c", "--json", "-w", "svc=api", str(f)])
        self.check(rc == 0 and json.loads(out_cj) == {"count": 3}, f"count json: {out_cj!r}")

    def test_timestamps(self, tmp):
        f = Path(tmp) / "ts.ndjson"
        # 2026-04-12T10:00:00Z = 1775988000
        rows = [
            {"id": 1, "ts": "2026-04-12T09:59:59Z"},
            {"id": 2, "ts": "2026-04-12T10:00:00Z"},
            {"id": 3, "timestamp": 1775988030},            # epoch sec
            {"id": 4, "time": 1775988045500},              # epoch ms
            {"id": 5, "@timestamp": "2026-04-12T12:01:00+02:00"},  # == 10:01:00Z
            {"id": 6, "ts": "2026-04-12T10:01:00.001Z"},   # 1ms past until
            {"id": 7, "custom_t": "2026-04-12T10:00:15.250Z"},
        ]
        f.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

        rc, out, err = run([
            self.cjsonl,
            "--since", "2026-04-12T10:00:00Z",
            "--until", "1775988060",
            "-f", "id",
            str(f),
        ])
        self.check(rc == 0, f"ts auto rc={rc} err={err!r}")
        ids = [json.loads(x)["id"] for x in out.splitlines()]
        self.check(ids == [2, 3, 4, 5], f"ts auto ids={ids}")

        rc, out2, err2 = run([
            self.cjsonl,
            "--ts-field", "custom_t",
            "--since", "1775988000000",
            "--until", "2026-04-12T10:00:20Z",
            "-f", "id",
            str(f),
        ])
        self.check(rc == 0 and [json.loads(x)["id"] for x in out2.splitlines()] == [7], f"ts custom: {out2!r} {err2!r}")

    def test_stats_and_groupby_r7(self, tmp):
        f = Path(tmp) / "stats.ndjson"
        groups = {"alpha": [], "beta": [], "gamma": [], "delta": []}
        all_vals = []
        lines = []
        # Deterministic pseudo-random distribution including negatives & fractional decimals
        x = 0x9E3779B97F4A7C15
        gnames = list(groups.keys())
        for i in range(4000):
            x = (x ^ (x >> 12)) & ((1 << 64) - 1)
            x = (x ^ (x << 25)) & ((1 << 64) - 1)
            x = (x ^ (x >> 27)) & ((1 << 64) - 1)
            g = gnames[i & 3]
            val = round(((x % 20000) - 5000) / 13.0, 4)
            groups[g].append(val)
            all_vals.append(val)
            lines.append(json.dumps({"svc": g, "m": {"lat": val}}))
        # Add non-numeric / missing values that must be ignored by --stats
        lines.append(json.dumps({"svc": "alpha", "m": {"lat": "not-a-num"}}))
        lines.append(json.dumps({"svc": "beta", "m": {}}))
        f.write_text("\n".join(lines) + "\n", encoding="utf-8")

        # Ungrouped --stats --json
        rc, out, err = run([self.cjsonl, "--stats", "m.lat", "--json", str(f)])
        self.check(rc == 0, f"stats rc={rc} err={err!r}")
        got = json.loads(out)
        exp = exact_stats(all_vals)
        self.check(got["count"] == exp["count"], f"stats count: {got['count']} vs {exp['count']}")
        for k in ("sum", "min", "mean", "stddev", "p50", "p90", "p95", "p99", "p999", "max"):
            self.check(approx_eq(got[k], exp[k], rel=1e-5, abs_tol=1e-4), f"stats {k}: got={got[k]} exp={exp[k]}")

        # Grouped --stats -g svc --json
        rc, out_g, err_g = run([self.cjsonl, "--stats", "m.lat", "-g", "svc", "--json", str(f)])
        self.check(rc == 0, f"group stats rc={rc} err={err_g!r}")
        got_groups = json.loads(out_g)
        self.check(len(got_groups) == 4, f"group count: {len(got_groups)}")
        # Must be sorted descending by p99
        p99s = [r["p99"] for r in got_groups]
        self.check(p99s == sorted(p99s, reverse=True), f"groups not sorted by p99 desc: {p99s}")
        for row in got_groups:
            ge = exact_stats(groups[row["group"]])
            self.check(row["count"] == ge["count"], f"group {row['group']} count mismatch")
            for k in ("min", "mean", "p50", "p90", "p95", "p99", "p999", "max"):
                self.check(
                    approx_eq(row[k], ge[k], rel=1e-5, abs_tol=1e-4),
                    f"group {row['group']} {k}: got={row[k]} exp={ge[k]}",
                )

        # High-cardinality group-by (> 1500 distinct keys) to stress SwissTable SIMD growth & probing
        fh = Path(tmp) / "hicard.ndjson"
        h_counts = {}
        h_lines = []
        for i in range(6000):
            k = f"tenant-{(i * 73) % 1600:04d}"
            h_counts[k] = h_counts.get(k, 0) + 1
            h_lines.append(json.dumps({"tenant": k, "v": i}))
        fh.write_text("\n".join(h_lines) + "\n", encoding="utf-8")
        rc, out_h, err_h = run([self.cjsonl, "-c", "-g", "tenant", "--json", str(fh)])
        self.check(rc == 0, f"hicard rc={rc} err={err_h!r}")
        got_h = {r["group"]: r["count"] for r in json.loads(out_h)}
        self.check(got_h == h_counts, f"hicard mismatch: got {len(got_h)} vs {len(h_counts)}")

    def test_malformed_empty_and_huge_lines(self, tmp):
        # Empty file & empty stdin
        empty_f = Path(tmp) / "empty.ndjson"
        empty_f.write_text("", encoding="utf-8")
        rc, out, _ = run([self.cjsonl, "-c", str(empty_f)])
        self.check(rc == 0 and out.strip() == "0", f"empty file count: {rc} {out!r}")
        rc, out, _ = run([self.cjsonl, "--stats", "x", "--json"], stdin_data="")
        self.check(rc == 0 and json.loads(out)["count"] == 0, f"empty stdin stats: {rc} {out!r}")

        # Malformed lines mixed with valid lines
        mal_f = Path(tmp) / "malformed.ndjson"
        mal_f.write_text(
            'not json at all\n'
            '{"broken": \n'
            '{"ok":true,"id":10}\n'
            '   \n'
            '{"unterminated":"abc\n'
            '{"ok":true,"id":20}\n',
            encoding="utf-8",
        )
        rc, out, err = run([self.cjsonl, "-w", "ok=true", "-f", "id", str(mal_f)])
        self.check(rc == 0 and [json.loads(x) for x in out.splitlines()] == [{"id": 10}, {"id": 20}],
                   f"malformed handling: rc={rc} out={out!r} err={err!r}")

        # Huge >256 KiB JSON lines (320 KiB payload before AND after target fields)
        huge_f = Path(tmp) / "huge.ndjson"
        big_pad = "A" * (320 * 1024)
        huge_rows = [
            {"id": 1, "blob": big_pad, "meta": {"score": 99.5}, "svc": "giant"},
            {"id": 2, "blob": "short", "meta": {"score": 10.0}, "svc": "tiny"},
            {"id": 3, "meta": {"score": 50.25}, "blob": big_pad, "svc": "giant"},
        ]
        huge_f.write_text("\n".join(json.dumps(r) for r in huge_rows) + "\n", encoding="utf-8")
        self.assert_parity_json(
            "huge_lines_filter_project",
            ["-w", "svc=giant", "-w", "meta.score>40", "-f", "id,meta.score"],
            'select(.svc == "giant" and .meta.score > 40) | {id, "meta.score": .meta.score}',
            huge_f,
            [{"id": 1, "meta.score": 99.5}, {"id": 3, "meta.score": 50.25}],
        )

    def test_parallel_vs_serial_parity(self, tmp):
        # > 4.5 MiB file to exercise parallel pread() wave + SwissTable merge
        big_f = Path(tmp) / "parallel_5mb.ndjson"
        svcs = [f"svc-{i:02d}" for i in range(32)]
        lines = []
        for i in range(48000):
            s = svcs[i & 31]
            st = 500 if (i % 13 == 0) else 200
            lat = round((i * 17 % 1000) / 4.0, 2)
            lines.append(f'{{"id":{i},"svc":"{s}","status":{st},"lat":{lat},"pad":"xxxxxxxxxxxxxxxxxxxxxxxxxxxx"}}\n')
        big_f.write_text("".join(lines), encoding="utf-8")
        self.check(big_f.stat().st_size > 4 * 1024 * 1024, "parallel file size > 4 MiB")

        for extra in (
            ["-w", "status>=500", "-c"],
            ["-w", "status>=500", "-f", "id,svc,lat"],
            ["--stats", "lat", "-g", "svc", "--json"],
            ["-c", "-g", "svc", "--json"],
            ["-w", "status>=500", "--tail", "50", "-f", "id,lat"],
        ):
            rc1, o1, e1 = run([self.cjsonl, "-j", "1", *extra, str(big_f)])
            rc8, o8, e8 = run([self.cjsonl, "-j", "8", *extra, str(big_f)])
            self.check(rc1 == 0 and rc8 == 0 and o1 == o8,
                       f"parallel vs serial {extra}: rc=({rc1},{rc8}) match={o1 == o8} err=({e1!r},{e8!r})")

    def run_all(self):
        with tempfile.TemporaryDirectory(prefix="cjsonl_parity_") as tmp:
            self.test_nested_types_escapes_and_ops(tmp)
            self.test_timestamps(tmp)
            self.test_stats_and_groupby_r7(tmp)
            self.test_malformed_empty_and_huge_lines(tmp)
            self.test_parallel_vs_serial_parity(tmp)
        oracle_names = ", ".join(n for n, _ in self.oracles) or "standalone-py"
        print(f"cjsonl_parity_tests ({oracle_names}): {self.passed} passed, {self.failed} failed")
        return 0 if self.failed == 0 else 1


def main():
    if len(sys.argv) < 2:
        print(f"Usage: {sys.argv[0]} <path-to-cjsonl>", file=sys.stderr)
        return 2
    return ParityRunner(sys.argv[1]).run_all()


if __name__ == "__main__":
    sys.exit(main())
