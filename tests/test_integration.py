#!/usr/bin/env python3
"""Unified integration test suite for all 6 agentic C23 tools (stdlib-only)."""

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def run(bin_path, args, stdin_data="", cwd=None):
    raw = stdin_data.encode("utf-8") if isinstance(stdin_data, str) else stdin_data
    p = subprocess.run(
        [bin_path, *args],
        input=raw,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=cwd,
        timeout=20,
    )
    return p.returncode, p.stdout.decode("utf-8", errors="replace"), p.stderr.decode("utf-8", errors="replace")


def suite_cyq(bins, tmp):
    cyq = bins["cyq"]
    toml_f = Path(tmp) / "Cargo.toml"
    toml_f.write_text('[package]\nname = "demo"\nversion = "1.2.3"\n\n[dependencies]\nserde = { version = "1.0", features = ["derive"] }\n')
    yaml_f = Path(tmp) / "deploy.yaml"
    yaml_f.write_text(
        "apiVersion: apps/v1\nkind: Deployment\nmetadata:\n  name: web\nspec:\n  replicas: 3\n---\n"
        "apiVersion: v1\nkind: Service\nmetadata:\n  name: web-svc\n"
    )

    rc, out, err = run(cyq, ["-r", ".package.name", str(toml_f)])
    assert rc == 0 and out == "demo\n", f"toml query: rc={rc} out={out!r} err={err!r}"

    rc, out, err = run(cyq, ["-r", "-d", "1", ".metadata.name", str(yaml_f)])
    assert rc == 0 and out == "web-svc\n", f"yaml multi-doc: rc={rc} out={out!r} err={err!r}"

    # Format conversion TOML -> JSON
    rc, out, err = run(cyq, ["-o", "json", "-c", ".package", str(toml_f)])
    assert rc == 0, err
    obj = json.loads(out)
    assert obj["name"] == "demo" and obj["version"] == "1.2.3"

    # In-place YAML mutation
    rc, _, err = run(cyq, ["-i", "-d", "0", ".spec.replicas = 5", str(yaml_f)])
    assert rc == 0, err
    rc, out, err = run(cyq, ["-r", "-d", "0", ".spec.replicas", str(yaml_f)])
    assert rc == 0 and out.strip() == "5", f"yaml inplace: {out!r}"

    # Version & help
    assert run(cyq, ["--version"])[0] == 0
    assert run(cyq, ["--help"])[0] == 0


def suite_cflock(bins, tmp):
    cflock = bins["cflock"]
    lf = str(Path(tmp) / "slot.lock")

    rc, out, err = run(cflock, ["--label", "test-run", lf, "echo", "acquired"])
    assert rc == 0 and out == "acquired\n", f"basic lock: rc={rc} out={out!r} err={err!r}"

    # Contention + --nonblock + --status --json (-o so SIGKILL of cflock drops the lock immediately)
    holder = subprocess.Popen([cflock, "-o", "--label", "e2e-slot", lf, "sleep", "2"])
    try:
        # Wait briefly for holder to acquire lock
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            rc_nb, _, _ = run(cflock, ["-n", "-E", "42", lf, "true"])
            if rc_nb == 42:
                break
            time.sleep(0.02)
        assert rc_nb == 42, f"expected conflict exit 42, got {rc_nb}"

        rc_st, out_st, _ = run(cflock, ["--status", "--json", lf])
        assert rc_st == 1, f"expected status 1 when locked, got {rc_st}"
        info = json.loads(out_st)
        assert info.get("locked") is True and info.get("holder", {}).get("label") == "e2e-slot", info

        t0 = time.monotonic()
        rc_to, _, _ = run(cflock, ["-w", "0.15", "-E", "77", lf, "true"])
        elapsed = time.monotonic() - t0
        assert rc_to == 77 and 0.1 <= elapsed < 1.5, f"timeout: rc={rc_to}, elapsed={elapsed:.3f}s"
    finally:
        holder.kill()
        holder.wait()

    # Immediately unlocked after SIGKILL (kernel flock auto-release!)
    rc_after, out_after, _ = run(cflock, ["--status", "--json", lf])
    assert rc_after == 0 and json.loads(out_after).get("locked") is False


def suite_csd(bins, tmp):
    csd = bins["csd"]
    # Stdin literal & regex capture
    rc, out, err = run(csd, ["-F", "foo", "bar"], "foo baz foo\n")
    assert rc == 0 and out == "bar baz bar\n", f"stdin lit: {out!r} {err!r}"

    rc, out, err = run(csd, [r"([a-z]+)_([0-9]+)", "${2}:${1}"], "item_42 tag_7\n")
    assert rc == 0 and out == "42:item 7:tag\n", f"regex cap: {out!r} {err!r}"

    # Dry-run diff does not modify file
    f = Path(tmp) / "sample.rs"
    f.write_text("use old_crate::alpha;\nuse old_crate::beta;\n")
    rc, out, err = run(csd, ["--dry-run", "-F", "old_crate", "new_crate", str(f)])
    assert rc == 0 and "-use old_crate::alpha;" in out and "+use new_crate::alpha;" in out, f"diff: {out!r} {err!r}"
    assert "old_crate" in f.read_text()

    # Atomic in-place edit
    rc, _, err = run(csd, ["-i", "-F", "old_crate", "new_crate", str(f)])
    assert rc == 0, err
    assert f.read_text() == "use new_crate::alpha;\nuse new_crate::beta;\n"


def suite_cjsonl(bins, tmp):
    cjsonl = bins["cjsonl"]
    log = Path(tmp) / "events.jsonl"
    rows = []
    for i in range(1, 101):
        lv = "error" if i % 10 == 0 else "info"
        rows.append(json.dumps({
            "ts": f"2026-04-12T10:{i//60:02d}:{i%60:02d}Z",
            "level": lv,
            "svc": f"svc{i%3}",
            "metrics": {"ms": i},
        }))
    log.write_text("\n".join(rows) + "\n")

    rc, out, err = run(cjsonl, ["-c", "-w", "level=error", str(log)])
    assert rc == 0 and out.strip() == "10", f"count: rc={rc} out={out!r} err={err!r}"

    rc, out, err = run(cjsonl, ["--stats", "metrics.ms", "--json", str(log)])
    assert rc == 0, err
    st = json.loads(out)
    assert st["count"] == 100 and st["min"] == 1 and st["max"] == 100 and 49 <= st["p50"] <= 51 and 98 <= st["p99"] <= 100, st

    rc, out, err = run(cjsonl, ["-w", "metrics.ms>95", "-f", "level,metrics.ms", "--tail", "3", str(log)])
    assert rc == 0 and len(out.splitlines()) == 3, f"slice/tail: {out!r} {err!r}"


def suite_ctypos(bins, tmp):
    ctypos = bins["ctypos"]
    proj = Path(tmp) / "typo_proj"
    proj.mkdir()
    (proj / "_typos.toml").write_text(
        '[files]\nextend-exclude = ["vendor/**"]\n\n'
        '[default.extend-words]\nflate = "flate"\n'
    )
    (proj / "vendor").mkdir()
    (proj / "vendor" / "ignored.txt").write_text("teh recieve seperate\n")
    src = proj / "main.rs"
    src.write_text("// teh flate function recieved data\nlet getRecievedValue = 1;\n")

    rc, out, err = run(ctypos, ["--format", "json", str(proj)])
    assert rc == 2, f"expected rc=2 for typos found, got {rc} (out={out!r} err={err!r})"
    assert "teh" in out and "Recieved" in out and "flate" not in out and "ignored.txt" not in out, out

    # --write-changes fixes typos preserving case
    rc, _, err = run(ctypos, ["-w", str(proj)])
    assert rc in (0, 2), err
    fixed = src.read_text()
    assert "the flate function received data" in fixed and "getReceivedValue" in fixed, fixed

    # Clean re-check exits 0
    rc, out, _ = run(ctypos, [str(proj)])
    assert rc == 0, f"expected clean rc=0, got {rc} ({out!r})"


def suite_cwt(bins, tmp):
    cwt = bins["cwt"]
    base = Path(tmp) / "repos"
    base.mkdir()
    main_repo = base / "proj"
    main_repo.mkdir()
    env = os.environ.copy()
    env.update({"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"})
    subprocess.run(["git", "init", "-b", "main"], cwd=main_repo, env=env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    (main_repo / "a.txt").write_text("hello\n")
    subprocess.run(["git", "add", "a.txt"], cwd=main_repo, env=env, check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["git", "commit", "--no-gpg-sign", "-m", "init"], cwd=main_repo, env=env, check=True, stdout=subprocess.DEVNULL)

    wt_dir = base / "proj.feat"
    subprocess.run(["git", "worktree", "add", "-b", "feat/fast", str(wt_dir)], cwd=main_repo, env=env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    (wt_dir / "a.txt").write_text("modified content\n")

    rc, out, err = run(cwt, ["--json", str(base)])
    assert rc == 0, f"cwt failed: rc={rc} err={err!r}"
    items = json.loads(out)
    by_name = {x["name"]: x for x in items}
    assert "proj" in by_name and "proj.feat" in by_name, by_name
    assert by_name["proj"]["branch"] == "main" and by_name["proj"]["dirty"] is False
    assert by_name["proj.feat"]["branch"] == "feat/fast" and by_name["proj.feat"]["dirty"] is True and by_name["proj.feat"]["is_linked"] is True


def main():
    ap = argparse.ArgumentParser()
    for name in ("cyq", "cflock", "csd", "cjsonl", "ctypos", "cwt"):
        ap.add_argument(f"--{name}", required=True)
    ns = ap.parse_args()
    bins = {k: os.path.abspath(getattr(ns, k)) for k in ("cyq", "cflock", "csd", "cjsonl", "ctypos", "cwt")}
    suites = [
        ("cyq", suite_cyq),
        ("cflock", suite_cflock),
        ("csd", suite_csd),
        ("cjsonl", suite_cjsonl),
        ("ctypos", suite_ctypos),
        ("cwt", suite_cwt),
    ]
    failures = []
    with tempfile.TemporaryDirectory(prefix="agentic_int_") as tmp:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(suites)) as ex:
            futs = {ex.submit(fn, bins, tmp): name for name, fn in suites}
            for fut in concurrent.futures.as_completed(futs):
                name = futs[fut]
                try:
                    fut.result()
                    print(f"[PASS] {name}")
                except Exception as exc:
                    print(f"[FAIL] {name}: {exc}", file=sys.stderr)
                    failures.append((name, exc))
    if failures:
        print(f"agentic integration tests: {len(suites)-len(failures)}/{len(suites)} passed", file=sys.stderr)
        return 1
    print(f"agentic integration tests: {len(suites)}/{len(suites)} suites passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
