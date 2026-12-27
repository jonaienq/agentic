#!/usr/bin/env python3
"""Comprehensive, self-contained integration & differential parity suite for cdu (stdlib-only)."""

import concurrent.futures
import json
import os
import pty
import select
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

BDU = "/opt/homebrew/bin/bdu" if os.path.exists("/opt/homebrew/bin/bdu") else shutil.which("bdu")
SYS_DU = "/usr/bin/du" if os.path.exists("/usr/bin/du") else shutil.which("du")
CACHEDIR_SIG = "Signature: 8a477f597d28d172789f06886806bc55\n"


def run_cmd(binary, args, stdin_data=b"", timeout=15):
    p = subprocess.run(
        [binary, *args],
        input=stdin_data,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout,
    )
    return p.returncode, p.stdout, p.stderr


def make_rich_fixture(base: Path):
    """Create a fixture exercising nested dirs, extensions, hardlinks, symlinks, cycles, caches."""
    (base / "a" / "sub").mkdir(parents=True)
    (base / "b").mkdir()
    (base / "empty").mkdir()
    (base / "cache_dir").mkdir()
    (base / "bad_cache").mkdir()
    (base / "sym_cache").mkdir()

    (base / "a" / "f1.txt").write_bytes(b"a" * 4096)
    (base / "a" / "sub" / "f2.rs").write_bytes(b"b" * 8192)
    (base / "a" / "sub" / "libfoo.so.1.2").write_bytes(b"s" * 2048)
    (base / "b" / "f3.rs").write_bytes(b"c" * 12288)
    (base / "b" / "README").write_bytes(b"r" * 512)
    (base / "b" / "quoted \"name\" \\slash.txt").write_bytes(b"q" * 1024)

    # Valid CACHEDIR.TAG (43-byte signature)
    (base / "cache_dir" / "CACHEDIR.TAG").write_text(CACHEDIR_SIG, encoding="utf-8")
    (base / "cache_dir" / "big.bin").write_bytes(b"c" * 32768)

    # Invalid CACHEDIR.TAG signature -> must NOT be skipped
    (base / "bad_cache" / "CACHEDIR.TAG").write_text("Signature: wrong\n", encoding="utf-8")
    (base / "bad_cache" / "keep.bin").write_bytes(b"k" * 4096)

    # Symlink CACHEDIR.TAG -> must NOT be skipped (O_NOFOLLOW)
    os.symlink(base / "cache_dir" / "CACHEDIR.TAG", base / "sym_cache" / "CACHEDIR.TAG")
    (base / "sym_cache" / "keep2.bin").write_bytes(b"m" * 4096)

    # Hardlinks: same dir (a/hl_same.txt) and sibling dir (b/hl_sib.txt)
    os.link(base / "a" / "f1.txt", base / "a" / "hl_same.txt")
    os.link(base / "a" / "f1.txt", base / "b" / "hl_sib.txt")

    # Symlink to file, symlink to dir, and symlink cycle to root
    os.symlink(base / "a" / "sub" / "f2.rs", base / "b" / "sym_file.rs")
    os.symlink(base / "a" / "sub", base / "b" / "sym_dir")
    os.symlink(base, base / "a" / "loop_root")


def suite_cli_and_errors(binary, tmp):
    root = Path(tmp) / "cli_errors"
    root.mkdir()
    (root / "ok.bin").write_bytes(b"x" * 4096)
    (root / "=z").write_bytes(b"z" * 4096)

    # --help and -V / --version short-circuit with rc=0
    rc, out, _ = run_cmd(binary, ["--help"])
    assert rc == 0 and b"--block-size" in out and b"--inodes" in out
    rc, out, _ = run_cmd(binary, ["-V"])
    assert rc == 0 and out.startswith(b"cdu ")
    rc, out, _ = run_cmd(binary, ["--version"])
    assert rc == 0 and out.startswith(b"cdu ")

    # Invalid options and mutually exclusive flag conflicts -> rc=2
    bad_invocations = [
        ["--does-not-exist", str(root)],
        ["-k", "-m", str(root)],
        ["-b", "-k", str(root)],
        ["-b", "-m", str(root)],
        ["-B1", "-k", str(root)],
        ["-B1", "-m", str(root)],
        ["-B1", "-b", str(root)],
        ["-B1", "-h", str(root)],
        ["-B0", "-s", str(root)],
        ["-B1.5K", "-s", str(root)],
        ["-s", "-d", "1", str(root)],
        ["-t", "-0", str(root)],
        ["-t", "-0K", str(root)],
        ["--sort", "bogus", str(root)],
        ["-o", str(root / "out.ncdu"), str(root), str(root / "ok.bin")],
    ]
    for args in bad_invocations:
        rc, _, _ = run_cmd(binary, args)
        assert rc == 2, f"expected rc=2 for {args}, got {rc}"

    # -E==z strips leading '=' of short option value, excluding literal '=z'
    rc_all, out_all, _ = run_cmd(binary, ["-sb", str(root)])
    rc_ex, out_ex, _ = run_cmd(binary, ["-sb", "-E==z", str(root)])
    assert rc_all == 0 and rc_ex == 0
    assert int(out_all.decode().split("\t")[0]) - int(out_ex.decode().split("\t")[0]) == 4096

    # Missing root -> rc=1 (never rc=2), valid + missing prints valid and exits 1
    missing = str(root / "no_such_path")
    rc, _, err = run_cmd(binary, ["-sb", missing])
    assert rc == 1 and len(err) > 0, f"missing path: rc={rc}, err={err!r}"
    rc, out, err = run_cmd(binary, ["-sb", str(root / "ok.bin"), missing])
    assert rc == 1 and b"4096\t" in out and len(err) > 0

    # Permission edge cases (skip if running as root where chmod is bypassed)
    if os.geteuid() != 0:
        exec_only = root / "exec_only"
        exec_only.mkdir()
        (exec_only / "direct.bin").write_bytes(b"d" * 2048)
        os.chmod(exec_only, 0o111)
        no_exec = root / "no_exec"
        no_exec.mkdir()
        (no_exec / "hidden.bin").write_bytes(b"h" * 2048)
        os.chmod(no_exec, 0o444)
        try:
            # chmod 111 parent allows statting direct file cleanly
            rc, out, _ = run_cmd(binary, ["-sb", str(exec_only / "direct.bin")])
            assert rc == 0 and out.decode().startswith("2048\t"), out.decode()
            # Unreadable dir prints own size line, stderr diagnostic, rc=1
            rc, out, err = run_cmd(binary, ["-sb", str(exec_only)])
            assert rc == 1 and str(exec_only).encode() in out and len(err) > 0
            # chmod 444 dir under --json returns valid JSON and rc=1
            rc, out, _ = run_cmd(binary, ["--json", str(no_exec)])
            assert rc == 1
            j = json.loads(out.decode())
            assert j["errors"] >= 1
        finally:
            os.chmod(exec_only, 0o755)
            os.chmod(no_exec, 0o755)


def suite_du_modes_and_units(binary, tmp):
    root = Path(tmp) / "du_modes"
    root.mkdir()
    make_rich_fixture(root)

    # -b, -k, -m, -B1, -B1K, -B1KB, -B4096, -BK, -B1 -a, -h, --si
    rc_b1, out_b1, _ = run_cmd(binary, ["-sB1", str(root)])
    rc_k, out_k, _ = run_cmd(binary, ["-sk", str(root)])
    rc_bk, out_bk, _ = run_cmd(binary, ["-sBK", str(root)])
    rc_b1k, out_b1k, _ = run_cmd(binary, ["-sB1K", str(root)])
    rc_b1kb, out_b1kb, _ = run_cmd(binary, ["-sB1KB", str(root)])
    rc_b4k, out_b4k, _ = run_cmd(binary, ["-sB4096", str(root)])
    rc_m, out_m, _ = run_cmd(binary, ["-sm", str(root)])
    rc_b, out_b, _ = run_cmd(binary, ["-sb", str(root)])
    rc_b1a, out_b1a, _ = run_cmd(binary, ["-sB1", "-a", str(root)])
    assert all(r == 0 for r in [rc_b1, rc_k, rc_bk, rc_b1k, rc_b1kb, rc_b4k, rc_m, rc_b, rc_b1a])

    disk_bytes = int(out_b1.decode().split("\t")[0])
    assert int(out_k.decode().split("\t")[0]) == (disk_bytes + 1023) // 1024
    assert out_bk == out_k == out_b1k
    assert int(out_b1kb.decode().split("\t")[0]) == (disk_bytes + 999) // 1000
    assert int(out_b4k.decode().split("\t")[0]) == (disk_bytes + 4095) // 4096
    assert int(out_m.decode().split("\t")[0]) == (disk_bytes + 1048575) // 1048576
    assert out_b == out_b1a  # -B1 -a matches -b

    # -h and --si
    rc_h, out_h, _ = run_cmd(binary, ["-sh", str(root)])
    rc_si, out_si, _ = run_cmd(binary, ["-s", "--si", str(root)])
    assert rc_h == 0 and rc_si == 0
    assert out_h.decode().split("\t")[0].endswith(("K", "M", "G"))
    assert out_si.decode().split("\t")[0].endswith(("k", "M", "G"))

    # -S separate-dirs: root has no direct regular files, so -bS root == 0 while a/sub == 10240
    rc_s, out_s, _ = run_cmd(binary, ["-bS", str(root)])
    assert rc_s == 0
    lines_s = dict(line.split("\t")[::-1] for line in out_s.decode().splitlines())
    assert int(lines_s[str(root)]) == 0
    assert int(lines_s[str(root / "a" / "sub")]) == 8192 + 2048

    # --inodes and --time
    rc_ino, out_ino, _ = run_cmd(binary, ["-s", "--inodes", str(root)])
    assert rc_ino == 0 and int(out_ino.decode().split("\t")[0]) >= 15
    rc_t, out_t, _ = run_cmd(binary, ["-s", "--time", str(root)])
    assert rc_t == 0
    parts = out_t.decode().splitlines()[0].split("\t")
    assert len(parts) == 3 and len(parts[1]) == 16 and parts[1][4] == "-" and parts[1][13] == ":"

    # -t positive & negative thresholds; -c total remains UNFILTERED
    rc_tp, out_tp, _ = run_cmd(binary, ["-sbc", "-t", "15K", str(root / "a"), str(root / "b")])
    rc_tn, out_tn, _ = run_cmd(binary, ["-sbc", "-t", "-15K", str(root / "a"), str(root / "b")])
    rc_all, out_all, _ = run_cmd(binary, ["-sbc", str(root / "a"), str(root / "b")])
    assert rc_tp == 0 and rc_tn == 0 and rc_all == 0
    tot_all = out_all.decode().splitlines()[-1]
    assert out_tp.decode().splitlines()[-1] == tot_all
    assert out_tn.decode().splitlines()[-1] == tot_all
    assert len(out_tp.decode().splitlines()) + len(out_tn.decode().splitlines()) >= 3

    # -d 0 matches -s; -d 1 lists depth-1 dirs and root
    rc_d0, out_d0, _ = run_cmd(binary, ["-b", "-d", "0", str(root)])
    assert rc_d0 == 0 and out_d0 == out_b
    rc_d1, out_d1, _ = run_cmd(binary, ["-b", "-d", "1", str(root)])
    assert rc_d1 == 0
    d1_paths = [l.split("\t")[1] for l in out_d1.decode().splitlines()]
    assert str(root / "a") in d1_paths and str(root / "a" / "sub") not in d1_paths and d1_paths[-1] == str(root)


def suite_hardlinks_and_symlinks(binary, tmp):
    root = Path(tmp) / "hl_sym"
    root.mkdir()
    (root / "a" / "sub").mkdir(parents=True)
    (root / "b").mkdir()
    (root / "a" / "shared.bin").write_bytes(b"s" * 4096)
    (root / "a" / "sub" / "own_a.bin").write_bytes(b"a" * 2048)
    (root / "b" / "own_b.bin").write_bytes(b"b" * 3072)
    os.link(root / "a" / "shared.bin", root / "a" / "shared_same.bin")
    os.link(root / "a" / "shared.bin", root / "b" / "shared_sib.bin")
    os.link(root / "a" / "sub" / "own_a.bin", root / "a" / "nested_hl.bin")

    # LCA semantics on -b -d 1:
    # - shared.bin (4096) is in a/ and b/ -> LCA is root! Neither a/ nor b/ gets charged 4096!
    # - own_a.bin (2048) is in a/ and a/sub/ -> LCA is a/! a/ gets 2048, a/sub/ gets 0!
    rc, out, _ = run_cmd(binary, ["-b", "-d", "2", str(root)])
    assert rc == 0
    by_path = {l.split("\t")[1]: int(l.split("\t")[0]) for l in out.decode().splitlines()}
    assert by_path[str(root / "a" / "sub")] == 0, f"nested hardlink leaked to a/sub: {by_path}"
    assert by_path[str(root / "a")] == 2048, f"dir a wrong LCA total: {by_path}"
    assert by_path[str(root / "b")] == 3072, f"dir b wrong LCA total: {by_path}"
    assert by_path[str(root)] == 4096 + 2048 + 3072, f"root wrong total: {by_path}"

    # Multi-operand order: a b credits a first, b a credits b first; -l counts both!
    rc1, out1, _ = run_cmd(binary, ["-sb", str(root / "a"), str(root / "b")])
    rc2, out2, _ = run_cmd(binary, ["-sb", str(root / "b"), str(root / "a")])
    rc_l, out_l, _ = run_cmd(binary, ["-sbl", str(root / "a"), str(root / "b")])
    assert rc1 == 0 and rc2 == 0 and rc_l == 0
    m1 = {l.split("\t")[1]: int(l.split("\t")[0]) for l in out1.decode().splitlines()}
    m2 = {l.split("\t")[1]: int(l.split("\t")[0]) for l in out2.decode().splitlines()}
    ml = {l.split("\t")[1]: int(l.split("\t")[0]) for l in out_l.decode().splitlines()}
    assert m1[str(root / "a")] == 4096 + 2048 and m1[str(root / "b")] == 3072
    assert m2[str(root / "b")] == 4096 + 3072 and m2[str(root / "a")] == 2048
    assert ml[str(root / "a")] == 4096 * 2 + 2048 * 2 and ml[str(root / "b")] == 4096 + 3072

    # Repeated file operand `f f` dedups unless `-l`; `d d/f` counts file once
    f = str(root / "b" / "own_b.bin")
    rc, out, _ = run_cmd(binary, ["-sb", f, f])
    assert rc == 0 and len(out.decode().splitlines()) == 1
    rc, out, _ = run_cmd(binary, ["-sbl", f, f])
    assert rc == 0 and len(out.decode().splitlines()) == 2
    rc, out, _ = run_cmd(binary, ["-sbc", str(root / "b"), f])
    assert rc == 0 and int(out.decode().splitlines()[-1].split("\t")[0]) == 4096 + 3072

    # Symlink modes: -P vs -H vs -L last-wins, trailing slash, -L dedup & cycle termination
    sym_dir = root / "sym_to_b"
    os.symlink(root / "b", sym_dir)
    os.symlink(root / "b" / "own_b.bin", root / "a" / "sym_to_own_b")
    os.symlink(root, root / "b" / "cycle_to_root")

    rc_p, out_p, _ = run_cmd(binary, ["-sb", "-L", "-H", "-P", str(sym_dir)])
    rc_h, out_h, _ = run_cmd(binary, ["-sb", "-P", "-L", "-H", str(sym_dir)])
    rc_ts, out_ts, _ = run_cmd(binary, ["-sb", str(sym_dir) + "/"])
    assert rc_p == 0 and rc_h == 0 and rc_ts == 0
    # b/ contains shared_sib.bin (4096), own_b.bin (3072), and symlink cycle_to_root (len(str(root)))
    expect_b_apparent = 4096 + 3072 + len(str(root).encode())
    assert int(out_p.decode().split("\t")[0]) == len(str(root / "b").encode())
    assert int(out_h.decode().split("\t")[0]) == expect_b_apparent
    assert int(out_ts.decode().split("\t")[0]) == expect_b_apparent

    # -L terminates cleanly on symlink cycle and dedups symlinked nlink==1 target unless -l
    rc_L, out_L, _ = run_cmd(binary, ["-sbL", str(root)])
    rc_Ll, out_Ll, _ = run_cmd(binary, ["-sbLl", str(root)])
    assert rc_L == 0 and rc_Ll == 0
    assert int(out_L.decode().split("\t")[0]) == 4096 + 2048 + 3072
    assert int(out_Ll.decode().split("\t")[0]) > int(out_L.decode().split("\t")[0])


def suite_exclusions(binary, tmp):
    root = Path(tmp) / "exclusions"
    root.mkdir()
    make_rich_fixture(root)

    # --exclude-caches skips valid CACHEDIR.TAG dir, keeps invalid signature & symlink tag
    for sub, expect_zero in [("cache_dir", True), ("bad_cache", False), ("sym_cache", False)]:
        rc, out, _ = run_cmd(binary, ["-sb", "--exclude-caches", str(root / sub)])
        assert rc == 0
        val = int(out.decode().split("\t")[0])
        if expect_zero:
            assert val == 0, f"{sub} should be excluded (got {val})"
        else:
            assert val >= 4096, f"{sub} should NOT be excluded (got {val})"

    # --exclude-caches works identically in sum_fast (-sb) AND stream_summary (--json)
    rc1, out1, _ = run_cmd(binary, ["-sb", "--exclude-caches", str(root)])
    rc2, out2, _ = run_cmd(binary, ["--json", "--exclude-caches", str(root)])
    assert rc1 == 0 and rc2 == 0
    j = json.loads(out2.decode())
    assert int(out1.decode().split("\t")[0]) == j["apparent_bytes"]
    assert not any("cache_dir" in e["path"] for e in j["entries"])

    # -E repeatable globs (basename + path + dir-only)
    rc_all, out_all, _ = run_cmd(binary, ["-sb", str(root)])
    rc_e, out_e, _ = run_cmd(binary, ["-sb", "-E", "*.rs", "-E", "cache_dir/", str(root)])
    assert rc_all == 0 and rc_e == 0
    assert int(out_all.decode().split("\t")[0]) - int(out_e.decode().split("\t")[0]) >= 32768 + 8192 + 12288

    # --exclude-kernfs and -x execute cleanly
    rc, _, _ = run_cmd(binary, ["-sbx", "--exclude-kernfs", str(root)])
    assert rc == 0


def suite_reports_and_json(binary, tmp):
    root = Path(tmp) / "reports"
    root.mkdir()
    make_rich_fixture(root)

    # --json RFC 8259 validity, total_entries, truncated, --top 0 vs --top 2
    rc0, out0, _ = run_cmd(binary, ["--json", "--top", "0", str(root)])
    assert rc0 == 0
    j0 = json.loads(out0.decode())
    assert j0["entries"] == [] and j0["total_entries"] >= 10 and j0["truncated"] is True

    rc2, out2, _ = run_cmd(binary, ["--json", "--top", "2", str(root)])
    assert rc2 == 0
    j2 = json.loads(out2.decode())
    assert len(j2["entries"]) == 2 and j2["total_entries"] == j0["total_entries"] and j2["truncated"] is True

    # --json --by-ext --min-bytes filters by_ext
    rc_ext, out_ext, _ = run_cmd(binary, ["--json", "--by-ext", "--min-bytes", "10K", str(root)])
    assert rc_ext == 0
    jext = json.loads(out_ext.decode())
    assert "by_ext" in jext and all(e["bytes"] >= 10240 for e in jext["by_ext"])

    # --json missing root returns valid JSON with "error" and rc=1
    rc_err, out_err, _ = run_cmd(binary, ["--json", str(root / "missing_xyz")])
    assert rc_err == 1
    jerr = json.loads(out_err.decode())
    assert "error" in jerr and jerr["errors"] == 1 and jerr["entries"] == []

    # --flat includes hardlink sibling path without inflating total
    rc_fl, out_fl, _ = run_cmd(binary, ["--flat", "--top", "100", str(root)])
    assert rc_fl == 0 and b"hl_sib.txt" in out_fl and b"hl_same.txt" in out_fl

    # --no-tui, --tree, --tree -d 1, --tree --by-ext, --by-ext, --paths-only, -0
    for flags in [
        ["--no-tui"],
        ["--no-tui", "-d", "1"],
        ["--tree"],
        ["--tree", "-d", "1"],
        ["--tree", "--by-ext"],
        ["--by-ext"],
        ["--paths-only"],
        ["-0"],
        ["--no-tui", "--sort", "name"],
        ["--no-tui", "--sort", "count"],
    ]:
        rc, out, err = run_cmd(binary, [*flags, str(root)])
        assert rc == 0 and len(out) > 0, f"{flags}: rc={rc}, err={err.decode()}"
        if "-0" in flags:
            assert b"\x00" in out and b"hl_sib.txt" in out
        if "--tree" in flags and "--by-ext" in flags:
            assert b"By extension:" in out

    # Parallel -j 1 vs -j 8 deterministic parity on equal-size tie-breaking fixture
    ties = Path(tmp) / "ties"
    ties.mkdir()
    for d in ["d1", "d2", "d3", "d4"]:
        (ties / d).mkdir()
        for f in ["same.txt", "alpha.txt", "zeta.txt"]:
            (ties / d / f).write_bytes(b"t" * 4096)
    rc_j1, out_j1, _ = run_cmd(binary, ["-j", "1", "--json", "--top", "5", str(ties)])
    rc_j8, out_j8, _ = run_cmd(binary, ["-j", "8", "--json", "--top", "5", str(ties)])
    assert rc_j1 == 0 and rc_j8 == 0 and out_j1 == out_j8, "parallel top-K tie-break diverged"

    # Non-UTF-8 filename test (Linux/Unix filesystems that allow raw bytes; APFS rejects EILSEQ)
    raw_dir = Path(tmp) / "non_utf8"
    raw_dir.mkdir()
    raw_file = os.fsencode(str(raw_dir)) + b"/bad_\xff_name.bin"
    try:
        with open(raw_file, "wb") as fp:
            fp.write(b"x" * 4096)
        rc_nu, out_nu, _ = run_cmd(binary, ["--json", str(raw_dir)])
        assert rc_nu == 0
        jnu = json.loads(out_nu.decode("utf-8"))
        assert any("name_raw_hex" in e and "path_raw_hex" in e for e in jnu["entries"])
    except OSError:
        pass  # APFS rejects non-UTF-8 filenames at kernel level


def suite_ncdu_roundtrip_and_interop(binary, tmp):
    root = Path(tmp) / "ncdu_rt"
    root.mkdir()
    make_rich_fixture(root)
    snap = Path(tmp) / "snap.ncdu"

    # Export to file & stdout ('-')
    rc_f, _, err_f = run_cmd(binary, ["-o", str(snap), str(root)])
    rc_s, out_s, err_s = run_cmd(binary, ["-o", "-", str(root)])
    assert rc_f == 0 and rc_s == 0, f"{err_f!r} {err_s!r}"
    doc = json.loads(out_s.decode())
    assert doc[0] == 1 and doc[1] == 0 and doc[2]["progname"] == "cdu"

    # Verify EVERY hardlink entry carries real asize/dsize in ncdu export!
    raw_txt = out_s.decode()
    assert '"name":"hl_sib.txt","asize":4096' in raw_txt, f"missing real asize on hardlink: {raw_txt}"

    # Import back from file & stdin ('-'): dedup vs -l count-links both exact!
    rc1, j_live_b, _ = run_cmd(binary, ["--json", str(root)])
    rc2, j_imp_b, err2 = run_cmd(binary, ["-f", str(snap), "--json"])
    rc3, j_std_b, err3 = run_cmd(binary, ["-f", "-", "--json"], stdin_data=out_s)
    rc4, j_imp_l, _ = run_cmd(binary, ["-f", "-", "-l", "--json"], stdin_data=out_s)
    assert rc1 == 0 and rc2 == 0 and rc3 == 0 and rc4 == 0, f"{err2!r} {err3!r}"
    j_live = json.loads(j_live_b.decode())
    j_imp = json.loads(j_imp_b.decode())
    j_std = json.loads(j_std_b.decode())
    j_l = json.loads(j_imp_l.decode())
    assert j_live["disk_bytes"] == j_imp["disk_bytes"] == j_std["disk_bytes"]
    assert j_live["apparent_bytes"] == j_imp["apparent_bytes"] == j_std["apparent_bytes"]
    assert j_l["apparent_bytes"] == j_imp["apparent_bytes"] + 4096 * 2  # 2 extra hardlinks counted!

    # Single-file root ncdu export & import roundtrip
    sf = root / "b" / "f3.rs"
    rc_sf, sf_out, _ = run_cmd(binary, ["-o", "-", str(sf)])
    assert rc_sf == 0
    sf_doc = json.loads(sf_out.decode())
    assert isinstance(sf_doc[3], list)
    rc_sfi, sfi_json, _ = run_cmd(binary, ["-f", "-", "--json"], stdin_data=sf_out)
    assert rc_sfi == 0 and json.loads(sfi_json.decode())["apparent_bytes"] == 12288

    # Reject malformed / NUL-leading ncdu input cleanly
    for bad in [b"\x00invalid", b"{}", b"[2,0,{},[]]", b"[1,0,{},"]:
        rc_bad, _, _ = run_cmd(binary, ["-f", "-", "--json"], stdin_data=bad)
        assert rc_bad != 0, f"should reject bad ncdu input {bad!r}"

    # Cross-interop with bdu when installed
    if BDU:
        rc_b_imp, b_imp_out, b_err = run_cmd(BDU, ["-f", "-", "--json"], stdin_data=out_s)
        assert rc_b_imp == 0, b_err.decode()
        jb = json.loads(b_imp_out.decode())
        assert jb["disk_bytes"] == j_live["disk_bytes"]
        assert jb["apparent_bytes"] == j_live["apparent_bytes"]

        rc_b_exp, b_exp_out, _ = run_cmd(BDU, ["-o", "-", str(root)])
        assert rc_b_exp == 0
        rc_c_imp, c_imp_out, c_err = run_cmd(binary, ["-f", "-", "--json"], stdin_data=b_exp_out)
        assert rc_c_imp == 0, c_err.decode()
        jc = json.loads(c_imp_out.decode())
        assert jc["disk_bytes"] == j_live["disk_bytes"]
        assert jc["apparent_bytes"] == j_live["apparent_bytes"]


def suite_tui_pty(binary, tmp):
    root = Path(tmp) / "tui_pty"
    root.mkdir()
    (root / "hello.bin").write_bytes(b"x" * 4096)

    master, slave = pty.openpty()
    proc = None
    chunks = []
    try:
        env = os.environ.copy()
        env.setdefault("TERM", "xterm-256color")
        proc = subprocess.Popen(
            [binary, str(root)],
            stdin=slave,
            stdout=slave,
            stderr=slave,
            env=env,
            close_fds=True,
        )
        os.close(slave)
        slave = -1

        # Wait briefly for initial TUI frame, then send 'q' to exit cleanly
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            r, _, _ = select.select([master], [], [], 0.1)
            if r:
                try:
                    data = os.read(master, 4096)
                    if data:
                        chunks.append(data)
                        if b"\x1b[?1049h" in b"".join(chunks):
                            break
                except OSError:
                    break
        os.write(master, b"q")

        exit_deadline = time.monotonic() + 8.0
        next_q = time.monotonic() + 0.3
        while proc.poll() is None and time.monotonic() < exit_deadline:
            r, _, _ = select.select([master], [], [], 0.1)
            if r:
                try:
                    data = os.read(master, 4096)
                    if not data:
                        break
                    chunks.append(data)
                except OSError:
                    break
            elif time.monotonic() >= next_q:
                try:
                    os.write(master, b"q")
                except OSError:
                    pass
                next_q = time.monotonic() + 0.3
        # Drain any trailing restore bytes
        for _ in range(5):
            r, _, _ = select.select([master], [], [], 0.05)
            if not r:
                break
            try:
                data = os.read(master, 4096)
                if not data:
                    break
                chunks.append(data)
            except OSError:
                break

        rc = proc.wait(timeout=3)
        screen = b"".join(chunks)
        assert rc == 0, f"TUI exited with rc={rc}"
        assert b"\x1b[?1049l" in screen and b"\x1b[?25h" in screen, "TUI did not restore terminal"
    finally:
        if slave >= 0:
            os.close(slave)
        os.close(master)
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait()


def suite_round5_upstream(binary, tmp):
    root = Path(tmp) / "round5_export"
    root.mkdir()
    (root / "file.txt").write_bytes(b"hello world\n")

    # dundee/gdu#873: -o <existing_dir> must fail fast with EISDIR before scanning
    out_dir = Path(tmp) / "export_is_dir"
    out_dir.mkdir()
    rc, out, err = run_cmd(binary, ["-o", str(out_dir), str(root)])
    assert rc != 0, f"expected non-zero exit when -o points to directory, got {rc}"
    assert b"cannot open" in err and (b"directory" in err.lower() or b"is a dir" in err.lower()), (
        f"unexpected stderr for -o <dir>: {err!r}"
    )

    # -o <nonexistent_parent>/out.json must fail fast
    bad_out = Path(tmp) / "no_such_parent_dir" / "out.json"
    rc2, _, err2 = run_cmd(binary, ["-o", str(bad_out), str(root)])
    assert rc2 != 0 and b"cannot open" in err2, f"expected fail-fast error, got rc={rc2} err={err2!r}"

    # Valid -o file still succeeds and creates valid ncdu JSON
    good_out = Path(tmp) / "valid_export.json"
    rc3, _, err3 = run_cmd(binary, ["-o", str(good_out), str(root)])
    assert rc3 == 0, f"valid export failed: rc={rc3} err={err3!r}"
    data = json.loads(good_out.read_text())
    assert data[0] == 1 and data[1] == 0


def suite_wishlist_features(binary, tmp):
    # 1. --shared-blocks APFS clone / reflink extent deduplication (dust#645)
    sb_root = Path(tmp) / "shared_blocks"
    sb_root.mkdir()
    orig = sb_root / "orig.bin"
    orig.write_bytes(b"A" * (256 * 1024))
    uniq = sb_root / "unique.bin"
    uniq.write_bytes(b"B" * (256 * 1024))
    sub = sb_root / "sub"
    sub.mkdir()
    clone1 = sb_root / "clone1.bin"
    clone2 = sb_root / "clone2.bin"
    clone3 = sub / "clone3.bin"

    cloned = False
    if sys.platform == "darwin":
        c_res = subprocess.run(["cp", "-c", str(orig), str(clone1)], capture_output=True)
        if c_res.returncode == 0:
            subprocess.check_call(["cp", "-c", str(orig), str(clone2)])
            subprocess.check_call(["cp", "-c", str(orig), str(clone3)])
            cloned = True
    elif sys.platform.startswith("linux"):
        c_res = subprocess.run(["cp", "--reflink=always", str(orig), str(clone1)], capture_output=True)
        if c_res.returncode == 0:
            subprocess.check_call(["cp", "--reflink=always", str(orig), str(clone2)])
            subprocess.check_call(["cp", "--reflink=always", str(orig), str(clone3)])
            cloned = True

    if cloned:
        # Without --shared-blocks: all 5 files (~1280 KiB) counted
        rc_plain, out_plain, _ = run_cmd(binary, ["-sk", str(sb_root)])
        assert rc_plain == 0
        kib_plain = int(out_plain.decode().split()[0])

        # With --shared-blocks: 3 clones deduplicated -> ~512 KiB (orig + unique)
        rc_sb, out_sb, _ = run_cmd(binary, ["--shared-blocks", "-sk", str(sb_root)])
        assert rc_sb == 0
        kib_sb = int(out_sb.decode().split()[0])
        assert kib_plain >= 5 * 256, f"expected >=1280 KiB without --shared-blocks, got {kib_plain}"
        assert kib_sb <= 2 * 256 + 32, (
            f"expected ~512 KiB with --shared-blocks, got {kib_sb} (plain={kib_plain})"
        )
        assert kib_sb >= 2 * 256, f"expected >=512 KiB with --shared-blocks, got {kib_sb}"

        # JSON mode: disk_bytes deduplicated, apparent_bytes preserves full logical sum
        rc_j, out_j, _ = run_cmd(binary, ["--shared-blocks", "--json", str(sb_root)])
        assert rc_j == 0
        j = json.loads(out_j.decode())
        assert j["disk_bytes"] <= 2 * 256 * 1024 + 32768, f"json disk_bytes not deduped: {j}"
        assert j["apparent_bytes"] == 5 * 256 * 1024, f"json apparent_bytes wrong: {j}"

        # Direct file operands deduplicated too
        rc_ops, out_ops, _ = run_cmd(binary, ["--shared-blocks", "-skc", str(orig), str(clone1)])
        assert rc_ops == 0
        op_lines = out_ops.decode().strip().splitlines()
        total_kib = int(op_lines[-1].split()[0])
        assert total_kib == 256, f"expected 256 KiB total for orig+clone1, got {op_lines}"
    else:
        # Fallback smoke test on non-reflink filesystems
        rc_sb, _, _ = run_cmd(binary, ["--shared-blocks", "-sk", str(sb_root)])
        assert rc_sb == 0

    # 2. Standalone --exclude-firmlinks (ncdu)
    rc_ef, out_ef, _ = run_cmd(binary, ["--exclude-firmlinks", "-sk", str(sb_root)])
    rc_noef, out_noef, _ = run_cmd(binary, ["-sk", str(sb_root)])
    assert rc_ef == 0 and rc_noef == 0 and out_ef == out_noef
    rc_help, out_help, _ = run_cmd(binary, ["--help"])
    assert rc_help == 0 and b"--exclude-firmlinks" in out_help and b"--shared-blocks" in out_help

    # 3. TUI 't' key (Move to Trash) PTY test with temp HOME (dua#460)
    trash_home = Path(tmp) / "tui_trash_home"
    trash_work = Path(tmp) / "tui_trash_work"
    trash_work.mkdir()
    target_file = trash_work / "trash_me.bin"
    target_file.write_bytes(b"T" * 8192)
    if sys.platform == "darwin":
        trash_files = trash_home / ".Trash"
    else:
        trash_files = trash_home / ".local" / "share" / "Trash" / "files"
    trash_files.mkdir(parents=True)

    master, slave = pty.openpty()
    proc = None
    chunks = []
    try:
        env = dict(os.environ)
        env["TERM"] = "xterm-256color"
        env["HOME"] = str(trash_home)
        env.pop("XDG_DATA_HOME", None)
        proc = subprocess.Popen(
            [binary, str(trash_work)],
            stdin=slave,
            stdout=slave,
            stderr=slave,
            env=env,
            close_fds=True,
        )
        os.close(slave)
        slave = -1

        # Wait until scan finishes and target_file is rendered with 't:trash' in footer
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            r, _, _ = select.select([master], [], [], 0.1)
            if r:
                try:
                    data = os.read(master, 4096)
                    if data:
                        chunks.append(data)
                        if b"trash_me.bin" in b"".join(chunks):
                            break
                except OSError:
                    break
        screen_before = b"".join(chunks)
        assert b"t:trash" in screen_before, f"missing t:trash in TUI help bar: {screen_before!r}"

        # Press 't' and wait for Trash confirmation prompt, then press 'y'
        os.write(master, b"t")
        prompt_deadline = time.monotonic() + 3.0
        while time.monotonic() < prompt_deadline:
            r, _, _ = select.select([master], [], [], 0.05)
            if r:
                try:
                    data = os.read(master, 4096)
                    if data:
                        chunks.append(data)
                        if b"Trash 'trash_me.bin'" in b"".join(chunks):
                            break
                except OSError:
                    break

        os.write(master, b"y")

        # Wait for file to arrive in trash_files while draining PTY output
        move_deadline = time.monotonic() + 3.0
        while time.monotonic() < move_deadline and not (trash_files / "trash_me.bin").exists():
            r, _, _ = select.select([master], [], [], 0.05)
            if r:
                try:
                    data = os.read(master, 4096)
                    if data:
                        chunks.append(data)
                except OSError:
                    break

        os.write(master, b"q")
        exit_deadline = time.monotonic() + 5.0
        next_q = time.monotonic() + 0.3
        while proc.poll() is None and time.monotonic() < exit_deadline:
            r, _, _ = select.select([master], [], [], 0.1)
            if r:
                try:
                    data = os.read(master, 4096)
                    if not data:
                        break
                    chunks.append(data)
                except OSError:
                    break
            elif time.monotonic() >= next_q:
                try:
                    os.write(master, b"q")
                except OSError:
                    pass
                next_q = time.monotonic() + 0.3

        rc_tui = proc.wait(timeout=3)
        assert rc_tui == 0, f"TUI trash exited with rc={rc_tui}"
        assert not target_file.exists(), (
            f"trash_me.bin still exists in work dir after t+y; screen={b''.join(chunks)!r}"
        )
        assert (trash_files / "trash_me.bin").exists(), "trash_me.bin not moved to Trash"
    finally:
        if slave >= 0:
            os.close(slave)
        os.close(master)
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait()


def suite_differential_vs_bdu_and_du(binary, tmp):
    root = Path(tmp) / "diff_parity"
    root.mkdir()
    make_rich_fixture(root)

    if SYS_DU:
        rc_c, out_c, _ = run_cmd(binary, ["-sk", str(root)])
        rc_d, out_d, _ = run_cmd(SYS_DU, ["-sk", str(root)])
        assert rc_c == 0 and rc_d == 0
        # Compare integer KiB block count (ignore whitespace differences in BSD/GNU du)
        assert int(out_c.decode().split()[0]) == int(out_d.decode().split()[0])

    if not BDU:
        return

    du_cases = [
        ["-sk", str(root)],
        ["-sb", str(root)],
        ["-sm", str(root)],
        ["-sh", str(root)],
        ["-s", "--si", str(root)],
        ["-sB1", str(root)],
        ["-sB4096", str(root)],
        ["-sB1K", str(root)],
        ["-sB1KB", str(root)],
        ["-sBK", str(root)],
        ["-sbc", str(root / "a"), str(root / "b")],
        ["-sbc", str(root / "b"), str(root / "a")],
        ["-sbl", str(root / "a"), str(root / "b")],
        ["-sbL", str(root)],
        ["-sb", "--exclude-caches", str(root)],
        ["-sb", "-E", "*.rs", str(root)],
        ["-sb", "-t", "10K", "-c", str(root / "a"), str(root / "b")],
        ["-sb", "-t", "-10K", "-c", str(root / "a"), str(root / "b")],
    ]
    for args in du_cases:
        rc1, out1, err1 = run_cmd(binary, args)
        rc2, out2, err2 = run_cmd(BDU, args)
        assert rc1 == rc2 and out1 == out2, (
            f"parity diff on {args}: cdu=({rc1}, {out1!r}, {err1!r}) vs bdu=({rc2}, {out2!r}, {err2!r})"
        )

    # JSON & paths-only exact parity
    rc1, j1_b, _ = run_cmd(binary, ["--json", str(root)])
    rc2, j2_b, _ = run_cmd(BDU, ["--json", str(root)])
    assert rc1 == 0 and rc2 == 0
    j1, j2 = json.loads(j1_b.decode()), json.loads(j2_b.decode())
    assert j1["disk_bytes"] == j2["disk_bytes"]
    assert j1["apparent_bytes"] == j2["apparent_bytes"]
    assert j1["total_entries"] == j2["total_entries"]

    rc1, p1, _ = run_cmd(binary, ["-0", str(root)])
    rc2, p2, _ = run_cmd(BDU, ["-0", str(root)])
    assert rc1 == 0 and rc2 == 0 and p1 == p2


def main():
    if len(sys.argv) < 2:
        print("usage: test_integration.py <cdu-binary>", file=sys.stderr)
        return 2
    binary = os.path.abspath(sys.argv[1])
    suites = [
        ("cli_and_errors", suite_cli_and_errors),
        ("du_modes_and_units", suite_du_modes_and_units),
        ("hardlinks_and_symlinks", suite_hardlinks_and_symlinks),
        ("exclusions", suite_exclusions),
        ("reports_and_json", suite_reports_and_json),
        ("ncdu_roundtrip_and_interop", suite_ncdu_roundtrip_and_interop),
        ("tui_pty", suite_tui_pty),
        ("round5_upstream", suite_round5_upstream),
        ("wishlist_features", suite_wishlist_features),
        ("differential_vs_bdu_and_du", suite_differential_vs_bdu_and_du),
    ]
    failures = []
    with tempfile.TemporaryDirectory(prefix="cdu_int_") as tmp:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(suites)) as ex:
            futs = {ex.submit(fn, binary, tmp): name for name, fn in suites}
            for fut in concurrent.futures.as_completed(futs):
                name = futs[fut]
                try:
                    fut.result()
                    print(f"[PASS] {name}")
                except Exception as exc:
                    print(f"[FAIL] {name}: {exc}", file=sys.stderr)
                    failures.append((name, exc))
    if failures:
        return 1
    print(f"cdu integration tests: {len(suites)}/{len(suites)} suites passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
