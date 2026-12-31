#!/usr/bin/env python3
"""Differential parity test suite for cwt against git worktree list --porcelain & git status --porcelain."""

import json
import os
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path


GIT_ENV = {
    **os.environ,
    "GIT_AUTHOR_NAME": "Test User",
    "GIT_AUTHOR_EMAIL": "test@example.com",
    "GIT_COMMITTER_NAME": "Test User",
    "GIT_COMMITTER_EMAIL": "test@example.com",
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_CONFIG_GLOBAL": os.devnull,
}


def run(cmd, cwd=None, env=None, check=False):
    p = subprocess.run(
        cmd,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=30,
    )
    out = p.stdout.decode("utf-8", errors="replace")
    err = p.stderr.decode("utf-8", errors="replace")
    if check and p.returncode != 0:
        raise RuntimeError(f"Command failed ({p.returncode}): {cmd}\nstdout={out}\nstderr={err}")
    return p.returncode, out, err


def git(repo, *args, check=True):
    return run(["git", "-C", str(repo), *args], env=GIT_ENV, check=check)


def parse_git_worktree_porcelain(repo):
    _, out, _ = git(repo, "worktree", "list", "--porcelain")
    wts = []
    cur = {}
    for line in out.splitlines():
        if not line.strip():
            if cur:
                wts.append(cur)
                cur = {}
            continue
        parts = line.split(" ", 1)
        k = parts[0]
        v = parts[1] if len(parts) > 1 else ""
        if k == "worktree":
            cur["path"] = os.path.realpath(v)
        elif k == "HEAD":
            cur["sha"] = v
        elif k == "branch":
            cur["branch"] = v.removeprefix("refs/heads/")
            cur["detached"] = False
        elif k == "detached":
            cur["detached"] = True
    if cur:
        wts.append(cur)
    for w in wts:
        w.setdefault("detached", False)
        if w["detached"]:
            w["branch"] = w["sha"][:8]
    return wts


def parse_git_status_porcelain(wt_path):
    _, out, _ = git(wt_path, "status", "--porcelain=v1", "-uall")
    staged = 0
    wt_mod = 0
    wt_del = 0
    untracked = 0
    unmerged = 0
    for line in out.splitlines():
        if len(line) < 3:
            continue
        x, y = line[0], line[1]
        if x == "?" and y == "?":
            untracked += 1
        elif x == "U" or y == "U" or (x == "A" and y == "A") or (x == "D" and y == "D"):
            unmerged += 1
        else:
            if x not in (" ", "?"):
                staged += 1
            if y == "D":
                wt_del += 1
            elif y not in (" ", "?"):
                wt_mod += 1
    return {
        "dirty": (staged + wt_mod + wt_del + untracked + unmerged) > 0,
        "staged": staged,
        "wt_mod": wt_mod,
        "wt_del": wt_del,
        "untracked": untracked,
        "unmerged": unmerged,
        "raw": out,
    }


class CwtParity:
    def __init__(self, cwt_bin):
        self.cwt = cwt_bin
        self.passed = 0
        self.failed = 0

    def check(self, cond, msg):
        if cond:
            self.passed += 1
        else:
            self.failed += 1
            print(f"[FAIL] {msg}", file=sys.stderr)

    def run_cwt_json(self, *args):
        rc, out, err = run([self.cwt, "--json", *args])
        self.check(rc == 0, f"cwt --json {args}: rc={rc} err={err!r}")
        if rc != 0:
            return []
        return json.loads(out)

    def assert_status_parity(self, label, wt_path, check_untracked=True, extra_args=()):
        g_st = parse_git_status_porcelain(wt_path)
        args = ["-u", *extra_args, str(wt_path)] if check_untracked else [*extra_args, str(wt_path)]
        # Pass two paths or use container dir? Single repo path discovers all worktrees; pick matching realpath!
        items = self.run_cwt_json(*args)
        rp = os.path.realpath(wt_path)
        matches = [x for x in items if os.path.realpath(x["path"]) == rp]
        self.check(len(matches) == 1, f"{label}: expected 1 match for {rp}, got {len(matches)}")
        if not matches:
            return None
        it = matches[0]
        exp_dirty = g_st["dirty"] or (it["state"] != "normal")
        self.check(it["dirty"] == exp_dirty,
                   f"{label}: dirty mismatch: cwt={it['dirty']} git={exp_dirty} (cwt={it} git_st={g_st})")
        if g_st["unmerged"] == 0:
            self.check(it["staged_count"] == g_st["staged"],
                       f"{label}: staged_count cwt={it['staged_count']} git={g_st['staged']} raw={g_st['raw']!r}")
            self.check(it["deleted_count"] == g_st["wt_del"],
                       f"{label}: deleted_count cwt={it['deleted_count']} git={g_st['wt_del']} raw={g_st['raw']!r}")
            self.check(it["modified_count"] == g_st["wt_mod"],
                       f"{label}: modified_count cwt={it['modified_count']} git={g_st['wt_mod']} raw={g_st['raw']!r}")
            if check_untracked:
                self.check(it["untracked_count"] == g_st["untracked"],
                           f"{label}: untracked_count cwt={it['untracked_count']} git={g_st['untracked']} raw={g_st['raw']!r}")
        return it

    def test_worktrees_packed_refs_and_index_versions(self, root):
        main_repo = Path(root) / "wt_main"
        main_repo.mkdir()
        git(main_repo, "init", "-b", "main")
        (main_repo / "src").mkdir()
        (main_repo / "src" / "a.txt").write_text("alpha\n")
        (main_repo / "src" / "b.txt").write_text("bravo\n")
        (main_repo / "src" / "c.txt").write_text("charlie\n")
        (main_repo / ".gitignore").write_text("*.tmp\ntarget/\n")
        git(main_repo, "add", "-A")
        git(main_repo, "commit", "--no-gpg-sign", "-m", "initial")

        # Linked worktrees: v2 clean, v4 dirty, detached HEAD, v3 intent-to-add
        wt_v2 = Path(root) / "wt_v2_staged"
        wt_v4 = Path(root) / "wt_v4_mixed"
        wt_det = Path(root) / "wt_detached"
        wt_v3 = Path(root) / "wt_v3_ita"

        git(main_repo, "worktree", "add", "-b", "feat/v2", str(wt_v2))
        git(main_repo, "worktree", "add", "-b", "feat/v4", str(wt_v4))
        git(main_repo, "worktree", "add", "--detach", str(wt_det), "HEAD")
        git(main_repo, "worktree", "add", "-b", "feat/v3", str(wt_v3))

        # Index version 4 on wt_v4
        git(wt_v4, "update-index", "--index-version", "4")

        # Create 400 tags/branches + git pack-refs --all so packed-refs exceeds 16 KiB (triggers O(log N) binary search!)
        for i in range(350):
            git(main_repo, "branch", f"bulk/branch-{i:04d}", "HEAD")
        # Create upstream remote refs for --ahead-behind parity
        head_sha = git(main_repo, "rev-parse", "HEAD")[1].strip()
        git(main_repo, "update-ref", "refs/remotes/origin/main", head_sha)
        # Advance feat/v2 by 1 commit so it diverges from origin/feat/v2
        (wt_v2 / "src" / "a.txt").write_text("alpha-v2\n")
        git(wt_v2, "add", "src/a.txt")
        git(wt_v2, "commit", "--no-gpg-sign", "-m", "v2 commit")
        git(main_repo, "update-ref", "refs/remotes/origin/feat/v2", head_sha)

        # Pack all refs AND run git gc to pack objects into pack-*.idx + pack-*.pack!
        git(main_repo, "pack-refs", "--all")
        git(main_repo, "gc", "--quiet")

        packed_refs_sz = (main_repo / ".git" / "packed-refs").stat().st_size
        self.check(packed_refs_sz > 16384, f"packed-refs size should exceed 16 KiB for bsearch test: {packed_refs_sz}")

        # 1. Parity with `git worktree list --porcelain` (from main repo AND from linked worktree!)
        git_wts = parse_git_worktree_porcelain(main_repo)
        git_by_path = {w["path"]: w for w in git_wts}

        for query_target in (main_repo, wt_v4, wt_v4 / "src"):
            items = self.run_cwt_json("-w", str(query_target))
            cwt_by_path = {os.path.realpath(x["path"]): x for x in items}
            self.check(set(cwt_by_path.keys()) == set(git_by_path.keys()),
                       f"worktree set mismatch from {query_target}: cwt={set(cwt_by_path)} git={set(git_by_path)}")
            for p, gw in git_by_path.items():
                cw = cwt_by_path[p]
                self.check(cw["sha"] == gw["sha"], f"sha mismatch for {p}: {cw['sha']} vs {gw['sha']}")
                self.check(cw["branch"] == gw["branch"], f"branch mismatch for {p}: {cw['branch']} vs {gw['branch']}")
                self.check(cw["detached"] == gw["detached"], f"detached mismatch for {p}")
                self.check(cw["is_linked"] == (p != os.path.realpath(main_repo)), f"is_linked mismatch for {p}")

        # 2. Clean parity across all 5 worktrees (including packed objects + v4 index!)
        for wt in (main_repo, wt_v2, wt_v4, wt_det, wt_v3):
            self.assert_status_parity(f"clean_{wt.name}", wt)

        # 3. Touch a clean file (mtime changes, content identical -> MUST remain clean!)
        p_touch = main_repo / "src" / "a.txt"
        old_st = p_touch.stat()
        os.utime(p_touch, (old_st.st_atime + 100, old_st.st_mtime + 100))
        self.assert_status_parity("touched_clean_file", main_repo)

        # 4. Same-size modification in racy-git window -> MUST be detected as modified!
        (main_repo / "src" / "b.txt").write_text("BRAVO\n")  # exact same 6 bytes!
        self.assert_status_parity("same_size_mod", main_repo)
        git(main_repo, "checkout", "--", "src/b.txt")
        self.assert_status_parity("after_restore_b", main_repo)

        # 5. Staged changes on v2 packed repo: staged-mod + staged-add + staged-del!
        (wt_v2 / "src" / "a.txt").write_text("staged-change\n")
        (wt_v2 / "src" / "staged_new.txt").write_text("brand new\n")
        git(wt_v2, "add", "src/a.txt", "src/staged_new.txt")
        git(wt_v2, "rm", "-q", "src/c.txt")
        self.assert_status_parity("v2_staged_mod_add_del", wt_v2)

        # 6. Staged then reverted back to HEAD content -> cache-tree invalidated, MUST detect clean!
        git(wt_v2, "reset", "-q", "--hard", "HEAD")
        orig = (wt_v2 / "src" / "a.txt").read_text()
        (wt_v2 / "src" / "a.txt").write_text("temporary\n")
        git(wt_v2, "add", "src/a.txt")
        (wt_v2 / "src" / "a.txt").write_text(orig)
        git(wt_v2, "add", "src/a.txt")
        self.assert_status_parity("v2_staged_reverted_clean", wt_v2)

        # Re-apply a staged change on wt_v2 for --dirty-only check later
        (wt_v2 / "src" / "staged_only.txt").write_text("only staged\n")
        git(wt_v2, "add", "src/staged_only.txt")
        self.assert_status_parity("v2_staged_only", wt_v2)

        # 7. Index v4 mixed: staged mod + unstaged mod + unstaged del + untracked + ignored!
        (wt_v4 / "src" / "a.txt").write_text("v4-staged\n")
        git(wt_v4, "add", "src/a.txt")
        (wt_v4 / "src" / "b.txt").write_text("v4-unstaged-mod\n")
        (wt_v4 / "src" / "c.txt").unlink()
        (wt_v4 / "untracked_ok.txt").write_text("hello\n")
        (wt_v4 / "ignored_file.tmp").write_text("ignored\n")
        self.assert_status_parity("v4_mixed_dirty", wt_v4)

        # 8. Index v3 intent-to-add (`git add -N`)
        (wt_v3 / "ita.txt").write_text("intent\n")
        git(wt_v3, "add", "-N", "ita.txt")
        self.assert_status_parity("v3_intent_to_add", wt_v3)

        # 9. --ahead-behind parity
        ab_items = {os.path.realpath(x["path"]): x for x in self.run_cwt_json("-w", "-a", str(main_repo))}
        self.check(ab_items[os.path.realpath(main_repo)]["upstream"] == "synced", "ahead-behind main synced")
        self.check(ab_items[os.path.realpath(wt_v2)]["upstream"] == "diverged", "ahead-behind feat/v2 diverged")
        self.check(ab_items[os.path.realpath(wt_v4)]["upstream"] == "none", "ahead-behind feat/v4 none")
        self.check(ab_items[os.path.realpath(wt_det)]["upstream"] == "none", "ahead-behind detached none")

        # 10. --dirty-only parity against git status --porcelain
        dirty_items = self.run_cwt_json("-w", "-u", "--dirty-only", str(main_repo))
        dirty_paths = {os.path.realpath(x["path"]) for x in dirty_items}
        expected_dirty = {
            os.path.realpath(wt)
            for wt in (main_repo, wt_v2, wt_v4, wt_det, wt_v3)
            if parse_git_status_porcelain(wt)["dirty"]
        }
        self.check(dirty_paths == expected_dirty,
                   f"--dirty-only mismatch: cwt={dirty_paths} git={expected_dirty}")

        # 11. --size & --full-size & --sort size
        (wt_v2 / "target").mkdir()
        (wt_v2 / "target" / "artifact.bin").write_bytes(b"X" * 200_000)
        (main_repo / "target").mkdir()
        (main_repo / "target" / "small.bin").write_bytes(b"Y" * 16_384)

        sz_items = self.run_cwt_json("-w", "--size", "--sort", "size", str(main_repo))
        self.check(sz_items[0]["name"] == "wt_v2_staged" and sz_items[0]["target_bytes"] >= 200_000,
                   f"--size sort: top={sz_items[0]}")
        self.check(sz_items[1]["name"] == "wt_main" and sz_items[1]["target_bytes"] >= 16_384,
                   f"--size sort: second={sz_items[1]}")

        fsz_items = self.run_cwt_json("-w", "--full-size", "--sort", "size", str(main_repo))
        by_name = {x["name"]: x for x in fsz_items}
        self.check(by_name["wt_v2_staged"]["size_bytes"] >= by_name["wt_v2_staged"]["target_bytes"] > 0,
                   f"--full-size wt_v2_staged: {by_name['wt_v2_staged']}")

    def test_merge_rebase_and_unborn_states(self, root):
        # 1. Real merge conflict -> state == "merge" & dirty == True
        mrepo = Path(root) / "merge_repo"
        mrepo.mkdir()
        git(mrepo, "init", "-b", "main")
        (mrepo / "f.txt").write_text("base\n")
        git(mrepo, "add", "f.txt")
        git(mrepo, "commit", "--no-gpg-sign", "-m", "base")
        git(mrepo, "checkout", "-b", "side")
        (mrepo / "f.txt").write_text("side-change\n")
        git(mrepo, "commit", "--no-gpg-sign", "-am", "side")
        git(mrepo, "checkout", "main")
        (mrepo / "f.txt").write_text("main-change\n")
        git(mrepo, "commit", "--no-gpg-sign", "-am", "main")
        rc_m, _, _ = git(mrepo, "merge", "side", check=False)
        self.check(rc_m != 0, "expected merge conflict")

        it_m = self.assert_status_parity("merge_in_progress", mrepo)
        self.check(it_m is not None and it_m["state"] == "merge" and it_m["dirty"] is True,
                   f"merge state: {it_m}")

        # 2. Real rebase conflict -> state == "rebase" & dirty == True
        rrepo = Path(root) / "rebase_repo"
        rrepo.mkdir()
        git(rrepo, "init", "-b", "main")
        (rrepo / "f.txt").write_text("base\n")
        git(rrepo, "add", "f.txt")
        git(rrepo, "commit", "--no-gpg-sign", "-m", "base")
        git(rrepo, "checkout", "-b", "topic")
        (rrepo / "f.txt").write_text("topic-line\n")
        git(rrepo, "commit", "--no-gpg-sign", "-am", "topic")
        git(rrepo, "checkout", "main")
        (rrepo / "f.txt").write_text("main-line\n")
        git(rrepo, "commit", "--no-gpg-sign", "-am", "main")
        git(rrepo, "checkout", "topic")
        rc_r, _, _ = git(rrepo, "rebase", "main", check=False)
        self.check(rc_r != 0, "expected rebase conflict")

        it_r = self.assert_status_parity("rebase_in_progress", rrepo)
        self.check(it_r is not None and it_r["state"] == "rebase" and it_r["dirty"] is True,
                   f"rebase state: {it_r}")

        # 3. Unborn branch with staged file -> dirty == True, staged_count == 1
        urepo = Path(root) / "unborn_repo"
        urepo.mkdir()
        git(urepo, "init", "-b", "main")
        (urepo / "hello.txt").write_text("unborn\n")
        git(urepo, "add", "hello.txt")
        self.assert_status_parity("unborn_staged", urepo)

        # 4. Executable mode bit change (`chmod +x`) -> dirty == True
        xrepo = Path(root) / "chmod_repo"
        xrepo.mkdir()
        git(xrepo, "init", "-b", "main")
        p = xrepo / "run.sh"
        p.write_text("#!/bin/sh\necho hi\n")
        git(xrepo, "add", "run.sh")
        git(xrepo, "commit", "--no-gpg-sign", "-m", "init")
        self.assert_status_parity("chmod_clean", xrepo)
        os.chmod(p, p.stat().st_mode | stat.S_IXUSR)
        self.assert_status_parity("chmod_dirty", xrepo)

    def test_round5_nested_git_bare_and_sparse_index(self, root):
        # 1. Nested .git repo inside a worktree (#5248): must NOT recurse into nested repo files!
        nrepo = Path(root) / "nested_parent"
        nrepo.mkdir()
        git(nrepo, "init", "-b", "main")
        (nrepo / "root.txt").write_text("parent\n")
        git(nrepo, "add", "root.txt")
        git(nrepo, "commit", "--no-gpg-sign", "-m", "init")

        nested = nrepo / "embedded_sub"
        nested.mkdir()
        git(nested, "init", "-b", "main")
        for k in range(5):
            (nested / f"inner_{k}.txt").write_text(f"inner {k}\n")

        items = self.run_cwt_json("-u", str(nrepo))
        rp = os.path.realpath(nrepo)
        it = [x for x in items if os.path.realpath(x["path"]) == rp][0]
        self.check(it["untracked_count"] == 0,
                   f"nested .git must not be recursed for untracked files: {it}")

        # 2. Bare repository discovery (`cwt -w <bare.git>` and container scan)
        bare_parent = Path(root) / "bare_container"
        bare_parent.mkdir()
        bare = bare_parent / "demo.git"
        git(bare_parent, "init", "--bare", "-b", "main", str(bare))
        wt_seed = Path(root) / "bare_seed"
        git(bare_parent, "clone", str(bare), str(wt_seed))
        (wt_seed / "hello.txt").write_text("from bare\n")
        git(wt_seed, "add", "hello.txt")
        git(wt_seed, "commit", "--no-gpg-sign", "-m", "initial")
        git(wt_seed, "push", "origin", "main")

        bare_wt1 = Path(root) / "bare_wt1"
        bare_wt2 = Path(root) / "bare_wt2"
        git(bare, "worktree", "add", str(bare_wt1), "main")
        git(bare, "worktree", "add", "-b", "feat/bare", str(bare_wt2))

        bare_items = self.run_cwt_json("-w", str(bare))
        bare_paths = {os.path.realpath(x["path"]) for x in bare_items}
        expected_bare = {os.path.realpath(bare_wt1), os.path.realpath(bare_wt2)}
        self.check(bare_paths == expected_bare,
                   f"cwt -w <bare.git> mismatch: got={bare_paths} expected={expected_bare}")

        cont_items = self.run_cwt_json(str(bare_parent))
        cont_paths = {os.path.realpath(x["path"]) for x in cont_items}
        self.check(cont_paths == expected_bare,
                   f"cwt <bare_container> mismatch: got={cont_paths} expected={expected_bare}")

        # 3. Real Git sparse-index (`040000` tree entries) parity
        srepo = Path(root) / "sparse_repo"
        srepo.mkdir()
        git(srepo, "init", "-b", "main")
        (srepo / "top.txt").write_text("top\n")
        (srepo / "keep").mkdir()
        (srepo / "keep" / "k.txt").write_text("keep\n")
        (srepo / "skip_dir").mkdir()
        (srepo / "skip_dir" / "s1.txt").write_text("skip1\n")
        (srepo / "skip_dir" / "s2.txt").write_text("skip2\n")
        git(srepo, "add", "-A")
        git(srepo, "commit", "--no-gpg-sign", "-m", "sparse init")
        rc_sp, _, _ = git(srepo, "sparse-checkout", "init", "--cone", "--sparse-index", check=False)
        if rc_sp == 0:
            git(srepo, "sparse-checkout", "set", "keep")
            self.assert_status_parity("sparse_index_clean", srepo)
            (srepo / "keep" / "k.txt").write_text("modified keep\n")
            self.assert_status_parity("sparse_index_modified", srepo)

    def test_wishlist_features(self, root):
        # 1. Exact ahead/behind parity against `git rev-list --left-right --count`
        ab_repo = Path(root) / "ab_exact_repo"
        ab_repo.mkdir()
        git(ab_repo, "init", "-b", "main")
        (ab_repo / "base.txt").write_text("base\n")
        git(ab_repo, "add", "base.txt")
        git(ab_repo, "commit", "--no-gpg-sign", "-m", "base")

        # Create upstream branch with 2 commits
        git(ab_repo, "checkout", "-b", "remote_branch")
        for i in range(1, 3):
            (ab_repo / f"r{i}.txt").write_text(f"r{i}\n")
            git(ab_repo, "add", f"r{i}.txt")
            git(ab_repo, "commit", "--no-gpg-sign", "-m", f"r{i}")
        remote_sha = git(ab_repo, "rev-parse", "HEAD")[1].strip()

        # Back to main: add 3 commits + merge a side branch (tests multi-parent DAG!)
        git(ab_repo, "checkout", "main")
        git(ab_repo, "checkout", "-b", "side")
        (ab_repo / "s1.txt").write_text("s1\n")
        git(ab_repo, "add", "s1.txt")
        git(ab_repo, "commit", "--no-gpg-sign", "-m", "s1")
        git(ab_repo, "checkout", "main")
        (ab_repo / "m1.txt").write_text("m1\n")
        git(ab_repo, "add", "m1.txt")
        git(ab_repo, "commit", "--no-gpg-sign", "-m", "m1")
        git(ab_repo, "merge", "--no-ff", "--no-gpg-sign", "-m", "merge side", "side")
        git(ab_repo, "update-ref", "refs/remotes/origin/main", remote_sha)

        _, rl_out, _ = git(ab_repo, "rev-list", "--left-right", "--count", "HEAD...refs/remotes/origin/main")
        exp_ahead, exp_behind = [int(x) for x in rl_out.strip().split()]

        ab_items = self.run_cwt_json("-a", str(ab_repo))
        self.check(len(ab_items) == 1, f"ab_repo count: {len(ab_items)}")
        it = ab_items[0]
        self.check(it["upstream"] == "diverged", f"ab upstream: {it}")
        self.check(it["ahead"] == exp_ahead and it["behind"] == exp_behind,
                   f"ab exact mismatch: cwt=({it.get('ahead')},{it.get('behind')}) git=({exp_ahead},{exp_behind})")

        rc_t, tbl_out, err_t = run([self.cwt, "-a", str(ab_repo)])
        self.check(rc_t == 0 and f"↑{exp_ahead} ↓{exp_behind}" in tbl_out,
                   f"ab table output: rc={rc_t} out={tbl_out!r} err={err_t!r}")

        # 2. Submodule HEAD-drift parity against `git status --porcelain`
        sub_orig = Path(root) / "parity_sub_origin"
        sub_orig.mkdir()
        git(sub_orig, "init", "-b", "main")
        (sub_orig / "mod.txt").write_text("v1\n")
        git(sub_orig, "add", "mod.txt")
        git(sub_orig, "commit", "--no-gpg-sign", "-m", "v1")

        super_repo = Path(root) / "parity_super"
        super_repo.mkdir()
        git(super_repo, "init", "-b", "main")
        git(super_repo, "-c", "protocol.file.allow=always", "submodule", "add", str(sub_orig), "deps/mod")
        git(super_repo, "commit", "--no-gpg-sign", "-m", "add submodule")
        self.assert_status_parity("submodule_clean", super_repo)

        # Advance submodule commit -> drift!
        sub_dir = super_repo / "deps" / "mod"
        (sub_dir / "mod.txt").write_text("v2\n")
        git(sub_dir, "add", "mod.txt")
        git(sub_dir, "commit", "--no-gpg-sign", "-m", "v2")
        self.assert_status_parity("submodule_drifted", super_repo)

        # 3. Locked & prunable worktrees parity
        lp_repo = Path(root) / "parity_lp_main"
        lp_repo.mkdir()
        git(lp_repo, "init", "-b", "main")
        (lp_repo / "x.txt").write_text("x\n")
        git(lp_repo, "add", "x.txt")
        git(lp_repo, "commit", "--no-gpg-sign", "-m", "init")
        wt_l = Path(root) / "parity_lp_locked"
        wt_p = Path(root) / "parity_lp_prunable"
        git(lp_repo, "worktree", "add", "-b", "locked_b", str(wt_l))
        git(lp_repo, "worktree", "lock", "--reason", "removable media", str(wt_l))
        git(lp_repo, "worktree", "add", "-b", "prunable_b", str(wt_p))
        import shutil
        shutil.rmtree(wt_p)

        lp_items = {x["name"]: x for x in self.run_cwt_json("-w", str(lp_repo))}
        self.check(set(lp_items.keys()) == {"parity_lp_main", "parity_lp_locked", "parity_lp_prunable"},
                   f"locked/prunable discovery: {set(lp_items.keys())}")
        self.check(lp_items["parity_lp_locked"]["locked"] is True and
                   lp_items["parity_lp_locked"]["lock_reason"] == "removable media",
                   f"locked metadata: {lp_items['parity_lp_locked']}")
        self.check(lp_items["parity_lp_prunable"]["prunable"] is True and
                   lp_items["parity_lp_prunable"]["branch"] == "prunable_b",
                   f"prunable metadata: {lp_items['parity_lp_prunable']}")

        # 4. .jj (Jujutsu) standalone, linked pointer, and colocated repos
        jj_box = Path(root) / "parity_jj_box"
        jj_box.mkdir()
        jj_a = jj_box / "ws_main"
        (jj_a / ".jj" / "repo").mkdir(parents=True)
        (jj_a / ".jj" / "working_copy").mkdir(parents=True)
        jj_b = jj_box / "ws_linked"
        (jj_b / ".jj" / "working_copy").mkdir(parents=True)
        (jj_b / ".jj" / "repo").write_text(str(jj_a / ".jj" / "repo"))
        jj_c = jj_box / "ws_colocated"
        jj_c.mkdir()
        git(jj_c, "init", "-b", "main")
        (jj_c / "f.txt").write_text("f\n")
        git(jj_c, "add", "f.txt")
        git(jj_c, "commit", "--no-gpg-sign", "-m", "init")
        (jj_c / ".jj" / "repo").mkdir(parents=True)

        jj_items = {x["name"]: x for x in self.run_cwt_json(str(jj_box))}
        self.check(set(jj_items.keys()) == {"ws_main", "ws_linked", "ws_colocated"},
                   f"jj discovery: {set(jj_items.keys())}")
        self.check(jj_items["ws_main"]["vcs"] == "jj" and not jj_items["ws_main"]["is_linked"],
                   f"jj main: {jj_items['ws_main']}")
        self.check(jj_items["ws_linked"]["vcs"] == "jj" and jj_items["ws_linked"]["is_linked"],
                   f"jj linked: {jj_items['ws_linked']}")
        self.check(jj_items["ws_colocated"]["vcs"] == "git" and jj_items["ws_colocated"]["has_jj"] is True,
                   f"jj colocated: {jj_items['ws_colocated']}")

    def test_v050_pulse_and_commit_info(self, root: str):
        base = Path(root) / "pulse_box"
        base.mkdir()
        main_wt = base / "repo"
        wt1 = base / "repo-wt1"
        main_wt.mkdir()
        git(main_wt, "init", "-b", "main")
        (main_wt / ".gitignore").write_text("target/\n", encoding="utf-8")
        (main_wt / "src.txt").write_text("hello\n", encoding="utf-8")
        git(main_wt, "add", ".gitignore", "src.txt")
        git(main_wt, "commit", "-m", "feat: initial pulse commit\n\nbody text")
        git(main_wt, "worktree", "add", "-b", "feat/pulse", str(wt1))
        (wt1 / "untracked.tmp").write_text("x\n", encoding="utf-8")
        # Backdate dirty untracked file by 2h and pack refs after a new commit on main
        old_dirty_ts = int(time.time()) - 7200
        os.utime(wt1 / "untracked.tmp", (old_dirty_ts, old_dirty_ts))
        (wt1 / "target").mkdir()
        (wt1 / "target" / "blob.bin").write_bytes(b"0" * 8192)
        git(main_wt, "pack-refs", "--all")

        # cwt --pulse --json & cwt status --pulse --json
        for extra in ([], ["status"]):
            items = self.run_cwt_json(*extra, "--pulse", str(main_wt))
            by_name = {x["name"]: x for x in items}
            self.check(set(by_name.keys()) == {"repo", "repo-wt1"},
                       f"pulse discovery ({extra}): {set(by_name.keys())}")
            m = by_name["repo"]
            self.check(m["dirty"] is False and m["dirty_count"] == 0 and
                       m["edit_mtime"] is None and m["edit_age_s"] is None,
                       f"pulse clean edit_mtime/edit_age_s must be null: {m}")
            w = by_name["repo-wt1"]
            self.check(w["dirty"] is True and w["dirty_count"] == 1 and w["untracked_count"] == 1,
                       f"pulse dirty_count: {w}")
            self.check(w["commit_mtime"] > 1700000000 and w["commit_age_s"] >= 0,
                       f"pulse commit age: {w}")
            self.check(w["edit_mtime"] == old_dirty_ts and w["edit_age_s"] >= 7100,
                       f"pulse dirty edit_mtime must reflect actual dirty file, not shared .git: {w}")
            self.check(w["commit_subject"] == "feat: initial pulse commit",
                       f"pulse commit_subject: {w.get('commit_subject')!r}")
            self.check(w["target_bytes"] >= 8192, f"pulse target_bytes: {w}")

        # Table mode with --pulse shows EDIT, COMMIT, SUBJECT columns
        p = subprocess.run([self.cwt, "status", "--pulse", str(main_wt)], capture_output=True, text=True)
        self.check(p.returncode == 0 and "COMMIT" in p.stdout and "SUBJECT" in p.stdout and
                   "feat: initial pulse commit" in p.stdout,
                   f"pulse table: rc={p.returncode} out={p.stdout!r} err={p.stderr!r}")

    def run_all(self):
        with tempfile.TemporaryDirectory(prefix="cwt_parity_") as root:
            self.test_worktrees_packed_refs_and_index_versions(root)
            self.test_merge_rebase_and_unborn_states(root)
            self.test_round5_nested_git_bare_and_sparse_index(root)
            self.test_wishlist_features(root)
            self.test_v050_pulse_and_commit_info(root)
        print(f"cwt_parity_tests: {self.passed} passed, {self.failed} failed")
        return 0 if self.failed == 0 else 1


def main():
    if len(sys.argv) < 2:
        print(f"Usage: {sys.argv[0]} <path-to-cwt>", file=sys.stderr)
        return 2
    return CwtParity(sys.argv[1]).run_all()


if __name__ == "__main__":
    sys.exit(main())
