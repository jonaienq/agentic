#!/usr/bin/env python3
"""Upstream util-linux flock(1) conformance & metadata status test suite for cflock."""

import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def run(cmd, stdin_data=None, timeout=15):
    raw = stdin_data.encode("utf-8") if isinstance(stdin_data, str) else stdin_data
    p = subprocess.run(
        cmd,
        input=raw,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout,
    )
    return (
        p.returncode,
        p.stdout.decode("utf-8", errors="replace"),
        p.stderr.decode("utf-8", errors="replace"),
    )


def wait_for_ready(proc, timeout=3.0):
    """Read 1 ready byte 'R' from proc.stdout to deterministically synchronize lock acquisition."""
    import select
    fd = proc.stdout.fileno()
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        rem = max(0.01, deadline - time.monotonic())
        r, _, _ = select.select([fd], [], [], rem)
        if r:
            ch = os.read(fd, 1)
            return ch == b"R"
    return False


class CflockConformance:
    def __init__(self, bin_path):
        self.cflock = bin_path
        self.passed = 0
        self.failed = 0

    def check(self, cond, msg):
        if cond:
            self.passed += 1
        else:
            self.failed += 1
            print(f"[FAIL] {msg}", file=sys.stderr)

    def test_exclusive_nonblock_and_conflict_codes(self, tmp):
        lf = str(Path(tmp) / "excl.lock")
        holder = subprocess.Popen(
            [self.cflock, "-x", "-o", "--label", "writer-1", lf, "-c", "printf R; exec sleep 10"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            self.check(wait_for_ready(holder), "exclusive holder acquired lock")

            # Default conflict exit code is 1
            rc, _, _ = run([self.cflock, "-n", lf, "true"])
            self.check(rc == 1, f"default -n conflict exit code expected 1, got {rc}")

            # --nb and --nonblock aliases with custom -E / --conflict-exit-code
            for args, exp in (
                (["--nb", "-E", "42", lf, "true"], 42),
                (["--nonblock", "--conflict-exit-code=99", lf, "true"], 99),
                (["-n", "-E", "0", lf, "false"], 0),
                (["-n", "-E", "255", lf, "true"], 255),
                (["-s", "-n", "-E", "17", lf, "true"], 17),  # shared blocked by exclusive
                (["-w", "0", "-E", "23", lf, "true"], 23),    # -w 0 acts like -n
            ):
                rc, _, _ = run([self.cflock, *args])
                self.check(rc == exp, f"{args}: expected {exp}, got {rc}")
        finally:
            holder.kill()
            holder.wait()

        # Immediately acquirable after holder SIGKILL
        rc, out, _ = run([self.cflock, "-n", lf, "echo", "ok"])
        self.check(rc == 0 and out == "ok\n", f"acquire after kill: rc={rc} out={out!r}")

    def test_shared_concurrent_readers_block_writers(self, tmp):
        lf = str(Path(tmp) / "shared.lock")
        r1 = subprocess.Popen(
            [self.cflock, "-s", lf, "-c", "printf R; exec cat >/dev/null"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        r2 = subprocess.Popen(
            [self.cflock, "--shared", lf, "-c", "printf R; exec cat >/dev/null"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            self.check(wait_for_ready(r1), "shared reader 1 acquired")
            self.check(wait_for_ready(r2), "shared reader 2 acquired concurrently")

            # Third shared nonblock reader succeeds immediately
            rc_s3, out_s3, _ = run([self.cflock, "-s", "-n", lf, "echo", "r3"])
            self.check(rc_s3 == 0 and out_s3 == "r3\n", f"third shared reader: rc={rc_s3} out={out_s3!r}")

            # Exclusive writer is blocked while readers hold shared lock
            rc_w, _, _ = run([self.cflock, "-x", "-n", "-E", "51", lf, "true"])
            self.check(rc_w == 51, f"writer blocked by shared readers: rc={rc_w}")

            # Release r1 only -> r2 still holds shared lock, so writer MUST remain blocked
            r1.stdin.close()
            r1.wait(timeout=5)
            rc_w2, _, _ = run([self.cflock, "-x", "-n", "-E", "52", lf, "true"])
            self.check(rc_w2 == 52, f"writer still blocked by r2: rc={rc_w2}")

            # Release r2 -> writer MUST now succeed!
            r2.stdin.close()
            r2.wait(timeout=5)
            rc_w3, out_w3, _ = run([self.cflock, "-x", "-n", lf, "echo", "writer-ok"])
            self.check(rc_w3 == 0 and out_w3 == "writer-ok\n", f"writer after readers release: rc={rc_w3} out={out_w3!r}")
        finally:
            for p in (r1, r2):
                if p.poll() is None:
                    p.kill()
                    p.wait()

    def test_fractional_timeout_expiry_and_midwait_acquisition(self, tmp):
        lf = str(Path(tmp) / "timeout.lock")
        holder = subprocess.Popen(
            [self.cflock, "-o", lf, "-c", "printf R; exec cat >/dev/null"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            self.check(wait_for_ready(holder), "timeout test holder acquired")

            # 1. Timeout expiry (-w 0.15)
            t0 = time.monotonic()
            rc, _, _ = run([self.cflock, "-w", "0.15", "-E", "66", lf, "true"])
            dt = time.monotonic() - t0
            self.check(rc == 66, f"timeout expiry rc expected 66, got {rc}")
            self.check(0.10 <= dt < 2.0, f"timeout expiry elapsed={dt:.3f}s out of bounds")

            # 2. Mid-wait acquisition: start waiter with --timeout 3.0, release holder after 0.15s
            waiter = subprocess.Popen(
                [self.cflock, "--timeout", "3.0", "-E", "88", lf, "echo", "acquired-midwait"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            t1 = time.monotonic()
            time.sleep(0.15)
            holder.stdin.close()
            holder.wait(timeout=5)
            out_w, err_w = waiter.communicate(timeout=5)
            dt_w = time.monotonic() - t1
            self.check(waiter.returncode == 0 and out_w.decode() == "acquired-midwait\n",
                       f"mid-wait acquire: rc={waiter.returncode} out={out_w!r} err={err_w!r}")
            self.check(dt_w < 2.5, f"mid-wait acquire took too long: {dt_w:.3f}s")
        finally:
            if holder.poll() is None:
                holder.kill()
                holder.wait()

    def test_close_before_exec_and_sigkill_release(self, tmp):
        # 1. -o prevents background grandchild from inheriting lock FD
        lf1 = str(Path(tmp) / "close_grandchild.lock")
        rc, _, err = run([self.cflock, "-o", lf1, "-c", "sleep 0.6 &"])
        self.check(rc == 0, f"-o grandchild spawn rc={rc} err={err!r}")
        # Immediately unlocked even though background grandchild `sleep 0.6` is still alive
        rc_st, out_st, _ = run([self.cflock, "--status", "--json", lf1])
        self.check(rc_st == 0 and json.loads(out_st) == {"locked": False},
                   f"-o lock held by grandchild! rc={rc_st} out={out_st!r}")

        # 2. -o + SIGKILL of cflock parent -> immediate kernel lock release!
        lf2 = str(Path(tmp) / "close_sigkill.lock")
        p = subprocess.Popen(
            [self.cflock, "-o", "--label", "killed-parent", lf2, "-c", "printf R; exec sleep 1.5"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        self.check(wait_for_ready(p), "-o parent acquired lock")
        os.kill(p.pid, signal.SIGKILL)
        p.wait(timeout=5)
        # Kernel immediately closed parent's lock FD; child closed it before exec -> UNLOCKED!
        rc_s2, out_s2, _ = run([self.cflock, "--status", "--json", lf2])
        self.check(rc_s2 == 0 and json.loads(out_s2) == {"locked": False},
                   f"-o SIGKILL stale lock: rc={rc_s2} out={out_s2!r}")

    def test_shell_command_and_no_fork(self, tmp):
        lf = str(Path(tmp) / "cmd.lock")

        # -c after target with shell features & exit code propagation
        rc, out, _ = run([self.cflock, lf, "-c", "echo a | tr a A && exit 9"])
        self.check(rc == 9 and out == "A\n", f"-c after target: rc={rc} out={out!r}")

        # -c before target (util-linux compatibility)
        rc, out, _ = run([self.cflock, "-c", "echo before-target", lf])
        self.check(rc == 0 and out == "before-target\n", f"-c before target: rc={rc} out={out!r}")

        # -F / --no-fork: exec replaces cflock directly so child PID == cflock PID
        p = subprocess.Popen(
            [self.cflock, "-F", "--label", "nofork-job", lf, "-c", "printf '%s\\n' $$; exec sleep 10"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            pid_line = p.stdout.readline().decode().strip()
            self.check(pid_line == str(p.pid), f"-F expected child PID == {p.pid}, got {pid_line!r}")

            # Verify lock is actively held with live metadata
            rc_st, out_st, _ = run([self.cflock, "--status", "--json", lf])
            self.check(rc_st == 1, f"-F status rc={rc_st}")
            info = json.loads(out_st)
            self.check(info["locked"] is True and info["holder"]["pid"] == p.pid and
                       info["holder"]["label"] == "nofork-job", f"-F holder info: {info}")
        finally:
            os.kill(p.pid, signal.SIGKILL)
            p.wait(timeout=5)

        # Stale metadata left on disk after SIGKILL of -F process -> --status detects unlocked!
        self.check(Path(lf).stat().st_size > 0, "stale metadata bytes present on disk after SIGKILL")
        rc_after, out_after, _ = run([self.cflock, "--status", "--json", lf])
        self.check(rc_after == 0 and json.loads(out_after) == {"locked": False},
                   f"stale-lock detection after SIGKILL: rc={rc_after} out={out_after!r}")

    def test_status_metadata_nometa_and_fd_unlock(self, tmp):
        # 1. Non-existent file -> unlocked without creating file
        missing = Path(tmp) / "never_created.lock"
        rc, out, _ = run([self.cflock, "--status", str(missing)])
        self.check(rc == 0 and out == "unlocked\n" and not missing.exists(),
                   f"nonexistent status: rc={rc} out={out!r} exists={missing.exists()}")

        # 2. Live holder metadata fields (pid, label, cmd) in both text and JSON
        lf = str(Path(tmp) / "meta.lock")
        holder = subprocess.Popen(
            [self.cflock, "-o", "--label", "build-slot-3", lf, "/bin/sh", "-c", "printf R; exec sleep 5"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            self.check(wait_for_ready(holder), "meta holder acquired")
            rc_t, out_t, _ = run([self.cflock, "--status", lf])
            self.check(rc_t == 1 and f"locked pid={holder.pid}" in out_t and "label=build-slot-3" in out_t,
                       f"status text: rc={rc_t} out={out_t!r}")

            rc_j, out_j, _ = run([self.cflock, "--status", "--json", lf])
            info = json.loads(out_j)
            self.check(rc_j == 1 and info["locked"] is True and info["holder"]["pid"] == holder.pid and
                       info["holder"]["label"] == "build-slot-3" and "/bin/sh" in info["holder"]["cmd"],
                       f"status json: rc={rc_j} info={info}")
        finally:
            holder.kill()
            holder.wait()

        # 3. --no-meta preserves file data byte-for-byte
        data_f = Path(tmp) / "preserve.dat"
        data_f.write_text("do-not-truncate-me\n")
        rc, out, _ = run([self.cflock, "--no-meta", str(data_f), "echo", "locked"])
        self.check(rc == 0 and out == "locked\n" and data_f.read_text() == "do-not-truncate-me\n",
                   f"--no-meta preserved file: rc={rc} data={data_f.read_text()!r}")

        # 4. Shell FD mode + -u unlock
        fd_lf = str(Path(tmp) / "fd_mode.lock")
        script = (
            f'set -e\n'
            f'exec 8>"{fd_lf}"\n'
            f'"{self.cflock}" -x 8\n'
            f'if "{self.cflock}" -n -E 44 "{fd_lf}" true; then exit 90; fi\n'
            f'"{self.cflock}" -u 8\n'
            f'"{self.cflock}" -n "{fd_lf}" true\n'
        )
        rc, _, err = run(["/bin/sh", "-c", script])
        self.check(rc == 0, f"FD lock/unlock script: rc={rc} err={err!r}")

    def test_invalid_flags_and_error_exit_codes(self, tmp):
        lf = str(Path(tmp) / "err.lock")
        bad_invocations = [
            [],                                       # missing target
            [lf],                                     # missing command
            ["--unknown-flag", lf, "true"],           # unknown long opt
            ["-Z", lf, "true"],                       # unknown short opt
            ["-E", "256", lf, "true"],                # out-of-range conflict code
            ["-E", "-1", lf, "true"],                 # negative conflict code
            ["-E", "abc", lf, "true"],                # non-numeric conflict code
            ["-w", "-0.5", lf, "true"],               # negative timeout
            ["-w", "notnum", lf, "true"],             # non-numeric timeout
            ["-o", "-F", lf, "true"],                 # --close incompatible with --no-fork
            ["-u", lf, "true"],                       # --unlock requires FD, not path+cmd
            ["--status", lf, "true"],                 # --status cannot take command
        ]
        for args in bad_invocations:
            rc, _, err = run([self.cflock, *args])
            self.check(rc == 64 and "cflock:" in err,
                       f"invalid args {args}: expected EX_USAGE(64), got rc={rc} err={err!r}")

        # Command not found -> 127
        rc_127, _, _ = run([self.cflock, lf, "/nonexistent_cflock_cmd_xyz"])
        self.check(rc_127 == 127, f"command not found expected 127, got {rc_127}")

        # Invalid closed FD -> EX_OSERR (71)
        rc_fd, _, _ = run([self.cflock, "-x", "999"])
        self.check(rc_fd == 71, f"invalid fd expected EX_OSERR(71), got {rc_fd}")

        # --help and --version exit 0
        rc_h, out_h, _ = run([self.cflock, "--help"])
        self.check(rc_h == 0 and "Usage:" in out_h, f"--help: rc={rc_h}")
        rc_v, out_v, _ = run([self.cflock, "--version"])
        self.check(rc_v == 0 and "cflock" in out_v, f"--version: rc={rc_v} out={out_v!r}")

    def test_fcntl_and_explicit_fd_modes(self, tmp):
        # 1. --fcntl exclusive contention, timeout expiry, mid-wait acquire, --status --fcntl, --no-meta
        lf = str(Path(tmp) / "fcntl.lock")
        holder = subprocess.Popen(
            [self.cflock, "--fcntl", "-o", "--label", "fcntl-w1", lf, "-c", "printf R; exec cat >/dev/null"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            self.check(wait_for_ready(holder), "--fcntl exclusive holder acquired")

            # Nonblock conflict with custom exit code
            rc_nb, _, _ = run([self.cflock, "--fcntl", "-n", "-E", "43", lf, "true"])
            self.check(rc_nb == 43, f"--fcntl -n conflict expected 43, got {rc_nb}")

            # Shared nonblock blocked by exclusive fcntl lock
            rc_sh, _, _ = run([self.cflock, "--fcntl", "-s", "-n", "-E", "44", lf, "true"])
            self.check(rc_sh == 44, f"--fcntl -s -n blocked by -x expected 44, got {rc_sh}")

            # --status --fcntl --json detects lock & metadata
            rc_st, out_st, _ = run([self.cflock, "--fcntl", "--status", "--json", lf])
            info = json.loads(out_st)
            self.check(rc_st == 1 and info["locked"] is True and info["holder"]["label"] == "fcntl-w1",
                       f"--fcntl --status --json: rc={rc_st} info={info}")

            # Fractional timeout expiry (-w 0.12)
            t0 = time.monotonic()
            rc_to, _, _ = run([self.cflock, "--fcntl", "-w", "0.12", "-E", "67", lf, "true"])
            dt = time.monotonic() - t0
            self.check(rc_to == 67 and 0.08 <= dt < 2.0, f"--fcntl -w 0.12: rc={rc_to} dt={dt:.3f}s")

            # Mid-wait acquisition
            waiter = subprocess.Popen(
                [self.cflock, "--fcntl", "-w", "3.0", "-E", "68", lf, "echo", "fcntl-midwait"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            time.sleep(0.12)
            holder.stdin.close()
            holder.wait(timeout=5)
            out_w, err_w = waiter.communicate(timeout=5)
            self.check(waiter.returncode == 0 and out_w.decode() == "fcntl-midwait\n",
                       f"--fcntl mid-wait: rc={waiter.returncode} out={out_w!r} err={err_w!r}")
        finally:
            if holder.poll() is None:
                holder.kill()
                holder.wait()

        # --fcntl --no-meta preserves precious file data
        data_f = Path(tmp) / "fcntl_preserve.dat"
        data_f.write_text("keep-me-fcntl\n")
        rc_nm, out_nm, _ = run([self.cflock, "--fcntl", "--no-meta", str(data_f), "echo", "ok"])
        self.check(rc_nm == 0 and out_nm == "ok\n" and data_f.read_text() == "keep-me-fcntl\n",
                   f"--fcntl --no-meta: rc={rc_nm} data={data_f.read_text()!r}")

        # --fcntl shared concurrent readers block exclusive writer
        sf = str(Path(tmp) / "fcntl_shared.lock")
        r1 = subprocess.Popen(
            [self.cflock, "--fcntl", "-s", sf, "-c", "printf R; exec cat >/dev/null"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            self.check(wait_for_ready(r1), "--fcntl shared reader 1 acquired")
            rc_s2, out_s2, _ = run([self.cflock, "--fcntl", "-s", "-n", sf, "echo", "s2"])
            self.check(rc_s2 == 0 and out_s2 == "s2\n", f"--fcntl concurrent shared: rc={rc_s2}")
            rc_wx, _, _ = run([self.cflock, "--fcntl", "-x", "-n", "-E", "53", sf, "true"])
            self.check(rc_wx == 53, f"--fcntl -x blocked by -s: rc={rc_wx}")
        finally:
            r1.stdin.close()
            r1.wait(timeout=5)

        # 2. --fd N standalone, --fd N -- cmd, unlock, literal filename "3", and invalid --fd rejection
        fd_lf = str(Path(tmp) / "fd_flag.lock")
        script = (
            f'set -e\n'
            f'exec 7>"{fd_lf}"\n'
            f'"{self.cflock}" -n --fd 7 -- echo ran-under-fd7\n'
            f'"{self.cflock}" -n "{fd_lf}" true\n'
            f'"{self.cflock}" --fd 7\n'
            f'if "{self.cflock}" -n -E 45 "{fd_lf}" true; then exit 92; fi\n'
            f'"{self.cflock}" -u --fd 7\n'
            f'"{self.cflock}" -n "{fd_lf}" true\n'
        )
        rc_sc, out_sc, err_sc = run(["/bin/sh", "-c", script])
        self.check(rc_sc == 0 and out_sc == "ran-under-fd7\n",
                   f"--fd script: rc={rc_sc} out={out_sc!r} err={err_sc!r}")

        # Locking a regular file literally named "3" (no ambiguity with fd 3!)
        old_cwd = os.getcwd()
        try:
            os.chdir(tmp)
            rc_f3, out_f3, err_f3 = run([self.cflock, "-n", "3", "echo", "literal-3"])
            self.check(rc_f3 == 0 and out_f3 == "literal-3\n" and (Path(tmp) / "3").is_file(),
                       f"literal file '3': rc={rc_f3} out={out_f3!r} err={err_f3!r}")
        finally:
            os.chdir(old_cwd)

        # Reject invalid/negative --fd cleanly with EX_USAGE (64)
        for bad_fd in (["--fd", "-1"], ["--fd=-5"], ["--fd", "abc"], ["--fd="], ["--fd"], ["--status", "--fd", "3"]):
            rc_b, _, err_b = run([self.cflock, *bad_fd])
            self.check(rc_b == 64 and "cflock:" in err_b,
                       f"invalid {bad_fd}: expected 64, got rc={rc_b} err={err_b!r}")

    def run_all(self):
        with tempfile.TemporaryDirectory(prefix="cflock_parity_") as tmp:
            self.test_exclusive_nonblock_and_conflict_codes(tmp)
            self.test_shared_concurrent_readers_block_writers(tmp)
            self.test_fractional_timeout_expiry_and_midwait_acquisition(tmp)
            self.test_close_before_exec_and_sigkill_release(tmp)
            self.test_shell_command_and_no_fork(tmp)
            self.test_status_metadata_nometa_and_fd_unlock(tmp)
            self.test_invalid_flags_and_error_exit_codes(tmp)
            self.test_fcntl_and_explicit_fd_modes(tmp)
        print(f"cflock_parity_tests: {self.passed} passed, {self.failed} failed")
        return 0 if self.failed == 0 else 1


def main():
    if len(sys.argv) < 2:
        print(f"Usage: {sys.argv[0]} <path-to-cflock>", file=sys.stderr)
        return 2
    return CflockConformance(sys.argv[1]).run_all()


if __name__ == "__main__":
    sys.exit(main())
