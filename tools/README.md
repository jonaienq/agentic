# agentic tools

A unified, zero-runtime-dependency **C23** CLI toolkit built to be the fastest implementation of every tool in its class — **15 native binaries** in **2.2 MiB combined** (stripped on macOS arm64, zero non-system dylibs; static `musl` on Linux `x86_64` & `aarch64`), verified by **31 CTest unit, integration & upstream conformance parity suites**.

| Tool | Drop-in / Purpose | Stripped Size (macOS arm64) | Headline Benchmark (Apple M5 Pro, Clang `-O3 -flto=full`) |
|---|---|---:|---|
| **`cfd`** | File finder (`fd` / `bfd` / `find`) | **184 KiB** | **144.5 ms** (3.1 MiB) on 185k-inode Cellar — **1.25×** faster & **6.4×** less RAM than Rust `fd 10.5.2`, **1.32×** vs `bfd` |
| **`crg`** | Regex search (`rg` / `bgrep` / `grep`) | **263 KiB** | **1.47–1.58×** faster than `ripgrep 15.2.0` on 2k C files; **5.3 ms / 4.8 MiB** on 105 MiB file (**2.39×** vs `rg`, **1.36×** vs `bgrep`) |
| **`cjq`** | JSON processor (`jq` / `bjq` / `jaq`) | **393 KiB** | **8.0 ms** on 106 MiB NDJSON — **115–124×** faster than Rust `jaq 3.2.0`, **139×** vs `jq 1.8.2`, **8.9×** vs `bjq` |
| **`cawk`** | AWK bytecode VM (`awk` / `mawk` / `bawk`) | **262 KiB** | **4.4–7.2 ms** (2.6 MiB) on 55 MiB TSV — **14.0–20.3×** faster than `mawk 1.3.4`, **5.3–7.1×** vs `bawk` |
| **`cdu`** | Disk usage (`du` / `dust` / `bdu` / `ncdu`) | **197 KiB** | **157.7 ms** (3.8 MiB) on 185k-inode Cellar — **1.23×** faster & **3.3×** less RAM than `bdu`, **1.74×** & **19.2×** less RAM than `dust 1.2.8`, **4.0×** vs GNU `du` |
| **`cyq`** | YAML 1.2 + TOML 1.0 + JSON query/edit | **196 KiB** | **2.2 ms** (2.1 MiB) on 4k-doc k8s YAML — **28.8×** faster & **10×** less RAM than Go `yq v4.54.1`; **4.3×** faster on `Cargo.toml` |
| **`cflock`** | Portable macOS/Linux `flock(2)` + metadata | **34 KiB** | 1×16 KiB page (1.2 MiB RSS), zero-alloc `--no-meta`/shared fast path, fractional `--timeout`, `--status --json`, instant `SIGKILL` release |
| **`csd`** | Parallel search-and-replace (`sd`) | **101 KiB** | **5.6 ms** on 105 MiB file (**105.7×** faster than Rust `sd 1.0.0`); streaming stdin **21.6 ms / 1.7 MiB** (**34.8×** vs `sd`) |
| **`cjsonl`** | Zero-DOM JSONL slicer & exact `p50`–`p999` | **84 KiB** | **10.7–11.0 ms** on 106 MiB NDJSON — **85–89×** faster than `jaq 3.2.0`, **3.3×** faster than `rg`; SwissTable SIMD `--group-by` |
| **`ctypos`** | `_typos.toml` parallel typo checker (`typos`) | **133 KiB** | **16.4 ms** (2.1 MiB) on 2,000 C files — **2.65×** faster & **10×** less RAM than Rust `typos-cli 1.53.0` (**12.3×** on single 6 MiB file) |
| **`cwt`** | Zero-subprocess git worktree & disk scanner | **84 KiB** | **10.2 ms** (2.3 MiB) across 9 worktrees (**14.1×** faster than `git 2.56.0`), **~94×** across 45 worktrees; full staged/racy-git parity |
| **`csed`** | Streaming `sed` with SIMD + parallel chunks | **116 KiB** | **7.5 ms** `s/foo/bar/g`, **20.7 ms** regex capture, **6.7 ms** `/needle/d`, **2.4 ms** `1000,2000p` on 105 MiB — **31–63×** vs GNU `sed 4.10`, **44–114×** vs BSD `sed` |
| **`csort`** | Parallel MSD radix + introsort `sort` | **100 KiB** | **17.1–22.0 ms** on 1M-line 55 MiB TSV — **5.5–18.9×** faster & **2×** less RAM than multi-threaded GNU `sort 9.12`, **24–36×** vs BSD `sort` |
| **`cuniq`** | Parallel SIMD `uniq` + `-U` & `--top N` | **67 KiB** | **8.3–10.9 ms** on 105 MiB sorted log — **14.0–18.7×** faster than GNU `uniq 9.12`, **23.5×** vs BSD `uniq`; `-U` **9.1×** faster than `mawk` |
| **`cwc`** | Parallel L2-pread SIMD `wc` | **51 KiB** | **3.9–5.7 ms** (**7.8 MiB** RSS) on 200 MiB — **9.3–53.8×** faster than GNU `wc 9.12` (**51 GB/s** on `-l`, **53.8×** on `-w`, **51.6×** on `-m`) |

---

## Install

**Homebrew (macOS arm64 & Linux `x86_64` / `arm64` — installs all 15 binaries, man pages & shell completions):**
```sh
brew install jonaienq/tap/agentic
```

**One-liner (macOS arm64 & Linux `x86_64` / `aarch64` static `musl`, SHA-256 verified):**
```sh
curl -fsSL https://raw.githubusercontent.com/jonaienq/agentic/main/install.sh | sh

# Or install a subset:
TOOLS="cfd crg cjq cawk cdu" curl -fsSL https://raw.githubusercontent.com/jonaienq/agentic/main/install.sh | sh
```

---

## Head-to-Head Benchmarks (`hyperfine 2.0`, Apple M5 Pro, warm cache, median wall time & peak RSS)

**34 / 34 undefeated wins** against the fastest competing tools on the market:

| Tool & Workload | `agentic` (C23) | Market Rivals | Speedup |
|---|---:|---:|---|
| **`cfd`** walk `/opt/homebrew/Cellar` (185k inodes) | **144.5 ms** *(3.1M)* | `fd 10.5.2`: 181.3 ms *(19.9M)* · `bfd`: 190.0 ms *(9.2M)* | **1.25×** vs `fd`, **1.32×** vs `bfd` |
| **`cfd`** `-HI -e h` in Cellar | **175.6 ms** *(3.1M)* | `fd 10.5.2`: 182.7 ms *(16.5M)* · `bfd`: 192.5 ms *(8.4M)* | **1.04×** vs `fd`, **1.10×** vs `bfd` |
| **`crg`** literal / regex across 2,000 C files | **18.0 / 18.3 ms** *(3.1M)* | `rg 15.2.0`: 26.5 / 28.8 ms · `bgrep`: 18.9 / 20.3 ms | **1.47–1.58×** vs `rg`, **1.05–1.11×** vs `bgrep` |
| **`crg`** `-c` literal on 105 MiB single file | **5.3 ms** *(4.8M)* | `rg 15.2.0`: 12.6 ms · `bgrep`: 7.1 ms | **2.39×** vs `rg`, **1.36×** vs `bgrep` |
| **`cjq`** 106 MiB NDJSON `.service` / `select+proj` | **8.0 / 8.0 ms** *(8.8–12.9M)* | `jaq 3.2.0`: 994 / 930 ms *(94M)* · `jq 1.8.2`: 1,119 ms · `bjq`: 71.9 ms | **116–124×** vs `jaq`, **139×** vs `jq`, **8.9×** vs `bjq` |
| **`cawk`** 55 MiB TSV group sum / `$4` sum | **7.2 / 4.4 ms** *(2.6M)* | `mawk 1.3.4`: 100.2 / 89.2 ms · `bawk`: 38.2 / 31.3 ms | **14.0–20.3×** vs `mawk`, **5.3–7.1×** vs `bawk` |
| **`cdu`** `--no-tui -d 2` Cellar (185k inodes) | **157.7 ms** *(3.8M)* | `bdu`: 194.3 ms *(12.6M)* · `dust 1.2.8`: 274.6 ms *(72.7M)* · `gdu 9.12`: 624.8 ms | **1.23×** vs `bdu`, **1.74×** vs `dust`, **4.0×** vs `gdu` |
| **`cyq`** 4k-doc k8s YAML `.metadata.name` | **2.2 ms** *(2.1M)* | Go `yq v4.54.1`: 63.2 ms *(21.8M)* | **28.8×** faster, **10.4×** less RAM |
| **`cyq`** `Cargo.toml` `.package.name` | **4.9 ms** *(1.5M)* | Go `yq v4.54.1`: 20.9 ms *(21.5M)* | **4.3×** faster, **14.3×** less RAM |
| **`csd`** 105 MiB file `-F foo bar` | **5.6 ms** | Rust `sd 1.0.0`: 596.4 ms | **105.7×** faster |
| **`csd`** 105 MiB stdin literal / regex capture | **21.6 / 78.9 ms** *(1.7–2.9M)* | Rust `sd 1.0.0`: 751.9 / 955.9 ms · `gsed`: 395.5 / 1,267.6 ms | **12.1–34.8×** vs `sd`, **16–18×** vs `gsed` |
| **`cjsonl`** 106 MiB `-w status>=500` `-c` / `-f` | **10.7 / 11.0 ms** *(5.3M)* | `jaq 3.2.0`: 905.6 / 982.3 ms *(158M)* · `rg -c`: 35.7 ms | **85–89×** vs `jaq`, **3.3×** vs `rg` |
| **`ctypos`** 2,000 C files | **16.4 ms** *(2.1M)* | Rust `typos-cli 1.53.0`: 43.4 ms *(20.7M)* | **2.65×** faster, **9.9×** less RAM |
| **`cwt`** 9 linked worktrees (v2+v4 index, 300 packed refs) | **10.2 ms** *(2.3M)* | `git 2.56.0 status --porcelain`: 143.5 ms *(8.7M)* | **14.1×** faster (**~94×** across 45 worktrees) |
| **`csed`** 105 MiB `s/foo/bar/g` / regex / `/needle/d` / `1000,2000p` | **7.5 / 20.7 / 6.7 / 2.4 ms** | GNU `sed 4.10`: 253.7 / 1,312.9 / 207.8 / 102.4 ms · BSD `sed`: 363–765 ms | **31–63×** vs GNU `sed`, **44–114×** vs BSD `sed` |
| **`csort`** 1M-line 55 MiB TSV (lex / `-k4,4n` / `-k2,2 -k4,4nr` / `-u`) | **17.8 / 17.1 / 22.0 / 19.4 ms** *(90M)* | GNU `sort 9.12`: 112.7 / 142.5 / 416.0 / 106.6 ms *(178M)* | **5.5–18.9×** vs GNU `sort`, **24–36×** vs BSD `sort` |
| **`cuniq`** 105 MiB sorted dedup / `-c` / 55 MiB `-U` | **8.3 / 10.9 / 22.3 ms** | GNU `uniq 9.12`: 155.3 / 152.1 ms · `mawk`: 203.0 ms | **14.0–18.7×** vs GNU `uniq`, **9.1×** vs `mawk` |
| **`cwc`** 200 MiB `-lwc` / `-l` / `-w` / `-m` / `-L` | **5.7 / 3.9 / 4.3 / 5.2 / 17.1 ms** *(7.8M)* | GNU `wc 9.12`: 224.6 / 36.1 / 231.4 / 266.7 / 229.7 ms | **9.3–53.8×** vs GNU `wc`, **36–53×** vs BSD `wc` |

---

## Upstream Conformance & Test Parity (31 CTest Suites)

Every tool ships with both C unit tests and consolidated upstream conformance / differential parity suites verified across macOS (`release`, `portable-release`, `asan`, `tsan`) and Alpine Linux static `musl` (GCC 15 + LTO):

- **`cfd`**: `fd` & `find` parity tests + 54,780 C unit checks
- **`crg`**: `ripgrep` flag/regex/ignore parity tests + 445 C unit checks
- **`cjq`**: `jq.test` + `onig.test` + `base64.test` conformance suite (2,516 checks)
- **`cawk`**: `onetrueawk` `t+p+tt` & `T.*` conformance suite (2,484 checks)
- **`cdu`**: `bdu` / GNU `du` / `ncdu` differential & PTY TUI suite
- **`cyq`**: `toml-test` (TOML 1.0 valid + 31 invalid syntax cases) + `yaml-test-suite` (YAML 1.2) + live `yq` differential checks (89 assertions)
- **`cflock`**: `util-linux flock(1)` conformance suite (53 assertions + 169 C unit checks)
- **`csd`**: `chmln/sd` test suite + live `sd` differential checks (91 parity + 194 C unit checks)
- **`cjsonl`**: `jaq`/`jq` differential + Python exact R-7 quantile suite (138 parity + 110,618 C unit checks)
- **`ctypos`**: `crate-ci/typos` conformance + live `typos` differential checks (97 parity checks)
- **`cwt`**: live `git status --porcelain` & `git worktree list` parity across index v2/v3/v4, packfiles, staged & racy-git states (201 checks)
- **`csed`**: GNU `sed` + POSIX `sed` conformance + live `gsed` differential checks (184 parity + 330 C unit checks)
- **`csort`**: GNU coreutils `sort` conformance + live `LC_ALL=C gsort` differential checks (314 parity + 70,157 C unit checks)
- **`cuniq`**: GNU coreutils `uniq` conformance + live `LC_ALL=C guniq` differential checks (229 parity + 931 C unit checks)
- **`cwc`**: GNU coreutils `wc` conformance + live `gwc` differential checks incl. UTF-8/invalid UTF-8/`C` locale (158 parity + 70 C unit checks)

---

## Building

Requires CMake 3.25+, Ninja (or Make), and a C23 compiler (Clang 18+ or GCC 14+). `libpcre2-8` is optional (loaded lazily via `dlopen`, with POSIX fallback; statically linked on Alpine `musl`). Run these commands from `tools/`.

```sh
cmake --preset release && cmake --build --preset release
ctest --test-dir build/release --output-on-failure

# Portable release (no -march=native)
cmake --preset portable-release && cmake --build --preset portable-release

# Sanitizers (ASan+UBSan and TSan)
cmake --preset asan && cmake --build --preset asan && ctest --test-dir build/asan --output-on-failure
cmake --preset tsan && cmake --build --preset tsan && ctest --test-dir build/tsan --output-on-failure

# Static musl Linux build (Alpine)
cmake -B build/static -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=gcc \
  -DAGENTIC_NATIVE_ARCH=OFF -DAGENTIC_STATIC=ON -DAGENTIC_ENABLE_LTO=ON
cmake --build build/static
```

---

## License

MIT — see [LICENSE](../LICENSE).
