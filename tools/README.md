# agentic tools

A unified, zero-runtime-dependency **C23** CLI toolkit built to be the fastest and lowest-memory implementation of every tool in its class — **15 native binaries** in **2.34 MiB combined** (2-stage PGO + LTO stripped on macOS arm64, zero non-system dylibs; static `musl` GCC PGO with runtime `x86_64` SSE2/AVX2/AVX-512BW dispatch on Linux), fuzz-hardened with **32.6M+ `libFuzzer` + ASan + UBSan executions** and verified by **31 CTest unit, integration & upstream conformance parity suites**.

| Tool | Drop-in / Purpose | Stripped Size (macOS arm64 PGO) | Headline Benchmark (Apple M5 Pro, Clang 2-stage PGO + `-flto=full`) |
|---|---|---:|---|
| **`cfd`** | File finder (`fd` / `bfd` / `find`) | **168 KiB** | **10.2 ms** (2.9 MiB) on 7.6k-file repo (**1.54×** faster & **4.2×** less RAM than `fd 10.5.2`); **144.5 ms** (3.1 MiB) on 185k-inode Cellar (**1.25×** vs `fd`, **1.32×** vs `bfd`) |
| **`crg`** | Regex search (`rg` / `bgrep` / `ugrep` / `grep`) | **280 KiB** | Sweeps `rg 16.0.0` (up to **14.7×** on `-P backref` at **6.8 MiB** RSS) & `bgrep 0.1.7` (up to **6.1×**); **10.1 ms / 2.0 MiB** `-j1`; opt-in `--cache` **16–27 ms** (**9.5×** faster, 0.52s build); Linux `io_uring` **1.66×** faster |
| **`cjq`** | JSON processor (`jq` / `bjq` / `jaq`) | **425 KiB** | **8.0 ms** on 106 MiB NDJSON (**116–124×** vs `jaq 3.2.0`, **139×** vs `jq 1.8.2`, **8.9×** vs `bjq`); `--stream` **47–124 ms** (**55–145×** faster than `jq --stream`) at **2.0 MiB** RSS |
| **`cawk`** | AWK bytecode VM (`awk` / `mawk` / `bawk`) | **472 KiB** | **4.4–6.8 ms** (2.6 MiB) on 55 MiB TSV — **14.0–20.3×** faster than `mawk 1.3.4`, **5.3–7.1×** vs `bawk` |
| **`cdu`** | Disk usage (`du` / `dust` / `bdu` / `ncdu`) | **165 KiB** | **157.7 ms** (3.8 MiB) on 185k-inode Cellar — **1.23×** faster & **3.3×** less RAM than `bdu`, **1.74×** & **19.2×** less RAM than `dust 1.2.8`, **4.0×** vs GNU `du` |
| **`cyq`** | YAML 1.2 + TOML 1.0 + JSON/JSONL query/edit | **180 KiB** | **2.2 ms** (2.1 MiB) on 4k-doc k8s YAML — **28.8×** faster & **10.4×** less RAM than Go `yq v4.54.1`; **4.3×** faster on `Cargo.toml` |
| **`cflock`** | Portable macOS/Linux `flock(2)` + metadata | **51 KiB** | 1.2 MiB RSS, zero-alloc `--no-meta`/shared fast path, fractional `--timeout`, `--status --json`, instant `SIGKILL` release |
| **`csd`** | Streaming & parallel search-and-replace (`sd`) | **101 KiB** | **5.1–9.7 ms / 2.7–5.1 MiB** on 45.6 MiB stdout (**470–895×** faster than Rust `sd 1.0.0`); 4-worker lock-free SIMD `pread()` ring + lazy atomic in-place |
| **`cjsonl`** | Zero-DOM JSONL slicer & exact `p50`–`p999` | **84 KiB** | **10.7–11.0 ms** (5.3–5.8 MiB) on 106 MiB NDJSON — **85–89×** faster than `jaq 3.2.0`, **3.3×** vs `rg`; SwissTable SIMD `--group-by` |
| **`ctypos`** | `_typos.toml` parallel typo checker (`typos`) | **149 KiB** | **16.4 ms** (2.1 MiB) on 2,000 C files — **2.65×** faster & **9.9×** less RAM than Rust `typos-cli 1.53.0` (**12.3×** on single 6 MiB file) |
| **`cwt`** | Zero-subprocess git worktree & disk scanner | **84 KiB** | **10.2 ms** (2.3 MiB) across 9 worktrees (**14.1×** faster than `git 2.56.0`), **~94×** across 45 worktrees; full index v2/v3/v4, packfile & racy-git parity |
| **`csed`** | Streaming & parallel `sed` with SIMD fast paths | **116 KiB** | **7.8–11.8 ms / 3.7–5.8 MiB** on 45.6 MiB (`s/fn /func /g` & `-E`) — **14–45×** faster than GNU `sed 4.10` via 4-worker lock-free `pread()` ring |
| **`csort`** | Parallel MSD radix + introsort `sort` | **100 KiB** | **17.1–22.0 ms** (74–90 MiB) on 1M-line 55 MiB TSV — **5.5–18.9×** faster & **2×** less RAM than multi-threaded GNU `sort 9.12`, **24–36×** vs BSD `sort` |
| **`cuniq`** | Lock-free `pread` SIMD `uniq` + `-U` & `--top N` | **67 KiB** | **6.5 ms / 5.0 MiB** (`-N`) on 45.6 MiB — **9–19×** faster than GNU `uniq 9.12`, **11.5–23.5×** vs BSD `uniq`; `-U` **9.1×** faster than `mawk` |
| **`cwc`** | Parallel L2-pread SIMD `wc` | **51 KiB** | **3.9–5.7 ms** (5.8–7.8 MiB) on 45.6–200 MiB — **9.3–53.8×** faster than GNU `wc 9.12` (**51 GB/s** on `-l`, **53.8×** on `-w`, **51.6×** on `-m`) |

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

## Benchmarks

All timings were collected with **`hyperfine 2.0`** (which also reports peak RSS per command) and `/usr/bin/time -l` on an **Apple M5 Pro** (macOS arm64, warm page cache). Every comparison was verified for **exact output parity** before timing, and stdout was redirected to a real file (`> out`) rather than `/dev/null` so tools like `ugrep` and GNU `grep` cannot short-circuit scanning.

### 1. All 15 Tools — Speed, Peak RSS & Commands

| Tool | Command / Workload | `agentic` (Wall · Peak RSS) | Alternatives (Wall · Peak RSS) | Advantage |
|---|---|---:|---:|---|
| **`cfd`** | `cfd -t f . <repo>` (7,572 files) | **10.2 ms · 2.9 MiB** | `fd 10.5.2`: 15.7 ms · 12.1 MiB · `bgrep --files`: 12.9 ms · 6.0 MiB | **1.54×** faster & **4.2×** less RAM vs `fd` |
| **`cfd`** | `cfd . /opt/homebrew/Cellar` (185k inodes) | **144.5 ms · 3.1 MiB** | `fd 10.5.2`: 181.3 ms · 19.9 MiB · `bfd`: 190.0 ms · 9.2 MiB | **1.25×** faster & **6.4×** less RAM vs `fd` |
| **`crg`** | `crg 'fn \|struct \|enum ' <repo>` (7,572 files) | **71.4 ms · 9.4 MiB** | `bgrep 0.1.7`: 81.1 ms · 10.0 MiB · `rg 16.0.0`: 87.4 ms · 10.2 MiB · `git grep`: 391.3 ms · 69.8 MiB | **1.14×** vs `bgrep`, **1.22×** vs `rg`, **5.1×** vs `git grep` |
| **`crg`** | `crg -j1 'fn ' <45.6 MiB file>` | **10.1 ms · 2.0 MiB** | `bgrep 0.1.7 -j1`: 10.5 ms · 3.6 MiB · `rg 16.0.0 -j1`: 11.6 ms · 5.1 MiB | **1.15×** faster & **2.5×** less RAM vs `rg`, **1.8×** less RAM vs `bgrep` |
| **`crg`** | `crg -c 'alignedAlloc\|allocSentinel\|dupeZ\|remap' <115 MiB file>` | **5.7 ms · 4.8 MiB** | `bgrep 0.1.7`: 11.5 ms · 6.0 MiB · `rg 16.0.0`: 27.4 ms · 5.1 MiB · `ugrep 7.8.5`: 42.5 ms · 3.6 MiB · `ZiGrep 0.7.0`: 67.6 ms · 117.9 MiB | **2.0×** vs `bgrep`, **4.8×** vs `rg`, **7.4×** vs `ugrep`, **11.8×** vs `ZiGrep` |
| **`cjq`** | `cjq -r '.service' <106 MiB NDJSON>` | **8.0 ms · 8.8 MiB** | `bjq`: 71.9 ms · `jaq 3.2.0`: 994 ms · 94 MiB · `jq 1.8.2`: 1,119 ms | **116–124×** vs `jaq`, **139×** vs `jq`, **8.9×** vs `bjq` |
| **`cjq`** | `cjq --stream -c 'select(length==2) \| .[1]' <45.6 MiB JSONL>` | **47–124 ms · 2.0 MiB** | `jq 1.8.2 --stream`: 6,836 ms · 2.9 MiB | **55–145×** faster & **1.4×** less RAM (O(depth) zero-alloc streaming) |
| **`cawk`** | `cawk -F'\t' '{s+=$4} END{print s}' <55 MiB TSV>` | **4.4 ms · 2.6 MiB** | `bawk`: 31.3 ms · `mawk 1.3.4`: 89.2 ms | **7.1×** vs `bawk`, **20.3×** vs `mawk` |
| **`cdu`** | `cdu --no-tui -d 2 /opt/homebrew/Cellar` (185k inodes) | **157.7 ms · 3.8 MiB** | `bdu`: 194.3 ms · 12.6 MiB · `dust 1.2.8`: 274.6 ms · 72.7 MiB · `gdu 9.12`: 624.8 ms | **1.23×** vs `bdu`, **1.74×** & **19.2×** less RAM vs `dust`, **4.0×** vs `gdu` |
| **`cyq`** | `cyq '.metadata.name' <4k-doc k8s YAML>` | **2.2 ms · 2.1 MiB** | Go `yq v4.54.1`: 63.2 ms · 21.8 MiB | **28.8×** faster & **10.4×** less RAM |
| **`cyq`** | `cyq -p toml -r '.package.name' Cargo.toml` | **4.9 ms · 1.5 MiB** | Go `yq v4.54.1`: 20.9 ms · 21.5 MiB | **4.3×** faster & **14.3×** less RAM |
| **`cflock`** | `cflock --no-meta /tmp/lock -- true` | **~1 ms · 1.2 MiB** | portable macOS/Linux `flock(2)` (no macOS built-in `flock`) | zero-alloc fast path, fractional `--timeout`, `--status --json` |
| **`csd`** | `csd -F 'fn ' 'func ' <45.6 MiB file>` (stdout) | **5.1–9.7 ms · 2.7–5.1 MiB** | Rust `sd 1.0.0 -F`: 4,567 ms · 2.6 MiB | **470–895×** faster (whole-chunk SIMD + 4-worker `pread` ring) |
| **`csd`** | `csd 'fn ([a-z_]+)' 'func $1' <45.6 MiB file>` (stdout) | **8.4–11.2 ms · 3.1–5.5 MiB** | Rust `sd 1.0.0`: >2,500 ms | **2.4×** faster vs single-threaded streaming (`v0.3.4`) |
| **`cjsonl`** | `cjsonl -c -w 'status>=500' <106 MiB NDJSON>` | **10.7 ms · 5.3 MiB** | `rg -c`: 35.7 ms · `jaq 3.2.0`: 905.6 ms · 158 MiB | **3.3×** vs `rg`, **85×** faster & **30×** less RAM vs `jaq` |
| **`ctypos`** | `ctypos <2,000 C files>` | **16.4 ms · 2.1 MiB** | Rust `typos-cli 1.53.0`: 43.4 ms · 20.7 MiB | **2.65×** faster & **9.9×** less RAM |
| **`cwt`** | `cwt --json` (9 linked worktrees, 300 packed refs) | **10.2 ms · 2.3 MiB** | `git 2.56.0 status --porcelain` loop: 143.5 ms · 8.7 MiB | **14.1×** faster (**~94×** across 45 worktrees) |
| **`csed`** | `csed 's/fn /func /g' <45.6 MiB file>` | **7.8–11.8 ms · 3.7–5.8 MiB** | GNU `gsed 4.10`: 161–400 ms · 2.1 MiB · BSD `sed`: 363–765 ms | **14–34×** vs GNU `sed`, **31–65×** vs BSD `sed` (4-worker `pread` ring) |
| **`csort`** | `csort -t$'\t' -k2,2 -k4,4nr <55 MiB 1M-line TSV>` | **22.0 ms · 74–90 MiB** | GNU `gsort 9.12`: 416.0 ms · 178 MiB · BSD `sort`: >700 ms | **18.9×** faster & **2.0–2.4×** less RAM vs GNU `sort` |
| **`cuniq`** | `cuniq <45.6 MiB file>` | **6.5 ms (`-N`) / 48.1 ms (disk) · 5.0 MiB** | GNU `guniq 9.12`: 431.3 ms · 2.1 MiB · BSD `uniq`: 554.9 ms · 2.2 MiB | **9.0–18.7×** vs GNU `uniq`, **11.5–23.5×** vs BSD `uniq` |
| **`cwc`** | `cwc -lwc <200 MiB file>` | **5.7 ms · 7.8 MiB** | GNU `gwc 9.12`: 224.6 ms · BSD `wc`: >250 ms | **39.4×** faster (**53.8×** on `-w`, **51.6×** on `-m`) |

---

### 2. Deep Dive: `crg` vs `rg 16.0.0`, `bgrep 0.1.7`, `ugrep 7.8.5`, `ZiGrep 0.7.0`, `git grep`, BSD `grep` & Indexed Searchers

#### A. Unindexed Drop-In Searchers on `anomalyco/blood` (7,572 files) + 45.6 MiB Single File

| Workload | Exact Pattern / Flags | **`crg 0.3.5`** (0.28 MB) | `bgrep 0.1.7` (2.73 MB) | `rg 16.0.0` (6.59 MB) | Other Rivals |
|---|---|---:|---:|---:|---:|
| Literal (repo) | `'fn '` | **75.9 ms · 9.3 MiB** | 82.1 ms · 9.7 MiB | 83.6 ms · 10.0 MiB | `ugrep 7.8.5`: 149.6 ms · `bsd grep`: 1,200 ms |
| File list (repo) | `-l fn` | **70.5 ms · 8.0 MiB** | 73.9 ms · 8.1 MiB | 89.9 ms · 8.2 MiB | — |
| Match counts (repo) | `-c fn` | **70.2 ms · 9.3 MiB** | 75.2 ms · 9.2 MiB | 89.5 ms · 8.3 MiB | — |
| 3-way alternation (repo) | `'fn \|struct \|enum '` | **71.4 ms · 9.4 MiB** | 81.1 ms · 10.0 MiB | 87.4 ms · 10.2 MiB | `git grep -E`: 391.3 ms · 69.8 MiB |
| Path list (repo) | `--files` | **11.3 ms · 3.5 MiB** *(cfd: **10.2 ms · 2.9 MiB**)* | 12.9 ms · 6.0 MiB | 14.9 ms · 7.0 MiB | `fd 10.5.2`: 15.7 ms · 12.1 MiB |
| Lookbehind (repo) | `-P '(?<=pub )fn '` | **72.3 ms · 9.5 MiB** | 73.4 ms · 9.5 MiB | 76.5 ms · 9.2 MiB | — |
| Lookahead (repo) | `-P 'fn (?=[a-z_]+\()'` | **70.5 ms · 9.7 MiB** | 73.9 ms · 10.1 MiB | 89.7 ms · 10.2 MiB | — |
| Backreference (repo) | `-P '\b([a-z]{4,})\b.*\b\1\b'` | **202.3 ms · 14.9 MiB** | 377.5 ms · 13.0 MiB | 268.1 ms · 13.4 MiB | — |
| Lookahead (45.6 MiB) | `-P 'fn (?=[a-z_]+\()'` | **5.0–7.0 ms · 10.7 MiB** | 11.3–12.1 ms · 6.3 MiB | 42.9 ms · 5.4 MiB | `ugrep -P`: 20.0 ms · 3.9 MiB |
| Backreference (45.6 MiB, 438k hits) | `-P '\b([a-z]{4,})\b.*\b\1\b'` | **36.7 ms · 6.8 MiB** | 223.9–225.9 ms · 7.0 MiB | 538.1 ms · 5.5 MiB | `ugrep -P`: 583.8 ms · 4.0 MiB |
| Single-thread `-j1` (45.6 MiB) | `-j1 'fn '` | **10.1 ms · 2.0 MiB** | 10.5 ms · 3.6 MiB | 11.6 ms · 5.1 MiB | — |

On Linux (`aarch64`, `/usr/include` 21,065 files), `crg` automatically uses zero-dependency raw **`io_uring`** (`IORING_OP_OPENAT` + `READ` + `CLOSE` batching, with transparent fallback to `openat`/`read`) for **19.0 ms vs 31.6 ms (1.66× faster)**.

#### B. Pre-Indexed Trigram / Sparse N-Gram Searchers on 18,585-File Codebase (~200 MiB)

Opt-in `crg --cache` (or `CRG_CACHE=1`) builds a compact memory-mapped 24-bit lowercase trigram index (`CRGIDX01`) and validates live file freshness in parallel via `getattrlistbulk`/`fstatat`, eliminating `openat()` on non-candidate files:

| Tool | Architecture | Index Build | Index Disk | Rare Literal (`posix_memalign`) | 3-Way Alt | Regex (`fn [a-z_]+Alloc\(`) | Query RSS | Break-Even vs `crg` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`crg 0.3.5` (default)** | Unindexed C23 SIMD | **0 s** | **0 B** | 168.2 ms | 176.8 ms | 179.9 ms | **13.7 MiB** | — |
| **`crg 0.3.5 --cache`** | C23 mmap trigram index + live stat | **0.52 s** | **21.7 MiB** | **16.0 ms** | **26.9 ms** | **24.6 ms** | **~18 MiB** | **~4 queries** |
| **`rg 16.0.0`** | Unindexed Rust | 0 s | 0 B | 168.9 ms | 194.2 ms | 181.4 ms | 9.0 MiB | — |
| **`frg 0.3.0`** | Rust sparse n-gram index | 45.3 s | 344 MiB | 15.2 ms | 30.1 ms | 19.9 ms | 86.5 MiB | ~296 queries |
| **`fgr 0.5.0`** | Rust sparse n-gram + Roaring | 8.7 s | 414 MiB | 15.5 ms | 31.3 ms | 18.4 ms | 18.3 MiB | ~57 queries |
| **`xg 0.9.0`** | Rust trigram index (`-e` regex) | 0.67 s | 55 MiB | 29.1 ms | 35.7 ms | 34.2 ms | 65–80 MiB | ~5 queries |

---

### 3. Bounded-Memory Streaming Audit (45.6 MiB Input File)

Every streaming tool in `agentic` processes arbitrarily large regular files in bounded 256 KiB chunks (or a bounded 8–16 slot 256 KiB lock-free `pread()` ring for parallel workers — never full-file `mmap()` or unbounded match buffering):

| Tool | Exact Command (45.6 MiB file) | Peak RSS |
|---|---|---:|
| **`crg -j1`** | `crg -j1 'fn ' big.txt` | **2.00 MiB** |
| **`cjq --stream`** | `cjq --stream -c 'select(length==2) \| .[1]' big.jsonl` | **2.00 MiB** |
| **`cawk`** | `cawk '/fn /{c++} END{print c}' big.txt` | **2.62 MiB** |
| **`csd`** | `csd -F 'fn ' 'func ' big.txt` (4-worker `pread` ring) | **2.7–5.1 MiB** |
| **`csed`** | `csed 's/fn /func /g' big.txt` (4-worker `pread` ring) | **3.7–5.8 MiB** |
| **`cuniq`** | `cuniq big.txt` | **5.00 MiB** |
| **`cwc`** | `cwc -lwc big.txt` | **5.83 MiB** |
| **`cjsonl`** | `cjsonl -c -w 'ms>=40' big.jsonl` | **5.84 MiB** |
| **`crg -P` (MT)** | `crg -P '\b([a-z]{4,})\b.*\b\1\b' big.txt` (16-slot ordered ring) | **6.81 MiB** |

---

## Security Hardening & Upstream Conformance (31 CTest Suites)

All 15 tools underwent a **32.6M+ execution** coverage-guided `libFuzzer` + ASan (`detect_stack_use_after_return=1`) + UBSan (`-fno-sanitize-recover=all`) hardening campaign with permanent regression tests added across every unit test suite, and are continuously verified across macOS (`release`, `portable-release`, `asan`) and Linux (`ubuntu-latest` GCC 15 + Clang `release`/`asan`/`tsan` + Alpine static `musl`):

- **`cfd`**: `fd` & `find` parity tests + 54,780+ C unit checks
- **`crg`**: `ripgrep` flag/regex/ignore/streaming/`--cache`/`io_uring` parity tests (107 integration + 497 C unit checks)
- **`cjq`**: `jq.test` + `onig.test` + `base64.test` + `--stream` fast-path/chunked parity suite (2,613 C unit + 64 `--stream` parity checks)
- **`cawk`**: `onetrueawk` `t+p+tt` & `T.*` conformance suite (2,484+ checks)
- **`cdu`**: `bdu` / GNU `du` / `ncdu` differential & PTY TUI suite
- **`cyq`**: `toml-test` (TOML 1.0) + `yaml-test-suite` (YAML 1.2) + live `yq` differential checks (121 parity assertions)
- **`cflock`**: `util-linux flock(1)` conformance suite (53 parity + 197 C unit checks)
- **`csd`**: `chmln/sd` test suite + parallel ring & live `sd` differential checks (169 parity + 562 C unit checks)
- **`cjsonl`**: `jaq`/`jq` differential + Python exact R-7 quantile suite (138 parity + 110,632 C unit checks)
- **`ctypos`**: `crate-ci/typos` conformance + live `typos` differential checks (97 parity checks)
- **`cwt`**: live `git status --porcelain` & `git worktree list` parity across index v2/v3/v4, packfiles, staged & racy-git states (201 checks)
- **`csed`**: GNU `sed` + POSIX `sed` conformance + parallel ring & live `gsed` differential checks (260 parity + 688 C unit checks)
- **`csort`**: GNU coreutils `sort` conformance + live `LC_ALL=C gsort` differential checks (314 parity + 75,068 C unit checks)
- **`cuniq`**: GNU coreutils `uniq` conformance + live `LC_ALL=C guniq` differential checks (271 parity + 1,018 C unit checks)
- **`cwc`**: GNU coreutils `wc` conformance + live `gwc` differential checks incl. UTF-8/invalid UTF-8/`C` locale (158 parity + 78 C unit checks)

---

## Building

Requires CMake 3.25+, Ninja (or Make), and a C23 compiler (Clang 18+ or GCC 14+). `libpcre2-8` is optional (loaded lazily via `dlopen`, with POSIX fallback; statically linked on Alpine `musl`). Run these commands from `tools/`.

```sh
cmake --preset release && cmake --build --preset release
ctest --test-dir build/release --output-on-failure

# Portable release (no -march=native; runtime x86_64 SSE2/AVX2/AVX-512BW dispatch)
cmake --preset portable-release && cmake --build --preset portable-release

# Two-stage Profile-Guided Optimization (Clang IR PGO on macOS/Linux or GCC PGO)
./scripts/pgo_build.sh build/pgo-release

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
