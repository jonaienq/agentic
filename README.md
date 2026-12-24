# agentic

A unified, zero-runtime-dependency **C23** CLI toolkit built for ultra-fast shell pipelines and multi-agent engineering workflows — **15 native binaries** in **2.1 MiB combined** (stripped on macOS arm64, zero non-system dylibs; static `musl` on Linux `x86_64` & `aarch64`):

| Tool | Drop-in / Purpose | Stripped Size (macOS arm64) | Key Benchmark |
|---|---|---:|---|
| **`cfd`** | Fast file finder (`fd` / `bfd` / `find`) | **167 KiB** | Parallel work-stealing walk (`getattrlistbulk` / `getdents64`), SIMD glob/regex, gitignore + git-index fast path |
| **`crg`** | Fast regex search (`rg` / `bgrep` / `grep`) | **263 KiB** | Multi-threaded SIMD literal/DFA + lazy PCRE2 JIT search with full `.gitignore` & ripgrep flag parity |
| **`cjq`** | Fast JSON processor (`jq` / `bjq`) | **393 KiB** | Beats `bjq 0.1.2` **7/7** single-threaded (**1.3–7.2×**) & up to **15×** MT; 2.1 MiB RSS; 2,516 conformance checks |
| **`cawk`** | Fast AWK bytecode VM (`awk` / `bawk`) | **262 KiB** | Beats `bawk 0.1.3` **10/10** single-threaded (**1.3–7.8×**) on 220 MiB logs & 57 MiB TSVs; 2.0 MiB RSS; 2,484 checks |
| **`cdu`** | Fast disk usage analyzer (`du` / `bdu` / `ncdu`) | **197 KiB** | Beats `bdu 0.1.3` **5/5** in wall time & peak RSS (2.3–7.9 MiB on 185k inodes); **4.7–5.9×** faster than GNU `du` |
| **`cyq`** | YAML 1.2 + TOML 1.0 + JSON query, edit (`-i`) & convert | **180 KiB** | **11.3× faster** than Go `yq v4.54.1` on 4k-doc k8s YAML (7.1 vs 80.7 ms); **3.8× faster & 9.5× less RAM** on `Cargo.toml` |
| **`cflock`** | Portable macOS + Linux `flock(2)` with JSON metadata | **34 KiB** | Fits in **1×16 KiB** page; fractional `--timeout`, `--status`/`--json`, instant kernel release on `SIGKILL` |
| **`csd`** | Parallel SIMD + lazy PCRE2 search-and-replace | **84 KiB** | **4.3 GB/s** SIMD scan / **1.4 GB/s** 1.2M replacements; bounded Myers `--dry-run`/`--diff` & atomic `-i` |
| **`cjsonl`** | Zero-DOM streaming JSONL slicer & exact percentiles | **84 KiB** | **30.5 GB/s** filter/count (8.6 ms on 250 MiB, 4.8 MiB RSS); **7.5 GB/s** exact `p50`–`p999` across 1.34M samples |
| **`ctypos`** | `_typos.toml`-compatible parallel typo checker | **132 KiB** | **2.03× faster** & **8.5× less RAM** than Rust `typos-cli 1.53.0` (17.3 ms / 2.3 MiB vs 35.2 ms / 19.8 MiB) |
| **`cwt`** | Zero-subprocess parallel git worktree & disk scanner | **67 KiB** | **~94× faster** than serial `git` across 45 worktrees (**8.4 ms**, 2.5 MiB RSS vs 787.6 ms) |
| **`csed`** | Fast streaming `sed` with SIMD fast-paths | **99 KiB** | **12.7× faster** on `s/foo/bar/g` (2.1 GB/s), **41.3×** on `/needle/d` (4.3 GB/s), **19.8×** on `1000,2000p` vs BSD `sed` |
| **`csort`** | Parallel radix + introsort `sort` with external spill | **83 KiB** | **4.7–6.7× faster** than macOS `sort` on 500k-line logs/TSVs (37.2 ms vs 247.6 ms numeric key) |
| **`cuniq`** | SIMD streaming `uniq` + `--unsorted` & `--top N` | **51 KiB** | **4.8 GB/s** (**11.2–23.9×** faster than GNU `uniq`, **32–40×** vs BSD `uniq`); **9.5×** faster `--top 20` vs `sort \| uniq -c` |
| **`cwc`** | Memory-bandwidth SIMD + parallel `wc` | **50 KiB** | **16.7–19.3 GB/s** on 200 MiB (**25.2×** faster than GNU `wc` on `-lwc`, **27.0×** on `-w`, **62.7×** vs BSD `wc` on `-m`) |

---

## Install

**Homebrew (macOS arm64 & Linux `x86_64` / `arm64` — installs all 15 binaries + man pages + shell completions):**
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

## Tools & Quick Examples

### Core Filesystem, Search & Structured Data
- **`cfd`** — parallel file finder (`-e`, `-t`, `-d`, `-H`, `-I`, `-E`, `-g`, `-p`, `-0`, `-x`/`-X`, `--changed-within`, `.gitignore` + git-index acceleration):
  ```sh
  cfd -e c -e h src/
  cfd -t f --changed-within 1d
  ```
- **`crg`** — ripgrep-compatible regex search (`-i`, `-S`, `-F`, `-w`, `-l`, `-c`, `-n`, `-C`, `-g`, `-t`, `--json`, `.gitignore`):
  ```sh
  crg -t c 'ag_simd_' tools/
  crg -l --glob '*.toml' 'edition'
  ```
- **`cjq`** — fast `jq` with SIMD scanner, parallel NDJSON evaluation & full conformance suite (`-r`, `-c`, `-s`, `-n`, `-e`, `--arg`, `--argjson`, `-S`):
  ```sh
  cjq -r '.items[] | select(.ok) | .name' data.json
  cjq -c '{id, ms: .latency_ms}' events.ndjson
  ```
- **`cawk`** — compiled bytecode AWK VM with SIMD field splitting & single-thread numeric fast paths (`-F`, `-v`, `-f`, full POSIX/one-true-awk semantics):
  ```sh
  cawk -F'\t' '{sum[$2] += $4} END {for (k in sum) print k, sum[k]}' metrics.tsv
  ```
- **`cdu`** — parallel disk usage analyzer with interactive TUI, `du` flags (`-s`, `-d`, `-a`, `-h`, `-x`, `--apparent-size`), JSON & `ncdu` export/import:
  ```sh
  cdu -d 2 -h .
  cdu --no-tui --top 20 /opt/homebrew/Cellar
  ```

### Agentic Workflow Tools
- **`cyq`** — YAML 1.2 + TOML 1.0 + JSON query, multi-doc selection (`-d`), format conversion (`-p`/`-o`), and atomic in-place edits (`-i`):
  ```sh
  cyq -r '.package.version' Cargo.toml
  cyq -i -d 0 '.spec.replicas = 5' deploy.yaml
  ```
- **`cflock`** — portable macOS + Linux `flock(2)` (`-x`, `-s`, `-n`, `-w`, `-E`, `-o`, `-c`) with automatic JSON holder metadata (`--status --json`):
  ```sh
  cflock -w 30 --label e2e-slot /tmp/e2e.lock ./run-e2e.sh
  cflock --status --json /tmp/e2e.lock
  ```
- **`csd`** — cross-OS parallel literal (SIMD) + regex (lazy PCRE2 JIT) search-and-replace with unified diff previews (`--dry-run`/`--diff`) and atomic `-i`:
  ```sh
  csd --dry-run -F 'old_api::' 'new_api::' -r src/
  csd -i 'fn\s+([a-z_]+)\(' 'pub fn ${1}(' src/*.rs
  ```
- **`cjsonl`** — zero-DOM streaming JSONL/NDJSON slicer (`-w`, `--since`/`--until`, `-f`, `--tsv`, `--head`/`--tail`, `-c`) and exact R-7 `p50`–`p999` `--stats` with `-g`:
  ```sh
  cjsonl -w 'level=error' -f ts,service,latency_ms --tail 20 app.jsonl
  cjsonl --stats latency_ms -g service --json bench.jsonl
  ```
- **`ctypos`** — millisecond `_typos.toml`-compatible parallel code-aware typo checker (`-w`, `--diff`, `--format brief|long|json`):
  ```sh
  ctypos .
  ctypos --write-changes docs/
  ```
- **`cwt`** — zero-subprocess parallel multi-worktree git (`HEAD`/`packed-refs`/index v2–v4) + `target/` disk scanner:
  ```sh
  cwt --size ~/projects
  cwt --json --dirty-only --worktrees .
  ```

### Streaming Text & Pipeline Tools
- **`csed`** — streaming `sed` (`-n`, `-e`, `-f`, `-E`/`-r`, `-i[SUFFIX]`, `-z`, full address/command/hold-space VM + SIMD fast paths for literal `s///g`, `y///`, `N,Mp`/`Nq`, `/lit/d`):
  ```sh
  csed 's/foo/bar/g' large.log
  csed -i.bak -E 's/([a-z]+)=([0-9]+)/\2:\1/' config.env
  ```
- **`csort`** — parallel radix + introsort `sort` (`-r`, `-n`, `-g`, `-h`, `-V`, `-f`, `-b`, `-d`, `-u`, `-s`, `-c`/`-C`, `-m`, `-t`, multi-`-k`, atomic `-o`, `-z`, `-S` external merge spill):
  ```sh
  csort -t $'\t' -k2,2 -k4,4nr metrics.tsv
  csort -u -o sorted.txt sorted.txt
  ```
- **`cuniq`** — SIMD streaming `uniq` (`-c`, `-d`, `-D`, `-u`, `-i`, `-f`, `-s`, `-w`, `-z`) plus `-U`/`--unsorted` order-preserving hash dedup and `--top N` frequency table:
  ```sh
  cuniq -c sorted.log
  cuniq --top 20 access.log
  ```
- **`cwc`** — memory-bandwidth SIMD + parallel `wc` (`-l`, `-w`, `-c`, `-m`, `-L`, `--files0-from`, `--total`, `-j`):
  ```sh
  cwc -lwc large.txt
  cwc -m -L docs/*.md
  ```

---

## Benchmarks (Apple Silicon, Clang `-O3 -flto=full`)

| Tool & Workload | `agentic` (C23) | Rival | Speedup / Memory |
|---|---:|---:|---|
| **`cjq`** 7 single-threaded JSON/NDJSON workloads | **1.3–7.2× faster** *(2.1 MiB)* | `bjq 0.1.2` / `jq` | Beats `bjq` 7/7 1T (up to **15×** MT) |
| **`cawk`** 220 MiB log + 57 MiB TSV (10 workloads) | **1.3–7.8× faster** *(2.0 MiB)* | `bawk 0.1.3` / `mawk` | Beats `bawk` 10/10 1T |
| **`cdu`** `/opt/homebrew/Cellar` (9.9 GiB, 185,618 inodes) | **2.3–7.9 MiB RSS** | `bdu 0.1.3` / GNU `du` | Beats `bdu` 5/5; **4.7–5.9×** faster than GNU `du` |
| **`cyq`** 4,000-doc k8s YAML query (1.4 MiB) | **7.1 ms** | Go `yq v4.54.1`: 80.7 ms | **11.3× faster** |
| **`cyq`** `Cargo.toml` `.package.name` | **1.3 ms** *(1.6 MiB)* | Go `yq v4.54.1`: 5.1 ms *(15.1 MiB)* | **3.8× faster, 9.5× less RAM** |
| **`csd`** 63 MiB no-match scan / 1.2M replacements | **15.2 ms / 47.8 ms** | — | **4.3 GB/s** scan / **1.4 GB/s** replace |
| **`cjsonl`** 250 MiB NDJSON `-w level=error -c` / `--stats` | **8.6 ms / 34.9 ms** *(4.8 MiB)* | — | **30.5 GB/s** filter / **7.5 GB/s** exact `p50`–`p999` |
| **`ctypos`** 2,000 C source files | **17.3 ms** *(2.3 MiB)* | Rust `typos-cli 1.53.0`: 35.2 ms *(19.8 MiB)* | **2.03× faster, 8.5× less RAM** |
| **`cwt`** 45 linked worktrees (4,500 files, `--json`) | **8.4 ms** *(2.5 MiB)* | Serial `git` loop: 787.6 ms | **~94× faster** |
| **`csed`** 50 MiB `s/foo/bar/g` / `/needle/d` / `-n 1000,2000p` | **24.1 / 11.6 / 4.2 ms** | BSD `sed`: 305.4 / 480.0 / 83.5 ms | **12.7× / 41.3× / 19.8× faster** |
| **`csort`** 500k-line TSV (30 MiB) default / `-k4,4n` / multi-`-k` | **49.3 / 37.2 / 69.3 ms** | macOS `sort`: 230.0 / 247.6 / 334.5 ms | **4.7× / 6.7× / 4.8× faster** |
| **`cuniq`** 100 MiB sorted dedup / `-c` / `--top 20` | **20.7 / 25.2 / 198.5 ms** | GNU `uniq` 9.12: 232.5 / 603.5 / 1,884 ms | **11.2× / 23.9× / 9.5× faster** (**37–40×** vs BSD) |
| **`cwc`** 200 MiB `-lwc` / `-w` / `-m` / `-L` | **12.5 / 11.1 / 10.9 / 12.0 ms** | GNU `wc`: 316 / 299 / 290 / 279 ms | **25.2× / 27.0× / 26.8× / 23.3× faster** (**62.7×** vs BSD `-m`) |

---

## Building

Requires CMake 3.25+, Ninja (or Make), and a C23 compiler (Clang 18+ or GCC 14+). `libpcre2-8` is optional (loaded lazily via `dlopen`, with POSIX fallback; statically linked on Alpine `musl`).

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

MIT — see [LICENSE](LICENSE).
