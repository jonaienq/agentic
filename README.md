# agentic

A unified, zero-runtime-dependency **C23** CLI toolkit built to eliminate daily friction in multi-agent engineering workflows — **6 ultra-fast native binaries** in **~580 KiB combined** (stripped on macOS arm64):

| Tool | Purpose | Stripped Size (macOS arm64) | Key Benchmark |
|---|---|---:|---|
| **`cyq`** | YAML 1.2 + TOML 1.0 + JSON query, in-place edit (`-i`), and format conversion | **180 KiB** | **11.3× faster** than Go `yq v4.54.1` (7.1 vs 80.7 ms on 4k-doc k8s YAML; **9.5× less RAM** on `Cargo.toml`) |
| **`cflock`** | Portable macOS + Linux `flock(2)` with fractional `--timeout` and JSON holder metadata (`--status`) | **34 KiB** | Fits in **1×16 KiB** Apple Silicon page; kernel-released on `SIGKILL` (zero stale locks) |
| **`csd`** | Cross-OS parallel literal (SIMD) + regex (lazy PCRE2 JIT) search-and-replace with `--dry-run`/`--diff` | **83 KiB** | **4.3 GB/s** SIMD scan / **1.4 GB/s** for 1.2M replacements; atomic `-i` (zero `BSD sed -i ''` vs `GNU sed` footguns) |
| **`cjsonl`** | Streaming zero-DOM JSONL/NDJSON slicer, timestamp/predicate filter, and exact `p50`–`p999` stats | **84 KiB** | **30.5 GB/s** filter/count (8.6 ms on 250 MiB NDJSON, 4.8 MiB RSS); **7.5 GB/s** exact `p50`–`p999` across 1.34M samples |
| **`ctypos`** | Millisecond `_typos.toml`-compatible parallel code-aware typo checker (`-w`, `--diff`, `--format json`) | **132 KiB** | **2.03× faster** and **8.5× less RAM** than Rust `typos-cli 1.53.0` (17.3 ms / 2.3 MiB vs 35.2 ms / 19.8 MiB) |
| **`cwt`** | Zero-subprocess parallel multi-worktree git (`HEAD`/`packed-refs`/index v2–v4) + `target/` disk scanner | **67 KiB** | **~94× faster** than serial `git` across 45 linked worktrees (**8.4 ms**, 2.5 MiB RSS vs 787.6 ms) |

---

## Install

**Homebrew (macOS & Linux — installs all 6 binaries):**
```sh
brew install jonaienq/tap/agentic
```

**Quick install (macOS arm64 & Linux x86_64 / arm64 static musl):**
```sh
curl -fsSL https://raw.githubusercontent.com/jonaienq/agentic/main/install.sh | sh

# Or install a subset:
TOOLS="cyq cflock csd" curl -fsSL https://raw.githubusercontent.com/jonaienq/agentic/main/install.sh | sh
```

---

## Tools & Usage

### 1. `cyq` — YAML 1.2 + TOML 1.0 + JSON Query, Edit & Convert
- Auto-detects format by extension (`.yaml`/`.yml`/`.toml`/`.json`) or stdin sniffing; override with `-p`/`-o`.
- Supports multi-doc YAML (`-d N`, `-s`), anchors/aliases/`<<` merge keys, literal/folded block scalars, full TOML 1.0 (`[table]`, `[[aot]]`, dotted keys, inline tables, RFC 3339 timestamps), jq-style paths/filters/constructors, and atomic in-place mutations (`-i` with `=`/`+=`/`|=`/`del(...)`).

```sh
cyq -r '.package.version' Cargo.toml
cyq -d 1 -r '.metadata.name' k8s/manifests.yaml
cyq -o json -c '.dependencies' Cargo.toml
cyq -i -d 0 '.spec.replicas = 5' deploy.yaml
```

### 2. `cflock` — Portable macOS + Linux File Locking
- Brings `util-linux flock(1)` semantics (`-x`, `-s`, `-u`, `-n`, `-w`/`--timeout`, `-E`, `-o`, `-F`, `-c`) to both macOS and Linux using kernel `flock(2)` + `CLOCK_MONOTONIC` non-polling timeout alarms.
- Automatically records JSON holder metadata (`pid`, `ppid`, `uid`, `since`, `label`, `cmd`) in exclusive lockfiles (disable with `--no-meta`) and supports non-destructive `--status [--json]` inspection.

```sh
cflock -w 30 --label e2e-slot /tmp/e2e.lock ./run-e2e.sh
cflock --status --json /tmp/e2e.lock
cflock -n -E 42 /tmp/bench.lock -c 'cargo bench'
```

### 3. `csd` — Cross-OS Search-and-Replace with Unified Diff Preview
- Pure SIMD literal engine (`-F` or auto-detected literals — zero `dlopen`) + lazy `dlopen` PCRE2 JIT (with POSIX fallback), capture groups (`$1`, `${1}`, `${name}`, `$0`/`$&`, `$$`), atomic temp-file + `rename` preserving file permissions, parallel `-r -j N` directory walks skipping `.git/` and binary files, and bounded Myers unified diff previews (`--dry-run` / `--diff`).

```sh
csd --dry-run -F 'old_crate::' 'new_crate::' -r src/
csd -i 'fn\s+([a-z_]+)\(' 'pub fn ${1}(' src/*.rs
echo 'item_42' | csd '([a-z]+)_([0-9]+)' '${2}:${1}'
```

### 4. `cjsonl` — Streaming JSONL/NDJSON Slicer & Exact Percentiles
- Zero-DOM compiled field-trie extractor over 256 KiB streaming `read()` / multi-threaded `pread()` chunks (`>= 4 MiB`).
- Supports repeatable `-w`/`--where` predicates (`=`, `!=`, `>`, `>=`, `<`, `<=`, `~`, `!~`, `?`), `--since`/`--until` ISO-8601 & Unix epoch timestamp filtering, `-f` projection (JSON / `--tsv` / `-r`), `--head`/`--tail` (O(N) ring buffer), `-c`, and exact R-7 `p50`/`p90`/`p95`/`p99`/`p999` `--stats` with `-g`/`--group-by`.

```sh
cjsonl -w 'level=error' -f ts,service,metrics.latency_ms --tail 20 app.jsonl
cjsonl --stats metrics.latency_ms -g service --json bench.jsonl
cjsonl --since 2026-04-12T10:00:00Z -w 'status>=500' -c access.jsonl
```

### 5. `ctypos` — Millisecond `_typos.toml`-Compatible Typo Checker
- Built-in 2,059-entry zero-false-positive code/English typo table with an L1d-resident 2 KiB Bloom filter and 8192-slot open-addressed hash table.
- Parses `_typos.toml` / `typos.toml` / `.typos.toml` (`[files] extend-exclude`, `[default] extend-ignore-re`, `[default.extend-identifiers]`, `[default.extend-words]`), splits `camelCase`/`PascalCase`/`snake_case`/`kebab-case`, skips binaries/URLs/hex/UUIDs/base64/minified lines, respects `.gitignore`, and supports `--write-changes`, `--diff`, and `--format long|brief|json`.

```sh
ctypos .
ctypos --format json src/
ctypos --write-changes docs/
```

### 6. `cwt` — Parallel Multi-Worktree Git & Disk Scanner
- Discovers git worktrees via `<common_dir>/worktrees/*/gitdir` or directory scan (`--glob`), parsing `.git`, `HEAD`, loose refs, `packed-refs`, and Git index **v2 / v3 / v4** directly in C with **zero `git` subprocesses**.
- Reports branch, short SHA, active state (`normal`/`merge`/`rebase`/`cherry-pick`), modified/deleted tracked counts, optional `--untracked`, `--ahead-behind`, and fast parallel `target/` or full disk usage (`--size` / `--full-size`) via `getattrlistbulk` (macOS) / `getdents64`+`statx` (Linux).

```sh
cwt --size ~/projects
cwt --json --dirty-only --worktrees .
```

---

## Benchmarks (Apple Silicon, Clang 23 `-O3 -flto=full`)

| Tool & Workload | `agentic` (C23) | Rival | Speedup / Memory |
|---|---:|---:|---|
| **`cyq`** 4,000-doc k8s YAML query (1.4 MiB) | **7.1 ms** | Go `yq v4.54.1`: 80.7 ms | **11.3× faster** |
| **`cyq`** `Cargo.toml` `.package.name` | **1.3 ms** *(1.6 MiB)* | Go `yq v4.54.1`: 5.1 ms *(15.1 MiB)* | **3.8× faster, 9.5× less RAM** |
| **`csd`** 63 MiB no-match SIMD scan | **15.2 ms** | — | **4.3 GB/s** |
| **`csd`** 63 MiB, 1.2M literal replacements | **47.8 ms** | — | **1.4 GB/s** |
| **`cjsonl`** 250 MiB NDJSON `-w level=error -c` | **8.6 ms** *(4.8 MiB)* | — | **30.5 GB/s** |
| **`cjsonl`** 250 MiB NDJSON `--stats` (1.34M exact `p50`–`p999`) | **34.9 ms** | — | **7.5 GB/s** |
| **`ctypos`** 2,000 C source files | **17.3 ms** *(2.3 MiB)* | Rust `typos-cli 1.53.0`: 35.2 ms *(19.8 MiB)* | **2.03× faster, 8.5× less RAM** |
| **`cwt`** 45 linked worktrees (4,500 files, `--json`) | **8.4 ms** *(2.5 MiB)* | Serial `git` loop: 787.6 ms | **~94× faster** |

---

## Building

Requires CMake 3.25+, Ninja (or Make), and a C23 compiler (Clang 18+ or GCC 14+). `libpcre2-8` is optional (loaded lazily via `dlopen` by `csd` and `ctypos`, with POSIX fallback).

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
