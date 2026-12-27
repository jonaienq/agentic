# agentic tools

15 native, zero-runtime-dependency **C23** CLI tools in **2.82 MiB combined** (2-stage PGO + LTO, runtime `x86_64` SSE2/AVX2/AVX-512BW & ARM64 NEON dispatch).

## Install

```sh
brew install jonaienq/tap/agentic
```

Or without Homebrew (macOS arm64 & Linux `x86_64`/`aarch64` static `musl`, SHA-256 verified):

```sh
curl -fsSL https://raw.githubusercontent.com/jonaienq/agentic/main/install.sh | sh
# Subset: TOOLS="cfd crg cjq cawk cdu" curl -fsSL https://raw.githubusercontent.com/jonaienq/agentic/main/install.sh | sh
```

## Tools & Benchmarks

| Tool | What it does | Size | Benchmark (`agentic` vs alternative) |
|---|---|---:|---|
| **`cfd`** | Finds files and directories in parallel while respecting `.gitignore`, `.jj`, sorting, and ctime filters. | 168 KiB | **10.2 ms · 2.9 MiB** (7.6k files) vs `fd 10.5.2` 15.7 ms · 12.1 MiB (**1.54×**, **4.2×** less RAM) |
| **`crg`** | Searches files with SIMD regex/literal engines, `--and`, `--cache` trigrams, and built-in gzip/zstd search. | 296 KiB | **71.4 ms · 9.4 MiB** vs `rg 16.0.0` 87.4 ms (**1.22×**; **14.7×** on `-P`; **16–24 ms** w/ `--cache`; **1.66×** Linux `io_uring`) |
| **`cjq`** | Queries and transforms JSON, JSONL, and JSONC with 8.4 GB/s Stage-1 SIMD, `--stream`, and atomic `-i`. | 458 KiB | **8.0 ms · 8.8 MiB** (106 MiB NDJSON) vs `jaq` 994 ms (**124×**) & `jq` 1,119 ms (**139×**); `--stream` **55–145×** vs `jq` |
| **`cawk`** | Executes AWK programs on a C23 bytecode VM with native RFC-4180 `--csv` and `systime`/`mktime`/`strftime`. | 489 KiB | **4.4 ms · 2.6 MiB** (55 MiB TSV) vs `bawk` 31.3 ms (**7.1×**) & `mawk 1.3.4` 89.2 ms (**20.3×**) |
| **`cdu`** | Measures disk usage in parallel with APFS/Linux `--shared-blocks` clone dedup, TUI trash, and ncdu export. | 166 KiB | **157.7 ms · 3.8 MiB** (185k inodes) vs `bdu` 194.3 ms (**1.23×**) & `dust 1.2.8` 274.6 ms · 72.7 MiB (**1.74×**, **19.2×** less RAM) |
| **`cyq`** | Queries, converts, and edits YAML 1.2, TOML 1.0, and JSON with comment-preserving `-i`, `-I`, and `--arg`. | 245 KiB | **2.2 ms** (4k-doc YAML) / **7.0 ms** (60k-doc) vs Go `yq v4.54.1` 63.2 ms (**28.8×**, **10.4×** less RAM) |
| **`cflock`** | Provides portable macOS/Linux `flock(2)` and `--fcntl` locking with `--fd`, fractional timeouts, and JSON status. | 51 KiB | **~1 ms · 1.2 MiB** (zero-alloc `--no-meta` fast path; portable across macOS & Linux) |
| **`csd`** | Runs streaming and 4-worker SIMD search-and-replace with repeatable `-e`, `\U`/`\L` modifiers, and `--backup`. | 117 KiB | **5.1–9.7 ms · 2.7–5.1 MiB** (45.6 MiB) vs Rust `sd 1.0.0` 4,567 ms (**470–895×**) |
| **`cjsonl`** | Filters, exports `--csv`, infers `--schema`, and computes exact `p50`–`p999` on raw/gzip/zstd JSONL without a DOM. | 198 KiB | **6.6 ms** (`-c`, **16 GB/s**) & **11.5 ms** (`--stats`) on 106 MiB NDJSON vs `rg -c` 35.7 ms & `jaq` 905.6 ms |
| **`ctypos`** | Scans codebases for typos in parallel with `_typos.toml`, inline ignore directives, and SARIF 2.1.0 output. | 166 KiB | **14.6 ms · 2.1 MiB** (2,000 C files) vs Rust `typos-cli 1.53.0` 43.4 ms · 20.7 MiB (**2.9×**, **9.9×** less RAM) |
| **`cwt`** | Scans git worktrees, exact `↑N ↓M` counts, submodules, and `.jj` workspaces directly from disk with zero `git` spawns. | 116 KiB | **5.8 ms** (3k files) / **14.5 ms** (45 worktrees) vs `git status --porcelain` loop 143–1,000+ ms |
| **`csed`** | Runs streaming and 4-worker `sed` scripts with SIMD fast paths, `--sandbox`, and `-s` separate-file mode. | 132 KiB | **7.8–11.8 ms · 3.7–5.8 MiB** (45.6 MiB) vs GNU `gsed 4.10` 161–400 ms (**14–34×**) |
| **`csort`** | Sorts large files with in-place parallel MSD radix sort, `--header`, `-M`, `-R`, and `--files0-from`. | 133 KiB | **20.5 ms · 74.6 MiB** (1M-line 55 MiB TSV) vs GNU `gsort 9.12` 416.0 ms · 178 MiB (**20.3×**, **2.4×** less RAM) |
| **`cuniq`** | Deduplicates and counts lines via lock-free SIMD `pread` with `--group`, `-U`, and `--top N`. | 84 KiB | **12.8 ms · 4.0 MiB** (45.6 MiB to disk) vs GNU `guniq 9.12` 431.3 ms (**33.6×**; faster than `/bin/cat` at 15.0 ms) |
| **`cwc`** | Counts lines, words, bytes, and UTF-8 chars with parallel L2-pread SIMD and `--json` output. | 67 KiB | **5.7 ms · 7.8 MiB** (200 MiB) vs GNU `gwc 9.12` 224.6 ms (**39.4×**; **53.8×** on `-w`) |

*Sizes are stripped macOS arm64 2-stage PGO + LTO binaries (`libSystem.B.dylib` only). Benchmarks measured with `hyperfine 2.0` on Apple M5 Pro (warm page cache, stdout redirected to a real file, verified output parity).*

---

<details>
<summary>Full benchmark commands &amp; comparisons (all 15 tools)</summary>

| Tool | Command / Workload | `agentic` (Wall · Peak RSS) | Alternatives (Wall · Peak RSS) | Advantage |
|---|---|---:|---:|---|
| **`cfd`** | `cfd -t f . <repo>` (7,572 files) | **10.2 ms · 2.9 MiB** | `fd 10.5.2`: 15.7 ms · 12.1 MiB · `bgrep --files`: 12.9 ms · 6.0 MiB | **1.54×** faster & **4.2×** less RAM vs `fd` |
| **`cfd`** | `cfd . /opt/homebrew/Cellar` (185k inodes) | **144.5 ms · 3.1 MiB** | `fd 10.5.2`: 181.3 ms · 19.9 MiB · `bfd`: 190.0 ms · 9.2 MiB | **1.25×** faster & **6.4×** less RAM vs `fd` |
| **`crg`** | `crg 'fn \|struct \|enum ' <repo>` (7,572 files) | **71.4 ms · 9.4 MiB** | `bgrep 0.1.7`: 81.1 ms · 10.0 MiB · `rg 16.0.0`: 87.4 ms · 10.2 MiB · `git grep`: 391.3 ms · 69.8 MiB | **1.14×** vs `bgrep`, **1.22×** vs `rg`, **5.1×** vs `git grep` |
| **`crg`** | `crg -j1 'fn ' <45.6 MiB file>` | **10.1 ms · 2.0 MiB** | `bgrep 0.1.7 -j1`: 10.5 ms · 3.6 MiB · `rg 16.0.0 -j1`: 11.6 ms · 5.1 MiB | **1.15×** faster & **2.5×** less RAM vs `rg` |
| **`crg`** | `crg -c 'alignedAlloc\|allocSentinel\|dupeZ\|remap' <115 MiB file>` | **5.7 ms · 4.8 MiB** | `bgrep 0.1.7`: 11.5 ms · `rg 16.0.0`: 27.4 ms · `ugrep 7.8.5`: 42.5 ms · `ZiGrep 0.7.0`: 67.6 ms | **2.0×** vs `bgrep`, **4.8×** vs `rg`, **7.4×** vs `ugrep` |
| **`cjq`** | `cjq -r '.service' <106 MiB NDJSON>` | **8.0 ms · 8.8 MiB** | `bjq`: 71.9 ms · `jaq 3.2.0`: 994 ms · 94 MiB · `jq 1.8.2`: 1,119 ms | **124×** vs `jaq`, **139×** vs `jq`, **8.9×** vs `bjq` |
| **`cjq`** | `cjq '[.items[] \| select(.ms>40) \| .service] \| length' <31 MiB JSON>` | **11.9 ms · 33.0 MiB** | `cjq 0.3.5`: 56.3 ms · 158.7 MiB · `jq 1.8.2`: >900 ms | **4.75×** faster & **4.8×** less RAM |
| **`cjq`** | `cjq --stream -c 'select(length==2) \| .[1]' <45.6 MiB JSONL>` | **47–124 ms · 2.0 MiB** | `jq 1.8.2 --stream`: 6,836 ms · 2.9 MiB | **55–145×** faster & **1.4×** less RAM |
| **`cawk`** | `cawk -F'\t' '{s+=$4} END{print s}' <55 MiB TSV>` | **4.4 ms · 2.6 MiB** | `bawk`: 31.3 ms · `mawk 1.3.4`: 89.2 ms | **7.1×** vs `bawk`, **20.3×** vs `mawk` |
| **`cdu`** | `cdu --no-tui -d 2 /opt/homebrew/Cellar` (185k inodes) | **157.7 ms · 3.8 MiB** | `bdu`: 194.3 ms · `dust 1.2.8`: 274.6 ms · 72.7 MiB · `gdu 9.12`: 624.8 ms | **1.23×** vs `bdu`, **1.74×** & **19.2×** less RAM vs `dust` |
| **`cyq`** | `cyq '.metadata.name' <4k / 60k-doc k8s YAML>` | **2.2 ms / 7.0 ms** | Go `yq v4.54.1`: 63.2 ms · 21.8 MiB (4k-doc) | **28.8×** faster & **10.4×** less RAM |
| **`cyq`** | `cyq -o json '.' <11.4 MiB YAML / 12 MiB TOML>` | **34.4 ms / 22.3 ms** | `cyq 0.3.5`: 63.6 ms / 48.0 ms (74–85 MiB) | **1.85–2.15×** faster & **34–47%** less RAM |
| **`cflock`** | `cflock --no-meta /tmp/lock -- true` | **~1 ms · 1.2 MiB** | portable macOS/Linux `flock(2)` / `fcntl` | zero-alloc fast path, fractional `--timeout`, `--status --json` |
| **`csd`** | `csd -F 'fn ' 'func ' <45.6 MiB file>` (stdout) | **5.1–9.7 ms · 2.7–5.1 MiB** | Rust `sd 1.0.0 -F`: 4,567 ms · 2.6 MiB | **470–895×** faster |
| **`cjsonl`** | `cjsonl -c -w 'status>=500'` / `--stats ms` `<106 MiB NDJSON>` | **6.6 ms / 11.5 ms** | `rg -c`: 35.7 ms · `jaq 3.2.0`: 905.6 ms · 158 MiB | **16 GB/s** (`-c`), **19–25×** less RSS on slices |
| **`ctypos`** | `ctypos <2,000 C files>` | **14.6 ms · 2.1 MiB** | Rust `typos-cli 1.53.0`: 43.4 ms · 20.7 MiB | **2.9×** faster & **9.9×** less RAM (**1.28×** Linux `io_uring`) |
| **`cwt`** | `cwt -u --json` (3,000f repo / 45 linked worktrees) | **5.8 ms / 14.5 ms · 2.9 MiB** | `git 2.56.0 status --porcelain` loop: 143–1,000+ ms | **2.22–2.95×** faster vs `v0.3.5` |
| **`csed`** | `csed 's/fn /func /g' <45.6 MiB file>` | **7.8–11.8 ms · 3.7–5.8 MiB** | GNU `gsed 4.10`: 161–400 ms · BSD `sed`: 363–765 ms | **14–34×** vs GNU `sed`, **31–65×** vs BSD `sed` |
| **`csort`** | `csort -t$'\t' -k2,2 -k4,4nr <55 MiB 1M-line TSV>` | **20.5 ms · 74.6 MiB** | GNU `gsort 9.12`: 416.0 ms · 178 MiB | **20.3×** faster & **2.4×** less RAM |
| **`cuniq`** | `cuniq <45.6 MiB file>` (to disk) | **6.5 ms (`-N`) / 12.8 ms · 4.0 MiB** | GNU `guniq 9.12`: 431.3 ms · BSD `uniq`: 554.9 ms · `/bin/cat`: 15.0 ms | **33.6×** vs GNU `uniq`, faster than `/bin/cat` |
| **`cwc`** | `cwc -lwc <200 MiB file>` | **5.7 ms · 7.8 MiB** | GNU `gwc 9.12`: 224.6 ms | **39.4×** faster (**53.8×** on `-w`, **51.6×** on `-m`) |

</details>

<details>
<summary>Deep dive: <code>crg</code> vs <code>rg</code>, <code>bgrep</code>, <code>ugrep</code>, <code>git grep</code> &amp; indexed searchers</summary>

#### Unindexed drop-in searchers (`anomalyco/blood`, 7,572 files + 45.6 MiB single file)

| Workload | Exact Pattern / Flags | **`crg`** (0.29 MB) | `bgrep 0.1.7` (2.73 MB) | `rg 16.0.0` (6.59 MB) | Other Rivals |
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
| Backreference (45.6 MiB) | `-P '\b([a-z]{4,})\b.*\b\1\b'` | **36.7 ms · 6.8 MiB** | 223.9–225.9 ms · 7.0 MiB | 538.1 ms · 5.5 MiB | `ugrep -P`: 583.8 ms · 4.0 MiB |
| Single-thread `-j1` (45.6 MiB) | `-j1 'fn '` | **10.1 ms · 2.0 MiB** | 10.5 ms · 3.6 MiB | 11.6 ms · 5.1 MiB | — |

On Linux (`aarch64`, `/usr/include` 21,065 files), `crg` uses zero-dependency raw **`io_uring`** (`IORING_OP_OPENAT` + `READ` + `CLOSE` batching, with automatic fallback) for **19.0 ms vs 31.6 ms (1.66× faster)**.

#### Pre-indexed trigram / sparse n-gram searchers (18,585 files, ~200 MiB)

Opt-in `crg --cache` (`CRG_CACHE=1`) builds a memory-mapped 24-bit lowercase trigram index (`CRGIDX01`) and validates live file freshness via `getattrlistbulk`/`fstatat`:

| Tool | Architecture | Index Build | Index Disk | Rare Literal | 3-Way Alt | Regex | Query RSS | Break-Even |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`crg` (default)** | Unindexed C23 SIMD | **0 s** | **0 B** | 168.2 ms | 176.8 ms | 179.9 ms | **13.7 MiB** | — |
| **`crg --cache`** | C23 mmap trigram + live stat | **0.52 s** | **21.7 MiB** | **16.0 ms** | **26.9 ms** | **24.6 ms** | **~18 MiB** | **~4 queries** |
| **`rg 16.0.0`** | Unindexed Rust | 0 s | 0 B | 168.9 ms | 194.2 ms | 181.4 ms | 9.0 MiB | — |
| **`frg 0.3.0`** | Rust sparse n-gram | 45.3 s | 344 MiB | 15.2 ms | 30.1 ms | 19.9 ms | 86.5 MiB | ~296 queries |
| **`fgr 0.5.0`** | Rust sparse n-gram + Roaring | 8.7 s | 414 MiB | 15.5 ms | 31.3 ms | 18.4 ms | 18.3 MiB | ~57 queries |
| **`xg 0.9.0`** | Rust trigram index | 0.67 s | 55 MiB | 29.1 ms | 35.7 ms | 34.2 ms | 65–80 MiB | ~5 queries |

</details>

<details>
<summary>Bounded-memory streaming audit (45.6 MiB file)</summary>

Every streaming tool processes arbitrarily large files in bounded 256 KiB chunks or bounded lock-free `pread()` rings (no full-file `mmap()` or unbounded match buffering):

| Tool | Command (45.6 MiB file) | Peak RSS |
|---|---|---:|
| **`crg -j1`** | `crg -j1 'fn ' big.txt` | **2.00 MiB** |
| **`cjq --stream`** | `cjq --stream -c 'select(length==2) \| .[1]' big.jsonl` | **2.00 MiB** |
| **`cawk`** | `cawk '/fn /{c++} END{print c}' big.txt` | **2.62 MiB** |
| **`csd`** | `csd -F 'fn ' 'func ' big.txt` | **2.7–5.1 MiB** |
| **`csed`** | `csed 's/fn /func /g' big.txt` | **3.7–5.8 MiB** |
| **`cuniq`** | `cuniq big.txt` | **4.03 MiB** |
| **`cjsonl`** | `cjsonl -w 'status>=500' big.jsonl` | **4.06–5.55 MiB** |
| **`cwc`** | `cwc -lwc big.txt` | **5.83 MiB** |
| **`crg -P` (MT)** | `crg -P '\b([a-z]{4,})\b.*\b\1\b' big.txt` | **6.81 MiB** |

</details>

<details>
<summary>What's new in v0.4.0 (community wishlist features)</summary>

- **`cjq`**: Atomic symlink-safe `-i`/`--inplace`, `-q`/`--quiet`, `--jsonc` (comments + trailing commas), filenames in parse errors.
- **`cyq`**: `-I`/`--indent N`, `--arg`/`--argjson` variables, surgical comment & blank-line preservation on `-i` YAML edits.
- **`crg`**: `--and PATTERN` (with `--cache` trigram intersection), `--max-bytes SIZE`, `--in`/`--in0`, centered UTF-8 `--excerpt`, `-z`/`--search-zip` (embedded pure-C RFC-1952/1951 gzip/DEFLATE + lazy `dlopen` zstd with 256 MiB / 256× zip-bomb guard).
- **`cfd`**: `--sort <path|size|mtime>[:asc|desc]`, `--reverse`, `-v`/`--invert-match`, `--ctime`/`--changed-within-ctime`, `{.ext}`/`{/.ext}`, `.jj` ignore.
- **`cdu`**: `--shared-blocks` (APFS `F_LOG2PHYS_EXT` & Linux `FS_IOC_FIEMAP` clone dedup), TUI `t` atomic Move-to-Trash, standalone `--exclude-firmlinks`.
- **`cwt`**: Exact `↑N ↓M` ahead/behind counts, submodule HEAD-drift detection, `locked`/`prunable` worktrees, `.jj` workspace discovery.
- **`cjsonl`**: Regex predicates (`=~`, `!=~`, `!~=`), `--csv` export, `--schema` inference, `--distinct` + `--top N` + `--stats` nulls/missing, transparent `.gz`/`.zst` decompression.
- **`cawk`**: Native RFC-4180 `--csv` (multiline quoted fields & `getline`), `systime()`, `mktime()`, `strftime()`.
- **`ctypos`**: Inline ignore directives (`typos:ignore`, `typos:ignore-next-line`, `typos:off`/`on`, `spellchecker:disable`/`enable`), `.config/typos.toml`, `--format sarif`, `--stdin-filename`.
- **`csd` / `csed`**: `csd` repeatable `-e`, `\U`/`\L`/`\u`/`\l`/`\E` case modifiers, lazy symlink-safe `-b`/`--backup`; `csed` `--sandbox` and `-s`/`--separate`.
- **`csort` / `cuniq` / `cwc` / `cflock`**: `csort --header[=N]`, `-M`, `-R`, `--files0-from=F`; `cuniq --group`; `cwc --json`; `cflock --fcntl` & `--fd N`.

</details>

<details>
<summary>Security hardening &amp; upstream conformance (31 CTest suites, 88M+ fuzz execs)</summary>

All 15 tools are continuously verified across macOS (`release`, `portable-release`, `asan`) and Linux (GCC 15 + Clang `release`/`asan`/`tsan` + Alpine static `musl`) and hardened with **88M+** coverage-guided `libFuzzer` + ASan (`strict_string_checks=1`, `detect_stack_use_after_return=1`) + UBSan (`-fsanitize=bounds`, implicit integer truncation) + TSan + Clang Static Analyzer + `PROT_NONE` guard-page SIMD runs:

- **`cfd`**: `fd` & `find` parity + 54,780+ C unit checks
- **`crg`**: `ripgrep` flag/regex/ignore/streaming/`--cache`/`io_uring`/`-z` parity + C unit checks
- **`cjq`**: `jq.test` + `onig.test` + `base64.test` + Stage-1 SIMD, `--stream`, `--jsonc` & `-i` parity
- **`cawk`**: `onetrueawk` `t+p+tt` & `T.*` conformance + RFC-4180 CSV & time builtins
- **`cdu`**: `bdu` / GNU `du` / `ncdu` differential, APFS/Linux clone dedup & PTY TUI suite
- **`cyq`**: `toml-test` (TOML 1.0) + `yaml-test-suite` (YAML 1.2) + live `yq` differential checks
- **`cflock`**: `util-linux flock(1)` conformance + `fcntl`/`--fd` checks
- **`csd`**: `chmln/sd` test suite + multi-`-e`, case modifiers & live `sd` differential checks
- **`cjsonl`**: `jaq`/`jq` differential + exact R-7 quantiles, regex, schema, CSV & `.gz`/`.zst` checks
- **`ctypos`**: `crate-ci/typos` conformance + inline ignore, SARIF & live `typos` differential checks
- **`cwt`**: live `git status --porcelain` & `git worktree list` parity + submodules & `.jj` checks
- **`csed`**: GNU `sed` + POSIX `sed` conformance + `--sandbox`, `-s` & live `gsed` differential checks
- **`csort`**: GNU coreutils `sort` conformance + `--header`, `-M`, `-R`, `--files0-from` & live `gsort` parity
- **`cuniq`**: GNU coreutils `uniq` conformance + `--group` & live `guniq` parity
- **`cwc`**: GNU coreutils `wc` conformance + `--json` & live `gwc` parity

</details>

<details>
<summary>Building from source</summary>

Requires CMake 3.25+, Ninja (or Make), and a C23 compiler (Clang 18+ or GCC 14+). `libpcre2-8` is optional (lazy `dlopen` with POSIX fallback; statically linked on Alpine `musl`). Run from `tools/`:

```sh
cmake --preset release && cmake --build --preset release
ctest --test-dir build/release --output-on-failure

# Portable release (no -march=native; runtime x86_64 SSE2/AVX2/AVX-512BW dispatch)
cmake --preset portable-release && cmake --build --preset portable-release

# Two-stage Profile-Guided Optimization (Clang IR PGO or GCC PGO)
./scripts/pgo_build.sh build/pgo-release

# Sanitizers (ASan+UBSan and TSan)
cmake --preset asan && cmake --build --preset asan && ctest --test-dir build/asan --output-on-failure
cmake --preset tsan && cmake --build --preset tsan && ctest --test-dir build/tsan --output-on-failure

# Static musl Linux build (Alpine)
cmake -B build/static -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=gcc \
  -DAGENTIC_NATIVE_ARCH=OFF -DAGENTIC_STATIC=ON -DAGENTIC_ENABLE_LTO=ON
cmake --build build/static
```

</details>

## License

MIT — see [LICENSE](../LICENSE).
