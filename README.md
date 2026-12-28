# agentic

Fast C23 CLI tools, agent roles, workflows, Pi extensions, and working rules for coding agents.

| Part | What it is |
|---|---|
| [`tools/`](tools/README.md) | 15 zero-dependency C23 CLI tools (**2.82 MiB** combined). |
| [`roles/`](roles/README.md) | Agent roles for Pi and Claude Code (UI designer and UI critic). |
| [`workflows/`](workflows/README.md) | Pi workflows, including `/design-ui` with enforced visual review. |
| [`extensions/`](extensions/README.md) | Pi extensions, including `/fork-tab` to copy a session into a new Herdr tab. |
| [`AGENTS.md`](AGENTS.md) | Generic working rules for coding agents. |

## Install

```sh
brew install jonaienq/tap/agentic
```

Or without Homebrew (macOS arm64 & Linux `x86_64`/`aarch64` static `musl`):

```sh
curl -fsSL https://raw.githubusercontent.com/jonaienq/agentic/main/install.sh | sh
```

<details>
<summary>Install roles, workflows &amp; AGENTS.md</summary>

```sh
# Roles (Pi or Claude Code)
git clone https://github.com/jonaienq/agentic && cd agentic
roles/install.sh pi             # or: roles/install.sh claude-code

# Copy AGENTS.md into the current directory
curl -fsSL https://raw.githubusercontent.com/jonaienq/agentic/main/AGENTS.md -o AGENTS.md
```

For the `/design-ui` workflow, see [`workflows/README.md`](workflows/README.md#install).

</details>

## Tools & Benchmarks

| Tool | What it does | Benchmark (`agentic` vs alternative) |
|---|---|---|
| **`cfd`** | Finds files and directories in parallel while respecting `.gitignore`, `.jj`, and custom filters. | **10.2 ms · 2.9 MiB** vs `fd 10.5.2` 15.7 ms · 12.1 MiB (**1.54×** faster, **4.2×** less RAM) |
| **`crg`** | Searches files with SIMD regex/literal matching, optional trigram cache, and built-in gzip/zstd decompression. | **53.7 ms · 5.7 MiB** (`'fn '`, 7.6k files) vs `rg 16.0.0` 73.6 ms · 9.9 MiB (**1.37×**, **1.7×** less RAM) & `bgrep 0.1.9` 75.4 ms · 14.4 MiB (**1.40×**, **2.5×** less RAM); **14.7×** on `-P`; **16–24 ms** w/ `--cache`; **1.66×** Linux `io_uring` |
| **`cjq`** | Queries and transforms JSON, JSONL, and JSONC with SIMD parsing, streaming mode, and atomic in-place edits. | **8.0 ms · 8.8 MiB** on 106 MiB NDJSON vs `jaq 3.2.0` 994 ms (**124×**) & `jq 1.8.2` 1,119 ms (**139×**); `--stream` **55–145×** vs `jq` |
| **`cawk`** | Runs AWK programs on a C23 bytecode VM with native RFC-4180 `--csv` and time builtins. | **4.4 ms · 2.6 MiB** on 55 MiB TSV vs `bawk` 31.3 ms (**7.1×**) & `mawk 1.3.4` 89.2 ms (**20.3×**) |
| **`cdu`** | Measures disk usage in parallel with APFS/Linux clone dedup, an interactive TUI, and ncdu JSON export. | **157.7 ms · 3.8 MiB** on 185k inodes vs `bdu` 194.3 ms (**1.23×**) & `dust 1.2.8` 274.6 ms · 72.7 MiB (**1.74×**, **19.2×** less RAM) |
| **`cyq`** | Queries, converts, and edits YAML 1.2, TOML 1.0, and JSON while preserving YAML comments in-place. | **2.2 ms** (4k-doc YAML) vs Go `yq v4.54.1` 63.2 ms (**28.8×** faster, **10.4×** less RAM) |
| **`cflock`** | Provides portable macOS/Linux `flock(2)` and `fcntl` file locking with fractional timeouts and JSON status. | **~1 ms · 1.2 MiB** (zero-alloc `--no-meta` fast path; fills missing macOS `flock`) |
| **`csd`** | Performs streaming and multi-threaded search-and-replace across files with case modifiers and backups. | **5.1–9.7 ms · 2.7–5.1 MiB** on 45.6 MiB vs Rust `sd 1.0.0` 4,567 ms (**470–895×** faster) |
| **`cjsonl`** | Slices, filters, infers schemas, and computes exact `p50`–`p999` stats on raw or compressed JSONL without a DOM. | **6.6 ms** (`-c`, **16 GB/s**) & **11.5 ms** (`--stats`) on 106 MiB NDJSON vs `rg -c` 35.7 ms & `jaq` 905.6 ms |
| **`ctypos`** | Checks source trees for spelling mistakes in parallel with `_typos.toml`, inline ignores, and SARIF output. | **14.6 ms · 2.1 MiB** on 2,000 C files vs Rust `typos-cli 1.53.0` 43.4 ms · 20.7 MiB (**2.9×** faster, **9.9×** less RAM) |
| **`cwt`** | Inspects git worktrees, ahead/behind counts, submodules, and `.jj` workspaces without spawning `git`. | **5.8 ms** (3k-file repo) / **14.5 ms** (45 worktrees) vs `git status --porcelain` loop 143–1,000+ ms |
| **`csed`** | Executes streaming and parallel `sed` scripts with SIMD fast paths, `--sandbox`, and `-s` multi-file mode. | **7.8–11.8 ms · 3.7–5.8 MiB** on 45.6 MiB vs GNU `gsed 4.10` 161–400 ms (**14–34×** faster) |
| **`csort`** | Sorts large files using in-place parallel MSD radix sort with `--header`, `-M`, `-R`, and `--files0-from`. | **20.5 ms · 74.6 MiB** on 1M-line 55 MiB TSV vs GNU `gsort 9.12` 416.0 ms · 178 MiB (**20.3×** faster, **2.4×** less RAM) |
| **`cuniq`** | Deduplicates and counts lines with lock-free SIMD `pread`, `--group`, `-U`, and `--top N`. | **12.8 ms · 4.0 MiB** on 45.6 MiB vs GNU `guniq 9.12` 431.3 ms (**33.6×** faster; faster than `/bin/cat` at 15.0 ms) |
| **`cwc`** | Counts lines, words, bytes, and UTF-8 characters in parallel with SIMD and `--json` output. | **5.7 ms · 7.8 MiB** on 200 MiB vs GNU `gwc 9.12` 224.6 ms (**39.4×** faster; **53.8×** on `-w`) |

<details>
<summary>Benchmark details &amp; architecture</summary>

- **Environment:** `hyperfine 2.0` on Apple M5 Pro (macOS arm64, warm page cache, stdout written to a real file, verified output parity).
- **Build:** 15 C23 binaries (**2.82 MiB** combined stripped), 2-stage PGO + LTO, runtime `x86_64` SSE2/AVX2/AVX-512BW and ARM64 NEON dispatch across 11 SIMD tools, zero non-system dependencies (static `musl` on Linux).
- **Verification:** **88M+** `libFuzzer` + ASan + UBSan + TSan executions and **31 CTest** unit, integration, and upstream parity suites.
- Full 15-tool matrix, exact commands, `crg` deep-dive tables, and build instructions live in [`tools/README.md`](tools/README.md).

</details>

## Contributing & License

Commits follow [Conventional Commits](CONTRIBUTING.md). Licensed under MIT — see [LICENSE](LICENSE).
