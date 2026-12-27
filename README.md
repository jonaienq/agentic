# agentic

Everything for working with coding agents, in one repository.

| Part | What it is |
|---|---|
| [`tools/`](tools/README.md) | 15 fast command-line tools in C23, for search, JSON, YAML, text and disk work. |
| [`roles/`](roles/README.md) | Agent roles for Pi and Claude Code. The first two are a UI designer and a UI critic. |
| [`workflows/`](workflows/README.md) | Workflows for Pi. The first one, `/design-ui`, designs a screen with enforced screenshots, reviews and a critic. |
| [`AGENTS.md`](AGENTS.md) | Generic working rules for coding agents. Copy it into any project. |

## Install the tools

```sh
brew install jonaienq/tap/agentic
```

Or without Homebrew, on macOS arm64 and Linux:

```sh
curl -fsSL https://raw.githubusercontent.com/jonaienq/agentic/main/install.sh | sh
```

## Install the roles

```sh
git clone https://github.com/jonaienq/agentic && cd agentic
roles/install.sh pi             # or: roles/install.sh claude-code
```

## Install the workflow

It needs the roles and one Pi package. See the [workflow guide](workflows/README.md#install).

## Use the rules

This replaces any `AGENTS.md` in the current folder:

```sh
curl -fsSL https://raw.githubusercontent.com/jonaienq/agentic/main/AGENTS.md -o AGENTS.md
```

## Benchmarks (Highlights)

15 native C23 binaries (**2.61 MiB combined**, 2-stage PGO + LTO, runtime `x86_64` SSE2/AVX2/AVX-512BW & ARM64 NEON dispatch across 11 SIMD tools, zero non-system dependencies), measured with `hyperfine 2.0` on Apple M5 Pro (warm cache, stdout redirected to a real file, verified output parity). See [`tools/README.md`](tools/README.md#benchmarks) for the full 15-tool matrix, commands, and `crg` vs indexed/unindexed grep comparisons.

| Tool | Command / Workload | `agentic` (Wall · Peak RSS) | Alternative (Wall · Peak RSS) | Speedup / RAM |
|---|---|---:|---:|---|
| **`crg`** | `crg 'fn \|struct \|enum '` (7,572 files) | **71.4 ms · 9.4 MiB** | `bgrep 0.1.7`: 81.1 ms · 10.0 MiB · `rg 16.0.0`: 87.4 ms · 10.2 MiB | **1.14×** vs `bgrep`, **1.22×** vs `rg` (**1.66×** on Linux w/ `io_uring`) |
| **`crg`** | `crg --cache` (18.6k–20.3k files, 21.7 MiB index) | **16.0–24.4 ms · ~5–18 MiB** | `frg 0.3.0`: 344 MiB (45s build) · `xg 0.9.0`: 55 MiB (29–36 ms) | **9.2–10.5×** vs unindexed, **87×** faster index build vs `frg` |
| **`crg`** | `crg -j1 'fn '` (45.6 MiB file) | **10.1 ms · 2.0 MiB** | `bgrep 0.1.7 -j1`: 10.5 ms · 3.6 MiB · `rg 16.0.0 -j1`: 11.6 ms · 5.1 MiB | **1.8×** less RAM vs `bgrep`, **2.5×** less vs `rg` |
| **`crg`** | `crg -P '\b([a-z]{4,})\b.*\b\1\b'` (45.6 MiB) | **36.7 ms · 6.8 MiB** | `bgrep -P`: 225.9 ms · `rg -P`: 538.1 ms · `ugrep -P`: 583.8 ms | **6.1×** vs `bgrep`, **14.7×** vs `rg -P` (10× lower RSS) |
| **`cfd`** | `cfd -t f .` (7,572 files) | **10.2 ms · 2.9 MiB** | `fd 10.5.2`: 15.7 ms · 12.1 MiB · `bgrep --files`: 12.9 ms · 6.0 MiB | **1.54×** faster & **4.2×** less RAM vs `fd` |
| **`cjq`** | `cjq -r '.service'` (106 MiB NDJSON) | **8.0 ms · 8.8 MiB** | `bjq`: 71.9 ms · `jaq 3.2.0`: 994 ms · 94 MiB · `jq 1.8.2`: 1,119 ms | **124×** vs `jaq`, **139×** vs `jq`, **8.9×** vs `bjq` |
| **`cjq`** | `cjq '[.items[] \| select(.ms>40) \| .service] \| length'` (31 MiB JSON) | **11.9 ms · 33 MiB** | `cjq 0.3.5`: 56.3 ms · 159 MiB · `jq 1.8.2`: >900 ms | **4.75×** faster & **4.8×** less RAM (Stage-1 8.4 GB/s SIMD) |
| **`cjq`** | `cjq --stream -c 'select(length==2) \| .[1]'` (45.6 MiB) | **47–124 ms · 2.0 MiB** | `jq 1.8.2 --stream`: 6,836 ms · 2.9 MiB | **55–145×** faster & **1.4×** less RAM |
| **`cawk`** | `cawk -F'\t' '{s+=$4} END{print s}'` (55 MiB TSV) | **4.4 ms · 2.6 MiB** | `bawk`: 31.3 ms · `mawk 1.3.4`: 89.2 ms | **7.1×** vs `bawk`, **20.3×** vs `mawk` (**2.07×** on `/pat/ {s+=$4}`) |
| **`cdu`** | `cdu --no-tui -d 2` (185k inodes) | **157.7 ms · 3.8 MiB** | `bdu`: 194.3 ms · 12.6 MiB · `dust 1.2.8`: 274.6 ms · 72.7 MiB | **1.74×** faster & **19.2×** less RAM vs `dust` |
| **`cyq`** | `cyq '.metadata.name'` (4k / 60k-doc YAML) | **2.2 ms / 7.0 ms** | Go `yq v4.54.1`: 63.2 ms · 21.8 MiB (4k-doc) | **28.8×** faster & **10.4×** less RAM (**1.85–2.15×** on full DOM) |
| **`cjsonl`** | `cjsonl -c -w 'status>=500'` / `--stats ms` (106 MiB) | **6.6 ms / 11.5 ms** | `rg -c`: 35.7 ms · `jaq 3.2.0`: 905.6 ms · 158 MiB | **16 GB/s** (`-c`), **2.49×** faster `--stats`, **19–25×** less RSS on slices |
| **`cwt`** | `cwt -u --json` (3,000f repo / 45 worktrees) | **5.8 ms / 14.5 ms** | `git 2.56.0 status --porcelain` loop: 143–1,000+ ms | **2.2–2.95×** faster than `v0.3.5` (APFS bulk + shared cache) |
| **`csd`** | `csd -F 'fn ' 'func '` (45.6 MiB stdout) | **5.1–9.7 ms · 2.7–5.1 MiB** | Rust `sd 1.0.0 -F`: 4,567 ms · 2.6 MiB | **470–895×** faster (4-worker SIMD `pread` ring) |
| **`csed`** | `csed 's/fn /func /g'` (45.6 MiB) | **7.8–11.8 ms · 3.7–5.8 MiB** | GNU `gsed 4.10`: 161–400 ms · 2.1 MiB | **14–34×** faster (4-worker `pread` ring) |
| **`csort`** | `csort -t$'\t' -k2,2 -k4,4nr` (55 MiB 1M lines) | **20.5 ms · 74.6 MiB** | GNU `gsort 9.12`: 416.0 ms · 178 MiB | **20.3×** faster & **2.4×** less RAM (in-place parallel radix) |
| **`cuniq`** | `cuniq` (45.6 MiB to disk) | **12.8 ms · 4.0 MiB** | GNU `guniq 9.12`: 431.3 ms · BSD `uniq`: 554.9 ms | **33.6×** vs GNU `uniq`, faster than `/bin/cat` (15.0 ms) |
| **`cwc`** | `cwc -lwc` (200 MiB) | **5.7 ms · 7.8 MiB** | GNU `gwc 9.12`: 224.6 ms | **39.4×** faster (**53.8×** on `-w`) |

## Contributing

Commits follow [Conventional Commits](CONTRIBUTING.md).

## License

MIT, see [LICENSE](LICENSE).
