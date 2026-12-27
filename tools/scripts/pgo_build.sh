#!/bin/sh
# Two-stage Profile-Guided Optimization (PGO) build driver for agentic tools.
# Supports Clang IR PGO (macOS / Linux) and GCC PGO (Linux / Alpine musl).
# Strict POSIX sh (runs cleanly in Alpine BusyBox sh and macOS /bin/sh).

set -eu

usage() {
    cat <<'EOF'
Usage: pgo_build.sh [OPTIONS]

Environment variables (overridden by CLI options):
  SRC_DIR       CMake source directory        (default: tools)
  BUILD_DIR     Final Stage-2 build directory (default: tools/build/pgo-release)
  CC            C compiler                    (default: clang on macOS, gcc on Linux)
  NATIVE_ARCH   ON or OFF (-march=native)     (default: OFF)
  STATIC        ON or OFF (-static)           (default: OFF)
  ENABLE_LTO    ON or OFF (Stage 2 LTO)       (default: ON)
  JOBS          Parallel build jobs           (default: auto)

Options:
  --src-dir DIR
  --build-dir DIR
  --cc COMPILER
  --native-arch ON|OFF
  --static ON|OFF
  --lto ON|OFF
  --jobs N
  -h, --help
EOF
}

OS_NAME=$(uname -s)
if [ "$OS_NAME" = "Darwin" ]; then
    DEFAULT_CC="clang"
else
    DEFAULT_CC="gcc"
fi

SRC_DIR="${SRC_DIR:-tools}"
BUILD_DIR="${BUILD_DIR:-tools/build/pgo-release}"
CC="${CC:-$DEFAULT_CC}"
NATIVE_ARCH="${NATIVE_ARCH:-OFF}"
STATIC="${STATIC:-OFF}"
ENABLE_LTO="${ENABLE_LTO:-ON}"
JOBS="${JOBS:-}"
EXTRA_CMAKE_FLAGS="${EXTRA_CMAKE_FLAGS:-}"

while [ "$#" -gt 0 ]; do
    case "$1" in
        --src-dir)     SRC_DIR="$2"; shift 2 ;;
        --build-dir)   BUILD_DIR="$2"; shift 2 ;;
        --cc)          CC="$2"; shift 2 ;;
        --native-arch) NATIVE_ARCH="$2"; shift 2 ;;
        --static)      STATIC="$2"; shift 2 ;;
        --lto)         ENABLE_LTO="$2"; shift 2 ;;
        --jobs)        JOBS="$2"; shift 2 ;;
        -h|--help)     usage; exit 0 ;;
        *)             printf 'pgo_build.sh: unknown argument: %s\n' "$1" >&2; usage >&2; exit 2 ;;
    esac
done

if [ -z "$JOBS" ]; then
    if command -v nproc >/dev/null 2>&1; then
        JOBS=$(nproc)
    elif command -v sysctl >/dev/null 2>&1; then
        JOBS=$(sysctl -n hw.ncpu 2>/dev/null || printf '4')
    else
        JOBS=4
    fi
fi

if [ ! -f "$SRC_DIR/CMakeLists.txt" ]; then
    printf 'pgo_build.sh: CMakeLists.txt not found in SRC_DIR=%s\n' "$SRC_DIR" >&2
    exit 1
fi

SRC_DIR_ABS=$(cd "$SRC_DIR" && pwd)
mkdir -p "$BUILD_DIR"
BUILD_DIR_ABS=$(cd "$BUILD_DIR" && pwd)

if [ "$BUILD_DIR_ABS" = "/" ] || [ "$BUILD_DIR_ABS" = "$SRC_DIR_ABS" ]; then
    printf 'pgo_build.sh: refusing unsafe BUILD_DIR=%s\n' "$BUILD_DIR_ABS" >&2
    exit 1
fi

INSTR_DIR="${BUILD_DIR_ABS}-instr"
WORK_DIR=$(mktemp -d "${TMPDIR:-/tmp}/agentic-pgo.XXXXXX")
PROF_DIR="${WORK_DIR}/prof"
FIX_DIR="${WORK_DIR}/fixtures"
mkdir -p "$PROF_DIR" "$FIX_DIR"

cleanup() {
    rm -rf "$WORK_DIR" "$INSTR_DIR"
}
trap cleanup EXIT INT TERM

# Detect compiler family from version banner (handles cc / clang / gcc aliases)
CC_VER=$("$CC" --version 2>&1 || true)
case "$CC_VER" in
    *clang*|*Clang*) COMPILER_KIND="clang" ;;
    *)               COMPILER_KIND="gcc" ;;
esac

# Locate llvm-profdata matching the selected Clang compiler first
LLVM_PROFDATA_MODE=""
LLVM_PROFDATA_BIN=""
if [ "$COMPILER_KIND" = "clang" ]; then
    CC_RESOLVED=$(command -v "$CC" 2>/dev/null || printf '%s' "$CC")
    CC_DIR=$(dirname "$CC_RESOLVED")
    if [ -x "${CC_DIR}/llvm-profdata" ]; then
        LLVM_PROFDATA_MODE="bin"
        LLVM_PROFDATA_BIN="${CC_DIR}/llvm-profdata"
    elif command -v xcrun >/dev/null 2>&1 && xcrun --find llvm-profdata >/dev/null 2>&1; then
        LLVM_PROFDATA_MODE="xcrun"
    elif command -v llvm-profdata >/dev/null 2>&1; then
        LLVM_PROFDATA_MODE="bin"
        LLVM_PROFDATA_BIN="llvm-profdata"
    else
        for cand in \
            /opt/homebrew/opt/llvm/bin/llvm-profdata \
            /usr/local/opt/llvm/bin/llvm-profdata \
            /usr/bin/llvm-profdata-*; do
            if [ -x "$cand" ]; then
                LLVM_PROFDATA_MODE="bin"
                LLVM_PROFDATA_BIN="$cand"
                break
            fi
        done
    fi
    if [ -z "$LLVM_PROFDATA_MODE" ]; then
        printf 'pgo_build.sh: llvm-profdata not found for Clang PGO\n' >&2
        exit 1
    fi
fi

if command -v ninja >/dev/null 2>&1; then
    GENERATOR="Ninja"
else
    GENERATOR="Unix Makefiles"
fi

TOOLS="cfd crg cjq cawk cdu cyq cflock csd cjsonl ctypos cwt csed csort cuniq cwc"

printf '==> [PGO] compiler=%s (%s) generator=%s native=%s static=%s lto=%s jobs=%s\n' \
    "$CC" "$COMPILER_KIND" "$GENERATOR" "$NATIVE_ARCH" "$STATIC" "$ENABLE_LTO" "$JOBS"

# ---------------------------------------------------------------------------
# Stage 1: Instrumented build (LTO disabled for fast Stage-1 compile)
# ---------------------------------------------------------------------------
printf '==> [PGO 1/3] Building instrumented binaries in %s\n' "$INSTR_DIR"
rm -rf "$INSTR_DIR"

if [ "$COMPILER_KIND" = "gcc" ]; then
    # shellcheck disable=SC2086
    cmake -S "$SRC_DIR_ABS" -B "$INSTR_DIR" -G "$GENERATOR" \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_C_COMPILER="$CC" \
        -DAGENTIC_NATIVE_ARCH="$NATIVE_ARCH" \
        -DAGENTIC_STATIC="$STATIC" \
        -DAGENTIC_ENABLE_LTO=OFF \
        -DAGENTIC_PGO_GENERATE=ON \
        -DAGENTIC_PGO_DIR="$PROF_DIR" \
        $EXTRA_CMAKE_FLAGS
else
    # shellcheck disable=SC2086
    cmake -S "$SRC_DIR_ABS" -B "$INSTR_DIR" -G "$GENERATOR" \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_C_COMPILER="$CC" \
        -DAGENTIC_NATIVE_ARCH="$NATIVE_ARCH" \
        -DAGENTIC_STATIC="$STATIC" \
        -DAGENTIC_ENABLE_LTO=OFF \
        -DAGENTIC_PGO_GENERATE=ON \
        $EXTRA_CMAKE_FLAGS
fi

# shellcheck disable=SC2086
cmake --build "$INSTR_DIR" -j "$JOBS" --target $TOOLS

# ---------------------------------------------------------------------------
# Stage 2: Self-contained training workload across all 15 tools
# ---------------------------------------------------------------------------
printf '==> [PGO 2/3] Generating training fixtures & profiling all 15 tools\n'

# 1) ~4 MiB source-like text (plus ~400 KiB small slice)
awk 'BEGIN {
    for (i = 1; i <= 55000; i++) {
        m = i % 10
        if (m == 0) {
            printf "pub fn handle_request_%d(ctx: *mut WorkerCtx, len: usize) -> i32 { // alpha check alpha\n", i
        } else if (m == 1) {
            printf "struct WorkerPool%d { capacity: u64, active: u32, tag: [u8; 16] } // café naïve\n", i
        } else if (m == 2) {
            printf "enum EventKind%d { Ready, Pending, Failed(u32), Closed } // status_%d\n", i, i
        } else if (m == 3) {
            printf "    let item_%d = compute_metric_%d(old_symbol, %d); // token_%d\n", i, i % 97, i * 3, i
        } else if (m == 4) {
            printf "    // Note: teh worker recieved seperate packets when timeout occured (%d)\n", i
        } else if (m == 5) {
            printf "static inline uint64_t hash_block_%d(const uint8_t *buf, size_t n) { return n ^ %dULL; }\n", i, i
        } else {
            printf "    dispatch_event(queue_%d, payload_%d, %d); /* region=us-east svc_%d */\n", i % 16, i, i % 500, i % 8
        }
    }
}' > "$FIX_DIR/source.txt"
head -n 5500 "$FIX_DIR/source.txt" > "$FIX_DIR/source_small.txt"
cp "$FIX_DIR/source_small.txt" "$FIX_DIR/source_edit.txt"

# 2) ~4 MiB NDJSON/JSONL (plus ~350 KiB small slice and JSON array)
awk 'BEGIN {
    split("api-0 api-1 api-2 api-3 auth-0 billing-0 search-0 worker-0", svcs, " ")
    split("info info info info info warn warn error", lvls, " ")
    split("200 200 200 201 204 404 500 503", codes, " ")
    for (i = 1; i <= 28000; i++) {
        s = svcs[(i % 8) + 1]
        l = lvls[(i % 8) + 1]
        c = codes[(i % 8) + 1]
        ms = ((i * 37) % 1000) + ((i % 10) / 10.0)
        hr = int((i / 3600) % 24)
        mn = int((i / 60) % 60)
        sc = i % 60
        printf "{\"ts\":\"2026-04-12T%02d:%02d:%02dZ\",\"service\":\"%s\",\"level\":\"%s\",\"status\":%s,\"user\":{\"id\":%d,\"role\":\"%s\"},\"metrics\":{\"ms\":%.1f,\"bytes\":%d},\"msg\":\"req_%d\"}\n", \
            hr, mn, sc, s, l, c, (i % 500) + 1, (i % 7 == 0 ? "admin" : "user"), ms, (i % 64) * 128, i
    }
}' > "$FIX_DIR/events.jsonl"
head -n 2500 "$FIX_DIR/events.jsonl" > "$FIX_DIR/events_small.jsonl"
awk 'BEGIN { printf "[" }
     NR > 1 { printf "," }
     { printf "%s", $0 }
     END { printf "]\n" }' "$FIX_DIR/events_small.jsonl" > "$FIX_DIR/array.json"

# 3) ~4 MiB TSV + numeric + sorted-duplicate files
awk 'BEGIN {
    split("us-east us-west eu-west ap-south", regs, " ")
    for (i = 1; i <= 85000; i++) {
        v = ((i * 7919) % 10000)
        printf "row_%06d\tsvc_%d\t%s\t%d\t%.2f\t%s\n", \
            i, i % 16, regs[(i % 4) + 1], v, (v % 1000) / 10.0, (i % 11 == 0 ? "err" : "ok")
    }
}' > "$FIX_DIR/data.tsv"

awk 'BEGIN {
    for (i = 1; i <= 50000; i++) {
        printf "%d\n", ((i * 48271) % 200000) - 100000
    }
}' > "$FIX_DIR/nums.txt"

awk 'BEGIN {
    for (i = 1; i <= 20000; i++) {
        rep = (i % 6) + 1
        for (r = 1; r <= rep; r++) {
            printf "group_%05d\tsvc_%d\tpayload_value_%05d\n", i, i % 12, i
        }
    }
}' > "$FIX_DIR/sorted_dup.txt"

# 4) Multi-doc YAML + TOML
awk 'BEGIN {
    for (i = 0; i < 300; i++) {
        if (i > 0) print "---"
        printf "apiVersion: apps/v1\nkind: Deployment\nmetadata:\n  name: svc-%03d\n  namespace: prod\nspec:\n  replicas: %d\n  template:\n    spec:\n      containers:\n        - name: app\n          image: registry.invalid/app:1.%d\n          port: %d\n", \
            i, (i % 5) + 1, i % 20, 8000 + (i % 100)
    }
}' > "$FIX_DIR/k8s.yaml"
cp "$FIX_DIR/k8s.yaml" "$FIX_DIR/k8s_edit.yaml"

awk 'BEGIN {
    print "[package]"
    print "name = \"sample-workspace\""
    print "version = \"1.4.2\""
    print "edition = \"2024\""
    print ""
    print "[dependencies]"
    for (i = 1; i <= 150; i++) {
        printf "crate_%03d = { version = \"1.%d.%d\", features = [\"fast\", \"simd\"] }\n", i, i % 10, i % 7
    }
}' > "$FIX_DIR/Cargo.toml"

# 5) Small directory tree (~200 files across nested dirs)
mkdir -p "$FIX_DIR/tree"
printf '*.tmp\nignored_dir/\n' > "$FIX_DIR/tree/.gitignore"
mkdir -p "$FIX_DIR/tree/ignored_dir"
printf 'ignored content\n' > "$FIX_DIR/tree/ignored_dir/skip.c"
d=0
while [ "$d" -lt 20 ]; do
    sub="$FIX_DIR/tree/pkg_$(printf '%02d' "$d")/src"
    mkdir -p "$sub"
    f=0
    while [ "$f" -lt 10 ]; do
        case $((f % 4)) in
            0) ext="c" ;;
            1) ext="rs" ;;
            2) ext="md" ;;
            *) ext="json" ;;
        esac
        fp="$sub/mod_${d}_${f}.${ext}"
        if [ "$ext" = "json" ]; then
            printf '{"id":%d,"name":"mod_%d_%d","ok":true}\n' "$((d * 10 + f))" "$d" "$f" > "$fp"
        else
            printf 'pub fn mod_%d_%d_init(void) { /* old_symbol teh recieve */ return %d; }\nstruct State_%d_%d { int x; };\n' \
                "$d" "$f" "$f" "$d" "$f" > "$fp"
        fi
        f=$((f + 1))
    done
    d=$((d + 1))
done
cp -R "$FIX_DIR/tree" "$FIX_DIR/tree_edit"

# 6) Git repo with 2 linked worktrees (for cwt)
HAS_GIT_FIXTURE=0
if command -v git >/dev/null 2>&1; then
    mkdir -p "$FIX_DIR/repos/main"
    (
        export GIT_AUTHOR_NAME="pgo-bot"
        export GIT_AUTHOR_EMAIL="pgo@example.invalid"
        export GIT_COMMITTER_NAME="pgo-bot"
        export GIT_COMMITTER_EMAIL="pgo@example.invalid"
        cd "$FIX_DIR/repos/main"
        git init -q -b main
        printf 'hello world\n' > README.md
        printf 'int main(void) { return 0; }\n' > main.c
        git add README.md main.c
        git -c commit.gpgsign=false commit -q -m "initial"
        git worktree add -q -b feat/clean "$FIX_DIR/repos/wt-clean"
        git worktree add -q -b feat/dirty "$FIX_DIR/repos/wt-dirty"
        printf 'modified line\n' >> "$FIX_DIR/repos/wt-dirty/main.c"
        printf 'untracked\n' > "$FIX_DIR/repos/wt-dirty/extra.txt"
    ) && HAS_GIT_FIXTURE=1 || HAS_GIT_FIXTURE=0
fi

# Configure Clang profile output pattern (per-binary + per-PID avoids contention)
if [ "$COMPILER_KIND" = "clang" ]; then
    export LLVM_PROFILE_FILE="${PROF_DIR}/%m-%p.profraw"
fi

TAB=$(printf '\t')

# --- 1. cfd ---
"$INSTR_DIR/cfd/cfd" -t f . "$FIX_DIR/tree" >/dev/null
"$INSTR_DIR/cfd/cfd" -e rs . "$FIX_DIR/tree" >/dev/null
"$INSTR_DIR/cfd/cfd" -g '*.c' "$FIX_DIR/tree" >/dev/null
"$INSTR_DIR/cfd/cfd" 'mod_[0-9]+_[0-9]+' "$FIX_DIR/tree" >/dev/null

# --- 2. crg ---
"$INSTR_DIR/crg/crg" 'pub fn ' "$FIX_DIR/source.txt" >/dev/null
"$INSTR_DIR/crg/crg" -j1 'pub fn ' "$FIX_DIR/source.txt" >/dev/null
"$INSTR_DIR/crg/crg" 'pub fn ' "$FIX_DIR/tree" >/dev/null
"$INSTR_DIR/crg/crg" 'fn [a-z_]+_[0-9]+\(' "$FIX_DIR/source.txt" >/dev/null
"$INSTR_DIR/crg/crg" 'pub fn |struct |enum ' "$FIX_DIR/source.txt" >/dev/null
"$INSTR_DIR/crg/crg" -c 'pub fn |struct |enum ' "$FIX_DIR/source.txt" >/dev/null
"$INSTR_DIR/crg/crg" -l 'pub fn ' "$FIX_DIR/tree" >/dev/null
"$INSTR_DIR/crg/crg" -i 'workerpool' "$FIX_DIR/source.txt" >/dev/null
"$INSTR_DIR/crg/crg" --files "$FIX_DIR/tree" >/dev/null
"$INSTR_DIR/crg/crg" -P 'fn (?=[a-z_]+_[0-9]+\()' "$FIX_DIR/source.txt" >/dev/null 2>&1 || true
"$INSTR_DIR/crg/crg" -P '\b([a-z]{5,})\b.*\b\1\b' "$FIX_DIR/source_small.txt" >/dev/null 2>&1 || true

# --- 3. cjq ---
"$INSTR_DIR/cjq/cjq" -r '.service' "$FIX_DIR/events.jsonl" >/dev/null
"$INSTR_DIR/cjq/cjq" -r '.metrics.ms' "$FIX_DIR/events.jsonl" >/dev/null
"$INSTR_DIR/cjq/cjq" -c 'select(.status >= 500) | {svc: .service, ms: .metrics.ms}' "$FIX_DIR/events.jsonl" >/dev/null
"$INSTR_DIR/cjq/cjq" '[.[] | select(.status == 200) | .metrics.ms] | add' "$FIX_DIR/array.json" >/dev/null
"$INSTR_DIR/cjq/cjq" --stream -c 'select(length == 2) | .[1]' "$FIX_DIR/events_small.jsonl" >/dev/null

# --- 4. cawk ---
"$INSTR_DIR/cawk/cawk" -F"$TAB" '{s += $4} END {print s}' "$FIX_DIR/data.tsv" >/dev/null
"$INSTR_DIR/cawk/cawk" -F"$TAB" '{cnt[$2]++; sum[$2] += $4} END {for (k in cnt) print k, cnt[k], sum[k]}' "$FIX_DIR/data.tsv" >/dev/null
"$INSTR_DIR/cawk/cawk" -F"$TAB" '$2 ~ /^svc_[024]/ && $4 > 5000 {n++; print $1, $4 * 2} END {print n}' "$FIX_DIR/data.tsv" >/dev/null

# --- 5. cdu ---
"$INSTR_DIR/cdu/cdu" --no-tui -d 2 "$FIX_DIR/tree" >/dev/null
"$INSTR_DIR/cdu/cdu" --no-tui --by-ext "$FIX_DIR/tree" >/dev/null
"$INSTR_DIR/cdu/cdu" --no-tui --json "$FIX_DIR/tree" >/dev/null
"$INSTR_DIR/cdu/cdu" --no-tui -s "$FIX_DIR/tree" >/dev/null

# --- 6. cyq ---
"$INSTR_DIR/cyq/cyq" -r '.metadata.name' "$FIX_DIR/k8s.yaml" >/dev/null
"$INSTR_DIR/cyq/cyq" -d 1 -o json -c '.spec' "$FIX_DIR/k8s.yaml" >/dev/null
"$INSTR_DIR/cyq/cyq" -p toml -r '.package.name' "$FIX_DIR/Cargo.toml" >/dev/null
"$INSTR_DIR/cyq/cyq" -p toml -o json -c '.' "$FIX_DIR/Cargo.toml" >/dev/null
"$INSTR_DIR/cyq/cyq" -p json -r '.service' "$FIX_DIR/events_small.jsonl" >/dev/null
"$INSTR_DIR/cyq/cyq" -i -d 0 '.spec.replicas = 9' "$FIX_DIR/k8s_edit.yaml" >/dev/null

# --- 7. cflock ---
"$INSTR_DIR/cflock/cflock" "$FIX_DIR/slot.lock" true >/dev/null
"$INSTR_DIR/cflock/cflock" --no-meta "$FIX_DIR/slot.lock" true >/dev/null
"$INSTR_DIR/cflock/cflock" --label pgo-train "$FIX_DIR/slot.lock" true >/dev/null
"$INSTR_DIR/cflock/cflock" -s "$FIX_DIR/slot.lock" true >/dev/null
"$INSTR_DIR/cflock/cflock" --status --json "$FIX_DIR/slot.lock" >/dev/null

# --- 8. csd ---
"$INSTR_DIR/csd/csd" --stdout -F 'pub fn ' 'export fn ' "$FIX_DIR/source.txt" >/dev/null
"$INSTR_DIR/csd/csd" --stdout '([a-z]+)_([0-9]+)' '${2}:${1}' "$FIX_DIR/source_small.txt" >/dev/null
"$INSTR_DIR/csd/csd" --dry-run -F 'pub fn ' 'export fn ' "$FIX_DIR/source_small.txt" >/dev/null
"$INSTR_DIR/csd/csd" -i -F 'pub fn ' 'export fn ' "$FIX_DIR/source_edit.txt" >/dev/null
"$INSTR_DIR/csd/csd" -r -i -F 'old_symbol' 'new_symbol' "$FIX_DIR/tree_edit" >/dev/null

# --- 9. cjsonl ---
"$INSTR_DIR/cjsonl/cjsonl" -c -w 'status>=500' "$FIX_DIR/events.jsonl" >/dev/null
"$INSTR_DIR/cjsonl/cjsonl" -w 'level=error' -f 'ts,service,metrics.ms' --tsv "$FIX_DIR/events.jsonl" >/dev/null
"$INSTR_DIR/cjsonl/cjsonl" --group-by service --stats metrics.ms --json "$FIX_DIR/events.jsonl" >/dev/null
"$INSTR_DIR/cjsonl/cjsonl" --stats metrics.ms "$FIX_DIR/events.jsonl" >/dev/null
"$INSTR_DIR/cjsonl/cjsonl" -w 'status=200' --tail 25 "$FIX_DIR/events.jsonl" >/dev/null

# --- 10. ctypos ---
"$INSTR_DIR/ctypos/ctypos" --format json "$FIX_DIR/tree" >/dev/null || true
"$INSTR_DIR/ctypos/ctypos" --format brief "$FIX_DIR/source_small.txt" >/dev/null || true
"$INSTR_DIR/ctypos/ctypos" -w "$FIX_DIR/tree_edit" >/dev/null || true

# --- 11. cwt ---
if [ "$HAS_GIT_FIXTURE" -eq 1 ]; then
    "$INSTR_DIR/cwt/cwt" --json "$FIX_DIR/repos" >/dev/null
    "$INSTR_DIR/cwt/cwt" -u -s "$FIX_DIR/repos" >/dev/null
    "$INSTR_DIR/cwt/cwt" -w --json "$FIX_DIR/repos/main" >/dev/null
fi

# --- 12. csed ---
"$INSTR_DIR/csed/csed" 's/pub fn /func /g' "$FIX_DIR/source.txt" >/dev/null
"$INSTR_DIR/csed/csed" '/WorkerPool/d' "$FIX_DIR/source.txt" >/dev/null
"$INSTR_DIR/csed/csed" 'y/abcdefghijklmnopqrstuvwxyz/ABCDEFGHIJKLMNOPQRSTUVWXYZ/' "$FIX_DIR/source.txt" >/dev/null
"$INSTR_DIR/csed/csed" -E 's/([a-z]+)_([0-9]+)/\2:\1/g' "$FIX_DIR/source_small.txt" >/dev/null
"$INSTR_DIR/csed/csed" -n '1,4000{s/pub/priv/g;p;}' "$FIX_DIR/source_small.txt" >/dev/null

# --- 13. csort ---
"$INSTR_DIR/csort/csort" "$FIX_DIR/data.tsv" >/dev/null
"$INSTR_DIR/csort/csort" -n "$FIX_DIR/nums.txt" >/dev/null
"$INSTR_DIR/csort/csort" -t "$TAB" -k2,2 -k4,4nr "$FIX_DIR/data.tsv" >/dev/null
"$INSTR_DIR/csort/csort" -u "$FIX_DIR/data.tsv" >/dev/null
"$INSTR_DIR/csort/csort" -r -f "$FIX_DIR/source_small.txt" >/dev/null

# --- 14. cuniq ---
"$INSTR_DIR/cuniq/cuniq" "$FIX_DIR/sorted_dup.txt" >/dev/null
"$INSTR_DIR/cuniq/cuniq" -c "$FIX_DIR/sorted_dup.txt" >/dev/null
"$INSTR_DIR/cuniq/cuniq" -d "$FIX_DIR/sorted_dup.txt" >/dev/null
"$INSTR_DIR/cuniq/cuniq" -u "$FIX_DIR/sorted_dup.txt" >/dev/null
"$INSTR_DIR/cuniq/cuniq" -i "$FIX_DIR/sorted_dup.txt" >/dev/null
"$INSTR_DIR/cuniq/cuniq" -U "$FIX_DIR/data.tsv" >/dev/null
"$INSTR_DIR/cuniq/cuniq" --top 20 "$FIX_DIR/data.tsv" >/dev/null

# --- 15. cwc ---
"$INSTR_DIR/cwc/cwc" -lwc "$FIX_DIR/source.txt" >/dev/null
"$INSTR_DIR/cwc/cwc" -l "$FIX_DIR/source.txt" >/dev/null
"$INSTR_DIR/cwc/cwc" -w "$FIX_DIR/source.txt" >/dev/null
"$INSTR_DIR/cwc/cwc" -m "$FIX_DIR/source.txt" >/dev/null
"$INSTR_DIR/cwc/cwc" -L "$FIX_DIR/source.txt" >/dev/null
"$INSTR_DIR/cwc/cwc" -lwc < "$FIX_DIR/source_small.txt" >/dev/null

if [ "$COMPILER_KIND" = "clang" ]; then
    unset LLVM_PROFILE_FILE
    PROFDATA="${WORK_DIR}/agentic.profdata"
    RAW_COUNT=$(find "$PROF_DIR" -name '*.profraw' -type f | wc -l | tr -d ' ')
    if [ "$RAW_COUNT" -eq 0 ]; then
        printf 'pgo_build.sh: no .profraw files generated in %s\n' "$PROF_DIR" >&2
        exit 1
    fi
    if [ "$LLVM_PROFDATA_MODE" = "xcrun" ]; then
        xcrun llvm-profdata merge -o "$PROFDATA" "$PROF_DIR"/*.profraw
    else
        "$LLVM_PROFDATA_BIN" merge -o "$PROFDATA" "$PROF_DIR"/*.profraw
    fi
    if [ ! -s "$PROFDATA" ]; then
        printf 'pgo_build.sh: merged profdata is empty: %s\n' "$PROFDATA" >&2
        exit 1
    fi
    PROF_BYTES=$(wc -c < "$PROFDATA" | tr -d ' ')
    printf '==> [PGO] Merged %s raw profiles -> %s (%s bytes)\n' "$RAW_COUNT" "$PROFDATA" "$PROF_BYTES"
    PGO_USE_PATH="$PROFDATA"
else
    GCDA_COUNT=$(find "$PROF_DIR" -name '*.gcda' -type f | wc -l | tr -d ' ')
    if [ "$GCDA_COUNT" -eq 0 ]; then
        printf 'pgo_build.sh: no .gcda files generated in %s\n' "$PROF_DIR" >&2
        exit 1
    fi
    printf '==> [PGO] Collected %s GCC .gcda profile files in %s\n' "$GCDA_COUNT" "$PROF_DIR"
    PGO_USE_PATH="$PROF_DIR"
fi

# ---------------------------------------------------------------------------
# Stage 3: Final PGO + LTO build
# ---------------------------------------------------------------------------
printf '==> [PGO 3/3] Building final PGO-optimized binaries in %s\n' "$BUILD_DIR_ABS"
rm -rf "$BUILD_DIR_ABS"
mkdir -p "$BUILD_DIR_ABS"

# shellcheck disable=SC2086
cmake -S "$SRC_DIR_ABS" -B "$BUILD_DIR_ABS" -G "$GENERATOR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER="$CC" \
    -DAGENTIC_NATIVE_ARCH="$NATIVE_ARCH" \
    -DAGENTIC_STATIC="$STATIC" \
    -DAGENTIC_ENABLE_LTO="$ENABLE_LTO" \
    -DAGENTIC_PGO_GENERATE=OFF \
    -DAGENTIC_PGO_USE="$PGO_USE_PATH" \
    $EXTRA_CMAKE_FLAGS

cmake --build "$BUILD_DIR_ABS" -j "$JOBS"

printf '==> [PGO] Done: %s\n' "$BUILD_DIR_ABS"
