#!/bin/bash
# Runs the FFCL side of the cell matrix.
#
#   benchmark/scripts/run_cells.sh <build_dir> [cells_dir]
#
# <build_dir> is a MODE=benchmark build with THREADS_ENABLED=true (see benchmark/README.md). One cell
# file is written per key to <cells_dir> (default benchmark/bin/results/cells); a cell whose file
# already exists is skipped, so the run is resumable. A multi-thread cell is the best of
# FFCL_MULTI_THREAD_RUNS whole runs, ranked by median (see best_of_runs.py).
#
# Environment:
#   FFCL_PYTHON            interpreter for the helpers (default: python3)
#   FFCL_CPUS              explicit CPU list to pin to (default: one CPU per physical core)
#   FFCL_MULTI_THREAD_RUNS whole runs per multi-thread cell (default 3)
#   FFCL_FORCE=1           re-run cells that already exist
set -euo pipefail

BUILD="${1:?build directory}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
CELLS="${2:-$REPO/benchmark/bin/results/cells}"
MULTI_THREAD_RUNS="${FFCL_MULTI_THREAD_RUNS:-3}"

# shellcheck source=benchmark/scripts/bench_env.sh
. "$REPO/benchmark/scripts/bench_env.sh"

ffcl_check_governor
mkdir -p "$CELLS"

keys="$("$FFCL_PYTHON" "$REPO/benchmark/scripts/matrix.py" ffcl)"

for key in $keys; do
    out="$CELLS/$key.json"
    if [ -s "$out" ] && [ "${FFCL_FORCE:-0}" != "1" ]; then
        continue
    fi

    threads="$(printf '%s' "$key" | sed -E 's/.*__t([0-9]+)__.*/\1/')"
    runs=1
    [ "$threads" -gt 1 ] && runs="$MULTI_THREAD_RUNS"

    tmpdir="$(mktemp -d)"
    for run_index in $(seq 1 "$runs"); do
        mkdir -p "$tmpdir/run_${run_index}"
        ffcl_spin
        ffcl_thread_env "$threads"
        FFCL_RESULTS_DIR="$tmpdir/run_${run_index}" \
            taskset -c "$(ffcl_cpus "$threads")" "$BUILD/ffcl_benchmark" cell "$key" >/dev/null
    done

    if [ "$runs" -eq 1 ]; then
        cp "$tmpdir/run_1/cells/$key.json" "$out"
    else
        "$FFCL_PYTHON" "$REPO/benchmark/scripts/best_of_runs.py" --threads "$threads" \
            "$tmpdir"/run_*/cells/"$key".json > "$out"
    fi
    rm -rf "$tmpdir"
    echo "  $key ($(wc -l < "$out") datasets)"
done

echo "done: $CELLS"
