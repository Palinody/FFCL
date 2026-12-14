#!/bin/bash
# Runs the reference side of the cell matrix: the C++ adapters and the Python references.
#
#   benchmark_references/scripts/run_cells.sh <refs_build> [cells_dir]
#
# <refs_build> is benchmark_references/build. One cell file is written per key to <cells_dir>
# (default benchmark_references/bin/results/cells); a cell whose file already exists is skipped, so
# the run is resumable. A multi-thread cell is the best of FFCL_MULTI_THREAD_RUNS whole runs, ranked
# by median (see benchmark/scripts/best_of_runs.py).
#
# Environment:
#   FFCL_PYTHON            interpreter with numpy, scipy, scikit-learn, hdbscan and scikit-learn-extra
#                          (default: benchmark_references/.venv/bin/python when it exists, else python3)
#   FFCL_CPUS              explicit CPU list to pin to (default: one CPU per physical core)
#   FFCL_MULTI_THREAD_RUNS whole runs per multi-thread cell (default 3)
#   FFCL_FORCE=1           re-run cells that already exist
set -euo pipefail

BUILD="${1:?build directory}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
CELLS="${2:-$REPO/benchmark_references/bin/results/cells}"
MULTI_THREAD_RUNS="${FFCL_MULTI_THREAD_RUNS:-3}"
LOG="$REPO/benchmark_references/bin/results/stderr.log"

if [ -z "${FFCL_PYTHON:-}" ] && [ -x "$REPO/benchmark_references/.venv/bin/python" ]; then
    FFCL_PYTHON="$REPO/benchmark_references/.venv/bin/python"
fi

# shellcheck source=benchmark/scripts/bench_env.sh
. "$REPO/benchmark/scripts/bench_env.sh"

ffcl_check_governor
mkdir -p "$CELLS" "$(dirname "$LOG")"
: > "$LOG"

keys="$("$FFCL_PYTHON" "$REPO/benchmark/scripts/matrix.py" refs)"

for key in $keys; do
    out="$CELLS/$key.json"
    if [ -s "$out" ] && [ "${FFCL_FORCE:-0}" != "1" ]; then
        continue
    fi

    library="${key%%__*}"
    case "$library" in
        sklearn | scipy | hdbscan | sklearn_extra) ;;
        *)
            if [ ! -x "$BUILD/refbench_$library" ]; then
                echo "  $key (skipped: refbench_$library not built)"
                continue
            fi
            ;;
    esac

    threads="$(printf '%s' "$key" | sed -E 's/.*__t([0-9]+)__.*/\1/')"
    runs=1
    [ "$threads" -gt 1 ] && runs="$MULTI_THREAD_RUNS"

    tmpdir="$(mktemp -d)"
    for run_index in $(seq 1 "$runs"); do
        mkdir -p "$tmpdir/run_${run_index}"
        ffcl_spin
        ffcl_thread_env "$threads"
        case "$library" in
            sklearn | scipy | hdbscan | sklearn_extra)
                FFCL_RESULTS_DIR="$tmpdir/run_${run_index}" \
                    "$FFCL_PYTHON" "$REPO/benchmark_references/scripts/benchmark_reference.py" \
                    --cell "$key" --cells-dir "$tmpdir/run_${run_index}" >> "$LOG" 2>&1
                ;;
            *)
                ffcl_pin "$threads" "$BUILD/refbench_$library" \
                    --cell "$key" --cells-dir "$tmpdir/run_${run_index}" >> "$LOG" 2>&1
                ;;
        esac
    done

    if [ "$runs" -eq 1 ]; then
        cp "$tmpdir/run_1/$key.json" "$out"
    else
        "$FFCL_PYTHON" "$REPO/benchmark/scripts/best_of_runs.py" --threads "$threads" \
            "$tmpdir"/run_*/"$key".json > "$out"
    fi
    rm -rf "$tmpdir"
    echo "  $key ($(wc -l < "$out") datasets)"
done

echo "done: $CELLS"
