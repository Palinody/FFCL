#!/bin/bash
# Runs the C++ reference libraries over the whole matrix: every dimension, every library, every
# workload it supports, at 1 and 6 threads where the library is actually parallel. It then measures
# the Python references for the same dimension.
#
#   benchmark_references/scripts/run_references.sh <build_dir> <matrix_dir>
#
# <build_dir> is benchmark_references/build. One JSON file per (library, dimension, threads) is
# written to <matrix_dir>/refs, plus <matrix_dir>/reference_<d>d.json for the Python rows, in the
# same schema as the FFCL harness, so aggregate_references.py can merge everything.
#
# Environment:
#   FFCL_PYTHON  interpreter with numpy, scikit-learn, scipy and hdbscan (default: python3)
#   FFCL_CPUS    explicit CPU list to pin to (default: one CPU per physical core)
set -euo pipefail

BUILD="${1:?build directory}"
MATRIX="${2:?matrix directory}"
OUT="$MATRIX/refs"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
# A multi-thread row is the best of this many whole runs, see benchmark/scripts/best_of_runs.py.
MULTI_THREAD_RUNS=5

# shellcheck source=benchmark/scripts/bench_env.sh
. "$REPO/benchmark/scripts/bench_env.sh"

ffcl_check_governor
mkdir -p "$OUT" "$MATRIX"
: > "$OUT/stderr.log"

# Single-threaded libraries: one run per workload, threads recorded as 1.
SERIAL_LIBS="nanoflann flann pico_tree mlpack eleobert"
# Libraries that scale with threads: measured at 1 and 6.
PARALLEL_LIBS="arborx pdbscan pargeo clustering"

workloads_for() {
    case "$1" in
        nanoflann) echo "build knn" ;;
        flann)     echo "build knn" ;;
        pico_tree) echo "build knn radius" ;;
        mlpack)    echo "build knn dbscan mst" ;;
        arborx)    echo "build knn radius dbscan mst dendrogram hdbscan" ;;
        pdbscan)   echo "dbscan" ;;
        pargeo)    echo "mst dendrogram" ;;
        clustering) echo "dbscan mst dendrogram condensed hdbscan" ;;
        eleobert)  echo "dbscan" ;;
    esac
}

binary_for() {
    echo "$BUILD/refbench_$1"
}

run_one() {
    local lib="$1" workload="$2" dim="$3" threads="$4" out="$5"
    local inputs="$REPO/benchmark/bin/datasets_${dim}d/inputs"
    local binary; binary="$(binary_for "$lib")"
    [ -x "$binary" ] || { echo "missing $binary" >&2; return 1; }

    ffcl_spin
    ffcl_thread_env "$threads"
    # The cxx17 rows measure the dendrogram and condensed stages from a precomputed MST, matching
    # FFCL, ArborX and pargeo on this branch.
    case "$workload" in
        dendrogram | condensed) export REFBENCH_FROM_MST=1 ;;
        *) unset REFBENCH_FROM_MST ;;
    esac
    taskset -c "$(ffcl_cpus "$threads")" "$binary" \
        --datasets "$inputs" --library "$lib" --workload "$workload" --threads "$threads" \
        >> "$out" 2>> "$OUT/stderr.log"
}

run_library() {
    local lib="$1" workload="$2" dim="$3" threads="$4"
    local out="$OUT/${lib}_${dim}d_t${threads}.json"
    local runs=1
    if [ "$threads" -gt 1 ]; then
        runs="$MULTI_THREAD_RUNS"
    fi

    if [ "$runs" -eq 1 ]; then
        run_one "$lib" "$workload" "$dim" "$threads" "$out"
        return
    fi

    local tmpdir="$OUT/.runs_${lib}_${dim}d_t${threads}_${workload}"
    rm -rf "$tmpdir"
    mkdir -p "$tmpdir"
    for run_index in $(seq 1 "$runs"); do
        run_one "$lib" "$workload" "$dim" "$threads" "$tmpdir/run_${run_index}.json"
    done
    "$FFCL_PYTHON" "$REPO/benchmark/scripts/best_of_runs.py" --threads "$threads" \
        "$tmpdir"/run_*.json >> "$out"
    rm -rf "$tmpdir"
}

for dim in ${FFCL_MATRIX_DIMS:-2 3 4}; do
    for lib in $SERIAL_LIBS; do
        # eleobert's point types are 2-D and 3-D only.
        if [ "$lib" = "eleobert" ] && [ "$dim" = "4" ]; then
            continue
        fi
        : > "$OUT/${lib}_${dim}d_t1.json"
        for workload in $(workloads_for "$lib"); do
            run_library "$lib" "$workload" "$dim" 1
        done
        echo "  ${lib} ${dim}d done"
    done
    for lib in $PARALLEL_LIBS; do
        for threads in ${FFCL_MATRIX_THREADS:-1 6}; do
            : > "$OUT/${lib}_${dim}d_t${threads}.json"
            for workload in $(workloads_for "$lib"); do
                run_library "$lib" "$workload" "$dim" "$threads"
            done
        done
        echo "  ${lib} ${dim}d done"
    done

    # Every Python row is measured again on every run: a stale file from an earlier run must never be
    # picked up, so it is removed first and a failing interpreter stops the script.
    inputs="$REPO/benchmark/bin/datasets_${dim}d/inputs"
    rm -f "$MATRIX/reference_${dim}d.json" "$MATRIX/reference.json"
    if FFCL_DATASETS_DIR="$inputs" FFCL_RESULTS_DIR="$MATRIX" \
        "$FFCL_PYTHON" "$REPO/benchmark_references/scripts/benchmark_reference.py" >/dev/null; then
        mv "$MATRIX/reference.json" "$MATRIX/reference_${dim}d.json"
        echo "  python references ${dim}d done ($FFCL_PYTHON)"
    else
        echo "  error: python references not regenerated for ${dim}d" \
             "($FFCL_PYTHON needs numpy, sklearn, scipy and hdbscan)" >&2
        exit 1
    fi
done
