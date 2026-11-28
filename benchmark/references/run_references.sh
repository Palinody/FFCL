#!/bin/bash
# Runs the C++ reference libraries over the whole matrix: every dimension, every library, every
# workload it supports, at 1 and 6 threads where the library is actually parallel.
#
#   benchmark/references/run_references.sh <build_dir> <output_dir>
#
# build_dir is benchmark/references/build. One JSON file per (library, dimension, threads) is written
# to output_dir, in the same schema as the project harness, so aggregate_references.py can merge it
# with the FFCL and Python-reference results.
#
# Environment:
#   FFCL_CPUS  explicit CPU list to pin to, e.g. "0 2 4 6 8 10" (default: one CPU per physical core,
#              read from the machine's topology by ../scripts/cpu_topology.sh)
set -euo pipefail

BUILD="${1:?build directory}"
OUT="${2:?output directory}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
PYTHON="${FFCL_PYTHON:-python3}"
# A multi-thread row is the best of this many whole runs, see ../scripts/best_of_runs.py.
MULTI_THREAD_RUNS=3

# shellcheck source=benchmark/scripts/cpu_topology.sh
. "$REPO/benchmark/scripts/cpu_topology.sh"

mkdir -p "$OUT"
: > "$OUT/stderr.log"

spin() { taskset -c "$(ffcl_first_cpu)" bash -c 'end=$((SECONDS+1)); while [ $SECONDS -lt $end ]; do :; done'; }

# Single-threaded libraries: one run per workload, threads recorded as 1.
SERIAL_LIBS="nanoflann flann pico_tree mlpack"
# Libraries that scale with threads: measured at 1 and 6.
PARALLEL_LIBS="arborx pdbscan pargeo"

workloads_for() {
    case "$1" in
        nanoflann) echo "build knn" ;;
        flann)     echo "build knn" ;;
        pico_tree) echo "build knn radius" ;;
        mlpack)    echo "build knn dbscan mst" ;;
        arborx)    echo "build knn radius dbscan mst dendrogram hdbscan" ;;
        pdbscan)   echo "dbscan" ;;
        pargeo)    echo "mst dendrogram" ;;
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

    spin
    OMP_NUM_THREADS="$threads" OMP_PROC_BIND=true OMP_PLACES=cores PARLAY_NUM_THREADS="$threads" \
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
    "$PYTHON" "$REPO/benchmark/scripts/best_of_runs.py" --threads "$threads" \
        "$tmpdir"/run_*.json >> "$out"
    rm -rf "$tmpdir"
}

for dim in ${FFCL_MATRIX_DIMS:-2 3 4}; do
    for lib in $SERIAL_LIBS; do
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
done
