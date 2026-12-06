#!/bin/bash
# Runs the FFCL side of the comparison matrix: single and dual tree, at the reference leaf size and
# at the tuned leaf size, over 2-, 3- and 4-dimensional datasets.
#
#   benchmark/scripts/run_matrix.sh <build_dir> <output_dir>
#
# <build_dir> is benchmark/build (or a THREADS_ENABLED=true build for the parallel rows). One JSON
# file per (dimension, leaf, threads) is written to <output_dir>;
# benchmark_references/scripts/aggregate_references.py merges them with the reference measurements.
#
# Expects benchmark/bin/datasets_<d>d/inputs for d in 2 3 4 (see MakeClusteringDatasets.py and
# FFCL_N_FEATURES / FFCL_DATASETS_ROOT).
#
# Environment:
#   FFCL_PYTHON  interpreter for best_of_runs.py (default: python3)
#   FFCL_CPUS    explicit CPU list to pin to (default: one CPU per physical core)
set -euo pipefail

BUILD="${1:?build directory}"
OUT="${2:?output directory}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
WORKLOADS="kdtree radius dbscan mst hdbscan dendrogram kmeans"
LEAF_REFERENCE=40
LEAF_TUNED=16
THREADS=6
# A multi-thread row is the best of this many whole runs, see benchmark/scripts/best_of_runs.py.
# Five, not three: on a desktop one disturbed run in three is common enough that three still
# leaves a bad row behind.
MULTI_THREAD_RUNS=5

# shellcheck source=benchmark/scripts/bench_env.sh
. "$REPO/benchmark/scripts/bench_env.sh"

ffcl_check_governor
mkdir -p "$OUT"

for dim in ${FFCL_MATRIX_DIMS:-2 3 4}; do
    inputs="$REPO/benchmark/bin/datasets_${dim}d/inputs"
    [ -d "$inputs" ] || inputs="$REPO/benchmark/bin/datasets/inputs"

    leaves="${FFCL_MATRIX_LEAVES:-$LEAF_REFERENCE $LEAF_TUNED}"
    for leaf in $leaves; do
        for threads in ${FFCL_MATRIX_THREADS:-1 $THREADS}; do
            label="ffcl_${dim}d_l${leaf}_t${threads}"
            out="$OUT/$label.json"
            : > "$out"

            runs=1
            if [ "$threads" -gt 1 ]; then
                runs="$MULTI_THREAD_RUNS"
            fi

            for workload in $WORKLOADS; do
                tmpdir="$OUT/.runs_${label}_${workload}"
                rm -rf "$tmpdir"
                mkdir -p "$tmpdir"

                for run_index in $(seq 1 "$runs"); do
                    ffcl_spin
                    ffcl_thread_env "$threads"

                    FFCL_DATASETS_DIR="$inputs" FFCL_RESULTS_DIR="$tmpdir" FFCL_LEAF_SIZE="$leaf" \
                        taskset -c "$(ffcl_cpus "$threads")" "$BUILD/ffcl_benchmark" "$workload" \
                        >/dev/null 2>&1

                    mv "$tmpdir/ffcl.json" "$tmpdir/run_${run_index}.json"
                done

                "$FFCL_PYTHON" "$REPO/benchmark/scripts/best_of_runs.py" --threads "$threads" \
                    "$tmpdir"/run_*.json >> "$out"
                rm -rf "$tmpdir"
            done
            echo "  $label: $(wc -l < "$out") measurements"
        done
    done
done
