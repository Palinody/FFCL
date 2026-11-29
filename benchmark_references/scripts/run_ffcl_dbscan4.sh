#!/bin/bash
# FFCL DBSCAN at min_samples=4, the value that matches the reference libraries' min_pts=5.
#
#   benchmark_references/scripts/run_ffcl_dbscan4.sh <build_dir> <output_dir>
#
# FFCL's core test is strictly `size() > min_samples` and its radius buffer includes the query
# sample, so FFCL min_samples=5 means 6 points including itself while every other library's
# min_pts=5 means 5 including itself. The rest of the FFCL matrix is measured by
# benchmark/scripts/run_matrix.sh; this only re-runs the DBSCAN workload at the matched value.
#
# Environment:
#   FFCL_PYTHON  interpreter for best_of_runs.py (default: python3)
#   FFCL_CPUS    explicit CPU list to pin to (default: one CPU per physical core)
set -euo pipefail

BUILD="${1:?build directory}"
OUT="${2:?output directory}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
LEAF=40
MIN_SAMPLES=4
# A multi-thread row is the best of this many whole runs, see benchmark/scripts/best_of_runs.py.
MULTI_THREAD_RUNS=5

# shellcheck source=benchmark/scripts/bench_env.sh
. "$REPO/benchmark/scripts/bench_env.sh"

ffcl_check_governor
mkdir -p "$OUT"

for dim in ${FFCL_MATRIX_DIMS:-2 3 4}; do
    inputs="$REPO/benchmark/bin/datasets_${dim}d/inputs"
    for threads in ${FFCL_MATRIX_THREADS:-1 6}; do
        out="$OUT/ffcl_${dim}d_l${LEAF}_t${threads}.json"
        : > "$out"

        runs=1
        if [ "$threads" -gt 1 ]; then
            runs="$MULTI_THREAD_RUNS"
        fi

        tmpdir="$OUT/.runs_ffcl_dbscan4_${dim}d_t${threads}"
        rm -rf "$tmpdir"
        mkdir -p "$tmpdir"

        for run_index in $(seq 1 "$runs"); do
            ffcl_spin
            ffcl_thread_env "$threads"
            FFCL_DATASETS_DIR="$inputs" FFCL_RESULTS_DIR="$tmpdir" FFCL_LEAF_SIZE="$LEAF" \
                FFCL_DBSCAN_MIN_SAMPLES="$MIN_SAMPLES" \
                taskset -c "$(ffcl_cpus "$threads")" "$BUILD/ffcl_benchmark" dbscan >/dev/null 2>&1

            mv "$tmpdir/ffcl.json" "$tmpdir/run_${run_index}.json"
        done

        "$FFCL_PYTHON" "$REPO/benchmark/scripts/best_of_runs.py" --threads "$threads" \
            "$tmpdir"/run_*.json >> "$out"
        rm -rf "$tmpdir"

        echo "  ffcl dbscan min_samples=${MIN_SAMPLES} ${dim}d t${threads}: $(wc -l < "$out") measurements"
    done
done
