#!/bin/bash
# FFCL DBSCAN at min_samples=4, the value that matches the reference libraries' min_pts=5.
#
#   benchmark/references/run_ffcl_dbscan4.sh <build_dir> <output_dir>
#
# FFCL's core test is strictly `size() > min_samples` and its radius buffer includes the query
# sample, so FFCL min_samples=5 means 6 points including itself while every other library's
# min_pts=5 means 5 including itself. The rest of the FFCL matrix is measured by
# benchmark/scripts/run_matrix.sh; this only re-runs the DBSCAN workload at the matched value.
#
# Environment:
#   FFCL_CPUS  explicit CPU list to pin to, e.g. "0 2 4 6 8 10" (default: one CPU per physical core,
#              read from the machine's topology by ../scripts/cpu_topology.sh)
set -euo pipefail

BUILD="${1:?build directory}"
OUT="${2:?output directory}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
PYTHON="${FFCL_PYTHON:-python3}"
LEAF=40
MIN_SAMPLES=4
# A multi-thread row is the best of this many whole runs, see ../scripts/best_of_runs.py.
MULTI_THREAD_RUNS=5

# shellcheck source=benchmark/scripts/cpu_topology.sh
. "$REPO/benchmark/scripts/cpu_topology.sh"

mkdir -p "$OUT"

spin() { taskset -c "$(ffcl_first_cpu)" bash -c 'end=$((SECONDS+1)); while [ $SECONDS -lt $end ]; do :; done'; }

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
            spin
            OMP_NUM_THREADS="$threads" OMP_PROC_BIND=true OMP_PLACES=cores FFCL_THREADS="$threads" \
                FFCL_DATASETS_DIR="$inputs" FFCL_RESULTS_DIR="$tmpdir" FFCL_LEAF_SIZE="$LEAF" \
                FFCL_DBSCAN_MIN_SAMPLES="$MIN_SAMPLES" \
                taskset -c "$(ffcl_cpus "$threads")" "$BUILD/ffcl_benchmark" dbscan >/dev/null 2>&1

            mv "$tmpdir/ffcl.json" "$tmpdir/run_${run_index}.json"
        done

        "$PYTHON" "$REPO/benchmark/scripts/best_of_runs.py" --threads "$threads" \
            "$tmpdir"/run_*.json >> "$out"
        rm -rf "$tmpdir"

        echo "  ffcl dbscan min_samples=${MIN_SAMPLES} ${dim}d t${threads}: $(wc -l < "$out") measurements"
    done
done
