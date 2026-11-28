#!/bin/bash
# Runs the whole comparison matrix: FFCL serial and parallel, single and dual tree, at the tuned leaf
# size and at the reference leaf size, over 2-, 3- and 4-dimensional datasets, plus the reference
# libraries on the same data.
#
#   benchmark/scripts/run_matrix.sh <build_dir> <output_dir>
#
# Expects benchmark/bin/datasets_<d>d/inputs to exist for d in 2 3 4 (see MakeClusteringDatasets.py
# and FFCL_N_FEATURES / FFCL_DATASETS_ROOT).
#
# Environment:
#   FFCL_CPUS    explicit CPU list to pin to, e.g. "0 2 4 6 8 10" (default: one CPU per physical core,
#                read from the machine's topology by cpu_topology.sh)
#   FFCL_PYTHON  interpreter for benchmark_reference.py (default: python3); it needs numpy, sklearn,
#                scipy and hdbscan
set -euo pipefail

BUILD="${1:?build directory}"
OUT="${2:?output directory}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
WORKLOADS="kdtree dbscan mst hdbscan kmeans"
LEAF_REFERENCE=40
LEAF_TUNED=16
THREADS=6
# A multi-thread row is the best of this many whole runs, see benchmark/scripts/best_of_runs.py.
# Five, not three: on a desktop one disturbed run in three is common enough that three still
# leaves a bad row behind.
MULTI_THREAD_RUNS=5
PYTHON="${FFCL_PYTHON:-python3}"

# shellcheck source=benchmark/scripts/cpu_topology.sh
. "$REPO/benchmark/scripts/cpu_topology.sh"

mkdir -p "$OUT"

spin() { taskset -c "$(ffcl_first_cpu)" bash -c 'end=$((SECONDS+1)); while [ $SECONDS -lt $end ]; do :; done'; }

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
                    spin

                    # OpenMP reads OMP_NUM_THREADS, and the Boruvka step only goes parallel when the
                    # option is set, so both have to follow the row being measured. OMP_PROC_BIND keeps
                    # the OpenMP threads on the CPUs taskset picked: left to float they migrate, the
                    # spin-wait barrier then costs milliseconds and short parallel regions never win.
                    OMP_NUM_THREADS="$threads" OMP_PROC_BIND=true OMP_PLACES=cores FFCL_THREADS="$threads" \
                        FFCL_DATASETS_DIR="$inputs" FFCL_RESULTS_DIR="$tmpdir" FFCL_LEAF_SIZE="$leaf" \
                        taskset -c "$(ffcl_cpus "$threads")" "$BUILD/ffcl_benchmark" "$workload" \
                        >/dev/null 2>&1

                    mv "$tmpdir/ffcl.json" "$tmpdir/run_${run_index}.json"
                done

                "$PYTHON" "$REPO/benchmark/scripts/best_of_runs.py" --threads "$threads" \
                    "$tmpdir"/run_*.json >> "$out"
                rm -rf "$tmpdir"
            done
            echo "  $label: $(wc -l < "$out") measurements"
        done
    done

    # Every Python row is measured again on every run: a stale file from an earlier run must never be
    # picked up, so it is removed first and a failing interpreter stops the script.
    rm -f "$OUT/reference_${dim}d.json" "$OUT/reference.json"
    if FFCL_DATASETS_DIR="$inputs" FFCL_RESULTS_DIR="$OUT" \
        "$PYTHON" "$REPO/benchmark/scripts/benchmark_reference.py" >/dev/null; then
        mv "$OUT/reference.json" "$OUT/reference_${dim}d.json"
        echo "  reference ${dim}d done ($PYTHON)"
    else
        echo "  error: python references not regenerated for ${dim}d" \
             "($PYTHON needs numpy, sklearn, scipy and hdbscan)" >&2
        exit 1
    fi
done
