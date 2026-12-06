#!/bin/bash
# Runs the FFCL-vs-references scaling matrix that the pargeo-HDBSCAN report is built from.
#
#   benchmark_references/scripts/run_pargeo_matrix.sh <ffcl_ser_build> <ffcl_par_build> <refs_build> <out_dir>
#
# <ffcl_ser_build> / <ffcl_par_build> are MODE=benchmark builds of the library, THREADS_ENABLED=OFF and
# ON; <refs_build> is benchmark_references/build. The datasets come from
# benchmark/scripts/MakeClusteringDatasets.py, one directory per (n_samples, n_features) cell:
#
#   FFCL_N_SAMPLES=10000 FFCL_N_FEATURES=2 FFCL_DATASETS_ROOT=benchmark/bin/datasets_n10000_2d \
#       python3 benchmark/scripts/MakeClusteringDatasets.py
#
# The matrix is n_samples x n_features x k x threads. `k` is the mutual-reachability k of the MST and
# HDBSCAN rows only; the kNN rows stay at k = 2 and the k-independent workloads (build, kNN, radius,
# DBSCAN, KMeans) are measured once per (n, features, threads) instead of once per k.
#
# Caps, all of them because the row is quadratic or worse in the sample count:
#   * single-tree MST   n <= FFCL_CAP_SAMPLES, features 2/3/10, k = 2 only
#   * KMedoids          n <= FFCL_CAP_SAMPLES, every feature count
#   * 10 features       MST / dendrogram / HDBSCAN only at n = 10 000: the WSPD-based references
#                       (pargeo, ArborX) are super-quadratic in the dimension, pargeo alone needs
#                       143 s per try for the seven 10 000 x 10-D sets and 474 s at 50 000
#
# Every row is written as one JSON object per line in the project's schema, so
# benchmark_references/scripts/aggregate_pargeo_matrix.py can merge them. A cell whose file already
# exists is skipped, which makes the script resumable.
#
# Environment:
#   FFCL_PYTHON        interpreter with numpy, scipy, sklearn and hdbscan (default: the venv under
#                      benchmark_references/.venv if it exists, else python3)
#   FFCL_TRIES         tries per measurement (default 3)
#   FFCL_SIZES         sample counts (default "10000 20000 50000")
#   FFCL_DIMS          feature counts (default "1 2 3 4 10")
#   FFCL_KS            mutual-reachability k values (default "2 5 10")
#   FFCL_MATRIX_THREADS thread counts (default "1 6")
#   FFCL_CAP_SAMPLES   sample cap for the single-tree MST and KMedoids rows (default 5000)
#   FFCL_MULTI_THREAD_RUNS whole runs per multi-thread row, best of, ranked by median (default 3)
#   FFCL_CPUS          explicit CPU list to pin to (default: one CPU per physical core)
set -euo pipefail

SER_BUILD="${1:?serial FFCL benchmark build directory}"
PAR_BUILD="${2:?parallel FFCL benchmark build directory}"
REFS_BUILD="${3:?benchmark_references build directory}"
OUT="${4:?output directory}"

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
BENCH="$REPO/benchmark/scripts"

# The reference virtual environment is the default interpreter when it exists: the Python rows need
# numpy, scipy, scikit-learn, hdbscan and scikit-learn-extra.
if [ -z "${FFCL_PYTHON:-}" ] && [ -x "$REPO/benchmark_references/.venv/bin/python" ]; then
    FFCL_PYTHON="$REPO/benchmark_references/.venv/bin/python"
fi

# shellcheck source=benchmark/scripts/bench_env.sh
. "$BENCH/bench_env.sh"

SIZES="${FFCL_SIZES:-10000 20000 50000}"
DIMS="${FFCL_DIMS:-1 2 3 4 10}"
KS="${FFCL_KS:-2 5 10}"
THREADS_LIST="${FFCL_MATRIX_THREADS:-1 6}"
CAP_SAMPLES="${FFCL_CAP_SAMPLES:-5000}"
MULTI_THREAD_RUNS="${FFCL_MULTI_THREAD_RUNS:-3}"
SINGLE_TREE_DIMS="2 3 10"
# Feature counts where the row is only measured at the smallest sample count.
HEAVY_10D_MAX_SAMPLES=10000

export FFCL_TRIES="${FFCL_TRIES:-3}"
# FFCL's core test is strictly `size() > min_samples` and its radius buffer includes the query sample,
# so min_samples = 4 is what matches the references' min_pts = 5.
export FFCL_DBSCAN_MIN_SAMPLES=4

ffcl_check_governor
mkdir -p "$OUT"

log() { printf '%s %s\n' "$(date +%H:%M:%S)" "$*" >&2; }

# ---------------------------------------------------------------- helpers ----

# run_ffcl <build> <threads> <out_file> <env assignments...> -- <workloads...>
# One ffcl.json per workload, concatenated into <out_file>. A row is the best of MULTI_THREAD_RUNS
# whole runs when it is measured on more than one thread.
run_ffcl() {
    local build="$1" threads="$2" out="$3"
    shift 3
    local envs=()
    while [ "$1" != "--" ]; do envs+=("$1"); shift; done
    shift
    local workloads=("$@")

    [ -s "$out" ] && { log "skip $(basename "$out")"; return 0; }

    local runs=1
    if [ "$threads" -gt 1 ]; then runs="$MULTI_THREAD_RUNS"; fi

    local tmpdir; tmpdir="$(mktemp -d)"
    local run_index workload
    for run_index in $(seq 1 "$runs"); do
        for workload in "${workloads[@]}"; do
            ffcl_spin
            ffcl_thread_env "$threads"
            env "${envs[@]}" FFCL_DATASETS_DIR="$INPUTS" FFCL_RESULTS_DIR="$tmpdir" \
                taskset -c "$(ffcl_cpus "$threads")" "$build/ffcl_benchmark" "$workload" >/dev/null 2>&1
            cat "$tmpdir/ffcl.json" >> "$tmpdir/run_${run_index}_${workload}.json"
        done
    done

    if [ "$runs" -eq 1 ]; then
        cat "$tmpdir"/run_1_*.json > "$out"
    else
        "$FFCL_PYTHON" "$BENCH/best_of_runs.py" --threads "$threads" "$tmpdir"/run_*.json > "$out"
    fi
    rm -rf "$tmpdir"
    log "ffcl $(basename "$out") $(wc -l < "$out") rows"
}

# run_ref <lib> <threads> <out_file> <k> -- <workloads...>
run_ref() {
    local lib="$1" threads="$2" out="$3" k="$4"
    shift 4
    if [ "$1" = "--" ]; then shift; fi
    local workloads=("$@")

    [ -s "$out" ] && { log "skip $(basename "$out")"; return 0; }

    local binary="$REFS_BUILD/refbench_$lib"
    [ -x "$binary" ] || { log "missing $binary, skipping $lib"; return 0; }

    local runs=1
    if [ "$threads" -gt 1 ]; then runs="$MULTI_THREAD_RUNS"; fi

    local tmpdir; tmpdir="$(mktemp -d)"
    local run_index workload
    for run_index in $(seq 1 "$runs"); do
        for workload in "${workloads[@]}"; do
            ffcl_spin
            ffcl_thread_env "$threads"
            taskset -c "$(ffcl_cpus "$threads")" "$binary" \
                --datasets "$INPUTS" --library "$lib" --workload "$workload" \
                --threads "$threads" --k "$k" >> "$tmpdir/run_${run_index}_${workload}.json" 2>> "$OUT/stderr.log" || {
                    log "FAILED $lib $workload k=$k t=$threads"; return 1; }
        done
    done

    if [ "$runs" -eq 1 ]; then
        cat "$tmpdir"/run_1_*.json > "$out"
    else
        "$FFCL_PYTHON" "$BENCH/best_of_runs.py" --threads "$threads" "$tmpdir"/run_*.json > "$out"
    fi
    rm -rf "$tmpdir"
    log "ref $(basename "$out") $(wc -l < "$out") rows"
}

# run_python <out_file> <stages...>; always one thread, always recorded as threads=1.
run_python() {
    local out="$1"; shift
    [ -s "$out" ] && { log "skip $(basename "$out")"; return 0; }

    local tmpdir; tmpdir="$(mktemp -d)"
    ffcl_spin
    OMP_NUM_THREADS=1 FFCL_DATASETS_DIR="$INPUTS" FFCL_RESULTS_DIR="$tmpdir" \
        FFCL_K_NEIGHBORS="$K" \
        taskset -c "$(ffcl_cpus 1)" "$FFCL_PYTHON" \
        "$REPO/benchmark_references/scripts/benchmark_reference.py" "$@" >/dev/null 2>> "$OUT/stderr.log" || {
            log "FAILED python $*"; rm -rf "$tmpdir"; return 1; }
    mv "$tmpdir/reference.json" "$out"
    rm -rf "$tmpdir"
    log "python $(basename "$out") $(wc -l < "$out") rows"
}

# Whether the expensive tree workloads are measured for this (n_samples, n_features) cell.
heavy_cell() {
    local n="$1" d="$2"
    if [ "$d" -ge 10 ] && [ "$n" -gt "$HEAVY_10D_MAX_SAMPLES" ]; then return 1; fi
    return 0
}

# ------------------------------------------------------------ main matrix ----

for d in $DIMS; do
    for n in $SIZES; do
        INPUTS="$REPO/benchmark/bin/datasets_n${n}_${d}d/inputs"
        if [ ! -d "$INPUTS" ]; then
            log "missing $INPUTS, skipping n=$n d=$d"
            continue
        fi
        heavy=0
        heavy_cell "$n" "$d" && heavy=1

        for t in $THREADS_LIST; do
            DIR="$OUT/n${n}_${d}d/t${t}"
            mkdir -p "$DIR/refs"

            # --- FFCL, k-independent workloads ---------------------------------
            run_ffcl "$SER_BUILD" "$t" "$DIR/ffcl_ser_t${t}_base.json" -- kdtree dbscan kmeans
            run_ffcl "$PAR_BUILD" "$t" "$DIR/ffcl_par_t${t}_base.json" -- kdtree dbscan kmeans
            # The radius row is kept in its own file so that the existing base files stay untouched.
            run_ffcl "$SER_BUILD" "$t" "$DIR/ffcl_ser_t${t}_radius.json" -- radius
            run_ffcl "$PAR_BUILD" "$t" "$DIR/ffcl_par_t${t}_radius.json" -- radius

            # --- references, k-independent workloads ---------------------------
            run_ref nanoflann "$t" "$DIR/refs/nanoflann_t${t}_base.json" 2 -- build knn
            run_ref flann     "$t" "$DIR/refs/flann_t${t}_base.json"     2 -- build knn
            run_ref pico_tree "$t" "$DIR/refs/pico_tree_t${t}_base.json" 2 -- build knn radius
            run_ref mlpack    "$t" "$DIR/refs/mlpack_t${t}_base.json"    2 -- build knn dbscan
            # ArborX's DBSCAN is grid based and refuses more than a handful of dimensions.
            if [ "$d" -le 4 ]; then
                run_ref arborx "$t" "$DIR/refs/arborx_t${t}_base.json" 2 -- build knn radius dbscan
            else
                run_ref arborx "$t" "$DIR/refs/arborx_t${t}_base.json" 2 -- build knn radius
            fi
            # pdbscan's grid needs at least two features.
            if [ "$d" -ge 2 ]; then
                run_ref pdbscan "$t" "$DIR/refs/pdbscan_t${t}_base.json" 2 -- dbscan
            fi

            # --- k-dependent workloads ----------------------------------------
            for k in $KS; do
                if [ "$heavy" -ne 1 ]; then continue; fi
                run_ffcl "$SER_BUILD" "$t" "$DIR/ffcl_ser_t${t}_k${k}.json" \
                    FFCL_K_NEIGHBORS="$k" FFCL_MST_STAGES=dual -- mst hdbscan
                run_ffcl "$PAR_BUILD" "$t" "$DIR/ffcl_par_t${t}_k${k}.json" \
                    FFCL_K_NEIGHBORS="$k" FFCL_MST_STAGES=dual -- mst hdbscan
                # The dendrogram and condensed stages, on a precomputed MST, in their own file so the
                # existing hdbscan rows are not re-measured.
                run_ffcl "$SER_BUILD" "$t" "$DIR/ffcl_ser_t${t}_tree_k${k}.json" \
                    FFCL_K_NEIGHBORS="$k" -- dendrogram
                run_ffcl "$PAR_BUILD" "$t" "$DIR/ffcl_par_t${t}_tree_k${k}.json" \
                    FFCL_K_NEIGHBORS="$k" -- dendrogram
                run_ref arborx "$t" "$DIR/refs/arborx_t${t}_k${k}.json" "$k" -- mst dendrogram hdbscan
                # pargeo instantiates hdbscan<dim>() for dim 2..20 only, and its WSPD collapses in
                # high dimension: at 10 features it needs ~143 s per try for the seven 10 000-sample
                # sets, so there it is measured at k = 2 only.
                if [ "$d" -ge 2 ] && { [ "$d" -lt 10 ] || [ "$k" -eq 2 ]; }; then
                    run_ref pargeo "$t" "$DIR/refs/pargeo_t${t}_k${k}.json" "$k" -- mst dendrogram hdbscan
                fi
                # mlpack's EMST is a plain Euclidean one, so k does not change it; it is measured in
                # the k-independent pass below instead.
            done
        done

        # mlpack's Euclidean EMST does not depend on k: one measurement, reused for every k.
        if [ "$heavy" -eq 1 ]; then
            run_ref mlpack 1 "$OUT/n${n}_${d}d/t1/refs/mlpack_t1_mst.json" 2 -- mst
        fi

        # --- Python references, one thread only ------------------------------
        K=2
        PYDIR="$OUT/n${n}_${d}d/t1/py"
        mkdir -p "$PYDIR"
        stages="kdtree dbscan kmeans"
        if [ "$n" -le "$CAP_SAMPLES" ]; then stages="$stages kmedoids"; fi
        run_python "$PYDIR/reference_t1_base.json" $stages

        for k in $KS; do
            if [ "$heavy" -ne 1 ]; then continue; fi
            K="$k"
            run_python "$PYDIR/reference_t1_k${k}.json" hdbscan
        done
    done
done

# --------------------------------------------------- capped single-tree MST ----

for d in $SINGLE_TREE_DIMS; do
    INPUTS="$REPO/benchmark/bin/datasets_n${CAP_SAMPLES}_${d}d/inputs"
    for t in $THREADS_LIST; do
        DIR="$OUT/n${CAP_SAMPLES}_${d}d/t${t}"
        mkdir -p "$DIR"
        # The dual-tree row at the same size is measured by the main matrix; here only the single-tree
        # step is needed, at the one k the cap allows.
        run_ffcl "$SER_BUILD" "$t" "$DIR/ffcl_ser_t${t}_single_k2.json" \
            FFCL_K_NEIGHBORS=2 FFCL_MST_STAGES=single -- mst
        run_ffcl "$PAR_BUILD" "$t" "$DIR/ffcl_par_t${t}_single_k2.json" \
            FFCL_K_NEIGHBORS=2 FFCL_MST_STAGES=single -- mst
    done
done

# --------------------------------------------------------------- KMedoids ----

for d in $DIMS; do
    INPUTS="$REPO/benchmark/bin/datasets_n${CAP_SAMPLES}_${d}d/inputs"
    [ -d "$INPUTS" ] || continue
    for t in $THREADS_LIST; do
        DIR="$OUT/n${CAP_SAMPLES}_${d}d/t${t}"
        mkdir -p "$DIR"
        run_ffcl "$SER_BUILD" "$t" "$DIR/ffcl_ser_t${t}_kmedoids.json" -- kmedoids
        run_ffcl "$PAR_BUILD" "$t" "$DIR/ffcl_par_t${t}_kmedoids.json" -- kmedoids
    done
    K=2
    PYDIR="$OUT/n${CAP_SAMPLES}_${d}d/t1/py"
    mkdir -p "$PYDIR"
    # sklearn_extra's PAM is quadratic: one try, or the seven 5 000-sample sets cost half an hour.
    FFCL_TRIES=1 run_python "$PYDIR/reference_t1_kmedoids.json" kmedoids
done

log "done: $OUT"
