#!/bin/bash
# Runs a cell list twice, alternating the two sides, and keeps every repetition.
#
#   benchmark/scripts/run_pairs.sh <a_build> <b_build> <pairs_file> <out_dir> [repetitions]
#
# <pairs_file> holds one "<a_key> <b_key>" line per comparison; `matrix.py pairs-ffcl` and
# `matrix.py pairs-refs` produce them. <a_build> is always an FFCL MODE=benchmark build. <b_build> is
# either the second FFCL build (pairs-ffcl: base against head) or the benchmark_references build
# (pairs-refs: FFCL against a reference library); the library field of b_key decides which executable
# runs.
#
# Why alternating. A shared CI runner has no CPU governor control and its neighbours come and go, so an
# absolute millisecond count means nothing on its own. What survives the noise is a ratio between two
# measurements taken minutes apart in the same job, and only if the two sides see the same conditions.
# The pair is therefore run back to back, and the order flips every repetition (a then b, b then a, ...)
# so that a drift over the run — a warmer machine, a neighbour starting up — lands on both sides
# instead of on one.
#
# Threads are clamped to what the host has (see ffcl_max_threads): a six-thread row on a four-vCPU
# runner runs at four, on both sides, and the effective pairs file records the width actually used.
#
# With FFCL_JOBS > 1 the single-thread cells run that many at a time, one per core, and the
# multi-thread cells run afterwards one at a time on the cores they need. That is a CI-only shortcut:
# the default is 1, which is the serial order the committed tables were measured in.
#
# Output, one file per cell and repetition:
#
#   <out_dir>/r<rep>/a/cells/<a_key>.json
#   <out_dir>/r<rep>/b/cells/<b_key>.json
#   <out_dir>/pairs.effective   the pairs with the clamped thread counts
#   <out_dir>/note              what was clamped, for the report
#   <out_dir>/failed            the cells that could not run
#
# A cell that fails is listed in <out_dir>/failed and does not stop the run: a reference library that
# refuses a dimension is a dash in the report, not a red job.
#
# The reference pairs share their FFCL partner: every library measured against `ffcl__dbscan__...`
# names the same a_key, so the baseline is run once per repetition and reused. That is the point of
# the pairing — one baseline, many candidates, all in the same session.
#
# Environment:
#   FFCL_DATASETS_ROOT   directory holding datasets_n<n>_<dim>d/inputs (default: <repo>/benchmark/bin)
#   FFCL_PYTHON          interpreter for the Python references (default: benchmark_references/.venv/bin/python
#                        when it exists, else python3)
#   FFCL_CPUS            explicit CPU list to pin to (default: one CPU per physical core)
#   FFCL_JOBS            single-thread cells in flight at once (default: 1)
#   FFCL_MAX_THREADS     widest row to run (default: the CPU count, or OMP_NUM_THREADS when set)
#   FFCL_TRIES           tries per dataset (default: the harness's 3)
#   FFCL_SPIN_SECONDS    busy-wait before each run (default: 1; skipped when FFCL_JOBS > 1)
#   FFCL_FORCE=1         re-run cells that already have a file
set -euo pipefail

A_BUILD="${1:?a build directory (FFCL)}"
B_BUILD="${2:?b build directory (FFCL or benchmark_references)}"
PAIRS="${3:?pairs file}"
OUT="${4:?output directory}"
REPS="${5:-3}"

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
DATASETS_ROOT="${FFCL_DATASETS_ROOT:-$REPO/benchmark/bin}"
JOBS="${FFCL_JOBS:-1}"

if [ -z "${FFCL_PYTHON:-}" ] && [ -x "$REPO/benchmark_references/.venv/bin/python" ]; then
    FFCL_PYTHON="$REPO/benchmark_references/.venv/bin/python"
fi
FFCL_PYTHON="${FFCL_PYTHON:-python3}"

# shellcheck source=benchmark/scripts/bench_env.sh
. "$REPO/benchmark/scripts/bench_env.sh"

mkdir -p "$OUT"
: >"$OUT/failed"

# KMeans and KMedoids seed their generator from the hardware and otherwise move by 15 to 30% between
# identical runs. A base-against-head ratio is meaningless on a random starting point, so every run
# here starts from the same fixed one. The committed tables keep the random start; this is a
# comparison, not a measurement of the algorithm's spread.
export FFCL_FIXED_INIT="${FFCL_FIXED_INIT:-1}"

MAX_THREADS="$(ffcl_max_threads)"
EFFECTIVE="$OUT/pairs.effective"
: >"$EFFECTIVE"
: >"$OUT/note"

# Clamp the thread field of a cell key, keeping every other field.
clamp_key() {
    local key="$1" threads
    threads="$(printf '%s' "$key" | sed -E 's/.*__t([0-9]+)__.*/\1/')"
    if [ "$threads" -gt "$MAX_THREADS" ]; then
        printf '%s' "$key" | sed -E "s/__t${threads}__/__t${MAX_THREADS}__/"
        printf '%s %s\n' "$threads" "$MAX_THREADS" >>"$OUT/note"
    else
        printf '%s' "$key"
    fi
}

while read -r a_key b_key; do
    [ -n "${a_key:-}" ] || continue
    a_effective="$(clamp_key "$a_key")"
    b_effective="$(clamp_key "$b_key")"
    printf '%s %s\n' "$a_effective" "$b_effective" >>"$EFFECTIVE"
done <"$PAIRS"

if [ -s "$OUT/note" ]; then
    requested="$(cut -d' ' -f1 "$OUT/note" | sort -u | paste -sd, -)"
    echo "note: ${requested}-thread rows run at ${MAX_THREADS} threads; the runner has $(ffcl_available_cpus) CPUs" |
        tee "$OUT/note.txt"
else
    : >"$OUT/note.txt"
fi

# One cell on one side. <side> is a or b, <build> the directory its executables live in. <cpus> is the
# CPU list to pin to, or empty when the caller already pinned the whole worker.
run_cell() {
    local side="$1" build="$2" key="$3" cpus="${4:-}"
    local library="${key%%__*}"
    local threads
    threads="$(printf '%s' "$key" | sed -E 's/.*__t([0-9]+)__.*/\1/')"
    local dim n
    dim="$(printf '%s' "$key" | sed -E 's/.*__d([0-9]+)__.*/\1/')"
    n="$(printf '%s' "$key" | sed -E 's/.*__n([0-9]+)__.*/\1/')"
    local datasets="$DATASETS_ROOT/datasets_n${n}_${dim}d/inputs"
    local cells="$OUT/r${rep}/${side}/cells"

    mkdir -p "$cells"
    if [ -s "$cells/$key.json" ] && [ "${FFCL_FORCE:-0}" != "1" ]; then
        return 0
    fi

    # the spin keeps an idle core awake; a pinned parallel worker is never idle
    [ "$JOBS" -gt 1 ] || ffcl_spin
    ffcl_thread_env "$threads"

    local status=0
    if [ "$library" = "ffcl" ]; then
        FFCL_DATASETS_DIR="$datasets" FFCL_RESULTS_DIR="$OUT/r${rep}/${side}" \
            ffcl_pin "$cpus" "$build/ffcl_benchmark" cell "$key" >/dev/null || status=$?
    else
        case "$library" in
            sklearn | scipy | hdbscan | sklearn_extra)
                FFCL_DATASETS_DIR="$datasets" \
                    "$FFCL_PYTHON" "$REPO/benchmark_references/scripts/benchmark_reference.py" \
                    --cell "$key" --cells-dir "$cells" >/dev/null || status=$?
                ;;
            *)
                ffcl_pin "$cpus" "$build/refbench_$library" \
                    --cell "$key" --cells-dir "$cells" --datasets "$datasets" >/dev/null || status=$?
                ;;
        esac
    fi

    if [ "$status" -ne 0 ]; then
        printf '%s %s\n' "$side" "$key" >>"$OUT/failed"
        rm -f "$cells/$key.json"
    fi
}

# One pair, both sides, in the order this repetition asks for.
run_pair() {
    local a_key="$1" b_key="$2" rep="$3" cpus="${4:-}"
    if [ $((rep % 2)) -eq 1 ]; then
        run_cell a "$A_BUILD" "$a_key" "$cpus"
        run_cell b "$B_BUILD" "$b_key" "$cpus"
    else
        run_cell b "$B_BUILD" "$b_key" "$cpus"
        run_cell a "$A_BUILD" "$a_key" "$cpus"
    fi
}

# The pairs whose thread count is one, and the rest. The single-thread ones are the ones that can
# share the machine; the others need whole cores.
single_thread_pairs() { awk '$1 ~ /__t1__/ { print }' "$EFFECTIVE"; }
multi_thread_pairs() { awk '$1 !~ /__t1__/ { print }' "$EFFECTIVE"; }

ffcl_check_governor

for rep in $(seq 1 "$REPS"); do
    # --- single-thread cells, FFCL_JOBS at a time, one core each -------------------------------------
    if [ "$JOBS" -gt 1 ]; then
        worker=0
        while [ "$worker" -lt "$JOBS" ]; do
            core="$(ffcl_core "$worker")"
            single_thread_pairs | awk -v w="$worker" -v n="$JOBS" 'NR % n == w' |
                while read -r a_key b_key; do
                    run_pair "$a_key" "$b_key" "$rep" "$core"
                done &
            worker=$((worker + 1))
        done
        wait
    else
        while read -r a_key b_key; do
            run_pair "$a_key" "$b_key" "$rep" "$(ffcl_cpus 1)"
        done < <(single_thread_pairs)
    fi

    # --- multi-thread cells, one at a time on the cores they ask for ---------------------------------
    while read -r a_key b_key; do
        threads="$(printf '%s' "$a_key" | sed -E 's/.*__t([0-9]+)__.*/\1/')"
        run_pair "$a_key" "$b_key" "$rep" "$(ffcl_cpus "$threads")"
    done < <(multi_thread_pairs)

    echo "  repetition $rep done ($(wc -l <"$OUT/failed") failed so far)"
done

echo "done: $OUT ($(wc -l <"$OUT/failed") failed)"
