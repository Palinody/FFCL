#!/bin/bash
# Shared benchmark environment: CPU topology, the busy-wait between runs, the Python interpreter and
# the OpenMP settings every row is measured with.
#
#   FFCL_PYTHON  interpreter for the Python runners (default: python3); the reference runners need
#                the packages listed in benchmark_references/README.md
#   FFCL_CPUS    explicit CPU list to pin to, e.g. "0 2 4 6 8 10" (default: one CPU per physical
#                core, read from the machine's topology by cpu_topology.sh)
#
# Sourced by benchmark/scripts/run_cells.sh and benchmark_references/scripts/run_cells.sh.
#
# shellcheck shell=bash

FFCL_PYTHON="${FFCL_PYTHON:-python3}"

# shellcheck source=benchmark/scripts/cpu_topology.sh
. "$(dirname "${BASH_SOURCE[0]}")/cpu_topology.sh"

# Pin a command to <threads> physical cores when taskset is available (Linux).
# macOS does not expose userland hard CPU pinning, so the command runs directly there.
ffcl_pin() {
    local threads="$1"
    shift
    if command -v taskset >/dev/null 2>&1; then
        taskset -c "$(ffcl_cpus "$threads")" "$@"
    else
        "$@"
    fi
}

# One second of busy work on the first pinned CPU, so the next run does not start on an idling core.
ffcl_spin() {
    ffcl_pin 1 bash -c 'end=$((SECONDS+1)); while [ $SECONDS -lt $end ]; do :; done'
}

# Thread settings for a row measured on <threads> threads. OpenMP reads OMP_NUM_THREADS, parlay reads
# PARLAY_NUM_THREADS and the FFCL harness reads FFCL_THREADS. OMP_PROC_BIND keeps the OpenMP threads
# on the CPUs taskset picked: left to float they migrate and the spin-wait barrier then costs
# milliseconds, which makes short parallel regions lose.
ffcl_thread_env() {
    local threads="$1"
    export OMP_NUM_THREADS="$threads"
    export OMP_PROC_BIND=true
    export OMP_PLACES=cores
    if [ "$(uname -s)" = "Darwin" ]; then
        # Homebrew libomp defaults to KMP_BLOCKTIME=0ms on macOS, putting worker threads to sleep
        # after every parallel region and inflating short loops (e.g. KMeans Hamerly) by 2 to 3x.
        # Match the Linux libomp and libgomp active wait window (200 ms) unless the caller overrides it.
        export KMP_BLOCKTIME="${KMP_BLOCKTIME:-200}"
    fi
    export PARLAY_NUM_THREADS="$threads"
    export FFCL_THREADS="$threads"
}

# The tables are only comparable at a fixed clock.
ffcl_check_governor() {
    local governor
    governor="$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || true)"
    if [ -n "$governor" ] && [ "$governor" != "performance" ]; then
        echo "warning: CPU governor is '$governor', not 'performance'; timings will not be comparable" >&2
    fi
}
