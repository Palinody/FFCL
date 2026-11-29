#!/bin/bash
# Shared benchmark environment: CPU topology, the busy-wait between runs, the Python interpreter and
# the OpenMP settings every row is measured with.
#
#   FFCL_PYTHON  interpreter for the Python runners (default: python3); the reference runners need
#                the packages listed in benchmark_references/README.md
#   FFCL_CPUS    explicit CPU list to pin to, e.g. "0 2 4 6 8 10" (default: one CPU per physical
#                core, read from the machine's topology by cpu_topology.sh)
#
# Sourced by benchmark/scripts/run_matrix.sh and the runners in benchmark_references/scripts/.
#
# shellcheck shell=bash

FFCL_PYTHON="${FFCL_PYTHON:-python3}"

# shellcheck source=benchmark/scripts/cpu_topology.sh
. "$(dirname "${BASH_SOURCE[0]}")/cpu_topology.sh"

# One second of busy work on the first pinned CPU, so the next run does not start on an idling core.
ffcl_spin() {
    taskset -c "$(ffcl_first_cpu)" bash -c 'end=$((SECONDS+1)); while [ $SECONDS -lt $end ]; do :; done'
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
