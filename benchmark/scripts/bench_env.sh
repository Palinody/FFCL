#!/bin/bash
# Shared benchmark environment: CPU topology, the busy-wait between runs, the Python interpreter and
# the OpenMP settings every row is measured with.
#
#   FFCL_PYTHON  interpreter for the Python runners (default: python3); the reference runners need
#                the packages listed in benchmark_references/README.md
#   FFCL_CPUS    explicit CPU list to pin to, e.g. "0 2 4 6 8 10" (default: one CPU per physical
#                core, read from the machine's topology by cpu_topology.sh)
#   FFCL_SPIN_SECONDS  busy-wait before a run (default: 1, may be fractional). The CI runner sets it
#                lower: its runs are back to back, so the core never has time to go idle anyway.
#
# Sourced by benchmark/scripts/run_cells.sh and benchmark_references/scripts/run_cells.sh.
#
# shellcheck shell=bash

FFCL_PYTHON="${FFCL_PYTHON:-python3}"

# shellcheck source=benchmark/scripts/cpu_topology.sh
. "$(dirname "${BASH_SOURCE[0]}")/cpu_topology.sh"

# One second of busy work on the first pinned CPU, so the next run does not start on an idling core.
# EPOCHREALTIME is read in microseconds with the decimal point stripped, which keeps the loop fork
# free; LC_ALL=C keeps the separator a dot.
ffcl_spin() {
    local micros
    micros="$(awk -v seconds="${FFCL_SPIN_SECONDS:-1}" 'BEGIN { printf "%d", seconds * 1000000 }')"
    [ "$micros" -gt 0 ] || return 0
    ffcl_pin "$(ffcl_first_cpu)" bash -c "
        export LC_ALL=C
        end=\$(( \${EPOCHREALTIME/./} + $micros ))
        while [ \$(( \${EPOCHREALTIME/./} )) -lt \$end ]; do :; done"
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
