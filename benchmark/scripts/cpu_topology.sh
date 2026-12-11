#!/bin/bash
# CPU selection for the pinned benchmark runs, shared by the runner scripts.
#
# A t-thread run has to land on t physical cores. On a machine with SMT, CPUs 0 and 1 are usually the
# two hardware threads of one core, so pinning to "0-(t-1)" would put a 6-thread run on 3 cores.
# `ffcl_cpus <threads>` therefore returns one hardware thread per physical core, read from the
# machine's topology.
#
#   FFCL_CPUS="0 2 4 6 8 10"   use this CPU list instead of the detected one
#
# shellcheck shell=bash

# One CPU per physical core, in topology order.
ffcl_topology_cpus() {
    if command -v lscpu >/dev/null 2>&1; then
        # lscpu -p prints one "CPU,CORE,SOCKET" line per hardware thread; keep the first CPU of every
        # distinct core.
        lscpu -p=CPU,CORE,SOCKET 2>/dev/null |
            awk -F, '!/^#/ && !seen[$2 "," $3]++ { print $1 }'
    elif command -v sysctl >/dev/null 2>&1; then
        local cores
        cores="$(sysctl -n hw.physicalcpu 2>/dev/null || true)"
        if [ -n "$cores" ] && [ "$cores" -gt 0 ]; then
            seq 0 $((cores - 1))
        fi
    fi
}

# Comma separated CPU list for <threads> threads.
ffcl_cpus() {
    local threads="$1"
    local cpus

    if [ -n "${FFCL_CPUS:-}" ]; then
        cpus="$FFCL_CPUS"
    else
        cpus="$(ffcl_topology_cpus | tr '\n' ' ')"
    fi
    # fall back to the first CPUs if the topology could not be read
    if [ -z "${cpus// /}" ]; then
        cpus="$(seq 0 $((threads - 1)) | tr '\n' ' ')"
    fi
    printf '%s\n' $cpus | head -n "$threads" | paste -sd, -
}

# Single CPU used for the busy-wait between runs.
ffcl_first_cpu() {
    ffcl_cpus 1
}
