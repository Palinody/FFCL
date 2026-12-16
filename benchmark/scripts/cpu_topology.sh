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
# macOS has neither lscpu nor taskset: there is no pinning to do, so `ffcl_pin` runs the command
# unpinned and the CPU list is only used to count cores.
#
# shellcheck shell=bash

# One CPU per physical core, in topology order.
ffcl_topology_cpus() {
    if command -v lscpu >/dev/null 2>&1; then
        # lscpu -p prints one "CPU,CORE,SOCKET" line per hardware thread; keep the first CPU of every
        # distinct core.
        lscpu -p=CPU,CORE,SOCKET 2>/dev/null |
            awk -F, '!/^#/ && !seen[$2 "," $3]++ { print $1 }'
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

# The index-th CPU of the topology list, 0-based. The parallel single-thread phase of run_pairs.sh
# gives every worker its own core this way.
ffcl_core() {
    ffcl_cpus 1024 | tr ',' '\n' | sed -n "$(($1 + 1))p"
}

# How many CPUs the machine really has, and how many threads a row may use. A shared four-vCPU CI
# runner cannot run a six-thread row: it would oversubscribe, and the time would measure the scheduler
# rather than the code. `min(requested, available)` keeps the row, at the width the host can honour.
ffcl_available_cpus() {
    local count=""
    if [ -n "${FFCL_CPUS:-}" ]; then
        count="$(printf '%s\n' $FFCL_CPUS | grep -c .)"
    elif command -v nproc >/dev/null 2>&1; then
        count="$(nproc)"
    elif command -v sysctl >/dev/null 2>&1; then
        # macOS: every CPU is its own core and there is no SMT to split
        count="$(sysctl -n hw.ncpu 2>/dev/null || true)"
    elif command -v getconf >/dev/null 2>&1; then
        count="$(getconf _NPROCESSORS_ONLN 2>/dev/null || true)"
    fi
    case "$count" in
        '' | *[!0-9]*) count=1 ;;
    esac
    [ "$count" -gt 0 ] || count=1
    printf '%s\n' "$count"
}

ffcl_max_threads() {
    local available
    available="$(ffcl_available_cpus)"
    if [ -n "${FFCL_MAX_THREADS:-}" ]; then
        available="$FFCL_MAX_THREADS"
    elif [ -n "${OMP_NUM_THREADS:-}" ]; then
        available="$OMP_NUM_THREADS"
    fi
    printf '%s\n' "$available"
}

# Run a command pinned to <cpus>, or unpinned where taskset does not exist (macOS).
ffcl_pin() {
    local cpus="$1"
    shift
    if command -v taskset >/dev/null 2>&1 && [ -n "$cpus" ]; then
        taskset -c "$cpus" "$@"
    else
        "$@"
    fi
}
