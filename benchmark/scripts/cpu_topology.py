"""Physical core and hardware thread counts, read from the machine's topology.

The runners pin a t-thread measurement to t *physical* cores (benchmark/scripts/cpu_topology.sh), so
the tables have to say how many there are and whether SMT is on. Hard-coding "6 cores, no SMT" made
the published header machine-specific.
"""

import subprocess


def topology():
    """(physical cores, hardware threads), or None when lscpu cannot be read."""
    try:
        output = subprocess.check_output(["lscpu", "-p=CPU,CORE,SOCKET"], text=True, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.CalledProcessError):
        return None

    rows = [line.split(",") for line in output.splitlines() if line and not line.startswith("#")]
    if not rows:
        return None

    # one row per hardware thread; a physical core is a distinct (core, socket) pair
    cores = {(row[1], row[2]) for row in rows}
    return len(cores), len(rows)


def description():
    """Human readable topology, for the context section of the generated tables."""
    counts = topology()
    if counts is None:
        return "unknown topology"

    cores, threads = counts
    smt = "SMT on" if threads > cores else "no SMT"
    return f"{cores} physical cores, {threads} hardware threads ({smt})"
