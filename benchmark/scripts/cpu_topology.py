"""Physical core and hardware thread counts, read from the machine's topology.

The runners pin a t-thread measurement to t *physical* cores (benchmark/scripts/cpu_topology.sh), so
the tables have to say how many there are and whether SMT is on. Hard-coding "6 cores, no SMT" made
the published header machine-specific.
"""

import subprocess
import sys


def _sysctl_int(key):
    try:
        return int(subprocess.check_output(["sysctl", "-n", key], text=True, stderr=subprocess.DEVNULL).strip())
    except (OSError, ValueError, subprocess.CalledProcessError):
        return None


def topology():
    """(physical cores, hardware threads), or None when topology cannot be read."""
    if sys.platform == "darwin":
        cores = _sysctl_int("hw.physicalcpu")
        threads = _sysctl_int("hw.logicalcpu")
        if cores and threads:
            return cores, threads
        return None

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
    if sys.platform == "darwin":
        p_cores = _sysctl_int("hw.perflevel0.physicalcpu")
        e_cores = _sysctl_int("hw.perflevel1.physicalcpu")
        if p_cores and e_cores and (p_cores + e_cores == cores):
            return f"{cores} physical cores ({p_cores}P + {e_cores}E), {threads} hardware threads ({smt})"
    return f"{cores} physical cores, {threads} hardware threads ({smt})"
