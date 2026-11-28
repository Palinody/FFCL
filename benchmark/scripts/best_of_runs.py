#!/usr/bin/env python3
"""Merge several runs of the same measurements, keeping the fastest row per dataset.

A parallel run is fragile: ArborX, pdbscan and pargeo keep all their threads waiting on each other, so
when another process takes over one pinned core a single try becomes 10 to 100 times slower, and a mean
over the harness's own tries cannot absorb that. Running the whole workload several times and keeping
the fastest run per (library, algorithm, stage, dataset) does absorb it, and the winning row still
carries the mean and median of its own tries.

Rows are ranked by their median, not their mean: one disturbed try out of three moves the mean by a
factor, the median not at all, so the median picks the run that was actually clean.

    best_of_runs.py --threads 6 run_1.json run_2.json run_3.json > merged.json

Every input file uses the project's one-JSON-object-per-line schema.
"""

import argparse
import json
import sys


def read_rows(paths):
    rows = []
    for path in paths:
        with open(path) as stream:
            rows.extend(json.loads(line) for line in stream if line.strip())
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, required=True, help="thread count recorded on every row")
    parser.add_argument("inputs", nargs="+", help="one JSON-lines file per run")
    args = parser.parse_args()

    best = {}
    order = []
    for row in read_rows(args.inputs):
        # the reference binaries write a {"info": ...} header line into the same file
        if "library" not in row:
            continue
        key = (row["library"], row["algorithm"], row["stage"], row["dataset"])
        if key not in best:
            order.append(key)
            best[key] = row
        elif row["median"] < best[key]["median"]:
            best[key] = row

    for key in order:
        row = best[key]
        row["threads"] = args.threads
        if len(args.inputs) > 1:
            note = row.get("note") or ""
            row["note"] = f"{note}; best of {len(args.inputs)} runs" if note else f"best of {len(args.inputs)} runs"
        print(json.dumps(row))


if __name__ == "__main__":
    sys.exit(main())
