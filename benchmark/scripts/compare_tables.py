#!/usr/bin/env python3
"""Render the ratio tables of a run_pairs.sh run.

    compare_tables.py --out DIR --pairs FILE --mode ffcl|refs [--threshold 1.05]
                      [--previous FILE] [--json FILE]

Inputs : <out>/r<rep>/{a,b}/cells/<key>.json   (run_pairs.sh)
Output : Markdown on stdout, and optionally the ratio summary as JSON

Every number is a **ratio measured in the same job**, never a millisecond count compared against a
stored one. A shared four-vCPU runner has no governor control and its neighbours come and go, so an
absolute time is only meaningful next to the time it was measured against.

* `--mode ffcl`: `b ÷ a`, i.e. head ÷ base. Below 1 is faster. Cells above `--threshold` are flagged.
* `--mode refs`: `b ÷ a`, i.e. library ÷ FFCL. Below 1 means the library is faster.

A cell is the geometric mean over its datasets of the per-dataset mean, in milliseconds, and the cell
value used here is the **median over the repetitions** — the same statistic the committed tables use
for a multi-thread row, applied to both sides so neither gets the lucky run.

Nothing here fails: a regression is reported, not raised. A four-vCPU shared runner cannot be a gate.
"""

import argparse
import glob
import json
import math
import os
import sys

SCRIPTS_DIR = os.path.dirname(os.path.realpath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(SCRIPTS_DIR))
sys.path.insert(0, SCRIPTS_DIR)
import matrix  # noqa: E402

# The libraries that are single threaded by construction, so a >1-thread column is a dash for them.
DATASETS = matrix.DATASETS


def expected_stage(library, algorithm):
    if library == "ffcl":
        return matrix.FFCL_ALGORITHMS[algorithm]
    return matrix.REFERENCE_ALGORITHMS[library][algorithm]


def cell_ms(path):
    """Geometric mean over the datasets of the per-dataset mean, in milliseconds.

    Only the row's own stage is averaged: a knn or radius file also holds the tree build the query ran
    against, and the build is the documented exception to the cumulative rule.
    """
    cell = matrix.parse_key(os.path.basename(path)[:-5])
    _, stage = expected_stage(cell["library"], cell["algorithm"])
    rows = [json.loads(line) for line in open(path) if line.strip()]
    rows = [row for row in rows if row.get("stage") == stage]
    if len(rows) != len(DATASETS):
        return None
    if any(row["mean"] <= 0 for row in rows):
        return None
    return math.exp(sum(math.log(row["mean"]) for row in rows) / len(rows)) * 1000.0


def median(values):
    values = sorted(values)
    if not values:
        return None
    middle = len(values) // 2
    if len(values) % 2:
        return values[middle]
    return 0.5 * (values[middle - 1] + values[middle])


def side_values(out_dir, side, key):
    """The per-repetition cell values of one side, as a list of ms (None where a repetition failed)."""
    values = []
    for path in sorted(glob.glob(os.path.join(out_dir, "r*", side, "cells", key + ".json"))):
        values.append(cell_ms(path))
    return values


def read_pairs(path):
    pairs = []
    with open(path) as stream:
        for line in stream:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            a_key, b_key = line.split()
            pairs.append((a_key, b_key))
    return pairs


def ratio_of(out_dir, a_key, b_key):
    """(a_ms, b_ms, b/a, repetitions) for one pair, with the median over the repetitions."""
    a_values = [value for value in side_values(out_dir, "a", a_key) if value is not None]
    b_values = [value for value in side_values(out_dir, "b", b_key) if value is not None]
    a_ms = median(a_values)
    b_ms = median(b_values)
    if not a_ms or not b_ms:
        return None, None, None, min(len(a_values), len(b_values))
    return a_ms, b_ms, b_ms / a_ms, min(len(a_values), len(b_values))


def fmt_ms(value):
    if value is None:
        return "—"
    if value >= 100:
        return f"{value:.0f}"
    if value >= 10:
        return f"{value:.1f}"
    if value >= 1:
        return f"{value:.2f}"
    return f"{value:.3f}"


def fmt_ratio(value, flag=None):
    if value is None:
        return "—"
    text = f"{value:.2f}"
    if flag == "regression":
        return f"**{text}** ⚠"
    if flag == "better":
        return f"*{text}*"
    return text


def workload_label(cell):
    if cell["k"]:
        return f"{cell['algorithm']} k={cell['k']}"
    return cell["algorithm"]


def ffcl_tables(out_dir, pairs, threshold):
    """One table per dimension: rows are workloads, columns the (n, threads) combinations."""
    cells = {}
    for a_key, _ in pairs:
        cell = matrix.parse_key(a_key)
        a_ms, b_ms, ratio, reps = ratio_of(out_dir, a_key, a_key)
        cells[(cell["algorithm"], cell["k"], cell["dim"], cell["n"], cell["threads"])] = (a_ms, b_ms, ratio, reps)

    # newest sample count first, one thread before several
    columns = sorted(
        {(cell["n"], cell["threads"]) for cell in (matrix.parse_key(k) for k, _ in pairs)},
        key=lambda column: (-column[0], column[1]),
    )
    lines = []
    regressions = []
    for dim in sorted({key[2] for key in cells}):
        rows = [key for key in cells if key[2] == dim]
        if not rows:
            continue
        lines.append(f"#### {dim}-D\n")
        header = "| workload | " + " | ".join(f"n={n} t={t}" for n, t in columns) + " |"
        lines.append(header)
        lines.append("|---" * (len(columns) + 1) + "|")
        for algorithm in matrix.ROW_ORDER:
            for k in sorted({key[1] for key in rows if key[0] == algorithm}):
                label = f"{algorithm} k={k}" if k else algorithm
                values = []
                for n, threads in columns:
                    entry = cells.get((algorithm, k, dim, n, threads))
                    if entry is None:
                        values.append("—")
                        continue
                    _, _, ratio, _ = entry
                    flag = "regression" if ratio is not None and ratio > threshold else None
                    if flag:
                        regressions.append((ratio, algorithm, k, dim, n, threads))
                    values.append(fmt_ratio(ratio, flag))
                lines.append(f"| {label} | " + " | ".join(values) + " |")
        lines.append("")
    return lines, regressions


def refs_tables(out_dir, pairs, threshold):
    """One table per (dimension, threads): rows are workloads, columns the reference libraries."""
    cells = {}
    libraries = []
    for a_key, b_key in pairs:
        ref = matrix.parse_key(b_key)
        a_ms, b_ms, ratio, reps = ratio_of(out_dir, a_key, b_key)
        cells[(ref["algorithm"], ref["k"], ref["dim"], ref["threads"], ref["library"])] = (a_ms, b_ms, ratio, reps)
        if ref["library"] not in libraries:
            libraries.append(ref["library"])
    libraries.sort(key=lambda name: matrix.SELECTED_REFERENCES_ORDER.index(name))

    # The dimensions and thread counts the run actually used, not the matrix defaults: the runner
    # clamps the thread count to the host, so a six-thread matrix produces four-thread tables here.
    dims = sorted({key[2] for key in cells})
    thread_counts = sorted({key[3] for key in cells})
    lines = []
    for dim in dims:
        for threads in thread_counts:
            rows = [key for key in cells if key[2] == dim and key[3] == threads]
            if not rows:
                continue
            lines.append(f"#### {dim}-D, {threads} thread{'s' if threads > 1 else ''}\n")
            lines.append("| workload | ffcl | " + " | ".join(matrix.SHORT[name] for name in libraries) + " |")
            lines.append("|---" * (len(libraries) + 2) + "|")
            for algorithm in matrix.ROW_ORDER:
                for k in sorted({key[1] for key in rows if key[0] == algorithm}):
                    label = f"{algorithm} k={k}" if k else algorithm
                    values = ["1.00"]
                    for library in libraries:
                        entry = cells.get((algorithm, k, dim, threads, library))
                        values.append("—" if entry is None else fmt_ratio(entry[2]))
                    lines.append(f"| {label} | " + " | ".join(values) + " |")
            lines.append("")
    return lines


def summary(out_dir, pairs, mode):
    """The ratios as a flat dict, so the next run can be compared against this one."""
    ratios = {}
    for a_key, b_key in pairs:
        _, _, ratio, _ = ratio_of(out_dir, a_key, b_key)
        if ratio is None:
            continue
        if mode == "ffcl":
            cell = matrix.parse_key(a_key)
            name = f"{cell['algorithm']} k={cell['k']}, {cell['dim']}-D, n={cell['n']}, {cell['threads']}t"
        else:
            cell = matrix.parse_key(b_key)
            name = f"{cell['library']} {cell['algorithm']} k={cell['k']}, {cell['dim']}-D, {cell['threads']}t"
        ratios[name] = ratio
    return ratios


def movers(current, previous, limit=12):
    """The cells whose ratio moved most against the previous run of the same job."""
    moved = []
    for name, ratio in current.items():
        if name not in previous or not previous[name]:
            continue
        change = ratio / previous[name] - 1.0
        moved.append((abs(change), change, name, previous[name], ratio))
    moved.sort(reverse=True)
    return moved[:limit]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, help="run_pairs.sh output directory")
    parser.add_argument("--pairs", required=True, help="the pairs file the run used")
    parser.add_argument("--mode", choices=["ffcl", "refs"], required=True)
    parser.add_argument("--threshold", type=float, default=1.05, help="flag a ratio above this (ffcl mode)")
    parser.add_argument("--previous", help="JSON summary of the previous run of the same job")
    parser.add_argument("--json", help="write the ratio summary here")
    parser.add_argument("--title", default="benchmark", help="heading of the report")
    args = parser.parse_args()

    pairs = read_pairs(args.pairs)
    lines = [f"### {args.title}\n"]
    note = os.path.join(args.out, "note.txt")
    if os.path.exists(note) and os.path.getsize(note) > 0:
        lines.append(open(note).read().strip() + "\n")
    cells = [matrix.parse_key(a_key) for a_key, _ in pairs]
    threads = sorted({cell["threads"] for cell in cells})
    dims = sorted({cell["dim"] for cell in cells})
    repetitions = len(glob.glob(os.path.join(args.out, "r*")))
    lines.append(
        f"{len(pairs)} cells, {repetitions} repetition{'s' if repetitions != 1 else ''}, "
        f"{len(dims)} dimension{'s' if len(dims) != 1 else ''} "
        f"({', '.join(str(dim) for dim in dims)}), threads {', '.join(str(t) for t in threads)}. "
        "Ratios are measured in this job only; absolute times are not comparable across runs."
    )
    failed = os.path.join(args.out, "failed")
    if os.path.exists(failed) and os.path.getsize(failed) > 0:
        count = sum(1 for _ in open(failed))
        lines.append(f"\n{count} cell run(s) failed and are shown as a dash; see the job log.")
    lines.append("")

    if args.mode == "ffcl":
        table_lines, regressions = ffcl_tables(args.out, pairs, args.threshold)
        lines.extend(table_lines)
        lines.append(f"#### Regressions above {args.threshold:.2f}×\n")
        if regressions:
            for ratio, algorithm, k, dim, n, threads in sorted(regressions, reverse=True):
                label = f"{algorithm} k={k}" if k else algorithm
                lines.append(f"- {label}, {dim}-D, n={n}, {threads} thread(s): **{ratio:.2f}×**")
        else:
            lines.append(f"None. Every cell came in at or below {args.threshold:.2f}× base.")
    else:
        lines.extend(refs_tables(args.out, pairs, args.threshold))
        if args.previous and os.path.exists(args.previous):
            previous = json.load(open(args.previous)).get("ratios", {})
            current = summary(args.out, pairs, args.mode)
            moved = movers(current, previous)
            lines.append("#### Moved since the previous run\n")
            if moved:
                lines.append("| cell | before | now | change |")
                lines.append("|---|---|---|---|")
                for _, change, name, before, now in moved:
                    lines.append(f"| {name} | {before:.2f} | {now:.2f} | {change:+.0%} |")
            else:
                lines.append("Nothing moved by more than the noise floor.")
        else:
            lines.append(
                "#### Moved since the previous run\n\nNo stored result from an earlier run of this job "
                "was restored, so this run is the baseline."
            )
    lines.append("")

    if args.json:
        with open(args.json, "w") as stream:
            json.dump({"mode": args.mode, "ratios": summary(args.out, pairs, args.mode)}, stream, indent=1)

    print("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
