"""Render benchmark_references/README.md or a snapshot comparison report from cell files.

Inputs : benchmark/bin/results/cells/<key>.json             (ffcl_benchmark)
         benchmark_references/bin/results/cells/<key>.json  (refbench_* and benchmark_reference.py)
         or --from-snapshot <path>.json                     (a committed machine snapshot)
Output : benchmark_references/README.md (default on Linux)
         benchmark_references/local_results.md (default outside Linux unless --output is given)

Every table cell is **library time ÷ FFCL time**: `< 1` means the library is faster, `> 1` means it
is slower, and FFCL's own column is `1.00`. The FFCL cell also carries the absolute FFCL ms and the
winner cell the winner's absolute ms, so any number in a row is recoverable:

    winner_ms = winner_ratio * ffcl_ms

A cell file holds one JSON measurement per dataset; a table cell is the geometric mean of those
per-dataset means, in milliseconds. Nothing here re-runs anything.

This pass measures the reference libraries in matrix.SELECTED_REFERENCES: the two best per workload
family plus `clustering` (DBSCAN, the whole HDBSCAN family, KMeans) and `eleobert` (sequential 2-D/3-D
DBSCAN). The other adapters still build and can be measured one cell at a time with the per-cell CLI.
"""

import argparse
import glob
import json
import math
import os
import platform
import subprocess
import sys

SCRIPTS_DIR = os.path.dirname(os.path.realpath(__file__))
REFERENCES_DIR = os.path.dirname(SCRIPTS_DIR)
REPO_ROOT = os.path.dirname(REFERENCES_DIR)
sys.path.insert(0, os.path.join(REPO_ROOT, "benchmark", "scripts"))
import cpu_topology  # noqa: E402
import matrix  # noqa: E402

FFCL_CELLS = os.environ.get("FFCL_CELLS_DIR") or os.path.join(
    REPO_ROOT, "benchmark", "bin", "results", "cells"
)
REF_CELLS = os.environ.get("FFCL_REF_CELLS_DIR") or os.path.join(
    REFERENCES_DIR, "bin", "results", "cells"
)
README_PATH = os.path.join(REFERENCES_DIR, "README.md")
M3_REPORT_PATH = os.path.join(REFERENCES_DIR, "apple_m3_pro_macos.md")

# Column order: FFCL first, then the references. Every table carries all of them, with a dash where a
# library was not measured, so a reader scanning down the document never re-reads a header.
REFERENCE_ORDER = ["pico_tree", "arborx", "pdbscan", "wangyiqiu", "mlpack", "sklearn", "clustering", "eleobert"]
COLUMNS         = ["ffcl"] + REFERENCE_ORDER


def geometric_mean_ms(rows):
    return math.exp(sum(math.log(r["mean"]) for r in rows) / len(rows)) * 1000.0


def expected_stage(library, algorithm):
    if library == "ffcl":
        return matrix.FFCL_ALGORITHMS[algorithm]
    return matrix.REFERENCE_ALGORITHMS[library][algorithm]


def load_cells(directory):
    """(library, algorithm, k, dim, n, threads) -> ms, from the cell files.

    A knn or radius cell file also contains the tree build the query ran against; only the row's own
    stage is averaged, because the build is the stated exception to the cumulative rule.
    """
    cells = {}
    for path in glob.glob(os.path.join(directory, "*.json")):
        cell = matrix.parse_key(os.path.basename(path)[:-5])
        _, stage = expected_stage(cell["library"], cell["algorithm"])
        rows = [json.loads(line) for line in open(path) if line.strip()]
        rows = [r for r in rows if r["stage"] == stage]
        if len(rows) != len(matrix.DATASETS):
            continue
        cells[(cell["library"], cell["algorithm"], cell["k"], cell["dim"], cell["n"], cell["threads"])] = (
            geometric_mean_ms(rows)
        )
    return cells


def load_snapshot(path):
    """Load a committed reference snapshot JSON and return (cells_dict, metadata_dict)."""
    with open(path) as stream:
        data = json.load(stream)
    cells = {}
    for raw_key, ms in data["cells_ms"].items():
        cell = matrix.parse_key(raw_key)
        cells[(cell["library"], cell["algorithm"], cell["k"], cell["dim"], cell["n"], cell["threads"])] = (
            float(ms)
        )
    return cells, data


def save_snapshot(path, cells):
    """Dump merged FFCL and reference cell timings with host metadata as a snapshot JSON."""
    arch = platform.machine()
    payload = {
        "title": f"FFCL against the reference libraries on {cpu_model()}",
        "cpu": f"{cpu_model()}, {cpu_topology.description()}",
        "environment": f"{platform.system()} {platform.release()} ({arch})",
        "arch": arch,
        "compiler": compiler(),
        "ref_flags": ref_build_flags(arch),
        "cells_ms": {
            matrix.cell_key(
                lib,
                alg,
                k,
                dim,
                n,
                threads,
                (matrix.leaf_for(n) if lib == "ffcl" else matrix.REFERENCE_LEAF)
                if alg in matrix.TREE_ALGORITHMS
                else 0,
            ): round(ms, 6)
            for (lib, alg, k, dim, n, threads), ms in sorted(cells.items())
        },
        "caveats": [],
    }
    os.makedirs(os.path.dirname(os.path.realpath(path)), exist_ok=True)
    with open(path, "w") as stream:
        json.dump(payload, stream, indent=2)
        stream.write("\n")


def cpu_model():
    if platform.system() == "Darwin":
        try:
            brand = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip()
            if brand:
                return brand
        except Exception:
            pass
    try:
        with open("/proc/cpuinfo") as stream:
            for line in stream:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown CPU"


def ref_build_flags(arch=None):
    """Match benchmark_references/CMakeLists.txt release flags for the target architecture."""
    machine = (arch or platform.machine()).lower()
    if machine in ("arm64", "aarch64"):
        return "`-O3 -DNDEBUG -mcpu=native`"
    return "`-O3 -DNDEBUG -march=native`"


def compiler():
    """The compiler the FFCL benchmark was actually built with.

    Read from the benchmark's CMake cache rather than guessing a name: the C++17 branch builds with
    the system g++ and the g++-16 branch with g++-16, and the report has to say which one produced
    the FFCL column.
    """
    cache = os.path.join(REPO_ROOT, "benchmark", "build", "CMakeCache.txt")
    try:
        with open(cache) as stream:
            for line in stream:
                if line.startswith("CMAKE_CXX_COMPILER:"):
                    path = line.split("=", 1)[1].strip()
                    return subprocess.check_output([path, "--version"], text=True).splitlines()[0]
    except Exception:
        pass
    for candidate in ("c++", "g++", "g++-16"):
        try:
            return subprocess.check_output([candidate, "--version"], text=True).splitlines()[0]
        except Exception:
            continue
    return "unknown"


def governor():
    try:
        with open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor") as stream:
            return stream.read().strip()
    except OSError:
        return "unknown"


def fmt_ms(value):
    if value is None:
        return "—"
    if value >= 100:
        return f"{value:.0f}"
    if value >= 10:
        return f"{value:.1f}"
    return f"{value:.2f}" if value >= 1 else f"{value:.6f}"


def row_label(algorithm, k, row=None):
    """The workload label, with a double dagger when no complete reference competes in the row.

    A partial cell (marked †) is not competition: it is shown but excluded from the winner, so a row
    whose only reference cells are partial is still FFCL-only for ranking purposes.
    """
    label = f"{algorithm} k={k}" if k else algorithm
    if row is not None:
        references = row[1:-1]
        if all(cell == "—" or cell.endswith("†") for cell in references):
            label += " ‡"
    return label


def value(cells, library, algorithm, k, dim, n, threads):
    return cells.get((library, algorithm, k, dim, n, threads))


def complete_references(algorithm):
    """The measured references that actually finish this stage, in display order."""
    return [
        library
        for library in matrix.SELECTED_REFERENCES.get(algorithm, [])
        if (library, algorithm) not in matrix.INCOMPLETE
    ]


def libraries_for(algorithm, dim, threads):
    """The reference libraries that produce a cell for this row, in display order.

    Includes partial rows (marked †); callers that rank exclude them.
    """
    libraries = []
    for library in REFERENCE_ORDER:
        if library not in complete_references(algorithm):
            continue
        if threads == 6 and library not in matrix.PARALLEL_LIBRARIES:
            continue
        if library == "wangyiqiu" and dim < 2:
            continue
        if library == "pdbscan" and dim < 2:
            continue
        if library == "eleobert" and dim not in (2, 3):
            continue
        if library == "arborx" and algorithm == "dbscan" and dim > 4:
            continue
        libraries.append(library)
    return libraries


def contending_libraries(algorithm, dim, threads):
    """The libraries that actually compete for the winner cell: complete rows only."""
    return [
        library
        for library in libraries_for(algorithm, dim, threads)
        if (library, algorithm) not in matrix.PARTIAL
    ]


def header(leading):
    """One uniform column set for every table: the leading columns, every library, the winner."""
    return leading + [matrix.SHORT[library] for library in COLUMNS] + ["winner"]


def row_cells(cells, algorithm, k, dim, n, threads):
    """The FFCL cell, one cell per reference column, and the winner cell, for one table row."""
    ffcl_ms = value(cells, "ffcl", algorithm, k, dim, n, threads)
    # FFCL is its own baseline: its ratio is 1.00 and it is an entrant like any other, so it wins every
    # row it was measured in that no complete reference beats. A reference beats it only below 1.00, so
    # the winner is the smallest ratio.
    best = ("ffcl", 1.0, ffcl_ms) if ffcl_ms is not None else None
    # A row with no complete reference has nothing to win against, so the winner column is a dash and
    # FFCL's own column keeps the absolute time.
    contended = False

    row = [f"1.00 ({fmt_ms(ffcl_ms)} ms)" if ffcl_ms is not None else "—"]
    for library in REFERENCE_ORDER:
        library_ms = value(cells, library, algorithm, k, dim, n, threads)
        if library_ms is None or ffcl_ms is None or (library, algorithm) in matrix.INCOMPLETE:
            row.append("—")
            continue
        ratio = library_ms / ffcl_ms
        text  = f"{ratio:.2f}"
        if (library, algorithm) in matrix.PARTIAL:
            text += " †"
        else:
            contended = True
            if best is None or ratio < best[1]:
                # strictly smaller, so a reference tying FFCL at 1.00 leaves FFCL as the winner
                best = (library, ratio, library_ms)
        row.append(text)

    if best is None or not contended:
        row.append("—")
    else:
        row.append(f"**{matrix.SHORT[best[0]]}** ({best[1]:.2f}×, {fmt_ms(best[2])} ms)")
    return row


def table(cells, dim, n, threads):
    algorithms = [a for a in matrix.ROW_ORDER if a not in matrix.CAP_ALGORITHMS]
    lines      = ["| " + " | ".join(header(["workload"])) + " |", "|" + "---|" * (len(COLUMNS) + 2)]

    for algorithm in algorithms:
        ks = matrix.KS if algorithm in matrix.K_DEPENDENT else [0]
        for k in ks:
            row = row_cells(cells, algorithm, k, dim, n, threads)
            lines.append(f"| {row_label(algorithm, k, row)} | " + " | ".join(row) + " |")
    return "\n".join(lines)


def capped_table(cells, threads, dims):
    """The 5 000-sample rows, with the same library columns as the tables above."""
    lines = [
        "| " + " | ".join(header(["dim", "workload"])) + " |",
        "|" + "---|" * (len(COLUMNS) + 3),
    ]
    for dim in dims:
        for algorithm, k in (("mst_single", 2), ("kmedoids", 0)):
            row = row_cells(cells, algorithm, k, dim, matrix.CAP_SAMPLES, threads)
            lines.append(f"| {dim} | {row_label(algorithm, k, row)} | " + " | ".join(row) + " |")
    return "\n".join(lines)


def findings(cells):
    """Where FFCL wins and loses, computed from the same numbers as the tables."""
    out = ["## Findings", ""]

    ranks, off_best, wins, comparable = [], [], 0, 0
    per_workload = {}
    for (library, algorithm, k, dim, n, threads), ffcl_ms in sorted(cells.items()):
        if library != "ffcl":
            continue
        values = {"ffcl": ffcl_ms}
        for other in libraries_for(algorithm, dim, threads):
            other_ms = value(cells, other, algorithm, k, dim, n, threads)
            if other_ms is not None and (other, algorithm) not in matrix.PARTIAL:
                values[other] = other_ms
        if len(values) < 2:
            continue
        comparable += 1
        rank = sum(1 for v in values.values() if v < ffcl_ms) + 1
        ranks.append(rank)
        best = min(values.values())
        off_best.append(ffcl_ms / best)
        if rank == 1:
            wins += 1
        per_workload.setdefault(algorithm, []).append(rank)

    if comparable:
        ffcl_only_rows = sum(
            1
            for (library, algorithm, k, dim, n, threads) in cells
            if library == "ffcl" and not contending_libraries(algorithm, dim, threads)
        )
        out.append(
            f"FFCL is fastest in **{wins} of {comparable}** comparable cells, median rank "
            f"**{sorted(ranks)[len(ranks) // 2]}**, geometric mean "
            f"**{math.exp(sum(math.log(x) for x in off_best) / len(off_best)):.2f}×** off the best "
            "measured library."
        )
        out.append("")
        out.append(
            f"The other **{ffcl_only_rows}** rows (‡) have no complete reference cell, so FFCL is the "
            "only entrant and the winner column is a dash rather than `ffcl`. They are excluded from "
            "the ranks below, which compare measured libraries only."
        )
        out.append("")
        out.append("| workload | FFCL median rank | fastest measured reference |")
        out.append("|---|---|---|")
        for algorithm in matrix.ROW_ORDER:
            if algorithm in matrix.CAP_ALGORITHMS or not per_workload.get(algorithm):
                continue
            best_count = {}
            for (lib, alg, k, dim, n, threads), ffcl_ms in sorted(cells.items()):
                if alg != algorithm or lib != "ffcl":
                    continue
                row_values = {}
                for other in libraries_for(algorithm, dim, threads):
                    other_ms = value(cells, other, algorithm, k, dim, n, threads)
                    if other_ms is not None and (other, algorithm) not in matrix.PARTIAL:
                        row_values[other] = other_ms
                if row_values:
                    # Break exact ties deterministically by REFERENCE_ORDER.
                    winner = min(row_values, key=lambda name: (row_values[name], REFERENCE_ORDER.index(name)))
                    best_count[winner] = best_count.get(winner, 0) + 1
            if not best_count:
                continue
            # Break win count ties deterministically by REFERENCE_ORDER.
            dominant = max(best_count, key=lambda name: (best_count[name], -REFERENCE_ORDER.index(name)))
            workload_ranks = sorted(per_workload[algorithm])
            out.append(
                f"| {algorithm} | {workload_ranks[len(workload_ranks) // 2]} | {matrix.SHORT[dominant]} "
                f"({best_count[dominant]}/{sum(best_count.values())}) |"
            )
        out.append("")

    # Head to head per row, the geometric mean of library/ffcl over every measured cell, in the same
    # direction as the tables: above 1 means FFCL is faster, below 1 means the reference is faster.
    out.append("### By workload")
    out.append("")
    out.append("| workload | against | mean ratio (library ÷ FFCL) | cells |")
    out.append("|---|---|---|---|")
    for algorithm in matrix.ROW_ORDER:
        for other in complete_references(algorithm):
            if (other, algorithm) in matrix.PARTIAL:
                continue
            ratios = []
            for (lib, alg, k, dim, n, threads), ffcl_ms in sorted(cells.items()):
                if lib != "ffcl" or alg != algorithm:
                    continue
                other_ms = value(cells, other, algorithm, k, dim, n, threads)
                if other_ms:
                    ratios.append(other_ms / ffcl_ms)
            if ratios:
                geomean = math.exp(sum(math.log(r) for r in ratios) / len(ratios))
                out.append(
                    f"| {algorithm} | {matrix.SHORT[other]} | {geomean:.2f}× | {len(ratios)} |"
                )
    out.append("")
    out.append(
        "A ratio above 1 means FFCL is faster than that library on those rows, and below 1 means the "
        "reference library is faster, matching the tables above."
    )
    out.append("")

    losses = []
    for (library, algorithm, k, dim, n, threads), ffcl_ms in sorted(cells.items()):
        if library != "ffcl":
            continue
        for other in libraries_for(algorithm, dim, threads):
            other_ms = value(cells, other, algorithm, k, dim, n, threads)
            if other_ms is None or (other, algorithm) in matrix.PARTIAL:
                continue
            ratio = other_ms / ffcl_ms
            if ratio < 0.67:
                losses.append((ratio, other, algorithm, k, n, dim, threads))
    losses.sort()
    if losses:
        out.append("Cells where a measured reference is more than 1.5× faster than FFCL (ratio < 0.67):")
        out.append("")
        out.append("| library | row | samples | features | threads | ratio |")
        out.append("|---|---|---|---|---|---|")
        for ratio, other, algorithm, k, n, dim, threads in losses[:15]:
            out.append(
                f"| {matrix.SHORT[other]} | {row_label(algorithm, k)} | {n} | {dim} | {threads} | "
                f"{ratio:.2f} |"
            )
        out.append("")
    return "\n".join(out)


def render_snapshot_report(cells, meta, snapshot_path, output_path):
    """Render a standalone reference comparison report from a committed JSON snapshot."""
    present = {(dim, n, threads) for (_, _, _, dim, n, threads) in cells}
    dims = [d for d in matrix.DIMS if any(c[0] == d for c in present)]
    rel_snap_repo = os.path.relpath(os.path.realpath(snapshot_path), REPO_ROOT).replace(os.sep, "/")
    rel_snap_doc = os.path.relpath(
        os.path.realpath(snapshot_path), os.path.dirname(os.path.realpath(output_path))
    ).replace(os.sep, "/")
    rel_out_repo = os.path.relpath(os.path.realpath(output_path), REPO_ROOT).replace(os.sep, "/")
    standalone = meta.get("standalone_report", "../benchmark/README.md")

    lines = []
    lines.append(f"# {meta.get('title', 'FFCL against the reference libraries')}")
    lines.append("")
    lines.append(
        "FFCL against the reference libraries under `benchmark_references/`, at 10 000 samples, five "
        "feature counts, one and six threads. Every table is rendered from the committed snapshot "
        f"[`{rel_snap_repo}`]({rel_snap_doc}) by `benchmark_references/scripts/make_tables.py`. "
        "The Linux `x86_64` comparison lives in [`benchmark_references/README.md`](README.md), and "
        f"the matching standalone FFCL table lives in [`{standalone.replace('../', '')}`]({standalone})."
    )
    lines.append("")
    lines.append("## How to read this")
    lines.append("")
    if meta.get("cpu"):
        lines.append(f"* **CPU**: {meta['cpu']}.")
    if meta.get("environment"):
        lines.append(f"* **Environment**: {meta['environment']}.")
    if meta.get("compiler"):
        ref_flags = meta.get("ref_flags") or ref_build_flags(meta.get("arch"))
        ffcl_flags = meta.get("ffcl_flags")
        if ffcl_flags:
            lines.append(
                f"* **Compiler and flags**: {meta['compiler']}; FFCL builds with {ffcl_flags}, and "
                f"the reference adapters build with {ref_flags}."
            )
        else:
            lines.append(
                f"* **Compiler**: {meta['compiler']} for FFCL; the reference adapters build with {ref_flags}."
            )
    lines.append(
        "* **Ratio convention**: every library cell is **library time ÷ FFCL time**. `< 1` means the "
        "library is faster, `> 1` means slower, and the FFCL column is `1.00`. The winner is the "
        "smallest ratio in the row, so `winner_ms = winner_ratio × ffcl_ms` recovers the winner's "
        "absolute time from the two cells shown."
    )
    lines.append(
        "* **Timing**: 3 tries per dataset; a cell is the geometric mean over the 7 datasets of the "
        "per dataset mean, in ms. A multi thread cell is the best of 3 whole runs, ranked by median."
    )
    lines.append(
        "* **Datasets and conventions**: same 7 generated datasets (10 000 samples at 1, 2, 3, 4, and "
        "10 features; 5 000 samples for `kmedoids` and `mst_single`), same leaf sizes, same markers "
        "(† partial row excluded from winner, ‡ no complete reference), and same intentional empty "
        "cells as documented in [`benchmark_references/README.md`](README.md#cells-that-are-empty-on-purpose)."
    )
    lines.append("")

    lines.append("## Tables")
    lines.append("")
    for dim in dims:
        lines.append(f"## {dim}D")
        lines.append("")
        for n in matrix.SIZES:
            for threads in matrix.THREADS:
                if (dim, n, threads) not in present:
                    continue
                lines.append(f"### {n} samples, {threads} thread{'s' if threads > 1 else ''}")
                lines.append("")
                lines.append(table(cells, dim, n, threads))
                lines.append("")

    if any(c[1] == matrix.CAP_SAMPLES for c in present):
        lines.append("## Capped rows, 5 000 samples")
        lines.append("")
        lines.append(
            "The single tree MST is quadratic in the sample count and KMedoids builds a full "
            "distance matrix, so both are measured at 5 000 samples only. The single tree MST is at "
            "k = 2. Neither has a reference in this pass, so both rows have no complete reference (‡)."
        )
        lines.append("")
        for threads in matrix.THREADS:
            lines.append(f"### {threads} thread{'s' if threads > 1 else ''}")
            lines.append("")
            lines.append(capped_table(cells, threads, dims))
            lines.append("")

    lines.append(findings(cells))

    caveats = meta.get("caveats") or []
    if caveats:
        lines.append("## Platform caveats")
        lines.append("")
        for caveat in caveats:
            lines.append(f"* {caveat}")
        lines.append("")

    lines.append("## Reproducing")
    lines.append("")
    lines.append("```sh")
    lines.append(
        f"python3 benchmark_references/scripts/make_tables.py --from-snapshot {rel_snap_repo} "
        f"--output {rel_out_repo}"
    )
    lines.append("```")
    lines.append("")
    return "\n".join(lines) + "\n"


def render_live_report(cells, output_path):
    """Render the live cell store report (preserving upstream Linux benchmark_references/README.md)."""
    present = {(dim, n, threads) for (_, _, _, dim, n, threads) in cells}
    dims = [d for d in matrix.DIMS if any(c[0] == d for c in present)]

    lines = []
    lines.append("# FFCL against the reference libraries")
    lines.append("")
    lines.append(
        "FFCL against the reference libraries under `benchmark_references/`, at 10 000 samples, five "
        "feature counts, one and six threads. Every table is a pure function of the cell files; "
        "nothing is hand-edited."
    )
    if os.path.realpath(output_path) == os.path.realpath(README_PATH) and os.path.exists(M3_REPORT_PATH):
        lines.append("")
        lines.append(
            "For Apple Silicon results (503 cells on Apple M3 Pro, macOS arm64), see "
            "[`benchmark_references/apple_m3_pro_macos.md`](apple_m3_pro_macos.md)."
        )
    lines.append("")
    lines.append("## How to read this")
    lines.append("")
    lines.append(f"- **CPU** {cpu_model()}, {cpu_topology.description()}, governor `{governor()}`.")
    lines.append(f"- **Compiler** {compiler()} for FFCL; the reference adapters build at {ref_build_flags()}.")
    lines.append(
        "- **Ratio convention**: every library cell is **library time ÷ FFCL time**. `< 1` means the "
        "library is faster, `> 1` means slower, and the FFCL column is `1.00`. The winner is the "
        "smallest ratio in the row, so `winner_ms = winner_ratio × ffcl_ms` recovers the winner's "
        "absolute time from the two cells shown."
    )
    lines.append(
        "- **Timing**: 3 tries per dataset; a cell is the geometric mean over the 7 datasets of the "
        "per-dataset mean, in ms. A multi-thread cell is the best of 3 whole runs, ranked by median."
    )
    lines.append(
        "- **Datasets**: the 7 generated sets, 10 000 samples each, at 1, 2, 3, 4 and 10 features. "
        "`kmedoids` and the single-tree MST are capped at 5 000 samples."
    )
    lines.append(
        "- **Leaf size**: each library's own default. FFCL's is `max(16, sqrt(n)/3)` — 33 at 10 000 "
        "samples — and the reference adapters use 40. mlpack's DBSCAN cannot be set and stays at its "
        "own 20; `clustering`'s DBSCAN honours 40 through its range-index template but its HDBSCAN MST "
        "backends hardcode 64 (Boruvka) and 16 (Prim); `eleobert` hardcodes 10."
    )
    lines.append(
        "- **Threads**: 1 and 6, pinned with `taskset` to one hardware thread per physical core, "
        "`OMP_NUM_THREADS` / `PARLAY_NUM_THREADS` set per row and the OpenMP threads bound with "
        "`OMP_PROC_BIND=true OMP_PLACES=cores`. pico_tree, mlpack and the Python rows are "
        "single-threaded by construction and appear in the one-thread tables only."
    )
    lines.append(
        "- **Cumulative rows**: every row is timed from the raw dataset to its own result, including "
        "the index build and, for the tree rows, the core distances and the MST. The two exceptions "
        "are the query-only `knn` and `radius` rows."
    )
    lines.append(
        "- **Conventions**: kNN 1 000 queries at k = 2; radius 1 000 queries at radius 0.5; DBSCAN "
        "radius 0.5 with `min_pts` = 5 (FFCL at `min_samples` = 4); HDBSCAN `min_cluster_size` = 20; "
        "KMeans 8 centroids; KMedoids 8 medoids, FasterPAM. `k` is the mutual-reachability k of the "
        "MST, dendrogram, condensed and HDBSCAN rows only. The KMeans rows are **not** a "
        "like-for-like workload — see the note under the tables."
    )
    lines.append(
        "- **† marks a partial row**: the library produces a result for the same stage but with a "
        "documented caveat. mlpack's MST is a plain Euclidean one, not a mutual-reachability one. "
        "Partial rows are shown but excluded from the winner column."
    )
    lines.append(
        "- **‡ marks a row with no complete reference cell**, so FFCL is the only entrant and the "
        "winner column is a dash rather than `ffcl`. That covers `mst_single` and `kmedoids`, which no "
        "measured reference implements, and `hdbscan`, where the only reference is partial (†). A † "
        "cell is shown but never wins. ArborX's and wangyiqiu's HDBSCAN stop at the dendrogram (no "
        "condensed tree, no flat labels), so their `hdbscan` cells are dashes rather than ratios "
        "against a shorter pipeline; the `dendrogram` and `condensed` rows are the like-for-like "
        "comparisons."
    )
    lines.append(
        "- **Snapshot, not a build artefact.** The tables describe one run on one machine. The cell "
        "files under `benchmark_references/bin/results/cells/` and `benchmark/bin/results/cells/` are "
        "gitignored, so a fresh clone cannot regenerate these numbers without re-running the cells. "
        "Any single cell can be recomputed with the per-cell command below and the whole document "
        "regenerated from the cell store."
    )
    lines.append(
        "- **References per family.** pico_tree and ArborX for build/kNN/radius, ArborX, pdbscan and "
        "eleobert for DBSCAN, ArborX and wangyiqiu for MST/dendrogram, mlpack and sklearn for KMeans. "
        "`clustering` (Lallapallooza) is the modern alternative measured across DBSCAN, the whole "
        "HDBSCAN family (MST, dendrogram, condensed, full labels) and KMeans; it is the only reference "
        "that completes `condensed` and the only full-HDBSCAN reference. KMedoids has no reference "
        "here. nanoflann, FLANN, scipy, the Python `hdbscan` and sklearn_extra still build and can be "
        "measured one cell at a time with the per-cell CLI below."
    )
    lines.append(
        "- **`wangyiqiu` is pargeo's `hdbscan`.** The column is the parallel HDBSCAN of Wang, Yu, Gu "
        "and Shun, *Fast Parallel Algorithms for Euclidean Minimum Spanning Tree and Hierarchical "
        "Spatial Clustering*, cloned from [github.com/wangyiqiu/hdbscan]"
        "(https://github.com/wangyiqiu/hdbscan). Earlier revisions of this report labelled it "
        "`pargeo`, after the paper's implementation name, which readers did not recognise as a "
        "library; the id and the column now carry the repository owner. It computes the "
        "mutual-reachability MST and the single-linkage dendrogram, but no condensed tree and no flat "
        "labels, so its `hdbscan` cells are dashes and its `dendrogram` row is the like-for-like "
        "comparison."
    )
    lines.append("")

    lines.append("## Tables")
    lines.append("")
    for dim in dims:
        lines.append(f"## {dim}-D")
        lines.append("")
        for n in matrix.SIZES:
            for threads in matrix.THREADS:
                if (dim, n, threads) not in present:
                    continue
                lines.append(f"### {n} samples, {threads} thread{'s' if threads > 1 else ''}")
                lines.append("")
                lines.append(table(cells, dim, n, threads))
                lines.append("")

    lines.append("## KMeans: what each side actually runs")
    lines.append("")
    lines.append(
        "The `kmeans` rows are the one place the two sides do not run the same workload, so the ratios "
        "are indicative rather than like-for-like. All three use 8 centroids and minimise the same "
        "Lloyd objective, but:"
    )
    lines.append("")
    lines.append("| | initial centroids | iteration cap | convergence test | precision |")
    lines.append("|---|---|---|---|---|")
    lines.append(
        "| FFCL | k-means++, `n_init` = 1 | `max_iter` = 100 | centroids unchanged (tolerance 0) | float |"
    )
    lines.append(
        "| sklearn | k-means++, `n_init` = 1 | `max_iter` = 100 | centroid shift ≤ `tol` = 1e-4 | double |"
    )
    lines.append(
        "| mlpack | random sampled points (`SampleInitialization`, the `mlpack::KMeans<>` default — "
        "**not** k-means++) | `max_iterations` = 1000 | centroid shift norm ≤ 1e-5 | double |"
    )
    lines.append(
        "| clustering | greedy k-means++, `n_init` = 1, seed 42 | `max_iter` = 100 | centroid shift ≤ "
        "`tol` = 1e-4 (relative to mean column variance) | float |"
    )
    lines.append("")
    lines.append(
        "FFCL and sklearn therefore agree on the starting centroids and the cap, and differ only in "
        "the stopping rule (exact equality against 1e-4) and in precision. mlpack starts from a "
        "different set of centroids and is capped ten times higher, so its ratio measures a different "
        "search rather than a faster implementation of the same one. `clustering` pins the greedy "
        "k-means++ seeder (its AutoSeeder would switch to AFK-MC2 above its shape thresholds) and so "
        "agrees with FFCL and sklearn on the starting centroids and the cap, differing only in the "
        "tolerance. FFCL also runs Hamerly's accelerated iteration where the references run plain "
        "Lloyd; that changes the cost per iteration, not the result. The adapters were left at each "
        "library's own defaults rather than retuned, and the cells were not re-run for this note."
    )
    lines.append("")

    if any(c[1] == matrix.CAP_SAMPLES for c in present):
        lines.append("## Capped rows, 5 000 samples")
        lines.append("")
        lines.append(
            "The single-tree MST is quadratic in the sample count and KMedoids builds a full "
            "distance matrix, so both are measured at 5 000 samples only. The single-tree MST is at "
            "k = 2. Neither has a reference in this pass, so both rows are FFCL-only (‡)."
        )
        lines.append("")
        for threads in matrix.THREADS:
            lines.append(f"### {threads} thread{'s' if threads > 1 else ''}")
            lines.append("")
            lines.append(capped_table(cells, threads, dims))
            lines.append("")

    lines.append(findings(cells))

    lines.append("## What this replaced")
    lines.append("")
    lines.append(
        "The two former reports, `ffcl-benchmark-report.md` (the scaling matrix) and "
        "`ffcl-nine-steps-report.md` (the before/after of the nine upstream-gap changes), were folded "
        "into this one document and deleted. The scaling matrix is the tables above; the nine-steps "
        "before/after numbers belonged to a different branch and are not reproducible from this "
        "checkout, so they are not carried over as a table."
    )
    lines.append(
        "The old runners and aggregators (`run_references.sh`, `run_ffcl_dbscan4.sh`, "
        "`run_wangyiqiu_matrix.sh`, `run_matrix.sh`, `aggregate_references.py`, "
        "`aggregate_wangyiqiu_matrix.py`, `CompareHDBSCAN.py` and the `BoruvkasRunner` driver) were "
        "removed: they each re-ran a whole matrix and merged ad-hoc files, which the per-cell CLI and "
        "the cell store replace. One cell is now one command and one file."
    )
    lines.append("")

    lines.append("## Reproducing")
    lines.append("")
    lines.append("```sh")
    lines.append("# datasets")
    lines.append("for d in 1 2 3 4 10; do")
    lines.append("  FFCL_MAKE_MNIST=0 FFCL_N_SAMPLES=10000 FFCL_N_FEATURES=$d \\")
    lines.append("    FFCL_DATASETS_ROOT=benchmark/bin/datasets_n10000_${d}d \\")
    lines.append("    python3 benchmark/scripts/MakeClusteringDatasets.py")
    lines.append("done")
    lines.append("for d in 1 2 3 4 10; do")
    lines.append("  FFCL_MAKE_MNIST=0 FFCL_N_SAMPLES=5000 FFCL_N_FEATURES=$d \\")
    lines.append("    FFCL_DATASETS_ROOT=benchmark/bin/datasets_n5000_${d}d \\")
    lines.append("    python3 benchmark/scripts/MakeClusteringDatasets.py")
    lines.append("done")
    lines.append("")
    lines.append("# FFCL cells")
    lines.append("cmake -B benchmark/build -DMODE=benchmark -DTHREADS_ENABLED=true . && cmake --build benchmark/build -j")
    lines.append("./benchmark/scripts/run_cells.sh benchmark/build")
    lines.append("")
    lines.append("# reference cells")
    lines.append("cmake -B benchmark_references/build benchmark_references && cmake --build benchmark_references/build -j")
    lines.append("./benchmark_references/scripts/run_cells.sh benchmark_references/build")
    lines.append("")
    lines.append("python3 benchmark_references/scripts/make_tables.py   # -> benchmark_references/README.md")
    lines.append("```")
    lines.append("")
    lines.append(
        "The Python rows need numpy, scipy, scikit-learn, hdbscan and scikit-learn-extra. The runner "
        "uses `benchmark_references/.venv/bin/python` when it exists, else `FFCL_PYTHON`."
    )
    lines.append("")
    lines.append("### Recomputing one cell")
    lines.append("")
    lines.append(
        "Every cell is independent and its file name is its key. Copy a key from a table and run it "
        "alone; only that cell file is overwritten, then the table is rebuilt from all of them. This "
        "is also how the libraries left out of this pass are measured."
    )
    lines.append("")
    lines.append("```sh")
    lines.append("# FFCL")
    lines.append("OMP_NUM_THREADS=1 OMP_PROC_BIND=true OMP_PLACES=cores \\")
    lines.append("  taskset -c 0 ./benchmark/build/ffcl_benchmark cell ffcl__hdbscan__k2__d2__n10000__t1__leaf33")
    lines.append("")
    lines.append("# a C++ reference")
    lines.append("OMP_NUM_THREADS=1 taskset -c 0 ./benchmark_references/build/refbench_nanoflann \\")
    lines.append("  --cell nanoflann__knn__k0__d2__n10000__t1__leaf40")
    lines.append("")
    lines.append("# a Python reference")
    lines.append("benchmark_references/.venv/bin/python benchmark_references/scripts/benchmark_reference.py \\")
    lines.append("  --cell hdbscan__hdbscan__k2__d2__n10000__t1__leaf40")
    lines.append("")
    lines.append("python3 benchmark_references/scripts/make_tables.py")
    lines.append("```")
    lines.append("")
    lines.append("The key is `<library>__<algorithm>__k<k>__d<dim>__n<samples>__t<threads>__leaf<leaf>`.")
    lines.append("")

    lines.append("## Cells that are empty on purpose")
    lines.append("")
    lines.append(
        "A dash means the library cannot produce that cell, or was deliberately not measured there. "
        "The reason is recorded here rather than in the cell."
    )
    lines.append("")
    lines.append("| library | empty cells | reason |")
    lines.append("|---|---|---|")
    for library, cells_text, reason in matrix.EMPTY_CELLS:
        lines.append(f"| {matrix.SHORT[library]} | {cells_text} | {reason} |")
    lines.append("")

    lines.append("## Caveats")
    lines.append("")
    lines.append(
        "- **mlpack's MST is a plain Euclidean MST**, not a mutual-reachability one, so its row is "
        "marked †."
    )
    lines.append(
        "- **ArborX's HDBSCAN stops at the dendrogram** (no flat-cluster extraction) and **wangyiqiu's "
        "stops at the dendrogram** (no condensed tree, no labels). Neither computes HDBSCAN, so their "
        "`hdbscan` cells are dashes rather than daggers: a ratio there would claim a result they never "
        "produced. They are compared in the `dendrogram` and `condensed` rows instead, which all "
        "complete."
    )
    lines.append(
        "- **`clustering`'s HDBSCAN has no `allow_single_cluster` switch.** FFCL (like the Python "
        "`hdbscan` package) can return the root as one cluster; `clustering`'s EOM pass never selects "
        "the root, so on uniform data it splits into many small clusters where FFCL returns one. Its "
        "`hdbscan` row is therefore marked † and excluded from the winner; the cluster counts agree on "
        "the structured datasets. The `condensed` row has no extraction step and is a full comparison."
    )
    lines.append(
        "- **`eleobert` is sequential and 2-D/3-D only.** It has no thread knob and its point types are "
        "`point2`/`point3`, so it appears in the one-thread tables at 2-D and 3-D only."
    )
    lines.append(
        "- **Precision.** FFCL's benchmark, the Python references and `clustering` all run in `float`; "
        "ArborX is `float` by construction (`ArborX::Point<D>` and its hardcoded `float` core "
        "distances). The C++ adapters convert the double dataset files once, outside the timed region. "
        "`eleobert` is `float` only. The tree rows therefore compare like with like."
    )
    lines.append(
        "- **One executable per library**, because linking mlpack/armadillo next to nanoflann slowed "
        "the nanoflann 4-D kNN loop by 26%, and pdbscan and wangyiqiu vendor clashing parlay schedulers."
    )
    lines.append("")
    return "\n".join(lines) + "\n"


def default_output_path():
    if platform.system() == "Linux":
        return README_PATH
    return os.path.join(REFERENCES_DIR, "local_results.md")


def main():
    parser = argparse.ArgumentParser(description="Render FFCL reference benchmark tables.")
    parser.add_argument("--from-snapshot", help="Render tables from a committed JSON snapshot.")
    parser.add_argument("--save-snapshot", help="Save loaded cell timings to a JSON snapshot.")
    parser.add_argument("--output", help="Output markdown path.")
    args = parser.parse_args()

    output_path = args.output or default_output_path()

    if args.from_snapshot:
        cells, meta = load_snapshot(args.from_snapshot)
        content = render_snapshot_report(cells, meta, args.from_snapshot, output_path)
    else:
        ffcl = load_cells(FFCL_CELLS)
        refs = load_cells(REF_CELLS)
        cells = {**ffcl, **refs}
        if not ffcl:
            sys.exit(
                f"no FFCL cell files in {FFCL_CELLS}\n"
                "Run benchmark/scripts/run_cells.sh first (see the Reproducing section of this file)."
            )
        if args.save_snapshot:
            save_snapshot(args.save_snapshot, cells)
        content = render_live_report(cells, output_path)

    with open(output_path, "w") as stream:
        stream.write(content)

    print(f"wrote {output_path}")


if __name__ == "__main__":
    main()
