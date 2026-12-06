"""Render benchmark_references/README.md from the FFCL and reference cell files.

Inputs : benchmark/bin/results/cells/<key>.json             (ffcl_benchmark)
         benchmark_references/bin/results/cells/<key>.json  (refbench_* and benchmark_reference.py)
Output : benchmark_references/README.md

Every table cell is **FFCL time ÷ library time**: `> 1` means the library is faster, `< 1` means it
is slower, and FFCL's own column is `1.00`. The FFCL cell also carries the absolute FFCL ms and the
winner cell the winner's absolute ms, so any number in a row is recoverable:

    library_ms = ffcl_ms / ratio

A cell file holds one JSON measurement per dataset; a table cell is the geometric mean of those
per-dataset means, in milliseconds. Nothing here re-runs anything.

This pass measures only the two best reference libraries per workload family (matrix.SELECTED_REFERENCES).
The other adapters still build and can be measured one cell at a time with the per-cell CLI.
"""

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

# Column order: FFCL first, then the measured references grouped by how often they appear.
REFERENCE_ORDER = ["pico_tree", "arborx", "pdbscan", "pargeo", "mlpack", "sklearn"]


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


def cpu_model():
    try:
        with open("/proc/cpuinfo") as stream:
            for line in stream:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown CPU"


def compiler():
    for candidate in ("g++-16", "g++"):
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


def row_label(algorithm, k):
    return f"{algorithm} k={k}" if k else algorithm


def value(cells, library, algorithm, k, dim, n, threads):
    return cells.get((library, algorithm, k, dim, n, threads))


def libraries_for(algorithm, dim, threads):
    """The measured reference libraries for this row, in display order."""
    libraries = []
    for library in REFERENCE_ORDER:
        if library not in matrix.SELECTED_REFERENCES.get(algorithm, []):
            continue
        if threads == 6 and library not in matrix.PARALLEL_LIBRARIES:
            continue
        if library == "pargeo" and dim < 2:
            continue
        if library == "pdbscan" and dim < 2:
            continue
        if library == "arborx" and algorithm == "dbscan" and dim > 4:
            continue
        libraries.append(library)
    return libraries


def table(cells, dim, n, threads):
    algorithms = [a for a in matrix.ROW_ORDER if a not in matrix.CAP_ALGORITHMS]
    libraries = []
    for algorithm in algorithms:
        for library in libraries_for(algorithm, dim, threads):
            if library not in libraries:
                libraries.append(library)

    header = ["workload", "ffcl"] + [matrix.SHORT[lib] for lib in libraries] + ["winner"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]

    for algorithm in algorithms:
        ks = matrix.KS if algorithm in matrix.K_DEPENDENT else [0]
        for k in ks:
            ffcl_ms = value(cells, "ffcl", algorithm, k, dim, n, threads)
            row = [f"1.00 ({fmt_ms(ffcl_ms)} ms)" if ffcl_ms else "—"]
            best_library, best_ratio, best_ms = None, None, None
            for library in libraries:
                library_ms = value(cells, library, algorithm, k, dim, n, threads)
                if ffcl_ms is None or library_ms is None:
                    row.append("—")
                    continue
                ratio = ffcl_ms / library_ms
                text = f"{ratio:.2f}"
                if (library, algorithm) in matrix.PARTIAL:
                    text += " †"
                else:
                    if best_ratio is None or ratio > best_ratio:
                        best_library, best_ratio, best_ms = library, ratio, library_ms
                row.append(text)
            if best_library is None:
                row.append("—")
            else:
                row.append(f"**{matrix.SHORT[best_library]}** ({best_ratio:.2f}×, {fmt_ms(best_ms)} ms)")
            lines.append(f"| {row_label(algorithm, k)} | " + " | ".join(row) + " |")
    return "\n".join(lines)


def findings(cells):
    """Where FFCL wins and loses, computed from the same numbers as the tables."""
    out = ["## Findings", ""]

    ranks, off_best, wins, comparable = [], [], 0, 0
    per_workload = {}
    for (library, algorithm, k, dim, n, threads), ffcl_ms in list(cells.items()):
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
        out.append(
            f"FFCL is fastest in **{wins} of {comparable}** comparable cells, median rank "
            f"**{sorted(ranks)[len(ranks) // 2]}**, median "
            f"**{math.exp(sum(math.log(x) for x in off_best) / len(off_best)):.2f}×** off the best "
            "measured library."
        )
        out.append("")
        out.append("| workload | FFCL median rank | fastest measured reference |")
        out.append("|---|---|---|")
        for algorithm in matrix.ROW_ORDER:
            if algorithm in matrix.CAP_ALGORITHMS or not per_workload.get(algorithm):
                continue
            best_count = {}
            for (lib, alg, k, dim, n, threads), ffcl_ms in cells.items():
                if alg != algorithm or lib != "ffcl":
                    continue
                row_values = {}
                for other in libraries_for(algorithm, dim, threads):
                    other_ms = value(cells, other, algorithm, k, dim, n, threads)
                    if other_ms is not None and (other, algorithm) not in matrix.PARTIAL:
                        row_values[other] = other_ms
                if row_values:
                    winner = min(row_values, key=row_values.get)
                    best_count[winner] = best_count.get(winner, 0) + 1
            if not best_count:
                continue
            dominant = max(best_count, key=best_count.get)
            workload_ranks = sorted(per_workload[algorithm])
            out.append(
                f"| {algorithm} | {workload_ranks[len(workload_ranks) // 2]} | {matrix.SHORT[dominant]} "
                f"({best_count[dominant]}/{sum(best_count.values())}) |"
            )
        out.append("")

    # Head to head per row, the geometric mean of ffcl/library over every measured cell.
    out.append("### By workload")
    out.append("")
    out.append("| workload | against | FFCL speedup (geometric mean) | cells |")
    out.append("|---|---|---|---|")
    for algorithm in matrix.ROW_ORDER:
        for other in matrix.SELECTED_REFERENCES.get(algorithm, []):
            ratios = []
            for (lib, alg, k, dim, n, threads), ffcl_ms in cells.items():
                if lib != "ffcl" or alg != algorithm:
                    continue
                other_ms = value(cells, other, algorithm, k, dim, n, threads)
                if other_ms:
                    ratios.append(ffcl_ms / other_ms)
            if ratios:
                geomean = math.exp(sum(math.log(r) for r in ratios) / len(ratios))
                out.append(
                    f"| {algorithm} | {matrix.SHORT[other]} | {1 / geomean:.2f}× | {len(ratios)} |"
                )
    out.append("")
    out.append("A speedup above 1 means FFCL is faster than that library on that row.")
    out.append("")

    losses = []
    for (library, algorithm, k, dim, n, threads), ffcl_ms in cells.items():
        if library != "ffcl":
            continue
        for other in libraries_for(algorithm, dim, threads):
            other_ms = value(cells, other, algorithm, k, dim, n, threads)
            if other_ms is None or (other, algorithm) in matrix.PARTIAL:
                continue
            ratio = ffcl_ms / other_ms
            if ratio < 0.67:
                losses.append((ratio, other, algorithm, k, n, dim, threads))
    losses.sort()
    if losses:
        out.append("Cells where a measured library is more than 1.5× faster than FFCL:")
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


def main():
    ffcl = load_cells(FFCL_CELLS)
    refs = load_cells(REF_CELLS)
    cells = {**ffcl, **refs}
    if not ffcl:
        sys.exit(
            f"no FFCL cell files in {FFCL_CELLS}\n"
            "Run benchmark/scripts/run_cells.sh first (see the Reproducing section of this file)."
        )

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
    lines.append("")
    lines.append("## How to read this")
    lines.append("")
    lines.append(f"- **CPU** {cpu_model()}, {cpu_topology.description()}, governor `{governor()}`.")
    lines.append(f"- **Compiler** {compiler()} for FFCL; the reference adapters build at `-O3 -march=native`.")
    lines.append(
        "- **Ratio convention**: every library cell is **FFCL time ÷ library time**. `> 1` means the "
        "library is faster, `< 1` means slower, and the FFCL column is `1.00`. The FFCL cell also "
        "shows its absolute ms and the winner cell the winner's absolute ms, so "
        "`library_ms = ffcl_ms / ratio` recovers any number."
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
        "own 20."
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
        "KMeans 8 centroids, k-means++ / `n_init=1`; KMedoids 8 medoids, FasterPAM. `k` is the "
        "mutual-reachability k of the MST, dendrogram, condensed and HDBSCAN rows only."
    )
    lines.append(
        "- **† marks a partial row**: ArborX's and pargeo's HDBSCAN stop at the dendrogram, and "
        "mlpack's MST is a plain Euclidean one. Partial rows are shown but excluded from the winner "
        "column."
    )
    lines.append(
        "- **Two references per family.** This pass measures the two best libraries for each "
        "workload: pico_tree and ArborX for build/kNN/radius, ArborX and pdbscan for DBSCAN, ArborX "
        "and pargeo for MST/dendrogram/HDBSCAN, mlpack and sklearn for KMeans. KMedoids has no "
        "reference here. nanoflann, FLANN, scipy, the Python `hdbscan` and sklearn_extra still build "
        "and can be measured one cell at a time with the per-cell CLI below."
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

    if any(c[1] == matrix.CAP_SAMPLES for c in present):
        lines.append("## Capped rows, 5 000 samples")
        lines.append("")
        lines.append(
            "The single-tree MST is quadratic in the sample count and KMedoids builds a full "
            "distance matrix, so both are measured at 5 000 samples only. The single-tree MST is at "
            "k = 2. Neither has a reference in this pass."
        )
        lines.append("")
        for threads in matrix.THREADS:
            lines.append(f"### {threads} thread{'s' if threads > 1 else ''}")
            lines.append("")
            lines.append("| dim | mst_single k=2 | kmedoids |")
            lines.append("|---|---|---|")
            for dim in dims:
                single = value(cells, "ffcl", "mst_single", 2, dim, matrix.CAP_SAMPLES, threads)
                medoids = value(cells, "ffcl", "kmedoids", 0, dim, matrix.CAP_SAMPLES, threads)
                lines.append(f"| {dim} | {fmt_ms(single)} | {fmt_ms(medoids)} |")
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
        "`run_pargeo_matrix.sh`, `run_matrix.sh`, `aggregate_references.py`, "
        "`aggregate_pargeo_matrix.py`, `CompareHDBSCAN.py` and the `BoruvkasRunner` driver) were "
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

    lines.append("## Caveats")
    lines.append("")
    lines.append(
        "- **mlpack's MST is a plain Euclidean MST**, not a mutual-reachability one, so its row is "
        "marked †."
    )
    lines.append(
        "- **ArborX's HDBSCAN stops at the dendrogram** (no flat-cluster extraction) and **pargeo's "
        "stops at the dendrogram** (no condensed tree, no labels), so both are marked †. There is no "
        "full HDBSCAN reference in this pass; the Python `hdbscan` row can be added per cell."
    )
    lines.append(
        "- **ArborX runs in single precision.** `ArborX::Point<D>` is `float` by default and the "
        "mutual-reachability code hardcodes `float` core distances. The adapter converts the double "
        "datasets once, outside the timed region; every other library and FFCL use double."
    )
    lines.append(
        "- **Empty cells on purpose**: pargeo and pdbscan have no 1-D row (pargeo instantiates "
        "`hdbscan<dim>()` for dim 2 to 20, pdbscan's grid needs two features); ArborX's DBSCAN is "
        "grid based and refuses more than a handful of dimensions; pico_tree is a kNN/radius index "
        "only."
    )
    lines.append(
        "- **One executable per library**, because linking mlpack/armadillo next to nanoflann slowed "
        "the nanoflann 4-D kNN loop by 26%, and pdbscan and pargeo vendor clashing parlay schedulers."
    )
    lines.append("")

    with open(README_PATH, "w") as stream:
        stream.write("\n".join(lines) + "\n")

    print(f"wrote {README_PATH}")


if __name__ == "__main__":
    main()
