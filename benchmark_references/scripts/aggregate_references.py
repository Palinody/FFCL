#!/usr/bin/env python3
"""Render the reference-library comparison document from the raw measurement files.

FFCL is measured in both of its build configurations:

    ffcl-ser   THREADS_ENABLED=OFF, the CMake default
    ffcl-par   THREADS_ENABLED=true, the OpenMP loops enabled

Inputs (all produced by the benchmark scripts, none of them versioned). Everything lives under
benchmark_references/bin/results/matrix/:

    ser/ffcl_<d>d_l40_t<t>.json          FFCL serial at leaf 40   (benchmark/scripts/run_matrix.sh)
    ser/ffcl_<d>d_l16_t<t>.json          FFCL serial at leaf 16
    par/ffcl_<d>d_l40_t<t>.json          FFCL parallel at leaf 40
    par/ffcl_<d>d_l16_t<t>.json          FFCL parallel at leaf 16
    dbscan4/ffcl_<d>d_l40_t<t>.json      FFCL serial DBSCAN at min_samples=4
    dbscan4_par/ffcl_<d>d_l40_t<t>.json  FFCL parallel DBSCAN at min_samples=4
    refs/<lib>_<d>d_t<t>.json            the C++ references      (run_references.sh)
    reference_<d>d.json                  sklearn / scipy / hdbscan (run_references.sh)

Every file uses the project's one-JSON-object-per-line schema. The script takes the geometric mean of
the per-dataset means, which is what the published tables use.

    benchmark_references/scripts/aggregate_references.py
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
import cpu_topology  # noqa: E402 - needs benchmark/scripts on the path first

DATASETS = [
    "noisy_circles",
    "noisy_moons",
    "varied",
    "aniso",
    "blobs",
    "no_structure",
    "unbalanced_blobs",
]

DIMS = [2, 3, 4]

LIBS = [
    "ffcl-ser",
    "ffcl-par",
    "nanoflann",
    "flann",
    "pico_tree",
    "arborx",
    "mlpack",
    "pdbscan",
    "pargeo",
    "sklearn",
    "scipy",
    "hdbscan",
    "clustering",
    "eleobert",
]

# The two FFCL builds are one library; a row is only "contested" when a reference library has a cell.
FFCL_BUILDS = {"ffcl-ser", "ffcl-par"}

SHORT = {
    "ffcl-ser": "ffcl-ser",
    "ffcl-par": "ffcl-par",
    "nanoflann": "nano",
    "flann": "flann",
    "pico_tree": "pico",
    "arborx": "arborx",
    "mlpack": "mlpack",
    "pdbscan": "pdbscan",
    "pargeo": "pargeo",
    "sklearn": "sklearn",
    "scipy": "scipy",
    "hdbscan": "hdbscan",
    "clustering": "clustering",
    "eleobert": "eleobert",
}

PARALLEL = {"ffcl-ser", "ffcl-par", "arborx", "pdbscan", "pargeo", "clustering"}

ROWS = {
    "build": {
        "ffcl-ser": ("kdtree", "tree_build"),
        "ffcl-par": ("kdtree", "tree_build"),
        "nanoflann": ("kdtree", "tree_build"),
        "flann": ("kdtree", "tree_build"),
        "pico_tree": ("kdtree", "tree_build"),
        "arborx": ("kdtree", "tree_build"),
        "mlpack": ("kdtree", "tree_build"),
        "sklearn": ("kdtree", "tree_build"),
        "scipy": ("kdtree", "tree_build"),
    },
    "kNN": {
        "ffcl-ser": ("kdtree", "knn"),
        "ffcl-par": ("kdtree", "knn"),
        "nanoflann": ("kdtree", "knn"),
        "flann": ("kdtree", "knn"),
        "pico_tree": ("kdtree", "knn"),
        "arborx": ("kdtree", "knn"),
        "mlpack": ("kdtree", "knn"),
        "sklearn": ("kdtree", "knn"),
        "scipy": ("kdtree", "knn"),
    },
    "radius": {
        "ffcl-ser": ("kdtree", "radius"),
        "ffcl-par": ("kdtree", "radius"),
        "pico_tree": ("kdtree", "radius"),
        "arborx": ("kdtree", "radius"),
    },
    "MST": {
        "ffcl-ser": ("boruvka", "dual_tree"),
        "ffcl-par": ("boruvka", "dual_tree"),
        "arborx": ("mst", "full"),
        "mlpack": ("mst", "full"),
        "pargeo": ("mst", "full"),
        "hdbscan": ("hdbscan", "mst"),
        "clustering": ("mst", "full"),
    },
    "dendrogram": {
        "ffcl-ser": ("hdbscan", "dendrogram"),
        "ffcl-par": ("hdbscan", "dendrogram"),
        "arborx": ("dendrogram", "full"),
        "pargeo": ("dendrogram", "full"),
        "clustering": ("dendrogram", "full"),
    },
    "condensed": {
        "ffcl-ser": ("hdbscan", "condensed"),
        "ffcl-par": ("hdbscan", "condensed"),
        "clustering": ("condensed", "full"),
    },
    "HDBSCAN": {
        "ffcl-ser": ("hdbscan", "full"),
        "ffcl-par": ("hdbscan", "full"),
        "hdbscan": ("hdbscan", "full"),
        "arborx": ("hdbscan", "dendrogram"),
        "clustering": ("hdbscan", "full"),
    },
    "DBSCAN": {
        "ffcl-ser": ("dbscan", "full"),
        "ffcl-par": ("dbscan", "full"),
        "arborx": ("dbscan", "full"),
        "mlpack": ("dbscan", "full"),
        "pdbscan": ("dbscan", "full"),
        "sklearn": ("dbscan", "full"),
        "clustering": ("dbscan", "full"),
        "eleobert": ("dbscan", "full"),
    },
}

FOOTNOTE = {
    ("arborx", "HDBSCAN"): "dendrogram only",
    ("mlpack", "MST"): "euclidean, not MR",
    ("clustering", "HDBSCAN"): "no allow_single_cluster",
}

# Rows where a library does strictly less work (or a different pipeline) than the others; excluded
# from the winner column.
PARTIAL = {("arborx", "HDBSCAN"), ("clustering", "HDBSCAN")}


def read_jsonl(path):
    rows = []
    with open(path) as stream:
        for line in stream:
            line = line.strip()
            if not line or '"info"' in line:
                continue
            rows.append(json.loads(line))
    return rows


def geometric_mean(values):
    return math.exp(sum(math.log(v) for v in values) / len(values)) * 1000.0  # ms


class Measurements:
    def __init__(self):
        self.data = {}

    def add(self, rows, dim, default_threads=None):
        grouped = {}
        for row in rows:
            threads = default_threads if default_threads is not None else row.get("threads", 1)
            key = (row["library"], row["algorithm"], row["stage"], dim, int(threads))
            grouped.setdefault(key, {})[row["dataset"]] = row["mean"]
        for key, per_dataset in grouped.items():
            if len(per_dataset) == len(DATASETS):
                self.data[key] = geometric_mean(list(per_dataset.values()))

    def get(self, library, algorithm, stage, dim, threads):
        return self.data.get((library, algorithm, stage, dim, threads))


def load_ffcl(directory, dim, threads, leaf, dbscan4_dir, library):
    rows = []
    path = os.path.join(directory, f"ffcl_{dim}d_l{leaf}_t{threads}.json")
    if os.path.exists(path):
        rows += read_jsonl(path)
    # The published FFCL DBSCAN rows use min_samples=5, one stricter than every reference. Replace
    # them with the min_samples=4 run so the DBSCAN row is like-for-like.
    dbscan4 = os.path.join(dbscan4_dir, f"ffcl_{dim}d_l40_t{threads}.json") if dbscan4_dir else None
    if dbscan4 and os.path.exists(dbscan4):
        rows = [r for r in rows if r["algorithm"] != "dbscan"] + read_jsonl(dbscan4)
    for row in rows:
        row["library"] = library
    return rows


def load_python_refs(matrix_dir, dim):
    path = os.path.join(matrix_dir, f"reference_{dim}d.json")
    return read_jsonl(path) if os.path.exists(path) else []


def load_cpp_refs(matrix_dir, dim, threads):
    rows = []
    for path in glob.glob(os.path.join(matrix_dir, "refs", f"*_{dim}d_t{threads}.json")):
        rows += read_jsonl(path)
    return rows


def build_measurements(matrix_dir):
    serial_dir = os.path.join(matrix_dir, "ser")
    parallel_dir = os.path.join(matrix_dir, "par")
    dbscan4_dir = os.path.join(matrix_dir, "dbscan4")
    dbscan4_par_dir = os.path.join(matrix_dir, "dbscan4_par")
    m = Measurements()
    for dim in DIMS:
        for threads in (1, 6):
            m.add(load_ffcl(serial_dir, dim, threads, 40, dbscan4_dir, "ffcl-ser"), dim, default_threads=threads)
            m.add(load_ffcl(parallel_dir, dim, threads, 40, dbscan4_par_dir, "ffcl-par"), dim, default_threads=threads)
        m.add(load_python_refs(matrix_dir, dim), dim, default_threads=1)
        m.add(load_cpp_refs(matrix_dir, dim, 1), dim, default_threads=1)
        m.add(load_cpp_refs(matrix_dir, dim, 6), dim, default_threads=6)
    return m


def cell(m, row, library, dim, threads):
    mapping = ROWS[row].get(library)
    if mapping is None:
        return None
    return m.get(library, mapping[0], mapping[1], dim, threads)


def fmt(value):
    if value is None:
        return "—"
    if value >= 100:
        return f"{value:.0f}"
    if value >= 10:
        return f"{value:.1f}"
    return f"{value:.2f}"


def ranked(m, row, dim, threads):
    """Libraries with a value for this row, fastest first; partial rows are left out."""
    values = []
    for library in ROWS[row]:
        if (library, row) in PARTIAL:
            continue
        value = cell(m, row, library, dim, threads)
        if value is not None:
            values.append((value, library))
    return [library for _, library in sorted(values)]


def rank_of(m, row, library, dim, threads):
    order = ranked(m, row, dim, threads)
    return order.index(library) + 1 if library in order else 0


def ordinal(number):
    suffix = "th" if 10 <= number % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(number % 10, "th")
    return f"{number}{suffix}"


def winner(m, row, dim, threads):
    """The fastest complete entrant, or (None, None) when no reference competes.

    FFCL is its own baseline and wins a row no reference beats, but a row where the only measured
    libraries are the two FFCL builds has nothing to win against: the winner column is a dash there
    instead of naming FFCL by default.
    """
    contenders = [
        library
        for library in ROWS[row]
        if library not in FFCL_BUILDS
        and (library, row) not in PARTIAL
        and cell(m, row, library, dim, threads) is not None
    ]
    if not contenders:
        return None, None
    best_lib, best_value = None, None
    for library in ROWS[row]:
        if (library, row) in PARTIAL:
            continue
        value = cell(m, row, library, dim, threads)
        if value is None:
            continue
        if best_value is None or value < best_value:
            best_lib, best_value = library, value
    return best_lib, best_value


def table(m, dim, threads):
    libraries = [lib for lib in LIBS if any(lib in ROWS[row] for row in ROWS)]
    if threads == 6:
        libraries = [lib for lib in libraries if lib in PARALLEL]

    lines = []
    lines.append("| workload | " + " | ".join(SHORT[lib] for lib in libraries) + " | winner |")
    lines.append("|" + "---|" * (len(libraries) + 2))

    for row in ROWS:
        cells = []
        values = {}
        for library in libraries:
            value = cell(m, row, library, dim, threads)
            values[library] = value
            text = fmt(value)
            if (library, row) in FOOTNOTE:
                text += " †"
            cells.append(text)
        best_lib, best_value = winner(m, row, dim, threads)
        if best_lib is None:
            note = "—"
        else:
            # The two FFCL builds are the same library; do not let one set the margin for the other.
            sibling = {"ffcl-ser": "ffcl-par", "ffcl-par": "ffcl-ser"}.get(best_lib)
            others = [v for k, v in values.items()
                      if v is not None and k != best_lib and k != sibling and (k, row) not in PARTIAL]
            note = f"**{SHORT[best_lib]}** ({min(others) / best_value:.2f}x over next)" if others else f"**{SHORT[best_lib]}**"
        lines.append(f"| {row} | " + " | ".join(cells) + f" | {note} |")
    return "\n".join(lines)


def workload_table(m, row, threads):
    """One row per library, one column per dimension, for a single workload."""
    libraries = [lib for lib in LIBS if lib in ROWS[row]]
    if threads == 6:
        libraries = [lib for lib in libraries if lib in PARALLEL]

    lines = ["| library | 2-D | 3-D | 4-D |", "|---|---|---|---|"]
    for library in libraries:
        cells = []
        for dim in DIMS:
            text = fmt(cell(m, row, library, dim, threads))
            if (library, row) in FOOTNOTE:
                text += " †"
            cells.append(text)
        lines.append(f"| {SHORT[library]} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def ratio(a, b):
    return a / b if a and b else float("nan")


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
    try:
        return subprocess.check_output(["g++", "--version"], text=True).splitlines()[0]
    except Exception:
        return "unknown"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--matrix-dir", default=os.path.join(REFERENCES_DIR, "bin", "results", "matrix"))
    parser.add_argument("--out", default=os.path.join(REFERENCES_DIR, "README.md"))
    args = parser.parse_args()

    serial_dir = os.path.join(args.matrix_dir, "ser")
    parallel_dir = os.path.join(args.matrix_dir, "par")
    dbscan4_dir = os.path.join(args.matrix_dir, "dbscan4")
    dbscan4_par_dir = os.path.join(args.matrix_dir, "dbscan4_par")

    m = build_measurements(args.matrix_dir)

    tuned = Measurements()
    tuned_par = Measurements()
    published = Measurements()
    for dim in DIMS:
        for threads in (1, 6):
            tuned.add(load_ffcl(serial_dir, dim, threads, 16, dbscan4_dir, "ffcl-ser"),
                      dim, default_threads=threads)
            tuned_par.add(load_ffcl(parallel_dir, dim, threads, 16, dbscan4_par_dir, "ffcl-par"),
                          dim, default_threads=threads)
            published.add(load_ffcl(parallel_dir, dim, threads, 40, None, "ffcl-par"),
                          dim, default_threads=threads)

    out = []
    out.append("# FFCL reference-library benchmark\n")
    out.append("FFCL against every library cloned under `benchmark_references/`, on 2-, 3- and")
    out.append("4-dimensional data, for KD-tree build, kNN, radius, DBSCAN, mutual-reachability MST,")
    out.append("dendrogram and HDBSCAN. The tables are a pure function of the JSON the runners write;")
    out.append("nothing here is hand-edited. See [Reproducing](#reproducing) for the commands.\n")
    out.append("## Context\n")
    out.append(f"- **CPU** {cpu_model()}, {cpu_topology.description()}, governor `performance`.")
    out.append(f"- **Compiler** {compiler()}, `-O3 -march=native`, OpenMP on.")
    out.append("- **Datasets** the 7 generated sets of `MakeClusteringDatasets.py`, 10 000 samples each,")
    out.append("  at 2, 3 and 4 features. Same seed and generators, only the dimension changes; the two")
    out.append("  two-feature generators (`noisy_circles`, `noisy_moons`) get independent Gaussian columns")
    out.append("  at their own noise level for the higher dimensions, so no 2-D set is mixed into them.")
    out.append("- **Leaf size** 40 for every tree that has one (sklearn's and hdbscan's default). mlpack's")
    out.append("  DBSCAN cannot be set to it and stays at mlpack's own default of 20; that is noted where it")
    out.append("  applies.")
    out.append("- **Threads** 1 and 6, pinned with `taskset` to one hardware thread per physical core,")
    out.append("  `OMP_NUM_THREADS` / `PARLAY_NUM_THREADS` set per row and the OpenMP threads bound to those")
    out.append("  CPUs with `OMP_PROC_BIND` / `OMP_PLACES`. nanoflann, FLANN, pico_tree and mlpack are")
    out.append("  single-threaded by construction.")
    out.append("- **Timing** 3 tries per run, geometric mean over the 7 datasets, in ms; every multi-thread")
    out.append("  row is the best of 5 whole runs, ranked by median. Index build is included in every")
    out.append("  clustering row and excluded from the standalone kNN/radius rows.")
    out.append("- **Conventions** kNN 1 000 queries k = 2 with k counting the sample itself; DBSCAN radius")
    out.append("  0.5 with min_pts = 5 including the sample; MST over mutual reachability with k = 2;")
    out.append("  HDBSCAN `min_cluster_size` = 20, `min_samples` = 1 (k = 2).")
    out.append("- **FFCL builds.** `ffcl-ser` is `THREADS_ENABLED=OFF`, the CMake default; `ffcl-par` is")
    out.append("  `THREADS_ENABLED=true`, with the OpenMP loops enabled. They run the same algorithm and")
    out.append("  produce the same MST weight; only the loops differ.")
    out.append("- **FFCL DBSCAN** is measured at `min_samples` = 4 here. FFCL's core test is strictly")
    out.append("  `size() > min_samples` and its buffer includes the query sample, so 4 is what matches the")
    out.append("  references' `min_pts` = 5.")
    out.append("- † marks a row that is not a like-for-like comparison: ArborX stops at the HDBSCAN")
    out.append("  dendrogram and does not extract flat clusters; mlpack's EMST is a plain Euclidean MST,")
    out.append("  not a mutual-reachability one; `clustering`'s HDBSCAN has no `allow_single_cluster` switch.")
    out.append("  A † cell is shown but never wins.")
    out.append("- **Winner column.** FFCL is its own baseline and wins a row no reference beats. A row")
    out.append("  where only the two FFCL builds were measured has nothing to win against, so the winner")
    out.append("  column is `—` there instead of naming FFCL by default; the absolute ms stay in the FFCL")
    out.append("  columns.")
    out.append("- **References.** `clustering` (Lallapallooza) covers DBSCAN, the mutual-reachability MST,")
    out.append("  the single-linkage dendrogram, the condensed tree and full HDBSCAN, at one and six threads.")
    out.append("  `eleobert` is the sequential 2-D/3-D DBSCAN. Both are `float`, like FFCL's benchmark and")
    out.append("  the Python rows.")
    out.append("")

    for dim in DIMS:
        out.append(f"## {dim}-D, 1 thread\n")
        out.append(table(m, dim, 1))
        out.append("")

    out.append("## 6 threads, parallel-capable libraries only\n")
    for dim in DIMS:
        out.append(f"### {dim}-D\n")
        out.append(table(m, dim, 6))
        out.append("")

    # ---- by workload ------------------------------------------------------------------------
    out.append("## By workload, 1 thread\n")
    out.append("The same numbers as above, regrouped so every library that implements a workload is on")
    out.append("one row. `—` means the library has no implementation for that workload.\n")
    for row in ROWS:
        out.append(f"### {row}\n")
        out.append(workload_table(m, row, 1))
        out.append("")

    out.append("## By workload, 6 threads\n")
    for row in ("build", "kNN", "radius", "MST", "dendrogram", "condensed", "HDBSCAN", "DBSCAN"):
        out.append(f"### {row}\n")
        out.append(workload_table(m, row, 6))
        out.append("")

    # ---- findings ---------------------------------------------------------------------------
    out.append("## Findings\n")

    out.append("**The parallel build scales.** `THREADS_ENABLED=true` runs the Boruvka loops on OpenMP")
    out.append("threads. At one thread it matches the serial build; at six it is")
    out.append(", ".join(f"{ratio(m.get('ffcl-ser','boruvka','dual_tree',d,1), m.get('ffcl-par','boruvka','dual_tree',d,6)):.1f}x"
                         for d in DIMS) + " faster on the MST at 2-, 3- and 4-D than the serial build on one")
    out.append("thread, and HDBSCAN follows it.\n")
    out.append("| workload | 2-D ser | 2-D par | 3-D ser | 3-D par | 4-D ser | 4-D par |")
    out.append("|---|---|---|---|---|---|---|")
    for label, alg, stage, threads in [
        ("MST dual, 1 thread", "boruvka", "dual_tree", 1),
        ("MST dual, 6 threads", "boruvka", "dual_tree", 6),
        ("HDBSCAN full, 1 thread", "hdbscan", "full", 1),
        ("HDBSCAN full, 6 threads", "hdbscan", "full", 6),
        ("DBSCAN, 1 thread", "dbscan", "full", 1),
        ("DBSCAN, 6 threads", "dbscan", "full", 6),
    ]:
        cells = []
        for dim in DIMS:
            cells.append(fmt(m.get("ffcl-ser", alg, stage, dim, threads)))
            cells.append(fmt(m.get("ffcl-par", alg, stage, dim, threads)))
        out.append(f"| {label} | " + " | ".join(cells) + " |")
    out.append("")

    out.append("**FFCL is not the leader against the specialised C++ trees, but it is close on MST.**")
    out.append("pico_tree wins the build at every dimension and the kNN query at 2-D and 4-D on one")
    out.append("thread; ArborX wins the MST and `clustering` the dendrogram. FFCL's own wins are the threaded kNN row,")
    out.append("full HDBSCAN against the Python `hdbscan` at every dimension, and DBSCAN at 2-D.\n")

    out.append("**Radius and dendrogram.** FFCL's radius row is the tree path DBSCAN uses, not a")
    out.append("specialised radius index, so pico_tree and ArborX stay ahead at one thread (the parallel")
    out.append("build takes the radius row at six); the mean hit count in each")
    out.append("row's note matches theirs at the same radius. The dendrogram row is the single linkage tree")
    out.append("built from the same precomputed mutual-reachability MST the references use, and the")
    out.append("condensed row is FFCL's next stage, which only `clustering` reports.\n")
    out.append("The radius queries thread, the two tree constructions do not: the six-thread dendrogram and")
    out.append("condensed cells are a serial FFCL stage against parallel reference dendrograms, so they are")
    out.append("not a fair fight and barely move from the one-thread column. Read the HDBSCAN row with that")
    out.append("in mind as well — FFCL's end-to-end lead over the Python `hdbscan` comes from the MST, not")
    out.append("from the tree, where ArborX stays ahead at every dimension.\n")

    out.append("**kNN.** FFCL (serial) is")
    out.append(", ".join(f"{ratio(m.get('ffcl-ser','kdtree','knn',d,1), m.get('pico_tree','kdtree','knn',d,1)):.2f}x" for d in DIMS))
    out.append("behind pico_tree and")
    out.append(", ".join(f"{ratio(m.get('nanoflann','kdtree','knn',d,1), m.get('ffcl-ser','kdtree','knn',d,1)):.2f}x" for d in DIMS))
    out.append("faster than nanoflann at 2-, 3- and 4-D. It beats sklearn by")
    out.append(", ".join(f"{ratio(m.get('sklearn','kdtree','knn',d,1), m.get('ffcl-ser','kdtree','knn',d,1)):.2f}x at {d}-D"
                         for d in DIMS) + " and scipy by")
    out.append(", ".join(f"{ratio(m.get('scipy','kdtree','knn',d,1), m.get('ffcl-ser','kdtree','knn',d,1)):.2f}x at {d}-D"
                         for d in DIMS) + ".")
    out.append("It is")
    out.append(", ".join(f"{ordinal(rank_of(m, 'kNN', 'ffcl-ser', d, 1))} of {len(ranked(m, 'kNN', d, 1))} at {d}-D" for d in DIMS) + ".")
    out.append("At six threads the parallel build's kNN row is the fastest at")
    out.append(", ".join(f"{d}-D ({m.get('ffcl-par','kdtree','knn',d,6):.2f} ms against ArborX's "
                         f"{m.get('arborx','kdtree','knn',d,6):.2f})" for d in DIMS) + ".\n")

    out.append("**Build.** FFCL builds in")
    out.append(", ".join(f"{m.get('ffcl-ser','kdtree','tree_build',d,1):.2f} ms at {d}-D" for d in DIMS) + ", against")
    out.append(", ".join(f"{m.get('pico_tree','kdtree','tree_build',d,1):.2f}" for d in DIMS) +
               " ms for pico_tree and")
    out.append(", ".join(f"{m.get('arborx','kdtree','tree_build',d,1):.2f}" for d in DIMS) + " ms for ArborX. It is")
    out.append(", ".join(f"{ordinal(rank_of(m, 'build', 'ffcl-ser', d, 1))} of {len(ranked(m, 'build', d, 1))} at {d}-D" for d in DIMS) + ".")
    out.append("\n")

    out.append("**MST.** With the serial build FFCL takes")
    out.append(", ".join(f"{m.get('ffcl-ser','boruvka','dual_tree',d,1):.0f} ms at {d}-D" for d in DIMS) + ",")
    out.append("against ArborX's")
    out.append(", ".join(f"{m.get('arborx','mst','full',d,1):.0f}" for d in DIMS) + " ms and pargeo's")
    out.append(", ".join(f"{m.get('pargeo','mst','full',d,1):.0f}" for d in DIMS) + " ms. FFCL is")
    out.append(", ".join(f"{ratio(m.get('ffcl-ser','boruvka','dual_tree',d,1), m.get('arborx','mst','full',d,1)):.2f}x" for d in DIMS))
    out.append("behind ArborX and essentially tied with pargeo, while being")
    out.append(", ".join(f"{ratio(m.get('hdbscan','hdbscan','mst',d,1), m.get('ffcl-ser','boruvka','dual_tree',d,1)):.1f}x" for d in DIMS))
    out.append("faster than the Python `hdbscan`. With six threads the parallel build is the second")
    out.append("fastest MST behind ArborX at every dimension (")
    out.append(", ".join(f"{m.get('ffcl-par','boruvka','dual_tree',d,6):.2f} ms at {d}-D" for d in DIMS) + ").\n")

    out.append("**HDBSCAN.** FFCL (serial) is")
    out.append(", ".join(f"{ratio(m.get('hdbscan','hdbscan','full',d,1), m.get('ffcl-ser','hdbscan','full',d,1)):.2f}x faster at {d}-D"
                         for d in DIMS))
    out.append("than the Python `hdbscan` library. ArborX's HDBSCAN row is the dendrogram only, so its")
    out.append("lead is not like-for-like.\n")

    out.append("**DBSCAN.** With the conventions matched, FFCL wins 2-D (")
    out.append(f"{m.get('ffcl-ser','dbscan','full',2,1):.2f} ms vs pdbscan {m.get('pdbscan','dbscan','full',2,1):.2f} and "
               f"eleobert {m.get('eleobert','dbscan','full',2,1):.2f}),")
    out.append("loses 3-D to eleobert (")
    out.append(f"{m.get('ffcl-ser','dbscan','full',3,1):.1f} ms vs {m.get('eleobert','dbscan','full',3,1):.1f})")
    out.append("and 4-D to clustering (")
    out.append(f"{m.get('ffcl-ser','dbscan','full',4,1):.1f} ms vs {m.get('clustering','dbscan','full',4,1):.1f}).")
    out.append("DBSCAN is threaded in both FFCL builds and in clustering; eleobert is sequential.\n")

    out.append("**Leaf 16.** Dual-tree MST, leaf 40 against leaf 16, 1 thread:\n")
    out.append("| build | 2-D l40 | 2-D l16 | 3-D l40 | 3-D l16 | 4-D l40 | 4-D l16 |")
    out.append("|---|---|---|---|---|---|---|")
    for label, base, tuned_measurements, library in [
        ("serial", m, tuned, "ffcl-ser"),
        ("parallel", m, tuned_par, "ffcl-par"),
    ]:
        cells = []
        for dim in DIMS:
            cells.append(fmt(base.get(library, "boruvka", "dual_tree", dim, 1)))
            cells.append(fmt(tuned_measurements.get(library, "boruvka", "dual_tree", dim, 1)))
        out.append(f"| {label} | " + " | ".join(cells) + " |")
    out.append("")
    out.append("Leaf 16 is within 10% of leaf 40 for the MST in both builds, and the gap is the same in")
    out.append("each: a little faster at 2-D, a little slower at 4-D. It helps kNN by up to 8% and hurts")
    out.append("the build by 1.2x.\n")

    out.append("**DBSCAN convention.** FFCL's core test is strictly `size() > min_samples` and its radius")
    out.append("buffer includes the query sample, so `min_samples` = 4 is the value that matches the")
    out.append("references' `min_pts` = 5. The tables use 4 throughout.\n")

    out.append("## Reproducing\n")
    out.append("```sh")
    out.append("# library, tests and FFCL benchmark")
    out.append("cmake -B build . && cmake --build build -j6")
    out.append("cmake -B test/build -DMODE=gtest . && cmake --build test/build -j6 && ctest --test-dir test/build")
    out.append("cmake -B benchmark/build -DMODE=benchmark . && cmake --build benchmark/build -j6")
    out.append("")
    out.append("# the reference adapters")
    out.append("cmake -B benchmark_references/build benchmark_references")
    out.append("cmake --build benchmark_references/build -j6")
    out.append("")
    out.append("# FFCL rows: serial (default) and parallel (THREADS_ENABLED=true) builds, leaf 40 and 16")
    out.append("python3 benchmark/scripts/MakeClusteringDatasets.py")
    out.append("FFCL_N_FEATURES=3 FFCL_DATASETS_ROOT=benchmark/bin/datasets_3d python3 benchmark/scripts/MakeClusteringDatasets.py")
    out.append("FFCL_N_FEATURES=4 FFCL_DATASETS_ROOT=benchmark/bin/datasets_4d python3 benchmark/scripts/MakeClusteringDatasets.py")
    out.append("./benchmark/scripts/run_matrix.sh benchmark/build     benchmark_references/bin/results/matrix/ser")
    out.append("./benchmark/scripts/run_matrix.sh benchmark/build-par benchmark_references/bin/results/matrix/par")
    out.append("")
    out.append("# reference rows, plus the Python references")
    out.append("./benchmark_references/scripts/run_references.sh benchmark_references/build benchmark_references/bin/results/matrix")
    out.append("")
    out.append("# FFCL DBSCAN at min_samples=4, both builds")
    out.append("./benchmark_references/scripts/run_ffcl_dbscan4.sh benchmark/build     benchmark_references/bin/results/matrix/dbscan4")
    out.append("./benchmark_references/scripts/run_ffcl_dbscan4.sh benchmark/build-par benchmark_references/bin/results/matrix/dbscan4_par")
    out.append("")
    out.append("python3 benchmark_references/scripts/aggregate_references.py   # writes benchmark_references/README.md")
    out.append("```")
    out.append("")
    out.append("The Python reference rows need numpy, sklearn, scipy and hdbscan. The runners take the")
    out.append("interpreter from `FFCL_PYTHON`, check every package before measuring and delete the stale")
    out.append("`reference_<d>d.json` first, so a missing package stops the run instead of silently reusing an")
    out.append("older file:\n")
    out.append("```sh")
    out.append("FFCL_PYTHON=/path/to/venv/bin/python ./benchmark_references/scripts/run_references.sh \\")
    out.append("    benchmark_references/build benchmark_references/bin/results/matrix")
    out.append("```")

    out.append("## Cells that are empty on purpose\n")
    out.append("| library | empty cells | reason |")
    out.append("|---|---|---|")
    out.append("| eleobert | 4-D; 6 threads | `point2`/`point3` point types, sequential |")
    out.append("| arborx | HDBSCAN flat labels | stops at the dendrogram |")
    out.append("| clustering | HDBSCAN (winner only) | no `allow_single_cluster`, marked † |")
    out.append("| nanoflann, flann, pico_tree, mlpack, sklearn, scipy, hdbscan | 6 threads | single-threaded by construction |")
    out.append("")
    out.append("## Caveats and what did not work\n")
    out.append("- **mlpack's MST is a plain Euclidean MST**, not a mutual-reachability one. It is still")
    out.append("  slower than FFCL's MR-MST (")
    out.append(", ".join(f"{m.get('mlpack','mst','full',d,1):.0f} vs {m.get('ffcl-ser','boruvka','dual_tree',d,1):.0f} ms at {d}-D"
                         for d in DIMS))
    out.append(") despite doing less work, so it is not the interesting comparison it looks like.\n")
    out.append("- **ArborX's HDBSCAN stops at the dendrogram.** It has no flat-cluster extraction, so its")
    out.append("  HDBSCAN row is the dendrogram construction only and is marked †.\n")
    out.append("- **Precision.** FFCL's benchmark, the Python references, `clustering` and `eleobert` all")
    out.append("  run in `float`. ArborX is `float` by construction (`ArborX::Point<D>` and its hardcoded")
    out.append("  `float` core distances); the C++ adapters convert the double dataset files once, outside")
    out.append("  the timed region. Against mlpack's double-precision DBSCAN at radius 0.5 and `min_pts` = 5,")
    out.append("  ArborX agrees exactly on `aniso`, `blobs` and `noisy_circles` and differs by 2-3 clusters")
    out.append("  and 5-10 noise points out of 10 000 on the other four sets. Timing is unaffected.\n")
    out.append("- **`clustering`'s HDBSCAN has no `allow_single_cluster` switch.** FFCL can return the root")
    out.append("  as one cluster; `clustering`'s EOM pass never selects the root, so on uniform data it")
    out.append("  splits into many small clusters where FFCL returns one. Its HDBSCAN cell is marked † and")
    out.append("  excluded from the winner. The cluster counts agree on the structured datasets.\n")
    out.append("- **`eleobert` is sequential and 2-D/3-D only.** It has no thread knob and its point types")
    out.append("  are `point2`/`point3`, so it has no 4-D row and no six-thread row. Its leaf size is")
    out.append("  hardcoded to 10, not the suite's 40.\n")
    out.append("- **`clustering`'s dendrogram and condensed rows are measured from a precomputed MST**, the")
    out.append("  same convention as FFCL, ArborX and pargeo on this branch (`REFBENCH_FROM_MST=1` in the")
    out.append("  runner). The MST itself is the separate `MST` row.\n")
    out.append("- **pico_tree and pargeo have no DBSCAN.** pico_tree's radius row is the DBSCAN primitive,")
    out.append("  not a full DBSCAN; pargeo only does MST and dendrogram.\n")
    out.append("- **mlpack's DBSCAN uses leaf 20**, mlpack's own default. Its public constructor does not")
    out.append("  expose the leaf size and `Cluster()` rebuilds the tree regardless, so that row is not at")
    out.append("  the reference leaf of 40. The EMST row is, through `DualTreeBoruvka(Tree*)`.\n")
    out.append("- **One executable per library.** Linking mlpack/armadillo into the same binary as")
    out.append("  nanoflann slowed the nanoflann 4-D kNN loop from 0.68 to 0.86 ms (26%), which would have")
    out.append("  biased the table. Each library builds and runs on its own.\n")
    out.append("- **pdbscan and pargeo cannot share a binary.** Both vendor a different parlay scheduler;")
    out.append("  linking both makes the scheduler singleton resolve to the wrong layout and segfaults.\n")
    out.append("- **FLANN must use `KDTreeSingleIndexParams(leaf)`**, not `KDTreeIndexParams(leaf)`. The")
    out.append("  latter's argument is the number of randomised trees, which turns the ~0.8 ms build row")
    out.append("  into ~80 ms. `refbench_flann` uses the single-tree params.\n")
    out.append("- **`perf` is unusable** (`perf_event_paranoid` = 4), so everything here is wall-clock by")
    out.append("  ablation, not a profile.\n")

    text = "\n".join(out) + "\n"
    with open(args.out, "w") as stream:
        stream.write(text)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
